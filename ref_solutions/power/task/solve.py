"""Reference solution: power sampling (Karan and Du, "Reasoning with Sampling", arXiv 2510.14901), as a solve() for the
llm_sampling task on Snowball-67B-A2B base.

Their algorithm (llm_experiments/power_samp_utils.py, mcmc_power_samp): grow the answer in BLOCKS blocks of JUMP tokens,
each drawn from the proposal q (the model at temperature 1/ALPHA); after each block run MCMC_STEPS Metropolis-Hastings
steps: pick a position uniformly in the answer so far, resample the suffix from it with q (as many tokens as it replaces,
or fewer if it ends), and accept with ratio exp(sum over the new suffix of ALPHA log p - log q, minus the same over the
old one), which targets p^ALPHA. Per token, ALPHA log p(x_t) - log q(x_t) = log Z_t with Z_t = sum_v p_t(v)^ALPHA, so the
ratio is exp(sum log Z(new) - sum log Z(old)). log Z_t is computed from the TOPK raw log-probabilities vLLM returns with
each sampled token (default logprobs_mode raw_logprobs, i.e. before temperature): at ALPHA = 4, p^4 is concentrated on
the top tokens, so the top 20 give log Z_t to within a negligible error.

Each data-parallel rank keeps all its problems in flight at once: a problem's next request (a block extension or an MCMC
proposal) goes out as soon as its previous one finishes. A problem is reported once its answer ends (end of text or the
next "Problem:") and that block's MCMC steps are done, or after the last block.
Snowball runs as one engine over 8 GPUs (data parallelism 8 with expert parallelism), as in the starter.
"""
import math
import multiprocessing as mp
import os
import random
import socket

PROMPT = "Problem:\n{}\n\nSolution:"
STOP = ["\n\nProblem:", "\nProblem:"]
ALPHA = float(os.environ.get("POWER_ALPHA", 4.0))
BLOCKS = int(os.environ.get("POWER_BLOCKS", 16))
JUMP = int(os.environ.get("POWER_JUMP", 192))          # BLOCKS x JUMP = 3,072 new tokens at most, as in the paper
MCMC_STEPS = int(os.environ.get("POWER_MCMC_STEPS", 10))
TOPK = 20
RANKS = 8


def _log_z(step_logprobs):
    """log sum_v p(v)^ALPHA over the returned top tokens (raw log-probabilities)."""
    xs = [ALPHA * lp.logprob for lp in step_logprobs.values()]
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _rank(rank, port, problems, model_path, results, all_done):
    os.environ.update(VLLM_DP_RANK=str(rank), VLLM_DP_RANK_LOCAL=str(rank), VLLM_DP_SIZE=str(RANKS),
                      VLLM_DP_MASTER_IP="127.0.0.1", VLLM_DP_MASTER_PORT=str(port))
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model_path, max_model_len=BLOCKS * JUMP + 4096, tensor_parallel_size=1, enable_expert_parallel=True,
              gpu_memory_utilization=0.90, seed=rank)
    tok = llm.get_tokenizer()
    rng = random.Random(rank)
    mine = [i for i in range(len(problems)) if i % RANKS == rank]
    prompt = {i: tok.encode(PROMPT.format(problems[i])) for i in mine}
    # Each problem is a small state machine, and its next request goes out as soon as the previous one finishes, so
    # the rank's engine runs one continuous stream of requests, as the starter's does. (A version with one generate()
    # per block and per MCMC step for all problems at once stalled in the data-parallel lockstep, wq w5814.)
    st = {i: {"gen": [], "logz": [], "ended": False, "block": 0, "step": 0, "idx": None} for i in mine}
    flight = {}

    def submit(i, prefix, max_tokens, idx):
        st[i]["idx"] = idx
        params = SamplingParams(n=1, temperature=1.0 / ALPHA, max_tokens=max_tokens, logprobs=TOPK, stop=STOP)
        rid = llm.enqueue([TokensPrompt(prompt_token_ids=prompt[i] + prefix)], params, use_tqdm=False)[0]
        flight[rid.split("-")[0]] = i

    def next_request(i):
        """Issue problem i's next request, or report it when its answer is final."""
        s_ = st[i]
        if s_["step"] < MCMC_STEPS and s_["gen"] and s_["block"] > 0:
            idx = rng.randrange(len(s_["gen"]))
            s_["step"] += 1
            submit(i, s_["gen"][:idx], len(s_["gen"]) - idx, idx)
        elif not s_["ended"] and s_["block"] < BLOCKS:
            s_["block"] += 1
            s_["step"] = 0
            submit(i, s_["gen"], JUMP, None)
        else:
            results.put((i, tok.decode(s_["gen"], skip_special_tokens=True)))

    for i in mine:
        next_request(i)
    while flight:
        for out in llm.llm_engine.step():
            if not out.finished:
                continue
            i = flight.pop(out.request_id.split("-")[0])
            s_, c = st[i], out.outputs[0]
            t, z, e = list(c.token_ids), [_log_z(x) for x in c.logprobs], c.finish_reason == "stop"
            if s_["idx"] is None:   # a block extension
                s_["gen"] += t; s_["logz"] += z; s_["ended"] = e
                if e:
                    s_["step"] = 0   # still run this block's MCMC steps, then report
                    s_["block"] = BLOCKS
            else:                   # an MCMC proposal for the suffix from idx
                idx = s_["idx"]
                log_r = sum(z) - sum(s_["logz"][idx:idx + len(t)])
                if rng.random() < math.exp(min(0.0, log_r)):
                    s_["gen"] = s_["gen"][:idx] + t; s_["logz"] = s_["logz"][:idx] + z; s_["ended"] = e
            next_request(i)
    results.put(None)
    all_done.wait()   # keep this rank's engine in the lockstep until every rank has finished


def solve(problems, report, model_path):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    results, all_done = ctx.Queue(), ctx.Event()
    procs = [ctx.Process(target=_rank, args=(r, port, problems, model_path, results, all_done)) for r in range(RANKS)]
    for p in procs:
        p.start()
    done = 0
    while done < RANKS:
        item = results.get()
        if item is None:
            done += 1
        else:
            report(*item)
    all_done.set()
    for p in procs:
        p.join()
