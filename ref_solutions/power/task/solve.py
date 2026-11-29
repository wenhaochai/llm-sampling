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

Batched: each data-parallel rank runs all its problems together, one generate() per block extension and per MCMC step.
A problem is reported as soon as its answer ends (end of text or the next "Problem:"), or after the last block.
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
    gen = {i: [] for i in mine}        # answer tokens so far
    logz = {i: [] for i in mine}       # log Z_t per answer token
    ended = {i: False for i in mine}   # the answer has ended (stop string or end of text)

    def sample(items):
        """items: [(problem, prefix tokens, max new tokens)] -> [(tokens, log Z per token, ended)]"""
        if not items:
            return []
        params = [SamplingParams(n=1, temperature=1.0 / ALPHA, max_tokens=m, logprobs=TOPK, stop=STOP) for _, _, m in items]
        outs = llm.generate([TokensPrompt(prompt_token_ids=prompt[i] + pre) for i, pre, _ in items], params, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            res.append((list(c.token_ids), [_log_z(s) for s in c.logprobs], c.finish_reason == "stop"))
        return res

    def report(i):
        results.put((i, tok.decode(gen[i], skip_special_tokens=True)))

    for _ in range(BLOCKS):
        live = [i for i in mine if not ended[i]]
        if not live:
            break
        for i, (t, z, e) in zip(live, sample([(i, gen[i], JUMP) for i in live])):
            gen[i] += t; logz[i] += z; ended[i] = e
        for _ in range(MCMC_STEPS):
            items, picks = [], []
            for i in live:
                if not gen[i]:
                    continue
                idx = rng.randrange(len(gen[i]))
                items.append((i, gen[i][:idx], len(gen[i]) - idx)); picks.append((i, idx))
            for (i, idx), (t, z, e) in zip(picks, sample(items)):
                old = logz[i][idx:idx + len(t)]
                log_r = sum(z) - sum(old)
                if rng.random() < math.exp(min(0.0, log_r)):
                    gen[i] = gen[i][:idx] + t; logz[i] = logz[i][:idx] + z; ended[i] = e
        for i in live:
            if ended[i]:
                report(i)
    for i in mine:
        if not ended[i]:
            report(i)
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
