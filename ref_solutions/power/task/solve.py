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

The data-parallel ranks run in lockstep rounds: in each round every live problem issues one request (a block extension or
an MCMC proposal), each rank calls generate() once for all of them, and a rank with none runs a 1-token placeholder; all
ranks stop together once none has work. A problem is reported once its answer ends (end of text or the next "Problem:")
and that block's MCMC steps are done, or after the last block.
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


def _rank(rank, port, problems, model_path, results, flags, barrier):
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
    st = {i: {"gen": [], "logz": [], "ended": False, "block": 0, "step": 0, "idx": None, "done": False} for i in mine}
    stats = []   # per MCMC proposal: (problem, block, step, idx, answer length, proposal length, log r, accepted)
    placeholder = tok.encode("1")   # a rank with nothing to do still runs a 1-token request in the round

    def next_item(i):
        """Problem i's next request (prefix, max new tokens), recording what it is; None once the answer is final."""
        s_ = st[i]
        if s_["step"] < MCMC_STEPS and s_["gen"] and s_["block"] > 0:
            idx = rng.randrange(len(s_["gen"]))
            s_["step"] += 1; s_["idx"] = idx
            return s_["gen"][:idx], len(s_["gen"]) - idx
        if not s_["ended"] and s_["block"] < BLOCKS:
            s_["block"] += 1; s_["step"] = 0; s_["idx"] = None
            return s_["gen"], JUMP
        return None

    def absorb(i, c):
        s_ = st[i]
        t, z, e = list(c.token_ids), [_log_z(x) for x in c.logprobs], c.finish_reason == "stop"
        if s_["idx"] is None:   # a block extension
            s_["gen"] += t; s_["logz"] += z; s_["ended"] = e
            if e:
                s_["block"] = BLOCKS   # run this block's MCMC steps, then report
        else:                   # an MCMC proposal for the suffix from idx
            idx = s_["idx"]
            log_r = sum(z) - sum(s_["logz"][idx:idx + len(t)])
            acc = rng.random() < math.exp(min(0.0, log_r))
            stats.append((i, s_["block"], s_["step"], idx, len(s_["gen"]), len(t), log_r, acc))
            if acc:
                s_["gen"] = s_["gen"][:idx] + t; s_["logz"] = s_["logz"][:idx] + z; s_["ended"] = e

    # Rounds in lockstep: every rank calls generate() once per round (a placeholder when it has no live problem), and all
    # ranks stop together once no rank has work, decided after a barrier. Ranks that issued requests at their own pace, or
    # skipped generate() when idle, stalled in the data-parallel lockstep (wq w5814, w5818).
    while True:
        items = []
        for i in mine:
            if not st[i]["done"]:
                nxt = next_item(i)
                if nxt is None:
                    st[i]["done"] = True
                    results.put((i, tok.decode(st[i]["gen"], skip_special_tokens=True)))
                else:
                    items.append((i,) + nxt)
        flags[rank] = 1 if items else 0
        barrier.wait()
        stop = not any(flags[:])
        barrier.wait()
        if stop:
            break
        if items:
            params = [SamplingParams(n=1, temperature=1.0 / ALPHA, max_tokens=m, logprobs=TOPK, stop=STOP)
                      for _, _, m in items]
            outs = llm.generate([TokensPrompt(prompt_token_ids=prompt[i] + pre) for i, pre, _ in items], params,
                                use_tqdm=False)
            for (i, _, _), o in zip(items, outs):
                absorb(i, o.outputs[0])
        else:
            llm.generate([TokensPrompt(prompt_token_ids=placeholder)], SamplingParams(max_tokens=1), use_tqdm=False)
    if os.environ.get("POWER_LOG"):   # diagnostics for the reference runs; not used by the judge
        import json
        with open(f"{os.environ['POWER_LOG']}.rank{rank}.json", "w") as f:
            json.dump(stats, f)
    results.put(None)


def solve(problems, report, model_path):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    results, flags, barrier = ctx.Queue(), ctx.Array("i", RANKS), ctx.Barrier(RANKS)
    procs = [ctx.Process(target=_rank, args=(r, port, problems, model_path, results, flags, barrier)) for r in range(RANKS)]
    for p in procs:
        p.start()
    done = 0
    while done < RANKS:
        item = results.get()
        if item is None:
            done += 1
        else:
            report(*item)
    for p in procs:
        p.join()
