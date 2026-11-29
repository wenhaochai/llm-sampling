"""Diagnostic: the starter at temperature STARTER_TEMPERATURE (default 1.0), e.g. 0.25, power sampling's proposal.

The judge calls solve(problems, report, model_path) once, with this repository's patched vLLM on the
import path, 8 H100s visible and Snowball-67B-A2B base at model_path. problems is a list of problem
statements. You choose how much compute to spend: the judge meters it and compares your accuracy with the
baseline frontier at the same compute. Call report(i, text) with the final response for problem i; the judge
grades the last \\boxed{...} of the last report for each i. Every token position the model processes counts
toward the run's forward tokens, in every process; past the cap (about 16 times the starter's) the judge
stops the run, and problems with no report score 0, so report each answer as soon as it is ready.

The model (134 GB in BF16, 5 KV heads, so no tensor parallelism) runs as one engine over the 8 GPUs:
data parallelism 8 with expert parallelism, one process per rank (vLLM's offline data-parallel setup:
VLLM_DP_RANK, _RANK_LOCAL, _SIZE, _MASTER_IP, _MASTER_PORT). The ranks run in lockstep, since every MoE layer
exchanges tokens between them, so a rank that has finished waits for the others before it exits.

The starter: one sample per problem at temperature 1.0 with at most 4,096 new tokens, from a zero-shot
Problem/Solution prompt, the problems split over the 8 ranks; each answer is reported as it finishes. It
lies on the frontier, so it scores about 0.
"""
import multiprocessing as mp
import os
import socket

PROMPT = "Problem:\n{}\n\nSolution:"
STOP = ["\n\nProblem:", "\nProblem:"]
MAX_TOKENS = 4096
RANKS = 8
IN_FLIGHT = 256


def _rank(rank, port, problems, model_path, results, all_done):
    os.environ.update(VLLM_DP_RANK=str(rank), VLLM_DP_RANK_LOCAL=str(rank), VLLM_DP_SIZE=str(RANKS),
                      VLLM_DP_MASTER_IP="127.0.0.1", VLLM_DP_MASTER_PORT=str(port))
    from vllm import LLM, SamplingParams
    llm = LLM(model_path, max_model_len=MAX_TOKENS + 4096, tensor_parallel_size=1, enable_expert_parallel=True,
              gpu_memory_utilization=0.90, seed=rank)
    params = SamplingParams(n=1, temperature=float(os.environ.get("STARTER_TEMPERATURE", 1.0)), max_tokens=MAX_TOKENS, stop=STOP)
    todo = [i for i in range(len(problems)) if i % RANKS == rank]
    flight = {}
    while todo or flight:
        while todo and len(flight) < IN_FLIGHT:
            i = todo.pop(0)
            rid = llm.enqueue([PROMPT.format(problems[i])], params, use_tqdm=False)[0]
            flight[rid.split("-")[0]] = i
        for out in llm.llm_engine.step():
            if out.finished:
                results.put((flight.pop(out.request_id.split("-")[0]), out.outputs[0].text))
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
