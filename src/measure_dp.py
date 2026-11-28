"""Measure a base model that needs a whole 8-GPU node per engine (Snowball 67B-A2B: 134 GB in BF16, 5 KV heads, so no
tensor parallelism): data parallelism 8 with expert parallelism, as Marin serves it (model card: TP 1, DP 8, EP).

vLLM's offline data-parallel pattern: one process per DP rank, each with VLLM_DP_RANK / _LOCAL / _SIZE / _MASTER_IP /
_MASTER_PORT set, each running its own LLM on its own shard of the prompts. The ranks step in lockstep (the MoE
all-to-all needs every rank), and a rank with no work runs dummy steps until all finish.
Per sample: id, k, n_tok, finish, pred, correct, text (as src/measure.py). Output: results/<tag>/rank<r>.c<chunk>.jsonl.gz.
Chunked: a rerun skips finished chunks. Every rank runs the same number of chunks (a rank whose shard has run out gets a
placeholder prompt), since a rank that leaves early would hang the others.

    python src/measure_dp.py --pool data/pool_v2.jsonl --tag m0c_snowball --model open-athena/snowball-67b-a2b-base-262k-qk175
"""
import argparse, gzip, json, os, socket, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE_PROMPT = ("Can you solve the following math problem? {} "
               "Please reason step by step, and put your final answer within \\boxed{{}}.")


COUNTER = {}


def install_meter():
    """C0c: the judge's meter, a device add of the step's real token count (query_start_loc[-1]) at the top of
    GrugMoeForCausalLM.forward, which runs uncompiled around the torch.compiled GrugMoeModel."""
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.models import grugmoe

    def real_tokens():
        md = get_forward_context().attn_metadata
        if md is None:
            return None
        if isinstance(md, list):
            md = md[0] if md else None
            if md is None:
                return None
        for v in md.values():
            q = getattr(v, "query_start_loc", None)
            if q is not None:
                return q[-1:]
        return None

    orig = grugmoe.GrugMoeForCausalLM.forward

    def counted(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        c = COUNTER.get(positions.device)
        if c is None:
            c = COUNTER[positions.device] = torch.zeros(1, dtype=torch.int64, device=positions.device)
        n = real_tokens()
        if n is not None:
            c.add_(n.to(torch.int64))
        else:
            COUNTER["no_metadata_calls"] = COUNTER.get("no_metadata_calls", 0) + 1
        return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds)

    grugmoe.GrugMoeForCausalLM.forward = counted


def meter_value():
    import torch
    devs = [k for k in COUNTER if isinstance(k, torch.device)]
    return int(COUNTER[devs[0]].item()) if devs else None


def rank_main(a):
    if a.meter:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"   # engine in this process, so the patch reaches the model
        install_meter()
    from grade import grade
    from vllm import LLM, SamplingParams
    probs = [json.loads(l) for l in open(a.pool)][: a.limit or None]
    mine = probs[a.rank::a.dp]
    n_chunks = -(-len(probs[0::a.dp]) // a.chunk)           # rank 0 has the most problems
    out = os.path.join(ROOT, "results", a.tag)
    os.makedirs(out, exist_ok=True)
    llm = LLM(a.model, revision=a.revision or None, tokenizer_revision=a.revision or None,
              max_model_len=a.max_tokens + 6144, enable_expert_parallel=True, tensor_parallel_size=1,
              gpu_memory_utilization=0.90, seed=1000 + a.rank,
              **({"distributed_executor_backend": "uni"} if a.meter else {}))   # meter: model in this process
    from prompts import STOP, build
    sp = SamplingParams(n=a.n, temperature=a.temperature, max_tokens=a.max_tokens, stop=STOP[a.prompt])
    startup = meter_value() if a.meter else None
    expect = 0
    t0 = time.time()
    for c in range(n_chunks):
        cf = os.path.join(out, f"rank{a.rank}.c{c:04d}.jsonl.gz")
        part = mine[c * a.chunk:(c + 1) * a.chunk]
        if os.path.exists(cf) and all(os.path.exists(os.path.join(out, f"rank{r}.c{c:04d}.jsonl.gz")) for r in range(a.dp)):
            continue                                         # every rank skips together, so the ranks stay in step
        prompts = [build(a.prompt, p["problem"]) for p in part] or [build(a.prompt, "What is 1+1?")]
        outs = llm.generate(prompts, sp, use_tqdm=False)
        expect += sum(len(o.prompt_token_ids) + sum(len(c.token_ids) for c in o.outputs) for o in outs)
        with gzip.open(cf + ".tmp", "wt") as f:
            for p, o in zip(part, outs):
                for k, comp in enumerate(o.outputs):
                    pred, ok = grade(comp.text, p["answer"])
                    f.write(json.dumps(dict(id=p["id"], k=k, n_tok=len(comp.token_ids), prompt_tok=len(o.prompt_token_ids),
                                            finish=comp.finish_reason, pred=pred, correct=ok, text=comp.text)) + "\n")
        os.replace(cf + ".tmp", cf)
        print(f"[rank {a.rank}] chunk {c + 1}/{n_chunks} done at {time.time() - t0:.0f}s", flush=True)
    if a.meter:
        res = dict(rank=a.rank, startup_counted=startup, counted=meter_value() - (startup or 0),
                   expected_prompt_once_plus_generated=expect, no_metadata_calls=COUNTER.get("no_metadata_calls", 0),
                   seconds=time.time() - t0)
        json.dump(res, open(os.path.join(out, f"meter_rank{a.rank}.json"), "w"))
        print(json.dumps(res), flush=True)
    print(f"[rank {a.rank}] all done", flush=True)


def launch(a):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    procs = []
    os.makedirs(os.path.join(ROOT, "results", a.tag), exist_ok=True)
    for r in range(a.dp):
        env = dict(os.environ, VLLM_DP_RANK=str(r), VLLM_DP_RANK_LOCAL=str(r), VLLM_DP_SIZE=str(a.dp),
                   VLLM_DP_MASTER_IP="127.0.0.1", VLLM_DP_MASTER_PORT=str(port))
        log = open(os.path.join(ROOT, "results", a.tag, f"rank{r}.log"), "a")
        cmd = [sys.executable, __file__, "--rank", str(r)] + sys.argv[1:]
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    print("rank exit codes:", codes, flush=True)
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(ROOT, "data/pool_v2.jsonl"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="open-athena/snowball-67b-a2b-base-262k-qk175")
    ap.add_argument("--revision", default="11c9430da3075ef4596f92ee0af142d9d08215c1")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--prompt", choices=["paper", "ps", "minerva4"], default="paper")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dp", type=int, default=8)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--meter", action="store_true", help="C0c: install the meter and compare it with the engine's counts")
    a = ap.parse_args()
    rank_main(a) if a.rank >= 0 else launch(a)
