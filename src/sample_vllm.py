"""E1: plain sampling baselines on MATH500 with vLLM, with per-token base-model statistics.

For each sample we keep the text, the graded answer, and per-token
  logp   = log p(x_t | x_<t)                      (raw, untempered; vLLM raw_logprobs)
  logZ   = log sum_v p(v | x_<t)^alpha            (alpha = 4, from the top-20 logprobs; tail is negligible at alpha=4)
  ent    = -sum_v p log p over the top-20          (lower bound on Shannon entropy)
logZ_t is the per-position quantity the power-sampling MH ratio depends on (docs/PLAN.md).

Run without --worker: launches one worker per visible GPU, each on problems i::n_gpus, then exits 0 when all finish.
Resumable at the (model, config, shard) level: finished shard files are skipped.
"""
import argparse, json, math, os, subprocess, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, format_prompt, grade, load_math500  # noqa: E402

ALPHA = 4.0


def parse_configs(s):
    """'0:1,0.25:16' -> [(temp, n), ...]; temp 0 = greedy."""
    out = []
    for item in s.split(","):
        t, n = item.split(":")
        out.append((float(t), int(n)))
    return out


def token_stats(sample_logprobs, token_ids):
    lp, lz, ent = [], [], []
    for tid, d in zip(token_ids, sample_logprobs):
        vals = np.array([v.logprob for v in d.values()], dtype=np.float64)
        lp.append(d[tid].logprob)
        m = vals.max()
        lz.append(ALPHA * m + math.log(np.exp(ALPHA * (vals - m)).sum()))
        ent.append(float(-(np.exp(vals) * vals).sum()))
    return np.array(lp, np.float32), np.array(lz, np.float32), np.array(ent, np.float32)


def worker(args):
    from vllm import LLM, SamplingParams
    data = load_math500()
    pids = list(range(len(data)))[args.worker::args.n_workers][: args.limit or None]
    llm = LLM(MODELS[args.model], dtype="bfloat16", max_model_len=4096, seed=1000 + args.worker + 37 * args.seed,
              gpu_memory_utilization=0.88, max_logprobs=20)
    tok = llm.get_tokenizer()
    prompts = [format_prompt(data[i]["prompt"], args.model, tok) for i in pids]
    for temp, n in parse_configs(args.configs):
        tag = f"t{temp}_n{n}_s{args.seed}"
        out_dir = os.path.join(args.out, args.model, tag)
        os.makedirs(out_dir, exist_ok=True)
        fn = os.path.join(out_dir, f"shard{args.worker}of{args.n_workers}")
        if os.path.exists(fn + ".done"):
            print(f"[w{args.worker}] skip {tag}", flush=True)
            continue
        sp = SamplingParams(n=n, temperature=temp, top_k=(50 if temp > 0 else -1), max_tokens=3072, logprobs=20)
        t0 = time.time()
        recs, arrays = [], {}
        for c0 in range(0, len(pids), args.chunk):
            outs = llm.generate(prompts[c0:c0 + args.chunk], sp, use_tqdm=False)
            for pid, o in zip(pids[c0:c0 + args.chunk], outs):
                for k, comp in enumerate(o.outputs):
                    lp, lz, ent = token_stats(comp.logprobs, comp.token_ids)
                    pred, ok = grade(comp.text, data[pid]["answer"])
                    recs.append(dict(pid=pid, k=k, pred=pred, correct=ok, n_tok=len(comp.token_ids),
                                     finish=comp.finish_reason, sum_logp=float(lp.sum()), sum_logZ=float(lz.sum()),
                                     mean_ent=float(ent.mean()) if len(ent) else 0.0, text=comp.text))
                    arrays[f"{pid}_{k}_logp"] = lp.astype(np.float16)
                    arrays[f"{pid}_{k}_logZ"] = lz.astype(np.float16)
        with open(fn + ".jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        np.savez_compressed(fn + ".npz", **arrays)
        open(fn + ".done", "w").write(f"{time.time() - t0:.0f}s\n")
        acc = np.mean([r["correct"] for r in recs])
        print(f"[w{args.worker}] {tag}: {len(recs)} samples, acc {acc:.3f}, {time.time() - t0:.0f}s", flush=True)


def launch(args):
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g] or ["0"]
    procs = []
    for w, g in enumerate(gpus):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = g
        cmd = [sys.executable, __file__, "--worker", str(w), "--n_workers", str(len(gpus))] + sys.argv[1:]
        log = open(os.path.join(args.out, f"{args.model}_w{w}.log"), "a")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    print("worker exit codes:", codes, flush=True)
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen_math", choices=list(MODELS))
    ap.add_argument("--configs", default="0:1,0.25:16,0.5:16,0.7:16,1.0:16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/e1"))
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="problems per worker (0 = all)")
    ap.add_argument("--worker", type=int, default=-1)
    ap.add_argument("--n_workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    worker(a) if a.worker >= 0 else launch(a)
