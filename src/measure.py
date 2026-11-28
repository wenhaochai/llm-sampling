"""Measure Inkling 2 Mini's default sampling on an integer-answer pool: pass rate and length per problem.

One worker per visible GPU, each on problems i::n_gpus. Output per worker: results/<tag>/shard<i>.jsonl.gz, one line per
sample (id, k, n_tok, finish, pred, correct, sum_logp, text). Resumable at the shard level (.done marker).
"""
import argparse, gzip, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODEL = "thinkingmachines/Inkling-2-Mini"
SUFFIX = "\n\nPut your final answer within \\boxed{}."
BASE_PROMPT = "Can you solve the following math problem? {} Please reason step by step, and put your final answer within \\boxed{{}}."


from grade import grade  # noqa: E402


def _unused_last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
    return None


def norm_int(a):
    if a is None:
        return None
    a = a.strip().strip("$").replace(",", "").replace("\\!", "").replace(" ", "")
    a = re.sub(r"^\\text\{(.*)\}$", r"\1", a)
    m = re.fullmatch(r"-?\d+", a)
    return str(int(a)) if m else a


def worker(a):
    from vllm import LLM, SamplingParams
    probs = [json.loads(l) for l in open(a.pool)]
    mine = probs[a.worker::a.n_workers][: a.limit or None]
    out_dir = os.path.join(ROOT, "results", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    fn = os.path.join(out_dir, f"shard{a.worker}of{a.n_workers}")
    if os.path.exists(fn + ".done"):
        return
    llm = LLM(a.model, max_model_len=a.max_tokens + 2048, seed=7919 * (a.seed + 1) + a.worker,
              gpu_memory_utilization=0.90, trust_remote_code=True)
    sp = SamplingParams(n=a.n, temperature=a.temperature, max_tokens=a.max_tokens, logprobs=0)
    t0 = time.time()
    n_ok = n_all = gen = 0
    for c0 in range(0, len(mine), a.chunk):
        cf = f"{fn}.c{c0:05d}.jsonl.gz"
        if os.path.exists(cf):
            continue
        part = mine[c0:c0 + a.chunk]
        if a.prompt == "base":   # Karan & Du's base-model prompt (llm_experiments/constants.py, format_prompt, cot=True)
            outs = llm.generate([BASE_PROMPT.format(p["problem"]) for p in part], sp, use_tqdm=False)
        else:
            outs = llm.chat([[{"role": "user", "content": p["problem"] + SUFFIX}] for p in part], sp, use_tqdm=False)
        with gzip.open(cf + ".tmp", "wt") as f:
            for p, o in zip(part, outs):
                for k, c in enumerate(o.outputs):
                    pred, ok = grade(c.text, p["answer"])
                    lp = sum(d[t].logprob for t, d in zip(c.token_ids, c.logprobs)) if c.logprobs else None
                    f.write(json.dumps(dict(id=p["id"], k=k, n_tok=len(c.token_ids), finish=c.finish_reason,
                                            pred=pred, correct=ok, sum_logp=lp, text=c.text)) + "\n")
                    n_ok += ok
                    n_all += 1
                    gen += len(c.token_ids)
        os.replace(cf + ".tmp", cf)
        print(f"[w{a.worker}] chunk {c0}: {n_all} samples so far, acc {n_ok / max(n_all, 1):.3f}, "
              f"{gen / (time.time() - t0):.0f} tok/s", flush=True)
    dt = time.time() - t0
    open(fn + ".done", "w").write(f"{dt:.0f}s {gen} tok this run, acc {n_ok / max(n_all, 1):.3f}\n")
    print(f"[w{a.worker}] {len(mine)} problems, acc {n_ok / max(n_all, 1):.3f}, {gen} tok, {gen / max(dt, 1):.0f} tok/s", flush=True)


def launch(a):
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g] or ["0"]
    os.makedirs(os.path.join(ROOT, "results", a.tag), exist_ok=True)
    procs = []
    for w, g in enumerate(gpus):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = g
        cmd = [sys.executable, __file__, "--worker", str(w), "--n_workers", str(len(gpus))] + sys.argv[1:]
        log = open(os.path.join(ROOT, "results", a.tag, f"w{w}.log"), "a")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    print("worker exit codes:", codes, flush=True)
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(ROOT, "data/pool_v1.jsonl"))
    ap.add_argument("--tag", default="measure_v1")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--prompt", choices=["chat", "base"], default="chat")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--worker", type=int, default=-1)
    ap.add_argument("--n_workers", type=int, default=1)
    a = ap.parse_args()
    worker(a) if a.worker >= 0 else launch(a)
