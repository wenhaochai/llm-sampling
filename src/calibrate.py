"""Budget calibration (docs/TASK_DESIGN.md, K = 4): the starter (one sample per problem, temperature 1.0, no length cap)
on final_v1 + dev_v1 (dev_lite_v1 is a subset of dev_v1, so it needs no separate run).

v2 (owner 2026-11-28 11:3x: rewrite so the GPUs stay full): one engine per GPU keeps up to --inflight requests running.
Each worker claims single problems from a shared queue (atomic rename) and adds a new request as soon as one finishes
(LLM.enqueue_chat + llm_engine.step), so a GPU decodes a full batch until the queue is empty and only the last few long
samples leave a tail. Per problem it records prompt and generated tokens: the forward tokens of one starter sample are
prompt + generated - 1 (C0, LOG.md), so a suite's starter cost is the sum over its problems plus one engine start-up,
which each worker measures with the in-graph counter before its first request.
Output: <out>/done/p*.json (one per problem; v1 chunk files c*.jsonl are read too), <out>/startup_w<k>.json.
Re-running continues where it stopped: problems already done are not queued again.
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SUFFIX = "\n\nPut your final answer within \\boxed{}."


def key(pid):
    return "p" + hashlib.sha1(pid.encode()).hexdigest()[:16]


def done_ids(out):
    ids = set()
    for f in glob.glob(os.path.join(out, "done", "c*.jsonl")):          # v1 chunk results
        ids |= {json.loads(l)["id"] for l in open(f)}
    for f in glob.glob(os.path.join(out, "done", "p*.json")):
        ids.add(json.load(open(f))["id"])
    return ids


def make_queue(out, rows):
    """A fresh queue of the problems not yet done (claimed-but-unfinished ones come back)."""
    q = os.path.join(out, "q2")
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    os.makedirs(os.path.join(out, "c2"), exist_ok=True)
    have = done_ids(out)
    for f in glob.glob(os.path.join(q, "*.json")) + glob.glob(os.path.join(out, "c2", "*.json")):
        os.remove(f)
    os.makedirs(q, exist_ok=True)
    n = 0
    for r in rows:
        if r["id"] not in have:
            json.dump(r, open(os.path.join(q, key(r["id"]) + ".json"), "w"))
            n += 1
    return n


def claim(out):
    for f in glob.glob(os.path.join(out, "q2", "*.json")):
        dst = os.path.join(out, "c2", os.path.basename(f))
        try:
            os.rename(f, dst)
            return json.load(open(dst))
        except FileNotFoundError:
            continue
    return None


def worker(a):
    import torch
    from counter_proto import COUNTER  # patches Inkling2LoopModel.forward with the in-graph counter
    from grade import grade
    from vllm import LLM, SamplingParams
    llm = LLM("thinkingmachines/Inkling-2-Mini", max_model_len=262144, trust_remote_code=True,
              gpu_memory_utilization=0.90, seed=1000 + a.worker)
    dev = next(k for k in COUNTER if isinstance(k, torch.device))
    json.dump({"startup_forward_tokens": int(COUNTER[dev].item())},
              open(os.path.join(a.out, f"startup_w{a.worker}.json"), "w"))
    sp = SamplingParams(n=1, temperature=1.0, max_tokens=None)
    eng = llm.llm_engine
    flight, t_last, gen_total, t0 = {}, time.time(), 0, time.time()
    while True:
        while len(flight) < a.inflight:
            r = claim(a.out)
            if r is None:
                break
            rid = llm.enqueue_chat([[{"role": "user", "content": r["problem"] + SUFFIX}]], sp, use_tqdm=False)[0]
            # enqueue_chat returns the engine's internal id ("<n>-<suffix>"); outputs carry the external "<n>"
            flight[rid.split("-")[0]] = (r, time.time())
        if not flight:
            break
        for o in eng.step():
            if not o.finished:
                continue
            r, ts = flight.pop(o.request_id.split("-")[0])
            c = o.outputs[0]
            pred, ok = grade(c.text, r["answer"])
            rec = dict(id=r["id"], suite=r["suite"], prompt_tok=len(o.prompt_token_ids), gen_tok=len(c.token_ids),
                       finish=c.finish_reason, pred=pred, correct=ok, seconds=time.time() - ts, worker=a.worker,
                       text=c.text)
            p = os.path.join(a.out, "done", key(r["id"]) + ".json")
            json.dump(rec, open(p + ".tmp", "w"))
            os.replace(p + ".tmp", p)
            gen_total += len(c.token_ids)
        if time.time() - t_last > 60:
            t_last = time.time()
            print(f"[w{a.worker}] in flight {len(flight)}, generated {gen_total} tok, "
                  f"{gen_total / (time.time() - t0):.0f} tok/s (finished requests only)", flush=True)
    print(f"[w{a.worker}] queue empty; generated {gen_total} tok in {time.time() - t0:.0f}s", flush=True)


def launch(a):
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for f in a.problems:
        suite = os.path.basename(f).split("_v1")[0]
        rows += [dict(json.loads(l), suite=json.loads(l).get("suite", suite)) for l in open(f)]
    rows = rows[: a.limit or None]
    n = make_queue(a.out, rows)
    print(f"queued {n} of {len(rows)} problems", flush=True)
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g] or ["0"]
    procs = []
    for w, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, VLLM_ENABLE_V1_MULTIPROCESSING="0")
        log = open(os.path.join(a.out, f"w{w}.log"), "a")
        cmd = [sys.executable, __file__, "--worker", str(w), "--out", a.out, "--inflight", str(a.inflight)]
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    left = len({r["id"] for r in rows} - done_ids(a.out))
    print("worker exit codes:", codes, "problems left:", left, flush=True)
    sys.exit(0 if left == 0 else 99)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=-1)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/calibrate"))
    ap.add_argument("--problems", nargs="+",
                    default=[os.path.join(ROOT, "data/final_v1.jsonl"), os.path.join(ROOT, "data/dev_v1.jsonl")])
    ap.add_argument("--inflight", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    worker(a) if a.worker >= 0 else launch(a)
