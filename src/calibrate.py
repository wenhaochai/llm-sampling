"""Budget calibration (docs/TASK_DESIGN.md, K = 4): the starter (one sample per problem, temperature 1.0, no length cap)
on final_v1 + dev_v1 (dev_lite_v1 is a subset of dev_v1, so it needs no separate run).

One engine per GPU; the GPUs share a queue of 4-problem chunks (claimed by atomic rename), so a GPU that finishes early
takes the next chunk and only the last chunks leave a tail. Per problem it records prompt and generated tokens: the forward
tokens of one starter sample are prompt + generated - 1 (C0, LOG.md), so a suite's starter cost is the sum over its
problems plus one engine start-up, which each worker measures with the in-graph counter before its first chunk.
Output: results/calibrate/problems.jsonl (one line per problem), startup_w<k>.json. Re-running continues where it stopped.
"""
import argparse, glob, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/calibrate")
SUFFIX = "\n\nPut your final answer within \\boxed{}."
CHUNK = 4


def make_queue():
    q = os.path.join(OUT, "queue")
    if os.path.isdir(q):
        return
    os.makedirs(q + ".tmp", exist_ok=True)
    rows = []
    for suite in ("final", "dev"):
        rows += [dict(json.loads(l), suite=suite) for l in open(os.path.join(ROOT, f"data/{suite}_v1.jsonl"))]
    for i in range(0, len(rows), CHUNK):
        json.dump(rows[i:i + CHUNK], open(os.path.join(q + ".tmp", f"c{i // CHUNK:04d}.json"), "w"))
    os.rename(q + ".tmp", q)
    os.makedirs(os.path.join(OUT, "claimed"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "done"), exist_ok=True)


def requeue_unfinished():
    """Chunks claimed by a run that stopped before writing their result go back to the queue."""
    for f in glob.glob(os.path.join(OUT, "claimed", "*.json")):
        name = os.path.basename(f)
        if not os.path.exists(os.path.join(OUT, "done", name + "l")):
            os.rename(f, os.path.join(OUT, "queue", name))


def claim(worker):
    for f in sorted(glob.glob(os.path.join(OUT, "queue", "*.json"))):
        dst = os.path.join(OUT, "claimed", os.path.basename(f))
        try:
            os.rename(f, dst)
            return dst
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
    json.dump({"startup_forward_tokens": int(COUNTER[dev].item())}, open(os.path.join(OUT, f"startup_w{a.worker}.json"), "w"))
    sp = SamplingParams(n=1, temperature=1.0, max_tokens=None)
    while True:
        f = claim(a.worker)
        if f is None:
            break
        rows = json.load(open(f))
        t0 = time.time()
        outs = llm.chat([[{"role": "user", "content": r["problem"] + SUFFIX}] for r in rows], sp, use_tqdm=False)
        tmp = os.path.join(OUT, "done", os.path.basename(f) + "l.tmp")
        with open(tmp, "w") as fo:
            for r, o in zip(rows, outs):
                c = o.outputs[0]
                pred, ok = grade(c.text, r["answer"])
                fo.write(json.dumps(dict(id=r["id"], suite=r["suite"], prompt_tok=len(o.prompt_token_ids),
                                         gen_tok=len(c.token_ids), finish=c.finish_reason, pred=pred, correct=ok,
                                         seconds=time.time() - t0, worker=a.worker, text=c.text)) + "\n")
        os.replace(tmp, tmp[:-4])
        print(f"[w{a.worker}] {os.path.basename(f)} done in {time.time() - t0:.0f}s", flush=True)


def launch(a):
    os.makedirs(OUT, exist_ok=True)
    make_queue()
    requeue_unfinished()
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g] or ["0"]
    procs = []
    for w, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, VLLM_ENABLE_V1_MULTIPROCESSING="0")
        log = open(os.path.join(OUT, f"w{w}.log"), "a")
        procs.append(subprocess.Popen([sys.executable, __file__, "--worker", str(w)], env=env, stdout=log,
                                      stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    left = len(glob.glob(os.path.join(OUT, "queue", "*.json"))) + len(glob.glob(os.path.join(OUT, "claimed", "*.json"))) \
        - len(glob.glob(os.path.join(OUT, "done", "*.jsonl")))
    print("worker exit codes:", codes, "chunks left:", left, flush=True)
    sys.exit(0 if left <= 0 else 99)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=-1)
    a = ap.parse_args()
    worker(a) if a.worker >= 0 else launch(a)
