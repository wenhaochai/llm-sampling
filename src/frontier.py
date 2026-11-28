"""Baseline frontier samples (owner 2026-11-28 ~22:xx ET, popup: score = accuracy above the baseline frontier; job approved):
16 uncapped samples per problem (temperature 1.0, the model's defaults) of Inkling 2 Mini, from which src/frontier_fit.py
computes, offline, the best accuracy that majority voting (k = 1..16) with a length cut reaches at each forward-token
cost. The frontier is the judge's reference curve.

Same engine loop as src/calibrate.py v2 (one engine per GPU, continuous refill from a shared queue of single samples).
The queue is claimed longest-first, by the calibration's generated tokens for that problem, so long samples start early
and the tail is short. Per sample it records prompt and generated tokens, finish reason, the graded prediction and the
last 4,000 characters of the text.
Output: <out>/done/<key>_s<j>.json, <out>/startup_w<k>.json. Re-running continues: done samples are not queued again.
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SUFFIX = "\n\nPut your final answer within \\boxed{}."
BASE_PROMPT = "Can you solve the following math problem? {} Please reason step by step, and put your final answer within \\boxed{{}}."


def key(pid):
    return "p" + hashlib.sha1(pid.encode()).hexdigest()[:16]


def done_names(out):
    return {os.path.basename(f)[:-5] for f in glob.glob(os.path.join(out, "done", "p*.json"))}


def calib_len():
    """Generated tokens of the calibration's sample per problem id (0 if unknown)."""
    lens = {}
    for f in glob.glob(os.path.join(ROOT, "results/calibrate/done/c*.jsonl")):   # calibration v1 chunks
        for line in open(f):
            r = json.loads(line)
            lens[r["id"]] = r["gen_tok"]
    for f in glob.glob(os.path.join(ROOT, "results/calibrate/done/p*.json")):
        r = json.load(open(f))
        lens[r["id"]] = r["gen_tok"]
    return lens


def make_queue(out, rows, n):
    q, c = os.path.join(out, "q"), os.path.join(out, "c")
    for d in ("done", "q", "c"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    for f in glob.glob(os.path.join(q, "*.json")) + glob.glob(os.path.join(c, "*.json")):
        os.remove(f)
    have, lens = done_names(out), calib_len()
    rows = sorted(rows, key=lambda r: -lens.get(r["id"], 262144))
    m = 0
    for rank, r in enumerate(rows):
        for j in range(n):
            name = f"{key(r['id'])}_s{j:02d}"
            if name not in have:
                json.dump(dict(r, name=name, j=j), open(os.path.join(q, f"r{rank:04d}_{j:02d}_{name}.json"), "w"))
                m += 1
    return m


_LIST = []


def claim(out):
    """Claims the next queued sample by an atomic rename. The listing is cached and re-read only when used up, since a
    glob over tens of thousands of files on GPFS per claim is slow."""
    for _ in range(2):
        if not _LIST:
            _LIST.extend(sorted(glob.glob(os.path.join(out, "q", "*.json")), reverse=True))
        while _LIST:
            f = _LIST.pop()
            dst = os.path.join(out, "c", os.path.basename(f))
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
    llm = LLM(a.model, max_model_len=(a.max_tokens + 4096) if a.max_tokens else 262144, trust_remote_code=True,
              gpu_memory_utilization=0.90, seed=2000 + a.worker)
    dev = next(k for k in COUNTER if isinstance(k, torch.device))
    json.dump({"startup_forward_tokens": int(COUNTER[dev].item())},
              open(os.path.join(a.out, f"startup_w{a.worker}.json"), "w"))
    sp = SamplingParams(n=1, temperature=1.0, max_tokens=a.max_tokens or None)
    eng = llm.llm_engine
    flight, t_last, gen_total, t0 = {}, time.time(), 0, time.time()
    while True:
        while len(flight) < a.inflight:
            r = claim(a.out)
            if r is None:
                break
            if a.prompt == "base":
                rid = llm.enqueue([BASE_PROMPT.format(r["problem"])], sp, use_tqdm=False)[0]
            else:
                rid = llm.enqueue_chat([[{"role": "user", "content": r["problem"] + SUFFIX}]], sp, use_tqdm=False)[0]
            flight[rid.split("-")[0]] = (r, time.time())   # outputs carry the external "<n>" (calibrate.py)
        if not flight:
            break
        for o in eng.step():
            if not o.finished:
                continue
            r, ts = flight.pop(o.request_id.split("-")[0])
            c = o.outputs[0]
            pred, ok = grade(c.text, r["answer"])
            rec = dict(id=r["id"], j=r["j"], prompt_tok=len(o.prompt_token_ids), gen_tok=len(c.token_ids),
                       finish=c.finish_reason, pred=pred, correct=ok, seconds=time.time() - ts, worker=a.worker,
                       tail=c.text[-4000:])
            p = os.path.join(a.out, "done", r["name"] + ".json")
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
    rows = [json.loads(l) for f in a.problems for l in open(f)][: a.limit or None]
    want = {f"{key(r['id'])}_s{j:02d}" for r in rows for j in range(a.n)}
    m = make_queue(a.out, rows, a.n)
    print(f"queued {m} of {len(want)} samples", flush=True)
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g] or ["0"]
    procs = []
    for w, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, VLLM_ENABLE_V1_MULTIPROCESSING="0")
        log = open(os.path.join(a.out, f"w{w}.log"), "a")
        cmd = [sys.executable, __file__, "--worker", str(w), "--out", a.out, "--inflight", str(a.inflight),
               "--model", a.model, "--prompt", a.prompt, "--max_tokens", str(a.max_tokens)]
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    left = len(want - done_names(a.out))
    print("worker exit codes:", codes, "samples left:", left, flush=True)
    sys.exit(0 if left == 0 else 99)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=-1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--problems", nargs="+", default=[])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--inflight", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--prompt", choices=["chat", "base"], default="chat")
    ap.add_argument("--max_tokens", type=int, default=0, help="0 = no cap")
    a = ap.parse_args()
    worker(a) if a.worker >= 0 else launch(a)
