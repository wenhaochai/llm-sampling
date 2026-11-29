"""The baseline accuracy-compute frontier per suite, from 16 samples per problem (Snowball base: src/measure_dp.py,
wq w5763, results/frontier_snowball).

Baseline family: draw k default samples of a problem (k = 1..16) with a length cut L (max_tokens = L); vote over the
samples that finished within L (plurality of graded predictions; a tie counts the share of tied answers that are
correct); no finished sample scores 0. Every member is runnable with plain vLLM.
For each (k, L) and problem, the expected accuracy is averaged over random k-subsets of the 16 samples (Monte Carlo,
fixed seed), and the expected forward tokens are prompt (once: the k samples share the prompt through the prefix cache)
+ k x mean over the 16 of min(generated, L). Engine start-up is not counted (the judge's meter pauses it; owner
2026-11-28), so n_engines = 0.
The frontier is the Pareto set of these points (more accuracy for more tokens), sorted by tokens.

    python3 src/frontier_fit.py [--min-samples 16] [--out results/frontier/frontier.json] [--task-data <judge/data dir>]
"""
import argparse, collections, glob, gzip, json, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KS = list(range(1, 17))
LS = [256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
DRAWS = 400


STARTUP = 72982   # forward tokens of one DP rank's engine start-up, Snowball on Marin's vLLM (C0c, wq w5741)


def load(run):
    """Samples of src/measure_dp.py (results/<run>/rank*.c*.jsonl.gz): n_tok is the generated length."""
    by = collections.defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, "results", run, "rank*.c*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            r["gen_tok"] = r["n_tok"]
            by[r["id"]].append(r)
    return by, STARTUP


def problem_table(samples):
    """Numpy arrays of one problem's samples: answer code (-1: none), whether each code is correct, length, finished."""
    import numpy as np
    codes, right = {}, []
    code = []
    for s_ in samples:
        p = s_["pred"]
        if p in (None, ""):
            code.append(-1)
            continue
        if p not in codes:
            codes[p] = len(codes); right.append(bool(s_["correct"]))
        code.append(codes[p])
    return (np.array(code), np.array(right + [False]), np.array([s_["gen_tok"] for s_ in samples]),
            np.array([s_["finish"] == "stop" for s_ in samples]), samples[0]["prompt_tok"])


def problem_points(args):
    """[(k, L, expected accuracy, expected tokens)] for one problem: majority voting over k of its samples that finished
    within L tokens, averaged over DRAWS random k-subsets (the same subsets for every L), ties split evenly."""
    import numpy as np
    (code, right, gen, fin, prompt), seed = args
    rng = np.random.default_rng(seed)
    n, A = len(code), len(right)
    onehot = np.zeros((n, A))
    onehot[np.arange(n), np.where(code >= 0, code, A - 1)] = (code >= 0)
    out = []
    for k in KS:
        idx = np.argsort(rng.random((DRAWS, n)), axis=1)[:, :k]
        for L in LS:
            valid = (fin & (gen <= L)).astype(float)
            counts = (onehot * valid[:, None])[idx].sum(1)            # (DRAWS, A)
            top = counts.max(1)
            tied = (counts == top[:, None]) & (top[:, None] > 0)
            ntied = tied.sum(1)
            acc = np.where(ntied > 0, (tied * right[None, :]).sum(1) / np.maximum(ntied, 1), 0.0).mean()
            out.append((k, L, float(acc), prompt + k * float(np.minimum(gen, L).mean())))
    return out


def suite_points(by, ids, startup, n_engines=0, procs=1):
    import multiprocessing as mp
    jobs = [(problem_table(by[pid]), j) for j, pid in enumerate(ids)]
    with mp.Pool(procs) as pool:
        per = pool.map(problem_points, jobs, chunksize=4)
    pts = []
    for c, (k, L, _, _) in enumerate(per[0]):
        pts.append({"k": k, "L": L, "tokens": sum(p[c][3] for p in per) + n_engines * startup,
                    "accuracy": sum(p[c][2] for p in per) / len(ids)})
    return pts


def pareto(pts):
    out, best = [], -1.0
    for p in sorted(pts, key=lambda p: (p["tokens"], -p["accuracy"])):
        if p["accuracy"] > best + 1e-12:
            out.append(p)
            best = p["accuracy"]
    return out


RUNS = {1.0: "frontier_snowball", 0.75: "frontier_snowball_T0.75", 0.5: "frontier_snowball_T0.5",
        0.25: "frontier_snowball_T0.25"}   # temperature -> samples (owner 2026-11-28: the frontier spans temperatures)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-samples", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/frontier/frontier.json"))
    ap.add_argument("--task-data", default="")
    ap.add_argument("--temps", default="1.0,0.75,0.5,0.25")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args()
    temps = [float(t) for t in a.temps.split(",")]
    suites = {"lite": "data/dev_lite_v3.jsonl", "full": "data/dev_v3.jsonl", "final": "data/final_v3.jsonl"}
    cache = {t: load(RUNS[t]) for t in temps}
    res = {}
    for name, path in suites.items():
        ids = [json.loads(l)["id"] for l in open(os.path.join(ROOT, path))]
        pts, ok = [], True
        for t in temps:
            by, startup = cache[t]
            short = [i for i in ids if len(by.get(i, [])) < a.min_samples]
            if short:
                print(f"{name} T={t}: {len(short)} of {len(ids)} problems have fewer than {a.min_samples} samples; skipped")
                ok = False
                break
            n = min(len(by[i]) for i in ids)
            for p in suite_points({i: by[i][:n] for i in ids}, ids, startup, procs=a.procs):
                pts.append(dict(p, T=t))
        if not ok:
            continue
        front = pareto(pts)
        res[name] = {"temperatures": temps, "startup_tokens": STARTUP, "all": pts, "frontier": front,
                     "points": [[round(p["tokens"]), round(p["accuracy"], 4)] for p in front]}
        k1 = next(p for p in pts if p["k"] == 1 and p["L"] == LS[-1] and p["T"] == 1.0) if 1.0 in temps else None
        f = front[-1]
        print(f"{name}: {len(front)} frontier points" + (f"; starter (T=1, k=1, no cut) {k1['accuracy']:.3f} at {k1['tokens']:,.0f}" if k1 else "")
              + f"; top {f['accuracy']:.3f} at {f['tokens']:,.0f} (T={f['T']}, k={f['k']}, L={f['L']}); "
              + "temperatures on the frontier: " + ", ".join(f"{t}: {sum(p['T'] == t for p in front)}" for t in temps))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.task_data and set(res) == set(suites):
        json.dump({"provisional": False, "source": "llm-sampling src/frontier_fit.py", "temperatures": temps, **{
            k: {"points": v["points"]} for k, v in res.items()}}, open(os.path.join(a.task_data, "frontier.json"), "w"), indent=1)
        print("wrote", os.path.join(a.task_data, "frontier.json"))


if __name__ == "__main__":
    main()
