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


def problem_point(samples, k, L, rng):
    ok = [s for s in samples if s["finish"] == "stop" and s["gen_tok"] <= L]
    finished = {id(s) for s in ok}
    acc = 0.0
    for _ in range(DRAWS):
        pick = rng.sample(samples, k)
        votes = collections.Counter()
        right = {}
        for s in pick:
            if id(s) in finished and s["pred"] not in (None, ""):
                votes[s["pred"]] += 1
                right[s["pred"]] = bool(s["correct"])
        if votes:
            top = max(votes.values())
            tied = [p for p, v in votes.items() if v == top]
            acc += sum(right[p] for p in tied) / len(tied)
    tokens = samples[0]["prompt_tok"] + k * sum(min(s["gen_tok"], L) for s in samples) / len(samples)
    return acc / DRAWS, tokens


def suite_points(by, ids, startup, n_engines=0):
    rng = random.Random(0)
    pts = []
    for k in KS:
        for L in LS:
            acc = tok = 0.0
            for pid in ids:
                a, t = problem_point(by[pid], k, L, rng)
                acc += a
                tok += t
            pts.append({"k": k, "L": L, "tokens": tok + n_engines * startup, "accuracy": acc / len(ids)})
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
            for p in suite_points({i: by[i][:n] for i in ids}, ids, startup):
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
