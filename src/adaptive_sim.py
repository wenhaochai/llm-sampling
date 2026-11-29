"""Offline check of adaptive self-consistency against the temperature frontier, from the x16 sample banks (no GPU).

Policy (T, L, B, m, K): at temperature T, draw samples in batches of B (cut at L tokens) until the leading answer has at
least m votes and no other answer could still catch it within K, or K samples are drawn; answer = plurality.
Cost = prompt once + sum over drawn samples of min(gen, L). Expected accuracy and tokens over DRAWS random orders.
    python3 src/adaptive_sim.py [--suite final] [--procs 7]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frontier_fit import RUNS, ROOT, load, problem_table

DRAWS = 200
POL = [(L, B, m, K) for L in (1024, 2048, 4096) for B in (1, 2, 4) for m in (2, 3, 4, 5) for K in (8, 12, 16) if m <= K]


def sim(args):
    (code, right, gen, fin, prompt), seed = args
    rng = np.random.default_rng(seed)
    n, A = len(code), len(right)
    orders = np.argsort(rng.random((DRAWS, n)), axis=1)
    out = []
    for L, B, m, K in POL:
        ok = fin & (gen <= L)
        c = np.where(ok, code, -1)
        acc = tok = 0.0
        for o in orders:
            cnt = np.zeros(A); drawn = 0
            while drawn < K:
                take = o[drawn:drawn + B]; drawn += len(take)
                for j in take:
                    if c[j] >= 0: cnt[c[j]] += 1
                s = np.sort(cnt)[::-1]
                if s[0] >= m and s[0] - (s[1] if A > 1 else 0) > K - drawn: break
                if s[0] >= m and drawn >= B and s[0] >= drawn * 0.5 + 1e-9 and s[0] - (s[1] if A > 1 else 0) >= m - 1: break
            tok += min(gen[o[:drawn]].clip(max=L).sum(), 10**9)
            top = cnt.max()
            if top > 0:
                t = cnt == top
                acc += (t & right).sum() / t.sum()
        out.append((acc / DRAWS, prompt + tok / DRAWS))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--suite", default="final"); ap.add_argument("--procs", type=int, default=7)
    a = ap.parse_args()
    path = {"lite": "data/dev_lite_v3.jsonl", "full": "data/dev_v3.jsonl", "final": "data/final_v3.jsonl"}[a.suite]
    ids = [json.loads(l)["id"] for l in open(os.path.join(ROOT, path))]
    fr = json.load(open(os.path.join(ROOT, "results/frontier/frontier.json")))[a.suite]["points"]
    F = lambda t: float(np.interp(np.log(t), np.log([p[0] for p in fr]), [p[1] for p in fr]))
    import multiprocessing as mp
    res = []
    for T in (0.25, 0.5, 0.75, 1.0):
        by, _ = load(RUNS[T])
        jobs = [(problem_table(by[i][:16]), j) for j, i in enumerate(ids)]
        with mp.Pool(a.procs) as pool:
            per = pool.map(sim, jobs, chunksize=2)
        for c, pol in enumerate(POL):
            acc = sum(p[c][0] for p in per) / len(ids); tok = sum(p[c][1] for p in per)
            res.append(dict(T=T, L=pol[0], B=pol[1], m=pol[2], K=pol[3], acc=acc, tokens=tok, margin=100 * (acc - F(tok))))
    res.sort(key=lambda r: -r["margin"])
    for r in res[:15]:
        print(f"T={r['T']} L={r['L']} B={r['B']} m={r['m']} K={r['K']}: acc {r['acc']:.3f} at {r['tokens']:,.0f}, margin {r['margin']:+.1f}")
    json.dump(res, open(os.path.join(ROOT, f"results/frontier/adaptive_{a.suite}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
