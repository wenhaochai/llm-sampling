"""Split v3 for Snowball-67B-A2B base (owner 2026-11-28 ~18:3x ET, popup): final = smallmath level 3 (100 problems,
hidden); dev = every other pool_v2 problem whose M0c pass rate (8 samples, Problem/Solution prompt, T=1.0, <=4,096
tokens; wq w5757) is in [0.05, 0.95]; dev lite = 32 dev problems with pass rate in [0.25, 0.75], round-robin over sets
(fixed seed). Writes data/{final,dev,dev_lite}_v3.jsonl with each problem's M0c pass rate."""
import collections, glob, gzip, json, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pool = [json.loads(l) for l in open(os.path.join(ROOT, "data/pool_v2.jsonl"))]
res = collections.defaultdict(list)
for f in glob.glob(os.path.join(ROOT, "results/m0c_snowball/rank*.c*.jsonl.gz")):
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        res[r["id"]].append(bool(r["correct"]))
for p in pool:
    v = res[p["id"]]
    p["m0c_pass"] = sum(v) / len(v)
final = [p for p in pool if p["pool"] == "smallmath" and str(p.get("level")) == "3"]
fid = {p["id"] for p in final}
dev = [p for p in pool if p["id"] not in fid and 0.05 <= p["m0c_pass"] <= 0.95]
rng = random.Random(0)
by = collections.defaultdict(list)
for p in dev:
    if 0.25 <= p["m0c_pass"] <= 0.75:
        by[p["pool"]].append(p)
for v in by.values():
    rng.shuffle(v)
lite, sets = [], sorted(by)
while len(lite) < 32:
    for s in sets:
        if by[s] and len(lite) < 32:
            lite.append(by[s].pop())
for name, rows in [("final", final), ("dev", dev), ("dev_lite", lite)]:
    with open(os.path.join(ROOT, f"data/{name}_v3.jsonl"), "w") as f:
        for p in rows:
            f.write(json.dumps(p) + "\n")
    print(f"{name}: {len(rows)} problems, mean M0c pass {sum(p['m0c_pass'] for p in rows) / len(rows):.3f}, "
          f"sets {dict(collections.Counter(p['pool'] for p in rows).most_common(6))}")
