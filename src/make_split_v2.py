"""Split v2 (owner 2026-11-28 ~15:xx: final = smallmath L6 only; dev re-selected on the uncapped calibration).
final_v2: smallmath level 6 (100). dev_v2: dev_v1 problems that are not easy, where easy = the uncapped starter sample was
correct AND the M0 pass rate (8 samples at 32k) is >= 0.5; a problem without an uncapped result is kept.
dev_lite_v2: 32 of dev_v2 whose uncapped sample took <= 40k tokens (quick runs), round-robin over sets (seed 0),
alternating uncapped-wrong and uncapped-right problems so both kinds are in it."""
import json, glob, random, collections
rows = {}
for f in glob.glob("results/calibrate/done/c*.jsonl"):
    for l in open(f):
        r = json.loads(l); rows[r["id"]] = r
for f in glob.glob("results/calibrate/done/p*.json"):
    r = json.load(open(f)); rows[r["id"]] = r
m0 = {json.loads(l)["id"]: json.loads(l) for l in open("results/m0_problems.jsonl")}
pool = [json.loads(l) for l in open("data/pool_v1.jsonl")]
final = sorted([p for p in pool if p["pool"] == "smallmath" and p.get("level") == 6], key=lambda p: p["id"])
dev1 = [json.loads(l) for l in open("data/dev_v1.jsonl")]
easy = lambda p: p["id"] in rows and rows[p["id"]]["correct"] and m0[p["id"]]["pass_rate"] >= 0.5
dev = [p for p in dev1 if not easy(p)]
quick = [p for p in dev if p["id"] in rows and rows[p["id"]]["gen_tok"] <= 40000]
rng = random.Random(0)
groups = {False: collections.defaultdict(list), True: collections.defaultdict(list)}
for p in quick:
    groups[bool(rows[p["id"]]["correct"])][p["pool"]].append(p)
for g in groups.values():
    for k in g: rng.shuffle(g[k])
lite, turn = [], False
while len(lite) < 32 and any(any(v) for g in groups.values() for v in g.values()):
    g = groups[turn] if any(groups[turn].values()) else groups[not turn]
    k = max(g, key=lambda k: len(g[k]))
    lite.append(g[k].pop()); turn = not turn
lite.sort(key=lambda p: p["id"])
for name, rs in (("final_v2", final), ("dev_v2", dev), ("dev_lite_v2", lite)):
    with open(f"data/{name}.jsonl", "w") as f:
        for p in rs:
            f.write(json.dumps({k: v for k, v in p.items() if k != "suite"}) + "\n")
    acc = [rows[p["id"]]["correct"] for p in rs if p["id"] in rows]
    print(name, len(rs), "uncapped starter acc %.3f" % (sum(acc) / len(acc)),
          collections.Counter(p["pool"].split("-")[0] for p in rs).most_common(6))
