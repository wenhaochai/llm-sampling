"""M0 analysis: per-problem pass rate (8 samples) and length, by pool and smallmath level. Writes results/m0_problems.jsonl."""
import gzip, json, glob, collections, statistics as st
pool = {json.loads(l)["id"]: json.loads(l) for l in open("data/pool_v1.jsonl")}
by = collections.defaultdict(list)
for f in glob.glob("results/measure_v1/shard*.c*.jsonl.gz"):
    for l in gzip.open(f, "rt"):
        r = json.loads(l); by[r["id"]].append(r)
rows = []
for pid, ss in by.items():
    p = pool[pid]
    rows.append(dict(id=pid, pool=p["pool"], level=p.get("level"), n=len(ss), pass_rate=sum(s["correct"] for s in ss) / len(ss),
                     mean_tok=st.mean(s["n_tok"] for s in ss), cut=sum(s["finish"] == "length" for s in ss) / len(ss),
                     no_box=sum(s["pred"] is None for s in ss) / len(ss),
                     int_answer=p["answer"].lstrip("-").isdigit()))
with open("results/m0_problems.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(f"problems {len(rows)} / {len(pool)}, samples {sum(r['n'] for r in rows)}")
def summ(name, rs):
    pr = [r["pass_rate"] for r in rs]
    band = sum(0.1 <= x <= 0.9 for x in pr); zero = sum(x == 0 for x in pr); one = sum(x == 1 for x in pr)
    print(f"{name:18s} n={len(rs):4d} pass={st.mean(pr):.3f} band[.1,.9]={band:4d} zero={zero:4d} all={one:4d} "
          f"tok={st.mean(r['mean_tok'] for r in rs):7.0f} cut={st.mean(r['cut'] for r in rs):.3f}")
g = collections.defaultdict(list)
for r in rows: g[r["pool"]].append(r)
for k in sorted(g): summ(k, g[k])
sm = [r for r in rows if r["pool"] == "smallmath"]
for lv in range(1, 7): summ(f"smallmath L{lv}", [r for r in sm if r["level"] == lv])
summ("ALL", rows)
