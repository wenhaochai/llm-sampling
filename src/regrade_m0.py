"""Re-grade M0 samples with the current src/grade.py; rewrite results/m0_problems.jsonl pass rates; print changes."""
import gzip, json, glob, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grade import grade
pool = {json.loads(l)["id"]: json.loads(l) for l in open("data/pool_v1.jsonl")}
ch = 0; tot = 0; per = {}
for f in glob.glob("results/measure_v1/shard*.c*.jsonl.gz"):
    for l in gzip.open(f, "rt"):
        r = json.loads(l); tot += 1
        _, ok = grade(r["text"], pool[r["id"]]["answer"])
        ch += ok != r["correct"]
        per.setdefault(r["id"], []).append(ok)
rows = [json.loads(l) for l in open("results/m0_problems.jsonl")]
for r in rows:
    r["pass_rate_v0"] = r.get("pass_rate_v0", r["pass_rate"]); r["pass_rate"] = sum(per[r["id"]]) / len(per[r["id"]])
open("results/m0_problems.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
moved = sum(abs(r["pass_rate"] - r["pass_rate_v0"]) > 1e-9 for r in rows)
print(f"samples {tot}, grade changed {ch}, problems moved {moved}")
for k in ("final", "dev", "dev_lite"):
    ids = {json.loads(l)["id"] for l in open(f"data/{k}_v1.jsonl")}
    a = [r for r in rows if r["id"] in ids]
    print(k, len(a), "pass v0 %.3f -> %.3f" % (sum(r["pass_rate_v0"] for r in a) / len(a), sum(r["pass_rate"] for r in a) / len(a)))
