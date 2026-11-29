"""Per-problem M0c stats for Snowball-67B-A2B base (wq w5757, results/m0c_snowball): pass rate over 8 samples, share cut
at 4,096 tokens, mean generated tokens. Output: results/m0c_problems.jsonl."""
import collections, glob, gzip, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pool = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data/pool_v2.jsonl"))}
by = collections.defaultdict(list)
for f in glob.glob(os.path.join(ROOT, "results/m0c_snowball/rank*.c*.jsonl.gz")):
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        by[r["id"]].append(r)
with open(os.path.join(ROOT, "results/m0c_problems.jsonl"), "w") as f:
    for pid, v in by.items():
        p = pool[pid]
        f.write(json.dumps(dict(id=pid, pool=p["pool"], level=p.get("level"), n=len(v),
                                pass_rate=sum(r["correct"] for r in v) / len(v),
                                cut=sum(r["finish"] == "length" for r in v) / len(v),
                                mean_tok=sum(r["n_tok"] for r in v) / len(v))) + "\n")
print(len(by))
