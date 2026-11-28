"""data/dev_lite_v1.jsonl: 32 problems of dev_v1 for quick iteration. Filter from M0 (results/m0_problems.jsonl):
starter pass rate in [0.25, 0.75] (most informative per item) and at most 1 of 8 samples cut at 32k (runs end quickly);
then a round-robin over sets (fixed seed) so no set dominates."""
import json, random, collections, statistics as st
m0 = {json.loads(l)["id"]: json.loads(l) for l in open("results/m0_problems.jsonl")}
dev = [json.loads(l) for l in open("data/dev_v1.jsonl")]
cand = [p for p in dev if m0[p["id"]]["cut"] <= 0.125 and 0.25 <= m0[p["id"]]["pass_rate"] <= 0.75]
rng = random.Random(0)
by = collections.defaultdict(list)
for p in cand:
    by[p["pool"]].append(p)
for k in by:
    rng.shuffle(by[k])
lite = []
while len(lite) < 32 and any(by.values()):
    for k in sorted(by, key=lambda k: -len(by[k])):
        if by[k] and len(lite) < 32:
            lite.append(by[k].pop())
lite.sort(key=lambda p: p["id"])
r = [m0[p["id"]] for p in lite]
print(f"candidates {len(cand)}, lite {len(lite)}, pass {st.mean(x['pass_rate'] for x in r):.3f}, "
      f"mean tok {st.mean(x['mean_tok'] for x in r):.0f}, max tok {max(x['mean_tok'] for x in r):.0f}")
print(collections.Counter(p["pool"] for p in lite).most_common())
with open("data/dev_lite_v1.jsonl", "w") as f:
    for p in lite:
        f.write(json.dumps(p) + "\n")
