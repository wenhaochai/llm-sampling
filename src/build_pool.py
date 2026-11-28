"""Build data/pool_v1.jsonl: final-answer competition and research problems for the Inkling 2 Mini measurement.
Every MathArena final-answer set we fetched (all answer types; graded by src/grade.py), BeyondAIME, a sample of old
AIME and of Omni-MATH (difficulty >= 6, integer answers)."""
import json, os, random, re
from collections import Counter

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
INT = re.compile(r"^-?\d+$")
SKIP = {"project_euler", "arxivmath-1026"}  # PE has no answers; arxivmath-1026 answers are free-form sets


def rows(name):
    return [json.loads(l) for l in open(os.path.join(D, "raw", name + ".jsonl"))]


def clean_int(a):
    a = str(a).strip().strip("$").replace(",", "").strip()
    return a if INT.match(a) else None


rng = random.Random(0)
out = []
for f in sorted(os.listdir(os.path.join(D, "raw"))):
    if not f.startswith("ma_"):
        continue
    name = f[3:-6]
    if name in SKIP:
        continue
    for r in rows(f[:-6]):
        if r.get("answer") in (None, ""):
            continue
        rec = dict(id=f"{name}/{r['problem_idx']}", pool=name, problem=r["problem"], answer=str(r["answer"]))
        if name == "smallmath":
            rec.update(level=int(r["level"]), source_competition=r["source_competition"])
        out.append(rec)
for i, r in enumerate(rows("beyond_aime")):
    out.append(dict(id=f"beyond_aime/{i}", pool="beyond_aime", problem=r["problem"], answer=str(r["answer"])))
old = [r for r in rows("aime_1983_2024") if clean_int(r["Answer"]) and int(r["Year"]) >= 2000]
for r in rng.sample(old, 120):
    out.append(dict(id=f"aime_old/{r['ID']}", pool="aime_old", problem=r["Question"], answer=clean_int(r["Answer"])))
omni = [(i, r) for i, r in enumerate(rows("omni_math")) if float(r["difficulty"]) >= 6 and clean_int(r["answer"])]
for i, r in rng.sample(omni, min(300, len(omni))):
    out.append(dict(id=f"omni_math/{i}", pool="omni_math", problem=r["problem"], answer=clean_int(r["answer"]),
                    difficulty=float(r["difficulty"])))
ids = [r["id"] for r in out]
assert len(ids) == len(set(ids)), "duplicate ids"
with open(os.path.join(D, "pool_v1.jsonl"), "w") as fo:
    for r in out:
        fo.write(json.dumps(r) + "\n")
print(len(out), sorted(Counter(r["pool"] for r in out).items()))
