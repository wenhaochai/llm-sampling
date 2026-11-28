"""Build data/pool_v0.jsonl: integer-answer competition problems for the first Inkling 2 Mini measurement."""
import json, os, random, re

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
INT = re.compile(r"^-?\d+$")


def clean(a):
    a = str(a).strip().strip("$").replace(",", "").replace("\\!", "").strip()
    a = re.sub(r"^\\boxed\{(.*)\}$", r"\1", a)
    return a if INT.match(a) else None


def rows(name):
    return [json.loads(l) for l in open(os.path.join(D, "raw", name + ".jsonl"))]


rng = random.Random(0)
out = []
for name in ["aime_2025", "aime_2026", "hmmt_feb_2025", "hmmt_feb_2026", "beyond_aime"]:
    for i, r in enumerate(rows(name)):
        a = clean(r["answer"])
        if a is not None:
            out.append(dict(id=f"{name}/{r.get('problem_idx', i)}", pool=name, problem=r["problem"], answer=a))
aime_old = [r for r in rows("aime_1983_2024") if clean(r["Answer"]) is not None]
for r in rng.sample(aime_old, 300):
    out.append(dict(id=f"aime_1983_2024/{r['ID']}", pool="aime_1983_2024", problem=r["Question"], answer=clean(r["Answer"])))
omni = [(i, r) for i, r in enumerate(rows("omni_math")) if float(r["difficulty"]) >= 5 and clean(r["answer"]) is not None]
for i, r in rng.sample(omni, 450):
    out.append(dict(id=f"omni_math/{i}", pool="omni_math", problem=r["problem"], answer=clean(r["answer"]),
                    difficulty=float(r["difficulty"])))
with open(os.path.join(D, "pool_v0.jsonl"), "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
from collections import Counter
print(len(out), Counter(r["pool"] for r in out))
