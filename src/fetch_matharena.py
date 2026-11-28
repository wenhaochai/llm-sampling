"""Fetch MathArena final-answer sets (vis node). data/raw/ma_<name>.jsonl."""
import json, os
from datasets import load_dataset
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/raw")
NAMES = ["apex_2025", "apex-shortlist", "hmmt_nov_2025", "brumo_2025", "cmimc_2025", "smt_2025", "smallmath",
         "project_euler", "arxivmath-1225", "arxivmath-0126", "arxivmath-0226", "arxivmath-0326", "arxivmath-0426",
         "arxivmath-0526", "arxivmath-0626", "arxivmath-0826", "arxivmath-0926", "arxivmath-1026", "aime_2026",
         "hmmt_feb_2026", "aime_2025", "hmmt_feb_2025"]
for n in NAMES:
    try:
        dd = load_dataset("MathArena/" + n)
        split = "train" if "train" in dd else list(dd)[0]
        ds = dd[split]
        with open(os.path.join(OUT, f"ma_{n}.jsonl"), "w") as f:
            for r in ds:
                f.write(json.dumps({k: (v if isinstance(v, (str, int, float, list, dict, type(None))) else str(v))
                                    for k, v in r.items() if k != "image"}) + "\n")
        print(f"{n}: {len(ds)} rows, {ds.column_names}", flush=True)
    except Exception as e:
        print(f"{n}: FAILED {type(e).__name__}: {str(e)[:150]}", flush=True)
