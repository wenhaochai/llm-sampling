"""Fetch candidate math pools (run on a vis node). Writes data/raw/<name>.jsonl with whatever columns the source has."""
import json, os, sys
from datasets import load_dataset

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/raw")
POOLS = {
    "aime_1983_2024": ("di-zhang-fdu/AIME_1983_2024", None, "train"),
    "aime_2025": ("MathArena/aime_2025", None, "train"),
    "aime_2026": ("MathArena/aime_2026", None, "train"),
    "hmmt_feb_2025": ("MathArena/hmmt_feb_2025", None, "train"),
    "hmmt_feb_2026": ("MathArena/hmmt_feb_2026", None, "train"),
    "beyond_aime": ("ByteDance-Seed/BeyondAIME", None, "test"),
    "omni_math": ("KbsdJames/Omni-MATH", None, "test"),
}
for name, (repo, cfg, split) in POOLS.items():
    try:
        ds = load_dataset(repo, cfg, split=split)
        with open(os.path.join(OUT, name + ".jsonl"), "w") as f:
            for r in ds:
                f.write(json.dumps({k: (v if isinstance(v, (str, int, float, list, dict, type(None))) else str(v)) for k, v in r.items()}) + "\n")
        print(f"{name}: {len(ds)} rows, columns {ds.column_names}", flush=True)
    except Exception as e:
        print(f"{name}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
