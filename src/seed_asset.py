"""Seed Pumpkin-lease's asset cache with a model from its local HF snapshot, as AssetCache would leave a fetch:
<cache>/<digest>/<path> per file, each checked against its pinned size and SHA-256, directories read-only. Used when a
large fetch from Hugging Face drops its connection (AssetCache has no resume).
  seed_asset.py DIGEST [snowball|inkling]   (default inkling)"""
import hashlib, json, os, shutil, sys
DIGEST = sys.argv[1]
CACHE = "/scratch/gpfs/KARTHIKN/wc9403/project/Pumpkin-lease/assets"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "inkling"
HUB = "/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface/hub/"
if MODEL == "snowball":
    SNAP = HUB + "models--open-athena--snowball-67b-a2b-base-262k-qk175/snapshots/11c9430da3075ef4596f92ee0af142d9d08215c1"
    PINS = "/scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/task_src/pins/snowball_base_files.txt"
    files = [dict(path=p, size=int(sz), sha256=h) for p, sz, h in (l.split() for l in open(PINS))]
else:
    SNAP = HUB + "models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
    PINS = "/scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/task_src/pins/inkling_files.json"
    files = [f for f in json.load(open(PINS)) if not f["path"].startswith(".")]
entry, stage = os.path.join(CACHE, DIGEST), os.path.join(CACHE, f".{DIGEST}.seed")
assert not os.path.exists(entry), "entry exists"
shutil.rmtree(stage, ignore_errors=True)
for f in files:
    src = os.path.realpath(os.path.join(SNAP, f["path"]))
    dst = os.path.join(stage, f["path"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    h = hashlib.sha256()
    with open(src, "rb") as i, open(dst, "wb") as o:
        while chunk := i.read(1 << 24):
            h.update(chunk); o.write(chunk)
    assert os.path.getsize(dst) == f["size"], f["path"]
    assert h.hexdigest() == f["sha256"], f"{f['path']} sha256 {h.hexdigest()} != {f['sha256']}"
    os.chmod(dst, 0o444)
    print("ok", f["path"], flush=True)
for root, dirs, _ in os.walk(stage, topdown=False):
    for d in dirs:
        os.chmod(os.path.join(root, d), 0o555)
os.chmod(stage, 0o555)
os.rename(stage, entry)
print("seeded", entry)
