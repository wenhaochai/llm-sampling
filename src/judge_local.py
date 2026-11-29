"""Run the llm_sampling judge's candidate side locally on 8 GPUs, to see where the meter's tokens come from.

Builds <work> as the judge's machine has it: run/vllm (the env's vLLM laid out by the judge's prepare.py: plain copy,
meter call, Worker pause wrappers), run/task (the starter), runner/, problems.json (dev lite), out/; then runs
runner/supervise.py with no token cap. A sampler thread records every meter file (one per process that ran the model)
every 2 s into <work>/meter_timeline.jsonl. Prints answers, run.json and the per-process meter at the end.
    python src/judge_local.py --work /path/to/tmp [--suite dev_lite]
"""
import argparse, glob, importlib.util, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

TASK = Path("/scratch/gpfs/KARTHIKN/wc9403/project/fcs2-llm-sampling/tasks/llm_sampling")
ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--suite", default="dev_lite")
ap.add_argument("--wall", type=float, default=1500)
ap.add_argument("--task-dir", default=str(TASK / "repo/task"), help="the submission's task/ (default: the starter)")
ap.add_argument("--env", nargs="*", default=[], help="KEY=VALUE pairs for solve()'s environment")
a = ap.parse_args()
work = Path(a.work)
shutil.rmtree(work, ignore_errors=True)
spec = importlib.util.spec_from_file_location("prep", TASK / "judge/runner/prepare.py")
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
import vllm
prep._copy_plain(Path(os.path.dirname(vllm.__file__)), work / "run" / "vllm")
prep._copy_plain(Path(a.task_dir), work / "run" / "task")
os.environ.update(dict(kv.split("=", 1) for kv in a.env))
shutil.copytree(TASK / "judge/runner", work / "runner")
shutil.copyfile(work / "runner/_judge_meter.py", work / "run/vllm/_judge_meter.py")
loop = work / "run/vllm" / prep.LOOP; t = loop.read_text(); assert t.count(prep.ANCHOR) == 1
loop.write_text(t.replace(prep.ANCHOR, prep.METER_CALL + prep.ANCHOR))
w = work / "run/vllm" / prep.WORKER; w.write_text(w.read_text() + prep.PAUSE)
probs = [json.loads(l)["problem"] for l in open(TASK / "judge/data" / f"{a.suite}.jsonl")]
(work / "problems.json").write_text(json.dumps(probs)); (work / "out").mkdir()
os.symlink(os.path.realpath(os.path.expanduser(
    "/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface/hub/models--open-athena--snowball-67b-a2b-base-262k-qk175/snapshots/11c9430da3075ef4596f92ee0af142d9d08215c1")),
    work / "model")
# supervise.py passes /opt/frontier/model; point it at the snapshot instead
sv = work / "runner/supervise.py"; sv.write_text(sv.read_text().replace('"/opt/frontier/model"', repr(str(work / "model"))))

stop = threading.Event()
def sample():
    with open(work / "meter_timeline.jsonl", "w") as f:
        t0 = time.time()
        while not stop.is_set():
            row = {"t": round(time.time() - t0, 1)}
            for m in glob.glob(str(work / "meter/run/m.*")):
                if not m.endswith(".tmp"):
                    try:
                        row[m.rsplit(".", 1)[1]] = int(open(m).read().strip() or 0)
                    except (OSError, ValueError):
                        pass
            f.write(json.dumps(row) + "\n"); f.flush()
            time.sleep(2)
th = threading.Thread(target=sample, daemon=True); th.start()
rc = subprocess.call([sys.executable, str(work / "runner/supervise.py"), str(work), str(10 ** 12), str(a.wall), "run"])
stop.set(); th.join()
out = work / "out/run"
answers = [json.loads(l) for l in open(out / "answers.jsonl")] if (out / "answers.jsonl").exists() else []
print("rc", rc, "answers", len(answers), "run.json", (out / "run.json").read_text() if (out / "run.json").exists() else None)
rows = [json.loads(l) for l in open(work / "meter_timeline.jsonl")]
print("last meter per pid:", {k: v for k, v in rows[-1].items()} if rows else None)
for r in rows[:: max(1, len(rows) // 25)]:
    print(r["t"], sum(v for k, v in r.items() if k != "t"), len(r) - 1)
# offline score, as the judge computes it
sys.path.insert(0, str(TASK / "judge"))
from grade import grade
gold = [json.loads(l) for l in open(TASK / "judge/data" / f"{a.suite}.jsonl")]
last = {}
for r in answers:
    last[r["i"]] = r["text"]
acc = sum(grade(last.get(i, ""), g["answer"])[1] for i, g in enumerate(gold)) / len(gold)
key = {"dev_lite": "lite", "dev": "full", "final": "final"}[a.suite]
pts = json.load(open(TASK / "judge/data/frontier.json"))[key]["points"]
import math
def F(T):
    if T < pts[0][0]: return 0.0
    for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
        if T <= t1: return a0 + (a1 - a0) * (math.log(T) - math.log(t0)) / (math.log(t1) - math.log(t0))
    return pts[-1][1]
T = json.loads((out / "run.json").read_text())["forward_tokens"]
res = dict(suite=a.suite, accuracy=acc, forward_tokens=T, frontier=F(T), score=100 * (acc - F(T)), cap=pts[-1][0],
           over_cap=T > pts[-1][0], env=a.env, task_dir=a.task_dir)
print("SCORE", json.dumps(res)); (work / "score.json").write_text(json.dumps(res))
print("solve.log tail:"); os.system(f"tail -c 3000 {out}/solve.log")
