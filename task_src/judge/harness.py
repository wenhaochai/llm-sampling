"""Run a submission end to end and score it (task llm_sampling).

run(tree, problems, budget_tokens, wall_seconds, model_path, work) -> dict
  tree    the patched repository: `vllm/` (the editable vLLM package, meter installed) and `task/solve.py`.
  The run directory gets the tree's vllm/ with the installed package's compiled extensions linked in, so `import vllm`
  loads the patched Python code over the pinned binaries. The supervisor (this process, outside the submission's process
  group) polls the meter files every 0.25 s and kills the group when the summed count passes the budget, or at the wall
  limit. Answers reported before the stop are graded; unreported problems score 0.
"""
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grade import grade  # noqa: E402


def compose_vllm(tree, base_vllm, dest):
    """dest/vllm = tree/vllm with every compiled file of the installed package (.so) linked in where the tree has none."""
    shutil.copytree(Path(tree) / "vllm", dest / "vllm", symlinks=False, ignore=shutil.ignore_patterns("__pycache__"))
    for so in Path(base_vllm).rglob("*.so"):
        rel = so.relative_to(base_vllm)
        t = dest / "vllm" / rel
        if not t.exists():
            t.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(so, t)


def meter_total(prefix):
    total = 0
    for f in glob.glob(prefix + ".*"):
        if f.endswith(".tmp"):
            continue
        try:
            total += int(open(f).read().strip() or 0)
        except (OSError, ValueError):
            pass
    return total


def run(tree, problems, budget_tokens, wall_seconds, model_path, work, base_vllm, log=None):
    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    (work / "run").mkdir(parents=True)
    compose_vllm(tree, base_vllm, work / "run")
    shutil.copytree(Path(tree) / "task", work / "run" / "task")
    (work / "problems.json").write_text(json.dumps([p["problem"] for p in problems]))
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(work / "run"), "JUDGE_TREE": str(work / "run"), "JUDGE_PROBLEMS": str(work / "problems.json"),
        "JUDGE_ANSWERS": str(work / "answers.jsonl"), "JUDGE_MODEL": model_path,
        "JUDGE_METER_FILE": str(work / "meter"), "PYTHONDONTWRITEBYTECODE": "1",
    })
    t0 = time.monotonic()
    logf = open(log or work / "run.log", "w")
    proc = subprocess.Popen([sys.executable, "-u", str(HERE / "entry.py")], env=env, cwd=work / "run",
                            stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    stop, peak = None, 0
    while proc.poll() is None:
        used = meter_total(str(work / "meter"))
        peak = max(peak, used)
        if used > budget_tokens:
            stop = "budget"
        elif time.monotonic() - t0 > wall_seconds:
            stop = "wall"
        if stop:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            break
        time.sleep(0.25)
    time.sleep(0.6)
    used = max(peak, meter_total(str(work / "meter")))
    answers = {}
    if (work / "answers.jsonl").exists():
        for line in open(work / "answers.jsonl"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue          # a line cut by the stop
            answers[r["i"]] = r["text"]
    per = []
    for i, p in enumerate(problems):
        pred, ok = grade(answers.get(i, ""), p["answer"])
        per.append({"id": p["id"], "reported": i in answers, "pred": pred, "correct": ok})
    acc = sum(r["correct"] for r in per) / max(len(per), 1)
    return {"accuracy": acc, "score": 100 * acc, "forward_tokens": used, "budget_tokens": budget_tokens,
            "stopped": stop, "exit_code": proc.returncode, "seconds": time.monotonic() - t0,
            "reported": sum(r["reported"] for r in per), "problems": len(per), "per_item": per}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--problems", required=True, help="jsonl with id, problem, answer")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--wall", type=float, default=7200)
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--base_vllm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    probs = [json.loads(l) for l in open(a.problems)][: a.limit or None]
    res = run(a.tree, probs, a.budget, a.wall, a.model, a.work, a.base_vllm)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_item"}))
