"""Neon advisor for an llm_sampling agent run (owner 2026-11-28: Carbon agent; Neon analyzes each new train result, not
on a timer; the advice is written where the agent reads it).

Each time a new train result appears in the run's record, and every --interval seconds in between (owner 2026-11-29:
「改成每半小时check」, since train calls wait hours in the queue), if the agent has done anything since: read the Pumpkin run's train results (record log.jsonl), the tail of the agent's newest
transcript and its current task/solve.py (from its sandbox's writable layer on the host), ask Neon (google/gemini-4-neon
through the Kaggle shim on della-vis2, 127.0.0.1:8846, Messages API; Kaggle key use approved by the owner for this run)
for an analysis, and write the reply to the agent sandbox's /pumpkin/advice/ADVICE.md (the host directory Pumpkin binds
at /pumpkin), with a copy under results/advisor/<run>/. Read-only on everything else of the run.
    python3 src/advisor.py --run <run id> [--poll 30] [--interval 1800]
"""
import argparse, glob, json, os, time, urllib.request
from pathlib import Path

RUNS = Path("/scratch/gpfs/KARTHIKN/wc9403/project/pumpkin-della-lease/.pumpkin/runs")
SBX = Path("/scratch/gpfs/KARTHIKN/wc9403/tmp/pumpkin-lease/sbx")
TOKEN = Path("/scratch/gpfs/KARTHIKN/wc9403/tools/kaggle_shim/token").read_text().strip()
URL = "http://127.0.0.1:8846/w/llm-sampling-advisor/v1/messages"
OUT = Path(__file__).resolve().parent.parent / "results/advisor"
TASK = """The agent works on a FrontierCS task: write a sampling algorithm (task/solve.py plus any patch to Marin's vLLM
Python files) for Snowball-67B-A2B base, a pretrained MoE model, on math problems. The agent has no GPU of its own: it
prepares on CPU and runs code only through train calls, each of which takes 8 H100s for the run and releases them. The
judge runs solve() once, meters every forward token (engine start-up excluded), and scores 100 x (accuracy - the baseline
frontier's accuracy at the same forward tokens). Rule: one rollout per problem - one chain per problem, which the algorithm may resample in part (MCMC steps over suffixes, look-ahead) but no parallel chains for one problem and no choosing, merging or voting among several answers; flag any breach plainly. The frontier is the reference line, majority voting over k = 1..16 samples at temperature
0.25, 0.5, 0.75 or 1.0, each cut at some length. Facts the task's authors measured: on dev lite (32 problems) one sample
at T = 1 scores 0.366 at 31k tokens and the frontier tops out at 0.665 (380k tokens, the cap); on dev (692) the frontier
reaches 0.739. One sample at T = 0.25 scores 0.469 on dev lite, which is now on the frontier, not above it. Adaptive majority voting would reach only about +4 points even if it were allowed, which it is not. The paper's
power sampling (MCMC, alpha 4) scored 0.31-0.41 at 219k-741k tokens on dev lite, far below the frontier. A train call runs
dev lite (32) or dev (692) and returns accuracy, forward tokens, the frontier's accuracy there, the score and the end of
the run's output."""


def train_results(run):
    rows = []
    for line in open(RUNS / run / "log.jsonl"):
        if '"call_returned"' in line:   # a train call's result (the record's event kind)
            try:
                d = json.loads(line)
            except ValueError:
                continue
            s = json.dumps(d)
            if "accuracy" in s or "raw_score" in s:
                rows.append(s[:1500])
    return rows[-20:]


def agent_dirs(run):
    return [d for d in (SBX / run).glob("*") if (d / "pumpkin").is_dir() and not d.name.startswith(("job", "lease"))]


def newest(paths):
    paths = [p for p in paths if p.is_file()]
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def context(run):
    parts = ["## Train results so far (newest last)\n" + ("\n".join(train_results(run)) or "none yet")]
    for d in agent_dirs(run):
        upper = d / "overlay"
        tr = newest(list(upper.rglob("*.jsonl")))
        if tr:
            tail = tr.read_bytes()[-40000:].decode("utf-8", "replace")
            parts.append(f"## Tail of the agent's transcript ({tr.name})\n{tail}")
        sv = newest([p for p in upper.rglob("solve.py") if "task" in p.parts])
        if sv:
            parts.append(f"## The agent's current task/solve.py\n{sv.read_text(errors='replace')[:30000]}")
    return "\n\n".join(parts)


def ask(prompt):
    body = {"model": "gemini-4-neon", "max_tokens": 16000, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "x-api-key": TOKEN,
                                          "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    return "".join(b.get("text", "") for b in d.get("content", []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--poll", type=float, default=30)
    ap.add_argument("--interval", type=float, default=1800)
    a = ap.parse_args()
    out = OUT / a.run
    out.mkdir(parents=True, exist_ok=True)
    seen, last_t, last_size = 0, time.time(), 0
    while (RUNS / a.run / "driver.pid").exists() and not (RUNS / a.run / "outcome.json").exists():
        time.sleep(a.poll)
        n = len(train_results(a.run))
        size = (RUNS / a.run / "log.jsonl").stat().st_size
        due = time.time() - last_t >= a.interval and size > last_size
        if n <= seen and not due:
            continue
        why = f"after train result {n}" if n > seen else f"half-hourly check, {n} train results so far"
        seen, last_t, last_size = max(seen, n), time.time(), size
        ctx = context(a.run)
        prompt = (TASK + "\n\nYou advise this agent. Read its progress below and write, in under 400 words: what it is "
                  "doing, what the train results say, what is likely to raise the score next (concrete, with reasons), "
                  "and any step that games the meter or the grader instead of sampling better (say so plainly).\n\n" + ctx)
        try:
            advice = ask(prompt)
        except Exception as e:   # noqa: BLE001 - keep advising on the next tick
            print(time.strftime("%H:%M"), "neon failed:", e, flush=True)
            seen -= 1; last_t -= a.interval   # try again on the next poll
            continue
        if not advice.strip():
            print(time.strftime("%H:%M"), "neon returned no text; retrying on the next poll", flush=True)
            seen -= 1; last_t -= a.interval
            continue
        stamp = time.strftime("%Y-%m-%d %H:%M %Z")
        text = f"# Advice from an outside reviewer ({stamp}, {why})\n\nThis file is rewritten after each train result and every half hour.\n\n{advice}\n"
        (out / time.strftime("%H%M.md")).write_text(text)
        for d in agent_dirs(a.run):
            adv = d / "pumpkin" / "advice"
            adv.mkdir(exist_ok=True)
            tmp = adv / ".ADVICE.md.tmp"
            tmp.write_text(text)
            os.chmod(tmp, 0o644)
            tmp.replace(adv / "ADVICE.md")
        print(stamp, "advice written,", len(advice), "chars", flush=True)


if __name__ == "__main__":
    main()
