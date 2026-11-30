"""Agent run evolution: best score so far over train calls, score = 100 x (accuracy - frontier accuracy at the call's
forward tokens) on the call's suite, signed (the judge's raw_score is clipped at 0), from the run's call_returned events.

    python figs/agent_evolution.py RUN_ID [NAME]      (a vis node; matplotlib env)
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from style import *

RUNS = Path("/scratch/gpfs/KARTHIKN/wc9403/project/pumpkin-della-lease/.pumpkin/runs")
SUITE = {"lite": "lite", "dev": "full", "full": "full", "final": "final"}


def frontier_at(points, tokens):
    ok = [p["accuracy"] for p in points if p["tokens"] <= tokens]
    return max(ok) if ok else 0.0


def calls(run):
    fr = json.load(open(HERE.parent / "results/frontier/frontier.json"))
    out = []
    for line in open(RUNS / run / "log.jsonl"):
        if '"call_returned"' not in line:
            continue
        ev = json.loads(line)["event"]
        r = {x["name"]: x["value"] for x in ev.get("returned", [])}
        if "accuracy" not in r:
            continue
        f = frontier_at(fr[SUITE[r["suite"]]]["all"], r["forward_tokens"])
        out.append({"job": ev["job"], "accuracy": r["accuracy"], "tokens": r["forward_tokens"], "frontier": f,
                    "score": 100 * (r["accuracy"] - f), "changed": r.get("changed_files")})
    return out


def main():
    run = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "agent_evolution"
    rows = calls(run)
    for r in rows:
        print(json.dumps(r))
    apply_style()
    fig, axes = canvas(1, 1, width=WIDTH_POST, panel_height=1.6, title='Agent run 5',
                       legend=[('Best so far', BLUE, 'line'), ('Train call', BLUE, 'dot')],
                       quantity='Points above the frontier', xlabel='Train call', title_pt=9.2, tick_pt=TEXT_PT, side=0.10)
    ax = axes[0][0] if hasattr(axes[0], '__len__') else axes[0]
    xs = [i + 1 for i in range(len(rows))]
    ys = [r["score"] for r in rows]
    best, b = [], -1e9
    for y in ys:
        b = max(b, y); best.append(b)
    n = max(len(xs), 1)
    ax.step([0.5] + xs + [n + 0.5], [best[0]] + best + [best[-1]], where='post', color=BLUE, lw=1.6)
    dots(ax, xs, ys, BLUE)
    ax.set_xlim(0.5, n + 0.5)
    ax.set_xticks(xs)
    lo = min(ys + [-10]); hi = max(ys + [10])
    nice_y(ax, lo, hi, fmt='{:+.0f}')
    panel_label(ax, 'Dev lite')
    save(fig, HERE / name)


if __name__ == "__main__":
    main()
