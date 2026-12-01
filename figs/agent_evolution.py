"""Agent run evolution on the accuracy-compute plane: the majority-vote frontier of the call's suite (best accuracy at
or below each forward-token count, four temperatures) as a step line, and each train call of the run as a dot at its
accuracy and forward tokens, numbered in call order (owner 2026-11-30 chose this over a best-so-far score chart).
Score of a call = 100 x (its accuracy - the frontier at its tokens), printed per call.

    python figs/agent_evolution.py RUN_ID [NAME]      (a vis node; matplotlib env)
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from style import *

RUNS = Path("/scratch/gpfs/KARTHIKN/wc9403/project/pumpkin-della-lease/.pumpkin/runs")
SUITE = {"lite": "lite", "dev": "full", "full": "full", "final": "final"}
RED = STRONG[1]


def frontier_at(points, tokens):
    ok = [p["accuracy"] for p in points if p["tokens"] <= tokens]
    return max(ok) if ok else 0.0


def calls(run, fr):
    out = []
    for line in open(RUNS / run / "log.jsonl"):
        if '"call_returned"' not in line:
            continue
        ev = json.loads(line)["event"]
        r = {x["name"]: x["value"] for x in ev.get("returned", [])}
        if "accuracy" not in r:
            continue
        s = SUITE[r["suite"]]
        f = frontier_at(fr[s]["all"], r["forward_tokens"])
        out.append({"job": ev["job"], "suite": s, "accuracy": r["accuracy"], "tokens": r["forward_tokens"],
                    "frontier": f, "score": 100 * (r["accuracy"] - f), "changed": r.get("changed_files")})
    return out


def step_line(points, hi):
    xs, ys, best = [], [], -1
    for t, acc in sorted((p["tokens"], p["accuracy"]) for p in points):
        if acc > best:
            if xs:
                xs.append(t); ys.append(best)
            xs.append(t); ys.append(acc); best = acc
    xs.append(hi); ys.append(best)
    return xs, ys


def main():
    run = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "agent_evolution"
    fr = json.load(open(HERE.parent / "results/frontier/frontier.json"))
    rows = [r for r in calls(run, fr) if r["suite"] == "lite"]
    for r in rows:
        print(json.dumps(r))
    pts = fr["lite"]["all"]
    lo, hi = 1e4, 6e5
    apply_style()
    fig, axes = canvas(1, 1, width=WIDTH_POST, panel_height=2.0, title='Agent run 5',
                       legend=[('Majority-vote frontier', BLUE, 'line'), ('Train call', RED, 'dot')],
                       quantity='Accuracy', xlabel='Forward tokens', title_pt=9.2, tick_pt=TEXT_PT, side=0.10)
    ax = axes[0][0] if hasattr(axes[0], '__len__') else axes[0]
    ax.set_xscale('log')
    xs, ys = step_line(pts, hi)
    ax.plot(xs, ys, color=BLUE, lw=1.6, drawstyle='default')
    dots(ax, [r["tokens"] for r in rows], [r["accuracy"] for r in rows], RED, size=26)
    for i, r in enumerate(rows):
        ax.annotate(str(i + 1), (r["tokens"], r["accuracy"]), xytext=(5, -2), textcoords='offset points',
                    fontsize=TEXT_PT, color=tone('red', 700), ha='left', va='top')
    ax.set_xlim(lo, hi)
    ax.set_xticks([1e4, 3e4, 1e5, 3e5])
    ax.set_xticklabels(['10k', '30k', '100k', '300k'])
    ax.minorticks_off()
    ax.set_ylim(0, 0.72)
    y_values(ax, [0, 0.2, 0.4, 0.6], '{:.1f}')
    panel_label(ax, 'Dev lite')
    save(fig, HERE / name)


if __name__ == "__main__":
    main()
