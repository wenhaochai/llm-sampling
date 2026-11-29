"""Baseline accuracy-compute frontier of Snowball-67B-A2B base per suite (dev lite, dev, final).

Data: results/frontier/frontier.json from src/frontier_fit.py over results/frontier_snowball (wq w5763: 16 samples per
problem, Problem/Solution prompt, T=1.0, <=8,192 tokens). Each (k, L) point is majority voting over k of the 16 samples
cut at L tokens, accuracy and forward tokens in expectation over random k-subsets; tokens = prompt once + k x mean
min(generated, L), summed over the suite's problems, here without the 8 engine start-ups (8 x 72,982). The frontier is
the running maximum of accuracy over tokens (a step). The starter is k = 1 with no cut.
Output: figs/frontier_snowball.{pdf,png}.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "plotlib"))
from style import *
import matplotlib.ticker

START = 8 * 72982
res = json.load(open(HERE.parent / "results/frontier/frontier.json"))
apply_style()
names = [("lite", "Dev lite"), ("full", "Dev"), ("final", "Final")]
fig, axes = canvas(rows=3, cols=1, width=WIDTH_POST, panel_height=1.15, title="Majority-vote frontier of Snowball-67B-A2B base",
                   legend=[("Frontier", BLUE, "line"), ("Starter", STRONG[1], "dot")], quantity="Accuracy",
                   xlabel="Forward tokens without engine start-up")
for ax, (key, label) in zip(axes.flat, names):
    pts = sorted(((p["tokens"] - START, p["accuracy"]) for p in res[key]["all"]), key=lambda t: t[0])
    xs, ys, best = [], [], -1
    for t, a in pts:
        if a > best:
            xs.append(t); ys.append(a); best = a
    xs.append(max(t for t, _ in pts) * 1.3); ys.append(best)
    ax.step(xs, ys, where="post", color=BLUE, lw=1.4)
    s = next(p for p in res[key]["all"] if p["k"] == 1 and p["L"] == max(q["L"] for q in res[key]["all"]))
    ax.plot([s["tokens"] - START], [s["accuracy"]], "o", color=STRONG[1], ms=4.5, zorder=5)
    ax.set_xscale("log")
    lo, hi = min(xs), max(xs)
    ticks = [t for t in (1e4, 1e5, 1e6, 1e7) if lo / 1.5 <= t <= hi * 1.5]
    ax.set_xticks(ticks, [{1e4: "10k", 1e5: "100k", 1e6: "1M", 1e7: "10M"}[t] for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(lo / 1.3, hi)
    ax.set_ylim(0, 0.8)
    y_values(ax, [0, 0.2, 0.4, 0.6, 0.8], "{:.1f}")
    room(ax)
    panel_label(ax, label)
save(fig, HERE / "frontier_snowball")
