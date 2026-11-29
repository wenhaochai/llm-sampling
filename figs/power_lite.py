"""Power sampling against the majority-vote frontier on dev lite (Snowball-67B-A2B base).

Frontier: results/frontier/frontier.json (lite), as in figs/frontier_snowball.py (start-up not counted). Power sampling:
results/power/lite_s{3,10}.json (ref_solutions/power through src/judge_local.py, wq w5821: alpha 4, 16 blocks of 192
tokens, 3 or 10 MCMC steps per block). The starter is the frontier's k = 1, no-cut point. One sample at temperature 0.25
(power sampling's proposal): results/power/lowtemp_dev_lite.json (ref_solutions/lowtemp, wq w5829).
Output: figs/power_lite.{pdf,png}.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "plotlib"))
from style import *
import matplotlib.ticker

res = json.load(open(HERE.parent / "results/frontier/frontier.json"))["lite"]
apply_style()
fig, axes = canvas(rows=1, cols=1, width=WIDTH_POST, panel_height=2.2, title="Power sampling on dev lite",
                   legend=[("Majority-vote frontier", BLUE, "line"), ("Starter", STRONG[1], "dot"),
                           ("Power sampling", STRONG[3], "dot"), ("One sample at T = 0.25", STRONG[2], "dot")],
                   quantity="Accuracy", xlabel="Forward tokens")
ax = axes.flat[0]
pts = sorted((p["tokens"], p["accuracy"]) for p in res["all"])
xs, ys, best = [], [], -1
for t, a in pts:
    if a > best:
        xs.append(t); ys.append(a); best = a
xs.append(1.2e6); ys.append(best)
ax.step(xs, ys, where="post", color=BLUE, lw=1.4)
s = next(p for p in res["all"] if p["k"] == 1 and p["L"] == max(q["L"] for q in res["all"]))
ax.plot([s["tokens"]], [s["accuracy"]], "o", color=STRONG[1], ms=5, zorder=5)
pw = [json.load(open(HERE.parent / f"results/power/lite_s{k}.json")) for k in (3, 10)]
ax.plot([r["forward_tokens"] for r in pw], [r["accuracy"] for r in pw], "o", color=STRONG[3], ms=5, zorder=5)
lt = json.load(open(HERE.parent / "results/power/lowtemp_dev_lite.json"))
ax.plot([lt["forward_tokens"]], [lt["accuracy"]], "o", color=STRONG[2], ms=5, zorder=5)
ax.set_xscale("log")
ax.set_xticks([1e4, 1e5, 1e6], ["10k", "100k", "1M"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlim(min(xs) / 1.3, 1.2e6)
ax.set_ylim(0, 0.8)
y_values(ax, [0, 0.2, 0.4, 0.6, 0.8], "{:.1f}")
room(ax)
save(fig, HERE / "power_lite")
