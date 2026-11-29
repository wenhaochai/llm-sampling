"""Reference methods against the temperature majority-vote frontier on final (100 problems, Snowball-67B-A2B base).

Frontier: results/frontier/frontier.json (final; T in 0.25, 0.5, 0.75, 1.0, k = 1..16, length cuts; start-up not
counted). Power sampling: results/power/final_s3.json (alpha 4, 3 MCMC steps, wq w5838). One sample at T = 0.25:
results/power/lowtemp_final.json. Adaptive self-consistency: results/frontier/adaptive_final.json (src/adaptive_sim.py,
offline from the x16 banks), its Pareto set drawn. Output: figs/methods_final.{pdf,png}.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "plotlib"))
from style import *
import matplotlib.ticker

R = HERE.parent / "results"
fr = json.load(open(R / "frontier/frontier.json"))["final"]
apply_style()
fig, axes = canvas(rows=1, cols=1, width=WIDTH_POST, panel_height=2.2, title="Sampling methods on final",
                   legend=[("Majority-vote frontier", BLUE, "line"), ("Adaptive voting", STRONG[3], "dot"),
                           ("Power sampling", STRONG[1], "dot"), ("One sample at T = 0.25", STRONG[2], "dot")],
                   quantity="Accuracy", xlabel="Forward tokens")
ax = axes.flat[0]
xs = [p[0] for p in fr["points"]] + [3e6]; ys = [p[1] for p in fr["points"]] + [fr["points"][-1][1]]
ax.step(xs, ys, where="post", color=BLUE, lw=1.4)
ad = json.load(open(R / "frontier/adaptive_final.json"))
best, par = -1, []
for r in sorted(ad, key=lambda r: r["tokens"]):
    if r["acc"] > best:
        par.append(r); best = r["acc"]
ax.plot([r["tokens"] for r in par], [r["acc"] for r in par], "o", color=STRONG[3], ms=4, zorder=5)
pw = json.load(open(R / "power/final_s3.json"))
ax.plot([pw["forward_tokens"]], [pw["accuracy"]], "o", color=STRONG[1], ms=5, zorder=5)
lt = json.load(open(R / "power/lowtemp_final.json"))
ax.plot([lt["forward_tokens"]], [lt["accuracy"]], "o", color=STRONG[2], ms=5, zorder=5)
ax.set_xscale("log")
ax.set_xticks([1e5, 1e6], ["100k", "1M"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlim(min(xs) / 1.3, 3e6)
ax.set_ylim(0.2, 0.8)
y_values(ax, [0.2, 0.4, 0.6, 0.8], "{:.1f}")
room(ax)
save(fig, HERE / "methods_final")
