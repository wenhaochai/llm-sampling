"""Starter forward tokens per problem (calibration, wq w5642 + w5658): Inkling 2 Mini, one sample per problem at
temperature 1.0, no length cap. Forward tokens = prompt + generated - 1 (C0). Problems ranked within each suite; x is
the rank as a fraction of the suite. One dev problem (omni_math/3828) did not finish and is left out.
Data: results/calibrate/done/{c*.jsonl,p*.json}. Output: calib_tokens.pdf/.png."""
import glob, json
from pathlib import Path
from style import *

HERE = Path(__file__).resolve().parent
R = HERE.parent
apply_style()
rows = {}
for f in glob.glob(str(R / "results/calibrate/done/c*.jsonl")):
    for l in open(f):
        r = json.loads(l); rows[r["id"]] = r
for f in glob.glob(str(R / "results/calibrate/done/p*.json")):
    r = json.load(open(f)); rows[r["id"]] = r
SUITES = [("Final", "final_v1", tone("red", 600)), ("Dev", "dev_v1", BLUE), ("Dev lite", "dev_lite_v1", LIGHT)]
fig, axes = canvas(1, 1, width=WIDTH_POST, panel_height=2.2, title="Starter forward tokens per problem",
                   legend=[(n, c) for n, _, c in SUITES], quantity="Forward tokens (thousands)",
                   xlabel="Problems ranked by tokens", title_pt=9.2, tick_pt=TEXT_PT)
ax = axes[0, 0] if hasattr(axes, "shape") else axes
top = 0
for name, f, c in SUITES:
    ids = [json.loads(l)["id"] for l in open(R / f"data/{f}.jsonl")]
    t = sorted((rows[i]["prompt_tok"] + rows[i]["gen_tok"] - 1) / 1000 for i in ids if i in rows)
    x = [(k + 0.5) / len(t) for k in range(len(t))]
    ax.plot(x, t, color=c, lw=1.6, zorder=3)
    top = max(top, max(t))
ax.set_xlim(0, 1.04)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
nice_y(ax, 0, top, zero=True)
room(ax)
save(fig, HERE / "calib_tokens")
