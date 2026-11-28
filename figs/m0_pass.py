"""Starter pass rate per set (M0, wq job w5518): Inkling 2 Mini, default sampling (temperature 1.0), 8 samples per problem,
at most 32,768 tokens each. pass rate = mean over a set's problems of (correct samples / 8). Data: results/m0_problems.jsonl
(src/analyze_m0.py). Final = proposed hidden set (smallmath levels 4-6); every other set is dev. Output: m0_pass.pdf/.png.
"""
import json
from collections import defaultdict
from pathlib import Path

from style import *

HERE = Path(__file__).resolve().parent
apply_style()
rows = [json.loads(l) for l in open(HERE.parent / 'results/m0_problems.jsonl')]
g = defaultdict(list)
for r in rows:
    key = f"smallmath L{r['level']}" if r['pool'] == 'smallmath' else r['pool']
    g[key].append(r['pass_rate'])
items = sorted(((sum(v) / len(v), k, len(v)) for k, v in g.items()), reverse=True)
FINAL = {'smallmath L4', 'smallmath L5', 'smallmath L6'}
fig, axes = canvas(1, 1, width=WIDTH_POST, panel_height=4.6, title='Starter pass rate',
                   legend=[('Dev', BLUE, 'box'), ('Final', tone('red', 400), 'box')], quantity='Pass rate',
                   title_pt=9.2, tick_pt=TEXT_PT, extra=(0, 0, 0, 0.95))
ax = axes[0, 0] if hasattr(axes, 'shape') else axes
ys = list(range(len(items)))[::-1]
for y, (m, k, n) in zip(ys, items):
    ax.barh(y, m, height=0.7, color=tone('red', 400) if k in FINAL else tone('blue', 400), zorder=3)
ax.set_yticks(ys, [f"{k} ({n})" for _, k, n in items])
ax.tick_params(axis='y', length=0, labelsize=TEXT_PT)
ax.grid(axis='y', visible=False)
ax.set_xlim(0, 1.0)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '0.25', '0.5', '0.75', '1'])
ax.set_ylim(-0.6, len(items) - 0.4)
save(fig, HERE / 'm0_pass')
