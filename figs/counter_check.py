"""Forward-token counter check (C0, wq job w5522): tokens the in-graph counter adds beyond prompt + generated - 1 per
sequence, against the extra samples drawn per prompt beyond the first (16 prompts x (n-1), n = 1, 2, 4, 8).
Data: results/counter_proto/{graph,eager}_n{1,2,4,8*}.json. excess = counted - (prompt_tokens + generated - 16 n).
Output: counter_check.pdf / .png at WIDTH_POST.
"""
import json
from pathlib import Path

from style import *

HERE = Path(__file__).resolve().parent
R = HERE.parent / 'results/counter_proto'
apply_style()


def load(mode):
    xs, ys = [], []
    for f in sorted(R.glob(f'{mode}_n*.json')):
        r = json.loads(f.read_text())
        n = r['n']
        xs.append(16 * (n - 1))
        ys.append(r['counted'] - (r['prompt_tokens'] + r['generated'] - 16 * n))
    o = sorted(zip(xs, ys))
    return [a for a, _ in o], [b for _, b in o]


fig, axes = canvas(1, 1, width=WIDTH_POST, panel_height=2.0, title='Forward-token counter',
                   legend=[('CUDA graphs', BLUE, 'dot'), ('Eager', LIGHT, 'ring')],
                   quantity='Counted tokens beyond prompt and generated', xlabel='Extra samples (prompts × (n − 1))', title_pt=9.2, tick_pt=TEXT_PT)
ax = axes[0, 0] if hasattr(axes, 'shape') else axes
gx, gy = load('graph')
ex, ey = load('eager')
ax.plot(ex, ey, 'o', ms=7, mfc='white', mec=LIGHT, mew=1.4, zorder=3)
ax.plot(gx, gy, 'o', ms=3.6, color=BLUE, zorder=4)
ax.set_xticks([0, 16, 48, 112])
ax.set_xlim(-6, 120)
nice_y(ax, 0, max(gy + ey), zero=True)
room(ax)
save(fig, HERE / 'counter_check')
print(list(zip(gx, gy)), list(zip(ex, ey)))
