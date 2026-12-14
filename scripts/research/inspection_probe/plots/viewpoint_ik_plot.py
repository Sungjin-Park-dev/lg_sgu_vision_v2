#!/usr/bin/env python3
"""Picture for viewpoint_ik.py (needs matplotlib; run in the isolated uv env):
  uv run --no-project --python 3.12 --with matplotlib --with numpy python viewpoint_ik_plot.py <out dir> [setting]
nodes_<S>.png: one row per view, columns = IK branch (8) x roll (0/90/180/270); green feasible, orange infeasible
(collision; occlusion would also be orange), white no IK solution.
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

out = Path(sys.argv[1]); S = sys.argv[2] if len(sys.argv) > 2 else 'B'
z = np.load(out/f'nodes_{S}.npz')
views = json.load(open(out/f'viewpoints_ik_{S}.json'))['views']
names = {b: f'{"S-" if b & 4 else "S+"}{"W-" if b & 2 else "W+"}{"E-" if b & 1 else "E+"}' for b in range(8)}
M = np.zeros((len(views), 32))
M[z['view'], z['branch']*4+z['roll']] = np.where(z['feasible'], 2, 1)
fig, ax = plt.subplots(figsize=(13, 10))
ax.imshow(M, cmap=ListedColormap(['#ffffff', '#f2a65a', '#2e8b57']), vmin=0, vmax=2, aspect='auto',
          interpolation='nearest')
ax.set_xticks([b*4+1.5 for b in range(8)])
ax.set_xticklabels([f'{b} {names[b]}\n{"front" if not b & 4 else "reach-over"}' for b in range(8)], fontsize=9)
ax.set_xticks(np.arange(32), minor=True)
for b in range(1, 8):
    ax.axvline(b*4-0.5, color='k', lw=2.0 if b == 4 else 0.5)
rows = [v['row'] for v in views]
for i in range(1, len(views)):
    if rows[i] != rows[i-1]:
        ax.axhline(i-0.5, color='0.3', lw=0.8)
ax.set_yticks(range(len(views))); ax.set_yticklabels([f'{v["id"]}  {v["row"]}' for v in views], fontsize=6)
ax.set_title(f'setting {S}: IK nodes per view (each branch block = rolls 0/90/180/270)\n'
             f'green feasible {int(z["feasible"].sum())}, orange collision, white no IK', fontsize=10)
fig.tight_layout(); fig.savefig(out/f'nodes_{S}.png', dpi=130); plt.close(fig)
print('wrote', out/f'nodes_{S}.png')
