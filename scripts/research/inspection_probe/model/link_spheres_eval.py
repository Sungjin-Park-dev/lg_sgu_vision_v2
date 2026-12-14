#!/usr/bin/env python3
"""Effect of a sphere set on the 1,600 viewpoint IK nodes (viewpoint_ik_20261210): collision with the exact object
mesh, scene boxes, floor and self pairs (viewpoint_ik.ExactClearance, margin 5 mm), current yml spheres vs the given
set. Usage: link_spheres_eval.py <spheres.npz> [key]  (npz: one (n,4) array per link, or '<link>|<tag>' keys + tag).
"""
import os, sys, json
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import viewpoint_ik as VI                                   # noqa: E402
V1, BM, RB = VI.V1, VI.BM, VI.RB
ROOT = V1.ROOT
NODES = ROOT/'output/inspection_probe/viewpoint_ik_20261210/nodes_B.npz'
CAD = _setup.DATA/'cad_faces.json'


def evaluate(sets):
    """sets: {name: {link: (n,4)} or None for the current yml}. Returns per set the node table."""
    d = np.load(NODES, allow_pickle=True)
    W = V1.World(json.load(open(CAD)))
    EC = VI.ExactClearance(W)
    Q = d['q']; ok = np.all(np.isfinite(Q), 1)
    lim = np.zeros(len(Q), bool); lim[ok] = RB.in_limits(Q[ok])
    occ = d['occluded_view'][d['view']]
    base = {k: v.copy() for k, v in RB.spheres.items()}
    out = {}
    for name, S in sets.items():
        RB.spheres = base if S is None else {k: np.asarray(S.get(k, base[k]), float) for k in base}
        C = EC(Q[ok])
        c = {k: np.full(len(Q), np.nan) for k in ('obj', 'box', 'floor', 'self')}
        for k in c:
            c[k][ok] = C[k]
        cf = (c['obj'] >= BM.MARGIN) & (c['box'] >= BM.MARGIN) & (c['floor'] >= 0) & (c['self'] >= 0)
        feas = cf & lim & ~occ
        front = (d['branch'] & 4) == 0
        views = [int((feas & (d['view'] == v)).any()) for v in range(len(d['occluded_view']))]
        vfront = [int((feas & front & (d['view'] == v)).sum()) for v in range(len(d['occluded_view']))]
        why = {k: int((ok & lim & ~occ & (c[k] < (BM.MARGIN if k in ('obj', 'box') else 0))).sum()) for k in c}
        out[name] = dict(feasible=int(feas.sum()), front_feasible=int((feas & front).sum()),
                         views_with_node=int(sum(views)), views_with_front=int(sum(v > 0 for v in vfront)),
                         front_per_view_min=int(min(vfront)), hits=why, feas=feas, clear=c)
    RB.spheres = base
    return out, d


if __name__ == '__main__':
    z = np.load(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else None
    S = {k.split('|')[0]: z[k] for k in z.files if tag is None or k.endswith('|'+tag)}
    res, d = evaluate({'current': None, 'new': S})
    for k, r in res.items():
        print(k, {a: b for a, b in r.items() if a not in ('feas', 'clear')})
    a, b = res['current']['feas'], res['new']['feas']
    print('lost', int((a & ~b).sum()), 'gained', int((~a & b).sum()))
