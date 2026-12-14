#!/usr/bin/env python3
"""Pictures for eq_extract.py (needs matplotlib; run in the isolated uv env):
  uv run --no-project --python 3.12 --with matplotlib --with numpy --with h5py python eq_extract_plot.py <out dir>
Per setting: unrolled faces (target domain, bands, allowed centre intervals F on each row centre line, chosen
footprints, uncovered pieces) and a 3D view (verification points covered / not, cameras). Also prints the reference
viewpoint count of the repo's existing curved_structure viewpoint file.
"""
import sys, json, math, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon as MplPoly


def rings(geo):
    polys = geo['coordinates'] if geo['type'] == 'MultiPolygon' else [geo['coordinates']] if geo['type'] == 'Polygon' else []
    for p in polys:
        for r in p:
            yield np.array(r)


def main(out):
    out = Path(out)
    for pj in sorted(out.glob('plan_*.json')):
        st = pj.stem.split('_')[1]
        D = json.load(open(pj))
        faces = D['faces']; plans = D['plans']
        ids = [k for k in plans]
        n = len(ids); cols = 4; rws = math.ceil(n/cols)
        fig, axs = plt.subplots(rws, cols, figsize=(cols*4.6, rws*3.6))
        axs = np.atleast_1d(axs).ravel()
        for ax, k in zip(axs, ids):
            f = faces[k]; p = plans[k]
            R = np.array(p['rot'])
            sc = 1000.0
            if f['type'] == 'sphere':
                # chart radians -> mm at the chart equator
                sc = 400.0
            for r in rings(f['domain']):
                q = r@R*sc
                ax.add_patch(MplPoly(q, closed=True, fc=(0.85, 0.85, 0.85), ec='k', lw=0.8))
            for row in p['rows']:
                ya, yb = row['y']; yc = (ya+yb)/2
                ax.axhline(ya*sc, color='0.6', lw=0.4, ls=':'); ax.axhline(yb*sc, color='0.6', lw=0.4, ls=':')
                for c0, c1 in row['allowed']:
                    ax.plot([c0*sc, c1*sc], [yc*sc, yc*sc], color='tab:green', lw=2.2, alpha=0.8)
                a = row['a']
                for c in row['centres']:
                    ax.add_patch(Rectangle(((c-a)*sc, ya*sc), 2*a*sc, (yb-ya)*sc, fc=(0.2, 0.4, 0.9, 0.18),
                                           ec=(0.1, 0.2, 0.8), lw=0.8))
                    ax.plot(c*sc, yc*sc, 'o', color=(0.1, 0.2, 0.8), ms=3)
                for l, r_ in row['uncovered']:
                    ax.plot([l*sc, r_*sc], [yc*sc, yc*sc], color='red', lw=4)
            ax.set_aspect('equal'); ax.autoscale_view()
            ax.set_title(f"face {k} {f['type']} | {p['n']} views | {p['option']}", fontsize=8)
            ax.tick_params(labelsize=6)
        for ax in axs[n:]:
            ax.axis('off')
        fig.suptitle(f'setting {st}: unrolled target faces (grey), bands (dotted), allowed aims F on row centre lines '
                     f'(green), footprints (blue), not coverable (red). mm (sphere: lat/lon chart x 400 mm)', fontsize=9)
        fig.tight_layout()
        fig.savefig(out/f'unrolled_{st}.png', dpi=110); plt.close(fig)
        # 3D
        V = np.load(out/f'verify_{st}.npz')
        P, cov, insp = V['P'], V['covered'], V['insp']
        vw = np.load(out/f'views_{st}.npz')
        fig = plt.figure(figsize=(12, 6))
        for i, (el, az) in enumerate([(35, 20), (35, 200)]):
            ax = fig.add_subplot(1, 2, i+1, projection='3d')
            s = np.random.default_rng(0).choice(len(P), min(len(P), 40000), replace=False)
            c = np.where(~insp[s], 'lightgrey', np.where(cov[s], 'tab:blue', 'red'))
            ax.scatter(P[s, 0], P[s, 1], P[s, 2], c=c, s=0.3)
            A, Cm = vw['aim'], vw['camera']
            ax.scatter(Cm[:, 0], Cm[:, 1], Cm[:, 2], c='k', s=4)
            for a_, c_ in zip(A, Cm):
                ax.plot([a_[0], c_[0]], [a_[1], c_[1]], [a_[2], c_[2]], color='k', lw=0.3, alpha=0.5)
            ax.view_init(el, az); ax.set_box_aspect((1, 1, 0.8))
            ax.set_title(f'setting {st}: covered (blue) / not (red) / not inspectable (grey), {len(A)} cameras', fontsize=8)
        fig.tight_layout(); fig.savefig(out/f'view3d_{st}.png', dpi=110); plt.close(fig)
        print(f'wrote unrolled_{st}.png, view3d_{st}.png')
    try:
        import h5py
        ROOT = Path(__file__).resolve().parents[4]
        for h in sorted(glob.glob(str(ROOT/'data/curved_structure/viewpoint/*/viewpoints.h5'))):
            with h5py.File(h, 'r') as fh:
                keys = list(fh.keys())
                n = None
                for k in keys:
                    g = fh[k]
                    if hasattr(g, 'shape') and len(g.shape) >= 1:
                        n = g.shape[0]; break
                    if hasattr(g, 'keys'):
                        for kk in g.keys():
                            if hasattr(g[kk], 'shape') and len(g[kk].shape) >= 1:
                                n = g[kk].shape[0]; break
                    if n:
                        break
                print(f'reference (repo, existing): {h} -> top-level keys {keys}, first array length {n}')
    except Exception as e:
        print('reference count failed:', e)


if __name__ == '__main__':
    main(sys.argv[1])
