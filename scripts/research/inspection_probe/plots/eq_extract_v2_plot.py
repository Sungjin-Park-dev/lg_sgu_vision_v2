#!/usr/bin/env python3
"""Pictures for eq_extract_v2.py (needs matplotlib; run in the isolated uv env):
  uv run --no-project --python 3.12 --with matplotlib --with numpy python eq_extract_v2_plot.py <out dir>
Per setting: unrolled strip (profile arc length s x height) and sphere chart with bands, F on the row centre lines
(green: allowed, orange: excluded by IK, purple: occluded, grey: excluded by the collision scan), variable footprints
(blue), uncovered (red); and a 3D view of the verification points and cameras.
"""
import sys, json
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


def minus(A, B):
    out = []
    for a, b in A:
        cur = [[a, b]]
        for c, d in B:
            nxt = []
            for x, y in cur:
                if d <= x or c >= y:
                    nxt.append([x, y]); continue
                if c > x:
                    nxt.append([x, c])
                if d < y:
                    nxt.append([d, y])
            cur = nxt
        out += cur
    return out


def main(out):
    out = Path(out)
    for pj in sorted(out.glob('plan_*.json')):
        st = pj.stem.split('_')[1]
        D = json.load(open(pj))
        S, Sp = D['strip'], D['sphere']
        L = S['L']
        fig, axs = plt.subplots(2, 1, figsize=(17, 9.5), gridspec_kw=dict(height_ratios=[1.0, 1.25]))
        ax = axs[0]
        for r in rings(S['domain']):
            ax.add_patch(MplPoly(r*1000, closed=True, fc=(0.86, 0.86, 0.86), ec='k', lw=0.6))
        for g in S['segs']:
            ax.axvline(g['s0']*1000, color='0.5', lw=0.5, ls='--')
            ax.text((g['s0']+g['s1'])/2*1000, 0.2575*1000, f"{g['face']}" + ('' if g['type'] == 'line' else '\narc'),
                    ha='center', va='bottom', fontsize=7)
        for row in S['rows']:
            ya, yb = row['y']; z = row['z']
            for y in (ya, yb):
                ax.axhline(y*1000, color='0.6', lw=0.5, ls=':')
            ik_bad = minus([[0, L]], row['F_IK'])
            col_bad = minus(minus(row['F_IK'], row['occluded']), row['allowed'])
            for ivs, col, lw in ((row['allowed'], 'tab:green', 2.4), (ik_bad, 'tab:orange', 3.5),
                                 (row['occluded'], 'tab:purple', 3.5), (col_bad, '0.35', 3.5)):
                for a, b in ivs:
                    ax.plot([a*1000, b*1000], [z*1000, z*1000], color=col, lw=lw, solid_capstyle='butt')
            for c, (l, r) in zip(row['centres'], row['extents']):
                for sh in (-L, 0.0, L):
                    if r+sh < 0 or l+sh > L:
                        continue
                    ax.add_patch(Rectangle(((l+sh)*1000, (z-S['b'])*1000), (r-l)*1000, 2*S['b']*1000,
                                           fc=(0.2, 0.4, 0.9, 0.13), ec=(0.1, 0.2, 0.8), lw=0.7))
                    ax.plot((c+sh)*1000, z*1000, 'o', color=(0.1, 0.2, 0.8), ms=2.5)
            for p, q in row['uncovered']:
                for sh in (-L, 0.0, L):
                    ax.plot([(p+sh)*1000, (q+sh)*1000], [z*1000, z*1000], color='red', lw=5)
        ax.set_xlim(-5, L*1000+5); ax.set_ylim(min(r['y'][0] for r in S['rows'])*1000-3, 0.268*1000)
        ax.set_aspect('equal')
        ax.set_xlabel('profile arc length s (mm), faces 0-1-3-...-12 joined through G1 edges'); ax.set_ylabel('height z (mm, world)')
        nst = sum(len(r['centres']) for r in S['rows'])
        ax.set_title(f'setting {st}: strip, {nst} views, band height {2*S["b"]*1000:.1f} mm | F on the row: green allowed, '
                     f'orange IK (inner cylinder), purple occluded, dark grey collision scan | footprints blue, uncovered red',
                     fontsize=9)
        ax = axs[1]
        sc = 400.0
        for r in rings(Sp['domain']):
            ax.add_patch(MplPoly(r*sc, closed=True, fc=(0.86, 0.86, 0.86), ec='k', lw=0.6))
        for row in Sp['rows']:
            ya, yb = row['y']; z = row['z']
            for y in (ya, yb):
                ax.axhline(y*sc, color='0.6', lw=0.5, ls=':')
            span = [[row['targets'][0][0]-row['a'], row['targets'][-1][1]+row['a']]]
            ik_bad = minus(span, row['F_IK'])
            col_bad = minus(minus(row['F_IK'], row['occluded']), row['allowed'])
            for ivs, col, lw in ((row['allowed'], 'tab:green', 2.4), (ik_bad, 'tab:orange', 3.5),
                                 (row['occluded'], 'tab:purple', 3.5), (col_bad, '0.35', 3.5)):
                for a, b in ivs:
                    ax.plot([a*sc, b*sc], [z*sc, z*sc], color=col, lw=lw, solid_capstyle='butt')
            for c in row['centres']:
                ax.add_patch(Rectangle(((c-row['a'])*sc, ya*sc), 2*row['a']*sc, (yb-ya)*sc, fc=(0.2, 0.4, 0.9, 0.13),
                                       ec=(0.1, 0.2, 0.8), lw=0.7))
                ax.plot(c*sc, z*sc, 'o', color=(0.1, 0.2, 0.8), ms=2.5)
            for p, q in row['uncovered']:
                ax.plot([p*sc, q*sc], [z*sc, z*sc], color='red', lw=5)
        ax.set_aspect('equal'); ax.autoscale_view()
        ax.set_xlabel('chart longitude x 400 mm'); ax.set_ylabel('chart latitude x 400 mm')
        ax.set_title(f'sphere face {Sp["face"]} (separate: not developable), {sum(len(r["centres"]) for r in Sp["rows"])} views, '
                     f'lat/lon chart', fontsize=9)
        fig.tight_layout()
        fig.savefig(out/f'unrolled_{st}.png', dpi=110); plt.close(fig)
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
            ax.set_title(f'setting {st}: covered (blue) / not (red), {len(A)} cameras', fontsize=8)
        fig.tight_layout(); fig.savefig(out/f'view3d_{st}.png', dpi=110); plt.close(fig)
        print(f'wrote unrolled_{st}.png, view3d_{st}.png')


if __name__ == '__main__':
    main(sys.argv[1])
