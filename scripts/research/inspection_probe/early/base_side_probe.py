#!/usr/bin/env python3
"""Which base (J1) angle each feasible normal view uses: the front branch (arm reaches toward the wrist point) or the
reach-over branch (base turned around, arm over the base), and how +180 / -180 relates to them.

Closed form (checked against every solution): with the wrist point p5 at horizontal direction psi5 and distance r5 from
the base axis, alpha = asin(d4/r5):  front J1 = psi5 - alpha,  reach-over J1 = psi5 + 180 + alpha  (mod 360).
"""
import sys, math
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import probe as P
from extract_view_probe import frame, rz

m = P.RB; D = P.STANDOFF; OFF = D+0.21877+m.d6
wrap = lambda a: (a+180) % 360-180


def main():
    af, au, av = P.face_grid(0.02); aw = P.world(af, au, av); an = P.NORMALS[af]
    p5 = aw+OFF*an; r5 = np.hypot(p5[:, 0], p5[:, 1]); psi5 = np.rad2deg(np.arctan2(p5[:, 1], p5[:, 0]))
    alpha = np.rad2deg(np.arcsin(np.clip(m.d4/r5, -1, 1)))
    J1, OWN, LAB = [], [], []
    for p in range(0, 360, 30):
        Rs = np.array([frame(-n, P.FACES[f][2])@rz(p) for f, n in zip(af, an)])
        rows, own, lab = m.solve(aw+D*an, Rs, branches=True)
        ok = m.in_limits(rows); ok[ok] = P.collision_free(rows[ok])
        J1.append(np.rad2deg(rows[ok, 0])); OWN.append(own[ok]); LAB.append(lab[ok])
    J1, OWN, LAB = map(np.concatenate, (J1, OWN, LAB))
    front = (LAB & 4) == 0
    ef = np.abs(wrap(J1[front]-(psi5-alpha)[OWN[front]])).max()
    er = np.abs(wrap(J1[~front]-(psi5+180+alpha)[OWN[~front]])).max()
    print(f'J1 limits {np.rad2deg(m.lower[0]):.0f}..{np.rad2deg(m.upper[0]):.0f} deg; J1=0 points the arm along +x')
    print(f'formula error: front {ef:.1e} deg, reach-over {er:.1e} deg; alpha over the box {alpha.min():.1f}..{alpha.max():.1f}')
    j = J1[~front]
    print(f'front J1 {J1[front].min():.1f}..{J1[front].max():.1f} | reach-over as solved (wrapped): '
          f'{np.mean(j > 0)*100:.0f}% > 0, {np.mean(j < 0)*100:.0f}% < 0 | written all-positive '
          f'{np.where(j < 0, j+360, j).min():.1f}..{np.where(j < 0, j+360, j).max():.1f}, all-negative '
          f'{np.where(j > 0, j-360, j).min():.1f}..{np.where(j > 0, j-360, j).max():.1f}')
    hf = np.zeros(len(af), bool); hr = np.zeros(len(af), bool); hf[OWN[front]] = True; hr[OWN[~front]] = True
    print('aims (2 cm)  front only | reach-over only | both | none')
    for f, (name, *_) in enumerate(P.FACES):
        k = af == f
        print(f'  {name:10s} {np.mean(hf[k] & ~hr[k])*100:5.1f}% | {np.mean(hr[k] & ~hf[k])*100:5.1f}% | '
              f'{np.mean(hf[k] & hr[k])*100:5.1f}% | {np.mean(~hf[k] & ~hr[k])*100:5.1f}%')


if __name__ == '__main__':
    main()
