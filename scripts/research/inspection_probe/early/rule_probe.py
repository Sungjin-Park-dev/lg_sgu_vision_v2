#!/usr/bin/env python3
"""User rule: tilt only where the normal view is blocked. Compare candidate sets (min set cover on the same targets):
  normal : the normal view at every aim point
  rule   : the normal view where it is valid; tilted views (15/30/45 deg x 8 az) only at aim points whose normal view
           has no valid IK (no solution, limits or collision)
  free   : every direction at every aim point
under two image-quality limits: loose (incidence <= 45 deg, distance <= 0.45 m) and strict (the normal view's own
worst case: incidence <= 25 deg, distance <= 0.3/cos 25 = 0.331 m)."""
import sys, time, math
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import probe as P
from tilt_probe import directions, rot_for, D, DMIN

pf, pu, pv = P.face_grid(0.02)
pw = P.world(pf, pu, pv); pn = P.NORMALS[pf]
cf, cu, cv = P.face_grid(0.05)
cw = P.world(cf, cu, cv)
cams, dirs, aim, didx = [], [], [], []
for i in range(len(cf)):
    f = cf[i]; _, o, eu, ev, W, H = P.FACES[f]
    A = directions(P.NORMALS[f], eu, ev)
    cams.append(cw[i][None]-D*A); dirs.append(A); aim.append(np.full(len(A), i)); didx.append(np.arange(len(A)))
cams, dirs, aim, didx = map(np.concatenate, (cams, dirs, aim, didx))
R = np.array([rot_for(a) for a in dirs])
rows, owner = P.RB.solve(cams, R)
ok = P.RB.in_limits(rows); ok[ok] = P.collision_free(rows[ok])
valid = np.zeros(len(cams), bool); valid[owner[ok]] = True
normal_ok = np.zeros(len(cf), bool); normal_ok[aim[(didx == 0) & valid]] = True
sets = {'normal': valid & (didx == 0),
        'rule': valid & ((didx == 0) | ~normal_ok[aim]),
        'free': valid}
print(f'aim points {len(cf)}, normal view valid at {normal_ok.sum()}, blocked at {(~normal_ok).sum()}')
for k, m in sets.items():
    print(f'  {k:6s} candidate views {m.sum()}')


def cover(vi, inc_max, dmax):
    rr, cc = [], []
    cosf, cosi = math.cos(P.HALF_FOV), math.cos(inc_max)
    for a in range(0, len(vi), 400):
        v = vi[a:a+400]
        d = pw[None]-cams[v][:, None]
        dist = np.linalg.norm(d, axis=-1)
        seen = ((np.einsum('vpk,vk->vp', d, dirs[v])/dist >= cosf-1e-12) & (dist >= DMIN) & (dist <= dmax+1e-12)
                & (-np.einsum('vpk,pk->vp', d, pn)/dist >= cosi-1e-12))
        x, y = np.nonzero(seen); rr.append(np.searchsorted(vi, v[x])); cc.append(y)
    rr, cc = np.concatenate(rr), np.concatenate(cc)
    return sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(vi), len(pf)))


for qname, inc, dmax in (('strict (inc<=25, d<=0.331)', math.radians(25), D/math.cos(P.HALF_FOV)),
                         ('loose  (inc<=45, d<=0.45)', math.radians(45), 0.45)):
    print(f'\n== quality {qname}')
    mats = {}
    for k, m in sets.items():
        vi = np.flatnonzero(m); A = cover(vi, inc, dmax)
        mats[k] = (vi, A, np.asarray(A.sum(0)).ravel() > 0)
    base = mats['normal'][2]
    for k, (vi, A, cov) in mats.items():
        per = ' '.join(f'{P.FACES[f][0]}={cov[pf == f].mean()*100:.0f}%' for f in range(len(P.FACES)))
        line = f'  {k:6s} coverable {cov.sum():4d} ({per})'
        for tname, tgt in (('normal targets', np.flatnonzero(base)), ('own', np.flatnonzero(cov))):
            t = time.perf_counter(); x, res = P.set_cover(A, tgt, 120)
            ntilt = int((didx[vi[x]] > 0).sum())
            line += f' | {tname}: {len(x)} views ({ntilt} tilted, gap {getattr(res, "mip_gap", 0) or 0:.3f}, {time.perf_counter()-t:.0f}s)'
        print(line)
