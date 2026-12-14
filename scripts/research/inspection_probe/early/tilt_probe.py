#!/usr/bin/env python3
"""How much does the camera view direction matter? Normal-only views vs tilted views (same box, same robot).

A view = (aim point c on a face, direction a). Camera centre = c - d*a. Point s is seen when
  angle(s - cam, a) <= HALF_FOV, |s - cam| in [DMIN, DMAX], incidence angle(cam - s, n_s) <= INC_MAX,
  and cam is outside s's face plane ((cam - s).n_s > 0: for a convex box that is the whole occlusion test).
"""
import sys, time, math
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import probe as P

D = P.STANDOFF
DMIN, DMAX = 0.20, 0.45
INC_MAX = math.radians(45)
TILTS = [0, 15, 30, 45]
AZ = 8


def directions(n, eu, ev):
    out = [-n]
    for t in TILTS[1:]:
        t = math.radians(t)
        for k in range(AZ):
            phi = 2*math.pi*k/AZ
            lat = math.cos(phi)*eu+math.sin(phi)*ev
            out.append(-math.cos(t)*n+math.sin(t)*lat)       # tilted away from the normal by t
    return np.array(out)


def rot_for(a):
    """Tool (camera_optical_frame) rotation whose +Z (optical axis) is a; the roll about it only moves J6."""
    z = a/np.linalg.norm(a)
    h = np.array([0, 0, 1.]) if abs(z[2]) < 0.9 else np.array([1., 0, 0])
    x = np.cross(h, z); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def main(tilted):
    t0 = time.perf_counter()
    pf, pu, pv = P.face_grid(0.02)
    pw = P.world(pf, pu, pv); pn = P.NORMALS[pf]
    cf, cu, cv = P.face_grid(0.05)
    cw = P.world(cf, cu, cv)
    cams, dirs, aim_f = [], [], []
    for i in range(len(cf)):
        f = cf[i]; _, o, eu, ev, W, H = P.FACES[f]
        A = directions(P.NORMALS[f], eu, ev) if tilted else -P.NORMALS[f][None]
        cams.append(cw[i][None]-D*A); dirs.append(A); aim_f.append(np.full(len(A), f))
    cams, dirs, aim_f = np.concatenate(cams), np.concatenate(dirs), np.concatenate(aim_f)
    R = np.array([rot_for(a) for a in dirs])
    rows, owner = P.RB.solve(cams, R)
    has_ik = np.zeros(len(cams), bool); has_ik[owner] = True
    ok = P.RB.in_limits(rows); ok[ok] = P.collision_free(rows[ok])
    valid = np.zeros(len(cams), bool); valid[owner[ok]] = True
    t_ik = time.perf_counter()-t0
    vi = np.flatnonzero(valid)
    # coverage of every valid view
    rr, cc = [], []
    cosf = math.cos(P.HALF_FOV); cosi = math.cos(INC_MAX)
    for a in range(0, len(vi), 400):
        v = vi[a:a+400]
        d = pw[None]-cams[v][:, None]                       # (nv, np, 3) cam -> s
        dist = np.linalg.norm(d, axis=-1)
        cos_fov = np.einsum('vpk,vk->vp', d, dirs[v])/dist
        cos_inc = -np.einsum('vpk,pk->vp', d, pn)/dist
        seen = (cos_fov >= cosf-1e-12) & (dist >= DMIN) & (dist <= DMAX) & (cos_inc >= cosi-1e-12)
        x, y = np.nonzero(seen)
        rr.append(v[x]); cc.append(y)
    rr, cc = np.concatenate(rr), np.concatenate(cc)
    A = sp.csr_matrix((np.ones(len(rr)), (np.searchsorted(vi, rr), cc)), shape=(len(vi), len(pf)))
    cover = np.asarray(A.sum(0)).ravel() > 0
    print(f"\n== {'tilted (0/15/30/45 deg x 8 az)' if tilted else 'normal only'}: views {len(cams)}, with IK {has_ik.sum()}, "
          f"valid {len(vi)}  (IK+collision {t_ik:.1f}s)")
    for f, (name, *_ ) in enumerate(P.FACES):
        m = pf == f
        print(f'  {name:10s} coverable {cover[m].mean()*100:5.1f}%   views aimed here: with IK {has_ik[aim_f == f].sum():5d}'
              f' valid {valid[aim_f == f].sum():5d}')
    return A, cover, pf


if __name__ == '__main__':
    out = {}
    for tilted in (False, True):
        A, cover, pf = main(tilted)
        out[tilted] = (A, cover)
    common = out[False][1] & out[True][1]
    print(f'\ncoverable points: normal {out[False][1].sum()}, tilted {out[True][1].sum()} (of {len(pf)})')
    for tilted in (False, True):
        A = out[tilted][0]
        for name, tgt in (('common targets', np.flatnonzero(common)), ('own coverable', np.flatnonzero(out[tilted][1]))):
            t = time.perf_counter(); x, res = P.set_cover(A, tgt, 180)
            print(f"  min set cover [{'tilted' if tilted else 'normal'}] on {name} ({len(tgt)} pts): {len(x)} views, "
                  f"status {res.status}, gap {getattr(res, 'mip_gap', None)}, {time.perf_counter()-t:.1f}s")
