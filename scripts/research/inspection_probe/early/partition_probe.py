#!/usr/bin/env python3
"""Partition of the box surface by how it can be seen (square FOV 25/25 deg, standoff 0.3 m, strict quality =
the worst corner of a normal view: incidence <= 33.4 deg, distance <= 0.359 m; roll in 30 deg steps).

Two partitions, both on a 1 cm grid of surface points:
  aims  (where a normal view can be AIMED): feasible / IK impossible (closed form; explained by the reach ball or the
        inner cylinder of the wrist point or not) / IK fine but every roll collides
  points (how a surface POINT can be SEEN): by some feasible normal view (aimed anywhere, its footprint) / only by a
        tilted view (15/30/45 deg x 8 azimuths x 12 rolls, aimed at the uncovered points, 2 cm subsample) / no view
        found
"""
import sys, math, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import probe as P
from extract_view_probe import frame, rz, directions, HALF_U, HALF_V, INC_MAX, DMAX

D = P.STANDOFF
H = D*math.tan(HALF_U)                       # half side of the normal-view footprint (square FOV)
PHIS = list(range(0, 360, 30))
m = P.RB
OFF = D+0.21877+m.d6
S = np.array([0, 0, m.d1])
R5 = math.hypot(abs(m.a2)+abs(m.a3)+m.d5, m.d4)


def feasible_views(cams, Rs):
    """Per pose: has IK (any branch, limits ignored), and feasible (IK in limits, collision free)."""
    rows, owner = m.solve(cams, Rs)
    has = np.zeros(len(cams), bool); has[owner] = True
    ok = m.in_limits(rows); ok[ok] = P.collision_free(rows[ok])
    feas = np.zeros(len(cams), bool); feas[owner[ok]] = True
    return has, feas


def main():
    t0 = time.perf_counter()
    pf, pu, pv = P.face_grid(0.01); pw = P.world(pf, pu, pv)
    af, au, av = P.face_grid(0.02); aw = P.world(af, au, av); an = P.NORMALS[af]
    # ---- normal views at every aim, every roll
    has_ik = np.zeros(len(af), bool); feas = np.zeros((len(af), len(PHIS)), bool)
    for j, p in enumerate(PHIS):
        Rs = np.array([frame(-n, P.FACES[f][2])@rz(p) for f, n in zip(af, an)])
        h, fe = feasible_views(aw+D*an, Rs)
        has_ik |= h; feas[:, j] = fe
    p5 = aw+OFF*an
    ball = np.linalg.norm(p5-S, axis=1) > R5
    cyl = np.hypot(p5[:, 0], p5[:, 1]) < m.d4
    aim_ok = feas.any(1)
    print(f'normal views: {len(af)} aims x {len(PHIS)} rolls, {time.perf_counter()-t0:.0f}s')
    print('AIMS   face        feasible | IK impossible (ball / cylinder / other) | IK ok, all rolls collide')
    for f, (name, *_) in enumerate(P.FACES):
        k = af == f
        print(f'       {name:10s} {aim_ok[k].mean()*100:7.1f}% | {np.mean(~has_ik[k])*100:5.1f}% '
              f'({np.mean(~has_ik[k] & ball[k])*100:.1f} / {np.mean(~has_ik[k] & cyl[k])*100:.1f} / '
              f'{np.mean(~has_ik[k] & ~ball[k] & ~cyl[k])*100:.1f}) | {np.mean(has_ik[k] & ~aim_ok[k])*100:5.1f}%')

    # ---- points seen by some feasible normal view (square footprint turned by the roll; period 90 deg)
    seen_n = np.zeros(len(pf), bool)
    for f in range(len(P.FACES)):
        pk = np.flatnonzero(pf == f)
        if not len(pk):
            continue
        for j0 in range(3):                                    # rolls 0/30/60 deg mod 90
            cols = [j for j, p in enumerate(PHIS) if p % 90 == PHIS[j0]]
            ak = np.flatnonzero((af == f) & feas[:, cols].any(1))
            if not len(ak):
                continue
            t = math.radians(PHIS[j0]); c, s = math.cos(t), math.sin(t)
            tree = cKDTree(np.c_[au[ak], av[ak]])
            for i, lst in zip(pk, tree.query_ball_point(np.c_[pu[pk], pv[pk]], H*math.sqrt(2)+1e-9)):
                if seen_n[i] or not lst:
                    continue
                du, dv = pu[i]-au[ak[lst]], pv[i]-av[ak[lst]]
                x, y = c*du+s*dv, -s*du+c*dv
                if np.any((np.abs(x) <= H+1e-9) & (np.abs(y) <= H+1e-9)):
                    seen_n[i] = True
    # ---- tilted views aimed at the points no normal view sees (2 cm subsample)
    t1 = time.perf_counter()
    unc = np.flatnonzero(~seen_n)
    sub = unc[(np.round(pu[unc]/0.01).astype(int) % 2 == 0) & (np.round(pv[unc]/0.01).astype(int) % 2 == 0)]
    seen_t = np.zeros(len(pf), bool)
    pn = P.NORMALS[pf]
    tu, tv, ci = math.tan(HALF_U), math.tan(HALF_V), math.cos(INC_MAX)
    n_t = 0
    for i in sub:
        f = pf[i]; _, o, eu, ev, W, Hh = P.FACES[f]; n = P.NORMALS[f]
        cams, Rs = [], []
        for a in directions(n, eu, ev, True):
            R0 = frame(a, eu)
            for p in PHIS:
                cams.append(pw[i]-D*a); Rs.append(R0@rz(p))
        cams, Rs = np.array(cams), np.array(Rs)
        _, fe = feasible_views(cams, Rs); n_t += len(cams)
        for c_, R_ in zip(cams[fe], Rs[fe]):
            w = pw-c_; x, y, z = (w@R_).T; dist = np.linalg.norm(w, axis=1)
            seen_t |= ((z > 1e-9) & (np.abs(x) <= tu*z+1e-12) & (np.abs(y) <= tv*z+1e-12) & (dist <= DMAX+1e-12)
                       & (-(w*pn).sum(1)/dist >= ci-1e-12))
    print(f'tilted views: {len(sub)} aims, {n_t} poses, {time.perf_counter()-t1:.0f}s')
    print('POINTS face        normal view | tilted only | no view found')
    for f, (name, *_) in enumerate(P.FACES):
        k = pf == f
        print(f'       {name:10s} {seen_n[k].mean()*100:10.1f}% | {np.mean(~seen_n[k] & seen_t[k])*100:10.1f}% | '
              f'{np.mean(~seen_n[k] & ~seen_t[k])*100:8.1f}%')
    # aim rule vs point rule: where would tilted views be generated?
    print(f'tilted views needed where: aim rule (normal aim blocked) {np.mean(~aim_ok)*100:.1f}% of aims | '
          f'point rule (point unseen by normal views) {np.mean(~seen_n)*100:.1f}% of points')


if __name__ == '__main__':
    main()
