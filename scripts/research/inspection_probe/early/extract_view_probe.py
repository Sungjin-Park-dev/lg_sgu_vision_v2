#!/usr/bin/env python3
"""Robot-, camera-view- and IK-branch-aware viewpoint extraction (box of probe.py).

Camera view (instead of probe.py's circular footprint):
  - rectangular FOV pyramid, half angles HALF_U/HALF_V (default 25/25 deg -> square footprint 0.28 m at 0.3 m),
  - roll phi about the optical axis is a variable: it turns the footprint (period 90 deg for a square FOV, 180 deg
    otherwise) and, through the camera body (not axisymmetric), the collision result; IK existence does not depend on
    it (J6 only). phi in 30 deg steps; views that differ by a footprint period are the same footprint and become
    nodes of one GTSP cluster. J6 is part of the travel time now,
  - image quality: incidence <= INC_MAX and distance <= DMAX (defaults: the worst corner of a normal view),
  - tilted views (15/30/45 deg x 8 azimuths) only at aim points where no normal view is feasible (user rule 12/09),
  - a point is seen when it is inside the pyramid, within the quality limits and the camera is outside the plane of
    its face (for a convex box that is the whole occlusion test); points of every face count.
Robot: IK within limits and collision free (yml spheres: box, floor, self) at the view pose. Every IK solution
carries its branch label (shoulder, wrist, elbow sign of the closed form).

Extraction compared (then order + IK branch + roll variant by probe.gtsp, travel time over J1..J6):
  A  robot-unaware: footprints tiled on every face (phi = 0), infeasible ones dropped
  B  robot+view-aware: greedy cover over all feasible candidates seeded with the feasible tiles, redundant views removed
  C  minimum set cover (ILP over all feasible candidates, half the targets) + greedy patch
  D  B + IK branch: branches in the order of how much each covers alone; greedy cover with candidates feasible in the
     first branch, the rest with the next, ...; each view keeps only its branch's configurations
"""
import os, sys, time, math
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import probe as P

D = P.STANDOFF
HALF_U = math.radians(float(os.environ.get('HALF_U_DEG', 25)))
HALF_V = math.radians(float(os.environ.get('HALF_V_DEG', 25)))
CORNER = math.atan(math.hypot(math.tan(HALF_U), math.tan(HALF_V)))
INC_MAX = math.radians(float(os.environ.get('INC_MAX_DEG', math.degrees(CORNER))))
DMAX = float(os.environ.get('DMAX', D/math.cos(CORNER)))
PERIOD = 90 if abs(HALF_U-HALF_V) < 1e-12 else 180          # footprint period of the roll [deg]
PHIS = list(range(0, 360, 30))
FOOT = [p for p in PHIS if p < PERIOD]                      # distinct footprints
TILTS, AZ = (15, 30, 45), 8
STEP_N, STEP_T = 0.025, 0.05                                 # aim lattice: normal views, tilted views
STEP_P = 0.0125                                              # surface points
BRANCH_NAMES = ['S+W+E+', 'S+W+E-', 'S+W-E+', 'S+W-E-', 'S-W+E+', 'S-W+E-', 'S-W-E+', 'S-W-E-']

VMAX6 = P.RB.max_velocity.copy()
WRAP6 = np.array([True, True, False, True, True, True])


def tcost6(A, B):
    d = np.abs(A[..., :6]-B[..., :6])
    d = np.where(WRAP6, np.minimum(d, 2*np.pi-d), d)
    return (d/VMAX6).max(-1)


P.tcost = tcost6                                             # probe.gtsp / dp_branches / tour_time use it


def frame(a, eu):
    """Tool rotation: z = a (optical axis), x = eu made perpendicular to a (phi = 0 aligns the footprint to u)."""
    z = a/np.linalg.norm(a)
    x = eu-np.dot(eu, z)*z; x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def rz(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.]])


def directions(n, eu, ev, tilted):
    if not tilted:
        return [-n]
    out = []
    for t in TILTS:
        t = math.radians(t)
        for k in range(AZ):
            ph = 2*math.pi*k/AZ
            out.append(-math.cos(t)*n+math.sin(t)*(math.cos(ph)*eu+math.sin(ph)*ev))
    return out


def lattice(W, H, h):
    us = np.arange(h/2, W, h); vs = np.arange(h/2, H, h)
    uu, vv = np.meshgrid(us, vs, indexing='ij')
    return np.c_[uu.ravel(), vv.ravel()]


def ik_ok(cams, Rs):
    """Valid configs (limits, collision) of camera poses: rows (M,6), owner (M,), branch label (M,)."""
    rows, owner, lab = P.RB.solve(cams, Rs, branches=True)
    ok = P.RB.in_limits(rows); ok[ok] = P.collision_free(rows[ok])
    return rows[ok], owner[ok], lab[ok]


def build_candidates():
    cands, n_eval, blocked_aims = [], 0, 0
    for f, (_, o, eu, ev, W, H) in enumerate(P.FACES):
        n = P.NORMALS[f]
        for tilted, step in ((False, STEP_N), (True, STEP_T)):
            aims = lattice(W, H, step)
            if tilted:          # only where no normal view (any roll) is feasible
                keep = []
                for uv in aims:
                    c = o+uv[0]*eu+uv[1]*ev; a = -n; R0 = frame(a, eu)
                    _, own, _ = ik_ok(np.repeat((c-D*a)[None], len(PHIS), 0), np.array([R0@rz(p) for p in PHIS]))
                    n_eval += len(PHIS); keep.append(len(own) == 0)
                aims = aims[np.array(keep, bool)]
                blocked_aims += len(aims)
            for uv in aims:
                c = o+uv[0]*eu+uv[1]*ev
                for a in directions(n, eu, ev, tilted):
                    R0 = frame(a, eu)
                    rows, own, lab = ik_ok(np.repeat((c-D*a)[None], len(PHIS), 0), np.array([R0@rz(p) for p in PHIS]))
                    n_eval += len(PHIS)
                    for fp in FOOT:
                        m = np.isin(own, [i for i, p in enumerate(PHIS) if p % PERIOD == fp])
                        if m.any():
                            cands.append(dict(face=f, uv=uv.copy(), tilted=tilted, foot=fp, cam=c-D*a,
                                              R=R0@rz(fp), Q=rows[m], L=lab[m]))
    return cands, n_eval, blocked_aims


def surface_points():
    pf, pw = [], []
    for f, (_, o, eu, ev, W, H) in enumerate(P.FACES):
        uv = lattice(W, H, STEP_P)
        pf.append(np.full(len(uv), f)); pw.append(o+uv[:, :1]*eu+uv[:, 1:]*ev)
    return np.concatenate(pf), np.concatenate(pw)


def coverage_matrix(cands, pf, pw):
    pn = P.NORMALS[pf]
    tu, tv, ci = math.tan(HALF_U), math.tan(HALF_V), math.cos(INC_MAX)
    rr, cc = [], []
    for i, c in enumerate(cands):
        w = pw-c['cam']
        x, y, z = (w@c['R']).T
        dist = np.linalg.norm(w, axis=1)
        seen = ((z > 1e-9) & (np.abs(x) <= tu*z+1e-12) & (np.abs(y) <= tv*z+1e-12) & (dist <= DMAX+1e-12)
                & (-(w*pn).sum(1)/dist >= ci-1e-12))
        j = np.flatnonzero(seen); rr.append(np.full(len(j), i)); cc.append(j)
    rr, cc = np.concatenate(rr), np.concatenate(cc)
    return sp.csr_matrix((np.ones(len(rr), np.float32), (rr, cc)), shape=(len(cands), len(pf)))


def main():
    t0 = time.perf_counter()
    cands, n_eval, blocked = build_candidates()
    t_c = time.perf_counter()-t0
    pf, pw = surface_points()
    t0 = time.perf_counter(); A = coverage_matrix(cands, pf, pw); t_a = time.perf_counter()-t0
    seen = np.asarray(A.sum(0)).ravel() > 0
    nt = sum(c['tilted'] for c in cands)
    print(f'camera: half angles {math.degrees(HALF_U):.0f}/{math.degrees(HALF_V):.0f} deg, standoff {D} m, quality '
          f'incidence <= {math.degrees(INC_MAX):.1f} deg, distance <= {DMAX:.3f} m, roll step 30 deg '
          f'(footprint period {PERIOD})')
    print(f'candidates {len(cands)} ({len(cands)-nt} normal, {nt} tilted at {blocked} blocked aims), '
          f'{n_eval} view poses evaluated, {t_c:.1f}s; coverage matrix {A.nnz} entries {t_a:.1f}s')
    for f, (name, *_) in enumerate(P.FACES):
        m = pf == f
        print(f'  {name:10s} points {m.sum():5d}  viewable {seen[m].mean()*100:5.1f}%')
    target = np.flatnonzero(seen)
    At = A[:, target].tocsr()
    ntar = At.shape[1]

    # ---- IK branches: what each branch can cover alone
    has = np.zeros((len(cands), 8), bool)
    for i, c in enumerate(cands):
        has[i, np.unique(c['L'])] = True
    print('\nIK branch (S shoulder, W wrist, E elbow sign): candidates feasible / viewable targets it covers alone')
    alone = []
    for b in range(8):
        idx = np.flatnonzero(has[:, b])
        cov = (np.asarray(At[idx].sum(0)).ravel() > 0).mean() if len(idx) else 0.
        alone.append(cov)
        print(f'  {b} {BRANCH_NAMES[b]}: {len(idx):5d} candidates, covers {cov*100:5.1f}%')
    nb = has.sum(1)
    print(f'  feasible branches per candidate: mean {nb.mean():.2f}, ' +
          ', '.join(f'{k}: {np.sum(nb == k)}' for k in range(1, 9) if np.sum(nb == k)))

    def covered(sel):
        return float((np.asarray(At[sel].sum(0)).ravel() > 0).mean()) if sel else 0.

    def greedy(sel, allowed=None):
        sel = list(dict.fromkeys(sel))
        cnt = np.asarray(At[sel].sum(0)).ravel() if sel else np.zeros(ntar)
        unc = (cnt == 0).astype(np.float32)
        while unc.any():
            g = At@unc
            if allowed is not None:
                g = np.where(allowed, g, 0)
            k = int(g.argmax())
            if g[k] == 0:
                break
            sel.append(k); unc[At.indices[At.indptr[k]:At.indptr[k+1]]] = 0
        return sel

    def prune(sel):
        cnt = np.asarray(At[sel].sum(0)).ravel()
        keep = np.ones(len(sel), bool)
        for i in sorted(range(len(sel)), key=lambda i: At.indptr[sel[i]+1]-At.indptr[sel[i]]):
            pts = At.indices[At.indptr[sel[i]]:At.indptr[sel[i]+1]]
            if (cnt[pts] >= 2).all():
                cnt[pts] -= 1; keep[i] = False
        return [s for s, k in zip(sel, keep) if k]

    # ---- A: tiling (phi = 0, normal views)
    key = {(c['face'], round(c['uv'][0], 6), round(c['uv'][1], 6)): i for i, c in enumerate(cands)
           if not c['tilted'] and c['foot'] == 0}
    tiles, sel_A = 0, []
    for f, (_, o, eu, ev, W, H) in enumerate(P.FACES):
        su, sv = 2*D*math.tan(HALF_U), 2*D*math.tan(HALF_V)
        for a in range(math.ceil(W/su-1e-9)):
            for b in range(math.ceil(H/sv-1e-9)):
                uv = np.array([min((a+.5)*su, W-su/2) if W > su else W/2, min((b+.5)*sv, H-sv/2) if H > sv else H/2])
                uv = np.clip(np.round(uv/STEP_N-.5)*STEP_N+STEP_N/2, STEP_N/2, None)
                tiles += 1
                k = key.get((f, round(uv[0], 6), round(uv[1], 6)))
                if k is not None:
                    sel_A.append(k)

    # ---- B, C, D
    t0 = time.perf_counter(); sel_B = prune(greedy(sel_A)); t_b = time.perf_counter()-t0
    t0 = time.perf_counter()
    x, res = P.set_cover(At[:, ::2].tocsr(), np.arange(At[:, ::2].shape[1]), 180)
    sel_C = prune(greedy(list(x))); t_cc = time.perf_counter()-t0
    t0 = time.perf_counter()
    order_b = list(np.argsort(alone)[::-1])
    sel_D, assign = [], {}
    for b in order_b:
        allowed = has[:, b]
        before = len(sel_D)
        sel_D = greedy(sel_D, allowed=allowed)
        for k in sel_D[before:]:
            assign[k] = b
        if covered(sel_D) >= 1-1e-12:
            break
    sel_D = prune(sel_D)
    t_d = time.perf_counter()-t0

    # ---- tours
    rows, _ = P.ik_view(np.array([0]), np.array([0.3]), np.array([0.4]))
    home = rows[np.abs(rows[:, :5]-np.array(P.RETRACT[:5])).sum(1).argmin()]

    def label_of(q, Q, L):
        return int(L[np.abs(Q-q).max(1).argmin()])
    Ph = P.world(np.array([0]), np.array([0.3]), np.array([0.4]))+D*P.NORMALS[0]
    hr, _, hl = P.RB.solve(Ph, P.ROTS[0], branches=True)
    home_lab = label_of(home, hr, hl)

    print(f'\ntiles {tiles}, feasible as tiled {len(sel_A)}; home branch {BRANCH_NAMES[home_lab]}')
    print('method                          views tilted covers  tour_s  switches branches  compute_s')
    for name, sel, tc, restrict in (('A robot-unaware tiling', sel_A, 0., False),
                                    ('B robot+view-aware', sel_B, t_b, False),
                                    ('C ILP min cover (+patch)', sel_C, t_cc, False),
                                    ('D B + IK branch', sel_D, t_d, True)):
        Qs, Ls = [], []
        for k in sel:
            Q, L = cands[k]['Q'], cands[k]['L']
            if restrict:
                m = L == assign[k]; Q, L = Q[m], L[m]
            Qs.append(Q); Ls.append(L)
        c, order, cfg = P.gtsp(Qs, home, rng=np.random.default_rng(0), kicks=40)
        labs = [home_lab]+[label_of(q, Qs[v], Ls[v]) for v, q in zip(order, cfg)]+[home_lab]
        sw = sum(a != b for a, b in zip(labs[:-1], labs[1:]))
        print(f'{name:30s} {len(sel):5d} {sum(cands[k]["tilted"] for k in sel):6d} {covered(sel)*100:5.1f}% '
              f'{c:7.2f} {sw:9d} {len(set(labs)):8d} {tc:10.1f}')
    print(f'ILP status {res.status}, gap {getattr(res, "mip_gap", None)}; D branch order '
          f'{[BRANCH_NAMES[b] for b in order_b[:len(set(assign.values()))]]}')


if __name__ == '__main__':
    main()
