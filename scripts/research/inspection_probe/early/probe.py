#!/usr/bin/env python3
"""Probe: viewpoint selection + visiting order + IK branch for inspecting a box with this repository's UR20 + camera.

Kinematics: ur_model.UR20Camera (URDF workcell/robot/ur20_with_camera_curobo.urdf, tool frame camera_optical_frame
from workcell/robot/ur20_with_camera.yml, closed-form UR IK, <= 8 solutions per pose, each checked by URDF FK).
The optical axis (camera_optical_frame +Z) is the J6 axis and the frame origin lies on it, so rotating the camera
about its own axis moves J6 only; with a circular footprint J6 is free and is left out of the travel time.
Collision: the yml collision spheres vs the box and the floor (margin MARGIN) and robot self-collision (yml ignore
pairs), at the viewpoint configurations only (no check along the moves between viewpoints).

Methods (same scene, same targets):
  M1  min set cover (ILP) -> task-space TSP of camera positions -> layered DP over IK branches
  M2  min set cover (ILP) -> GTSP (order and branch together; 2-opt/or-opt <-> DP)
  M3  set-covering GTSP: subset + order + branch in one LNS (destroy / greedy repair / cleanup / local search)
  M4  M3 + continuous moves inside the reachable region (each viewpoint moves on its face, merges)

Run from the repository root:  python3 scripts/research/inspection_probe/early/probe.py
Environment knobs (defaults = the 12/09 experiment): STANDOFF (m, camera_optical_frame -> surface = WD),
HALF_FOV_DEG, DWELL (s), MARGIN (m).
"""
import sys, time, math, os
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
from ur_model import UR20Camera

try:
    import numba
    njit = numba.njit(cache=True)
except ImportError:                                        # pure python fallback (slower, same results)
    def njit(f):
        return f

RB = UR20Camera()
VMAX = RB.max_velocity[:5].copy()
WRAP = np.array([True, True, False, True, True])          # J1..J5 span +-2pi except the elbow (+-pi)
STANDOFF = float(os.environ.get('STANDOFF', 0.30))
HALF_FOV = math.radians(float(os.environ.get('HALF_FOV_DEG', 25)))
RFP = STANDOFF*math.tan(HALF_FOV)                         # footprint radius on a plane at normal view
DWELL = float(os.environ.get('DWELL', 0.5))
MARGIN = float(os.environ.get('MARGIN', 0.02))
BOX_LO, BOX_HI = np.array([0.7, -0.4, 0.0]), np.array([1.3, 0.4, 0.5])
RETRACT = [0.0, -2.2, 1.9, -1.383, -1.57, 0.0]               # yml cspace.default_joint_position


# ----------------------------------------------------------------------------------------------- scene
def make_faces():
    lo, hi = BOX_LO, BOX_HI
    sx, sy, sz = hi-lo
    ex, ey, ez = np.eye(3)
    return [  # name, origin, eu, ev, W, H ; outward normal n = eu x ev
        ('top', np.array([lo[0], lo[1], hi[2]]), ex, ey, sx, sy),
        ('front(x-)', lo.copy(), ez, ey, sz, sy),
        ('back(x+)', np.array([hi[0], lo[1], lo[2]]), ey, ez, sy, sz),
        ('side(y-)', lo.copy(), ex, ez, sx, sz),
        ('side(y+)', np.array([lo[0], hi[1], lo[2]]), ez, ex, sz, sx),
    ]


FACES = make_faces()
NORMALS = np.array([np.cross(f[2], f[3]) for f in FACES])
ROTS = np.array([np.stack([f[2], np.cross(-n, f[2]), -n], 1) for f, n in zip(FACES, NORMALS)])  # x, y, z = optical axis


def face_grid(h):
    """Points on every face at spacing ~h: (face idx, u, v)."""
    F, U, V = [], [], []
    for i, (_, o, eu, ev, W, H) in enumerate(FACES):
        us = np.linspace(0, W, int(round(W/h))+1)
        vs = np.linspace(0, H, int(round(H/h))+1)
        uu, vv = np.meshgrid(us, vs, indexing='ij')
        F.append(np.full(uu.size, i)); U.append(uu.ravel()); V.append(vv.ravel())
    return np.concatenate(F), np.concatenate(U), np.concatenate(V)


def world(f, u, v):
    o = np.array([FACES[i][1] for i in range(len(FACES))])[f]
    eu = np.array([FACES[i][2] for i in range(len(FACES))])[f]
    ev = np.array([FACES[i][3] for i in range(len(FACES))])[f]
    return o+u[:, None]*eu+v[:, None]*ev


# ----------------------------------------------------------------------------------------------- robot
def collision_free(Q):
    return RB.collision_free(Q, [(BOX_LO, BOX_HI)], margin=MARGIN, floor_z=0.0, self_collision=True)


IK_CALLS = [0, 0.]


def ik_view(f, u, v, check=True):
    """All valid configs for viewpoints (f,u,v) at normal view: rows (M,6), owner (M,)."""
    P = world(f, u, v)+STANDOFF*NORMALS[f]
    t = time.perf_counter()
    rows, owner = RB.solve(P, ROTS[f])
    IK_CALLS[0] += len(P); IK_CALLS[1] += time.perf_counter()-t
    if not check:
        return rows, owner
    ok = RB.in_limits(rows)
    ok[ok] = collision_free(rows[ok])
    return rows[ok], owner[ok]


def tcost(A, B):
    d = np.abs(A[..., :5]-B[..., :5])
    d = np.where(WRAP, np.minimum(d, 2*np.pi-d), d)
    return (d/VMAX).max(-1)


# ----------------------------------------------------------------------------------------------- tsp / dp
@njit
def local_search(tour, D):
    """2-opt + or-opt (segments 1..3, both orientations) on a cycle whose node tour[0] stays first."""
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(n-1):
            for j in range(i+2, n):
                a, b, c, d = tour[i], tour[i+1], tour[j], tour[(j+1) % n]
                if D[a, c]+D[b, d]-D[a, b]-D[c, d] < -1e-10:
                    tour[i+1:j+1] = tour[i+1:j+1][::-1].copy()
                    improved = True
        for L in range(1, 4):
            i = 1
            while i+L <= n:
                s0, s1 = tour[i], tour[i+L-1]
                p, q = tour[i-1], tour[(i+L) % n]
                gain = D[p, s0]+D[s1, q]-D[p, q]
                best, bj, brev = -1e-10, -1, False
                for j in range(n):
                    if i-1 <= j <= i+L-1:
                        continue
                    x, y = tour[j], tour[(j+1) % n]
                    c1 = D[x, s0]+D[s1, y]-D[x, y]-gain
                    c2 = D[x, s1]+D[s0, y]-D[x, y]-gain
                    if c1 < best:
                        best, bj, brev = c1, j, False
                    if c2 < best:
                        best, bj, brev = c2, j, True
                if bj >= 0:
                    seg = tour[i:i+L].copy()
                    if brev:
                        seg = seg[::-1].copy()
                    rest = np.concatenate((tour[:i], tour[i+L:]))
                    k = bj if bj < i else bj-L          # position of x in rest
                    tour[:] = np.concatenate((rest[:k+1], seg, rest[k+1:]))
                    improved = True
                i += 1
    return tour


def dp_branches(Qs, home):
    """Exact branch choice for a fixed order (layered graph). Qs: list of (k_i,6). Returns (cost, idx list)."""
    if not Qs:
        return 0., []
    cost = tcost(home[None], Qs[0])
    back = []
    for a, b in zip(Qs[:-1], Qs[1:]):
        C = cost[:, None]+tcost(a[:, None], b[None])
        back.append(C.argmin(0)); cost = C.min(0)
    cost = cost+tcost(Qs[-1], home[None])
    k = int(cost.argmin()); idx = [k]
    for bp in reversed(back):
        k = int(bp[k]); idx.append(k)
    return float(cost.min()), idx[::-1]


def gtsp(Qs, home, order=None, br=None, rng=None, kicks=30):
    """Order + branch for a fixed viewpoint set: local search with fixed branches <-> DP, then double-bridge kicks."""
    n = len(Qs)
    if order is None:
        order = list(range(n))
    if br is None:
        br = dp_branches([Qs[i] for i in order], home)[1]
    choice = {v: Qs[v][k] for v, k in zip(order, br)}

    def improve(order, choice):
        last = None
        while True:
            X = np.array([home]+[choice[v] for v in range(n)])
            D = tcost(X[:, None], X[None])
            t = np.array([0]+[v+1 for v in order], np.int64)
            t = local_search(t, D)
            order = [int(v)-1 for v in t[1:]]
            c, idx = dp_branches([Qs[v] for v in order], home)
            choice = {v: Qs[v][k] for v, k in zip(order, idx)}
            if last is not None and c >= last-1e-9:
                return order, choice, c
            last = c
    order, choice, c = improve(order, choice)
    best = (c, order, dict(choice))
    rng = rng or np.random.default_rng(0)
    for _ in range(kicks if n >= 8 else 0):
        o = best[1]
        a, b, d = sorted(rng.choice(np.arange(1, n), 3, replace=False))
        o2 = o[:a]+o[b:d]+o[a:b]+o[d:]
        o2, ch2, c2 = improve(o2, dict(best[2]))
        if c2 < best[0]-1e-9:
            best = (c2, o2, ch2)
    c, order, choice = best
    return c+DWELL*n, order, [choice[v] for v in order]


def tour_time(configs, home):
    X = np.array([home]+list(configs)+[home])
    return float(tcost(X[:-1], X[1:]).sum())+DWELL*len(configs)


# ----------------------------------------------------------------------------------------------- instance
class Instance:
    def __init__(self, h_pts=0.02, h_cand=0.05):
        t0 = time.perf_counter()
        self.pf, self.pu, self.pv = face_grid(h_pts)
        self.pw = world(self.pf, self.pu, self.pv)
        self.cf, self.cu, self.cv = face_grid(h_cand)
        rows, owner = ik_view(self.cf, self.cu, self.cv)
        valid = np.unique(owner)
        remap = -np.ones(len(self.cf), int); remap[valid] = np.arange(len(valid))
        self.cf, self.cu, self.cv = self.cf[valid], self.cu[valid], self.cv[valid]
        self.Q = [rows[owner == c] for c in valid]
        self.cw = world(self.cf, self.cu, self.cv)
        self.A = self.cover_matrix(self.cf, self.cu, self.cv)
        self.t_build = time.perf_counter()-t0

    def cover_matrix(self, cf, cu, cv):
        rr, cc = [], []
        for f in range(len(FACES)):
            ci = np.flatnonzero(cf == f); pi = np.flatnonzero(self.pf == f)
            if len(ci) == 0:
                continue
            d2 = (cu[ci, None]-self.pu[None, pi])**2+(cv[ci, None]-self.pv[None, pi])**2
            a, b = np.nonzero(d2 <= RFP**2+1e-12)
            rr.append(ci[a]); cc.append(pi[b])
        rr, cc = np.concatenate(rr), np.concatenate(cc)
        return sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(cf), len(self.pf)))


def set_cover(A, target, tlimit=60):
    """Minimum-cardinality cover of the target points (ILP, HiGHS)."""
    M = A[:, target].T.tocsr()
    n = A.shape[0]
    res = milp(c=np.ones(n), constraints=LinearConstraint(M, lb=1, ub=np.inf), integrality=np.ones(n),
               bounds=Bounds(0, 1), options={'time_limit': tlimit, 'disp': False})
    x = np.flatnonzero(res.x > 0.5)
    return x, res


# ----------------------------------------------------------------------------------------------- M3: SC-GTSP LNS
class LNS:
    def __init__(self, inst, target, home, rng):
        self.I, self.home, self.rng = inst, home, rng
        self.target = target
        self.At = inst.A[:, target].tocsr()                # candidates x targets
        self.AtT = self.At.T.tocsr()
        n = len(inst.Q)
        self.QP = np.full((n, 8, 6), np.nan)
        for i, q in enumerate(inst.Q):
            self.QP[i, :len(q)] = q

    def cost(self, tour, br):
        return tour_time([self.I.Q[v][k] for v, k in zip(tour, br)], self.home)

    def counts(self, tour):
        c = np.zeros(self.At.shape[1], int)
        for v in tour:
            c[self.At.indices[self.At.indptr[v]:self.At.indptr[v+1]]] += 1
        return c

    def repair(self, tour, br, cnt):
        unc = (cnt == 0).astype(float)
        while unc.any():
            cand = np.unique(self.AtT[np.flatnonzero(unc)].indices)
            gain = self.At[cand] @ unc
            E = np.array([self.home]+[self.I.Q[v][k] for v, k in zip(tour, br)]+[self.home])
            base = tcost(E[:-1], E[1:])
            TT = tcost(self.QP[cand][:, :, None, :], E[None, None])          # (nc, 8, K+2)
            ins = TT[:, :, :-1]+TT[:, :, 1:]-base[None, None]
            ins = np.where(np.isnan(ins), np.inf, ins)
            flat = ins.reshape(len(cand), -1)
            j = flat.argmin(1); dmin = flat[np.arange(len(cand)), j]
            score = (dmin+DWELL)/np.maximum(gain, 1e-9)
            b = int(score.argmin()); v = int(cand[b])
            k, e = divmod(int(j[b]), ins.shape[2])
            tour.insert(e, v); br.insert(e, k)
            pts = self.At.indices[self.At.indptr[v]:self.At.indptr[v+1]]
            cnt[pts] += 1; unc[pts] = 0
        return tour, br, cnt

    def cleanup(self, tour, br, cnt):
        while True:
            E = [self.home]+[self.I.Q[v][k] for v, k in zip(tour, br)]+[self.home]
            best, bi = 0., -1
            for i, v in enumerate(tour):
                pts = self.At.indices[self.At.indptr[v]:self.At.indptr[v+1]]
                if (cnt[pts] >= 2).all():
                    s = float(tcost(E[i], E[i+1])+tcost(E[i+1], E[i+2])-tcost(E[i], E[i+2]))+DWELL
                    if s > best:
                        best, bi = s, i
            if bi < 0:
                return tour, br, cnt
            v = tour.pop(bi); br.pop(bi)
            cnt[self.At.indices[self.At.indptr[v]:self.At.indptr[v+1]]] -= 1

    def polish(self, tour, br):
        c, order, configs = gtsp([self.I.Q[v] for v in tour], self.home,
                                 order=list(range(len(tour))), br=br, rng=self.rng, kicks=0)
        tour2 = [tour[i] for i in order]
        br2 = [int(np.flatnonzero((self.I.Q[v] == q).all(1))[0]) for v, q in zip(tour2, configs)]
        return tour2, br2, c

    def destroy(self, tour, br, cnt):
        K = len(tour)
        kind = self.rng.integers(3)
        if kind == 0:
            rm = set(self.rng.choice(K, size=min(K-1, self.rng.integers(2, max(3, K//6)+1)), replace=False).tolist())
        elif kind == 1:
            L = int(self.rng.integers(2, 9)); s = int(self.rng.integers(0, K))
            rm = {(s+i) % K for i in range(min(L, K-1))}
        else:
            c = self.I.cw[tour]; s = int(self.rng.integers(0, K))
            m = int(self.rng.integers(2, 7))
            rm = set(np.argsort(np.linalg.norm(c-c[s], axis=1))[:m].tolist())
        t2 = [v for i, v in enumerate(tour) if i not in rm]
        b2 = [k for i, k in enumerate(br) if i not in rm]
        return t2, b2, self.counts(t2)

    def run(self, tour, br, iters=400, tlimit=60., log=None):
        tour, br, cnt = list(tour), list(br), self.counts(tour)
        tour, br, cnt = self.repair(tour, br, cnt)
        tour, br, cnt = self.cleanup(tour, br, cnt)
        tour, br, cur = self.polish(tour, br)
        best = (cur, list(tour), list(br))
        T0 = 0.02*cur; t0 = time.perf_counter()
        for it in range(iters):
            if time.perf_counter()-t0 > tlimit:
                break
            temp = T0*(1-it/iters)
            t2, b2, c2 = self.destroy(tour, br, cnt)
            t2, b2, c2 = self.repair(t2, b2, c2)
            t2, b2, c2 = self.cleanup(t2, b2, c2)
            t2, b2, val = self.polish(t2, b2)
            if val < cur-1e-9 or (temp > 0 and self.rng.random() < math.exp(-(val-cur)/temp)):
                tour, br, cnt, cur = t2, b2, c2, val
                if cur < best[0]-1e-9:
                    best = (cur, list(tour), list(br))
                    if log is not None:
                        log.append((it, time.perf_counter()-t0, cur, len(tour)))
        return best


# ----------------------------------------------------------------------------------------------- M4: continuous
class Continuous:
    """Viewpoints as continuous (face, u, v). Every move is checked with the closed-form IK (all branches, limits,
    collision) at 1 cm sample positions of the exact feasible set {c : |c - s| <= r for every assigned point s}."""

    def __init__(self, inst, target, home, g=0.01):
        self.I, self.home, self.g = inst, home, g
        self.tf, self.tu, self.tv = inst.pf[target], inst.pu[target], inst.pv[target]

    def assign(self, F, U, V):
        """Each target point -> nearest covering viewpoint on its face (or -1)."""
        a = -np.ones(len(self.tf), int)
        for f in range(len(FACES)):
            vi = np.flatnonzero(F == f); pi = np.flatnonzero(self.tf == f)
            if len(vi) == 0 or len(pi) == 0:
                continue
            d2 = (U[vi, None]-self.tu[None, pi])**2+(V[vi, None]-self.tv[None, pi])**2
            j = d2.argmin(0); ok = d2[j, np.arange(len(pi))] <= RFP**2+1e-12
            a[pi[ok]] = vi[j[ok]]
        return a

    def samples(self, f, pu, pv):
        """Sample centres (1 cm) that cover every point (pu, pv) on face f."""
        W, H = FACES[f][4], FACES[f][5]
        if len(pu) >= 3:
            try:
                hv = ConvexHull(np.c_[pu, pv]).vertices; pu, pv = pu[hv], pv[hv]
            except Exception:
                pass
        lo_u, hi_u = max(0., pu.max()-RFP), min(W, pu.min()+RFP)
        lo_v, hi_v = max(0., pv.max()-RFP), min(H, pv.min()+RFP)
        if lo_u > hi_u or lo_v > hi_v:
            return np.zeros(0), np.zeros(0)
        us = np.arange(lo_u, hi_u+1e-9, self.g); vs = np.arange(lo_v, hi_v+1e-9, self.g)
        uu, vv = np.meshgrid(us, vs, indexing='ij'); uu, vv = uu.ravel(), vv.ravel()
        d2 = ((uu[:, None]-pu[None])**2+(vv[:, None]-pv[None])**2).max(1)
        ok = d2 <= RFP**2+1e-12
        return uu[ok], vv[ok]

    def best_place(self, f, pu, pv, qa, qb):
        """Best (u, v, q) covering the points, by local travel time qa -> q -> qb."""
        su, sv = self.samples(f, pu, pv)
        if len(su) == 0:
            return None
        rows, owner = ik_view(np.full(len(su), f), su, sv)
        if len(rows) == 0:
            return None
        c = tcost(qa[None], rows)+tcost(rows, qb[None])
        j = int(c.argmin())
        return float(c[j]), su[owner[j]], sv[owner[j]], rows[j]

    def run(self, F, U, V, Qv, max_rounds=6, log=None):
        F, U, V = np.array(F), np.array(U, float), np.array(V, float)
        Qv = [q.copy() for q in Qv]
        cur = tour_time(Qv, self.home)
        t0 = time.perf_counter()
        for rnd in range(max_rounds):
            start = cur
            # (a) move each viewpoint inside its exact feasible set (branch may switch)
            a = self.assign(F, U, V)
            for i in range(len(F)):
                pts = np.flatnonzero(a == i)
                if len(pts) == 0:
                    continue
                qa = self.home if i == 0 else Qv[i-1]
                qb = self.home if i == len(F)-1 else Qv[i+1]
                old = float(tcost(qa, Qv[i])+tcost(Qv[i], qb))
                r = self.best_place(F[i], self.tu[pts], self.tv[pts], qa, qb)
                if r is not None and r[0] < old-1e-9:
                    _, U[i], V[i], Qv[i] = r
            # (b) merges: drop a viewpoint, hand its points to the nearest viewpoints on the same face
            i = 0
            while i < len(F):
                a = self.assign(F, U, V)
                own = np.flatnonzero(a == i)
                others = np.flatnonzero((F == F[i]) & (np.arange(len(F)) != i))
                if len(others) == 0:
                    i += 1; continue
                d2 = (U[others, None]-self.tu[None, own])**2+(V[others, None]-self.tv[None, own])**2
                recv = others[d2.argmin(0)] if len(own) else np.zeros(0, int)
                keep = [k for k in range(len(F)) if k != i]
                F2, U2, V2, Q2 = F[keep], U[keep].copy(), V[keep].copy(), [Qv[k] for k in keep]
                ok = True
                for j in np.unique(recv):
                    pts = np.concatenate([np.flatnonzero(a == j), own[recv == j]])
                    jj = keep.index(int(j))
                    qa = self.home if jj == 0 else Q2[jj-1]
                    qb = self.home if jj == len(F2)-1 else Q2[jj+1]
                    r = self.best_place(F[j], self.tu[pts], self.tv[pts], qa, qb)
                    if r is None:
                        ok = False; break
                    _, U2[jj], V2[jj], Q2[jj] = r
                if ok:
                    new = tour_time(Q2, self.home)
                    if new < cur-1e-9:
                        F, U, V, Qv, cur = F2, U2, V2, Q2, new
                        continue
                i += 1
            # (c) order + branches again (all branches at the current positions)
            rows, owner = ik_view(F, U, V)
            Qs = [rows[owner == k] for k in range(len(F))]
            for k in range(len(F)):                          # keep the current config even if rounding drops it
                if not (np.abs(Qs[k]-Qv[k]).max(1) < 1e-6).any() if len(Qs[k]) else True:
                    Qs[k] = np.vstack([Qs[k], Qv[k][None]]) if len(Qs[k]) else Qv[k][None]
            c, order, configs = gtsp(Qs, self.home, order=list(range(len(F))), kicks=10)
            if c < tour_time(Qv, self.home)-1e-9:
                F, U, V, Qv = F[order], U[order], V[order], [np.asarray(q) for q in configs]
            cur = tour_time(Qv, self.home)
            if log is not None:
                log.append((rnd, time.perf_counter()-t0, cur, len(F)))
            if cur > start-1e-6:
                break
        return cur, F, U, V, Qv


# ----------------------------------------------------------------------------------------------- checks
def verify(inst, target, F, U, V, Qv, home):
    """Independent check: coverage of every target, configs = closed-form IK at (F,U,V), limits, collision."""
    cov = np.zeros(len(inst.pf), bool)
    for f, u, v in zip(F, U, V):
        m = (inst.pf == f) & ((inst.pu-u)**2+(inst.pv-v)**2 <= RFP**2+1e-12)
        cov |= m
    P = world(np.array(F), np.array(U), np.array(V))+STANDOFF*NORMALS[np.array(F)]
    Fl = RB.tool_pose(np.array(Qv))
    tcp = Fl[:, :3, 3]
    axis_err = np.abs(Fl[:, :3, 2]+NORMALS[np.array(F)]).max()
    return dict(covered=bool(cov[target].all()), n_uncovered=int((~cov[target]).sum()),
                pos_err=float(np.abs(tcp-P).max()), axis_err=float(axis_err),
                limits=bool(RB.in_limits(np.array(Qv)).all()), collision_free=bool(collision_free(np.array(Qv)).all()),
                time=tour_time(Qv, home), n=len(Qv))


def phi_check(inst, n=200, rng=None):
    """Rotating the camera about its own axis changes J6 only (J1..J5 identical, J6 shifted by phi)."""
    rng = rng or np.random.default_rng(1)
    idx = rng.choice(len(inst.cf), size=min(n, len(inst.cf)), replace=False)
    worst5, worst6 = 0., 0.
    for c in idx:
        f = inst.cf[c]
        P = (world(inst.cf[[c]], inst.cu[[c]], inst.cv[[c]])+STANDOFF*NORMALS[f])
        R0 = ROTS[f]
        phi = rng.uniform(-np.pi, np.pi)
        Rz = np.array([[math.cos(phi), -math.sin(phi), 0], [math.sin(phi), math.cos(phi), 0], [0, 0, 1]])
        r0, _ = RB.solve(P, R0)
        r1, _ = RB.solve(P, R0@Rz)
        if len(r0) != len(r1):
            return None
        for q in r0:
            d = np.abs(r1[:, :5]-q[None, :5]).max(1); j = int(d.argmin())
            worst5 = max(worst5, float(d[j]))
            dp = abs((r1[j, 5]-q[5]-phi+np.pi) % (2*np.pi)-np.pi)
            dm = abs((r1[j, 5]-q[5]+phi+np.pi) % (2*np.pi)-np.pi)
            worst6 = max(worst6, min(dp, dm))
    return worst5, worst6


def main():
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    rng = np.random.default_rng(0)
    out = {}
    print(f'footprint r = {RFP:.3f} m, standoff {STANDOFF} m (from camera_optical_frame), half fov {math.degrees(HALF_FOV):.1f} deg, '
          f'dwell {DWELL} s, margin {MARGIN} m, vmax {np.round(VMAX, 3)}')

    inst = Instance(0.02, 0.05)
    print(f'[coarse 5cm] points {len(inst.pf)}, valid candidates {len(inst.Q)}, configs {sum(len(q) for q in inst.Q)}'
          f', build {inst.t_build:.1f}s, IK {IK_CALLS[1]*1e3:.1f} ms for {IK_CALLS[0]} poses')
    target = np.flatnonzero(np.asarray(inst.A.sum(0)).ravel() > 0)
    print('phi check (max |dJ1..5|, max |dJ6 - phi|):', phi_check(inst))
    for f, (name, *_ ) in enumerate(FACES):
        m = inst.pf == f
        print(f'  {name:10s} points {m.sum():5d}  coverable {np.isin(np.flatnonzero(m), target).mean()*100:5.1f}%  '
              f'candidates {np.sum(inst.cf == f)}')
    fine = Instance(0.02, 0.02)
    tf = np.flatnonzero(np.asarray(fine.A.sum(0)).ravel() > 0)
    print(f'[fine 2cm] valid candidates {len(fine.Q)}, configs {sum(len(q) for q in fine.Q)}, build {fine.t_build:.1f}s;'
          f' coverable points {len(tf)} vs coarse {len(target)} (fine covers coarse targets: {np.isin(target, tf).all()})')

    # home: camera above the box centre looking down, the solution nearest the yml retract pose
    rows, _ = ik_view(np.array([0]), np.array([0.3]), np.array([0.4]))
    home = rows[np.abs(rows[:, :5]-np.array(RETRACT[:5])).sum(1).argmin()]
    print('home', np.round(home, 3))

    # --- M1 / M2 (coarse)
    t = time.perf_counter(); sc, res = set_cover(inst.A, target, 120); t_sc = time.perf_counter()-t
    print(f'set cover: {len(sc)} viewpoints (status {res.status}, gap {getattr(res, "mip_gap", None)}), {t_sc:.1f}s')
    t = time.perf_counter()
    home_cam = world(np.array([0]), np.array([0.3]), np.array([0.4]))[0]+STANDOFF*NORMALS[0]
    X = np.vstack([home_cam[None], inst.cw[sc]+STANDOFF*NORMALS[inst.cf[sc]]])
    D = np.linalg.norm(X[:, None]-X[None], axis=-1)
    tt = local_search(np.arange(len(X), dtype=np.int64), D)
    order = [sc[i-1] for i in tt[1:]]
    c1, idx = dp_branches([inst.Q[v] for v in order], home)
    m1 = [inst.Q[v][k] for v, k in zip(order, idx)]
    t_m1 = time.perf_counter()-t
    out['M1'] = (verify(inst, target, inst.cf[order], inst.cu[order], inst.cv[order], m1, home), t_sc+t_m1)
    t = time.perf_counter()
    c2, o2, cfg2 = gtsp([inst.Q[v] for v in sc], home, rng=rng, kicks=40)
    t_m2 = time.perf_counter()-t
    order2 = [sc[i] for i in o2]
    out['M2'] = (verify(inst, target, inst.cf[order2], inst.cu[order2], inst.cv[order2], cfg2, home), t_sc+t_m2)

    # --- M3 (coarse): LNS from the M2 tour
    lns = LNS(inst, target, home, np.random.default_rng(0))
    br2 = [int(np.flatnonzero((inst.Q[v] == q).all(1))[0]) for v, q in zip(order2, cfg2)]
    log3 = []
    t = time.perf_counter(); c3, tour3, b3 = lns.run(order2, br2, iters=600, tlimit=120, log=log3)
    t_m3 = time.perf_counter()-t
    cfg3 = [inst.Q[v][k] for v, k in zip(tour3, b3)]
    out['M3'] = (verify(inst, target, inst.cf[tour3], inst.cu[tour3], inst.cv[tour3], cfg3, home), t_sc+t_m2+t_m3)

    # --- M4: continuous moves from M3
    cont = Continuous(inst, target, home)
    log4 = []
    t = time.perf_counter()
    c4, F4, U4, V4, Q4 = cont.run(inst.cf[tour3], inst.cu[tour3], inst.cv[tour3], cfg3, log=log4)
    t_m4 = time.perf_counter()-t
    out['M4'] = (verify(inst, target, F4, U4, V4, Q4, home), t_sc+t_m2+t_m3+t_m4)

    # --- M3 on the fine candidate grid (same targets), for the "denser grid instead of continuous moves" question
    t = time.perf_counter(); scf, resf = set_cover(fine.A, target, 120); t_scf = time.perf_counter()-t
    cf2, of2, cfgf2 = gtsp([fine.Q[v] for v in scf], home, rng=rng, kicks=40)
    ordf = [scf[i] for i in of2]
    brf = [int(np.flatnonzero((fine.Q[v] == q).all(1))[0]) for v, q in zip(ordf, cfgf2)]
    lnsf = LNS(fine, target, home, np.random.default_rng(0))
    t2 = time.perf_counter(); c3f, tour3f, b3f = lnsf.run(ordf, brf, iters=600, tlimit=240); t_m3f = time.perf_counter()-t
    cfg3f = [fine.Q[v][k] for v, k in zip(tour3f, b3f)]
    out['M3-fine'] = (verify(fine, target, fine.cf[tour3f], fine.cu[tour3f], fine.cv[tour3f], cfg3f, home), t_m3f)
    print(f'fine set cover: {len(scf)} viewpoints, {t_scf:.1f}s; M2-fine time {cf2:.2f}s')

    print('\nmethod    viewpoints  tour_time_s  travel_s  covered  limits  coll_free  pos_err   axis_err  compute_s')
    for k, (v, tc) in out.items():
        print(f'{k:8s}  {v["n"]:10d}  {v["time"]:11.2f}  {v["time"]-DWELL*v["n"]:8.2f}  {str(v["covered"]):7s}  '
              f'{str(v["limits"]):6s}  {str(v["collision_free"]):9s}  {v["pos_err"]:.1e}  {v["axis_err"]:.1e}  {tc:8.1f}')
    print('M3 log (iter, s, cost, n):', [(a, round(b, 1), round(c, 2), d) for a, b, c, d in log3[-8:]])
    print('M4 log (round, s, cost, n):', [(a, round(b, 1), round(c, 2), d) for a, b, c, d in log4])
    print(f'IK total: {IK_CALLS[0]} poses in {IK_CALLS[1]:.2f}s ({IK_CALLS[1]/max(IK_CALLS[0], 1)*1e6:.2f} us/pose)')


if __name__ == '__main__':
    main()
