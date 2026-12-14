#!/usr/bin/env python3
"""Robot-aware viewpoint extraction by approximation (box of probe.py, normal views, camera roll fixed to the face).

1. Feasibility map per face: F = {(u, v) : the normal view aimed at (u, v) has an IK solution within the joint limits
   and free of collision (yml spheres: box, floor, self)}. Adaptive quadtree: 5 cm cells, a cell is split while its
   4 corners and centre disagree, down to the finest cell (FINE m). Reference: the uniform grid at FINE.
2. Viewable target: surface points within r - delta of F (only views on the same face count, as in probe.py).
   delta > 0 is needed: a point at exactly r from F is seen only from its nearest point of F, so covering the whole
   r-band would need a viewpoint at every boundary point of F.
3. Extraction, then order + IK (probe.gtsp) for each:
   A  robot-unaware hex lattice (spacing r*sqrt(3)), infeasible lattice points dropped (how the repo's surface sampling
      behaves when unreachable viewpoints are removed later)
   B  robot-aware: the same lattice, infeasible points moved to the nearest feasible point, then greedy patching of
      what is still uncovered, then removal of redundant views
   C  minimum set cover (ILP) over feasible candidates on a 2.5 cm lattice (reference count)
"""
import os, sys, time, math
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import probe as P

FINE = float(os.environ.get('FINE', 0.00625))
H0 = 0.05
LEVELS = int(round(math.log2(H0/FINE)))
EVALS = [0]


def feasible(f, U, V):
    U, V = np.asarray(U, float), np.asarray(V, float)
    EVALS[0] += len(U)
    _, owner = P.ik_view(np.full(len(U), f), U, V)
    ok = np.zeros(len(U), bool); ok[owner] = True
    return ok


def quadtree(f):
    """Leaves (iu, iv, size) in FINE units with a class; corner/centre values cached by integer key."""
    _, _, _, _, W, H = P.FACES[f]
    nu, nv = int(round(W/FINE)), int(round(H/FINE))
    s0 = 2**LEVELS
    cache = {}

    def vals(keys):
        need = [k for k in keys if k not in cache]
        if need:
            k = np.array(need)
            ok = feasible(f, np.minimum(k[:, 0], nu)*FINE, np.minimum(k[:, 1], nv)*FINE)
            cache.update(zip(map(tuple, need), ok))
        return np.array([cache[k] for k in keys])

    cells = [(i, j, s0) for i in range(0, nu, s0) for j in range(0, nv, s0)]
    leaves = []
    while cells:
        keys = []
        for i, j, s in cells:
            h = s//2
            keys += [(i, j), (i+s, j), (i, j+s), (i+s, j+s), (i+h, j+h)]
        v = vals(keys).reshape(-1, 5)
        nxt = []
        for (i, j, s), c in zip(cells, v):
            if c.all() or not c.any() or s == 1:
                leaves.append((i, j, s, bool(c[4])))
            else:
                h = s//2
                nxt += [(i, j, h), (i+h, j, h), (i, j+h, h), (i+h, j+h, h)]
        cells = nxt
    # class of every finest cell centre (the map at FINE resolution)
    cls = np.zeros((nu, nv), bool)
    for i, j, s, c in leaves:
        cls[i:i+s, j:j+s] = c
    return cls, len(cache)


def main():
    r = P.RFP
    t0 = time.perf_counter()
    maps, n_eval_qt = {}, 0
    for f in range(len(P.FACES)):
        cls, n = quadtree(f); maps[f] = cls; n_eval_qt += n
    t_qt = time.perf_counter()-t0
    # reference: uniform grid of cell centres at FINE
    t0 = time.perf_counter(); EVALS[0] = 0; ref = {}
    for f in range(len(P.FACES)):
        nu, nv = maps[f].shape
        uu, vv = np.meshgrid((np.arange(nu)+.5)*FINE, (np.arange(nv)+.5)*FINE, indexing='ij')
        ref[f] = feasible(f, uu.ravel(), vv.ravel()).reshape(nu, nv)
    t_ref = time.perf_counter()-t0
    n_ref = sum(m.size for m in ref.values())
    print(f'feasibility map at {FINE*1000:.2f} mm: quadtree {n_eval_qt} evaluations {t_qt:.1f}s | uniform {n_ref} '
          f'evaluations {t_ref:.1f}s')
    for f, (name, *_) in enumerate(P.FACES):
        a, b = maps[f], ref[f]
        print(f'  {name:10s} feasible area {b.mean()*100:5.1f}%  quadtree misclassified {np.mean(a != b)*100:.2f}% '
              f'(cells {np.sum(a != b)})')

    # targets and candidate structures (from the reference map, finest cell centres)
    pts, feas = {}, {}
    for f in range(len(P.FACES)):
        nu, nv = ref[f].shape
        uu, vv = np.meshgrid((np.arange(nu)+.5)*FINE, (np.arange(nv)+.5)*FINE, indexing='ij')
        pts[f] = np.c_[uu.ravel(), vv.ravel()]
        feas[f] = pts[f][ref[f].ravel()]

    def targets(delta):
        T = {}
        for f in pts:
            if len(feas[f]) == 0:
                T[f] = np.zeros((0, 2)); continue
            d, _ = cKDTree(feas[f]).query(pts[f])
            T[f] = pts[f][d <= r-delta+1e-12]
        return T

    def coverage(views, T):
        cov, tot = 0, 0
        for f in T:
            tot += len(T[f])
            V = np.array([c for g, c in views if g == f])
            if len(V) and len(T[f]):
                d, _ = cKDTree(V).query(T[f]); cov += int(np.sum(d <= r+1e-9))
        return cov, tot

    def hex_lattice(f):
        _, _, _, _, W, H = P.FACES[f]
        s = r*math.sqrt(3); dy = s*math.sqrt(3)/2
        out, row, y = [], 0, 0.0
        while y <= H+dy:
            x = (s/2 if row % 2 else 0.0)
            while x <= W+s:
                out.append((min(max(x, 0), W), min(max(y, 0), H)))
                x += s
            y += dy; row += 1
        return np.unique(np.round(np.array(out), 9), axis=0)

    def greedy_patch(views, T, cand_step=2):
        """Add feasible candidates (every cand_step-th finest centre) covering most uncovered targets; then drop
        views whose targets are all covered by others."""
        views = list(views)
        for f in T:
            if len(T[f]) == 0:
                continue
            V = np.array([c for g, c in views if g == f]).reshape(-1, 2)
            unc = np.ones(len(T[f]), bool)
            if len(V):
                d, _ = cKDTree(V).query(T[f]); unc = d > r+1e-9
            nu, nv = ref[f].shape
            m = np.zeros_like(ref[f]); m[::cand_step, ::cand_step] = True
            C = pts[f][(ref[f] & m).ravel()]
            tree = cKDTree(T[f])
            lists = tree.query_ball_point(C, r+1e-9)
            while unc.any():
                gain = np.array([unc[l].sum() for l in lists])
                k = int(gain.argmax())
                if gain[k] == 0:
                    break
                views.append((f, C[k])); unc[lists[k]] = False
        # redundancy removal (fewest unique targets first)
        changed = True
        while changed:
            changed = False
            for f in T:
                idx = [i for i, (g, _) in enumerate(views) if g == f]
                if len(idx) < 2 or len(T[f]) == 0:
                    continue
                V = np.array([views[i][1] for i in idx])
                cnt = np.zeros(len(T[f]), int)
                lists = cKDTree(T[f]).query_ball_point(V, r+1e-9)
                for l in lists:
                    cnt[l] += 1
                uniq = [np.sum(cnt[l] == 1) for l in lists]
                for k in np.argsort(uniq):
                    if np.all(cnt[lists[k]] >= 2):
                        cnt[lists[k]] -= 1; views[idx[k]] = None; changed = True
                views = [v for v in views if v is not None]
                if changed:
                    break
        return views

    rows, _ = P.ik_view(np.array([0]), np.array([0.3]), np.array([0.4]))
    home = rows[np.abs(rows[:, :5]-np.array(P.RETRACT[:5])).sum(1).argmin()]

    def tour(views):
        F = np.array([g for g, _ in views]); UV = np.array([c for _, c in views])
        Rw, own = P.ik_view(F, UV[:, 0], UV[:, 1])
        Qs = [Rw[own == k] for k in range(len(views))]
        bad = [k for k in range(len(views)) if len(Qs[k]) == 0]
        if bad:
            return math.nan, len(bad)
        c, _, _ = P.gtsp(Qs, home, rng=np.random.default_rng(0), kicks=40)
        return c, 0

    print(f'\nfootprint r = {r:.3f} m, dwell {P.DWELL} s')
    for delta in (0.0, 0.005, 0.01, 0.02):
        T = targets(delta)
        ntar = sum(len(t) for t in T.values())
        lat = [(f, c) for f in range(len(P.FACES)) for c in hex_lattice(f)]
        okA = [feasible(f, [c[0]], [c[1]])[0] for f, c in lat]
        A = [v for v, ok in zip(lat, okA) if ok]
        B0 = []
        for (f, c), ok in zip(lat, okA):
            if ok:
                B0.append((f, c)); continue
            if len(feas[f]) == 0:
                continue
            d, k = cKDTree(feas[f]).query(c)
            if d <= r*math.sqrt(3):
                B0.append((f, feas[f][k]))
        t = time.perf_counter(); B = greedy_patch(B0, T); tB = time.perf_counter()-t
        line = f'delta {delta*1000:4.1f} mm, targets {ntar}:'
        for name, V in (('A unaware', A), ('B aware', B)):
            cov, tot = coverage(V, T)
            line += f' | {name}: {len(V)} views, covers {cov/tot*100:5.1f}%'
        print(line+f' (B greedy {tB:.1f}s)')
        if delta == 0.01:
            # C: ILP over 2.5 cm feasible candidates, targets subsampled 2x for the ILP, verified on all targets
            t = time.perf_counter()
            cand, tsub, colsT = [], [], []
            for f in T:
                m = np.zeros_like(ref[f]); m[::4, ::4] = True
                cand += [(f, c) for c in pts[f][(ref[f] & m).ravel()]]
            rr, cc, off = [], [], 0
            Tsub = {f: T[f][::2] for f in T}
            for f in T:
                ci = [i for i, (g, _) in enumerate(cand) if g == f]
                if not ci or len(Tsub[f]) == 0:
                    off += len(Tsub[f]); continue
                lists = cKDTree(Tsub[f]).query_ball_point(np.array([cand[i][1] for i in ci]), r+1e-9)
                for i, l in zip(ci, lists):
                    rr += [i]*len(l); cc += [off+x for x in l]
                off += len(Tsub[f])
            A_ = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(cand), off))
            x, res = P.set_cover(A_, np.flatnonzero(np.asarray(A_.sum(0)).ravel() > 0), 120)
            C = [cand[i] for i in x]
            cov, tot = coverage(C, T)
            print(f'  C ILP (2.5 cm candidates): {len(C)} views, covers {cov/tot*100:5.1f}% (ILP on half the targets), '
                  f'status {res.status}, {time.perf_counter()-t:.1f}s')
            C = greedy_patch(C, T)
            for name, V in (('A unaware (holes left)', A), ('B aware', B), ('C ILP + patch', C)):
                cov, tot = coverage(V, T)
                c, nb = tour(V)
                print(f'  tour {name:22s}: {len(V)} views, covers {cov/tot*100:5.1f}%, tour {c:.2f}s' +
                      (f' ({nb} views without IK)' if nb else ''))


if __name__ == '__main__':
    main()
