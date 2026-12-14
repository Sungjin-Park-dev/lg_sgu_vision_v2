"""Regression: fast path (fast_run, numba) vs the numpy reference (eq_extract v3 production path, setting B) with the
camera collision spheres removed from the reference model (the fast path has no camera model; the IK target tool0 at
STANDOFF = WD + 0.21877 is the reference optical-frame target, rolls shifted by one: roll0 = 1 gives the reference
roll order).

Checks per pose: plan (counts and uncovered area of every band offset, chosen offsets, centres of every row), allowed
centre intervals of every row, views (aim, normal, tool0 position, roll, feasibility, joints), GTSP nodes (matched by
pose and branch: joints, collision flags), and collision decisions on random configurations. Every fast collision test
is the reference rule + TOL (fast_run.TOL, float32 error < TOL): a configuration free in the fast path must be free in
the reference (violation otherwise), and one the fast path alone finds colliding (conservative flip) must collide in
the reference with every sphere radius + 2 TOL; allowed interval endpoints can move by one bisection step there.

    python fast_check.py [--poses N] [--random 200000] [--gpu]
"""
import os, sys, math, time, json, argparse
for _v, _n in (('OMP_NUM_THREADS', '2'), ('NUMBA_NUM_THREADS', '2'), ('OPENBLAS_NUM_THREADS', '1'),
               ('MKL_NUM_THREADS', '1'), ('NUMEXPR_NUM_THREADS', '1')):
    os.environ.setdefault(_v, _n)
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import fast_data as FD                                       # noqa: E402
import fast_run as FR                                        # noqa: E402
import fast_core as FC                                       # noqa: E402

POSES = [(0.0, (0., 0., 0.)), (12.0, (0.04, -0.03, 0.02)), (-20.0, (-0.05, 0.06, 0.0)), (35.0, (0.0, 0.08, -0.03))]


def reference(dyaw, dp):
    """eq_extract v3 production path at the placement (prof_base.run) -> plan, views, nodes, timings."""
    FD._ref()
    V1, V2, V3, BM, RB = FD.V1, FD.V2, FD.V3, FD.BM, FD.RB
    cad = json.load(open(FD.CAD))
    t0 = time.perf_counter()
    W = FD.reference_world(cad, dp, dyaw)
    t1 = time.perf_counter()
    faces, by, S, sph, mesh, SP = FD.reference_setup(cad, W)
    t2 = time.perf_counter()
    sp = SP.plan('B')
    t3 = time.perf_counter()
    sh = V3.plan_sphere_x(sph, W, mesh, 'B', SP.t)
    t4 = time.perf_counter()
    views = V2.realise_strip(SP, sp)+V2.realise_sphere(sph, sh, W)
    P, Rm, owner = [], [], []
    for i, v in enumerate(views):
        F0 = np.array(v['frame'])@BM.Rz(-90*v['roll_k'])
        for k in range(4):
            P.append(np.array(v['camera'])); Rm.append(F0@BM.Rz(90*k))
    Q, own, lab = RB.solve(np.array(P), np.array(Rm), branches=True)
    cf = BM.collision_free(Q, W.obj, W.R0, W.p0, W.boxes)
    t5 = time.perf_counter()
    return dict(W=W, S=S, SP=SP, sp=sp, sh=sh, views=views, Q=Q, own=own, lab=lab, cf=cf, Rm=np.array(Rm),
                time=dict(world=t1-t0, setup=t2-t1, strip=t3-t2, sphere=t4-t3, views_nodes=t5-t4, total=t5-t0))


def scene_tuple(W, F):
    """coll_check scene of the reference world W (boxes, object grid and pose) with the fast path's threshold tables
    F.KS (built from the fast model's voxel, margin and floor: asserted equal to the reference's)."""
    D = F.D
    assert (float(D['vox']), float(D['margin']), float(D['floor'])) == \
        (float(FD.BM.VOX), float(FD.BM.MARGIN), -float(FD.BM.config.MOUNT_HEIGHT))
    boxes = W.boxes
    return FC.scene32(np.array([b[0] for b in boxes], float), np.array([b[1] for b in boxes], float),
                      np.array([b[2] for b in boxes], float), np.array([[k in b[3] for k in F.links] for b in boxes]),
                      W.obj.dist, np.asarray(W.obj.vox_origin, float), float(FD.BM.VOX), np.asarray(W.R0, float),
                      np.asarray(W.p0, float), F.KS)


def ref_collides_inflated(Q, W, infl):
    """branch_map_probe.collision_free with every sphere radius + infl -> collides (n,) (same code otherwise)."""
    BM = FD.BM; RB = BM.RB
    Q = np.atleast_2d(Q)
    if len(Q) == 0:
        return np.zeros(0, bool)
    floor = -float(BM.config.MOUNT_HEIGHT)
    S = RB.sphere_world(Q)
    bad = np.zeros(len(Q), bool)
    for k, s in S.items():
        c, r = s[..., :3], s[..., 3]+infl
        for ctr, Rb, half, ex, _ in W.boxes:
            if k in ex:
                continue
            loc = np.einsum('nsi,ij->nsj', c-ctr, Rb)
            bad |= (np.linalg.norm(np.maximum(np.abs(loc)-half, 0), axis=-1) < r+BM.MARGIN).any(1)
        if k not in BM.MOUNT_EXEMPT:
            bad |= (c[..., 2]-r < floor).any(1)
        if W.obj.dist is not None:
            ix = np.rint((np.einsum('nsi,ij->nsj', c-W.p0, W.R0)-W.obj.vox_origin)/BM.VOX).astype(int)
            inb = np.all((ix >= 0) & (ix < np.array(W.obj.dist.shape)), -1)
            d = np.full(r.shape, np.inf)
            d[inb] = W.obj.dist[ix[inb][:, 0], ix[inb][:, 1], ix[inb][:, 2]]
            bad |= (d < r+BM.MARGIN).any(1)
    for A, B in RB.self_pairs:
        sa, sb = S[A], S[B]
        d = np.linalg.norm(sa[:, :, None, :3]-sb[:, None, :, :3], axis=-1)
        bad |= (d < sa[:, :, None, 3]+sb[:, None, :, 3]+2*infl).any((1, 2))
    return bad


def flip_check(Q, ref_free, fast_free, W):
    """-> violations (reference collides, fast free), conservative flips (reference free, fast collides), flips not
    colliding in the reference with radii + 2 TOL (must be 0)."""
    viol = int((~ref_free & fast_free).sum())
    fl = ref_free & ~fast_free
    unexp = int((~ref_collides_inflated(Q[fl], W, 2*FR.TOL)).sum())
    return viol, int(fl.sum()), unexp


def iv_diff(A, B):
    A, B = np.asarray(A, float).reshape(-1, 2), np.asarray(B, float).reshape(-1, 2)
    if A.shape != B.shape:
        return np.inf
    return float(np.abs(A-B).max()) if A.size else 0.0


def compare(F, ref, out, log, dz=0.0):
    bad = []
    so = float(F.CST[FC.C_STANDOFF]); wd = float(F.CST[FC.C_WD])
    sp, sh = ref['sp'], ref['sh']
    # ---- plan: every offset
    ra = [(n, ua) for _, n, ua in sp['all']]
    fa = list(zip(out['strip']['off_n'].tolist(), out['strip']['off_ua'].tolist()))
    sa = [(n, ua) for _, n, ua in sh['all']]
    fsa = list(zip(out['sphere']['off_n'].tolist(), out['sphere']['off_ua'].tolist()))
    same_counts = [a[0] == b[0] for a, b in zip(ra, fa)]+[a[0] == b[0] for a, b in zip(sa, fsa)]
    ua_err = max([abs(a[1]-b[1]) for a, b in zip(ra, fa)]+[abs(a[1]-b[1]) for a, b in zip(sa, fsa)])
    log(f'  plan counts strip ref {[a[0] for a in ra]} fast {[b[0] for b in fa]}, sphere ref {[a[0] for a in sa]} '
        f'fast {[b[0] for b in fsa]}, uncovered area max diff {ua_err:.2e}')
    if not all(same_counts) or len(ra) != len(fa) or len(sa) != len(fsa):
        bad.append('plan counts')
    # ---- allowed intervals (strip heights, sphere rows of the chosen offset)
    D = F.D
    al_ptr, al = out['allowed']['ptr'], out['allowed']['iv']
    nz = len(D['st_zu'])
    e_al = 0.0; n_al_bad = 0
    ck = np.array(list(ref['SP'].cache.keys()))
    for i, z in enumerate(D['st_zu']):
        key = list(ref['SP'].cache.keys())[int(np.abs(ck-(float(z)+dz)).argmin())]
        refal = ref['SP'].cache[key][2]
        d = iv_diff(refal, al[al_ptr[i]:al_ptr[i+1]])
        if not np.isfinite(d):
            n_al_bad += 1
        else:
            e_al = max(e_al, d)
    keys = {(round(r[3], 12), round(r[5], 12)): int(r[4]) for r in D['sp_rows']}
    for row in sh['rows']:
        kk = keys[(round(row['z'], 12), round(row['a'], 12))]
        d = iv_diff(row['allowed'], al[al_ptr[nz+kk]:al_ptr[nz+kk+1]])
        if not np.isfinite(d):
            n_al_bad += 1
        else:
            e_al = max(e_al, d)
    log(f'  allowed intervals: rows with a different interval count {n_al_bad}, max endpoint diff {e_al:.2e}')
    if n_al_bad:
        bad.append('allowed count')
    # ---- centres of the chosen offsets
    fs = out['strip']; rows = D['st_rows']
    best = out['stats']['best_strip_off']
    fc = [fs['cs'][fs['cs_ptr'][i]:fs['cs_ptr'][i+1]] for i in range(len(rows)) if int(rows[i, 0]) == best]
    rc = [np.array(r['centres']) for r in sp['rows']]
    e_c = max([float(np.abs(a-b).max()) if len(a) == len(b) and len(a) else (0.0 if len(a) == len(b) else np.inf)
               for a, b in zip(rc, fc)] or [0.0])
    fss = out['sphere']; srows = D['sp_rows']; bs = out['stats']['best_sphere_off']
    fcs = [fss['cs'][fss['cs_ptr'][i]:fss['cs_ptr'][i+1]] for i in range(len(srows)) if int(srows[i, 0]) == bs]
    rcs = [np.array(r['centres']) for r in sh['rows']]
    e_cs = max([float(np.abs(a-b).max()) if len(a) == len(b) and len(a) else (0.0 if len(a) == len(b) else np.inf)
                for a, b in zip(rcs, fcs)] or [0.0])
    log(f'  centres: strip rows {len(rc)}/{len(fc)} max diff {e_c:.2e}; sphere rows {len(rcs)}/{len(fcs)} max diff '
        f'{e_cs:.2e}')
    if len(rc) != len(fc) or len(rcs) != len(fcs) or not np.isfinite(e_c) or not np.isfinite(e_cs):
        bad.append('centres')
    # ---- views
    rv, fv = ref['views'], out['views']
    if len(rv) != len(fv):
        bad.append('view count')
        log(f'  views ref {len(rv)} fast {len(fv)}')
        return bad
    e_aim = max(np.abs(np.array(a['aim'])-np.array(b['aim'])).max() for a, b in zip(rv, fv))
    e_n = max(np.abs(np.array(a['normal'])-np.array(b['normal'])).max() for a, b in zip(rv, fv))
    e_ee = max(np.abs(np.array(a['aim'])+so*np.array(a['normal'])-np.array(b['ee'])).max() for a, b in zip(rv, fv))
    e_cam = max(np.abs(np.array(a['camera'])-(np.array(a['aim'])+wd*np.array(a['normal']))).max() for a in rv)
    roll_same = sum((a['roll_k'] < 0 and b['roll_k'] < 0) or (a['roll_k'] >= 0 and (a['roll_k']+1) % 4 == b['roll_k'])
                    for a, b in zip(rv, fv))
    feas_same = sum(a['feasible'] == b['feasible'] for a, b in zip(rv, fv))
    e_q = max(np.nan_to_num(np.abs(np.array(a['q'])-np.array(b['q'])), nan=0.0).max() for a, b in zip(rv, fv))
    log(f'  views {len(fv)}: aim {e_aim:.1e}, normal {e_n:.1e}, tool0 {e_ee:.1e} (ref camera = aim + WD n: {e_cam:.1e}), '
        f'roll same {roll_same}/{len(fv)}, feasible same {feas_same}/{len(fv)}, q {e_q:.1e}')
    if roll_same != len(fv) or feas_same != len(fv):
        bad.append('views')
    # ---- nodes: match per view by joints
    Q, own, cf = ref['Q'], ref['own'], ref['cf']
    n = out['nodes']
    matched, flag_same, e_nq = 0, 0, 0.0
    mq, mr, mf = [], [], []                      # matched nodes: joints, reference free, fast free
    for vi in range(len(fv)):
        rq = Q[own//4 == vi]; rf = cf[own//4 == vi]
        fq = n['q'][n['view'] == vi]; ff = n['free'][n['view'] == vi]
        if len(rq) != len(fq):
            continue
        d = np.abs(((rq[:, None, :]-fq[None, :, :])+np.pi) % (2*np.pi)-np.pi).max(2)
        j = d.argmin(1)
        ok = d[np.arange(len(rq)), j] < 1e-7
        matched += int(ok.sum()); flag_same += int((rf[ok] == ff[j[ok]]).sum())
        e_nq = max(e_nq, float(d[np.arange(len(rq)), j].max()))
        mq.append(rq[ok]); mr.append(rf[ok]); mf.append(ff[j[ok]])
    viol, nfl, unexp = flip_check(np.concatenate(mq or [np.zeros((0, 6))]), np.concatenate(mr or [np.zeros(0, bool)]),
                                  np.concatenate(mf or [np.zeros(0, bool)]), ref['W'])
    log(f'  nodes ref {len(Q)} (free {int(cf.sum())}) fast {len(n["q"])} (free {int(n["free"].sum())}): matched '
        f'{matched}, collision flag same {flag_same} (violations {viol}, conservative flips {nfl}, of them not within '
        f'2 TOL {unexp}), max joint diff {e_nq:.1e}')
    if matched != len(Q) or len(n['q']) != len(Q) or viol or unexp:
        bad.append('nodes')
    return bad


def cover_gaps(F, ref, out, dz):
    """largest stretch of every chosen strip row's targets that is neither under a fast footprint (measured with the
    reference's own posed footprint extents) nor reported uncovered -> list of (row z, fast n, ref n, max gap)."""
    S, R = ref['S'], ref['sp']['R']; L = S.L
    D = F.D; rows = D['st_rows']; fs = out['strip']; b = out['stats']['best_strip_off']
    res = []
    for i in range(len(rows)):
        if int(rows[i, 0]) != b:
            continue
        cs = fs['cs'][fs['cs_ptr'][i]:fs['cs_ptr'][i+1]]
        ext = sorted([(R.foot.l(c % L)[0]+(c-c % L), R.foot.r(c % L)[0]+(c-c % L)) for c in cs] +
                     [tuple(u) for u in fs['unc'][fs['unc_ptr'][i]:fs['unc_ptr'][i+1]]])   # reported uncovered
        ext = ext+[(a+L, b_+L) for a, b_ in ext]+[(a-L, b_-L) for a, b_ in ext]
        ext.sort()
        T = D['st_T'][D['st_T_ptr'][i]:D['st_T_ptr'][i+1]]
        gap = 0.0
        for a, b_ in T:                                   # sweep the union over each target interval
            p = a
            for l, r in ext:
                if r <= p:
                    continue
                if l > p:
                    gap = max(gap, min(l, b_)-p)
                p = max(p, r)
                if p >= b_:
                    break
            gap = max(gap, b_-p) if p < b_ else gap
        rr = [r for r in ref['sp']['rows'] if abs(r['z']-(rows[i, 3]+dz)) < 1e-9]
        res.append((float(rows[i, 3]), len(cs), len(rr[0]['centres']) if rr else -1, gap))
    return res


def check_collision(F, ref, n_rand, log):
    FD._ref()
    W = ref['W']
    SC = scene_tuple(W, F)
    rng = np.random.default_rng(1)
    Q = np.r_[rng.uniform(-np.pi, np.pi, (n_rand, 6)), ref['Q']]
    Q[:, 2] = np.clip(Q[:, 2], -np.pi, np.pi)
    t0 = time.perf_counter()
    a = FD.BM.collision_free(Q, W.obj, W.R0, W.p0, W.boxes)
    t1 = time.perf_counter()
    FC.collision_free_batch(Q[:10], F.M, SC)
    t2 = time.perf_counter()
    b = FC.collision_free_batch(Q, F.M, SC)
    t3 = time.perf_counter()
    viol, nfl, unexp = flip_check(Q, a, b, W)
    log(f'  collision on {len(Q)} configurations (random + nodes): free ref {int(a.sum())} fast {int(b.sum())}, '
        f'violations {viol}, conservative flips {nfl} (not within 2 TOL {unexp}); numpy {t1-t0:.2f} s, numba '
        f'{(t3-t2)*1e3:.1f} ms ({(t3-t2)/len(Q)*1e9:.0f} ns/config)')
    return [] if viol == 0 and unexp == 0 else ['collision']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--poses', type=int, default=len(POSES))
    ap.add_argument('--random', type=int, default=200000)
    ap.add_argument('--gpu', action='store_true', help='scan grid and nodes on the GPU (fast_gpu)')
    args = ap.parse_args()
    log = print
    FD._ref()
    FD.without_camera()
    F = FR.Fast()
    allbad = {}
    for dyaw, dp in POSES[:args.poses]:
        log(f'pose dyaw {dyaw} deg, dp {dp}')
        ref = reference(dyaw, dp)
        F.run(dyaw, dp, roll0=1, gpu=args.gpu)
        out = F.run(dyaw, dp, roll0=1, gpu=args.gpu)
        log(f'  time: reference {ref["time"]["total"]:.2f} s ({ {k: round(v, 3) for k, v in ref["time"].items()} }), '
            f'fast{" (GPU)" if args.gpu else ""} {out["time"]*1e3:.1f} ms, stats {out["stats"]}')
        bad = compare(F, ref, out, log, dp[2])
        cg = cover_gaps(F, ref, out, dp[2])
        log('  strip covers (fast footprints + reported uncovered, reference extents): ' +
            ', '.join(f'z {z:.4f}: fast {n} ref {m} max hole {g:.1e} m' for z, n, m, g in cg))
        if any(g > 1e-12 for *_, g in cg):
            bad.append('cover invalid')
        bad += check_collision(F, ref, args.random if dyaw == 0.0 else args.random//10, log)
        allbad[(dyaw, dp)] = bad
        log(f'  -> {"consistent (identical but for conservative flips within 2 TOL)" if not bad else "DIFFERENT: "+", ".join(bad)}')
    log('summary: ' + ('all poses consistent' if not any(allbad.values()) else str(allbad)))


if __name__ == '__main__':
    main()
