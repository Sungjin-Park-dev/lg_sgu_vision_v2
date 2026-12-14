#!/usr/bin/env python3
"""Data for the step-by-step 3D / 2D explainer page (12/10): CAD faces, footprints, wrist-point space, C-space sheets,
the C-space pulled back onto the CAD chart, and the GTSP nodes with robot poses.

DISPLAY ONLY. The dense grid on the unrolled CAD chart (3 mm) is for drawing: the method itself only uses the row
centre lines (F intervals from plan_B.json, exact pieces in eq_extract_v3.py). Collision on the grid uses the model F
used (cuRobo yml spheres, object 3 mm voxel field, scene boxes, floor, self pairs; margin 5 mm), with the cause kept.

Outputs (out dir/data): scene.json (CAD mesh with face ids, edges, boxes, views, footprints, rows, F, w(s)),
grid.json (grid points, triangles, per-branch q at roll 0, status per branch), nodes.json (1600 nodes, link poses).
"""
import os, sys, math, time, json, base64, argparse
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
import shapely
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import eq_extract as V1                                # noqa: E402
import eq_extract_v2 as V2                             # noqa: E402
BM, RB = V1.BM, V1.RB
ROOT = V1.ROOT
TWO_PI = 2*math.pi
STEP = 0.003                                           # display grid step on the chart (m)
BIT = dict(object=1, table=2, support=4, other_box=8, floor=16, self=32)


def b64(a, dt):
    a = np.ascontiguousarray(np.asarray(a).astype(dt))
    return dict(dtype=np.dtype(dt).name, shape=list(a.shape), b64=base64.b64encode(a.tobytes()).decode())


def r4(x):
    return np.round(np.asarray(x, float), 5).tolist()


def causes(Q, W, chunk=1500):
    """collision cause bits of BM.collision_free (same model, same margin): 0 = collision free."""
    Q = np.atleast_2d(Q)
    out = np.zeros(len(Q), np.uint8)
    floor = -float(BM.config.MOUNT_HEIGHT)
    obj = W.obj
    for a in range(0, len(Q), chunk):
        S = RB.sphere_world(Q[a:a+chunk])
        bits = np.zeros(len(Q[a:a+chunk]), np.uint8)
        for k, s in S.items():
            c, r = s[..., :3], s[..., 3]
            for ctr, Rb, half, ex, name in W.boxes:
                if k in ex:
                    continue
                loc = np.einsum('nsi,ij->nsj', c-ctr, Rb)
                d = np.linalg.norm(np.maximum(np.abs(loc)-half, 0), axis=-1)
                hit = (d < r+BM.MARGIN).any(1)
                bits |= np.where(hit, BIT['table'] if name == 'table' else BIT['support'] if name == 'support'
                                 else BIT['other_box'], 0).astype(np.uint8)
            if k not in BM.MOUNT_EXEMPT:
                bits |= np.where((c[..., 2]-r < floor).any(1), BIT['floor'], 0).astype(np.uint8)
            if obj.dist is not None:
                loc = np.einsum('nsi,ij->nsj', c-W.p0, W.R0)
                ix = np.rint((loc-obj.vox_origin)/BM.VOX).astype(int)
                shp = np.array(obj.dist.shape)
                inb = np.all((ix >= 0) & (ix < shp), -1)
                d = np.full(r.shape, np.inf)
                d[inb] = obj.dist[ix[inb][:, 0], ix[inb][:, 1], ix[inb][:, 2]]
                bits |= np.where((d < r+BM.MARGIN).any(1), BIT['object'], 0).astype(np.uint8)
        for A, B in RB.self_pairs:
            sa, sb = S[A], S[B]
            d = np.linalg.norm(sa[:, :, None, :3]-sb[:, None, :, :3], axis=-1)
            bits |= np.where((d < sa[:, :, None, 3]+sb[:, None, :, 3]).any((1, 2)), BIT['self'], 0).astype(np.uint8)
        out[a:a+chunk] = bits
    return out


def ik_all(S3, N3, T3, W, xsign):
    """roll-0 IK of every branch at normal views of points (S3, N3) with image x along xsign*T3.
    -> q (n, 8, 6) (nan = no IK), status (n, 8) cause bits AND over the 4 rolls (64 = every roll collides but not with
       the same thing, 128 = no IK), nroll (n, 8) collision-free rolls, occluded (n,) centre ray (kept apart)."""
    n = len(S3)
    cams = S3+V1.WD*N3
    z = -N3
    x = xsign*T3-(xsign*T3*z).sum(1, keepdims=True)*z; x /= np.linalg.norm(x, axis=1, keepdims=True)
    F = np.stack([x, np.cross(z, x), z], 2)
    rows, own, lab = RB.solve(cams, F, branches=True)
    q = np.full((n, 8, 6), np.nan); q[own, lab] = rows
    has = ~np.isnan(q[..., 0])
    allc = np.full((n, 8, 4), 255, np.uint8)
    Qr = rows.copy()
    for k in range(4):
        Qk = Qr.copy(); Qk[:, 5] = Qk[:, 5]+k*math.pi/2          # a roll of k*90 deg moves q6 only (checked)
        allc[own, lab, k] = causes(Qk, W)
    occ = W.obj._blocked(W.to_obj(cams), W.to_obj(S3))
    nroll = (allc == 0).sum(2)*has                                  # collision-free rolls (occlusion kept apart)
    st = np.bitwise_and.reduce(allc, axis=2)
    st = np.where(nroll > 0, 0, st)
    st = np.where((nroll == 0) & (st == 0) & has, 64, st)           # every roll collides, not with the same thing
    st = np.where(has, st, 128).astype(np.uint8)
    return q, st, nroll.astype(np.uint8), occ, F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v3', default=str(ROOT/'output/inspection_probe/eq_extract_v3_20261210'))
    ap.add_argument('--ik', default=str(ROOT/'output/inspection_probe/viewpoint_ik_20261210'))
    ap.add_argument('--out', default=str(ROOT/'output/inspection_probe/viz_20261210'))
    a = ap.parse_args()
    out = Path(a.out)/'data'; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *s: print(f'[{time.time()-t0:6.1f}s]', *s, flush=True)

    cad = json.load(open(Path(a.v3)/'cad_faces.json'))
    W = V1.World(cad)
    faces = []
    for rec in cad['faces']:
        f = V1.Face(rec, W)
        if f.type == 'plane':
            nz = f.world(np.array([[0, 0.]]))[1][0, 2]
            f.target = f.domain if -nz < V1.DOWN_COS else Polygon()
        else:
            f.target = f.domain
        f.area_target = f.area_of(f.target)
        faces.append(f)
    by = {f.id: f for f in faces}
    groups, g1e, _ = V2.groups_of(faces, cad['adjacency'], lambda *x: None)
    S = V2.Strip(groups[0], g1e, faces, W)
    sph = by[groups[1][0]]
    dom, polys = S.domain(by)
    plan = json.load(open(Path(a.v3)/'plan_B.json'))
    vik = json.load(open(Path(a.ik)/'viewpoints_ik_B.json'))
    nodes = np.load(Path(a.ik)/'nodes_B.npz')
    log(f'loaded: strip L {S.L*1000:.1f} mm, sphere face {sph.id}, {len(plan["views"])} views, {len(nodes["q"])} nodes')

    # ------------------------------------------------------------------ image x sign per group (match the plan frames)
    xs = {}
    for v in plan['views']:
        F0 = np.array(v['frame'])@BM.Rz(-90*v['roll_k'])
        if v['group'] == 'strip':
            _, _, T3, _ = S.world_row(np.array([v['s']]), v['z'])
        else:
            _, _, T3, _ = sph.world(np.array([[v['t'], v['yc']]]))
        d = float(F0[:, 0]@(T3[0]/np.linalg.norm(T3[0])))
        xs.setdefault(v['group'], set()).add(int(np.sign(d)) if abs(abs(d)-1) < 1e-6 else 0)
    assert all(len(s) == 1 and 0 not in s for s in xs.values()), xs
    xs = {g: s.pop() for g, s in xs.items()}
    log(f'image x = {xs} * row tangent (checked on every view)')

    # ------------------------------------------------------------------ CAD mesh in world with face ids
    V = W.pt(np.array(cad['mesh_vertices']))
    Tm = np.array(cad['mesh_triangles'])
    C = V[Tm].mean(1)
    nt = np.cross(V[Tm[:, 1]]-V[Tm[:, 0]], V[Tm[:, 2]]-V[Tm[:, 0]]); nt /= np.linalg.norm(nt, axis=1, keepdims=True)
    Cc = (C-W.p0)@W.R0
    Cc = ((Cc-W.t_co)@V1.R_CO)*1000.                               # back to CAD mm
    fid = np.full(len(Tm), -1)
    best = np.full(len(Tm), np.inf)
    for f in faces:
        rel = Cc-f.O
        if f.type == 'plane':
            n = np.cross(f.X, f.Y); n /= np.linalg.norm(n); d = np.abs(rel@n)
        elif f.type == 'cylinder':
            ax = rel@f.Z; d = np.abs(np.linalg.norm(rel-ax[:, None]*f.Z, axis=1)-f.r)
        else:
            d = np.abs(np.linalg.norm(rel, axis=1)-f.r)
        # inside the face's own domain (unrolled), else not this face
        if f.type == 'plane':
            q = np.c_[rel@f.X, rel@f.Y]/1000.
        elif f.type == 'cylinder':
            q = np.c_[f.r*np.arctan2(rel@f.Y, rel@f.X), rel@f.Z]/1000.
            u0, u1 = f.rec['uv_bounds'][:2]
            q[:, 0] = np.where(q[:, 0] < u0*f.r/1000.-1e-6, q[:, 0]+TWO_PI*f.r/1000., q[:, 0])
        else:
            q = f.chart_of(Cc)
        inside = shapely.contains_xy(f.domain.buffer(2e-3 if f.type != 'sphere' else 5e-3), q[:, 0], q[:, 1])
        ok = (d < 0.5) & inside & (d < best)
        fid[ok] = f.id; best[ok] = d[ok]
    # orient every triangle outward (the tessellation of reversed faces comes in either winding)
    flip = np.zeros(len(Tm), bool)
    for f in faces:
        m = fid == f.id
        if not m.any():
            continue
        rel = Cc[m]-f.O
        if f.type == 'plane':
            n = f.sign*np.cross(f.X, f.Y); n = np.broadcast_to(n/np.linalg.norm(n), rel.shape)
        elif f.type == 'cylinder':
            r_ = rel-(rel@f.Z)[:, None]*f.Z; n = (1 if f.convex else -1)*r_/np.linalg.norm(r_, axis=1, keepdims=True)
        else:
            n = (1 if f.convex else -1)*rel/np.linalg.norm(rel, axis=1, keepdims=True)
        flip[np.flatnonzero(m)] = (nt[m]*W.vec(n)).sum(1) < 0
    Tm[flip] = Tm[flip][:, ::-1]
    log(f'CAD mesh: {len(V)} vertices, {len(Tm)} triangles, unassigned {int((fid < 0).sum())}, flipped {int(flip.sum())}')
    edges = []
    g1set = {tuple(sorted(e)) for e in g1e}
    for adj in cad['adjacency']:
        P = W.pt(np.array(adj['points']))
        edges.append(dict(faces=adj['faces'], g1=bool(tuple(sorted(adj['faces'])) in g1set), p=r4(P)))
    face_info = [dict(id=f.id, type=f.type, convex=bool(getattr(f, 'convex', True)), radius_mm=f.r,
                      target=bool(f.area_target > 1e-9), area_cm2=float(f.area_target*1e4),
                      group='strip' if f.id in S.order else 'sphere' if f.id == sph.id else 'none') for f in faces]

    # ------------------------------------------------------------------ chart outlines
    def poly_xy(g):
        geoms = g.geoms if hasattr(g, 'geoms') else [g]
        outl = []
        for p in geoms:
            if p.geom_type != 'Polygon':
                continue
            outl.append(r4(np.asarray(p.exterior.coords)))
            outl += [r4(np.asarray(h.coords)) for h in p.interiors]
        return outl
    strip_faces = [dict(id=g['face'], type=by[g['face']].type, s0=g['s0'], s1=g['s1'], poly=poly_xy(polys[g['face']]))
                   for g in S.segs]
    sph_poly = poly_xy(sph.target)

    # ------------------------------------------------------------------ display grid
    ns = int(round(S.L/STEP)); ds = S.L/ns
    x0, y0, x1, y1 = dom.bounds
    zs = np.arange(y0, y1+STEP*0.5, STEP); zs[-1] = min(zs[-1], y1)
    sv = np.arange(ns)*ds
    domb = dom.buffer(STEP*0.6)
    pts, idx = [], -np.ones((len(zs), ns), int)
    for j, z in enumerate(zs):
        inside = shapely.contains_xy(domb, sv, np.full(ns, z))
        for i in np.flatnonzero(inside):
            idx[j, i] = len(pts); pts.append((sv[i], z))
    Gs = np.array(pts)
    tri = []
    for j in range(len(zs)-1):
        for i in range(ns):
            i2 = (i+1) % ns
            a_, b_, c_, d_ = idx[j, i], idx[j, i2], idx[j+1, i], idx[j+1, i2]
            if min(a_, b_, c_, d_) >= 0:
                tri += [(a_, b_, d_), (a_, d_, c_)]
    S3s, N3s, T3s, Ks = [], [], [], []
    for z in np.unique(Gs[:, 1]):
        m = Gs[:, 1] == z
        s3, n3, t3, k = S.world_row(Gs[m, 0], z)
        S3s.append((np.flatnonzero(m), s3, n3, t3, k))
    n_s = len(Gs)
    S3 = np.zeros((n_s, 3)); N3 = np.zeros((n_s, 3)); T3 = np.zeros((n_s, 3)); Fd = np.zeros(n_s, int)
    for ii, s3, n3, t3, k in S3s:
        S3[ii], N3[ii], T3[ii] = s3, n3, t3; Fd[ii] = [S.segs[kk]['face'] for kk in k]
    # sphere chart grid (lam, phi), step STEP on the sphere
    R = sph.r/1000.
    lx0, ly0, lx1, ly1 = sph.target.bounds
    dphi = STEP/R
    phis = np.arange(ly0, ly1+dphi*0.5, dphi)
    lams = np.arange(lx0, lx1+dphi*0.5, dphi)
    spb = sph.target.buffer(dphi*0.6)
    idx2 = -np.ones((len(phis), len(lams)), int); pts2 = []
    for j, ph in enumerate(phis):
        inside = shapely.contains_xy(spb, lams, np.full(len(lams), ph))
        for i in np.flatnonzero(inside):
            idx2[j, i] = n_s+len(pts2); pts2.append((lams[i], ph))
    for j in range(len(phis)-1):
        for i in range(len(lams)-1):
            a_, b_, c_, d_ = idx2[j, i], idx2[j, i+1], idx2[j+1, i], idx2[j+1, i+1]
            if min(a_, b_, c_, d_) >= 0:
                tri += [(a_, b_, d_), (a_, d_, c_)]
    Gp = np.array(pts2)
    s3, n3, t3, _ = sph.world(Gp)
    G = np.r_[Gs, Gp]; S3 = np.r_[S3, s3]; N3 = np.r_[N3, n3]; T3 = np.r_[T3, t3]
    grp = np.r_[np.zeros(n_s, int), np.ones(len(Gp), int)]; Fd = np.r_[Fd, np.full(len(Gp), sph.id)]
    tri = np.array(tri)
    log(f'display grid: strip {n_s} + sphere {len(Gp)} points, {len(tri)} triangles')

    xsign = np.where(grp == 0, xs['strip'], xs['sphere'])[:, None]
    q, st, nroll, occ, _ = ik_all(S3, N3, T3*xsign, W, 1)
    log(f'grid IK + collision causes: {int((~np.isnan(q[..., 0])).sum())} solutions x 4 rolls')

    # wrist point conditions (front branch, closed form): inner cylinder, arm-length shell
    p5 = S3+V1.OFF5*N3
    cyl_ok = np.hypot(p5[:, 0], p5[:, 1]) >= abs(RB.d4)
    fik = V2.fik_general(p5, -N3)
    front_any = (st[:, :4] != 128).any(1)
    log(f'wrist-point conditions: cylinder fails {int((~cyl_ok).sum())}, closed form F_IK vs solver (front any) '
        f'mismatch {int((fik != front_any).sum())}')

    # joint windows per branch (circular mean over the grid solutions), applied to grid, rows and nodes
    win = np.zeros((8, 6))
    for b in range(8):
        m = ~np.isnan(q[:, b, 0])
        for j in range(6):
            win[b, j] = math.atan2(np.sin(q[m, b, j]).mean(), np.cos(q[m, b, j]).mean()) if m.any() else 0.0

    def wrap(Q, b):
        return (Q-(win[b]-math.pi)) % TWO_PI+(win[b]-math.pi)
    qw = q.copy()
    for b in range(8):
        qw[:, b] = wrap(q[:, b], b)
    # triangles to drop per branch: a vertex without IK, or a joint jump (a window seam) inside the triangle
    drop = np.zeros((8, len(tri)), bool)
    for b in range(8):
        qt = qw[tri, b]                                   # (T, 3, 6)
        span = np.nanmax(qt, 1)-np.nanmin(qt, 1)
        drop[b] = np.isnan(qt[..., 0]).any(1) | (np.nan_to_num(span, nan=9).max(1) > 0.6)
    log(f'sheet triangles kept per branch: {[int((~drop[b]).sum()) for b in range(8)]}')

    # ------------------------------------------------------------------ row centre lines (what the method uses)
    rows = []
    for i, r in enumerate(plan['strip']['rows']):
        s_ = np.arange(0, S.L, 0.001)
        s3, n3, t3, _ = S.world_row(s_, r['z'])
        qq, ss, nr, oc, _ = ik_all(s3, n3, t3*xs['strip'], W, 1)
        rows.append(dict(group='strip', i=i, z=r['z'], band=r['y'], u=r4(s_), S=r4(s3), N=r4(n3), st=ss.tolist(),
                         q=[[np.round(wrap(qq[:, b], b)[k], 4).tolist() if not np.isnan(qq[k, b, 0]) else None for k in range(len(s_))]
                            for b in range(8)],
                         allowed=r['allowed'], F_IK=r['F_IK'], occluded=r['occluded'], targets=r['targets']))
    for i, r in enumerate(plan['sphere']['rows']):
        lo = r['targets'][0][0]-r['a']; hi = r['targets'][-1][1]+r['a']
        l_ = np.arange(lo, hi, 0.0025)
        Q = np.c_[l_, np.full(len(l_), r['z'])]
        s3, n3, t3, _ = sph.world(Q)
        qq, ss, nr, oc, _ = ik_all(s3, n3, t3*xs['sphere'], W, 1)
        rows.append(dict(group='sphere', i=i, z=r['z'], band=r['y'], u=r4(l_), S=r4(s3), N=r4(n3), st=ss.tolist(),
                         q=[[np.round(wrap(qq[:, b], b)[k], 4).tolist() if not np.isnan(qq[k, b, 0]) else None for k in range(len(l_))]
                            for b in range(8)],
                         allowed=r['allowed'], F_IK=r['F_IK'], occluded=r['occluded'], targets=r['targets']))
    log(f'row centre lines: {len(rows)}')

    # footprint width w(c) along the strip (StripFoot, closed form; the method uses the exact pieces of v3)
    foot = V2.StripFoot(S, plan['strip']['b'], 45.0, 0.005)
    cw = np.arange(0, S.L, 0.001)
    wl = np.array([foot.l(c)[0]-c for c in cw]); wr_ = np.array([foot.r(c)[0]-c for c in cw])
    log('w(s) done')

    # ------------------------------------------------------------------ views and footprint outlines
    views = []
    for v, vi in zip(plan['views'], vik['views']):
        e0, e1 = v['ext']; b = v['b']
        if v['group'] == 'strip':
            c, z = v['s'], v['z']
            su = np.linspace(c+e0, c+e1, 24); zu = np.linspace(z-b, z+b, 10)
            ring = [(s_, z-b) for s_ in su]+[(c+e1, z_) for z_ in zu]+[(s_, z+b) for s_ in su[::-1]]+[(c+e0, z_) for z_ in zu[::-1]]
            P3 = np.array([S.world_row(np.array([p[0]]), p[1])[0][0] for p in ring])
            rect = [c+e0, c+e1, z-b, z+b]; u0 = [c, z]
        else:
            c, z = v['t'], v['yc']
            su = np.linspace(c+e0, c+e1, 24); zu = np.linspace(z-b, z+b, 10)
            ring = [(s_, z-b) for s_ in su]+[(c+e1, z_) for z_ in zu]+[(s_, z+b) for s_ in su[::-1]]+[(c+e0, z_) for z_ in zu[::-1]]
            P3 = sph.world(np.array(ring))[0]
            rect = [c+e0, c+e1, z-b, z+b]; u0 = [c, z]
        F0 = np.array(v['frame'])@BM.Rz(-90*v['roll_k'])
        views.append(dict(id=vi['id'], group=v['group'], row=vi['row'], face=v['face'], u=u0, rect=rect, aim=r4(v['aim']),
                          normal=r4(v['normal']), camera=r4(vi['camera']), F0=r4(F0), outline=r4(P3)))

    # ------------------------------------------------------------------ scene boxes, robot constants
    boxes = []
    for ctr, Rb, half, ex, name in W.boxes:
        cs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])*half
        boxes.append(dict(name=name, corners=r4(ctr+cs@Rb.T)))
    robot = dict(d1=RB.d1, a2=RB.a2, a3=RB.a3, d4=RB.d4, d5=RB.d5, d6=RB.d6, off5=V1.OFF5, wd=V1.WD,
                 fov=[BM.FW, BM.FH], sh_lo=float(math.sqrt(V2.SH_LO)), sh_hi=float(math.sqrt(V2.SH_HI)),
                 floor=-float(BM.config.MOUNT_HEIGHT), q_windows_deg=np.degrees(win).round(3).tolist())
    scene = dict(meta=dict(note='display data; grid is for drawing only', step_m=STEP, xsign=xs, sphere_R=R,
                           strip_L=S.L, strip_b=plan['strip']['b'], sphere_b=plan['sphere']['dphi'],
                           cause_bits=BIT),
                 cad=dict(V=r4(V), T=Tm.tolist(), fid=fid.tolist(), faces=face_info, edges=edges),
                 strip=dict(faces=strip_faces, L=S.L, zr=[y0, y1]), sphere=dict(poly=sph_poly, R=R),
                 views=views, rows=rows, w=dict(c=r4(cw), l=r4(wl), r=r4(wr_)), boxes=boxes, robot=robot,
                 base=r4(np.zeros(3)))
    json.dump(scene, open(out/'scene.json', 'w'), separators=(',', ':'))
    grid = dict(n=len(G), group=b64(grp, 'uint8'), face=b64(Fd, 'uint8'), uv=b64(G, 'float32'), S=b64(S3, 'float32'),
                N=b64(N3, 'float32'), tri=b64(tri, 'int32'), drop=b64(np.packbits(drop, axis=1), 'uint8'),
                q=b64(np.nan_to_num(qw*5000, nan=-32768).round(), 'int16'), q_scale=5000, status=b64(st, 'uint8'),
                nroll=b64(nroll, 'uint8'), occ=b64(occ, 'uint8'), cyl_ok=b64(cyl_ok, 'uint8'), fik=b64(fik, 'uint8'))
    json.dump(grid, open(out/'grid.json', 'w'), separators=(',', ':'))

    # ------------------------------------------------------------------ nodes and link poses
    Qn = nodes['q'].copy()
    for b in range(8):
        m = nodes['branch'] == b
        Qn[m] = wrap(Qn[m], b)
    links = RB.collision_links
    L = RB.link_poses(nodes['q'], links+[RB.tool_frame])
    Lp = np.stack([L[k][:, :3, :4] for k in links], 1)             # (n, 8, 3, 4)
    cam = L[RB.tool_frame][:, :3, 3]
    nst = causes(nodes['q'], W)
    nd = dict(n=len(Qn), view=b64(nodes['view'], 'uint8'), roll=b64(nodes['roll'], 'uint8'),
              branch=b64(nodes['branch'], 'uint8'), elbow_up=b64(nodes['elbow_up'], 'uint8'),
              feasible=b64(nodes['feasible'], 'uint8'), cause=b64(nst, 'uint8'), q=b64(Qn, 'float32'),
              clear=b64(np.c_[nodes['clear_obj'], nodes['clear_box'], nodes['clear_self']]*1000, 'float32'),
              links=links, link_pose=b64(Lp, 'float32'), cam=b64(cam, 'float32'),
              spheres={k: r4(RB.spheres[k]) for k in links})
    json.dump(nd, open(out/'nodes.json', 'w'), separators=(',', ':'))
    chk = int(((nst == 0) != nodes['collision_free_model']).sum())
    log(f'nodes: cause bits vs collision_free_model mismatch {chk}')
    for p in ('scene.json', 'grid.json', 'nodes.json'):
        log(f'{p}: {(out/p).stat().st_size/1e6:.2f} MB')


if __name__ == '__main__':
    main()
