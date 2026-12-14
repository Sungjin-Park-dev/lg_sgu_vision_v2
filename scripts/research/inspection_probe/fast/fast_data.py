"""Pose-independent precompute for fast_core.run_pose (eq_extract v3 production path, setting B).

Everything that does not change when the object moves on the table (yaw + translation; the strip axis stays world z)
is computed once per object + setting with the reference (numpy) code and stored as flat arrays:
  strip   : profile segments (reference placement), footprint constants, exact reach pieces Rp / Lp (polynomial inverse
            data, crits, end values), bands of the 3 offsets with their targets, centre-ray occlusion per row height,
            domain rings (uncovered area)
  sphere  : chart frame in the reference world, rows of the 3 offsets (targets, footprint half width, occlusion),
            target rings
  robot   : chain base_link -> tool0 (no camera model: collision links without camera_link, IK target = tool0 at
            STANDOFF from the surface along the normal), collision spheres, link bounding spheres, self pairs
  scene   : static boxes, support dimensions, object voxel distance field (object frame)
A pose is (dyaw, dp) relative to the reference placement (BM.Obj.world convention): every world quantity of the
reference placement maps by x -> Rz(dyaw) x + td, td = p0 + dp - Rz(dyaw) p0.
"""
import os, sys, math, json, time, hashlib
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
ROOT = _setup.ROOT
CAD = _setup.DATA/'cad_faces.json'
CACHE = ROOT/'output/inspection_probe/fast_20261211'
ROBOT_YML = ROOT/'workcell'/'robot'/'ur20_with_camera.yml'
CAM_OFFSET = 0.21877            # reference camera: tool0 -> optical centre; default STANDOFF = WD + CAM_OFFSET (None)
V1 = V2 = V3 = BM = RB = SETTINGS = JOINTS = None


def _ref():
    """the numpy reference modules (heavy: trimesh, shapely) - only for build() and the checks."""
    global V1, V2, V3, BM, RB, SETTINGS, JOINTS
    if V3 is None:
        import eq_extract_v3 as _V3
        import ur_model
        V3 = _V3; V1, V2, BM, SETTINGS = _V3.V1, _V3.V2, _V3.BM, _V3.SETTINGS
        RB = V1.RB; JOINTS = ur_model.JOINTS
        assert Path(ur_model.ROBOT_YML) == ROBOT_YML
COND = {'depth': 0, 'fov+': 1, 'fov-': 2, 'facing': 3, 'inc': 4, 'dof+': 5, 'dof-': 6}
EXCLUDE_LINKS = ('camera_link',)


# ------------------------------------------------------------------------------------------------ reference setup
def reference_world(cad, dp=(0., 0., 0.), dyaw=0.0):
    """reference World at the placement BM.Obj.world(dp, dyaw) (dyaw in degrees)."""
    _ref()
    W = V1.World(cad)
    if dyaw != 0.0 or any(x != 0.0 for x in dp):
        W.R0, W.p0 = W.obj.world(dp, dyaw)
        W.boxes = BM.scene_boxes(W.obj, W.R0, W.p0)
        W.Rw = W.R0@V1.R_CO
    return W


def reference_setup(cad, W, log=lambda *a: None):
    _ref()
    from shapely.geometry import Polygon as _P
    faces = []
    for rec in cad['faces']:
        f = V1.Face(rec, W); f.foot = {}
        if f.type == 'plane':
            nz = f.world(np.array([[0, 0.]]))[1][0, 2]
            f.target = f.domain if -nz < V1.DOWN_COS else _P()
        else:
            f.target = f.domain
        f.area_target = f.area_of(f.target); faces.append(f)
    by = {f.id: f for f in faces}
    groups, g1e, table = V2.groups_of(faces, cad['adjacency'], log)
    S = V2.Strip(groups[0], g1e, faces, W); sph = by[groups[1][0]]
    mesh = V2.Mesh(W)
    SP = V3.StripPlannerX(S, by, W, mesh, log)
    return faces, by, S, sph, mesh, SP


def without_camera():
    """reference robot model without the camera collision spheres (in place; returns the removed data)."""
    _ref()
    saved = (list(RB.collision_links), dict(RB.spheres), list(RB.self_pairs))
    RB.collision_links = [k for k in RB.collision_links if k not in EXCLUDE_LINKS]
    RB.spheres = {k: v for k, v in RB.spheres.items() if k not in EXCLUDE_LINKS}
    RB.self_pairs = [(a, b) for a, b in RB.self_pairs if a not in EXCLUDE_LINKS and b not in EXCLUDE_LINKS]
    return saved


# ------------------------------------------------------------------------------------------------ helpers
def csr(lists, width):
    ptr = np.zeros(len(lists)+1, np.int64)
    for i, l in enumerate(lists):
        ptr[i+1] = ptr[i]+len(l)
    flat = np.zeros((int(ptr[-1]), width)) if width else np.zeros(int(ptr[-1]))
    for i, l in enumerate(lists):
        if len(l):
            flat[ptr[i]:ptr[i+1]] = np.asarray(l, float).reshape(len(l), -1) if width else np.asarray(l, float)
    return ptr, flat


def rings_of(g):
    """shapely (multi)polygon -> rings [(coords (n,2) closed, sign)]."""
    out = []
    geoms = g.geoms if hasattr(g, 'geoms') else [g]
    for p in geoms:
        if p.geom_type != 'Polygon' or p.is_empty:
            continue
        out.append((np.asarray(p.exterior.coords, float), 1.0))
        for h in p.interiors:
            out.append((np.asarray(h.coords, float), -1.0))
    return out


def pack_rings(rings):
    ptr = np.zeros(len(rings)+1, np.int64)
    for i, (c, s) in enumerate(rings):
        ptr[i+1] = ptr[i]+len(c)
    xy = np.concatenate([c for c, s in rings]) if rings else np.zeros((0, 2))
    return ptr, xy, np.array([s for c, s in rings], float)


def pack_pieces(P, R):
    """XP pieces -> flat arrays (CoverX / XP.inv data)."""
    n = len(P)
    f = np.zeros((n, 16))           # a b ca cb va vb vmin vmax off const A0 dirn k j nr nc
    kind = np.zeros(n, np.int64)    # 0 const, 1 lin, 2 root
    nptr = np.zeros(n+1, np.int64); crit_ptr = np.zeros(n+1, np.int64)
    Ns, crits = [], []
    for i, q in enumerate(P):
        kind[i] = {'const': 0, 'lin': 1, 'root': 2}[q.kind]
        N = q.N if q.kind == 'root' else np.zeros((0, 0))
        f[i] = [q.a, q.b, q.ca, q.cb, q.va, q.vb, q.vmin, q.vmax, getattr(q, 'off', 0.0) if q.kind == 'lin' else 0.0,
                q.const if q.kind == 'const' else 0.0, q.A0, q.dirn, q.k, q.j, N.shape[0], N.shape[1]]
        Ns.append(N.ravel()); nptr[i+1] = nptr[i]+N.size
        crits.append(q.crits); crit_ptr[i+1] = crit_ptr[i]+len(q.crits)
    Nflat = np.concatenate(Ns) if Ns else np.zeros(0)
    cr = np.array([c for cl in crits for c in cl], float).reshape(-1, 2)
    return dict(f=f, kind=kind, nptr=nptr, N=Nflat, crit_ptr=crit_ptr, crit=cr)


# ------------------------------------------------------------------------------------------------ build
def build(st='B', standoff=None, log=print):
    _ref()
    from shapely.geometry import box
    if standoff is None:
        standoff = V1.WD+CAM_OFFSET                          # same float as the v1 OFF5 term
    t0 = time.perf_counter()
    cad = json.load(open(CAD))
    Sx = SETTINGS[st]
    W = reference_world(cad)
    faces, by, S, sph, mesh, SP = reference_setup(cad, W)
    D = {}
    # ---------------- strip profile
    n = len(S.segs)
    seg_type = np.array([0 if g['type'] == 'line' else 1 for g in S.segs], np.int64)
    seg_f = np.zeros((n, 12)); par = np.zeros((n, 4))
    for k, g in enumerate(S.segs):
        if g['type'] == 'line':
            seg_f[k, 0:2] = g['P']; seg_f[k, 2:4] = g['t']; seg_f[k, 4:6] = g['n']
        else:
            seg_f[k, 6:8] = g['C']; seg_f[k, 8] = g['R']; seg_f[k, 9] = g['phi0']; seg_f[k, 10] = g['sense']
            seg_f[k, 11] = g['nu']
        p = V3.SegPar(g)
        par[k] = [p.h, p.lo, p.hi, 0.0] if p.line else [p.R, p.sg, p.lo, p.hi]
    D.update(seg_type=seg_type, seg_f=seg_f, seg_par=par, seg_len=np.array([g['len'] for g in S.segs]),
             seg_s0=np.array([g['s0'] for g in S.segs]), seg_s1=np.array([g['s1'] for g in S.segs]),
             seg_face=np.array([g['face'] for g in S.segs], np.int64), strip_L=S.L, strip_closed=bool(S.closed))
    # ---------------- footprint + exact pieces
    mb = {i: V3.member_b_exact(by[i], st) for i in S.order}
    b = min(v[0] for v in mb.values())
    foot = V2.StripFoot(S, b, Sx['inc'], Sx['dof'])
    R = V3.ExactReach(S, foot)
    Rp = R.all_pieces(+1); Lp = R.all_pieces(-1)
    hmax = max([abs(q.vmax-q.a) for q in Lp+Rp]+[abs(q.vmin-q.b) for q in Lp+Rp])+1e-3
    D.update(foot=np.array([foot.B, foot.c2 if foot.c2 is not None else np.nan,
                            foot.dof if foot.dof is not None else np.nan, b]), hmax=hmax)
    for nm, P in (('rp', Rp), ('lp', Lp)):
        for k_, v in pack_pieces(P, R).items():
            D[f'{nm}_{k_}'] = v
    # ---------------- strip bands (3 offsets), targets, occlusion per row height
    x0, y0, x1, y1 = SP.dom.bounds
    H = 2*b
    n_min = max(1, math.ceil((y1-y0)/H-1e-9)); slack = n_min*H-(y1-y0)
    offs = sorted(set(round(o, 9) for o in (0.0, slack/2, slack)))
    rows, Ts, zkeys = [], [], {}
    for oi, off in enumerate(offs):
        start = y0-off
        for i in range(n_min):
            ya, yb = start+i*H, start+(i+1)*H
            piece = SP.dom.intersection(box(-1, ya, S.L+1, yb))
            T = V1.projections(piece)
            if not T:
                continue
            z = (ya+yb)/2
            key = round(z, 12)
            if key not in zkeys:
                zkeys[key] = (len(zkeys), z)
            rows.append([oi, ya, yb, z, zkeys[key][0]]); Ts.append(T)
    zu = sorted(zkeys.values())
    occ = [V2.strip_occ(S, mesh, z) for _, z in zu]
    D['st_offs'] = np.array(offs)
    D['st_rows'] = np.array(rows, float).reshape(-1, 5)
    D['st_T_ptr'], D['st_T'] = csr(Ts, 2)
    D['st_zu'] = np.array([z for _, z in zu])
    D['st_occ_ptr'], D['st_occ'] = csr(occ, 2)
    D['st_ring_ptr'], D['st_ring_xy'], D['st_ring_sg'] = pack_rings(rings_of(SP.dom))
    # ---------------- sphere rows (plan_sphere_x, pose-independent part)
    Rs = sph.r/1000.
    dom = sph.target
    sx0, sy0, sx1, sy1 = dom.bounds
    phi0 = max(abs(sy0), abs(sy1))
    dphi_raw, dlam0, finfo0 = V3.sph_foot_exact(Rs, Sx['inc'], Sx['dof'], phi0)
    bb = dphi_raw-V1.MARGIN_POS/Rs
    Hs = 2*bb
    n_min = max(1, math.ceil((sy1-sy0)/Hs-1e-9)); slack = n_min*Hs-(sy1-sy0)
    soffs = sorted(set(round(o, 9) for o in (0.0, slack/2, slack)))
    srows, sTs, keys = [], [], {}
    for oi, off in enumerate(soffs):
        start = sy0-off
        for i in range(n_min):
            ya, yb = start+i*Hs, start+(i+1)*Hs
            piece = dom.intersection(box(sx0-1, ya, sx1+1, yb))
            T = V1.projections(piece)
            if not T:
                continue
            yc = (ya+yb)/2
            lo_ = V3.sph_dlam_max(Rs, dphi_raw, yc, Sx['inc'], Sx['dof'], 1.5)
            lo_ = 1e-7 if lo_ is None or lo_ < 1e-7 else lo_
            cmin = min(math.cos(yc-dphi_raw), math.cos(yc+dphi_raw))
            a = lo_-V1.MARGIN_POS/(Rs*cmin)
            tl, th = T[0][0]-a, T[-1][1]+a
            key = (round(yc, 12), round(tl, 12), round(th, 12))
            if key not in keys:
                keys[key] = (len(keys), yc, tl, th)
            srows.append([oi, ya, yb, yc, keys[key][0], a, lo_]); sTs.append(T)
    ku = sorted(keys.values())
    socc = [V2.sphere_occ(sph, mesh, yc, tl, th) for _, yc, tl, th in ku]
    Ow, _, sgn, _ = V2.sphere_row_geom(sph, 0.0)
    D.update(sp_geom=np.r_[Ow, W.vec(sph.Xc), W.vec(sph.Yc), W.vec(sph.Zc), Rs, sgn], sp_face=sph.id,
             sp_offs=np.array(soffs), sp_rows=np.array(srows, float).reshape(-1, 7),
             sp_keys=np.array([[yc, tl, th] for _, yc, tl, th in ku]).reshape(-1, 3),
             sp_foot=np.array([dlam0*Rs-V1.MARGIN_POS, dphi_raw*Rs-V1.MARGIN_POS, dphi_raw, dlam0, phi0]),
             sp_bounds=np.array([sx0, sy0, sx1, sy1]))
    D['sp_T_ptr'], D['sp_T'] = csr(sTs, 2)
    D['sp_occ_ptr'], D['sp_occ'] = csr(socc, 2)
    D['sp_ring_ptr'], D['sp_ring_xy'], D['sp_ring_sg'] = pack_rings(rings_of(dom))
    # ---------------- robot (base_link -> tool0, no camera)
    chain = RB._chain(RB.base_link, 'tool0')
    links = [k for k in RB.collision_links if k not in EXCLUDE_LINKS]
    frames = [RB.base_link]+[RB._joints[j]['child'] for j in chain]
    for k in links:
        assert k in frames, k
    nf = len(frames)
    parent = np.zeros(nf, np.int64); origin = np.zeros((nf, 4, 4)); origin[0] = np.eye(4)
    jidx = np.full(nf, -1, np.int64); axis = np.zeros((nf, 3))
    for f_, j in enumerate(chain, 1):
        J = RB._joints[j]
        parent[f_] = frames.index(J['parent']); origin[f_] = J['origin']
        if J['type'] in ('revolute', 'continuous'):
            jidx[f_] = JOINTS.index(j)
            axis[f_] = J['axis']
    link_f = np.array([frames.index(k) for k in links], np.int64)
    sph_l = [RB.spheres[k] for k in links]
    sptr = np.zeros(len(links)+1, np.int64)
    for i, s in enumerate(sph_l):
        sptr[i+1] = sptr[i]+len(s)
    sph_all = np.concatenate(sph_l)
    bcen = np.zeros((len(links), 3)); brad = np.zeros(len(links))
    for i, s in enumerate(sph_l):
        c = (s[:, :3].min(0)+s[:, :3].max(0))/2
        bcen[i] = c; brad[i] = float((np.linalg.norm(s[:, :3]-c, axis=1)+s[:, 3]).max())
    pairs = np.array([(links.index(a), links.index(b_)) for a, b_ in RB.self_pairs
                      if a in links and b_ in links], np.int64).reshape(-1, 2)
    floor_chk = np.array([k not in BM.MOUNT_EXEMPT for k in links])
    # DH: T_urdf(base -> tool0) = B @ T_dh(q) @ C0
    Q = np.random.default_rng(0).uniform(-np.pi, np.pi, (16, 6))
    Tu = RB.link_poses(Q, ['tool0'])['tool0']
    C0 = np.linalg.inv(RB.dh_fk(Q))@np.linalg.inv(RB.B)@Tu
    assert np.abs(C0-C0[0]).max() < 1e-9
    D.update(dh=np.array([RB.d1, RB.a2, RB.a3, RB.d4, RB.d5, RB.d6]), Binv=RB.B_inv, C0inv=np.linalg.inv(C0[0]),
             lower=RB.lower, upper=RB.upper, parent=parent, origin=origin, jidx=jidx, axis=axis,
             tool_f=frames.index('tool0'), link_f=link_f, sph=sph_all, sptr=sptr, floor_chk=floor_chk, bcen=bcen,
             brad=brad, pairs=pairs, links=np.array(links), frames=np.array(frames))
    # ---------------- scene
    stat = [bx for bx in W.boxes if bx[4] not in ('support', 'object_box')]
    sup = next(o for o in BM.config.OBSTACLES if o['name'] == 'support')
    D.update(box_c=np.array([bx[0] for bx in stat]), box_R=np.array([bx[1] for bx in stat]),
             box_h=np.array([bx[2] for bx in stat]),
             box_ex=np.array([[k in bx[3] for k in links] for bx in stat]),
             sup=np.array([sup['dimensions'][0]/2., sup['dimensions'][1]/2., BM.TABLE_TOP]),
             obj_box=np.r_[W.obj.box_local[0], W.obj.box_local[1]] if W.obj.shape == 'box' else np.zeros(0),
             dist=W.obj.dist if W.obj.dist is not None else np.zeros((0, 0, 0)),
             vox_o=W.obj.vox_origin if W.obj.dist is not None else np.zeros(3), vox=BM.VOX,
             margin=BM.MARGIN, floor=-float(BM.config.MOUNT_HEIGHT),
             R0=W.R0, p0=W.p0)
    # ---------------- constants
    SH_LO, SH_HI = V2.SH_LO, V2.SH_HI
    D.update(const=np.array([V1.WD, V1.TANU, V1.TANV, V1.MARGIN_POS, V1.SCAN, V1.BIS, V2.CAP, standoff,
                             standoff+RB.d6, RB.d1, RB.d4, RB.d5, SH_LO, SH_HI, V2.OCC_TOL]),
             RZ=np.array([BM.Rz(90*k) for k in range(4)]), setting=st)
    log(f'[fast_data] precompute {time.perf_counter()-t0:.2f} s: strip {n} segs, pieces r {len(Rp)} l {len(Lp)}, '
        f'rows {len(rows)} ({len(zu)} heights), sphere rows {len(srows)} ({len(ku)} keys), links {len(links)}, '
        f'spheres {len(sph_all)}, pairs {len(pairs)}')
    return D


def load(st='B', standoff=None, rebuild=False, log=print):
    """cached precompute (key: setting, standoff, source files' mtimes)."""
    srcs = [_setup.HERE/f for f in ('extract/eq_extract.py', 'extract/eq_extract_v2.py', 'extract/eq_extract_v3.py',
                                    'model/branch_map_probe.py', 'model/ur_model.py', 'fast/fast_data.py')]+[CAD, ROBOT_YML]
    h = hashlib.sha1(repr((st, standoff, [(str(p), p.stat().st_mtime_ns) for p in srcs])).encode()).hexdigest()[:12]
    path = CACHE/f'pre_{st}_{h}.npz'
    if path.exists() and not rebuild:
        z = np.load(path, allow_pickle=False)
        return {k: (z[k][()] if z[k].ndim == 0 else z[k]) for k in z.files}
    D = build(st, standoff, log)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in D.items()})
    return D


if __name__ == '__main__':
    D = load(rebuild='--rebuild' in sys.argv)
    for k, v in D.items():
        print(k, getattr(v, 'shape', v) if hasattr(v, 'shape') and v.ndim else v)
