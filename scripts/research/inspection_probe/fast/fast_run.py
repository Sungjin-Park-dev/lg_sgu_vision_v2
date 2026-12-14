"""Fast path up to the GTSP: viewpoints + IK nodes for an object pose. CPU: one numba call (fast_core.run_pose);
GPU (gpu=True): the same stages with the collision scans and nodes on the GPU (fast_gpu), same decisions.

    F = Fast()                       # loads the pose-independent precompute (fast_data, cached .npz)
    out = F.run(dyaw=0.0, dp=(0, 0, 0))   # object placement as BM.Obj.world(dp, dyaw), dyaw in degrees
    out = F.run(dyaw, dp, gpu=True)

out['views']: one dict per view (group, face, s/t, z/yc, aim, normal, tangent, ee (tool0 position), frame (tool0 at
the chosen roll), roll_k, feasible, q, ext, b); out['nodes']: q (m, 6), view, roll, label, free (collision free),
in_limits. No camera model: tool0 at STANDOFF from the surface along the normal, collision without camera_link.
"""
import os, sys, math, time
for _v, _n in (('OMP_NUM_THREADS', '2'), ('NUMBA_NUM_THREADS', '2'), ('OPENBLAS_NUM_THREADS', '1'),
               ('MKL_NUM_THREADS', '1'), ('NUMEXPR_NUM_THREADS', '1')):
    os.environ.setdefault(_v, _n)        # 2 numba threads; LAPACK (np.roots) runs inside them single-threaded
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import fast_data as FD                                       # noqa: E402
import fast_core as FC                                       # noqa: E402


# ---- float32 collision (fast_core.coll_check): tolerance and threshold tables
PER_LABEL_MAX = 12000   # raw_gpu: GPU scan with 4 threads per point up to this many points (measured)
TOL = 5e-5          # m: every distance threshold + TOL (float32 distances: TOL >= 4 x their float32 error bound)
# scene range the bounds are derived for (asserted at start-up and per pose)
LIM_BOX_C, LIM_BOX_H, LIM_POB = 5.0, 3.0, 3.0      # |box centre|, |box half diagonal|, |object position| (m)
D_REL = 1.5         # every distance threshold (r + margin + 2 TOL, sums of bound radii) is below this (m)
U32 = 2.0**-24      # float32 unit roundoff


def _gam(n):
    return n*U32/(1-n*U32)


def up32(x):
    """smallest float32 >= x (elementwise, x float64)."""
    x = np.asarray(x, float)
    y = x.astype(np.float32)
    return np.where(y.astype(float) < x, np.nextafter(y, np.float32(np.inf)), y).astype(np.float32)


def f32_bounds(sph, bcen, origin):
    """worst-case float32 error bounds (standard model |fl(a op b) - a op b| <= u |a op b|, no FMA, gamma_n = n u /
    (1 - n u); every bound adds 1e-12 m for float64 rounding of the frames themselves).
      E_c   sphere / bound centre: c_i = sum_k R_ik p_k + t_i from R, t, p rounded to float32: <= gamma_6 (sum_k
            |R_ik p_k|) + gamma_2 |t_i| <= gamma_7 (|p| + |t_i|) per coordinate, <= gamma_7 (sqrt3 P + Tr) as a
            vector (P: largest local offset, Tr: sum of the chain's origin offsets >= |t| of every frame).
      E_box box distance: d = c - bc (|bc| <= LIM_BOX_C), l_j = d . R_j (3 products, 2 sums), e_j = |l_j| - h_j,
            sqrt(sum max(e_j, 0)^2): |delta d| <= E_c + u |bc| + u |d|, |delta l_j| <= |delta d| (1 + 4u) +
            gamma_4 |d|, |delta e_j| <= (|delta l_j| + u h + u D) (1 + 2u), and the norm adds sqrt3 max |delta e_j|
            + gamma_3 D. Near a threshold D <= D_REL and |d| <= |h| + D_REL.
      E_flr floor: one centre coordinate, <= E_c.
      E_pr  pair distance: |delta (ci - cj)| <= 2 E_c + u D, norm + gamma_3 D."""
    u, g, sq3 = U32, _gam, math.sqrt(3.0)
    P = max(float(np.linalg.norm(sph[:, :3], axis=1).max()), float(np.linalg.norm(bcen, axis=1).max()))
    Tr = float(sum(np.linalg.norm(o[:3, 3]) for o in origin))
    Dm, H, BC = D_REL, LIM_BOX_H, LIM_BOX_C
    E_c = g(7)*(sq3*P+Tr)+1e-12
    dd = E_c*(1+u)+u*BC*(1+u)+u*(H+Dm)
    de = (dd*(1+4*u)+g(4)*(H+Dm)+u*H+u*Dm)*(1+2*u)
    E_box = sq3*de*(1+g(3))+g(3)*Dm
    E_pr = (2*E_c+u*Dm)*(1+u)*(1+g(3))+g(3)*Dm
    return dict(E_c=E_c, E_box=E_box, E_floor=E_c, E_pair=E_pr, P=P, Tr=Tr)


def collision_tables(M, vox, margin, floor, tol=TOL):
    """KS of fast_core.scene32 (threshold tables of the float32 collision test) and the error bounds. Every test is
    tol more conservative than the float64 rules. Thresholds, float32 rounded up: per sphere box r + margin + tol,
    floor floor + r + tol, pair half radius r + tol / 2; object (float64 field and lookup) r + margin + tol; per link
    box / floor prune brad + margin + 2 tol / floor + brad + 2 tol, object prune brad + margin + tol + sqrt3 vox
    (+ 1e-9); per pair brad_a + brad_b + 2 tol. The asserted inequalities make the float32 tests conservative (exact
    collision -> collides) and every prune exact for the test (pruned -> no member test would fire; object prune: the
    field is an EDT, 1-Lipschitz, and the nearest voxels of two points are at most their distance + sqrt3 vox apart)."""
    sph, bcen, brad, origin = M[11], M[14], M[15], M[6]
    E = f32_bounds(sph, bcen, origin)
    u = U32
    r = sph[:, 3]
    rmax = float(max(r.max(), brad.max()))
    assert 2*rmax+margin+2*tol < D_REL
    assert tol >= 4*max(E['E_box'], E['E_floor'], E['E_pair']), (tol, E)
    assert E['E_box']+1e-12 <= tol and E['E_floor'] <= tol                     # members: conservative
    assert E['E_pair']+u*(2*rmax+tol) <= tol
    assert 2*E['E_box']+1e-12+2*u*(rmax+margin+2*tol) <= tol                 # box prune
    assert 2*E['E_c']+2*u*(abs(floor)+rmax+2*tol) <= tol                     # floor prune
    assert 2*E['E_pair']+3*u*(2*rmax+2*tol) <= tol                           # pair prune
    pad = math.sqrt(3.0)*vox+1e-9
    sp = np.zeros((len(sph), 6), np.float32)
    sp[:, :3] = sph[:, :3]
    sp[:, 3] = up32(r+margin+tol)
    sp[:, 4] = up32(floor+r+tol)
    sp[:, 5] = up32(r+tol/2)
    lk = np.zeros((len(bcen), 5), np.float32)
    lk[:, :3] = bcen
    lk[:, 3] = up32(brad+margin+2*tol)
    lk[:, 4] = up32(floor+brad+2*tol)
    pairs = M[16]
    bpair = up32(brad[pairs[:, 0]]+brad[pairs[:, 1]]+2*tol)
    KS = (sp, r+margin+tol, lk, brad+margin+tol+pad, bpair)
    return KS, dict(E, tol=tol, pad=pad)


def check_scene_range(box_c, box_h, pob=None):
    """the scene must stay inside the range collision_tables derived its bounds for."""
    assert np.all(np.linalg.norm(box_c, axis=1) <= LIM_BOX_C), 'box centre outside the float32 bound range'
    assert np.all(np.linalg.norm(box_h, axis=1) <= LIM_BOX_H), 'box size outside the float32 bound range'
    if pob is not None:
        assert np.linalg.norm(pob) <= LIM_POB, 'object position outside the float32 bound range'


def Rz_deg(deg):
    """branch_map_probe.Rz (same floats)."""
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.]])


class Fast:
    def __init__(self, st='B', standoff=None, rebuild=False, log=print):
        D = FD.load(st, standoff, rebuild, log)
        self.D = D
        self.G = (D['seg_type'], D['seg_f'], D['seg_par'], D['seg_len'], D['seg_s0'], D['seg_face'],
                  float(D['strip_L']), bool(D['strip_closed']))
        self.FT = np.ascontiguousarray(D['foot'], float)
        self.PL = tuple(D[f'lp_{k}'] for k in ('f', 'kind', 'nptr', 'N', 'crit_ptr')) + (D['lp_crit'].reshape(-1, 2),)
        self.PR = tuple(D[f'rp_{k}'] for k in ('f', 'kind', 'nptr', 'N', 'crit_ptr')) + (D['rp_crit'].reshape(-1, 2),)
        self.hmax = float(D['hmax'])
        self.RS = (D['st_offs'], D['st_rows'], D['st_T_ptr'], D['st_T'].reshape(-1, 2), D['st_zu'], D['st_occ_ptr'],
                   D['st_occ'].reshape(-1, 2), D['st_ring_ptr'], D['st_ring_xy'], D['st_ring_sg'])
        self.SP = (D['sp_geom'], D['sp_offs'], D['sp_rows'], D['sp_T_ptr'], D['sp_T'].reshape(-1, 2), D['sp_keys'],
                   D['sp_occ_ptr'], D['sp_occ'].reshape(-1, 2), D['sp_ring_ptr'], D['sp_ring_xy'], D['sp_ring_sg'],
                   D['sp_bounds'])
        # serial chain with revolute joints about +z (fast_core.fk_range / fast_gpu.fk_range assume it)
        parent, jidx, axis, link_f = D['parent'], D['jidx'], D['axis'], D['link_f']
        nf = len(parent)
        assert all(parent[f] == f-1 for f in range(1, nf)), 'serial chain'
        assert all(np.array_equal(axis[f], [0., 0., 1.]) for f in range(nf) if jidx[f] >= 0), 'joints about +z'
        # roll split: frames from f6 (joint 6) on move with the roll; the links on them are the last ones
        f6 = int(np.flatnonzero(jidx == 5)[0])
        roll_link = np.asarray(link_f) >= f6
        assert np.all(np.diff(roll_link.astype(int)) >= 0), 'roll links last'
        nli = int((~roll_link).sum())
        pairs = D['pairs'].reshape(-1, 2)
        inv = (pairs < nli).all(1)
        pairs = np.ascontiguousarray(np.r_[pairs[inv], pairs[~inv]])        # roll-invariant pairs first
        self.roll_split = dict(f6=f6, nli=nli, npi=int(inv.sum()), n_sph_inv=int(D['sptr'][nli]),
                               n_sph=int(D['sptr'][-1]), n_pairs=len(pairs))
        # rolls as turns about the joint 6 axis, in the flange frame: RZF[k] = C0 Rz(90 k) C0inv snapped to exact 0 / +-1
        # (fast_core.target); the tool frame must be axis-aligned with the flange up to the URDF <-> DH residual
        C0inv = np.asarray(D['C0inv'], float); C0 = np.linalg.inv(C0inv)
        cs = [(1., 0.), (0., 1.), (-1., 0.), (0., -1.)]
        RZ = np.array([[[c, -s, 0.], [s, c, 0.], [0., 0., 1.]] for c, s in cs])+0.0
        RZF0 = np.array([C0[:3, :3]@R@C0inv[:3, :3] for R in RZ])
        RZF = np.round(RZF0)+0.0
        assert np.abs(RZF0-RZF).max() < 1e-6 and np.all(RZF[:, 2, :] == [0., 0., 1.]) and \
            np.all(RZF[:, :, 2] == [0., 0., 1.]), 'tool roll is not a turn about the joint 6 axis'
        self.c0_residual = float(np.abs(C0inv-np.eye(4)).max())
        self.M = (D['dh'], D['Binv'], D['C0inv'], D['lower'], D['upper'], parent, D['origin'], jidx, axis,
                  int(D['tool_f']), link_f, D['sph'], D['sptr'], D['floor_chk'], D['bcen'], D['brad'], pairs, nli,
                  int(inv.sum()), f6, RZF)
        self.KS, self.f32 = collision_tables(self.M, float(D['vox']), float(D['margin']), float(D['floor']))
        self.SCs = (D['box_c'], D['box_R'], D['box_h'], D['box_ex'], D['sup'], D['obj_box'], D['dist'], D['vox_o'],
                    float(D['vox']), float(D['margin']), float(D['floor']), self.KS)
        # boxes at any object position within LIM_POB: static ones, the support (centre (x, y, (sup_z + z) / 2), half
        # size (sup_x, sup_y, (z - sup_z) / 2)) and the object box
        sup, ob = np.asarray(D['sup'], float), np.asarray(D['obj_box'], float)
        check_scene_range(D['box_c'], D['box_h'])
        lim_c = [LIM_POB+abs(sup[2])]+([LIM_POB+float(np.linalg.norm(ob[:3]))] if len(ob) else [])
        lim_h = [float(np.hypot(sup[0], sup[1]))+(LIM_POB+abs(sup[2]))/2]+([float(np.linalg.norm(ob[3:6]))]
                                                                          if len(ob) else [])
        assert max(lim_c) <= LIM_BOX_C and max(lim_h) <= LIM_BOX_H, 'moving boxes outside the float32 bound range'
        self.CST = D['const']
        # exact rolls Rz(90 k) (entries 0, +-1; cos(pi/2) = 6e-17 would make the rolls slightly different rotations)
        cs = [(1., 0.), (0., 1.), (-1., 0.), (0., -1.)]
        self.RZ = np.array([[[c, -s, 0.], [s, c, 0.], [0., 0., 1.]] for c, s in cs])+0.0
        assert np.abs(self.RZ-D['RZ']).max() < 1e-15
        self.R0, self.p0 = D['R0'], D['p0']
        self.links = [str(x) for x in D['links']]
        # footprint-extent memo, one table per numba thread (pose independent: kept across poses)
        self.FM = FC.new_foot_memo(max(FC.numba.config.NUMBA_NUM_THREADS, 1))

    def pose_args(self, dyaw=0.0, dp=(0., 0., 0.)):
        Rz = Rz_deg(dyaw)
        Rob = Rz@self.R0
        pob = self.p0+np.asarray(dp, float)
        assert np.linalg.norm(pob) <= LIM_POB, 'object position outside the float32 bound range'
        td = pob-Rz@self.p0
        return float(Rz[0, 0]), float(Rz[1, 0]), np.ascontiguousarray(td), np.ascontiguousarray(Rob), pob

    def raw(self, dyaw=0.0, dp=(0., 0., 0.), roll0=0, nthreads=None):
        cz, sz, td, Rob, pob = self.pose_args(dyaw, dp)
        nt = FC.numba.get_num_threads() if nthreads is None else nthreads
        return FC.run_pose(self.G, self.FT, self.PL, self.PR, self.hmax, self.RS, self.SP, self.M, self.SCs, self.CST,
                           self.RZ, cz, sz, td, Rob, pob, roll0, nt, self.FM)

    def raw_gpu(self, dyaw=0.0, dp=(0., 0., 0.), roll0=0, nthreads=None, nodes='cpu', per_label=None):
        """same outputs as raw(), bit for bit (fast_gpu = fast_core op for op); the scan grids run on the GPU, strip
        and sphere rows apart so that each GPU scan overlaps CPU work:
          CPU strip F -> GPU strip scan | CPU sphere F -> GPU sphere scan | CPU strip bisection + covers + views
          [-> GPU strip-view nodes (own stream)] | CPU sphere bisection + greedy + views + nodes -> finish.
        nodes: 'cpu' every node on the CPU (default: fastest measured, median 3.3 ms per pose vs 'race' 3.5, 'gpu' 3.6
        - node IK is float64, slow on this GPU), 'gpu' strip-view nodes on the GPU, 'race' the CPU also computes them a
        few views at a time until the GPU has them.
        per_label: GPU scan thread = (front label, point) instead of point; None: up to PER_LABEL_MAX points (4 threads
        per point hide latency on small grids, one per point does less work on large ones; measured crossover ~12k
        points: 4080 1.8 vs 2.6 ms, 12240 2.65 vs 2.70, 16320 3.2 vs 2.8)."""
        if getattr(self, 'gpu', None) is None:
            import fast_gpu
            self.gpu = fast_gpu.GPU(self.M, self.SCs, self.CST, self.RZ)
        g = self.gpu
        cz, sz, td, Rob, pob = self.pose_args(dyaw, dp)
        nt = FC.numba.get_num_threads() if nthreads is None else nthreads
        nz = len(self.RS[4]); nr = nz+len(self.SP[5])
        Pr = FC.prep(self.G, self.RS, self.SP, self.SCs, self.CST, cz, sz, td, Rob, pob)
        g.set_scene(Pr[2])
        Rs = FC.rows_scan(Pr, self.RS, self.SP, self.CST, 0, nz, nt)
        Ps = FC.points_world(Rs[5], Rs[6], Rs[7], Pr[0], Pr[1], nt)
        pl = (len(Ps[0]) <= PER_LABEL_MAX) if per_label is None else per_label
        hs = g.launch('scan', *Ps, roll0, 0, int(pl))
        Rk = FC.rows_scan(Pr, self.RS, self.SP, self.CST, nz, nr, nt)
        Pk = FC.points_world(Rk[5], Rk[6], Rk[7], Pr[0], Pr[1], nt)
        ok_s = g.scan_result(hs)
        pl = (len(Pk[0]) <= PER_LABEL_MAX) if per_label is None else per_label
        hk = g.launch('scan', *Pk, roll0, 1, int(pl))
        als_ptr, als, ne_s, nr_s = FC.rows_allowed(Pr, Rs, self.M, self.CST, self.RZ, roll0, nt, ok_s, 0, nz)
        ST = FC.strip_plans(self.G, self.FT, self.PL, self.PR, self.hmax, self.RS, self.CST, Pr, als_ptr, als, nt,
                            self.FM)
        Vs = ST[0]
        if nodes != 'cpu':
            hn = g.launch('nodes', Vs[:, 13:16], Vs[:, 7:10], Vs[:, 10:13], roll0, 2)   # strip-view nodes, own stream
        ok_k = g.scan_result(hk)
        alk_ptr, alk, ne_k, nr_k = FC.rows_allowed(Pr, Rk, self.M, self.CST, self.RZ, roll0, nt, ok_k, nz, nr)
        SK = FC.sphere_plans(self.CST, self.SP, Pr, alk_ptr, alk)
        V = np.concatenate((Vs, SK[0]))
        nv, ns = len(V), len(Vs)
        NQ = np.empty((32*nv, 6)); NO = np.empty((32*nv, 3), np.int64); NF = np.empty(32*nv, np.bool_)
        ncnt = np.zeros(nv, np.int64)
        if nodes == 'cpu':
            FC.nodes_par(V, self.M, Pr[2], self.RZ, roll0, NQ, NO, NF, ncnt, nt)
        else:
            FC.nodes_par(SK[0], self.M, Pr[2], self.RZ, roll0, NQ[32*ns:], NO[32*ns:], NF[32*ns:], ncnt[ns:], nt)
            NO[32*ns:, 0] += ns                                                   # sphere-view nodes on the CPU
            done, k = 0, 2*nt
            if nodes == 'race':
                while done < ns and not g.ready(hn):
                    e = min(ns, done+k)
                    FC.nodes_par(Vs[done:e], self.M, Pr[2], self.RZ, roll0, NQ[32*done:32*e], NO[32*done:32*e],
                                 NF[32*done:32*e], ncnt[done:e], nt)
                    NO[32*done:32*e, 0] += done
                    done = e
            self.node_split = (done, ns)
            if done < ns:
                state, qg = g.nodes_result(hn)
                FC.pack_nodes(state, qg, roll0, NQ, NO, NF, ncnt)
        Fr, NQc, NOc, NFc = FC.finish(V, self.RZ, NQ, NO, NF, ncnt)
        al_ptr = np.r_[als_ptr, alk_ptr[1:]+als_ptr[-1]]; al = np.concatenate((als, alk))
        spans_ptr = np.r_[Rs[0], Rk[0][1:]+Rs[0][-1]]; spans = np.concatenate((Rs[1], Rk[1]))
        stats = np.array([ne_s+ne_k, max(nr_s, nr_k), ST[9], ST[8], SK[6], nv])
        return (V, Fr, NQc, NOc, NFc, stats, al_ptr, al, spans_ptr, spans) + tuple(ST[1:8]) + tuple(SK[1:6])

    def run(self, dyaw=0.0, dp=(0., 0., 0.), roll0=0, nthreads=None, gpu=False):
        t0 = time.perf_counter()
        r = (self.raw_gpu if gpu else self.raw)(dyaw, dp, roll0, nthreads)
        t1 = time.perf_counter()
        (V, Fr, NQ, NO, NF, stats, al_ptr, al, spans_ptr, spans, st_cs_ptr, st_cs, st_unc_ptr, st_unc, st_unc_area,
         off_n, off_ua, sp_cs_ptr, sp_cs, sp_unc_area, soff_n, soff_ua) = r
        views = []
        for i in range(len(V)):
            v = V[i]
            d = dict(group='strip' if v[0] == 0 else 'sphere', face=int(v[1]) if v[0] == 0 else int(self.D['sp_face']),
                     aim=v[4:7].tolist(), normal=v[7:10].tolist(), tangent=v[10:13].tolist(), ee=v[13:16].tolist(),
                     frame=Fr[i].tolist(), roll_k=int(v[16]), feasible=bool(v[17] and v[18]), q=v[19:25].tolist(),
                     ext=[float(v[25]), float(v[26])], b=float(v[27]), row=int(v[28]))
            if v[0] == 0:
                d.update(s=float(v[2]), z=float(v[3]))
            else:
                d.update(t=float(v[2]), yc=float(v[3]))
            views.append(d)
        lo, hi = self.M[3], self.M[4]
        inl = np.all((NQ >= lo-1e-9) & (NQ <= hi+1e-9), 1)
        nodes = dict(q=NQ, view=NO[:, 0], roll=NO[:, 1], label=NO[:, 2], free=NF, in_limits=inl)
        return dict(views=views, nodes=nodes, time=t1-t0,
                    stats=dict(zip(('n_eval', 'bisect_rounds', 'rho_calls', 'best_strip_off', 'best_sphere_off',
                                    'views'), stats.tolist())),
                    strip=dict(off_n=off_n, off_ua=off_ua, cs_ptr=st_cs_ptr, cs=st_cs, unc_ptr=st_unc_ptr, unc=st_unc,
                               unc_area=st_unc_area),
                    sphere=dict(off_n=soff_n, off_ua=soff_ua, cs_ptr=sp_cs_ptr, cs=sp_cs, unc_area=sp_unc_area),
                    allowed=dict(ptr=al_ptr, iv=al), spans=dict(ptr=spans_ptr, iv=spans))


if __name__ == '__main__':
    use_gpu = '--gpu' in sys.argv
    t0 = time.perf_counter()
    F = Fast()
    t1 = time.perf_counter()
    out = F.run(gpu=use_gpu)
    t2 = time.perf_counter()
    times = [F.run(gpu=use_gpu)['time'] for _ in range(20)]
    n = out['nodes']
    print(f'{"GPU" if use_gpu else "CPU"}: load {t1-t0:.3f} s, first run {t2-t1:.3f} s, warm {min(times)*1e3:.2f} ms '
          f'(min of 20), views {len(out["views"])}, nodes {len(n["q"])}, free {int(n["free"].sum())}, '
          f'stats {out["stats"]}')
