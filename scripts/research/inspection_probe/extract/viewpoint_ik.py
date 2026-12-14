#!/usr/bin/env python3
"""Viewpoint poses and every IK solution for the v3 views (12/10) — the GTSP input, nothing solved yet.

Input: plan_<S>.json of eq_extract_v3.py (views: aim, normal, camera frame, roll used by F) + cad_faces.json (world
alignment). For each view:
  1. camera pose (camera_optical_frame in base_link): position = aim + WD * n, z = -n. The FOV is square (50 x 50), so
     the four rolls k * 90 deg about the optical axis give the same frustum and therefore the same footprint: all four
     are nodes. Reference roll 0 = the frame the footprint was computed in (row axis = image x).
  2. closed-form IK (ur_model.UR20Camera.solve): all sign choices (shoulder, wrist, elbow) = up to 8 solutions per
     roll, each checked by FK (1e-6). Branch label = 4*[shoulder -] + 2*[wrist -] + [elbow -]; label & 4 == 0 is the
     front shoulder branch F was computed for. Joint limits: elbow +-180 deg, others +-360 deg (checked).
  3. collision per configuration (same sphere model as F: 185 yml spheres, scene boxes, floor, self pairs):
       model = branch_map_probe.collision_free (object by its 3 mm voxel field, the test F used);
       exact = the same spheres against the object MESH (exact point-triangle distance, signed by containment),
               boxes and floor exactly, self pairs exactly. Clearances are reported in mm. Rule (as the model):
               object and boxes >= MARGIN (5 mm), floor >= 0, self >= 0.
  4. occlusion: the camera -> aim ray against the mesh (roll and branch independent).
  5. singularity indicators per solution: |sin q5| (wrist), |sin q3| (elbow), r5 - d4 (shoulder: |p5_xy| = d4 is where
     the front and reach-over branches merge), |det J| (geometric Jacobian at camera_optical_frame), and elbow_up
     (elbow above the shoulder-wrist segment: the sign label alone does not say it, it flips with the shoulder).
Joint representation: q2..q6 in (-pi, pi]; q1 in a window of width 2 pi centred on the circular mean of the front
branch q1 (the object sits near +-180 deg in base_link, so the solver's (-pi, pi] would split it). Every joint except
the elbow has exactly one more equivalent value (q +- 2 pi) inside its +-360 deg limit: the GTSP chooses.
Collision spheres are the cuRobo yml set, not yet the planned link-enclosing spheres.
"""
import os, sys, math, time, json, argparse
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import eq_extract as V1                               # noqa: E402  (World, scene, MARGIN = 5 mm via env)
BM, RB = V1.BM, V1.RB
ROOT = V1.ROOT
TWO_PI = 2*math.pi


def rows_of(views):
    """row label and position along the row for each view: strip rows by height z, sphere rows by chart y."""
    lab, pos = [], []
    zs = sorted({round(v['z'], 9) for v in views if v['group'] == 'strip'})
    ys = sorted({round(v['yc'], 9) for v in views if v['group'] == 'sphere'})
    for v in views:
        if v['group'] == 'strip':
            lab.append(f'strip-{zs.index(round(v["z"], 9))}'); pos.append(v['s'])
        else:
            lab.append(f'sphere-{ys.index(round(v["yc"], 9))}'); pos.append(v['t'])
    return lab, pos


def quat_xyzw(R):
    R = np.asarray(R); t = np.trace(R)
    if t > 0:
        s = 2*math.sqrt(1+t); w = s/4; x = (R[2, 1]-R[1, 2])/s; y = (R[0, 2]-R[2, 0])/s; z = (R[1, 0]-R[0, 1])/s
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i+1) % 3, (i+2) % 3
        s = 2*math.sqrt(1+R[i, i]-R[j, j]-R[k, k])
        q = np.zeros(3); q[i] = s/4; q[j] = (R[j, i]+R[i, j])/s; q[k] = (R[k, i]+R[i, k])/s; w = (R[k, j]-R[j, k])/s
        x, y, z = q
    q = np.array([x, y, z, w]); return (q if q[3] >= 0 else -q)/np.linalg.norm(q)


def jac_det(Q, h=1e-6):
    """|det J| of the geometric Jacobian (camera_optical_frame, base frame) by central differences."""
    J = np.zeros((len(Q), 6, 6))
    for j in range(6):
        e = np.zeros(6); e[j] = h
        Tp, Tm = RB.tool_pose(Q+e), RB.tool_pose(Q-e)
        J[:, :3, j] = (Tp[:, :3, 3]-Tm[:, :3, 3])/(2*h)
        dR = Tp[:, :3, :3]@np.transpose(Tm[:, :3, :3], (0, 2, 1))
        J[:, 3:, j] = np.stack([dR[:, 2, 1]-dR[:, 1, 2], dR[:, 0, 2]-dR[:, 2, 0], dR[:, 1, 0]-dR[:, 0, 1]], 1)/(4*h)
    return np.abs(np.linalg.det(J))


class ExactClearance:
    """sphere-model clearances with the object mesh evaluated exactly (no voxel field)."""

    def __init__(self, W):
        import trimesh
        self.W = W
        self.mesh = W.obj.full
        self.watertight = bool(self.mesh.is_watertight)
        self.lo, self.hi = self.mesh.bounds
        self.pq = trimesh.proximity.ProximityQuery(self.mesh)
        self.floor = -float(BM.config.MOUNT_HEIGHT)

    def __call__(self, Q):
        S = RB.sphere_world(Q)
        n = len(Q)
        obj = np.full(n, np.inf); box = np.full(n, np.inf); flo = np.full(n, np.inf); slf = np.full(n, np.inf)
        obj_link = np.full(n, '', object); box_name = np.full(n, '', object)
        for k, s in S.items():
            c, r = s[..., :3], s[..., 3]
            for ctr, Rb, half, ex, name in self.W.boxes:
                if k in ex:
                    continue
                loc = np.einsum('nsi,ij->nsj', c-ctr, Rb)
                outside = np.linalg.norm(np.maximum(np.abs(loc)-half, 0), axis=-1)
                inside = np.minimum((np.abs(loc)-half).max(-1), 0)
                cl = (outside+inside-r).min(1)
                upd = cl < box; box[upd] = cl[upd]; box_name[upd] = name
            if k not in BM.MOUNT_EXEMPT:
                cl = (c[..., 2]-r-self.floor).min(1); flo = np.minimum(flo, cl)
            # object: only spheres whose centre is near the mesh box need the exact distance
            loc = np.einsum('nsi,ij->nsj', c-self.W.p0, self.W.R0)
            gap = np.linalg.norm(np.maximum(np.maximum(self.lo-loc, loc-self.hi), 0), axis=-1)-r
            cl = gap.min(1)                                  # lower bound of the clearance (box of the mesh)
            near = gap < 0.05
            if near.any():
                pts = loc[near]
                _, d, _ = self.pq.on_surface(pts)
                if self.watertight:
                    d = np.where(self.mesh.contains(pts), -d, d)
                e = np.full(gap.shape, np.inf); e[near] = d-r[near]
                cl = np.where(near.any(1), np.minimum(e.min(1), np.where(near, np.inf, gap).min(1)), cl)
            upd = cl < obj; obj[upd] = cl[upd]; obj_link[upd] = k
        for A, B in RB.self_pairs:
            sa, sb = S[A], S[B]
            d = np.linalg.norm(sa[:, :, None, :3]-sb[:, None, :, :3], axis=-1)-sa[:, :, None, 3]-sb[:, None, :, 3]
            slf = np.minimum(slf, d.min((1, 2)))
        return dict(obj=obj, obj_link=obj_link, box=box, box_name=box_name, floor=flo, self=slf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', default=str(ROOT/'output/inspection_probe/eq_extract_v3_20261210/plan_B.json'))
    ap.add_argument('--cad', default=str(_setup.DATA/'cad_faces.json'))
    ap.add_argument('--out', default=str(ROOT/'output/inspection_probe/viewpoint_ik_20261210'))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = json.load(open(a.plan))['setting'] if 'setting' in json.load(open(a.plan)) else 'B'
    logf = open(out/f'viewpoint_ik_{S}.log', 'w')

    def log(*x):
        s = ' '.join(str(v) for v in x); print(s, flush=True); logf.write(s+'\n'); logf.flush()

    t0 = time.time()
    plan = json.load(open(a.plan)); views = plan['views']
    W = V1.World(json.load(open(a.cad)))
    margin = BM.MARGIN
    log(f'viewpoint_ik: {len(views)} views of {a.plan} (setting {S}) | WD {V1.WD*1000:.1f} mm, FOV '
        f'{BM.FW*1000:.0f} x {BM.FH*1000:.0f} mm (square -> 4 rolls, same footprint) | collision margin '
        f'{margin*1000:.1f} mm | limits deg lo {np.degrees(RB.lower).round(0).tolist()} hi '
        f'{np.degrees(RB.upper).round(0).tolist()} | world load {time.time()-t0:.1f}s')
    EC = ExactClearance(W)
    log(f'object mesh: {len(EC.mesh.faces)} triangles, watertight {EC.watertight}')
    row_lab, row_pos = rows_of(views)

    # ---------------------------------------------------------------- poses and IK
    t1 = time.time()
    recs, P_all, R_all, key = [], [], [], []
    for i, v in enumerate(views):
        aim, n = np.array(v['aim']), np.array(v['normal'])
        cam = aim+V1.WD*n
        F = np.array(v['frame'])
        F0 = F@BM.Rz(-90*v['roll_k'])                         # roll 0 reference
        assert np.allclose(F0[:, 2], -n/np.linalg.norm(n), atol=1e-9), i
        assert np.allclose(cam, v['camera'], atol=1e-9), i
        recs.append(dict(id=i, group=v['group'], face=v['face'], row=row_lab[i], pos_m=row_pos[i],
                         aim=aim.tolist(), normal=n.tolist(), camera=cam.tolist(), F_roll=v['roll_k'],
                         F_q=v['q'], footprint_half_m=[float((v['ext'][1]-v['ext'][0])/2), float(v['b'])]))
        for k in range(4):
            P_all.append(cam); R_all.append(F0@BM.Rz(90*k)); key.append((i, k))
    P_all, R_all = np.array(P_all), np.array(R_all)
    Q, own, lab = RB.solve(P_all, R_all, branches=True)
    T = RB.tool_pose(Q)
    pe = np.linalg.norm(T[:, :3, 3]-P_all[own], axis=1).max()
    re = np.abs(T[:, :3, :3]-R_all[own]).max()
    lim = RB.in_limits(Q)
    log(f'IK: {len(P_all)} poses -> {len(Q)} solutions ({time.time()-t1:.2f}s) | FK check max position error '
        f'{pe:.2e} m, rotation {re:.2e} | in limits {int(lim.sum())}/{len(Q)}')

    # q1 window centred on the front branch
    front = (lab & 4) == 0
    c1 = math.atan2(np.sin(Q[front, 0]).mean(), np.cos(Q[front, 0]).mean())
    Q[:, 0] = (Q[:, 0]-(c1-math.pi)) % TWO_PI+(c1-math.pi)
    log(f'q1 window [{math.degrees(c1)-180:.2f}, {math.degrees(c1)+180:.2f}) deg (centre = circular mean of the '
        f'front-branch q1); front q1 range {np.degrees(Q[front, 0]).min():.2f}..{np.degrees(Q[front, 0]).max():.2f} deg')

    # ---------------------------------------------------------------- collision, occlusion, singularity
    t2 = time.time()
    cf_model = BM.collision_free(Q, W.obj, W.R0, W.p0, W.boxes)
    t_model = time.time()-t2
    t3 = time.time()
    C = EC(Q)
    t_exact = time.time()-t3
    cf_exact = (C['obj'] >= margin) & (C['box'] >= margin) & (C['floor'] >= 0) & (C['self'] >= 0)
    aims = np.array([r['aim'] for r in recs]); cams = np.array([r['camera'] for r in recs])
    occ = W.obj._blocked(W.to_obj(cams), W.to_obj(aims))
    vi = np.array([key[o][0] for o in own]); rk = np.array([key[o][1] for o in own])
    p5 = RB.B_inv[None]@T@RB.C_inv[None]                     # DH flange
    p5 = p5[:, :3, 3]-RB.d6*p5[:, :3, 2]
    r5d4 = np.hypot(p5[:, 0], p5[:, 1])-abs(RB.d4)
    detJ = jac_det(Q)
    Lk = RB.link_poses(Q, ['upper_arm_link', 'forearm_link', 'wrist_1_link'])
    sh, el, wr = (Lk[k][:, :3, 3] for k in ('upper_arm_link', 'forearm_link', 'wrist_1_link'))
    tt = np.clip(((el-sh)*(wr-sh)).sum(1)/((wr-sh)**2).sum(1), 0, 1)
    elbow_up = el[:, 2] > (sh+tt[:, None]*(wr-sh))[:, 2]          # elbow above the shoulder-wrist segment
    feas = cf_exact & lim & ~occ[vi]
    log(f'collision: model (voxel object) {int(cf_model.sum())}/{len(Q)} free ({t_model:.2f}s) | exact (mesh object) '
        f'{int(cf_exact.sum())} free ({t_exact:.2f}s) | disagree {int((cf_model != cf_exact).sum())} '
        f'(model free, exact not {int((cf_model & ~cf_exact).sum())}; exact free, model not '
        f'{int((~cf_model & cf_exact).sum())}) | centre-ray occluded views {int(occ.sum())}')

    # ---------------------------------------------------------------- checks
    # (a) the configuration F used for each view is among the solutions and feasible
    miss, infeas = [], []
    for r in recs:
        m = np.flatnonzero((vi == r['id']) & (rk == r['F_roll']))
        d = np.abs(((Q[m]-np.array(r['F_q'])+math.pi) % TWO_PI)-math.pi).max(1) if len(m) else np.array([np.inf])
        j = m[int(np.argmin(d))] if len(m) else -1
        if d.min() > 1e-7:
            miss.append(r['id'])
        elif not feas[j]:
            infeas.append(r['id'])
    # (b) a roll changes q6 only: per (view, branch), q1..q5 equal across rolls, q6 steps of 90 deg
    dmax, d6 = 0.0, {1: 0.0, -1: 0.0}
    for i in range(len(recs)):
        for b in range(8):
            m = np.flatnonzero((vi == i) & (lab == b))
            if len(m) < 2:
                continue
            base = Q[m[0]]
            dq = (Q[m]-base+math.pi) % TWO_PI-math.pi
            dmax = max(dmax, float(np.abs(dq[:, :5]).max()))
            for sg in (1, -1):
                step = (dq[:, 5]-sg*(rk[m]-rk[m[0]])*math.pi/2+math.pi) % TWO_PI-math.pi
                d6[sg] = max(d6[sg], float(np.abs(step).max()))
    sg6 = min(d6, key=d6.get); d6 = d6[sg6]
    log(f'check: F configuration found {len(recs)-len(miss)}/{len(recs)} (missing {miss}), feasible here '
        f'{len(recs)-len(miss)-len(infeas)} (not: {infeas}) | roll changes q6 only: max |dq1..q5| {dmax:.1e} rad, '
        f'max |dq6 - ({sg6:+d})*k*90deg| {d6:.1e} rad')

    # ---------------------------------------------------------------- summaries
    names = {b: f'{"S-" if b & 4 else "S+"}{"W-" if b & 2 else "W+"}{"E-" if b & 1 else "E+"}' for b in range(8)}
    log('per branch (label: shoulder/wrist/elbow sign): solutions | collision-free (exact) | feasible nodes | views with '
        '>= 1 feasible node')
    for b in range(8):
        m = lab == b
        log(f'  {b} {names[b]} {"front" if not b & 4 else "reach"} (elbow up {elbow_up[m].mean():.0%}): {int(m.sum()):4d} | '
            f'{int((m & cf_exact).sum()):4d} | {int((m & feas).sum()):4d} | {len(set(vi[m & feas])):2d}/{len(recs)}')
    per_view = []
    for r in recs:
        m = vi == r['id']
        mf = m & feas & front
        per_view.append(dict(id=r['id'], row=r['row'], face=r['face'], sols=int(m.sum()), feasible=int((m & feas).sum()),
                             front_feasible=int(mf.sum()),
                             front_rolls=sorted({int(x) for x in rk[mf]}),
                             front_branches=sorted({int(x) for x in lab[mf]}),
                             best_clear_mm=float(np.minimum(C['obj'][m & feas], C['box'][m & feas]).max()*1000)
                             if (m & feas).any() else float('nan')))
    nf = np.array([p['front_feasible'] for p in per_view])
    log(f'front feasible nodes per view: min {nf.min()} median {int(np.median(nf))} max {nf.max()} | views with all 4 '
        f'rolls in some front branch {sum(len(p["front_rolls"]) == 4 for p in per_view)}/{len(per_view)} | views whose '
        f'only front branch is one label {sum(len(p["front_branches"]) == 1 for p in per_view)}')
    why = dict(occluded=int((~feas & occ[vi]).sum()), object=int((~feas & (C['obj'] < margin)).sum()),
               boxes=int((~feas & (C['box'] < margin)).sum()), floor=int((~feas & (C['floor'] < 0)).sum()),
               self=int((~feas & (C['self'] < 0)).sum()))
    log(f'infeasible solutions by cause (a solution can have several): {why} | boxes hit: '
        f'{dict(zip(*np.unique(C["box_name"][~feas & (C["box"] < margin)], return_counts=True)))}')

    # ---------------------------------------------------------------- outputs
    vj = []
    fl = RB.link_poses(np.zeros((1, 6)), ['flange', RB.tool_frame])
    T_fc = np.linalg.inv(fl['flange'][0])@fl[RB.tool_frame][0]       # flange -> camera (constant)
    for r in recs:
        poses = []
        for k in range(4):
            j = key.index((r['id'], k))
            R = R_all[j]
            Tc = np.eye(4); Tc[:3, :3] = R; Tc[:3, 3] = r['camera']
            Tf = Tc@np.linalg.inv(T_fc)
            m = np.flatnonzero((vi == r['id']) & (rk == k))
            poses.append(dict(roll_k=k, roll_deg=90*k, camera_R=R.tolist(), camera_quat_xyzw=quat_xyzw(R).tolist(),
                              flange_p=Tf[:3, 3].tolist(), flange_quat_xyzw=quat_xyzw(Tf[:3, :3]).tolist(),
                              ik=[dict(branch=int(lab[j_]), name=names[int(lab[j_])], front=bool(not lab[j_] & 4),
                                       q=Q[j_].tolist(), elbow_up=bool(elbow_up[j_]), feasible=bool(feas[j_]), collision_free_model=bool(cf_model[j_]),
                                       clear_obj_mm=float(C['obj'][j_]*1000), clear_box_mm=float(C['box'][j_]*1000),
                                       box=str(C['box_name'][j_]), clear_floor_mm=float(C['floor'][j_]*1000),
                                       clear_self_mm=float(C['self'][j_]*1000), sin_q5=float(abs(math.sin(Q[j_, 4]))),
                                       sin_q3=float(abs(math.sin(Q[j_, 2]))), r5_minus_d4_mm=float(r5d4[j_]*1000),
                                       det_J=float(detJ[j_])) for j_ in m]))
        vj.append(dict(r, occluded=bool(occ[r['id']]), poses=poses))
    meta = dict(frame='base_link', camera_frame='camera_optical_frame (z = optical axis, toward the surface)',
                units='m, rad', plan=a.plan, setting=S, wd_m=V1.WD, fov_m=[BM.FW, BM.FH], margin_m=margin,
                q1_window_deg=[math.degrees(c1)-180, math.degrees(c1)+180],
                joint_equivalents='q1, q2, q4, q5, q6 each have one more equivalent value q -+ 2 pi inside +-360 deg; '
                                  'q3 (elbow, +-180 deg) has none',
                branch_label='4*[shoulder -] + 2*[wrist -] + [elbow -]; front = label & 4 == 0',
                feasible='in limits, not occluded (centre ray), exact sphere-model clearance: object/boxes >= margin, '
                         'floor >= 0, self >= 0',
                collision_spheres='cuRobo yml (185 spheres), not yet the link-enclosing set')
    json.dump(dict(meta=meta, views=vj), open(out/f'viewpoints_ik_{S}.json', 'w'), indent=1)
    hdr = ('view,row,pos_m,face,roll_k,branch,front,elbow_up,q1,q2,q3,q4,q5,q6,feasible,collision_free_model,clear_obj_mm,'
           'clear_box_mm,clear_floor_mm,clear_self_mm,sin_q5,sin_q3,r5_minus_d4_mm,det_J')
    with open(out/f'nodes_{S}.csv', 'w') as f:
        f.write(hdr+'\n')
        for j in np.lexsort((lab, rk, vi)):
            r = recs[vi[j]]
            f.write(','.join([str(vi[j]), r['row'], f'{r["pos_m"]:.9f}', str(r['face']), str(rk[j]), str(lab[j]),
                              str(int(not lab[j] & 4)), str(int(elbow_up[j]))]+[f'{x:.12f}' for x in Q[j]] +
                             [str(int(feas[j])), str(int(cf_model[j]))] +
                             [f'{x*1000:.3f}' for x in (C['obj'][j], C['box'][j], C['floor'][j], C['self'][j])] +
                             [f'{abs(math.sin(Q[j, 4])):.6f}', f'{abs(math.sin(Q[j, 2])):.6f}', f'{r5d4[j]*1000:.3f}',
                              f'{detJ[j]:.6e}'])+'\n')
    np.savez(out/f'nodes_{S}.npz', view=vi, roll=rk, branch=lab, elbow_up=elbow_up, q=Q, feasible=feas, collision_free_model=cf_model,
             clear_obj=C['obj'], clear_box=C['box'], clear_floor=C['floor'], clear_self=C['self'], r5_minus_d4=r5d4,
             det_J=detJ, occluded_view=occ, camera=cams, aim=aims)
    summ = dict(views=len(recs), poses=len(P_all), solutions=int(len(Q)), feasible=int(feas.sum()),
                front_feasible=int((feas & front).sum()), fk_err_m=float(pe), fk_err_R=float(re),
                model_vs_exact_disagree=int((cf_model != cf_exact).sum()), F_config_missing=miss, F_config_infeasible=infeas,
                roll_q1_q5_max=dmax, roll_q6_step_err=d6, roll_q6_sign=sg6, causes=why, per_view=per_view,
                time_s=dict(total=time.time()-t0, collision_model=t_model, collision_exact=t_exact))
    json.dump(summ, open(out/f'summary_{S}.json', 'w'), indent=1)

    log(f'outputs: viewpoints_ik_{S}.json, nodes_{S}.csv / .npz, summary_{S}.json (picture: viewpoint_ik_plot.py) | total '
        f'{time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
