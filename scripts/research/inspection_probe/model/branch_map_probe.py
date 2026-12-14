#!/usr/bin/env python3
"""Shoulder-branch map of the official objects and a placement search for the front branch (12/09).

Normal views only, the repo's default camera (WD, square FOV from scripts/common/config.py), rolls 0..330 / 30 deg.
Robot: closed-form UR20 IK (ur_model.py), joint limits, sphere collision against the scene obstacles (as OBBs), the floor,
the object and itself. Shoulder branch: label & 4 == 0 is the front branch (J1 = psi5 - alpha), else reach-over.

Targets (object frame, placement independent):
  - inspection surface = OBJECT_TARGET_MATERIAL faces (sample: green) or the whole mesh, sampled evenly (SPACING),
  - dropped like the repo's `inspectable`: normals within BOTTOM_DEG of world -z (yaw-only placements keep z), and
    points whose ideal camera (normal, WD) is occluded by the full mesh.
  - aim points = target points (every target can be aimed at).
  - "seen" (repo's `sees`): a target is inside the square footprint of an aim (|d.u|, |d.v| <= FOV/2, d = target -
    aim point), faces the camera, and the ray camera -> target is not blocked (embree, 1 mm tolerance). Precomputed
    per footprint orientation (roll mod 90 for a square FOV) as sparse aim x target matrices.
Object collision: voxel distance field of the full mesh (VOX pitch, filled); OBJECT_COLLISION_SHAPE 'box' -> bbox OBB.

Per placement, per aim: which branches have a feasible view at some roll (aim level), and per footprint orientation
(seen level). Rolls are tried in rounds (orientation c, then c+90, ...) and only for still-unresolved entries.

Placement search (front branch only): grid around the current placement; an IK-only upper bound (no collision; IK and
J1..J5 limits do not depend on the roll) orders the placements, then full evaluations run in that order until no
remaining bound can beat (or tie) the best score, or the cap is hit. Score = share of the inspectable surface seen by
front-branch views; tie-break = smaller J1 span of the front-branch aims.
"""
import os, sys, math, time, json, argparse
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.spatial import cKDTree
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
ROOT = _setup.ROOT
from ur_model import UR20Camera                     # noqa: E402
from common import config, scene_config             # noqa: E402

RB = UR20Camera()
WD = config.CAMERA_WORKING_DISTANCE_MM/1000.
FW, FH = config.CAMERA_FOV_WIDTH_MM/1000., config.CAMERA_FOV_HEIGHT_MM/1000.
ROLLS = np.arange(0, 360, 30)
PERIOD = 90 if abs(FW-FH) < 1e-12 else 180
CLASSES = [int(c) for c in ROLLS if c < PERIOD]      # footprint orientations
BOTTOM_DEG = 80.0                                    # viewpoint CLI default --bottom-angle
OCC_TOL = 0.001                                      # SensorSpec.occlusion_tolerance_mm
MARGIN = float(os.environ.get('MARGIN', 0.005))
SPACING = float(os.environ.get('SPACING', 0.005))
SEARCH_SPACING = float(os.environ.get('SEARCH_SPACING', 0.010))
VOX = 0.003
MOUNT_EXEMPT = ('base_link_inertia', 'shoulder_link')
OBJECTS = ('sample', 'cylinder_sample', 'curved_structure', 'square_structure')
FRONT, REACH = 0, 1


def quat_R(q):
    w, x, y, z = np.asarray(q, float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def Rz(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.]])


def yaw_of(R):
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def cam_frames(n):
    """Repo convention (poses.build_camera_poses): z = -n, x = helper x z (helper z, or y when z is near vertical)."""
    z = -n/np.linalg.norm(n, axis=1, keepdims=True)
    helper = np.where((np.abs(z[:, 2]) <= 0.99)[:, None], [0, 0, 1.], [0, 1., 0])
    x = np.cross(helper, z); x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    return np.stack([x, y, z], 2)                    # (N,3,3) columns x, y, z


def circ_span(deg):
    if len(deg) == 0:
        return float('nan')
    a = np.sort(np.mod(deg, 360.))
    gaps = np.diff(np.concatenate([a, [a[0]+360.]]))
    return float(360.-gaps.max())


# ----------------------------------------------------------------------------------------------------------- object
class Obj:
    def __init__(self, name):
        self.name = name
        L = trimesh.load(str(config.get_mesh_path(name, mesh_type='source')))
        geoms = list(L.geometry.values()) if isinstance(L, trimesh.Scene) else [L]
        self.full = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]
        mat = config.OBJECT_TARGET_MATERIAL.get(name)
        if mat:
            want = np.array([int(v) for v in mat.split(',')], float)
            keep = []
            for g in geoms:
                c = None
                for s in (getattr(g.visual, 'material', None), g.visual):
                    c = getattr(s, 'main_color', None)
                    if c is not None:
                        break
                if c is not None and np.linalg.norm(trimesh.visual.color.to_rgba(c)[:3]-want) <= 5.0:
                    keep.append(g)
            self.target = trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]
        else:
            self.target = self.full
        self.material = mat or 'whole mesh'
        pl = config.OBJECT_PLACEMENTS.get(name) or {}
        self.p0 = np.asarray(pl.get('position', config._SCENE_TARGET_DEFAULT['position']), float)
        self.R0 = quat_R(pl.get('rotation', config._SCENE_TARGET_DEFAULT['rotation']))
        assert abs(self.R0[2, 2]-1) < 1e-9, 'placements are yaw-only'
        self.shape = config.OBJECT_COLLISION_SHAPE.get(name)
        self._targets()
        self._sdf()

    def _targets(self):
        area = self.target.area
        cnt = int(area/SPACING**2*1.5)
        pts, fid = trimesh.sample.sample_surface_even(self.target, cnt, radius=SPACING*0.7, seed=0)
        n = self.target.face_normals[fid]
        self.pts, self.nrm = np.asarray(pts), np.asarray(n)
        self.area = area
        up = (-self.nrm[:, 2]) < math.cos(math.radians(BOTTOM_DEG))
        cams = self.pts+WD*self.nrm
        vis = ~self._blocked(cams, self.pts)
        self.inspect = up & vis
        self.n_down, self.n_occl = int((~up).sum()), int((up & ~vis).sum())

    def _blocked(self, origins, targets):
        d = targets-origins; L = np.linalg.norm(d, axis=1); u = d/np.maximum(L, 1e-12)[:, None]
        out = np.zeros(len(origins), bool)
        for a in range(0, len(origins), 200000):
            sl = slice(a, a+200000)
            tri, ray, loc = self.full.ray.intersects_id(ray_origins=origins[sl], ray_directions=u[sl],
                                                       return_locations=True, multiple_hits=False)
            near = np.full(len(origins[sl]), np.inf)
            if len(ray):
                ray = np.asarray(ray); near[ray] = np.linalg.norm(np.asarray(loc)-origins[sl][ray], axis=1)
            out[sl] = near < L[sl]-OCC_TOL
        return out

    def _sdf(self):
        if self.shape == 'box':
            self.box_local = (self.full.bounds.mean(0), self.full.extents/2.)
            self.dist = None
            return
        vg = self.full.voxelized(VOX)
        try:
            vg = vg.fill()
        except Exception:
            pass
        occ = np.asarray(vg.matrix, bool)
        pad = int(math.ceil((0.15+MARGIN)/VOX))+1
        occ = np.pad(occ, pad)
        self.vox_origin = np.asarray(vg.transform)[:3, 3]-pad*VOX     # centre of index (0,0,0)
        self.dist = ndimage.distance_transform_edt(~occ)*VOX
        self.filled = int(np.asarray(vg.matrix).sum())

    # -------------------------------------------------------------------------------------------- coverage (seen)
    def coverage(self, aim_idx):
        """{class: sparse (len(aim_idx), n_targets) bool}: aim a's normal view with footprint orientation c sees t."""
        P, N = self.pts, self.nrm
        A = aim_idx
        tree = cKDTree(P)
        r = math.hypot(FW, FH)/2.+1e-9
        lists = tree.query_ball_point(P[A], r)
        ai = np.concatenate([np.full(len(l), i) for i, l in enumerate(lists)])
        ti = np.concatenate([np.asarray(l, int) for l in lists])
        keep = self.inspect[ti]
        ai, ti = ai[keep], ti[keep]
        F = cam_frames(N[A])
        cams = P[A]+WD*N[A]
        d = P[ti]-P[A][ai]
        fac = ((cams[ai]-P[ti])*N[ti]).sum(1) > 0
        inside = {}
        for c in CLASSES:
            R = F[ai]@Rz(c)
            u, v = R[:, :, 0], R[:, :, 1]
            inside[c] = fac & (np.abs((d*u).sum(1)) <= FW/2+1e-12) & (np.abs((d*v).sum(1)) <= FH/2+1e-12)
        anyin = np.any(np.stack(list(inside.values())), 0)
        ok = np.zeros(len(ai), bool)
        idx = np.flatnonzero(anyin)
        ok[idx] = ~self._blocked(cams[ai[idx]], P[ti[idx]])
        out = {}
        for c in CLASSES:
            m = inside[c] & ok
            out[c] = sp.csr_matrix((np.ones(m.sum(), bool), (ai[m], ti[m])), shape=(len(A), len(P)))
        return out

    # -------------------------------------------------------------------------------------------- placement
    def world(self, dp, dyaw):
        R = Rz(dyaw)@self.R0
        return R, self.p0+np.asarray(dp, float)


# ----------------------------------------------------------------------------------------------------------- scene
TABLE_TOP = float(config.TABLE['position'][2]+config.TABLE['dimensions'][2]/2.)


def scene_boxes(obj, R, p):
    """[(centre, Rbox, half, exempt_links)] for table, mount, walls, support (resized to the placement) + object box."""
    out = []
    for o in config.OBSTACLES:
        if o['name'] == 'support':
            continue
        c, q, dims = scene_config.obstacle_obb(o)
        ex = MOUNT_EXEMPT if o['name'] == 'robot_mount' else ()
        out.append((np.asarray(c, float), quat_R(q), np.asarray(dims, float)/2., ex, o['name']))
    h = p[2]-TABLE_TOP
    sup = next(o for o in config.OBSTACLES if o['name'] == 'support')
    out.append((np.array([p[0], p[1], TABLE_TOP+h/2.]), np.eye(3),
                np.array([sup['dimensions'][0]/2., sup['dimensions'][1]/2., h/2.]), (), 'support'))
    if obj.shape == 'box':
        cl, half = obj.box_local
        out.append((p+R@cl, R, half, (), 'object_box'))
    return out


def placement_ok(obj, R, p):
    """Object above the table and over it, not overlapping the mount or a wall."""
    if p[2] <= TABLE_TOP+0.005:
        return False, 'below table top'
    lo, hi = obj.full.bounds
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = corners@R.T+p
    wlo, whi = w.min(0), w.max(0)
    for o in config.OBSTACLES:
        if o['name'] in ('table', 'support'):
            continue
        c, q, dims = scene_config.obstacle_obb(o)
        Rb = quat_R(q)
        half = np.abs(Rb)@(np.asarray(dims)/2.)
        if np.all(wlo < np.asarray(c)+half) and np.all(whi > np.asarray(c)-half):
            return False, f'overlaps {o["name"]}'
    t = config.TABLE
    th = np.asarray(t['dimensions'])/2.; tc = np.asarray(t['position'])
    if not (tc[0]-th[0] <= p[0] <= tc[0]+th[0] and tc[1]-th[1] <= p[1] <= tc[1]+th[1]):
        return False, 'support off the table'
    return True, ''


def collision_free(Q, obj, R, p, boxes, chunk=1500):
    Q = np.atleast_2d(Q)
    out = np.ones(len(Q), bool)
    floor = -float(config.MOUNT_HEIGHT)
    for a in range(0, len(Q), chunk):
        S = RB.sphere_world(Q[a:a+chunk])
        bad = np.zeros(len(Q[a:a+chunk]), bool)
        for k, s in S.items():
            c, r = s[..., :3], s[..., 3]
            for ctr, Rb, half, ex, _ in boxes:
                if k in ex:
                    continue
                loc = np.einsum('nsi,ij->nsj', c-ctr, Rb)
                d = np.linalg.norm(np.maximum(np.abs(loc)-half, 0), axis=-1)
                bad |= (d < r+MARGIN).any(1)
            if k not in MOUNT_EXEMPT:
                bad |= (c[..., 2]-r < floor).any(1)
            if obj.dist is not None:
                loc = np.einsum('nsi,ij->nsj', c-p, R)
                ix = np.rint((loc-obj.vox_origin)/VOX).astype(int)
                shp = np.array(obj.dist.shape)
                inb = np.all((ix >= 0) & (ix < shp), -1)
                d = np.full(r.shape, np.inf)
                d[inb] = obj.dist[ix[inb][:, 0], ix[inb][:, 1], ix[inb][:, 2]]
                bad |= (d < r+MARGIN).any(1)
        for A, B in RB.self_pairs:
            sa, sb = S[A], S[B]
            d = np.linalg.norm(sa[:, :, None, :3]-sb[:, None, :, :3], axis=-1)
            bad |= (d < sa[:, :, None, 3]+sb[:, None, :, 3]).any((1, 2))
        out[a:a+chunk] = ~bad
    return out


# ----------------------------------------------------------------------------------------------------------- evaluation
def evaluate(obj, aim_idx, dp, dyaw, branches=(FRONT, REACH), ik_only=False):
    """feas (n_aims, n_classes, 2) bool; j1 (n_aims, 2) deg (nan if no feasible view); ik (n_aims, 2) IK in J1..J5 limits."""
    R, p = obj.world(dp, dyaw)
    s = obj.pts[aim_idx]@R.T+p
    n = obj.nrm[aim_idx]@R.T
    cams = s+WD*n
    F = cam_frames(n)
    na = len(aim_idx)
    feas = np.zeros((na, len(CLASSES), 2), bool)
    j1 = np.full((na, 2), np.nan)
    ik = np.zeros((na, 2), bool)
    rows, own, lab = RB.solve(cams, F, branches=True)
    br = ((lab & 4) > 0).astype(int)
    lim = np.all((rows[:, :5] >= RB.lower[:5]-1e-9) & (rows[:, :5] <= RB.upper[:5]+1e-9), 1)
    for b in (FRONT, REACH):
        k = lim & (br == b)
        ik[own[k], b] = True
        j1[own[k], b] = np.rad2deg(rows[k, 0])          # J1 depends only on the wrist point: same for every roll
    if ik_only:
        return feas, j1, ik
    boxes = scene_boxes(obj, R, p)
    want = np.zeros(2, bool); want[list(branches)] = True
    for k90 in range(360//PERIOD):
        for ci, c in enumerate(CLASSES):
            phi = c+PERIOD*k90
            todo = np.flatnonzero((ik & want & ~feas[:, ci, :]).any(1))
            if not len(todo):
                continue
            rows, own, lab = RB.solve(cams[todo], F[todo]@Rz(phi), branches=True)
            b = ((lab & 4) > 0).astype(int)
            a = todo[own]
            keep = RB.in_limits(rows) & want[b] & ~feas[a, ci, b]
            rows, a, b = rows[keep], a[keep], b[keep]
            ok = collision_free(rows, obj, R, p, boxes)
            feas[a[ok], ci, b[ok]] = True
    j1 = np.where(feas.any(1), j1, np.nan)
    return feas, j1, ik


def seen_from(feas_b, cov):
    """feas_b (n_aims, n_classes) -> (n_targets,) bool."""
    out = np.zeros(cov[CLASSES[0]].shape[1], bool)
    for ci, c in enumerate(CLASSES):
        v = feas_b[:, ci].astype(np.int32)
        out |= (cov[c].T.astype(np.int32)@v) > 0
    return out


def classes4(f, r):
    return np.select([f & ~r, r & ~f, f & r], [0, 1, 2], 3)


NAMES = ('front only', 'reach-over only', 'both', 'none')


def report(obj, label, dp, dyaw, log, png=None, cov_full=None):
    t0 = time.perf_counter()
    A = np.flatnonzero(obj.inspect)
    feas, j1, ik = evaluate(obj, A, dp, dyaw)
    aim_f, aim_r = feas[:, :, FRONT].any(1), feas[:, :, REACH].any(1)
    ca = classes4(aim_f, aim_r)
    sf, sr = seen_from(feas[:, :, FRONT], cov_full), seen_from(feas[:, :, REACH], cov_full)
    T = obj.inspect
    cs = classes4(sf[T], sr[T])
    span = circ_span(j1[aim_f, FRONT])
    R, p = obj.world(dp, dyaw)
    log(f'  [{label}] position {np.round(p, 4).tolist()} yaw {yaw_of(R):.1f} deg (offset {np.round(dp, 3).tolist()}, '
        f'+{dyaw} deg) | {time.perf_counter()-t0:.0f}s')
    log('    level  | ' + ' | '.join(f'{n:>15s}' for n in NAMES) + ' | front total | any branch')
    log('    aim    | ' + ' | '.join(f'{np.mean(ca == i)*100:14.1f}%' for i in range(4))
        + f' | {aim_f.mean()*100:10.1f}% | {(aim_f | aim_r).mean()*100:9.1f}%')
    log('    seen   | ' + ' | '.join(f'{np.mean(cs == i)*100:14.1f}%' for i in range(4))
        + f' | {sf[T].mean()*100:10.1f}% | {(sf | sr)[T].mean()*100:9.1f}%')
    log(f'    IK exists (J1..J5 limits, no collision) at aim: front {ik[:, FRONT].mean()*100:.1f}%, '
        f'reach-over {ik[:, REACH].mean()*100:.1f}% | front J1 span {span:.1f} deg '
        f'(range {np.nanmin(j1[:, FRONT]) if aim_f.any() else float("nan"):.1f}..'
        f'{np.nanmax(j1[:, FRONT]) if aim_f.any() else float("nan"):.1f}, wrapped)')
    res = dict(label=label, position=p.tolist(), yaw_deg=yaw_of(R), offset=list(map(float, dp)), dyaw=dyaw,
               aim={n: float(np.mean(ca == i)) for i, n in enumerate(NAMES)},
               seen={n: float(np.mean(cs == i)) for i, n in enumerate(NAMES)},
               aim_front=float(aim_f.mean()), seen_front=float(sf[T].mean()), seen_any=float((sf | sr)[T].mean()),
               front_j1_span_deg=span)
    if png:
        full_cls_aim = np.full(len(obj.pts), 4); full_cls_aim[A] = ca
        full_cls_seen = np.full(len(obj.pts), 4); full_cls_seen[T] = cs
        render(obj, R, p, [('aim level', full_cls_aim), ('seen level', full_cls_seen)],
               f'{obj.name} {label}: pos {np.round(p, 3).tolist()} yaw {yaw_of(R):.0f}', png)
    return res


# ----------------------------------------------------------------------------------------------------------- picture
COLORS = {0: (40, 110, 220), 1: (240, 140, 20), 2: (40, 170, 80), 3: (215, 40, 40), 4: (200, 200, 200)}


def render(obj, R, p, panels, title, path, size=420):
    from PIL import Image, ImageDraw
    W = obj.pts@R.T+p
    c = W.mean(0)
    to_robot = np.array([-c[0], -c[1], 0.])/np.linalg.norm(c[:2])
    views = [('top (robot at arrow)', np.array([0, 0, -1.]), None),
             ('from the robot side', np.array([-to_robot[0], -to_robot[1], -0.6]), None),
             ('from the far side', np.array([to_robot[0], to_robot[1], -0.6]), None)]
    img = Image.new('RGB', (size*len(views), size*len(panels)+60), 'white')
    dr = ImageDraw.Draw(img)
    dr.text((8, 6), title, fill='black')
    lx = 8
    for i, nme in enumerate(NAMES+('not inspectable',)):
        dr.rectangle([lx, 26, lx+12, 38], fill=COLORS[i]); dr.text((lx+16, 26), nme, fill='black'); lx += 24+7*len(nme)
    ext = np.linalg.norm(W-c, axis=1).max()*1.15
    for pi, (pname, cls) in enumerate(panels):
        for vi, (vname, d, _) in enumerate(views):
            d = d/np.linalg.norm(d)
            up = np.array([0, 0, 1.]) if abs(d[2]) < 0.99 else to_robot
            x = np.cross(d, up); x /= np.linalg.norm(x); y = np.cross(x, d)
            q = W-c
            u, v, depth = q@x, q@y, q@d
            facing = (obj.nrm@R.T)@d < 0.05
            ox, oy = vi*size, 60+pi*size
            dr.text((ox+6, oy+4), f'{pname} / {vname}', fill='black')
            order = np.argsort(-depth)
            for j in order:
                if not facing[j]:
                    continue
                px = ox+size/2+u[j]/ext*size/2*0.95; py = oy+size/2-v[j]/ext*size/2*0.95
                dr.ellipse([px-2, py-2, px+2, py+2], fill=COLORS[int(cls[j])])
            if vi == 0:
                a0 = np.array([ox+size/2, oy+size/2])
                a1 = a0+np.array([to_robot@x, -(to_robot@y)])*size*0.45
                dr.line([tuple(a0), tuple(a1)], fill='black', width=2)
                dr.text(tuple(a1+np.array([-20, 4])), 'robot', fill='black')
    img.save(path)


# ----------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--objects', nargs='*', default=list(OBJECTS))
    ap.add_argument('--out', default=str(ROOT/'output'/'inspection_probe'/'branch_map_20261209'))
    ap.add_argument('--xy', type=float, default=0.30)
    ap.add_argument('--xy-step', type=float, default=0.05)
    ap.add_argument('--dz', type=float, nargs='*', default=[-0.05, 0.0, 0.05, 0.10])
    ap.add_argument('--yaw', type=float, nargs='*', default=[0, 90, 180, 270])
    ap.add_argument('--max-eval', type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out/'branch_map.log', 'a')

    def log(*s):
        msg = ' '.join(str(x) for x in s); print(msg, flush=True); logf.write(msg+'\n'); logf.flush()
    log(f'=== branch_map_probe {time.strftime("%Y-%m-%d %H:%M:%S")} | WD {WD*1000:.0f} mm, FOV {FW*1000:.0f}x{FH*1000:.0f} mm, '
        f'rolls {ROLLS[0]}..{ROLLS[-1]}/30, footprint classes {CLASSES}, margin {MARGIN*1000:.0f} mm, '
        f'targets {SPACING*1000:.0f} mm, search aims {SEARCH_SPACING*1000:.0f} mm, table top z {TABLE_TOP:.3f}')
    summary = {}
    for name in a.objects:
        t0 = time.perf_counter()
        obj = Obj(name)
        T = obj.inspect
        log(f'\n## {name}: target = {obj.material}, area {obj.area*1e4:.0f} cm2, {len(obj.pts)} points '
            f'({SPACING*1000:.0f} mm); inspectable {T.mean()*100:.1f}% (down-facing {obj.n_down}, ideal view occluded '
            f'{obj.n_occl}); collision proxy {"bbox OBB" if obj.shape == "box" else f"voxel field {VOX*1000:.0f} mm"}')
        A = np.flatnonzero(T)
        cov_full = obj.coverage(A)
        log(f'  coverage matrices {time.perf_counter()-t0:.0f}s (pairs per class: '
            f'{[int(cov_full[c].nnz) for c in CLASSES]})')
        cur = report(obj, 'current', (0, 0, 0), 0, log, png=out/f'{name}_current.png', cov_full=cov_full)

        # ---- search (front branch only)
        tree = cKDTree(obj.pts[A])
        keep = np.zeros(len(A), bool); taken = np.zeros(len(A), bool)
        for i in range(len(A)):                             # greedy subsample to SEARCH_SPACING
            if taken[i]:
                continue
            keep[i] = True
            taken[tree.query_ball_point(obj.pts[A[i]], SEARCH_SPACING*0.999)] = True
        As = A[keep]
        cov_s = obj.coverage(As)
        steps = np.round(np.arange(-a.xy, a.xy+1e-9, a.xy_step), 4)
        cand, skipped = [], {}
        for dz in a.dz:
            for dx in steps:
                for dy in steps:
                    for yw in a.yaw:
                        R, p = obj.world((dx, dy, dz), yw)
                        ok, why = placement_ok(obj, R, p)
                        if ok:
                            cand.append(((float(dx), float(dy), float(dz)), float(yw)))
                        else:
                            skipped[why] = skipped.get(why, 0)+1
        t1 = time.perf_counter()
        bound = []
        for dp, yw in cand:
            feas, j1, ik = evaluate(obj, As, dp, yw, ik_only=True)
            f = ik[:, FRONT]
            sf = seen_from(np.repeat(f[:, None], len(CLASSES), 1), cov_s)
            bound.append(sf[T].mean())
        bound = np.array(bound)
        order = np.argsort(-bound, kind='stable')
        log(f'  search: {len(cand)} placements (xy +-{a.xy} step {a.xy_step}, dz {a.dz}, yaw {a.yaw}; skipped {skipped}); '
            f'IK-only bounds {time.perf_counter()-t1:.0f}s, aims {len(As)} ({SEARCH_SPACING*1000:.0f} mm); '
            f'bound at current {bound[[i for i, (dp, yw) in enumerate(cand) if dp == (0., 0., 0.) and yw == 0][0]]*100:.1f}%')
        best, results, n_eval, proven = None, [], 0, False
        t2 = time.perf_counter()
        for i in order:
            if best is not None and bound[i] < best[0]-1e-12:
                proven = True
                break
            if n_eval >= a.max_eval:
                break
            dp, yw = cand[i]
            feas, j1, ik = evaluate(obj, As, dp, yw, branches=(FRONT,))
            f = feas[:, :, FRONT]
            sf = seen_from(f, cov_s)
            score = float(sf[T].mean())
            span = circ_span(j1[f.any(1), FRONT])
            results.append((score, span, float(bound[i]), dp, yw))
            n_eval += 1
            key = (score, -span if np.isfinite(span) else -1e9)
            if best is None or key > (best[0], best[1]):
                best = (score, key[1], dp, yw)
        log(f'  evaluated {n_eval} placements with collision in {time.perf_counter()-t2:.0f}s; '
            f'{"optimum within the grid proven (no remaining bound reaches the best score)" if proven else "stopped by the cap / grid exhausted"}')
        results.sort(key=lambda r: (-r[0], r[1]))
        log('  top placements (front-branch seen share, search aims) | J1 span | bound | offset dx,dy,dz | +yaw')
        for sc, spn, bd, dp, yw in results[:8]:
            log(f'    {sc*100:6.1f}% | {spn:6.1f} deg | {bd*100:6.1f}% | {dp} | {yw:.0f}')
        b = report(obj, 'best', best[2], best[3], log, png=out/f'{name}_best.png', cov_full=cov_full)
        summary[name] = dict(current=cur, best=b, n_placements=len(cand), n_evaluated=n_eval, proven=proven)
        log(f'  {name} done in {time.perf_counter()-t0:.0f}s')
    with open(out/'summary.json', 'w') as fh:
        json.dump(summary, fh, indent=1)
    log(f'wrote {out}')


if __name__ == '__main__':
    main()
