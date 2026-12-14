#!/usr/bin/env python3
"""Link-enclosing collision spheres for the UR20 + camera (12/11). Nothing in the repo is changed.

Goal per collision link: spheres whose union contains the link's collision mesh (certified), that stick out of the
link by at most tau (certified bound), with few spheres. The cuRobo yml set (185 spheres) is a volume fit: it leaves
parts of the mesh outside, so a clearance computed from it is not a bound.

Definitions (link frame, metres):
  mesh    URDF <collision> mesh with its origin (workcell/robot/ur20/collision/*.stl, camera/camera_body.obj).
  solid   the inside of the mesh. Upper arm, forearm, wrist 3 and the camera are not watertight, so the inside comes
          from a voxel fill: voxels (pitch p) hit by the mesh subdivided to edges <= p, dilated by one voxel, holes
          filled. Slots narrower than about two voxels count as inside.
  outer   only triangles within OUTER voxels of the exterior (voxels outside the filled solid) are covered: an
          obstacle in the exterior that meets the link meets this outer surface first. Triangles of internal bodies
          (the camera model has 74 bodies, the upper arm 45) are dropped. Caveat: gaps narrower than about two
          voxels count as solid, so an obstacle thin enough to enter one is not covered by the guarantee.
  patch   a group of outer mesh triangles (mesh subdivided to edges <= h, grouped by centroid on a q grid). A ball contains
          a patch iff it contains every vertex of the patch (a ball is convex), so covering every patch covers the
          whole surface with no sampling slack.
  s(c)    signed depth of a centre candidate: interior voxels (solid, not the dilated shell) -> lower bound of the
          distance to the surface (KD distance to the surface samples - p/sqrt 3); other points -> minus the KD
          distance (the solid is at most that far, since the surface belongs to it).
  tau     B(c, s(c)) lies inside the solid when s(c) > 0, so every point of B(c, r) is within r - s(c) of the solid.
          tau(c, r) = r - s(c) is a certified bound of how far the sphere sticks out (one-sided Hausdorff).
Fit for one tau: candidate c may take radius up to s(c) + tau and covers the patches whose vertices all lie within.
Fewest spheres = set cover, solved exactly over the candidates as an integer program (HiGHS via scipy.milp; greedy
gave about 30% more spheres on wrist 2). Then every patch is assigned to the chosen sphere that needs the least radius
and every radius is shrunk to its patches. The lattice of candidates and the patches only limit optimality: the
enclosure and the tau bound hold for whatever is chosen.
Surface coverage is enough for collision: an obstacle outside the link that meets the link must cross its surface.

Checks (independent of the patch logic): every dense surface sample inside the union; looseness measured on the
union boundary (distance to the mesh surface of boundary points outside the solid); union volume outside the solid.
The same numbers are reported for the current yml spheres.
"""
import os, sys, math, time, json, argparse, copy
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
import xml.etree.ElementTree as ET
import trimesh
import yaml
from scipy import ndimage, sparse
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
from ur_model import UR20Camera, rpy_matrix, homog, ROBOT_YML   # noqa: E402

ROOT = _setup.ROOT
URDF = ROOT/'workcell'/'robot'/'ur20_with_camera_curobo.urdf'
WORKERS = int(os.environ.get('OMP_NUM_THREADS', '2'))
OUTER = 3.0                                                  # voxels


def load_meshes(links):
    root = ET.parse(URDF).getroot()
    out = {}
    for l in root.findall('link'):
        if l.get('name') not in links:
            continue
        c = l.find('collision'); o = c.find('origin'); m = c.find('geometry/mesh')
        fn = ROOT/'workcell'/'robot'/m.get('filename').replace('package://ur_description/meshes/', '')
        xyz = [float(x) for x in (o.get('xyz') if o is not None else '0 0 0').split()]
        rpy = [float(x) for x in (o.get('rpy') if o is not None else '0 0 0').split()]
        M = trimesh.load(fn, force='mesh')
        M.apply_scale([float(x) for x in (m.get('scale') or '1 1 1').split()])
        M.apply_transform(homog(rpy_matrix(*rpy), xyz))
        out[l.get('name')] = (M, str(fn.relative_to(ROOT)))
    return out


def subdivide(M, edge):
    v, f = trimesh.remesh.subdivide_to_size(M.vertices, M.faces, max_edge=edge, max_iter=24)
    return np.asarray(v), np.asarray(f)


class Link:
    def __init__(self, name, M, p, h, q, g, log, time_limit=30):
        self.name, self.M, self.p, self.time_limit = name, M, p, time_limit
        t0 = time.time()
        # surface samples (vertices of the mesh subdivided to edges <= p) and the voxel solid
        self.sv, _ = subdivide(M, p)
        self.slack = p/math.sqrt(3)                           # any surface point is this close to a sample
        self.tree = cKDTree(self.sv)
        ta = time.time()-t0
        self.lo = M.bounds[0]-3*p
        shape = np.ceil((M.bounds[1]+3*p-self.lo)/p).astype(int)+1
        shell = np.zeros(shape, bool)
        shell[tuple(np.floor((self.sv-self.lo)/p).astype(int).T)] = True
        self.shell = ndimage.binary_dilation(shell)
        self.solid = ndimage.binary_fill_holes(self.shell)
        self.interior = self.solid & ~self.shell
        self.volume = float(self.solid.sum())*p**3
        self.dext = ndimage.distance_transform_edt(self.solid)       # voxels to the nearest exterior voxel
        self.sv_outer = self.dext[self.vox(self.sv)] <= OUTER
        tb = time.time()-t0
        # patches (outer triangles only)
        v, f = subdivide(M, h)
        nf0 = len(f)
        f = f[(self.dext[self.vox(v)] <= OUTER)[f].any(1)]
        self.outer_tri = (len(f), nf0)
        cen = v[f].mean(1)
        cell = np.floor((cen-cen.min(0))/q).astype(np.int64)
        key = (cell[:, 0]*100003+cell[:, 1])*100003+cell[:, 2]
        _, pid = np.unique(key, return_inverse=True)
        pv = np.unique(np.stack([np.repeat(pid, 3), f.ravel()], 1), axis=0)      # (patch, vertex) pairs, sorted
        self.pv_ptr = np.searchsorted(pv[:, 0], np.arange(pid.max()+2))
        self.pv_idx = pv[:, 1]
        self.v = v
        self.n_patch = int(pid.max())+1
        pc = np.add.reduceat(v[self.pv_idx], self.pv_ptr[:-1])/np.diff(self.pv_ptr)[:, None]
        self.pc = pc
        self.ptree = cKDTree(pc)
        # centre candidates: lattice step g inside the solid; interior ones only near the ridge of the distance
        k = max(1, int(round(g/p)))
        sub = self.solid[::k, ::k, ::k]
        idx = np.argwhere(sub)*k
        X = self.lo+idx*p
        d, _ = self.tree.query(X, workers=WORKERS)
        inner = self.interior[tuple(idx.T)]
        s = np.where(inner, d-self.slack, -d)
        # ridge filter (optimality only): drop interior points whose depth still grows fast towards a neighbour
        D = np.full(sub.shape, -np.inf); D[tuple((idx//k).T)] = s
        best = np.full(len(X), -np.inf)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0:
                        continue
                    sh = np.roll(D, (-dx, -dy, -dz), (0, 1, 2))
                    nb = sh[tuple((idx//k).T)]
                    best = np.maximum(best, (nb-s)/(g*math.sqrt(dx*dx+dy*dy+dz*dz)))
        on2 = np.all((idx//k) % 2 == 0, 1)                    # near-surface candidates on a 2 g lattice
        keep = np.where(inner, best <= 0.7, on2)
        self.X, self.s = X[keep], s[keep]
        log(f'  {name}: surface samples {len(self.sv)}, solid {self.volume*1e6:.0f} cm3 (voxel {p*1e3:.0f} mm), '
            f'outer triangles {self.outer_tri[0]} of {self.outer_tri[1]}, outer samples {int(self.sv_outer.sum())}, '
            f'patches {self.n_patch} (edge {h*1e3:.0f} mm, cell {q*1e3:.0f} mm), candidates {len(self.X)} of '
            f'{len(X)} (step {g*1e3:.0f} mm, interior {int((self.s > 0).sum())}) (samples {ta:.1f}s, voxels '
            f'{tb-ta:.1f}s, total {time.time()-t0:.1f}s)')

    def vox(self, X):
        i = np.floor((X-self.lo)/self.p).astype(int)
        return tuple(np.clip(i, 0, np.array(self.solid.shape)-1).T)

    def patch_rho(self, c, P):
        """max distance from c to the vertices of each patch in P."""
        a, b = self.pv_ptr[P], self.pv_ptr[P+1]
        n = b-a
        flat = np.repeat(a-np.r_[0, np.cumsum(n)[:-1]], n)+np.arange(n.sum())
        dist = np.linalg.norm(self.v[self.pv_idx[flat]]-c, axis=1)
        return np.maximum.reduceat(dist, np.r_[0, np.cumsum(n)[:-1]])

    def pairs(self, tau_max):
        """(candidate, patch, need = rho - s) for need <= tau_max."""
        rows, cols, need = [], [], []
        self.tau_max = tau_max
        for i, (c, s) in enumerate(zip(self.X, self.s)):
            R = s+tau_max
            if R <= 0:
                continue
            P = np.asarray(self.ptree.query_ball_point(c, R), int)
            if len(P) == 0:
                continue
            nd = self.patch_rho(c, P)-s
            m = nd <= tau_max
            rows.append(np.full(int(m.sum()), i, np.int32)); cols.append(P[m].astype(np.int32))
            need.append(nd[m].astype(np.float32))
        self.pr, self.pp, self.pn = np.concatenate(rows), np.concatenate(cols), np.concatenate(need)

    def fit(self, tau):
        m = self.pn <= tau
        A = sparse.csr_matrix((np.ones(int(m.sum()), np.float32), (self.pr[m], self.pp[m])),
                              shape=(len(self.X), self.n_patch))
        cov = np.asarray(A.sum(0)).ravel()
        if (cov == 0).any():
            return None, int((cov == 0).sum())
        used = np.flatnonzero(np.diff(A.indptr) > 0)
        r = milp(np.ones(len(used)), constraints=LinearConstraint(A[used].T.tocsr(), lb=1, ub=np.inf),
                 integrality=np.ones(len(used)), bounds=Bounds(0, 1), options=dict(time_limit=self.time_limit))
        self.last_ilp = dict(status=int(r.status), obj=None if r.x is None else float(r.fun),
                             dual_bound=float(getattr(r, 'mip_dual_bound', np.nan) or np.nan))
        if r.x is not None:
            chosen = used[r.x > 0.5]
        else:                                                  # no incumbent in time: greedy
            Ac = A.tocsc()
            cnt = np.asarray(A.sum(1)).ravel()
            unc = np.ones(self.n_patch, bool)
            chosen = []
            while unc.any():
                c = int(np.argmax(cnt))
                new = A.indices[A.indptr[c]:A.indptr[c+1]]
                new = new[unc[new]]
                unc[new] = False
                chosen.append(c)
                cnt -= np.asarray(Ac[:, new].sum(1)).ravel()
        # remove redundant spheres (fewest patches first)
        chosen = np.array(chosen)
        sub = A[chosen]
        cover = np.asarray(sub.sum(0)).ravel()
        order = np.argsort(np.diff(sub.indptr))
        alive = np.ones(len(chosen), bool)
        for j in order:
            P = sub.indices[sub.indptr[j]:sub.indptr[j+1]]
            if (cover[P] >= 2).all():
                alive[j] = False; cover[P] -= 1
        chosen = chosen[alive]
        # assign each patch to the sphere that needs the least radius, shrink the radii
        sel = np.isin(self.pr, chosen) & m
        pr, pp, pn = self.pr[sel], self.pp[sel], self.pn[sel]
        o = np.lexsort((pn, pp))
        first = np.r_[True, pp[o][1:] != pp[o][:-1]]
        own_c, own_p, own_n = pr[o][first], pp[o][first], pn[o][first]
        assert len(own_p) == self.n_patch
        rad = {}
        for c in chosen:
            mm = own_c == c
            if mm.any():
                rad[int(c)] = float(own_n[mm].max()+self.s[c])
        cs = np.array(sorted(rad))
        return np.c_[self.X[cs], [rad[c] for c in cs]], np.array([self.s[c] for c in cs])

    # ---------------------------------------------------------------- checks
    def check(self, S, s_of=None):
        """coverage, looseness, volume of a sphere set S (n,4)."""
        c, r = S[:, :3], S[:, 3]
        sv = self.sv[self.sv_outer]
        prot = np.full(len(sv), np.inf)
        for i in range(0, len(S)):
            prot = np.minimum(prot, np.linalg.norm(sv-c[i], axis=1)-r[i])
        out = prot > 0
        # signed depth of the centres -> tau bound
        if s_of is None:
            d, _ = self.tree.query(c, workers=WORKERS)
            vi = np.floor((c-self.lo)/self.p).astype(int)
            ok = np.all((vi >= 0) & (vi < np.array(self.solid.shape)), 1)
            inner = np.zeros(len(c), bool)
            inner[ok] = self.interior[tuple(vi[ok].T)]
            s_of = np.where(inner, d-self.slack, -d)
        bound = r-s_of
        # union boundary samples -> distance to the surface for points not deep inside
        pts = []
        gold = math.pi*(3-math.sqrt(5))
        for i in range(len(S)):
            n = int(np.clip(4*math.pi*r[i]**2/(0.0015**2), 60, 6000))
            k = np.arange(n)+0.5
            z = 1-2*k/n; rr = np.sqrt(1-z*z); ph = gold*k
            x = c[i]+r[i]*np.c_[rr*np.cos(ph), rr*np.sin(ph), z]
            inside_other = np.zeros(n, bool)
            for j in range(len(S)):
                if j != i:
                    inside_other |= np.linalg.norm(x-c[j], axis=1) < r[j]-1e-9
            pts.append(x[~inside_other])
        pts = np.concatenate(pts)
        vi = np.floor((pts-self.lo)/self.p).astype(int)
        ok = np.all((vi >= 0) & (vi < np.array(self.solid.shape)), 1)
        deep = np.zeros(len(pts), bool); deep[ok] = self.interior[tuple(vi[ok].T)]
        dd, _ = self.tree.query(pts[~deep], workers=WORKERS)
        # union volume outside the solid
        p = self.p
        lo = np.minimum((c-r[:, None]).min(0), self.lo)-p; hi = np.maximum((c+r[:, None]).max(0), self.lo+np.array(self.solid.shape)*p)+p
        shp = np.ceil((hi-lo)/p).astype(int)
        U = np.zeros(shp, bool)
        for i in range(len(S)):
            a = np.maximum(np.floor((c[i]-r[i]-lo)/p).astype(int), 0); b = np.minimum(np.ceil((c[i]+r[i]-lo)/p).astype(int)+1, shp)
            gx, gy, gz = [lo[k]+(np.arange(a[k], b[k])+0.5)*p for k in range(3)]
            m = (gx[:, None, None]-c[i, 0])**2+(gy[None, :, None]-c[i, 1])**2+(gz[None, None, :]-c[i, 2])**2 <= r[i]**2
            U[a[0]:b[0], a[1]:b[1], a[2]:b[2]] |= m
        sol = np.zeros(shp, bool)
        off = np.round((self.lo-lo)/p).astype(int)
        sol[off[0]:off[0]+self.solid.shape[0], off[1]:off[1]+self.solid.shape[1], off[2]:off[2]+self.solid.shape[2]] = self.solid
        return dict(n=int(len(S)),
                    surface_outside_frac=float(out.mean()), protrusion_max_mm=float(max(prot.max(), 0)*1e3),
                    enclose_by_inflating_mm=float(max(prot.max()+self.slack, 0)*1e3) if out.any() else 0.0,
                    tau_bound_max_mm=float(bound.max()*1e3), tau_bound_mean_mm=float(bound.mean()*1e3),
                    loose_measured_max_mm=float(dd.max()*1e3) if len(dd) else 0.0,
                    loose_measured_p95_mm=float(np.percentile(dd, 95)*1e3) if len(dd) else 0.0,
                    union_outside_cm3=float((U & ~sol).sum()*p**3*1e6), solid_cm3=float(self.volume*1e6),
                    union_cm3=float(U.sum()*p**3*1e6), r_min_mm=float(r.min()*1e3), r_max_mm=float(r.max()*1e3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT/'output/inspection_probe/link_spheres_20261211'))
    ap.add_argument('--taus', default='8,10,12,15,20,25,30', help='looseness thresholds (mm) for the trade-off table')
    ap.add_argument('--tau', default='', help='chosen tau per link, e.g. 8 or camera_link=5,8 (default for others)')
    ap.add_argument('--links', default='')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out/f'link_spheres_{a.links.replace(",", "+") or "all"}.log', 'w')

    def log(*x):
        s = ' '.join(str(v) for v in x); print(s, flush=True); logf.write(s+'\n'); logf.flush()

    RB = UR20Camera()
    links = [l for l in RB.collision_links if not a.links or l in a.links.split(',')]
    meshes = load_meshes(links)
    taus = [float(t)/1e3 for t in a.taus.split(',')]
    log(f'link_spheres  links {len(links)}  taus (mm) {a.taus}')
    big = dict(p=0.003, h=0.005, q=0.006, g=0.005)
    PAR = dict(camera_link=dict(p=0.001, h=0.003, q=0.004, g=0.003), upper_arm_link=big, forearm_link=big)
    DEF = dict(p=0.002, h=0.004, q=0.005, g=0.005)
    table, fits, checks = {}, {}, {}
    for name in links:
        t0 = time.time()
        M, fn = meshes[name]
        L = Link(name, M, log=log, **PAR.get(name, DEF))
        cur = RB.spheres[name]
        checks[name] = dict(mesh=fn, watertight=bool(M.is_watertight), current=L.check(cur))
        c = checks[name]['current']
        log(f'    current {c["n"]:3d} spheres: surface outside {100*c["surface_outside_frac"]:.1f}% '
            f'(max {c["protrusion_max_mm"]:.1f} mm, enclosing needs +{c["enclose_by_inflating_mm"]:.1f} mm on every '
            f'sphere) | sticks out: bound {c["tau_bound_max_mm"]:.1f}, measured max {c["loose_measured_max_mm"]:.1f} '
            f'p95 {c["loose_measured_p95_mm"]:.1f} mm | union outside {c["union_outside_cm3"]:.0f} of solid '
            f'{c["solid_cm3"]:.0f} cm3')
        t1 = time.time()
        L.pairs(max(taus))
        log(f'    pairs {len(L.pr)} ({time.time()-t1:.1f}s)')
        table[name], fits[name] = {}, {}
        for tau in taus:
            t1 = time.time()
            S, s_of = L.fit(tau)
            if S is None:
                log(f'    tau {tau*1e3:4.0f} mm: {s_of} patches cannot be covered by the candidates')
                continue
            ch = L.check(S, s_of)
            ch['ilp'] = L.last_ilp
            table[name][f'{tau*1e3:g}'] = ch; fits[name][f'{tau*1e3:g}'] = S
            log(f'    tau {tau*1e3:4.0f} mm: {ch["n"]:3d} spheres r [{ch["r_min_mm"]:.0f}, {ch["r_max_mm"]:.0f}] mm | '
                f'surface outside {100*ch["surface_outside_frac"]:.2f}% (max {ch["protrusion_max_mm"]:.2f} mm) | '
                f'sticks out: bound {ch["tau_bound_max_mm"]:.1f} (mean {ch["tau_bound_mean_mm"]:.1f}), measured '
                f'max {ch["loose_measured_max_mm"]:.1f} p95 {ch["loose_measured_p95_mm"]:.1f} mm | union outside '
                f'{ch["union_outside_cm3"]:.0f} cm3 | ILP {L.last_ilp["status"]} bound {L.last_ilp["dual_bound"]:.0f} ({time.time()-t1:.1f}s)')
        log(f'    ({time.time()-t0:.1f}s)')
        np.savez(out/f'fit_{name}.npz', **fits[name])
        json.dump(dict(table=table[name], check=checks[name], params=PAR.get(name, DEF)), open(out/f'table_{name}.json', 'w'),
                  indent=1)
        del L


if __name__ == '__main__':
    main()


def write_yml(spheres, path, note):
    """the repo yml with only the collision_spheres block replaced (text splice keeps the anchors). Centres are
    rounded to 0.1 mm and each radius is enlarged by its rounding error and rounded up, so enclosure still holds."""
    lines = ROBOT_YML.read_text().splitlines(keepends=True)
    i0 = next(i for i, l in enumerate(lines) if l.startswith('    collision_spheres:'))
    i1 = next(i for i in range(i0+1, len(lines)) if lines[i].startswith('    ') and not lines[i].startswith('     '))
    blk = [lines[i0]]
    out = {}
    for k, S in spheres.items():
        c = np.round(S[:, :3], 4)
        r = np.ceil((S[:, 3]+np.linalg.norm(S[:, :3]-c, axis=1))*1e4-1e-6)/1e4
        out[k] = np.c_[c, r]
        blk.append(f'      {k}:\n')
        for ci, ri in zip(c, r):
            blk.append(f'      - center: [{ci[0]:.4f}, {ci[1]:.4f}, {ci[2]:.4f}]\n        radius: {ri:.4f}\n')
    head = f'# {note}\n'
    Path(path).write_text(head+''.join(lines[:i0])+''.join(blk)+''.join(lines[i1:]))
    return out
