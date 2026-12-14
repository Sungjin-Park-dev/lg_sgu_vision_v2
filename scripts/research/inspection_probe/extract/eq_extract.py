#!/usr/bin/env python3
"""Equation-based viewpoint extraction (v1, per CAD face) for curved_structure (12/09).

No surface sampling in the method. Per target face (cad_faces.json from cad_faces_dump.py):
  1. unrolled coordinates: plane -> in-plane (m); cylinder -> (R*theta, axial) (m, isometric); sphere (not
     developable) -> a lat/lon chart whose pole axis is chosen so the face sits near the chart equator.
  2. footprint = quality-limited axis-aligned rectangle (half widths a along the row axis, b across) of a normal view at
     WD with the square FOV, from closed forms (plane: FOV square; cylinder: exact worst-case vertices / critical point,
     convex or concave; sphere: conservative closed-form bounds per latitude band). Rectangle = max area after the
     positioning margin (MARGIN_POS shrinks every side).
  3. allowed aim set F on each row centre line = front shoulder branch (label & 4 == 0) IK in limits, collision free
     (sphere model, scene boxes, object voxel field, as branch_map_probe.py), camera ray to the aim point not occluded,
     at one of the 4 rolls aligned with the row axis (+k*90). Plane rows: the reach-ball and base-cylinder conditions
     of the wrist point are solved exactly (quadratics) first; everything else by a SCAN mm scan + bisection to BIS mm.
  4. rows (bands of height 2b), target per band = projection of (face domain cap band) onto the row axis (shapely on
     the tessellated trimmed boundary), covered by the exact 1D greedy with centres in F. Row offsets: finite candidates
     from boundary vertices / extrema modulo the band height; plane orientations: straight boundary edges (mod 90) + 0;
     cylinder: rows along the circumference or along the axis. Minimum total count kept.
  5. bounds: area / footprint area, and the row-wise 1D optimum with free centres.
  6. verification (check only): dense points on the faces, coverage by the chosen views (FOV, facing, incidence/DOF of
     the setting, occlusion by the mesh, view feasibility re-checked).
"""
import os, sys, math, time, json, argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Polygon, box, MultiPolygon, GeometryCollection
from shapely.ops import unary_union

os.environ.setdefault('MARGIN', '0.005')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
ROOT = _setup.ROOT
import branch_map_probe as BM                       # noqa: E402  (robot model, scene, collision, object mesh)

RB = BM.RB
WD, FW, FH = BM.WD, BM.FW, BM.FH
TANU, TANV = (FW/2)/WD, (FH/2)/WD                   # tan of the FOV half angles (square: equal)
MARGIN_POS = 0.002                                  # positioning margin: every footprint side shrinks by this
SCAN, BIS = 0.002, 0.0005                           # F scan step and bisection tolerance along a row (m)
OFFSET_RULE = 'aabb'                                # band start: 'aabb' (fewest bands, slack bottom/centre/top) or
                                                    # 'vertex' (v1: boundary-vertex offsets mod band height)
DOWN_COS = math.cos(math.radians(BM.BOTTOM_DEG))    # dropped if -n_z >= this (repo bottom filter)
OFF5 = WD+0.21877+RB.d6                             # wrist point = aim + OFF5 * n (normal view)
S_SH = np.array([0, 0, RB.d1])
R5 = math.hypot(abs(RB.a2)+abs(RB.a3)+RB.d5, RB.d4)
R_CO = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])   # CAD (x, y, z) -> object (x, -z, y), found by alignment
SETTINGS = {'A': dict(inc=None, dof=None), 'B': dict(inc=45.0, dof=0.005)}


# ================================================================================================ frames
class World:
    """CAD (mm) -> object (m) -> world (base_link) for curved_structure at its current placement."""

    def __init__(self, cad):
        self.obj = BM.Obj('curved_structure')
        self.R0, self.p0 = self.obj.world((0, 0, 0), 0)
        V = np.array(cad['mesh_vertices'])/1000.@R_CO.T
        self.t_co = self.obj.full.bounds.mean(0)-(V.min(0)+V.max(0))/2
        import trimesh
        _, d, _ = trimesh.proximity.closest_point(self.obj.full, V+self.t_co)
        self.align_mean, self.align_max = float(d.mean()), float(d.max())
        self.boxes = BM.scene_boxes(self.obj, self.R0, self.p0)
        self.Rw = self.R0@R_CO

    def pt(self, P_cad_mm):
        return (np.asarray(P_cad_mm)/1000.@R_CO.T+self.t_co)@self.R0.T+self.p0

    def vec(self, v_cad):
        return np.asarray(v_cad)@self.Rw.T

    def to_obj(self, W):
        return (np.asarray(W)-self.p0)@self.R0


# ================================================================================================ faces
def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class Face:
    def __init__(self, rec, W):
        self.rec, self.W = rec, W
        self.id, self.type = rec['id'], rec['type']
        self.O = np.array(rec['origin']); self.X = np.array(rec['X']); self.Y = np.array(rec['Y'])
        self.Z = np.array(rec['Z']); self.r = rec.get('radius')
        self.sign = rec['normal_sign']
        if self.type == 'cylinder':
            u = (rec['uv_bounds'][0]+rec['uv_bounds'][1])/2
            er = math.cos(u)*self.X+math.sin(u)*self.Y
            self.nat_out = float(np.sign(np.dot(np.cross(-math.sin(u)*self.X+math.cos(u)*self.Y, self.Z), er)))
            self.convex = self.sign*self.nat_out > 0
        if self.type == 'sphere':
            self._chart()
        # boundary loops in unrolled coordinates
        loops = []
        self.vertices, self.straight = [], []
        for wire in rec['wires']:
            pts = []
            for e in wire:
                q = self.unroll_edge(e)
                if len(pts) and np.linalg.norm(pts[-1]-q[0]) < 1e-9:
                    q = q[1:]
                pts.extend(list(q))
                if len(q):
                    self.vertices.append(q[0]); self.vertices.append(q[-1])
                    k = np.argmin(q[:, 1]), np.argmax(q[:, 1])
                    self.vertices.extend([q[k[0]], q[k[1]]])
                    if e['curve'] == 0 and len(q) >= 2:            # GeomAbs_Line
                        d = q[-1]-q[0]
                        if np.linalg.norm(d) > 1e-6:
                            self.straight.append(math.atan2(d[1], d[0]))
            loops.append(np.array(pts))
        polys = sorted([Polygon(l).buffer(0) for l in loops], key=lambda g: -g.area)
        dom = polys[0]
        for h in polys[1:]:
            dom = dom.difference(h)
        self.domain = dom
        self.vertices = np.array(self.vertices)

    # ---- parametrisations (CAD mm)
    def unroll_edge(self, e):
        uv = np.array(e['uv'])
        if self.type == 'plane':
            return uv/1000.
        if self.type == 'cylinder':
            return np.c_[self.r*uv[:, 0], uv[:, 1]]/1000.
        return self.chart_of(np.array(e['xyz']))

    def _chart(self):
        """Pole axis = unit vector perpendicular to the face's mid normal that minimises the largest |latitude| of the
        boundary (face near the chart equator); Xc points at the face middle."""
        P = np.concatenate([np.array(e['xyz']) for w in self.rec['wires'] for e in w])
        rel = (P-self.O)/self.r
        m = np.array(self.rec['mid_point'])-self.O; m /= np.linalg.norm(m)
        a = np.cross(m, [1., 0, 0]) if abs(m[0]) < 0.9 else np.cross(m, [0, 1., 0]); a /= np.linalg.norm(a)
        b = np.cross(m, a)
        best = None
        for t in np.radians(np.arange(0, 180, 0.5)):
            z = math.cos(t)*a+math.sin(t)*b
            lat = np.abs(np.arcsin(np.clip(rel@z, -1, 1))).max()
            if best is None or lat < best[0]:
                best = (lat, z)
        self.Zc = best[1]; self.Xc = m-np.dot(m, self.Zc)*self.Zc; self.Xc /= np.linalg.norm(self.Xc)
        self.Yc = np.cross(self.Zc, self.Xc)
        self.chart_maxlat = float(best[0])
        c = np.dot(np.array(self.rec['mid_point'])-self.O, np.array(self.rec['mid_normal']))
        self.convex = c > 0

    def chart_of(self, P):
        rel = (np.asarray(P)-self.O)/self.r
        return np.c_[np.arctan2(rel@self.Yc, rel@self.Xc), np.arcsin(np.clip(rel@self.Zc, -1, 1))]

    def surface(self, q):
        """unrolled (N,2) -> CAD point (mm), CAD unit normal, CAD unit tangents d/dq0, d/dq1."""
        q = np.atleast_2d(q)
        if self.type == 'plane':
            u, v = q[:, 0]*1000, q[:, 1]*1000
            P = self.O+u[:, None]*self.X+v[:, None]*self.Y
            n = self.sign*np.cross(self.X, self.Y); n = np.broadcast_to(n/np.linalg.norm(n), P.shape)
            return P, n, np.broadcast_to(self.X, P.shape), np.broadcast_to(self.Y, P.shape)
        if self.type == 'cylinder':
            u, v = q[:, 0]*1000/self.r, q[:, 1]*1000
            er = np.cos(u)[:, None]*self.X+np.sin(u)[:, None]*self.Y
            et = -np.sin(u)[:, None]*self.X+np.cos(u)[:, None]*self.Y
            P = self.O+self.r*er+v[:, None]*self.Z
            n = (1 if self.convex else -1)*er
            return P, n, et, np.broadcast_to(self.Z, P.shape)
        lam, phi = q[:, 0], q[:, 1]
        e = np.cos(phi)[:, None]*(np.cos(lam)[:, None]*self.Xc+np.sin(lam)[:, None]*self.Yc)+np.sin(phi)[:, None]*self.Zc
        east = -np.sin(lam)[:, None]*self.Xc+np.cos(lam)[:, None]*self.Yc
        north = np.cross(e, east)
        P = self.O+self.r*e
        n = (1 if self.convex else -1)*e
        return P, n, east, north

    def world(self, q):
        P, n, t0, t1 = self.surface(q)
        return self.W.pt(P), self.W.vec(n), self.W.vec(t0), self.W.vec(t1)

    def area_of(self, g):
        """surface area (m^2) of a shapely region in unrolled coordinates."""
        if g.is_empty:
            return 0.0
        if self.type != 'sphere':
            return g.area
        R = self.r/1000.

        def ring(c):
            c = np.asarray(c.coords)
            return abs((-0.5*(np.sin(c[1:, 1])+np.sin(c[:-1, 1]))*np.diff(c[:, 0])).sum())
        tot = 0.0
        geoms = g.geoms if hasattr(g, 'geoms') else [g]
        for p in geoms:
            if p.geom_type == 'Polygon':
                tot += ring(p.exterior)-sum(ring(h) for h in p.interiors)
        return R*R*tot


# ================================================================================================ footprints
def cyl_ok(R, convex, a, b, inc, dof):
    """Exact: every point of the unrolled rectangle |s|<=a, |z|<=b passes FOV / facing / incidence / DOF."""
    th = a/R
    if th >= math.pi/2:
        return False
    cands = [(0.0, b), (th, 0.0), (th, b)]
    if convex:
        D = R+WD
    else:
        k = R-WD
        if k > 0 and inc is not None:                 # incidence is not monotone in theta here: interior minimum
            cs = (b*b/k+k)/R
            if math.cos(th) <= cs <= 1:
                cands.append((math.acos(cs), b))
    for t, z in cands:
        c, s = math.cos(t), math.sin(t)
        if convex:
            depth = D-R*c; x1 = R*s
            wn = R-D*c                                  # w . n
            w2 = (R*c-D)**2+(R*s)**2+z*z
            dz = depth-WD
        else:
            depth = R*c-k; x1 = R*s
            wn = -(R-k*c)
            w2 = (R*c-k)**2+(R*s)**2+z*z
            dz = depth-WD
        if depth <= 0 or abs(x1) > depth*TANU+1e-12 or abs(z) > depth*TANV+1e-12:
            return False
        cosa = -wn/math.sqrt(w2)
        if cosa <= 1e-9:
            return False
        if inc is not None and cosa < math.cos(math.radians(inc))-1e-12:
            return False
        if dof is not None and abs(dz) > dof+1e-12:
            return False
    return True


def best_rect(ok, amax, bmax, m=MARGIN_POS, n=600):
    """max (a-m)(b-m) over the down-set {ok(a, b)}: for a on a fine 1D grid, b by bisection."""
    best = (0, 0, 0)
    for a in np.linspace(m, amax, n)[1:]:
        if not ok(a, 1e-6):
            break
        lo, hi = 1e-6, bmax
        if ok(a, hi):
            lo = hi
        else:
            for _ in range(40):
                mid = (lo+hi)/2
                lo, hi = (mid, hi) if ok(a, mid) else (lo, mid)
        val = (a-m)*(lo-m)
        if val > best[0]:
            best = (val, a, lo)
    return best[1]-m, best[2]-m


def sph_ok(R, dphi, dlam, phi0, inc, dof):
    """Conservative closed-form check of the lat/lon box |phi-phi0|<=dphi, |lam-lam0|<=dlam (convex sphere)."""
    lo, hi = phi0-dphi, phi0+dphi
    cmax = 1.0 if lo <= 0 <= hi else max(math.cos(lo), math.cos(hi))
    x1 = R*cmax*math.sin(dlam)
    x2 = R*(math.sin(dphi)+cmax*abs(math.sin(phi0))*(1-math.cos(dlam)))
    if x1 > WD*TANU+1e-12 or x2 > WD*TANV+1e-12:       # depth >= WD on a convex sphere
        return False
    cth = math.cos(dphi)-cmax*math.cos(phi0)*(1-math.cos(dlam))
    th = math.acos(max(-1.0, min(1.0, cth)))
    D = R+WD
    cosa = (D*math.cos(th)-R)/math.sqrt(R*R+D*D-2*R*D*math.cos(th))
    if cosa <= 1e-9 or (inc is not None and cosa < math.cos(math.radians(inc))-1e-12):
        return False
    if dof is not None and R*(1-math.cos(th)) > dof+1e-12:
        return False
    return True


# ================================================================================================ F along a row
class Feas:
    def __init__(self, W):
        self.W = W
        self.n_eval = 0

    def eval(self, face, Q, row_axis):
        """Q (n,2) unrolled points on one row centre line; row_axis 0/1 = which unrolled tangent is the row axis, or a
        2-vector (plane orientation). -> ok (n,), roll k (n,), q (n,6) for the first feasible roll."""
        S, N, T0, T1 = face.world(Q)
        if isinstance(row_axis, int):
            X = T0 if row_axis == 0 else T1
        else:
            X = row_axis[0]*T0+row_axis[1]*T1
        n = len(S)
        ok = np.zeros(n, bool); roll = np.full(n, -1); qq = np.full((n, 6), np.nan)
        if n == 0:
            return ok, roll, qq
        cams = S+WD*N
        z = -N
        x = X-(X*z).sum(1, keepdims=True)*z; x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = np.cross(z, x)
        F0 = np.stack([x, y, z], 2)
        occ = self.W.obj._blocked(self.W.to_obj(cams), self.W.to_obj(S))
        for k in range(4):
            todo = np.flatnonzero(~ok & ~occ)
            if not len(todo):
                break
            rows, own, lab = RB.solve(cams[todo], F0[todo]@BM.Rz(90*k), branches=True)
            keep = ((lab & 4) == 0) & RB.in_limits(rows)
            rows, own = rows[keep], own[keep]
            if len(rows):
                cf = BM.collision_free(rows, self.W.obj, self.W.R0, self.W.p0, self.W.boxes)
                rows, own = rows[cf], own[cf]
            self.n_eval += int(keep.sum())
            for r_, o_ in zip(rows, own):
                i = todo[o_]
                if not ok[i]:
                    ok[i] = True; roll[i] = k; qq[i] = r_
        return ok, roll, qq


def exact_reach(face, line, t_lo, t_hi):
    """Plane rows only: the wrist point moves on a line, so |p5-S| <= R5 and |p5_xy| >= d4 are quadratics in t.
    -> list of t intervals where both hold (exact)."""
    (P0, _, _, _), (P1, _, _, _) = face.world(line(np.array([0.0]))), face.world(line(np.array([1.0])))
    n = face.world(line(np.array([0.0])))[1][0]
    p0 = P0[0]+OFF5*n; d = P1[0]-P0[0]
    # ball: |p0 + t d - S|^2 <= R5^2
    w = p0-S_SH
    A, B, C = d@d, 2*w@d, w@w-R5*R5
    disc = B*B-4*A*C
    if disc < 0:
        return []
    r1, r2 = (-B-math.sqrt(disc))/(2*A), (-B+math.sqrt(disc))/(2*A)
    ivs = [(max(t_lo, r1), min(t_hi, r2))]
    # cylinder: (p0x + t dx)^2 + (p0y + t dy)^2 >= d4^2  -> remove the inner interval
    A2, B2, C2 = d[0]**2+d[1]**2, 2*(p0[0]*d[0]+p0[1]*d[1]), p0[0]**2+p0[1]**2-RB.d4**2
    out = []
    if A2 > 1e-15:
        disc2 = B2*B2-4*A2*C2
        if disc2 > 0:
            s1, s2 = (-B2-math.sqrt(disc2))/(2*A2), (-B2+math.sqrt(disc2))/(2*A2)
            for lo, hi in ivs:
                for a, b in ((lo, min(hi, s1)), (max(lo, s2), hi)):
                    if b > a:
                        out.append((a, b))
            return out
    elif C2 < 0:
        return []
    return [(a, b) for a, b in ivs if b > a]


def f_intervals(feas, face, line, row_axis, t_lo, t_hi, step, exact=None):
    """Allowed centre intervals on [t_lo, t_hi]: scan + bisection. Returns (intervals, evaluator)."""
    spans = exact if exact is not None else [(t_lo, t_hi)]
    ivs = []
    for lo, hi in spans:
        if hi <= lo:
            continue
        m = max(2, int(math.ceil((hi-lo)/step))+1)
        t = np.linspace(lo, hi, m)
        ok, _, _ = feas.eval(face, line(t), row_axis)
        # bisection on every transition to BIS (in the same units as t)
        tol = BIS if face.type != 'sphere' else BIS/(face.r/1000.)
        L, Rr = t[:-1][ok[:-1] != ok[1:]], t[1:][ok[:-1] != ok[1:]]
        okL = ok[:-1][ok[:-1] != ok[1:]]
        while len(L) and np.max(Rr-L) > tol:
            mid = (L+Rr)/2
            om, _, _ = feas.eval(face, line(mid), row_axis)
            same = om == okL
            L = np.where(same, mid, L); Rr = np.where(same, Rr, mid)
        # assemble intervals of consecutive ok grid points, extended to the bisected boundaries
        i = 0
        idx_tr = {}
        k = 0
        for j in range(m-1):
            if ok[j] != ok[j+1]:
                idx_tr[j] = (L[k], Rr[k], okL[k]); k += 1
        while i < m:
            if not ok[i]:
                i += 1; continue
            j = i
            while j+1 < m and ok[j+1]:
                j += 1
            a = t[i] if i == 0 or (i-1) not in idx_tr else idx_tr[i-1][1]
            b = t[j] if j == m-1 or j not in idx_tr else idx_tr[j][0]
            ivs.append((a, b))
            i = j+1
    return ivs


def greedy(targets, allowed, a):
    """targets: sorted disjoint [l, r]; allowed: list of [c0, c1] centre intervals; footprint half width a.
    -> centres, uncovered [l, r] pieces (exact optimum count for the covered part)."""
    allowed = sorted(allowed)
    centres, unc = [], []
    for l, r in targets:
        p = l
        while p <= r+1e-12:
            # furthest-right allowed centre c with c - a <= p (covers p) and c + a >= p
            best = None
            for c0, c1 in allowed:
                lo, hi = max(c0, p-a), min(c1, p+a)
                if hi >= lo:
                    best = hi if best is None else max(best, hi)
            if best is None:
                nxt = [c0-a for c0, c1 in allowed if c0-a > p]
                q = min([r+1e-9]+[x for x in nxt if x <= r])
                unc.append((p, min(q, r)))
                if q > r:
                    break
                p = q
                continue
            centres.append(best)
            p = best+a+1e-12
    return centres, unc


def free_count(targets, a):
    """row-wise 1D optimum with free centres (greedy)."""
    n, cover = 0, -np.inf
    for l, r in targets:
        while cover < r-1e-12:
            p = max(l, cover)
            n += 1; cover = p+2*a
    return n


def projections(g):
    out = []
    geoms = g.geoms if hasattr(g, 'geoms') else [g]
    for p in geoms:
        if p.geom_type == 'Polygon' and p.area > 1e-14:
            x0, _, x1, _ = p.bounds
            out.append([x0, x1])
    out.sort()
    merged = []
    for l, r in out:
        if merged and l <= merged[-1][1]+1e-12:
            merged[-1][1] = max(merged[-1][1], r)
        else:
            merged.append([l, r])
    return merged


# ================================================================================================ plan one face
def plan_face(face, feas, setting, log):
    S = SETTINGS[setting]
    target = face.target
    if target.is_empty:
        return None
    options = []                                       # (label, rotation (2x2) or None, row_axis, a, b, band_fn)
    if face.type == 'plane':
        a = b = WD*TANU-MARGIN_POS
        angs = sorted({round(math.degrees(t) % 90, 1) % 90 for t in face.straight} | {0.0})
        for ang in angs:
            Rm = rot2(math.radians(ang))
            options.append(dict(label=f'rot {ang:.1f}', rot=Rm, axis=Rm[:, 0], a=a, b=b))
    elif face.type == 'cylinder':
        R = face.r/1000.
        ok = lambda aa, bb: cyl_ok(R, face.convex, aa, bb, S['inc'], S['dof'])
        a_s, b_z = best_rect(ok, R*math.pi/2*0.999, 0.2)
        face.foot[setting] = (a_s, b_z)
        options.append(dict(label='rows along circumference', rot=np.eye(2), axis=0, a=a_s, b=b_z))
        options.append(dict(label='rows along axis', rot=rot2(math.pi/2), axis=1, a=b_z, b=a_s))
    else:
        R = face.r/1000.
        # band half height dphi chosen at the chart equator, then the per-band dlam
        best = (0, 0, 0)
        for dphi in np.linspace(1e-4, 0.12, 400):
            if not sph_ok(R, dphi, 1e-7, 0.0, S['inc'], S['dof']):
                break
            lo, hi = 1e-7, 0.5
            for _ in range(50):
                mid = (lo+hi)/2
                lo, hi = (mid, hi) if sph_ok(R, dphi, mid, 0.0, S['inc'], S['dof']) else (lo, mid)
            val = (dphi-MARGIN_POS/R)*(lo-MARGIN_POS/R)
            if val > best[0]:
                best = (val, dphi, lo)
        face.foot[setting] = (best[2]*R-MARGIN_POS, best[1]*R-MARGIN_POS)
        options.append(dict(label='rows along chart latitude', rot=np.eye(2), axis=0, a=None, b=best[1]-MARGIN_POS/R,
                            dphi_raw=best[1]))
    results = []
    for opt in options:
        Rm = opt['rot']
        dom = shapely.affinity.affine_transform(target, [Rm[0, 0], Rm[1, 0], Rm[0, 1], Rm[1, 1], 0, 0])  # R^T x
        x0, y0, x1, y1 = dom.bounds
        H = 2*opt['b']
        if OFFSET_RULE == 'aabb':
            # AABB rule: the fewest bands that can cover the domain's extent, n = ceil(h/H); the slack s = n H - h is
            # placed at the bottom, split evenly, or at the top (start = y0 - off). Every candidate uses n bands.
            n_min = max(1, math.ceil((y1-y0)/H-1e-9))
            s = n_min*H-(y1-y0)
            offs = sorted(set(round(o, 9) for o in (0.0, s/2, s)))
            starts = [y0-o for o in offs]
        else:
            Vr = face.vertices@Rm
            offs = sorted({0.0} | {float((v-y0) % H) for v in Vr[:, 1]} | {float((y1-y0) % H)})
            offs = sorted(set(round(o, 7) for o in offs))
            starts = [y0+o-H if o > 1e-12 else y0 for o in offs]
        for off, start in zip(offs, starts):
            bands = []
            yb = start
            while yb < y1-1e-12:
                bands.append((yb, yb+H)); yb += H
            rows_out, total, total_free, unc_area = [], 0, 0, 0.0
            for (ya, yb) in bands:
                piece = dom.intersection(box(x0-1, ya, x1+1, yb))
                T = projections(piece)
                if not T:
                    continue
                yc = (ya+yb)/2
                if face.type == 'sphere':
                    phi0 = yc
                    lo_, hi_ = 1e-7, 1.5
                    dphi = opt['dphi_raw']
                    for _ in range(50):
                        mid = (lo_+hi_)/2
                        lo_, hi_ = (mid, hi_) if sph_ok(face.r/1000., dphi, mid, phi0, S['inc'], S['dof']) else (lo_, mid)
                    cmin = min(math.cos(phi0-dphi), math.cos(phi0+dphi))
                    a = lo_-MARGIN_POS/(face.r/1000.*cmin)
                else:
                    a = opt['a']
                line = lambda t, _yc=yc, _R=Rm: (np.c_[t, np.full(len(t), _yc)])@_R.T
                tl, th = T[0][0]-a, T[-1][1]+a
                exact = None
                if face.type == 'plane':
                    # t parametrises the row: unrolled point = R @ (t, yc); line(0), line(1) -> direction
                    exact = exact_reach(face, line, tl, th)
                step = SCAN if face.type != 'sphere' else SCAN/(face.r/1000.*math.cos(phi0))
                allowed = f_intervals(feas, face, line, opt['axis'], tl, th, step, exact)
                cs, unc = greedy(T, allowed, a)
                nf = free_count(T, a)
                ua = 0.0
                for l, r in unc:
                    ua += face.area_of(piece.intersection(box(l, ya, r, yb)))
                rows_out.append(dict(y=(ya, yb), targets=T, allowed=allowed, centres=cs, uncovered=unc, a=a,
                                     unc_area=ua, free=nf))
                total += len(cs); total_free += nf; unc_area += ua
            results.append(dict(option=opt['label'], rot=Rm.tolist(), axis=opt['axis'] if isinstance(opt['axis'], int)
                                else list(map(float, opt['axis'])), off=off, H=H, rows=rows_out, n=total,
                                n_free=total_free, unc_area=unc_area))
    best = min(results, key=lambda r: (r['unc_area'] > 1e-6, r['n'], r['unc_area'], r['off']))
    best['n_candidates'] = len(results)
    best['all'] = [(r['option'], round(r['off'], 5), r['n'], r['n_free'], r['unc_area']) for r in results]
    return best


# ================================================================================================ views
def realise(face, plan, feas):
    """chosen centres -> view records (world aim, normal, camera frame with roll, IK row)."""
    Rm = np.array(plan['rot'])
    axis = plan['axis']
    axis = axis if isinstance(axis, int) else np.array(axis)
    out = []
    for row in plan['rows']:
        yc = (row['y'][0]+row['y'][1])/2
        if not row['centres']:
            continue
        t = np.array(row['centres'])
        Q = np.c_[t, np.full(len(t), yc)]@Rm.T
        ok, roll, q = feas.eval(face, Q, axis)
        S, N, T0, T1 = face.world(Q)
        X = T0 if isinstance(axis, int) and axis == 0 else (T1 if isinstance(axis, int) else axis[0]*T0+axis[1]*T1)
        for i in range(len(t)):
            z = -N[i]; x = X[i]-np.dot(X[i], z)*z; x /= np.linalg.norm(x); y = np.cross(z, x)
            F = np.stack([x, y, z], 1)@BM.Rz(90*max(roll[i], 0))
            out.append(dict(face=face.id, t=float(t[i]), yc=float(yc), aim=S[i].tolist(), normal=N[i].tolist(),
                            camera=(S[i]+WD*N[i]).tolist(), frame=F.tolist(), roll_k=int(roll[i]),
                            feasible=bool(ok[i]), q=q[i].tolist(), a=row['a'], b=(row['y'][1]-row['y'][0])/2))
    return out


# ================================================================================================ verification
def dense_points(face, h=0.001):
    g = face.target
    if g.is_empty:
        return np.zeros((0, 2)), np.zeros(0)
    x0, y0, x1, y1 = g.bounds
    if face.type == 'sphere':
        R = face.r/1000.
        hy = h/R
        ys = np.arange(y0+hy/2, y1, hy)
        pts, w = [], []
        for yy in ys:
            hx = h/(R*math.cos(yy))
            xs = np.arange(x0+hx/2, x1, hx)
            pts.append(np.c_[xs, np.full(len(xs), yy)]); w.append(np.full(len(xs), h*h))
        P = np.concatenate(pts); Wt = np.concatenate(w)
    else:
        xs = np.arange(x0+h/2, x1, h); ys = np.arange(y0+h/2, y1, h)
        X, Y = np.meshgrid(xs, ys); P = np.c_[X.ravel(), Y.ravel()]; Wt = np.full(len(P), h*h)
    inside = shapely.contains_xy(g, P[:, 0], P[:, 1])
    return P[inside], Wt[inside]


def verify(faces, views, W, setting):
    S = SETTINGS[setting]
    allP, allN, allW, allF = [], [], [], []
    for f in faces:
        Q, wt = dense_points(f)
        if not len(Q):
            continue
        P, N, _, _ = f.world(Q)
        allP.append(P); allN.append(N); allW.append(wt); allF.append(np.full(len(P), f.id))
    P, N, Wt, Fid = map(np.concatenate, (allP, allN, allW, allF))
    down = (-N[:, 2]) >= DOWN_COS
    cams_ideal = P+WD*N
    occl_ideal = W.obj._blocked(W.to_obj(cams_ideal), W.to_obj(P))
    insp = ~down & ~occl_ideal
    C = np.array([v['camera'] for v in views]); Fr = np.array([v['frame'] for v in views])
    feas_ok = np.array([v['feasible'] for v in views])
    covered = np.zeros(len(P), bool)
    tree = cKDTree(np.array([v['aim'] for v in views]))
    lists = tree.query_ball_point(P, 0.08)
    vi = np.concatenate([np.asarray(l, int) for l in lists]); pi = np.repeat(np.arange(len(P)), [len(l) for l in lists])
    keep = feas_ok[vi]
    vi, pi = vi[keep], pi[keep]
    w = P[pi]-C[vi]
    loc = np.einsum('ni,nij->nj', w, Fr[vi])           # camera frame coordinates (x, y, z=depth)
    depth = loc[:, 2]
    dist = np.linalg.norm(w, axis=1)
    cosa = -(w*N[pi]).sum(1)/dist
    g = (depth > 0) & (np.abs(loc[:, 0]) <= depth*TANU+1e-9) & (np.abs(loc[:, 1]) <= depth*TANV+1e-9) & (cosa > 1e-9)
    if S['inc'] is not None:
        g &= cosa >= math.cos(math.radians(S['inc']))-1e-9
    if S['dof'] is not None:
        g &= np.abs(depth-WD) <= S['dof']+1e-9
    vi, pi = vi[g], pi[g]
    # occlusion: per point, test its candidate views one at a time until one is unblocked
    order = np.argsort(pi, kind='stable')
    vi, pi = vi[order], pi[order]
    if len(pi):
        starts = np.flatnonzero(np.r_[True, pi[1:] != pi[:-1]])
        ends = np.r_[starts[1:], len(pi)]
        ptr = starts.copy()
        act = np.ones(len(starts), bool)
        while act.any():
            sel = ptr[act]
            blk = W.obj._blocked(W.to_obj(C[vi[sel]]), W.to_obj(P[pi[sel]]))
            covered[pi[sel][~blk]] = True
            ptr[act] += 1
            act &= ~covered[pi[starts]] & (ptr < ends)
    tot = Wt[insp].sum()
    res = dict(points=int(len(P)), inspectable_cm2=float(tot*1e4), down_cm2=float(Wt[down].sum()*1e4),
               ideal_occluded_cm2=float(Wt[~down & occl_ideal].sum()*1e4),
               coverage=float(Wt[insp & covered].sum()/tot), uncovered_cm2=float(Wt[insp & ~covered].sum()*1e4),
               per_face={int(f): dict(cov=float(Wt[insp & covered & (Fid == f)].sum()/max(Wt[insp & (Fid == f)].sum(), 1e-30)),
                                      unc_cm2=float(Wt[insp & ~covered & (Fid == f)].sum()*1e4))
                         for f in np.unique(Fid)})
    return res, dict(P=P, covered=covered, insp=insp, fid=Fid)


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cad', default=str(_setup.DATA/'cad_faces.json'))
    ap.add_argument('--out', default=str(ROOT/'output/inspection_probe/eq_extract_20261209'))
    ap.add_argument('--settings', nargs='*', default=['A', 'B'])
    ap.add_argument('--offset-rule', choices=['aabb', 'vertex'], default='aabb')
    a = ap.parse_args()
    global OFFSET_RULE
    OFFSET_RULE = a.offset_rule
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out/'eq_extract.log', 'a')

    def log(*s):
        msg = ' '.join(str(x) for x in s); print(msg, flush=True); logf.write(msg+'\n'); logf.flush()
    t0 = time.perf_counter()
    cad = json.load(open(a.cad))
    W = World(cad)
    log(f'=== eq_extract {time.strftime("%Y-%m-%d %H:%M:%S")} | curved_structure, WD {WD*1000:.0f} mm, FOV '
        f'{FW*1000:.0f}x{FH*1000:.0f} mm, positioning margin {MARGIN_POS*1000:.0f} mm/side, F scan {SCAN*1000:.1f} mm '
        f'+ bisection {BIS*1000:.1f} mm, collision margin {BM.MARGIN*1000:.0f} mm, band start rule {OFFSET_RULE}')
    log(f'CAD -> object: x_obj = R_CO x_cad/1000 + t, R_CO = {R_CO.tolist()}, t = {np.round(W.t_co, 6).tolist()} m; '
        f'CAD triangulation vertices -> mesh surface: mean {W.align_mean*1000:.3f} mm, max {W.align_max*1000:.3f} mm; '
        f'placement p {np.round(W.p0, 4).tolist()}, yaw {BM.yaw_of(W.R0):.2f} deg; edge polylines: deflection '
        f'{cad["deflection_mm"]} mm, pcurve vs 3D max {cad["pcurve_vs_3d_max_err_mm"]:.1e} mm')
    faces = []
    for rec in cad['faces']:
        f = Face(rec, W)
        f.foot = {}
        # target: drop downward-facing parts (planes: whole face; curved faces: checked on the boundary + middle)
        if f.type == 'plane':
            nz = f.world(np.array([[0, 0.]]))[1][0, 2]
            f.target = f.domain if -nz < DOWN_COS else Polygon()
        elif f.type == 'cylinder':
            u = np.linspace(rec['uv_bounds'][0], rec['uv_bounds'][1], 2)
            Ax = f.W.vec((1 if f.convex else -1)*f.X)[2]; Ay = f.W.vec((1 if f.convex else -1)*f.Y)[2]
            # n_z(u) = Ax cos u + Ay sin u ; keep n_z > -DOWN_COS  (exact: an angle set)
            amp, ph = math.hypot(Ax, Ay), math.atan2(Ay, Ax)
            if amp <= DOWN_COS:
                f.target = f.domain
            else:
                # n_z <= -DOWN_COS  <=>  cos(u - ph) <= -DOWN_COS/amp
                w = math.acos(-DOWN_COS/amp)
                bad = []
                for k in range(-2, 3):
                    lo, hi = ph+w+2*math.pi*k, ph+2*math.pi-w+2*math.pi*k
                    bad.append(box(lo*f.r/1000., -10, hi*f.r/1000., 10))
                f.target = f.domain.difference(unary_union(bad))
        else:
            P = np.concatenate([np.array(e['xyz']) for w_ in rec['wires'] for e in w_])
            nz = f.W.vec((P-f.O)/f.r*(1 if f.convex else -1))[:, 2]
            nzm = f.world(np.array([[0, 0.]]))[1][0, 2]
            f.target = f.domain          # n_z on the boundary and middle is logged; the verification counts down points
            f.nz_min = float(min(nz.min(), nzm))
        f.area_target = f.area_of(f.target)
        faces.append(f)
        extra = ''
        if f.type == 'cylinder':
            extra = f'R {f.r:.0f} mm {"convex" if f.convex else "concave"}'
        if f.type == 'sphere':
            extra = (f'R {f.r:.0f} mm {"convex" if f.convex else "concave"}, chart max |lat| '
                     f'{math.degrees(f.chart_maxlat):.1f} deg, n_z min on boundary {f.nz_min:.3f}')
        log(f'  face {f.id:2d} {f.type:8s} {extra:45s} CAD area {rec["area_mm2"]/100:7.2f} cm2 | unrolled domain '
            f'{f.area_of(f.domain)*1e4:7.2f} cm2 | target {f.area_target*1e4:7.2f} cm2 | n_mid world '
            f'{np.round(f.world(np.array([[0, 0.]]))[1][0], 3).tolist() if f.type != "sphere" else ""}')
    feas = Feas(W)
    summary = {}
    for st in a.settings:
        t1 = time.perf_counter()
        log(f'\n## setting {st}: incidence limit {SETTINGS[st]["inc"]}, DOF {SETTINGS[st]["dof"]}')
        plans, views = {}, []
        rows_tab = []
        for f in faces:
            if f.area_target <= 1e-9:
                continue
            pl = plan_face(f, feas, st, log)
            plans[f.id] = pl
            vs = realise(f, pl, feas)
            views.extend(vs)
            foot = (WD*TANU-MARGIN_POS, WD*TANV-MARGIN_POS) if f.type == 'plane' else f.foot[st]
            fa = 4*foot[0]*foot[1]
            lb = f.area_target/fa
            nbad = sum(not v['feasible'] for v in vs)
            rows_tab.append((f.id, f.type, foot, f.area_target, pl['n'], lb, pl['n_free'], pl['unc_area'],
                             pl['option'], pl['off'], len(pl['rows']), pl['n_candidates'], nbad))
            log(f'  face {f.id:2d} {f.type:8s} footprint {2*foot[0]*1000:5.1f} x {2*foot[1]*1000:5.1f} mm | '
                f'views {pl["n"]:3d} | area bound {lb:5.2f} | row bound (free centres) {pl["n_free"]:3d} | '
                f'not coverable by front normal views {pl["unc_area"]*1e4:6.2f} cm2 | {pl["option"]}, offset '
                f'{pl["off"]*1000 if f.type != "sphere" else pl["off"]:.3f}, {len(pl["rows"])} rows, '
                f'{pl["n_candidates"]} candidates' + (f' | {nbad} chosen centres infeasible on re-check!' if nbad else ''))
        n_tot = sum(r[4] for r in rows_tab)
        lb_tot = sum(r[5] for r in rows_tab)
        free_tot = sum(r[6] for r in rows_tab)
        unc_tot = sum(r[7] for r in rows_tab)
        log(f'  total views {n_tot} | area lower bound {lb_tot:.1f} (ceil per face '
            f'{sum(math.ceil(r[5]-1e-9) for r in rows_tab)}) | row bound with free centres {free_tot} | not coverable '
            f'by front normal views {unc_tot*1e4:.2f} cm2 | planning {time.perf_counter()-t1:.0f}s, IK+collision '
            f'evaluations so far {feas.n_eval}')
        t2 = time.perf_counter()
        ver, dense = verify(faces, views, W, st)
        log(f'  verification ({ver["points"]} points, 1 mm): inspectable {ver["inspectable_cm2"]:.1f} cm2 (dropped: '
            f'down-facing {ver["down_cm2"]:.1f}, ideal view occluded {ver["ideal_occluded_cm2"]:.1f}) | coverage '
            f'{ver["coverage"]*100:.2f}% | uncovered {ver["uncovered_cm2"]:.2f} cm2 | {time.perf_counter()-t2:.0f}s')
        log('    per face coverage: ' + ', '.join(f'{k}: {v["cov"]*100:.1f}%' + (f' ({v["unc_cm2"]:.2f} cm2)' if v['unc_cm2'] > 0.005 else '')
                                           for k, v in ver['per_face'].items()))
        # save
        np.savez(out/f'views_{st}.npz', aim=np.array([v['aim'] for v in views]), normal=np.array([v['normal'] for v in views]),
                 camera=np.array([v['camera'] for v in views]), frame=np.array([v['frame'] for v in views]),
                 face=np.array([v['face'] for v in views]), q=np.array([v['q'] for v in views]),
                 roll_k=np.array([v['roll_k'] for v in views]), half_w=np.array([[v['a'], v['b']] for v in views]))
        json.dump(dict(setting=st, limits=SETTINGS[st], views=views,
                       plans={k: dict(option=p['option'], rot=p['rot'], off=p['off'], H=p['H'], n=p['n'],
                                      n_free=p['n_free'], unc_area=p['unc_area'], all=p['all'],
                                      rows=[dict(y=r['y'], targets=r['targets'], allowed=r['allowed'],
                                                 centres=r['centres'], uncovered=r['uncovered'], a=r['a'])
                                            for r in p['rows']]) for k, p in plans.items()},
                       faces={f.id: dict(type=f.type, domain=shapely.geometry.mapping(f.target), foot=f.foot.get(st),
                                         vertices=f.vertices.tolist()) for f in faces},
                       verification=ver), open(out/f'plan_{st}.json', 'w'))
        np.savez(out/f'verify_{st}.npz', **dense)
        with open(out/f'faces_{st}.md', 'w') as fh:
            fh.write('| face | type | footprint (mm) | target cm2 | views | area bound | row bound (free) | '
                     'not coverable cm2 | option | rows | coverage (verify) |\n|---|---|---|---|---|---|---|---|---|---|---|\n')
            for r in rows_tab:
                fh.write(f'| {r[0]} | {r[1]} | {2*r[2][0]*1000:.1f} x {2*r[2][1]*1000:.1f} | {r[3]*1e4:.2f} | {r[4]} | '
                         f'{r[5]:.2f} | {r[6]} | {r[7]*1e4:.2f} | {r[8]} | {r[10]} | '
                         f'{ver["per_face"].get(r[0], {}).get("cov", float("nan"))*100:.1f}% |\n')
            fh.write(f'| total | | | {sum(r[3] for r in rows_tab)*1e4:.1f} | {n_tot} | {lb_tot:.1f} | {free_tot} | '
                     f'{unc_tot*1e4:.2f} | | | {ver["coverage"]*100:.2f}% |\n')
        summary[st] = dict(views=n_tot, area_bound=lb_tot, row_bound_free=free_tot, not_coverable_cm2=unc_tot*1e4,
                           coverage=ver['coverage'], uncovered_cm2=ver['uncovered_cm2'],
                           inspectable_cm2=ver['inspectable_cm2'])
    json.dump(summary, open(out/'summary.json', 'w'), indent=1)
    log(f'done in {time.perf_counter()-t0:.0f}s')


if __name__ == '__main__':
    main()
