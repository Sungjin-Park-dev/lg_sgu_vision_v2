#!/usr/bin/env python3
"""Equation-based viewpoint extraction v2 for curved_structure (12/10): G1 face merging + exact F conditions.

Builds on eq_extract.py (v1, per face; AABB band start). What is new:

Part A, face merging
  1. cad_faces.json now carries the shared edges (TopExp.MapShapesAndAncestors) with their CAD tolerance and length.
  2. G1 tests per surface-type pair, analytic, with the edge tolerance as the only tolerance (angles: tol / edge length):
     plane-cylinder (axis parallel to the plane, axis-plane distance = R, edge on the tangency line, normals agree),
     cylinder-cylinder (parallel axes, axis distance R1 + R2 or |R1 - R2|, edge on the tangency line, normals agree),
     plane-plane (coplanar, same side), sphere-plane / sphere-cylinder (tangent sphere). Other pairs: not G1.
  3. Target faces joined through G1 edges. A group whose members are planes parallel to d and cylinders with axes
     parallel to d (an extrusion) is unrolled exactly: (s, d) = (profile arc length, coordinate along d). Other groups
     (the sphere here) stay single faces and are planned as in v1.
  4. Strip: bands stacked along d, rows along the profile (lines and arcs). Band height 2b = the smallest axial
     footprint height over the strip. Per centre c the footprint is [l(c), r(c)] x [-b, b]: l, r are the first points
     (walking left / right along the profile, across segments) where FOV (both axes, axial corner +-(b + margin)),
     facing, incidence or DOF fails, minus the 2 mm margin. Every condition on a line segment is linear or quadratic
     in s, on an arc a single harmonic a0 + a1 cos(phi) + a2 sin(phi) >= 0 (incidence: a quadratic in the harmonic
     x = (C - cam).e(phi)), so l(c) and r(c) are closed form for every c.
  5. Variable-footprint greedy: next reach rho(p) = max r(c) over allowed c with l(c) <= p <= r(c). l and r are
     represented piecewise by Chebyshev proxies (first-kind points, coefficients to 1e-13 m); a piece is cut where the
     binding condition (segment, condition, root branch) changes, located by bisection on that identity to machine
     precision. Non-monotone r: the max over a piece uses the roots of the proxy derivative, not a scan.
     A band that covers the whole ring is a circular problem: greedy from s = 0 gives k0 in {opt, opt + 1}; k0 - 1 is
     tested exactly by the max of D(p) = rho^(k0-1)(p) - p over one footprint (p in (0, rho(0)]), D also piecewise
     Chebyshev with cuts where any step's argmax type changes.

Part B, exact F conditions (front shoulder branch; normal views, rolls k*90)
  - wrist point p5 = aim + OFF5 n (the model's camera-flange offset is axial to 4e-11 m, below the CAD tolerance).
  - inner cylinder |p5_xy| >= d4 (theta1 exists). shell: p4 = p5 - d5 w, w = +-unit(z1 x z6) (sign = wrist branch),
    z1 = J2 axis of the front-branch theta1, |p4 - S|^2 in [d4^2 + (|a2|-|a3|)^2, d4^2 + (|a2|+|a3|)^2].
    F_IK = cylinder and (shell w+ or shell w-). theta5 always exists once theta1 does (cos theta5 = z6 . lateral unit,
    never beyond 1); joint limits never bind (UR20 limits +-2pi, elbow +-pi, solutions wrapped to (-pi, pi]).
    Strip rows (horizontal, n horizontal): z1, z6 horizontal, so w = +-e_z exactly and F_IK is r5^2 in a fixed set:
    quadratic in s on lines, one harmonic (acos) on arcs. Sphere rows: radicals cleared -> trigonometric polynomials
    (degree 2 / 20 / 12), coefficients by FFT, roots by the companion matrix of z = e^(i lambda), Newton-polished;
    spurious roots of the squaring removed by testing the exact predicate between consecutive roots.
  - centre-ray occlusion (camera -> aim, hits closer than 1 mm to the aim ignored, as branch_map_probe._blocked), against
    every triangle of the object mesh: strip rows sweep a horizontal plane (triangle cut by z = z_row -> segments;
    lines: linear clip, arcs: radius band = quadratic, polar angle monotone); sphere rows sweep a cone from the sphere
    centre (5 harmonic inequalities per triangle). Closed form.
  - collision: NOT exact. Scan (2 mm) + bisection (0.5 mm), sphere model, as v1, inside the exact F_IK and occlusion set.
  - after planning: exact footprint shadow on planar parts (occluder triangles projected from the camera onto the face
    plane, clipped by the footprint polygon). The full-footprint shadow inside F is future work.
"""
import os, sys, math, time, json, argparse
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
import shapely
from shapely.geometry import Polygon, box, MultiPolygon, LineString
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import eq_extract as V1                               # noqa: E402  (World, Face, footprints, verify, v1 helpers)
from eq_extract import BM, RB, WD, TANU, TANV, MARGIN_POS, SCAN, BIS, OFF5, SETTINGS, DOWN_COS   # noqa: E402

ROOT = V1.ROOT
D1, D4, D5 = RB.d1, RB.d4, RB.d5
SH_LO = D4**2+(abs(RB.a2)-abs(RB.a3))**2
SH_HI = D4**2+(abs(RB.a2)+abs(RB.a3))**2
OCC_TOL = BM.OCC_TOL
TWO_PI = 2*math.pi
CHEB_TOL = 1e-13                                      # Chebyshev coefficient tail (m)
CAP = 0.30                                            # longest footprint half extent searched along the profile (m)


# ================================================================================================ intervals
def iv_norm(ivs, eps=0.0):
    ivs = sorted([list(x) for x in ivs if x[1] > x[0]+eps])
    out = []
    for a, b in ivs:
        if out and a <= out[-1][1]+eps:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def iv_inter(A, B):
    out, i, j = [], 0, 0
    A, B = iv_norm(A), iv_norm(B)
    while i < len(A) and j < len(B):
        lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if hi > lo:
            out.append([lo, hi])
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return out


def iv_minus(A, B):
    out = []
    for a, b in iv_norm(A):
        cur = [[a, b]]
        for c, d in iv_norm(B):
            nxt = []
            for x, y in cur:
                if d <= x or c >= y:
                    nxt.append([x, y]); continue
                if c > x:
                    nxt.append([x, c])
                if d < y:
                    nxt.append([d, y])
            cur = nxt
        out.extend(cur)
    return iv_norm(out)


def iv_len(A):
    return float(sum(b-a for a, b in A))


# ================================================================================================ closed-form primitives
def harm_good(a0, a1, a2, lo, hi):
    """{x in [lo, hi] : a0 + a1 cos x + a2 sin x >= 0} as tagged intervals [(x0, x1, tag0, tag1)] (closed form)."""
    rho = math.hypot(a1, a2)
    if rho <= 1e-300:
        return [(lo, hi, 'seg', 'seg')] if a0 >= 0 else []
    k = -a0/rho
    if k <= -1:
        return [(lo, hi, 'seg', 'seg')]
    if k > 1:
        return []
    ph = math.atan2(a2, a1); w = math.acos(k)
    out = []
    m0 = math.floor((lo-(ph+w))/TWO_PI)
    for m in range(m0, m0+4):
        x0, x1 = ph-w+TWO_PI*m, ph+w+TWO_PI*m
        a, b = max(x0, lo), min(x1, hi)
        if b >= a:
            out.append((a, b, '-' if a > lo else 'seg', '+' if b < hi else 'seg'))
    return out


def quad_good(A, B, C, lo, hi, concave_ok=True):
    """{x in [lo, hi] : A x^2 + B x + C >= 0}, closed form (stable roots)."""
    if abs(A) < 1e-300:
        if abs(B) < 1e-300:
            return [(lo, hi, 'seg', 'seg')] if C >= 0 else []
        r = -C/B
        if B > 0:
            return [(max(lo, r), hi, 'q' if r > lo else 'seg', 'seg')] if r <= hi else []
        return [(lo, min(hi, r), 'seg', 'q' if r < hi else 'seg')] if r >= lo else []
    disc = B*B-4*A*C
    if disc < 0:
        return [(lo, hi, 'seg', 'seg')] if A > 0 else []
    sq = math.sqrt(disc)
    q = -0.5*(B+math.copysign(sq, B))
    r1, r2 = (q/A, C/q) if q != 0 else (-B/(2*A), -B/(2*A))
    r1, r2 = min(r1, r2), max(r1, r2)
    if A < 0:                                         # good between the roots
        a, b = max(lo, r1), min(hi, r2)
        return [(a, b, 'q1' if a > lo else 'seg', 'q2' if b < hi else 'seg')] if b >= a else []
    out = []
    if r1 >= lo:
        out.append((lo, min(hi, r1), 'seg', 'q1' if r1 < hi else 'seg'))
    if r2 <= hi:
        out.append((max(lo, r2), hi, 'q2' if r2 > lo else 'seg', 'seg'))
    return [x for x in out if x[1] >= x[0]]


def tag_inter(A, B, na, nb):
    """intersection of two tagged interval lists; tags carry the condition name."""
    out = []
    for a in A:
        for b in B:
            lo, tl = (a[0], (na, a[2])) if a[0] >= b[0] else (b[0], (nb, b[2]))
            hi, th = (a[1], (na, a[3])) if a[1] <= b[1] else (b[1], (nb, b[3]))
            if hi >= lo:
                out.append((lo, hi, tl, th))
    return out


def tag_inter_list(named):
    """named: [(name, tagged intervals)] -> tagged intersection, tags (cond, branch)."""
    cur = None
    for name, A in named:
        A2 = [(a, b, (name, ta), (name, tb)) for a, b, ta, tb in A]
        if cur is None:
            cur = A2
            continue
        out = []
        for a in cur:
            for b in A2:
                lo, tl = (a[0], a[2]) if a[0] >= b[0] else (b[0], b[2])
                hi, th = (a[1], a[3]) if a[1] <= b[1] else (b[1], b[3])
                if hi >= lo:
                    out.append((lo, hi, tl, th))
        cur = out
    return sorted(cur or [])


# ================================================================================================ G1 tests
def _plane(f):
    n = f.sign*np.cross(f.X, f.Y); n /= np.linalg.norm(n)
    return f.O, n


def _cyl_normal(f, P):
    d = P-f.O; d = d-np.dot(d, f.Z)*f.Z
    return (1 if f.convex else -1)*d/np.linalg.norm(d)


def g1_test(fa, fb, adj):
    """Analytic G1 test of the shared edge, CAD units (mm). Returns (bool, text)."""
    tol = adj['tol_mm']; ell = max(adj['length_mm'], 1e-9); ang = tol/ell
    pts = np.array(adj['points'])
    ta, tb = fa.type, fb.type
    if ta == 'sphere' or tb == 'sphere':
        s, o = (fa, fb) if ta == 'sphere' else (fb, fa)
        ns = lambda P: (1 if s.convex else -1)*(P-s.O)/np.linalg.norm(P-s.O)
        if o.type == 'plane':
            O, n = _plane(o)
            dist = np.dot(s.O-O, n)
            ok_d = abs(abs(dist)-s.r) <= tol
            agree = all(np.linalg.norm(ns(P)-n) <= ang for P in pts)
            return ok_d and agree, f'sphere-plane: |centre-plane| - R = {abs(dist)-s.r:+.3e} mm, normals agree {agree}'
        if o.type == 'cylinder':
            d = s.O-o.O; off = np.linalg.norm(d-np.dot(d, o.Z)*o.Z)
            agree = all(np.linalg.norm(ns(P)-_cyl_normal(o, P)) <= ang for P in pts)
            ok = off <= tol and abs(s.r-o.r) <= tol and agree
            return ok, f'sphere-cylinder: centre off axis {off:.3e} mm, R diff {s.r-o.r:+.3e} mm, normals agree {agree}'
        return False, 'sphere-sphere: not tested'
    if ta == 'plane' and tb == 'plane':
        Oa, na = _plane(fa); Ob, nb = _plane(fb)
        par = np.linalg.norm(np.cross(na, nb)) <= ang and np.dot(na, nb) > 0
        off = abs(np.dot(Ob-Oa, na))
        return par and off <= tol, f'plane-plane: normal angle {np.linalg.norm(np.cross(na, nb)):.2e}, offset {off:.2e} mm'
    if {ta, tb} == {'plane', 'cylinder'}:
        p, c = (fa, fb) if ta == 'plane' else (fb, fa)
        O, n = _plane(p)
        par = abs(np.dot(c.Z, n))
        dsig = np.dot(c.O-O, n)
        L0 = c.O-dsig*n
        dl = [np.linalg.norm((P-L0)-np.dot(P-L0, c.Z)*c.Z) for P in pts]
        cn = _cyl_normal(c, L0+np.dot(pts[0]-L0, c.Z)*c.Z) if np.linalg.norm(L0-c.O-np.dot(L0-c.O, c.Z)*c.Z) > 0 else n*0
        agree = np.linalg.norm(cn-n) <= ang
        ok = par <= ang and abs(abs(dsig)-c.r) <= tol and max(dl) <= tol and agree
        return ok, (f'plane-cylinder: |axis.n| {par:.1e} (<= {ang:.1e}), |axis-plane| - R {abs(dsig)-c.r:+.2e} mm, '
                    f'edge off tangency line {max(dl):.1e} mm, normals agree {agree}')
    if ta == 'cylinder' and tb == 'cylinder':
        cr = np.linalg.norm(np.cross(fa.Z, fb.Z))
        d = fb.O-fa.O; d = d-np.dot(d, fa.Z)*fa.Z; dist = np.linalg.norm(d)
        ext, inn = abs(dist-(fa.r+fb.r)), abs(dist-abs(fa.r-fb.r))
        agree = all(np.linalg.norm(_cyl_normal(fa, P)-_cyl_normal(fb, P)) <= ang for P in pts)
        ok = cr <= ang and min(ext, inn) <= tol and agree
        return ok, f'cylinder-cylinder: axis angle {cr:.1e}, axis distance - (R1+R2) {ext:.1e}, - |R1-R2| {inn:.1e}, normals agree {agree}'
    return False, f'{ta}-{tb}: not tested'


def groups_of(faces, adjacency, log):
    by = {f.id: f for f in faces}
    tgt = {f.id for f in faces if f.area_target > 1e-9}
    parent = {i: i for i in tgt}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    g1_edges, table = [], []
    for adj in adjacency:
        a, b = adj['faces']
        ok, why = g1_test(by[a], by[b], adj)
        table.append(dict(faces=[a, b], g1=bool(ok), test=why, tol_mm=adj['tol_mm'], length_mm=adj['length_mm']))
        if ok and a in tgt and b in tgt:
            parent[find(a)] = find(b); g1_edges.append((a, b))
    comp = {}
    for i in tgt:
        comp.setdefault(find(i), []).append(i)
    groups = sorted([sorted(v) for v in comp.values()], key=lambda g: (-len(g), g))
    return groups, g1_edges, table


# ================================================================================================ extrusion strip
class Strip:
    """Profile of an extrusion group in world (x, y) (axis d = world z, checked), arc length s from the start of the
    first member. Segments: line (P, t, n) or arc (C, R, phi0, sense, nu)."""

    def __init__(self, members, g1_edges, faces, W):
        by = {f.id: f for f in faces}
        self.W = W
        self.members = members
        # extrusion test and axis
        cyl = [by[i] for i in members if by[i].type == 'cylinder']
        pl = [by[i] for i in members if by[i].type == 'plane']
        assert len(cyl)+len(pl) == len(members), 'extrusion groups hold planes and cylinders only'
        d = cyl[0].Z if cyl else np.cross(_plane(pl[0])[1], _plane(pl[1])[1])
        d = d/np.linalg.norm(d)
        for c in cyl:
            assert np.linalg.norm(np.cross(c.Z, d)) < 1e-9, 'cylinder axes not parallel'
        for p in pl:
            assert abs(np.dot(_plane(p)[1], d)) < 1e-9, 'plane not parallel to the axis'
        dw = W.vec(d)
        self.axis_err = float(min(np.linalg.norm(dw-[0, 0, 1]), np.linalg.norm(dw+[0, 0, 1])))
        assert self.axis_err < 1e-9, 'extrusion axis is not world z'
        # order along the G1 graph
        nb = {i: [] for i in members}
        for a, b in g1_edges:
            if a in nb and b in nb:
                nb[a].append(b); nb[b].append(a)
        assert all(len(v) <= 2 for v in nb.values())
        ends = [i for i in members if len(nb[i]) == 1]
        self.closed = not ends
        start = min(members) if self.closed else min(ends)
        order, prev, cur = [start], None, start
        while True:
            nxt = [j for j in nb[cur] if j != prev and j not in order]
            if not nxt:
                break
            prev, cur = cur, nxt[0]; order.append(cur)
        assert len(order) == len(members)
        self.order = order
        # raw segments (endpoints in world xy)
        raw = []
        for i in order:
            f = by[i]
            if f.type == 'plane':
                O, n = _plane(f)
                n2 = W.vec(n)[:2]; n2 = n2/np.linalg.norm(n2)
                t2 = np.array([-n2[1], n2[0]])
                O2 = W.pt(O)[:2]
                P = np.concatenate([np.array(e['xyz']) for w in f.rec['wires'] for e in w])
                tau = (W.pt(P)[:, :2]-O2)@t2
                raw.append(dict(type='line', face=i, ends=[O2+tau.min()*t2, O2+tau.max()*t2], n=n2))
            else:
                u0, u1 = f.rec['uv_bounds'][:2]
                Pu = lambda u: W.pt(f.O+f.r*(math.cos(u)*f.X+math.sin(u)*f.Y))[:2]
                C2 = W.pt(f.O)[:2]
                a0 = math.atan2(*(Pu(u0)-C2)[::-1]); am = math.atan2(*(Pu((u0+u1)/2)-C2)[::-1])
                sense = 1 if math.sin(am-a0) > 0 else -1          # world angle sense as u increases
                nu = 1 if f.convex else -1
                raw.append(dict(type='arc', face=i, ends=[Pu(u0), Pu(u1)], C=C2, R=f.r/1000., a0=a0, span=u1-u0,
                                sense=sense, nu=nu))
        # orient: end of k == start of k+1
        def flip(r):
            r['ends'] = r['ends'][::-1]
            if r['type'] == 'arc':
                r['a0'] = r['a0']+r['sense']*r['span']; r['sense'] = -r['sense']
        m01 = [np.linalg.norm(raw[0]['ends'][e]-raw[1]['ends'][f_]) for e in (0, 1) for f_ in (0, 1)]
        if int(np.argmin(m01)) // 2 == 0:
            flip(raw[0])
        self.join_err = 0.0
        for k in range(1, len(raw)):
            e = raw[k-1]['ends'][1]
            if np.linalg.norm(raw[k]['ends'][1]-e) < np.linalg.norm(raw[k]['ends'][0]-e):
                flip(raw[k])
            self.join_err = max(self.join_err, float(np.linalg.norm(raw[k]['ends'][0]-e)))
        if self.closed:
            self.join_err = max(self.join_err, float(np.linalg.norm(raw[0]['ends'][0]-raw[-1]['ends'][1])))
        # final segments with s ranges
        self.segs, s = [], 0.0
        for r in raw:
            if r['type'] == 'line':
                P, Q = r['ends']; ln = float(np.linalg.norm(Q-P)); t = (Q-P)/ln
                seg = dict(type='line', face=r['face'], P=P, t=t, n=r['n'], len=ln)
            else:
                ln = r['R']*r['span']
                seg = dict(type='arc', face=r['face'], C=r['C'], R=r['R'], phi0=r['a0'], sense=r['sense'], nu=r['nu'],
                           len=ln)
            seg['s0'], seg['s1'] = s, s+ln
            s += ln
            self.segs.append(seg)
        self.L = s
        self.s0 = np.array([g['s0'] for g in self.segs])
        # side and G1 checks: n = chi * rot(t, -90) on every segment, tangents continuous
        chis, g1 = [], 0.0
        for k, g in enumerate(self.segs):
            for x in (0.0, g['len']/2, g['len']):
                _, t, n = self.local(k, x)
                chis.append(np.sign(n[0]*t[1]-n[1]*t[0]))
            if k+1 < len(self.segs) or self.closed:
                k2 = (k+1) % len(self.segs)
                _, t1, n1 = self.local(k, g['len']); _, t2, n2 = self.local(k2, 0.0)
                g1 = max(g1, float(np.linalg.norm(t1-t2)), float(np.linalg.norm(n1-n2)))
        assert len(set(chis)) == 1, 'normals switch side along the profile'
        self.chi = chis[0]; self.g1_err = g1

    # ---- geometry
    def local(self, k, x):
        g = self.segs[k]
        if g['type'] == 'line':
            return g['P']+x*g['t'], g['t'], g['n']
        ph = g['phi0']+g['sense']*x/g['R']
        e = np.array([math.cos(ph), math.sin(ph)]); ep = np.array([-math.sin(ph), math.cos(ph)])
        return g['C']+g['R']*e, g['sense']*ep, g['nu']*e

    def seg_of(self, s):
        s = s % self.L
        k = int(np.searchsorted(self.s0, s, side='right')-1)
        return max(0, min(k, len(self.segs)-1)), s-self.s0[max(0, min(k, len(self.segs)-1))]

    def at(self, s):
        """arrays of s (any lap) -> P2 (n,2), t (n,2), n (n,2), segment index (n,)."""
        s = np.atleast_1d(np.asarray(s, float))
        P, T, N, K = np.zeros((len(s), 2)), np.zeros((len(s), 2)), np.zeros((len(s), 2)), np.zeros(len(s), int)
        for i, si in enumerate(s):
            k, x = self.seg_of(si)
            P[i], T[i], N[i] = self.local(k, x); K[i] = k
        return P, T, N, K

    def to_s(self, P3, k):
        """world points on member segment k -> (s, d)."""
        g = self.segs[k]
        P2 = P3[:, :2]
        if g['type'] == 'line':
            x = (P2-g['P'])@g['t']
        else:
            a = np.arctan2(P2[:, 1]-g['C'][1], P2[:, 0]-g['C'][0])
            da = np.mod(g['sense']*(a-g['phi0'])+math.pi, TWO_PI)-math.pi
            x = g['R']*da
        return np.c_[g['s0']+x, P3[:, 2]]

    def domain(self, by):
        polys = {}
        for k, g in enumerate(self.segs):
            f = by[g['face']]
            loops = []
            for w in f.rec['wires']:
                pts = []
                for e in w:
                    q = self.to_s(self.W.pt(np.array(e['xyz'])), k)
                    if len(pts) and np.linalg.norm(pts[-1]-q[0]) < 1e-12:
                        q = q[1:]
                    pts.extend(list(q))
                loops.append(Polygon(np.array(pts)).buffer(0))
            loops.sort(key=lambda p: -p.area)
            d = loops[0]
            for h in loops[1:]:
                d = d.difference(h)
            polys[g['face']] = d
        dom = unary_union([p.buffer(1e-9) for p in polys.values()]).buffer(-1e-9)
        return dom, polys

    # ---- 3D on a row
    def world_row(self, s, z):
        P, T, N, K = self.at(s)
        S3 = np.c_[P, np.full(len(P), z)]
        return S3, np.c_[N, np.zeros(len(N))], np.c_[T, np.zeros(len(T))], K


# ================================================================================================ footprint extents
class StripFoot:
    """closed-form footprint extents on the strip for a normal view at centre c (profile coordinate)."""

    def __init__(self, strip, b, inc, dof):
        self.S = strip
        self.B = b+MARGIN_POS                              # axial corner incl. the margin
        self.inc, self.dof = inc, dof
        self.c2 = math.cos(math.radians(inc))**2 if inc is not None else None
        self.n_eval = 0

    def _good(self, k, cam, tc, nc, lo, hi):
        """tagged good intervals of local x in [lo, hi] on segment k for the camera (cam, tc, nc)."""
        g = self.S.segs[k]
        B = self.B
        conds = []
        if g['type'] == 'line':
            w0 = g['P']-cam; t, n = g['t'], g['n']
            al, be = -w0@nc, -(t@nc)                          # depth = al + be x
            u0, u1 = w0@tc, t@tc
            conds.append(('depth', quad_good(0, be, al-B/TANV+1e-12, lo, hi)))
            conds.append(('fov+', quad_good(0, TANU*be-u1, TANU*al-u0, lo, hi)))
            conds.append(('fov-', quad_good(0, TANU*be+u1, TANU*al+u0, lo, hi)))
            fc = -(w0@n)
            conds.append(('facing', [(lo, hi, 'seg', 'seg')] if fc > 1e-12 else []))
            if self.c2 is not None:
                K0 = (w0@n)**2
                conds.append(('inc', quad_good(-self.c2, -2*self.c2*(w0@t), K0-self.c2*(w0@w0+B*B), lo, hi)))
            if self.dof is not None:
                conds.append(('dof+', quad_good(0, -be, self.dof-(al-WD), lo, hi)))
                conds.append(('dof-', quad_good(0, be, self.dof+(al-WD), lo, hi)))
            return tag_inter_list(conds)
        # arc: phi = phi0 + sense*psi, psi = x / R ; harmonic in phi -> in psi
        C, R, ph0, sg, nu = g['C'], g['R'], g['phi0'], g['sense'], g['nu']
        cp, sp = math.cos(ph0), math.sin(ph0)
        D = C-cam

        def H(a0, a1, a2, name):                           # a0 + a1 cos(phi) + a2 sin(phi) >= 0, x in [lo, hi]
            b1 = a1*cp+a2*sp; b2 = sg*(-a1*sp+a2*cp)
            ivs = harm_good(a0, b1, b2, lo/R, hi/R)
            return [(a*R, b*R, ta, tb) for a, b, ta, tb in ivs]
        al = -(D@nc)
        conds.append(('depth', H(al-B/TANV+1e-12, -R*nc[0], -R*nc[1], 'depth')))
        # fov: TANU*depth -+ u >= 0 ; u = D.tc + R e.tc
        conds.append(('fov+', H(TANU*al-D@tc, -R*(TANU*nc[0]+tc[0]), -R*(TANU*nc[1]+tc[1]), 'fov+')))
        conds.append(('fov-', H(TANU*al+D@tc, -R*(TANU*nc[0]-tc[0]), -R*(TANU*nc[1]-tc[1]), 'fov-')))
        # facing: -nu (D.e + R) > 0
        fac = H(-nu*R-1e-12, -nu*D[0], -nu*D[1], 'facing')
        conds.append(('facing', fac))
        if self.c2 is not None:
            c2 = self.c2
            # x_ = D.e ; quad: x^2 + 2R(1-c2) x + R^2 - c2(|D|^2 + R^2 + B^2) >= 0 -> x <= x1 or x >= x2
            Aq, Bq, Cq = 1.0, 2*R*(1-c2), R*R-c2*(D@D+R*R+B*B)
            disc = Bq*Bq-4*Aq*Cq
            if disc > 0:
                sq = math.sqrt(disc); x1, x2 = (-Bq-sq)/2, (-Bq+sq)/2
                part = H(x1, -D[0], -D[1], 'inc') + H(-x2, D[0], D[1], 'inc')
                part = sorted(part)
                conds.append(('inc', part))
        if self.dof is not None:
            conds.append(('dof+', H(self.dof-(al-WD), R*nc[0], R*nc[1], 'dof+')))
            conds.append(('dof-', H(self.dof+(al-WD), -R*nc[0], -R*nc[1], 'dof-')))
        return tag_inter_list(conds)

    def extent(self, c, dirn):
        """first failing point walking from c in direction dirn (+1 right, -1 left), and the binding identity."""
        self.n_eval += 1
        S = self.S
        k, x = S.seg_of(c)
        Pc, tc, nc = S.local(k, x)
        cam = Pc+WD*nc
        base = c-x                                         # s of the start of segment k on this lap
        travelled, j, hop = 0.0, k, 0
        entry = x
        while True:
            g = S.segs[j]
            G = self._good(j, cam, tc, nc, 0.0, g['len'])
            hit = None
            for a, b, ta, tb in G:
                if a-1e-15 <= entry <= b+1e-15:
                    hit = (a, b, ta, tb); break
            if hit is None:                                # bad right at the entry (segment junction)
                pos = entry; ident = (hop, 'entry')
                break
            # a root tag means the good interval ends inside the segment; 'seg' means it reaches the segment end
            if dirn > 0:
                if hit[3][1] != 'seg':
                    pos = hit[1]; ident = (hop,)+tuple(hit[3]); break
            else:
                if hit[2][1] != 'seg':
                    pos = hit[0]; ident = (hop,)+tuple(hit[2]); break
            # whole remaining segment good: move on
            if dirn > 0:
                travelled += g['len']-entry
                j = (j+1) % len(S.segs) if (S.closed or j+1 < len(S.segs)) else None
                if j is None:
                    pos = g['len']; ident = (hop, 'end'); break
                entry = 0.0; base += g['len']
            else:
                travelled += entry
                j = (j-1) % len(S.segs) if (S.closed or j > 0) else None
                if j is None:
                    pos = 0.0; ident = (hop, 'end'); break
                entry = S.segs[j]['len']; base -= S.segs[j]['len']
            hop += 1
            if travelled > CAP:
                return (c+dirn*CAP), (hop, 'cap')
        s_end = base+pos
        return s_end, ident

    def r(self, c):
        s, i = self.extent(c, +1)
        return s-MARGIN_POS, i

    def l(self, c):
        s, i = self.extent(c, -1)
        return s+MARGIN_POS, i


# ================================================================================================ piecewise Chebyshev
def _cheb_x(n):
    return np.cos(math.pi*(np.arange(n)+0.5)/n)          # first kind: interior points only


_CM = {}


def _cheb_coef(v):
    n = len(v)
    if n not in _CM:
        k = np.arange(n); j = k[:, None]
        M = (2.0/n)*np.cos(j*math.pi*(k[None, :]+0.5)/n); M[0] /= 2
        _CM[n] = M
    return _CM[n]@v


class Piece:
    __slots__ = ('a', 'b', 'c', 'ident', 'vmin', 'vmax', 'crits')

    def __init__(self, a, b, c, ident):
        self.a, self.b, self.c, self.ident = a, b, c, ident

    def t(self, x):
        return (2*np.asarray(x, float)-(self.a+self.b))/(self.b-self.a) if self.b > self.a else np.zeros_like(x)

    def __call__(self, x):
        return np.polynomial.chebyshev.chebval(self.t(x), self.c)

    def roots(self, y, lo=None, hi=None):
        """x in [lo, hi] with f(x) = y (colleague matrix)."""
        lo = self.a if lo is None else lo; hi = self.b if hi is None else hi
        c = self.c.copy(); c[0] -= y
        while len(c) > 1 and abs(c[-1]) < 1e-17:
            c = c[:-1]
        if len(c) <= 1:
            return []
        r = np.polynomial.chebyshev.chebroots(c)
        r = r[np.abs(r.imag) < 1e-9].real
        x = (r*(self.b-self.a)+(self.a+self.b))/2
        return sorted(float(v) for v in x if lo-1e-14 <= v <= hi+1e-14)

    def crit(self, lo, hi):
        if len(self.c) <= 2:
            return []
        d = np.polynomial.chebyshev.chebder(self.c)
        r = np.polynomial.chebyshev.chebroots(d) if len(d) > 1 else np.array([])
        r = r[np.abs(r.imag) < 1e-9].real
        x = (r*(self.b-self.a)+(self.a+self.b))/2
        return [float(v) for v in x if lo < v < hi]


def build_pieces(f, a, b, stats, nmax=129, minw=1e-12):
    """f(x) -> (value, ident) exact. Pieces with one ident each, Chebyshev proxy to CHEB_TOL; cuts where the ident
    changes, located by bisection on the ident (machine precision); dyadic split if no convergence (e.g. a square-root
    end next to a cut)."""
    out = []
    stack = [(a, b)]
    while stack:
        a_, b_ = stack.pop()
        if b_-a_ <= minw:
            v, i = f((a_+b_)/2)
            out.append(Piece(a_, b_, np.array([v]), i)); stats['tiny'] = stats.get('tiny', 0)+1
            continue
        done = False
        for n in (9, 17, 33, 65, nmax):
            x = (a_+b_)/2+(b_-a_)/2*_cheb_x(n)[::-1]
            vals, ids = zip(*[f(xx) for xx in x])
            stats['evals'] = stats.get('evals', 0)+n
            if len(set(ids)) > 1:
                i = next(k for k in range(n-1) if ids[k] != ids[k+1])
                lo, hi, idl = x[i], x[i+1], ids[i]
                while hi-lo > 4e-16*max(1.0, abs(lo)):
                    m = (lo+hi)/2
                    if m <= lo or m >= hi:
                        break
                    if f(m)[1] == idl:
                        lo = m
                    else:
                        hi = m
                    stats['evals'] = stats.get('evals', 0)+1
                cut = (lo+hi)/2
                stats['cuts'] = stats.get('cuts', 0)+1
                stack.append((cut, b_)); stack.append((a_, cut))
                done = True
                break
            v = np.array(vals)[::-1]
            c = _cheb_coef(v)
            tail = np.abs(c[-max(2, n//4):]).max()
            if tail <= CHEB_TOL*(1+np.abs(v).max()):
                k = len(c)
                while k > 1 and abs(c[k-1]) <= 1e-17:
                    k -= 1
                out.append(Piece(a_, b_, c[:k], ids[0])); done = True
                break
        if not done:
            m = (a_+b_)/2
            stats['splits'] = stats.get('splits', 0)+1
            stack.append((m, b_)); stack.append((a_, m))
    out.sort(key=lambda p: p.a)
    return out


class PW:
    """periodic (period L) or plain piecewise function from pieces on [0, L)."""

    def __init__(self, pieces, L=None):
        self.p = pieces; self.L = L
        self.a = np.array([q.a for q in pieces])

    def shifted(self, lo, hi):
        """(piece, shift) covering [lo, hi]."""
        out = []
        if self.L is None:
            for q in self.p:
                if q.b > lo and q.a < hi:
                    out.append((q, 0.0))
            return out
        k0, k1 = math.floor(lo/self.L)-1, math.floor(hi/self.L)+1
        for k in range(k0, k1+1):
            sh = k*self.L
            for q in self.p:
                if q.b+sh > lo and q.a+sh < hi:
                    out.append((q, sh))
        return out


# ================================================================================================ greedy with variable footprint
class Cover:
    """reach map on the universal cover of the profile. F: allowed centres (intervals in [0, L)); Lp, Rp: pieces of
    l(c), r(c) on [0, L). Cells = common refinement of the l pieces, r pieces and F (computed once)."""

    def __init__(self, Lp, Rp, F, L, closed):
        self.L, self.closed = L, closed
        self.F = iv_norm(F)
        for q in Lp + Rp:                                   # proxy extrema on each piece (derivative roots)
            xs = [q.a, q.b]+q.crit(q.a, q.b)
            vs = [float(q(x)) for x in xs]
            q.vmin, q.vmax = min(vs), max(vs)
            q.crits = sorted(q.crit(q.a, q.b))
        cuts = sorted(set([q.a for q in Lp]+[q.b for q in Lp]+[q.a for q in Rp]+[q.b for q in Rp]
                          + [x for iv in self.F for x in iv]))
        la = np.array([q.a for q in Lp]); ra = np.array([q.a for q in Rp])
        cells = []
        for u, v in zip(cuts[:-1], cuts[1:]):
            if v <= u:
                continue
            m = (u+v)/2
            if not any(a_ <= m <= b_ for a_, b_ in self.F):
                continue
            lq = Lp[max(0, int(np.searchsorted(la, m, side='right'))-1)]
            rq = Rp[max(0, int(np.searchsorted(ra, m, side='right'))-1)]
            cells.append((u, v, lq, rq, max(rq.vmax, float(rq(u)), float(rq(v)))))
        self.cells = cells
        self.cu = np.array([c[0] for c in cells])
        self.hmax = max([abs(q.vmax-q.a) for q in Lp+Rp]+[abs(q.vmin-q.b) for q in Lp+Rp])+1e-3
        self.n_rho = 0

    def _window(self, lo, hi):
        out = []
        if not self.cells:
            return out
        laps = range(math.floor(lo/self.L)-1, math.floor(hi/self.L)+2) if self.closed else [0]
        for k in laps:
            sh = k*self.L
            i0 = max(0, int(np.searchsorted(self.cu, lo-sh))-1); i1 = int(np.searchsorted(self.cu, hi-sh))
            for c in self.cells[i0:i1+1]:
                if c[1]+sh > lo and c[0]+sh < hi:
                    out.append((c, sh))
        return out

    def rho(self, p):
        """max r(c) over allowed c with l(c) <= p <= r(c) -> (value, c) or None. Exact on the proxies: per cell the
        valid set comes from the roots of l(c) = p and r(c) = p, the max from the cell ends and the roots of r'."""
        self.n_rho += 1
        cand = sorted(self._window(p-self.hmax, p+self.hmax), key=lambda t: -(t[0][4]+t[1]))
        best = None
        for (u, v, lq, rq, rmax), sh in cand:
            if best is not None and rmax+sh <= best[0]:
                break
            pl = p-sh
            if lq.vmin > pl or rmax < pl:
                continue
            if lq.vmax <= pl and rq.vmin >= pl:
                segs = [(u, v)]
            else:
                xs = sorted(set([u, v]+lq.roots(pl, u, v)+rq.roots(pl, u, v)))
                segs = [(a_, b_) for a_, b_ in zip(xs[:-1], xs[1:]) if b_ > a_ and
                        lq((a_+b_)/2) <= pl+1e-13 and rq((a_+b_)/2) >= pl-1e-13]
            for a_, b_ in segs:
                for c in [a_, b_]+[x for x in rq.crits if a_ < x < b_]:
                    val = float(rq(c))+sh
                    if best is None or val > best[0]+1e-13:
                        best = (val, c+sh)
        return best

    def next_coverable(self, p, r):
        best = r
        for (u, v, lq, rq, rmax), sh in self._window(p, r+self.hmax):
            pl = p-sh
            if lq.vmax <= pl:
                continue
            xs = sorted(set([u, v]+lq.roots(pl, u, v)))
            for a_, b_ in zip(xs[:-1], xs[1:]):
                if b_ <= a_ or lq((a_+b_)/2) <= pl:
                    continue
                for c in [a_, b_]+[x for x in lq.crits if a_ < x < b_]:
                    val = float(lq(c))+sh
                    if p < val < best:
                        best = val
        return best

    def greedy(self, targets):
        """linear greedy over sorted targets (universal-cover coordinates) -> centres, uncovered pieces."""
        centres, unc = [], []
        for l, r in targets:
            p = l
            while p < r-1e-12:
                got = self.rho(p)
                if got is None or got[0] <= p+1e-12:
                    q = self.next_coverable(p, r)
                    unc.append((p, min(q, r)))
                    if q >= r:
                        break
                    p = q
                    continue
                centres.append(got[1]); p = got[0]
        return centres, unc

    def iterate(self, p, k):
        for _ in range(k):
            got = self.rho(p)
            if got is None or got[0] <= p:
                return -np.inf
            p = got[0]
        return p

    def circular(self, info):
        """whole ring. Greedy from s = 0 gives k0 (k0 - 1 <= opt <= k0). rho is non-decreasing, so a start p with
        rho^(k0-1)(p) >= p + L exists iff one exists in (0, rho(0)] (starts are invariant under rho). Branch and bound
        on that interval with the exact bound max_{[a,b]} (rho^k(p) - p) <= rho^k(b) - a (monotone): every
        sub-interval is either certified empty or yields a start."""
        cs, unc = self.greedy([[0.0, self.L]])
        k0 = len(cs)
        info.update(k0=k0, opt=k0, certified=False)
        if unc or k0 <= 1:
            return cs, unc
        k = k0-1
        g0 = self.rho(0.0)[0]
        stack = [(0.0, g0, self.iterate(0.0, k), self.iterate(g0, k))]
        n_iv = 0; found = None
        while stack and n_iv < 20000:
            a_, b_, fa, fb = stack.pop(); n_iv += 1
            if fa-a_ >= self.L-1e-12:
                found = a_; break
            if fb-b_ >= self.L-1e-12:
                found = b_; break
            if fb-a_ < self.L-1e-12:
                continue                                    # certified: no start in [a, b]
            if b_-a_ < 1e-12:
                continue                                    # width below 1e-12 m: treated as empty (reported)
            m = (a_+b_)/2; fm = self.iterate(m, k)
            stack.append((m, b_, fm, fb)); stack.append((a_, m, fa, fm))
        info.update(bb_intervals=n_iv, bb_exhausted=not stack)
        if found is not None:
            cs2, unc2 = self.greedy([[found, found+self.L]])
            if len(cs2) <= k and not unc2:
                info.update(opt=len(cs2), start=found, certified=True)
                return cs2, unc2
        info.update(certified=not stack)
        return cs, unc


# ================================================================================================ F: inverse kinematics (exact)
def fik_general(p5, z6):
    """front shoulder branch exists for wrist points p5 (n,3) and flange z axes z6 (n,3) (world frame, the robot base
    frame up to a rotation about z): cylinder and (shell w+ or shell w-)."""
    p5 = np.atleast_2d(p5); z6 = np.atleast_2d(z6)
    a = p5[:, :2]; r2 = (a*a).sum(1)
    cyl = r2 >= D4*D4
    q = np.sqrt(np.maximum(r2-D4*D4, 0))
    Ja = np.c_[-a[:, 1], a[:, 0]]
    z1 = np.c_[(D4*a+q[:, None]*Ja)/np.maximum(r2, 1e-300)[:, None], np.zeros(len(a))]
    w = np.cross(z1, z6); nw = np.linalg.norm(w, axis=1)
    w = w/np.maximum(nw, 1e-300)[:, None]
    S = np.array([0, 0, D1])
    ok = np.zeros(len(a), bool)
    for sg in (1, -1):
        d2 = ((p5-sg*D5*w-S)**2).sum(1)
        ok |= (d2 >= SH_LO) & (d2 <= SH_HI)
    return cyl & ok


def solve_front(cams, frames):
    """reference: the closed-form solver's front-branch solutions (owner indices)."""
    rows, own, lab = RB.solve(cams, frames, branches=True)
    keep = (lab & 4) == 0
    return rows[keep], own[keep]


def strip_fik(strip, z):
    """exact F_IK on the strip row at height z (world): n and z6 horizontal -> w = +-e_z exactly, so F_IK is
    r5^2 = |p5_xy|^2 in a fixed set; r5^2 is quadratic in s on lines and one harmonic on arcs (closed form)."""
    sets = []
    for sg in (1, -1):
        dz = z+sg*D5-D1
        lo, hi = max(D4*D4, SH_LO-dz*dz), SH_HI-dz*dz
        if hi >= lo:
            sets.append((lo, hi))
    out = []
    for k, g in enumerate(strip.segs):
        for lo, hi in sets:
            if g['type'] == 'line':
                Q0 = g['P']+OFF5*g['n']; t = g['t']
                A, B, C = 1.0, 2*Q0@t, Q0@Q0                     # r5^2 = x^2 + B x + C
                g1 = quad_good(A, B, C-lo, 0.0, g['len'])
                g2 = quad_good(-A, -B, hi-C, 0.0, g['len'])
            else:
                rp = g['R']+g['nu']*OFF5                          # signed radius of the wrist-point circle
                C2 = g['C']; cp, sp = math.cos(g['phi0']), math.sin(g['phi0']); sg_ = g['sense']; R = g['R']
                a0 = C2@C2+rp*rp; a1, a2 = 2*rp*C2[0], 2*rp*C2[1]
                b1 = a1*cp+a2*sp; b2 = sg_*(-a1*sp+a2*cp)
                g1 = [(x0*R, x1*R, t0, t1) for x0, x1, t0, t1 in harm_good(a0-lo, b1, b2, 0.0, g['len']/R)]
                g2 = [(x0*R, x1*R, t0, t1) for x0, x1, t0, t1 in harm_good(hi-a0, -b1, -b2, 0.0, g['len']/R)]
            for a_, b_, _, _ in tag_inter_list([('lo', g1), ('hi', g2)]):
                out.append([g['s0']+a_, g['s0']+b_])
    return iv_norm(out, 1e-15)


# ---- trigonometric polynomials (sphere rows)
def trig_roots(fun, deg, lo, hi, N=64):
    """real roots in [lo, hi] of a trigonometric polynomial of degree <= deg given as a function of lambda:
    coefficients by FFT (exact for deg < N/2), roots of z^deg P(z) on |z| = 1 (companion matrix), Newton-polished."""
    lam = TWO_PI*np.arange(N)/N
    v = fun(lam)
    c = np.fft.fft(v)/N                                   # c[k] for k = 0..N-1 (negative k wrap)
    ck = {k: c[k % N] for k in range(-deg, deg+1)}
    tail = max(abs(c[k % N]) for k in range(deg+1, N//2))
    scale = max(abs(x) for x in ck.values())
    poly = np.array([ck[k] for k in range(deg, -deg-1, -1)])
    while len(poly) > 1 and abs(poly[0]) < 1e-14*scale:
        poly = poly[1:]
    while len(poly) > 1 and abs(poly[-1]) < 1e-14*scale:
        poly = poly[:-1]
    z = np.roots(poly) if len(poly) > 1 else np.array([])
    z = z[np.abs(np.abs(z)-1) < 1e-5]
    ks = np.arange(-deg, deg+1); cc = np.array([ck[k] for k in ks])
    out = []
    for th in np.angle(z):
        for _ in range(8):
            e = np.exp(1j*ks*th)
            f0 = (cc*e).sum().real; f1 = (1j*ks*cc*e).sum().real
            if f1 == 0:
                break
            step = f0/f1; th -= step
            if abs(step) < 1e-16:
                break
        for m in (-1, 0, 1, 2):
            x = th+TWO_PI*m
            while x < lo-TWO_PI:
                x += TWO_PI
            if lo-1e-15 <= x <= hi+1e-15:
                out.append(float(x))
    return sorted(set(out)), tail/scale


def sphere_row_geom(face, phi0):
    """world p5(lambda), z6(lambda), aim, normal for a chart latitude row of the (convex) sphere."""
    W = face.W
    Ow = W.pt(face.O); Xw, Yw, Zw = W.vec(face.Xc), W.vec(face.Yc), W.vec(face.Zc)
    R = face.r/1000.
    sgn = 1 if face.convex else -1

    def e(lam):
        lam = np.atleast_1d(lam)
        return (math.cos(phi0)*(np.cos(lam)[:, None]*Xw+np.sin(lam)[:, None]*Yw)+math.sin(phi0)*Zw)
    return Ow, R, sgn, e


def sphere_fik(face, phi0, lo, hi, info):
    """exact F_IK on a sphere chart row (lambda in [lo, hi]): cylinder (degree 2), shells (U + q V = 0 squared,
    degree 20, for both bounds), wrist singular set (degree 12); spurious roots removed by the exact predicate."""
    Ow, R, sgn, e = sphere_row_geom(face, phi0)

    def parts(lam):
        E3 = e(lam); N = sgn*E3
        p5 = Ow+(R)*E3+OFF5*N; z6 = -N
        a = p5[:, :2]; r2 = (a*a).sum(1); q2 = r2-D4*D4
        v = p5-np.array([0, 0, D1]); m = np.cross(z6, v)
        Ja = np.c_[-a[:, 1], a[:, 0]]
        P1 = D4*(a*m[:, :2]).sum(1); P2 = (Ja*m[:, :2]).sum(1)
        Q1 = D4*(a*z6[:, :2]).sum(1); Q2 = (Ja*z6[:, :2]).sum(1)
        E = (v*v).sum(1)+D5*D5
        return p5, z6, r2, q2, P1, P2, Q1, Q2, E
    cuts = set()
    r, tl = trig_roots(lambda L: parts(L)[3], 2, lo, hi); cuts.update(r); tails = [tl]
    for bnd in (SH_LO, SH_HI):
        def h(L, bnd=bnd):
            _, _, r2, q2, P1, P2, Q1, Q2, E = parts(L)
            U = (E-bnd)**2*(r2*r2-Q1*Q1-q2*Q2*Q2)-4*D5*D5*(P1*P1+q2*P2*P2)
            V = -2*(E-bnd)**2*Q1*Q2-8*D5*D5*P1*P2
            return U*U-q2*V*V
        r, tl = trig_roots(h, 20, lo, hi, N=128); cuts.update(r); tails.append(tl)

    def hs(L):
        _, _, r2, q2, P1, P2, Q1, Q2, E = parts(L)
        G = r2*r2-Q1*Q1-q2*Q2*Q2
        return G*G-4*q2*Q1*Q1*Q2*Q2
    r, tl = trig_roots(hs, 12, lo, hi); cuts.update(r); tails.append(tl)
    info['trig_tail_max'] = max(info.get('trig_tail_max', 0), max(tails))
    xs = sorted([lo, hi]+[x for x in cuts if lo < x < hi])
    mids = np.array([(a+b)/2 for a, b in zip(xs[:-1], xs[1:])])
    if not len(mids):
        return []
    p5, z6 = parts(mids)[:2]
    ok = fik_general(p5, z6)
    return iv_norm([[a, b] for (a, b), o in zip(zip(xs[:-1], xs[1:]), ok) if o], 1e-15)


# ================================================================================================ F: centre-ray occlusion (exact)
class Mesh:
    def __init__(self, W):
        o = W.obj
        V = np.asarray(o.full.vertices)@W.R0.T+W.p0
        self.T = V[np.asarray(o.full.faces)]                  # (m,3,3) world
        self.n = len(self.T)

    def cut_z(self, z):
        """triangles cut by the plane z -> 2D segments (k,2,2) (vertices on the plane count as above)."""
        s = self.T[:, :, 2]-z
        pos = s >= 0
        npos = pos.sum(1)
        sel = (npos == 1) | (npos == 2)
        T, s, pos = self.T[sel], s[sel], pos[sel]
        out = []
        for i0, i1 in ((0, 1), (1, 2), (2, 0)):
            cr = pos[:, i0] != pos[:, i1]
            t = s[:, i0]/np.where(cr, s[:, i0]-s[:, i1], 1)
            P = T[:, i0, :2]+t[:, None]*(T[:, i1, :2]-T[:, i0, :2])
            out.append((cr, P))
        segs = []
        for k in range(len(T)):
            pts = [P[k] for cr, P in out if cr[k]]
            if len(pts) == 2:
                segs.append(pts)
        return np.array(segs).reshape(-1, 2, 2)


def strip_occ(strip, mesh, z):
    """exact occluded s-set on the strip row at height z: the centre segment aim + lam n, lam in [OCC_TOL, WD], lies in
    the plane z; a cut segment of a triangle blocks the aims whose segment it meets."""
    Q = mesh.cut_z(z)
    if not len(Q):
        return []
    occ = []
    for g in strip.segs:
        if g['type'] == 'line':
            P, t, n = g['P'], g['t'], g['n']
            s0 = (Q-P)@t; l0 = (Q-P)@n                       # (k,2): sigma, lambda of both ends
            for k in range(len(Q)):
                (sa, sb), (la, lb) = s0[k], l0[k]
                # clip lambda to [OCC_TOL, WD]
                if abs(lb-la) < 1e-15:
                    if not (OCC_TOL <= la <= WD):
                        continue
                    m0, m1 = 0.0, 1.0
                else:
                    ma, mb = (OCC_TOL-la)/(lb-la), (WD-la)/(lb-la)
                    m0, m1 = max(0.0, min(ma, mb)), min(1.0, max(ma, mb))
                    if m1 < m0:
                        continue
                x0, x1 = sa+m0*(sb-sa), sa+m1*(sb-sa)
                x0, x1 = max(min(x0, x1), 0.0), min(max(x0, x1), g['len'])
                if x1 >= x0:
                    occ.append([g['s0']+x0, g['s0']+x1])
        else:
            C, R, nu = g['C'], g['R'], g['nu']
            bands = [((R+OCC_TOL), (R+WD), 0.0)] if nu > 0 else [(0.0, R-OCC_TOL, 0.0), (0.0, WD-R, math.pi)]
            span = g['len']/R
            for k in range(len(Q)):
                q0, q1 = Q[k, 0]-C, Q[k, 1]-C
                d = q1-q0
                A, B, Cc = d@d, 2*q0@d, q0@q0
                for r0, r1, add in bands:
                    if r1 <= r0:
                        continue
                    ivs = tag_inter_list([('a', quad_good(A, B, Cc-r0*r0, 0.0, 1.0)), ('b', quad_good(-A, -B, r1*r1-Cc, 0.0, 1.0))])
                    for m0, m1, _, _ in ivs:
                        pa, pb = q0+m0*d, q0+m1*d
                        ta = math.atan2(pa[1], pa[0])+add; tb = math.atan2(pb[1], pb[0])+add
                        dl = (tb-ta+math.pi) % TWO_PI-math.pi
                        psa = (g['sense']*(ta-g['phi0'])-span/2+math.pi) % TWO_PI-math.pi+span/2
                        psb = psa+g['sense']*dl
                        for sh in (-TWO_PI, 0.0, TWO_PI):
                            x0, x1 = min(psa, psb)+sh, max(psa, psb)+sh
                            x0, x1 = max(x0, 0.0), min(x1, span)
                            if x1 >= x0:
                                occ.append([g['s0']+x0*R, g['s0']+x1*R])
    return iv_norm(occ, 0.0)


def sphere_occ(face, mesh, phi0, lo, hi):
    """exact occluded lambda-set of a sphere chart row: the normal segments are radial from the centre O, so a triangle
    blocks direction u(lambda) iff u is in its cone from O (3 harmonic inequalities) and the plane hit distance is in
    [R + OCC_TOL, R + WD] (2 harmonic inequalities)."""
    Ow, R, sgn, e = sphere_row_geom(face, phi0)
    assert sgn > 0
    Xw, Yw, Zw = (face.W.vec(face.Xc), face.W.vec(face.Yc), face.W.vec(face.Zc))
    T = mesh.T-Ow
    rad = np.linalg.norm(T, axis=2)
    keep = rad.max(1) >= R+OCC_TOL
    T = T[keep]
    if not len(T):
        return []
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    nT = np.cross(b-a, c-a); K = (a*nT).sum(1)
    sg = np.sign(K); sg[sg == 0] = 1
    r1, r2 = R+OCC_TOL, R+WD
    G = [sg[:, None]*np.cross(a, b), sg[:, None]*np.cross(b, c), sg[:, None]*np.cross(c, a)]
    c0, s0 = math.cos(phi0), math.sin(phi0)
    coef = []                                                  # (a0, a1, a2) arrays per condition
    for g in G:
        coef.append((s0*(g@Zw), c0*(g@Xw), c0*(g@Yw)))
    gn = sg[:, None]*nT
    coef.append((s0*(gn@Zw)-np.abs(K)/r2, c0*(gn@Xw), c0*(gn@Yw)))
    coef.append((np.abs(K)/r1-s0*(gn@Zw), -c0*(gn@Xw), -c0*(gn@Yw)))
    # boundary angles of every condition, per triangle
    cuts = [np.full(len(T), lo), np.full(len(T), hi)]
    for a0, a1, a2 in coef:
        rho = np.hypot(a1, a2); k = -a0/np.maximum(rho, 1e-300)
        ph = np.arctan2(a2, a1); w = np.arccos(np.clip(k, -1, 1))
        valid = (np.abs(k) <= 1) & (rho > 1e-300)
        for x in (ph-w, ph+w):
            x = lo+np.mod(x-lo, TWO_PI)
            cuts.append(np.where(valid & (x <= hi), x, hi))
    X = np.sort(np.stack(cuts, 1), 1)
    M = (X[:, :-1]+X[:, 1:])/2
    good = np.ones(M.shape, bool)
    for a0, a1, a2 in coef:
        good &= (a0[:, None]+a1[:, None]*np.cos(M)+a2[:, None]*np.sin(M)) >= 0
    good &= (X[:, 1:]-X[:, :-1]) > 0
    occ = [[X[i, j], X[i, j+1]] for i, j in zip(*np.nonzero(good))]
    return iv_norm(occ, 0.0)


# ================================================================================================ F: collision (scan, not exact)
def col_eval(W, S3, N3, X3):
    """front branch, any of the 4 rolls, collision free (sphere model). -> ok, roll, q. NOT exact (used by a scan)."""
    n = len(S3)
    ok = np.zeros(n, bool); roll = np.full(n, -1); qq = np.full((n, 6), np.nan)
    if not n:
        return ok, roll, qq
    cams = S3+WD*N3
    z = -N3
    x = X3-(X3*z).sum(1, keepdims=True)*z; x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    F0 = np.stack([x, y, z], 2)
    for k in range(4):
        todo = np.flatnonzero(~ok)
        if not len(todo):
            break
        rows, own = solve_front(cams[todo], F0[todo]@BM.Rz(90*k))
        if len(rows):
            cf = BM.collision_free(rows, W.obj, W.R0, W.p0, W.boxes)
            rows, own = rows[cf], own[cf]
        for r_, o_ in zip(rows, own):
            i = todo[o_]
            if not ok[i]:
                ok[i] = True; roll[i] = k; qq[i] = r_
    return ok, roll, qq


def scan_intervals(evalfn, spans, step, tol, inset=1e-9):
    """allowed sub-intervals of the exact spans for a boolean evaluator: grid of `step` + bisection to `tol` (v1)."""
    ivs, n_eval = [], 0
    for lo, hi in spans:
        lo2, hi2 = lo+inset, hi-inset
        if hi2 <= lo2:
            continue
        m = max(2, int(math.ceil((hi2-lo2)/step))+1)
        t = np.linspace(lo2, hi2, m)
        ok = evalfn(t); n_eval += m
        tr = np.flatnonzero(ok[:-1] != ok[1:])
        L, Rr, okL = t[tr], t[tr+1], ok[tr]
        while len(L) and np.max(Rr-L) > tol:
            mid = (L+Rr)/2
            om = evalfn(mid); n_eval += len(mid)
            same = om == okL
            L = np.where(same, mid, L); Rr = np.where(same, Rr, mid)
        bnd = {int(j): (L[i], Rr[i]) for i, j in enumerate(tr)}
        i = 0
        while i < m:
            if not ok[i]:
                i += 1; continue
            j = i
            while j+1 < m and ok[j+1]:
                j += 1
            a = lo if i == 0 else bnd[i-1][1]
            b = hi if j == m-1 else bnd[j][0]
            ivs.append([a, b])
            i = j+1
    return ivs, n_eval


# ================================================================================================ ring cover (bands)
def ring_cover(C, T, L, info):
    """minimum allowed footprints covering the targets T (intervals in [0, L]) on the closed profile.
    - some target point uncoverable: cut there -> linear problem, greedy exact;
    - else greedy from a target start gives k0 (k0 - 1 <= opt <= k0); k0 - 1 decided by branch and bound on the start
      p over one greedy step, with the monotone bound max_[a,b] (Phi(p) - p) <= Phi(b) - a, Phi = k-step reach
      (greedy steps p -> next target point after rho(p), all non-decreasing)."""
    T = iv_norm([[a, b] for a, b in T], 1e-12)
    if not T:
        return [], [], info
    # gaps on the circle
    full = len(T) == 1 and T[0][0] <= 1e-9 and T[0][1] >= L-1e-9
    if not full and T[0][0] <= 1e-9 and T[-1][1] >= L-1e-9:
        T = T[1:-1]+[[T[-1][0], T[0][1]+L]]                  # join across the seam
    starts = np.array([a for a, b in T])

    def H(q):
        """next target point at or after q (universal cover)."""
        if full:
            return q
        k = math.floor(q/L); x = q-k*L
        for a, b in T:
            for sh in (0.0, -L):
                if a+sh <= x <= b+sh:
                    return q
        nxt = [a+sh for a, b in T for sh in (0.0, L) if a+sh > x]
        return k*L+min(nxt)

    def lin_targets(p):
        out = []
        for sh in (-L, 0.0, L):
            for a, b in T:
                lo, hi = max(a+sh, p), min(b+sh, p+L)
                if hi > lo:
                    out.append([lo, hi])
        return iv_norm(out)
    p0 = T[0][0]
    cs, unc = C.greedy(lin_targets(p0))
    info.update(k0=len(cs), mode='circular' if full else 'circular with gaps')
    if unc:
        u0 = unc[0][0]
        cs, unc = C.greedy(lin_targets(u0))
        info.update(mode='cut at an uncoverable point', k0=len(cs), opt=len(cs), certified=True)
        return cs, unc, info
    k0 = len(cs)
    if k0 <= 1:
        info.update(opt=k0, certified=True)
        return cs, unc, info
    k = k0-1

    def Phi(p):
        x = H(p)
        for _ in range(k):
            got = C.rho(x)
            if got is None or got[0] <= x:
                return -np.inf
            x = H(got[0])
        return x
    g0 = H(C.rho(H(p0))[0])
    stack = [(p0, g0, Phi(p0), Phi(g0))]
    n_iv, found = 0, None
    while stack and n_iv < 20000:
        a_, b_, fa, fb = stack.pop(); n_iv += 1
        if fa-a_ >= L-1e-12:
            found = a_; break
        if fb-b_ >= L-1e-12:
            found = b_; break
        if fb-a_ < L-1e-12 or b_-a_ < 1e-12:
            continue
        m = (a_+b_)/2; fm = Phi(m)
        stack.append((m, b_, fm, fb)); stack.append((a_, m, fa, fm))
    info.update(bb_intervals=n_iv)
    if found is not None:
        cs2, unc2 = C.greedy(lin_targets(found))
        if len(cs2) <= k and not unc2:
            info.update(opt=len(cs2), start=found, certified=True)
            return cs2, unc2, info
    info.update(opt=k0, certified=not stack)
    return cs, unc, info


# ================================================================================================ planning
def member_b(f, st):
    S = SETTINGS[st]
    if f.type == 'plane':
        return WD*TANV-MARGIN_POS
    R = f.r/1000.
    ok = lambda aa, bb: V1.cyl_ok(R, f.convex, aa, bb, S['inc'], S['dof'])
    return V1.best_rect(ok, R*math.pi/2*0.999, 0.2)[1]


class StripPlanner:
    def __init__(self, strip, by, W, mesh, log):
        self.S, self.by, self.W, self.mesh, self.log = strip, by, W, mesh, log
        self.dom, self.polys = strip.domain(by)
        self.cache = {}
        self.t = dict(F_IK=0.0, F_occ=0.0, F_col=0.0, pieces=0.0, cover=0.0)
        self.n_col = 0

    def F_row(self, z):
        key = round(z, 12)
        if key in self.cache:
            return self.cache[key]
        S = self.S
        t0 = time.perf_counter(); ik = strip_fik(S, z); t1 = time.perf_counter()
        occ = strip_occ(S, self.mesh, z); t2 = time.perf_counter()
        spans = iv_minus(ik, occ)

        def ev(s):
            S3, N3, T3, _ = S.world_row(s, z)
            return col_eval(self.W, S3, N3, T3)[0]
        allowed, n = scan_intervals(ev, spans, SCAN, BIS)
        t3 = time.perf_counter()
        self.t['F_IK'] += t1-t0; self.t['F_occ'] += t2-t1; self.t['F_col'] += t3-t2; self.n_col += n
        self.cache[key] = (ik, occ, allowed)
        return self.cache[key]

    def plan(self, st):
        S, Sx = self.S, SETTINGS[st]
        bs = {i: member_b(self.by[i], st) for i in S.order}
        b = min(bs.values())
        foot = StripFoot(S, b, Sx['inc'], Sx['dof'])
        t0 = time.perf_counter(); stats = {}
        Rp, Lp = [], []
        for g in S.segs:
            Rp += build_pieces(foot.r, g['s0'], g['s1'], stats)
            Lp += build_pieces(foot.l, g['s0'], g['s1'], stats)
        self.t['pieces'] += time.perf_counter()-t0
        # proxy check against the closed form at the piece midpoints (check only)
        err = max(max(abs(q((q.a+q.b)/2)-foot.r((q.a+q.b)/2)[0]) for q in Rp),
                  max(abs(q((q.a+q.b)/2)-foot.l((q.a+q.b)/2)[0]) for q in Lp))
        nonmono = sum(1 for q in Rp+Lp if q.crit(q.a, q.b))
        x0, y0, x1, y1 = self.dom.bounds
        H = 2*b
        n_min = max(1, math.ceil((y1-y0)/H-1e-9)); slack = n_min*H-(y1-y0)
        offs = sorted(set(round(o, 9) for o in (0.0, slack/2, slack)))
        results = []
        for off in offs:
            start = y0-off
            bands = [(start+i*H, start+(i+1)*H) for i in range(n_min)]
            rows, total, unc_area = [], 0, 0.0
            for ya, yb in bands:
                piece = self.dom.intersection(box(-1, ya, S.L+1, yb))
                T = V1.projections(piece)
                if not T:
                    continue
                z = (ya+yb)/2
                ik, occ, allowed = self.F_row(z)
                t1 = time.perf_counter()
                C = Cover(Lp, Rp, allowed, S.L, True)
                info = {}
                cs, unc, info = ring_cover(C, T, S.L, info)
                self.t['cover'] += time.perf_counter()-t1
                ua = 0.0
                for p, q in unc:
                    for sh in (-S.L, 0.0, S.L):
                        ua += piece.intersection(box(p+sh, ya, q+sh, yb)).area
                rows.append(dict(y=(ya, yb), z=z, targets=T, F_IK=ik, occluded=occ, allowed=allowed,
                                 centres=[float(c) for c in cs], uncovered=[list(map(float, u)) for u in unc],
                                 extents=[(float(foot.l(c)[0]), float(foot.r(c)[0])) for c in cs], unc_area=ua,
                                 info={k_: (float(v) if isinstance(v, (float, np.floating)) else v) for k_, v in info.items()},
                                 rho_calls=C.n_rho))
                total += len(cs); unc_area += ua
            results.append(dict(off=off, rows=rows, n=total, unc_area=unc_area))
        best = min(results, key=lambda r: (r['unc_area'] > 1e-6, r['n'], r['unc_area'], r['off']))
        best.update(b=b, member_b=bs, H=H, all=[(round(r['off'], 6), r['n'], r['unc_area']) for r in results],
                    pieces=dict(r=len(Rp), l=len(Lp), proxy_err_mid=err, pieces_with_interior_extrema=nonmono, **stats))
        best['foot'] = foot; best['Rp'] = Rp; best['Lp'] = Lp
        return best


def plan_sphere(face, W, mesh, st, info_t):
    """v1 sphere planning (chart latitude rows, conservative closed-form footprint, AABB offsets, constant-footprint
    greedy) with the exact F_IK and occlusion of v2 and the scanned collision."""
    S = SETTINGS[st]
    R = face.r/1000.
    best = (0, 0, 0)
    for dphi in np.linspace(1e-4, 0.12, 400):
        if not V1.sph_ok(R, dphi, 1e-7, 0.0, S['inc'], S['dof']):
            break
        lo, hi = 1e-7, 0.5
        for _ in range(50):
            mid = (lo+hi)/2
            lo, hi = (mid, hi) if V1.sph_ok(R, dphi, mid, 0.0, S['inc'], S['dof']) else (lo, mid)
        val = (dphi-MARGIN_POS/R)*(lo-MARGIN_POS/R)
        if val > best[0]:
            best = (val, dphi, lo)
    dphi_raw = best[1]; bb = dphi_raw-MARGIN_POS/R
    face.foot[st] = (best[2]*R-MARGIN_POS, best[1]*R-MARGIN_POS)
    dom = face.target
    x0, y0, x1, y1 = dom.bounds
    H = 2*bb
    n_min = max(1, math.ceil((y1-y0)/H-1e-9)); slack = n_min*H-(y1-y0)
    offs = sorted(set(round(o, 9) for o in (0.0, slack/2, slack)))
    results = []
    cache = {}
    finfo = {}
    for off in offs:
        start = y0-off
        rows_out, total, total_free, unc_area = [], 0, 0, 0.0
        for i in range(n_min):
            ya, yb = start+i*H, start+(i+1)*H
            piece = dom.intersection(box(x0-1, ya, x1+1, yb))
            T = V1.projections(piece)
            if not T:
                continue
            yc = (ya+yb)/2
            lo_, hi_ = 1e-7, 1.5
            for _ in range(50):
                mid = (lo_+hi_)/2
                lo_, hi_ = (mid, hi_) if V1.sph_ok(R, dphi_raw, mid, yc, S['inc'], S['dof']) else (lo_, mid)
            cmin = min(math.cos(yc-dphi_raw), math.cos(yc+dphi_raw))
            a = lo_-MARGIN_POS/(R*cmin)
            tl, th = T[0][0]-a, T[-1][1]+a
            key = (round(yc, 12), round(tl, 12), round(th, 12))
            if key not in cache:
                t0 = time.perf_counter(); ik = sphere_fik(face, yc, tl, th, finfo); t1 = time.perf_counter()
                occ = sphere_occ(face, mesh, yc, tl, th); t2 = time.perf_counter()

                def ev(t, yc=yc):
                    Q = np.c_[t, np.full(len(t), yc)]
                    S3, N3, T0, _ = face.world(Q)
                    return col_eval(W, S3, N3, T0)[0]
                allowed, n = scan_intervals(ev, iv_minus(ik, occ), SCAN/(R*math.cos(yc)), BIS/R)
                t3 = time.perf_counter()
                info_t['F_IK'] += t1-t0; info_t['F_occ'] += t2-t1; info_t['F_col'] += t3-t2
                cache[key] = (ik, occ, allowed)
            ik, occ, allowed = cache[key]
            cs, unc = V1.greedy(T, allowed, a)
            nf = V1.free_count(T, a)
            ua = sum(face.area_of(piece.intersection(box(l, ya, r, yb))) for l, r in unc)
            rows_out.append(dict(y=(ya, yb), z=yc, targets=T, F_IK=ik, occluded=occ, allowed=allowed, centres=cs,
                                 uncovered=unc, a=a, extents=[(c-a, c+a) for c in cs], unc_area=ua, free=nf))
            total += len(cs); total_free += nf; unc_area += ua
        results.append(dict(off=off, rows=rows_out, n=total, n_free=total_free, unc_area=unc_area))
    best = min(results, key=lambda r: (r['unc_area'] > 1e-6, r['n'], r['unc_area'], r['off']))
    best.update(H=H, all=[(round(r['off'], 6), r['n'], r['unc_area']) for r in results], trig=finfo)
    return best


# ================================================================================================ views
def frame_of(N, X, roll_k):
    z = -N; x = X-np.dot(X, z)*z; x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.stack([x, y, z], 1)@BM.Rz(90*max(roll_k, 0))


def realise_strip(SP, plan):
    S = SP.S
    out = []
    for row in plan['rows']:
        if not row['centres']:
            continue
        c = np.array(row['centres']); z = row['z']
        S3, N3, T3, K = S.world_row(c, z)
        ok, roll, q = col_eval(SP.W, S3, N3, T3)
        ik = fik_general(S3+OFF5*N3, -N3)
        for i in range(len(c)):
            F = frame_of(N3[i], T3[i], roll[i])
            l, r = row['extents'][i]
            out.append(dict(group='strip', face=int(S.segs[K[i]]['face']), s=float(c[i] % S.L), z=float(z),
                            aim=S3[i].tolist(), normal=N3[i].tolist(), camera=(S3[i]+WD*N3[i]).tolist(),
                            frame=F.tolist(), roll_k=int(roll[i]), feasible=bool(ok[i] and ik[i]), q=q[i].tolist(),
                            ext=[l-c[i], r-c[i]], b=plan['b']))
    return out


def realise_sphere(face, plan, W):
    out = []
    for row in plan['rows']:
        if not row['centres']:
            continue
        t = np.array(row['centres'])
        Q = np.c_[t, np.full(len(t), row['z'])]
        S3, N3, T0, _ = face.world(Q)
        ok, roll, q = col_eval(W, S3, N3, T0)
        ik = fik_general(S3+OFF5*N3, -N3)
        for i in range(len(t)):
            F = frame_of(N3[i], T0[i], roll[i])
            out.append(dict(group='sphere', face=face.id, t=float(t[i]), yc=float(row['z']), aim=S3[i].tolist(),
                            normal=N3[i].tolist(), camera=(S3[i]+WD*N3[i]).tolist(), frame=F.tolist(),
                            roll_k=int(roll[i]), feasible=bool(ok[i] and ik[i]), q=q[i].tolist(),
                            ext=[-row['a'], row['a']], b=(row['y'][1]-row['y'][0])/2))
    return out


# ================================================================================================ shadow check (planar parts)
def shadow_check(SP, views, setting):
    """exact footprint shadow on the planar members, after planning: every mesh triangle between the camera and the face
    plane (heights >= OCC_TOL above it) projected from the camera centre onto the plane, unioned and clipped by the
    footprint polygon (footprint rectangle in (s, d) cap the member's domain)."""
    S = SP.S
    T = SP.mesh.T
    tot_fp, tot_blk = 0.0, 0.0
    union_fp, union_free = {}, {}
    for v in views:
        if v['group'] != 'strip':
            continue
        c, z, b = v['s'], v['z'], v['b']
        l, r = c+v['ext'][0], c+v['ext'][1]
        cam = np.array(v['camera'])
        for k, g in enumerate(S.segs):
            if g['type'] != 'line':
                continue
            for sh in (-S.L, 0.0, S.L):
                lo, hi = max(l, g['s0']+sh), min(r, g['s1']+sh)
                if hi <= lo:
                    continue
                reg = SP.polys[g['face']].intersection(box(lo-sh, z-b, hi-sh, z+b))
                if reg.is_empty or reg.area <= 0:
                    continue
                # plane frame: sigma along t from P, height h along n, world z
                P, t, n = g['P'], g['t'], g['n']
                to_pl = lambda X: np.c_[g['s0']+(X[..., :2]-P)@t, X[..., 2], (X[..., :2]-P)@n]
                Cp = to_pl(cam[None])[0]
                Tp = to_pl(T.reshape(-1, 3)).reshape(-1, 3, 3)
                hmax = Cp[2]-1e-9
                keep = (Tp[:, :, 2].max(1) >= OCC_TOL) & (Tp[:, :, 2].min(1) < hmax)
                shadows = []
                for tri in Tp[keep]:
                    poly = clip_slab(tri, OCC_TOL, hmax)
                    if len(poly) < 3:
                        continue
                    f = Cp[2]/(Cp[2]-poly[:, 2])
                    Y = Cp[None, :2]+(poly[:, :2]-Cp[None, :2])*f[:, None]
                    pg = Polygon(Y).buffer(0)
                    if pg.area > 0:
                        shadows.append(pg)
                blk = unary_union(shadows).intersection(reg) if shadows else Polygon()
                tot_fp += reg.area; tot_blk += blk.area
                union_fp.setdefault(g['face'], []).append(reg)
                union_free.setdefault(g['face'], []).append(reg.difference(blk) if not blk.is_empty else reg)
    lost = 0.0
    for fid in union_fp:
        lost += unary_union(union_fp[fid]).difference(unary_union(union_free[fid])).area
    return dict(footprint_on_planes_cm2=tot_fp*1e4, blocked_cm2=tot_blk*1e4, blocked_in_every_view_cm2=lost*1e4)


def clip_slab(tri, hlo, hhi):
    """triangle (3,3) [sigma, z, h] clipped to hlo <= h <= hhi -> polygon vertices (k,3)."""
    poly = [tuple(p) for p in tri]
    for bound, keep_ge in ((hlo, True), (hhi, False)):
        out = []
        for i in range(len(poly)):
            A, B = np.array(poly[i]), np.array(poly[(i+1) % len(poly)])
            ina = A[2] >= bound if keep_ge else A[2] <= bound
            inb = B[2] >= bound if keep_ge else B[2] <= bound
            if ina:
                out.append(tuple(A))
            if ina != inb:
                tt = (bound-A[2])/(B[2]-A[2])
                out.append(tuple(A+tt*(B-A)))
        poly = out
        if not poly:
            break
    return np.array(poly).reshape(-1, 3)


# ================================================================================================ validation (check only)
def validate(W, S, by, mesh, log):
    rng = np.random.default_rng(11)
    out = {}
    # 1) shell reformulation vs the closed-form solver: random wrist points over the whole reach region
    n = 60000
    p5 = rng.uniform(-1.9, 1.9, (n, 3)); p5[:, 2] = rng.uniform(-1.4, 2.0, n)
    N = rng.normal(size=(n, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True)
    aim = p5-OFF5*N
    z = -N; hx = np.where(np.abs(z[:, 2:3]) < 0.9, [[0, 0, 1.]], [[0, 1., 0]])
    x = np.cross(hx, z); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(z, x)
    roll = rng.uniform(0, TWO_PI, n)
    Rz = np.zeros((n, 3, 3)); Rz[:, 0, 0] = Rz[:, 1, 1] = np.cos(roll); Rz[:, 0, 1] = -np.sin(roll); Rz[:, 1, 0] = np.sin(roll); Rz[:, 2, 2] = 1
    Fr = np.stack([x, y, z], 2)@Rz
    rows, own = solve_front(aim+WD*N, Fr)
    ref = np.zeros(n, bool); ref[own] = True
    pred = fik_general(p5, -N)
    mis = np.flatnonzero(ref != pred)
    nb = 0
    for i in mis:
        if any(fik_general(p5[i]+s*d, -N[i])[0] != pred[i] for d in np.eye(3) for s in (1e-7, -1e-7)):
            nb += 1
    ball = np.linalg.norm(p5-[0, 0, D1], axis=1) <= V1.R5
    cyl = np.hypot(p5[:, 0], p5[:, 1]) >= D4
    out['general_poses'] = dict(n=n, front_feasible=int(ref.sum()), cylinder_fails=int((~cyl).sum()),
                                ball_true_but_infeasible=int((ball & cyl & ~ref).sum()), mismatches=int(len(mis)),
                                mismatches_near_boundary_1e7=int(nb),
                                solutions_outside_joint_limits=int((~RB.in_limits(rows)).sum()), solutions=int(len(rows)))
    # 2) strip rows: closed form (w = +-e_z) vs general predicate vs solver, dense check points
    tot = b1 = b2 = 0
    for z0 in rng.uniform(0.19, 0.25, 6):
        ivs = strip_fik(S, z0)
        s = np.sort(rng.uniform(0, S.L, 3000))
        S3, N3, T3, K = S.world_row(s, z0)
        ins = np.zeros(len(s), bool)
        for a, b in ivs:
            ins |= (s >= a) & (s <= b)
        gen = fik_general(S3+OFF5*N3, -N3)
        F3 = np.stack([T3, np.cross(-N3, T3), -N3], 2)
        _, oo = solve_front(S3+WD*N3, F3)
        sol = np.zeros(len(s), bool); sol[oo] = True
        bnd = np.array([v for iv in ivs for v in iv]+[9.])
        far = np.min(np.abs(s[:, None]-bnd[None, :]), 1) > 1e-9
        tot += len(s); b1 += int(((ins != gen) & far).sum()); b2 += int(((ins != sol) & far).sum())
    out['strip_rows_IK'] = dict(points=tot, closed_form_vs_general=b1, closed_form_vs_solver=b2)
    # 3) sphere rows: trig-polynomial roots vs general predicate, synthetic spheres near the reach limits
    import types
    tot = bad = niv = 0; tails = []
    for it in range(40):
        f = types.SimpleNamespace(); f.W = W
        c = rng.uniform(-1.3, 1.3, 3); c[2] = rng.uniform(-0.3, 1.2)
        f.O = ((c-W.p0)@W.R0-W.t_co)@V1.R_CO*1000.0
        A = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        f.Xc, f.Yc, f.Zc = A[:, 0], A[:, 1], np.cross(A[:, 0], A[:, 1])
        f.r = rng.uniform(0.15, 0.9)*1000; f.convex = True
        info = {}
        for phi0 in rng.uniform(-1.2, 1.2, 3):
            ivs = sphere_fik(f, phi0, -math.pi, math.pi, info); niv += len(ivs)
            lam = np.linspace(-math.pi, math.pi, 20001)
            Ow, R_, _, e = sphere_row_geom(f, phi0)
            E3 = e(lam)
            gen = fik_general(Ow+R_*E3+OFF5*E3, -E3)
            ins = np.zeros(len(lam), bool)
            for a, b in ivs:
                ins |= (lam >= a) & (lam <= b)
            bnd = np.array([v for iv in ivs for v in iv]+[9.])
            far = np.min(np.abs(lam[:, None]-bnd[None, :]), 1) > 1e-9
            tot += len(lam); bad += int(((ins != gen) & far).sum())
        tails.append(info['trig_tail_max'])
    out['synthetic_sphere_rows_IK'] = dict(rows=120, intervals=niv, points=tot, mismatches=bad, fft_tail_max=float(max(tails)))
    # 4) occlusion: exact intervals vs the embree ray test (real rows, flipped-normal strip rows, synthetic spheres)
    import copy
    Sf = copy.deepcopy(S)
    for g in Sf.segs:
        if g['type'] == 'line':
            g['n'] = -g['n']
        else:
            g['nu'] = -g['nu']
    res = {}
    for name, strip in (('strip_rows', S), ('strip_rows_flipped_normals', Sf)):
        tot = bad = blkd = 0
        for z0 in rng.uniform(0.192, 0.248, 6):
            O = strip_occ(strip, mesh, z0)
            s = np.linspace(0, strip.L, 20001)[:-1]
            S3, N3, _, _ = strip.world_row(s, z0)
            blk = W.obj._blocked(W.to_obj(S3+WD*N3), W.to_obj(S3))
            ins = np.zeros(len(s), bool)
            for a, b in O:
                ins |= (s >= a) & (s <= b)
            bnd = np.array([v for iv in O for v in iv]+[9.])
            far = np.min(np.abs(s[:, None]-bnd[None, :]), 1) > 1e-7
            tot += len(s); bad += int(((ins != blk) & far).sum()); blkd += int(blk.sum())
        res[name] = dict(points=tot, ray_blocked=blkd, mismatches=bad)
    tot = bad = blkd = 0
    for it in range(12):
        f = types.SimpleNamespace(); f.W = W
        c = W.p0+rng.uniform(-0.35, 0.35, 3)*[1, 1, 0.3]+[0, 0, 0.05]
        f.O = ((c-W.p0)@W.R0-W.t_co)@V1.R_CO*1000.0
        A = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        f.Xc, f.Yc, f.Zc = A[:, 0], A[:, 1], np.cross(A[:, 0], A[:, 1])
        f.r = rng.uniform(0.0, 0.15)*1000+1; f.convex = True
        phi0 = rng.uniform(-0.8, 0.8)
        O = sphere_occ(f, mesh, phi0, -math.pi, math.pi)
        lam = np.linspace(-math.pi, math.pi, 20001)
        Ow, R_, _, e = sphere_row_geom(f, phi0)
        E3 = e(lam); S3 = Ow+R_*E3
        blk = W.obj._blocked(W.to_obj(S3+WD*E3), W.to_obj(S3))
        ins = np.zeros(len(lam), bool)
        for a, b in O:
            ins |= (lam >= a) & (lam <= b)
        bnd = np.array([v for iv in O for v in iv]+[9.])
        far = np.min(np.abs(lam[:, None]-bnd[None, :]), 1) > 1e-7
        tot += len(lam); bad += int(((ins != blk) & far).sum()); blkd += int(blk.sum())
    res['synthetic_sphere_rows'] = dict(points=tot, ray_blocked=blkd, mismatches=bad)
    out['occlusion'] = res
    return out


# ================================================================================================ F vs v1
def compare_v1(v1dir, st, by, S, SP, sphere, mesh, W):
    """v1's scanned F (stored allowed intervals) on v1's own rows vs v2: exact IK + exact occlusion (+ scanned
    collision). Also the v1 method (2 mm scan + 0.5 mm bisection) applied to IK + occlusion alone on the same rows, to
    isolate what the exact conditions change."""
    D = json.load(open(Path(v1dir)/f'plan_{st}.json'))
    seg_of_face = {g['face']: k for k, g in enumerate(S.segs)}
    rows = []
    for fid, p in D['plans'].items():
        fid = int(fid); f = by[fid]
        Rm = np.array(p['rot'])
        for row in p['rows']:
            yc = (row['y'][0]+row['y'][1])/2
            if f.type == 'sphere':
                lo, hi = row['targets'][0][0]-row['a'], row['targets'][-1][1]+row['a']
                ik = sphere_fik(f, yc, lo, hi, {}); occ = sphere_occ(f, mesh, yc, lo, hi)
                ex = iv_minus(ik, occ)

                def ev_col(t, yc=yc):
                    S3, N3, T0, _ = f.world(np.c_[t, np.full(len(t), yc)])
                    return col_eval(W, S3, N3, T0)[0]

                def ev_v1(t, yc=yc):
                    S3, N3, T0, _ = f.world(np.c_[t, np.full(len(t), yc)])
                    cams = S3+WD*N3
                    occ_ = W.obj._blocked(W.to_obj(cams), W.to_obj(S3))
                    ok = np.zeros(len(t), bool)
                    _, oo = solve_front(cams, np.stack([T0, np.cross(-N3, T0), -N3], 2)); ok[oo] = True
                    return ok & ~occ_
                R = f.r/1000.; scale = R*math.cos(yc)
                v2F, _ = scan_intervals(ev_col, ex, SCAN/scale, BIS/R)
                scanF, _ = scan_intervals(ev_v1, [[lo, hi]], SCAN/scale, BIS/R)
                v1F = iv_inter(row['allowed'], [[lo, hi]])
                rows.append(dict(face=fid, yc=yc, span_mm=(hi-lo)*scale*1000, scale=scale, exact=ex, scanned=scanF,
                                 v2F=v2F, v1F=v1F))
                continue
            if fid not in seg_of_face or f.type == 'sphere':
                continue
            k = seg_of_face[fid]; g = S.segs[k]
            tl, th = row['targets'][0][0]-row['a'], row['targets'][-1][1]+row['a']
            # t -> s is affine with slope +-1 (plane: in-plane length, cylinder: R*u); fixed from 3 points near the
            # face middle (no angle wrap there), checked, then applied to the whole row
            tm = float(np.mean(f.domain.bounds[0::2]))
            tq = np.array([tm-0.001, tm, tm+0.001])
            P, _, _, _ = f.world(np.c_[tq, [yc]*3]@Rm.T)
            sd = S.to_s(P, k)
            slope = (sd[2, 0]-sd[0, 0])/0.002
            assert abs(abs(slope)-1) < 1e-9 and abs(sd[1, 0]-(sd[0, 0]+sd[2, 0])/2) < 1e-12 and np.ptp(sd[:, 1]) < 1e-9, \
                'v1 row is not a horizontal profile row'
            z = float(sd[0, 1])
            tmap = lambda t, s1=sd[1, 0], slope=slope, tm=tm: s1+(t-tm)*slope
            sA, sB = tmap(tl), tmap(th)
            lo, hi = max(g['s0'], min(sA, sB)), min(g['s1'], max(sA, sB))     # where v1 evaluated F on its own face
            if hi <= lo:
                continue
            ik = strip_fik(S, z); occ = strip_occ(S, mesh, z)
            ex = iv_inter(iv_minus(ik, occ), [[lo, hi]])

            def ev_col(s, z=z):
                S3, N3, T3, _ = S.world_row(s, z)
                return col_eval(W, S3, N3, T3)[0]

            def ev_v1(s, z=z):
                S3, N3, T3, _ = S.world_row(s, z)
                cams = S3+WD*N3
                occ_ = W.obj._blocked(W.to_obj(cams), W.to_obj(S3))
                ok = np.zeros(len(s), bool)
                _, oo = solve_front(cams, np.stack([T3, np.cross(-N3, T3), -N3], 2)); ok[oo] = True
                return ok & ~occ_
            v2F, _ = scan_intervals(ev_col, ex, SCAN, BIS)
            scanF, _ = scan_intervals(ev_v1, [[lo, hi]], SCAN, BIS)
            v1F = iv_inter(iv_norm([sorted([tmap(a), tmap(b)]) for a, b in row['allowed']]), [[lo, hi]])
            rows.append(dict(face=fid, z=z, span_mm=(hi-lo)*1000, scale=1.0, exact=ex, scanned=scanF, v2F=v2F, v1F=v1F))
    out = []
    for r in rows:
        sc = r['scale']*1000
        d1 = iv_len(iv_minus(r['exact'], r['scanned']))+iv_len(iv_minus(r['scanned'], r['exact']))
        d2 = iv_len(iv_minus(r['v2F'], r['v1F']))+iv_len(iv_minus(r['v1F'], r['v2F']))
        out.append(dict(face=r['face'], row_mm=r['span_mm'], exact_IK_occ_mm=iv_len(r['exact'])*sc,
                        scanned_IK_occ_mm=iv_len(r['scanned'])*sc, sym_diff_exact_vs_scan_mm=d1*sc,
                        v2_F_mm=iv_len(r['v2F'])*sc, v1_F_mm=iv_len(r['v1F'])*sc, sym_diff_v2_vs_v1_mm=d2*sc,
                        exact=r['exact'], scanned=r['scanned']))
    return out


# ================================================================================================ main
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cad', default=str(_setup.DATA/'cad_faces.json'))
    ap.add_argument('--out', default=str(ROOT/'output/inspection_probe/eq_extract_v2_20261210'))
    ap.add_argument('--v1', default=str(ROOT/'output/inspection_probe/eq_extract_aabb_20261210'))
    ap.add_argument('--settings', nargs='*', default=['A', 'B'])
    ap.add_argument('--skip-validate', action='store_true')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out/'eq_extract_v2.log', 'a')

    def log(*s):
        msg = ' '.join(str(x) for x in s); print(msg, flush=True); logf.write(msg+'\n'); logf.flush()
    T0 = time.perf_counter()
    cad = json.load(open(a.cad))
    W = V1.World(cad)
    log(f'=== eq_extract_v2 {time.strftime("%Y-%m-%d %H:%M:%S")} | curved_structure, WD {WD*1000:.0f} mm, FOV '
        f'{BM.FW*1000:.0f}x{BM.FH*1000:.0f} mm, margin {MARGIN_POS*1000:.0f} mm/side, collision scan {SCAN*1000:.1f} mm + '
        f'bisection {BIS*1000:.1f} mm (not exact), collision margin {BM.MARGIN*1000:.0f} mm, threads <= 2')
    faces = []
    for rec in cad['faces']:
        f = V1.Face(rec, W); f.foot = {}
        if f.type == 'plane':
            nz = f.world(np.array([[0, 0.]]))[1][0, 2]
            f.target = f.domain if -nz < DOWN_COS else Polygon()
        else:
            f.target = f.domain                              # cylinders vertical, sphere upward: none down-facing
        f.area_target = f.area_of(f.target)
        faces.append(f)
    by = {f.id: f for f in faces}
    groups, g1e, table = groups_of(faces, cad['adjacency'], log)
    log(f'shared edges {len(table)}, G1 {sum(t["g1"] for t in table)}: ' +
        ', '.join(f'{t["faces"][0]}-{t["faces"][1]}' for t in table if t['g1']))
    for t in table:
        if t['g1']:
            log(f'  G1 {t["faces"]}: {t["test"]} (edge tol {t["tol_mm"]:.0e} mm, length {t["length_mm"]:.1f} mm)')
    log('  not G1: ' + '; '.join(f'{t["faces"][0]}-{t["faces"][1]} ({t["test"].split(":")[0]})' for t in table if not t['g1']))
    log(f'groups (target faces; face 13 is down-facing, not a target): {groups}')
    S = Strip(groups[0], g1e, faces, W)
    log(f'strip: members in profile order {S.order}, closed {S.closed}, profile length {S.L*1000:.3f} mm, axis = world z '
        f'(err {S.axis_err:.0e}), segment joins {S.join_err:.1e} m, tangent/normal jumps {S.g1_err:.1e}')
    for g in S.segs:
        f = by[g['face']]
        log(f'  s {g["s0"]*1000:8.3f}-{g["s1"]*1000:8.3f} mm  face {g["face"]:2d} {g["type"]:4s} '
            + (f'R {g["R"]*1000:.0f} {"convex" if g["nu"] > 0 else "concave"}' if g['type'] == 'arc' else '')
            + f'  target {f.area_target*1e4:.2f} cm2')
    singles = [g_ for g_ in groups[1:]]
    for g_ in singles:
        assert len(g_) == 1 and by[g_[0]].type == 'sphere', 'only the sphere is expected as a separate face'
    sph = by[singles[0][0]]
    mesh = Mesh(W)
    SP = StripPlanner(S, by, W, mesh, log)
    log(f'strip domain (s, d): {SP.dom.area*1e4:.2f} cm2 (members {sum(by[i].area_target for i in S.order)*1e4:.2f}), '
        f'd {SP.dom.bounds[1]*1000:.1f}..{SP.dom.bounds[3]*1000:.1f} mm; object mesh {mesh.n} triangles')
    summary = dict(grouping=dict(groups=groups, strip_order=S.order, L_mm=S.L*1000, g1_edges=g1e))
    if not a.skip_validate:
        t = time.perf_counter()
        val = validate(W, S, by, mesh, log)
        val['time_s'] = time.perf_counter()-t
        json.dump(jsonable(val), open(out/'validation.json', 'w'), indent=1)
        g = val['general_poses']
        log(f'validation ({val["time_s"]:.0f}s): F_IK = cylinder and (shell w+ or shell w-) vs the solver on {g["n"]} random '
            f'poses: {g["mismatches"]} mismatches ({g["front_feasible"]} feasible, {g["cylinder_fails"]} fail the cylinder, '
            f'{g["ball_true_but_infeasible"]} inside the reach ball but infeasible), solver solutions outside joint limits '
            f'{g["solutions_outside_joint_limits"]}/{g["solutions"]}; strip rows {val["strip_rows_IK"]}; synthetic sphere rows '
            f'{val["synthetic_sphere_rows_IK"]}; occlusion {val["occlusion"]}')
        summary['validation'] = val
    for st in a.settings:
        t1 = time.perf_counter()
        for k in SP.t:
            SP.t[k] = 0.0
        log(f'\n## setting {st}: incidence limit {SETTINGS[st]["inc"]}, DOF {SETTINGS[st]["dof"]}')
        sp = SP.plan(st)
        foot = sp.pop('foot'); Rp = sp.pop('Rp'); Lp = sp.pop('Lp')
        log(f'  strip: band height 2b = {2*sp["b"]*1000:.2f} mm (member footprint heights {{{", ".join(f"{k}: {2*v*1000:.1f}" for k, v in sp["member_b"].items())}}} mm), '
            f'extent proxies: {sp["pieces"]}')
        log(f'  strip band offsets (offset mm, views, uncovered m2): {sp["all"]} -> offset {sp["off"]*1000:.2f} mm')
        for r in sp['rows']:
            exc_ik = S.L-iv_len(r['F_IK']); exc_occ = iv_len(r['occluded'])
            exc_col = iv_len(iv_minus(iv_minus(r['F_IK'], r['occluded']), r['allowed']))
            log(f'    band d {r["y"][0]*1000:.1f}..{r["y"][1]*1000:.1f} (z {r["z"]:.4f} m): target {iv_len(r["targets"])*1000:.1f} mm '
                f'of the profile | F: IK excludes {exc_ik*1000:.2f} mm {[[round(x*1000, 3) for x in iv] for iv in iv_minus([[0, S.L]], r["F_IK"])]}, '
                f'occlusion {exc_occ*1000:.2f} mm, collision (scan) {exc_col*1000:.2f} mm | views {len(r["centres"])} '
                f'({r["info"]}) | uncovered {r["unc_area"]*1e4:.3f} cm2')
        sp_t = dict(SP.t)
        t_s = time.perf_counter()
        sh = plan_sphere(sph, W, mesh, st, SP.t)
        t_sph = time.perf_counter()-t_s
        log(f'  sphere face {sph.id}: footprint {2*sph.foot[st][0]*1000:.1f} x {2*sph.foot[st][1]*1000:.1f} mm (conservative closed '
            f'form, v1), offsets {sh["all"]} -> {sh["n"]} views, free-centre row bound {sh["n_free"]}, uncovered '
            f'{sh["unc_area"]*1e4:.3f} cm2, trig-poly FFT tail {sh["trig"].get("trig_tail_max", 0):.1e}')
        for r in sh['rows']:
            log(f'    row lat {r["z"]:.4f}: F_IK excludes {iv_len(iv_minus([[r["targets"][0][0]-r["a"], r["targets"][-1][1]+r["a"]]], r["F_IK"])):.4f} rad, '
                f'occluded {iv_len(r["occluded"]):.4f} rad, views {len(r["centres"])}')
        t_plan = time.perf_counter()-t1
        views = realise_strip(SP, sp)+realise_sphere(sph, sh, W)
        nbad = sum(not v['feasible'] for v in views)
        # bounds: free centres (all of F) on the same bands, and area / largest footprint
        t_b = time.perf_counter()
        free_n = 0
        for r in sp['rows']:
            Cf = Cover(Lp, Rp, [[0, S.L]], S.L, True)
            cs_, unc_, inf_ = ring_cover(Cf, r['targets'], S.L, {})
            free_n += len(cs_)
            r['free'] = len(cs_); r['free_info'] = inf_
        wst = {}
        Wp = []
        for g in S.segs:
            Wp += build_pieces(lambda c: (foot.r(c)[0]-foot.l(c)[0], (foot.r(c)[1], foot.l(c)[1])), g['s0'], g['s1'], wst)
        wmax = max(max(float(q(x)) for x in [q.a, q.b]+q.crit(q.a, q.b)) for q in Wp)
        wmin = min(min(float(q(x)) for x in [q.a, q.b]+q.crit(q.a, q.b)) for q in Wp)
        strip_area = SP.dom.area
        area_bound = strip_area/(wmax*2*sp['b'])+sph.area_target/(4*sph.foot[st][0]*sph.foot[st][1])
        t_bounds = time.perf_counter()-t_b
        n_strip = sum(len(r['centres']) for r in sp['rows'])
        n_tot = n_strip+sh['n']
        log(f'  total views {n_tot} (strip {n_strip}, sphere {sh["n"]}) | free-centre row bound {free_n + sh["n_free"]} '
            f'(strip {free_n}, sphere {sh["n_free"]}) | area bound {area_bound:.1f} (strip footprint width '
            f'{wmin*1000:.1f}..{wmax*1000:.1f} mm) | infeasible on re-check {nbad} | planning {t_plan:.1f}s '
            f'(strip: extent pieces {sp_t["pieces"]:.1f}s, F_IK {sp_t["F_IK"]:.3f}s, F_occ {sp_t["F_occ"]:.2f}s, '
            f'collision scan {sp_t["F_col"]:.1f}s, cover {sp_t["cover"]:.1f}s; sphere {t_sph:.1f}s '
            f'incl. F_IK {SP.t["F_IK"]-sp_t["F_IK"]:.3f}s, F_occ {SP.t["F_occ"]-sp_t["F_occ"]:.2f}s, collision '
            f'{SP.t["F_col"]-sp_t["F_col"]:.1f}s), bounds {t_bounds:.1f}s')
        t2 = time.perf_counter()
        ver, dense = V1.verify(faces, views, W, st)
        t_ver = time.perf_counter()-t2
        log(f'  verification ({ver["points"]} points, 1 mm, check only): inspectable {ver["inspectable_cm2"]:.1f} cm2 | coverage '
            f'{ver["coverage"]*100:.2f}% | uncovered {ver["uncovered_cm2"]:.2f} cm2 | {t_ver:.1f}s')
        log('    per face: ' + ', '.join(f'{k}: {v["cov"]*100:.1f}%' + (f' ({v["unc_cm2"]:.2f} cm2)' if v['unc_cm2'] > 0.005 else '')
                                        for k, v in ver['per_face'].items()))
        t3 = time.perf_counter()
        shad = shadow_check(SP, views, st)
        log(f'  footprint shadow on planar parts (exact, after planning): footprint area on planes {shad["footprint_on_planes_cm2"]:.1f} cm2, '
            f'blocked {shad["blocked_cm2"]:.4f} cm2, blocked in every view {shad["blocked_in_every_view_cm2"]:.4f} cm2 | {time.perf_counter()-t3:.1f}s')
        # incidence actually used inside the strip footprints (check: grazing in setting A)
        inc_max = 0.0
        for v in views:
            if v['group'] != 'strip':
                continue
            for x in np.linspace(v['ext'][0], v['ext'][1], 41):
                P2, T2, N2, _ = S.at([v['s']+x])
                for dz in (-v['b'], 0.0, v['b']):
                    w = np.r_[P2[0], v['z']+dz]-np.array(v['camera'])
                    cosa = -(w[:2]@N2[0])/np.linalg.norm(w)
                    inc_max = max(inc_max, math.degrees(math.acos(min(1, max(-1, cosa)))))
        log(f'  largest incidence inside the chosen strip footprints (41 x 3 samples per view, check only): {inc_max:.1f} deg')
        t4 = time.perf_counter()
        cmp = compare_v1(a.v1, st, by, S, SP, sph, mesh, W)
        d_ex = sum(r['sym_diff_exact_vs_scan_mm'] for r in cmp); d_v = sum(r['sym_diff_v2_vs_v1_mm'] for r in cmp)
        len_ex = sum(r['exact_IK_occ_mm'] for r in cmp); len_v1 = sum(r['v1_F_mm'] for r in cmp)
        mx = max(cmp, key=lambda r: r['sym_diff_exact_vs_scan_mm'])
        log(f'  F vs v1 on v1\'s {len(cmp)} rows ({time.perf_counter()-t4:.0f}s): IK+occlusion exact {len_ex:.1f} mm vs the same '
            f'conditions scanned (v1 method) -> symmetric difference {d_ex:.3f} mm (largest {mx["sym_diff_exact_vs_scan_mm"]:.3f} mm, '
            f'face {mx["face"]}); full F v2 vs v1 stored {len_v1:.1f} mm -> {d_v:.3f} mm')
        # ---- save
        np.savez(out/f'views_{st}.npz', aim=np.array([v['aim'] for v in views]), normal=np.array([v['normal'] for v in views]),
                 camera=np.array([v['camera'] for v in views]), frame=np.array([v['frame'] for v in views]),
                 face=np.array([v['face'] for v in views]), q=np.array([v['q'] for v in views]),
                 roll_k=np.array([v['roll_k'] for v in views]), ext=np.array([v['ext'] for v in views]),
                 b=np.array([v['b'] for v in views]))
        np.savez(out/f'verify_{st}.npz', **dense)
        segs = [dict(face=g['face'], type=g['type'], s0=g['s0'], s1=g['s1']) for g in S.segs]
        json.dump(jsonable(dict(setting=st, limits=SETTINGS[st], views=views,
                                strip=dict(L=S.L, segs=segs, domain=shapely.geometry.mapping(SP.dom), b=sp['b'], H=sp['H'],
                                           off=sp['off'], all=sp['all'], member_b=sp['member_b'], pieces=sp['pieces'],
                                           rows=sp['rows']),
                                sphere=dict(face=sph.id, domain=shapely.geometry.mapping(sph.target), foot=sph.foot[st],
                                            off=sh['off'], all=sh['all'], rows=sh['rows'], n_free=sh['n_free']),
                                verification=ver, shadow=shad, f_compare=cmp)), open(out/f'plan_{st}.json', 'w'))
        per_face_views = {}
        for v in views:
            per_face_views[v['face']] = per_face_views.get(v['face'], 0)+1
        with open(out/f'faces_{st}.md', 'w') as fh:
            fh.write(f'### setting {st}\n\n| group | face | type | profile s (mm) | target cm2 | footprint height (mm, member) | '
                     f'views centred here | coverage (verify) |\n|---|---|---|---|---|---|---|---|\n')
            for g in S.segs:
                f = by[g['face']]
                typ = g['type'] if g['type'] == 'line' else f'arc R{g["R"]*1000:.0f} {"convex" if g["nu"] > 0 else "concave"}'
                fh.write(f'| strip | {g["face"]} | {typ} | {g["s0"]*1000:.1f}-{g["s1"]*1000:.1f} | {f.area_target*1e4:.2f} | '
                         f'{2*sp["member_b"][g["face"]]*1000:.1f} | {per_face_views.get(g["face"], 0)} | '
                         f'{ver["per_face"][g["face"]]["cov"]*100:.1f}% |\n')
            fh.write(f'| sphere | {sph.id} | sphere R{sph.r:.0f} | - | {sph.area_target*1e4:.2f} | {2*sph.foot[st][1]*1000:.1f} | '
                     f'{sh["n"]} | {ver["per_face"][sph.id]["cov"]*100:.1f}% |\n\n')
            fh.write('| group | bands | views | free-centre bound | uncovered cm2 |\n|---|---|---|---|---|\n')
            fh.write(f'| strip ({len(S.segs)} faces) | {len(sp["rows"])} x {2*sp["b"]*1000:.1f} mm | {n_strip} | {free_n} | '
                     f'{sum(r["unc_area"] for r in sp["rows"])*1e4:.3f} |\n')
            fh.write(f'| sphere | {len(sh["rows"])} | {sh["n"]} | {sh["n_free"]} | {sh["unc_area"]*1e4:.3f} |\n')
            fh.write(f'| total | | {n_tot} | {free_n+sh["n_free"]} | | \n')
        summary[st] = dict(views=n_tot, strip_views=n_strip, sphere_views=sh['n'], free_centre_bound=free_n+sh['n_free'],
                           area_bound=area_bound, coverage=ver['coverage'], uncovered_cm2=ver['uncovered_cm2'],
                           infeasible_on_recheck=nbad, bands=[dict(z=r['z'], views=len(r['centres']), free=r['free'],
                                                                     info=r['info']) for r in sp['rows']],
                           strip_width_mm=[wmin*1000, wmax*1000], shadow=shad, inc_max_deg=inc_max,
                           f_vs_v1=dict(rows=len(cmp), exact_IK_occ_mm=len_ex, symdiff_exact_vs_scan_mm=d_ex,
                                        v1_F_mm=len_v1, symdiff_v2_vs_v1_mm=d_v),
                           time_s=dict(planning=t_plan, verify=t_ver, bounds=t_bounds, sphere=t_sph,
                                       **{f'strip_{k}': v for k, v in sp_t.items()}))
    summary['time_total_s'] = time.perf_counter()-T0
    json.dump(jsonable(summary), open(out/'summary.json', 'w'), indent=1)
    log(f'done in {time.perf_counter()-T0:.0f}s')


if __name__ == '__main__':
    main()
