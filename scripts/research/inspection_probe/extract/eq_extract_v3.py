#!/usr/bin/env python3
"""Equation-based viewpoint extraction v3 for curved_structure (12/10): per-piece analytic root finding.

v2 (eq_extract_v2.py) is kept as is and imported; v3 replaces every proxy / fixed sampling that stands in for an
equation where an analytic form exists:

  1. Strip footprint reach l(c), r(c) (v2: piecewise Chebyshev proxies, pieces cut by bisection on the binding identity).
     Per (centre segment k, footprint segment j) every footprint condition X is a polynomial G_X(u, v) after the
     substitutions  line: x = h (1 + u),  arc: tan-half-angle u = tan((phi - phi_mid) / 2)  (centre parameter u,
     footprint parameter v the same way; the positive denominators (1 + u^2)^a (1 + v^2)^b are dropped, no squaring,
     so no spurious real roots are introduced). Conditions: depth, FOV +-, facing, incidence (quadratic in the
     harmonic, i.e. degree 4 in v on arcs), DOF +-.
     Piece boundaries (binding identity changes) = real roots in the centre range of
       E1  G_X(u, v_end) = 0          root crosses a segment junction
       E2  G_X(u, v = u) = 0          root crosses the centre itself (j = k)
       E3  Res_v(G_X, dG_X/dv) = 0    a double root (a bad region is born / dies)
       E4  Res_v(G_X, G_Y) = 0        two conditions' roots cross
       cap c = junction -+ CAP        (never binds here)
     resultants by evaluation on |u| = 1 (Sylvester determinants) + FFT, roots by the companion matrix, polished by
     Newton on the bivariate system; roots whose common v lies outside the segment are dropped (they cannot change the
     identity). Between consecutive boundaries the identity (hop, condition) is constant (checked densely).
     Per piece: r(c) = p  <=>  G_X(u, v(p + m)) = 0, a univariate polynomial in u (degree <= 4): closed form roots.
     dr/dc = 0  <=>  Res_v(G_X, dG_X/du) = 0 (+ the binding root check by substitution). Values are always the exact
     closed form (v2 StripFoot.extent); piece-end values are taken at the first floating-point centres inside the piece
     whose identity matches (so every reach used is attained by an actual centre).
  2. Variable-footprint greedy rho(p) = max r(c), l(c) <= p <= r(c): cells = refinement of the l pieces, r pieces and F;
     per cell the valid set from the polynomial inverses, the max from cell ends and the dr/dc = 0 roots (exact values).
  3. Footprint width range (area bound): w = r - l per cell; w' = 0 from Res (one side root, other constant / slope 1)
     or a nested resultant (both sides root).
  4. Member footprint height (v1 best_rect: 600-point grid + bisection) and the sphere footprint (v1: 400-point dphi
     grid + bisections): the feasible height / longitude half width is a min of closed forms (each condition monotone);
     a_max and the kinks are closed form (quadratics in cos(theta); sphere: trigonometric polynomials of degree <= 2);
     the area stationarity (a - m) beta'(a) + beta(a) - m = 0 contains theta and cos(theta) together (arc length times
     a trig term): transcendental -> NUMERICAL (bracketed Brent on the exact equation). Here every optimum lands on a
     closed-form limit or kink, so the Brent step is never the answer.
     Sphere finding: v1's criterion (box area at the equator) solved exactly puts dphi on the vertical FOV limit, which
     leaves dlam = 0 for every row off the equator (v1 / v2 only had widths there thanks to ~95 um of grid slack). v3
     evaluates the same area criterion at the most poleward target latitude (where the box corners bulge most); the
     run also logs the v2 grid dphi with closed-form row widths as a reference (reproduces v2).
  5. Largest incidence inside the chosen strip footprints (v2: 41 x 3 samples): exact (d/dv of cos^2 = polynomial).
  6. Coverage check (check only): V1.verify's candidate radius (80 mm) is shorter than the widest strip footprints of
     setting A (aim to footprint end ~186 mm); v3 uses the largest footprint reach and also reports the 80 mm value,
     v2's views under the same radius, and an exact 1D check (band targets minus the chosen footprints).

Unchanged (labelled): collision = scan 2 mm + bisection 0.5 mm (NUMERICAL: algebraic in principle, IK radicals x FK x
piecewise triangle distance, degree far beyond practical); sphere-row F_IK = trigonometric polynomials (FFT +
companion + Newton, already polynomial root finding); ring optimality = branch and bound on the start point with exact
monotone bounds (certified, intervals below 1e-12 m treated as empty, as v2).
"""
import os, sys, math, time, json, argparse
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
import shapely
from shapely.geometry import Polygon, box
from numpy.polynomial import polynomial as NP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import eq_extract_v2 as V2                            # noqa: E402
from eq_extract_v2 import (V1, BM, WD, TANU, TANV, MARGIN_POS, SCAN, BIS, OFF5, SETTINGS, CAP,  # noqa: E402
                           iv_norm, iv_minus, iv_len, StripFoot)

ROOT = V1.ROOT
TRIM = 1e-14                                          # relative: coefficients below this x max are rounding garbage


# ================================================================================================ bivariate polynomials
def conv2(A, B):
    out = np.zeros((A.shape[0]+B.shape[0]-1, A.shape[1]+B.shape[1]-1))
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if A[i, j] != 0.0:
                out[i:i+B.shape[0], j:j+B.shape[1]] += A[i, j]*B
    return out


_DC = np.array([[1.], [0.], [1.]])                    # 1 + u^2
_DS = np.array([[1., 0., 1.]])                        # 1 + v^2


class RP:
    """N(u, v) / ((1 + u^2)^a (1 + v^2)^b), N[i, j] = coefficient of u^i v^j."""
    __slots__ = ('N', 'a', 'b')
    __array_ufunc__ = None                            # numpy scalars defer to RP's reflected operators

    def __init__(self, N, a=0, b=0):
        self.N = np.atleast_2d(np.asarray(N, float)); self.a, self.b = a, b

    def lift(self, a, b):
        N = self.N
        for _ in range(a-self.a):
            N = conv2(N, _DC)
        for _ in range(b-self.b):
            N = conv2(N, _DS)
        return N

    def __add__(self, o):
        if not isinstance(o, RP):
            o = RP([[float(o)]])
        a, b = max(self.a, o.a), max(self.b, o.b)
        A, B = self.lift(a, b), o.lift(a, b)
        out = np.zeros((max(A.shape[0], B.shape[0]), max(A.shape[1], B.shape[1])))
        out[:A.shape[0], :A.shape[1]] += A; out[:B.shape[0], :B.shape[1]] += B
        return RP(out, a, b)
    __radd__ = __add__

    def __neg__(self):
        return RP(-self.N, self.a, self.b)

    def __sub__(self, o):
        return self+(-o if isinstance(o, RP) else -float(o))

    def __rsub__(self, o):
        return (-self)+o

    def __mul__(self, o):
        if not isinstance(o, RP):
            return RP(self.N*float(o), self.a, self.b)
        return RP(conv2(self.N, o.N), self.a+o.a, self.b+o.b)
    __rmul__ = __mul__


def _as_rp(x):
    return x if isinstance(x, RP) else RP([[float(x)]])


def vdot(p, q):
    return p[0]*q[0]+p[1]*q[1]


def trim(N):
    N = np.array(N, float)
    s = np.abs(N).max() if N.size else 0.0
    if s == 0.0:
        return np.zeros((1, 1))
    N[np.abs(N) < TRIM*s] = 0.0
    nz = np.nonzero(N)
    return N[:nz[0].max()+1, :nz[1].max()+1]


def d_u(N):
    if N.shape[0] <= 1:
        return np.zeros((1, N.shape[1]))
    return N[1:]*np.arange(1, N.shape[0])[:, None]


def d_v(N):
    if N.shape[1] <= 1:
        return np.zeros((N.shape[0], 1))
    return N[:, 1:]*np.arange(1, N.shape[1])[None, :]


def at_v(N, v):
    """N(u, v) at fixed v -> ascending coefficients in u."""
    return N@(v**np.arange(N.shape[1]))


def at_u(N, u):
    return (u**np.arange(N.shape[0]))@N


def diag(N):
    out = np.zeros(N.shape[0]+N.shape[1]-1)
    for i in range(N.shape[0]):
        out[i:i+N.shape[1]] += N[i]
    return out


def ev2(N, u, v):
    return NP.polyval2d(u, v, N)


# ================================================================================================ univariate roots
def _newton1(c, x, it=8):
    dc = NP.polyder(c)
    for _ in range(it):
        f, d = NP.polyval(x, c), NP.polyval(x, dc)
        if d == 0:
            break
        st = f/d
        if not np.isfinite(st) or abs(st) > 1e-3*(1+abs(x)):
            break
        x -= st
        if abs(st) <= 4e-16*(1+abs(x)):
            break
    return x


def proots(c, lo, hi, tol_im=1e-6, slack=1e-9):
    """real roots of the ascending-coefficient polynomial c in [lo - slack, hi + slack] (companion matrix + Newton)."""
    c = np.asarray(c, float)
    s = np.abs(c).max() if c.size else 0.0
    if s == 0.0:
        return []
    n = len(c)
    while n > 1 and abs(c[n-1]) <= 1e-13*s:
        n -= 1
    if n <= 1:
        return []
    if n == 2:
        r = np.array([-c[0]/c[1]])
    elif n == 3:
        a, b, cc = c[2], c[1], c[0]
        disc = b*b-4*a*cc
        if disc < 0:
            sq = 1j*math.sqrt(-disc)
            r = np.array([(-b+sq)/(2*a), (-b-sq)/(2*a)])
        else:
            q = -0.5*(b+math.copysign(math.sqrt(disc), b))
            r = np.array([q/a, cc/q]) if q != 0 else np.array([-b/(2*a)]*2)
    else:
        r = np.roots(c[:n][::-1])
    out = []
    for z in np.atleast_1d(r):
        if abs(z.imag) <= tol_im*(1+abs(z.real)) and lo-1e-6 <= z.real <= hi+1e-6:
            x = _newton1(c[:n], float(z.real))
            if lo-slack <= x <= hi+slack:
                out.append(x)
    return sorted(out)


# ================================================================================================ resultants
def resultant(A, B):
    """Res_v(A, B) as ascending coefficients in u (Sylvester determinants on |u| = 1, FFT). Returns (coef, info)."""
    mA, mB = A.shape[1]-1, B.shape[1]-1
    if mA == 0 and mB == 0:
        return None, 'no v'
    if mA == 0:
        return A[:, 0].copy(), 'A free of v'
    if mB == 0:
        return B[:, 0].copy(), 'B free of v'
    D = (A.shape[0]-1)*mB+(B.shape[0]-1)*mA
    n = 16
    while n <= D+2:
        n *= 2
    z = np.exp(2j*math.pi*np.arange(n)/n)
    Az = (z[:, None]**np.arange(A.shape[0]))@A
    Bz = (z[:, None]**np.arange(B.shape[0]))@B
    m = mA+mB
    M = np.zeros((n, m, m), complex)
    for i in range(mB):
        M[:, i, i:i+mA+1] = Az[:, ::-1]
    for i in range(mA):
        M[:, mB+i, i:i+mB+1] = Bz[:, ::-1]
    d = np.linalg.det(M)
    c = np.fft.fft(d)/n
    sc = np.abs(c).max()
    if sc == 0.0:
        return None, 'identically zero'
    tail = np.abs(c[D+1:]).max()/sc if D+1 < n else 0.0
    return c[:D+1].real, f'deg {D}, tail {tail:.1e}'


def newton2(A, B, u, v, it=30):
    """Newton on A(u, v) = B(u, v) = 0 -> (u, v, converged)."""
    Au, Av, Bu, Bv = d_u(A), d_v(A), d_u(B), d_v(B)
    sa = np.abs(A).max(); sb = np.abs(B).max()
    for _ in range(it):
        fa, fb = ev2(A, u, v), ev2(B, u, v)
        J = np.array([[ev2(Au, u, v), ev2(Av, u, v)], [ev2(Bu, u, v), ev2(Bv, u, v)]])
        det = J[0, 0]*J[1, 1]-J[0, 1]*J[1, 0]
        if det == 0 or not np.isfinite(det):
            break
        du = (fa*J[1, 1]-fb*J[0, 1])/det; dv = (J[0, 0]*fb-J[1, 0]*fa)/det
        if not (np.isfinite(du) and np.isfinite(dv)) or abs(du)+abs(dv) > 0.5:
            return u, v, False
        u -= du; v -= dv
        if abs(du)+abs(dv) <= 1e-15*(1+abs(u)+abs(v)):
            break
    ok = abs(ev2(A, u, v)) <= 1e-11*sa and abs(ev2(B, u, v)) <= 1e-11*sb
    return u, v, ok


def common_roots(A, B, ulo, uhi, vlo, vhi, stats=None):
    """(u, v) real with A = B = 0, u in [ulo, uhi]; v in [vlo, vhi] (pairs with v outside dropped after polishing;
    unpolished roots kept, conservative). -> list of (u, v or None)."""
    c, info = resultant(A, B)
    if stats is not None:
        stats['resultants'] = stats.get('resultants', 0)+1
        if info == 'identically zero':
            stats['res_zero'] = stats.get('res_zero', 0)+1
    if c is None:
        return []
    out = []
    if A.shape[1] == 1 or B.shape[1] == 1:            # one condition free of v: its sign change is the event
        if stats is not None:
            stats['res_v_free'] = stats.get('res_v_free', 0)+len(proots(c, ulo, uhi))
        return [(u0, None) for u0 in proots(c, ulo, uhi)]
    sA, sB = np.abs(A).max(), np.abs(B).max()
    for u0 in proots(c, ulo, uhi):
        a1 = at_u(A, u0); b1 = at_u(B, u0)
        if abs(a1[-1]) <= 1e-9*sA and abs(b1[-1]) <= 1e-9*sB:
            if stats is not None:                     # both leading coefficients vanish: common root at v = infinity
                stats['res_infinite'] = stats.get('res_infinite', 0)+1
            continue
        a1t = np.trim_zeros(a1, 'b')
        vs = np.roots(a1t[::-1]) if len(a1t) > 1 else []
        if len(vs) == 0:
            out.append((u0, None)); continue
        v0 = min(vs, key=lambda z: abs(NP.polyval(z, b1)))
        if abs(np.real(v0)) > 10*(1+max(abs(vlo), abs(vhi))):
            if stats is not None:                     # far outside the segment parameter range
                stats['res_outside'] = stats.get('res_outside', 0)+1
            continue
        if abs(np.imag(v0)) > 1e-6*(1+abs(v0)):
            if stats is not None:                     # common root at complex v: no real root crosses / merges
                stats['res_complex_v'] = stats.get('res_complex_v', 0)+1
            continue
        u1, v1, ok = newton2(A, B, u0, float(np.real(v0)))
        if ok and abs(u1-u0) < 1e-6:
            if vlo-1e-9 <= v1 <= vhi+1e-9 and ulo-1e-12 <= u1 <= uhi+1e-12:
                out.append((u1, v1))
            elif stats is not None:
                stats['res_outside'] = stats.get('res_outside', 0)+1
        else:
            out.append((u0, None))
            if stats is not None:
                stats['res_unpolished'] = stats.get('res_unpolished', 0)+1
    return out


# ================================================================================================ segment parametrisation
class SegPar:
    """line: x = h (1 + u), u in [-1, 1]; arc: u = tan((phi - phi_mid) / 2) = tan(sense (x - len/2) / (2 R))."""

    def __init__(self, g):
        self.g = g; self.len = g['len']; self.line = g['type'] == 'line'
        if self.line:
            self.h = g['len']/2
            self.lo, self.hi = -1.0, 1.0
        else:
            R, sg = g['R'], g['sense']
            self.R, self.sg = R, sg
            phm = g['phi0']+sg*g['len']/(2*R)
            self.em = np.array([math.cos(phm), math.sin(phm)]); self.ep = np.array([-math.sin(phm), math.cos(phm)])
            q = math.tan(g['len']/(4*R))
            self.lo, self.hi = -q, q

    def x2u(self, x):
        if self.line:
            return x/self.h-1.0
        return math.tan(self.sg*(x-self.len/2)/(2*self.R))

    def u2x(self, u):
        if self.line:
            return self.h*(1.0+u)
        return self.len/2+self.sg*2*self.R*math.atan(u)

    def _var(self, coefs, axis, den):
        c = np.asarray(coefs, float)
        N = c[:, None] if axis == 0 else c[None, :]
        return RP(N, den if axis == 0 else 0, den if axis == 1 else 0)

    def lin(self, axis, scale):
        """scale * u as RP in the given variable."""
        return self._var([0.0, scale], axis, 0)

    def E(self, axis):                                # e(phi) on the arc
        return tuple(self._var([self.em[i], 2*self.ep[i], -self.em[i]], axis, 1) for i in (0, 1))

    def Ep(self, axis):                               # e_perp(phi) = (-sin phi, cos phi)
        return tuple(self._var([self.ep[i], -2*self.em[i], -self.ep[i]], axis, 1) for i in (0, 1))


COND_ORDER = ('depth', 'fov+', 'fov-', 'facing', 'inc', 'dof+', 'dof-')


def base_polys(S, k, j, PAR):
    """U = (S - cam).t_c, V = -(S - cam).n_c (depth), Wn = (S - cam).n_S as RP in (u, v): camera centred on segment k
    (parameter u), footprint point on segment j (parameter v)."""
    gk, gj = S.segs[k], S.segs[j]
    pk, pj = PAR[k], PAR[j]
    if pj.line:
        Q0 = gj['P']+pj.h*gj['t']; tj, nj = gj['t'], gj['n']
        sv = pj.lin(1, pj.h)

        def q_dot(X, Y):                              # (S - X) . Y
            return vdot(Q0-X, Y)+vdot(tj, Y)*sv

        def q_n(X):                                   # (S - X) . nS (constant on a line)
            return float((gj['P']-X)@nj)

        def dir_n(Y):                                 # Y . nS
            return vdot(Y, nj)
    else:
        F = pj.E(1); Cj, Rj, nuj = gj['C'], gj['R'], gj['nu']

        def q_dot(X, Y):
            return vdot(Cj-X, Y)+Rj*vdot(F, Y)

        def q_n(X):
            return nuj*(vdot(Cj-X, F)+Rj)

        def dir_n(Y):
            return nuj*vdot(Y, F)
    if pk.line:
        tk, nk = gk['t'], gk['n']
        cam0 = gk['P']+pk.h*tk+WD*nk
        cu = pk.lin(0, pk.h)
        U = q_dot(cam0, tk)-cu
        V = -_as_rp(q_dot(cam0, nk))
        Wn = q_n(cam0)-cu*dir_n(tk)
    else:
        E, Ep = pk.E(0), pk.Ep(0)
        Ck, nuk = gk['C'], gk['nu']
        Rp = gk['R']+nuk*WD
        U = gk['sense']*q_dot(Ck, Ep)
        V = nuk*Rp-nuk*q_dot(Ck, E)
        Wn = q_n(Ck)-Rp*dir_n(E)
    return _as_rp(U), _as_rp(V), _as_rp(Wn)


def cond_polys(S, foot, k, j, PAR):
    """numerators G_X(u, v) of every footprint condition (>= 0 good) for a normal view centred on segment k (parameter
    u) at a footprint point on segment j (parameter v). Same constants as v2 StripFoot._good."""
    U, V, Wn = base_polys(S, k, j, PAR)
    B = foot.B
    out = {}
    out['depth'] = V-(B/TANV-1e-12)
    out['fov+'] = TANU*V-U
    out['fov-'] = TANU*V+U
    out['facing'] = -Wn-1e-12
    if foot.c2 is not None:
        out['inc'] = Wn*Wn-foot.c2*(U*U+V*V+B*B)
    if foot.dof is not None:
        out['dof+'] = (foot.dof+WD)-V
        out['dof-'] = V-(WD-foot.dof)
    return {k_: trim(v.lift(v.a, v.b)) for k_, v in out.items()}


# ================================================================================================ exact reach pieces
class XP:
    """one piece of l (dirn -1) or r (dirn +1) on centre segment k: binding identity key = (hop, condition) constant.
    kind 'root': value = A0 + x_j(v) - dirn m with G_X(u, v) = 0; 'const': value constant; 'lin': value = c + off."""
    __slots__ = ('a', 'b', 'k', 'dirn', 'key', 'kind', 'j', 'X', 'N', 'A0', 'off', 'const', 'crits', 'va', 'vb', 'ca',
                 'cb', 'vmin', 'vmax', 'R')

    def inv(self, p):
        """centres c in (a, b) with value(c) = p: roots of the univariate polynomial G_X(u, v(p + dirn m)) in u."""
        if self.kind == 'const':
            return []
        if self.kind == 'lin':
            c = p-self.off
            return [c] if self.a < c < self.b else []
        R = self.R
        y = p+self.dirn*MARGIN_POS-self.A0
        pj = R.PAR[self.j]
        if y < -1e-12 or y > pj.len+1e-12:
            return []
        v = pj.x2u(min(max(y, 0.0), pj.len))
        pk = R.PAR[self.k]; s0 = R.S.segs[self.k]['s0']
        ua, ub = pk.x2u(self.a-s0), pk.x2u(self.b-s0)
        lo, hi = min(ua, ub), max(ua, ub)
        out = []
        for u in proots(at_v(self.N, v), lo, hi, slack=1e-12):
            c = s0+pk.u2x(u)
            if self.a-1e-12 <= c <= self.b+1e-12:
                out.append(min(max(c, self.a), self.b))
        R.stats['inv_calls'] = R.stats.get('inv_calls', 0)+1
        return out


class ExactReach:
    """l(c), r(c) on the strip as exact pieces (see the module docstring)."""

    def __init__(self, S, foot):
        self.S, self.foot = S, foot
        self.PAR = [SegPar(g) for g in S.segs]
        self.n = len(S.segs)
        self._cp, self._ev, self._cr = {}, {}, {}
        self.stats = dict(E1=0, E2=0, E3=0, E4=0, cap=0)
        self.n_ext = 0

    def ext(self, c, dirn):
        self.n_ext += 1
        v, i = (self.foot.r(c) if dirn > 0 else self.foot.l(c))
        return v, i

    def conds(self, k, j):
        if (k, j) not in self._cp:
            self._cp[(k, j)] = cond_polys(self.S, self.foot, k, j, self.PAR)
        return self._cp[(k, j)]

    def events(self, k, j):
        """identity-change candidates (u values on segment k) from footprint segment j: E1-E4."""
        if (k, j) in self._ev:
            return self._ev[(k, j)]
        pk, pj = self.PAR[k], self.PAR[j]
        G = self.conds(k, j)
        names = [x for x in COND_ORDER if x in G]
        us = []
        st = self.stats
        for X in names:
            N = G[X]
            for v in (pj.lo, pj.hi):
                r = proots(at_v(N, v), pk.lo, pk.hi); us += r; st['E1'] += len(r)
            if j == k:
                r = proots(diag(N), pk.lo, pk.hi); us += r; st['E2'] += len(r)
            if N.shape[1] >= 3 and N.shape[0] >= 2:
                r = [u for u, v in common_roots(N, d_v(N), pk.lo, pk.hi, pj.lo, pj.hi, st)]; us += r; st['E3'] += len(r)
        for a in range(len(names)):
            for b in range(a+1, len(names)):
                A, B = G[names[a]], G[names[b]]
                if A.shape[0] == 1 and B.shape[0] == 1:
                    continue                          # neither depends on the centre: roots never move
                r = [u for u, v in common_roots(A, B, pk.lo, pk.hi, pj.lo, pj.hi, st)]; us += r; st['E4'] += len(r)
        self._ev[(k, j)] = sorted(us)
        return self._ev[(k, j)]

    def crits(self, k, j, X):
        """(u, v) with G_X = dG_X/du = 0 (dr/dc = 0 on a piece bound by X on segment j)."""
        key = (k, j, X)
        if key not in self._cr:
            N = self.conds(k, j)[X]
            if N.shape[0] <= 1:
                self._cr[key] = []                    # G_X free of u: the reach is constant
            else:
                pk, pj = self.PAR[k], self.PAR[j]
                self._cr[key] = common_roots(N, trim(d_u(N)), pk.lo, pk.hi, pj.lo, pj.hi, self.stats)
        return self._cr[key]

    def _inner(self, c0, toward, key, dirn, a, b):
        """first floating-point centre inside the piece (from c0 toward +-1) whose identity is key -> (c, value)."""
        d = 4*np.spacing(max(abs(c0), 1e-3))
        while d < (b-a)/2:
            c = c0+toward*d
            v, i = self.ext(c, dirn)
            if i[:2] == key:
                return c, v
            d *= 8
        c = (a+b)/2
        return c, self.ext(c, dirn)[0]

    def pieces(self, k, dirn):
        S, g, pk, n = self.S, self.S.segs[k], self.PAR[k], self.n
        evs = set()

        def add(h):
            jj = k+dirn*h; j = jj % n
            for u in self.events(k, j):
                evs.add(min(max(g['s0']+pk.u2x(u), g['s0']), g['s1']))
            A = S.s0[j]+(jj//n)*S.L; B = A+S.segs[j]['len']
            e = B-CAP if dirn > 0 else A+CAP
            if g['s0'] < e < g['s1']:
                evs.add(e); self.stats['cap'] += 1
        hops = 1
        add(0)
        while True:
            cuts = sorted(x for x in set([g['s0'], g['s1']]) | evs if g['s0'] <= x <= g['s1'])
            pcs, need = [], hops
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b <= a:
                    continue
                v, i = self.ext(0.5*(a+b), dirn)
                pcs.append((a, b, i[:2]))
                need = max(need, i[0]+1)
            if need <= hops:
                break
            for h in range(hops, need):
                add(h)
            hops = need
        out = []
        for a, b, key in pcs:
            out.append(self._make(k, dirn, a, b, key))
        return out

    def _make(self, k, dirn, a, b, key):
        S, n, m = self.S, self.n, MARGIN_POS
        q = XP()
        q.a, q.b, q.k, q.dirn, q.key, q.R = a, b, k, dirn, key, self
        hop, tag = key
        jj = k+dirn*hop; q.j = jj % n
        q.A0 = S.s0[q.j]+(jj//n)*S.L
        q.N = None; q.X = None; q.crits = []
        if tag == 'entry':
            if hop == 0:
                q.kind, q.off = 'lin', -dirn*m
            else:
                q.kind = 'const'; q.const = (q.A0 if dirn > 0 else q.A0+S.segs[q.j]['len'])-dirn*m
        elif tag == 'cap':
            q.kind, q.off = 'lin', dirn*CAP-dirn*m
        elif tag == 'end':
            q.kind = 'const'; q.const = (q.A0+S.segs[q.j]['len'] if dirn > 0 else q.A0)-dirn*m
        else:
            q.kind, q.X = 'root', tag
            q.N = self.conds(k, q.j)[tag]
        q.ca, q.va = self._inner(a, +1, key, dirn, a, b)
        q.cb, q.vb = self._inner(b, -1, key, dirn, a, b)
        if q.kind == 'root':
            pk, pj = self.PAR[k], self.PAR[q.j]
            s0 = S.segs[k]['s0']
            for u, v in self.crits(k, q.j, tag):
                c = s0+pk.u2x(u)
                if not (q.ca < c < q.cb):
                    continue
                val, i = self.ext(c, dirn)
                if i[:2] != key:
                    self.stats['crit_other_identity'] = self.stats.get('crit_other_identity', 0)+1
                    continue
                if v is not None and abs(val+dirn*m-(q.A0+pj.u2x(v))) > 1e-9:
                    self.stats['crit_other_root'] = self.stats.get('crit_other_root', 0)+1
                    continue
                q.crits.append((c, val)); self.stats['crit_used'] = self.stats.get('crit_used', 0)+1
        vals = [q.va, q.vb]+[v for c, v in q.crits]
        q.vmin, q.vmax = min(vals), max(vals)
        return q

    def all_pieces(self, dirn):
        out = []
        for k in range(self.n):
            out += self.pieces(k, dirn)
        return sorted(out, key=lambda q: q.a)

    def value(self, q, c):
        """exact value at a centre inside piece q (closed form extent)."""
        return self.ext(c, q.dirn)[0]


# ================================================================================================ greedy with exact pieces
class CoverX(V2.Cover):
    """v2 Cover (window, greedy, iterate, circular) on exact pieces. Cells = refinement of the l pieces, r pieces and F.
    Per cell: end centres (first floats inside where both identities hold), exact values there and at the dr/dc = 0
    roots; rho / next_coverable from the polynomial inverses + exact midpoint tests."""

    def __init__(self, Lp, Rp, F, L, closed, R):
        self.L, self.closed, self.R = L, closed, R
        self.F = iv_norm(F)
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
            cL = max(lq.ca if u == lq.a else u, rq.ca if u == rq.a else u)
            cR = min(lq.cb if v == lq.b else v, rq.cb if v == rq.b else v)
            if cR < cL:
                cL = cR = m
            d = dict(lq=lq, rq=rq, cL=cL, cR=cR, lL=self.l(cL), rL=self.r(cL), lR=self.l(cR), rR=self.r(cR),
                     rc=[(c, v_) for c, v_ in rq.crits if cL < c < cR], lc=[(c, v_) for c, v_ in lq.crits if cL < c < cR])
            rv = [d['rL'], d['rR']]+[v_ for _, v_ in d['rc']]; lv = [d['lL'], d['lR']]+[v_ for _, v_ in d['lc']]
            d.update(rmin=min(rv), rmax=max(rv), lmin=min(lv), lmax=max(lv))
            cells.append((u, v, d))
        self.cells = cells
        self.cu = np.array([c[0] for c in cells])
        self.hmax = max([abs(q.vmax-q.a) for q in Lp+Rp]+[abs(q.vmin-q.b) for q in Lp+Rp])+1e-3
        self.n_rho = 0

    def r(self, c):
        return self.R.ext(c, +1)[0]

    def l(self, c):
        return self.R.ext(c, -1)[0]

    def _sub(self, d, pl, use_r):
        """partition points of [cL, cR] from l = pl (and r = pl)."""
        xs = [d['cL'], d['cR']]+[c for c in d['lq'].inv(pl) if d['cL'] < c < d['cR']]
        if use_r:
            xs += [c for c in d['rq'].inv(pl) if d['cL'] < c < d['cR']]
        return sorted(set(xs))

    def rho(self, p):
        """max r(c) over allowed c with l(c) <= p <= r(c) -> (value, c) or None (exact values)."""
        self.n_rho += 1
        cand = sorted(self._window(p-self.hmax, p+self.hmax), key=lambda t: -(t[0][2]['rmax']+t[1]))
        best = None
        for (u, v, d), sh in cand:
            if best is not None and d['rmax']+sh < best[0]-1e-13:
                break                                     # (equal reaches still examined: ties -> smallest centre)
            pl = p-sh
            if d['lmin'] > pl+1e-13 or d['rmax'] < pl-1e-13:
                continue
            ends = {d['cL']: (d['lL'], d['rL']), d['cR']: (d['lR'], d['rR'])}
            if d['lmax'] <= pl+1e-13 and d['rmin'] >= pl-1e-13:
                segs = [(d['cL'], d['cR'])]
            else:
                xs = self._sub(d, pl, True)
                segs = []
                for a_, b_ in zip(xs[:-1], xs[1:]):
                    mid = (a_+b_)/2
                    if b_ > a_ and self.l(mid) <= pl+1e-13 and self.r(mid) >= pl-1e-13:
                        segs.append((a_, b_))
                if len(xs) == 1 and ends[xs[0]][0] <= pl+1e-13 and ends[xs[0]][1] >= pl-1e-13:
                    segs.append((xs[0], xs[0]))
            for a_, b_ in segs:
                pts = [a_, b_]+[c for c, _ in d['rc'] if a_ < c < b_]
                for c in pts:
                    if c in ends:
                        lv, rv = ends[c]
                    else:
                        lv, rv = self.l(c), self.r(c)
                        crit = [v_ for c_, v_ in d['rc'] if c_ == c]
                        if crit:
                            rv = crit[0]
                    if lv > pl+1e-13 or rv < pl-1e-13:
                        continue
                    if best is None or rv+sh > best[0]+1e-13 or (rv+sh >= best[0]-1e-13 and c+sh < best[1]):
                        best = (rv+sh, c+sh)                  # ties (1e-13 m): the smallest centre
        return best

    def next_coverable(self, p, r):
        best = r
        for (u, v, d), sh in self._window(p, r+self.hmax):
            pl = p-sh
            if d['lmax'] <= pl:
                continue
            ends = {d['cL']: d['lL'], d['cR']: d['lR']}
            xs = self._sub(d, pl, False)
            for a_, b_ in zip(xs[:-1], xs[1:]):
                if b_ <= a_ or self.l((a_+b_)/2) <= pl:
                    continue
                for c in [a_, b_]+[c_ for c_, _ in d['lc'] if a_ < c_ < b_]:
                    val = ends[c] if c in ends else self.l(c)
                    val += sh
                    if p < val < best:
                        best = val
        return best


# ================================================================================================ footprint width range
def _jac(par, axis):
    """dx/du of a segment parameter as (numerator RP, denominator RP): line h / 1, arc 2 R sense / (1 + u^2)."""
    one = np.array([1.0]); D = np.array([1.0, 0.0, 1.0])
    if par.line:
        return np.array([par.h]), one
    return np.array([2*par.R*par.sg]), D


def _outer_u(a, axis):
    """1D polynomial in the centre (axis 0) or footprint (axis 1) variable -> 2D array."""
    return a[:, None] if axis == 0 else a[None, :]


def slope_eq(R, q, kappa):
    """M_kappa(u, v): value'(c) = kappa on the curve G = 0  <=>  G_u Jv + kappa G_v Ju = 0 (denominators cleared)."""
    N = q.N
    pk, pj = R.PAR[q.k], R.PAR[q.j]
    jun, jud = _jac(pk, 0); jvn, jvd = _jac(pj, 1)
    t1 = conv2(conv2(d_u(N), _outer_u(jvn, 1)), _outer_u(jud, 0))
    t2 = conv2(conv2(d_v(N), _outer_u(jun, 0)), _outer_u(jvd, 1))*kappa
    out = np.zeros((max(t1.shape[0], t2.shape[0]), max(t1.shape[1], t2.shape[1])))
    out[:t1.shape[0], :t1.shape[1]] += t1; out[:t2.shape[0], :t2.shape[1]] += t2
    scale = max(np.abs(t1).max(), np.abs(t2).max(), 1e-300)
    return out, scale


def slope_class(R, q):
    """'0' value constant on the piece, '1' value = c + const (exactly), 'g' general."""
    if q.kind == 'const':
        return '0'
    if q.kind == 'lin':
        return '1'
    if q.N.shape[0] == 1:
        return '0'
    if q.j == q.k:
        return '1'                                     # same segment: translation / rotation invariance, value = c + const
    M, sc = slope_eq(R, q, 1.0)                        # value' = 1  <=>  G_u Jv + G_v Ju = 0
    if np.abs(M).max() <= 1e-12*sc:
        return '1'
    return 'g'


def mul3(A, B):
    """A(u, v1) * B(u, v2) -> C[i, j1, j2]."""
    C = np.zeros((A.shape[0]+B.shape[0]-1, A.shape[1], B.shape[1]))
    for i in range(A.shape[0]):
        for i2 in range(B.shape[0]):
            C[i+i2] += np.outer(A[i], B[i2])
    return C


def _sylv_det(a, b):
    """Sylvester determinants of batches of univariate polynomials (ascending coefficients, last axis)."""
    ma, mb = a.shape[-1]-1, b.shape[-1]-1
    m = ma+mb
    M = np.zeros(a.shape[:-1]+(m, m), complex)
    for i in range(mb):
        M[..., i, i:i+ma+1] = a[..., ::-1]
    for i in range(ma):
        M[..., mb+i, i:i+mb+1] = b[..., ::-1]
    return np.linalg.det(M)


def nested_resultant(G1, G2, M):
    """Res_v2(Res_v1(G1(u, v1), M(u, v1, v2)), G2(u, v2)) as ascending coefficients in u (evaluation on |u| = 1 and
    |v2| = 1, Sylvester determinants, FFT twice). -> (coef, degree bound)."""
    d1u, e1 = G1.shape[0]-1, G1.shape[1]-1
    d2u, e2 = G2.shape[0]-1, G2.shape[1]-1
    dmu, mv1, mv2 = M.shape[0]-1, M.shape[1]-1, M.shape[2]-1
    if e1 == 0 or e2 == 0 or mv1 == 0:
        return None, 0
    degR1v2 = e1*mv2                                   # Res_v1(G1, M) degree in v2
    degR1u = d1u*mv1+dmu*e1
    D = degR1u*e2+d2u*degR1v2
    n = 16
    while n <= D+2:
        n *= 2
    nv = 8
    while nv <= degR1v2+2:
        nv *= 2
    z = np.exp(2j*math.pi*np.arange(n)/n); w = np.exp(2j*math.pi*np.arange(nv)/nv)
    g1 = (z[:, None]**np.arange(d1u+1))@G1                       # (n, e1+1)
    g2 = (z[:, None]**np.arange(d2u+1))@G2                       # (n, e2+1)
    mz = np.einsum('ki,ijl->kjl', z[:, None]**np.arange(dmu+1), M)   # (n, mv1+1, mv2+1)
    mw = np.einsum('kjl,ml->kmj', mz, w[:, None]**np.arange(mv2+1))  # (n, nv, mv1+1): M at (z_k, ., w_m)
    r1 = _sylv_det(np.broadcast_to(g1[:, None, :], (n, nv, e1+1)), mw)  # (n, nv)
    c1 = np.fft.fft(r1, axis=1)/nv                                 # coefficients in v2
    R1 = c1[:, :degR1v2+1]
    if degR1v2 == 0:
        vals = R1[:, 0]**e2
    else:
        vals = _sylv_det(R1, g2)
    c = np.fft.fft(vals)/n
    return c[:D+1].real, D


def newton3(G1, G2, M, u, v1, v2, it=40):
    """Newton on G1(u, v1) = G2(u, v2) = M(u, v1, v2) = 0."""
    def m_eval(u, v1, v2):
        P = np.einsum('i,ijl->jl', u**np.arange(M.shape[0]), M)
        return (v1**np.arange(M.shape[1]))@P@(v2**np.arange(M.shape[2]))
    G1u, G1v, G2u, G2v = d_u(G1), d_v(G1), d_u(G2), d_v(G2)
    Mu = M[1:]*np.arange(1, M.shape[0])[:, None, None] if M.shape[0] > 1 else np.zeros((1,)+M.shape[1:])
    Mv1 = M[:, 1:]*np.arange(1, M.shape[1])[None, :, None] if M.shape[1] > 1 else np.zeros((M.shape[0], 1, M.shape[2]))
    Mv2 = M[:, :, 1:]*np.arange(1, M.shape[2])[None, None, :] if M.shape[2] > 1 else np.zeros(M.shape[:2]+(1,))
    s1, s2, s3 = np.abs(G1).max(), np.abs(G2).max(), np.abs(M).max()
    for _ in range(it):
        F = np.array([ev2(G1, u, v1), ev2(G2, u, v2), m_eval(u, v1, v2)])
        J = np.array([[ev2(G1u, u, v1), ev2(G1v, u, v1), 0.0],
                      [ev2(G2u, u, v2), 0.0, ev2(G2v, u, v2)],
                      [m_eval(u, v1, v2) if False else 0.0, 0.0, 0.0]])
        def me(A, u_, a_, b_):
            P = np.einsum('i,ijl->jl', u_**np.arange(A.shape[0]), A)
            return (a_**np.arange(A.shape[1]))@P@(b_**np.arange(A.shape[2]))
        J[2] = [me(Mu, u, v1, v2), me(Mv1, u, v1, v2), me(Mv2, u, v1, v2)]
        try:
            st = np.linalg.solve(J, F)
        except np.linalg.LinAlgError:
            return u, v1, v2, False
        if not np.all(np.isfinite(st)) or np.abs(st).sum() > 0.5:
            return u, v1, v2, False
        u, v1, v2 = u-st[0], v1-st[1], v2-st[2]
        if np.abs(st).sum() <= 1e-15*(1+abs(u)+abs(v1)+abs(v2)):
            break
    F = [abs(ev2(G1, u, v1))/s1, abs(ev2(G2, u, v2))/s2, abs(m_eval(u, v1, v2))/s3]
    return u, v1, v2, max(F) <= 1e-10


def width_range(R, Lp, Rp, L):
    """exact range of w(c) = r(c) - l(c) over [0, L): cells of the l / r refinement; candidates = cell ends (first floats
    inside), w' = 0 roots: one side slope 0 / 1 -> Res_v(G, M_kappa); both general -> nested resultant."""
    C = CoverX(Lp, Rp, [[0.0, L]], L, True, R)
    st = dict(cells=len(C.cells), classes={}, single=0, nested=0, nested_deg_max=0, roots=0, roots_used=0,
              unpolished=0)
    wmin, wmax = np.inf, -np.inf
    arg = {}
    for u_, v_, d in C.cells:
        lq, rq = d['lq'], d['rq']
        cl, cr = slope_class(R, lq), slope_class(R, rq)
        st['classes'][cl+cr] = st['classes'].get(cl+cr, 0)+1
        cands = [(d['cL'], d['rL']-d['lL']), (d['cR'], d['rR']-d['lR'])]
        cs = []
        if cl == 'g' and cr != 'g' or cr == 'g' and cl != 'g':
            q, other = (lq, cr) if cl == 'g' else (rq, cl)
            kappa = 0.0 if other == '0' else 1.0
            M, sc = slope_eq(R, q, kappa)
            pk, pj = R.PAR[q.k], R.PAR[q.j]
            st['single'] += 1
            for u, v in common_roots(q.N, trim(M), pk.lo, pk.hi, pj.lo, pj.hi):
                cs.append(R.S.segs[q.k]['s0']+pk.u2x(u))
                if v is None:
                    st['unpolished'] += 1
        elif cl == 'g' and cr == 'g':
            k = rq.k
            pk, p1, p2 = R.PAR[k], R.PAR[rq.j], R.PAR[lq.j]
            G1, G2 = rq.N, lq.N
            j1n, j1d = _jac(p1, 1); j2n, j2d = _jac(p2, 1)
            Bp, Dp = d_v(G2), d_v(G1)
            # r' = l'  <=>  G1_u Jv1 G2_v2 - G2_u Jv2 G1_v1 = 0 (Ju cancels); denominators (1+v1^2)(1+v2^2) cleared
            T1 = mul3(conv2(d_u(G1), _outer_u(j1n, 1)), conv2(Bp, _outer_u(j2d, 1)))
            T2 = mul3(conv2(Dp, _outer_u(j1d, 1)), conv2(d_u(G2), _outer_u(j2n, 1)))
            sh = tuple(max(a, b) for a, b in zip(T1.shape, T2.shape))
            M3 = np.zeros(sh); M3[:T1.shape[0], :T1.shape[1], :T1.shape[2]] += T1
            M3[:T2.shape[0], :T2.shape[1], :T2.shape[2]] -= T2
            sc = max(np.abs(T1).max(), np.abs(T2).max())
            if np.abs(M3).max() <= 1e-12*sc:
                pass                                                               # r' = l' everywhere: w constant
            else:
                M3[np.abs(M3) < TRIM*np.abs(M3).max()] = 0.0
                coef, D = nested_resultant(G1, G2, M3)
                st['nested'] += 1; st['nested_deg_max'] = max(st['nested_deg_max'], D)
                if coef is not None:
                    s0 = R.S.segs[k]['s0']
                    ua, ub = pk.x2u(d['cL']-s0), pk.x2u(d['cR']-s0)
                    for u in proots(coef, min(ua, ub), max(ua, ub), tol_im=1e-4):
                        a1 = at_u(G1, u); a2 = at_u(G2, u)
                        r1 = np.roots(np.trim_zeros(a1, 'b')[::-1]) if len(np.trim_zeros(a1, 'b')) > 1 else [0.0]
                        r2 = np.roots(np.trim_zeros(a2, 'b')[::-1]) if len(np.trim_zeros(a2, 'b')) > 1 else [0.0]
                        best = None
                        for x1 in r1:
                            for x2 in r2:
                                P = np.einsum('i,ijl->jl', u**np.arange(M3.shape[0]), M3)
                                val = abs((np.real(x1)**np.arange(M3.shape[1]))@P@(np.real(x2)**np.arange(M3.shape[2])))
                                if best is None or val < best[0]:
                                    best = (val, float(np.real(x1)), float(np.real(x2)))
                        u1, v1, v2, ok = newton3(G1, G2, M3, u, best[1], best[2])
                        uu = u1 if ok and abs(u1-u) < 1e-6 else u
                        if not ok:
                            st['unpolished'] += 1
                        cs.append(s0+pk.u2x(uu))
        st['roots'] += len(cs)
        for c in cs:
            if d['cL'] < c < d['cR']:
                rv, ri = R.ext(c, +1); lv, li = R.ext(c, -1)
                if ri[:2] == rq.key and li[:2] == lq.key:
                    cands.append((c, rv-lv)); st['roots_used'] += 1
        for c, w in cands:
            if w > wmax:
                wmax = w; arg['max'] = c
            if w < wmin:
                wmin = w; arg['min'] = c
    st['argmin'], st['argmax'] = arg.get('min'), arg.get('max')
    return wmin, wmax, st


# ================================================================================================ member footprint (cylinder)
def _quad_roots(A, B, C):
    """real roots of A x^2 + B x + C (stable, closed form)."""
    if abs(A) < 1e-300:
        return [] if abs(B) < 1e-300 else [-C/B]
    disc = B*B-4*A*C
    if disc < 0:
        return []
    q = -0.5*(B+math.copysign(math.sqrt(disc), B))
    return sorted([q/A, C/q]) if q != 0 else [-B/(2*A)]


def _cos_bound_c(wn0, wn1, w200, w21, Cc):
    """c with -wn(c) = Cc sqrt(w20(c)), -wn > 0 (wn = wn0 + wn1 c, w20 = w200 + w21 c), cancellation-free: with
    y = -wn > 0, w20 = P + Q y and y^2 - Cc^2 Q y - Cc^2 P = 0 (positive root, stable form)."""
    P = w200-w21*wn0/wn1; Q = -w21/wn1
    a2 = Cc*Cc
    disc = a2*a2*Q*Q+4*a2*P
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    y = (a2*Q+sq)/2 if a2*Q >= 0 else 2*a2*P/(sq-a2*Q)
    if y <= 0:
        return None
    return -(y+wn0)/wn1


def cyl_rect_exact(R, convex, inc, dof, m=MARGIN_POS):
    """max (a - m)(b - m) over v1 cyl_ok(R, convex, a, b, inc, dof) (unrolled rectangle |s| <= a, |z| <= b), exact:
    b_max(a) = min of closed forms (z limit at the centre / at the side, incidence at the centre / at the side),
    a_max from the a-only conditions (closed form), kinks between the b limits closed form (quadratic in cos theta);
    on each smooth part the stationarity (b - m) + (a - m) b'(a) = 0 contains theta and cos(theta): transcendental,
    NUMERICAL (Brent, bracketed by the sign of A' at the part ends; A'' < 0 checked at the root)."""
    from scipy.optimize import brentq
    Ci = (math.cos(math.radians(inc))-1e-12) if inc is not None else None
    if convex:
        D = R+WD
        depth = lambda c: D-R*c; wn = lambda c: R-D*c; w20 = lambda c: R*R+D*D-2*R*D*c
        dep1, wn1, w21 = -R, -D, -2*R*D                 # d/dc
    else:
        k = R-WD
        depth = lambda c: R*c-k; wn = lambda c: -(R-k*c); w20 = lambda c: R*R+k*k-2*R*k*c
        dep1, wn1, w21 = R, k, -2*R*k
        if k > 0 and inc is not None:
            raise NotImplementedError('interior incidence candidate (R > WD) not needed here')
    dep0, wn0, w200 = depth(0.0), wn(0.0), w20(0.0)    # constant parts: f(c) = f0 + f1 c
    # b limits as functions of c = cos(theta): ('const', value) or ('tv' | 'inc' | 'face', ...)
    lims = [('tv0', lambda c: WD*TANV+1e-12)]
    lims.append(('tv', lambda c: TANV*depth(c)+1e-12))
    for name, Cc in (('face', 1e-9),)+((('inc', Ci),) if Ci is not None else ()):
        lims.append((name+'0', lambda c, Cc=Cc: math.sqrt(max(WD*WD/(Cc*Cc)-WD*WD, 0.0))))
        lims.append((name, lambda c, Cc=Cc: math.sqrt(wn(c)**2/(Cc*Cc)-w20(c)) if wn(c) < 0 and wn(c)**2/(Cc*Cc)-w20(c) >= 0 else -1.0))
    lims.append(('cap', lambda c: 0.2))                # v1 bisection range
    # a-only conditions at (theta, 0): boundary roots in c (closed form), a_max = first failure from theta = 0
    def a_ok(c):
        s = math.sqrt(max(0.0, 1-c*c)); dp = depth(c)
        if dp <= 0 or R*s > dp*TANU+1e-12:
            return False
        ca = -wn(c)/math.sqrt(w20(c))
        if ca <= 1e-9 or (Ci is not None and ca < Ci):
            return False
        if dof is not None and abs(dp-WD) > dof+1e-12:
            return False
        return True
    cb = []                                             # boundary candidates in c
    # FOV: R sin = TANU depth + 1e-12 -> square: R^2 (1 - c^2) = (TANU (dep0 + dep1 c) + 1e-12)^2
    t0, t1 = TANU*dep0+1e-12, TANU*dep1
    cb += _quad_roots(-R*R-t1*t1, -2*t0*t1, R*R-t0*t0)
    for Cc in (1e-9,)+((Ci,) if Ci is not None else ()):  # -wn = Cc sqrt(w20)
        c_ = _cos_bound_c(wn0, wn1, w200, w21, Cc)
        if c_ is not None:
            cb.append(c_)
    if dof is not None:
        cb += [1-(dof+1e-12)/R]                          # |depth - WD| = R (1 - c) = dof
    cb += [-dep0/dep1]
    amax_v1 = R*math.pi/2*0.999
    c_lo = math.cos(amax_v1/R)
    cs = sorted(set(c for c in cb if c_lo < c < 1.0), reverse=True)  # decreasing c = increasing theta
    c_max = c_lo
    prev = 1.0
    for c in cs+[c_lo]:
        mid = (prev+c)/2
        if not a_ok(mid):
            c_max = prev; break
        prev = c
    else:
        c_max = c_lo
    th_max = math.acos(c_max); a_max = R*th_max
    # kinks between the b limits (closed form in c)
    kc = []
    K_tv0 = WD*TANV+1e-12
    kc += [((K_tv0-1e-12)/TANV-dep0)/dep1]              # tv = tv0
    fl = [(n_, Cc) for n_, Cc in (('face', 1e-9), ('inc', Ci)) if Cc is not None]
    for n_, Cc in fl:
        # f(c) = wn^2 / Cc^2 - w20 = q2 c^2 + q1 c + q0
        q2, q1, q0 = wn1*wn1/(Cc*Cc), 2*wn0*wn1/(Cc*Cc)-w21, wn0*wn0/(Cc*Cc)-w200
        for K in (K_tv0, math.sqrt(max(WD*WD/(Cc*Cc)-WD*WD, 0.0)), 0.2):
            kc += _quad_roots(q2, q1, q0-K*K)
        # tv = inc: (TANV (dep0 + dep1 c) + 1e-12)^2 = f(c)
        u0, u1 = TANV*dep0+1e-12, TANV*dep1
        kc += _quad_roots(q2-u1*u1, q1-2*u0*u1, q0-u0*u0)
    kc += [((0.2-1e-12)/TANV-dep0)/dep1]
    ks = sorted(set([m]+[R*math.acos(c) for c in kc if c_max < c < 1.0 and R*math.acos(c) > m]+[a_max]))
    bmax = lambda a: min(f(math.cos(a/R)) for _, f in lims)
    act = lambda a: min(lims, key=lambda t: t[1](math.cos(a/R)))[0]
    h = 1e-7*R

    def dA(a, name):
        """A'(a) = (b - m) + (a - m) b'(a) on the part where limit 'name' is active (analytic derivative)."""
        th = a/R; c, s = math.cos(th), math.sin(th)
        f = dict(lims)[name]; b = f(c)
        if name in ('tv0', 'cap', 'inc0', 'face0'):
            db = 0.0
        elif name == 'tv':
            db = TANV*dep1*(-s)/R
        else:
            Cc = Ci if name == 'inc' else 1e-9
            fc = wn(c)**2/(Cc*Cc)-w20(c); dfc = 2*wn(c)*wn1/(Cc*Cc)-w21
            if fc <= 0:
                return -math.inf                         # the limit reaches 0 with infinite slope
            db = dfc*(-s)/(2*math.sqrt(fc))/R
        return (b-m)+(a-m)*db
    best = (-1.0, None, None); parts = []
    for lo, hi in zip(ks[:-1], ks[1:]):
        if hi-lo <= 0:
            continue
        name = act((lo+hi)/2)
        cand = [lo, hi]
        g0, g1 = dA(lo+1e-15*(hi-lo), name), dA(hi-1e-15*(hi-lo), name)
        root = None
        if g0 > 0 > g1:
            root = brentq(lambda a: dA(a, name), lo, hi, xtol=1e-16, rtol=4e-16, maxiter=200)
            cand.append(root)
            # check: A'' < 0 at the root (finite difference of the exact A', check only)
            d2 = (dA(min(root+h, hi), name)-dA(max(root-h, lo), name))/(min(root+h, hi)-max(root-h, lo))
            parts.append(dict(part=[lo, hi], limit=name, stationary=root, A2_at_root=d2))
        else:
            parts.append(dict(part=[lo, hi], limit=name, stationary=None, dA_ends=[g0, g1]))
        for a in cand:
            b = bmax(a)
            val = (a-m)*(b-m)
            if val > best[0]:
                best = (val, a, b)
    return best[1]-m, best[2]-m, dict(a_max=a_max, kinks=ks, parts=parts, active=act(best[1]-1e-12) if best[1] > m else None)


def member_b_exact(f, st):
    S = SETTINGS[st]
    if f.type == 'plane':
        return WD*TANV-MARGIN_POS, dict(kind='plane: WD tan(v) - m')
    a, b, info = cyl_rect_exact(f.r/1000., f.convex, S['inc'], S['dof'])
    info['a'] = a
    return b, info


# ================================================================================================ sphere footprint (v1 model, exact)
def sph_th_star(R, inc, dof):
    """largest polar angle th with cosa(th) > 1e-9, >= cos(inc) - 1e-12 and R (1 - cos th) <= dof + 1e-12 (v1 sph_ok)."""
    D = R+WD
    cs = []
    for Cc in (1e-9,)+(((math.cos(math.radians(inc))-1e-12),) if inc is not None else ()):
        # cosa = (D c - R) / sqrt(R^2 + D^2 - 2 R D c) = Cc: wn = R - D c, w20 = R^2 + D^2 - 2 R D c
        cs.append(_cos_bound_c(R, -D, R*R+D*D, -2*R*D, Cc))
    if dof is not None:
        cs.append(1-(dof+1e-12)/R)
    return math.acos(min(1.0, max(cs)))


def sph_dlam_max(R, dphi, phi0, inc, dof, cap):
    """largest dlam (<= cap) with v1 sph_ok(R, dphi, dlam, phi0): every condition is monotone in dlam, closed form."""
    lo, hi = phi0-dphi, phi0+dphi
    cmax = 1.0 if lo <= 0 <= hi else max(math.cos(lo), math.cos(hi))
    out = [cap]
    x = (WD*TANU+1e-12)/(R*cmax)
    if x < 1:
        out.append(math.asin(x))
    sp = abs(math.sin(phi0))
    rem = (WD*TANV+1e-12)/R-math.sin(dphi)
    if rem < 0:
        return None
    if sp > 0:
        y = 1-rem/(cmax*sp)
        if y > -1:
            out.append(math.acos(min(1.0, y)))
    ct = math.cos(sph_th_star(R, inc, dof))
    if math.cos(dphi) < ct:
        return None
    if math.cos(phi0) > 0:
        y = 1-(math.cos(dphi)-ct)/(cmax*math.cos(phi0))
        if y > -1:
            out.append(math.acos(min(1.0, y)))
    return min(out)


def sph_foot_exact(R, inc, dof, phi0, m=MARGIN_POS):
    """max over dphi of (dphi - m/R)(dlam_max(dphi, phi0) - m/R), v1 sphere box model evaluated at latitude phi0.
    dlam_max = min(cap 0.5, L1 = asin(K1 / cmax), Lx2 = acos(1 - (K2 - sin dphi) / (cmax |sin phi0|)),
    Lth = acos(1 - (cos dphi - cos th*) / (cmax cos phi0))), cmax = cos(|phi0| - dphi) (or 1 once the box holds the
    equator). Kinks L_i = L_j: trigonometric polynomials of degree <= 2 in dphi (squared once, spurious roots removed by
    substitution), roots by FFT + companion + Newton (v2 trig_roots). On each smooth part the stationarity
    (L - mu) + (dphi - mu) L'(dphi) = 0 holds dphi and trig(dphi) together: transcendental -> NUMERICAL (Brent).
    At phi0 = 0 (v1) Lx2 is absent, the optimum sits on the vertical FOV limit sin dphi = K2 and every row off the
    equator gets dlam = 0 (v1 / v2 only had widths there thanks to the 400-point grid slack)."""
    from scipy.optimize import brentq
    mu = m/R
    p0 = abs(phi0)
    K1, K2 = (WD*TANU+1e-12)/R, (WD*TANV+1e-12)/R
    ths = sph_th_star(R, inc, dof); ct = math.cos(ths)
    sphi, cphi = math.sin(p0), math.cos(p0)
    dmax = min(math.asin(min(1.0, K2)), ths)
    cm = lambda d: 1.0 if d >= p0 else math.cos(p0-d)
    cm1 = lambda d: 0.0 if d >= p0 else math.sin(p0-d)          # d cmax / d dphi

    def Ls(d):
        c = cm(d); out = {'cap': 0.5}
        out['L1'] = math.asin(K1/c) if K1/c < 1 else 0.5
        if sphi > 0:
            y = 1-(K2-math.sin(d))/(c*sphi)
            out['Lx2'] = math.acos(min(1.0, y)) if y > -1 else math.pi
        y = 1-(math.cos(d)-ct)/(c*cphi)
        out['Lth'] = math.acos(min(1.0, y)) if y > -1 else math.pi
        return out

    def dL(d, name):
        c, c1 = cm(d), cm1(d)
        if name == 'cap':
            return 0.0
        if name == 'L1':
            return -K1*c1/(c*c)/math.sqrt(1-(K1/c)**2)
        if name == 'Lx2':
            y = 1-(K2-math.sin(d))/(c*sphi); y1 = (math.cos(d)*c+(K2-math.sin(d))*c1)/(c*c*sphi)
        else:
            y = 1-(math.cos(d)-ct)/(c*cphi); y1 = (math.sin(d)*c+(math.cos(d)-ct)*c1)/(c*c*cphi)
        return -y1/math.sqrt(max(1e-300, 1-y*y))
    # kinks: cos L_i = cos L_j as trigonometric polynomials (times positive cmax powers)
    def kin_funs(eq_branch):
        cmv = (lambda lam: np.ones_like(lam)) if eq_branch else (lambda lam: np.cos(p0-lam))
        cosL1sq = lambda lam: cmv(lam)**2-K1*K1                      # cmax^2 cos^2 L1
        cx2 = lambda lam: cmv(lam)-(K2-np.sin(lam))/max(sphi, 1e-300)  # cmax cos Lx2
        cth = lambda lam: cmv(lam)-(np.cos(lam)-ct)/cphi               # cmax cos Lth
        fs = [('L1=Lth', lambda lam: cosL1sq(lam)-cth(lam)**2, 2), ('cap=L1', lambda lam: cosL1sq(lam)-(math.cos(0.5)*cmv(lam))**2, 2),
              ('cap=Lth', lambda lam: cth(lam)-math.cos(0.5)*cmv(lam), 1)]
        if sphi > 0:
            fs += [('L1=Lx2', lambda lam: cosL1sq(lam)-cx2(lam)**2, 2), ('Lx2=Lth', lambda lam: cx2(lam)-cth(lam), 1),
                   ('cap=Lx2', lambda lam: cx2(lam)-math.cos(0.5)*cmv(lam), 1)]
        return fs
    cuts = [mu, dmax]+([p0] if mu < p0 < dmax else [])
    info = dict(phi0=phi0, th_star=ths, dmax=dmax, kinks=[], parts=[], trig_tail=0.0)
    for lo, hi, eqb in ((mu, min(p0, dmax), False), (max(p0, mu), dmax, True)):
        if hi <= lo:
            continue
        for name, fun, deg in kin_funs(eqb):
            rts, tail = V2.trig_roots(fun, deg, lo, hi, N=16)
            info['trig_tail'] = max(info['trig_tail'], tail)
            for r in rts:
                L = Ls(r); a_, b_ = name.split('=')
                if abs(L[a_]-L[b_]) < 1e-9:                          # substitution: drop roots of the squaring
                    cuts.append(r); info['kinks'].append((name, r))
    cuts = sorted(set(c for c in cuts if mu <= c <= dmax))
    best = (-1.0, None)
    g = lambda d: min(Ls(d).values())
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if hi-lo <= 1e-15:
            continue
        name = min(Ls((lo+hi)/2).items(), key=lambda t: t[1])[0]
        fp = lambda d, name=name: (Ls(d)[name]-mu)+(d-mu)*dL(d, name)
        cands = [lo, hi]
        a0, a1 = fp(lo+1e-12*(hi-lo)), fp(hi-1e-12*(hi-lo))
        st = None
        if a0 > 0 > a1:
            st = brentq(fp, lo, hi, xtol=1e-16, rtol=4e-16, maxiter=200); cands.append(st)
        info['parts'].append(dict(part=[lo, hi], limit=name, stationary=st))
        for d in cands:
            val = (d-mu)*(g(d)-mu)
            if val > best[0]:
                best = (val, d)
    dphi = best[1]
    return dphi, sph_dlam_max(R, dphi, phi0, inc, dof, 0.5), info


# ================================================================================================ planning (v3)
class StripPlannerX(V2.StripPlanner):
    """v2 StripPlanner (bands, F rows, AABB offsets) with exact member heights, exact reach pieces and CoverX."""

    def plan(self, st):
        S, Sx = self.S, SETTINGS[st]
        t0 = time.perf_counter()
        mb = {i: member_b_exact(self.by[i], st) for i in S.order}
        bs = {i: v[0] for i, v in mb.items()}
        b = min(bs.values())
        bind = min(bs, key=bs.get)
        self.t['member_b'] = time.perf_counter()-t0
        foot = StripFoot(S, b, Sx['inc'], Sx['dof'])
        t0 = time.perf_counter()
        R = ExactReach(S, foot)
        Rp = R.all_pieces(+1); Lp = R.all_pieces(-1)
        self.t['pieces'] += time.perf_counter()-t0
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
                C = CoverX(Lp, Rp, allowed, S.L, True, R)
                info = {}
                cs, unc, info = V2.ring_cover(C, T, S.L, info)
                self.t['cover'] += time.perf_counter()-t1
                ua = 0.0
                for p, q in unc:
                    for sh in (-S.L, 0.0, S.L):
                        ua += piece.intersection(box(p+sh, ya, q+sh, yb)).area
                cm = [float(c % S.L) for c in cs]
                rows.append(dict(y=(ya, yb), z=z, targets=T, F_IK=ik, occluded=occ, allowed=allowed,
                                 centres=[float(c) for c in cs], uncovered=[list(map(float, u)) for u in unc],
                                 extents=[(float(foot.l(c)[0]+(cc-c)), float(foot.r(c)[0]+(cc-c))) for c, cc in zip(cm, cs)],
                                 unc_area=ua,
                                 info={k_: (float(v) if isinstance(v, (float, np.floating)) else v) for k_, v in info.items()},
                                 rho_calls=C.n_rho))
                total += len(cs); unc_area += ua
            results.append(dict(off=off, rows=rows, n=total, unc_area=unc_area))
        best = min(results, key=lambda r: (r['unc_area'] > 1e-6, r['n'], r['unc_area'], r['off']))
        cnt = {}
        for q in Rp+Lp:
            cnt[q.kind] = cnt.get(q.kind, 0)+1
        best.update(b=b, member_b=bs, member_b_info={i: v[1] for i, v in mb.items() if i == bind}, b_face=bind, H=H,
                    all=[(round(r['off'], 6), r['n'], r['unc_area']) for r in results],
                    pieces=dict(r=len(Rp), l=len(Lp), kinds=cnt,
                                with_interior_extrema=sum(1 for q in Rp+Lp if q.crits), exact_evals=R.n_ext, **R.stats))
        best['foot'] = foot; best['Rp'] = Rp; best['Lp'] = Lp; best['R'] = R
        return best


def plan_sphere_x(face, W, mesh, st, info_t, phi0=None, dphi_fixed=None):
    """v2 plan_sphere with the closed-form footprint: dphi from sph_foot_exact at latitude phi0 (default: the most
    poleward target latitude) or fixed (reference run with v2's grid value); per row dlam = sph_dlam_max (closed form,
    v1 cap 1.5) instead of 50 bisections."""
    S = SETTINGS[st]
    R = face.r/1000.
    dom = face.target
    x0, y0, x1, y1 = dom.bounds
    if phi0 is None:
        phi0 = max(abs(y0), abs(y1))
    if dphi_fixed is None:
        dphi_raw, dlam0, finfo0 = sph_foot_exact(R, S['inc'], S['dof'], phi0)
    else:
        dphi_raw = dphi_fixed; dlam0 = sph_dlam_max(R, dphi_raw, phi0, S['inc'], S['dof'], 0.5); finfo0 = dict(fixed=True)
    bb = dphi_raw-MARGIN_POS/R
    foot = (dlam0*R-MARGIN_POS, dphi_raw*R-MARGIN_POS)
    H = 2*bb
    n_min = max(1, math.ceil((y1-y0)/H-1e-9)); slack = n_min*H-(y1-y0)
    offs = sorted(set(round(o, 9) for o in (0.0, slack/2, slack)))
    results, cache, finfo = [], {}, {}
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
            lo_ = sph_dlam_max(R, dphi_raw, yc, S['inc'], S['dof'], 1.5)
            lo_ = 1e-7 if lo_ is None or lo_ < 1e-7 else lo_   # v1 bisection floor
            cmin = min(math.cos(yc-dphi_raw), math.cos(yc+dphi_raw))
            a = lo_-MARGIN_POS/(R*cmin)
            tl, th = T[0][0]-a, T[-1][1]+a
            key = (round(yc, 12), round(tl, 12), round(th, 12))
            if key not in cache:
                t0 = time.perf_counter(); ik = V2.sphere_fik(face, yc, tl, th, finfo); t1 = time.perf_counter()
                occ = V2.sphere_occ(face, mesh, yc, tl, th); t2 = time.perf_counter()

                def ev(t, yc=yc):
                    Q = np.c_[t, np.full(len(t), yc)]
                    S3, N3, T0, _ = face.world(Q)
                    return V2.col_eval(W, S3, N3, T0)[0]
                allowed, n = V2.scan_intervals(ev, iv_minus(ik, occ), SCAN/(R*math.cos(yc)), BIS/R)
                t3 = time.perf_counter()
                info_t['F_IK'] += t1-t0; info_t['F_occ'] += t2-t1; info_t['F_col'] += t3-t2
                cache[key] = (ik, occ, allowed)
            ik, occ, allowed = cache[key]
            if a <= 0:
                cs, unc = [], [list(t) for t in T]
            else:
                cs, unc = V1.greedy(T, allowed, a)
            nf = V1.free_count(T, a) if a > 0 else 10**6
            ua = sum(face.area_of(piece.intersection(box(l, ya, r, yb))) for l, r in unc)
            rows_out.append(dict(y=(ya, yb), z=yc, targets=T, F_IK=ik, occluded=occ, allowed=allowed, centres=cs,
                                 uncovered=unc, a=a, dlam=lo_, extents=[(c-a, c+a) for c in cs], unc_area=ua, free=nf))
            total += len(cs); total_free += nf; unc_area += ua
        results.append(dict(off=off, rows=rows_out, n=total, n_free=total_free, unc_area=unc_area))
    best = min(results, key=lambda r: (r['unc_area'] > 1e-6, r['n'], r['unc_area'], r['off']))
    best.update(H=H, all=[(round(r['off'], 6), r['n'], r['unc_area']) for r in results], trig=finfo, foot=foot,
                dphi=dphi_raw, dlam0=dlam0, phi0=phi0, foot_info=finfo0)
    return best


# ================================================================================================ incidence inside the footprints
def inc_max_exact(R, views, S):
    """largest incidence angle inside the chosen strip footprints (exact): per footprint segment, at the camera's u,
    cos^2 = Wn^2 / (U^2 + V^2 + b^2) (worst at |z| = b); max angle at the segment / footprint ends or where
    d/dv cos^2 = 0  <=>  P' Q - P Q' = 0 (P = Wn^2, Q = U^2 + V^2 + b^2 numerators): polynomial roots in v."""
    worst, arg = 0.0, None
    n = len(S.segs)
    cache = {}
    for v in views:
        if v['group'] != 'strip':
            continue
        c = v['s']; b = v['b']
        k, x = S.seg_of(c)
        u = R.PAR[k].x2u(x)
        lo_s, hi_s = c+v['ext'][0], c+v['ext'][1]
        # walk the segments overlapped by [lo_s, hi_s] (universal cover around c)
        for lap in (-1, 0, 1):
            for j in range(n):
                A = S.s0[j]+lap*S.L; B = A+S.segs[j]['len']
                a_, b_ = max(A, lo_s), min(B, hi_s)
                if b_ <= a_:
                    continue
                key = (k, j)
                if key not in cache:
                    U, V, Wn = base_polys(S, k, j, R.PAR)
                    P = Wn*Wn; Q0 = U*U+V*V
                    a, bb = max(P.a, Q0.a), max(P.b, Q0.b)
                    cache[key] = (P.lift(a, bb), Q0.lift(a, bb), RP([[1.0]]).lift(a, bb))
                PN, QN, DN = cache[key]
                p = at_u(PN, u); q = at_u(QN, u)+b*b*at_u(DN, u)
                pj = R.PAR[j]
                va, vb = pj.x2u(a_-A), pj.x2u(b_-A)
                lo, hi = min(va, vb), max(va, vb)
                crit = NP.polysub(NP.polymul(NP.polyder(p), q), NP.polymul(p, NP.polyder(q)))
                for vv in [lo, hi]+proots(crit, lo, hi, slack=0.0):
                    cos2 = NP.polyval(vv, p)/NP.polyval(vv, q)
                    ang = math.degrees(math.acos(min(1.0, math.sqrt(max(0.0, cos2)))))
                    if ang > worst:
                        worst, arg = ang, (v['s'], j, vv)
    return worst, arg


# ================================================================================================ validation of the new parts
def validate_pieces(R, Lp, Rp, n_dense=17, seed=0):
    """dense per-piece checks against the direct per-centre closed form (validation only):
    identity constant, value = root of G_X (residual), inverse recovers the centre, no dense value beyond [vmin, vmax]."""
    S = R.S
    rng = np.random.default_rng(seed)
    out = dict(points=0, identity_mismatch=0, residual_max=0.0, inverse_checks=0, inverse_miss=0, inverse_err_max=0.0,
               beyond_extrema=0, beyond_max_m=0.0)
    for q in Lp+Rp:
        cs = np.linspace(q.ca, q.cb, n_dense)
        vals = []
        for c in cs:
            v, i = R.ext(c, q.dirn); out['points'] += 1; vals.append(v)
            if i[:2] != q.key:
                out['identity_mismatch'] += 1
                continue
            if q.kind == 'root':
                pk, pj = R.PAR[q.k], R.PAR[q.j]
                u = pk.x2u(c-S.segs[q.k]['s0']); y = v+q.dirn*MARGIN_POS-q.A0
                vv = pj.x2u(min(max(y, 0.0), pj.len))
                gu = np.abs(q.N).max()
                out['residual_max'] = max(out['residual_max'], abs(ev2(q.N, u, vv))/gu)
        vals = np.array(vals)
        over = max(vals.max()-q.vmax, q.vmin-vals.min(), 0.0)
        if over > 1e-12:
            out['beyond_extrema'] += 1
        out['beyond_max_m'] = max(out['beyond_max_m'], over)
        if q.kind == 'root' and q.N.shape[0] == 1:
            out['constant_pieces'] = out.get('constant_pieces', 0)+1   # G_X free of u: value constant, no inverse roots
        elif q.kind == 'root':
            for c in rng.uniform(q.ca, q.cb, 3):
                v, i = R.ext(c, q.dirn)
                if i[:2] != q.key:
                    continue
                inv = q.inv(v)
                out['inverse_checks'] += 1
                if not inv:
                    out['inverse_miss'] += 1
                    continue
                err = min(abs(x-c) for x in inv)
                out['inverse_err_max'] = max(out['inverse_err_max'], err)
                if err > 1e-9:
                    out['inverse_miss'] += 1
    return out


def compare_v2_proxies(R, Lp, Rp, foot, n_per=9):
    """v2 Chebyshev proxies rebuilt for the same footprint (same b), compared at dense centres with the exact values;
    also v2's piece count and its interior-extremum pieces vs v3's (validation only)."""
    S = R.S
    st = {}
    t0 = time.perf_counter()
    P2r, P2l = [], []
    for g in S.segs:
        P2r += V2.build_pieces(foot.r, g['s0'], g['s1'], st)
        P2l += V2.build_pieces(foot.l, g['s0'], g['s1'], st)
    t_build = time.perf_counter()-t0
    err = 0.0; npts = 0
    for P2, dirn in ((P2r, +1), (P2l, -1)):
        for q in P2:
            for c in np.linspace(q.a, q.b, n_per+2)[1:-1]:
                v = R.ext(c, dirn)[0]; npts += 1
                err = max(err, abs(float(q(c))-v))
    # v2 extremum pieces vs v3 critical points
    v2crit = [(dirn, x) for P2, dirn in ((P2r, +1), (P2l, -1)) for q in P2 for x in q.crit(q.a, q.b)]
    v3crit = [(q.dirn, c) for q in Rp+Lp for c, _ in q.crits]
    matched = 0; dmax = 0.0
    for dirn, x in v3crit:
        d = min([abs(x-y) for dd, y in v2crit if dd == dirn] or [np.inf])
        if d < 1e-6:
            matched += 1
        dmax = max(dmax, d)
    return dict(v2_pieces_r=len(P2r), v2_pieces_l=len(P2l), v2_build_s=t_build, dense_points=npts,
                max_abs_v2_proxy_minus_exact_m=err, v2_crit_roots=len(v2crit), v3_crit=len(v3crit),
                v3_crit_matched_by_v2_1um=matched, v3_crit_max_dist_to_v2_m=dmax, v2_stats=st)


# ================================================================================================ verification (check only)
def verify_r(faces, views, W, setting, radius):
    """V1.verify with the candidate-view radius as a parameter (V1 hard-codes 80 mm, shorter than the widest strip
    footprints of setting A, ~207 mm): same point set, camera conditions, occlusion and weights."""
    from scipy.spatial import cKDTree
    import eq_extract as _V1
    S_ = SETTINGS[setting]
    allP, allN, allW, allF = [], [], [], []
    for f in faces:
        Q, wt = _V1.dense_points(f)
        if not len(Q):
            continue
        P, N, _, _ = f.world(Q)
        allP.append(P); allN.append(N); allW.append(wt); allF.append(np.full(len(P), f.id))
    P, N, Wt, Fid = map(np.concatenate, (allP, allN, allW, allF))
    down = (-N[:, 2]) >= _V1.DOWN_COS
    occl_ideal = W.obj._blocked(W.to_obj(P+WD*N), W.to_obj(P))
    insp = ~down & ~occl_ideal
    C = np.array([v['camera'] for v in views]); Fr = np.array([v['frame'] for v in views])
    feas_ok = np.array([v['feasible'] for v in views])
    covered = np.zeros(len(P), bool)
    lists = cKDTree(np.array([v['aim'] for v in views])).query_ball_point(P, radius)
    vi = np.concatenate([np.asarray(l, int) for l in lists]); pi = np.repeat(np.arange(len(P)), [len(l) for l in lists])
    keep = feas_ok[vi]; vi, pi = vi[keep], pi[keep]
    w = P[pi]-C[vi]
    loc = np.einsum('ni,nij->nj', w, Fr[vi]); depth = loc[:, 2]
    cosa = -(w*N[pi]).sum(1)/np.linalg.norm(w, axis=1)
    g = (depth > 0) & (np.abs(loc[:, 0]) <= depth*TANU+1e-9) & (np.abs(loc[:, 1]) <= depth*TANV+1e-9) & (cosa > 1e-9)
    if S_['inc'] is not None:
        g &= cosa >= math.cos(math.radians(S_['inc']))-1e-9
    if S_['dof'] is not None:
        g &= np.abs(depth-WD) <= S_['dof']+1e-9
    vi, pi = vi[g], pi[g]
    order = np.argsort(pi, kind='stable'); vi, pi = vi[order], pi[order]
    if len(pi):
        starts = np.flatnonzero(np.r_[True, pi[1:] != pi[:-1]]); ends = np.r_[starts[1:], len(pi)]
        ptr = starts.copy(); act = np.ones(len(starts), bool)
        while act.any():
            sel = ptr[act]
            blk = W.obj._blocked(W.to_obj(C[vi[sel]]), W.to_obj(P[pi[sel]]))
            covered[pi[sel][~blk]] = True
            ptr[act] += 1
            act &= ~covered[pi[starts]] & (ptr < ends)
    tot = Wt[insp].sum()
    res = dict(points=int(len(P)), radius_m=radius, inspectable_cm2=float(tot*1e4), coverage=float(Wt[insp & covered].sum()/tot),
               uncovered_cm2=float(Wt[insp & ~covered].sum()*1e4),
               per_face={int(f): dict(cov=float(Wt[insp & covered & (Fid == f)].sum()/max(Wt[insp & (Fid == f)].sum(), 1e-30)),
                                      unc_cm2=float(Wt[insp & ~covered & (Fid == f)].sum()*1e4)) for f in np.unique(Fid)})
    return res, dict(P=P, covered=covered, insp=insp, fid=Fid)


def view_reach(views, sph_R):
    """largest aim-to-footprint-corner distance bound (arc length >= chord) over the views."""
    r = 0.0
    for v in views:
        if v['group'] == 'strip':
            r = max(r, math.hypot(max(abs(v['ext'][0]), abs(v['ext'][1])), v['b']+MARGIN_POS))
        else:
            r = max(r, sph_R*math.hypot(max(abs(v['ext'][0]), abs(v['ext'][1])), v['b'])+MARGIN_POS)
    return r


def band_cover_check(rows, L):
    """exact 1D check: targets of every band minus the union of the chosen footprints [l(c), r(c)] (universal cover)."""
    worst = 0.0
    for r in rows:
        U = []
        for e in r['extents']:
            for sh in (-L, 0.0, L):
                U.append([e[0]+sh, e[1]+sh])
        rem = iv_minus(r['targets'], U)
        worst = max(worst, iv_len(rem))
    return worst


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cad', default=str(_setup.DATA/'cad_faces.json'))
    ap.add_argument('--out', default=str(ROOT/'output/inspection_probe/eq_extract_v3_20261210'))
    ap.add_argument('--v1', default=str(ROOT/'output/inspection_probe/eq_extract_aabb_20261210'))
    ap.add_argument('--v2', default=str(ROOT/'output/inspection_probe/eq_extract_v2_20261210'))
    ap.add_argument('--settings', nargs='*', default=['A', 'B'])
    ap.add_argument('--skip-validate', action='store_true')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out/'eq_extract_v3.log', 'w')

    def log(*s):
        msg = ' '.join(str(x) for x in s); print(msg, flush=True); logf.write(msg+'\n'); logf.flush()
    jz = V2.jsonable
    T0 = time.perf_counter()
    cad = json.load(open(a.cad))
    W = V1.World(cad)
    log(f'=== eq_extract_v3 {time.strftime("%Y-%m-%d %H:%M:%S")} | curved_structure, WD {WD*1000:.0f} mm, FOV '
        f'{BM.FW*1000:.0f}x{BM.FH*1000:.0f} mm, margin {MARGIN_POS*1000:.0f} mm/side, threads <= 2 | v2 + per-piece analytic '
        f'root finding (no Chebyshev proxies, no grids)')
    log('NUMERICAL parts kept (labelled): collision = scan 2 mm + bisection 0.5 mm (algebraic in principle: IK radicals x '
        'FK x piecewise triangle distance, degree far beyond practical); area stationarity of the member / sphere footprint '
        '(theta and cos(theta) together: transcendental) -> Brent on the exact equation (bracketed); ring optimality = '
        'branch and bound on the start point with exact monotone bounds (intervals < 1e-12 m treated as empty)')
    faces = []
    for rec in cad['faces']:
        f = V1.Face(rec, W); f.foot = {}
        if f.type == 'plane':
            nz = f.world(np.array([[0, 0.]]))[1][0, 2]
            f.target = f.domain if -nz < V1.DOWN_COS else Polygon()
        else:
            f.target = f.domain
        f.area_target = f.area_of(f.target)
        faces.append(f)
    by = {f.id: f for f in faces}
    groups, g1e, table = V2.groups_of(faces, cad['adjacency'], log)
    log(f'groups (G1 merged, as v2): {groups}')
    S = V2.Strip(groups[0], g1e, faces, W)
    log(f'strip: members {S.order}, closed {S.closed}, profile length {S.L*1000:.3f} mm')
    sph = by[groups[1][0]]
    mesh = V2.Mesh(W)
    SP = StripPlannerX(S, by, W, mesh, log)
    summary = dict(grouping=dict(groups=groups, strip_order=S.order, L_mm=S.L*1000, g1_edges=g1e))
    validation = {}
    if not a.skip_validate:
        t = time.perf_counter()
        val = V2.validate(W, S, by, mesh, log)
        val['time_s'] = time.perf_counter()-t
        g = val['general_poses']
        log(f'F validation (v2 code, unchanged F; {val["time_s"]:.0f}s): {g["n"]} random poses, {g["mismatches"]} mismatches; strip '
            f'rows {val["strip_rows_IK"]}; synthetic sphere rows {val["synthetic_sphere_rows_IK"]["mismatches"]} mismatches; '
            f'occlusion {val["occlusion"]}')
        validation['F'] = val
    v2sum = json.load(open(Path(a.v2)/'summary.json'))
    for st in a.settings:
        t1 = time.perf_counter()
        for k in SP.t:
            SP.t[k] = 0.0
        SP.t['member_b'] = 0.0
        log(f'\n## setting {st}: incidence limit {SETTINGS[st]["inc"]}, DOF {SETTINGS[st]["dof"]}')
        sp = SP.plan(st)
        foot = sp.pop('foot'); Rp = sp.pop('Rp'); Lp = sp.pop('Lp'); RX = sp.pop('R')
        sp_t = dict(SP.t)
        p2 = json.load(open(Path(a.v2)/f'plan_{st}.json'))
        b2 = p2['strip']['b']
        mi = sp['member_b_info'][sp['b_face']]
        fb = by[sp['b_face']]
        a1g, b1g = V1.best_rect(lambda aa, bb: V1.cyl_ok(fb.r/1000., fb.convex, aa, bb, SETTINGS[st]['inc'], SETTINGS[st]['dof']),
                                fb.r/1000.*math.pi/2*0.999, 0.2)
        log(f'  member footprint heights (exact, v1 rule max (a - m)(b - m); area exact {mi["a"]*sp["b"]*1e6:.6f} mm2 vs v1 grid '
            f'{a1g*b1g*1e6:.6f} mm2): binding face {sp["b_face"]}: b = {sp["b"]*1000:.6f} mm '
            f'(v2 grid {b2*1000:.6f} mm, diff {(sp["b"]-b2)*1e6:+.3f} um), a = {mi["a"]*1000:.4f} mm, a_max {mi["a_max"]*1000:.4f} mm, '
            f'optimum limit "{mi["active"]}", parts {[(p_["limit"], p_["stationary"] is not None) for p_ in mi["parts"]]}; '
            f'all members {{{", ".join(f"{k}: {v*1000:.4f}" for k, v in sp["member_b"].items())}}} mm')
        log(f'  exact reach pieces: {sp["pieces"]}')
        log(f'  strip band offsets (offset mm, views, uncovered m2): {sp["all"]} -> offset {sp["off"]*1000:.2f} mm')
        for r in sp['rows']:
            exc_ik = S.L-iv_len(r['F_IK']); exc_occ = iv_len(r['occluded'])
            exc_col = iv_len(iv_minus(iv_minus(r['F_IK'], r['occluded']), r['allowed']))
            log(f'    band d {r["y"][0]*1000:.3f}..{r["y"][1]*1000:.3f}: F excludes IK {exc_ik*1000:.2f} mm, occlusion '
                f'{exc_occ*1000:.2f} mm, collision (scan) {exc_col*1000:.2f} mm | views {len(r["centres"])} ({r["info"]}) | '
                f'uncovered {r["unc_area"]*1e4:.3f} cm2 | rho calls {r["rho_calls"]}')
        t_s = time.perf_counter()
        sh = plan_sphere_x(sph, W, mesh, st, SP.t)
        t_sph = time.perf_counter()-t_s
        sph.foot[st] = sh['foot']
        fi = sh['foot_info']
        log(f'  sphere face {sph.id}: footprint rule = v1 box area evaluated at the most poleward target latitude '
            f'{sh["phi0"]:.6f} rad (v1 used the equator: exact optimum there leaves dlam = 0 off the equator). dphi = '
            f'{sh["dphi"]:.12f} rad (v2 grid {(p2["sphere"]["foot"][1]+MARGIN_POS)/(sph.r/1000.):.12f}), kinks {fi["kinks"]}, '
            f'parts {[(p_["limit"], p_["stationary"]) for p_ in fi["parts"]]}, trig tail {fi["trig_tail"]:.1e} | footprint '
            f'{2*sh["foot"][0]*1000:.3f} x {2*sh["foot"][1]*1000:.3f} mm | offsets {sh["all"]} -> {sh["n"]} views, free-centre '
            f'row bound {sh["n_free"]}, uncovered {sh["unc_area"]*1e4:.3f} cm2')
        for r in sh['rows']:
            log(f'    row lat {r["z"]:.4f}: dlam {r["dlam"]:.6f} rad (closed form), a {r["a"]:.6f} rad, views {len(r["centres"])}, '
                f'occluded {iv_len(r["occluded"]):.4f} rad')
        t_r = time.perf_counter()
        dphi2 = (p2['sphere']['foot'][1]+MARGIN_POS)/(sph.r/1000.)
        sh_ref = plan_sphere_x(sph, W, mesh, st, {'F_IK': 0.0, 'F_occ': 0.0, 'F_col': 0.0}, dphi_fixed=dphi2)
        log(f'  sphere reference (v2 grid dphi {dphi2:.10f} kept, per-row dlam closed form instead of bisection): '
            f'{sh_ref["n"]} views (v2 {len(p2["views"]) - sum(len(r["centres"]) for r in p2["strip"]["rows"])}), row a '
            f'{[round(r["a"], 6) for r in sh_ref["rows"]]} (v2 {[round(r["a"], 6) for r in p2["sphere"]["rows"]]}) | '
            f'{time.perf_counter()-t_r:.1f}s')
        t_plan = time.perf_counter()-t1
        views = V2.realise_strip(SP, sp)+V2.realise_sphere(sph, sh, W)
        nbad = sum(not v['feasible'] for v in views)
        # bounds: free centres, exact width range
        t_b = time.perf_counter()
        free_n = 0
        for r in sp['rows']:
            Cf = CoverX(Lp, Rp, [[0, S.L]], S.L, True, RX)
            cs_, unc_, inf_ = V2.ring_cover(Cf, r['targets'], S.L, {})
            free_n += len(cs_); r['free'] = len(cs_); r['free_info'] = inf_
        wmin, wmax, wst = width_range(RX, Lp, Rp, S.L)
        strip_area = SP.dom.area
        area_bound = strip_area/(wmax*2*sp['b'])+sph.area_target/(4*sh['foot'][0]*sh['foot'][1])
        t_bounds = time.perf_counter()-t_b
        n_strip = sum(len(r['centres']) for r in sp['rows'])
        n_tot = n_strip+sh['n']
        log(f'  footprint width range (exact; cells {wst["cells"]}, classes {wst["classes"]}, single resultants {wst["single"]}, '
            f'nested {wst["nested"]} (degree <= {wst["nested_deg_max"]}), w\'=0 roots {wst["roots"]} ({wst["roots_used"]} inside '
            f'with matching identity, {wst["unpolished"]} unpolished)): {wmin*1000:.6f}..{wmax*1000:.6f} mm')
        log(f'  total views {n_tot} (strip {n_strip}, sphere {sh["n"]}) | v2 {v2sum[st]["views"]} (strip {v2sum[st]["strip_views"]}, '
            f'sphere {v2sum[st]["sphere_views"]}) | free-centre row bound {free_n + sh["n_free"]} (strip {free_n}) | area bound '
            f'{area_bound:.1f} | infeasible on re-check {nbad} | planning {t_plan:.2f}s (member heights {sp_t["member_b"]*1000:.1f} ms, '
            f'exact pieces {sp_t["pieces"]:.2f}s, F_IK {sp_t["F_IK"]:.3f}s, F_occ {sp_t["F_occ"]:.2f}s, collision scan '
            f'{sp_t["F_col"]:.1f}s, cover {sp_t["cover"]:.2f}s; sphere {t_sph:.1f}s), bounds {t_bounds:.2f}s')
        # ---- comparisons with v2 (validation only)
        t_c = time.perf_counter()
        vp = validate_pieces(RX, Lp, Rp)
        cp = compare_v2_proxies(RX, Lp, Rp, foot)
        foot2 = StripFoot(S, b2, SETTINGS[st]['inc'], SETTINGS[st]['dof'])
        xs = np.linspace(0, S.L, 20001)[:-1]
        d_b = max(max(abs(foot.r(c)[0]-foot2.r(c)[0]), abs(foot.l(c)[0]-foot2.l(c)[0])) for c in xs)
        # greedy choices: band by band
        gch = []
        for r3, r2 in zip(sp['rows'], p2['strip']['rows']):
            c3 = sorted(np.mod(r3['centres'], S.L)); c2 = sorted(np.mod(r2['centres'], S.L))
            e3 = sorted([(e[0] % S.L, e[1]-e[0]) for e in r3['extents']]); e2 = sorted([(e[0] % S.L, e[1]-e[0]) for e in r2['extents']])
            same = len(c3) == len(c2)
            gch.append(dict(z3=r3['z'], z2=r2['z'], n3=len(c3), n2=len(c2),
                            max_dc_m=float(max(abs(x-y) for x, y in zip(c3, c2))) if same else None,
                            max_dext_m=float(max(max(abs(x[0]-y[0]), abs(x[1]-y[1])) for x, y in zip(e3, e2))) if same else None))
        # claimed reach (greedy) vs realised extent at the chosen centre
        t_cv = time.perf_counter()-t_c
        log(f'  validation of the exact pieces (dense, direct closed form; {t_cv:.1f}s): {vp}')
        log(f'  v2 Chebyshev proxies rebuilt for the same b: {cp["v2_pieces_r"]} r / {cp["v2_pieces_l"]} l pieces '
            f'({cp["v2_build_s"]:.1f}s) vs exact {sp["pieces"]["r"]} / {sp["pieces"]["l"]}; max |proxy - exact| on '
            f'{cp["dense_points"]} points {cp["max_abs_v2_proxy_minus_exact_m"]:.2e} m; interior extrema: v2 proxy derivative roots '
            f'{cp["v2_crit_roots"]}, exact dr/dc = 0 on binding roots {cp["v3_crit"]} (matched by v2 within 1 um: '
            f'{cp["v3_crit_matched_by_v2_1um"]})')
        log(f'  footprint extents v3 vs v2 (b {sp["b"]*1000:.6f} vs {b2*1000:.6f} mm, exact both, 20000 centres): max |diff| '
            f'{d_b*1e6:.3f} um')
        log(f'  greedy choices vs v2 (bands in order): {gch}')
        t2 = time.perf_counter()
        rad = max(0.08, view_reach(views, sph.r/1000.)+0.001)
        ver, dense = verify_r(faces, views, W, st, rad)
        t_ver = time.perf_counter()-t2
        ver80, _ = V1.verify(faces, views, W, st)
        v2views = p2['views']
        ver2, _ = verify_r(faces, v2views, W, st, rad)
        bc = band_cover_check(sp['rows'], S.L)
        log(f'  verification ({ver["points"]} points, 1 mm, check only; candidate views within {rad*1000:.1f} mm = largest '
            f'footprint reach, V1 used 80 mm): coverage {ver["coverage"]*100:.3f}% | uncovered {ver["uncovered_cm2"]:.3f} cm2 | '
            f'{t_ver:.1f}s || with V1\'s 80 mm radius {ver80["coverage"]*100:.3f}% ({ver80["uncovered_cm2"]:.3f} cm2: points reached '
            f'only by a wide strip footprint whose aim is > 80 mm away) || v2 views, same radius: {ver2["coverage"]*100:.3f}% || '
            f'exact 1D band check: targets minus chosen footprints = {bc*1000:.2e} mm')
        log('    per face: ' + ', '.join(f'{k}: {v["cov"]*100:.1f}%' + (f' ({v["unc_cm2"]:.2f} cm2)' if v['unc_cm2'] > 0.005 else '')
                                        for k, v in ver['per_face'].items()))
        t3 = time.perf_counter()
        shad = V2.shadow_check(SP, views, st)
        log(f'  footprint shadow on planar parts (exact): blocked {shad["blocked_cm2"]:.4f} cm2 | {time.perf_counter()-t3:.1f}s')
        inc_max, inc_arg = inc_max_exact(RX, views, S)
        log(f'  largest incidence inside the chosen strip footprints (exact, |z| = b): {inc_max:.4f} deg (v2 sampled '
            f'{v2sum[st].get("inc_max_deg", float("nan")):.1f} deg)')
        t4 = time.perf_counter()
        cmp = V2.compare_v1(a.v1, st, by, S, SP, sph, mesh, W)
        d_ex = sum(r['sym_diff_exact_vs_scan_mm'] for r in cmp)
        log(f'  F vs v1 rows (unchanged F code): symmetric difference exact vs scanned {d_ex:.3f} mm | {time.perf_counter()-t4:.0f}s')
        # ---- save (v2 formats, plots via eq_extract_v2_plot.py)
        np.savez(out/f'views_{st}.npz', aim=np.array([v['aim'] for v in views]), normal=np.array([v['normal'] for v in views]),
                 camera=np.array([v['camera'] for v in views]), frame=np.array([v['frame'] for v in views]),
                 face=np.array([v['face'] for v in views]), q=np.array([v['q'] for v in views]),
                 roll_k=np.array([v['roll_k'] for v in views]), ext=np.array([v['ext'] for v in views]),
                 b=np.array([v['b'] for v in views]))
        np.savez(out/f'verify_{st}.npz', **dense)
        segs = [dict(face=g['face'], type=g['type'], s0=g['s0'], s1=g['s1']) for g in S.segs]
        sph_rows = sh['rows']
        json.dump(jz(dict(setting=st, limits=SETTINGS[st], views=views,
                          strip=dict(L=S.L, segs=segs, domain=shapely.geometry.mapping(SP.dom), b=sp['b'], H=sp['H'],
                                     off=sp['off'], all=sp['all'], member_b=sp['member_b'], pieces=sp['pieces'],
                                     rows=sp['rows']),
                          sphere=dict(face=sph.id, domain=shapely.geometry.mapping(sph.target), foot=sh['foot'], dphi=sh['dphi'],
                                      phi0=sh['phi0'], off=sh['off'], all=sh['all'], rows=sph_rows, n_free=sh['n_free'],
                                      reference_v2_dphi=dict(dphi=dphi2, views=sh_ref['n'])),
                          verification=ver, verification_v1_radius=ver80, verification_v2_views=ver2, band_cover_check_m=bc,
                          shadow=shad, f_compare=cmp)), open(out/f'plan_{st}.json', 'w'))
        per_face_views = {}
        for v in views:
            per_face_views[v['face']] = per_face_views.get(v['face'], 0)+1
        with open(out/f'faces_{st}.md', 'w') as fh:
            fh.write(f'### setting {st} (v3)\n\n| group | face | type | profile s (mm) | target cm2 | member footprint height (mm, exact) | '
                     f'views centred here | coverage (verify) |\n|---|---|---|---|---|---|---|---|\n')
            for g in S.segs:
                f = by[g['face']]
                typ = g['type'] if g['type'] == 'line' else f'arc R{g["R"]*1000:.0f} {"convex" if g["nu"] > 0 else "concave"}'
                fh.write(f'| strip | {g["face"]} | {typ} | {g["s0"]*1000:.1f}-{g["s1"]*1000:.1f} | {f.area_target*1e4:.2f} | '
                         f'{2*sp["member_b"][g["face"]]*1000:.4f} | {per_face_views.get(g["face"], 0)} | '
                         f'{ver["per_face"][g["face"]]["cov"]*100:.1f}% |\n')
            fh.write(f'| sphere | {sph.id} | sphere R{sph.r:.0f} | - | {sph.area_target*1e4:.2f} | {2*sh["foot"][1]*1000:.4f} | '
                     f'{sh["n"]} | {ver["per_face"][sph.id]["cov"]*100:.1f}% |\n\n')
            fh.write('| group | bands | views | v2 views | free-centre bound | uncovered cm2 |\n|---|---|---|---|---|---|\n')
            fh.write(f'| strip ({len(S.segs)} faces) | {len(sp["rows"])} x {2*sp["b"]*1000:.4f} mm | {n_strip} | '
                     f'{v2sum[st]["strip_views"]} | {free_n} | {sum(r["unc_area"] for r in sp["rows"])*1e4:.3f} |\n')
            fh.write(f'| sphere | {len(sh["rows"])} | {sh["n"]} | {v2sum[st]["sphere_views"]} | {sh["n_free"]} | '
                     f'{sh["unc_area"]*1e4:.3f} |\n')
            fh.write(f'| total | | {n_tot} | {v2sum[st]["views"]} | {free_n+sh["n_free"]} | | \n')
        validation[st] = dict(pieces=vp, v2_proxies=cp, extents_vs_v2_max_um=d_b*1e6, greedy_vs_v2=gch, width=wst)
        summary[st] = dict(views=n_tot, strip_views=n_strip, sphere_views=sh['n'], v2_views=v2sum[st]['views'],
                           sphere_views_with_v2_dphi=sh_ref['n'], free_centre_bound=free_n+sh['n_free'],
                           area_bound=area_bound, coverage=ver['coverage'], uncovered_cm2=ver['uncovered_cm2'],
                           coverage_v1_radius=ver80['coverage'], coverage_v2_views_same_radius=ver2['coverage'],
                           band_cover_check_m=bc, verify_radius_m=rad,
                           infeasible_on_recheck=nbad, b=sp['b'], b_v2=b2, sphere_dphi=sh['dphi'],
                           bands=[dict(z=r['z'], views=len(r['centres']), free=r['free'], info=r['info']) for r in sp['rows']],
                           strip_width_mm=[wmin*1000, wmax*1000], shadow=shad, inc_max_deg=inc_max,
                           pieces=sp['pieces'], extents_vs_v2_max_um=d_b*1e6,
                           greedy_vs_v2_max_dc_m=max([g_['max_dc_m'] or 0.0 for g_ in gch] or [0.0]),
                           greedy_vs_v2_max_dext_m=max([g_['max_dext_m'] or 0.0 for g_ in gch] or [0.0]),
                           time_s=dict(planning=t_plan, verify=t_ver, bounds=t_bounds, sphere=t_sph,
                                       **{f'strip_{k}': v for k, v in sp_t.items()}))
    json.dump(jz(validation), open(out/'validation.json', 'w'), indent=1)
    summary['time_total_s'] = time.perf_counter()-T0
    json.dump(jz(summary), open(out/'summary.json', 'w'), indent=1)
    log(f'done in {time.perf_counter()-T0:.0f}s')


if __name__ == '__main__':
    main()
