"""GPU (warp) back end of the fast path: the collision scan grid and the GTSP nodes. IK / FK and the object field lookup
in float64, floor / box / self distances in float32 with a conservative tolerance (fast_core.coll_check), as on the
CPU.

Every function here is fast_core's op for op (same formulas, same order, no FMA contraction, the deterministic
sin / cos / atan2 / acos of fast_core section 1, IEEE float32 / float64 rounding: no fast math), so a GPU result is
the CPU result bit for bit by construction:
  scan_k   thread = surface point (or (front label, point) with per_label): fast_core.scan_one
  nodes_k  thread = (view, IK label): one row of fast_core.node_table (4 rolls)
Factored like the CPU: q1..q5, frames 1..f6-1 and the roll-invariant links / pairs once per branch, q6 / frames f6.. /
the roll links and pairs per roll. Device data (robot, object distance field) is uploaded once, boxes per pose.
"""
import os, math
os.environ.setdefault('CUDA_HOME', '/usr/local/cuda-12.8')
import numpy as np
import warp as wp

wp.config.quiet = True
wp.set_module_options({'enable_backward': False, 'fast_math': False, 'fuse_fp': False})
f64 = wp.float64
vec6d = wp.types.vector(length=6, dtype=wp.float64)
ZERO = wp.constant(wp.float64(0.0))
ONE = wp.constant(wp.float64(1.0))
MONE = wp.constant(wp.float64(-1.0))
HALF = wp.constant(wp.float64(0.5))
TWO = wp.constant(wp.float64(2.0))
PI_ = wp.constant(wp.float64(math.pi))
TWO_PI_ = wp.constant(wp.float64(2*math.pi))
HALF_PI_ = wp.constant(wp.float64(math.pi/2))
MHALF_PI_ = wp.constant(wp.float64(-math.pi/2))
EPS9 = wp.constant(wp.float64(1e-9))
Z32 = wp.constant(wp.float32(0.0))
BIG = wp.constant(wp.float64(1.0e300))          # "outside the grid" for a sphere centre (= fast_core.BIG)

# deterministic math constants (fast_core section 1)
INVPIO2 = wp.constant(f64(6.36619772367581382433e-01))
PIO2_1 = wp.constant(f64(1.57079632673412561417e+00))
PIO2_2 = wp.constant(f64(6.07710050630396597660e-11))
PIO2_2T = wp.constant(f64(2.02226624879595063154e-21))
S1 = wp.constant(f64(-1.66666666666666324348e-01))
S2 = wp.constant(f64(8.33333333332248946124e-03))
S3 = wp.constant(f64(-1.98412698298579493134e-04))
S4 = wp.constant(f64(2.75573137070700676789e-06))
S5 = wp.constant(f64(-2.50507602534068634195e-08))
S6 = wp.constant(f64(1.58969099521155010221e-10))
C1 = wp.constant(f64(4.16666666666666019037e-02))
C2 = wp.constant(f64(-1.38888888888741095749e-03))
C3 = wp.constant(f64(2.48015872894767294178e-05))
C4 = wp.constant(f64(-2.75573143513906633035e-07))
C5 = wp.constant(f64(2.08757232129817482790e-09))
C6 = wp.constant(f64(-1.13596475577881948265e-11))
AH0 = wp.constant(f64(4.63647609000806093515e-01))
AH1 = wp.constant(f64(7.85398163397448278999e-01))
AH2 = wp.constant(f64(9.82793723247329054082e-01))
AH3 = wp.constant(f64(1.57079632679489655800e+00))
AL0 = wp.constant(f64(2.26987774529616870924e-17))
AL1 = wp.constant(f64(3.06161699786838301793e-17))
AL2 = wp.constant(f64(1.39033110312309984516e-17))
AL3 = wp.constant(f64(6.12323399573676603587e-17))
T0 = wp.constant(f64(3.33333333333329318027e-01))
T1 = wp.constant(f64(-1.99999999998764832476e-01))
T2 = wp.constant(f64(1.42857142725034663711e-01))
T3 = wp.constant(f64(-1.11111104054623557880e-01))
T4 = wp.constant(f64(9.09088713343650656196e-02))
T5 = wp.constant(f64(-7.69187620504482999495e-02))
T6 = wp.constant(f64(6.66107313738753120669e-02))
T7 = wp.constant(f64(-5.83357013379057348645e-02))
T8 = wp.constant(f64(4.97687799461593236017e-02))
T9 = wp.constant(f64(-3.65315727442169155270e-02))
T10 = wp.constant(f64(1.62858201153657823623e-02))
PI_LO = wp.constant(f64(1.2246467991473531772E-16))
PIO2_HI = wp.constant(f64(1.57079632679489655800e+00))
PIO2_LO = wp.constant(f64(6.12323399573676603587e-17))
PS0 = wp.constant(f64(1.66666666666666657415e-01))
PS1 = wp.constant(f64(-3.25565818622400915405e-01))
PS2 = wp.constant(f64(2.01212532134862925881e-01))
PS3 = wp.constant(f64(-4.00555345006794114027e-02))
PS4 = wp.constant(f64(7.91534994289814532176e-04))
PS5 = wp.constant(f64(3.47933107596021167570e-05))
QS1 = wp.constant(f64(-2.40339491173441421878e+00))
QS2 = wp.constant(f64(2.02094576023350569471e+00))
QS3 = wp.constant(f64(-6.88283971605453293030e-01))
QS4 = wp.constant(f64(7.70381505559019352791e-02))
SPLIT = wp.constant(f64(134217729.0))


# ============================================================== deterministic math (= fast_core)
@wp.func
def k_sin(x: wp.float64, y: wp.float64):
    z = x*x
    w = z*z
    r = S2+z*(S3+z*S4)+z*w*(S5+z*S6)
    v = z*x
    return x-((z*(HALF*y-v*r)-y)-v*S1)


@wp.func
def k_cos(x: wp.float64, y: wp.float64):
    z = x*x
    w = z*z
    r = z*(C1+z*(C2+z*C3))+w*w*(C4+z*(C5+z*C6))
    hz = HALF*z
    w2 = ONE-hz
    return w2+(((ONE-w2)-hz)+(z*r-x*y))


@wp.func
def dsincos(x: wp.float64):
    n = wp.rint(x*INVPIO2)
    t = x-n*PIO2_1
    w = n*PIO2_2
    r = t-w
    w2 = n*PIO2_2T-((t-r)-w)
    y0 = r-w2
    y1 = (r-y0)-w2
    s = k_sin(y0, y1)
    c = k_cos(y0, y1)
    q = int(n) & 3
    if q == 0:
        return wp.vec2d(s, c)
    if q == 1:
        return wp.vec2d(c, -s)
    if q == 2:
        return wp.vec2d(-s, -c)
    return wp.vec2d(-c, s)


@wp.func
def datan_pos(ax: wp.float64, d: wp.float64):
    if ax >= f64(7.378697629483821e+19):
        return AH3+AL3
    c = d/(ONE+ax*ax)
    idx = int(-1)
    t = ax
    if ax < f64(0.4375):
        if ax < f64(7.450580596923828e-09):
            return ax+d
    elif ax < f64(1.1875):
        if ax < f64(0.6875):
            idx = 0
            t = (TWO*ax-ONE)/(TWO+ax)
        else:
            idx = 1
            t = (ax-ONE)/(ax+ONE)
    elif ax < f64(2.4375):
        idx = 2
        t = (ax-f64(1.5))/(ONE+f64(1.5)*ax)
    else:
        idx = 3
        t = MONE/ax
    z = t*t
    w = z*z
    s1 = z*(T0+w*(T2+w*(T4+w*(T6+w*(T8+w*T10)))))
    s2 = w*(T1+w*(T3+w*(T5+w*(T7+w*T9))))
    if idx < 0:
        return t-(t*(s1+s2)-c)
    hi = AH3
    lo = AL3
    if idx == 0:
        hi = AH0
        lo = AL0
    elif idx == 1:
        hi = AH1
        lo = AL1
    elif idx == 2:
        hi = AH2
        lo = AL2
    return hi-(((t*(s1+s2)-lo)-c)-t)


@wp.func
def datan2(y: wp.float64, x: wp.float64):
    if y == ZERO:
        if x >= ZERO:
            return y
        return PI_
    if x == ZERO:
        if y > ZERO:
            return HALF_PI_
        return MHALF_PI_
    ay = wp.abs(y)
    ax = wp.abs(x)
    q = ay/ax
    p = q*ax
    cq = SPLIT*q
    qh = cq-(cq-q)
    ql = q-qh
    ca = SPLIT*ax
    ah = ca-(ca-ax)
    al = ax-ah
    e = ((qh*ah-p)+qh*al+ql*ah)+ql*al
    d = ((ay-p)-e)/ax
    z = datan_pos(q, d)
    if x > ZERO:
        if y > ZERO:
            return z
        return -z
    if y > ZERO:
        return PI_-(z-PI_LO)
    return (z-PI_LO)-PI_


@wp.func
def dacos(x: wp.float64):
    ax = wp.abs(x)
    if ax >= ONE:
        if x > ZERO:
            return ZERO
        return PI_+TWO*PIO2_LO
    if ax < HALF:
        if ax <= f64(6.938893903907228e-18):
            return PIO2_HI+PIO2_LO
        z = x*x
        p = z*(PS0+z*(PS1+z*(PS2+z*(PS3+z*(PS4+z*PS5)))))
        q = ONE+z*(QS1+z*(QS2+z*(QS3+z*QS4)))
        r = p/q
        return PIO2_HI-(x-(PIO2_LO-x*r))
    if x < ZERO:
        z = (ONE+x)*HALF
        p = z*(PS0+z*(PS1+z*(PS2+z*(PS3+z*(PS4+z*PS5)))))
        q = ONE+z*(QS1+z*(QS2+z*(QS3+z*QS4)))
        s = wp.sqrt(z)
        r = p/q
        w = r*s-PIO2_LO
        return PI_-TWO*(s+w)
    z = (ONE-x)*HALF
    s = wp.sqrt(z)
    cs = SPLIT*s
    df = cs-(cs-s)
    c = (z-df*df)/(s+df)
    p = z*(PS0+z*(PS1+z*(PS2+z*(PS3+z*(PS4+z*PS5)))))
    q = ONE+z*(QS1+z*(QS2+z*(QS3+z*QS4)))
    r = p/q
    w = r*s+c
    return TWO*(df+w)


@wp.func
def wrap(x: wp.float64):
    y = wp.mod(x+PI_, TWO_PI_)
    if y < ZERO:
        y = y+TWO_PI_
    return y-PI_


@wp.func
def clamp1(x: wp.float64):
    return wp.min(wp.max(x, MONE), ONE)


# ============================================================== linear algebra, FK
@wp.func
def mm(A: wp.mat44d, B: wp.mat44d):
    C = wp.mat44d()
    for i in range(4):
        for j in range(4):
            s = ZERO
            for k in range(4):
                s = s+A[i, k]*B[k, j]
            C[i, j] = s
    return C


@wp.func
def m3(A: wp.mat33d, B: wp.mat33d):
    C = wp.mat33d()
    for a in range(3):
        for b in range(3):
            s = ZERO
            for c in range(3):
                s = s+A[a, c]*B[c, b]
            C[a, b] = s
    return C


@wp.func
def frame0(n: wp.vec3d, X: wp.vec3d):
    zx = -n[0]
    zy = -n[1]
    zz = -n[2]
    dot = X[0]*zx+X[1]*zy+X[2]*zz
    xx = X[0]-dot*zx
    xy = X[1]-dot*zy
    xz = X[2]-dot*zz
    nrm = wp.sqrt(xx*xx+xy*xy+xz*xz)
    xx = xx/nrm
    xy = xy/nrm
    xz = xz/nrm
    return wp.mat33d(xx, zy*xz-zz*xy, zx,
                     xy, zz*xx-zx*xz, zy,
                     xz, zx*xy-zy*xx, zz)


@wp.func
def target(F0: wp.mat33d, P: wp.vec3d, k: int, RZ: wp.array(dtype=wp.mat33d), RZF: wp.array(dtype=wp.mat33d),
           Binv: wp.mat44d, C0inv: wp.mat44d, tid: int, FkW: wp.array2d(dtype=wp.mat33d),
           TgW: wp.array2d(dtype=wp.mat44d)):
    """fast_core.target: Tg[0] = Binv [F0 | P] C0inv, Tg[k] = Tg[0] RZF[k] (turn about the joint 6 axis)."""
    Fk = m3(F0, RZ[k])
    FkW[k, tid] = Fk
    if k == 0:
        Tt = wp.mat44d(Fk[0, 0], Fk[0, 1], Fk[0, 2], P[0],
                       Fk[1, 0], Fk[1, 1], Fk[1, 2], P[1],
                       Fk[2, 0], Fk[2, 1], Fk[2, 2], P[2],
                       ZERO, ZERO, ZERO, ONE)
        TgW[0, tid] = mm(mm(Binv, Tt), C0inv)
    else:
        G = TgW[0, tid]
        R = RZF[k]
        H = wp.mat44d()
        for a in range(3):
            for b in range(3):
                s = ZERO
                for c in range(3):
                    s = s+G[a, c]*R[c, b]
                H[a, b] = s
            H[a, 3] = G[a, 3]
        H[3, 3] = ONE
        TgW[k, tid] = H


@wp.func
def fk_range(tid: int, q: vec6d, origin: wp.array(dtype=wp.mat44d), jidx: wp.array(dtype=int),
             Tb: wp.array2d(dtype=wp.mat44d), f0: int, f1: int):
    A = Tb[f0-1, tid]
    for f in range(f0, f1):
        B = origin[f]
        C = wp.mat44d()
        for i in range(3):
            for j in range(3):
                C[i, j] = A[i, 0]*B[0, j]+A[i, 1]*B[1, j]+A[i, 2]*B[2, j]
            C[i, 3] = A[i, 0]*B[0, 3]+A[i, 1]*B[1, 3]+A[i, 2]*B[2, 3]+A[i, 3]
        if jidx[f] >= 0:
            sc = dsincos(q[jidx[f]])
            s = sc[0]
            c = sc[1]
            for i in range(3):
                x0 = C[i, 0]
                x1 = C[i, 1]
                C[i, 0] = x0*c+x1*s
                C[i, 1] = x0*(-s)+x1*c
        Tb[f, tid] = C
        A = C


@wp.func
def pose_ok(F: wp.mat44d, P: wp.vec3d, R: wp.mat33d):
    dx = F[0, 3]-P[0]
    dy = F[1, 3]-P[1]
    dz = F[2, 3]-P[2]
    pe = wp.sqrt(dx*dx+dy*dy+dz*dz)
    re = ZERO
    for a in range(3):
        for b in range(3):
            e = wp.abs(F[a, b]-R[a, b])
            if e > re:
                re = e
    return pe < f64(1e-6) and re < f64(1e-6)


# ============================================================== IK (factored, = fast_core)
@wp.func
def ik_prep(Tg: wp.mat44d, d4: wp.float64, d6: wp.float64):
    px = Tg[0, 3]
    py = Tg[1, 3]
    p5x = px-d6*Tg[0, 2]
    p5y = py-d6*Tg[1, 2]
    r = wp.sqrt(p5x*p5x+p5y*p5y)
    ok = r >= wp.abs(d4)
    psi = ZERO
    ph = ZERO
    if ok:
        psi = datan2(p5y, p5x)
        ph = dacos(clamp1(d4/r))
    return ok, px, py, psi, ph


@wp.func
def ik_shoulder(px: wp.float64, py: wp.float64, psi: wp.float64, ph: wp.float64, s1: wp.float64, d4: wp.float64,
                d6: wp.float64):
    t1 = psi+s1*ph+HALF_PI_
    sc = dsincos(t1)
    sn1 = sc[0]
    c1 = sc[1]
    c5 = (px*sn1-py*c1-d4)/d6
    return wp.abs(c5) <= ONE+f64(1e-12), t1, c1, sn1, c5


@wp.func
def ik_t6(Tg: wp.mat44d, c1: wp.float64, sn1: wp.float64, sn5: wp.float64):
    if wp.abs(sn5) < EPS9:
        return ZERO
    Xx = Tg[0, 0]
    Xy = Tg[0, 1]
    Yx = Tg[1, 0]
    Yy = Tg[1, 1]
    return datan2((-Xy*sn1+Yy*c1)/sn5, (Xx*sn1-Yx*c1)/sn5)


@wp.func
def ik_wrist(Tg: wp.mat44d, c1: wp.float64, sn1: wp.float64, c5: wp.float64, s5: wp.float64, d1: wp.float64,
             a2: wp.float64, a3: wp.float64, d5: wp.float64, d6: wp.float64):
    """fast_core.ik_wrist (closed form of the four T14 entries used)."""
    cc5 = clamp1(c5)
    t5 = s5*dacos(cc5)
    sn5 = s5*wp.sqrt((ONE-cc5)*(ONE+cc5))
    sn6 = ZERO
    c6 = ONE
    if not (wp.abs(sn5) < EPS9):
        a = (-Tg[0, 1]*sn1+Tg[1, 1]*c1)/sn5
        b = (Tg[0, 0]*sn1-Tg[1, 0]*c1)/sn5
        r = wp.sqrt(a*a+b*b)
        sn6 = a/r
        c6 = b/r
    u0 = d5*sn6
    u1 = d5*c6
    u2 = -d6
    wx = Tg[0, 0]*u0+Tg[0, 1]*u1+Tg[0, 2]*u2+Tg[0, 3]
    wy = Tg[1, 0]*u0+Tg[1, 1]*u1+Tg[1, 2]*u2+Tg[1, 3]
    wz = Tg[2, 0]*u0+Tg[2, 1]*u1+Tg[2, 2]*u2+Tg[2, 3]
    x = c1*wx+sn1*wy
    y = wz-d1
    c3 = (x*x+y*y-a2*a2-a3*a3)/(TWO*a2*a3)
    ok = wp.abs(c3) <= ONE+f64(1e-12)
    t234 = ZERO
    if ok:
        v0 = c6*cc5
        v1 = -sn6*cc5
        v2 = -sn5
        vx = Tg[0, 0]*v0+Tg[0, 1]*v1+Tg[0, 2]*v2
        vy = Tg[1, 0]*v0+Tg[1, 1]*v1+Tg[1, 2]*v2
        vz = Tg[2, 0]*v0+Tg[2, 1]*v1+Tg[2, 2]*v2
        t234 = datan2(vz, c1*vx+sn1*vy)
    return ok, t5, sn5, x, y, c3, t234


@wp.func
def ik_elbow(x: wp.float64, y: wp.float64, c3: wp.float64, t234: wp.float64, s3: wp.float64, a2: wp.float64,
             a3: wp.float64):
    """fast_core.ik_elbow."""
    cc3 = clamp1(c3)
    t3 = s3*dacos(cc3)
    k1 = a2+a3*cc3
    k2 = a3*(s3*wp.sqrt((ONE-cc3)*(ONE+cc3)))
    t2 = datan2(y*k1-x*k2, x*k1+y*k2)
    return t2, t3, t234-t2-t3


# ============================================================== collision (= fast_core: float32 + TOL)
@wp.func
def sph_centre(F: wp.mat44d, x: wp.float64, y: wp.float64, z: wp.float64):
    return wp.vec3d(F[0, 0]*x+F[0, 1]*y+F[0, 2]*z+F[0, 3],
                    F[1, 0]*x+F[1, 1]*y+F[1, 2]*z+F[1, 3],
                    F[2, 0]*x+F[2, 1]*y+F[2, 2]*z+F[2, 3])


@wp.func
def frame32(F: wp.mat44d):
    return wp.mat33f(wp.float32(F[0, 0]), wp.float32(F[0, 1]), wp.float32(F[0, 2]),
                     wp.float32(F[1, 0]), wp.float32(F[1, 1]), wp.float32(F[1, 2]),
                     wp.float32(F[2, 0]), wp.float32(F[2, 1]), wp.float32(F[2, 2]))


@wp.func
def trans32(F: wp.mat44d):
    return wp.vec3f(wp.float32(F[0, 3]), wp.float32(F[1, 3]), wp.float32(F[2, 3]))


@wp.func
def xf32(R: wp.mat33f, t: wp.vec3f, x: wp.float32, y: wp.float32, z: wp.float32):
    return wp.vec3f(R[0, 0]*x+R[0, 1]*y+R[0, 2]*z+t[0],
                    R[1, 0]*x+R[1, 1]*y+R[1, 2]*z+t[1],
                    R[2, 0]*x+R[2, 1]*y+R[2, 2]*z+t[2])


@wp.func
def dist32(a: wp.vec3f, b: wp.vec3f):
    dx = a[0]-b[0]
    dy = a[1]-b[1]
    dz = a[2]-b[2]
    return wp.sqrt(dx*dx+dy*dy+dz*dz)


@wp.func
def box_dist32(c: wp.vec3f, b: int, box_c: wp.array(dtype=wp.vec3f), box_R: wp.array(dtype=wp.mat33f),
               box_h: wp.array(dtype=wp.vec3f)):
    bc = box_c[b]
    R = box_R[b]
    h = box_h[b]
    dx = c[0]-bc[0]
    dy = c[1]-bc[1]
    dz = c[2]-bc[2]
    acc = Z32
    for j in range(3):
        lj = dx*R[0, j]+dy*R[1, j]+dz*R[2, j]
        e = wp.abs(lj)-h[j]
        if e > Z32:
            acc = acc+e*e
    return wp.sqrt(acc)


@wp.func
def sdf_at(cx: wp.float64, cy: wp.float64, cz: wp.float64, dist: wp.array3d(dtype=wp.float64), vox_o: wp.vec3d,
           ivox: wp.float64, R0: wp.mat33d, p0: wp.vec3d, outside: wp.float64):
    dx = cx-p0[0]
    dy = cy-p0[1]
    dz = cz-p0[2]
    ix = wp.rint(((dx*R0[0, 0]+dy*R0[1, 0]+dz*R0[2, 0])-vox_o[0])*ivox)
    iy = wp.rint(((dx*R0[0, 1]+dy*R0[1, 1]+dz*R0[2, 1])-vox_o[1])*ivox)
    iz = wp.rint(((dx*R0[0, 2]+dy*R0[1, 2]+dz*R0[2, 2])-vox_o[2])*ivox)
    if ix >= ZERO and ix < f64(dist.shape[0]) and iy >= ZERO and iy < f64(dist.shape[1]) and iz >= ZERO and \
            iz < f64(dist.shape[2]):
        return dist[int(ix), int(iy), int(iz)]
    return outside


@wp.func
def coll_check(tid: int, Tb: wp.array2d(dtype=wp.mat44d), link_f: wp.array(dtype=int), sptr: wp.array(dtype=int),
               floor_chk: wp.array(dtype=int), pairs: wp.array2d(dtype=int), nli: int, npi: int,
               sph: wp.array(dtype=wp.vec4d), bcen: wp.array(dtype=wp.vec3d),
               sp: wp.array2d(dtype=wp.float32), rm: wp.array(dtype=wp.float64), lk: wp.array2d(dtype=wp.float32),
               bobj: wp.array(dtype=wp.float64), bpair: wp.array(dtype=wp.float32), box_c: wp.array(dtype=wp.vec3f),
               box_R: wp.array(dtype=wp.mat33f), box_h: wp.array(dtype=wp.vec3f), box_ex: wp.array2d(dtype=int),
               dist: wp.array3d(dtype=wp.float64), vox_o: wp.vec3d, ivox: wp.float64, R0: wp.mat33d, p0: wp.vec3d,
               skip: int):
    """fast_core.coll_check (stages 0 invariant links, 1 roll links, 2 invariant pairs, 3 roll pairs -> 0 free or
    1 + the stage that collides; skip 1: stage 0 known free, 2: stages 0 and 2 known free). Centres are recomputed
    where the CPU keeps them (same operations, same values): no per-thread work memory."""
    nb = box_c.shape[0]
    nl = link_f.shape[0]
    for stg in range(2):
        if not (stg == 0 and skip >= 1):
            l0 = int(0)
            l1 = nli
            if stg == 1:
                l0 = nli
                l1 = nl
            for l in range(l0, l1):
                F = Tb[link_f[l], tid]
                R = frame32(F)
                t = trans32(F)
                A = xf32(R, t, lk[l, 0], lk[l, 1], lk[l, 2])
                need = False
                chk_floor = floor_chk[l] != 0 and A[2] < lk[l, 4]
                if chk_floor:
                    need = True
                chk_obj = False
                if dist.shape[0] > 0:
                    gc = bcen[l]
                    G = sph_centre(F, gc[0], gc[1], gc[2])
                    if not (sdf_at(G[0], G[1], G[2], dist, vox_o, ivox, R0, p0, MONE) >= bobj[l]):
                        chk_obj = True
                        need = True
                bmask = wp.int64(0)
                for b in range(nb):
                    if box_ex[b, l] == 0:
                        if box_dist32(A, b, box_c, box_R, box_h) < lk[l, 3]:
                            bmask = bmask | (wp.int64(1) << wp.int64(b))
                if bmask != wp.int64(0):
                    need = True
                if need:
                    for s in range(sptr[l], sptr[l+1]):
                        c = xf32(R, t, sp[s, 0], sp[s, 1], sp[s, 2])
                        if chk_floor and c[2] < sp[s, 4]:
                            return 1+stg
                        if bmask != wp.int64(0):
                            for b in range(nb):
                                if ((bmask >> wp.int64(b)) & wp.int64(1)) != wp.int64(0):
                                    if box_dist32(c, b, box_c, box_R, box_h) < sp[s, 3]:
                                        return 1+stg
                        if chk_obj:
                            ps = sph[s]
                            G = sph_centre(F, ps[0], ps[1], ps[2])
                            if sdf_at(G[0], G[1], G[2], dist, vox_o, ivox, R0, p0, BIG) < rm[s]:
                                return 1+stg
    for stg in range(2, 4):
        if not (stg == 2 and skip >= 2):
            q0 = int(0)
            q1 = npi
            if stg == 3:
                q0 = npi
                q1 = pairs.shape[0]
            for pi in range(q0, q1):
                a = pairs[pi, 0]
                b = pairs[pi, 1]
                Fa = Tb[link_f[a], tid]
                Fb = Tb[link_f[b], tid]
                Ra = frame32(Fa)
                ta = trans32(Fa)
                Rb = frame32(Fb)
                tb = trans32(Fb)
                if dist32(xf32(Ra, ta, lk[a, 0], lk[a, 1], lk[a, 2]), xf32(Rb, tb, lk[b, 0], lk[b, 1], lk[b, 2])) < \
                        bpair[pi]:
                    for i in range(sptr[a], sptr[a+1]):
                        ci = xf32(Ra, ta, sp[i, 0], sp[i, 1], sp[i, 2])
                        ri = sp[i, 5]
                        for j in range(sptr[b], sptr[b+1]):
                            if dist32(ci, xf32(Rb, tb, sp[j, 0], sp[j, 1], sp[j, 2])) < ri+sp[j, 5]:
                                return 1+stg
    return 0


# ============================================================== kernels
@wp.kernel
def scan_k(S: wp.array(dtype=wp.vec3d), N: wp.array(dtype=wp.vec3d), X: wp.array(dtype=wp.vec3d),
           RZ: wp.array(dtype=wp.mat33d), RZF: wp.array(dtype=wp.mat33d), roll0: int, so: wp.float64,
           per_label: int,
           dh: wp.array(dtype=wp.float64), Binv: wp.mat44d, C0inv: wp.mat44d,
           origin: wp.array(dtype=wp.mat44d), jidx: wp.array(dtype=int), tool_f: int, f6: int, nf: int,
           link_f: wp.array(dtype=int), sptr: wp.array(dtype=int), floor_chk: wp.array(dtype=int),
           pairs: wp.array2d(dtype=int), nli: int, npi: int, sph: wp.array(dtype=wp.vec4d),
           bcen: wp.array(dtype=wp.vec3d), sp: wp.array2d(dtype=wp.float32),
           rm: wp.array(dtype=wp.float64), lk: wp.array2d(dtype=wp.float32), bobj: wp.array(dtype=wp.float64),
           bpair: wp.array(dtype=wp.float32),
           box_c: wp.array(dtype=wp.vec3f), box_R: wp.array(dtype=wp.mat33f), box_h: wp.array(dtype=wp.vec3f),
           box_ex: wp.array2d(dtype=int), dist: wp.array3d(dtype=wp.float64), vox_o: wp.vec3d, ivox: wp.float64,
           Rob: wp.mat33d, pob: wp.vec3d,
           Tb: wp.array2d(dtype=wp.mat44d), FkW: wp.array2d(dtype=wp.mat33d), TgW: wp.array2d(dtype=wp.mat44d),
           QLW: wp.array2d(dtype=vec6d), WRW: wp.array2d(dtype=vec6d),
           out: wp.array(dtype=wp.int8), npts: int):
    """fast_core.scan_one: rolls in turn, front labels in turn inside, the first free one decides. per_label 0:
    thread = point; 1: thread = (front label, point), tid = label npts + point (the point's answer is the OR of its 4
    threads). Per label q1..q5 (QLW) and its state, per wrist branch the wrist solution (WRW); the frames 1..f6-1 in
    Tb are those of the label last used (rebuilt when the label changes)."""
    tid = wp.tid()
    p = tid % npts
    la = int(0)
    lb = int(4)
    if per_label != 0:
        la = tid//npts
        lb = la+1
    d1 = dh[0]
    a2 = dh[1]
    a3 = dh[2]
    d4 = dh[3]
    d5 = dh[4]
    d6 = dh[5]
    n = N[p]
    F0 = frame0(n, X[p])
    P = S[p]+so*n
    Tb[0, tid] = wp.identity(n=4, dtype=wp.float64)
    target(F0, P, 0, RZ, RZF, Binv, C0inv, tid, FkW, TgW)
    have = int(1)
    res = wp.int8(0)
    ok, px, py, psi, ph = ik_prep(TgW[0, tid], d4, d6)
    if ok:
        ok1, t1, c1, sn1, c5 = ik_shoulder(px, py, psi, ph, ONE, d4, d6)
        if ok1:
            lst = int(0)        # 2 bits per label: 0 not built, 1 no solution, 2 built, 3 roll-invariant part collides
            ws = int(0)         # 2 bits per wrist branch: 0 not solved, 1 solved, 2 no solution
            inT = int(-1)
            for i in range(4):
                if res == wp.int8(0):
                    k = (roll0+i) % 4
                    if ((have >> k) & 1) == 0:
                        target(F0, P, k, RZ, RZF, Binv, C0inv, tid, FkW, TgW)
                        have = have | (1 << k)
                    for lab in range(la, lb):
                        if res == wp.int8(0):
                            i5 = lab//2
                            st = (lst >> (2*lab)) & 3
                            if st == 0:
                                w = (ws >> (2*i5)) & 3
                                if w == 0:
                                    s5 = ONE
                                    if i5 == 1:
                                        s5 = MONE
                                    ok5, t5, sn5, x, y, c3, t234 = ik_wrist(TgW[0, tid], c1, sn1, c5, s5, d1, a2, a3,
                                                                            d5, d6)
                                    WRW[i5, tid] = vec6d(t5, sn5, x, y, c3, t234)
                                    w = 2
                                    if ok5:
                                        w = 1
                                    ws = ws | (w << (2*i5))
                                if w == 2:
                                    st = 1
                                else:
                                    wr = WRW[i5, tid]
                                    s3 = ONE
                                    if lab % 2 == 1:
                                        s3 = MONE
                                    t2, t3, t4 = ik_elbow(wr[2], wr[3], wr[4], wr[5], s3, a2, a3)
                                    QLW[lab, tid] = vec6d(wrap(t1), wrap(t2), wrap(t3), wrap(t4), wrap(wr[0]), ZERO)
                                    st = 2
                                lst = lst | (st << (2*lab))
                            if st == 2:
                                q = QLW[lab, tid]
                                if inT != lab:
                                    fk_range(tid, q, origin, jidx, Tb, 1, f6)
                                    inT = lab
                                q[5] = wrap(ik_t6(TgW[k, tid], c1, sn1, WRW[i5, tid][1]))
                                fk_range(tid, q, origin, jidx, Tb, f6, nf)
                                if pose_ok(Tb[tool_f, tid], P, FkW[k, tid]):
                                    c = coll_check(tid, Tb, link_f, sptr, floor_chk, pairs, nli, npi, sph, bcen, sp, rm, lk, bobj, bpair, box_c,
                                           box_R, box_h, box_ex, dist, vox_o, ivox, Rob, pob, 0)
                                    if c == 0:
                                        res = wp.int8(1)
                                    elif c == 1 or c == 3:
                                        lst = lst | (3 << (2*lab))
    out[tid] = res


@wp.kernel
def nodes_k(PV: wp.array(dtype=wp.vec3d), N: wp.array(dtype=wp.vec3d), X: wp.array(dtype=wp.vec3d),
            RZ: wp.array(dtype=wp.mat33d), RZF: wp.array(dtype=wp.mat33d), roll0: int, so: wp.float64,
            per_label: int,
           dh: wp.array(dtype=wp.float64), Binv: wp.mat44d, C0inv: wp.mat44d,
            origin: wp.array(dtype=wp.mat44d), jidx: wp.array(dtype=int), tool_f: int, f6: int, nf: int,
            link_f: wp.array(dtype=int), sptr: wp.array(dtype=int), floor_chk: wp.array(dtype=int),
            pairs: wp.array2d(dtype=int), nli: int, npi: int, sph: wp.array(dtype=wp.vec4d),
            bcen: wp.array(dtype=wp.vec3d), sp: wp.array2d(dtype=wp.float32),
            rm: wp.array(dtype=wp.float64), lk: wp.array2d(dtype=wp.float32), bobj: wp.array(dtype=wp.float64),
            bpair: wp.array(dtype=wp.float32),
            box_c: wp.array(dtype=wp.vec3f), box_R: wp.array(dtype=wp.mat33f), box_h: wp.array(dtype=wp.vec3f),
            box_ex: wp.array2d(dtype=int), dist: wp.array3d(dtype=wp.float64), vox_o: wp.vec3d, ivox: wp.float64,
            Rob: wp.mat33d, pob: wp.vec3d,
            Tb: wp.array2d(dtype=wp.mat44d), FkW: wp.array2d(dtype=wp.mat33d), TgW: wp.array2d(dtype=wp.mat44d),
            QLW: wp.array2d(dtype=vec6d), WRW: wp.array2d(dtype=vec6d),
            state: wp.array(dtype=wp.int8), qout: wp.array2d(dtype=wp.float64), npts: int):
    """one IK label of fast_core.node_table: thread = (view, label), tid = view 8 + label; state / qout at
    32 view + 8 (roll slot) + label (0 none, 1 collides, 2 free). so, per_label, QLW, WRW unused (scan_k's
    signature)."""
    tid = wp.tid()
    v = tid//8
    lab = tid % 8
    i1 = lab//4
    i5 = (lab//2) % 2
    i3 = lab % 2
    d1 = dh[0]
    a2 = dh[1]
    a3 = dh[2]
    d4 = dh[3]
    d5 = dh[4]
    d6 = dh[5]
    F0 = frame0(N[v], X[v])
    P = PV[v]
    Tb[0, tid] = wp.identity(n=4, dtype=wp.float64)
    for k in range(4):
        target(F0, P, k, RZ, RZF, Binv, C0inv, tid, FkW, TgW)
    for i in range(4):
        state[32*v+8*i+lab] = wp.int8(0)
    s1 = ONE
    if i1 == 1:
        s1 = MONE
    s5 = ONE
    if i5 == 1:
        s5 = MONE
    s3 = ONE
    if i3 == 1:
        s3 = MONE
    ok, px, py, psi, ph = ik_prep(TgW[0, tid], d4, d6)
    if ok:
        ok1, t1, c1, sn1, c5 = ik_shoulder(px, py, psi, ph, s1, d4, d6)
        if ok1:
            ok5, t5, sn5, x, y, c3, t234 = ik_wrist(TgW[0, tid], c1, sn1, c5, s5, d1, a2, a3, d5, d6)
            if ok5:
                t2, t3, t4 = ik_elbow(x, y, c3, t234, s3, a2, a3)
                q = vec6d(wrap(t1), wrap(t2), wrap(t3), wrap(t4), wrap(t5), ZERO)
                fk_range(tid, q, origin, jidx, Tb, 1, f6)
                inv = int(0)        # roll-invariant part: 0 unknown, 1 links free, 2 + pairs free, 3 collides
                for i in range(4):
                    k = (roll0+i) % 4
                    q[5] = wrap(ik_t6(TgW[k, tid], c1, sn1, sn5))
                    fk_range(tid, q, origin, jidx, Tb, f6, nf)
                    if pose_ok(Tb[tool_f, tid], P, FkW[k, tid]):
                        st = wp.int8(1)
                        if inv != 3:
                            c = coll_check(tid, Tb, link_f, sptr, floor_chk, pairs, nli, npi, sph, bcen, sp, rm, lk, bobj, bpair, box_c,
                                           box_R, box_h, box_ex, dist, vox_o, ivox, Rob, pob, inv)
                            if c == 0:
                                st = wp.int8(2)
                            if c == 0 or c == 4:
                                inv = 2
                            elif c == 2:
                                inv = wp.max(inv, 1)
                            else:
                                inv = 3
                        m = 32*v+8*i+lab
                        state[m] = st
                        for a in range(6):
                            qout[m, a] = q[a]


@wp.kernel
def math_k(X: wp.array(dtype=wp.float64), Y: wp.array(dtype=wp.float64), A: wp.array(dtype=wp.float64),
           out: wp.array2d(dtype=wp.float64)):
    """unit test of the deterministic math and wrap (fast_check / tests)."""
    i = wp.tid()
    sc = dsincos(X[i])
    out[i, 0] = sc[0]
    out[i, 1] = sc[1]
    out[i, 2] = datan2(Y[i], X[i])
    out[i, 3] = dacos(A[i])
    out[i, 4] = wrap(X[i])


class GPU:
    """device copies of the robot model and the static scene (object distance field uploaded once); per pose the
    boxes and the object pose; per launch the points. Launch slots keep a launch in flight while the next one is
    prepared; slot 2 (nodes) has its own stream."""

    def __init__(self, M, SCs, CST, RZ, device='cuda:0'):
        wp.init()
        self.dev = device
        (dh, Binv, C0inv, lower, upper, parent, origin, jidx, axis, tool_f, link_f, sph, sptr, floor_chk, bcen, brad,
         pairs, nli, npi, f6, RZF) = M
        d = device
        A = lambda x, dt: wp.array(np.ascontiguousarray(x), dtype=dt, device=d)
        self.nf, self.ns, self.nl = len(parent), len(sph), len(link_f)
        st_c, st_R, st_h, st_ex, sup, obj_box, dist, vox_o, vox, margin, floor, KS = SCs
        sp, rm, lk, bobj, bpair = KS
        self.robot = dict(dh=A(dh, wp.float64), Binv=wp.mat44d(*np.asarray(Binv, float).ravel()),
                          C0inv=wp.mat44d(*np.asarray(C0inv, float).ravel()), origin=A(origin, wp.mat44d),
                          jidx=A(jidx.astype(np.int32), int), tool_f=int(tool_f), f6=int(f6), nf=self.nf,
                          link_f=A(link_f.astype(np.int32), int), sptr=A(sptr.astype(np.int32), int),
                          floor_chk=A(floor_chk.astype(np.int32), int),
                          pairs=A(np.asarray(pairs, np.int32).reshape(-1, 2), int), nli=int(nli), npi=int(npi),
                          sph=A(sph, wp.vec4d), bcen=A(bcen, wp.vec3d), sp=A(sp, wp.float32), rm=A(rm, wp.float64),
                          lk=A(lk, wp.float32), bobj=A(bobj, wp.float64), bpair=A(bpair, wp.float32))
        self.static = dict(dist=A(dist if dist.size else np.zeros((0, 0, 0)), wp.float64),
                           vox_o=wp.vec3d(*np.asarray(vox_o, float)), ivox=1.0/float(vox))     # = scene32
        self.RZ = A(RZ, wp.mat33d)
        self.RZF = A(RZF, wp.mat33d)
        self.so = float(CST[7])
        self.bufs = {}
        self.box_dev = None
        self.scene_ver = 0
        self.streams = {2: wp.Stream(self.dev)}
        self.kernels = {'scan': scan_k, 'nodes': nodes_k}
        self.arg = {k: {a.label: i for i, a in enumerate(kk.adj.args)} for k, kk in self.kernels.items()}

    def _buf(self, kind, n, m, slot):
        pw = lambda x: 1 << max(8, int(math.ceil(math.log2(max(x, 1)))))
        pc, tc = pw(n), pw(m)
        key = (kind, slot, pc, tc)
        if key not in self.bufs:
            d = self.dev
            no = tc if kind == 'scan' else 4*tc
            b = dict(pc=pc, tc=tc, P=wp.empty(3*pc, dtype=wp.vec3d, device=d),
                     Ph=wp.empty(3*pc, dtype=wp.vec3d, device='cpu', pinned=True),
                     Tb=wp.empty((self.nf, tc), dtype=wp.mat44d, device=d),
                     FkW=wp.empty((4, tc), dtype=wp.mat33d, device=d), TgW=wp.empty((4, tc), dtype=wp.mat44d, device=d),
                     QL=wp.empty((4, tc), dtype=vec6d, device=d), WR=wp.empty((2, tc), dtype=vec6d, device=d),
                     out=wp.empty(no, dtype=wp.int8, device=d),
                     out_h=wp.empty(no, dtype=wp.int8, device='cpu', pinned=True),
                     q=wp.empty((no if kind == 'nodes' else 1, 6), dtype=wp.float64, device=d),
                     q_h=wp.empty((no if kind == 'nodes' else 1, 6), dtype=wp.float64, device='cpu', pinned=True),
                     cmd=None, ver=-1, ev=wp.Event(self.dev))
            self.bufs[key] = b
        return self.bufs[key]

    def set_scene(self, SC):
        """float32 boxes (one packed upload) and object pose of this pose (fast_core.scene32)."""
        box_c, box_R, box_h, box_ex, dist, vox_o, vox, Rob, pob = SC[:9]
        d = self.dev
        nb = len(box_c)
        assert nb <= 62, 'box bit mask (int64)'
        if self.box_dev is None or self.box_dev['nb'] != nb:
            parts = [('bc', (nb, 3), np.float32, wp.vec3f), ('bR', (nb, 3, 3), np.float32, wp.mat33f),
                     ('bh', (nb, 3), np.float32, wp.vec3f), ('bex', box_ex.shape, np.int32, int)]
            off, lay = 0, []
            for name, shp, npt, wpt in parts:
                nbytes = int(np.prod(shp))*np.dtype(npt).itemsize
                lay.append((name, off, shp, npt, wpt)); off += (nbytes+15)//16*16
            raw = wp.empty(off, dtype=wp.uint8, device=d)
            raw_h = wp.empty(off, dtype=wp.uint8, device='cpu', pinned=True)
            hb = raw_h.numpy()
            B = dict(nb=nb, raw=raw, raw_h=raw_h, host={}, dev={})
            for name, o, shp, npt, wpt in lay:
                cnt = int(np.prod(shp))
                B['host'][name] = np.frombuffer(hb, dtype=npt, count=cnt, offset=o).reshape(shp)
                nwp = shp[0] if wpt in (wp.vec3f, wp.mat33f) else shp
                B['dev'][name] = wp.array(ptr=raw.ptr+o, dtype=wpt, shape=nwp, device=d)
            self.box_dev = B
            self.scene_ver += 1
        B = self.box_dev
        H = B['host']
        H['bc'][:] = box_c; H['bR'][:] = box_R; H['bh'][:] = box_h; H['bex'][:] = box_ex
        wp.copy(B['raw'], B['raw_h'])
        D = B['dev']
        self.scene = dict(box_c=D['bc'], box_R=D['bR'], box_h=D['bh'], box_ex=D['bex'])
        self.pose_vals = dict(Rob=wp.mat33d(*np.asarray(Rob, float).ravel()), pob=wp.vec3d(*np.asarray(pob, float)))

    def launch(self, kind, S3, N3, X3, roll0, slot, per_label=0):
        """upload the points (one pinned copy) and start the kernel; returns at once (handle for scan_result /
        nodes_result / ready). kind 'scan': S3 = surface points; 'nodes': S3 = tool0 positions of the views."""
        n = len(S3)
        m = n*(4 if per_label else 1) if kind == 'scan' else 8*n
        b = self._buf(kind, n, m, slot)
        h = (b, kind, n, m, roll0, per_label)
        if n == 0:
            return h
        st = self.streams.get(slot)
        if st is None:
            self._launch(b, kind, S3, N3, X3, roll0, per_label, n, m)
        else:
            with wp.ScopedStream(st, sync_enter=True):
                self._launch(b, kind, S3, N3, X3, roll0, per_label, n, m)
        return h

    def ready(self, h):
        return h[2] == 0 or h[0]['ev'].is_complete

    def _launch(self, b, kind, S3, N3, X3, roll0, per_label, n, m):
        pc = b['pc']
        Ph = b['Ph'].numpy()
        Ph[:n] = S3; Ph[pc:pc+n] = N3; Ph[2*pc:2*pc+n] = X3
        wp.copy(b['P'], b['Ph'])
        P = b['P']
        R, St, Sc = self.robot, self.static, self.scene
        if b['cmd'] is None or b['ver'] != self.scene_ver:
            ins = [P[:pc], P[pc:2*pc], P[2*pc:3*pc], self.RZ, self.RZF, int(roll0), self.so, int(per_label),
                   R['dh'], R['Binv'], R['C0inv'], R['origin'], R['jidx'], R['tool_f'], R['f6'], R['nf'],
                   R['link_f'], R['sptr'], R['floor_chk'], R['pairs'], R['nli'], R['npi'], R['sph'], R['bcen'], R['sp'], R['rm'],
                   R['lk'], R['bobj'], R['bpair'], Sc['box_c'], Sc['box_R'], Sc['box_h'], Sc['box_ex'], St['dist'],
                   St['vox_o'], St['ivox'], self.pose_vals['Rob'], self.pose_vals['pob'],
                   b['Tb'], b['FkW'], b['TgW'], b['QL'], b['WR'], b['out']]
            if kind == 'nodes':
                ins.append(b['q'])
            ins.append(n)
            b['cmd'] = wp.launch(self.kernels[kind], dim=m, device=self.dev, block_dim=64, record_cmd=True, inputs=ins)
            b['ver'] = self.scene_ver
        else:
            c, ix = b['cmd'], self.arg[kind]
            c.set_dim(m)
            for k, v in (('roll0', int(roll0)), ('per_label', int(per_label)), ('npts', n)):
                c.set_param_at_index(ix[k], v)
            for k, v in self.pose_vals.items():
                c.set_param_at_index(ix[k], v)
        b['cmd'].launch()
        no = m if kind == 'scan' else 4*m
        wp.copy(b['out_h'], b['out'], count=no)
        if kind == 'nodes':
            wp.copy(b['q_h'], b['q'], count=6*no)
        wp.record_event(b['ev'])

    def scan_result(self, h):
        """scan decision per point (bool, n)."""
        b, kind, n, m, roll0, per_label = h
        if n == 0:
            return np.zeros(0, np.bool_)
        wp.synchronize_event(b['ev'])
        o = b['out_h'].numpy()[:m]
        if per_label:
            return o.reshape(-1, n).any(0)
        return o.astype(np.bool_)

    def nodes_result(self, h):
        """every branch x 4 rolls of every view -> state (nv, 32) int8 (slot 8 roll slot + label), q (32 nv, 6)."""
        b, kind, n, m, roll0, per_label = h
        if n == 0:
            return np.zeros((0, 32), np.int8), np.zeros((0, 6))
        wp.synchronize_event(b['ev'])
        return b['out_h'].numpy()[:32*n].reshape(n, 32), b['q_h'].numpy()[:32*n]


def math_test(X, Y, A, device='cuda:0'):
    wp.init()
    m = len(X)
    out = wp.empty((m, 5), dtype=wp.float64, device=device)
    wp.launch(math_k, dim=m, inputs=[wp.array(X, dtype=wp.float64, device=device),
                                     wp.array(Y, dtype=wp.float64, device=device),
                                     wp.array(A, dtype=wp.float64, device=device), out], device=device)
    wp.synchronize()
    return out.numpy()
