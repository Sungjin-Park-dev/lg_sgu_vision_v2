"""numba core of the fast path (eq_extract v3, setting B, up to the GTSP nodes) - one compiled entry run_pose().

Rules are those of the numpy reference (eq_extract_v2 / v3, ur_model, branch_map_probe); fast_check.py compares the two.
No camera model: the IK target is tool0 at STANDOFF from the surface point along the normal (tool0 z = -n); collision
spheres without camera_link. Roll k = tool0 frame F0 @ Rz(90 k), F0 = (x = row tangent projected, y = z x x, z = -n);
the rolls are tried in the order (roll0 + i) % 4 (roll0 = 1 reproduces the reference camera order: optical frame =
tool0 @ Rz(-90)).

Layout (all in this one file so that numba's on-disk cache never mixes versions of callees):
  1. deterministic float64 sin / cos / atan2 / acos (fast_gpu has the same, op for op: CPU and GPU agree bit for bit),
     FK, closed-form IK factored by roll (q1..q5 once from roll 0, q6 per roll), sphere-model collision split into
     the roll-invariant links / pairs and the roll links / pairs (link bounding spheres prune exactly), scan_one
     (scan decision), node_table (GTSP nodes of one view)
  2. tagged intervals (quad_good / harm_good / intersection), strip footprint extent (StripFoot.extent)
  3. exact reach pieces: polynomial roots (companion matrix + Newton), XP.inv, CoverX cells / rho / next_coverable,
     greedy, ring_cover; sphere-row greedy (v1)
  4. F_IK on strip rows (closed form) and sphere rows (trigonometric polynomials, direct DFT + Aberth roots)
  5. batched collision scan + bisection over every row, plans of the 3 band offsets, uncovered area (ring clip),
     realised views, GTSP nodes (8 branches x 4 rolls, collision)
"""
import math
import numpy as np
import numba
from numba import njit, prange

numba.get_num_threads()
# launch the threading layer now: run_pose / rows_scan / ... are plain cached functions that call parallel ones, and
# code loaded from the cache resolves the threading symbols (numba_parallel_for, ...) only if the layer is up (else a
# call through a null pointer)

PI = math.pi
TWO_PI = 2*math.pi
CAP_IV = 64

# const vector indices (fast_data.build)
C_WD, C_TANU, C_TANV, C_MPOS, C_SCAN, C_BIS, C_CAP, C_STANDOFF, C_OFF5, C_D1, C_D4, C_D5, C_SHLO, C_SHHI = range(14)


# =========================================================================================== 1. robot
# ---- deterministic float64 math: sin / cos / atan2 / acos from + - * / sqrt rint and compares only (FreeBSD msun
# algorithms). fast_gpu has the same functions op for op (no FMA on either side), so the CPU and the GPU give the same
# bits by construction. Errors vs long double (2e6 inputs): sin 0.79, cos 0.76, atan2 1.18, acos 0.88 ulp.
INVPIO2 = 6.36619772367581382433e-01
PIO2_1, PIO2_2, PIO2_2T = 1.57079632673412561417e+00, 6.07710050630396597660e-11, 2.02226624879595063154e-21
S1, S2, S3 = -1.66666666666666324348e-01, 8.33333333332248946124e-03, -1.98412698298579493134e-04
S4, S5, S6 = 2.75573137070700676789e-06, -2.50507602534068634195e-08, 1.58969099521155010221e-10
C1, C2, C3 = 4.16666666666666019037e-02, -1.38888888888741095749e-03, 2.48015872894767294178e-05
C4, C5, C6 = -2.75573143513906633035e-07, 2.08757232129817482790e-09, -1.13596475577881948265e-11
AH0, AH1, AH2, AH3 = 4.63647609000806093515e-01, 7.85398163397448278999e-01, 9.82793723247329054082e-01, \
    1.57079632679489655800e+00
AL0, AL1, AL2, AL3 = 2.26987774529616870924e-17, 3.06161699786838301793e-17, 1.39033110312309984516e-17, \
    6.12323399573676603587e-17
T0, T1, T2, T3 = 3.33333333333329318027e-01, -1.99999999998764832476e-01, 1.42857142725034663711e-01, \
    -1.11111104054623557880e-01
T4, T5, T6, T7 = 9.09088713343650656196e-02, -7.69187620504482999495e-02, 6.66107313738753120669e-02, \
    -5.83357013379057348645e-02
T8, T9, T10 = 4.97687799461593236017e-02, -3.65315727442169155270e-02, 1.62858201153657823623e-02
PI_LO = 1.2246467991473531772E-16
PIO2_HI, PIO2_LO = 1.57079632679489655800e+00, 6.12323399573676603587e-17
PS0, PS1, PS2 = 1.66666666666666657415e-01, -3.25565818622400915405e-01, 2.01212532134862925881e-01
PS3, PS4, PS5 = -4.00555345006794114027e-02, 7.91534994289814532176e-04, 3.47933107596021167570e-05
QS1, QS2, QS3, QS4 = -2.40339491173441421878e+00, 2.02094576023350569471e+00, -6.88283971605453293030e-01, \
    7.70381505559019352791e-02
SPLIT = 134217729.0                                     # 2^27 + 1 (Veltkamp)
HALF_PI = PI/2


@njit(cache=True)
def k_sin(x, y):
    z = x*x
    w = z*z
    r = S2+z*(S3+z*S4)+z*w*(S5+z*S6)
    v = z*x
    return x-((z*(0.5*y-v*r)-y)-v*S1)


@njit(cache=True)
def k_cos(x, y):
    z = x*x
    w = z*z
    r = z*(C1+z*(C2+z*C3))+w*w*(C4+z*(C5+z*C6))
    hz = 0.5*z
    w = 1.0-hz
    return w+(((1.0-w)-hz)+(z*r-x*y))


@njit(cache=True)
def dsincos(x):
    """(sin x, cos x) for |x| < 2^20 pi/2: x = n pi/2 + (y0 + y1) (__ieee754_rem_pio2, medium case)."""
    n = np.rint(x*INVPIO2)
    t = x-n*PIO2_1
    w = n*PIO2_2
    r = t-w
    w = n*PIO2_2T-((t-r)-w)
    y0 = r-w
    y1 = (r-y0)-w
    s = k_sin(y0, y1)
    c = k_cos(y0, y1)
    q = int(n) & 3
    if q == 0:
        return s, c
    if q == 1:
        return c, -s
    if q == 2:
        return -s, -c
    return -c, s


@njit(cache=True)
def datan_pos(ax, d):
    """atan(ax + d), ax >= 0, d tiny (its first-order term d / (1 + ax^2) goes into the final rounding)."""
    if ax >= 7.378697629483821e+19:                 # 2^66
        return AH3+AL3
    c = d/(1.0+ax*ax)
    idx = -1
    if ax < 0.4375:
        if ax < 7.450580596923828e-09:              # 2^-27
            return ax+d
        t = ax
    elif ax < 1.1875:
        if ax < 0.6875:
            idx = 0; t = (2.0*ax-1.0)/(2.0+ax)
        else:
            idx = 1; t = (ax-1.0)/(ax+1.0)
    elif ax < 2.4375:
        idx = 2; t = (ax-1.5)/(1.0+1.5*ax)
    else:
        idx = 3; t = -1.0/ax
    z = t*t
    w = z*z
    s1 = z*(T0+w*(T2+w*(T4+w*(T6+w*(T8+w*T10)))))
    s2 = w*(T1+w*(T3+w*(T5+w*(T7+w*T9))))
    if idx < 0:
        return t-(t*(s1+s2)-c)
    if idx == 0:
        hi = AH0; lo = AL0
    elif idx == 1:
        hi = AH1; lo = AL1
    elif idx == 2:
        hi = AH2; lo = AL2
    else:
        hi = AH3; lo = AL3
    return hi-(((t*(s1+s2)-lo)-c)-t)


@njit(cache=True)
def datan2(y, x):
    """atan2 of finite arguments; y == 0: y if x >= 0 else pi (zero signs not looked at). ay - q ax exact (Dekker
    product, no FMA) corrects the rounding of q = ay / ax."""
    if y == 0.0:
        if x >= 0.0:
            return y
        return PI
    if x == 0.0:
        return HALF_PI if y > 0.0 else -HALF_PI
    ay = abs(y); ax = abs(x)
    q = ay/ax
    p = q*ax
    cq = SPLIT*q; qh = cq-(cq-q); ql = q-qh
    ca = SPLIT*ax; ah = ca-(ca-ax); al = ax-ah
    e = ((qh*ah-p)+qh*al+ql*ah)+ql*al
    d = ((ay-p)-e)/ax
    z = datan_pos(q, d)
    if x > 0.0:
        return z if y > 0.0 else -z
    if y > 0.0:
        return PI-(z-PI_LO)
    return (z-PI_LO)-PI


@njit(cache=True)
def dacos(x):
    """acos, x in [-1, 1] (callers clamp)."""
    ax = abs(x)
    if ax >= 1.0:
        return 0.0 if x > 0.0 else PI+2.0*PIO2_LO
    if ax < 0.5:
        if ax <= 6.938893903907228e-18:             # 2^-57
            return PIO2_HI+PIO2_LO
        z = x*x
        p = z*(PS0+z*(PS1+z*(PS2+z*(PS3+z*(PS4+z*PS5)))))
        q = 1.0+z*(QS1+z*(QS2+z*(QS3+z*QS4)))
        r = p/q
        return PIO2_HI-(x-(PIO2_LO-x*r))
    if x < 0.0:
        z = (1.0+x)*0.5
        p = z*(PS0+z*(PS1+z*(PS2+z*(PS3+z*(PS4+z*PS5)))))
        q = 1.0+z*(QS1+z*(QS2+z*(QS3+z*QS4)))
        s = math.sqrt(z)
        r = p/q
        w = r*s-PIO2_LO
        return PI-2.0*(s+w)
    z = (1.0-x)*0.5
    s = math.sqrt(z)
    cs = SPLIT*s                                    # df = high half of s: df*df exact
    df = cs-(cs-s)
    c = (z-df*df)/(s+df)
    p = z*(PS0+z*(PS1+z*(PS2+z*(PS3+z*(PS4+z*PS5)))))
    q = 1.0+z*(QS1+z*(QS2+z*(QS3+z*QS4)))
    r = p/q
    w = r*s+c
    return 2.0*(df+w)


@njit(cache=True)
def wrap(x):
    """into [-pi, pi): fmod is exact (the GPU's wrap is the same)."""
    y = np.fmod(x+PI, TWO_PI)
    if y < 0.0:
        y = y+TWO_PI
    return y-PI


# ---- small linear algebra (rows 0..2 of 4x4 rigid transforms)
@njit(cache=True)
def mm4(A, B, out):
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += A[i, k]*B[k, j]
            out[i, j] = s


@njit(cache=True)
def matmul3(A, B, out):
    for a in range(3):
        for b in range(3):
            s = 0.0
            for c in range(3):
                s += A[a, c]*B[c, b]
            out[a, b] = s


@njit(cache=True)
def frame0(nx, ny, nz, Xx, Xy, Xz, F0):
    """tool0 frame of roll 0: z = -n, x = X projected and normalised, y = z x x."""
    zx, zy, zz = -nx, -ny, -nz
    dot = Xx*zx+Xy*zy+Xz*zz
    xx, xy, xz = Xx-dot*zx, Xy-dot*zy, Xz-dot*zz
    nrm = math.sqrt(xx*xx+xy*xy+xz*xz)
    xx /= nrm; xy /= nrm; xz /= nrm
    F0[0, 0] = xx; F0[1, 0] = xy; F0[2, 0] = xz
    F0[0, 1] = zy*xz-zz*xy; F0[1, 1] = zz*xx-zx*xz; F0[2, 1] = zx*xy-zy*xx
    F0[0, 2] = zx; F0[1, 2] = zy; F0[2, 2] = zz


# ---- FK (serial chain, parent f - 1, revolute joints about +z: checked in fast_run)
@njit(cache=True)
def fk_range(q, origin, jidx, T, f0, f1):
    """frames f0..f1-1 (rows 0..2): T[f] = T[f-1] origin[f] Rz(q[jidx[f]])."""
    for f in range(f0, f1):
        A = T[f-1]; B = origin[f]; C = T[f]
        for i in range(3):
            a0, a1, a2 = A[i, 0], A[i, 1], A[i, 2]
            for j in range(3):
                C[i, j] = a0*B[0, j]+a1*B[1, j]+a2*B[2, j]
            C[i, 3] = a0*B[0, 3]+a1*B[1, 3]+a2*B[2, 3]+A[i, 3]
        if jidx[f] >= 0:
            s, c = dsincos(q[jidx[f]])
            for i in range(3):
                x0, x1 = C[i, 0], C[i, 1]
                C[i, 0] = x0*c+x1*s
                C[i, 1] = x0*(-s)+x1*c


@njit(cache=True)
def fk_init(T):
    for i in range(4):
        for j in range(4):
            T[0, i, j] = 1.0 if i == j else 0.0


@njit(cache=True)
def pose_ok(T, tool_f, P, R):
    """FK check of UR20Camera.solve (position and rotation error < 1e-6)."""
    F = T[tool_f]
    dx, dy, dz = F[0, 3]-P[0], F[1, 3]-P[1], F[2, 3]-P[2]
    pe = math.sqrt(dx*dx+dy*dy+dz*dz)
    re = 0.0
    for a in range(3):
        for b in range(3):
            e = abs(F[a, b]-R[a, b])
            if e > re:
                re = e
    return pe < 1e-6 and re < 1e-6


# ---- closed-form IK, factored by what each part depends on. Rolling the tool about its z axis (= joint 6 axis) only
# changes q6, so q1..q5 come once from roll 0 (Tg0) and q6 per roll (Tg_k: exact column permutation of Tg0).
@njit(cache=True)
def ik_prep(Tg, d4, d6):
    """-> (ok, px, py, psi, ph): wrist centre p5 off the base axis by >= |d4| (both shoulders)."""
    px, py = Tg[0, 3], Tg[1, 3]
    p5x, p5y = px-d6*Tg[0, 2], py-d6*Tg[1, 2]
    r = math.sqrt(p5x*p5x+p5y*p5y)
    if not (r >= abs(d4)):
        return False, px, py, 0.0, 0.0
    return True, px, py, datan2(p5y, p5x), dacos(min(max(d4/r, -1.0), 1.0))


@njit(cache=True)
def ik_shoulder(px, py, psi, ph, s1, d4, d6):
    """-> (ok, t1, c1, sn1, c5)."""
    t1 = psi+s1*ph+HALF_PI
    sn1, c1 = dsincos(t1)
    c5 = (px*sn1-py*c1-d4)/d6
    return abs(c5) <= 1+1e-12, t1, c1, sn1, c5


@njit(cache=True)
def ik_t6(Tg, c1, sn1, sn5):
    """q6 (before wrap) of the target Tg (rows of Tg^-1: Xx = Tg00, Xy = Tg01, Yx = Tg10, Yy = Tg11)."""
    if abs(sn5) < 1e-9:
        return 0.0
    Xx, Xy, Yx, Yy = Tg[0, 0], Tg[0, 1], Tg[1, 0], Tg[1, 1]
    return datan2((-Xy*sn1+Yy*c1)/sn5, (Xx*sn1-Yx*c1)/sn5)


@njit(cache=True)
def ik_wrist(Tg, c1, sn1, c5, s5, dh):
    """-> (ok, t5, sn5, x, y, c3, t234): joint 5 and the planar 3R problem of T14 = T01^-1 Tg (T45 T56)^-1 (Tg = roll
    0), only the four entries used: (x, y) = T14[0:2, 3] from the wrist point p4 = Tg (d5 s6, d5 c6, -d6), t234 =
    atan2(T14[1, 0], T14[0, 0]) from v = R_Tg (c6 c5, -s6 c5, -s5) (UR DH: alpha1 = pi/2, alpha5 = -pi/2, a1 = a4 = a5
    = a6 = 0). sin q5 = s5 sqrt((1 - c5)(1 + c5)), (s6, c6) = the normalised atan2 arguments of ik_t6."""
    d1, a2, a3, d5, d6 = dh[0], dh[1], dh[2], dh[4], dh[5]
    cc5 = min(max(c5, -1.0), 1.0)
    t5 = s5*dacos(cc5)
    sn5 = s5*math.sqrt((1.0-cc5)*(1.0+cc5))
    if abs(sn5) < 1e-9:
        sn6, c6 = 0.0, 1.0                           # q6 = 0 (ik_t6)
    else:
        a = (-Tg[0, 1]*sn1+Tg[1, 1]*c1)/sn5
        b = (Tg[0, 0]*sn1-Tg[1, 0]*c1)/sn5
        r = math.sqrt(a*a+b*b)
        sn6, c6 = a/r, b/r
    u0, u1, u2 = d5*sn6, d5*c6, -d6
    wx = Tg[0, 0]*u0+Tg[0, 1]*u1+Tg[0, 2]*u2+Tg[0, 3]
    wy = Tg[1, 0]*u0+Tg[1, 1]*u1+Tg[1, 2]*u2+Tg[1, 3]
    wz = Tg[2, 0]*u0+Tg[2, 1]*u1+Tg[2, 2]*u2+Tg[2, 3]
    x = c1*wx+sn1*wy
    y = wz-d1
    c3 = (x*x+y*y-a2*a2-a3*a3)/(2*a2*a3)
    if not (abs(c3) <= 1+1e-12):
        return False, t5, sn5, x, y, c3, 0.0
    u0, u1, u2 = c6*cc5, -sn6*cc5, -sn5
    vx = Tg[0, 0]*u0+Tg[0, 1]*u1+Tg[0, 2]*u2
    vy = Tg[1, 0]*u0+Tg[1, 1]*u1+Tg[1, 2]*u2
    vz = Tg[2, 0]*u0+Tg[2, 1]*u1+Tg[2, 2]*u2
    return True, t5, sn5, x, y, c3, datan2(vz, c1*vx+sn1*vy)


@njit(cache=True)
def ik_elbow(x, y, c3, t234, s3, a2, a3):
    """-> (t2, t3, t4): t2 = atan2(y, x) - atan2(a3 s3, a2 + a3 c3) as one atan2 (q2 = wrap(t2) is the same angle)."""
    cc3 = min(max(c3, -1.0), 1.0)
    t3 = s3*dacos(cc3)
    k1 = a2+a3*cc3
    k2 = a3*(s3*math.sqrt((1.0-cc3)*(1.0+cc3)))
    t2 = datan2(y*k1-x*k2, x*k1+y*k2)
    return t2, t3, t234-t2-t3


# ---- collision: every test TOL more conservative than the float64 rules; frames (IK, FK) stay float64
# Floor, boxes, self pairs: sphere / bound centres in float32 from the float64 frame, distances in float32, compared
# with threshold + TOL (fast_run.collision_tables: TOL >= 4 x the float32 error bound of every distance compared, so
# whatever collides in exact or float64 arithmetic collides here; only a clearance within about TOL of a threshold can
# collide here and not in float64). Thresholds are precomputed float32 values rounded up. Object field: a table
# lookup, so the voxel must be the reference's - centre and voxel index in float64 (a float32 index can land on the
# neighbouring voxel near a rounding boundary), compared with r + margin + TOL. Nothing is decided twice. Bound
# spheres prune with 2 TOL (field: + sqrt3 vox, the EDT is 1-Lipschitz): a pruned link / box / pair could not have
# collided in the test either, so the decision does not depend on the pruning.
Z32 = np.float32(0.0)
BIG = 1.0e300                 # "outside the grid" for a sphere centre (only compared with r + margin)


@njit(cache=True)
def box_dist32(cx, cy, cz, b, box_c, box_R, box_h):
    dx = cx-box_c[b, 0]
    dy = cy-box_c[b, 1]
    dz = cz-box_c[b, 2]
    acc = Z32
    for j in range(3):
        lj = dx*box_R[b, 0, j]+dy*box_R[b, 1, j]+dz*box_R[b, 2, j]
        e = abs(lj)-box_h[b, j]
        if e > Z32:
            acc = acc+e*e
    return np.sqrt(acc)


@njit(cache=True)
def sdf_at(cx, cy, cz, dist, vox_o, ivox, R0, p0, outside):
    """object field at the voxel nearest to the world point, float64 (`outside` outside the grid: BIG for a sphere
    centre as the reference, -1 for a link bound centre - its member spheres may still reach into the grid). x ivox
    (= 1 / vox) instead of / vox: the GPU's float64 division costs 0.4 ms per scan; the index can differ from the
    divided one only within ~1e-13 voxel of a rounding boundary, where both voxels are nearest to 1e-16 m (the float64
    path and the numpy reference already differ at that level: different operation order)."""
    dx, dy, dz = cx-p0[0], cy-p0[1], cz-p0[2]
    ix = np.rint(((dx*R0[0, 0]+dy*R0[1, 0]+dz*R0[2, 0])-vox_o[0])*ivox)
    iy = np.rint(((dx*R0[0, 1]+dy*R0[1, 1]+dz*R0[2, 1])-vox_o[1])*ivox)
    iz = np.rint(((dx*R0[0, 2]+dy*R0[1, 2]+dz*R0[2, 2])-vox_o[2])*ivox)
    if 0 <= ix < dist.shape[0] and 0 <= iy < dist.shape[1] and 0 <= iz < dist.shape[2]:
        return dist[int(ix), int(iy), int(iz)]
    return outside


@njit(cache=True)
def coll_check(T, M, SC, cw, lw, done, skip):
    """collision check of the configuration whose frames are T (branch_map_probe.collision_free rules, float32 + TOL as
    above) in four stages: 0 roll-invariant links (0..nli-1) and 1 roll links (nli..) against floor / boxes / object
    field, 2 invariant pairs (0..npi-1) and 3 roll pairs (npi..; M[16] has the invariant pairs first) for self
    collision. -> 0 free, else 1 + the stage that collides. skip: 1 skips stage 0, 2 skips stages 0 and 2 (known free
    for the same frames 0..f6-1, whose lw / done / cw entries must be from that earlier call). SC (scene32): boxes
    in float32, object pose and grid in float64; per sphere sp = local centre, box threshold, floor threshold, pair
    half radius (float32) and rm = r + margin + TOL (float64); per link lk = local bound centre, box and floor prune
    thresholds (float32), bobj = object prune threshold (float64); per pair bpair (float32). The field uses the
    float64 local centres of M (sph, bcen). One function on purpose: numba does not inline it, and each call copies
    the model and scene arguments."""
    link_f, sph, sptr, floor_chk, bcen, pairs, nli, npi = M[10], M[11], M[12], M[13], M[14], M[16], M[17], M[18]
    box_c, box_R, box_h, box_ex, dist, vox_o, ivox, R0, p0, sp, rm, lk, bobj, bpair = SC
    nb = box_c.shape[0]
    hasobj = dist.shape[0] > 0
    for stg in range(2):                        # links
        if stg == 0 and skip >= 1:
            continue
        for l in range(0 if stg == 0 else nli, nli if stg == 0 else link_f.shape[0]):
            F = T[link_f[l]]
            r00 = np.float32(F[0, 0]); r01 = np.float32(F[0, 1]); r02 = np.float32(F[0, 2])
            r10 = np.float32(F[1, 0]); r11 = np.float32(F[1, 1]); r12 = np.float32(F[1, 2])
            r20 = np.float32(F[2, 0]); r21 = np.float32(F[2, 1]); r22 = np.float32(F[2, 2])
            t0 = np.float32(F[0, 3]); t1 = np.float32(F[1, 3]); t2 = np.float32(F[2, 3])
            bx, by_, bz = lk[l, 0], lk[l, 1], lk[l, 2]
            ax = r00*bx+r01*by_+r02*bz+t0
            ay = r10*bx+r11*by_+r12*bz+t1
            az = r20*bx+r21*by_+r22*bz+t2
            lw[l, 0] = ax; lw[l, 1] = ay; lw[l, 2] = az
            done[l] = False
            need = False
            chk_floor = floor_chk[l] and az < lk[l, 4]
            if chk_floor:
                need = True
            chk_obj = False
            if hasobj:
                gx, gy, gz = bcen[l, 0], bcen[l, 1], bcen[l, 2]        # float64 (bx.. are float32)
                if not (sdf_at(F[0, 0]*gx+F[0, 1]*gy+F[0, 2]*gz+F[0, 3], F[1, 0]*gx+F[1, 1]*gy+F[1, 2]*gz+F[1, 3],
                               F[2, 0]*gx+F[2, 1]*gy+F[2, 2]*gz+F[2, 3], dist, vox_o, ivox, R0, p0, -1.0) >= bobj[l]):
                    chk_obj = True; need = True
            bmask = 0                              # boxes near the bound: only these can touch a member sphere
            for b in range(nb):
                if box_ex[b, l]:
                    continue
                if box_dist32(ax, ay, az, b, box_c, box_R, box_h) < lk[l, 3]:
                    bmask |= 1 << b
            if bmask != 0:
                need = True
            if not need:
                continue
            done[l] = True
            for s in range(sptr[l], sptr[l+1]):
                sx, sy, sz = sp[s, 0], sp[s, 1], sp[s, 2]
                cx = r00*sx+r01*sy+r02*sz+t0
                cy = r10*sx+r11*sy+r12*sz+t1
                cz = r20*sx+r21*sy+r22*sz+t2
                cw[s, 0] = cx; cw[s, 1] = cy; cw[s, 2] = cz
                if chk_floor and cz < sp[s, 4]:
                    return 1+stg
                if bmask != 0:
                    for b in range(nb):
                        if ((bmask >> b) & 1) != 0:
                            if box_dist32(cx, cy, cz, b, box_c, box_R, box_h) < sp[s, 3]:
                                return 1+stg
                if chk_obj:
                    px, py, pz = sph[s, 0], sph[s, 1], sph[s, 2]
                    if sdf_at(F[0, 0]*px+F[0, 1]*py+F[0, 2]*pz+F[0, 3], F[1, 0]*px+F[1, 1]*py+F[1, 2]*pz+F[1, 3],
                              F[2, 0]*px+F[2, 1]*py+F[2, 2]*pz+F[2, 3], dist, vox_o, ivox, R0, p0, BIG) < rm[s]:
                        return 1+stg
    for stg in range(2, 4):                     # pairs
        if stg == 2 and skip >= 2:
            continue
        for pi in range(0 if stg == 2 else npi, npi if stg == 2 else pairs.shape[0]):
            a, b = pairs[pi, 0], pairs[pi, 1]
            dx = lw[a, 0]-lw[b, 0]
            dy = lw[a, 1]-lw[b, 1]
            dz = lw[a, 2]-lw[b, 2]
            if not (np.sqrt(dx*dx+dy*dy+dz*dz) < bpair[pi]):
                continue
            for l in (a, b):
                if not done[l]:
                    F = T[link_f[l]]
                    r00 = np.float32(F[0, 0]); r01 = np.float32(F[0, 1]); r02 = np.float32(F[0, 2])
                    r10 = np.float32(F[1, 0]); r11 = np.float32(F[1, 1]); r12 = np.float32(F[1, 2])
                    r20 = np.float32(F[2, 0]); r21 = np.float32(F[2, 1]); r22 = np.float32(F[2, 2])
                    t0 = np.float32(F[0, 3]); t1 = np.float32(F[1, 3]); t2 = np.float32(F[2, 3])
                    for s in range(sptr[l], sptr[l+1]):
                        sx, sy, sz = sp[s, 0], sp[s, 1], sp[s, 2]
                        cw[s, 0] = r00*sx+r01*sy+r02*sz+t0
                        cw[s, 1] = r10*sx+r11*sy+r12*sz+t1
                        cw[s, 2] = r20*sx+r21*sy+r22*sz+t2
                    done[l] = True
            for i in range(sptr[a], sptr[a+1]):
                for j in range(sptr[b], sptr[b+1]):
                    dx = cw[i, 0]-cw[j, 0]
                    dy = cw[i, 1]-cw[j, 1]
                    dz = cw[i, 2]-cw[j, 2]
                    if np.sqrt(dx*dx+dy*dy+dz*dz) < sp[i, 5]+sp[j, 5]:
                        return 1+stg
    return 0


@njit(cache=True)
def scene32(box_c, box_R, box_h, box_ex, dist, vox_o, vox, Rob, pob, KS):
    """collision scene of coll_check from a float64 scene and the static tables KS (fast_run.collision_tables): boxes
    as float32 copies (rounded to nearest), the object field and pose as they are, 1 / vox."""
    sp, rm, lk, bobj, bpair = KS
    return (box_c.astype(np.float32), box_R.astype(np.float32), box_h.astype(np.float32), box_ex, dist, vox_o,
            1.0/vox, Rob, pob, sp, rm, lk, bobj, bpair)


@njit(cache=True)
def make_work(M):
    """per-thread work: T (frames), W4 (4x4 temporaries), cw / lw / done (collision), F0, Fk (4 rolls), Tg (4 rolls),
    P, q, have (roll targets built), st / qn (node table 4 rolls x 8 labels)."""
    parent = M[5]; sph = M[11]; link_f = M[10]
    nf = parent.shape[0]; nl = link_f.shape[0]
    T = np.empty((nf, 4, 4))
    fk_init(T)
    return (T, np.empty((8, 4, 4)), np.empty((sph.shape[0], 3), np.float32), np.empty((nl, 3), np.float32),
            np.empty(nl, np.bool_),
            np.empty((3, 3)), np.empty((4, 3, 3)), np.empty((4, 4, 4)), np.empty(3), np.empty(6),
            np.zeros(4, np.bool_), np.zeros((4, 8), np.int8), np.empty((4, 8, 6)))


@njit(cache=True)
def target(F0, P, k, RZ, RZF, Binv, C0inv, Fk, Tg, W4):
    """roll k: requested tool0 orientation Fk[k] = F0 Rz(90 k) and flange IK target Tg[k]. Tg[0] = Binv [F0 | P]
    C0inv; Tg[k] = Tg[0] RZF[k]: the roll is a turn about the joint 6 axis (RZF = C0 Rz(90 k) C0inv snapped to 0 / +-1,
    so Tg[k] is an exact column permutation of Tg[0] and q1..q5 do not depend on the roll, also in floating point).
    tool0 z is off the joint 6 axis by the URDF <-> DH residual of C0 (3.7e-10 rad for the UR20 here): the turned
    target differs from Fk[k] by that much, far inside the 1e-6 FK check. Tg[0] must be built first."""
    matmul3(F0, RZ[k], Fk[k])
    H = Tg[k]
    if k == 0:
        Tt = W4[0]; A = W4[1]
        for a in range(3):
            for b in range(3):
                Tt[a, b] = Fk[0, a, b]
            Tt[a, 3] = P[a]
        Tt[3, 0] = 0.0; Tt[3, 1] = 0.0; Tt[3, 2] = 0.0; Tt[3, 3] = 1.0
        mm4(Binv, Tt, A); mm4(A, C0inv, H)
        return
    G = Tg[0]
    for a in range(3):
        for b in range(3):
            s = 0.0
            for c in range(3):
                s += G[a, c]*RZF[k, c, b]
            H[a, b] = s
        H[a, 3] = G[a, 3]
    H[3, 0] = 0.0; H[3, 1] = 0.0; H[3, 2] = 0.0; H[3, 3] = 1.0


@njit(cache=True)
def make_scan_work(M):
    """per-thread scan caches: frames TL (1..f6-1 of each front label), joints QL, label state LST; wrist solutions WR
    and their state WS per wrist branch."""
    nf = M[5].shape[0]
    TL = np.empty((4, nf, 4, 4))
    for lab in range(4):
        fk_init(TL[lab])
    return TL, np.empty((4, 6)), np.zeros(4, np.int8), np.empty((2, 6)), np.zeros(2, np.int8)


@njit(cache=True)
def scan_one(S, N, X, M, SC, CST, RZ, roll0, Wk, Ws):
    """scan decision of one surface point: some front-branch IK solution (FK checked) at some roll is collision free.
    Rolls (roll0 + i) % 4 in turn, front labels in turn inside (col_eval's order: the first roll has a free solution
    for almost every point). Per label q1..q5 and frames 1..f6-1 are built on first use and kept; per (roll, label)
    q6, frames f6.., the FK check and one coll_check. A label whose roll-invariant part collides is dropped for the
    other rolls. (The invariant collision entries are not kept per label: a label is rarely tried at a second roll,
    and keeping them costs more than it saves - measured.)"""
    dh, Binv, C0inv, origin, jidx, tool_f = M[0], M[1], M[2], M[6], M[7], M[9]
    f6, RZF = M[19], M[20]
    nf = M[5].shape[0]
    T, W4, cw, lw, done, F0, Fk, Tg, P, q, have, st, qn = Wk
    TL, QL, LST, WR, WS = Ws
    a2, a3, d4, d6 = dh[1], dh[2], dh[3], dh[5]
    so = CST[C_STANDOFF]
    frame0(N[0], N[1], N[2], X[0], X[1], X[2], F0)
    for a in range(3):
        P[a] = S[a]+so*N[a]
    for k in range(4):
        have[k] = False
    target(F0, P, 0, RZ, RZF, Binv, C0inv, Fk, Tg, W4); have[0] = True
    ok, px, py, psi, ph = ik_prep(Tg[0], d4, d6)
    if not ok:
        return False
    ok, t1, c1, sn1, c5 = ik_shoulder(px, py, psi, ph, 1.0, d4, d6)       # front: s1 = +1
    if not ok:
        return False
    for lab in range(4):
        LST[lab] = 0          # 0 not built, 1 no solution, 2 built, 3 its roll-invariant part collides
    WS[0] = 0; WS[1] = 0      # 0 not solved, 1 solved, 2 no solution
    for i in range(4):
        k = (roll0+i) % 4
        if not have[k]:
            target(F0, P, k, RZ, RZF, Binv, C0inv, Fk, Tg, W4); have[k] = True
        for lab in range(4):
            i5 = lab >> 1
            if LST[lab] == 0:
                if WS[i5] == 0:
                    ok5, t5, sn5, x, y, c3, t234 = ik_wrist(Tg[0], c1, sn1, c5, 1.0 if i5 == 0 else -1.0, dh)
                    WR[i5, 0] = t5; WR[i5, 1] = sn5; WR[i5, 2] = x; WR[i5, 3] = y; WR[i5, 4] = c3; WR[i5, 5] = t234
                    WS[i5] = 1 if ok5 else 2
                if WS[i5] == 2:
                    LST[lab] = 1
                    continue
                t2, t3, t4 = ik_elbow(WR[i5, 2], WR[i5, 3], WR[i5, 4], WR[i5, 5], 1.0 if (lab & 1) == 0 else -1.0,
                                      a2, a3)
                Q = QL[lab]
                Q[0] = wrap(t1); Q[1] = wrap(t2); Q[2] = wrap(t3); Q[3] = wrap(t4); Q[4] = wrap(WR[i5, 0])
                fk_range(Q, origin, jidx, TL[lab], 1, f6)
                LST[lab] = 2
            if LST[lab] != 2:
                continue
            Q = QL[lab]; Tl = TL[lab]
            Q[5] = wrap(ik_t6(Tg[k], c1, sn1, WR[i5, 1]))
            fk_range(Q, origin, jidx, Tl, f6, nf)
            if not pose_ok(Tl, tool_f, P, Fk[k]):
                continue
            c = coll_check(Tl, M, SC, cw, lw, done, 0)
            if c == 0:
                return True
            if c == 1 or c == 3:
                LST[lab] = 3
    return False


@njit(cache=True)
def node_table(P_given, N, X, M, SC, RZ, roll0, Wk):
    """every IK branch x 4 rolls of one view -> Wk st[i, label] (0 no solution / FK check failed, 1 collides, 2 free)
    and qn[i, label] (roll slot i: roll (roll0 + i) % 4). Factored like scan_one. P_given: the view's tool0 position."""
    dh, Binv, C0inv, origin, jidx, tool_f = M[0], M[1], M[2], M[6], M[7], M[9]
    f6, RZF = M[19], M[20]
    nf = M[5].shape[0]
    T, W4, cw, lw, done, F0, Fk, Tg, P, q, have, st, qn = Wk
    a2, a3, d4, d6 = dh[1], dh[2], dh[3], dh[5]
    frame0(N[0], N[1], N[2], X[0], X[1], X[2], F0)
    for a in range(3):
        P[a] = P_given[a]
    for i in range(4):
        for j in range(8):
            st[i, j] = 0
    for k in range(4):
        target(F0, P, k, RZ, RZF, Binv, C0inv, Fk, Tg, W4)
    ok, px, py, psi, ph = ik_prep(Tg[0], d4, d6)
    if not ok:
        return
    for i1 in range(2):
        ok, t1, c1, sn1, c5 = ik_shoulder(px, py, psi, ph, 1.0 if i1 == 0 else -1.0, d4, d6)
        if not ok:
            continue
        for i5 in range(2):
            ok, t5, sn5, x, y, c3, t234 = ik_wrist(Tg[0], c1, sn1, c5, 1.0 if i5 == 0 else -1.0, dh)
            if not ok:
                continue
            for i3 in range(2):
                lab = 4*i1+2*i5+i3
                t2, t3, t4 = ik_elbow(x, y, c3, t234, 1.0 if i3 == 0 else -1.0, a2, a3)
                q[0] = wrap(t1); q[1] = wrap(t2); q[2] = wrap(t3); q[3] = wrap(t4); q[4] = wrap(t5)
                fk_range(q, origin, jidx, T, 1, f6)
                inv = 0                    # roll-invariant part: 0 unknown, 1 links free, 2 + pairs free, 3 collides
                for i in range(4):
                    k = (roll0+i) % 4
                    q[5] = wrap(ik_t6(Tg[k], c1, sn1, sn5))
                    fk_range(q, origin, jidx, T, f6, nf)
                    if not pose_ok(T, tool_f, P, Fk[k]):
                        continue
                    if inv == 3:
                        free = False
                    else:
                        c = coll_check(T, M, SC, cw, lw, done, inv)
                        free = c == 0
                        if c == 0 or c == 4:
                            inv = 2
                        elif c == 2:
                            inv = max(inv, 1)
                        else:
                            inv = 3
                    st[i, lab] = 2 if free else 1
                    for a in range(6):
                        qn[i, lab, a] = q[a]


@njit(cache=True)
def collision_free_batch(Q, M, SC):
    """Q (n, 6) -> collision free (n,) (branch_map_probe.collision_free without the camera)."""
    origin, jidx = M[6], M[7]
    Wk = make_work(M)
    T, cw, lw, done = Wk[0], Wk[2], Wk[3], Wk[4]
    nf = M[5].shape[0]
    out = np.empty(Q.shape[0], np.bool_)
    for i in range(Q.shape[0]):
        fk_range(Q[i], origin, jidx, T, 1, nf)
        out[i] = coll_check(T, M, SC, cw, lw, done, 0) == 0
    return out


@njit(cache=True)
def fik_general_pt(p5x, p5y, p5z, z6x, z6y, z6z, CST):
    """eq_extract_v2.fik_general for one point (front shoulder branch exists: cylinder and a shell)."""
    D1, D4, D5, SH_LO, SH_HI = CST[C_D1], CST[C_D4], CST[C_D5], CST[C_SHLO], CST[C_SHHI]
    r2 = p5x*p5x+p5y*p5y
    if not (r2 >= D4*D4):
        return False
    q = math.sqrt(max(r2-D4*D4, 0.0))
    den = max(r2, 1e-300)
    z1x = (D4*p5x+q*(-p5y))/den; z1y = (D4*p5y+q*p5x)/den; z1z = 0.0
    wx, wy, wz = z1y*z6z-z1z*z6y, z1z*z6x-z1x*z6z, z1x*z6y-z1y*z6x
    nw = max(math.sqrt(wx*wx+wy*wy+wz*wz), 1e-300)
    wx /= nw; wy /= nw; wz /= nw
    for sg in (1.0, -1.0):
        dx, dy, dz = p5x-sg*D5*wx, p5y-sg*D5*wy, p5z-sg*D5*wz-D1
        d2 = dx*dx+dy*dy+dz*dz
        if d2 >= SH_LO and d2 <= SH_HI:
            return True
    return False


# =========================================================================================== 2. intervals, extent
@njit(cache=True)
def put(out, n, a, b, ta, tb):
    out[n, 0] = a; out[n, 1] = b; out[n, 2] = ta; out[n, 3] = tb
    return n+1


@njit(cache=True)
def quad_good(A, B, C, lo, hi, out):
    """{x in [lo, hi]: A x^2 + B x + C >= 0} as tagged rows (lo, hi, lo is root, hi is root)."""
    if abs(A) < 1e-300:
        if abs(B) < 1e-300:
            if C >= 0:
                return put(out, 0, lo, hi, 0.0, 0.0)
            return 0
        r = -C/B
        if B > 0:
            if r <= hi:
                return put(out, 0, max(lo, r), hi, 1.0 if r > lo else 0.0, 0.0)
            return 0
        if r >= lo:
            return put(out, 0, lo, min(hi, r), 0.0, 1.0 if r < hi else 0.0)
        return 0
    disc = B*B-4*A*C
    if disc < 0:
        if A > 0:
            return put(out, 0, lo, hi, 0.0, 0.0)
        return 0
    sq = math.sqrt(disc)
    q = -0.5*(B+math.copysign(sq, B))
    if q != 0:
        r1, r2 = q/A, C/q
    else:
        r1 = -B/(2*A); r2 = r1
    if r2 < r1:
        r1, r2 = r2, r1
    if A < 0:
        a, b = max(lo, r1), min(hi, r2)
        if b >= a:
            return put(out, 0, a, b, 1.0 if a > lo else 0.0, 1.0 if b < hi else 0.0)
        return 0
    n = 0
    if r1 >= lo:
        b = min(hi, r1)
        if b >= lo:
            n = put(out, n, lo, b, 0.0, 1.0 if r1 < hi else 0.0)
    if r2 <= hi:
        a = max(lo, r2)
        if hi >= a:
            n = put(out, n, a, hi, 1.0 if r2 > lo else 0.0, 0.0)
    return n


@njit(cache=True)
def harm_good(a0, a1, a2, lo, hi, out, n0, scale):
    """{x in [lo, hi]: a0 + a1 cos x + a2 sin x >= 0} appended at out[n0:] (bounds times scale). -> new count."""
    n = n0
    rho = math.hypot(a1, a2)
    if rho <= 1e-300:
        if a0 >= 0:
            return put(out, n, lo*scale, hi*scale, 0.0, 0.0)
        return n
    k = -a0/rho
    if k <= -1:
        return put(out, n, lo*scale, hi*scale, 0.0, 0.0)
    if k > 1:
        return n
    ph = math.atan2(a2, a1); w = math.acos(k)
    m0 = math.floor((lo-(ph+w))/TWO_PI)
    for m in range(m0, m0+4):
        x0, x1 = ph-w+TWO_PI*m, ph+w+TWO_PI*m
        a, b = max(x0, lo), min(x1, hi)
        if b >= a:
            n = put(out, n, a*scale, b*scale, 1.0 if a > lo else 0.0, 1.0 if b < hi else 0.0)
    return n


@njit(cache=True)
def tag_inter(A, na, B, nb, out):
    n = 0
    for i in range(na):
        for j in range(nb):
            if A[i, 0] >= B[j, 0]:
                lo, tl = A[i, 0], A[i, 2]
            else:
                lo, tl = B[j, 0], B[j, 2]
            if A[i, 1] <= B[j, 1]:
                hi, th = A[i, 1], A[i, 3]
            else:
                hi, th = B[j, 1], B[j, 3]
            if hi >= lo:
                n = put(out, n, lo, hi, tl, th)
    return n


@njit(cache=True)
def sort_rows(A, n):
    """insertion sort of rows by (lo, hi), stable."""
    for i in range(1, n):
        r0, r1, r2, r3 = A[i, 0], A[i, 1], A[i, 2], A[i, 3]
        j = i-1
        while j >= 0 and (A[j, 0] > r0 or (A[j, 0] == r0 and A[j, 1] > r1)):
            A[j+1, 0] = A[j, 0]; A[j+1, 1] = A[j, 1]; A[j+1, 2] = A[j, 2]; A[j+1, 3] = A[j, 3]
            j -= 1
        A[j+1, 0] = r0; A[j+1, 1] = r1; A[j+1, 2] = r2; A[j+1, 3] = r3


@njit(cache=True)
def _and(WS, ia, na, nc):
    """WS[ia] (na rows) AND WS[2] (nc rows) -> stored in WS[1-ia]; returns (index, count)."""
    ib = 1-ia
    n = tag_inter(WS[ia], na, WS[2], nc, WS[ib])
    return ib, n


@njit(cache=True)
def seg_local(G, k, x):
    """Strip.local -> (px, py, tx, ty, nx, ny)."""
    seg_type, F = G[0], G[1]
    if seg_type[k] == 0:
        return F[k, 0]+x*F[k, 2], F[k, 1]+x*F[k, 3], F[k, 2], F[k, 3], F[k, 4], F[k, 5]
    R, ph0, sg, nu = F[k, 8], F[k, 9], F[k, 10], F[k, 11]
    ph = ph0+sg*x/R
    ex, ey = math.cos(ph), math.sin(ph)
    return F[k, 6]+R*ex, F[k, 7]+R*ey, sg*(-ey), sg*ex, nu*ex, nu*ey


@njit(cache=True)
def seg_of(G, s):
    s0 = G[4]; L = G[6]
    s = s % L
    n = s0.shape[0]
    k = np.searchsorted(s0, s, side='right')-1
    k = max(0, min(k, n-1))
    return k, s-s0[k]


@njit(cache=True)
def good(G, FT, CST, k, camx, camy, tcx, tcy, ncx, ncy, lo, hi, WS):
    """StripFoot._good: tagged good intervals of local x on segment k -> (index into WS, count), sorted by (lo, hi)."""
    seg_type, F = G[0], G[1]
    B, c2, dof = FT[0], FT[1], FT[2]
    WD, TANU, TANV = CST[C_WD], CST[C_TANU], CST[C_TANV]
    C = WS[2]
    if seg_type[k] == 0:
        w0x, w0y = F[k, 0]-camx, F[k, 1]-camy
        tx, ty, nx, ny = F[k, 2], F[k, 3], F[k, 4], F[k, 5]
        al = -(w0x*ncx+w0y*ncy); be = -(tx*ncx+ty*ncy)
        u0 = w0x*tcx+w0y*tcy; u1 = tx*tcx+ty*tcy
        ia = 0
        na = quad_good(0.0, be, al-B/TANV+1e-12, lo, hi, WS[0])
        if na == 0:
            return 0, 0
        nc = quad_good(0.0, TANU*be-u1, TANU*al-u0, lo, hi, C)
        ia, na = _and(WS, ia, na, nc)
        if na == 0:
            return ia, 0
        nc = quad_good(0.0, TANU*be+u1, TANU*al+u0, lo, hi, C)
        ia, na = _and(WS, ia, na, nc)
        if na == 0:
            return ia, 0
        fc = -(w0x*nx+w0y*ny)
        if not (fc > 1e-12):
            return ia, 0
        nc = put(C, 0, lo, hi, 0.0, 0.0)
        ia, na = _and(WS, ia, na, nc)
        if not math.isnan(c2):
            wn = w0x*nx+w0y*ny
            K0 = wn**2
            nc = quad_good(-c2, -2*c2*(w0x*tx+w0y*ty), K0-c2*((w0x*w0x+w0y*w0y)+B*B), lo, hi, C)
            ia, na = _and(WS, ia, na, nc)
            if na == 0:
                return ia, 0
        if not math.isnan(dof):
            nc = quad_good(0.0, -be, dof-(al-WD), lo, hi, C)
            ia, na = _and(WS, ia, na, nc)
            if na == 0:
                return ia, 0
            nc = quad_good(0.0, be, dof+(al-WD), lo, hi, C)
            ia, na = _and(WS, ia, na, nc)
        sort_rows(WS[ia], na)
        return ia, na
    Cx, Cy, R, ph0, sg, nu = F[k, 6], F[k, 7], F[k, 8], F[k, 9], F[k, 10], F[k, 11]
    cp, sp = math.cos(ph0), math.sin(ph0)
    Dx, Dy = Cx-camx, Cy-camy
    lr, hr = lo/R, hi/R
    al = -(Dx*ncx+Dy*ncy)
    ia = 0
    a1, a2 = -R*ncx, -R*ncy
    na = harm_good(al-B/TANV+1e-12, a1*cp+a2*sp, sg*(-a1*sp+a2*cp), lr, hr, WS[0], 0, R)
    if na == 0:
        return 0, 0
    Dtc = Dx*tcx+Dy*tcy
    a1, a2 = -R*(TANU*ncx+tcx), -R*(TANU*ncy+tcy)
    nc = harm_good(TANU*al-Dtc, a1*cp+a2*sp, sg*(-a1*sp+a2*cp), lr, hr, C, 0, R)
    ia, na = _and(WS, ia, na, nc)
    if na == 0:
        return ia, 0
    a1, a2 = -R*(TANU*ncx-tcx), -R*(TANU*ncy-tcy)
    nc = harm_good(TANU*al+Dtc, a1*cp+a2*sp, sg*(-a1*sp+a2*cp), lr, hr, C, 0, R)
    ia, na = _and(WS, ia, na, nc)
    if na == 0:
        return ia, 0
    a1, a2 = -nu*Dx, -nu*Dy
    nc = harm_good(-nu*R-1e-12, a1*cp+a2*sp, sg*(-a1*sp+a2*cp), lr, hr, C, 0, R)
    ia, na = _and(WS, ia, na, nc)
    if na == 0:
        return ia, 0
    if not math.isnan(c2):
        Bq = 2*R*(1-c2); Cq = R*R-c2*((Dx*Dx+Dy*Dy)+R*R+B*B)
        disc = Bq*Bq-4*1.0*Cq
        if disc > 0:
            sq = math.sqrt(disc); x1, x2 = (-Bq-sq)/2, (-Bq+sq)/2
            a1, a2 = -Dx, -Dy
            nc = harm_good(x1, a1*cp+a2*sp, sg*(-a1*sp+a2*cp), lr, hr, C, 0, R)
            a1, a2 = Dx, Dy
            nc = harm_good(-x2, a1*cp+a2*sp, sg*(-a1*sp+a2*cp), lr, hr, C, nc, R)
            ia, na = _and(WS, ia, na, nc)
            if na == 0:
                return ia, 0
    if not math.isnan(dof):
        a1, a2 = R*ncx, R*ncy
        nc = harm_good(dof-(al-WD), a1*cp+a2*sp, sg*(-a1*sp+a2*cp), lr, hr, C, 0, R)
        ia, na = _and(WS, ia, na, nc)
        if na == 0:
            return ia, 0
        a1, a2 = -R*ncx, -R*ncy
        nc = harm_good(dof+(al-WD), a1*cp+a2*sp, sg*(-a1*sp+a2*cp), lr, hr, C, 0, R)
        ia, na = _and(WS, ia, na, nc)
    sort_rows(WS[ia], na)
    return ia, na


@njit(cache=True)
def extent(G, FT, CST, c, dirn, WS):
    """StripFoot.extent: first failing profile coordinate walking from centre c in direction dirn (value only)."""
    seg_len = G[3]; L = G[6]; closed = G[7]
    n = seg_len.shape[0]
    WD, CAP = CST[C_WD], CST[C_CAP]
    k, x = seg_of(G, c)
    px, py, tcx, tcy, ncx, ncy = seg_local(G, k, x)
    camx, camy = px+WD*ncx, py+WD*ncy
    base = c-x
    travelled = 0.0; j = k; hop = 0; entry = x
    while True:
        lj = seg_len[j]
        ia, ng = good(G, FT, CST, j, camx, camy, tcx, tcy, ncx, ncy, 0.0, lj, WS)
        Gd = WS[ia]
        hit = -1
        for i in range(ng):
            if Gd[i, 0]-1e-15 <= entry <= Gd[i, 1]+1e-15:
                hit = i; break
        if hit < 0:
            return base+entry
        if dirn > 0:
            if Gd[hit, 3] != 0.0:
                return base+Gd[hit, 1]
        else:
            if Gd[hit, 2] != 0.0:
                return base+Gd[hit, 0]
        if dirn > 0:
            travelled += lj-entry
            if closed or j+1 < n:
                j = (j+1) % n
            else:
                return base+lj
            entry = 0.0; base += lj
        else:
            travelled += entry
            if closed or j > 0:
                j = (j-1) % n
            else:
                return base+0.0
            entry = seg_len[j]; base -= seg_len[j]
        hop += 1
        if travelled > CAP:
            return c+dirn*CAP


@njit(cache=True)
def foot_direct(G, FT, CST, c, WS, side):
    if side == 0:
        return extent(G, FT, CST, c, 1, WS)-CST[C_MPOS]
    return extent(G, FT, CST, c, -1, WS)+CST[C_MPOS]


@njit(cache=True)
def foot_side(G, FT, CST, c, MW, side):
    """foot_r (side 0) / foot_l (side 1) at c through the lane's memo MW = (scratch, keys, values, count): the
    footprint extent depends on c only (strip geometry, pose independent), so a value computed once - this pose or an
    earlier one - is reused (same float as the direct call). Open addressing; keys NaN = empty; cleared when half full."""
    WS, key, val, cnt = MW[0], MW[1], MW[2], MW[3]
    if not (abs(c) < 1e9):
        return foot_direct(G, FT, CST, c, WS, side)
    H = key.shape[0]
    j = ((np.int64(math.floor(c*1048576.0))*np.int64(2654435761)) >> 9) & (H-1)
    for _ in range(32):
        k = key[j]
        if k == c:
            v = val[j, side]
            if v != v:
                v = foot_direct(G, FT, CST, c, WS, side)
                val[j, side] = v
            return v
        if k != k:
            if cnt[0] >= H//2:
                key[:] = np.nan
                cnt[0] = 0
            key[j] = c; val[j, 0] = np.nan; val[j, 1] = np.nan; cnt[0] += 1
            v = foot_direct(G, FT, CST, c, WS, side)
            val[j, side] = v
            return v
        j = (j+1) & (H-1)
    return foot_direct(G, FT, CST, c, WS, side)


@njit(cache=True)
def foot_r(G, FT, CST, c, MW):
    return foot_side(G, FT, CST, c, MW, 0)


@njit(cache=True)
def foot_l(G, FT, CST, c, MW):
    return foot_side(G, FT, CST, c, MW, 1)


def new_foot_memo(nlanes, slots=16384, xslots=16384):
    """per-lane memos of the pose-independent strip functions (fast_run keeps one per Fast: valid for every pose):
    footprint extents (keys, values (r, l), count) and XP.inv (keys p, piece codes, roots, root counts, count)."""
    return (np.full((nlanes, slots), np.nan), np.full((nlanes, slots, 2), np.nan), np.zeros(nlanes, np.int64),
            np.full((nlanes, xslots), np.nan), np.zeros((nlanes, xslots), np.int64), np.empty((nlanes, xslots, 8)),
            np.zeros((nlanes, xslots), np.int64), np.zeros(nlanes, np.int64))


@njit(cache=True)
def lane_memo(FM, lane):
    """scratch + the memo views of one lane (the tuple passed as WS through the cover functions)."""
    FMK, FMV, FMC, XK, XI, XV, XN, XC = FM
    return (np.empty((3, CAP_IV, 4)), FMK[lane], FMV[lane], FMC[lane:lane+1], XK[lane], XI[lane], XV[lane], XN[lane],
            XC[lane:lane+1])


# ---- plain interval lists (n, 2)
@njit(cache=True)
def iv_norm(A, n, eps):
    """eq_extract_v2.iv_norm -> new (m, 2) array."""
    keep = np.empty((n, 2)); m = 0
    for i in range(n):
        if A[i, 1] > A[i, 0]+eps:
            keep[m, 0] = A[i, 0]; keep[m, 1] = A[i, 1]; m += 1
    for i in range(1, m):                     # lexicographic insertion sort
        a, b = keep[i, 0], keep[i, 1]
        j = i-1
        while j >= 0 and (keep[j, 0] > a or (keep[j, 0] == a and keep[j, 1] > b)):
            keep[j+1, 0] = keep[j, 0]; keep[j+1, 1] = keep[j, 1]; j -= 1
        keep[j+1, 0] = a; keep[j+1, 1] = b
    out = np.empty((m, 2)); k = 0
    for i in range(m):
        a, b = keep[i, 0], keep[i, 1]
        if k > 0 and a <= out[k-1, 1]+eps:
            out[k-1, 1] = max(out[k-1, 1], b)
        else:
            out[k, 0] = a; out[k, 1] = b; k += 1
    return out[:k].copy()


@njit(cache=True)
def iv_minus(A, B):
    An = iv_norm(A, A.shape[0], 0.0); Bn = iv_norm(B, B.shape[0], 0.0)
    out = np.empty((An.shape[0]*(Bn.shape[0]+1)+1, 2)); no = 0
    cur = np.empty((Bn.shape[0]+2, 2)); nxt = np.empty((Bn.shape[0]+2, 2))
    for i in range(An.shape[0]):
        cur[0, 0] = An[i, 0]; cur[0, 1] = An[i, 1]; nc = 1
        for j in range(Bn.shape[0]):
            c, d = Bn[j, 0], Bn[j, 1]
            nn = 0
            for t in range(nc):
                x, y = cur[t, 0], cur[t, 1]
                if d <= x or c >= y:
                    nxt[nn, 0] = x; nxt[nn, 1] = y; nn += 1; continue
                if c > x:
                    nxt[nn, 0] = x; nxt[nn, 1] = c; nn += 1
                if d < y:
                    nxt[nn, 0] = d; nxt[nn, 1] = y; nn += 1
            for t in range(nn):
                cur[t, 0] = nxt[t, 0]; cur[t, 1] = nxt[t, 1]
            nc = nn
        for t in range(nc):
            out[no, 0] = cur[t, 0]; out[no, 1] = cur[t, 1]; no += 1
    return iv_norm(out, no, 0.0)


# =========================================================================================== 3. pieces, cover
@njit(cache=True)
def polyval_asc(c, n, x):
    v = c[n-1]+x*0.0
    for i in range(2, n+1):
        v = c[n-i]+v*x
    return v


@njit(cache=True)
def newton1(c, n, x):
    dc = np.empty(max(n-1, 1))
    for j in range(n-1, 0, -1):
        dc[j-1] = j*c[j]
    for _ in range(8):
        f = polyval_asc(c, n, x); d = polyval_asc(dc, n-1, x)
        if d == 0:
            break
        st = f/d
        if not np.isfinite(st) or abs(st) > 1e-3*(1+abs(x)):
            break
        x -= st
        if abs(st) <= 4e-16*(1+abs(x)):
            break
    return x


@njit(cache=True)
def proots(c, lo, hi, slack):
    """eq_extract_v3.proots (tol_im 1e-6): sorted real roots of the ascending polynomial c in [lo - slack, hi + slack]."""
    nc0 = c.shape[0]
    s = 0.0
    for i in range(nc0):
        s = max(s, abs(c[i]))
    out = np.empty(max(nc0, 2)); m = 0
    if s == 0.0:
        return out[:0]
    n = nc0
    while n > 1 and abs(c[n-1]) <= 1e-13*s:
        n -= 1
    if n <= 1:
        return out[:0]
    zr = np.empty(n); zi = np.zeros(n); nz = 0
    if n == 2:
        zr[0] = -c[0]/c[1]; nz = 1
    elif n == 3:
        a, b, cc = c[2], c[1], c[0]
        disc = b*b-4*a*cc
        if disc < 0:
            sq = math.sqrt(-disc)
            zr[0] = -b/(2*a); zi[0] = sq/(2*a); zr[1] = -b/(2*a); zi[1] = -sq/(2*a); nz = 2
        else:
            q = -0.5*(b+math.copysign(math.sqrt(disc), b))
            if q != 0:
                zr[0] = q/a; zr[1] = cc/q
            else:
                zr[0] = -b/(2*a); zr[1] = -b/(2*a)
            nz = 2
    else:
        p = np.empty(n, np.complex128)
        for i in range(n):
            p[i] = c[n-1-i]
        r = np.roots(p)
        nz = r.shape[0]
        for i in range(nz):
            zr[i] = r[i].real; zi[i] = r[i].imag
    for i in range(nz):
        if abs(zi[i]) <= 1e-6*(1+abs(zr[i])) and lo-1e-6 <= zr[i] <= hi+1e-6:
            x = newton1(c, n, zr[i])
            if lo-slack <= x <= hi+slack:
                out[m] = x; m += 1
    res = np.sort(out[:m])
    return res


@njit(cache=True)
def x2u(G, j, x):
    seg_type, par = G[0], G[2]
    if seg_type[j] == 0:
        return x/par[j, 0]-1.0
    return math.tan(par[j, 1]*(x-G[3][j]/2)/(2*par[j, 0]))


@njit(cache=True)
def u2x(G, j, u):
    seg_type, par = G[0], G[2]
    if seg_type[j] == 0:
        return par[j, 0]*(1.0+u)
    return G[3][j]/2+par[j, 1]*2*par[j, 0]*math.atan(u)


@njit(cache=True)
def xp_inv(G, PC, i, p, mpos, out):
    """XP.inv: centres c in (a, b) of piece i with value(c) = p -> count written to out."""
    f, kind, nptr, Nf = PC[0], PC[1], PC[2], PC[3]
    a, b = f[i, 0], f[i, 1]
    if kind[i] == 0:
        return 0
    if kind[i] == 1:
        c = p-f[i, 8]
        if a < c < b:
            out[0] = c; return 1
        return 0
    j = int(f[i, 13]); k = int(f[i, 12]); dirn = f[i, 11]
    y = p+dirn*mpos-f[i, 10]
    lj = G[3][j]
    if y < -1e-12 or y > lj+1e-12:
        return 0
    v = x2u(G, j, min(max(y, 0.0), lj))
    s0 = G[4][k]
    ua, ub = x2u(G, k, a-s0), x2u(G, k, b-s0)
    lo, hi = min(ua, ub), max(ua, ub)
    nr, ncl = int(f[i, 14]), int(f[i, 15])
    co = np.empty(nr)
    base = nptr[i]
    for r in range(nr):
        acc = 0.0
        for cc in range(ncl):
            acc += Nf[base+r*ncl+cc]*math.pow(v, float(cc))
        co[r] = acc
    rts = proots(co, lo, hi, 1e-12)
    m = 0
    for t in range(rts.shape[0]):
        c = s0+u2x(G, k, rts[t])
        if a-1e-12 <= c <= b+1e-12:
            out[m] = min(max(c, a), b); m += 1
    return m


@njit(cache=True)
def xp_inv_m(G, PC, side, i, p, mpos, out, MW):
    """xp_inv through the lane memo (XP.inv depends on the piece and p only: pose independent; same floats)."""
    key, code, val, num, cnt = MW[4], MW[5], MW[6], MW[7], MW[8]
    if not (abs(p) < 1e9):
        return xp_inv(G, PC, i, p, mpos, out)
    cd = side*1000003+i
    H = key.shape[0]
    j = (((np.int64(math.floor(p*1048576.0))+cd*np.int64(97))*np.int64(2654435761)) >> 9) & (H-1)
    for _ in range(32):
        k = key[j]
        if k == p and code[j] == cd:
            m = num[j]
            for t in range(m):
                out[t] = val[j, t]
            return m
        if k != k:
            if cnt[0] >= H//2:
                key[:] = np.nan
                cnt[0] = 0
            m = xp_inv(G, PC, i, p, mpos, out)
            if m <= val.shape[1]:
                key[j] = p; code[j] = cd; num[j] = m; cnt[0] += 1
                for t in range(m):
                    val[j, t] = out[t]
            return m
        j = (j+1) & (H-1)
    return xp_inv(G, PC, i, p, mpos, out)


# cell columns
CU, CV, CLQ, CRQ, CCL, CCR, CLL, CRL, CLR, CRR, CRMIN, CRMAX, CLMIN, CLMAX = range(14)


@njit(cache=True)
def make_cells(G, FT, CST, PL, PR, F, WS):
    """CoverX.__init__ cells for allowed centres F (n, 2)."""
    Fn = iv_norm(F, F.shape[0], 0.0)
    lf, rf = PL[0], PR[0]
    nl, nr, nfv = lf.shape[0], rf.shape[0], Fn.shape[0]
    allc = np.empty(2*nl+2*nr+2*nfv)
    m = 0
    for i in range(nl):
        allc[m] = lf[i, 0]; allc[m+1] = lf[i, 1]; m += 2
    for i in range(nr):
        allc[m] = rf[i, 0]; allc[m+1] = rf[i, 1]; m += 2
    for i in range(nfv):
        allc[m] = Fn[i, 0]; allc[m+1] = Fn[i, 1]; m += 2
    cuts = np.unique(allc)
    la = lf[:, 0].copy(); ra = rf[:, 0].copy()
    cells = np.empty((cuts.shape[0], 14)); nc = 0
    for t in range(cuts.shape[0]-1):
        u, v = cuts[t], cuts[t+1]
        if v <= u:
            continue
        mm = (u+v)/2
        inside = False
        for i in range(nfv):
            if Fn[i, 0] <= mm <= Fn[i, 1]:
                inside = True; break
        if not inside:
            continue
        lq = max(0, np.searchsorted(la, mm, side='right')-1)
        rq = max(0, np.searchsorted(ra, mm, side='right')-1)
        cL = max(lf[lq, 2] if u == lf[lq, 0] else u, rf[rq, 2] if u == rf[rq, 0] else u)
        cR = min(lf[lq, 3] if v == lf[lq, 1] else v, rf[rq, 3] if v == rf[rq, 1] else v)
        if cR < cL:
            cL = mm; cR = mm
        lL = foot_l(G, FT, CST, cL, WS); rL = foot_r(G, FT, CST, cL, WS)
        lR = foot_l(G, FT, CST, cR, WS); rR = foot_r(G, FT, CST, cR, WS)
        rmin, rmax = min(rL, rR), max(rL, rR)
        lmin, lmax = min(lL, lR), max(lL, lR)
        cp, cr = PR[4], PR[5]
        for q in range(cp[rq], cp[rq+1]):
            if cL < cr[q, 0] < cR:
                rmin = min(rmin, cr[q, 1]); rmax = max(rmax, cr[q, 1])
        cp, cr = PL[4], PL[5]
        for q in range(cp[lq], cp[lq+1]):
            if cL < cr[q, 0] < cR:
                lmin = min(lmin, cr[q, 1]); lmax = max(lmax, cr[q, 1])
        row = cells[nc]
        row[CU] = u; row[CV] = v; row[CLQ] = lq; row[CRQ] = rq; row[CCL] = cL; row[CCR] = cR
        row[CLL] = lL; row[CRL] = rL; row[CLR] = lR; row[CRR] = rR
        row[CRMIN] = rmin; row[CRMAX] = rmax; row[CLMIN] = lmin; row[CLMAX] = lmax
        nc += 1
    return cells[:nc].copy()


@njit(cache=True)
def window(cells, L, lo, hi, idx, shv):
    """Cover._window (closed) -> count; (cell index, shift) written to idx / shv."""
    m = 0
    nc = cells.shape[0]
    if nc == 0:
        return 0
    cu = cells[:, CU]
    k0 = math.floor(lo/L)-1; k1 = math.floor(hi/L)+1
    for k in range(k0, k1+1):
        sh = k*L
        i0 = max(0, np.searchsorted(cu, lo-sh)-1); i1 = np.searchsorted(cu, hi-sh)
        for i in range(i0, min(i1+1, nc)):
            if cells[i, CV]+sh > lo and cells[i, CU]+sh < hi:
                idx[m] = i; shv[m] = sh; m += 1
    return m


@njit(cache=True)
def sub_points(G, PL, PR, cell, pl, use_r, mpos, xs, buf, MW):
    """CoverX._sub -> sorted unique count in xs."""
    cL, cR = cell[CCL], cell[CCR]
    xs[0] = cL; xs[1] = cR; m = 2
    k = xp_inv_m(G, PL, 0, int(cell[CLQ]), pl, mpos, buf, MW)
    for t in range(k):
        if cL < buf[t] < cR:
            xs[m] = buf[t]; m += 1
    if use_r:
        k = xp_inv_m(G, PR, 1, int(cell[CRQ]), pl, mpos, buf, MW)
        for t in range(k):
            if cL < buf[t] < cR:
                xs[m] = buf[t]; m += 1
    s = np.sort(xs[:m])
    u = 0
    for t in range(m):
        if u == 0 or s[t] != xs[u-1]:
            xs[u] = s[t]; u += 1
    return u


@njit(cache=True)
def rho(G, FT, CST, PL, PR, cells, L, hmax, p, WS, idx, shv, xs, buf):
    """CoverX.rho -> (found, value, centre)."""
    mpos = CST[C_MPOS]
    nw = window(cells, L, p-hmax, p+hmax, idx, shv)
    key = np.empty(nw)
    for t in range(nw):
        key[t] = -(cells[idx[t], CRMAX]+shv[t])
    order = np.argsort(key, kind='mergesort')
    found = False; bv = 0.0; bc = 0.0
    cp, cr = PR[4], PR[5]
    for oi in range(nw):
        t = order[oi]
        cell = cells[idx[t]]; sh = shv[t]
        if found and cell[CRMAX]+sh < bv-1e-13:
            break
        pl = p-sh
        if cell[CLMIN] > pl+1e-13 or cell[CRMAX] < pl-1e-13:
            continue
        cL, cR = cell[CCL], cell[CCR]
        rq = int(cell[CRQ])
        nseg = 0
        segs = np.empty((CAP_IV, 2))
        if cell[CLMAX] <= pl+1e-13 and cell[CRMIN] >= pl-1e-13:
            segs[0, 0] = cL; segs[0, 1] = cR; nseg = 1
        else:
            nx = sub_points(G, PL, PR, cell, pl, True, mpos, xs, buf, WS)
            for q in range(nx-1):
                a_, b_ = xs[q], xs[q+1]
                if b_ > a_:
                    mid = (a_+b_)/2
                    if foot_l(G, FT, CST, mid, WS) <= pl+1e-13 and foot_r(G, FT, CST, mid, WS) >= pl-1e-13:
                        segs[nseg, 0] = a_; segs[nseg, 1] = b_; nseg += 1
            if nx == 1:
                c0 = xs[0]
                if c0 == cR:
                    el, er = cell[CLR], cell[CRR]
                else:
                    el, er = cell[CLL], cell[CRL]
                if el <= pl+1e-13 and er >= pl-1e-13:
                    segs[nseg, 0] = c0; segs[nseg, 1] = c0; nseg += 1
        for sgi in range(nseg):
            a_, b_ = segs[sgi, 0], segs[sgi, 1]
            npt = 2
            pts = np.empty(2+cp[rq+1]-cp[rq])
            pts[0] = a_; pts[1] = b_
            for q in range(cp[rq], cp[rq+1]):
                if a_ < cr[q, 0] < b_:
                    pts[npt] = cr[q, 0]; npt += 1
            for q in range(npt):
                c = pts[q]
                if c == cR:
                    lv, rv = cell[CLR], cell[CRR]
                elif c == cL:
                    lv, rv = cell[CLL], cell[CRL]
                else:
                    lv = foot_l(G, FT, CST, c, WS); rv = foot_r(G, FT, CST, c, WS)
                    for w in range(cp[rq], cp[rq+1]):
                        if cr[w, 0] == c:
                            rv = cr[w, 1]; break
                if lv > pl+1e-13 or rv < pl-1e-13:
                    continue
                if (not found) or rv+sh > bv+1e-13 or (rv+sh >= bv-1e-13 and c+sh < bc):
                    found = True; bv = rv+sh; bc = c+sh
    return found, bv, bc


@njit(cache=True)
def rho_m(G, FT, CST, PL, PR, cells, L, hmax, p, WS, idx, shv, xs, buf, RM):
    """rho through the row's memo RM = (keys, values (found, value, centre), count): one ring_cover row has fixed cells,
    so rho depends on p only; the greedy runs of ring_phi meet at the same p again and again (same floats as rho)."""
    key, val, cnt = RM
    H = key.shape[0]
    j = ((np.int64(math.floor(p*1048576.0))*np.int64(2654435761)) >> 9) & (H-1) if abs(p) < 1e9 else 0
    for _ in range(32):
        k = key[j]
        if k == p:
            return val[j, 0] > 0.5, val[j, 1], val[j, 2]
        if k != k:
            if cnt[0] >= H//2:
                key[:] = np.nan
                cnt[0] = 0
            found, bv, bc = rho(G, FT, CST, PL, PR, cells, L, hmax, p, WS, idx, shv, xs, buf)
            key[j] = p; val[j, 0] = 1.0 if found else 0.0; val[j, 1] = bv; val[j, 2] = bc; cnt[0] += 1
            return found, bv, bc
        j = (j+1) & (H-1)
    return rho(G, FT, CST, PL, PR, cells, L, hmax, p, WS, idx, shv, xs, buf)


@njit(cache=True)
def next_coverable(G, FT, CST, PL, PR, cells, L, hmax, p, r, WS, idx, shv, xs, buf):
    mpos = CST[C_MPOS]
    best = r
    nw = window(cells, L, p, r+hmax, idx, shv)
    cp, cr = PL[4], PL[5]
    for t in range(nw):
        cell = cells[idx[t]]; sh = shv[t]
        pl = p-sh
        if cell[CLMAX] <= pl:
            continue
        cL, cR = cell[CCL], cell[CCR]
        lq = int(cell[CLQ])
        nx = sub_points(G, PL, PR, cell, pl, False, mpos, xs, buf, WS)
        for q in range(nx-1):
            a_, b_ = xs[q], xs[q+1]
            if b_ <= a_ or foot_l(G, FT, CST, (a_+b_)/2, WS) <= pl:
                continue
            npt = 2
            pts = np.empty(2+cp[lq+1]-cp[lq])
            pts[0] = a_; pts[1] = b_
            for w in range(cp[lq], cp[lq+1]):
                if a_ < cr[w, 0] < b_:
                    pts[npt] = cr[w, 0]; npt += 1
            for w in range(npt):
                c = pts[w]
                if c == cR:
                    val = cell[CLR]
                elif c == cL:
                    val = cell[CLL]
                else:
                    val = foot_l(G, FT, CST, c, WS)
                val += sh
                if p < val < best:
                    best = val
    return best


@njit(cache=True)
def cover_greedy(G, FT, CST, PL, PR, cells, L, hmax, targets, nt, cs, unc, WS, idx, shv, xs, buf, cnt, RM):
    """Cover.greedy over sorted targets -> (n centres, n uncovered)."""
    ncs = 0; nu = 0
    for ti in range(nt):
        l, r = targets[ti, 0], targets[ti, 1]
        p = l
        while p < r-1e-12:
            cnt[0] += 1
            found, gv, gc = rho_m(G, FT, CST, PL, PR, cells, L, hmax, p, WS, idx, shv, xs, buf, RM)
            if (not found) or gv <= p+1e-12:
                q = next_coverable(G, FT, CST, PL, PR, cells, L, hmax, p, r, WS, idx, shv, xs, buf)
                unc[nu, 0] = p; unc[nu, 1] = min(q, r); nu += 1
                if q >= r:
                    break
                p = q
                continue
            cs[ncs] = gc; ncs += 1
            p = gv
    return ncs, nu


@njit(cache=True)
def ring_H(T, nT, full, L, q):
    if full:
        return q
    k = math.floor(q/L); x = q-k*L
    for i in range(nT):
        a, b = T[i, 0], T[i, 1]
        if a <= x <= b or a-L <= x <= b-L:
            return q
    best = np.inf
    for i in range(nT):
        for sh in (0.0, L):
            v = T[i, 0]+sh
            if v > x and v < best:
                best = v
    return k*L+best


@njit(cache=True)
def lin_targets(T, nT, L, p):
    out = np.empty((3*nT, 2)); m = 0
    for sh in (-L, 0.0, L):
        for i in range(nT):
            lo, hi = max(T[i, 0]+sh, p), min(T[i, 1]+sh, p+L)
            if hi > lo:
                out[m, 0] = lo; out[m, 1] = hi; m += 1
    return iv_norm(out, m, 0.0)


@njit(cache=True)
def ring_phi(G, FT, CST, PL, PR, cells, L, hmax, T, nT, full, k, p, WS, idx, shv, xs, buf, cnt, RM):
    x = ring_H(T, nT, full, L, p)
    for _ in range(k):
        cnt[0] += 1
        found, gv, gc = rho_m(G, FT, CST, PL, PR, cells, L, hmax, x, WS, idx, shv, xs, buf, RM)
        if (not found) or gv <= x:
            return -np.inf
        x = ring_H(T, nT, full, L, gv)
    return x


@njit(cache=True)
def ring_cover(G, FT, CST, PL, PR, cells, L, hmax, T0, WS, cnt):
    """eq_extract_v2.ring_cover -> centres (universal cover), uncovered (n, 2)."""
    T1 = iv_norm(T0, T0.shape[0], 1e-12)
    nT = T1.shape[0]
    idx = np.empty(4096, np.int64); shv = np.empty(4096); xs = np.empty(CAP_IV); buf = np.empty(CAP_IV)
    cs = np.empty(4096); unc = np.empty((4096, 2))
    RM = (np.full(4096, np.nan), np.empty((4096, 3)), np.zeros(1, np.int64))     # rho memo of this row
    if nT == 0:
        return cs[:0].copy(), unc[:0].copy()
    full = nT == 1 and T1[0, 0] <= 1e-9 and T1[0, 1] >= L-1e-9
    if (not full) and T1[0, 0] <= 1e-9 and T1[nT-1, 1] >= L-1e-9:
        T = np.empty((nT-1, 2))
        for i in range(1, nT-1):
            T[i-1, 0] = T1[i, 0]; T[i-1, 1] = T1[i, 1]
        T[nT-2, 0] = T1[nT-1, 0]; T[nT-2, 1] = T1[0, 1]+L
        nT = nT-1
    else:
        T = T1
    p0 = T[0, 0]
    lt = lin_targets(T, nT, L, p0)
    ncs, nu = cover_greedy(G, FT, CST, PL, PR, cells, L, hmax, lt, lt.shape[0], cs, unc, WS, idx, shv, xs, buf, cnt, RM)
    if nu > 0:
        u0 = unc[0, 0]
        lt = lin_targets(T, nT, L, u0)
        ncs, nu = cover_greedy(G, FT, CST, PL, PR, cells, L, hmax, lt, lt.shape[0], cs, unc, WS, idx, shv, xs, buf,
                               cnt, RM)
        return cs[:ncs].copy(), unc[:nu].copy()
    k0 = ncs
    if k0 <= 1:
        return cs[:ncs].copy(), unc[:nu].copy()
    k = k0-1
    found0, g0v, g0c = rho_m(G, FT, CST, PL, PR, cells, L, hmax, ring_H(T, nT, full, L, p0), WS, idx, shv, xs, buf,
                             RM)
    g0 = ring_H(T, nT, full, L, g0v)
    st = np.empty((20100, 4)); ns = 0
    st[0, 0] = p0; st[0, 1] = g0
    st[0, 2] = ring_phi(G, FT, CST, PL, PR, cells, L, hmax, T, nT, full, k, p0, WS, idx, shv, xs, buf, cnt, RM)
    st[0, 3] = ring_phi(G, FT, CST, PL, PR, cells, L, hmax, T, nT, full, k, g0, WS, idx, shv, xs, buf, cnt, RM)
    ns = 1
    n_iv = 0; has = False; fnd = 0.0
    while ns > 0 and n_iv < 20000:
        ns -= 1
        a_, b_, fa, fb = st[ns, 0], st[ns, 1], st[ns, 2], st[ns, 3]
        n_iv += 1
        if fa-a_ >= L-1e-12:
            has = True; fnd = a_; break
        if fb-b_ >= L-1e-12:
            has = True; fnd = b_; break
        if fb-a_ < L-1e-12 or b_-a_ < 1e-12:
            continue
        m = (a_+b_)/2
        fm = ring_phi(G, FT, CST, PL, PR, cells, L, hmax, T, nT, full, k, m, WS, idx, shv, xs, buf, cnt, RM)
        if ns+2 > st.shape[0]:
            st2 = np.empty((2*st.shape[0], 4)); st2[:ns] = st[:ns]; st = st2
        st[ns, 0] = m; st[ns, 1] = b_; st[ns, 2] = fm; st[ns, 3] = fb; ns += 1
        st[ns, 0] = a_; st[ns, 1] = m; st[ns, 2] = fa; st[ns, 3] = fm; ns += 1
    if has:
        cs2 = np.empty(4096); unc2 = np.empty((4096, 2))
        lt = lin_targets(T, nT, L, fnd)
        n2, u2 = cover_greedy(G, FT, CST, PL, PR, cells, L, hmax, lt, lt.shape[0], cs2, unc2, WS, idx, shv, xs, buf,
                              cnt, RM)
        if n2 <= k and u2 == 0:
            return cs2[:n2].copy(), unc2[:0].copy()
    return cs[:ncs].copy(), unc[:nu].copy()


@njit(cache=True)
def greedy_v1(T, allowed, a):
    """eq_extract.greedy (sphere rows): targets T (sorted), allowed centre intervals, half width a."""
    al = iv_sort(allowed)
    cs = np.empty(4096); unc = np.empty((4096, 2)); nc = 0; nu = 0
    for ti in range(T.shape[0]):
        l, r = T[ti, 0], T[ti, 1]
        p = l
        while p <= r+1e-12:
            has = False; best = 0.0
            for i in range(al.shape[0]):
                lo, hi = max(al[i, 0], p-a), min(al[i, 1], p+a)
                if hi >= lo:
                    if (not has) or hi > best:
                        best = hi
                    has = True
            if not has:
                q = r+1e-9
                for i in range(al.shape[0]):
                    x = al[i, 0]-a
                    if x > p and x <= r and x < q:
                        q = x
                unc[nu, 0] = p; unc[nu, 1] = min(q, r); nu += 1
                if q > r:
                    break
                p = q
                continue
            cs[nc] = best; nc += 1
            p = best+a+1e-12
    return cs[:nc].copy(), unc[:nu].copy()


@njit(cache=True)
def iv_sort(A):
    out = A.copy()
    for i in range(1, out.shape[0]):
        a, b = out[i, 0], out[i, 1]
        j = i-1
        while j >= 0 and (out[j, 0] > a or (out[j, 0] == a and out[j, 1] > b)):
            out[j+1, 0] = out[j, 0]; out[j+1, 1] = out[j, 1]; j -= 1
        out[j+1, 0] = a; out[j+1, 1] = b
    return out


# ---- uncovered area: ring clip (Sutherland-Hodgman) + area formula
@njit(cache=True)
def clip_ring(xy, a0, a1, bx0, bx1, by0, by1):
    n = a1-a0-1                                   # closed ring: last == first
    P = np.empty((n+8*n+8, 2)); m = 0
    for i in range(n):
        P[m, 0] = xy[a0+i, 0]; P[m, 1] = xy[a0+i, 1]; m += 1
    Q = np.empty_like(P)
    for e in range(4):
        if m == 0:
            break
        k = 0
        for i in range(m):
            cx, cy = P[i, 0], P[i, 1]
            px, py = P[(i-1) % m, 0], P[(i-1) % m, 1]
            if e == 0:
                ic, ip = cx >= bx0, px >= bx0
            elif e == 1:
                ic, ip = cx <= bx1, px <= bx1
            elif e == 2:
                ic, ip = cy >= by0, py >= by0
            else:
                ic, ip = cy <= by1, py <= by1
            if ic != ip:
                if e < 2:
                    xb = bx0 if e == 0 else bx1
                    t = (xb-px)/(cx-px)
                    Q[k, 0] = xb; Q[k, 1] = py+t*(cy-py)
                else:
                    yb = by0 if e == 2 else by1
                    t = (yb-py)/(cy-py)
                    Q[k, 0] = px+t*(cx-px); Q[k, 1] = yb
                k += 1
            if ic:
                Q[k, 0] = cx; Q[k, 1] = cy; k += 1
        for i in range(k):
            P[i, 0] = Q[i, 0]; P[i, 1] = Q[i, 1]
        m = k
    return P[:m].copy()


@njit(cache=True)
def region_area(ptr, xy, sg, bx0, bx1, by0, by1, sphere, R):
    """area of (rings) inside the box: plane (shoelace) or v1 sphere chart formula (R^2 sum of -(sin y0 + sin y1) dx/2)."""
    if not (bx1 > bx0 and by1 > by0):
        return 0.0
    tot = 0.0
    for r in range(sg.shape[0]):
        P = clip_ring(xy, ptr[r], ptr[r+1], bx0, bx1, by0, by1)
        m = P.shape[0]
        if m < 3:
            continue
        s = 0.0
        for i in range(m):
            j = (i+1) % m
            if sphere:
                s += -0.5*(math.sin(P[i, 1])+math.sin(P[j, 1]))*(P[j, 0]-P[i, 0])
            else:
                s += P[i, 0]*P[j, 1]-P[j, 0]*P[i, 1]
        tot += sg[r]*(abs(s) if sphere else abs(s)/2)
    return tot*R*R if sphere else tot


# =========================================================================================== 4. F_IK
@njit(cache=True)
def strip_fik(Gw, CST, z):
    """eq_extract_v2.strip_fik on the posed strip (world z)."""
    seg_type, F, seg_len, s0 = Gw[0], Gw[1], Gw[3], Gw[4]
    D1, D4, D5, SH_LO, SH_HI, OFF5 = CST[C_D1], CST[C_D4], CST[C_D5], CST[C_SHLO], CST[C_SHHI], CST[C_OFF5]
    sets = np.empty((2, 2)); ns = 0
    for sg in (1.0, -1.0):
        dz = z+sg*D5-D1
        lo, hi = max(D4*D4, SH_LO-dz*dz), SH_HI-dz*dz
        if hi >= lo:
            sets[ns, 0] = lo; sets[ns, 1] = hi; ns += 1
    n = seg_type.shape[0]
    out = np.empty((n*2*16, 2)); m = 0
    A1 = np.empty((CAP_IV, 4)); A2 = np.empty((CAP_IV, 4)); A3 = np.empty((CAP_IV, 4))
    for k in range(n):
        for si in range(ns):
            lo, hi = sets[si, 0], sets[si, 1]
            lk = seg_len[k]
            if seg_type[k] == 0:
                Q0x, Q0y = F[k, 0]+OFF5*F[k, 4], F[k, 1]+OFF5*F[k, 5]
                tx, ty = F[k, 2], F[k, 3]
                A, B, C = 1.0, (2*Q0x)*tx+(2*Q0y)*ty, Q0x*Q0x+Q0y*Q0y
                n1 = quad_good(A, B, C-lo, 0.0, lk, A1)
                n2 = quad_good(-A, -B, hi-C, 0.0, lk, A2)
            else:
                R = F[k, 8]
                rp = R+F[k, 11]*OFF5
                Cx, Cy = F[k, 6], F[k, 7]
                cp, sp = math.cos(F[k, 9]), math.sin(F[k, 9]); sg_ = F[k, 10]
                a0 = (Cx*Cx+Cy*Cy)+rp*rp; a1, a2 = 2*rp*Cx, 2*rp*Cy
                b1 = a1*cp+a2*sp; b2 = sg_*(-a1*sp+a2*cp)
                n1 = harm_good(a0-lo, b1, b2, 0.0, lk/R, A1, 0, R)
                n2 = harm_good(hi-a0, -b1, -b2, 0.0, lk/R, A2, 0, R)
            n3 = tag_inter(A1, n1, A2, n2, A3)
            sort_rows(A3, n3)
            for t in range(n3):
                out[m, 0] = s0[k]+A3[t, 0]; out[m, 1] = s0[k]+A3[t, 1]; m += 1
    return iv_norm(out, m, 1e-15)


@njit(cache=True)
def sph_parts(SG, phi0, lam, CST):
    """eq_extract_v2.sphere_fik parts at one lambda -> p5 (3), z6 (3), r2, q2, P1, P2, Q1, Q2, E (scalars)."""
    D1, D4, D5, OFF5 = CST[C_D1], CST[C_D4], CST[C_D5], CST[C_OFF5]
    cph, sph_ = math.cos(phi0), math.sin(phi0)
    cl, sl = math.cos(lam), math.sin(lam)
    R, sgn = SG[12], SG[13]
    e0 = cph*(cl*SG[3]+sl*SG[6])+sph_*SG[9]
    e1 = cph*(cl*SG[4]+sl*SG[7])+sph_*SG[10]
    e2 = cph*(cl*SG[5]+sl*SG[8])+sph_*SG[11]
    n0, n1, n2 = sgn*e0, sgn*e1, sgn*e2
    p50 = SG[0]+R*e0+OFF5*n0; p51 = SG[1]+R*e1+OFF5*n1; p52 = SG[2]+R*e2+OFF5*n2
    z0, z1, z2 = -n0, -n1, -n2
    ax, ay = p50, p51
    r2 = ax*ax+ay*ay; q2 = r2-D4*D4
    vx, vy, vz = p50, p51, p52-D1
    mx = z1*vz-z2*vy; my = z2*vx-z0*vz
    Jx, Jy = -ay, ax
    P1 = D4*(ax*mx+ay*my); P2 = Jx*mx+Jy*my
    Q1 = D4*(ax*z0+ay*z1); Q2 = Jx*z0+Jy*z1
    E = (vx*vx+vy*vy+vz*vz)+D5*D5
    return p50, p51, p52, z0, z1, z2, r2, q2, P1, P2, Q1, Q2, E


@njit(cache=True)
def sph_fun(which, SG, phi0, lam, CST):
    D5, SH_LO, SH_HI = CST[C_D5], CST[C_SHLO], CST[C_SHHI]
    p50, p51, p52, z0, z1, z2, r2, q2, P1, P2, Q1, Q2, E = sph_parts(SG, phi0, lam, CST)
    if which == 0:
        return q2
    if which == 3:
        Gq = r2*r2-Q1*Q1-q2*Q2*Q2
        return Gq*Gq-4*q2*Q1*Q1*Q2*Q2
    bnd = SH_LO if which == 1 else SH_HI
    eb = (E-bnd)**2
    U = eb*(r2*r2-Q1*Q1-q2*Q2*Q2)-4*D5*D5*(P1*P1+q2*P2*P2)
    V = -2*eb*Q1*Q2-8*D5*D5*P1*P2
    return U*U-q2*V*V


@njit(cache=True)
def sph_deg(w):
    """half degree of the sphere-row trigonometric polynomial of kind w (eq_extract_v2.sphere_fik)."""
    return 2 if w == 0 else (12 if w == 3 else 20)


@njit(cache=True)
def sph_N(w):
    return 128 if (w == 1 or w == 2) else 64


@njit(cache=True)
def twiddles():
    """cos / -sin of 2 pi i / 128; the 64-point table is every second entry (2 pi i / 64 is the same float as
    2 pi (2 i) / 128: scaling by 2 is exact)."""
    tc = np.empty(128); ts = np.empty(128)
    for i in range(128):
        ang = TWO_PI*i/128
        tc[i] = math.cos(ang); ts[i] = -math.sin(ang)
    return tc, ts


@njit(cache=True)
def sph_coeffs(SG, phi0, CST, tc, ts, CK, P, deg, base):
    """the 4 trigonometric polynomials of one sphere row (eq_extract_v2.trig_roots up to the root finding, same
    floats): samples of the 4 kinds share sph_parts at each angle (kinds 0 and 3 sample the even angles) ->
    CK[base + w, 0..2 deg] (Fourier coefficients k = -deg..deg), P[base + w] (polynomial solved, highest power
    first, left aligned), deg[base + w] (its degree; 0: nothing to solve)."""
    D5, SH_LO, SH_HI = CST[C_D5], CST[C_SHLO], CST[C_SHHI]
    v = np.empty((4, 128))
    for i in range(128):
        ang = TWO_PI*i/128
        p50, p51, p52, z0, z1, z2, r2, q2, P1, P2, Q1, Q2, E = sph_parts(SG, phi0, ang, CST)
        for w in (1, 2):
            bnd = SH_LO if w == 1 else SH_HI
            eb = (E-bnd)**2
            U = eb*(r2*r2-Q1*Q1-q2*Q2*Q2)-4*D5*D5*(P1*P1+q2*P2*P2)
            V = -2*eb*Q1*Q2-8*D5*D5*P1*P2
            v[w, i] = U*U-q2*V*V
        if i % 2 == 0:
            v[0, i//2] = q2
            Gq = r2*r2-Q1*Q1-q2*Q2*Q2
            v[3, i//2] = Gq*Gq-4*q2*Q1*Q1*Q2*Q2
    for w in range(4):
        dg = sph_deg(w); N = sph_N(w); st = 128//N
        nk = 2*dg+1
        row = base+w
        for kk in range(-dg, dg+1):
            km = kk % N
            sr = 0.0; si = 0.0
            j = 0
            for i in range(N):
                sr += v[w, i]*tc[j*st]; si += v[w, i]*ts[j*st]
                j += km
                if j >= N:
                    j -= N
            CK[row, kk+dg] = complex(sr/N, si/N)
        scale = 0.0
        for i in range(nk):
            scale = max(scale, abs(CK[row, i]))
        a = 0; b = nk
        while b-a > 1 and abs(CK[row, nk-1-a]) < 1e-14*scale:
            a += 1
        while b-a > 1 and abs(CK[row, nk-1-(b-1)]) < 1e-14*scale:
            b -= 1
        if b-a <= 1:
            deg[row] = 0
        else:
            deg[row] = b-a-1
            for i in range(b-a):
                P[row, i] = CK[row, nk-1-(a+i)]


EPS64 = 2.0**-52


@njit(cache=True, error_model='numpy')
def cdiv(a, b):
    """a / b in real arithmetic (numba's complex division raises on b == 0; here inf / nan as for floats)."""
    br, bi = b.real, b.imag
    d = br*br+bi*bi
    return complex((a.real*br+a.imag*bi)/d, (a.imag*br-a.real*bi)/d)


@njit(cache=True, error_model='numpy')
def newton_ratio(c, ca, n, z):
    """p / p' of c[0..n] (highest first; ca = |c|) at z, and whether |p(z)| is at rounding level (|p| <= 4 n eps sum
    |c_i| |z|^i, the Horner error bound); |z| > 1 through the reversed polynomial (no overflow)."""
    az = abs(z)
    if az <= 1.0:
        p = c[0]; d = 0j; e = ca[0]
        for i in range(1, n+1):
            d = d*z+p; p = p*z+c[i]; e = e*az+ca[i]
        return cdiv(p, d), abs(p) <= 4*n*EPS64*e
    w = cdiv(1+0j, z); aw = 1.0/az
    q = c[n]; dq = 0j; e = ca[n]
    for i in range(n-1, -1, -1):
        dq = dq*w+q; q = q*w+c[i]; e = e*aw+ca[i]
    return cdiv(1+0j, n*w-w*w*cdiv(dq, q)), abs(q) <= 4*n*EPS64*e


@njit(cache=True, error_model='numpy')
def aberth_start(ca, n, z):
    """Aberth start points (Bini 1996): the upper convex hull of (i, log |a_i|) (a_i = coefficient of z^i, i.e. ca[n-i])
    gives one circle per hull edge (k0, k1), radius (|a_k0| / |a_k1|)^(1 / (k1 - k0)), with k1 - k0 points on it."""
    la = np.empty(n+1)
    for i in range(n+1):
        a = ca[n-i]
        la[i] = math.log(a) if a > 0 else -np.inf
    H = np.empty(n+1, np.int64); h = 0
    for i in range(n+1):
        if la[i] == -np.inf:
            continue
        while h >= 2 and (la[H[h-1]]-la[H[h-2]])*(i-H[h-2]) <= (la[i]-la[H[h-2]])*(H[h-1]-H[h-2]):
            h -= 1
        H[h] = i; h += 1
    m = 0
    for j in range(1, h):
        k0, k1 = H[j-1], H[j]
        u = math.exp((la[k0]-la[k1])/(k1-k0))
        nk = k1-k0
        for t in range(nk):
            ang = TWO_PI*t/nk+TWO_PI*j/n+0.7
            z[m] = u*complex(math.cos(ang), math.sin(ang)); m += 1
    return m


@njit(cache=True, error_model='numpy')
def aberth(p, n, z, maxit):
    """Aberth-Ehrlich roots (Gauss-Seidel sweeps) of p[0..n] (highest first; p[0], p[n] nonzero) -> z[0..n-1];
    iterations used. Each root stops when its residual is at rounding level (backward stable, as the companion-matrix
    eigenvalues of np.roots). Start: Newton-polygon circles (aberth_start)."""
    s = 0.0
    for i in range(n+1):
        s = max(s, abs(p[i]))
    c = np.empty(n+1, np.complex128); ca = np.empty(n+1)
    for i in range(n+1):
        c[i] = p[i]/s; ca[i] = abs(c[i])
    aberth_start(ca, n, z)
    conv = np.zeros(n, np.bool_)
    it = 0
    while it < maxit:
        it += 1
        nc = 0
        for k in range(n):
            if conv[k]:
                nc += 1
                continue
            zk = z[k]
            N_, small = newton_ratio(c, ca, n, zk)
            sr = 0.0; si = 0.0                                  # S = sum 1 / (z_k - z_j), one division per term
            for j in range(n):
                if j != k:
                    dr = zk.real-z[j].real; di = zk.imag-z[j].imag
                    iv = 1.0/(dr*dr+di*di)
                    sr += dr*iv; si -= di*iv
            w = cdiv(N_, 1.0-N_*complex(sr, si))
            if not (np.isfinite(w.real) and np.isfinite(w.imag)):
                w = 1e-3*(1+abs(zk))*complex(math.cos(k), math.sin(k))
            z[k] = zk-w
            if small or abs(w) <= 1e-15*abs(z[k]):
                conv[k] = True
        if nc == n:
            break
    return it


@njit(cache=True)
def sph_post(ck, dg, Z, nzr, lo, hi, out, m, cs, sn):
    """eq_extract_v2.trig_roots after the roots: roots on the unit circle (|z| within 1e-5) -> angle, Newton on the
    trigonometric polynomial (8 steps; cos / sin of k th for k >= 0 only: cos and sin are exactly even / odd) -> cuts
    in [lo, hi] (all 2 pi shifts) appended to out[m:]; new count."""
    for zi in range(nzr):
        if not (abs(abs(Z[zi])-1) < 1e-5):
            continue
        th = math.atan2(Z[zi].imag, Z[zi].real)
        for _ in range(8):
            for kk in range(dg+1):
                cs[kk] = math.cos(kk*th); sn[kk] = math.sin(kk*th)
            f0 = 0.0; f1 = 0.0
            for kk in range(-dg, dg+1):
                ckk = ck[kk+dg]
                if kk >= 0:
                    c_, s_ = cs[kk], sn[kk]
                else:
                    c_, s_ = cs[-kk], -sn[-kk]
                tr = ckk.real*c_-ckk.imag*s_; ti = ckk.real*s_+ckk.imag*c_
                f0 += tr
                f1 += -kk*ti
            if f1 == 0:
                break
            step = f0/f1; th -= step
            if abs(step) < 1e-16:
                break
        for mm in (-1, 0, 1, 2):
            x = th+TWO_PI*mm
            while x < lo-TWO_PI:
                x += TWO_PI
            if lo-1e-15 <= x <= hi+1e-15:
                out[m] = x; m += 1
    return m


@njit(cache=True)
def sph_intervals(SG, CST, phi0, lo, hi, CK, deg, Z, nzr, base):
    """cuts of the 4 polynomials of the row (roots Z[base + w, :nzr]) -> F_IK intervals (eq_extract_v2.sphere_fik
    tail: every gap between cuts tested at its midpoint)."""
    cuts = np.empty(4*(2*20+1)*4+16); m = 0
    cs = np.empty(21); sn = np.empty(21)
    for w in range(4):
        if deg[base+w] > 0:
            m = sph_post(CK[base+w], sph_deg(w), Z[base+w], nzr[base+w], lo, hi, cuts, m, cs, sn)
    xs = np.empty(m+2); nx = 0
    xs[0] = lo; xs[1] = hi; nx = 2
    cu = np.unique(cuts[:m])
    for i in range(cu.shape[0]):
        if lo < cu[i] < hi:
            xs[nx] = cu[i]; nx += 1
    xs = np.sort(xs[:nx])
    out = np.empty((nx, 2)); no = 0
    for i in range(nx-1):
        a, b = xs[i], xs[i+1]
        p50, p51, p52, z0, z1, z2, r2, q2, P1, P2, Q1, Q2, E = sph_parts(SG, phi0, (a+b)/2, CST)
        if fik_general_pt(p50, p51, p52, z0, z1, z2, CST):
            out[no, 0] = a; out[no, 1] = b; no += 1
    return iv_norm(out, no, 1e-15)


@njit(cache=True)
def sphere_fik(SG, CST, phi0, lo, hi, tc, ts):
    """F_IK intervals of one sphere row (CPU: coefficients, Aberth roots, cuts)."""
    CK = np.zeros((4, 41), np.complex128); P = np.zeros((4, 41), np.complex128); deg = np.zeros(4, np.int64)
    sph_coeffs(SG, phi0, CST, tc, ts, CK, P, deg, 0)
    Z = np.zeros((4, 40), np.complex128); nzr = np.zeros(4, np.int64)
    for w in range(4):
        n = deg[w]
        if n > 0:
            aberth(P[w], n, Z[w], 100)
            nzr[w] = n
    return sph_intervals(SG, CST, phi0, lo, hi, CK, deg, Z, nzr, 0)


@njit(cache=True)
def pose_strip(G, cz, sz, tx, ty):
    """reference strip geometry -> posed (rotation about world z by (cz, sz), translation (tx, ty))."""
    F = G[1].copy()
    st = G[0]
    for k in range(F.shape[0]):
        if st[k] == 0:
            x, y = F[k, 0], F[k, 1]
            F[k, 0] = cz*x-sz*y+tx; F[k, 1] = sz*x+cz*y+ty
            for c in (2, 4):
                x, y = F[k, c], F[k, c+1]
                F[k, c] = cz*x-sz*y; F[k, c+1] = sz*x+cz*y
        else:
            x, y = F[k, 6], F[k, 7]
            F[k, 6] = cz*x-sz*y+tx; F[k, 7] = sz*x+cz*y+ty
            F[k, 9] = F[k, 9]+math.atan2(sz, cz)
    return (G[0], F, G[2], G[3], G[4], G[5], G[6], G[7])


@njit(cache=True)
def pose_sphere(SG, cz, sz, td):
    out = SG.copy()
    x, y = SG[0], SG[1]
    out[0] = cz*x-sz*y+td[0]; out[1] = sz*x+cz*y+td[1]; out[2] = SG[2]+td[2]
    for b in (3, 6, 9):
        x, y = SG[b], SG[b+1]
        out[b] = cz*x-sz*y; out[b+1] = sz*x+cz*y
    return out


@njit(cache=True)
def strip_point(Gw, s, z, S, N, X):
    k, x = seg_of(Gw, s)
    px, py, tx, ty, nx, ny = seg_local(Gw, k, x)
    S[0] = px; S[1] = py; S[2] = z
    N[0] = nx; N[1] = ny; N[2] = 0.0
    X[0] = tx; X[1] = ty; X[2] = 0.0
    return k


@njit(cache=True)
def sphere_point(SGw, lam, phi, S, N, X):
    cph, sph_ = math.cos(phi), math.sin(phi)
    cl, sl = math.cos(lam), math.sin(lam)
    R, sgn = SGw[12], SGw[13]
    for i in range(3):
        e = cph*(cl*SGw[3+i]+sl*SGw[6+i])+sph_*SGw[9+i]
        S[i] = SGw[i]+R*e
        N[i] = sgn*e
        X[i] = -sl*SGw[3+i]+cl*SGw[6+i]


@njit(cache=True)
def eval_points(kind, a, b, Gw, SGw, M, SC, CST, RZ, roll0, ok):
    """collision scan evaluator: point i = strip (s = a[i], z = b[i]) if kind[i] == 0 else sphere (lam, phi)."""
    Wk = make_work(M); Ws = make_scan_work(M)
    S = np.empty(3); N = np.empty(3); X = np.empty(3)
    for i in range(a.shape[0]):
        if kind[i] == 0:
            strip_point(Gw, a[i], b[i], S, N, X)
        else:
            sphere_point(SGw, a[i], b[i], S, N, X)
        ok[i] = scan_one(S, N, X, M, SC, CST, RZ, roll0, Wk, Ws)


@njit(cache=True, parallel=True)
def eval_points_par(kind, a, b, Gw, SGw, M, SC, CST, RZ, roll0, ok, nchunk):
    """eval_points over the numba threads: lane t takes points t, t + nchunk, ... (the omp layer splits a prange into
    contiguous halves, so striding balances rows of different cost). Results identical: points are independent."""
    n = a.shape[0]
    for ci in prange(nchunk):
        Wk = make_work(M); Ws = make_scan_work(M)
        S = np.empty(3); N = np.empty(3); X = np.empty(3)
        for i in range(ci, n, nchunk):
            if kind[i] == 0:
                strip_point(Gw, a[i], b[i], S, N, X)
            else:
                sphere_point(SGw, a[i], b[i], S, N, X)
            ok[i] = scan_one(S, N, X, M, SC, CST, RZ, roll0, Wk, Ws)


@njit(cache=True, parallel=True)
def nodes_par(V, M, SC, RZ, roll0, NQ, NO, NF, cnt, nl):
    """GTSP nodes per view (slots 32 vi ..): every IK branch x 4 rolls (FK checked), collision flag, in (roll slot,
    label) order (node_table). nl lanes: lane t takes views t, t + nl, ... (the thread count is an argument:
    numba.get_num_threads() in a jitted function blocks caching)."""
    nv = V.shape[0]
    for lane in prange(nl):
        Wk = make_work(M)
        st, qn = Wk[11], Wk[12]
        N = np.empty(3); X = np.empty(3); Pv = np.empty(3)
        for vi in range(lane, nv, nl):
            for a in range(3):
                N[a] = V[vi, 7+a]; X[a] = V[vi, 10+a]; Pv[a] = V[vi, 13+a]
            node_table(Pv, N, X, M, SC, RZ, roll0, Wk)
            m = 32*vi
            for i in range(4):
                k = (roll0+i) % 4
                for lab in range(8):
                    if st[i, lab] > 0:
                        for a in range(6):
                            NQ[m, a] = qn[i, lab, a]
                        NO[m, 0] = vi; NO[m, 1] = k; NO[m, 2] = lab
                        NF[m] = st[i, lab] == 2
                        m += 1
            cnt[vi] = m-32*vi


@njit(cache=True, parallel=True)
def f_rows_par(Gw, SGw, CST, zu, dz, occ_ptr, occ, skeys, socc_ptr, socc, OUT, cnt, r0, r1, nl):
    """allowed-before-collision spans of rows r0..r1-1 (strip heights first, then sphere keys): F_IK minus occlusion.
    Output row t = r - r0; nl lanes, lane l takes rows r0 + l, r0 + l + nl, ..."""
    nz = zu.shape[0]
    n = r1-r0
    for lane in prange(nl):
        tc, ts = twiddles()
        for t in range(lane, n, nl):
            r = r0+t
            if r < nz:
                ik = strip_fik(Gw, CST, zu[r]+dz)
                spn = iv_minus(ik, occ[occ_ptr[r]:occ_ptr[r+1]])
            else:
                kk = r-nz
                ik = sphere_fik(SGw, CST, skeys[kk, 0], skeys[kk, 1], skeys[kk, 2], tc, ts)
                spn = iv_minus(ik, socc[socc_ptr[kk]:socc_ptr[kk+1]])
            m = min(spn.shape[0], OUT.shape[1])
            for u in range(m):
                OUT[t, u, 0] = spn[u, 0]; OUT[t, u, 1] = spn[u, 1]
            cnt[t] = spn.shape[0]


@njit(cache=True, parallel=True)
def cover_par(G, FT, CST, PL, PR, al_ptr, al, nz, rows, T_ptr, Tst, L, hmax, CELLS, ccnt, CS, ncs, UNC, nunc, rcnt,
              nl, FM):
    """cells per strip height, then ring_cover per strip row (rows of all 3 offsets in parallel); lane l uses foot
    memo l."""
    for lane in prange(nl):
        WS = lane_memo(FM, lane)
        for z in range(lane, nz, nl):
            c = make_cells(G, FT, CST, PL, PR, al[al_ptr[z]:al_ptr[z+1]], WS)
            n = min(c.shape[0], CELLS.shape[1])
            for i in range(n):
                for j in range(14):
                    CELLS[z, i, j] = c[i, j]
            ccnt[z] = c.shape[0]
    for lane in prange(nl):
        WS = lane_memo(FM, lane); cnt = np.zeros(1, np.int64)
        for i in range(lane, rows.shape[0], nl):
            cnt[0] = 0
            zid = int(rows[i, 4])
            cells = CELLS[zid, :ccnt[zid]].copy()
            cs, unc = ring_cover(G, FT, CST, PL, PR, cells, L, hmax, Tst[T_ptr[i]:T_ptr[i+1]], WS, cnt)
            n = min(cs.shape[0], CS.shape[1])
            for t in range(n):
                CS[i, t] = cs[t]
            ncs[i] = cs.shape[0]
            n = min(unc.shape[0], UNC.shape[1])
            for t in range(n):
                UNC[i, t, 0] = unc[t, 0]; UNC[i, t, 1] = unc[t, 1]
            nunc[i] = unc.shape[0]
            rcnt[i] = cnt[0]


@njit(cache=True)
def scan_setup(spans_ptr, spans, step, kind_r, coord_r):
    """phase 1 of scan_intervals for every row: grid points of every span. -> per span (row, m, first point),
    point arrays (kind, a, b)."""
    nr = step.shape[0]
    nsp = spans.shape[0]
    sp_row = np.empty(nsp, np.int64); sp_m = np.zeros(nsp, np.int64); sp_p0 = np.zeros(nsp, np.int64)
    tot = 0
    for r in range(nr):
        for s in range(spans_ptr[r], spans_ptr[r+1]):
            sp_row[s] = r
            lo2, hi2 = spans[s, 0]+1e-9, spans[s, 1]-1e-9
            if hi2 <= lo2:
                sp_m[s] = 0
                continue
            m = max(2, int(math.ceil((hi2-lo2)/step[r]))+1)
            sp_m[s] = m; sp_p0[s] = tot; tot += m
    kind = np.empty(tot, np.int64); a = np.empty(tot); b = np.empty(tot)
    for s in range(nsp):
        m = sp_m[s]
        if m == 0:
            continue
        r = sp_row[s]
        lo2, hi2 = spans[s, 0]+1e-9, spans[s, 1]-1e-9
        stp = (hi2-lo2)/(m-1)
        for i in range(m):
            j = sp_p0[s]+i
            kind[j] = kind_r[r]; b[j] = coord_r[r]
            a[j] = i*stp+lo2 if i < m-1 else hi2
    return sp_row, sp_m, sp_p0, kind, a, b


@njit(cache=True)
def scan_transitions(sp_m, sp_p0, ok, a):
    """transitions per span: (span, i, L, R, okL)."""
    n = 0
    for s in range(sp_m.shape[0]):
        for i in range(sp_m[s]-1):
            j = sp_p0[s]+i
            if ok[j] != ok[j+1]:
                n += 1
    tr_s = np.empty(n, np.int64); tr_i = np.empty(n, np.int64); L = np.empty(n); R = np.empty(n)
    okL = np.empty(n, np.bool_)
    n = 0
    for s in range(sp_m.shape[0]):
        for i in range(sp_m[s]-1):
            j = sp_p0[s]+i
            if ok[j] != ok[j+1]:
                tr_s[n] = s; tr_i[n] = i; L[n] = a[j]; R[n] = a[j+1]; okL[n] = ok[j]; n += 1
    return tr_s, tr_i, L, R, okL


@njit(cache=True)
def bisect_active(tr_s, L, R, sp_row, tol, nsp):
    """spans whose widest transition bracket is above tol -> mids to evaluate (index list)."""
    w = np.full(nsp, -1.0)
    for t in range(tr_s.shape[0]):
        s = tr_s[t]
        w[s] = max(w[s], R[t]-L[t])
    act = np.empty(tr_s.shape[0], np.int64); n = 0
    for t in range(tr_s.shape[0]):
        if w[tr_s[t]] > tol[sp_row[tr_s[t]]]:
            act[n] = t; n += 1
    return act[:n].copy()


@njit(cache=True)
def scan_assemble(spans_ptr, spans, sp_m, sp_p0, ok, tr_s, tr_i, L, R, nr):
    """allowed intervals per row (scan_intervals output order)."""
    tix = np.full(ok.shape[0], -1, np.int64)
    for t in range(tr_s.shape[0]):
        tix[sp_p0[tr_s[t]]+tr_i[t]] = t
    nsp = spans.shape[0]
    out = np.empty((ok.shape[0]+nsp, 2)); ptr = np.zeros(nr+1, np.int64); m = 0
    for r in range(nr):
        for s in range(spans_ptr[r], spans_ptr[r+1]):
            ms = sp_m[s]
            if ms == 0:
                continue
            p0 = sp_p0[s]
            i = 0
            while i < ms:
                if not ok[p0+i]:
                    i += 1; continue
                j = i
                while j+1 < ms and ok[p0+j+1]:
                    j += 1
                a = spans[s, 0] if i == 0 else R[tix[p0+i-1]]
                b = spans[s, 1] if j == ms-1 else L[tix[p0+j]]
                out[m, 0] = a; out[m, 1] = b; m += 1
                i = j+1
        ptr[r+1] = m
    return ptr, out[:m].copy()


@njit(cache=True)
def better(bad_a, n_a, ua_a, off_a, bad_b, n_b, ua_b, off_b):
    """(bad, n, unc_area, off) lexicographic a < b."""
    if bad_a != bad_b:
        return (not bad_a) and bad_b
    if n_a != n_b:
        return n_a < n_b
    if ua_a != ua_b:
        return ua_a < ua_b
    return off_a < off_b


@njit(cache=True)
def scene_at(SCs, Rob, pob):
    """collision scene at the object pose: static boxes + support (+ object box), object distance field pose
    (scene32)."""
    st_c, st_R, st_h, st_ex, sup, obj_box, dist, vox_o, vox, margin, floor, KS = SCs
    nbs = st_c.shape[0]
    nb = nbs+1+(1 if obj_box.shape[0] > 0 else 0)
    box_c = np.empty((nb, 3)); box_R = np.empty((nb, 3, 3)); box_h = np.empty((nb, 3))
    box_ex = np.zeros((nb, st_ex.shape[1]), np.bool_)
    box_c[:nbs] = st_c; box_R[:nbs] = st_R; box_h[:nbs] = st_h; box_ex[:nbs] = st_ex
    h = pob[2]-sup[2]
    box_c[nbs, 0] = pob[0]; box_c[nbs, 1] = pob[1]; box_c[nbs, 2] = sup[2]+h/2.
    box_R[nbs] = np.eye(3); box_h[nbs, 0] = sup[0]; box_h[nbs, 1] = sup[1]; box_h[nbs, 2] = h/2.
    if obj_box.shape[0] > 0:
        for i in range(3):
            box_c[nbs+1, i] = pob[i]+Rob[i, 0]*obj_box[0]+Rob[i, 1]*obj_box[1]+Rob[i, 2]*obj_box[2]
            box_h[nbs+1, i] = obj_box[3+i]
        box_R[nbs+1] = Rob
    return scene32(box_c, box_R, box_h, box_ex, dist, vox_o, vox, Rob, pob, KS)


@njit(cache=True)
def prep(G, RS, SP, SCs, CST, cz, sz, td, Rob, pob):
    """posed strip / sphere geometry, collision scene; per row (strip heights, then sphere keys): kind (0 strip,
    1 sphere), coordinate (height / latitude), scan step and bisection tolerance (in the row coordinate)."""
    Gw = pose_strip(G, cz, sz, td[0], td[1])
    zu = RS[4]
    sgeom, skeys = SP[0], SP[5]
    SGw = pose_sphere(sgeom, cz, sz, td)
    Rsph = sgeom[12]
    SC = scene_at(SCs, Rob, pob)
    SCAN, BIS = CST[C_SCAN], CST[C_BIS]
    nz = zu.shape[0]; nr = nz+skeys.shape[0]
    kind_r = np.empty(nr, np.int64); coord_r = np.empty(nr); step = np.empty(nr); tol = np.empty(nr)
    for r in range(nr):
        if r < nz:
            kind_r[r] = 0; coord_r[r] = zu[r]+td[2]; step[r] = SCAN; tol[r] = BIS
        else:
            yc = skeys[r-nz, 0]
            kind_r[r] = 1; coord_r[r] = yc; step[r] = SCAN/(Rsph*math.cos(yc)); tol[r] = BIS/Rsph
    return (Gw, SGw, SC, kind_r, coord_r, step, tol, td[2])


@njit(cache=True)
def rows_scan(Pr, RS, SP, CST, r0, r1, nthreads):
    """F spans of rows r0..r1-1 and their scan grid points (row indices local: r - r0)."""
    Gw, SGw, SC, kind_r, coord_r, step, tol, dz = Pr
    zu, occ_ptr, occ = RS[4], RS[5], RS[6]
    skeys, socc_ptr, socc = SP[5], SP[6], SP[7]
    n = r1-r0
    FO = np.empty((n, 256, 2)); fcnt = np.zeros(n, np.int64)
    f_rows_par(Gw, SGw, CST, zu, dz, occ_ptr, occ, skeys, socc_ptr, socc, FO, fcnt, r0, r1, nthreads)
    return rows_from_F(Pr, FO, fcnt, r0, r1)


@njit(cache=True)
def rows_from_F(Pr, FO, fcnt, r0, r1):
    """F spans of rows r0..r1-1 (FO[t], fcnt[t], t = r - r0) -> span list and scan grid points (rows_scan output)."""
    kind_r, coord_r, step = Pr[3], Pr[4], Pr[5]
    n = r1-r0
    spans_ptr = np.zeros(n+1, np.int64)
    for t in range(n):
        if fcnt[t] > FO.shape[1]:
            raise ValueError('F spans per row above capacity')
        spans_ptr[t+1] = spans_ptr[t]+fcnt[t]
    spans = np.empty((spans_ptr[n], 2))
    for t in range(n):
        spans[spans_ptr[t]:spans_ptr[t+1]] = FO[t, :fcnt[t]]
    sp_row, sp_m, sp_p0, kind, pa, pb = scan_setup(spans_ptr, spans, step[r0:r1], kind_r[r0:r1], coord_r[r0:r1])
    return (spans_ptr, spans, sp_row, sp_m, sp_p0, kind, pa, pb)


@njit(cache=True, parallel=True)
def points_world(kind, a, b, Gw, SGw, nl):
    """scan points -> aim, normal, tangent (world); nl lanes."""
    n = a.shape[0]
    S3 = np.empty((n, 3)); N3 = np.empty((n, 3)); X3 = np.empty((n, 3))
    for lane in prange(nl):
        for i in range(lane, n, nl):
            if kind[i] == 0:
                strip_point(Gw, a[i], b[i], S3[i], N3[i], X3[i])
            else:
                sphere_point(SGw, a[i], b[i], S3[i], N3[i], X3[i])
    return S3, N3, X3


@njit(cache=True)
def rows_allowed(Pr, Rw, M, CST, RZ, roll0, nthreads, ok, r0, r1):
    """transition bisection of rows r0..r1-1 (CPU: few points; per span independent, so any row split gives the
    same intervals), allowed intervals -> (al_ptr (local rows), al, points evaluated, bisection rounds)."""
    Gw, SGw, SC, kind_r, coord_r, step, tol, dz = Pr
    spans_ptr, spans, sp_row, sp_m, sp_p0, kind, pa, pb = Rw
    tl = tol[r0:r1]
    n_eval = pa.shape[0]
    tr_s, tr_i, Lb, Rb, okL = scan_transitions(sp_m, sp_p0, ok, pa)
    n_round = 0
    while True:
        act = bisect_active(tr_s, Lb, Rb, sp_row, tl, spans.shape[0])
        if act.shape[0] == 0:
            break
        n_round += 1
        ka = np.empty(act.shape[0], np.int64); ma = np.empty(act.shape[0]); mb = np.empty(act.shape[0])
        for t in range(act.shape[0]):
            u = act[t]
            r = r0+sp_row[tr_s[u]]
            ka[t] = kind_r[r]; ma[t] = (Lb[u]+Rb[u])/2; mb[t] = coord_r[r]
        om = np.empty(act.shape[0], np.bool_)
        if nthreads > 1 and act.shape[0] >= 2*nthreads:      # transition points are the costly ones (~20 us)
            eval_points_par(ka, ma, mb, Gw, SGw, M, SC, CST, RZ, roll0, om, nthreads)
        else:
            eval_points(ka, ma, mb, Gw, SGw, M, SC, CST, RZ, roll0, om)
        n_eval += act.shape[0]
        for t in range(act.shape[0]):
            u = act[t]
            if om[t] == okL[u]:
                Lb[u] = ma[t]
            else:
                Rb[u] = ma[t]
    al_ptr, al = scan_assemble(spans_ptr, spans, sp_m, sp_p0, ok, tr_s, tr_i, Lb, Rb, r1-r0)
    return al_ptr, al, n_eval, n_round


@njit(cache=True)
def strip_plans(G, FT, PL, PR, hmax, RS, CST, Pr, al_ptr, al, nthreads, FM):
    """strip plans of the 3 band offsets (cells per height, ring cover per row in parallel, uncovered area), the best
    offset and its views (aim, normal, tangent, tool0 position, F_IK, extents; roll / joints: finish).
    al_ptr / al: the strip heights. -> (V, cs_ptr, cs, unc_ptr, unc, unc_area, off_n, off_ua, best, rho_calls)."""
    Gw, dz = Pr[0], Pr[7]
    offs, rows, T_ptr, Tst, zu, occ_ptr, occ, ring_ptr, ring_xy, ring_sg = RS
    L = G[6]
    nz = zu.shape[0]
    nrow = rows.shape[0]
    capc = 2*(PL[0].shape[0]+PR[0].shape[0])+2*al.shape[0]+4
    CELLS = np.empty((nz, capc, 14)); ccnt = np.zeros(nz, np.int64)
    CS = np.empty((nrow, 1024)); ncs = np.zeros(nrow, np.int64)
    UNC = np.empty((nrow, 1024, 2)); nunc = np.zeros(nrow, np.int64); rcnt = np.zeros(nrow, np.int64)
    if nthreads > FM[0].shape[0]:
        raise ValueError('memo: fewer lanes than threads')
    cover_par(G, FT, CST, PL, PR, al_ptr, al, nz, rows, T_ptr, Tst, L, hmax, CELLS, ccnt, CS, ncs, UNC, nunc, rcnt,
              nthreads, FM)
    st_cs_ptr = np.zeros(nrow+1, np.int64); st_unc_ptr = np.zeros(nrow+1, np.int64); st_unc_area = np.zeros(nrow)
    for i in range(nrow):
        if ncs[i] > CS.shape[1] or nunc[i] > UNC.shape[1]:
            raise ValueError('cover output above capacity')
        st_cs_ptr[i+1] = st_cs_ptr[i]+ncs[i]; st_unc_ptr[i+1] = st_unc_ptr[i]+nunc[i]
    st_cs = np.empty(st_cs_ptr[nrow]); st_unc = np.empty((st_unc_ptr[nrow], 2))
    no = offs.shape[0]
    off_n = np.zeros(no, np.int64); off_ua = np.zeros(no)
    rho_calls = 0
    for i in range(nrow):
        st_cs[st_cs_ptr[i]:st_cs_ptr[i+1]] = CS[i, :ncs[i]]
        st_unc[st_unc_ptr[i]:st_unc_ptr[i+1]] = UNC[i, :nunc[i]]
        rho_calls += rcnt[i]
        ya, yb = rows[i, 1], rows[i, 2]
        ua = 0.0
        for u in range(nunc[i]):
            for sh in (-L, 0.0, L):
                ua += region_area(ring_ptr, ring_xy, ring_sg, max(UNC[i, u, 0]+sh, -1.0), min(UNC[i, u, 1]+sh, L+1.0),
                                  ya, yb, False, 1.0)
        st_unc_area[i] = ua
        o = int(rows[i, 0])
        off_n[o] += ncs[i]; off_ua[o] += ua
    best = 0
    for o in range(1, no):
        if better(off_ua[o] > 1e-6, off_n[o], off_ua[o], offs[o],
                  off_ua[best] > 1e-6, off_n[best], off_ua[best], offs[best]):
            best = o
    nv = 0
    for i in range(nrow):
        if int(rows[i, 0]) == best:
            nv += st_cs_ptr[i+1]-st_cs_ptr[i]
    V = np.zeros((nv, 30))   # group face coord rowcoord aim3 normal3 tangent3 ee3 roll ok fik q6 ext2 b row seg
    S = np.empty(3); N = np.empty(3); X = np.empty(3)
    WS = lane_memo(FM, 0)
    OFF5, so = CST[C_OFF5], CST[C_STANDOFF]
    v = 0
    for i in range(nrow):
        if int(rows[i, 0]) != best:
            continue
        zw = rows[i, 3]+dz
        for c_i in range(st_cs_ptr[i], st_cs_ptr[i+1]):
            cc = st_cs[c_i]
            k = strip_point(Gw, cc, zw, S, N, X)
            cm = cc % L
            lx = foot_l(G, FT, CST, cm, WS)+(cc-cm); rx = foot_r(G, FT, CST, cm, WS)+(cc-cm)
            V[v, 0] = 0; V[v, 1] = G[5][k]; V[v, 2] = cm; V[v, 3] = zw
            V[v, 25] = lx-cc; V[v, 26] = rx-cc; V[v, 27] = FT[3]; V[v, 28] = i; V[v, 29] = k
            for a_ in range(3):
                V[v, 4+a_] = S[a_]; V[v, 7+a_] = N[a_]; V[v, 10+a_] = X[a_]; V[v, 13+a_] = S[a_]+so*N[a_]
            V[v, 18] = fik_general_pt(S[0]+OFF5*N[0], S[1]+OFF5*N[1], S[2]+OFF5*N[2], -N[0], -N[1], -N[2], CST)
            v += 1
    return (V, st_cs_ptr, st_cs, st_unc_ptr, st_unc, st_unc_area, off_n, off_ua, best, rho_calls)


@njit(cache=True)
def sphere_plans(CST, SP, Pr, al_ptr, al):
    """sphere plans of the 3 band offsets (V1 greedy per row, uncovered area), the best offset and its views.
    al_ptr / al: the sphere keys (local). -> (V, cs_ptr, cs, unc_area, off_n, off_ua, best)."""
    SGw = Pr[1]
    (sgeom, soffs, srows, sT_ptr, sT, skeys, socc_ptr, socc, sring_ptr, sring_xy, sring_sg, sbounds) = SP
    Rsph = sgeom[12]
    nsr = srows.shape[0]
    sp_cs_ptr = np.zeros(nsr+1, np.int64); sp_cs = np.empty(4096); sp_unc_area = np.zeros(nsr)
    sno = soffs.shape[0]
    soff_n = np.zeros(sno, np.int64); soff_ua = np.zeros(sno)
    for i in range(nsr):
        kk = int(srows[i, 4]); a = srows[i, 5]
        T0 = sT[sT_ptr[i]:sT_ptr[i+1]]
        if a <= 0:
            cs = np.empty(0); unc = T0.copy()
        else:
            cs, unc = greedy_v1(T0, al[al_ptr[kk]:al_ptr[kk+1]], a)
        ya, yb = srows[i, 1], srows[i, 2]
        ua = 0.0
        for u in range(unc.shape[0]):
            ua += region_area(sring_ptr, sring_xy, sring_sg, max(unc[u, 0], sbounds[0]-1),
                              min(unc[u, 1], sbounds[2]+1), ya, yb, True, Rsph)
        sp_unc_area[i] = ua
        b0 = sp_cs_ptr[i]
        if b0+cs.shape[0] > sp_cs.shape[0]:
            raise ValueError('sphere centres above capacity')
        sp_cs[b0:b0+cs.shape[0]] = cs; sp_cs_ptr[i+1] = b0+cs.shape[0]
        o = int(srows[i, 0])
        soff_n[o] += cs.shape[0]; soff_ua[o] += ua
    best = 0
    for o in range(1, sno):
        if better(soff_ua[o] > 1e-6, soff_n[o], soff_ua[o], soffs[o],
                  soff_ua[best] > 1e-6, soff_n[best], soff_ua[best], soffs[best]):
            best = o
    nv = 0
    for i in range(nsr):
        if int(srows[i, 0]) == best:
            nv += sp_cs_ptr[i+1]-sp_cs_ptr[i]
    V = np.zeros((nv, 30))
    S = np.empty(3); N = np.empty(3); X = np.empty(3)
    OFF5, so = CST[C_OFF5], CST[C_STANDOFF]
    v = 0
    for i in range(nsr):
        if int(srows[i, 0]) != best:
            continue
        yc = srows[i, 3]
        for c_i in range(sp_cs_ptr[i], sp_cs_ptr[i+1]):
            t = sp_cs[c_i]
            sphere_point(SGw, t, yc, S, N, X)
            V[v, 0] = 1; V[v, 1] = -1; V[v, 2] = t; V[v, 3] = yc
            V[v, 25] = -srows[i, 5]; V[v, 26] = srows[i, 5]; V[v, 27] = (srows[i, 2]-srows[i, 1])/2
            V[v, 28] = i; V[v, 29] = -1
            for a_ in range(3):
                V[v, 4+a_] = S[a_]; V[v, 7+a_] = N[a_]; V[v, 10+a_] = X[a_]; V[v, 13+a_] = S[a_]+so*N[a_]
            V[v, 18] = fik_general_pt(S[0]+OFF5*N[0], S[1]+OFF5*N[1], S[2]+OFF5*N[2], -N[0], -N[1], -N[2], CST)
            v += 1
    return (V, sp_cs_ptr, sp_cs[:sp_cs_ptr[nsr]].copy(), sp_unc_area, soff_n, soff_ua, best)


@njit(cache=True)
def pack_nodes(state, qg, roll0, NQ, NO, NF, ncnt):
    """GPU node results (thread (view, roll slot, label), state 0 none / 1 collides / 2 free) -> the slot layout of
    nodes_par: per view the solutions in (roll slot, label) order from slot 32 view on."""
    nv = state.shape[0]
    for vi in range(nv):
        m = 32*vi
        for t in range(32):
            if state[vi, t] > 0:
                for a in range(6):
                    NQ[m, a] = qg[32*vi+t, a]
                NO[m, 0] = vi; NO[m, 1] = (roll0+t//8) % 4; NO[m, 2] = t % 8
                NF[m] = state[vi, t] == 2
                m += 1
        ncnt[vi] = m-32*vi


@njit(cache=True)
def finish(V, RZ, NQ, NO, NF, ncnt):
    """roll / joints / frames of the views, read off the nodes: col_eval_one = the first free front-branch solution
    (label < 4) in (roll slot, label) order, which is the order of the node slots. Node slots compacted in order."""
    nv = V.shape[0]
    Fr = np.empty((nv, 3, 3)); F0 = np.empty((3, 3))
    for v in range(nv):
        roll = -1
        for j in range(ncnt[v]):
            m = 32*v+j
            if NO[m, 2] < 4 and NF[m]:
                roll = NO[m, 1]
                for a in range(6):
                    V[v, 19+a] = NQ[m, a]
                break
        if roll < 0:
            for a in range(6):
                V[v, 19+a] = np.nan
        V[v, 16] = roll; V[v, 17] = roll >= 0
        frame0(V[v, 7], V[v, 8], V[v, 9], V[v, 10], V[v, 11], V[v, 12], F0)
        matmul3(F0, RZ[max(roll, 0)], Fr[v])
    m = 0
    for vi in range(nv):
        for j in range(ncnt[vi]):
            if m != 32*vi+j:
                NQ[m] = NQ[32*vi+j]; NO[m] = NO[32*vi+j]; NF[m] = NF[32*vi+j]
            m += 1
    return Fr, NQ[:m].copy(), NO[:m].copy(), NF[:m].copy()


@njit(cache=True)
def run_pose(G, FT, PL, PR, hmax, RS, SP, M, SCs, CST, RZ, cz, sz, td, Rob, pob, roll0, nthreads, FM):
    """the whole pose-dependent path in one call (CPU) -> views, frames, nodes, stats, plan details.
    Pose: reference world x -> Rz x + td (Rz = [[cz, -sz], [sz, cz]] about world z); object pose (Rob, pob).
    fast_run.Fast.raw_gpu runs the same stages, strip and sphere rows apart so the GPU scans overlap CPU work."""
    Pr = prep(G, RS, SP, SCs, CST, cz, sz, td, Rob, pob)
    Gw, SGw, SC = Pr[0], Pr[1], Pr[2]
    nz = RS[4].shape[0]; nr = nz+SP[5].shape[0]
    Rw = rows_scan(Pr, RS, SP, CST, 0, nr, nthreads)
    kind, pa, pb = Rw[5], Rw[6], Rw[7]
    ok = np.empty(pa.shape[0], np.bool_)
    if nthreads > 1 and pa.shape[0] >= 64:
        eval_points_par(kind, pa, pb, Gw, SGw, M, SC, CST, RZ, roll0, ok, 4*nthreads)
    else:
        eval_points(kind, pa, pb, Gw, SGw, M, SC, CST, RZ, roll0, ok)
    al_ptr, al, n_eval, n_round = rows_allowed(Pr, Rw, M, CST, RZ, roll0, nthreads, ok, 0, nr)
    ST = strip_plans(G, FT, PL, PR, hmax, RS, CST, Pr, al_ptr[:nz+1], al, nthreads, FM)
    a0 = al_ptr[nz]
    SK = sphere_plans(CST, SP, Pr, al_ptr[nz:]-a0, al[a0:])
    V = np.concatenate((ST[0], SK[0]))
    nv = V.shape[0]
    NQ = np.empty((32*nv, 6)); NO = np.empty((32*nv, 3), np.int64); NF = np.empty(32*nv, np.bool_)
    ncnt = np.zeros(nv, np.int64)
    nodes_par(V, M, SC, RZ, roll0, NQ, NO, NF, ncnt, nthreads)
    Fr, NQc, NOc, NFc = finish(V, RZ, NQ, NO, NF, ncnt)
    stats = np.array([n_eval, n_round, ST[9], ST[8], SK[6], nv])
    return (V, Fr, NQc, NOc, NFc, stats, al_ptr, al, Rw[0], Rw[1], ST[1], ST[2], ST[3], ST[4], ST[5], ST[6], ST[7],
            SK[1], SK[2], SK[3], SK[4], SK[5])
