#!/usr/bin/env python3
"""Is there a layout in which every camera-based viewpoint is feasible for the robot?

Camera-only extraction: each face of the box (0.6 x 0.8 x 0.5 m, bottom excluded) is tiled with square footprints
(side 2 D tan 25 deg = 0.28 m at D = 0.3 m), one normal view per tile. For each layout (box centre x, y, box bottom
height z (a pedestal; the floor is the lower of the robot base plane and the box bottom), box yaw 0/90 deg) a tile is
  normal-feasible : some roll (30 deg steps) of the normal view has an IK solution within the limits, collision free
  tilt-feasible   : else some tilted view (15/30/45 deg x 8 azimuths) at some roll is feasible
"""
import sys, math, time, itertools
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import probe as P

D = P.STANDOFF
SIDE = 2*D*math.tan(math.radians(25))
PHIS = np.arange(0, 360, 30)
TILTS, AZ = (15, 30, 45), 8
SIZE = np.array([0.6, 0.8, 0.5])


def faces(lo, hi):
    sx, sy, sz = hi-lo
    ex, ey, ez = np.eye(3)
    return [('top', np.array([lo[0], lo[1], hi[2]]), ex, ey, sx, sy),
            ('x-', lo.copy(), ez, ey, sz, sy),
            ('x+', np.array([hi[0], lo[1], lo[2]]), ey, ez, sy, sz),
            ('y-', lo.copy(), ex, ez, sx, sz),
            ('y+', np.array([lo[0], hi[1], lo[2]]), ez, ex, sz, sx)]


def frame(a, eu):
    z = a/np.linalg.norm(a); x = eu-np.dot(eu, z)*z; x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def rolls(R0):
    out = []
    for p in PHIS:
        t = math.radians(p)
        out.append(R0@np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.]]))
    return np.array(out)


def feasible_any(cams, Rs, lo, hi, floor):
    rows, owner = P.RB.solve(cams, Rs)
    ok = P.RB.in_limits(rows)
    ok[ok] = P.RB.collision_free(rows[ok], [(lo, hi)], margin=P.MARGIN, floor_z=floor)
    return ok.any()


def evaluate(lo, hi):
    floor = min(0.0, lo[2])
    res = []
    for name, o, eu, ev, W, H in faces(lo, hi):
        n = np.cross(eu, ev)
        nu, nv = math.ceil(W/SIDE-1e-9), math.ceil(H/SIDE-1e-9)
        for a in range(nu):
            for b in range(nv):
                u = min((a+.5)*SIDE, W-SIDE/2) if W > SIDE else W/2
                v = min((b+.5)*SIDE, H-SIDE/2) if H > SIDE else H/2
                c = o+u*eu+v*ev
                Rs = rolls(frame(-n, eu))
                if feasible_any(np.repeat((c+D*n)[None], len(Rs), 0), Rs, lo, hi, floor):
                    res.append((name, 2)); continue
                ok = False
                for t in TILTS:
                    for k in range(AZ):
                        ph, tt = 2*math.pi*k/AZ, math.radians(t)
                        a_ = -math.cos(tt)*n+math.sin(tt)*(math.cos(ph)*eu+math.sin(ph)*ev)
                        Rs = rolls(frame(a_, eu))
                        if feasible_any(np.repeat((c-D*a_)[None], len(Rs), 0), Rs, lo, hi, floor):
                            ok = True; break
                    if ok:
                        break
                res.append((name, 1 if ok else 0))
    return res


def main():
    t0 = time.perf_counter()
    rows = []
    for x, y, z, yaw in itertools.product((0.5, 0.7, 0.9, 1.1), (0.0, 0.3, 0.6), (-0.3, 0.0, 0.3), (0, 90)):
        size = SIZE if yaw == 0 else SIZE[[1, 0, 2]]
        lo = np.array([x-size[0]/2, y-size[1]/2, z]); hi = lo+size
        # the box may not overlap the robot base column (|xy| < 0.25 m around the base below the shoulder)
        if np.linalg.norm(np.maximum(np.maximum(lo[:2]-0, 0-hi[:2]), 0)) < 0.25:
            continue
        r = evaluate(lo, hi)
        lv = np.array([v for _, v in r])
        per = {}
        for name, v in r:
            per.setdefault(name, []).append(v)
        rows.append((x, y, z, yaw, len(lv), np.sum(lv == 2), np.sum(lv >= 1),
                     {k: f'{np.sum(np.array(v) == 2)}/{np.sum(np.array(v) >= 1)}/{len(v)}' for k, v in per.items()}))
    rows.sort(key=lambda r: (-r[6], -r[5]))
    print(f'{len(rows)} layouts, {time.perf_counter()-t0:.0f}s; tiles per layout {rows[0][4]} (footprint side {SIDE:.2f} m)')
    print('centre x, y | bottom z | yaw | normal-feasible | normal-or-tilt-feasible | per face normal/any/total')
    for r in rows[:12]:
        print(f'{r[0]:.1f}, {r[1]:.1f} | {r[2]:+.1f} | {r[3]:2d} | {r[5]:2d}/{r[4]} | {r[6]:2d}/{r[4]} | {r[7]}')
    print('...')
    for r in rows[-3:]:
        print(f'{r[0]:.1f}, {r[1]:.1f} | {r[2]:+.1f} | {r[3]:2d} | {r[5]:2d}/{r[4]} | {r[6]:2d}/{r[4]} | {r[7]}')
    full = [r for r in rows if r[6] == r[4]]
    print(f'layouts where every tile is feasible (normal or tilted): {len(full)}; normal only: '
          f'{sum(r[5] == r[4] for r in rows)}')


if __name__ == '__main__':
    main()
