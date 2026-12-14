"""UR20 + camera of this repository, numpy only: URDF forward kinematics, closed-form IK of the camera frame,
and sphere collision checks (robot vs boxes / floor, robot self-collision).

Sources (all read from the repository, nothing copied by hand):
  - workcell/robot/ur20_with_camera_curobo.urdf : joint origins, axes, limits, the camera_optical_frame
  - workcell/robot/ur20_with_camera.yml        : base link, tool frame, collision spheres, self-collision ignore
  - scripts/moveit/ur_config/joint_limits.yaml  : joint velocity limits (common.joint_limits)

IK: the UR closed form (DH a2, a3, d1, d4, d5, d6 read off the URDF chain; Hawkins 2013 structure) gives every
solution, at most 8, of a camera_optical_frame pose. Each solution is checked by URDF forward kinematics
(`solve` drops any whose pose error exceeds 1e-6 m / 1e-6 rad).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]       # repository root
URDF = ROOT/'workcell'/'robot'/'ur20_with_camera_curobo.urdf'
ROBOT_YML = ROOT/'workcell'/'robot'/'ur20_with_camera.yml'
JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint',
          'wrist_3_joint')


# ----------------------------------------------------------------------------------------------- small math
def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def homog(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def rot_z_batch(q):
    c, s = np.cos(q), np.sin(q)
    R = np.zeros(q.shape+(4, 4))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1] = c, -s, s, c
    R[..., 2, 2] = R[..., 3, 3] = 1.
    return R


def axis_angle_batch(axis, q):
    """Rotation about a fixed unit axis by angles q (N,) -> (N,4,4)."""
    x, y, z = axis
    c, s = np.cos(q), np.sin(q); C = 1-c
    R = np.zeros(q.shape+(4, 4))
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = c+x*x*C, x*y*C-z*s, x*z*C+y*s
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = y*x*C+z*s, c+y*y*C, y*z*C-x*s
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = z*x*C-y*s, z*y*C+x*s, c+z*z*C
    R[..., 3, 3] = 1.
    return R


# ----------------------------------------------------------------------------------------------- model
class UR20Camera:
    def __init__(self):
        self._read_urdf()
        self._read_yml()
        self._fit_dh()

    # -------------------------------------------------------------- URDF
    def _read_urdf(self):
        root = ET.parse(URDF).getroot()
        joints = {}
        for j in root.findall('joint'):
            o = j.find('origin')
            xyz = [float(v) for v in o.get('xyz', '0 0 0').split()] if o is not None else [0., 0., 0.]
            rpy = [float(v) for v in o.get('rpy', '0 0 0').split()] if o is not None else [0., 0., 0.]
            ax = j.find('axis')
            lim = j.find('limit')
            joints[j.get('name')] = dict(
                type=j.get('type'), parent=j.find('parent').get('link'), child=j.find('child').get('link'),
                origin=homog(rpy_matrix(*rpy), xyz),
                axis=np.array([float(v) for v in ax.get('xyz').split()]) if ax is not None else None,
                lower=float(lim.get('lower')) if lim is not None and lim.get('lower') else None,
                upper=float(lim.get('upper')) if lim is not None and lim.get('upper') else None,
                velocity=float(lim.get('velocity')) if lim is not None and lim.get('velocity') else None)
        self._joints = joints
        self._by_child = {v['child']: k for k, v in joints.items()}
        self.lower = np.array([joints[n]['lower'] for n in JOINTS])
        self.upper = np.array([joints[n]['upper'] for n in JOINTS])

    def _chain(self, base, link):
        """Joint names from base to link (in order)."""
        names = []
        while link != base:
            j = self._by_child[link]
            names.append(j); link = self._joints[j]['parent']
        return names[::-1]

    def link_poses(self, q, links, base=None):
        """q (N,6) -> {link: (N,4,4)} in the base link frame."""
        q = np.atleast_2d(np.asarray(q, float))
        base = base or self.base_link
        out, cache = {}, {base: np.broadcast_to(np.eye(4), (len(q), 4, 4))}

        def pose(link):
            if link in cache:
                return cache[link]
            j = self._joints[self._by_child[link]]
            T = pose(j['parent'])@j['origin']
            if j['type'] in ('revolute', 'continuous'):
                T = T@axis_angle_batch(j['axis'], q[:, JOINTS.index(self._by_child[link])])
            cache[link] = T
            return T
        for k in links:
            out[k] = pose(k)
        return out

    def tool_pose(self, q):
        return self.link_poses(q, [self.tool_frame])[self.tool_frame]

    # -------------------------------------------------------------- yml
    def _read_yml(self):
        kin = yaml.safe_load(ROBOT_YML.read_text())['robot_cfg']['kinematics']
        self.base_link = kin['base_link']
        self.tool_frame = kin['tool_frames'][0]
        self.collision_links = list(kin['collision_link_names'])
        self.spheres = {k: np.array([s['center']+[s['radius']] for s in kin['collision_spheres'][k]], float)
                        for k in self.collision_links}
        ign = kin.get('self_collision_ignore') or {}
        pairs = []
        for i, a in enumerate(self.collision_links):
            for b in self.collision_links[i+1:]:
                if b in ign.get(a, []) or a in ign.get(b, []):
                    continue
                pairs.append((a, b))
        self.self_pairs = pairs
        from common.joint_limits import load_joint_limits   # the repo's single source (MoveIt shares it)
        self.max_velocity = load_joint_limits().ordered(JOINTS).max_velocity.copy()

    # -------------------------------------------------------------- closed-form IK
    def _fit_dh(self):
        """UR DH numbers from the URDF chain, and the constant frames that take the DH chain to the URDF one:
        T_urdf(base_link -> tool) = B @ T_dh(q) @ C."""
        J = self._joints
        self.d1 = J['shoulder_pan_joint']['origin'][2, 3]
        self.a2 = J['elbow_joint']['origin'][0, 3]
        self.a3 = J['wrist_1_joint']['origin'][0, 3]
        self.d4 = J['wrist_1_joint']['origin'][2, 3]
        self.d5 = -J['wrist_2_joint']['origin'][1, 3]
        self.d6 = J['wrist_3_joint']['origin'][1, 3]
        rng = np.random.default_rng(0)
        Q = rng.uniform(-np.pi, np.pi, (16, 6))
        Tu = self.tool_pose(Q)
        best = None
        for B in (np.eye(4), homog(rpy_matrix(0, 0, np.pi))):
            C = np.linalg.inv(self.dh_fk(Q))@np.linalg.inv(B)@Tu
            err = np.abs(C-C[0]).max()
            if best is None or err < best[0]:
                best = (err, B, C[0])
        if best[0] > 1e-9:
            raise RuntimeError(f'URDF chain is not the UR DH chain (constant-frame error {best[0]:.2e})')
        self.B, self.C = best[1], best[2]
        self.B_inv, self.C_inv = np.linalg.inv(self.B), np.linalg.inv(self.C)

    def dh_fk(self, q):
        q = np.atleast_2d(q)
        a = [0., self.a2, self.a3, 0., 0., 0.]
        d = [self.d1, 0., 0., self.d4, self.d5, self.d6]
        al = [np.pi/2, 0., 0., np.pi/2, -np.pi/2, 0.]
        T = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        for i in range(6):
            A = rot_z_batch(q[:, i])@homog(t=[0, 0, d[i]])@homog(t=[a[i], 0, 0])@homog(rpy_matrix(al[i], 0, 0))
            T = T@A
        return T

    def solve(self, P, R, check=True, branches=False):
        """Every IK solution of camera_optical_frame poses (positions P (N,3), rotations R (N,3,3) or (3,3)).
        Returns rows (M,6) and owner (M,) (pose index); joint values wrapped to (-pi, pi]. branches=True also returns
        the branch label (M,) = 4*[shoulder -] + 2*[wrist -] + [elbow -] (the three sign choices of the closed form)."""
        P = np.atleast_2d(np.asarray(P, float)); N = len(P)
        R = np.broadcast_to(np.asarray(R, float), (N, 3, 3))
        Tt = np.broadcast_to(np.eye(4), (N, 4, 4)).copy(); Tt[:, :3, :3] = R; Tt[:, :3, 3] = P
        T = self.B_inv@Tt@self.C_inv                        # DH flange (frame 6) targets
        d1, a2, a3, d4, d5, d6 = self.d1, self.a2, self.a3, self.d4, self.d5, self.d6
        p, z6 = T[:, :3, 3], T[:, :3, 2]
        p5 = p-d6*z6
        r = np.hypot(p5[:, 0], p5[:, 1])
        rows, owner, label = [], [], []
        with np.errstate(invalid='ignore', divide='ignore'):
            ph = np.arccos(np.clip(d4/r, -1, 1)); ok1 = r >= abs(d4)
            psi = np.arctan2(p5[:, 1], p5[:, 0])
            for s1 in (1, -1):
                t1 = psi+s1*ph+np.pi/2
                c1, sn1 = np.cos(t1), np.sin(t1)
                c5 = (p[:, 0]*sn1-p[:, 1]*c1-d4)/d6
                ok5 = ok1 & (np.abs(c5) <= 1+1e-12)
                for s5 in (1, -1):
                    t5 = s5*np.arccos(np.clip(c5, -1, 1))
                    sn5 = np.sin(t5)
                    Ti = np.linalg.inv(T)                   # frame 0 expressed in frame 6
                    Xx, Xy, Yx, Yy = Ti[:, 0, 0], Ti[:, 1, 0], Ti[:, 0, 1], Ti[:, 1, 1]
                    sing = np.abs(sn5) < 1e-9
                    t6 = np.where(sing, 0., np.arctan2((-Xy*sn1+Yy*c1)/np.where(sing, 1, sn5),
                                                       (Xx*sn1-Yx*c1)/np.where(sing, 1, sn5)))
                    # frame 1 -> frame 4 transform, then the planar 3R (a2, a3) in frame 1's xy plane
                    T01 = self.dh_single(t1, d1, 0., np.pi/2)
                    T45 = self.dh_single(t5, d5, 0., -np.pi/2)
                    T56 = self.dh_single(t6, d6, 0., 0.)
                    T14 = np.linalg.inv(T01)@T@np.linalg.inv(T45@T56)
                    x, y = T14[:, 0, 3], T14[:, 1, 3]
                    c3 = (x*x+y*y-a2*a2-a3*a3)/(2*a2*a3)
                    ok3 = ok5 & (np.abs(c3) <= 1+1e-12)
                    for s3 in (1, -1):
                        t3 = s3*np.arccos(np.clip(c3, -1, 1))
                        t2 = np.arctan2(y, x)-np.arctan2(a3*np.sin(t3), a2+a3*np.cos(t3))
                        t234 = np.arctan2(T14[:, 1, 0], T14[:, 0, 0])
                        t4 = t234-t2-t3
                        q = np.stack([t1, t2, t3, t4, t5, t6], 1)
                        q = (q+np.pi) % (2*np.pi)-np.pi
                        rows.append(q[ok3]); owner.append(np.flatnonzero(ok3))
                        label.append(np.full(int(ok3.sum()), 4*(s1 < 0)+2*(s5 < 0)+(s3 < 0)))
        rows = np.concatenate(rows) if rows else np.zeros((0, 6))
        owner = np.concatenate(owner) if owner else np.zeros(0, int)
        label = np.concatenate(label) if label else np.zeros(0, int)
        o = np.argsort(owner, kind='stable'); rows, owner, label = rows[o], owner[o], label[o]
        if check and len(rows):
            F = self.tool_pose(rows)
            pe = np.linalg.norm(F[:, :3, 3]-P[owner], axis=1)
            re = np.abs(F[:, :3, :3]-R[owner]).max((1, 2))
            good = (pe < 1e-6) & (re < 1e-6)
            rows, owner, label = rows[good], owner[good], label[good]
        return (rows, owner, label) if branches else (rows, owner)

    @staticmethod
    def dh_single(t, d, a, al):
        T = rot_z_batch(np.asarray(t, float))
        return T@homog(t=[0, 0, d])@homog(t=[a, 0, 0])@homog(rpy_matrix(al, 0, 0))

    def in_limits(self, q, slack=1e-9):
        q = np.atleast_2d(q)
        return np.all((q >= self.lower-slack) & (q <= self.upper+slack), 1)

    # -------------------------------------------------------------- collision
    def sphere_world(self, q):
        """{link: (N, S, 4)} sphere centres (base frame) and radii."""
        L = self.link_poses(q, self.collision_links)
        out = {}
        for k in self.collision_links:
            s = self.spheres[k]
            c = np.einsum('nij,sj->nsi', L[k][:, :3, :3], s[:, :3])+L[k][:, None, :3, 3]
            out[k] = np.concatenate([c, np.broadcast_to(s[None, :, 3:], c.shape[:2]+(1,))], -1)
        return out

    def collision_free(self, q, boxes, margin=0.02, floor_z=0.0, floor_exempt=('base_link_inertia', 'shoulder_link'),
                       self_collision=True, chunk=800):
        """True where no collision sphere is within `margin` of an axis-aligned box (lo, hi), below floor_z (links
        not exempt), or (self_collision) overlaps a sphere of a link pair the yml does not ignore."""
        q = np.atleast_2d(q)
        out = np.ones(len(q), bool)
        for a in range(0, len(q), chunk):
            S = self.sphere_world(q[a:a+chunk])
            bad = np.zeros(len(q[a:a+chunk]), bool)
            for k, s in S.items():
                c, r = s[..., :3], s[..., 3]
                for lo, hi in boxes:
                    d = np.linalg.norm(np.maximum(np.maximum(lo-c, c-hi), 0), axis=-1)
                    bad |= (d < r+margin).any(1)
                if floor_z is not None and k not in floor_exempt:
                    bad |= (c[..., 2]-r < floor_z-1e-9).any(1)
            if self_collision:
                for A, B in self.self_pairs:
                    sa, sb = S[A], S[B]
                    d = np.linalg.norm(sa[:, :, None, :3]-sb[:, None, :, :3], axis=-1)
                    bad |= (d < sa[:, :, None, 3]+sb[:, None, :, 3]).any((1, 2))
            out[a:a+chunk] = ~bad
        return out


def optical_axis_column(model):
    """Which column of the tool frame is the optical axis: the one pointing from the J6 axis origin along the
    flange direction (checked: the tool origin lies on J6's axis, and the column is parallel to it)."""
    q = np.zeros((1, 6))
    L = model.link_poses(q, ['wrist_3_link', model.tool_frame])
    W, T = L['wrist_3_link'][0], L[model.tool_frame][0]
    j6 = W[:3, :3]@model._joints['wrist_3_joint']['axis']
    off = T[:3, 3]-W[:3, 3]
    on_axis = np.linalg.norm(np.cross(off, j6))
    col = int(np.argmax(np.abs(T[:3, :3].T@j6)))
    sign = float(np.sign(T[:3, col]@off))
    return col, sign, on_axis, float(abs(T[:3, col]@j6))
