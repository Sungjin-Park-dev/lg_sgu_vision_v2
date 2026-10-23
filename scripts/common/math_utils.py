#!/usr/bin/env python3
"""공용 수학 유틸리티 — numpy 만 쓴다.

scipy 를 쓰지 않는 이유: Isaac Sim 번들 파이썬(apps/isaac_pipeline.py)과 .venv-piper
(reconstruction_studio) 양쪽에서 import 되고, 거기서는 scipy 가 없거나 버전이 다르다.
quaternion 은 전부 (w, x, y, z) 순이다 — Isaac·cuRobo·viser 가 쓰는 순서. CSV 의
(x, y, z, w) 는 읽는 쪽(common/trajectory_csv.py)이 바꿔 넘긴다.
"""

import numpy as np


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) → 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),       1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y),       2*(y*z + w*x),       1 - 2*(x**2 + y**2)],
    ], dtype=np.float64)


def wxyz_from_matrix(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix → quaternion (w, x, y, z), w ≥ 0.

    Shepperd 방식 — 대각합이 가장 큰 성분으로 나눠 수치가 안정하다. scipy
    ``Rotation.from_matrix(R).as_quat()`` 와 부호까지 같다(둘 다 w ≥ 0 로 정규화).
    """
    R = np.asarray(R, dtype=np.float64)
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = np.array([0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s])
    elif m00 > m11 and m00 > m22:
        s = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = np.array([(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s])
    elif m11 > m22:
        s = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = np.array([(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s])
    else:
        s = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = np.array([(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return -q if q[0] < 0.0 else q


def rotvec_to_quat(rv) -> np.ndarray:
    """회전벡터(축각, rad) → quaternion (w, x, y, z).

    아루코/UR 이 자세를 이 형식으로 준다. **성분 하나를 각도로 떼어 쓸 수 없다** —
    rz 는 rx=ry=0 일 때만 yaw 와 같다. 그래서 여기서 제대로 변환한다.
    """
    v = np.asarray(rv, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = v / theta
    s = np.sin(theta / 2.0)
    return np.array([np.cos(theta / 2.0), *(axis * s)])


def quat_to_rotvec(q) -> np.ndarray:
    """quaternion (w, x, y, z) → 회전벡터 (rad). rotvec_to_quat 의 역."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.zeros(3)
    q = q / n
    if q[0] < 0.0:                      # 최단 회전으로 정규화 (q 와 -q 는 같은 회전)
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-12:
        return np.zeros(3)
    theta = 2.0 * float(np.arctan2(s, q[0]))
    return (q[1:] / s) * theta


def quat_mul(a, b) -> np.ndarray:
    """quaternion 곱 (w, x, y, z). a 를 b 에 왼쪽에서 합성한다."""
    w1, x1, y1, z1 = (float(v) for v in a)
    w2, x2, y2, z2 = (float(v) for v in b)
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_rotate(quat, vector) -> np.ndarray:
    """3-벡터를 quaternion (w, x, y, z) 으로 회전."""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    q = q / np.linalg.norm(q)
    v = np.asarray(vector, dtype=np.float64).reshape(3)
    # q * (0, v) * conj(q) 와 같다 — 임시 quaternion 없이.
    qv = q[1:]
    return v + 2.0 * np.cross(qv, np.cross(qv, v) + q[0] * v)


def compose_pose(parent_pos, parent_quat, child_pos, child_quat):
    """``T_world_parent @ T_parent_child`` 를 position + quaternion (w, x, y, z) 로.

    아루코 배치가 ``T_base_link_marker @ T_marker_object`` 로 쓴다.
    """
    p_parent = np.asarray(parent_pos, dtype=np.float64).reshape(3)
    q_parent = np.asarray(parent_quat, dtype=np.float64).reshape(4)
    p_child = np.asarray(child_pos, dtype=np.float64).reshape(3)
    q_child = np.asarray(child_quat, dtype=np.float64).reshape(4)
    q = quat_mul(q_parent, q_child)
    q /= np.linalg.norm(q)
    return p_parent + quat_rotate(q_parent, p_child), q


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """벡터 배열을 단위 벡터로 정규화. (N, 3) 또는 (3,) 지원."""
    if vectors.size == 0:
        return vectors
    if vectors.ndim == 1:
        norm = np.linalg.norm(vectors)
        return vectors / max(norm, 1e-9)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-9)
