"""UR20 관절 이름·IK 상수 — numpy 만. cuRobo 없이 import 할 수 있어야 하는 쪽을 위한 자리.

`core/trajectory/settings.py` 가 같은 이름을 re-export 한다. 값을 바꿀 때는 여기만 바꾼다 —
예전에는 Isaac 앱이 "settings.py 와 맞춰야 함" 주석과 함께 복사본을 들고 있었다
(Isaac 번들 파이썬이 core.trajectory 를 import 하면 cuRobo·torch 가 딸려 오기 때문).
"""

import numpy as np

from .math_utils import quat_mul

# 궤적 배열·CSV 열·cuRobo yml cspace.joint_names·UR 드라이버의 관절 순서. 전부 같다.
JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

IK_RANDOM_SEED = 123
# IK 후보 dedup 임계 — 분기는 보존하며 거의 동일한 seed 만 제거(~4.6°).
CANDIDATE_DEDUP_RAD = 0.08

# UR 컨트롤러의 'base' 프레임 ↔ URDF 의 'base_link' 프레임: **Z 축 180° 차이**.
# 우리가 만든 게 아니라 UR 공식 ur_description(ur_macro.xacro 의
# base_link-base_fixed_joint)이 정의한 것이다 — base_link 는 REP-103 정렬
# (X+ 앞/Y+ 왼쪽/Z+ 위)이고 base 는 펜던트·RTDE·URScript 가 쓰는 UR 규약이다.
# 둘 다 "로봇 베이스 (0,0,0) 기준"이라 부르므로 말로는 구분되지 않는다 — 값을 그대로
# 넣으면 물체가 정확히 반대편에 놓인다.
_Z180_QUAT = np.array([0.0, 0.0, 0.0, 1.0])      # Rz(180°) as (w,x,y,z)


def swap_ur_base_frame(pos, quat):
    """UR 'base' ↔ URDF 'base_link' pose 변환. Z 축 180° 는 자기 역이라 양방향 같은 함수다.

    위치는 x,y 부호가 뒤집히고 z 는 그대로. 회전은 Rz(180°) 를 합성한다 —
    **회전벡터 성분의 부호를 뒤집는 것으로는 안 된다**(축각은 성분별 연산이 성립하지 않는다).
    """
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    return np.array([-p[0], -p[1], p[2]]), quat_mul(_Z180_QUAT, quat)
