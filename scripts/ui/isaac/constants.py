"""Isaac Pipeline 의 prim 경로·스코프 이름·색·허용오차 — 창과 패널이 공유한다.

(예전 apps/isaac_pipeline.py 모듈 상단의 블록. 패널이 apps 를 import 할 수 없어 여기로.)
"""

from __future__ import annotations

import re

import numpy as np

GHOST_ROOT_PATH = "/World/UR20_preview"
# prim 이름 → 씬 YAML 의 장애물 이름(USD prim 규칙: 영문/숫자/_).
_SCENE_PRIM_NAME_RE = re.compile(r"[^A-Za-z0-9_]")
GHOST_USD_NAME = "ur20_with_camera_ghost.usd"

# Trajectory controllers, gated by pipeline mode (only one active at a time):
#   MoveIt (RViz move_group) → MOVEIT_CONTROLLER
#   Inspection (publish_trajectory) → INSPECTION_CONTROLLER
# 어느 것이 활성인지는 이 앱이 아니라 스택의 mode_gate.py 가 /looksgood/mode 를 보고 정한다.
# 여기서는 Cancel 버튼의 goal 취소 대상 이름으로만 쓴다.
MOVEIT_CONTROLLER = "scaled_joint_trajectory_controller"
INSPECTION_CONTROLLER = "joint_trajectory_controller"

# Matches scene.load_target_object (/World/{config.TARGET_OBJECT['name']}).
TARGET_OBJECT_PRIM = "/World/target_object"
# 도면 없는 복원(Scan Object 패널). 둘 다 최상위에 둔다 — target_object 밑에 두면 물체를 다시
# 로드할 때(load_target_object 가 서브트리를 지운다) 같이 사라진다.
SCAN_ROI_PRIM = "/World/ScanROI"
SCAN_RECON_PRIM = "/World/ScanRecon"
SCAN_RUN_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")
ARUCO_MARKER_PRIM = "/World/ArUcoMarkerPreview"
ARUCO_MARKER_DEFAULT_SIZE_M = 0.05
ARUCO_MARKER_THICKNESS_M = 0.001
# ArUco marker pose input frames. Order is the ComboBox index.
#   base_link = URDF·씬 YAML·cuRobo·Isaac 이 쓰는 프레임 (ROS REP-103)
#   base      = UR 펜던트·RTDE·URScript, 그리고 그걸 쓰는 아루코 측정이 주는 프레임
POSE_FRAMES = ("base_link (scene/URDF)", "base (UR pendant/ArUco)")

VIEWPOINTS_ROOT_PRIM = f"{TARGET_OBJECT_PRIM}/Viewpoints"
VIEWPOINTS_POINTS_PRIM = f"{VIEWPOINTS_ROOT_PRIM}/CameraPoints"
VIEWPOINT_POINT_WIDTH_M = 0.008
# Tilt 중심으로 고른 viewpoint 하나를 눈에 띄게 (크게 + 노랗게) 그리는 배율.
VIEWPOINT_HIGHLIGHT_SCALE = 3.0
COLLISION_SPHERES_SCOPE_NAME = "CuRoboCollisionSpheres"
FOV_PLANE_SCOPE_NAME = "CameraFovPlane"
FOV_PLANE_OUTLINE_WIDTH_M = 0.003
FOV_PLANE_CENTERLINE_WIDTH_M = 0.002
# Camera range: a grid of rays cast across the FOV from the optical origin,
# drawn to where they actually hit the target object (ray-mesh intersection).
CAMERA_RANGE_SCOPE_NAME = "CameraRangeRays"
CAMERA_RANGE_GRID = 7  # N×N rays across the FOV
CAMERA_RANGE_RAY_WIDTH_M = 0.0012
CAMERA_RANGE_HIT_WIDTH_M = 0.003
CAMERA_RANGE_UPDATE_DT = 0.05  # s between live re-casts (rays follow the camera)
# Tilt 부채꼴 시각화. 물체의 로컬 프레임에 그린다(viewpoint 점들과 같은 자리) — 그러면
# 기즈모로 물체를 옮겨도 USD 가 알아서 따라오고, robot/world 프레임 변환이 아예 필요 없다.
TILT_FAN_SCOPE_NAME = "TiltFan"
TILT_FAN_ARC_WIDTH_M = 0.0025
TILT_FAN_WAYPOINT_WIDTH_M = 0.005
TILT_FAN_RAY_WIDTH_M = 0.0010
TILT_FAN_CENTER_WIDTH_M = 0.014
# 시선을 waypoint 마다 그리면 부채꼴이 뭉개진다 — leg 당 이만큼만, 최대각은 반드시 포함.
TILT_FAN_RAYS_PER_LEG = 7
# leg 4개를 색으로 구분한다. 기존 씬 색과 뜻이 겹치지 않게 골랐다(viewpoint=cyan,
# FOV=주황/노랑, range=초록, hit=빨강).
TILT_LEG_COLORS = {
    "up": (1.00, 0.85, 0.10),
    "down": (0.60, 0.40, 1.00),
    "left": (0.20, 0.70, 1.00),
    "right": (1.00, 0.35, 0.60),
}
TILT_CENTER_COLOR = (1.00, 1.00, 1.00)

# 충돌 스피어 시각화에서 주황으로 칠할 링크(그 외는 초록). ur20_with_camera.yml 이
# 스피어를 가진 링크만 의미가 있다 — 지금은 camera_link 하나다.
CAMERA_COLLISION_LINKS = {
    "camera_link",
}

# Execute 패널의 HOME 이동. 각 leg 는 두 버튼이다: Plan 이 현재 자세 → 목표를 plan_move.py
# 로 계획해 고스트에 올리고, Move 가 그 계획을 실행한다. 계획 없이는 움직이지 않는다.
HOME_TRANSITIONS = {
    "approach": {"goal": "scan start", "plan": "Plan to Start", "move": "Move to Start"},
    "return": {"goal": "HOME", "plan": "Plan to HOME", "move": "Move to HOME"},
}

# Move 가 실행 직전에 "계획이 아직 유효한가" 를 재확인할 때 쓰는 허용 오차.
# 관절 오차를 실행기의 1e-4 rad(무이동 판정)로 잡으면 sim articulation 의 정착 오차나
# 실로봇 엔코더 노이즈에도 걸린다. 0.5° 면 실행기가 덧붙이는 직선이 최소 램프(0.5 s)
# 안에 묻혀 무해하다 — _pending_move_ready 주석 참고.
MOVE_PLAN_STALE_TOL_RAD = np.deg2rad(0.5)
MOVE_PLAN_OBJ_POS_TOL_M = 1e-3
MOVE_PLAN_OBJ_QUAT_TOL = 1e-3

# waypoint_kind 라벨 색 (omni.ui 0xAABBGGRR). Tilt 패널의 중심 행 라벨에 쓴다 —
# 어떤 종류의 점을 중심으로 고르는지가 한눈에 보여야 한다.
WAYPOINT_KIND_COLOR = {
    "viewpoint": 0xFF66DD66,      # green  - 검사 자세 그 자체
    "interpolated": 0xFF999999,   # grey   - 선형 보간으로 생긴 점
    "planned": 0xFFEEAA55,        # blue   - 모션 플래너가 만든 점
}
WAYPOINT_KIND_COLOR_UNKNOWN = 0xFF8888CC   # 라벨 없는 옛 CSV / 읽기 실패



CSV_PATH_RE = re.compile(r"CSV saved to (\S+)")
IK_H5_PATH_RE = re.compile(r"IK_SOLUTIONS_H5 (\S+)")      # check_ik.py 가 저장 경로를 찍는 줄
