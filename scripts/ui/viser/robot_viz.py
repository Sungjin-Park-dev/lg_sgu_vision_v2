"""RobotViz — cuRobo 충돌 STL 을 yourdfpy FK 로 구동해 viser 에 그리는 UR20.

좌표계: 전부 robot base_link 프레임(미터). 로봇 base = viser 원점(Isaac 의 0.805 m mount
height 는 적용하지 않는다 — cuRobo IK/충돌이 base_link 프레임이기 때문).

로봇 메쉬: cuRobo 가 충돌검사에 쓰는 collision STL 을 yourdfpy 로 직접 FK 구동해 렌더한다
(visual .dae 는 pycollada 미설치 환경에서 못 읽으므로 사용 안 함). cuRobo·torch 는 안 쓴다 —
IK 는 core/trajectory/ik_backend.py 가 한다(예전 core/trajectory/live_ik.py 의 viser 부분).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import viser
import yourdfpy

from common import config
from common.math_utils import wxyz_from_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[3]
COLOR_ROBOT_FREE = (170, 174, 184)
COLOR_ROBOT_COLLIDE = (224, 96, 88)

# ── 로봇 메쉬 경로 해석 (package:// → 실제 STL/OBJ) ─────────────────────────────
# 레포의 workcell/robot/ 이 ur_description 의 meshes/ 레이아웃을 그대로 미러링하므로
# (ur20/collision/*.stl, ur20/visual/*.dae, camera/camera_body.obj), package:// URI 를
# 여기로 직접 매핑한다. ~/.cache/robot_descriptions 같은 외부 캐시를 보지 않는다 —
# 캐시는 머신마다 있고 없고가 갈리는데(컨테이너에는 홈 디렉토리가 마운트되지 않는다),
# 레포 사본은 git 으로 코드와 함께 버전이 고정된다.
MESH_ROOT = PROJECT_ROOT / "workcell" / "robot"


def _make_package_handler():
    """yourdfpy filename_handler: package://ur_description/meshes/<X> → workcell/robot/<X>.

    (yourdfpy 는 핸들러를 handler(fname=...) 로 호출하므로 인자 이름이 반드시 `fname`
    이어야 한다.)
    """

    def handler(fname):
        if fname.startswith("package://"):
            # ur_description/meshes/ur20/collision/base.stl → ur20/collision/base.stl
            rel = fname[len("package://"):].split("/meshes/", 1)[-1]
            return str(MESH_ROOT / rel)
        return fname

    return handler


class RobotViz:
    """collision STL 을 yourdfpy FK 로 구동해 viser 에 렌더하는 로봇 비주얼.

    viser scene-graph 이름 계층에 의존하지 않고, 매 config 마다 각 geom 의 base_link
    기준 절대 변환을 직접 setattr 한다(flat). 색 변경 시에만 메쉬를 재추가한다.
    """

    def __init__(self, server: viser.ViserServer, urdf_path: str, root: str = "/robot"):
        handler = _make_package_handler()
        self.urdf = yourdfpy.URDF.load(
            urdf_path, filename_handler=handler,
            load_meshes=False, build_scene_graph=True,
            load_collision_meshes=True, build_collision_scene_graph=True,
        )
        self.cs = self.urdf.collision_scene
        self.server = server
        self.root = root
        self.color = COLOR_ROBOT_FREE
        self._geom = {
            name: (np.asarray(m.vertices), np.asarray(m.faces))
            for name, m in self.cs.geometry.items()
        }
        self.handles: dict[str, object] = {}
        self._last_q = np.asarray(config.ROBOT_START_STATE, dtype=float)
        self._add(self.color)
        self.set_config(self._last_q)

    def _add(self, color):
        for name, (v, f) in self._geom.items():
            self.handles[name] = self.server.scene.add_mesh_simple(
                f"{self.root}/{name}", v, f, color=color,
                side="double", flat_shading=True,
            )

    def set_color(self, color):
        if tuple(color) == tuple(self.color):
            return
        self.color = tuple(color)
        for h in self.handles.values():
            h.remove()
        self.handles = {}
        self._add(self.color)
        self.set_config(self._last_q)

    def set_config(self, q):
        self._last_q = np.asarray(q, dtype=float)
        self.urdf.update_cfg(self._last_q)
        for name, h in self.handles.items():
            T = self.cs.graph.get(name)[0]
            h.position = T[:3, 3]
            h.wxyz = wxyz_from_matrix(T[:3, :3])

    def camera_optical_pose(self, q) -> np.ndarray:
        """주어진 config 에서 camera_optical_frame 의 base_link 기준 4x4 변환."""
        self.urdf.update_cfg(np.asarray(q, dtype=float))
        T = self.urdf.get_transform("camera_optical_frame", "base_link")
        self.urdf.update_cfg(self._last_q)          # 복원
        return np.asarray(T)
