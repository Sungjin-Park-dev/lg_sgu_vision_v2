"""IKBackend — object 마다 collision world + 영속 cuRobo IK 솔버를 들고 IK 대표해/충돌을 푼다.

plan_trajectory/GLNS 와 동일한 robot_cfg / collision world / wrist_3 잠금 / batch_collision_check
를 재사용하므로, 여기서 'collision-free 대표해 0개' 로 나오는 viewpoint 는 solve 가 drop 하는
것과 일치한다(cross-validation). headless — viser 는 ui/viser/robot_viz.py 가 맡는다
(예전 core/trajectory/live_ik.py 를 둘로 나눈 것).

좌표계: 전부 robot base_link 프레임(미터).
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import torch

from common import config
from core import trajectory as PT                               # (헤비: curobo import)
from curobo.types import Pose, GoalToolPose
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

# ── 상수 ────────────────────────────────────────────────────────────────────
NUM_SEEDS = 60                       # gizmo 실시간 응답 위해 파이프라인(100)보다 줄임
MAX_REP_SLIDER = NUM_SEEDS - 1       # 대표해 인덱스 슬라이더 상한(실제 K 로 clamp)


@contextlib.contextmanager
def _quiet():
    """cluster/solve 의 print 홍수를 콘솔에서 숨긴다."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


class IKBackend:
    """object 마다 collision world + 영속 IK 솔버를 들고 IK 대표해/충돌을 푼다."""

    def __init__(self, object_name: str):
        self.robot_cfg = PT.resolve_robot_config(config.DEFAULT_ROBOT_CONFIG)
        self.urdf_path = self.robot_cfg["robot_cfg"]["kinematics"]["urdf_path"]
        self._world_ctr = 0
        self.set_object(object_name)

    def _build_world(self):
        """build_collision_world + target mesh 이름을 매번 유니크하게.

        cuRobo 는 mesh 를 '이름'으로 전역 캐시한다("Mesh already in cache, reusing…"). 이름이
        같으면 pose/geometry 변경이 무시돼 물체를 옮겨도/물체를 바꿔도 옛 캐시를 재사용한다.
        → 빌드마다 이름에 카운터를 붙여 새 pose/geometry 로 강제 재로드.
        """
        self._world_ctr += 1
        with _quiet():
            world = PT.build_collision_world(self.object_name)
        for m in (world.mesh or []):
            m.name = f"{m.name}_{self._world_ctr}"
        return world

    def set_object(self, object_name: str):
        self.object_name = object_name
        with _quiet():
            self.world = self._build_world()
            cache = {
                "obb": max(1, len(self.world.cuboid)),
                "mesh": max(1, len(self.world.mesh)),
            }
            cfg = InverseKinematicsCfg.create(
                robot=self.robot_cfg, scene_model={}, self_collision_check=True,
                num_seeds=NUM_SEEDS, max_batch_size=1,
                use_cuda_graph=False, collision_cache=cache,
            )
            self.ik = InverseKinematics(cfg)
            self.ik.update_world(self.world)
            self.tool = self.ik.tool_frames[0]

    def rebuild_world(self):
        """충돌 월드만 현재 config.TARGET_OBJECT pose 로 재구성(솔버는 유지, update_world 만)."""
        with _quiet():
            self.world = self._build_world()
            self.ik.update_world(self.world)

    def solve_reps(self, position_xyz, quat_wxyz):
        """타겟 카메라 포즈 → (reps (K,6), colliding (K,) bool). plan_trajectory 와 동일 로직."""
        with _quiet():
            bp = torch.tensor(np.asarray(position_xyz, dtype=np.float32)[None],
                              device="cuda:0", dtype=torch.float32)
            bq = torch.tensor(np.asarray(quat_wxyz, dtype=np.float32)[None],
                              device="cuda:0", dtype=torch.float32)
            goal = Pose(position=bp, quaternion=bq)
            result = self.ik.solve_pose(
                GoalToolPose.from_poses({self.tool: goal}, num_goalset=1),
                return_seeds=NUM_SEEDS,
            )
            sol = result.js_solution.position.cpu().numpy()[0]       # (S, dof)
            if sol.shape[-1] != 6:
                sol = sol[..., :6]
            succ = result.success.cpu().numpy()[0]                   # (S,)
            sol = PT.normalize_joints(sol)

            reps_list = PT.cluster_ik_solutions(sol[None], succ[None])
            reps = reps_list[0]
            if len(reps) == 0:
                return np.empty((0, 6)), np.empty((0,), dtype=bool)
            reps = np.asarray(reps, dtype=np.float64)
            reps[:, -1] = config.ROBOT_START_STATE[-1]               # wrist_3 잠금 (pre-DP 동일)
            colliding, _ = PT.batch_collision_check(reps, self.robot_cfg, self.world)
        return reps, np.asarray(colliding, dtype=bool)
