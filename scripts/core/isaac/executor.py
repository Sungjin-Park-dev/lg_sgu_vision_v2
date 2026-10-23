"""IsaacArticulationExecutor — ROS 없이 Isaac 안의 실제 articulation 을 CSV 궤적으로 직접 구동한다.

(예전 apps/isaac_pipeline.py 의 블록을 옮긴 것.)
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from common.trajectory_csv import load_trajectory_csv


class IsaacArticulationExecutor:
    """Apply CSV joint targets directly to Isaac's UR20 articulation each frame."""

    APPROACH_MAX_JOINT_VEL_RAD_S = 0.5
    MIN_APPROACH_TIME_S = 0.5

    def __init__(self, articulation_root: str, joint_names: list[str],
                 log: Callable[[str], None]):
        self._articulation_root = articulation_root
        self._joint_names = joint_names
        self._log = log
        self._articulation = None
        self._controller = None
        self._indices = None
        self._positions = np.zeros((0, len(joint_names)), dtype=np.float64)
        self._times = np.zeros(0, dtype=np.float64)
        self._elapsed = 0.0
        self._running = False
        self._on_done: Optional[Callable[[int], None]] = None

    @property
    def running(self) -> bool:
        return self._running

    def _initialize(self):
        from isaacsim.core.prims import SingleArticulation

        # Rebind on every execution because Stop/Play can recreate the physics view.
        art = SingleArticulation(prim_path=self._articulation_root)
        art.initialize()
        indices = np.array(
            [art.get_dof_index(name) for name in self._joint_names], dtype=np.int32,
        )
        if np.any(indices < 0):
            raise RuntimeError(f"UR20 joint lookup failed: {indices.tolist()}")
        self._articulation = art
        self._controller = art.get_articulation_controller()
        self._indices = indices

    def start(self, csv_path: str, on_done: Optional[Callable[[int], None]] = None) -> bool:
        try:
            solutions, csv_times = load_trajectory_csv(csv_path)
            current = self.current_joints()

            relative_times = csv_times - csv_times[0]
            start_diff = float(np.max(np.abs(solutions[0] - current)))
            if start_diff > 1e-4:
                approach_time = max(
                    start_diff / self.APPROACH_MAX_JOINT_VEL_RAD_S,
                    self.MIN_APPROACH_TIME_S,
                )
                self._positions = np.vstack([current, solutions])
                self._times = np.concatenate([[0.0], approach_time + relative_times])
            else:
                self._positions = solutions
                self._times = relative_times

            self._elapsed = 0.0
            self._running = True
            self._on_done = on_done
            self._apply_target(self._positions[0])
            self._log(
                f"[execute] Isaac in-process trajectory: {len(solutions)} CSV waypoints, "
                f"duration={self._times[-1]:.2f}s"
            )
            return True
        except Exception as exc:  # noqa: BLE001 — report runtime/Isaac API failures in UI
            self._log(f"[execute] Isaac articulation start failed: {exc}")
            self._running = False
            self._on_done = None
            return False

    def _apply_target(self, q: np.ndarray):
        from isaacsim.core.utils.types import ArticulationAction

        self._controller.apply_action(ArticulationAction(
            joint_positions=np.asarray(q, dtype=np.float64),
            joint_indices=self._indices,
        ))

    def current_joints(self) -> np.ndarray:
        """UR20 의 현재 관절값 (rad).

        **두 run-mode 모두 여기서 읽는다.** sim 은 Isaac 이 곧 로봇이고, real 은
        /RealRobotGraph 가 실로봇 /joint_states 를 이 articulation 으로 미러링한다
        (apply_mode 참고) — 그래서 별도 ROS 구독 없이 실제 자세를 얻는다.
        """
        self._initialize()
        q = np.asarray(
            self._articulation.get_joint_positions(joint_indices=self._indices),
            dtype=np.float64,
        )
        if q.shape != (len(self._joint_names),) or not np.all(np.isfinite(q)):
            raise RuntimeError(f"invalid current UR20 joint state: {q}")
        return q

    def step(self, dt: float):
        if not self._running:
            return
        self._elapsed = min(self._elapsed + max(float(dt), 0.0), float(self._times[-1]))
        q = np.array([
            np.interp(self._elapsed, self._times, self._positions[:, j])
            for j in range(self._positions.shape[1])
        ], dtype=np.float64)
        self._apply_target(q)
        if self._elapsed >= float(self._times[-1]):
            self._running = False
            callback, self._on_done = self._on_done, None
            self._log("[execute] Isaac UR20 trajectory complete")
            if callback is not None:
                callback(0)

    def cancel(self):
        if not self._running:
            return
        self._running = False
        self._on_done = None
        self._log("[execute] Isaac trajectory cancelled; holding last target")

    def hold(self, q: np.ndarray):
        """PD 목표를 q 로 다시 쓴다(텔레포트 없음). 그래프가 관절을 놓는 순간 드라이브에
        남아 있던 목표가 무엇이든 제자리(q = 방금 읽은 현재 자세)를 지키게 한다."""
        if self._running:
            return
        try:
            if self._controller is None:
                self._initialize()
            self._apply_target(np.asarray(q, dtype=np.float64))
        except Exception as exc:  # noqa: BLE001 — 방어용이라 실패가 전환을 막으면 안 된다
            self._log(f"[execute] hold failed: {exc}")
