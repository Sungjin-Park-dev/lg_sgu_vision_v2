"""Execute 패널 — CSV 궤적을 로봇에서 실행한다(sim: Isaac articulation 직접 / real: publish.py → ROS2 action).

CSV 칸(csv_path_model)은 Preview 와 공유한다 — "지금 재생·실행할 것" 하나. Move 패널(Plan/Move to
Start·HOME)이 이 폴더 안에 중첩된다(move.build()). Execute Scan 은 로봇이 CSV 첫 행에 서 있을 때만
눌린다(scan_start_ready) — 두 실행기 모두 현재 자세→첫 행을 계획되지 않은 직선으로 메우므로.
러너(pub_runner·ctrl_runner)와 executor 는 창이 든다(Move·Scan 도 본다).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from common.config import PROJECT_ROOT
from common.trajectory_csv import load_trajectory_csv
from ui.isaac.constants import (
    INSPECTION_CONTROLLER, MOVE_PLAN_STALE_TOL_RAD,
)


class ExecutePanel:
    def __init__(self, window):
        self.w = window
        self.btn_execute = None
        self.ready_label = None
        self.btn_cancel = None
        self.hint_label = None
        # (csv 경로, mtime_ns, 첫 행) — 매 프레임 CSV 를 다시 읽지 않기 위한 캐시.
        self._first_row_cache: tuple = ("", 0, None)

    def build(self):
        ui = self.w.ui
        frame = ui.CollapsableFrame("Execute Trajectory", height=0)
        self.w.inspection_frames.append(frame)
        with frame:
            with ui.VStack(spacing=4):
                # self.hint_label = ui.Label(self.hint_text(),
                #                                      height=28, word_wrap=True)
                with ui.HStack(height=22, spacing=6):
                    ui.Label("CSV path", width=80)
                    self.w.lock(ui.StringField(model=self.w.csv_path_model))
                    self.w.lock(ui.Button("Browse...", width=80, clicked_fn=self.w.preview.on_browse_csv))
                # 실 카메라(InspectionCamera, ROS render product) 시각화. 스펙은 공유.
                self.w.camera.build_view_ui("execute")
                self.w.move.build()
                with ui.HStack(height=28, spacing=6):
                    self.ready_label = ui.Label("", width=300)
                    self.btn_execute = self.w.lock(ui.Button(
                        "Execute Scan", clicked_fn=self.on_execute))
                    self.btn_cancel = self.w.lock(ui.Button(
                        "Cancel", clicked_fn=self.on_cancel))

    def scan_start_ready(self) -> tuple[bool, str]:
        """(실행 가능한가, 이유) — 현재 자세가 Execute 대상 CSV 첫 행과 같은가.

        같지 않으면 실행기가 그 사이를 **계획되지 않은 직선**으로 메운다. 2π 등가만큼
        떨어져 있어도 값으로는 멀기 때문에 한 바퀴 도는 일이 실제로 생겼다. 매 프레임
        불리므로 CSV 는 mtime 이 바뀔 때만 다시 읽는다.
        """
        csv = self.w.csv_path_model.get_value_as_string().strip()
        if not csv or not Path(csv).exists():
            return False, "no CSV selected"
        try:
            stamp = Path(csv).stat().st_mtime_ns
            if self._first_row_cache[:2] != (csv, stamp):
                solutions, _times = load_trajectory_csv(csv)
                self._first_row_cache = (
                    csv, stamp, np.asarray(solutions[0], dtype=np.float64))
            first = self._first_row_cache[2]
            current = self.w.executor.current_joints()
        except Exception as exc:  # noqa: BLE001 — 로봇/CSV 미준비
            return False, f"cannot check the start pose: {exc}"
        gap = float(np.max(np.abs(current - first)))
        if gap <= MOVE_PLAN_STALE_TOL_RAD:
            return True, "at the scan start"
        return False, (f"robot is {np.rad2deg(gap):.1f} deg from the scan start "
                       f"- use Plan/Move to Start first")

    def hint_text(self) -> str:
        if self.w.mode == "real":
            return "* REAL mode - executes the CSV on the live robot."
        return "* SIM mode - executes the CSV on the Isaac UR20 articulation."

    def sync_button(self):
        """Execute Scan 버튼 — 창의 sync_mode_ui 가 0.25 s 마다 부른다."""
        if self.btn_execute is not None:
            # Execute works in both sim (→ Isaac) and real (→ real robot); it is
            # available in Inspection pipeline mode (locked in MoveIt mode).
            # 이름에 run-mode 를 넣지 않는다 — 이 패널의 다른 버튼들과 같은 규칙이다
            # (아래 주석). 어디로 나가는지는 Run Mode 콤보와 "[execute] target=..." 로그가 말한다.
            self.btn_execute.text = "Execute Scan"
            # 로봇이 CSV 첫 행에 서 있지 않으면 **누르지 못하게 한다.** 두 실행기 모두
            # 현재 자세 → 첫 행 사이를 계획되지 않은 직선으로 메우므로(실행기 start()의
            # start_diff 분기), 그대로 실행하면 미리 본 적 없는 길을 간다 — 2π 만큼
            # 떨어져 있으면 한 바퀴를 돈다. Move 버튼의 move.pending 검증과 같은 취지다.
            ready, why = self.scan_start_ready()
            self.btn_execute.enabled = (
                self.w.pipeline_mode == "inspection"
                and not self.w.pub_runner.running and not self.w.executor.running
                and not self.w.scan.running and ready
            )
            # 이 Isaac 테마는 .enabled=False 만으로 회색이 되지 않는다(_set_inspection_ui_enabled
            # 가 같은 이유로 스타일을 따로 준다). 눌리지 않는데 멀쩡해 보이면 착각한다.
            self.btn_execute.style = ({} if self.btn_execute.enabled
                                       else self.w.DIM_WIDGET_STYLE)
            if self.ready_label is not None:
                self.ready_label.text = why
                self.ready_label.style = {
                    "color": 0xFF33CC33 if ready else 0xFFCC7722}

    def on_execute(self):
        # Execute drives the CURRENT robot: SIM applies in-process articulation
        # targets without ROS; REAL sends FollowJointTrajectory through ROS2.
        if self.w.pub_runner.running or self.w.executor.running:
            self.w.log("[execute] already running")
            return
        csv = self.w.csv_path_model.get_value_as_string().strip()
        if not csv or not Path(csv).exists():
            self.w.log(f"[execute] CSV not found: {csv!r}")
            return

        # Execution always drives the real Isaac articulation (or the real robot
        # mirrored into Isaac), never the preview ghost. Hide the ghost even when
        # preview is paused so two robot poses cannot overlap in the viewport.
        if self.w.player.loaded:
            self.w.player.stop()

        # 스캔을 실행하면 로봇은 확실히 계획의 시작점을 떠난다 — 대기 중이던 이동 계획을
        # 지금 버려서 Move 버튼이 곧바로 회색이 되게 한다. (판단의 진실원은 여전히
        # move._pending_ready 다. 이건 눌러봐야 거절당하는 것을 미리 보여줄 뿐이다.)
        self.w.move.pending = None

        self.w.set_busy(self.btn_cancel)

        def on_done(rc: int):
            self.w.log(f"[execute] exit code = {rc}")
            self.w.clear_busy()

        if not self.start_csv_execution(csv, tag="execute", on_done=on_done):
            self.w.clear_busy()

    def start_csv_execution(self, csv: str, *, tag: str,
                             on_done: Callable[[int], None]) -> bool:
        """CSV 하나를 현재 대상 로봇에서 실행한다.

        sim → in-process articulation, real → publish.py 를 통한 FollowJointTrajectory.
        Execute 버튼과 HOME 이동이 공유하므로 `publish.py --csv` 셸 문자열과
        컨트롤러 활성화가 한 곳에만 존재한다.

        Returns: 시작에 동기적으로 실패하면 False (그때 on_done 은 불리지 않는다).
        """
        if self.w.mode == "sim":
            return self.w.executor.start(csv, on_done=on_done)

        # REAL 은 ROS2 trajectory controller 경로. 어느 컨트롤러가 활성인지는 스택의
        # mode_gate 가 발행된 모드(real/inspection)를 보고 이미 맞춰 두었다.
        shell_cmd = (
            "source /opt/ros/jazzy/setup.bash && "
            f"exec {self.w.uv} run --no-sync scripts/core/trajectory/publish.py "
            f"--csv {csv!r} --target controller"
        )
        self.w.log(f"[{tag}] target=real robot")
        self.w.log(f"[{tag}] $ " + shell_cmd)
        self.w.pub_runner.start(["bash", "-c", shell_cmd], cwd=PROJECT_ROOT,
                               on_line=self.w.log, on_exit=on_done)
        return True

    def on_cancel(self):
        # HOME/틸트 진입 이동은 plan -> execute 2단계다. 계획 단계면 그 러너를 멈춘다 —
        # 사용자에게는 "지금 하고 있는 그 이동"을 멈추는 버튼 하나로 보여야 한다.
        if self.w.gen_runner.running:
            self.w.log("[execute] cancelling the motion plan...")
            self.w.gen_runner.terminate()
            return
        if self.w.executor.running:
            self.w.executor.cancel()
            self.w.clear_busy()
            return
        if self.w.pub_runner.running:
            self.w.log("[execute] terminating trajectory sender...")
            self.w.pub_runner.terminate()
        if self.w.mode == "sim":
            self.w.log("[execute] no Isaac trajectory is running")
            return
        # real: the controller already holds the whole trajectory goal and keeps
        # executing it, so terminating the publisher is not enough — cancel the goal.
        shell_cmd = (
            "source /opt/ros/jazzy/setup.bash && "
            f"timeout 3 ros2 service call /{INSPECTION_CONTROLLER}/follow_joint_trajectory"
            "/_action/cancel_goal action_msgs/srv/CancelGoal '{}'"
        )
        self.w.log(f"[execute] cancelling goals on {INSPECTION_CONTROLLER}")
        self.w.ctrl_runner.start(
            ["bash", "-c", shell_cmd], cwd=PROJECT_ROOT,
            on_line=self.w.log,
            on_exit=lambda rc: self.w.log(f"[execute] cancel exit={rc}"))

