#!/usr/bin/env python3
"""
Omni UI panel for the trajectory pipeline inside Isaac Sim.

Boots Isaac Sim through the shared ``core.isaac.scene`` runtime, then opens
an Omni UI window whose panels follow the order of the work:

    A) Load object (dropdown + native viewport gizmo move)
    A') Scan Object    — no-CAD reconstruction: ROI → plan (subprocess) → capture
                         (in-process, stepped from pump) → reconstruct (subprocess)
    B) Solve IK        — IK candidate options + [Check and Save IK]  (subprocess)
    C) Motion Speed    — the timing knobs baked into every generated CSV
    D) Generate Trajectory — scan (GLNS) and tilt motion              (subprocess)
    E) Ghost preview with Play/Pause/Stop/Slider            (in-process; sim, ROS-free)
    F) Execute trajectory on Isaac UR20 or real robot       (subprocess)

B is split out from D because it is a separate, reusable step: its output
(data/{object}/ik/{N}/<stamp>.h5) carries its options in attrs, and D reuses that
file only when the options still match. Speed sits between them because it
changes nothing about IK and everything about what D writes.

The pipeline scripts run as `uv run` subprocesses to keep Isaac Sim's bundled
Python isolated from cuRobo / rclpy. Stdout streams into a scrolling log.

Preview overlays a pre-built physics-free ghost UR20 with the camera attached
(built via scripts/setup/build_ghost_usd.py) at /World/UR20_preview and
poses each link by writing one xformOp per frame via FK. The real /World/UR20
articulation is never touched by preview.

Usage:
    uv run scripts/apps/isaac_pipeline.py --object sample
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Reuse the core Isaac scene loaders — same workcell, robot, camera.
from core.isaac import scene as urctl  # noqa: E402
from common import config as _cfg_module  # noqa: E402
from common import scene_config  # noqa: E402
from common.data_paths import discover_objects  # noqa: E402
from ui.runner import SubprocessRunner  # noqa: E402
from ui.isaac.constants import (  # noqa: E402
    GHOST_ROOT_PATH,
    GHOST_USD_NAME,
    _SCENE_PRIM_NAME_RE,
)
from ui.isaac.panels.camera import CameraPanel  # noqa: E402
from ui.isaac.panels.execute import ExecutePanel  # noqa: E402
from ui.isaac.panels.generate import GeneratePanel  # noqa: E402
from ui.isaac.panels.ik import IkPanel  # noqa: E402
from ui.isaac.panels.move import MovePanel  # noqa: E402
from ui.isaac.panels.object import ObjectPanel  # noqa: E402
from ui.isaac.panels.preview import PreviewPanel  # noqa: E402
from ui.isaac.panels.scan import ScanPanel  # noqa: E402
from ui.isaac.panels.speed import SpeedPanel  # noqa: E402
from ui.isaac.panels.tilt import TiltPanel  # noqa: E402

# 관절 이름·IK 상수·quaternion 유틸은 common 이 소유한다(numpy 만 — Isaac 번들 파이썬에서
# cuRobo 없이 import 된다). 예전에는 "settings.py 와 맞춰야 함" 복사본이 여기 있었다.
from common.robot import JOINT_NAMES  # noqa: E402

# Motion Speed 의 결합 모델은 common/speed_model.py 에 있다(앱과 settings.py 기본값이 공유).
# 배율 둘: 스캔 배율 → EE 선·각속도(보간 구간), 이동 배율 → 관절 속도·가속도 배율(플래닝
# 구간; MoveIt 과 같은 joint_limits.yaml, 같은 scaling factor 의미). 여기서는 값을 적지 않는다.

# UI 가 아닌 Isaac 런타임 조각은 core/isaac 이 든다(ghost·preview·executor·graph).
from core.isaac.executor import IsaacArticulationExecutor  # noqa: E402
from core.isaac.ghost import GhostJoint, spawn_preview_ghost  # noqa: E402
from core.isaac.graph import GraphTickSwitch, clear_artic_commands  # noqa: E402
from core.isaac.preview import PreviewPlayer  # noqa: E402


class PipelineWindow:
    """Four-panel Omni UI window: Load / Generate / Preview / Execute + Log."""

    LOG_MAX_LINES = 500
    # 로봇이 움직이면 Execute 게이트(첫 행 일치)와 Plan/Move 버튼도 따라 바뀌어야 한다 — 이 주기로 재검사(스로틀).
    EXECUTE_GATE_REFRESH_DT = 0.25

    def __init__(self, ghost_root_prim: str, base_link_path: str,
                 chain: "list[GhostJoint]", real_graph_path: str,
                 default_object: str, initial_mode: str = "sim",
                 sim_graph_path: str = "/SimRobotGraph",
                 initial_pipeline_mode: str = "inspection",
                 articulation_root: str = "",
                 scene: str = ""):
        import omni.ui as ui

        self._ui = ui
        self._mode = initial_mode  # "sim" (no live ROS) | "real" (ROS robot)
        # 활성 씬 이름 — 서브프로세스(check_ik/solve/plan_move)에 그대로 넘긴다.
        # 앱과 플래너가 다른 셀을 보면 조용히 틀린 궤적이 나온다.
        self._scene = scene or _cfg_module.ACTIVE_SCENE
        # Top-level mode: "inspection" (this whole UI) | "moveit" (MoveIt drives robot).
        self._pipeline_mode = initial_pipeline_mode
        self._log_lines: list[str] = []
        self._log_model = ui.SimpleStringModel("")
        self._csv_path_model = ui.SimpleStringModel("")
        self._h5_path_model = ui.SimpleStringModel("")
        # Tilt 패널 — 기준 궤적 칸·부채꼴·생성 버튼을 든다(Generate 패널 안에 그려진다).
        self.tilt = TiltPanel(self)
        self.generate = GeneratePanel(self)    # GLNS 생성 — IK 해 파일 칸을 든다

        # ONE editable camera spec (mm) shared by both inspection cameras. 프리뷰 고스트와
        # 실 로봇은 같은 물리 카메라의 두 표현이라, 스펙이 갈리면 프리뷰가 실제와 다른 화각을
        # 보여주는 거짓말이 된다. 편집하면 두 카메라의 USD intrinsic 에 같이 적용되고,
        # 공유 default = 로드된 뷰포인트를 만들 때 쓴 카메라 스펙(초기값 + Reset 대상). config
        # 기본에서 시작해 Show Viewpoints 가 h5 스냅샷으로 갱신한다. UI 입력값 자체는 카메라별로
        # 분리(테스트용) — preview/execute 에 서로 다른 값을 넣을 수 있다.
        # _real_graph_path 는 카메라 패널의 렌더 해상도 적용이 쓰므로 패널보다 먼저 있어야 한다
        # (검사 카메라 렌더 프로덕트가 RealRobotGraph 안에 있다).
        self._real_graph_path = real_graph_path
        self.camera = CameraPanel(self)

        self._gen_runner = SubprocessRunner()
        self.ik = IkPanel(self)                # Solve IK — 자기 러너를 든다
        self.speed = SpeedPanel(self)          # Motion Speed — 생성기 셋이 cli_args() 를 붙인다
        self._pub_runner = SubprocessRunner()
        self._ctrl_runner = SubprocessRunner()   # Cancel 버튼의 goal 취소 (ros2 service call)
        # Viewpoint Studio(브라우저 앱)는 이 앱과 독립적인 별개 프로그램이다 — 스테이지도
        # 다른 러너도 건드리지 않고, 오래 살아 있는 서버라 작업 러너와 섞을 수 없다.
        self._studio_runner = SubprocessRunner()
        self._studio_status_label = None
        self._studio_port = 8080
        # 모드 발행기(mode_publisher.py) — 이 앱이 ROS 에 하는 유일한 일. 오래 사는 서브
        # 프로세스라 작업 러너와 섞지 않는다. 스택의 mode_gate 가 이 발행을 보고 집행한다.
        self._mode_pub_runner = SubprocessRunner()
        self._mode_pub_retry_at = 0.0
        self._mode_pub_warned = False
        # Keep GraphTickSwitch around for the publish path. Preview no
        # longer needs it (ghost is a separate prim tree, not the real UR20),
        # so we leave the graph untouched during preview — the user-confirmed
        # stable original idle behavior is preserved.
        self._real_graph = GraphTickSwitch(real_graph_path, self._append_log)
        # Separate switch for the MoveIt bridge graph (/isaac_joint_commands).
        # Only one of (_real_graph, _sim_graph) ticks at a time — see apply_mode.
        self._sim_graph = GraphTickSwitch(sim_graph_path, self._append_log)
        self._sim_graph_path = sim_graph_path
        self._articulation_root = articulation_root
        self._mode_applied: Optional[str] = None  # last run mode actually applied
        self._preview = PreviewPlayer(
            ghost_root_prim, base_link_path, chain, self._append_log,
        )
        self._sim_executor = IsaacArticulationExecutor(
            articulation_root, JOINT_NAMES, self._append_log,
        )
        self.move = MovePanel(self)            # Plan/Move to Start·HOME — 대기 중 계획(pending)을 든다

        self._uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
        if not Path(self._uv).exists() and shutil.which("uv") is None:
            self._append_log(f"[warn] uv binary not found on PATH; falling back to: {self._uv}")

        # Mutable field models (created in _build).
        self._fields: dict = {}
        self.execute = ExecutePanel(self)      # Execute Scan — 첫 행 게이트·실행기 호출
        # 장시간 작업이 도는 동안 유일하게 살아 있는 위젯(그 작업의 Cancel). None = 유휴.
        self._busy_cancel = None
        self.preview = PreviewPanel(self)      # 고스트 재생 바 — 엔진은 self._preview
        self._mode_combo = None
        self._mode_label: Optional["ui.Label"] = None
        self._pipeline_combo = None
        self._pipeline_label: Optional["ui.Label"] = None
        # Inspection widgets/frames locked (greyed) when pipeline mode = moveit.
        self._inspection_widgets: list = []
        self._inspection_frames: list = []
        # _set_busy 가 건너뛸 위젯(id). 러너·로봇·생성 입력을 건드리지 않는 순수 시각화는
        # 긴 작업 중에도 켜고 끌 수 있어야 한다 — 실행을 **보려고** 있는 물건이라
        # 하필 실행 중에 잠기면 쓸 자리가 없다. MoveIt 모드 잠금에서는 빠지지 않는다.
        self._busy_exempt_ids: set = set()

        self._window = ui.Window("Pipeline UI", width=520, height=820)
        self._default_object = default_object
        # Object currently loaded in the scene (gizmo target). Tracked so Generate
        # can validate the picked h5 against it and warn on mismatch.
        self._current_object = default_object
        self._objects = discover_objects(PROJECT_ROOT / "data")
        if default_object and default_object not in self._objects:
            self._objects.insert(0, default_object)
        if not self._objects:
            self._objects = [default_object or "sample"]
        self.object = ObjectPanel(self)       # 물체 로드·pose·ArUco·viewpoint 표시 (콤보 후보는 위 _objects)
        # Scan Object 패널 — 자기 러너·단계·세션을 들고 pump() 로 촬영을 민다.
        self.scan = ScanPanel(self)
        self._build()

        # Dock into the right-hand panel instead of floating as a standalone
        # window. deferred_dock_in waits until the target panel exists in the
        # layout, then tabs this window alongside it. CURRENT_WINDOW_IS_ACTIVE
        # brings the Pipeline UI tab to the front. "Property" is the standard
        # bottom-right panel in the Isaac Sim default layout; change the title
        # (e.g. "Stage") to dock elsewhere.
        try:
            self._window.deferred_dock_in(
                "Property", ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE
            )
        except Exception as e:  # noqa: BLE001 — docking is cosmetic, never fatal
            self._append_log(f"[ui] dock failed ({e}); window stays floating")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build(self):
        ui = self._ui
        with self._window.frame:
            with ui.ScrollingFrame(
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_ON,
            ):
                with ui.VStack(height=0, spacing=6):
                    self._build_panel_pipeline_mode()
                    self._build_panel_mode()
                    # 물체를 올리기 **전에** 오는 것: 이 앱의 입력인 viewpoint h5 를 만드는
                    # 도구다. 여기서 만들고 저장한 파일을 바로 아래 패널이 골라 쓴다.
                    self._build_panel_viewpoint_studio()
                    self.object.build()
                    # 도면 없는 물체의 입력(메시)을 만드는 곁가지 — 물체가 스테이지에 있어야 하고,
                    # 평소 흐름(IK→생성)을 밀어내지 않도록 기본 접힘이다.
                    self.scan.build()
                    # IK 는 궤적 생성과 다른 단계다 — 산출물(ik/{N}/*.h5)이 따로 남고
                    # 여러 번의 Generate 가 그걸 재사용한다. 그래서 패널도 따로 둔다.
                    self.ik.build()
                    # 생성기 셋(스캔/tilt/Plan to Start·HOME)이 공유하는 값이라 어느 한
                    # 생성기 밑에 넣을 수 없다. 무엇을 굽는지 정하는 값이므로 Generate 위다.
                    self.speed.build()
                    self.generate.build()
                    self.preview.build()
                    self.execute.build()
                    # 워크플로(물체→생성→프리뷰→실행) 뒤, 로그 바로 위. 셀을 실측에 맞출 때만
                    # 쓰는 도구라 기본 접힘으로 눈에 안 띄게 둔다.
                    self._build_panel_scene()
                    self._build_log()

    def _lock(self, widget):
        """Register an interactive widget so it greys out in MoveIt mode. Returns it."""
        self._inspection_widgets.append(widget)
        return widget

    def _lock_view_only(self, widget):
        """_lock 과 같되 **긴 작업 중에는 잠기지 않는다**(_set_busy 예외).

        시각화 토글 전용이다: 스테이지에 선을 긋고 지울 뿐이라 러너·로봇·생성 입력 중
        무엇도 건드리지 않는다. 잠글 이유가 없고, 오히려 실행 중에 가장 필요하다.
        MoveIt 모드 잠금에는 그대로 포함된다 — 거기서는 패널 프레임 자체가 꺼진다.
        """
        self._busy_exempt_ids.add(id(widget))
        return self._lock(widget)

    def _row(self, label: str, model, width: int = 180):
        ui = self._ui
        with ui.HStack(height=22, spacing=6):
            ui.Label(label, width=width)
            if isinstance(model, str):
                f = ui.StringField()
                f.model.set_value(model)
                return f.model
            elif isinstance(model, int):
                f = ui.IntField()
                f.model.set_value(model)
                return f.model
            elif isinstance(model, float):
                f = ui.FloatField()
                f.model.set_value(model)
                return f.model
            else:
                raise TypeError(type(model))

    def _checkbox_row(self, label: str, default: bool, width: int = 180):
        """라벨 + 실제 체크박스 한 줄. 모델을 반환한다(_get_field(key, bool)로 읽음)."""
        ui = self._ui
        with ui.HStack(height=22, spacing=6):
            ui.Label(label, width=width)
            cb = ui.CheckBox()
            cb.model.set_value(bool(default))
            return cb.model

    def _num_field(self, default, width: int = 70):
        """라벨 없는 좁은 숫자 입력 한 칸 (한 줄에 min/max/n 을 나란히 놓을 때). 모델 반환."""
        ui = self._ui
        f = ui.IntField(width=width) if isinstance(default, int) else ui.FloatField(width=width)
        f.model.set_value(default)
        self._lock(f)
        return f.model

    # ------------------------------------------------------------------
    # Pipeline mode panel (Inspection / MoveIt) — top-level selector
    # ------------------------------------------------------------------
    def _build_panel_pipeline_mode(self):
        ui = self._ui
        with ui.CollapsableFrame("Pipeline Mode", height=0, collapsed=False):
            with ui.VStack(spacing=4):
                with ui.HStack(height=26, spacing=8):
                    ui.Label("Pipeline", width=80)
                    idx = 1 if self._pipeline_mode == "moveit" else 0
                    self._pipeline_combo = ui.ComboBox(
                        idx, "Inspection", "MoveIt")
                    self._pipeline_combo.model.add_item_changed_fn(
                        self._on_pipeline_mode_changed)
                    self._pipeline_label = ui.Label(self._pipeline_text(), width=160)

    def _pipeline_text(self) -> str:
        if self._pipeline_mode == "moveit":
            return "MoveIt (Inspection locked)"
        return "Inspection"

    def _on_pipeline_mode_changed(self, *_):
        if self._pipeline_combo is None:
            return
        idx = self._pipeline_combo.model.get_item_value_model().get_value_as_int()
        self.apply_pipeline_mode("moveit" if idx == 1 else "inspection")

    def apply_pipeline_mode(self, mode: str):
        """Pipeline mode = 명령 주체. moveit → RViz 가 움직인다 / inspection → 이 앱이 움직인다.

        Run mode 와 함께 (run, pipeline) 한 쌍이 모드다. 모드가 바뀌면 하는 일은 두 가지뿐이고
        **네 조합 모두 같다**:
          1. Isaac 로봇 게이트 — /SimRobotGraph 의 관절 쓰는 노드 on/off (_apply_sim_graph_gates)
          2. 모드 발행         — /looksgood/mode (_publish_mode). 스택의 mode_gate 가 받아
                                 실로봇 쪽 컨트롤러 활성화와 Isaac 명령 릴레이를 집행한다.
        앱은 컨트롤러도 ROS 파라미터도 직접 건드리지 않는다.
        """
        self._pipeline_mode = mode
        self._set_inspection_ui_enabled(mode != "moveit")
        if mode == "inspection":
            self._sync_mode_ui()  # restore Execute-button state after unlock
        self._sync_pipeline_ui()

        hold_q = None
        if self._mode == "sim" and mode == "inspection":
            try:
                hold_q = self._sim_executor.current_joints()
            except Exception:  # noqa: BLE001 — 부팅 직후엔 아직 physics view 가 없다
                pass
        self._apply_sim_graph_gates()
        if hold_q is not None:
            # 관절 쓰는 노드를 끈 순간의 자세를 PD 목표로 다시 써 둔다 — 드라이브에 다른
            # 목표가 남아 있어도 제자리를 지킨다.
            self._sim_executor.hold(hold_q)
        self._publish_mode()
        self._append_log(
            f"[pipeline] -> {mode.upper()} :: "
            + ("MoveIt drives, Inspection locked" if mode == "moveit"
               else "Inspection drives, MoveIt blocked"))

    def _apply_sim_graph_gates(self):
        """/SimRobotGraph 의 노드 게이트 — 지금 (run mode, pipeline mode) 에서 정해진다.

            tick(구독)               항상 ON   ← 큐가 쌓이지 않게. 모드와 무관.
            ArticulationController  sim × moveit 일 때만  ← 관절에 쓰는 유일한 자리
            PublishJointState/Clock sim 일 때만           ← real 에서는 twin 루프를 먹이지 않는다

        run mode 와 pipeline mode 어느 쪽이 바뀌어도 이 한 함수가 다시 계산한다.
        """
        sim = self._mode == "sim"
        drive = sim and self._pipeline_mode == "moveit"
        self._sim_graph.set_active(True)
        self._sim_graph.set_node_disabled("ArticulationController", not drive)
        self._sim_graph.set_node_disabled("PublishJointState", not sim)
        self._sim_graph.set_node_disabled("PublishClock", not sim)

    # 모드 발행기 재시작 간격. ROS 환경이 없으면(순수 sim×inspection 작업) 매번 죽는데,
    # 그때마다 로그를 채우면 안 된다.
    MODE_PUB_RETRY_S = 15.0

    def _mode_string(self) -> str:
        return f"{self._mode}/{self._pipeline_mode}"

    def _publish_mode(self):
        """/looksgood/mode 에 지금 모드를 계속 발행하게 한다 — 이 앱이 ROS 에 하는 유일한 일.

        발행기(mode_publisher.py)는 오래 사는 서브프로세스다: 살아 있으면 stdin 에 한 줄,
        없으면 띄운다. 그것이 곧 "앱이 살아서 이 모드를 원한다" 는 신호라, 앱이 죽어 발행이
        멈추면 스택의 mode_gate 가 fail-safe(궤적 컨트롤러 전부 비활성)로 간다.
        """
        mode = self._mode_string()
        if self._mode_pub_runner.running and self._mode_pub_runner.write_line(mode):
            return
        shell = ("source /opt/ros/jazzy/setup.bash && "
                 f"exec python3 scripts/moveit/mode_publisher.py --mode {mode}")

        def on_line(line: str):
            self._mode_pub_warned = False
            self._append_log(f"[mode] {line}")

        def on_exit(rc: int):
            if not self._mode_pub_warned and not self._mode_pub_runner.cancelled:
                self._mode_pub_warned = True
                self._append_log(
                    f"[mode] publisher exited (rc={rc}) - no ROS env? MoveIt and the real "
                    f"robot stay blocked until it runs; retrying every "
                    f"{self.MODE_PUB_RETRY_S:.0f}s")

        self._mode_pub_retry_at = time.time() + self.MODE_PUB_RETRY_S
        self._mode_pub_runner.start(["bash", "-c", shell], cwd=PROJECT_ROOT,
                                    on_line=on_line, on_exit=on_exit, stdin=True)

    def _mode_pub_tick(self, dt: float):
        """발행기가 죽어 있으면 간격을 두고 다시 띄운다 — 스택이 나중에 떠도 모드는 계속 들려야 한다."""
        if self._mode_pub_runner.running or time.time() < self._mode_pub_retry_at:
            return
        self._publish_mode()




    # Style overrides toggled with the lock so panels also *look* disabled
    # (this Isaac theme doesn't auto-grey on .enabled=False).
    _DIM_WIDGET_STYLE = {"color": 0xFF666666}            # dim text/foreground
    _DIM_FRAME_STYLE = {"CollapsableFrame": {"color": 0xFF666666},
                        "Label": {"color": 0xFF666666}}

    def _set_inspection_ui_enabled(self, on: bool):
        """Grey out / re-enable every Inspection widget and panel frame.

        Sets .enabled (blocks input) AND a dimmed style (visual cue); clearing
        the style with {} reverts to the theme default when re-enabled.
        """
        w_style = {} if on else self._DIM_WIDGET_STYLE
        f_style = {} if on else self._DIM_FRAME_STYLE
        for w in self._inspection_widgets:
            try:
                w.enabled = on
                w.style = w_style
            except Exception:  # noqa: BLE001 — best-effort, never fatal
                pass
        for f in self._inspection_frames:
            try:
                f.enabled = on
                f.style = f_style
            except Exception:  # noqa: BLE001
                pass

    def _set_busy(self, cancel_button=None):
        """장시간 작업이 도는 동안 Inspection 위젯을 전부 잠그고 그 작업의 Cancel 하나만 남긴다.

        IK 체크 / 스캔·틸트 생성 / 이동 / 실행이 모두 같은 스테이지 상태(물체 pose, 선택한
        h5·CSV)와 같은 러너를 공유한다. 도중에 다른 버튼이 눌리면 입력이 바뀐 채로 결과가
        돌아오거나 러너가 갈아엎힌다 — 그래서 하나가 돌면 나머지는 전부 잠근다.

        프레임(_inspection_frames)은 건드리지 않는다: 컨테이너를 비활성화하면 살려둔 Cancel
        버튼까지 같이 죽을 수 있다. 잠금은 위젯 단위로만 한다.
        """
        self._busy_cancel = cancel_button
        for widget in self._inspection_widgets:
            keep = widget is cancel_button or id(widget) in self._busy_exempt_ids
            try:
                widget.enabled = keep
                widget.style = {} if keep else self._DIM_WIDGET_STYLE
            except Exception:  # noqa: BLE001 — best-effort, never fatal
                pass

    def _clear_busy(self):
        """작업이 끝났다 — Inspection UI 를 되살리고 모드별 상태를 다시 반영한다."""
        self._busy_cancel = None
        if self._pipeline_mode != "inspection":
            return          # MoveIt 락이 이긴다 — 그쪽이 계속 잠근 상태로 두어야 한다
        self._set_inspection_ui_enabled(True)
        self._sync_mode_ui()

    def _sync_pipeline_ui(self):
        if self._pipeline_label is not None:
            self._pipeline_label.text = self._pipeline_text()
            self._pipeline_label.style = {
                "color": 0xFF3399FF if self._pipeline_mode == "moveit" else 0xFFCCCCCC
            }

    # ------------------------------------------------------------------
    # Mode panel (sim / real) + helpers
    # ------------------------------------------------------------------
    def _build_panel_mode(self):
        ui = self._ui
        # Run mode (sim/real) is a TOP-LEVEL axis like Pipeline mode — it must stay
        # selectable in BOTH MoveIt and Inspection. So it is NOT added to the
        # Inspection lock lists (_inspection_frames/_lock).
        frame = ui.CollapsableFrame("Run Mode", height=0, collapsed=False)
        with frame:
            with ui.VStack(spacing=4):
                with ui.HStack(height=26, spacing=8):
                    ui.Label("Run mode", width=80)
                    idx = 0 if self._mode == "sim" else 1
                    self._mode_combo = ui.ComboBox(
                        idx, "Simulation (Isaac only)", "Real (ROS robot)")
                    self._mode_combo.model.add_item_changed_fn(self._on_mode_changed)
                    # self._mode_label = ui.Label(self._mode_text(), width=120)
                # ui.Label("sim = Isaac only, no ROS — A Load, B Generate, C Preview.  "
                #          "real = all of that + D Publish to the robot & mirror /joint_states "
                #          "(needs ur_robot_driver).",
                #          height=40, word_wrap=True)

    def _mode_text(self) -> str:
        return f"{self._mode.upper()}"

    def _on_mode_changed(self, *_):
        if self._mode_combo is None:
            return
        idx = self._mode_combo.model.get_item_value_model().get_value_as_int()
        self.apply_mode("sim" if idx == 0 else "real")

    def apply_mode(self, mode: str):
        """Run mode = 어느 로봇인가. sim → Isaac 이 로봇 / real → Isaac 은 실로봇의 거울.

          sim  → /SimRobotGraph 가 (moveit 이면) /isaac_joint_commands 로 Isaac 을 움직이고
                 /isaac_joint_states·/clock 을 낸다. /RealRobotGraph 거울은 OFF.
          real → /RealRobotGraph 가 실 /joint_states 로 Isaac 을 움직인다(거울).
                 /SimRobotGraph 는 구독만 하고 쓰지도 발행하지도 않는다.

        apply_pipeline_mode 와 같은 두 동작(Isaac 게이트 + 모드 발행)으로 끝난다. 실로봇 쪽
        (컨트롤러·릴레이)은 스택의 mode_gate 가 발행된 모드를 보고 집행한다.
        """
        self._mode = mode
        if mode == "sim":
            self._real_graph.set_active(False)      # /RealRobotGraph mirror off
            which = ("/SimRobotGraph drives (live /isaac_joint_commands)"
                     if self._pipeline_mode == "moveit"
                     else "in-process executor drives Isaac UR20 (ROS-free)")
        else:  # real
            clear_artic_commands(self._real_graph_path)
            self._real_graph.set_active(True)       # /RealRobotGraph mirror on
            which = "/RealRobotGraph mirrors real /joint_states (twin)"
        self._apply_sim_graph_gates()
        self._mode_applied = mode
        self._sync_mode_ui()
        self._publish_mode()
        self._append_log(f"[run-mode] -> {mode.upper()} :: {which}")


    def _sync_mode_ui(self):
        if self._mode_label is not None:
            self._mode_label.text = self._mode_text()
            self._mode_label.style = {
                "color": 0xFF33CC33 if self._mode == "real" else 0xFFFF6622
            }
        self.execute.sync_button()
        # Unified labels across sim/real (sim naming is the standard). "Move to Start" 는
        # 스캔·틸트 공용이다 — 두 궤적이 같은 CSV 칸을 쓰므로 하는 일이 정확히 같다.
        # _pub_runner 항이 빠져 있어 real 이동 중에 버튼이 되살아났다(기존 버그).
        # IK 러너·스캔도 같은 이유로 넣는다 — 빠져 있으면 0.25 s 마다 이 함수가 그 작업 도중에
        # Plan/Move 를 되살린다.
        idle = (
            self._pipeline_mode == "inspection" and not self._gen_runner.running
            and not self._sim_executor.running and not self._pub_runner.running
            and not self.ik.runner.running and not self.scan.running
        )
        self.move.sync_buttons(idle)

    def _build_panel_scene(self):
        """활성 셀(씬) 표시 + 뷰포트에서 잰 치수를 씬 YAML 조각으로 뽑는 보조 도구.

        일상 워크플로가 아니다 — 씬을 실측에 맞출 때만 쓴다. 그래서 워크플로 패널들 뒤,
        로그 바로 위에 **기본 접힘**으로 둔다.

        기즈모로 옮긴 결과는 YAML 에 적어야 계획에 반영된다(스테이지는 플래너의 진실원이
        아니다). 이 버튼은 그 숫자를 robot frame 으로 변환해 붙여넣기 좋게 찍어줄 뿐,
        파일은 쓰지 않는다.
        """
        ui = self._ui
        frame = ui.CollapsableFrame("Scene (obstacles)", height=0, collapsed=True)
        self._inspection_frames.append(frame)
        with frame:
            with ui.VStack(spacing=4):
                with ui.HStack(height=22, spacing=6):
                    ui.Label("Active scene", width=110)
                    ui.Label(f"{self._scene}  (workcell/scenes/{self._scene}.yaml)")
                with ui.HStack(height=28, spacing=6):
                    self._lock(ui.Button("Log Selected Prim as YAML",
                                         clicked_fn=self._on_log_selected_prim_yaml))

    def _on_log_selected_prim_yaml(self):
        """뷰포트에서 고른 prim 의 pose/치수를 씬 YAML 조각으로 로그에 찍는다(파일은 안 쓴다).

        파일을 쓰지 않는 이유: 씬 YAML 은 손으로 쓴 근거 주석을 달고 있어서 writer 가 그걸
        날린다. 실측값은 사람이 보고 넣는 게 맞다.
        """
        import omni.usd
        from pxr import Gf, Usd, UsdGeom

        try:
            selection = omni.usd.get_context().get_selection()
            paths = list(selection.get_selected_prim_paths())
        except Exception as exc:      # Kit 버전마다 selection API 가 다르다 — 죽지 않고 안내만
            self._append_log(f"[scene] selection API unavailable ({exc}) - check the Stage tree")
            return
        if not paths:
            self._append_log("[scene] select a prim in the viewport or Stage tree first.")
            return

        stage = omni.usd.get_context().get_stage()
        # BBoxCache 는 참조된 USD(테이블 등) 같은 임의 prim 에도 동작한다. Xformable 의
        # 행렬에서 ExtractRotationQuat 를 쓰면 스케일이 섞인 행렬에서 회전이 오염되므로
        # 쓰지 않는다 — 여기서는 bbox 행렬의 basis 행을 정규화해 회전과 크기를 분리한다.
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                  [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                                  useExtentsHint=True)
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                self._append_log(f"[scene] {path}: not a valid prim")
                continue
            bound = cache.ComputeWorldBound(prim)
            rng = bound.GetRange()
            if rng.IsEmpty():
                self._append_log(f"[scene] {path}: no bbox (Xform-only prim?)")
                continue

            m = bound.GetMatrix()
            # bbox 행렬의 basis 행 노름 = 축별 스케일. 그걸 빼내야 (a) 치수가 실제 크기가 되고
            # (b) 남은 정규직교 행렬에서 회전을 깨끗하게 뽑을 수 있다.
            basis = [np.array([m[r][0], m[r][1], m[r][2]], dtype=float) for r in range(3)]
            scales = [float(np.linalg.norm(b)) or 1.0 for b in basis]
            dims = [float(s) * k for s, k in zip(rng.GetSize(), scales)]
            center_world = m.Transform(rng.GetMidpoint())
            position = [float(v) for v in center_world]   # world == base_link

            rot = Gf.Matrix4d()
            for r, (b, s) in enumerate(zip(basis, scales)):
                rot.SetRow3(r, Gf.Vec3d(*(b / s)))
            quat = rot.ExtractRotationQuat().GetNormalized()
            rotation = [float(quat.GetReal()), *(float(v) for v in quat.GetImaginary())]

            name = _SCENE_PRIM_NAME_RE.sub("_", prim.GetName()).strip("_").lower() or "obstacle"
            snippet = scene_config.obstacle_yaml_snippet(name, position, dims, rotation)
            if np.any(np.asarray(dims) <= 0.0):
                self._append_log(f"[scene] {path}: zero-sized - prim may have no geometry")
            if urctl._is_under_root(str(path), urctl.STAGE_PATH) or \
                    urctl._is_under_root(str(path), GHOST_ROOT_PATH):
                self._append_log(f"[scene] note: {path} is part of the robot, not an obstacle")
            self._append_log(
                f"[scene] {path} -> paste into obstacles: in workcell/scenes/{self._scene}.yaml\n"
                f"{snippet}")

    def _build_panel_viewpoint_studio(self):
        """Viewpoint Studio(브라우저 앱)를 여기서 띄운다 — 이 앱의 입력을 만드는 도구다.

        Inspection 잠금(_inspection_frames/_lock)에 넣지 않는다. 스테이지도 러너도 공유하지
        않는 **별개 프로그램**이라, 생성이 도는 중이든 MoveIt 모드든 막을 이유가 없다
        (Pipeline/Run Mode 콤보를 잠금 목록에 넣지 않는 것과 같은 이유다).

        브라우저는 열어 주지 않는다 — 컨테이너에 브라우저가 없다. 서버만 띄우고 주소를
        로그와 상태 줄에 찍는다. 컨테이너가 host 네트워크라 호스트에서 그대로 열린다.
        """
        ui = self._ui
        with ui.CollapsableFrame("Viewpoint Studio", height=0, collapsed=False):
            with ui.VStack(spacing=4):
                ui.Label(
                    "Creates the viewpoints .h5 this pipeline consumes. Opens a web app - "
                    "start it here, then open the address below in your browser.",
                    height=30, word_wrap=True)
                with ui.HStack(height=28, spacing=6):
                    ui.Label("port", width=40)
                    port_field = ui.IntField(width=70)
                    port_field.model.set_value(self._studio_port)
                    self._fields["studio_port"] = port_field.model
                    self._btn_studio = ui.Button(
                        "Open Viewpoint Studio", clicked_fn=self._on_open_viewpoint_studio)
                    ui.Button("Stop", width=70, clicked_fn=self._on_stop_viewpoint_studio)
                self._studio_status_label = ui.Label("", height=20)
                self._sync_studio_status()

    def _studio_url(self) -> str:
        return f"http://localhost:{max(1, int(self._get_field('studio_port', int)))}"

    def _sync_studio_status(self):
        """상태 줄 한 줄 — 지금 도는가, 돌면 어디로 접속하는가."""
        if self._studio_status_label is None:
            return
        if self._studio_runner.running:
            self._studio_status_label.text = f"running - open {self._studio_url()}"
            self._studio_status_label.style = {"color": 0xFF33CC33}
        else:
            self._studio_status_label.text = "not running"
            self._studio_status_label.style = self._DIM_WIDGET_STYLE

    def _on_open_viewpoint_studio(self):
        """Studio 를 띄운다. 이미 돌고 있으면 주소만 다시 알려준다(죽이지 않는다)."""
        if self._studio_runner.running:
            self._append_log(
                f"[studio] already running - open {self._studio_url()} in your browser.")
            self._sync_studio_status()
            return
        port = max(1, int(self._get_field("studio_port", int)))
        # 지금 물체·씬으로 연다 — Studio 의 Scan 패널이 이 앱에서 찍은 스캔을 바로 보이게.
        shell = (f"{self._uv} run scripts/apps/viewpoint_studio.py --port {port}"
                 f" --scene {self._scene!r}"
                 + (f" --object {self._current_object!r}" if self._current_object else ""))

        def on_exit(rc: int):
            self._append_log(
                "[studio] stopped." if self._studio_runner.cancelled
                else f"[studio] exited with code {rc}."
                     + ("  (port already in use? try another port.)" if rc != 0 else ""))
            self._sync_studio_status()

        self._append_log(f"[studio] $ {shell}")
        self._studio_runner.start(["bash", "-c", shell], cwd=PROJECT_ROOT,
                                  on_line=self._append_log, on_exit=on_exit)
        self._append_log(
            f"[studio] starting - it takes a few seconds, then open "
            f"http://localhost:{port} in your browser.")
        self._sync_studio_status()

    def _on_stop_viewpoint_studio(self):
        if not self._studio_runner.running:
            self._append_log("[studio] not running.")
            return
        self._studio_runner.terminate()
        self._append_log("[studio] stopping...")
        self._sync_studio_status()

    def _build_log(self):
        ui = self._ui
        with ui.CollapsableFrame("Log", height=0):
            with ui.ScrollingFrame(height=260,
                                    horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                                    vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_ON):
                ui.StringField(model=self._log_model, multiline=True, read_only=True)

    # ------------------------------------------------------------------
    # Log helpers
    # ------------------------------------------------------------------
    def _append_log(self, line: str):
        self._log_lines.append(line)
        if len(self._log_lines) > self.LOG_MAX_LINES:
            self._log_lines = self._log_lines[-self.LOG_MAX_LINES:]
        self._log_model.set_value("\n".join(self._log_lines))

    # ------------------------------------------------------------------
    # Generate panel callbacks
    # ------------------------------------------------------------------
    def _get_field(self, key, kind):
        m = self._fields[key]
        if kind is bool:
            return m.get_value_as_bool()
        if kind is str:
            return m.get_value_as_string()
        if kind is int:
            return m.get_value_as_int()
        if kind is float:
            return m.get_value_as_float()
        raise TypeError(kind)

    def _open_file_picker(self, title: str, model, item_label: str, ext: str, start_dir: str,
                          on_selected=None):
        """Open the Omni file picker filtered to `ext`, writing the pick into `model`.

        ``on_selected(full_path)`` 는 선택이 확정된 뒤에만 불린다 — 필드는 손으로도 편집할 수
        있어서 ``model.add_value_changed_fn`` 을 쓰면 타자 한 글자마다 불려버린다.
        """
        def _on_apply(filename: str, dirname: str):
            full = os.path.join(dirname, filename) if filename else dirname
            model.set_value(full)
            self._append_log(f"[browse] selected: {full}")
            if on_selected is not None:
                try:
                    on_selected(full)
                except Exception as e:  # noqa: BLE001 — 부가 동작이 선택을 막지 않게
                    self._append_log(f"[browse] post-select hook failed: {e}")
            try:
                dialog.hide()
            except Exception:
                pass

        def _on_cancel(*_):
            try:
                dialog.hide()
            except Exception:
                pass

        try:
            from omni.kit.window.filepicker import FilePickerDialog
        except ImportError as e:
            self._append_log(f"[browse] file picker unavailable: {e}")
            return

        try:
            dialog = FilePickerDialog(
                title,
                apply_button_label="Select",
                click_apply_handler=_on_apply,
                click_cancel_handler=_on_cancel,
                item_filter_options=[item_label, "All Files (*.*)"],
                item_filter_fn=lambda item: item.is_folder or item.path.endswith(ext),
                current_directory=start_dir,
            )
            dialog.show()
        except Exception as e:
            self._append_log(f"[browse] picker open failed: {e}")

    def _start_dir_for(self, model, *subdirs: str) -> str:
        """Sensible picker start dir: the model's current parent if valid, else
        the first existing of data/{object}/<subdirs...>, data/, PROJECT_ROOT."""
        current = model.get_value_as_string().strip()
        if current and Path(current).parent.is_dir():
            return str(Path(current).parent)
        obj = (self._current_object or "sample").strip() or "sample"
        candidates = [PROJECT_ROOT / "data" / obj / sd for sd in subdirs]
        candidates += [PROJECT_ROOT / "data", PROJECT_ROOT]
        return str(next((p for p in candidates if p.is_dir()), PROJECT_ROOT))

    def pump(self, dt: float):
        # 촬영 스텝은 러너 pump 보다 **먼저** 부른다. 계획 서브프로세스의 on_exit(러너 pump 안)가
        # 세션을 시작하므로, 순서가 반대면 시작 직후 렌더 없이 step 이 한 번 세어진다 — step 은
        # "렌더 한 번 뒤" 에만 불려야 한다(CaptureSession 의 계약).
        self.scan.pump()
        self._gen_runner.pump()
        self.ik.pump()
        self._pub_runner.pump()
        self._ctrl_runner.pump()
        self._studio_runner.pump()
        self._mode_pub_runner.pump()
        self._mode_pub_tick(dt)
        self._sim_executor.step(dt)
        self.camera.pump(dt, paused=self.scan.stage == "capture")
        # While anything long-running is going (execute / generate / IK check), lock
        # BOTH mode combos: switching pipeline mode would deactivate the inspection
        # controller and abort the trajectory, and switching run mode (sim/real) would
        # move the ground under a job that already picked its target.
        busy = (self._pub_runner.running or self._sim_executor.running
                or self._gen_runner.running or self.ik.runner.running
                or self.scan.running)
        if self._pipeline_combo is not None:
            self._pipeline_combo.enabled = not busy
        if self._mode_combo is not None:
            self._mode_combo.enabled = not busy
        # 로봇이 움직이면 Execute 게이트도 따라 바뀌어야 한다(스로틀).
        self._gate_accum = getattr(self, "_gate_accum", 0.0) + dt
        if self._gate_accum >= self.EXECUTE_GATE_REFRESH_DT:
            self._gate_accum = 0.0
            try:
                self._sync_mode_ui()
                # 같은 경로로 CSV 를 다시 구우면 모델 값이 안 바뀌어 콜백이 안 온다.
                # 여기서 mtime 만 확인한다(캐시가 맞으면 stat 한 번이 전부다).
                self.tilt.refresh_row_label()
            except Exception:  # noqa: BLE001 — UI 갱신이 루프를 죽이면 안 된다
                pass
        self.preview.step(dt)


# =============================================================================
# Main
# =============================================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Isaac Pipeline — 배치·IK·궤적 생성·preview·publish")
    parser.add_argument("--usd-path", type=Path, default=urctl.DEFAULT_USD,
                        help=f"Robot USD path (default: {urctl.DEFAULT_USD.relative_to(PROJECT_ROOT)})")
    parser.add_argument("--object", type=str, default=None,
                        help="Object name to load workcell (e.g. 'sample')")
    scene_config.add_cli_argument(parser)
    parser.add_argument("--mode", choices=["sim", "real"], default="sim",
                        help="sim = Isaac-only, no live ROS traffic (default); "
                             "real = mirror /joint_states + publish to the robot")
    parser.add_argument("--pipeline-mode", choices=["inspection", "moveit"],
                        default="inspection",
                        help="Top-level mode (isaac_pipeline.py only). "
                             "inspection = viewpoint/trajectory workflow (sim/real); "
                             "moveit = drive robot from MoveIt via /isaac_joint_commands. "
                             "")
    args, _ = parser.parse_known_args(argv)
    return args


def main():
    args = parse_args()
    if not args.usd_path.exists():
        sys.exit(f"Robot USD not found: {args.usd_path}")

    # 씬을 먼저 반영한다 — load_workcell 의 테이블 스케일과 장애물 스폰이 이 값을 읽는다.
    scene_config.apply_cli(args, _cfg_module)

    simulation_app = urctl.start_sim(headless=False)

    from isaacsim.core.api import SimulationContext
    simulation_context = SimulationContext(stage_units_in_meters=1.0)

    urctl.load_workcell(args.usd_path)
    simulation_app.update()
    urctl.load_target_object(args.object)
    simulation_app.update()

    articulation_root = urctl.find_articulation_root()
    simulation_app.update()
    inspection_cam = urctl.setup_inspection_camera()
    if inspection_cam is not None:
        simulation_app.update()

    real_graph_path = urctl.build_real_robot_graph(articulation_root, inspection_cam)
    simulation_app.update()

    # Separate MoveIt bridge graph (/isaac_joint_commands → robot, robot → /isaac_joint_states).
    # Gated independently from the inspection graph by the top-level pipeline mode.
    sim_graph_path = urctl.build_sim_robot_graph(articulation_root)
    simulation_app.update()

    # Physics-free ghost overlay for trajectory preview. Built once offline
    # by scripts/setup/build_ghost_usd.py — referencing it here
    # should add zero physics state and leave the real /World/UR20
    # articulation untouched.
    ghost_usd_path = args.usd_path.parent / GHOST_USD_NAME
    if not ghost_usd_path.exists():
        sys.exit(
            f"Ghost USD not found: {ghost_usd_path}\n"
            f"Build it first: uv run scripts/setup/build_ghost_usd.py"
        )
    base_link, chain = spawn_preview_ghost(
        usd_path=ghost_usd_path,
        ghost_root=GHOST_ROOT_PATH,
        position=np.zeros(3),          # world == base_link
        joint_order=JOINT_NAMES,
        log=print,
    )
    simulation_app.update()

    # Preview ghost gets its own viewport camera, named distinctly so it never
    # collides with the real robot's InspectionCamera (ROS render product binds
    # to that one). No render product / ROS publisher here — this is view-only,
    # and it follows the ghost's FK poses during playback.
    preview_cam = urctl.setup_inspection_camera(
        root_path=GHOST_ROOT_PATH, camera_name="InspectionCameraPreview",
    )
    if preview_cam is not None:
        simulation_app.update()

    window = PipelineWindow(
        ghost_root_prim=GHOST_ROOT_PATH,
        base_link_path=base_link,
        chain=chain,
        real_graph_path=real_graph_path,
        default_object=(args.object or "sample"),
        initial_mode=args.mode,
        sim_graph_path=sim_graph_path,
        initial_pipeline_mode=args.pipeline_mode,
        articulation_root=articulation_root,
        scene=_cfg_module.ACTIVE_SCENE,
    )

    simulation_context.initialize_physics()
    simulation_context.play()

    # Apply the initial mode now that the graph exists and playback has started:
    # default sim → graph tick OFF from frame 0 (no /joint_states, no publish).
    window.apply_mode(args.mode)
    # Then apply the top-level pipeline mode: inspection (default) leaves the
    # above in place + blocks MoveIt; moveit flips to the MoveIt graph and locks
    # the Inspection UI.
    window.apply_pipeline_mode(args.pipeline_mode)

    # Stand the robot at the configured start pose instead of the all-zero USD
    # default. Sim mode only — in real mode the action graph mirrors the live
    # /joint_states, which must win. One physics step first so the articulation
    # view is bound before set_start_pose initializes it.
    if args.mode == "sim":
        from common import config as _cfg
        simulation_context.step(render=False)
        try:
            urctl.set_start_pose(articulation_root, JOINT_NAMES, _cfg.ROBOT_START_STATE)
            window._append_log(
                "[start-pose] robot set to ROBOT_START_STATE "
                f"{np.rad2deg(_cfg.ROBOT_START_STATE).round(1).tolist()} deg")
        except Exception as e:  # noqa: BLE001 — pose is cosmetic, never fatal
            window._append_log(
                f"[start-pose] failed ({e}); robot stays at USD default")

    # Stop/Play handling: on each transition clear both graphs' ArticulationController
    # commands (so a stale retained command isn't re-applied → no snap), and on Play
    # restore the configured start pose (Isaac resets the articulation to its USD
    # default = zeros on Stop; we want it back at ROBOT_START_STATE, like boot).
    # With the relay no longer holding an idle setpoint, set_start_pose sticks.
    from common import config as _cfg

    last_t = None
    import time as _time
    was_playing = simulation_context.is_playing()
    restore_pending = False  # restore start pose after Play (once a step has run)
    while simulation_app.is_running():
        now = _time.time()
        dt = 0.0 if last_t is None else (now - last_t)
        last_t = now
        is_playing = simulation_context.is_playing()
        if is_playing != was_playing:
            # Clear stale commands before the next step so they aren't re-applied.
            clear_artic_commands(real_graph_path, sim_graph_path)
            if is_playing:
                # Restore start pose only in sim (Isaac is the robot). In real mode
                # the /RealRobotGraph mirror re-drives Isaac from the live /joint_states,
                # so forcing a start pose would just fight the twin.
                restore_pending = (window._mode == "sim")
                window._append_log(
                    "[playback] resumed; cleared commands"
                    + ("; restoring start pose." if restore_pending else " (real: twin mirrors robot)."))
            else:
                window._append_log("[playback] paused/stopped; cleared command inputs.")
        was_playing = is_playing
        window.pump(dt)
        simulation_context.step(render=True)
        # After a step has bound the physics view, restore the configured start pose
        # (Isaac reset the robot to USD default on Stop). Retry until it succeeds.
        if restore_pending and is_playing:
            try:
                urctl.set_start_pose(articulation_root, JOINT_NAMES, _cfg.ROBOT_START_STATE)
                restore_pending = False
                window._append_log(
                    "[playback] start pose restored "
                    f"{np.rad2deg(_cfg.ROBOT_START_STATE).round(1).tolist()} deg.")
            except Exception:  # noqa: BLE001 — not ready yet; retry next frame
                pass

    # Studio 는 자기 프로세스 그룹으로 떠 있어서 앱이 닫혀도 살아남는다 — 포트를 물고
    # 남으면 다음 실행이 조용히 실패한다.
    if window._studio_runner.running:
        window._studio_runner.terminate()
    # 발행이 멈추면 스택의 mode_gate 가 timeout 뒤 궤적 컨트롤러를 전부 내린다(fail-safe).
    if window._mode_pub_runner.running:
        window._mode_pub_runner.terminate()
    simulation_context.stop()
    simulation_app.close()


if __name__ == "__main__":
    main()
