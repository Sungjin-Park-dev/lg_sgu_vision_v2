"""Tilt 패널 — 스캔과 나란한 두 번째 궤적 생성기. viewpoint 하나를 표면점 중심으로 공전한다
(center→up→center→down→center→left→center→right→center).

입력(물체 pose, viewpoints h5)과 산출물이 놓이는 자리가 스캔과 같아서 Generate 패널 **안**에 산다 —
build() 는 그 VStack 안에서 불린다. 재생/실행은 공용 Preview/Execute. 생성은 창의 _gen_runner 를 쓰므로
Generate 와 동시에 돌 수 없고, Cancel 버튼(_on_cancel_generate)이 그대로 듣는다.

기준 궤적 칸(base_csv_model)은 Preview/Execute 의 CSV 칸과 일부러 따로 둔다: 그 칸은 "지금 재생·실행할
것", 여기는 "어느 궤적의 몇 번째 행을 중심으로 삼을 것인가" 다. 하나로 묶으면 tilt 를 한 번 만드는 순간 그
칸이 방금 만든 tilt CSV 로 바뀌어 다음 tilt 의 기준이 스캔이 아니라 직전 tilt 가 돼버린다.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from core.isaac.ghost import np_from_pos_quat
from ui.isaac.constants import (
    CSV_PATH_RE, TARGET_OBJECT_PRIM, TILT_CENTER_COLOR, TILT_FAN_ARC_WIDTH_M, TILT_FAN_CENTER_WIDTH_M, TILT_FAN_RAYS_PER_LEG, TILT_FAN_RAY_WIDTH_M, TILT_FAN_SCOPE_NAME, TILT_FAN_WAYPOINT_WIDTH_M, TILT_LEG_COLORS, WAYPOINT_KIND_COLOR, WAYPOINT_KIND_COLOR_UNKNOWN,
)

from common.config import PROJECT_ROOT   # 모듈 위치로 루트를 세지 않는다 — parents[n] 은 한 칸만 틀려도 cwd 가 scripts/ 가 된다


class TiltPanel:
    def __init__(self, window):
        self.w = window
        self.base_csv_model = window._ui.SimpleStringModel("")
        self.btn_generate = None
        self.btn_cancel = None
        self.btn_fan = None
        self.fan_on = False
        self.kind_label = None
        self._kinds_cache = None   # ((경로, mtime_ns), [kind, ...])

    def build(self):
        """Generate 패널 안의 'Tilt options' 폴더와 버튼 두 줄 — 호출자가 그 VStack 안에서 부른다."""
        ui = self.w._ui
        # Tilt: 스캔과 나란한 두 번째 궤적 생성기 — 모든 viewpoint 를 한 번씩 도는 대신
        # viewpoint 하나를 표면점 중심으로 공전한다(center→up→center→down→center→
        # left→center→right→center). 입력(물체 pose, viewpoints h5)과 산출물이 놓이는
        # 자리가 스캔과 같아서 같은 패널에 둔다. 재생/실행은 아래 공용 Preview/Execute.
        with ui.CollapsableFrame("Tilt options", height=0, collapsed=True):
            with ui.VStack(spacing=4):
                # 중심 행을 고르는 기준 궤적 — Preview/Execute 의 CSV 칸과 별개다.
                # 그쪽은 "지금 재생·실행할 파일", 여기는 "행을 세는 자"다.
                # 비어 있으면 스캔을 생성할 때 그 결과로 한 번 채워 준다.
                with ui.HStack(height=22, spacing=6):
                    ui.Label("base trajectory", width=140)
                    self.w._lock(ui.StringField(model=self.base_csv_model))
                    self.w._lock(ui.Button("Browse...", width=90,
                                         clicked_fn=self.on_browse_base))
                with ui.HStack(height=22, spacing=6):
                    ui.Label("center row idx", width=140)
                    field = ui.IntField()
                    field.model.set_value(0)
                    self.w._fields["tilt_index"] = field.model
                    self.w._lock(field)
                    self.w._lock(ui.Button("Highlight", width=90,
                                         clicked_fn=self.on_highlight))
                # 고른 행이 무엇인지는 로그가 아니라 여기서 바로 보여야 한다 —
                # 번호를 바꿔가며 고르는 중에 로그를 뒤지게 만들 이유가 없다.
                with ui.HStack(height=20, spacing=6):
                    ui.Label("", width=140)      # 위 칸과 열 맞춤
                    self.kind_label = ui.Label("pick a base trajectory")
                # pitch(down/up) = 카메라 y축 둘레 공전, roll(left/right) = x축 둘레.
                # n 은 '중심 → 끝' 한쪽의 샘플 수(중심 포함)라 leg 당 새 포즈는 n-1 개다.
                with ui.HStack(height=22, spacing=6):
                    ui.Label("pitch down/up deg", width=140)
                    self.w._fields["tilt_pitch_min"] = self.w._num_field(-20.0)
                    self.w._fields["tilt_pitch_max"] = self.w._num_field(20.0)
                    ui.Label("n", width=12)
                    self.w._fields["tilt_pitch_n"] = self.w._num_field(40, width=50)
                with ui.HStack(height=22, spacing=6):
                    ui.Label("roll left/right deg", width=140)
                    self.w._fields["tilt_roll_min"] = self.w._num_field(-20.0)
                    self.w._fields["tilt_roll_max"] = self.w._num_field(20.0)
                    ui.Label("n", width=12)
                    self.w._fields["tilt_roll_n"] = self.w._num_field(40, width=50)
                for key in ("tilt_index", "tilt_pitch_min", "tilt_pitch_max",
                            "tilt_pitch_n", "tilt_roll_min", "tilt_roll_max",
                            "tilt_roll_n"):
                    self.w._fields[key].add_value_changed_fn(self._refresh_fan)
                # 행 번호와 기준 궤적 둘 중 하나만 바뀌어도 라벨은 낡는다.
                self.w._fields["tilt_index"].add_value_changed_fn(
                    self.refresh_row_label)
                self.base_csv_model.add_value_changed_fn(
                    self.refresh_row_label)
                self.refresh_row_label()
                self.w._fields["tilt_num_seeds"] = self.w._row("num-seeds", 32)
                self.w._fields["tilt_batch_size"] = self.w._row("ik-batch-size", 128)
                self.w._fields["tilt_clamp"] = self.w._checkbox_row(
                    "clamp unreachable angles", True)
        with ui.HStack(height=28, spacing=6):
            self.btn_generate = self.w._lock(ui.Button(
                "Generate Tilt Motion", clicked_fn=self.on_generate))
            self.btn_cancel = self.w._lock(ui.Button(
                "Cancel", clicked_fn=self.w._on_cancel_generate))
        # 순수 시각화라 긴 작업 중에도 열어 둔다(_lock_view_only). 각도 입력칸은
        # 생성 입력이므로 그대로 잠긴다 — 도는 중에 바꾸면 화면과 실제가 갈린다.
        with ui.HStack(height=28, spacing=6):
            self.btn_fan = self.w._lock_view_only(ui.Button(
                "Show Tilt Fan", clicked_fn=self.on_toggle_fan))
            self.w._lock_view_only(ui.Button("Clear Tilt Fan",
                                           clicked_fn=self.on_clear_fan))

    def index(self) -> int:
        return max(0, int(self.w._get_field("tilt_index", int)))

    def base_csv(self) -> str:
        """Tilt 의 기준 궤적 경로. Preview/Execute 의 CSV 칸과 무관하다."""
        return self.base_csv_model.get_value_as_string().strip()

    def _row_kinds(self):
        """기준 궤적의 waypoint_kind 열 → list[str], 또는 읽을 수 없으면 None.

        (경로, mtime) 로 캐시한다 — 행 번호를 한 자 칠 때마다 불리므로 매번 파싱하면
        입력이 끊긴다. core.trajectory 의 로더를 쓰지 않는 것도 같은 이유다: 그쪽을
        import 하면 cuRobo/torch 가 딸려 와 UI 스레드가 몇 초 멈춘다. 여기서 필요한 건
        컬럼 하나뿐이라 stdlib csv 로 충분하다.

        라벨 컬럼이 없는 옛 CSV 는 전부 "unknown" 이 된다(빈 리스트가 아니다) — 행 수는
        여전히 맞으므로 중심을 고르는 데는 지장이 없다.
        """
        path = self.base_csv()
        if not path:
            self._kinds_cache = None
            return None
        try:
            key = (path, Path(path).stat().st_mtime_ns)
        except OSError:
            self._kinds_cache = None
            return None
        if self._kinds_cache is not None and self._kinds_cache[0] == key:
            return self._kinds_cache[1]
        try:
            with open(path, "r", newline="") as f:
                kinds = [(row.get("waypoint_kind") or "unknown")
                         for row in csv.DictReader(f)]
        except OSError:
            self._kinds_cache = None
            return None
        self._kinds_cache = (key, kinds)
        return kinds

    def refresh_row_label(self, *_args):
        """Tilt 패널의 중심 행 라벨을 갱신한다. 색은 라벨 종류를 그대로 나타낸다."""
        if self.kind_label is None:
            return
        kinds = self._row_kinds()
        if not kinds:
            self.kind_label.text = (
                "pick a base trajectory" if not self.base_csv()
                else "base trajectory cannot be read")
            self.kind_label.style = {"color": WAYPOINT_KIND_COLOR_UNKNOWN}
            return
        index, last = self.index(), len(kinds) - 1
        if index > last:
            self.kind_label.text = f"row {index} / {last} - out of range"
            self.kind_label.style = {"color": WAYPOINT_KIND_COLOR_UNKNOWN}
            return
        kind = kinds[index]
        self.kind_label.text = (
            f"row {index} / {last}   {kind}"
            f"   ({sum(1 for k in kinds if k == kind)} of {len(kinds)} rows)")
        self.kind_label.style = {
            "color": WAYPOINT_KIND_COLOR.get(kind, WAYPOINT_KIND_COLOR_UNKNOWN)}

    def _center(self):
        """Tilt 중심 → (물체-로컬 카메라 4x4, wd_m, 라벨, 총 행수, 로봇프레임 위치) 또는 None.

        중심은 **기준 궤적 CSV 의 한 행**이다(예전에는 viewpoint h5 인덱스였다). CSV 가 각
        행의 카메라 포즈를 이미 갖고 있어서(FK 산출) viewpoint 뿐 아니라 **보간으로 생긴 점,
        모션플래너가 만든 점**도 중심이 될 수 있다 — viewpoint h5 에는 그런 점이 없다.

        기준 궤적은 Tilt 패널의 전용 칸(_tilt_base_csv_model)에서 온다. Preview/Execute 의
        CSV 칸을 쓰지 않는 이유는 그 모델 선언부 주석 참고.

        부채꼴은 물체 프림 아래(로컬 좌표)에 그리므로, CSV 의 robot-frame 포즈를 그 궤적이
        계획될 때의 물체 배치(npz meta)로 나눠 로컬로 옮긴다.
        """
        # common 쪽(numpy 만)에서 가져온다. core.trajectory.tilt_motion 을 거치면 패키지
        # __init__ 이 cuRobo/torch 를 끌어와, 이 버튼을 처음 누를 때 UI 가 몇 초 멈추고
        # 생성 서브프로세스가 GPU 를 쓰는 동안 CUDA 컨텍스트가 새로 잡힌다. 같은 함수다.
        from common.trajectory_csv import load_trajectory_meta, load_trajectory_row

        csv = self.base_csv()
        if not csv or not Path(csv).exists():
            self.w._append_log(f"[tilt] base trajectory not found: {csv!r} - "
                             "Browse one in Tilt options (or generate a scan first).")
            return None
        index = self.index()
        try:
            center_robot, kind, n_rows = load_trajectory_row(Path(csv), index)
        except (ValueError, IndexError) as exc:
            self.w._append_log(f"[tilt] {exc}")
            return None
        meta = load_trajectory_meta(Path(csv))
        from common import config as _cfg
        wd_m = float(meta.get("working_distance_mm", _cfg.CAMERA_WORKING_DISTANCE_MM)) / 1000.0

        obj_pose = np.eye(4, dtype=np.float64)
        if "object_position" in meta and "object_quat_wxyz" in meta:
            obj_pose = np_from_pos_quat(meta["object_position"], meta["object_quat_wxyz"])
        center_local = np.linalg.inv(obj_pose) @ center_robot
        return center_local, wd_m, kind, n_rows, center_robot[:3, 3]

    def on_highlight(self):
        """고른 중심 행을 스테이지에 표시하고 **그 행의 라벨**을 알려준다."""
        import omni.usd
        from pxr import Gf, UsdGeom, Vt

        stage = omni.usd.get_context().get_stage()
        target_prim = stage.GetPrimAtPath(TARGET_OBJECT_PRIM)
        if not target_prim or not target_prim.IsValid():
            self.w._append_log("[tilt] no target object on stage - Load Object first.")
            return
        picked = self._center()
        if picked is None:
            return
        center_local, wd_m, kind, n_rows, _pos_robot = picked

        scope = f"{TARGET_OBJECT_PRIM}/{TILT_FAN_SCOPE_NAME}_center"
        from isaacsim.core.utils import prims
        if prims.is_prim_path_valid(scope):
            prims.delete_prim(scope)
        UsdGeom.Xform.Define(stage, scope)
        marker = UsdGeom.Points.Define(stage, f"{scope}/Center")
        marker.CreatePointsAttr(Vt.Vec3fArray([
            Gf.Vec3f(*(float(v) for v in center_local[:3, 3]))]))
        marker.CreateWidthsAttr(Vt.FloatArray([TILT_FAN_CENTER_WIDTH_M]))
        marker.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*TILT_LEG_COLORS["up"])]))
        self.w._append_log(
            f"[tilt] center = row {self.index()} / {n_rows - 1}  "
            f"[{kind}]  (yellow marker, WD={wd_m * 1000:.1f} mm)")

    # ---- Tilt 부채꼴 시각화 -------------------------------------------------
    @staticmethod
    def _even_subset(n: int, k: int) -> list:
        """0..n-1 에서 k 개를 균등하게 고른다. 마지막(=최대각)은 반드시 포함."""
        if n <= 0:
            return []
        if n <= k:
            return list(range(n))
        step = (n - 1) / float(max(k - 1, 1))
        return sorted({int(round(i * step)) for i in range(k)} | {n - 1})

    def _fan(self):
        """지금 패널 설정대로의 부채꼴 → (target, legs, center_pose) — 물체 로컬 프레임.

        object_pose 를 단위행렬로 주면 포즈가 물체 로컬로 나온다. 그 좌표로 물체 프림 아래에
        그리면 USD 가 물체 변환을 적용해 주므로, 기즈모로 옮겨도 부채꼴이 따라온다.
        기하는 CLI(tilt_motion.py)와 같은 common.tilt_geometry 를 쓴다 — 화면의 부채꼴이
        실제로 생성될 포즈와 어긋날 수 없다.
        """
        from common.tilt_geometry import tilt_legs

        picked = self._center()
        if picked is None:
            return None
        center, wd_m, _kind, _n_rows, _pos = picked
        target, legs = tilt_legs(
            center, wd_m,
            pitch_min=float(self.w._get_field("tilt_pitch_min", float)),
            pitch_max=float(self.w._get_field("tilt_pitch_max", float)),
            pitch_n=max(2, int(self.w._get_field("tilt_pitch_n", int))),
            roll_min=float(self.w._get_field("tilt_roll_min", float)),
            roll_max=float(self.w._get_field("tilt_roll_max", float)),
            roll_n=max(2, int(self.w._get_field("tilt_roll_n", int))))
        if not legs:
            self.w._append_log("[tilt-fan] every leg angle is 0 deg - nothing to draw.")
            return None
        return target, legs, center

    def _delete_fan(self, log: bool):
        from isaacsim.core.utils import prims

        scope = f"{TARGET_OBJECT_PRIM}/{TILT_FAN_SCOPE_NAME}"
        if prims.is_prim_path_valid(scope):
            prims.delete_prim(scope)
            if log:
                self.w._append_log(f"[tilt-fan] cleared {scope}")
        elif log:
            self.w._append_log("[tilt-fan] nothing to clear")

    def _draw_fan(self) -> bool:
        """부채꼴을 그린다: leg 별 호(arc) + waypoint 점 + 주시점으로 모이는 시선."""
        import omni.usd
        from pxr import Gf, UsdGeom, Vt

        stage = omni.usd.get_context().get_stage()
        target_prim = stage.GetPrimAtPath(TARGET_OBJECT_PRIM)
        if not target_prim or not target_prim.IsValid():
            self.w._append_log("[tilt-fan] no target object on stage - Load Object first.")
            return False
        try:
            fan = self._fan()
        except Exception as e:  # noqa: BLE001 — 파일/스키마 문제를 UI 로 보고
            self.w._append_log(f"[tilt-fan] failed: {e}")
            return False
        if fan is None:
            return False
        target, legs, center = fan

        self._delete_fan(log=False)
        scope_path = f"{TARGET_OBJECT_PRIM}/{TILT_FAN_SCOPE_NAME}"
        UsdGeom.Xform.Define(stage, scope_path)

        def vec(p):
            return Gf.Vec3f(float(p[0]), float(p[1]), float(p[2]))

        centre_cam = vec(center[:3, 3])
        focus = vec(target)

        arc_pts, arc_counts, arc_colors = [], [], []
        wp_pts, wp_colors = [centre_cam], [Gf.Vec3f(*TILT_CENTER_COLOR)]
        ray_pts, ray_counts, ray_colors = [focus, centre_cam], [2], \
            [Gf.Vec3f(*TILT_CENTER_COLOR)]
        summary = []
        for label, poses, angles in legs:
            colour = Gf.Vec3f(*TILT_LEG_COLORS.get(label, TILT_CENTER_COLOR))
            cams = [vec(p[:3, 3]) for p in poses]
            # 호는 중심에서 시작해 그 leg 의 끝까지 — 카메라가 실제로 지나가는 자리다.
            arc_pts.extend([centre_cam] + cams)
            arc_counts.append(len(cams) + 1)
            arc_colors.append(colour)
            wp_pts.extend(cams)
            wp_colors.extend([colour] * len(cams))
            for i in self._even_subset(len(cams), TILT_FAN_RAYS_PER_LEG):
                ray_pts.extend([focus, cams[i]])
                ray_counts.append(2)
                ray_colors.append(colour)
            summary.append(f"{label} {float(angles[-1]):+.1f}")

        arcs = UsdGeom.BasisCurves.Define(stage, f"{scope_path}/Arcs")
        arcs.CreateTypeAttr(UsdGeom.Tokens.linear)
        arcs.CreateCurveVertexCountsAttr(Vt.IntArray(arc_counts))
        arcs.CreatePointsAttr(Vt.Vec3fArray(arc_pts))
        arcs.CreateWidthsAttr(Vt.FloatArray([TILT_FAN_ARC_WIDTH_M]))
        arcs.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        # uniform = 커브 하나당 색 하나 → 호가 어느 leg 인지 색으로 읽힌다.
        arcs.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(Vt.Vec3fArray(arc_colors))

        rays = UsdGeom.BasisCurves.Define(stage, f"{scope_path}/ViewRays")
        rays.CreateTypeAttr(UsdGeom.Tokens.linear)
        rays.CreateCurveVertexCountsAttr(Vt.IntArray(ray_counts))
        rays.CreatePointsAttr(Vt.Vec3fArray(ray_pts))
        rays.CreateWidthsAttr(Vt.FloatArray([TILT_FAN_RAY_WIDTH_M]))
        rays.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        rays.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(Vt.Vec3fArray(ray_colors))
        rays.CreateDisplayOpacityAttr(Vt.FloatArray([0.55]))

        waypoints = UsdGeom.Points.Define(stage, f"{scope_path}/Waypoints")
        waypoints.CreatePointsAttr(Vt.Vec3fArray(wp_pts))
        waypoints.CreateWidthsAttr(Vt.FloatArray([TILT_FAN_WAYPOINT_WIDTH_M] * len(wp_pts)))
        waypoints.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray(wp_colors))

        centre_marker = UsdGeom.Points.Define(stage, f"{scope_path}/SurfacePoint")
        centre_marker.CreatePointsAttr(Vt.Vec3fArray([focus]))
        centre_marker.CreateWidthsAttr(Vt.FloatArray([TILT_FAN_CENTER_WIDTH_M]))
        centre_marker.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.15, 0.15)]))

        self.w._append_log(
            f"[tilt-fan] row #{self.index()}: {len(wp_pts)} waypoints, "
            f"{len(ray_counts)} view rays, deg [{', '.join(summary)}] under {scope_path}")
        return True

    def _refresh_fan(self, *_args):
        """설정이 바뀌면 켜져 있는 부채꼴만 다시 그린다(각도를 만지면 바로 보이게)."""
        if self.fan_on:
            self._draw_fan()

    def on_clear_fan(self):
        self._delete_fan(log=True)
        self.fan_on = False
        if self.btn_fan is not None:
            self.btn_fan.text = "Show Tilt Fan"

    def on_toggle_fan(self):
        if self.fan_on:
            self._delete_fan(log=True)
            self.fan_on = False
        elif self._draw_fan():
            self.fan_on = True
        if self.btn_fan is not None:
            self.btn_fan.text = (
                "Hide Tilt Fan" if self.fan_on else "Show Tilt Fan")

    def _output_path(self, obj: str, n_vp, index: int) -> Path:
        """Tilt CSV 자리 — 스캔 산출물과 같은 폴더, 같은 명명 규칙 + 실행 스탬프(덮어쓰기 없음)."""
        from common import config as _config

        # 중심은 기준 궤적의 **행**이다(viewpoint 행일 수도, 보간·플래닝 행일 수도 있다) — 이름도
        # 그렇게 말한다. 어느 기준 궤적의 행인지는 npz meta 의 base_trajectory 가 남긴다.
        role = f"tilt_row{index:04d}"
        stamp = _config.run_stamp()
        if n_vp is not None:
            return _config.get_trajectory_artifact_path(obj, n_vp, role=role, stamp=stamp)
        return _config.DATA_ROOT / obj / "trajectory" / f"{role}_{stamp}.csv"

    def on_generate(self):
        """스캔 궤적의 한 행을 중심으로 공전하는 tilt 궤적을 만든다 (tilt_motion.py 서브프로세스).

        중심은 Tilt 패널의 **기준 궤적** + 행 번호다(Preview/Execute 의 CSV 칸이 아니다).
        viewpoint 행뿐 아니라 보간·모션플래닝으로 생긴 행도 중심이 될 수 있고, 어떤 행인지는
        패널의 라벨과 로그에 함께 남는다.

        _gen_runner 를 쓰므로 Generate 와 동시에 돌 수 없고, Cancel 버튼이 그대로 듣는다.
        성공하면 CSV 경로가 공용 칸에 들어가고 프리뷰가 자동 로드된다 — Generate 와 동일.
        """
        if self.w._gen_runner.running:
            self.w._append_log("[tilt] a generate/plan is already running")
            return
        picked = self._center()
        if picked is None:
            return
        _center, _wd, row_kind, n_rows, _pos = picked
        source_csv = self.base_csv()
        obj = (self.w._current_object or "").strip()
        if not obj:
            self.w._append_log("[tilt] no object is loaded - pick one and Load Object.")
            return
        _h5obj, n_vp = self.w.object.parse_h5_meta(self.w._h5_path_model.get_value_as_string().strip())

        pose = self.w.object.read_world_pose()
        if pose is None:
            self.w._append_log(
                "[tilt] no target object on stage - pick one in the Object dropdown "
                "and click 'Load Object' first.")
            return
        pos_robot, quat_wxyz = pose

        index = self.index()
        out_csv = self._output_path(obj, n_vp, index)
        self.w._append_log(f"[tilt] centre = row {index} / {n_rows - 1} [{row_kind}] "
                         f"of {source_csv}")

        # anchor = 로봇의 현재 자세. tilt 는 팔 분기를 자유롭게 고를 수 있어서, 지금 있는
        # 자리에서 가장 가까운 분기로 시작해야 진입 이동(Move to Tilt Start)이 짧아진다.
        anchor = ""
        try:
            current_q = self.w._sim_executor.current_joints()
            anchor = " --anchor-joints=" + repr(",".join(f"{v:.6f}" for v in current_q))
        except Exception as exc:  # noqa: BLE001 — 로봇 미준비면 anchor 없이 진행
            self.w._append_log(
                f"[tilt] no current joint state, continuing without an anchor: {exc}")

        pos_s = " ".join(f"{v:.6f}" for v in pos_robot)
        quat_s = " ".join(f"{v:.6f}" for v in quat_wxyz)
        clamp = self.w._get_field("tilt_clamp", bool)
        shell = (
            f"{self.w._uv} run --no-sync scripts/core/trajectory/tilt_motion.py "
            f"--object {obj!r} --trajectory {source_csv!r} --row-index {index} "
            f"--object-position {pos_s} --object-quat {quat_s} "
            f"--pitch-min {float(self.w._get_field('tilt_pitch_min', float)):.3f} "
            f"--pitch-max {float(self.w._get_field('tilt_pitch_max', float)):.3f} "
            f"--pitch-n {max(2, int(self.w._get_field('tilt_pitch_n', int)))} "
            f"--roll-min {float(self.w._get_field('tilt_roll_min', float)):.3f} "
            f"--roll-max {float(self.w._get_field('tilt_roll_max', float)):.3f} "
            f"--roll-n {max(2, int(self.w._get_field('tilt_roll_n', int)))} "
            f"--num-seeds {max(1, int(self.w._get_field('tilt_num_seeds', int)))} "
            f"--batch-size {max(1, int(self.w._get_field('tilt_batch_size', int)))}"
            f"{'' if clamp else ' --no-clamp'}{anchor} "
            f"{self.w.speed.cli_args()} "
            f"--output {str(out_csv)!r}"
        )

        self.w._set_busy(self.btn_cancel)
        self.w._append_log(f"[tilt] output -> {out_csv}")
        self.w._append_log("[tilt] $ " + shell)
        generated_csv_path: list[str] = []

        def on_line(line: str):
            self.w._append_log(line)
            m = CSV_PATH_RE.search(line)
            if m:
                csv = m.group(1)
                if not Path(csv).is_absolute():
                    csv = str(PROJECT_ROOT / csv)
                self.w._csv_path_model.set_value(csv)
                generated_csv_path[:] = [csv]
                self.w._append_log(f"[tilt] captured CSV: {csv}")

        def on_exit(rc: int):
            self.w._append_log(
                f"[tilt] cancelled" if self.w._gen_runner.cancelled
                else f"[tilt] exit code = {rc}")
            self.w._clear_busy()
            if rc == 0 and generated_csv_path:
                csv = generated_csv_path[0]
                if self.w._preview.load(csv):
                    self.w.preview.update_slider_bounds()
                    self.w.preview.refresh_status()
                    self.w._append_log(f"[preview] auto-loaded tilt CSV: {csv}")

        self.w._gen_runner.start(["bash", "-c", shell], cwd=PROJECT_ROOT,
                               on_line=on_line, on_exit=on_exit)

    def on_browse_base(self):
        """Tilt 의 기준 궤적을 고른다 — Preview/Execute 의 CSV 칸은 건드리지 않는다."""
        start_dir = self.w._start_dir_for(self.base_csv_model, "trajectory")
        self.w._open_file_picker("Select base trajectory CSV (tilt centre)",
                               self.base_csv_model, "CSV (*.csv)", ".csv", start_dir)
