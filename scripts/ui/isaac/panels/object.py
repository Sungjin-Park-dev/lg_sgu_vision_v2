"""Object 패널 — 검사 대상 정의: 물체 로드, 배치(pose·ArUco 마커), 그 물체의 viewpoint h5 표시.

창(window)이 드는 공유 상태: _current_object(로드된 물체 이름), _objects·_default_object(콤보 후보),
_h5_path_model(viewpoint h5 칸 — Generate·Solve IK 도 읽는다). 이 패널은 그것을 self.w 로 읽고 쓴다.
다른 패널·창이 부르는 것: read_world_pose()(스테이지의 살아있는 물체 pose), place_at()(기즈모 값을
config·지지대에 반영), parse_h5_meta()(h5 경로 → (물체, N)), draw_points()/delete_points()(IK 도달성
색칠이 재사용).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from common import config as _cfg_module
from common.config import PROJECT_ROOT
from core.isaac import scene as urctl
from common.math_utils import compose_pose
from common.math_utils import quat_to_rotvec
from common.math_utils import rotvec_to_quat
from common.robot import swap_ur_base_frame
from ui.isaac.constants import (
    ARUCO_MARKER_DEFAULT_SIZE_M, ARUCO_MARKER_PRIM, ARUCO_MARKER_THICKNESS_M, POSE_FRAMES, TARGET_OBJECT_PRIM, VIEWPOINTS_POINTS_PRIM, VIEWPOINTS_ROOT_PRIM, VIEWPOINT_HIGHLIGHT_SCALE, VIEWPOINT_POINT_WIDTH_M,
)


class ObjectPanel:
    def __init__(self, window):
        self.w = window
        self.combo = None
        self.pose_frame_combo = None
        self.pose_frame_index = 0
        self.marker_pose_initialized = False

    def build(self):
        """검사 대상 정의 — 물체, 그 물체의 viewpoint h5, 그리고 카메라 스펙.

        셋은 같은 것에 대한 설명이다: viewpoint h5 는 data/{object}/viewpoint/ 아래 살고,
        Show Viewpoints 는 그 물체 위에 점을 그리며(물체가 먼저 로드돼 있어야 한다),
        카메라 스펙은 그 h5 가 어떤 카메라로 계획됐는지를 말한다. 예전에는 h5 가 Generate 에,
        카메라 스펙이 Preview/Execute 에 흩어져 있어 이 선후관계가 UI 에 안 드러났다.
        """
        ui = self.w._ui
        frame = ui.CollapsableFrame("Load Object & Viewpoints", height=0)
        self.w._inspection_frames.append(frame)
        with frame:
            with ui.VStack(spacing=4):
                with ui.HStack(height=22, spacing=6):
                    ui.Label("Object", width=80)
                    default_idx = self.w._objects.index(self.w._default_object) \
                        if self.w._default_object in self.w._objects else 0
                    self.combo = self.w._lock(ui.ComboBox(default_idx, *self.w._objects))
                    self.w._lock(ui.Button("Load Object", width=110, clicked_fn=self.on_load))
                    self.w._lock(ui.Button("Read Pose", width=90,
                                         clicked_fn=self.on_read_pose))
                with ui.HStack(height=22, spacing=6):
                    marker_toggle = ui.CheckBox(width=20)
                    marker_toggle.model.set_value(False)
                    marker_toggle.model.add_value_changed_fn(
                        lambda _m: self._toggle_marker_pose_rows())
                    self.w._lock(marker_toggle)
                    self.w._fields["marker_pose_rows"] = marker_toggle.model
                    ui.Label("Use ArUco marker", width=180)
                # 프레임 선택은 두 모드 공통이다 — ArUco 를 켜든 끄든 "이 숫자가 어느
                # 기준인가"는 항상 답이 필요한 질문이다. 끄면 아래 Object pose 가, 켜면
                # Marker pose 가 이 프레임으로 해석된다("Object in marker" 는 마커 로컬이라
                # 프레임과 무관하다). 스테이지 world 원점 = base_link 라 index 0 은 무변환.
                with ui.HStack(height=22, spacing=6):
                    ui.Label("Frame", width=110)
                    self.pose_frame_combo = self.w._lock(ui.ComboBox(0, *POSE_FRAMES))
                    self.pose_frame_combo.model.get_item_value_model()\
                        .add_value_changed_fn(lambda _m: self._on_pose_frame_changed())
                    self.pose_frame_index = 0
                with ui.HStack(height=22, spacing=6) as row_pos:
                    ui.Label("Object pose (m)", width=110)
                    ui.Label("x", width=10)
                    self.w._fields["obj_x"] = self.w._num_field(0.0, width=64)
                    ui.Label("y", width=10)
                    self.w._fields["obj_y"] = self.w._num_field(0.0, width=64)
                    ui.Label("z", width=10)
                    self.w._fields["obj_z"] = self.w._num_field(0.0, width=64)
                with ui.HStack(height=22, spacing=6) as row_rot:
                    ui.Label("Object rotvec", width=110)
                    ui.Label("rx", width=16)
                    self.w._fields["obj_rx"] = self.w._num_field(0.0, width=64)
                    ui.Label("ry", width=16)
                    self.w._fields["obj_ry"] = self.w._num_field(0.0, width=64)
                    ui.Label("rz", width=16)
                    self.w._fields["obj_rz"] = self.w._num_field(0.0, width=64)
                self.w._pose_rows = [row_pos, row_rot]
                # T_base_link_object = T_base_link_marker @ T_marker_object.
                # 마커 pose 는 위의 공용 Frame 콤보로 해석된다(ArUco 측정은 보통 UR 'base').
                with ui.HStack(height=22, spacing=6) as marker_pos_row:
                    ui.Label("Marker pose (m)", width=110)
                    ui.Label("x", width=10)
                    self.w._fields["marker_x"] = self.w._num_field(0.0, width=64)
                    ui.Label("y", width=10)
                    self.w._fields["marker_y"] = self.w._num_field(0.0, width=64)
                    ui.Label("z", width=10)
                    self.w._fields["marker_z"] = self.w._num_field(0.0, width=64)
                with ui.HStack(height=22, spacing=6) as marker_rot_row:
                    ui.Label("Marker rotvec", width=110)
                    ui.Label("rx", width=16)
                    self.w._fields["marker_rx"] = self.w._num_field(0.0, width=64)
                    ui.Label("ry", width=16)
                    self.w._fields["marker_ry"] = self.w._num_field(0.0, width=64)
                    ui.Label("rz", width=16)
                    self.w._fields["marker_rz"] = self.w._num_field(0.0, width=64)
                with ui.HStack(height=22, spacing=6) as marker_obj_pos_row:
                    ui.Label("Object in marker (m)", width=110)
                    ui.Label("x", width=10)
                    self.w._fields["marker_obj_x"] = self.w._num_field(0.0, width=64)
                    ui.Label("y", width=10)
                    self.w._fields["marker_obj_y"] = self.w._num_field(0.0, width=64)
                    ui.Label("z", width=10)
                    self.w._fields["marker_obj_z"] = self.w._num_field(0.0, width=64)
                with ui.HStack(height=22, spacing=6) as marker_obj_rot_row:
                    ui.Label("Object rotvec", width=110)
                    ui.Label("rx", width=16)
                    self.w._fields["marker_obj_rx"] = self.w._num_field(0.0, width=64)
                    ui.Label("ry", width=16)
                    self.w._fields["marker_obj_ry"] = self.w._num_field(0.0, width=64)
                    ui.Label("rz", width=16)
                    self.w._fields["marker_obj_rz"] = self.w._num_field(0.0, width=64)
                with ui.HStack(height=22, spacing=6) as marker_visual_row:
                    ui.Label("Marker size (m)", width=110)
                    self.w._fields["marker_size"] = self.w._num_field(
                        ARUCO_MARKER_DEFAULT_SIZE_M, width=80)
                    self.w._lock(ui.Button("Show Marker", width=110,
                                         clicked_fn=self.on_show_marker))
                    self.w._lock(ui.Button("Hide Marker", width=110,
                                         clicked_fn=self.on_hide_marker))
                self.w._marker_pose_rows = [
                    marker_pos_row, marker_rot_row,
                    marker_obj_pos_row, marker_obj_rot_row, marker_visual_row,
                ]
                self._toggle_marker_pose_rows()
                # 배치 적용 버튼은 따로 없다 — "Load Object" 가 곧 적용이다. 예전에는
                # "Set Object Pose" 가 별도로 있었지만 Load Object 가 그 함수를 그대로
                # 호출해 기능이 완전히 겹쳤다(Load ⊃ Set).
                # The app has already loaded the initial object before constructing
                # this window. Seed direct World fields from that live stage pose.
                self._sync_pose_fields_from_stage()
                with ui.HStack(height=22, spacing=6):
                    ui.Label("Viewpoints (h5)", width=110)
                    self.w._lock(ui.StringField(model=self.w._h5_path_model))
                    self.w._lock(ui.Button("Browse...", width=80, clicked_fn=self.on_browse_h5))
                with ui.HStack(height=28, spacing=6):
                    self.w._lock(ui.Button("Show Viewpoints", clicked_fn=self.on_show_viewpoints))
                    self.w._lock(ui.Button("Clear Viewpoints", clicked_fn=self.on_clear_viewpoints))
                # 카메라 스펙 입력은 Preview / Execute 패널로 옮겼다. Show Viewpoints 는
                # 여전히 h5 스냅샷으로 그 공유 스펙을 채워준다(camera.sync_spec_from_h5).

    # ------------------------------------------------------------------
    # Scan Object panel — 도면 없는 물체: ROI → 계획 → 촬영 → 복원
    # ------------------------------------------------------------------

    def on_load(self):
        """Load/replace object geometry, then apply the selected placement mode.

        이 버튼 하나가 "기하 로드"와 "배치 적용"을 다 한다 — 예전의 별도 "Set Object Pose"
        는 여기서 부르는 것과 완전히 같은 함수라 중복이었다.

        같은 물체를 다시 누를 때는 USD 재참조를 건너뛴다. ``load_target_object`` 는 물체
        prim 을 delete 하고 다시 만드는데, viewpoint 오버레이가 그 prim **밑에**
        (``/World/target_object/Viewpoints``) 살아서 숫자만 미세조정할 때마다 점이 통째로
        지워졌다. 기하가 그대로면 재로드는 아무 이득이 없다.
        """
        import omni.usd

        idx = self.combo.model.get_item_value_model().get_value_as_int()
        obj = self.w._objects[idx]
        usd_path = PROJECT_ROOT / "data" / obj / "mesh" / "source.usd"
        if not usd_path.exists():
            self.w._append_log(
                f"[object] '{obj}' has no source.usd - build it once, then retry:\n"
                f"  uv run scripts/setup/build_object_usd.py --object {obj}")
            return

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(TARGET_OBJECT_PRIM)
        on_stage = bool(prim and prim.IsValid())
        reload_geometry = not (on_stage and obj == self.w._current_object)

        if reload_geometry:
            self.w._append_log(f"[object] loading '{obj}' ...")
            try:
                urctl.load_target_object(obj)
            except Exception as e:
                self.w._append_log(f"[object] load failed: {e}")
                return
            self.w._current_object = obj
            self.w.camera.invalidate_object_geometry()

        # Place it from the currently selected mode: direct base_link fields, or
        # ArUco marker + marker-local object pose.
        self.on_set_pose()
        self.w._append_log(
            f"[object] loaded '{obj}' and placed from the current fields."
            if reload_geometry else
            f"[object] '{obj}' already on stage - re-placed from the current fields "
            "(geometry kept, viewpoints preserved).")

    def _toggle_marker_pose_rows(self):
        """Switch between direct World pose and marker-relative placement."""
        show = bool(self.w._fields["marker_pose_rows"].get_value_as_bool())
        for row in getattr(self, "_pose_rows", []):
            try:
                row.visible = not show
            except Exception:  # noqa: BLE001 -- best-effort UI refresh
                pass
        for row in getattr(self, "_marker_pose_rows", []):
            try:
                row.visible = show
            except Exception:  # noqa: BLE001 -- best-effort UI refresh
                pass
        if show and not self.marker_pose_initialized:
            self._sync_marker_fields_from_stage()
        if not show:
            self.on_hide_marker(log=False)

    def _sync_marker_fields_from_stage(self):
        """Seed marker pose from the object; marker->object starts as identity."""
        pose = self.read_world_pose()
        if pose is None:
            return
        pos, quat = pose
        if self._pose_frame_is_ur_base():
            pos, quat = swap_ur_base_frame(pos, quat)
        rotvec = quat_to_rotvec(quat)
        values = {
            "marker_x": pos[0], "marker_y": pos[1], "marker_z": pos[2],
            "marker_rx": rotvec[0], "marker_ry": rotvec[1], "marker_rz": rotvec[2],
            "marker_obj_x": 0.0, "marker_obj_y": 0.0, "marker_obj_z": 0.0,
            "marker_obj_rx": 0.0, "marker_obj_ry": 0.0, "marker_obj_rz": 0.0,
        }
        for key, value in values.items():
            self.w._fields[key].set_value(float(value))
        self.marker_pose_initialized = True

    def _sync_pose_fields_from_stage(self):
        """스테이지의 현재 물체 pose 를 직접 pose 입력칸에 채운다.

        Read Pose와 Load Object(=배치 적용)가 같은 값을 보게 해서, 기즈모로 대충 맞춘 뒤
        숫자로 미세조정하는 흐름이 가능하다. 회전벡터로 채우므로 왕복이 무손실이다.
        """
        pose = self.read_world_pose()
        if pose is None:
            return
        pos, quat = pose
        if self._pose_frame_is_ur_base():      # 스테이지는 base_link — 표시 프레임으로 변환
            pos, quat = swap_ur_base_frame(pos, quat)
        px, py, pz = pos
        rotvec = quat_to_rotvec(quat)
        for key, value in (("obj_x", px), ("obj_y", py), ("obj_z", pz),
                           ("obj_rx", rotvec[0]), ("obj_ry", rotvec[1]),
                           ("obj_rz", rotvec[2])):
            self.w._fields[key].set_value(float(value))

    def _pose_frame_is_ur_base(self) -> bool:
        """Whether the pose input fields are expressed in UR ``base`` (not ``base_link``)."""
        if self.pose_frame_combo is None:
            return False
        idx = self.pose_frame_combo.model.get_item_value_model().get_value_as_int()
        return idx == 1

    def _on_pose_frame_changed(self):
        """Re-express the entered numbers in the newly selected frame.

        프레임만 바꿨을 때 칸의 숫자가 그대로면 **같은 숫자가 다른 물리 위치를 뜻하게**
        된다 — 조용히 물체를 반대편으로 옮기는 실수다. 그래서 표시값을 변환해 물리적
        pose 를 보존한다. base ↔ base_link 는 Rz(180°) 자기역이라 토글마다 한 번 swap 하면
        된다. 마커 로컬 오브젝트 pose 는 프레임과 무관하므로 건드리지 않는다.
        """
        idx = self.pose_frame_combo.model.get_item_value_model().get_value_as_int()
        if idx == self.pose_frame_index:
            return
        self.pose_frame_index = idx
        for pos_keys, rot_keys in ((("obj_x", "obj_y", "obj_z"),
                                    ("obj_rx", "obj_ry", "obj_rz")),
                                   (("marker_x", "marker_y", "marker_z"),
                                    ("marker_rx", "marker_ry", "marker_rz"))):
            pos = np.array([self.w._get_field(k, float) for k in pos_keys], dtype=np.float64)
            rotvec = np.array([self.w._get_field(k, float) for k in rot_keys], dtype=np.float64)
            pos, quat = swap_ur_base_frame(pos, rotvec_to_quat(rotvec))
            rotvec = quat_to_rotvec(quat)
            for key, value in zip(pos_keys + rot_keys, (*pos, *rotvec)):
                self.w._fields[key].set_value(float(value))
        from isaacsim.core.utils import prims
        if prims.is_prim_path_valid(ARUCO_MARKER_PRIM):
            self.on_show_marker(log=False)
        self.w._append_log(f"[object] pose input frame = {POSE_FRAMES[idx]} "
                         "(entered values converted, physical pose unchanged)")

    def _marker_pose_base_link_from_fields(self):
        """Read marker UI fields and return its pose in stage/base_link coordinates."""
        marker_pos = np.array([
            self.w._get_field("marker_x", float),
            self.w._get_field("marker_y", float),
            self.w._get_field("marker_z", float),
        ], dtype=np.float64)
        marker_rotvec = np.array([
            self.w._get_field("marker_rx", float),
            self.w._get_field("marker_ry", float),
            self.w._get_field("marker_rz", float),
        ], dtype=np.float64)
        marker_quat = rotvec_to_quat(marker_rotvec)
        if self._pose_frame_is_ur_base():
            return (*swap_ur_base_frame(marker_pos, marker_quat), marker_pos, marker_rotvec)
        return marker_pos, marker_quat, marker_pos, marker_rotvec

    def on_show_marker(self, log: bool = True):
        """Draw a square marker and XYZ axes at the entered marker pose."""
        import omni.usd
        from isaacsim.core.utils import prims
        from pxr import Gf, UsdGeom, Vt

        size = self.w._get_field("marker_size", float)
        if not np.isfinite(size) or size <= 0.0:
            self.w._append_log("[aruco] marker size must be a positive value in meters.")
            return
        marker_pos_bl, marker_quat_bl, _, _ = self._marker_pose_base_link_from_fields()
        if prims.is_prim_path_valid(ARUCO_MARKER_PRIM):
            prims.delete_prim(ARUCO_MARKER_PRIM)

        stage = omni.usd.get_context().get_stage()
        root = UsdGeom.Xform.Define(stage, ARUCO_MARKER_PRIM)
        root_matrix = Gf.Matrix4d()
        root_matrix.SetTransform(
            Gf.Rotation(Gf.Quatd(*(float(v) for v in marker_quat_bl))),
            Gf.Vec3d(*(float(v) for v in marker_pos_bl)),
        )
        root_xf = UsdGeom.Xformable(root.GetPrim())
        root_xf.ClearXformOpOrder()
        root_xf.AddTransformOp().Set(root_matrix)

        # Marker local XY is its printed plane; +Z is the marker normal.
        plate = UsdGeom.Cube.Define(stage, f"{ARUCO_MARKER_PRIM}/Plate")
        plate.CreateSizeAttr(1.0)
        plate.CreateDisplayColorAttr([Gf.Vec3f(0.02, 0.02, 0.02)])
        scale = Gf.Matrix4d().SetScale(Gf.Vec3d(
            float(size), float(size), ARUCO_MARKER_THICKNESS_M))
        translate = Gf.Matrix4d().SetTranslate(Gf.Vec3d(
            0.0, 0.0, -ARUCO_MARKER_THICKNESS_M / 2.0))
        plate_xf = UsdGeom.Xformable(plate.GetPrim())
        plate_xf.ClearXformOpOrder()
        plate_xf.AddTransformOp().Set(scale * translate)

        # A small asymmetric white-cell pattern makes the square recognizable as
        # a marker and makes 90-degree rotations visible. It is a preview, not a
        # decodable texture or a specific ArUco dictionary ID.
        cell_size = size * 0.16
        for index, (cx, cy) in enumerate(((-0.18, 0.18), (0.18, 0.18), (-0.18, -0.18))):
            cell = UsdGeom.Cube.Define(stage, f"{ARUCO_MARKER_PRIM}/Cell_{index}")
            cell.CreateSizeAttr(1.0)
            cell.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.95, 0.95)])
            cell_scale = Gf.Matrix4d().SetScale(Gf.Vec3d(
                float(cell_size), float(cell_size), ARUCO_MARKER_THICKNESS_M * 0.2))
            cell_translate = Gf.Matrix4d().SetTranslate(Gf.Vec3d(
                float(cx * size), float(cy * size), ARUCO_MARKER_THICKNESS_M * 0.1))
            cell_xf = UsdGeom.Xformable(cell.GetPrim())
            cell_xf.ClearXformOpOrder()
            cell_xf.AddTransformOp().Set(cell_scale * cell_translate)

        axis_len = max(size * 0.75, 0.02)
        axis_width = max(size * 0.025, 0.001)
        axes = UsdGeom.BasisCurves.Define(stage, f"{ARUCO_MARKER_PRIM}/Axes")
        axes.CreateTypeAttr(UsdGeom.Tokens.linear)
        axes.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        axes.CreateCurveVertexCountsAttr(Vt.IntArray([2, 2, 2]))
        axes.CreatePointsAttr(Vt.Vec3fArray([
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(axis_len, 0, 0),
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, axis_len, 0),
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 0, axis_len),
        ]))
        axes.CreateWidthsAttr(Vt.FloatArray([axis_width] * 6))
        axes.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(Vt.Vec3fArray([
            Gf.Vec3f(1.0, 0.1, 0.1),
            Gf.Vec3f(0.1, 1.0, 0.1),
            Gf.Vec3f(0.1, 0.4, 1.0),
        ]))
        if log:
            self.w._append_log(
                f"[aruco] marker shown at {ARUCO_MARKER_PRIM}, size_m={size:.4f}")

    def on_hide_marker(self, log: bool = True):
        """Remove only the ArUco marker preview; object placement is unchanged."""
        from isaacsim.core.utils import prims

        existed = prims.is_prim_path_valid(ARUCO_MARKER_PRIM)
        if existed:
            prims.delete_prim(ARUCO_MARKER_PRIM)
        if log:
            self.w._append_log(
                "[aruco] marker preview hidden." if existed else
                "[aruco] no marker preview to hide.")

    def on_set_from_marker(self):
        """Apply ``T_base_link_marker @ T_marker_object`` to the target object."""
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        marker_pos_bl, marker_quat_bl, marker_pos, marker_rotvec = \
            self._marker_pose_base_link_from_fields()
        from_ur = self._pose_frame_is_ur_base()

        object_local_pos = np.array([
            self.w._get_field("marker_obj_x", float),
            self.w._get_field("marker_obj_y", float),
            self.w._get_field("marker_obj_z", float),
        ], dtype=np.float64)
        object_local_rotvec = np.array([
            self.w._get_field("marker_obj_rx", float),
            self.w._get_field("marker_obj_ry", float),
            self.w._get_field("marker_obj_rz", float),
        ], dtype=np.float64)
        object_local_quat = rotvec_to_quat(object_local_rotvec)
        object_pos_bl, object_quat_bl = compose_pose(
            marker_pos_bl, marker_quat_bl, object_local_pos, object_local_quat)

        if not self.place_at(object_pos_bl, object_quat_bl):
            return
        if stage.GetPrimAtPath(ARUCO_MARKER_PRIM).IsValid():
            self.on_show_marker(log=False)

        marker_src = POSE_FRAMES[1] if from_ur else POSE_FRAMES[0]
        out_rotvec = quat_to_rotvec(object_quat_bl)
        lines = [
            f"[object] marker ({marker_src}) pos = "
            + " ".join(f"{v:.4f}" for v in marker_pos)
            + "  rotvec " + " ".join(f"{v:.4f}" for v in marker_rotvec),
            "[object] object in marker pos = "
            + " ".join(f"{v:.4f}" for v in object_local_pos)
            + "  rotvec " + " ".join(f"{v:.4f}" for v in object_local_rotvec),
            "[object] composed pose (base_link) = "
            + " ".join(f"{v:.4f}" for v in object_pos_bl)
            + "  rotvec " + " ".join(f"{v:.4f}" for v in out_rotvec),
        ]
        self.w._append_log("\n".join(lines))

    def place_at(self, pos_bl, quat_bl):
        """물체 prim 을 base_link pose 로 놓고, 거기서 파생되는 것들을 같이 갱신한다.

        직접 입력 경로와 ArUco 경로가 공유한다. **support 기둥까지 여기서 다시 계산한다**:
        기둥은 테이블 상면과 물체 바닥 사이를 채우도록 ``sync_support_to_target()`` 이
        WALLS 안의 support dict 를 제자리에서 고쳐 만드는 파생물이다. 예전에는 여기서
        ``TARGET_OBJECT`` 만 갱신하고 곧장 ``spawn_scene_obstacles`` 를 불러서, 기둥이 직전
        위치·높이 그대로 다시 그려졌다(= 물체만 움직이고 기둥은 안 따라오는 증상).
        ``load_target_object`` 는 ``apply_object_placement`` 안에서 sync 를 타서 멀쩡했기에
        수동 배치에서만 어긋났다.

        Returns True if the prim existed and was placed.
        """
        import omni.usd
        from pxr import Gf, UsdGeom

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(TARGET_OBJECT_PRIM)
        if not prim or not prim.IsValid():
            self.w._append_log(
                "[object] no target prim on stage - click 'Load Object' first.")
            return False

        # XFormPrim 경로(create_prim position=/orientation=)를 쓰지 않는 이유는
        # scene.load_target_object 주석 참고 — 재생 중에는 physics/Fabric 을 타서 어긋난다.
        M = Gf.Matrix4d()
        M.SetTransform(
            Gf.Rotation(Gf.Quatd(*(float(v) for v in quat_bl))),
            Gf.Vec3d(*(float(v) for v in pos_bl)),
        )
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(M)

        _cfg_module.TARGET_OBJECT["position"] = np.asarray(pos_bl, dtype=np.float64).copy()
        _cfg_module.TARGET_OBJECT["rotation"] = np.asarray(quat_bl, dtype=np.float64).copy()
        try:
            support = _cfg_module.sync_support_to_target()
            self.w._append_log(
                "[object] support pillar -> pos_m "
                + " ".join(f"{v:.4f}" for v in support["position"])
                + f"  height_m {float(support['dimensions'][2]):.4f}")
        except ValueError as exc:
            # 물체 바닥이 테이블 상면보다 낮으면 기둥이 성립하지 않는다. 배치 자체는
            # 살려두되(기즈모로 계속 조정할 수 있어야 한다) 왜 안 따라왔는지는 말해준다.
            self.w._append_log(f"[object] support pillar NOT updated: {exc}")
        except Exception as exc:  # noqa: BLE001 — 시각 갱신 실패가 배치를 막지는 않는다
            self.w._append_log(f"[object] support pillar update skipped: {exc}")

        # 화면에 보이는 것이 곧 플래너의 충돌 월드가 되도록 장애물을 다시 그린다
        # (생성 서브프로세스는 스테이지 pose 를 인자로 따로 받는다).
        try:
            urctl.spawn_scene_obstacles(_cfg_module)
        except Exception as exc:  # noqa: BLE001 — 시각 갱신 실패가 배치를 막지는 않는다
            self.w._append_log(f"[object] obstacle visual refresh skipped: {exc}")

        self.w.camera.invalidate_object_geometry()
        return True

    def on_set_pose(self):
        """Apply the direct pose fields, or the ArUco-relative pose, per the mode."""
        if self.w._fields["marker_pose_rows"].get_value_as_bool():
            self.on_set_from_marker()
            return

        pos_in = np.array([
            self.w._get_field("obj_x", float),
            self.w._get_field("obj_y", float),
            self.w._get_field("obj_z", float),
        ], dtype=np.float64)
        rotvec_in = np.array([self.w._get_field("obj_rx", float),
                              self.w._get_field("obj_ry", float),
                              self.w._get_field("obj_rz", float)], dtype=np.float64)
        quat_in = rotvec_to_quat(rotvec_in)

        from_ur = self._pose_frame_is_ur_base()
        pos_bl, quat_bl = swap_ur_base_frame(pos_in, quat_in) if from_ur else (pos_in, quat_in)
        if not self.place_at(pos_bl, quat_bl):
            return

        self.w._append_log(
            f"[object] pose set ({POSE_FRAMES[1 if from_ur else 0]}) pos_m="
            + " ".join(f"{v:.4f}" for v in pos_in)
            + " rotvec_rad=" + " ".join(f"{v:.4f}" for v in rotvec_in)
            + ("\n[object] -> base_link pos_m="
               + " ".join(f"{v:.4f}" for v in pos_bl)
               + " rotvec_rad=" + " ".join(f"{v:.4f}" for v in quat_to_rotvec(quat_bl))
               if from_ur else ""))

    def on_read_pose(self):
        """Read the live stage object pose, fill direct fields, and log ASCII values."""
        pose = self.read_world_pose()
        if pose is None:
            self.w._append_log("[object] no target prim on stage - Load Object first.")
            return
        pos, quat = pose
        self._sync_pose_fields_from_stage()
        from_ur = self._pose_frame_is_ur_base()
        if from_ur:      # 스테이지는 base_link — 입력칸에 채운 것과 같은 프레임으로 보고한다
            pos, quat = swap_ur_base_frame(pos, quat)
        rx, ry, rz = pos
        rotvec = quat_to_rotvec(quat)
        w, x, y, z = quat
        self.w._append_log(
            f"[object-pose] frame={POSE_FRAMES[1 if from_ur else 0]} "
            f"pos_m={rx:.6f} {ry:.6f} {rz:.6f}\n"
            f"[object-pose] quat_wxyz={w:.6f} {x:.6f} {y:.6f} {z:.6f}\n"
            "[object-pose] rotvec_rad=" + " ".join(f"{v:.6f}" for v in rotvec))

    def read_world_pose(self):
        """World pose of /World/target_object → (pos_robot (x,y,z), quat (w,x,y,z)) or None.

        스테이지 world 가 곧 base_link 라 변환이 없다 — 읽은 값이 그대로 robot frame 이다
        (config.py 프레임 규약).
        """
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(TARGET_OBJECT_PRIM)
        if not prim or not prim.IsValid():
            return None
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        t = m.ExtractTranslation()
        q = m.ExtractRotationQuat()  # Gf.Quatd, (w,x,y,z) via GetReal/GetImaginary
        w = float(q.GetReal())
        x, y, z = (float(v) for v in q.GetImaginary())
        pos_robot = (float(t[0]), float(t[1]), float(t[2]))
        return pos_robot, (w, x, y, z)

    @staticmethod
    def parse_h5_meta(h5_path: str):
        """Derive (object, num_viewpoints) from a standard viewpoints path
        ``data/{object}/viewpoint/{N}/file.h5``. Either may be None if the path
        is off-layout."""
        parts = Path(h5_path).parts
        obj = None
        num = None
        if "data" in parts:
            i = parts.index("data")
            if i + 1 < len(parts):
                obj = parts[i + 1]
        if "viewpoint" in parts:
            j = parts.index("viewpoint")
            if j + 1 < len(parts) and parts[j + 1].isdigit():
                num = int(parts[j + 1])
        return obj, num

    @staticmethod
    def load_points(h5_path: str):
        """Return camera viewpoint points in the target object's local frame."""
        from core.viewpoint.storage import load_viewpoints_hdf5

        viewpoint = load_viewpoints_hdf5(h5_path)
        positions = viewpoint.positions
        normals = viewpoint.normals
        wd_m = viewpoint.working_distance_m

        n = np.linalg.norm(normals, axis=1, keepdims=True)
        safe_normals = np.divide(
            normals, n,
            out=np.zeros_like(normals),
            where=n > 1e-12,
        )
        return positions + safe_normals * wd_m, wd_m

    def draw_points(self, points_local, colors=None, opacity: float = 0.9,
                                      highlight: Optional[int] = None):
        """뷰포인트 점들을 물체 로컬 좌표로 그린다.

        ``highlight`` 를 주면 그 인덱스 하나만 크고 노랗게 — tilt 중심으로 어느 점을 골랐는지
        스테이지에서 바로 보이게 한다(색 배열이 이미 있으면 그 점만 덮어쓴다).
        """
        import omni.usd
        from pxr import Gf, UsdGeom, Vt

        stage = omni.usd.get_context().get_stage()
        self.delete_points(log=False)

        widths = [VIEWPOINT_POINT_WIDTH_M] * len(points_local)
        if highlight is not None and 0 <= highlight < len(points_local):
            widths[highlight] = VIEWPOINT_POINT_WIDTH_M * VIEWPOINT_HIGHLIGHT_SCALE
            colors = (list(colors) if colors is not None
                      else [(0.0, 0.85, 1.0)] * len(points_local))
            colors[highlight] = (1.0, 0.85, 0.0)

        UsdGeom.Xform.Define(stage, VIEWPOINTS_ROOT_PRIM)
        points = UsdGeom.Points.Define(stage, VIEWPOINTS_POINTS_PRIM)
        points.CreatePointsAttr(Vt.Vec3fArray([
            Gf.Vec3f(float(p[0]), float(p[1]), float(p[2]))
            for p in points_local
        ]))
        points.CreateWidthsAttr(Vt.FloatArray(widths))

        if colors is None:
            points.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.0, 0.85, 1.0)]))
        elif len(colors) == len(points_local):
            color_primvar = points.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
            color_primvar.Set(Vt.Vec3fArray([
                Gf.Vec3f(float(c[0]), float(c[1]), float(c[2]))
                for c in colors
            ]))
        else:
            raise ValueError(
                f"color count {len(colors)} does not match point count {len(points_local)}"
            )

        points.CreateDisplayOpacityAttr(Vt.FloatArray([float(opacity)]))

    def on_show_viewpoints(self):
        """Visualize camera viewpoints from the selected h5 as object-local USD points."""
        h5 = self.w._h5_path_model.get_value_as_string().strip()
        if not h5:
            self.w._append_log("[viewpoints] pick a viewpoints .h5 first (Browse...).")
            return
        if not Path(h5).exists():
            self.w._append_log(f"[viewpoints] h5 not found: {h5}")
            return

        import omni.usd

        stage = omni.usd.get_context().get_stage()
        target_prim = stage.GetPrimAtPath(TARGET_OBJECT_PRIM)
        if not target_prim or not target_prim.IsValid():
            self.w._append_log("[viewpoints] no target object on stage - Load Object first.")
            return

        try:
            points_local, wd_m = self.load_points(h5)
        except Exception as e:
            self.w._append_log(f"[viewpoints] load failed: {e}")
            return
        # Adopt this viewpoint set's camera snapshot as the FOV/range default.
        # config 와 달라도 경고하지 않는다 — WD/FOV 는 viewpoint 생성 시 고르는 값이고
        # (viewpoint_studio / viewpoint cli), 스펙칸이 방금 그 값으로 맞춰졌다. 기하학적으로
        # 불가능한 WD 만 load_viewpoints_hdf5 가 잡는다(config.working_distance_error).
        self.w.camera.sync_spec_from_h5(h5)

        self.draw_points(points_local)

        self.w._append_log(
            f"[viewpoints] displayed {len(points_local)} camera points under "
            f"{VIEWPOINTS_ROOT_PRIM} (working distance={wd_m * 1000:.1f} mm)")

    def delete_points(self, log: bool):
        from isaacsim.core.utils import prims

        if prims.is_prim_path_valid(VIEWPOINTS_ROOT_PRIM):
            prims.delete_prim(VIEWPOINTS_ROOT_PRIM)
            if log:
                self.w._append_log(f"[viewpoints] cleared {VIEWPOINTS_ROOT_PRIM}")
        elif log:
            self.w._append_log("[viewpoints] nothing to clear")

    def on_clear_viewpoints(self):
        self.delete_points(log=True)

    def on_browse_h5(self):
        """Open Omni file picker pre-rooted at data/{object}/viewpoint/."""
        start_dir = self.w._start_dir_for(self.w._h5_path_model, "viewpoint")
        # 고른 즉시 카메라 스펙을 그 h5 스냅샷으로 맞춘다 — 스펙 입력칸이 바로 아래 있어서
        # 파일을 고르면 따라 바뀔 거라고 기대하게 된다(Show Viewpoints 를 눌러야만 바뀌면 놀란다).
        self.w._open_file_picker("Select viewpoints .h5", self.w._h5_path_model,
                               "HDF5 (*.h5)", ".h5", start_dir,
                               on_selected=self.w.camera.sync_spec_from_h5)

    # ------------------------------------------------------------------
    # Preview panel callbacks
    # ------------------------------------------------------------------
