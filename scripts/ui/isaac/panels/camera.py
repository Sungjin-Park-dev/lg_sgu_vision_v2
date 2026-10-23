"""카메라 패널 — 두 검사 카메라(프리뷰 고스트·실로봇)의 스펙(FOV·WD)과 오버레이.

  스펙      ONE editable camera spec (mm) 을 두 카메라가 공유한다. 프리뷰 고스트와 실 로봇은 같은 물리
            카메라의 두 표현이라, 스펙이 갈리면 프리뷰가 실제와 다른 화각을 보여주는 거짓말이 된다.
            편집하면 그 카메라의 USD intrinsic 에 적용되고, 공유 default 는 로드된 viewpoint h5 의
            카메라 스펙(Show Viewpoints 가 갱신, Reset 대상). 입력값 자체는 카메라별로 분리(테스트용).
  FOV 평면   camera_optical_frame 아래 WD 거리에 촬영 사각형
  Range ray  FOV 격자 광선을 물체 메시에 쏴 실제 거리 표시(살아 움직이는 카메라를 따라 재투사)
  충돌 구    cuRobo 로봇 yml 의 collision sphere 를 링크 아래 그린다(camera_link 포함)
  뷰포트     검사 카메라 뷰포트를 정사각으로 유지하고 카메라 prim 을 마우스 조작에서 잠근다

창(window)에서 쓰는 것: _ui·_fields·_lock·_lock_view_only·_num_field·_append_log·_DIM_WIDGET_STYLE·
_real_graph_path(렌더 프로덕트 해상도)·_current_object. build_view_ui(key) 는 Preview/Execute 패널이
자기 폴더 안에서 부른다(key = "preview" | "execute").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.isaac import scene as urctl
from core.isaac.ghost import np_to_gf
from ui.isaac.constants import (
    CAMERA_COLLISION_LINKS, CAMERA_RANGE_GRID, CAMERA_RANGE_HIT_WIDTH_M, CAMERA_RANGE_RAY_WIDTH_M, CAMERA_RANGE_SCOPE_NAME, CAMERA_RANGE_UPDATE_DT, COLLISION_SPHERES_SCOPE_NAME, FOV_PLANE_CENTERLINE_WIDTH_M, FOV_PLANE_OUTLINE_WIDTH_M, FOV_PLANE_SCOPE_NAME, GHOST_ROOT_PATH, TARGET_OBJECT_PRIM,
)


class CameraPanel:
    def __init__(self, window):
        self.w = window
        from common import config as _cfg
        self.spec_default = {
            "fov_w": float(_cfg.CAMERA_FOV_WIDTH_MM),
            "fov_h": float(_cfg.CAMERA_FOV_HEIGHT_MM),
            "wd": float(_cfg.CAMERA_WORKING_DISTANCE_MM),
        }
        self._render_resolution = (_cfg.CAMERA_PUBLISH_W, _cfg.CAMERA_PUBLISH_H)
        #   preview -> InspectionCameraPreview (ghost, Preview panel)
        #   execute -> InspectionCamera        (real robot, Execute panel)
        # 각 타깃은 자기만의 스펙 모델을 갖는다(_make_target).
        self.targets = {
            "preview": self._make_target("preview", "InspectionCameraPreview", GHOST_ROOT_PATH),
            "execute": self._make_target("execute", "InspectionCamera", urctl.STAGE_PATH),
        }
        # Camera-range live update: cached object mesh (world) + throttle accum.
        self._range_trimesh = None
        self._range_accum = 0.0

    def invalidate_object_geometry(self):
        """물체가 바뀌거나 옮겨졌다 — range ray 가 다음에 메시를 다시 뽑게 한다."""
        self._range_trimesh = None

    def pump(self, dt: float, *, paused: bool = False):
        """프레임마다. paused(촬영 중)면 range ray 를 다시 그리지 않는다 — 그 선이 스캔 카메라 depth 에 찍힌다."""
        try:
            if not paused:
                self._tick_ranges(dt)
        except Exception:  # noqa: BLE001
            pass
        # Keep inspection-camera viewports square so the full FOV is shown, and
        # keep the cameras mouse-locked (UI-only control).
        self._lock_inspection_viewports()
        try:
            self._lock_camera_prims()
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _find_prim_by_name(stage, robot_root: str, prim_name: str):
        root = stage.GetPrimAtPath(robot_root)
        if not root or not root.IsValid():
            return None
        for prim in stage.Traverse():
            p = str(prim.GetPath())
            if f"/{COLLISION_SPHERES_SCOPE_NAME}/" in p:
                continue
            if f"/{FOV_PLANE_SCOPE_NAME}/" in p:
                continue
            # `+ "/"` so root="/World/UR20" does not also match the sibling
            # ghost "/World/UR20_preview".
            if (p == robot_root or p.startswith(robot_root + "/")) and prim.GetName() == prim_name:
                return prim
        return None

    def _make_target(self, key, camera_name, root_path):
        """Per-camera state incl. its OWN spec models (UI 입력값은 카메라별 분리; 기본값만
        공유 default 에서 시작). 편집하면 이 카메라만 갱신한다(_on_camera_spec_changed(key))."""
        ui = self.w._ui
        d = self.spec_default
        t = {
            "key": key,
            "camera": camera_name,        # InspectionCamera / InspectionCameraPreview
            "root": root_path,            # robot root the camera lives under
            "fov_w": ui.SimpleFloatModel(float(d["fov_w"])),
            "fov_h": ui.SimpleFloatModel(float(d["fov_h"])),
            "wd": ui.SimpleFloatModel(float(d["wd"])),
            "fov_on": False,
            "range_on": False,
            "btn_fov": None,
            "btn_range": None,
            "cam_prim_path": None,        # cached camera prim path
            "updating": False,            # suppress apply/redraw on batch set
        }
        for fld in ("fov_w", "fov_h", "wd"):
            t[fld].add_value_changed_fn(lambda *_a, _k=key: self._on_camera_spec_changed(_k))
        return t

    def build_view_ui(self, key):
        """카메라별 스펙 입력 + 시각화 토글. 입력값은 이 카메라만의 모델(분리, 테스트용),
        Reset 은 공유 default(로드된 뷰포인트 값)로 되돌린다.

        이 줄 전체가 _lock_view_only 다 — 긴 작업 중에도 살아 있다. 스펙 칸까지 포함하는
        이유: 토글만 살려두고 값을 못 고치면 반쪽이다(화각을 바꿔가며 보는 게 목적이다).
        스펙 편집은 USD 카메라의 intrinsic 과 화면의 선만 바꾸고, 이미 만들어진 궤적이나
        도는 중인 작업에는 닿지 않는다.
        """
        ui = self.w._ui
        t = self.targets[key]
        with ui.HStack(height=22, spacing=6):
            ui.Label("FOV W", width=44)
            self.w._lock_view_only(ui.FloatField(model=t["fov_w"], width=60))
            ui.Label("FOV H", width=44)
            self.w._lock_view_only(ui.FloatField(model=t["fov_h"], width=60))
            ui.Label("WD", width=24)
            self.w._lock_view_only(ui.FloatField(model=t["wd"], width=60))
            self.w._lock_view_only(ui.Button(
                "Reset", width=64, clicked_fn=lambda k=key: self._on_reset_camera_spec(k)))
        with ui.HStack(height=28, spacing=6):
            t["btn_fov"] = self.w._lock_view_only(ui.Button(
                "Show FOV", clicked_fn=lambda k=key: self.on_toggle_fov(k)))
            t["btn_range"] = self.w._lock_view_only(ui.Button(
                "Show Camera Range", clicked_fn=lambda k=key: self.on_toggle_range(k)))

    def _find_camera_prim(self, stage, key):
        """The UsdGeom.Camera prim for this target (cached), or None."""
        from pxr import UsdGeom
        t = self.targets[key]
        p = t.get("cam_prim_path")
        if p:
            prim = stage.GetPrimAtPath(p)
            if prim and prim.IsValid() and prim.IsA(UsdGeom.Camera):
                return prim
        frame = self._find_prim_by_name(stage, t["root"], urctl.CAMERA_OPTICAL_FRAME_NAME)
        if frame is None or not frame.IsValid():
            return None
        cam_path = f"{frame.GetPath()}/{t['camera']}"
        prim = stage.GetPrimAtPath(cam_path)
        if prim and prim.IsValid() and prim.IsA(UsdGeom.Camera):
            t["cam_prim_path"] = cam_path
            return prim
        return None

    @staticmethod
    def _lock_camera_prim(prim):
        """Prevent viewport (mouse) navigation from moving this camera — control
        is UI-only. Omniverse honours the bool attr omni:kit:cameraLock."""
        from pxr import Sdf
        try:
            a = prim.GetAttribute("omni:kit:cameraLock")
            if not a or not a.IsValid():
                a = prim.CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool)
            if a.Get() is not True:
                a.Set(True)
        except Exception:  # noqa: BLE001
            pass

    def _lock_camera_prims(self):
        """Keep both inspection cameras mouse-locked every frame (idempotent)."""
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        for key in self.targets:
            prim = self._find_camera_prim(stage, key)
            if prim is not None:
                self._lock_camera_prim(prim)

    @staticmethod
    def _get_viewport_windows():
        """All viewport windows, trying both module homes across Kit versions."""
        import importlib
        for mod in ("omni.kit.viewport.window", "omni.kit.viewport.utility"):
            try:
                fn = getattr(importlib.import_module(mod),
                             "get_viewport_window_instances", None)
                if fn is not None:
                    wins = list(fn())
                    if wins:
                        return wins
            except Exception:  # noqa: BLE001
                continue
        return []

    def _lock_inspection_viewports(self, verbose=False):
        """Keep every viewport showing InspectionCamera / InspectionCameraPreview
        at a 1:1 render aspect, so the square FOV is shown in full (letterboxed)
        rather than cropped by a rectangular window — matching the square range
        rays. Runs every frame; a no-op once square, re-squares on resize."""
        wins = self._get_viewport_windows()
        if verbose and not wins:
            self.w._append_log("[cam] no viewport windows found (API unavailable)")
        for win in wins:
            vp = getattr(win, "viewport_api", None)
            if vp is None:
                continue
            cp = getattr(vp, "camera_path", None)
            res = getattr(vp, "resolution", None)
            cp_s = str(cp) if cp is not None else ""
            is_insp = (cp_s.endswith("/InspectionCamera")
                       or cp_s.endswith("/InspectionCameraPreview"))
            if verbose:
                self.w._append_log(f"[cam] viewport cam={cp_s or '?'} res={res} insp={is_insp}")
            if not is_insp or not res or not res[0] or not res[1]:
                continue
            w, h = int(res[0]), int(res[1])
            if w != h:
                n = max(w, h)
                try:
                    vp.resolution = (n, n)
                    if verbose:
                        self.w._append_log(f"[cam] locked {cp_s} -> {n}x{n}")
                except Exception as e:  # noqa: BLE001
                    if verbose:
                        self.w._append_log(f"[cam] set resolution failed: {e}")

    def _delete_fov_plane(self, key, log):
        import omni.usd
        from isaacsim.core.utils import prims

        root = self.targets[key]["root"]
        stage = omni.usd.get_context().get_stage()
        paths = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if prim.GetName() == FOV_PLANE_SCOPE_NAME
            and str(prim.GetPath()).startswith(root + "/")
        ]
        for path in sorted(paths, key=len, reverse=True):
            prims.delete_prim(path)
        if log:
            self.w._append_log(
                f"[fov:{key}] cleared {len(paths)} plane(s)"
                if paths else f"[fov:{key}] nothing to clear"
            )

    def spec_m(self, key):
        """This target's spec (fov_w, fov_h, wd) in meters, or None if invalid."""
        t = self.targets[key]
        fov_w_m = float(t["fov_w"].get_value_as_float()) / 1000.0
        fov_h_m = float(t["fov_h"].get_value_as_float()) / 1000.0
        wd_m = float(t["wd"].get_value_as_float()) / 1000.0
        if fov_w_m <= 0.0 or fov_h_m <= 0.0 or wd_m <= 0.0:
            self.w._append_log(
                f"[cam:{key}] invalid spec: FOV={fov_w_m * 1000:.1f}x"
                f"{fov_h_m * 1000:.1f} mm, WD={wd_m * 1000:.1f} mm"
            )
            return None
        return fov_w_m, fov_h_m, wd_m

    def _apply_camera_spec_to_camera(self, key):
        """Push this target's spec to its camera so the VIEW matches the UI:
        focalLength=WD, horizontal/verticalAperture=FOV (footprint model —
        see scene.setup_inspection_camera). Silent (called on every edit)."""
        import omni.usd
        from pxr import Gf, UsdGeom

        from common import config as _config

        t = self.targets[key]
        fov_w_mm = float(t["fov_w"].get_value_as_float())
        fov_h_mm = float(t["fov_h"].get_value_as_float())
        wd_mm = float(t["wd"].get_value_as_float())
        if fov_w_mm <= 0.0 or fov_h_mm <= 0.0 or wd_mm <= 0.0:
            return
        stage = omni.usd.get_context().get_stage()
        prim = self._find_camera_prim(stage, key)
        if prim is None:
            return
        cam = UsdGeom.Camera(prim)
        cam.GetFocalLengthAttr().Set(wd_mm)
        cam.GetHorizontalApertureAttr().Set(fov_w_mm)
        cam.GetVerticalApertureAttr().Set(fov_h_mm)
        cam.GetFocusDistanceAttr().Set(wd_mm * 1e-3)
        # 스펙을 다시 밀 때 clipping 도 같이 — 손으로 만졌거나 옛 스테이지에서 온 카메라의
        # near(0.01) 가 남아 있으면 화면이 자기 렌즈 배럴로 가득 찬다.
        cam.GetClippingRangeAttr().Set(
            Gf.Vec2f(float(_config.CAMERA_NEAR_CLIP_M), float(_config.CAMERA_FAR_CLIP_M)))

    def _tick_ranges(self, dt):
        """Throttled per-frame re-cast so the range rays follow the camera as the
        robot moves. Uses the cached object mesh (Load Object / re-toggle to
        refresh it after moving the object)."""
        if not any(t["range_on"] for t in self.targets.values()):
            self._range_accum = 0.0
            return
        self._range_accum += dt
        if self._range_accum < CAMERA_RANGE_UPDATE_DT:
            return
        self._range_accum = 0.0
        for key, t in self.targets.items():
            if t["range_on"]:
                self._draw_camera_range_rays(key)

    def _draw_fov_rectangle(self, key) -> bool:
        """Draw the FOV as a rectangle at the working distance under this target's
        optical frame (footprint), from its editable spec. Returns True on draw."""
        import omni.usd
        from pxr import Gf, UsdGeom, Vt

        stage = omni.usd.get_context().get_stage()
        robot_root = self.targets[key]["root"]
        if not stage.GetPrimAtPath(robot_root).IsValid():
            self.w._append_log(f"[fov:{key}] robot not found: {robot_root}")
            return False
        camera_frame = self._find_prim_by_name(
            stage, robot_root, urctl.CAMERA_OPTICAL_FRAME_NAME,
        )
        if camera_frame is None or not camera_frame.IsValid():
            self.w._append_log(
                f"[fov:{key}] {urctl.CAMERA_OPTICAL_FRAME_NAME} not found under {robot_root}"
            )
            return False
        spec = self.spec_m(key)
        if spec is None:
            return False
        fov_w_m, fov_h_m, wd_m = spec

        self._delete_fov_plane(key, log=False)
        half_w = fov_w_m * 0.5
        half_h = fov_h_m * 0.5
        corners = [
            Gf.Vec3f(-half_w, -half_h, wd_m),
            Gf.Vec3f( half_w, -half_h, wd_m),
            Gf.Vec3f( half_w,  half_h, wd_m),
            Gf.Vec3f(-half_w,  half_h, wd_m),
        ]
        scope_path = f"{camera_frame.GetPath()}/{FOV_PLANE_SCOPE_NAME}"
        UsdGeom.Xform.Define(stage, scope_path)

        plane = UsdGeom.Mesh.Define(stage, f"{scope_path}/Plane")
        plane.CreatePointsAttr(Vt.Vec3fArray(corners))
        plane.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
        plane.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
        plane.CreateDoubleSidedAttr(True)
        plane.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.78, 0.05)]))
        plane.CreateDisplayOpacityAttr(Vt.FloatArray([0.22]))

        outline_points = corners + [corners[0]]
        outline = UsdGeom.BasisCurves.Define(stage, f"{scope_path}/Outline")
        outline.CreateTypeAttr(UsdGeom.Tokens.linear)
        outline.CreateCurveVertexCountsAttr(Vt.IntArray([len(outline_points)]))
        outline.CreatePointsAttr(Vt.Vec3fArray(outline_points))
        outline.CreateWidthsAttr(Vt.FloatArray([FOV_PLANE_OUTLINE_WIDTH_M]))
        outline.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        outline.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.38, 0.0)]))
        outline.CreateDisplayOpacityAttr(Vt.FloatArray([0.95]))

        center_line = UsdGeom.BasisCurves.Define(stage, f"{scope_path}/WorkingDistance")
        center_line.CreateTypeAttr(UsdGeom.Tokens.linear)
        center_line.CreateCurveVertexCountsAttr(Vt.IntArray([2]))
        center_line.CreatePointsAttr(Vt.Vec3fArray([
            Gf.Vec3f(0.0, 0.0, 0.0),
            Gf.Vec3f(0.0, 0.0, wd_m),
        ]))
        center_line.CreateWidthsAttr(Vt.FloatArray([FOV_PLANE_CENTERLINE_WIDTH_M]))
        center_line.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        center_line.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.0, 0.85, 1.0)]))
        center_line.CreateDisplayOpacityAttr(Vt.FloatArray([0.95]))

        self.w._append_log(
            f"[fov:{key}] rectangle {fov_w_m * 1000:.1f}x{fov_h_m * 1000:.1f} mm "
            f"@ WD={wd_m * 1000:.1f} mm under {camera_frame.GetPath()}"
        )
        return True

    def on_toggle_fov(self, key):
        """Toggle this target's FOV rectangle on/off."""
        t = self.targets[key]
        if t["fov_on"]:
            self._delete_fov_plane(key, log=True)
            t["fov_on"] = False
            if t["btn_fov"] is not None:
                t["btn_fov"].text = "Show FOV"
        elif self._draw_fov_rectangle(key):
            t["fov_on"] = True
            if t["btn_fov"] is not None:
                t["btn_fov"].text = "Hide FOV"

    def _object_world_trimesh(self, stage):
        """Build a trimesh of /World/target_object in WORLD coordinates (every
        UsdGeom.Mesh under it, polygons triangulated). None if no geometry."""
        import numpy as np
        import trimesh
        from pxr import Usd, UsdGeom

        root = stage.GetPrimAtPath(TARGET_OBJECT_PRIM)
        if not root or not root.IsValid():
            return None
        verts_all, faces_all, offset = [], [], 0
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            idx = mesh.GetFaceVertexIndicesAttr().Get()
            if not pts or not counts or not idx:
                continue
            M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            wp = np.array([list(M.Transform(p)) for p in pts], dtype=np.float64)
            tris, k = [], 0
            for c in counts:
                for t in range(1, c - 1):
                    tris.append((idx[k], idx[k + t], idx[k + t + 1]))
                k += c
            if not tris:
                continue
            faces_all.append(np.array(tris, dtype=np.int64) + offset)
            verts_all.append(wp)
            offset += len(wp)
        if not verts_all:
            return None
        return trimesh.Trimesh(
            vertices=np.vstack(verts_all), faces=np.vstack(faces_all), process=False,
        )

    def _delete_camera_range(self, key, log):
        import omni.usd
        from isaacsim.core.utils import prims

        scope = f"/World/{CAMERA_RANGE_SCOPE_NAME}_{key}"
        stage = omni.usd.get_context().get_stage()
        if stage.GetPrimAtPath(scope).IsValid():
            prims.delete_prim(scope)
            if log:
                self.w._append_log(f"[range:{key}] cleared")
        elif log:
            self.w._append_log(f"[range:{key}] nothing to clear")

    def _draw_camera_range_rays(self, key, verbose=False) -> bool:
        """Cast an N×N grid of rays across this camera's FOV from the optical
        origin and draw each one to where it hits /World/target_object (ray-mesh
        intersection), in world space under an identity /World scope. Rebuilt in
        place by the per-frame tick so the rays follow the camera. `verbose`
        logs (toggle only) — the tick stays silent."""
        import numpy as np
        import omni.usd
        from pxr import Gf, Usd, UsdGeom, Vt

        stage = omni.usd.get_context().get_stage()
        robot_root = self.targets[key]["root"]
        # Gate on robot visibility so the rays behave like the FOV rectangle
        # (a child of the frame): the preview ghost is hidden until Load & Preview,
        # so its range must not show either. The real robot is always visible.
        root_prim = stage.GetPrimAtPath(robot_root)
        if (not root_prim or not root_prim.IsValid()
                or UsdGeom.Imageable(root_prim).ComputeVisibility(Usd.TimeCode.Default())
                == UsdGeom.Tokens.invisible):
            self._delete_camera_range(key, log=False)
            if verbose:
                self.w._append_log(f"[range:{key}] robot hidden - Load & Preview first.")
            return False
        camera_frame = self._find_prim_by_name(
            stage, robot_root, urctl.CAMERA_OPTICAL_FRAME_NAME,
        )
        if camera_frame is None or not camera_frame.IsValid():
            if verbose:
                self.w._append_log(
                    f"[range:{key}] {urctl.CAMERA_OPTICAL_FRAME_NAME} not found under {robot_root}"
                )
            return False
        spec = self.spec_m(key)
        if spec is None:
            return False
        fov_w_m, fov_h_m, wd_m = spec

        if self._range_trimesh is None:
            self._range_trimesh = self._object_world_trimesh(stage)
        tm = self._range_trimesh
        if tm is None:
            if verbose:
                self.w._append_log("[range] no target object mesh - Load Object first.")
            return False

        M = UsdGeom.Xformable(camera_frame).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        origin = np.array(list(M.Transform(Gf.Vec3d(0.0, 0.0, 0.0))), dtype=np.float64)
        # Match the ray grid to the aspect of the viewport actually showing this
        # camera: a non-square window conforms the square aperture and crops the
        # top/bottom (or sides), so the full square would put rays outside the
        # real view. When no such viewport exists, use the full aperture.
        # Full square FOV. The inspection viewports are locked to a 1:1 render
        # aspect (_lock_inspection_viewports), so the camera view shows the whole
        # square (letterboxed) and matches these rays instead of cropping it.
        gx = np.linspace(-fov_w_m * 0.5, fov_w_m * 0.5, CAMERA_RANGE_GRID)
        gy = np.linspace(-fov_h_m * 0.5, fov_h_m * 0.5, CAMERA_RANGE_GRID)
        dirs = []
        for y in gy:
            for x in gx:
                d_world = M.TransformDir(Gf.Vec3d(float(x), float(y), float(wd_m)))
                v = np.array([d_world[0], d_world[1], d_world[2]], dtype=np.float64)
                nrm = np.linalg.norm(v)
                if nrm > 1e-12:
                    dirs.append(v / nrm)
        dirs = np.array(dirs, dtype=np.float64)

        try:
            locs, ray_idx, _tri = tm.ray.intersects_location(
                np.tile(origin, (len(dirs), 1)), dirs, multiple_hits=False,
            )
        except Exception as e:  # noqa: BLE001 — raycast backend / geometry issue
            if verbose:
                self.w._append_log(f"[range:{key}] raycast failed: {e}")
            return False

        origin_f = Gf.Vec3f(float(origin[0]), float(origin[1]), float(origin[2]))
        seg_points, seg_counts, hit_pts = [], [], []
        by_ray = {int(r): locs[i] for i, r in enumerate(ray_idx)}
        for i in range(len(dirs)):
            p = by_ray.get(i)
            if p is None:
                continue
            hp = Gf.Vec3f(float(p[0]), float(p[1]), float(p[2]))
            seg_points.extend([origin_f, hp])
            seg_counts.append(2)
            hit_pts.append(hp)

        # No delete: update the prims in place each tick so they follow the
        # camera. If nothing hits right now, clear (leaving the toggle on).
        if not seg_points:
            self._delete_camera_range(key, log=False)
            if verbose:
                self.w._append_log(f"[range:{key}] no rays hit the object (check pose / FOV).")
            return False

        # Identity /World scope: the ray endpoints are already world-space, so
        # they must NOT sit under a transformed parent (that double-transforms).
        scope_path = f"/World/{CAMERA_RANGE_SCOPE_NAME}_{key}"
        UsdGeom.Xform.Define(stage, scope_path)
        rays = UsdGeom.BasisCurves.Define(stage, f"{scope_path}/Rays")
        rays.CreateTypeAttr(UsdGeom.Tokens.linear)
        rays.CreateCurveVertexCountsAttr(Vt.IntArray(seg_counts))
        rays.CreatePointsAttr(Vt.Vec3fArray(seg_points))
        rays.CreateWidthsAttr(Vt.FloatArray([CAMERA_RANGE_RAY_WIDTH_M]))
        rays.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        rays.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.1, 1.0, 0.35)]))
        rays.CreateDisplayOpacityAttr(Vt.FloatArray([0.9]))

        hits = UsdGeom.Points.Define(stage, f"{scope_path}/Hits")
        hits.CreatePointsAttr(Vt.Vec3fArray(hit_pts))
        hits.CreateWidthsAttr(Vt.FloatArray([CAMERA_RANGE_HIT_WIDTH_M] * len(hit_pts)))
        hits.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.2, 0.2)]))

        if verbose:
            self.w._append_log(
                f"[range:{key}] {len(hit_pts)}/{len(dirs)} rays hit object "
                f"(FOV {fov_w_m * 1000:.1f}x{fov_h_m * 1000:.1f} mm @ WD={wd_m * 1000:.1f} mm)"
            )
        return True

    def on_toggle_range(self, key):
        """Toggle this target's camera-range rays. While on, the per-frame tick
        re-casts so the rays follow the camera as the robot moves."""
        t = self.targets[key]
        if t["range_on"]:
            t["range_on"] = False
            self._delete_camera_range(key, log=True)
            if t["btn_range"] is not None:
                t["btn_range"].text = "Show Camera Range"
        else:
            t["range_on"] = True
            self._range_trimesh = None  # re-extract object geometry fresh
            self._lock_inspection_viewports(verbose=True)  # diag: what viewports/res
            self._draw_camera_range_rays(key, verbose=True)
            if t["btn_range"] is not None:
                t["btn_range"].text = "Hide Camera Range"

    def _on_camera_spec_changed(self, key):
        """이 카메라 스펙이 바뀌면 그 카메라의 intrinsic + 켜진 시각화만 갱신한다.
        UI 입력값은 카메라별 분리라 다른 카메라는 안 건드린다."""
        t = self.targets[key]
        if t["updating"]:
            return
        self._apply_camera_spec_to_camera(key)
        if t["fov_on"]:
            self._draw_fov_rectangle(key)
        if t["range_on"]:
            self._draw_camera_range_rays(key)
        if key == "execute":
            self._apply_render_resolution()

    def _apply_render_resolution(self):
        """ROS 렌더 프로덕트 해상도를 실 카메라(execute)의 FOV 종횡비에 맞춘다.

        USD 카메라는 세로 화각을 렌더 해상도 비율에서 다시 계산하므로(verticalAperture 는
        사실상 무시), 해상도 비율이 FOV 비율과 다르면 퍼블리시 이미지가 FOV_H 를 덮지 않는다.
        렌더 프로덕트는 실 카메라(InspectionCamera) 것이므로 execute 스펙을 쓴다.
        """
        from common import config as _config

        t = self.targets["execute"]
        fov_w_mm = float(t["fov_w"].get_value_as_float())
        fov_h_mm = float(t["fov_h"].get_value_as_float())
        if fov_w_mm <= 0.0 or fov_h_mm <= 0.0:
            return
        wh = _config.publish_resolution(fov_w_mm, fov_h_mm)
        if wh == self._render_resolution:
            return                      # 스펙 편집마다 그래프를 건드리지 않는다
        try:
            urctl.set_render_resolution(self.w._real_graph_path, wh[0], wh[1])
        except Exception as e:  # noqa: BLE001 — RP 노드가 없을 수 있다(카메라 없이 그래프 생성)
            self.w._append_log(f"[cam] render product resize skipped: {e}")
            return
        self._render_resolution = wh
        self.w._append_log(
            f"[cam] render product -> {wh[0]}x{wh[1]} "
            f"(FOV {fov_w_mm:.0f}x{fov_h_mm:.0f} mm)")

    def _set_camera_spec_mm(self, key, fov_w_mm, fov_h_mm, wd_mm):
        """한 카메라의 스펙 세 필드를 한 번에 설정(적용/재그리기 한 번)."""
        t = self.targets[key]
        t["updating"] = True
        try:
            t["fov_w"].set_value(float(fov_w_mm))
            t["fov_h"].set_value(float(fov_h_mm))
            t["wd"].set_value(float(wd_mm))
        finally:
            t["updating"] = False
        self._apply_camera_spec_to_camera(key)
        if t["fov_on"]:
            self._draw_fov_rectangle(key)
        if t["range_on"]:
            self._draw_camera_range_rays(key)
        if key == "execute":
            self._apply_render_resolution()

    def _on_reset_camera_spec(self, key):
        """이 카메라 스펙을 공유 default(로드된 뷰포인트를 만들 때 쓴 값)로 되돌린다."""
        d = self.spec_default
        self._set_camera_spec_mm(key, d["fov_w"], d["fov_h"], d["wd"])
        self.w._append_log(
            f"[cam:{key}] reset to viewpoint default "
            f"(FOV {d['fov_w']:.0f}x{d['fov_h']:.0f} mm, WD {d['wd']:.0f} mm)")

    def sync_spec_from_h5(self, h5_path: str):
        """공유 default 를 viewpoint h5 스냅샷으로 갱신하고 두 카메라를 그 값으로 맞춘다.
        (이후 사용자가 카메라별로 다르게 편집 가능.) Best-effort."""
        try:
            from core.viewpoint.storage import load_viewpoints_hdf5
            vp = load_viewpoints_hdf5(h5_path)
        except Exception as e:  # noqa: BLE001 — snapshot is best-effort
            self.w._append_log(f"[cam] could not read camera spec from h5: {e}")
            return
        self.spec_default = {
            "fov_w": float(vp.fov_width_mm),
            "fov_h": float(vp.fov_height_mm),
            "wd": float(vp.working_distance_mm),
        }
        for key in self.targets:
            self._set_camera_spec_mm(
                key, self.spec_default["fov_w"],
                self.spec_default["fov_h"], self.spec_default["wd"])
        self.w._append_log(
            f"[cam] default <- snapshot {vp.fov_width_mm:.1f}x"
            f"{vp.fov_height_mm:.1f} mm @ WD={vp.working_distance_mm:.1f} mm (both cameras)"
        )

    @staticmethod
    def _load_collision_spheres():
        import yaml
        from common import config as _config

        robot_cfg_path = (
            _config.PROJECT_ROOT
            / "workcell"
            / "robot"
            / _config.DEFAULT_ROBOT_CONFIG
        )
        with open(robot_cfg_path) as f:
            cfg = yaml.safe_load(f)
        kin = cfg["robot_cfg"]["kinematics"]
        urdf_path = (
            _config.PROJECT_ROOT
            / "workcell"
            / "robot"
            / Path(kin["urdf_path"]).name
        )
        sphere_buffer = kin.get("collision_sphere_buffer", 0.0)
        if isinstance(sphere_buffer, dict):
            buffer_by_link = {
                link_name: float(value)
                for link_name, value in sphere_buffer.items()
            }
        else:
            buffer_by_link = {
                link_name: float(sphere_buffer or 0.0)
                for link_name in kin["collision_spheres"]
            }
        collision_spheres = {
            link_name: [
                {
                    **sphere_cfg,
                    "radius": float(sphere_cfg["radius"])
                    + float(buffer_by_link.get(link_name, 0.0)),
                }
                for sphere_cfg in link_spheres
            ]
            for link_name, link_spheres in kin["collision_spheres"].items()
        }
        max_sphere_buffer = max(buffer_by_link.values(), default=0.0)
        return (
            robot_cfg_path,
            urdf_path,
            kin["collision_link_names"],
            collision_spheres,
            max_sphere_buffer,
        )

    @staticmethod
    def _find_link_prim(stage, robot_root: str, link_name: str):
        return CameraPanel._find_prim_by_name(stage, robot_root, link_name)

    @staticmethod
    def _rpy_xyz_to_np(rpy, xyz) -> np.ndarray:
        roll, pitch, yaw = (float(v) for v in rpy)
        x, y, z = (float(v) for v in xyz)
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
        T = np.eye(4)
        T[:3, :3] = rz @ ry @ rx
        T[:3, 3] = [x, y, z]
        return T

    @classmethod
    def _load_fixed_urdf_edges(cls, urdf_path: Path):
        import xml.etree.ElementTree as ET

        root = ET.parse(urdf_path).getroot()
        edges = {}
        for joint in root.findall("joint"):
            if joint.get("type") != "fixed":
                continue
            parent = joint.find("parent")
            child = joint.find("child")
            if parent is None or child is None:
                continue
            origin = joint.find("origin")
            xyz = (origin.get("xyz", "0 0 0").split() if origin is not None else ["0", "0", "0"])
            rpy = (origin.get("rpy", "0 0 0").split() if origin is not None else ["0", "0", "0"])
            edges[child.get("link")] = (
                parent.get("link"),
                cls._rpy_xyz_to_np(rpy, xyz),
            )
        return edges

    def _link_prim_or_fixed_frame(self, stage, robot_root: str, link_name: str,
                                  fixed_edges: dict):
        from pxr import UsdGeom

        link_prim = self._find_link_prim(stage, robot_root, link_name)
        if link_prim is not None and link_prim.IsValid():
            return link_prim

        chain = []
        current = link_name
        anchor_prim = None
        while current in fixed_edges:
            parent, T_parent_current = fixed_edges[current]
            chain.append((current, T_parent_current))
            anchor_prim = self._find_link_prim(stage, robot_root, parent)
            if anchor_prim is not None and anchor_prim.IsValid():
                break
            current = parent
        if anchor_prim is None or not anchor_prim.IsValid():
            return None

        T_anchor_link = np.eye(4)
        for _, T_parent_child in reversed(chain):
            T_anchor_link = T_anchor_link @ T_parent_child

        frame_root = f"{anchor_prim.GetPath()}/{COLLISION_SPHERES_SCOPE_NAME}/frames"
        UsdGeom.Xform.Define(stage, frame_root)
        frame = UsdGeom.Xform.Define(stage, f"{frame_root}/{link_name}")
        xf = UsdGeom.Xformable(frame)
        xf.ClearXformOpOrder()
        xf.AddTransformOp(opSuffix="urdfFixedFrame").Set(np_to_gf(T_anchor_link))
        return frame.GetPrim()

    def _delete_collision_spheres(self, log: bool):
        import omni.usd
        from isaacsim.core.utils import prims

        stage = omni.usd.get_context().get_stage()
        paths = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if prim.GetName() == COLLISION_SPHERES_SCOPE_NAME
        ]
        for path in sorted(paths, key=len, reverse=True):
            prims.delete_prim(path)
        if log:
            self.w._append_log(
                f"[spheres] cleared {len(paths)} collision sphere scope(s)"
                if paths else "[spheres] nothing to clear"
            )

    def on_show_collision_spheres(self):
        import omni.usd
        from pxr import Gf, UsdGeom, Vt

        stage = omni.usd.get_context().get_stage()
        robot_root = GHOST_ROOT_PATH
        if not stage.GetPrimAtPath(robot_root).IsValid():
            self.w._append_log(f"[spheres] ghost robot not found: {robot_root}")
            return

        try:
            cfg_path, urdf_path, collision_link_names, collision_spheres, sphere_buffer = (
                self._load_collision_spheres()
            )
            fixed_edges = self._load_fixed_urdf_edges(urdf_path)
        except Exception as e:
            self.w._append_log(f"[spheres] load failed: {e}")
            return

        self._delete_collision_spheres(log=False)

        n_spheres = 0
        missing_links = []
        for link_name in collision_link_names:
            link_prim = self._link_prim_or_fixed_frame(
                stage, robot_root, link_name, fixed_edges,
            )
            if link_prim is None or not link_prim.IsValid():
                missing_links.append(link_name)
                continue

            scope_path = f"{link_prim.GetPath()}/{COLLISION_SPHERES_SCOPE_NAME}"
            UsdGeom.Xform.Define(stage, scope_path)
            is_camera = link_name in CAMERA_COLLISION_LINKS
            color = Gf.Vec3f(1.0, 0.42, 0.08) if is_camera else Gf.Vec3f(0.2, 1.0, 0.35)
            opacity = 0.38 if is_camera else 0.22

            for i, sphere_cfg in enumerate(collision_spheres[link_name]):
                center = sphere_cfg["center"]
                radius = float(sphere_cfg["radius"])
                sphere = UsdGeom.Sphere.Define(stage, f"{scope_path}/s_{i:03d}")
                sphere.CreateRadiusAttr(radius)
                sphere.CreateDisplayColorAttr(Vt.Vec3fArray([color]))
                sphere.CreateDisplayOpacityAttr(Vt.FloatArray([opacity]))
                xf = UsdGeom.Xformable(sphere)
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(
                    float(center[0]), float(center[1]), float(center[2])
                ))
                n_spheres += 1

        msg = (
            f"[spheres] displayed {n_spheres} cuRobo collision spheres from "
            f"{cfg_path.name} under {robot_root}"
        )
        if sphere_buffer > 0.0:
            msg += f" (+{sphere_buffer * 1000:.1f} mm YAML buffer)"
        if missing_links:
            msg += f" (missing links: {', '.join(missing_links)})"
        self.w._append_log(msg)

    def on_clear_collision_spheres(self):
        self._delete_collision_spheres(log=True)
