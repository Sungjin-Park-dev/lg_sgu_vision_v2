"""Scan Object 패널 — 손목 depth 로 물체를 스캔해 메시를 복원한다(도면이 없을 때 이 파이프라인의 입력 만들기).

버튼 하나가 세 단계를 잇는다: scan_plan.py(서브프로세스, cuRobo) → 촬영(이 프로세스 안, pump 가
프레임마다 CaptureSession.step) → reconstruct.py(서브프로세스, Open3D). 결과는 data/{object}/scan/{run}/
이고, 확인·재복원·내보내기는 Viewpoint Studio 의 Scan 패널이 한다. sim 에서만 돈다 — 촬영이 실제
articulation 을 순간이동시키는데 real 에서는 /joint_states 미러가 같은 관절을 잡고 있다.

창(window)에서 쓰는 것: _ui·_fields·_row·_checkbox_row·_lock·_get_field·_append_log·_set_busy·_clear_busy·
_inspection_frames·_DIM_WIDGET_STYLE(위젯), _current_object·_scene·_mode·_pipeline_mode·_uv(상태),
_read_object_world_pose·_place_object_at(물체), _gen_runner·_ik_runner·_pub_runner·_sim_executor(다른 작업),
_preview·_pending_move(촬영이 로봇을 움직이므로 낡는 것들), _articulation_root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ui.isaac.constants import (
    ARUCO_MARKER_PRIM, CAMERA_RANGE_SCOPE_NAME, COLLISION_SPHERES_SCOPE_NAME, FOV_PLANE_SCOPE_NAME, GHOST_ROOT_PATH, SCAN_RECON_PRIM, SCAN_ROI_PRIM, SCAN_RUN_NAME_RE, TILT_FAN_SCOPE_NAME, VIEWPOINTS_ROOT_PRIM,
)
from ui.runner import SubprocessRunner

from common.config import PROJECT_ROOT   # 모듈 위치로 루트를 세지 않는다 — parents[n] 은 한 칸만 틀려도 cwd 가 scripts/ 가 된다


class ScanPanel:
    def __init__(self, window):
        self.w = window
        # 단계(None/"plan"/"capture"/"recon"), 촬영 세션, 실행 맥락, 숨긴 오버레이.
        # 계획과 복원은 같은 러너를 차례로 쓴다(앞 단계가 끝나야 다음을 띄우므로 겹치지 않는다).
        self.runner = SubprocessRunner()
        self.stage: Optional[str] = None
        self.session = None
        self.ctx: dict = {}
        self.cancel_requested = False
        self._hidden: list = []
        self.btn_scan = None
        self.btn_cancel = None
        self.status_label = None

    @property
    def running(self) -> bool:
        return self.stage is not None

    def pump(self):
        """프레임마다. 촬영 스텝은 러너 pump 보다 **먼저** — 계획 서브프로세스의 on_exit(러너 pump 안)가
        세션을 시작하므로, 순서가 반대면 시작 직후 렌더 없이 step 이 한 번 세어진다(step 은 "렌더 한 번
        뒤" 에만 불려야 한다 — CaptureSession 의 계약)."""
        if self.stage == "capture":
            self._step_capture()
        self.runner.pump()

    def build(self):
        ui = self.w._ui
        frame = ui.CollapsableFrame("Scan Object (no CAD)", height=0, collapsed=True)
        self.w._inspection_frames.append(frame)
        with frame:
            with ui.VStack(spacing=4):
                ui.Label(
                    "Scans the loaded object with a wrist depth camera (11 fixed views around it: "
                    "1 top, 4 at 50 deg, 6 at 25 deg) and rebuilds its mesh (sim only). Review, re-run "
                    "and export in Viewpoint Studio's Scan panel.",
                    height=44, word_wrap=True, style=self.w._DIM_WIDGET_STYLE)
                self.w._fields["scan_roi_r"] = self.w._row("ROI radius [m]", 0.20)
                with ui.HStack(height=26, spacing=6):
                    self.w._lock(ui.Button("ROI at Placement", clicked_fn=self.on_roi_at_placement))
                    self.w._lock(ui.Button("Update Radius", clicked_fn=self.on_update_roi))
                    self.w._lock(ui.Button("Hide ROI", width=80, clicked_fn=self.on_hide_roi))
                ui.Label("The sphere is centred where the object is placed (its pose, e.g. from the "
                         "ArUco marker). Radius ~ the object's largest size; a loose sphere is fine. "
                         "Move it with the gizmo if needed.",
                         height=44, word_wrap=True, style=self.w._DIM_WIDGET_STYLE)
                self.w._fields["scan_name"] = self.w._row("run name", "default")
                self.w._fields["scan_icp"] = self.w._checkbox_row("ICP pose refine", False)
                self.w._fields["scan_follow"] = self.w._checkbox_row("move along planned path", True)
                self.w._fields["scan_speed"] = self.w._row("playback speed [x]", 1.0)
                with ui.CollapsableFrame("Advanced", height=0, collapsed=True):
                    with ui.VStack(spacing=4):
                        self.w._fields["scan_pattern"] = self.w._checkbox_row(
                            "fixed 11-view pattern", False)
                        self.w._fields["scan_all_views"] = self.w._checkbox_row(
                            "all reachable directions", False)
                        self.w._fields["scan_n_views"] = self.w._row("candidate directions", 48)
                        self.w._fields["scan_standoff"] = self.w._row("standoff [m] (0 = sensor)", 0.0)
                        self.w._fields["scan_min_elev"] = self.w._row("min elevation [deg]", 15.0)
                        self.w._fields["scan_max_elev"] = self.w._row("max elevation [deg]", 85.0)
                        self.w._fields["scan_settle"] = self.w._row("settle frames", 2)
                        self.w._fields["scan_max_steps"] = self.w._row("max frames / pose", 60)
                with ui.HStack(height=28, spacing=6):
                    self.btn_scan = self.w._lock(ui.Button(
                        "Scan & Reconstruct", clicked_fn=self.on_scan))
                    self.btn_cancel = self.w._lock(ui.Button(
                        "Cancel", width=80, clicked_fn=self.on_cancel))
                with ui.HStack(height=26, spacing=6):
                    self.w._lock(ui.Button("Show Result", clicked_fn=self.on_show_result))
                    self.w._lock(ui.Button("Hide Result", clicked_fn=self.on_hide_result))
                self.status_label = ui.Label("idle", height=20, word_wrap=True,
                                                   style=self.w._DIM_WIDGET_STYLE)

    def _status(self, text: str, color: int = 0xFF999999):
        if self.status_label is not None:
            self.status_label.text = text
            self.status_label.style = {"color": color}

    def _draw_roi(self, center, radius: float):
        """ROI 구를 (다시) 그린다 — 면이 아니라 서로 직교하는 원 셋(와이어프레임)으로.

        채운 구에 displayOpacity 를 줘도 RTX 는 재질 없이는 무시해 불투명한 공이 물체를 가렸다. 원
        셋은 물체를 안 가리고 어느 방향에서도 보인다. 원 셋을 prim **하나**(BasisCurves)에 담아,
        선택하면 기즈모가 ROI 전체를 옮긴다. 기즈모로 늘인 스케일은 버리고 반경은 칸 값으로 맞춘다.
        """
        import omni.usd
        from pxr import Gf, UsdGeom, Vt
        from isaacsim.core.utils import prims

        if prims.is_prim_path_valid(SCAN_ROI_PRIM):      # 옛 Sphere prim 이 남아 있을 수도 있다
            prims.delete_prim(SCAN_ROI_PRIM)
        stage = omni.usd.get_context().get_stage()
        t = np.linspace(0.0, 2.0 * np.pi, 97)               # 끝점 = 시작점 → 닫힌 원
        c, s = np.cos(t) * radius, np.sin(t) * radius
        z = np.zeros_like(t)
        rings = [np.stack(p, axis=1) for p in ((c, s, z), (c, z, s), (z, c, s))]   # XY, XZ, YZ
        curves = UsdGeom.BasisCurves.Define(stage, SCAN_ROI_PRIM)
        curves.CreateTypeAttr(UsdGeom.Tokens.linear)
        curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        curves.CreateCurveVertexCountsAttr(Vt.IntArray([len(t)] * 3))
        curves.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in np.concatenate(rings)]))
        curves.CreateWidthsAttr(Vt.FloatArray([0.002] * (3 * len(t))))
        curves.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.3, 0.6, 1.0)]))
        xf = UsdGeom.Xformable(curves)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in center)))

    def read_roi(self):
        """(center (3,), radius) — 구의 중심은 스테이지(기즈모로 옮긴 값), 반경은 칸. 없으면 None."""
        import omni.usd
        from pxr import UsdGeom

        prim = omni.usd.get_context().get_stage().GetPrimAtPath(SCAN_ROI_PRIM)
        if not prim or not prim.IsValid():
            return None
        t = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0).ExtractTranslation()
        return np.array([float(t[0]), float(t[1]), float(t[2])]), self.w._get_field("scan_roi_r", float)

    def on_roi_at_placement(self) -> bool:
        """물체 놓는 위치(물체 pose = 바닥 중심)를 중심으로 ROI 구를 (다시) 만든다.

        도면이 없어도 **어디 놓였는지**는 안다(ArUco 마커 등으로 물체 pose 를 정한다). 크기는 칸의
        반경으로 대충 준다 — 구의 아래 절반은 받침·테이블에 묻히지만 그것들은 씬 장애물로 지워진다.
        반경 ≥ √(바닥 반폭² + 높이²) 면 물체 꼭대기 모서리까지 들어간다. 실험으로 ROI 가 넉넉하거나
        5cm 어긋나도 복원이 같았고(넓어진 ROI 로 들어온 점은 장애물로 지워진다), 이 방식은 정답 bbox
        에 맞춘 ROI 와 같은 결과였다(cylinder 95.1% vs 95.0%, sample 48.1% vs 47.3%).
        """
        pose = self.w._read_object_world_pose()
        if pose is None:
            self.w._append_log("[scan] no target object on stage - Load Object first.")
            return False
        radius = self.w._get_field("scan_roi_r", float)
        self._draw_roi(pose[0], radius)
        self.w._append_log(f"[scan] ROI at placement: center {np.round(pose[0], 4).tolist()} r {radius:.3f} m")
        return True

    def on_update_roi(self):
        """반경 칸을 구에 반영한다. 기즈모로 옮긴 중심은 그대로 두고, 늘인 스케일은 버린다."""
        roi = self.read_roi()
        if roi is None:
            self.on_roi_at_placement()
            return
        self._draw_roi(roi[0], self.w._get_field("scan_roi_r", float))

    def on_hide_roi(self):
        from isaacsim.core.utils import prims

        if prims.is_prim_path_valid(SCAN_ROI_PRIM):
            prims.delete_prim(SCAN_ROI_PRIM)

    def _hide_overlays(self):
        """촬영 동안 보이는 시각물을 전부 숨긴다 — 스캔 카메라는 보이는 것을 다 찍는다.

        특히 FOV 평면은 실제 로봇 camera_optical_frame 밑, WD 거리에 있어 스캔 카메라 바로 앞이다.
        원래 가시성을 기억해 두었다가 _restore_scan_overlays 가 그대로 되돌린다.
        """
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        fixed = {GHOST_ROOT_PATH, ARUCO_MARKER_PRIM, VIEWPOINTS_ROOT_PRIM, SCAN_ROI_PRIM, SCAN_RECON_PRIM}
        prefixes = (FOV_PLANE_SCOPE_NAME, COLLISION_SPHERES_SCOPE_NAME, CAMERA_RANGE_SCOPE_NAME,
                    TILT_FAN_SCOPE_NAME)
        hidden = []
        for prim in stage.Traverse():
            if str(prim.GetPath()) not in fixed and not prim.GetName().startswith(prefixes):
                continue
            img = UsdGeom.Imageable(prim)
            if not img:
                continue
            hidden.append((str(prim.GetPath()), img.GetVisibilityAttr().Get()))
            img.MakeInvisible()
        self._hidden = hidden

    def _restore_overlays(self):
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        for path, vis in reversed(self._hidden):
            prim = stage.GetPrimAtPath(path)
            if prim and prim.IsValid():
                UsdGeom.Imageable(prim).GetVisibilityAttr().Set(vis or UsdGeom.Tokens.inherited)
        self._hidden = []

    def on_scan(self):
        import omni.timeline
        from core.reconstruction import storage   # numpy 만 — 이 프로세스에서 안전

        if self.stage is not None:
            self.w._append_log("[scan] already running")
            return
        if self.w._pipeline_mode != "inspection":
            self.w._append_log("[scan] Inspection pipeline mode only.")
            return
        if self.w._mode != "sim":
            self.w._append_log("[scan] sim run mode only - capture drives the Isaac robot directly, "
                             "which the real-robot mirror would fight.")
            return
        if not omni.timeline.get_timeline_interface().is_playing():
            self.w._append_log("[scan] press Play first - capture needs physics and rendering.")
            return
        if (self.w._gen_runner.running or self.w._ik_runner.running or self.w._pub_runner.running
                or self.w._sim_executor.running):
            self.w._append_log("[scan] another job is running - wait or cancel it first.")
            return
        obj = (self.w._current_object or "").strip()
        pose = self.w._read_object_world_pose()
        if not obj or pose is None:
            self.w._append_log("[scan] no target object on stage - Load Object first.")
            return
        roi = self.read_roi()
        if roi is None:                     # 구를 안 그렸으면 놓는 위치에 만든다(기본 방식)
            if not self.on_roi_at_placement():
                return
            roi = self.read_roi()
        name = self.w._get_field("scan_name", str).strip()
        if not SCAN_RUN_NAME_RE.fullmatch(name):
            self.w._append_log(f"[scan] run name '{name}' - use letters, digits, _ . - only.")
            return

        # 기즈모로 옮긴 물체를 config·지지대에 반영한다(시각물도 같이). 계획 서브프로세스에는 pose 를
        # 따로 넘긴다 — 계획에 남는 장애물이 화면과 같도록.
        self.w._place_object_at(*pose)
        center, radius = roi
        cmd = [
            self.w._uv, "run", "scripts/core/reconstruction/scan_plan.py",
            "--object", obj, "--scene", self.w._scene, "--name", name,
            "--roi-center", *(f"{v:.6f}" for v in center), "--roi-radius", f"{radius:.6f}",
            "--n-views", str(self.w._get_field("scan_n_views", int)),
            "--min-elev", f"{self.w._get_field('scan_min_elev', float):.3f}",
            "--max-elev", f"{self.w._get_field('scan_max_elev', float):.3f}",
            "--object-position", *(f"{v:.6f}" for v in pose[0]),
            "--object-quat", *(f"{v:.6f}" for v in pose[1]),
        ]
        if self.w._get_field("scan_all_views", bool):
            cmd.append("--all-views")
        elif self.w._get_field("scan_pattern", bool):
            cmd += ["--layout", "pattern"]
        # 궤적은 지금 자세에서 시작해 지금 자세로 돌아온다 — 촬영이 끝나면 로봇이 제자리다.
        if self.w._get_field("scan_follow", bool):
            cmd += ["--start-joints", *(f"{v:.6f}" for v in self.w._sim_executor.current_joints())]
        else:
            cmd.append("--no-motion")
        standoff = self.w._get_field("scan_standoff", float)
        if standoff > 0.0:
            cmd += ["--standoff", f"{standoff:.4f}"]
        self.ctx = {"object": obj, "name": name, "dir": storage.scan_dir(obj, name),
                          "icp": self.w._get_field("scan_icp", bool),
                          "settle": self.w._get_field("scan_settle", int),
                          "follow": self.w._get_field("scan_follow", bool),
                          "speed": self.w._get_field("scan_speed", float),
                          "max_steps": self.w._get_field("scan_max_steps", int)}
        self.stage, self.cancel_requested = "plan", False
        self.w._set_busy(self.btn_cancel)
        self._status("planning scan poses (IK) and the path between them...", 0xFF2277EE)
        self.w._append_log("[scan] $ " + " ".join(cmd))
        self.runner.start(cmd, cwd=PROJECT_ROOT, on_line=self.w._append_log,
                                on_exit=self._on_plan_exit)

    def _on_plan_exit(self, rc: int):
        if self.runner.cancelled:
            self._finish("cancelled during planning")
            return
        if rc != 0:
            self._finish(f"planning failed (exit {rc}) - see log", ok=False)
            return
        self._start_capture()

    def _start_capture(self):
        """계획이 끝났다 — 오버레이를 숨기고 촬영 세션을 연다. 이후는 pump 가 프레임마다 민다."""
        from core.isaac.scan_capture import CaptureSession
        from core.reconstruction import storage

        ctx = self.ctx
        self.w._preview.stop()
        self.w._pending_move = None           # 로봇이 움직인다 — 대기 중이던 이동 계획은 낡는다
        self.on_hide_result()
        self._hide_overlays()
        try:
            plan = storage.load_plan(ctx["dir"])
            self.session = CaptureSession(
                ctx["dir"], plan, self.w._articulation_root, settle=ctx["settle"],
                max_steps=ctx["max_steps"], motion=ctx["follow"], speed=ctx["speed"],
                log=self.w._append_log)
            self.session.start()
        except Exception as exc:  # noqa: BLE001 — 시작 실패도 깔끔히 되돌린다
            self.w._append_log(f"[scan] capture could not start: {exc}")
            if self.session is not None:
                self.session.close(restore=True)
                self.session = None
            self._restore_overlays()
            self._finish("capture could not start - see log", ok=False)
            return
        self.stage = "capture"
        self._status(f"capturing 0/{len(plan.q)}...", 0xFF2277EE)

    def _step_capture(self):
        """pump 에서 프레임마다 — 촬영 한 걸음. 끝나거나 멈추면 정리하고 복원을 띄운다."""
        import omni.timeline

        session = self.session
        if session is None:
            return
        abort = None
        if self.cancel_requested:
            abort = "cancelled"
        elif not omni.timeline.get_timeline_interface().is_playing():
            abort = "aborted - timeline stopped"
        more = False
        if abort is None:
            try:
                more = session.step()
            except Exception as exc:  # noqa: BLE001
                abort = f"failed: {exc}"
        i, n = session.progress
        if more:
            self._status(f"capturing {i}/{n}...", 0xFF2277EE)
            return
        if abort:
            session.cancel()
        summary = session.close(restore=True)
        self.session = None
        self._restore_overlays()
        if abort:
            self._finish(f"capture {abort}", ok=False)
            return
        if not summary.get("n_frames"):
            self._finish("capture produced no frames - see log", ok=False)
            return
        ctx = self.ctx
        cmd = [self.w._uv, "run", "scripts/core/reconstruction/reconstruct.py",
               "--object", ctx["object"], "--scene", self.w._scene, "--name", ctx["name"]]
        if ctx["icp"]:
            cmd.append("--icp")
        self.stage = "recon"
        self._status(f"reconstructing ({summary['n_frames']} frames)...", 0xFF2277EE)
        self.w._append_log("[scan] $ " + " ".join(cmd))
        self.runner.start(cmd, cwd=PROJECT_ROOT, on_line=self.w._append_log,
                                on_exit=self._on_recon_exit)

    def _on_recon_exit(self, rc: int):
        import json

        if self.runner.cancelled:
            self._finish("cancelled during reconstruction (frames are kept)")
            return
        if rc != 0:
            self._finish(f"reconstruction failed (exit {rc}) - see log", ok=False)
            return
        msg = "done"
        try:
            report = json.loads((self.ctx["dir"] / "recon.json").read_text())
            e = report.get("eval")
            msg = f"done - {report['faces']} faces"
            if e:
                msg += (f", accuracy median {e['accuracy_mm']['median']:.2f} mm, "
                        f"{e['completeness']['within_1mm'] * 100:.1f}% within 1 mm")
        except Exception as exc:  # noqa: BLE001 — 요약은 덤이다
            self.w._append_log(f"[scan] could not read recon.json: {exc}")
        self.w._append_log(f"[scan] {msg}. Review / re-run / export in Viewpoint Studio's Scan panel "
                         f"(run '{self.ctx['name']}').")
        self._finish(msg)

    def _finish(self, msg: str, ok: bool = True):
        self.stage = None
        self._status(msg, 0xFF33CC33 if ok else 0xFFCC7722)
        self.w._clear_busy()

    def on_cancel(self):
        if self.stage in ("plan", "recon"):
            self.w._append_log("[scan] terminating...")
            self.runner.terminate()
        elif self.stage == "capture":
            # 정리(카메라 해제·로봇 복귀)는 pump 에서 한다 — UI 이벤트 안에서 하지 않는다.
            self.cancel_requested = True

    def on_show_result(self):
        """복원 메시(world 좌표)를 스테이지에 올린다 — 물체와 겹쳐 보며 확인하는 용도."""
        import omni.usd
        import trimesh
        from pxr import Gf, UsdGeom, Vt
        from core.reconstruction import storage

        obj = (self.w._current_object or "").strip()
        name = self.w._get_field("scan_name", str).strip()
        path = storage.scan_dir(obj, name) / "recon.ply"
        if not obj or not path.exists():
            self.w._append_log(f"[scan] no reconstruction at {path}")
            return
        mesh = trimesh.load(str(path), force="mesh")
        self.on_hide_result()
        stage = omni.usd.get_context().get_stage()
        geom = UsdGeom.Mesh.Define(stage, SCAN_RECON_PRIM)
        # prim 원점을 메시의 바닥 중심에 둔다(물체 prim 과 같은 규약). 정점을 world 그대로 넣으면
        # 원점이 world 원점 = 로봇 베이스가 되어, 기즈모로 끌 때 축이 로봇에 잡힌다.
        lo, hi = mesh.bounds
        origin = np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, lo[2]])
        geom.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in mesh.vertices - origin]))
        xf = UsdGeom.Xformable(geom)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in origin)))
        geom.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
        geom.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in mesh.faces.ravel()]))
        geom.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.35, 0.8, 0.45)]))
        geom.CreateDoubleSidedAttr(True)
        self.w._append_log(f"[scan] showing {path.relative_to(PROJECT_ROOT)} ({len(mesh.faces)} faces)")

    def on_hide_result(self):
        from isaacsim.core.utils import prims

        if prims.is_prim_path_valid(SCAN_RECON_PRIM):
            prims.delete_prim(SCAN_RECON_PRIM)
