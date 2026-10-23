"""Generate 패널 — GLNS solve → verify 로 스캔 궤적을 만든다(서브프로세스, 창의 _gen_runner).

입력은 다른 패널이 정한다: viewpoint h5(Object), IK 후보 옵션(Solve IK — ik.options()), 시간 매김
(Motion Speed — speed.cli_args()). 물체 pose 는 스테이지의 살아있는 기즈모 값. 어느 IK 해로 풀지는
여기서 고른다(ik_h5_model — 비우면 옵션·pose 가 맞는 최신 파일, Check and Save IK 가 방금 쓴 파일로 채운다).
Tilt 패널이 이 폴더 안에 중첩된다(tilt.build()). 결과 CSV 는 공용 칸(_csv_path_model)에 들어가고 프리뷰가
자동 로드된다. Cancel 은 Tilt 와 공유(_gen_runner 하나).
"""

from __future__ import annotations

import sys
from pathlib import Path

from common.config import PROJECT_ROOT
from core.glns.commands import shell_chain, solve_command, verify_command
from ui.isaac.constants import (
    CSV_PATH_RE,
)


class GeneratePanel:
    def __init__(self, window):
        self.w = window
        # Generate 가 쓸 IK 해 파일. 비우면 solve 가 Solve IK 옵션에 맞는 최신 파일을 고르고
        # (없으면 새로 푼다), 채우면 그 파일만 쓴다. Check and Save IK 가 방금 쓴 파일로 채운다.
        self.ik_h5_model = window._ui.SimpleStringModel("")
        self.btn_generate = None
        self.btn_cancel = None

    def build(self):
        ui = self.w._ui
        frame = ui.CollapsableFrame("Generate Trajectory", height=0)
        self.w._inspection_frames.append(frame)
        with frame:
            with ui.VStack(spacing=4):
                # 입력은 위 두 패널이 정한다: viewpoint h5("Load Object & Viewpoints"),
                # IK 후보 옵션("Solve IK"), 시간 매김("Motion Speed"). 물체 pose 는 스테이지의
                # 살아있는 기즈모 값이다.
                # 어느 IK 해로 풀지는 여기서 고른다. IK 파일은 스탬프로 쌓이므로(ik/{N}/<옵션>_<시각>.h5)
                # "최신" 이 늘 원하는 것은 아니다 — 물체를 옮기기 전 것을 다시 쓰고 싶을 수도 있다.
                with ui.HStack(height=22, spacing=6):
                    ui.Label("IK solutions (h5)", width=140)
                    self.w._lock(ui.StringField(model=self.ik_h5_model))
                    self.w._lock(ui.Button("Browse...", width=90, clicked_fn=self.on_browse_ik_h5))
                    self.w._lock(ui.Button("Latest", width=70, clicked_fn=self.on_pick_latest_ik))
                ui.Label(
                    "Empty = the newest saved file whose options and object pose match the "
                    "Solve IK settings (solves IK afresh if there is none). A picked file "
                    "brings its own options; only the object pose must still match, or "
                    "Generate stops. Check and Save IK fills this with the file it just wrote.",
                    height=44, word_wrap=True, style=self.w._DIM_WIDGET_STYLE)
                with ui.CollapsableFrame("Scan options (GLNS)", height=0, collapsed=True):
                    with ui.VStack(spacing=4):
                        self.w._fields["glns_hops"]     = self.w._row("--delaunay-expand-hops", 4)
                        self.w._fields["glns_max_candidates"] = self.w._row(
                            "--max-candidates-per-viewpoint", 32)
                with ui.HStack(height=28, spacing=6):
                    self.btn_generate = self.w._lock(ui.Button(
                        "Generate Scan Motion", clicked_fn=self.on_generate))
                    self.btn_cancel = self.w._lock(ui.Button(
                        "Cancel", clicked_fn=self.on_cancel))
                self.w.tilt.build()

    def on_generate(self):
        if self.w._gen_runner.running:
            self.w._append_log("[generate] already running")
            return

        # Single input: the viewpoints .h5. Object name + viewpoint count come
        # from its standard path (data/{object}/viewpoint/{N}/...); the object's
        # live pose comes from the scene gizmo.
        h5 = self.w._h5_path_model.get_value_as_string().strip()
        if not h5:
            self.w._append_log("[generate] pick a viewpoints .h5 first (Browse...).")
            return
        if not Path(h5).exists():
            self.w._append_log(f"[generate] h5 not found: {h5}")
            return

        obj, n_vp = self.w.object.parse_h5_meta(h5)
        if obj is None:
            obj = (self.w._current_object or "").strip()
            self.w._append_log(
                f"[generate] couldn't read object from h5 path; using loaded object '{obj}'.")
        if n_vp is None:
            n_vp = 124
            self.w._append_log(
                f"[generate] couldn't read viewpoint count from h5 path; defaulting "
                f"--num-viewpoints {n_vp} (affects output dir only).")
        if self.w._current_object and obj and obj != self.w._current_object:
            self.w._append_log(
                f"[generate] WARNING: h5 object '{obj}' != loaded scene object "
                f"'{self.w._current_object}'. Pose & collision mesh come from the SCENE "
                "object - load the matching object or pick the matching h5.")

        spacing = 0.01

        # Read the object's live world pose (gizmo-moved) and pass it to the
        # planner. No silent fallback: if there's no target prim, abort so we
        # never plan against a stale config pose.
        pose = self.w.object.read_world_pose()
        if pose is None:
            self.w._append_log(
                "[generate] no target object on stage - pick one in the Object "
                "dropdown and click 'Load Object' first.")
            return
        pos_robot, quat_wxyz = pose

        # GLNS solve → collision-aware verification/join. Both stages stream
        # stdout; verify prints the joined CSV path last for preview/publish capture.
        hops = max(1, int(self.w._get_field("glns_hops", int)))
        max_candidates = max(1, int(self.w._get_field("glns_max_candidates", int)))
        ik_pick = self.ik_h5_model.get_value_as_string().strip() or None
        if ik_pick:
            if not Path(ik_pick).exists():
                self.w._append_log(f"[generate] IK solutions file not found: {ik_pick}")
                return
            self.w._append_log(f"[generate] IK solutions: {ik_pick}")
        else:
            self.w._append_log("[generate] IK solutions: newest saved file matching the Solve IK "
                             "settings (fresh solve if none)")
        from common import config as _config

        # 해와 궤적은 한 폴더에 살고 **같은 스탬프**를 나눠 갖는다 — 덮어쓰지 않는다.
        # solution_<stamp>.h5 와 trajectory_<stamp>.csv 가 짝이라 어느 해에서 나온 궤적인지
        # 이름만으로 보인다(npz meta 의 source_solution 도 같은 말을 한다).
        stamp = _config.run_stamp()
        det_h5 = _config.get_solution_path(obj, n_vp, stamp=stamp)
        # 공유 IK 후보 옵션(Check and Save IK 와 동일) — 같으면 저장 IK 를 재사용한다.
        solve = solve_command(
            object_name=obj, viewpoints_h5=h5, scene=self.w._scene,
            object_position=pos_robot, object_quat_wxyz=quat_wxyz, hops=hops,
            ik=self.w.ik.options(), ik_batch_size=self.w.ik.batch(), max_candidates=max_candidates,
            output_h5=det_h5, ik_solutions=ik_pick, uv=self.w._uv)
        # 속도는 solve 가 아니라 verify 가 CSV 에 굽는다 — 여기에만 붙인다.
        verify = verify_command(
            result_h5=det_h5, output_dir=det_h5.parent, spacing=spacing, tag=stamp,
            timing_args=self.w.speed.cli_args().split(), uv=self.w._uv)
        cmd = ["bash", "-c", shell_chain(solve, verify)]

        self.w._set_busy(self.btn_cancel)
        self.w._append_log("[generate] $ " + " ".join(cmd))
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
                self.w._append_log(f"[generate] captured CSV: {csv}")
                # Tilt 의 기준 궤적이 아직 비어 있으면 여기서 한 번 채운다. 이미 값이 있으면
                # 손대지 않는다 — 사용자가 고른 기준을 스캔 한 번에 갈아치우면 안 된다.
                if not self.w.tilt.base_csv():
                    self.w.tilt.base_csv_model.set_value(csv)
                    self.w._append_log(f"[tilt] base trajectory set to the new scan: {csv}")

        def on_exit(rc: int):
            self.w._append_log(
                f"[generate] cancelled" if self.w._gen_runner.cancelled
                else f"[generate] exit code = {rc}")
            self.w._clear_busy()
            if rc == 0 and generated_csv_path:
                csv = generated_csv_path[0]
                if self.w._preview.load(csv):
                    self.w.preview.update_slider_bounds()
                    self.w.preview.refresh_status()
                    self.w._append_log(f"[preview] auto-loaded generated CSV: {csv}")

        self.w._gen_runner.start(cmd, cwd=PROJECT_ROOT, on_line=on_line, on_exit=on_exit)

    def on_cancel(self):
        if self.w._gen_runner.running:
            self.w._append_log("[generate] terminating...")
            self.w._gen_runner.terminate()

    # ------------------------------------------------------------------
    # File picker (shared by panels B and C)
    # ------------------------------------------------------------------

    def on_browse_ik_h5(self):
        """Generate 가 쓸 IK 해 파일을 고른다 (data/{object}/ik/{N}/)."""
        start_dir = self.w._start_dir_for(self.ik_h5_model, "ik")
        self.w._open_file_picker("Select IK solutions .h5", self.ik_h5_model,
                               "HDF5 (*.h5)", ".h5", start_dir)

    def on_pick_latest_ik(self):
        """이 viewpoint 세트의 가장 최근 IK 파일(ik/{N}/<시각>.h5)을 칸에 넣는다.

        디렉터리 규칙은 ik_store 가 소유한다 — 파일로 불러 쓴다(core.glns 패키지를 import
        하면 cuRobo 가 딸려온다). 물체 pose 가 맞는지는 solve 가 열어서 확인한다.
        """
        h5 = self.w._h5_path_model.get_value_as_string().strip()
        if not h5:
            self.w._append_log("[ik] pick a viewpoints .h5 first")
            return
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ik_store_for_app", PROJECT_ROOT / "scripts" / "core" / "glns" / "ik_store.py")
        ik_store = importlib.util.module_from_spec(spec)
        sys.modules["ik_store_for_app"] = ik_store
        spec.loader.exec_module(ik_store)
        files = ik_store.list_ik_solutions(h5)
        if not files:
            self.w._append_log(f"[ik] no saved IK in {ik_store.ik_dir_for(h5)} - run Check and Save IK")
            return
        self.ik_h5_model.set_value(str(files[0]))
        self.w._append_log(f"[ik] latest: {files[0]}")
