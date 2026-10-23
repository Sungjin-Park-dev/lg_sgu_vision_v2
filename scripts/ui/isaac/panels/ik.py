"""Solve IK 패널 — IK 후보를 풀어 data/{object}/ik/{N}/*.h5 로 저장하는 단계.

Generate 와 나눠 둔 이유: 이건 물체·viewpoint 당 한 번만 하면 되는 일이고, 산출된 h5 를 여러 번의
Generate 가 재사용한다. **단, 재사용은 옵션이 그대로일 때만** — options() 가 Check and Save IK 와
Generate 양쪽에 같은 IkCandidateOptions 를 준다(토큰 조립은 core.glns.commands).

창(window)에서 쓰는 것: 위젯 헬퍼·_fields·_get_field·_append_log·_set_busy/_clear_busy·_uv·_scene·
_current_object·_h5_path_model, object.read_world_pose/parse_h5_meta/draw_points(도달성 색칠),
_sim_executor(현재 base 관절값 — 2π 표현 고정), _ik_h5_model(Generate 가 쓸 파일 칸 채우기).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from common.config import PROJECT_ROOT
from common.robot import CANDIDATE_DEDUP_RAD, IK_RANDOM_SEED
from core.glns.commands import IkCandidateOptions, check_ik_command
from ui.isaac.constants import (
    IK_H5_PATH_RE, VIEWPOINTS_ROOT_PRIM,
)
from ui.runner import SubprocessRunner


class IkPanel:
    def __init__(self, window):
        self.w = window
        self.runner = SubprocessRunner()
        self.btn_check = None
        self.btn_cancel = None

    def pump(self):
        self.runner.pump()

    def build(self):
        """IK 후보를 풀어 data/{object}/ik/{N}/*.h5 로 저장하는 단계.

        Generate 와 나눠 둔 이유: 이건 물체·viewpoint 당 한 번만 하면 되는 일이고, 산출된
        h5 를 여러 번의 Generate 가 재사용한다. **단, 재사용은 아래 옵션이 그대로일 때만
        일어난다** — 값이 바뀌면 Generate 가 IK 를 다시 푼다(_ik_options 가 같은
        값을 solve.py 에 그대로 넘긴다).
        """
        ui = self.w._ui
        frame = ui.CollapsableFrame("Solve IK", height=0, collapsed=False)
        self.w._inspection_frames.append(frame)
        with frame:
            with ui.VStack(spacing=4):
                # viewpoint h5 는 위 "Load Object & Viewpoints" 에서 고른 것(_h5_path_model)을
                # 그대로 입력으로 쓴다.
                self.w._fields["glns_roll_augment"] = self.w._checkbox_row("roll augment", True)
                self.w._fields["glns_roll_step"] = self.w._row("    roll-step-deg", 30.0)
                self.w._fields["glns_tilt_augment"] = self.w._checkbox_row("tilt augment", True)
                self.w._fields["glns_tilt_angles"] = self.w._row("    tilt-angles-deg", "5 10")
                self.w._fields["glns_tilt_azimuths"] = self.w._row("    tilt-azimuths", 8)
                self.w._fields["glns_dedup"] = self.w._checkbox_row("dedup", True)
                self.w._fields["glns_dedup_rad"] = self.w._row(
                    "    dedup-rad", float(CANDIDATE_DEDUP_RAD))
                # base 가 그 지점 쪽을 보는 IK 해만 쓴다. UR 은 손목 위치 하나에 base 해가
                # 둘(지점을 보는 분기 / 반대쪽을 보고 팔을 베이스 위로 넘기는 분기)이라, 뒤의
                # 분기가 뽑히면 base 가 반대쪽으로 돈다. 끄면 두 분기를 다 후보로 쓴다.
                # (현재 base 에 가장 가까운 2π 표현으로 맞추는 것은 항상 한다 — 자세를 잃지
                #  않는 표현 선택일 뿐이라 켜고 끌 이유가 없다.)
                self.w._fields["glns_front_reach"] = self.w._checkbox_row(
                    "face the viewpoint (no reach-over)", True)
                self.w._fields["glns_num_seeds"] = self.w._row("num-seeds", 32)
                self.w._fields["glns_ik_batch_size"] = self.w._row("ik-batch-size", 128)
                with ui.HStack(height=28, spacing=6):
                    self.btn_check = self.w._lock(ui.Button(
                        "Check and Save IK",
                        clicked_fn=self.on_check,
                    ))
                    self.btn_cancel = self.w._lock(ui.Button(
                        "Cancel IK Check", clicked_fn=self.on_cancel))
                ui.Label(
                    "Generate Scan Motion reuses the saved IK only while these options "
                    "stay the same; change one and it solves IK again.",
                    height=30, word_wrap=True, style=self.w._DIM_WIDGET_STYLE)

    def batch(self) -> int:
        return max(1, int(self.w._get_field("glns_ik_batch_size", int)))

    def options(self) -> IkCandidateOptions:
        """Solve IK 패널의 IK 후보 옵션 — Check and Save IK 와 Generate 가 공유한다. 두 쪽이
        같은 값을 넘겨야 저장된 IK(ik_*.h5)가 그대로 재사용된다. 토큰 조립은
        core.glns.commands 가 한다(trajectory_studio 와 같은 함수)."""
        # base-ref/front-reach 는 저장 IK 재사용 조건에 안 들어간다(파일은 전체 해를 담고, 둘은 읽을 때 건다).
        base_ref = None
        try:
            base_ref = float(self.w._sim_executor.current_joints()[0])
        except Exception as exc:  # noqa: BLE001 — 로봇 미준비면 표현 고정 없이 진행
            self.w._append_log(f"[ik] no current joint state, base representation not pinned: {exc}")
        return IkCandidateOptions(
            roll_augment=bool(self.w._get_field("glns_roll_augment", bool)),
            roll_step_deg=float(self.w._get_field("glns_roll_step", float)),
            tilt_augment=bool(self.w._get_field("glns_tilt_augment", bool)),
            tilt_angles_deg=tuple(float(x) for x in self.w._get_field("glns_tilt_angles", str).split()),
            tilt_azimuths=max(1, int(self.w._get_field("glns_tilt_azimuths", int))),
            dedup=bool(self.w._get_field("glns_dedup", bool)),
            dedup_rad=float(self.w._get_field("glns_dedup_rad", float)),
            num_seeds=max(1, int(self.w._get_field("glns_num_seeds", int))),
            ik_seed=IK_RANDOM_SEED, base_ref=base_ref,
            front_reach_deg=90.0 if self.w._get_field("glns_front_reach", bool) else None)

    def _apply_result(self, h5_path: str, result_path: Path):
        if not result_path.exists():
            self.w._append_log(f"[ik] result JSON not found: {result_path}")
            return

        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            counts = np.array(result["success_counts"], dtype=np.int32)
            points_local, wd_m = self.w.object.load_points(h5_path)
        except Exception as e:
            self.w._append_log(f"[ik] result load failed: {e}")
            return

        if len(counts) != len(points_local):
            self.w._append_log(
                f"[ik] result/viewpoint count mismatch: {len(counts)} vs {len(points_local)}"
            )
            return

        colors = [
            (0.05, 0.95, 0.20) if count > 0 else (1.0, 0.05, 0.02)
            for count in counts
        ]
        try:
            self.w.object.draw_points(points_local, colors=colors, opacity=0.95)
        except Exception as e:
            self.w._append_log(f"[ik] display failed: {e}")
            return

        reachable_count = int((counts > 0).sum())
        total = len(counts)
        self.w._append_log(
            f"[ik] reachability displayed under {VIEWPOINTS_ROOT_PRIM}: "
            f"{reachable_count}/{total} reachable "
            f"({100.0 * reachable_count / max(total, 1):.1f}%), "
            f"working distance={wd_m * 1000:.1f} mm"
        )

    def on_check(self):
        if self.runner.running:
            self.w._append_log("[ik] check already running")
            return

        h5 = self.w._h5_path_model.get_value_as_string().strip()
        if not h5:
            self.w._append_log("[ik] pick a viewpoints .h5 first (Browse...).")
            return
        if not Path(h5).exists():
            self.w._append_log(f"[ik] h5 not found: {h5}")
            return

        obj, n_vp = self.w.object.parse_h5_meta(h5)
        if obj is None:
            obj = (self.w._current_object or "").strip()
            if not obj:
                self.w._append_log(
                    "[ik] couldn't read object from h5 path and no object is loaded."
                )
                return
            self.w._append_log(f"[ik] couldn't read object from h5 path; using '{obj}'.")
        if self.w._current_object and obj != self.w._current_object:
            self.w._append_log(
                f"[ik] WARNING: h5 object '{obj}' != loaded scene object "
                f"'{self.w._current_object}'. IK/collision mesh uses '{obj}'."
            )

        pose = self.w.object.read_world_pose()
        if pose is None:
            self.w._append_log(
                "[ik] no target object on stage - pick one in the Object dropdown "
                "and click 'Load Object' first."
            )
            return
        pos_robot, quat_wxyz = pose

        result_path = Path("/tmp") / (
            f"isaac_pipeline_ik_{os.getpid()}_{int(time.time() * 1000)}.json"
        )
        # 색칠용 JSON 은 임시. IK 후보는 data/{object}/ik/{N}/ 에 옵션(roll/tilt/dedup)별
        # 파일로 저장되고(check_ik 가 경로를 정한다), Generate 가 같은 옵션·물체 pose 면 재사용한다.
        cmd = check_ik_command(
            object_name=obj, viewpoints_h5=h5, scene=self.w._scene,
            object_position=pos_robot, object_quat_wxyz=quat_wxyz, ik=self.options(),
            batch_size=self.batch(), output_h5=result_path, num_viewpoints=n_vp, uv=self.w._uv)

        self.w._set_busy(self.btn_cancel)
        self.w._append_log("[ik] $ " + " ".join(cmd))

        def on_line(line: str):
            self.w._append_log(line)
            m = IK_H5_PATH_RE.search(line)
            if m:
                saved = m.group(1)
                if not Path(saved).is_absolute():
                    saved = str(PROJECT_ROOT / saved)
                # 방금 푼 해가 다음 Generate 의 입력이 되는 것이 자연스럽다. 이전 선택은 덮는다 —
                # 새로 풀었다는 것은 그걸 쓰겠다는 뜻이다.
                self.w.generate.ik_h5_model.set_value(saved)
                self.w._append_log(f"[ik] Generate will use: {saved}")

        def on_exit(rc: int):
            cancelled = self.runner.cancelled
            self.w._append_log("[ik] cancelled" if cancelled
                             else f"[ik] exit code = {rc}")
            self.w._clear_busy()
            if rc == 0 and not cancelled:
                self._apply_result(h5, result_path)

        self.runner.start(cmd, cwd=PROJECT_ROOT, on_line=on_line, on_exit=on_exit)

    def on_cancel(self):
        if self.runner.running:
            self.w._append_log("[ik] terminating...")
            self.runner.terminate()
