"""AgileX PiPER 전용 — 관절 이름, URDF FK(yourdfpy), CAN 수신 전용 SDK 연결. 로봇 제어 없음."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from core.realscan.capture import UrdfFK, transform


JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))


class PiperFK(UrdfFK):
    def __init__(self, urdf, base_frame="base_link", tool_frame="link6"):
        super().__init__(urdf, JOINT_NAMES, base_frame, tool_frame, "PiPER joint1–joint6 URDF가 필요합니다")


class PassivePiper:
    """SDK CAN listener with TX physically blocked at its comm object.

    Only connect/get_joint_angles/get_arm_status/disconnect are used. The guard
    also catches accidental future SDK writes, including during connection.
    """
    def __init__(self, channel, history, factory=None):
        if factory is None:
            from pyAgxArm import AgxArmFactory, create_agx_arm_config
            factory = lambda: AgxArmFactory.create_arm(
                create_agx_arm_config(robot="piper", comm="can", channel=channel))
        self.arm = factory()
        self.history = history
        self.error = "CAN 피드백 대기 중"
        self.status = None
        self.blocked_tx = 0
        self.stop_event = threading.Event()
        ctx = self.arm.get_context()
        comm = ctx.get_comm() or ctx.init_comm()
        comm.send = self._deny_send
        try:
            self.arm.connect()
        except BaseException:
            self.arm.disconnect()
            raise
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def _deny_send(self, *args, **kwargs):
        self.blocked_tx += 1
        self.error = "읽기 전용 연결에서 CAN 송신 시도가 차단되었습니다"
        raise RuntimeError(self.error)

    def _poll(self):
        while not self.stop_event.wait(0.01):
            try:
                # SDK merges three feedback frames; require all three to be fresh.
                parts = [getattr(self.arm._parser, n, None)
                         for n in ("joint_12", "joint_34", "joint_56")]
                if any(p is None for p in parts):
                    raise ValueError("6개 관절의 CAN 피드백을 기다리고 있습니다")
                stamps = [float(p.timestamp) for p in parts]
                if time.time() - min(stamps) > 0.5 or max(stamps) - min(stamps) > 0.1:
                    raise ValueError("CAN 관절 피드백이 오래되었거나 불완전합니다")
                value = self.arm.get_joint_angles()
                status = self.arm.get_arm_status()
                if value is None or status is None or time.time() - status.timestamp > 0.5:
                    raise ValueError("PiPER 상태 피드백 대기 중")
                self.status = {name: int(getattr(status.msg, name)) for name in
                               ("ctrl_mode", "arm_status", "teach_status", "motion_status")}
                if self.status["arm_status"] not in (0, 11):  # Normal or teaching record.
                    raise ValueError(f"PiPER 오류 상태: {self.status}")
                if self.blocked_tx:
                    raise ValueError("CAN 송신 시도가 발생했습니다 — 앱을 다시 시작하세요")
                self.history.add(float(value.timestamp), list(value.msg))
                self.error = ""
            except Exception as exc:
                self.error = str(exc)

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        self.arm.disconnect()


# ── CLI 공용: 장비 설정 + 보정 파일 + FK 를 한 번에 ─────────────────────────────────
_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class PiperRig:
    """workcell/scans/*.yaml(cfg) + workcell/calibration/*.yaml(cal, 없을 수 있음) + URDF FK.

    네 CLI(calib_poses·board_check·pose_tour·scan_poses)가 같은 세 줄을 반복하던 것. 변환은 보정 파일의
    키 이름 그대로 property 로 꺼낸다 — 어느 변환이 있는지가 코드에 보이게."""

    cfg: dict
    cal: Optional[dict]
    fk: "PiperFK"

    def _T(self, key: str) -> np.ndarray:
        if self.cal is None:
            raise ValueError(f"보정 파일이 없어 {key} 를 쓸 수 없습니다 (--calibration)")
        return transform(self.cal[key])

    @property
    def tool_T_color(self) -> np.ndarray: return self._T("tool_T_color")

    @property
    def tool_T_depth(self) -> np.ndarray: return self._T("tool_T_depth")

    @property
    def base_T_board(self) -> np.ndarray: return self._T("base_T_board")


def load_rig(config_path, calibration_path=None) -> PiperRig:
    """cfg 의 urdf 는 리포 루트 기준 상대경로다."""
    import yaml
    cfg = yaml.safe_load(Path(config_path).read_text())
    cal = yaml.safe_load(Path(calibration_path).read_text()) if calibration_path else None
    fk = PiperFK(_ROOT / cfg["urdf"], cfg["base_frame"], cfg["tool_frame"])
    return PiperRig(cfg, cal, fk)
