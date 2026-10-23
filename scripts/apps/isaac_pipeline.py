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
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.isaac import scene as urctl  # noqa: E402
from common import config as _cfg_module  # noqa: E402
from common import scene_config  # noqa: E402
from common.robot import JOINT_NAMES  # noqa: E402
from core.isaac.ghost import spawn_preview_ghost  # noqa: E402
from core.isaac.graph import clear_artic_commands  # noqa: E402
from ui.isaac.constants import GHOST_ROOT_PATH, GHOST_USD_NAME  # noqa: E402
from ui.isaac.window import PipelineWindow  # noqa: E402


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
    if window.studio.runner.running:
        window.studio.runner.terminate()
    # 발행이 멈추면 스택의 mode_gate 가 timeout 뒤 궤적 컨트롤러를 전부 내린다(fail-safe).
    if window._mode_pub_runner.running:
        window._mode_pub_runner.terminate()
    simulation_context.stop()
    simulation_app.close()


if __name__ == "__main__":
    main()
