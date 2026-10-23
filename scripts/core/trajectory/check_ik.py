#!/usr/bin/env python3
"""
Check per-viewpoint IK reachability for the current object pose, and save the IK.

This is the Isaac UI's placement-feedback front end for the GLNS candidate stage.
It runs the SAME pipeline glns/solve.py feeds into GTSP — pose augmentation
(roll/tilt) → multi-seed cuRobo IK → near-duplicate dedup → collision filter — and

  1. writes a JSON with one candidate count per viewpoint (HDF5 order) so the UI
     can color the displayed points green/red, and
  2. saves the solved IK candidates (joints + variant metadata) to an HDF5 keyed
     by the object placement and the augmentation/dedup settings they were solved
     with, so Generate Trajectory (solve.py) can reuse them instead of re-solving.

Augmentation/dedup are opt-in flags. The file is saved as
``data/{object}/ik/{N}/{YYYYMMDD_HHMMSS}.h5`` (never overwritten); the options and the
object pose live in its attrs, which is what readers match against.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS_ROOT))

from core.trajectory import (  # noqa: E402
    CANDIDATE_DEDUP_RAD,
    IK_BATCH_SIZE,
    IK_RANDOM_SEED,
    NUM_IK_SEEDS,
    ROBOT_CONFIG,
    resolve_robot_config,
    build_camera_poses,
    build_collision_world,
)
from core.glns.candidates import (
    keep_front_reach,  # noqa: E402
    pin_base_to_current,  # noqa: E402
    _build_pose_variants,
    _collision_filter_representatives,
    _joint_limits_and_periods,
    _solve_pose_variant_candidates,
)
from core.glns.ik_store import (  # noqa: E402
    build_settings,
    ik_solutions_path,
    save_ik_solutions,
)
from core.viewpoint import load_viewpoints_hdf5  # noqa: E402
from common import config  # noqa: E402
from common.cli import add_ik_candidate_arguments, add_object_pose_arguments, apply_object_pose, validate_ik_candidate_args  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check per-viewpoint IK reachability and save the IK candidates",
    )
    parser.add_argument("--object", type=str, required=True, help="Object name")
    parser.add_argument("--num-viewpoints", type=int, default=None,
                        help="Number of viewpoints, only used if --viewpoints is omitted")
    parser.add_argument("--viewpoints", type=str, default=None,
                        help="Direct path to viewpoints.h5")
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSON path (per-viewpoint candidate counts, for UI coloring)")
    parser.add_argument("--save-ik", type=str, default=None,
                        help="HDF5 path for the saved IK candidates (default: derived from "
                             "the viewpoints path + augmentation/dedup options)")
    add_ik_candidate_arguments(parser, batch_flag="--batch-size", num_seeds_default=NUM_IK_SEEDS,
                               batch_default=IK_BATCH_SIZE, ik_seed_default=IK_RANDOM_SEED,
                               dedup_rad_default=CANDIDATE_DEDUP_RAD)
    add_object_pose_arguments(parser)
    args = parser.parse_args()

    if args.viewpoints is None and args.num_viewpoints is None:
        parser.error("Either --viewpoints or --num-viewpoints is required")
    validate_ik_candidate_args(parser, args, batch_attr="batch_size")
    return args


def main() -> None:
    args = _parse_args()

    apply_object_pose(args, config)

    h5_path = (
        Path(args.viewpoints)
        if args.viewpoints
        else config.resolve_viewpoint_path(args.object, args.num_viewpoints)
    )

    print("[1/5] Loading viewpoints...")
    viewpoint = load_viewpoints_hdf5(h5_path)
    positions = viewpoint.positions
    normals = viewpoint.normals
    n_viewpoints = len(positions)
    wd_m = viewpoint.working_distance_m
    print(f"  Loaded from {h5_path}")
    print(f"  {n_viewpoints} viewpoints, working distance: {wd_m * 1000:.1f} mm")

    print("[2/5] Building camera poses + augmentation variants...")
    world_poses = build_camera_poses(positions, normals, wd_m)
    lock_nominal_wrist3 = not (args.roll_augment or args.tilt_augment)
    settings = build_settings(
        object_position=config.TARGET_OBJECT["position"],
        object_quat_wxyz=config.TARGET_OBJECT["rotation"],
        working_distance_m=wd_m,
        roll_augment=args.roll_augment, roll_step_deg=args.roll_step_deg,
        tilt_augment=args.tilt_augment, tilt_angles_deg=args.tilt_angles_deg,
        tilt_azimuths=args.tilt_azimuths, dedup=args.dedup, dedup_rad=args.dedup_rad,
        num_seeds=args.num_seeds, ik_seed=args.ik_seed,
        lock_nominal_wrist3=lock_nominal_wrist3,
    )
    targets = _build_pose_variants(
        world_poses, wd_m, roll_augment=args.roll_augment, roll_step_deg=args.roll_step_deg,
        tilt_augment=args.tilt_augment, tilt_angles_deg=args.tilt_angles_deg,
        tilt_azimuths=args.tilt_azimuths,
    )
    print(f"  {len(targets['position'])} pose targets "
          f"({len(targets['position']) / max(n_viewpoints, 1):.0f}/viewpoint); "
          f"roll={args.roll_augment}, tilt={args.tilt_augment}, dedup={args.dedup}")

    print("[3/5] Multi-seed IK + dedup...")
    world_config = build_collision_world(args.object)
    robot_cfg = resolve_robot_config(ROBOT_CONFIG)
    print(f"  Robot YAML: urdf={robot_cfg['robot_cfg']['kinematics']['urdf_path']}")
    _, _, joint_periods = _joint_limits_and_periods(robot_cfg)
    wrist3_fixed = float(config.ROBOT_START_STATE[-1])
    representatives, metadata = _solve_pose_variant_candidates(
        targets, n_viewpoints, world_config, robot_cfg, args.num_seeds, args.batch_size,
        wrist3_fixed, lock_nominal_wrist3=lock_nominal_wrist3, joint_periods=joint_periods,
        ik_seed=args.ik_seed, dedup_rad=settings["dedup_rad"],
    )

    print("[4/5] Collision filter...")
    removed = _collision_filter_representatives(representatives, robot_cfg, world_config, metadata)
    # base 구간 고정은 **보는 눈**만 바꾼다: 도달성 집계는 재표현한 집합으로, 저장은 정규화된
    # 원본으로. 저장 파일이 로봇의 현재 구간에 묶이면 로봇이 옮겨갈 때마다 IK 를 다시 풀어야 한다.
    reps_view, meta_view = representatives, metadata
    base_moved = base_removed = front_removed = front_lost = 0
    if args.base_ref is not None:
        reps_view, meta_view, base_moved, base_removed = pin_base_to_current(
            reps_view, meta_view, args.base_ref, robot_cfg)
        print(f"  Base pin (current {np.rad2deg(args.base_ref):.1f} deg): re-expressed "
              f"{base_moved} candidates to the nearest 2pi equivalent, dropped {base_removed} "
              f"(no in-limit equivalent)")
    if args.front_reach_deg is not None:
        reps_view, meta_view, front_removed, front_lost = keep_front_reach(
            reps_view, meta_view, args.front_reach_deg)
        print(f"  Front-reach filter (base within {args.front_reach_deg:g} deg of each viewpoint's "
              f"direction): removed {front_removed} reach-over candidates; {front_lost} viewpoint(s) "
              f"lost reachability")
    success_counts = np.asarray([len(r) for r in reps_view], dtype=np.int32)
    reachable = success_counts > 0
    reachable_count = int(reachable.sum())
    total = int(success_counts.sum())
    print(f"  {total} candidates, collision-removed: {removed}, "
          f"reachable: {reachable_count}/{n_viewpoints}")

    print("[5/5] Writing result + saving IK...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "object": args.object,
        "viewpoints": str(h5_path),
        "num_viewpoints": int(n_viewpoints),
        "working_distance_m": float(wd_m),
        "num_seeds": int(args.num_seeds),
        "roll_augment": bool(args.roll_augment),
        "tilt_augment": bool(args.tilt_augment),
        "dedup": bool(args.dedup),
        "object_position": config.TARGET_OBJECT["position"].astype(float).tolist(),
        "object_quat_wxyz": config.TARGET_OBJECT["rotation"].astype(float).tolist(),
        "success_counts": success_counts.astype(int).tolist(),
        "reachable": reachable.astype(bool).tolist(),
        "reachable_count": reachable_count,
        "total_ik_success": total,
        "base_ref_rad": None if args.base_ref is None else float(args.base_ref),
        "base_pin_moved": int(base_moved),
        "base_pin_removed": int(base_removed),
        "front_reach_deg": (None if args.front_reach_deg is None
                            else float(args.front_reach_deg)),
        "front_reach_removed": int(front_removed),
        "front_reach_lost_viewpoints": int(front_lost),
        "created_at": time.time(),
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"  Reachable viewpoints: {reachable_count}/{n_viewpoints} "
        f"({100.0 * reachable_count / max(n_viewpoints, 1):.1f}%), "
        f"candidates: {total}"
    )
    print(f"IK_REACHABILITY_JSON {output_path}")

    # 덮어쓰지 않는다 — 스탬프를 붙여 새 파일로. solve.py 는 설정이 맞는 최신 파일을 찾는다.
    save_path = (
        Path(args.save_ik) if args.save_ik
        else ik_solutions_path(h5_path, stamp=config.run_stamp())
    )
    n_saved = save_ik_solutions(
        save_path, representatives, metadata, settings,
        source_viewpoints=h5_path, object_name=args.object,
    )
    print(f"  Saved {n_saved} IK candidates across {reachable_count} reachable viewpoints")
    print(f"IK_SOLUTIONS_H5 {save_path}")


if __name__ == "__main__":
    main()
