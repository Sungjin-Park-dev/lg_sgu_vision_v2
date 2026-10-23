#!/usr/bin/env python3
"""Collision-aware verification of a GLNS-selected viewpoint/IK path.

``glns/solve.py`` 는 Delaunay 제약 하에 reconfiguration 을 최소화한 viewpoint/IK
순서를 성분별로 고르지만, **각 viewpoint 의 정적 자세 충돌**만 검사하고 viewpoint
사이의 **이동(motion)** 은 계획·충돌검사하지 않는다.

이 도구는 그 GLNS 결과(``solution.h5``)를 받아, **성분마다 독립적으로** GLNS 가 고른
joint 순서(``selected_joints``)를 공유 모션 기계
(``trajectory/motion.py`` 의 reconfig transit 계획 → ``trajectory/gating.py`` 의 densify
충돌검증 → uniform resample → FK/시간 → CSV)에 그대로 흘려보내 "충돌을 고려하면 이 경로가
실제로 실행 가능한가"를 확인한다.

solve 와 verify 는 같은 collision world / robot config 를 쓰므로(둘 다 ``core.trajectory`` 를
import), GLNS 에서 충돌-free 였던 자세는 여기서도 충돌-free 다 — 검증 대상은 오직 자세 사이의
이동이다. 공유 모듈은 수정하지 않고 라이브러리로만 재사용한다.

``--join``(기본 on)이면 충돌-free 성분들을 하나의 연속 실행 궤적으로 잇는다: 방문 순서·방향을
viewpoint component 간 seam 거리(joint L∞)로만 최적화하고 ``_stitch_pieces``로
봉합한다. HOME 접근/복귀는 기본적으로 별도 계획하며, ``--home-bracket``을 명시한
경우에만 양 끝에 붙인다. seam 은 절대 조용히 드롭하지 않고 실패 시 hard-error
(``scan_*.csv/.npz`` 미생성). 각 성분의 resample/drop 은 성분 내부로 한정돼
(``interpolate_and_resample`` 의 "최장 run keep" 이 성분 경계를 넘지 못함).

실행:
    uv run --no-sync scripts/core/glns/verify.py \
        --result data/sample/trajectory/74/solution.h5 [--join] [--order optimized]

**출력은 joined 하나다** — ``scan_<시각>.csv`` + ``scan_<시각>.npz``
(joints/ee_positions/is_transit/times/meta)로, ``trajectory_studio.py`` 가 transit 포함 실제
motion 을 재생한다. 성분별 중간 궤적은 메모리에만 두고 파일로 남기지 않는다(표로만 보고).
viewpoint 1개짜리 성분도 join 에 포함한다 — 예전에는 건너뛰어 조용히 빠졌다.
충돌이 검출되면 CSV/npz 를 쓰지 않고 FAIL 로 보고한다.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_ROOT))

from common import config, scene_config  # noqa: E402
from core import trajectory as PT  # noqa: E402
from core.glns.joining import (  # noqa: E402
    SeamFailure,
    collision_gate_and_save,
    join_components,
    plan_home_transitions,
)
from core.glns.storage import decode_attr, read_result_hdf5  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Feed a GLNS-selected path through plan_trajectory's "
                    "collision-aware transit/verify/resample stage, per component.",
    )
    parser.add_argument("--result", type=Path, required=True,
                        help="GLNS 해 HDF5 (data/{object}/trajectory/{N}/solution.h5)")
    parser.add_argument("--object", default=None,
                        help="Object name override (default: read from result attrs)")
    # 기본값은 h5 에 박제된 씬 스냅샷이다(재현). 이 플래그는 "다른 셀이면 어떻게 되나"를
    # 물어보는 실험용 override 라, 쓰면 경고를 찍는다.
    scene_config.add_cli_argument(parser)
    parser.add_argument("--spacing", type=float, default=PT.DEFAULT_SPACING_M,
                        help=f"Scan resample spacing in meters (default: {PT.DEFAULT_SPACING_M})")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="CSV output dir (default: alongside the result h5)")
    parser.add_argument("--no-via", action="store_true",
                        help="via-roll/tilt/home 사다리 비활성 — direct(plan_cspace) 실패분은 "
                             "드롭(viewpoint skip). graph-direct 만으로 도는지 확인용")
    parser.add_argument("--join", action=argparse.BooleanOptionalAction, default=True,
                        help="충돌-free 성분들을 seam transit으로 하나의 연속 "
                             "scan 궤적(scan_*.csv)으로 연결 (default: on)")
    parser.add_argument("--order", choices=("optimized", "fixed"), default="optimized",
                        help="성분 방문 순서: optimized(seam 거리 최소) / fixed(id 순서). default optimized")
    parser.add_argument("--home-bracket", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="joined 궤적 양 끝에 HOME 접근/복귀를 붙임 "
                             "(default: off; use separate HOME transition planning)")
    parser.add_argument("--require-full-coverage", action="store_true",
                        help="joined 가 전체 viewpoint 를 덮지 못하면 실패 처리(성분 통째 누락 포함)")
    parser.add_argument("--home-transitions-only", action="store_true",
                        help="plan HOME→scan-start and scan-end→HOME from an existing "
                             "trajectory.npz, without replanning the scan")
    parser.add_argument("--home-transition", choices=("both", "approach", "return"),
                        default="both",
                        help="with --home-transitions-only, plan both legs or only "
                             "HOME→start / end→HOME (default: both)")
    parser.add_argument("--tag", type=str, default=None,
                        help="산출물 이름 접미사 — scan_<tag>.csv/.npz 로 쓴다. 보통 해 파일과 "
                             "같은 실행 스탬프(YYYYMMDD_HHMMSS)를 넘겨 덮어쓰지 않게 한다. "
                             "없으면 scan.csv (덮어씀)")
    PT.add_timing_cli_arguments(parser)
    args = parser.parse_args()
    if not args.result.exists():
        parser.error(f"Result not found: {args.result}")
    if args.spacing <= 0.0:
        parser.error("--spacing must be > 0")
    return args


def _plan_and_resample_component(component, *, robot_cfg, world_config, reconfig_rad,
                                 wd_m, spacing, enable_via_ladder=True,
                                 motion_planner=None):
    """한 성분의 Phase 4-5(transit 계획 + resample). 파일 I/O·충돌게이트 없음.

    반환 dict 의 ``ok`` 가 False 면 안전 연속 구간이 viewpoint 2개 미만(`<2 safe-run`)이라
    검증 불가 — join 에서 이 성분을 제외하는 데 쓴다. `entry/exit` 는 resample 된 양 끝 자세.
    """
    selected = np.asarray(component["selected_joints"], dtype=np.float64)  # (M, 6)
    vp_order = np.asarray(component["viewpoint_order"], dtype=np.int64)     # (M,) 원본 인덱스
    M = len(selected)

    # reconfig 경계는 plan_trajectory main()/Phase 5(_build_runs) 와 동일하게 selected 의
    # 6-DoF L∞ 로 재산출한다(Phase 4 transit 대상과 Phase 5 run-building 이 일치해야 함).
    # GLNS strict r_any and continuous verifier both use all six joints. The
    # selected wrist_3 values are preserved through transit planning as well.
    jumps = np.max(np.abs(np.diff(selected, axis=0)), axis=1)              # (M-1,)
    is_reconfig = jumps > reconfig_rad
    reconfig_indices = np.where(is_reconfig)[0]

    gl_reconfig = component.get("is_reconfiguration")
    mismatch = 0
    if gl_reconfig is not None:
        gl_reconfig = np.asarray(gl_reconfig, dtype=bool)
        mismatch = int(np.sum(gl_reconfig != is_reconfig))
        if mismatch:
            print(f"    WARNING: GLNS is_reconfiguration disagrees with the recomputed "
                  f"value on {mismatch} edge(s) - check the wrist_3 lock / threshold "
                  f"assumption. Proceeding with the recomputed value.")

    # 작은 jump 는 보간(스캔) 구간이다: viewpoint 사이를 Cartesian 직선(EE lerp + slerp)으로
    # IK 추적한다 — 인접 edge 와 skip 재연결 후보 쌍 전부를 한 배치로. 추적이 안 되거나(IK
    # 불능·관절 점프) 그 직선이 충돌하는 인접 edge 는 viewpoint 를 drop 하기 전에 MotionGen
    # fallback(플래닝 구간)으로 승격한다. reconfiguration edge 와 합쳐 한 번에 batch planning.
    scan_edge_indices = np.where(~is_reconfig)[0]
    scan_pairs = PT.candidate_scan_pairs(selected, reconfig_rad, PT.TRANSIT_FAIL_SKIP_MAX)
    scan_paths, cart = PT.track_cartesian_scans(selected, scan_pairs, robot_cfg, world_config)
    print(f"    Cartesian scan tracking: {cart['n_ok']}/{cart['n_pairs']} pairs straight "
          f"({cart['n_samples']} IK samples, {cart['seconds']:.1f}s); "
          f"ik-fail {cart['n_ik_fail']}, joint-jump {cart['n_jump_fail']}")
    bad_adjacent = PT.colliding_scan_paths(
        scan_paths, [(int(i), int(i) + 1) for i in scan_edge_indices], robot_cfg, world_config)
    collision_fallback_indices = np.asarray(sorted(a for a, _b in bad_adjacent), dtype=np.int64)
    if len(collision_fallback_indices):
        labels = [f"{int(vp_order[i])}→{int(vp_order[i + 1])}"
                  for i in collision_fallback_indices]
        print(f"    Cartesian scan not usable (untrackable or colliding): "
              f"{len(collision_fallback_indices)} edge(s) -> MotionGen fallback "
              f"[{', '.join(labels)}]")

    # --- Phase 4: reconfig + colliding scan edge transit 계획(충돌회피 motion) ---
    motion_indices = np.union1d(reconfig_indices, collision_fallback_indices).astype(np.int64)
    transit_segments, transit_stats = {}, []
    if len(motion_indices) > 0:
        transit_segments, transit_stats = PT.plan_reconfig_transits(
            selected, motion_indices, robot_cfg, world_config,
            label_idx=vp_order, wd_m=wd_m, enable_via_ladder=enable_via_ladder,
            lock_wrist3=False, motion_planner=motion_planner,
        )
    n_transit_ok = len(transit_segments)
    n_transit_req = int(len(motion_indices))
    n_reconfig_req = int(len(reconfig_indices))
    n_collision_fallback_req = int(len(collision_fallback_indices))
    n_collision_fallback_ok = sum(
        int(i) in transit_segments for i in collision_fallback_indices
    )

    # --- Phase 5: transit 병합 + uniform resample (연속 scan edge 를 densify-충돌검증) ---
    try:
        final_traj, final_is_transit, skipped_vps, runs_info, final_kinds = PT.interpolate_and_resample(
            selected, transit_segments, robot_cfg,
            mode=PT.RESAMPLE_MODE, spacing=spacing,
            reconfig_threshold_rad=reconfig_rad, world_scene=world_config,
            scan_paths=scan_paths,
        )
    except RuntimeError as exc:   # <2 safe-run: 모든 인접 전이가 이을 수 없는 reconfig
        return {"ok": False, "error": str(exc), "M": M, "reconfig_mismatch": mismatch}

    skipped_orig = [int(vp_order[i]) for i in skipped_vps]
    return {
        "ok": True,
        "final_traj": final_traj,
        "final_is_transit": final_is_transit,
        "final_kinds": final_kinds,
        "entry": np.asarray(final_traj[0], dtype=np.float64),
        "exit": np.asarray(final_traj[-1], dtype=np.float64),
        "M": M,
        "covered": int(runs_info["kept"][2]),
        "dropped": skipped_orig,
        "n_runs": len(runs_info["runs"]),
        "reconfig_req": n_reconfig_req,
        "transit_req": n_transit_req,
        "transit_ok": n_transit_ok,
        "collision_fallback_req": n_collision_fallback_req,
        "collision_fallback_ok": n_collision_fallback_ok,
        "reconfig_mismatch": mismatch,
    }


def _singleton_component(component):
    """viewpoint 1개짜리 성분 → 자명한 1행 세그먼트.

    이을 edge 가 없어 계획할 것이 없지만 **방문은 해야 한다.** 예전에는 `n_members < 2` 를
    통째로 건너뛰어 그 viewpoint 가 joined 에서 빠졌고, `--require-full-coverage` 도 그걸
    잡지 못했다(Delaunay 고립 정점이 있는 물체에서 발생). 여기서 1행 세그먼트로 만들어
    join 에 넘기면 seam transit 이 앞뒤를 이어준다.
    """
    selected = np.asarray(component["selected_joints"], dtype=np.float64).reshape(1, -1)
    return {
        "M": 1, "covered": 1, "dropped": [], "n_runs": 1,
        "reconfig_req": 0, "transit_req": 0, "transit_ok": 0,
        "collision_fallback_req": 0, "collision_fallback_ok": 0,
        "n_collisions": 0, "collision_free": True,
        # 한 자세에 머무르는 구간이라 소요 시간이 없다. 충돌 검사는 joined 게이트가 한다.
        "total_time": 0.0, "transit_time": 0.0, "n_waypoints": 1,
        "max_joint_vel_ratio": 0.0, "max_joint_acc_ratio": 0.0,
        "reconfig_mismatch": 0, "csv": None,
        "final_traj": selected,
        "final_is_transit": np.zeros(1, dtype=bool),   # scan point (transit 아님)
        "final_kinds": np.full(1, PT.WAYPOINT_VIEWPOINT, dtype=np.int8),
        "entry": selected[0].copy(), "exit": selected[0].copy(),
    }


def _verify_component(component, *, robot_cfg, world_config, reconfig_rad, wd_m,
                      spacing, out_csv=None, enable_via_ladder=True,
                      require_full_coverage=False, motion_planner=None):
    """한 성분을 Phase 4-6 으로 검증. ``out_csv=None`` 이면 파일을 쓰지 않는다."""
    pr = _plan_and_resample_component(
        component, robot_cfg=robot_cfg, world_config=world_config,
        reconfig_rad=reconfig_rad, wd_m=wd_m,
        spacing=spacing, enable_via_ladder=enable_via_ladder,
        motion_planner=motion_planner,
    )
    if not pr["ok"]:
        return {
            "M": pr["M"], "covered": 0, "dropped": [], "n_runs": 0,
            "reconfig_req": 0, "transit_req": 0, "transit_ok": 0,
            "collision_fallback_req": 0, "collision_fallback_ok": 0,
            "n_collisions": 0,
            "collision_free": False, "total_time": float("nan"),
            "transit_time": float("nan"), "n_waypoints": 0,
            "max_joint_vel_ratio": float("nan"), "max_joint_acc_ratio": float("nan"),
            "reconfig_mismatch": pr.get("reconfig_mismatch", 0), "csv": None,
            "final_traj": None, "final_is_transit": None, "final_kinds": None,
            "entry": None, "exit": None, "error": pr["error"],
        }
    if require_full_coverage and pr["dropped"]:
        if out_csv is not None:
            Path(out_csv).unlink(missing_ok=True)
            Path(out_csv).with_suffix(".npz").unlink(missing_ok=True)
        return {
            "M": pr["M"], "covered": pr["covered"], "dropped": pr["dropped"],
            "n_runs": pr["n_runs"], "reconfig_req": pr["reconfig_req"],
            "transit_req": pr["transit_req"],
            "transit_ok": pr["transit_ok"], "n_collisions": 0,
            "collision_fallback_req": pr["collision_fallback_req"],
            "collision_fallback_ok": pr["collision_fallback_ok"],
            "collision_free": False, "total_time": float("nan"),
            "transit_time": float("nan"), "n_waypoints": len(pr["final_traj"]),
            "max_joint_vel_ratio": float("nan"), "max_joint_acc_ratio": float("nan"),
            "reconfig_mismatch": pr["reconfig_mismatch"], "csv": None,
            "final_traj": None, "final_is_transit": None, "final_kinds": None,
            "entry": None, "exit": None,
            "error": "full coverage required but viewpoint(s) were skipped",
        }
    gate = collision_gate_and_save(
        pr["final_traj"], pr["final_is_transit"], kinds=pr.get("final_kinds"),
        robot_cfg=robot_cfg, world_config=world_config, out_csv=out_csv,
    )
    return {
        "M": pr["M"], "covered": pr["covered"], "dropped": pr["dropped"],
        "n_runs": pr["n_runs"], "reconfig_req": pr["reconfig_req"],
        "transit_req": pr["transit_req"],
        "transit_ok": pr["transit_ok"], "reconfig_mismatch": pr["reconfig_mismatch"],
        "collision_fallback_req": pr["collision_fallback_req"],
        "collision_fallback_ok": pr["collision_fallback_ok"],
        "final_traj": pr["final_traj"], "final_is_transit": pr["final_is_transit"],
        "final_kinds": pr.get("final_kinds"),
        "entry": pr["entry"], "exit": pr["exit"], **gate,
    }


# =========================================================================
# Component joining: order → seam transits → stitch one continuous trajectory
# =========================================================================

@dataclass
class _VerifyState:
    """main 의 단계 사이를 흐르는 값 — 어느 단계가 채우는지 주석에."""
    args: argparse.Namespace
    out_dir: Path
    result: dict = None    # 복원
    meta: dict = None    # 복원
    object_name: str = None    # 복원
    object_position: np.ndarray = None    # 복원
    object_quat: np.ndarray = None    # 복원
    wd_m: float = None    # 복원
    reconfig_deg: float = None    # 복원
    reconfig_rad: float = None    # 복원
    roll_augmented: bool = None    # 복원
    robot_cfg: dict = None    # 준비
    world_config: object = None    # 준비
    home_q: np.ndarray = None    # 준비
    joined_stem: str = None    # 준비
    motion_planner: object = None    # 준비
    rows: list = None    # 성분 검증
    join_inputs: list = None    # 성분 검증
    joined_cids: set = None    # 성분 검증
    all_clean: bool = None    # 요약
    covered_total: int = None    # 요약
    expected_total: int = None    # 요약
    missing_total: int = None    # 요약


def _restore_world(st: _VerifyState):
    """해 h5 의 metadata 로 solve 당시의 씬 스냅샷·물체 pose·작업거리를 되살린다(--scene 은 실험용 override)."""
    args, out_dir = st.args, st.out_dir
    result = read_result_hdf5(args.result)
    meta = result["metadata"]
    object_name = args.object if args.object else decode_attr(meta["object"])
    object_position = np.asarray(decode_attr(meta["object_position"]), dtype=np.float64)
    object_quat = np.asarray(decode_attr(meta["object_quat_wxyz"]), dtype=np.float64)
    wd_m = float(decode_attr(meta["working_distance_m"]))
    reconfig_deg = float(decode_attr(meta["reconfig_threshold_deg"]))
    reconfig_rad = np.deg2rad(reconfig_deg)
    roll_augmented = bool(decode_attr(meta.get("roll_augmented", False)))

    # GLNS IK 가 풀린 바로 그 world 를 재현한다. 물체 pose 만으로는 부족하다 — 씬(테이블/벽/
    # 지그)이 바뀌면 같은 해라도 다른 월드에서 검증하게 된다. 그래서 h5 에 박제된 **스냅샷**을
    # 쓴다(이름이 아니라). solve 이후 YAML 이 편집돼도 검증은 같은 셀을 본다.
    snap = decode_attr(meta["scene"]) if "scene" in meta else None
    if args.scene is not None:
        # 명시 override 는 재현이 아니라 실험이다 — 조용히 다른 셀로 검증하지 않도록 알린다.
        config.load_scene(args.scene)
        if snap is not None:
            print(f"  WARNING: --scene {args.scene} overrides the scene baked into the h5 "
                  f"('{decode_attr(meta.get('scene_name', '?'))}') — "
                  f"this solution was NOT solved in that scene")
    elif snap is not None:
        config.load_scene_snapshot(snap)
    else:
        print(f"  Result predates scene snapshots — reproducing with default scene '{config.ACTIVE_SCENE}'")

    # 순서 주의: 씬 로드가 TARGET_OBJECT 를 씬 기본값으로 되돌리므로 pose 재주입은 반드시 그 뒤.
    config.TARGET_OBJECT["position"] = object_position
    config.TARGET_OBJECT["rotation"] = object_quat

    print(f"Result:   {args.result}")
    print(f"Object:   {object_name}  pos={object_position.tolist()}  quat(wxyz)={object_quat.tolist()}")
    print(f"WD:       {wd_m * 1000:.0f} mm   reconfig threshold: {reconfig_deg:.0f} deg"
          f"   roll_augmented: {roll_augmented}")
    print(f"Output:   {out_dir}")
    print()
    st.result = result
    st.meta = meta
    st.object_name = object_name
    st.object_position = object_position
    st.object_quat = object_quat
    st.wd_m = wd_m
    st.reconfig_deg = reconfig_deg
    st.reconfig_rad = reconfig_rad
    st.roll_augmented = roll_augmented

def _plan_home_transitions_only(st: _VerifyState) -> int:
    """--home-transitions-only: 기존 스캔 궤적(scan_<tag>.npz)의 양 끝과 HOME 사이만 계획한다. 반환: 종료코드."""
    args, out_dir, joined_stem, home_q, robot_cfg, world_config, wd_m, reconfig_rad = st.args, st.out_dir, st.joined_stem, st.home_q, st.robot_cfg, st.world_config, st.wd_m, st.reconfig_rad
    scan_npz = out_dir / f"{joined_stem}.npz"
    if not scan_npz.exists():
        print(f"HOME TRANSITIONS FAILED: scan trajectory not found: {scan_npz}")
        return 2
    if scan_npz.stat().st_mtime_ns < args.result.stat().st_mtime_ns:
        print("HOME TRANSITIONS FAILED: joined scan is older than the GLNS result; "
              "run Plan scan motion first.")
        return 2
    with np.load(scan_npz) as scan_data:
        scan_joints = np.asarray(scan_data["joints"], dtype=np.float64)
    motion_planner = PT.build_reconfig_motion_planner(robot_cfg, world_config)
    print("-" * 64)
    print("PLAN HOME TRANSITIONS (scan trajectory remains unchanged)")
    home_results = plan_home_transitions(
        scan_joints, home_q, robot_cfg=robot_cfg, world_config=world_config,
        wd_m=wd_m, spacing=args.spacing, reconfig_rad=reconfig_rad,
        enable_via_ladder=not args.no_via, motion_planner=motion_planner,
        out_dir=out_dir, transitions=args.home_transition,
    )
    all_home_ok = True
    for item in home_results:
        if not item["ok"]:
            all_home_ok = False
            print(f"  {item['label']}: FAILED (no collision-free route)")
            continue
        gate = item["gate"]
        print(f"  {item['label']}: OK [{item['route']}], "
              f"{gate['n_waypoints']} waypoints, time={gate['total_time']:.1f}s")
        print(f"    CSV: {gate['csv']}")
    print("=" * 64)
    return 0 if all_home_ok else 2

def _verify_components(st: _VerifyState):
    """성분마다 GLNS 순서를 충돌-free 이동으로 바꾼다(단일점은 그대로). 충돌-free 인 것만 join 대상."""
    args, result, robot_cfg, world_config, reconfig_rad, wd_m, motion_planner = st.args, st.result, st.robot_cfg, st.world_config, st.reconfig_rad, st.wd_m, st.motion_planner
    rows = []
    join_inputs = []   # 충돌-free 성분(joined 대상): final_traj/endpoints
    joined_cids = set()   # 실제로 joined 에 들어간 성분 — 전역 커버리지 판정의 기준
    for component in result["components"]:
        cid = component["name"]
        status = component["status"]
        n_members = len(component["members"])
        print("-" * 64)
        print(f"[component {cid}] status={status}, {n_members} viewpoints")

        if status != "solved":
            print(f"    SKIP - {status}: {component.get('reason', '')}")
            rows.append((cid, status, n_members, None))
            continue

        if n_members < 2:
            # 이을 edge 는 없지만 방문은 해야 한다 — 건너뛰면 joined 에서 조용히 사라진다.
            res = _singleton_component(component)
            print("    single viewpoint - no edge to plan, included in the join as is")
        else:
            # 성분별 CSV/npz 는 쓰지 않는다(out_csv=None). join 은 메모리의 final_traj 를
            # 쓰고, 실행용 산출물은 joined 하나면 충분하다.
            res = _verify_component(
                component, robot_cfg=robot_cfg, world_config=world_config,
                reconfig_rad=reconfig_rad, wd_m=wd_m,
                spacing=args.spacing, enable_via_ladder=not args.no_via,
                require_full_coverage=args.require_full_coverage,
                motion_planner=motion_planner,
            )
        rows.append((cid, "solved", n_members, res))

        if res.get("error"):
            print(f"    SKIP - {res['error']}")
            continue

        verdict = "OK (collision-free)" if res["collision_free"] else \
                  f"FAIL — {res['n_collisions']} colliding dense waypoints"
        drop_note = ""
        if res["dropped"]:
            split = f", split into {res['n_runs']} runs" if res["n_runs"] > 1 else ""
            drop_note = (f"\n    dropped {len(res['dropped'])} viewpoint(s) "
                         f"(scan-collision/transit-fail){split}, "
                         f"original idx: {res['dropped']}")
        time_note = (f", time={res['total_time']:.1f}s "
                     f"(scan={res['total_time'] - res['transit_time']:.1f}s, "
                     f"transit={res['transit_time']:.1f}s; joint vel/acc vs limit "
                     f"{res['max_joint_vel_ratio']:.2f}/{res['max_joint_acc_ratio']:.2f})"
                     ) if res["collision_free"] else ""
        fallback_note = (f", scan-collision fallback "
                         f"{res['collision_fallback_ok']}/{res['collision_fallback_req']}"
                         if res["collision_fallback_req"] else "")
        print(f"    transit {res['transit_ok']}/{res['transit_req']} OK{fallback_note}, "
              f"coverage {res['covered']}/{res['M']}, "
              f"{res['n_waypoints']} waypoints{time_note}{drop_note}")
        print(f"    -> {verdict}")
        if res["collision_free"]:
            joined_cids.add(cid)
            join_inputs.append({
                "cid": cid, "final_traj": res["final_traj"],
                "final_is_transit": res["final_is_transit"],
                "final_kinds": res.get("final_kinds"),
                "entry": res["entry"], "exit": res["exit"],
            })
    st.rows = rows
    st.join_inputs = join_inputs
    st.joined_cids = joined_cids

def _print_summary(st: _VerifyState):
    """성분 표와 전역 커버리지(viewpoint 단위 — 성분이 통째로 빠져도 드러나게)."""
    rows, joined_cids = st.rows, st.joined_cids
    # --- 요약 ---
    print("=" * 64)
    print("SUMMARY")
    print("-" * 64)
    print(f"{'comp':>4} {'status':>10} {'vp':>4} {'cover':>6} {'drop':>5} "
          f"{'recfg':>6} {'transit':>8} {'coll':>5} {'time(s)':>8}")
    solved_total = 0
    solved_clean = 0
    expected_total = 0     # 모든 성분의 viewpoint 합 (= reachable 총합)
    covered_total = 0      # joined 에 실제로 들어간 viewpoint 합
    for cid, status, n_members, res in rows:
        expected_total += n_members
        if res is None:
            print(f"{cid:>4} {status:>10} {n_members:>4} {'-':>6} {'-':>5} "
                  f"{'-':>6} {'-':>8} {'-':>5} {'-':>8}")
            continue
        solved_total += 1
        if res["collision_free"]:
            solved_clean += 1
        if cid in joined_cids:
            covered_total += res["covered"]
        coll = "0" if res["collision_free"] else str(res["n_collisions"])
        tstr = f"{res['total_time']:.1f}" if res["collision_free"] else "-"
        print(f"{cid:>4} {status:>10} {res['M']:>4} {res['covered']:>6} "
              f"{len(res['dropped']):>5} {res['reconfig_req']:>6} "
              f"{res['transit_ok']}/{res['transit_req']:<6} {coll:>5} {tstr:>8}")

    print("-" * 64)
    all_clean = solved_total > 0 and solved_clean == solved_total
    headline = "YES" if all_clean else "NO"
    print(f"All solved components collision-free: {headline} "
          f"({solved_clean}/{solved_total})")
    # 커버리지는 **성분 단위가 아니라 viewpoint 단위 전역**으로 센다. 성분 하나가 통째로
    # 빠져도(못 푼 성분, 예전의 1-viewpoint 스킵) 여기서 드러나야 한다.
    missing_total = expected_total - covered_total
    print(f"Coverage: {covered_total}/{expected_total} viewpoints"
          + (f"  ({missing_total} MISSING)" if missing_total else ""))
    if missing_total:
        print("NOTE: some viewpoints are missing from the join - either an unsolved "
              "component, or a stretch where the collision-aware motion could not "
              "preserve the GLNS path (scan-edge collision / transit failure).")
    print("=" * 64)
    st.all_clean = all_clean
    st.covered_total = covered_total
    st.expected_total = expected_total
    st.missing_total = missing_total

def _join_components(st: _VerifyState):
    """--join: 충돌-free 성분들을 seam transit 으로 잇는 실행 궤적 하나(scan_<tag>.csv). 반환: 종료코드 또는 None(계속)."""
    args, out_dir, joined_stem, join_inputs, missing_total, covered_total, expected_total, object_name, object_position, object_quat, wd_m, reconfig_deg, home_q, robot_cfg, world_config, reconfig_rad, motion_planner = st.args, st.out_dir, st.joined_stem, st.join_inputs, st.missing_total, st.covered_total, st.expected_total, st.object_name, st.object_position, st.object_quat, st.wd_m, st.reconfig_deg, st.home_q, st.robot_cfg, st.world_config, st.reconfig_rad, st.motion_planner
    print("JOIN COMPONENTS -> single continuous trajectory")
    print("-" * 64)
    if args.require_full_coverage and missing_total:
        (out_dir / f"{joined_stem}.csv").unlink(missing_ok=True)
        (out_dir / f"{joined_stem}.npz").unlink(missing_ok=True)
        print(f"  FAIL - --require-full-coverage: {missing_total} viewpoint(s) "
              f"missing from joined ({covered_total}/{expected_total}); not written.")
        print("=" * 64)
        return 1
    if not join_inputs:
        print("  no collision-free component to join - joined not written.")
        print("=" * 64)
    else:
        joined_csv = out_dir / f"{joined_stem}.csv"
        # 파일명이 더 이상 생성 조건을 담지 않으므로 npz sidecar 에 남긴다
        # (예전 DP 가 trajectory_dp_ee_s0010_… 로 인코딩하던 정보의 자리).
        joined_meta = {
            "source_solution": str(args.result),
            "object": object_name,
            "object_position": object_position.tolist(),
            "object_quat_wxyz": object_quat.tolist(),
            "working_distance_mm": wd_m * 1000.0,
            "spacing_m": args.spacing,
            "reconfig_threshold_deg": reconfig_deg,
            "order_strategy": args.order,
            "home_bracket": bool(args.home_bracket),
            "coverage": [covered_total, expected_total],
        }
        try:
            jr = join_components(
                join_inputs, home_q, robot_cfg=robot_cfg, world_config=world_config,
                wd_m=wd_m, spacing=args.spacing,
                reconfig_rad=reconfig_rad, enable_via_ladder=not args.no_via,
                home_bracket=args.home_bracket, order_strategy=args.order,
                out_csv=joined_csv, motion_planner=motion_planner,
                meta=joined_meta,
            )
        except SeamFailure as exc:
            print(f"  SEAM FAILED: {exc} - cannot bridge (via-home included). joined not written.")
            print("=" * 64)
            return 2
        hb = args.home_bracket
        seq = (["HOME"] if hb else []) + [jr["order_desc"]] + (["HOME"] if hb else [])
        print(f"  order({args.order}): {' -> '.join(seq)}")
        print(f"  seams {jr['n_seams']}: routes={jr['seam_routes']}")
        g = jr["gate"]
        if g["collision_free"]:
            print(f"  -> OK (collision-free), {g['n_waypoints']} waypoints, "
                  f"time={g['total_time']:.1f}s "
                  f"(scan={g['total_time'] - g['transit_time']:.1f}s, "
                  f"transit={g['transit_time']:.1f}s; joint vel/acc vs limit "
                  f"{g['max_joint_vel_ratio']:.2f}/{g['max_joint_acc_ratio']:.2f})")
            print(f"  CSV: {g['csv']}")
            print("=" * 64)
        else:
            print(f"  -> FAIL - {g['n_collisions']} colliding dense waypoints; joined not saved")
            print("=" * 64)
            return 1
    return None

def main() -> int:
    args = _parse_args()
    out_dir = args.output_dir if args.output_dir is not None else args.result.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("VERIFY GLNS TRAJECTORY (collision-aware, per component)")
    print("=" * 64)

    # 충돌 게이트가 시간을 매기기 전에만 반영되면 된다. 여기가 그 앞이다.
    PT.apply_timing_cli(args)

    st = _VerifyState(args=args, out_dir=out_dir)
    _restore_world(st)
    robot_cfg = PT.resolve_robot_config(PT.ROBOT_CONFIG)
    world_config = PT.build_collision_world(st.object_name)
    home_q = np.asarray(config.ROBOT_START_STATE, dtype=np.float64)

    # 스캔 산출물 이름 — --tag 가 있으면 scan_<tag>(보통 tag = 실행 시각), 없으면 scan (덮어씀).
    joined_stem = f"scan_{args.tag}" if args.tag else "scan"
    st.robot_cfg, st.world_config, st.home_q, st.joined_stem = robot_cfg, world_config, home_q, joined_stem
    if args.home_transitions_only:
        return _plan_home_transitions_only(st)
    st.motion_planner = PT.build_reconfig_motion_planner(robot_cfg, world_config)
    _verify_components(st)
    _print_summary(st)
    if args.join:
        rc = _join_components(st)
        if rc is not None:
            return rc
    return 0 if st.all_clean else 1


if __name__ == "__main__":
    sys.exit(main())
