"""core CLI 들이 공유하는 argparse 조각 — 물체 pose 와 IK 후보 옵션.

check_ik·glns/solve·tilt_motion·plan_move·scan_plan 이 각자 같은 인자를 정의하고 같은 순서(씬 → 물체 배치 →
CLI override)로 적용하던 것을 한 곳에 둔다. 앱이 보내는 플래그(core/glns/commands.py 의 IkCandidateOptions)와
CLI 가 받는 플래그가 여기서 만난다 — 한쪽에 플래그를 더하면 다른 쪽도 여기서 바뀐다. numpy 만 쓴다.
"""

from __future__ import annotations

import argparse
from typing import Callable

import numpy as np

from . import scene_config


# ── 물체 pose ──────────────────────────────────────────────────────────────────
def add_object_pose_arguments(parser: argparse.ArgumentParser) -> None:
    """--scene + --object-position/--object-quat. `--object` 는 호출자가 정의한다(필수 여부가 다르다)."""
    scene_config.add_cli_argument(parser)
    parser.add_argument("--object-position", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="물체 바닥 중심 (robot base_link frame, m) — 씬 배치 대신 (예: Isaac 기즈모 pose)")
    parser.add_argument("--object-quat", type=float, nargs=4, default=None, metavar=("W", "X", "Y", "Z"),
                        help="물체 회전 쿼터니언 (w x y z) — 씬 배치 대신")


def apply_object_pose(args: argparse.Namespace, config, *, log: Callable[[str], None] = print) -> str:
    """씬 → 물체 배치 → CLI override 순으로 config.TARGET_OBJECT 를 채운다. 반환: 'scene_placement' | 'cli'.

    씬이 먼저다 — 물체 배치(object_placements)가 씬 소유라, 씬을 나중에 적용하면 배치가 되돌아간다.
    """
    scene_config.apply_cli(args, config)
    if config.apply_object_placement(args.object):
        log(f"  Per-object placement '{args.object}': pos={config.TARGET_OBJECT['position']}, "
            f"quat={config.TARGET_OBJECT['rotation']}")
    source = "scene_placement"
    if getattr(args, "object_position", None) is not None:
        config.TARGET_OBJECT["position"] = np.asarray(args.object_position, dtype=np.float64)
        log(f"  Object position override (robot frame): {list(args.object_position)}")
        source = "cli"
    if getattr(args, "object_quat", None) is not None:
        config.TARGET_OBJECT["rotation"] = np.asarray(args.object_quat, dtype=np.float64)
        log(f"  Object rotation override (w,x,y,z): {list(args.object_quat)}")
        source = "cli"
    return source


# ── IK 후보 옵션 ────────────────────────────────────────────────────────────────
def add_ik_candidate_arguments(parser: argparse.ArgumentParser, *, batch_flag: str,
                               num_seeds_default: int, batch_default: int, ik_seed_default: int,
                               dedup_rad_default: float) -> None:
    """roll/tilt 증강·dedup·seed·base-ref·front-reach. check_ik 와 solve 가 **같은 값**을 받아야 저장 IK 가
    재사용된다(ik_store.build_settings). batch 플래그 이름만 스크립트별로 다르다(--batch-size / --ik-batch-size)."""
    parser.add_argument("--num-seeds", type=int, default=num_seeds_default,
                        help=f"IK seeds per viewpoint (default: {num_seeds_default})")
    parser.add_argument(batch_flag, type=int, default=batch_default,
                        help=f"IK GPU batch size (default: {batch_default}) — 결과에 영향 없음")
    parser.add_argument("--ik-seed", type=int, default=ik_seed_default,
                        help=f"Deterministic cuRobo IK seed (default: {ik_seed_default})")
    # 증강 — 기본은 꺼짐(nominal 만). 앱(Solve IK 패널)은 둘 다 켠다.
    parser.add_argument("--roll-augment", action="store_true",
                        help="add optical-axis roll IK pose variants")
    parser.add_argument("--roll-step-deg", type=float, default=30.0,
                        help="[--roll-augment] roll sweep step deg (default: 30 → 11 poses)")
    parser.add_argument("--tilt-augment", action="store_true",
                        help="add off-normal tilt IK pose variants (nominal camera XY axes)")
    parser.add_argument("--tilt-angles-deg", type=float, nargs="+", default=[5.0, 10.0],
                        help="[--tilt-augment] tilt magnitudes (default: 5 10)")
    parser.add_argument("--tilt-azimuths", type=int, default=8,
                        help="[--tilt-augment] evenly spaced tilt azimuths (default: 8)")
    # dedup — 기본 켜짐.
    parser.add_argument("--no-dedup", dest="dedup", action="store_false",
                        help="IK 후보 near-duplicate 제거를 끈다(전부 후보로 남긴다)")
    parser.set_defaults(dedup=True)
    parser.add_argument("--dedup-rad", type=float, default=dedup_rad_default,
                        help=f"[dedup] L∞ 관절 임계 rad (default: {dedup_rad_default})")
    # 첫 값이 음수일 수 있으니 호출자는 --base-ref=<v> (등호) 로 넘긴다.
    parser.add_argument("--base-ref", "--base-section-ref", dest="base_ref", type=float, default=None,
                        help="현재 base(shoulder_pan) 관절값 [rad]. 주면 모든 IK 해의 base 를 이 값에 가장 "
                             "가까운 2π 등가로 다시 표현한다(solve 는 base 를 비주기로 다뤄 그 표현 안에서만 푼다)")
    parser.add_argument("--front-reach-deg", type=float, default=None,
                        help="주면 base 가 그 지점 방향에서 이 각도 안을 보는 IK 해만 쓴다(팔을 베이스 위로 "
                             "넘겨 반대쪽에서 닿는 분기 제외). 보통 90")


def validate_ik_candidate_args(parser: argparse.ArgumentParser, args: argparse.Namespace, *, batch_attr: str) -> None:
    if args.num_seeds <= 0:
        parser.error("--num-seeds must be > 0")
    if getattr(args, batch_attr) <= 0:
        parser.error(f"--{batch_attr.replace('_', '-')} must be > 0")
    if args.ik_seed < 0:
        parser.error("--ik-seed must be >= 0")
    if not 0.0 < args.roll_step_deg <= 180.0:
        parser.error("--roll-step-deg must be in (0, 180]")
    if args.tilt_azimuths < 1:
        parser.error("--tilt-azimuths must be >= 1")
    if any(a <= 0.0 or a > 45.0 for a in args.tilt_angles_deg):
        parser.error("--tilt-angles-deg values must be in (0, 45]")
    if args.dedup and args.dedup_rad <= 0.0:
        parser.error("--dedup-rad must be > 0")
