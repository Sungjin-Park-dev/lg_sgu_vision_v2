#!/usr/bin/env python3
"""CLI for viewpoint generation (surface FPS or CAD faces) + Delaunay adjacency."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

SCRIPTS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS_ROOT))

from common import config, scene_config  # noqa: E402
from core.viewpoint import (  # noqa: E402
    DEFAULT_DELAUNAY_DISTANCE_FACTOR,
    DEFAULT_STEP_TOL_LINEAR,
    DEFAULT_DELAUNAY_MAX_NORMAL_ANGLE_DEG,
    DEFAULT_DELAUNAY_NEIGHBORS,
    ViewpointGenParams,
    brep,
    cad_pipeline,
    finish_viewpoints,
    load_meshes,
    prepare_viewpoints,
    save_viewpoints_hdf5,
    select,
)

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='표면 뷰포인트 생성 + Delaunay 인접 그래프 (방문 순서는 GLNS 가 정한다)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 기본: FOV 기반 자동 간격
  uv run scripts/core/viewpoint/cli.py --object sample

  # 재질 필터
  uv run scripts/core/viewpoint/cli.py --object sample --material-rgb "0,255,0"

  # Delaunay 그래프 노브
  uv run scripts/core/viewpoint/cli.py --object sample --delaunay-max-normal-angle 90
        """,
    )

    # --- Viewpoint generation ---
    parser.add_argument('--object', type=str, required=True, help='오브젝트 이름')
    scene_config.add_cli_argument(parser)
    # 기본은 data/{object}/mesh/source.obj 다. STEP(.stp/.step)을 주면 cascadio 로 테셀레이션하고
    # source.obj 와 같은 자세·원점으로 맞춘 뒤 파이프라인에 태운다.
    parser.add_argument('--mesh', type=Path, default=None,
                        help='읽을 메시 파일 (기본: data/{object}/mesh/source.obj). '
                             '.stp/.step 지원')
    parser.add_argument('--mesh-tol', type=float, default=None,
                        help=f'STEP 테셀레이션 허용 오차 mm '
                             f'(기본 {DEFAULT_STEP_TOL_LINEAR}) — 작을수록 삼각형이 많다')
    parser.add_argument('--part', type=str, default=None,
                        help='어셈블리 STEP 에서 샘플링할 부품(솔리드) 이름. 나머지 부품은 '
                             '화면·가시성 판정에는 남는다')
    parser.add_argument('--no-filter-occluded', action='store_true',
                        help='가시성(가림) 필터 끄기 — 카메라가 못 보는 점도 남긴다')
    parser.add_argument('--no-mesh-align', action='store_true',
                        help='STEP --mesh 를 source.obj 자세/원점에 맞추지 않고 CAD 좌표 그대로 쓴다 '
                             '(메시 파일은 원래 정렬하지 않는다)')
    parser.add_argument('--material-rgb', type=str, default=None,
                        help='Target material RGB color as "R,G,B" (e.g., "0,255,0")')
    parser.add_argument('--color-tolerance', type=float, default=5.0,
                        help='RGB color matching tolerance (default: 5.0)')
    parser.add_argument('--row-spacing', type=float, default=None,
                        help='Row spacing in mm (default: FOV height * (1-overlap))')
    parser.add_argument('--col-spacing', type=float, default=None,
                        help='Column spacing in mm (default: FOV width * (1-overlap))')

    # --- Camera spec (h5 metadata/camera_spec 로 저장 → IK/궤적/GLNS/Isaac 이 이 값을 쓴다) ---
    parser.add_argument('--fov-width', type=float, default=None,
                        help=f'FOV width in mm (default: {config.CAMERA_FOV_WIDTH_MM:.0f})')
    parser.add_argument('--fov-height', type=float, default=None,
                        help=f'FOV height in mm (default: {config.CAMERA_FOV_HEIGHT_MM:.0f})')
    parser.add_argument('--overlap', type=float, default=None,
                        help='FOV overlap ratio 0~1 '
                             f'(default: {config.CAMERA_OVERLAP_RATIO}). --row/col-spacing 이 우선')
    parser.add_argument('--working-distance', type=float, default=None,
                        help='Working distance in mm — 카메라 끝(렌즈 배럴 앞면)에서 검사면까지 '
                             f'(default: {config.CAMERA_WORKING_DISTANCE_MM:g}, '
                             f'최소 {config.CAMERA_MIN_WORKING_DISTANCE_MM:.1f} 초과)')
    parser.add_argument('--no-filter-bottom', action='store_true', default=False,
                        help='Disable bottom-face filtering')
    parser.add_argument('--bottom-angle', type=float, default=80.0,
                        help='Bottom filter angle in degrees (default: 80)')

    # --- Clustering ---
    # --- Sampling / Ordering ---
    # 샘플러 둘: 삼각형 표면 FPS(기본) 와 STEP 의 B-rep 면 격자(cad). grid(PCA 평면 투영) 는 제거했다.
    parser.add_argument('--sampler', choices=['surface', 'cad'], default='surface',
                        help='surface = 메시 표면 FPS (기본) / cad = STEP 의 B-rep 면 위 격자 '
                             '(--mesh 가 .stp/.step 이어야 한다; viewpoint_studio 의 "CAD faces")')
    parser.add_argument('--surface-spacing', type=float, default=None,
                        help='[surface] FPS 목표 표면 간격 mm (기본: FOV 작은 축)')
    parser.add_argument('--fillet-skip-mm', type=float, default=brep.DEFAULT_FILLET_MAX_RADIUS_MM,
                        help='[cad] 이 반지름 이하의 필렛(둥근 모서리) 면은 건너뛴다 — 이웃 샷이 덮는다')
    parser.add_argument('--selection', choices=['none', 'greedy'], default='none',
                        help='[cad] none = 샘플러 그대로 / greedy = 구멍 후보를 더한 뒤 커버리지 목표를 '
                             '만족하는 최소 집합을 고른다')
    parser.add_argument('--selection-target', type=float, default=1.0,
                        help='[cad] greedy 의 커버리지 목표 (0~1, 기본 1.0)')
    parser.add_argument('--coverage', action='store_true',
                        help='[cad] 면별 커버리지를 계산해 출력·metadata 에 남긴다')
    # --- Viewpoint adjacency (future GLNS constraint graph) ---
    parser.add_argument('--no-delaunay', action='store_true',
                        help='로컬 표면 Delaunay 인접 그래프 생성/저장을 비활성화')
    parser.add_argument('--delaunay-neighbors', type=int, default=DEFAULT_DELAUNAY_NEIGHBORS,
                        help=f'로컬 Delaunay kNN 크기 (기본: {DEFAULT_DELAUNAY_NEIGHBORS})')
    parser.add_argument('--delaunay-distance-factor', type=float,
                        default=DEFAULT_DELAUNAY_DISTANCE_FACTOR,
                        help='edge 최대 길이 / 로컬 spacing 비율 '
                             f'(기본: {DEFAULT_DELAUNAY_DISTANCE_FACTOR})')
    parser.add_argument('--delaunay-max-normal-angle', type=float,
                        default=DEFAULT_DELAUNAY_MAX_NORMAL_ANGLE_DEG,
                        help='인접 edge의 최대 법선 차이 deg '
                             f'(기본: {DEFAULT_DELAUNAY_MAX_NORMAL_ANGLE_DEG:.0f})')

    # --- Output ---
    # solve.py --output / verify.py --output-dir 와 짝을 맞춘다. 이게 없으면 세 단계 중
    # viewpoint 만 리다이렉션이 안 돼서, data/ 를 건드리지 않는 실행(회귀 테스트 등)이 불가능하다.
    parser.add_argument('--output', type=Path, default=None,
                        help='출력 h5 경로 '
                             '(기본: data/{object}/viewpoint/{N}/viewpoints_{method}.h5)')

    # --- Debug ---
    parser.add_argument('--dry-run', action='store_true', help='통계만 출력, HDF5 저장 안 함')

    args = parser.parse_args()

    # Validate RGB format
    if args.material_rgb is not None:
        try:
            rgb_parts = args.material_rgb.split(',')
            if len(rgb_parts) != 3:
                raise ValueError("RGB must have 3 components")
            r, g, b = map(int, rgb_parts)
            if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
                raise ValueError("RGB values must be in range [0, 255]")
        except ValueError as e:
            parser.error(f"Invalid RGB format: {e}")

    if args.delaunay_neighbors < 3:
        parser.error("--delaunay-neighbors must be >= 3")
    if args.delaunay_distance_factor <= 0.0:
        parser.error("--delaunay-distance-factor must be > 0")
    if not 0.0 < args.delaunay_max_normal_angle <= 180.0:
        parser.error("--delaunay-max-normal-angle must be in (0, 180]")

    for flag, value in (("--fov-width", args.fov_width), ("--fov-height", args.fov_height)):
        if value is not None and value <= 0.0:
            parser.error(f"{flag} must be > 0")
    if args.overlap is not None and not 0.0 <= args.overlap < 1.0:
        parser.error("--overlap must be in [0, 1)")
    if args.working_distance is not None:
        problem = config.working_distance_error(args.working_distance)
        if problem:
            parser.error(f"--working-distance: {problem}")

    return args

def main():
    args = parse_arguments()

    # 물체별 배치를 반영(rotation 은 bottom-filter 판정에 사용 — line ~1776).
    # 씬을 먼저 반영한다 — 물체 배치(object_placements)가 이제 씬 소유다.
    scene_config.apply_cli(args, config)
    if config.apply_object_placement(args.object):
        print(f"  Per-object placement '{args.object}': quat={config.TARGET_OBJECT['rotation']}")

    input_path = str(args.mesh) if args.mesh \
        else str(config.get_mesh_path(args.object, mesh_type="source"))

    # 재질 필터를 안 주면 물체별 기본값(config)에서 채운다 — 안 그러면 sample 이 조용히
    # 161개(전체 메시)로 나온다. 정답은 초록 재질만 74개다.
    rgb_source = "지정"
    if args.material_rgb is None:
        # STEP/CAD 에는 재질 구분이 없다 — 물체 기본값을 그대로 들고 가면 매칭 실패로
        # 끝난다(viewpoint_studio 도 소스가 STEP 이면 재질 칸을 비운다).
        is_step = args.mesh is not None and Path(args.mesh).suffix.lower() in (".stp", ".step")
        if not is_step:
            args.material_rgb = config.OBJECT_TARGET_MATERIAL.get(args.object)
            rgb_source = "config 기본값"

    # STEP 에서 대상을 좁히는 것은 재질이 아니라 **부품**이다 — 위 재질 기본값과 같은 이유로
    # config 에서 채운다. 안 그러면 sample 이 지그(SAMPLE_BRACKET)까지 조용히 샘플링한다.
    part_source = "지정"
    if args.part is None and args.mesh is not None \
            and Path(args.mesh).suffix.lower() in (".stp", ".step"):
        args.part = config.OBJECT_TARGET_PART.get(args.object)
        part_source = "config 기본값"

    print("=" * 60)
    print("GENERATE VIEWPOINTS")
    print("=" * 60)
    print(f"Object: {args.object}")
    print(f"Input:  {input_path}")
    if args.material_rgb:
        print(f"Target RGB: {args.material_rgb}  ({rgb_source})")
    else:
        print(f"Target: entire mesh (no material filter)")
    if args.part:
        print(f"Target part: {args.part}  ({part_source})")
    print()

    # 1-2. Load mesh + extract target mesh (material filter)
    try:
        mesh, target_mesh, input_path = load_meshes(
            args.object, args.material_rgb, args.color_tolerance,
            mesh_path=args.mesh, part_name=args.part,
            align="none" if args.no_mesh_align else "auto", tol_linear=args.mesh_tol,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        return 1

    params = ViewpointGenParams(
        material_rgb=args.material_rgb,
        color_tolerance=args.color_tolerance,
        row_spacing_mm=args.row_spacing,
        col_spacing_mm=args.col_spacing,
        working_distance_mm=args.working_distance,
        fov_width_mm=args.fov_width,
        fov_height_mm=args.fov_height,
        overlap_ratio=args.overlap,
        filter_bottom=not args.no_filter_bottom,
        bottom_angle=args.bottom_angle,
        filter_occluded=not args.no_filter_occluded,
        surface_spacing_mm=args.surface_spacing,
        build_delaunay=not args.no_delaunay,
        delaunay_neighbors=args.delaunay_neighbors,
        delaunay_distance_factor=args.delaunay_distance_factor,
        delaunay_max_normal_angle_deg=args.delaunay_max_normal_angle,
    )

    # ------------------------------------------------------------------
    # 샘플링 → 그래프 → 저장. 두 샘플러가 같은 마무리(finish_viewpoints)를 지난다.
    # ------------------------------------------------------------------
    # hull·가림체는 자르기 전 **전체** 메시다 — 선택한 조각의 hull 은 물체의 hull 이 아니고,
    # 부품만 가림체로 쓰면 지그가 가리는 시야를 놓친다.
    align = "none" if args.no_mesh_align else "auto"
    if args.sampler == "cad":
        if not cad_pipeline.is_step(input_path):
            print(f"Error: --sampler cad 는 STEP 소스가 필요하다 (--mesh x.stp). 지금: {input_path}")
            return 1
        opts = cad_pipeline.CadSampleOptions(
            overlap=params.overlap_ratio, fillet_skip_mm=args.fillet_skip_mm,
            tol_linear=args.mesh_tol if args.mesh_tol is not None else float(DEFAULT_STEP_TOL_LINEAR),
            align=align, part_name=args.part,
            selection_mode=(select.SELECTION_GREEDY if args.selection == "greedy"
                            else select.SELECTION_NONE),
            selection_target=args.selection_target, coverage=args.coverage)
        surface = cad_pipeline.sample_cad_faces(
            input_path, params, mesh, opts,
            reference_mesh=cad_pipeline.reference_mesh_for(args.object))
        method = cad_pipeline.METHOD_BREP
        extra = ""
        if surface.get("hole_candidates"):
            extra += f" · 구멍 후보 {surface['hole_candidates']}개"
        if surface.get("candidate_count", 0) != len(surface["positions"]):
            extra += f" · 후보 {surface['candidate_count']}개에서 선택"
        summary = cad_pipeline.coverage_summary(surface).replace("**", "")
        print(f"  CAD faces: {len(surface['positions'])} viewpoints{extra}"
              + (f"\n  {summary}" if summary else ""))
    else:
        surface = prepare_viewpoints(target_mesh, params, occluder_mesh=mesh)
        method = cad_pipeline.METHOD_SURFACE
    res = finish_viewpoints(surface, params)

    # 9. Save to HDF5
    if args.dry_run:
        print()
        print("[DRY RUN] HDF5 not modified.")
    else:
        # 정규 이름으로 쓴다 — resolve_viewpoint_path 가 가장 먼저 찾는 이름이라
        # 같은 폴더에 후보가 여럿일 때의 mtime 자동선택 함정이 생기지 않는다.
        output_path = str(args.output) if args.output else str(config.get_viewpoint_path(
            args.object, len(res.positions), filename="viewpoints.h5",
        ))
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        print(f"Output: {output_path}")

        print("Saving to HDF5...")
        # config 가 아니라 params 에서 — 안 그러면 --working-distance 120 으로 만든 h5 가
        # 250 이라고 주장하고, 그걸 읽는 IK/궤적/Isaac 이 전부 250 으로 계획한다.
        camera_spec = params.camera_spec
        # 샘플러·선택·검사 한계 키는 viewpoint_studio 의 Save 와 같은 함수가 만든다.
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'input_mesh': str(input_path),
            **cad_pipeline.sampler_metadata(
                surface, params, method=method, part_name=args.part, align=align,
                fillet_skip_mm=args.fillet_skip_mm,
                surface_spacing_mm=(params.surface_spacing_mm if params.surface_spacing_mm
                                    else min(res.row_spacing_m, res.col_spacing_m) * 1000.0),
                overlap=params.overlap_ratio),
        }
        save_viewpoints_hdf5(
            res.positions, res.normals, output_path, metadata, camera_spec,
            adjacency=res.adjacency,
        )
        print()

    print("Complete!")
    print("=" * 60)

    # 시각화는 viewpoint_studio(viser)가 h5 를 직접 읽어 담당한다.

    return 0


if __name__ == '__main__':
    sys.exit(main())
