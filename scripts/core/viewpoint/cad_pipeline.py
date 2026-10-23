"""CAD(B-rep) 면 샘플링 파이프라인 — 격자 → 공통 필터 → 구멍 후보 → 최소집합 선택 → 커버리지.

viewpoint_studio 의 "CAD faces (STEP)" 샘플러가 하는 일 전부다. 예전에는 이 흐름이 스튜디오
안에만 있어서 CLI(cli.py)·회귀 테스트가 같은 점을 만들 수 없었다. 이제 둘 다 여기를 부른다.

단계(순서가 결과를 정한다):
  1. ``brep.sample_step_aligned`` — 각 B-rep 면의 (u,v) 호장 격자에 카메라 프레임을 놓는다.
     격자 간격은 ``min(FOV_w, FOV_h)`` — 면의 (u,v) 축과 카메라 가로/세로가 어떻게 맞물릴지는
     면마다 달라, 작은 쪽을 쓰면 어느 방향이든 겹침이 보장된다(표면 FPS 와 같은 규약).
  2. ``finalize_viewpoints`` — bottom/가림 필터. FPS 샘플러와 **같은 함수**다. face_id·프레임
     축을 extras 로 함께 보내 필터가 점을 지울 때 같이 지워지게 한다.
  3. (greedy 일 때) 샘플러가 못 덮은 셀을 정면으로 겨냥한 **후보**를 풀에 더한다. 여기서
     고르지 않는다 — 줄이는 것은 4 에서만 한다.
  4. (greedy 일 때) 커버리지 목표를 만족하는 최소 부분집합을 고른다. adjacency 보다 앞이다 —
     그래프는 최종 집합 위에서 만들어야 한다.
  5. (요청 시) 면별 커버리지 보고. 분모는 **후보 풀** 기준으로 잡는다 — 선택 뒤에 다시
     계산하면 greedy 가 버린 셀이 분모에서도 빠져 더 작은 과녁을 맞히고 100% 를 주장한다
     (square_structure 에서 520 vs 632 cm²).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from common import config
from . import brep, select, visibility
from .mesh import load_as_trimesh
from .models import ViewpointGenParams
from .pipeline import append_viewpoints, finalize_viewpoints, subset_viewpoints

STEP_SUFFIXES = (".stp", ".step")
METHOD_BREP = "brep_grid"      # h5 metadata/method — 어느 샘플러가 만든 점인지
METHOD_SURFACE = "surface"


def is_step(path) -> bool:
    return Path(path).suffix.lower() in STEP_SUFFIXES


def reference_mesh_for(object_name: str):
    """정규 source.obj — CAD 좌표를 그 메시의 프레임에 맞추는 기준. 없으면 None(정렬 생략)."""
    canonical = Path(config.get_mesh_path(object_name, mesh_type="source"))
    return load_as_trimesh(canonical) if canonical.exists() else None


@dataclass(frozen=True)
class CadSampleOptions:
    """CAD 샘플러만의 노브. 카메라 스펙·필터·검사 한계는 ``ViewpointGenParams`` 가 든다."""

    overlap: float                                   # 0~1 — 격자 간격 = min(FOV) × (1 − overlap)
    fillet_skip_mm: float = brep.DEFAULT_FILLET_MAX_RADIUS_MM   # 이 반지름 이하 필렛 면은 건너뛴다
    tol_linear: Optional[float] = None               # STEP 테셀레이션 허용오차(None = 기본)
    align: str = "auto"                              # mesh.ALIGN_MODES
    part_name: Optional[str] = None                  # 어셈블리의 부품. None = 전체
    selection_mode: str = select.SELECTION_NONE      # select.SELECTION_NONE | SELECTION_GREEDY
    selection_target: float = 1.0                    # greedy 의 커버리지 목표(0~1)
    coverage: bool = False                           # 면별 커버리지 보고를 만들 것인가


def sample_cad_faces(mesh_path, params: ViewpointGenParams, full_mesh,
                     opts: CadSampleOptions, *, reference_mesh=None, rotation=None) -> dict:
    """STEP 소스 → surface dict (positions/normals/camera_positions/extras … + 선택·커버리지 결과).

    ``full_mesh`` 는 가림체 — 자르기 전 어셈블리 전체여야 지그에 가려지는 점을 놓치지 않는다.
    ``rotation`` 은 물체 배치 회전(bottom 판정용). None 이면 지금 config 의 배치를 쓴다.
    """
    mesh_path = Path(mesh_path)
    if not is_step(mesh_path):
        raise ValueError(f"CAD 샘플러는 STEP 소스가 필요하다 — .stp 파일을 고르세요 (지금: {mesh_path.name})")
    if rotation is None:
        rotation = config.TARGET_OBJECT["rotation"]
    positions, normals, meta = brep.sample_step_aligned(
        mesh_path, reference_mesh,
        fov_w_mm=params.fov_width_mm, fov_h_mm=params.fov_height_mm,
        overlap=opts.overlap,
        fillet_max_radius_mm=opts.fillet_skip_mm,
        tol_linear=opts.tol_linear, align=opts.align, part_name=opts.part_name,
        working_distance_mm=params.working_distance_mm,
        max_incidence_deg=params.max_incidence_deg, dof_mm=params.depth_of_field_mm)
    if len(positions) == 0:
        raise ValueError("CAD 면에서 점이 하나도 나오지 않았다 — Part 선택과 Faces 필터를 확인하세요")
    surface = finalize_viewpoints(
        positions, normals, params, occluder_mesh=full_mesh,
        # face_id 는 필터를 함께 통과해야 한다 — 커버리지 계산과 h5 추적성이 쓴다.
        # 프레임 축까지 실어 보낸다 — 판정이 촬영 사각형을 사각형으로 보려면 필요하고,
        # 필터가 점을 지울 때 함께 지워져야 어긋나지 않는다.
        extras={"face_id": meta["face_id"],
                "effective_fov_mm": meta["effective_fov_mm"],
                "frame_u": meta["frame_u"], "frame_v": meta["frame_v"],
                "fov_u_mm": meta["fov_u_mm"], "fov_v_mm": meta["fov_v_mm"]})
    greedy = opts.selection_mode == select.SELECTION_GREEDY
    need_cells = len(surface["positions"]) and (opts.coverage or greedy)
    cells = None
    if need_cells:
        try:
            cells = brep.surface_cells(
                mesh_path, part_name=opts.part_name, tol_linear=opts.tol_linear,
                align=opts.align, reference_mesh=reference_mesh)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] surface cells failed: {exc}")

    spec = visibility.SensorSpec.from_params(params)
    frames = visibility.ViewFrames.from_extras(surface["extras"])
    bottom_deg = params.bottom_angle if params.filter_bottom else 0.0

    def denominator(surf, frm):
        """검사 대상 셀 = 커버리지의 분모. **후보 풀** 기준(모듈 docstring 5)."""
        return brep.inspection_mask(
            cells, surf["positions"], surf["normals"],
            surf["extras"]["effective_fov_mm"], full_mesh, spec,
            bottom_angle_deg=bottom_deg, rotation=rotation, frames=frm)

    target_mask, unreachable_cm2 = None, 0.0
    if cells is not None:
        target_mask, unreachable_cm2 = denominator(surface, frames)

    # 3. 구멍 후보 — '샘플러 그대로' 모드는 건너뛴다(그 모드의 뜻이 정확히 그것이다).
    if cells is not None and greedy:
        covered = visibility.covered_by_any(
            cells.points, cells.normals, surface["positions"], surface["normals"],
            surface["extras"]["effective_fov_mm"], full_mesh, spec,
            mask=target_mask, frames=frames)
        hole = target_mask & ~covered
        if hole.any():
            face_fov = {i: tuple(info["effective_fov_mm"])
                        for i, info in enumerate(meta["infos"])
                        if "effective_fov_mm" in info}
            extra_p, extra_n, extra_e = brep.hole_candidates(
                cells, hole, face_fov, full_mesh, spec,
                default_fov_mm=(params.fov_width_mm, params.fov_height_mm))
            if len(extra_p):
                surface = append_viewpoints(surface, extra_p, extra_n, params, extras=extra_e)
                surface["hole_candidates"] = int(len(extra_p))
                frames = visibility.ViewFrames.from_extras(surface["extras"])
                # 분모를 다시 잡는다 — 구멍 후보가 닿는 셀은 '접근 불가' 가 아니다.
                target_mask, unreachable_cm2 = denominator(surface, frames)

    # 후보 수는 **선택 직전** 값이다 — 격자 + 구멍 후보까지가 고를 수 있는 전부다.
    surface["candidate_count"] = int(len(surface["positions"]))

    # 4. 선택 — adjacency 앞.
    if cells is not None and greedy:
        chosen = select.select(
            opts.selection_mode, cells, surface["positions"], surface["normals"],
            surface["extras"]["effective_fov_mm"], full_mesh, spec,
            mask=target_mask, target_ratio=opts.selection_target, frames=frames)
        if chosen is not None and len(chosen):
            frames = frames[chosen] if frames is not None else None
            surface = subset_viewpoints(surface, chosen)
            surface["selection_mode"] = opts.selection_mode

    # 5. 커버리지 보고.
    if opts.coverage and cells is not None and len(surface["positions"]):
        surface["coverage"] = brep.coverage_report(
            mesh_path, surface["positions"], surface["normals"],
            surface["extras"]["effective_fov_mm"],
            working_distance_mm=params.working_distance_mm, occluder_mesh=full_mesh,
            max_incidence_deg=params.max_incidence_deg, dof_mm=params.depth_of_field_mm,
            bottom_angle_deg=bottom_deg, rotation=rotation,
            part_name=opts.part_name, tol_linear=opts.tol_linear,
            align=opts.align, reference_mesh=reference_mesh, cells=cells, frames=frames,
            mask=target_mask, unreachable_cm2=unreachable_cm2)
    return surface


def coverage_summary(surface: dict) -> str:
    """사람이 읽는 한 줄 — 스튜디오 상태줄과 CLI 출력이 같은 문장을 쓴다.

    분모는 '검사 가능한 면적' 이다 — 아래를 향하거나 이상적 카메라로도 가려서 안 보이는 곳은
    뺐다. 뺀 면적은 **반드시 같이 보여준다**: 조용히 줄이면 커버리지 100% 가 "다 덮었다" 인지
    "볼 수 있는 것만 셌다" 인지 구분되지 않는다.
    """
    cov = surface.get("coverage")
    if not cov:
        return ""
    text = (f"커버리지 **{cov['covered_ratio']*100:.1f}%** "
            f"({cov['covered_cm2']:.0f}/{cov['target_cm2']:.0f} cm²)")
    if cov.get("unreachable_cm2", 0.0) >= 0.5:
        text += f" · 접근 불가 {cov['unreachable_cm2']:.0f}cm² 제외"
    holes = [(i, r) for i, r in cov["faces"].items() if r["ratio"] < 0.9 and r["target_cm2"] >= 1.0]
    if holes:
        worst = sorted(holes, key=lambda kv: kv[1]["ratio"])[:3]
        text += " · 구멍: " + ", ".join(
            f"면{i}({r['ratio']*100:.0f}%, {r['target_cm2']:.0f}cm²)" for i, r in worst)
    return text


def sampler_metadata(surface: dict, params: ViewpointGenParams, *, method: str,
                     part_name: Optional[str], align: str, fillet_skip_mm: float,
                     surface_spacing_mm, overlap: float) -> dict:
    """h5 metadata 중 샘플러·선택·검사 한계에 관한 키 — 스튜디오 Save 와 cli.py 가 같은 것을 쓴다.

    선택 단계는 **요청값이 아니라 실제로 적용된 값**을 남긴다(FPS 경로는 셀이 없어 선택을 돌리지
    않는다). inf 는 '그 한계를 안 걸었다' 는 뜻이고 h5 attr 로 그대로 왕복한다.
    """
    n = int(len(surface["positions"]))
    meta = {
        "method": method,
        "sampling_mode": method,
        "part_name": part_name or "",
        "align_mode": align,
        "selection_mode": surface.get("selection_mode", select.SELECTION_NONE),
        "candidate_count": int(surface.get("candidate_count", n)),
        "max_incidence_deg": params.max_incidence_deg,
        "depth_of_field_mm": params.depth_of_field_mm,
        "fillet_skip_mm": fillet_skip_mm if method == METHOD_BREP else 0.0,
        "surface_spacing_mm": surface_spacing_mm,
        "row_spacing_mm": surface["row_spacing_m"] * 1000.0,
        "col_spacing_mm": surface["col_spacing_m"] * 1000.0,
        # 0~1 비율 — config·ViewpointGenParams·cli.py 가 쓰는 단위(%는 GUI 표기일 뿐).
        "overlap_ratio": overlap,
        # 방문 순서가 없으므로 '경로 길이' 도 없다. greedy NN 베이스라인만 남긴다.
        "nn_path_length_mm": surface["original_path_length_mm"],
    }
    coverage = surface.get("coverage")
    if coverage:
        meta["coverage_ratio"] = float(coverage["covered_ratio"])
        meta["coverage_target_cm2"] = float(coverage["target_cm2"])          # 분모가 무엇이었는지
        meta["coverage_unreachable_cm2"] = float(coverage.get("unreachable_cm2", 0.0))
    return meta
