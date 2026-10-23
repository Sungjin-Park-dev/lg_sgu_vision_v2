"""data/{object}/ 아래 산출물 탐색 — 앱 드롭다운이 쓰는 목록 함수. numpy·h5py 없이 경로만.

세 앱과 옛 live_ik 가 각자 같은 glob 을 들고 있었다. 레이아웃은 docs/reference/data-formats.md.
"""

from __future__ import annotations

from pathlib import Path

# 읽을 수 있는 메시 형식. .stp/.step 은 cascadio(OpenCASCADE)로 테셀레이션된다.
MESH_SUFFIXES = (".obj", ".stp", ".step", ".ply", ".stl", ".glb")


def discover_objects(data_root: Path) -> list[str]:
    """data/{object}/mesh/source.obj 가 있는 물체 이름. source.usd 유무는 보지 않는다 —
    Isaac 은 로드 시점에 USD 가 없는 물체를 따로 알려준다(build_object_usd.py 안내)."""
    return [p.parent.parent.name for p in sorted(Path(data_root).glob("*/mesh/source.obj"))]


def discover_meshes(data_root: Path, object_name: str) -> list[Path]:
    """data/{object}/mesh/ 안의 읽을 수 있는 메시 파일들. source.obj 를 맨 앞에 둔다."""
    base = Path(data_root) / object_name / "mesh"
    found = [p for p in sorted(base.glob("*"))
             if p.suffix.lower() in MESH_SUFFIXES and not p.name.endswith(".bak")]
    found.sort(key=lambda p: (p.name != "source.obj", p.name))
    return found


def discover_viewpoints(data_root: Path, object_name: str) -> dict[str, Path]:
    """data/{object}/viewpoint/{N}/viewpoints*.h5 → {"{N}/{file}": path}."""
    base = Path(data_root) / object_name / "viewpoint"
    return {f"{p.parent.name}/{p.name}": p for p in sorted(base.glob("*/viewpoints*.h5"))}


def discover_results(project_root: Path) -> dict[str, Path]:
    """trajectory_studio 가 쓰는 고정 이름 GLNS 해(solution.h5) → {리포 상대경로: 절대경로}.

    Isaac Pipeline 이 쓰는 스탬프 이름(solution_{시각}.h5)은 일부러 안 잡는다 — 그쪽 dense
    산출물(scan_{시각}.npz)은 trajectory_studio 의 재생 경로(trajectory.npz)와 이름이 다르다.
    """
    project_root = Path(project_root)
    return {str(p.relative_to(project_root)): p.resolve()
            for p in sorted(project_root.glob("data/*/trajectory/*/solution.h5"))}
