"""GLNS solve / verify 서브프로세스 명령 조립 — 두 앱(trajectory_studio·isaac_pipeline)이 같은 함수를 쓴다.

앱은 cuRobo 를 자기 프로세스에 안 들이고(Isaac 번들 파이썬·VRAM 공존) ``uv run`` 으로 solve.py /
verify.py 를 띄운다. 예전에는 두 앱이 각자 f-string 으로 플래그를 이어 붙여, 한쪽에만 플래그가
추가되면(예: --roll-step-deg, --no-dedup) 같은 설정인데 다른 결과가 났다. 여기서는 argv 리스트를
만들고, 셸 체인이 필요하면 ``shell_chain`` 으로 잇는다. numpy·cuRobo 를 import 하지 않는다.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

from common.robot import IK_RANDOM_SEED

SOLVE_SCRIPT = "scripts/core/glns/solve.py"
VERIFY_SCRIPT = "scripts/core/glns/verify.py"
CHECK_IK_SCRIPT = "scripts/core/trajectory/check_ik.py"


@dataclass(frozen=True)
class IkCandidateOptions:
    """IK 후보 생성 옵션 — Check-and-Save-IK 와 solve 가 **같은 값**을 넘겨야 저장 IK 가 재사용된다.

    None 인 항목은 플래그를 안 붙인다(스크립트 기본값). IK 배치 크기는 결과에 영향이 없고
    스크립트별 플래그명이 달라(--batch-size vs --ik-batch-size) 여기 없다 — 호출자가 붙인다.
    """

    roll_augment: bool = True
    roll_step_deg: Optional[float] = None
    tilt_augment: bool = True
    tilt_angles_deg: Sequence[float] = (5.0, 10.0)
    tilt_azimuths: int = 8
    dedup: Optional[bool] = None            # True → --dedup-rad(있으면), False → --no-dedup
    dedup_rad: Optional[float] = None
    num_seeds: int = 32
    ik_seed: int = IK_RANDOM_SEED
    base_ref: Optional[float] = None        # 지금 base 관절값 — 2π 표현 고정 (등호 형식, 음수 안전)
    front_reach_deg: Optional[float] = None

    def tokens(self) -> list[str]:
        toks: list[str] = []
        if self.roll_augment:
            toks.append("--roll-augment")
            if self.roll_step_deg is not None:
                toks += ["--roll-step-deg", str(float(self.roll_step_deg))]
        if self.tilt_augment:
            toks += ["--tilt-augment", "--tilt-angles-deg", *(str(float(a)) for a in self.tilt_angles_deg),
                     "--tilt-azimuths", str(max(1, int(self.tilt_azimuths)))]
        if self.dedup is False:
            toks.append("--no-dedup")
        elif self.dedup and self.dedup_rad is not None:
            toks += ["--dedup-rad", str(float(self.dedup_rad))]
        toks += ["--num-seeds", str(max(1, int(self.num_seeds))), "--ik-seed", str(int(self.ik_seed))]
        if self.base_ref is not None:
            toks.append(f"--base-ref={float(self.base_ref):.6f}")     # NB: 등호 — 음수를 옵션으로 오인하지 않게
        if self.front_reach_deg is not None:
            toks += ["--front-reach-deg", str(float(self.front_reach_deg))]
        return toks


def _uv(uv: Optional[str]) -> list[str]:
    return [uv or "uv", "run", "--no-sync"]


def solve_command(*, object_name: str, viewpoints_h5, scene: str, object_position, object_quat_wxyz,
                  hops: int, ik: IkCandidateOptions, ik_batch_size: int, max_candidates: int,
                  output_h5, ik_solutions=None, uv: Optional[str] = None) -> list[str]:
    """solve.py argv. 물체 pose 는 base_link 프레임(m, wxyz)."""
    argv = [*_uv(uv), SOLVE_SCRIPT,
            "--object", str(object_name), "--viewpoints", str(viewpoints_h5), "--scene", str(scene),
            "--object-position", *(f"{float(v):.6f}" for v in object_position),
            "--object-quat", *(f"{float(v):.6f}" for v in object_quat_wxyz),
            "--delaunay-expand-hops", str(max(1, int(hops))),
            *ik.tokens(),
            "--ik-batch-size", str(max(1, int(ik_batch_size))),
            "--max-candidates-per-viewpoint", str(max(1, int(max_candidates))),
            "--output", str(output_h5)]
    if ik_solutions:
        argv += ["--ik-solutions", str(ik_solutions)]
    return argv


def verify_command(*, result_h5, output_dir, spacing: float, tag: Optional[str] = None,
                   timing_args: Iterable[str] = (), require_full_coverage: bool = True,
                   home_bracket: bool = False, uv: Optional[str] = None) -> list[str]:
    """verify.py argv — --join 으로 성분을 한 궤적으로. 속도(timing)는 verify 가 CSV 에 굽는다."""
    argv = [*_uv(uv), VERIFY_SCRIPT, "--result", str(result_h5), "--join",
            "--spacing", str(float(spacing)), "--output-dir", str(output_dir)]
    if require_full_coverage:
        argv.append("--require-full-coverage")
    if not home_bracket:
        argv.append("--no-home-bracket")
    if tag:
        argv += ["--tag", str(tag)]
    argv += list(timing_args)
    return argv


def check_ik_command(*, object_name: str, viewpoints_h5, scene: str, object_position, object_quat_wxyz,
                     ik: IkCandidateOptions, batch_size: int, output_h5,
                     num_viewpoints: Optional[int] = None, uv: Optional[str] = None) -> list[str]:
    """check_ik.py argv — solve 와 같은 IK 후보 옵션으로 도달성만 확인·저장."""
    argv = [*_uv(uv), CHECK_IK_SCRIPT,
            "--object", str(object_name), "--viewpoints", str(viewpoints_h5), "--output", str(output_h5)]
    if num_viewpoints is not None:
        argv += ["--num-viewpoints", str(int(num_viewpoints))]
    argv += [*ik.tokens(), "--batch-size", str(max(1, int(batch_size))), "--scene", str(scene),
             "--object-position", *(f"{float(v):.6f}" for v in object_position),
             "--object-quat", *(f"{float(v):.6f}" for v in object_quat_wxyz)]
    return argv


def shell_chain(*argvs: Sequence[str]) -> str:
    """argv 들을 ``&&`` 로 이은 한 줄 — ``bash -c`` 에 넘긴다(앞이 실패하면 뒤를 안 돈다)."""
    return " && ".join(shlex.join(str(a) for a in argv) for argv in argvs)


def project_relative(path, project_root: Path) -> Path:
    """로그에 찍을 때 리포 기준 경로로."""
    path = Path(path)
    return path.relative_to(project_root) if path.is_relative_to(project_root) else path
