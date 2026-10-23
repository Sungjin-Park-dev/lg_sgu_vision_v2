"""Scene 패널 — 셀을 실측에 맞출 때 쓰는 도구: 뷰포트에서 고른 prim 을 씬 YAML 조각으로 로그에 찍는다.

기즈모로 옮기기만 하면 계획에 반영되지 않는다(스테이지는 플래너의 진실원이 아니다) — 찍힌 조각을
workcell/scenes/{name}.yaml 에 붙여 넣는다. 기본 접힘.
"""

from __future__ import annotations

import numpy as np

from common import scene_config
from core.isaac import scene as urctl
from ui.isaac.constants import (
    GHOST_ROOT_PATH, _SCENE_PRIM_NAME_RE,
)


class ScenePanel:
    def __init__(self, window):
        self.w = window

    def build(self):
        """활성 셀(씬) 표시 + 뷰포트에서 잰 치수를 씬 YAML 조각으로 뽑는 보조 도구.

        일상 워크플로가 아니다 — 씬을 실측에 맞출 때만 쓴다. 그래서 워크플로 패널들 뒤,
        로그 바로 위에 **기본 접힘**으로 둔다.

        기즈모로 옮긴 결과는 YAML 에 적어야 계획에 반영된다(스테이지는 플래너의 진실원이
        아니다). 이 버튼은 그 숫자를 robot frame 으로 변환해 붙여넣기 좋게 찍어줄 뿐,
        파일은 쓰지 않는다.
        """
        ui = self.w._ui
        frame = ui.CollapsableFrame("Scene (obstacles)", height=0, collapsed=True)
        self.w._inspection_frames.append(frame)
        with frame:
            with ui.VStack(spacing=4):
                with ui.HStack(height=22, spacing=6):
                    ui.Label("Active scene", width=110)
                    ui.Label(f"{self.w._scene}  (workcell/scenes/{self.w._scene}.yaml)")
                with ui.HStack(height=28, spacing=6):
                    self.w._lock(ui.Button("Log Selected Prim as YAML",
                                         clicked_fn=self.on_log_selected_prim_yaml))

    def on_log_selected_prim_yaml(self):
        """뷰포트에서 고른 prim 의 pose/치수를 씬 YAML 조각으로 로그에 찍는다(파일은 안 쓴다).

        파일을 쓰지 않는 이유: 씬 YAML 은 손으로 쓴 근거 주석을 달고 있어서 writer 가 그걸
        날린다. 실측값은 사람이 보고 넣는 게 맞다.
        """
        import omni.usd
        from pxr import Gf, Usd, UsdGeom

        try:
            selection = omni.usd.get_context().get_selection()
            paths = list(selection.get_selected_prim_paths())
        except Exception as exc:      # Kit 버전마다 selection API 가 다르다 — 죽지 않고 안내만
            self.w._append_log(f"[scene] selection API unavailable ({exc}) - check the Stage tree")
            return
        if not paths:
            self.w._append_log("[scene] select a prim in the viewport or Stage tree first.")
            return

        stage = omni.usd.get_context().get_stage()
        # BBoxCache 는 참조된 USD(테이블 등) 같은 임의 prim 에도 동작한다. Xformable 의
        # 행렬에서 ExtractRotationQuat 를 쓰면 스케일이 섞인 행렬에서 회전이 오염되므로
        # 쓰지 않는다 — 여기서는 bbox 행렬의 basis 행을 정규화해 회전과 크기를 분리한다.
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                  [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                                  useExtentsHint=True)
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                self.w._append_log(f"[scene] {path}: not a valid prim")
                continue
            bound = cache.ComputeWorldBound(prim)
            rng = bound.GetRange()
            if rng.IsEmpty():
                self.w._append_log(f"[scene] {path}: no bbox (Xform-only prim?)")
                continue

            m = bound.GetMatrix()
            # bbox 행렬의 basis 행 노름 = 축별 스케일. 그걸 빼내야 (a) 치수가 실제 크기가 되고
            # (b) 남은 정규직교 행렬에서 회전을 깨끗하게 뽑을 수 있다.
            basis = [np.array([m[r][0], m[r][1], m[r][2]], dtype=float) for r in range(3)]
            scales = [float(np.linalg.norm(b)) or 1.0 for b in basis]
            dims = [float(s) * k for s, k in zip(rng.GetSize(), scales)]
            center_world = m.Transform(rng.GetMidpoint())
            position = [float(v) for v in center_world]   # world == base_link

            rot = Gf.Matrix4d()
            for r, (b, s) in enumerate(zip(basis, scales)):
                rot.SetRow3(r, Gf.Vec3d(*(b / s)))
            quat = rot.ExtractRotationQuat().GetNormalized()
            rotation = [float(quat.GetReal()), *(float(v) for v in quat.GetImaginary())]

            name = _SCENE_PRIM_NAME_RE.sub("_", prim.GetName()).strip("_").lower() or "obstacle"
            snippet = scene_config.obstacle_yaml_snippet(name, position, dims, rotation)
            if np.any(np.asarray(dims) <= 0.0):
                self.w._append_log(f"[scene] {path}: zero-sized - prim may have no geometry")
            if urctl._is_under_root(str(path), urctl.STAGE_PATH) or \
                    urctl._is_under_root(str(path), GHOST_ROOT_PATH):
                self.w._append_log(f"[scene] note: {path} is part of the robot, not an obstacle")
            self.w._append_log(
                f"[scene] {path} -> paste into obstacles: in workcell/scenes/{self.w._scene}.yaml\n"
                f"{snippet}")
