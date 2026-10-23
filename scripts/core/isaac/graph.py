"""Action Graph 게이트 — 그래프의 tick 을 켜고 끄고, 보류된 articulation 명령을 비운다.

(예전 apps/isaac_pipeline.py 의 블록을 옮긴 것.)
"""

from __future__ import annotations

from typing import Callable, Optional


class GraphTickSwitch:
    """그래프의 OnPlaybackTick 을 껐다 켜서 그래프가 관절을 쓰는 것을 막는다.

    /RealRobotGraph 와 /SimRobotGraph 에 하나씩 붙는다 — 둘 다 ArticulationController 를
    갖고 있어서 동시에 tick 하면 같은 관절을 두고 싸운다. 정확히 하나만 돌게 하는 게 이 스위치다.
    """

    def __init__(self, graph_path: str, log: Callable[[str], None]):
        self._graph_path = graph_path
        self._log = log
        self._mode: Optional[str] = None  # "node" | "evaluator" | None (no-op)

    def _probe(self) -> str:
        import omni.graph.core as og
        try:
            node = og.Controller.node(f"{self._graph_path}/OnPlaybackTick")
            if node is not None and hasattr(node, "set_disabled"):
                return "node"
        except Exception:
            pass
        try:
            attr = og.Controller.attribute(f"{self._graph_path}.evaluator:enabled")
            if attr is not None:
                return "evaluator"
        except Exception:
            pass
        return "noop"

    def set_node_disabled(self, node_name: str, disabled: bool):
        """그래프 안의 노드 하나만 끄고 켠다(OnPlaybackTick 이 아니라 예: ArticulationController).

        그래프는 tick 하되 관절에는 쓰지 않는 상태를 만들 때 쓴다 — 구독 큐에 쌓인 묵은
        명령을 흘려보내는 동안. 실패해도 죽지 않고 로그만 남긴다(best-effort).
        """
        import omni.graph.core as og
        try:
            node = og.Controller.node(f"{self._graph_path}/{node_name}")
            node.set_disabled(bool(disabled))
        except Exception as e:  # noqa: BLE001
            self._log(f"[graph] {node_name} disable={disabled} failed: {e}")

    def set_active(self, active: bool):
        """active=False → graph stops driving joints; active=True → resume."""
        if self._mode is None:
            self._mode = self._probe()
            self._log(f"[graph] disable mode = {self._mode}")
        if self._mode == "noop":
            return
        import omni.graph.core as og
        try:
            if self._mode == "node":
                node = og.Controller.node(f"{self._graph_path}/OnPlaybackTick")
                node.set_disabled(not active)
            elif self._mode == "evaluator":
                og.Controller.set(
                    og.Controller.attribute(f"{self._graph_path}.evaluator:enabled"),
                    bool(active),
                )
        except Exception as e:
            self._log(f"[graph] toggle failed: {e}")


# =============================================================================
# Omni UI window
# =============================================================================

def clear_artic_commands(*graph_paths: str) -> None:
    """Empty the ArticulationController command inputs of the given graphs.

    Used whenever a graph (re)starts driving the robot — on pipeline-mode switch
    and on Stop/Play — so a stale retained /isaac_joint_commands (or /joint_states)
    value is not re-applied, which would snap the robot instead of leaving it at
    its current/reset pose. Mirrors start_isaac_sim_ur20.py's clear behavior.
    """
    import omni.graph.core as og
    for gp in graph_paths:
        for attr in ("jointNames", "positionCommand"):
            try:
                og.Controller.set(
                    og.Controller.attribute(f"{gp}/ArticulationController.inputs:{attr}"),
                    [],
                )
            except Exception:  # noqa: BLE001 — best effort
                pass
