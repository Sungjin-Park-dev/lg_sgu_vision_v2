"""ViserApp — 스튜디오 공용 바닥: 서버·테마·바닥 격자·메인 루프.

세 스튜디오가 각자 적던 ``viser.ViserServer(...)`` + ``configure_theme`` + ``set_up_direction`` +
``add_grid`` + ``while True: sleep`` 을 한 곳에 둔다. 앱은 ``server`` 를 받아 GUI 를 올리고,
``run(tick)`` 으로 루프를 돈다 — tick 이 있으면(재생·서브프로세스 pump) 그 주기로, 없으면 쉰다.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

import viser


class ViserApp:
    def __init__(self, host: str, port: int, *, control_width: str = "medium",
                 dark_mode: bool = True, up: str = "+z",
                 grid: Optional[tuple[float, float, float, float]] = (2.0, 2.0, 0.1, 0.5)):
        """``grid`` = (width, height, cell_size, section_size) m. None 이면 격자를 안 깐다."""
        self.port = port
        self.server = viser.ViserServer(host=host, port=port)
        self.server.gui.configure_theme(
            control_layout="collapsible", control_width=control_width, dark_mode=dark_mode)
        self.server.scene.set_up_direction(up)
        if grid is not None:
            width, height, cell, section = grid
            self.server.scene.add_grid("/grid", width=width, height=height, plane="xy",
                                       cell_size=cell, section_size=section)

    def run(self, tick: Optional[Callable[[float], None]] = None, period: float = 0.5) -> int:
        """Ctrl+C 까지 돈다. ``tick(dt)`` 가 있으면 매 period 마다 부른다(dt = 실제 경과)."""
        last = time.perf_counter()
        try:
            while True:
                if tick is not None:
                    now = time.perf_counter()
                    tick(now - last)
                    last = now
                time.sleep(period)
        except KeyboardInterrupt:
            self.server.stop()
            return 0
