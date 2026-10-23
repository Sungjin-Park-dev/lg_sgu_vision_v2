"""viser 스튜디오 팔레트 — 성분·프레임 구분색.

세 스튜디오가 각자 들고 있던 함수를 한 모듈에 모았다. 셋의 채도·명도 규칙이 달라 한 함수로
합치지 않았다(합치면 화면이 바뀐다). 전부 RGB 0–255.
"""

from __future__ import annotations

import colorsys

import numpy as np

GOLDEN = 0.618033988749895      # 황금비 hue 간격 → 인접 번호가 최대로 떨어진 색


def golden_colors(n: int) -> list[tuple[int, int, int]]:
    """n개의 서로 구분되는 색(채도·명도 변주 포함). 색 재사용이 없어 성분이 많아도 안 겹친다."""
    out: list[tuple[int, int, int]] = []
    for i in range(max(n, 1)):
        h = (i * GOLDEN) % 1.0
        s = 0.62 + 0.23 * (i % 3) / 2.0        # 채도 변주
        v = 0.98 - 0.18 * (i % 2)              # 명도 변주
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        out.append((int(r * 255), int(g * 255), int(b * 255)))
    return out


def golden_color(index: int, saturation: float = 0.65, value: float = 0.95) -> tuple[int, int, int]:
    """번호 하나 → 색 하나(황금비 hue, 채도·명도 고정). 성분 id 처럼 개수를 미리 모를 때."""
    r, g, b = colorsys.hsv_to_rgb((index * GOLDEN) % 1.0, saturation, value)
    return int(255 * r), int(255 * g), int(255 * b)


def evenly_spaced_colors(n: int) -> np.ndarray:
    """(n,3) uint8 — hue 를 균등 분할. 촬영 프레임처럼 순서가 있는 묶음에."""
    return np.array([[int(255 * c) for c in colorsys.hsv_to_rgb(i / max(n, 1), 0.75, 0.95)]
                     for i in range(n)], dtype=np.uint8)
