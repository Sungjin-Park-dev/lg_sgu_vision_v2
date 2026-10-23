"""Isaac Pipeline 의 GUI 계층(omni.ui). apps/isaac_pipeline.py 만 import 한다.

  constants.py  prim 경로·스코프 이름·색·허용오차 — 창과 패널이 같은 이름을 쓴다
  panels/       PipelineWindow 에서 떼어낸 패널. 프로토콜: __init__(window) · build() · pump()
                패널은 창(window)을 통해 공유 상태(현재 물체·씬·러너·잠금·로그)를 본다

cuRobo·torch·viser 를 import 하지 않는다 — Isaac 번들 파이썬에서 돈다.
"""
