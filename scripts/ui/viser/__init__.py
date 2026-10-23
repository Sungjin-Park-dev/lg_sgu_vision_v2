"""viser 스튜디오 공용 조각 — 세 스튜디오(viewpoint·trajectory·reconstruction)가 같이 쓴다.

  colors.py     팔레트 (성분·프레임 구분색)
  robot_viz.py  RobotViz — cuRobo 충돌 STL 을 yourdfpy FK 로 구동해 viser 에 그리는 로봇
  panels/       스튜디오 안의 패널 모듈. 프로토콜: __init__(app) · build_gui(g) · set_enabled(bool)
                · on_object_change(obj) (+ 필요하면 on_viewpoints_changed / draw / tick)

여기서는 아무것도 import 하지 않는다 — 패널마다 의존(cuRobo·Open3D)이 다르다.
"""
