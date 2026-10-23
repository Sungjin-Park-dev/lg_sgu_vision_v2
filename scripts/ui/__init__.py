"""GUI 계층 — 앱(apps/)만 import 한다. 엔진(core/)·설정(common/)에는 의존하되 역방향은 없다.

  runner.py   SubprocessRunner — viser 스튜디오와 Isaac 앱이 같이 쓰는 백그라운드 서브프로세스
  viser/      viser 스튜디오 공용 조각과 패널
  isaac/      Isaac Pipeline 창·패널 (omni.ui)

여기서는 아무것도 import 하지 않는다 — ui.viser 는 viser 를, ui.isaac 은 omni 를 끌어오므로
한쪽 런타임에서 다른 쪽을 import 하면 안 된다.
"""
