# lg_sgu_vision_v2

UR20 로봇의 비전 검사 지점과 충돌 회피 궤적을 만들고, 시뮬레이션 또는 로봇에서 실행하는 도구다.

## 주요 기능

| 기능 | 실행 파일 |
|---|---|
| 뷰포인트 생성·수정 | `scripts/apps/viewpoint_studio.py` |
| IK 확인 및 DP·GLNS 궤적 생성 | `scripts/apps/trajectory_studio.py` |
| Isaac Sim 미리보기와 로봇 실행 | `scripts/apps/isaac_pipeline.py` |
| PiPER + D405 수동 촬영·CAD-less 복원 | `scripts/apps/reconstruction_studio.py` |

전체 설치 방법, 기능별 작업 순서와 기술 참고자료는 [문서 홈](docs/README.md)에서 찾을 수 있다.
