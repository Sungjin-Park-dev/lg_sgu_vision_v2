# 사용자 문서

하고 싶은 작업을 기준으로 문서를 선택한다. 일반 사용자는 `워크플로`만 순서대로 읽으면 된다.

## 시작하기

- [시작 가이드](getting-started.md): 컨테이너 환경 준비, 앱 선택, 첫 실행

## 워크플로

| 목표 | 문서 | 사용하는 앱 |
|---|---|---|
| 검사 지점 생성·수정 | [뷰포인트 만들기](workflows/create-viewpoints.md) | Viewpoint Studio |
| IK 확인·궤적 생성 | [궤적 계획하기](workflows/plan-trajectory.md) | Trajectory Studio |
| Isaac에서 배치·재생 | [시뮬레이션과 미리보기](workflows/simulate-and-preview.md) | Isaac Pipeline |
| URSim·MoveIt·로봇 실행 | [로봇에서 실행하기](workflows/execute-on-robot.md) | Isaac Pipeline, ROS2 |
| 현장에서 실기 시운전 | [현장 시운전](workflows/field-commissioning.md) | Isaac Pipeline, ROS2 |
| 실물 손목 카메라로 촬영·도면 없는 복원 | [PiPER 실제 스캔](workflows/piper-real-scan.md) | Reconstruction Studio, RealSense |

## 공통 가이드

- [환경 설정](guides/environment-setup.md)
- [새 물체 자산 준비](guides/prepare-object-assets.md)
- [Isaac 실행 모드 선택](guides/isaac-modes.md)
- [문제 해결](guides/troubleshooting.md)

## 기술 참고

- [구조와 데이터 흐름](reference/architecture.md)
- [주요 설정값](reference/configuration.md)
- [로봇·카메라 에셋 정의 지도](reference/robot-camera-assets.md) — URDF/USD/YAML 이 각각 무엇을 소유하는가
- [카메라 기하·용어 표준](reference/camera-geometry.md)
- [데이터 형식](reference/data-formats.md)
- [핵심 알고리즘](reference/algorithms.md)
- [내부 CLI](reference/internal-cli.md)
