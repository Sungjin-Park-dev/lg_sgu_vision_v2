#!/usr/bin/env python3
"""Isaac Pipeline 스모크 — 앱과 같은 프로세스에서 PipelineWindow 를 만들고 패널 핸들러를 코드로 누른다.

isaac_pipeline.py 는 자동 테스트가 없고 UI 로그(_append_log)가 omni.ui 모델에만 쌓여 바깥에서는 오류가 안
보인다. 이 스크립트는 main() 과 같은 순서로 씬·고스트·창을 만든 뒤 패널 핸들러를 차례로 부르고, 단계마다 새
로그 줄을 stdout 으로 뽑는다. 서브프로세스(check_ik·plan_move·--full 이면 GLNS solve+verify)는 runner 가
끝날 때까지 sim 을 돌리며 기다린다. 산출물은 앱과 같은 자리(data/sample/ik, trajectory/74)에 스탬프 이름으로
남는다 — 끝나면 지워도 된다. 종료코드 = 실패한 단계 수.

사용 (Isaac 디스플레이 필요 — 컨테이너/Wayland 호스트는 docs/guides/troubleshooting.md):
    DISPLAY=:0 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 \
      uv run --no-sync scripts/checks/check_isaac_pipeline.py [--scan] [--full]
"""
import sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from apps import isaac_pipeline as ip
from common import config as cfg, scene_config
urctl = ip.urctl

FULL = "--full" in sys.argv
SCAN = "--scan" in sys.argv      # Scan Object 전체(계획→촬영→복원, 수 분) — data/sample/scan/smoke 에 남는다
args = ip.parse_args(["--object", "sample", "--mode", "sim", "--pipeline-mode", "inspection"])
scene_config.apply_cli(args, cfg)
simulation_app = urctl.start_sim(headless=False)
from isaacsim.core.api import SimulationContext
sim = SimulationContext(stage_units_in_meters=1.0)
urctl.load_workcell(args.usd_path); simulation_app.update()
urctl.load_target_object(args.object); simulation_app.update()
art = urctl.find_articulation_root(); simulation_app.update()
cam = urctl.setup_inspection_camera(); simulation_app.update()
real_graph = urctl.build_real_robot_graph(art, cam); simulation_app.update()
sim_graph = urctl.build_sim_robot_graph(art); simulation_app.update()
base_link, chain = ip.spawn_preview_ghost(usd_path=args.usd_path.parent / ip.GHOST_USD_NAME, ghost_root=ip.GHOST_ROOT_PATH,
                                          position=np.zeros(3), joint_order=ip.JOINT_NAMES, log=print)
simulation_app.update()
urctl.setup_inspection_camera(root_path=ip.GHOST_ROOT_PATH, camera_name="InspectionCameraPreview"); simulation_app.update()
try:
        w = ip.PipelineWindow(ghost_root_prim=ip.GHOST_ROOT_PATH, base_link_path=base_link, chain=chain, real_graph_path=real_graph,
                          default_object="sample", initial_mode="sim", sim_graph_path=sim_graph, initial_pipeline_mode="inspection",
                          articulation_root=art, scene=cfg.ACTIVE_SCENE)
except Exception as exc:   # Isaac 은 예외가 나도 exit 0 — 여기서 분명히 찍는다
    traceback.print_exc(); print(f"[smoke] DONE — failures: ['FATAL window build: {type(exc).__name__}: {exc}']", flush=True)
    simulation_app.close(); sys.exit(1)
try:
    sim.initialize_physics(); sim.play()
    w.apply_mode("sim"); w.apply_pipeline_mode("inspection")
    sim.step(render=False)
    urctl.set_start_pose(art, ip.JOINT_NAMES, cfg.ROBOT_START_STATE)
except Exception as exc:   # 모드 적용·시작 자세도 창 생성의 일부다
    traceback.print_exc(); print(f"[smoke] DONE — failures: ['FATAL init: {type(exc).__name__}: {exc}']", flush=True)
    simulation_app.close(); sys.exit(1)
print("[smoke] window built; start pose set", flush=True)

fails = []
def steps(n=3):
    for _ in range(n):
        w.pump(1/60); sim.step(render=True)
def flush_log(tag, start):
    for line in w.log_lines[start:]:
        print(f"    [{tag}] {line}", flush=True)
    return len(w.log_lines)
def run(name, fn, settle=3):
    start = len(w.log_lines)
    print(f"[smoke] ▶ {name}", flush=True)
    try:
        r = fn(); steps(settle); flush_log(name, start)
        print(f"[smoke] ✓ {name} → {r!r}"[:200], flush=True)
    except Exception as exc:
        steps(1); flush_log(name, start)
        print(f"[smoke] ✗ {name}: {type(exc).__name__}: {exc}", flush=True); traceback.print_exc(); fails.append(name)
def wait_runners(name, timeout):
    runners = [w.ik.runner, w.gen_runner, w.pub_runner, w.scan.runner, w.ctrl_runner]
    t0 = time.time(); start = len(w.log_lines)
    while any(r.running for r in runners) and time.time() - t0 < timeout:
        steps(1)
        if len(w.log_lines) > start: start = flush_log(name, start)
    steps(3); flush_log(name, start)
    if any(r.running for r in runners):
        print(f"[smoke] ✗ {name}: still running after {timeout}s", flush=True); fails.append(name + ":timeout")
        for r in runners: r.terminate()
    else:
        print(f"[smoke] runners idle after {time.time()-t0:.0f}s", flush=True)

h5 = ROOT / "data/sample/viewpoint/74/viewpoints_delaunay+agglomerative.h5"
csv = ROOT / "data/sample/trajectory/74/trajectory.csv"
run("object.on_load", w.object.on_load)
run("object.on_read_pose", w.object.on_read_pose)
def _pose_rows_check():
    # 토글은 패널이 자기 행 목록(pose_rows/marker_pose_rows)을 들고 있어야 뭔가를 숨긴다 — 비어 있으면 조용히 아무 일도 안 한다
    w.fields["marker_pose_rows"].set_value(True); w.object._toggle_marker_pose_rows()
    n = (len(w.object.pose_rows), len(w.object.marker_pose_rows))
    w.fields["marker_pose_rows"].set_value(False); w.object._toggle_marker_pose_rows()
    assert n[0] == 2 and n[1] >= 1, f"pose rows not registered on the panel: {n}"
    return n
run("object pose-row toggle", _pose_rows_check)
def _speed_check():
    w.fields["scan_factor"].set_value(1.5); w.speed._on_changed("scan", "scan_factor")
    args = w.speed.cli_args()
    w.fields["scan_factor"].set_value(1.0); w.speed._on_changed("scan", "scan_factor")   # 이후 Generate 의 timing 은 기본값으로
    assert "--ee-speed-mm-s" in args, args
    return args
run("speed._on_changed(scan)", _speed_check)
run("move.on_log_joints", w.move.on_log_joints)
w.h5_path_model.set_value(str(h5))
run("object.on_show_viewpoints", w.object.on_show_viewpoints)
run("camera.on_toggle_fov(preview)", lambda: w.camera.on_toggle_fov("preview"))
run("camera.on_toggle_range(preview)", lambda: w.camera.on_toggle_range("preview"))
run("camera.on_show_collision_spheres", w.camera.on_show_collision_spheres)
run("camera.on_clear_collision_spheres", w.camera.on_clear_collision_spheres)
run("scan.on_roi_at_placement", w.scan.on_roi_at_placement)
run("scan.on_update_roi", w.scan.on_update_roi)
run("scan.on_hide_roi", w.scan.on_hide_roi)
run("object.on_show_marker", w.object.on_show_marker)
run("object.on_hide_marker", w.object.on_hide_marker)
w.csv_path_model.set_value(str(csv))
run("preview.on_load", w.preview.on_load)
run("preview.on_play", w.preview.on_play, settle=60)
run("preview.on_stop", w.preview.on_stop)
w.tilt.base_csv_model.set_value(str(csv))
run("tilt.on_toggle_fan", w.tilt.on_toggle_fan)
run("tilt.on_highlight", w.tilt.on_highlight)
run("tilt.on_clear_fan", w.tilt.on_clear_fan)
run("ik.on_check", w.ik.on_check)
wait_runners("check_ik", 600)
run("move.on_plan(approach)", lambda: w.move.on_plan("approach"))
wait_runners("plan_move", 600)
if SCAN:
    w.fields["scan_name"].set_value("smoke")
    run("scan.on_scan", w.scan.on_scan)
    t0 = time.time(); start = len(w.log_lines)
    while w.scan.running and time.time() - t0 < 900:
        steps(1)
        if len(w.log_lines) > start: start = flush_log("scan", start)
    steps(3); flush_log("scan", start)
    if w.scan.running:
        print("[smoke] ✗ scan: still running after 900s", flush=True); fails.append("scan:timeout"); w.scan.on_cancel()
    else:
        print(f"[smoke] scan finished in {time.time()-t0:.0f}s — status: {w.scan.status_label.text}", flush=True)
        if not (ROOT / "data/sample/scan/smoke/recon.ply").exists():
            print("[smoke] ✗ scan: recon.ply missing", flush=True); fails.append("scan:no-recon")
    run("scan.on_show_result", w.scan.on_show_result)
    run("scan.on_hide_result", w.scan.on_hide_result)
if FULL:
    run("generate.on_generate (GLNS solve+verify)", w.generate.on_generate)
    wait_runners("generate", 1500)
    # Tilt 생성(tilt_motion.py 서브프로세스) — 기준 궤적은 방금 생성된 스캔 CSV(Generate 가 base_csv_model 을 채운다)
    run("tilt.on_generate (tilt_motion)", w.tilt.on_generate)
    wait_runners("tilt", 900)
print(f"[smoke] DONE — failures: {fails}", flush=True)
try:
    sim.stop(); simulation_app.close()
except Exception:
    pass
sys.exit(len(fails))
