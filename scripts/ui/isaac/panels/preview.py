"""Preview 패널 — 고스트 로봇(물리 없음)으로 CSV 궤적을 재생한다. 실제 로봇·ROS 는 건드리지 않는다.

재생 엔진은 창의 _preview(core.isaac.preview.PreviewPlayer) — Generate·Tilt·Move 가 결과를 거기 자동
로드하고 이 패널의 update_slider_bounds()/refresh_status() 로 바를 맞춘다. CSV 칸(_csv_path_model)은
Execute 패널과 공유한다(같은 파일이 "지금 재생·실행할 것").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np



class PreviewPanel:
    def __init__(self, window):
        self.w = window
        self.slider_model = None
        self.slider = None
        self._updating_slider = False
        self.status_label = None

    def build(self):
        ui = self.w._ui
        frame = ui.CollapsableFrame("Preview in Simulation", height=0)
        self.w._inspection_frames.append(frame)
        with frame:
            with ui.VStack(spacing=4):
                # ui.Label("Ghost playback inside Isaac — visual only, never touches the real "
                #          "robot or ROS. Available in both sim and real mode.",
                #          height=28, word_wrap=True)
                with ui.HStack(height=22, spacing=6):
                    ui.Label("CSV path", width=80)
                    self.w._lock(ui.StringField(model=self.w._csv_path_model))
                    self.w._lock(ui.Button("Browse...", width=80, clicked_fn=self.on_browse_csv))
                with ui.HStack(height=28, spacing=6):
                    self.w._lock(ui.Button("Load & Preview", clicked_fn=self.on_load))
                    self.w._lock(ui.Button("Play", clicked_fn=self.on_play))
                    self.w._lock(ui.Button("Pause", clicked_fn=self.on_pause))
                    self.w._lock(ui.Button("Stop", clicked_fn=self.on_stop))
                with ui.HStack(height=28, spacing=6):
                    self.w._lock_view_only(ui.Button(
                        "Show Collision Spheres", clicked_fn=self.w.camera.on_show_collision_spheres))
                    self.w._lock_view_only(ui.Button(
                        "Clear Collision Spheres", clicked_fn=self.w.camera.on_clear_collision_spheres))
                # 고스트(InspectionCameraPreview) 시각화. 스펙 값 자체는 위
                # "Load Object & Viewpoints" 에서 두 카메라가 공유한다.
                self.w.camera.build_view_ui("preview")
                with ui.HStack(height=22, spacing=6):
                    ui.Label("t", width=20)
                    self.slider_model = ui.SimpleFloatModel(0.0)
                    self.slider = self.w._lock(ui.FloatSlider(self.slider_model, min=0.0, max=1.0))
                    self.slider.model.add_value_changed_fn(self._on_slider)
                self.status_label = ui.Label("t=0.00s / 0.00s  (nothing loaded)")

    def on_browse_csv(self):
        """Open Omni file picker pre-rooted at data/{object}/trajectory/."""
        start_dir = self.w._start_dir_for(self.w._csv_path_model, "trajectory")
        self.w._open_file_picker("Select trajectory CSV", self.w._csv_path_model,
                               "CSV (*.csv)", ".csv", start_dir)

    def on_load(self):
        csv = self.w._csv_path_model.get_value_as_string().strip()
        if not csv:
            self.w._append_log("[preview] CSV path is empty")
            return
        if not Path(csv).exists():
            self.w._append_log(f"[preview] CSV not found: {csv}")
            return
        if self.w._preview.load(csv):
            self.update_slider_bounds()
            self.refresh_status()

    def on_play(self):
        if not self.w._preview.loaded:
            self.w._append_log("[preview] load a CSV first")
            return
        self.w._preview.play()

    def on_pause(self):
        self.w._preview.pause()

    def on_stop(self):
        self.w._preview.stop()
        self._set_slider_value(0.0)
        self.refresh_status()

    def _on_slider(self, model):
        if self._updating_slider:
            return
        if not self.w._preview.loaded:
            return
        self.w._preview.seek(model.get_value_as_float())
        self.refresh_status()

    def update_slider_bounds(self):
        if self.slider_model is None:
            return
        duration = max(float(self.w._preview.state.duration), 1e-6)
        if self.slider is not None:
            self.slider.min = 0.0
            self.slider.max = duration
        self._set_slider_value(0.0)

    def _set_slider_value(self, value: float):
        if self.slider_model is None:
            return
        self._updating_slider = True
        try:
            self.slider_model.set_value(float(value))
        finally:
            self._updating_slider = False

    def refresh_status(self):
        """재생 위치 + **지금 고스트가 들고 있는 파일 이름**.

        파일명을 적는 이유: 이 바는 위 "CSV path" 칸을 재생하는 게 보통이지만, Plan to
        Start / Plan to HOME 을 누르면 그 칸을 그대로 둔 채(Execute Scan 이 계속 스캔을
        가리켜야 한다) 이동 계획이 올라온다. 그 어긋남을 숨기지 않고 여기에 적는다 —
        Load & Preview 로 스캔을 다시 올리면 이름도 따라 바뀌므로 항상 사실이다.
        """
        if self.status_label is None:
            return
        s = self.w._preview.state
        if not self.w._preview.loaded:
            self.status_label.text = "t=0.00s / 0.00s  (nothing loaded)"
            return
        # Find the nearest waypoint index for display.
        i = int(np.searchsorted(s.times - s.times[0], s.t))
        i = max(0, min(i, len(s.times) - 1))
        name = Path(s.source).name if s.source else "?"
        self.status_label.text = (
            f"t={s.t:.2f}s / {s.duration:.2f}s  (wp {i}/{len(s.times)-1})"
            f"  playing: {name}"
        )

    def step(self, dt: float):
        """Called from the simulation loop each frame."""
        if self.w._preview.state.playing:
            self.w._preview.step(dt)
            if self.slider_model is not None:
                self._set_slider_value(self.w._preview.state.t)
            self.refresh_status()

    # ------------------------------------------------------------------
    # Execute panel callbacks
    # ------------------------------------------------------------------
