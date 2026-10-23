"""Viewpoint Studio 런처 — 이 앱의 입력(viewpoint h5)을 만드는 브라우저 앱을 서브프로세스로 띄운다.

Inspection 잠금에 넣지 않는다: 스테이지도 러너도 공유하지 않는 별개 프로그램이라 생성이 도는 중이든
MoveIt 모드든 막을 이유가 없다. 브라우저는 열어 주지 않는다(컨테이너에 브라우저가 없다) — 서버만 띄우고
주소를 로그와 상태 줄에 찍는다. 자기 프로세스 그룹으로 뜨므로 앱이 닫힐 때 main() 이 terminate 한다.
"""

from __future__ import annotations

from common.config import PROJECT_ROOT
from ui.runner import SubprocessRunner


class StudioPanel:
    def __init__(self, window):
        self.w = window
        self.runner = SubprocessRunner()
        self.status_label = None
        self.port = 8080
        self.btn_open = None

    def pump(self):
        self.runner.pump()

    def build(self):
        """Viewpoint Studio(브라우저 앱)를 여기서 띄운다 — 이 앱의 입력을 만드는 도구다.

        Inspection 잠금(_inspection_frames/_lock)에 넣지 않는다. 스테이지도 러너도 공유하지
        않는 **별개 프로그램**이라, 생성이 도는 중이든 MoveIt 모드든 막을 이유가 없다
        (Pipeline/Run Mode 콤보를 잠금 목록에 넣지 않는 것과 같은 이유다).

        브라우저는 열어 주지 않는다 — 컨테이너에 브라우저가 없다. 서버만 띄우고 주소를
        로그와 상태 줄에 찍는다. 컨테이너가 host 네트워크라 호스트에서 그대로 열린다.
        """
        ui = self.w._ui
        with ui.CollapsableFrame("Viewpoint Studio", height=0, collapsed=False):
            with ui.VStack(spacing=4):
                ui.Label(
                    "Creates the viewpoints .h5 this pipeline consumes. Opens a web app - "
                    "start it here, then open the address below in your browser.",
                    height=30, word_wrap=True)
                with ui.HStack(height=28, spacing=6):
                    ui.Label("port", width=40)
                    port_field = ui.IntField(width=70)
                    port_field.model.set_value(self.port)
                    self.w._fields["studio_port"] = port_field.model
                    self.btn_open = ui.Button(
                        "Open Viewpoint Studio", clicked_fn=self.on_open)
                    ui.Button("Stop", width=70, clicked_fn=self.on_stop)
                self.status_label = ui.Label("", height=20)
                self.sync_status()

    def url(self) -> str:
        return f"http://localhost:{max(1, int(self.w._get_field('studio_port', int)))}"

    def sync_status(self):
        """상태 줄 한 줄 — 지금 도는가, 돌면 어디로 접속하는가."""
        if self.status_label is None:
            return
        if self.runner.running:
            self.status_label.text = f"running - open {self.url()}"
            self.status_label.style = {"color": 0xFF33CC33}
        else:
            self.status_label.text = "not running"
            self.status_label.style = self.w._DIM_WIDGET_STYLE

    def on_open(self):
        """Studio 를 띄운다. 이미 돌고 있으면 주소만 다시 알려준다(죽이지 않는다)."""
        if self.runner.running:
            self.w._append_log(
                f"[studio] already running - open {self.url()} in your browser.")
            self.sync_status()
            return
        port = max(1, int(self.w._get_field("studio_port", int)))
        # 지금 물체·씬으로 연다 — Studio 의 Scan 패널이 이 앱에서 찍은 스캔을 바로 보이게.
        shell = (f"{self.w._uv} run scripts/apps/viewpoint_studio.py --port {port}"
                 f" --scene {self.w._scene!r}"
                 + (f" --object {self.w._current_object!r}" if self.w._current_object else ""))

        def on_exit(rc: int):
            self.w._append_log(
                "[studio] stopped." if self.runner.cancelled
                else f"[studio] exited with code {rc}."
                     + ("  (port already in use? try another port.)" if rc != 0 else ""))
            self.sync_status()

        self.w._append_log(f"[studio] $ {shell}")
        self.runner.start(["bash", "-c", shell], cwd=PROJECT_ROOT,
                                  on_line=self.w._append_log, on_exit=on_exit)
        self.w._append_log(
            f"[studio] starting - it takes a few seconds, then open "
            f"http://localhost:{port} in your browser.")
        self.sync_status()

    def on_stop(self):
        if not self.runner.running:
            self.w._append_log("[studio] not running.")
            return
        self.runner.terminate()
        self.w._append_log("[studio] stopping...")
        self.sync_status()
