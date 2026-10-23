"""백그라운드 서브프로세스 — stdout 을 큐로 모아 UI 스레드가 매 프레임 pump() 로 비운다.

viser 스튜디오(trajectory_studio)와 Isaac 앱(isaac_pipeline)이 같은 구현을 쓴다. 예전에는
Isaac 쪽(cancel·세대 번호·stdin 지원)과 trajectory_studio 쪽(축소판)이 따로 있었다.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from queue import Empty, Queue
from typing import Callable, Optional


class SubprocessRunner:
    """Run a subprocess in the background and forward stdout lines to a queue.

    The Kit UI loop polls `pump()` each frame to drain the queue and call the
    line callback. Stderr is merged into stdout to preserve ordering.
    """

    # Cancel 은 프로세스 그룹에 SIGTERM 을 보낸다. 이만큼 지나도 안 죽으면 SIGKILL.
    KILL_GRACE_S = 3.0

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._queue: Queue = Queue()
        self._reader: Optional[threading.Thread] = None
        self._on_line: Optional[Callable[[str], None]] = None
        self._on_exit: Optional[Callable[[int], None]] = None
        self._done = True
        # Bumped on every start(). Queue items carry the generation that produced
        # them; pump() drops items from a superseded process so a stale __exit__
        # can't flip _done for a newly started one.
        self._gen = 0
        self._term_at: Optional[float] = None
        self._cancelled = False

    @property
    def running(self) -> bool:
        return not self._done

    @property
    def cancelled(self) -> bool:
        """마지막 실행이 사용자 Cancel 로 끝났는가 — 실패와 구분해 로그를 정직하게 쓰려고."""
        return self._cancelled

    def start(self, cmd, cwd, on_line, on_exit, stdin: bool = False):
        # Supersede any in-flight process instead of raising. A prior
        # fire-and-forget run (e.g. a quick `ros2 param set`) may not have been
        # drained by pump() yet — this happens at startup where apply_mode and
        # apply_pipeline_mode both set the relay before the UI loop pumps.
        if self.running:
            self.terminate()

        env = os.environ.copy()
        # Kit's PYTHONHOME/PATH leaks into children and confuses `uv run`.
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        env["PYTHONUNBUFFERED"] = "1"

        self._gen += 1
        gen = self._gen
        self._on_line = on_line
        self._on_exit = on_exit
        self._done = False
        self._term_at = None
        self._cancelled = False
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), env=env,
            stdin=(subprocess.PIPE if stdin else None),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=1, universal_newlines=True,
            # 자기 프로세스 그룹으로 띄운다 — Cancel 이 bash 뿐 아니라 그 자손(uv → python)
            # 까지 한 번에 잡아야 한다. `A && B` 셸은 bash 가 exec 하지 않으므로 bash 만
            # 죽이면 A 가 GPU 를 문 채 살아남고, stdout 파이프도 안 닫혀 reader 스레드가
            # 끝나지 않는다 → __exit__ 이 오지 않아 UI 가 영원히 잠긴다(실측 확인).
            start_new_session=True,
        )
        self._proc = proc
        self._reader = threading.Thread(
            target=self._read_loop, args=(gen, proc), daemon=True)
        self._reader.start()

    def write_line(self, text: str) -> bool:
        """stdin 으로 한 줄(개행 포함). 파이프가 없거나 끊겼으면 False — 호출자가 다시 띄운다."""
        proc = self._proc
        if proc is None or proc.stdin is None or not self.running:
            return False
        try:
            proc.stdin.write(text + "\n")
            proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def _read_loop(self, gen, proc):
        try:
            for line in iter(proc.stdout.readline, ""):
                self._queue.put((gen, line.rstrip("\n")))
        finally:
            proc.stdout.close()
            rc = proc.wait()
            self._queue.put((gen, "__exit__", rc))

    def _signal_group(self, sig):
        """프로세스 그룹 전체에 시그널. 그룹이 없으면(경합) 프로세스 하나라도 잡는다."""
        if self._proc is None:
            return
        try:
            os.killpg(os.getpgid(self._proc.pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                self._proc.send_signal(sig)
            except Exception:  # noqa: BLE001 — 이미 죽었으면 할 일 없음
                pass

    def terminate(self):
        """Cancel — 첫 호출은 그룹에 SIGTERM(정리 기회), 두 번째 호출은 즉시 SIGKILL."""
        if not self.running or self._proc is None:
            return
        self._cancelled = True
        if self._term_at is None:
            self._term_at = time.time()
            self._signal_group(signal.SIGTERM)
        else:
            self._term_at = None
            self._signal_group(signal.SIGKILL)

    def pump(self):
        """Drain the queue, call on_line / on_exit on the UI thread."""
        # SIGTERM 을 못 받는 자손(CUDA 커널 중 등)이 있으면 유예 뒤 강제 종료한다. 안 그러면
        # 파이프가 안 닫혀 __exit__ 이 오지 않고 UI 가 잠긴 채 남는다.
        if (self._term_at is not None and not self._done
                and time.time() - self._term_at > self.KILL_GRACE_S):
            self._term_at = None
            self._signal_group(signal.SIGKILL)
        if self._on_line is None:
            return
        try:
            while True:
                item = self._queue.get_nowait()
                gen, payload = item[0], item[1:]
                if gen != self._gen:
                    continue  # output from a superseded process
                if payload and payload[0] == "__exit__":
                    self._done = True
                    if self._on_exit is not None:
                        self._on_exit(int(payload[1]))
                else:
                    self._on_line(str(payload[0]))
        except Empty:
            return
