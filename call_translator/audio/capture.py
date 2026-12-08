"""Capture a PipeWire/Pulse source with ``parec`` (16 kHz mono s16le).

Using parec instead of PortAudio means we can name the exact source and never
accidentally record the microphone or our own TTS. If parec exits (device
removed, sound server restarted) it is restarted after a short pause, like
vn-live does.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from typing import Callable

import numpy as np

from ..util import die_with_parent

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480
FRAME_BYTES = FRAME_SAMPLES * 2
RESTART_DELAY_S = 2.0


class MonitorCapture:
    """Reads fixed 30 ms frames and hands them to ``on_frame`` on a daemon thread."""

    def __init__(self, source: str, on_frame: Callable[[np.ndarray], None],
                 on_error: Callable[[str], None] = lambda m: None):
        self.source = source
        self.on_frame = on_frame
        self.on_error = on_error
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.restarts = 0

    def _command(self) -> list[str]:
        return ["parec", "-d", self.source, "--format=s16le", f"--rate={SAMPLE_RATE}", "--channels=1",
                "--raw", "--latency-msec=30", "--client-name=CallTranslator", "--stream-name=Capture"]

    def start(self) -> None:
        if not shutil.which("parec"):
            raise RuntimeError("parec not found. Install it with: sudo apt install pulseaudio-utils")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()
        log.info("Capturing from %s", self.source)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._proc = subprocess.Popen(self._command(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                              stdin=subprocess.DEVNULL, bufsize=0, preexec_fn=die_with_parent)
            except OSError as exc:
                self.on_error(f"Cannot start audio capture: {exc}")
                return
            self._read(self._proc)
            if self._stop.is_set():
                return
            err = b""
            try:
                err = self._proc.stderr.read() if self._proc.stderr else b""
            except (OSError, ValueError):
                pass
            msg = err.decode(errors="ignore").strip()[-200:] or "parec exited"
            self.restarts += 1
            log.warning("Capture stopped (%s); restarting", msg)
            self.on_error(f"Audio capture stopped ({msg}); retrying")
            self._stop.wait(RESTART_DELAY_S)

    def _read(self, proc: subprocess.Popen) -> None:
        assert proc.stdout
        buf = b""
        while not self._stop.is_set():
            chunk = proc.stdout.read(FRAME_BYTES)
            if not chunk:
                return
            buf += chunk
            while len(buf) >= FRAME_BYTES:
                frame, buf = buf[:FRAME_BYTES], buf[FRAME_BYTES:]
                self.on_frame(np.frombuffer(frame, dtype=np.int16))

    def stop(self) -> None:
        self._stop.set()
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
