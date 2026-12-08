"""Play PCM to a specific sink with ``pacat`` so TTS never enters the virtual sink."""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time

from ..util import die_with_parent

log = logging.getLogger(__name__)


class SinkPlayer:
    def __init__(self, sink: str, volume: float = 1.0):
        self.sink = sink
        self.volume = volume                 # 0 to 1.5
        self._proc: subprocess.Popen | None = None
        self._key: tuple | None = None       # (sink, rate, volume) the running pacat was started with
        self._lock = threading.Lock()

    def set_sink(self, sink: str) -> None:
        self.sink = sink       # takes effect on the next clip

    def set_volume(self, volume: float) -> None:
        self.volume = max(0.0, min(1.5, volume))

    def _ensure(self, rate: int) -> subprocess.Popen:
        key = (self.sink, rate, round(self.volume, 2))
        if self._proc and self._proc.poll() is None and self._key == key:
            return self._proc
        self._close()
        if not shutil.which("pacat"):
            raise RuntimeError("pacat not found. Install it with: sudo apt install pulseaudio-utils")
        self._proc = subprocess.Popen(
            ["pacat", "--playback", "-d", self.sink, "--format=s16le", "--raw",
             f"--rate={rate}", "--channels=1", "--latency-msec=80",
             f"--volume={int(65536 * self.volume)}",
             "--client-name=CallTranslatorTTS", "--stream-name=Translation"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            preexec_fn=die_with_parent,
        )
        self._key = key
        return self._proc

    def play(self, pcm16: bytes, rate: int) -> float:
        """Send the clip to pacat. Returns the ``time.monotonic()`` at which it will have been heard.

        The write blocks while the pipe is full (long clips), so the caller should wait
        until the returned time, not for the clip's full length again.
        """
        start = time.monotonic()
        with self._lock:
            proc = self._ensure(rate)
            assert proc.stdin
            try:
                proc.stdin.write(pcm16)
                proc.stdin.flush()
            except (BrokenPipeError, ValueError, OSError):
                self._close()     # cut() was called, or pacat died; restarted on the next clip
                return time.monotonic()
        return start + len(pcm16) / 2 / rate + 0.08

    def cut(self) -> None:
        """Stop the clip that is playing right now (safe to call from another thread)."""
        proc = self._proc
        if proc and proc.poll() is None:
            proc.terminate()

    def close(self) -> None:
        self.cut()
        with self._lock:
            self._close()

    def _close(self) -> None:
        proc, self._proc, self._key = self._proc, None, None
        if proc:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
