"""Feed an audio or video file through the pipeline in real time (testing without a call).

Any format ffmpeg can read is supported when ffmpeg is installed (``ffmpeg -re``
paces it in real time); otherwise only 16-bit PCM WAV files work.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
import wave
from typing import Callable

import numpy as np

from ..util import die_with_parent
from .capture import FRAME_BYTES, FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE

log = logging.getLogger(__name__)


def load_wav_16k_mono(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("Only 16-bit PCM WAV is supported without ffmpeg "
                             "(install ffmpeg, or convert with ffmpeg -acodec pcm_s16le).")
        rate, ch = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if rate != SAMPLE_RATE:
        n = int(len(data) * SAMPLE_RATE / rate)
        data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data).astype(np.int16)
    return data


class FileCapture:
    def __init__(self, path: str, on_frame: Callable[[np.ndarray], None], realtime: bool = True,
                 use_ffmpeg: bool | None = None, on_done: Callable[[], None] = lambda: None):
        self.path = path
        self.on_frame = on_frame
        self.realtime = realtime
        self.on_done = on_done
        self.use_ffmpeg = bool(shutil.which("ffmpeg")) if use_ffmpeg is None else use_ffmpeg
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        if self.use_ffmpeg:
            target = self._run_ffmpeg
            args: tuple = ()
        else:
            target = self._run_array
            args = (load_wav_16k_mono(self.path),)
        self._thread = threading.Thread(target=target, args=args, name="file-capture", daemon=True)
        self._thread.start()

    def _run_ffmpeg(self) -> None:
        # Started from this long-lived thread: PR_SET_PDEATHSIG fires when the *thread* that
        # spawned the child exits, so the child must not be spawned from a short-lived one.
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error"] + (["-re"] if self.realtime else []) + \
              ["-i", self.path, "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      stdin=subprocess.DEVNULL, preexec_fn=die_with_parent)
        assert self._proc.stdout
        while not self._stop.is_set():
            data = self._proc.stdout.read(FRAME_BYTES)
            if len(data) < FRAME_BYTES:
                break
            self.on_frame(np.frombuffer(data, dtype=np.int16))
        if not self._stop.is_set() and self._proc.wait() not in (0, None):
            err = self._proc.stderr.read().decode(errors="ignore") if self._proc.stderr else ""
            log.error("ffmpeg failed: %s", err.strip()[-300:])
        self._finish()

    def _run_array(self, data: np.ndarray) -> None:
        t0 = time.monotonic()
        for i in range(0, len(data) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            if self._stop.is_set():
                return
            self.on_frame(data[i:i + FRAME_SAMPLES])
            if self.realtime:
                delay = t0 + (i // FRAME_SAMPLES + 1) * FRAME_MS / 1000 - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
        self._finish()

    def _finish(self) -> None:
        if self._stop.is_set():
            return
        for _ in range(60):   # trailing silence so the last utterance is flushed
            self.on_frame(np.zeros(FRAME_SAMPLES, dtype=np.int16))
        self.on_done()

    def stop(self) -> None:
        self._stop.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
