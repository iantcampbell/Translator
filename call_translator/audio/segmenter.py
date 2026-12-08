"""Voice-activity segmentation: 30 ms frames in, whole utterances out.

Ported from vn-live's segmenter, with WebRTC VAD deciding speech vs silence
when available (``webrtcvad-wheels``) and an adaptive energy gate otherwise:

* speech must last 3 frames (90 ms) to start an utterance, so clicks are ignored;
* the pause that ends an utterance shrinks as it grows (0.7 s under 3 s,
  0.45 s under 6 s, then 0.25 s), scaled by the latency mode;
* at the length limit the cut goes at the quietest frame of the last 1.5 s,
  not mid-word;
* an utterance is only sent if it holds at least 0.3 s of speech;
* the last 300 ms are kept as lead-in for the next utterance.
"""
from __future__ import annotations

import collections
import logging
import time
from typing import Callable

import numpy as np

from ..config import LatencyMode
from ..events import Utterance
from .capture import FRAME_MS, SAMPLE_RATE

log = logging.getLogger(__name__)

try:
    import webrtcvad  # type: ignore
except ImportError:  # pragma: no cover
    webrtcvad = None

FRAME_S = FRAME_MS / 1000
ONSET_FRAMES = 3          # 90 ms of speech starts an utterance
MIN_VOICED_S = 0.3        # less speech than this is noise
LOOKBACK_FRAMES = 50      # 1.5 s searched for the quietest cut point
PRE_ROLL_FRAMES = 10      # 300 ms kept before speech onset
TAIL_FRAMES = 5           # 150 ms of trailing silence kept


def pause_needed(duration_s: float, scale: float) -> float:
    base = 0.7 if duration_s < 3 else 0.45 if duration_s < 6 else 0.25
    return base * scale


def frame_level(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)) + 1e-9)


class EnergyVAD:
    """Adaptive noise-floor energy detector (fallback, and the source of levels)."""

    def __init__(self, ratio: float = 3.5, floor: float = 150.0, minimum: float = 250.0):
        self.ratio = ratio
        self.noise = floor
        self.minimum = minimum

    def threshold(self) -> float:
        return max(self.minimum, self.noise * self.ratio)

    def is_speech(self, level: float) -> bool:
        speech = level > self.threshold()
        if not speech:  # track the noise floor only during silence
            self.noise = 0.98 * self.noise + 0.02 * level
        return speech


class Segmenter:
    def __init__(self, mode: LatencyMode, on_utterance: Callable[[Utterance], None],
                 aggressiveness: int = 2):
        self.mode = mode
        self.on_utterance = on_utterance
        self._webrtc = webrtcvad.Vad(aggressiveness) if webrtcvad else None
        self._energy = EnergyVAD()
        self.max_frames = max(ONSET_FRAMES + 1, int(mode.max_segment_s / FRAME_S))
        self._pre: collections.deque = collections.deque(maxlen=PRE_ROLL_FRAMES)
        self._end()

    # ------------------------------------------------------------- state
    def _end(self) -> None:
        self._active = False
        self._frames: list[np.ndarray] = []
        self._levels: list[float] = []
        self._speech: list[bool] = []
        self._onset = 0
        self._quiet = 0
        self._started_at = 0.0

    def reset(self) -> None:
        """Forget everything (used by Pause)."""
        self._pre.clear()
        self._end()

    def _is_speech(self, frame: np.ndarray, level: float) -> bool:
        energy = self._energy.is_speech(level)  # always run: keeps the noise floor current
        if self._webrtc is not None:
            try:
                return self._webrtc.is_speech(frame.tobytes(), SAMPLE_RATE)
            except Exception:
                pass
        return energy

    # -------------------------------------------------------------- input
    def push(self, frame: np.ndarray) -> None:
        level = frame_level(frame)
        speech = self._is_speech(frame, level)
        if not self._active:
            self._pre.append((frame, level, speech))
            self._onset = self._onset + 1 if speech else 0
            if self._onset >= ONSET_FRAMES:
                self._active = True
                self._started_at = time.time() - len(self._pre) * FRAME_S
                for f, lv, sp in self._pre:
                    self._append(f, lv, sp)
                self._pre.clear()
                self._quiet = 0
            return

        self._append(frame, level, speech)
        self._quiet = 0 if speech else self._quiet + 1
        duration = len(self._frames) * FRAME_S
        if self._quiet * FRAME_S >= pause_needed(duration, self.mode.pause_scale):
            keep = len(self._frames) - self._quiet + TAIL_FRAMES
            self._emit(0, keep)
            tail = list(zip(self._frames[-PRE_ROLL_FRAMES:], self._levels[-PRE_ROLL_FRAMES:],
                            self._speech[-PRE_ROLL_FRAMES:]))
            self._end()
            self._pre.extend(tail)
        elif len(self._frames) >= self.max_frames:
            look = self._levels[-LOOKBACK_FRAMES:]
            cut = max(1, len(self._frames) - len(look) + int(np.argmin(look)))
            self._emit(0, cut)
            self._frames = self._frames[cut:]
            self._levels = self._levels[cut:]
            self._speech = self._speech[cut:]
            self._started_at += cut * FRAME_S
            self._quiet = 0

    def _append(self, frame, level, speech) -> None:
        self._frames.append(frame)
        self._levels.append(level)
        self._speech.append(speech)

    def flush(self) -> None:
        if self._active and self._frames:
            self._emit(0, len(self._frames))
        self.reset()

    def _emit(self, start: int, end: int) -> None:
        frames = self._frames[start:end]
        voiced = sum(self._speech[start:end]) * FRAME_S
        if not frames or voiced < MIN_VOICED_S:
            return
        audio = np.concatenate(frames).astype(np.float32) / 32768.0
        if len(audio) / SAMPLE_RATE < self.mode.min_segment_s:
            return
        self.on_utterance(Utterance(audio=audio, started_at=self._started_at))
