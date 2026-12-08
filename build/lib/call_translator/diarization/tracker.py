"""Online speaker tracking shared by every embedding backend.

Each utterance gets one embedding. We compare it (cosine similarity) to the
running centroid of every known speaker; above ``threshold`` it joins the best
match, otherwise it becomes "Speaker N+1" (until ``max_speakers`` is reached,
after which it joins the closest).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class _Speaker:
    key: str
    centroid: np.ndarray
    count: int


class SpeakerTracker:
    def __init__(self, threshold: float = 0.55, max_speakers: int = 8):
        self.threshold = threshold
        self.max_speakers = max_speakers
        self._speakers: list[_Speaker] = []
        self._lock = threading.Lock()

    @staticmethod
    def _norm(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        return v / (np.linalg.norm(v) + 1e-9)

    def assign(self, embedding: np.ndarray) -> str:
        e = self._norm(embedding)
        with self._lock:
            if self._speakers:
                sims = [float(np.dot(e, s.centroid)) for s in self._speakers]
                best = int(np.argmax(sims))
                if sims[best] >= self.threshold or len(self._speakers) >= self.max_speakers:
                    sp = self._speakers[best]
                    # running mean, capped so the centroid can still adapt
                    w = min(sp.count, 20)
                    sp.centroid = self._norm(sp.centroid * w + e)
                    sp.count += 1
                    return sp.key
            key = f"Speaker {len(self._speakers) + 1}"
            self._speakers.append(_Speaker(key, e, 1))
            return key

    def reset(self) -> None:
        with self._lock:
            self._speakers.clear()

    @property
    def speakers(self) -> list[str]:
        with self._lock:
            return [s.key for s in self._speakers]
