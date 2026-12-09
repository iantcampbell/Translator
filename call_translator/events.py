"""Data objects that flow between pipeline stages."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np

_ids = itertools.count(1)


@dataclass
class Utterance:
    """A chunk of speech cut by the segmenter (16 kHz mono float32)."""
    audio: np.ndarray
    started_at: float
    id: int = field(default_factory=lambda: next(_ids))

    @property
    def duration(self) -> float:
        return len(self.audio) / 16000


@dataclass
class Transcript:
    utterance_id: int
    speaker_id: str            # stable key, e.g. "Speaker 1"
    text: str
    language: str              # detected ISO code
    language_prob: float
    started_at: float
    asr_ms: int = 0


@dataclass
class Caption:
    utterance_id: int
    speaker_id: str
    original: str
    language: str
    translation: str | None    # None when the speech is already in the target language
    target_language: str
    model: str = ""
    created_at: float = field(default_factory=time.time)
    latency_ms: int = 0
    started_at: float = 0.0          # wall-clock time the speech began
    duration: float = 0.0            # seconds of audio behind this caption
    merged_ids: list[int] = field(default_factory=list)  # captions folded into this one (UI removes them)
    failed: bool = False             # translation could not be produced (Ollama down); show the original
    thinking: str = ""               # the model's reasoning behind the translation (thinking mode)
    asr_ms: int = 0                  # time Whisper took for this line
    mt_ms: int = 0                   # time Ollama took to translate it

    @property
    def needs_translation(self) -> bool:
        return self.translation is not None
