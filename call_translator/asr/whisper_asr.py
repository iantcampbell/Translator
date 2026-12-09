"""Speech recognition + language ID with faster-whisper (CTranslate2).

Language handling follows vn-live's rule ("Vietnamese unless it is clearly
English") generalised to a list of *expected* languages: Whisper detects the
language as usual, but if it picks one that is not expected (short Vietnamese
clips are often labelled Chinese, Khmer or Lao), the clip is transcribed again
as the most likely *expected* language.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import numpy as np

from ..config import HardwareProfile, LatencyMode

log = logging.getLogger(__name__)

# Segment-level quality gates (same thresholds Whisper itself uses for fallback).
NO_SPEECH_PROB = 0.6
LOW_LOGPROB = -1.0
MAX_COMPRESSION = 2.4


@dataclass
class AsrResult:
    text: str
    language: str
    language_prob: float
    elapsed_ms: int
    redone: bool = False   # language was outside the expected set and the clip was re-transcribed


class WhisperASR:
    def __init__(self, profile: HardwareProfile, model_override: str = ""):
        from faster_whisper import WhisperModel

        model = model_override or profile.asr_model
        log.info("Loading Whisper %s on %s (%s)", model, profile.asr_device, profile.asr_compute_type)
        kwargs = {}
        if profile.cpu_threads:
            kwargs["cpu_threads"] = profile.cpu_threads
        self.device = profile.asr_device
        self.fallback_reason = ""     # why the GPU could not be used (empty: running where asked)
        try:
            self.model = WhisperModel(model, device=profile.asr_device,
                                      compute_type=profile.asr_compute_type, **kwargs)
        except Exception as exc:
            if profile.asr_device != "cuda":
                raise
            log.warning("CUDA load failed (%s); falling back to CPU int8", exc)
            self.model = WhisperModel(model, device="cpu", compute_type="int8")
            self.device = "cpu"
            self.fallback_reason = "GPU out of memory" if "out of memory" in str(exc).lower() else str(exc)
        self.model_name = model

    def _run(self, audio: np.ndarray, mode: LatencyMode, language: str | None, prompt: str | None):
        # transcribe() detects the language eagerly; segments are decoded lazily when iterated,
        # so checking info.language before iterating costs no decoding.
        return self.model.transcribe(
            audio,
            language=language,
            task="transcribe",              # translation is Ollama's job
            beam_size=mode.beam_size,
            vad_filter=False,               # we already segmented
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
            without_timestamps=True,
        )

    def transcribe(self, audio: np.ndarray, mode: LatencyMode,
                   expected: list[str] | None = None, prompt: str | None = None) -> AsrResult:
        t0 = time.perf_counter()
        expected = [e for e in (expected or []) if e]
        redone = False
        if len(expected) == 1:
            segments, info = self._run(audio, mode, expected[0], prompt)
            lang, prob = expected[0], 1.0
        else:
            segments, info = self._run(audio, mode, None, prompt)
            lang, prob = info.language, float(info.language_probability)
            if expected and lang not in expected:
                lang, prob = pick_expected(getattr(info, "all_language_probs", None), expected)
                log.debug("Whisper said %s; re-transcribing as %s", info.language, lang)
                segments, info = self._run(audio, mode, lang, prompt)
                redone = True
        text = join_segments(segments)
        return AsrResult(text=text, language=lang, language_prob=prob,
                         elapsed_ms=int((time.perf_counter() - t0) * 1000), redone=redone)


def pick_expected(all_probs, expected: list[str]) -> tuple[str, float]:
    """Most likely language among ``expected`` (first expected if Whisper gave no list)."""
    if all_probs:
        probs = dict(all_probs)
        best = max(expected, key=lambda c: probs.get(c, 0.0))
        return best, float(probs.get(best, 0.0))
    return expected[0], 0.0


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
# Whisper "hears" these YouTube-outro phrases in silence and music (patterns from vn-live).
HALLUCINATION = re.compile(
    r"subscribe|đăng k[ýí] (cho )?kênh|ghiền mì gõ|la la school|bấm like|phụ đề|subtitle|"
    r"hẹn gặp lại (các bạn|quý vị) trong (những|các) video|cảm ơn (các bạn|quý vị) đã (theo dõi|xem)|"
    r"thanks?( you)?( so much)? for watching|like and subscribe|subscribe to (my|the|our) channel|"
    r"see you (guys )?(in the )?next (video|time)|amara\.org|subtitles by",
    re.IGNORECASE,
)


def segment_ok(seg) -> bool:
    text = (getattr(seg, "text", "") or "").strip()
    if not text or HALLUCINATION.search(text):
        return False
    nsp = getattr(seg, "no_speech_prob", 0.0) or 0.0
    alp = getattr(seg, "avg_logprob", 0.0) or 0.0
    if nsp > NO_SPEECH_PROB and alp < LOW_LOGPROB:
        return False
    if (getattr(seg, "compression_ratio", 0.0) or 0.0) > MAX_COMPRESSION:
        return False
    return True


def repetitive(text: str) -> bool:
    words = text.lower().split()
    return len(words) >= 8 and len(set(words)) / len(words) < 0.3


def join_segments(segments) -> str:
    text = " ".join(s.text.strip() for s in segments if segment_ok(s)).strip()
    return "" if repetitive(text) else text


def is_hallucination(text: str) -> bool:
    """Whole-utterance check after segment filtering."""
    t = text.strip()
    letters = sum(c.isalpha() for c in t)
    return letters < 2 or bool(HALLUCINATION.search(t))
