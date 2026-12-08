"""Offline TTS with Piper, plus a per-speaker voice pool.

Voice ids are Piper model basenames (``en_US-ryan-medium``) found as
``<voices_dir>/<id>.onnx`` (+ ``.onnx.json``). Multi-speaker models can be
addressed as ``en_US-libritts_r-medium#42`` to pick speaker 42.
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

log = logging.getLogger(__name__)


SENTENCE_GAP_S = 0.12
_ASIDE_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")


def speakable(text: str) -> str:
    """Text worth reading aloud: notes in brackets/parentheses removed; "" if no letters remain."""
    t = re.sub(r"\s+", " ", _ASIDE_RE.sub(" ", text or "")).strip()
    return t if any(c.isalpha() for c in t) else ""


def catch_up_speed(base: float, behind_s: float) -> float:
    """vn-live's rule: talk up to 35 % faster when the voice is behind the speaker."""
    return base * (1 + min(0.35, max(0.0, behind_s) / 20))


def available_voices(voices_dir: str) -> list[str]:
    d = Path(voices_dir)
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.onnx") if p.with_suffix(".onnx.json").exists())


class VoicePool:
    """Gives each speaker a stable voice: explicit override, else next free pool voice."""

    def __init__(self, pool: list[str], overrides: dict[str, str]):
        self.pool = [v for v in pool if v]
        self.overrides = dict(overrides)
        self._auto: dict[str, str] = {}
        self._lock = threading.Lock()   # used from the UI and the TTS thread

    def voice_for(self, speaker: str) -> str | None:
        with self._lock:
            return self._voice_for(speaker)

    def _voice_for(self, speaker: str) -> str | None:
        if self.overrides.get(speaker):
            return self.overrides[speaker]
        if speaker not in self._auto and self.pool:
            used = set(self._auto.values()) | set(self.overrides.values())
            free = [v for v in self.pool if v not in used]
            # More speakers than voices: wrap around the pool.
            self._auto[speaker] = free[0] if free else self.pool[len(self._auto) % len(self.pool)]
        return self._auto.get(speaker)

    def set_override(self, speaker: str, voice: str) -> None:
        with self._lock:
            self._set_override(speaker, voice)

    def _set_override(self, speaker: str, voice: str) -> None:
        if voice:
            self.overrides[speaker] = voice
        else:
            self.overrides.pop(speaker, None)


class PiperEngine:
    def __init__(self, voices_dir: str, use_cuda: bool = False):
        self.voices_dir = Path(voices_dir)
        self.use_cuda = use_cuda
        self._voices: dict[str, object] = {}
        self._lock = threading.Lock()

    def _load(self, model_id: str):
        with self._lock:
            if model_id not in self._voices:
                from piper import PiperVoice

                path = self.voices_dir / f"{model_id}.onnx"
                if not path.exists():
                    raise FileNotFoundError(
                        f"Piper voice {model_id} not found in {self.voices_dir}. "
                        "Run: python scripts/download_voices.py")
                self._voices[model_id] = PiperVoice.load(str(path), use_cuda=self.use_cuda)
            return self._voices[model_id]

    def synthesize(self, text: str, voice_id: str, speed: float = 1.0) -> tuple[bytes, int]:
        """Return (16-bit mono PCM, sample_rate)."""
        model_id, _, spk = voice_id.partition("#")
        speaker_id = int(spk) if spk.isdigit() else None
        voice = self._load(model_id)
        length_scale = 1.0 / max(0.5, min(2.0, speed))

        try:  # piper-tts >= 1.3
            from piper import SynthesisConfig

            cfg = SynthesisConfig(length_scale=length_scale, speaker_id=speaker_id)
            chunks = list(voice.synthesize(text, syn_config=cfg))
            if not chunks:
                return b"", voice.config.sample_rate
            rate = chunks[0].sample_rate
            gap = b"\0\0" * int(SENTENCE_GAP_S * rate)   # short pause between sentences
            return gap.join(c.audio_int16_bytes for c in chunks), rate
        except ImportError:  # piper-tts 1.2
            pcm = b"".join(voice.synthesize_stream_raw(
                text, length_scale=length_scale, speaker_id=speaker_id))
            return pcm, voice.config.sample_rate
