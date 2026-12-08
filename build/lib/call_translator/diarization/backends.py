"""Speaker-embedding backends.

* ``ecapa``    SpeechBrain ECAPA-TDNN (public model, no token). Default.
* ``pyannote`` pyannote/embedding (gated: needs a Hugging Face token and
               accepting the model terms on huggingface.co). Slightly better
               separation of similar voices.
* ``off``      everyone is "Speaker 1".
"""
from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from .tracker import SpeakerTracker

log = logging.getLogger(__name__)

MIN_EMBED_SECONDS = 0.8  # shorter clips give unreliable embeddings


class Embedder(Protocol):
    def embed(self, audio: np.ndarray) -> np.ndarray: ...


class EcapaEmbedder:
    def __init__(self, device: str = "cpu"):
        import torch
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # speechbrain < 1.0
            from speechbrain.pretrained import EncoderClassifier  # type: ignore
        from ..config import data_dir

        self._torch = torch
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(data_dir() / "models" / "spkrec-ecapa-voxceleb"),
            run_opts={"device": device},
        )

    def embed(self, audio: np.ndarray) -> np.ndarray:
        with self._torch.no_grad():
            wav = self._torch.from_numpy(audio).float().unsqueeze(0)
            return self.model.encode_batch(wav).squeeze().cpu().numpy()


class PyannoteEmbedder:
    def __init__(self, hf_token: str, device: str = "cpu"):
        if not hf_token:
            raise ValueError("pyannote needs a Hugging Face token (Settings > Diarization).")
        import torch
        from pyannote.audio import Inference, Model

        self._torch = torch
        try:  # pyannote.audio >= 4 renamed the argument
            model = Model.from_pretrained("pyannote/embedding", token=hf_token)
        except TypeError:
            model = Model.from_pretrained("pyannote/embedding", use_auth_token=hf_token)
        if model is None:
            raise RuntimeError("Could not load pyannote/embedding. Accept its terms on huggingface.co.")
        self.inference = Inference(model, window="whole", device=torch.device(device))

    def embed(self, audio: np.ndarray) -> np.ndarray:
        wav = self._torch.from_numpy(audio).float().unsqueeze(0)
        return np.asarray(self.inference({"waveform": wav, "sample_rate": 16000}))


class Diarizer:
    """Wraps an embedder + tracker. Falls back to the last speaker for short clips."""

    def __init__(self, backend: str, device: str, hf_token: str,
                 threshold: float, max_speakers: int):
        self.tracker = SpeakerTracker(threshold, max_speakers)
        self.backend = backend
        self._embedder: Embedder | None = None
        self._last = "Speaker 1"
        if backend == "off":
            return
        try:
            if backend == "pyannote":
                self._embedder = PyannoteEmbedder(hf_token, device)
            else:
                self._embedder = EcapaEmbedder(device)
        except Exception as exc:
            log.error("Diarization backend %s unavailable (%s); trying ECAPA", backend, exc)
            if backend != "ecapa":
                try:
                    self._embedder = EcapaEmbedder(device)
                    self.backend = "ecapa"
                    return
                except Exception as exc2:
                    log.error("ECAPA unavailable too (%s); diarization off", exc2)
            self.backend = "off"

    def identify(self, audio: np.ndarray) -> str:
        if self._embedder is None:
            return "Speaker 1"
        if len(audio) / 16000 < MIN_EMBED_SECONDS:
            return self._last  # short back-channel ("ừ", "yeah"): assume same speaker
        try:
            self._last = self.tracker.assign(self._embedder.embed(audio))
        except Exception as exc:
            log.warning("Embedding failed: %s", exc)
        return self._last
