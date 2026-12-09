"""End-to-end pipeline run on a WAV file with the heavy models replaced by fakes."""
import threading
import time
import wave

import numpy as np

from call_translator import pipeline as pl
from call_translator.asr import whisper_asr
from call_translator.config import Settings
from call_translator.diarization import backends
from call_translator.translation import ollama_client


class FakeASR:
    model_name = "fake"
    n = 0

    def __init__(self, *a, **k):
        pass

    def transcribe(self, audio, mode, expected=None, prompt=None):
        FakeASR.n += 1
        if FakeASR.n == 1:
            return whisper_asr.AsrResult("Xin chào, tôi là Lan.", "vi", 0.98, 5)
        return whisper_asr.AsrResult("Nice to meet you.", "en", 0.99, 5)


class FakeDiarizer:
    backend = "fake"

    def __init__(self, *a, **k):
        self.i = 0

    def identify(self, audio):
        self.i += 1
        return f"Speaker {self.i}"


class FakeTranslator:
    unloaded = []

    def __init__(self, url, model, *a, **k):
        self.model = model

    def warm_up(self):
        pass

    def ping(self):
        return True

    def unload(self, model=None):
        FakeTranslator.unloaded.append(model or self.model)

    def translate(self, text, src, tgt, context=None, call_context="", glossary=""):
        return f"[{src}->{tgt}] Hello, I'm Lan.", 1

    def close(self):
        pass


def _tone(seconds):
    t = np.arange(int(16000 * seconds)) / 16000
    return (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def test_pipeline_file_mode(tmp_path, monkeypatch):
    FakeASR.n = 0
    FakeTranslator.unloaded = []
    wav = tmp_path / "call.wav"
    audio = np.concatenate([np.zeros(4000, np.int16), _tone(1.0), np.zeros(16000, np.int16), _tone(1.0)])
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(audio.tobytes())

    monkeypatch.setattr(whisper_asr, "WhisperASR", FakeASR)
    monkeypatch.setattr(backends, "Diarizer", FakeDiarizer)
    monkeypatch.setattr(ollama_client, "OllamaTranslator", FakeTranslator)
    monkeypatch.setattr(ollama_client, "list_models", lambda url: ["qwen2.5:7b"])
    monkeypatch.setattr(ollama_client, "unload_other_models", lambda url, keep: [])
    import call_translator.audio.segmenter as segmod
    monkeypatch.setattr(segmod, "webrtcvad", None)

    finals, speakers, errors = [], [], []
    done = threading.Event()

    def on_caption(cap, final):
        if final:
            finals.append(cap)
            if len(finals) == 2:
                done.set()

    s = Settings(hardware_profile="cpu_light", latency_mode="fast")
    p = pl.Pipeline(s, pl.PipelineCallbacks(on_caption=on_caption, on_speaker=speakers.append,
                                            on_error=errors.append), input_file=str(wav))
    p.start()
    assert done.wait(15), errors
    p.stop()

    vi, en = sorted(finals, key=lambda c: c.utterance_id)
    assert vi.translation == "[vi->en] Hello, I'm Lan." and vi.model == "qwen2.5:7b"
    assert en.translation is None and en.original == "Nice to meet you."   # same-language: no translation
    assert speakers == ["Speaker 1", "Speaker 2"]
    assert not errors
    assert FakeTranslator.unloaded == ["qwen2.5:7b"]     # model freed on Stop
