"""Hardware-free tests for the parts that don't need audio devices or models."""
import json

import httpx
import numpy as np

from call_translator.asr.whisper_asr import is_hallucination
from call_translator.audio.capture import FRAME_SAMPLES
from call_translator.audio.ducking import Ducker
from call_translator.audio.segmenter import Segmenter
from call_translator.config import LATENCY_MODES, Settings, SpeakerOverride
from call_translator.diarization.tracker import SpeakerTracker
from call_translator.translation import ollama_client
from call_translator.translation.prompts import build_messages
from call_translator.tts.piper_tts import VoicePool


def test_settings_roundtrip(tmp_path):
    p = tmp_path / "s.json"
    s = Settings(target_language="fr", duck_volume=30)
    s.speakers["Speaker 1"] = SpeakerOverride(name="Bà Lan", voice="en_US-amy-medium")
    s.save(p)
    raw = json.loads(p.read_text())
    raw["unknown_future_key"] = 1
    p.write_text(json.dumps(raw))
    s2 = Settings.load(p)
    assert s2.target_language == "fr" and s2.duck_volume == 30
    assert s2.speakers["Speaker 1"].name == "Bà Lan"
    assert not s2.tts_allowed()


def _tone(seconds, amp=8000, freq=220):
    t = np.arange(int(16000 * seconds)) / 16000
    return (amp * np.sin(2 * np.pi * freq * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))).astype(np.int16)


def test_segmenter_cuts_on_silence():
    out = []
    seg = Segmenter(LATENCY_MODES["balanced"], out.append)
    seg._webrtc = None  # pure energy VAD: deterministic on synthetic tones
    audio = np.concatenate([np.zeros(8000, np.int16), _tone(1.5), np.zeros(16000, np.int16),
                            _tone(1.0), np.zeros(16000, np.int16)])
    for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        seg.push(audio[i:i + FRAME_SAMPLES])
    assert len(out) == 2
    assert 1.4 < out[0].duration < 2.3


def test_segmenter_force_cuts_long_speech():
    out = []
    mode = LATENCY_MODES["fast"]
    seg = Segmenter(mode, out.append)
    seg._webrtc = None
    audio = _tone(mode.max_segment_s * 2 + 0.5)
    for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        seg.push(audio[i:i + FRAME_SAMPLES])
    assert len(out) == 2


def test_speaker_tracker():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=192), rng.normal(size=192)
    tr = SpeakerTracker(threshold=0.6, max_speakers=3)
    assert tr.assign(a) == "Speaker 1"
    assert tr.assign(b) == "Speaker 2"
    assert tr.assign(a + 0.1 * rng.normal(size=192)) == "Speaker 1"
    assert tr.assign(b + 0.1 * rng.normal(size=192)) == "Speaker 2"


def test_voice_pool_is_stable_and_overridable():
    vp = VoicePool(["v1", "v2"], {})
    assert vp.voice_for("Speaker 1") == "v1"
    assert vp.voice_for("Speaker 2") == "v2"
    assert vp.voice_for("Speaker 1") == "v1"
    assert vp.voice_for("Speaker 3") in ("v1", "v2")
    vp.set_override("Speaker 1", "custom")
    assert vp.voice_for("Speaker 1") == "custom"


def test_ducker():
    vols = []
    d = Ducker(vols.append, duck_percent=10, release_s=60)
    d.on_language(False)          # TTS off: never duck
    assert vols[-1] == 100
    d.tts_enabled = True
    d.on_language(False)          # foreign speech + TTS on
    assert vols[-1] == 10
    d.on_language(True)           # English speaker: full volume
    assert vols[-1] == 100


def test_hallucination_filter():
    assert is_hallucination("Thanks for watching!")
    assert is_hallucination("Cảm ơn các bạn đã theo dõi!")
    assert is_hallucination("...")
    assert not is_hallucination("Thank you for coming all this way.")
    assert not is_hallucination("Tôi sinh ra ở Huế.")


def test_prompt_contains_context_and_style():
    msgs = build_messages("Tôi sinh ra ở Huế.", "vi", "en", "documentary",
                          [("Speaker 1", "Chào anh.", "Hello.")])
    assert "Vietnamese" in msgs[0]["content"] and "English" in msgs[0]["content"]
    assert "Chào anh." in msgs[1]["content"] and msgs[1]["content"].endswith("Tôi sinh ra ở Huế.")


def test_ollama_translate_and_think_fallback(monkeypatch):
    calls = []

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        calls.append(body)
        if req.url.path == "/api/chat" and "think" in body:
            return httpx.Response(400, json={"error": "\"m\" does not support thinking"})
        if req.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "<think>x</think>\"I was born in Hue.\""}})
        return httpx.Response(200, json={})

    t = ollama_client.OllamaTranslator("http://ollama", "m")
    t._client = httpx.Client(transport=httpx.MockTransport(handler))
    text, _ = t.translate("Tôi sinh ra ở Huế.", "vi", "en")
    assert text == "I was born in Hue."
    assert "think" in calls[0] and "think" not in calls[1]
