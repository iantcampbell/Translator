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
    assert "speakers" not in raw                     # speakers are never saved
    raw["unknown_future_key"] = 1
    raw["speakers"] = {"Speaker 2": {"name": "Old name", "voice": ""}}   # written by an older version
    p.write_text(json.dumps(raw))
    s2 = Settings.load(p)
    assert s2.target_language == "fr" and s2.duck_volume == 30
    assert s2.speakers == {}                         # speakers reset on every launch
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


def _chat_client(replies, seen):
    def handler(req: httpx.Request):
        body = json.loads(req.content)
        seen.append(body)
        return httpx.Response(200, json={"message": next(replies)})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_thinking_off_by_default():
    seen = []
    t = ollama_client.OllamaTranslator("http://ollama", "qwen3:8b")
    t._client = _chat_client(iter([{"content": "I was born in Hue."}]), seen)
    t.translate("Tôi sinh ra ở Huế.", "vi", "en")
    assert seen[0]["think"] is False and seen[0]["options"]["num_predict"] == ollama_client.NUM_PREDICT
    assert t.last_thinking == ""


def test_thinking_on_keeps_reasoning_and_raises_budget():
    seen = []
    t = ollama_client.OllamaTranslator("http://ollama", "qwen3:8b", think=True)
    t._client = _chat_client(iter([{"content": "I was born in Hue.", "thinking": "Huế is a city."}]), seen)
    text, _ = t.translate("Tôi sinh ra ở Huế.", "vi", "en")
    assert text == "I was born in Hue." and t.last_thinking == "Huế is a city."
    assert seen[0]["think"] is True
    assert seen[0]["options"]["num_predict"] == ollama_client.NUM_PREDICT_THINKING
    assert seen[0]["options"]["num_ctx"] == ollama_client.NUM_CTX_THINKING


def test_inline_think_tags_become_reasoning():
    t = ollama_client.OllamaTranslator("http://ollama", "deepseek-r1:8b", think=True)
    t._client = _chat_client(iter([{"content": "<think>short</think>\nHello."}]), [])
    text, _ = t.translate("Xin chào anh.", "vi", "en")
    assert text == "Hello." and t.last_thinking == "short"


def test_gpt_oss_uses_levels():
    seen = []
    t = ollama_client.OllamaTranslator("http://ollama", "gpt-oss:20b")
    t._client = _chat_client(iter([{"content": "Hello."}, {"content": "Hello."}]), seen)
    t.translate("Xin chào anh.", "vi", "en")
    t.think = True
    t.translate("Xin chào anh.", "vi", "en")
    assert [b["think"] for b in seen] == ["low", "medium"]


def test_model_change_retries_think_flag():
    t = ollama_client.OllamaTranslator("http://ollama", "gemma3:4b")
    t._send_think = False                 # gemma rejected the flag earlier
    t.model = "qwen3:8b"
    assert t._send_think


def test_model_capabilities(monkeypatch):
    def fake_post(url, json, timeout):
        caps = {"qwen3:8b": ["completion", "thinking"], "old": None}[json["model"]]
        return httpx.Response(200, json={"capabilities": caps} if caps else {},
                              request=httpx.Request("POST", url))
    monkeypatch.setattr(ollama_client.httpx, "post", fake_post)
    assert ollama_client.model_capabilities("http://o", "qwen3:8b") == {"completion", "thinking"}
    assert ollama_client.model_capabilities("http://o", "old") is None


def test_stops_at_first_line_break_unless_thinking():
    seen = []
    t = ollama_client.OllamaTranslator("http://ollama", "qwen2.5:14b")
    t._client = _chat_client(iter([{"content": "Hello."}, {"content": "Hello."}]), seen)
    t.translate("Xin chào anh.", "vi", "en")
    assert seen[0]["options"]["stop"] == ["\n"]
    t.think = True
    t.translate("Xin chào anh.", "vi", "en")
    assert "stop" not in seen[1]["options"]


def test_stop_misfire_resends_without_stop():
    seen = []
    t = ollama_client.OllamaTranslator("http://ollama", "deepseek-r1:8b")
    t._client = _chat_client(iter([{"content": "<think>hmm"},
                                   {"content": "<think>hmm\nok</think>\nHello."}]), seen)
    text, _ = t.translate("Xin chào anh.", "vi", "en")
    assert text == "Hello." and "stop" in seen[0]["options"] and "stop" not in seen[1]["options"]
    assert not t._use_stop
    t.model = "qwen2.5:7b"
    assert t._use_stop                     # a new model gets the stop again


def test_retry_tells_model_about_chinese():
    seen = []
    t = ollama_client.OllamaTranslator("http://ollama", "qwen2.5:14b")
    t._client = _chat_client(iter([{"content": "Hello to all the 学员们"}, {"content": "Hello to all the students."}]),
                             seen)
    text, _ = t.translate("Xin chào các học viên.", "vi", "en")
    assert text == "Hello to all the students." and t.retries == 1
    assert "Chinese" not in seen[0]["messages"][-1]["content"]
    assert "contained Chinese" in seen[1]["messages"][-1]["content"]
    assert "Never switch to Chinese" in seen[0]["messages"][0]["content"]


def test_unload_other_models(monkeypatch):
    loaded = ["qwen4:35b-a3b", "qwen2.5:14b-translator", "gemma4"]
    posted = []

    def fake_get(url, timeout):
        return httpx.Response(200, json={"models": [{"name": m if ":" in m else m + ":latest"} for m in loaded]},
                              request=httpx.Request("GET", url))

    def fake_post(url, json, timeout):
        posted.append(json)
        loaded.remove(json["model"].removesuffix(":latest"))
        return httpx.Response(200, json={}, request=httpx.Request("POST", url))

    monkeypatch.setattr(ollama_client.httpx, "get", fake_get)
    monkeypatch.setattr(ollama_client.httpx, "post", fake_post)
    freed = ollama_client.unload_other_models("http://o", keep="qwen2.5:14b-translator")
    assert freed == ["qwen4:35b-a3b", "gemma4:latest"] and loaded == ["qwen2.5:14b-translator"]
    assert all(p["keep_alive"] == 0 for p in posted)


def test_unload_other_models_survives_ollama_down(monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectError("down")
    monkeypatch.setattr(ollama_client.httpx, "get", boom)
    assert ollama_client.unload_other_models("http://o", keep="m") == []


def test_whisper_cpu_fallback_is_reported(monkeypatch):
    fw = __import__("pytest").importorskip("faster_whisper")
    from call_translator.asr import whisper_asr
    from call_translator.config import HARDWARE_PROFILES

    class FakeModel:
        def __init__(self, model, device, compute_type, **kw):
            if device == "cuda":
                raise RuntimeError("CUDA failed with error out of memory")
            self.device = device

    monkeypatch.setattr(fw, "WhisperModel", FakeModel)
    asr = whisper_asr.WhisperASR(HARDWARE_PROFILES["nvidia_12gb"])
    assert asr.device == "cpu" and asr.fallback_reason == "GPU out of memory"
    assert asr.model_name == "large-v3-turbo"
