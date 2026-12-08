"""Phase 1: language restriction, segment filters, translation checks."""
import json
from types import SimpleNamespace as NS

import httpx
import numpy as np

from call_translator.asr import whisper_asr as wa
from call_translator.config import LATENCY_MODES, Settings
from call_translator.translation import ollama_client as oc


def seg(text, nsp=0.0, alp=-0.2, cr=1.2):
    return NS(text=text, no_speech_prob=nsp, avg_logprob=alp, compression_ratio=cr)


class FakeModel:
    """Pretends to be faster-whisper: detects `detected`, records the languages it was asked for."""

    def __init__(self, detected, probs):
        self.detected, self.probs, self.calls = detected, probs, []

    def transcribe(self, audio, language=None, **kw):
        self.calls.append(language)
        lang = language or self.detected
        info = NS(language=lang, language_probability=0.6,
                  all_language_probs=None if language else self.probs)
        return iter([seg(f"text in {lang}")]), info


def _asr(model):
    asr = wa.WhisperASR.__new__(wa.WhisperASR)
    asr.model, asr.model_name = model, "fake"
    return asr


def test_unexpected_language_is_redone_as_best_expected():
    m = FakeModel("zh", [("zh", 0.5), ("vi", 0.3), ("en", 0.1)])
    r = _asr(m).transcribe(np.zeros(16000, np.float32), LATENCY_MODES["balanced"], ["vi", "en"])
    assert r.language == "vi" and r.redone and m.calls == [None, "vi"]


def test_expected_language_is_kept_without_second_pass():
    m = FakeModel("en", [("en", 0.9)])
    r = _asr(m).transcribe(np.zeros(16000, np.float32), LATENCY_MODES["balanced"], ["vi", "en"])
    assert r.language == "en" and not r.redone and m.calls == [None]


def test_single_expected_language_skips_detection():
    m = FakeModel("zh", [])
    r = _asr(m).transcribe(np.zeros(16000, np.float32), LATENCY_MODES["balanced"], ["vi"])
    assert r.language == "vi" and m.calls == ["vi"]


def test_any_language_when_list_empty():
    m = FakeModel("ko", [("ko", 0.9)])
    r = _asr(m).transcribe(np.zeros(16000, np.float32), LATENCY_MODES["balanced"], [])
    assert r.language == "ko"


def test_segment_filters():
    good = seg("Tôi sinh ra ở Huế.")
    assert wa.join_segments([good, seg("noise", nsp=0.9, alp=-1.5)]) == "Tôi sinh ra ở Huế."
    assert wa.join_segments([seg("la la la la", cr=3.1)]) == ""
    assert wa.join_segments([seg("Hãy đăng ký kênh để xem video mới")]) == ""
    assert wa.join_segments([seg("yes " * 12)]) == ""   # repetitive
    # high no-speech alone is not enough (quiet but confident speech)
    assert wa.join_segments([seg("Vâng.", nsp=0.8, alp=-0.3)]) == "Vâng."


def test_settings_migrate_source_language(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"source_language": "vi", "overlay_show_original": False}))
    s = Settings.load(p)
    assert s.expected_languages == ["vi"] and s.show_original is False
    p.write_text(json.dumps({"source_language": "auto"}))
    assert Settings.load(p).expected_languages == []


def test_looks_wrong():
    assert oc.looks_wrong("我出生在顺化", "Tôi sinh ra ở Huế", "en")
    assert oc.looks_wrong("Tôi sinh ra ở Huế, nơi có sông Hương", "Tôi sinh ra ở Huế, nơi có sông Hương", "en")
    assert not oc.looks_wrong("I was born in Huế.", "Tôi sinh ra ở Huế.", "en")
    assert not oc.looks_wrong("我出生在顺化。", "Tôi sinh ra ở Huế.", "zh")
    assert not oc.looks_wrong("Je suis né à Hué, près de la rivière.", "x", "fr")
    assert oc.looks_wrong("", "x", "en")


def test_clean_output_first_line_and_labels():
    assert oc.clean_output("<think>hm</think>\nTranslation: \"Hello there.\"\nNote: casual") == "Hello there."


def test_translate_retries_bad_reply_and_sends_limits():
    replies = iter(["我出生在顺化", "I was born in Huế."])
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        return httpx.Response(200, json={"message": {"content": next(replies)}})

    t = oc.OllamaTranslator("http://o", "qwen2.5:7b")
    t._send_think = False
    t._client = httpx.Client(transport=httpx.MockTransport(handler))
    out, _ = t.translate("Tôi sinh ra ở Huế.", "vi", "en")
    assert out == "I was born in Huế." and t.retries == 1
    assert seen[0]["options"]["num_ctx"] == 4096 and seen[0]["options"]["num_predict"] == 160
    assert seen[1]["options"]["temperature"] == 0.7


def test_prompt_includes_call_context_and_glossary():
    from call_translator.translation.prompts import build_messages
    m = build_messages("x", "vi", "en", "documentary", [], call_context="Farm interview",
                       glossary="bố trí = placement")
    assert "Farm interview" in m[0]["content"] and "bố trí = placement" in m[0]["content"]
