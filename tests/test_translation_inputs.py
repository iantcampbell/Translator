"""Phase 4: call context, glossary, Whisper prompt, model auto-pick."""
import os
import time

import pytest

from call_translator.config import Settings, preferred_model
from call_translator.pipeline import Pipeline, PipelineCallbacks
from call_translator.translation.glossary import Glossary, parse_glossary


def test_parse_glossary():
    text = "# terms\nbố trí = placement\n\n  HTX = cooperative  \nbroken line\n= nothing\n"
    assert parse_glossary(text) == [("bố trí", "placement"), ("HTX", "cooperative")]


def test_glossary_reloads_when_file_changes(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("a = b\n", encoding="utf-8")
    g = Glossary(str(f))
    assert g.prompt_text() == "a = b"
    f.write_text("a = b\nruộng = rice field\n", encoding="utf-8")
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert g.source_terms() == ["a", "ruộng"]
    f.unlink()
    assert g.pairs() == []


def test_whisper_prompt_combines_terms(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("Cần Thơ = Can Tho\n", encoding="utf-8")
    s = Settings(whisper_prompt="Nguyễn Văn Thành", glossary_path=str(f))
    p = Pipeline(s, PipelineCallbacks())
    assert p._whisper_prompt() == "Nguyễn Văn Thành, Cần Thơ"
    s.glossary_in_whisper_prompt = False
    assert p._whisper_prompt() == "Nguyễn Văn Thành"
    s.whisper_prompt = ""
    assert p._whisper_prompt() is None


@pytest.mark.parametrize("models,profile,expected", [
    (["gemma3:12b", "qwen2.5:7b", "qwen2.5:14b"], "nvidia_8gb", "qwen2.5:7b"),
    (["gemma3:12b", "qwen2.5:7b", "qwen2.5:14b"], "nvidia_12gb", "qwen2.5:14b"),
    (["qwen3:8b", "qwen2.5:7b"], "nvidia_8gb", "qwen3:8b"),
    (["gemma3:4b", "gemma3:12b"], "nvidia_8gb", "gemma3:4b"),
    (["qwen2.5:32b"], "nvidia_8gb", "qwen2.5:32b"),               # nothing fits: smallest of family
    (["nomic-embed-text:latest", "llama3.1:8b"], "nvidia_8gb", "llama3.1:8b"),
    ([], "nvidia_8gb", ""),
])
def test_preferred_model(models, profile, expected):
    assert preferred_model(models, profile) == expected


def test_translator_receives_context_and_glossary(tmp_path):
    from call_translator.events import Caption, Transcript

    f = tmp_path / "g.txt"
    f.write_text("bố trí = placement\n", encoding="utf-8")
    seen = {}

    class T:
        model = "m"

        def translate(self, text, src, tgt, ctx, call_context="", glossary=""):
            seen.update(call_context=call_context, glossary=glossary)
            return "ok", 1

    s = Settings(call_context="Farm interview", glossary_path=str(f))
    p = Pipeline(s, PipelineCallbacks())
    p.translator = T()
    p._translate_group([(Transcript(1, "Speaker 1", "bố trí", "vi", 1, 0), Caption(1, "Speaker 1", "bố trí",
                                                                                     "vi", "", "en"))])
    assert seen == {"call_context": "Farm interview", "glossary": "bố trí = placement"}
