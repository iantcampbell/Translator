"""Phase 6: transcripts, single instance, terminal mode."""
import os
import signal
import time
import wave

import numpy as np

from call_translator import instance
from call_translator.config import Settings
from call_translator.events import Caption
from call_translator.transcript import TranscriptWriter, _srt_time, make_writer


def test_transcript_txt_and_srt(tmp_path):
    w = TranscriptWriter(str(tmp_path), srt=True, header="model m")
    t0 = w.started
    w.write(Caption(1, "Speaker 1", "Tôi sinh ra ở Huế.", "vi", "I was born in Hue.", "en",
                    started_at=t0 + 2, duration=1.5), "Bà Lan")
    w.note("Speaker 2 is now called Anh Minh")
    w.write(Caption(2, "Speaker 2", "Nice to meet you.", "en", None, "en", started_at=t0 + 5, duration=1), "Anh Minh")
    w.write(Caption(3, "Speaker 1", "Xin chào", "vi", "", "en", failed=True, started_at=t0 + 7), "Bà Lan")
    w.close()
    txt = w.path.read_text(encoding="utf-8")
    assert "model m" in txt.splitlines()[0]
    assert "Bà Lan (vi): Tôi sinh ra ở Huế." in txt and "→ I was born in Hue." in txt
    assert "-- Speaker 2 is now called Anh Minh" in txt and "(not translated)" in txt
    srt = w.path.with_suffix(".srt").read_text(encoding="utf-8")
    assert "1\n00:00:02,000 --> 00:00:03,500\nBà Lan: I was born in Hue." in srt
    assert _srt_time(3723.5) == "01:02:03,500"


def test_make_writer_respects_setting(tmp_path):
    assert make_writer(Settings(save_transcripts=False)) is None
    assert make_writer(Settings(transcript_dir=str(tmp_path))).dir == tmp_path


def test_single_instance_and_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert instance.running_pid() is None
    instance.claim()
    assert instance.running_pid() is None             # our own pid doesn't count
    instance.pid_file().write_text("999999")           # dead process
    assert instance.running_pid() is None
    got = []
    old = signal.signal(signal.SIGUSR1, lambda *_: got.append(instance.take_command()))
    try:
        instance.send(os.getpid(), "toggle")
        time.sleep(0.05)
    finally:
        signal.signal(signal.SIGUSR1, old)
    assert got == ["toggle"] and not instance.cmd_file().exists()
    instance.claim()
    instance.release()
    assert not instance.pid_file().exists()


def test_terminal_mode_replays_a_file(tmp_path, monkeypatch, capsys):
    """Whole headless run: file → (fake) models → printed captions + transcript."""
    import test_pipeline as tp

    from call_translator.asr import whisper_asr
    from call_translator.diarization import backends
    from call_translator.terminal import run_terminal
    from call_translator.translation import ollama_client
    import call_translator.audio.segmenter as segmod

    tp.FakeASR.n = 0
    monkeypatch.setattr(whisper_asr, "WhisperASR", tp.FakeASR)
    monkeypatch.setattr(backends, "Diarizer", tp.FakeDiarizer)
    monkeypatch.setattr(ollama_client, "OllamaTranslator", tp.FakeTranslator)
    monkeypatch.setattr(ollama_client, "list_models", lambda url: ["qwen2.5:7b"])
    monkeypatch.setattr(ollama_client, "unload_other_models", lambda url, keep: [])
    monkeypatch.setattr(segmod, "webrtcvad", None)

    wav = tmp_path / "call.wav"
    audio = np.concatenate([np.zeros(4000, np.int16), tp._tone(1.0), np.zeros(16000, np.int16), tp._tone(1.0)])
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(audio.tobytes())
    s = Settings(hardware_profile="cpu_light", latency_mode="fast", transcript_dir=str(tmp_path / "tx"))
    assert run_terminal(s, str(wav)) == 0
    out = capsys.readouterr().out
    assert "Speaker 1 (vi): Xin chào, tôi là Lan." in out and "→ [vi->en] Hello, I'm Lan." in out
    assert "Speaker 2 (en): Nice to meet you." in out
    files = list((tmp_path / "tx").glob("*.txt"))
    assert files and "Nice to meet you." in files[0].read_text(encoding="utf-8")
