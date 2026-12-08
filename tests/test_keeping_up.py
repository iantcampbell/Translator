"""Phase 2: backlog merging, segmenter rules, voice catch-up."""
import numpy as np

from call_translator.audio.capture import FRAME_SAMPLES
from call_translator.audio.segmenter import Segmenter, pause_needed
from call_translator.config import LATENCY_MODES
from call_translator.events import Caption, Transcript, Utterance
from call_translator.pipeline import group_lines, group_utterances
from call_translator.tts.piper_tts import catch_up_speed, speakable


def utt(seconds):
    return Utterance(audio=np.zeros(int(16000 * seconds), np.float32), started_at=0.0)


def test_group_utterances_by_speaker_and_length():
    items = [("A", utt(2)), ("A", utt(2)), ("B", utt(1)), ("A", utt(3)), ("A", utt(3))]
    groups = group_utterances(items)
    assert [(s, len(u)) for s, u in groups] == [("A", 2), ("B", 1), ("A", 2)]
    long = [("A", utt(10)), ("A", utt(10)), ("A", utt(10))]
    assert [len(u) for _, u in group_utterances(long, max_s=28)] == [2, 1]


def _line(i, spk, lang, text="xin chào"):
    tr = Transcript(i, spk, text, lang, 0.9, 0.0)
    return tr, Caption(i, spk, text, lang, "", "en")


def test_group_lines_same_speaker_and_language():
    items = [_line(1, "A", "vi"), _line(2, "A", "vi"), _line(3, "A", "fr"), _line(4, "B", "vi")]
    assert [[c.utterance_id for _, c in g] for g in group_lines(items)] == [[1, 2], [3], [4]]
    big = [_line(i, "A", "vi", "x" * 250) for i in range(4)]
    assert [len(g) for g in group_lines(big, max_chars=600)] == [2, 2]


def _tone(seconds, amp=8000):
    t = np.arange(int(16000 * seconds)) / 16000
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def _feed(seg, audio):
    for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        seg.push(audio[i:i + FRAME_SAMPLES])


def _segmenter(mode="balanced"):
    out = []
    seg = Segmenter(LATENCY_MODES[mode], out.append)
    seg._webrtc = None   # deterministic energy VAD on synthetic audio
    return seg, out


def test_click_is_ignored():
    seg, out = _segmenter()
    _feed(seg, np.concatenate([np.zeros(8000, np.int16), _tone(0.06), np.zeros(32000, np.int16)]))
    assert out == []


def test_long_speech_is_cut_at_the_quiet_point():
    seg, out = _segmenter("fast")   # 5 s limit
    dip = np.zeros(int(16000 * 0.12), np.int16)    # shorter than any pause rule
    _feed(seg, np.concatenate([np.zeros(4800, np.int16), _tone(4.0), dip, _tone(3.0)]))
    assert len(out) == 1
    assert 4.0 < out[0].duration < 4.5          # cut inside the dip, not at 5.0 s


def test_pause_rule_shrinks_as_chunk_grows():
    assert pause_needed(1, 1.0) == 0.7 and pause_needed(4, 1.0) == 0.45 and pause_needed(7, 1.0) == 0.25
    assert abs(pause_needed(1, 0.6) - 0.42) < 1e-9


def test_voice_catch_up_and_speakable():
    assert catch_up_speed(1.0, 0) == 1.0
    assert abs(catch_up_speed(1.0, 4) - 1.2) < 1e-9
    assert catch_up_speed(1.0, 30) == 1.35
    assert speakable("He laughed (laughs) [inaudible] and left.") == "He laughed and left."
    assert speakable("(music)") == ""


def test_voice_skips_late_lines_and_speeds_up(monkeypatch):
    import time

    from call_translator.audio.ducking import Ducker
    from call_translator.config import Settings
    from call_translator.pipeline import _STOP, Pipeline, PipelineCallbacks
    from call_translator.tts.piper_tts import VoicePool

    said = []

    class Engine:
        def synthesize(self, text, voice, speed):
            said.append((text, round(speed, 2)))
            return b"\0\0" * 160, 16000

    class Player:
        def play(self, pcm, rate):
            return time.monotonic()

        def cut(self):
            pass

    s = Settings(tts_enabled=True)
    p = Pipeline(s, PipelineCallbacks())
    p._running.set()
    p.voice_pool, p._tts_engine, p._player = VoicePool(["v"], {}), Engine(), Player()
    p.ducker = Ducker(lambda v: None, 10, 1)
    now = time.monotonic()
    for text, age in (("late", 20), ("behind", 4), ("fresh", 0)):
        p._tts_q.put((Caption(1, "Speaker 1", "x", "vi", text, "en"), now - age))
    p._tts_q.put(_STOP)
    p._tts_loop()
    assert [t for t, _ in said] == ["behind", "fresh"]
    assert said[0][1] >= 1.2


def test_backlog_over_a_minute_is_shed():
    from call_translator.config import Settings
    from call_translator.pipeline import Pipeline, PipelineCallbacks

    errors = []
    p = Pipeline(Settings(), PipelineCallbacks(on_error=errors.append))
    kept = p._shed_backlog([utt(20), utt(20), utt(20), utt(20)])
    assert len(kept) == 3 and errors and "skipped 20 s" in errors[0]
