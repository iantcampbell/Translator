"""Phase 5: pause, cutting the voice, voice volume."""
import numpy as np

from call_translator.config import Settings
from call_translator.events import Caption
from call_translator.pipeline import Pipeline, PipelineCallbacks


class Seg:
    def __init__(self):
        self.frames, self.resets = 0, 0

    def push(self, f):
        self.frames += 1

    def reset(self):
        self.resets += 1


def test_pause_drops_frames_and_resets_segmenter():
    states = []
    p = Pipeline(Settings(), PipelineCallbacks(on_state=lambda k, v: states.append((k, v))))
    p.segmenter = Seg()
    p._on_frame(np.zeros(480, np.int16))
    p.set_paused(True)
    p._on_frame(np.zeros(480, np.int16))
    assert p.segmenter.frames == 1 and p.segmenter.resets == 1 and ("asr", "paused") in states
    p.set_paused(False)
    p._on_frame(np.zeros(480, np.int16))
    assert p.segmenter.frames == 2


def test_voice_off_cuts_current_line_and_clears_queue():
    class Player:
        cuts = 0
        volume = 1.0

        def cut(self):
            Player.cuts += 1

        def set_volume(self, v):
            Player.volume = v

    states = []
    p = Pipeline(Settings(tts_enabled=True), PipelineCallbacks(on_state=lambda k, v: states.append((k, v))))
    p._player = Player()
    for i in range(3):
        p._tts_q.put((Caption(i, "Speaker 1", "x", "vi", "y", "en"), 0.0))
    p.set_tts_enabled(False)
    assert p._tts_q.empty() and Player.cuts == 1 and p._tts_cut.is_set()
    assert ("voice", "off") in states
    p.set_voice_volume(1.3)
    assert Player.volume == 1.3


def test_voice_state_text():
    states = {}
    p = Pipeline(Settings(tts_enabled=True, target_language="fr"),
                 PipelineCallbacks(on_state=lambda k, v: states.__setitem__(k, v)))
    p._voice_state()
    assert states["voice"] == "English captions only"
    p.s.target_language = "en"
    p.voice_failed = "needs the virtual output device"
    p._voice_state()
    assert states["voice"].startswith("off (needs")


def test_stage_timings_are_averaged():
    states = []
    p = Pipeline(Settings(), PipelineCallbacks(on_state=lambda k, v: states.append((k, v))))
    p._asr_times.extend([400, 600])
    p._mt_times.extend([1000, 2000])
    p._timing_state()
    assert states[-1] == ("timing", "speech 0.5 s · translation 1.5 s")
