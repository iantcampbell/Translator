"""Phase 3: virtual output lifetime, crash adoption, live output switching, app moving, capture restarts."""
import json
import shutil
import wave

import numpy as np
import pytest

from call_translator.audio import capture as cap_mod
from call_translator.audio import routing
from call_translator.audio.ducking import Ducker


class FakePactl:
    def __init__(self):
        self.next_id = 100
        self.modules = {}                     # id -> (name, args)
        self.sinks = [{"index": 1, "name": "alsa_output.speakers", "description": "Speakers"},
                      {"index": 2, "name": "bluez_output.headphones", "description": "Headphones"}]
        self.inputs = []
        self.default = "alsa_output.speakers"
        self.volumes = {}
        self.fail_null_sink = False

    def _sink_index(self, name):
        return next(s["index"] for s in self.sinks if s["name"] == name)

    def __call__(self, *args, check=True):
        a = list(args)
        if a[:3] == ["list", "short", "modules"]:
            return "\n".join(f"{i}\t{n}\t{x}" for i, (n, x) in self.modules.items())
        if a[:3] == ["-f", "json", "list"]:
            return json.dumps(self.sinks if a[3] == "sinks" else self.inputs)
        if a == ["get-default-sink"]:
            return self.default + "\n"
        if a[0] == "load-module":
            if a[1] == "module-null-sink" and self.fail_null_sink:
                if check:
                    raise routing.RoutingError("refused")
                return ""
            mid = self.next_id
            self.next_id += 1
            self.modules[mid] = (a[1], " ".join(a[2:]))
            if a[1] == "module-null-sink":
                name = a[2].split("=", 1)[1]
                self.sinks.append({"index": 50 + mid, "name": name, "description": "CallTranslator-Input"})
            if a[1] == "module-loopback":
                sink = next(x.split("=", 1)[1] for x in a[2:] if x.startswith("sink="))
                self.inputs.append({"index": 500 + mid, "sink": self._sink_index(sink), "owner_module": str(mid),
                                    "properties": {"media.name": routing.PASSTHROUGH_NAME,
                                                   "application.name": "PipeWire"}})
            return f"{mid}\n"
        if a[0] == "unload-module":
            mid = int(a[1])
            name, x = self.modules.pop(mid, ("", ""))
            if name == "module-null-sink":
                self.sinks = [s for s in self.sinks if s["index"] != 50 + mid]
            self.inputs = [i for i in self.inputs if i.get("owner_module") != str(mid)]
            return ""
        if a[0] == "set-sink-input-volume":
            self.volumes[int(a[1])] = a[2]
            return ""
        if a[0] == "move-sink-input":
            for i in self.inputs:
                if i["index"] == int(a[1]):
                    i["sink"] = self._sink_index(a[2])
            return ""
        raise AssertionError(f"unexpected pactl {a}")

    def loopbacks(self):
        return [(i, x) for i, (n, x) in self.modules.items() if n == "module-loopback"]


@pytest.fixture
def pactl(monkeypatch, tmp_path):
    fake = FakePactl()
    monkeypatch.setattr(routing, "_pactl", fake)
    monkeypatch.setattr(routing.subprocess, "Popen", lambda *a, **k: None)   # no real watchdog
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    return fake


def test_sink_lives_until_close_and_cleans_up(pactl):
    r = routing.AudioRouter("call_translator")
    assert r.open()
    assert r.ok and r.capture_source == "call_translator.monitor"
    assert len(pactl.loopbacks()) == 1 and "sink=alsa_output.speakers" in pactl.loopbacks()[0][1]
    assert routing.state_file().read_text().split()[0].isdigit()
    r._refresh()
    r._refresh()
    assert len(pactl.modules) == 2          # nothing reloaded while nothing changed
    r.close()
    assert pactl.modules == {} and not routing.state_file().exists()


def test_adopts_leftover_sink_and_replaces_stale_loopback(pactl):
    pactl("load-module", "module-null-sink", "sink_name=call_translator")
    stale = int(pactl("load-module", "module-loopback", "source=call_translator.monitor",
                      "sink=alsa_output.speakers"))
    r = routing.AudioRouter("call_translator")
    assert r.open()
    assert r._sink_module == 100 and stale not in pactl.modules
    assert len(pactl.loopbacks()) == 1
    r.close()
    assert pactl.modules == {}


def test_follows_default_output_and_explicit_choice(pactl):
    changes = []
    r = routing.AudioRouter("call_translator", on_change=lambda: changes.append(1))
    r.open()
    pactl.default = "bluez_output.headphones"
    r._refresh()
    assert r.output_sink == "bluez_output.headphones" and changes
    assert "sink=bluez_output.headphones" in pactl.loopbacks()[0][1] and len(pactl.loopbacks()) == 1
    r.set_output("alsa_output.speakers")
    assert "sink=alsa_output.speakers" in pactl.loopbacks()[0][1]
    r.set_passthrough(False)
    assert pactl.loopbacks() == []
    r.close()


def test_playing_apps_move_and_route_text(pactl):
    r = routing.AudioRouter("call_translator")
    r.open()
    pactl.inputs.append({"index": 7, "sink": 1, "owner_module": "",
                         "properties": {"application.name": "ZOOM VoiceEngine", "media.name": "playStream"}})
    pactl.inputs.append({"index": 8, "sink": 1, "owner_module": "",
                         "properties": {"application.name": "CallTranslatorTTS"}})
    apps = r.playing_apps()
    assert [(a.name, a.on_translator) for a in apps] == [("ZOOM VoiceEngine", False)]
    r.move_app(7, True)
    assert r.playing_apps()[0].on_translator
    assert r.describe() == "ZOOM VoiceEngine → Speakers"
    r.close()


def test_duck_volume_goes_to_the_loopback(pactl):
    r = routing.AudioRouter("call_translator")
    r.open()
    r.set_passthrough_volume(15)
    sid = pactl.inputs[0]["index"]
    assert pactl.volumes[sid] == "15%"
    r.close()


def test_fallback_when_sink_cannot_be_created(pactl):
    pactl.fail_null_sink = True
    r = routing.AudioRouter("call_translator")
    assert not r.open()
    assert r.capture_source == "@DEFAULT_MONITOR@" and "default output" in r.describe()


def test_ducker_modes():
    vols = []
    d = Ducker(vols.append, 20, 60, mode="voice")
    d.tts_enabled = True
    d.on_language(True)                 # English speech, but "whenever the voice is on"
    assert vols[-1] == 20
    d.mode = "foreign"
    d.force_update()
    assert vols[-1] == 100


def test_capture_restarts_after_parec_exits(monkeypatch):
    monkeypatch.setattr(cap_mod, "RESTART_DELAY_S", 0.05)
    monkeypatch.setattr(cap_mod.shutil, "which", lambda x: "/bin/true")
    frames, errors = [], []
    c = cap_mod.MonitorCapture("x", frames.append, errors.append)
    c._command = lambda: ["sh", "-c", f"head -c {cap_mod.FRAME_BYTES} /dev/zero"]
    c.start()
    import time
    deadline = time.time() + 5
    while c.restarts < 2 and time.time() < deadline:
        time.sleep(0.05)
    c.stop()
    assert c.restarts >= 2 and len(frames) >= 2 and "retrying" in errors[0]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_file_capture_through_ffmpeg(tmp_path):
    from call_translator.audio.file_source import FileCapture

    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(np.zeros(44100 * 2, np.int16).tobytes())
    frames = []
    import threading
    done = threading.Event()
    fc = FileCapture(str(path), frames.append, realtime=False, use_ffmpeg=True, on_done=done.set)
    fc.start()
    assert done.wait(10)
    assert 30 <= len(frames) - 60 <= 34      # 1 s of 30 ms frames (+60 flush frames)
