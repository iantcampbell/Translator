"""Offscreen UI checks (skipped when Qt can't start, e.g. missing libEGL)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
qt = pytest.importorskip("PySide6.QtWidgets")

from call_translator.config import Settings, SpeakerOverride  # noqa: E402
from call_translator.events import Caption  # noqa: E402


class FakeRouter:
    ok = True
    output_sink = "alsa_output.speakers"
    sink_name = "call_translator"

    def __init__(self):
        self.moved, self.outputs, self.passthrough = [], [], []
        self.on_change = None

    def describe(self):
        return "ZOOM VoiceEngine → Speakers"

    def playing_apps(self):
        from call_translator.audio.routing import PlayingApp
        return [PlayingApp(7, "ZOOM VoiceEngine", "playStream", False)]

    def move_app(self, i, to):
        self.moved.append((i, to))

    def set_output(self, name):
        self.outputs.append(name)

    def set_passthrough(self, on):
        self.passthrough.append(on)

    def set_passthrough_volume(self, v):
        pass

    def close(self):
        pass


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    try:
        a = qt.QApplication.instance() or qt.QApplication([])
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Qt unavailable: {exc}")
    yield a


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    from call_translator.ui import main_window as mw
    monkeypatch.setattr(mw, "list_models", lambda url: ["gemma3:12b", "qwen2.5:7b", "qwen2.5:14b"])
    monkeypatch.setattr(mw, "model_capabilities",
                        lambda url, model: {"completion", "thinking"} if "qwen3" in model else {"completion"})
    monkeypatch.setattr(Settings, "save", lambda self, path=None: None)
    s = Settings(hardware_profile="nvidia_8gb")
    w = mw.MainWindow(s, router=FakeRouter())
    w.show()
    yield w
    w.close()


def _pump(app, n=20):
    for _ in range(n):
        app.processEvents()


def test_window_picks_model_and_shows_route(app, window):
    import time
    deadline = time.time() + 3
    while not window.s.ollama_model and time.time() < deadline:
        _pump(app)
    assert window.s.ollama_model == "qwen2.5:7b"          # largest Qwen that fits 8 GB
    assert "qwen2.5:7b" in window.model_lbl.text()
    assert "ZOOM VoiceEngine → Speakers" in window.route_lbl.text()


def test_captions_merge_and_show_original_toggle(app, window):
    s = window.s
    s.speakers["Speaker 1"] = SpeakerOverride(name="Bà Lan")
    window._on_speaker("Speaker 1")
    window._on_caption(Caption(1, "Speaker 1", "Hồi đó", "vi", "", "en"), False)
    window._on_caption(Caption(2, "Speaker 1", "nhà tôi nghèo lắm", "vi", "", "en"), False)
    merged = Caption(1, "Speaker 1", "Hồi đó nhà tôi nghèo lắm", "vi", "Back then we were very poor.", "en",
                     merged_ids=[2])
    window._on_caption(merged, True)
    assert list(window._captions) == [1]
    html = window.log_view.toHtml()
    assert "Bà Lan" in html and "Back then we were very poor." in html and "nghèo" in html
    window.orig_cb.setChecked(False)
    assert "nghèo" not in window.log_view.toHtml()
    window._on_caption(Caption(3, "Speaker 1", "Xin chào", "vi", "", "en", failed=True), True)
    assert "not translated" in window.log_view.toHtml()


def test_single_key_shortcuts_skip_text_fields(app, window):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    window.activateWindow()
    _pump(app)
    if qt.QApplication.activeWindow() is not window:
        pytest.skip("offscreen platform did not activate the window")
    before = window.orig_cb.isChecked()
    window.log_view.setFocus()
    window.eventFilter(window, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_V, Qt.KeyboardModifier.NoModifier, "v"))
    assert window.orig_cb.isChecked() != before
    window.context_edit.setFocus()
    _pump(app)
    consumed = window.eventFilter(window, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_V,
                                                    Qt.KeyboardModifier.NoModifier, "v"))
    assert not consumed


def test_zoom_changes_both_sizes(app, window):
    log0, ov0 = window.s.log_font_pt, window.s.overlay_font_pt
    window.zoom(2)
    assert window.s.log_font_pt == log0 + 1 and window.s.overlay_font_pt == ov0 + 2


def test_settings_change_restarts_running_pipeline(app, window, monkeypatch):
    from call_translator.ui import main_window as mw

    class FakeDialog:
        def __init__(self, s, parent):
            self.s = s

        def exec(self):
            self.s.latency_mode = "fast"
            return True

    restarted = []
    monkeypatch.setattr(mw, "SettingsDialog", FakeDialog)
    monkeypatch.setattr(window, "restart", lambda: restarted.append(1))
    window.pipeline = type("P", (), {"running": True})()
    window.open_settings()
    assert restarted == [1]
    window.pipeline = None


def test_sound_panel_moves_apps_and_outputs(app, window):
    from PySide6.QtCore import Qt
    window.open_sound()
    p = window.sound_panel
    _pump(app)
    item = p.apps.item(0)
    assert "ZOOM VoiceEngine" in item.text()
    item.setCheckState(Qt.CheckState.Checked)
    assert window.router.moved == [(7, True)]
    p.voice.setValue(120)
    assert window.s.voice_volume == 1.2
    p.duck.setValue(0)
    assert window.s.duck_volume == 0
    p.passthrough.setChecked(False)
    assert window.router.passthrough == [False]


def test_settings_dialog_roundtrip(app):
    from PySide6.QtCore import Qt

    from call_translator.ui.settings_dialog import SettingsDialog
    s = Settings()
    d = SettingsDialog(s)
    for i in range(d.source.count()):
        it = d.source.item(i)
        it.setCheckState(Qt.CheckState.Checked if it.data(Qt.ItemDataRole.UserRole) == "vi"
                         else Qt.CheckState.Unchecked)
    d._accept()
    assert s.expected_languages == ["vi"]


def _wait(app, cond, seconds=3):
    import time
    deadline = time.time() + seconds
    while not cond() and time.time() < deadline:
        _pump(app)
    return cond()


def test_think_toggle_follows_model_capabilities(app, window):
    assert not window.s.ollama_think and not window.think_cb.isChecked()     # off by default
    assert _wait(app, lambda: window.s.ollama_model == "qwen2.5:7b")
    _pump(app)
    assert not window.think_cb.isEnabled()                                    # qwen2.5 cannot think
    window.model_combo.addItem("qwen3:8b")
    window.model_combo.setCurrentText("qwen3:8b")
    assert _wait(app, window.think_cb.isEnabled)
    window.think_cb.setChecked(True)
    assert window.s.ollama_think


def test_reasoning_expands_under_caption(app, window):
    from PySide6.QtCore import QUrl
    cap = Caption(5, "Speaker 1", "Xin chào", "vi", "Hello.", "en", thinking="Greeting <polite>")
    window._on_caption(cap, True)
    assert "reasoning" in window.log_view.toPlainText()
    assert "Greeting" not in window.log_view.toPlainText()
    window._on_log_link(QUrl("think:5"))
    assert "Greeting <polite>" in window.log_view.toPlainText()
    window._on_log_link(QUrl("think:5"))
    assert "Greeting" not in window.log_view.toPlainText()


def test_cpu_fallback_and_timings_in_status_bar(app, window):
    window._on_state("device", "CPU, slow (GPU out of memory)")
    window._on_state("timing", "speech 0.5 s · translation 1.5 s")
    assert "CPU, slow" in window.asr_lbl.text() and "d32f2f" in window.asr_lbl.styleSheet()
    assert window.timing_lbl.text() == "Speech 0.5 s · translation 1.5 s"
    window._on_state("device", "")
    assert "CPU" not in window.asr_lbl.text() and not window.asr_lbl.styleSheet()


def test_caption_shows_stage_times(app, window):
    window._on_caption(Caption(9, "Speaker 1", "Xin chào", "vi", "Hello.", "en",
                               latency_ms=2300, asr_ms=400, mt_ms=1600), True)
    assert "2.3s (speech 0.4 · translation 1.6)" in window.log_view.toPlainText()
