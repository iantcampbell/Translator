"""Main window: controls, live caption log, speaker panel, status bar.

Keys (when no text field has focus): Space pause/resume · V show/hide the
original · D voice on/off · O overlay on/off · Ctrl +/- text size.
"""
from __future__ import annotations

import html
import logging
import threading
import time

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QHBoxLayout,
                               QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
                               QPushButton, QSplitter, QTextBrowser, QTextEdit, QToolButton,
                               QVBoxLayout, QWidget)

from ..config import LANGUAGES, TTS_LANGUAGE, Settings, preferred_model
from ..events import Caption
from ..pipeline import Pipeline, PipelineCallbacks
from ..translation.ollama_client import OllamaError, list_models, model_capabilities
from ..tts.piper_tts import PiperEngine, VoicePool, available_voices
from .overlay import CaptionOverlay
from .settings_dialog import SettingsDialog
from .speakers_panel import SpeakersPanel, speaker_color

log = logging.getLogger(__name__)

MAX_LOG = 200

# Settings that only take effect when the pipeline starts: changing one restarts captions.
RESTART_KEYS = ("hardware_profile", "latency_mode", "asr_model_override", "ollama_url", "translation_style",
                "translation_temperature", "diarization_backend", "hf_token", "speaker_threshold",
                "max_speakers", "piper_voices_dir", "virtual_sink_name")


class Bridge(QObject):
    """Moves callbacks from worker threads onto the Qt GUI thread."""
    status = Signal(str)
    caption = Signal(object, bool)
    speaker = Signal(str)
    error = Signal(str)
    models = Signal(list, str)
    think_caps = Signal(str, object)    # model, set of capabilities or None when unknown
    state = Signal(str, str)
    route = Signal()


def _timing_text(c: Caption) -> str:
    """ · 2.3s (speech 0.4 · translation 1.6)"""
    if not c.latency_ms:
        return ""
    parts = [f"{label} {ms / 1000:.1f}" for label, ms in (("speech", c.asr_ms), ("translation", c.mt_ms)) if ms]
    return f" · {c.latency_ms / 1000:.1f}s" + (f" ({' · '.join(parts)})" if parts else "")


def _typing_widget(w) -> bool:
    if isinstance(w, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
        return not isinstance(w, QTextBrowser)
    return isinstance(w, QComboBox) and w.isEditable()


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings, input_file: str | None = None, router=None):
        super().__init__()
        self.s = settings
        self.input_file = input_file
        self.pipeline: Pipeline | None = None
        self.router = router
        self.transcript_factory = None       # set by main.py (phase 6): () -> TranscriptWriter | None
        self._captions: dict[int, Caption] = {}
        self._open_thinking: set[int] = set()    # captions whose reasoning is expanded
        self._restart_pending = False
        self._stopping = False
        self._state = {"asr": "stopped", "mt": "", "voice": "off", "lag": "", "device": "", "timing": ""}
        self.voice_pool = VoicePool(settings.voice_pool, {k: v.voice for k, v in settings.speakers.items()})
        self._preview_engine: PiperEngine | None = None
        self.sound_panel = None

        self.bridge = Bridge()
        self.bridge.status.connect(self._on_status)
        self.bridge.caption.connect(self._on_caption)
        self.bridge.speaker.connect(self._on_speaker)
        self.bridge.error.connect(self._on_error)
        self.bridge.models.connect(self._on_models)
        self.bridge.think_caps.connect(self._on_think_caps)
        self.bridge.state.connect(self._on_state)
        self.bridge.route.connect(self._on_route)

        self.setWindowTitle("Call Translator")
        self.resize(1180, 700)
        self._build_ui()

        self.overlay = CaptionOverlay(settings, self.speakers.name_for, speaker_color)
        self.overlay.position_changed.connect(self._on_overlay_dragged)
        if settings.overlay_enabled:
            self.overlay.show()

        self._save_timer = QTimer(self, singleShot=True, interval=800, timeout=self._save)
        QApplication.instance().installEventFilter(self)

        if self.router is None and not input_file:
            self._open_router()
        elif self.router is not None:
            self.router.on_change = self.bridge.route.emit
        self._on_route()
        self.refresh_models()
        if settings.autostart or input_file:
            QTimer.singleShot(300, self.start)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        def nofocus(w):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            return w

        self.start_btn = nofocus(QPushButton("▶ Start"))
        self.start_btn.setMinimumWidth(100)
        self.start_btn.clicked.connect(self.toggle_running)
        self.pause_btn = nofocus(QPushButton("❚❚ Pause"))
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.toggle_pause)

        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(200)
        self.model_combo.setToolTip("Ollama model used for translation")
        self.model_combo.currentTextChanged.connect(self._model_changed)
        refresh = nofocus(QToolButton(text="⟳"))
        refresh.setToolTip("Reload the list of installed Ollama models")
        refresh.clicked.connect(self.refresh_models)
        self.think_cb = nofocus(QCheckBox("Think"))
        self.think_cb.setChecked(self.s.ollama_think)
        self.think_cb.setEnabled(False)          # until we know the model can think
        self.think_cb.setToolTip("Checking whether this model has a thinking mode…")
        self.think_cb.toggled.connect(self._think_toggled)

        self.target_combo = QComboBox()
        for code, name in LANGUAGES.items():
            self.target_combo.addItem(name, code)
        self.target_combo.setCurrentIndex(max(0, self.target_combo.findData(self.s.target_language)))
        self.target_combo.currentIndexChanged.connect(self._target_changed)

        self.tts_cb = nofocus(QCheckBox("Speak translation"))
        self.tts_cb.setChecked(self.s.tts_enabled)
        self.tts_cb.setToolTip("Read translations aloud (key D)")
        self.tts_cb.toggled.connect(self._tts_toggled)
        self.orig_cb = nofocus(QCheckBox("Show original"))
        self.orig_cb.setChecked(self.s.show_original)
        self.orig_cb.setToolTip("Show the original text under each translation (key V)")
        self.orig_cb.toggled.connect(self._show_original_toggled)

        self.overlay_cb = nofocus(QCheckBox("Overlay"))
        self.overlay_cb.setChecked(self.s.overlay_enabled)
        self.overlay_cb.setToolTip("Floating captions on top of other windows (key O)")
        self.overlay_cb.toggled.connect(self._overlay_toggled)
        self.overlay_pos = QComboBox()
        self.overlay_pos.addItem("Bottom", "bottom")
        self.overlay_pos.addItem("Top", "top")
        self.overlay_pos.setCurrentIndex(max(0, self.overlay_pos.findData(self.s.overlay_position)))
        self.overlay_pos.currentIndexChanged.connect(
            lambda _i: self._overlay_position(self.overlay_pos.currentData()))

        smaller = nofocus(QPushButton("A−"))
        smaller.setFixedWidth(36)
        smaller.clicked.connect(lambda: self.zoom(-2))
        bigger = nofocus(QPushButton("A+"))
        bigger.setFixedWidth(36)
        bigger.clicked.connect(lambda: self.zoom(2))
        sound_btn = nofocus(QPushButton("♪ Sound"))
        sound_btn.clicked.connect(self.open_sound)
        settings_btn = nofocus(QPushButton("Settings…"))
        settings_btn.clicked.connect(self.open_settings)
        clear_btn = nofocus(QPushButton("Clear"))
        clear_btn.clicked.connect(self._clear)

        bar = QHBoxLayout()
        bar.addWidget(self.start_btn)
        bar.addWidget(self.pause_btn)
        bar.addSpacing(10)
        bar.addWidget(QLabel("Model:"))
        bar.addWidget(self.model_combo)
        bar.addWidget(refresh)
        bar.addWidget(self.think_cb)
        bar.addSpacing(10)
        bar.addWidget(QLabel("Captions in:"))
        bar.addWidget(self.target_combo)
        bar.addSpacing(10)
        bar.addWidget(self.tts_cb)
        bar.addWidget(self.orig_cb)
        bar.addWidget(self.overlay_cb)
        bar.addWidget(self.overlay_pos)
        bar.addStretch(1)
        bar.addWidget(smaller)
        bar.addWidget(bigger)
        bar.addWidget(clear_btn)
        bar.addWidget(sound_btn)
        bar.addWidget(settings_btn)

        self.context_edit = QLineEdit(self.s.call_context)
        self.context_edit.setPlaceholderText(
            "About this call, e.g. \"Interview with a rice farmer in the Mekong Delta about the 1978 floods\"")
        self.context_edit.setToolTip("Given to the translator with every line. Applies to the next line.")
        self.context_edit.textChanged.connect(self._context_changed)
        ctx_row = QHBoxLayout()
        ctx_row.addWidget(QLabel("About this call:"))
        ctx_row.addWidget(self.context_edit, 1)

        self.log_view = QTextBrowser()
        self.log_view.setOpenExternalLinks(False)
        self.log_view.setOpenLinks(False)
        self.log_view.anchorClicked.connect(self._on_log_link)
        self.log_view.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        self.speakers = SpeakersPanel(self.s, self._voices, self.voice_pool.voice_for, self._preview_voice)
        self.speakers.changed.connect(self._names_changed)
        self.speakers.renamed.connect(self._speaker_renamed)
        self.speakers.voice_changed.connect(self._voice_changed)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.log_view)
        split.addWidget(self.speakers)
        split.setSizes([700, 460])

        root = QWidget()
        v = QVBoxLayout(root)
        v.addLayout(bar)
        v.addLayout(ctx_row)
        v.addWidget(split, 1)
        self.setCentralWidget(root)

        self.route_lbl = QLabel()
        self.asr_lbl = QLabel()
        self.model_lbl = QLabel()
        self.model_lbl.setStyleSheet("font-weight: 600;")
        self.voice_lbl = QLabel()
        self.lag_lbl = QLabel()
        self.timing_lbl = QLabel()
        self.timing_lbl.setToolTip("Average time each stage took over the last few lines")
        sb = self.statusBar()
        sb.addWidget(self.route_lbl, 1)
        for w in (self.asr_lbl, self.voice_lbl, self.lag_lbl, self.timing_lbl, self.model_lbl):
            sb.addPermanentWidget(w)

        for keys in ("Ctrl++", "Ctrl+=", "Ctrl+Shift+="):
            QShortcut(QKeySequence(keys), self, activated=lambda: self.zoom(2))
        QShortcut(QKeySequence("Ctrl+-"), self, activated=lambda: self.zoom(-2))

        self._apply_font()
        self._render_state()
        self._update_tts_state()

    def eventFilter(self, obj, ev) -> bool:
        """Single-key shortcuts that never fire while typing in a field."""
        if ev.type() == QEvent.Type.KeyPress and QApplication.activeWindow() is self \
                and not ev.modifiers() & ~Qt.KeyboardModifier.KeypadModifier \
                and not _typing_widget(QApplication.focusWidget()):
            key = ev.key()
            if key == Qt.Key.Key_Space:
                self.toggle_pause()
                return True
            if key == Qt.Key.Key_V:
                self.orig_cb.toggle()
                return True
            if key == Qt.Key.Key_D and self.tts_cb.isEnabled():
                self.tts_cb.toggle()
                return True
            if key == Qt.Key.Key_O:
                self.overlay_cb.toggle()
                return True
        return super().eventFilter(obj, ev)

    # -------------------------------------------------------------- routing
    def _open_router(self) -> None:
        from ..audio.routing import AudioRouter

        self.router = AudioRouter(self.s.virtual_sink_name, self.s.output_sink, on_change=self.bridge.route.emit)
        try:
            ok = self.router.open(passthrough=self.s.passthrough_enabled)
        except Exception as exc:     # pactl missing etc.
            log.error("Audio routing unavailable: %s", exc)
            self.router.error, ok = str(exc), False
        if not ok:
            self.statusBar().showMessage(
                f"The virtual output device could not be created ({self.router.error}). "
                "Captions will follow everything the default output plays; the voice is disabled.", 15000)

    def _on_route(self) -> None:
        if self.input_file:
            self.route_lbl.setText(f"● File: {self.input_file}")
            return
        if not self.router:
            return
        self.route_lbl.setText(f"● {self.router.describe()}")
        if self.pipeline:
            self.pipeline.set_output_sink(self.router.output_sink)

    # ------------------------------------------------------------ pipeline
    def toggle_running(self) -> None:
        if self.pipeline and self.pipeline.running:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        if (self.pipeline and self.pipeline.running) or self._stopping:
            return
        self._save()
        cb = PipelineCallbacks(
            on_status=self.bridge.status.emit,
            on_caption=self.bridge.caption.emit,
            on_speaker=self.bridge.speaker.emit,
            on_error=self.bridge.error.emit,
            on_state=self.bridge.state.emit,
        )
        self.voice_pool.pool = list(self.s.voice_pool)
        transcript = self.transcript_factory() if self.transcript_factory else None
        self.pipeline = Pipeline(self.s, cb, self.input_file, voice_pool=self.voice_pool,
                                 router=self.router, transcript=transcript)
        self._apply_think()
        self.pipeline.start()
        self.start_btn.setText("■ Stop")
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("❚❚ Pause")

    def stop(self) -> None:
        p = self.pipeline
        if not p or not p.running or self._stopping:
            return
        self._stopping = True
        self.start_btn.setEnabled(False)
        self.start_btn.setText("Stopping…")
        threading.Thread(target=p.stop, name="stop", daemon=True).start()

    def restart(self) -> None:
        """Apply settings that need a fresh pipeline. The virtual output stays up, so the call stays audible."""
        if self.pipeline and self.pipeline.running:
            self._restart_pending = True
            self.stop()

    def toggle_pause(self) -> None:
        if not (self.pipeline and self.pipeline.running):
            return
        paused = not self.pipeline.paused
        self.pipeline.set_paused(paused)
        self.pause_btn.setText("▶ Resume" if paused else "❚❚ Pause")

    def handle_external(self, cmd: str) -> None:
        """Commands from another launch / the toggle shortcut (see main.py)."""
        if cmd == "toggle":
            self.toggle_running()
        elif cmd == "start-voice":
            if not self.tts_cb.isChecked() and self.tts_cb.isEnabled():
                self.tts_cb.setChecked(True)
            self.start()
        if cmd in ("raise", "toggle", "start-voice"):
            self.showNormal()
            self.raise_()
            self.activateWindow()

    def _on_status(self, text: str) -> None:
        if text == "Stopped":
            self._stopping = False
            self.start_btn.setText("▶ Start")
            self.start_btn.setEnabled(True)
            self.pause_btn.setEnabled(False)
            self.pause_btn.setText("❚❚ Pause")
            self._state.update(asr="stopped", lag="", device="", timing="")
            if self.pipeline and self.pipeline.voice_failed:
                self._state["voice"] = "off"
            self._render_state()
            if self._restart_pending:
                self._restart_pending = False
                QTimer.singleShot(100, self.start)
            return
        self.statusBar().showMessage(text, 6000)

    def _on_state(self, part: str, text: str) -> None:
        self._state[part] = text
        self._render_state()

    def _render_state(self) -> None:
        st = self._state
        if st["device"]:
            self.asr_lbl.setText(f"Speech: {st['asr']} · <b>{html.escape(st['device'])}</b>")
            self.asr_lbl.setStyleSheet("color: #d32f2f;")
            self.asr_lbl.setToolTip("Whisper could not use the GPU. Free GPU memory (close other GPU "
                                    "programs or Ollama models), then press Stop and Start.")
        else:
            self.asr_lbl.setText(f"Speech: {st['asr']}")
            self.asr_lbl.setStyleSheet("")
            self.asr_lbl.setToolTip("")
        self.timing_lbl.setText(st["timing"].capitalize() if st["timing"] else "")
        self.voice_lbl.setText(f"Voice: {st['voice']}")
        self.lag_lbl.setText(f"Delay {st['lag']} s" if st["lag"] else "")
        mt = st["mt"]
        model = self.s.ollama_model or "(no model)"
        extra = f" ({mt})" if mt and mt != model else ""
        self.model_lbl.setText(f"Translating with: {model}{extra}")

    def _on_error(self, msg: str) -> None:
        log.error(msg)
        self.statusBar().showMessage(msg, 10000)
        if msg.startswith("Startup failed"):
            self._notify_failure(msg)

    def _notify_failure(self, msg: str) -> None:
        from ..instance import notify

        notify("Captions could not start", msg)       # only when launched without a terminal
        if self.isVisible():
            QMessageBox.warning(self, "Call Translator", msg)

    def _on_speaker(self, key: str) -> None:
        self.speakers.add_speaker(key)

    def _on_caption(self, cap: Caption, final: bool) -> None:
        for mid in cap.merged_ids:       # lines joined into this one while catching up
            self._captions.pop(mid, None)
        self._captions[cap.utterance_id] = cap
        if len(self._captions) > MAX_LOG:
            for k in list(self._captions)[: len(self._captions) - MAX_LOG]:
                del self._captions[k]
        self._render_log()
        if self.s.overlay_enabled:
            self.overlay.show_caption(cap)

    def _render_log(self) -> None:
        rows = []
        show_orig = self.s.show_original
        for c in self._captions.values():
            name = html.escape(self.speakers.name_for(c.speaker_id))
            color = speaker_color(c.speaker_id)
            lang = LANGUAGES.get(c.language, c.language)
            head = (f"<span style='color:{color}; font-weight:600'>{name}</span> "
                    f"<span style='color:gray; font-size:small'>[{lang}]{_timing_text(c)}</span>")
            original = html.escape(c.original)
            if c.translation is None:          # already in the caption language
                body = original
            elif c.translation:
                body = html.escape(c.translation)
                if show_orig:
                    body += f"<br><span style='color:gray'>{original}</span>"
            elif c.failed:
                body = f"{original} <i style='color:gray'>(not translated: Ollama unavailable)</i>"
            else:
                body = (f"<span style='color:gray'>{original}</span> " if show_orig else "") + \
                       "<i style='color:gray'>translating…</i>"
            if c.thinking:
                body += self._thinking_html(c)
            rows.append(f"<p style='margin:4px 0 10px 0'>{head}<br>{body}</p>")
        sb = self.log_view.verticalScrollBar()
        pos = sb.value()
        at_bottom = pos >= sb.maximum() - 4
        self.log_view.setHtml("".join(rows))
        sb.setValue(sb.maximum() if at_bottom else pos)

    def _thinking_html(self, c: Caption) -> str:
        link = "<a href='think:{}' style='color:gray; text-decoration:none'>{} reasoning</a>"
        if c.utterance_id not in self._open_thinking:
            return "<br><span style='font-size:small'>" + link.format(c.utterance_id, "▸") + "</span>"
        text = html.escape(c.thinking).replace("\n", "<br>")
        return ("<br><span style='font-size:small'>" + link.format(c.utterance_id, "▾") +
                f"<br><span style='color:gray'>{text}</span></span>")

    def _on_log_link(self, url) -> None:
        if url.scheme() != "think":
            return
        try:
            uid = int(url.path())
        except ValueError:
            return
        self._open_thinking ^= {uid}
        self._render_log()

    def _clear(self) -> None:
        self._captions.clear()
        self._open_thinking.clear()
        self._render_log()
        self.overlay.clear()

    # -------------------------------------------------------------- models
    def refresh_models(self) -> None:
        url = self.s.ollama_url

        def work():
            try:
                result = (list_models(url), "")
            except OllamaError as exc:
                result = ([], str(exc))
            try:
                self.bridge.models.emit(*result)
            except RuntimeError:  # window closed while we were waiting
                pass

        threading.Thread(target=work, daemon=True).start()

    def _on_models(self, models: list, err: str) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if self.s.ollama_model and self.s.ollama_model not in models:
            self.model_combo.addItem(self.s.ollama_model)
        if not self.s.ollama_model and models:
            self.s.ollama_model = preferred_model(models, self.s.resolved_hardware().key)
        self.model_combo.setCurrentText(self.s.ollama_model)
        self.model_combo.blockSignals(False)
        self._render_state()
        self._check_thinking()
        if err:
            self.statusBar().showMessage(err + " (is `ollama serve` running?)", 10000)

    def _model_changed(self, model: str) -> None:
        if not model:
            return
        self.s.ollama_model = model
        if self.pipeline and self.pipeline.running:
            self.pipeline.set_model(model)
        self._render_state()
        self._check_thinking()
        self._save_soon()

    # ------------------------------------------------------------ thinking
    def _check_thinking(self) -> None:
        """Ask Ollama (off the GUI thread) whether the chosen model has a thinking mode."""
        url, model = self.s.ollama_url, self.s.ollama_model
        self.think_cb.setEnabled(False)
        if not model:
            self.think_cb.setToolTip("Choose a model first")
            return
        self.think_cb.setToolTip("Checking whether this model has a thinking mode…")

        def work():
            caps = model_capabilities(url, model)
            try:
                self.bridge.think_caps.emit(model, caps)
            except RuntimeError:  # window closed while we were waiting
                pass

        threading.Thread(target=work, daemon=True).start()

    def _on_think_caps(self, model: str, caps) -> None:
        if model != self.s.ollama_model:      # the model changed while we were asking
            return
        if caps is None:
            self.think_cb.setEnabled(True)
            self.think_cb.setToolTip("Let the model reason before translating (slower). "
                                     "Ollama did not say whether this model can think; "
                                     "the setting is ignored if it cannot.")
        elif "thinking" in caps:
            self.think_cb.setEnabled(True)
            self.think_cb.setToolTip("Let the model reason before translating: may be more accurate, "
                                     "but slower. Click \"▸ reasoning\" under a caption to read it.")
        else:
            self.think_cb.setEnabled(False)
            self.think_cb.setToolTip(f"{model} has no thinking mode")
        self._apply_think()

    def _think_toggled(self, on: bool) -> None:
        self.s.ollama_think = on
        self._apply_think()
        self._save_soon()

    def _apply_think(self) -> None:
        if self.pipeline:
            self.pipeline.set_think(self.think_cb.isChecked() and self.think_cb.isEnabled())

    # ------------------------------------------------------------ toggles
    def _target_changed(self, _i: int) -> None:
        code = self.target_combo.currentData()
        self.s.target_language = code
        if self.pipeline:
            self.pipeline.set_target_language(code)
        self._update_tts_state()
        self._save_soon()

    def _update_tts_state(self) -> None:
        allowed = self.s.target_language == TTS_LANGUAGE
        self.tts_cb.setEnabled(allowed)
        self.tts_cb.setToolTip("Read translations aloud (key D)" if allowed
                               else "Speech output is English only; captions still work.")

    def _tts_toggled(self, on: bool) -> None:
        self.s.tts_enabled = on
        if self.pipeline:
            self.pipeline.set_tts_enabled(on)
        else:
            self._state["voice"] = "on" if on else "off"
            self._render_state()
        if on and not available_voices(self.s.piper_voices_dir):
            self.statusBar().showMessage("No Piper voices found. Run scripts/download_voices.py", 10000)
        self._save_soon()

    def _show_original_toggled(self, on: bool) -> None:
        self.s.show_original = on
        self._render_log()
        self.overlay.apply_settings()
        self._save_soon()

    def _overlay_toggled(self, on: bool) -> None:
        self.s.overlay_enabled = on
        self.overlay.setVisible(on)
        self._save_soon()

    def _overlay_position(self, pos: str) -> None:
        self.overlay.set_position(pos)
        self._save_soon()

    def _on_overlay_dragged(self, pos: str) -> None:
        self.overlay_pos.blockSignals(True)
        self.overlay_pos.setCurrentIndex(self.overlay_pos.findData(pos))
        self.overlay_pos.blockSignals(False)
        self._save_soon()

    def zoom(self, step: int) -> None:
        self.s.log_font_pt = max(8, min(40, self.s.log_font_pt + (1 if step > 0 else -1)))
        self.s.overlay_font_pt = max(10, min(60, self.s.overlay_font_pt + step))
        self._apply_font()
        self.overlay.apply_settings()
        self._save_soon()

    def _apply_font(self) -> None:
        self.log_view.setStyleSheet(f"font-size: {self.s.log_font_pt}pt;")

    def _context_changed(self, text: str) -> None:
        self.s.call_context = text.strip()   # read by the pipeline for every new line
        self._save_soon()

    # ------------------------------------------------------------ speakers
    def _names_changed(self) -> None:
        self._render_log()
        self.overlay.apply_settings()
        self._save_soon()

    def _speaker_renamed(self, key: str, name: str) -> None:
        if self.pipeline and self.pipeline.running and self.pipeline.transcript:
            self.pipeline.transcript.note(f"{key} is now called {name or key}")

    def _voice_changed(self, speaker: str, voice: str) -> None:
        self.voice_pool.set_override(speaker, voice)
        self._save_soon()

    def _voices(self) -> list[str]:
        return available_voices(self.s.piper_voices_dir)

    def _preview_voice(self, voice: str, text: str) -> None:
        try:
            from ..audio.playback import SinkPlayer
            from ..audio.routing import default_sink

            if self._preview_engine is None or str(self._preview_engine.voices_dir) != self.s.piper_voices_dir:
                self._preview_engine = PiperEngine(self.s.piper_voices_dir)
            pcm, rate = self._preview_engine.synthesize(text, voice, self.s.tts_speed)
            sink = (self.router.output_sink if self.router and self.router.output_sink
                    else (self.s.output_sink or default_sink()))
            player = SinkPlayer(sink, self.s.voice_volume)
            heard = player.play(pcm, rate)
            time.sleep(max(0.0, heard - time.monotonic()) + 0.2)
            player.close()
        except Exception as exc:
            self.bridge.error.emit(f"Voice preview failed: {exc}")

    # ------------------------------------------------------------ panels
    def open_sound(self) -> None:
        from .sound_panel import SoundPanel

        if self.sound_panel is None:
            self.sound_panel = SoundPanel(self.s, self.router, self)
            self.sound_panel.changed.connect(self._save_soon)
            self.sound_panel.duck_changed.connect(self._duck_changed)
            self.sound_panel.voice_volume_changed.connect(
                lambda v: self.pipeline.set_voice_volume(v) if self.pipeline else None)
        self.sound_panel.show()
        self.sound_panel.raise_()

    def _duck_changed(self) -> None:
        if self.pipeline and self.pipeline.ducker:
            d = self.pipeline.ducker
            d.mode, d.release_s = self.s.duck_mode, self.s.duck_release_s
            self.pipeline.set_duck_volume(self.s.duck_volume)

    def open_settings(self) -> None:
        before = {k: getattr(self.s, k) for k in RESTART_KEYS}
        old_url = self.s.ollama_url
        dlg = SettingsDialog(self.s, self)
        if not dlg.exec():
            return
        self.voice_pool.pool = list(self.s.voice_pool)
        self.overlay.apply_settings()
        self.speakers.refresh_voices()
        self._apply_font()
        if self.s.ollama_url != old_url:
            self.refresh_models()
        changed = [k for k in RESTART_KEYS if getattr(self.s, k) != before[k]]
        if "virtual_sink_name" in changed and self.router and not self.input_file:
            self.router.close()
            self.router = None
            self._open_router()
            self._on_route()
            if self.sound_panel:
                self.sound_panel.router = self.router
        self._save()
        if changed and self.pipeline and self.pipeline.running:
            self.statusBar().showMessage("Restarting captions to apply the new settings…", 5000)
            self.restart()

    def _save_soon(self) -> None:
        self._save_timer.start()

    def _save(self) -> None:
        try:
            self.s.save()
        except Exception as exc:
            log.warning("Could not save settings: %s", exc)

    def closeEvent(self, ev) -> None:
        self._save()
        QApplication.instance().removeEventFilter(self)
        if self.pipeline and self.pipeline.running:
            self.pipeline.stop()
        if self.router:
            self.router.close()
        self.overlay.close()
        if self.sound_panel:
            self.sound_panel.close()
        super().closeEvent(ev)
