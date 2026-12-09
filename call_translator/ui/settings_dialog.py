"""Settings dialog. Items marked * apply the next time you press Start."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QPushButton, QSlider, QSpinBox,
                               QTabWidget, QVBoxLayout, QWidget)

from ..config import HARDWARE_PROFILES, LANGUAGES, LATENCY_MODES, Settings, detect_hardware_profile
from ..tts.piper_tts import available_voices


def _combo(items: list[tuple[str, str]], current: str) -> QComboBox:
    c = QComboBox()
    for data, label in items:
        c.addItem(label, data)
    i = c.findData(current)
    c.setCurrentIndex(max(0, i))
    return c


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(560, 520)
        self.s = settings
        tabs = QTabWidget()

        # --- Performance -------------------------------------------------
        perf = QFormLayout()
        detected = HARDWARE_PROFILES[detect_hardware_profile()].label
        self.hw = _combo([("auto", f"Auto-detect (→ {detected})")] +
                         [(k, p.label) for k, p in HARDWARE_PROFILES.items()], settings.hardware_profile)
        self.hw_note = QLabel()
        self.hw_note.setWordWrap(True)
        self.hw_note.setStyleSheet("color: gray;")
        self.hw.currentIndexChanged.connect(self._update_hw_note)
        self.latency = _combo([(k, m.label) for k, m in LATENCY_MODES.items()], settings.latency_mode)
        self.asr_override = QLineEdit(settings.asr_model_override)
        self.asr_override.setPlaceholderText("leave empty to use the profile's model (e.g. medium, large-v3)")
        self.source = QListWidget()
        self.source.setMaximumHeight(110)
        self.source.setToolTip("Whisper only chooses between the ticked languages. "
                               "Tick none to allow any language.")
        for code, name in LANGUAGES.items():
            it = QListWidgetItem(name)
            it.setData(Qt.ItemDataRole.UserRole, code)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if code in settings.expected_languages
                             else Qt.CheckState.Unchecked)
            self.source.addItem(it)
        perf.addRow("Hardware profile *", self.hw)
        perf.addRow("", self.hw_note)
        perf.addRow("Optimize for", self.latency)
        perf.addRow("Whisper model override *", self.asr_override)
        perf.addRow("Languages spoken", self.source)
        tabs.addTab(_wrap(perf), "Performance")
        self._update_hw_note()

        # --- Translation -------------------------------------------------
        tr = QFormLayout()
        self.ollama_url = QLineEdit(settings.ollama_url)
        self.style = _combo([("documentary", "Documentary / interview (natural)"),
                             ("literal", "Literal")], settings.translation_style)
        self.temp = QDoubleSpinBox()
        self.temp.setRange(0.0, 1.5)
        self.temp.setSingleStep(0.1)
        self.temp.setValue(settings.translation_temperature)
        tr.addRow("Ollama URL *", self.ollama_url)
        tr.addRow("Style *", self.style)
        tr.addRow("Temperature *", self.temp)
        self.keep_loaded = QCheckBox("Keep the model loaded after Stop (uses VRAM)")
        self.keep_loaded.setChecked(settings.keep_model_loaded)
        tr.addRow("", self.keep_loaded)
        self.unload_others = QCheckBox("Unload other Ollama models when captions start (frees GPU memory)")
        self.unload_others.setChecked(settings.unload_other_models)
        self.unload_others.setToolTip("Other models left loaded by Ollama can push speech recognition "
                                      "onto the CPU, which is much slower.")
        tr.addRow("", self.unload_others)
        self.glossary = QLineEdit(settings.glossary_path)
        self.glossary.setPlaceholderText("optional: a text file with lines like  bố trí = placement")
        gbrowse = QPushButton("Browse…")
        gbrowse.clicked.connect(self._browse_glossary)
        grow = QHBoxLayout()
        grow.addWidget(self.glossary, 1)
        grow.addWidget(gbrowse)
        tr.addRow("Glossary file", _row(grow))
        self.whisper_prompt = QLineEdit(settings.whisper_prompt)
        self.whisper_prompt.setPlaceholderText("names and terms, e.g. Nguyễn Văn Thành, Cần Thơ, HTX Tân Phú")
        self.whisper_prompt.setToolTip("Helps speech recognition spell names and terms.")
        tr.addRow("Names and terms", self.whisper_prompt)
        self.gloss_to_whisper = QCheckBox("Also give the glossary's terms to speech recognition")
        self.gloss_to_whisper.setChecked(settings.glossary_in_whisper_prompt)
        tr.addRow("", self.gloss_to_whisper)
        hint = QLabel("These apply to the next line. \"About this call\" is on the main window; "
                      "the model and caption language are chosen there too. The glossary is re-read "
                      "whenever the file changes.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray;")
        tr.addRow(hint)
        tabs.addTab(_wrap(tr), "Translation")

        # --- Speakers ----------------------------------------------------
        sp = QFormLayout()
        self.diar = _combo([("ecapa", "Lightweight (SpeechBrain ECAPA, no token)"),
                            ("pyannote", "pyannote (needs Hugging Face token)"),
                            ("off", "Off (single speaker)")], settings.diarization_backend)
        self.hf_token = QLineEdit(settings.hf_token)
        self.hf_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf_token.setPlaceholderText("hf_… (only for pyannote)")
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.2, 0.9)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(settings.speaker_threshold)
        self.threshold.setToolTip("Higher = splits similar voices into more speakers")
        self.max_spk = QSpinBox()
        self.max_spk.setRange(1, 20)
        self.max_spk.setValue(settings.max_speakers)
        sp.addRow("Speaker detection *", self.diar)
        sp.addRow("Hugging Face token *", self.hf_token)
        sp.addRow("Same-speaker threshold *", self.threshold)
        sp.addRow("Max speakers *", self.max_spk)
        tabs.addTab(_wrap(sp), "Speakers")

        # --- Audio -------------------------------------------------------
        au = QFormLayout()
        self.sink_name = QLineEdit(settings.virtual_sink_name)
        au.addRow("Virtual device name", self.sink_name)
        au.addRow(QLabel("Output device, passthrough, ducking and voice volume are in the Sound panel "
                         "(♪ Sound on the main window)."))
        tabs.addTab(_wrap(au), "Audio")

        # --- TTS ---------------------------------------------------------
        tt = QVBoxLayout()
        f = QFormLayout()
        self.voices_dir = QLineEdit(settings.piper_voices_dir)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        vrow = QHBoxLayout()
        vrow.addWidget(self.voices_dir, 1)
        vrow.addWidget(browse)
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0.5, 2.0)
        self.speed.setSingleStep(0.1)
        self.speed.setValue(settings.tts_speed)
        f.addRow("Piper voices folder", _row(vrow))
        f.addRow("Speaking speed", self.speed)
        self.max_lag = QDoubleSpinBox()
        self.max_lag.setRange(2.0, 30.0)
        self.max_lag.setSuffix(" s")
        self.max_lag.setValue(settings.voice_max_lag)
        self.max_lag.setToolTip("When the voice falls this far behind it skips a line; "
                                "before that it talks up to 35% faster to catch up.")
        f.addRow("Skip lines later than", self.max_lag)
        tt.addLayout(f)
        tt.addWidget(QLabel("Voice pool (speakers get these in order, unless set in the Speakers panel):"))
        self.pool = QListWidget()
        tt.addWidget(self.pool)
        self.voices_dir.editingFinished.connect(self._fill_pool)
        self._fill_pool()
        tabs.addTab(_wrap(tt), "Voices")

        # --- Overlay -----------------------------------------------------
        ov = QFormLayout()
        self.font_pt = QSpinBox()
        self.font_pt.setRange(10, 60)
        self.font_pt.setValue(settings.overlay_font_pt)
        self.opacity = QDoubleSpinBox()
        self.opacity.setRange(0.1, 1.0)
        self.opacity.setSingleStep(0.05)
        self.opacity.setValue(settings.overlay_opacity)
        self.lines = QSpinBox()
        self.lines.setRange(1, 6)
        self.lines.setValue(settings.overlay_lines)
        self.show_orig = QCheckBox("Show the original text under the translation")
        self.show_orig.setChecked(settings.show_original)
        ov.addRow("Font size (pt)", self.font_pt)
        ov.addRow("Background opacity", self.opacity)
        ov.addRow("Lines shown", self.lines)
        ov.addRow("", self.show_orig)
        self.autostart = QCheckBox("Start captions as soon as the app opens")
        self.autostart.setChecked(settings.autostart)
        ov.addRow("", self.autostart)
        keys = QLabel("Keys: Space pause · V show original · D voice · O overlay · Ctrl +/− text size")
        keys.setStyleSheet("color: gray;")
        ov.addRow(keys)
        tabs.addTab(_wrap(ov), "Window")

        # --- Transcripts -------------------------------------------------
        tx = QFormLayout()
        self.save_tx = QCheckBox("Save a transcript of each session")
        self.save_tx.setChecked(settings.save_transcripts)
        self.tx_dir = QLineEdit(settings.transcript_dir)
        self.srt = QCheckBox("Also save subtitles (.srt) with the same timing")
        self.srt.setChecked(settings.write_srt)
        tx.addRow("", self.save_tx)
        tx.addRow("Folder", self.tx_dir)
        tx.addRow("", self.srt)
        note = QLabel("Transcripts contain everything said on the call. One file per Start, "
                      "named by date and time.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        tx.addRow(note)
        tabs.addTab(_wrap(tx), "Transcripts")

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(QLabel("<small>* changing this restarts captions if they are running (takes a few seconds; the call stays audible)</small>"))
        lay.addWidget(buttons)

    def _update_hw_note(self) -> None:
        key = self.hw.currentData()
        p = HARDWARE_PROFILES.get(key if key != "auto" else detect_hardware_profile())
        self.hw_note.setText(f"Whisper {p.asr_model} on {p.asr_device.upper()} ({p.asr_compute_type}). {p.note}")

    def _browse_glossary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Glossary file", self.glossary.text() or "",
                                              "Text files (*.txt);;All files (*)")
        if path:
            self.glossary.setText(path)

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Piper voices folder", self.voices_dir.text())
        if d:
            self.voices_dir.setText(d)
            self._fill_pool()

    def _fill_pool(self) -> None:
        self.pool.clear()
        found = available_voices(self.voices_dir.text())
        ordered = [v for v in self.s.voice_pool if v in found] + [v for v in found if v not in self.s.voice_pool]
        for v in ordered:
            it = QListWidgetItem(v)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if v in self.s.voice_pool else Qt.CheckState.Unchecked)
            self.pool.addItem(it)
        if not found:
            it = QListWidgetItem("No voices found. Run: python scripts/download_voices.py")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.pool.addItem(it)

    def _accept(self) -> None:
        s = self.s
        s.hardware_profile = self.hw.currentData()
        s.latency_mode = self.latency.currentData()
        s.asr_model_override = self.asr_override.text().strip()
        s.expected_languages = [self.source.item(i).data(Qt.ItemDataRole.UserRole)
                                for i in range(self.source.count())
                                if self.source.item(i).checkState() == Qt.CheckState.Checked]
        s.ollama_url = self.ollama_url.text().strip() or "http://localhost:11434"
        s.translation_style = self.style.currentData()
        s.translation_temperature = self.temp.value()
        s.diarization_backend = self.diar.currentData()
        s.hf_token = self.hf_token.text().strip()
        s.speaker_threshold = self.threshold.value()
        s.max_speakers = self.max_spk.value()
        s.virtual_sink_name = self.sink_name.text().strip() or "call_translator"
        s.piper_voices_dir = self.voices_dir.text().strip()
        s.tts_speed = self.speed.value()
        s.voice_max_lag = self.max_lag.value()
        s.keep_model_loaded = self.keep_loaded.isChecked()
        s.unload_other_models = self.unload_others.isChecked()
        s.glossary_path = self.glossary.text().strip()
        s.whisper_prompt = self.whisper_prompt.text().strip()
        s.glossary_in_whisper_prompt = self.gloss_to_whisper.isChecked()
        pool = [self.pool.item(i).text() for i in range(self.pool.count())
                if self.pool.item(i).checkState() == Qt.CheckState.Checked]
        if pool:
            s.voice_pool = pool
        s.overlay_font_pt = self.font_pt.value()
        s.overlay_opacity = self.opacity.value()
        s.overlay_lines = self.lines.value()
        s.show_original = self.show_orig.isChecked()
        s.autostart = self.autostart.isChecked()
        s.save_transcripts = self.save_tx.isChecked()
        s.transcript_dir = self.tx_dir.text().strip() or "~/call-translator"
        s.write_srt = self.srt.isChecked()
        self.accept()


def _wrap(layout) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    return w


def _row(layout) -> QWidget:
    w = QWidget()
    layout.setContentsMargins(0, 0, 0, 0)
    w.setLayout(layout)
    return w
