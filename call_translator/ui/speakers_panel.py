"""Speaker panel: rename detected speakers and pick their TTS voice."""
from __future__ import annotations

import threading

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPushButton, QTableWidget, QVBoxLayout, QWidget)

from ..config import Settings, SpeakerOverride

PALETTE = ["#4FC3F7", "#FFB74D", "#81C784", "#F06292", "#BA68C8", "#FFD54F", "#4DB6AC", "#E57373"]


def speaker_color(key: str) -> str:
    try:
        n = int(key.split()[-1]) - 1
    except ValueError:
        n = abs(hash(key))
    return PALETTE[n % len(PALETTE)]


class SpeakersPanel(QWidget):
    changed = Signal()                 # names changed -> re-render captions
    renamed = Signal(str, str)         # speaker key, new name
    voice_changed = Signal(str, str)   # speaker, voice ("" = automatic)

    def __init__(self, settings: Settings, available_voices, auto_voice_for, preview):
        super().__init__()
        self.s = settings
        self._available_voices = available_voices   # () -> list[str]
        self._auto_voice_for = auto_voice_for       # (speaker) -> str | None
        self._preview = preview                     # (voice, text) -> None
        self._rows: dict[str, int] = {}

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Detected", "Name", "Voice"])
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 95)
        self.table.setColumnWidth(1, 120)

        hint = QLabel("Speakers appear here as they talk. Names and voices are saved "
                      "and reused in the next session in the same order of detection.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray;")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        title = QLabel("<b>Speakers</b>")
        lay.addWidget(title)
        lay.addWidget(self.table)
        lay.addWidget(hint)

        for key in sorted(self.s.speakers, key=_speaker_sort):
            self.add_speaker(key)

    def name_for(self, key: str) -> str:
        o = self.s.speakers.get(key)
        return o.name if o and o.name else key

    def add_speaker(self, key: str) -> None:
        if key in self._rows:
            self._refresh_voice_combo(key)
            return
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._rows[key] = row

        tag = QLabel(f"<span style='color:{speaker_color(key)}'>●</span> {key}")
        self.table.setCellWidget(row, 0, tag)

        name = QLineEdit(self.s.speakers.get(key, SpeakerOverride()).name)
        name.setPlaceholderText(key)
        name.editingFinished.connect(lambda k=key, w=name: self._set_name(k, w.text()))
        self.table.setCellWidget(row, 1, name)

        cell = QWidget()
        h = QHBoxLayout(cell)
        h.setContentsMargins(0, 0, 0, 0)
        combo = QComboBox()
        combo.setObjectName("voice")
        h.addWidget(combo, 1)
        play = QPushButton("▶")
        play.setToolTip("Preview this voice")
        play.setFixedWidth(32)
        play.clicked.connect(lambda _=False, k=key: self._do_preview(k))
        h.addWidget(play)
        self.table.setCellWidget(row, 2, cell)
        self._refresh_voice_combo(key)
        combo.currentIndexChanged.connect(lambda _i, k=key, c=combo: self._set_voice(k, c.currentData()))

    def refresh_voices(self) -> None:
        for key in self._rows:
            self._refresh_voice_combo(key)

    def _combo(self, key: str) -> QComboBox:
        return self.table.cellWidget(self._rows[key], 2).findChild(QComboBox, "voice")

    def _refresh_voice_combo(self, key: str) -> None:
        combo = self._combo(key)
        combo.blockSignals(True)
        combo.clear()
        auto = self._auto_voice_for(key)
        combo.addItem(f"Automatic ({auto})" if auto else "Automatic", "")
        for v in self._available_voices():
            combo.addItem(v, v)
        current = self.s.speakers.get(key, SpeakerOverride()).voice
        idx = combo.findData(current) if current else 0
        combo.setCurrentIndex(max(0, idx))
        combo.blockSignals(False)

    def _set_name(self, key: str, name: str) -> None:
        o = self.s.speakers.setdefault(key, SpeakerOverride())
        if o.name == name.strip():
            return
        o.name = name.strip()
        self.changed.emit()
        self.renamed.emit(key, o.name)

    def _set_voice(self, key: str, voice: str) -> None:
        self.s.speakers.setdefault(key, SpeakerOverride()).voice = voice or ""
        self.voice_changed.emit(key, voice or "")

    def _do_preview(self, key: str) -> None:
        voice = self._combo(key).currentData() or self._auto_voice_for(key)
        if voice:
            text = f"Hello, this is the voice for {self.name_for(key)}."
            threading.Thread(target=self._preview, args=(voice, text), daemon=True).start()


def _speaker_sort(key: str):
    try:
        return int(key.split()[-1])
    except ValueError:
        return 1 << 30
