"""The Sound panel: where you hear the call, which apps are sent to the translator,
and how loud the original and the voice are. Changes apply immediately."""
from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QSlider, QVBoxLayout, QWidget)

from ..config import Settings

log = logging.getLogger(__name__)


def _slider(lo: int, hi: int, value: int, fmt) -> tuple[QSlider, QWidget]:
    sl = QSlider(Qt.Orientation.Horizontal)
    sl.setRange(lo, hi)
    sl.setValue(value)
    lbl = QLabel()
    lbl.setMinimumWidth(48)
    sl.valueChanged.connect(lambda v: lbl.setText(fmt(v)))
    lbl.setText(fmt(value))
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.addWidget(sl, 1)
    h.addWidget(lbl)
    return sl, w


class SoundPanel(QDialog):
    changed = Signal()            # a setting changed: save it
    output_changed = Signal(str)  # "" = system default
    duck_changed = Signal()
    voice_volume_changed = Signal(float)

    def __init__(self, settings: Settings, router, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sound")
        self.setModal(False)
        self.resize(620, 540)
        self.s = settings
        self.router = router
        self._shown: list | None = None

        intro = QLabel("Only sound sent to <b>CallTranslator-Input</b> is captioned. Choose it as the speaker "
                       "in your call app, or tick the app below while it is playing. Everything else plays "
                       "as usual.")
        intro.setWordWrap(True)

        form = QFormLayout()
        self.output = QComboBox()
        self._fill_outputs()
        self.output.currentIndexChanged.connect(self._output_picked)
        form.addRow("Play on", self.output)

        self.passthrough = QCheckBox("Play the original call audio here")
        self.passthrough.setChecked(settings.passthrough_enabled)
        self.passthrough.toggled.connect(self._passthrough_toggled)
        form.addRow("", self.passthrough)

        self.apps = QListWidget()
        self.apps.setMinimumHeight(120)
        self.apps.itemChanged.connect(self._app_toggled)
        form.addRow("Playing now", self.apps)

        self.duck, duck_row = _slider(0, 100, settings.duck_volume, lambda v: "Muted" if v == 0 else f"{v}%")
        self.duck.valueChanged.connect(self._duck_volume)
        form.addRow("Original sound while the voice speaks", duck_row)

        self.duck_mode = QComboBox()
        self.duck_mode.addItem("Only for speech that isn't English", "foreign")
        self.duck_mode.addItem("Whenever the voice is on", "voice")
        self.duck_mode.setCurrentIndex(max(0, self.duck_mode.findData(settings.duck_mode)))
        self.duck_mode.currentIndexChanged.connect(self._duck_mode)
        form.addRow("Turn the original down", self.duck_mode)

        self.release = QDoubleSpinBox()
        self.release.setRange(0.5, 20.0)
        self.release.setSuffix(" s")
        self.release.setValue(settings.duck_release_s)
        self.release.valueChanged.connect(self._release)
        form.addRow("Back to full volume after", self.release)

        self.voice, voice_row = _slider(0, 150, int(round(settings.voice_volume * 100)), lambda v: f"{v}%")
        self.voice.valueChanged.connect(self._voice_volume)
        form.addRow("Voice volume", voice_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addLayout(form)
        lay.addWidget(buttons)

        self._timer = QTimer(self, interval=1000, timeout=self.refresh_apps)
        self.refresh_apps()
        self._timer.start()

    # ---------------------------------------------------------------- outputs
    def _fill_outputs(self) -> None:
        self.output.blockSignals(True)
        self.output.clear()
        try:
            from ..audio.routing import default_sink, list_sinks

            sinks = [s for s in list_sinks() if s.name != self.s.virtual_sink_name]
            d = default_sink()
        except Exception as exc:
            log.warning("Cannot list outputs: %s", exc)
            sinks, d = [], ""
        label = next((s.description for s in sinks if s.name == d), "")
        self.output.addItem(f"System default ({label})" if label else "System default", "")
        for s in sinks:
            self.output.addItem(s.description, s.name)
        self.output.setCurrentIndex(max(0, self.output.findData(self.s.output_sink)))
        self.output.blockSignals(False)

    def _output_picked(self, _i: int) -> None:
        name = self.output.currentData() or ""
        self.s.output_sink = name
        if self.router:
            self.router.set_output(name)
        self.output_changed.emit(name)
        self.changed.emit()

    def _passthrough_toggled(self, on: bool) -> None:
        self.s.passthrough_enabled = on
        if self.router:
            self.router.set_passthrough(on)
        self.changed.emit()

    # ------------------------------------------------------------------- apps
    def refresh_apps(self) -> None:
        apps = self.router.playing_apps() if self.router and self.router.ok else []
        sig = [(a.index, a.name, a.detail, a.on_translator) for a in apps]
        if sig == self._shown:
            return
        self._shown = sig
        self.apps.blockSignals(True)
        self.apps.clear()
        if not (self.router and self.router.ok):
            self._note("The virtual output device is not available.")
        elif not apps:
            self._note("Nothing is playing sound right now.")
        for a in apps:
            text = f"Send to translator:  {a.name}" + (f"  ({a.detail[:40]})" if a.detail else "")
            it = QListWidgetItem(text)
            it.setData(Qt.ItemDataRole.UserRole, a.index)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if a.on_translator else Qt.CheckState.Unchecked)
            self.apps.addItem(it)
        self.apps.blockSignals(False)

    def _note(self, text: str) -> None:
        it = QListWidgetItem(text)
        it.setFlags(Qt.ItemFlag.NoItemFlags)
        self.apps.addItem(it)

    def _app_toggled(self, item: QListWidgetItem) -> None:
        index = item.data(Qt.ItemDataRole.UserRole)
        if index is None or not self.router:
            return
        self.router.move_app(int(index), item.checkState() == Qt.CheckState.Checked)
        self._shown = None
        self.refresh_apps()

    # ----------------------------------------------------------------- levels
    def _duck_volume(self, v: int) -> None:
        self.s.duck_volume = v
        self.duck_changed.emit()
        self.changed.emit()

    def _duck_mode(self, _i: int) -> None:
        self.s.duck_mode = self.duck_mode.currentData()
        self.duck_changed.emit()
        self.changed.emit()

    def _release(self, v: float) -> None:
        self.s.duck_release_s = v
        self.duck_changed.emit()
        self.changed.emit()

    def _voice_volume(self, v: int) -> None:
        self.s.voice_volume = v / 100
        self.voice_volume_changed.emit(v / 100)
        self.changed.emit()

    def closeEvent(self, ev) -> None:
        self._timer.stop()
        super().closeEvent(ev)

    def showEvent(self, ev) -> None:
        self._fill_outputs()
        self._shown = None
        self.refresh_apps()
        self._timer.start()
        super().showEvent(ev)
