"""Always-on-top, click-through-free caption overlay.

Frameless, translucent, never takes focus. Drag it with the mouse and it snaps
to the top or bottom of the screen (whichever half you drop it in).
"""
from __future__ import annotations

import html

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..config import Settings
from ..events import Caption


class CaptionOverlay(QWidget):
    position_changed = Signal(str)  # "top" | "bottom"

    def __init__(self, settings: Settings, name_for, color_for):
        super().__init__(None)
        self.s = settings
        self._name_for = name_for
        self._color_for = color_for
        self._lines: list[Caption] = []
        self._drag_offset: QPoint | None = None

        self.setWindowTitle("Captions")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        self.label = QLabel(self)
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 12, 24, 12)
        lay.addWidget(self.label)
        self.apply_settings()

    # ------------------------------------------------------------- content
    def apply_settings(self) -> None:
        self.label.setStyleSheet(f"color: white; font-size: {self.s.overlay_font_pt}pt;")
        self._render()

    def show_caption(self, cap: Caption) -> None:
        if cap.merged_ids:
            self._lines = [c for c in self._lines if c.utterance_id not in cap.merged_ids]
        for i, c in enumerate(self._lines):
            if c.utterance_id == cap.utterance_id:
                self._lines[i] = cap
                break
        else:
            self._lines.append(cap)
        self._lines = self._lines[-max(1, self.s.overlay_lines):]
        self._render()

    def clear(self) -> None:
        self._lines.clear()
        self._render()

    def _render(self) -> None:
        if not self._lines:
            self.label.setText("<i style='color:#bbb'>Captions will appear here</i>")
        else:
            small = max(8, int(self.s.overlay_font_pt * 0.7))
            blocks = []
            for c in self._lines:
                name = html.escape(self._name_for(c.speaker_id))
                color = self._color_for(c.speaker_id)
                main = c.translation if c.translation else c.original
                pending = c.translation == "" and not c.failed
                parts = [f"<span style='color:{color}; font-weight:600'>{name}:</span> "
                         f"{html.escape(main) if not pending else '<i>…</i>'}"]
                if self.s.show_original and c.translation is not None:
                    parts.append(f"<div style='font-size:{small}pt; color:#ccc'>{html.escape(c.original)}</div>")
                blocks.append("".join(parts))
            self.label.setText("<div style='margin-bottom:6px'></div>".join(blocks))
        self._reposition()

    # ------------------------------------------------------------ geometry
    def set_position(self, pos: str) -> None:
        self.s.overlay_position = pos
        self._reposition()

    def _reposition(self) -> None:
        screen = self.screen() or QGuiApplication.primaryScreen()
        geo = screen.availableGeometry()
        width = int(geo.width() * 0.8)
        self.setFixedWidth(width)
        self.adjustSize()
        x = geo.x() + (geo.width() - width) // 2
        margin = 40
        y = geo.y() + margin if self.s.overlay_position == "top" else geo.bottom() - self.height() - margin
        self.move(x, y)

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(0, 0, 0, int(255 * self.s.overlay_opacity)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(self.rect(), 14, 14)

    # ---------------------------------------------------- drag to top/bottom
    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = ev.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, ev) -> None:
        if self._drag_offset is not None:
            self.move(ev.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, _ev) -> None:
        if self._drag_offset is None:
            return
        self._drag_offset = None
        geo = (self.screen() or QGuiApplication.primaryScreen()).availableGeometry()
        pos = "top" if self.geometry().center().y() < geo.center().y() else "bottom"
        self.set_position(pos)
        self.position_changed.emit(pos)
