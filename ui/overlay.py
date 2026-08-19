"""Frameless always-on-top HUD.

Sits over the game so the count is readable without alt-tabbing. Drag anywhere
on it to move; it remembers its position in the config.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QMouseEvent
from PyQt6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget,
)

from counter.counting import CountSnapshot

HOT = "#4ade80"      # count is in the player's favour
WARM = "#fbbf24"
COLD = "#94a3b8"
BAD = "#f87171"


def count_colour(true_count: float) -> str:
    if true_count >= 3:
        return HOT
    if true_count >= 1:
        return WARM
    if true_count <= -2:
        return BAD
    return COLD


class Overlay(QWidget):
    closed = pyqtSignal()
    moved = pyqtSignal(int, int)

    def __init__(self, opacity: float = 0.9, scale: float = 1.0) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowOpacity(opacity)
        self._drag_offset: Optional[QPoint] = None
        self._scale = scale
        self._build()

    # -- construction --------------------------------------------------

    def _build(self) -> None:
        s = self._scale
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.panel = QFrame()
        self.panel.setObjectName("panel")
        self.panel.setStyleSheet(f"""
            QFrame#panel {{
                background-color: rgba(14, 18, 26, 235);
                border: 1px solid rgba(120, 140, 170, 90);
                border-radius: {int(14 * s)}px;
            }}
            QLabel {{ color: #e2e8f0; }}
            QLabel#caption {{ color: #7c8aa0; font-size: {int(10 * s)}px;
                              letter-spacing: 1px; }}
            QProgressBar {{
                background: rgba(255,255,255,18); border: none;
                border-radius: {int(3 * s)}px; height: {int(6 * s)}px;
            }}
            QProgressBar::chunk {{ background: #38bdf8; border-radius: {int(3 * s)}px; }}
        """)
        outer.addWidget(self.panel)

        grid = QGridLayout(self.panel)
        grid.setContentsMargins(int(16 * s), int(12 * s), int(16 * s), int(12 * s))
        grid.setHorizontalSpacing(int(20 * s))
        grid.setVerticalSpacing(int(2 * s))

        def caption(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setObjectName("caption")
            return lbl

        def big(size: int) -> QLabel:
            lbl = QLabel("—")
            f = QFont("Consolas" if self.font().family() else "", int(size * s))
            f.setBold(True)
            lbl.setFont(f)
            return lbl

        self.tc_value = big(34)
        self.rc_value = big(20)
        self.bet_value = big(20)

        grid.addWidget(caption("TRUE COUNT"), 0, 0)
        grid.addWidget(self.tc_value, 1, 0)
        grid.addWidget(caption("RUNNING"), 0, 1)
        grid.addWidget(self.rc_value, 1, 1)
        grid.addWidget(caption("BET"), 0, 2)
        grid.addWidget(self.bet_value, 1, 2)

        self.decks_label = QLabel("— decks left")
        self.decks_label.setStyleSheet(f"color:#94a3b8; font-size:{int(11 * s)}px;")
        self.edge_label = QLabel("edge —")
        self.edge_label.setStyleSheet(f"color:#94a3b8; font-size:{int(11 * s)}px;")

        row = QHBoxLayout()
        row.setSpacing(int(14 * s))
        row.addWidget(self.decks_label)
        row.addWidget(self.edge_label)
        row.addStretch(1)
        grid.addLayout(row, 2, 0, 1, 3)

        self.pen_bar = QProgressBar()
        self.pen_bar.setRange(0, 100)
        self.pen_bar.setTextVisible(False)
        grid.addWidget(self.pen_bar, 3, 0, 1, 3)

        # The move matters more than any number while a hand is live, so it
        # gets its own row across the width of the panel.
        self.move_label = QLabel("—")
        mf = QFont("", int(20 * s))
        mf.setBold(True)
        self.move_label.setFont(mf)
        self.move_label.setStyleSheet("color:#6b7a8d;")
        grid.addWidget(self.move_label, 4, 0, 1, 3)

        self.status_label = QLabel("idle")
        self.status_label.setStyleSheet(f"color:#64748b; font-size:{int(10 * s)}px;")
        grid.addWidget(self.status_label, 5, 0, 1, 3)

        self.setMinimumWidth(int(300 * s))

    # -- updates -------------------------------------------------------

    def apply_snapshot(self, snap: CountSnapshot) -> None:
        colour = count_colour(snap.true_count)
        self.tc_value.setText(f"{snap.true_count:+.1f}")
        self.tc_value.setStyleSheet(f"color:{colour};")
        self.rc_value.setText(f"{snap.running_count:+.1f}".rstrip("0").rstrip("."))

        if snap.bet_units == 0:
            self.bet_value.setText("SIT")
            self.bet_value.setStyleSheet(f"color:{BAD};")
        else:
            self.bet_value.setText(f"{snap.bet_units}u")
            self.bet_value.setStyleSheet(f"color:{colour};")

        self.decks_label.setText(f"{snap.decks_remaining:.2f} decks left")
        edge_colour = HOT if snap.advantage_pct > 0 else COLD
        self.edge_label.setText(f"edge {snap.advantage_pct:+.2f}%")
        self.edge_label.setStyleSheet(f"color:{edge_colour}; font-size:11px;")
        self.pen_bar.setValue(int(snap.penetration * 100))

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def set_move(self, action: Optional[str], colour: str = "#6b7a8d") -> None:
        self.move_label.setText((action or "—").upper())
        self.move_label.setStyleSheet(f"color:{colour};")

    def set_click_through(self, enabled: bool) -> None:
        flags = self.windowFlags()
        if enabled:
            flags |= Qt.WindowType.WindowTransparentForInput
        else:
            flags &= ~Qt.WindowType.WindowTransparentForInput
        was_visible = self.isVisible()
        self.setWindowFlags(flags)
        if was_visible:
            self.show()

    # -- dragging ------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            self.moved.emit(self.x(), self.y())

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)
