"""Drag-a-rectangle-on-screen region picker.

Qt reports logical (DPI-scaled) pixels while mss works in physical pixels, so
the chosen rectangle is multiplied by the device pixel ratio of the screen the
selection started on. The Setup tab also exposes the numbers directly, which is
the escape hatch for exotic multi-monitor scaling setups.
"""

from __future__ import annotations

from typing import List, Optional

from PyQt6.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QGuiApplication, QKeyEvent, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import QWidget


class RegionSelector(QWidget):
    """A translucent full-screen overlay that returns a screen rectangle."""

    region_selected = pyqtSignal(object)   # [left, top, width, height] or None

    def __init__(self, dpi_scale: Optional[float] = None) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None
        self._virtual = self._virtual_geometry()
        self.dpi_scale = dpi_scale
        self.setGeometry(self._virtual)

    @staticmethod
    def _virtual_geometry() -> QRect:
        rect = QRect()
        for screen in QGuiApplication.screens():
            rect = rect.united(screen.geometry())
        return rect

    def _scale_for(self, global_point: QPoint) -> float:
        if self.dpi_scale:
            return float(self.dpi_scale)
        screen = QGuiApplication.screenAt(global_point) or QGuiApplication.primaryScreen()
        return float(screen.devicePixelRatio()) if screen else 1.0

    # -- painting ------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(10, 12, 16, 120))

        hint = "Drag to select the table area   •   Esc to cancel   •   Enter for the whole screen"
        painter.setPen(QPen(QColor(235, 240, 245), 1))
        font = painter.font()
        font.setPointSize(13)
        painter.setFont(font)
        painter.drawText(self.rect().adjusted(0, 28, 0, 0),
                         Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, hint)

        if self._origin and self._current:
            sel = QRect(self._origin, self._current).normalized()
            # Punch the selection out of the dim layer.
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(sel, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

            painter.setPen(QPen(QColor(74, 222, 128), 2))
            painter.drawRect(sel)

            scale = self._scale_for(self.mapToGlobal(sel.topLeft()))
            label = f"{int(sel.width() * scale)} × {int(sel.height() * scale)} px"
            painter.setPen(QPen(QColor(74, 222, 128), 1))
            painter.drawText(sel.adjusted(6, -24, 0, 0),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, label)
        painter.end()

    # -- interaction ---------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._origin is None:
            return
        self._current = event.position().toPoint()
        sel = QRect(self._origin, self._current).normalized()
        if sel.width() < 20 or sel.height() < 20:
            self._origin = self._current = None
            self.update()
            return
        self._finish(sel)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.region_selected.emit(None)
            self.close()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._finish(self.rect())

    def _finish(self, sel: QRect) -> None:
        top_left_global = self.mapToGlobal(sel.topLeft())
        scale = self._scale_for(top_left_global)
        region = [
            int(round(top_left_global.x() * scale)),
            int(round(top_left_global.y() * scale)),
            int(round(sel.width() * scale)),
            int(round(sel.height() * scale)),
        ]
        self.region_selected.emit(region)
        self.close()


def pick_region(dpi_scale: Optional[float] = None) -> Optional[List[int]]:
    """Modal helper: block until the user picks a region (or cancels)."""
    from PyQt6.QtCore import QEventLoop

    result: List[Optional[List[int]]] = [None]
    loop = QEventLoop()
    sel = RegionSelector(dpi_scale=dpi_scale)

    def done(region) -> None:
        result[0] = region
        loop.quit()

    sel.region_selected.connect(done)
    sel.destroyed.connect(loop.quit)
    sel.showFullScreen()
    sel.raise_()
    sel.activateWindow()
    loop.exec()
    return result[0]
