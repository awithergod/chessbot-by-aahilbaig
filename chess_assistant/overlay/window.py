from typing import Optional
from PyQt6.QtWidgets import QWidget
from PyQt6.QtCore import Qt, QRect, QPoint
from PyQt6.QtGui import QPainter, QPen, QColor, QPolygon

from chess_assistant.overlay.arrows import square_to_pixel, calculate_arrow_points


class OverlayWindow(QWidget):
    def __init__(self, board_region: Optional[QRect] = None):
        super().__init__()
        self.board_region = board_region or QRect(100, 100, 450, 450)
        self._move_from: Optional[str] = None
        self._move_to: Optional[str] = None
        self._visible = True
        self._setup_window()

    def _setup_window(self):
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setGeometry(self.board_region)
        self.show()

    def set_move(self, from_square: str, to_square: str):
        self._move_from = from_square
        self._move_to = to_square
        self.update()

    def clear_move(self):
        self._move_from = None
        self._move_to = None
        self.update()

    def toggle_visibility(self):
        self._visible = not self._visible
        if self._visible:
            self.show()
        else:
            self.hide()

    def paintEvent(self, event):
        if not self._visible or not self._move_from or not self._move_to:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(0, 200, 0, 180), 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        board_size = self.board_region.width()
        start = square_to_pixel(self._move_from, board_size)
        end = square_to_pixel(self._move_to, board_size)
        painter.drawLine(start[0], start[1], end[0], end[1])
        head_points = calculate_arrow_points(start, end)
        if head_points:
            polygon = QPolygon([QPoint(int(p[0]), int(p[1])) for p in head_points])
            painter.setBrush(QColor(0, 200, 0, 180))
            painter.drawPolygon(polygon)
        painter.end()
