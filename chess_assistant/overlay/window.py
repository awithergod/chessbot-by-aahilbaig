from typing import Optional
from PyQt6.QtWidgets import QWidget
from PyQt6.QtCore import Qt, QRect, QPoint
from PyQt6.QtGui import QPainter, QPen, QColor, QPolygon, QBrush

from chess_assistant.overlay.arrows import square_to_pixel, calculate_arrow_points


class OverlayWindow(QWidget):
    def __init__(self, board_region: Optional[QRect] = None):
        super().__init__()
        self.board_region = board_region or QRect(100, 100, 450, 450)
        self._move_from: Optional[str] = None
        self._move_to: Optional[str] = None
        self._visible = True
        self._flipped = False
        self._setup_window()

    def _setup_window(self):
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setGeometry(self.board_region)

    def set_board_region(self, region: QRect):
        if self.board_region != region:
            self.board_region = region
            self.setGeometry(region)
            self.update()

    def set_flipped(self, flipped: bool):
        self._flipped = flipped
        self.update()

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
        board_size = self.board_region.width()
        sq_size = board_size // 8

        from_col = ord(self._move_from[0]) - ord("a")
        from_row = int(self._move_from[1]) - 1
        to_col = ord(self._move_to[0]) - ord("a")
        to_row = int(self._move_to[1]) - 1

        if self._flipped:
            from_y = from_row * sq_size
            to_y = to_row * sq_size
        else:
            from_y = (7 - from_row) * sq_size
            to_y = (7 - to_row) * sq_size
        from_x = from_col * sq_size
        to_x = to_col * sq_size

        highlight_pen = QPen(QColor(0, 200, 0, 120), 3)
        highlight_brush = QBrush(QColor(0, 200, 0, 70))
        painter.setPen(highlight_pen)
        painter.setBrush(highlight_brush)
        painter.drawRoundedRect(from_x + 2, from_y + 2, sq_size - 4, sq_size - 4, 4, 4)
        painter.drawRoundedRect(to_x + 2, to_y + 2, sq_size - 4, sq_size - 4, 4, 4)

        start = square_to_pixel(self._move_from, board_size, self._flipped)
        end = square_to_pixel(self._move_to, board_size, self._flipped)
        arrow_pen = QPen(QColor(0, 200, 0, 220), 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(arrow_pen)
        painter.setBrush(QColor(0, 200, 0, 220))
        painter.drawLine(start[0], start[1], end[0], end[1])
        head_points = calculate_arrow_points(start, end)
        if head_points:
            polygon = QPolygon([QPoint(int(p[0]), int(p[1])) for p in head_points])
            painter.drawPolygon(polygon)
        painter.end()
