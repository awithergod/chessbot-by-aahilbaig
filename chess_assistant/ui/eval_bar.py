from PyQt6.QtWidgets import QWidget
from PyQt6.QtCore import Qt, QRect
from PyQt6.QtGui import QPainter, QColor, QPen


class EvalBar(QWidget):
    """Visual evaluation bar showing advantage from -10 to +10."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._score = 0.0
        self.setMinimumHeight(30)
        self.setMaximumHeight(30)
        self.setMinimumWidth(200)
    
    def set_score(self, score_cp):
        """Set evaluation in centipawns."""
        try:
            score_cp = int(score_cp)
        except (TypeError, ValueError):
            score_cp = 0
        self._score = max(-1000, min(1000, score_cp)) / 100.0
        self.update()
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        w, h = self.width(), self.height()
        
        # Background
        painter.fillRect(0, 0, w, h, QColor(30, 30, 30))
        
        # White advantage (left side)
        white_pct = max(0, min(100, 50 + self._score * 5)) / 100.0
        white_width = int(w * white_pct)
        painter.fillRect(0, 0, white_width, h, QColor(240, 240, 240))
        
        # Black advantage (right side)
        painter.fillRect(white_width, 0, w - white_width, h, QColor(50, 50, 50))
        
        # Score text
        painter.setPen(QPen(QColor(200, 200, 200) if self._score >= 0 else QColor(100, 100, 100)))
        painter.drawText(QRect(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, f"{self._score:+.1f}")
        
        painter.end()
