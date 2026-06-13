from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton, QSlider, QTextEdit, QHBoxLayout
)
from PyQt6.QtCore import Qt, pyqtSignal
from chess_assistant.ui.eval_bar import EvalBar


class ControlPanel(QWidget):
    start_clicked = pyqtSignal()
    stop_clicked = pyqtSignal()
    region_clicked = pyqtSignal()
    depth_changed = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chess Assistant")
        self.setFixedSize(320, 400)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout()

        title = QLabel("Chess Assistant")
        title.setStyleSheet("font-size: 18px; font-weight: bold; margin-bottom: 10px;")
        layout.addWidget(title)

        self.start_btn = QPushButton("Start Detection")
        self.start_btn.clicked.connect(self.start_clicked.emit)
        layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop Detection")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_clicked.emit)
        layout.addWidget(self.stop_btn)

        self.region_btn = QPushButton("Select Region")
        self.region_btn.clicked.connect(self.region_clicked.emit)
        layout.addWidget(self.region_btn)

        depth_layout = QHBoxLayout()
        depth_layout.addWidget(QLabel("Engine Depth:"))
        self.depth_slider = QSlider(Qt.Orientation.Horizontal)
        self.depth_slider.setRange(10, 30)
        self.depth_slider.setValue(18)
        self.depth_slider.valueChanged.connect(self.depth_changed.emit)
        depth_layout.addWidget(self.depth_slider)
        self.depth_label = QLabel("18")
        self.depth_slider.valueChanged.connect(lambda v: self.depth_label.setText(str(v)))
        depth_layout.addWidget(self.depth_label)
        layout.addLayout(depth_layout)

        layout.addWidget(QLabel("FEN:"))
        self.fen_display = QTextEdit()
        self.fen_display.setMaximumHeight(60)
        self.fen_display.setReadOnly(True)
        layout.addWidget(self.fen_display)

        layout.addWidget(QLabel("Best Move:"))
        self.move_display = QLabel("--")
        self.move_display.setStyleSheet("font-size: 24px; font-weight: bold; color: #22c55e;")
        layout.addWidget(self.move_display)

        layout.addWidget(QLabel("Evaluation:"))
        self.eval_bar = EvalBar()
        layout.addWidget(self.eval_bar)
        self.eval_display = QLabel("0.00")
        self.eval_display.setStyleSheet("font-size: 16px;")
        layout.addWidget(self.eval_display)

        self.setLayout(layout)

    def update_display(self, fen: str, move: str, eval_score: int):
        self.fen_display.setText(fen)
        self.move_display.setText(move)
        self.eval_display.setText(str(eval_score))
        self.eval_bar.set_score(eval_score)

    def set_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
