import logging
import sys
from typing import Optional

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer, QRect

from chess_assistant.config import Config
from chess_assistant.capture.screen import ScreenCapture
from chess_assistant.detection.board import BoardDetector
from chess_assistant.detection.pieces import PieceRecognizer
from chess_assistant.engine.stockfish import StockfishEngine
from chess_assistant.utils.fen import board_to_fen, make_full_fen, validate_fen, validate_fen_pieces
from chess_assistant.overlay.window import OverlayWindow
from chess_assistant.ui.panel import ControlPanel
from chess_assistant.utils.hotkeys import HotkeyManager

logger = logging.getLogger(__name__)


class ChessAssistant:
    def __init__(self):
        self.config = Config()
        self._running = False
        self._busy = False
        self._last_fen = ""
        self._board_flipped = False
        self._capture = ScreenCapture()
        self._board_detector = BoardDetector(self.config.board_size)
        self._piece_recognizer = PieceRecognizer(self.config)
        self._engine = StockfishEngine(self.config)
        self._overlay: Optional[OverlayWindow] = None
        self._panel: Optional[ControlPanel] = None
        self._hotkeys = HotkeyManager()
        self._timer: Optional[QTimer] = None
        self._board_region: Optional[QRect] = None

    def run(self):
        self._app = QApplication(sys.argv)
        self._panel = ControlPanel()
        self._panel.start_clicked.connect(self.start)
        self._panel.stop_clicked.connect(self.stop)
        self._panel.depth_changed.connect(self._on_depth_changed)
        self._panel.show()
        self._overlay = OverlayWindow()
        self._overlay.hide()
        self._hotkeys.register(self.config.overlay_hotkey, self._toggle_overlay)
        self._hotkeys.start()
        try:
            self._engine.start()
        except FileNotFoundError as e:
            print(f"Warning: {e}")
        self._app.exec()

    def start(self):
        self._running = True
        self._panel.set_running(True)
        self._timer = QTimer()
        self._timer.timeout.connect(self._process_frame)
        self._timer.start(1000 // self.config.capture_fps)

    def stop(self):
        self._running = False
        self._panel.set_running(False)
        if self._timer:
            self._timer.stop()
        if self._overlay:
            self._overlay.clear_move()
            self._overlay.hide()

    def _process_frame(self):
        if not self._running or self._busy:
            return
        self._busy = True
        try:
            frame = self._capture.capture()
            if frame is None:
                return
            board_img, board_location = self._board_detector.detect_with_location(frame)
            if board_img is None or board_location is None:
                return

            self._update_overlay_position(board_location)
            self._detect_board_orientation(board_img)

            board_state = self._piece_recognizer.recognize(board_img)
            fen = board_to_fen(board_state)

            if not fen or not validate_fen_pieces(fen):
                return

            full_fen = make_full_fen(fen)
            if full_fen == self._last_fen:
                return
            self._last_fen = full_fen

            if not validate_fen(full_fen):
                return

            try:
                result = self._engine.analyze(full_fen, self.config.engine_depth)
                move = result["best_move"]
                score = result["score_cp"]
                if move and self._overlay:
                    self._overlay.set_flipped(self._board_flipped)
                    self._overlay.set_move(result["from_square"], result["to_square"])
                    self._overlay.show()
                if self._panel:
                    score_str = f"{score / 100:+.2f}" if score else "0.00"
                    self._panel.update_display(full_fen, move, score_str)
            except Exception:
                logger.exception("Error during engine analysis")
        finally:
            self._busy = False

    def _update_overlay_position(self, board_location):
        x, y, w, h = board_location
        self._board_region = QRect(x, y, w, h)
        if self._overlay:
            self._overlay.set_board_region(self._board_region)

    def _detect_board_orientation(self, board_img):
        import cv2
        h, w = board_img.shape[:2]
        sq_h, sq_w = h // 8, w // 8
        bottom_left = board_img[7 * sq_h:8 * sq_h, 0 * sq_w:1 * sq_w]
        avg_color = bottom_left.mean(axis=(0, 1))
        brightness = avg_color.mean()
        self._board_flipped = brightness > 180

    def _toggle_overlay(self):
        if self._overlay:
            self._overlay.toggle_visibility()

    def _on_depth_changed(self, depth: int):
        self.config.engine_depth = depth


def main():
    assistant = ChessAssistant()
    assistant.run()


if __name__ == "__main__":
    main()
