import logging
from typing import Optional
import cv2
import numpy as np
from pathlib import Path

from chess_assistant.config import Config
from chess_assistant.detection.board import BoardThemeDetector, BoardTheme

logger = logging.getLogger(__name__)

PIECES_DIR = Path(__file__).parent.parent / "pieces"

# Lichess default colors (BGR)
LICHESS_LIGHT_BGR = np.array([181, 217, 240], dtype=np.float32)
LICHESS_DARK_BGR = np.array([99, 136, 181], dtype=np.float32)


class PieceRecognizer:
    LABELS = ["", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.theme_detector = BoardThemeDetector()
        self._current_theme: Optional[BoardTheme] = None
        self._templates: dict[str, np.ndarray] = {}
        self._load_templates()

    def _load_templates(self):
        for label in self.LABELS:
            if not label:
                continue
            path = PIECES_DIR / f"{label}.png"
            if path.exists():
                img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    self._templates[label] = cv2.Canny(img, 50, 150)
        logger.info("Loaded %d piece templates", len(self._templates))

    def recognize(self, board_image: np.ndarray) -> list[list[str]]:
        if self._current_theme is None:
            self._current_theme = self.theme_detector.detect_theme(board_image)

        squares = self._split_squares(board_image)
        predictions = self._detect_pieces(squares)

        grid = []
        for row in range(8):
            grid_row = []
            for col in range(8):
                idx = row * 8 + col
                grid_row.append(predictions[idx])
            grid.append(grid_row)
        return grid

    def _split_squares(self, board: np.ndarray) -> list[np.ndarray]:
        h, w = board.shape[:2]
        sq_h, sq_w = h // 8, w // 8
        squares = []
        for r in range(8):
            for c in range(8):
                y1, y2 = r * sq_h, (r + 1) * sq_h
                x1, x2 = c * sq_w, (c + 1) * sq_w
                squares.append(board[y1:y2, x1:x2])
        return squares

    def _detect_pieces(self, squares: list[np.ndarray]) -> list[str]:
        results = []
        for i, square in enumerate(squares):
            r, c = divmod(i, 8)
            is_light = (r + c) % 2 == 0

            has_piece = self._has_piece(square, is_light)
            if not has_piece:
                results.append("")
                continue

            is_white = self._is_white_piece(square)
            piece_type = self._match_template(square)

            if is_white:
                results.append(piece_type.upper())
            else:
                results.append(piece_type.lower())
        return results

    def _has_piece(self, square: np.ndarray, is_light: bool) -> bool:
        h, w = square.shape[:2]
        cy, cx = h // 2, w // 2
        center_region = square[cy - 3:cy + 4, cx - 3:cx + 4]
        center_color = center_region.mean(axis=(0, 1))

        if is_light:
            expected = LICHESS_LIGHT_BGR
        else:
            expected = LICHESS_DARK_BGR

        diff = np.sqrt(np.sum((center_color - expected) ** 2))
        return diff > 35

    def _is_white_piece(self, square: np.ndarray) -> bool:
        gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
        bright_mask = gray > 180
        dark_mask = gray < 80
        bright_count = np.sum(bright_mask)
        dark_count = np.sum(dark_mask)
        return bright_count > dark_count

    def _match_template(self, square: np.ndarray) -> str:
        if not self._templates:
            return "P"

        gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        best_score = -1
        best_piece = "P"

        for label, template in self._templates.items():
            th, tw = template.shape[:2]
            eh, ew = edges.shape[:2]

            if th > eh or tw > ew:
                continue

            result = cv2.matchTemplate(edges, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)

            if max_val > best_score:
                best_score = max_val
                best_piece = label

        if best_score < 0.15:
            return "P"

        return best_piece
