import logging
from typing import Optional
import cv2
import numpy as np

from chess_assistant.config import Config
from chess_assistant.detection.board import BoardThemeDetector, BoardTheme

logger = logging.getLogger(__name__)

PIECE_PATTERNS = {
    "K": {"aspect": (0.6, 1.4), "fill_ratio": (0.25, 0.55), "top_heavy": True},
    "Q": {"aspect": (0.6, 1.4), "fill_ratio": (0.30, 0.60), "top_heavy": True},
    "R": {"aspect": (0.5, 1.2), "fill_ratio": (0.35, 0.65), "top_heavy": False},
    "B": {"aspect": (0.5, 1.0), "fill_ratio": (0.20, 0.45), "top_heavy": True},
    "N": {"aspect": (0.6, 1.3), "fill_ratio": (0.25, 0.50), "top_heavy": False},
    "P": {"aspect": (0.5, 1.0), "fill_ratio": (0.15, 0.35), "top_heavy": False},
}


class PieceRecognizer:
    LABELS = ["", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.theme_detector = BoardThemeDetector()
        self._current_theme: Optional[BoardTheme] = None

    def recognize(self, board_image: np.ndarray) -> list[list[str]]:
        if self._current_theme is None:
            self._current_theme = self.theme_detector.detect_theme(board_image)

        squares = self._split_squares(board_image)
        predictions = self._detect_pieces_by_color(squares, board_image)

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
                square = board[y1:y2, x1:x2]
                squares.append(square)
        return squares

    def _detect_pieces_by_color(self, squares: list[np.ndarray], board: np.ndarray) -> list[str]:
        results = []
        h, w = board.shape[:2]
        sq_h, sq_w = h // 8, w // 8

        for i, square in enumerate(squares):
            r, c = divmod(i, 8)
            is_light = (r + c) % 2 == 0
            bg_color = np.array(self._current_theme.light_rgb[::-1], dtype=np.float32) if is_light else np.array(self._current_theme.dark_rgb[::-1], dtype=np.float32)

            piece_color = self._extract_piece_color(square, bg_color)
            if piece_color is None:
                results.append("")
                continue

            is_white_piece = self._is_white_piece(piece_color)
            piece_type = self._classify_piece_type(square, bg_color)

            if is_white_piece:
                results.append(piece_type.upper())
            else:
                results.append(piece_type.lower())

        return results

    def _extract_piece_color(self, square: np.ndarray, bg_color: np.ndarray) -> Optional[np.ndarray]:
        pixel_diffs = np.abs(square.astype(np.float32) - bg_color)
        pixel_distances = np.sqrt(np.sum(pixel_diffs ** 2, axis=2))

        threshold = 40
        piece_mask = pixel_distances > threshold
        piece_pixels = square[piece_mask]

        if len(piece_pixels) < 10:
            return None

        return np.median(piece_pixels, axis=0)

    def _is_white_piece(self, piece_color: np.ndarray) -> bool:
        brightness = np.mean(piece_color)
        return brightness > 140

    def _classify_piece_type(self, square: np.ndarray, bg_color: np.ndarray) -> str:
        pixel_diffs = np.abs(square.astype(np.float32) - bg_color)
        pixel_distances = np.sqrt(np.sum(pixel_diffs ** 2, axis=2))

        threshold = 40
        piece_mask = (pixel_distances > threshold).astype(np.uint8) * 255

        contours, _ = cv2.findContours(piece_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return "P"

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        x, y, w, h = cv2.boundingRect(largest)

        aspect = w / h if h > 0 else 1.0
        total_pixels = square.shape[0] * square.shape[1]
        fill_ratio = area / total_pixels if total_pixels > 0 else 0

        center_y = y + h // 2
        top_half = piece_mask[y:center_y, x:x + w]
        bottom_half = piece_mask[center_y:y + h, x:x + w]
        top_weight = np.sum(top_half > 0) / (np.sum(piece_mask > 0) + 1)
        top_heavy = top_weight > 0.55

        if fill_ratio > 0.45:
            if aspect > 0.8:
                return "Q" if top_heavy else "K"
            return "R"
        elif fill_ratio > 0.25:
            if aspect > 0.9:
                return "K"
            elif aspect < 0.65:
                return "B"
            return "N" if not top_heavy else "B"
        elif fill_ratio > 0.12:
            return "P"
        else:
            return "P"
