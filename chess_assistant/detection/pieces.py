import logging
from typing import Optional
import cv2
import numpy as np

from chess_assistant.config import Config
from chess_assistant.detection.board import BoardThemeDetector, BoardTheme

logger = logging.getLogger(__name__)

LICHESS_LIGHT_BGR = np.array([181, 217, 240], dtype=np.float32)
LICHESS_DARK_BGR = np.array([99, 136, 181], dtype=np.float32)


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

            is_white = self._is_white_piece(square, is_light)
            piece_type = self._classify_piece(square, is_light)

            if is_white:
                results.append(piece_type.upper())
            else:
                results.append(piece_type.lower())
        return results

    def _has_piece(self, square: np.ndarray, is_light: bool) -> bool:
        h, w = square.shape[:2]
        margin = h // 8
        inner = square[margin:h - margin, margin:w - margin]
        inner_color = inner.mean(axis=(0, 1))

        if is_light:
            expected = LICHESS_LIGHT_BGR
        else:
            expected = LICHESS_DARK_BGR

        diff = np.sqrt(np.sum((inner_color - expected) ** 2))
        return diff > 20

    def _is_white_piece(self, square: np.ndarray, is_light: bool) -> bool:
        gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        margin = h // 6
        inner = gray[margin:h - margin, margin:w - margin]

        piece_mask = np.zeros_like(gray)
        for y in range(margin, h - margin):
            for x in range(margin, w - margin):
                pixel = square[y, x].astype(float)
                if is_light:
                    bg = LICHESS_LIGHT_BGR
                else:
                    bg = LICHESS_DARK_BGR
                dist = np.sqrt(np.sum((pixel - bg) ** 2))
                if dist > 30:
                    piece_mask[y, x] = 255

        piece_pixels = gray[piece_mask > 0]
        if len(piece_pixels) < 5:
            return is_light

        avg_brightness = np.mean(piece_pixels)
        return avg_brightness > 140

    def _classify_piece(self, square: np.ndarray, is_light: bool) -> str:
        gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        if is_light:
            bg_val = np.mean(LICHESS_LIGHT_BGR)
        else:
            bg_val = np.mean(LICHESS_DARK_BGR)

        piece_mask = np.zeros((h, w), dtype=np.uint8)
        for y in range(h):
            for x in range(w):
                pixel = square[y, x].astype(float)
                if is_light:
                    bg = LICHESS_LIGHT_BGR
                else:
                    bg = LICHESS_DARK_BGR
                dist = np.sqrt(np.sum((pixel - bg) ** 2))
                if dist > 30:
                    piece_mask[y, x] = 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        piece_mask = cv2.morphologyEx(piece_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(piece_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return "P"

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        x, y, bw, bh = cv2.boundingRect(largest)

        total_pixels = h * w
        fill_ratio = area / total_pixels if total_pixels > 0 else 0
        aspect = bw / bh if bh > 0 else 1.0

        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        center_y = y + bh // 2
        top_half = piece_mask[y:center_y, x:x + bw]
        bottom_half = piece_mask[center_y:y + bh, x:x + bw]
        top_pixels = np.sum(top_half > 0)
        bottom_pixels = np.sum(bottom_half > 0)
        top_ratio = top_pixels / (top_pixels + bottom_pixels + 1)

        if fill_ratio > 0.40:
            if solidity > 0.85:
                return "R"
            return "K" if top_ratio > 0.55 else "Q"
        elif fill_ratio > 0.25:
            if aspect < 0.65:
                return "B"
            if solidity < 0.75:
                return "N"
            return "K"
        elif fill_ratio > 0.12:
            if top_ratio > 0.6:
                return "B"
            return "N"
        else:
            return "P"
