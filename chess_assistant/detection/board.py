from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np


@dataclass
class BoardTheme:
    light_rgb: tuple[int, int, int]
    dark_rgb: tuple[int, int, int]
    name: str = "unknown"


KNOWN_THEMES = [
    BoardTheme(light_rgb=(235, 236, 208), dark_rgb=(119, 149, 86), name="chesscom_green"),
    BoardTheme(light_rgb=(240, 217, 181), dark_rgb=(181, 136, 99), name="chesscom_brown"),
    BoardTheme(light_rgb=(240, 217, 181), dark_rgb=(181, 136, 99), name="lichess_brown"),
    BoardTheme(light_rgb=(255, 255, 255), dark_rgb=(128, 128, 128), name="gray"),
    BoardTheme(light_rgb=(255, 255, 255), dark_rgb=(0, 0, 0), name="black_white"),
]


class BoardThemeDetector:
    def __init__(self):
        self._known_themes = KNOWN_THEMES

    def detect_theme(self, board_image: np.ndarray) -> BoardTheme:
        hsv = cv2.cvtColor(board_image, cv2.COLOR_BGR2HSV)
        light_mask = cv2.inRange(hsv, np.array([0, 0, 140]), np.array([180, 80, 255]))
        dark_mask = cv2.inRange(hsv, np.array([0, 30, 50]), np.array([180, 180, 160]))
        light_pixels = board_image[light_mask > 0]
        dark_pixels = board_image[dark_mask > 0]
        if len(light_pixels) < 10 or len(dark_pixels) < 10:
            return self._sample_grid_colors(board_image)
        light_bgr = np.median(light_pixels, axis=0).astype(int)
        dark_bgr = np.median(dark_pixels, axis=0).astype(int)
        light_rgb = (int(light_bgr[2]), int(light_bgr[1]), int(light_bgr[0]))
        dark_rgb = (int(dark_bgr[2]), int(dark_bgr[1]), int(dark_bgr[0]))
        return self._match_closest_theme(light_rgb, dark_rgb)

    def _sample_grid_colors(self, board_image: np.ndarray) -> BoardTheme:
        h, w = board_image.shape[:2]
        sq_h, sq_w = h // 8, w // 8
        light_samples = []
        dark_samples = []
        for r in range(8):
            for c in range(8):
                cy, cx = r * sq_h + sq_h // 2, c * sq_w + sq_w // 2
                patch = board_image[max(0, cy - 2):cy + 2, max(0, cx - 2):cx + 2]
                median_bgr = np.median(patch.reshape(-1, 3), axis=0)
                if (r + c) % 2 == 0:
                    light_samples.append(median_bgr)
                else:
                    dark_samples.append(median_bgr)
        if not light_samples or not dark_samples:
            return self._known_themes[0]
        light_bgr = np.median(light_samples, axis=0).astype(int)
        dark_bgr = np.median(dark_samples, axis=0).astype(int)
        light_rgb = (int(light_bgr[2]), int(light_bgr[1]), int(light_bgr[0]))
        dark_rgb = (int(dark_bgr[2]), int(dark_bgr[1]), int(dark_bgr[0]))
        return self._match_closest_theme(light_rgb, dark_rgb)

    def _match_closest_theme(self, light_rgb: tuple, dark_rgb: tuple) -> BoardTheme:
        best_theme = self._known_themes[0]
        best_dist = float("inf")
        for theme in self._known_themes:
            dist = (
                sum((a - b) ** 2 for a, b in zip(light_rgb, theme.light_rgb))
                + sum((a - b) ** 2 for a, b in zip(dark_rgb, theme.dark_rgb))
            )
            if dist < best_dist:
                best_dist = dist
                best_theme = theme
        return BoardTheme(light_rgb=light_rgb, dark_rgb=dark_rgb, name=best_theme.name)

    def is_light_square(self, pixel: np.ndarray, theme: BoardTheme) -> bool:
        pixel_rgb = (int(pixel[2]), int(pixel[1]), int(pixel[0]))
        light_dist = sum((a - b) ** 2 for a, b in zip(pixel_rgb, theme.light_rgb))
        dark_dist = sum((a - b) ** 2 for a, b in zip(pixel_rgb, theme.dark_rgb))
        return light_dist < dark_dist


class BoardDetector:
    def __init__(self, board_size: int = 450, smooth_factor: float = 0.3):
        self.board_size = board_size
        self.theme_detector = BoardThemeDetector()
        self._smooth_factor = smooth_factor
        self._prev_corners = None
        self._last_corners = None
        self._skip_threshold = 5.0
        self._last_location = None

    def detect(self, frame: np.ndarray) -> Optional[np.ndarray]:
        result = self.detect_with_location(frame)
        return result[0] if result else None

    def detect_with_location(self, frame: np.ndarray) -> tuple[Optional[np.ndarray], Optional[tuple]]:
        corners = self._find_board_contour(frame)
        if corners is not None:
            ordered = self._order_corners(corners)
            if self._last_corners is not None:
                dist = np.max(np.abs(ordered - self._last_corners))
                if dist < self._skip_threshold:
                    ordered = self._last_corners
            smoothed = self._smooth_corners(ordered)
            self._last_corners = smoothed.copy()
            location = self._compute_location(smoothed)
            return self._perspective_transform(frame, smoothed, self.board_size), location
        result = self._detect_by_color(frame)
        if result is not None:
            return result, self._last_location
        return None, None

    def _compute_location(self, corners: np.ndarray) -> tuple[int, int, int, int]:
        x = int(np.min(corners[:, 0]))
        y = int(np.min(corners[:, 1]))
        w = int(np.max(corners[:, 0]) - x)
        h = int(np.max(corners[:, 1]) - y)
        self._last_location = (x, y, w, h)
        return self._last_location

    def _detect_by_color(self, frame: np.ndarray) -> Optional[np.ndarray]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        board_mask = cv2.inRange(hsv, np.array([0, 0, 80]), np.array([180, 200, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        board_mask = cv2.morphologyEx(board_mask, cv2.MORPH_CLOSE, kernel)
        board_mask = cv2.morphologyEx(board_mask, cv2.MORPH_OPEN, kernel)
        std_dev = np.std(frame)
        if std_dev < 15:
            return None
        contours, _ = cv2.findContours(board_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        for contour in contours:
            area = cv2.contourArea(contour)
            frame_area = frame.shape[0] * frame.shape[1]
            if area < frame_area * 0.05:
                continue
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) == 4:
                ordered = self._order_corners(approx.reshape(4, 2).astype(np.float32))
                return self._perspective_transform(frame, ordered, self.board_size)
            rect = cv2.boundingRect(contour)
            x, y, w, h = rect
            aspect = w / h if h > 0 else 0
            if 0.8 < aspect < 1.2 and area > frame_area * 0.1:
                corners = np.array(
                    [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32
                )
                return self._perspective_transform(frame, corners, self.board_size)
        return None

    def _find_board_contour(self, frame: np.ndarray) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=2)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        for contour in contours:
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) == 4:
                return approx.reshape(4, 2).astype(np.float32)
        return None

    def _order_corners(self, corners: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype=np.float32)
        s = corners.sum(axis=1)
        rect[0] = corners[np.argmin(s)]
        rect[2] = corners[np.argmax(s)]
        d = np.diff(corners, axis=1)
        rect[1] = corners[np.argmin(d)]
        rect[3] = corners[np.argmax(d)]
        return rect

    def _smooth_corners(self, corners: np.ndarray) -> np.ndarray:
        if self._prev_corners is None:
            self._prev_corners = corners
            return corners
        smoothed = self._prev_corners * self._smooth_factor + corners * (1 - self._smooth_factor)
        self._prev_corners = smoothed
        return smoothed

    def _perspective_transform(
        self, frame: np.ndarray, corners: np.ndarray, size: int
    ) -> np.ndarray:
        dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(corners, dst)
        return cv2.warpPerspective(frame, matrix, (size, size))
