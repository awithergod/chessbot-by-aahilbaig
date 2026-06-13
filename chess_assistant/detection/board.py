from typing import Optional
import cv2
import numpy as np


class BoardDetector:
    def __init__(self, board_size: int = 450):
        self.board_size = board_size

    def detect(self, frame: np.ndarray) -> Optional[np.ndarray]:
        corners = self._find_board_contour(frame)
        if corners is None:
            return None
        ordered = self._order_corners(corners)
        return self._perspective_transform(frame, ordered, self.board_size)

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

    def _perspective_transform(
        self, frame: np.ndarray, corners: np.ndarray, size: int
    ) -> np.ndarray:
        dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(corners, dst)
        return cv2.warpPerspective(frame, matrix, (size, size))
