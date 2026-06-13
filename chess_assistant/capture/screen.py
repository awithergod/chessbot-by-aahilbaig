from typing import Optional
import cv2
import mss
import numpy as np


class ScreenCapture:
    def __init__(self, region: Optional[dict] = None):
        self.region = region
        self._sct = mss.mss()

    def capture(self) -> Optional[np.ndarray]:
        monitor = self._sct.monitors[0] if self.region is None else self.region
        screenshot = self._sct.grab(monitor)
        img = np.array(screenshot)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    def set_region(self, region: dict):
        self.region = region

    def clear_region(self):
        self.region = None

    def close(self):
        self._sct.close()

    def __del__(self):
        self.close()
