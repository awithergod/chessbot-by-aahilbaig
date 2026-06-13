from typing import Optional
import cv2
import mss
import numpy as np


class ScreenCapture:
    def __init__(self, region: Optional[dict] = None):
        self.region = region
        self._sct = mss.mss()
        self._locked_region = None
        self._lock_frames = 0

    def capture(self) -> Optional[np.ndarray]:
        if self._locked_region is not None:
            monitor = self._locked_region
        else:
            monitor = self._sct.monitors[0] if self.region is None else self.region
        screenshot = self._sct.grab(monitor)
        img = np.array(screenshot)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    def lock_region(self, region: dict):
        self._locked_region = region
        self.region = region

    def unlock_region(self):
        self._locked_region = None
        self.region = None

    def set_region(self, region: dict):
        if self._locked_region is not None:
            return
        self.region = region

    def clear_region(self):
        if self._locked_region is not None:
            return
        self.region = None

    def close(self):
        self._sct.close()

    def __del__(self):
        self.close()
