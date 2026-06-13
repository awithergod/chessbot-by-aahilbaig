from unittest.mock import patch, MagicMock
import numpy as np
from chess_assistant.capture.screen import ScreenCapture


def test_capture_full_screen():
    cap = ScreenCapture.__new__(ScreenCapture)
    cap.region = None
    cap._locked_region = None
    fake_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    with patch("mss.mss") as mock_mss:
        instance = mock_mss.return_value
        instance.grab.return_value = MagicMock()
        cap._sct = instance
        with patch("numpy.array", return_value=fake_img):
            with patch("cv2.cvtColor", return_value=fake_img):
                result = cap.capture()
    assert result is not None


def test_capture_region():
    cap = ScreenCapture.__new__(ScreenCapture)
    cap.region = {"top": 100, "left": 200, "width": 450, "height": 450}
    cap._locked_region = None
    fake_img = np.zeros((450, 450, 3), dtype=np.uint8)
    with patch("mss.mss") as mock_mss:
        instance = mock_mss.return_value
        instance.grab.return_value = MagicMock()
        cap._sct = instance
        with patch("numpy.array", return_value=fake_img):
            with patch("cv2.cvtColor", return_value=fake_img):
                result = cap.capture()
    assert result is not None
    instance.grab.assert_called_with(cap.region)


def test_close_releases_resource():
    cap = ScreenCapture.__new__(ScreenCapture)
    cap.region = None
    cap._sct = MagicMock()
    cap.close()
    cap._sct.close.assert_called_once()


def test_lock_region():
    cap = ScreenCapture.__new__(ScreenCapture)
    cap.region = None
    cap._sct = MagicMock()
    cap._locked_region = None
    cap._lock_frames = 0
    region = {"top": 100, "left": 200, "width": 450, "height": 450}
    cap.lock_region(region)
    assert cap._locked_region == region
    assert cap.region == region


def test_unlock_region():
    cap = ScreenCapture.__new__(ScreenCapture)
    cap.region = {"top": 100, "left": 200, "width": 450, "height": 450}
    cap._sct = MagicMock()
    cap._locked_region = cap.region
    cap.unlock_region()
    assert cap._locked_region is None
    assert cap.region is None


def test_set_region_blocked_by_lock():
    cap = ScreenCapture.__new__(ScreenCapture)
    cap.region = {"top": 0, "left": 0, "width": 100, "height": 100}
    cap._sct = MagicMock()
    cap._locked_region = {"top": 100, "left": 200, "width": 450, "height": 450}
    cap._lock_frames = 0
    new_region = {"top": 50, "left": 50, "width": 200, "height": 200}
    cap.set_region(new_region)
    assert cap.region == {"top": 0, "left": 0, "width": 100, "height": 100}


def test_capture_uses_locked_region():
    cap = ScreenCapture.__new__(ScreenCapture)
    cap.region = None
    locked = {"top": 100, "left": 200, "width": 450, "height": 450}
    cap._locked_region = locked
    fake_img = np.zeros((450, 450, 3), dtype=np.uint8)
    with patch("mss.mss") as mock_mss:
        instance = mock_mss.return_value
        instance.grab.return_value = MagicMock()
        cap._sct = instance
        with patch("numpy.array", return_value=fake_img):
            with patch("cv2.cvtColor", return_value=fake_img):
                result = cap.capture()
    instance.grab.assert_called_with(locked)
