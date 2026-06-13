from unittest.mock import patch, MagicMock
import numpy as np
from chess_assistant.capture.screen import ScreenCapture


def test_capture_full_screen():
    cap = ScreenCapture.__new__(ScreenCapture)
    cap.region = None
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
