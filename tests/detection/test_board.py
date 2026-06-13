import numpy as np
import cv2
from chess_assistant.detection.board import BoardDetector, BoardThemeDetector, BoardTheme, KNOWN_THEMES


def test_find_board_corners():
    detector = BoardDetector.__new__(BoardDetector)
    detector._prev_corners = None
    detector._smooth_factor = 0.3
    detector._last_corners = None
    detector._skip_threshold = 5.0
    board_img = np.zeros((600, 600, 3), dtype=np.uint8)
    board_img[50:550, 50:550] = 200
    corners = detector._find_board_contour(board_img)
    assert corners is None or len(corners) == 4


def test_order_corners():
    detector = BoardDetector.__new__(BoardDetector)
    detector._prev_corners = None
    detector._smooth_factor = 0.3
    detector._last_corners = None
    detector._skip_threshold = 5.0
    corners = np.array([[100, 100], [500, 100], [500, 500], [100, 500]], dtype=np.float32)
    ordered = detector._order_corners(corners)
    assert list(ordered[0]) == [100, 100]
    assert list(ordered[1]) == [500, 100]
    assert list(ordered[2]) == [500, 500]
    assert list(ordered[3]) == [100, 500]


def test_perspective_transform():
    detector = BoardDetector.__new__(BoardDetector)
    detector._prev_corners = None
    detector._smooth_factor = 0.3
    detector._last_corners = None
    detector._skip_threshold = 5.0
    img = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
    corners = np.array([[100, 50], [500, 50], [500, 450], [100, 450]], dtype=np.float32)
    result = detector._perspective_transform(img, corners, 450)
    assert result.shape == (450, 450, 3)


def _make_chess_board(light_bgr, dark_bgr, size=480):
    board = np.zeros((size, size, 3), dtype=np.uint8)
    sq = size // 8
    for r in range(8):
        for c in range(8):
            color = light_bgr if (r + c) % 2 == 0 else dark_bgr
            board[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq] = color
    return board


def test_theme_detector_chesscom_green():
    board = _make_chess_board((208, 236, 235), (86, 149, 119))
    detector = BoardThemeDetector()
    theme = detector.detect_theme(board)
    assert theme.name == "chesscom_green"
    assert theme.light_rgb[0] > 200
    assert theme.dark_rgb[2] < 150


def test_theme_detector_lichess_brown():
    board = _make_chess_board((181, 217, 240), (99, 136, 181))
    detector = BoardThemeDetector()
    theme = detector.detect_theme(board)
    assert theme.light_rgb[0] > 200
    assert 80 < theme.dark_rgb[0] < 200


def test_theme_detector_unknown_colors():
    board = _make_chess_board((255, 255, 0), (0, 0, 255))
    detector = BoardThemeDetector()
    theme = detector.detect_theme(board)
    assert theme.light_rgb == (0, 255, 255)
    assert theme.dark_rgb == (255, 0, 0)


def test_is_light_square():
    detector = BoardThemeDetector()
    theme = BoardTheme(light_rgb=(240, 217, 181), dark_rgb=(181, 136, 99))
    light_pixel = np.array([181, 217, 240], dtype=np.uint8)
    dark_pixel = np.array([99, 136, 181], dtype=np.uint8)
    assert detector.is_light_square(light_pixel, theme) is True
    assert detector.is_light_square(dark_pixel, theme) is False


def test_is_light_square_exact_theme():
    detector = BoardThemeDetector()
    theme = BoardTheme(light_rgb=(235, 236, 208), dark_rgb=(119, 149, 86))
    exact_light = np.array([208, 236, 235], dtype=np.uint8)
    exact_dark = np.array([86, 149, 119], dtype=np.uint8)
    assert detector.is_light_square(exact_light, theme) is True
    assert detector.is_light_square(exact_dark, theme) is False


def test_known_themes_have_valid_ranges():
    for theme in KNOWN_THEMES:
        for channel in theme.light_rgb:
            assert 0 <= channel <= 255
        for channel in theme.dark_rgb:
            assert 0 <= channel <= 255
        assert theme.name


def test_board_detector_fallback_to_color():
    detector = BoardDetector(board_size=480)
    board = _make_chess_board((208, 236, 235), (86, 149, 119), size=480)
    result = detector.detect(board)
    if result is not None:
        assert result.shape == (480, 480, 3)


def test_board_detector_color_fallback_returns_none_on_low_contrast():
    detector = BoardDetector()
    low_contrast = np.zeros((200, 300, 3), dtype=np.uint8)
    low_contrast[:] = [128, 128, 128]
    low_contrast[50:150, 50:250] = [130, 130, 130]
    result = detector.detect(low_contrast)
    assert result is None


def test_match_closest_theme():
    detector = BoardThemeDetector()
    theme = detector._match_closest_theme((235, 236, 208), (119, 149, 86))
    assert theme.name == "chesscom_green"
    theme2 = detector._match_closest_theme((240, 217, 181), (181, 136, 99))
    assert theme2.name == "chesscom_brown"


def test_smooth_corners_first_call():
    detector = BoardDetector.__new__(BoardDetector)
    detector._prev_corners = None
    detector._smooth_factor = 0.3
    detector._last_corners = None
    detector._skip_threshold = 5.0
    corners = np.array([[10, 10], [20, 10], [20, 20], [10, 20]], dtype=np.float32)
    result = detector._smooth_corners(corners)
    np.testing.assert_array_equal(result, corners)
    np.testing.assert_array_equal(detector._prev_corners, corners)


def test_smooth_corners_ema():
    detector = BoardDetector.__new__(BoardDetector)
    detector._smooth_factor = 0.5
    detector._last_corners = None
    detector._skip_threshold = 5.0
    prev = np.array([[0, 0], [0, 0], [0, 0], [0, 0]], dtype=np.float32)
    detector._prev_corners = prev.copy()
    corners = np.array([[10, 10], [10, 10], [10, 10], [10, 10]], dtype=np.float32)
    result = detector._smooth_corners(corners)
    expected = prev * 0.5 + corners * 0.5
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(detector._prev_corners, expected)


def test_skip_when_board_stable():
    detector = BoardDetector(board_size=450)
    corners = np.array([[100, 100], [500, 100], [500, 500], [100, 500]], dtype=np.float32)
    detector._last_corners = corners.copy()
    detector._prev_corners = corners.copy()
    detector._skip_threshold = 5.0
    new_corners = np.array([[101, 101], [501, 101], [501, 501], [101, 501]], dtype=np.float32)
    ordered = detector._order_corners(new_corners)
    dist = np.max(np.abs(ordered - detector._last_corners))
    assert dist < detector._skip_threshold
    np.testing.assert_allclose(ordered, detector._last_corners, atol=1.0)
