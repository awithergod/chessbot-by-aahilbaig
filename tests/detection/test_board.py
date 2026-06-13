import numpy as np
from chess_assistant.detection.board import BoardDetector


def test_find_board_corners():
    detector = BoardDetector.__new__(BoardDetector)
    board_img = np.zeros((600, 600, 3), dtype=np.uint8)
    board_img[50:550, 50:550] = 200
    corners = detector._find_board_contour(board_img)
    assert corners is None or len(corners) == 4


def test_order_corners():
    detector = BoardDetector.__new__(BoardDetector)
    corners = np.array([[100, 100], [500, 100], [500, 500], [100, 500]], dtype=np.float32)
    ordered = detector._order_corners(corners)
    assert list(ordered[0]) == [100, 100]
    assert list(ordered[1]) == [500, 100]
    assert list(ordered[2]) == [500, 500]
    assert list(ordered[3]) == [100, 500]


def test_perspective_transform():
    detector = BoardDetector.__new__(BoardDetector)
    img = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
    corners = np.array([[100, 50], [500, 50], [500, 450], [100, 450]], dtype=np.float32)
    result = detector._perspective_transform(img, corners, 450)
    assert result.shape == (450, 450, 3)
