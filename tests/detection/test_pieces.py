import numpy as np
from unittest.mock import patch, MagicMock
from chess_assistant.detection.pieces import PieceRecognizer
from chess_assistant.detection.board import BoardTheme


def test_piece_labels():
    labels = PieceRecognizer.LABELS
    assert len(labels) == 13
    assert "" in labels
    assert "K" in labels
    assert "q" in labels


def test_split_board_into_squares():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    board = np.random.randint(0, 255, (450, 450, 3), dtype=np.uint8)
    squares = recognizer._split_squares(board)
    assert len(squares) == 64
    assert squares[0].shape[0] > 0


def test_recognize_returns_8x8():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    recognizer.config = MagicMock()
    recognizer.theme_detector = MagicMock()
    recognizer._current_theme = BoardTheme(light_rgb=(240, 217, 181), dark_rgb=(181, 136, 99))
    board = np.random.randint(0, 255, (450, 450, 3), dtype=np.uint8)
    with patch.object(recognizer, "_split_squares", return_value=[np.zeros((56, 56, 3), dtype=np.uint8)] * 64):
        result = recognizer.recognize(board)
    assert len(result) == 8
    assert all(len(row) == 8 for row in result)


def test_extract_piece_color_no_piece():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    square = np.full((56, 56, 3), 200, dtype=np.uint8)
    bg_color = np.array([200, 200, 200], dtype=np.float32)
    result = recognizer._extract_piece_color(square, bg_color)
    assert result is None


def test_extract_piece_color_with_piece():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    square = np.full((56, 56, 3), 200, dtype=np.uint8)
    square[20:36, 20:36] = 50
    bg_color = np.array([200, 200, 200], dtype=np.float32)
    result = recognizer._extract_piece_color(square, bg_color)
    assert result is not None


def test_is_white_piece():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    white_piece = np.array([220, 220, 220], dtype=np.float32)
    black_piece = np.array([30, 30, 30], dtype=np.float32)
    assert recognizer._is_white_piece(white_piece) == True
    assert recognizer._is_white_piece(black_piece) == False
