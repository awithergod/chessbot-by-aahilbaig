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
    recognizer._templates = {}
    board = np.random.randint(0, 255, (450, 450, 3), dtype=np.uint8)
    with patch.object(recognizer, "_split_squares", return_value=[np.zeros((56, 56, 3), dtype=np.uint8)] * 64):
        result = recognizer.recognize(board)
    assert len(result) == 8
    assert all(len(row) == 8 for row in result)


def test_has_piece_empty_light_square():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    square = np.full((56, 56, 3), 0, dtype=np.uint8)
    square[:, :] = [181, 217, 240]  # Lichess light BGR
    assert recognizer._has_piece(square, is_light=True) == False


def test_has_piece_with_piece():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    square = np.full((56, 56, 3), 0, dtype=np.uint8)
    square[:, :] = [181, 217, 240]  # light background
    square[20:36, 20:36] = [255, 255, 255]  # white piece
    assert recognizer._has_piece(square, is_light=True) == True


def test_is_white_piece():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    white_square = np.full((56, 56, 3), 255, dtype=np.uint8)
    black_square = np.full((56, 56, 3), 30, dtype=np.uint8)
    assert recognizer._is_white_piece(white_square) == True
    assert recognizer._is_white_piece(black_square) == False


def test_match_template_no_templates():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    recognizer._templates = {}
    square = np.random.randint(0, 255, (56, 56, 3), dtype=np.uint8)
    result = recognizer._match_template(square)
    assert result == "P"
