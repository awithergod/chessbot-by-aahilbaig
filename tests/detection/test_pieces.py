import numpy as np
from unittest.mock import patch, MagicMock
from chess_assistant.detection.pieces import PieceRecognizer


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
    assert squares[0].shape == (56, 56, 3) or squares[0].shape[0] > 0


def test_recognize_returns_8x8():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    recognizer.config = MagicMock()
    recognizer.config.confidence_threshold = 0.5
    recognizer._model = MagicMock()
    mock_output = np.random.rand(64, 13)
    mock_output[:, 0] = 0.9
    recognizer._model.return_value = (MagicMock(), mock_output)
    board = np.random.randint(0, 255, (450, 450, 3), dtype=np.uint8)
    with patch.object(recognizer, "_split_squares", return_value=[np.zeros((56, 56, 3), dtype=np.uint8)] * 64):
        result = recognizer.recognize(board)
    assert len(result) == 8
    assert all(len(row) == 8 for row in result)
