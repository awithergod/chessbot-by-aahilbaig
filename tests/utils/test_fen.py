import pytest
from chess_assistant.utils.fen import board_to_fen, validate_fen, validate_fen_pieces


def test_board_to_fen_starting_position():
    board = [
        ["r", "n", "b", "q", "k", "b", "n", "r"],
        ["p", "p", "p", "p", "p", "p", "p", "p"],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["P", "P", "P", "P", "P", "P", "P", "P"],
        ["R", "N", "B", "Q", "K", "B", "N", "R"],
    ]
    fen = board_to_fen(board)
    assert fen == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def test_board_to_fen_empty_board():
    board = [["" for _ in range(8)] for _ in range(8)]
    fen = board_to_fen(board)
    assert fen == "8/8/8/8/8/8/8/8"


def test_board_to_fen_row_with_gaps():
    board = [
        ["r", "", "", "", "k", "", "", "r"],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
    ]
    fen = board_to_fen(board)
    assert fen == "r3k2r/8/8/8/8/8/8/8"


def test_board_to_fen_invalid_rank():
    board = [
        ["r", "n", "b", "q", "k", "b", "n", "r", "x"],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
    ]
    fen = board_to_fen(board)
    assert fen == ""


def test_validate_fen_pieces_valid():
    assert validate_fen_pieces("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR") is True


def test_validate_fen_pieces_no_king():
    assert validate_fen_pieces("rnbqbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQBNR") is False


def test_validate_fen_pieces_wrong_square_count():
    assert validate_fen_pieces("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP") is False


def test_validate_fen_valid():
    assert validate_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") is True


def test_validate_fen_invalid():
    assert validate_fen("invalid fen string") is False


def test_board_to_fen_roundtrip():
    import chess

    original = "r1bqkbnr/pppppppp/2n5/4P3/8/8/PPPP1PPP/RNBQKBNR"
    board = [
        ["r", "", "b", "q", "k", "b", "n", "r"],
        ["p", "p", "p", "p", "p", "p", "p", "p"],
        ["", "", "n", "", "", "", "", ""],
        ["", "", "", "", "P", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["P", "P", "P", "P", "", "P", "P", "P"],
        ["R", "N", "B", "Q", "K", "B", "N", "R"],
    ]
    fen = board_to_fen(board)
    assert fen == original
