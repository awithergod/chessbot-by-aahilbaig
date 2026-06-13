import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from chess_assistant.engine.stockfish import StockfishEngine


def test_locate_stockfish_bundled(tmp_path):
    bundled = tmp_path / "stockfish"
    bundled.write_text("#!/bin/bash\necho 'uci ok'")
    engine = StockfishEngine.__new__(StockfishEngine)
    engine.config = MagicMock()
    engine.config.bundled_stockfish_path = bundled
    result = engine._find_stockfish()
    assert result == bundled


def test_locate_stockfish_system():
    engine = StockfishEngine.__new__(StockfishEngine)
    engine.config = MagicMock()
    engine.config.bundled_stockfish_path = "/nonexistent/stockfish"
    with patch("shutil.which", return_value="/usr/bin/stockfish"):
        result = engine._find_stockfish()
    assert result == Path("/usr/bin/stockfish")


def test_locate_stockfish_not_found():
    engine = StockfishEngine.__new__(StockfishEngine)
    engine.config = MagicMock()
    engine.config.bundled_stockfish_path = "/nonexistent/stockfish"
    with patch("shutil.which", return_value=None):
        with pytest.raises(FileNotFoundError):
            engine._find_stockfish()


def test_parse_bestmove():
    engine = StockfishEngine.__new__(StockfishEngine)
    line = "bestmove e2e4 ponder g8f6"
    src, dst = engine._parse_bestmove(line)
    assert src == "e2e4"
    assert dst == "g8f6"


def test_parse_info_score():
    engine = StockfishEngine.__new__(StockfishEngine)
    line = "info depth 18 score cp 35 pv e2e4 e7e5"
    score = engine._parse_score(line)
    assert score == 35


def test_parse_pv():
    engine = StockfishEngine.__new__(StockfishEngine)
    line = "info depth 18 score cp 35 pv e2e4 e7e5 g1f3"
    pv = engine._parse_pv(line)
    assert pv == ["e2e4", "e7e5", "g1f3"]


def test_parse_pv_promotion():
    engine = StockfishEngine.__new__(StockfishEngine)
    line = "info depth 18 score cp 35 pv e2e4 e7e5 e4e7 e7e8q"
    pv = engine._parse_pv(line)
    assert pv == ["e2e4", "e7e5", "e4e7", "e7e8q"]


def test_parse_bestmove_empty():
    engine = StockfishEngine.__new__(StockfishEngine)
    src, dst = engine._parse_bestmove("")
    assert src == ""
    assert dst == ""


def test_analyze_returns_structured_result():
    engine = StockfishEngine.__new__(StockfishEngine)
    engine._send = MagicMock()
    engine._read_until = MagicMock(return_value=[
        "info depth 14 score cp 35 pv e2e4 e7e5",
        "info depth 18 score cp 40 pv d2d4 d7d5",
        "bestmove e2e4 ponder d7d5",
    ])
    result = engine.analyze("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    assert result["from_square"] == "e2"
    assert result["to_square"] == "e4"
    assert result["score_cp"] == 40
    assert result["pv"] == ["d2d4", "d7d5"]
    assert result["ponder"] == "d7d5"
