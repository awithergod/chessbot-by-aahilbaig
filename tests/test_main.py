from unittest.mock import patch, MagicMock
from chess_assistant.main import ChessAssistant


def test_assistant_init():
    with patch("chess_assistant.main.StockfishEngine") as MockEngine:
        MockEngine.return_value = MagicMock()
        assistant = ChessAssistant()
        assert assistant._running is False
        assert assistant._busy is False
