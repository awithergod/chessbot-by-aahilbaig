from unittest.mock import MagicMock
from chess_assistant.ui.panel import ControlPanel


def test_panel_initial_state():
    panel = ControlPanel.__new__(ControlPanel)
    panel.fen_display = MagicMock()
    panel.move_display = MagicMock()
    panel.eval_display = MagicMock()
    panel.eval_bar = MagicMock()
    panel.update_display("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "e2e4", 35)
    panel.fen_display.setText.assert_called_once()
    panel.move_display.setText.assert_called_once()
    panel.eval_display.setText.assert_called_once()
    panel.eval_bar.set_score.assert_called_once_with(35)
