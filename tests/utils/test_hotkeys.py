from unittest.mock import MagicMock
from chess_assistant.utils.hotkeys import HotkeyManager


def test_register_hotkey():
    manager = HotkeyManager.__new__(HotkeyManager)
    manager._callbacks = {}
    callback = MagicMock()
    manager.register("F8", callback)
    assert "F8" in manager._callbacks
    assert manager._callbacks["F8"] == callback


def test_unregister_hotkey():
    manager = HotkeyManager.__new__(HotkeyManager)
    manager._callbacks = {"F8": MagicMock()}
    manager.unregister("F8")
    assert "F8" not in manager._callbacks
