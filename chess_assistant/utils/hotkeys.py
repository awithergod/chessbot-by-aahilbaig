from typing import Callable, Optional


class HotkeyManager:
    def __init__(self):
        self._callbacks: dict[str, Callable] = {}
        self._listener = None

    def register(self, key: str, callback: Callable):
        self._callbacks[key] = callback

    def unregister(self, key: str):
        self._callbacks.pop(key, None)

    def start(self):
        try:
            from pynput import keyboard

            def on_press(key):
                try:
                    key_name = key.name if hasattr(key, "name") else str(key)
                    if key_name in self._callbacks:
                        self._callbacks[key_name]()
                except Exception:
                    pass

            self._listener = keyboard.Listener(on_press=on_press)
            self._listener.start()
        except ImportError:
            print("pynput not available, hotkeys disabled")

    def stop(self):
        if self._listener:
            self._listener.stop()
            self._listener = None
