import importlib
import sys
import types
import unittest
from unittest.mock import patch


class HotkeyRegistrationTests(unittest.TestCase):
    def test_register_hotkey_returns_after_registering_single_handler(self):
        module = importlib.import_module("hotkey")
        fake_keyboard = types.SimpleNamespace(
            add_hotkey=lambda *args, **kwargs: None,
            wait=lambda *args, **kwargs: None,
        )

        with patch.dict(sys.modules, {"keyboard": fake_keyboard}):
            called = {}

            def callback():
                called["run"] = True

            result = module.register_hotkey(callback, hotkey="ctrl+alt+v")

        self.assertIsNone(result)
        self.assertEqual(called, {})

    def test_multiple_hotkeys_can_be_registered_without_blocking(self):
        module = importlib.import_module("hotkey")
        registered = []

        class FakeKeyboard:
            def add_hotkey(self, hotkey, callback):
                registered.append(hotkey)

            def wait(self, key):
                raise KeyboardInterrupt

        with patch.dict(sys.modules, {"keyboard": FakeKeyboard()}):
            module.register_hotkey(lambda: None, hotkey="ctrl+alt+s")
            module.register_hotkey(lambda: None, hotkey="ctrl+alt+v")

        self.assertEqual(registered, ["ctrl+alt+s", "ctrl+alt+v"])


if __name__ == "__main__":
    unittest.main()
