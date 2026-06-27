import threading


def register_hotkey(callback, hotkey='ctrl+alt+s', block=False):
    """Register a global hotkey using `keyboard` if available.

    callback: callable with no args called when hotkey pressed.
    hotkey: hotkey string, e.g. 'ctrl+alt+s'
    block: if True, wait for ESC before returning
    """
    try:
        import keyboard
    except Exception:
        raise RuntimeError("keyboard package not available. Install with: pip install keyboard")

    # run callback in a thread to avoid blocking the keyboard listener
    def _cb():
        threading.Thread(target=callback, daemon=True).start()

    keyboard.add_hotkey(hotkey, _cb)
    print(f"Hotkey registered: {hotkey}")

    if block:
        try:
            keyboard.wait('esc')
        except KeyboardInterrupt:
            pass
