"""
Screen Agent — Hotkey + Telegram Bot.

Usage:
    python server.py                    # Hotkey + Telegram listener
    python server.py --no-telegram      # Hotkey only (no Telegram)

Press Ctrl+Alt+S on your PC -> screen is captured, analyzed by Groq, sent to Telegram.
Ask follow-up questions on Telegram -> Groq replies with code help.
"""

import argparse
import threading
import time

from screenshot import capture_screen
from vision import analyze_screen
from context import ContextManager

ctx = ContextManager()
_history = []


def do_capture_and_analyze() -> dict:
    """Run the full capture pipeline."""
    # Small delay to let the hotkey keys (Ctrl+Alt+S) release
    # and ensure the target window stays in focus for the screenshot
    time.sleep(0.3)

    path, cap_time = capture_screen()
    print(f"  >> Screenshot saved: {path} ({cap_time:.3f}s)")

    result = analyze_screen(path)

    ctx.update_screen(result)

    result["capture_time"] = round(cap_time, 3)
    result["timestamp"] = time.strftime("%H:%M:%S")
    result["screenshot"] = path

    _history.append(result)
    if len(_history) > 20:
        _history.pop(0)

    # Push to Telegram
    _push_to_telegram(result)

    return result


def _push_to_telegram(result: dict):
    """Push result to Telegram in background thread."""
    try:
        from telegram_bot import push_result_sync, BOT_TOKEN, CHAT_ID
        if BOT_TOKEN and CHAT_ID:
            t = threading.Thread(target=push_result_sync, args=(result,), daemon=True)
            t.start()
        else:
            print("  [TG] Not configured (run: python telegram_bot.py --setup)")
    except Exception as e:
        print(f"  [TG] Error: {e}")


# ── Hotkey ────────────────────────────────────────────────────────────────────

def start_hotkey_listener(hotkey: str = "ctrl+alt+s"):
    """Start the global hotkey listener."""
    try:
        import keyboard
    except ImportError:
        print("[!] 'keyboard' package not installed. Hotkey disabled.")
        return

    def on_hotkey():
        print("\n[*] Hotkey pressed -- capturing screen...")
        try:
            result = do_capture_and_analyze()
            analysis = result.get("raw", "")[:100]
            print(f"  [T] Total: {result.get('elapsed', '?')}s")
            print(f"  >> {analysis}...")
        except Exception as e:
            print(f"  [!] Capture failed: {e}")

    keyboard.add_hotkey(hotkey, lambda: threading.Thread(target=on_hotkey, daemon=True).start(), suppress=True)
    print(f"  Hotkey registered: {hotkey} (suppressed)")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Screen Agent")
    parser.add_argument("--key", default="ctrl+alt+s", help="Hotkey to register")
    parser.add_argument("--no-hotkey", action="store_true", help="Disable hotkey")
    parser.add_argument("--no-telegram", action="store_true", help="Disable Telegram bot")
    args = parser.parse_args()

    print("\n  === Screen Agent ===")

    if not args.no_hotkey:
        start_hotkey_listener(hotkey=args.key)

    # Start Telegram bot listener in background
    tg_ok = False
    if not args.no_telegram:
        try:
            from telegram_bot import start_listener_thread, BOT_TOKEN, CHAT_ID
            if BOT_TOKEN and CHAT_ID:
                start_listener_thread()
                print("  Telegram: listening for messages")
                tg_ok = True
            else:
                print("  Telegram: not configured (run: python telegram_bot.py --setup)")
        except Exception as e:
            print(f"  Telegram: {e}")

    print()
    print("  Press Ctrl+Alt+S to capture your screen")
    if tg_ok:
        print("  Results will be sent to Telegram")
    print("  Press Ctrl+C in this terminal to quit\n")

    # Block forever — only Ctrl+C in this terminal stops the server
    try:
        import time
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        pass

    print("Exiting.")
