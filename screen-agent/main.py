"""
Screen-Agent — main entry point.

Modes:
  python main.py                 One-shot: capture -> analyze -> print
  python main.py --hotkey        Hotkey mode: press Ctrl+Alt+S to capture
  python main.py --chat          Interactive chat with screen context
  python main.py --chat --hotkey Combined: hotkey captures + interactive chat

Latency is tracked at every stage and printed so you can see where time goes.
"""

import argparse
import asyncio
import sys
import time

from screenshot import capture_screen
from vision import analyze_screen
from context import ContextManager
from chat import chat
from voice import process_voice_recording


ctx = ContextManager()


def capture_and_analyze() -> dict:
    """Full pipeline: screenshot → OCR → text analysis → store context.
    Returns the analysis result dict with timing breakdown.
    """
    t_start = time.perf_counter()

    # ── Step 1: Capture ──
    path, cap_elapsed = capture_screen()

    # ── Step 2: Analysis (OCR + text or VL fallback) ──
    try:
        result = analyze_screen(path)
    except Exception as e:
        print(f"  [X] Analysis failed: {e}")
        return {"error": str(e)}

    # ── Step 3: Store context ──
    ctx.update_screen(result)

    total = time.perf_counter() - t_start

    # ── Timing breakdown ──
    print(f"\n  [T] Capture:  {cap_elapsed:.3f}s")
    timings = result.get("timings", {})
    for step, secs in timings.items():
        print(f"  [T] {step:10s} {secs:.2f}s")
    print(f"  [T] Pipeline: {result.get('pipeline', '?')}")
    print(f"  [T] Total:    {total:.2f}s")

    return result


def run_once():
    """One-shot mode: capture, analyze, and print results."""
    print("Capturing screen...")
    result = capture_and_analyze()

    if "error" not in result:
        print("\n===== SCREEN ANALYSIS =====\n")
        print(result.get("raw", ""))


def run_chat():
    """Interactive chat mode with screen context."""
    print("Screen Agent — Chat Mode")
    print("Commands:  /capture  -- take a new screenshot")
    print("           /clear    -- clear chat history")
    print("           /quit     -- exit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "/quit":
            break
        elif user_input.lower() == "/capture":
            print("Capturing screen...")
            result = capture_and_analyze()
            if "error" not in result:
                print("  [OK] Screen context updated.\n")
            continue
        elif user_input.lower() == "/clear":
            ctx.clear_chat()
            print("  [OK] Chat history cleared.\n")
            continue

        # Send to chat model
        t0 = time.perf_counter()
        try:
            resp = chat(user_input, ctx)
            print(f"\nAssistant: {resp['content']}")
            print(f"  [T] {resp['elapsed']:.2f}s ({resp['model']})\n")
        except Exception as e:
            print(f"  [X] Chat error: {e}\n")


def run_with_hotkey(hotkey: str = "ctrl+alt+s", voice_hotkey: str = "ctrl+alt+v"):
    """Hotkey mode: register capture and voice hotkeys."""
    try:
        from hotkey import register_hotkey
    except Exception as e:
        print(f"Hotkey helper not available: {e}")
        return

    def on_capture_hotkey():
        print("\n[*] Capture hotkey pressed -- capturing screen...")
        result = capture_and_analyze()
        if "error" not in result:
            print("\n===== SCREEN ANALYSIS =====\n")
            print(result.get("raw", ""))
            print()

    def on_voice_hotkey():
        print("\n[*] Voice hotkey pressed -- recording question...")
        try:
            process_voice_recording()
        except Exception as e:
            print(f"[X] Voice processing failed: {e}")

    register_hotkey(on_capture_hotkey, hotkey=hotkey)
    register_hotkey(on_voice_hotkey, hotkey=voice_hotkey)

    try:
        import keyboard
        keyboard.wait('esc')
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Screen Agent")
    parser.add_argument(
        "--hotkey", action="store_true",
        help="Register hotkey for capture (default: Ctrl+Alt+S)",
    )
    parser.add_argument(
        "--key", default="ctrl+alt+s",
        help="Hotkey combination for screen capture",
    )
    parser.add_argument(
        "--voice-key", default="ctrl+alt+v",
        help="Hotkey combination for voice recording",
    )
    parser.add_argument(
        "--chat", action="store_true",
        help="Interactive chat mode with screen context",
    )
    parser.add_argument(
        "--capture-first", action="store_true",
        help="Capture a screenshot before entering chat mode",
    )
    args = parser.parse_args()

    if args.chat:
        if args.capture_first:
            print("Taking initial screenshot...")
            capture_and_analyze()
            print()
        run_chat()
    elif args.hotkey:
        print(f"Running in hotkey mode. Press {args.key} to capture and {args.voice_key} to record a voice question. ESC to quit.")
        run_with_hotkey(hotkey=args.key, voice_hotkey=args.voice_key)
    else:
        run_once()
