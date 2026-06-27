"""
Windows-native screen text extraction — NO model inference required.

Extracts:
- Active window title + process name (via Win32 API)
- Clipboard content (instant — for code/SQL the user has selected)
- All visible window titles

Total extraction time: ~5ms. No GPU, no model, no RAM.
"""

import ctypes
import ctypes.wintypes
import os
import time
from typing import Optional

# local screenshot helper (used for OCR fallback)
try:
    from screenshot import capture_screen
except Exception:
    capture_screen = None


# ── Windows API bindings (built-in, no pip install needed) ────────────────────

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
psapi = ctypes.windll.psapi

# Constants
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010
CF_UNICODETEXT = 13

# ShowWindow flags
SW_RESTORE = 9


def _force_foreground_window(hwnd: int) -> None:
    """Best-effort: force the window with handle `hwnd` to the foreground.

    Uses AttachThreadInput + ShowWindow + SetForegroundWindow where possible.
    This is a generous, best-effort strategy and will not raise on failure.
    """
    try:
        pid = ctypes.wintypes.DWORD()
        tid = user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        cur_tid = kernel32.GetCurrentThreadId()
        # Attach input threads so SetForegroundWindow will succeed
        if tid and cur_tid:
            user32.AttachThreadInput(cur_tid, tid, True)
        # Restore/minimize state then bring to top
        try:
            user32.ShowWindow(hwnd, SW_RESTORE)
        except Exception:
            pass
        try:
            user32.SetForegroundWindow(hwnd)
        except Exception:
            pass
        try:
            user32.BringWindowToTop(hwnd)
        except Exception:
            pass
        try:
            user32.SetActiveWindow(hwnd)
        except Exception:
            pass
    except Exception:
        pass
    finally:
        try:
            if tid and cur_tid:
                user32.AttachThreadInput(cur_tid, tid, False)
        except Exception:
            pass


def _safe_str(s: str) -> str:
    """Strip non-ASCII chars that crash Windows cp1252 console."""
    return s.encode("ascii", errors="ignore").decode("ascii")


def get_foreground_window_title() -> str:
    """Get the title of the currently active/focused window."""
    hwnd = user32.GetForegroundWindow()
    length = user32.GetWindowTextLengthW(hwnd)
    if length == 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def get_foreground_process_name() -> str:
    """Get the executable name of the foreground window's process."""
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""

    pid = ctypes.wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

    handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid.value)
    if not handle:
        return ""

    try:
        buf = ctypes.create_unicode_buffer(260)
        psapi.GetModuleFileNameExW(handle, None, buf, 260)
        return os.path.basename(buf.value)
    finally:
        kernel32.CloseHandle(handle)


def get_clipboard_text() -> str:
    """Read the current clipboard text content using Win32 API.
    
    This is the key trick for code capture:
    - User selects code in their editor
    - Copies it (Ctrl+C) -- or our hotkey does it automatically
    - We read it instantly from clipboard
    - Perfect text, no OCR errors, zero latency
    """
    try:
        if not user32.OpenClipboard(0):
            return ""
        try:
            if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
                return ""
            handle = user32.GetClipboardData(CF_UNICODETEXT)
            if not handle:
                return ""
            # Use kernel32.GlobalLock for safer memory access
            kernel32.GlobalLock.restype = ctypes.c_void_p
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return ""
            try:
                text = ctypes.wstring_at(ptr)
                return text or ""
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()
    except Exception:
        return ""


def _get_process_name_from_hwnd(hwnd: int) -> str:
    """Get the executable name for a given window handle (without needing foreground)."""
    if not hwnd:
        return ""
    pid = ctypes.wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid.value)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(260)
        psapi.GetModuleFileNameExW(handle, None, buf, 260)
        return os.path.basename(buf.value)
    finally:
        kernel32.CloseHandle(handle)


def _wait_for_modifier_release(timeout: float = 2.0):
    """Wait until Ctrl, Alt, Shift, and Win keys are all physically released.
    
    This is CRITICAL when called from a hotkey callback (e.g. Ctrl+Alt+S),
    because those keys are still held down when the callback fires.
    If we send Ctrl+A while Ctrl+Alt are still pressed, Windows receives
    Ctrl+Alt+A instead, which does nothing in Notepad.
    """
    import time as _t
    VK_CONTROL = 0x11
    VK_MENU = 0x12  # Alt
    VK_SHIFT = 0x10
    VK_LWIN = 0x5B
    VK_RWIN = 0x5C

    modifiers = [VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN]
    deadline = _t.perf_counter() + timeout

    while _t.perf_counter() < deadline:
        all_released = True
        for vk in modifiers:
            # GetAsyncKeyState: high bit set = key is currently pressed
            if user32.GetAsyncKeyState(vk) & 0x8000:
                all_released = False
                break
        if all_released:
            return True
        _t.sleep(0.02)

    print("  [!] Warning: modifier keys still held after timeout")
    return False


def _send_key_combo(*vk_codes):
    """Send a key combination using SendInput (more reliable than keybd_event).
    
    Example: _send_key_combo(0x11, 0x41) sends Ctrl+A
    """
    import ctypes

    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_ushort),
            ("wScan", ctypes.c_ushort),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
        ]

    class INPUT(ctypes.Structure):
        class _INPUT_UNION(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT)]
        _fields_ = [
            ("type", ctypes.c_ulong),
            ("_input", _INPUT_UNION),
        ]

    n = len(vk_codes) * 2  # each key needs a press + release
    inputs = (INPUT * n)()

    # Key down events
    for i, vk in enumerate(vk_codes):
        inputs[i].type = INPUT_KEYBOARD
        inputs[i]._input.ki.wVk = vk
        inputs[i]._input.ki.dwFlags = 0

    # Key up events (reverse order)
    for i, vk in enumerate(reversed(vk_codes)):
        idx = len(vk_codes) + i
        inputs[idx].type = INPUT_KEYBOARD
        inputs[idx]._input.ki.wVk = vk
        inputs[idx]._input.ki.dwFlags = KEYEVENTF_KEYUP

    ctypes.windll.user32.SendInput(n, ctypes.byref(inputs), ctypes.sizeof(INPUT))


def simulate_copy() -> str:
    """Simulate Ctrl+C to copy the current selection, then read clipboard.
    
    Handles the hotkey race condition: when called from a Ctrl+Alt+S callback,
    those modifier keys are still physically held. We must wait for them to be
    released before sending our own Ctrl+A / Ctrl+C.
    """
    import time as _time

    # ── Capture the foreground window HWND *immediately* before focus drifts ──
    original_hwnd = user32.GetForegroundWindow()

    # Get process name from the captured HWND (not from GetForegroundWindow again)
    try:
        fg_proc = _get_process_name_from_hwnd(original_hwnd).lower()
    except Exception:
        fg_proc = ""

    print(f"  >> simulate_copy: hwnd={original_hwnd} proc='{fg_proc}'")

    # Save current clipboard
    old_clipboard = get_clipboard_text()

    # ── CRITICAL: Wait for hotkey modifier keys to be released ──
    # Without this, Ctrl+A becomes Ctrl+Alt+A which does nothing in Notepad.
    _wait_for_modifier_release(timeout=2.0)
    _time.sleep(0.05)  # small extra buffer after release

    # ── Force the original window back to the foreground ──
    try:
        _force_foreground_window(original_hwnd)
        _time.sleep(0.20)
    except Exception:
        pass

    is_notepad = "notepad" in fg_proc

    # For Notepad, also try finding by enumeration as fallback
    if is_notepad:
        try:
            for w in get_all_visible_windows():
                try:
                    t = w.get("title", "").lower()
                    if "notepad" in t:
                        _force_foreground_window(int(w.get("hwnd")))
                        _time.sleep(0.20)
                        break
                except Exception:
                    continue
        except Exception:
            pass

    # ── Select All (Ctrl+A) for Notepad-like apps ──
    VK_CONTROL = 0x11
    VK_A = 0x41
    VK_C = 0x43

    if is_notepad:
        print("  >> Sending Ctrl+A (select all)...")
        _send_key_combo(VK_CONTROL, VK_A)
        _time.sleep(0.15)  # wait for selection to register

    # ── Copy (Ctrl+C) ──
    print("  >> Sending Ctrl+C (copy)...")
    _send_key_combo(VK_CONTROL, VK_C)

    # ── Poll clipboard for updated content ──
    new_clipboard = old_clipboard
    try:
        for i in range(20):  # up to ~2s total
            _time.sleep(0.10)
            new_clipboard = get_clipboard_text()
            if new_clipboard != old_clipboard and new_clipboard.strip():
                print(f"  >> Clipboard updated on poll #{i+1}")
                break
    except KeyboardInterrupt:
        return old_clipboard

    # Debug output
    try:
        print(f"  >> simulate_copy result: old_len={len(old_clipboard)} new_len={len(new_clipboard)}")
        if new_clipboard.strip():
            print(f"  >> Preview: {new_clipboard.strip()[:80]}...")
    except Exception:
        pass

    if new_clipboard != old_clipboard and new_clipboard.strip():
        return new_clipboard
    # If clipboard didn't change but has content, it may already contain the right text
    if old_clipboard.strip():
        return old_clipboard
    return ""


def get_all_visible_windows() -> list[dict]:
    """Enumerate all visible windows with their titles."""
    windows = []

    def _enum_callback(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value.strip()
                if title:
                    windows.append({"hwnd": hwnd, "title": title})
        return True

    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_int, ctypes.POINTER(ctypes.c_int))
    user32.EnumWindows(WNDENUMPROC(_enum_callback), 0)
    return windows


def extract_screen_context(auto_copy: bool = True) -> dict:
    """Extract all available screen context using Windows APIs.

    Args:
        auto_copy: If True, simulate Ctrl+C to capture selected code/text.
                   If False, just read current clipboard.

    Returns a dict with:
        - active_window: title of the focused window
        - active_process: exe name of the focused app
        - clipboard: text from clipboard (code/SQL/error the user selected)
        - visible_windows: list of all visible window titles
        - summary_text: formatted text for the LLM
    
    Runs in ~5ms (+ 100ms if auto_copy is True for Ctrl+C delay).
    """
    active_title = _safe_str(get_foreground_window_title())
    active_process = _safe_str(get_foreground_process_name())

    # Enumerate visible windows early (used by fallback logic)
    visible = get_all_visible_windows()

    # Get clipboard content (code/SQL/error text)
    if auto_copy:
        clipboard = simulate_copy()
    else:
        clipboard = get_clipboard_text()
    clipboard = _safe_str(clipboard)
    # If clipboard is empty, try forcing visible Notepad-like windows
    # to the foreground and retry copying a few times before OCR fallback.
    ocr_text: Optional[str] = None
    if not clipboard.strip():
        candidates = []
        for w in visible:
            try:
                title = w.get("title", "").lower()
                if "notepad" in title or title.startswith("*") or "q1" in title:
                    candidates.append(w)
            except Exception:
                continue

        for w in candidates[:6]:
            try:
                _force_foreground_window(int(w.get("hwnd")))
                # brief pause then attempt to copy again
                import time as _time
                _time.sleep(0.06)
                clipboard = _safe_str(simulate_copy())
                if clipboard.strip():
                    break
            except Exception:
                continue

    # If still empty, try OCR fallback from a screenshot.
    if not clipboard.strip() and capture_screen is not None:
        try:
            img_path, _ = capture_screen()
            try:
                import pytesseract
                from PIL import Image

                ocr_text = pytesseract.image_to_string(Image.open(img_path)) or None
            except Exception:
                ocr_text = None
            if ocr_text:
                clipboard = _safe_str(ocr_text)
        except Exception:
            pass

    # Build a text summary for the LLM
    lines = []
    lines.append(f"Active window: {active_title}")
    lines.append(f"Active app: {active_process}")

    other_windows = [_safe_str(w["title"]) for w in visible if w["title"] != active_title]
    if other_windows:
        lines.append(f"Other windows: {', '.join(other_windows[:5])}")

    if clipboard.strip():
        lines.append(f"\n--- Code/Text from screen ---\n{clipboard.strip()}")
    elif ocr_text:
        lines.append(f"\n--- OCR from screenshot ---\n{ocr_text.strip()}")

    return {
        "active_window": active_title,
        "active_process": active_process,
        "clipboard": clipboard,
        "visible_windows": [_safe_str(w["title"]) for w in visible],
        "summary_text": "\n".join(lines),
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    ctx = extract_screen_context(auto_copy=False)
    elapsed = time.perf_counter() - t0

    print(f"Extracted in {elapsed*1000:.1f}ms\n")
    print(ctx["summary_text"])
    print(f"\nClipboard length: {len(ctx['clipboard'])} chars")
