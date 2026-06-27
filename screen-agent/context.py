"""
In-memory context manager with JSON persistence.

Maintains:
- Latest screen analysis result (structured context from VL model)
- Rolling chat history (last N turns)
- Timestamps for staleness detection

Thread-safe for hotkey mode where captures happen on background threads.
"""

import json
import threading
import time
from pathlib import Path
from typing import Any

from config import MAX_CHAT_HISTORY, CONTEXT_PERSIST_PATH


class ContextManager:
    """Lightweight short-term memory for the screen-agent pipeline."""

    def __init__(self, persist_path: str = CONTEXT_PERSIST_PATH):
        self._lock = threading.Lock()
        self._persist_path = Path(persist_path)
        self._state: dict[str, Any] = {
            "screen": None,          # latest VL analysis dict
            "screen_ts": None,       # unix timestamp of last capture
            "chat_history": [],      # list of {"role": ..., "content": ...}
        }
        self._load()

    # ── Screen Context ────────────────────────────────────────────────────

    def update_screen(self, analysis: dict) -> None:
        """Store the latest screen analysis result."""
        with self._lock:
            self._state["screen"] = analysis
            self._state["screen_ts"] = time.time()
            self._persist()

    def get_screen(self) -> dict | None:
        """Return the latest screen analysis, or None if no capture yet."""
        with self._lock:
            return self._state["screen"]

    def screen_age_seconds(self) -> float | None:
        """Seconds since the last screen capture, or None if never captured."""
        with self._lock:
            ts = self._state.get("screen_ts")
            if ts is None:
                return None
            return time.time() - ts

    # ── Chat History ──────────────────────────────────────────────────────

    def add_message(self, role: str, content: str) -> None:
        """Append a message and trim to MAX_CHAT_HISTORY."""
        with self._lock:
            self._state["chat_history"].append({
                "role": role,
                "content": content,
                "ts": time.time(),
            })
            # Keep only the last N turns
            if len(self._state["chat_history"]) > MAX_CHAT_HISTORY:
                self._state["chat_history"] = self._state["chat_history"][
                    -MAX_CHAT_HISTORY:
                ]
            self._persist()

    def get_chat_history(self) -> list[dict]:
        """Return the current chat history (shallow copy)."""
        with self._lock:
            return list(self._state["chat_history"])

    def clear_chat(self) -> None:
        """Clear chat history but keep screen context."""
        with self._lock:
            self._state["chat_history"] = []
            self._persist()

    # ── System Prompt Builder ─────────────────────────────────────────────

    def build_system_prompt(self) -> str:
        """Build a system prompt that injects the latest screen context.
        This is what the chat model receives so it knows what's on screen.
        """
        with self._lock:
            screen = self._state.get("screen")

        base = (
            "You are a helpful screen assistant. "
            "The user can capture their screen and ask you questions about it. "
            "Answer concisely based on the screen context provided."
        )

        if screen is None:
            return base + "\n\nNo screen has been captured yet."

        age = self.screen_age_seconds()
        age_str = f"{age:.0f}s ago" if age is not None else "unknown"

        # Prefer structured data, fall back to raw text
        if screen.get("structured"):
            ctx = json.dumps(screen["structured"], indent=2)
        else:
            ctx = screen.get("raw", "")

        return (
            f"{base}\n\n"
            f"## Latest Screen Capture ({age_str})\n\n"
            f"{ctx}\n"
        )

    # ── Persistence ───────────────────────────────────────────────────────

    def _persist(self) -> None:
        """Write state to disk (called under lock)."""
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            self._persist_path.write_text(
                json.dumps(self._state, default=str, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass  # Non-critical — in-memory state is authoritative

    def _load(self) -> None:
        """Restore state from disk on startup."""
        try:
            if self._persist_path.exists():
                data = json.loads(
                    self._persist_path.read_text(encoding="utf-8")
                )
                self._state.update(data)
        except (OSError, json.JSONDecodeError):
            pass  # Start fresh on any corruption
