"""
Telegram bot integration — push screen analysis results to your phone.

Why Telegram instead of a web server?
- No firewall issues (PC connects OUT to Telegram, not phone connecting IN)
- Works from anywhere, not just same WiFi
- Push notifications built-in
- Supports code blocks and formatted text
- Uses httpx (already installed), no extra dependencies

Setup:
  1. Talk to @BotFather on Telegram, create a bot, get the token
  2. Set TELEGRAM_BOT_TOKEN in your .env file
  3. Send any message to your bot, then run: python telegram_bot.py --setup
  4. It will auto-detect your chat_id and save it
"""

import asyncio
import json
import os
import time
from pathlib import Path

try:
    import httpx
except ImportError:
    httpx = None


# ── Config ────────────────────────────────────────────────────────────────────

ENV_PATH = Path(__file__).resolve().parent / ".env"
STATE_PATH = Path(__file__).resolve().parent / "telegram_state.json"

def _load_token() -> str:
    """Load bot token from env or .env file."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not token and ENV_PATH.exists():
        for line in ENV_PATH.read_text().splitlines():
            if line.startswith("TELEGRAM_BOT_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
    return token

def _load_chat_id() -> str:
    """Load saved chat_id."""
    if STATE_PATH.exists():
        data = json.loads(STATE_PATH.read_text())
        return str(data.get("chat_id", ""))
    return os.getenv("TELEGRAM_CHAT_ID", "")

def _save_chat_id(chat_id: str):
    """Persist chat_id so we don't need to look it up again."""
    STATE_PATH.write_text(json.dumps({"chat_id": chat_id}))

def _load_proxy() -> str:
    """Load proxy setting from env or .env file."""
    proxy = os.getenv("TELEGRAM_PROXY", "")
    if not proxy and ENV_PATH.exists():
        for line in ENV_PATH.read_text().splitlines():
            if line.startswith("TELEGRAM_PROXY="):
                proxy = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not proxy:
        proxy = os.getenv("HTTPS_PROXY", "") or os.getenv("HTTP_PROXY", "")
    return proxy

def _load_api_url() -> str:
    """Load custom Telegram API URL if configured."""
    url = os.getenv("TELEGRAM_API_URL", "")
    if not url and ENV_PATH.exists():
        for line in ENV_PATH.read_text().splitlines():
            if line.startswith("TELEGRAM_API_URL="):
                url = line.split("=", 1)[1].strip().strip('"').strip("'")
    return url or "https://api.telegram.org"


BOT_TOKEN = _load_token()
CHAT_ID = _load_chat_id()
PROXY = _load_proxy()
TELEGRAM_API_URL = _load_api_url()
BASE_URL = f"{TELEGRAM_API_URL}/bot{BOT_TOKEN}"


# ── Telegram API helpers ──────────────────────────────────────────────────────

def _is_followup_message(text: str) -> bool:
    """Detect whether the user is refining or correcting an earlier answer."""
    import re
    return bool(re.search(
        r"(?:\bno\b.*\b(i|you)\b|\bactually\b|\binstead\b|\brather\b|\bcorrection\b|"
        r"\bclarify\b|\bclarification\b|\bchange\b|\bedit\b|\bfix\b|\bplease use\b|\bwhat i meant\b|"
        r"\bi meant\b|\bnot that\b|\bwrong answer\b)",
        text,
        flags=re.IGNORECASE,
    ))


def _build_groq_messages(text: str, system_prompt: str) -> list[dict]:
    """Build a Groq-compatible message list including preserved chat history."""
    messages = [{"role": "system", "content": system_prompt}]
    for msg in _shared_ctx.get_chat_history():
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": text})
    return messages


async def _download_telegram_file(file_id: str, output_path: Path) -> Path:
    data = {"file_id": file_id}
    result = await _api_call("getFile", data)
    file_path = result.get("result", {}).get("file_path", "")
    if not file_path:
        raise RuntimeError("Telegram file path not available")

    # Preserve the real extension from Telegram so transcription uses an accepted file type.
    ext = Path(file_path).suffix.lower()
    if ext:
        output_path = output_path.with_suffix(ext)

    url = f"{TELEGRAM_API_URL}/file/bot{BOT_TOKEN}/{file_path}"
    client_kwargs = {"timeout": 90}
    if PROXY:
        client_kwargs["proxy"] = PROXY

    async with httpx.AsyncClient(**client_kwargs) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(resp.content)

    return output_path


async def _handle_voice_note(voice_obj: dict, chat_id: str):
    await send_message("Transcribing voice note...", chat_id=chat_id, parse_mode="")
    try:
        from voice import transcribe_audio_async

        file_id = voice_obj.get("file_id")
        if not file_id:
            raise RuntimeError("Voice file ID missing")

        output_dir = Path(__file__).resolve().parent / "telegram_voice"
        output_dir.mkdir(parents=True, exist_ok=True)
        local_path = output_dir / f"{file_id}.oga"
        local_path = await _download_telegram_file(file_id, local_path)
        transcript = await transcribe_audio_async(str(local_path))

        if not transcript:
            await send_message(
                "I could not transcribe that voice note. Please try again.",
                chat_id=chat_id,
                parse_mode=""
            )
            return

        await send_message(f"Transcribed: {transcript}", chat_id=chat_id, parse_mode="")
        await _handle_message(transcript, chat_id)
    except Exception as e:
        await send_message(f"Voice processing failed: {e}", chat_id=chat_id, parse_mode="")
async def _api_call(method: str, data: dict) -> dict:
    """Make a Telegram Bot API call."""
    if httpx is None:
        raise RuntimeError("httpx not installed")
    client_kwargs = {"timeout": 15}
    if PROXY:
        client_kwargs["proxy"] = PROXY
    async with httpx.AsyncClient(**client_kwargs) as client:
        resp = await client.post(f"{BASE_URL}/{method}", json=data)
        return resp.json()


async def get_updates() -> list:
    """Get recent messages sent to the bot (to find chat_id)."""
    result = await _api_call("getUpdates", {"limit": 5})
    return result.get("result", [])


async def send_message(text: str, chat_id: str = None, parse_mode: str = "HTML") -> dict:
    """Send a text message to the user."""
    cid = chat_id or CHAT_ID
    if not cid:
        raise RuntimeError("No chat_id configured. Run: python telegram_bot.py --setup")

    # Telegram max message length is 4096
    if len(text) > 4000:
        text = text[:4000] + "\n\n... (truncated)"

    return await _api_call("sendMessage", {
        "chat_id": cid,
        "text": text,
        "parse_mode": parse_mode,
    })


async def send_photo(photo_path: str, caption: str = "", chat_id: str = None) -> dict:
    """Send a screenshot image to the user."""
    cid = chat_id or CHAT_ID
    if not cid:
        raise RuntimeError("No chat_id configured")

    client_kwargs = {"timeout": 30}
    if PROXY:
        client_kwargs["proxy"] = PROXY
    async with httpx.AsyncClient(**client_kwargs) as client:
        with open(photo_path, "rb") as f:
            resp = await client.post(
                f"{BASE_URL}/sendPhoto",
                data={"chat_id": cid, "caption": caption[:1024]},
                files={"photo": f},
            )
        return resp.json()


# ── Format analysis result for Telegram ───────────────────────────────────────

def _markdown_to_telegram_html(text: str) -> str:
    """Convert markdown into Telegram-friendly HTML with better readability."""
    import re

    lines = text.split("\n")
    result = []
    in_code_block = False
    code_block_lines = []

    for line in lines:
        if line.strip().startswith("```"):
            if in_code_block:
                code_content = _escape("\n".join(code_block_lines))
                result.append(f"<pre><code>{code_content}</code></pre>")
                code_block_lines = []
                in_code_block = False
            else:
                in_code_block = True
                code_block_lines = []
            continue

        if in_code_block:
            code_block_lines.append(line)
            continue

        line = _escape(line)

        heading_match = re.match(r'^(#{1,4})\s+(.*)', line)
        if heading_match:
            heading_text = heading_match.group(2)
            result.append(f"\n<b>{'━' * 18}</b>")
            result.append(f"<b>🔹 {heading_text}</b>")
            continue

        line = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', line)
        line = re.sub(r'`(.+?)`', r'<code>\1</code>', line)
        line = re.sub(r'^\s*[\*\-]\s+', '• ', line)

        # Make numbered steps and key points stand out more
        if re.match(r'^\d+\.\s+', line):
            line = re.sub(r'^((?:\d+\.\s+))', r'<b>\1</b>', line)

        result.append(line)

    if in_code_block and code_block_lines:
        code_content = _escape("\n".join(code_block_lines))
        result.append(f"<pre><code>{code_content}</code></pre>")

    return "\n".join(result)


def format_result_for_telegram(result: dict) -> str:
    """Convert an analysis result dict into a highly readable Telegram message."""
    sc = result.get("screen_context", {})
    app = sc.get("active_process", "Unknown")
    window = sc.get("active_window", "")
    analysis = result.get("raw", "No analysis")
    elapsed = result.get("elapsed", 0)
    pipeline = result.get("pipeline", "")

    parts = []
    parts.append("<b>🖥️ SCREEN AGENT</b>")
    parts.append(f"📱 App: <code>{_escape(app)}</code>")
    if window:
        parts.append(f"🪟 Window: <code>{_escape(window[:80])}</code>")
    parts.append("")
    parts.append("<b>📌 Answer</b>")
    parts.append("")

    formatted_analysis = _markdown_to_telegram_html(analysis)
    parts.append(formatted_analysis)
    parts.append("")
    parts.append(f"<i>⏱️ {elapsed}s | {pipeline}</i>")

    return "\n".join(parts)


def _escape(text: str) -> str:
    """Escape HTML special chars for Telegram (used only when parse_mode=HTML)."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ── Push a capture result to Telegram ─────────────────────────────────────────

async def push_result(result: dict, send_screenshot: bool = True):
    """Send analysis result to Telegram with optional screenshot + answer images."""
    # 1. Send the text message (HTML formatted)
    try:
        msg = format_result_for_telegram(result)
        
        # Split into multiple messages if too long (Telegram limit: 4096 chars)
        if len(msg) > 4000:
            chunks = _split_message(msg, max_len=4000)
            for chunk in chunks:
                await send_message(chunk, parse_mode="HTML")
        else:
            await send_message(msg, parse_mode="HTML")
        print("  [TG] Text message sent")
    except Exception as e:
        print(f"  [TG] Failed to send formatted message: {e}")
        # Fallback to plain text if HTML fails
        try:
            raw_msg = result.get("raw", "No analysis")
            await send_message(raw_msg, parse_mode="")
            print("  [TG] Sent as plain text fallback")
        except Exception as e2:
            print(f"  [TG] Plain text fallback also failed: {e2}")

    # 2. Render the answer as large-font images and send them
    try:
        from render_answer import render_answer_image
        sc = result.get("screen_context", {})
        analysis = result.get("raw", "")
        if analysis and analysis.strip():
            image_paths = render_answer_image(
                analysis,
                window_title=sc.get("active_window", ""),
                app_name=sc.get("active_process", ""),
            )
            for idx, img_path in enumerate(image_paths):
                page_label = f"Page {idx+1}/{len(image_paths)}" if len(image_paths) > 1 else "Answer"
                await send_photo(img_path, caption=f"📖 {page_label}")
            print(f"  [TG] {len(image_paths)} answer image(s) sent")
    except Exception as e:
        print(f"  [TG] Answer image rendering failed: {e}")

    # 3. Send the original screenshot (optional)
    if send_screenshot:
        screenshot_path = result.get("screenshot", "")
        if screenshot_path and Path(screenshot_path).exists():
            try:
                await send_photo(screenshot_path, caption=f"Screenshot ({result.get('elapsed', '?')}s)")
            except Exception as e:
                print(f"  [TG] Failed to send screenshot: {e}")


def _split_message(text: str, max_len: int = 4000) -> list:
    """Split a long message into chunks, trying to break at newlines."""
    if len(text) <= max_len:
        return [text]
    
    chunks = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        
        # Find a good break point (double newline or newline)
        break_at = text.rfind("\n\n", 0, max_len)
        if break_at == -1:
            break_at = text.rfind("\n", 0, max_len)
        if break_at == -1:
            break_at = max_len
        
        chunks.append(text[:break_at])
        text = text[break_at:].lstrip("\n")
    
    return chunks


def push_result_sync(result: dict, send_screenshot: bool = True):
    """Synchronous wrapper."""
    try:
        asyncio.run(push_result(result, send_screenshot))
    except Exception as e:
        print(f"  [TG] push_result_sync error: {e}")


# ── Chat listener (polls for messages & replies via qwen3) ────────────────────

_last_update_id = 0


async def _get_new_messages() -> list:
    """Poll for new messages (long polling)."""
    global _last_update_id
    result = await _api_call("getUpdates", {
        "offset": _last_update_id + 1,
        "timeout": 10,
        "limit": 5,
    })
    messages = result.get("result", [])
    if messages:
        _last_update_id = messages[-1]["update_id"]
    return messages


_shared_ctx = None


def _is_followup_message(text: str) -> bool:
    """Detect whether the user is refining or correcting an earlier answer."""
    import re
    return bool(re.search(
        r"(?:\bno\b.*\b(i|you)\b|\bactually\b|\binstead\b|\brather\b|\bcorrection\b|"
        r"\bclarify\b|\bclarification\b|\bchange\b|\bedit\b|\bfix\b|\bplease use\b|\bwhat i meant\b|"
        r"\bi meant\b|\bnot that\b|\bwrong answer\b)",
        text,
        flags=re.IGNORECASE,
    ))


def _build_groq_messages(text: str, system_prompt: str) -> list[dict]:
    """Build a Groq-compatible message list including the preserved chat history."""
    messages = [{"role": "system", "content": system_prompt}]
    for msg in _shared_ctx.get_chat_history():
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": text})
    return messages


async def _handle_message(text: str, chat_id: str):
    """Process a user message and reply."""
    import re
    global _shared_ctx

    if _shared_ctx is None:
        from context import ContextManager
        _shared_ctx = ContextManager()

    lower = text.strip().lower()
    is_followup = _is_followup_message(text)

    # If the user sends a plain question (contains '?' or starts with a question word),
    # prefer answering it directly and do NOT force a screen-summary system prompt.
    is_direct_question = bool(re.search(r"\?|\bwhat\b|\bwho\b|\bwhen\b|\bwhere\b|\bwhy\b|\bhow\b|\bdefine\b|\bexplain\b", lower))

    # /capture command
    if lower == "/capture":
        await send_message("Capturing screen...", chat_id=chat_id, parse_mode="")
        try:
            from screenshot import capture_screen
            from vision import analyze_screen_async
            path, _ = capture_screen()
            result = await analyze_screen_async(path)
            _shared_ctx.update_screen(result)
            msg = format_result_for_telegram(result)
            await send_message(msg, chat_id=chat_id)
            if path and Path(path).exists():
                await send_photo(path, caption="Screenshot", chat_id=chat_id)
        except Exception as e:
            await send_message(f"Capture failed: {e}", chat_id=chat_id, parse_mode="")
        return

    # /help command
    if lower == "/help":
        await send_message(
            "Screen Agent Bot\n\n/capture - Capture screen\n/fix <text> - Correct the previous answer\n/help - Show help\n\nOr type any question!",
            chat_id=chat_id, parse_mode=""
        )
        return

    # /fix command
    if lower.startswith("/fix"):
        correction = text[len("/fix"):].strip()
        if not correction:
            await send_message(
                "Please send the corrected question after /fix, e.g. /fix I meant...",
                chat_id=chat_id,
                parse_mode=""
            )
            return
        text = correction
        await send_message("Okay, applying your correction...", chat_id=chat_id, parse_mode="")

    # Regular chat
    await send_message("Thinking...", chat_id=chat_id, parse_mode="")
    try:
        from config import API_BACKEND

        if is_direct_question:
            system_prompt = (
                "You are a helpful assistant. Answer the user's question directly and concisely. "
                "Do NOT summarize or infer the user's screen context unless the user explicitly asks you to."
            )
        else:
            system_prompt = _shared_ctx.build_system_prompt()

        if API_BACKEND == "groq":
            from groq_client import groq_chat
            messages = _build_groq_messages(text, system_prompt)
            resp = await groq_chat(messages, max_tokens=1500)
            content = resp["content"]
            elapsed = resp["elapsed"]
        else:
            from chat import chat_async
            resp = await chat_async(text, _shared_ctx)
            content = resp.get("content", "No response")
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            elapsed = resp.get("elapsed", 0)

        if not content:
            content = "No response generated. Try again."

        _shared_ctx.add_message("user", text)
        _shared_ctx.add_message("assistant", content)

        reply = _escape(content) + f"\n\n{elapsed}s"
        await send_message(reply, chat_id=chat_id, parse_mode="")
    except Exception as e:
        await send_message(f"Error: {e}", chat_id=chat_id, parse_mode="")


async def listen_loop():
    """Main polling loop — listens for Telegram messages and replies."""
    print("  [OK] Bot is listening for messages...")
    print("  Send a message to your bot on Telegram!\n")

    while True:
        try:
            updates = await _get_new_messages()
            for update in updates:
                msg = update.get("message", {})
                text = msg.get("text", "")
                voice = msg.get("voice") or msg.get("audio")
                chat_id = str(msg.get("chat", {}).get("id", ""))
                user = msg.get("chat", {}).get("first_name", "User")

                if text and chat_id:
                    print(f"  [{user}] {text[:60]}")
                    await _handle_message(text, chat_id)
                elif voice and chat_id:
                    print(f"  [{user}] Voice note received")
                    await _handle_voice_note(voice, chat_id)

        except asyncio.CancelledError:
            raise
        except KeyboardInterrupt:
            print("\n  [OK] Stopped listening.")
            break
        except Exception as e:
            print(f"  [!] Polling error: {e}")
            await asyncio.sleep(5)


def start_listener_thread():
    """Start the Telegram listener in a background thread (for use with server.py)."""
    import threading

    def _run():
        asyncio.run(listen_loop())

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


# ── Setup / CLI ───────────────────────────────────────────────────────────────

async def setup():
    """Interactive setup: find chat_id from recent messages."""
    global BOT_TOKEN, CHAT_ID, BASE_URL

    token = _load_token()
    if not token:
        print("\n  No TELEGRAM_BOT_TOKEN found.")
        print("  1. Open Telegram -> search @BotFather")
        print("  2. Send /newbot and follow the steps")
        print("  3. Copy the token and paste below:\n")
        token = input("  Bot Token: ").strip()
        if not token:
            print("  [X] No token provided.")
            return

        # Save to .env
        if ENV_PATH.exists():
            content = ENV_PATH.read_text()
            content += f"\nTELEGRAM_BOT_TOKEN={token}\n"
        else:
            content = f"TELEGRAM_BOT_TOKEN={token}\n"
        ENV_PATH.write_text(content)
        print(f"  [OK] Token saved to .env")

    BOT_TOKEN = token
    BASE_URL = f"https://api.telegram.org/bot{BOT_TOKEN}"

    print("\n  Now send any message to your bot in Telegram...")
    print("  Waiting for your message", end="", flush=True)

    for _ in range(30):
        updates = await get_updates()
        if updates:
            chat_id = str(updates[-1]["message"]["chat"]["id"])
            user = updates[-1]["message"]["chat"].get("first_name", "User")
            _save_chat_id(chat_id)
            CHAT_ID = chat_id
            print(f"\n\n  [OK] Found you! Hello {user}")
            print(f"  [OK] Chat ID: {chat_id} (saved)")

            # Send a test message
            await send_message("<b>Screen Agent connected!</b>\n\nPress Ctrl+Alt+S on your PC to capture and analyze your screen. Results will appear here.")
            print("  [OK] Test message sent to Telegram!\n")
            return
        print(".", end="", flush=True)
        await asyncio.sleep(2)

    print("\n  [X] Timed out. Make sure you sent a message to your bot.")


if __name__ == "__main__":
    import sys
    if "--setup" in sys.argv:
        asyncio.run(setup())
    elif "--test" in sys.argv:
        asyncio.run(send_message("<b>Test from Screen Agent</b>\n\nIf you see this, the bot is working!"))
        print("[OK] Test message sent.")
    elif "--listen" in sys.argv:
        print("\n  Screen Agent Telegram Bot")
        print("  Commands: /capture, /help, or ask any question\n")
        asyncio.run(listen_loop())
    else:
        print("Usage:")
        print("  python telegram_bot.py --setup    Setup bot token and chat ID")
        print("  python telegram_bot.py --test     Send a test message")
        print("  python telegram_bot.py --listen   Start listening for messages")

