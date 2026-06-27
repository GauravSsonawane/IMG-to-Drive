"""
Screen analysis pipeline — Groq Vision + optional Ollama fallback.

Pipeline (simplified):
  1. Screenshot (JPEG)    -> captured by server.py                    (~80ms)
  2. Windows API (ctypes) -> gets window title + app name              (~2ms)
  3. Groq Vision model    -> reads text from screenshot + answers      (~3-8s)

No clipboard capture needed — the vision model reads text directly from the image.
"""

import asyncio
import re
import time
import sys

from config import (
    API_BACKEND, ANALYSIS_PROMPT,
    OLLAMA_URL, TEXT_MODEL, TEXT_TIMEOUT, TEXT_NUM_PREDICT, TEXT_KEEP_ALIVE,
)


def _strip_think_tags(text: str) -> str:
    """Extract useful content from qwen3 responses that use <think> tags."""
    after = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if after:
        return after
    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def _get_window_info() -> dict:
    """Get the active window title and process name using Win32 API.
    
    This is instant (~2ms), no keyboard simulation needed.
    """
    try:
        from screen_reader import get_foreground_window_title, get_foreground_process_name, _safe_str
        title = _safe_str(get_foreground_window_title())
        process = _safe_str(get_foreground_process_name())
        return {"active_window": title, "active_process": process}
    except Exception:
        return {"active_window": "", "active_process": ""}


async def _analyze_groq_vision(image_path: str, window_info: dict) -> str:
    """Send the screenshot to Groq's vision model and get analysis."""
    from groq_client import groq_vision_analyze
    from config import QA_ANALYSIS_PROMPT

    # Build context from window info
    context = ""
    if window_info.get("active_window"):
        context += f"Active window: {window_info['active_window']}\n"
    if window_info.get("active_process"):
        context += f"Active app: {window_info['active_process']}\n"

    # Use the QA prompt since the vision model should answer questions from the screen
    prompt = QA_ANALYSIS_PROMPT

    result = await groq_vision_analyze(image_path, prompt, extra_context=context)
    return result["content"]


async def _analyze_ollama(context_text: str) -> str:
    """Analyze using local Ollama (~5-25s on CPU)."""
    try:
        from ollama import AsyncClient
    except ImportError:
        return f"[ollama not installed]\n\nRaw context:\n{context_text}"

    client = AsyncClient(host=OLLAMA_URL)
    prompt = f"{context_text}\n\n{ANALYSIS_PROMPT}"

    resp = await asyncio.wait_for(
        client.chat(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": TEXT_NUM_PREDICT},
            keep_alive=TEXT_KEEP_ALIVE,
        ),
        timeout=TEXT_TIMEOUT,
    )
    raw = resp.get("message", {}).get("content", "")
    return _strip_think_tags(raw)


async def analyze_screen_async(image_path: str) -> dict:
    """Analyze the screen using the vision model.
    
    Simply sends the screenshot to Groq's vision model which reads all text
    from the image and answers any questions shown.

    Returns:
        {
            "raw": <analysis/help text>,
            "screen_context": <dict with window info>,
            "pipeline": "groq_vision" or "ollama",
            "elapsed": <total seconds>,
            "timings": {"window_info": ..., "analysis": ...},
        }
    """
    t0 = time.perf_counter()
    timings = {}

    # -- Step 1: Get window title + process name (instant, no keyboard sim) --
    t_info = time.perf_counter()
    window_info = _get_window_info()
    timings["window_info"] = round(time.perf_counter() - t_info, 3)

    print(f"  >> Window: {window_info.get('active_window', '?')[:60]}")
    print(f"  >> App: {window_info.get('active_process', '?')}")

    # Build screen_context for backward compat with telegram formatting
    screen_ctx = {
        "active_window": window_info.get("active_window", ""),
        "active_process": window_info.get("active_process", ""),
        "clipboard": "",  # Not used — vision model reads from image
        "visible_windows": [],
        "summary_text": f"Active window: {window_info.get('active_window', '')}\nActive app: {window_info.get('active_process', '')}",
    }

    # -- Step 2: Analyze with vision model --
    backend = API_BACKEND
    t_analysis = time.perf_counter()

    try:
        if backend == "groq":
            print(f"  >> Sending screenshot to Groq vision model...", end="", flush=True)
            analysis = await _analyze_groq_vision(image_path, window_info)
            backend = "groq_vision"
        else:
            print(f"  >> Analyzing with {backend}...", end="", flush=True)
            analysis = await _analyze_ollama(screen_ctx["summary_text"])
    except Exception as e:
        analysis = f"[Error: {e}]"
        print(f"\n  [!] Analysis error: {e}")
        # Fallback to ollama if groq vision fails
        if backend == "groq":
            print("  >> Falling back to Ollama...", end="", flush=True)
            try:
                analysis = await _analyze_ollama(screen_ctx["summary_text"])
                backend = "ollama_fallback"
            except Exception:
                pass

    timings["analysis"] = round(time.perf_counter() - t_analysis, 2)
    print(" done.")

    return {
        "raw": analysis,
        "screen_context": screen_ctx,
        "pipeline": backend,
        "elapsed": round(time.perf_counter() - t0, 2),
        "timings": timings,
    }


def analyze_screen(image_path: str) -> dict:
    """Synchronous wrapper."""
    return asyncio.run(analyze_screen_async(image_path))
