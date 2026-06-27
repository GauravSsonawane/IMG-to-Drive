"""
Chat module — supports Groq (cloud) and Ollama (local).

The chat model receives the latest screen context via the system prompt
so it never needs to re-run the screen analysis for follow-up questions.
"""

import asyncio
import re
import time

from config import (
    API_BACKEND,
    OLLAMA_URL, CHAT_MODEL, CHAT_TIMEOUT, CHAT_KEEP_ALIVE, CHAT_NUM_PREDICT,
)
from context import ContextManager


async def chat_async(user_message: str, ctx: ContextManager, system_prompt: str | None = None) -> dict:
    """Send a chat message and return the model's response.

    Returns:
        {"role": "assistant", "content": ..., "model": ..., "elapsed": ...}
    """
    system_prompt = system_prompt or ctx.build_system_prompt()
    messages = [{"role": "system", "content": system_prompt}]

    for msg in ctx.get_chat_history():
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    t0 = time.perf_counter()

    if API_BACKEND == "groq":
        content, model = await _chat_groq(messages)
    else:
        content, model = await _chat_ollama(messages)

    elapsed = round(time.perf_counter() - t0, 2)

    ctx.add_message("user", user_message)
    ctx.add_message("assistant", content)

    return {
        "role": "assistant",
        "content": content,
        "model": model,
        "elapsed": elapsed,
    }


async def _chat_groq(messages: list) -> tuple[str, str]:
    """Chat via Groq cloud API."""
    from groq_client import groq_chat
    result = await groq_chat(messages, max_tokens=1500)
    return result["content"], result["model"]


async def _chat_ollama(messages: list) -> tuple[str, str]:
    """Chat via local Ollama."""
    from ollama import AsyncClient
    client = AsyncClient(host=OLLAMA_URL)

    resp = await asyncio.wait_for(
        client.chat(
            model=CHAT_MODEL,
            messages=messages,
            options={"num_predict": CHAT_NUM_PREDICT},
            keep_alive=CHAT_KEEP_ALIVE,
        ),
        timeout=CHAT_TIMEOUT,
    )

    raw = resp.get("message", {}).get("content", "")
    # Strip qwen3 think tags
    content = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if not content:
        match = re.search(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
        content = match.group(1).strip() if match else raw.strip()

    return content, CHAT_MODEL


def chat(user_message: str, ctx: ContextManager) -> dict:
    """Synchronous wrapper."""
    return asyncio.run(chat_async(user_message, ctx))
