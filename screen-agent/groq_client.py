"""
Groq cloud API client — fast, high-quality LLM inference.

Uses httpx (already installed) to call Groq's OpenAI-compatible API.
No pip install needed. Free tier: 30 req/min, 14,400 req/day.

Response speed: ~1-3 seconds for code analysis (vs 25-60s local).
Model quality: llama-3.3-70b-versatile (vs qwen3:0.6b local).
"""

import httpx
from config import GROQ_API_KEY, GROQ_MODEL, GROQ_TIMEOUT, GROQ_MAX_TOKENS

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


async def groq_chat(messages: list, model: str = None, max_tokens: int = None) -> dict:
    """Send a chat completion request to Groq.

    Args:
        messages: List of {"role": ..., "content": ...} dicts
        model: Override model name
        max_tokens: Override max tokens

    Returns:
        {"content": <response text>, "model": <model>, "usage": {...}, "elapsed": <seconds>}
    """
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY not set. Get a free key at https://console.groq.com/keys\n"
            "Then add to .env: GROQ_API_KEY=gsk_..."
        )

    import time
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=GROQ_TIMEOUT) as client:
        resp = await client.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": model or GROQ_MODEL,
                "messages": messages,
                "max_tokens": max_tokens or GROQ_MAX_TOKENS,
                "temperature": 0.3,
            },
        )

    elapsed = round(time.perf_counter() - t0, 2)

    if resp.status_code != 200:
        error = resp.text[:300]
        raise RuntimeError(f"Groq API error ({resp.status_code}): {error}")

    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})

    return {
        "content": content,
        "model": data.get("model", GROQ_MODEL),
        "usage": usage,
        "elapsed": elapsed,
    }


async def groq_analyze(screen_context: str, prompt: str) -> str:
    """Analyze screen context using Groq."""
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": screen_context},
    ]
    result = await groq_chat(messages)
    return result["content"]


async def groq_vision_analyze(image_path: str, prompt: str, extra_context: str = "") -> dict:
    """Analyze a screenshot image using Groq's vision model.
    
    Sends the image directly to the model — no clipboard/OCR needed.
    The model reads the text from the image and answers any questions.
    
    Args:
        image_path: Path to the screenshot image (JPEG/PNG)
        prompt: System prompt for the analysis
        extra_context: Optional extra text context (window title, etc.)
    
    Returns:
        {"content": <response>, "model": <model>, "elapsed": <seconds>}
    """
    import base64
    from config import GROQ_VISION_MODEL

    # Read and base64 encode the image
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    # Determine image MIME type
    ext = image_path.lower().rsplit(".", 1)[-1] if "." in image_path else "jpeg"
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}.get(ext, "image/jpeg")

    # Build the message with image
    user_content = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{image_data}"}
        },
    ]
    
    # Add text context if available
    text_part = "Read ALL text visible in this screenshot and answer any questions shown."
    if extra_context:
        text_part += f"\n\nAdditional context:\n{extra_context}"
    user_content.append({"type": "text", "text": text_part})

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_content},
    ]

    result = await groq_chat(messages, model=GROQ_VISION_MODEL)
    return result


if __name__ == "__main__":
    import asyncio
    result = asyncio.run(groq_chat([
        {"role": "user", "content": "Say hello in one sentence."}
    ]))
    print(f"Response: {result['content']}")
    print(f"Model: {result['model']}")
    print(f"Time: {result['elapsed']}s")

