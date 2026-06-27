"""
Centralized configuration for the screen-agent pipeline.
All tuneable knobs live here — models, timeouts, image quality, context limits.

OPTIMIZED FOR: Cloud API (Groq) for fast, high-quality code analysis.
Pipeline: Windows API text capture -> Groq (llama-3.3-70b) -> Telegram
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass  # python-dotenv is optional


# -- API Backend ---------------------------------------------------------------
# "groq" = Groq cloud API (fast, free tier)
# "ollama" = Local Ollama (slow on CPU)
API_BACKEND = os.getenv("API_BACKEND", "groq")

# -- Groq Cloud API -----------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_TIMEOUT = int(os.getenv("GROQ_TIMEOUT", "30"))
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "2048"))
GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

# -- Ollama (local fallback) ---------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
TEXT_MODEL = os.getenv("TEXT_MODEL", "qwen3:0.6b")
TEXT_TIMEOUT = int(os.getenv("TEXT_TIMEOUT", "30"))
TEXT_NUM_PREDICT = int(os.getenv("TEXT_NUM_PREDICT", "400"))
TEXT_KEEP_ALIVE = os.getenv("TEXT_KEEP_ALIVE", "15m")

# -- Chat model ----------------------------------------------------------------
CHAT_MODEL = os.getenv("CHAT_MODEL", GROQ_MODEL if API_BACKEND == "groq" else "qwen3:1.7b")
CHAT_TIMEOUT = int(os.getenv("CHAT_TIMEOUT", "30"))
CHAT_KEEP_ALIVE = os.getenv("CHAT_KEEP_ALIVE", "15m")
CHAT_NUM_PREDICT = int(os.getenv("CHAT_NUM_PREDICT", "800"))

# -- Screenshot / Image -------------------------------------------------------
SCREENSHOT_DIR = os.getenv("SCREENSHOT_DIR", "screenshots")
SCREENSHOT_FORMAT = "jpeg"
SCREENSHOT_QUALITY = int(os.getenv("SCREENSHOT_QUALITY", "50"))
IMAGE_MAX_WIDTH = int(os.getenv("IMAGE_MAX_WIDTH", "720"))
CAPTURE_MONITOR = int(os.getenv("CAPTURE_MONITOR", "1"))

# -- Screen capture behavior ---------------------------------------------------
AUTO_COPY = os.getenv("AUTO_COPY", "true").lower() == "true"

# -- Context / Memory ---------------------------------------------------------
MAX_CHAT_HISTORY = int(os.getenv("MAX_CHAT_HISTORY", "20"))
CONTEXT_PERSIST_PATH = os.getenv(
    "CONTEXT_PERSIST_PATH",
    str(Path(__file__).resolve().parent / "context_state.json"),
)

# -- Prompts -------------------------------------------------------------------
ANALYSIS_PROMPT = """You are an expert technical assistant. The user has captured their screen and needs help.

Auto-detect what they're working on from the context:
- If it's a LeetCode/coding problem: explain the approach and provide an optimal solution
- If it's SQL: write or fix the SQL query
- If it's Python/code: debug, explain, or improve the code
- If it's ML/data processing: help with the pipeline, model, or data transformation
- If it's an error/traceback: explain what went wrong and how to fix it
- If it's documentation/article: summarize the key points

RULES:
- Always respond in the SAME language/framework as the input (SQL stays SQL, Python stays Python, etc.)
- Be concise but complete
- Include working code in fenced code blocks
- If solving a problem, briefly explain your approach before the code
"""

# When a captured screen contains an explicit question (e.g. "Write a function...", or ends with '?'),
# prefer a direct Q&A style: answer the question and include working code examples when applicable.
QA_ANALYSIS_PROMPT = os.getenv(
    "QA_ANALYSIS_PROMPT",
    "You are a helpful technical assistant. The user captured a question on their screen. "
    "Answer the question directly, thoroughly, and with clear structure. "
    "Use numbered lists, bullet points, and headings for readability. "
    "If the question involves code, data science, or ML: provide a complete working Python implementation with comments. "
    "If the question asks about feature engineering, model building, or methodology: explain each step and provide code. "
    "Include brief explanation and any assumptions.",
)
