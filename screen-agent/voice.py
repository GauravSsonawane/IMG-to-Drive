"""
Voice capture and question-answer workflow.

Press a hotkey to record a short voice clip, transcribe it, ask the LLM to
extract the question and answer it, and push the result to Telegram.
"""

import asyncio
import os
import wave
from pathlib import Path
from typing import Optional

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover - optional runtime dependency
    sd = None

from config import GROQ_API_KEY

VOICE_RECORD_SECONDS = int(os.getenv("VOICE_RECORD_SECONDS", "12"))
VOICE_SAMPLE_RATE = int(os.getenv("VOICE_SAMPLE_RATE", "16000"))
VOICE_CHANNELS = int(os.getenv("VOICE_CHANNELS", "1"))
VOICE_OUTPUT_DIR = Path(__file__).resolve().parent / "voice_recordings"
VOICE_OUTPUT_PATH = VOICE_OUTPUT_DIR / "last_recording.wav"
GROQ_WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3")


def normalize_transcript(text: str) -> str:
    """Clean up a transcript before sending it to the LLM."""
    if not text:
        return ""
    return " ".join(text.replace("\n", " ").split())


def build_voice_prompt(transcript: str) -> str:
    """Create a prompt that asks the LLM to extract the question and answer it."""
    cleaned = normalize_transcript(transcript)
    return (
        "You are a helpful assistant. The user spoke a question. "
        "First extract the core question from the transcript, then answer that question directly and clearly. "
        "If the transcript is not a clear question, ask for clarification briefly.\n\n"
        f"Transcript:\n{cleaned}"
    )


def _audio_mime_type(audio_path: str) -> str:
    """Return the MIME type for an audio file based on its extension."""
    ext = Path(audio_path).suffix.lower().lstrip('.')
    return {
        'wav': 'audio/wav',
        'ogg': 'audio/ogg',
        'oga': 'audio/ogg',
        'opus': 'audio/ogg',
        'mp3': 'audio/mpeg',
        'mp4': 'audio/mp4',
        'm4a': 'audio/mp4',
        'webm': 'audio/webm',
    }.get(ext, 'audio/wav')


def record_audio(output_path: Optional[Path] = None, duration: int = None) -> Path:
    """Record a short WAV clip from the default microphone."""
    if sd is None:
        raise RuntimeError("sounddevice is not installed. Install it with: pip install sounddevice")

    output_path = output_path or VOICE_OUTPUT_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = duration if duration is not None else VOICE_RECORD_SECONDS

    print(f"[VOICE] Recording for {duration}s...")
    audio = sd.rec(
        int(duration * VOICE_SAMPLE_RATE),
        samplerate=VOICE_SAMPLE_RATE,
        channels=VOICE_CHANNELS,
        dtype="int16",
    )
    sd.wait()

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(VOICE_CHANNELS)
        wav_file.setsampwidth(2)
        wav_file.setframerate(VOICE_SAMPLE_RATE)
        wav_file.writeframes(audio.tobytes())

    print(f"[VOICE] Saved to {output_path}")
    return output_path


async def transcribe_audio_async(audio_path: str) -> str:
    """Transcribe an audio file using Groq's speech-to-text API."""
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to your .env file to use voice transcription."
        )

    import httpx

    with open(audio_path, "rb") as audio_file:
        mime_type = _audio_mime_type(audio_path)
        files = [("file", (Path(audio_path).name, audio_file, mime_type))]
        data = {"model": GROQ_WHISPER_MODEL}
        async with httpx.AsyncClient(timeout=90) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                files=files,
                data=data,
            )

    if resp.status_code != 200:
        error_text = resp.text[:300]
        raise RuntimeError(f"Groq transcription error ({resp.status_code}): {error_text}")

    payload = resp.json()
    return normalize_transcript(payload.get("text", ""))


async def answer_transcript_async(transcript: str) -> str:
    """Ask the LLM to extract the question from speech and answer it."""
    cleaned = normalize_transcript(transcript)
    if not cleaned:
        return "I could not hear a clear question. Please try again."

    from groq_client import groq_chat

    messages = [
        {"role": "system", "content": build_voice_prompt(cleaned)},
        {"role": "user", "content": cleaned},
    ]
    result = await groq_chat(messages, max_tokens=1200)
    return result.get("content", "No answer generated.").strip()


def transcribe_audio(audio_path: str) -> str:
    """Synchronous wrapper for transcription."""
    return asyncio.run(transcribe_audio_async(audio_path))


def answer_transcript(transcript: str) -> str:
    """Synchronous wrapper for answering a transcribed question."""
    return asyncio.run(answer_transcript_async(transcript))


def send_answer_to_telegram(answer: str) -> None:
    """Send the final answer to Telegram using the existing bot integration."""
    from telegram_bot import send_message

    try:
        asyncio.run(send_message(answer, parse_mode=""))
        print("[VOICE] Answer sent to Telegram")
    except Exception as exc:  # pragma: no cover - runtime fallback
        print(f"[VOICE] Telegram send failed: {exc}")


def process_voice_recording(audio_path: Optional[Path] = None) -> str:
    """Record, transcribe, answer, and push the result to Telegram."""
    path = record_audio(audio_path)
    transcript = transcribe_audio(str(path))
    print(f"[VOICE] Transcript: {transcript}")
    answer = answer_transcript(transcript)
    print(f"[VOICE] Answer: {answer}")
    send_answer_to_telegram(answer)
    return answer
