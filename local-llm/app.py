"""
Local-LLM — FastAPI proxy for Ollama generation.

Uses a persistent connection pool to avoid per-request TCP handshake overhead
(saves ~20-50ms per request vs creating a new httpx.AsyncClient each time).
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage a shared HTTP client with connection pooling."""
    app.state.http = httpx.AsyncClient(
        base_url=OLLAMA_URL,
        timeout=httpx.Timeout(120.0, connect=10.0),
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
    )
    yield
    await app.state.http.aclose()


app = FastAPI(lifespan=lifespan)


class GenRequest(BaseModel):
    model: str = "llama3.2:3b"
    prompt: str
    max_tokens: int = 256


@app.get("/health")
async def health():
    """Check that Ollama is reachable."""
    try:
        r = await app.state.http.get("/api/tags")
        r.raise_for_status()
        return {"status": "ok", "ollama": "reachable"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama unreachable: {e}")


@app.post("/generate")
async def generate(req: GenRequest):
    try:
        r = await app.state.http.post("/v1/complete", json={
            "model": req.model,
            "prompt": req.prompt,
            "max_tokens": req.max_tokens,
        })
        r.raise_for_status()
        return r.json()
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Ollama request timed out")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=str(e))
