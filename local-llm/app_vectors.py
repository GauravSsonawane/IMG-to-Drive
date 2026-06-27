"""
Local-LLM — FastAPI vector store + embedding endpoints.

Uses a persistent httpx connection pool and proper error handling.
"""

from contextlib import asynccontextmanager
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
import os

from vector_store import init_db, upsert, search as vs_search

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text:latest")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize DB and create a shared HTTP client with connection pooling."""
    init_db()
    app.state.http = httpx.AsyncClient(
        base_url=OLLAMA_URL,
        timeout=httpx.Timeout(60.0, connect=10.0),
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
    )
    yield
    await app.state.http.aclose()


app = FastAPI(lifespan=lifespan)


class UpsertReq(BaseModel):
    id: str
    text: str


class SearchReq(BaseModel):
    query: str
    top_k: int = 5


async def _get_embedding(client: httpx.AsyncClient, text: str) -> list[float]:
    """Fetch an embedding vector from Ollama. Raises HTTPException on failure."""
    try:
        r = await client.post("/v1/embeddings", json={
            "model": EMBED_MODEL,
            "input": text,
        })
        r.raise_for_status()
        data = r.json()
        vector = data.get("data", [{}])[0].get("embedding")
        if vector is None:
            raise ValueError("No embedding in response")
        return vector
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Embedding request timed out")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=str(e))


@app.get("/health")
async def health():
    """Check that Ollama is reachable."""
    try:
        r = await app.state.http.get("/api/tags")
        r.raise_for_status()
        return {"status": "ok", "ollama": "reachable"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama unreachable: {e}")


@app.post("/embed")
async def embed_text(text: str):
    t0 = time.perf_counter()
    vector = await _get_embedding(app.state.http, text)
    elapsed = time.perf_counter() - t0
    return {"embedding": vector, "elapsed": round(elapsed, 3)}


@app.post("/upsert")
async def upsert_route(req: UpsertReq):
    t0 = time.perf_counter()
    vector = await _get_embedding(app.state.http, req.text)
    upsert(req.id, req.text, vector)
    elapsed = time.perf_counter() - t0
    return {"id": req.id, "status": "ok", "elapsed": round(elapsed, 3)}


@app.post("/search")
async def search_route(req: SearchReq):
    t0 = time.perf_counter()
    vector = await _get_embedding(app.state.http, req.query)
    results = vs_search(vector, top_k=req.top_k)
    elapsed = time.perf_counter() - t0
    return {"results": results, "elapsed": round(elapsed, 3)}
