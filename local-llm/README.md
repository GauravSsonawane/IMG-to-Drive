# Local-LLM (Ollama + FastAPI) — Minimal Setup

Local, free, non-admin setup that proxies Ollama locally and provides a tiny vector store.

Quick steps (PowerShell):

1. Create venv and install:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

2. Start the API (foreground):

```powershell
uvicorn app_vectors:app --host 127.0.0.1 --port 8001
```

3. Endpoints:
- `POST /upsert` — body `{ "id":"<id>", "text":"<text>" }` (upserts a doc and its embedding)
- `POST /search` — body `{ "query":"...", "top_k":3 }` (returns nearest docs)

Files in this folder:
- `vector_store.py` — small SQLite vector store
- `app_vectors.py` — FastAPI endpoints that call Ollama's embedding endpoint
- `app.py` — simple proxy (optional)
- `requirements.txt`, `install.ps1`, `start.ps1` — install/start helpers

Notes:
- Assumes Ollama is running locally at `http://localhost:11434`.
- To use a direct ggml runtime fallback, I can add CLI parsing and a local embedding path next.
