<#
Start the FastAPI server (foreground). Run after activating the venv.
#>

.\.venv\Scripts\Activate.ps1
uvicorn app_vectors:app --host 127.0.0.1 --port 8001