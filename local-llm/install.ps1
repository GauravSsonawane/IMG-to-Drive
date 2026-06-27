<#
Non-admin installer: creates a virtual environment and installs requirements.
Run from PowerShell in the project root.
#>

python -m venv .venv
Write-Host "Created venv at .venv"

# Use the venv python to install without requiring activation
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Dependencies installed. To activate run: .\.venv\Scripts\Activate.ps1"
Write-Host "Start the API: uvicorn app_vectors:app --host 127.0.0.1 --port 8001"