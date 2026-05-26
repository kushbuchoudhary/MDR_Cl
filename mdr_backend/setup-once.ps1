# One-time setup (Windows) — run from mdr_backend folder
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== MDR one-time setup ==="

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example"
}

# Optional: create venv (skip if you already use global Python with packages installed)
if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment (optional)..."
    python -m venv venv
    Write-Host "Activate later with: .\venv\Scripts\Activate.ps1"
}

$activate = "venv\Scripts\Activate.ps1"
if (Test-Path $activate) { . $activate }

Write-Host "Installing Python packages (may take several minutes)..."
pip install -r requirements.txt

Write-Host "Creating admin user..."
python setup.py

Write-Host ""
Write-Host "Setup done. Next:"
Write-Host "  Terminal 1: .\start-mongodb.ps1"
Write-Host "  Terminal 2: .\start-app.ps1"
Write-Host "  Browser:    http://localhost:5000"
Write-Host "  Login:      admin@hospital.com / Admin@123456"
