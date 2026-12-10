# VeriMed-X One-Click Startup Script (Windows PowerShell)
# Usage: .\start.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path ".env")) {
    Write-Error ".env not found in $Root. Copy .env.example to .env and fill in your keys."
    exit 1
}

# 1. Start PostgreSQL + pgvector via Docker (if Docker is running)
if (Get-Command docker -ErrorAction SilentlyContinue) {
    Write-Host "[1/3] Starting PostgreSQL (pgvector) container..." -ForegroundColor Cyan
    docker compose up -d db
} else {
    Write-Host "[1/3] Docker not found; assuming PostgreSQL is already running locally." -ForegroundColor Yellow
}

# 2. Start FastAPI backend in a new PowerShell window
Write-Host "[2/3] Starting FastAPI backend on http://localhost:8000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$Root'; .\.venv\Scripts\uvicorn.exe backend.api.main:app --host 0.0.0.0 --port 8000 --reload"
)

# 3. Start React frontend in a new PowerShell window
Write-Host "[3/3] Starting React frontend on http://localhost:5173 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$Root\frontend'; npm run dev"
)

Write-Host ""
Write-Host "VeriMed-X is starting up:" -ForegroundColor Green
Write-Host "  Frontend : http://localhost:5173"
Write-Host "  Backend  : http://localhost:8000/docs"
