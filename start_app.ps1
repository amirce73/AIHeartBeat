# PulseRadar AI — Dual Launcher (Backend FastAPI + Frontend Vite)
Write-Host "Starting PulseRadar AI Backend (Port 8000) & Frontend (Port 5173)..." -ForegroundColor Cyan

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendCmd = "Set-Location '$root\backend'; .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
$frontendCmd = "Set-Location '$root\frontend'; npm run dev"

Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCmd
Start-Process powershell -ArgumentList "-NoExit", "-Command", $frontendCmd

Write-Host "Dashboard URL: http://127.0.0.1:5173" -ForegroundColor Green
Write-Host "API Docs URL : http://127.0.0.1:8000/docs" -ForegroundColor Green

