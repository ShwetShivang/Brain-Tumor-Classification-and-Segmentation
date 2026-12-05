@echo off
setlocal
cd /d "%~dp0"

where python.exe >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python and add it to PATH.
    pause
    exit /b 1
)

if not exist "frontend\dist\index.html" (
    echo Building the NeuroLens frontend...
    call npm.cmd --prefix frontend run build
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

set "NO_ALBUMENTATIONS_UPDATE=1"
set "NEUROLENS_URL=http://127.0.0.1:8766"
echo Starting NeuroLens. The first startup may take a minute.
start "NeuroLens server - keep this window open" cmd.exe /k python -m uvicorn app.api_server:app --host 127.0.0.1 --port 8766

powershell.exe -NoProfile -Command "$deadline = (Get-Date).AddSeconds(90); do { try { $status = Invoke-RestMethod ($env:NEUROLENS_URL + '/api/status') -TimeoutSec 2; if ($null -ne $status.components.cnn) { Start-Process ($env:NEUROLENS_URL + '/'); exit 0 } } catch {} Start-Sleep -Seconds 1 } while ((Get-Date) -lt $deadline); exit 1"
if errorlevel 1 (
    echo NeuroLens did not respond. Check the NeuroLens server window for the startup error.
    pause
    exit /b 1
)
