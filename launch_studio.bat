@echo off
title Kononect Studio v4.1.3 - SDK Previewer & Skeleton Tracker
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [*] First-time setup detected - auto-installing Kononect Studio, GPU runtime, and v4.0 models...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -NonInteractive -SkipFirmware
    if errorlevel 1 (
        echo [!] Automatic setup failed. Run install.bat to see full details.
        pause
        exit /b 1
    )
)
"%PY%" "%~dp0install_deps.py" --ensure
if errorlevel 1 (
    echo [!] Failed to verify/install Kononect Studio dependencies.
    pause
    exit /b 1
)
"%PY%" -m kononect.studio %*
pause
