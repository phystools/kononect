@echo off
title Kononect v4.1.3 - 127Hz Extreme Kinect + Auto-GPU 120Hz Amethyst Daemon
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [*] First-time setup detected - auto-installing Kononect dependencies and models...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -NonInteractive -SkipFirmware -Headless
    if errorlevel 1 (
        echo [!] Automatic setup failed. Run install.bat to see full details.
        pause
        exit /b 1
    )
)
"%PY%" "%~dp0install_deps.py" --ensure --headless
if errorlevel 1 (
    echo [!] Failed to verify/install Kononect dependencies.
    pause
    exit /b 1
)
"%PY%" "%~dp0kinect_120hz_tracker.py" --amethyst --quality balanced --hw-profile extreme %*
pause
