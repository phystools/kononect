@echo off
title Kononect Universal Kinect Firmware Grabber (Read-Only)
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo.
set /p MODEL_NUM="Enter the 4-digit Model Number from the bottom of your Kinect (e.g. 1414, 1473, 1517 — or press Enter to auto-detect): "
if "%MODEL_NUM%"=="" (
    "%PY%" "%~dp0firmware\grab_kinect_firmware.py" --out-dir "%~dp0firmware_dumps" %*
) else (
    "%PY%" "%~dp0firmware\grab_kinect_firmware.py" --out-dir "%~dp0firmware_dumps" --model-label "%MODEL_NUM%" %*
)
echo.
pause
