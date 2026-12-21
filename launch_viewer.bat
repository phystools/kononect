@echo off
title Kononect v2.0 — 127Hz Live 2D+3D Mocap Viewer (Auto-GPU)
"%~dp0.venv\Scripts\python.exe" "%~dp0kinect_120hz_tracker.py" --hw-profile extreme %*
pause
