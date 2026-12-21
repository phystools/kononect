@echo off
title Kononect v2.0 — 127Hz Extreme Kinect + Auto-GPU 120Hz Amethyst Daemon
"%~dp0.venv\Scripts\python.exe" "%~dp0kinect_120hz_tracker.py" --amethyst --quality balanced --hw-profile extreme %*
pause
