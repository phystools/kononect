@echo off
title Kononect 120Hz Chrono Amethyst Daemon
"%~dp0.venv\Scripts\python.exe" "%~dp0kinect_120hz_tracker.py" --amethyst --quality balanced %*
pause
