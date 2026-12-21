"""Standalone single-executable entry point for `KononectRecorder.exe` (zero Python/GPU deps needed!)."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repo root is importable both in source mode and PyInstaller frozen mode
if not getattr(sys, "frozen", False):
    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

from kononect.recorder import main

if __name__ == "__main__":
    raise SystemExit(main())
