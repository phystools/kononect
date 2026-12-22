"""Standalone single-executable entry point for `KononectStudio-Windows-x64.exe` (zero ML/GPU/Pillow deps!)."""

from __future__ import annotations

import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

from kononect.studio import main

if __name__ == "__main__":
    raise SystemExit(main())
