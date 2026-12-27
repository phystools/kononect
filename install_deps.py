#!/usr/bin/env python3
"""Convenience top-level wrapper for Kononect's cross-platform dependency auto-installer.

Usage:
    python install_deps.py                    # Auto-detect GPU and install all runtime + Studio dependencies
    python install_deps.py --models balanced  # Also download SHA-256 verified v4.0 ONNX tracking models
    python install_deps.py --headless         # Skip PySide6 / Fluent UI Studio dependencies
    python install_deps.py --gpu cuda         # Prefer NVIDIA CUDA onnxruntime-gpu (auto-fallback to DirectML)
    python install_deps.py --dry-run          # Show resolved install plan without modifying environment
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kononect.autoinstall import main

if __name__ == "__main__":
    raise SystemExit(main())
