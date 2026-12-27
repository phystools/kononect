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

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load kononect/autoinstall.py directly without executing kononect/__init__.py so
# `install_deps.py` stays 100% Python-stdlib-only on brand-new venvs before cv2/numpy exist.
_AUTOINSTALL_PATH = ROOT / "kononect" / "autoinstall.py"
_SPEC = importlib.util.spec_from_file_location("kononect_autoinstall_bootstrap", _AUTOINSTALL_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Could not load Kononect auto-installer at {_AUTOINSTALL_PATH}")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)
main = _MOD.main

if __name__ == "__main__":
    raise SystemExit(main())
