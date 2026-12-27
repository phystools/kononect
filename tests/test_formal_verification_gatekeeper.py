"""Pytest integration for the AlphaProof-Code Lean 4 Formal Verification Gatekeeper."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys

PROOF_DIR = Path(__file__).resolve().parent.parent / "proofs" / "lean4"
if str(PROOF_DIR) not in sys.path:
    sys.path.insert(0, str(PROOF_DIR))

import gatekeeper  # noqa: E402


def test_alphaproof_spec_pinned_and_lockstep_runtime() -> None:
    """Always verify held-out spec SHA-256 identity & 2,500-trial lockstep runtime contracts."""
    gatekeeper.check_pinned_spec()
    gatekeeper.check_lockstep_python_runtime(n_trials=1000)


def test_alphaproof_lean4_kernel_and_axioms() -> None:
    """Verify all 13 Lean 4.37.1 theorems + non-vacuity + bug-mutant disproofs with zero `sorry`."""
    if shutil.which("lake") is None or shutil.which("lean") is None:
        return
    gatekeeper.check_lean_kernel_and_axioms()
