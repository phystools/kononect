"""Tests for Kononect migration to ChronoLogic v4.3.0 / ChronoLogic Engine v0.2.0 + ChronoBLAS."""
from __future__ import annotations

import numpy as np
import pytest

from kononect import chrono_e2e as ce2e


def test_chronoblas_gap_audit_v020_resolved() -> None:
    by_id = {g["id"]: g for g in ce2e.CHRONO_ENGINE_V013_GAP_AUDIT}
    assert "RESOLVED" in by_id["G9"]["priority"]
    assert "ChronoBLAS" in by_id["G9"]["workaround_used"]
    assert "RESOLVED" in by_id["G12"]["priority"]


def test_chronoblas_live_gemm_swiglu_and_persistent_mlp2_parity() -> None:
    try:
        from chronologic_engine.blas import ref_gemm_f64, ref_mlp2_f64, ref_swiglu_f64
    except Exception:
        pytest.skip("chronologic_engine >= 0.2.0 not installed")

    try:
        rt = ce2e.ChronoZeroSdkRuntime(device_id=0, arena_mb=16.0)
    except Exception as exc:
        pytest.skip(f"No live ChronoLogic GPU available: {exc}")

    try:
        assert rt.has_chronoblas, "ChronoBLAS must be initialized on ChronoLogic Engine >= 0.2.0"
        rng = np.random.default_rng(2026)
        x = rng.standard_normal((26, 176)).astype(np.float32) * 0.25
        w1 = rng.standard_normal((88, 176)).astype(np.float32) * 0.25
        b1 = rng.standard_normal((88,)).astype(np.float32) * 0.1
        w2 = rng.standard_normal((9, 88)).astype(np.float32) * 0.25
        b2 = rng.standard_normal((9,)).astype(np.float32) * 0.1
        wu = rng.standard_normal((88, 176)).astype(np.float32) * 0.25
        bu = rng.standard_normal((88,)).astype(np.float32) * 0.1

        y_g = rt.launch_chronoblas_gemm(x, w1, bias=b1, act="silu", trans_b=True, dtype="fp32", sync=True)
        assert float(np.max(np.abs(y_g - ref_gemm_f64(x, w1, bias=b1, act="silu", trans_b=True)))) < 1e-4

        y_tc = rt.launch_chronoblas_gemm(x, w1, bias=b1, act="silu", trans_b=True, dtype="fp16", sync=True)
        assert float(np.max(np.abs(y_tc - ref_gemm_f64(x, w1, bias=b1, act="silu", trans_b=True)))) < 5e-3

        y_sw = rt.launch_chronoblas_swiglu(x, w1, wu, b1, bu, dtype="fp32", sync=True)
        assert float(np.max(np.abs(y_sw - ref_swiglu_f64(x, w1, wu, b1, bu)))) < 1e-4

        y_m2 = rt.launch_chronoblas_persistent_mlp2(x, w1, b1, w2, b2, act="silu", sync=True)
        assert float(np.max(np.abs(y_m2 - ref_mlp2_f64(x, w1, b1, w2, b2, act="silu")))) < 1e-4
    finally:
        rt.close()
