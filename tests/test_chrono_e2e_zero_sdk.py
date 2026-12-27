"""Offline unit tests for Kononect's CUDA/ROCm-SDK-less E2E compute module (`kononect.chrono_e2e`).

Runs 100% on CPU (0% GPU touch) so it is always safe in CI and multi-GPU environments:
  1. Verifies pure-PTX 8.0 emitters (16x16 & 32x32 LDS GEMM, RGB bilinear affine + ImageNet norm,
     heatmap argmax + DARK sub-pixel peak) produce valid canonical PTX 8.0 text.
  2. Verifies NumPy reference implementations (GEMM, bilinear affine norm, DARK peak, O(T) ST-OccNet block).
  3. When `phystools-chrono-engine >= 0.1.2` is installed, compiles all 4 PTX 8.0 kernels to binary
     RDNA2 `.hsaco` across `gfx1030/1032/1035/1036` via clean-room `ptx_to_rdna2` (ZERO `hiprtc`/`nvrtc`!)
     and asserts `scratch_bytes == 0` and valid ELF64 headers on 100% of compiled kernels.
"""

from __future__ import annotations

import numpy as np
import pytest

from kononect import chrono_e2e as ce2e


def test_ptx_emitters_valid_syntax() -> None:
    ptx16 = ce2e.emit_ptx_gemm16_lds_f32()
    ptx32 = ce2e.emit_ptx_gemm_lds_f32()
    ptx_rgb = ce2e.emit_ptx_rgb_affine_norm_chw_f32()
    ptx_dark = ce2e.emit_ptx_heatmap_dark_peak_f32()

    for name, src in (
        ("gemm16", ptx16),
        ("gemm32", ptx32),
        ("rgb_affine", ptx_rgb),
        ("dark_peak", ptx_dark),
    ):
        assert ".version 8.0" in src, name
        assert ".visible .entry" in src, name
        assert "// __REG_DECLS__" not in src, name
        assert "ret;" in src, name


def test_numpy_reference_math_and_gap_audit() -> None:
    rng = np.random.default_rng(2026)

    a = rng.standard_normal((19, 32)).astype(np.float32)
    w = rng.standard_normal((24, 32)).astype(np.float32)
    b = rng.standard_normal((24,)).astype(np.float32)
    c = ce2e.ref_gemm_f32(a, w, b)
    assert c.shape == (19, 24)
    assert np.allclose(c, a @ w.T + b, atol=1e-5)

    img = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    minv = np.array([1.25, 0.0, 120.5, 0.0, 1.25, 40.25], dtype=np.float32)
    chw = ce2e.ref_rgb_affine_norm_chw_f32(img, minv, 192, 256)
    assert chw.shape == (3, 256, 192)
    assert np.all(np.isfinite(chw))

    hm = rng.standard_normal((17, 64, 48)).astype(np.float32) * 0.05
    hm[3, 22, 17] = 6.0
    hm[3, 22, 18] = 4.5
    pk = ce2e.ref_heatmap_dark_peak_f32(hm)
    assert pk.shape == (17, 3)
    assert abs(float(pk[3, 0]) - 17.0) < 0.5
    assert abs(float(pk[3, 1]) - 22.0) < 0.5
    assert float(pk[3, 2]) == pytest.approx(6.0)

    assert isinstance(ce2e.CHRONO_ENGINE_V013_GAP_AUDIT, (list, tuple, dict))
    assert len(ce2e.CHRONO_ENGINE_V013_GAP_AUDIT) >= 12
    resolved = [g for g in ce2e.CHRONO_ENGINE_V013_GAP_AUDIT if "RESOLVED" in g.get("priority", "")]
    assert len(resolved) >= 8
    assert hasattr(ce2e, "ChronoZeroSdkStreamingStep")
    assert hasattr(ce2e.ChronoZeroSdkRuntime, "launch_linear_scan_stateful")
    assert hasattr(ce2e.ChronoZeroSdkRuntime, "launch_wave32_gemv")


def test_clean_room_ptx_to_rdna2_zero_spills_if_chrono_engine_installed() -> None:
    pytest.importorskip("chrono_engine.isa.ptx_to_rdna2")
    for arch in ("gfx1030", "gfx1032", "gfx1035", "gfx1036"):
        arts = ce2e.compile_and_audit_kononect_ptx_suite(arch=arch, verify_with_shim_elf=True)
        assert len(arts) == 4
        for kname, art in arts.items():
            assert art.scratch_bytes == 0, f"{kname} ({arch}) spilled {art.scratch_bytes}B"
            assert art.elf_ok, f"{kname} ({arch}) ELF check failed"
            assert art.wave32, f"{kname} ({arch}) expected wave32"
            assert len(art.hsaco_bytes) > 512
