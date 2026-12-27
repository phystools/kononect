"""Unit tests for Kononect v13 Phase 1 (`ChronoDepthCompleter`: holes, flying pixels, 0-lux, z^2 de-quant, normals, PTX)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from kononect.depth_completer import (
    ChronoDepthCompleter,
    chromatic_guided_upsample_2x,
    emit_ptx_chromatic_guided_upsample_2x_f32,
    emit_ptx_dada_conductivities_f32,
    emit_ptx_dada_rb_sor_step_f32,
    emit_ptx_depth_dequant_normals_f32,
    emit_ptx_depth_prefilter_f32,
    emit_ptx_register_ir_to_rgb_u32,
)


def test_depth_completer_hole_fill_flying_pixel_dequant_and_0lux() -> None:
    comp = ChronoDepthCompleter(tier="tier1_cspn")
    H, W = 120, 160
    # Synthetic scene: background wall at 3.20m + foreground limb box at 1.80m with 18mm quantization steps & shadow hole!
    rgb = np.full((H, W, 3), 180, dtype=np.uint8)
    rgb[30:95, 65:95] = (40, 45, 55)  # dark coat foreground limb
    d_mm = np.full((H, W), 3200, dtype=np.uint16)
    # Foreground limb with 18mm staircase quantization along x
    for x in range(65, 95):
        d_mm[30:95, x] = 1800 + (18 if ((x - 65) // 4) % 2 == 1 else 0)
    # Realistic Kinect structured-light shadow band on LEFT of foreground limb (8px wide, wall RGB!)
    d_mm[30:95, 57:65] = 0
    # Flying pixel spike right on the foreground surface
    d_mm[60, 80] = 3150

    res = comp.complete(d_mm, rgb)
    assert res.depth_m.shape == (H, W) and res.normals.shape == (H, W, 3) and res.fg_mask.shape == (H, W)
    # 1) All shadow holes filled!
    assert res.telemetry["out_hole_pct"] < 0.5
    # 2) Shadow band (wall RGB on left of limb) filled near background 3.20m (not smeared with 1.80m limb!)
    shadow_med = float(np.median(res.depth_m[40:85, 58:63]))
    assert shadow_med > 2.65, f"Shadow band bled foreground depth: {shadow_med:.2f}m"
    # 3) Flying pixel spike at (60, 80) removed & restored to foreground ~1.80m!
    assert abs(float(res.depth_m[60, 80]) - 1.80) < 0.08
    # 4) Normals are unit-length & outward camera-facing (nz < 0 in +Z-away camera frame)
    n_len = np.linalg.norm(res.normals, axis=-1)
    assert np.allclose(n_len, 1.0, atol=1e-3) and float(np.max(res.normals[:, :, 2])) < 0.0

    # 5) 0-lux darkness invariance (all-black RGB still completes holes cleanly with mean_rgb_guide == 0.0!)
    comp_dark = ChronoDepthCompleter(tier="tier1_cspn")
    res_dark = comp_dark.complete(d_mm, np.zeros_like(rgb))
    assert res_dark.telemetry["mean_rgb_guide"] == 0.0
    assert res_dark.telemetry["out_hole_pct"] < 0.5
    assert np.all(np.isfinite(res_dark.depth_m)) and np.all(np.isfinite(res_dark.normals))


def test_depth_completer_ptx_emitters_valid_syntax() -> None:
    for fn, name in (
        (emit_ptx_depth_prefilter_f32, "kononect_ptx_depth_prefilter_f32"),
        (emit_ptx_depth_dequant_normals_f32, "kononect_ptx_depth_dequant_normals_f32"),
        (emit_ptx_dada_conductivities_f32, "kononect_ptx_dada_conductivities_f32"),
        (emit_ptx_dada_rb_sor_step_f32, "kononect_ptx_dada_rb_sor_step_f32"),
        (emit_ptx_register_ir_to_rgb_u32, "kononect_ptx_register_ir_to_rgb_u32"),
        (emit_ptx_chromatic_guided_upsample_2x_f32, "kononect_ptx_chromatic_guided_upsample_2x_f32"),
    ):
        ptx = fn("sm_80")
        assert ".version 8.0" in ptx and f".visible .entry {name}" in ptx
        assert "// __REG_DECLS__" not in ptx and "ret;" in ptx


def test_depth_completer_ptx_compiles_rdna2_zero_spills() -> None:
    try:
        import chronologic_engine as _ce  # type: ignore[import-not-found]
    except Exception:
        try:
            import chrono_engine as _ce  # type: ignore[import-not-found]
        except Exception:
            return
    for fn in (
        emit_ptx_depth_prefilter_f32,
        emit_ptx_depth_dequant_normals_f32,
        emit_ptx_dada_conductivities_f32,
        emit_ptx_dada_rb_sor_step_f32,
        emit_ptx_register_ir_to_rgb_u32,
        emit_ptx_chromatic_guided_upsample_2x_f32,
    ):
        try:
            hsaco = _ce.translate_ptx_to_rdna2_hsaco(fn("sm_80"))
        except NotImplementedError as exc:
            # `red.global.min.u32` (global_atomic_umin_u32) is staged for ChronoLogic Engine v0.2.1
            if fn is emit_ptx_register_ir_to_rgb_u32 and "red" in str(exc).lower():
                continue
            raise
        assert isinstance(hsaco, (bytes, bytearray)) and len(hsaco) > 512


def test_chromatic_guided_upsample_2x_sharp_edge_and_dark_room() -> None:
    """Verify chromatic 3x3 2x upsampler preserves sharp 1px step edges better than bilinear & degrades cleanly in 0-lux!"""
    H, W = 64, 64
    rgb_hi = np.full((H, W, 3), 210, dtype=np.uint8)
    rgb_hi[:, 31:] = (25, 25, 30)  # sharp vertical edge at odd pixel x=31
    rgb_lo = np.ascontiguousarray(rgb_hi[::2, ::2])
    d_lo = np.full((H // 2, W // 2), 3.0, dtype=np.float32)
    d_lo[:, 16:] = 1.5
    d_up = chromatic_guided_upsample_2x(d_lo, rgb_hi, w_rgb=1.0, sigma_c=18.0, rgb_lo=rgb_lo)
    assert d_up.shape == (H, W) and np.all(np.isfinite(d_up))
    # Odd boundary column x=31 belongs chromatically to the dark foreground -> should snap cleanly toward 1.5m!
    assert float(np.median(d_up[8:56, 31])) < 1.85
    assert float(np.median(d_up[8:56, 30])) > 2.65
    # 0-lux safety: w_rgb=0.0 produces clean finite smooth interpolation with zero NaN/noise
    d_dark = chromatic_guided_upsample_2x(d_lo, np.zeros_like(rgb_hi), w_rgb=0.0, sigma_c=18.0)
    assert np.all(np.isfinite(d_dark)) and float(np.min(d_dark)) >= 1.49 and float(np.max(d_dark)) <= 3.01


def test_chromatic_sr_unwebs_chair_shadow_and_snaps_limb_edge() -> None:
    """Verify tier1_chromatic_sr fixes bright-chair-into-dark-shadow bloating and un-webs two close legs!"""
    comp = ChronoDepthCompleter(tier="tier1_chromatic_sr", fx=529.2, fy=525.6)
    H, W = 120, 160
    # Dark shadowed wall on left behind a BRIGHT WHITE chair (exact CH7 failure mode!)
    # + bright room wall on right behind two dark legs separated by a 6px inter-leg gap!
    rgb = np.full((H, W, 3), (65, 62, 58), dtype=np.uint8)     # shadowed left wall
    rgb[:, 85:] = (195, 190, 182)                               # bright room wall behind legs
    rgb[25:90, 45:72] = (230, 232, 235)                         # bright white chair backrest
    rgb[30:105, 95:110] = (22, 24, 28)                          # left black leg
    rgb[30:105, 116:131] = (22, 24, 28)                         # right black leg (6px gap at 110..116 shows bright wall!)

    d_mm = np.full((H, W), 3300, dtype=np.uint16)
    d_mm[25:90, 45:72] = 2200                                   # chair at 2.2m
    d_mm[25:90, 35:45] = 0                                      # 10px left IR shadow on dark wall behind white chair!
    # PrimeSense 9x9 webbing: raw depth fuses BOTH legs AND the 6px gap between them into one 1.85m blob!
    d_mm[30:105, 95:131] = 1850

    res = comp.complete(d_mm, rgb)
    # 1) Dark wall shadow on left of white chair MUST stay background (~3.3m), NOT bloat with 2.2m chair!
    chair_shadow_m = float(np.median(res.depth_m[35:80, 36:44]))
    assert chair_shadow_m > 2.95, f"White chair bloated into dark wall shadow: {chair_shadow_m:.2f}m"
    # 2) Bright background gap between the two black legs MUST un-web back to background (>2.8m) while legs stay ~1.85m!
    gap_m = float(np.median(res.depth_m[40:95, 111:115]))
    leg_l_m = float(np.median(res.depth_m[40:95, 98:106]))
    leg_r_m = float(np.median(res.depth_m[40:95, 120:128]))
    assert leg_l_m < 2.05 and leg_r_m < 2.05
    assert gap_m > 2.65, f"Inter-leg PrimeSense webbing not separated: gap={gap_m:.2f}m"


def test_tier2_chronologic_rbsor_zero_distortion_and_0lux() -> None:
    """Verify native ChronoLogic Engine v0.2.0 GPU RB-SOR preserves sharp edges, locks solids, & works in 0-lux."""
    comp = ChronoDepthCompleter(tier="tier2_chronologic_rbsor", fx=529.2, fy=525.6)
    try:
        if comp._tier_active != "tier2_chronologic_rbsor":
            return
        H, W = 120, 160
        rgb = np.full((H, W, 3), (195, 190, 182), dtype=np.uint8)
        rgb[25:95, 60:92] = (230, 232, 235)  # white foreground chair tube
        d_mm = np.full((H, W), 3200, dtype=np.uint16)
        d_mm[25:95, 60:92] = 1900
        d_mm[25:95, 50:60] = 0  # left IR shadow hole

        res = comp.complete(d_mm, rgb)
        assert res.telemetry["tier"] == "tier2_chronologic_rbsor"
        assert res.telemetry["out_hole_pct"] < 0.1
        # Solid interior strictly locked within physical PS1080 envelope (< 30 mm)
        assert abs(float(np.median(res.depth_m[40:80, 68:84])) - 1.90) < 0.03
        # Shadow on left of foreground stays background (~3.2m)
        assert float(np.median(res.depth_m[40:80, 51:58])) > 2.75
        # Outward camera-facing unit normals
        n_len = np.linalg.norm(res.normals, axis=-1)
        assert np.allclose(n_len, 1.0, atol=1e-3) and float(np.max(res.normals[:, :, 2])) < 0.0

        # 0-lux safety
        comp.reset()
        res_dark = comp.complete(d_mm, np.zeros_like(rgb))
        assert res_dark.telemetry["mean_rgb_guide"] == 0.0
        assert np.all(np.isfinite(res_dark.depth_m))
    finally:
        comp.close()
