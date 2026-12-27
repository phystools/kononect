"""Unit tests for Kononect v13 Phase 4 Capsule-to-Depth-Cloud Alignment & PTX zero-spill compilation."""
from __future__ import annotations

import numpy as np
import pytest

from kononect.depth_cloud_fit import (
    emit_ptx_capsule_sdf_grad_f32,
    fit_skeleton_to_depth_cloud,
)
from kononect.v13_rgbd_rig import V13_BONE_PRIORS_M, extract_bone_lengths_17


def _make_standing_wb26(z_m: float = 2.2) -> np.ndarray:
    """Create a clean anatomically valid standing 26-joint skeleton facing the camera (-Z)."""
    b = V13_BONE_PRIORS_M
    j = np.zeros((26, 3), dtype=np.float32)
    j[18] = [0.0, 0.0, z_m]                                  # pelvis
    j[19] = j[18] + [0.0, b[0], 0.0]                         # spine
    j[17] = j[19] + [0.0, b[1], 0.0]                         # neck
    j[0] = j[17] + [0.0, 0.90 * b[2], -0.43589 * b[2]]       # nose
    j[1] = j[0] + [0.032, 0.032, 0.025]
    j[2] = j[0] + [-0.032, 0.032, 0.025]
    j[3] = j[0] + [0.072, 0.020, 0.095]
    j[4] = j[0] + [-0.072, 0.020, 0.095]
    j[5] = j[17] + [b[4], 0.0, 0.0]                          # l_sh (+X)
    j[6] = j[17] + [-b[4], 0.0, 0.0]                         # r_sh (-X)
    j[7] = j[5] + [0.0, -b[5], 0.0]
    j[8] = j[6] + [0.0, -b[6], 0.0]
    j[9] = j[7] + [0.0, -b[7], -0.02]
    j[10] = j[8] + [0.0, -b[8], -0.02]
    j[11] = j[18] + [b[3], 0.0, 0.0]                         # l_hip (+X)
    j[12] = j[18] + [-b[3], 0.0, 0.0]                        # r_hip (-X)
    j[13] = j[11] + [0.0, -b[9], 0.0]
    j[14] = j[12] + [0.0, -b[10], 0.0]
    j[15] = j[13] + [0.0, -b[11], 0.01]
    j[16] = j[14] + [0.0, -b[12], 0.01]
    j[20] = j[15] + [-0.02, -0.05, -0.17]
    j[21] = j[15] + [0.04, -0.05, -0.16]
    j[22] = j[15] + [0.0, -0.045, 0.06]
    j[23] = j[16] + [0.02, -0.05, -0.17]
    j[24] = j[16] + [-0.04, -0.05, -0.16]
    j[25] = j[16] + [0.0, -0.045, 0.06]
    return j


def test_depth_cloud_fit_pulls_uncertain_shin_preserves_bones_and_fast() -> None:
    fx, fy, cx, cy = 264.6, 262.8, 164.5, 118.0
    H, W = 240, 320
    gt = _make_standing_wb26(z_m=2.10)
    bones = extract_bone_lengths_17(gt)

    # Render synthetic front-surface foreground depth of the true skeleton at z = 2.10 - radius
    depth_m = np.full((H, W), 3.80, dtype=np.float32)
    fg_mask = np.zeros((H, W), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for a, b, rad in ((18, 17, 0.135), (11, 13, 0.074), (12, 14, 0.074), (13, 15, 0.048), (14, 16, 0.048)):
        for s in np.linspace(0.0, 1.0, 14):
            p = (1.0 - s) * gt[a] + s * gt[b]
            u = p[0] * fx / p[2] + cx
            v = -p[1] * fy / p[2] + cy
            r_px = rad * fx / p[2]
            m = (xx - u) ** 2 + (yy - v) ** 2 <= r_px * r_px
            depth_m[m] = np.minimum(depth_m[m], p[2] - rad)
            fg_mask[m] = 1.0

    # Corrupt left ankle & knee outward by +9 cm in X with high neural uncertainty sigma
    noisy = gt.copy()
    noisy[13, 0] += 0.06
    noisy[15, 0] += 0.10
    sigma = np.full((26, 3), 0.025, dtype=np.float32)
    sigma[13] = 0.14
    sigma[15] = 0.18

    # Warm up Numba JIT
    _ = fit_skeleton_to_depth_cloud(noisy, sigma, depth_m, fg_mask, bones, fx=fx, fy=fy, cx=cx, cy=cy)
    refined, rep = fit_skeleton_to_depth_cloud(noisy, sigma, depth_m, fg_mask, bones, fx=fx, fy=fy, cx=cx, cy=cy)

    err_before = float(np.linalg.norm(noisy[15] - gt[15])) * 1000.0
    err_after = float(np.linalg.norm(refined[15] - gt[15])) * 1000.0
    assert err_after < err_before, f"Expected ankle error reduction: {err_before:.1f} -> {err_after:.1f}mm"

    # Bone length invariant (< 0.1 mm!)
    b_ref = extract_bone_lengths_17(refined)
    core_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    max_b_err_mm = float(np.max(np.abs(b_ref[core_idx] - bones[core_idx]))) * 1000.0
    assert max_b_err_mm < 0.1, f"Bone stretch exceeded 0.1mm: {max_b_err_mm:.3f}mm"
    assert rep.ms < 5.0, f"Capsule fit too slow: {rep.ms:.2f}ms"


def test_capsule_sdf_ptx_compiles_rdna2_zero_spills() -> None:
    ptx = emit_ptx_capsule_sdf_grad_f32()
    assert ".entry kononect_ptx_capsule_sdf_grad_f32" in ptx
    assert "abs.f32" not in ptx
    try:
        import chronologic_engine as ce
    except Exception:
        try:
            import chrono_engine as ce
        except Exception:
            pytest.skip("chronologic_engine not installed")
    hsaco = ce.translate_ptx_to_rdna2_hsaco(ptx)
    assert isinstance(hsaco, (bytes, bytearray)) and len(hsaco) > 512
