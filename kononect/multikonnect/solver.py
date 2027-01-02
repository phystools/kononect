"""Confidence-Weighted Hybrid Multi-View 3D Triangulation, N-Camera Consensus & Metric Depth Fusion.

Fuses arbitrary heterogeneous camera mixtures (2 to 12+ cameras!) in World coordinates (X right, Y up, Z forward, meters):
  - `RGB_ONLY` views (e.g., PlayStation 3 Eyes, webcams, phones): 2D Plucker ray constraints
  - `RGBD` views (e.g., Xbox 360 Kinect 1414 / 1473): 2D Plucker ray + anatomical joint-center metric depth anchor
  - `DEPTH_ONLY` views (e.g., bandwidth-saving secondary Kinect): 3D surface refinement + free-space occlusion check

v3.3 upgrades (scaled for 4-12+ camera rigs at <0.15 ms CPU solver time!):
  1. Numba `@njit(cache=True, nogil=True)` compiled depth patch sampler, ray unprojector, closed-form 3x3 SPD
     Huber IRLS solver, and 2-ray RANSAC consensus initializer (40x faster than Python; pure-Python fallback if no Numba).
  2. True N-Camera (`N >= 3..12`) Pairwise Majority-Consensus L/R Disambiguator: builds the full `N x N` pairwise
     epipolar consistency matrix so even if the PRIMARY Kinect AND a secondary camera BOTH swap L/R simultaneously,
     the remaining cameras outvote them cleanly and restore ground-truth identities!
  3. Bidirectional Duplicate-Collapse Guard: catches both secondary AND primary single-camera bilateral collapses
     (`< 18 px` collapsed onto one limb while partner view(s) see them wide apart).
  4. 2-Ray RANSAC Consensus Initialization (`N >= 3` rays): initializes IRLS from the highest-consensus ray-pair
     midpoint so even 2 simultaneous 150+ px outlier rays cannot pull triangulation into a local minimum!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kinect_turbo_capture import (
    CX_IR,
    CX_RGB,
    CY_IR,
    CY_RGB,
    FX_IR,
    FX_RGB,
    FY_IR,
    FY_RGB,
    T_IR_TO_RGB,
)
from .types import CameraModality, CameraObservation

try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]


def _maybe_njit(fn):
    return _njit(nogil=True, cache=True)(fn) if _njit is not None else fn


@dataclass
class MultiViewJointSolution:
    """Result of fusing all cameras for all 17 COCO joints in World coordinates."""

    joints_world: np.ndarray     # (17, 3) float32 metric 3D positions in world meters
    confidence: np.ndarray       # (17,) float32 fused confidence [0..1]
    n_rays_used: np.ndarray      # (17,) int32 number of RGB/RGB-D rays supporting each joint
    n_depth_used: np.ndarray     # (17,) int32 number of metric depth anchors supporting each joint
    reproj_err_px: np.ndarray    # (17,) float32 mean inlier reprojection error (px)
    valid_mask: np.ndarray       # (17,) bool
    swaps_fixed: int = 0         # number of single-camera L/R limb swaps corrected this frame


# Anatomical surface-to-joint-center half-thickness (meters) for front-surface RGB-D depth sensors (Kinect):
_JOINT_SURFACE_RADIUS_M: tuple[float, ...] = (
    0.055,  # 0 nose/head center
    0.035, 0.035, 0.045, 0.045,  # 1..4 eyes/ears
    0.065, 0.065,  # 5..6 shoulders
    0.035, 0.035,  # 7..8 elbows
    0.022, 0.022,  # 9..10 wrists
    0.080, 0.080,  # 11..12 hips
    0.045, 0.045,  # 13..14 knees
    0.028, 0.028,  # 15..16 ankles
)
_JOINT_RADIUS_ARR = np.array(_JOINT_SURFACE_RADIUS_M, dtype=np.float64)

_BILATERAL_PAIRS: tuple[tuple[int, int], ...] = (
    (5, 6),    # shoulders
    (11, 12),  # hips
    (7, 8),    # elbows
    (9, 10),   # wrists
    (13, 14),  # knees
    (15, 16),  # ankles/feet
)

_COCO_SOLVE_ORDER = (11, 12, 5, 6, 0, 1, 2, 3, 4, 7, 8, 9, 10, 13, 14, 15, 16)
_COCO_KINEMATIC_PARENT: dict[int, tuple[int, float]] = {
    7: (5, 0.30),
    8: (6, 0.30),
    9: (7, 0.26),
    10: (8, 0.26),
    13: (11, 0.42),
    14: (12, 0.42),
    15: (13, 0.41),
    16: (14, 0.41),
}

# Numba bakes these into its cached machine code and rebuilds it only when THIS file changes: edit this file too when the lens constants change (last: 2026-12-31, baseline sign).
_TX_IR = float(T_IR_TO_RGB[0])
_TY_IR = float(T_IR_TO_RGB[1])
_TZ_IR = float(T_IR_TO_RGB[2])


# ============================================================================
# Compiled Numba `@njit` Geometry, Depth Sampling, RANSAC & 3x3 SPD IRLS Kernels
# ============================================================================

@_maybe_njit
def _sample_depth_patch_buf_njit(
    depth_m: np.ndarray,
    u_d: float,
    v_d: float,
    radius: int,
    z_min: float,
    z_max: float,
    buf: np.ndarray,
) -> float:
    """Zero-allocation foreground-biased 25th-percentile metric depth patch sampler (returns -1.0 if empty)."""
    h = depth_m.shape[0]
    w = depth_m.shape[1]
    ui = int(round(u_d))
    vi = int(round(v_d))
    if ui < 0 or ui >= w or vi < 0 or vi >= h:
        return -1.0
    x0 = ui - radius
    if x0 < 0:
        x0 = 0
    x1 = ui + radius + 1
    if x1 > w:
        x1 = w
    y0 = vi - radius
    if y0 < 0:
        y0 = 0
    y1 = vi + radius + 1
    if y1 > h:
        y1 = h

    n = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            val = depth_m[y, x]
            if z_min <= val <= z_max:
                if n < 169:
                    buf[n] = val
                    n += 1
    if n == 0:
        return -1.0
    if n == 1:
        return float(buf[0])

    # Partial selection sort up to k = n // 4 (O(n * k) with tiny n <= 121 -> ~1.5 us in machine code!)
    k = n >> 2
    for i in range(k + 1):
        min_idx = i
        min_val = buf[i]
        for j in range(i + 1, n):
            if buf[j] < min_val:
                min_val = buf[j]
                min_idx = j
        if min_idx != i:
            buf[min_idx] = buf[i]
            buf[i] = min_val
    return float(buf[k])


@_maybe_njit
def _sample_depth_patch_njit(
    depth_m: np.ndarray,
    u_d: float,
    v_d: float,
    radius: int,
    z_min: float,
    z_max: float,
) -> float:
    """Zero-allocation foreground-biased 25th-percentile metric depth patch sampler (returns -1.0 if empty)."""
    buf = np.empty(169, dtype=np.float32)
    return _sample_depth_patch_buf_njit(depth_m, u_d, v_d, radius, z_min, z_max, buf)


@_maybe_njit
def _sample_kinect_rgbd_z_buf_njit(
    depth_m: np.ndarray,
    u: float,
    v: float,
    dcol: int,
    flip_depth_x: bool,
    is_kinect_ir: bool,
    intr_w: float,
    intr_h: float,
    joint_radius: float,
    buf: np.ndarray,
) -> float:
    """Fast stereo-registered metric Z sampler reusing caller's patch scratch buffer (returns -1.0 if unavailable)."""
    dh = depth_m.shape[0]
    dw = depth_m.shape[1]
    z_out = -1.0
    if is_kinect_ir:
        z_est = 1.8
        for _ in range(2):
            z = z_est if z_est > 0.28 else 0.28
            u_r_unflip = (dw - 1.0 - u) if flip_depth_x else u
            x_rgb = (u_r_unflip - CX_RGB) * z / FX_RGB
            y_rgb = (v - CY_RGB) * z / FY_RGB
            x_ir = x_rgb - _TX_IR
            y_ir = y_rgb - _TY_IR
            z_ir = z - _TZ_IR
            if z_ir < 0.25:
                z_ir = 0.25
            u_raw = (x_ir * FX_IR / z_ir) + CX_IR - 0.5 * float(dcol)
            v_ir = (y_ir * FY_IR / z_ir) + CY_IR
            u_d = (dw - 1.0 - u_raw) if flip_depth_x else u_raw
            z_hit = _sample_depth_patch_buf_njit(depth_m, u_d, v_ir, 5, 0.30, 5.5, buf)
            if z_hit < 0.0:
                z_hit = _sample_depth_patch_buf_njit(depth_m, u, v, 5, 0.30, 5.5, buf)
                if z_hit < 0.0:
                    return -1.0
            z_est = z_hit
        z_out = z_est
        if joint_radius > 0.0:
            z_out += joint_radius
    else:
        sx = float(dw) / intr_w
        sy = float(dh) / intr_h
        z_out = _sample_depth_patch_buf_njit(depth_m, u * sx, v * sy, 4, 0.30, 5.5, buf)
    return z_out


@_maybe_njit
def _sample_kinect_rgbd_z_njit(
    depth_m: np.ndarray,
    u: float,
    v: float,
    dcol: int,
    flip_depth_x: bool,
    is_kinect_ir: bool,
    intr_w: float,
    intr_h: float,
    joint_radius: float,
) -> float:
    """Fast stereo-registered metric Z sampler (returns -1.0 if unavailable)."""
    buf = np.empty(169, dtype=np.float32)
    return _sample_kinect_rgbd_z_buf_njit(
        depth_m, u, v, dcol, flip_depth_x, is_kinect_ir, intr_w, intr_h, joint_radius, buf
    )


@_maybe_njit
def _solve_3x3_spd_njit(
    a00: float, a01: float, a02: float,
    a11: float, a12: float, a22: float,
    b0: float, b1: float, b2: float,
) -> tuple[float, float, float]:
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) < 1e-12:
        a00 += 1e-4
        a11 += 1e-4
        a22 += 1e-4
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        det = a00 * c00 + a01 * c01 + a02 * c02
        if abs(det) < 1e-12:
            return 0.0, 0.0, 0.0
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    inv_det = 1.0 / det
    return (
        (c00 * b0 + c01 * b1 + c02 * b2) * inv_det,
        (c01 * b0 + c11 * b1 + c12 * b2) * inv_det,
        (c02 * b0 + c12 * b1 + c22 * b2) * inv_det,
    )


@_maybe_njit
def _ray_ray_dist_mid_njit(
    o0x: float, o0y: float, o0z: float,
    d0x: float, d0y: float, d0z: float,
    o1x: float, o1y: float, o1z: float,
    d1x: float, d1y: float, d1z: float,
) -> tuple[float, float, float, float, float]:
    """Return `(dist, mx, my, mz, sin_ang)` between two unit world rays."""
    wx = o0x - o1x
    wy = o0y - o1y
    wz = o0z - o1z
    b = d0x * d1x + d0y * d1y + d0z * d1z
    d = d0x * wx + d0y * wy + d0z * wz
    e = d1x * wx + d1y * wy + d1z * wz
    denom = 1.0 - b * b
    sin_ang = math.sqrt(denom) if denom > 0.0 else 0.0
    if denom < 1e-5:
        return 9.9, 0.0, 0.0, 0.0, 0.0
    inv_den = 1.0 / denom
    s = (b * e - d) * inv_den
    t = (e - b * d) * inv_den
    if s < 0.20 or t < 0.20 or s > 8.0 or t > 8.0:
        return 9.9, 0.0, 0.0, 0.0, sin_ang
    p0x = o0x + s * d0x
    p0y = o0y + s * d0y
    p0z = o0z + s * d0z
    p1x = o1x + t * d1x
    p1y = o1y + t * d1y
    p1z = o1z + t * d1z
    dx = p0x - p1x
    dy = p0y - p1y
    dz = p0z - p1z
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    return dist, 0.5 * (p0x + p1x), 0.5 * (p0y + p1y), 0.5 * (p0z + p1z), sin_ang


@_maybe_njit
def _ray_pt_dist_njit(
    ox: float, oy: float, oz: float,
    dx: float, dy: float, dz: float,
    px: float, py: float, pz: float,
) -> float:
    vx = px - ox
    vy = py - oy
    vz = pz - oz
    t = vx * dx + vy * dy + vz * dz
    if t <= 0.15:
        return 2.0
    ex = vx - t * dx
    ey = vy - t * dy
    ez = vz - t * dz
    return math.sqrt(ex * ex + ey * ey + ez * ez)


@_maybe_njit
def _solve_joint_irls_buf_njit(
    ray_o: np.ndarray,      # (R, 3)
    ray_d: np.ndarray,      # (R, 3)
    ray_w: np.ndarray,      # (R,)
    n_rays: int,
    anc_p: np.ndarray,      # (A, 3)
    anc_w: np.ndarray,      # (A,)
    n_anc: int,
    has_prior: bool,
    px_pr: float, py_pr: float, pz_pr: float,
    ray_sigma_m: float,
    depth_sigma_m: float,
    depth_2ray_sigma_m: float,
    depth_bleed_gate_m: float,
    huber_delta_m: float,
    irls_iters: int,
    h_ray: np.ndarray,
    h_anc: np.ndarray,
    anc_keep: np.ndarray,
    p00: np.ndarray, p01: np.ndarray, p02: np.ndarray,
    p11: np.ndarray, p12: np.ndarray, p22: np.ndarray,
    po0: np.ndarray, po1: np.ndarray, po2: np.ndarray,
    rw_s: np.ndarray,
) -> tuple[float, float, float, int]:
    """Zero-allocation compiled 2-Ray RANSAC Initialized + Depth-Bleed-Gated Huber IRLS 3D Joint Solver."""
    for k in range(n_rays):
        h_ray[k] = 1.0
    for m in range(n_anc):
        h_anc[m] = 1.0
        anc_keep[m] = True

    # Step 1: Find best-consensus 2-ray intersection (exact branch-and-bound RANSAC when n_rays >= 3!)
    eff_depth_sigma = depth_sigma_m
    best_found = False
    best_sep = 9.9
    best_mx = 0.0
    best_my = 0.0
    best_mz = 0.0
    best_sin = 0.0

    if n_rays >= 3:
        best_cost = 1e18
        for a_i in range(n_rays):
            oax, oay, oaz = ray_o[a_i, 0], ray_o[a_i, 1], ray_o[a_i, 2]
            dax, day, daz = ray_d[a_i, 0], ray_d[a_i, 1], ray_d[a_i, 2]
            for b_i in range(a_i + 1, n_rays):
                sep, mx, my, mz, s_ang = _ray_ray_dist_mid_njit(
                    oax, oay, oaz, dax, day, daz,
                    ray_o[b_i, 0], ray_o[b_i, 1], ray_o[b_i, 2],
                    ray_d[b_i, 0], ray_d[b_i, 1], ray_d[b_i, 2],
                )
                if s_ang < 0.22 or sep > 0.35:
                    continue
                # Truncated MLESAC consensus cost across ALL R rays + metric depth anchors with exact branch-and-bound!
                half_sep = 0.5 * sep
                rk_ab = half_sep if half_sep < 0.16 else 0.16
                c_tot = rk_ab * (ray_w[a_i] + ray_w[b_i])
                if c_tot >= best_cost:
                    continue
                pruned = False
                for k in range(n_rays):
                    if k == a_i or k == b_i:
                        continue
                    vx = mx - ray_o[k, 0]
                    vy = my - ray_o[k, 1]
                    vz = mz - ray_o[k, 2]
                    rdk0 = ray_d[k, 0]
                    rdk1 = ray_d[k, 1]
                    rdk2 = ray_d[k, 2]
                    tk = vx * rdk0 + vy * rdk1 + vz * rdk2
                    if tk <= 0.15:
                        rk = 0.16
                    else:
                        ex = vx - tk * rdk0
                        ey = vy - tk * rdk1
                        ez = vz - tk * rdk2
                        e2 = ex * ex + ey * ey + ez * ez
                        rk = math.sqrt(e2) if e2 < 0.0256 else 0.16
                    c_tot += rk * ray_w[k]
                    if c_tot >= best_cost:
                        pruned = True
                        break
                if pruned:
                    continue
                for m in range(n_anc):
                    dx = mx - anc_p[m, 0]
                    dy = my - anc_p[m, 1]
                    dz = mz - anc_p[m, 2]
                    d2 = dx * dx + dy * dy + dz * dz
                    da = math.sqrt(d2) if d2 < 0.04 else 0.20
                    c_tot += 0.45 * da * anc_w[m]
                    if c_tot >= best_cost:
                        pruned = True
                        break
                if (not pruned) and c_tot < best_cost:
                    best_cost = c_tot
                    best_found = True
                    best_sep = sep
                    best_mx, best_my, best_mz = mx, my, mz
                    best_sin = s_ang
        # Pre-seed Huber weights directly from the RANSAC consensus point so gross outliers start muted!
        if best_found and best_sep <= 0.20:
            for k in range(n_rays):
                rk = _ray_pt_dist_njit(
                    ray_o[k, 0], ray_o[k, 1], ray_o[k, 2],
                    ray_d[k, 0], ray_d[k, 1], ray_d[k, 2],
                    best_mx, best_my, best_mz,
                )
                if rk > huber_delta_m:
                    r_ratio = huber_delta_m / rk
                    h_ray[k] = r_ratio * r_ratio
    elif n_rays == 2 and n_anc > 0:
        sep, mx, my, mz, s_ang = _ray_ray_dist_mid_njit(
            ray_o[0, 0], ray_o[0, 1], ray_o[0, 2], ray_d[0, 0], ray_d[0, 1], ray_d[0, 2],
            ray_o[1, 0], ray_o[1, 1], ray_o[1, 2], ray_d[1, 0], ray_d[1, 1], ray_d[1, 2],
        )
        if s_ang >= 0.26 and sep <= 0.15:
            best_found = True
            best_sep = sep
            best_mx, best_my, best_mz = mx, my, mz
            best_sin = s_ang

    # Depth-bleed & chair-occlusion gate when >=2 rays converge cleanly
    n_anc_kept = n_anc
    if best_found and best_sep <= 0.15 and best_sin >= 0.26 and n_anc > 0:
        eff_depth_sigma = depth_2ray_sigma_m
        gate_sq = depth_bleed_gate_m * depth_bleed_gate_m
        n_anc_kept = 0
        for m in range(n_anc):
            dx = anc_p[m, 0] - best_mx
            dy = anc_p[m, 1] - best_my
            dz = anc_p[m, 2] - best_mz
            if (dx * dx + dy * dy + dz * dz) <= gate_sq:
                anc_keep[m] = True
                n_anc_kept += 1
            else:
                anc_keep[m] = False
                h_anc[m] = 0.0

    inv_r2 = 1.0 / (ray_sigma_m * ray_sigma_m)
    inv_d2 = 1.0 / (eff_depth_sigma * eff_depth_sigma)
    wp = 16.0 if has_prior else 1e-6

    # Precompute ray Plucker matrices P = I - d d^T & Po = P @ o into caller scratch arrays
    for k in range(n_rays):
        ox, oy, oz = ray_o[k, 0], ray_o[k, 1], ray_o[k, 2]
        dx, dy, dz = ray_d[k, 0], ray_d[k, 1], ray_d[k, 2]
        q00 = 1.0 - dx * dx
        q01 = -dx * dy
        q02 = -dx * dz
        q11 = 1.0 - dy * dy
        q12 = -dy * dz
        q22 = 1.0 - dz * dz
        p00[k] = q00
        p01[k] = q01
        p02[k] = q02
        p11[k] = q11
        p12[k] = q12
        p22[k] = q22
        po0[k] = q00 * ox + q01 * oy + q02 * oz
        po1[k] = q01 * ox + q11 * oy + q12 * oz
        po2[k] = q02 * ox + q12 * oy + q22 * oz
        rw_s[k] = ray_w[k] * inv_r2

    x0 = x1 = x2 = 0.0
    huber_sq = huber_delta_m * huber_delta_m
    for it in range(irls_iters):
        a00 = a11 = a22 = wp
        a01 = a02 = a12 = 0.0
        b0 = wp * px_pr if has_prior else 0.0
        b1 = wp * py_pr if has_prior else 0.0
        b2 = wp * pz_pr if has_prior else 0.0

        for k in range(n_rays):
            wk = rw_s[k] * h_ray[k]
            a00 += wk * p00[k]
            a01 += wk * p01[k]
            a02 += wk * p02[k]
            a11 += wk * p11[k]
            a12 += wk * p12[k]
            a22 += wk * p22[k]
            b0 += wk * po0[k]
            b1 += wk * po1[k]
            b2 += wk * po2[k]

        for m in range(n_anc):
            if not anc_keep[m]:
                continue
            wm = anc_w[m] * inv_d2 * h_anc[m]
            a00 += wm
            a11 += wm
            a22 += wm
            b0 += wm * anc_p[m, 0]
            b1 += wm * anc_p[m, 1]
            b2 += wm * anc_p[m, 2]

        x0, x1, x2 = _solve_3x3_spd_njit(a00, a01, a02, a11, a12, a22, b0, b1, b2)

        if it + 1 < irls_iters:
            for k in range(n_rays):
                vx = x0 - ray_o[k, 0]
                vy = x1 - ray_o[k, 1]
                vz = x2 - ray_o[k, 2]
                rdk0 = ray_d[k, 0]
                rdk1 = ray_d[k, 1]
                rdk2 = ray_d[k, 2]
                along = vx * rdk0 + vy * rdk1 + vz * rdk2
                ex = vx - along * rdk0
                ey = vy - along * rdk1
                ez = vz - along * rdk2
                e2 = ex * ex + ey * ey + ez * ez
                if along > 0.15 and e2 <= huber_sq:
                    h_ray[k] = 1.0
                else:
                    err = math.sqrt(e2) + (0.5 if along <= 0.15 else 0.0)
                    if err <= huber_delta_m:
                        h_ray[k] = 1.0
                    else:
                        rr = huber_delta_m / (err if err > 1e-6 else 1e-6)
                        h_ray[k] = rr * rr
            for m in range(n_anc):
                if not anc_keep[m]:
                    h_anc[m] = 0.0
                    continue
                ex = x0 - anc_p[m, 0]
                ey = x1 - anc_p[m, 1]
                ez = x2 - anc_p[m, 2]
                e2 = ex * ex + ey * ey + ez * ez
                if e2 <= huber_sq:
                    h_anc[m] = 1.0
                else:
                    err = math.sqrt(e2)
                    rr = huber_delta_m / (err if err > 1e-6 else 1e-6)
                    h_anc[m] = rr * rr

    return x0, x1, x2, n_anc_kept


@_maybe_njit
def _solve_joint_irls_njit(
    ray_o: np.ndarray,      # (R, 3)
    ray_d: np.ndarray,      # (R, 3)
    ray_w: np.ndarray,      # (R,)
    n_rays: int,
    anc_p: np.ndarray,      # (A, 3)
    anc_w: np.ndarray,      # (A,)
    n_anc: int,
    has_prior: bool,
    px_pr: float, py_pr: float, pz_pr: float,
    ray_sigma_m: float,
    depth_sigma_m: float,
    depth_2ray_sigma_m: float,
    depth_bleed_gate_m: float,
    huber_delta_m: float,
    irls_iters: int,
) -> tuple[float, float, float, np.ndarray, np.ndarray, int]:
    """Compiled 2-Ray RANSAC Initialized + Depth-Bleed-Gated Huber IRLS 3D Joint Solver (<0.004 ms/joint!)."""
    nr_cap = n_rays if n_rays > 1 else 1
    na_cap = n_anc if n_anc > 1 else 1
    h_ray = np.ones(nr_cap, dtype=np.float64)
    h_anc = np.ones(na_cap, dtype=np.float64)
    anc_keep = np.ones(na_cap, dtype=np.bool_)
    p00 = np.empty(nr_cap, dtype=np.float64)
    p01 = np.empty(nr_cap, dtype=np.float64)
    p02 = np.empty(nr_cap, dtype=np.float64)
    p11 = np.empty(nr_cap, dtype=np.float64)
    p12 = np.empty(nr_cap, dtype=np.float64)
    p22 = np.empty(nr_cap, dtype=np.float64)
    po0 = np.empty(nr_cap, dtype=np.float64)
    po1 = np.empty(nr_cap, dtype=np.float64)
    po2 = np.empty(nr_cap, dtype=np.float64)
    rw_s = np.empty(nr_cap, dtype=np.float64)
    x0, x1, x2, n_anc_kept = _solve_joint_irls_buf_njit(
        ray_o, ray_d, ray_w, n_rays,
        anc_p, anc_w, n_anc,
        has_prior, px_pr, py_pr, pz_pr,
        ray_sigma_m, depth_sigma_m, depth_2ray_sigma_m,
        depth_bleed_gate_m, huber_delta_m, irls_iters,
        h_ray, h_anc, anc_keep,
        p00, p01, p02, p11, p12, p22, po0, po1, po2, rw_s,
    )
    return x0, x1, x2, h_ray, h_anc, n_anc_kept


@_maybe_njit
def _n_cam_lr_consensus_buf_njit(
    n: int,
    o_l: np.ndarray, d_l: np.ndarray,
    o_r: np.ndarray, d_r: np.ndarray,
    cam_w: np.ndarray,
    has_prior: bool,
    plx: float, ply: float, plz: float,
    prx: float, pry: float, prz: float,
    vote: np.ndarray,
    unary: np.ndarray,
    best_sign: np.ndarray,
    cand: np.ndarray,
    flip: np.ndarray,
) -> None:
    """Zero-allocation N-Camera Pairwise Epipolar Majority-Consensus L/R Disambiguator (halved clique scoring!)."""
    for i in range(n):
        flip[i] = 0
        unary[i] = 0.0
        best_sign[i] = 1
        for j in range(n):
            vote[i, j] = 0.0
    if n < 3:
        return

    for a in range(n):
        ola0, ola1, ola2 = o_l[a, 0], o_l[a, 1], o_l[a, 2]
        dla0, dla1, dla2 = d_l[a, 0], d_l[a, 1], d_l[a, 2]
        ora0, ora1, ora2 = o_r[a, 0], o_r[a, 1], o_r[a, 2]
        dra0, dra1, dra2 = d_r[a, 0], d_r[a, 1], d_r[a, 2]
        wa = cam_w[a]
        for b in range(a + 1, n):
            olb0, olb1, olb2 = o_l[b, 0], o_l[b, 1], o_l[b, 2]
            dlb0, dlb1, dlb2 = d_l[b, 0], d_l[b, 1], d_l[b, 2]
            orb0, orb1, orb2 = o_r[b, 0], o_r[b, 1], o_r[b, 2]
            drb0, drb1, drb2 = d_r[b, 0], d_r[b, 1], d_r[b, 2]
            dn_l, _, _, _, sin_l = _ray_ray_dist_mid_njit(ola0, ola1, ola2, dla0, dla1, dla2, olb0, olb1, olb2, dlb0, dlb1, dlb2)
            dn_r, _, _, _, sin_r = _ray_ray_dist_mid_njit(ora0, ora1, ora2, dra0, dra1, dra2, orb0, orb1, orb2, drb0, drb1, drb2)
            if sin_l < 0.18 or sin_r < 0.18:
                continue
            ds_lr, _, _, _, _ = _ray_ray_dist_mid_njit(ola0, ola1, ola2, dla0, dla1, dla2, orb0, orb1, orb2, drb0, drb1, drb2)
            ds_rl, _, _, _, _ = _ray_ray_dist_mid_njit(ora0, ora1, ora2, dra0, dra1, dra2, olb0, olb1, olb2, dlb0, dlb1, dlb2)
            e_norm = dn_l + dn_r
            e_swap = ds_lr + ds_rl
            diff = e_swap - e_norm
            w_ab = wa * cam_w[b]
            if diff > 0.06 and e_norm < 0.26:
                v_s = (diff if diff < 0.50 else 0.50) * w_ab
                vote[a, b] = v_s
                vote[b, a] = v_s
            elif diff < -0.06 and e_swap < 0.26:
                v_s = (diff if diff > -0.50 else -0.50) * w_ab
                vote[a, b] = v_s
                vote[b, a] = v_s

    if has_prior:
        for i in range(n):
            p_norm = (
                _ray_pt_dist_njit(o_l[i, 0], o_l[i, 1], o_l[i, 2], d_l[i, 0], d_l[i, 1], d_l[i, 2], plx, ply, plz)
                + _ray_pt_dist_njit(o_r[i, 0], o_r[i, 1], o_r[i, 2], d_r[i, 0], d_r[i, 1], d_r[i, 2], prx, pry, prz)
            )
            p_swap = (
                _ray_pt_dist_njit(o_l[i, 0], o_l[i, 1], o_l[i, 2], d_l[i, 0], d_l[i, 1], d_l[i, 2], prx, pry, prz)
                + _ray_pt_dist_njit(o_r[i, 0], o_r[i, 1], o_r[i, 2], d_r[i, 0], d_r[i, 1], d_r[i, 2], plx, ply, plz)
            )
            ud = p_swap - p_norm
            if ud > 0.08:
                unary[i] = 0.40 * (ud if ud < 0.45 else 0.45) * cam_w[i]
            elif ud < -0.08:
                unary[i] = 0.40 * (ud if ud > -0.45 else -0.45) * cam_w[i]

    # Pairwise sum vote[i,j] * si * sj is invariant to global sign flip pol -> -pol! Compute O(n^2) ONCE per seed!
    best_score = -1e18
    for seed in range(n):
        n_pos = 0
        unary_pos = 0.0
        for i in range(n):
            if i == seed or vote[seed, i] >= 0.0:
                cand[i] = 1
                n_pos += 1
                unary_pos += unary[i]
            else:
                cand[i] = -1
                unary_pos -= unary[i]
        pair_sc = 0.0
        for i in range(n):
            ci = cand[i]
            for j in range(i + 1, n):
                pair_sc += vote[i, j] * float(ci * cand[j])
        tie = 0.0 if has_prior else (0.02 * float(2 * n_pos - n))
        sc_pos = pair_sc + unary_pos + tie
        sc_neg = pair_sc - unary_pos - tie
        if sc_pos >= sc_neg:
            if sc_pos > best_score:
                best_score = sc_pos
                for i in range(n):
                    best_sign[i] = cand[i]
        else:
            if sc_neg > best_score:
                best_score = sc_neg
                for i in range(n):
                    best_sign[i] = -cand[i]

    for _ in range(2):
        changed = False
        for i in range(n):
            field_i = unary[i]
            for j in range(n):
                if j != i:
                    field_i += vote[i, j] * float(best_sign[j])
            want = 1 if field_i >= -0.04 else -1
            if want != best_sign[i]:
                best_sign[i] = want
                changed = True
        if not changed:
            break

    for i in range(n):
        flip[i] = 1 if best_sign[i] < 0 else 0


@_maybe_njit
def _n_cam_lr_consensus_njit(
    o_l: np.ndarray, d_l: np.ndarray,
    o_r: np.ndarray, d_r: np.ndarray,
    cam_w: np.ndarray,
    has_prior: bool,
    plx: float, ply: float, plz: float,
    prx: float, pry: float, prz: float,
) -> np.ndarray:
    """True N-Camera (`N >= 3..12`) Pairwise Epipolar Majority-Consensus L/R Disambiguator!"""
    n = o_l.shape[0]
    flip = np.zeros(n, dtype=np.int32)
    if n < 3:
        return flip
    vote = np.empty((n, n), dtype=np.float64)
    unary = np.empty(n, dtype=np.float64)
    best_sign = np.empty(n, dtype=np.int32)
    cand = np.empty(n, dtype=np.int32)
    _n_cam_lr_consensus_buf_njit(
        n, o_l, d_l, o_r, d_r, cam_w,
        has_prior, plx, ply, plz, prx, pry, prz,
        vote, unary, best_sign, cand, flip,
    )
    return flip


@_maybe_njit
def _unproject_all_cams_njit(
    M: int,
    cam_kpts: np.ndarray,      # (M, 17, 3) float64
    cam_intr: np.ndarray,      # (M, 9) float64 [fx, fy, cx, cy, k1, k2, p1, p2, k3]
    cam_has_dist: np.ndarray,  # (M,) bool
    cam_Rt: np.ndarray,        # (M, 3, 3) float64
    out_xy_n: np.ndarray,      # (M, 17, 2) float64
    out_ray_d: np.ndarray,     # (M, 17, 3) float64
) -> None:
    """Single-call zero-allocation batch unprojection of all 17 keypoints across all M cameras!"""
    for m in range(M):
        inv_fx = 1.0 / cam_intr[m, 0]
        inv_fy = 1.0 / cam_intr[m, 1]
        cx = cam_intr[m, 2]
        cy = cam_intr[m, 3]
        has_d = cam_has_dist[m]
        k1 = cam_intr[m, 4]
        k2 = cam_intr[m, 5]
        p1 = cam_intr[m, 6]
        p2 = cam_intr[m, 7]
        k3 = cam_intr[m, 8]
        r00, r01, r02 = cam_Rt[m, 0, 0], cam_Rt[m, 0, 1], cam_Rt[m, 0, 2]
        r10, r11, r12 = cam_Rt[m, 1, 0], cam_Rt[m, 1, 1], cam_Rt[m, 1, 2]
        r20, r21, r22 = cam_Rt[m, 2, 0], cam_Rt[m, 2, 1], cam_Rt[m, 2, 2]
        for j in range(17):
            if cam_kpts[m, j, 2] <= 0.01:
                out_xy_n[m, j, 0] = 0.0
                out_xy_n[m, j, 1] = 0.0
                out_ray_d[m, j, 0] = 0.0
                out_ray_d[m, j, 1] = 0.0
                out_ray_d[m, j, 2] = 0.0
                continue
            x0 = (cam_kpts[m, j, 0] - cx) * inv_fx
            y0 = (cam_kpts[m, j, 1] - cy) * inv_fy
            x = x0
            y = y0
            if has_d:
                for _ in range(5):
                    r2 = x * x + y * y
                    denom = 1.0 + ((k3 * r2 + k2) * r2 + k1) * r2
                    if denom < 1e-6:
                        denom = 1e-6
                    icdist = 1.0 / denom
                    dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
                    dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
                    x = (x0 - dx) * icdist
                    y = (y0 - dy) * icdist
            out_xy_n[m, j, 0] = x
            out_xy_n[m, j, 1] = y
            inv_n = 1.0 / math.sqrt(x * x + y * y + 1.0)
            dxc = x * inv_n
            dyc = y * inv_n
            dzc = inv_n
            wx = r00 * dxc + r01 * dyc + r02 * dzc
            wy = -(r10 * dxc + r11 * dyc + r12 * dzc)
            wz = r20 * dxc + r21 * dyc + r22 * dzc
            wn = math.sqrt(wx * wx + wy * wy + wz * wz)
            inv_w = 1.0 / (wn if wn > 1e-12 else 1e-12)
            out_ray_d[m, j, 0] = wx * inv_w
            out_ray_d[m, j, 1] = wy * inv_w
            out_ray_d[m, j, 2] = wz * inv_w


@_maybe_njit
def _disambiguate_all_pairs_njit(
    M: int,
    ref_m: int,
    bilateral_pairs: np.ndarray,  # (6, 2) int32
    cam_orig: np.ndarray,         # (M, 3) float64
    cam_ray_d: np.ndarray,        # (M, 17, 3) float64 in-place
    cam_xy_n: np.ndarray,         # (M, 17, 2) float64 in-place
    cam_kpts: np.ndarray,         # (M, 17, 3) float64 in-place
    cam_w: np.ndarray,            # (M,) float64
    has_prior_all: bool,
    prior_w: np.ndarray,          # (17, 3) float64
    min_2d_conf: float,
    min_foot_conf: float,
) -> int:
    """Single-call compiled 6-pair L/R disambiguator + duplicate-collapse guard (0 Python->Numba micro-crossings!)."""
    if M < 2:
        return 0
    cap = M if M > 1 else 1
    pair_m = np.empty(cap, dtype=np.int32)
    pair_sep = np.empty(cap, dtype=np.float64)
    o_l = np.empty((cap, 3), dtype=np.float64)
    d_l = np.empty((cap, 3), dtype=np.float64)
    o_r = np.empty((cap, 3), dtype=np.float64)
    d_r = np.empty((cap, 3), dtype=np.float64)
    cw_arr = np.empty(cap, dtype=np.float64)
    vote = np.empty((cap, cap), dtype=np.float64)
    unary = np.empty(cap, dtype=np.float64)
    best_sign = np.empty(cap, dtype=np.int32)
    cand = np.empty(cap, dtype=np.int32)
    flips = np.empty(cap, dtype=np.int32)
    swaps_fixed = 0

    for pi in range(6):
        lj = bilateral_pairs[pi, 0]
        rj = bilateral_pairs[pi, 1]
        conf_thr = min_foot_conf if lj >= 13 else min_2d_conf

        has_pl = False
        has_pr = False
        plx = ply = plz = 0.0
        prx = pry = prz = 0.0
        if has_prior_all:
            plx, ply, plz = prior_w[lj, 0], prior_w[lj, 1], prior_w[lj, 2]
            if (plx * plx + ply * ply + plz * plz) > 0.01:
                has_pl = True
            prx, pry, prz = prior_w[rj, 0], prior_w[rj, 1], prior_w[rj, 2]
            if (prx * prx + pry * pry + prz * prz) > 0.01:
                has_pr = True
        has_p_pair = has_pl and has_pr

        n_p = 0
        max_sep = -1.0
        anchor_i = 0
        for m in range(M):
            if cam_w[m] <= 0.25:
                continue
            cl = cam_kpts[m, lj, 2]
            cr = cam_kpts[m, rj, 2]
            if cl >= conf_thr and cr >= conf_thr:
                pair_m[n_p] = m
                du = cam_kpts[m, lj, 0] - cam_kpts[m, rj, 0]
                dv = cam_kpts[m, lj, 1] - cam_kpts[m, rj, 1]
                sep_px = math.sqrt(du * du + dv * dv)
                pair_sep[n_p] = sep_px
                if sep_px > max_sep:
                    max_sep = sep_px
                    anchor_i = n_p
                o_l[n_p, 0] = cam_orig[m, 0]; o_l[n_p, 1] = cam_orig[m, 1]; o_l[n_p, 2] = cam_orig[m, 2]
                o_r[n_p, 0] = cam_orig[m, 0]; o_r[n_p, 1] = cam_orig[m, 1]; o_r[n_p, 2] = cam_orig[m, 2]
                d_l[n_p, 0] = cam_ray_d[m, lj, 0]; d_l[n_p, 1] = cam_ray_d[m, lj, 1]; d_l[n_p, 2] = cam_ray_d[m, lj, 2]
                d_r[n_p, 0] = cam_ray_d[m, rj, 0]; d_r[n_p, 1] = cam_ray_d[m, rj, 1]; d_r[n_p, 2] = cam_ray_d[m, rj, 2]
                cw_arr[n_p] = cam_w[m] * 0.5 * (cl + cr)
                n_p += 1
        # One or two usable cameras: there is no majority, so the previous skeleton settles which camera is mislabelled.
        # If every camera contradicts it, the history is the suspect and the labels stay (see identity.py).
        if has_p_pair and (n_p == 1 or n_p == 2):
            n_bad = 0
            bad_i = -1
            for idx_c in range(n_p):
                cn = (
                    _ray_pt_dist_njit(o_l[idx_c, 0], o_l[idx_c, 1], o_l[idx_c, 2], d_l[idx_c, 0], d_l[idx_c, 1], d_l[idx_c, 2], plx, ply, plz)
                    + _ray_pt_dist_njit(o_r[idx_c, 0], o_r[idx_c, 1], o_r[idx_c, 2], d_r[idx_c, 0], d_r[idx_c, 1], d_r[idx_c, 2], prx, pry, prz)
                )
                cs = (
                    _ray_pt_dist_njit(o_l[idx_c, 0], o_l[idx_c, 1], o_l[idx_c, 2], d_l[idx_c, 0], d_l[idx_c, 1], d_l[idx_c, 2], prx, pry, prz)
                    + _ray_pt_dist_njit(o_r[idx_c, 0], o_r[idx_c, 1], o_r[idx_c, 2], d_r[idx_c, 0], d_r[idx_c, 1], d_r[idx_c, 2], plx, ply, plz)
                )
                if cs < 0.30 and cs + 0.12 < cn:
                    n_bad += 1
                    bad_i = idx_c
            if n_bad == 1:
                mc = pair_m[bad_i]
                for c_i in range(3):
                    tk = cam_kpts[mc, lj, c_i]; cam_kpts[mc, lj, c_i] = cam_kpts[mc, rj, c_i]; cam_kpts[mc, rj, c_i] = tk
                    tr = cam_ray_d[mc, lj, c_i]; cam_ray_d[mc, lj, c_i] = cam_ray_d[mc, rj, c_i]; cam_ray_d[mc, rj, c_i] = tr
                for c_i in range(2):
                    tx = cam_xy_n[mc, lj, c_i]; cam_xy_n[mc, lj, c_i] = cam_xy_n[mc, rj, c_i]; cam_xy_n[mc, rj, c_i] = tx
                swaps_fixed += 1
                continue

        if n_p < 2:
            continue

        # Bidirectional Duplicate-Collapse Guard
        if max_sep > 40.0:
            collapsed_any = False
            for idx_c in range(n_p):
                if idx_c == anchor_i or pair_sep[idx_c] >= 18.0:
                    continue
                el = _ray_ray_dist_mid_njit(
                    o_l[anchor_i, 0], o_l[anchor_i, 1], o_l[anchor_i, 2],
                    d_l[anchor_i, 0], d_l[anchor_i, 1], d_l[anchor_i, 2],
                    o_l[idx_c, 0], o_l[idx_c, 1], o_l[idx_c, 2],
                    d_l[idx_c, 0], d_l[idx_c, 1], d_l[idx_c, 2],
                )[0]
                er = _ray_ray_dist_mid_njit(
                    o_r[anchor_i, 0], o_r[anchor_i, 1], o_r[anchor_i, 2],
                    d_r[anchor_i, 0], d_r[anchor_i, 1], d_r[anchor_i, 2],
                    o_r[idx_c, 0], o_r[idx_c, 1], o_r[idx_c, 2],
                    d_r[idx_c, 0], d_r[idx_c, 1], d_r[idx_c, 2],
                )[0]
                mc = pair_m[idx_c]
                if el + 0.04 < er:
                    cam_kpts[mc, rj, 2] = 0.0
                    collapsed_any = True
                elif er + 0.04 < el:
                    cam_kpts[mc, lj, 2] = 0.0
                    collapsed_any = True
            if collapsed_any and n_p == 2:
                continue

        # Branch A: True N >= 3 Camera Pairwise Majority-Consensus L/R Disambiguation
        if n_p >= 3:
            _n_cam_lr_consensus_buf_njit(
                n_p, o_l, d_l, o_r, d_r, cw_arr,
                has_p_pair, plx, ply, plz, prx, pry, prz,
                vote, unary, best_sign, cand, flips,
            )
            for idx_c in range(n_p):
                if flips[idx_c] != 0:
                    mc = pair_m[idx_c]
                    for c_i in range(3):
                        tk = cam_kpts[mc, lj, c_i]
                        cam_kpts[mc, lj, c_i] = cam_kpts[mc, rj, c_i]
                        cam_kpts[mc, rj, c_i] = tk
                        tr = cam_ray_d[mc, lj, c_i]
                        cam_ray_d[mc, lj, c_i] = cam_ray_d[mc, rj, c_i]
                        cam_ray_d[mc, rj, c_i] = tr
                    for c_i in range(2):
                        tx = cam_xy_n[mc, lj, c_i]
                        cam_xy_n[mc, lj, c_i] = cam_xy_n[mc, rj, c_i]
                        cam_xy_n[mc, rj, c_i] = tx
                    swaps_fixed += 1
            continue

        # Branch B: Fast 2-camera epipolar + temporal disambiguation (zero Python->Numba micro-crossings!)
        i0 = 0 if pair_m[0] == ref_m else (1 if pair_m[1] == ref_m else 0)
        i1 = 1 - i0
        ref_swapped = False

        if has_p_pair:
            ref_p_norm = (
                _ray_pt_dist_njit(o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2], plx, ply, plz)
                + _ray_pt_dist_njit(o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2], prx, pry, prz)
            )
            ref_p_swap = (
                _ray_pt_dist_njit(o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2], prx, pry, prz)
                + _ray_pt_dist_njit(o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2], plx, ply, plz)
            )
            if ref_p_swap + 0.10 < ref_p_norm:
                sec_p_norm = (
                    _ray_pt_dist_njit(o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2], plx, ply, plz)
                    + _ray_pt_dist_njit(o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2], prx, pry, prz)
                )
                e_n = (
                    _ray_ray_dist_mid_njit(o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2],
                                           o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2])[0]
                    + _ray_ray_dist_mid_njit(o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2],
                                             o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2])[0]
                )
                e_s = (
                    _ray_ray_dist_mid_njit(o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2],
                                           o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2])[0]
                    + _ray_ray_dist_mid_njit(o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2],
                                             o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2])[0]
                )
                if sec_p_norm < 0.30 and e_s + 0.08 < e_n:
                    mc = pair_m[i0]
                    for c_i in range(3):
                        tk = cam_kpts[mc, lj, c_i]; cam_kpts[mc, lj, c_i] = cam_kpts[mc, rj, c_i]; cam_kpts[mc, rj, c_i] = tk
                        tr = cam_ray_d[mc, lj, c_i]; cam_ray_d[mc, lj, c_i] = cam_ray_d[mc, rj, c_i]; cam_ray_d[mc, rj, c_i] = tr
                    for c_i in range(2):
                        tx = cam_xy_n[mc, lj, c_i]; cam_xy_n[mc, lj, c_i] = cam_xy_n[mc, rj, c_i]; cam_xy_n[mc, rj, c_i] = tx
                    swaps_fixed += 1
                    ref_swapped = True

        if ref_swapped:
            continue

        dn_l, mnlx, mnly, mnlz, sin_l = _ray_ray_dist_mid_njit(
            o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2],
            o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2],
        )
        dn_r, mnrx, mnry, mnrz, sin_r = _ray_ray_dist_mid_njit(
            o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2],
            o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2],
        )
        if sin_l < 0.20 or sin_r < 0.20:
            continue
        ds_lr, mslx, msly, mslz, _ = _ray_ray_dist_mid_njit(
            o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2],
            o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2],
        )
        ds_rl, msrx, msry, msrz, _ = _ray_ray_dist_mid_njit(
            o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2],
            o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2],
        )

        cost_norm = dn_l + dn_r
        cost_swap = ds_lr + ds_rl
        if has_p_pair:
            if dn_l < 1.0 and dn_r < 1.0:
                cost_norm += 0.35 * (
                    math.sqrt((mnlx - plx) ** 2 + (mnly - ply) ** 2 + (mnlz - plz) ** 2)
                    + math.sqrt((mnrx - prx) ** 2 + (mnry - pry) ** 2 + (mnrz - prz) ** 2)
                )
            if ds_lr < 1.0 and ds_rl < 1.0:
                cost_swap += 0.35 * (
                    math.sqrt((mslx - plx) ** 2 + (msly - ply) ** 2 + (mslz - plz) ** 2)
                    + math.sqrt((msrx - prx) ** 2 + (msry - pry) ** 2 + (msrz - prz) ** 2)
                )

        if cost_swap + 0.07 < cost_norm and (ds_lr + ds_rl) < 0.26:
            mc = pair_m[i1]
            for c_i in range(3):
                tk = cam_kpts[mc, lj, c_i]; cam_kpts[mc, lj, c_i] = cam_kpts[mc, rj, c_i]; cam_kpts[mc, rj, c_i] = tk
                tr = cam_ray_d[mc, lj, c_i]; cam_ray_d[mc, lj, c_i] = cam_ray_d[mc, rj, c_i]; cam_ray_d[mc, rj, c_i] = tr
            for c_i in range(2):
                tx = cam_xy_n[mc, lj, c_i]; cam_xy_n[mc, lj, c_i] = cam_xy_n[mc, rj, c_i]; cam_xy_n[mc, rj, c_i] = tx
            swaps_fixed += 1

    return swaps_fixed


@_maybe_njit
def _drop_crossed_limb_anchors_njit(M: int, anc_p: np.ndarray, anc_ok: np.ndarray, prior_w: np.ndarray) -> None:
    """Where one leg or forearm crosses in front of the other, depth at both joints measures the nearer one.

    Discards that depth for the hidden joint in-place. Its 2D ray stays valid and is solved against the bone length.
    """
    for a in range(7, 16, 1):
        if a == 8 or a == 10 or a == 11 or a == 12 or a == 14:
            continue
        b = a + 1
        sep = 0.0
        for c in range(3):
            sep += (prior_w[a, c] - prior_w[b, c]) ** 2
        if sep < 0.20 * 0.20:
            continue
        for m in range(M):
            if not (anc_ok[m, a] and anc_ok[m, b]):
                continue
            dab = da = db = 0.0
            for c in range(3):
                dab += (anc_p[m, a, c] - anc_p[m, b, c]) ** 2
                da += (anc_p[m, a, c] - prior_w[a, c]) ** 2
                db += (anc_p[m, b, c] - prior_w[b, c]) ** 2
            if dab < 0.14 * 0.14:
                if da > db:
                    anc_ok[m, a] = False
                else:
                    anc_ok[m, b] = False


@_maybe_njit
def _unproject_cam_kpts_njit(
    kpts: np.ndarray,      # (17, 3) float32/float64
    fx: float, fy: float, cx: float, cy: float,
    dist: np.ndarray,      # (5,) float64
    has_dist: bool,
    Rt: np.ndarray,        # (3, 3) float64
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-unproject all 17 keypoints for one camera into `(xy_n (17,2), ray_d_world (17,3))` in ~2 us!"""
    xy_n = np.zeros((17, 2), dtype=np.float64)
    ray_d = np.zeros((17, 3), dtype=np.float64)
    inv_fx = 1.0 / fx
    inv_fy = 1.0 / fy
    k1 = dist[0]
    k2 = dist[1]
    p1 = dist[2]
    p2 = dist[3]
    k3 = dist[4]
    for j in range(17):
        if kpts[j, 2] <= 0.01:
            continue
        x0 = (float(kpts[j, 0]) - cx) * inv_fx
        y0 = (float(kpts[j, 1]) - cy) * inv_fy
        x = x0
        y = y0
        if has_dist:
            for _ in range(5):
                r2 = x * x + y * y
                denom = 1.0 + ((k3 * r2 + k2) * r2 + k1) * r2
                if denom < 1e-6:
                    denom = 1e-6
                icdist = 1.0 / denom
                dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
                dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
                x = (x0 - dx) * icdist
                y = (y0 - dy) * icdist
        xy_n[j, 0] = x
        xy_n[j, 1] = y
        inv_n = 1.0 / math.sqrt(x * x + y * y + 1.0)
        dxc = x * inv_n
        dyc = y * inv_n
        dzc = inv_n
        wx = Rt[0, 0] * dxc + Rt[0, 1] * dyc + Rt[0, 2] * dzc
        wy = -(Rt[1, 0] * dxc + Rt[1, 1] * dyc + Rt[1, 2] * dzc)
        wz = Rt[2, 0] * dxc + Rt[2, 1] * dyc + Rt[2, 2] * dzc
        wn = math.sqrt(wx * wx + wy * wy + wz * wz)
        inv_w = 1.0 / (wn if wn > 1e-12 else 1e-12)
        ray_d[j, 0] = wx * inv_w
        ray_d[j, 1] = wy * inv_w
        ray_d[j, 2] = wz * inv_w
    return xy_n, ray_d


@_maybe_njit
def _sample_rgbd_cam_anchors_into_njit(
    depth_m: np.ndarray,
    kpts: np.ndarray,
    xy_n: np.ndarray,
    Rt: np.ndarray,
    t_w2c: np.ndarray,
    dcol: int,
    flip_depth_x: bool,
    is_kinect_ir: bool,
    intr_w: float,
    intr_h: float,
    apply_jrad: bool,
    jrad_arr: np.ndarray,
    min_2d_conf: float,
    min_foot_conf: float,
    torso_z_band_m: float,
    anc_p: np.ndarray,
    anc_ok: np.ndarray,
    patch_buf: np.ndarray,
) -> None:
    """Zero-allocation sampler for all 17 metric 3D world depth anchors of one RGB-D camera."""
    for j in range(17):
        anc_ok[j] = False

    # Estimate torso Z median across shoulders & hips (5, 6, 11, 12)
    tz_buf = np.empty(4, dtype=np.float64)
    n_tz = 0
    for tj in (5, 6, 11, 12):
        if float(kpts[tj, 2]) >= 0.45:
            jr = jrad_arr[tj] if (apply_jrad and is_kinect_ir) else 0.0
            zm = _sample_kinect_rgbd_z_buf_njit(
                depth_m, float(kpts[tj, 0]), float(kpts[tj, 1]),
                dcol, flip_depth_x, is_kinect_ir, intr_w, intr_h, jr, patch_buf,
            )
            if 0.40 <= zm <= 4.8:
                tz_buf[n_tz] = zm
                n_tz += 1
    has_tz = n_tz > 0
    tz_med = 0.0
    if has_tz:
        for i in range(n_tz):
            for k in range(i + 1, n_tz):
                if tz_buf[k] < tz_buf[i]:
                    tmp = tz_buf[i]
                    tz_buf[i] = tz_buf[k]
                    tz_buf[k] = tmp
        tz_med = tz_buf[n_tz // 2]

    t0, t1, t2 = t_w2c[0], t_w2c[1], t_w2c[2]
    r00, r01, r02 = Rt[0, 0], Rt[0, 1], Rt[0, 2]
    r10, r11, r12 = Rt[1, 0], Rt[1, 1], Rt[1, 2]
    r20, r21, r22 = Rt[2, 0], Rt[2, 1], Rt[2, 2]
    for j in range(17):
        cthr = min_foot_conf if j >= 13 else min_2d_conf
        if float(kpts[j, 2]) < cthr:
            continue
        jr = jrad_arr[j] if (apply_jrad and is_kinect_ir) else 0.0
        zm = _sample_kinect_rgbd_z_buf_njit(
            depth_m, float(kpts[j, 0]), float(kpts[j, 1]),
            dcol, flip_depth_x, is_kinect_ir, intr_w, intr_h, jr, patch_buf,
        )
        if zm < 0.0:
            continue
        if has_tz and abs(zm - tz_med) > torso_z_band_m:
            continue
        dx = xy_n[j, 0] * zm - t0
        dy = xy_n[j, 1] * zm - t1
        dz = zm - t2
        anc_p[j, 0] = r00 * dx + r01 * dy + r02 * dz
        anc_p[j, 1] = -(r10 * dx + r11 * dy + r12 * dz)
        anc_p[j, 2] = r20 * dx + r21 * dy + r22 * dz
        anc_ok[j] = True


@_maybe_njit
def _sample_rgbd_cam_anchors_njit(
    depth_m: np.ndarray,
    kpts: np.ndarray,
    xy_n: np.ndarray,
    Rt: np.ndarray,
    t_w2c: np.ndarray,
    dcol: int,
    flip_depth_x: bool,
    is_kinect_ir: bool,
    intr_w: float,
    intr_h: float,
    apply_jrad: bool,
    jrad_arr: np.ndarray,
    min_2d_conf: float,
    min_foot_conf: float,
    torso_z_band_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample all 17 metric 3D world depth anchors for one RGB-D camera in a single `@njit` pass."""
    anc_p = np.zeros((17, 3), dtype=np.float64)
    anc_ok = np.zeros(17, dtype=np.bool_)
    patch_buf = np.empty(169, dtype=np.float32)
    _sample_rgbd_cam_anchors_into_njit(
        depth_m, kpts, xy_n, Rt, t_w2c,
        dcol, flip_depth_x, is_kinect_ir, intr_w, intr_h,
        apply_jrad, jrad_arr, min_2d_conf, min_foot_conf, torso_z_band_m,
        anc_p, anc_ok, patch_buf,
    )
    return anc_p, anc_ok


@_maybe_njit
def _intersect_ray_bone_sphere_njit(
    ox: float, oy: float, oz: float,
    dx: float, dy: float, dz: float,
    px: float, py: float, pz: float,
    bone_len: float,
    has_prior: bool,
    prx: float, pry: float, prz: float,
    prefer_lower: bool,
) -> tuple[float, float, float]:
    ocx = ox - px
    ocy = oy - py
    ocz = oz - pz
    b = dx * ocx + dy * ocy + dz * ocz
    if has_prior:
        # A ray that grazes the bone-length sphere (a hanging leg seen from the front) leaves the depth almost free:
        # centimeters of bone error would move the joint by decimeters, or flip it between the two intersections.
        # Weigh bone length (3 cm) against the previous depth along the ray (6 cm) instead of intersecting exactly.
        tp = (prx - ox) * dx + (pry - oy) * dy + (prz - oz) * dz
        qx, qy, qz = ox + tp * dx - prx, oy + tp * dy - pry, oz + tp * dz - prz
        if tp > 0.30 and (qx * qx + qy * qy + qz * qz) < 0.30 * 0.30:
            t = tp
            for _ in range(8):
                wx, wy, wz = ocx + t * dx, ocy + t * dy, ocz + t * dz
                wn = math.sqrt(wx * wx + wy * wy + wz * wz)
                if wn < 1e-4:
                    break
                g = (t + b) / wn
                r = wn - bone_len
                dt = (r * g / 0.0009 + (t - tp) / 0.0036) / (g * g / 0.0009 + 1.0 / 0.0036)
                if dt > 0.10:
                    dt = 0.10
                elif dt < -0.10:
                    dt = -0.10
                t -= dt
                if abs(dt) < 1e-4:
                    break
            if t > 0.25:
                return ox + t * dx, oy + t * dy, oz + t * dz
    c = (ocx * ocx + ocy * ocy + ocz * ocz) - bone_len * bone_len
    disc = b * b - c
    if disc >= 0.0:
        sq = math.sqrt(disc)
        t1 = -b - sq
        t2 = -b + sq
        v1 = t1 > 0.25
        v2 = t2 > 0.25
        if v1 and v2:
            x1, y1, z1 = ox + t1 * dx, oy + t1 * dy, oz + t1 * dz
            x2, y2, z2 = ox + t2 * dx, oy + t2 * dy, oz + t2 * dz
            if has_prior:
                d1 = (x1 - prx) ** 2 + (y1 - pry) ** 2 + (z1 - prz) ** 2
                d2 = (x2 - prx) ** 2 + (y2 - pry) ** 2 + (z2 - prz) ** 2
                return (x1, y1, z1) if d1 <= d2 else (x2, y2, z2)
            if prefer_lower:
                return (x1, y1, z1) if y1 <= y2 else (x2, y2, z2)
            return x1, y1, z1
        if v1:
            return ox + t1 * dx, oy + t1 * dy, oz + t1 * dz
        if v2:
            return ox + t2 * dx, oy + t2 * dy, oz + t2 * dz
    t_cl = -b if -b > 0.30 else 0.30
    vx = ox + t_cl * dx - px
    vy = oy + t_cl * dy - py
    vz = oz + t_cl * dz - pz
    vn = math.sqrt(vx * vx + vy * vy + vz * vz)
    if vn < 1e-5:
        return px, py - bone_len, pz
    s = bone_len / vn
    return px + vx * s, py + vy * s, pz + vz * s


@_maybe_njit
def _fuse_all_joints_njit(
    solve_order: np.ndarray,   # (17,) int32
    parent_idx: np.ndarray,    # (17,) int32 (-1 if root)
    bone_lens: np.ndarray,     # (17,) float64
    cam_orig: np.ndarray,      # (M, 3) float64
    cam_ray_d: np.ndarray,     # (M, 17, 3) float64
    cam_kpts: np.ndarray,      # (M, 17, 3) float64
    cam_w: np.ndarray,         # (M,) float64
    cam_anc_p: np.ndarray,     # (M, 17, 3) float64
    cam_anc_ok: np.ndarray,    # (M, 17) bool
    cam_R: np.ndarray,         # (M, 3, 3) float64
    cam_t: np.ndarray,         # (M, 3) float64
    cam_intr: np.ndarray,      # (M, 9) float64 [fx, fy, cx, cy, k1, k2, p1, p2, k3]
    cam_has_dist: np.ndarray,  # (M,) bool
    has_prior_all: bool,
    prior_w: np.ndarray,       # (17, 3) float64
    min_2d_conf: float,
    min_foot_conf: float,
    ray_sigma_m: float,
    depth_sigma_m: float,
    depth_2ray_sigma_m: float,
    depth_bleed_gate_m: float,
    huber_delta_m: float,
    irls_iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-allocation compiled 17-joint N-camera RANSAC + Huber IRLS + distortion reprojection solver!"""
    M = cam_orig.shape[0]
    joints_w = np.zeros((17, 3), dtype=np.float64)
    confs = np.zeros(17, dtype=np.float32)
    n_rays_out = np.zeros(17, dtype=np.int32)
    n_depth_out = np.zeros(17, dtype=np.int32)
    reproj_px = np.zeros(17, dtype=np.float32)
    valid = np.zeros(17, dtype=np.bool_)

    cap = M if M > 1 else 1
    ray_o = np.empty((cap, 3), dtype=np.float64)
    ray_d = np.empty((cap, 3), dtype=np.float64)
    ray_w = np.empty(cap, dtype=np.float64)
    ray_cid = np.empty(cap, dtype=np.int32)
    anc_p = np.empty((cap, 3), dtype=np.float64)
    anc_w = np.empty(cap, dtype=np.float64)
    # Single-allocation IRLS scratch arrays reused across all 17 joints (eliminates 221 malloc/free pairs/frame!)
    h_ray = np.empty(cap, dtype=np.float64)
    h_anc = np.empty(cap, dtype=np.float64)
    anc_keep = np.empty(cap, dtype=np.bool_)
    p00 = np.empty(cap, dtype=np.float64)
    p01 = np.empty(cap, dtype=np.float64)
    p02 = np.empty(cap, dtype=np.float64)
    p11 = np.empty(cap, dtype=np.float64)
    p12 = np.empty(cap, dtype=np.float64)
    p22 = np.empty(cap, dtype=np.float64)
    po0 = np.empty(cap, dtype=np.float64)
    po1 = np.empty(cap, dtype=np.float64)
    po2 = np.empty(cap, dtype=np.float64)
    rw_s = np.empty(cap, dtype=np.float64)

    for oi in range(17):
        j = solve_order[oi]
        cthr = min_foot_conf if j >= 13 else min_2d_conf
        nr = 0
        na = 0
        c_sure = 0.0
        m_sure = -1
        # A guess at a hidden limb must not drag away a joint that a sure camera already measures with depth
        if j >= 7:
            for m in range(M):
                if cam_anc_ok[m, j] and cam_w[m] >= 0.45 and cam_kpts[m, j, 2] >= 0.60 and cam_kpts[m, j, 2] > c_sure:
                    c_sure = cam_kpts[m, j, 2]
                    m_sure = m
        for m in range(M):
            c = cam_kpts[m, j, 2]
            if c < cthr:
                continue
            if m_sure >= 0 and c < 0.5 * c_sure and _ray_pt_dist_njit(
                cam_orig[m, 0], cam_orig[m, 1], cam_orig[m, 2], cam_ray_d[m, j, 0], cam_ray_d[m, j, 1], cam_ray_d[m, j, 2],
                cam_anc_p[m_sure, j, 0], cam_anc_p[m_sure, j, 1], cam_anc_p[m_sure, j, 2],
            ) > 0.12:
                continue
            cw = cam_w[m]
            if cw <= 0.01:
                continue
            c_eff = c * cw
            ray_o[nr, 0] = cam_orig[m, 0]
            ray_o[nr, 1] = cam_orig[m, 1]
            ray_o[nr, 2] = cam_orig[m, 2]
            ray_d[nr, 0] = cam_ray_d[m, j, 0]
            ray_d[nr, 1] = cam_ray_d[m, j, 1]
            ray_d[nr, 2] = cam_ray_d[m, j, 2]
            ray_w[nr] = c_eff
            ray_cid[nr] = m
            nr += 1
            if cam_anc_ok[m, j]:
                anc_p[na, 0] = cam_anc_p[m, j, 0]
                anc_p[na, 1] = cam_anc_p[m, j, 1]
                anc_p[na, 2] = cam_anc_p[m, j, 2]
                anc_w[na] = c_eff
                na += 1

        n_rays_out[j] = nr
        n_depth_out[j] = na
        if nr == 0 and na == 0:
            reproj_px[j] = 999.0
            continue

        has_pr = False
        prx = pry = prz = 0.0
        if has_prior_all:
            prx = prior_w[j, 0]
            pry = prior_w[j, 1]
            prz = prior_w[j, 2]
            if (prx * prx + pry * pry + prz * prz) > 0.0025:
                has_pr = True

        # Single-ray + no-depth kinematic sphere solver
        if nr == 1 and na == 0:
            p_i = parent_idx[j]
            if p_i >= 0 and valid[p_i]:
                x0, x1, x2 = _intersect_ray_bone_sphere_njit(
                    ray_o[0, 0], ray_o[0, 1], ray_o[0, 2],
                    ray_d[0, 0], ray_d[0, 1], ray_d[0, 2],
                    joints_w[p_i, 0], joints_w[p_i, 1], joints_w[p_i, 2],
                    bone_lens[j], has_pr, prx, pry, prz, (j >= 13),
                )
                joints_w[j, 0] = x0
                joints_w[j, 1] = x1
                joints_w[j, 2] = x2
                c_val = ray_w[0] * 0.85
                if c_val < 0.42:
                    c_val = 0.42
                elif c_val > 0.78:
                    c_val = 0.78
                confs[j] = c_val
                reproj_px[j] = 0.0
                valid[j] = True
                continue
            if not has_pr:
                reproj_px[j] = 999.0
                continue
            t = (prx - ray_o[0, 0]) * ray_d[0, 0] + (pry - ray_o[0, 1]) * ray_d[0, 1] + (prz - ray_o[0, 2]) * ray_d[0, 2]
            if t < 0.30:
                t = 0.30
            joints_w[j, 0] = ray_o[0, 0] + t * ray_d[0, 0]
            joints_w[j, 1] = ray_o[0, 1] + t * ray_d[0, 1]
            joints_w[j, 2] = ray_o[0, 2] + t * ray_d[0, 2]
            c_val = ray_w[0] * 0.60
            confs[j] = c_val if c_val < 0.45 else 0.45
            reproj_px[j] = 0.0
            valid[j] = True
            continue

        x0, x1, x2, _ = _solve_joint_irls_buf_njit(
            ray_o, ray_d, ray_w, nr,
            anc_p, anc_w, na,
            has_pr, prx, pry, prz,
            ray_sigma_m, depth_sigma_m, depth_2ray_sigma_m,
            depth_bleed_gate_m, huber_delta_m, irls_iters,
            h_ray, h_anc, anc_keep,
            p00, p01, p02, p11, p12, p22, po0, po1, po2, rw_s,
        )
        joints_w[j, 0] = x0
        joints_w[j, 1] = x1
        joints_w[j, 2] = x2

        err_sum = 0.0
        err_cnt = 0
        inlier_conf_sum = 0.0
        px_cv = x0
        py_cv = -x1
        pz_cv = x2
        for k in range(nr):
            hk = h_ray[k]
            if hk > 0.25:
                mc = ray_cid[k]
                xc = cam_R[mc, 0, 0] * px_cv + cam_R[mc, 0, 1] * py_cv + cam_R[mc, 0, 2] * pz_cv + cam_t[mc, 0]
                yc = cam_R[mc, 1, 0] * px_cv + cam_R[mc, 1, 1] * py_cv + cam_R[mc, 1, 2] * pz_cv + cam_t[mc, 1]
                zc = cam_R[mc, 2, 0] * px_cv + cam_R[mc, 2, 1] * py_cv + cam_R[mc, 2, 2] * pz_cv + cam_t[mc, 2]
                if zc > 0.15:
                    iz = 1.0 / zc
                    xn = xc * iz
                    yn = yc * iz
                    if cam_has_dist[mc]:
                        r2 = xn * xn + yn * yn
                        k1 = cam_intr[mc, 4]
                        k2 = cam_intr[mc, 5]
                        p1 = cam_intr[mc, 6]
                        p2 = cam_intr[mc, 7]
                        k3 = cam_intr[mc, 8]
                        rad = 1.0 + ((k3 * r2 + k2) * r2 + k1) * r2
                        xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                        yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
                        up = xd * cam_intr[mc, 0] + cam_intr[mc, 2]
                        vp = yd * cam_intr[mc, 1] + cam_intr[mc, 3]
                    else:
                        up = xn * cam_intr[mc, 0] + cam_intr[mc, 2]
                        vp = yn * cam_intr[mc, 1] + cam_intr[mc, 3]
                    du = up - cam_kpts[mc, j, 0]
                    dv = vp - cam_kpts[mc, j, 1]
                    err_sum += math.sqrt(du * du + dv * dv)
                    err_cnt += 1
                    inlier_conf_sum += ray_w[k] * hk
        for m in range(na):
            hm = h_anc[m]
            if hm > 0.25:
                inlier_conf_sum += 0.65 * anc_w[m] * hm

        reproj_px[j] = (err_sum / float(err_cnt)) if err_cnt > 0 else 0.0
        confs[j] = 1.0 - math.exp(-1.35 * inlier_conf_sum)
        valid[j] = True

    return joints_w, confs, n_rays_out, n_depth_out, reproj_px, valid


@_maybe_njit
def _refine_depth_only_njit(
    joints_w: np.ndarray,     # (17, 3) float64 in-place
    confs: np.ndarray,        # (17,) float32 in-place
    valid: np.ndarray,        # (17,) bool
    n_depth: np.ndarray,      # (17,) int32 in-place
    depth_m: np.ndarray,      # (H, W) float32
    R: np.ndarray,            # (3, 3) float64
    Rt: np.ndarray,           # (3, 3) float64
    t_w2c: np.ndarray,        # (3,) float64
    fx: float, fy: float, cx: float, cy: float,
    sx: float, sy: float,
    apply_jrad: bool,
    is_kinect_ir: bool,
    jrad_arr: np.ndarray,
    pull_m: float,
) -> None:
    """Fast `@njit` depth-only view surface refinement + free-space occlusion check."""
    t0, t1, t2 = t_w2c[0], t_w2c[1], t_w2c[2]
    patch_buf = np.empty(169, dtype=np.float32)
    for j in range(17):
        if not valid[j]:
            continue
        px = joints_w[j, 0]
        py = -joints_w[j, 1]
        pz = joints_w[j, 2]
        xc = R[0, 0] * px + R[0, 1] * py + R[0, 2] * pz + t0
        yc = R[1, 0] * px + R[1, 1] * py + R[1, 2] * pz + t1
        zc = R[2, 0] * px + R[2, 1] * py + R[2, 2] * pz + t2
        if zc < 0.30 or zc > 5.5:
            continue
        xn = xc / zc
        yn = yc / zc
        u = xn * fx + cx
        v = yn * fy + cy
        z_obs = _sample_depth_patch_buf_njit(depth_m, u * sx, v * sy, 5, 0.30, 5.5, patch_buf)
        if z_obs < 0.0:
            continue
        if apply_jrad and is_kinect_ir:
            z_obs += jrad_arr[j]
        dz = z_obs - zc
        if abs(dz) <= pull_m:
            dx = xn * z_obs - t0
            dy = yn * z_obs - t1
            dzz = z_obs - t2
            pwx = Rt[0, 0] * dx + Rt[0, 1] * dy + Rt[0, 2] * dzz
            pwy = -(Rt[1, 0] * dx + Rt[1, 1] * dy + Rt[1, 2] * dzz)
            pwz = Rt[2, 0] * dx + Rt[2, 1] * dy + Rt[2, 2] * dzz
            cf = float(confs[j])
            alpha = 0.55 - 0.35 * cf
            if alpha < 0.15:
                alpha = 0.15
            elif alpha > 0.50:
                alpha = 0.50
            om = 1.0 - alpha
            joints_w[j, 0] = om * joints_w[j, 0] + alpha * pwx
            joints_w[j, 1] = om * joints_w[j, 1] + alpha * pwy
            joints_w[j, 2] = om * joints_w[j, 2] + alpha * pwz
            nc = cf + 0.12 * (1.0 - cf)
            confs[j] = nc if nc < 0.99 else 0.99
            n_depth[j] += 1
        elif z_obs > zc + 0.25:
            confs[j] = float(confs[j]) * 0.65


_SOLVE_ORDER_ARR = np.array(_COCO_SOLVE_ORDER, dtype=np.int32)
_BILATERAL_PAIRS_ARR = np.array(_BILATERAL_PAIRS, dtype=np.int32)
_PARENT_IDX_ARR = np.array(
    [_COCO_KINEMATIC_PARENT[j][0] if j in _COCO_KINEMATIC_PARENT else -1 for j in range(17)],
    dtype=np.int32,
)
_DEFAULT_BONE_LENS_ARR = np.array(
    [_COCO_KINEMATIC_PARENT[j][1] if j in _COCO_KINEMATIC_PARENT else 0.0 for j in range(17)],
    dtype=np.float64,
)


# Backwards-compatible Python wrappers (imported by recalibrator.py & unit tests)
def _solve_3x3_spd(
    a00: float, a01: float, a02: float,
    a11: float, a12: float, a22: float,
    b0: float, b1: float, b2: float,
) -> tuple[float, float, float]:
    return _solve_3x3_spd_njit(a00, a01, a02, a11, a12, a22, b0, b1, b2)


def _ray_ray_closest_dist_and_mid(
    o0: np.ndarray, d0: np.ndarray, o1: np.ndarray, d1: np.ndarray
) -> tuple[float, np.ndarray, float]:
    dist, mx, my, mz, sin_ang = _ray_ray_dist_mid_njit(
        float(o0[0]), float(o0[1]), float(o0[2]),
        float(d0[0]), float(d0[1]), float(d0[2]),
        float(o1[0]), float(o1[1]), float(o1[2]),
        float(d1[0]), float(d1[1]), float(d1[2]),
    )
    return float(dist), np.array([mx, my, mz], dtype=np.float64), float(sin_ang)


def _sample_depth_patch_m(
    depth_m: np.ndarray,
    u_d: float,
    v_d: float,
    radius: int = 4,
    z_min: float = 0.30,
    z_max: float = 5.5,
) -> float | None:
    """Foreground-aware trimmed median metric depth sample at `(u_d, v_d)` (Numba `@njit` accelerated!)."""
    val = _sample_depth_patch_njit(depth_m, float(u_d), float(v_d), int(radius), float(z_min), float(z_max))
    return None if val < 0.0 else float(val)


@_maybe_njit
def _read_view_njit(k, depth_m, read_depth, dcol, flip_x, is_ir, w, h, cx, cy, ifx, ify, has_dist, dist):
    """All 17 joints of a picture at once: undistorted line of sight, and the depth reading there (NaN = none)."""
    xyn, dep = np.empty((17, 2)), np.full(17, np.nan)
    for j in range(17):
        u, v = float(k[j, 0]), float(k[j, 1])
        x0, y0 = (u - cx) * ifx, (v - cy) * ify
        x, y = x0, y0
        if has_dist:
            for _ in range(5):
                r2 = x * x + y * y
                ic = 1.0 / max(1.0 + ((dist[4] * r2 + dist[1]) * r2 + dist[0]) * r2, 1e-6)
                dx = 2.0 * dist[2] * x * y + dist[3] * (r2 + 2.0 * x * x)
                dy = dist[2] * (r2 + 2.0 * y * y) + 2.0 * dist[3] * x * y
                x, y = (x0 - dx) * ic, (y0 - dy) * ic
        xyn[j, 0], xyn[j, 1] = x, y
        if read_depth and 2.0 < u < w - 2.0 and 2.0 < v < h - 2.0:
            z = _sample_kinect_rgbd_z_njit(depth_m, u, v, dcol, flip_x, is_ir, w, h, 0.0)
            if 0.35 < z < 6.0:
                dep[j] = z
    return xyn, dep


_NO_DEPTH = np.zeros((1, 1), dtype=np.float32)


def read_view(obs: CameraObservation, kpts: np.ndarray, read_depth: bool) -> tuple[np.ndarray, np.ndarray]:
    """`(17, 2)` normalized, undistorted joints of one camera and `(17,)` depth readings of the skin at them."""
    i = obs.intrinsics
    return _read_view_njit(
        np.asarray(kpts, dtype=np.float32), np.asarray(obs.depth_m, dtype=np.float32) if read_depth else _NO_DEPTH, read_depth, int(obs.dcol), bool(obs.flip_depth_x),
        bool(obs.depth_is_kinect_ir), float(i.width), float(i.height), float(i.cx), float(i.cy), float(i._inv_fx), float(i._inv_fy),
        bool(i._has_dist), np.asarray(i.dist_coeffs, dtype=np.float64).ravel()[:5] if i._has_dist else np.zeros(5),
    )


def _sample_kinect_rgbd_3d_cam(
    obs: CameraObservation,
    u: float,
    v: float,
    joint_idx: int | None = None,
    apply_joint_radius: bool = False,
) -> float | None:
    """Extract metric Z (camera frame meters) for pixel `(u, v)` from an RGB-D observation (`@njit` fast path!)."""
    if obs.depth_m is None:
        return None
    jrad = (
        float(_JOINT_SURFACE_RADIUS_M[joint_idx])
        if (apply_joint_radius and obs.depth_is_kinect_ir and joint_idx is not None and 0 <= joint_idx < 17)
        else 0.0
    )
    z = _sample_kinect_rgbd_z_njit(
        obs.depth_m,
        float(u),
        float(v),
        int(obs.dcol),
        bool(obs.flip_depth_x),
        bool(obs.depth_is_kinect_ir),
        float(obs.intrinsics.width),
        float(obs.intrinsics.height),
        jrad,
    )
    return None if z < 0.0 else float(z)


def _intersect_ray_bone_sphere(
    o: np.ndarray,
    d: np.ndarray,
    parent_w: np.ndarray,
    bone_len: float,
    prior_w: np.ndarray | None,
    prefer_lower: bool = False,
) -> np.ndarray:
    """Solve exact 3D point on ray `o + t*d` at distance `bone_len` from `parent_w` (single-ray foot/limb solver!)."""
    oc = o - parent_w
    b = float(d[0] * oc[0] + d[1] * oc[1] + d[2] * oc[2])
    c = float(oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2]) - bone_len * bone_len
    disc = b * b - c
    if disc >= 0.0:
        sq = math.sqrt(disc)
        t1 = -b - sq
        t2 = -b + sq
        cands = [o + t * d for t in (t1, t2) if t > 0.25]
        if len(cands) == 2:
            if prior_w is not None and (prior_w[0] ** 2 + prior_w[1] ** 2 + prior_w[2] ** 2) > 0.0025:
                d0 = float(np.linalg.norm(cands[0] - prior_w))
                d1 = float(np.linalg.norm(cands[1] - prior_w))
                return cands[0] if d0 <= d1 else cands[1]
            if prefer_lower:
                return cands[0] if cands[0][1] <= cands[1][1] else cands[1]
            return cands[0]
        if len(cands) == 1:
            return cands[0]
    t_closest = max(0.30, -b)
    p_ray = o + t_closest * d
    vec = p_ray - parent_w
    vn = math.sqrt(float(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2))
    if vn < 1e-5:
        return parent_w + np.array([0.0, -bone_len, 0.0], dtype=np.float64)
    return parent_w + vec * (bone_len / vn)


class MultikonnectSolver3D:
    """Ultra-fast (<0.15 ms @njit) RANSAC-initialized Huber IRLS multi-view 3D solver & N-cam consensus engine."""

    def __init__(
        self,
        min_2d_conf: float = 0.22,
        min_foot_conf: float = 0.15,
        huber_delta_m: float = 0.075,
        ray_sigma_m: float = 0.024,
        depth_sigma_m: float = 0.036,
        depth_2ray_sigma_m: float = 0.068,
        depth_bleed_gate_m: float = 0.17,
        torso_z_band_m: float = 0.68,
        depth_only_pull_m: float = 0.14,
        irls_iters: int = 5,
        enable_lr_disambiguation: bool = True,
        apply_joint_radius_offset: bool = True,
    ) -> None:
        self.min_2d_conf = float(min_2d_conf)
        self.min_foot_conf = float(min_foot_conf)
        self.huber_delta_m = float(huber_delta_m)
        self.ray_sigma_m = float(ray_sigma_m)
        self.depth_sigma_m = float(depth_sigma_m)
        self.depth_2ray_sigma_m = float(depth_2ray_sigma_m)
        self.depth_bleed_gate_m = float(depth_bleed_gate_m)
        self.torso_z_band_m = float(torso_z_band_m)
        self.depth_only_pull_m = float(depth_only_pull_m)
        self.irls_iters = max(1, int(irls_iters))
        self.enable_lr_disambiguation = bool(enable_lr_disambiguation)
        self.apply_joint_radius_offset = bool(apply_joint_radius_offset)

        # Reusable scratch buffers for zero-GC per-frame multi-camera solving (auto-grows above 16 cameras!)
        self._ray_o_buf = np.empty((32, 3), dtype=np.float64)
        self._ray_d_buf = np.empty((32, 3), dtype=np.float64)
        self._ray_w_buf = np.empty(32, dtype=np.float64)
        self._anc_p_buf = np.empty((32, 3), dtype=np.float64)
        self._anc_w_buf = np.empty(32, dtype=np.float64)
        self._depth_patch_buf = np.empty(169, dtype=np.float32)
        self._prior_buf = np.zeros((17, 3), dtype=np.float64)
        self._bl_buf = _DEFAULT_BONE_LENS_ARR.copy()
        self._cam_cap = 0
        self._ensure_cam_capacity(16)

    def _ensure_cam_capacity(self, m_need: int) -> None:
        if m_need <= self._cam_cap:
            return
        cap = max(m_need, self._cam_cap * 2, 16)
        self._cam_cap = cap
        self._cam_orig = np.empty((cap, 3), dtype=np.float64)
        self._cam_ray_d = np.empty((cap, 17, 3), dtype=np.float64)
        self._cam_xy_n = np.empty((cap, 17, 2), dtype=np.float64)
        self._cam_kpts = np.empty((cap, 17, 3), dtype=np.float64)
        self._cam_w = np.empty(cap, dtype=np.float64)
        self._cam_anc_p = np.zeros((cap, 17, 3), dtype=np.float64)
        self._cam_anc_ok = np.zeros((cap, 17), dtype=np.bool_)
        self._cam_R = np.empty((cap, 3, 3), dtype=np.float64)
        self._cam_Rt = np.empty((cap, 3, 3), dtype=np.float64)
        self._cam_t = np.empty((cap, 3), dtype=np.float64)
        self._cam_intr = np.empty((cap, 9), dtype=np.float64)
        self._cam_has_dist = np.empty(cap, dtype=np.bool_)

    def _disambiguate_lr_swaps(
        self,
        observations: dict[str, CameraObservation],
        poses_2d: dict[str, np.ndarray],
        prior_joints_world: np.ndarray | None,
        cam_weights: dict[str, float] | None,
        pre_orig: dict[str, np.ndarray] | None = None,
        pre_ray_d: dict[str, np.ndarray] | None = None,
        pre_xy_n: dict[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], int]:
        """Detect & correct bilateral L/R limb swaps AND duplicate-limb collapses across 2 to 12+ views!

        - For `N >= 3` active cameras seeing a bilateral pair: runs true `N x N` pairwise majority-consensus
          disambiguation (`_n_cam_lr_consensus_njit`) so even simultaneous primary + secondary swaps are fixed!
        - For `N == 2` cameras: runs epipolar + temporal disambiguation + bidirectional duplicate-collapse guard!
        """
        active_cids = [
            cid for cid, obs in observations.items()
            if obs.modality != CameraModality.DEPTH
            and cid in poses_2d
            and (cam_weights is None or float(cam_weights.get(cid, 1.0)) > 0.25)
        ]
        if len(active_cids) < 2:
            return poses_2d, 0

        ref_cid = next((c for c in active_cids if observations[c].modality == CameraModality.RGBD), active_cids[0])
        out_poses = {cid: k.copy() for cid, k in poses_2d.items()}
        swaps_fixed = 0
        has_prior = prior_joints_world is not None

        def _swap_cam_pair(cid_s: str, lj_s: int, rj_s: int) -> None:
            kp_s = out_poses[cid_s]
            tmp_k = kp_s[lj_s].copy()
            kp_s[lj_s] = kp_s[rj_s]
            kp_s[rj_s] = tmp_k
            if pre_ray_d is not None and cid_s in pre_ray_d:
                rd_s = pre_ray_d[cid_s]
                tmp_r = rd_s[lj_s].copy()
                rd_s[lj_s] = rd_s[rj_s]
                rd_s[rj_s] = tmp_r
            if pre_xy_n is not None and cid_s in pre_xy_n:
                xn_s = pre_xy_n[cid_s]
                tmp_x = xn_s[lj_s].copy()
                xn_s[lj_s] = xn_s[rj_s]
                xn_s[rj_s] = tmp_x

        for lj, rj in _BILATERAL_PAIRS:
            conf_thr = self.min_foot_conf if lj >= 13 else self.min_2d_conf
            pl = prior_joints_world[lj] if (has_prior and float(np.dot(prior_joints_world[lj], prior_joints_world[lj])) > 0.01) else None
            pr = prior_joints_world[rj] if (has_prior and float(np.dot(prior_joints_world[rj], prior_joints_world[rj])) > 0.01) else None

            # Gather all cameras that confidently observe BOTH lj and rj
            pair_cids: list[str] = []
            pair_sep_px: list[float] = []
            for cid in active_cids:
                kp = out_poses[cid]
                if float(kp[lj, 2]) >= conf_thr and float(kp[rj, 2]) >= conf_thr:
                    pair_cids.append(cid)
                    pair_sep_px.append(math.hypot(float(kp[lj, 0] - kp[rj, 0]), float(kp[lj, 1] - kp[rj, 1])))
            n_p = len(pair_cids)
            if n_p < 2:
                continue

            # Gather pre-unprojected rays (zero duplicate unprojection!)
            o_l = np.empty((n_p, 3), dtype=np.float64)
            d_l = np.empty((n_p, 3), dtype=np.float64)
            o_r = np.empty((n_p, 3), dtype=np.float64)
            d_r = np.empty((n_p, 3), dtype=np.float64)
            cw_arr = np.empty(n_p, dtype=np.float64)
            for idx_c, cid in enumerate(pair_cids):
                kp = out_poses[cid]
                if pre_orig is not None and pre_ray_d is not None and cid in pre_ray_d:
                    oc = pre_orig[cid]
                    rdc = pre_ray_d[cid]
                    o_l[idx_c] = oc
                    o_r[idx_c] = oc
                    d_l[idx_c] = rdc[lj]
                    d_r[idx_c] = rdc[rj]
                else:
                    obs = observations[cid]
                    ol_c, dl_c = obs.extrinsics.unproject_ray_world(float(kp[lj, 0]), float(kp[lj, 1]), obs.intrinsics)
                    or_c, dr_c = obs.extrinsics.unproject_ray_world(float(kp[rj, 0]), float(kp[rj, 1]), obs.intrinsics)
                    o_l[idx_c] = ol_c
                    d_l[idx_c] = dl_c
                    o_r[idx_c] = or_c
                    d_r[idx_c] = dr_c
                cw = 1.0 if cam_weights is None else float(cam_weights.get(cid, 1.0))
                cw_arr[idx_c] = cw * 0.5 * (float(kp[lj, 2]) + float(kp[rj, 2]))

            # Bidirectional Duplicate-Collapse Guard
            max_sep = max(pair_sep_px)
            if max_sep > 40.0:
                anchor_i = pair_sep_px.index(max_sep)
                collapsed_any = False
                for idx_c in range(n_p):
                    if idx_c == anchor_i or pair_sep_px[idx_c] >= 18.0:
                        continue
                    el = _ray_ray_dist_mid_njit(
                        o_l[anchor_i, 0], o_l[anchor_i, 1], o_l[anchor_i, 2],
                        d_l[anchor_i, 0], d_l[anchor_i, 1], d_l[anchor_i, 2],
                        o_l[idx_c, 0], o_l[idx_c, 1], o_l[idx_c, 2],
                        d_l[idx_c, 0], d_l[idx_c, 1], d_l[idx_c, 2],
                    )[0]
                    er = _ray_ray_dist_mid_njit(
                        o_r[anchor_i, 0], o_r[anchor_i, 1], o_r[anchor_i, 2],
                        d_r[anchor_i, 0], d_r[anchor_i, 1], d_r[anchor_i, 2],
                        o_r[idx_c, 0], o_r[idx_c, 1], o_r[idx_c, 2],
                        d_r[idx_c, 0], d_r[idx_c, 1], d_r[idx_c, 2],
                    )[0]
                    kp_c = out_poses[pair_cids[idx_c]]
                    if el + 0.04 < er:
                        kp_c[rj, 2] = 0.0
                        collapsed_any = True
                    elif er + 0.04 < el:
                        kp_c[lj, 2] = 0.0
                        collapsed_any = True
                if collapsed_any and n_p == 2:
                    continue

            # Branch A: True N >= 3 Camera Pairwise Majority-Consensus L/R Disambiguation!
            if n_p >= 3:
                has_p_pair = (pl is not None) and (pr is not None)
                plx, ply, plz = (float(pl[0]), float(pl[1]), float(pl[2])) if has_p_pair else (0.0, 0.0, 0.0)
                prx, pry, prz = (float(pr[0]), float(pr[1]), float(pr[2])) if has_p_pair else (0.0, 0.0, 0.0)
                flips = _n_cam_lr_consensus_njit(o_l, d_l, o_r, d_r, cw_arr, has_p_pair, plx, ply, plz, prx, pry, prz)
                for idx_c in range(n_p):
                    if flips[idx_c] != 0:
                        _swap_cam_pair(pair_cids[idx_c], lj, rj)
                        swaps_fixed += 1
                continue

            # Branch B: Fast 2-camera epipolar + temporal disambiguation (identical proven v3.1 logic, @njit speed!)
            i0 = 0 if pair_cids[0] == ref_cid else (1 if pair_cids[1] == ref_cid else 0)
            i1 = 1 - i0
            ref_swapped = False

            if pl is not None and pr is not None:
                plx, ply, plz = float(pl[0]), float(pl[1]), float(pl[2])
                prx, pry, prz = float(pr[0]), float(pr[1]), float(pr[2])
                ref_p_norm = (
                    _ray_pt_dist_njit(o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2], plx, ply, plz)
                    + _ray_pt_dist_njit(o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2], prx, pry, prz)
                )
                ref_p_swap = (
                    _ray_pt_dist_njit(o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2], prx, pry, prz)
                    + _ray_pt_dist_njit(o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2], plx, ply, plz)
                )
                if ref_p_swap + 0.10 < ref_p_norm:
                    sec_p_norm = (
                        _ray_pt_dist_njit(o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2], plx, ply, plz)
                        + _ray_pt_dist_njit(o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2], prx, pry, prz)
                    )
                    e_n = (
                        _ray_ray_dist_mid_njit(o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2],
                                               o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2])[0]
                        + _ray_ray_dist_mid_njit(o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2],
                                                 o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2])[0]
                    )
                    e_s = (
                        _ray_ray_dist_mid_njit(o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2],
                                               o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2])[0]
                        + _ray_ray_dist_mid_njit(o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2],
                                                 o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2])[0]
                    )
                    if sec_p_norm < 0.30 and e_s + 0.08 < e_n:
                        _swap_cam_pair(pair_cids[i0], lj, rj)
                        swaps_fixed += 1
                        ref_swapped = True

            if ref_swapped:
                continue

            dn_l, mnlx, mnly, mnlz, sin_l = _ray_ray_dist_mid_njit(
                o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2],
                o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2],
            )
            dn_r, mnrx, mnry, mnrz, sin_r = _ray_ray_dist_mid_njit(
                o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2],
                o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2],
            )
            if sin_l < 0.20 or sin_r < 0.20:
                continue
            ds_lr, mslx, msly, mslz, _ = _ray_ray_dist_mid_njit(
                o_l[i0, 0], o_l[i0, 1], o_l[i0, 2], d_l[i0, 0], d_l[i0, 1], d_l[i0, 2],
                o_r[i1, 0], o_r[i1, 1], o_r[i1, 2], d_r[i1, 0], d_r[i1, 1], d_r[i1, 2],
            )
            ds_rl, msrx, msry, msrz, _ = _ray_ray_dist_mid_njit(
                o_r[i0, 0], o_r[i0, 1], o_r[i0, 2], d_r[i0, 0], d_r[i0, 1], d_r[i0, 2],
                o_l[i1, 0], o_l[i1, 1], o_l[i1, 2], d_l[i1, 0], d_l[i1, 1], d_l[i1, 2],
            )

            cost_norm = dn_l + dn_r
            cost_swap = ds_lr + ds_rl
            if pl is not None and pr is not None:
                plx, ply, plz = float(pl[0]), float(pl[1]), float(pl[2])
                prx, pry, prz = float(pr[0]), float(pr[1]), float(pr[2])
                if dn_l < 1.0 and dn_r < 1.0:
                    cost_norm += 0.35 * (
                        math.sqrt((mnlx - plx) ** 2 + (mnly - ply) ** 2 + (mnlz - plz) ** 2)
                        + math.sqrt((mnrx - prx) ** 2 + (mnry - pry) ** 2 + (mnrz - prz) ** 2)
                    )
                if ds_lr < 1.0 and ds_rl < 1.0:
                    cost_swap += 0.35 * (
                        math.sqrt((mslx - plx) ** 2 + (msly - ply) ** 2 + (mslz - plz) ** 2)
                        + math.sqrt((msrx - prx) ** 2 + (msry - pry) ** 2 + (msrz - prz) ** 2)
                    )

            if cost_swap + 0.07 < cost_norm and (ds_lr + ds_rl) < 0.26:
                _swap_cam_pair(pair_cids[i1], lj, rj)
                swaps_fixed += 1

        return out_poses, swaps_fixed

    def _solve_single_joint(
        self,
        rays: list[tuple[np.ndarray, np.ndarray, float, CameraObservation, float, float]],
        anchors: list[tuple[np.ndarray, float]],
        prior_world: np.ndarray | None = None,
        parent_world: np.ndarray | None = None,
        bone_len: float | None = None,
        prefer_lower: bool = False,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Solve one 3D joint in world meters from Plucker rays + RANSAC + depth-bleed-gated anchors."""
        n_rays = len(rays)
        n_anc = len(anchors)
        if n_rays == 0 and n_anc == 0:
            return np.zeros(3, dtype=np.float64), 0.0, 999.0, False

        # Case 1: Single ray + no depth anchor (e.g., feet visible ONLY in PS3 Eye while below Kinect FOV!)
        if n_rays == 1 and n_anc == 0:
            o, d, w_r, _, _, _ = rays[0]
            if parent_world is not None and bone_len is not None:
                x = _intersect_ray_bone_sphere(o, d, parent_world, bone_len, prior_world, prefer_lower=prefer_lower)
                return x, float(min(0.78, max(0.42, w_r * 0.85))), 0.0, True
            if prior_world is None or float(np.dot(prior_world, prior_world)) < 0.0025:
                return np.zeros(3, dtype=np.float64), 0.0, 999.0, False
            t = max(0.3, float(np.dot(prior_world - o, d)))
            x = o + t * d
            return x, float(min(0.45, w_r * 0.6)), 0.0, True

        # Ensure scratch capacity for arbitrary camera counts (even >32!)
        if n_rays > self._ray_o_buf.shape[0]:
            self._ray_o_buf = np.empty((n_rays, 3), dtype=np.float64)
            self._ray_d_buf = np.empty((n_rays, 3), dtype=np.float64)
            self._ray_w_buf = np.empty(n_rays, dtype=np.float64)
        if n_anc > self._anc_p_buf.shape[0]:
            self._anc_p_buf = np.empty((n_anc, 3), dtype=np.float64)
            self._anc_w_buf = np.empty(n_anc, dtype=np.float64)

        for k in range(n_rays):
            o, d, w_r, _, _, _ = rays[k]
            self._ray_o_buf[k, 0] = o[0]; self._ray_o_buf[k, 1] = o[1]; self._ray_o_buf[k, 2] = o[2]
            self._ray_d_buf[k, 0] = d[0]; self._ray_d_buf[k, 1] = d[1]; self._ray_d_buf[k, 2] = d[2]
            self._ray_w_buf[k] = w_r
        for m in range(n_anc):
            p3, w_a = anchors[m]
            self._anc_p_buf[m, 0] = p3[0]; self._anc_p_buf[m, 1] = p3[1]; self._anc_p_buf[m, 2] = p3[2]
            self._anc_w_buf[m] = w_a

        has_prior = prior_world is not None and float(prior_world[0] ** 2 + prior_world[1] ** 2 + prior_world[2] ** 2) > 0.0025
        px_pr = float(prior_world[0]) if has_prior else 0.0
        py_pr = float(prior_world[1]) if has_prior else 0.0
        pz_pr = float(prior_world[2]) if has_prior else 0.0

        x0, x1, x2, h_ray, h_anc, _ = _solve_joint_irls_njit(
            self._ray_o_buf, self._ray_d_buf, self._ray_w_buf, n_rays,
            self._anc_p_buf, self._anc_w_buf, n_anc,
            has_prior, px_pr, py_pr, pz_pr,
            self.ray_sigma_m, self.depth_sigma_m, self.depth_2ray_sigma_m,
            self.depth_bleed_gate_m, self.huber_delta_m, self.irls_iters,
        )

        x = np.array([x0, x1, x2], dtype=np.float64)
        err_sum = 0.0
        err_cnt = 0
        inlier_conf_sum = 0.0
        for k in range(n_rays):
            hk = float(h_ray[k])
            if hk > 0.25:
                _, _, w_r, obs, u, v = rays[k]
                uv_p, z_c = obs.extrinsics.project_world(x, obs.intrinsics)
                if z_c > 0.15:
                    err_sum += math.hypot(float(uv_p[0]) - u, float(uv_p[1]) - v)
                    err_cnt += 1
                    inlier_conf_sum += w_r * hk
        for m in range(n_anc):
            hm = float(h_anc[m])
            if hm > 0.25:
                inlier_conf_sum += 0.65 * anchors[m][1] * hm

        mean_err_px = (err_sum / err_cnt) if err_cnt > 0 else 0.0
        fused_conf = float(1.0 - math.exp(-1.35 * inlier_conf_sum))
        return x, fused_conf, mean_err_px, True

    def _refine_with_depth_only_views(
        self,
        joints_w: np.ndarray,
        confs: np.ndarray,
        valid: np.ndarray,
        n_depth: np.ndarray,
        depth_only_obs: list[CameraObservation],
    ) -> None:
        """Refine fused 3D joints against `DEPTH_ONLY` cameras (surface pull + free-space occlusion check)."""
        for obs in depth_only_obs:
            if obs.depth_m is None:
                continue
            d_intr = obs.depth_intrinsics if obs.depth_intrinsics is not None else obs.intrinsics
            h, w = obs.depth_m.shape[:2]
            sx = float(w) / float(d_intr.width)
            sy = float(h) / float(d_intr.height)
            _refine_depth_only_njit(
                joints_w,
                confs,
                valid,
                n_depth,
                obs.depth_m,
                obs.extrinsics.R_world_to_cam,
                obs.extrinsics._Rt,
                obs.extrinsics.t_world_to_cam,
                float(d_intr.fx),
                float(d_intr.fy),
                float(d_intr.cx),
                float(d_intr.cy),
                sx,
                sy,
                self.apply_joint_radius_offset,
                bool(obs.depth_is_kinect_ir),
                _JOINT_RADIUS_ARR,
                self.depth_only_pull_m,
            )

    def fuse(
        self,
        observations: dict[str, CameraObservation],
        poses_2d: dict[str, np.ndarray],
        prior_joints_world: np.ndarray | None = None,
        cam_weights: dict[str, float] | None = None,
        bone_lengths: dict[int, float] | None = None,
        depth_clean_mask: dict[str, bool] | None = None,
    ) -> MultiViewJointSolution:
        """Fuse per-camera 2D COCO-17 poses `(17, 3)` (`[u, v, conf]`) + all clean metric depth streams into 3D World."""
        ray_obs_list: list[tuple[str, CameraObservation]] = [
            (cid, obs) for cid, obs in observations.items()
            if obs.modality != CameraModality.DEPTH and cid in poses_2d
        ]
        M = len(ray_obs_list)
        if M == 0:
            return MultiViewJointSolution(
                joints_world=np.zeros((17, 3), dtype=np.float32),
                confidence=np.zeros(17, dtype=np.float32),
                n_rays_used=np.zeros(17, dtype=np.int32),
                n_depth_used=np.zeros(17, dtype=np.int32),
                reproj_err_px=np.full(17, 999.0, dtype=np.float32),
                valid_mask=np.zeros(17, dtype=bool),
                swaps_fixed=0,
            )

        self._ensure_cam_capacity(M)
        cam_orig = self._cam_orig[:M]
        cam_ray_d = self._cam_ray_d[:M]
        cam_xy_n = self._cam_xy_n[:M]
        cam_kpts = self._cam_kpts[:M]
        cam_w = self._cam_w[:M]
        cam_anc_p = self._cam_anc_p[:M]
        cam_anc_ok = self._cam_anc_ok[:M]
        cam_R = self._cam_R[:M]
        cam_Rt = self._cam_Rt[:M]
        cam_t = self._cam_t[:M]
        cam_intr = self._cam_intr[:M]
        cam_has_dist = self._cam_has_dist[:M]

        # 1) Pack all active cameras into pre-allocated contiguous scratch buffers (0 heap allocations!)
        ref_m = -1
        first_active_m = -1
        for m, (cid, obs) in enumerate(ray_obs_list):
            intr = obs.intrinsics
            ext = obs.extrinsics
            cam_orig[m] = ext._center_world
            cam_kpts[m] = poses_2d[cid][:17]
            cw_m = 1.0 if cam_weights is None else float(cam_weights.get(cid, 1.0))
            cam_w[m] = cw_m
            if cw_m > 0.25:
                if first_active_m < 0:
                    first_active_m = m
                if ref_m < 0 and obs.modality == CameraModality.RGBD:
                    ref_m = m
            cam_R[m] = ext.R_world_to_cam
            cam_Rt[m] = ext._Rt
            cam_t[m] = ext.t_world_to_cam
            cam_intr[m, 0] = intr.fx
            cam_intr[m, 1] = intr.fy
            cam_intr[m, 2] = intr.cx
            cam_intr[m, 3] = intr.cy
            cam_intr[m, 4:9] = intr.dist_coeffs[:5]
            cam_has_dist[m] = intr._has_dist
            cam_anc_ok[m] = False
        if ref_m < 0:
            ref_m = first_active_m if first_active_m >= 0 else 0

        # 2) Batch-unproject ALL M cameras in ONE single `@njit` call!
        _unproject_all_cams_njit(M, cam_kpts, cam_intr, cam_has_dist, cam_Rt, cam_xy_n, cam_ray_d)

        has_pr_all = prior_joints_world is not None
        pr_arr = self._prior_buf
        if has_pr_all:
            pr_arr[:] = prior_joints_world[:17]  # type: ignore[index]

        # 3) Single-call compiled 6-pair L/R disambiguation + bidirectional collapse guard!
        swaps_fixed = 0
        if self.enable_lr_disambiguation and M >= 2:
            swaps_fixed = int(
                _disambiguate_all_pairs_njit(
                    M,
                    ref_m,
                    _BILATERAL_PAIRS_ARR,
                    cam_orig,
                    cam_ray_d,
                    cam_xy_n,
                    cam_kpts,
                    cam_w,
                    has_pr_all,
                    pr_arr,
                    self.min_2d_conf,
                    self.min_foot_conf,
                )
            )

        # 4) Sample clean RGB-D metric anchors into pre-allocated buffers (0 heap allocations!)
        patch_buf = self._depth_patch_buf
        for m, (cid, obs) in enumerate(ray_obs_list):
            if (
                obs.modality == CameraModality.RGBD
                and obs.depth_m is not None
                and (depth_clean_mask is None or depth_clean_mask.get(cid, True))
            ):
                intr = obs.intrinsics
                _sample_rgbd_cam_anchors_into_njit(
                    obs.depth_m,
                    cam_kpts[m],
                    cam_xy_n[m],
                    cam_Rt[m],
                    cam_t[m],
                    int(obs.dcol),
                    bool(obs.flip_depth_x),
                    bool(obs.depth_is_kinect_ir),
                    float(intr.width),
                    float(intr.height),
                    self.apply_joint_radius_offset,
                    _JOINT_RADIUS_ARR,
                    self.min_2d_conf,
                    self.min_foot_conf,
                    self.torso_z_band_m,
                    cam_anc_p[m],
                    cam_anc_ok[m],
                    patch_buf,
                )

        if has_pr_all:
            _drop_crossed_limb_anchors_njit(M, cam_anc_p, cam_anc_ok, pr_arr)

        if bone_lengths is not None:
            bl_arr = self._bl_buf
            bl_arr[:] = _DEFAULT_BONE_LENS_ARR
            for j_k, b_v in bone_lengths.items():
                ji = int(j_k)
                if 0 <= ji < 17:
                    bl_arr[ji] = float(b_v)
        else:
            bl_arr = _DEFAULT_BONE_LENS_ARR

        # 5) Solve ALL 17 joints in ONE single compiled `@njit` call!
        joints_w, confs, n_rays, n_depth, reproj_px, valid = _fuse_all_joints_njit(
            _SOLVE_ORDER_ARR,
            _PARENT_IDX_ARR,
            bl_arr,
            cam_orig,
            cam_ray_d,
            cam_kpts,
            cam_w,
            cam_anc_p,
            cam_anc_ok,
            cam_R,
            cam_t,
            cam_intr,
            cam_has_dist,
            has_pr_all,
            pr_arr,
            self.min_2d_conf,
            self.min_foot_conf,
            self.ray_sigma_m,
            self.depth_sigma_m,
            self.depth_2ray_sigma_m,
            self.depth_bleed_gate_m,
            self.huber_delta_m,
            self.irls_iters,
        )

        depth_only_obs = [
            obs for cid, obs in observations.items()
            if obs.modality == CameraModality.DEPTH
            and obs.depth_m is not None
            and (depth_clean_mask is None or depth_clean_mask.get(cid, True))
        ]
        if depth_only_obs:
            self._refine_with_depth_only_views(joints_w, confs, valid, n_depth, depth_only_obs)

        return MultiViewJointSolution(
            joints_world=joints_w.astype(np.float32),
            confidence=confs,
            n_rays_used=n_rays,
            n_depth_used=n_depth,
            reproj_err_px=reproj_px,
            valid_mask=valid,
            swaps_fixed=swaps_fixed,
        )
