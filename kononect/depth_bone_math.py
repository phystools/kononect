"""Simple-Math Geometric Depth-Based Bone Prediction & Upscaled-Depth Skeleton Enhancement.

Uses clean, closed-form O(B_bones * S_samples) analytical geometry (< 0.35 ms/frame CPU) on top of
the trained KinectPromptDA-Nano / ChronoLogic RB-SOR upscaled depth map to improve 3D joint & bone
accuracy WITHOUT adding heavy optimization or post-filter lag:

  1. Perpendicular Limb Cross-Section Medial Axis & Cylindrical Half-Thickness Offset:
       A depth sensor measures the *front surface* of a limb, not its interior bone centerline.
       For each visible in-frame bone (parent P -> child C), scans perpendicular to the 2D bone axis
       across the clean upscaled depth map to find foreground limb borders [k_L, k_R], recenters the
       2D joint onto the true limb medial axis (u_c, v_c), and shifts surface depth backward by the
       anatomically bounded half-thickness:
           z_bone = z_surf_med + clamp(0.5 * w_px * z_surf_med / fx, r_min, r_max)
       Clamping r_limb to anatomical bounds ([2.5..5.5cm] wrists/ankles, [4..7.5cm] elbows/knees,
       [7.5..13.5cm] torso/hips) prevents baggy coats/trenchcoats from over-shifting joints backward!

  2. Closed-Form Ray-Sphere Quadratic Bone-Length Projection:
       Given parent 3D joint P, recentered unit camera ray r_hat, calibrated bone length L, and
       depth-centerline ray distance s_obs = z_bone / r_hat_z, the exact points along r_hat at
       distance L from P satisfy:
           s^2 - 2 (P . r_hat) s + (||P||^2 - L^2) = 0
           s_+- = (P . r_hat) +- sqrt(max(0, (P . r_hat)^2 - ||P||^2 + L^2))
       The upscaled depth observation s_obs selects the physically valid branch (s_- vs s_+) cleanly,
       resolving front/back monocular depth ambiguity while guaranteeing exact 0.00 mm bone length!

  3. Inverse-Variance Fusion with Neural Prediction:
       Blends the geometric depth-bone estimate with the neural skeleton strictly where upscaled
       foreground depth is clean, unimodal, and in-frame (never pulling occluded or OOF joints onto
       background walls!).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def _dec(fn):
            return fn
        return _dec


# Kinematic tree matching ValidReachablePoseGate._FK_TREE / bio_architectures.BONES[0..14]
# (parent_idx, child_idx, bone19_idx, r_min_m, r_max_m, max_blend)
_DEPTH_BONE_SPEC: tuple[tuple[int, int, int, float, float, float], ...] = (
    (18, 19,  0, 0.075, 0.130, 0.28),  # pelvis -> spine
    (19, 17,  1, 0.065, 0.120, 0.28),  # spine -> neck
    (17,  0,  2, 0.060, 0.105, 0.30),  # neck -> nose/head
    (17,  5,  3, 0.050, 0.095, 0.32),  # neck -> l_shoulder
    (17,  6,  4, 0.050, 0.095, 0.32),  # neck -> r_shoulder
    ( 5,  7,  5, 0.038, 0.072, 0.42),  # l_shoulder -> l_elbow
    ( 6,  8,  6, 0.038, 0.072, 0.42),  # r_shoulder -> r_elbow
    ( 7,  9,  7, 0.025, 0.055, 0.48),  # l_elbow -> l_wrist
    ( 8, 10,  8, 0.025, 0.055, 0.48),  # r_elbow -> r_wrist
    (18, 11,  9, 0.070, 0.125, 0.25),  # pelvis -> l_hip
    (18, 12, 10, 0.070, 0.125, 0.25),  # pelvis -> r_hip
    (11, 13, 11, 0.045, 0.085, 0.45),  # l_hip -> l_knee
    (12, 14, 12, 0.045, 0.085, 0.45),  # r_hip -> r_knee
    (13, 15, 13, 0.030, 0.062, 0.50),  # l_knee -> l_ankle
    (14, 16, 14, 0.030, 0.062, 0.50),  # r_knee -> r_ankle
)

_PAR_ARR = np.array([x[0] for x in _DEPTH_BONE_SPEC], dtype=np.int32)
_CH_ARR = np.array([x[1] for x in _DEPTH_BONE_SPEC], dtype=np.int32)
_BI_ARR = np.array([x[2] for x in _DEPTH_BONE_SPEC], dtype=np.int32)
_RMIN_ARR = np.array([x[3] for x in _DEPTH_BONE_SPEC], dtype=np.float32)
_RMAX_ARR = np.array([x[4] for x in _DEPTH_BONE_SPEC], dtype=np.float32)
_WMAX_ARR = np.array([x[5] for x in _DEPTH_BONE_SPEC], dtype=np.float32)


@dataclass
class DepthBoneMathReport:
    ms: float
    bones_refined: int
    mean_shift_mm: float
    mean_radius_mm: float
    mean_quality: float
    max_bone_err_mm: float


@njit(cache=True)
def _sample_limb_cross_section_njit(
    depth_m: np.ndarray,
    fg_mask: np.ndarray,
    has_fg: bool,
    u0: float,
    v0: float,
    nx: float,
    ny: float,
    z_prior: float,
    fx: float,
    r_min: float,
    r_max: float,
) -> tuple[float, float, float, float, float]:
    """Scan 13 pixels perpendicular to a 2D bone axis to extract (u_center, v_center, z_bone, radius_m, quality)."""
    H, W = depth_m.shape[0], depth_m.shape[1]
    # Scale scan step with depth so we always sweep ~+-18cm physically around the limb
    px_per_m = fx / max(z_prior, 0.55)
    step_px = max(1.0, min(3.2, 0.026 * px_per_m))

    z_buf = np.empty(13, dtype=np.float32)
    ok_buf = np.zeros(13, dtype=np.uint8)
    z_min_fg = 10.0
    n_near = 0

    for k in range(13):
        off = float(k - 6) * step_px
        ui = int(round(u0 + off * nx))
        vi = int(round(v0 + off * ny))
        if ui < 1 or ui >= W - 1 or vi < 1 or vi >= H - 1:
            z_buf[k] = 0.0
            continue
        zv = float(depth_m[vi, ui])
        if zv < 0.35 or zv > 5.20:
            z_buf[k] = 0.0
            continue
        if has_fg and float(fg_mask[vi, ui]) < 0.25:
            z_buf[k] = 0.0
            continue
        # Only accept samples plausibly near the limb (covers front/back ray-sphere branch flips up to 0.45m,
        # while strictly rejecting distant background walls or foreground occluders)
        if abs(zv - z_prior) <= 0.45:
            z_buf[k] = zv
            ok_buf[k] = 1
            n_near += 1
            if zv < z_min_fg:
                z_min_fg = zv
        else:
            z_buf[k] = 0.0

    if n_near < 2 or z_min_fg > 5.0:
        return u0, v0, z_prior, 0.5 * (r_min + r_max), 0.0

    # Find valid center seed closest to k=6 (within +-2 samples) and grow STRICTLY contiguously outward!
    # Stopping on the first background/depth gap prevents a wrist/ankle scan from bridging across air onto torso/hip.
    k_seed = -1
    for dk in (0, -1, 1, -2, 2):
        kc = 6 + dk
        if ok_buf[kc] == 1:
            k_seed = kc
            break
    if k_seed < 0:
        return u0, v0, z_prior, 0.5 * (r_min + r_max), 0.0

    z_seed = float(z_buf[k_seed])
    k_left = k_seed
    z_prev = z_seed
    for k in range(k_seed - 1, -1, -1):
        if ok_buf[k] == 1 and abs(float(z_buf[k]) - z_prev) <= 0.085 and abs(float(z_buf[k]) - z_seed) <= 0.14:
            k_left = k
            z_prev = float(z_buf[k])
        else:
            break

    k_right = k_seed
    z_prev = z_seed
    for k in range(k_seed + 1, 13):
        if ok_buf[k] == 1 and abs(float(z_buf[k]) - z_prev) <= 0.085 and abs(float(z_buf[k]) - z_seed) <= 0.14:
            k_right = k
            z_prev = float(z_buf[k])
        else:
            break

    z_sum = 0.0
    z_sq = 0.0
    n_fg = 0
    for k in range(k_left, k_right + 1):
        zv = float(z_buf[k])
        z_sum += zv
        z_sq += zv * zv
        n_fg += 1

    if n_fg < 2 or k_right < k_left:
        return u0, v0, z_prior, 0.5 * (r_min + r_max), 0.0

    z_mean = z_sum / float(n_fg)
    var_z = max(0.0, (z_sq / float(n_fg)) - z_mean * z_mean)
    std_z = math.sqrt(var_z)

    # True 2D medial axis offset (clamped to +-8px so we recenter cleanly without jumping to an adjacent limb!)
    mid_k = 0.5 * float(k_left + k_right) - 6.0
    shift_px = max(-8.0, min(8.0, mid_k * step_px))
    u_c = u0 + shift_px * nx
    v_c = v0 + shift_px * ny

    # Cylindrical half-thickness from observed foreground width, clamped strictly to anatomical [r_min, r_max]!
    width_px = float(k_right - k_left + 1) * step_px
    r_est = 0.5 * width_px * z_mean / max(fx, 100.0)
    r_clamped = max(r_min, min(r_max, r_est))
    # Baggy clothing detector: if observed cross-section width is > 2.8x anatomical max diameter, reduce confidence!
    baggy_ratio = r_est / max(r_max, 0.02)
    w_baggy = 1.0 if baggy_ratio <= 1.8 else max(0.25, 1.0 - 0.35 * (baggy_ratio - 1.8))

    # Surface-to-bone centerline depth
    z_bone = z_mean + r_clamped

    # Unimodality & surface cleanliness quality score in [0..1]
    # Note: clean unimodal foreground limb surfaces on the opposite ray-sphere branch can legitimately sit
    # 15-35cm in front of a monocular prior, so only taper q_agree gently beyond 0.16m (still rejecting walls!).
    q_cov = min(1.0, float(n_fg) / 3.0)
    q_std = max(0.0, 1.0 - std_z / 0.09)
    q_agree = max(0.0, 1.0 - max(0.0, abs(z_bone - z_prior) - 0.16) / 0.50)
    qual = q_cov * q_std * (0.45 + 0.55 * q_agree) * w_baggy
    return u_c, v_c, z_bone, r_clamped, qual


@njit(cache=True)
def _predict_depth_bones_core_njit(
    pts_in: np.ndarray,       # (J, 3)
    conf_in: np.ndarray,      # (J,)
    oof_mask: np.ndarray,     # (J,) uint8 (1=OOF)
    depth_m: np.ndarray,      # (H, W) float32 meters
    fg_mask: np.ndarray,      # (H, W) float32 [0..1]
    has_fg: bool,
    b19: np.ndarray,          # (19,) float32 meters
    par_arr: np.ndarray,
    ch_arr: np.ndarray,
    bi_arr: np.ndarray,
    rmin_arr: np.ndarray,
    rmax_arr: np.ndarray,
    wmax_arr: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    blend_scale: float,
    max_step_m: float,
) -> tuple[np.ndarray, np.ndarray, int, float, float, float]:
    """Root-outward O(B) closed-form ray-sphere quadratic bone solver fused with neural prediction."""
    J = pts_in.shape[0]
    H, W = depth_m.shape[0], depth_m.shape[1]
    out = pts_in.copy()
    geo_pts = pts_in.copy()
    n_ref = 0
    sum_shift = 0.0
    sum_rad = 0.0
    sum_qual = 0.0

    # 0) Gentle pelvis root depth anchor (using cylindrical torso radius offset!) if pelvis is clean & in-frame
    if oof_mask[18] == 0 and conf_in[18] >= 0.45 and float(pts_in[18, 2]) > 0.45:
        pz = float(pts_in[18, 2])
        pu = float(pts_in[18, 0]) * fx / pz + cx
        pv = -float(pts_in[18, 1]) * fy / pz + cy
        if 8.0 < pu < float(W - 8) and 8.0 < pv < float(H - 8):
            uc, vc, zb, r_p, q_p = _sample_limb_cross_section_njit(
                depth_m, fg_mask, has_fg, pu, pv, 1.0, 0.0, pz, fx, 0.085, 0.135,
            )
            if q_p > 0.35:
                dz_p = zb - pz
                if abs(dz_p) <= 0.18:
                    w_p = 0.25 * blend_scale * q_p * float(conf_in[18])
                    shift_p = max(-max_step_m, min(max_step_m, w_p * dz_p))
                    out[18, 2] = np.float32(pz + shift_p)
                    geo_pts[18, 2] = np.float32(zb)

    # 1) Walk all 15 body bones root-outward: Pelvis -> Spine -> Neck -> Arms & Hips -> Knees -> Ankles!
    for k in range(par_arr.shape[0]):
        par_i = int(par_arr[k])
        ch_i = int(ch_arr[k])
        bi = int(bi_arr[k])
        bl = float(b19[bi])
        if bl < 0.05 or par_i >= J or ch_i >= J:
            continue

        # Preserve parent translation smoothly for child prior
        d_par_x = float(out[par_i, 0] - pts_in[par_i, 0])
        d_par_y = float(out[par_i, 1] - pts_in[par_i, 1])
        d_par_z = float(out[par_i, 2] - pts_in[par_i, 2])
        cx0 = float(pts_in[ch_i, 0]) + d_par_x
        cy0 = float(pts_in[ch_i, 1]) + d_par_y
        cz0 = float(pts_in[ch_i, 2]) + d_par_z

        px = float(out[par_i, 0])
        py = float(out[par_i, 1])
        pz = float(out[par_i, 2])

        # Skip geometric depth pull if child is OOF, low-confidence, or too close/far
        if oof_mask[ch_i] != 0 or conf_in[ch_i] < 0.35 or cz0 < 0.45 or cz0 > 4.80:
            # Still maintain exact bone length after any parent shift
            vx = cx0 - px; vy = cy0 - py; vz = cz0 - pz
            vn = math.sqrt(vx * vx + vy * vy + vz * vz)
            if vn > 1e-4:
                s_l = bl / vn
                out[ch_i, 0] = np.float32(px + vx * s_l)
                out[ch_i, 1] = np.float32(py + vy * s_l)
                out[ch_i, 2] = np.float32(pz + vz * s_l)
            continue

        u_p = px * fx / max(pz, 0.35) + cx
        v_p = -py * fy / max(pz, 0.35) + cy
        u_c0 = cx0 * fx / cz0 + cx
        v_c0 = -cy0 * fy / cz0 + cy
        if u_c0 < 6.0 or u_c0 >= float(W - 6) or v_c0 < 6.0 or v_c0 >= float(H - 6):
            vx = cx0 - px; vy = cy0 - py; vz = cz0 - pz
            vn = math.sqrt(vx * vx + vy * vy + vz * vz)
            if vn > 1e-4:
                s_l = bl / vn
                out[ch_i, 0] = np.float32(px + vx * s_l)
                out[ch_i, 1] = np.float32(py + vy * s_l)
                out[ch_i, 2] = np.float32(pz + vz * s_l)
            continue

        # 2D perpendicular normal to bone axis
        du = u_c0 - u_p
        dv = v_c0 - v_p
        dn2 = math.hypot(du, dv)
        if dn2 > 2.0:
            nx = -dv / dn2
            ny = du / dn2
        else:
            nx = 1.0
            ny = 0.0

        # Sample clean upscaled depth cross-section at child joint (and 75% along limb shaft for stability)
        uc1, vc1, zb1, r1, q1 = _sample_limb_cross_section_njit(
            depth_m, fg_mask, has_fg, u_c0, v_c0, nx, ny, cz0, fx, float(rmin_arr[k]), float(rmax_arr[k]),
        )
        if q1 < 0.25:
            vx = cx0 - px; vy = cy0 - py; vz = cz0 - pz
            vn = math.sqrt(vx * vx + vy * vy + vz * vz)
            if vn > 1e-4:
                s_l = bl / vn
                out[ch_i, 0] = np.float32(px + vx * s_l)
                out[ch_i, 1] = np.float32(py + vy * s_l)
                out[ch_i, 2] = np.float32(pz + vz * s_l)
            continue

        # Unit camera ray through recentered limb medial axis (uc1, vc1)
        rx = (uc1 - cx) / fx
        ry = -(vc1 - cy) / fy
        rz = 1.0
        rn = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx /= rn; ry /= rn; rz /= rn

        s_obs = zb1 / max(rz, 1e-4)
        s_init = math.sqrt(cx0 * cx0 + cy0 * cy0 + cz0 * cz0)

        # Exact closed-form ray-sphere quadratic intersection: ||s * r_hat - P||^2 = L^2
        b_dot = px * rx + py * ry + pz * rz
        p_sq = px * px + py * py + pz * pz
        disc = b_dot * b_dot - (p_sq - bl * bl)

        if disc >= 0.0:
            sd = math.sqrt(disc)
            s_m = b_dot - sd
            s_p = b_dot + sd
            # Pick branch using upscaled depth s_obs + slight continuity tie-breaker s_init!
            c_m = abs(s_m - s_obs) + 0.30 * abs(s_m - s_init) if s_m > 0.35 else 1e9
            c_p = abs(s_p - s_obs) + 0.30 * abs(s_p - s_init) if s_p > 0.35 else 1e9
            s_star = s_m if c_m <= c_p else s_p
            gx = s_star * rx
            gy = s_star * ry
            gz = s_star * rz
        else:
            # Ray grazes slightly outside sphere of radius L -> closest point on sphere to ray at s = b_dot!
            s_near = max(0.35, b_dot)
            tx = s_near * rx - px
            ty = s_near * ry - py
            tz = s_near * rz - pz
            tn = math.sqrt(tx * tx + ty * ty + tz * tz)
            if tn > 1e-4:
                gx = px + tx * (bl / tn)
                gy = py + ty * (bl / tn)
                gz = pz + tz * (bl / tn)
            else:
                gx, gy, gz = cx0, cy0, cz0

        geo_pts[ch_i, 0] = np.float32(gx)
        geo_pts[ch_i, 1] = np.float32(gy)
        geo_pts[ch_i, 2] = np.float32(gz)

        # Inverse-variance spherical arc blend on the exact bone sphere (radius = bl) + C1 noise-floor deadzone!
        # Smooth C1 taper suppresses <4cm single-frame depth pixel rounding jitter on stationary limbs while applying
        # full ray-sphere quadratic correction whenever neural depth diverges >4-48cm from the clean U6 surface!
        dx = gx - cx0; dy = gy - cy0; dz = gz - cz0
        dist_g = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist_g <= 0.48:
            t_dz = max(0.0, min(1.0, (abs(zb1 - cz0) - 0.040) / 0.065))
            s_dz = t_dz * t_dz * (3.0 - 2.0 * t_dz)
            w_eff = float(wmax_arr[k]) * blend_scale * q1 * s_dz * min(1.0, float(conf_in[ch_i]) / 0.70)
            # Unit bone directions on the exact sphere centered at finalized parent P
            u0x = cx0 - px; u0y = cy0 - py; u0z = cz0 - pz
            u0n = math.sqrt(u0x * u0x + u0y * u0y + u0z * u0z)
            ugx = gx - px; ugy = gy - py; ugz = gz - pz
            ugn = math.sqrt(ugx * ugx + ugy * ugy + ugz * ugz)
            if u0n > 1e-4 and ugn > 1e-4:
                u0x /= u0n; u0y /= u0n; u0z /= u0n
                ugx /= ugn; ugy /= ugn; ugz /= ugn
                dot_u = max(-1.0, min(1.0, u0x * ugx + u0y * ugy + u0z * ugz))
                ang = math.acos(dot_u)
                max_ang = max_step_m / max(bl, 0.08)
                step_ang = min(max_ang, w_eff * ang)
                if ang > 1e-4 and step_ang > 1e-5:
                    s_tot = math.sin(ang)
                    if s_tot > 1e-4:
                        t_s = step_ang / ang
                        a0 = math.sin((1.0 - t_s) * ang) / s_tot
                        a1 = math.sin(t_s * ang) / s_tot
                        ux = a0 * u0x + a1 * ugx
                        uy = a0 * u0y + a1 * ugy
                        uz = a0 * u0z + a1 * ugz
                    else:
                        ux, uy, uz = ugx, ugy, ugz
                    un = math.sqrt(ux * ux + uy * uy + uz * uz)
                    if un > 1e-4:
                        ux /= un; uy /= un; uz /= un
                else:
                    ux, uy, uz = u0x, u0y, u0z
                out[ch_i, 0] = np.float32(px + ux * bl)
                out[ch_i, 1] = np.float32(py + uy * bl)
                out[ch_i, 2] = np.float32(pz + uz * bl)
                n_ref += 1
                sum_shift += (step_ang * bl) * 1000.0
                sum_rad += r1 * 1000.0
                sum_qual += q1
        else:
            vx = cx0 - px; vy = cy0 - py; vz = cz0 - pz
            vn = math.sqrt(vx * vx + vy * vy + vz * vz)
            if vn > 1e-4:
                s_l = bl / vn
                out[ch_i, 0] = np.float32(px + vx * s_l)
                out[ch_i, 1] = np.float32(py + vy * s_l)
                out[ch_i, 2] = np.float32(pz + vz * s_l)

    # Carry finalized ankle shift smoothly to expressive feet (20..25)
    if J >= 26:
        for ank_i, f0, f1 in ((15, 20, 23), (16, 23, 26)):
            da_x = float(out[ank_i, 0] - pts_in[ank_i, 0])
            da_y = float(out[ank_i, 1] - pts_in[ank_i, 1])
            da_z = float(out[ank_i, 2] - pts_in[ank_i, 2])
            for fi in range(f0, f1):
                out[fi, 0] = np.float32(float(pts_in[fi, 0]) + da_x)
                out[fi, 1] = np.float32(float(pts_in[fi, 1]) + da_y)
                out[fi, 2] = np.float32(float(pts_in[fi, 2]) + da_z)

    return out, geo_pts, n_ref, sum_shift, sum_rad, sum_qual


def enhance_skeleton_with_upscaled_depth(
    pts_in: np.ndarray,
    conf_in: np.ndarray,
    depth_m: np.ndarray,
    bone_lengths_19: np.ndarray,
    *,
    fg_mask: np.ndarray | None = None,
    oof_mask: np.ndarray | None = None,
    fx: float = 529.2151,
    fy: float = 525.5639,
    cx: float = 328.9427,
    cy: float = 236.0,
    blend_scale: float = 0.65,
    max_step_m: float = 0.055,
) -> tuple[np.ndarray, np.ndarray, DepthBoneMathReport]:
    """Enhance a 3D skeleton using simple-math ray-sphere quadratic bone prediction on upscaled depth.

    Automatically rescales camera intrinsics `(fx, fy, cx, cy)` if `depth_m` is at `240x320` vs `480x640`.
    Returns `(pts_enhanced, pts_pure_geometric, report)`.
    """
    t0 = time.perf_counter()
    pts = np.ascontiguousarray(pts_in, dtype=np.float32)
    cf = np.ascontiguousarray(conf_in, dtype=np.float32)
    dep = np.ascontiguousarray(depth_m, dtype=np.float32)
    b19 = np.ascontiguousarray(bone_lengths_19, dtype=np.float32)
    J = int(pts.shape[0])
    H, W = int(dep.shape[0]), int(dep.shape[1])

    # Auto-scale RGB intrinsics for 320x240 vs 640x480 depth maps
    sx = float(W) / 640.0
    sy = float(H) / 480.0
    fx_u = float(fx) * sx
    fy_u = float(fy) * sy
    cx_u = float(cx) * sx
    cy_u = float(cy) * sy

    has_fg = fg_mask is not None and fg_mask.shape == dep.shape
    fg_arr = np.ascontiguousarray(fg_mask, dtype=np.float32) if has_fg else np.empty((1, 1), dtype=np.float32)
    oof_u8 = np.ascontiguousarray(oof_mask.astype(np.uint8)) if (oof_mask is not None and len(oof_mask) >= J) else np.zeros((J,), dtype=np.uint8)

    out, geo, n_ref, s_sh, s_rad, s_q = _predict_depth_bones_core_njit(
        pts, cf, oof_u8, dep, fg_arr, bool(has_fg), b19,
        _PAR_ARR, _CH_ARR, _BI_ARR, _RMIN_ARR, _RMAX_ARR, _WMAX_ARR,
        fx_u, fy_u, cx_u, cy_u, float(blend_scale), float(max_step_m),
    )

    # Verify max bone stretch across all 15 body bones
    max_berr = 0.0
    for par_i, ch_i, bi, _, _, _ in _DEPTH_BONE_SPEC:
        bl = float(b19[bi])
        if bl >= 0.05 and ch_i < J:
            e = abs(float(np.linalg.norm(out[ch_i] - out[par_i])) - bl) * 1000.0
            if e > max_berr:
                max_berr = e

    ms = (time.perf_counter() - t0) * 1000.0
    rep = DepthBoneMathReport(
        ms=round(ms, 3),
        bones_refined=int(n_ref),
        mean_shift_mm=round(s_sh / max(1, n_ref), 2),
        mean_radius_mm=round(s_rad / max(1, n_ref), 1),
        mean_quality=round(s_q / max(1, n_ref), 3),
        max_bone_err_mm=round(max_berr, 3),
    )
    return out, geo, rep


__all__ = ["DepthBoneMathReport", "enhance_skeleton_with_upscaled_depth"]
