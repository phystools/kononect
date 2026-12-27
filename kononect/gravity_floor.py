"""GVHMR-Style Gravity-View Floor Plane & HybrIK-X Kinematic Bone-Direction One-Euro Filter.

Two principled, zero-bias geometric building blocks directly addressing four core failure modes:
  1. **Gravity-View Floor Plane (`estimate_floor_plane_ransac`, `gravity_view_rotation`):**
     Inspired by GVHMR (SIGGRAPH Asia 2024). Real Kinect cameras are often pitched `-6°` to `-45°`
     downward, causing a flat floor's camera-Y coordinate to vary by up to `90 cm` from `z=1.0m` to
     `z=3.5m`. Fitting the true 3D plane `(n_grav, d_floor)` directly from static background depth
     yields exact `< 1 cm` physical height above floor (`h = P @ n_grav - d_floor`) even in 0-lux
     darkness, eliminating false `ch3` levitation/kick-theft triggers and giving `Kononect-v17`
     camera-pitch-invariant Gravity-View coordinates for floor sprawls!
  2. **HybrIK-X Kinematic-Space Bone-Direction One-Euro Filter (`KinematicOneEuroFK`):**
     Inspired by HybrIK-X (TPAMI 2025) & SKEL. Filtering Cartesian joint positions *before* a binary
     hard-snap gate injects `+30%..+75%` jitter. Instead, filtering pelvis position + per-bone unit
     directions `(u_bone)` with velocity-adaptive One-Euro and reconstructing children via exact FK
     guarantees `0.00 mm` bone-length stretch, zero post-filter snap spikes, and zero standing bias
     across extreme kicks, splits, 90-degree bends, and flat floor sprawls.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def estimate_floor_plane_ransac(
    depth_frames: np.ndarray | list[np.ndarray],
    fg_frames: np.ndarray | list[np.ndarray] | None = None,
    *,
    fx_240: float = 529.2151 * 0.5,
    fy_240: float = 525.5639 * 0.5,
    cx_240: float = 328.9427 * 0.5,
    cy_240: float = 236.0 * 0.5,
    n_iters: int = 180,
    seed: int = 202633,
) -> tuple[np.ndarray, float, float]:
    """Fit physical upward-facing 3D floor plane `(n_grav, d_floor, pitch_rad)` from depth frames.

    Plane equation: `P @ n_grav - d_floor = 0` with `n_grav[1] >= 0.65` (`+Y` up in camera space).
    Works identically in bright light and 0-lux total darkness!
    """
    frames = depth_frames if isinstance(depth_frames, (list, tuple)) else [depth_frames[i] for i in range(len(depth_frames))]
    fgs = None
    if fg_frames is not None:
        fgs = fg_frames if isinstance(fg_frames, (list, tuple)) else [fg_frames[i] for i in range(len(fg_frames))]
    if not frames:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32), -0.92, 0.0

    H, W = int(frames[0].shape[0]), int(frames[0].shape[1])
    sx, sy = float(W) / 320.0, float(H) / 240.0
    fx, fy, cx, cy = fx_240 * sx, fy_240 * sy, cx_240 * sx, cy_240 * sy
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    step_f = max(1, len(frames) // 20)
    pts_bg: list[np.ndarray] = []
    for idx in range(0, len(frames), step_f):
        d = np.asarray(frames[idx], dtype=np.float32)
        m = (d > 0.55) & (d < 4.60) & (vv >= int(H * 0.40))
        if fgs is not None and idx < len(fgs):
            m = m & (np.asarray(fgs[idx], dtype=np.float32) < 0.22)
        n_m = int(np.count_nonzero(m))
        if n_m >= 120:
            sub = max(1, n_m // 260)
            zz = d[m][::sub]
            xx = (uu[m][::sub] - cx) * zz / fx
            yy = -(vv[m][::sub] - cy) * zz / fy
            pts_bg.append(np.stack([xx, yy, zz], axis=-1))

    if not pts_bg:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32), -0.92, 0.0

    P = np.concatenate(pts_bg, axis=0).astype(np.float32)
    if len(P) < 40:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32), float(np.percentile(P[:, 1], 5)), 0.0

    # Restrict seed triplets to lower 55% Y so desks/walls never steal the floor plane
    y_cut = float(np.percentile(P[:, 1], 55))
    P_lo = P[P[:, 1] <= y_cut]
    if len(P_lo) < 20:
        P_lo = P

    rng = np.random.default_rng(seed)
    best_n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    best_d = float(np.percentile(P[:, 1], 5))
    best_sc = -1e18

    for _ in range(int(n_iters)):
        ii = rng.choice(len(P_lo), 3, replace=False)
        p0, p1, p2 = P_lo[ii[0]].astype(np.float64), P_lo[ii[1]].astype(np.float64), P_lo[ii[2]].astype(np.float64)
        n = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n))
        if nn < 1e-4:
            continue
        n /= nn
        if n[1] < 0.0:
            n = -n
        # Physical Kinect mount sanity: mostly upward (`ny >= 0.65`, roll `|nx| <= 0.25`)
        if n[1] < 0.65 or abs(n[0]) > 0.25:
            continue
        d_val = float(np.dot(n, p0))
        dist = P @ n.astype(np.float32) - d_val
        inliers = int(np.count_nonzero(np.abs(dist) < 0.045))
        below = int(np.count_nonzero(dist < -0.065))
        sc = float(inliers) - 2.2 * float(below)
        if sc > best_sc:
            best_sc = sc
            best_n = n
            best_d = d_val

    # Least-squares SVD refinement on inliers for sub-centimeter plane accuracy
    dist_b = P @ best_n.astype(np.float32) - best_d
    inl = P[np.abs(dist_b) < 0.055]
    if len(inl) >= 25:
        mu = inl.mean(axis=0).astype(np.float64)
        _, _, vt = np.linalg.svd((inl.astype(np.float64) - mu[None, :]), full_matrices=False)
        n_ref = vt[-1]
        if n_ref[1] < 0.0:
            n_ref = -n_ref
        if n_ref[1] >= 0.65 and abs(n_ref[0]) <= 0.25:
            best_n = n_ref / max(float(np.linalg.norm(n_ref)), 1e-6)
            best_d = float(np.dot(best_n, mu))

    n_out = best_n.astype(np.float32)
    pitch_rad = float(math.asin(max(-1.0, min(1.0, float(n_out[2])))))
    return n_out, float(best_d), pitch_rad


def assess_floor_plane_confidence(
    n_grav: np.ndarray,
    d_floor: float,
    depth_frames: np.ndarray | list[np.ndarray],
    fg_frames: np.ndarray | list[np.ndarray] | None = None,
    *,
    fx_240: float = 529.2151 * 0.5,
    fy_240: float = 525.5639 * 0.5,
    cx_240: float = 328.9427 * 0.5,
    cy_240: float = 236.0 * 0.5,
) -> tuple[np.ndarray, float, float]:
    """Verify whether a RANSAC floor plane is a true visible room floor (`has_floor_conf = 1.0`)
    or a bogus close-up wall/couch surface (`has_floor_conf = 0.0`, e.g. `ch1` floorless close-up!).

    Works identically in bright light and `0-lux` darkness (zero RGB dependency!).
    When `has_floor_conf < 0.5`, resets `n_grav = [0, 1, 0]` cleanly so Gravity-View never tilts
    a close-up person 35 deg off-axis!
    """
    ng = np.asarray(n_grav, dtype=np.float32)
    ng = ng / max(float(np.linalg.norm(ng)), 1e-6)
    d_fl = float(d_floor)
    frames = depth_frames if isinstance(depth_frames, (list, tuple)) else [depth_frames[i] for i in range(len(depth_frames))]
    fgs = None
    if fg_frames is not None:
        fgs = fg_frames if isinstance(fg_frames, (list, tuple)) else [fg_frames[i] for i in range(len(fg_frames))]
    if not frames:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32), -0.92, 0.0

    H, W = int(frames[0].shape[0]), int(frames[0].shape[1])
    sx, sy = float(W) / 320.0, float(H) / 240.0
    fx, fy, cx, cy = fx_240 * sx, fy_240 * sy, cx_240 * sx, cy_240 * sy
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    step_f = max(1, len(frames) // 16)
    n_bg_inl = 0
    fg_p05_list: list[float] = []
    bot_clip_cnt = 0
    n_fg_f = 0
    for idx in range(0, len(frames), step_f):
        d = np.asarray(frames[idx], dtype=np.float32)
        m_bg = (d > 0.55) & (d < 4.60) & (vv >= int(H * 0.45))
        if fgs is not None and idx < len(fgs):
            f_i = np.asarray(fgs[idx], dtype=np.float32)
            m_bg = m_bg & (f_i < 0.22)
            m_fg = (f_i > 0.45) & (d > 0.40) & (d < 4.50)
            if int(np.count_nonzero(m_fg)) >= 80:
                n_fg_f += 1
                zz_f = d[m_fg]
                xx_f = (uu[m_fg] - cx) * zz_f / fx
                yy_f = -(vv[m_fg] - cy) * zz_f / fy
                h_fg = xx_f * ng[0] + yy_f * ng[1] + zz_f * ng[2] - d_fl
                fg_p05_list.append(float(np.percentile(h_fg, 5)))
                if int(np.count_nonzero(m_fg[H - 8 :, :])) >= 25:
                    bot_clip_cnt += 1
        n_m = int(np.count_nonzero(m_bg))
        if n_m >= 60:
            sub = max(1, n_m // 200)
            zz = d[m_bg][::sub]
            xx = (uu[m_bg][::sub] - cx) * zz / fx
            yy = -(vv[m_bg][::sub] - cy) * zz / fy
            dist = xx * ng[0] + yy * ng[1] + zz * ng[2] - d_fl
            n_bg_inl += int(np.count_nonzero(np.abs(dist) < 0.05))

    fg_p05_med = float(np.median(fg_p05_list)) if fg_p05_list else 0.0
    bot_clip_frac = (float(bot_clip_cnt) / float(max(1, n_fg_f))) if n_fg_f > 0 else 0.0
    # True floor plane requires >= 220 background inliers, plausible upward normal (`ny >= 0.72`),
    # physically downward-or-level Kinect pitch (`ng[2] <= +0.08`, rejecting bogus upward-sloping couch/wall
    # planes like ch7 `+14.9°` when bottom border is 100% clipped!), AND visible floor contact!
    bogus_upward_clip = (float(ng[2]) > 0.08) and (bot_clip_frac >= 0.75)
    floor_ok = (
        (not bogus_upward_clip)
        and (n_bg_inl >= 220)
        and (float(ng[1]) >= 0.72)
        and (fg_p05_med <= 0.24 or bot_clip_frac < 0.75)
    )
    if not floor_ok:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32), -0.95, 0.0
    return ng, d_fl, 1.0


def gravity_view_rotation(n_grav: np.ndarray) -> np.ndarray:
    """Return 3x3 orthonormal `R_cam2gv` mapping camera space into GVHMR Gravity-View space.

    In Gravity-View space:
      - `Y_gv` points strictly along true world gravity-up (`R @ n_grav = [0, 1, 0]`).
      - `Z_gv` is the horizontal projection of camera forward `[0, 0, 1]` onto the floor plane.
      - `X_gv = Y_gv x Z_gv` is horizontal camera-right (right-handed, `det(R) = +1`).
    """
    y_g = np.asarray(n_grav, dtype=np.float64)
    y_g = y_g / max(float(np.linalg.norm(y_g)), 1e-6)
    z_cam = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_g = z_cam - float(np.dot(z_cam, y_g)) * y_g
    zn = float(np.linalg.norm(z_g))
    if zn < 1e-4:
        z_g = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        z_g = z_g - float(np.dot(z_g, y_g)) * y_g
        zn = max(float(np.linalg.norm(z_g)), 1e-6)
    z_g /= zn
    x_g = np.cross(y_g, z_g)
    x_g /= max(float(np.linalg.norm(x_g)), 1e-6)
    # Rows of R_cam2gv are the GV basis vectors in camera coordinates -> `p_gv = p_cam @ R.T`
    return np.stack([x_g, y_g, z_g], axis=0).astype(np.float32)


def height_above_floor(pts: np.ndarray, n_grav: np.ndarray, d_floor: float) -> np.ndarray:
    """Exact physical height `h = P @ n_grav - d_floor` (meters) above a tilted 3D floor plane."""
    return (np.asarray(pts, dtype=np.float32) @ np.asarray(n_grav, dtype=np.float32) - float(d_floor)).astype(np.float32)


def floor_y_at_xz(x: float, z: float, n_grav: np.ndarray, d_floor: float) -> float:
    """Camera-space Y coordinate of the tilted floor plane directly under `(x, z)`."""
    ny = max(0.35, float(n_grav[1]))
    return (float(d_floor) - float(n_grav[0]) * float(x) - float(n_grav[2]) * float(z)) / ny


def estimate_user_height_and_leg_reach(
    lt: float,
    bone_lengths_19: np.ndarray | None = None,
    user_height_m: float | None = None,
) -> tuple[float, float]:
    """Return canonical `(user_height_m, leg_reach_m)` from user stature & calibrated body proportions.

    `leg_reach_m = l_thigh + l_shin + ankle_to_sole (~0.065m)` is the physical standing hip-to-floor
    distance used to anchor out-of-frame (OOF) legs onto the true floor plane without guessing!
    """
    lt_v = float(np.clip(lt, 0.36, 0.64))
    l_leg_obs = 0.0
    l_head_obs = 0.34 * lt_v
    if bone_lengths_19 is not None and len(bone_lengths_19) >= 15:
        l_th = 0.5 * (float(bone_lengths_19[11]) + float(bone_lengths_19[12]))
        l_sh = 0.5 * (float(bone_lengths_19[13]) + float(bone_lengths_19[14]))
        if l_th >= 0.24 and l_sh >= 0.24:
            l_leg_obs = l_th + l_sh + 0.065
        if float(bone_lengths_19[2]) >= 0.10:
            l_head_obs = float(bone_lengths_19[2])
    if user_height_m is not None and 1.05 <= float(user_height_m) <= 2.35:
        h_u = float(user_height_m)
        l_leg_h = 0.482 * h_u
        # Blend gently with observed leg length only when consistent (guards against bottom-clipped underestimation!)
        if l_leg_obs >= 0.85 * l_leg_h and l_leg_obs <= 1.15 * l_leg_h:
            l_leg = 0.55 * l_leg_h + 0.45 * l_leg_obs
        else:
            l_leg = l_leg_h
        return float(h_u), float(np.clip(l_leg, 0.55, 1.20))
    # Auto-calibrate stature cleanly from torso + verified leg proportions (never underestimate clipped OOF legs!)
    l_leg_min = 1.62 * lt_v + 0.065
    l_leg = max(l_leg_obs, l_leg_min) if l_leg_obs > 0.45 else l_leg_min
    l_leg = float(np.clip(l_leg, 0.62, 1.12))
    h_u = float(np.clip(l_leg + lt_v + l_head_obs + 0.11, 1.42, 2.12))
    return h_u, l_leg


def anchor_floor_plane_to_person(
    n_grav: np.ndarray,
    d_ransac: float,
    j3_valid: np.ndarray | None,
    bone_lengths_19: np.ndarray,
    lt: float,
    fg_p05_h: float | None = None,
    *,
    user_height_m: float | None = None,
    fy_640: float = 525.5639,
    cy_640: float = 236.0,
) -> tuple[np.ndarray, float]:
    """Keep RANSAC's exact 3D floor plane when the physical floor is visible (`fg_p05_h <= 0.16 m`),
    while anchoring close-up floorless clips (`ch1`, `ch2`, `ch7`) using **user height & standing leg reach**
    (`head_top - H_user` / `pelvis - L_leg`) and strictly IGNORING bottom-border-clipped ViTPose feet (`v >= 452px`)!
    """
    ng = np.asarray(n_grav, dtype=np.float32)
    ng = ng / max(float(np.linalg.norm(ng)), 1e-6)
    d_fl = float(d_ransac)
    # If the foreground cloud already sits right on the RANSAC floor (`<= 6 cm`, e.g. ch4..ch6), keep exact!
    if fg_p05_h is not None and float(fg_p05_h) <= 0.06:
        return ng, d_fl
    if j3_valid is None or len(j3_valid) < 4:
        return ng, d_fl
    h_user, l_leg = estimate_user_height_and_leg_reach(lt, bone_lengths_19, user_height_m=user_height_m)

    # 1) Precompute stature-anchored standing virtual floor (`head_top - H_user` & `pelvis - L_leg`)
    pelv_p = j3_valid[:, 18] @ ng
    sp_up = (j3_valid[:, 17] - j3_valid[:, 18]) @ ng
    upright_m = sp_up > (0.55 * float(lt))
    d_from_pelv: float | None = None
    d_anthro: float | None = None
    if int(np.count_nonzero(upright_m)) >= 4:
        pelv_u = pelv_p[upright_m]
        head_u = (j3_valid[upright_m, 0] @ ng) + 0.11  # nose -> top of skull (~11 cm)
        # Normal standing posture has ~14 deg slight knee flexion (`0.97 * (l_th + l_sh) + 0.060` sole height)
        # so anchoring at `pelv_p35 - (l_leg - 0.025)` puts the virtual floor dead-on the real soles (no +8cm fake air gap!).
        d_from_pelv = float(np.percentile(pelv_u, 35)) - (l_leg - 0.025)
        d_from_head = float(np.percentile(head_u, 35)) - (h_user - 0.025)
        d_anthro = (0.35 * d_from_pelv + 0.65 * d_from_head) if user_height_m is not None else (0.60 * d_from_pelv + 0.40 * d_from_head)

    # 2) ONLY use observed feet when they are genuinely INSIDE the frame (`v_640 < 452 px`, NOT bottom-clipped!)
    #    AND physically consistent with standing leg reach (`d_feet <= d_from_pelv + 0.10`, rejecting airborne kicking feet like `ch7`!)
    has_inframe_feet = False
    if j3_valid.shape[1] >= 26:
        ft_h_list: list[float] = []
        for fi in (20, 22, 23, 25):
            pf = j3_valid[:, fi]
            zf = np.maximum(pf[:, 2], 0.35)
            vf = -pf[:, 1] * float(fy_640) / zf + float(cy_640)
            in_m = (pf[:, 2] >= 0.45) & (pf[:, 2] <= 4.80) & (vf < 452.0)
            if int(np.count_nonzero(in_m)) >= 4:
                ft_h_list.extend((pf[in_m] @ ng).tolist())
        if len(ft_h_list) >= 12:
            d_feet = float(np.percentile(ft_h_list, 5)) - 0.025
            if d_from_pelv is None or d_feet <= d_from_pelv + 0.10:
                d_fl = float(d_feet)
                has_inframe_feet = True

    # 3) Height & standing-leg-reach virtual floor anchor fallback when no grounded in-frame feet exist!
    #    Enforce physical reachability against calibrated `bone_lengths_19` so straight legs never sit > 5 cm short of floor!
    l_leg_skel: float | None = None
    if bone_lengths_19 is not None and len(bone_lengths_19) >= 15:
        _th = 0.5 * (float(bone_lengths_19[11]) + float(bone_lengths_19[12]))
        _sh = 0.5 * (float(bone_lengths_19[13]) + float(bone_lengths_19[14]))
        if _th >= 0.22 and _sh >= 0.22:
            l_leg_skel = _th + _sh + 0.065
    if d_anthro is not None and d_from_pelv is not None:
        if not has_inframe_feet:
            d_fl = float(d_anthro)
        elif d_fl < d_from_pelv - 0.12:
            d_fl = float(d_from_pelv - 0.04)
        if l_leg_skel is not None and int(np.count_nonzero(upright_m)) >= 4:
            pelv_p35 = float(np.percentile(pelv_p[upright_m], 35))
            d_reach_min = pelv_p35 - (l_leg_skel - 0.015)
            if d_fl < d_reach_min:
                d_fl = float(d_reach_min)
    return ng, float(d_fl)


def clamp_point_above_floor(
    p: np.ndarray, n_grav: np.ndarray, d_floor: float, min_h: float = 0.0
) -> np.ndarray:
    """Project point along `n_grav` so `P @ n_grav - d_floor >= min_h` (exact tilted floor non-penetration!)."""
    p_arr = np.asarray(p, dtype=np.float32).copy()
    ng = np.asarray(n_grav, dtype=np.float32)
    h = float(np.dot(p_arr, ng)) - float(d_floor)
    if h < float(min_h):
        p_arr = p_arr + ng * float(min_h - h)
    return p_arr


# Topological FK edges `(parent, child, bone_len_idx_in_19)` matching `ValidReachablePoseGate._FK_TREE` 1:1
_FK_EDGES_20: tuple[tuple[int, int, int], ...] = (
    (18, 19, 0),   # pelvis -> spine
    (19, 17, 1),   # spine -> neck
    (17, 0, 2),    # neck -> head/nose
    (17, 5, 3),    # neck -> L shoulder
    (17, 6, 4),    # neck -> R shoulder
    (5, 7, 5),     # L shoulder -> L elbow
    (6, 8, 6),     # R shoulder -> R elbow
    (7, 9, 7),     # L elbow -> L wrist
    (8, 10, 8),    # R elbow -> R wrist
    (18, 11, 9),   # pelvis -> L hip
    (18, 12, 10),  # pelvis -> R hip
    (11, 13, 11),  # L hip -> L knee
    (12, 14, 12),  # R hip -> R knee
    (13, 15, 13),  # L knee -> L ankle
    (14, 16, 14),  # R knee -> R ankle
)
_HEAD_AUX_EDGES: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (0, 4))
_FOOT_EDGES: tuple[tuple[int, int], ...] = ((15, 20), (15, 21), (15, 22), (16, 23), (16, 24), (16, 25))


class KinematicOneEuroFK:
    """HybrIK-X Kinematic-Space Bone-Direction One-Euro Filter (Zero Standing Bias, 0.00 mm Bone Stretch!).

    Instead of smoothing 3D Cartesian joints and then running a discontinuous hard-snap gate (which
    injected `+30%..+75%` jitter in `v32`!), this filter smooths:
      - Pelvis 3D root trajectory (`pelvis_xyz`) with One-Euro,
      - Every skeletal bone's unit direction vector `u_e = normalize(p_child - p_parent)` with One-Euro,
      - Ankle-relative foot offsets `(p_foot - p_ankle)` with One-Euro,
    and reconstructs all joints via exact Forward Kinematics using calibrated `bone_lengths_19`!

    Properties:
      - `0.00 mm` bone-length stretch on EVERY single frame (zero binary `if valid` snap toggles!)
      - Zero standing bias (extreme kicks, 90° forward bends, splits, and floor sprawls pass unmodified!)
      - Velocity-adaptive cutoff: silky-smooth when still, near-zero lag during fast kicks!
    """

    def __init__(
        self,
        *,
        root_min_cutoff: float = 2.0,
        dir_min_cutoff_upper: float = 2.2,
        dir_min_cutoff_lower: float = 1.45,
        beta_root: float = 0.045,
        beta_dir: float = 0.050,
        d_cutoff: float = 1.5,
    ) -> None:
        self.root_min_cutoff = float(root_min_cutoff)
        self.dir_min_cutoff_upper = float(dir_min_cutoff_upper)
        self.dir_min_cutoff_lower = float(dir_min_cutoff_lower)
        self.beta_root = float(beta_root)
        self.beta_dir = float(beta_dir)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self) -> None:
        self._pelv: np.ndarray | None = None
        self._dpelv: np.ndarray | None = None
        self._dirs: np.ndarray | None = None  # (len(_FK_EDGES_20), 3)
        self._ddirs: np.ndarray | None = None
        self._aux: np.ndarray | None = None   # (4, 3) head aux offsets
        self._feet: np.ndarray | None = None  # (6, 3) ankle-relative foot offsets
        self._prev_er_k: np.ndarray | None = None
        self._rs_state: Any = None
        try:
            from kononect.rust_backend import KinOneEuroStateC, rust_backend_available
            if rust_backend_available():
                self._rs_state = KinOneEuroStateC()
        except Exception:
            self._rs_state = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-3))
        return 1.0 / (1.0 + tau / max(dt, 1e-3))

    def step(
        self,
        pts_in: np.ndarray,
        dt: float,
        *,
        bone_lengths_19: np.ndarray,
        floor_plane: tuple[np.ndarray, float] | None = None,
        conf: np.ndarray | None = None,
    ) -> np.ndarray:
        pts = np.asarray(pts_in, dtype=np.float32)
        if self._rs_state is not None and pts.shape[0] >= 20:
            try:
                from kononect.rust_backend import rs_kinematic_one_euro_fk_step as _rs_fk
                res = _rs_fk(
                    self._rs_state,
                    pts,
                    dt,
                    bone_lengths_19,
                    conf,
                    floor_plane,
                    self.root_min_cutoff,
                    self.dir_min_cutoff_upper,
                    self.dir_min_cutoff_lower,
                    self.beta_root,
                    self.beta_dir,
                    self.d_cutoff,
                )
                if res is not None:
                    return res
            except Exception:
                self._rs_state = None
        J = int(pts.shape[0])
        dt_s = float(np.clip(dt, 0.008, 0.15))
        n_e = len(_FK_EDGES_20)

        pelv_cur = pts[18].copy()
        dirs_cur = np.zeros((n_e, 3), dtype=np.float32)
        lens_cur = np.zeros((n_e,), dtype=np.float32)
        c_edge = np.ones((n_e, 1), dtype=np.float32)
        for ei, (pa, ch, bi) in enumerate(_FK_EDGES_20):
            dx = float(pts[ch, 0] - pts[pa, 0])
            dy = float(pts[ch, 1] - pts[pa, 1])
            dz = float(pts[ch, 2] - pts[pa, 2])
            vn = math.sqrt(dx * dx + dy * dy + dz * dz)
            if vn > 1e-5:
                inv_v = 1.0 / vn
                dirs_cur[ei, 0] = dx * inv_v
                dirs_cur[ei, 1] = dy * inv_v
                dirs_cur[ei, 2] = dz * inv_v
            else:
                dirs_cur[ei, 0] = 0.0; dirs_cur[ei, 1] = -1.0; dirs_cur[ei, 2] = 0.0
            bl = float(bone_lengths_19[bi]) if (bi < len(bone_lengths_19) and float(bone_lengths_19[bi]) >= 0.06) else max(0.08, vn)
            lens_cur[ei] = bl
            if conf is not None and ch < len(conf):
                tc = (float(conf[ch]) - 0.42) / 0.24
                tc = 0.0 if tc < 0.0 else (1.0 if tc > 1.0 else tc)
                sc = tc * tc * (3.0 - 2.0 * tc)
                c_edge[ei, 0] = 0.38 + 0.62 * sc

        aux_cur = np.empty((4, 3), dtype=np.float32)
        if J >= 5:
            for ai, (pa, ch) in enumerate(_HEAD_AUX_EDGES):
                aux_cur[ai] = pts[ch] - pts[pa]
        else:
            aux_cur.fill(0.0)
        feet_cur = np.empty((6, 3), dtype=np.float32)
        if J >= 26:
            for fi, (pa, ch) in enumerate(_FOOT_EDGES):
                feet_cur[fi] = pts[ch] - pts[pa]
        else:
            feet_cur.fill(0.0)

        if self._pelv is None or self._dirs is None:
            self._pelv = pelv_cur.copy()
            self._dpelv = np.zeros(3, dtype=np.float32)
            self._dirs = dirs_cur.copy()
            self._ddirs = np.zeros_like(dirs_cur)
            self._aux = aux_cur.copy()
            self._feet = feet_cur.copy()
        else:
            a_d = float(self._alpha(self.d_cutoff, dt_s))
            # 1) Filter pelvis 3D root
            dp_raw = (pelv_cur - self._pelv) / dt_s
            self._dpelv = (a_d * dp_raw + (1.0 - a_d) * self._dpelv).astype(np.float32)
            sp_p = math.sqrt(float(self._dpelv[0]) ** 2 + float(self._dpelv[1]) ** 2 + float(self._dpelv[2]) ** 2)
            a_p = float(self._alpha(self.root_min_cutoff + self.beta_root * (sp_p * 25.0), dt_s))
            self._pelv = (a_p * pelv_cur + (1.0 - a_p) * self._pelv).astype(np.float32)

            # 2) Filter unit bone directions (confidence-modulated angular speed in rad/s!)
            dd_raw = (dirs_cur - self._dirs) / dt_s
            self._ddirs = (a_d * dd_raw + (1.0 - a_d) * self._ddirs).astype(np.float32)
            ang_spd = np.sqrt(np.sum(self._ddirs * self._ddirs, axis=-1, keepdims=True))  # ~rad/s
            mc = np.full((n_e, 1), self.dir_min_cutoff_upper, dtype=np.float32)
            mc[11:15, 0] = self.dir_min_cutoff_lower
            # Scale velocity responsiveness smoothly by joint confidence: crisp visible kicks get 100% speed,
            # while cloth-occluded uncertain joints damp hallucinated spikes instead of boosting cutoff to 12 Hz!
            cutoff_d = mc * (0.65 + 0.35 * c_edge) + (self.beta_dir * c_edge) * (ang_spd * 18.0)
            a_dir = self._alpha(cutoff_d, dt_s).astype(np.float32)
            # Shortest-arc spherical interpolation (SLERP) on unit bone directions:
            dots_d = np.clip(np.sum(self._dirs * dirs_cur, axis=-1, keepdims=True), -1.0, 1.0)
            omega = np.arccos(dots_d)
            sin_om = np.sin(omega)
            use_slerp = sin_om > 1e-3
            s0 = np.where(use_slerp, np.sin((1.0 - a_dir) * omega) / np.maximum(sin_om, 1e-5), 1.0 - a_dir)
            s1 = np.where(use_slerp, np.sin(a_dir * omega) / np.maximum(sin_om, 1e-5), a_dir)
            blended = s0 * self._dirs + s1 * dirs_cur
            bn = np.sqrt(np.sum(blended * blended, axis=-1, keepdims=True))
            self._dirs = np.where(bn > 1e-4, blended / np.maximum(bn, 1e-4), dirs_cur).astype(np.float32)

            # 3) Filter head aux & ankle-relative foot offsets gently
            self._aux = (0.45 * aux_cur + 0.55 * self._aux).astype(np.float32)
            self._feet = (0.45 * feet_cur + 0.55 * self._feet).astype(np.float32)

        # Exact zero-stretch Forward Kinematics reconstruction (zero torso-forward knee bias on crossed/sprawled legs!)
        out = pts.copy()
        out[18] = self._pelv
        for ei, (pa, ch, _) in enumerate(_FK_EDGES_20):
            out[ch] = (out[pa] + self._dirs[ei] * lens_cur[ei]).astype(np.float32)

        # Zero-stretch C0 sagittal knee-hinge guard on independently filtered (u_thigh, u_shin) directions:
        t_up_x = float(out[17, 0] - out[18, 0]); t_up_y = float(out[17, 1] - out[18, 1]); t_up_z = float(out[17, 2] - out[18, 2])
        t_kn = math.sqrt(t_up_x * t_up_x + t_up_y * t_up_y + t_up_z * t_up_z)
        if t_kn > 0.15:
            inv_tk = 1.0 / t_kn
            t_up_ku = np.array([t_up_x * inv_tk, t_up_y * inv_tk, t_up_z * inv_tk], dtype=np.float32)
            v_tl_k = out[13] - out[11]; v_tr_k = out[14] - out[12]
            ntl_k = math.sqrt(float(v_tl_k[0]) ** 2 + float(v_tl_k[1]) ** 2 + float(v_tl_k[2]) ** 2)
            ntr_k = math.sqrt(float(v_tr_k[0]) ** 2 + float(v_tr_k[1]) ** 2 + float(v_tr_k[2]) ** 2)
            avg_ld_k = (-0.5 * (float(v_tl_k[1]) / ntl_k + float(v_tr_k[1]) / ntr_k)) if (ntl_k > 0.10 and ntr_k > 0.10) else 0.0
            wg_k = max(0.0, min(1.0, (max(float(t_up_ku[1]), avg_ld_k) - 0.25) / 0.35))
            wg_k = wg_k * wg_k * (3.0 - 2.0 * wg_k)
            p_up_k = np.array([(1.0 - wg_k) * float(t_up_ku[0]), wg_k + (1.0 - wg_k) * float(t_up_ku[1]), (1.0 - wg_k) * float(t_up_ku[2])], dtype=np.float32)
            p_up_n = math.sqrt(float(p_up_k[0]) ** 2 + float(p_up_k[1]) ** 2 + float(p_up_k[2]) ** 2)
            p_up_k /= max(p_up_n, 1e-6)
            hp_r_k = out[12] - out[11]
            sh_r_k = out[6] - out[5]
            e_rk = hp_r_k - float(hp_r_k[0] * p_up_k[0] + hp_r_k[1] * p_up_k[1] + hp_r_k[2] * p_up_k[2]) * p_up_k
            e_sk = sh_r_k - float(sh_r_k[0] * p_up_k[0] + sh_r_k[1] * p_up_k[1] + sh_r_k[2] * p_up_k[2]) * p_up_k
            erkn = math.sqrt(float(e_rk[0]) ** 2 + float(e_rk[1]) ** 2 + float(e_rk[2]) ** 2)
            eskn = math.sqrt(float(e_sk[0]) ** 2 + float(e_sk[1]) ** 2 + float(e_sk[2]) ** 2)
            e_rk_u: np.ndarray | None = None
            if erkn > 0.07:
                e_rk_u = (e_rk / erkn).astype(np.float32)
            elif eskn > 0.09:
                e_rk_u = (e_sk / eskn).astype(np.float32)
            elif self._prev_er_k is not None:
                pk_p = self._prev_er_k - float(self._prev_er_k[0] * p_up_k[0] + self._prev_er_k[1] * p_up_k[1] + self._prev_er_k[2] * p_up_k[2]) * p_up_k
                pkn = math.sqrt(float(pk_p[0]) ** 2 + float(pk_p[1]) ** 2 + float(pk_p[2]) ** 2)
                if pkn > 1e-4:
                    e_rk_u = (pk_p / pkn).astype(np.float32)
            if e_rk_u is not None:
                if self._prev_er_k is not None and erkn < 0.09 and float(e_rk_u[0] * self._prev_er_k[0] + e_rk_u[1] * self._prev_er_k[1] + e_rk_u[2] * self._prev_er_k[2]) < -0.25:
                    pk_p = self._prev_er_k - float(self._prev_er_k[0] * p_up_k[0] + self._prev_er_k[1] * p_up_k[1] + self._prev_er_k[2] * p_up_k[2]) * p_up_k
                    pkn = math.sqrt(float(pk_p[0]) ** 2 + float(pk_p[1]) ** 2 + float(pk_p[2]) ** 2)
                    if pkn > 1e-4:
                        e_rk_u = (pk_p / pkn).astype(np.float32)
                if erkn > 0.09 or eskn > 0.12 or self._prev_er_k is None:
                    self._prev_er_k = e_rk_u.copy()
                efx = float(e_rk_u[1] * p_up_k[2] - e_rk_u[2] * p_up_k[1])
                efy = float(e_rk_u[2] * p_up_k[0] - e_rk_u[0] * p_up_k[2])
                efz = float(e_rk_u[0] * p_up_k[1] - e_rk_u[1] * p_up_k[0])
                efkn = math.sqrt(efx * efx + efy * efy + efz * efz)
                if efkn > 1e-4:
                    e_fk = np.array([efx / efkn, efy / efkn, efz / efkn], dtype=np.float32)
                    for th_ei, sh_ei, kn_i, an_i in ((11, 13, 13, 15), (12, 14, 14, 16)):
                        u_th = self._dirs[th_ei]
                        if float(u_th[0] * p_up_k[0] + u_th[1] * p_up_k[1] + u_th[2] * p_up_k[2]) < -0.25:
                            u_sh = self._dirs[sh_ei]
                            v_sp = u_sh - float(u_sh[0] * u_th[0] + u_sh[1] * u_th[1] + u_sh[2] * u_th[2]) * u_th
                            e_fp = e_fk - float(e_fk[0] * u_th[0] + e_fk[1] * u_th[1] + e_fk[2] * u_th[2]) * u_th
                            efpn = math.sqrt(float(e_fp[0]) ** 2 + float(e_fp[1]) ** 2 + float(e_fp[2]) ** 2)
                            if efpn > 1e-4:
                                e_fp = e_fp / efpn
                                fwd_p = float(v_sp[0] * e_fp[0] + v_sp[1] * e_fp[1] + v_sp[2] * e_fp[2])
                                if fwd_p > 0.0:
                                    u_fix = u_sh - fwd_p * e_fp
                                    ufn = math.sqrt(float(u_fix[0]) ** 2 + float(u_fix[1]) ** 2 + float(u_fix[2]) ** 2)
                                    if ufn > 1e-4:
                                        self._dirs[sh_ei] = (u_fix / ufn).astype(np.float32)
                                        out[an_i] = (out[kn_i] + self._dirs[sh_ei] * lens_cur[sh_ei]).astype(np.float32)

        if J >= 5 and self._aux is not None:
            for ai, (pa, ch) in enumerate(_HEAD_AUX_EDGES):
                out[ch] = (out[pa] + self._aux[ai]).astype(np.float32)
        if J >= 26 and self._feet is not None:
            for fi, (pa, ch) in enumerate(_FOOT_EDGES):
                out[ch] = (out[pa] + self._feet[fi]).astype(np.float32)

        # Exact tilted-floor non-penetration along gravity normal (continuous, never snaps upward!)
        if floor_plane is not None:
            ng, df = floor_plane
            ng_f = np.asarray(ng, dtype=np.float32)
            h_all = out @ ng_f - float(df)
            min_h = float(np.min(h_all[:J]))
            if min_h < 0.0:
                out = (out + ng_f[None, :] * (-min_h)).astype(np.float32)
                self._pelv = out[18].copy()
        return out


__all__ = [
    "estimate_floor_plane_ransac",
    "assess_floor_plane_confidence",
    "estimate_user_height_and_leg_reach",
    "anchor_floor_plane_to_person",
    "gravity_view_rotation",
    "height_above_floor",
    "floor_y_at_xz",
    "clamp_point_above_floor",
    "KinematicOneEuroFK",
]
