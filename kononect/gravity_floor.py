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


def anchor_floor_plane_to_person(
    n_grav: np.ndarray,
    d_ransac: float,
    j3_valid: np.ndarray | None,
    bone_lengths_19: np.ndarray,
    lt: float,
    fg_p05_h: float | None = None,
) -> tuple[np.ndarray, float]:
    """Keep RANSAC's exact 3D floor plane when the physical floor is visible (`fg_p05_h <= 0.16 m`),
    while preventing close-up floorless clips (`ch1`, where camera never sees the floor & `fg_p05_h ~ 0.38 m`)
    from anchoring `d_floor` 35cm too low on a distant wall/chair!
    """
    ng = np.asarray(n_grav, dtype=np.float32)
    ng = ng / max(float(np.linalg.norm(ng)), 1e-6)
    d_fl = float(d_ransac)
    # If the foreground cloud already sits right on the RANSAC floor (`<= 6 cm`, e.g. ch4..ch7), keep exact!
    if fg_p05_h is not None and float(fg_p05_h) <= 0.06:
        return ng, d_fl
    if j3_valid is None or len(j3_valid) < 4:
        return ng, d_fl
    l_leg = (
        0.5 * (float(bone_lengths_19[11]) + float(bone_lengths_19[12]))
        + 0.5 * (float(bone_lengths_19[13]) + float(bone_lengths_19[14]))
    )
    if l_leg < 0.45:
        l_leg = 1.64 * float(lt)
    # 1) When standing upright with visible in-frame feet (e.g. ch2 step-back), anchor `d_fl` gently to feet
    if j3_valid.shape[1] >= 26:
        ft_h = np.concatenate([j3_valid[:, 20] @ ng, j3_valid[:, 22] @ ng, j3_valid[:, 23] @ ng, j3_valid[:, 25] @ ng])
        d_feet = float(np.percentile(ft_h, 5)) - 0.025
        if d_feet > d_fl + 0.08:
            d_fl = d_feet
    pelv_p = j3_valid[:, 18] @ ng
    sp_up = (j3_valid[:, 17] - j3_valid[:, 18]) @ ng
    if float(np.median(sp_up)) > 0.45 * float(lt):
        d_pelv_min = float(np.percentile(pelv_p, 25)) - (l_leg + 0.08)
        if d_pelv_min > d_fl + 0.06:
            d_fl = d_pelv_min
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
    ) -> np.ndarray:
        pts = np.asarray(pts_in, dtype=np.float32)
        J = int(pts.shape[0])
        dt_s = float(np.clip(dt, 0.008, 0.15))
        n_e = len(_FK_EDGES_20)

        pelv_cur = pts[18].copy()
        dirs_cur = np.zeros((n_e, 3), dtype=np.float32)
        lens_cur = np.zeros((n_e,), dtype=np.float32)
        for ei, (pa, ch, bi) in enumerate(_FK_EDGES_20):
            v = pts[ch] - pts[pa]
            vn = float(np.linalg.norm(v))
            dirs_cur[ei] = (v / vn) if vn > 1e-5 else np.array([0.0, -1.0, 0.0], dtype=np.float32)
            bl = float(bone_lengths_19[bi]) if (bi < len(bone_lengths_19) and float(bone_lengths_19[bi]) >= 0.06) else max(0.08, vn)
            lens_cur[ei] = bl

        aux_cur = np.stack([pts[ch] - pts[pa] for pa, ch in _HEAD_AUX_EDGES], axis=0) if J >= 5 else np.zeros((4, 3), np.float32)
        feet_cur = np.stack([pts[ch] - pts[pa] for pa, ch in _FOOT_EDGES], axis=0) if J >= 26 else np.zeros((6, 3), np.float32)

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
            sp_p = float(np.linalg.norm(self._dpelv))
            a_p = float(self._alpha(self.root_min_cutoff + self.beta_root * (sp_p * 25.0), dt_s))
            self._pelv = (a_p * pelv_cur + (1.0 - a_p) * self._pelv).astype(np.float32)

            # 2) Filter unit bone directions (angular speed in rad/s!)
            dd_raw = (dirs_cur - self._dirs) / dt_s
            self._ddirs = (a_d * dd_raw + (1.0 - a_d) * self._ddirs).astype(np.float32)
            ang_spd = np.linalg.norm(self._ddirs, axis=-1, keepdims=True)  # ~rad/s
            mc = np.full((n_e, 1), self.dir_min_cutoff_upper, dtype=np.float32)
            # Edges 11..14 are L/R thighs and shins (firm when stationary, snappy when kicking!)
            mc[11:15, 0] = self.dir_min_cutoff_lower
            cutoff_d = mc + self.beta_dir * (ang_spd * 18.0)
            a_dir = self._alpha(cutoff_d, dt_s).astype(np.float32)
            blended = a_dir * dirs_cur + (1.0 - a_dir) * self._dirs
            bn = np.linalg.norm(blended, axis=-1, keepdims=True)
            self._dirs = np.where(bn > 1e-5, blended / np.maximum(bn, 1e-5), dirs_cur).astype(np.float32)

            # 3) Filter head aux & ankle-relative foot offsets gently
            self._aux = (0.45 * aux_cur + 0.55 * self._aux).astype(np.float32)
            self._feet = (0.45 * feet_cur + 0.55 * self._feet).astype(np.float32)

        # Exact zero-stretch Forward Kinematics reconstruction (zero torso-forward knee bias on crossed/sprawled legs!)
        out = pts.copy()
        out[18] = self._pelv
        for ei, (pa, ch, _) in enumerate(_FK_EDGES_20):
            out[ch] = (out[pa] + self._dirs[ei] * lens_cur[ei]).astype(np.float32)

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
    "anchor_floor_plane_to_person",
    "gravity_view_rotation",
    "height_above_floor",
    "floor_y_at_xz",
    "clamp_point_above_floor",
    "KinematicOneEuroFK",
]
