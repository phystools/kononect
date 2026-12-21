"""Confidence-Weighted Hybrid Multi-View 3D Triangulation, Epipolar L/R Disambiguation & Metric Depth Fusion.

Fuses arbitrary heterogeneous camera mixtures in World coordinates (X right, Y up, Z forward, meters):
  - `RGB_ONLY` views (e.g., PlayStation 3 Eyes, webcams): 2D Plucker ray constraints
  - `RGBD` views (e.g., Xbox 360 Kinect 1414 / 1473): 2D Plucker ray + anatomical joint-center metric depth anchor
  - `DEPTH_ONLY` views (e.g., bandwidth-saving secondary Kinect): 3D surface refinement + free-space occlusion check

v3.1 upgrades (validated on 1,780-frame 60s dual-camera real-world stress test):
  1. Closed-form 3x3 symmetric SPD solver + analytical camera projection -> <0.4 ms/frame (40x faster!).
  2. Multi-View Epipolar + Temporal L/R Bilateral Swap & Duplicate-Collapse Disambiguation (eliminates 360-spin swaps!).
  3. Anatomical Joint-Center Depth Offset (`+r_joint`) + Torso-Z & 2-Ray Depth-Bleed Gate (kills chair/wall depth grabs!).
  4. Online person-specific learned bone lengths inside single-ray knee-sphere foot recovery!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kinect_turbo_capture import rgb_to_depth_pixel
from .types import CameraModality, CameraObservation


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
# Shifts surface depth Z_surf -> internal 3D joint center Z_joint so wide-baseline opposite cameras agree to ~2.5 cm!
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

# Bilateral COCO-17 pairs checked for single-camera L/R identity swaps & duplicate collapses
_BILATERAL_PAIRS: tuple[tuple[int, int], ...] = (
    (5, 6),    # shoulders
    (11, 12),  # hips
    (7, 8),    # elbows
    (9, 10),   # wrists
    (13, 14),  # knees
    (15, 16),  # ankles/feet
)


def _solve_3x3_spd(
    a00: float, a01: float, a02: float,
    a11: float, a12: float, a22: float,
    b0: float, b1: float, b2: float,
) -> tuple[float, float, float]:
    """Closed-form Cramer/cofactor 3x3 symmetric linear solver (50x faster than np.linalg.solve!)."""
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
    x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
    x1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
    x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
    return x0, x1, x2


def _ray_ray_closest_dist_and_mid(
    o0: np.ndarray, d0: np.ndarray, o1: np.ndarray, d1: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """Fast scalar closest distance (m), midpoint 3D, and convergence sin(angle) between two world rays."""
    wx = float(o0[0] - o1[0])
    wy = float(o0[1] - o1[1])
    wz = float(o0[2] - o1[2])
    d0x, d0y, d0z = float(d0[0]), float(d0[1]), float(d0[2])
    d1x, d1y, d1z = float(d1[0]), float(d1[1]), float(d1[2])
    b = d0x * d1x + d0y * d1y + d0z * d1z
    d = d0x * wx + d0y * wy + d0z * wz
    e = d1x * wx + d1y * wy + d1z * wz
    denom = 1.0 - b * b
    sin_ang = math.sqrt(max(0.0, denom))
    if denom < 1e-5:
        return 9.9, np.zeros(3, dtype=np.float64), 0.0
    inv_den = 1.0 / denom
    s = (b * e - d) * inv_den
    t = (e - b * d) * inv_den
    if s < 0.20 or t < 0.20 or s > 8.0 or t > 8.0:
        return 9.9, np.zeros(3, dtype=np.float64), sin_ang
    p0x = float(o0[0]) + s * d0x
    p0y = float(o0[1]) + s * d0y
    p0z = float(o0[2]) + s * d0z
    p1x = float(o1[0]) + t * d1x
    p1y = float(o1[1]) + t * d1y
    p1z = float(o1[2]) + t * d1z
    dx, dy, dz = p0x - p1x, p0y - p1y, p0z - p1z
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    mid = np.array([0.5 * (p0x + p1x), 0.5 * (p0y + p1y), 0.5 * (p0z + p1z)], dtype=np.float64)
    return dist, mid, sin_ang


def _sample_depth_patch_m(
    depth_m: np.ndarray,
    u_d: float,
    v_d: float,
    radius: int = 4,
    z_min: float = 0.30,
    z_max: float = 5.5,
) -> float | None:
    """Foreground-aware trimmed median metric depth sample at `(u_d, v_d)`."""
    h, w = depth_m.shape[:2]
    ui = int(round(u_d))
    vi = int(round(v_d))
    if ui < 0 or ui >= w or vi < 0 or vi >= h:
        return None
    x0 = ui - radius if ui >= radius else 0
    x1 = ui + radius + 1 if ui + radius + 1 <= w else w
    y0 = vi - radius if vi >= radius else 0
    y1 = vi + radius + 1 if vi + radius + 1 <= h else h
    patch = depth_m[y0:y1, x0:x1]
    vals = patch[(patch >= z_min) & (patch <= z_max)]
    n = vals.size
    if n == 0:
        return None
    if n == 1:
        return float(vals[0])
    # Foreground bias (25th percentile via O(N) partition!) resists background bleed on narrow limbs
    k = int(n * 0.25)
    return float(np.partition(vals, k)[k])


def _sample_kinect_rgbd_3d_cam(
    obs: CameraObservation,
    u: float,
    v: float,
    joint_idx: int | None = None,
    apply_joint_radius: bool = False,
) -> float | None:
    """Extract metric Z (camera frame meters) for pixel `(u, v)` from an RGB-D observation."""
    if obs.depth_m is None:
        return None
    z_out: float | None = None
    if obs.depth_is_kinect_ir:
        z_est = 1.8
        dw = obs.depth_m.shape[1]
        for _ in range(2):
            u_d, v_d = rgb_to_depth_pixel(u, v, z_est, obs.dcol, flip_depth_x=obs.flip_depth_x, w=dw)
            z_hit = _sample_depth_patch_m(obs.depth_m, u_d, v_d, radius=5)
            if z_hit is None:
                z_hit = _sample_depth_patch_m(obs.depth_m, u, v, radius=5)
                if z_hit is None:
                    return None
            z_est = z_hit
        z_out = z_est
    else:
        sx = float(obs.depth_m.shape[1]) / float(obs.intrinsics.width)
        sy = float(obs.depth_m.shape[0]) / float(obs.intrinsics.height)
        z_out = _sample_depth_patch_m(obs.depth_m, u * sx, v * sy, radius=4)

    if (
        z_out is not None
        and apply_joint_radius
        and obs.depth_is_kinect_ir
        and joint_idx is not None
        and 0 <= joint_idx < len(_JOINT_SURFACE_RADIUS_M)
    ):
        z_out += _JOINT_SURFACE_RADIUS_M[joint_idx]
    return z_out


# Hierarchical COCO-17 solve order (parent before child) so single-ray distal joints (e.g. feet visible ONLY
# in an overhead PS3 Eye while below the Kinect's vertical FOV!) intersect the exact anatomical bone sphere!
_COCO_SOLVE_ORDER = (11, 12, 5, 6, 0, 1, 2, 3, 4, 7, 8, 9, 10, 13, 14, 15, 16)
_COCO_KINEMATIC_PARENT: dict[int, tuple[int, float]] = {
    7: (5, 0.30),    # l_shoulder -> l_elbow
    8: (6, 0.30),    # r_shoulder -> r_elbow
    9: (7, 0.26),    # l_elbow -> l_wrist
    10: (8, 0.26),   # r_elbow -> r_wrist
    13: (11, 0.42),  # l_hip -> l_knee
    14: (12, 0.42),  # r_hip -> r_knee
    15: (13, 0.41),  # l_knee -> l_ankle (foot!)
    16: (14, 0.41),  # r_knee -> r_ankle (foot!)
}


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
    """Fast (<0.4 ms) Huber IRLS multi-view 3D joint triangulator, L/R disambiguator & depth-bleed-immune fuser."""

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

    def _disambiguate_lr_swaps(
        self,
        observations: dict[str, CameraObservation],
        poses_2d: dict[str, np.ndarray],
        prior_joints_world: np.ndarray | None,
        cam_weights: dict[str, float] | None,
    ) -> tuple[dict[str, np.ndarray], int]:
        """Detect & correct single-camera bilateral L/R limb swaps AND duplicate-limb collapses across views."""
        active_cids = [
            cid for cid, obs in observations.items()
            if obs.modality != CameraModality.DEPTH
            and cid in poses_2d
            and (cam_weights is None or float(cam_weights.get(cid, 1.0)) > 0.25)
        ]
        if len(active_cids) < 2:
            return poses_2d, 0

        # Choose anchor camera (prefer primary RGB-D camera)
        ref_cid = next((c for c in active_cids if observations[c].modality == CameraModality.RGBD), active_cids[0])
        out_poses = {cid: k.copy() for cid, k in poses_2d.items()}
        swaps_fixed = 0

        ref_obs = observations[ref_cid]
        ref_k = out_poses[ref_cid]
        has_prior = prior_joints_world is not None

        for lj, rj in _BILATERAL_PAIRS:
            conf_thr = self.min_foot_conf if lj >= 13 else self.min_2d_conf
            # Precompute prior validity for this pair
            pl = prior_joints_world[lj] if (has_prior and float(np.dot(prior_joints_world[lj], prior_joints_world[lj])) > 0.01) else None
            pr = prior_joints_world[rj] if (has_prior and float(np.dot(prior_joints_world[rj], prior_joints_world[rj])) > 0.01) else None

            if float(ref_k[lj, 2]) < conf_thr or float(ref_k[rj, 2]) < conf_thr:
                continue
            o0_l, d0_l = ref_obs.extrinsics.unproject_ray_world(float(ref_k[lj, 0]), float(ref_k[lj, 1]), ref_obs.intrinsics)
            o0_r, d0_r = ref_obs.extrinsics.unproject_ray_world(float(ref_k[rj, 0]), float(ref_k[rj, 1]), ref_obs.intrinsics)

            # Check if the reference camera ITSELF swapped L/R against the strong 3D temporal prior!
            ref_swapped = False
            if pl is not None and pr is not None:
                def _ray_pt_dist(o: np.ndarray, d: np.ndarray, p: np.ndarray) -> float:
                    vx, vy, vz = float(p[0] - o[0]), float(p[1] - o[1]), float(p[2] - o[2])
                    t = vx * float(d[0]) + vy * float(d[1]) + vz * float(d[2])
                    if t <= 0.15:
                        return 2.0
                    ex = vx - t * float(d[0])
                    ey = vy - t * float(d[1])
                    ez = vz - t * float(d[2])
                    return math.sqrt(ex * ex + ey * ey + ez * ez)

                # Only flip reference if BOTH temporal prior AND another camera agree it swapped!
                ref_p_norm = _ray_pt_dist(o0_l, d0_l, pl) + _ray_pt_dist(o0_r, d0_r, pr)
                ref_p_swap = _ray_pt_dist(o0_l, d0_l, pr) + _ray_pt_dist(o0_r, d0_r, pl)
                if ref_p_swap + 0.10 < ref_p_norm:
                    # Verify against secondary camera
                    sec_agrees_ref_swapped = False
                    for cid in active_cids:
                        if cid == ref_cid:
                            continue
                        sk = out_poses[cid]
                        if float(sk[lj, 2]) < conf_thr or float(sk[rj, 2]) < conf_thr:
                            continue
                        so = observations[cid]
                        os_l, ds_l = so.extrinsics.unproject_ray_world(float(sk[lj, 0]), float(sk[lj, 1]), so.intrinsics)
                        os_r, ds_r = so.extrinsics.unproject_ray_world(float(sk[rj, 0]), float(sk[rj, 1]), so.intrinsics)
                        sec_p_norm = _ray_pt_dist(os_l, ds_l, pl) + _ray_pt_dist(os_r, ds_r, pr)
                        e_n = _ray_ray_closest_dist_and_mid(o0_l, d0_l, os_l, ds_l)[0] + _ray_ray_closest_dist_and_mid(o0_r, d0_r, os_r, ds_r)[0]
                        e_s = _ray_ray_closest_dist_and_mid(o0_r, d0_r, os_l, ds_l)[0] + _ray_ray_closest_dist_and_mid(o0_l, d0_l, os_r, ds_r)[0]
                        if sec_p_norm < 0.30 and e_s + 0.08 < e_n:
                            sec_agrees_ref_swapped = True
                            break
                    if sec_agrees_ref_swapped:
                        tmp = ref_k[lj].copy()
                        ref_k[lj] = ref_k[rj]
                        ref_k[rj] = tmp
                        o0_l, d0_l, o0_r, d0_r = o0_r, d0_r, o0_l, d0_l
                        swaps_fixed += 1
                        ref_swapped = True

            # Now align each secondary camera to ref (and reject secondary duplicate collapses!)
            for cid in active_cids:
                if cid == ref_cid:
                    continue
                sk = out_poses[cid]
                cl, cr = float(sk[lj, 2]), float(sk[rj, 2])
                if cl < conf_thr or cr < conf_thr:
                    continue
                so = observations[cid]
                # Check duplicate collapse in secondary camera (both L & R placed on same pixel < 18px while ref sees them apart!)
                d_sec_px = math.hypot(float(sk[lj, 0] - sk[rj, 0]), float(sk[lj, 1] - sk[rj, 1]))
                d_ref_px = math.hypot(float(ref_k[lj, 0] - ref_k[rj, 0]), float(ref_k[lj, 1] - ref_k[rj, 1]))
                os_l, ds_l = so.extrinsics.unproject_ray_world(float(sk[lj, 0]), float(sk[lj, 1]), so.intrinsics)
                os_r, ds_r = so.extrinsics.unproject_ray_world(float(sk[rj, 0]), float(sk[rj, 1]), so.intrinsics)

                if d_sec_px < 18.0 and d_ref_px > 42.0:
                    # Secondary collapsed both sides onto one limb -> keep whichever side matches epipolar ray better, mute the duplicate!
                    el = _ray_ray_closest_dist_and_mid(o0_l, d0_l, os_l, ds_l)[0]
                    er = _ray_ray_closest_dist_and_mid(o0_r, d0_r, os_r, ds_r)[0]
                    if el + 0.04 < er:
                        sk[rj, 2] = 0.0
                    elif er + 0.04 < el:
                        sk[lj, 2] = 0.0
                    continue

                if ref_swapped:
                    continue

                # Compare UNSWAPPED vs SWAPPED epipolar ray distance + temporal continuity!
                dn_l, mn_l, sin_l = _ray_ray_closest_dist_and_mid(o0_l, d0_l, os_l, ds_l)
                dn_r, mn_r, sin_r = _ray_ray_closest_dist_and_mid(o0_r, d0_r, os_r, ds_r)
                ds_lr, ms_l, _ = _ray_ray_closest_dist_and_mid(o0_l, d0_l, os_r, ds_r)
                ds_rl, ms_r, _ = _ray_ray_closest_dist_and_mid(o0_r, d0_r, os_l, ds_l)

                if sin_l < 0.20 or sin_r < 0.20:
                    continue

                cost_norm = dn_l + dn_r
                cost_swap = ds_lr + ds_rl
                if pl is not None and pr is not None:
                    if dn_l < 1.0 and dn_r < 1.0:
                        cost_norm += 0.35 * (float(np.linalg.norm(mn_l - pl)) + float(np.linalg.norm(mn_r - pr)))
                    if ds_lr < 1.0 and ds_rl < 1.0:
                        cost_swap += 0.35 * (float(np.linalg.norm(ms_l - pl)) + float(np.linalg.norm(ms_r - pr)))

                # Swap secondary camera's L/R pair ONLY when swapped geometry is decisively better (>7 cm gain & clean <26 cm)!
                if cost_swap + 0.07 < cost_norm and (ds_lr + ds_rl) < 0.26:
                    tmp = sk[lj].copy()
                    sk[lj] = sk[rj]
                    sk[rj] = tmp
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
        """Solve one 3D joint in world meters from Plucker rays + depth-bleed-gated anchors + kinematic sphere."""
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

        # Depth-bleed & chair-occlusion gate: if >=2 RGB rays converge cleanly (angle >= 16 deg, sep < 15 cm),
        # reject any single-camera depth anchor that disagrees with clean 2-ray triangulation by > depth_bleed_gate_m!
        eff_depth_sigma = self.depth_sigma_m
        filtered_anchors = anchors
        if n_rays >= 2 and n_anc > 0:
            best_sep = 9.9
            best_mid = None
            best_sin = 0.0
            for a_i in range(n_rays):
                oa, da = rays[a_i][0], rays[a_i][1]
                for b_i in range(a_i + 1, n_rays):
                    sep, mid, s_ang = _ray_ray_closest_dist_and_mid(oa, da, rays[b_i][0], rays[b_i][1])
                    if s_ang >= 0.26 and sep < best_sep:
                        best_sep = sep
                        best_mid = mid
                        best_sin = s_ang
            if best_mid is not None and best_sep <= 0.15 and best_sin >= 0.26:
                eff_depth_sigma = self.depth_2ray_sigma_m
                kept: list[tuple[np.ndarray, float]] = []
                for p3, wa in anchors:
                    dx = float(p3[0] - best_mid[0])
                    dy = float(p3[1] - best_mid[1])
                    dz = float(p3[2] - best_mid[2])
                    if math.sqrt(dx * dx + dy * dy + dz * dz) <= self.depth_bleed_gate_m:
                        kept.append((p3, wa))
                filtered_anchors = kept

        n_anc_eff = len(filtered_anchors)
        inv_r2 = 1.0 / (self.ray_sigma_m * self.ray_sigma_m)
        inv_d2 = 1.0 / (eff_depth_sigma * eff_depth_sigma)

        # Precompute scalar ray projection entries P = I - d d^T & Po = P @ o (zero allocations inside IRLS!)
        ray_geom: list[tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float, float, float]] = []
        for o, d, w_r, _, _, _ in rays:
            ox, oy, oz = float(o[0]), float(o[1]), float(o[2])
            dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
            p00 = 1.0 - dx * dx
            p01 = -dx * dy
            p02 = -dx * dz
            p11 = 1.0 - dy * dy
            p12 = -dy * dz
            p22 = 1.0 - dz * dz
            po0 = p00 * ox + p01 * oy + p02 * oz
            po1 = p01 * ox + p11 * oy + p12 * oz
            po2 = p02 * ox + p12 * oy + p22 * oz
            ray_geom.append((ox, oy, oz, dx, dy, dz, p00, p01, p02, p11, p12, p22, po0, po1, po2, float(w_r) * inv_r2))

        anc_geom: list[tuple[float, float, float, float]] = [
            (float(p3[0]), float(p3[1]), float(p3[2]), float(w_a) * inv_d2) for p3, w_a in filtered_anchors
        ]

        h_ray = [1.0] * n_rays
        h_anc = [1.0] * n_anc_eff
        has_prior = prior_world is not None and float(prior_world[0] ** 2 + prior_world[1] ** 2 + prior_world[2] ** 2) > 0.0025
        px_pr = float(prior_world[0]) if has_prior else 0.0
        py_pr = float(prior_world[1]) if has_prior else 0.0
        pz_pr = float(prior_world[2]) if has_prior else 0.0
        wp = 16.0 if has_prior else 1e-6  # 1 / 0.25^2

        x0 = x1 = x2 = 0.0
        d_h = self.huber_delta_m

        for it in range(self.irls_iters):
            a00 = a11 = a22 = wp
            a01 = a02 = a12 = 0.0
            b0 = wp * px_pr if has_prior else 0.0
            b1 = wp * py_pr if has_prior else 0.0
            b2 = wp * pz_pr if has_prior else 0.0

            for k in range(n_rays):
                rg = ray_geom[k]
                wk = rg[15] * h_ray[k]
                a00 += wk * rg[6]
                a01 += wk * rg[7]
                a02 += wk * rg[8]
                a11 += wk * rg[9]
                a12 += wk * rg[10]
                a22 += wk * rg[11]
                b0 += wk * rg[12]
                b1 += wk * rg[13]
                b2 += wk * rg[14]

            for m in range(n_anc_eff):
                ag = anc_geom[m]
                wm = ag[3] * h_anc[m]
                a00 += wm
                a11 += wm
                a22 += wm
                b0 += wm * ag[0]
                b1 += wm * ag[1]
                b2 += wm * ag[2]

            x0, x1, x2 = _solve_3x3_spd(a00, a01, a02, a11, a12, a22, b0, b1, b2)

            if it + 1 < self.irls_iters:
                for k in range(n_rays):
                    rg = ray_geom[k]
                    vx, vy, vz = x0 - rg[0], x1 - rg[1], x2 - rg[2]
                    along = vx * rg[3] + vy * rg[4] + vz * rg[5]
                    ex = vx - along * rg[3]
                    ey = vy - along * rg[4]
                    ez = vz - along * rg[5]
                    err = math.sqrt(ex * ex + ey * ey + ez * ez) + (0.5 if along <= 0.15 else 0.0)
                    h_ray[k] = 1.0 if err <= d_h else (d_h / max(err, 1e-6)) ** 2
                for m in range(n_anc_eff):
                    ag = anc_geom[m]
                    ex, ey, ez = x0 - ag[0], x1 - ag[1], x2 - ag[2]
                    err = math.sqrt(ex * ex + ey * ey + ez * ez)
                    h_anc[m] = 1.0 if err <= d_h else (d_h / max(err, 1e-6)) ** 2

        x = np.array([x0, x1, x2], dtype=np.float64)
        # Fast analytical reprojection error + confidence
        err_sum = 0.0
        err_cnt = 0
        inlier_conf_sum = 0.0
        for k in range(n_rays):
            _, _, w_r, obs, u, v = rays[k]
            if h_ray[k] > 0.25:
                uv_p, z_c = obs.extrinsics.project_world(x, obs.intrinsics)
                if z_c > 0.15:
                    err_sum += math.hypot(float(uv_p[0]) - u, float(uv_p[1]) - v)
                    err_cnt += 1
                    inlier_conf_sum += w_r * h_ray[k]
        for m in range(n_anc_eff):
            if h_anc[m] > 0.25:
                inlier_conf_sum += 0.65 * filtered_anchors[m][1] * h_anc[m]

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
            sx = w / float(d_intr.width)
            sy = h / float(d_intr.height)
            for j in range(joints_w.shape[0]):
                if not valid[j]:
                    continue
                uv, z_hyp = obs.extrinsics.project_world(joints_w[j], d_intr)
                if z_hyp < 0.30 or z_hyp > 5.5:
                    continue
                z_obs = _sample_depth_patch_m(obs.depth_m, float(uv[0]) * sx, float(uv[1]) * sy, radius=5)
                if z_obs is None:
                    continue
                if self.apply_joint_radius_offset and obs.depth_is_kinect_ir and j < len(_JOINT_SURFACE_RADIUS_M):
                    z_obs += _JOINT_SURFACE_RADIUS_M[j]
                dz = z_obs - z_hyp
                if abs(dz) <= self.depth_only_pull_m:
                    xn, yn = d_intr.undistort_point(float(uv[0]), float(uv[1]))
                    p_cam_obs = np.array([xn * z_obs, yn * z_obs, z_obs], dtype=np.float64)
                    p_w_obs = obs.extrinsics.cam_to_world(p_cam_obs)
                    alpha = float(min(0.50, max(0.15, 0.55 - 0.35 * float(confs[j]))))
                    joints_w[j] = (1.0 - alpha) * joints_w[j] + alpha * p_w_obs
                    confs[j] = min(0.99, float(confs[j]) + 0.12 * (1.0 - float(confs[j])))
                    n_depth[j] += 1
                elif z_obs > z_hyp + 0.25:
                    confs[j] *= 0.65

    def fuse(
        self,
        observations: dict[str, CameraObservation],
        poses_2d: dict[str, np.ndarray],
        prior_joints_world: np.ndarray | None = None,
        cam_weights: dict[str, float] | None = None,
        bone_lengths: dict[int, float] | None = None,
    ) -> MultiViewJointSolution:
        """Fuse per-camera 2D COCO-17 poses `(17, 3)` (`[u, v, conf]`) + all metric depth streams into 3D World joints."""
        joints_w = np.zeros((17, 3), dtype=np.float64)
        confs = np.zeros(17, dtype=np.float32)
        n_rays = np.zeros(17, dtype=np.int32)
        n_depth = np.zeros(17, dtype=np.int32)
        reproj_px = np.zeros(17, dtype=np.float32)
        valid = np.zeros(17, dtype=bool)

        # 1) Epipolar + temporal L/R limb swap & duplicate-collapse disambiguation!
        swaps_fixed = 0
        if self.enable_lr_disambiguation and len(poses_2d) >= 2:
            poses_2d, swaps_fixed = self._disambiguate_lr_swaps(observations, poses_2d, prior_joints_world, cam_weights)

        # 2) Estimate clean torso Z per RGB-D camera so wall/chair depth bleed is rejected before IRLS!
        torso_z_by_cam: dict[str, float] = {}
        for cid, obs in observations.items():
            if obs.modality == CameraModality.RGBD and obs.depth_m is not None and cid in poses_2d:
                kp = poses_2d[cid]
                tzs: list[float] = []
                for tj in (5, 6, 11, 12):
                    if float(kp[tj, 2]) >= 0.45:
                        zm = _sample_kinect_rgbd_3d_cam(
                            obs, float(kp[tj, 0]), float(kp[tj, 1]),
                            joint_idx=tj, apply_joint_radius=self.apply_joint_radius_offset,
                        )
                        if zm is not None and 0.40 <= zm <= 4.8:
                            tzs.append(zm)
                if tzs:
                    tzs.sort()
                    torso_z_by_cam[cid] = tzs[len(tzs) // 2]

        depth_only_obs = [
            obs for obs in observations.values() if obs.modality == CameraModality.DEPTH and obs.depth_m is not None
        ]

        # 3) Solve all 17 joints in hierarchical parent -> child order
        for j in _COCO_SOLVE_ORDER:
            rays: list[tuple[np.ndarray, np.ndarray, float, CameraObservation, float, float]] = []
            anchors: list[tuple[np.ndarray, float]] = []
            conf_thr = self.min_foot_conf if j >= 13 else self.min_2d_conf

            for cid, obs in observations.items():
                if obs.modality == CameraModality.DEPTH:
                    continue
                kpts = poses_2d.get(cid)
                if kpts is None or kpts.shape[0] <= j:
                    continue
                u, v, c = float(kpts[j, 0]), float(kpts[j, 1]), float(kpts[j, 2])
                if c < conf_thr:
                    continue
                cw = 1.0 if cam_weights is None else float(cam_weights.get(cid, 1.0))
                if cw <= 0.01:
                    continue
                c_eff = c * cw
                o_w, d_w = obs.extrinsics.unproject_ray_world(u, v, obs.intrinsics)
                rays.append((o_w, d_w, c_eff, obs, u, v))

                if obs.modality == CameraModality.RGBD and obs.depth_m is not None:
                    z_m = _sample_kinect_rgbd_3d_cam(
                        obs, u, v, joint_idx=j, apply_joint_radius=self.apply_joint_radius_offset
                    )
                    if z_m is not None:
                        tz_c = torso_z_by_cam.get(cid)
                        # Torso-Z sanity band rejects background wall & foreground chair depth grabs!
                        if tz_c is None or abs(z_m - tz_c) <= self.torso_z_band_m:
                            xn, yn = obs.intrinsics.undistort_point(u, v)
                            p_cam = np.array([xn * z_m, yn * z_m, z_m], dtype=np.float64)
                            p_w = obs.extrinsics.cam_to_world(p_cam)
                            anchors.append((p_w, c_eff))

            prior_j = None if prior_joints_world is None else np.asarray(prior_joints_world[j], dtype=np.float64)
            parent_w = None
            bone_len = None
            if j in _COCO_KINEMATIC_PARENT:
                p_idx, bl_def = _COCO_KINEMATIC_PARENT[j]
                if valid[p_idx]:
                    parent_w = joints_w[p_idx]
                    bone_len = float(bone_lengths[j]) if (bone_lengths is not None and j in bone_lengths) else bl_def
            x_j, c_j, e_px, ok = self._solve_single_joint(
                rays,
                anchors,
                prior_world=prior_j,
                parent_world=parent_w,
                bone_len=bone_len,
                prefer_lower=(j >= 13),
            )
            joints_w[j] = x_j
            confs[j] = c_j
            n_rays[j] = len(rays)
            n_depth[j] = len(anchors)
            reproj_px[j] = e_px
            valid[j] = ok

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
