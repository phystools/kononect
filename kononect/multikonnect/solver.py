"""Confidence-Weighted Hybrid Multi-View 3D Triangulation & Metric Depth Fusion (`MultikonnectSolver3D`).

Fuses arbitrary heterogeneous camera mixtures in World coordinates (X right, Y up, Z forward, meters):
  - `RGB_ONLY` views (e.g., PlayStation 3 Eyes, webcams): 2D Plucker ray constraints
  - `RGBD` views (e.g., Xbox 360 Kinect 1414 / 1473): 2D Plucker ray + metric 3D depth anchor
  - `DEPTH_ONLY` views (e.g., bandwidth-saving secondary Kinect): 3D surface refinement + free-space occlusion check

Uses Huber Iteratively Reweighted Least Squares (IRLS) so a single severely occluded or limb-swapped view
is automatically down-weighted without corrupting the triangulated 3D joint!
"""

from __future__ import annotations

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
    x0, x1 = max(0, ui - radius), min(w, ui + radius + 1)
    y0, y1 = max(0, vi - radius), min(h, vi + radius + 1)
    patch = depth_m[y0:y1, x0:x1]
    vals = patch[(patch >= z_min) & (patch <= z_max)]
    if vals.size == 0:
        return None
    vals.sort()
    # Foreground bias (25th percentile) resists background bleed on narrow limbs (wrists/ankles)
    return float(vals[int(vals.size * 0.25)])


def _sample_kinect_rgbd_3d_cam(obs: CameraObservation, u: float, v: float) -> float | None:
    """Extract metric Z (camera frame meters) for pixel `(u, v)` from an RGB-D observation."""
    if obs.depth_m is None:
        return None
    if obs.depth_is_kinect_ir:
        # Iterative 2-step RGB -> IR pixel mapping accounting for Kinect stereo baseline & Near Mode dcol
        z_est = 1.8
        for _ in range(2):
            u_d, v_d = rgb_to_depth_pixel(u, v, z_est, obs.dcol, flip_depth_x=obs.flip_depth_x, w=obs.depth_m.shape[1])
            z_hit = _sample_depth_patch_m(obs.depth_m, u_d, v_d, radius=5)
            if z_hit is None:
                # Fallback direct pixel lookup when near edge
                z_hit = _sample_depth_patch_m(obs.depth_m, u, v, radius=5)
                if z_hit is None:
                    return None
            z_est = z_hit
        return z_est
    # Depth already aligned to RGB camera frame (RealSense / Azure / Synthetic / aligned)
    sx = float(obs.depth_m.shape[1]) / float(obs.intrinsics.width)
    sy = float(obs.depth_m.shape[0]) / float(obs.intrinsics.height)
    return _sample_depth_patch_m(obs.depth_m, u * sx, v * sy, radius=4)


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
    b = float(np.dot(d, oc))
    c = float(np.dot(oc, oc)) - bone_len * bone_len
    disc = b * b - c
    if disc >= 0.0:
        sq = float(np.sqrt(disc))
        t1 = -b - sq
        t2 = -b + sq
        cands = [o + t * d for t in (t1, t2) if t > 0.25]
        if len(cands) == 2:
            if prior_w is not None and float(np.linalg.norm(prior_w)) > 0.05:
                d0 = float(np.linalg.norm(cands[0] - prior_w))
                d1 = float(np.linalg.norm(cands[1] - prior_w))
                return cands[0] if d0 <= d1 else cands[1]
            if prefer_lower:
                # For ankles/knees, pick the lower Y intersection (World Y is up)
                return cands[0] if cands[0][1] <= cands[1][1] else cands[1]
            return cands[0]
        if len(cands) == 1:
            return cands[0]
    # Ray passes just outside sphere: take closest point on ray to parent, projected onto bone sphere!
    t_closest = max(0.30, -b)
    p_ray = o + t_closest * d
    vec = p_ray - parent_w
    vn = float(np.linalg.norm(vec))
    if vn < 1e-5:
        return parent_w + np.array([0.0, -bone_len, 0.0], dtype=np.float64)
    return parent_w + vec * (bone_len / vn)


class MultikonnectSolver3D:
    """Robust Huber IRLS multi-view 3D joint triangulator + metric depth & single-ray bone-sphere foot fuser."""

    def __init__(
        self,
        min_2d_conf: float = 0.22,
        min_foot_conf: float = 0.15,
        huber_delta_m: float = 0.08,
        ray_sigma_m: float = 0.025,
        depth_sigma_m: float = 0.035,
        depth_only_pull_m: float = 0.14,
        irls_iters: int = 5,
    ) -> None:
        self.min_2d_conf = float(min_2d_conf)
        self.min_foot_conf = float(min_foot_conf)
        self.huber_delta_m = float(huber_delta_m)
        self.ray_sigma_m = float(ray_sigma_m)
        self.depth_sigma_m = float(depth_sigma_m)
        self.depth_only_pull_m = float(depth_only_pull_m)
        self.irls_iters = max(1, int(irls_iters))

    def _solve_single_joint(
        self,
        rays: list[tuple[np.ndarray, np.ndarray, float, CameraObservation, float, float]],
        anchors: list[tuple[np.ndarray, float]],
        prior_world: np.ndarray | None = None,
        parent_world: np.ndarray | None = None,
        bone_len: float | None = None,
        prefer_lower: bool = False,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Solve one 3D joint in world meters from Plucker rays + metric depth + kinematic sphere fallback."""
        n_rays = len(rays)
        n_anc = len(anchors)
        if n_rays == 0 and n_anc == 0:
            return np.zeros(3, dtype=np.float64), 0.0, 999.0, False

        # Case 1: Single ray + no depth anchor (e.g. feet visible ONLY in PS3 Eye while below Kinect FOV!)
        if n_rays == 1 and n_anc == 0:
            o, d, w_r, obs, u, v = rays[0]
            if parent_world is not None and bone_len is not None:
                x = _intersect_ray_bone_sphere(o, d, parent_world, bone_len, prior_world, prefer_lower=prefer_lower)
                return x, float(min(0.78, max(0.42, w_r * 0.85))), 0.0, True
            if prior_world is None or float(np.linalg.norm(prior_world)) < 0.05:
                return np.zeros(3, dtype=np.float64), 0.0, 999.0, False
            t = max(0.3, float(np.dot(prior_world - o, d)))
            x = o + t * d
            return x, float(min(0.45, w_r * 0.6)), 0.0, True

        # Precompute projection matrices P_k = I - d_k d_k^T for each ray
        I3 = np.eye(3, dtype=np.float64)
        ray_P = [I3 - np.outer(d, d) for (_, d, _, _, _, _) in rays]
        w_ray_base = [float(w_r) / (self.ray_sigma_m ** 2) for (_, _, w_r, _, _, _) in rays]
        w_anc_base = [float(w_a) / (self.depth_sigma_m ** 2) for (_, w_a) in anchors]

        # Initialize Huber weights = 1.0 (or bootstrap with median anchor / closed-form unweighted LS)
        h_ray = [1.0] * n_rays
        h_anc = [1.0] * n_anc
        x = np.zeros(3, dtype=np.float64)

        for it in range(self.irls_iters):
            A = np.zeros((3, 3), dtype=np.float64)
            b = np.zeros(3, dtype=np.float64)

            for k, (o, _, _, _, _, _) in enumerate(rays):
                wk = w_ray_base[k] * h_ray[k]
                Pk = ray_P[k]
                A += wk * Pk
                b += wk * (Pk @ o)

            for m, (p3, _) in enumerate(anchors):
                wm = w_anc_base[m] * h_anc[m]
                A += wm * I3
                b += wm * p3

            if prior_world is not None:
                # Weak regularizer (sigma = 0.25 m) prevents ill-conditioning when two rays are nearly collinear
                wp = 1.0 / (0.25 ** 2)
                A += wp * I3
                b += wp * prior_world
            else:
                A += 1e-6 * I3

            try:
                x = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                x = np.linalg.lstsq(A, b, rcond=None)[0]

            if it + 1 < self.irls_iters:
                # Update Huber IRLS weights (rejects severely occluded / limb-swapped single camera!)
                d_h = self.huber_delta_m
                for k, (o, d, _, _, _, _) in enumerate(rays):
                    # Point-to-ray perpendicular distance (and penalize behind-camera solutions!)
                    along = float(np.dot(x - o, d))
                    perp = float(np.linalg.norm(ray_P[k] @ (x - o)))
                    err = perp + (0.5 if along <= 0.15 else 0.0)
                    h_ray[k] = 1.0 if err <= d_h else (d_h / max(err, 1e-6)) ** 2
                for m, (p3, _) in enumerate(anchors):
                    err = float(np.linalg.norm(x - p3))
                    h_anc[m] = 1.0 if err <= d_h else (d_h / max(err, 1e-6)) ** 2

        # Compute mean inlier reprojection error (px) and fused confidence
        errs_px: list[float] = []
        inlier_conf_sum = 0.0
        for k, (o, d, w_r, obs, u, v) in enumerate(rays):
            uv_p, z_c = obs.extrinsics.project_world(x, obs.intrinsics)
            if z_c > 0.15:
                e_px = float(np.hypot(uv_p[0] - u, uv_p[1] - v))
                if h_ray[k] > 0.25:
                    errs_px.append(e_px)
                    inlier_conf_sum += w_r * h_ray[k]
        for m, (_, w_a) in enumerate(anchors):
            if h_anc[m] > 0.25:
                inlier_conf_sum += 0.65 * w_a * h_anc[m]

        mean_err_px = float(np.mean(errs_px)) if errs_px else 0.0
        # Saturating confidence: 2+ clean cameras boost confidence close to 0.99
        fused_conf = float(1.0 - np.exp(-1.35 * inlier_conf_sum))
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
            for j in range(joints_w.shape[0]):
                if not valid[j]:
                    continue
                uv, z_hyp = obs.extrinsics.project_world(joints_w[j], d_intr)
                if z_hyp < 0.30 or z_hyp > 5.5:
                    continue
                u_s = float(uv[0]) * (w / float(d_intr.width))
                v_s = float(uv[1]) * (h / float(d_intr.height))
                z_obs = _sample_depth_patch_m(obs.depth_m, u_s, v_s, radius=5)
                if z_obs is None:
                    continue
                # If observed depth surface is within pull band of our joint hypothesis, pull smoothly onto metric surface!
                dz = z_obs - z_hyp
                if abs(dz) <= self.depth_only_pull_m:
                    # Convert observed surface point (uv, z_obs) -> world meters
                    xn, yn = d_intr.undistort_point(float(uv[0]), float(uv[1]))
                    p_cam_obs = np.array([xn * z_obs, yn * z_obs, z_obs], dtype=np.float64)
                    p_w_obs = obs.extrinsics.cam_to_world(p_cam_obs)
                    # Blend weight stronger when RGB confidence was weak (e.g., single-view or partially occluded)
                    alpha = float(np.clip(0.55 - 0.35 * confs[j], 0.15, 0.50))
                    joints_w[j] = (1.0 - alpha) * joints_w[j] + alpha * p_w_obs
                    confs[j] = min(0.99, confs[j] + 0.12 * (1.0 - confs[j]))
                    n_depth[j] += 1
                elif z_obs > z_hyp + 0.25:
                    # Free-space violation: depth-only camera sees EMPTY AIR through the hypothesized joint!
                    # Down-weight confidence so temporal ST-OccNet / other views dominate.
                    confs[j] *= 0.65

    def fuse(
        self,
        observations: dict[str, CameraObservation],
        poses_2d: dict[str, np.ndarray],
        prior_joints_world: np.ndarray | None = None,
        cam_weights: dict[str, float] | None = None,
    ) -> MultiViewJointSolution:
        """Fuse per-camera 2D COCO-17 poses `(17, 3)` (`[u, v, conf]`) + all metric depth streams into 3D World joints.

        Parameters
        ----------
        observations : mapping `cam_id -> CameraObservation` (`RGBD`, `DEPTH`, or `RGB`)
        poses_2d : mapping `cam_id -> (17, 3) float32` (`u, v, conf` in that camera's `intrinsics` pixel space)
        prior_joints_world : optional `(17, 3)` previous-frame world joints for single-ray / tie-break stability
        """
        joints_w = np.zeros((17, 3), dtype=np.float64)
        confs = np.zeros(17, dtype=np.float32)
        n_rays = np.zeros(17, dtype=np.int32)
        n_depth = np.zeros(17, dtype=np.int32)
        reproj_px = np.zeros(17, dtype=np.float32)
        valid = np.zeros(17, dtype=bool)

        depth_only_obs = [
            obs for obs in observations.values() if obs.modality == CameraModality.DEPTH and obs.depth_m is not None
        ]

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
                    z_m = _sample_kinect_rgbd_3d_cam(obs, u, v)
                    if z_m is not None:
                        xn, yn = obs.intrinsics.undistort_point(u, v)
                        p_cam = np.array([xn * z_m, yn * z_m, z_m], dtype=np.float64)
                        p_w = obs.extrinsics.cam_to_world(p_cam)
                        anchors.append((p_w, c_eff))

            prior_j = None if prior_joints_world is None else np.asarray(prior_joints_world[j], dtype=np.float64)
            parent_w = None
            bone_len = None
            if j in _COCO_KINEMATIC_PARENT:
                p_idx, bl = _COCO_KINEMATIC_PARENT[j]
                if valid[p_idx]:
                    parent_w = joints_w[p_idx]
                    bone_len = bl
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
        )
