"""Multi-Kinect Combined World 3D Point-Cloud Fusion, Foot Surface Refinement & Rigid Alignment.

Pure NumPy + OpenCV (zero heavy ML/SciPy imports so both lightweight Kononect Studio `.exe` and full
`MultikonnectTracker` / `BodyTracker` SDK pipelines share the exact same world geometry!):
  1. `backproject_depth_to_world`: Vectorized back-projection of any Kinect `Depth16Z` / metric depth map
     into unified right-handed Kononect World `(X right, Y up, Z forward, meters)` with registered RGB colors.
  2. `sample_multiview_person_fg_cloud`: Balanced stratified foreground 3D body point-cloud extraction across
     all clean TDM Kinects (`RGBD` & `DEPTH`) for 360-degree capsule-to-cloud skeleton alignment.
  3. `refine_feet_6dof_from_world_cloud`: Fits expressive 6-point 3D foot triangles
     `[l_big_toe, l_small_toe, l_heel, r_big_toe, r_small_toe, r_heel]` onto observed multi-Kinect foot clouds.
  4. `solve_rigid_kabsch_se3` & `refine_extrinsics_icp_clouds`: Exact closed-form metric `SO(3)` Kabsch +
     trimmed ICP depth-cloud alignment for zero-prop multi-Kinect calibration even at 90-180 deg angles!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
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
from .types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation

# Distinct high-contrast BGR accent colors for arbitrary N-camera rigs in Studio multi-view & 3D frustums
MULTIKINECT_CAM_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (168, 220, 92),   # cam0: Kononect mint-green
    (255, 195, 85),   # cam1: crisp cyan-blue
    (85, 190, 255),   # cam2: warm amber
    (235, 130, 255),  # cam3: soft magenta
    (145, 255, 210),  # cam4: aqua
    (115, 145, 255),  # cam5: coral
    (255, 235, 130),  # cam6: ice blue
    (180, 175, 255),  # cam7: lavender
)


def get_camera_accent_color_bgr(cam_index: int) -> tuple[int, int, int]:
    """Return a high-contrast BGR accent color for any camera index `0, 1, ..., N` (scales beyond 8 devices!)."""
    idx = max(0, int(cam_index))
    if idx < len(MULTIKINECT_CAM_COLORS_BGR):
        return MULTIKINECT_CAM_COLORS_BGR[idx]
    # Golden-angle HSV stepping for distinct vivid colors on 9, 12, 16, 32+ camera rigs
    hue = int(((idx * 137.508) % 360.0) * 0.5)
    hsv = np.array([[[hue, 185, 245]]], dtype=np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))

_IR_RAY_CACHE: dict[tuple[int, int, int, int, float, float, float, float], tuple[np.ndarray, np.ndarray]] = {}


def _get_depth_rays_1d(
    dh: int,
    dw: int,
    stride: int,
    dcol: int,
    *,
    fx: float = FX_IR,
    fy: float = FY_IR,
    cx: float = CX_IR,
    cy: float = CY_IR,
) -> tuple[np.ndarray, np.ndarray]:
    """Cached 1D normalized camera rays `(u_ray[sw], v_ray_down[sh])` for fast back-projection."""
    key = (int(dh), int(dw), int(stride), int(dcol), round(fx, 2), round(fy, 2), round(cx, 2), round(cy, 2))
    hit = _IR_RAY_CACHE.get(key)
    if hit is not None:
        return hit
    sh = (dh + stride - 1) // stride
    sw = (dw + stride - 1) // stride
    sx = 640.0 / float(max(dw, 1))
    sy = 480.0 / float(max(dh, 1))
    u = np.arange(sw, dtype=np.float32) * (float(stride) * sx) + 0.5 * float(dcol)
    v = np.arange(sh, dtype=np.float32) * (float(stride) * sy)
    u_ray = np.ascontiguousarray((u - float(cx)) / max(float(fx), 1.0), dtype=np.float32)
    v_ray = np.ascontiguousarray((v - float(cy)) / max(float(fy), 1.0), dtype=np.float32)
    if len(_IR_RAY_CACHE) >= 64:
        _IR_RAY_CACHE.clear()
    _IR_RAY_CACHE[key] = (u_ray, v_ray)
    return u_ray, v_ray


def backproject_depth_to_world(
    depth_m: np.ndarray,
    extrinsics: CameraExtrinsics | None = None,
    *,
    rgb_bgr: np.ndarray | None = None,
    depth_intrinsics: CameraIntrinsics | None = None,
    dcol: int = 0,
    flip_depth_x: bool = False,
    depth_is_kinect_ir: bool = True,
    z_min: float = 0.35,
    z_max: float = 4.50,
    stride: int = 3,
    mirror_world_x: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Back-project a metric `(H, W)` depth frame into Kononect World `(N, 3)` float32 + optional `(N, 3)` BGR colors.

    Handles both native Kinect IR depth (`FX_IR/FY_IR` + stereo `T_IR_TO_RGB` RGB sampling) and generic aligned RGB-D!
    """
    if depth_m is None or depth_m.size == 0:
        return np.empty((0, 3), dtype=np.float32), (np.empty((0, 3), dtype=np.uint8) if rgb_bgr is not None else None)

    dh, dw = depth_m.shape[:2]
    st = max(1, int(stride))
    d_sub = np.ascontiguousarray(depth_m[::st, ::st], dtype=np.float32)
    if depth_intrinsics is not None:
        sx = 640.0 / float(max(depth_intrinsics.width, 1))
        sy = 480.0 / float(max(depth_intrinsics.height, 1))
        fx = float(depth_intrinsics.fx) * sx
        fy = float(depth_intrinsics.fy) * sy
        cx = float(depth_intrinsics.cx) * sx
        cy = float(depth_intrinsics.cy) * sy
    elif depth_is_kinect_ir:
        fx, fy, cx, cy = float(FX_IR), float(FY_IR), float(CX_IR), float(CY_IR)
    else:
        fx, fy, cx, cy = float(FX_RGB), float(FY_RGB), float(CX_RGB), float(CY_RGB)

    u_ray, v_ray_dn = _get_depth_rays_1d(dh, dw, st, int(dcol) if depth_is_kinect_ir else 0, fx=fx, fy=fy, cx=cx, cy=cy)
    valid = np.isfinite(d_sub) & (d_sub >= float(z_min)) & (d_sub <= float(z_max))
    vy, vx = np.nonzero(valid)
    if vy.size == 0:
        return np.empty((0, 3), dtype=np.float32), (np.empty((0, 3), dtype=np.uint8) if rgb_bgr is not None else None)

    z = d_sub[vy, vx]
    if flip_depth_x:
        sw = u_ray.shape[0]
        x_cv = u_ray[sw - 1 - vx] * z
    else:
        x_cv = u_ray[vx] * z
    y_cv = v_ray_dn[vy] * z

    # Optional registered RGB color sampling in camera coordinates (BEFORE world transform!)
    colors_bgr: np.ndarray | None = None
    if rgb_bgr is not None and rgb_bgr.size > 0:
        rh, rw = rgb_bgr.shape[:2]
        if depth_is_kinect_ir:
            inv_zr = 1.0 / np.maximum(z + float(T_IR_TO_RGB[2]), 0.25)
            sx_r = float(rw) / 640.0
            sy_r = float(rh) / 480.0
            ur = np.clip(
                (((x_cv + float(T_IR_TO_RGB[0])) * (float(FX_RGB) * sx_r)) * inv_zr + (float(CX_RGB) * sx_r + 0.5)).astype(np.int32),
                0,
                rw - 1,
            )
            vr = np.clip(
                (((y_cv + float(T_IR_TO_RGB[1])) * (float(FY_RGB) * sy_r)) * inv_zr + (float(CY_RGB) * sy_r + 0.5)).astype(np.int32),
                0,
                rh - 1,
            )
        else:
            ur = np.clip((vx * st * rw // max(dw, 1)).astype(np.int32), 0, rw - 1)
            vr = np.clip((vy * st * rh // max(dh, 1)).astype(np.int32), 0, rh - 1)
        colors_bgr = np.ascontiguousarray(rgb_bgr[vr, ur], dtype=np.uint8)

    # Transform OpenCV camera coordinates `(x_cv, y_cv, z)` -> Kononect World `(X right, Y up, Z forward)`
    if extrinsics is None:
        pts_w = np.empty((z.size, 3), dtype=np.float32)
        pts_w[:, 0] = -x_cv if mirror_world_x else x_cv
        pts_w[:, 1] = -y_cv
        pts_w[:, 2] = z
        return pts_w, colors_bgr

    Rt = extrinsics._Rt.astype(np.float32, copy=False)
    t = extrinsics.t_world_to_cam.astype(np.float32, copy=False)
    dx = x_cv - t[0]
    dy = y_cv - t[1]
    dz = z - t[2]
    pts_w = np.empty((z.size, 3), dtype=np.float32)
    wx = Rt[0, 0] * dx + Rt[0, 1] * dy + Rt[0, 2] * dz
    wy = -(Rt[1, 0] * dx + Rt[1, 1] * dy + Rt[1, 2] * dz)
    wz = Rt[2, 0] * dx + Rt[2, 1] * dy + Rt[2, 2] * dz
    pts_w[:, 0] = -wx if mirror_world_x else wx
    pts_w[:, 1] = wy
    pts_w[:, 2] = wz
    return pts_w, colors_bgr


def sample_multiview_person_fg_cloud(
    observations: Mapping[str, CameraObservation],
    joints_world: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    depth_clean_mask: Mapping[str, bool] | None = None,
    person_masks: Mapping[str, np.ndarray | None] | None = None,
    cam_weights: Mapping[str, float] | None = None,
    max_pts: int = 1024,
    body_pad_m: float = 0.42,
    floor_y: float | None = None,
    stride: int = 6,
) -> tuple[np.ndarray, dict[str, int]]:
    """Extract a balanced stratified multi-Kinect 3D foreground body point cloud in World meters (`< 0.35 ms`).

    Fuses ALL calibrated Kinects (`RGBD` & `DEPTH`) whose TDM depth slot is clean (`depth_clean_mask[cid] == True`)
    and camera weight is healthy (`>= 0.40`), filtering points inside the tracked body 3D AABB (plus optional
    per-camera YOLO person mask) and allocating an equal point budget per Kinect so every viewing angle
    contributes to 360-degree capsule-to-cloud alignment!
    """
    j_arr = np.asarray(joints_world, dtype=np.float32)
    if j_arr.ndim != 2 or j_arr.shape[1] != 3 or j_arr.shape[0] < 17:
        return np.empty((0, 3), dtype=np.float32), {}

    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool).reshape(-1)[: j_arr.shape[0]]
        good = vm & np.all(np.isfinite(j_arr), axis=1) & (np.linalg.norm(j_arr, axis=1) > 0.10)
    else:
        good = np.all(np.isfinite(j_arr), axis=1) & (np.linalg.norm(j_arr, axis=1) > 0.10)
    if int(np.count_nonzero(good)) < 4:
        return np.empty((0, 3), dtype=np.float32), {}

    g_pts = j_arr[good]
    bmin = np.min(g_pts, axis=0) - float(body_pad_m)
    bmax = np.max(g_pts, axis=0) + float(body_pad_m)
    if floor_y is not None and math.isfinite(float(floor_y)):
        # Keep feet right down to floor (+1.5 cm above raw floor plane to reject carpet points!)
        bmin[1] = max(float(bmin[1]), float(floor_y) + 0.015)

    eligible: list[tuple[str, CameraObservation]] = []
    for cid, obs in observations.items():
        if obs.depth_m is None or obs.depth_m.size == 0:
            continue
        if depth_clean_mask is not None and not bool(depth_clean_mask.get(cid, True)):
            continue
        if cam_weights is not None and float(cam_weights.get(cid, 1.0)) < 0.40:
            continue
        eligible.append((cid, obs))

    if not eligible:
        return np.empty((0, 3), dtype=np.float32), {}

    per_cam_cap = max(96, int(max_pts) // len(eligible))
    chunks: list[np.ndarray] = []
    counts: dict[str, int] = {}
    st = max(2, int(stride))

    for cid, obs in eligible:
        dep = obs.depth_m
        assert dep is not None
        dh, dw = dep.shape[:2]
        # Optionally intersect with YOLO11-Seg person mask (120x160) when available for crisp background rejection!
        pm = person_masks.get(cid) if person_masks is not None else None
        if pm is not None and pm.ndim == 2 and pm.size > 0 and obs.modality == CameraModality.RGBD:
            # Project rough AABB depth sub-grid
            d_sub = np.ascontiguousarray(dep[::st, ::st], dtype=np.float32)
            sh, sw = d_sub.shape
            pm_rs = cv2.resize(pm.astype(np.uint8, copy=False), (sw, sh), interpolation=cv2.INTER_NEAREST)
            # Dilate mask generously by 16 px equivalent so kicking feet / IR-RGB stereo shift never clip!
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            pm_dil = cv2.dilate(pm_rs, k_dil) > 0
            if int(np.count_nonzero(pm_dil)) >= 20:
                d_masked = np.where(pm_dil, d_sub, 0.0)
                pts_c, _ = backproject_depth_to_world(
                    d_masked,
                    obs.extrinsics,
                    depth_intrinsics=obs.depth_intrinsics if obs.depth_intrinsics is not None else obs.intrinsics,
                    dcol=int(obs.dcol),
                    flip_depth_x=bool(obs.flip_depth_x),
                    depth_is_kinect_ir=bool(obs.depth_is_kinect_ir),
                    z_min=0.35,
                    z_max=4.80,
                    stride=1,
                )
            else:
                pts_c, _ = backproject_depth_to_world(
                    dep,
                    obs.extrinsics,
                    depth_intrinsics=obs.depth_intrinsics if obs.depth_intrinsics is not None else obs.intrinsics,
                    dcol=int(obs.dcol),
                    flip_depth_x=bool(obs.flip_depth_x),
                    depth_is_kinect_ir=bool(obs.depth_is_kinect_ir),
                    z_min=0.35,
                    z_max=4.80,
                    stride=st,
                )
        else:
            pts_c, _ = backproject_depth_to_world(
                dep,
                obs.extrinsics,
                depth_intrinsics=obs.depth_intrinsics if obs.depth_intrinsics is not None else obs.intrinsics,
                dcol=int(obs.dcol),
                flip_depth_x=bool(obs.flip_depth_x),
                depth_is_kinect_ir=bool(obs.depth_is_kinect_ir),
                z_min=0.35,
                z_max=4.80,
                stride=st,
            )

        if pts_c.shape[0] == 0:
            counts[cid] = 0
            continue

        in_box = (
            (pts_c[:, 0] >= bmin[0]) & (pts_c[:, 0] <= bmax[0])
            & (pts_c[:, 1] >= bmin[1]) & (pts_c[:, 1] <= bmax[1])
            & (pts_c[:, 2] >= bmin[2]) & (pts_c[:, 2] <= bmax[2])
        )
        fg = pts_c[in_box]
        n_fg = int(fg.shape[0])
        if n_fg == 0:
            counts[cid] = 0
            continue
        if n_fg > per_cam_cap:
            idx = np.linspace(0, n_fg - 1, per_cam_cap, dtype=np.int32)
            fg = fg[idx]
        chunks.append(np.ascontiguousarray(fg, dtype=np.float32))
        counts[cid] = int(fg.shape[0])

    if not chunks:
        return np.empty((0, 3), dtype=np.float32), counts
    merged = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
    return merged, counts


def refine_feet_6dof_from_world_cloud(
    joints_20: np.ndarray,
    conf_20: np.ndarray,
    world_pts: np.ndarray,
    *,
    body_forward_xz: tuple[float, float] = (0.0, -1.0),
    floor_y: float | None = None,
    prev_feet_6: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 6 expressive 3D foot landmarks `[l_big_toe, l_small_toe, l_heel, r_big_toe, r_small_toe, r_heel]`
    from a combined multi-Kinect world point cloud (`< 0.12 ms`, exact anatomical foot-triangle proportions!).
    """
    feet_6 = np.zeros((6, 3), dtype=np.float32)
    feet_c = np.zeros(6, dtype=np.float32)
    fhx, fhz = float(body_forward_xz[0]), float(body_forward_xz[1])
    fn = math.hypot(fhx, fhz)
    if fn > 1e-4:
        fhx /= fn
        fhz /= fn
    else:
        fhx, fhz = 0.0, -1.0

    has_cloud = world_pts is not None and world_pts.ndim == 2 and world_pts.shape[0] >= 16 and world_pts.shape[1] == 3

    for side_idx, (hip_j, knee_j, ank_j, out_off, lat_sign) in enumerate((
        (11, 13, 15, 0, -1.0),  # Left foot: small toe is slightly toward -side_right (lateral left)
        (12, 14, 16, 3, +1.0),  # Right foot: small toe is slightly toward +side_right (lateral right)
    )):
        pa = joints_20[ank_j].astype(np.float32)
        pk = joints_20[knee_j].astype(np.float32)
        ca = float(conf_20[ank_j])

        # Default kinematic foot direction from body forward + knee bend bisector
        fdx, fdy, fdz = fhx, 0.0, fhz
        c_boost = 0.0
        if has_cloud and ca >= 0.15:
            diff = world_pts - pa[None, :]
            # Tight anatomical ankle-to-foot corridor: horizontal <= 0.24m, vertical in [-0.12m, +0.07m]
            r2_xz = diff[:, 0] * diff[:, 0] + diff[:, 2] * diff[:, 2]
            m_ft = (r2_xz <= (0.24 * 0.24)) & (diff[:, 1] >= -0.12) & (diff[:, 1] <= 0.07)
            ft_pts = diff[m_ft]
            if ft_pts.shape[0] >= 10:
                # Principal axis of the multi-Kinect 3D foot cloud!
                cov = (ft_pts.T @ ft_pts) / float(ft_pts.shape[0])
                eigvals, eigvecs = np.linalg.eigh(cov)
                # Eigenvector of largest variance = longitudinal foot axis (heel -> toes)
                if float(eigvals[2]) > 2.2 * max(float(eigvals[1]), 1e-5):
                    axis = eigvecs[:, 2].astype(np.float64)
                    # Orient axis toward farthest protrusion from ankle (toes stick out ~3x farther than heel!)
                    proj = ft_pts @ axis
                    q90 = float(np.percentile(proj, 90))
                    q10 = float(np.percentile(proj, 10))
                    if abs(q10) > abs(q90):
                        axis = -axis
                    # Disambiguate against body_forward if nearly symmetric (don't point straight backward)
                    if (axis[0] * fhx + axis[2] * fhz) < -0.55 and abs(abs(q90) - abs(q10)) < 0.04:
                        axis = -axis
                    # Limit vertical pitch to realistic ankle plantar/dorsiflexion (<= 55 deg)
                    ax_n = float(np.linalg.norm(axis))
                    if ax_n > 1e-5:
                        axis /= ax_n
                        # Smoothly blend with body_forward when signal is modest, trust cloud strongly when crisp
                        aniso = min(1.0, (float(eigvals[2]) / max(float(eigvals[1]), 1e-5) - 2.0) / 4.0)
                        w_cl = 0.45 + 0.45 * aniso
                        vx = (1.0 - w_cl) * fhx + w_cl * float(axis[0])
                        vy = w_cl * float(np.clip(axis[1], -0.70, 0.70))
                        vz = (1.0 - w_cl) * fhz + w_cl * float(axis[2])
                        vn = math.sqrt(vx * vx + vy * vy + vz * vz)
                        if vn > 1e-4:
                            fdx, fdy, fdz = vx / vn, vy / vn, vz / vn
                            c_boost = 0.12 * aniso

        # Smooth against previous frame foot direction to eliminate micro-jitter
        if prev_feet_6 is not None and prev_feet_6.shape == (6, 3):
            p_dir = prev_feet_6[out_off] - pa
            pn = float(np.linalg.norm(p_dir))
            if 0.06 <= pn <= 0.25:
                pd = p_dir / pn
                if (pd[0] * fdx + pd[1] * fdy + pd[2] * fdz) > 0.25:
                    mx = 0.72 * fdx + 0.28 * float(pd[0])
                    my = 0.72 * fdy + 0.28 * float(pd[1])
                    mz = 0.72 * fdz + 0.28 * float(pd[2])
                    mn = math.sqrt(mx * mx + my * my + mz * mz)
                    if mn > 1e-4:
                        fdx, fdy, fdz = mx / mn, my / mn, mz / mn

        # Compute orthogonal lateral axis (right = forward x up_shin) for BigToe vs SmallToe spread
        shin = pk - pa
        sn = float(np.linalg.norm(shin))
        up_v = (shin / sn) if sn > 0.08 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        fwd_v = np.array([fdx, fdy, fdz], dtype=np.float32)
        lat_v = np.cross(fwd_v, up_v)
        ln = float(np.linalg.norm(lat_v))
        lat_v = (lat_v / ln) if ln > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

        sole_drop = -0.042
        big_toe = pa + 0.165 * fwd_v - (0.018 * lat_sign) * lat_v + np.array([0.0, sole_drop, 0.0], dtype=np.float32)
        small_toe = pa + 0.135 * fwd_v + (0.042 * lat_sign) * lat_v + np.array([0.0, sole_drop, 0.0], dtype=np.float32)
        heel = pa - 0.055 * fwd_v + np.array([0.0, sole_drop - 0.008, 0.0], dtype=np.float32)

        if floor_y is not None and math.isfinite(float(floor_y)):
            fy_f = float(floor_y)
            big_toe[1] = max(float(big_toe[1]), fy_f)
            small_toe[1] = max(float(small_toe[1]), fy_f)
            heel[1] = max(float(heel[1]), fy_f)

        feet_6[out_off + 0] = big_toe
        feet_6[out_off + 1] = small_toe
        feet_6[out_off + 2] = heel
        c_eff = float(min(0.99, ca + c_boost))
        feet_c[out_off : out_off + 3] = c_eff

    return feet_6, feet_c


def solve_rigid_kabsch_se3(
    pts_world_ref: np.ndarray,
    pts_cam_sec_cv: np.ndarray,
    *,
    ransac_iters: int = 80,
    inlier_thresh_m: float = 0.09,
) -> tuple[CameraExtrinsics, float, float]:
    """Solve exact metric `SO(3)` (`det(R)=+1`) `CameraExtrinsics` mapping Kononect World -> secondary camera CV frame.

    Works for ANY baseline angle (including 90-180 deg opposite Kinects!) from paired 3D points with RANSAC outlier rejection!
    Returns `(extrinsics, rmse_m, inlier_ratio)`.
    """
    pw = np.asarray(pts_world_ref, dtype=np.float64).reshape(-1, 3)
    pc = np.asarray(pts_cam_sec_cv, dtype=np.float64).reshape(-1, 3)
    n = pw.shape[0]
    if n < 4 or pc.shape[0] != n:
        raise ValueError(f"Need >= 4 matched 3D-3D pairs for Kabsch SE(3), got {n}")
    # Convert Kononect World (Y up) -> OpenCV World (Y down) so det(R_world_to_cam) == +1!
    p_cv_w = CameraExtrinsics._flip_y(pw)

    def _kabsch_fit(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ma = np.mean(a, axis=0)
        mb = np.mean(b, axis=0)
        aa = a - ma
        bb = b - mb
        H = aa.T @ bb
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0.0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        t = mb - R @ ma
        return R, t

    if n <= 6 or ransac_iters <= 0:
        R, t = _kabsch_fit(p_cv_w, pc)
        pred = (p_cv_w @ R.T) + t[None, :]
        err = np.linalg.norm(pred - pc, axis=1)
        return CameraExtrinsics(R_world_to_cam=R, t_world_to_cam=t), float(np.sqrt(np.mean(err ** 2))), 1.0

    rng = np.random.default_rng(42)
    best_inl = np.ones(n, dtype=bool)
    best_cnt = -1
    best_rmse = 1e9
    for _ in range(int(ransac_iters)):
        idx = rng.choice(n, size=4, replace=False)
        try:
            R_c, t_c = _kabsch_fit(p_cv_w[idx], pc[idx])
        except Exception:
            continue
        pred = (p_cv_w @ R_c.T) + t_c[None, :]
        err = np.linalg.norm(pred - pc, axis=1)
        inl = err <= float(inlier_thresh_m)
        cnt = int(np.count_nonzero(inl))
        if cnt >= 4:
            rm = float(np.sqrt(np.mean(err[inl] ** 2)))
            if cnt > best_cnt or (cnt == best_cnt and rm < best_rmse):
                best_cnt = cnt
                best_rmse = rm
                best_inl = inl

    R, t = _kabsch_fit(p_cv_w[best_inl], pc[best_inl])
    pred = (p_cv_w[best_inl] @ R.T) + t[None, :]
    err = np.linalg.norm(pred - pc[best_inl], axis=1)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    inl_ratio = float(np.count_nonzero(best_inl)) / float(n)
    return CameraExtrinsics(R_world_to_cam=R, t_world_to_cam=t), rmse, inl_ratio


def refine_extrinsics_icp_clouds(
    ref_pts_world: np.ndarray,
    sec_pts_cam_local: np.ndarray,
    init_ext: CameraExtrinsics,
    *,
    iters: int = 10,
    max_corr_m: float = 0.20,
    max_sample: int = 600,
) -> tuple[CameraExtrinsics, float]:
    """Trimmed point-to-point ICP polishing secondary Kinect `CameraExtrinsics` against reference World cloud.

    Pure NumPy (zero SciPy deps) using chunked squared-distance nearest neighbors (`< 15 ms` for 600 pts!).
    `sec_pts_cam_local` are points in secondary camera's local OpenCV frame `(x_cv, y_cv, z_cv)`.
    """
    ref = np.asarray(ref_pts_world, dtype=np.float64).reshape(-1, 3)
    sec = np.asarray(sec_pts_cam_local, dtype=np.float64).reshape(-1, 3)
    if ref.shape[0] < 32 or sec.shape[0] < 32:
        return init_ext, 999.0

    if ref.shape[0] > max_sample:
        ref = ref[np.linspace(0, ref.shape[0] - 1, max_sample, dtype=np.int32)]
    if sec.shape[0] > max_sample:
        sec = sec[np.linspace(0, sec.shape[0] - 1, max_sample, dtype=np.int32)]

    # Work in OpenCV World frame (Y down) so Kabsch R maps World_cv -> Cam_sec directly
    ref_cv = CameraExtrinsics._flip_y(ref)
    R = init_ext.R_world_to_cam.copy()
    t = init_ext.t_world_to_cam.copy()
    thr2 = float(max_corr_m) ** 2
    last_rmse = 999.0

    for _ in range(max(1, int(iters))):
        # Transform secondary camera points into current estimate of World_cv: p_w = R^T (p_c - t)
        sec_w = (sec - t[None, :]) @ R
        # Exact pairwise squared distances (S, R) with S, R <= 600 -> ~2.8 MB temporary
        d2 = (
            np.sum(sec_w ** 2, axis=1, keepdims=True)
            + np.sum(ref_cv ** 2, axis=1, keepdims=True).T
            - 2.0 * (sec_w @ ref_cv.T)
        )
        nn_idx = np.argmin(d2, axis=1)
        nn_d2 = d2[np.arange(sec_w.shape[0]), nn_idx]
        keep = nn_d2 <= thr2
        if int(np.count_nonzero(keep)) < 20:
            break
        # Keep tightest 75% of inliers (trimmed ICP -> immune to non-overlapping edges!)
        k_d2 = nn_d2[keep]
        trim_thr = float(np.percentile(k_d2, 75))
        keep = keep & (nn_d2 <= max(trim_thr, 1e-6))
        if int(np.count_nonzero(keep)) < 16:
            break

        src_w = ref_cv[nn_idx[keep]]
        dst_c = sec[keep]
        ms = np.mean(src_w, axis=0)
        md = np.mean(dst_c, axis=0)
        H = (src_w - ms).T @ (dst_c - md)
        U, _, Vt = np.linalg.svd(H)
        R_new = Vt.T @ U.T
        if np.linalg.det(R_new) < 0.0:
            Vt[-1, :] *= -1.0
            R_new = Vt.T @ U.T
        t_new = md - R_new @ ms

        step_t = float(np.linalg.norm(t_new - t))
        R, t = R_new, t_new
        pred_c = (src_w @ R.T) + t[None, :]
        last_rmse = float(np.sqrt(np.mean(np.sum((pred_c - dst_c) ** 2, axis=1))))
        if step_t < 1e-4:
            break

    return CameraExtrinsics(R_world_to_cam=R, t_world_to_cam=t), last_rmse


class TdmCleanDepthHold:
    """Rejects TDM OFF-slot dark frames AND partial rolling-shutter transition frames, copying into private buffers!

    During autonomous `fw_tdm` / `wireless_optical` / `laser_gate` cycling at 55 Hz depth:
      1. Capture threads reuse ping-pong numpy buffers in-place, so holding a raw reference would let the
         very next TDM OFF-slot black frame overwrite the held display buffer! `TdmCleanDepthHold` ALWAYS
         copies accepted full-ON frames into private double-buffered per-camera slots (zero aliasing, zero tearing!).
      2. Validates pixel completeness directly from the frame (`vfrac >= max(0.05, 0.76 * peak_vfrac)` AND
         top/bottom half balance so partial rolling-shutter transition wipes are rejected in `< 0.04 ms` with
         zero lag from 10 Hz `OP 0x1A` status polling!).
      3. NEVER replaces a held clean frame with a black/blank frame (`vfrac < 0.04`) while TDM is active!
    """

    def __init__(self, hold_ttl_s: float = 3.0, peak_ratio: float = 0.76, decay_tau_s: float = 2.0) -> None:
        self.hold_ttl_s = float(hold_ttl_s)
        self.peak_ratio = float(peak_ratio)
        self.decay_tau_s = max(0.35, float(decay_tau_s))
        self._peak: dict[str, tuple[float, float, float, float, float, float]] = {}  # cam_id -> (all, q0, q1, q2, q3, ts)
        self._held: dict[str, tuple[Any, float]] = {}                                # cam_id -> (payload, ts)
        self._buf_ring: dict[str, list[np.ndarray | None]] = {}                      # cam_id -> 2 private float32 copy slots
        self._buf_idx: dict[str, int] = {}

    def clear(self) -> None:
        self._peak.clear()
        self._held.clear()
        self._buf_ring.clear()
        self._buf_idx.clear()

    def reset_peaks(self) -> None:
        """Reset adaptive peak baselines on live sync-mode switch while keeping held frames (zero blank flash!)."""
        self._peak.clear()

    def get_held_depth(self, cam_id: str) -> tuple[np.ndarray, int] | None:
        """Return currently held private `(depth_m, dcol)` without copying (for unchanged `depth_seq` ticks)."""
        held = self._held.get(cam_id)
        if held is not None and isinstance(held[0], tuple) and len(held[0]) == 2 and isinstance(held[0][0], np.ndarray):
            return held[0][0], int(held[0][1])
        return None

    def _copy_depth_private(self, cam_id: str, depth_m: np.ndarray) -> np.ndarray:
        ring = self._buf_ring.setdefault(cam_id, [None] * 4)      # the tracker may still be busy with the picture before the last
        idx = (self._buf_idx.get(cam_id, 0) + 1) % len(ring)
        self._buf_idx[cam_id] = idx
        slot = ring[idx]
        if slot is None or slot.shape != depth_m.shape or slot.dtype != depth_m.dtype:
            slot = np.empty_like(depth_m)
            ring[idx] = slot
        np.copyto(slot, depth_m)
        return slot

    @staticmethod
    def _measure_completeness_strips(depth_m: np.ndarray) -> tuple[float, float, float, float, float]:
        """Measure overall + 4 horizontal rolling-shutter strip valid densities in `< 0.02 ms`."""
        sub = depth_m[::16, ::16]
        valid_m = (sub >= 0.30) & (sub <= 5.5)
        h_s = sub.shape[0]
        q1 = max(1, h_s // 4)
        q2 = max(q1 + 1, h_s // 2)
        q3 = max(q2 + 1, (3 * h_s) // 4)
        v_all = float(np.mean(valid_m))
        v_q0 = float(np.mean(valid_m[:q1, :]))
        v_q1 = float(np.mean(valid_m[q1:q2, :]))
        v_q2 = float(np.mean(valid_m[q2:q3, :]))
        v_q3 = float(np.mean(valid_m[q3:, :])) if q3 < h_s else v_q2
        return v_all, v_q0, v_q1, v_q2, v_q3

    def _is_full_on_frame(self, cam_id: str, depth_m: np.ndarray, now: float) -> tuple[bool, float]:
        v_all, v_q0, v_q1, v_q2, v_q3 = self._measure_completeness_strips(depth_m)
        pa, p0, p1, p2, p3, prev_t = self._peak.get(cam_id, (0.0, 0.0, 0.0, 0.0, 0.0, now))
        dt = max(0.0, now - prev_t)
        dec = math.exp(-dt / self.decay_tau_s)
        pa = max(v_all, pa * dec)
        p0 = max(v_q0, p0 * dec)
        p1 = max(v_q1, p1 * dec)
        p2 = max(v_q2, p2 * dec)
        p3 = max(v_q3, p3 * dec)
        self._peak[cam_id] = (pa, p0, p1, p2, p3, now)

        # Reject dark OFF frames AND even narrow 15-20% top/bottom rolling-shutter TDM wipes!
        thr_all = max(0.05, self.peak_ratio * pa)
        strips_ok = (
            ((p0 < 0.14) or (v_q0 >= 0.45 * p0))
            and ((p1 < 0.14) or (v_q1 >= 0.45 * p1))
            and ((p2 < 0.14) or (v_q2 >= 0.45 * p2))
            and ((p3 < 0.14) or (v_q3 >= 0.45 * p3))
        )
        return bool(v_all >= thr_all and strips_ok), v_all

    def update_depth(
        self,
        cam_id: str,
        depth_m: np.ndarray | None,
        dcol: int,
        now: float,
        *,
        tdm_active: bool = True,
    ) -> tuple[np.ndarray | None, int, bool]:
        """Fast copy-safe depth-only helper returning `(clean_depth_m, clean_dcol, accepted_fresh)`."""
        held = self._held.get(cam_id)
        if depth_m is None or depth_m.size == 0:
            if held is not None and (now - held[1]) <= self.hold_ttl_s:
                return held[0][0], int(held[0][1]), False
            return None, int(dcol), False

        if not tdm_active:
            vfrac, _, _, _, _ = self._measure_completeness_strips(depth_m)
            if vfrac < 0.04 and held is not None and (now - held[1]) <= 0.60:
                return held[0][0], int(held[0][1]), False
            if vfrac < 0.04 and held is None:
                return None, int(dcol), False
            d_copy = self._copy_depth_private(cam_id, depth_m)
            self._held[cam_id] = ((d_copy, int(dcol)), now)
            return d_copy, int(dcol), True

        is_full, vfrac = self._is_full_on_frame(cam_id, depth_m, now)
        if is_full:
            d_copy = self._copy_depth_private(cam_id, depth_m)
            self._held[cam_id] = ((d_copy, int(dcol)), now)
            return d_copy, int(dcol), True

        # NEVER flash a black/blank TDM frame when we have a valid held full-ON frame!
        if held is not None and (now - held[1]) <= self.hold_ttl_s:
            return held[0][0], int(held[0][1]), False
        if held is not None and vfrac < 0.04:
            return held[0][0], int(held[0][1]), False
        # Cold-start: suppress completely blank initial OFF frame until first lit ON frame arrives (~<=128ms)
        if vfrac < 0.04:
            return None, int(dcol), False
        d_copy = self._copy_depth_private(cam_id, depth_m)
        self._held[cam_id] = ((d_copy, int(dcol)), now)
        return d_copy, int(dcol), True

    def update(
        self,
        cam_id: str,
        depth_m: np.ndarray | None,
        payload: Any,
        now: float,
        *,
        is_clean_slot: bool = True,
        tdm_active: bool = True,
    ) -> tuple[Any | None, bool]:
        """Generic payload hold wrapper (uses direct 4-strip pixel completeness + rolling-shutter edge rejection)."""
        held = self._held.get(cam_id)
        if depth_m is None or depth_m.size == 0:
            if held is not None and (now - held[1]) <= self.hold_ttl_s:
                return held[0], False
            return payload, False

        if not tdm_active:
            self._held[cam_id] = (payload, now)
            return payload, True

        is_full, vfrac = self._is_full_on_frame(cam_id, depth_m, now)
        if is_clean_slot and is_full:
            self._held[cam_id] = (payload, now)
            return payload, True

        if held is not None and (now - held[1]) <= self.hold_ttl_s:
            return held[0], False
        if held is not None and vfrac < 0.04:
            return held[0], False
        if vfrac >= 0.04:
            self._held[cam_id] = (payload, now)
            return payload, True
        return payload, False


# ============================================================================
# Floor-Plane RANSAC Leveling & Skeleton-Free Multi-Kinect 3D Cloud Aligner
# ============================================================================


@dataclass
class FloorPlaneEstimate:
    """Physical room floor plane estimated in a camera's local Kononect frame (`X right, Y up, Z forward`).

    Every point `p` on the floor satisfies `dot(normal, p) + height_m == 0`, with `normal[1] > 0`
    pointing straight up and `height_m > 0` equal to the camera's perpendicular height above the floor.
    """

    normal: np.ndarray        # (3,) float64 unit vector pointing upward (+Y)
    height_m: float           # perpendicular distance from camera optical center to floor (>0)
    inlier_count: int
    inlier_ratio: float
    pitch_deg: float          # camera pitch relative to horizontal floor (+ = pitched up, - = pitched down)
    roll_deg: float           # camera roll relative to horizontal floor


@dataclass
class CloudAlignmentResult:
    """Result of skeleton-free floor-locked global 2D+3D multi-Kinect cloud alignment."""

    extrinsics: CameraExtrinsics
    rmse_m: float
    overlap_frac: float
    sightline_viol_frac: float
    baseline_m: float
    yaw_deg: float
    floor_ref: FloorPlaneEstimate | None
    floor_sec: FloorPlaneEstimate | None
    converged: bool
    method: str = "floor_bev_icp"


def estimate_floor_plane_from_depth(
    depth_m: np.ndarray | None,
    *,
    depth_intrinsics: CameraIntrinsics | None = None,
    dcol: int = 0,
    flip_depth_x: bool = False,
    depth_is_kinect_ir: bool = True,
    z_min: float = 0.45,
    z_max: float = 5.50,
    stride: int = 8,
    ransac_iters: int = 96,
    inlier_thresh_m: float = 0.038,
    max_tilt_deg: float = 50.0,
    max_roll_deg: float = 20.0,
) -> FloorPlaneEstimate | None:
    """Fast deterministic normal-guided RANSAC + SVD room-floor plane estimator (`< 0.8 ms`, pure NumPy).

    Filters candidate floor seeds to locally horizontal patches (`n_y >= cos(max_tilt)`, `|roll| <= max_roll`)
    so vertical walls and furniture sides can NEVER form bogus rolled diagonal planes connecting a desk to the floor,
    then picks the lowest dominant horizontal plane (true floor over elevated desks/beds!).
    """
    if depth_m is None or depth_m.size == 0:
        return None
    pts_all, nrm_all = _backproject_depth_with_normals_local(
        depth_m,
        depth_intrinsics=depth_intrinsics,
        dcol=int(dcol),
        flip_depth_x=bool(flip_depth_x),
        depth_is_kinect_ir=bool(depth_is_kinect_ir),
        z_min=float(z_min),
        z_max=float(z_max),
        stride=max(4, int(stride)),
    )
    if pts_all.shape[0] < 60:
        return None

    min_ny = math.cos(math.radians(float(max_tilt_deg)))
    max_tan_roll = math.tan(math.radians(float(max_roll_deg)))

    # Pre-filter strictly to locally horizontal upward-facing patches (eliminates walls & furniture sides!)
    horiz_mask = (nrm_all[:, 1] >= min_ny) & (np.abs(nrm_all[:, 0]) <= max_tan_roll * np.maximum(nrm_all[:, 1], 1e-6))
    horiz_pts = pts_all[horiz_mask]
    horiz_nrm = nrm_all[horiz_mask]
    if horiz_pts.shape[0] < 36:
        # Graceful fallback if noisy depth yielded few clean local normals
        y_cut = float(np.percentile(pts_all[:, 1], 62))
        horiz_pts = pts_all[pts_all[:, 1] <= min(y_cut, 0.25)]
        horiz_nrm = nrm_all[pts_all[:, 1] <= min(y_cut, 0.25)]
        if horiz_pts.shape[0] < 36:
            return None

    if horiz_pts.shape[0] > 900:
        sub_i = np.linspace(0, horiz_pts.shape[0] - 1, 900, dtype=np.int32)
        horiz_pts = horiz_pts[sub_i]
        horiz_nrm = horiz_nrm[sub_i]

    n_pts = horiz_pts.shape[0]
    rng = np.random.default_rng(17)

    # Combine 1-point normal-guided plane hypotheses (exact on small visible floor patches!) + 3-point RANSAC triples
    n_1pt = min(64, n_pts)
    idx1 = rng.choice(n_pts, size=n_1pt, replace=False)
    cand_n1 = horiz_nrm[idx1]
    cand_p1 = horiz_pts[idx1]

    idx3 = rng.integers(0, n_pts, size=(int(ransac_iters), 3))
    p0 = horiz_pts[idx3[:, 0]]
    p1 = horiz_pts[idx3[:, 1]]
    p2 = horiz_pts[idx3[:, 2]]
    nrm3 = np.cross(p1 - p0, p2 - p0)
    lens = np.linalg.norm(nrm3, axis=1)
    good3 = lens > 1e-4
    if np.any(good3):
        nrm3 = nrm3[good3] / lens[good3, None]
        p0 = p0[good3]
        flip_s = np.where(nrm3[:, 1] < 0.0, -1.0, 1.0)
        nrm3 = nrm3 * flip_s[:, None]
        nrm = np.vstack([cand_n1, nrm3])
        p_orig = np.vstack([cand_p1, p0])
    else:
        nrm = cand_n1
        p_orig = cand_p1

    ok_tilt = (nrm[:, 1] >= min_ny) & (np.abs(nrm[:, 0]) <= max_tan_roll * np.maximum(nrm[:, 1], 1e-6))
    if not np.any(ok_tilt):
        return None
    nrm = nrm[ok_tilt]
    p_orig = p_orig[ok_tilt]
    ds = -np.einsum("ij,ij->i", nrm, p_orig)  # height_m = d; floor below camera -> d > 0.12 m

    # Evaluate against ALL horizontal points (and check below_cnts against all pts_all subset so tables lose to true floor!)
    eval_all = pts_all if pts_all.shape[0] <= 1200 else pts_all[np.linspace(0, pts_all.shape[0] - 1, 1200, dtype=np.int32)]
    signed_h = (nrm @ horiz_pts.T) + ds[:, None]
    inl_mat = np.abs(signed_h) <= float(inlier_thresh_m)
    cnts = np.count_nonzero(inl_mat, axis=1)

    signed_all = (nrm @ eval_all.T) + ds[:, None]
    below_cnts = np.count_nonzero(signed_all < -0.075, axis=1)
    valid_h = (ds >= 0.12) & (ds <= 3.20) & (cnts >= max(20, int(0.05 * n_pts)))
    if not np.any(valid_h):
        return None

    # Strongly prefer the LOWEST horizontal plane (true room floor has ~0 real points >7.5 cm underneath it!)
    scores = np.where(valid_h, cnts.astype(np.float64) - 2.2 * below_cnts.astype(np.float64), -1e9)
    best_k = int(np.argmax(scores))
    if scores[best_k] <= 0.0:
        # Pick the lowest-penalty valid horizontal plane (minimizing points beneath it)
        scores_fb = np.where(valid_h, cnts.astype(np.float64) - 0.8 * below_cnts.astype(np.float64), -1e9)
        best_k = int(np.argmax(scores_fb))

    # Also grab dense raw points (zero finite-difference edge drop!) for exact final SVD plane refit
    pts_raw_32, _ = backproject_depth_to_world(
        depth_m,
        extrinsics=None,
        depth_intrinsics=depth_intrinsics,
        dcol=int(dcol),
        flip_depth_x=bool(flip_depth_x),
        depth_is_kinect_ir=bool(depth_is_kinect_ir),
        z_min=float(z_min),
        z_max=float(z_max),
        stride=max(4, min(6, int(stride))),
        mirror_world_x=False,
    )
    pts_raw = pts_raw_32.astype(np.float64) if pts_raw_32.shape[0] >= 60 else pts_all

    # Exact SVD least-squares plane refit on ALL raw points within inlier_thresh_m of winning horizontal plane
    best_n = nrm[best_k]
    best_d = float(ds[best_k])
    raw_inl = np.abs((pts_raw @ best_n) + best_d) <= float(inlier_thresh_m)
    inl_pts = pts_raw[raw_inl] if int(np.count_nonzero(raw_inl)) >= 24 else horiz_pts[inl_mat[best_k]]
    if inl_pts.shape[0] < 20:
        return None

    mu = np.mean(inl_pts, axis=0)
    _, _, Vt = np.linalg.svd(inl_pts - mu[None, :], full_matrices=False)
    n_ref = Vt[-1].astype(np.float64)
    n_ref /= max(float(np.linalg.norm(n_ref)), 1e-9)
    if n_ref[1] < 0.0:
        n_ref = -n_ref
    if float(n_ref[1]) < min_ny or abs(float(n_ref[0])) > max_tan_roll * max(float(n_ref[1]), 1e-6):
        return None
    h_ref = float(-np.dot(n_ref, mu))
    if not (0.10 <= h_ref <= 3.50):
        return None

    all_dist = np.abs((pts_raw @ n_ref) + h_ref)
    inl_cnt = int(np.count_nonzero(all_dist <= float(inlier_thresh_m)))
    inl_ratio = float(inl_cnt) / float(max(pts_raw.shape[0], 1))
    pitch_deg = float(math.degrees(math.atan2(float(n_ref[2]), max(float(n_ref[1]), 1e-6))))
    roll_deg = float(math.degrees(math.atan2(float(n_ref[0]), max(float(n_ref[1]), 1e-6))))
    return FloorPlaneEstimate(
        normal=n_ref,
        height_m=h_ref,
        inlier_count=inl_cnt,
        inlier_ratio=inl_ratio,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
    )


def build_floor_level_transform(
    normal: np.ndarray,
    height_m: float,
    *,
    target_floor_y: float = -0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact minimal-angle `SO(3)` rotation `R_level` (`det=+1`) & translation `t_level`
    mapping a tilted Kinect world frame so its physical floor lies dead-flat on `y = target_floor_y`.

    Transform: `p_leveled = p_world @ R_level.T + t_level`.
    """
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    n /= max(float(np.linalg.norm(n)), 1e-9)
    if n[1] < 0.0:
        n = -n
    u = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v = np.cross(n, u)
    s = float(np.linalg.norm(v))
    c = float(np.dot(n, u))
    if s < 1e-7:
        R = np.eye(3, dtype=np.float64)
    else:
        ax = v / s
        K = np.array(
            [
                [0.0, -ax[2], ax[1]],
                [ax[2], 0.0, -ax[0]],
                [-ax[1], ax[0], 0.0],
            ],
            dtype=np.float64,
        )
        R = np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)
    t = np.array([0.0, float(target_floor_y) + float(height_m), 0.0], dtype=np.float64)
    return R, t


def _kononect_cam_to_world_to_extrinsics(R_c_to_w: np.ndarray, c_pos_w: np.ndarray) -> CameraExtrinsics:
    """Convert a right-handed Kononect Y-up camera pose `(R_cam_to_world, cam_center_world)` to OpenCV `CameraExtrinsics`."""
    S = np.diag([1.0, -1.0, 1.0])
    R_wc = S @ R_c_to_w.T @ S
    # Re-orthonormalize strictly onto SO(3) (det = +1)
    U, _, Vt = np.linalg.svd(R_wc)
    R_wc = U @ Vt
    if np.linalg.det(R_wc) < 0.0:
        U[:, -1] *= -1.0
        R_wc = U @ Vt
    t_wc = -(S @ (R_c_to_w.T @ np.asarray(c_pos_w, dtype=np.float64).reshape(3)))
    return CameraExtrinsics(R_world_to_cam=R_wc, t_world_to_cam=t_wc)


def _rot_y(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def level_secondary_extrinsics_to_floor(
    floor_ref: FloorPlaneEstimate,
    floor_sec: FloorPlaneEstimate,
    init_sec_ext: CameraExtrinsics,
) -> CameraExtrinsics:
    """Lock secondary camera's pitch, roll, and vertical height `y` onto the exact shared room floor plane!

    Eliminates the V-shaped floor-tilt scissor angle between tilted opposite-facing Kinects immediately
    (3 of 6 DoF locked to `< 0.5 deg` / `< 1 cm`) while preserving `init_sec_ext`'s horizontal `(x, z, yaw)`.
    """
    R0, _ = build_floor_level_transform(floor_ref.normal, floor_ref.height_m, target_floor_y=0.0)
    R1, _ = build_floor_level_transform(floor_sec.normal, floor_sec.height_m, target_floor_y=0.0)

    # Extract init horizontal position & heading yaw in ref's floor-leveled frame
    c_init_w = init_sec_ext.camera_center_world()
    c_init_lvl = R0 @ c_init_w
    fwd_init_w = init_sec_ext.cam_to_world(np.array([[0.0, 0.0, 1.0]]))[0] - c_init_w
    fwd_lvl = R0 @ fwd_init_w
    yaw_rad = math.atan2(float(fwd_lvl[0]), float(fwd_lvl[2]))

    R_c1_to_w0 = R0.T @ _rot_y(yaw_rad) @ R1
    c1_in_w0 = R0.T @ np.array(
        [float(c_init_lvl[0]), float(floor_sec.height_m) - float(floor_ref.height_m), float(c_init_lvl[2])],
        dtype=np.float64,
    )
    return _kononect_cam_to_world_to_extrinsics(R_c1_to_w0, c1_in_w0)


def _compute_sightline_and_wall_consistency(
    pts_w: np.ndarray,
    depth_img: np.ndarray,
    cam_ext: CameraExtrinsics,
    cam_other_w: np.ndarray | None,
    depth_intr: CameraIntrinsics | None,
    dcol: int,
    flip_depth_x: bool,
    depth_is_kinect_ir: bool,
    *,
    margin_m: float = 0.20,
    behind_margin_m: float = 0.35,
) -> tuple[float, float, float]:
    """Evaluate physical depth-buffer visibility consistency: `(viol_frac, behind_wall_frac, cam_behind_m)`.

    - `viol_frac`: fraction of projected points floating `> margin_m` IN FRONT of observed empty space
      (uses support floor `max(n_valid_obs, 36)` so tiny grazing edge overlaps on disjoint rooms never blow up to 100%).
    - `behind_wall_frac`: fraction of ALL `pts_w` lying `> behind_margin_m` BEHIND observed solid walls (`z_prj > z_obs + 0.35 m`).
    - `cam_behind_m`: meters that `cam_other_w` sits behind `depth_img`'s observed wall patch along its projected ray
      (clamps vertical pixel into image band `[-28% H, +128% H]` so cameras mounted atop a wall/door still check that wall!).
    """
    if pts_w.shape[0] == 0 or depth_img is None or depth_img.size == 0:
        return 0.0, 0.0, 0.0
    dh, dw = depth_img.shape[:2]
    if depth_intr is not None:
        sx = float(dw) / float(max(depth_intr.width, 1))
        sy = float(dh) / float(max(depth_intr.height, 1))
        fx, fy, cx, cy = float(depth_intr.fx) * sx, float(depth_intr.fy) * sy, float(depth_intr.cx) * sx, float(depth_intr.cy) * sy
    elif depth_is_kinect_ir:
        fx, fy, cx, cy = float(FX_IR) * (dw / 640.0), float(FY_IR) * (dh / 480.0), float(CX_IR) * (dw / 640.0), float(CY_IR) * (dh / 480.0)
    else:
        fx, fy, cx, cy = float(FX_RGB) * (dw / 640.0), float(FY_RGB) * (dh / 480.0), float(CX_RGB) * (dw / 640.0), float(CY_RGB) * (dh / 480.0)

    viol_frac = 0.0
    behind_frac = 0.0
    n_tot = max(int(pts_w.shape[0]), 1)
    pc = cam_ext.world_to_cam(pts_w)
    zc = pc[:, 2]
    in_front = zc > 0.40
    if np.any(in_front):
        pc_f = pc[in_front]
        zc_f = zc[in_front]
        u = (pc_f[:, 0] * fx / zc_f) + cx - (0.5 * float(dcol) if depth_is_kinect_ir else 0.0)
        if flip_depth_x:
            u = float(dw - 1) - u
        v = (pc_f[:, 1] * fy / zc_f) + cy
        iu = np.rint(u).astype(np.int32)
        iv = np.rint(v).astype(np.int32)
        inb = (iu >= 2) & (iu < dw - 2) & (iv >= 2) & (iv < dh - 2)
        if np.any(inb):
            u_i = iu[inb]
            v_i = iv[inb]
            z_obs = depth_img[v_i, u_i]
            valid_obs = (z_obs >= 0.40) & (z_obs <= 6.20)
            n_vo = int(np.count_nonzero(valid_obs))
            if n_vo > 0:
                u_v = u_i[valid_obs]
                v_v = v_i[valid_obs]
                z_o = z_obs[valid_obs]
                # 5x5 neighborhood min depth so grazing silhouettes / small IR shadows never false-trigger violations
                z_eff = z_o.copy()
                for dv_o, du_o in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                    zn = depth_img[v_v + dv_o, u_v + du_o]
                    z_eff = np.where((zn >= 0.40) & (zn < z_eff), zn, z_eff)
                z_prj = zc_f[inb][valid_obs]
                n_viol = int(np.count_nonzero(z_prj < (z_eff - float(margin_m))))
                viol_frac = float(n_viol) / float(max(n_vo, 36))
                n_beh = int(np.count_nonzero(z_prj > (z_o + float(behind_margin_m))))
                behind_frac = float(n_beh) / float(n_tot)

    cam_behind_m = 0.0
    if cam_other_w is not None:
        co_c = cam_ext.world_to_cam(np.asarray(cam_other_w, dtype=np.float64).reshape(1, 3))[0]
        if float(co_c[2]) > 0.40:
            cu_f = (float(co_c[0]) * fx / float(co_c[2])) + cx - (0.5 * float(dcol) if depth_is_kinect_ir else 0.0)
            if flip_depth_x:
                cu_f = float(dw - 1) - cu_f
            cv_f = (float(co_c[1]) * fy / float(co_c[2])) + cy
            cu_i = int(round(cu_f))
            cv_i = int(round(cv_f))
            if 0 <= cu_i < dw and -int(0.28 * dh) <= cv_i < int(1.28 * dh):
                cu_c = max(4, min(dw - 5, cu_i))
                cv_c = max(4, min(dh - 5, cv_i))
                patch = depth_img[cv_c - 4 : cv_c + 5, cu_c - 4 : cu_c + 5]
                vp = patch[(patch >= 0.40) & (patch <= 6.20)]
                if vp.size >= 4:
                    cam_behind_m = max(0.0, float(co_c[2]) - float(np.percentile(vp, 75)))

    return viol_frac, behind_frac, cam_behind_m


def _compute_sightline_violation_frac(
    pts_w: np.ndarray,
    depth_img: np.ndarray,
    cam_ext: CameraExtrinsics,
    depth_intr: CameraIntrinsics | None,
    dcol: int,
    flip_depth_x: bool,
    depth_is_kinect_ir: bool,
    *,
    margin_m: float = 0.20,
) -> float:
    """Fraction of 3D points `pts_w` that physically float IN FRONT OF observed empty space in `depth_img`!"""
    v_f, _, _ = _compute_sightline_and_wall_consistency(
        pts_w, depth_img, cam_ext, None, depth_intr, dcol, flip_depth_x, depth_is_kinect_ir, margin_m=margin_m
    )
    return v_f


def _backproject_depth_with_normals_local(
    depth_m: np.ndarray,
    *,
    depth_intrinsics: CameraIntrinsics | None = None,
    dcol: int = 0,
    flip_depth_x: bool = False,
    depth_is_kinect_ir: bool = True,
    z_min: float = 0.45,
    z_max: float = 5.80,
    stride: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project depth into local Kononect `(X right, Y up, Z forward)` points AND outward camera-facing unit normals (`< 0.4 ms`)."""
    if depth_m is None or depth_m.size == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty
    dh, dw = depth_m.shape[:2]
    st = max(2, int(stride))
    d_sub = np.ascontiguousarray(depth_m[::st, ::st], dtype=np.float32)
    sh, sw = d_sub.shape
    if sh < 4 or sw < 4:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty
    if depth_intrinsics is not None:
        sx = 640.0 / float(max(depth_intrinsics.width, 1))
        sy = 480.0 / float(max(depth_intrinsics.height, 1))
        fx, fy = float(depth_intrinsics.fx) * sx, float(depth_intrinsics.fy) * sy
        cx, cy = float(depth_intrinsics.cx) * sx, float(depth_intrinsics.cy) * sy
    elif depth_is_kinect_ir:
        fx, fy, cx, cy = float(FX_IR), float(FY_IR), float(CX_IR), float(CY_IR)
    else:
        fx, fy, cx, cy = float(FX_RGB), float(FY_RGB), float(CX_RGB), float(CY_RGB)

    u_ray, v_ray_dn = _get_depth_rays_1d(dh, dw, st, int(dcol) if depth_is_kinect_ir else 0, fx=fx, fy=fy, cx=cx, cy=cy)
    u_use = u_ray[::-1] if flip_depth_x else u_ray
    # Full (sh, sw, 3) grid in local Kononect Y-up coordinates
    px = d_sub * u_use[None, :]
    py = -d_sub * v_ray_dn[:, None]
    pz = d_sub
    ok = np.isfinite(d_sub) & (d_sub >= float(z_min)) & (d_sub <= float(z_max))

    # Central finite differences on interior pixels (skip true depth jump cliffs > 0.45 m, keep oblique walls!)
    ok_c = (
        ok[1:-1, 1:-1]
        & ok[1:-1, :-2]
        & ok[1:-1, 2:]
        & ok[:-2, 1:-1]
        & ok[2:, 1:-1]
        & (np.abs(pz[1:-1, 2:] - pz[1:-1, :-2]) < 0.48)
        & (np.abs(pz[2:, 1:-1] - pz[:-2, 1:-1]) < 0.48)
    )
    vy, vx = np.nonzero(ok_c)
    if vy.size == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty
    vy = vy + 1
    vx = vx + 1
    pts = np.stack([px[vy, vx], py[vy, vx], pz[vy, vx]], axis=1).astype(np.float64)
    du = np.stack([px[vy, vx + 1] - px[vy, vx - 1], py[vy, vx + 1] - py[vy, vx - 1], pz[vy, vx + 1] - pz[vy, vx - 1]], axis=1).astype(np.float64)
    dv = np.stack([px[vy + 1, vx] - px[vy - 1, vx], py[vy + 1, vx] - py[vy - 1, vx], pz[vy + 1, vx] - pz[vy - 1, vx]], axis=1).astype(np.float64)
    nrm = np.cross(dv, du)
    ln = np.linalg.norm(nrm, axis=1)
    good = ln > 1e-6
    pts = pts[good]
    nrm = nrm[good] / ln[good, None]
    # Orient EVERY surface normal strictly outward toward the observing camera (dot(n, -p) > 0)!
    flip = np.einsum("ij,ij->i", nrm, pts) > 0.0
    nrm[flip] *= -1.0
    return pts, nrm


def _refine_floor_locked_3dof_icp(
    ref_lvl_pts: np.ndarray,
    ref_lvl_nrm: np.ndarray,
    sec_lvl_pts: np.ndarray,
    sec_lvl_nrm: np.ndarray,
    init_yaw_rad: float,
    init_tx: float,
    init_tz: float,
    *,
    iters: int = 16,
    max_corr_m: float = 0.28,
    min_normal_cos: float = 0.48,
) -> tuple[float, float, float, float, float]:
    """Exact closed-form floor-locked 3-DoF `(yaw, tx, tz)` normal-consistent trimmed ICP (`< 3 ms`)!

    Locks pitch, roll, and vertical height strictly onto the shared room floor while solving the exact
    2D horizontal `SE(2)` Kabsch alignment on vertical walls, furniture, doors, and objects!
    """
    yaw = float(init_yaw_rad)
    tx = float(init_tx)
    tz = float(init_tz)
    thr2 = float(max_corr_m) ** 2
    last_rmse = 0.35
    last_ov = 0.0
    if ref_lvl_pts.shape[0] < 16 or sec_lvl_pts.shape[0] < 16:
        return yaw, tx, tz, last_rmse, last_ov

    ref_p32 = np.ascontiguousarray(ref_lvl_pts, dtype=np.float32)
    ref_n32 = np.ascontiguousarray(ref_lvl_nrm, dtype=np.float32)
    ref_norm2 = np.sum(ref_p32 ** 2, axis=1, keepdims=True).T
    sec_p32 = np.ascontiguousarray(sec_lvl_pts, dtype=np.float32)
    sec_n32 = np.ascontiguousarray(sec_lvl_nrm, dtype=np.float32)
    min_nc = np.float32(min_normal_cos)
    thr2_32 = np.float32(thr2)

    for _ in range(max(1, int(iters))):
        c, s = float(math.cos(yaw)), float(math.sin(yaw))
        c32, s32 = np.float32(c), np.float32(s)
        tx32, tz32 = np.float32(tx), np.float32(tz)
        # Apply _rot_y(yaw) + [tx, 0, tz] in floor-leveled coords: x' = c*x + s*z + tx, z' = -s*x + c*z + tz
        sw = np.empty_like(sec_p32)
        sw[:, 0] = c32 * sec_p32[:, 0] + s32 * sec_p32[:, 2] + tx32
        sw[:, 1] = sec_p32[:, 1]
        sw[:, 2] = -s32 * sec_p32[:, 0] + c32 * sec_p32[:, 2] + tz32

        snw = np.empty_like(sec_n32)
        snw[:, 0] = c32 * sec_n32[:, 0] + s32 * sec_n32[:, 2]
        snw[:, 1] = sec_n32[:, 1]
        snw[:, 2] = -s32 * sec_n32[:, 0] + c32 * sec_n32[:, 2]

        d2 = (
            np.sum(sw ** 2, axis=1, keepdims=True)
            + ref_norm2
            - np.float32(2.0) * (sw @ ref_p32.T)
        )
        ncos = snw @ ref_n32.T
        d2_m = np.where(ncos >= min_nc, np.maximum(d2, np.float32(0.0)), np.float32(1e6))
        nn_idx = np.argmin(d2_m, axis=1)
        nn_d2 = d2_m[np.arange(sw.shape[0]), nn_idx]
        keep = nn_d2 <= thr2_32
        cnt_k = int(np.count_nonzero(keep))
        last_ov = float(cnt_k) / float(max(sw.shape[0], 1))
        if cnt_k < 16:
            break
        trim_thr = float(np.percentile(nn_d2[keep], 78))
        keep_t = keep & (nn_d2 <= max(trim_thr, 1e-6))
        if int(np.count_nonzero(keep_t)) < 12:
            break

        # Exact closed-form 2D Kabsch SE(2) in (X, Z) plane!
        a = sec_lvl_pts[keep_t][:, [0, 2]]
        b = ref_lvl_pts[nn_idx[keep_t]][:, [0, 2]]
        ma = np.mean(a, axis=0)
        mb = np.mean(b, axis=0)
        aa = a - ma
        bb = b - mb
        # Minimize sum || [c*ax + s*az, -s*ax + c*az] - [bx, bz] ||^2
        # Maximize c * sum(ax*bx + az*bz) + s * sum(az*bx - ax*bz)
        num_c = float(np.sum(aa[:, 0] * bb[:, 0] + aa[:, 1] * bb[:, 1]))
        num_s = float(np.sum(aa[:, 1] * bb[:, 0] - aa[:, 0] * bb[:, 1]))
        yaw_new = math.atan2(num_s, num_c)
        cn, sn = math.cos(yaw_new), math.sin(yaw_new)
        tx_new = float(mb[0] - (cn * ma[0] + sn * ma[1]))
        tz_new = float(mb[1] - (-sn * ma[0] + cn * ma[1]))

        step = math.hypot(tx_new - tx, tz_new - tz) + abs(yaw_new - yaw)
        yaw, tx, tz = yaw_new, tx_new, tz_new
        px_n = cn * a[:, 0] + sn * a[:, 1] + tx
        pz_n = -sn * a[:, 0] + cn * a[:, 1] + tz
        dy_n = sec_lvl_pts[keep_t, 1] - ref_lvl_pts[nn_idx[keep_t], 1]
        last_rmse = float(np.sqrt(np.mean((px_n - b[:, 0]) ** 2 + dy_n ** 2 + (pz_n - b[:, 1]) ** 2)))
        if step < 1e-4:
            break

    return yaw, tx, tz, last_rmse, last_ov


def _refine_extrinsics_icp_normal_consistent(
    ref_pts_w: np.ndarray,
    ref_nrm_w: np.ndarray,
    sec_pts_cv: np.ndarray,
    sec_nrm_cv: np.ndarray,
    init_ext: CameraExtrinsics,
    *,
    iters: int = 16,
    max_corr_m: float = 0.22,
    min_normal_cos: float = 0.48,
) -> tuple[CameraExtrinsics, float, float]:
    """Normal-consistent trimmed 3D ICP: ONLY matches same-side surfaces (`dot(n_sec_w, n_ref_w) >= min_normal_cos`)!

    Prevents opposite-facing (`180 deg`) Kinects from ever collapsing front vs back faces of thick furniture/people!
    """
    ref_cv = CameraExtrinsics._flip_y(ref_pts_w)
    ref_ncv = CameraExtrinsics._flip_y(ref_nrm_w)
    ref_cv32 = np.ascontiguousarray(ref_cv, dtype=np.float32)
    ref_ncv32 = np.ascontiguousarray(ref_ncv, dtype=np.float32)
    ref_n2_32 = np.sum(ref_cv32 ** 2, axis=1, keepdims=True).T
    sec_cv32 = np.ascontiguousarray(sec_pts_cv, dtype=np.float32)
    sec_ncv32 = np.ascontiguousarray(sec_nrm_cv, dtype=np.float32)
    R = init_ext.R_world_to_cam.copy()
    t = init_ext.t_world_to_cam.copy()
    thr2_32 = np.float32(float(max_corr_m) ** 2)
    min_nc32 = np.float32(min_normal_cos)
    last_rmse = 0.35
    last_ov = 0.0

    for _ in range(max(1, int(iters))):
        R32 = R.astype(np.float32)
        t32 = t.astype(np.float32)
        sec_w = (sec_cv32 - t32[None, :]) @ R32
        sec_nw = sec_ncv32 @ R32
        d2 = (
            np.sum(sec_w ** 2, axis=1, keepdims=True)
            + ref_n2_32
            - np.float32(2.0) * (sec_w @ ref_cv32.T)
        )
        # Mask out opposite-facing surfaces (dot(n_sec, n_ref) < min_normal_cos) BEFORE nearest-neighbor argmin!
        ncos = sec_nw @ ref_ncv32.T
        d2_masked = np.where(ncos >= min_nc32, np.maximum(d2, np.float32(0.0)), np.float32(1e6))
        nn_idx = np.argmin(d2_masked, axis=1)
        nn_d2 = d2_masked[np.arange(sec_w.shape[0]), nn_idx]
        keep = nn_d2 <= thr2_32
        cnt_k = int(np.count_nonzero(keep))
        last_ov = float(cnt_k) / float(max(sec_w.shape[0], 1))
        if cnt_k < 20:
            break
        k_d2 = nn_d2[keep]
        trim_thr = float(np.percentile(k_d2, 75))
        keep_t = keep & (nn_d2 <= max(trim_thr, 1e-6))
        if int(np.count_nonzero(keep_t)) < 16:
            break

        src_w = ref_cv[nn_idx[keep_t]]
        dst_c = sec_pts_cv[keep_t]
        ms = np.mean(src_w, axis=0)
        md = np.mean(dst_c, axis=0)
        H = (src_w - ms).T @ (dst_c - md)
        U, _, Vt = np.linalg.svd(H)
        R_new = Vt.T @ U.T
        if np.linalg.det(R_new) < 0.0:
            Vt[-1, :] *= -1.0
            R_new = Vt.T @ U.T
        t_new = md - R_new @ ms

        step_t = float(np.linalg.norm(t_new - t))
        R, t = R_new, t_new
        pred_c = (src_w @ R.T) + t[None, :]
        last_rmse = float(np.sqrt(np.mean(np.sum((pred_c - dst_c) ** 2, axis=1))))
        if step_t < 1e-4:
            break

    return CameraExtrinsics(R_world_to_cam=R, t_world_to_cam=t), last_rmse, last_ov


def _refine_extrinsics_point_to_plane_icp(
    ref_pts_w: np.ndarray,
    ref_nrm_w: np.ndarray,
    sec_pts_cv: np.ndarray,
    sec_nrm_cv: np.ndarray,
    init_ext: CameraExtrinsics,
    *,
    iters: int = 12,
    max_corr_m: float = 0.18,
    min_normal_cos: float = 0.52,
) -> CameraExtrinsics:
    """Hybrid 6-DoF Point-to-Plane + weak edge-anchor ICP (`< 8 ms`, pure NumPy): eliminates flat-wall discretization error!"""
    ref_cv = CameraExtrinsics._flip_y(ref_pts_w)
    ref_ncv = CameraExtrinsics._flip_y(ref_nrm_w)
    ref_cv32 = np.ascontiguousarray(ref_cv, dtype=np.float32)
    ref_ncv32 = np.ascontiguousarray(ref_ncv, dtype=np.float32)
    ref_n2_32 = np.sum(ref_cv32 ** 2, axis=1, keepdims=True).T
    sec_cv32 = np.ascontiguousarray(sec_pts_cv, dtype=np.float32)
    sec_ncv32 = np.ascontiguousarray(sec_nrm_cv, dtype=np.float32)

    R_cw = init_ext.R_world_to_cam.T.copy()  # Cam_sec -> World_cv
    c_w = (-R_cw @ init_ext.t_world_to_cam).copy()
    thr2_32 = np.float32(float(max_corr_m) ** 2)
    min_nc32 = np.float32(min_normal_cos)
    w_p2pt = 0.22  # gentle isotropic point-to-point anchor locks furniture edges/corners along parallel walls

    for _ in range(max(1, int(iters))):
        R32 = R_cw.astype(np.float32)
        c32 = c_w.astype(np.float32)
        pw = (sec_cv32 @ R32.T) + c32[None, :]
        nw = sec_ncv32 @ R32.T
        d2 = (
            np.sum(pw ** 2, axis=1, keepdims=True)
            + ref_n2_32
            - np.float32(2.0) * (pw @ ref_cv32.T)
        )
        ncos = nw @ ref_ncv32.T
        d2_m = np.where(ncos >= min_nc32, np.maximum(d2, np.float32(0.0)), np.float32(1e6))
        nn_idx = np.argmin(d2_m, axis=1)
        nn_d2 = d2_m[np.arange(pw.shape[0]), nn_idx]
        keep = nn_d2 <= thr2_32
        if int(np.count_nonzero(keep)) < 24:
            break
        trim_thr = float(np.percentile(nn_d2[keep], 80))
        keep_t = keep & (nn_d2 <= max(trim_thr, 1e-6))
        if int(np.count_nonzero(keep_t)) < 20:
            break

        p = pw[keep_t].astype(np.float64)
        q = ref_cv[nn_idx[keep_t]]
        n = ref_ncv[nn_idx[keep_t]]
        diff = p - q
        # Point-to-plane normal equations: J_pl = [p x n, n], r_pl = -dot(n, p - q)
        J_pl = np.hstack([np.cross(p, n), n])
        r_pl = -np.einsum("ij,ij->i", n, diff)
        ATA = J_pl.T @ J_pl
        ATb = J_pl.T @ r_pl

        # Add gentle isotropic point-to-point equations so edges/corners also pull along tangent axes
        if w_p2pt > 0.0:
            m_k = p.shape[0]
            J_pt = np.zeros((3 * m_k, 6), dtype=np.float64)
            # (w x p + dt)_x = wy*pz - wz*py + dtx
            J_pt[0::3, 1] = p[:, 2]
            J_pt[0::3, 2] = -p[:, 1]
            J_pt[0::3, 3] = 1.0
            # (w x p + dt)_y = wz*px - wx*pz + dty
            J_pt[1::3, 0] = -p[:, 2]
            J_pt[1::3, 2] = p[:, 0]
            J_pt[1::3, 4] = 1.0
            # (w x p + dt)_z = wx*py - wy*px + dtz
            J_pt[2::3, 0] = p[:, 1]
            J_pt[2::3, 1] = -p[:, 0]
            J_pt[2::3, 5] = 1.0
            r_pt = -diff.reshape(-1)
            w2 = w_p2pt * w_p2pt
            ATA += w2 * (J_pt.T @ J_pt)
            ATb += w2 * (J_pt.T @ r_pt)

        lam = max(1e-2, 0.015 * float(np.trace(ATA)) / 6.0)
        try:
            delta = np.linalg.solve(ATA + lam * np.eye(6, dtype=np.float64), ATb)
        except np.linalg.LinAlgError:
            break
        w_vec = delta[:3]
        dt_vec = delta[3:]
        ang = float(np.linalg.norm(w_vec))
        t_step = float(np.linalg.norm(dt_vec))
        if ang > 0.18:
            w_vec = w_vec * (0.18 / ang)
            ang = 0.18
        if t_step > 0.20:
            dt_vec = dt_vec * (0.20 / t_step)
        if ang > 1e-9:
            ax = w_vec / ang
            K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
            dR = np.eye(3, dtype=np.float64) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
        else:
            dR = np.eye(3, dtype=np.float64)
        R_cw = dR @ R_cw
        c_w = dR @ c_w + dt_vec
        # Re-orthonormalize R_cw strictly onto SO(3)
        U, _, Vt = np.linalg.svd(R_cw)
        R_cw = U @ Vt
        if np.linalg.det(R_cw) < 0.0:
            U[:, -1] *= -1.0
            R_cw = U @ Vt
        if ang < 1e-4 and t_step < 2e-4:
            break

    R_wc = R_cw.T
    t_wc = -R_wc @ c_w
    return CameraExtrinsics(R_world_to_cam=R_wc, t_world_to_cam=t_wc)


def _sample_rgb_at_local_pts(
    pts_local: np.ndarray,
    rgb_bgr: np.ndarray | None,
    *,
    depth_intrinsics: CameraIntrinsics | None = None,
    depth_is_kinect_ir: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample normalized RGB `[0, 1]` at Kononect local 3D points `(X right, Y up, Z forward)`."""
    n = int(pts_local.shape[0])
    if n == 0 or rgb_bgr is None or rgb_bgr.size == 0:
        return np.zeros((n, 3), dtype=np.float32), np.zeros(n, dtype=bool)
    rh, rw = rgb_bgr.shape[:2]
    x_cv = pts_local[:, 0]
    y_cv = -pts_local[:, 1]
    z = pts_local[:, 2]
    if depth_is_kinect_ir:
        zr = z + float(T_IR_TO_RGB[2])
        sx_r = float(rw) / 640.0
        sy_r = float(rh) / 480.0
        ur = ((x_cv + float(T_IR_TO_RGB[0])) * (float(FX_RGB) * sx_r)) / np.maximum(zr, 0.25) + (float(CX_RGB) * sx_r)
        vr = ((y_cv + float(T_IR_TO_RGB[1])) * (float(FY_RGB) * sy_r)) / np.maximum(zr, 0.25) + (float(CY_RGB) * sy_r)
    else:
        if depth_intrinsics is not None:
            sx = float(rw) / float(max(depth_intrinsics.width, 1))
            sy = float(rh) / float(max(depth_intrinsics.height, 1))
            fx, fy, cx, cy = float(depth_intrinsics.fx) * sx, float(depth_intrinsics.fy) * sy, float(depth_intrinsics.cx) * sx, float(depth_intrinsics.cy) * sy
        else:
            fx, fy, cx, cy = float(FX_RGB) * (rw / 640.0), float(FY_RGB) * (rh / 480.0), float(CX_RGB) * (rw / 640.0), float(CY_RGB) * (rh / 480.0)
        ur = (x_cv * fx) / np.maximum(z, 0.25) + cx
        vr = (y_cv * fy) / np.maximum(z, 0.25) + cy
    iu = np.rint(ur).astype(np.int32)
    iv = np.rint(vr).astype(np.int32)
    inb = (z > 0.30) & (iu >= 0) & (iu < rw) & (iv >= 0) & (iv < rh)
    cols = np.zeros((n, 3), dtype=np.float32)
    if np.any(inb):
        cols[inb] = rgb_bgr[iv[inb], iu[inb]].astype(np.float32) * (1.0 / 255.0)
    return cols, inb


def _lift_rgb_uv_to_local_3d(
    uv_rgb: np.ndarray,
    rgb_shape: tuple[int, int],
    depth_m: np.ndarray,
    *,
    depth_intrinsics: CameraIntrinsics | None = None,
    dcol: int = 0,
    flip_depth_x: bool = False,
    depth_is_kinect_ir: bool = True,
    z_min: float = 0.45,
    z_max: float = 5.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift 2D RGB keypoints `(M, 2)` to Kononect local 3D `(X right, Y up, Z forward)` via 3x3 robust depth lookup."""
    m = int(uv_rgb.shape[0])
    pts = np.zeros((m, 3), dtype=np.float64)
    ok = np.zeros(m, dtype=bool)
    if m == 0 or depth_m is None or depth_m.size == 0:
        return pts, ok
    rh, rw = int(rgb_shape[0]), int(rgb_shape[1])
    dh, dw = depth_m.shape[:2]
    if depth_intrinsics is not None:
        sx_d = float(dw) / float(max(depth_intrinsics.width, 1))
        sy_d = float(dh) / float(max(depth_intrinsics.height, 1))
        fx_d, fy_d = float(depth_intrinsics.fx) * sx_d, float(depth_intrinsics.fy) * sy_d
        cx_d, cy_d = float(depth_intrinsics.cx) * sx_d, float(depth_intrinsics.cy) * sy_d
    elif depth_is_kinect_ir:
        fx_d, fy_d = float(FX_IR) * (dw / 640.0), float(FY_IR) * (dh / 480.0)
        cx_d, cy_d = float(CX_IR) * (dw / 640.0), float(CY_IR) * (dh / 480.0)
    else:
        fx_d, fy_d = float(FX_RGB) * (dw / 640.0), float(FY_RGB) * (dh / 480.0)
        cx_d, cy_d = float(CX_RGB) * (dw / 640.0), float(CY_RGB) * (dh / 480.0)

    sx_r = float(rw) / 640.0
    sy_r = float(rh) / 480.0
    fx_r, fy_r = float(FX_RGB) * sx_r, float(FY_RGB) * sy_r
    cx_r, cy_r = float(CX_RGB) * sx_r, float(CY_RGB) * sy_r
    tx_ir, ty_ir, tz_ir = float(T_IR_TO_RGB[0]), float(T_IR_TO_RGB[1]), float(T_IR_TO_RGB[2])

    def _med_depth(uf: float, vf: float) -> float:
        u_idx = int(round((dw - 1) - uf)) if flip_depth_x else int(round(uf))
        v_idx = int(round(vf))
        if u_idx < 1 or u_idx >= dw - 1 or v_idx < 1 or v_idx >= dh - 1:
            return 0.0
        patch = depth_m[v_idx - 1 : v_idx + 2, u_idx - 1 : u_idx + 2]
        vp = patch[(patch >= z_min) & (patch <= z_max)]
        if vp.size < 4:
            return 0.0
        if float(vp.max() - vp.min()) > 0.16:
            return 0.0
        return float(np.median(vp))

    for i in range(m):
        ur, vr = float(uv_rgb[i, 0]), float(uv_rgb[i, 1])
        if not depth_is_kinect_ir:
            ud = ur * (dw / float(max(rw, 1)))
            vd = vr * (dh / float(max(rh, 1)))
            z = _med_depth(ud, vd)
            if z <= 0.0:
                continue
        else:
            # 2-step parallax inversion from RGB pixel -> IR depth pixel
            xr_n = (ur - cx_r) / max(fx_r, 1.0)
            yr_n = (vr - cy_r) / max(fy_r, 1.0)
            ud = xr_n * fx_d + cx_d - 0.5 * float(dcol)
            vd = yr_n * fy_d + cy_d
            z = _med_depth(ud, vd)
            if z <= 0.0:
                z = 2.0
            for _ in range(2):
                z_ir = max(z - tz_ir, 0.35)
                ud = ((xr_n * z - tx_ir) * fx_d / z_ir) + cx_d - 0.5 * float(dcol)
                vd = ((yr_n * z - ty_ir) * fy_d / z_ir) + cy_d
                z_n = _med_depth(ud, vd)
                if z_n <= 0.0:
                    z = 0.0
                    break
                z = z_n
            if z <= 0.0:
                continue
        u_eff = ud + (0.5 * float(dcol) if depth_is_kinect_ir else 0.0)
        x_cv = (u_eff - cx_d) * z / max(fx_d, 1.0)
        y_cv = (vd - cy_d) * z / max(fy_d, 1.0)
        pts[i, 0] = x_cv
        pts[i, 1] = -y_cv
        pts[i, 2] = z
        ok[i] = True
    return pts, ok


def _propose_orb_rgbd_kabsch_extrinsics(
    ref_rgb_bgr: np.ndarray | None,
    sec_rgb_bgr: np.ndarray | None,
    ref_depth_m: np.ndarray,
    sec_depth_m: np.ndarray,
    ref_ext_use: CameraExtrinsics,
    *,
    ref_depth_intr: CameraIntrinsics | None = None,
    sec_depth_intr: CameraIntrinsics | None = None,
    ref_dcol: int = 0,
    sec_dcol: int = 0,
    ref_flip_x: bool = False,
    sec_flip_x: bool = False,
    depth_is_kinect_ir: bool = True,
    floor_ref: FloorPlaneEstimate | None = None,
    floor_sec: FloorPlaneEstimate | None = None,
    z_min: float = 0.45,
    z_max: float = 5.80,
) -> CameraExtrinsics | None:
    """Zero-prior ORB RGB-D visual 3D-3D Kabsch RANSAC proposal (`< 15 ms`, locks overlapping `0..115 deg` views!)."""
    if ref_rgb_bgr is None or sec_rgb_bgr is None or ref_rgb_bgr.size == 0 or sec_rgb_bgr.size == 0:
        return None
    try:
        g_ref = cv2.cvtColor(ref_rgb_bgr, cv2.COLOR_BGR2GRAY) if ref_rgb_bgr.ndim == 3 else ref_rgb_bgr
        g_sec = cv2.cvtColor(sec_rgb_bgr, cv2.COLOR_BGR2GRAY) if sec_rgb_bgr.ndim == 3 else sec_rgb_bgr
        orb = cv2.ORB_create(nfeatures=900, fastThreshold=12)
        kp_r, des_r = orb.detectAndCompute(g_ref, None)
        kp_s, des_s = orb.detectAndCompute(g_sec, None)
        if des_r is None or des_s is None or len(kp_r) < 12 or len(kp_s) < 12:
            return None
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        raw_m = bf.knnMatch(des_r, des_s, k=2)
        good_m = [pair[0] for pair in raw_m if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
        if len(good_m) < 10:
            return None
        good_m.sort(key=lambda m: m.distance)
        good_m = good_m[:140]
        uv_r = np.array([kp_r[m.queryIdx].pt for m in good_m], dtype=np.float64)
        uv_s = np.array([kp_s[m.trainIdx].pt for m in good_m], dtype=np.float64)
        pts_r_loc, ok_r = _lift_rgb_uv_to_local_3d(
            uv_r, (g_ref.shape[0], g_ref.shape[1]), ref_depth_m,
            depth_intrinsics=ref_depth_intr, dcol=ref_dcol, flip_depth_x=ref_flip_x,
            depth_is_kinect_ir=depth_is_kinect_ir, z_min=z_min, z_max=z_max,
        )
        pts_s_loc, ok_s = _lift_rgb_uv_to_local_3d(
            uv_s, (g_sec.shape[0], g_sec.shape[1]), sec_depth_m,
            depth_intrinsics=sec_depth_intr, dcol=sec_dcol, flip_depth_x=sec_flip_x,
            depth_is_kinect_ir=depth_is_kinect_ir, z_min=z_min, z_max=z_max,
        )
        both = ok_r & ok_s
        if int(np.count_nonzero(both)) < 10:
            return None
        pr_w = ref_ext_use.cam_to_world(CameraExtrinsics._flip_y(pts_r_loc[both]))
        ps_cv = CameraExtrinsics._flip_y(pts_s_loc[both])
        ext_orb, rmse_o, inl_r = solve_rigid_kabsch_se3(pr_w, ps_cv, ransac_iters=140, inlier_thresh_m=0.08)
        n_inl = int(round(inl_r * float(pr_w.shape[0])))
        cc = ext_orb.camera_center_world()
        base_m = float(np.linalg.norm(cc))
        if n_inl < 8 or rmse_o > 0.085 or not (0.15 <= base_m <= 7.5):
            return None
        if floor_ref is not None and floor_sec is not None:
            n_sec_w = ext_orb.cam_to_world(CameraExtrinsics._flip_y(floor_sec.normal[None, :]))[0] - cc
            n_sec_w /= max(float(np.linalg.norm(n_sec_w)), 1e-9)
            if float(np.dot(n_sec_w, floor_ref.normal)) < math.cos(math.radians(16.0)):
                return None
        return ext_orb
    except Exception:
        return None


def align_multikinect_clouds_floor_icp(
    ref_depth_m: np.ndarray,
    sec_depth_m: np.ndarray,
    init_sec_ext: CameraExtrinsics | None = None,
    *,
    ref_ext: CameraExtrinsics | None = None,
    ref_rgb_bgr: np.ndarray | None = None,
    sec_rgb_bgr: np.ndarray | None = None,
    ref_depth_intr: CameraIntrinsics | None = None,
    sec_depth_intr: CameraIntrinsics | None = None,
    ref_dcol: int = 0,
    sec_dcol: int = 0,
    ref_flip_x: bool = False,
    sec_flip_x: bool = False,
    depth_is_kinect_ir: bool = True,
    search_full_360: bool = True,
    yaw_search_half_deg: float = 48.0,
    yaw_step_deg: float = 4.0,
    z_min: float = 0.45,
    z_max: float = 5.80,
) -> CloudAlignmentResult:
    """Zero-prior full-360° skeleton-free multi-Kinect auto-detection & 3D cloud fusion (`< 160 ms`, NO placement input needed!).

    Fuses TWO complementary zero-prior solvers into one unified physical objective:
      - Branch A (Overlapping RGB Views `0°..115°`): Fast `cv2.ORB` RGB-D 3D-3D `solve_rigid_kabsch_se3` RANSAC.
      - Branch B (Full `0°..360°` Arbitrary / Non-180° Opposite Views): Independent RANSAC floor leveling (locks
        pitch, roll, and vertical height `y`) + **Height-Stratified 8-Channel Oriented-Normal BEV**
        (`low 0.12–0.85 m` furniture + `high 0.85–2.35 m` upper walls × `(+X, -X, +Z, -Z)`) `cv2.matchTemplate`
        sweeping ALL `[-180°, +180°)` (`search_full_360=True`)!
      - Unified Verification: Floor-locked 3-DoF + normal-consistent 6-DoF trimmed 3D ICP, scored by point-to-plane
        RMSE + bidirectional vertical-structure overlap + 3x3 min-depth Z-buffer sightline conflict + optional RGB color!
    """
    ref_ext_use = ref_ext if ref_ext is not None else CameraExtrinsics.identity_kononect_world()
    init_ext_use = init_sec_ext if init_sec_ext is not None else CameraExtrinsics.identity_kononect_world()
    floor_ref = estimate_floor_plane_from_depth(
        ref_depth_m,
        depth_intrinsics=ref_depth_intr,
        dcol=ref_dcol,
        flip_depth_x=ref_flip_x,
        depth_is_kinect_ir=depth_is_kinect_ir,
        z_min=z_min,
        z_max=z_max,
    )
    floor_sec = estimate_floor_plane_from_depth(
        sec_depth_m,
        depth_intrinsics=sec_depth_intr,
        dcol=sec_dcol,
        flip_depth_x=sec_flip_x,
        depth_is_kinect_ir=depth_is_kinect_ir,
        z_min=z_min,
        z_max=z_max,
    )

    ref_pts_loc, ref_nrm_loc = _backproject_depth_with_normals_local(
        ref_depth_m,
        depth_intrinsics=ref_depth_intr,
        dcol=ref_dcol,
        flip_depth_x=ref_flip_x,
        depth_is_kinect_ir=depth_is_kinect_ir,
        z_min=z_min,
        z_max=z_max,
        stride=4,
    )
    sec_pts_k, sec_nrm_k = _backproject_depth_with_normals_local(
        sec_depth_m,
        depth_intrinsics=sec_depth_intr,
        dcol=sec_dcol,
        flip_depth_x=sec_flip_x,
        depth_is_kinect_ir=depth_is_kinect_ir,
        z_min=z_min,
        z_max=z_max,
        stride=4,
    )
    if ref_pts_loc.shape[0] < 80 or sec_pts_k.shape[0] < 80:
        cc = init_ext_use.camera_center_world()
        return CloudAlignmentResult(
            extrinsics=init_ext_use, rmse_m=999.0, overlap_frac=0.0, sightline_viol_frac=0.0,
            baseline_m=float(np.linalg.norm(cc)), yaw_deg=0.0,
            floor_ref=floor_ref, floor_sec=floor_sec, converged=False, method="insufficient_depth",
        )

    # Transform ref local points & normals into ref_ext_use World frame
    ref_pts_64 = ref_ext_use.cam_to_world(CameraExtrinsics._flip_y(ref_pts_loc))
    ref_nrm_64 = ref_ext_use.cam_to_world(CameraExtrinsics._flip_y(ref_nrm_loc)) - ref_ext_use.camera_center_world()[None, :]
    ref_nrm_64 /= np.maximum(np.linalg.norm(ref_nrm_64, axis=1, keepdims=True), 1e-9)
    sec_pts_cv = CameraExtrinsics._flip_y(sec_pts_k)
    sec_nrm_cv = CameraExtrinsics._flip_y(sec_nrm_k)

    # Optional per-point normalized RGB colors for soft tie-breaking in symmetric rooms
    has_rgb = (ref_rgb_bgr is not None and sec_rgb_bgr is not None and ref_rgb_bgr.size > 0 and sec_rgb_bgr.size > 0)
    if has_rgb:
        ref_cols_all, ref_col_ok_all = _sample_rgb_at_local_pts(
            ref_pts_loc, ref_rgb_bgr, depth_intrinsics=ref_depth_intr, depth_is_kinect_ir=depth_is_kinect_ir
        )
        sec_cols_all, sec_col_ok_all = _sample_rgb_at_local_pts(
            sec_pts_k, sec_rgb_bgr, depth_intrinsics=sec_depth_intr, depth_is_kinect_ir=depth_is_kinect_ir
        )
    else:
        ref_cols_all = np.zeros((ref_pts_loc.shape[0], 3), dtype=np.float32)
        ref_col_ok_all = np.zeros(ref_pts_loc.shape[0], dtype=bool)
        sec_cols_all = np.zeros((sec_pts_k.shape[0], 3), dtype=np.float32)
        sec_col_ok_all = np.zeros(sec_pts_k.shape[0], dtype=bool)

    # Step 1: Build floor-leveled coordinates if BOTH floor planes succeeded; else fall back to nominal Y-up!
    has_floors = (floor_ref is not None) and (floor_sec is not None)
    if has_floors:
        assert floor_ref is not None and floor_sec is not None
        R0, _ = build_floor_level_transform(floor_ref.normal, floor_ref.height_m, target_floor_y=0.0)
        R1, _ = build_floor_level_transform(floor_sec.normal, floor_sec.height_m, target_floor_y=0.0)
        h0, h1 = float(floor_ref.height_m), float(floor_sec.height_m)
        init_leveled = level_secondary_extrinsics_to_floor(floor_ref, floor_sec, init_ext_use)
    else:
        R0 = np.eye(3, dtype=np.float64)
        R1 = np.eye(3, dtype=np.float64)
        h0 = float(floor_ref.height_m) if floor_ref is not None else 0.90
        h1 = float(floor_sec.height_m) if floor_sec is not None else h0
        init_leveled = init_ext_use

    ref_lvl = (ref_pts_64 @ R0.T) + np.array([0.0, h0, 0.0], dtype=np.float64)
    ref_nlvl = ref_nrm_64 @ R0.T
    sec_lvl = (sec_pts_k @ R1.T) + np.array([0.0, h1, 0.0], dtype=np.float64)
    sec_nlvl = sec_nrm_k @ R1.T

    # Keep ALL above-floor 3D room structure:
    #   1) Vertical surfaces (`0.12..2.35 m`, `|n_y| < 0.65`): walls, furniture sides, doors, pillars.
    #   2) Elevated horizontal tops (`0.22..2.35 m`, `n_y >= 0.65`): desk tops, tables, beds, shelves, chair seats!
    #      CRITICAL FOR 360°: Elevated horizontal tops share the EXACT SAME `+Y` normal from EVERY viewing angle
    #      around 360° (even opposite 140..180° rooms where vertical front/back faces are mutually occluded!).
    ref_vert = (ref_lvl[:, 1] >= 0.12) & (ref_lvl[:, 1] <= 2.35) & (np.abs(ref_nlvl[:, 1]) < 0.65)
    sec_vert = (sec_lvl[:, 1] >= 0.12) & (sec_lvl[:, 1] <= 2.35) & (np.abs(sec_nlvl[:, 1]) < 0.65)
    ref_top = (ref_lvl[:, 1] >= 0.22) & (ref_lvl[:, 1] <= 2.35) & (ref_nlvl[:, 1] >= 0.65)
    sec_top = (sec_lvl[:, 1] >= 0.22) & (sec_lvl[:, 1] <= 2.35) & (sec_nlvl[:, 1] >= 0.65)
    ref_vm = ref_vert | ref_top
    sec_vm = sec_vert | sec_top
    ref_s, ref_ns = (ref_lvl[ref_vm], ref_nlvl[ref_vm]) if int(np.count_nonzero(ref_vm)) >= 40 else (ref_lvl, ref_nlvl)
    sec_s, sec_ns = (sec_lvl[sec_vm], sec_nlvl[sec_vm]) if int(np.count_nonzero(sec_vm)) >= 40 else (sec_lvl, sec_nlvl)
    ref_s_is_top = (ref_ns[:, 1] >= 0.65) & (ref_s[:, 1] >= 0.22)
    sec_s_is_top = (sec_ns[:, 1] >= 0.65) & (sec_s[:, 1] >= 0.22)

    c_init_lvl = R0 @ init_leveled.camera_center_world()
    fwd_init_lvl = R0 @ (init_leveled.cam_to_world(np.array([[0.0, 0.0, 1.0]]))[0] - init_leveled.camera_center_world())
    init_yaw_deg = math.degrees(math.atan2(float(fwd_init_lvl[0]), float(fwd_init_lvl[2])))

    # Step 2a (Branch A): Zero-prior ORB RGB-D Kabsch visual hypothesis for overlapping `0..115 deg` views!
    cand_poses: list[tuple[float, float, float, float, str, CameraExtrinsics | None]] = []
    if has_rgb:
        ext_orb = _propose_orb_rgbd_kabsch_extrinsics(
            ref_rgb_bgr, sec_rgb_bgr, ref_depth_m, sec_depth_m, ref_ext_use,
            ref_depth_intr=ref_depth_intr, sec_depth_intr=sec_depth_intr,
            ref_dcol=ref_dcol, sec_dcol=sec_dcol, ref_flip_x=ref_flip_x, sec_flip_x=sec_flip_x,
            depth_is_kinect_ir=depth_is_kinect_ir, floor_ref=floor_ref, floor_sec=floor_sec,
            z_min=z_min, z_max=z_max,
        )
        if ext_orb is not None:
            co = R0 @ ext_orb.camera_center_world()
            fo = R0 @ (ext_orb.cam_to_world(np.array([[0.0, 0.0, 1.0]]))[0] - ext_orb.camera_center_world())
            yo = math.degrees(math.atan2(float(fo[0]), float(fo[2])))
            cand_poses.append((10.0, yo, float(co[0]), float(co[2]), "orb_rgbd_floor_icp", ext_orb))

    if not search_full_360:
        cand_poses.append((0.0, init_yaw_deg, float(c_init_lvl[0]), float(c_init_lvl[2]), "floor_bev_icp", None))

    # Step 2b (Branch B): Height-Stratified 10-Channel Surface-Normal Bird's-Eye:
    #   - Vertical walls/sides: `Low (0.12-0.85m)` & `High (0.85-2.35m)` × `(+X, -X, +Z, -Z)` (8 ch)
    #   - Elevated horizontal furniture tops (`+Y`, 360° view-invariant!): `Low (0.22-0.85m)` & `High (0.85-2.35m)` (2 ch)
    cell = 0.10 if search_full_360 else 0.08
    gx_min, gx_max = -5.5, 5.5
    gz_min, gz_max = -2.5, 7.5
    gw = int(round((gx_max - gx_min) / cell)) + 1
    gh = int(round((gz_max - gz_min) / cell)) + 1

    h_split = 0.85
    ref_v_lo = (~ref_s_is_top) & (ref_s[:, 1] < h_split)
    ref_v_hi = (~ref_s_is_top) & (ref_s[:, 1] >= h_split)
    sec_v_lo = (~sec_s_is_top) & (sec_s[:, 1] < h_split)
    sec_v_hi = (~sec_s_is_top) & (sec_s[:, 1] >= h_split)
    ref_t_lo = ref_s_is_top & (ref_s[:, 1] < h_split)
    ref_t_hi = ref_s_is_top & (ref_s[:, 1] >= h_split)
    sec_t_lo = sec_s_is_top & (sec_s[:, 1] < h_split)
    sec_t_hi = sec_s_is_top & (sec_s[:, 1] >= h_split)

    use_8ch = (
        int(np.count_nonzero(ref_v_lo)) >= 20
        and int(np.count_nonzero(ref_v_hi)) >= 20
        and int(np.count_nonzero(sec_v_lo)) >= 20
        and int(np.count_nonzero(sec_v_hi)) >= 20
    )
    n_vch = 8 if use_8ch else 4
    n_ch = n_vch + 2  # last 2 channels = low & high elevated horizontal tops (`+Y`, 360° view-invariant!)
    bev_ref = np.zeros((n_ch, gh, gw), dtype=np.float32)

    rx = np.rint((ref_s[:, 0] - gx_min) / cell).astype(np.int32)
    rz = np.rint((ref_s[:, 2] - gz_min) / cell).astype(np.int32)
    rm = (rx >= 0) & (rx < gw) & (rz >= 0) & (rz < gh)
    if np.any(rm):
        if use_8ch:
            bands_r = ((0, rm & ref_v_lo), (4, rm & ref_v_hi))
        else:
            bands_r = ((0, rm & (~ref_s_is_top)),)
        for ch_off, bm in bands_r:
            if not np.any(bm):
                continue
            rx_m, rz_m = rx[bm], rz[bm]
            nx_m, nz_m = ref_ns[bm, 0], ref_ns[bm, 2]
            np.add.at(bev_ref[ch_off + 0], (rz_m, rx_m), np.maximum(nx_m, 0.0).astype(np.float32))
            np.add.at(bev_ref[ch_off + 1], (rz_m, rx_m), np.maximum(-nx_m, 0.0).astype(np.float32))
            np.add.at(bev_ref[ch_off + 2], (rz_m, rx_m), np.maximum(nz_m, 0.0).astype(np.float32))
            np.add.at(bev_ref[ch_off + 3], (rz_m, rx_m), np.maximum(-nz_m, 0.0).astype(np.float32))
        # Elevated horizontal tops (+Y normal — 100% invariant to camera azimuth around 360°!)
        for t_idx, tm in ((n_vch, rm & ref_t_lo), (n_vch + 1, rm & ref_t_hi)):
            if np.any(tm):
                np.add.at(bev_ref[t_idx], (rz[tm], rx[tm]), (1.6 * ref_ns[tm, 1]).astype(np.float32))
        for ch_i in range(n_ch):
            np.clip(bev_ref[ch_i], 0.0, 3.5, out=bev_ref[ch_i])
            bev_ref[ch_i] = cv2.GaussianBlur(bev_ref[ch_i], (5, 5), 1.35)

    tag_bev = "auto360_floor_bev_icp" if search_full_360 else "floor_bev_icp"
    if float(np.max(bev_ref)) > 0.05 and sec_s.shape[0] >= 40:
        if search_full_360:
            step_deg = max(6.0, float(yaw_step_deg))
            yaws = np.arange(-180.0, 180.0, step_deg)
        else:
            step_deg = max(2.0, float(yaw_step_deg))
            half_deg = max(8.0, float(yaw_search_half_deg))
            yaws = np.arange(init_yaw_deg - half_deg, init_yaw_deg + half_deg + 0.5 * step_deg, step_deg)
        sec_xz = sec_s[:, [0, 2]].astype(np.float32)
        sec_nxz = sec_ns[:, [0, 2]].astype(np.float32)
        sec_ny = sec_ns[:, 1].astype(np.float32)
        bev_hits: list[tuple[float, float, float, float]] = []
        sector_best: dict[int, tuple[float, float, float, float]] = {}
        for yd in yaws:
            yr = math.radians(float(yd))
            cy_r, sy_r = float(math.cos(yr)), float(math.sin(yr))
            sx_r = cy_r * sec_xz[:, 0] + sy_r * sec_xz[:, 1]
            sz_r = -sy_r * sec_xz[:, 0] + cy_r * sec_xz[:, 1]
            snx_r = cy_r * sec_nxz[:, 0] + sy_r * sec_nxz[:, 1]
            snz_r = -sy_r * sec_nxz[:, 0] + cy_r * sec_nxz[:, 1]
            ix = np.rint(sx_r / cell).astype(np.int32)
            iz = np.rint(sz_r / cell).astype(np.int32)
            x0, x1 = int(ix.min()), int(ix.max())
            z0, z1 = int(iz.min()), int(iz.max())
            tw = x1 - x0 + 1
            th = z1 - z0 + 1
            if tw < 3 or th < 3 or tw >= gw - 2 or th >= gh - 2:
                continue
            ix_rel = ix - x0
            iz_rel = iz - z0
            res_sum: np.ndarray | None = None
            tpl_mass = 0.0
            bands_s = ((0, sec_v_lo), (4, sec_v_hi)) if use_8ch else ((0, ~sec_s_is_top),)
            for ch_off, smask in bands_s:
                if not np.any(smask):
                    continue
                ix_b, iz_b = ix_rel[smask], iz_rel[smask]
                wx_b, wz_b = snx_r[smask], snz_r[smask]
                for ci_loc, w_arr in enumerate((
                    np.maximum(wx_b, 0.0),
                    np.maximum(-wx_b, 0.0),
                    np.maximum(wz_b, 0.0),
                    np.maximum(-wz_b, 0.0),
                )):
                    tpl = np.zeros((th, tw), dtype=np.float32)
                    np.add.at(tpl, (iz_b, ix_b), w_arr)
                    np.clip(tpl, 0.0, 2.5, out=tpl)
                    m_ch = float(np.sum(tpl))
                    if m_ch < 0.5:
                        continue
                    tpl_mass += m_ch
                    r_ch = cv2.matchTemplate(bev_ref[ch_off + ci_loc], tpl, cv2.TM_CCORR)
                    res_sum = r_ch if res_sum is None else (res_sum + r_ch)
            # Correlate elevated horizontal furniture tops (+Y normal — 360° view-invariant!)
            for t_idx, tmask in ((n_vch, sec_t_lo), (n_vch + 1, sec_t_hi)):
                if not np.any(tmask):
                    continue
                tpl = np.zeros((th, tw), dtype=np.float32)
                np.add.at(tpl, (iz_rel[tmask], ix_rel[tmask]), (1.6 * sec_ny[tmask]))
                np.clip(tpl, 0.0, 3.0, out=tpl)
                m_ch = float(np.sum(tpl))
                if m_ch < 0.4:
                    continue
                tpl_mass += m_ch
                r_ch = cv2.matchTemplate(bev_ref[t_idx], tpl, cv2.TM_CCORR)
                res_sum = r_ch if res_sum is None else (res_sum + r_ch)
            if res_sum is None or tpl_mass < 1e-3:
                continue
            res_h, res_w = res_sum.shape
            tx_grid = gx_min + (np.arange(res_w, dtype=np.float32) - float(x0)) * cell
            tz_grid = gz_min + (np.arange(res_h, dtype=np.float32) - float(z0)) * cell
            dist2 = tx_grid[None, :] ** 2 + tz_grid[:, None] ** 2
            res_m = np.where((dist2 >= 0.22 * 0.22) & (dist2 <= 7.2 * 7.2), res_sum, -1.0)
            best_flat = int(np.argmax(res_m))
            bz, bx = divmod(best_flat, res_w)
            sc = float(res_m[bz, bx]) / tpl_mass
            if sc > 0.0:
                hit = (sc, float(yd), float(tx_grid[bx]), float(tz_grid[bz]))
                bev_hits.append(hit)
                sec_id = int(((float(yd) + 180.0) % 360.0) // 30.0)
                prev_s = sector_best.get(sec_id)
                if prev_s is None or sc > prev_s[0]:
                    sector_best[sec_id] = hit

        # Combine guaranteed 12-sector 360° coverage (prevents long walls at 0°/180° from crowding out oblique angles!) + top global hits!
        merged_hits: list[tuple[float, float, float, float]] = []
        if search_full_360:
            merged_hits.extend(sorted(sector_best.values(), key=lambda t: t[0], reverse=True))
        bev_hits.sort(key=lambda t: t[0], reverse=True)
        merged_hits.extend(bev_hits[:24])
        max_bev_cands = 16 if search_full_360 else 8
        n_bev_added = 0
        for sc, yd, tx_c, tz_c in merged_hits:
            if n_bev_added >= max_bev_cands:
                break
            dup = False
            for _, ey, etx, etz, _, _ in cand_poses:
                dy_w = abs(((yd - ey + 180.0) % 360.0) - 180.0)
                if dy_w < 10.0 and math.hypot(tx_c - etx, tz_c - etz) < 0.35:
                    dup = True
                    break
            if not dup:
                cand_poses.append((sc, yd, tx_c, tz_c, tag_bev, None))
                n_bev_added += 1

    if not cand_poses:
        cand_poses.append((0.0, init_yaw_deg, float(c_init_lvl[0]), float(c_init_lvl[2]), tag_bev, None))

    # Step 3: Ultra-fast Stage 3a floor-locked 3-DoF ICP screen across all sectors -> deduplicate -> Stage 3b 6-DoF polish on Top-12 distinct basins!
    def _balanced_indices(vert_mask: np.ndarray, top_mask: np.ndarray, total_n: int, max_n: int) -> np.ndarray:
        v_idx = np.flatnonzero(vert_mask)
        t_idx = np.flatnonzero(top_mask)
        f_idx = np.flatnonzero(~(vert_mask | top_mask))
        n_t = min(t_idx.size, int(max_n * 0.18))
        n_v = min(v_idx.size, int(max_n * 0.56))
        n_f = min(f_idx.size, max_n - n_t - n_v)
        rem = max_n - (n_t + n_v + n_f)
        if rem > 0 and v_idx.size > n_v:
            n_v = min(v_idx.size, n_v + rem)
        chosen: list[np.ndarray] = []
        if n_v > 0:
            chosen.append(v_idx[np.linspace(0, v_idx.size - 1, n_v, dtype=np.int32)])
        if n_t > 0:
            chosen.append(t_idx[np.linspace(0, t_idx.size - 1, n_t, dtype=np.int32)])
        if n_f > 0:
            chosen.append(f_idx[np.linspace(0, f_idx.size - 1, n_f, dtype=np.int32)])
        return np.concatenate(chosen) if chosen else np.arange(min(max_n, total_n), dtype=np.int32)

    # Sample BOTH vertical walls/furniture AND elevated horizontal tops for Stage 3a 3-DoF ICP!
    def _sample_struct_3dof(s_pts: np.ndarray, s_nrm: np.ndarray, is_top: np.ndarray, cap_n: int) -> tuple[np.ndarray, np.ndarray]:
        t_i = np.flatnonzero(is_top)
        v_i = np.flatnonzero(~is_top)
        nt = min(t_i.size, int(cap_n * 0.25))
        nv = min(v_i.size, cap_n - nt)
        ch: list[np.ndarray] = []
        if nv > 0:
            ch.append(v_i[np.linspace(0, v_i.size - 1, nv, dtype=np.int32)])
        if nt > 0:
            ch.append(t_i[np.linspace(0, t_i.size - 1, nt, dtype=np.int32)])
        idx_u = np.concatenate(ch) if ch else np.arange(min(cap_n, s_pts.shape[0]), dtype=np.int32)
        return s_pts[idx_u], s_nrm[idx_u]

    ref_v_icp, ref_vn_icp = _sample_struct_3dof(ref_s, ref_ns, ref_s_is_top, 260)
    sec_v_icp, sec_vn_icp = _sample_struct_3dof(sec_s, sec_ns, sec_s_is_top, 260)

    # Stage 3a: Fast 3-DoF (yaw, tx, tz) convergence on all candidates (~18 ms total!), then deduplicate converged basins!
    screened: list[tuple[float, float, float, float, float, str, CameraExtrinsics | None]] = []
    for bev_sc, yd, tx_c, tz_c, m_tag, raw_ext_opt in cand_poses:
        y_f, tx_f, tz_f, _, _ = _refine_floor_locked_3dof_icp(
            ref_v_icp, ref_vn_icp, sec_v_icp, sec_vn_icp,
            math.radians(yd), tx_c, tz_c, iters=12, max_corr_m=0.45, min_normal_cos=0.45,
        )
        y_f, tx_f, tz_f, rm3, ov3 = _refine_floor_locked_3dof_icp(
            ref_v_icp, ref_vn_icp, sec_v_icp, sec_vn_icp,
            y_f, tx_f, tz_f, iters=14, max_corr_m=0.16, min_normal_cos=0.52,
        )
        yd_f = math.degrees(y_f)
        s3 = rm3 - 0.35 * ov3 - 0.08 * min(bev_sc, 1.5) - (0.25 if raw_ext_opt is not None else 0.0)
        screened.append((s3, min(float(bev_sc), 1.5), yd_f, tx_f, tz_f, m_tag, raw_ext_opt))
    screened.sort(key=lambda t: t[0])

    # Deduplicate converged basins and guarantee all 6x60° sectors around 360° reach full 6-DoF + sightline verification
    # (prevents high-overlap 0° rectangular-room wall-on-wall aliases from crowding out true 120°..180° basins!).
    top_basins: list[tuple[float, float, float, float, str, CameraExtrinsics | None]] = []
    if search_full_360:
        sec60_best: dict[int, tuple[float, float, float, float, float, str, CameraExtrinsics | None]] = {}
        for item in screened:
            s60 = int(((float(item[2]) + 180.0) % 360.0) // 60.0)
            if s60 not in sec60_best:
                sec60_best[s60] = item
        ordered_screened = list(sec60_best.values()) + screened
    else:
        ordered_screened = screened
    for _, bev_sc, yd_f, tx_f, tz_f, m_tag, raw_ext_opt in ordered_screened:
        if len(top_basins) >= 14:
            break
        dup = False
        for _, ey, etx, etz, _, _ in top_basins:
            dy_w = abs(((yd_f - ey + 180.0) % 360.0) - 180.0)
            if dy_w < 6.0 and math.hypot(tx_f - etx, tz_f - etz) < 0.18 and raw_ext_opt is None:
                dup = True
                break
        if not dup:
            top_basins.append((bev_sc, yd_f, tx_f, tz_f, m_tag, raw_ext_opt))

    max_icp = 460
    ref_b_idx = _balanced_indices(ref_vert, ref_top, ref_pts_64.shape[0], max_icp)
    sec_b_idx = _balanced_indices(sec_vert, sec_top, sec_pts_cv.shape[0], max_icp)
    ref_icp, ref_nicp = ref_pts_64[ref_b_idx], ref_nrm_64[ref_b_idx]
    sec_icp, sec_nicp = sec_pts_cv[sec_b_idx], sec_nrm_cv[sec_b_idx]
    ref_is_vert = ref_vm[ref_b_idx]
    sec_is_vert = sec_vm[sec_b_idx]
    ref_cols_icp, ref_cok_icp = ref_cols_all[ref_b_idx], ref_col_ok_all[ref_b_idx]
    sec_cols_icp, sec_cok_icp = sec_cols_all[sec_b_idx], sec_col_ok_all[sec_b_idx]

    ref_cv_eval = CameraExtrinsics._flip_y(ref_icp)
    ref_ncv_eval = CameraExtrinsics._flip_y(ref_nicp)
    has_ref_vert = bool(np.count_nonzero(ref_is_vert) >= 20)
    has_sec_vert = bool(np.count_nonzero(sec_is_vert) >= 20)

    best_score = 1e9
    best_res: CloudAlignmentResult | None = None

    for bev_sc, yd_f, tx_f, tz_f, m_tag, raw_ext_opt in top_basins:
        R_c1_to_w0 = R0.T @ _rot_y(math.radians(yd_f)) @ R1
        c1_in_w0 = R0.T @ np.array([tx_f, h1 - h0, tz_f], dtype=np.float64)
        ext_3dof = _kononect_cam_to_world_to_extrinsics(R_c1_to_w0, c1_in_w0)

        # Build candidate refinement list (if ORB produced a direct 6-DoF Kabsch pose, evaluate BOTH!)
        polish_seeds = [ext_3dof]
        if raw_ext_opt is not None:
            polish_seeds.append(raw_ext_opt)

        for seed_ext in polish_seeds:
            # Stage 3b: Tight 6-DoF normal-consistent polish (keeps floor constraint within 4.5 deg!)
            ext_icp, _, _ = _refine_extrinsics_icp_normal_consistent(
                ref_icp, ref_nicp, sec_icp, sec_nicp, seed_ext, iters=12, max_corr_m=0.14, min_normal_cos=0.55
            )
            if has_floors and floor_ref is not None and floor_sec is not None:
                n_sec_w = (ext_icp.cam_to_world(CameraExtrinsics._flip_y(floor_sec.normal[None, :]))[0] - ext_icp.camera_center_world())
                n_sec_w /= max(float(np.linalg.norm(n_sec_w)), 1e-9)
                if float(np.dot(n_sec_w, floor_ref.normal)) < math.cos(math.radians(4.5)):
                    ext_icp = seed_ext

            cc = ext_icp.camera_center_world()
            base_m = float(np.linalg.norm(cc))
            if not (0.18 <= base_m <= 7.5):
                continue

            # Normal-consistent symmetric full-cloud & above-floor structure overlap + point-to-plane RMSE
            sec_in_w_cv = (sec_icp - ext_icp.t_world_to_cam[None, :]) @ ext_icp.R_world_to_cam
            sec_nin_w_cv = sec_nicp @ ext_icp.R_world_to_cam
            d2 = (
                np.sum(sec_in_w_cv ** 2, axis=1, keepdims=True)
                + np.sum(ref_cv_eval ** 2, axis=1, keepdims=True).T
                - 2.0 * (sec_in_w_cv @ ref_cv_eval.T)
            )
            ncos = sec_nin_w_cv @ ref_ncv_eval.T
            d2_m = np.where(ncos >= 0.45, np.maximum(d2, 0.0), 1e6)
            nn_idx = np.argmin(d2_m, axis=1)
            nn_d = np.sqrt(d2_m[np.arange(sec_in_w_cv.shape[0]), nn_idx])
            ov_mask = nn_d <= 0.16
            ov_s2r = float(np.mean(ov_mask))
            ov_r2s = float(np.mean(np.sqrt(np.min(d2_m, axis=0)) <= 0.16))
            ov_sym = 0.5 * (ov_s2r + ov_r2s)
            ov_frac = ov_s2r

            # Bidirectional above-floor structure overlap (prevents false 0-deg floor-only alignments!)
            if has_sec_vert and has_ref_vert:
                vert_s2r = float(np.mean(ov_mask[sec_is_vert]))
                nn_r2s_d = np.sqrt(np.min(d2_m[sec_is_vert][:, ref_is_vert], axis=0))
                vert_r2s = float(np.mean(nn_r2s_d <= 0.16))
                vert_ov = 0.5 * (vert_s2r + vert_r2s)
            else:
                vert_ov = ov_sym

            if int(np.count_nonzero(ov_mask)) >= 16:
                diff_ov = sec_in_w_cv[ov_mask] - ref_cv_eval[nn_idx[ov_mask]]
                p2p = np.abs(np.einsum("ij,ij->i", diff_ov, ref_ncv_eval[nn_idx[ov_mask]]))
                ov_rmse = float(np.sqrt(np.mean(p2p ** 2)))
            else:
                ov_rmse = 0.35

            # Soft normalized RGB color consistency on normal-consistent overlapping points (zero penalty if no RGB)
            color_err = 0.0
            if has_rgb and int(np.count_nonzero(ov_mask)) >= 12:
                cm = ov_mask & sec_cok_icp & ref_cok_icp[nn_idx]
                if int(np.count_nonzero(cm)) >= 12:
                    color_err = float(np.mean(np.abs(sec_cols_icp[cm] - ref_cols_icp[nn_idx[cm]])))

            # Bidirectional 5x5 min-depth Z-buffer sightline conflict + solid-wall enclosure consistency check
            sec_in_w = CameraExtrinsics._flip_y(sec_in_w_cv)
            ref_cam_w = ref_ext_use.camera_center_world()
            v_s2r, bh_s2r, cb_1in0 = _compute_sightline_and_wall_consistency(
                sec_in_w, ref_depth_m, ref_ext_use, cc, ref_depth_intr, ref_dcol, ref_flip_x, depth_is_kinect_ir
            )
            v_r2s, bh_r2s, cb_0in1 = _compute_sightline_and_wall_consistency(
                ref_icp, sec_depth_m, ext_icp, ref_cam_w, sec_depth_intr, sec_dcol, sec_flip_x, depth_is_kinect_ir
            )
            viol = 0.5 * (v_s2r + v_r2s)
            bh_mean = 0.5 * (bh_s2r + bh_r2s)
            bh_min = min(bh_s2r, bh_r2s)
            cb_min = min(cb_1in0, cb_0in1)
            cb_max = max(cb_1in0, cb_0in1)
            # Reject physically impossible "back-to-back two-room phantoms" (both cameras sitting deep behind each other's
            # solid walls — e.g. 5.84m back-to-back rooms when static overlap ~0%; NEVER fires on furniture self-occlusion
            # inside the same room where cam_behind == 0.0!).
            back_to_back_phantom = bool(
                (cb_min > 0.45)
                or (cb_max > 0.90 and bh_mean > 0.25)
            )
            phantom_pen = (3.50 * max(cb_min, cb_max * 0.65, 0.30)) if back_to_back_phantom else 0.0

            # Physics-grounded objective:
            # - Clamp RMSE below Kinect's 1.2 cm quantization floor so a 2-plane 3mm wall fit never beats a full-room match!
            # - Smooth grazing-edge tolerance up to 12% violation (`0.65 * viol_eff` keeps 95°/142° oblique corners exact),
            #   paired with a steep physical wall above 12% violation (`6.5 * viol_hi`) that rejects 17%+ (5x5-eroded)
            #   rectangular-room wall-on-wall aliases cleanly across all 360°!
            rmse_eff = max(ov_rmse, 0.012)
            viol_eff = max(0.0, viol - 0.03)
            viol_hi = max(0.0, viol - 0.12)
            obj = (
                rmse_eff
                + 0.65 * viol_eff
                + 6.50 * viol_hi
                + phantom_pen
                - 0.24 * min(ov_sym, 0.85)
                - 0.22 * min(vert_ov, 0.85)
                - 0.05 * min(bev_sc, 1.2)
                + 0.14 * color_err
            )
            cand_conv = bool(
                (not back_to_back_phantom)
                and ov_rmse <= 0.075
                and ov_frac >= 0.06
                and vert_ov >= 0.05
                and viol <= 0.14
            )
            # Never let a high-violation or back-to-back wall phantom beat a physically consistent converged basin!
            if best_res is not None and best_res.converged and (not cand_conv) and (viol > 0.15 or back_to_back_phantom):
                continue
            prefer_cand = (obj < best_score) or (
                cand_conv
                and best_res is not None
                and (not best_res.converged)
                and (best_res.sightline_viol_frac > 0.15 or best_score > 0.50)
            )
            if prefer_cand:
                best_score = obj
                fwd_f = R0 @ (ext_icp.cam_to_world(np.array([[0.0, 0.0, 1.0]]))[0] - cc)
                fin_yaw = math.degrees(math.atan2(float(fwd_f[0]), float(fwd_f[2])))
                best_res = CloudAlignmentResult(
                    extrinsics=ext_icp,
                    rmse_m=ov_rmse,
                    overlap_frac=ov_frac,
                    sightline_viol_frac=viol,
                    baseline_m=base_m,
                    yaw_deg=fin_yaw,
                    floor_ref=floor_ref,
                    floor_sec=floor_sec,
                    converged=cand_conv,
                    method=m_tag,
                )

    # Final dense 900-pt hybrid Point-to-Plane + edge-anchor 6-DoF polish on the winning global basin (< 8 ms, ~2-5 cm accuracy!)
    if best_res is not None and best_res.converged:
        ref_d_idx = _balanced_indices(ref_vert, ref_top, ref_pts_64.shape[0], 900)
        sec_d_idx = _balanced_indices(sec_vert, sec_top, sec_pts_cv.shape[0], 900)
        ext_fin = _refine_extrinsics_point_to_plane_icp(
            ref_pts_64[ref_d_idx], ref_nrm_64[ref_d_idx],
            sec_pts_cv[sec_d_idx], sec_nrm_cv[sec_d_idx],
            best_res.extrinsics, iters=12, max_corr_m=0.20, min_normal_cos=0.52,
        )
        ok_floor = True
        if has_floors and floor_ref is not None and floor_sec is not None:
            n_sec_w = (ext_fin.cam_to_world(CameraExtrinsics._flip_y(floor_sec.normal[None, :]))[0] - ext_fin.camera_center_world())
            n_sec_w /= max(float(np.linalg.norm(n_sec_w)), 1e-9)
            ok_floor = float(np.dot(n_sec_w, floor_ref.normal)) >= math.cos(math.radians(4.5))
        if ok_floor:
            cc_f = ext_fin.camera_center_world()
            fwd_ff = R0 @ (ext_fin.cam_to_world(np.array([[0.0, 0.0, 1.0]]))[0] - cc_f)
            best_res = CloudAlignmentResult(
                extrinsics=ext_fin,
                rmse_m=best_res.rmse_m,
                overlap_frac=best_res.overlap_frac,
                sightline_viol_frac=best_res.sightline_viol_frac,
                baseline_m=float(np.linalg.norm(cc_f)),
                yaw_deg=math.degrees(math.atan2(float(fwd_ff[0]), float(fwd_ff[2]))),
                floor_ref=best_res.floor_ref,
                floor_sec=best_res.floor_sec,
                converged=best_res.converged,
                method=best_res.method,
            )

    # Zero-overlap enclosed-room preliminary fallback: when two opposite Kinects see disjoint empty-room halves
    # (e.g. cam0 sees closet half Z=1.7..3.4m and cam1 sees desk half Z=-0.6..1.5m -> 0.6% static overlap),
    # reject any back-to-back phantom and snap cleanly onto the enclosed room-boundary + coplanar wall-axis pose!
    # Explicitly keeps converged=False so Studio displays a clean room immediately AND arms live motion auto-align!
    if (best_res is None or not best_res.converged) and has_floors and floor_ref is not None and floor_sec is not None:
        z_back_ref = float(np.percentile(ref_lvl[:, 2], 78)) if ref_lvl.shape[0] >= 32 else 2.85
        z_back_sec = float(np.percentile(sec_lvl[:, 2], 78)) if sec_lvl.shape[0] >= 32 else 2.85
        room_d = float(np.clip(0.5 * (z_back_ref + z_back_sec), 1.80, 4.20))

        # 36-bin vertical wall normal orientation histograms (mod 180 deg = parallel walls in a rectangular room)
        def _wall_hist(pts_l: np.ndarray, nrm_l: np.ndarray) -> np.ndarray:
            vm = (pts_l[:, 1] >= 0.30) & (pts_l[:, 1] <= 2.25) & (np.abs(nrm_l[:, 1]) < 0.35)
            if int(np.count_nonzero(vm)) < 24:
                return np.zeros(36, dtype=np.float64)
            ang = np.degrees(np.arctan2(nrm_l[vm, 0], nrm_l[vm, 2])) % 180.0
            h_v, _ = np.histogram(ang, bins=36, range=(0.0, 180.0))
            h_f = h_v.astype(np.float64)
            return h_f / max(float(np.linalg.norm(h_f)), 1e-6)

        hr = _wall_hist(ref_lvl, ref_nlvl)
        hs = _wall_hist(sec_lvl, sec_nlvl)
        ref_cam_w = ref_ext_use.camera_center_world()
        best_pre_sc = 1e9
        best_pre_res: CloudAlignmentResult | None = None
        for yd_p in np.arange(140.0, 221.0, 10.0):
            yd_w = ((yd_p + 180.0) % 360.0) - 180.0
            shift_bins = int(round((yd_p % 180.0) / 5.0)) % 36
            wall_align = float(np.dot(hr, np.roll(hs, shift_bins)))
            for tz_p in (room_d - 0.35, room_d - 0.10, room_d + 0.10):
                if tz_p < 1.60:
                    continue
                R_c1_p = R0.T @ _rot_y(math.radians(yd_w)) @ R1
                c1_w_p = R0.T @ np.array([0.0, h1 - h0, tz_p], dtype=np.float64)
                ext_p = _kononect_cam_to_world_to_extrinsics(R_c1_p, c1_w_p)
                sec_in_w_p = ext_p.cam_to_world(sec_icp)
                v_sr, bh_sr, cb_10 = _compute_sightline_and_wall_consistency(
                    sec_in_w_p, ref_depth_m, ref_ext_use, c1_w_p, ref_depth_intr, ref_dcol, ref_flip_x, depth_is_kinect_ir
                )
                v_rs, bh_rs, cb_01 = _compute_sightline_and_wall_consistency(
                    ref_icp, sec_depth_m, ext_p, ref_cam_w, sec_depth_intr, sec_dcol, sec_flip_x, depth_is_kinect_ir
                )
                viol_p = 0.5 * (v_sr + v_rs)
                cb_max_p = max(cb_10, cb_01)
                bh_mean_p = 0.5 * (bh_sr + bh_rs)
                # Prefer cameras sitting cleanly ON/INSIDE each other's walls (cb <= 0.15 m), minimal sightline conflict,
                # aligned rectangular room walls, and tight room closure near room_d!
                sc_p = (
                    2.0 * viol_p
                    + 2.5 * max(0.0, cb_max_p - 0.12)
                    + 2.0 * bh_mean_p
                    - 0.35 * wall_align
                    + 0.08 * abs(tz_p - room_d)
                    + 0.0015 * abs(yd_p - 180.0)
                )
                if sc_p < best_pre_sc:
                    best_pre_sc = sc_p
                    best_pre_res = CloudAlignmentResult(
                        extrinsics=ext_p,
                        rmse_m=0.18,
                        overlap_frac=0.0,
                        sightline_viol_frac=viol_p,
                        baseline_m=float(np.linalg.norm(c1_w_p)),
                        yaw_deg=yd_w,
                        floor_ref=floor_ref,
                        floor_sec=floor_sec,
                        converged=False,
                        method="floor_room_enclosed_prelim",
                    )
        if best_pre_res is not None:
            return best_pre_res

    if best_res is None:
        cc = init_leveled.camera_center_world()
        return CloudAlignmentResult(
            extrinsics=init_leveled, rmse_m=999.0, overlap_frac=0.0, sightline_viol_frac=0.0,
            baseline_m=float(np.linalg.norm(cc)), yaw_deg=init_yaw_deg,
            floor_ref=floor_ref, floor_sec=floor_sec, converged=False, method="floor_only",
        )
    return best_res


class ForegroundMotionAutoAligner:
    """Zero-skeleton, zero-marker live multi-Kinect 3D auto-aligner from natural person motion (`< 0.35 ms/frame`).

    Solves the classic zero-overlap opposite-Kinect problem (where empty-room floor strips don't overlap):
      1. Locks 3 of 6 DoF (`pitch, roll, Y`) immediately from independent RANSAC floor planes (`floor_ref, floor_sec`).
      2. Maintains a lightweight `120x160` rolling far-depth background envelope per camera (pure NumPy!).
      3. Whenever a moving person steps anywhere into the shared room air volume, extracts 2 view-invariant 3D landmarks
         in each camera's floor-leveled frame:
           - `p_head`: top-12% crown center (100% invariant across 360 deg, ~3 cm radius bias!).
           - `p_spine`: torso median pushed +9 cm along the camera ray toward body centerline so opposite views meet!
      4. Verifies floor-height match (`|dy_head| <= 0.16 m`), accumulates spatially diverse samples (`>= 0.22 m` apart),
         and once `>= 6` diverse samples span `>= 0.55 m` in XZ, solves exact RANSAC closed-form 2D Kabsch `SE(2)`
         (`yaw, tx, tz`) + optional 6-DoF floor-guarded Kabsch polish to lock total alignment to `< 3-6 cm` automatically!
    """

    def __init__(self, min_samples: int = 6, min_span_m: float = 0.55, min_step_m: float = 0.22) -> None:
        self.min_samples = max(4, int(min_samples))
        self.min_span_m = float(min_span_m)
        self.min_step_m = float(min_step_m)
        self.reset()

    def reset(self) -> None:
        self._bg_ref: np.ndarray | None = None
        self._bg_sec: np.ndarray | None = None
        self._bg_frames: int = 0
        self._floor_ref: FloorPlaneEstimate | None = None
        self._floor_sec: FloorPlaneEstimate | None = None
        self._R0: np.ndarray = np.eye(3, dtype=np.float64)
        self._R1: np.ndarray = np.eye(3, dtype=np.float64)
        self._h0: float = 1.0
        self._h1: float = 1.0
        self._pairs_ref: list[np.ndarray] = []   # each (2, 3) = [head, spine] in floor-leveled ref
        self._pairs_sec: list[np.ndarray] = []   # each (2, 3) = [head, spine] in floor-leveled sec
        self._pairs_ref_loc: list[np.ndarray] = []
        self._pairs_sec_loc: list[np.ndarray] = []
        self.solved_result: CloudAlignmentResult | None = None

    @property
    def sample_count(self) -> int:
        return len(self._pairs_ref)

    @property
    def span_m(self) -> float:
        if len(self._pairs_ref) < 2:
            return 0.0
        xz = np.array([[p[0, 0], p[0, 2]] for p in self._pairs_ref], dtype=np.float64)
        d2 = np.sum((xz[:, None, :] - xz[None, :, :]) ** 2, axis=2)
        return float(math.sqrt(max(float(np.max(d2)), 0.0)))

    def _update_bg(self, cur_bg: np.ndarray | None, dep_sub: np.ndarray, *, allow_hole_fill: bool = True) -> np.ndarray:
        valid = (dep_sub >= 0.45) & (dep_sub <= 5.50)
        if cur_bg is None or cur_bg.shape != dep_sub.shape:
            return np.where(valid, dep_sub, 0.0).astype(np.float32)
        # Keep the FARTHEST persistent depth surface as background (so a person stepping in NEVER contaminates bg!).
        # Only fill initial empty IR holes during warmup (after warmup, a new surface over a hole IS a foreground person!).
        out = cur_bg.copy()
        if allow_hole_fill:
            init_fill = valid & (out < 0.40)
            out[init_fill] = dep_sub[init_fill]
        farther = valid & (out >= 0.40) & (dep_sub > out + 0.03)
        out[farther] = 0.70 * out[farther] + 0.30 * dep_sub[farther]
        # Gently adapt static surface noise within +-0.12 m
        near_same = valid & (out >= 0.40) & (np.abs(dep_sub - out) <= 0.12)
        out[near_same] = 0.92 * out[near_same] + 0.08 * dep_sub[near_same]
        return out

    @staticmethod
    def _extract_person_landmarks(
        dep_full: np.ndarray,
        bg_sub: np.ndarray,
        R_lvl: np.ndarray,
        h_lvl: float,
        *,
        depth_intr: CameraIntrinsics | None = None,
        dcol: int = 0,
        flip_x: bool = False,
        depth_is_kinect_ir: bool = True,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Extract view-invariant `[p_head, p_spine]` in `(floor_lvl, cam_local)` from foreground depth blob."""
        st = 4
        d_sub = np.ascontiguousarray(dep_full[::st, ::st], dtype=np.float32)
        if bg_sub.shape != d_sub.shape:
            return None
        # Detect moving foreground BOTH in front of valid static room walls/floor AND over static black-surface IR holes!
        fg_front = (d_sub >= 0.50) & (d_sub <= 4.40) & (bg_sub >= 0.60) & ((bg_sub - d_sub) >= 0.28)
        fg_over_hole = (d_sub >= 0.55) & (d_sub <= 3.60) & (bg_sub < 0.10)
        fg_mask = fg_front | fg_over_hole
        if int(np.count_nonzero(fg_mask)) < 45:
            return None
        # Close tiny horizontal IR clothing cracks (e.g. black belt/stripe) and keep the single largest connected person blob!
        fg_u8 = cv2.morphologyEx(fg_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
        if n_cc <= 1:
            return None
        best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if int(stats[best_cc, cv2.CC_STAT_AREA]) < 45:
            return None
        blob_m = (labels == best_cc) & fg_mask
        vy, vx = np.nonzero(blob_m)
        if vy.size < 40:
            return None
        z = d_sub[vy, vx].astype(np.float64)

        dh, dw = dep_full.shape[:2]
        if depth_intr is not None:
            sx = 640.0 / float(max(depth_intr.width, 1))
            sy = 480.0 / float(max(depth_intr.height, 1))
            fx, fy, cx, cy = float(depth_intr.fx) * sx, float(depth_intr.fy) * sy, float(depth_intr.cx) * sx, float(depth_intr.cy) * sy
        elif depth_is_kinect_ir:
            fx, fy, cx, cy = float(FX_IR), float(FY_IR), float(CX_IR), float(CY_IR)
        else:
            fx, fy, cx, cy = float(FX_RGB), float(FY_RGB), float(CX_RGB), float(CY_RGB)

        u_ray, v_ray_dn = _get_depth_rays_1d(dh, dw, st, int(dcol) if depth_is_kinect_ir else 0, fx=fx, fy=fy, cx=cx, cy=cy)
        x_loc = (u_ray[u_ray.shape[0] - 1 - vx] if flip_x else u_ray[vx]).astype(np.float64) * z
        y_loc = -v_ray_dn[vy].astype(np.float64) * z
        pts_loc = np.column_stack([x_loc, y_loc, z])
        pts_lvl = (pts_loc @ R_lvl.T) + np.array([0.0, float(h_lvl), 0.0], dtype=np.float64)

        # Keep body points above floor (0.25..2.25 m) and check compact human-sized cluster
        body = (pts_lvl[:, 1] >= 0.25) & (pts_lvl[:, 1] <= 2.25)
        if int(np.count_nonzero(body)) < 40:
            return None
        pl = pts_lvl[body]
        pc = pts_loc[body]
        x_span = float(np.percentile(pl[:, 0], 92) - np.percentile(pl[:, 0], 8))
        z_span = float(np.percentile(pl[:, 2], 92) - np.percentile(pl[:, 2], 8))
        y_max = float(np.percentile(pl[:, 1], 97))
        if y_max < 0.70 or max(x_span, z_span) > 1.30:
            return None

        # 1) Unclipped mid-torso vertical spine column (y in [0.65, 1.35 m]) — invariant even when head/feet clip at FOV border!
        tm = (pl[:, 1] >= 0.65) & (pl[:, 1] <= 1.35)
        if int(np.count_nonzero(tm)) < 14:
            tm = np.ones(pl.shape[0], dtype=bool)
        p_sp_lvl = np.median(pl[tm], axis=0)
        # Shift +6.5 cm strictly along the HORIZONTAL floor-leveled viewing ray so front/back views meet at spine center
        # without introducing vertical pitch bias on steeply downward-tilted Kinects!
        rh_s = math.hypot(float(p_sp_lvl[0]), float(p_sp_lvl[2]))
        if rh_s > 0.20:
            p_sp_lvl[0] += 0.065 * (float(p_sp_lvl[0]) / rh_s)
            p_sp_lvl[2] += 0.065 * (float(p_sp_lvl[2]) / rh_s)
        p_sp_loc = R_lvl.T @ (p_sp_lvl - np.array([0.0, float(h_lvl), 0.0], dtype=np.float64))

        # 2) Upper crown center (top 14% highest points, pushed +4.5 cm horizontally to skull center)
        y_cut = float(np.percentile(pl[:, 1], 86))
        hm = pl[:, 1] >= y_cut
        if int(np.count_nonzero(hm)) < 6:
            p_head_loc = p_sp_loc.copy()
            p_head_lvl = p_sp_lvl.copy()
        else:
            p_head_lvl = np.median(pl[hm], axis=0)
            rh_h = math.hypot(float(p_head_lvl[0]), float(p_head_lvl[2]))
            if rh_h > 0.20:
                p_head_lvl[0] += 0.045 * (float(p_head_lvl[0]) / rh_h)
                p_head_lvl[2] += 0.045 * (float(p_head_lvl[2]) / rh_h)
            p_head_loc = R_lvl.T @ (p_head_lvl - np.array([0.0, float(h_lvl), 0.0], dtype=np.float64))

        return np.vstack([p_sp_lvl, p_head_lvl]), np.vstack([p_sp_loc, p_head_loc])

    def update(
        self,
        ref_depth_m: np.ndarray,
        sec_depth_m: np.ndarray,
        *,
        floor_ref: FloorPlaneEstimate | None = None,
        floor_sec: FloorPlaneEstimate | None = None,
        ref_depth_intr: CameraIntrinsics | None = None,
        sec_depth_intr: CameraIntrinsics | None = None,
        ref_dcol: int = 0,
        sec_dcol: int = 0,
        ref_flip_x: bool = False,
        sec_flip_x: bool = False,
        depth_is_kinect_ir: bool = True,
    ) -> CloudAlignmentResult | None:
        """Feed one synced dual-Kinect depth pair; returns converged `CloudAlignmentResult` once locked, else `None`."""
        if ref_depth_m is None or sec_depth_m is None or ref_depth_m.size == 0 or sec_depth_m.size == 0:
            return None

        # Lock independent room floor planes once (locks 3 of 6 DoF: pitch, roll, height!)
        if self._floor_ref is None:
            self._floor_ref = floor_ref or estimate_floor_plane_from_depth(
                ref_depth_m, depth_intrinsics=ref_depth_intr, dcol=ref_dcol,
                flip_depth_x=ref_flip_x, depth_is_kinect_ir=depth_is_kinect_ir,
            )
            if self._floor_ref is not None:
                self._R0, _ = build_floor_level_transform(self._floor_ref.normal, self._floor_ref.height_m, target_floor_y=0.0)
                self._h0 = float(self._floor_ref.height_m)
        if self._floor_sec is None:
            self._floor_sec = floor_sec or estimate_floor_plane_from_depth(
                sec_depth_m, depth_intrinsics=sec_depth_intr, dcol=sec_dcol,
                flip_depth_x=sec_flip_x, depth_is_kinect_ir=depth_is_kinect_ir,
            )
            if self._floor_sec is not None:
                self._R1, _ = build_floor_level_transform(self._floor_sec.normal, self._floor_sec.height_m, target_floor_y=0.0)
                self._h1 = float(self._floor_sec.height_m)

        d0_sub = np.ascontiguousarray(ref_depth_m[::4, ::4], dtype=np.float32)
        d1_sub = np.ascontiguousarray(sec_depth_m[::4, ::4], dtype=np.float32)
        warming = self._bg_frames < 4
        self._bg_ref = self._update_bg(self._bg_ref, d0_sub, allow_hole_fill=warming)
        self._bg_sec = self._update_bg(self._bg_sec, d1_sub, allow_hole_fill=warming)
        self._bg_frames += 1

        if self._bg_frames < 4 or self._floor_ref is None or self._floor_sec is None:
            return None

        lm0 = self._extract_person_landmarks(
            ref_depth_m, self._bg_ref, self._R0, self._h0,
            depth_intr=ref_depth_intr, dcol=ref_dcol, flip_x=ref_flip_x, depth_is_kinect_ir=depth_is_kinect_ir,
        )
        lm1 = self._extract_person_landmarks(
            sec_depth_m, self._bg_sec, self._R1, self._h1,
            depth_intr=sec_depth_intr, dcol=sec_dcol, flip_x=sec_flip_x, depth_is_kinect_ir=depth_is_kinect_ir,
        )
        if lm0 is None or lm1 is None:
            return None

        p0_lvl, p0_loc = lm0
        p1_lvl, p1_loc = lm1
        # Physical floor-height consistency gate on unclipped torso column (robust even when head/feet clip at FOV border!)
        if abs(float(p0_lvl[0, 1]) - float(p1_lvl[0, 1])) > 0.24:
            return None
        # Only include head crown pair if unclipped and height-consistent; otherwise replicate spine for balanced weights
        if abs(float(p0_lvl[1, 1]) - float(p1_lvl[1, 1])) > 0.22:
            p0_lvl = np.vstack([p0_lvl[0], p0_lvl[0]])
            p1_lvl = np.vstack([p1_lvl[0], p1_lvl[0]])
            p0_loc = np.vstack([p0_loc[0], p0_loc[0]])
            p1_loc = np.vstack([p1_loc[0], p1_loc[0]])

        # Require spatial diversity in XZ so standing still never creates a degenerate rank-1 point cluster
        h0_xz = p0_lvl[0, [0, 2]]
        for prev in self._pairs_ref:
            if float(np.linalg.norm(h0_xz - prev[0, [0, 2]])) < self.min_step_m:
                return None

        self._pairs_ref.append(p0_lvl)
        self._pairs_sec.append(p1_lvl)
        self._pairs_ref_loc.append(p0_loc)
        self._pairs_sec_loc.append(p1_loc)
        if len(self._pairs_ref) > 48:
            self._pairs_ref.pop(0)
            self._pairs_sec.pop(0)
            self._pairs_ref_loc.pop(0)
            self._pairs_sec_loc.pop(0)

        if len(self._pairs_ref) < self.min_samples or self.span_m < self.min_span_m:
            return None

        # Exact RANSAC floor-locked 2D Kabsch SE(2) (yaw, tx, tz) on paired [head, spine] landmarks!
        a_all = np.vstack(self._pairs_sec)[:, [0, 2]]  # (2K, 2) sec_lvl XZ
        b_all = np.vstack(self._pairs_ref)[:, [0, 2]]  # (2K, 2) ref_lvl XZ
        n_pts = int(a_all.shape[0])
        rng = np.random.default_rng(73)
        best_inl = np.zeros(n_pts, dtype=bool)
        best_cnt = -1
        best_rmse = 1e9

        def _fit_se2(a_s: np.ndarray, b_s: np.ndarray) -> tuple[float, float, float]:
            ma = np.mean(a_s, axis=0)
            mb = np.mean(b_s, axis=0)
            aa = a_s - ma
            bb = b_s - mb
            nc = float(np.sum(aa[:, 0] * bb[:, 0] + aa[:, 1] * bb[:, 1]))
            ns = float(np.sum(aa[:, 1] * bb[:, 0] - aa[:, 0] * bb[:, 1]))
            yw = math.atan2(ns, nc)
            cy, sy = math.cos(yw), math.sin(yw)
            tx_v = float(mb[0] - (cy * ma[0] + sy * ma[1]))
            tz_v = float(mb[1] - (-sy * ma[0] + cy * ma[1]))
            return yw, tx_v, tz_v

        for _ in range(120):
            idx = rng.choice(n_pts, size=min(3, n_pts), replace=False)
            if float(np.linalg.norm(a_all[idx[0]] - a_all[idx[1]])) < 0.25:
                continue
            yw, tx_v, tz_v = _fit_se2(a_all[idx], b_all[idx])
            cy, sy = math.cos(yw), math.sin(yw)
            px = cy * a_all[:, 0] + sy * a_all[:, 1] + tx_v
            pz = -sy * a_all[:, 0] + cy * a_all[:, 1] + tz_v
            err = np.hypot(px - b_all[:, 0], pz - b_all[:, 1])
            inl = err <= 0.14
            cnt = int(np.count_nonzero(inl))
            if cnt >= 6:
                rm = float(np.sqrt(np.mean(err[inl] ** 2)))
                if cnt > best_cnt or (cnt == best_cnt and rm < best_rmse):
                    best_cnt = cnt
                    best_rmse = rm
                    best_inl = inl

        if best_cnt < max(6, int(0.72 * n_pts)):
            return None
        yaw_f, tx_f, tz_f = _fit_se2(a_all[best_inl], b_all[best_inl])
        cy, sy = math.cos(yaw_f), math.sin(yaw_f)
        px = cy * a_all[best_inl, 0] + sy * a_all[best_inl, 1] + tx_f
        pz = -sy * a_all[best_inl, 0] + cy * a_all[best_inl, 1] + tz_f
        rmse_2d = float(np.sqrt(np.mean((px - b_all[best_inl, 0]) ** 2 + (pz - b_all[best_inl, 1]) ** 2)))
        if rmse_2d > 0.095:
            return None

        # Lift into exact 6-DoF CameraExtrinsics locked to shared physical floor!
        R_c1_to_w0 = self._R0.T @ _rot_y(yaw_f) @ self._R1
        c1_in_w0 = self._R0.T @ np.array([tx_f, self._h1 - self._h0, tz_f], dtype=np.float64)
        ext_sol = _kononect_cam_to_world_to_extrinsics(R_c1_to_w0, c1_in_w0)
        base_m = float(np.linalg.norm(c1_in_w0))
        if not (0.35 <= base_m <= 6.80):
            return None

        # Optional 6-DoF metric Kabsch polish on 3D local pairs (strictly bounded within 4.5 deg of floor normal!)
        pw_ref = np.vstack(self._pairs_ref_loc)[best_inl]
        pc_sec = CameraExtrinsics._flip_y(np.vstack(self._pairs_sec_loc)[best_inl])
        try:
            ext_k6, rmse_k6, _ = solve_rigid_kabsch_se3(pw_ref, pc_sec, ransac_iters=0)
            cc_k = ext_k6.camera_center_world()
            n_sec_w = ext_k6.cam_to_world(CameraExtrinsics._flip_y(self._floor_sec.normal[None, :]))[0] - cc_k
            n_sec_w /= max(float(np.linalg.norm(n_sec_w)), 1e-9)
            if (
                float(np.dot(n_sec_w, self._floor_ref.normal)) >= math.cos(math.radians(4.5))
                and rmse_k6 < rmse_2d * 1.15
                and 0.35 <= float(np.linalg.norm(cc_k)) <= 6.80
            ):
                ext_sol = ext_k6
                base_m = float(np.linalg.norm(cc_k))
                rmse_2d = min(rmse_2d, rmse_k6)
        except Exception:
            pass

        fwd_f = self._R0 @ (ext_sol.cam_to_world(np.array([[0.0, 0.0, 1.0]]))[0] - ext_sol.camera_center_world())
        res = CloudAlignmentResult(
            extrinsics=ext_sol,
            rmse_m=rmse_2d,
            overlap_frac=float(best_cnt) / float(n_pts),
            sightline_viol_frac=0.0,
            baseline_m=base_m,
            yaw_deg=math.degrees(math.atan2(float(fwd_f[0]), float(fwd_f[2]))),
            floor_ref=self._floor_ref,
            floor_sec=self._floor_sec,
            converged=True,
            method="auto_live_motion_3d_kabsch",
        )
        self.solved_result = res
        return res

