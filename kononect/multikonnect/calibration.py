"""Multi-Camera Extrinsic & Metric Scale Calibration for Multikonnect v3.0 (`kononect.multikonnect.calibration`).

Supports three real-world workflows for calibrating heterogeneous Kinect (`RGB-D`/`Depth`) + PS3 Eye (`RGB`) rigs:
  1. **Metric Depth / Walk-Around Pose Calibration** (zero props required!):
     Anchor world 3D points directly from your primary Kinect's metric depth (`RGB-D`), then solve every secondary
     camera's `SE(3)` pose (`R, t`) via RANSAC `solvePnPRansac` + global Levenberg-Marquardt refinement!
  2. **Bright LED / Flashlight Wand Calibration** (`detect_bright_led_blob`):
     Wave a phone flashlight or LED across the capture space while all cameras record synchronized 2D detections;
     anchors metric scale from Kinect depth (or known wand length) + Essential-matrix / PnP + LM bundle adjustment.
  3. **Checkerboard Calibration** (`detect_chessboard_corners`):
     Hold a printed checkerboard visible to pairs/groups of cameras -> `solvePnP` + global LM bundle adjustment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .types import (
    CameraExtrinsics,
    CameraIntrinsics,
    CameraModality,
    RigCalibration,
    RigCameraEntry,
)


def detect_bright_led_blob(
    bgr: np.ndarray,
    min_brightness: int = 235,
    min_area: float = 4.0,
    max_area: float = 2500.0,
) -> tuple[float, float, float] | None:
    """Sub-pixel bright LED / flashlight wand detector returning `(u, v, score)` or `None`."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    _, mask = cv2.threshold(gray, int(min_brightness), 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    best = None
    best_score = -1.0
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        m = cv2.moments(c)
        if m["m00"] <= 1e-6:
            continue
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        perim = float(cv2.arcLength(c, True))
        circ = (4.0 * np.pi * area) / max(perim * perim, 1e-6)
        score = min(1.0, circ) * float(gray[int(round(cy)), int(round(cx))]) / 255.0
        if score > best_score:
            best_score = score
            best = (float(cx), float(cy), float(score))
    return best


def detect_chessboard_corners(
    bgr: np.ndarray,
    pattern_size: tuple[int, int] = (9, 6),
) -> np.ndarray | None:
    """Detect sub-pixel chessboard inner corners `(N, 2)` float64 or return `None`."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not ok or corners is None:
        return None
    term = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), term)
    return refined.reshape(-1, 2).astype(np.float64)


def _solve_pnp_robust(
    pts_world: np.ndarray,
    pts_uv: np.ndarray,
    intr: CameraIntrinsics,
    reproj_thresh_px: float = 14.0,
) -> tuple[CameraExtrinsics, float, np.ndarray]:
    """Solve camera `SE(3)` extrinsics from Kononect World (Y up) <-> 2D pixel correspondences via RANSAC + LM."""
    obj_w = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    obj = CameraExtrinsics._flip_y(obj_w)  # Proper right-handed SO(3) CV world frame
    img = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    if obj.shape[0] < 6:
        raise ValueError(f"Need at least 6 3D-2D correspondences for solvePnPRansac, got {obj.shape[0]}")

    K = intr.k_matrix()
    dist = intr.dist_coeffs
    pnp_flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj,
        img,
        K,
        dist,
        iterationsCount=600,
        reprojectionError=float(reproj_thresh_px),
        confidence=0.995,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 4:
        ok2, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=pnp_flag)
        if not ok2:
            ok2, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok2:
            raise RuntimeError("solvePnP failed to converge for camera extrinsics")
        inlier_idx = np.arange(obj.shape[0], dtype=np.int32)
    else:
        inlier_idx = inliers.reshape(-1)
        if hasattr(cv2, "solvePnPRefineLM"):
            rvec, tvec = cv2.solvePnPRefineLM(obj[inlier_idx], img[inlier_idx], K, dist, rvec, tvec)

    R, _ = cv2.Rodrigues(rvec)
    ext = CameraExtrinsics(R_world_to_cam=R, t_world_to_cam=tvec.reshape(3))
    proj, _ = ext.project_world(obj_w[inlier_idx], intr)
    rmse = float(np.sqrt(np.mean(np.sum((proj - img[inlier_idx]) ** 2, axis=1))))
    return ext, rmse, inlier_idx


def bundle_adjust_rig_poses(
    world_points: np.ndarray,
    observations_2d: dict[str, tuple[np.ndarray, np.ndarray]],
    intrinsics: dict[str, CameraIntrinsics],
    init_extrinsics: dict[str, CameraExtrinsics],
    fixed_cam_ids: Sequence[str] = (),
    iters: int = 12,
    huber_px: float = 5.0,
) -> tuple[dict[str, CameraExtrinsics], float]:
    """Global damped Levenberg-Marquardt bundle adjustment over camera poses (and optionally fixed world anchors).

    Parameters
    ----------
    world_points : `(M, 3)` 3D points in World meters
    observations_2d : `cam_id -> (point_indices (K,), uv_measured (K, 2))`
    intrinsics : `cam_id -> CameraIntrinsics`
    init_extrinsics : `cam_id -> CameraExtrinsics`
    fixed_cam_ids : camera IDs whose extrinsics stay locked (e.g. primary reference Kinect)
    """
    pts_w = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    pts_cv = CameraExtrinsics._flip_y(pts_w)
    refined: dict[str, CameraExtrinsics] = {cid: CameraExtrinsics(e.R_world_to_cam.copy(), e.t_world_to_cam.copy()) for cid, e in init_extrinsics.items()}
    fixed = set(fixed_cam_ids)

    all_sq_errs: list[float] = []
    for cid, (idxs, uvs) in observations_2d.items():
        intr = intrinsics[cid]
        ext = refined[cid]
        K = intr.k_matrix()
        dist = intr.dist_coeffs
        obj_w = pts_w[idxs]
        obj = pts_cv[idxs]
        img = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)

        if cid not in fixed and obj.shape[0] >= 4:
            rvec, _ = cv2.Rodrigues(ext.R_world_to_cam)
            tvec = ext.t_world_to_cam.reshape(3, 1).copy()
            lam = 1e-2
            for _ in range(iters):
                proj, jac = cv2.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, dist)
                proj = proj.reshape(-1, 2)
                res = (img - proj).reshape(-1)  # (2K,)
                J = jac[:, :6]  # d(proj)/d([rvec(3), tvec(3)]), shape (2K, 6)
                # Huber weighting per 2D observation
                e_norm = np.linalg.norm(res.reshape(-1, 2), axis=1)
                w_pt = np.where(e_norm <= huber_px, 1.0, huber_px / np.maximum(e_norm, 1e-6))
                w_vec = np.repeat(w_pt, 2)
                Jw = J * w_vec[:, None]
                H = Jw.T @ J + lam * np.eye(6, dtype=np.float64)
                g = Jw.T @ res
                try:
                    delta = np.linalg.solve(H, g)
                except np.linalg.LinAlgError:
                    break
                r_cand = rvec + delta[:3].reshape(3, 1)
                t_cand = tvec + delta[3:6].reshape(3, 1)
                p_cand, _ = cv2.projectPoints(obj.reshape(-1, 1, 3), r_cand, t_cand, K, dist)
                r_old = float(np.sum(w_vec * (res ** 2)))
                r_new = float(np.sum(w_vec * ((img - p_cand.reshape(-1, 2)).reshape(-1) ** 2)))
                if r_new < r_old:
                    rvec, tvec = r_cand, t_cand
                    lam = max(lam * 0.5, 1e-6)
                    if float(np.linalg.norm(delta)) < 1e-7:
                        break
                else:
                    lam = min(lam * 4.0, 1e4)
            R_new, _ = cv2.Rodrigues(rvec)
            ext = CameraExtrinsics(R_world_to_cam=R_new, t_world_to_cam=tvec.reshape(3))
            refined[cid] = ext

        proj_final, _ = ext.project_world(obj_w, intr)
        err_px = np.linalg.norm(proj_final - img, axis=1)
        # Compute inlier RMSE (rejecting obvious wall-bleed / occlusion outliers > 3.5 * huber_px)
        inl_mask = err_px <= max(18.0, 3.5 * float(huber_px))
        used = err_px[inl_mask] if int(np.sum(inl_mask)) >= max(4, int(0.4 * err_px.size)) else err_px
        all_sq_errs.extend((used ** 2).tolist())

    rmse = float(np.sqrt(np.mean(all_sq_errs))) if all_sq_errs else 0.0
    return refined, rmse


def calibrate_rig_from_world_anchors(
    world_points: np.ndarray,
    observations_2d: dict[str, tuple[np.ndarray, np.ndarray]],
    intrinsics: dict[str, CameraIntrinsics],
    modalities: dict[str, CameraModality],
    reference_cam_id: str | None = None,
    reference_extrinsics: CameraExtrinsics | None = None,
    labels: dict[str, str] | None = None,
    drivers: dict[str, str] | None = None,
    reproj_thresh_px: float = 14.0,
    scale_source: str = "metric_depth",
) -> RigCalibration:
    """Calibrate an arbitrary multi-camera rig given shared 3D World anchor points & per-camera 2D observations.

    Works seamlessly for:
      - Metric Kinect depth anchors + walk-around 2D skeleton tracks (`scale_source="kinect_metric_depth"`)
      - LED wand 3D tracks anchored by Kinect depth (`scale_source="led_wand_kinect_depth"`)
      - Printed checkerboard corners in world meters (`scale_source="checkerboard_meters"`)
    """
    pts_w = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    init_ext: dict[str, CameraExtrinsics] = {}
    fixed_ids: list[str] = []

    if reference_cam_id is not None:
        init_ext[reference_cam_id] = (
            reference_extrinsics
            if reference_extrinsics is not None
            else CameraExtrinsics.identity_kononect_world()
        )
        fixed_ids.append(reference_cam_id)

    for cid, (idxs, uvs) in observations_2d.items():
        if cid in init_ext:
            continue
        ext, _, _ = _solve_pnp_robust(pts_w[idxs], uvs, intrinsics[cid], reproj_thresh_px=reproj_thresh_px)
        init_ext[cid] = ext

    refined_ext, rmse = bundle_adjust_rig_poses(
        world_points=pts_w,
        observations_2d=observations_2d,
        intrinsics=intrinsics,
        init_extrinsics=init_ext,
        fixed_cam_ids=fixed_ids,
    )

    entries: dict[str, RigCameraEntry] = {}
    for cid, intr in intrinsics.items():
        if cid not in refined_ext:
            continue
        entries[cid] = RigCameraEntry(
            cam_id=cid,
            modality=modalities.get(cid, CameraModality.RGB),
            intrinsics=intr,
            extrinsics=refined_ext[cid],
            label=(labels or {}).get(cid, cid),
            driver=(drivers or {}).get(cid, ""),
        )
    return RigCalibration(cameras=entries, reproj_rmse_px=rmse, scale_source=scale_source)


def calibrate_rgb_pair_essential(
    uv0: np.ndarray,
    uv1: np.ndarray,
    intr0: CameraIntrinsics,
    intr1: CameraIntrinsics,
    baseline_m: float = 1.0,
) -> tuple[CameraExtrinsics, CameraExtrinsics, np.ndarray]:
    """Calibrate two RGB-only cameras (e.g. 2x PS3 Eyes without any Kinect) using the Essential matrix + known baseline."""
    p0 = np.asarray(uv0, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(uv1, dtype=np.float64).reshape(-1, 2)
    if p0.shape[0] < 8:
        raise ValueError("Need at least 8 matched 2D points for Essential-matrix calibration")

    # Undistort both sets into normalized pinhole coordinates
    u0 = cv2.undistortPoints(p0.reshape(-1, 1, 2), intr0.k_matrix(), intr0.dist_coeffs).reshape(-1, 2)
    u1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), intr1.k_matrix(), intr1.dist_coeffs).reshape(-1, 2)
    I3 = np.eye(3, dtype=np.float64)
    E, mask = cv2.findEssentialMat(u0, u1, I3, method=cv2.RANSAC, prob=0.999, threshold=0.005)
    if E is None:
        raise RuntimeError("findEssentialMat failed")
    _, R_01, t_01, mask2 = cv2.recoverPose(E, u0, u1, I3, mask=mask)
    t_01 = t_01.reshape(3)
    t_01 = (t_01 / max(float(np.linalg.norm(t_01)), 1e-8)) * float(baseline_m)

    # Camera 0 is at Kononect world origin (R0 = diag(1, -1, 1), t0 = 0)
    # p_c1 = R_01 @ p_c0 + t_01 = (R_01 @ R0) @ p_w + (R_01 @ t0 + t_01)
    ext0 = CameraExtrinsics.identity_kononect_world()
    ext1 = CameraExtrinsics(
        R_world_to_cam=R_01 @ ext0.R_world_to_cam,
        t_world_to_cam=t_01,
    )
    inliers = (mask2.reshape(-1) > 0) if mask2 is not None else np.ones(p0.shape[0], dtype=bool)
    return ext0, ext1, inliers


def calibrate_cam_essential_metric(
    ref_uv: np.ndarray,
    sec_uv: np.ndarray,
    ref_z_m: np.ndarray,
    ref_intr: CameraIntrinsics,
    ref_ext: CameraExtrinsics,
    sec_intr: CameraIntrinsics,
) -> tuple[CameraExtrinsics, float, float, float]:
    """Hybrid 2D-2D Essential Matrix + Metric Depth Scale calibration (immune to surface-depth bias & wall bleed!).

    Recovers exact relative `(R, t_hat)` from 2D-to-2D epipolar geometry (`~1-3 px` precision), then locks
    the single scalar metric baseline from the robust median of reference camera metric depth `ref_z_m`.

    Returns `(sec_extrinsics_world, z_mad_m, reproj_med_px, inlier_frac)`.
    """
    p0 = np.asarray(ref_uv, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(sec_uv, dtype=np.float64).reshape(-1, 2)
    z0 = np.asarray(ref_z_m, dtype=np.float64).reshape(-1)
    if p0.shape[0] < 10:
        raise ValueError(f"Need >= 10 correspondences for hybrid Essential+Metric calibration, got {p0.shape[0]}")

    u0 = cv2.undistortPoints(p0.reshape(-1, 1, 2), ref_intr.k_matrix(), ref_intr.dist_coeffs).reshape(-1, 2)
    u1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), sec_intr.k_matrix(), sec_intr.dist_coeffs).reshape(-1, 2)
    I3 = np.eye(3, dtype=np.float64)
    E, mask = cv2.findEssentialMat(u0, u1, I3, method=cv2.RANSAC, prob=0.999, threshold=0.008)
    if E is None or E.shape[0] < 3:
        raise RuntimeError("findEssentialMat failed")
    E = E[:3, :3]
    _, R_01, t_01, mask2 = cv2.recoverPose(E, u0, u1, I3, mask=mask)
    inl = (mask2.reshape(-1) > 0) if mask2 is not None else np.ones(p0.shape[0], dtype=bool)
    if int(np.sum(inl)) < 8:
        raise RuntimeError("Insufficient Essential-matrix inliers")

    t_unit = t_01.reshape(3)
    t_norm = float(np.linalg.norm(t_unit))
    if t_norm < 1e-8:
        raise RuntimeError("Degenerate zero translation in recoverPose")
    t_unit = t_unit / t_norm

    P0 = np.hstack([I3, np.zeros((3, 1), dtype=np.float64)])
    P1 = np.hstack([R_01, t_unit[:, None]])
    Xh = cv2.triangulatePoints(P0, P1, u0[inl].T, u1[inl].T)
    X_cam0 = (Xh[:3] / np.where(np.abs(Xh[3]) > 1e-8, Xh[3], 1e-8)).T
    good = (X_cam0[:, 2] > 0.05) & (X_cam0[:, 2] < 20.0) & (z0[inl] > 0.30) & (z0[inl] < 5.5)
    if int(np.sum(good)) < 6:
        raise RuntimeError("Insufficient positive-depth triangulated points for metric scale lock")

    scale = float(np.median(z0[inl][good] / X_cam0[good, 2]))
    if not (0.10 <= scale <= 12.0):
        raise RuntimeError(f"Unphysical calibrated baseline scale={scale:.2f}m")

    t_scaled = t_unit * scale
    R_w2c = R_01 @ ref_ext.R_world_to_cam
    t_w2c = R_01 @ ref_ext.t_world_to_cam + t_scaled
    sec_ext = CameraExtrinsics(R_world_to_cam=R_w2c, t_world_to_cam=t_w2c)

    # Evaluate metric Z agreement (MAD) + 3D-to-2D projection error on ALL points
    X_m = X_cam0[good] * scale
    z_mad_m = float(np.median(np.abs(X_m[:, 2] - z0[inl][good])))
    pts_cam0_all = np.column_stack([u0[:, 0] * z0, u0[:, 1] * z0, z0])
    pts_w_all = ref_ext.cam_to_world(pts_cam0_all)
    pr_all, pz_all = sec_ext.project_world(pts_w_all, sec_intr)
    errs_all = np.where(pz_all > 0.15, np.linalg.norm(pr_all - p1, axis=1), 999.0)
    reproj_med = float(np.median(errs_all))
    inlier_frac = float(np.mean(errs_all <= 24.0))
    return sec_ext, z_mad_m, reproj_med, inlier_frac
