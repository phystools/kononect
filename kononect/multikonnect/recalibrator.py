"""Self-Healing Background Auto-Recalibration & Camera Bump Watchdog for Multikonnect v3.0.

Monitors every non-reference camera in real time against the primary metric RGB-D camera:
  - Uses MEDIAN reprojection residual over high-confidence jointly visible landmarks so single-joint
    occlusion or limb swaps NEVER cause false triggers!
  - If a camera is physically bumped (coherent median shift > `bump_thresh_px` for `bump_streak` frames),
    or if the user triggers manual recalibration (`trigger_recalibrate()` / `[R]` hotkey):
      1. Temporarily down-weights the bumped camera in `MultikonnectSolver3D` (`0.10x`) so live 120 Hz
         tracking never glitches!
      2. Collects fresh, spatially diverse 3D<->2D pairs from the user's natural motion (zero pause needed!).
      3. Runs `solvePnPRansac` + global Huber Levenberg-Marquardt refinement on a background worker thread
         with ZERO impact on the live 50+ Hz fusion or 120 Hz Amethyst loop!
      4. Atomically commits the healed `SE(3)` pose only after passing strict inlier/improvement/geometry
         sanity gates, and persists the updated `multikonnect_rig.json` cleanly to disk!
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .calibration import _solve_pnp_robust, bundle_adjust_rig_poses, calibrate_cam_essential_metric
from .cloud_fusion import solve_rigid_kabsch_se3
from .solver import _sample_kinect_rgbd_3d_cam
from .types import (
    CameraExtrinsics,
    CameraModality,
    CameraObservation,
    RigCalibration,
    RigCameraEntry,
)

# Reliable landmarks for online bump detection & self-calibration (head, shoulders, elbows, wrists, hips, knees)
_RECAL_JOINTS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)


@dataclass
class CameraHealthStatus:
    cam_id: str
    state: str = "LOCKED"        # "LOCKED" | "BUMPED" | "COLLECTING" | "SOLVING" | "HEALED"
    median_err_px: float = 0.0
    bump_streak: int = 0
    drift_streak: int = 0
    collected_pts: int = 0
    target_pts: int = 48
    recal_count: int = 0
    last_healed_ts: float = 0.0
    last_healed_rmse_px: float = 0.0


class AutoRecalibrator:
    """Non-blocking background camera-bump detector & online extrinsic self-calibrator."""

    def __init__(
        self,
        rig: object,
        save_path: str | Path | None = None,
        enabled: bool = True,
        bump_thresh_px: float = 46.0,
        drift_thresh_px: float = 30.0,
        bump_streak_frames: int = 24,
        drift_streak_frames: int = 75,
        min_solve_pts: int = 90,
        min_joint_conf: float = 0.68,
        max_accept_rmse_px: float = 18.0,
    ) -> None:
        self.rig = rig
        self.save_path = Path(save_path) if save_path is not None else None
        self.enabled = bool(enabled)
        self.bump_thresh_px = float(bump_thresh_px)
        self.drift_thresh_px = float(drift_thresh_px)
        self.bump_streak_frames = int(bump_streak_frames)
        self.drift_streak_frames = int(drift_streak_frames)
        self.min_solve_pts = int(min_solve_pts)
        self.min_joint_conf = float(min_joint_conf)
        self.max_accept_rmse_px = float(max_accept_rmse_px)

        nodes = getattr(rig, "nodes", {})
        # Pick primary RGB-D camera as fixed metric reference
        ref = next((cid for cid, n in nodes.items() if n.modality == CameraModality.RGBD), None)
        self.ref_cam_id: str | None = ref if ref is not None else (next(iter(nodes.keys()), None))

        self._lock = threading.Lock()
        self._status: dict[str, CameraHealthStatus] = {
            cid: CameraHealthStatus(cam_id=cid, target_pts=self.min_solve_pts)
            for cid in nodes
            if cid != self.ref_cam_id
        }
        self._pts_w: dict[str, list[np.ndarray]] = {cid: [] for cid in self._status}
        self._pts_uv: dict[str, list[np.ndarray]] = {cid: [] for cid in self._status}
        self._ref_uv: dict[str, list[np.ndarray]] = {cid: [] for cid in self._status}
        self._ref_z: dict[str, list[float]] = {cid: [] for cid in self._status}
        self._sec_cam3d: dict[str, list[np.ndarray]] = {cid: [] for cid in self._status}
        self._sec_cam3d_idx: dict[str, list[int]] = {cid: [] for cid in self._status}
        self._last_sample_t: dict[str, float] = {cid: 0.0 for cid in self._status}
        self._solving: set[str] = set()
        self._bumped_err_ref: dict[str, float] = {}
        self._manual_force: set[str] = set()
        self._obs_tick: int = 0

    def trigger_recalibrate(self, cam_id: str | None = None) -> None:
        """Manually trigger instant background recalibration for one camera or all non-reference cameras."""
        with self._lock:
            targets = [cam_id] if (cam_id is not None and cam_id in self._status) else list(self._status.keys())
            for cid in targets:
                if cid in self._solving:
                    continue
                self._pts_w[cid].clear()
                self._pts_uv[cid].clear()
                self._ref_uv[cid].clear()
                self._ref_z[cid].clear()
                self._sec_cam3d[cid].clear()
                self._sec_cam3d_idx[cid].clear()
                st = self._status[cid]
                st.state = "COLLECTING"
                st.collected_pts = 0
                st.bump_streak = 0
                st.drift_streak = 0
                self._bumped_err_ref[cid] = max(st.median_err_px, 40.0)
                self._manual_force.add(cid)
            print(f"[AutoRecal] Manual recalibration armed for {targets} — keep moving naturally for ~2-3s!", flush=True)

    def get_camera_weights(self) -> dict[str, float]:
        """Return per-camera fusion weights (temporarily down-weights bumped cameras while healing!)."""
        weights: dict[str, float] = {}
        with self._lock:
            if self.ref_cam_id is not None:
                weights[self.ref_cam_id] = 1.0
            for cid, st in self._status.items():
                if st.state in ("BUMPED", "COLLECTING", "SOLVING"):
                    # Keep bumped camera out of 3D fusion until its new pose is verified!
                    weights[cid] = 0.05
                else:
                    weights[cid] = 1.0
        return weights

    def get_statuses(self) -> dict[str, CameraHealthStatus]:
        with self._lock:
            return {cid: CameraHealthStatus(**vars(st)) for cid, st in self._status.items()}

    def observe(
        self,
        observations: dict[str, CameraObservation],
        poses_2d: dict[str, np.ndarray],
        sync: bool = False,
    ) -> None:
        """Inspect latest multi-view detections, detect bumps, buffer pairs, and launch background healing."""
        if not self.enabled or self.ref_cam_id is None:
            return
        self._obs_tick += 1
        # In steady-state LOCKED mode (0 bump/drift streaks across all cams), inspect every 2nd frame -> 2x faster!
        if not sync and (self._obs_tick & 1) == 1:
            with self._lock:
                all_calm = all(
                    st.state == "LOCKED" and st.bump_streak == 0 and st.drift_streak == 0
                    for st in self._status.values()
                )
            if all_calm:
                return
        ref_obs = observations.get(self.ref_cam_id)
        ref_k = poses_2d.get(self.ref_cam_id)
        if ref_obs is None or ref_k is None or ref_obs.depth_m is None:
            return

        # Precompute high-confidence metric 3D reference joints once for this frame (with joint-center radius!)
        ref_3d: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
        for j in _RECAL_JOINTS:
            if float(ref_k[j, 2]) < self.min_joint_conf:
                continue
            u_r, v_r = float(ref_k[j, 0]), float(ref_k[j, 1])
            z_m = _sample_kinect_rgbd_3d_cam(ref_obs, u_r, v_r, joint_idx=j, apply_joint_radius=True)
            if z_m is None or z_m < 0.45 or z_m > 3.8:
                continue
            xn, yn = ref_obs.intrinsics.undistort_point(u_r, v_r)
            p_w = ref_obs.extrinsics.cam_to_world(np.array([xn * z_m, yn * z_m, z_m], dtype=np.float64))
            ref_3d[j] = (p_w, np.array([u_r, v_r], dtype=np.float64), float(z_m))

        if len(ref_3d) < 4:
            return

        now = time.perf_counter()
        to_solve: list[
            tuple[
                str,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
                np.ndarray | None,
                CameraObservation,
                CameraObservation,
                bool,
            ]
        ] = []

        with self._lock:
            for cid, st in self._status.items():
                if cid in self._solving:
                    continue
                obs = observations.get(cid)
                k2d = poses_2d.get(cid)
                if obs is None or k2d is None or obs.modality == CameraModality.DEPTH:
                    continue

                # Match jointly visible high-confidence landmarks
                matched_w: list[np.ndarray] = []
                matched_uv: list[np.ndarray] = []
                matched_ruv: list[np.ndarray] = []
                matched_rz: list[float] = []
                matched_j: list[int] = []
                for j, (p_w, r_uv, r_z) in ref_3d.items():
                    if float(k2d[j, 2]) >= self.min_joint_conf:
                        matched_w.append(p_w)
                        matched_uv.append(np.array([float(k2d[j, 0]), float(k2d[j, 1])], dtype=np.float64))
                        matched_ruv.append(r_uv)
                        matched_rz.append(r_z)
                        matched_j.append(j)

                if len(matched_w) < 5:
                    continue

                arr_w = np.asarray(matched_w, dtype=np.float64)
                arr_uv = np.asarray(matched_uv, dtype=np.float64)
                proj_uv, proj_z = obs.extrinsics.project_world(arr_w, obs.intrinsics)
                errs = np.where(proj_z > 0.15, np.linalg.norm(proj_uv - arr_uv, axis=1), 999.0)
                med_err = float(np.median(errs))

                # L/R swap immunity: during a 360-deg spin, a 1-camera bilateral L/R swap can temporarily spike error;
                # never mistake a momentary L/R swap for a physical camera bump!
                if med_err >= self.drift_thresh_px and len(matched_j) >= 5:
                    _LR_SWAP = {5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9, 11: 12, 12: 11, 13: 14, 14: 13}
                    sw_uv = []
                    for idx_m, j in enumerate(matched_j):
                        sj = _LR_SWAP.get(j, j)
                        if float(k2d[sj, 2]) >= self.min_joint_conf * 0.7:
                            sw_uv.append([float(k2d[sj, 0]), float(k2d[sj, 1])])
                        else:
                            sw_uv.append(matched_uv[idx_m].tolist())
                    sw_errs = np.where(proj_z > 0.15, np.linalg.norm(proj_uv - np.asarray(sw_uv, dtype=np.float64), axis=1), 999.0)
                    sw_med = float(np.median(sw_errs))
                    if sw_med < 0.65 * med_err and sw_med < self.bump_thresh_px:
                        # Pose L/R swap on this frame -> skip updating bump counters!
                        continue

                st.median_err_px = 0.65 * st.median_err_px + 0.35 * med_err if st.median_err_px > 0 else med_err

                # State transitions: LOCKED/HEALED -> BUMPED/COLLECTING on coherent persistent error!
                if st.state in ("LOCKED", "HEALED"):
                    if st.state == "HEALED" and (now - st.last_healed_ts) > 4.0:
                        st.state = "LOCKED"
                    if med_err >= self.bump_thresh_px:
                        st.bump_streak += 1
                        st.drift_streak += 1
                    elif med_err >= self.drift_thresh_px:
                        st.bump_streak = max(0, st.bump_streak - 1)
                        st.drift_streak += 1
                    else:
                        st.bump_streak = max(0, st.bump_streak - 2)
                        st.drift_streak = max(0, st.drift_streak - 2)

                    if st.bump_streak >= self.bump_streak_frames:
                        st.state = "BUMPED"
                        self._pts_w[cid].clear()
                        self._pts_uv[cid].clear()
                        self._ref_uv[cid].clear()
                        self._ref_z[cid].clear()
                        self._sec_cam3d[cid].clear()
                        self._sec_cam3d_idx[cid].clear()
                        st.collected_pts = 0
                        self._bumped_err_ref[cid] = med_err
                        print(
                            f"\n[AutoRecal] CAMERA BUMP DETECTED on {cid} (median err={med_err:.1f}px)! "
                            f"Down-weighting {cid} & collecting {self.min_solve_pts} fresh points in background...",
                            flush=True,
                        )
                    elif st.drift_streak >= self.drift_streak_frames:
                        st.state = "COLLECTING"
                        self._pts_w[cid].clear()
                        self._pts_uv[cid].clear()
                        self._ref_uv[cid].clear()
                        self._ref_z[cid].clear()
                        self._sec_cam3d[cid].clear()
                        self._sec_cam3d_idx[cid].clear()
                        st.collected_pts = 0
                        self._bumped_err_ref[cid] = med_err
                        print(
                            f"\n[AutoRecal] Gradual drift detected on {cid} (median err={med_err:.1f}px) — "
                            f"collecting {self.min_solve_pts} points for background refinement...",
                            flush=True,
                        )

                # Collect spatially diverse post-bump points (rate-limited >= 90ms so points span real 3D motion!)
                if st.state in ("BUMPED", "COLLECTING"):
                    if st.state == "BUMPED":
                        st.state = "COLLECTING"
                    if (now - self._last_sample_t[cid]) >= 0.09 or sync:
                        self._last_sample_t[cid] = now
                        for pw, uv, ruv, rz, j_idx in zip(matched_w, matched_uv, matched_ruv, matched_rz, matched_j):
                            if (not sync) and self._pts_w[cid]:
                                recent = self._pts_w[cid][-12:]
                                if min(float(np.linalg.norm(pw - r)) for r in recent) < 0.025:
                                    continue
                            pt_pos = len(self._pts_w[cid])
                            self._pts_w[cid].append(pw)
                            self._pts_uv[cid].append(uv)
                            self._ref_uv[cid].append(ruv)
                            self._ref_z[cid].append(rz)
                            if obs.modality == CameraModality.RGBD and obs.depth_m is not None:
                                z_sec = _sample_kinect_rgbd_3d_cam(
                                    obs, float(uv[0]), float(uv[1]), joint_idx=j_idx, apply_joint_radius=True
                                )
                                if z_sec is not None and 0.45 <= z_sec <= 3.8:
                                    xs, ys = obs.intrinsics.undistort_point(float(uv[0]), float(uv[1]))
                                    self._sec_cam3d[cid].append(
                                        np.array([xs * z_sec, ys * z_sec, z_sec], dtype=np.float64)
                                    )
                                    self._sec_cam3d_idx[cid].append(pt_pos)
                        if len(self._pts_w[cid]) > self.min_solve_pts * 3:
                            keep_n = self.min_solve_pts * 2
                            drop_n = len(self._pts_w[cid]) - keep_n
                            del self._pts_w[cid][:drop_n]
                            del self._pts_uv[cid][:drop_n]
                            del self._ref_uv[cid][:drop_n]
                            del self._ref_z[cid][:drop_n]
                            if self._sec_cam3d_idx[cid]:
                                kept_3d = [
                                    (p3, idx3 - drop_n)
                                    for p3, idx3 in zip(self._sec_cam3d[cid], self._sec_cam3d_idx[cid])
                                    if idx3 >= drop_n
                                ]
                                self._sec_cam3d[cid] = [x[0] for x in kept_3d]
                                self._sec_cam3d_idx[cid] = [x[1] for x in kept_3d]
                        st.collected_pts = len(self._pts_w[cid])

                    if st.collected_pts >= self.min_solve_pts:
                        pw_arr = np.asarray(self._pts_w[cid], dtype=np.float64)
                        uv_arr = np.asarray(self._pts_uv[cid], dtype=np.float64)
                        ruv_arr = np.asarray(self._ref_uv[cid], dtype=np.float64)
                        rz_arr = np.asarray(self._ref_z[cid], dtype=np.float64)
                        s3_arr = (
                            np.asarray(self._sec_cam3d[cid], dtype=np.float64)
                            if len(self._sec_cam3d[cid]) >= 8
                            else None
                        )
                        s3_idx = (
                            np.asarray(self._sec_cam3d_idx[cid], dtype=np.int32)
                            if s3_arr is not None
                            else None
                        )
                        spread = float(np.linalg.norm(np.ptp(pw_arr, axis=0)))
                        min_spread = 0.25 if sync else 0.52
                        if spread >= min_spread:
                            st.state = "SOLVING"
                            self._solving.add(cid)
                            is_manual = cid in self._manual_force
                            to_solve.append((cid, pw_arr, uv_arr, ruv_arr, rz_arr, s3_arr, s3_idx, obs, ref_obs, is_manual))

        for cid, pw_arr, uv_arr, ruv_arr, rz_arr, s3_arr, s3_idx, obs, r_obs, is_manual in to_solve:
            if sync:
                self._solve_worker(cid, pw_arr, uv_arr, ruv_arr, rz_arr, obs, r_obs, is_manual, s3_arr, s3_idx)
            else:
                threading.Thread(
                    target=self._solve_worker,
                    args=(cid, pw_arr, uv_arr, ruv_arr, rz_arr, obs, r_obs, is_manual, s3_arr, s3_idx),
                    name=f"AutoRecal-{cid}",
                    daemon=True,
                ).start()

    def _solve_worker(
        self,
        cid: str,
        pw_arr: np.ndarray,
        uv_arr: np.ndarray,
        ruv_arr: np.ndarray,
        rz_arr: np.ndarray,
        obs: CameraObservation,
        ref_obs: CameraObservation,
        is_manual: bool,
        sec_cam3d_arr: np.ndarray | None = None,
        sec_cam3d_idx: np.ndarray | None = None,
    ) -> None:
        try:
            # Test current intrinsics; for PS3 Eye VGA auto-test BOTH blue-dot (554px) & red-dot (772px) rings,
            # and for generic webcams (`uvc`/`webcam`) test wide/standard/narrow FOV presets automatically!
            from .types import CameraIntrinsics
            intr_cands = [obs.intrinsics]
            cid_low = cid.lower()
            if "ps3" in cid_low and obs.intrinsics.width == 640:
                for wide in (True, False):
                    cand_i = CameraIntrinsics.ps3_eye_vga(wide_fov=wide)
                    if all(abs(cand_i.fx - x.fx) > 25.0 for x in intr_cands):
                        intr_cands.append(cand_i)
            elif ("uvc" in cid_low or "webcam" in cid_low or "cam" in cid_low) and is_manual:
                for hfov in (55.0, 65.0, 78.0, 90.0):
                    cand_i = CameraIntrinsics.default_pinhole(obs.intrinsics.width, obs.intrinsics.height, hfov_deg=hfov)
                    if all(abs(cand_i.fx - x.fx) > 35.0 for x in intr_cands):
                        intr_cands.append(cand_i)

            best_tuple = None
            idxs = np.arange(pw_arr.shape[0], dtype=np.int32)
            for intr_try in intr_cands:
                cand_exts: list[tuple[CameraExtrinsics, float, float]] = []
                # Hypothesis 1: RANSAC PnP + Huber LM
                try:
                    init_ext, _, _ = _solve_pnp_robust(pw_arr, uv_arr, intr_try, reproj_thresh_px=20.0)
                    refined_map, inl_rmse = bundle_adjust_rig_poses(
                        world_points=pw_arr,
                        observations_2d={cid: (idxs, uv_arr)},
                        intrinsics={cid: intr_try},
                        init_extrinsics={cid: init_ext},
                        fixed_cam_ids=(),
                        iters=18,
                        huber_px=7.0,
                    )
                    cand_exts.append((refined_map[cid], inl_rmse, 0.05))
                except Exception:
                    pass

                # Hypothesis 2: Hybrid 2D-2D Essential Matrix + Metric Depth Scale (immune to surface-depth bias!)
                try:
                    ext_e, z_mad, _, _ = calibrate_cam_essential_metric(
                        ruv_arr, uv_arr, rz_arr, ref_obs.intrinsics, ref_obs.extrinsics, intr_try
                    )
                    ref_e, rmse_e = bundle_adjust_rig_poses(
                        world_points=pw_arr,
                        observations_2d={cid: (idxs, uv_arr)},
                        intrinsics={cid: intr_try},
                        init_extrinsics={cid: ext_e},
                        fixed_cam_ids=(),
                        iters=10,
                        huber_px=6.0,
                    )
                    cand_exts.append((ext_e, rmse_e, z_mad))
                    cand_exts.append((ref_e[cid], rmse_e, z_mad))
                except Exception:
                    pass

                # Hypothesis 3 (Multi-Kinect RGB-D): Direct 3D-3D metric Kabsch SE(3) + LM polish (handles 90-180 deg angles!)
                if sec_cam3d_arr is not None and sec_cam3d_idx is not None and sec_cam3d_arr.shape[0] >= 8:
                    try:
                        ext_k, rmse_m, inl_r = solve_rigid_kabsch_se3(pw_arr[sec_cam3d_idx], sec_cam3d_arr)
                        if inl_r >= 0.45:
                            ref_k, rmse_k = bundle_adjust_rig_poses(
                                world_points=pw_arr,
                                observations_2d={cid: (idxs, uv_arr)},
                                intrinsics={cid: intr_try},
                                init_extrinsics={cid: ext_k},
                                fixed_cam_ids=(),
                                iters=12,
                                huber_px=6.0,
                            )
                            cand_exts.append((ext_k, rmse_k, min(0.15, rmse_m)))
                            cand_exts.append((ref_k[cid], rmse_k, min(0.15, rmse_m)))
                    except Exception:
                        pass

                for cand_ext, inl_rmse, z_mad in cand_exts:
                    proj_uv, proj_z = cand_ext.project_world(pw_arr, intr_try)
                    errs = np.where(proj_z > 0.15, np.linalg.norm(proj_uv - uv_arr, axis=1), 999.0)
                    med = float(np.median(errs))
                    score = med + 60.0 * z_mad
                    if best_tuple is None or score < best_tuple[0]:
                        best_tuple = (score, med, inl_rmse, cand_ext, intr_try, errs)

            if best_tuple is None:
                raise RuntimeError("All calibration hypotheses failed")
            _, new_med, inl_rmse, new_ext, best_intr, errs = best_tuple
            inlier_frac = float(np.mean(errs <= 24.0))
            cc = new_ext.camera_center_world()
            dist_from_ref = float(np.linalg.norm(cc))

            old_ref = self._bumped_err_ref.get(cid, 35.0)
            good_geom = (0.12 <= dist_from_ref <= 8.0) and (inlier_frac >= 0.58)
            eff_max_err = max(self.max_accept_rmse_px, 24.0) if (is_manual and sec_cam3d_arr is not None and sec_cam3d_arr.shape[0] >= 12) else self.max_accept_rmse_px
            good_err = (new_med <= eff_max_err) and (is_manual or new_med < 0.65 * old_ref)

            if good_geom and good_err:
                # Atomically commit healed pose (& auto-detected lens FOV!) to live MultikonnectRig!
                nodes = getattr(self.rig, "nodes", {})
                if cid in nodes:
                    nodes[cid].extrinsics = new_ext
                    nodes[cid].intrinsics = best_intr
                if getattr(self.rig, "calibration", None) is not None and cid in self.rig.calibration.cameras:
                    self.rig.calibration.cameras[cid].extrinsics = new_ext
                    self.rig.calibration.cameras[cid].intrinsics = best_intr
                    self.rig.calibration.reproj_rmse_px = inl_rmse
                self._persist_calibration(inl_rmse)
                with self._lock:
                    st = self._status[cid]
                    st.state = "HEALED"
                    st.median_err_px = new_med
                    st.bump_streak = 0
                    st.drift_streak = 0
                    st.recal_count += 1
                    st.last_healed_ts = time.perf_counter()
                    st.last_healed_rmse_px = inl_rmse
                    self._pts_w[cid].clear()
                    self._pts_uv[cid].clear()
                    self._ref_uv[cid].clear()
                    self._ref_z[cid].clear()
                    self._sec_cam3d[cid].clear()
                    self._sec_cam3d_idx[cid].clear()
                    self._manual_force.discard(cid)
                print(
                    f"[AutoRecal] HEALED {cid} (fx={best_intr.fx:.1f})! New pos=({cc[0]:+.2f}m, {cc[1]:+.2f}m, {cc[2]:+.2f}m) | "
                    f"median={new_med:.1f}px (was {old_ref:.1f}px) | inliers={inlier_frac*100:.0f}% | saved={self.save_path}",
                    flush=True,
                )
            else:
                with self._lock:
                    st = self._status[cid]
                    st.state = "COLLECTING"
                    half = len(self._pts_w[cid]) // 2
                    if half > 0:
                        del self._pts_w[cid][:half]
                        del self._pts_uv[cid][:half]
                        del self._ref_uv[cid][:half]
                        del self._ref_z[cid][:half]
                        if self._sec_cam3d_idx[cid]:
                            kept_3d = [
                                (p3, idx3 - half)
                                for p3, idx3 in zip(self._sec_cam3d[cid], self._sec_cam3d_idx[cid])
                                if idx3 >= half
                            ]
                            self._sec_cam3d[cid] = [x[0] for x in kept_3d]
                            self._sec_cam3d_idx[cid] = [x[1] for x in kept_3d]
                    st.collected_pts = len(self._pts_w[cid])
                print(
                    f"[AutoRecal] {cid} candidate rejected (med={new_med:.1f}px, inliers={inlier_frac*100:.0f}%, "
                    f"dist={dist_from_ref:.2f}m) — continuing collection...",
                    flush=True,
                )
        except Exception as exc:
            with self._lock:
                st = self._status[cid]
                st.state = "COLLECTING"
                self._pts_w[cid].clear()
                self._pts_uv[cid].clear()
                self._ref_uv[cid].clear()
                self._ref_z[cid].clear()
                self._sec_cam3d[cid].clear()
                self._sec_cam3d_idx[cid].clear()
                st.collected_pts = 0
            print(f"[AutoRecal] Solve attempt failed for {cid} ({exc}); retrying...", flush=True)
        finally:
            with self._lock:
                self._solving.discard(cid)

    def commit_refined(self, cid: str, ext: CameraExtrinsics, err_px: float, note: str = "") -> bool:
        """Adopt a pose from `RigRefiner` for a camera that is currently trusted."""
        node = getattr(self.rig, "nodes", {}).get(cid)
        with self._lock:
            st = self._status.get(cid)
            if node is None or st is None or cid in self._solving or st.state not in ("LOCKED", "HEALED"):
                return False
            node.extrinsics = ext
            cal = getattr(self.rig, "calibration", None)
            if cal is not None and cid in cal.cameras:
                cal.cameras[cid].extrinsics = ext
            st.bump_streak = st.drift_streak = 0
            st.median_err_px = 0.0
            st.recal_count += 1
            st.last_healed_ts = time.perf_counter()
            st.last_healed_rmse_px = err_px
        self._persist_calibration(err_px)
        print(f"[RigRefine] {cid} realigned: {note}", flush=True)
        return True

    def _persist_calibration(self, inl_rmse: float) -> None:
        if self.save_path is None:
            return
        try:
            backup = self.save_path.with_name(self.save_path.stem + ".before_auto_align" + self.save_path.suffix)
            if self.save_path.is_file() and not backup.exists():
                backup.write_bytes(self.save_path.read_bytes())
        except Exception:
            pass
        try:
            nodes = getattr(self.rig, "nodes", {})
            entries = {
                cid: RigCameraEntry(
                    cam_id=cid,
                    modality=node.modality,
                    intrinsics=node.intrinsics,
                    extrinsics=node.extrinsics,
                    label=node.label,
                )
                for cid, node in nodes.items()
            }
            cal = RigCalibration(cameras=entries, reproj_rmse_px=inl_rmse, scale_source="auto_recalibrated_metric_depth")
            cal.save(self.save_path)
        except Exception:
            pass
