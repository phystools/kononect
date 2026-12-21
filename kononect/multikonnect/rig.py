"""Multikonnect v3.0 Rig Manager & 120 Hz Multi-View 3D Body Tracker (`kononect.multikonnect.rig`).

Orchestrates arbitrary mixtures of `RGB-D` (Kinect 1414/1473), `Depth-Only` (bandwidth-saving Kinects),
and `RGB-Only` (PlayStation 3 Eyes at 60-187 Hz, UVC webcams) cameras with:
  - Exposure-midpoint soft synchronization across heterogeneous frame rates
  - Auto-detected multi-vendor GPU 2D pose inference across all RGB/RGB-D views
  - Huber IRLS hybrid 3D ray triangulation + metric depth + depth-only surface fusion
  - Regional optical-mocap `OneEuroAniso` smoothing + online bilateral bone-length constraints
  - Zero-GPU 120 Hz predictive rollout emitting `Skeleton3DFrame` directly into Amethyst / VRChat OSC / UDP!
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from occlusion_tracker_3d import (
    BILATERAL_BONE_PAIRS,
    BONES,
    NUM_JOINTS,
    JointState,
    OneEuroAniso,
    Skeleton3DFrame,
)
from pose_estimator_dml import DirectMLPoseEngine
from ..gpu_runtime import GpuProfile, detect_gpu_profile
from .solver import MultiViewJointSolution, MultikonnectSolver3D
from .sources import CameraNode
from .types import (
    CameraExtrinsics,
    CameraModality,
    CameraObservation,
    MultiViewFrame,
    RigCalibration,
)

Pose2DFn = Callable[[CameraObservation, np.ndarray | None], np.ndarray | None]


class MultikonnectRig:
    """Manages a heterogeneous set of `CameraNode`s with optional `RigCalibration` and soft sync."""

    def __init__(
        self,
        nodes: Sequence[CameraNode],
        calibration: RigCalibration | str | None = None,
        max_skew_s: float = 0.040,
    ) -> None:
        self.nodes: dict[str, CameraNode] = {n.cam_id: n for n in nodes}
        if len(self.nodes) != len(nodes):
            raise ValueError("Duplicate cam_id detected in MultikonnectRig nodes")
        self.max_skew_s = float(max_skew_s)
        self.calibration: RigCalibration | None = None
        if calibration is not None:
            cal = RigCalibration.load(calibration) if isinstance(calibration, str) else calibration
            self.apply_calibration(cal)

    def apply_calibration(self, cal: RigCalibration) -> None:
        self.calibration = cal
        for cid, entry in cal.cameras.items():
            if cid in self.nodes:
                self.nodes[cid].intrinsics = entry.intrinsics
                self.nodes[cid].extrinsics = entry.extrinsics

    def start(self) -> None:
        started: list[CameraNode] = []
        try:
            for node in self.nodes.values():
                node.start()
                started.append(node)
        except Exception:
            for node in reversed(started):
                try:
                    node.stop()
                except Exception:
                    pass
            raise

    def stop(self) -> None:
        for node in self.nodes.values():
            try:
                node.stop()
            except Exception:
                pass

    def __enter__(self) -> "MultikonnectRig":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()

    def grab_sync(self) -> MultiViewFrame | None:
        """Collect latest observations from all nodes and discard stale frames outside `max_skew_s`."""
        raw_obs: dict[str, CameraObservation] = {}
        for cid, node in self.nodes.items():
            obs = node.get_latest()
            if obs is not None:
                raw_obs[cid] = obs
        if not raw_obs:
            return None
        newest_ts = max(o.timestamp for o in raw_obs.values())
        fresh = {cid: o for cid, o in raw_obs.items() if (newest_ts - o.timestamp) <= self.max_skew_s}
        if not fresh:
            fresh = raw_obs
        oldest_ts = min(o.timestamp for o in fresh.values())
        return MultiViewFrame(
            timestamp=newest_ts,
            observations=fresh,
            max_skew_ms=float((newest_ts - oldest_ts) * 1000.0),
        )


def _coco17_to_kononect20(
    joints17: np.ndarray,
    conf17: np.ndarray,
    valid17: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive 20-joint Kononect/Amethyst skeleton (`17=neck, 18=pelvis, 19=spine`) from COCO-17 world joints."""
    j20 = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    c20 = np.zeros(NUM_JOINTS, dtype=np.float32)
    v20 = np.zeros(NUM_JOINTS, dtype=bool)
    j20[:17] = joints17
    c20[:17] = conf17
    v20[:17] = valid17

    # 17: neck = midpoint(l_shoulder=5, r_shoulder=6)
    if v20[5] and v20[6]:
        j20[17] = 0.5 * (j20[5] + j20[6])
        c20[17] = 0.5 * (c20[5] + c20[6])
        v20[17] = True
    elif v20[5] or v20[6]:
        k = 5 if v20[5] else 6
        j20[17] = j20[k]
        c20[17] = c20[k] * 0.7
        v20[17] = True

    # 18: pelvis = midpoint(l_hip=11, r_hip=12)
    if v20[11] and v20[12]:
        j20[18] = 0.5 * (j20[11] + j20[12])
        c20[18] = 0.5 * (c20[11] + c20[12])
        v20[18] = True
    elif v20[11] or v20[12]:
        k = 11 if v20[11] else 12
        j20[18] = j20[k]
        c20[18] = c20[k] * 0.7
        v20[18] = True

    # 19: spine = midpoint(pelvis=18, neck=17)
    if v20[17] and v20[18]:
        j20[19] = 0.5 * (j20[17] + j20[18])
        c20[19] = 0.5 * (c20[17] + c20[18])
        v20[19] = True
    return j20, c20, v20


class MultikonnectTracker:
    """Real-time Heterogeneous Multi-Camera 3D Body Tracker (`RGB-D` + `Depth-Only` + `RGB-Only` / PS3 Eyes)."""

    def __init__(
        self,
        rig: MultikonnectRig,
        quality: str = "auto",
        gpu: str = "auto",
        device_id: int = 0,
        solver: MultikonnectSolver3D | None = None,
        pose_fn: Pose2DFn | None = None,
    ) -> None:
        self.rig = rig
        self.solver = solver if solver is not None else MultikonnectSolver3D()
        self._custom_pose_fn = pose_fn
        self.gpu_profile: GpuProfile | None = None
        self.pose_engine: DirectMLPoseEngine | None = None

        if pose_fn is None:
            try:
                cv2.setNumThreads(1)
            except Exception:
                pass
            self.gpu_profile = detect_gpu_profile(preferred_backend=gpu, device_id=device_id)
            q = self.gpu_profile.recommended_quality if quality == "auto" else quality
            bb = "vitpose-plus-base" if q == "mocap" else "vitpose-plus-small"
            sm = "s" if q == "mocap" else "n"
            use_chrono = gpu in ("auto", "chrono_rocm", "rocm", "hip", "amd")
            seg_use_gpu = (
                self.gpu_profile.secondary_igpu_id is not None
                or self.gpu_profile.backend in ("tensorrt", "cuda", "coreml")
            )
            self.pose_engine = DirectMLPoseEngine(
                device_id=self.gpu_profile.device_id,
                detect_interval=4,
                backbone=bb,  # type: ignore[arg-type]
                seg_device_id=self.gpu_profile.secondary_igpu_id,
                use_chrono_gpu=use_chrono,
                seg_use_gpu=seg_use_gpu,
                seg_model=sm,
                gpu_sync_mode=self.gpu_profile.recommended_sync_mode,
                gpu_backend=gpu,
            )

        # Temporal 120 Hz state (regional optical-mocap OneEuroAniso + velocity + online bilateral bone lengths)
        self._filters: list[OneEuroAniso] = []
        for j in range(NUM_JOINTS):
            if j in (13, 14, 15, 16):
                self._filters.append(OneEuroAniso(xy_min=3.2, xy_beta=4.8, z_min=2.4, z_beta=2.4))
            elif j in (11, 12, 18):
                self._filters.append(OneEuroAniso(xy_min=3.6, xy_beta=4.8, z_min=2.8, z_beta=2.4))
            else:
                self._filters.append(OneEuroAniso(xy_min=4.5, xy_beta=5.5, z_min=3.4, z_beta=2.8))

        self._pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._vel = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._conf = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._states: list[JointState] = ["OCCLUDED"] * NUM_JOINTS
        self._last_obs_ts = np.zeros(NUM_JOINTS, dtype=np.float64)
        self._bone_lengths = np.array([b[2] for b in BONES], dtype=np.float32)
        self._bone_samples = np.zeros(len(BONES), dtype=np.int32)
        self._last_meas_ts: float = 0.0
        self._active: bool = False
        self.last_solution: MultiViewJointSolution | None = None
        self.last_poses_2d: dict[str, np.ndarray] = {}

    def _infer_2d_for_obs(self, obs: CameraObservation) -> np.ndarray | None:
        if obs.modality == CameraModality.DEPTH or obs.rgb_bgr is None:
            return None
        pred_2d = None
        if self._active:
            uv_p, z_p = obs.extrinsics.project_world(self._pos[:17], obs.intrinsics)
            pred_2d = np.where((z_p[:, None] > 0.20), uv_p, np.nan).astype(np.float32)

        if self._custom_pose_fn is not None:
            return self._custom_pose_fn(obs, pred_2d)

        assert self.pose_engine is not None
        rgb = obs.rgb_bgr
        h, w = rgb.shape[:2]
        # DirectMLPoseEngine operates on arbitrary BGR resolution cleanly via ROI crop
        pose = self.pose_engine.infer(
            rgb,
            predicted_kpts_2d=pred_2d,
            depth_m=obs.depth_m if (obs.modality == CameraModality.RGBD and obs.depth_is_kinect_ir) else None,
            dcol=obs.dcol,
            torso_z=float(np.clip(self._pos[18, 2], 0.5, 4.5)) if self._active else 1.8,
            skip_detect=False,
        )
        if not pose.valid:
            return None
        kpts = pose.keypoints.astype(np.float32).copy()
        # Scale keypoints into obs.intrinsics pixel space if rgb image was resized vs intrinsics
        if w != obs.intrinsics.width or h != obs.intrinsics.height:
            kpts[:, 0] *= float(obs.intrinsics.width) / float(w)
            kpts[:, 1] *= float(obs.intrinsics.height) / float(h)
        return kpts

    def _update_bone_lengths(self, j20: np.ndarray, c20: np.ndarray, v20: np.ndarray) -> None:
        for bi, (p_idx, c_idx, default_len) in enumerate(BONES):
            if v20[p_idx] and v20[c_idx] and c20[p_idx] >= 0.70 and c20[c_idx] >= 0.70:
                d = float(np.linalg.norm(j20[c_idx] - j20[p_idx]))
                if 0.45 * default_len <= d <= 1.65 * default_len:
                    n = int(self._bone_samples[bi])
                    alpha = 0.25 if n < 15 else 0.03
                    self._bone_lengths[bi] = (1.0 - alpha) * self._bone_lengths[bi] + alpha * d
                    self._bone_samples[bi] = min(n + 1, 10000)
        # Symmetrize bilateral limbs
        for a, b in BILATERAL_BONE_PAIRS:
            if self._bone_samples[a] > 3 and self._bone_samples[b] > 3:
                avg = 0.5 * (self._bone_lengths[a] + self._bone_lengths[b])
                self._bone_lengths[a] = avg
                self._bone_lengths[b] = avg

    def _enforce_bone_constraints(self, pos: np.ndarray, conf: np.ndarray) -> None:
        """Gently project lower-confidence / occluded child joints onto anatomical bone spheres."""
        for bi, (p_idx, c_idx, _) in enumerate(BONES):
            if conf[p_idx] < 0.25:
                continue
            target = float(self._bone_lengths[bi])
            diff = pos[c_idx] - pos[p_idx]
            d = float(np.linalg.norm(diff))
            if d < 1e-5:
                continue
            # Strongly constrain occluded joints, lightly regularize high-confidence multi-view joints
            if conf[c_idx] < 0.45:
                blend = 0.85
            elif abs(d - target) > 0.07:
                blend = 0.35
            else:
                blend = 0.0
            if blend > 0.0:
                projected = pos[p_idx] + diff * (target / d)
                pos[c_idx] = (1.0 - blend) * pos[c_idx] + blend * projected

    def step(self, mv_frame: MultiViewFrame | None = None) -> Skeleton3DFrame:
        """Process one synchronized `MultiViewFrame` (or grab one from `self.rig`) and return `Skeleton3DFrame`."""
        frame = mv_frame if mv_frame is not None else self.rig.grab_sync()
        now = time.perf_counter() if frame is None else frame.timestamp
        if frame is None or not frame.observations:
            return self.predict(now)

        poses_2d: dict[str, np.ndarray] = {}
        for cid, obs in frame.observations.items():
            kpts = self._infer_2d_for_obs(obs)
            if kpts is not None:
                poses_2d[cid] = kpts
        self.last_poses_2d = poses_2d

        prior17 = self._pos[:17] if self._active else None
        sol = self.solver.fuse(frame.observations, poses_2d, prior_joints_world=prior17)
        self.last_solution = sol

        j20, c20, v20 = _coco17_to_kononect20(sol.joints_world, sol.confidence, sol.valid_mask)
        n_valid = int(np.sum(v20[:17]))
        if n_valid >= 4:
            dt = float(np.clip(now - self._last_meas_ts, 0.002, 0.25)) if self._last_meas_ts > 0 else 0.016
            self._update_bone_lengths(j20, c20, v20)

            for j in range(NUM_JOINTS):
                if v20[j]:
                    prev_p = self._pos[j].copy()
                    if not self._active or self._last_obs_ts[j] <= 0.0:
                        self._filters[j].reset()
                        fx, fy, fz = self._filters[j].filter_xyz(
                            float(j20[j, 0]), float(j20[j, 1]), float(j20[j, 2]), dt
                        )
                        filt_p = np.array([fx, fy, fz], dtype=np.float32)
                        vel = np.zeros(3, dtype=np.float32)
                    else:
                        fx, fy, fz = self._filters[j].filter_xyz(
                            float(j20[j, 0]), float(j20[j, 1]), float(j20[j, 2]), dt
                        )
                        filt_p = np.array([fx, fy, fz], dtype=np.float32)
                        raw_v = (filt_p - prev_p) / dt
                        # Clamp velocity to physiological 5.5 m/s ceiling
                        vn = float(np.linalg.norm(raw_v))
                        if vn > 5.5:
                            raw_v *= 5.5 / vn
                        vel = 0.55 * self._vel[j] + 0.45 * raw_v
                    self._pos[j] = filt_p
                    self._vel[j] = vel
                    self._conf[j] = float(c20[j])
                    self._last_obs_ts[j] = now
                    if j < 17 and (sol.n_rays_used[j] >= 2 or sol.n_depth_used[j] >= 1):
                        self._states[j] = "VISIBLE"
                    else:
                        self._states[j] = "RAY_SOLVED"
                else:
                    # Joint occluded in ALL cameras -> critically-damped decay + bone constraint
                    self._vel[j] *= math.exp(-6.0 * dt)
                    self._pos[j] += self._vel[j] * min(dt, 0.04)
                    self._conf[j] *= math.exp(-2.5 * dt)
                    self._states[j] = "OCCLUDED"

            self._enforce_bone_constraints(self._pos, self._conf)
            self._last_meas_ts = now
            self._active = True

        return self.predict(now, observations=frame.observations)

    def predict(
        self,
        timestamp: float | None = None,
        observations: dict[str, CameraObservation] | None = None,
    ) -> Skeleton3DFrame:
        """Zero-GPU 120 Hz critically-damped rollout emitting `Skeleton3DFrame` for Amethyst / OSC / UDP."""
        ts = time.perf_counter() if timestamp is None else float(timestamp)
        dt = float(np.clip(ts - self._last_meas_ts, 0.0, 0.05)) if self._last_meas_ts > 0 else 0.0
        # Critically-damped exponential rollout prevents overshoot during sudden stops
        tau = 0.06
        lead = tau * (1.0 - math.exp(-dt / tau))
        pos = (self._pos + self._vel * lead).astype(np.float32)
        vel = (self._vel * math.exp(-dt / tau)).astype(np.float32)

        # Project into first available camera for 2D overlay visualization
        j2d = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
        ref_obs = None
        if observations:
            ref_obs = next(iter(observations.values()))
        elif self.rig.nodes:
            ref_node = next(iter(self.rig.nodes.values()))
            uv, _ = ref_node.extrinsics.project_world(pos, ref_node.intrinsics)
            j2d = uv.astype(np.float32)
        if ref_obs is not None:
            uv, _ = ref_obs.extrinsics.project_world(pos, ref_obs.intrinsics)
            j2d = uv.astype(np.float32)

        occ_time = np.where(self._last_obs_ts > 0, np.maximum(0.0, ts - self._last_obs_ts), 9.9).astype(np.float32)
        unc = np.clip(0.015 + 0.08 * (1.0 - self._conf), 0.01, 0.30).astype(np.float32)
        torso_z = float(pos[18, 2]) if self._active and pos[18, 2] > 0.2 else 1.8

        return Skeleton3DFrame(
            timestamp=ts,
            joints_3d=pos,
            joints_vel=vel,
            joints_2d=j2d,
            confidence=self._conf.copy(),
            states=list(self._states),
            occluded_time=occ_time,
            uncertainty_m=unc,
            torso_z=torso_z,
            recommended_range="near" if torso_z < 2.4 else "normal",
            active=self._active and ((ts - self._last_meas_ts) < 1.5 if self._last_meas_ts > 0 else False),
        )

    def close(self) -> None:
        if self.pose_engine is not None:
            self.pose_engine.close()

    def __enter__(self) -> "MultikonnectTracker":
        return self

    def __exit__(self, *args) -> None:
        self.close()
