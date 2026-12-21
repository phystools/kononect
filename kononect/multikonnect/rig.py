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
from .recalibrator import AutoRecalibrator, CameraHealthStatus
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
            if isinstance(calibration, str):
                from pathlib import Path as _Path
                if _Path(calibration).exists():
                    self.apply_calibration(RigCalibration.load(calibration))
            else:
                self.apply_calibration(calibration)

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
        auto_recalibrate: bool = True,
        calibration_save_path: str | None = None,
        detect_interval: int = 16,
    ) -> None:
        self.rig = rig
        self.solver = solver if solver is not None else MultikonnectSolver3D()
        self._custom_pose_fn = pose_fn
        self.detect_interval = max(4, int(detect_interval))
        self.gpu_profile: GpuProfile | None = None
        self.pose_engine: DirectMLPoseEngine | None = None
        self.recalibrator = AutoRecalibrator(
            rig=rig,
            save_path=calibration_save_path,
            enabled=auto_recalibrate,
        )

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
                detect_interval=self.detect_interval,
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
        self._floor_y: float | None = None
        self.last_solution: MultiViewJointSolution | None = None
        self.last_poses_2d: dict[str, np.ndarray] = {}
        # Isolated per-camera detector/crop state so one GPU pose engine serves N views cleanly
        self._cam_pose_states: dict[str, dict[str, Any]] = {}
        # Staggered YOLO-Seg scheduling so multiple cameras NEVER trigger detector on the same tick!
        self._step_counter: int = 0
        self._cam_order: list[str] = list(rig.nodes.keys())
        self._cam_last_kpts_640: dict[str, np.ndarray] = {}

    def trigger_recalibrate(self, cam_id: str | None = None) -> None:
        """Manually trigger non-blocking background recalibration for one or all secondary cameras."""
        self.recalibrator.trigger_recalibrate(cam_id=cam_id)

    def get_camera_health(self) -> dict[str, CameraHealthStatus]:
        return self.recalibrator.get_statuses()

    @staticmethod
    def _bbox_from_2d_points(pts_xy: np.ndarray, w: int = 640, h: int = 480) -> np.ndarray | None:
        """Build a tight padded person crop [x1, y1, x2, y2] from finite 2D joint points (skips YOLO!)."""
        ok = np.isfinite(pts_xy[:, 0]) & np.isfinite(pts_xy[:, 1]) & (pts_xy[:, 0] >= -40) & (pts_xy[:, 0] <= w + 40) & (pts_xy[:, 1] >= -40) & (pts_xy[:, 1] <= h + 40)
        if int(np.sum(ok)) < 5:
            return None
        p = pts_xy[ok]
        x1, y1 = float(np.min(p[:, 0])), float(np.min(p[:, 1]))
        x2, y2 = float(np.max(p[:, 0])), float(np.max(p[:, 1]))
        bw = max(x2 - x1, 60.0)
        bh = max(y2 - y1, 80.0)
        pad_x = 0.24 * bw + 18.0
        pad_y = 0.20 * bh + 18.0
        return np.array(
            [
                max(0.0, x1 - pad_x),
                max(0.0, y1 - pad_y),
                min(float(w - 1), x2 + pad_x),
                min(float(h - 1), y2 + pad_y),
            ],
            dtype=np.float32,
        )

    def _swap_pose_engine_state(self, cam_id: str, save: bool = False) -> None:
        assert self.pose_engine is not None
        pe = self.pose_engine
        fields = (
            "_last_bbox",
            "_last_yolo_bbox",
            "_last_person_mask",
            "_last_occ_mask",
            "_last_occ_mask_dil",
            "_last_all_furn_mask_dil",
            "_last_person_score",
            "_frames_since_seg",
            "_misses",
            "_last_seg_kpts",
            "_frame_idx",
        )
        if save:
            self._cam_pose_states[cam_id] = {f: getattr(pe, f, None) for f in fields}
            return
        st = self._cam_pose_states.get(cam_id)
        if st is None:
            pe._last_bbox = None
            pe._last_yolo_bbox = None
            pe._last_person_mask = None
            pe._last_occ_mask = None
            pe._last_occ_mask_dil = None
            pe._last_all_furn_mask_dil = None
            pe._last_person_score = 0.0
            pe._frames_since_seg = 99
            pe._misses = 0
            pe._last_seg_kpts = None
            pe._frame_idx = 0
        else:
            for f, v in st.items():
                setattr(pe, f, v)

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
        if w != 640 or h != 480:
            rgb_in = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_LINEAR)
            if pred_2d is not None:
                pred_2d = pred_2d.copy()
                pred_2d[:, 0] *= 640.0 / float(obs.intrinsics.width)
                pred_2d[:, 1] *= 480.0 / float(obs.intrinsics.height)
        else:
            rgb_in = rgb

        self._swap_pose_engine_state(obs.cam_id, save=False)
        # Fast-path 50+ Hz multi-view acceleration:
        #   - Stagger YOLO-Seg across cameras (only 1 camera every `detect_interval` frames!)
        #   - Between YOLO frames, feed tight bbox from last confident 2D joints (or 3D reprojection) ->
        #     runs PURE 3.5 ms Chrono-ROCm ViTPose++ with ZERO redundant YOLO overhead!
        cam_idx = self._cam_order.index(obs.cam_id) if obs.cam_id in self._cam_order else 0
        n_cams = max(len(self._cam_order), 1)
        stagger_phase = (cam_idx * max(1, self.detect_interval // n_cams)) % self.detect_interval
        is_det_tick = (self._step_counter % self.detect_interval) == stagger_phase

        # Derive tight crop from previous frame's 2D joints (immune to camera bumps!) or 3D projection
        prev_k640 = self._cam_last_kpts_640.get(obs.cam_id)
        fast_box = None
        if prev_k640 is not None:
            hi_m = prev_k640[:, 2] >= 0.35
            if int(np.sum(hi_m)) >= 5:
                fast_box = self._bbox_from_2d_points(prev_k640[hi_m, :2], 640, 480)
        if fast_box is None and pred_2d is not None:
            fast_box = self._bbox_from_2d_points(pred_2d, 640, 480)

        if fast_box is not None and self.pose_engine._last_bbox is not None and not is_det_tick:
            self.pose_engine._last_bbox = 0.70 * fast_box + 0.30 * self.pose_engine._last_bbox
        skip_det = (not is_det_tick) and (self.pose_engine._last_bbox is not None) and (self.pose_engine._misses == 0)

        try:
            pose = self.pose_engine.infer(
                rgb_in,
                predicted_kpts_2d=pred_2d,
                depth_m=obs.depth_m if (obs.modality == CameraModality.RGBD and obs.depth_is_kinect_ir and obs.flip_depth_x) else None,
                dcol=obs.dcol,
                torso_z=float(np.clip(self._pos[18, 2], 0.5, 4.5)) if self._active else 1.8,
                force_detect=is_det_tick and (self.pose_engine._last_bbox is None),
                skip_detect=skip_det,
            )
        finally:
            self._swap_pose_engine_state(obs.cam_id, save=True)

        if pose is None or pose.kpts_xy is None or float(np.max(pose.kpts_conf)) < 0.20:
            self._cam_last_kpts_640.pop(obs.cam_id, None)
            return None
        kpts = np.zeros((17, 3), dtype=np.float32)
        kpts[:, :2] = pose.kpts_xy[:17]
        kpts[:, 2] = pose.kpts_conf[:17]
        self._cam_last_kpts_640[obs.cam_id] = kpts.copy()
        # Scale keypoints from 640x480 inference frame into obs.intrinsics pixel space
        if obs.intrinsics.width != 640 or obs.intrinsics.height != 480:
            kpts[:, 0] *= float(obs.intrinsics.width) / 640.0
            kpts[:, 1] *= float(obs.intrinsics.height) / 480.0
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

        self._step_counter += 1
        poses_2d: dict[str, np.ndarray] = {}
        for cid, obs in frame.observations.items():
            kpts = self._infer_2d_for_obs(obs)
            if kpts is not None:
                poses_2d[cid] = kpts
        self.last_poses_2d = poses_2d

        # Non-blocking background camera-bump watchdog & self-recalibrator
        self.recalibrator.observe(frame.observations, poses_2d)
        cam_w = self.recalibrator.get_camera_weights()

        prior17 = self._pos[:17] if self._active else None
        sol = self.solver.fuse(frame.observations, poses_2d, prior_joints_world=prior17, cam_weights=cam_w)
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
            # Online floor plane tracking from lowest confident visible ankle (Y up in Kononect World)
            for aj in (15, 16):
                if v20[aj] and c20[aj] >= 0.45:
                    est_floor = float(self._pos[aj, 1]) - 0.06
                    if self._floor_y is None:
                        self._floor_y = est_floor
                    elif est_floor < self._floor_y:
                        self._floor_y = 0.70 * self._floor_y + 0.30 * est_floor
                    else:
                        self._floor_y = 0.995 * self._floor_y + 0.005 * est_floor
            self._last_meas_ts = now
            self._active = True

        return self.predict(now, observations=frame.observations)

    def _compute_extra_feet_and_hands(self, pos: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute 3D `[l_toe, l_heel, r_toe, r_heel, l_hand, r_hand]` (`extra_3d`) for true 6-DOF Amethyst feet & hands."""
        extra_3d = np.zeros((6, 3), dtype=np.float32)
        extra_c = np.zeros(6, dtype=np.float32)

        # Body forward direction in Kononect World (+X img right, +Y up, +Z away):
        # For an unmirrored camera facing the user: l_hip(11) is on +X, r_hip(12) is on -X,
        # so cross(up, l_hip - r_hip) points toward camera (-Z = user forward!).
        hip_lr = pos[11] - pos[12]
        sh_lr = pos[5] - pos[6]
        axis_lr = 0.5 * (hip_lr + sh_lr)
        up = pos[17] - pos[18]
        un = float(np.linalg.norm(up))
        up_u = (up / un) if un > 0.1 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        fwd = np.cross(up_u, axis_lr)
        fn = float(np.linalg.norm(fwd))
        fwd_u = (fwd / fn) if fn > 0.05 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
        # Keep horizontal foot forward projection cleanly level with floor
        fwd_h = np.array([fwd_u[0], 0.0, fwd_u[2]], dtype=np.float32)
        fhn = float(np.linalg.norm(fwd_h))
        fwd_h = (fwd_h / fhn) if fhn > 0.05 else np.array([0.0, 0.0, -1.0], dtype=np.float32)

        for side_idx, (hip_j, knee_j, ank_j, toe_slot, heel_slot) in enumerate(
            ((11, 13, 15, 0, 1), (12, 14, 16, 2, 3))
        ):
            p_ank = pos[ank_j]
            # Refine foot yaw from true 3D knee-flexion direction when knee is bent!
            u_thigh = pos[knee_j] - pos[hip_j]
            u_shin = p_ank - pos[knee_j]
            tn, sn = float(np.linalg.norm(u_thigh)), float(np.linalg.norm(u_shin))
            foot_dir = fwd_h.copy()
            if tn > 0.10 and sn > 0.10:
                u1 = u_thigh / tn
                u2 = u_shin / sn
                # Knee bends forward -> (u1 - u2) points forward along the foot's sagittal plane!
                bend = u1 - u2
                bend_h = np.array([bend[0], 0.0, bend[2]], dtype=np.float32)
                bn = float(np.linalg.norm(bend_h))
                if bn > 0.18 and float(np.dot(bend_h, fwd_h)) > 0.0:
                    w_b = min(0.75, (bn - 0.18) / 0.35)
                    mix = (1.0 - w_b) * fwd_h + w_b * (bend_h / bn)
                    mn = float(np.linalg.norm(mix))
                    if mn > 1e-4:
                        foot_dir = mix / mn

            toe_y = float(p_ank[1]) - 0.035
            heel_y = float(p_ank[1]) - 0.045
            if self._floor_y is not None:
                toe_y = max(toe_y, self._floor_y)
                heel_y = max(heel_y, self._floor_y)
            extra_3d[toe_slot] = np.array([p_ank[0] + 0.15 * foot_dir[0], toe_y, p_ank[2] + 0.15 * foot_dir[2]], dtype=np.float32)
            extra_3d[heel_slot] = np.array([p_ank[0] - 0.05 * foot_dir[0], heel_y, p_ank[2] - 0.05 * foot_dir[2]], dtype=np.float32)
            extra_c[toe_slot] = float(conf[ank_j])
            extra_c[heel_slot] = float(conf[ank_j])

        # Hands (4=l_hand, 5=r_hand) extrapolated 8 cm past wrist along forearm
        for elb_j, wr_j, h_slot in ((7, 9, 4), (8, 10, 5)):
            dv = pos[wr_j] - pos[elb_j]
            dn = float(np.linalg.norm(dv))
            extra_3d[h_slot] = (pos[wr_j] + 0.08 * (dv / dn)) if dn > 0.05 else pos[wr_j]
            extra_c[h_slot] = float(conf[wr_j])

        return extra_3d, extra_c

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
        extra_3d, extra_conf = self._compute_extra_feet_and_hands(pos, self._conf)

        # Project into first available camera for 2D overlay visualization
        j2d = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
        extra_2d = np.zeros((6, 2), dtype=np.float32)
        ref_obs = None
        if observations:
            ref_obs = next(iter(observations.values()))
        elif self.rig.nodes:
            ref_node = next(iter(self.rig.nodes.values()))
            uv, _ = ref_node.extrinsics.project_world(pos, ref_node.intrinsics)
            j2d = uv.astype(np.float32)
            uv_e, _ = ref_node.extrinsics.project_world(extra_3d, ref_node.intrinsics)
            extra_2d = uv_e.astype(np.float32)
        if ref_obs is not None:
            uv, _ = ref_obs.extrinsics.project_world(pos, ref_obs.intrinsics)
            j2d = uv.astype(np.float32)
            uv_e, _ = ref_obs.extrinsics.project_world(extra_3d, ref_obs.intrinsics)
            extra_2d = uv_e.astype(np.float32)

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
            extra_3d=extra_3d,
            extra_2d=extra_2d,
            extra_conf=extra_conf,
            floor_y=self._floor_y,
        )

    def close(self) -> None:
        if self.pose_engine is not None:
            self.pose_engine.close()

    def __enter__(self) -> "MultikonnectTracker":
        return self

    def __exit__(self, *args) -> None:
        self.close()
