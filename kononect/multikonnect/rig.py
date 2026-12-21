"""Multikonnect v3.1 Rig Manager & 120 Hz Multi-View 3D Body Tracker (`kononect.multikonnect.rig`).

Orchestrates arbitrary mixtures of `RGB-D` (Kinect 1414/1473), `Depth-Only` (bandwidth-saving Kinects),
and `RGB-Only` (PlayStation 3 Eyes at 60-187 Hz, UVC webcams) cameras with:
  - Exposure-midpoint soft synchronization across heterogeneous frame rates
  - Auto-detected multi-vendor GPU 2D pose inference + non-blocking async iGPU YOLO11-Seg (~80-95 Hz Fusion!)
  - Multi-view epipolar L/R disambiguation + depth-bleed-immune Huber IRLS 3D triangulation (<0.4 ms/frame)
  - Biomechanical Human Pose Sanity Checker + analytical 2-bone forward-hinge knee IK + C1 foot-plant anti-skate
  - Smart-gated `KinectST-OccNet v7` causal 48-frame spatio-temporal occlusion recovery (Chrono-ROCm / CPU)
  - Zero-GPU 120.0 Hz predictive rollout emitting `Skeleton3DFrame` directly into Amethyst / VRChat OSC / UDP!
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from occlusion_tracker_3d import (
    BILATERAL_BONE_PAIRS,
    BONES,
    NUM_JOINTS,
    PARENT_OF,
    REST_LOCAL_OFFSET,
    JointState,
    OneEuroAniso,
    Skeleton3DFrame,
    _get_st_occnet_session,
)
from pose_estimator_dml import DirectMLPoseEngine
from ..gpu_runtime import GpuProfile, detect_gpu_profile
from .biomechanics import BiomechanicalSanityChecker, PoseSanityReport, estimate_body_forward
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

# Mapping COCO child joint -> BONES index for feeding person-specific learned bone lengths back into MultikonnectSolver3D
_CHILD_TO_BONE_IDX: dict[int, int] = {
    7: 5, 8: 6, 9: 7, 10: 8, 13: 11, 14: 12, 15: 13, 16: 14,
}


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

    if v20[5] and v20[6]:
        j20[17] = 0.5 * (j20[5] + j20[6])
        c20[17] = 0.5 * (c20[5] + c20[6])
        v20[17] = True
    elif v20[5] or v20[6]:
        k = 5 if v20[5] else 6
        j20[17] = j20[k]
        c20[17] = c20[k] * 0.7
        v20[17] = True

    if v20[11] and v20[12]:
        j20[18] = 0.5 * (j20[11] + j20[12])
        c20[18] = 0.5 * (c20[11] + c20[12])
        v20[18] = True
    elif v20[11] or v20[12]:
        k = 11 if v20[11] else 12
        j20[18] = j20[k]
        c20[18] = c20[k] * 0.7
        v20[18] = True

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
        use_st_occnet: bool = True,
        async_seg: bool = True,
        sanity_checker: BiomechanicalSanityChecker | None = None,
        sync_coordinator: Any | None = None,
        max_views_per_step: int = 0,
    ) -> None:
        self.rig = rig
        self.solver = solver if solver is not None else MultikonnectSolver3D()
        self.sanity_checker = sanity_checker if sanity_checker is not None else BiomechanicalSanityChecker()
        self.sync_coordinator = sync_coordinator
        self.max_views_per_step = max(0, int(max_views_per_step))
        self._custom_pose_fn = pose_fn
        self.detect_interval = max(4, int(detect_interval))
        self.async_seg = bool(async_seg)
        self.gpu_profile: GpuProfile | None = None
        self.pose_engine: DirectMLPoseEngine | None = None
        self.recalibrator = AutoRecalibrator(
            rig=rig,
            save_path=calibration_save_path,
            enabled=auto_recalibrate,
        )

        use_chrono = gpu in ("auto", "chrono_rocm", "rocm", "hip", "amd")
        if pose_fn is None:
            try:
                cv2.setNumThreads(1)
            except Exception:
                pass
            self.gpu_profile = detect_gpu_profile(preferred_backend=gpu, device_id=device_id)
            q = self.gpu_profile.recommended_quality if quality == "auto" else quality
            bb = "vitpose-plus-base" if q == "mocap" else "vitpose-plus-small"
            sm = "s" if q == "mocap" else "n"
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

        # Smart-gated KinectST-OccNet v7 causal 48-frame spatio-temporal Graph-Transformer for severe occlusions!
        st_dev = self.gpu_profile.device_id if self.gpu_profile is not None else device_id
        self._st_sess_info = (
            _get_st_occnet_session(device_id=st_dev, use_chrono_gpu=use_chrono)
            if (use_st_occnet and pose_fn is None)
            else None
        )
        self._st_seq_len = self._st_sess_info[2] if self._st_sess_info is not None else 48
        self._buf_pos = np.zeros((self._st_seq_len, NUM_JOINTS, 3), dtype=np.float32)
        self._buf_vis = np.zeros((self._st_seq_len, NUM_JOINTS), dtype=np.float32)
        self._buf_conf = np.zeros((self._st_seq_len, NUM_JOINTS), dtype=np.float32)
        self._buf_dt = np.full(self._st_seq_len, 0.033, dtype=np.float32)
        self._st_feat = np.zeros((1, self._st_seq_len, NUM_JOINTS, 12), dtype=np.float32)
        self._buf_len = 0
        self._st_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._st_conf = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._st_valid = False
        self._st_cooldown = 0

        # Non-blocking background YOLO11-Seg worker (eliminates 25 ms detector spikes from the live fusion loop!)
        self._async_seg_lock = threading.Lock()
        self._async_seg_busy: set[str] = set()
        self._async_seg_ready: dict[str, tuple[np.ndarray | None, float, Any, Any, Any]] = {}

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
        self._last_obs_ts = np.full(NUM_JOINTS, -1e9, dtype=np.float64)
        self._bone_lengths = np.array([b[2] for b in BONES], dtype=np.float32)
        self._bone_samples = np.zeros(len(BONES), dtype=np.int32)
        self._last_meas_ts: float = -1e9
        self._active: bool = False
        self._floor_y: float | None = None
        self.last_solution: MultiViewJointSolution | None = None
        self.last_sanity_report: PoseSanityReport | None = None
        self.last_poses_2d: dict[str, np.ndarray] = {}
        self._cam_pose_states: dict[str, dict[str, Any]] = {}
        self._step_counter: int = 0
        self._cam_order: list[str] = list(rig.nodes.keys())
        self._cam_last_kpts_640: dict[str, np.ndarray] = {}
        self._rr_cursor: int = 0

    def _select_active_obs(self, observations: dict[str, CameraObservation]) -> list[CameraObservation]:
        """Select RGB/RGB-D observations for this step (adaptive round-robin when `max_views_per_step > 0`)."""
        rgb_obs = [
            obs for obs in observations.values()
            if obs.modality != CameraModality.DEPTH and obs.rgb_bgr is not None
        ]
        if self.max_views_per_step <= 0 or len(rgb_obs) <= self.max_views_per_step:
            return rgb_obs
        # Always keep primary RGB-D (or first) camera + rotate remaining secondary views!
        primary = next((o for o in rgb_obs if o.modality == CameraModality.RGBD), rgb_obs[0])
        others = [o for o in rgb_obs if o.cam_id != primary.cam_id]
        k_sec = max(0, self.max_views_per_step - 1)
        if not others or k_sec == 0:
            return [primary]
        n_o = len(others)
        chosen = [primary]
        for i in range(min(k_sec, n_o)):
            chosen.append(others[(self._rr_cursor + i) % n_o])
        self._rr_cursor = (self._rr_cursor + k_sec) % n_o
        return chosen

    def _infer_2d_all_views(
        self,
        observations: dict[str, CameraObservation],
        cam_w: dict[str, float],
    ) -> dict[str, np.ndarray]:
        """Run batched multi-view GPU ViTPose++ (`B = 1..8+` in ONE launch!) with per-view fallback."""
        selected = self._select_active_obs(observations)
        if not selected:
            return {}

        pe = self.pose_engine
        can_batch = (
            self._custom_pose_fn is None
            and pe is not None
            and pe.backbone in ("vitpose-plus-base", "vitpose-plus-small", "vitpose-plus-large", "vitpose-base", "vitpose-small")
        )
        if not can_batch:
            poses_2d: dict[str, np.ndarray] = {}
            for obs in selected:
                kpts = self._infer_2d_for_obs(obs, cam_weight=float(cam_w.get(obs.cam_id, 1.0)))
                if kpts is not None:
                    poses_2d[obs.cam_id] = kpts
            return poses_2d

        assert pe is not None
        poses_2d = {}
        batch_meta: list[tuple[CameraObservation, np.ndarray, np.ndarray, np.ndarray | None, Any, Any, Any, Any]] = []
        n_cams = max(len(self._cam_order), 1)

        for obs in selected:
            cid = obs.cam_id
            cam_weight = float(cam_w.get(cid, 1.0))
            pred_2d = None
            if self._active:
                uv_p, z_p = obs.extrinsics.project_world(self._pos[:17], obs.intrinsics)
                pred_2d = np.where((z_p[:, None] > 0.20), uv_p, np.nan).astype(np.float32)

            rgb = obs.rgb_bgr
            assert rgb is not None
            h, w = rgb.shape[:2]
            if w != 640 or h != 480:
                rgb_in = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_LINEAR)
                if pred_2d is not None:
                    pred_2d = pred_2d.copy()
                    pred_2d[:, 0] *= 640.0 / float(obs.intrinsics.width)
                    pred_2d[:, 1] *= 480.0 / float(obs.intrinsics.height)
            else:
                rgb_in = rgb

            st = self._cam_pose_states.get(cid)
            if st is None:
                st = {
                    "_last_bbox": None,
                    "_last_yolo_bbox": None,
                    "_last_person_mask": None,
                    "_last_occ_mask": None,
                    "_last_occ_mask_dil": None,
                    "_last_all_furn_mask_dil": None,
                    "_last_person_score": 0.0,
                    "_frames_since_seg": 99,
                    "_misses": 0,
                    "_last_seg_kpts": None,
                    "_frame_idx": 0,
                }
                self._cam_pose_states[cid] = st

            # Ingest any finished async YOLO11-Seg result in O(1)
            with self._async_seg_lock:
                async_res = self._async_seg_ready.pop(cid, None)
            if async_res is not None:
                box_a, sc_a, pm_a, om_a, afm_a = async_res
                if box_a is not None:
                    st["_last_yolo_bbox"] = box_a.copy()
                    st["_last_bbox"] = (
                        box_a.copy() if st["_last_bbox"] is None
                        else (0.85 * box_a + 0.15 * st["_last_bbox"])
                    )
                    st["_last_person_mask"] = pm_a
                    st["_last_occ_mask"] = om_a
                    st["_last_occ_mask_dil"] = (
                        (cv2.dilate(om_a.astype(np.uint8), pe._morph3) > 0)
                        if (om_a is not None and np.any(om_a)) else om_a
                    )
                    st["_last_all_furn_mask_dil"] = (
                        (cv2.dilate(afm_a.astype(np.uint8), pe._morph3) > 0)
                        if (afm_a is not None and np.any(afm_a)) else afm_a
                    )
                    st["_last_person_score"] = sc_a
                    st["_misses"] = 0
                    st["_frames_since_seg"] = 0

            # 3D-guided + 2D-guided robust crop box
            prev_k640 = self._cam_last_kpts_640.get(cid)
            fast_box = None
            n_hi_prev = 0
            if prev_k640 is not None:
                hi_m = prev_k640[:, 2] >= 0.35
                n_hi_prev = int(np.sum(hi_m))
                if n_hi_prev >= 5:
                    fast_box = self._bbox_from_2d_points(prev_k640[hi_m, :2], 640, 480)
            proj_box = self._bbox_from_2d_points(pred_2d, 640, 480) if (pred_2d is not None and cam_weight >= 0.50) else None
            if proj_box is not None:
                if fast_box is None or n_hi_prev < 6 or self._box_iou(fast_box, proj_box) < 0.20:
                    fast_box = proj_box
                else:
                    fast_box = np.array(
                        [
                            min(float(fast_box[0]), float(proj_box[0])),
                            min(float(fast_box[1]), float(proj_box[1])),
                            max(float(fast_box[2]), float(proj_box[2])),
                            max(float(fast_box[3]), float(proj_box[3])),
                        ],
                        dtype=np.float32,
                    )
            if fast_box is not None and st["_last_bbox"] is not None:
                st["_last_bbox"] = 0.72 * fast_box + 0.28 * st["_last_bbox"]

            # Cold-start or lost camera -> run single-view sync YOLO detector acquisition
            need_sync_det = (st["_last_bbox"] is None) or (int(st["_misses"]) >= 3)
            if need_sync_det:
                kpts = self._infer_2d_for_obs(obs, cam_weight=cam_weight)
                if kpts is not None:
                    poses_2d[cid] = kpts
                continue

            # Staggered non-blocking async YOLO11-Seg refresh (0.0 ms main-loop stall!)
            cam_idx = self._cam_order.index(cid) if cid in self._cam_order else 0
            stagger_phase = (cam_idx * max(1, self.detect_interval // n_cams)) % self.detect_interval
            if (self._step_counter % self.detect_interval) == stagger_phase and self.async_seg:
                self._dispatch_async_seg(cid, rgb_in)

            st["_frame_idx"] = int(st["_frame_idx"]) + 1
            st["_frames_since_seg"] = int(st["_frames_since_seg"]) + 1
            batch_meta.append((
                obs, rgb_in, st["_last_bbox"], pred_2d,
                st["_last_person_mask"], st["_last_occ_mask"], st["_last_occ_mask_dil"], st["_last_yolo_bbox"],
            ))

        if not batch_meta:
            return poses_2d

        # SINGLE BATCHED GPU LAUNCH FOR ALL READY VIEWS (B = 1..8+ in 1 hipGraphLaunch!)
        batch_outs = pe.infer_vitpose_batch(
            rgbs_bgr=[m[1] for m in batch_meta],
            bboxes=[m[2] for m in batch_meta],
            predicted_kpts_list=[m[3] for m in batch_meta],
            person_masks=[m[4] for m in batch_meta],
            occ_masks_dil=[m[6] for m in batch_meta],
        )

        for meta, (kpts_xy, rtm_conf, _) in zip(batch_meta, batch_outs):
            obs, _, cur_bbox, _, pm, om, om_dil, ybox = meta
            cid = obs.cam_id
            st = self._cam_pose_states[cid]
            fused_conf = rtm_conf.copy()
            sem_vis = np.full(17, 0.85, dtype=np.float32)

            if pm is not None and om is not None:
                gxs = np.clip(np.rint(kpts_xy[:, 0] * 0.25).astype(np.int32), 0, 159)
                gys = np.clip(np.rint(kpts_xy[:, 1] * 0.25).astype(np.int32), 0, 119)
                for j in range(17):
                    gx, gy = int(gxs[j]), int(gys[j])
                    y0, y1 = (gy - 2 if gy >= 2 else 0), (gy + 3 if gy + 3 <= 120 else 120)
                    x0, x1 = (gx - 2 if gx >= 2 else 0), (gx + 3 if gx + 3 <= 160 else 160)
                    p_patch = pm[y0:y1, x0:x1]
                    o_src = om_dil if (j >= 13 and om_dil is not None) else om
                    o_patch = o_src[y0:y1, x0:x1]
                    sz = float(p_patch.size)
                    pr = float(np.count_nonzero(p_patch)) / sz if sz > 0 else 0.0
                    oc = float(np.count_nonzero(o_patch)) / sz if sz > 0 else 0.0
                    rc = float(rtm_conf[j])
                    if pr >= 0.35 or (pr >= 0.22 and oc < 0.22):
                        sem_vis[j] = min(1.0, 0.75 + 0.30 * pr)
                        fc = rc + (0.06 if rc > 0.30 else 0.0)
                        fused_conf[j] = 1.0 if fc > 1.0 else (0.0 if fc < 0.0 else fc)
                    elif oc >= 0.20 and j >= 11:
                        sem_vis[j] = 0.08
                        fused_conf[j] = rc * 0.42
                    elif oc >= 0.35 and j in (7, 8, 9, 10) and rc < 0.62:
                        sem_vis[j] = 0.20
                        fused_conf[j] = rc * 0.60
                    elif pr < 0.08 and j >= 11:
                        sem_vis[j] = 0.15
                        fused_conf[j] = rc * 0.55
                    else:
                        sem_vis[j] = 0.65

            # Update non-ratcheting anchor bbox cleanly
            good = (fused_conf > 0.58) & (sem_vis >= 0.50)
            n_good = int(np.count_nonzero(good))
            if n_good >= 4:
                gx1 = max(0.0, min(639.0, float(np.min(kpts_xy[good, 0])) - 36.0))
                gy1 = max(0.0, min(479.0, float(np.min(kpts_xy[good, 1])) - 36.0))
                gx2 = max(gx1 + 32.0, min(640.0, float(np.max(kpts_xy[good, 0])) + 36.0))
                gy2 = max(gy1 + 32.0, min(480.0, float(np.max(kpts_xy[good, 1])) + 36.0))
                base_b = ybox if ybox is not None else cur_bbox
                st["_last_bbox"] = np.array(
                    [
                        min(float(base_b[0]), max(float(base_b[0]) - 64.0, gx1)),
                        min(float(base_b[1]), max(float(base_b[1]) - 64.0, gy1)),
                        max(float(base_b[2]), min(float(base_b[2]) + 64.0, gx2)),
                        max(float(base_b[3]), min(float(base_b[3]) + 64.0, gy2)),
                    ],
                    dtype=np.float32,
                )
            elif n_good < 2:
                st["_misses"] = int(st["_misses"]) + 1

            if float(np.max(fused_conf)) < 0.20:
                self._cam_last_kpts_640.pop(cid, None)
                continue
            kpts = np.empty((17, 3), dtype=np.float32)
            kpts[:, :2] = kpts_xy[:17]
            kpts[:, 2] = fused_conf[:17]
            self._cam_last_kpts_640[cid] = kpts.copy()
            if obs.intrinsics.width != 640 or obs.intrinsics.height != 480:
                kpts[:, 0] *= float(obs.intrinsics.width) / 640.0
                kpts[:, 1] *= float(obs.intrinsics.height) / 480.0
            poses_2d[cid] = kpts

        return poses_2d

    def trigger_recalibrate(self, cam_id: str | None = None) -> None:
        """Manually trigger non-blocking background recalibration for one or all secondary cameras."""
        self.recalibrator.trigger_recalibrate(cam_id=cam_id)

    def get_camera_health(self) -> dict[str, CameraHealthStatus]:
        return self.recalibrator.get_statuses()

    @staticmethod
    def _bbox_from_2d_points(pts_xy: np.ndarray, w: int = 640, h: int = 480) -> np.ndarray | None:
        """Build a tight padded person crop [x1, y1, x2, y2] from finite 2D joint points (skips YOLO!)."""
        ok = (
            np.isfinite(pts_xy[:, 0])
            & np.isfinite(pts_xy[:, 1])
            & (pts_xy[:, 0] >= -40)
            & (pts_xy[:, 0] <= w + 40)
            & (pts_xy[:, 1] >= -40)
            & (pts_xy[:, 1] <= h + 40)
        )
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

    @staticmethod
    def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
        ix1 = max(float(a[0]), float(b[0]))
        iy1 = max(float(a[1]), float(b[1]))
        ix2 = min(float(a[2]), float(b[2]))
        iy2 = min(float(a[3]), float(b[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        aa = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
        ab = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
        return inter / (aa + ab - inter + 1e-6)

    def _dispatch_async_seg(self, cam_id: str, rgb_in: np.ndarray) -> None:
        """Fire YOLO11-Seg on background iGPU/CPU thread so main Chrono-ROCm pose loop has ZERO detector stalls!"""
        if self.pose_engine is None or self.pose_engine.det_sess is None:
            return
        with self._async_seg_lock:
            if cam_id in self._async_seg_busy:
                return
            self._async_seg_busy.add(cam_id)
        img_copy = rgb_in.copy()

        def _worker() -> None:
            try:
                pe = self.pose_engine
                if pe is not None:
                    res = pe._run_yolo_seg(img_copy, depth_m=None, dcol=0)
                    with self._async_seg_lock:
                        self._async_seg_ready[cam_id] = res
            except Exception:
                pass
            finally:
                with self._async_seg_lock:
                    self._async_seg_busy.discard(cam_id)

        threading.Thread(target=_worker, name=f"MK-AsyncSeg-{cam_id}", daemon=True).start()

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

    def _infer_2d_for_obs(self, obs: CameraObservation, cam_weight: float = 1.0) -> np.ndarray | None:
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

        # Ingest any finished async YOLO11-Seg result in O(1) with ZERO GPU/CPU stall!
        with self._async_seg_lock:
            async_res = self._async_seg_ready.pop(obs.cam_id, None)
        if async_res is not None:
            box_a, sc_a, pm_a, om_a, afm_a = async_res
            if box_a is not None:
                self.pose_engine._last_yolo_bbox = box_a.copy()
                self.pose_engine._last_bbox = (
                    box_a.copy() if self.pose_engine._last_bbox is None
                    else (0.85 * box_a + 0.15 * self.pose_engine._last_bbox)
                )
                self.pose_engine._last_person_mask = pm_a
                self.pose_engine._last_occ_mask = om_a
                self.pose_engine._last_occ_mask_dil = (
                    (cv2.dilate(om_a.astype(np.uint8), self.pose_engine._morph3) > 0)
                    if (om_a is not None and np.any(om_a)) else om_a
                )
                self.pose_engine._last_all_furn_mask_dil = (
                    (cv2.dilate(afm_a.astype(np.uint8), self.pose_engine._morph3) > 0)
                    if (afm_a is not None and np.any(afm_a)) else afm_a
                )
                self.pose_engine._last_person_score = sc_a
                self.pose_engine._misses = 0
                self.pose_engine._frames_since_seg = 0

        cam_idx = self._cam_order.index(obs.cam_id) if obs.cam_id in self._cam_order else 0
        n_cams = max(len(self._cam_order), 1)
        stagger_phase = (cam_idx * max(1, self.detect_interval // n_cams)) % self.detect_interval
        is_det_tick = (self._step_counter % self.detect_interval) == stagger_phase

        # 3D-guided + 2D-guided robust crop box (prevents PS3 Eye losing crouching/floor poses into corners!)
        prev_k640 = self._cam_last_kpts_640.get(obs.cam_id)
        fast_box = None
        n_hi_prev = 0
        if prev_k640 is not None:
            hi_m = prev_k640[:, 2] >= 0.35
            n_hi_prev = int(np.sum(hi_m))
            if n_hi_prev >= 5:
                fast_box = self._bbox_from_2d_points(prev_k640[hi_m, :2], 640, 480)

        proj_box = None
        if pred_2d is not None and cam_weight >= 0.50:
            proj_box = self._bbox_from_2d_points(pred_2d, 640, 480)

        # If camera is calibrated and previous 2D crop drifted far from 3D projection (e.g. floor crouch!),
        # rescue the crop using the 3D reprojected skeleton box!
        if proj_box is not None:
            if fast_box is None or n_hi_prev < 6 or self._box_iou(fast_box, proj_box) < 0.20:
                fast_box = proj_box
            else:
                # Union gently so limbs extending beyond previous frame stay cleanly inside crop
                fast_box = np.array(
                    [
                        min(float(fast_box[0]), float(proj_box[0])),
                        min(float(fast_box[1]), float(proj_box[1])),
                        max(float(fast_box[2]), float(proj_box[2])),
                        max(float(fast_box[3]), float(proj_box[3])),
                    ],
                    dtype=np.float32,
                )

        if fast_box is not None and self.pose_engine._last_bbox is not None:
            self.pose_engine._last_bbox = 0.72 * fast_box + 0.28 * self.pose_engine._last_bbox

        # Non-blocking async YOLO11-Seg refresh when already tracking (0.0 ms stall on main loop!)
        need_sync_det = (self.pose_engine._last_bbox is None) or (self.pose_engine._misses >= 3)
        if is_det_tick and (not need_sync_det) and self.async_seg:
            self._dispatch_async_seg(obs.cam_id, rgb_in)
            skip_det = True
        else:
            skip_det = (not is_det_tick) and (not need_sync_det)

        try:
            pose = self.pose_engine.infer(
                rgb_in,
                predicted_kpts_2d=pred_2d,
                depth_m=obs.depth_m if (obs.modality == CameraModality.RGBD and obs.depth_is_kinect_ir and obs.flip_depth_x) else None,
                dcol=obs.dcol,
                torso_z=float(np.clip(self._pos[18, 2], 0.5, 4.5)) if self._active else 1.8,
                force_detect=need_sync_det,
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
        if obs.intrinsics.width != 640 or obs.intrinsics.height != 480:
            kpts[:, 0] *= float(obs.intrinsics.width) / 640.0
            kpts[:, 1] *= float(obs.intrinsics.height) / 480.0
        return kpts

    def _run_st_occnet(self, j20_obs: np.ndarray, c20: np.ndarray, v20: np.ndarray, dt: float, sanity_bad: np.ndarray) -> None:
        """Update 48-frame causal buffer and smart-gate KinectST-OccNet v7 (<0.8 ms on Chrono-ROCm / CPU)."""
        if self._st_sess_info is None or not (v20[17] and v20[18]):
            self._st_valid = False
            return

        cur_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        cur_vis = np.zeros(NUM_JOINTS, dtype=np.float32)
        for j in range(NUM_JOINTS):
            if v20[j] and not sanity_bad[j]:
                cur_pos[j] = j20_obs[j]
                cur_vis[j] = 1.0 if self._states[j] == "VISIBLE" else 0.55
            else:
                cur_vis[j] = 0.0
                if self._buf_len > 0 and float(self._buf_pos[-1, j, 2]) > 0.25:
                    cur_pos[j] = self._buf_pos[-1, j]
                elif float(self._pos[j, 2]) > 0.25:
                    cur_pos[j] = self._pos[j]
                else:
                    p_anc = j20_obs[18].copy()
                    chain = []
                    cj = j
                    while cj in PARENT_OF and cj not in (18, 17):
                        chain.append(cj)
                        cj = PARENT_OF[cj]
                        if v20[cj] and float(j20_obs[cj, 2]) > 0.25:
                            p_anc = j20_obs[cj].copy()
                            break
                    for node in reversed(chain):
                        if node in REST_LOCAL_OFFSET:
                            p_anc = p_anc + REST_LOCAL_OFFSET[node]
                    cur_pos[j] = p_anc

        dt_c = float(min(0.10, max(0.012, dt)))
        if self._buf_len == 0:
            self._buf_pos[:] = cur_pos[None, :, :]
            self._buf_vis[:] = cur_vis[None, :]
            self._buf_conf[:] = c20[None, :]
            self._buf_dt[:] = dt_c
            self._buf_len = 1
            self._st_valid = False
            return

        self._buf_pos[:-1] = self._buf_pos[1:]
        self._buf_vis[:-1] = self._buf_vis[1:]
        self._buf_conf[:-1] = self._buf_conf[1:]
        self._buf_dt[:-1] = self._buf_dt[1:]
        self._buf_pos[-1] = cur_pos
        self._buf_vis[-1] = cur_vis
        self._buf_conf[-1] = np.clip(c20, 0.0, 1.0)
        self._buf_dt[-1] = dt_c
        self._buf_len = min(self._buf_len + 1, self._st_seq_len)
        if self._buf_len < 6:
            self._st_valid = False
            return

        # Smart-gate strictly on structural body joints (0, 5..16) — NEVER waste GPU/CPU cycles on tiny eye/ear occlusions!
        _BODY_IDXS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
        need_st = any((cur_vis[j] < 0.45) or bool(sanity_bad[j]) for j in _BODY_IDXS)
        if need_st:
            self._st_cooldown = 4
        elif self._st_cooldown > 0:
            self._st_cooldown -= 1
            need_st = True
        if not need_st:
            self._st_valid = False
            return

        pelv_now = cur_pos[18]
        d_torso = cur_pos[17] - pelv_now
        l_torso = float(np.clip(np.linalg.norm(d_torso), 0.32, 0.72))
        inv_l = 1.0 / l_torso

        feat = self._st_feat
        feat.fill(0.0)
        p_norm = (self._buf_pos - pelv_now[None, None, :]) * inv_l
        feat[0, :, :, 0:3] = p_norm
        vel_s = (p_norm[1:] - p_norm[:-1]) / self._buf_dt[1:, None, None]
        np.clip(vel_s, -8.0, 8.0, out=vel_s)
        vel_s *= (self._buf_vis[1:] > 0.1)[:, :, None]
        feat[0, 1:, :, 3:6] = vel_s
        feat[0, :, :, 6] = self._buf_vis
        feat[0, :, :, 7] = self._buf_conf
        feat[0, :, :, 11] = np.clip(self._buf_dt * (1.0 / 0.033), 0.2, 3.0)[:, None]

        sess, in_name, _, n_outs = self._st_sess_info
        try:
            outs = sess.infer(feat) if in_name == "__chrono_hip__" else sess.run(None, {in_name: feat})  # type: ignore[attr-defined]
            p_world = pelv_now[None, :] + outs[0][0] * l_torso
            c_out = outs[3][0] if n_outs >= 4 else outs[2][0]
            if np.all(np.isfinite(p_world)):
                self._st_pos = p_world.astype(np.float32)
                self._st_conf = np.clip(c_out, 0.0, 1.0).astype(np.float32)
                self._st_valid = True
                return
        except Exception:
            self._st_sess_info = None
        self._st_valid = False

    def _update_bone_lengths(self, j20: np.ndarray, c20: np.ndarray, v20: np.ndarray) -> None:
        for bi, (p_idx, c_idx, default_len) in enumerate(BONES):
            if v20[p_idx] and v20[c_idx] and c20[p_idx] >= 0.72 and c20[c_idx] >= 0.72:
                d = float(np.linalg.norm(j20[c_idx] - j20[p_idx]))
                if 0.55 * default_len <= d <= 1.55 * default_len:
                    n = int(self._bone_samples[bi])
                    alpha = 0.22 if n < 15 else 0.025
                    self._bone_lengths[bi] = (1.0 - alpha) * self._bone_lengths[bi] + alpha * d
                    self._bone_samples[bi] = min(n + 1, 10000)
        for a, b in BILATERAL_BONE_PAIRS:
            if self._bone_samples[a] > 3 and self._bone_samples[b] > 3:
                avg = 0.5 * (self._bone_lengths[a] + self._bone_lengths[b])
                self._bone_lengths[a] = avg
                self._bone_lengths[b] = avg

    def _learned_bone_dict(self) -> dict[int, float]:
        return {ch: float(self._bone_lengths[bi]) for ch, bi in _CHILD_TO_BONE_IDX.items()}

    def step(self, mv_frame: MultiViewFrame | None = None) -> Skeleton3DFrame:
        """Process one synchronized `MultiViewFrame` (or grab one from `self.rig`) and return `Skeleton3DFrame`."""
        frame = mv_frame if mv_frame is not None else self.rig.grab_sync()
        now = time.perf_counter() if frame is None else frame.timestamp
        if frame is None or not frame.observations:
            return self.predict(now)

        self._step_counter += 1
        cam_w = self.recalibrator.get_camera_weights()
        poses_2d = self._infer_2d_all_views(frame.observations, cam_w)
        self.last_poses_2d = poses_2d

        # Non-blocking background camera-bump watchdog & hybrid Essential+Metric self-recalibrator
        self.recalibrator.observe(frame.observations, poses_2d)
        cam_w = self.recalibrator.get_camera_weights()

        # Respect safe OP 0x1F multi-Kinect laser-gating settling windows (if sync coordinator is active!)
        depth_clean_mask: dict[str, bool] | None = None
        if self.sync_coordinator is not None and hasattr(self.sync_coordinator, "is_depth_clean"):
            depth_clean_mask = {
                cid: bool(self.sync_coordinator.is_depth_clean(cid, obs.timestamp))
                for cid, obs in frame.observations.items()
            }

        prior17 = self._pos[:17] if self._active else None
        sol = self.solver.fuse(
            frame.observations,
            poses_2d,
            prior_joints_world=prior17,
            cam_weights=cam_w,
            bone_lengths=self._learned_bone_dict() if self._active else None,
            depth_clean_mask=depth_clean_mask,
        )
        self.last_solution = sol

        j20, c20, v20 = _coco17_to_kononect20(sol.joints_world, sol.confidence, sol.valid_mask)
        n_valid = int(np.sum(v20[:17]))
        if n_valid >= 4:
            dt = float(np.clip(now - self._last_meas_ts, 0.002, 0.25)) if self._last_meas_ts > -1e8 else 0.033

            # 1) Biomechanical Human Pose Sanity Check BEFORE filtering (@njit <0.02 ms!)
            pre_rep = self.sanity_checker.check_pose(
                j20,
                conf_20=c20,
                valid_20=v20,
                prev_joints_20=self._pos if self._active else None,
                dt=dt,
                learned_bones=self._bone_lengths,
                floor_y=self._floor_y,
                build_messages=False,
            )
            sanity_bad = ~pre_rep.joint_ok

            # 2) Smart-gated KinectST-OccNet v7 for occluded / sanity-flagged joints
            self._run_st_occnet(j20, c20, v20, dt, sanity_bad)

            # Update per-person bone lengths ONLY from biomechanically sane, high-confidence observations!
            clean_v20 = v20 & pre_rep.joint_ok
            self._update_bone_lengths(j20, c20, clean_v20)

            # 3) Repair ONLY genuinely implausible structural body joints with ST-OccNet (zero lag on fast visible kicks!)
            j20_sane = j20.copy()
            if self._st_valid:
                for j in (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
                    if sanity_bad[j] and float(self._st_conf[j]) >= 0.40:
                        w_st = min(0.65, 0.25 + 0.20 * float(pre_rep.joint_penalties[j]))
                        j20_sane[j] = (1.0 - w_st) * j20_sane[j] + w_st * self._st_pos[j]
                        c20[j] *= 0.72

            j20_sane, post_rep = self.sanity_checker.repair_pose(
                j20_sane,
                conf_20=c20,
                valid_20=v20,
                learned_bones=self._bone_lengths,
                prev_joints_20=self._pos if self._active else None,
                dt=dt,
                floor_y=self._floor_y,
                report=pre_rep,
            )
            self.last_sanity_report = post_rep

            # 4) Regional OneEuroAniso temporal filtering + C1 foot-plant anti-skate + ST-OccNet occlusion hold
            for j in range(NUM_JOINTS):
                if v20[j]:
                    prev_p = self._pos[j].copy()
                    target_p = j20_sane[j]
                    # C1 smooth ground-contact foot-plant stabilization (eliminates VRChat foot-skate!)
                    if self._active and j in (15, 16) and self._floor_y is not None:
                        h_above = float(target_p[1]) - (self._floor_y + 0.055)
                        horiz_spd = math.hypot(float(target_p[0] - prev_p[0]), float(target_p[2] - prev_p[2])) / max(dt, 0.012)
                        if h_above < 0.09 and horiz_spd < 0.26:
                            sh = max(0.0, min(1.0, (0.09 - h_above) / 0.09))
                            sv = max(0.0, min(1.0, (0.26 - horiz_spd) / 0.22))
                            w_plant = 0.72 * (sh * sh * (3.0 - 2.0 * sh)) * (sv * sv * (3.0 - 2.0 * sv))
                            target_p = target_p.copy()
                            target_p[0] = (1.0 - w_plant) * target_p[0] + w_plant * prev_p[0]
                            target_p[2] = (1.0 - w_plant) * target_p[2] + w_plant * prev_p[2]

                    if not self._active or self._last_obs_ts[j] <= -1e8:
                        self._filters[j].reset()
                        fx, fy, fz = self._filters[j].filter_xyz(
                            float(target_p[0]), float(target_p[1]), float(target_p[2]), dt
                        )
                        filt_p = np.array([fx, fy, fz], dtype=np.float32)
                        vel = np.zeros(3, dtype=np.float32)
                    else:
                        fx, fy, fz = self._filters[j].filter_xyz(
                            float(target_p[0]), float(target_p[1]), float(target_p[2]), dt, occluded=bool(sanity_bad[j])
                        )
                        filt_p = np.array([fx, fy, fz], dtype=np.float32)
                        raw_v = (filt_p - prev_p) / dt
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
                    self._vel[j] *= math.exp(-6.5 * dt)
                    pred_occ = self._pos[j] + self._vel[j] * min(dt, 0.04)
                    if self._st_valid and float(self._st_conf[j]) >= 0.30:
                        self._pos[j] = 0.65 * pred_occ + 0.35 * self._st_pos[j]
                    else:
                        self._pos[j] = pred_occ
                    self._conf[j] *= math.exp(-2.5 * dt)
                    self._states[j] = "OCCLUDED"

            # Final fast biomechanical pass guarantees output skeleton NEVER violates human anatomy (reuses pre_rep!)
            self._pos, _ = self.sanity_checker.repair_pose(
                self._pos,
                conf_20=self._conf,
                valid_20=(self._conf > 0.12),
                learned_bones=self._bone_lengths,
                prev_joints_20=None,
                dt=dt,
                floor_y=self._floor_y,
                report=pre_rep,
            )

            # Online floor plane tracking from lowest confident visible ankle (Y up in Kononect World)
            for aj in (15, 16):
                if v20[aj] and c20[aj] >= 0.50 and pre_rep.joint_ok[aj]:
                    est_floor = float(self._pos[aj, 1]) - 0.055
                    if self._floor_y is None:
                        self._floor_y = est_floor
                    elif est_floor < self._floor_y and (self._floor_y - est_floor) < 0.35:
                        self._floor_y = 0.72 * self._floor_y + 0.28 * est_floor
                    else:
                        self._floor_y = 0.996 * self._floor_y + 0.004 * est_floor
            self._last_meas_ts = now
            self._active = True

        return self.predict(now, observations=frame.observations)

    def _compute_extra_feet_and_hands(self, pos: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute 3D `[l_toe, l_heel, r_toe, r_heel, l_hand, r_hand]` (`extra_3d`) for true 6-DOF Amethyst feet & hands."""
        extra_3d = np.zeros((6, 3), dtype=np.float32)
        extra_c = np.zeros(6, dtype=np.float32)

        _, _, fwd_u = estimate_body_forward(pos, conf > 0.10)
        fwd_h = np.array([float(fwd_u[0]), 0.0, float(fwd_u[2])], dtype=np.float32)
        fhn = float(np.linalg.norm(fwd_h))
        fwd_h = (fwd_h / fhn) if fhn > 0.05 else np.array([0.0, 0.0, -1.0], dtype=np.float32)

        for hip_j, knee_j, ank_j, toe_slot, heel_slot in (
            (11, 13, 15, 0, 1),
            (12, 14, 16, 2, 3),
        ):
            p_ank = pos[ank_j]
            u_thigh = pos[knee_j] - pos[hip_j]
            u_shin = p_ank - pos[knee_j]
            tn, sn = float(np.linalg.norm(u_thigh)), float(np.linalg.norm(u_shin))
            foot_dir = fwd_h.copy()
            if tn > 0.10 and sn > 0.10:
                u1 = u_thigh / tn
                u2 = u_shin / sn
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
        """Zero-GPU 120.0 Hz critically-damped rollout emitting `Skeleton3DFrame` for Amethyst / OSC / UDP."""
        ts = time.perf_counter() if timestamp is None else float(timestamp)
        dt = float(np.clip(ts - self._last_meas_ts, 0.0, 0.05)) if self._last_meas_ts > -1e8 else 0.0
        tau = 0.06
        lead = tau * (1.0 - math.exp(-dt / tau))
        pos = (self._pos + self._vel * lead).astype(np.float32)
        vel = (self._vel * math.exp(-dt / tau)).astype(np.float32)
        extra_3d, extra_conf = self._compute_extra_feet_and_hands(pos, self._conf)

        j20_2d = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
        extra_2d = np.zeros((6, 2), dtype=np.float32)
        ref_obs = next(iter(observations.values())) if observations else None
        if ref_obs is not None:
            uv, _ = ref_obs.extrinsics.project_world(pos, ref_obs.intrinsics)
            j20_2d = uv.astype(np.float32)
            uv_e, _ = ref_obs.extrinsics.project_world(extra_3d, ref_obs.intrinsics)
            extra_2d = uv_e.astype(np.float32)
        elif self.rig.nodes:
            ref_node = next(iter(self.rig.nodes.values()))
            uv, _ = ref_node.extrinsics.project_world(pos, ref_node.intrinsics)
            j20_2d = uv.astype(np.float32)
            uv_e, _ = ref_node.extrinsics.project_world(extra_3d, ref_node.intrinsics)
            extra_2d = uv_e.astype(np.float32)

        occ_time = np.where(self._last_obs_ts > -1e8, np.maximum(0.0, ts - self._last_obs_ts), 9.9).astype(np.float32)
        unc = np.clip(0.015 + 0.08 * (1.0 - self._conf), 0.01, 0.30).astype(np.float32)
        torso_z = float(pos[18, 2]) if self._active and pos[18, 2] > 0.2 else 1.8

        return Skeleton3DFrame(
            timestamp=ts,
            joints_3d=pos,
            joints_vel=vel,
            joints_2d=j20_2d,
            confidence=self._conf.copy(),
            states=list(self._states),
            occluded_time=occ_time,
            uncertainty_m=unc,
            torso_z=torso_z,
            recommended_range="near" if torso_z < 2.4 else "normal",
            active=self._active and ((ts - self._last_meas_ts) < 1.5 if self._last_meas_ts > -1e8 else False),
            extra_3d=extra_3d,
            extra_2d=extra_2d,
            extra_conf=extra_conf,
            floor_y=self._floor_y,
            st_occnet_active=bool(self._st_valid),
        )

    def close(self) -> None:
        if self.pose_engine is not None:
            self.pose_engine.close()

    def __enter__(self) -> "MultikonnectTracker":
        return self

    def __exit__(self, *args) -> None:
        self.close()
