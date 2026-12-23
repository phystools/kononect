"""Camera-Agnostic Real-Time 3D Human Pose & Occlusion Tracker SDK (`kononect.tracker`).

Works seamlessly with:
  - Modded Xbox 360 Kinect 1473 (`kononect.KinectCamera`)
  - Any generic RGB-D sensor (Intel RealSense, Orbbec Femto/Astra, Azure Kinect, Stereolabs ZED)
  - Any RGB-only webcam or recorded video file (`depth_m=None`)
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kinect_turbo_capture import FramePacket  # noqa: E402
from occlusion_tracker_3d import (  # noqa: E402
    MultiPersonTracker3D,
    OcclusionAwareTracker3D,
    Skeleton3DFrame,
)
from pose_estimator_dml import DirectMLPoseEngine, Pose2DResult  # noqa: E402
from .gpu_runtime import GpuProfile, detect_gpu_profile


class BodyTracker:
    """High-level generalizable 3D body tracker with auto-detected multi-vendor GPU acceleration."""

    def __init__(
        self,
        quality: str = "auto",
        gpu: str = "auto",
        backbone: str | None = None,
        seg_model: str | None = None,
        device_id: int = 0,
        multi_person: bool = False,
        max_people: int = 3,
        smart_st_gate: bool = True,
        auto_near_mode: bool = True,
        gpu_sync_mode: str | None = None,
        async_seg: bool = True,
        use_ik_fallback: bool = True,
        st_model_name: str | None = None,
        body_calibration: Any = None,
        use_silhouette_refinement: bool = True,
        use_silhouette_dark_fallback: bool = True,
    ) -> None:
        self.gpu_profile: GpuProfile = detect_gpu_profile(preferred_backend=gpu, device_id=device_id)
        q = self.gpu_profile.recommended_quality if quality == "auto" else quality
        self.quality = q
        bb = backbone if backbone is not None else ("vitpose-plus-base" if q == "mocap" else "vitpose-plus-small")
        sm = seg_model if seg_model is not None else ("s" if q == "mocap" else "n")
        sync = gpu_sync_mode if gpu_sync_mode is not None else self.gpu_profile.recommended_sync_mode
        use_chrono = self.gpu_profile.backend in ("chrono_rocm", "chrono_cuda") or gpu in (
            "chrono_rocm", "rocm", "hip", "amd", "igpu", "amd_igpu", "chrono_cuda",
        )
        seg_use_gpu = self.gpu_profile.secondary_igpu_id is not None or self.gpu_profile.backend in ("tensorrt", "cuda", "coreml")

        self.pose_engine = DirectMLPoseEngine(
            device_id=self.gpu_profile.device_id,
            detect_interval=6,
            backbone=bb,  # type: ignore[arg-type]
            seg_device_id=self.gpu_profile.secondary_igpu_id,
            use_chrono_gpu=use_chrono,
            seg_use_gpu=seg_use_gpu,
            seg_model=sm,
            gpu_sync_mode=sync,
            gpu_backend=gpu,
        )
        self.multi_person = bool(multi_person)
        self.max_people = int(max_people)
        self.tracker = OcclusionAwareTracker3D(
            auto_near_mode=auto_near_mode,
            device_id=self.gpu_profile.device_id,
            use_chrono_gpu=use_chrono,
            smart_st_gate=smart_st_gate,
            use_ik_fallback=use_ik_fallback,
            st_model_name=st_model_name,
            gpu_backend=self.gpu_profile.backend,
            body_calibration=body_calibration,
            use_silhouette_refinement=use_silhouette_refinement,
            use_silhouette_dark_fallback=use_silhouette_dark_fallback,
        )
        self.multi_tracker = (
            MultiPersonTracker3D(
                max_people=self.max_people,
                auto_near_mode=auto_near_mode,
                device_id=self.gpu_profile.device_id,
                use_chrono_gpu=use_chrono,
                gpu_backend=self.gpu_profile.backend,
                body_calibration=body_calibration,
                use_silhouette_refinement=use_silhouette_refinement,
                use_silhouette_dark_fallback=use_silhouette_dark_fallback,
            )
            if self.multi_person
            else None
        )
        self.last_pose: Pose2DResult | None = None
        self.async_seg = bool(async_seg) and (self.pose_engine.det_sess is not None) and (not self.multi_person)
        self._seg_stop = threading.Event()
        self._seg_cond = threading.Condition(threading.Lock())
        self._seg_pending: tuple[np.ndarray, np.ndarray | None, int] | None = None
        self._seg_busy = False
        self._seg_last_submit_t = 0.0
        self._seg_frame_ctr = 0
        self._seg_rgb_buf: np.ndarray | None = None
        self._seg_dep_buf: np.ndarray | None = None
        self._seg_thread: threading.Thread | None = None
        if self.async_seg:
            self._seg_thread = threading.Thread(target=self._seg_worker, name="BodyTrackerAsyncSeg", daemon=True)
            self._seg_thread.start()

    def _seg_worker(self) -> None:
        while not self._seg_stop.is_set():
            with self._seg_cond:
                while not self._seg_stop.is_set() and self._seg_pending is None:
                    self._seg_cond.wait(timeout=0.10)
                if self._seg_stop.is_set():
                    break
                job = self._seg_pending
                self._seg_pending = None
                self._seg_busy = True
            if job is not None:
                rgb_s, dep_s, dcol_s = job
                try:
                    self.pose_engine.update_seg_async(rgb_s, depth_m=dep_s, dcol=dcol_s)
                except Exception:
                    pass
            with self._seg_cond:
                self._seg_busy = False

    def _maybe_submit_async_seg(self, rgb_in: np.ndarray, dep_in: np.ndarray | None, dcol: int) -> None:
        if not self.async_seg or self._seg_thread is None:
            return
        self._seg_frame_ctr += 1
        now_s = time.perf_counter()
        if self._seg_frame_ctr < self.pose_engine.detect_interval and (now_s - self._seg_last_submit_t) < 0.16:
            return
        # Fast lock-free skip while background seg worker is still running on iGPU/CPU
        if self._seg_busy or self._seg_pending is not None:
            return
        with self._seg_cond:
            if self._seg_busy or self._seg_pending is not None:
                return
            # Reuse persistent staging buffers (eliminates 2.15 MB OS VirtualAlloc/page-fault churn every 6 frames!)
            if self._seg_rgb_buf is None or self._seg_rgb_buf.shape != rgb_in.shape or self._seg_rgb_buf.dtype != rgb_in.dtype:
                self._seg_rgb_buf = np.empty_like(rgb_in)
            np.copyto(self._seg_rgb_buf, rgb_in)
            dep_ref: np.ndarray | None = None
            if dep_in is not None:
                if self._seg_dep_buf is None or self._seg_dep_buf.shape != dep_in.shape or self._seg_dep_buf.dtype != dep_in.dtype:
                    self._seg_dep_buf = np.empty_like(dep_in)
                np.copyto(self._seg_dep_buf, dep_in)
                dep_ref = self._seg_dep_buf
            self._seg_pending = (self._seg_rgb_buf, dep_ref, int(dcol))
            self._seg_frame_ctr = 0
            self._seg_last_submit_t = now_s
            self._seg_cond.notify()

    def process_rgbd(
        self,
        rgb_bgr: np.ndarray,
        depth_m: np.ndarray | None = None,
        timestamp: float | None = None,
        dcol: int = 0,
    ) -> Skeleton3DFrame:
        """Process a single RGB-D (or RGB-only) numpy frame and return a 20-joint metric 3D `Skeleton3DFrame`."""
        ts = time.perf_counter() if timestamp is None else float(timestamp)
        if rgb_bgr.shape[0] != 480 or rgb_bgr.shape[1] != 640:
            rgb_in = cv2.resize(rgb_bgr, (640, 480), interpolation=cv2.INTER_LINEAR)
        elif not rgb_bgr.flags.c_contiguous:
            rgb_in = np.ascontiguousarray(rgb_bgr)
        else:
            rgb_in = rgb_bgr
        dep_in = depth_m
        if dep_in is not None:
            if dep_in.shape[0] != 480 or dep_in.shape[1] != 640:
                dep_in = cv2.resize(dep_in, (640, 480), interpolation=cv2.INTER_NEAREST)
            elif not dep_in.flags.c_contiguous:
                dep_in = np.ascontiguousarray(dep_in)

        pred_2d = self.tracker.get_predicted_coco17_2d()
        # Synchronous Frame-1 bootstrap guarantees deterministic first-frame detection, then offload YOLO11-Seg
        # to the idle iGPU background worker so process_rgbd() never stalls 20-40ms on segmentation ticks!
        use_skip_det = self.async_seg and (self.pose_engine._last_bbox is not None)
        if use_skip_det:
            self._maybe_submit_async_seg(rgb_in, dep_in, dcol)
        pose = self.pose_engine.infer(
            rgb_in,
            predicted_kpts_2d=pred_2d,
            depth_m=dep_in,
            dcol=dcol,
            torso_z=self.tracker.torso_z,
            skip_detect=use_skip_det,
        )
        self.last_pose = pose
        self.tracker.ingest_measurement(pose, dep_in, dcol, ts)
        return self.tracker.predict_at_120hz(ts)

    def step(self, packet: FramePacket, camera: Any = None) -> Skeleton3DFrame:
        """Process a `FramePacket` from `KinectCamera` (and optionally drive auto Near Mode on `camera`)."""
        if packet.rgb_bgr is None:
            return self.tracker.predict_at_120hz(time.perf_counter())
        ts = packet.rgb_ts - (0.5 / max(packet.rgb_fps, 30.0))
        skel = self.process_rgbd(packet.rgb_bgr, depth_m=packet.depth_m, timestamp=ts, dcol=packet.dcol)
        if camera is not None and hasattr(camera, "set_range_mode"):
            if self.tracker.current_range != packet.range_mode:
                camera.set_range_mode(self.tracker.current_range)
        return skel

    def set_body_calibration(self, profile: Any) -> bool:
        """Hot-load or clear a 360-deg `BodyCalibrationProfile` (JSON path, instance, or None) at runtime."""
        ok = self.tracker.set_body_calibration(profile)
        if self.multi_tracker is not None:
            self.multi_tracker.set_body_calibration(profile)
        return ok

    def predict(self, timestamp: float | None = None) -> Skeleton3DFrame:
        """Zero-GPU 120 Hz critically-damped Kalman predictive rollout at arbitrary render timestamp."""
        return self.tracker.predict_at_120hz(time.perf_counter() if timestamp is None else float(timestamp))

    def close(self) -> None:
        self._seg_stop.set()
        with self._seg_cond:
            self._seg_pending = None
            self._seg_cond.notify_all()
        if self._seg_thread is not None:
            self._seg_thread.join(timeout=1.5)
            self._seg_thread = None
        self.pose_engine.close()

    def __enter__(self) -> "BodyTracker":
        return self

    def __exit__(self, *args) -> None:
        self.close()


__all__ = ["BodyTracker", "Pose2DResult", "Skeleton3DFrame"]
