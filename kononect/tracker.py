"""Camera-Agnostic Real-Time 3D Human Pose & Occlusion Tracker SDK (`kononect.tracker`).

Works seamlessly with:
  - Modded Xbox 360 Kinect 1473 (`kononect.KinectCamera`)
  - Any generic RGB-D sensor (Intel RealSense, Orbbec Femto/Astra, Azure Kinect, Stereolabs ZED)
  - Any RGB-only webcam or recorded video file (`depth_m=None`)
"""

from __future__ import annotations

import sys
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
    ) -> None:
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass
        self.gpu_profile: GpuProfile = detect_gpu_profile(preferred_backend=gpu, device_id=device_id)
        q = self.gpu_profile.recommended_quality if quality == "auto" else quality
        self.quality = q
        bb = backbone if backbone is not None else ("vitpose-plus-base" if q == "mocap" else "vitpose-plus-small")
        sm = seg_model if seg_model is not None else ("s" if q == "mocap" else "n")
        sync = gpu_sync_mode if gpu_sync_mode is not None else self.gpu_profile.recommended_sync_mode
        use_chrono = gpu in ("auto", "chrono_rocm", "rocm", "hip", "amd")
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
        )
        self.multi_tracker = (
            MultiPersonTracker3D(
                max_people=self.max_people,
                auto_near_mode=auto_near_mode,
                device_id=self.gpu_profile.device_id,
                use_chrono_gpu=use_chrono,
            )
            if self.multi_person
            else None
        )
        self.last_pose: Pose2DResult | None = None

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
        else:
            rgb_in = rgb_bgr
        dep_in = depth_m
        if dep_in is not None and (dep_in.shape[0] != 480 or dep_in.shape[1] != 640):
            dep_in = cv2.resize(dep_in, (640, 480), interpolation=cv2.INTER_NEAREST)

        pred_2d = self.tracker.get_predicted_coco17_2d()
        pose = self.pose_engine.infer(
            rgb_in,
            predicted_kpts_2d=pred_2d,
            depth_m=dep_in,
            dcol=dcol,
            torso_z=self.tracker.torso_z,
            skip_detect=False,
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

    def predict(self, timestamp: float | None = None) -> Skeleton3DFrame:
        """Zero-GPU 120 Hz critically-damped Kalman predictive rollout at arbitrary render timestamp."""
        return self.tracker.predict_at_120hz(time.perf_counter() if timestamp is None else float(timestamp))

    def close(self) -> None:
        self.pose_engine.close()

    def __enter__(self) -> "BodyTracker":
        return self

    def __exit__(self, *args) -> None:
        self.close()


__all__ = ["BodyTracker", "Pose2DResult", "Skeleton3DFrame"]
