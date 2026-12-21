"""Drop-in Stock SDK Compatibility Adapters (`kononect.compat`).

Enables 1-line migration from legacy Xbox 360 Kinect & RGB-D SDKs directly onto Kononect v2.0
(126.9-129.2 Hz full-VGA Bayer8Z+Depth16Z, Optical Near Mode, and multi-vendor GPU 3D tracking):

  1. `libfreenect` drop-in:
       Replace `import freenect` with `from kononect import compat as freenect`
       -> `rgb, ts = freenect.sync_get_video()` / `depth, ts = freenect.sync_get_depth()`
  2. Microsoft Kinect for Windows SDK 1.8 (`NuiSensor` / PyKinect):
       `nui = kononect.compat.to_nui_skeleton_frame(skel)`
       -> exact 20-joint `NUI_SKELETON_POSITION_INDEX` ordering (HIP_CENTER=0 .. FOOT_RIGHT=19)
       with `NOT_TRACKED=0`, `INFERRED=1`, `TRACKED=2` tracking states!
  3. OpenNI / SensorKinect (`OpenNICompatContext`):
       `ctx.wait_and_update_all()`, `ctx.get_image_map()`, `ctx.get_depth_map_mm()`
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import cv2
import numpy as np

from .camera import FramePacket, KinectCamera
from .tracker import Skeleton3DFrame

# ============================================================================
# 1. libfreenect Drop-In Compatibility (`sync_get_video` / `sync_get_depth`)
# ============================================================================
VIDEO_RGB = 0
VIDEO_BAYER = 1
DEPTH_11BIT = 0
DEPTH_REGISTERED = 4
DEPTH_MM = 5

_FREENECT_LOCK = threading.Lock()
_FREENECT_CAM: KinectCamera | None = None


def _ensure_freenect_cam(profile: str = "extreme", range_mode: str = "near") -> KinectCamera:
    global _FREENECT_CAM
    with _FREENECT_LOCK:
        if _FREENECT_CAM is None:
            cam = KinectCamera(profile=profile, range_mode=range_mode)
            cam.start()
            _FREENECT_CAM = cam
        return _FREENECT_CAM


def sync_get_video(index: int = 0, format: int = VIDEO_RGB, profile: str = "extreme") -> tuple[np.ndarray, int]:
    """Drop-in replacement for `freenect.sync_get_video()` returning `(rgb_480x640x3_uint8, timestamp_us)`."""
    del index, format
    cam = _ensure_freenect_cam(profile=profile)
    t0 = time.perf_counter()
    while True:
        pkt = cam.get_latest()
        if pkt.rgb_bgr is not None:
            rgb = cv2.cvtColor(pkt.rgb_bgr, cv2.COLOR_BGR2RGB)
            return rgb, int(pkt.rgb_ts * 1_000_000)
        if time.perf_counter() - t0 > 3.0:
            raise TimeoutError("Timed out waiting for Kinect RGB frame")
        time.sleep(0.002)


def sync_get_depth(index: int = 0, format: int = DEPTH_MM, profile: str = "extreme") -> tuple[np.ndarray, int]:
    """Drop-in replacement for `freenect.sync_get_depth()` returning `(depth_480x640_uint16, timestamp_us)`.

    - `format == DEPTH_11BIT` returns raw 11-bit hardware disparity (`uint16`).
    - `format in (DEPTH_MM, DEPTH_REGISTERED)` returns metric depth in millimeters (`uint16`, `0` = invalid).
    """
    del index
    cam = _ensure_freenect_cam(profile=profile)
    t0 = time.perf_counter()
    while True:
        pkt = cam.get_latest()
        if pkt.depth_m is not None and pkt.depth_raw is not None:
            if format == DEPTH_11BIT:
                return pkt.depth_raw.copy(), int(pkt.depth_ts * 1_000_000)
            mm = np.clip(pkt.depth_m * 1000.0, 0.0, 65535.0).astype(np.uint16)
            return mm, int(pkt.depth_ts * 1_000_000)
        if time.perf_counter() - t0 > 3.0:
            raise TimeoutError("Timed out waiting for Kinect Depth frame")
        time.sleep(0.002)


def sync_stop() -> None:
    """Cleanly stop the shared `libfreenect`-compat capture session and restore stock 240 MHz PLL."""
    global _FREENECT_CAM
    with _FREENECT_LOCK:
        if _FREENECT_CAM is not None:
            _FREENECT_CAM.stop()
            _FREENECT_CAM = None


# ============================================================================
# 2. Microsoft Kinect for Windows SDK 1.8 (`NUI_SKELETON_POSITION_INDEX`)
# ============================================================================
class NuiSkeletonPosition(IntEnum):
    """Exact 20-joint index table from Microsoft Kinect for Windows SDK 1.8 (`NuiSkeleton.h`)."""

    HIP_CENTER = 0
    SPINE = 1
    SHOULDER_CENTER = 2
    HEAD = 3
    SHOULDER_LEFT = 4
    ELBOW_LEFT = 5
    WRIST_LEFT = 6
    HAND_LEFT = 7
    SHOULDER_RIGHT = 8
    ELBOW_RIGHT = 9
    WRIST_RIGHT = 10
    HAND_RIGHT = 11
    HIP_LEFT = 12
    KNEE_LEFT = 13
    ANKLE_LEFT = 14
    FOOT_LEFT = 15
    HIP_RIGHT = 16
    KNEE_RIGHT = 17
    ANKLE_RIGHT = 18
    FOOT_RIGHT = 19


class NuiTrackingState(IntEnum):
    NOT_TRACKED = 0
    INFERRED = 1
    TRACKED = 2


# Direct index mapping: NUI 0..19 -> Kononect 20-joint array (or extremity fallback for hands/feet)
_NUI_TO_KONONECT_IDX: tuple[int, ...] = (
    18,  # 0  HIP_CENTER      <- pelvis
    19,  # 1  SPINE           <- spine
    17,  # 2  SHOULDER_CENTER <- neck
    0,   # 3  HEAD            <- nose/head
    5,   # 4  SHOULDER_LEFT   <- l_shoulder
    7,   # 5  ELBOW_LEFT      <- l_elbow
    9,   # 6  WRIST_LEFT      <- l_wrist
    9,   # 7  HAND_LEFT       <- l_hand (extra_3d[4] if present, else l_wrist)
    6,   # 8  SHOULDER_RIGHT  <- r_shoulder
    8,   # 9  ELBOW_RIGHT     <- r_elbow
    10,  # 10 WRIST_RIGHT     <- r_wrist
    10,  # 11 HAND_RIGHT      <- r_hand (extra_3d[5] if present, else r_wrist)
    11,  # 12 HIP_LEFT        <- l_hip
    13,  # 13 KNEE_LEFT       <- l_knee
    15,  # 14 ANKLE_LEFT      <- l_ankle
    15,  # 15 FOOT_LEFT       <- l_toe  (extra_3d[0] if present, else l_ankle)
    12,  # 16 HIP_RIGHT       <- r_hip
    14,  # 17 KNEE_RIGHT      <- r_knee
    16,  # 18 ANKLE_RIGHT     <- r_ankle
    16,  # 19 FOOT_RIGHT      <- r_toe  (extra_3d[2] if present, else r_ankle)
)


@dataclass
class NuiSkeletonFrame:
    """Microsoft Kinect SDK 1.8 compatible 20-joint skeleton frame."""

    timestamp_ms: int
    tracked: bool
    positions_xyz: np.ndarray        # (20, 3) float32 meters (+X right, +Y up, +Z forward)
    tracking_states: tuple[NuiTrackingState, ...]


def to_nui_skeleton_frame(skel: Skeleton3DFrame) -> NuiSkeletonFrame:
    """Convert a Kononect `Skeleton3DFrame` into exact Microsoft Kinect SDK 1.8 20-joint order."""
    pos = np.zeros((20, 3), dtype=np.float32)
    states: list[NuiTrackingState] = []
    for nui_i, k_i in enumerate(_NUI_TO_KONONECT_IDX):
        pos[nui_i] = skel.joints_3d[k_i]
        if not skel.active:
            states.append(NuiTrackingState.NOT_TRACKED)
        elif skel.states[k_i] == "OCCLUDED":
            states.append(NuiTrackingState.INFERRED)
        else:
            states.append(NuiTrackingState.TRACKED)

    # Upgrade hands/feet with whole-body extremities when available
    if skel.extra_3d is not None and skel.extra_conf is not None:
        ext_map = ((7, 4), (11, 5), (15, 0), (19, 2))
        for nui_i, ext_i in ext_map:
            if skel.extra_conf[ext_i] >= 0.30:
                pos[nui_i] = skel.extra_3d[ext_i]

    return NuiSkeletonFrame(
        timestamp_ms=int(skel.timestamp * 1000.0),
        tracked=bool(skel.active),
        positions_xyz=pos,
        tracking_states=tuple(states),
    )


# ============================================================================
# 3. OpenNI / SensorKinect Context Adapter
# ============================================================================
class OpenNICompatContext:
    """Minimal OpenNI `xn::Context` drop-in adapter over `kononect.KinectCamera`."""

    def __init__(self, profile: str = "extreme", range_mode: str = "near", dynamic_roi: bool = False) -> None:
        self._cam = KinectCamera(profile=profile, range_mode=range_mode, dynamic_roi=dynamic_roi)
        self._last_pkt: FramePacket | None = None
        self._last_seq = -1

    def start_generating_all(self) -> None:
        self._cam.start()

    def stop_generating_all(self) -> None:
        self._cam.stop()

    def wait_and_update_all(self, timeout_s: float = 2.0) -> FramePacket:
        t0 = time.perf_counter()
        while True:
            pkt = self._cam.get_latest()
            if pkt.rgb_bgr is not None and pkt.depth_m is not None and pkt.rgb_seq != self._last_seq:
                self._last_seq = pkt.rgb_seq
                self._last_pkt = pkt
                return pkt
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError("Timed out waiting for OpenNI-compat RGB-D frame")
            time.sleep(0.001)

    def get_image_map(self) -> np.ndarray:
        assert self._last_pkt is not None and self._last_pkt.rgb_bgr is not None
        return cv2.cvtColor(self._last_pkt.rgb_bgr, cv2.COLOR_BGR2RGB)

    def get_depth_map_mm(self) -> np.ndarray:
        assert self._last_pkt is not None and self._last_pkt.depth_m is not None
        return np.clip(self._last_pkt.depth_m * 1000.0, 0.0, 65535.0).astype(np.uint16)

    def __enter__(self) -> "OpenNICompatContext":
        self.start_generating_all()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop_generating_all()


__all__ = [
    "DEPTH_11BIT",
    "DEPTH_MM",
    "DEPTH_REGISTERED",
    "VIDEO_BAYER",
    "VIDEO_RGB",
    "NuiSkeletonFrame",
    "NuiSkeletonPosition",
    "NuiTrackingState",
    "OpenNICompatContext",
    "sync_get_depth",
    "sync_get_video",
    "sync_stop",
    "to_nui_skeleton_frame",
]
