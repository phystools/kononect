"""Multikonnect v3.0 — Multi-Kinect & Heterogeneous Multi-Camera 3D Skeletal Tracking (`kononect.multikonnect`).

Supports arbitrary combinations of:
  - **RGB-D** cameras (`KinectNode(modality='rgbd')` — Xbox 360 Kinect Model `1414` & `1473`)
  - **Depth-Only** cameras (`KinectNode(modality='depth')` — 3D surface refinement & free-space occlusion check)
  - **RGB-Only** cameras (`PS3EyeNode` at 60-75 Hz VGA / 125-187 Hz QVGA via WinUSB `OV534` or OpenCV UVC/CL-Eye,
    plus `UVCCameraNode` and `CallbackCameraNode` for any external camera or dataset)
"""

from __future__ import annotations

from .calibration import (
    bundle_adjust_rig_poses,
    calibrate_rgb_pair_essential,
    calibrate_rig_from_world_anchors,
    detect_bright_led_blob,
    detect_chessboard_corners,
)
from .recalibrator import AutoRecalibrator, CameraHealthStatus
from .rig import MultikonnectRig, MultikonnectTracker
from .solver import MultikonnectSolver3D, MultiViewJointSolution
from .sources import (
    CallbackCameraNode,
    CameraNode,
    KinectNode,
    PS3EyeNode,
    UVCCameraNode,
    discover_all_cameras,
    list_ps3_eye_devices,
)
from .types import (
    CameraExtrinsics,
    CameraIntrinsics,
    CameraModality,
    CameraObservation,
    MultiViewFrame,
    RigCalibration,
    RigCameraEntry,
)

__all__ = [
    "AutoRecalibrator",
    "CallbackCameraNode",
    "CameraExtrinsics",
    "CameraHealthStatus",
    "CameraIntrinsics",
    "CameraModality",
    "CameraNode",
    "CameraObservation",
    "KinectNode",
    "MultiViewFrame",
    "MultiViewJointSolution",
    "MultikonnectRig",
    "MultikonnectSolver3D",
    "MultikonnectTracker",
    "PS3EyeNode",
    "RigCalibration",
    "RigCameraEntry",
    "UVCCameraNode",
    "bundle_adjust_rig_poses",
    "calibrate_rgb_pair_essential",
    "calibrate_rig_from_world_anchors",
    "detect_bright_led_blob",
    "detect_chessboard_corners",
    "discover_all_cameras",
    "list_ps3_eye_devices",
]
