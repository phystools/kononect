"""Multikonnect v3.0 — Multi-Kinect & Heterogeneous Multi-Camera 3D Skeletal Tracking (`kononect.multikonnect`).

Supports arbitrary combinations of:
  - **RGB-D** cameras (`KinectNode(modality='rgbd')` — Xbox 360 Kinect Model `1414` & `1473`)
  - **Depth-Only** cameras (`KinectNode(modality='depth')` — 3D surface refinement & free-space occlusion check)
  - **RGB-Only** cameras (`PS3EyeNode` at 60-75 Hz VGA / 125-187 Hz QVGA via WinUSB `OV534` or OpenCV UVC/CL-Eye,
    plus `UVCCameraNode` and `CallbackCameraNode` for any external camera or dataset)
"""

from __future__ import annotations

try:
    from .biomechanics import BiomechanicalSanityChecker, PoseSanityReport, estimate_body_forward
    from .rig import MultikonnectRig, MultikonnectTracker
except ImportError:  # Lightweight standalone recorder bundle excludes ML runtime
    BiomechanicalSanityChecker = None  # type: ignore[assignment,misc]
    PoseSanityReport = None  # type: ignore[assignment,misc]
    estimate_body_forward = None  # type: ignore[assignment]
    MultikonnectRig = None  # type: ignore[assignment,misc]
    MultikonnectTracker = None  # type: ignore[assignment,misc]

from .calibration import (
    bundle_adjust_rig_poses,
    calibrate_cam_essential_metric,
    calibrate_rgb_pair_essential,
    calibrate_rig_from_world_anchors,
    detect_bright_led_blob,
    detect_chessboard_corners,
)
from .kinect_sync import (
    KinectOverlapReport,
    KinectSyncMode,
    MultiKinectSyncCoordinator,
    PhaseLockController,
    analyze_kinect_ir_overlap,
    estimate_ir_interference_score,
)
from .recalibrator import AutoRecalibrator, CameraHealthStatus
from .solver import MultikonnectSolver3D, MultiViewJointSolution
from .sources import (
    CallbackCameraNode,
    CameraNode,
    KinectNode,
    PS3EyeNode,
    UVCCameraNode,
    discover_all_cameras,
    list_ps3_eye_devices,
    list_uvc_cameras,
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
    "BiomechanicalSanityChecker",
    "CallbackCameraNode",
    "CameraExtrinsics",
    "CameraHealthStatus",
    "CameraIntrinsics",
    "CameraModality",
    "CameraNode",
    "CameraObservation",
    "KinectNode",
    "KinectOverlapReport",
    "KinectSyncMode",
    "MultiKinectSyncCoordinator",
    "MultiViewFrame",
    "MultiViewJointSolution",
    "MultikonnectRig",
    "MultikonnectSolver3D",
    "MultikonnectTracker",
    "PS3EyeNode",
    "PhaseLockController",
    "PoseSanityReport",
    "RigCalibration",
    "RigCameraEntry",
    "UVCCameraNode",
    "analyze_kinect_ir_overlap",
    "bundle_adjust_rig_poses",
    "calibrate_cam_essential_metric",
    "calibrate_rgb_pair_essential",
    "calibrate_rig_from_world_anchors",
    "detect_bright_led_blob",
    "detect_chessboard_corners",
    "discover_all_cameras",
    "estimate_body_forward",
    "estimate_ir_interference_score",
    "list_ps3_eye_devices",
    "list_uvc_cameras",
]
