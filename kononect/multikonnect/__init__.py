"""Multikonnect v3.0 — Multi-Kinect & Heterogeneous Multi-Camera 3D Skeletal Tracking (`kononect.multikonnect`).

Supports arbitrary combinations of:
  - **RGB-D** cameras (`KinectNode(modality='rgbd')` — Xbox 360 Kinect Model `1414` & `1473`)
  - **Depth-Only** cameras (`KinectNode(modality='depth')` — 3D surface refinement & free-space occlusion check)
  - **RGB-Only** cameras (`PS3EyeNode` at 60-75 Hz VGA / 125-187 Hz QVGA via WinUSB `OV534` or OpenCV UVC/CL-Eye,
    plus `UVCCameraNode` and `CallbackCameraNode` for any external camera or dataset)
"""

from __future__ import annotations

import importlib
from typing import Any

# Lazy-load heavy ML/tracker submodules (rig, biomechanics) via PEP 562 so importing lightweight
# kononect.multikonnect.{types,sources,kinect_sync,cloud_fusion} in Kononect Studio NEVER pulls onnxruntime/torch!
_LAZY_MK_EXPORTS: dict[str, tuple[str, str]] = {
    "BiomechanicalSanityChecker": ("biomechanics", "BiomechanicalSanityChecker"),
    "PoseSanityReport": ("biomechanics", "PoseSanityReport"),
    "estimate_body_forward": ("biomechanics", "estimate_body_forward"),
    "MultikonnectRig": ("rig", "MultikonnectRig"),
    "MultikonnectTracker": ("rig", "MultikonnectTracker"),
    "SplatCanonicalSkeletonEngine": ("splat_skeleton", "SplatCanonicalSkeletonEngine"),
    "SplatSkeletonDiagnostics": ("splat_skeleton", "SplatSkeletonDiagnostics"),
    "SplatSkeletonViewResult": ("splat_skeleton", "SplatSkeletonViewResult"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_MK_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    try:
        mod = importlib.import_module(f".{mod_name}", __name__)
    except ImportError:
        return None
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val

from .calibration import (
    bundle_adjust_rig_poses,
    calibrate_cam_essential_metric,
    calibrate_rgb_pair_essential,
    calibrate_rig_from_world_anchors,
    detect_bright_led_blob,
    detect_chessboard_corners,
)
from .cloud_fusion import (
    MULTIKINECT_CAM_COLORS_BGR,
    CloudAlignmentResult,
    FloorPlaneEstimate,
    ForegroundMotionAutoAligner,
    TdmCleanDepthHold,
    align_multikinect_clouds_floor_icp,
    backproject_depth_to_world,
    build_floor_level_transform,
    estimate_floor_plane_from_depth,
    get_camera_accent_color_bgr,
    level_secondary_extrinsics_to_floor,
    refine_extrinsics_icp_clouds,
    refine_feet_6dof_from_world_cloud,
    sample_multiview_person_fg_cloud,
    solve_rigid_kabsch_se3,
)
from .kinect_sync import (
    KinectOverlapReport,
    KinectSyncMode,
    MultiKinectSyncCoordinator,
    OpticalBeaconSyncController,
    OpticalEdgeObservation,
    PhaseLockController,
    analyze_kinect_ir_overlap,
    compute_depth_band_phase_error,
    compute_tdm_slot_windows,
    detect_optical_strobe_edge_row,
    detect_shared_usb_bus_groups,
    estimate_ir_interference_score,
    recommend_single_hub_profile,
)
from .recalibrator import AutoRecalibrator, CameraHealthStatus
from .solver import MultikonnectSolver3D, MultiViewJointSolution
from .sources import (
    CallbackCameraNode,
    CameraNode,
    KinectNode,
    PS3EyeNode,
    UVCCameraNode,
    classify_uvc_camera,
    discover_all_cameras,
    list_ps3_eye_devices,
    list_uvc_cameras,
    recommend_ps3_eye_mode,
    validate_multikonnect_rig_nodes,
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
    "CloudAlignmentResult",
    "FloorPlaneEstimate",
    "KinectNode",
    "KinectOverlapReport",
    "KinectSyncMode",
    "MULTIKINECT_CAM_COLORS_BGR",
    "MultiKinectSyncCoordinator",
    "OpticalBeaconSyncController",
    "OpticalEdgeObservation",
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
    "backproject_depth_to_world",
    "bundle_adjust_rig_poses",
    "calibrate_cam_essential_metric",
    "calibrate_rgb_pair_essential",
    "calibrate_rig_from_world_anchors",
    "compute_depth_band_phase_error",
    "compute_tdm_slot_windows",
    "detect_bright_led_blob",
    "detect_chessboard_corners",
    "detect_optical_strobe_edge_row",
    "detect_shared_usb_bus_groups",
    "discover_all_cameras",
    "estimate_body_forward",
    "estimate_ir_interference_score",
    "list_ps3_eye_devices",
    "list_uvc_cameras",
    "recommend_single_hub_profile",
    "refine_extrinsics_icp_clouds",
    "refine_feet_6dof_from_world_cloud",
    "sample_multiview_person_fg_cloud",
    "solve_rigid_kabsch_se3",
]
