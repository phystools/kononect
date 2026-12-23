"""Kononect — Hardware-Roofline 129 Hz Modded Xbox 360 Kinect 1414/1473, Multikonnect Multi-Camera, & Multi-Vendor GPU 3D Mocap SDK.

Supports both Xbox 360 Kinect Model 1414 (PS1080 + MT9M112) and Model 1473 (PS1080A6 + MT9M114)
up to 129.2 Hz full-VGA (600 MHz PLL + lossless Bayer8Z + Depth16Z) and 190-325 Hz dynamic/cropped ROI,
plus **Multikonnect v3** heterogeneous multi-Kinect + multi-camera (RGB-D, Depth-Only, and RGB-Only
including PlayStation 3 Eyes at 60-187 Hz and ANY USB/network webcam) 3D fusion with biomechanical
sanity checking, multi-Kinect IR sync, and `kononect-record` community dataset capture.
"""

from __future__ import annotations

__version__ = "3.8.0"

from . import multikonnect
from .camera import (
    HARDWARE_PROFILES,
    FramePacket,
    HardwareProfile,
    KinectCamera,
    decode_bayer8z,
    decode_depth16z_lut,
    list_kinect_devices,
)
from .kinect_errors import (
    KinectBusyError,
    KinectDriverError,
    KinectError,
    KinectIOError,
    KinectNotFoundError,
    KinectStreamError,
)
from .led import (
    KinectAccelTilt,
    KinectLedController,
    LedMode,
    detect_modded_kinect_camera,
)
try:
    from . import compat
    from .gpu_runtime import (
        AcceleratedORTSession,
        AdapterInfo,
        GpuProfile,
        benchmark_gpu,
        build_ort_providers,
        create_optimized_ort_session,
        detect_gpu_profile,
        enumerate_dxgi_adapters,
    )
    from .sinks import AmethystBridge, OSCSkeletonSink, UDPSkeletonSink
    from .tracker import BodyTracker, Pose2DResult, Skeleton3DFrame
except ImportError:  # Lightweight standalone KononectRecorder.exe excludes ONNX/GPU tracker stack
    compat = None  # type: ignore[assignment]
    AcceleratedORTSession = AdapterInfo = GpuProfile = None  # type: ignore[assignment,misc]
    benchmark_gpu = build_ort_providers = create_optimized_ort_session = detect_gpu_profile = enumerate_dxgi_adapters = None  # type: ignore[assignment]
    AmethystBridge = OSCSkeletonSink = UDPSkeletonSink = None  # type: ignore[assignment,misc]
    BodyTracker = Pose2DResult = Skeleton3DFrame = None  # type: ignore[assignment,misc]
from .multikonnect import (
    AutoRecalibrator,
    BiomechanicalSanityChecker,
    CameraExtrinsics,
    CameraHealthStatus,
    CameraIntrinsics,
    CameraModality,
    KinectNode,
    MultiKinectSyncCoordinator,
    MultikonnectRig,
    MultikonnectSolver3D,
    MultikonnectTracker,
    PS3EyeNode,
    PhaseLockController,
    PoseSanityReport,
    RigCalibration,
    UVCCameraNode,
    analyze_kinect_ir_overlap,
    discover_all_cameras,
    list_ps3_eye_devices,
    list_uvc_cameras,
)
from .recorder import (
    KdepzReader,
    KdepzWriter,
    KononectBundlePlayer,
    KononectDatasetRecorder,
    compose_camera_panel,
    preview_dataset_bundle,
    render_depth_colormap,
    run_live_preview,
    verify_dataset_bundle,
)
from .studio import (
    STUDIO_SKELETON_EDGES,
    StudioSkeletonOverlay,
    compose_studio_canvas,
    draw_skeleton_2d_overlay,
    export_point_cloud_ply,
    is_fluent_ui_available,
    pixel_depth_to_world_xyz,
    render_point_cloud_view,
    render_rgbd_alignment_overlay,
)
from .vr_augment import (
    HMD_SPECS,
    augment_dataset_bundle_with_vr_hmd,
    overlay_vr_headset_rgbd,
)
from .ik_solver import (
    LimbIKReport,
    apply_sota_limb_ik_fallback,
    resolve_bilateral_capsule_collisions,
    solve_2bone_swivel_ik,
    solve_constrained_fabrik,
    solve_dls_limb_ik,
)
from .silhouette_skeleton import (
    BodyCalibrationProfile,
    DepthBackgroundModel,
    DepthCameraIntrinsics,
    FloorPlane,
    SilhouetteRefinementReport,
    SilhouetteSkeletonEstimate,
    SilhouetteSkeletonEstimate as SilhouetteSkeletonResult,
    TurnaroundBodyCalibrator,
    TurnaroundProgress,
    estimate_skeleton_from_depth_silhouette,
    refine_joints_with_silhouette_volume,
    warmup_silhouette_jit,
)

__all__ = [
    "__version__",
    "HARDWARE_PROFILES",
    "HMD_SPECS",
    "STUDIO_SKELETON_EDGES",
    "compat",
    "multikonnect",
    "AcceleratedORTSession",
    "AdapterInfo",
    "AmethystBridge",
    "AutoRecalibrator",
    "BiomechanicalSanityChecker",
    "BodyCalibrationProfile",
    "BodyTracker",
    "CameraExtrinsics",
    "CameraHealthStatus",
    "CameraIntrinsics",
    "CameraModality",
    "DepthBackgroundModel",
    "DepthCameraIntrinsics",
    "FloorPlane",
    "FramePacket",
    "GpuProfile",
    "HardwareProfile",
    "KdepzReader",
    "KdepzWriter",
    "KinectAccelTilt",
    "KinectBusyError",
    "KinectCamera",
    "KinectDriverError",
    "KinectError",
    "KinectIOError",
    "KinectLedController",
    "KinectNode",
    "KinectNotFoundError",
    "KinectStreamError",
    "LedMode",
    "LimbIKReport",
    "KononectBundlePlayer",
    "KononectDatasetRecorder",
    "MultiKinectSyncCoordinator",
    "MultikonnectRig",
    "MultikonnectSolver3D",
    "MultikonnectTracker",
    "OSCSkeletonSink",
    "PS3EyeNode",
    "PhaseLockController",
    "Pose2DResult",
    "PoseSanityReport",
    "RigCalibration",
    "SilhouetteRefinementReport",
    "SilhouetteSkeletonEstimate",
    "SilhouetteSkeletonResult",
    "Skeleton3DFrame",
    "StudioSkeletonOverlay",
    "TurnaroundBodyCalibrator",
    "TurnaroundProgress",
    "UDPSkeletonSink",
    "UVCCameraNode",
    "analyze_kinect_ir_overlap",
    "apply_sota_limb_ik_fallback",
    "augment_dataset_bundle_with_vr_hmd",
    "benchmark_gpu",
    "build_ort_providers",
    "compose_camera_panel",
    "compose_studio_canvas",
    "create_optimized_ort_session",
    "decode_bayer8z",
    "decode_depth16z_lut",
    "detect_gpu_profile",
    "detect_modded_kinect_camera",
    "discover_all_cameras",
    "draw_skeleton_2d_overlay",
    "enumerate_dxgi_adapters",
    "estimate_skeleton_from_depth_silhouette",
    "export_point_cloud_ply",
    "is_fluent_ui_available",
    "list_kinect_devices",
    "list_ps3_eye_devices",
    "list_uvc_cameras",
    "overlay_vr_headset_rgbd",
    "pixel_depth_to_world_xyz",
    "preview_dataset_bundle",
    "refine_joints_with_silhouette_volume",
    "render_depth_colormap",
    "render_point_cloud_view",
    "render_rgbd_alignment_overlay",
    "resolve_bilateral_capsule_collisions",
    "run_live_preview",
    "solve_2bone_swivel_ik",
    "solve_constrained_fabrik",
    "solve_dls_limb_ik",
    "verify_dataset_bundle",
    "warmup_silhouette_jit",
]
