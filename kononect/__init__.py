"""Kononect — Hardware-Roofline 129 Hz Modded Xbox 360 Kinect 1414/1473, Multikonnect Multi-Camera, & Multi-Vendor GPU 3D Mocap SDK.

Supports both Xbox 360 Kinect Model 1414 (PS1080 + MT9M112) and Model 1473 (PS1080A6 + MT9M114)
up to 129.2 Hz full-VGA (600 MHz PLL + lossless Bayer8Z + Depth16Z) and 190-325 Hz dynamic/cropped ROI,
plus **Multikonnect v3** heterogeneous multi-Kinect + multi-camera (RGB-D, Depth-Only, and RGB-Only
including PlayStation 3 Eyes at 60-187 Hz and ANY USB/network webcam) 3D fusion with biomechanical
sanity checking, multi-Kinect IR sync, and `kononect-record` community dataset capture.
"""

from __future__ import annotations

__version__ = "3.3.0"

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

__all__ = [
    "__version__",
    "HARDWARE_PROFILES",
    "compat",
    "multikonnect",
    "AcceleratedORTSession",
    "AdapterInfo",
    "AmethystBridge",
    "AutoRecalibrator",
    "BiomechanicalSanityChecker",
    "BodyTracker",
    "CameraExtrinsics",
    "CameraHealthStatus",
    "CameraIntrinsics",
    "CameraModality",
    "FramePacket",
    "GpuProfile",
    "HardwareProfile",
    "KdepzReader",
    "KdepzWriter",
    "KinectCamera",
    "KinectNode",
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
    "Skeleton3DFrame",
    "UDPSkeletonSink",
    "UVCCameraNode",
    "analyze_kinect_ir_overlap",
    "benchmark_gpu",
    "build_ort_providers",
    "compose_camera_panel",
    "create_optimized_ort_session",
    "decode_bayer8z",
    "decode_depth16z_lut",
    "detect_gpu_profile",
    "discover_all_cameras",
    "enumerate_dxgi_adapters",
    "list_kinect_devices",
    "list_ps3_eye_devices",
    "list_uvc_cameras",
    "preview_dataset_bundle",
    "render_depth_colormap",
    "run_live_preview",
    "verify_dataset_bundle",
]
