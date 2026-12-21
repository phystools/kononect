"""Kononect — Hardware-Overclocked RGB-D, Multikonnect v3.0 Multi-Camera, & Multi-Vendor GPU 3D Mocap SDK.

Supports both Xbox 360 Kinect Model 1414 (PS1080 + MT9M112) and Model 1473 (PS1080A6 + MT9M114)
up to 129.2 Hz full-VGA (600 MHz PLL + lossless Bayer8Z + Depth16Z) and 190-325 Hz dynamic/cropped ROI,
plus **Multikonnect v3.0** heterogeneous multi-Kinect + multi-camera (RGB-D, Depth-Only, and RGB-Only
including PlayStation 3 Eyes at 60-187 Hz) 3D fusion with auto-detected multi-vendor GPU acceleration.
"""

from __future__ import annotations

__version__ = "3.0.0"

from . import compat, multikonnect
from .camera import (
    HARDWARE_PROFILES,
    FramePacket,
    HardwareProfile,
    KinectCamera,
    decode_bayer8z,
    decode_depth16z_lut,
    list_kinect_devices,
)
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
from .multikonnect import (
    AutoRecalibrator,
    CameraExtrinsics,
    CameraHealthStatus,
    CameraIntrinsics,
    CameraModality,
    KinectNode,
    MultikonnectRig,
    MultikonnectSolver3D,
    MultikonnectTracker,
    PS3EyeNode,
    RigCalibration,
    UVCCameraNode,
    discover_all_cameras,
    list_ps3_eye_devices,
)
from .sinks import AmethystBridge, OSCSkeletonSink, UDPSkeletonSink
from .tracker import BodyTracker, Pose2DResult, Skeleton3DFrame

__all__ = [
    "__version__",
    "HARDWARE_PROFILES",
    "compat",
    "multikonnect",
    "AcceleratedORTSession",
    "AdapterInfo",
    "AmethystBridge",
    "AutoRecalibrator",
    "BodyTracker",
    "CameraExtrinsics",
    "CameraHealthStatus",
    "CameraIntrinsics",
    "CameraModality",
    "FramePacket",
    "GpuProfile",
    "HardwareProfile",
    "KinectCamera",
    "KinectNode",
    "MultikonnectRig",
    "MultikonnectSolver3D",
    "MultikonnectTracker",
    "OSCSkeletonSink",
    "PS3EyeNode",
    "Pose2DResult",
    "RigCalibration",
    "Skeleton3DFrame",
    "UDPSkeletonSink",
    "UVCCameraNode",
    "benchmark_gpu",
    "build_ort_providers",
    "create_optimized_ort_session",
    "decode_bayer8z",
    "decode_depth16z_lut",
    "detect_gpu_profile",
    "discover_all_cameras",
    "enumerate_dxgi_adapters",
    "list_kinect_devices",
    "list_ps3_eye_devices",
]
