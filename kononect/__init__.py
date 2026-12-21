"""Kononect — Hardware-Overclocked RGB-D & Multi-Vendor GPU Real-Time 3D Human Pose SDK.

Pushes Xbox 360 Kinect 1473 (PS1080A6) silicon to 129.2 Hz full-VGA (600 MHz PLL + lossless
Bayer8Z + Depth16Z) and 190-325 Hz dynamic/cropped ROI, paired with an auto-detected multi-vendor
GPU inference engine (NVIDIA TensorRT/CUDA Graphs, AMD Chrono-ROCm HIP Graphs, Windows DirectML
with heterogeneous iGPU offload, Intel OpenVINO, Apple CoreML, and zero-spin CPU SIMD).
"""

from __future__ import annotations

__version__ = "2.0.0"

from . import compat
from .camera import HARDWARE_PROFILES, FramePacket, HardwareProfile, KinectCamera, decode_bayer8z, decode_depth16z_lut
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

__all__ = [
    "__version__",
    "HARDWARE_PROFILES",
    "compat",
    "AcceleratedORTSession",
    "AdapterInfo",
    "AmethystBridge",
    "BodyTracker",
    "FramePacket",
    "GpuProfile",
    "HardwareProfile",
    "KinectCamera",
    "OSCSkeletonSink",
    "Pose2DResult",
    "Skeleton3DFrame",
    "UDPSkeletonSink",
    "benchmark_gpu",
    "build_ort_providers",
    "create_optimized_ort_session",
    "decode_bayer8z",
    "decode_depth16z_lut",
    "detect_gpu_profile",
    "enumerate_dxgi_adapters",
]
