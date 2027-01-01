"""Kononect — Hardware-Roofline 129 Hz Modded Xbox 360 Kinect 1414/1473, Multikonnect Multi-Camera, & Multi-Vendor GPU 3D Mocap SDK.

Supports both Xbox 360 Kinect Model 1414 (PS1080 + MT9M112) and Model 1473 (PS1080A6 + MT9M114)
up to 129.2 Hz full-VGA (600 MHz PLL + lossless Bayer8Z + Depth16Z) and 190-325 Hz dynamic/cropped ROI,
plus **Multikonnect v3** heterogeneous multi-Kinect + multi-camera (RGB-D, Depth-Only, and RGB-Only
including PlayStation 3 Eyes at 60-187 Hz and ANY USB/network webcam) 3D fusion with biomechanical
sanity checking, multi-Kinect IR sync, and `kononect-record` community dataset capture.
"""

from __future__ import annotations

import importlib
import sys

__version__ = "4.2.0"

# PEP 562 lazy export table: keeps `import kononect` / `python -m kononect.autoinstall` /
# `python -m kononect.studio` 100% stdlib-only on fresh environments before cv2/numpy/ORT are installed,
# while preserving every public `kononect.<symbol>` and `from kononect import <symbol>` API 1:1.
# Maps export_name -> (relative_submodule, attribute_name_or_None_for_module)
_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Submodules
    "audio_mic": ("audio_mic", None),
    "autoinstall": ("autoinstall", None),
    "compat": ("compat", None),
    "multikonnect": ("multikonnect", None),
    "precompile": ("precompile", None),
    "precompile_runtime": ("precompile", "precompile_runtime"),
    # audio_mic
    "KinectMicStatus": ("audio_mic", "KinectMicStatus"),
    "ensure_kinect_microphone_ready": ("audio_mic", "ensure_kinect_microphone_ready"),
    "fetch_uac_firmware": ("audio_mic", "fetch_uac_firmware"),
    "find_uac_firmware": ("audio_mic", "find_uac_firmware"),
    "probe_kinect_microphone": ("audio_mic", "probe_kinect_microphone"),
    # camera
    "HARDWARE_PROFILES": ("camera", "HARDWARE_PROFILES"),
    "FramePacket": ("camera", "FramePacket"),
    "HardwareProfile": ("camera", "HardwareProfile"),
    "KinectCamera": ("camera", "KinectCamera"),
    "decode_bayer8z": ("camera", "decode_bayer8z"),
    "decode_depth16z_lut": ("camera", "decode_depth16z_lut"),
    "list_kinect_devices": ("camera", "list_kinect_devices"),
    # kinect_errors
    "KinectBusyError": ("kinect_errors", "KinectBusyError"),
    "KinectDriverError": ("kinect_errors", "KinectDriverError"),
    "KinectError": ("kinect_errors", "KinectError"),
    "KinectIOError": ("kinect_errors", "KinectIOError"),
    "KinectNotFoundError": ("kinect_errors", "KinectNotFoundError"),
    "KinectStreamError": ("kinect_errors", "KinectStreamError"),
    # led
    "KinectAccelTilt": ("led", "KinectAccelTilt"),
    "KinectLedController": ("led", "KinectLedController"),
    "KinectSystemHealth": ("led", "KinectSystemHealth"),
    "LedMode": ("led", "LedMode"),
    "check_power_and_api_status": ("led", "check_power_and_api_status"),
    "detect_modded_kinect_camera": ("led", "detect_modded_kinect_camera"),
    "run_crash_guardian": ("led", "run_crash_guardian"),
    "run_shm_watch_loop": ("led", "run_shm_watch_loop"),
    "spawn_crash_guardian": ("led", "spawn_crash_guardian"),
    # gpu_runtime (optional in lightweight KononectRecorder.exe)
    "AcceleratedORTSession": ("gpu_runtime", "AcceleratedORTSession"),
    "AdapterInfo": ("gpu_runtime", "AdapterInfo"),
    "GpuInitializationError": ("gpu_runtime", "GpuInitializationError"),
    "GpuProfile": ("gpu_runtime", "GpuProfile"),
    "benchmark_gpu": ("gpu_runtime", "benchmark_gpu"),
    "build_ort_providers": ("gpu_runtime", "build_ort_providers"),
    "create_optimized_ort_session": ("gpu_runtime", "create_optimized_ort_session"),
    "detect_gpu_profile": ("gpu_runtime", "detect_gpu_profile"),
    "enumerate_dxgi_adapters": ("gpu_runtime", "enumerate_dxgi_adapters"),
    # sinks / tracker / depth_completer / depth_cloud_fit / v13_rgbd_rig (optional in Recorder.exe)
    "AmethystBridge": ("sinks", "AmethystBridge"),
    "OSCSkeletonSink": ("sinks", "OSCSkeletonSink"),
    "UDPSkeletonSink": ("sinks", "UDPSkeletonSink"),
    "BodyTracker": ("tracker", "BodyTracker"),
    "Pose2DResult": ("tracker", "Pose2DResult"),
    "Skeleton3DFrame": ("tracker", "Skeleton3DFrame"),
    "ChronoDepthCompleter": ("depth_completer", "ChronoDepthCompleter"),
    "DepthCompletionResult": ("depth_completer", "DepthCompletionResult"),
    "register_ir_depth_to_rgb_mm": ("depth_completer", "register_ir_depth_to_rgb_mm"),
    "DepthCloudFitReport": ("depth_cloud_fit", "DepthCloudFitReport"),
    "fit_skeleton_to_depth_cloud": ("depth_cloud_fit", "fit_skeleton_to_depth_cloud"),
    "fit_skeleton_to_world_point_cloud": ("depth_cloud_fit", "fit_skeleton_to_world_point_cloud"),
    "KononectV13Tracker": ("v13_rgbd_rig", "KononectV13Tracker"),
    "V13TrackingResult": ("v13_rgbd_rig", "V13TrackingResult"),
    # multikonnect
    "AutoRecalibrator": ("multikonnect", "AutoRecalibrator"),
    "BiomechanicalSanityChecker": ("multikonnect", "BiomechanicalSanityChecker"),
    "CameraExtrinsics": ("multikonnect", "CameraExtrinsics"),
    "CameraHealthStatus": ("multikonnect", "CameraHealthStatus"),
    "CameraIntrinsics": ("multikonnect", "CameraIntrinsics"),
    "CameraModality": ("multikonnect", "CameraModality"),
    "KinectNode": ("multikonnect", "KinectNode"),
    "MultiKinectSyncCoordinator": ("multikonnect", "MultiKinectSyncCoordinator"),
    "MultikonnectRig": ("multikonnect", "MultikonnectRig"),
    "MultikonnectSolver3D": ("multikonnect", "MultikonnectSolver3D"),
    "MultikonnectTracker": ("multikonnect", "MultikonnectTracker"),
    "PS3EyeNode": ("multikonnect", "PS3EyeNode"),
    "PhaseLockController": ("multikonnect", "PhaseLockController"),
    "PoseSanityReport": ("multikonnect", "PoseSanityReport"),
    "RigCalibration": ("multikonnect", "RigCalibration"),
    "UVCCameraNode": ("multikonnect", "UVCCameraNode"),
    "analyze_kinect_ir_overlap": ("multikonnect", "analyze_kinect_ir_overlap"),
    "discover_all_cameras": ("multikonnect", "discover_all_cameras"),
    "list_ps3_eye_devices": ("multikonnect", "list_ps3_eye_devices"),
    "list_uvc_cameras": ("multikonnect", "list_uvc_cameras"),
    # recorder
    "KdepzReader": ("recorder", "KdepzReader"),
    "KdepzWriter": ("recorder", "KdepzWriter"),
    "KononectBundlePlayer": ("recorder", "KononectBundlePlayer"),
    "KononectDatasetRecorder": ("recorder", "KononectDatasetRecorder"),
    "compose_camera_panel": ("recorder", "compose_camera_panel"),
    "preview_dataset_bundle": ("recorder", "preview_dataset_bundle"),
    "render_depth_colormap": ("recorder", "render_depth_colormap"),
    "run_live_preview": ("recorder", "run_live_preview"),
    "verify_dataset_bundle": ("recorder", "verify_dataset_bundle"),
    # studio
    "STUDIO_SKELETON_EDGES": ("studio", "STUDIO_SKELETON_EDGES"),
    "StudioCameraView": ("studio", "StudioCameraView"),
    "StudioSkeletonOverlay": ("studio", "StudioSkeletonOverlay"),
    "build_studio_camera_entries": ("studio", "build_studio_camera_entries"),
    "compose_studio_canvas": ("studio", "compose_studio_canvas"),
    "draw_skeleton_2d_overlay": ("studio", "draw_skeleton_2d_overlay"),
    "draw_skeleton_reprojected_2d": ("studio", "draw_skeleton_reprojected_2d"),
    "export_combined_point_cloud_ply": ("studio", "export_combined_point_cloud_ply"),
    "export_point_cloud_ply": ("studio", "export_point_cloud_ply"),
    "is_fluent_ui_available": ("studio", "is_fluent_ui_available"),
    "pixel_depth_to_world_xyz": ("studio", "pixel_depth_to_world_xyz"),
    "render_combined_point_cloud_view": ("studio", "render_combined_point_cloud_view"),
    "render_point_cloud_view": ("studio", "render_point_cloud_view"),
    "render_rgbd_alignment_overlay": ("studio", "render_rgbd_alignment_overlay"),
    # vr_augment
    "HMD_SPECS": ("vr_augment", "HMD_SPECS"),
    "augment_dataset_bundle_with_vr_hmd": ("vr_augment", "augment_dataset_bundle_with_vr_hmd"),
    "overlay_vr_headset_rgbd": ("vr_augment", "overlay_vr_headset_rgbd"),
    # ik_solver
    "LimbIKReport": ("ik_solver", "LimbIKReport"),
    "apply_sota_limb_ik_fallback": ("ik_solver", "apply_sota_limb_ik_fallback"),
    "resolve_bilateral_capsule_collisions": ("ik_solver", "resolve_bilateral_capsule_collisions"),
    "solve_2bone_swivel_ik": ("ik_solver", "solve_2bone_swivel_ik"),
    "solve_constrained_fabrik": ("ik_solver", "solve_constrained_fabrik"),
    "solve_dls_limb_ik": ("ik_solver", "solve_dls_limb_ik"),
    # silhouette_skeleton
    "BodyCalibrationProfile": ("silhouette_skeleton", "BodyCalibrationProfile"),
    "DepthBackgroundModel": ("silhouette_skeleton", "DepthBackgroundModel"),
    "DepthCameraIntrinsics": ("silhouette_skeleton", "DepthCameraIntrinsics"),
    "FloorPlane": ("silhouette_skeleton", "FloorPlane"),
    "SilhouetteRefinementReport": ("silhouette_skeleton", "SilhouetteRefinementReport"),
    "SilhouetteSkeletonEstimate": ("silhouette_skeleton", "SilhouetteSkeletonEstimate"),
    "SilhouetteSkeletonResult": ("silhouette_skeleton", "SilhouetteSkeletonEstimate"),
    "TurnaroundBodyCalibrator": ("silhouette_skeleton", "TurnaroundBodyCalibrator"),
    "TurnaroundProgress": ("silhouette_skeleton", "TurnaroundProgress"),
    "estimate_skeleton_from_depth_silhouette": ("silhouette_skeleton", "estimate_skeleton_from_depth_silhouette"),
    "refine_joints_with_silhouette_volume": ("silhouette_skeleton", "refine_joints_with_silhouette_volume"),
    "warmup_silhouette_jit": ("silhouette_skeleton", "warmup_silhouette_jit"),
    # 3D avatar (.glb/.gltf/.blend) skinning, rendering and avatar-only video
    "SkinnedBlendAvatar": ("blend_avatar", "SkinnedBlendAvatar"),
    "load_avatar": ("blend_avatar", "load_avatar"),
    "find_default_local_avatar": ("blend_avatar", "find_default_local_avatar"),
    "render_skinned_avatar_onto_bgra": ("blend_avatar", "render_skinned_avatar_onto_bgra"),
    "AvatarBackground": ("avatar_video", "AvatarBackground"),
    "AvatarPoseStabilizer": ("avatar_video", "AvatarPoseStabilizer"),
    "AvatarVideoRecorder": ("avatar_video", "AvatarVideoRecorder"),
}

_OPTIONAL_TRACKER_MODULES = frozenset({
    "compat",
    "gpu_runtime",
    "sinks",
    "tracker",
    "depth_completer",
    "depth_cloud_fit",
    "v13_rgbd_rig",
})


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    try:
        mod = importlib.import_module(f".{mod_name}", __name__)
    except ImportError:
        if mod_name in _OPTIONAL_TRACKER_MODULES:
            # Lightweight standalone KononectRecorder.exe excludes ONNX/GPU tracker stack.
            # Do not permanently cache None outside frozen binaries so post-install imports work in-process.
            if getattr(sys, "frozen", False):
                globals()[name] = None
            return None
        raise
    val = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "SkinnedBlendAvatar",
    "load_avatar",
    "find_default_local_avatar",
    "render_skinned_avatar_onto_bgra",
    "AvatarBackground",
    "AvatarPoseStabilizer",
    "AvatarVideoRecorder",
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
    "ChronoDepthCompleter",
    "DepthBackgroundModel",
    "DepthCameraIntrinsics",
    "DepthCloudFitReport",
    "DepthCompletionResult",
    "FloorPlane",
    "FramePacket",
    "GpuInitializationError",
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
    "KinectMicStatus",
    "KinectNode",
    "KinectNotFoundError",
    "KinectStreamError",
    "KinectSystemHealth",
    "KononectV13Tracker",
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
    "StudioCameraView",
    "StudioSkeletonOverlay",
    "TurnaroundBodyCalibrator",
    "TurnaroundProgress",
    "UDPSkeletonSink",
    "UVCCameraNode",
    "V13TrackingResult",
    "analyze_kinect_ir_overlap",
    "apply_sota_limb_ik_fallback",
    "augment_dataset_bundle_with_vr_hmd",
    "benchmark_gpu",
    "build_ort_providers",
    "build_studio_camera_entries",
    "check_power_and_api_status",
    "fit_skeleton_to_depth_cloud",
    "fit_skeleton_to_world_point_cloud",
    "register_ir_depth_to_rgb_mm",
    "compose_camera_panel",
    "compose_studio_canvas",
    "create_optimized_ort_session",
    "decode_bayer8z",
    "decode_depth16z_lut",
    "detect_gpu_profile",
    "detect_modded_kinect_camera",
    "discover_all_cameras",
    "draw_skeleton_2d_overlay",
    "draw_skeleton_reprojected_2d",
    "ensure_kinect_microphone_ready",
    "enumerate_dxgi_adapters",
    "estimate_skeleton_from_depth_silhouette",
    "export_combined_point_cloud_ply",
    "export_point_cloud_ply",
    "fetch_uac_firmware",
    "find_uac_firmware",
    "is_fluent_ui_available",
    "list_kinect_devices",
    "list_ps3_eye_devices",
    "list_uvc_cameras",
    "overlay_vr_headset_rgbd",
    "pixel_depth_to_world_xyz",
    "precompile_runtime",
    "preview_dataset_bundle",
    "probe_kinect_microphone",
    "refine_joints_with_silhouette_volume",
    "render_combined_point_cloud_view",
    "render_depth_colormap",
    "render_point_cloud_view",
    "render_rgbd_alignment_overlay",
    "resolve_bilateral_capsule_collisions",
    "run_crash_guardian",
    "run_live_preview",
    "run_shm_watch_loop",
    "solve_2bone_swivel_ik",
    "solve_constrained_fabrik",
    "solve_dls_limb_ik",
    "spawn_crash_guardian",
    "verify_dataset_bundle",
    "warmup_silhouette_jit",
]
