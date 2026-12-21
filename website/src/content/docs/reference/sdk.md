---
title: Python SDK & CLI Reference
description: Complete API reference for phystools-kononect v3.0 Python classes, Multikonnect multi-camera & PS3 Eye APIs, hardware profiles, stock SDK compatibility adapters, and CLI entry points.
---

## Python Package (`import kononect`)

### GPU Silicon Auto-Detection (`kononect.gpu_runtime`)

| Symbol | Signature / Fields | Description |
|---|---|---|
| `detect_gpu_profile` | `(preferred_backend="auto", device_id=0) -> GpuProfile` | Probes live NVIDIA CUDA, AMD HIP, Windows DXGI, Apple Metal/CoreML, Intel OpenVINO, and CPU SIMD. |
| `GpuProfile` | `.vendor`, `.backend`, `.device_name`, `.arch_name`, `.device_id`, `.secondary_igpu_id`, `.vram_gb`, `.has_fp16_tc`, `.has_bf16_tc`, `.has_fp8_tc`, `.has_graph_capture`, `.recommended_quality`, `.summary()` | Immutable hardware profile and auto-tuned execution settings. |
| `create_optimized_ort_session` | `(model_path, profile=None, role="pose", device_id_override=None, cpu_threads=0, cache_dir=None)` | Builds zero-spin, hardware-tuned ONNX Runtime `InferenceSession` (TensorRT FP16 + cache, CUDA Graphs, OpenVINO FP16, CoreML, DirectML iGPU offload, or CPU). |
| `AcceleratedORTSession` | `.run_single(x: np.ndarray) -> list[np.ndarray]` | Zero-copy `OrtIoBinding` wrapper for CUDA, TensorRT, and ROCm sessions. |
| `benchmark_gpu` | `(backbone="vitpose-plus-small", gpu="auto", iters=80, warmup=15) -> dict` | Runs synthetic roofline latency & throughput benchmark on the auto-detected backend. |

---

### Modded Kinect `1414` & `1473` Capture (`kononect.camera`)

| Symbol | Signature / Methods | Description |
|---|---|---|
| `KinectCamera` | `(profile="extreme", range_mode="near", dynamic_roi=False, flip_depth_x=True, device_index=0, bus=None, address=None, serial=None, stream_rgb=True, stream_depth=True)` | Context manager supporting both Model `1414` (`MT9M112`) and `1473` (`MT9M114`), multi-Kinect selection, independent RGB/Depth switches, and safe `240 MHz` PLL restore on exit. |
| `list_kinect_devices` | `() -> list[dict]` | Enumerates all connected Kinects (`045E:02AE/02BF`) with deterministic `(bus, address, serial, device_index)`. |
| `cam.stream` | `(wait_for="rgb", poll_s=0.001) -> Iterator[FramePacket]` | Yields fresh `FramePacket`s (`rgb_bgr`, `depth_m`, `depth_raw`, `rgb_fps`, `depth_fps`, `depth_roi_h`, `rgb_compressed`, `range_mode`, `dcol`). |
| `cam.set_range_mode` | `(mode: "normal" \| "near" \| "ultra_near")` | Hot-switches hardware Optical Near Mode (`MT9M001 Reg 0x02`) live mid-stream. |
| `cam.set_depth_roi_height` | `(dep_h: int)` | Queues a live **`17 ms`** top-anchored hardware Depth ROI switch (`200..480` rows) without restarting USB. |
| `HARDWARE_PROFILES` | `worldrecord`, `extreme`, `max`, `ultra`, `roi120`, `turbo260`, `turbo300`, `safe` | Dictionary of verified silicon clock & codec presets. |
| `decode_bayer8z` | `(buf: uint8[], out_flat: uint8[], max_px: int) -> int` | Bit-exact Numba `@njit(nogil=True)` UYVY-3ch `Bayer8Z` (`0x000C=1`) decoder (`1.07 ms`). |
| `decode_depth16z_lut` | `(buf, lut, flip_x, out_raw, out_m) -> int` | Bit-exact fused Numba `nogil` `Depth16Z` (`0x0012=1`) + X-flip + meter LUT decoder (`2.31 ms`). |

---

### Camera-Agnostic 3D Body Tracker (`kononect.tracker`)

| Symbol | Signature / Methods | Description |
|---|---|---|
| `BodyTracker` | `(quality="auto", gpu="auto", backbone=None, seg_model=None, device_id=0, multi_person=False, max_people=3, smart_st_gate=True)` | Multi-vendor GPU 20-joint 3D pose & severe-occlusion tracker (`ViTPose++` + `DARK-Pose` + Top-3 Hungarian + `KinectST-OccNet v7` + `OneEuroAniso`). |
| `tracker.step` | `(packet: FramePacket, camera=None) -> Skeleton3DFrame` | Processes a `KinectCamera` packet (and optionally drives auto Near Mode on `camera`). |
| `tracker.process_rgbd` | `(rgb_bgr: ndarray, depth_m: ndarray \| None = None, timestamp=None, dcol=0) -> Skeleton3DFrame` | Generic entry point for **any** RGB-D camera (RealSense, Orbbec, Azure Kinect) or RGB webcam (`depth_m=None`). |
| `tracker.predict` | `(timestamp=None) -> Skeleton3DFrame` | Zero-GPU 120 Hz critically-damped Kalman predictive rollout at arbitrary render timestamps. |

---

### Real-Time Output Sinks (`kononect.sinks`) & Stock SDK Compat (`kononect.compat`)

- **`kononect.AmethystBridge(shm_name="Local\\Kinect1473AmethystV1")`** — Lock-free `< 40 µs` 120.0 Hz Windows Shared Memory publisher for [`phystools/kononectplugin`](https://github.com/phystools/kononectplugin).
- **`kononect.OSCSkeletonSink(host="127.0.0.1", port=9000)`** — Zero-dependency pure-Python OSC 1.0 transmitter for VRChat `/tracking/trackers/{1..8}/position`.
- **`kononect.UDPSkeletonSink(host="127.0.0.1", port=9000)`** — Compact ASCII JSON UDP broadcaster for Unity, Unreal, ROS 2, or robotics.
- **`kononect.compat`** — 1-line `libfreenect` (`sync_get_video`, `sync_get_depth`, `sync_stop`), Microsoft Kinect SDK 1.8 (`NuiSkeletonPosition`, `NuiTrackingState`, `to_nui_skeleton_frame`), and `OpenNICompatContext`.

---

### Multikonnect Multi-Kinect & Multi-Camera Fusion (`kononect.multikonnect`)

| Symbol | Signature / Methods | Description |
|---|---|---|
| `KinectNode` | `(cam_id, device_index=0, modality="rgbd"\|"depth"\|"rgb", profile="extreme", ...)` | Multi-device Kinect `1414`/`1473` node; `modality="depth"` disables EP1 RGB to save `> 60%` USB bandwidth. |
| `PS3EyeNode` | `(cam_id, device_index=0, width=640\|320, height=480\|240, fps=60\|75\|125\|187, backend="auto"\|"libusb"\|"uvc")` | Native zero-driver WinUSB `OV534`/`OV7720` RAW8 Bayer capture (`70.4 FPS` VGA / `187.4 FPS` QVGA) + automatic OpenCV UVC/CL-Eye fallback. |
| `UVCCameraNode` / `CallbackCameraNode` | `(cam_id, device_index=0, ...)` / `(cam_id, modality, intrinsics, ...)` | Standard USB webcam node or bring-your-own RGB-D/Depth/RGB frame provider. |
| `MultikonnectRig` | `(nodes, calibration=None, max_skew_s=0.040)` | Lifecycle manager & exposure-midpoint soft synchronizer across heterogeneous cameras. |
| `MultikonnectSolver3D` | `.fuse(observations, poses_2d, prior_joints_world=None) -> MultiViewJointSolution` | Robust Huber IRLS Plücker ray triangulation + metric depth anchors + `DEPTH_ONLY` 3D surface refinement & free-space check. |
| `MultikonnectTracker` | `(rig, quality="auto", gpu="auto", auto_recalibrate=True, calibration_save_path=None, detect_interval=16)` -> `.step()` / `.predict()` / `.trigger_recalibrate()` | End-to-end multi-view GPU 3D tracker with staggered 3D-bbox fast-path & non-blocking background camera-bump healing, emitting 20-joint `Skeleton3DFrame` directly into Amethyst / VRChat OSC / UDP. |
| `AutoRecalibrator` | `.observe(...)` / `.trigger_recalibrate()` / `.get_statuses()` | Self-healing background camera-bump detector & online Huber-LM pose updater with automatic `multikonnect_rig.json` persistence. |
| `RigCalibration` | `.save(path)` / `.load(path)` / `calibrate_rig_from_world_anchors(...)` | Multi-camera `solvePnPRansac` + global Levenberg–Marquardt bundle adjustment + Essential-matrix RGB pair calibration. |
| `discover_all_cameras` | `() -> dict` | Discovers all connected Kinects (`1414`/`1473`) and PlayStation 3 Eyes (`1415:2000`) in one call. |

---

## CLI Entry Points

Installed automatically via `pip install -e .`:

| Command | Purpose | Common Flags |
|---|---|---|
| **`kononect-track`** | Single-Kinect 120 Hz 3D tracker, viewer, or headless Amethyst daemon | `--amethyst`, `--quality auto\|balanced\|mocap\|eco`, `--hw-profile extreme\|worldrecord\|max\|ultra\|roi120\|turbo260\|turbo300\|safe`, `--dynamic-roi`, `--gpu auto`, `--multi-skeleton` |
| **`kononect-multikonnect`** | **Multikonnect v3.0** heterogeneous multi-Kinect + PS3 Eye 120 Hz tracker | `--list`, `--cam kinect:0:rgbd:ultra`, `--cam ps3eye:0:640x480@50`, `--calibration multikonnect_rig.json`, `--viewer`, `--amethyst`, `--no-auto-recalibrate`, `--osc host:port`, `--udp host:port` |
| **`kononect-calibrate`** | Multi-camera interactive visual calibration (`multikonnect_rig.json`) | `--list`, `--cam ...`, `--mode person\|wand\|checkerboard`, `--samples 180`, `--out multikonnect_rig.json` |
| **`kononect-bench`** | Live GPU silicon & codec roofline benchmark | `--gpu auto`, `--iters 80`, `--live-kinect`, `--profile extreme` |
| **`kononect-flash`** | Brick-proof Bank B `bulk_3072_v3` flasher (`1414` + `1473`) & stock rollback | `--install`, `--restore <backup.bin>`, `--device-index 0` |
| **`kononect-grab`** | 100% read-only Universal Firmware Grabber (`1517`/other FW) | `--check-only`, `--model-label 1517`, `--device-index 0`, `--out-dir firmware_dumps` |
