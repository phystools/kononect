---
title: Python SDK & CLI Reference
description: Complete API reference for phystools-kononect v4.1.1 Python classes, Chrono-first NVIDIA CUDA & AMD ROCm kernels, precompile-before-launch runtime, zero-copy GPU ChronoBLAS/MLOps & Native Rust core, 26-joint OmniBody v20.3 + 6-DoF foot tracking, GravityFloor & HybrIK-X FK One-Euro, Lean 4 formal verification gatekeeper, Multikonnect multi-camera APIs, and CLI entry points.
---

## Python Package (`import kononect`)

### GPU & iGPU Silicon Auto-Detection (`kononect.gpu_runtime`)

| Symbol | Signature / Fields | Description |
|---|---|---|
| `detect_gpu_profile` | `(preferred_backend="auto", device_id=0) -> GpuProfile` | Probes live NVIDIA CUDA/TRT/Chrono-CUDA, AMD HIP dGPU & Ryzen iGPU (`preferred_backend="igpu"` / `"amd_igpu"` / `"chrono_cuda"` / `"chrono_rocm"`), Windows DXGI (strictly filtering virtual display adapters like `Parsec`, `Virtual Desktop`, `IddSampleDriver`), Apple Metal/CoreML (`M1–M6+`), Intel OpenVINO (`Xe`/`Xe2`), and CPU SIMD, with per-adapter WDDM DirectML safety (`register_active_dml_device` / `check_wddm_directml_safety`). |
| `GpuProfile` | `.vendor`, `.backend`, `.device_name`, `.arch_name`, `.device_id`, `.secondary_igpu_id`, `.vram_gb`, `.has_fp16_tc`, `.has_bf16_tc`, `.has_fp8_tc`, `.has_graph_capture`, `.recommended_quality`, `.summary()` | Immutable hardware profile and auto-tuned execution settings. |
| `GpuArchTuning` | `.arch_tag`, `.is_igpu`, `.recommended_max_batch`, `.prefer_graph`, `.recommended_fp8`, `.sync_yield_ms`, `.l2_cache_bytes` | Chrono silicon registry tuning record across NVIDIA `sm_75..sm_120+`, AMD dGPU & Ryzen APU iGPUs (`gfx1035`/`gfx1103`/`gfx1150`/`gfx1151`), Intel `Xe`/`Xe2`, Apple `M1–M6+`, and CPU SIMD. |
| `query_arch_tuning` | `(profile: GpuProfile) -> GpuArchTuning` | Returns per-architecture Chrono tuning defaults (batch limits, graph capture, WDDM sync yield, L2 cache size) for a detected `GpuProfile`. |
| `get_physical_cpu_count` | `() -> int` | Returns true physical CPU core count for zero-spin ORT thread capping. |
| `create_optimized_ort_session` | `(model_path, profile=None, role="pose", device_id_override=None, cpu_threads=0, cache_dir=None)` | Builds zero-spin, hardware-tuned ONNX Runtime `InferenceSession` (TensorRT FP16 + cache, CUDA IO-Binding, OpenVINO `GPU_FP16` latency mode, CoreML `MLProgram`, DirectML with WDDM dGPU contention guard, or CPU). |
| `AcceleratedORTSession` | `.run_single(x: np.ndarray) -> list[np.ndarray]` | Zero-copy persistent `OrtValue` IO-Binding wrapper for CUDA, TensorRT, and ROCm sessions. |
| `benchmark_gpu` | `(backbone="vitpose-plus-small", gpu="auto", iters=80, warmup=15, models_dir=None, batch_size=1, device_id=0) -> dict` | Runs synthetic roofline latency & throughput benchmark for `vitpose-plus-small`, `vitpose-plus-base`, `st-occnet`, `st-occnet-v7`, or `st-occnet-v8` across `gpu="auto"`, `"igpu"`, `"chrono_cuda"`, `"chrono_rocm"`, etc. |
| `ChronoSTOccNetV10HIP` / `ChronoSTOccNetV10CUDA` | `(onnx_path, device_id=0, backend="rocm"\|"cuda")` *(in `kinect_chrono_gpu`)* | Single-`hipGraph`/`cuGraph` native engine for 25-ch `KinectBioHybrid-SwivelIK v10.3` (60 static GPU nodes, `0%` DirectML WDDM conflict: **`0.673 ms / 1,487 Hz`** RX 6800S, **`0.854 ms / 1,171 Hz`** Radeon 680M iGPU, `<= 4.29e-6` parity, `14/14` AMD `hiprtc` targets). |
| `ChronoSTOccNetV11HIP` / `ChronoSTOccNetV11CUDA` | `(onnx_path, device_id=0, backend="rocm"\|"cuda")` *(in `kinect_chrono_gpu`)* | Single-`hipGraph`/`cuGraph` native engine for opt-in 32-ch `KinectBioHybrid-OOF v11` with 5th `contact_out` foot/seat head (**`0.70 ms`** RX 6800S / **`0.89 ms`** Radeon 680M, `<= 1.67e-6` 7-regime parity). |
| `ChronoViTPoseHIP.submit_peaks_async` / `.await_peaks` | Async split-phase ViTPose graph submission *(in `kinect_chrono_gpu`)* | Overlaps CPU segmentation copy, KF rollout, and depth-silhouette masking behind in-flight GPU ViTPose execution (`0.000000` parity vs. synchronous `infer_peaks()`). |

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
| `decode_bayer8z` | `(buf: uint8[], out_flat: uint8[], max_px: int) -> int` | Bit-exact Numba `@njit(nogil=True)` UYVY-3ch `Bayer8Z` (`0x000C=1`) decoder (`0.581 ms` / `1,720 FPS`). |
| `decode_depth16z_lut` | `(buf, lut, flip_x, out_raw, out_m) -> int` | Bit-exact fused Numba `nogil` `Depth16Z` (`0x0012=1`) + X-flip + meter LUT decoder (`1.304 ms` / `767 FPS`). |

---

### Camera-Agnostic 3D Body Tracker (`kononect.tracker`)

| Symbol | Signature / Methods | Description |
|---|---|---|
| `BodyTracker` | `(quality="auto", gpu="auto", backbone=None, seg_model=None, device_id=0, multi_person=False, max_people=3, smart_st_gate=True, auto_near_mode=True, gpu_sync_mode=None, async_seg=True, use_ik_fallback=True, st_model_name=None, body_calibration=None, use_silhouette_refinement=True, use_silhouette_dark_fallback=True, st_model="auto", zero_lag_stabilizer=False, async_vitpose=True)` | Multi-vendor GPU/iGPU 20-joint 3D pose & severe-occlusion tracker (**`5.35 ms / 186.8 Hz`** E2E on RX 6800S with `async_vitpose=True` + `3.57×` faster CPU ingest; `95.9+ Hz` on Ryzen 680M `gpu="igpu"`): defaults to 16-ch `KinectST-OccNet v8` + `OneEuroAniso` (bit-exact `v3.7.0` parity); opt-in **`st_model="v11"`** selects 32-ch `KinectBioHybrid-OOF v11` (5th `contact_out` head, `-47.7%` OOF MPJPE, `78.8%` swap & `91.2%` Necker recovery), **`st_model="v10"`** selects 25-ch `v10.3`, and **`zero_lag_stabilizer=True`** enables neural-velocity feedforward stabilization. |
| `tracker.set_body_calibration` | `(profile: BodyCalibrationProfile \| str \| Path \| None) -> bool` | Live hot-loads (or clears with `None`) a personalized 360° `BodyCalibrationProfile` or `body_calibration.json` path without restarting GPU engines; updates per-joint clothing-envelope surface-to-core radii and seeds 19 bone lengths strictly when `calibration_quality >= 0.80` (atomically rejects corrupt/NaN profiles). |
| `tracker.step` | `(packet: FramePacket, camera=None) -> Skeleton3DFrame` | Processes a `KinectCamera` packet (and optionally drives auto Near Mode on `camera`). |
| `tracker.process_rgbd` | `(rgb_bgr: ndarray, depth_m: ndarray \| None = None, timestamp=None, dcol=0) -> Skeleton3DFrame` | Generic entry point for **any** RGB-D camera (RealSense, Orbbec, Azure Kinect) or RGB webcam (`depth_m=None`). |
| `tracker.predict` | `(timestamp=None) -> Skeleton3DFrame` | Zero-GPU 120 Hz critically-damped Kalman predictive rollout at arbitrary render timestamps (`0.03–0.04 ms`). |

---

### 360° Depth-Silhouette Calibration, Volumetric Refinement & 0-Lux Fallback (`kononect.silhouette_skeleton`)

Pure-NumPy/OpenCV module with optional `@njit` acceleration (`0.0001 mm` exact parity between `@njit` and pure-Python fallback, `STUDIO_LIGHTWEIGHT_PURITY_OK` — zero `onnxruntime`/`torch`/`numba`/`scipy`/`PIL` dependencies):

| Symbol | Signature / Fields | Description |
|---|---|---|
| `BodyCalibrationProfile` | `.height_m`, `.floor_y`, `.floor_plane`, `.bone_lengths_m`, `.joint_surface_radius_m`, `.joint_side_radius_m`, `.height_slices_radius_xy`, `.clothing_bulk_index`, `.sectors_covered`, `.frames_used`, `.calibration_quality`, `.save(path)`, `.load(path)` | Personalized 360° body & clothing-envelope calibration profile (24-slice volumetric hull, 17 front/back & lateral surface-to-core radii, 19 quality-gated bone lengths, floor plane) with exact JSON persistence. |
| `TurnaroundBodyCalibrator` | `(intrinsics=None, *, min_sectors_ready=10, min_frames_per_sector=2, subject_id="default", target_turn_direction="right", background_depth_m=None, use_motion_lock=True)` -> `.update(depth_m, joints_3d_hint=None, ...)` / `.finalize()` | 12-sector (`30°` bins) turnaround body calibrator producing live `TurnaroundProgress` (`progress_pct`, `sectors_covered`, `ready_to_finalize`, `guidance`) using optional 3D hints or 100% pure depth elliptical-cylinder phase geometry. |
| `DepthBackgroundModel` | `(decay=0.94)` -> `.update(depth_m) -> (bg_max_half, motion_half)`, `.reset()`, `.bg_max_half`, `.depth_span_half`, `.frame_count` | Lightweight temporal static-room background, depth-span & motion tracker suppressing static room furniture during turnaround scanning and dark-room tracking. |
| `estimate_skeleton_from_depth_silhouette` | `(depth_m, person_mask=None, profile=None, *, intrinsics=None, background_depth_m=None, prior_center_3d=None, ...) -> SilhouetteSkeletonEstimate` | Standalone zero-RGB 20-joint depth-silhouette skeleton extractor (`0.625 ms` p50 masked / `1.64–1.90 ms` auto-seg) used automatically by `BodyTracker` for `0-lux` pitch-dark fallback. |
| `refine_joints_with_silhouette_volume` | `(joints_3d, confidence, depth_m, *, person_mask=None, profile=None, intrinsics=None, states=None, max_correction_m=0.28, enable_free_space_carve=True, enable_depth_core=True, yaw_rad=None) -> (ndarray, SilhouetteRefinementReport)` | C1-smooth volumetric depth-core slab anchoring + safe 3D free-space carving (`0.227 ms` p50 masked), strictly skipping foreground occluders, black-clothing IR voids (`depth == 0`), and floor-contact ankles (`0.00 cm` false shift). |
| `warmup_silhouette_jit` | `() -> float` | Pre-warms optional Numba `@njit` silhouette kernels during `BodyTracker` initialization (returning elapsed warmup time in `ms`) so live frames incur zero JIT stalls. |

---

### SOTA Open-Source Limb IK Fallback (`kononect.ik_solver`) & Synthetic VR-HMD Overlay (`kononect.vr_augment`)

Zero-heavy-dependency modules (`numpy` + optional `@njit` / `opencv`) safe for both full GPU tracking and lightweight desktop builds:

| Symbol | Signature / Methods | Description |
|---|---|---|
| `solve_2bone_swivel_ik` | `(root, target, l1, l2, pole_hint, min_flex_rad, max_flex_rad) -> (mid, end)` | Closed-form Kallmann (2008) / VRIK-style Law-of-Cosines swivel-angle 2-bone IK for occluded knees (`0–150°` forward hinge) and elbows (`0–152°`). |
| `solve_constrained_fabrik` | `(joints, lengths, target, pole_hint, ...) -> ndarray` | Aristidou & Lasenby (2011) FABRIK with 3D swing cones, 1-DOF hinge planes, and `floor_y` grounding. |
| `solve_dls_limb_ik` | `(root, mid, end, target, l1, l2, ...) -> (mid_new, end_new)` | Wampler (1986) / Buss (2004) damped least-squares Jacobian IK with null-space rest-posture regularization. |
| `resolve_bilateral_capsule_collisions` | `(l_hip, l_knee, l_ankle, r_hip, r_knee, r_ankle, ...) -> tuple` | Z-only anti-interpenetration capsule solver separating crossed baggy thighs/shins while preserving bone lengths. |
| `apply_sota_limb_ik_fallback` | `(pos, states, conf, bone_lengths, torso_fwd, ...) -> LimbIKReport` | Full-body strictly `OCCLUDED`-only IK fallback (zero `RAY_SOLVED` corruption) invoked automatically by `BodyTracker` (`use_ik_fallback=True`). |
| `overlay_vr_headset_rgbd` | `(rgb_bgr, depth_m, kpts_2d, kpts_conf, *, kpts_3d=None, style="random", include_controllers=True, ...) -> (rgb_vr, dep_vr, meta)` | Renders physically grounded synthetic VR HMD (`quest3`, `index`, `beyond`, `vive_pro`) + straps + hand controllers into RGB-D frames, including glossy black 830 nm IR-absorption voids. |
| `augment_dataset_bundle_with_vr_hmd` | `(input_zip, output_zip, *, style="random", include_controllers=True, seed=42, max_frames=None) -> Path` | Offline training-data pipeline converting recorded `.zip` clips into VR-HMD-augmented RGB-D training bundles (`python -m kononect.vr_augment`). |

---

### CUDA/ROCm-SDK-Less E2E Compute Engine (`kononect.chrono_e2e`)

Zero-SDK end-to-end GPU compute engine built purely on optional **`phystools/ChronoEngine v0.1.2+`** (`pip install -e ".[chrono]"`) — **ZERO** `nvrtc`, `hiprtc`, `clang++`, `nvcc`, `torch`, `onnxruntime`, or `DirectML`:

| Symbol | Signature / Description |
|---|---|
| `ChronoZeroSdkRuntime` | Unified zero-SDK runtime compiling portable PTX 8.0 kernels via ChronoEngine's O(N) `translate_ptx_to_rdna2_hsaco()` on AMD RDNA2 (`gfx1030/1032/1035/1036`, `0 B` spills) or loading PTX directly via `nvcuda.dll`/`libcuda.so.1` on NVIDIA, with `cuGraphLaunch` capture. |
| `ChronoZeroSdkTemporalBlock` | 10-stage single-`cuGraphLaunch` $O(T)$ temporal block chaining `2×` PTX LDS-GEMMs + `5×` `ChronoMLOps` (`dwconv1d_ln`, `residual_layernorm`, `bias_act`, `linear_scan`, `attention_pool`) + `4-op` `ChronoVM` on one `ZeroSdkArena` (**`0.387 ms`** RX 6800S / **`0.502 ms`** Radeon 680M, `max_err=1.19e-6`). |
| `ZeroSdkArena` / `ArenaTensor` | Contiguous 256-byte-aligned single-allocation VRAM arena eliminating per-tensor allocations during graph replay. |
| `emit_ptx_gemm_lds_f32` / `emit_ptx_gemm16_lds_f32` | Portable PTX 8.0 bank-conflict-free LDS-tiled GEMM emitters (`40 VGPR` `32×32` & `32 VGPR` `16×16`, `0 B` spills). |
| `emit_ptx_rgb_affine_norm_chw_f32` / `emit_ptx_heatmap_dark_peak_f32` | Portable PTX 8.0 bilinear RGB affine+ImageNet normalizer (`0.118 ms`, `0.000e+00` err) and heatmap DARK sub-pixel peak extractor (`0.096–0.105 ms`, `0.000e+00` err). |
| `compile_and_audit_kononect_ptx_suite` | Compiles and statically spill-audits all `16/16` PTX→RDNA2 `.hsaco` binaries (`0 B` spills) + `51/51` prebuilt ChronoEngine kernels. |
| `CHRONO_ENGINE_V013_GAP_AUDIT` | Structured 11-item upstream proposal manifest (`G1–G11`) for `phystools/ChronoEngine v0.1.3`. |

---

### Chrono GPU Training Engine (`kononect.chrono_trainer`)

100% lazy-imported dual-backend trainer for Multi-Modal 16-ch `KinectST-OccNet v8` (`782,154` params, 28 regimes, 26 corruption modes, 8 physics losses) — safe under `STUDIO_LIGHTWEIGHT_PURITY_OK`:

| Symbol | Signature / Description |
|---|---|
| `ChronoTrainConfig` | Dataclass configuring device (`auto`, `chrono_hip`, `cuda`, `rocm`, `mps`, `cpu`), engine (`auto`, `cudagraph`, `compile_graph`, `chrono_hip`, `eager`), AMP, `n_syn`, `batch_size`, `epochs`, `warm_start_path`, `real_bank_path`, and ONNX opset-17 export/verification. |
| `ChronoNativeHIPTrainer` | **Zero-PyTorch** native `amdhip64` + `hiprtc` local AMD GPU trainer capturing the full step (on-GPU 28-regime gen + 26-mode corruption + `v_dot2c` TC forward/backward + 8 physics losses + fused AdamW + EMA) into a static `hipGraph` (`28.6–30.0 ms/step`, `4,267–4,470 seqs/s`, `25.74 s` warm-start on RX 6800S) with direct zero-PyTorch ONNX opset-17 export. |
| `ChronoSTOccNetTrainer` | Unified trainer entry point dispatching to `ChronoNativeHIPTrainer` (`chrono_hip`) or the PyTorch full-step static `CUDAGraph` / `torch.compile` backend for NVIDIA (Blackwell G4 / H100 / A100 / L4 / T4), Linux ROCm, Apple MPS, and CPU. |
| `probe_training_device` | `(preferred="auto", device_id=0) -> ChronoDeviceProfile` — detects native `chrono_hip` / CUDA / ROCm / MPS / CPU and VRAM capacity. |
| `benchmark_chrono_vs_baseline` | `(device_pref="auto", device_id=0, batch_size=None, steps=40, warmup=8, ...) -> dict` — head-to-head step-time benchmark comparing baseline eager vs. Chrono full-step graph capture. |
| `gradcheck_chrono_hip` | `(device_id=0, batch_size=4, quiet=False) -> dict` — finite-difference analytical gradcheck across all 20 layers and 8 physics losses on native `chrono_hip`. |
| `export_state_dict_to_onnx_opset17` | Zero-PyTorch ONNX opset-17 protobuf exporter verified bit-compatible with ONNX Runtime and `ChronoSTOccNetV5HIP`. |

```powershell
# CLI: scripts/train_st_occnet_chrono.py
python scripts/train_st_occnet_chrono.py --probe
python scripts/train_st_occnet_chrono.py --bench --device chrono_hip
python scripts/train_st_occnet_chrono.py --smoke --device chrono_hip --verify-chrono-hip
python scripts/train_st_occnet_chrono.py --warm-start models/kinect_st_occnet_v7.onnx --real-bank kinect_3d_train_bank_v8.npz
```

---

### Real-Time Output Sinks (`kononect.sinks`) & Stock SDK Compat (`kononect.compat`)

- **`kononect.AmethystBridge(shm_name="Local\\Kinect1473AmethystV1")`** — Lock-free **`112.7 µs`** p50 (`135.4 µs` mean) 120.0 Hz Windows Shared Memory publisher for [`phystools/kononectplugin`](https://github.com/phystools/kononectplugin).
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
| **`kononect-track`** | Single-Kinect 120 Hz 3D tracker, viewer, or headless Amethyst daemon | `--amethyst`, `--quality auto\|balanced\|mocap\|eco`, `--hw-profile extreme\|worldrecord\|max\|ultra\|roi120\|turbo260\|turbo300\|safe`, `--dynamic-roi`, `--gpu auto\|igpu\|chrono_cuda\|chrono_rocm`, `--multi-skeleton` |
| **`kononect-multikonnect`** | **Multikonnect v4.0** heterogeneous multi-Kinect + PS3 Eye 120 Hz tracker (O(1) `@njit` `12/16/22/25/32-ch` ring + 5th `contact_out` + depth-assisted async seg) | `--list`, `--cam kinect:0:rgbd:ultra`, `--cam ps3eye:0:640x480@50`, `--calibration multikonnect_rig.json`, `--viewer`, `--amethyst`, `--no-auto-recalibrate`, `--osc host:port`, `--udp host:port` |
| **`kononect-calibrate`** | Multi-camera interactive visual calibration (`multikonnect_rig.json`) | `--list`, `--cam ...`, `--mode person\|wand\|checkerboard`, `--samples 180`, `--out multikonnect_rig.json` |
| **`kononect-studio`** | Windows 11 Fluent UI `60 Hz` zero-copy SHM (`shm_proto=2`) + `BGR888` SDK previewer, `360° Calibrate` wizard & Model `1414` `ultra_near` (`0.28 m` auto `z_min`) | `--connect`, `--open <clip.zip>`, `--body-calibration <body_calibration.json>` *(worker)*, `--list`, `--smoke-test` |
| **`kononect-record`** | True headless **`120.0 Hz`** dataset recorder, live previewer, `.zip` player & Fluent UI | `--fps 120`, `--duration 60`, `--privacy blur-face\|none\|depth-and-pose`, **`--blur-mode during\|after`**, **`--preview-fps 0\|6`**, **`--preview-rec`**, `--no-gui`, `--gui`, `--guided`, `--preview`, `--play <clip.zip>`, `--verify <clip.zip>`, `--list` |
| **`download_models.py`** | One-click SHA-256 verified ONNX model downloader (v4.0 `v16.2` + `Foot6DoF v3` + `PromptDA-Nano` + `v12` Feet-26, opt-in `v17` / `v11` / `v10.3`) | `--preset balanced\|mocap\|v4_core\|v17\|all\|st_occnet_v10\|st_occnet_v11`, **`--v17`**, **`--v11`**, **`--v10`**, **`--all`**, `--models-dir models`, `--force` |
| **`scripts/capture_stock_sdk18_compare.py`** | Synchronized real Microsoft Kinect SDK v1.8 (`Kinect10.dll`) RGB + 16-bit Depth + `NuiSkeleton` capture tool *(Windows + stock `KinectSensor` driver)* | `--duration 45`, `--out <dir>`, `--privacy blur-face\|none`, `--blur-mode after\|during`, `--seated`, `--near`, `--no-smooth`, `--preview`, `--self-test` |
| **`kononect-bench`** | Live GPU/iGPU silicon & codec roofline benchmark | `--gpu auto\|igpu\|chrono_cuda`, `--iters 80`, `--live-kinect`, `--profile extreme` |
| **`kononect-flash`** | Brick-proof Bank B `bulk_3072_v3` flasher (`1414` + `1473`) & stock rollback | `--install`, `--restore <backup.bin>`, `--device-index 0` |
| **`kononect-grab`** | 100% read-only Universal Firmware Grabber (`1517`/other FW) | `--check-only`, `--model-label 1517`, `--device-index 0`, `--out-dir firmware_dumps` |
