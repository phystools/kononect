---
title: "Architecture Audit & Optimization"
description: "Full-system engineering audit across USB 2.0 Bulk DMA, Numba nogil codecs, multi-vendor GPU runtimes, occlusion disambiguation, and 120 Hz lock-free SHM."
---

**Scope:** Primary-source end-to-end engineering audit of **Kononect v2.0** (`phystools-kononect`) spanning the `PS1080A6` Bank B `bulk_3072_v3` USB firmware, Numba `nogil` hardware codecs (`Bayer8Z` & `Depth16Z`), auto-detected multi-vendor GPU inference engine (`TensorRT` / `CUDA Graphs` / `Chrono-ROCm Wave32 HIP Graphs` / `DirectML` / `OpenVINO` / `CoreML` / `CPU`), 3D stereo + severe-occlusion disambiguation (`DARK-Pose` + Top-3 Hungarian + `KinectST-OccNet v7`), and 120.0 Hz lock-free output sinks (`AmethystBridge`, `OSCSkeletonSink`, `UDPSkeletonSink`).

---

## 1. End-to-End Pipeline Inventory

```mermaid
flowchart LR
    A["PS1080A6 @ 588-600 MHz<br/>bulk_3072_v3 USB 2.0 BULK"] --> B["Off-USB Decode Thread<br/>Bayer8Z (1.07ms) + Depth16Z (2.31ms)<br/>4-Slot Zero-Alloc Ping-Pong Ring"]
    B --> C["Auto-Detected GPU Runtime<br/>Chrono-ROCm HIP Graph / TRT / CUDA<br/>DML / OpenVINO / CoreML (3.5-8.0ms)"]
    B --> D["Heterogeneous Idle iGPU Thread<br/>YOLO11n/s-Seg (2.2-5.2 Hz)<br/>0% dGPU Contention"]
    C --> E["DARK-Pose + Two-Stage Top-3 Hungarian<br/>+ 3D Collision Rejection"]
    D --> E
    E --> F["Stereo RGB-D Fusion + 48-Frame<br/>KinectST-OccNet v7 (Smart-Gated)"]
    F --> G["Anisotropic OneEuroAniso<br/>+ 120.0 Hz Critically-Damped KF"]
    G --> H["Amethyst SHM (<40us) | VRChat OSC | UDP | SDK"]
    F -. "17ms Hot-Switch (480<->200)" .-> A
```

### 1.1 Subsystem Module Audit

| Subsystem | Module(s) | Key Invariants & Optimizations |
|---|---|---|
| **USB 2.0 Bulk & Silicon Driver** | `kinect_turbo_capture.py`, `kononect/camera.py`, `bench_stream.py`, `overclock_ir_bench.py` | `16 × 60 KB` posted URBs/EP, immediate URB resubmission before parsing, `4`-slot pre-allocated ping-pong rings (eliminating `~130 MB/s` NumPy GC churn), safe `±1` PLL ramp w/ `240 MHz` restore in `finally:` |
| **Hardware Lossless Codecs** | `decode_bayer8z`, `decode_depth16z_lut` | Bit-exact `@njit(nogil=True, cache=True)` nibble decoders (`1.07 ms` Bayer8Z UYVY-3ch, `2.31 ms` fused Depth16Z + X-flip + meter LUT), verified by `tests/test_sdk_and_codecs.py` |
| **Multi-Vendor GPU Auto-Tuner** | `gpu_autotune.py`, `kononect/gpu_runtime.py` | Zero-dependency live probing via `nvcuda`, `amdhip64`, Windows `dxgi.dll`, macOS `sysctl`, and ORT providers; zero-copy `OrtIoBinding` for CUDA/TRT/ROCm; automatic secondary iGPU discovery |
| **Chrono-ROCm Native HIP Graph** | `kinect_chrono_gpu.py` | Dynamic `amdhip64` + `hiprtc` lookup (including `sys.base_prefix` for virtualenvs, zero hardcoded paths), per-arch `.hsaco` cache, `v_dot2c_f32_f16` GEMMs, Wave32 Flash-SDPA, fused affine crop & DARK-Pose top-3 peaks (`816 B` readback), single-launch `hipGraphExec`, `yield` WDDM watchdog |
| **2D Pose & Semantic Occluders** | `pose_estimator_dml.py` | Thread-local cached stereo alignment (`align_depth_to_rgb_120x160`, `< 0.04 ms`), online static room background subtraction, dilated foreground furniture memory, peeking-limb recovery |
| **3D Occlusion & Micro-Movement Tracker** | `occlusion_tracker_3d.py`, `kononect/tracker.py` | Two-stage Top-3 × Top-3 Hungarian across all 6 bilateral pairs + metric 3D collision rejection, 48-frame `KinectST-OccNet v7` (smart-gated `0.00 ms` when fully visible), regional anisotropic `OneEuroAniso` (`0.37 mm` quiet jitter), rigid bone constraints |
| **Real-Time Sinks & SDK** | `kononect/sinks.py`, `amethyst_bridge.py`, `kinect_120hz_tracker.py` | Lock-free seqlock Windows SHM (`Local\Kinect1473AmethystV1`, `< 40 µs`), pure-Python OSC 1.0 VRChat sink, compact JSON UDP, `timeBeginPeriod(1)` exact `8.33 ms` tick |
| **Brick-Proof Firmware Tooling** | `firmware/kononect_flasher.py`, `firmware/grab_kinect_firmware.py` | Mandatory 1 MiB backup before write, deterministic 69-word Bank B patch (`0xC155 → 0x34A6`), untouched Factory Bank A (`0x010000`), 100% read-only redacted grabber for unsupported models |

---

## 2. Eliminated Bottlenecks & Roofline Wins

1. **USB 2.0 Isochronous Ceiling (`60 Hz → 129.2 Hz` Full-VGA / `325.5 Hz` ROI):** Eliminated periodic microframe scheduling limits (`bulk_3072_v3`), cut wire traffic `-54%` with dual hardware `Bayer8Z + Depth16Z`, decoupled `IR_DIV=7` to unlock `588–600 MHz` PLL, and added `17 ms` live dynamic Depth ROI.
2. **DirectML Dispatch & Kernel Launch Overhead (`28.03 ms → 3.50 ms`, `8.01×`):** Replaced 100+ per-layer DirectML CPU/GPU synchronizations on AMD RDNA2 with one single `hipGraphLaunch`, load-time MoE expert-0 folding, fused VRAM affine cropping, and an `816 B` GPU-decoded peak readback.
3. **Host Spin-Wait CPU Bloat (`13.42% → 3.30–4.94%` CPU, `-63%` to `-75%`):** Eliminated OpenCV 16-thread active spin barriers (`cv2.setNumThreads(1)`), ONNX Runtime spin-wait (`allow_spinning=0`), HIP busy-spin (`--gpu-sync yield`), and empty-room segmentation churn via adaptive motion-wake (`15 Hz` standby / `30 Hz` idle / `71 Hz` Frame-1 wake).
4. **Severe-Occlusion Cross-Joint Theft (`-98.7%` L/R Collapses, `-90.5%` Z-Spikes):** Replaced independent argmax peak picking with global Top-3 × Top-3 Hungarian assignment with non-adjacent joint exclusion, camera-invariant metric 3D collision rejection, and 22-mode cross-joint-theft curriculum training on `KinectST-OccNet v7`.

---

## 3. Verification & Hygiene Checklist (Passed for v2.0.0)

- [x] **Unit & Codec Parity (`tests/test_sdk_and_codecs.py`):** 5/5 tests pass (live GPU auto-detect, bit-exact UYVY-3ch `Bayer8Z` roundtrip, bit-exact `Depth16Z` decode, safety invariants across all 8 hardware profiles, OSC 1.0 packet encoding).
- [x] **Live Silicon Verification:** `129.21 Hz` (`worldrecord`, `600 MHz`), `126.93 Hz` (`extreme`, `588 MHz`, visually verified `hud_live_normal.png` & `hud_live_rgbd_align.png`), `121.40 Hz` literal zero-loss (`max`), and `17.2 ms` live hot-switchable Dynamic Depth ROI (`480 → 360 → 280 → 200 → 480`, `85.3–89.9%` valid).
- [x] **Zero Personal Paths / Zero Copyrighted Firmware:** Audited across all tracked files in `phystools/kononect`.
