```text
 _______________________
|  _  __ ___  _  _  ___ |
| | |/ // _ \| \| |/ _ \|   K O N O N E C T   v 4 . 1   +   M U L T I K O N N E C T
| | ' <| (_) | .` | (_) |   129 Hz Kinect 1414/1473 · 26-Joint OmniBody v20.3 · 6-DoF Feet
| |_|\_\\___/|_|\_|\___/|   Zero-Copy GPU ChronoBLAS/MLOps · Native Rust Core · Lean 4 21/21
|_______________________|   HIP/CUDA Graphs · Dual-GPU iGPU Offload · TRT · DML · OpenVINO
```

# Kononect + Multikonnect v4.1

**Hardware-Roofline Modded Xbox 360 Kinect `1414` & `1473` Capture (`129.2 Hz` Full-VGA / `325.5 Hz` ROI), Zero-Copy GPU-Resident `ChronoLogic` / `ChronoBLAS` / `ChronoMLOps` + Native Rust `26-Joint` OmniBody `v20.3` + `6-DoF` Foot & `0-Lux` Tracking, Lean 4 Formally Verified Invariants (`21/21` Theorems), & Multi-Vendor GPU/iGPU SDK**

[![Docs: Starlight](https://img.shields.io/badge/Docs-phystools.github.io%2Fkononect-4f46e5.svg)](https://phystools.github.io/kononect/)
[![Release: v4.3.1](https://img.shields.io/badge/Release-v4.3.1-6366f1.svg)](https://github.com/phystools/kononect/releases)
[![Kononect Studio & Avalonia Installer](https://img.shields.io/badge/Desktop%20Suite-Installer%20%7C%20Studio%20%7C%20Recorder-2ea043.svg)](docs/KONONECT_STUDIO.md)
[![Multikonnect: Multi-Kinect + PS3 Eye + Webcams](https://img.shields.io/badge/Multikonnect-RGB--D%20%7C%20Depth%20%7C%20PS3%20Eye%20%7C%20Webcam-ec4899.svg)](docs/MULTIKONNECT_GUIDE.md)
[![Hardware: Kinect 1414 + 1473](https://img.shields.io/badge/Kinect%201414%20%2B%201473-129.2%20Hz%20Full--VGA%20%7C%20325.5%20Hz%20ROI-0ea5e9.svg)](#kinect-1473-hardware-silicon-profiles)
[![Amethyst Plugin: kononectplugin](https://img.shields.io/badge/Amethyst%20VR-phystools%2Fkononectplugin-8b5cf6.svg)](https://github.com/phystools/kononectplugin)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)

**Kononect** is a generalizable Python SDK, brick-proof firmware mod, and multi-vendor GPU/iGPU 3D full-body tracking runtime engineered from first principles around silicon hardware rooflines — in the same systems-engineering tradition as [**`phystools/Chrono`**](https://github.com/phystools/Chrono). It supports **both Xbox 360 Kinect Model `1414` (`PS1080` + `MT9M112`) and Model `1473` (`PS1080A6` + `MT9M114`)** via Zero-Wait USB 2.0 BULK (`bulk_3072_v3`), decoupled `588–600 MHz` PLL clocking, bit-exact dual hardware lossless compression (`Bayer8Z` + `Depth16Z`), and live `17 ms` dynamic hardware ROI — and with **Multikonnect v3.5**, fuses arbitrary mixtures of **`RGB-D`**, **`Depth-Only`**, and **`RGB-Only`** cameras (including native WinUSB **PlayStation 3 Eyes up to `187.4 FPS`**!) across **NVIDIA TensorRT / Chrono-CUDA Graphs**, **AMD Chrono-ROCm Wave32 HIP Graphs (dGPU + first-class Ryzen iGPU)**, **Windows DirectML**, **Intel OpenVINO**, **Apple CoreML**, and **zero-spin CPU SIMD**.

> **Headline Verified Results (v4.1.1 — Chrono-First Native NVIDIA CUDA & AMD ROCm Kernels, ~200 ms -> 15–39 ms External Latency Fix, Persistent Telemetry Logs, Kinect 4-Mic Retention, & 126.9 Hz Live Sensor Fusion):**
> - **NEW in v4.3.1 — Kinect and PS3 Eye on Linux:** Kononect takes the cameras from the webcam drivers of the system, which made them fail as "already in use". See the [release notes](docs/RELEASE_NOTES_v4.3.1.md).
> - **NEW in v4.3.0 — One Body Model for All Cameras, Hidden Joints, Self-Reconnecting Kinects & Amethyst Without Studio:** 3.7 cm mean error on 30 s of real dancing (2 Kinects + 2 PS3 Eyes), about 80 ms from exposure to the screen, more than 1000 poses per second for other programs. See the [release notes](docs/RELEASE_NOTES_v4.3.0.md).
> - **NEW in v4.1.1 — Chrono-First Native Kernels for BOTH NVIDIA & AMD (`Chrono-CUDA` + `Chrono-ROCm` Default #1; DirectML Strictly Last Resort):** Both NVIDIA (`sm_61..sm_120+`, Pascal GTX 10-series through Blackwell via `ChronoLogicEngine v0.2.1` PTX 8.7 `r570+` and auto-installing lightweight `nvidia-cuda-nvrtc-cu12` so zero CUDA Toolkit setup is needed; any unavailable neural engine cleanly falls back to ONNX Runtime) and AMD (`gfx103x..gfx120x` dGPU + Ryzen APU iGPU) now default #1 to single-launch native Chrono GPU Graphs (`ChronoCUDAGraph` / `ChronoHIPGraph`), never touching DirectML on the primary GPU unless strictly necessary.
> - **NEW in v4.1.1 — Eliminated External `~200 ms` DirectML Fallback Latency (`5.2×` ViTPose-Small, `18.6×` ST-OccNet v12, Universal Async `FastCpuDepthFrontend240`) + Persistent Telemetry Logs:** Fixed all 6 causes of external DirectML lag (static D3D12 free-dim fusion `28.98 → 5.59 ms` ViTPose-Small & `26.83 → 1.44 ms` ST-OccNet v12, universal non-blocking async `FastCpuDepthFrontend240`, low-thread async `CPU-Seg` on single-GPU desktops, side-effect-free GPU probing) cutting active E2E latency from `~180–240 ms` down to **`15.4 ms` (`Chrono-ROCm`) / `32.3 ms` (DirectML fallback) / `39.8 ms` (stock Kinect 1414 30 FPS)**, with auto-rotating `%LOCALAPPDATA%\Kononect\logs\amethyst_tracker.log` & `studio_worker.log` diagnostics!
> - **NEW in v4.1.0 — Live Hardware-Roofline Speed (`126.87 Hz` Sensor Fusion / `129.17 Hz` Output on RX 6800S dGPU; `51.57 Hz` Fusion / `128.95 Hz` Output on 12-CU Radeon 680M iGPU Baseline):** Decoupled async `v20.3 + Foot6DoF-v3 + ChronoGpuDepthFrontend` refiner + event-driven capture wakeup (`wait_for_frame`) + `0.06 ms` nogil Kalman+Rust-FK depth rollout sustain **`126.87 Hz` live Sensor Fusion (`99.6%` of `127.34 Hz` physical Kinect v1 capture, `274` AsyncDepth packets, `3.5 mm` bone rigidity)** — **`22.3×`** vs initial v4.1 prototype (`5.68 Hz`) and **`11.9×`** on Radeon 680M iGPU (`4.33 → 51.57 Hz` via `cu_ctx_create` multi-device fix)!
> - **NEW in v4.1.0 — Native Kinect Microphone Retention (`kononect/audio_mic.py`, `kononect-mic`):** Retains the Kinect's 4-microphone array (`Microphone Array (Kinect USB Audio)` via built-in OS `usbaudio.sys` / ALSA / CoreAudio) simultaneously with **`129 Hz` BULK tracking** (`0` lost depth frames, `~0.25 MB/s` audio bandwidth) and **front LED/accelerometer control (`PID_02BB&MI_00`)** — automatically booting `PID_02AD/02BE -> PID_02BB/02C3` in volatile RAM (`~46 ms`, zero flash writes) using any local `UAC.bin`/`audios.bin` or on-demand official Microsoft update extraction (`kononect-mic --fetch --boot`, zero proprietary binaries bundled).
> - **NEW in v4.1.0 — Precompile-Before-Launch & Clear User Notices (`kononect/precompile.py`, `kinect_120hz_tracker.py --precompile-only`, Studio InfoBar, `install.ps1`/`install.sh`):** Precompiles all Numba `@njit` disk caches, native Rust core, and Chrono GPU graphs BEFORE tracking launches (emitting explicit precompiling + launching notices, `4.83 s` warm start) so live tracking incurs zero runtime compile stalls!
> - **NEW in v4.1.0 — 100% GPU-Resident Zero-Copy `ChronoLogic` + `ChronoBLAS` + `ChronoMLOps` Pose Engines (`kononect/chrono_gpu_pose.py`, `kononect/chrono_omnibody_gpu.py`):** `ChronoGpuDepthFrontend` (`0.241 ms` GPU graph, `4,154 Hz`, `0.000 mm` valid-pixel distortion) + shape-tuned `ChronoBLAS` `Kononect-v20.3` (`6.12 ms` lit / `5.23 ms` 0-lux, **`0.042 mm`** hybrid parity!) + `Foot6DoF-ROI v3` (`1.04 ms` FP16 hybrid `split_k=4`, `960 Hz`, `0 B` H2D frame copy via shared `1.15 MB` pinned VRAM slab) — **`7.3×`** vs CPU and **`2.2×`** vs DirectML!
> - **NEW in v4.1.0 — 13-Kernel Native Rust Kinematics & Cloud Core (`rust_core/`, `kononect/native/kononect_core_rs.dll`, zero external crates, automatic Python fallback):** Accelerates `compute_all_joint_orientations_6dof` **`49.4×`** (`752 → 15.2 µs`), `KinematicOneEuroFK.step` **`24.2×`** (`526.5 → 21.8 µs`), `rs_estimate_gv_root_env_240` **`19.4×`** (`1.59 → 0.082 ms`), `rs_build_prompt26_240` **`16.0×`** (`1.17 → 0.073 ms`), `rs_unproject_fg_cloud` **`15.2×`** (`1.20 → 0.079 ms`), and `foot_cloud_pca_240` **`5.8×`** (`320.9 → 54.9 µs`)!
> - **NEW in v4.1.0 — Height & Floor-Anchored `Kononect-v20.3` OmniBody v3 + Crossed-Leg & Trench-Coat Dip Fixes:** Across `1,050` unseen real frames on live `ChronoBLAS(gfx1032)` + Rust: **`0-Lux` `flip = 0 / 1,050`** (`LegAcc 36.4/117.8`, floor sprawl `87.2 mm`, `0.00 mm` bone stretch); **Fused** `ch4` crossed legs **`10.9 px / 7.7 cm` (`0` flips)**, `ch2` trench-coat dips **`37.5/140.0` (`-38.5%` median jitter, `0` OOF folds)**, `ch5` floor sprawl **`86.0 mm` (`Ank2D 10.1 px`)**, `Foot3D 19.2°`, and **`14/14` synthetic extreme scenarios `100%` bio-valid (`0` airborne impossibles, sprawls `61.8–72.4 mm`)**!
> - **NEW in v4.1.0 — Heterogeneous Secondary-iGPU `ChronoDepthCompleter` (`PromptDA-Nano`) + Zero-Alloc Numba Pipeline:** Automatically offloads `PromptDA-Nano` onto the idle secondary iGPU (`Dml(dev1)`, `0%` dGPU HIP contention) with fused zero-alloc Numba packing/metric-lock/background-delta LUT (`239.6 / 166.2 ms → 30.9 ms`, **`5.4–7.8×`** faster) when standalone CPU/DML depth completion is used!
> - **NEW in v4.0.0 — Next-Gen `26-Joint` Depth-Primary Skeleton Engine (`Kononect-v16.2` Default + Opt-In `v17 GV-Point3D`, `Foot6DoF-ROI v3`, `PromptDA-Nano`, `GravityFloor` + `KinematicOneEuroFK`):** Trained on `303,703` axis-verified `AMASS` + `Motion-X++` + `H3WB` extreme mocap poses with SDK-style 15-part depth supervision, RANSAC tilted-floor gravity frames (`kononect/gravity_floor.py`), orthogonal ray-depth stabilization, and exact **`0.00 mm`** bone-stretch FK filtering — cutting real unseen p95 leg jitter **`-38%`** (`249.4 → 154.1 mm/f²`), slashing OOF leg folding **`13×`** (`80 → 6`, `0` impossible airborne poses), locking high kicks (`15.7–17.8 px`), trench-coat crane kicks (`27.4–27.6 px`, **`3.1×`** vs `v28b`), crossed legs (`10.9–13.8 px`, `0` flips), `0-lux` dark floor sprawls (`53.5–56.2 mm` median, `0` freezes), and 6-DoF ankle/foot tracking (`Toe2D 17.2–17.9 px`, `Ank2D 12.9–14.4 px`, `ch1 Foot<25° 96.4%`, `ch3 8.4° / 76.2%`)!
> - **NEW in v4.0.0 — AlphaProof-Style Lean 4 Formal Verification Gatekeeper (`proofs/lean4/gatekeeper.py`) & 8-Scenario Pose-Driven Synthetic Mocap E2E Bench (`scripts/bench_synthetic_mocap_e2e.py`):** **`21/21` machine-checked Lean 4 theorems (`0 sorry`, standard axioms only)** + SHA-256 pinned spec comparator + lockstep Python differential fuzzing proving `ValidReachablePoseGate`, `Foot6DoF` sole/ankle ROM invariants, and `SimpleDepthPose` bone conservation across `2,500` trials/spec!
> - **NEW in v4.0.0 — Critical Stability Fixes for Xbox 360 Kinect Model `1414` (Stock ISO) & Single-GPU NVIDIA/AMD DirectML (`0xC0000005`):**
>   - Fixed repeating `BufferError: Existing exports of data: object cannot be re-sized` in `kinect_turbo_capture.py` (`_decode_loop` / `_submit_frame_buf`) on Model `1414` uncompressed Stock ISO streams by explicitly releasing PEP-3118 `np.frombuffer` views before recycling bytearrays (+ defensive fallback).
>   - Eliminated Frame-2 native **`0xC0000005` Access Violations** on single-GPU DirectML setups (e.g., NVIDIA `sm_86` `Dml(sm_86)+DML0-Seg(11n)`) via process-wide per-device DirectML mutex (`get_dml_device_lock`), disabling redundant same-GPU async `YOLO11-Seg` threads, enforcing `enable_mem_pattern = False` + `ORT_SEQUENTIAL` across all ONNX sessions, and blocking AMD WDDM `HIP0`+`DML0` collisions.
>   - Eliminated `<frozen runpy>:128: RuntimeWarning: 'kononect.studio' found in sys.modules` via PEP 562 lazy Studio exports in `kononect/__init__.py` and added persistent `faulthandler` worker crash logging at `%LOCALAPPDATA%\Kononect\logs\studio_worker.log` (surfaced directly in Studio's error toast with hex exit codes).
> - **NEW in v4.0.0 — `ChronoLogic v4.3.0 / ChronoLogic Engine v0.2.0` + `ChronoBLAS` Migration (`kononect/chrono_e2e.py`):** First-class shared-stream `ChronoBLAS` GEMM (`5.3 µs` `26×176×88`), `fused_swiglu` (`3.8 µs`), and `persistent_mlp2` alongside zero-SDK **`0.387 ms` RX 6800S / `0.502 ms` 680M** graphs (`0 B` spills) and `186.8 Hz` E2E `BodyTracker`.
> - **Full Hardware & Multi-Camera Stack:** `129.21 Hz` Model `1414`+`1473` USB 2.0 BULK + fixed `1414` `ultra_near` + flashing yellow modified-state LED (`kononect/led.py`), `ST-OccNet v12` Feet-26/Ultra-34 + opt-in `v11` (`32-ch`) & `v10.3`, `60 Hz` zero-copy Studio (`shm_proto=2`), `120 Hz` Recorder, `0.374 ms` 12-cam Multikonnect solver, and physical-PCI-GPU `KononectInstaller v4.0.0`!

---

## Performance & Silicon Roofline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart1_silicon_roofline_dark.png">
  <img alt="Kononect v2.0 Xbox 360 Kinect 1473 Silicon Roofline & Dynamic ROI Progression" src="docs/figures/chart1_silicon_roofline.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart2_gpu_backends_and_overhead_dark.png">
  <img alt="Kononect v2.0 Chrono-ROCm HIP Graph vs DirectML & Live VR Overhead" src="docs/figures/chart2_gpu_backends_and_overhead.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart3_blind_occlusion_accuracy_dark.png">
  <img alt="Kononect v2.0 Severe Occlusion Disambiguation & Strict-Blind Accuracy" src="docs/figures/chart3_blind_occlusion_accuracy.png">
</picture>

---

## Multi-Vendor Modern GPU Architecture Matrix

Kononect's `kononect.detect_gpu_profile()` automatically probes live GPU silicon (via `nvcuda` / `amdhip64` / Windows `dxgi.dll` / macOS `sysctl` / ONNX Runtime providers) with **zero manual configuration**:

| GPU Silicon Family | Auto-Detected Backend | Execution & Memory Optimizations | Heterogeneous iGPU / Offload |
|---|---|---|---|
| **NVIDIA Pascal / Turing / Ampere / Ada / Hopper / Blackwell** (`sm_61..sm_120+`) | **`TensorRT`** → **`CUDA`** / **`Chrono-CUDA`** | Live `nvinfer` check, FP16/BF16 Tensor Cores (Turing+), per-arch TRT engine cache, persistent GPU IO-Binding, standalone `nvrtc` + `cuGraphLaunch` (`sm_60/61/75/80` PTX 8.7 via `ChronoLogicEngine v0.2.1` + `sm_120 -> compute_90` fallback); needs driver r570+ (PTX 8.7; r575+ for CUDA 12.9 NVRTC) | Auto-detects secondary Intel/AMD iGPU on laptops via DXGI (`0%` dGPU Seg contention) |
| **AMD RDNA2 / RDNA3 / RDNA4 dGPUs** (`gfx1030..gfx1201`) | **`Chrono-ROCm HIP Graph`** → `ROCm` → `DirectML` | Native Wave32 `v_dot2c_f32_f16` FP16 GEMMs (`128×64×32` / Split-K `FC2`), zero-barrier Wave32 LayerNorm, hybrid-K Flash-SDPA, fused crop & DARK-Pose (`816 B` readback), **single-launch `hipGraphExec`** (`3.34 ms` Small / `0.63 ms` 16-ch v8), **14/14 HIPRTC targets** | Auto-detects Ryzen 680M/780M/890M iGPU (`DML-1`) for `0%` dGPU `YOLO11-Seg` |
| **AMD Ryzen APU iGPUs** (`gfx1035` 680M / `gfx1103` 780M / `gfx1150` 890M / `gfx1151` Strix Halo) | **`Chrono-ROCm HIP Graph (`gpu="igpu"`)`** → `DirectML` | First-class native Wave32 HIP Graph execution on integrated GPUs (**`6.91–7.15 ms` / `140–145 Hz`**, **`4.80×`** vs DirectML, **`95.9 Hz`** full `BodyTracker`) with WDDM `yield` anti-stall sync | Runs full pose + 16-ch `ST-OccNet v8` on iGPU with async CPU `YOLO11-Seg` |
| **AMD CDNA2 / CDNA3 / CDNA4** (`gfx90a`, `gfx942`, `gfx950`) | `ROCm` / `MIGraphX` / `Chrono-ROCm` | IO-Binding zero-copy device buffers, TunableOp, FP16/BF16 MFMA acceleration | Same-device or CPU async offload |
| **Intel Arc (`Xe-HPG` / Battlemage `Xe2`) & Core Ultra iGPU/NPU** | **`OpenVINO`** → **`DirectML`** | Native `GPU_FP16` XMX matrix execution (`PERFORMANCE_HINT=LATENCY` + persistent `cache_dir`) or DirectML FP16 fallback | Auto-selects discrete Arc vs. integrated GPU |
| **Apple Silicon (`M1 – M6+`)** | **`CoreML`** | Unified zero-copy memory, `MLProgram` + `MLComputeUnits=ALL` + `FastPrediction` + `ModelCacheDirectory` | Unified-memory zero-copy shared pool |
| **Any x86-64 / ARM64 CPU** | **Zero-Spin CPU SIMD** | True physical-core thread capping (`get_physical_cpu_count`), `allow_spinning=0`, preserves `cv2.getNumThreads()` | Adaptive motion-wake & depth-ROI mode |

---

## Generalizable Python SDK Quickstart (`phystools-kononect`)

### One-Click Auto-Installer (All Dependencies + GPU Auto-Detection + v4.0 Models)
```bash
# Windows (auto-installs Python 3.12 + VC++ Redist if missing, .venv, GPU ORT, Studio UI, & v4.0 models):
install.bat
# Linux / macOS:
./install.sh
# Cross-platform Python CLI (anywhere Python 3.10-3.13 is already installed):
python install_deps.py --models balanced
# Useful flags: --gpu auto|cuda|directml|openvino|coreml|cpu  --headless  --dev  --train  --dry-run  --check
```

Or install manually with `pip`:

```bash
pip install -e .
# Plus your platform's ONNX Runtime backend (auto-detected at runtime):
#   Windows AMD/Intel/NVIDIA: pip install onnxruntime-directml
#   NVIDIA CUDA / TensorRT:   pip install onnxruntime-gpu
#   Intel Arc / Core Ultra:   pip install onnxruntime-openvino
#   macOS Apple Silicon:      pip install onnxruntime
```

### 1. Live Modded Kinect 1473 (`127–190 Hz` + Auto-Detected GPU)
```python
import kononect

gpu = kononect.detect_gpu_profile()
print(gpu.summary())  # e.g. CHRONO_ROCM | AMD Radeon RX 6800S (gfx1032) | wave=32 VRAM=8.0GB | TC=FP16 Graph=ON

with kononect.KinectCamera(profile="extreme", range_mode="near", dynamic_roi=True) as cam:
    with kononect.BodyTracker(quality="auto", gpu="auto") as tracker:
        osc = kononect.OSCSkeletonSink(port=9000)  # or AmethystBridge() / UDPSkeletonSink()
        for pkt in cam.stream():
            skel = tracker.step(pkt, camera=cam)
            if skel.active:
                osc.publish(skel)
```

### 2. Camera-Agnostic Tracking (RealSense, Orbbec, Azure Kinect, Webcam, or Video!)
```python
import kononect

with kononect.BodyTracker(quality="balanced", gpu="auto") as tracker:
    # Works with ANY RGB-D camera (or RGB-only webcam with depth_m=None)
    skel = tracker.process_rgbd(rgb_bgr, depth_m=depth_meters)
    print(skel.joints_3d.shape, skel.torso_z, skel.states[:5])
```

### 3. Multikonnect v3.0 — Multi-Kinect (`1414` + `1473`) & PlayStation 3 Eye (`RGB-D` + `Depth-Only` + `RGB-Only`)
```python
import kononect

nodes = [
    kononect.KinectNode("kinect0", device_index=0, modality="rgbd", profile="ultra"),
    kononect.PS3EyeNode("ps3eye0", device_index=0, width=320, height=240, fps=125),
    kononect.PS3EyeNode("ps3eye1", device_index=1, width=320, height=240, fps=125),
]
rig = kononect.MultikonnectRig(nodes, calibration="multikonnect_rig.json")

with rig, kononect.MultikonnectTracker(rig, quality="balanced", gpu="auto") as tracker:
    amethyst = kononect.AmethystBridge()
    while True:
        skel = tracker.step()  # Huber IRLS 360° occlusion-proof 3D skeleton!
        if skel.active:
            amethyst.publish(skel)
```

### 4. Built-In Hardware & GPU Roofline Benchmark CLI
```bash
kononect-bench --iters 80                # Benchmark auto-detected GPU + Bayer8Z codec
kononect-bench --live-kinect --profile extreme   # Include live Kinect silicon Hz test
kononect-multikonnect --list             # Discover all connected Kinects (1414/1473) & PS3 Eyes
```

---

## Kinect 1473 Hardware Silicon Profiles

| Profile (`--hw-profile`) | PLL (`cpu / ir / rgb`) | Hardware Codecs | Resolution (`RGB` / `Depth`) | Verified Hardware Rate | Best Use Case |
|---|---|---|---|---|---|
| **`worldrecord`** | `600 MHz` (`5 / 7 / 14`) | `Bayer8Z` + `Depth16Z` | `640×480` / `640×480` | **`72.5 + 56.7 = 129.2 Hz`** | Absolute full-VGA silicon ceiling (`2.50×` stock) |
| **`extreme`** *(default `--amethyst`)* | `588 MHz` (`5 / 7 / 14`) | `Bayer8Z` + `Depth16Z` | `640×480` / `640×480` | **`71.2 + 55.7 = 126.9 Hz`** | Peak `84.6%` IR validity + `71 FPS` full-VGA |
| **`max`** | `588 MHz` (`5 / 7 / 15`) | `Bayer8Z` + `Depth16Z` | `640×480` / `640×480` | **`66.3 + 55.1 = 121.4 Hz`** | Literal **`0`-drop** (`0` RGB, `0` Depth) full-VGA |
| **`ultra`** | `504 MHz` (`5 / 6 / 14`) | `Bayer8Z` + `Depth16Z` | `640×480` / `640×480` | **`60.9 + 56.0 = 116.9 Hz`** | Conservative `504 MHz` zero-loss daily driver |
| **`extreme --dynamic-roi`** | `588 MHz` (`5 / 7 / 14`) | `Bayer8Z` + `Depth16Z` | `640×480` / `640×[200..480]` | **`127 – 184+ Hz`** (`17 ms` switch) | Zero-blind-spot dynamic high-Hz seated/crouched/standing |
| **`roi120`** | `504 MHz` (`5 / 6 / 14`) | `Bayer8Z` + `Depth16Z` | `640×480` / `640×200` | **`60.9 + 122.7 = 183.6 Hz`** | Fixed ultra-high-Hz `120 FPS` 3D depth |
| **`turbo260`** | `504 MHz` (`5 / 6 / 14`) | `Bayer8` + `Depth16Z` | `640×180` / `640×160` | **`136.8 + 148.4 = 285.2 Hz`** | Full-width cropped research telemetry |
| **`turbo300`** | `504 MHz` (`5 / 6 / 13`) | `Bayer8` + `Depth16Z` | `320×180` / `640×160` | **`169.3 + 156.2 = 325.5 Hz`** | Maximum combined hardware sensor ceiling |

---

## One-Click Installation & Amethyst VR Setup (Windows 10 / 11)

1. Plug in your Xbox 360 Kinect (`Model 1473` supported natively; see [Unsupported Models](#have-an-unsupported-kinect-model-1414--1517--other-fw) below).
2. Bind **WinUSB** (or **libusbK**) to **`Xbox NUI Camera`** (`VID_045E&PID_02AE`) via [Zadig](https://zadig.akeo.ie/) (*Options → List All Devices → Xbox NUI Camera → WinUSB → Replace Driver*).
3. Clone or download this repo and **double-click `install.bat`** (or run `.\install.ps1` in PowerShell) to create `.venv`, download verified FP16 ONNX models, optionally install the brick-proof Bank B `bulk_3072_v3` firmware, and install [**`phystools/kononectplugin`**](https://github.com/phystools/kononectplugin) into Amethyst.

### Launchers & CLI Recipes
```powershell
# 1. Headless 120 Hz Amethyst VR daemon (588 MHz Bayer8Z+Depth16Z, auto GPU + iGPU Seg offload)
kononect-track --amethyst --quality balanced --hw-profile extreme

# 2. Same + live 17 ms Dynamic Depth ROI (127-184+ Hz auto-tightening!)
kononect-track --amethyst --quality balanced --hw-profile extreme --dynamic-roi

# 3. Live 120 Hz 2D + 3D OpenCV HUD viewer ([N] Near Mode, [O] Occlusion Test, [Q] Safe 240 MHz Restore)
kononect-track --quality mocap --hw-profile extreme

# 4. Experimental multi-person 3D skeleton tracking
kononect-track --multi-skeleton --max-people 3
```

---

## Firmware Safety, Rollback & Supported Models (`1414` + `1473`, Grabber for `1517`)

Both **Xbox 360 Kinect Model `1414`** (`PS1080 0x00202020`, `0xF899 → 0x7F80`, `MT9M112`) and **Model `1473`** (`PS1080A6 0x00212020`, `0xC155 → 0x34A6`, `MT9M114`) are natively supported!

```powershell
# Safe Bank B upgrade (auto-detects 1414 vs 1473; mandatory 1 MiB backup saved first!)
kononect-flash --install

# Roll back to your device's pristine stock Bank B ISO firmware at any time:
kononect-flash --restore firmware_backups\kinect_1414_stock_bankB_crcF899_*.bin
# (or kinect_1473_stock_bankB_crcC155_*.bin for Model 1473)
```

> **Zero Copyrighted Binaries & Brick-Proof Design:** Kononect never redistributes Microsoft firmware. `kononect-flash` reads your own Kinect's Bank B (`CRC 0xC155`), writes a full 1 MiB local backup, applies our deterministic 69-word patch (`CRC 0x34A6`), verifies `FILE_TABLE` checksums, and leaves Factory Bank A (`0x010000`), bootloader, and unit-specific `REF_IMAGE` calibration 100% untouched.

### Have an Unsupported Kinect Model (`1414` / `1517` / Other FW)?
Double-click **`grab_firmware.bat`** (or run `kononect-grab --model-label 1414`). It is **100% read-only**, saves a private local backup, and outputs a tiny privacy-redacted `firmware_dumps/kononect_fw_bundle_*.zip` (serials stripped, calibration excluded) that you can attach to a [GitHub Issue](https://github.com/phystools/kononect/issues/new) so we can add verified Bank B support!

---

## Standalone Desktop Suite (Avalonia Installer · Kononect Studio · Fluent UI Data Collector)

Zero Python install, zero webcam, and zero firmware flashing required — works out of the box with **untouched Stock Xbox 360 Kinects (`1414`/`1473` 30 Hz ISO)** AND **Modded `bulk_3072_v3` Kinects (`60–129 Hz` BULK)**, plus PlayStation 3 Eyes and USB webcams, with clear plain-English **`KinectError`** USB/12 V/WinUSB diagnostics:

| Standalone Windows App | UI Framework | Key Capabilities |
|---|---|---|
| [**`KononectInstaller-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) | **Avalonia 11 (`net8.0`, `v4.1.1`)** | Pre-flight physical PCI GPU scan (strictly filters virtual display adapters like `Parsec`, `Virtual Desktop`, `IddSampleDriver`), Kinect USB (`045E:02AE` vs `045E:02B0` 12 V power), & Amethyst scan; one-click install/in-place upgrade of SDK, hardware-aware GPU dependencies (`install_deps.py`), FP16 models, Amethyst VR plugin, desktop tools, & optional Bank B firmware |
| [**`KononectStudio-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) | **Windows 11 Fluent UI** *(+ Avalonia 11 GPU prototype in `studio_avalonia/`)* | Standalone Kinect Studio-style SDK previewer: **`60+ Hz` zero-freeze triple-buffered Quad View** (`RGB | Depth | 3D Point Cloud | Stereo Alignment`), **`360° Calibrate` depth-silhouette wizard** (12-sector yaw HUD + live zero-restart SHM hot-reload), isolated `SharedMemory` skeleton overlay, `.ply` 3D export, live Near Mode & `OP 0x1F` IR laser switch, **One-Click Install**, & USB diagnostics |
| [**`KononectRecorder-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) | **Windows 11 Fluent UI** | Community Data Collector with **Face Blurring checkbox (ON by default)** + **Standard (`during`) / Fast (`after`) post-recording blur**, true headless **`120.0 Hz`** CLI recording, guided 60s choreography, `<= 6 Hz` compact debug preview, `.zip` Clip Player, and 8–12× lossless `.kdepz` depth compression |

Want to help train Kononect's next skeleton model? Record a 60s clip with **`KononectRecorder-Windows-x64.exe`**, **upload your `.zip`** to **[catbox.moe](https://catbox.moe/)**, **[Google Drive](https://drive.google.com/)**, or **[MediaFire](https://www.mediafire.com/)**, and **send the link to `resonite` (`@resonite`) on Discord**!

See [docs/KONONECT_STUDIO.md](docs/KONONECT_STUDIO.md) and [docs/CONTRIBUTE_DATA.md](docs/CONTRIBUTE_DATA.md) for guides, hotkeys, and Kinect error troubleshooting.

---

## Documentation Suite

| Guide | Audience & Contents |
|---|---|
| [**Docs Website (GitHub Pages)**](https://phystools.github.io/kononect/) | Interactive Starlight docs portal with Quickstart, Kononect Studio, Help Train CTA, Stock SDK Migration, Roofline Charts & API Reference |
| [**Kononect Studio & Avalonia Installer**](docs/KONONECT_STUDIO.md) | Windows 11 Fluent UI SDK Previewer (2×2 Quad View, 3D Point Cloud, `.ply` export, One-Click Install) & standalone Avalonia 11 One-Click Installer |
| [**Data Collector & Help Train (Submit a 60s Clip)**](docs/CONTRIBUTE_DATA.md) | Fluent UI `KononectRecorder-Windows-x64.exe` (Face Blur ON by default), Kinect error troubleshooting, and sending links via catbox.moe / Google Drive / MediaFire to `resonite` on Discord |
| [**Multikonnect (Multi-Kinect, PS3 Eye & Webcams)**](docs/MULTIKONNECT_GUIDE.md) | Heterogeneous multi-camera fusion, universal webcam/IP-cam support, multi-Kinect 830 nm IR interference sync (`--kinect-sync`), Biomechanical Sanity Checker, and v3.2 60s benchmarks |
| [**Convert from Stock SDK**](docs/STOCK_SDK_MIGRATION.md) | Side-by-side migration from Microsoft Kinect SDK 1.8, `libfreenect`, OpenNI, Amethyst `plugin_Kinect360`, and `pyrealsense2` (+ 1-line `kononect.compat` drop-in!) |
| [**Beginner's Guide**](docs/BEGINNER_GUIDE.md) | Plain-English walkthrough of the Kinect hardware mod, `Bayer8Z`/`Depth16Z` compression, Dynamic ROI, 3D pose & occlusion tracking, Amethyst VR setup, and Python SDK tutorials |
| [**Advanced Engineering & Porting Guide**](docs/ADVANCED_GUIDE.md) | PS1080A6 PLL/register clocking laws, bit-exact UYVY-stride `Bayer8Z` & `Depth16Z` codecs, live `17 ms` Dynamic ROI state machine, multi-vendor GPU tuning (`TensorRT`, `CUDA Graphs`, `Chrono-ROCm`, `OpenVINO`, `CoreML`, `DirectML`), and custom OSC/UDP/SHM consumers |
| [**Benchmarks & Roofline Analysis**](docs/BENCHMARKS.md) | Complete primary-source silicon roofline, multi-vendor GPU latency & throughput, live VR compute overhead, and 8,765-frame strict-blind accuracy tables |
| [**Architecture Audit & Optimization**](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md) | End-to-end systems audit from zero-copy USB 2.0 Bulk DMA rings through Numba `nogil` codecs, Chrono GPU graphs, DARK-Pose + Hungarian + 16-ch `KinectST-OccNet v8` + Limb IK, and 120 Hz lock-free SHM |
| [**Hardware & Firmware Register Map**](docs/HARDWARE_AND_FIRMWARE_MAP.md) | Complete PS1080A6 / `MT9M001` / `MT9M114` register map, 69-word `bulk_3072_v3` binary patch manifest, and verified silicon walls |
| [**Next-Gen Occlusion, Biomechanics & Missing-Limb (OOF) Research**](docs/BIOMECH_OCCLUSION_OOF_RESEARCH.md) | `v3.7.0+ -> v4.0` research roadmap covering out-of-frame frustum barriers (`Modes 30–34`), coupled anatomical joint-limit manifolds, rolling 2.5D scene-occluder maps, 1-step flow-matching hypotheses, and optional VR HMD + controller 6-DoF conditioning |
| [**v3.0 Roadmap: Multi-Kinect & PS3 Eye**](docs/ROADMAP_V3_MULTI_CAMERA.md) | Planned heterogeneous multi-camera 3D tracking combining multiple Kinects (`RGB-D` / `Depth-Only`) with `75–187 Hz` PlayStation 3 Eye RGB cameras |
| [**Companion Amethyst C# Plugin**](https://github.com/phystools/kononectplugin) | Native `net8.0-windows` Amethyst `ITrackingDevice` reading 20-joint 6-DOF poses at 120.0 Hz over lock-free Windows Shared Memory |

---

## Credits, Citations & Open-Source Acknowledgments

Kononect stands on the shoulders of extraordinary open-source hardware engineering, computer vision, inverse kinematics, and real-time systems research. We gratefully acknowledge and credit the papers, authors, and open-source projects whose ideas, models, and foundations Kononect builds upon:

### Pose Estimation, Segmentation & 3D Human Motion Research
- **ViTPose & ViTPose++** — Yufei Xu, Jing Zhang, Qiming Zhang, and Dacheng Tao, *"ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation"* (NeurIPS 2022) & *"ViTPose++: Vision Transformer Foundation Model for Generic Body Pose Estimation"* (IEEE TPAMI 2023) — [`ViTAE-Transformer/ViTPose`](https://github.com/ViTAE-Transformer/ViTPose) / [`open-mmlab/mmpose`](https://github.com/open-mmlab/mmpose).
- **DARK Pose** — Feng Zhang, Xiatian Zhu, Hanbin Dai, Mao Ye, and Ce Zhu, *"Distribution-Aware Coordinate Representation for Human Pose Estimation"* (CVPR 2020) — sub-pixel Taylor-series Gaussian peak decoding implemented in Kononect's fused GPU kernels.
- **Ultralytics YOLO11-Seg** — Glenn Jocher and Jing Qiu, [`ultralytics/ultralytics`](https://github.com/ultralytics/ultralytics) — real-time person & foreground occluder segmentation (`yolo11n-seg`, `yolo11s-seg`) offloaded asynchronously to secondary iGPU.
- **RTMW / RTMW3D & SimCC** — Tao Jiang et al., *"RTMW: Real-Time Multi-Person 2D and 3D Whole-body Pose Estimation"* (ACM MM 2024, [`open-mmlab/mmpose`](https://github.com/open-mmlab/mmpose)) — whole-body landmark design and SimCC coordinate benchmark reference.
- **WHAM** — Soyong Shin, Juyong Kim, Eni Halilaj, and Michael J. Black, *"WHAM: Reconstructing World-grounded Humans with Accurate 3D Motion"* (CVPR 2024, [`yohanshin/WHAM`](https://github.com/yohanshin/WHAM)) — world-grounded contact & occlusion motion priors.
- **GVHMR** — Zehong Shen, Huaijin Pi, Yan Xia, Zhi Cen, Sida Peng, Zechen Hu, Hujun Bao, Ruizhen Hu, and Xiaowei Zhou, *"World-Grounded Human Motion Recovery via Gravity-View Coordinates"* (SIGGRAPH Asia 2024, [`zju3dv/GVHMR`](https://github.com/zju3dv/GVHMR)) — gravity-view frame inspiring Kononect's crouch/bend coordinate frame.
- **SKEL** — Marilyn Keller, Keenon Werling, Soyong Shin, Scott Delp, Sergi Pujades, C. Karen Liu, and Michael J. Black, *"From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans"* (SIGGRAPH Asia 2023, [`MarilynKeller/SKEL`](https://github.com/MarilynKeller/SKEL)) — anatomical range-of-motion and biomechanical skeletal priors.
- **HybrIK** — Jiefeng Li, Chao Xu, Zhicun Chen, Siyuan Bian, Lixin Yang, and Cewu Lu, *"HybrIK: A Hybrid Analytical-Neural Inverse Kinematics Solution for 3D Human Pose and Shape Estimation"* (CVPR 2021, [`Jeff-sjtu/HybrIK`](https://github.com/Jeff-sjtu/HybrIK)) — hybrid neural-analytical twist-and-swing / Swivel-IK paradigm directly inspiring `KinectBioHybrid-SwivelIK v10.3`.
- **MIT RF-Pose & RF-Pose3D** — Mingmin Zhao, Tianhong Li, Mohammad Abu Alsheikh, Yonglong Tian, Hang Zhao, Antonio Torralba, and Dina Katabi, *"Through-Wall Human Pose Estimation Using Radio Signals"* (CVPR 2018) & *"RF-Based 3D Skeletons"* (ACM SIGCOMM 2018) — scene-aware behind-the-wall 3D occlusion reasoning inspiring Kononect's through-wall `v10`/`v11` architectures.
- **6D Rotation Continuity (Zhou et al.)** — Yi Zhou, Connelly Barnes, Jingwan Lu, Jimei Yang, and Hao Li, *"On the Continuity of Rotation Representations in Neural Networks"* (CVPR 2019) — continuous Gram–Schmidt 6D `SO(3)` rotation parameterization used in `KinectBioHybrid-SwivelIK v10.3`'s gravity-bounded upright pelvis head.
- **Pose-Dependent Joint Limits (Akhter & Black)** — Ijaz Akhter and Michael J. Black, *"Pose-Conditioned Joint Angle Limits for 3D Human Pose Reconstruction"* (CVPR 2015) — coupled anatomical joint-limit manifolds guiding Kononect's biomechanical constraints and `v11` research roadmap.
- **AvatarPoser & EgoAllo** — Jiaxi Jiang, Paul Streli, Huajian Qiu, Andreas Fender, Larissa Laich, Patrick Snape, and Christian Holz, *"AvatarPoser: Articulated Full-Body Pose Tracking from Sparse Motion Sensing"* (ECCV 2022, [`eth-siplab/AvatarPoser`](https://github.com/eth-siplab/AvatarPoser)) & Brent Yi, Vickie Ye, Maya Zheng, Yunqi Li, Lea Müller, Georgios Pavlakos, Yi Ma, Jitendra Malik, and Angjoo Kanazawa, *"Estimating Body and Hand Motion in an Ego-sensed World (EgoAllo)"* (CVPR 2025, [`brentyi/egoallo`](https://github.com/brentyi/egoallo)) — sparse VR HMD + controller 6-DoF conditioning priors for full-body VR tracking.

### SOTA Inverse Kinematics, Signal Filtering & Multi-View Optimization
- **FABRIK** — Andreas Aristidou and Joan Lasenby, *"FABRIK: A fast, iterative solver for the Inverse Kinematics problem"* (Graphical Models, 2011) — extended with 3D swing cones, 1-DOF anatomical hinges, and floor grounding in `kononect/ik_solver.py`.
- **Analytical Swivel-Angle 2-Bone IK** — Marcelo Kallmann, *"Analytical Inverse Kinematics with Body Posture Control"* (Journal of Graphics Tools, 2008) — closed-form Law-of-Cosines limb IK with temporal swivel continuity for occluded knees and elbows in `kononect/ik_solver.py`.
- **Damped Least-Squares (DLS) Null-Space IK** — Charles W. Wampler (IEEE Trans. SMC, 1986) & Samuel R. Buss, *"Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares methods"* (2004) — singularity-free null-space posture regularization in `kononect/ik_solver.py`.
- **1€ Filter (One-Euro Filter)** — Géry Casiez, Nicolas Roussel, and Daniel Vogel, *"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems"* (ACM CHI 2012) — extended into Kononect's decoupled anisotropic XY/Z `OneEuroAniso` filter.
- **Hungarian Assignment, Huber M-Estimation & RANSAC** — H. W. Kuhn (1955) / J. Munkres (1957), P. J. Huber (1964), and M. A. Fischler & R. C. Bolles (CACM 1981) — multi-peak bilateral L/R disambiguation, multi-view triangulation, bundle adjustment, and 6D Kalman outlier gating.

### Open-Source Human Body Models, CC0 3D Garments, Motion Capture & Sensor Simulation
- **Google GNM — Generative aNthropometric Model (`google/GNM`)** — Google Research, *"GNM: Generative aNthropometric Model and Ecosystem"* (`GNM Body v4` Preview & `GNM Head` technical report `arXiv:2607.23687`, Apache-2.0, [`google/GNM`](https://github.com/google/GNM)) — default parametric full-body 3D human model (`37,105` vertices, decoupled 352-dim skeletal & soft-tissue identity, 383-dim facial expressions, and 88-joint swing-twist deformation rig) powering Kononect's realistic synthetic RGB-D generator.
- **Anny (NAVER LABS Europe)** — Romain Brégier et al., *"Anny: A Free-to-Use 3D Human Parametric Model for All Ages"* (`arXiv:2511.03589`, Apache-2.0, [`naver/anny`](https://github.com/naver/anny)) — parametric human body model with exact MakeHuman `hm08` UVs powering Kononect's photorealistic 3DGS synthetic RGB-D generator (`scripts/chrono_3dgs_photoreal.py`).
- **MakeHuman Community & CC0 Asset Repository** — [MakeHuman Community](https://static.makehumancommunity.org/) & [`Makehuman-2/MH2_Asset_Repository_CCO`](https://github.com/Makehuman-2/MH2_Asset_Repository_CCO) (CC0-1.0, including Joel Palmius's Crude Kit, 4K photographic skins, 3D hair packs, footwear, realistic eyes, and community `.obj`/`.mhclo` garments) — open-source clothed human assets draped & simulated with `phystools/Chrono` `ChronoClothGPU`.
- **Poly Haven CC0 Assets** — [Poly Haven](https://polyhaven.com/) (CC0-1.0) — real 4K equirectangular indoor room HDRI panoramas (image-based lighting & backgrounds) and 1K photographic woven fabric PBR textures (`denim`, `cotton jersey`, `gingham`, `caban wool`, `leather`, `knit`).
- **3D Gaussian Splatting, Real Photogrammetry Humans, VR Gear & Indoor Rooms** — Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis, *"3D Gaussian Splatting for Real-Time Radiance Field Rendering"* (ACM TOG / SIGGRAPH 2023) — implemented natively in `phystools/Chrono` V4.3 (`gpu_render_3dgs.gpu`, strict $O(N_G + P)$ Wave32 zero-spill ROCm/CUDA tile rasterizer). Paired in `scripts/chrono_3dgs_real_scene.py` with real RealityCapture photogrammetry humans from **HSRD-100** ([`digitalrealitylab/HSRD-100`](https://huggingface.co/datasets/digitalrealitylab/HSRD-100), CC-BY-4.0, [HumanScanRepository](https://humanscanrepository.com/)), official VR controller 3D models from **WebXR Input Profiles** ([`immersive-web/webxr-input-profiles`](https://github.com/immersive-web/webxr-input-profiles), MIT / W3C), and real captured 3DGS indoor rooms from **Mip-NeRF 360** (`room`, Barron et al. CVPR 2022) and **Deep Blending** (`playroom`, `drjohnson`, Hedman et al. SIGGRAPH Asia 2018, via [`Voxel51/gaussian_splatting`](https://huggingface.co/datasets/Voxel51/gaussian_splatting) / [`kishimisu/3d-gaussian-splatting-webgl`](https://huggingface.co/kishimisu/3d-gaussian-splatting-webgl)) for 100% pixel-aligned RGB↔Depth parity.
- **CMU Graphics Lab Motion Capture Database** — Obtained from [`mocap.cs.cmu.edu`](http://mocap.cs.cmu.edu/) (created with funding from NSF EIA-0196217) via open BVH conversions ([`una-dinosauria/cmu-mocap`](https://github.com/una-dinosauria/cmu-mocap) / [`Shriinivas/cmubvh`](https://github.com/Shriinivas/cmubvh)) — real 120 Hz optical motion capture sequences retargeted onto `GNM` and `Anny` for realistic human dynamics.
- **Kinect v1 / PrimeSense PS1080 Depth Optics Literature** — Kourosh Khoshelham and Sander Oude Elberink, *"Accuracy and Resolution of Kinect Depth Data for Indoor Mapping Applications"* (Sensors 2012), Chuong V. Nguyen, Shahram Izadi, and David Lovell, *"Modeling Kinect Sensor Noise for Improved 3D Reconstruction and Tracking"* (3DIMPVT 2012), and Michael Gschwandtner et al., *"BlenSor: Blender Sensor Simulation Toolbox"* (ISVC 2011) — informing Kononect's 6-stage dual-camera (`+7.5 cm` baseline, bit-exact 11-bit `libfreenect` disparity quantization) synthetic depth pipeline.

### Hardware Reverse Engineering, VR Platforms, GPU Compute & UI Frameworks
- **[`phystools/Chrono`](https://github.com/phystools/Chrono) & [`phystools/ChronoEngine`](https://github.com/phystools/ChronoEngine)** — GPU roofline optimization methodology, Wave32 ROCm/HIP kernel engineering, CUDA/ROCm-SDK-less PTX→RDNA2 binary compilation (`ChronoEngine v0.1.2`, `kononect.chrono_e2e`), and documentation design language.
- **[`OpenKinect/libfreenect`](https://github.com/OpenKinect/libfreenect)** — Foundational Xbox 360 Kinect USB protocol, PrimeSense PS1080 register documentation, and depth-to-RGB calibration community work.
- **[`inspirit/PS3EYEDriver`](https://github.com/inspirit/PS3EYEDriver)** & **Linux `gspca_ov534`** — PlayStation 3 Eye `OV534` / `OV7720` SCCB initialization and `60–187 Hz` sensor register documentation.
- **[`KinectToVR/Amethyst`](https://github.com/KinectToVR/Amethyst)** — Open-source VR full-body tracking platform integrated via [`phystools/kononectplugin`](https://github.com/phystools/kononectplugin).
- **Runtime, Drivers & Desktop UI** — [ONNX Runtime](https://github.com/microsoft/onnxruntime) (TensorRT / CUDA / ROCm / DirectML / OpenVINO / CoreML), [PyTorch](https://github.com/pytorch/pytorch), [Numba](https://github.com/numba/numba), [OpenCV](https://github.com/opencv/opencv), [NumPy](https://github.com/numpy/numpy), [libusb](https://github.com/libusb/libusb) & [Zadig](https://zadig.akeo.ie/), [Avalonia UI](https://github.com/AvaloniaUI/Avalonia) & [SkiaSharp (`SKRuntimeEffect`)](https://github.com/mono/SkiaSharp), [PySide6](https://doc.qt.io/qtforpython-6/) & [PySide6-Fluent-Widgets (`PyQt-Fluent-Widgets`)](https://github.com/zhiyiYo/PyQt-Fluent-Widgets), and [Astro Starlight](https://starlight.astro.build/).

---

## License

**MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — see [LICENSE](LICENSE).
