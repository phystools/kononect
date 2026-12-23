```text
 _______________________
|  _  __ ___  _  _  ___ |
| | |/ // _ \| \| |/ _ \|   K O N O N E C T   v 3 . 8   +   M U L T I K O N N E C T
| | ' <| (_) | .` | (_) |   129 Hz Modded Kinect 1414/1473 · 186.8 Hz · OOF v11 · Zero-SDK
| |_|\_\\___/|_|\_|\___/|   & Auto-Detected Multi-Vendor GPU/iGPU 3D Mocap Engine
|_______________________|   ChronoEngine Zero-SDK · HIP/CUDA · TRT · DML · OpenVINO · CoreML
```

# Kononect + Multikonnect v3.8

**Hardware-Roofline Modded Xbox 360 Kinect `1414` & `1473` Capture (`129.2 Hz` Full-VGA / `325.5 Hz` ROI), `186.8 Hz` E2E Tracking, Opt-In `32-Ch` `KinectBioHybrid-OOF v11`, CUDA/ROCm-SDK-Less `kononect.chrono_e2e` Compute, 360° Depth Calibration, & Multi-Vendor GPU/iGPU SDK**

[![Docs: Starlight](https://img.shields.io/badge/Docs-phystools.github.io%2Fkononect-4f46e5.svg)](https://phystools.github.io/kononect/)
[![Release: v3.8.0](https://img.shields.io/badge/Release-v3.8.0-6366f1.svg)](https://github.com/phystools/kononect/releases)
[![Kononect Studio & Avalonia Installer](https://img.shields.io/badge/Desktop%20Suite-Installer%20%7C%20Studio%20%7C%20Recorder-2ea043.svg)](docs/KONONECT_STUDIO.md)
[![Multikonnect: Multi-Kinect + PS3 Eye + Webcams](https://img.shields.io/badge/Multikonnect-RGB--D%20%7C%20Depth%20%7C%20PS3%20Eye%20%7C%20Webcam-ec4899.svg)](docs/MULTIKONNECT_GUIDE.md)
[![Hardware: Kinect 1414 + 1473](https://img.shields.io/badge/Kinect%201414%20%2B%201473-129.2%20Hz%20Full--VGA%20%7C%20325.5%20Hz%20ROI-0ea5e9.svg)](#kinect-1473-hardware-silicon-profiles)
[![Amethyst Plugin: kononectplugin](https://img.shields.io/badge/Amethyst%20VR-phystools%2Fkononectplugin-8b5cf6.svg)](https://github.com/phystools/kononectplugin)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)

**Kononect** is a generalizable Python SDK, brick-proof firmware mod, and multi-vendor GPU/iGPU 3D full-body tracking runtime engineered from first principles around silicon hardware rooflines — in the same systems-engineering tradition as [**`phystools/Chrono`**](https://github.com/phystools/Chrono). It supports **both Xbox 360 Kinect Model `1414` (`PS1080` + `MT9M112`) and Model `1473` (`PS1080A6` + `MT9M114`)** via Zero-Wait USB 2.0 BULK (`bulk_3072_v3`), decoupled `588–600 MHz` PLL clocking, bit-exact dual hardware lossless compression (`Bayer8Z` + `Depth16Z`), and live `17 ms` dynamic hardware ROI — and with **Multikonnect v3.5**, fuses arbitrary mixtures of **`RGB-D`**, **`Depth-Only`**, and **`RGB-Only`** cameras (including native WinUSB **PlayStation 3 Eyes up to `187.4 FPS`**!) across **NVIDIA TensorRT / Chrono-CUDA Graphs**, **AMD Chrono-ROCm Wave32 HIP Graphs (dGPU + first-class Ryzen iGPU)**, **Windows DirectML**, **Intel OpenVINO**, **Apple CoreML**, and **zero-spin CPU SIMD**.

> **Headline Verified Results (v3.8.0 — Primary-Source Live Hardware, `186.8 Hz` E2E, Opt-In `32-Ch` `KinectBioHybrid-OOF v11`, Zero-SDK `kononect.chrono_e2e`, Model `1414` `ultra_near`, Virtual-GPU Filter & Real `Kinect10.dll` Capture):**
> - **NEW in v3.8.0 — Opt-In `32-Ch` `KinectBioHybrid-OOF v11` (`download_models.py --v11` / `--preset st_occnet_v11`, `st_model="v11"`; `v8` remains default):** Adds 7 out-of-frame + raw-depth disambiguation channels, 5th **`contact_out`** foot/seat head (`91.26%` accuracy, `-45.8%` stance ankle jitter), and hardened open-room anti-FP wall guard (`0/180` phantom walls): **`-47.7%` OOF MPJPE** (`393.8 → 206.0 mm`, `5/5` Modes 30–34 swept, `-76.1%` frustum violation), **`78.8%` crossed-limb swap** (`+75.0 pp`) & **`91.2%` side-turn Necker-flip recovery** (`+80.9 pp`), **`-86.0%` nose-glitch immunity** (`1,005 → 140.7 mm` vs `v10.3`), running in **`0.70 ms` RX 6800S / `0.89 ms` Radeon 680M** (`ChronoSTOccNetV11HIP`, `<= 1.67e-6` 7-regime parity; trained 100% locally in `4.56 min` at `7,700 eff seqs/s`, `38/38` `0 B` spills)!
> - **NEW in v3.8.0 — CUDA/ROCm-SDK-Less E2E Compute Engine (`kononect.chrono_e2e` on `phystools/ChronoEngine v0.1.2`):** **ZERO** `nvrtc`/`hiprtc`/`clang++`/`nvcc`/`torch`/`ORT`/`DirectML` — portable PTX 8.0 kernels (`kononect_ptx_gemm_lds_f32`, `rgb_affine_norm_chw`, `heatmap_dark_peak`) + `ChronoMLOps` + `ChronoVM` in ONE `cuGraphLaunch`: **`0.387 ms` RX 6800S / `0.502 ms` Radeon 680M** for the 10-stage $O(T)$ block (`max_err = 1.19e-6`), **`0 B` spills** across `16/16` PTX→RDNA2 kernels + `51/51` prebuilt `.hsaco`s!
> - **NEW in v3.8.0 — `186.8 Hz` E2E `BodyTracker` (`5.35 ms` mean, up from `174.7 Hz`):** **`3.57×` faster `v8` CPU ingest** (`1,326 → 372 µs`), **`3.26×` faster multi-cam ORT** (`B=4/8`, `YOLO11n-Seg 2.93×`), ViTPose VGPR push (`0 B` spills across `434/434` kernels / `14/14` AMD targets; 680M ViTPose-Small **`162.4 Hz`**, ViTPose-Base **`1.52×` / `-8.06 ms`**), `MultikonnectRig` `32-ch` O(1) ring (`20.4 µs` p50), plus closed `BUG-WDDM-DML1-REINIT` (multi-tracker re-init stays at `186+ Hz`) & strict FP32 NEP-50 parity fixes (bit-exact `v3.7.0` Blind25 parity!).
> - **NEW in v3.8.0 — Model `1414` `ultra_near` 7-Bug Fix & `PS1080 0x000D` Hardening:** Legal factory `MT9M001` gain `0x0052` + `0x01C0` exposure, `read_ahb` `-1` guard, APB I2C NACK retry + `Reg 0x02` readback, Model `1414` `RGB_DIV=5` (`MT9M112`) restore, Studio `z_min = 0.28 m` auto-sync, transient `0x000D` retry (`0.15 s / 0.35 s`), adaptive `OP 0x06(4)` re-enum polling (`2.5–7.0 s`), and **12 V wall power brick (solid green LED)** diagnostics.
> - **NEW in v3.8.0 — Virtual-GPU Filter (`KononectInstaller v3.8.0`, `install.ps1`, `gpu_autotune.py`) & Real `Kinect10.dll` Comparison Capture (`scripts/capture_stock_sdk18_compare.py`):** Strictly prefers physical PCI GPUs (filters out `Parsec Virtual Display Adapter`, `Virtual Desktop`, `IddSampleDriver`, etc. — cleanly targeting RTX 3070 / discrete GPUs!), plus authentic synchronized Microsoft Kinect SDK v1.8 (`Kinect10.dll`) RGB + 16-bit Depth + `NuiSkeleton` capture.
> - **Opt-In `KinectBioHybrid-SwivelIK v10.3` (`0.673 ms` RX 6800S / `0.854 ms` 680M, `0.0%` occluded knee hyper) · Zero-Lag Predictive Stabilizer (`zero_lag_stabilizer=True`, `17.9×–32.4×` lower knee hyper) · 360° Depth-Silhouette Calibration (`-9.0 mm` Trenchcoat, `0-lux` dark fallback):** Paired with `60 Hz` zero-copy Studio (`shm_proto=2`, `BGR888`, `0.24 ms` GUI tick), Avalonia 11 GPU prototype (`171 FPS`, `0` GC), headless **`120.0 Hz`** CLI recorder (`--blur-mode during|after`), `0.374 ms` 12-cam solver, `112.7 µs` Amethyst SHM, and `129.21 Hz` Model `1414`+`1473` hardware!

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
| **NVIDIA Turing / Ampere / Ada / Hopper / Blackwell** (`sm_75..sm_120+`) | **`TensorRT`** → **`CUDA`** / **`Chrono-CUDA`** | Live `nvinfer` check, FP16/BF16 Tensor Cores, per-arch TRT engine cache, persistent GPU IO-Binding, standalone `nvrtc` + `cuGraphLaunch` (`sm_120 -> compute_90` PTX fallback) | Auto-detects secondary Intel/AMD iGPU on laptops via DXGI (`0%` dGPU Seg contention) |
| **AMD RDNA2 / RDNA3 / RDNA4 dGPUs** (`gfx1030..gfx1201`) | **`Chrono-ROCm HIP Graph`** → `ROCm` → `DirectML` | Native Wave32 `v_dot2c_f32_f16` FP16 GEMMs (`128×64×32` / Split-K `FC2`), zero-barrier Wave32 LayerNorm, hybrid-K Flash-SDPA, fused crop & DARK-Pose (`816 B` readback), **single-launch `hipGraphExec`** (`3.34 ms` Small / `0.63 ms` 16-ch v8), **14/14 HIPRTC targets** | Auto-detects Ryzen 680M/780M/890M iGPU (`DML-1`) for `0%` dGPU `YOLO11-Seg` |
| **AMD Ryzen APU iGPUs** (`gfx1035` 680M / `gfx1103` 780M / `gfx1150` 890M / `gfx1151` Strix Halo) | **`Chrono-ROCm HIP Graph (`gpu="igpu"`)`** → `DirectML` | First-class native Wave32 HIP Graph execution on integrated GPUs (**`6.91–7.15 ms` / `140–145 Hz`**, **`4.80×`** vs DirectML, **`95.9 Hz`** full `BodyTracker`) with WDDM `yield` anti-stall sync | Runs full pose + 16-ch `ST-OccNet v8` on iGPU with async CPU `YOLO11-Seg` |
| **AMD CDNA2 / CDNA3 / CDNA4** (`gfx90a`, `gfx942`, `gfx950`) | `ROCm` / `MIGraphX` / `Chrono-ROCm` | IO-Binding zero-copy device buffers, TunableOp, FP16/BF16 MFMA acceleration | Same-device or CPU async offload |
| **Intel Arc (`Xe-HPG` / Battlemage `Xe2`) & Core Ultra iGPU/NPU** | **`OpenVINO`** → **`DirectML`** | Native `GPU_FP16` XMX matrix execution (`PERFORMANCE_HINT=LATENCY` + persistent `cache_dir`) or DirectML FP16 fallback | Auto-selects discrete Arc vs. integrated GPU |
| **Apple Silicon (`M1 – M6+`)** | **`CoreML`** | Unified zero-copy memory, `MLProgram` + `MLComputeUnits=ALL` + `FastPrediction` + `ModelCacheDirectory` | Unified-memory zero-copy shared pool |
| **Any x86-64 / ARM64 CPU** | **Zero-Spin CPU SIMD** | True physical-core thread capping (`get_physical_cpu_count`), `allow_spinning=0`, preserves `cv2.getNumThreads()` | Adaptive motion-wake & depth-ROI mode |

---

## Generalizable Python SDK Quickstart (`phystools-kononect`)

Install the SDK cleanly in editable or package mode:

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
| [**`KononectInstaller-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) | **Avalonia 11 (`net8.0`, `v3.8.0`)** | Pre-flight physical PCI GPU scan (strictly filters virtual display adapters like `Parsec`, `Virtual Desktop`, `IddSampleDriver`), Kinect USB (`045E:02AE` vs `045E:02B0` 12 V power), & Amethyst scan; one-click setup of SDK, FP16 models, Amethyst VR plugin, desktop tools, & optional Bank B firmware |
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

### Hardware Reverse Engineering, VR Platforms, GPU Compute & UI Frameworks
- **[`phystools/Chrono`](https://github.com/phystools/Chrono) & [`phystools/ChronoEngine`](https://github.com/phystools/ChronoEngine)** — GPU roofline optimization methodology, Wave32 ROCm/HIP kernel engineering, CUDA/ROCm-SDK-less PTX→RDNA2 binary compilation (`ChronoEngine v0.1.2`, `kononect.chrono_e2e`), and documentation design language.
- **[`OpenKinect/libfreenect`](https://github.com/OpenKinect/libfreenect)** — Foundational Xbox 360 Kinect USB protocol, PrimeSense PS1080 register documentation, and depth-to-RGB calibration community work.
- **[`inspirit/PS3EYEDriver`](https://github.com/inspirit/PS3EYEDriver)** & **Linux `gspca_ov534`** — PlayStation 3 Eye `OV534` / `OV7720` SCCB initialization and `60–187 Hz` sensor register documentation.
- **[`KinectToVR/Amethyst`](https://github.com/KinectToVR/Amethyst)** — Open-source VR full-body tracking platform integrated via [`phystools/kononectplugin`](https://github.com/phystools/kononectplugin).
- **Runtime, Drivers & Desktop UI** — [ONNX Runtime](https://github.com/microsoft/onnxruntime) (TensorRT / CUDA / ROCm / DirectML / OpenVINO / CoreML), [PyTorch](https://github.com/pytorch/pytorch), [Numba](https://github.com/numba/numba), [OpenCV](https://github.com/opencv/opencv), [NumPy](https://github.com/numpy/numpy), [libusb](https://github.com/libusb/libusb) & [Zadig](https://zadig.akeo.ie/), [Avalonia UI](https://github.com/AvaloniaUI/Avalonia) & [SkiaSharp (`SKRuntimeEffect`)](https://github.com/mono/SkiaSharp), [PySide6](https://doc.qt.io/qtforpython-6/) & [PySide6-Fluent-Widgets (`PyQt-Fluent-Widgets`)](https://github.com/zhiyiYo/PyQt-Fluent-Widgets), and [Astro Starlight](https://starlight.astro.build/).

---

## License

**MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — see [LICENSE](LICENSE).
