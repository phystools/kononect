```text
 _______________________
|  _  __ ___  _  _  ___ |
| | |/ // _ \| \| |/ _ \|   K O N O N E C T   v 3 . 0   +   M U L T I K O N N E C T
| | ' <| (_) | .` | (_) |   129 Hz Modded Kinect 1414/1473 · Multi-Cam & PS3 Eye
| |_|\_\\___/|_|\_|\___/|   & Auto-Detected Multi-Vendor GPU 3D Mocap Engine
|_______________________|   CUDA/TRT · ROCm/HIP · DirectML · OpenVINO · CoreML
```

# Kononect + Multikonnect v3.0

**Hardware-Roofline Modded Xbox 360 Kinect `1414` & `1473` Capture (`129.2 Hz` Full-VGA / `325.5 Hz` ROI), Multikonnect Multi-Kinect + PlayStation 3 Eye (`241+ Hz` Live Fusion), & Auto-Detected Multi-Vendor GPU 3D Human Pose SDK**

[![Docs: Starlight](https://img.shields.io/badge/Docs-phystools.github.io%2Fkononect-4f46e5.svg)](https://phystools.github.io/kononect/)
[![Release: v3.4.1](https://img.shields.io/badge/Release-v3.4.1-6366f1.svg)](https://github.com/phystools/kononect/releases)
[![Kononect Studio & Avalonia Installer](https://img.shields.io/badge/Desktop%20Suite-Installer%20%7C%20Studio%20%7C%20Recorder-2ea043.svg)](docs/KONONECT_STUDIO.md)
[![Multikonnect: Multi-Kinect + PS3 Eye + Webcams](https://img.shields.io/badge/Multikonnect-RGB--D%20%7C%20Depth%20%7C%20PS3%20Eye%20%7C%20Webcam-ec4899.svg)](docs/MULTIKONNECT_GUIDE.md)
[![Hardware: Kinect 1414 + 1473](https://img.shields.io/badge/Kinect%201414%20%2B%201473-129.2%20Hz%20Full--VGA%20%7C%20325.5%20Hz%20ROI-0ea5e9.svg)](#kinect-1473-hardware-silicon-profiles)
[![Amethyst Plugin: kononectplugin](https://img.shields.io/badge/Amethyst%20VR-phystools%2Fkononectplugin-8b5cf6.svg)](https://github.com/phystools/kononectplugin)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)

**Kononect** is a generalizable Python SDK, brick-proof firmware mod, and multi-vendor GPU 3D full-body tracking runtime engineered from first principles around silicon hardware rooflines — in the same systems-engineering tradition as [**`phystools/Chrono`**](https://github.com/phystools/Chrono). It supports **both Xbox 360 Kinect Model `1414` (`PS1080` + `MT9M112`) and Model `1473` (`PS1080A6` + `MT9M114`)** via Zero-Wait USB 2.0 BULK (`bulk_3072_v3`), decoupled `588–600 MHz` PLL clocking, bit-exact dual hardware lossless compression (`Bayer8Z` + `Depth16Z`), and live `17 ms` dynamic hardware ROI — and with **Multikonnect v3.0**, fuses arbitrary mixtures of **`RGB-D`**, **`Depth-Only`**, and **`RGB-Only`** cameras (including native WinUSB **PlayStation 3 Eyes up to `187.4 FPS`**!) across **NVIDIA TensorRT / CUDA Graphs**, **AMD Chrono-ROCm Wave32 HIP Graphs**, **Windows DirectML (with automatic secondary iGPU offload)**, **Intel OpenVINO**, **Apple CoreML**, and **zero-spin CPU SIMD**.

> **Headline Verified Results (v3.3.0 — Primary-Source Live Hardware, 1,780-Frame Real 60s Replay & 4–12 Cam GPU Benchmarks):**
> - **Multikonnect v3.3 `4–12+` Camera Scaling (`86.5 Hz` 2-Cam / `104.2 Hz` 4-Cam / `101.6 Hz` 12-Cam `--max-views 4`):** True multi-view batched `ChronoViTPoseHIP` (`B=1..8` in 1 HIP Graph launch, **`0.0000 px`** bit-exact parity) + Numba `@njit` N-camera pairwise L/R consensus, 2-ray RANSAC Huber IRLS, & biomechanics (`< 1.12 ms` CPU even at 12 cameras!) deliver **`11.56 ms` (`86.5 Hz`, `2.66×` faster than v3.0)** on the 1,780-frame real 60s stress test (`15.8 mm` bone rigidity, `-53.3%` jumps, `0` false bump triggers) and **`5.56 mm` 3D MPJPE** on 12-cam rigs!
> - **$0 Zero-Drop Multi-Kinect Laser Gating (`--kinect-sync laser_gate`, `OP 0x1F` + `MT9M001` Phase-Lock):** Firmware-safe PS1080 `OP 0x1F` (`SET_EMITTER_SET_POINT`) gates overlapping 830 nm IR lasers OFF/ON with **`0` dropped USB packets** (`valid_depth: 91.6% → 0.0% → 91.6%`), paired with `MT9M001 Reg 0x06` (`+8.3 ms` zero-drop VBlank phase nudges) and `33/33` unit + synthetic multi-cam tests (`pytest -v tests/`).
> - **Xbox 360 Kinect Model `1414` + `1473` Dual Firmware Support:** Verified 69-word brick-proof Bank B `bulk_3072_v3` patch for **Model `1473` (`0xC155 → 0x34A6`)** AND **Model `1414` (`0xF899 → 0x7F80`, `PS1080 0x00202020`, `62,526` words)** with automatic live `MT9M112` (`0x148C`) vs `MT9M114` (`0x2481`) RGB CMOS detection!
> - **Multikonnect Live Hardware Multi-Camera (`RGB-D` + `Depth-Only` + `RGB-Only` / PS3 Eye / Any Webcam):** Native zero-driver WinUSB `OV534`/`OV7720` RAW8 Bayer PS3 Eye capture verified live at **`70.4 FPS` VGA** and **`187.4 FPS` QVGA** — and **`241.4 Hz` simultaneous Multikonnect** (`60.9 FPS` Full-VGA Kinect Bayer8Z + `55.6 FPS` Full-VGA Depth16Z + `124.9 FPS` PS3 Eye, **`3.94 ms` max skew**, `0` depth drops) on a **single shared USB hub**!
> - **`129.21 Hz` simultaneous full `640×480` RGB + 3D Depth (`worldrecord`, `600 MHz` PLL = `2.50×` stock):** **`72.52 FPS` full-VGA `Bayer8Z`** (`-24%` wire payload) + **`56.69 FPS` full-VGA lossless `Depth16Z`** (`lost = 0`, `-76%` wire payload); **`126.93 Hz`** (`extreme`, `588 MHz`); **`121.40 Hz`** literal `0`-drop (`max`); **`127–184+ Hz`** live `17 ms` Dynamic Depth ROI (`--dynamic-roi`); **`325.5 Hz`** cropped (`turbo300`).
> - **`8.01×` faster GPU pose inference (`Chrono-ROCm` Native Wave32 HIP Graph vs. DirectML on RX 6800S `gfx1032`):** `ViTPose++-Small` runs in **`3.46 ms` (`289.2 Hz`)** single-view and **`5.96 ms` (`B=2`) / `9.57 ms` (`B=4`) / `15.75 ms` (`B=8`)** batched (`1.97 ms/cam`!); **`4.94%` active CPU**, **`0%` dGPU contention** for iGPU-offloaded `YOLO11-Seg`, **`0.37 mm` quiet 3D jitter**, **`-98.7%` L/R collapses**.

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

| GPU Silicon Family | Auto-Detected Backend | Execution & Memory Optimizations | Heterogeneous iGPU Seg Offload |
|---|---|---|---|
| **NVIDIA Turing / Ampere / Ada / Hopper / Blackwell** (`sm_75..sm_120+`) | **`TensorRT`** → **`CUDA`** | FP16/BF16 Tensor Cores, persistent TRT engine cache, **CUDA Graph capture (`enable_cuda_graph=True`)**, cuDNN exhaustive tuning, **zero-copy IO-Binding** | Auto-detects secondary Intel/AMD iGPU on laptops via DXGI (`0%` dGPU Seg contention) |
| **AMD RDNA2 / RDNA3 / RDNA4 & Ryzen APUs** (`gfx1030..gfx1200`) | **`Chrono-ROCm HIP Graph`** → `ROCm` → `DirectML` | Native Wave32 `v_dot2c_f32_f16` FP16 GEMMs (`64×64×32` / `32×64×32` / `32×32×32`), Wave32 SRAM Flash-SDPA, fused GPU affine crop & DARK-Pose top-3 peak extractor (`816 B` readback), **single-launch `hipGraphExec`**, WDDM `yield` anti-stall sync | Auto-detects Ryzen 680M/780M/890M iGPU (`DML-1`) for `0%` dGPU `YOLO11-Seg` |
| **AMD CDNA2 / CDNA3** (`gfx90a`, `gfx942`) | `ROCm` (`ROCMExecutionProvider`) | IO-Binding zero-copy device buffers, FP16/BF16 MFMA acceleration | Same-device or CPU async offload |
| **Intel Arc (`Xe-HPG` / `Xe2`) & Core Ultra iGPU/NPU** | **`OpenVINO`** → **`DirectML`** | Native `GPU_FP16` XMX matrix execution (`OpenVINOExecutionProvider`) or DirectML FP16 fallback | Auto-selects discrete Arc vs. integrated GPU |
| **Apple Silicon (`M1 – M5+`)** | **`CoreML`** | Unified zero-copy memory, `MLComputeUnits=ALL` (Apple Neural Engine + Metal GPU) | Unified-memory zero-copy shared pool |
| **Any x86-64 / ARM64 CPU** | **Zero-Spin CPU SIMD** | Physical-core thread capping, `allow_spinning=0`, `cv2.setNumThreads(1)` | Adaptive motion-wake & depth-ROI mode |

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
| [**`KononectInstaller-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) | **Avalonia 11 (`net8.0`)** | Pre-flight GPU, Kinect USB (`045E:02AE` vs `045E:02B0` 12 V power), & Amethyst scan; one-click setup of SDK, FP16 models, Amethyst VR plugin, desktop tools, & optional Bank B firmware |
| [**`KononectStudio-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) | **Windows 11 Fluent UI** | Standalone Kinect Studio-style SDK previewer: 2×2 Quad View (`RGB | Depth | 3D Point Cloud | Stereo Alignment`), `.ply` 3D export, live Near Mode & `OP 0x1F` IR laser switch, **One-Click Install**, & USB diagnostics |
| [**`KononectRecorder-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) | **Windows 11 Fluent UI** | Community Data Collector with **Face Blurring checkbox (ON by default)**, guided 60s choreography, Live Previewer, `.zip` Clip Player, and 8–12× lossless `.kdepz` depth compression |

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
| [**Architecture Audit & Optimization**](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md) | End-to-end systems audit from USB 2.0 Bulk DMA rings through Numba `nogil` codecs, GPU inference graphs, DARK-Pose + Hungarian + `KinectST-OccNet v7`, and 120 Hz lock-free SHM |
| [**Hardware & Firmware Register Map**](docs/HARDWARE_AND_FIRMWARE_MAP.md) | Complete PS1080A6 / `MT9M001` / `MT9M114` register map, 69-word `bulk_3072_v3` binary patch manifest, and verified silicon walls |
| [**v3.0 Roadmap: Multi-Kinect & PS3 Eye**](docs/ROADMAP_V3_MULTI_CAMERA.md) | Planned heterogeneous multi-camera 3D tracking combining multiple Kinects (`RGB-D` / `Depth-Only`) with `75–187 Hz` PlayStation 3 Eye RGB cameras |
| [**Companion Amethyst C# Plugin**](https://github.com/phystools/kononectplugin) | Native `net8.0-windows` Amethyst `ITrackingDevice` reading 20-joint 6-DOF poses at 120.0 Hz over lock-free Windows Shared Memory |

---

## License

**MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — see [LICENSE](LICENSE).
