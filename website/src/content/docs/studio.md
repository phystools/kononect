---
title: "Kononect Studio & Avalonia Installer"
description: "Windows 11 Fluent UI Kononect Studio SDK Previewer (2x2 Quad View, interactive 3D point cloud, .ply export, One-Click Install) and standalone Avalonia 11 One-Click Installer (KononectInstaller-Windows-x64.exe)."
---

Kononect ships a complete zero-install Windows desktop suite built with **Windows 11 Fluent UI (`PySide6-Fluent-Widgets`)** and **Avalonia 11 (`net8.0`)** — supporting **untouched Stock Xbox 360 Kinect `1414` & `1473` (30 Hz ISO — zero firmware flash, zero webcam needed!)** AND **Modded `bulk_3072_v3` Kinects (`60–129 Hz` BULK)**, **PlayStation 3 Eyes**, and **USB Webcams**:

> **Direct Zero-Install Downloads (Windows 10 / 11 x64 — [GitHub Releases](https://github.com/phystools/kononect/releases/latest)):**
> - [**`KononectInstaller-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) — **Standalone Avalonia 11 One-Click Installer**: pre-flight GPU / Kinect USB / Amethyst scan, automated Python SDK + FP16 ONNX model setup, Amethyst VR plugin install, optional brick-proof Bank B firmware flash, and Studio/Collector shortcuts!
> - [**`KononectStudio-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) — **Windows 11 Fluent UI SDK Previewer** (like Microsoft Kinect Studio): 2×2 Quad View, Interactive 3D Point Cloud + `.ply` exporter, built-in **One-Click Install** button, and USB/WinUSB diagnostics!
> - [**`KononectRecorder-Windows-x64.exe`**](https://github.com/phystools/kononect/releases/latest) — **Windows 11 Fluent UI Data Collector**: one-click raw/guided RGB-D recorder with a **Face Blurring checkbox (ON by default)**, Live Previewer, and `.zip` clip player!

---

## 1. Key Features (Kononect Studio & Avalonia Installer)

| Capability | What It Does |
|---|---|
| **Standalone Avalonia 11 One-Click Installer (`KononectInstaller-Windows-x64.exe`, `v4.1.1`)** | Self-contained `.NET 8` Avalonia Fluent Dark desktop installer (`installer/KononectInstaller/`) with zero Python/.NET prerequisite: runs a strict physical PCI GPU scan (automatically filtering out virtual display adapters like `Parsec Virtual Display Adapter`, `Virtual Desktop`, and `IddSampleDriver`), checks Kinect USB (`045E:02AE` vs `045E:02B0` 12 V power), Python/Git, and Amethyst VR, and installs or upgrades in-place the full SDK, hardware-aware GPU dependencies (`install_deps.py`), FP16 models, Amethyst plugin, and desktop tools in one click! |
| **Built-In One-Click Install Inside Kononect Studio** | Click **`One-Click Install`** directly in Kononect Studio's top bar (or the **Install** tab) to install/update the Kononect Python SDK, FP16 ONNX models (`balanced` / `mocap` / `all`), Amethyst VR plugin, and optional high-Hz Bank B firmware with live streamed console progress. |
| **Windows 11 Fluent UI (`PySide6-Fluent-Widgets`) — `60 Hz` Zero-Copy Display** | Native dark Fluent `MSFluentWindow` with sidebar navigation (**Live Studio**, **Clips**, **Install**), triple-buffered direct `QImage.Format_BGR888` background compositor (`_StudioRenderWorker`, **`-1.21 ms/f` & `-5.50 MB/f`**, **`0.24 ms`** GUI tick, **`60.0 Hz`** live Quad + Skeleton), zero-extra-copy in-place SHM flip + compact `uint16` mm depth + `512 B` binary `shm_proto=2` (with verified `v3.6.0` fallback), `Qt.PreciseTimer` + Win32 `timeBeginPeriod(1)`, and real-time `InfoBar` toasts. |
| **Stock ISO + Modded BULK Auto-Support** | Works out of the box with **untouched stock Xbox 360 Kinects (`1414` & `1473`, `STOCK ISO 30+30 Hz` — zero firmware flash, zero webcam needed!)** AND **Modded `bulk_3072_v3` Kinects** (`MODDED RAW 42+45 Hz` in no-Numba standalone `.exe`, or `117–129 Hz` `MODDED BULK` via Python `kononect-studio`), plus PlayStation 3 Eyes and USB webcams. |
| **2×2 Quad View + 5 Extra Layouts** | Switch live between **Quad (`RGB | Depth | 3D | Align`, `7.83 ms / 127.7 Hz`)**, **Split (`RGB | Depth`, `2.38 ms`)**, **Full 3D Point Cloud (`5.86 ms`)**, **RGB-D Stereo Alignment Overlay (`4.30 ms`)**, **RGB Only (`0.51 ms`)**, and **Depth Only (`2.09 ms`)**. |
| **Interactive 3D Point Cloud & `.ply` Export** | Left-drag to orbit, scroll wheel to zoom, double-click to reset view; click **`Snapshot + .PLY`** to export RGB PNG + lossless 16-bit millimeter depth PNG + colorized depth PNG + colored ASCII **`.ply` 3D point cloud** (opens directly in MeshLab, CloudCompare, or Blender!). |
| **Live 3D Cursor Probe & Separated Telemetry** | Hover anywhere on RGB, Depth, or Alignment to read live `(u, v)` pixel, metric `Z`, and right-handed Kononect 3D world `(X, Y, Z)` meters, paired with a live metric depth histogram sparkline, adjustable `Z_min` / `Z_max` clipping, and clearly separated **`Sensor: RGB Hz | Dep Hz`**, **`UI: Hz (ms) | Valid %`**, and **`Skel: vis | Hz (ms) | backend`** telemetry. |
| **Isolated `SharedMemory` Live Skeleton Overlay + `360° Calibrate` Wizard** | Toggle **`Show Skeleton`** in the top bar to project the live 20-joint 3D skeleton (`VISIBLE` / `RAY_SOLVED` / `OCCLUDED`) across all 4 panes via an **isolated `--skeleton-worker --skeleton-shm` subprocess** (**zero Python GIL freeze** during init — display stays **`58.9–62.7 Hz`**!). Click **`360° Calibrate`** to run a non-blocking 12-sector turnaround scan (`_StudioCalibratorWorker`) saving `Documents\KononectRecordings\body_calibration.json` with **zero-restart live hot-reload** into the running skeleton worker (`61.3 Hz` Quad + Skeleton, `0.30–0.36 ms` GUI tick)! |
| **Avalonia 11 1-Copy GPU Shader Prototype (`studio_avalonia/`)** | Optional native `.NET 8` Avalonia 11.2.3 + SkiaSharp 2.88.9 (`SKRuntimeEffect` SkSL) GPU-accelerated viewer over lock-free triple-buffered `Local\KononectVideoShmV1`: **`171 FPS`** Quad+Skel, **`566 FPS`** Depth Only, **`456 FPS`** Stereo Align, and **`0` GC collections** across 2,400 frames! |
| **Live Modded Sensor Controls (`1414` + `1473` `ultra_near` Fixed in `v3.8.0`)** | Hot-switch **Optical Near Mode** (`normal` / `near` / `ultra_near` — including unlocked `240 MHz` / ISO devices, with automatic Studio `z_min = 0.28 m` sync, legal `MT9M001` gain `0x0052` + `0x01C0` exposure, APB I2C NACK retry, and Model `1414` `RGB_DIV=5` restore!) and toggle the **830 nm IR Laser** via firmware-safe PS1080 **`OP 0x1F`** (with hardened `0x000D` transient retry & adaptive `2.5–7.0 s` re-enum recovery) without dropping frames. |
| **Raw / Blurred / Depth-Only `.zip` Recording & Scrubber** | Record `.zip` clips (`.kdepz` 8–12× lossless 16-bit depth) directly from the top bar, or open any saved `kononect_clip_*.zip` clip to scrub frame-by-frame (`Space` play/pause, `←`/`→` step, `0.25x–2.0x` playback speed) and verify SHA-256 checksums. |
| **Built-In Kinect USB & Driver Diagnostics** | Dedicated **Setup** tab runs a live USB health scan distinguishing **missing 12 V wall power (`045E:02B0` motor-only)**, **missing WinUSB driver (`-12`)**, **busy/in-use (`-6`)**, and **ISO bandwidth stalls** with one-click Zadig download and plain-English fix steps. |

---

## 2. Quickstart (Zero Install vs. Python SDK)

### Option A — Single-File Windows Executable (Recommended)
1. Plug in your Xbox 360 Kinect's **external 12 V AC wall power brick** (green LED ON) and USB cable.
2. One-time Windows driver setup: open [**Zadig**](https://zadig.akeo.ie/) → *Options → List All Devices* → select **`Xbox NUI Camera`** (`VID 045E, PID 02AE` — **NOT** Motor!) → select **`WinUSB`** → click **Replace Driver**.
3. Double-click **`KononectStudio-Windows-x64.exe`** and click **`Connect Live`**!

### Option B — Launch from Python SDK (`kononect-studio`)
```bash
pip install -e ".[studio]"
kononect-studio                       # Open Fluent UI Kononect Studio
kononect-studio --connect             # Auto-connect to the first detected camera
kononect-studio --open my_clip.zip    # Open a saved clip directly in the timeline scrubber
kononect-studio --list                # Print detected Kinects (with driver status), PS3 Eyes & webcams as JSON
```

---

## 3. Interactive Controls & Shortcuts

| Control / Shortcut | Action |
|---|---|
| **Left-Drag** *(inside 3D Point Cloud pane)* | Orbit 3D camera around the live point cloud (`yaw` / `pitch`) |
| **Mouse Wheel** *(inside 3D Point Cloud pane)* | Zoom 3D point cloud in / out |
| **Double-Click** *(inside 3D Point Cloud pane)* | Reset 3D camera angle & zoom |
| **Mouse Hover** *(RGB, Depth, or Alignment pane)* | Read live pixel `(u, v)`, metric depth `Z`, and 3D world `(X, Y, Z)` meters in the Telemetry box |
| **`Space`** | Play / Pause loaded `.zip` clip |
| **`←` / `→`** | Step backward / forward 1 exact frame |
| **`Snapshot + .PLY`** | Save RGB `.png`, lossless 16-bit depth `_depth_mm16.png`, colorized depth `_depth_vis.png`, and colored `_cloud.ply` to `Documents\KononectRecordings` |

---

## 4. Python Headless Rendering & `.ply` Export API

All core visualization and 3D export routines in `kononect.studio` have **zero Qt/GUI dependency** and can be called directly in Python scripts, Jupyter notebooks, or headless pipelines:

```python
import kononect

with kononect.KinectCamera(profile="auto") as cam:
    pkt = cam.get_latest()
    # Render a 2x2 Quad View (RGB | Metric Depth | 3D Point Cloud | Stereo Alignment)
    canvas, pane_rects = kononect.compose_studio_canvas(
        pkt.rgb_bgr, pkt.depth_m, yaw_deg=-22.0, pitch_deg=16.0
    )
    # Export a colored ASCII .ply 3D point cloud (MeshLab / CloudCompare / Blender)
    n_verts = kononect.export_point_cloud_ply("frame.ply", pkt.depth_m, pkt.rgb_bgr)
```

---

## 5. `360° Calibrate` Depth-Silhouette Body Calibration Wizard (v3.6.0)

Kononect Studio includes a built-in **`360° Calibrate`** wizard backed by the pure-NumPy/OpenCV `kononect.silhouette_skeleton` module (`STUDIO_LIGHTWEIGHT_PURITY_OK`, `0.0001 mm` `@njit` vs. pure-Python parity):

1. Click **`360° Calibrate`** in the top bar and slowly turn a full `360°` circle in front of your Kinect.
2. A translucent **12-sector circular yaw HUD** (`30°` wedges: mint = covered, amber = partial, cyan = active + yaw dot, slate = uncovered, plus center `%` & `k/12` and status banner) tracks coverage in real time from a non-blocking **`_StudioCalibratorWorker`** background thread — keeping live Quad + Skeleton rendering smooth at **`61.3 Hz`** (`0.30–0.36 ms` GUI tick, zero freezes).
3. On completion (auto-finalizing on `ready_to_finalize`, or early finalize on toggle OFF with `>= 6` frames & `>= 4` sectors), Studio saves **`Documents\KononectRecordings\body_calibration.json`** containing:
   - Personalized standing height (`height_m`) and calibrated floor plane (`floor_y` / `floor_plane`).
   - Clothing-envelope bulk index (`clothing_bulk_index`), 17 per-joint front/back & lateral surface-to-core radii (`joint_surface_radius_m`), and a 24-slice volumetric hull (`height_slices_radius_xy`).
   - 19 anatomical bone lengths (`bone_lengths_m`), seeded into `BodyTracker` **strictly when `calibration_quality >= 0.80`** (preventing partial/noisy scans from biasing bone lengths).
4. **Auto-Load, Clear & Zero-Restart Live Hot-Reload:** On future launches, Studio automatically loads `body_calibration.json` into the skeleton worker whenever `calibration_quality >= 0.70`. Clicking **`360° Calibrate`** or **`Clear 360° Calib`** (in the Telemetry card) sends a control packet directly over the isolated `SharedMemory` / stdio channel (`_SKEL_FLAG_CALIB_CTRL`), updating `BodyTracker.set_body_calibration()` immediately with **zero GPU engine restarts**.

---

## 6. Why Standalone `KononectStudio-Windows-x64.exe` Shows `MODDED RAW 42+45 Hz` (`87 Hz`)

On a modded `bulk_3072_v3` Kinect, Kononect Studio clearly distinguishes the active USB transport and sensor streams in the status pill and telemetry card:

- **`STOCK ISO 30+30 Hz`** — Untouched stock Microsoft Kinect firmware (`30 FPS` RGB + `30 FPS` 11-bit Depth).
- **`MODDED RAW 42+45 Hz`** — Standalone `KononectStudio-Windows-x64.exe` intentionally excludes `numba`/`llvmlite` so the executable stays lightweight and dependency-free. Without Numba's compiled `@njit(nogil=True)` decoders, PS1080 lossless `Bayer8Z`/`Depth16Z` compression is disabled and modded profiles safely clamp to `safe` raw USB timings (**`42 FPS` Raw RGB + `45 FPS` Raw 11-bit Depth = `87 Hz` combined**). Studio shows a tooltip + one-time `InfoBar` explaining this clearly.
- **`MODDED BULK (<profile>)` (`117–129 Hz`)** — Launching **`kononect-studio`** from the full Python SDK environment (where `numba` is installed) automatically enables hardware `Bayer8Z` + `Depth16Z` compression for full **`116.9–129.2 Hz`** combined sensor throughput!

Meanwhile, Studio's **triple-buffered background compositor (`_StudioRenderWorker`)** decouples presentation from both capture and the isolated `SharedMemory` skeleton worker, holding a silky **`60.3–62.7 Hz`** display rate (`0.29 ms` GUI tick) with zero GIL freezes.

---

## 7. Avalonia 11 1-Copy GPU Shader Prototype (`studio_avalonia/`)

Alongside the Python/Fluent UI Studio, Kononect v3.5.0 includes a self-contained **Avalonia 11.2.3 + SkiaSharp 2.88.9 (`ISkiaSharpApiLeaseFeature` + `SKRuntimeEffect` SkSL)** hardware-accelerated RGB-D viewer prototype in [`studio_avalonia/`](https://github.com/phystools/kononect/tree/main/studio_avalonia):

- **Literally 1 Copy (`Local\KononectVideoShmV1` → GPU VRAM):** Wraps lock-free triple-buffered Shared Memory pointers directly via `SKPixmap` (`Bgra8888` color + **`Rg88`** raw 16-bit mm depth — 0 CPU depth math!) and executes analytical Turbo/Inferno/Viridis/Bone colorization and stereo parallax alignment 100% in GPU fragment shaders.
- **Verified GPU-Synced Performance (`1280×720`, ANGLE OpenGL-on-D3D11, `0/0/0` GC across 2,400 frames):** **`566 FPS`** (`1.77 ms`) Depth Only, **`456 FPS`** (`2.19 ms`) Stereo Align, **`341 FPS`** (`2.93 ms`) Split, **`311 FPS`** (`3.22 ms`) 3D Point Cloud + 20-Joint Skeleton, **`171 FPS`** (`5.84 ms`) Full 4-Pane Quad + Skeleton, plus ultra-lightweight Recorder debug modes (`15 Hz` Mini at `0.2% CPU` / `0-copy` Preview Off).

```powershell
dotnet build studio_avalonia\KononectStudioHw.csproj -c Release
.\studio_avalonia\bin\Release\net8.0-windows\KononectStudioHw.exe --benchmark --frames 300
```

---

## 8. Troubleshooting Common Xbox 360 Kinect Errors

Every Kononect tool (**Kononect Studio**, **Kononect Data Collector**, `kononect-track`, `kononect-multikonnect`, and the Python `KinectCamera` SDK) raises structured **`KinectError`** diagnostics with plain-English fix steps. See [CONTRIBUTE_DATA.md](/kononect/contribute/) for the complete error code table (`KINECT_NO_12V_POWER`, `KINECT_DRIVER_NOT_WINUSB`, `KINECT_BUSY`, `KINECT_ISO_BANDWIDTH`, `KINECT_USB_STALL`, `KINECT_STREAM_NO_FRAMES`, and `KINECT_STOCK_FW_LOCKED`).
