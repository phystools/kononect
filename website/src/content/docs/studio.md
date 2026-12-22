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
| **Standalone Avalonia 11 One-Click Installer (`KononectInstaller-Windows-x64.exe`)** | Self-contained `.NET 8` Avalonia Fluent Dark desktop installer (`installer/KononectInstaller/`) with zero Python/.NET prerequisite: scans GPU, Kinect USB (`045E:02AE` vs `045E:02B0` 12 V power check), Python/Git, and Amethyst VR, then installs the full SDK, FP16 models, Amethyst plugin, and desktop tools in one click! |
| **Built-In One-Click Install Inside Kononect Studio** | Click **`One-Click Install`** directly in Kononect Studio's top bar (or the **Install** tab) to install/update the Kononect Python SDK, FP16 ONNX models (`balanced` / `mocap` / `all`), Amethyst VR plugin, and optional high-Hz Bank B firmware with live streamed console progress. |
| **Windows 11 Fluent UI (`PySide6-Fluent-Widgets`)** | Native dark Fluent `MSFluentWindow` with sidebar navigation (**Live Studio**, **Clips**, **Install**), crisp dark cards, real-time `InfoBar` toasts, and zero-copy hardware-accelerated `QImage` viewport. |
| **Stock ISO + Modded BULK Auto-Support** | Works out of the box with **untouched stock Xbox 360 Kinects (`1414` & `1473`, 30 Hz ISO — zero firmware flash, zero webcam needed!)** AND **Modded `bulk_3072_v3` Kinects (`60–129 Hz` BULK)**, plus PlayStation 3 Eyes and USB webcams. |
| **2×2 Quad View + 5 Extra Layouts** | Switch live between **Quad (`RGB | Depth | 3D | Align`)**, **Split (`RGB | Depth`)**, **Full 3D Point Cloud**, **RGB-D Stereo Alignment Overlay**, **RGB Only**, and **Depth Only**. |
| **Interactive 3D Point Cloud & `.ply` Export** | Left-drag to orbit, scroll wheel to zoom, double-click to reset view; click **`Snapshot + .PLY`** to export RGB PNG + lossless 16-bit millimeter depth PNG + colorized depth PNG + colored ASCII **`.ply` 3D point cloud** (opens directly in MeshLab, CloudCompare, or Blender!). |
| **Live 3D Cursor Probe & Depth Histogram** | Hover anywhere on RGB, Depth, or Alignment to read live `(u, v)` pixel, metric `Z`, and right-handed Kononect 3D world `(X, Y, Z)` meters, paired with a live metric depth histogram sparkline and adjustable `Z_min` / `Z_max` clipping. |
| **Live Modded Sensor Controls** | Hot-switch **Optical Near Mode** (`normal` / `near` / `ultra_near`) and toggle the **830 nm IR Laser** via firmware-safe PS1080 **`OP 0x1F`** without dropping frames. |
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

## 5. Troubleshooting Common Xbox 360 Kinect Errors

Every Kononect tool (**Kononect Studio**, **Kononect Data Collector**, `kononect-track`, `kononect-multikonnect`, and the Python `KinectCamera` SDK) raises structured **`KinectError`** diagnostics with plain-English fix steps. See [CONTRIBUTE_DATA.md](/kononect/contribute/) for the complete error code table (`KINECT_NO_12V_POWER`, `KINECT_DRIVER_NOT_WINUSB`, `KINECT_BUSY`, `KINECT_ISO_BANDWIDTH`, `KINECT_USB_STALL`, `KINECT_STREAM_NO_FRAMES`, and `KINECT_STOCK_FW_LOCKED`).
