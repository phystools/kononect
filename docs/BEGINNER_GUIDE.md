# Kononect — Beginner's Guide

Welcome to **Kononect**! This guide explains everything you need to understand, install, and use Kononect — even if you have never flashed USB firmware, worked with depth cameras, or tuned a GPU inference pipeline before. Every mechanism is explained in plain English without sacrificing engineering depth.

---

## 1. What Problem Does Kononect Solve?

The 2010 Xbox 360 Kinect (`Model 1473`) is one of the cheapest, most widely available active structured-light 3D depth cameras ever manufactured. Out of the box, however, three hard bottlenecks prevent it from feeling like modern mocap or Vive Trackers in VR:

1. **Stock 30 Hz USB Isochronous Wall:** Stock Microsoft firmware ships uncompressed depth and Bayer color over periodic USB 2.0 Isochronous pipes (`1,920 B/µFrame`), hard-capping simultaneous RGB + Depth at `30 + 30 = 60 Hz` with frequent Windows xHCI dropped packets and `0.80 m` minimum range.
2. **Severe Occlusion & Joint Theft:** Standard 2D/3D pose trackers lose tracking or swap left/right limbs the moment a chair, blanket, desk, or crossed arm obscures part of your body.
3. **Heavy Host CPU & GPU Overhead:** Naive Python + OpenCV + ONNX pipelines busy-spin across all CPU cores (`13–25%` CPU) and contend with VR games on the discrete GPU (`40–60%` dGPU).

**Kononect solves all three in one cohesive SDK & runtime:**
- **2.15×–5.4× Hardware Speedup (`bulk_3072_v3` + `588–600 MHz` PLL + Dual Compression):** Streams **`126.9–129.2 Hz` full `640×480` RGB + 3D Depth** (and up to **`184–325 Hz`** with Dynamic/Cropped ROI) plus hot-switchable **Optical Near Mode (`0.32–0.40 m`)**.
- **Mocap-Grade 3D Pose & Severe-Occlusion Recovery:** Combines global-attention `ViTPose++`, `DARK-Pose` sub-pixel decoding, two-stage Top-3 Hungarian peak exclusion, and our 48-frame `KinectST-OccNet v7` graph-transformer (`0.37 mm` quiet 3D jitter, `-98.7%` L/R collapses).
- **Auto-Detected Multi-Vendor GPU Acceleration:** Automatically picks the fastest low-overhead runtime for **NVIDIA**, **AMD**, **Intel Arc**, **Apple Silicon**, or **CPU** — and on dual-GPU systems automatically offloads `YOLO11-Seg` to the idle integrated GPU (`0%` dGPU contention).

---

## 2. Core Concepts Explained Simply

### 2.1 How Kononect Doubles (and Quintuples!) Kinect Speed

Think of the Kinect as three tiny chips working together:
- **`PS1080A6` ASIC:** The brain. Generates sensor clocks, runs hardware structured-light stereo correlation (`PRIME_PROCESSOR`), compresses streams, and feeds USB 2.0.
- **`MT9M001` IR CMOS:** Captures the invisible infrared laser speckle pattern (`1280×1024`) used to compute 3D depth.
- **`MT9M114` RGB CMOS:** Captures standard color video (`640×480` Bayer).

Kononect unlocks speed safely in four layers:
1. **Zero-Wait USB 2.0 BULK (`bulk_3072_v3`):** Replaces periodic ISO transfers with High-Speed `3,072 B` BULK bursts with hardware ACK/retry and `~4 µs` DMA turnaround (patched **only** in Bank B flash; Factory Bank A is untouched!).
2. **Dual Hardware Lossless Compression (`Bayer8Z` + `Depth16Z`):** Turns on both built-in PrimeSense lossless compressors inside the `PS1080A6` ASIC — shrinking full-VGA depth by **`-76%` (`422 KB → ~105 KB`)** and full-VGA RGB by **`-24%` (`307 KB → ~233 KB`)** with **zero loss of image quality**!
3. **Volatile Decoupled PLL Overclock (`240 → 588–600 MHz`):** Steps the master clock smoothly up on startup (and always back down to stock `240 MHz` on exit!) while keeping `CPU_DIV`, `IR_DIV`, and `RGB_DIV` independently inside each chip's verified stability envelope.
4. **Live `17 ms` Dynamic Depth ROI (`--dynamic-roi`):** When you sit down, crouch, or step back so your feet sit above row `360`, `280`, or `200`, Kononect dynamically trims unused bottom rows of the IR depth sensor in **`17 ms`** (jumping from `56 FPS` to `70–115 FPS` real 3D depth -> **`141–184+ Hz` combined**), while keeping **full `640×480` RGB at `71 FPS`** so the tracker has **zero blind spots** and snaps back to `480` rows immediately the instant you stand up!

### 2.2 How the 120 Hz Occlusion-Aware 3D Tracker Works

Every fresh frame flows through a 4-stage pipeline:
1. **Auto-Detected GPU Pose (`ViTPose++`):** Crops tightly around your body and predicts 17 anatomical heatmaps on your GPU (`3.50 ms` on AMD Chrono-ROCm HIP Graph; TensorRT/CUDA Graphs on NVIDIA; CoreML on Apple; OpenVINO on Intel).
2. **Sub-Pixel `DARK-Pose` + Two-Stage Hungarian Disambiguator:** Refines joint centers to `< 0.35 px` (`~1.1 mm` at `1.8 m`) and resolves all 6 bilateral pairs (shoulders, elbows, wrists, hips, knees, ankles) using Top-3 × Top-3 Hungarian assignment + 3D metric collision rejection so crossed arms or obscured legs can never steal each other's joints.
3. **3D Stereo Depth Fusion + `KinectST-OccNet v7`:** Samples exact calibrated Kinect depth inside your semantic person mask (excluding foreground furniture masks from async iGPU `YOLO11-Seg`). Whenever any limb is occluded behind a chair, blanket, or torso, our 48-frame causal graph-transformer (`KinectST-OccNet v7`) predicts its 3D trajectory cleanly.
4. **120.0 Hz Predictive Output:** Runs an anisotropic `OneEuroAniso` filter (preserving subtle `0.3–5 Hz` breathing, shoulder shrugs, and head tilts while locking quiet feet to the floor) and publishes 20-joint 6-DOF poses at a rock-steady **120.0 Hz** to Amethyst VR, VRChat OSC, UDP JSON, or your Python app.

---

## 3. Step-by-Step Setup (Windows 10 / 11 + Amethyst VR)

### Step 1: Bind WinUSB Driver (One Time — Keeps Kinect Microphone Working!)
1. Plug your Xbox 360 Kinect (`Model 1414` or `1473`) into a USB 2.0 or USB 3.0 port (with its external 12 V power adapter plugged in).
2. Download and run [Zadig](https://zadig.akeo.ie/).
3. Click **Options → List All Devices**, select **ONLY `Xbox NUI Camera`** (`VID 045E`, `PID 02AE`), choose **`WinUSB`**, and click **Replace Driver**.
4. **Keep the Kinect 4-Microphone Array Working:**
   - **Do NOT replace `Kinect USB Audio` (`PID 02BB` / `MI_02`)** — leave it on Windows's built-in `usbaudio` driver so `Microphone Array (Kinect USB Audio)` works natively in Windows, Discord, VRChat, and OBS at the same time as `129 Hz` Kononect tracking!
   - If you already have Microsoft Kinect Runtime v1.8 installed, leave `Xbox Kinect Audio` (`PID 02AD`) untouched so it auto-boots; if you do **not** have the Microsoft Kinect SDK (or if `PID 02AD` was bound to WinUSB/libusbK), run **`kononect-mic --fetch --boot`** (or `python -m kononect.audio_mic --fetch --boot`) once to cache official `audios.bin` locally — Kononect will then automatically boot the microphone array in volatile RAM (`~46 ms`, zero flash writes) on every launch!

### Step 2: Run the One-Click Installer
Clone or download `phystools/kononect` and double-click **`install.bat`** (or run `.\install.ps1` in PowerShell):
- Creates a clean `.venv` and installs all Python dependencies.
- Downloads verified FP16 ONNX weights from GitHub Releases (`--preset balanced` by default; pass `-Preset mocap` or `-Preset all` for `ViTPose++-Base` + `YOLO11s-Seg`).
- Inspects your Kinect firmware; if Model `1473` stock `CRC 0xC155` is detected, offers a safe 1-click Bank B `bulk_3072_v3` upgrade (automatically saving a full 1 MiB backup to `firmware_backups/` first!).
- Auto-detects Amethyst and installs [**`phystools/kononectplugin`**](https://github.com/phystools/kononectplugin).

### Step 3: Launch!
- **For VR Gaming (Amethyst):** Double-click **`launch_amethyst.bat`**, then open Amethyst and enable **`Kinect 1473 Turbo (120Hz)`**.
- **For Live 2D + 3D Visual Preview:** Double-click **`launch_viewer.bat`**. Press `N` to cycle Near Mode, `O` to test synthetic occlusion recovery, `S` to save a screenshot, or `Q` to exit cleanly.

---

## 4. Python SDK Tutorials

### Tutorial A: Check Your Auto-Detected GPU & Run a Quick Roofline Benchmark
```bash
kononect-bench --iters 60
```
Or in Python:
```python
import kononect

gpu = kononect.detect_gpu_profile()
print(gpu.summary())
res = kononect.benchmark_gpu("vitpose-plus-small", iters=60)
print(f"{res['backend_used']}: {res['mean_ms']:.2f} ms ({res['throughput_hz']:.1f} Hz)")
```

### Tutorial B: Stream 3D Skeletons from Modded Kinect 1473
```python
import kononect

with kononect.KinectCamera(profile="extreme", range_mode="near", dynamic_roi=True) as cam:
    with kononect.BodyTracker(quality="auto", gpu="auto") as tracker:
        for pkt in cam.stream():
            skel = tracker.step(pkt, camera=cam)
            if skel.active:
                pelvis_xyz = skel.joints_3d[18]   # [X right, Y up, Z forward] in meters
                l_hand_xyz = skel.joints_3d[9]
                print(f"Pelvis={pelvis_xyz.round(3)} | L-Wrist={l_hand_xyz.round(3)} | {pkt.rgb_fps:.1f}+{pkt.depth_fps:.1f}Hz")
```

### Tutorial C: Use Kononect With Any Other Camera (Webcam / RealSense / Video)
You do **not** need a Kinect to use Kononect's multi-vendor GPU `BodyTracker`:
```python
import cv2
import kononect

cap = cv2.VideoCapture(0)
with kononect.BodyTracker(quality="balanced", gpu="auto") as tracker:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        skel = tracker.process_rgbd(frame, depth_m=None)
        if skel.active:
            for u, v in skel.joints_2d.astype(int):
                cv2.circle(frame, (u, v), 4, (60, 255, 100), -1)
        cv2.imshow("Kononect Webcam Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
```

---

## 5. Choosing Your Quality & Hardware Preset

| Need | Recommended Command | Typical Overhead (RX 6800S / Mid-Range GPU) |
|---|---|---|
| **VR Gaming (Best Balance)** | `kononect-track --amethyst --quality balanced --hw-profile extreme` | `~4.9%` CPU, `~9.5–20%` dGPU, `584 MB` RAM |
| **Heavy VR Titles (Min GPU)** | `kononect-track --amethyst --quality eco --hw-profile max` | `~5.2%` CPU, `~9.5–14%` dGPU (`<=40 Hz` cap) |
| **Max Mocap / Complex Poses** | `kononect-track --amethyst --quality mocap --hw-profile extreme` | `~3.3%` standby / `~40%` active dGPU (`ViTPose++-Base`) |
| **Dynamic High-Hz Seated/Crouched** | `kononect-track --amethyst --hw-profile extreme --dynamic-roi` | `127–184+ Hz` auto-adapting depth ROI (`17 ms` switch) |

---

## 6. Troubleshooting & Safe Recovery

- **Diagnostic Logs (for bug reports / latency troubleshooting):**
  - **Amethyst Daemon (`launch_amethyst.bat`):** `%LOCALAPPDATA%\Kononect\logs\amethyst_tracker.log` (GPU/backend diagnostics, periodic FPS/ms/E2E latency telemetry, and crash stack traces).
  - **Kononect Studio (`KononectStudio-Windows-x64.exe`):** `%LOCALAPPDATA%\Kononect\logs\studio_worker.log`.
  - **Amethyst App Logs:** `%LOCALAPPDATA%\Amethyst\Logs\` (if you see extra smoothness lag inside VR, check Amethyst's **Tracking Filters / Low-Pass Smoothing** slider).
- **Kinect won't open via libusb:** Confirm `Xbox NUI Camera` is bound to `WinUSB` in Zadig and no other app (Xbox SDK, Amethyst Kinect-360 stock plugin, or another `kononect-track` instance) holds the device.
- **Want to revert to stock Microsoft firmware:** Run `kononect-flash --restore firmware_backups\kinect_1473_stock_bankB_crcC155_*.bin`.
- **Unsupported Kinect (`1414` / `1517`):** Run `grab_firmware.bat` (100% read-only) and open an issue with the generated redacted `.zip` bundle.
- **Next Reading:** Dive deeper in [**Advanced Engineering & Porting Guide**](ADVANCED_GUIDE.md) or inspect all measurements in [**Benchmarks & Roofline Analysis**](BENCHMARKS.md).
