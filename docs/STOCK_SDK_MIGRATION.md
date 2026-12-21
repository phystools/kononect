# Migrating & Converting from Stock Kinect & RGB-D SDKs

This guide provides **1-to-1 migration paths, driver transition steps, coordinate-frame mappings, and drop-in code replacements** for moving existing applications from legacy stock SDKs onto **Kononect v2.0** (`126.9–129.2 Hz` full-VGA `Bayer8Z + Depth16Z`, `0.32–0.40 m` Optical Near Mode, `17 ms` Dynamic ROI, and multi-vendor GPU 3D mocap).

---

## 1. Before You Migrate: Driver & Firmware Transition

Stock Microsoft Kinect SDK 1.8 uses Microsoft's proprietary kernel driver (`KinectSensor.sys`), whereas Kononect communicates directly over High-Speed USB 2.0 BULK via **WinUSB** (`libusb-1.0`).

| Migration Step | Reversible? | How To Do It |
|---|---|---|
| **1. Driver Switch (`KinectSensor.sys → WinUSB`)** | **100% Reversible** (Device Manager → Roll Back / Uninstall Driver) | Open [Zadig](https://zadig.akeo.ie/) → *Options → List All Devices* → select **`Xbox NUI Camera`** (`VID_045E&PID_02AE`) → pick **`WinUSB`** → *Replace Driver*. |
| **2. Firmware Upgrade (`Stock ISO → bulk_3072_v3`)** | **100% Brick-Proof Reversible** (`kononect-flash --restore ...`) | Run `kononect-flash --install`. Saves a full 1 MiB SPI backup first, patches **Bank B (`0x060000`) only**, and leaves Factory Bank A (`0x010000`) untouched. |
| **3. Return to Stock Microsoft SDK 1.8 Anytime** | **Yes (< 15 seconds)** | Run `kononect-flash --restore firmware_backups\kinect_1473_stock_bankB_crcC155_*.bin`, then uninstall the WinUSB device in Device Manager and replug. |

---

## 2. Converting from `libfreenect` (Python / C)

### Option A: 1-Line Drop-In Replacement (`kononect.compat`)
Keep your existing `sync_get_video()` / `sync_get_depth()` call sites completely unchanged and jump immediately from `30 Hz` ISO to **`71.2 FPS` RGB + `55.7 FPS` Depth (`126.9 Hz`)**:

```python
# BEFORE (Stock libfreenect — 30 Hz ISO, 0.80 m min range)
# import freenect

# AFTER (Kononect v2.0 — 126.9 Hz full-VGA Bayer8Z + Depth16Z + 0.40 m Near Mode!)
from kononect import compat as freenect

try:
    rgb, ts_rgb = freenect.sync_get_video()                          # (480, 640, 3) uint8 RGB
    depth_mm, ts_dep = freenect.sync_get_depth(format=freenect.DEPTH_MM)  # (480, 640) uint16 mm
finally:
    freenect.sync_stop()  # Cleanly ramps PLL back to stock 240 MHz
```

### Option B: Native Kononect Streaming API (Zero-Copy + Dynamic ROI + 3D Tracker)
```python
import kononect

with kononect.KinectCamera(profile="extreme", range_mode="near", dynamic_roi=True) as cam:
    with kononect.BodyTracker(quality="auto", gpu="auto") as tracker:
        for pkt in cam.stream():
            skel = tracker.step(pkt, camera=cam)
            # pkt.rgb_bgr: (480, 640, 3) uint8 | pkt.depth_m: (480, 640) float32 meters
            # skel.joints_3d: (20, 3) metric 3D | skel.states: 'VISIBLE' | 'RAY_SOLVED' | 'OCCLUDED'
```

---

## 3. Converting from Microsoft Kinect for Windows SDK 1.8 (`NuiSensor` / C# / C++ / PyKinect)

### Concept & API Mapping

| Microsoft Kinect SDK 1.8 | Kononect v2.0 Equivalent | Upgrade Gained |
|---|---|---|
| `INuiSensor::NuiInitialize(...)` | `kononect.KinectCamera(profile="extreme")` | `60 Hz → 126.9–129.2 Hz` full-VGA |
| `NUI_IMAGE_STREAM_FLAG_ENABLE_NEAR_MODE` *(Kinect for Windows only — locked out on Xbox 360 1473!)* | `range_mode="near"` (`0.40 m`) / `"ultra_near"` (`0.32 m`) | **Hardware Optical Near Mode unlocked on Xbox 360 1473** via `MT9M001 Reg 0x02` |
| `NuiSkeletonGetNextFrame(...)` (`30 Hz` CPU RF) | `kononect.BodyTracker` → `kononect.compat.to_nui_skeleton_frame(skel)` | **`120.0 Hz`** GPU `ViTPose++` + `KinectST-OccNet v7` (`-98.7%` L/R collapses!) |
| `NUI_SKELETON_POSITION_TRACKED / INFERRED / NOT_TRACKED` | `NuiTrackingState.TRACKED / INFERRED / NOT_TRACKED` | Exact 1-to-1 enum parity |
| `NuiImageGetColorPixelCoordinatesFromDepthPixel(...)` | `kinect_turbo_capture.rgb_to_depth_pixel(u, v, z_m, pkt.dcol)` | Calibrated stereo projection accounting for Near Mode `dCol` |
| C# / Unity / Native Windows Consumer | `Local\Kinect1473AmethystV1` Shared Memory or `UDPSkeletonSink` / `OSCSkeletonSink` | Lock-free `< 40 µs` IPC at `120.0 Hz` with zero Python embedding |

### Exact 20-Joint Conversion Example (`NuiSkeletonFrame`)
Kononect uses **the exact same right-handed metric coordinate system as Microsoft Kinect SDK 1.8** (`+X` right, `+Y` up, `+Z` forward away from sensor, meters). Use `kononect.compat.to_nui_skeleton_frame(skel)` for exact `NUI_SKELETON_POSITION_INDEX` (`0..19`) ordering:

```python
import kononect
from kononect.compat import NuiSkeletonPosition, NuiTrackingState, to_nui_skeleton_frame

with kononect.KinectCamera(profile="extreme", range_mode="near") as cam:
    with kononect.BodyTracker(quality="auto", gpu="auto") as tracker:
        for pkt in cam.stream():
            nui = to_nui_skeleton_frame(tracker.step(pkt, camera=cam))
            if nui.tracked:
                hip = nui.positions_xyz[NuiSkeletonPosition.HIP_CENTER]
                l_foot = nui.positions_xyz[NuiSkeletonPosition.FOOT_LEFT]
                st = nui.tracking_states[NuiSkeletonPosition.FOOT_LEFT]
                print(f"Hip={hip.round(3)} | L-Foot={l_foot.round(3)} ({st.name})")
```

### Joint Index Translation Table (`NUI 0..19` ↔ `Kononect 0..19`)

| NUI 1.8 Index | NUI 1.8 Enum | Kononect Joint | Kononect Index |
|---:|---|---|---:|
| `0` | `HIP_CENTER` | `pelvis` | `18` |
| `1` | `SPINE` | `spine` | `19` |
| `2` | `SHOULDER_CENTER` | `neck` | `17` |
| `3` | `HEAD` | `nose` / 5-pt head | `0` |
| `4 / 8` | `SHOULDER_LEFT / RIGHT` | `l_shoulder / r_shoulder` | `5 / 6` |
| `5 / 9` | `ELBOW_LEFT / RIGHT` | `l_elbow / r_elbow` | `7 / 8` |
| `6 / 10` | `WRIST_LEFT / RIGHT` | `l_wrist / r_wrist` | `9 / 10` |
| `7 / 11` | `HAND_LEFT / RIGHT` | `l_hand / r_hand` (or wrist) | `extra[4/5]` / `9,10` |
| `12 / 16` | `HIP_LEFT / RIGHT` | `l_hip / r_hip` | `11 / 12` |
| `13 / 17` | `KNEE_LEFT / RIGHT` | `l_knee / r_knee` | `13 / 14` |
| `14 / 18` | `ANKLE_LEFT / RIGHT` | `l_ankle / r_ankle` | `15 / 16` |
| `15 / 19` | `FOOT_LEFT / RIGHT` | `l_toe / r_toe` (or ankle) | `extra[0/2]` / `15,16` |

---

## 4. Converting from OpenNI / SensorKinect / NiTE

Replace `xn::Context` + `ImageGenerator` + `DepthGenerator` with `kononect.compat.OpenNICompatContext`:

```python
from kononect.compat import OpenNICompatContext

with OpenNICompatContext(profile="extreme", range_mode="near", dynamic_roi=True) as ctx:
    pkt = ctx.wait_and_update_all()
    rgb = ctx.get_image_map()         # (480, 640, 3) uint8 RGB @ 71.2 FPS
    depth_mm = ctx.get_depth_map_mm() # (480, 640) uint16 mm @ 55.7-115 FPS
```

---

## 5. Converting from Stock Amethyst Kinect 360 (`plugin_Kinect360`) / K2VR

| Step | Stock `plugin_Kinect360` | Kononect v2.0 + `phystools/kononectplugin` |
|---|---|---|
| **Driver** | Microsoft Kinect Runtime 1.8 (`30 Hz` ISO) | WinUSB (`Zadig`) + Bank B `bulk_3072_v3` (`126.9 Hz`) |
| **Amethyst Plugin** | `Kinect for Xbox 360` (disable in Amethyst Devices) | **`Kinect 1473 Turbo (120Hz)`** (auto-installed by `install.bat`) |
| **Tracking Runtime** | `30 Hz` CPU random-forest, loses skeleton behind chairs/blankets | `launch_amethyst.bat` (`120.0 Hz` SHM, `4.9%` CPU, `0%` dGPU Seg, `KinectST-OccNet v7`) |
| **Calibration** | Standard Amethyst playspace calibration | Identical Amethyst playspace calibration — zero SteamVR re-binding needed! |

---

## 6. Converting from Intel RealSense (`pyrealsense2`), Azure Kinect (`pyk4a`), Orbbec, or MediaPipe

Kononect's `BodyTracker` is **100% camera-agnostic** — keep your existing sensor SDK and feed `(rgb_bgr, depth_m)` directly into `tracker.process_rgbd()`:

```python
import pyrealsense2 as rs
import numpy as np
import kononect

pipe = rs.pipeline()
pipe.start()
align = rs.align(rs.stream.color)

with kononect.BodyTracker(quality="auto", gpu="auto") as tracker:
    try:
        while True:
            frames = align.process(pipe.wait_for_frames())
            rgb_bgr = np.asanyarray(frames.get_color_frame().get_data())
            depth_m = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * 0.001
            skel = tracker.process_rgbd(rgb_bgr, depth_m=depth_m)
            if skel.active:
                print(skel.joints_3d[18], skel.states[15], skel.states[16])
    finally:
        pipe.stop()
```
