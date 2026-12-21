---
title: "Multikonnect (Multi-Kinect & PS3 Eye)"
description: "Heterogeneous multi-camera 3D tracking fusing multiple Kinects (Model 1414 & 1473 in RGB-D / Depth-Only) with native 60-187 Hz WinUSB PlayStation 3 Eyes."
---

**Multikonnect** extends Kononect beyond single-camera depth tracking into a **true 360° occlusion-proof multi-camera optical-mocap engine** that fuses arbitrary combinations of:

- **Xbox 360 Kinect Model `1473` (`PS1080A6` + `MT9M114`)** and **Model `1414` (`PS1080` + `MT9M112`)** in **`RGB-D`**, **`Depth-Only`**, or **`RGB-Only`** modes (multiple Kinects addressed deterministically by `device_index`, USB `bus`/`address`, or `serial`).
- **Sony PlayStation 3 Eye (`VID 0x1415, PID 0x2000`, `OV534` USB bridge + `OV7720` CMOS)** in **`RGB-Only`** mode via Kononect's **native zero-driver WinUSB / `libusb-1.0` RAW8 Bayer bulk driver** (`60–75 Hz` VGA / `125–187 Hz` QVGA — no proprietary CL-Eye driver needed!) with seamless automatic fallback to OpenCV DirectShow / CL-Eye / Linux `gspca_ov534`.
- **Any UVC Webcam / Intel RealSense / Orbbec / Azure Kinect / Recorded Stream** via `UVCCameraNode` or `CallbackCameraNode`.

---

## 1. Live Hardware-Verified Multikonnect Benchmarks

Measured directly on real hardware (Windows 11, Xbox 360 Kinect `1473` + Sony PlayStation 3 Eye `OV7720` `ID=0x7721` sharing a **single USB 2.0 hub** via Zadig WinUSB):

| Configuration | Mode / Resolution | Verified Real Hardware FPS | Inter-Cam Skew / Loss | Notes |
|---|---|---:|---|---|
| **PS3 Eye Standalone (VGA 60)** | `640×480` RAW8 Bayer (`GRBG`) | **`59.1 FPS`** (`obs=58.0`) | `0` drop | Native WinUSB `OV534` bulk (`~18 MB/s`) |
| **PS3 Eye Standalone (VGA 75)** | `640×480` RAW8 Bayer (`GRBG`) | **`70.4 FPS`** (`obs=68.0`) | `0` drop | Full VGA with hardware AE/manual exposure |
| **PS3 Eye Standalone (QVGA 125)** | `320×240` RAW8 Bayer (`GRBG`) | **`124.9 FPS`** (`got=124.5`) | `0` drop | Ultra-low `~9.6 MB/s` USB bandwidth |
| **PS3 Eye Standalone (QVGA 187)** | `320×240` RAW8 Bayer (`GRBG`) | **`187.4 FPS`** (`got=185.4`) | `0` drop | True `5.3 ms` frame period for fast kicks/punches! |
| **Simultaneous Multikonnect Rig (Shared Hub!)** | **Kinect 1473 (`ultra` `504 MHz` RGB-D)** + **PS3 Eye (`320×240 @ 125 Hz`)** | **`60.9` RGB8Z + `55.6` Depth16Z + `124.9` PS3 Eye = `241.4 Hz` combined!** | **`3.94 ms` max skew** (`0` depth loss!) | Both cameras streaming simultaneously on **one shared USB hub** (`~28 MB/s` total)! |

> **USB Hub Tip:** Because Kononect compresses Kinect streams (`Bayer8Z` `-24%`, `Depth16Z` `-76%`) and streams the PS3 Eye in **8-bit RAW Bayer** (half the bandwidth of YUYV!), a single modded Kinect (`ultra` `504 MHz`) + 1–2 PS3 Eyes (`320×240 @ 125 Hz`) fit comfortably on **one USB hub** (`~28–37 MB/s`). For **2+ full-VGA Kinects** or **3+ full-VGA PS3 Eyes**, either place secondary Kinects in **`modality="depth"`** (`Depth-Only` cuts USB traffic by `> 60%`) or split across separate xHCI USB root controllers.

---

## 2. System Architecture & Modality Fusion

```mermaid
flowchart LR
    K1["Kinect 1473 / 1414 #1<br/>RGB-D (117-129 Hz)<br/>Bayer8Z + Depth16Z"] --> SYNC["MultikonnectRig<br/>Exposure-Midpoint Soft-Sync<br/>(3.9 ms skew)"]
    K2["Kinect #2 (Optional)<br/>Depth-Only (56-123 Hz)<br/>Zero RGB USB Load"] --> SYNC
    P1["PlayStation 3 Eye #1..N<br/>RGB-Only (60-187 Hz)<br/>Native WinUSB OV534 RAW8"] --> SYNC
    SYNC --> POSE["Auto-Detected Multi-Vendor GPU<br/>2D Pose Inference (RGB / RGB-D Views)<br/>Chrono-ROCm / TensorRT / CUDA / DML"]
    POSE --> SOLVE["MultikonnectSolver3D<br/>Huber IRLS Plucker Rays + Metric Depth-Z<br/>+ Depth-Only Surface & Free-Space Check"]
    SOLVE --> FILT["20-Joint Regional OneEuroAniso<br/>+ Online Bilateral Bone Lengths<br/>+ 120 Hz Critically-Damped Rollout"]
    FILT --> OUT["Amethyst SHM | VRChat OSC | UDP | SDK"]
```

### How Each Modality Contributes (`CameraModality`)
1. **`CameraModality.RGBD` (Kinect 1414/1473, RealSense, Azure, Orbbec):**
   - Contributes **calibrated 2D Plücker rays** `(o_k, d_k, conf_k)` AND **metric 3D depth anchors** `p_3D` (locking exact real-world scale in meters automatically!).
2. **`CameraModality.RGB` (PlayStation 3 Eye `60–187 Hz`, UVC Webcams):**
   - Contributes **calibrated 2D Plücker rays** from orthogonal side/rear angles. Even **3× PS3 Eyes with ZERO Kinects** triangulate exact metric 3D skeletons (`< 2.5 mm` verified in unit tests)!
3. **`CameraModality.DEPTH` (Secondary Kinect with `stream_rgb=False`):**
   - Disables EP1 RGB completely on USB (`stream_rgb=False`) to save `> 60%` USB bandwidth and `0 ms` GPU pose cost.
   - Refines fused 3D joints against the real metric depth surface (pulling weak/occluded joints onto observed 3D geometry) and performs a **free-space consistency check** (down-weighting any hallucinated joint floating in empty air!).

### Severe-Occlusion & Limb-Swap Immunity (Huber IRLS)
`MultikonnectSolver3D` minimizes the joint Huber-weighted geometric objective in World meters:

$$\min_{X \in \mathbb{R}^3} \sum_{k \in \mathcal{V}_{\text{ray}}} \rho_{\delta}\!\left(\frac{\|(I - d_k d_k^\top)(X - o_k)\|}{\sigma_{\text{ray},k}}\right) + \sum_{m \in \mathcal{V}_{\text{depth}}} \rho_{\delta}\!\left(\frac{\|X - p_{3\text{D},m}\|}{\sigma_{z,m}}\right)$$

When one camera mistakes a left wrist for a right wrist under severe occlusion (`+180 px` corruption), the remaining cameras outvote it and Huber IRLS automatically shrinks the corrupted view's weight to near zero (`< 15 mm` 3D error verified in `tests/test_multikonnect_v3.py`).

---

## 3. Setting Up PlayStation 3 Eyes on Windows / Linux

### Option A — Native Zero-Driver WinUSB (`backend="libusb"`, Recommended on Windows!)
1. Plug in your PlayStation 3 Eye(s) (`VID_1415&PID_2000`, `USB Camera-B4.09.24.1`).
2. Open **[Zadig](https://zadig.akeo.ie/)** → *Options → List All Devices* → select **`USB Camera-B4.09.24.1`** → driver **`WinUSB`** → **Install / Replace Driver**.
3. Verify immediately with:
   ```powershell
   kononect-multikonnect --list
   ```
   You should see both your Kinect(s) and PS3 Eye(s) listed with deterministic `(bus, address, device_index)` IDs!

### Option B — OpenCV DirectShow / CL-Eye / Linux `gspca_ov534` (`backend="uvc"`)
If you already have the **CL-Eye Driver** (Windows) or standard kernel **`gspca_ov534`** (Linux), `PS3EyeNode(..., backend="auto")` automatically falls back to OpenCV DirectShow/V4L2 if WinUSB isn't bound!

---

## 4. 60-Second Extrinsic Calibration (`kononect-calibrate`)

### Workflow 1: Zero-Prop Walk-Around Calibration (`--mode person`, Default!)
```powershell
# Stand/wave your arms in front of both cameras — zero props or rulers needed!
# [SPACE] start/pause | [M] switch Person/Wand | [C] solve now | [R] reset | [Q] done
kononect-calibrate `
  --cam kinect:0:rgbd:ultra `
  --cam ps3eye:0:640x480@50 `
  --mode person --samples 180 `
  --out multikonnect_rig.json
```

### Workflow 2: Bright Flashlight / LED Wand (Anchored to Kinect Metric Depth)
```powershell
kononect-calibrate `
  --cam kinect:0:rgbd:ultra `
  --cam ps3eye:0:640x480@50 `
  --mode wand --samples 60 `
  --out multikonnect_rig.json
```

### Workflow 3: Printed Checkerboard
```powershell
kononect-calibrate `
  --cam kinect:0:rgbd:ultra `
  --cam ps3eye:0:640x480@50 `
  --mode checkerboard --board-cols 9 --board-rows 6 --square-m 0.025 `
  --out multikonnect_rig.json
```

### Self-Healing Automatic Background Recalibration (Camera-Bump Protection!)
Enabled by default inside `MultikonnectTracker(auto_recalibrate=True)` and `kononect-multikonnect` (disable via `--no-auto-recalibrate`):
- Continuously monitors the **median** reprojection residual across jointly visible high-confidence landmarks (immune to single-joint occlusion or limb swaps!).
- If you **accidentally bump a camera** (coherent shift `>= 24 px`), Multikonnect immediately down-weights the bumped camera (`0.05×`) so live `120 Hz` Amethyst tracking never glitches, collects `48` fresh spatially diverse 3D↔2D pairs from your natural motion in `~2–3 s`, solves `solvePnPRansac` + Huber LM on a **non-blocking background thread**, verifies strict geometry/inlier sanity gates, atomically commits the healed `SE(3)` pose, and auto-saves the updated `multikonnect_rig.json`!
- Press **`[R]`** anytime in the live `--viewer` HUD to trigger instant non-blocking background recalibration manually.

---

## 5. Launching Live 120 Hz Multikonnect Tracking

### CLI (`kononect-multikonnect`)
```powershell
# 1x Modded Kinect (RGB-D) + 1x PlayStation 3 Eye (125 Hz QVGA) -> 120 Hz Amethyst VR!
kononect-multikonnect `
  --cam kinect:0:rgbd:ultra `
  --cam ps3eye:0:320x240@125 `
  --calibration multikonnect_rig.json `
  --amethyst

# 2x Modded Kinects (1473 RGB-D + 1414 Depth-Only) + 2x PS3 Eyes -> VRChat OSC!
kononect-multikonnect `
  --cam kinect:0:rgbd:extreme `
  --cam kinect:1:depth:ultra `
  --cam ps3eye:0:640x480@60 `
  --cam ps3eye:1:640x480@60 `
  --calibration multikonnect_rig.json `
  --osc 127.0.0.1:9000
```

### Python SDK (`kononect.multikonnect`)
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
        skel = tracker.step()
        if skel.active:
            amethyst.publish(skel)
```
