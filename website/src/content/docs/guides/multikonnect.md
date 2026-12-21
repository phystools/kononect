---
title: "Multikonnect (Multi-Kinect, PS3 Eye & Webcams)"
description: "Heterogeneous multi-camera 3D tracking fusing Kinects (1414/1473 with IR anti-interference sync), 60-187 Hz PlayStation 3 Eyes, and any USB/network webcam."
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
- Continuously monitors the **median** reprojection residual across jointly visible high-confidence landmarks (with L/R-swap immunity so 360° spins never falsely trigger a bump!).
- If you **accidentally bump a camera**, Multikonnect immediately down-weights the bumped camera (`0.05×`) so live `120 Hz` Amethyst tracking never glitches, collects spatially diverse 3D↔2D pairs from your natural motion, solves **Hybrid 2D-2D Essential Matrix + Metric Depth Scale + Huber LM** on a **non-blocking background thread** (auto-detecting PS3 Eye blue-dot `75°` vs red-dot `56°` lens rings and generic webcam FOVs!), atomically commits the healed `SE(3)` pose, and auto-saves the updated `multikonnect_rig.json`!
- Press **`[R]`** anytime in the live `--viewer` HUD to trigger instant non-blocking background recalibration manually.

---

## 5. Universal Webcam & Phone / Network Camera Support

Multikonnect works with **any standard USB webcam, laptop webcam, DSLR capture card, or phone IP camera** alongside (or without) Kinects and PS3 Eyes:
- Automatically negotiates hardware **`MJPG`** compression so USB webcams unlock full `30–60+ FPS` instead of stalling in uncompressed YUY2.
- Queries the real negotiated capture resolution (`640×480`, `1280×720`, `1920×1080`) and scales pinhole intrinsics automatically.
- Run `kononect-multikonnect --list` to discover all connected Kinects, PS3 Eyes, and UVC webcams with ready-to-copy `--cam` specs!

```powershell
# Kinect 1473 + ANY USB Webcam (index 0 at 1280x720@60, optional :flip or :fov78):
kononect-multikonnect --cam kinect:0:rgbd:ultra --cam webcam:0:1280x720@60 --viewer --amethyst

# Kinect 1473 + Spare Phone Camera (DroidCam / IP Webcam RTSP/HTTP stream):
kononect-multikonnect --cam kinect:0:rgbd:ultra --cam http://192.168.1.42:8080/video --viewer
```

---

## 6. Multi-Kinect Structured-Light IR Interference & Synchronization

Every Xbox 360 Kinect (`1414` and `1473`, PrimeSense `PS1080`) projects an identical unmodulated **830 nm infrared speckle pattern** through a diffractive optical element (DOE). When two depth-enabled Kinects illuminate the same body surface simultaneously, their dot patterns superpose and break the PS1080 ASIC's `9×9` block-matching correlator — producing black depth holes (`z = 0`) and depth noise.

Kononect provides **five proven anti-interference strategies** plus an automatic geometric overlap analyzer (`analyze_kinect_ir_overlap`) and hardware TDM coordinator (`MultiKinectSyncCoordinator` / `--kinect-sync`):

| Strategy | CLI / Setup | Depth FPS / Kinect | Hardware Cost | Best Use Case |
|---|---|---:|---|---|
| **1. Primary RGB-D + Secondary RGB-Only** *(Recommended)* | `--cam kinect:0:rgbd:ultra --cam kinect:1:rgb:ultra` | Primary `56–129 Hz`, Secondary `RGB 30–72 Hz` (laser OFF!) | **\$0** | **Best zero-mod multi-Kinect setup!** Zero IR interference, `-50%` USB bandwidth (2 Kinects can share one controller!), and `~1–2 cm` wide-baseline stereo triangulation! |
| **2. Opposite-Facing (`120°–180°` Back-to-Back)** | `--kinect-sync opposite` | **100% Full Simultaneous Depth** | **\$0** | Front Kinect + Rear Kinect facing opposite sides of the user. Because the human body is opaque to 830 nm IR, the two laser patterns never overlap on your body! |
| **3. Software TDM Laser Gating (`PS1080 0x0006` + `0x0105=0`)** | `--kinect-sync tdm` | `~11 Hz` clean depth each (2 Kinects); **Full 30–60 Hz RGB on all!** | **\$0** | Side-by-side (`<115°`) dual-depth capture without hardware mods. Disarms PS1080 `0x0105` LDP safety latch and round-robins `0x0006` depth emitters in `45 ms` slots. |
| **4. "Shake 'n' Sense" Micro-Vibration** *(Butler et al., MSR UIST 2012)* | `--kinect-sync shake_n_sense` + `$2` DC pager motor on foam mount | **100% Full Simultaneous Depth** | **~\$2/Kinect** | Lightly vibrating each Kinect chassis keeps its own rigidly coupled projector+IR pattern sharp while motion-blurring *other* Kinects' speckle patterns into flat background light! |
| **5. Mechanical Slotted Rotor / Optical Shutter** *(TU Braunschweig)* | External shutter + `0x0105=0x00` safety bypass | `15 Hz` each | DIY motor | Synchronized physical shutter alternating projectors while `write_reg(0x0105, 0x00)` prevents LDP laser shutdown. |

> **USB 2.0 Bandwidth Rule for Multi-Kinect:** Two simultaneous `RGB-D` Kinects (`~24 MB/s` each) saturate a single USB 2.0 host controller (`~35 MB/s` usable). Plug a second `RGB-D` Kinect into a **separate USB root controller** — OR set the secondary Kinect to **`rgb`** or **`depth`** (`Depth16Z` lossless uses only `~7 MB/s`!) so both fit comfortably on one hub.

---

## 7. Biomechanical Sanity Checker & Verified v3.2 60-Second Stress-Test Gains

Multikonnect v3.2 adds a **<0.15 ms `BiomechanicalSanityChecker`** (`kononect.multikonnect.biomechanics`) plus **multi-view epipolar L/R swap disambiguation**, **anatomical joint-center depth offset + 2-ray depth-bleed gating**, **non-blocking async iGPU `YOLO11n-Seg`**, and **smart-gated `KinectST-OccNet v7`**.

Every gain below was verified end-to-end (fresh un-cached replay, causal calibration on `0–10 s` only, blind evaluation on `10–60 s`) on a real `1,780`-frame (`60.0 s`) Kinect `1473` + closet-mounted PS3 Eye recording covering walking, `360°` spins, floor crouching, chair occlusions, and high leg kicks:

| Metric (`1,780` Real Frames, Un-Cached) | Baseline v3.0 | **Multikonnect v3.2** | Change |
|---|---:|---:|---|
| **Live Fusion Loop Throughput** | `31.4 ms` (`31.8 Hz`, p95 `50.3 ms`) | **`21.1 ms` (`47.4 Hz`, p95 `26.6 ms`)** | **`+49%` faster (`-47%` p95 spike!)** |
| **Secondary (`ps3eye0`) Median Reproj** | `16.01 px` | **`11.39 px`** (`9.7 px` in Occlusion!) | **`-28.9%`** (`-36%` Occlusion) |
| **3D Foot Reproj (`ps3eye0`)** | `9.45 px` | **`8.31 px`** | **`-12.1%`** |
| **3D Bone Rigidity (All 19 Bones)** | `32.9 mm` (p95 `94.9 mm`) | **`16.1 mm`** (p95 **`49.9 mm`**) | **`-51.1%` (2.0× more rigid!)** |
| **3D Shin Rigidity (Knees → Ankles)** | `36.6 mm` (p95 `90.9 mm`) | **`22.8 mm`** (p95 **`52.7 mm`**) | **`-37.7%`** |
| **Background Z-Spikes (`> 80 cm`)** | `64` | **`0`** | **`-100.0%` eliminated!** |
| **Bilateral L/R Collapses** | `262` | **`105`** (`261` single-cam swaps fixed) | **`-59.9%`** |
| **3D Teleport Jumps (`> 20 cm`)** | `1,067` | **`621`** (`Fast: 67 → 13`, `-81%`!) | **`-41.8%`** |
| **False Camera-Bump Triggers (60 s)** | — | **`0`** (`LOCKED` 100%) | **Zero false triggers** |

---

## 8. Launching Live 120 Hz Multikonnect Tracking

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
