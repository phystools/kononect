---
title: "v3.0 Roadmap: Multi-Kinect & PS3 Eye Fusion"
description: "Heterogeneous multi-camera 3D skeletal tracking combining multiple modded Kinects (RGB-D / Depth-only) with 75-187 Hz PlayStation 3 Eye RGB cameras."
---

**Target Release:** `Kononect v3.0`  
**Core Goal:** Eliminate 360° back-turning ambiguity and severe single-view occlusion completely by fusing **arbitrary mixtures of cameras** — multiple modded Xbox 360 Kinects (`RGB-D` or `Depth-Only`), ultra-high-Hz **PlayStation 3 Eye (`OV7720` / `OV534`, `640×480 @ 60–75 Hz` or `320×240 @ 125–187 Hz`)** cameras (`RGB-Only`), Intel RealSense / Orbbec sensors, and standard UVC webcams — into a single unified **120–240 Hz 3D global skeleton**.

---

## 1. Why Heterogeneous Multi-Camera + PS3 Eye?

A single front-facing Kinect 1473 (`127–184 Hz` + `KinectST-OccNet v7`) already achieves `< 1 mm` quiet jitter and `-98.7%` collapse reduction, yet physical single-view geometry has an irreducible blind spot: when you turn 180° away from the sensor or curl tightly behind furniture, the back side of your body is optically invisible from a single viewpoint.

Pairing **1–2 modded Kinects** (providing metric scale & direct 3D depth) with **2–6 inexpensive PlayStation 3 Eye cameras** (providing `60–187 Hz` low-latency RGB from orthogonal angles) unlocks **true optical-mocap-studio 360° coverage for under \$40 in hardware**:

| Sensor Class | Input Modality | Native Rate | Role in Kononect v3.0 Multi-View Rig |
|---|---|---:|---|
| **Modded Xbox 360 Kinect 1473** (1–4×, separate USB host controllers) | **RGB-D** (`Bayer8Z` + `Depth16Z`) or **Depth-Only** | `126.9–184 Hz` | Metric world-scale anchor (`±2 mm` depth), primary 3D occlusion & floor plane |
| **PlayStation 3 Eye (`OV7720` / `OV534`)** (2–8× via libusb/CL-Eye/UVC) | **RGB-Only** (`640×480` or `320×240`) | **`60–75 Hz` VGA / `125–187 Hz` QVGA** | Ultra-low-latency multi-angle 2D rays for 360° epipolar triangulation |
| **RealSense / Azure Kinect / Orbbec** | **RGB-D** or **Depth-Only** | `30–90 Hz` | Drop-in secondary metric RGB-D node via `CameraNode` interface |
| **Standard UVC Webcam / IP Stream** | **RGB-Only** | `30–60 Hz` | Zero-cost extra side/rear viewpoint |

---

## 2. Planned v3.0 System Architecture

```mermaid
flowchart LR
    K1["Kinect 1473 #1<br/>RGB-D (127 Hz)<br/>USB Root Hub A"] --> S["Lock-Free Multi-Cam<br/>Timestamp Synchronizer<br/>(Soft-Sync + Drift Comp)"]
    K2["Kinect 1473 #2 (Opt.)<br/>Depth-Only / IR-Mux<br/>USB Root Hub B"] --> S
    P1["PS3 Eye #1..N<br/>RGB-Only (75-187 Hz)<br/>OV7720 Zero-Copy"] --> S
    S --> B["Batched Multi-View GPU Pose<br/>(Batch B = N_cams in 1 Graph!)<br/>Chrono-ROCm / TensorRT / CUDA"]
    B --> T["Hybrid 3D Factor-Graph Solver<br/>RGB Epipolar Rays + Depth-Z Anchors<br/>+ RANSAC Limb Consensus"]
    T --> O["KinectST-OccNet v8 (Multi-View)<br/>+ 120-240 Hz Anisotropic KF"]
    O --> OUT["Amethyst SHM | VRChat OSC | UDP | SDK"]
```

### 2.1 Three Supported Camera Modalities (`CameraModality`)
Every registered camera in `kononect.MultiCameraRig` declares its modality independently:
1. **`RGBD` (e.g., Modded Kinect 1473, RealSense, Orbbec):** Contributes both calibrated 2D keypoint rays `(u, v, conf, sigma)` AND metric 3D depth observations `(z_m, mask)` + semantic foreground occluder masks.
2. **`DEPTH_ONLY` (e.g., Secondary Kinect w/ RGB off for zero USB contention, or ToF depth sensor):** Runs lightweight depth-only silhouette/point-cloud joint refinement + 3D floor/occluder geometry without spending RGB pose GPU cycles (note: two Kinects overlapping IR projectors use either orthogonal angles, timed IR shuttering, or slight IR speckle cross-rejection).
3. **`RGB_ONLY` (e.g., PS3 Eye @ `75–187 Hz`, UVC webcams):** Runs batched `ViTPose++` (`B = N_cams` in a single GPU graph launch — amortizing kernel launch overhead across all cameras!) and contributes calibrated 2D Plücker rays + `DARK-Pose` sub-pixel covariance into the global 3D triangulator.

### 2.2 Dedicated PS3 Eye (`OV7720` / `OV534`) High-Speed Driver
- Native `libusb-1.0` / WinUSB zero-copy isochronous/bulk capture driver (using the exact same Zadig WinUSB flow as Kononect Kinect!) supporting:
  - **`640×480 @ 60–75 Hz`** raw Bayer/YUYV (`OV7720` hardware manual exposure & gain lock to kill motion blur!)
  - **`320×240 @ 125–187 Hz`** ultra-high-Hz fast-motion mode (matching or exceeding modded Kinect depth ROI!)
  - Hardware frame-counter timestamping & exposure-midpoint alignment so multi-camera rays align cleanly in time without requiring external genlock cables.

### 2.3 One-Minute Multi-Camera Extrinsic Calibration
- **Walk-Around Person / LED Wand Self-Calibration (`kononect-calibrate`):**
  - Wave a bright LED / phone flashlight (or simply walk around the playspace for 15 seconds while Kononect extracts matched `DARK-Pose` nose/wrist/ankle tracks across all views!).
  - Solves initial relative poses `(R_i, t_i)` via Essential Matrix + PnP against Kinect #1's metric 3D point cloud (locking **exact metric scale automatically — zero checkerboard ruler needed!**), followed by Levenberg–Marquardt global bundle adjustment (`< 1.5 px` reprojection RMS).
  - Persists rig calibration to `rig_calibration.json` with per-camera intrinsics, distortion coefficients, and extrinsics.

### 2.4 Hybrid Multi-View 3D Solver & Batched Multi-GPU Execution
- **Single-Launch Batched GPU Inference (`B = N_cams`):** Extends `ChronoViTPoseHIP` (AMD), `TensorRT`, and `CUDA Graphs` to batch `N = 2..8` camera crops into **one single graph launch** (`~4.8 ms` for 4 cameras of `ViTPose++-Small` on RX 6800S / RTX 4060+!).
- **Confidence-Weighted Hybrid Triangulation + Depth-Z Fusion:** Minimizes joint reprojection error across all visible RGB rays (`Huber` robust loss to reject any single occluded view automatically!) coupled with metric `RGB-D` / `Depth-Only` surface constraints and exact anatomical bone lengths.
- **Multi-USB Host Controller Budgeting:** `kononect-rig-check` inspects Windows/Linux USB xHCI topology and warns if multiple high-bandwidth Kinects (`~35 MB/s` each) or PS3 Eyes (`~18 MB/s` each) share one saturated USB 2.0 root hub.

---

## 3. Target v3.0 Python SDK Preview

```python
import kononect

rig = kononect.MultiCameraRig.from_calibration("rig_calibration.json")
# Example rig: 1x Modded Kinect 1473 (RGB-D 127 Hz) + 3x PS3 Eye (RGB-Only 75-125 Hz)
# Or: 2x Modded Kinect 1473 (1 RGB-D + 1 Depth-Only) + 2x PS3 Eye!
with rig, kononect.MultiViewBodyTracker(rig, quality="auto", gpu="auto") as tracker:
    for frame_bundle in rig.stream():
        skel = tracker.step(frame_bundle)  # Full 360° occlusion-proof 120-240 Hz 3D skeleton!
```
