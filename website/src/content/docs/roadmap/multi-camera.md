---
title: "v3.0 Multikonnect Status & Roadmap"
description: "What shipped in Kononect v3.0 (Model 1414 + Multikonnect + native PS3 Eye) and upcoming v3.1+ batched multi-view GPU milestones."
---

**v3.0.0 Status:** **SHIPPED!** Core **Multikonnect** heterogeneous multi-Kinect + multi-camera (`RGB-D`, `Depth-Only`, `RGB-Only`) tracking, Xbox 360 Kinect **Model `1414`** (`PS1080 0x00202020`, `MT9M112`, `0xF899 → 0x7F80`) firmware & driver support, and the native WinUSB **`OV534`/`OV7720` PlayStation 3 Eye (`60–75 Hz` VGA / `125–187 Hz` QVGA)** driver are now **live in `phystools-kononect v3.0.0`**!

> See the full live guide: **[Multikonnect v3.0 Guide (Multi-Kinect & PS3 Eye)](/kononect/guides/multikonnect/)**.

---

## Shipped in Kononect v3.0.0 (Verified on Live Hardware)

- **Xbox 360 Kinect Model `1414` Native Support:**
  - Verified 69-word `bulk_3072_v3` Bank B patch (`0xF899 → 0x7F80`, `PS1080 0x00202020`, `62,526` words, `0x029000` free `DEBUG_PARAMS`) in `kononect-flash`.
  - Auto-detects `MT9M112` (`ID=0x148C`, 8-bit paged I2C) vs. `1473`'s `MT9M114` (`ID=0x2481`) safely at startup — never pokes `MT9M114`-only MCU registers on Model `1414`.
  - Multi-Kinect USB device selection (`device_index`, `bus`, `address`, `serial`) + independent `stream_rgb` / `stream_depth` switches.
- **Native PlayStation 3 Eye (`1415:2000`) High-Speed Driver (`PS3EyeNode`):**
  - Dual-backend: native zero-driver WinUSB / `libusb-1.0` `OV534` RAW8 Bayer bulk capture + automatic OpenCV DirectShow / CL-Eye / Linux `gspca_ov534` fallback.
  - Verified live on hardware: **`59.1 FPS` (`640×480@60`)**, **`70.4 FPS` (`640×480@75`)**, **`124.9 FPS` (`320×240@125`)**, and **`187.4 FPS` (`320×240@187`)** — plus **`241.4 Hz` simultaneous Multikonnect** (`60.9 FPS` Kinect RGB8Z + `55.6 FPS` Depth16Z + `124.9 FPS` PS3 Eye, `3.94 ms` max skew, `0` depth loss) on a single shared USB hub!
- **Heterogeneous Multi-View 3D Fusion & Extrinsic Calibration:**
  - `MultikonnectSolver3D` fuses arbitrary mixtures of `RGBD`, `DEPTH`, and `RGB` cameras via Huber IRLS Plücker ray triangulation + metric depth anchors + `DEPTH_ONLY` 3D surface refinement & free-space checks (`< 15 mm` error even under `+180 px` single-view limb-swap corruption; `< 2.5 mm` pure 3× PS3 Eye RGB-only!).
  - `kononect-calibrate` (LED flashlight wand anchored to Kinect metric depth, checkerboard, Essential-matrix RGB pair) + global Levenberg–Marquardt bundle adjustment + `multikonnect_rig.json` persistence.
  - `kononect-multikonnect` CLI streaming 120 Hz `Skeleton3DFrame` directly into Amethyst SHM, VRChat OSC, and JSON UDP.

---

## Next Milestones (v3.1+ Roadmap)

1. **Single-Launch Batched Multi-View GPU Graph (`B = N_cams`):**
   - Extend `ChronoViTPoseHIP` (AMD RDNA2/3/4) and `TensorRT`/`CUDA Graphs` (NVIDIA) to infer `N = 2..8` camera person crops in **one single GPU graph launch** (`~4.8 ms` total for 4 cameras of `ViTPose++-Small`).
2. **Walk-Around Zero-Prop Pose Auto-Calibration:**
   - Calibrate camera extrinsics simply by walking around the playspace for 15 seconds while Multikonnect matches high-confidence `DARK-Pose` nose/shoulder/wrist/ankle tracks against the primary Kinect's metric 3D cloud.
3. **Multi-View `KinectST-OccNet v8` & Overlapping-Kinect IR Anti-Interference:**
   - Multi-camera spatio-temporal graph transformer + optional hardware IR projector duty-cycling / cross-view speckle rejection when two Kinects point at overlapping surfaces.
4. **Kinect for Windows Model `1517` (`PID 0x02BF`) Firmware Support:**
   - Submit a read-only bundle via `kononect-grab --model-label 1517` on [GitHub Issues](https://github.com/phystools/kononect/issues) to add `1517` alongside `1414` and `1473`!
