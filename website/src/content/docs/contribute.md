---
title: "Data Collector (Fluent UI) & Help Train"
description: "Windows 11 Fluent UI KononectRecorder-Windows-x64.exe with Face Blurring checkbox (ON by default), Stock or Modded Kinect 1414/1473 support, live RGB+Depth previewer, saved .zip clip player, Kinect error troubleshooting, and community submission to resonite on Discord."
---

**`KononectRecorder-Windows-x64.exe`** is a zero-install **Windows 11 Fluent UI** data collector, live RGB + metric depth previewer, and saved `.zip` clip player — **no Python install, no webcam, and no firmware flashing required!**

*(Looking for a full Kinect Studio-style 2×2 Quad View + interactive 3D Point Cloud inspector or a standalone Avalonia One-Click Installer? See [KONONECT_STUDIO.md](/kononect/studio/)!)*

It works right out of the box with:
- **Untouched Stock Xbox 360 Kinect `1414` & `1473`** (`30 FPS` raw RGB + `30 FPS` raw 11-bit metric depth over stock USB ISO — just bind **`WinUSB`** to `Xbox NUI Camera` via [Zadig](https://zadig.akeo.ie/), zero flashing needed!)
- **Modded Kononect `bulk_3072_v3` Kinect `1414` & `1473`** (automatically detected via USB descriptor — streams up to `60–72+ FPS`!)
- **PlayStation 3 Eyes (`60–187 Hz`)** and **any USB / laptop webcam** *(completely optional — a single Kinect works standalone with zero webcams connected!)*

---

## 1. Download & Double-Click the Fluent UI Data Collector (Zero Install!)

> **Download Single-File Executable:** **[KononectRecorder-Windows-x64.exe (Latest Release)](https://github.com/phystools/kononect/releases/latest)**

1. **Double-click `KononectRecorder-Windows-x64.exe`** — opens the dark **Windows 11 Fluent UI Data Collector** and auto-scans every connected **Xbox 360 Kinect (`1414`/`1473`, Stock ISO or Modded BULK)** with live driver/12 V power badges, **PlayStation 3 Eyes**, and optional **USB webcams**.
2. Choose **Kinect Hardware Mode: `auto`** *(default — Stock 30 Hz ISO on un-modded Kinects or 60–129 Hz BULK on modded Kinects!)*, **Target FPS (`30 / 60 / 90 / 120`)**, and configure the **Privacy & Face Blur Timing controls**:
   - **`☑ Blur faces automatically before saving`** *(**ON by default** — keeps body, hands, feet & lossless 16-bit depth crisp; uncheck for Full Raw unblurred RGB + 16-bit depth!)*
   - **`Face Blur Timing`:** Choose **`Standard (Blur During — Default)`** to blur faces live before frames hit disk, or **`Fast (Blur After Recording)`** to skip capture-time face detection for peak high-Hz throughput and automatically run a fast parallel post-recording face-blur pass before `.zip` packaging (unconditionally deleting raw temp files!).
   - **`☐ Depth-Only mode`** *(zero RGB video — saves lossless 16-bit metric depth `.kdepz` + timestamps only)*
3. Use any of the three built-in modes:
   - **`Live Camera Previewer`:** Real-time side-by-side **RGB + Colorized Metric Depth** (with live valid-depth %, center-crosshair distance in meters, transport badge `STOCK ISO` / `MODDED BULK`, mirror toggle, snapshots, and **`[R]` instant raw recording** with throttled `<= 6 Hz` compact preview or `[P]` minimal text HUD so preview never slows capture!).
   - **`Start Guided Recording`:** 60-second guided choreography recording (with optional `<= 6 Hz` embedded zero-swizzle `QImage.Format_BGR888` preview in Fluent UI) -> bounded async multi-worker `.kdepz` compression **8–12× losslessly** (`~100–140 MB` `.zip` instead of `1.1+ GB`) and SHA-256 verification!
   - **`Preview Saved Clip (.zip)`:** Opens any recorded `kononect_clip_*.zip` to scrub and inspect **RGB + Colorized Lossless 16-bit Depth** side-by-side with live mouse-hover meter readouts (`Z = 1.842 m`)!

### Built-In Live Previewer & Clip Player Hotkeys

| Mode | Hotkey | Action |
|---|---|---|
| **Live Previewer (`--preview`)** | **`[R]`** | Start / Stop **Raw Data Recording** straight into a verified `.zip` bundle |
| **Live Previewer (`--preview`)** | **`[D]`** | Cycle view: `Side-by-Side (RGB + Depth)` → `Depth Overlay` → `RGB Only` → `Depth Only` |
| **Live Previewer (`--preview`)** | **`[C]`** / **`[M]`** | Cycle depth colormap (`TURBO` / `INFERNO` / `BONE`) / Toggle horizontal mirror |
| **Live Previewer (`--preview`)** | **`[P]`** | Toggle compact `<= 6 Hz` recording thumbnail vs. `< 0.2 ms` minimal text-only HUD during recording |
| **Live Previewer (`--preview`)** | **`[S]`** / **`[Q]`** | Save RGB `.png` + raw 16-bit depth `.png` snapshot / Quit cleanly |
| **Clip Player (`--play clip.zip`)** | **`[SPACE]`** / **`[A]` `[D]`** | Pause / Resume, or step 1 frame backward / forward |
| **Clip Player (`--play clip.zip`)** | **`[J]` `[L]`** / **`[1]` `[2]` `[3]`** | Jump `±1 s` / Switch playback speed (`0.5×`, `1×`, `2×`) |
| **Clip Player (`--play clip.zip`)** | **Mouse Hover** / **`[V]`** / **`[C]`** | Inspect exact metric depth (`Z` in meters) under cursor / Switch view / Colormap |

### Prefer CLI? True Headless `120.0 Hz` Recording (`kononect-record`)

In Kononect v3.5.0+, the desktop GUI opens **only** when launched with zero arguments or `--gui`. Passing **any** CLI recording flag (`--fps`, `--duration`, `--privacy`, `--blur-mode`, `--out`, `--cam`, etc.) stays **strictly headless (`0 Hz` preview)** and auto-discovers cameras when `--cam` is omitted — sustaining **`120.0 Hz` with `0` dropped frames** via bounded async parallel `.kdepz` + per-camera RGB encoding (`write_frame` `0.991 ms` mean)!

```powershell
# 1. Headless 120 Hz raw RGB + lossless 16-bit depth 1-liner (0 Hz preview, 0 drops!):
kononect-record --fps 120 --duration 60 --privacy none --out clip_120hz.zip

# 2. Headless 120 Hz face-blurred recording with Fast post-recording blur (--blur-mode after):
kononect-record --fps 120 --duration 60 --privacy blur-face --blur-mode after --out clip_120hz_blurred.zip

# 3. Guided 60s recording with compact <= 6 Hz debug preview thumbnail (--preview-rec / --preview-fps):
kononect-record --fps 60 --duration 60 --guided --privacy blur-face --blur-mode during --preview-fps 6

# 4. Open Live RGB + Depth Previewer (Stock or Modded Kinect — no webcam needed!):
kononect-record --preview --privacy none

# 5. Preview & scrub any recorded .zip clip with live depth-meter hover readout:
kononect-record --play kononect_clip_20261221_140000.zip

# 6. Multikonnect multi-camera recording (Kinect + PlayStation 3 Eye or USB Webcam):
kononect-record --cam kinect:0:rgbd:auto --cam ps3eye:0:640x480@50 --calibration multikonnect_rig.json --guided --privacy blur-face --blur-mode after
```

> **Want to see all connected cameras first?** Run `kononect-record --list` to list every connected Kinect (`1414`/`1473`), PlayStation 3 Eye, and USB webcam automatically! Pass `--no-gui` to force strict `0 Hz` preview even with `--guided`, or `--preview-rec` / `--preview-fps 6` for a compact `<= 6 Hz` `320×240` (`0.78 ms`) debug thumbnail during CLI recording.

---

## 2. Privacy (`--privacy`) & Face Blur Timing (`--blur-mode`)

Choose the privacy and face-blurring mode that best fits what you are recording:

| Flag | What Gets Saved / Behavior | Best For |
|---|---|---|
| `--privacy blur-face` *(Default)* | Blurs detected faces on every RGB frame; keeps body, hands, feet, and lossless 16-bit depth crisp | Community dataset submissions — great for 2D/3D pose + severe occlusion training |
| `--blur-mode during` *(Default — Standard)* | Blurs faces live **before** RGB frames are written to disk (zero temporary files created) | Default privacy-first capture in CLI, Fluent UI, and Tkinter |
| `--blur-mode after` *(Fast Post-Blur)* | Skips face detection during high-Hz capture (`0` capture-time detections), runs parallel multi-camera post-recording face blur in `finalize_bundle()`, and **unconditionally deletes** all raw temp files (even on cancel/error) so the final `.zip` is 100% face-blurred | Peak `120.0 Hz` multi-camera recording with full face privacy |
| `--privacy none` *(Full Raw Data)* | Unblurred RGB + bit-exact lossless 16-bit metric depth (`.kdepz`) + exact timestamps | Raw data recording, local previewing, and head/micro-expression training |
| `--privacy depth-and-pose` | **ZERO RGB video saved!** Only lossless 16-bit metric depth (`.kdepz`), timestamps, and calibration | Maximum privacy — completely anonymous depth/silhouette training |

---

## 3. What to Do During the 60-Second Guided Clip (`--guided`)

When `--guided` is enabled, the live HUD prompts you step-by-step through the exact scenarios that improve tracking most:

1. **`0–11s` Walk & Wave:** Walk side-to-side, wave both arms, shrug shoulders, lean naturally.
2. **`11–22s` Full 360° Spin:** Turn slowly `360°` left and right (front, side-profile, back-turned!).
3. **`22–34s` Severe Occlusion:** Stand or crouch behind a chair/desk, cross arms over chest, cross legs.
4. **`34–43s` Crouch & Floor:** Deep squat, kneel, bend over `90°`, sit on the floor or a chair and stand up.
5. **`43–53s` Feet & Kicks:** Lift each foot off the floor, tap toes/heels, kick smoothly sideways and forward.
6. **`53–60s` Fast Motion & Micro-Emotions:** Quick arm swings, followed by subtle breathing, weight shifts, and head tilts.

---

## 4. Verify, Preview & Send Your Clip to `resonite` on Discord

`kononect-record` automatically verifies your `.zip` bundle on finish (you can re-check anytime via `kononect-record --verify kononect_clip_*.zip`, or click **`Preview Clip`** to inspect every frame first!).

1. **Upload the `.zip` file** to your preferred file host:
   - **[catbox.moe](https://catbox.moe/)** *(fast, free, no account needed up to 200 MB!)*
   - **[Google Drive](https://drive.google.com/)** *(set link sharing to "Anyone with the link")*
   - **[MediaFire](https://www.mediafire.com/)** *(fast free upload & direct link)*
   - *(Or any other reliable online file-sharing website!)*
2. **Send the download link on Discord to username `resonite` (`@resonite`)** (include your camera setup if you'd like, e.g., *"Stock Kinect 1414 60s raw clip"* or *"Kinect 1473 + PS3 Eye 60s guided clip"*!).

Every single submitted clip directly helps us eliminate occlusion glitches, L/R limb swaps, and foot drift across real bedrooms and VR setups — thank you for helping build open, mocap-grade full-body tracking!

---

## 5. Troubleshooting Common Xbox 360 Kinect Errors

`KononectRecorder-Windows-x64.exe` and the Kononect CLI automatically diagnose Kinect USB, power, driver, and streaming errors with plain-English fix steps:

| Error Code / Symptom | Cause | Exact Fix |
|---|---|---|
| **`KINECT_NO_12V_POWER`** *(Motor `045E:02B0` seen, Camera `045E:02AE` missing)* | USB 5 V alone powers the motor hub, NOT the RGB/IR cameras | Plug in the Kinect's **external 12 V AC wall power brick** (verify green LED), reseat the breakaway connector, wait 3 s, and click **Rescan Cameras**. |
| **`KINECT_DRIVER_NOT_WINUSB`** (`LIBUSB_ERROR_NOT_SUPPORTED / -12`) | Windows is still using the stock Microsoft Kinect driver | Open **[Zadig](https://zadig.akeo.ie/)** → *Options → List All Devices* → select **`Xbox NUI Camera`** (`045E:02AE`, NOT Motor!) → pick **`WinUSB`** (recommended over `libusbK`) → **Replace Driver**. |
| **`KINECT_BUSY`** (`LIBUSB_ERROR_BUSY / -6`) | Another program already holds exclusive access to the Kinect | Close Amethyst, Kinect Studio, OBS, or any other open Kononect window and retry. |
| **`KINECT_USB_STALL` / `KINECT_TIMEOUT`** (`-9` / `-7`) | Kinect USB controller stalled or stopped replying | Unplug **both** the 12 V wall power brick and USB cable for **5 seconds**, plug directly into a PC USB port, and retry. Prefer **`WinUSB`** over `libusbK`. |
| **`KINECT_ISO_BANDWIDTH` / `KINECT_STREAM_NO_FRAMES`** | Crowded USB hub rejected stock Isochronous bandwidth | Move the Kinect to a dedicated direct PC USB port (off hubs), confirm `WinUSB`, or optionally upgrade to Kononect's USB BULK firmware (`kononect-flash --install`). |
| **`KINECT_EMITTER_LATCH`** (`PS1080_ERR_0x000D`) | Kinect's onboard 830 nm laser safety watchdog latched (`NACK_NOT_READY`), OR the external 12 V wall power brick is unplugged/unpowered (USB 5 V alone enumerates the camera but cannot power the IR laser!) | Kononect v3.8.0+ automatically retries transient `0x000D` (`0.15 s / 0.35 s`), sends a safe soft-reset (`OP 0x06(4)`), and uses adaptive `2.5–7.0 s` USB re-enumeration polling; if it persists, verify the **12 V wall power brick has a solid green LED**, or unplug 12 V power + USB for 5 s. |
| **`KINECT_DISCONNECTED`** (`-4` / mid-stream drop) | Breakaway cable bumped or 12 V power dropped | Reseat the breakaway connector & 12 V brick, wait 3 s for re-enumeration, and restart. |
