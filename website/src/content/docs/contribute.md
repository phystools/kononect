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
2. Choose **Kinect Hardware Mode: `auto`** *(default — Stock 30 Hz ISO on un-modded Kinects or 60+ Hz BULK on modded Kinects!)* and configure the **Privacy checkboxes**:
   - **`☑ Blur faces automatically before saving`** *(**ON by default** — blurs faces before encoding while keeping body, hands, feet & lossless 16-bit depth crisp; uncheck for Full Raw unblurred RGB + 16-bit depth!)*
   - **`☐ Depth-Only mode`** *(zero RGB video — saves lossless 16-bit metric depth `.kdepz` + timestamps only)*
3. Use any of the three built-in modes:
   - **`Live Camera Previewer`:** Real-time side-by-side **RGB + Colorized Metric Depth** (with live valid-depth %, center-crosshair distance in meters, transport badge `STOCK ISO` / `MODDED BULK`, mirror toggle, snapshots, and **`[R]` instant raw recording**!).
   - **`Start Guided Recording`:** 60-second guided choreography recording -> automatically compresses depth **8–12× losslessly** (`~100–140 MB` `.zip` instead of `1.1+ GB`) and SHA-256 verifies every file!
   - **`Preview Saved Clip (.zip)`:** Opens any recorded `kononect_clip_*.zip` to scrub and inspect **RGB + Colorized Lossless 16-bit Depth** side-by-side with live mouse-hover meter readouts (`Z = 1.842 m`)!

### Built-In Live Previewer & Clip Player Hotkeys

| Mode | Hotkey | Action |
|---|---|---|
| **Live Previewer (`--preview`)** | **`[R]`** | Start / Stop **Raw Data Recording** straight into a verified `.zip` bundle |
| **Live Previewer (`--preview`)** | **`[D]`** | Cycle view: `Side-by-Side (RGB + Depth)` → `Depth Overlay` → `RGB Only` → `Depth Only` |
| **Live Previewer (`--preview`)** | **`[C]`** / **`[M]`** | Cycle depth colormap (`TURBO` / `INFERNO` / `BONE`) / Toggle horizontal mirror |
| **Live Previewer (`--preview`)** | **`[S]`** / **`[Q]`** | Save RGB `.png` + raw 16-bit depth `.png` snapshot / Quit cleanly |
| **Clip Player (`--play clip.zip`)** | **`[SPACE]`** / **`[A]` `[D]`** | Pause / Resume, or step 1 frame backward / forward |
| **Clip Player (`--play clip.zip`)** | **`[J]` `[L]`** / **`[1]` `[2]` `[3]`** | Jump `±1 s` / Switch playback speed (`0.5×`, `1×`, `2×`) |
| **Clip Player (`--play clip.zip`)** | **Mouse Hover** / **`[V]`** / **`[C]`** | Inspect exact metric depth (`Z` in meters) under cursor / Switch view / Colormap |

### Prefer CLI? (`kononect-record` or `KononectRecorder-Windows-x64.exe`)
```powershell
# 1. Open Live RGB + Depth Previewer (works with Stock or Modded Kinect — no webcam needed!):
kononect-record --preview --privacy none

# 2. Preview & scrub any recorded .zip clip with live depth-meter hover readout:
kononect-record --play kononect_clip_20261221_140000.zip

# 3. Record a 60s raw RGB + lossless 16-bit depth clip from a single Kinect (Stock or Modded):
kononect-record --cam kinect:0:rgbd:auto --guided --privacy none --duration 60

# 4. Multikonnect multi-camera recording (Kinect + PlayStation 3 Eye or USB Webcam):
kononect-record --cam kinect:0:rgbd:auto --cam ps3eye:0:640x480@50 --calibration multikonnect_rig.json --guided --privacy blur-face
```

> **Want to see all connected cameras first?** Run `kononect-record --list` to list every connected Kinect (`1414`/`1473`), PlayStation 3 Eye, and USB webcam automatically!

---

## 2. Privacy & Raw Data Modes (`--privacy`)

Choose the mode that best fits what you are recording:

| Flag | What Gets Saved | Best For |
|---|---|---|
| `--privacy blur-face` *(Default)* | Blurs detected faces on every RGB frame **before** writing to disk; keeps body, hands, feet, and lossless 16-bit depth intact | Community dataset submissions — great for 2D/3D pose + severe occlusion training |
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
| **`KINECT_EMITTER_LATCH`** (`PS1080_ERR_0x000D`) | Kinect's onboard 830 nm laser safety watchdog latched depth streaming off | Kononect v3.4.1+ automatically sends a safe soft-reset (`OP 0x06`) and reconnects cleanly; if it persists, unplug 12 V wall power + USB for 5 s. |
| **`KINECT_DISCONNECTED`** (`-4` / mid-stream drop) | Breakaway cable bumped or 12 V power dropped | Reseat the breakaway connector & 12 V brick, wait 3 s for re-enumeration, and restart. |
