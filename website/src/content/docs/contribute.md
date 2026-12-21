---
title: "Help Train Our Model (Submit a 60s Clip)"
description: "Download the 1-click KononectRecorder.exe standalone recorder to capture privacy-safe training data and send the link via catbox.moe, Google Drive, or MediaFire to resonite on Discord."
---

Kononect's occlusion-proof 3D tracking models (`KinectST-OccNet`, multi-view biomechanical priors, and foot/micro-emotion solvers) get dramatically better with diverse real-world rooms, body types, lighting, chairs/furniture occlusions, and multi-camera angles.

You can help make Kononect match optical mocap suits in **under 2 minutes** — **no Python install or terminal needed!**

---

## 1. Download & Double-Click the Standalone Recorder (Zero Install!)

> **Download Single-File Executable:** **[KononectRecorder-Windows-x64.exe (Latest Release)](https://github.com/phystools/kononect/releases/latest)**

1. **Double-click `KononectRecorder-Windows-x64.exe`** — it automatically detects every connected **Xbox 360 Kinect (`1414`/`1473`)**, **PlayStation 3 Eye**, and **USB/Laptop Webcam**!
2. Pick your **Privacy Mode** (`Blur Faces` is checked by default!).
3. Click **`Start Guided Recording`** and follow the 60-second on-screen prompts.
4. When finished, click **`Open Folder (.zip)`** — your clip is automatically compressed **8–12× losslessly** (`~100–140 MB` `.zip` instead of `1.1+ GB`) and SHA-256 verified!

### Prefer CLI? (`kononect-record`)
If you already have the Python SDK installed, you can also run `kononect-record` directly:

### Single Xbox 360 Kinect (`1414` or `1473`)
```powershell
kononect-record `
  --cam kinect:0:rgbd:ultra `
  --guided `
  --privacy blur-face `
  --duration 60 `
  --contributor "your_discord_name"
```

### Multikonnect Rig (Kinect + PlayStation 3 Eye or Any USB Webcam!)
```powershell
# Kinect + PlayStation 3 Eye:
kononect-record `
  --cam kinect:0:rgbd:ultra `
  --cam ps3eye:0:640x480@50 `
  --calibration multikonnect_rig.json `
  --guided `
  --privacy blur-face `
  --duration 60

# Kinect + ANY USB/Laptop Webcam:
kononect-record `
  --cam kinect:0:rgbd:ultra `
  --cam webcam:0:640x480@30 `
  --calibration multikonnect_rig.json `
  --guided `
  --privacy blur-face `
  --duration 60
```

> **Want to see all connected cameras first?** Run `kononect-record --list` to list every connected Kinect (`1414`/`1473`), PlayStation 3 Eye, and USB webcam automatically!

---

## 2. Privacy Modes (`--privacy`)

Choose the comfort level that works best for you before recording:

| Flag | What Gets Saved | Best For |
|---|---|---|
| `--privacy blur-face` *(Default)* | Blurs detected faces on every RGB frame **before** writing to disk; keeps body, hands, feet, and lossless 16-bit depth intact | Most contributors — great for training 2D/3D pose + severe occlusion recovery |
| `--privacy depth-and-pose` | **ZERO RGB video saved!** Only lossless 16-bit metric depth (`.kdepz`), timestamps, and calibration | Maximum privacy — completely anonymous silhouette/depth training |
| `--privacy none` | Unblurred RGB + lossless 16-bit metric depth | Contributors comfortable sharing full video (especially helpful for head/micro-expression tracking!) |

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

## 4. Verify & Send Your Clip to `resonite` on Discord

`kononect-record` automatically verifies your `.zip` bundle on finish (you can re-check anytime via `kononect-record --verify kononect_clip_*.zip`).

1. **Upload the `.zip` file** to your preferred file host:
   - **[catbox.moe](https://catbox.moe/)** *(fast, free, no account needed up to 200 MB!)*
   - **[Google Drive](https://drive.google.com/)** *(set link sharing to "Anyone with the link")*
   - **[MediaFire](https://www.mediafire.com/)** *(fast free upload & direct link)*
   - *(Or any other reliable online file-sharing website!)*
2. **Send the download link on Discord to username `resonite` (`@resonite`)** (include your camera setup if you'd like, e.g., *"Kinect 1473 + PS3 Eye 60s guided clip"* or *"Kinect 1414 + Logitech C920"*!).

Every single submitted clip directly helps us eliminate occlusion glitches, L/R limb swaps, and foot drift across real bedrooms and VR setups — thank you for helping build open, mocap-grade full-body tracking!
