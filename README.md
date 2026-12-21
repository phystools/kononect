# Kononect (`phystools/kononect`)

**121 Hz Full-VGA Modded Xbox 360 Kinect 1473 Firmware + Ultra-Low-Overhead Chrono-ROCm 120 Hz Mocap-Grade Full-Body Tracking for VR / Amethyst**

Kononect pushes the 2010 PrimeSense `PS1080A6` Xbox 360 Kinect (Model `1473`) to its verified silicon limits via a brick-proof **Bank B USB 2.0 Zero-Wait BULK firmware patch (`bulk_3072_v3`)**, paired with a custom **Chrono-inspired AMD RDNA2 ROCm/HIP Graph** + **DirectML** 120 Hz 6-DOF occlusion-aware tracker built for [**Amethyst (`KinectToVR/Amethyst`)**](https://github.com/KinectToVR/Amethyst).

> **Companion Amethyst C# Plugin:** [**phystools/kononectplugin**](https://github.com/phystools/kononectplugin)

---

## Highlights

- **2× – 5× Hardware Overclock (Brick-Proof Bank B Mod):**
  - Replaces stock periodic USB ISO pipes with **Zero-Wait High-Speed USB 2.0 BULK (`3072 B` bursts, `~4 µs` ISR turnaround, `4 KB` TX FIFOs, exact `2×4 KB` non-aliasing SRAM rings)** — zero USB packet drops and zero Windows xHCI `Code 10`.
  - Safe `504 MHz` PS1080A6 PLL + datasheet blanking trim + lossless hardware `Depth16Z` compression + hot-switchable **Optical Near Mode (`0.32–0.40 m` min range)**:
    - **Full `640×480` RGB + Depth (`--hw-profile max`):** **`65.6 FPS` RGB + `55.6 FPS` lossless 11-bit Depth = `121.1 Hz` combined** (`0` depth drops).
    - **High-Hz Vertical ROI (`--hw-profile roi120 / turbo260 / turbo300`):** up to **`122.7 FPS` real 3D depth** (`640×200`) and **`260–325 Hz` combined RGB+Depth**.
  - **Brick-Proof Safety:** Mandatory automatic **1 MiB full SPI flash backup** before writing; patches ONLY **Bank B (`0x060000`)** from your own device's stock firmware (`0xC155 -> 0x34A6`), leaving Factory Bank A (`0x010000`), bootloader, and `REF_IMAGE` factory calibration 100% untouched, with 1-command `--restore` rollback.
- **Mocap-Suit Fidelity & Emotional Micro-Movements (`< 1 mm` Quiet Jitter):**
  - **DARK-Pose 2D Log-Gaussian Newton-Raphson sub-pixel peak refinement** (`< 0.35 px` ≈ `1.1 mm` @ `1.8 m`).
  - **Regional Anisotropic `OneEuroAniso`** preserving `0.3–5 Hz` emotional micro-movements (breathing via real 3D Kinect sternum depth, shoulder shrugs, 5-point 6-DOF head tilts/nods/glances, hand gestures) while locking stationary feet cleanly to the floor plane.
  - **Two-Stage Cross-Joint Identity & Severe-Occlusion Disambiguator:** All-6-pair Top-3 × Top-3 Hungarian peak decoding with non-adjacent joint exclusion + camera-angle-invariant metric 3D collision rejection (eliminates L↔R collapses, background Z-bleed spikes, and limbs stealing other joints under severe blanket/chair/floor-roll occlusion).
  - **`KinectST-OccNet` 48-Frame Spatio-Temporal Graph-Transformer:** Predicts occluded & floor/chair-hidden joints in 3D (`~1.0–1.5 ms` on Chrono RDNA2 HIP, smart-gated `0.00 ms` when fully visible).
- **Minimal Compute Overhead for VR Gaming:**
  - **Adaptive Motion-Wake Pose Cadence (`--adaptive-hz`):** Runs native `65 Hz` on Frame 1 of any movement or occlusion (via `<0.04 ms` 16×16 depth-diff wake + Kalman velocity), throttling to `30 Hz` during quiet idle poses while keeping **56 Hz optical Depth-Z fusion + 120.0 Hz lock-free Amethyst Shared Memory** running continuously.
  - **Async Idle-iGPU Offload:** Offloads semantic person + furniture segmentation (`YOLO11n/s-Seg`) to the integrated GPU (`DML-1`, `2.2–5.2 Hz` adaptive) -> **`0%` dGPU contention** for segmentation.
  - **Three Tuned Quality Presets:** `--quality balanced` (default for `--amethyst`, `vitpose-plus-small` `3.4 ms` HIP Graph), `--quality mocap` (`vitpose-plus-base` max extreme-pose fidelity), `--quality eco` (`<=40 Hz` cap for heavy VR games).

---

## One-Click Installation (Windows 10 / 11)

1. Plug in your Xbox 360 Kinect (Model `1473` recommended; see [Unsupported Models](#have-an-unsupported-kinect-model-1414--1517--other-fw) below for `1414` / `1517`).
2. Bind **WinUSB** (or **libusbK**) to **`Xbox NUI Camera`** (`VID_045E&PID_02AE`) using [Zadig](https://zadig.akeo.ie/) (*Options -> List All Devices -> Xbox NUI Camera -> WinUSB -> Replace Driver*).
3. Clone or download this repo and **double-click `install.bat`** (or run `.\install.ps1` in PowerShell):
   - Creates `.venv` and installs all Python dependencies.
   - Downloads verified FP16 ONNX models directly from GitHub Releases (`--preset balanced`, or pass `-Preset mocap` / `-Preset all`).
   - Verifies your Kinect hardware & firmware; offers safe 1-click Bank B `bulk_3072_v3` upgrade (or automatically runs the Firmware Grabber for unsupported models).
   - Auto-detects Amethyst and installs the companion [**`phystools/kononectplugin`**](https://github.com/phystools/kononectplugin) DLL.

---

## Quick Launch

| Launcher | What It Does |
|---|---|
| **`launch_amethyst.bat`** | Headless ultra-low-overhead **120 Hz Amethyst VR daemon** (`--amethyst --quality balanced`, adaptive motion-wake, lock-free SHM `Local\Kinect1473AmethystV1`, zero GUI/JSON overhead) |
| **`launch_viewer.bat`** | Live **120 Hz 2D + 3D OpenCV HUD viewer** (`N` cycles Near Mode, `O` tests synthetic occlusion, `Q` cleanly ramps PLL back to 240 MHz) |
| **`grab_firmware.bat`** | **100% Read-Only Universal Firmware Grabber** for unsupported Kinect models (`1414`, `1517`, alternate FW revisions) |

### CLI Examples
```powershell
# Ultra-low-overhead VR gaming preset (default in launch_amethyst.bat)
.venv\Scripts\python.exe kinect_120hz_tracker.py --amethyst --quality balanced

# Maximum extreme-pose / mocap-suit fidelity preset
.venv\Scripts\python.exe kinect_120hz_tracker.py --amethyst --quality mocap

# Minimum GPU budget for heavy VR titles (<=40 Hz pose cap + adaptive wake)
.venv\Scripts\python.exe kinect_120hz_tracker.py --amethyst --quality eco

# Experimental multi-person 3D skeleton tracking
.venv\Scripts\python.exe kinect_120hz_tracker.py --multi-skeleton --max-people 3
```

---

## Firmware Safety & Rollback (Model 1473)

```powershell
# Safe Bank B upgrade (mandatory 1 MiB backup saved to firmware_backups/ first!)
.venv\Scripts\python.exe firmware\kononect_flasher.py --install

# Restore pristine stock Bank B firmware at any time:
.venv\Scripts\python.exe firmware\kononect_flasher.py --restore firmware_backups\kinect_1473_stock_bankB_crcC155_*.bin
```

> **Note:** Kononect does NOT redistribute copyrighted Microsoft stock firmware binaries. `kononect_flasher.py` reads your own Kinect's stock Bank B (`CRC 0xC155`), saves a full 1 MiB local backup, applies our deterministic 69-word binary patch (`CRC 0x34A6`), verifies the `FILE_TABLE` checksum before rebooting, and refuses to touch any unverified firmware revision.

---

## Have an Unsupported Kinect Model (`1414` / `1517` / Other FW)?

Want us to add native `bulk_3072_v3` support for your Kinect model number?
1. Make sure WinUSB is bound via Zadig, then **double-click `grab_firmware.bat`** (or run `.venv\Scripts\python.exe firmware\grab_kinect_firmware.py --model-label 1414`).
2. The grabber is **100% read-only** — it saves a private full SPI backup locally for you and generates a tiny (`~150–300 KB`), privacy-safe **`firmware_dumps/kononect_fw_bundle_*.zip`** (automatically redacting serial numbers and excluding unit-specific `REF_IMAGE` factory calibration maps).
3. Open a [**Firmware Support Issue**](https://github.com/phystools/kononect/issues/new), attach the `.zip`, and list the 4-digit model number from the bottom sticker of your Kinect!

---

## Documentation & Live Hardware Benchmarks

### Verified Live Compute Overhead (`Xbox 360 Kinect 1473 @ 121.2 Hz Full-VGA -> 120.0 Hz Amethyst SHM`)
Measured on AMD Ryzen 9 6900HS (16 threads) + AMD Radeon RX 6800S (Chrono ROCm/HIP Graph) + Radeon 680M iGPU (`DML-1` async YOLO-Seg):

| Preset (`--quality`) | Hardware RGB + Depth | Output Rate | Total System CPU | RX 6800S dGPU Duty | System RAM |
|---|---|---|---|---|---|
| **`balanced` (default `--amethyst`)** | `65.6 + 55.6 = 121.2 Hz` | `120.0 Hz` SHM | **`4.94%`** (`0.79` core) | **`~9.5%`** idle / **`~20%`** active (`0%` Seg!) | **`584 MB`** |
| **`eco` (heavy VR games)** | `65.6 + 55.1 = 120.7 Hz` | `120.0 Hz` SHM | **`5.21%`** (`0.83` core) | **`~9.5%`** idle / **`~14%`** active (`<=40 Hz` cap) | **`621 MB`** |
| **`mocap` (standby / max fidelity)** | `65.6 + 55.6 = 121.2 Hz` | `120.0 Hz` SHM | **`3.30%`** standby (`0.53` core) | **`0.0%`** standby / **`~40%`** full 65 Hz base | **`672 MB`** |

- **Zero-Spin Runtime:** Disables OpenCV 16-thread active spin-wait barriers (`cv2.setNumThreads(1)`), disables ONNX Runtime worker thread spinning (`allow_spinning=0`), and uses low-CPU `hipEventQuery` stream yielding in `--amethyst` mode — cutting CPU overhead by **63–75%** vs unoptimized defaults.

### Verified Strict-Blind Accuracy (`KinectST-OccNet v7` + Cross-Joint Identity Disambiguator)
Evaluated on **8,765 real Xbox 360 Kinect 1473 RGB-D frames** across 3 severe occlusion & extreme-pose recordings (strictly unseen temporal holdouts):

| Benchmark Clip (Strict Blind Split) | Preset | Blind Mean Reproj (`p95`) | Quiet 3D Jitter (`p95`) | Z-Spikes `>20cm` | L/R Collapses `<4.5cm` |
|---|---|---|---|---|---|
| **3-Min Extreme + Blanket/Floor Rolls (`t≥135s` blind, 5,847 fr)** | `balanced` (`small`) | **`5.93 px`** (`9.7 px`) | **`0.37 mm`** (`1.52 mm`) | `20` (**-89.5%** vs baseline) | **`6`** (**-98.7%** vs baseline) |
| **3-Min Extreme + Blanket/Floor Rolls (`t≥135s` blind, 5,847 fr)** | `mocap` (`base`) | `6.97 px` (`14.1 px`) | **`0.38 mm`** (`2.21 mm`) | **`18`** (**-90.5%** vs baseline) | `40` (**-91.0%** vs baseline) |
| **60s Chair Occlusion Stress (`t≥35s` blind, 1,104 fr)** | `mocap` (`base`) | **`5.48 px`** (**`9.8 px`**) | `0.60 mm` (`2.66 mm`) | **`0`** | **`2`** |
| **60s Chair Occlusion Stress (`t≥35s` blind, 1,104 fr)** | `balanced` (`small`) | `5.94 px` (`12.1 px`) | `0.62 mm` (`2.50 mm`) | **`0`** | **`1`** |
| **Extreme Floor/Crawl/Kicks (`t≥50s` blind, 1,814 fr)** | `mocap` (`base`) | `7.57 px` (`16.7 px`) | `0.86 mm` (`5.11 mm`) | **`3`** | **`3`** |

- Complete Reverse-Engineering & Silicon Limits Map: [**docs/HARDWARE_AND_FIRMWARE_MAP.md**](docs/HARDWARE_AND_FIRMWARE_MAP.md)
- Companion Amethyst C# Plugin: [**phystools/kononectplugin**](https://github.com/phystools/kononectplugin)

## License
MIT License — see [LICENSE](LICENSE).
