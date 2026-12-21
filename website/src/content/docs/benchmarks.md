---
title: "Benchmarks & Silicon Roofline"
description: "Primary-source Xbox 360 Kinect 1473 silicon roofline, Chrono-ROCm vs. DirectML latency, live VR overhead, and 8,765-frame strict-blind accuracy."
---

Every measurement reported below was captured directly from live **Xbox 360 Kinect 1473 (`PS1080A6`, FW `5.1.4` + Bank B `bulk_3072_v3` `CRC 0x34A6`)** hardware and **strictly unseen temporal holdouts (`8,765` real RGB-D frames)** on **AMD Ryzen 9 6900HS + AMD Radeon RX 6800S (`gfx1032`) + Radeon 680M iGPU**.

---

## 1. Kinect 1473 Silicon & Compression Roofline

<img class="kononect-fig-light" src="/kononect/figures/chart1_silicon_roofline.png" alt="Kononect v2.0 Xbox 360 Kinect 1473 Silicon Roofline" />
<img class="kononect-fig-dark" src="/kononect/figures/chart1_silicon_roofline_dark.png" alt="Kononect v2.0 Xbox 360 Kinect 1473 Silicon Roofline" />

### 1.1 Full-VGA (`640×480`) Simultaneous RGB + Real 3D Depth Progression

| Profile (`--hw-profile`) | Master PLL (`cpu/ir/rgb`) | Hardware Codecs | Full-VGA RGB (FPS) | Full-VGA Depth (FPS) | Combined Hz | Speedup vs. Stock | Wire Payload (`RGB + Dep`) |
|---|---|---|---:|---:|---:|---:|---:|
| **Stock Microsoft ISO** | `240 MHz` (`4 / 5 / 10`) | Raw Bayer8 + Raw 11-bit | `30.00` | `30.00` | `60.00 Hz` | `1.00×` | `307 + 422 = 729 KB` |
| `safe` | `504 MHz` (`6 / 7 / 15`) | Raw Bayer8 + Raw 11-bit | `42.00` | `45.00` | `87.00 Hz` | `1.45×` | `307 + 422 = 729 KB` |
| `ultra` | `504 MHz` (`5 / 6 / 14`) | `Bayer8Z` + `Depth16Z` | **`60.91`** (`lost=0`) | **`55.97`** (`lost=0`, `84.0%`) | **`116.88 Hz`** | `1.95×` | `232 + 111 = 343 KB` |
| `max` | `588 MHz` (`5 / 7 / 15`) | `Bayer8Z` + `Depth16Z` | **`66.33`** (`lost=0`) | **`55.08`** (`lost=0`, `84.8%`) | **`121.40 Hz`** | `2.02×` | `234 + 113 = 347 KB` |
| **`extreme`** *(default `--amethyst`)* | `588 MHz` (`5 / 7 / 14`) | `Bayer8Z` + `Depth16Z` | **`71.23`** (`r2r=1.07`) | **`55.70`** (`lost=0`, `84.6%`) | **`126.93 Hz`** | **`2.12×`** | `235 + 115 = 350 KB` |
| **`worldrecord`** | `600 MHz` (`5 / 7 / 14`) | `Bayer8Z` + `Depth16Z` | **`72.52`** (`r2r=1.03`) | **`56.69`** (`lost=0`) | **`129.21 Hz`** | **`2.15×`** | `232 + 118 = 350 KB` |

### 1.2 Live `17 ms` Dynamic Hardware Depth ROI (`--dynamic-roi`) & Fixed Cropped Ceiling

| Mode | RGB Resolution & Rate | Depth Resolution & Rate | Switch Latency | Valid Depth % | Combined Hz |
|---|---|---|---:|---:|---:|
| **Dynamic Tier 0 (Full)** | `640×480` @ `71.1 FPS` (`Bayer8Z`) | `640×480` @ `55.7 FPS` (`Depth16Z`) | `17.7 ms` | `86.4%` | **`126.8 Hz`** |
| **Dynamic Tier 1 (`h=360`)** | `640×480` @ `71.1 FPS` (`Bayer8Z`) | `640×360` @ `69.8 FPS` (`Depth16Z`) | `19.1 ms` | `85.3%` | **`140.9 Hz`** |
| **Dynamic Tier 2 (`h=280`)** | `640×480` @ `71.1 FPS` (`Bayer8Z`) | `640×280` @ `84.3 FPS` (`Depth16Z`) | `17.2 ms` | **`89.9%`** | **`155.4 Hz`** |
| **Dynamic Tier 3 (`h=200`)** | `640×480` @ `71.1 FPS` (`Bayer8Z`) | `640×200` @ `112.8 FPS` (`Depth16Z`) | `17.2 ms` | **`88.2%`** | **`183.9 Hz`** |
| `roi120` (Fixed) | `640×480` @ `60.9 FPS` (`Bayer8Z`) | `640×200` @ `122.7 FPS` (`Depth16Z`) | Static | `88.8%` | **`183.6 Hz`** |
| `turbo260` (Fixed) | `640×180` @ `136.8 FPS` | `640×160` @ `148.4 FPS` | Static | `74.0%` | **`285.2 Hz`** |
| `turbo300` (Fixed) | `320×180` @ `169.3 FPS` | `640×160` @ `156.2 FPS` | Static | `70.3%` | **`325.5 Hz`** |

---

## 2. Multi-Vendor GPU Roofline & Live VR Compute Overhead

<img class="kononect-fig-light" src="/kononect/figures/chart2_gpu_backends_and_overhead.png" alt="Kononect v2.0 Chrono-ROCm HIP Graph vs DirectML & Live VR Overhead" />
<img class="kononect-fig-dark" src="/kononect/figures/chart2_gpu_backends_and_overhead_dark.png" alt="Kononect v2.0 Chrono-ROCm HIP Graph vs DirectML & Live VR Overhead" />

### 2.1 Micro-Benchmarks (`kononect-bench --iters 60`, AMD RX 6800S `gfx1032`)

| Workload | ONNX DirectML Baseline | **Kononect Chrono-ROCm HIP Graph** | Speedup | Notes |
|---|---:|---:|---:|---|
| **`ViTPose++-Small` (`balanced` / `eco`)** | `28.03 ms` (`35.7 Hz`, `p95=31.12 ms`) | **`3.50 ms` (`285.7 Hz`, `p95=3.73 ms`)** | **`8.01×`** | Single-launch `hipGraphExec` + fused crop & DARK-Pose |
| **`ViTPose++-Base` (`mocap`)** | `12.82 ms` (`78.0 Hz`, `p95=13.07 ms`) | **`7.98 ms` (`125.4 Hz`, `p95=8.47 ms`)** | **`1.61×`** | Load-time MoE expert-0 folding (`252 → 172 MB`) |
| **`KinectST-OccNet v7` (48-frame ST-GT)** | `~1.8 ms` (CPU fallback) | **`~1.1–1.5 ms`** (`0.00 ms` when visible) | — | Smart occlusion/glitch gated on GPU |
| **Hardware `Bayer8Z` Decoder (`640×480`)** | N/A | **`1.07 ms` (`932.7 FPS`)** | — | Bit-exact Numba `@njit(nogil=True)` UYVY-3ch |
| **Hardware `Depth16Z` Decoder (`640×480`)** | N/A | **`2.31 ms` (`433.0 FPS`)** | — | Fused Numba `nogil` + X-flip + meter LUT |

### 2.2 Live End-to-End 120.0 Hz Amethyst VR Compute Overhead

| Preset (`--quality`) | Sensor Rate (`RGB + Depth`) | Output Rate | Total Host CPU | RX 6800S dGPU Duty | System RAM |
|---|---|---:|---:|---:|---:|
| *Unoptimized Baseline* | `121.2 Hz` | `120.0 Hz` | `13.42%` | `~40%` | `~680 MB` |
| **`balanced` (default `--amethyst`)** | **`126.9 Hz`** (`extreme`) | **`120.00 Hz`** (`dt=8.33±0.70 ms`) | **`4.94%`** (`0.79` core) | **`~9.5%`** idle / **`~20%`** active (`0%` Seg!) | **`584 MB`** |
| **`eco` (heavy VR titles)** | `121.4 Hz` (`max`) | **`120.00 Hz`** | **`5.21%`** (`0.83` core) | **`~9.5%`** idle / **`~14%`** active (`<=40 Hz` cap) | **`621 MB`** |
| **`mocap` (standby / max fidelity)** | **`126.9 Hz`** (`extreme`) | **`120.00 Hz`** | **`3.30%`** standby (`0.53` core) | **`0.0%`** standby / **`~40%`** active full rate | **`672 MB`** |

---

## 3. Strict-Blind 3D Accuracy & Severe-Occlusion Ablations

<img class="kononect-fig-light" src="/kononect/figures/chart3_blind_occlusion_accuracy.png" alt="Kononect v2.0 Severe Occlusion Disambiguation & Strict-Blind Accuracy" />
<img class="kononect-fig-dark" src="/kononect/figures/chart3_blind_occlusion_accuracy_dark.png" alt="Kononect v2.0 Severe Occlusion Disambiguation & Strict-Blind Accuracy" />

Evaluated on **8,765 strictly unseen real Xbox 360 Kinect 1473 RGB-D frames** across 3 severe-occlusion and extreme-pose datasets:

| Strict-Blind Dataset | Preset | Blind Mean Reproj (`p95`) | Quiet 3D Jitter (`p95`) | Body Jumps `>25 cm` | Z-Spikes `>20 cm` | L/R Collapses `<4.5 cm` |
|---|---|---:|---:|---:|---:|---:|
| **3-Min Extreme Blanket/Floor Rolls** (`t≥135s`, 5,847 fr) | `balanced` (`small`) | **`5.93 px`** (`9.7 px`) | **`0.37 mm`** (`1.52 mm`) | `235` (**-74.1%**) | `20` (**-89.5%**) | **`6`** (**-98.7%**) |
| **3-Min Extreme Blanket/Floor Rolls** (`t≥135s`, 5,847 fr) | `mocap` (`base`) | `6.97 px` (`14.1 px`) | **`0.38 mm`** (`2.21 mm`) | `241` (**-73.5%**) | **`18`** (**-90.5%**) | `40` (**-91.0%**) |
| **60s Chair Occlusion Stress** (`t≥35s`, 1,104 fr) | `mocap` (`base`) | **`5.48 px`** (**`9.8 px`**) | `0.60 mm` (`2.66 mm`) | — | **`0`** | **`2`** |
| **60s Chair Occlusion Stress** (`t≥35s`, 1,104 fr) | `balanced` (`small`) | `5.94 px` (`12.1 px`) | `0.62 mm` (`2.50 mm`) | — | **`0`** | **`1`** |
| **Extreme Crawl / Floor / Kicks** (`t≥50s`, 1,814 fr) | `mocap` (`base`) | `7.57 px` (`16.7 px`) | `0.86 mm` (`5.11 mm`) | `83` (**-77.8%**) | **`3`** | **`3`** |

---

## 4. Multikonnect v3.2 Dual-Camera 60-Second Stress-Test (Kinect 1473 + PS3 Eye)

Evaluated **end-to-end un-cached** across `1,780` real synchronized frames (`60.0 s`, `0` dropped frames, `0.1–7.0 ms` inter-camera skew) covering walking, `360°` spins, floor crouching, chair occlusions, and high kicks. Secondary camera calibration was solved **strictly causally** from the first `10 s` (`0–10 s` walk) via Hybrid Essential-Matrix + Metric Depth Scale (`AutoRecalibrator`), leaving `10–60 s` completely blind:

| Metric (`1,780` Real Frames, Un-Cached) | Baseline v3.0 | **Multikonnect v3.2** | Improvement |
|---|---:|---:|---|
| **Fusion Step Latency / Rate** | `31.4 ms` (`31.8 Hz`, p95 `50.3 ms`) | **`21.1 ms` (`47.4 Hz`, p95 `26.6 ms`)** | **`+49%` faster (`-47%` p95 spike)** |
| **Secondary (`ps3eye0`) Median Reproj** | `16.01 px` | **`11.39 px`** (`9.7 px` Occlusion) | **`-28.9%`** (`-36%` Occlusion) |
| **3D Foot Reproj (`ps3eye0`)** | `9.45 px` | **`8.31 px`** | **`-12.1%`** |
| **3D Bone Rigidity (All 19 Bones)** | `32.9 mm` (`p95 94.9 mm`) | **`16.1 mm`** (`p95 49.9 mm`) | **`-51.1%` (2.0× more rigid)** |
| **3D Shin Rigidity (Knees → Ankles)** | `36.6 mm` (`p95 90.9 mm`) | **`22.8 mm`** (`p95 52.7 mm`) | **`-37.7%`** |
| **Background Z-Spikes (`> 80 cm`)** | `64` | **`0`** | **`-100.0%`** |
| **Bilateral L/R Collapses** | `262` | **`105`** (`261` swaps fixed) | **`-59.9%`** |
| **3D Teleport Jumps (`> 20 cm`)** | `1,067` | **`621`** (`Fast: 67 → 13`) | **`-41.8%`** (`-81%` Fast) |
| **False Camera-Bump Triggers** | — | **`0`** (`LOCKED` 100%) | **Zero false triggers** |
