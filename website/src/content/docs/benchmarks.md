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

## 4. Multikonnect v3.3 Dual-Camera 60-Second Stress-Test (Kinect 1473 + PS3 Eye)

Evaluated **end-to-end un-cached** across `1,780` real synchronized frames (`60.0 s`, `0` dropped frames, `0.1–7.0 ms` inter-camera skew) covering walking, `360°` spins, floor crouching, chair occlusions, and high kicks. Secondary camera calibration was solved **strictly causally** from the first `10 s` (`0–10 s` walk) via Hybrid Essential-Matrix + Metric Depth Scale (`AutoRecalibrator`), leaving `10–60 s` completely blind:

| Metric (`1,780` Real Frames, Un-Cached) | Baseline v3.0 | v3.2 | **Multikonnect v3.3** | Total Gain vs. v3.0 |
|---|---:|---:|---:|---|
| **Fusion Step Latency / Rate** | `31.4 ms` (`31.8 Hz`, p95 `50.3 ms`) | `21.1 ms` (`47.4 Hz`, p95 `26.6 ms`) | **`11.79 ms` mean / `11.56 ms` med (`84.8–86.5 Hz`, p95 `14.10 ms`)** | **`2.66×` faster (`-72%` p95)** |
| **Batched GPU Pose (`B=2`)** | `~18.0 ms` | `11.79 ms` (seq) | **`7.97 ms` med** (`5.45 ms` pure HIP Graph!) | **`2.26×` faster** |
| **CPU Solver + Biomechanics (`@njit`)** | `~6.0 ms` | `9.47 ms` (`5.38 + 4.09 ms`) | **`0.643 ms`** (`0.550 ms` fuse + `0.093 ms` biomech) | **`14.7×` faster vs. v3.2!** |
| **Secondary (`ps3eye0`) Median Reproj** | `16.01 px` | `11.39 px` | **`11.12 px`** (`9.5 px` Occlusion!) | **`-30.5%`** |
| **3D Foot Reproj (`ps3eye0`)** | `9.45 px` | `8.31 px` | **`8.20 px`** | **`-13.2%`** |
| **3D Bone Rigidity (All 19 Bones)** | `32.9 mm` (`p95 94.9 mm`) | `16.1 mm` (`p95 49.9 mm`) | **`15.8 mm` (`p95 49.8 mm`)** | **`-52.0%` (2.1× more rigid)** |
| **3D Shin Rigidity (Knees → Ankles)** | `36.6 mm` (`p95 90.9 mm`) | `22.8 mm` (`p95 52.7 mm`) | **`22.0 mm` (`p95 53.4 mm`)** | **`-39.9%`** |
| **3D Teleport Jumps (`> 20 cm`)** | `1,067` | `621` | **`498`** (`-123` fewer vs. v3.2!) | **`-53.3%`** |
| **Bilateral L/R Collapses** | `262` | `105` | **`100`** (`269` swaps fixed!) | **`-61.8%`** |
| **Background Z-Spikes (`> 80 cm`)** | `64` | `0` | **`1`** | **`-98.4%`** |
| **False Camera-Bump Triggers** | — | `0` | **`0`** (`LOCKED` 100%) | **Zero false triggers** |

---

## 5. Multikonnect v3.3 Multi-Camera Scaling (`4–12` Cameras, Batched `Chrono-ROCm` + `@njit` Solver)

### 5.1 Live Batched `ChronoViTPoseHIP` Micro-Benchmark (`RX 6800S`, `0.0000 px` Bit-Exact Parity!)

| Batch Size (`B` Views in 1 HIP Graph Launch) | `ViTPose++-Small` (`balanced`) | Per-Camera Cost (`Small`) | `ViTPose++-Base` (`mocap`) | Max Parity Drift vs. `B=1` |
|---|---:|---:|---:|---:|
| **`B = 1`** | `3.46 ms` (`289.2 Hz`) | `3.46 ms/cam` | `7.49 ms` (`133.5 Hz`) | `0.0000 px` |
| **`B = 2`** | **`5.96 ms` (`167.8 Hz`)** | `2.98 ms/cam` | `12.35 ms` (`81.0 Hz`) | **`0.0000 px`** |
| **`B = 4`** | **`9.57 ms` (`104.5 Hz`)** | `2.39 ms/cam` | `22.37 ms` (`44.7 Hz`) | **`0.0000 px`** |
| **`B = 6`** | **`12.22 ms` (`81.8 Hz`)** | `2.04 ms/cam` | `33.89 ms` (`29.5 Hz`) | **`0.0000 px`** |
| **`B = 8`** | **`15.75 ms` (`63.5 Hz`)** | **`1.97 ms/cam`** | `42.47 ms` (`23.5 Hz`) | **`0.0000 px`** |

### 5.2 Live End-to-End `4–12` Camera Rig Throughput & 3D Accuracy (`RX 6800S` + `@njit`)

Measured live on RX 6800S (`ViTPose++-Small` batched) + `@njit` `MultikonnectSolver3D` (true `N × N` pairwise L/R consensus + 2-ray RANSAC Huber IRLS + Depth-Only refinement) + `@njit` `BiomechanicalSanityChecker` under `1.8 px` noise and `20%` independent per-camera random occlusion:

| Studio Rig Configuration | GPU Batch (`ms`) | `@njit` Fuse (`ms`) | `@njit` Bio (`ms`) | Total E2E (`ms`) | Live Rig Throughput | 3D MPJPE (`mm`) |
|---|---:|---:|---:|---:|---:|---:|
| **4 Cameras** (`1 RGB-D + 3 RGB`, `B=4`) | `9.00 ms` | `0.510 ms` | `0.088 ms` | **`9.59 ms`** | **`104.2 Hz`** | **`10.06 mm`** |
| **6 Cameras** (`2 RGB-D + 1 Depth + 3 RGB`, `B=6`) | `12.45 ms` | `0.667 ms` | `0.083 ms` | **`13.20 ms`** | **`75.8 Hz`** | **`8.47 mm`** |
| **8 Cameras** (`2 RGB-D + 1 Depth + 5 RGB`, `B=8`) | `16.06 ms` | `0.781 ms` | `0.092 ms` | **`16.94 ms`** | **`59.0 Hz`** | **`7.04 mm`** |
| **12 Cameras (All Views, `B=8+4`)** | `25.15 ms` | `1.021 ms` | `0.095 ms` | **`26.27 ms`** | **`38.1 Hz`** | **`5.56 mm`** |
| **12 Cameras (`--max-views 6`)** | `12.64 ms` | `0.794 ms` | `0.098 ms` | **`13.53 ms`** | **`73.9 Hz`** | **`7.16 mm`** |
| **12 Cameras (`--max-views 4`)** | `9.08 ms` | `0.679 ms` | `0.086 ms` | **`9.84 ms`** | **`101.6 Hz`** | **`9.54 mm`** |
