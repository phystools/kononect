---
title: "Benchmarks & Silicon Roofline"
description: "Primary-source v3.8.0 Xbox 360 Kinect 1473 silicon roofline, 186.8 Hz BodyTracker, opt-in 32-ch KinectBioHybrid-OOF v11, CUDA/ROCm-SDK-less kononect.chrono_e2e on ChronoEngine v0.1.2, ViTPose VGPR push, 360° calibration, 60 Hz Studio, and 120 Hz Recorder."
---

Every measurement reported below was captured directly from live **Xbox 360 Kinect 1473 (`PS1080A6`, FW `5.1.4` + Bank B `bulk_3072_v3` `CRC 0x34A6`)** hardware, **strictly unseen temporal holdouts (`8,765` real RGB-D frames + trenchcoat/baggy blind-25% 3-cam GT clips + pitch-dark `r10` clip + 480-window friend Blind25 + OOF/swap/Necker benchmarks)**, and live GPU/Studio/Recorder benchmarks on **AMD Ryzen 9 6900HS + AMD Radeon RX 6800S (`gfx1032`) + Radeon 680M iGPU (`gfx1035`)**.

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

---

## 6. v3.5.0 Chrono Multi-Vendor GPU & First-Class iGPU Acceleration

Verified live with **0 WDDM stalls** on **AMD Radeon RX 6800S (`HIP[0] gfx1032`, 32 CUs @ 1975 MHz)** and **AMD Ryzen 680M iGPU (`HIP[1] gfx1035`, 12 CUs @ 2400 MHz)**, plus **14/14 AMD HIPRTC** cross-compile targets (`gfx1010, gfx1030, gfx1032, gfx1035, gfx1100, gfx1103, gfx1150, gfx1151, gfx1200, gfx1201, gfx90a, gfx942, gfx950, gfx90c`) and standalone **Chrono-CUDA** (`nvrtc` + `cuGraphLaunch` with Blackwell `sm_120 -> compute_90` PTX fallback):

| Device & Workload | Prior / DirectML Baseline | **v3.5.0 Chrono Graph** | Speedup / Throughput | Numerical Parity |
|---|---:|---:|---:|---|
| **RX 6800S `ViTPose++-Small` (`B=1`, yield/fast)** | `28.03 ms` (DML) / `3.80 ms` (v3.3) | **`3.34 ms` (yield) / `3.37 ms` (fast)** | **`299.1 Hz`** (`8.38×` vs DML) | `max_diff=2.96e-4` vs ORT-CPU |
| **RX 6800S `ViTPose++-Small` (`B=2 / 4 / 8`)** | `5.91 / 9.25 / 17.38 ms` | **`5.15 / 8.14 / 14.45 ms`** | **`388.6 / 491.2 / 553.5 v/s`** | **`0.000000 px`** vs `B=1` |
| **RX 6800S `ViTPose++-Base` (`B=1 / 2 / 4`)** | `8.54 / 13.34 / 23.08 ms` | **`7.16 / 11.49 / 20.16 ms`** | **`139.7 Hz` / `174.1` / `198.5 v/s`** | `max_diff=4.77e-4` / `0.000000 px` |
| **RX 6800S `KinectST-OccNet v7` (12-ch)** | `3.55 ms` (ORT-CPU) / `1.60–1.92 ms` | **`0.668–0.734 ms`** | **`1,360–1,497 Hz`** (`2.2–2.7×`) | `pos=7.15e-7` vs ORT-CPU |
| **RX 6800S `KinectST-OccNet v8` (16-ch)** | — | **`0.630–0.652 ms`** (`0.769 ms` verifier) | **`1,300–1,588 Hz`** | `max_diff=1.55e-6..4.11e-6` |
| **Ryzen 680M iGPU `ViTPose++-Small` (`gpu="igpu"`)** | `34.29 ms` (`29.2 Hz`, `DML-1`) | **`6.91 ms` (bench) / `7.15 ms` (`B=1`)** | **`139.8–144.7 Hz` (`4.80×` vs DML!)** | **`0.0000000`** vs RX 6800S |
| **Ryzen 680M iGPU `ViTPose++-Small` (`B=2 / 4`)** | — | **`11.03 ms` / `20.44 ms`** | **`181.3 / 195.7 v/s`** | **`0.000000 px`** vs `B=1` |
| **Ryzen 680M iGPU `ST-OccNet v8` (16-ch)** | `0.90 ms` (`v7` DML-1) | **`0.773 ms`** (`0.902 ms` verifier) | **`1,294 Hz`** | `max_diff=4.53e-6` vs ORT-CPU |
| **Ryzen 680M iGPU Full `BodyTracker(gpu="igpu")`** | — | **`10.43 ms` mean (`10.26 ms` p50)** | **`95.9 Hz` full end-to-end!** | `Chrono-ROCm(gfx1035)` |

---

## 7. v3.5.0 End-to-End `BodyTracker`, Zero-Copy Capture, Codecs, 12-Cam Solver & Amethyst SHM

### 7.1 `BodyTracker` End-to-End & Pure CPU Sub-Stage Speedup (`640×480` Real Trenchcoat Clip, RX 6800S + 16-ch `v8.onnx`)

| Metric | Pre-v3.5 Baseline | **v3.5.0 Optimized** | Speedup / Notes |
|---|---:|---:|---|
| **`BodyTracker` E2E (`async_seg=True`, 100 fr)** | `16.06 ms` warm (`62.3 Hz`, `p95=33.8 ms`) | **`5.94 ms` mean (`5.86 ms` p50, `7.01 ms` p95)** | **`168.5 Hz`** (`2.70×` vs warm; `12/12` pre-warmed `@njit` kernels) |
| **`BodyTracker` Hot Path (`pose + ingest + st + pred`)** | `11.90 ms` (`84.1 Hz`) | **`5.08 ms` mean (`4.98 ms` p50)** | **`196.7 Hz`** (`pose 3.61` + `ingest 1.44` + `st 1.04` + `pred 0.04 ms`) |
| **Pure CPU Sub-Stages (`micro_bench.py`)** | `6.998 ms` | **`0.954 ms`** (`-6.044 ms/frame`) | **`7.34×` faster** (`ingest_body 1.97→0.29`, `occ_kin+IK 1.95→0.13`, `pred 0.53→0.04 ms`) |
| **Negative-Stride Input (`rgb[:, ::-1]`, `depth[:, ::-1]`)** | `2,537 ms` (Numba layout recompile) | **`5.03–5.49 ms`** | **`~460×` stall eliminated** via C-contiguous guards; `cv2.getNumThreads()` preserved (`16→16`) |
| **Exact A/B Trajectory Parity (`v8` & `v7`, `async_seg=False`)** | Reference | **`0.0000 mm` mean / `0.0010 mm` max** | **`100.00%`** state match (`njit` vs pure-Python `0.0000 mm`) |

### 7.2 Zero-Copy Capture, Codecs, `MultikonnectSolver3D` (`2–12` Cams) & `AmethystBridge` (`0.00e+00` Bit-Exact Parity)

| Subsystem / Kernel | Pre-v3.5 | **v3.5.0 Zero-Copy / Vectorized** | Speedup |
|---|---:|---:|---:|
| **`Bayer8Z` Decoder (`640×480`, Numba `@njit`)** | `2.279 ms` | **`0.581 ms` (`1,720 FPS`)** (`0.415 ms` all-`0x66`) | **`3.92×`** |
| **`Depth16Z` + X-Flip + LUT (`640×480`, Numba `@njit`)** | `3.189 ms` | **`1.304 ms` (`767 FPS`)** | **`2.45×`** |
| **Fused 11-Bit Raw Unpack + Flip + LUT (`@njit` / NumPy)** | `6.306 ms` | **`0.695 ms`** (`@njit`) / **`3.866 ms`** (in-place NumPy) | **`9.1×`** / `1.63×` |
| **`KinectCamera.stream()` Event Wakeup (`wait_latest`)** | `~15,600 µs` (Windows sleep) | **`78.2 µs` median** (`threading.Condition`) | **`200×`** |
| **`MultikonnectSolver3D.fuse()` (2 / 4 / 6 / 8 / 12 Cams)** | `1.105 / 0.736 / 0.929 / 1.069 / 0.951 ms` | **`0.167 / 0.188 / 0.304 / 0.319 / 0.374 ms`** | **`2.5× – 6.6×`** |
| **`MultikonnectTracker` 120 Hz `predict()`** | `375.3 µs` | **`147.6 µs` mean (`124.1 µs` p50)** | **`2.54×`** |
| **`AmethystSharedMemoryBridge.publish()`** | `370.5 µs` (`309.9 µs` p50) | **`135.4 µs` mean (`112.7 µs` p50)** | **`2.74×`** (`0.00e+00` quat diff) |

---

## 8. v3.5.0 Multi-Modal 16-Ch `KinectST-OccNet v8` + Physics-Guarded Limb IK & Local `hipGraph` Chrono Trainer

### 8.1 Strict-Blind Holdout Accuracy (`eval_blind_v8_ik.py`, Last-25% Unseen Frames)

Multi-Modal 16-ch `KinectST-OccNet v8` (`782,154` params, `3.175 MB` ONNX) trained on **Colab Blackwell G4** (`325,384` windows across 28 regimes & 26 corruption modes: **`Val VIS = 1.04 cm`**, **`OCC = 7.06 cm`**, **`BLACK/GLITCH = 3.78 cm`**, **`BONE = 0.81 cm`**) paired with physics-guarded SOTA Limb IK (`kononect.ik_solver`, strictly `OCCLUDED`-only with zero `RAY_SOLVED` corruption and Z-only bilateral crossed-leg capsule separation):

| Blind Holdout Clip (Last 25% Unseen) | Model / Mode | All Joints (`mm`) | Lower Body (`mm`) | Knees (`mm`) | Ankles (`mm`) | L/R Swap | Delta vs. `v7_IK` |
|---|---|---:|---:|---:|---:|---:|---|
| **Black Trenchcoat (`clipB_trench`)** | Pre-v3.5 `v7_IK` (12-ch) | `169.6` | `213.7` | — | `330.4` | — | Baseline |
| **Black Trenchcoat (`clipB_trench`)** | **`v8_IK` (16-ch + Limb IK)** | **`162.8`** | **`207.4`** | **`235.3`** | **`294.7`** | **`0.0%`** | **`-6.8 mm` all / `-6.3 mm` lower / `-35.7 mm` blind ankles** |
| **Baggy Clothing (`clipA_baggy`)** | **`v8_noIK` (16-ch)** | **`159.5`** | **`209.5`** | **`231.5`** | `327.3` | `0.0%` | Beats `v7_IK` (`159.6 / 211.4`), eliminates `DML1-Seg` boundary sensitivity (`-75.0 mm` ankles vs `v7_noIK`) |
| **Baggy Clothing (`clipA_baggy`)** | **`v8_IK` (16-ch + Limb IK)** | `161.2` | `214.3` | `241.3` | `331.4` | `0.0%` | Zero `RAY_SOLVED` corruption; `HIP[0]` vs ORT `4.11e-6` |

### 8.2 Local Zero-PyTorch RX 6800S `hipGraph` Chrono Trainer (`kononect/chrono_trainer.py`)

Verified live on local **AMD Radeon RX 6800S (`gfx1032`, 8 GB VRAM)** in `kinect_re\.venv` with **zero PyTorch installed** (20/20 layers finite-difference analytical gradcheck PASS, 0 WDDM TDR stalls, direct opset-17 ONNX export verified against ORT `max_diff ≤ 5.30e-6` and live `ChronoSTOccNetV5HIP` `max_diff ≤ 3.93e-6`):

| Trainer Configuration (`B=128`, 16-ch `KinectST-OccNet v8`) | Step Time | Throughput | Convergence / Notes |
|---|---:|---:|---|
| **RX 6800S FP32 Ungraphed (`chrono_hip`)** | `36.88 ms/step` | `3,470 seqs/s` | Baseline native HIP kernels |
| **RX 6800S RDNA2 `v_dot2c` TC (`chrono_hip`)** | `31.54 ms/step` | `4,058 seqs/s` | `1.17×` via Wave32 FP16/FP32 GEMMs |
| **RX 6800S Chrono Full-Step `hipGraph` (`--bench`)** | **`28.64 ms/step`** | **`4,470 seqs/s`** | **`1.29×`**, `14 ms` graph capture, 0 WDDM stalls |
| **RX 6800S Real Warm-Start (`v7.onnx → v8`, 16K syn + real, 6 ep)** | **`30.00 ms/step`** | **`4,267 seqs/s`** | **`25.74 s` total** (`Val VIS 1.30→1.08 cm`, `OCC 7.89→7.24 cm`, `BLACK/GLITCH 7.56→5.42 cm`, `BONE 0.98→0.90 cm`) |
| **PyTorch Full-Step `CUDAGraph` (Projected 260K Full Train)** | — | — | Blackwell G4 **`6.0 s` scratch / `3.6 s` warm** (`13.3×`), H100 `5.3 s / 3.2 s`, A100 `10.6 s / 6.4 s`, L4 `29.0 s / 17.4 s`, T4 `83.5 s / 50.1 s`, Linux ROCm `49.6 s / 29.8 s` |

---

## 9. v3.5.0 Kononect Studio (`60+ Hz` Zero-Freeze), Avalonia 11 GPU Prototype (`171 FPS`) & `120.0 Hz` Headless Recorder

### 9.1 Kononect Studio (`kononect/studio.py`) — Live Smoothness & Canvas Composition (`1013×711` Real Trenchcoat Clip)

| Benchmark Scenario | Pre-v3.5 | **v3.5.0 Triple-Buffered + SHM Skeleton** | Gain |
|---|---:|---:|---|
| **Live Window: Quad Pre-Skeleton** | `12–16 Hz` | **`60.3 Hz`** (GUI `_tick` **`0.23 ms`** mean / `0.59 ms` p95) | **`4–5×`** smooth 60 Hz |
| **Live Window: During `BodyTracker` Init (`7.5 s`)** | **`0.0 Hz` (`630.7 ms` GIL freeze)** | **`58.9 Hz`** (**ZERO freeze**, GUI `_tick` **`0.27 ms`** mean) | **Isolated `SharedMemory` subprocess** |
| **Live Window: Quad + Active Skeleton** | Timeout (`>16.3 s`) / `13.6 Hz` | **`62.7 Hz`** (GUI `_tick` **`0.29 ms`**, `16/20` skel @ `61.8 Hz`) | **`4.6×`** + live on-pane countdown badge |
| **`compose_studio_canvas` Quad / Quad+Skel** | `69.64 ms` / `73.39 ms` | **`7.83 ms` (`127.7 Hz`) / `12.38 ms` (`80.8 Hz`)** | **`8.9×` / `5.9×`** |
| **`compose_studio_canvas` Stereo Align / Split / Depth / RGB** | `113.56 / 21.59 / 15.27 / 1.69 ms` | **`4.30 / 2.38 / 2.09 / 0.51 ms`** (`232–1,975 Hz`) | **`26.4× / 9.1× / 7.3× / 3.3×`** |

### 9.2 Avalonia 11 1-Copy GPU Shader Prototype (`studio_avalonia/`, `1280×720` GPU-Synced, 300 fr/scenario, `0/0/0` GC Across 2,400 fr)

| Scenario (SkiaSharp `ISkiaSharpApiLeaseFeature` + `SKRuntimeEffect` SkSL) | Copies/fr | Upload/CPU | Total Mean (`P95`) | Achievable FPS | Traffic/fr |
|---|---:|---:|---:|---:|---:|
| **GPU 1-Copy: Depth Only (`Rg88 -> GPU Turbo`)** | **1** | `0.12 ms` | **`1.77 ms`** (`2.42 ms`) | **`566 FPS`** | **`0.59 MiB`** |
| **GPU 1-Copy: RGB-D Stereo Align (GPU Parallax Shader)** | **1** | `0.25 ms` | **`2.19 ms`** (`2.71 ms`) | **`456 FPS`** | **`1.76 MiB`** |
| **GPU 1-Copy: Split (`RGB BGRA + Depth Rg88`)** | **1** | `0.28 ms` | **`2.93 ms`** (`3.94 ms`) | **`341 FPS`** | **`1.76 MiB`** |
| **GPU 1-Copy: 3D Point Cloud + 20-Joint Skeleton** | **1** | `0.17 ms` | **`3.22 ms`** (`4.08 ms`) | **`311 FPS`** | **`0.42 MiB`** |
| **GPU 1-Copy: Full Studio Quad (All 4 Panes + Skel)** | **1** | `0.40 ms` | **`5.84 ms`** (`6.73 ms`) | **`171 FPS`** | **`2.18 MiB`** |
| **GPU 1-Copy: Recorder Mini (15 Hz Decoupled) / Preview Off** | **1 / 0** | `0.27 / 0.00 ms` | **`1.65 / 0.56 ms`** | **`608 / 1,803 FPS`** | **`1.76 / 0.00 MiB`** (`0.2% CPU@15Hz`) |
| *Naive CPU Baseline (5-copy C# JIT Colorize+Align+Staging)* | *5* | *3.73 ms* | *5.60 ms (7.55 ms)* | *179 FPS* | *11.13 MiB* (`6.3–18.9×` more traffic) |

### 9.3 Headless `120.0 Hz` Recorder & Fast Post-Blur (`kononect/recorder.py`, Noisy `640×480` Kinect RGB-D)

| Recorder Benchmark | Pre-v3.5 | **v3.5.0 Async Parallel Writer** | Speedup / Notes |
|---|---:|---:|---|
| **Headless 120 Hz (`none` / `blur-face` / `depth-and-pose`)** | `39.0 / 39.0 / 53.5 Hz` | **`120.0 / 120.0 / 120.0 Hz`** (`240/240f`, **`0` drops**) | **`3.08×`** (`0 Hz` preview by default for CLI) |
| **2-Cam `Kinect + PS3 Eye` @ 120 Hz (ring-clobber safe)** | — | **`120.4 Hz`** (`write_frame` **`0.991 ms`** mean, `0` drops) | `240/240` bit-exact `.kdepz` + `.zip` verified |
| **Fast Post-Blur (`--blur-mode after`, 2-cam 60 fr)** | — | **0 capture-time face detections → `0.31 s` parallel post-blur** | Face sharpness `127.5→0.5`, body crisp `126.0`, 0 temp leaks |
| **`depth_m → uint16` / Compact Preview Panel (`320×240`)** | `1.537 ms` / `8.875 ms` | **`0.304 ms`** (`5.1×`) / **`0.78 ms`** (**`11.4×`**) | Zero-swizzle `QImage.Format_BGR888` (`0.37 ms`) |

---

## 10. v3.6.0 360° Depth-Silhouette Body Calibration, Volumetric Depth-Core Refinement & 0-Lux Dark-Room Fallback

Verified end-to-end (`SILHOUETTE_WIRING_VERIFIED_OK`, **`41/41` `pytest` passing**, `STUDIO_LIGHTWEIGHT_PURITY_OK` with `onnxruntime`/`torch`/`numba`/`scipy`/`PIL` blocked, **`0.0001 mm`** exact `@njit` vs. pure-Python parity):

### 10.1 Pure-CPU `kononect/silhouette_skeleton.py` Micro-Benchmarks & Safety Controls (`640×480` Depth)

| Operation / Safety Check | `p50` | `p95` | Notes |
|---|---:|---:|---|
| **`estimate_skeleton_from_depth_silhouette` (with `person_mask`)** | **`0.625 ms`** | `1.121 ms` | Mean `0.708 ms`; `0.0001 mm` `@njit` vs. pure-Python parity |
| **`estimate_skeleton_from_depth_silhouette` (auto-seg, 5 real clips)** | **`1.64–1.90 ms`** | `2.80 ms` | Zero-RGB coarse-to-fine foreground CC + medial-axis ridge |
| **`refine_joints_with_silhouette_volume` (masked / auto-seg)** | **`0.227 ms`** / `1.45–1.67 ms` | `0.336 ms` | C1 volumetric depth-core slab + safe 3D free-space carving |
| **`TurnaroundBodyCalibrator.update` (auto-seg)** | `3.012 ms` | `3.843 ms` | Runs off GUI thread in Studio (`_StudioCalibratorWorker`) |
| **Foreground Chair Occluder (`1.15–1.20 m`) + Black-Cloth IR Void (`depth=0`)** | **`0.00 cm` shift** | — | Strictly skips occluders, IR voids, and floor-contact ankles |

### 10.2 Strict-Blind 3-Cam GT Accuracy & End-to-End `BodyTracker` Runtime (`RX 6800S`, 16-Ch `v8_IK`)

- **Live `BodyTracker` Runtime (`bench_opt.py`, `use_silhouette_refinement=True` default, `async_seg=True`):** **`6.10 ms` mean (`164.0 Hz`, `p50=6.00 ms`, `p95=7.29 ms`)**; hot path **`5.57 ms` (`179.4 Hz`)** (`pose_nodet 3.61 ms`, `ingest_tot 1.93 ms`, `st_occnet 1.00 ms`, `predict 0.03 ms`).
- **Studio `360° Calibrate` Live Smoothness:** **`61.3 Hz`** Quad + Active Skeleton (`GUI _tick` `0.30 ms` steady / `0.36 ms` during live 360° scan → auto-save `body_calibration.json` → `Clear 360° Calib`, zero GPU restarts).

| Blind Holdout Clip (Last 25% 3-Cam GT, mm) | Configuration | All (`mm`) | Lower (`mm`) | Knees (`mm`) | p90 Lower (`mm`) | Z-Bleed | Swap | Delta |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Clip A Baggy** | v3.5 `v8_IK` baseline | `161.2` | `214.3` | `241.3` | `441.4` | `25.0%` | `6.1%` | Baseline |
| **Clip A Baggy** | **v3.6 Default (`sil=True`, no scan)** | **`160.7`** | **`212.0`** | **`229.0`** | **`436.9`** | **`24.2%`** | **`5.1%`** | **`-12.3 mm` knees / `-2.3 mm` lower / `-0.5 mm` all** |
| **Clip B Trenchcoat** | v3.5 `v8_IK` baseline (`sil=False` `#76` / `#68`) | `162.8` (`166.0` / `163.3`) | `207.4` (`210.9`) | `235.3` (`239.7`) | `417.9` (`431.1`) | `25.4%` (`28.1%`) | `0.0%` | Baseline |
| **Clip B Trenchcoat** | **v3.6 Default (`sil=True`, no scan)** | **`162.0`** | `211.2` | `239.2` | `442.5` | `26.8%` | **`0.0%`** | **`-4.0 mm` vs `sil=False` (`166.0`) / `-0.8 mm` vs v3.5 (`162.8`)** |
| **Clip B Trenchcoat** | **v3.6 + 360° Calib (`train75` JSON, `Q>=0.80`)** | **`154.3`** | **`194.6`** | **`210.3`** | **`405.5`** | **`21.6%`** | **`0.0%`** | **`-9.0 mm` all (`163.3→154.3`) / `-16.3 mm` lower / `-29.4 mm` knees / `-25.6 mm` p90 / `-6.5 pp` Z-bleed** |

### 10.3 `0-Lux` Pitch-Dark Fallback (`use_silhouette_dark_fallback=True`)

| Dark-Room Test Scenario | Result | Notes |
|---|---|---|
| **Live `BodyTracker` Lights-Off Transition (`0-lux`)** | **`10/10` active** (`torso_z=1.98 m`) | Seamless RGB → depth-silhouette `RAY_SOLVED` continuity without corrupting RGB bone learning |
| **Live `BodyTracker` Cold-Start in Pitch Dark (`0-lux`)** | **`8/8`–`12/12` active** (`0/8` empty-room false ghosts) | Mirrored Optical Near Mode (`dcol=0/32/48`) parity `<= 0.0705 px` |
| **Standalone Zero-RGB on Real Pitch-Dark `r10` (`luma=0.07`, 99% IR)** | **`torso 16.3 cm` / `hips 16.9 cm` / `body13 22.9 cm`** | **`1.79 ms`** CPU (`p50`), `100%` valid frames on blind last-25% holdout |

---

## 11. v3.7.0 Async Overlap, `MultikonnectRig` O(1) Ring, Zero-Copy Studio SHM, Opt-In `KinectBioHybrid-SwivelIK v10.3` & Zero-Lag Stabilizer

Verified across all 4 Stage-2 release gates (`STAGE2_AUDIT_VERIFIED_OK`, **`41/41` `pytest` passing**, `STUDIO_LIGHTWEIGHT_PURITY_OK`, zero breaking changes vs. `v3.6.0`):

### 11.1 Default Runtime Speedups (Bit-Exact `v3.6.0` Blind25 Parity)

| Subsystem / Metric | `v3.6.0` Baseline | **`v3.7.0` Default** | Speedup / Parity |
|---|---:|---:|---|
| **`BodyTracker` E2E (`bench_opt.py`, RX 6800S, `async_seg=True`)** | `6.10 ms` (`164.0 Hz`) | **`5.72 ms` (`174.7 Hz`, `p50=5.68`, `p95=6.83`, `max=7.50 ms`)** | **`+10.7 Hz`** (`async_vitpose` overlap + dGPU `6 ms` yield fix; **`0.000000`** vs serial) |
| **`BodyTracker` Hot Path (`pose + ingest + st + pred`)** | `5.57 ms` (`179.4 Hz`) | **`5.55 ms` mean / `5.41 ms` p50 (`180.3 Hz`)** | `pose 3.33`, `ingest 1.90`, `st 0.94`, `pred 0.04 ms` |
| **Blind25 3-Cam GT Default Parity (Clip A / Clip B)** | `160.7 mm` / `162.0 mm` | **`159.7 mm` (`-1.0 mm`) / `162.0 mm` (`0.0 mm` exact!)** | Zero accuracy regression |
| **`MultikonnectRig` O(1) `@njit` Ring (`16-ch` `push+pack`)** | `243.3 µs` p50 (`277.7 µs` mean) | **`19.6 µs` p50 (`24.5 µs` mean)** | **`12.4×` p50** (supports `12/16/22/25-ch`, `0.000e+00` parity) |
| **`MultikonnectRig` 4-Cam `step()` (ST-16ch) & `grab_sync()`** | `1,487.0 µs` (`1,363.6 µs` p50) | **`949.4 µs` (`835.9 µs` p50)** / `grab_sync` `1.98×–2.80×` | **`1.57×` (`-537.6 µs`)** + depth-assisted async `YOLO11-Seg` |
| **Kononect Studio Render + SHM (`shm_proto=2` + `BGR888`)** | `12.13 ms/f`, `2.15 MB` SHM, `2,049 B` JSON | **`10.92 ms/f` (`-1.21 ms/f`, `-5.50 MB/f`), `1.54 MB` SHM (`-28.5%`), `512 B` binary** | **`60.0 Hz`** live Quad+Skel, **`0.24 ms`** GUI tick, `v3.6.0` `shm_proto=1` fallback |
| **Radeon 680M iGPU `B=2` ViTPose (`cu_count >= 24` GEMM gate)** | `12.64 ms` p50 | **`11.35 ms` p50 (`5.68 ms/view`)** | **`1.11×`** (`0.000000 px` parity) |

### 11.2 Opt-In `KinectBioHybrid-SwivelIK v10.3` (`st_model="v10"`) & Single-Graph `ChronoSTOccNetV10HIP`

25-ch biomechanics + persistent pre-wall `v_entry_3d` + in-graph gravity-bounded upright pelvis + batched 4-limb Swivel-IK (`models/kinect_st_occnet_v10.onnx`, `4,151,233` bytes, `2,034` ONNX nodes collapsed into **60 static GPU graph nodes**, `0%` DirectML WDDM conflict):

| Benchmark / Metric (`v10.3` vs. `v8` / Baselines) | Baseline | **`KinectBioHybrid-SwivelIK v10.3`** | Gain / Notes |
|---|---:|---:|---|
| **`ChronoSTOccNetV10HIP` RX 6800S (`HIP[0] gfx1032`)** | `6.219 ms` (ORT-CPU 2t) / `0.933 ms` (DML) | **`0.673 ms` p50 (`1,487 Hz`)** | **`9.28×`** vs CPU / **`1.39×`** vs DML; `<= 4.29e-6` 6-regime parity |
| **`ChronoSTOccNetV10HIP` Radeon 680M iGPU (`HIP[1] gfx1035`)** | `1.32 ms` (DML-1) | **`0.854 ms` p50 (`1,171 Hz`)** | `<= 4.29e-6` parity; `20×` interleaved `HIP[0]↔HIP[1]` `0.00e+00`; `14/14` `hiprtc` |
| **Local Zero-PCIe RX 6800S Training (`ChronoHipV10UnifiedTrainer`)** | `222.4 seqs/s` (`torch-directml`) | **`7,020 eff seqs/s` (`82.05 ms/step`, `4.30 min` total)** | **`31.6×`** vs DirectML (`98.9%` GPU saturation, `0.00` Colab CU!) |
| **Anatomical Feasibility (30/30 Through-Wall & Real Stream)** | `v8`: `27.8%` raw knee hyper | **`0.0%` occluded knee hyper / `0.0%` floor pen / `0.0%` pelvis inv** | `0.00026 mm` PT occluded bone error; raw jitter `-66.9%` (`98.05→32.50 mm/f²`) |
| **Unseen Through-Wall `2.5 s` (`synth_rigid_walk` / `gt3cam` lower)** | `v8`: `392.4 mm` / `165.2 mm` | **`249.8 mm` (`-142.6 mm`) / `155.4 mm` (`-9.8 mm`)** | `synth` ReAcq `-58%`; `friend_blind25` ReAcq `618.9 → 497.8 mm` (`-121.1 mm`) |
| **Paired Unseen Friend Blind25 (`480` windows)** | `v8`: `GL 53.30 cm`, `OCC 31.52 cm`, `KH 15.62%` | **`GL 32.46 cm` (`-39.1%`), `OCC 31.16 cm`, `KH 6.46%` (`2.4×` lower)** | `Bone Occ 3.26 mm` (`19×` lower than `v8`) |

### 11.3 Opt-In Zero-Lag Predictive Stabilizer (`zero_lag_stabilizer=True`)

| Evaluation Scenario | Default (`zls=False`) | **Opt-In `zls=True`** | Delta / Notes |
|---|---:|---:|---|
| **Synthetic Phase Lag (`30 Hz` / `60 Hz`) & Sudden Stop** | `+25.51 ms` / `+13.68 ms` | **`-0.87 ms` / `+0.02 ms`**, stop overshoot **`0.000–0.46 mm`** | Neural-velocity feedforward with C1 onset gating |
| **Blind25 Clip A Baggy (`v8 + ZLS`)** | `KH 48.3%`, `All13 159.7 mm` | **`KH 2.7%` (`17.9×` lower!)**, `All13 160.9 mm`, `fMax 69.3` (`>100: 0`) | Zero hard-jump outliers |
| **Blind25 Clip B Trenchcoat (`v8 + ZLS`)** | `KH 45.4%`, `Lag +64.8 ms`, `All13 162.0 mm` | **`KH 1.4%` (`32.4×` lower!)**, **`Lag +60.4 ms` (`-4.4 ms`)**, **`All13 161.5 mm` (`-0.5 mm`)** | `Knees 238.2 mm`, `Imp 68.3%` |
| **Blind25 Clip B Trenchcoat (`v10 + ZLS`)** | `Lag +64.8 ms` | **`Lag +47.9 ms` (`-16.9 ms` lower!)**, **`KH 1.9%`**, `zocc=0`, `p50=6.29 ms` | Full 25-ch `v10.3` + predictive stabilizer at `~159 Hz` |

---

## 12. v3.8.0 `186.8 Hz` `BodyTracker`, Opt-In `32-Ch` `KinectBioHybrid-OOF v11`, Zero-SDK `kononect.chrono_e2e` & ViTPose VGPR Push

### 12.1 Default Runtime Speedups, CPU Ingest, Multi-Cam ORT & ViTPose VGPR Push (Zero-Regression Parity)

| Subsystem / Kernel | Prior Baseline (`v3.7.0`) | **`v3.8.0` Verified** | Speedup / Parity |
|---|---:|---:|---|
| **`BodyTracker` E2E (`v8` default, RX 6800S, `async_seg=True`)** | `5.72 ms` (`174.7 Hz`) | **`5.35 ms` (`186.8 Hz`, `p50=5.38`, `p95=6.42 ms`)** | `0.000000` async parity; `BUG-WDDM-DML1-REINIT` & FP32 NEP-50 parity closed |
| **`OcclusionAwareTracker3D.ingest_measurement()` (`v8` 16-ch / `DEFAULT`)** | `1,326.2 µs` / `967.8 µs` | **`371.7 µs` (`p50=353.0`) / `296.5 µs` (`p50=274.0`)** | **`3.57×` / `3.26×`** (`sil_refine` **`6.24×`**; `0.000e+00` golden parity) |
| **Multi-Cam ORT (`pose_estimator_dml.py` `B=4`, `B=8`, `YOLO11n-Seg`)** | Baseline | **`-4.07 ms` (`3.26×`) / `-8.25 ms` (`3.26×`) / `-3.34 ms` (`2.93×`)** | `0.00e+00` parity |
| **ViTPose VGPR Push — Radeon 680M `ViTPose-Small` (`B=1` / `B=2`)** | `7.34 ms` / `12.59 ms` | **`6.16 ms` (`162.4 Hz`) / `10.17 ms` (`196.7 v/s`)** | **`1.19×` / `1.24×`** (`434/434` kernels `0 B` spills across `14/14` targets!) |
| **ViTPose VGPR Push — Radeon 680M `ViTPose-Base` (`B=1` / `B=2`)** | `23.59 ms` / `35.85 ms` | **`15.53 ms` (`-8.06 ms`) / `24.62 ms` (`-11.23 ms`)** | **`1.52×` / `1.46×`** (`k_flash_sdpa_192_f16` `166→111 VGPR`) |
| **ViTPose VGPR Push — RX 6800S `ViTPose-Small` (`B=1` / `B=2`)** | `3.34 ms` / `5.15 ms` | **`3.225 ms` p50 (`min 2.68`) / `4.900 ms` p50 (`min 4.27`)** | `0.000000 px` batch parity |
| **`MultikonnectRig` O(1) `@njit` Ring (`32-ch` `v11`)** | — | **`20.40 µs` p50** (`_mk_sample_v11_depth_cues` `13.20 µs`) | `0.000e+00` prefix parity vs `12/16/22/25-ch` |

### 12.2 Opt-In `32-Ch` `KinectBioHybrid-OOF v11` (`st_model="v11"`, 5th `contact_out` Head; `v8` Remains Default)

Trained **100% locally on RX 6800S** in **`4.56 min` (`273.8 s`)** on `ChronoHipV11UnifiedTrainer` (**`7,700 eff seqs/s` sustained** / up to `8,858 eff/s` pure unified = **`34.6×–39.8×` vs DirectML**, **`38/38` kernels `0 B` spills**, `0.00` Colab CU; `models/kinect_st_occnet_v11.onnx`, `4,182,267` bytes, `download_models.py --v11`):

| Unseen Holdout Metric (6-Way Ship-Gate) | `v8` (`16-ch`) | `v10.3` (`25-ch`) | **`v11` (`32-ch` OOF+Depth+Contact)** | Delta |
|---|---:|---:|---:|---|
| **`ChronoSTOccNetV11HIP` Latency (RX 6800S / Radeon 680M)** | `0.60 ms` / `0.77 ms` | `0.67 ms` / `0.85 ms` | **`0.702 ms` (`min 0.595`) / `0.885 ms`** | `<= 1.67e-6` 7-regime parity vs ORT-CPU |
| **OOF Missing-Limb MPJPE (Modes 30–34, 5/5 swept!)** | `393.8 mm` | `288.8 mm` | **`206.0 mm`** | **`-47.7%` vs `v8` / `-28.7%` vs `v10.3`** |
| **OOF Frustum Violation (`%` inside FOV)** | `13.12%` | `7.65%` | **`3.14%`** | **`-76.1%` vs `v8` / `-59.0%` vs `v10.3`** |
| **Stance Foot-Skate / 3-Bit `contact_out` Accuracy** | `18.38 mm/f` / — | `14.38 mm/f` / — | **`12.46 mm/f` / `91.26%` CT** (`-45.8%` live stance jitter) | **`-32.2%` vs `v8`** |
| **Crossed-Limb L/R Swap Recovery (`Mode 35A`)** | `342.3 mm (2.5%)` | `329.0 mm (3.8%)` | **`172.8 mm (78.8% recovery!)`** | **`+75.0 pp` / `-47.5%` MPJPE** |
| **Side-Turn Necker-Flip Recovery (`Mode 36`)** | `339.6 mm (5.4%)` | `319.0 mm (10.3%)` | **`113.5 mm (91.2% Z-Acc!)`** | **`+80.9 pp` / `-64.4%` MPJPE** |
| **Clip B `+1.8 m` Single-Joint Nose Glitch Immunity** | `535.5 mm` | `1,005.4 mm` | **`140.7 mm`** | **`-86.0%` vs `v10.3` / `-73.7%` vs `v8`** |
| **Open-Room Anti-FP Wall Guard & `2.5 s` Rigid Walk TW** | `Wall 26.7%` / `404.4 mm` | `Wall 3.87%` / `246.6 mm` | **`0/180` phantom walls · `245.5 mm` (`Wall 0.76%`)** | **`35×` less wall clip vs `v8`**, `0.0%` KH |

### 12.3 CUDA/ROCm-SDK-Less E2E Compute Engine (`kononect.chrono_e2e` on `phystools/ChronoEngine v0.1.2`)

Strictly **ZERO** `nvrtc`, `hiprtc`, `clang++`, `nvcc`, `torch`, `onnxruntime`, or `DirectML` — **`0 B` spills** across **`16/16`** portable PTX 8.0→RDNA2 kernels (`4` kernels × `gfx1030/1032/1035/1036`) + **`51/51`** prebuilt `ChronoEngine v0.1.2` `.hsaco`s:

| Portable PTX 8.0 / Single-`cuGraphLaunch` Stage | RX 6800S (`gfx1032`) | Radeon 680M (`gfx1035`) | Max Error vs FP32 Ref |
|---|---:|---:|---:|
| **10-Stage Single-`cuGraphLaunch` E2E `ST-OccNet` $O(T)$ Block** *(H2D + 2× PTX GEMM + 5× `ChronoMLOps` + 4-op `ChronoVM` + D2H)* | **`0.387 ms` p50** (`min 0.303 ms`, `2.78×` WDDM amort.) | **`0.502 ms` p50** (`min 0.422 ms`, `2.62×` WDDM amort.) | **`1.192e-06`** (`post250: 8.35e-7`) |
| **PTX `32×32` LDS-GEMM (`40 VGPR`, `(960×96)@(96×96)`)** | **`0.105 ms`** | `0.162 ms` | `2.86e-06` |
| **PTX RGB Bilinear Affine + ImageNet Norm (`640×480→3×256×192`)** | **`0.118 ms`** | `0.150 ms` | **`0.000e+00` (bit-exact)** |
| **PTX Heatmap Argmax + DARK Sub-Pixel Peak (`17×64×48`)** | **`0.096–0.105 ms`** | `0.125–0.141 ms` | **`0.000e+00` (bit-exact)** |
