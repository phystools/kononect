# Kononect — Advanced Engineering & Porting Guide

This guide is written for systems engineers, computer-vision researchers, hardware hackers, and VR/robotics developers integrating **Kononect v2.0** into custom capture pipelines, multi-vendor GPU clusters, or third-party tracking consumers.

---

## 1. Silicon Execution Model & PS1080A6 Clocking Laws

### 1.1 Decoupled Master PLL Architecture (`240 → 600 MHz`)
The PrimeSense `PS1080A6` SoC derives all internal and CMOS pixel clocks from a single programmable Master PLL (`0x2A00141C = 0x00040000 | N`, where $F_{\text{PLL}} = 12 \cdot (N + 1)\text{ MHz}$, stock $N = \text{0x13} \Rightarrow 240\text{ MHz}$):

| AHB Register | Clock Domain | Physical Ceiling (Verified) | Safe Ramp Setting |
|---|---|---|---|
| `0x2A00141C` | Master PLL VCO | `600 MHz` (`N=49`, `2.50×` stock; tested to `672 MHz`) | Step `±1` w/ `15 ms` settle |
| `0x2A001400` | `CPU_DIV` (MIPS + `PRIME_PROCESSOR`) | `120.0 MHz` (`600 / 5`) | `>= 6` during PLL ramp |
| `0x2A001408` | `IR_DIV` (`MT9M001` PIXCLK) | `84.0–85.7 MHz` (`88 MHz` hits 0% SNR cliff!) | `8` during PLL ramp |
| `0x2A001404` | `RGB_DIV` (`MT9M114` EXTCLK / DVP) | `42.0–42.9 MHz` (`588/14`, `600/14`) | `15` during PLL ramp; `21–24` during `SET_STATE(0x28)` |
| `0x2A001414` | USB / AHB Divider | **LOCKED AT `6` — NEVER WRITE** | Writing `5` causes immediate USB `-9` wedge |

**Exact Decoupling Breakthrough (v2.0):** Earlier `504 MHz` tuning coupled `IR_DIV = 6` (`504 / 6 = 84.0 MHz`), hitting the `MT9M001` optical SNR wall before the PS1080 PLL or `MT9M114` DVP maxed out. Decoupling **`IR_DIV = 7`** unlocks **`588 MHz` (`CPU=117.6, IR=84.0, RGB=42.0 MHz`)** and **`600 MHz` (`CPU=120.0, IR=85.7, RGB=42.9 MHz`)** simultaneously!

### 1.2 Provable `MT9M114` Physical Blanking Floor
Empirical sweeps on live `MT9M114` silicon (`ID=0x2481`, `0xC834=0x0331` full-clock 2×2 binning) established exact hard lower bounds for full `640×480` readout:
- **`FRAME_LENGTH_LINES` (`0xC812 / 0x300A`) floor = `500`:** `480` active rows + `14` dark/border rows = `494` physical rows; setting `< 500` (`490`, `486`) immediately halves frame rate (`40.6 → 20.7 FPS`).
- **`LINE_LENGTH_PCK` (`0xC814 / 0x300C`) floor = `1182`:** Setting `< 1182` (`1120`, `1056`, `992`, `928`) immediately halves frame rate (`71.6 → 38.0–46.2 FPS`).
- **AE Blackout Latch Prevention:** Always commit `0xC812`, `0xC814`, `0xC886=0x0580`, and matched Q8.8 `0xC88C == 0xC88E < 0x8000` via `SET_STATE(0x28)` at `~24 MHz` EXTCLK **before** ramping the PLL so the sensor MCU never drives `COARSE_INTEGRATION_TIME (0x3012) >= FLL`.

---

## 2. Bit-Exact PS1080 Hardware Lossless Codecs

Enabling **both** hardware lossless compressors inside the `PS1080A6` ASIC eliminates USB 2.0 contention at `> 120 Hz` full-VGA:

| Stream | Param Reg | Uncompressed (`640×480`) | Compressed (`640×480`) | Wire Reduction | Numba `@njit(nogil=True)` Decode |
|---|---:|---:|---:|---:|---:|
| **Depth (`Depth16Z`)** | `0x0012 = 1` | `422.4 KB` (11-bit) | **`~100–118 KB`** | **`-76%` (`4.2×`)** | `2.31 ms` (`433 FPS`) fused w/ X-flip + meter LUT |
| **RGB (`Bayer8Z`)** | `0x000C = 1` | `307.2 KB` (8-bit Bayer) | **`~228–236 KB`** | **`-24%` (`1.31×`)** | **`1.07 ms` (`932.7 FPS`)** |
| **Combined Full-VGA** | Both ON | `729.6 KB/pair` | **`~335 KB/pair`** | **`-54%` total USB** | Off-USB decode thread (`0` URB stall!) |

### 2.1 Reverse-Engineered `Bayer8Z` (`0x000C = 1`) 3-Channel UYVY-Stride Format
The `PS1080A6` hardware 8Z compressor was built around 4-byte `UYVY` macropixels (`U, Y0, V, Y1`). When enabled on raw Bayer (`0x000C = 1`), it applies a **3-channel UYVY-stride predictor** directly to the Bayer byte stream:
- Byte index `oi & 3 == 0` → Predictor `last0`
- Byte index `oi & 3 == 2` → Predictor `last2`
- Byte index `oi & 1 == 1` → Shared Predictor `last1`

High nibble first, every token is one of:
- `0x0..0xC`: Signed 4-bit delta $\Delta = c - 6 \in [-6, +6]$, updated modulo 256 on the active channel predictor.
- `0xD`: EOF byte-alignment pad nibble (ignored).
- `0xE + n`: RLE repeat of `n + 1` pixels using each byte's corresponding channel predictor (`last0`/`last2`/`last1`).
- `0xF + n1 + n2`: Raw literal 8-bit pixel `(n1 << 4) | n2`, resetting the active channel predictor.

> **Critical Initialization Sequence:** After a cold boot or soft reset (`SET_MODE(4)`), always wake `MT9M114` with `0x000C = 0 -> 0x0005 = 1` for `~140 ms` first, then switch `0x0005 = 0 -> 0x000C = 1 -> 0x0005 = 1`. Enabling `0x000C = 1` before `MT9M114` locks initial Bayer phase can leave EP1 silent or phase-shifted.

---

## 3. Live `17 ms` Zero-Blind-Spot Dynamic Depth ROI (`--dynamic-roi`)

Because `PRIME_PROCESSOR` correlates against its top-anchored `REF_IMAGE` starting at row 0, Kononect keeps **full `640×480` RGB8Z (`71.1 FPS`)** streaming continuously while hot-switching the top-anchored `MT9M001 + PRIME_PROCESSOR` depth window live on the USB thread (`KinectTurboCapture.set_depth_roi_height(dep_h)`):

1. **10-Register Atomic Update (`~17.2 ms`, Zero USB Reopen):** Updates `MT9M001` (`0x03`, `0x09`, `0x35`) and `PRIME_PROCESSOR` (`0x2A003804`, `3830`, `38B4`, `38B8`, `38C4`, `38E8`, `3C20`) without toggling `0x0006` or interrupting EP1 RGB.
2. **Zero Stale-Row Bleed:** Clears rows `[dep_h : 480]` to `0` inside the ping-pong decode ring (`< 0.05 ms`), preserving exact `640×480` stereo pixel coordinates for every downstream stage.
3. **Asymmetric Hysteresis Controller:**
   - **Tighten (`480 → 360 → 280 → 200`):** Only after tracked `y_bot + 44 px` stays stably inside a smaller tier for `>= 0.75 s` (`>= 1.0 s` cooldown), preventing thrashing.
   - **Expand (Instant):** The very first frame any keypoint or bbox bottom crosses within `44 px` of `dep_h` (or tracking drops), immediately queues expansion (`17 ms` latency) — **zero blind spots** because full-VGA `71 FPS` RGB sees the entire room at all times!

---

## 4. Multi-Vendor GPU Architecture Optimization (`kononect.gpu_runtime`)

### 4.1 Zero-Dependency Live Silicon Probing (`detect_gpu_profile`)
1. **NVIDIA (`nvcuda.dll` / `libcuda.so.1`):** Queries `cuDeviceGetName`, compute capability `sm_XX`, SM count, clock, and VRAM directly via ctypes. Enables `TensorrtExecutionProvider` (FP16 + persistent engine cache + CUDA Graphs) → `CUDAExecutionProvider` (CUDA Graphs + `EXHAUSTIVE` cuDNN + zero-copy `OrtIoBinding`).
2. **AMD (`amdhip64_6.dll` / `libamdhip64.so`):** Queries live `gcnArchName` (`gfx103x`, `gfx110x`, `gfx120x`, `gfx90a`, `gfx942`) and dynamically locates `hiprtc` across `ROCM_PATH`, `HIP_PATH`, `site-packages/_rocm_sdk_core/bin`, and `sys.base_prefix` (even inside virtualenvs!). Compiles & caches target-specific `.hsaco` binaries for our **Chrono-ROCm Native Wave32 HIP Graph Engine**:
   - Load-time MoE expert-0 folding (`ViTPose++` `252 MB → 172 MB` dense ViT) & BatchNorm folding.
   - Fused `k_affine_crop_im2col_f16` (raw `640×480` BGR → normalized FP16 patches directly in VRAM).
   - LDS-tiled `__builtin_amdgcn_fdot2` (`v_dot2c_f32_f16`) GEMMs with fused bias/GELU/ReLU/residual epilogues (`s_waitcnt lgkmcnt(0); s_barrier`).
   - Register-resident Wave32 Flash-SDPA (`8×` K/V VRAM reuse, zero register spills) & fused GPU `DARK-Pose` Top-3 peak extractor (`816 B` pinned readback instead of `210 KB`!).
   - Single-launch `hipGraphExec` for both `ViTPose++` (`3.50 ms` small / `7.98 ms` base) and 48-frame `KinectST-OccNet v7` (`~1.0–1.5 ms`).
3. **Windows DXGI Heterogeneous Dual-GPU Offload (`dxgi.dll`):** Enumerates all non-software adapters via COM vtable, distinguishes discrete GPUs from integrated GPUs (Radeon 680M/780M/890M, Intel UHD/Iris Xe), and automatically routes async `YOLO11-Seg` to `secondary_igpu_id` — eliminating dGPU contention during VR gaming!
4. **Intel Arc / Core Ultra & Apple Silicon:** Auto-selects `OpenVINOExecutionProvider` (`GPU_FP16`) on Intel Arc/Core Ultra and `CoreMLExecutionProvider` (`MLComputeUnits=ALL`) on Apple M1–M5+ unified memory.
5. **Zero-Spin Host Runtime:** Sets `cv2.setNumThreads(1)`, `session.intra_op.allow_spinning=0`, `session.inter_op.allow_spinning=0`, `timeBeginPeriod(1)` on the 120 Hz output thread, and `hipEventQuery` yielding (`--gpu-sync yield`) on Windows WDDM — cutting host CPU overhead by **63–75%**.

---

## 5. Custom Consumer & Protocol Integration

| Sink Class | Transport | Rate | Target Consumers |
|---|---|---:|---|
| `kononect.AmethystBridge()` | Windows Shared Memory (`Local\Kinect1473AmethystV1`, lock-free seqlock) | `120.0 Hz` | Amethyst VR via [`phystools/kononectplugin`](https://github.com/phystools/kononectplugin) (`< 40 µs` publish) |
| `kononect.OSCSkeletonSink(port=9000)` | Zero-dependency OSC 1.0 UDP (`/tracking/trackers/{1..8}/position`) | `60–120 Hz` | VRChat FBT, Resonite, ChilloutVR, OSC receivers |
| `kononect.UDPSkeletonSink(port=9000)` | Compact ASCII JSON UDP (`ts, hz, torso_z, joints[20]`) | `60–120 Hz` | Unity, Unreal, ROS 2, robotics teleoperation, WebSockets |
| Direct Python Callback | `tracker.step(pkt)` / `tracker.process_rgbd(rgb, depth_m)` | Native sensor Hz | PyTorch / MuJoCo / [**Chrono**](https://github.com/phystools/Chrono) human-to-robot retargeting! |

### Custom Camera Intrinsics / Non-Kinect Depth Sensors
`BodyTracker.process_rgbd(rgb_bgr, depth_m)` accepts any `(H, W, 3)` uint8 BGR image and optional `(H, W)` float32 metric depth array in meters (`0.0 = invalid`). For non-Kinect sensors with different focal lengths, calibrate or override `FX_RGB, FY_RGB, CX_RGB, CY_RGB` in `kinect_turbo_capture.py` (or pass `depth_m=None` for monocular RGB + neural 3D tracking). Pass `source_mirrored=True` if the picture is left-right mirrored, as raw Kinect color is (`tracker.step(pkt)` does this itself); the Amethyst, OSC and UDP sinks then send the real, un-mirrored pose.
