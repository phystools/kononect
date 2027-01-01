# Xbox 360 Kinect (Model 1473) — Hardware Limits, Modded Firmware Map & Chrono-ROCm WDDM-Safe 120 Hz Pipeline

**Device Identity (Verified from Live Hardware):**
- **USB Device:** Xbox 360 Kinect Camera (`VID 0x045E`, `PID 0x02AE`, WinUSB driver bound)
- **SoC / ASIC:** PrimeSense `PS1080A6` (`chip_id = 0x00212020`, Stock FW `5.1.4`, FPGA rev `0x0205`, 1 MiB SPI Flash)
- **IR / Depth CMOS:** Aptina `MT9M001` (`I2C bus=0`, `slave=0x5D`, `Reg 0x00 ID = 0x8431`, SXGA 1280×1024 active array)
- **RGB CMOS:** Aptina `MT9M114` (`I2C bus=1`, `slave=0x48`, `Reg 0x0000 ID = 0x2481`, 1.26 MP SoC w/ embedded MCU + on-chip PLL)
- **Currently Flashed Firmware:**
  - **Bank B `APPLICATION` (`id=30`, `off=0x060000`):** `patched_app_id30_bulk_3072_v3.bin` (`132,128 B`, `CRC = 0x34A6`, 69 patched words vs. stock `0xC155`)
  - **`DEBUG_PARAMS` (`id=31`, `off=0x029000`):** `CRC = 0x84C0` (unlocks AHB, I2C, and Flash control opcodes)
  - **Factory Bank A `APPLICATION` (`id=8`, `off=0x010000`):** `CRC = 0xEB35`, `attr = 0x8000` (**100% untouched factory fallback**)
  - **Protected Boot / Recovery Partitions (`id=0..6`):** **100% untouched** (except `FILE_TABLE` `id=0` auto-updated by PS1080 Flash manager on Bank B upload)
- **Host GPU Runtime:** AMD Radeon RX 6800S (`gfx1032`, RDNA2, 32 MB Infinity Cache, Wave32) running custom Chrono-inspired native ROCm/HIP Graph engine (`amdhip64_6.dll` + cached `.hsaco`) with WDDM anti-stall hardening.

---

## Section 1: Chronological Experiment Log — What We Did, What Worked, What Didn't & Exact Silicon Walls

### 1.1 Summary of Verified Hardware Records (Stock vs. Modded)

| Mode / Capability | Stock Kinect 1473 (FW 5.1.4) | Modded Kinect 1473 (`bulk_3072_v3` + `504 MHz` PLL) | Gain |
|---|---|---|---|
| **USB Transport** | ISO `2×960 B` (`1920 B/uFrame`, `15.36 MB/s` max/EP, no retry) | Zero-Wait USB 2.0 High-Speed **BULK** `3072 B` bursts (`~4 µs` ISR turnaround, `4 KB` TX FIFO/EP, exact `2×4 KB` non-aliasing DMA rings, hardware ACK/retry) | Up to `~40+ MB/s` aggregate, `0` packet loss |
| **Full `640×480` Simultaneous RGB + Depth** | `30.0 + 30.0 = 60.0 Hz` (raw) | **`72.52 FPS` Bayer8Z + `56.69 FPS` Depth16Z = `129.21 Hz`** (`worldrecord`, `600 MHz` PLL); **`71.23 + 55.70 = 126.93 Hz`** (`extreme`, `588 MHz`, `84.6%` valid); **`66.33 + 55.08 = 121.40 Hz`** (`max`, `588 MHz`, **literal `0`-loss**) | **2.02× – 2.15× full-VGA Hz!** |
| **Live `17 ms` Dynamic Hardware Depth ROI** | Impossible (fixed `480` rows) | Full `640×480` RGB8Z (`71.1 FPS`) + live `17 ms` hot-switched Depth ROI (`480 → 360 → 280 → 200` rows, `85.3–89.9%` valid) = **`127 – 184+ Hz` zero-blind-spot!** | **Up to 3.1× dynamic w/ full-VGA RGB** |
| **RGB Wire Bandwidth (`640×480`)** | `307.2 KB/frame` (raw Bayer8) | **`~228–236 KB/frame`** (bit-exact PS1080 HW lossless 3-ch UYVY-stride `Bayer8Z`, `0x000C=1`), **`1.07 ms` (`932.7 FPS`)** `@njit(nogil=True)` decode | **`-24%` RGB wire savings (`1.31×`)** |
| **Max Full `640×480` RGB (Borderline DVP)** | `30.0 FPS` (`24 MHz` EXTCLK) | **`65.6 FPS`** (`rdiv=13`, `38.8 MHz` EXTCLK, `0x300A=500`, `0x300C=1182`) | **2.19× full-VGA RGB** |
| **Max Full `640×480` RGB @ Stock 240 MHz PLL** | `30.0 FPS` | **`55.57 FPS`** via hidden MT9M114 on-chip PLL (`M=16, N=1, P=5 -> 32 MHz`, `lost = 0`, zero smear) | **1.85× RGB w/ zero SoC OC** |
| **High-Hz Real 3D Structured-Light Depth (Vertical ROI)** | `30.0 FPS` (fixed `640×480`) | **`102 FPS` (`640×240`, `85%`)** / **`122.7 FPS` (`640×200`, `88.8%`)** / **`131.7 FPS` (`640×180`, `79–82%`)** / **`151.3 FPS` (`640×160`, `78.1%`)** / **`167.6 FPS` (`640×140`, `70.0%`)** / **`172.7 FPS` (`640×132`, `61.9%`)** | **4.0× – 5.75× real 3D depth Hz!** |
| **Simultaneous Zero-Parallax Raw IR + 3D Depth (`0x2A003C00=0x03FF001D`)** | Impossible in stock SDK / libfreenect | **Full-VGA:** `52.38 FPS` IR + `56.62 FPS` Depth (`85.4%` valid, `lost=0` depth) = **`109.00 Hz` (`27.36 MB/s`)**; **ROI `640×180`:** `78.8 + 131.0 = 209.8 Hz` (`82.3%` valid); **`640×140`:** `96.6 + 140.7 = 237.3 Hz` | **Simultaneous zero-parallax IR+Depth!** |
| **Standalone High-Hz Raw IR (`MT9M001` SXGA Passthrough)** | `30.0 FPS` VGA / `15 FPS` SXGA | **`219.57 FPS`** (`320×240`, `2×2` skip @ `100.8 MHz`) / **`258.01 FPS`** (`320×200` crop @ `100.8 MHz`) | **8.6× IR Hz** |
| **Combined `260–308+ Hz` Simultaneous RGB + Real 3D Depth** | `60.0 Hz` | **Full-640px-wide:** `640×180` RGB (`118.6 FPS`) + `640×160` Depth (`141.7 FPS`, `73.5%` valid) = **`260.23 Hz`** (`640×140` -> **`267.06 Hz`**)<br>**Matched 180-row:** `320×180` RGB (`127.8 FPS`) + `640×180` Depth (`132.3 FPS`, `75.0%` valid) = **`260.09 Hz`** (`14.16 MB/s`)<br>**Ultimate 308 Hz:** `320×180` RGB (`162.6 FPS` @ `rdiv=13`) + `640×160` Depth (`145.9 FPS`, `70.3%` valid) = **`308.54 Hz`** (`14.48 MB/s`) | **4.34× – 5.14× combined Hz!** |
| **Minimum Depth Range (Optical Near Mode)** | `~0.80 m` (fixed `ColStart = 20`) | **`0.40 m` (`NEAR`, `dCol=+32`)** and **`0.32 m` (`ULTRA-NEAR`, `dCol=+48`)**, live hot-switchable mid-stream | **2.5× closer range** |
| **Depth Wire Bandwidth (`640×480`)** | `422.4 KB/frame` (raw 11-bit) | **`~100 KB/frame`** (PS1080 HW lossless `Depth16Z`, `0x0012=1`), bit-exact `2.31 ms` (`433 FPS`) `@njit(nogil=True)` decode | **4.2× compression** |
| **Live 3D Skeleton Tracker (WDDM-Safe)** | N/A | **`120.00 Hz`** fixed-tick UDP output (`dt = 8.431 ± 2.833 ms`), **`RX6800S-ROCm(gfx1032)+CPU-Seg`** (`10.69 ms` mean / `10.50 ms` p50), **`38.53 Hz` GPU pose** (`44.25 Hz` sensor fusion), **`28.4 mm`** occluded bone rigidity, **zero GPU driver stalls** | Real-time 120 Hz + zero freezes |

---

### 1.2 What Worked (Step-by-Step Milestones)

1. **Full SPI Flash Backup & Non-Destructive Debug Unlock (`DEBUG_PARAMS id=31`):**
   - Dumped complete 1 MiB factory SPI flash (`flash_dump_1473_5.1.4.bin`, `1,048,576 B`) and pristine Bank B `stock_app_id30.bin` (`132,128 B`, `CRC = 0xC155`).
   - Flashed 4-byte `DEBUG_PARAMS` (`id=31`, `off=0x029000`, `CRC=0x84C0`) unlocking PS1080 vendor opcodes for direct 32-bit AHB read/write, raw I2C bus 0/1/2 transactions (`0x0A`/`0x0B`), and Bank B flash management — leaving Factory Bank A (`id=8`) and boot partitions (`0..6`) untouched.

2. **USB 2.0 Zero-Wait High-Speed BULK Firmware (`bulk_3072_v3`, `CRC = 0x34A6`):**
   - Replaced periodic ISO descriptors (`0x07E9`) with PrimeSense's native stock BULK pipe templates (`0x07B0`, 512 B max packet) on AltSetting 0 so Windows xHCI never hits periodic bandwidth rejection (`Code 10`).
   - Re-routed `PIPE_BULK` (`type=2`) onto PS1080's fast ISR list (`[core+0xBF]`), adapted `FAST_STARTER` (`pc=0x03D9`) for multi-uFrame `3072 B` (`0x0C00`) DMA transfers, and injected a **32-word Zero-Wait BULK Kick Cave** (`pc=0x04B6..0x04D5`) hooked from ISR exit (`pc=0x08B2..0x08B4`), cutting DMA turnaround from `125 µs` (EOPF microframe wait) down to **`~4 µs`**.
   - Expanded DWC2 `DIEPTXF1/2` TX FIFOs from `512 B` to **`4096 B` per endpoint** (`0x0300 + 0x0400 + 0x0400 = 0x0B00 <= 0x1000` 16 KB HW DFIFO).
   - Fixed the subtle SRAM ring aliasing bug in `v2` by matching BOTH EP1 Video (`0x2820_4000/5000`) and EP2 Depth (`0x2810_4000/5000`) to exact **2-deep × 4 KB = `0x2000` (8 KB) non-aliasing rings** inside the widened `0x1FF0` (`8,176 B`) 13-bit hardware streamer window.

3. **PS1080A6 Master PLL Overclock (`240 MHz -> 504 MHz`, 2.10× Stock):**
   - Verified `0x2A00141C = 0x00040000 | N` where `F_pll = 12 * (N + 1) MHz` (stock `N = 0x13 -> 240 MHz`).
   - Safely stepping `N` one integer at a time (`15 ms` settle, `CPU_DIV = 6` during ramp) reaches a rock-solid **`504 MHz` (`N = 0x29`)** with:
     - `CPU_DIV = 5` (`0x2A001400 -> 100.8 MHz` CPU / `PRIME_PROCESSOR` depth correlator)
     - `IR_DIV  = 6` (`0x2A001408 -> 84.0 MHz` `MT9M001` PIXCLK — `1.75×` over its `48 MHz` datasheet max!)
     - `RGB_DIV = 14` (`0x2A001404 -> 36.0 MHz` `MT9M114` EXTCLK — zero-loss default) or `13` (`38.8 MHz`, `65.6 FPS` max)

4. **Hardware Lossless 11-bit `Depth16Z` Compression (`0x0012 = 1`):**
   - Enabled PS1080's built-in hardware lossless delta+RLE nibble encoder (`~100 KB/frame` vs. `422.4 KB` raw = **4.2× wire savings**, freeing USB 2.0 bandwidth so RGB and Depth never contend).
   - Verified 307,200/307,200 pixels bit-exact against raw 11-bit (`0x0012 = 3`) and built a fused `@njit(nogil=True)` decoder + X-flip + disparity-to-meters LUT running in **`2.31 ms` (`433 FPS`)** on a dedicated decode thread (`_decode_loop` in `kinect_turbo_capture.py`).

5. **Optical Near Mode (`0.32 m – 0.40 m` Minimum Range):**
   - Shifted `MT9M001 Reg 0x02` (`ColStart`) from stock `20` to `52` (`NEAR`, `dCol=+32`, `d_shift=+128`, `0.40 m` min) or `68` (`ULTRA-NEAR`, `dCol=+48`, `d_shift=+192`, `0.32 m` min), coupled with matched exposure (`Reg 0x09`) and gain (`Reg 0x35`), live hot-switchable mid-stream.
   - Calibrated exact disparity transform `d_hw = d_true + 4 * dCol` and stereo pixel alignment (`u_raw = u_ir - 0.5 * dCol`).

6. **Datasheet Blanking Trimming & 119.3 FPS Real 3D Structured-Light Depth Breakthrough:**
   - **Full `640×480` Depth (`57.0 FPS`):** Trimmed `MT9M001` blanking to datasheet minimums **`Reg 0x05 (HBlank) = 9`, `Reg 0x06 (VBlank) = 4`** -> **`55.6–57.0 FPS`** full `640×480` lossless Depth16Z (`lost = 0`, `80–86%` valid pixels).
   - **Full `640×480` RGB (`61–62 FPS`):** Direct poke of `MT9M114` `0x300C = 1182` (exact full-width line length), `0x300A = 500` (`FRAME_LENGTH_LINES`), `0x3012 = 494` (`COARSE_INTEGRATION_TIME`) -> **`60.9–61.8 FPS`** full-VGA zero-smear RGB at `rdiv = 14` (`36.0 MHz`), or `65.6 FPS` at `rdiv = 13`.
   - **Hidden `MT9M114` On-Chip PLL (`55.57 FPS` at Stock 240 MHz SoC):** Discovered MCU PLL registers `0xC97E = 1`, `0xC980 = M | (N << 8)`, `0xC982 = P << 8`, committed via `SET_STATE(0x28)` (`0xDC00` + `0x0080`). At `M=16, N=1, P=5` (`32 MHz`), delivers **`55.57 FPS`** full `640×480` zero-smear RGB (`lost = 0`) even without overclocking the PS1080 PLL.
   - **119.3 FPS Real 3D Depth (`640×200`, 4.0× Stock):** Trimmed `MT9M001 Reg 0x03 (WindowHeight) = ir_h - 1` (`ir_h = 2 * dep_h + 16`) + **matched shutter cap `Reg 0x09 = ir_h - 8`** (preventing shutter extension from throttling frame rate!) + synchronized **7 `PRIME_PROCESSOR` hardware height registers** (`0x2A003804, 3830, 38B4, 38B8, 38C4, 38E8, 3C20`) + SOF-flush framing in `kinect_turbo_capture.py`:
     - `640×320` -> **`81.5 FPS`** (`85.7%` valid depth)
     - `640×240` -> **`90.7 FPS`** (`89.2%` valid depth)
     - `640×216` -> **`110.0 FPS`** (`90.2%` valid depth)
     - `640×200` -> **`119.33 FPS`** (`90.4%` valid depth, `5.75 MB/s` lossless)

7. **Chrono Native RDNA2 (`gfx1032`) ROCm/HIP Graph Engine + WDDM Anti-Stall Hardening:**
   - Ported [phystools/Chrono](https://github.com/phystools/Chrono) runtime GPU principles onto AMD Radeon RX 6800S (`gfx1032`) via direct `amdhip64_6.dll` + one-time `hiprtc0702.dll` JIT (`.hsaco` cache):
     - Native RDNA2 `__builtin_amdgcn_fdot2` (`v_dot2c_f32_f16`) FP16 GEMMs (`64×64×32` LDS-tiled w/ `s_waitcnt lgkmcnt(0); s_barrier` and fused bias/GELU/ReLU/residual epilogues).
     - Load-time MoE expert-0 folding for `ViTPose++` (`252 MB -> 172 MB` dense ViT) + BatchNorm folding for deconv heads.
     - Fused GPU `k_affine_crop_im2col_f16` (raw `640×480` BGR -> normalized patches in VRAM), Wave32 SRAM Flash-SDPA, and fused `k_heatmap_top3_peaks_f32` (`816 B` pinned readback instead of `210 KB`).
     - Single-launch `hipGraphExec` (`hipGraphLaunch`) for both `ChronoViTPoseHIP` and 48-frame `ChronoSTOccNetV5HIP`.
   - **WDDM Anti-Stall / Anti-TDR Hardening (Eliminated All GPU Driver Freezes!):**
     1. Non-blocking stream (`hipStreamCreateWithFlags(&stream, 1)`) + timing-disabled event (`hipEventCreateWithFlags(&evt, 2)`).
     2. `_HipRuntime.sync_nonstall(stream, timeout_s=0.50)` using `hipEventRecord` + `hipEventQuery` (`0 == hipSuccess`, `600 == hipErrorNotReady`) + `time.sleep(0.0005)` yield loop + `500 ms` watchdog + `self.faulted` circuit-breaker latch.
     3. **Zero DX12/DirectML + ROCm/HIP driver contention on `amdkmdag.sys`:** when Chrono HIP is active (`seg_use_gpu=False` default), `YOLO11s-Seg` runs exclusively on **`CPUExecutionProvider`** (`intra_op_num_threads=4, inter_op_num_threads=1`, `~5 Hz` async) and `ST-OccNet` fallback also targets CPU — **DirectML is never loaded in the process!**
     4. WDDM-safe GPU duty-cycle pacing in `kinect_120hz_tracker.py`: `--max-pose-hz 40.0` + `--min-gpu-gap-ms 4.0` (~40% RX 6800S duty cycle, leaving ~60% headroom for Windows DWM/desktop compositor) + 250 ms exception backoff.
   - **Live Verified End-to-End Benchmark (`task-3041`, Exit Code 0, Zero Stalls, Clean 240 MHz Restore):**
     - `Hardware Capture : RGB = 60.83 FPS (lost=46 during startup warmup) | NEAR-MODE Depth = 55.66 FPS (lost=0)`
     - `GPU Pose Engine  : 38.53 Hz (Sensor Fusion = 44.25 Hz, AsyncDepth = 21) | RX6800S-ROCm(gfx1032)+CPU-Seg + ST(RX6800S-ROCm): mean = 10.69 ms, p50 = 10.50 ms, p95 = 12.60 ms`
     - `120 Hz Output    : 120.00 Hz | tick dt: mean = 8.431 ms, std = 2.833 ms | UDP pkts = 343`
     - `Active Track     : True | Torso Z = 1.57 m | Range Mode = NEAR (dCol = +32)`
     - `Bone Rigidity    : Normal mean err = 26.8 mm | During Synthetic Occlusion = 28.4 mm | Avg predicted hidden joints = 13.8 / 20`

---

### 1.3 What Did NOT Work & Hard Silicon / Driver Walls (Do Not Retry)

| Attempt / Experiment | Observed Failure / Root Cause | Exact Hard Limit / Mitigation |
|---|---|---|
| **USB ISO Alt0 > `100 µs` bus time** | Windows xHCI rejects `SetConfiguration` with **Code 10** (USB 2.0 periodic budget exceeded). | Switched permanently to Zero-Wait USB 2.0 **BULK** (`bulk_3072_v3`), zero periodic budget required. |
| **`bulk_3072_v2` 3-deep EP1 wrap `0x3000`** | Hardware streamer SRAM window is 13-bit (`8 KB`, `0x2820_4000..5FFF`), so slot 2 (`0x2820_6000`) aliased slot 0 (`0x2820_4000`), causing frame corruption under load. | Fixed permanently in **`bulk_3072_v3`**: exact 2-deep `2×4 KB = 0x2000` rings on both EP1 & EP2. |
| **Writing `0x2A001414` (USB/AHB divider)** | Stock value is `6`; writing `5` immediately wedges the USB controller (`LIBUSB_ERROR_PIPE / -9`), requiring a physical USB replug. | **HARD RULE: NEVER write `0x2A001414`.** |
| **Writing raw AHB `0x2A004400..0x2A004424` (On-Die Laser PWM Block) while streaming** | Direct AHB write `0x2A004400 = 0` mid-bulk-URB wedges the PS1080 mid-transfer; on Windows 11 (Build `26300`) with **`libusbK.sys`** bound to `Xbox NUI Camera`, the abrupt pipe stall triggers a kernel BSOD **`0x000000B8 (ATTEMPTED_SWITCH_FROM_DPC)`** (SPI flash is untouched; 5 s power cycle resets the Kinect). | **HARD RULE: NEVER write raw AHB `0x2A004400..0x2A004424`!** Use firmware **`OP 0x1F` (`SET_EMITTER_SET_POINT`)** for zero-drop laser gating, and prefer Microsoft's inbox **`WinUSB`** driver over `libusbK` in Zadig! |
| **`MT9M001` IR PIXCLK > `84.0 MHz`** | At `86 MHz` (`PLL > 516 MHz` or lower `IR_DIV`), analog column ADC noise degrades speckle correlation SNR (`81% -> 72%` valid pixels); analog BLC (`0x5F..0x62`) cannot recover it. | Hard silicon SNR wall = **`84.0 MHz`** (`504 MHz / 6`). |
| **`MT9M001 Reg 0x20` Bit 4 (Row Skip)** | Boosted raw IR SOF to `93.8 FPS`, but skipping rows destroys the PrimeSense structured-light speckle pattern geometry -> **`0.6%` valid depth**. | Use **Vertical ROI cropping (`Reg 0x03` + `Reg 0x09` + 7 `PRIME_PROCESSOR` regs)** instead (`90.4%` valid at `119.3 FPS`). |
| **Vertical ROI without matching `Reg 0x09` shutter cap** | `MT9M001` extends frame time whenever `ShutterWidth (0x09) > WindowHeight (0x03)` -> frame rate stalls back down. | Always cap `Reg 0x09 <= ir_h - 8` whenever `depth_height < 480`. |
| **`MT9M114` `0x300C` (`LINE_LENGTH_PCK`) < `1182` (Binning) or < `925` (Skipping)** | Horizontal line readout outruns sensor ISP / ADC settling, producing right-edge pixel smear/tearing. | Keep `0x300C = 1182` in binning (`0x0331`) or `>= 940` in skipping (`0x0110/0x0111`). |
| **`MT9M114` 2×2 Skipping (`0xC834 = 0x0110/0x0111`) for max FPS** | Although it lowers min `0x300C` (`1182 -> 940`), the `MT9M114` internal MCU halves effective clocking (`38.68 FPS` @ `36 MHz` vs. `61–62 FPS` in stock `0x0331` binning + direct `0x300A = 500` poke). | Stick to stock `0x0331` 2×2 Binning + direct `0x300A = 500`, `0x300C = 1182`. |
| **`MT9M114` `0xC88C >= 0x8000` (e.g., `0xF000`)** | Overflows signed 8.8 fixed-point `cam_stat_ae_initial_gain` / max-FPS register and **persists in MCU RAM across stream restarts** until a `SET_MODE(4)` soft reboot! | **HARD RULE: Keep `0xC88C <= 0x7FFF`** (`0x7800` = `+120 FPS`). |
| **`MT9M114` `0xC97E = 0` (PLL bypass) at high EXTCLK or PS1080 DVP > `40 MHz`** | `rdiv = 12` (`42.0 MHz` EXTCLK) exceeds PS1080 DVP parallel receiver timing margin and corrupts Bayer frames; PLL bypass at high EXTCLK loses lock. | Safe DVP ceiling = **`36.0 MHz` (`rdiv=14`, `61–62 FPS`)**; absolute borderline max = **`38.8 MHz` (`rdiv=13`, `65.6 FPS`)**. |
| **PS1080 FW Params `0x0013=0`, `0x0014=60`, `0x0018=1`, `0x0037=1`, `0x000D=0`** | Rejected or silently ignored by Xbox 360 FW `5.1.4` firmware validation tables (unlike PrimeSense Carmine/Xtion). | Bypass FW parameter limits using direct AHB + I2C writes after starting nominal `640×480 @ 30 Hz` streams. |
| **Kinect Accelerometer (`045E:02B0`)** | Separate USB composite/auxiliary device; requires its own WinUSB driver binding (currently unbound). | Left unbound by default; core RGB-D camera (`045E:02AE`) is unaffected. |
| **2D Horizontal + Vertical Cropping (`MT9M001 Reg 0x04 < 1279` + `PRIME_PROCESSOR`)** | Shrinking `Reg 0x04` (`480×240`, `320×240`) halts `PRIME_PROCESSOR` correlation (`0.00 FPS`) because reference speckle rows require full 1280-col line geometry. | Use **Vertical ROI (`Reg 0x03` + `Reg 0x09` + 7 `PRIME_PROCESSOR` regs)** with full `1280` cols (`Reg 0x04 = 1279`, `Reg 0x01 = 36`). |
| **Ramping PLL `240 -> 504 MHz` while Depth is streaming with `IR_DIV = 5`** | Briefly clocks `MT9M001` at `100.8 MHz > 84 MHz AHB_CLK`, wedging `PRIME_PROCESSOR` (`valid = 0.1%`). | **HARD RULE:** Pre-set `CPU_DIV = 6`, `IR_DIV = 8`, `RGB_DIV = 15` BEFORE ramping PLL up or down while streams are active! |
| **Writing `MT9M001 Reg 0x35 = 0x0067` (`15×`) or `MT9M114 0x305E = 0x00xx`** | `MT9M001 0x0067` clips speckle peaks (`82.3% -> 68.2%` valid); `MT9M114 0x305E` upper nibble is digital gain (`stock = 0x1060` -> writing `0x00xx` sets `0×` digital gain = black image!). | Keep `MT9M001 Reg 0x35 = 0x0064` for high-Hz ROI (`0x0058` for full VGA), and preserve upper nibble `>= 0x1000` on `MT9M114 0x305E`. |
| **Undocumented `0x2A003C08 = 0x10` (bit 4) vs `0x08` (bit 3)** | `0x2A003C08` has writable bitmask `0x00000FF8`. Bit 3 (`0x08`) selects true raw 10-bit IR speckles on EP1 (`384 KB` VGA, capped at `~19.3 MB/s` -> `237.3 Hz` max with Depth); bit 4 (`0x10`) muxes a **hardware duplicate `Depth16Z` stream** onto EP1 (`~95 KB`, `lost=0` at VGA `111.7 Hz`, up to `359.7 Hz` packet rate at `640×132` — NOT raw IR!). | Use `0x2A003C00 = 0x03FF001D` + `0x2A003C08 = 0x08` for genuine zero-parallax Raw IR + 3D Depth! |
| **Mixing DX12/DirectML + ROCm/HIP (`amdhip64_6.dll`) & blocking `hipStreamSynchronize` on AMD WDDM** | Dual-API GPU submission onto `amdkmdag.sys` + unthrottled blocking sync on default stream 0 triggered **Windows WDDM TDR / hard system freezes** requiring hard reboots. | **PERMANENTLY RESOLVED:** pure ROCm/HIP non-blocking stream + `hipEventQuery` `500 ms` watchdog + `CPUExecutionProvider` for YOLO11s-Seg + `--max-pose-hz 40 --min-gpu-gap-ms 4.0`. |

---

## Section 2: Complete 1 MiB SPI Flash Partition Map (`FILE_TABLE`, Live Hardware Verified)

Read directly from live hardware via `flash_tool.py list` (`32` active entries, sorted by SPI flash offset).
- **Addressing:** `Byte Offset = Word Offset × 2`, `Size (Bytes) = Words × 2`.
- **Attributes:** `0x8000` = Factory Read-Only / Protected, `0x0000` = Writable.
- **CRC-16 Algorithm:** PS1080 byte-swapped CCITT-FALSE (`poly = 0x1021`, `init = 0xFFFF`, feeding high byte then low byte of each little-endian 16-bit word).

| ID | Type | Partition Name | Word Offset | Byte Offset | Words | Bytes | Live CRC | Attr | Version | Status / Notes |
|---:|---:|---|---|---|---:|---:|---|---|---|---|
| 2 | 2 | `BOOT_SECTOR` | `0x000000` | `0x000000` | 126 | 252 | `0x84C3` | `0x8000` | `0x01020708` | **PROTECTED** (Primary Boot Sector) |
| 4 | 5 | `MONITOR` | `0x000200` | `0x000400` | 715 | 1,430 | `0xDC94` | `0x8000` | `0x01020708` | **PROTECTED** (Low-Level Monitor) |
| 16 | 20 | `DYNAMIC_PARAMS` | `0x000600` | `0x000C00` | 22 | 44 | `0x870A` | `0x0000` | `0x01020708` | Factory runtime params |
| 17 | 21 | `LOG_FILE` | `0x000640` | `0x000C80` | 4 | 8 | `0xCBC4` | `0x8000` | `0x01020708` | Factory |
| 18 | 23 | `TYPE_23` | `0x000680` | `0x000D00` | 12 | 24 | `0x4F02` | `0x8000` | `0x01020708` | Factory |
| 19 | 29 | `TYPE_29` | `0x000700` | `0x000E00` | 256 | 512 | `0xEA45` | `0x8000` | `0x01020708` | Factory |
| 21 | 19 | `PRIME_PROCESSOR` | `0x000A00` | `0x001400` | 199 | 398 | `0x61C6` | `0x8000` | `0x01020708` | Factory depth ASIC init table |
| 9 | 18 | `DEPTH_CMOS` | `0x001000` | `0x002000` | 167 | 334 | `0xD6AE` | `0x8000` | `0x01020708` | Factory `MT9M001` Bank A init |
| 10 | 12 | `ID_PARAMS` | `0x001400` | `0x002800` | 110 | 220 | `0xFF4E` | `0x8000` | `0x01020708` | Factory serial / USB IDs |
| 0 | 0 | `FILE_TABLE` | `0x002000` | `0x004000` | 4,096 | 8,192 | `0xD101` | `0x8000` | `0x12345679` | **PROTECTED** (Auto-updated; stock CRC `0x6EF6`) |
| 15 | 28 | `TYPE_28 (MT9M114)` | `0x004000` | `0x008000` | 4,497 | 8,994 | `0xD8FE` | `0x8000` | `0x01020708` | Factory `MT9M114` Bank A patch table |
| 11 | 17 | `IMAGE_CMOS` | `0x006000` | `0x00C000` | 126 | 252 | `0xB682` | `0x8000` | `0x01020708` | Factory RGB CMOS Bank A init |
| 12 | 9 | `DEFAULT_PARAMS` | `0x006300` | `0x00C600` | 18 | 36 | `0x96F5` | `0x8000` | `0x01020708` | Factory Bank A |
| 14 | 11 | `REG_PARAMS` | `0x006400` | `0x00C800` | 60 | 120 | `0xB7CD` | `0x8000` | `0x01020708` | Factory Bank A |
| 13 | 10 | `GAIN_CONTROL` | `0x006600` | `0x00CC00` | 1,223 | 2,446 | `0xC56A` | `0x8000` | `0x01020708` | Factory Bank A |
| 6 | 3 | `BOOT_MANAGER` | `0x008000` | `0x010000` | 14,439 | 28,878 | `0x2D77` | `0x8000` | `0x01020708` | **PROTECTED** (Selects valid highest-ver Bank A/B) |
| 5 | 4 | `CODE_DOWNLOADER` | `0x00F000` | `0x01E000` | 48 | 96 | `0x482C` | `0x8000` | `0x01020708` | **PROTECTED** (Recovery downloader) |
| 3 | 2 | `BOOT_SECTOR_1` | `0x00F800` | `0x01F000` | 120 | 240 | `0x13EF` | `0x8000` | `0x01020708` | **PROTECTED** (Backup Boot Sector) |
| 8 | 6 | `APP Bank A` | `0x010000` | `0x020000` | 66,044 | 132,088 | `0xEB35` | `0x8000` | `0x01020708` | **FACTORY UNTOUCHED BACKUP** |
| 7 | 7 | `FIXED_PARAMS A` | `0x028800` | `0x051000` | 166 | 332 | `0xE0E1` | `0x8000` | `0x01020708` | Factory calibration params A |
| **31** | **16** | **`DEBUG_PARAMS`** | **`0x029000`** | **`0x052000`** | **2** | **4** | **`0x84C0`** | **`0x0000`** | **`0x01020708`** | **MODDED: Unlocks AHB / I2C / Flash opcodes!** |
| 20 | 14 | `REF_IMAGE` | `0x030000` | `0x060000` | 196,608 | 393,216 | `0x0A3E` | `0x8000` | `0x00000000` | **DO NOT TOUCH** (Unique factory speckle reference!) |
| **30** | **6** | **`APP Bank B`** | **`0x060000`** | **`0x0C0000`** | **66,064** | **132,128** | **`0x34A6`** | **`0x0000`** | **`0x01020810`** | **MODDED: `bulk_3072_v3` (stock CRC `0xC155`)** |
| 28 | 17 | `IMAGE_CMOS B` | `0x074000` | `0x0E8000` | 126 | 252 | `0xB682` | `0x0000` | `0x01020810` | Stock Bank B |
| 23 | 9 | `DEFAULT_PARAMS B` | `0x074300` | `0x0E8600` | 18 | 36 | `0x96F5` | `0x0000` | `0x01020810` | Stock Bank B |
| 25 | 7 | `FIXED_PARAMS B` | `0x074400` | `0x0E8800` | 166 | 332 | `0xE0E1` | `0x0000` | `0x01020810` | Stock Bank B |
| 27 | 10 | `GAIN_CONTROL B` | `0x074600` | `0x0E8C00` | 1,223 | 2,446 | `0xC56A` | `0x0000` | `0x01020810` | Stock Bank B |
| 24 | 11 | `REG_PARAMS B` | `0x074F00` | `0x0E9E00` | 60 | 120 | `0xB7CD` | `0x0000` | `0x01020810` | Stock Bank B |
| 26 | 18 | `DEPTH_CMOS B` | `0x075000` | `0x0EA000` | 167 | 334 | `0xD6AE` | `0x0000` | `0x01020810` | Stock Bank B |
| 22 | 12 | `ID_PARAMS B` | `0x075400` | `0x0EA800` | 110 | 220 | `0xFF4E` | `0x0000` | `0x01020810` | Stock Bank B |
| 29 | 28 | `TYPE_28 B` | `0x075700` | `0x0EAE00` | 4,497 | 8,994 | `0xD8FE` | `0x0000` | `0x01020810` | Stock Bank B (`MT9M114` table) |
| 1 | 1 | `SCRATCH_FILE` | `0x078000` | `0x0F0000` | 32,768 | 65,536 | `0x0000` | `0x8000` | `0x00000000` | **PROTECTED** (64 KB Erase Scratch) |

```
1 MiB SPI Flash Layout (Byte Offsets 0x000000 .. 0x0FFFFF):
+----------+----------+----------+-----------+----------+----------+----------+-----------+----------+
| 0x000000 | 0x004000 | 0x010000 | 0x020000  | 0x052000 | 0x060000 | 0x0C0000 | 0x0E8000  | 0x0F0000 |
| Boot/Mon | FILE_TBL | BootMgr  | APP BankA | DEBUG_P  | REF_IMG  | APP B v3 | Bank B    | SCRATCH  |
| & Tables | (8 KB)   | (28.8KB) | (FACTORY) | (MODDED) | (384 KB) | (MODDED) | Params    | (64 KB)  |
+----------+----------+----------+-----------+----------+----------+----------+-----------+----------+
```

---

## Section 3: Exact 69-Word Binary Patch Map of Currently Flashed Bank B `bulk_3072_v3`

- **Base Image:** `stock_app_id30.bin` (`66,064` words = `132,128 B`, `CRC = 0xC155`)
- **Flashed Image:** `patched_app_id30_bulk_3072_v3.bin` (`66,064` words = `132,128 B`, `CRC = 0x34A6`)
- **Code Offset Formula:** `code_base = w0x098C` -> `PS1080 PC = file_word - 0x098C`
- **Total Modified Words:** **69** (`1 + 6 + 3 + 3 + 32 + 1 + 11 + 12 = 69`)

### 3.1 Patch Table by Subsystem

#### Group 1 — USB Descriptor Pointer (1 word)
| File Word | PC | Stock | Patched | Function / Purpose |
|---|---|---|---|---|
| `w0x07AB` | `data` | `0x07E9` | `0x07B0` | `alt_ifs[0].pipes`: switches Alt0 from ISO (`0x07E9`) to PrimeSense native stock BULK pipes (`0x07B0`, 512 B MPS, 2 endpoints) |

#### Group 2 — DCD BULK Fast-Path ISR Routing (6 words)
| File Word | PC | Stock | Patched | Function / Purpose |
|---|---|---|---|---|
| `w0x6B75` | `0x61E9` | `0xA101` | `0xA102` | `dcd_enable_ep`: link `PIPE_BULK` (`type=2`) onto fast ISR linked list `[core+0xBF]` |
| `w0x6C55` | `0x62C9` | `0xA151` | `0xA152` | `dcd_disable_ep`: disable BULK `DAINTMSK`/`DIEPCTL` |
| `w0x6CA6` | `0x631A` | `0xA141` | `0xA142` | `dcd_disable_ep`: unlink BULK from `[core+0xBF]` |
| `w0x6DE2` | `0x6456` | `0xA101` | `0xA102` | `dcd_abort_ep`: drain fast DMA queue for BULK |
| `w0x703B` | `0x66AF` | `0xA111` | `0xA112` | `dcd_enqueue_fast`: enqueue BULK requests onto `[ep+0x12/0x13]` |
| `w0x7078` | `0x66EC` | `0xA111` | `0xA112` | `dcd_submit_slow`: bypass slow queue for BULK |

#### Group 3 — `FAST_STARTER` Adaptation for Multi-uFrame BULK (3 words)
| File Word | PC | Stock | Patched | Function / Purpose |
|---|---|---|---|---|
| `w0x0D76` | `0x03EA` | `0x00CC` | `0x018D` | `FAST_STARTER`: skip ISO missed-uFrame abort when BULK DMA transfer is in flight |
| `w0x0DA2` | `0x0416` | `0xA151` | `0xA15F` | `FAST_STARTER`: skip ISO `SetEvenFr`/`SetOddFr` PID override |
| `w0x0DCC` | `0x0440` | `0x4803` | `0x0003` | `FAST_STARTER`: skip `mps * 1` clamp; DMA entire `3072 B` packet in 1 transfer |

#### Group 4 — Zero-Wait Back-to-Back BULK Kick Engine (3-word Hook + 32-word Cave = 35 words)
- **Hook (`w0x123E..w0x1240`, `PC 0x08B2..0x08B4`, ISR exit):**
  - Stock: `0x24B3, 0x3400, 0x8042`
  - Patched: `0x2DB6, 0x3D04, 0xBB0D` (`movl r13, #0xB6; movh r13, #0x04; jr r13` -> jump to `0x04B6`)
- **Code Cave (`w0x0E42..w0x0E61`, `PC 0x04B6..0x04D5`, overwrites dead ISO-abort handler):**

```text
File Word       PC      Hex Words                   Disassembly / Behavior
w0x0E42..0E45   0x04B6  2DBF 3D00 80D2 703D         r3 = [core + 0xBF] (fast ISR ep list head)
w0x0E46..0E47   0x04BA  A130 4012                   if r3 == 0 -> branch 0x04CD (exit ISR)
w0x0E48..0E4B   0x04BC  2D0E 3D00 80D3 705D         r5 = [r3 + 0x0E] (ep->ready_to_start)
w0x0E4C..0E4D   0x04C0  A150 4007                   if r5 == 0 -> branch 0x04C8 (next ep)
w0x0E4E..0E51   0x04C2  2D12 3D00 80D3 705D         r5 = [r3 + 0x12] (ep->req_queue_head)
w0x0E52..0E53   0x04C6  A150 410C                   if r5 != 0 -> branch 0x04D3 (kick now!)
w0x0E54..0E57   0x04C8  2D16 3D00 80D3 703D         r3 = [r3 + 0x16] (ep->next)
w0x0E58         0x04CC  0FEE                        bra 0x04BA (-18 words)
w0x0E59..0E5B   0x04CD  24B3 3400 8042              [original displaced instructions 0x08B2..0x08B4]
w0x0E5C..0E5E   0x04D0  2DB5 3D08 BB0D              jr 0x08B5 (return to normal ISR exit)
w0x0E5F..0E61   0x04D3  2DD9 3D03 BB0D              jr 0x03D9 (FAST_STARTER — ~4 us back-to-back kick!)
```

#### Group 5 — DWC2 TX FIFO Expansion (1 word)
| File Word | PC | Stock | Patched | Function / Purpose |
|---|---|---|---|---|
| `w0x710E` | `0x6782` | `0xA342` | `0xA241` | `fifo_setup`: shifts `DIEPTXF1/2` sizing from `512 B >> 2` to `512 B << 1` = **`4096 B` (`0x0400` 32-bit words = 8×512 B packets) per EP** |

- **DWC2 16 KB Hardware DFIFO Allocation (`0x1000` 32-bit words total):**
  - `RX + EP0 TX`: `0x0300` words (`3,072 B`)
  - `EP1 Video/IR TX (DIEPTXF1)`: `0x0400` words (`4,096 B`)
  - `EP2 Depth TX (DIEPTXF2)`: `0x0400` words (`4,096 B`)
  - **Total Used:** `0x0B00` words (`11,264 B` <= `16,384 B` hardware limit — `5,120 B` margin).

#### Group 6 — Non-Aliasing Exact `2×4 KB = 8 KB` Hardware/Software DMA Rings & Queue Depths (11 words)
| File Word | PC | Stock | Patched | Function / Purpose |
|---|---|---|---|---|
| `w0xDE5A` | `0xD4CE` | `0x2500` | `0x25F0` | Streamer 13-bit HW ring window (`0x2A001858/1818`) `lo_l`: `0x1800 -> 0x1FF0` (`8,176 B` aligned) |
| `w0xDE5B` | `0xD4CF` | `0x3518` | `0x351F` | Streamer HW ring window `lo_h`: `0x1800 -> 0x1FF0` |
| `w0xDE5C` | `0xD4D0` | `0x2600` | `0x26F0` | Streamer HW ring window `hi_l`: `0x1800 -> 0x1FF0` |
| `w0xDE5D` | `0xD4D1` | `0x3618` | `0x361F` | Streamer HW ring window `hi_h`: `0x1800 -> 0x1FF0` |
| `w0x3F11` | `0x3585` | `0xA142` | `0xA141` | EP1 Video queue depth `3 -> 2` (`cmpi r4, #1` — matches exact `2×4 KB` non-aliasing ring!) |
| `w0x3F33` | `0x35A7` | `0x3618` | `0x3620` | EP1 Video SRAM DMA ring wrap `0x1800 -> 0x2000` (`0x2820_4000` / `0x2820_5000`) |
| `w0x3F35` | `0x35A9` | `0x3808` | `0x3810` | EP1 Video SRAM DMA ring stride `0x0800 -> 0x1000` (`4 KB` slot) |
| `w0x3F4D` | `0x35C1` | `0xA140` | `0xA141` | EP2 Depth queue depth `1 -> 2` (`cmpi r4, #1` — unlocks async double-buffered DMA!) |
| `w0x3F4E` | `0x35C2` | `0x4117` | `0x4817` | EP2 Depth queue check branch `bne -> bhi` |
| `w0x3F6D` | `0x35E1` | `0x3008` | `0x3010` | EP2 Depth SRAM DMA ring stride `0x0800 -> 0x1000` (`4 KB` slot) |
| `w0x3F76` | `0x35EA` | `0x300F` | `0x301F` | EP2 Depth SRAM DMA ring mask `0x0FFF -> 0x1FFF` (`0x2810_4000` / `0x2810_5000`, exact `2×4 KB`) |

#### Group 7 — Packetizer & DMA Transfer Lengths -> `3072 B` (`0x0C00`) (12 words)
| File Word | PC | Stock | Patched | Function / Purpose |
|---|---|---|---|---|
| `w0x3988` | `0x2FFC` | `0x2480` | `0x2400` | EP1 Video/IR xfer len `lo` (`0x0780 -> 0x0C00`) |
| `w0x3989` | `0x2FFD` | `0x3407` | `0x340C` | EP1 Video/IR xfer len `hi` (`0x0780 -> 0x0C00`) |
| `w0x398E` | `0x3002` | `0x24E0` | `0x2400` | EP2 Depth xfer len `lo` (`0x06E0 -> 0x0C00`) |
| `w0x398F` | `0x3003` | `0x3406` | `0x340C` | EP2 Depth xfer len `hi` (`0x06E0 -> 0x0C00`) |
| `w0x3F17` | `0x358B` | `0x2880` | `0x2800` | EP2 Depth submit len `lo` (`0x0780 -> 0x0C00`) |
| `w0x3F20` | `0x3594` | `0x3807` | `0x380C` | EP2 Depth submit len `hi` (`0x0780 -> 0x0C00`) |
| `w0x3F52` | `0x35C6` | `0x2480` | `0x2400` | EP1 Video/IR submit len `lo` (`0x0780 -> 0x0C00`; `w0x3F53=0x7860` untouched) |
| `w0x3F54` | `0x35C8` | `0x3407` | `0x340C` | EP1 Video/IR submit len `hi` (`0x0780 -> 0x0C00`) |
| `w0xDE10` | `0xD484` | `0x2680` | `0x2600` | EP1 HW packetizer `0x2A001854` size `lo` (`0x0780 -> 0x0C00`) |
| `w0xDE11` | `0xD485` | `0x3607` | `0x360C` | EP1 HW packetizer `0x2A001854` size `hi` (`0x0780 -> 0x0C00`) |
| `w0xDE25` | `0xD499` | `0x26E0` | `0x2600` | EP2 HW packetizer `0x2A001814` size `lo` (`0x06E0 -> 0x0C00`) |
| `w0xDE26` | `0xD49A` | `0x3606` | `0x360C` | EP2 HW packetizer `0x2A001814` size `hi` (`0x06E0 -> 0x0C00`) |

---

## Section 4: Complete Hardware Register Map

### 4.1 PS1080A6 AHB Clocks, PLL, Streamer & `PRIME_PROCESSOR` Registers

| AHB Address | Name / Function | Stock Value | Modded / Overclock Value | Safety Notes |
|---|---|---|---|---|
| `0x2A00141C` | **Master PLL** (`0x00040000 \| N`, `F = 12*(N+1) MHz`) | `0x00040013` (`240 MHz`) | `0x00040029` (**`504 MHz`**) | Step `N` by `±1` w/ `15 ms` settle and `CPU_DIV >= 6` during ramp! Always restore to `0x13` on exit. |
| `0x2A001400` | **`CPU_DIV`** (CPU & `PRIME_PROCESSOR` clock) | `4` (`60.0 MHz`) | `5` (**`100.8 MHz`** @ 504 MHz) | Set `6` (`84 MHz`) while ramping PLL up/down. |
| `0x2A001404` | **`RGB_DIV`** (`MT9M114` EXTCLK & DVP) | `10` (`24.0 MHz`) | `14` (**`36.0 MHz`**, safe) / `13` (`38.8 MHz`, max) | `12` (`42 MHz`) exceeds DVP timing margin! |
| `0x2A001408` | **`IR_DIV`** (`MT9M001` PIXCLK) | `5` (`48.0 MHz`) | `6` (**`84.0 MHz`** @ 504 MHz) | Hard optical SNR wall = `84 MHz`. |
| `0x2A001414` | **USB / AHB Clock Divider** | `6` | **DO NOT MODIFY** | **CRITICAL:** Writing `5` immediately wedges USB (`-9`), requiring physical replug! |
| `0x2A004400..4424` | **On-Die Laser PWM Block** (`4400=EN`, `4408=PERIOD=500`, `440C=DUTY`, `4424=CNT`) | FW-managed | **NEVER WRITE DIRECTLY** | **CRITICAL:** Raw AHB write mid-stream wedges PS1080 and triggers **`libusbK.sys` BSOD `0xB8`**! Always use firmware **`OP 0x1F` / `OP 0x20`** below instead (`0` drops, `0` crashes)! |
| `0x2A001814` | EP2 (Depth) HW Packetizer Burst Size | `0x06E0` (`1760 B`) | `0x0C00` (**`3072 B`**) | Patched in `bulk_3072_v3` (`w0xDE25/DE26`). |
| `0x2A001818` | EP2 (Depth) 13-bit HW Streamer Ring Window | `0x1800` | `0x1FF0` (`8,176 B` aligned) | Patched in `bulk_3072_v3` (`w0xDE5A..DE5D`). |
| `0x2A001854` | EP1 (Video/IR) HW Packetizer Burst Size | `0x0780` (`1920 B`) | `0x0C00` (**`3072 B`**) | Patched in `bulk_3072_v3` (`w0xDE10/DE11`). |
| `0x2A001858` | EP1 (Video/IR) 13-bit HW Streamer Ring Window | `0x1800` | `0x1FF0` (`8,176 B` aligned) | Patched in `bulk_3072_v3` (`w0xDE5A..DE5D`). |
| `0x2A003804` | `PRIME_PROCESSOR` Input IR Frame Geometry | `640×480` full | `(0x05FF << 16) \| (ir_h + 11)` | Vertical ROI (`ir_h = 2 * dep_h + 16`) for 81–119.3 FPS depth. |
| `0x2A003830` | `PRIME_PROCESSOR` Output Depth Height Pair | `480` | `(dep_h << 16) \| dep_h` | Vertical ROI (`dep_h` in `200..480`). |
| `0x2A0038B4` | `PRIME_PROCESSOR` Window Max Row | `479 << 16` | `(dep_h - 1) << 16` | Vertical ROI. |
| `0x2A0038B8` | `PRIME_PROCESSOR` Window Max Row & Col | `(479 << 16) \| 0x027F` | `((dep_h - 1) << 16) \| 0x027F` | Vertical ROI. |
| `0x2A0038C4` | `PRIME_PROCESSOR` IR Line Counter | `(ir_h_full + 11) << 16` | `(ir_h + 11) << 16` | Vertical ROI. |
| `0x2A0038E8` | `PRIME_PROCESSOR` Line DMA Threshold | `(6*480 << 16) \| 0x32` | `((6 * dep_h) << 16) \| 0x0032` | Vertical ROI. |
| `0x2A003C00` | `PRIME_PROCESSOR` Output Pipeline Mux | `0x03FF0001` (Depth) / `0x03FF001C` (VGA IR) | **`0x03FF001D`** (Simultaneous Depth + VGA IR!) | Unlocks zero-parallax simultaneous EP1 IR + EP2 Depth (`0x0006=2` + `0x0005=3`). |
| `0x2A003C08` | EP1 IR / Depth Mux Control (mask `0x0FF8`) | `0x00` (Depth) / `0x08` (VGA IR) | **`0x08`** (True raw IR speckles) / `0x10` (HW `Depth16Z` mirror on EP1) | `>= 0x20` disables EP1 output (`0 FPS`). |
| `0x2A003C20` | `PRIME_PROCESSOR` Output Packetizer Lines | `(8*480 << 16) \| 0x303` | `((8 * dep_h) << 16) \| 0x0303` | Vertical ROI. |

### 4.2 Aptina `MT9M001` IR / Depth CMOS (`I2C bus=0`, `slave=0x5D`, `ID=0x8431`)

| Reg | Name | Stock | Modded Value(s) | Purpose & Limits |
|---|---|---|---|---|
| `0x00` | `CHIP_VERSION` | `0x8431` | Read-only | Identifies Aptina `MT9M001`. |
| `0x02` | `COL_START` | `20` | `20` (`NORMAL`), **`52` (`NEAR`, `dCol=+32`)**, **`68` (`ULTRA-NEAR`, `dCol=+48`)** | Hardware Optical Near Mode! Shifts disparity by `+4 * dCol`, cutting min Z from `0.80 m` -> `0.40 m` / `0.32 m`. |
| `0x03` | `WINDOW_HEIGHT` | `1023` (cropped IR) | `ir_h - 1` (`ir_h = 2 * dep_h + 16`) | Vertical ROI height for `81.5–119.3 FPS` real 3D Depth. |
| `0x05` | `HORIZ_BLANKING` | `90` | **`0`** (verified clean below datasheet `9`!) | Boosts full `640×480` depth to **`57.25 FPS`** (`84.1%` valid, `lost = 0`) and `640×160` to `151 FPS`! |
| `0x06` | `VERT_BLANKING` | `74` (stock init) | Floor = **`15` (`0x0F`)**; Phase-Lock nudge **`+1..+280` lines** | Writing `< 15` clamps to `15`. Writing a single-frame `+260` line pulse shifts IR frame phase by an exact **`+8.3 ms` (`+90°`, `33.4 → 41.7 ms`) with `0` lost USB packets** (`PhaseLockController`)! |
| `0x09` | `SHUTTER_WIDTH` | `0x03E8` | `0x03E8` (`normal`), `0x0280` (`near`), `0x01C0` (**`42.7%` short-duty = `88.7%` valid depth!**), `0x0140` (`ultra_near`), **`<= ir_h - 8` in ROI** | **CRITICAL:** Must be `<= ir_h - 8` in Vertical ROI or shutter throttles FPS! Short duty (`0x01C0`) maximizes clean phase-locked non-overlapping exposure windows. |
| `0x20` | `READ_MODE_2` | Stock | **Do NOT set Bit 4** | Bit 4 (Row Skip) hits `93.8 FPS` SOF but destroys speckles (`0.6%` valid). |
| `0x35` | `GLOBAL_GAIN` | `0x0064` | `0x0064` (`normal`/ROI), `0x0058` (`near`), `0x0048` (`ultra_near`) | Prevents IR saturation at close range (`0.32–0.40 m`). |
| `0x5F..0x62` | Analog BLC Offsets | Stock | Leave stock | Tested at `86 MHz`; cannot recover ADC noise above `84 MHz`. |

### 4.3 Aptina `MT9M114` RGB CMOS (`I2C bus=1`, `slave=0x48`, `ID=0x2481`)

| Reg / Var | Name | Stock | Modded Value(s) | Purpose & Warnings |
|---|---|---|---|---|
| `0x0000` | `CHIP_ID` | `0x2481` | Read-only | Identifies Aptina `MT9M114`. |
| `0x300A` / `0xC812` | `FRAME_LENGTH_LINES` / `cam_sensor_cfg_fll` | `676` | **`500`** (commit via `SET_STATE(0x28)` at 24 MHz!) | **CRITICAL BLACKOUT FIX:** Poking raw `0x300A=500` while leaving MCU `0xC812=676` lets AE drive `0x3012` (`CIT`) up to `608 > 500`, wrapping the rolling shutter into a permanent `mean=3.0` black-frame latch (`50.0 FPS`)! Always commit `0xC812=500`, `0xC886=0x0400`, `0xC88C=0xC88E=0x2899` via `SET_STATE(0x28)` at 24 MHz BEFORE PLL ramp -> MCU clamps `CIT <= 337 < 500` permanently even in darkness! |
| `0x300C` | `LINE_LENGTH_PCK` | `1182` | **`1182`** (binning) | Hard zero-smear floor = `1182` in `0x0331` binning (`925` in skipping). |
| `0x3012` | `COARSE_INTEGRATION_TIME` | `<= 670` | Managed by MCU (`<= 337`) | **Never poke raw `0x3012` past MCU `0xC812` after PLL ramp** (triggers AE blackout latch above). |
| `0xC834` | `cam_sensor_cfg_read_mode` | `0x0331` (2×2 Binning) | Keep `0x0331` | `0x0110/0x0111` (2×2 Skipping) cuts min `0x300C -> 940` but halves MCU clock (`38.7 FPS`). |
| `0xC88C` / `0xC88E` | `cam_ae_max_fps` / `min_fps` (Q8.8) | `0x1E09` | **`0x2899`** (VGA 500L) / **`0x7800`** (ROI) | **CRITICAL:** `>= 0x8000` overflows signed Q8.8 and stalls (`0 FPS`); locking `min_fps == max_fps` prevents AE from stretching FLL in dark rooms! |
| `0xC97E` | `sys_pll_enable` (MCU var) | `0` / stock | `1` (enable on-chip PLL) | Commit via `0xDC00 = 0x28` (`SET_STATE`), then poll `0x0080` bit 1 clear. |
| `0xC980` | `sys_pll_m_n` (`M \| N<<8`) | Stock | `0x0110` (`M=16, N=1`) | With `P=5` (`0xC982 = 0x0500`) -> `32 MHz` PIXCLK = **`55.57 FPS` full VGA at stock `240 MHz` SoC PLL**! |
| `0xC982` | `sys_pll_p` (`P<<8`) | Stock | `0x0500` (`P=5`) | See `0xC980`. |
| `0xDC00` / `0x0080` | `SYSMGR_NEXT_STATE` / `COMMAND_REG` | — | `0x28` (`CHANGE_CONFIG`) | Applies MCU PLL/sensor variable changes cleanly. |

### 4.4 PS1080 Firmware Parameter Registers (Vendor Control `0x03` / `0x04`)

| Param Reg | Name | Verified Working Values | Rejected / Ignored in FW `5.1.4` |
|---|---|---|---|
| `0x0005` | `IMAGE_STREAM_MODE` | `0` (OFF), `1` (Bayer RGB ON), `2` (YUV), `3` (IR ON) | — |
| `0x0006` | `DEPTH_STREAM_MODE` | `0` (OFF), `2` (Depth ON) | — |
| `0x000C` | `IMAGE_FORMAT` | `0` (Bayer 8-bit raw, `307.2 KB`), **`1` (Bit-exact HW Lossless 3-ch UYVY-stride `Bayer8Z`, `228–236 KB`, `-24%` wire!)** | — |
| `0x000D` | `IMAGE_RESOLUTION` | `1` (`640×480` VGA) | `0` (QVGA) rejected/ignored |
| `0x000E` | `IMAGE_FPS` | `0x1E` (`30 Hz` nominal) | — |
| `0x0012` | `DEPTH_FORMAT` | **`1` (HW Lossless `Depth16Z`, ~4.2× smaller)**, `3` (Raw 11-bit `422.4 KB`) | — |
| `0x0013` | `DEPTH_RESOLUTION` | `1` (`640×480` VGA) | `0` (QVGA) rejected/ignored |
| `0x0014` | `DEPTH_FPS` | `0x1E` (`30 Hz` nominal) | `60` (`0x3C`) rejected |
| `0x0018`, `0x0037` | Depth Registration / Aux | — | `1` rejected/ignored in FW `5.1.4` |
| `0x0105` | `LDP_SAFETY_ENABLE` (Extended Param) | `0` (Disarms LDP shutdown during multi-Kinect laser gating!) | — |

### 4.5 Safe Zero-Drop Multi-Kinect IR Laser Gating Opcodes (`OP 0x1F` / `OP 0x20`, Live Hardware Verified!)

Decoded directly from `flash_dump_1473_5.1.4.bin` (`STD_OP_TBL`) and **verified across 16 live gating cycles on real Xbox 360 Kinect 1473 hardware with `0` crashes and `0` dropped USB packets**:

| Firmware Opcode | Name / Arguments | Verified Hardware Behavior |
|---|---|---|
| **`OP 0x1F`** | `SET_EMITTER_SET_POINT(setpoint_u16)` | Writing `0` (with `0x0105 = 0`) cleanly ramps the 830 nm IR laser completely **OFF** (`valid_depth: 91.6% → 0.0%`, `I2C bus 0 slave 0x49` photodiode monitor ADC `0x18 → 0x00`, `103–104 ms` APC ramp) while `0x0006 = 2` Depth16Z streams continuously with **`0` dropped USB packets**! Writing the factory setpoint (e.g. `107`) restores full depth (`89.7% → 91.6%`, `36.6 ms` ramp-on) with **`0` drops**. |
| **`OP 0x20`** | `GET_EMITTER_DATA()` | Returns live telemetry tuple `(state, setpoint, pd_reading, ..., dac_duty=288, pwm_period=500)` used by `KinectTurboCapture.get_ir_emitter_info()` to save & cleanly restore the unit's exact factory laser setpoint on exit. |
| **`I2C 0x00:0x49`** | Photodiode Monitor ADC | Read-only laser optical output telemetry (`0x18` laser ON, `0x00` laser OFF). |

---

## Section 5: Safe Recovery, Stock Restore & Recommended Live Usage

### 5.1 Brick-Proof Safety & One-Command Stock Firmware Restore
Because **Factory Bank A (`id=8`, `off=0x010000`, `CRC=0xEB35`)** and all boot partitions (`id=0..6`) were **never modified**:
1. **Restore 100% Stock Bank B ISO Firmware (`CRC = 0xC155`):**
   ```powershell
   kononect-flash --restore firmware_backups\kinect_1473_stock_bankB_crcC155_*.bin
   ```
   Deletes Bank B `id=30`, writes your device's pristine local stock backup (`0x060000`), verifies `CRC = 0xC155` in `FILE_TABLE`, and executes `SET_MODE(4)` soft reboot.
2. **Re-Flash Modded `bulk_3072_v3` (`CRC = 0x34A6`) Anytime:**
   ```powershell
   kononect-flash --install
   ```
3. **Automatic Factory Bank A Fallback:** If Bank B (`0x060000`) ever failed CRC verification on boot, `BOOT_MANAGER` (`id=6`) automatically boots Factory Bank A (`id=8`, `0x010000`, stock ISO).
4. **If USB Ever Wedges or `MT9M114` AE Gets Stuck:** Simply unplug and replug Kinect USB/power (or issue `SET_MODE(4)` via opcode `0x06`). All PLL/AHB/I2C overclocks are **volatile** and reset cleanly to stock `240 MHz` on power cycle or normal script exit.

### 5.2 Hardware Profiles in `kononect` v2.0 (`--hw-profile`)

| `--hw-profile` | PLL / Divs (`cpu/ir/rgb`) | `MT9M001` (`hb/vb/h`) | `MT9M114` (`0x300A`) | Codecs (`RGB / Depth`) | Measured Capture Performance |
|---|---|---|---|---|---|
| **`worldrecord`** | `600 MHz` (`5 / 7 / 14`) | `0 / 4 / 480` | `500` (`640×480`) | `Bayer8Z` + `Depth16Z` | **`72.52 FPS` RGB + `56.69 FPS` Depth = `129.21 Hz` full-VGA (`lost=0` depth)** |
| **`extreme`** *(default `--amethyst`)* | `588 MHz` (`5 / 7 / 14`) | `0 / 4 / 480` | `500` (`640×480`) | `Bayer8Z` + `Depth16Z` | **`71.23 FPS` RGB + `55.70 FPS` Depth = `126.93 Hz` full-VGA (`84.6%` peak valid)** |
| **`max`** | `588 MHz` (`5 / 7 / 15`) | `0 / 4 / 480` | `500` (`640×480`) | `Bayer8Z` + `Depth16Z` | **`66.33 FPS` RGB + `55.08 FPS` Depth = `121.40 Hz` literal `0`-loss (`0` RGB, `0` Depth)** |
| **`ultra`** | `504 MHz` (`5 / 6 / 14`) | `0 / 4 / 480` | `500` (`640×480`) | `Bayer8Z` + `Depth16Z` | **`60.91 FPS` RGB + `55.97 FPS` Depth = `116.88 Hz` conservative `0`-loss** |
| **`--dynamic-roi`** (modifier) | `588 / 600 MHz` | `0 / 4 / 200..480` | `500` (`640×480`) | `Bayer8Z` + `Depth16Z` | **`127 – 184+ Hz` live `17 ms` hot-switching Depth ROI (`85.3–89.9%` valid) + full-VGA RGB** |
| `roi120` | `504 MHz` (`5 / 6 / 14`) | `0 / 4 / 200` | `500` (`640×480`) | `Bayer8Z` + `Depth16Z` | **`60.9 FPS` RGB + `122.7 FPS` `640×200` Real 3D Depth (`88.8%` valid)** |
| `turbo260` | `504 MHz` (`5 / 6 / 14`) | `0 / 4 / 160` | `196` (`640×180`) | `Bayer8` + `Depth16Z` | **`136.8 FPS` `640×180` RGB + `148.4 FPS` `640×160` Depth = `285.2 Hz` full-width** |
| `turbo300` | `504 MHz` (`5 / 6 / 13`) | `0 / 4 / 160` | `196` (`320×180`) | `Bayer8` + `Depth16Z` | **`169.3 FPS` `320×180` RGB + `156.2 FPS` `640×160` Depth = `325.5 Hz` combined** |
| `safe` | `504 MHz` (`6 / 7 / 15`) | `90 / 8 / 480` | `676` (`640×480`) | Raw `Bayer8` + Raw 11-bit | `42 FPS` RGB + `45 FPS` Full-VGA Depth (`87 Hz`) |

### 5.3 Recommended Live Launch Commands

- **Headless Ultra-Low-Overhead Amethyst VR Daemon (Auto-Detected GPU + iGPU Seg Offload + 127 Hz `extreme`):**
  ```powershell
  kononect-track --amethyst --quality balanced --hw-profile extreme
  ```
- **Live `17 ms` Dynamic Hardware Depth ROI (`127 – 184+ Hz` Auto-Tightening):**
  ```powershell
  kononect-track --amethyst --quality balanced --hw-profile extreme --dynamic-roi
  ```
- **Interactive 120 Hz 2D + 3D OpenCV HUD Viewer (`mocap` Quality):**
  ```powershell
  kononect-track --quality mocap --hw-profile extreme
  ```
- **Experimental Multi-Skeleton Mode:**
  ```powershell
  kononect-track --multi-skeleton --max-people 3 --hw-profile max
  ```
- **Live HUD Hotkeys:** `[N]` cycle Optical Near Mode (`AUTO -> NEAR -> ULTRA-NEAR -> NORMAL`) | `[O]` toggle synthetic occlusion bar | `[S]` save snapshot to `captures/` | `[Q]` / `[ESC]` clean shutdown (ramps PLL safely back to `240 MHz`).

---

## Section 6: Xbox 360 Kinect Model `1414` (`PS1080 0x00202020`, `MT9M112`) Firmware & Patch Map

Verified directly against pristine Xbox 360 Kinect Model `1414` SPI flash (`VID 0x045E, PID 0x02AE, bcdDevice=0x010b`):

- **SoC / ASIC:** Original PrimeSense **`PS1080`** (`chip_id = 0x00202020`, Stock FW `5.1.4`, FPGA `0x010b`, 1 MiB SPI Flash)
- **IR / Depth CMOS:** Aptina **`MT9M001`** (`I2C bus=0, slave=0x5D`) — identical to Model `1473` (supports `Reg 0x05=0`, Near Mode `ColStart=52/68`, `Depth16Z`, and Dynamic Depth ROI!)
- **RGB CMOS:** Aptina **`MT9M112`** (`I2C bus=1, slave=0x48`, **8-bit paged register map `Page Reg 0xF0`**, **`Chip ID = 0x148C`**) — **NOT `MT9M114`!** `kinect_turbo_capture.py` auto-detects `0x148C` vs `0x2481` at startup so `MT9M114`-only MCU registers (`0x098E`/`0xC8xx`/`0xDC00`) are **never** written to a Model `1414`!
- **Active Bank B `APPLICATION` (`id=28`, `off=0x060000`):** `62,526` words (`125,052 B`), **`CODE_BASE = w0x0734`** (`w[0]=0x0731`), Stock **`CRC = 0xF899`** → Kononect `bulk_3072_v3` **`CRC = 0x7F80`** (exact 69 patched words).
- **Untouched Factory Bank A (`id=12`, `off=0x010000`):** `62,732` words (`125,464 B`, `CRC = 0x6DE5`, `attr=0x8000`) — **100% untouched factory fallback**.
- **Verified Free Flash Gap for `DEBUG_PARAMS` (`type=16`):** `0x01F50C .. 0x030000` (`136,680 B` free) → `0x029000` is 100% conflict-free on both `1414` and `1473`!

### 6.1 Verified 69-Word Model `1414` `bulk_3072_v3` Patch Manifest (`0xF899 → 0x7F80`)

| Group | Model `1414` Word Index(es) | Stock → Patched | Purpose |
|---|---|---|---|
| **1. Alt0 ISO→BULK Pipes** | `w0x0610` | `0x064E → 0x0615` | Switch `alt_ifs[0].pipes` from ISO (`0x03C0`) to PrimeSense native BULK 512 B (`0x0200`) |
| **2. DWC2 Fast BULK Routing** | `w0xC2FF, C3D7, C428, C564, C7BD, C7FA` | `cmpi #1 → #2` | Route `PIPE_BULK` (`type=2`) onto PS1080 fast ISR list & async DMA queue |
| **3. `FAST_STARTER` (`PC=0x0659`)** | `w0x0DCA, 0DF4, 0D9E` | `A151→A15F`, `4803→0003`, `00CC→018D` | Skip ISO frame parity & missed-uFrame abort; issue full `3072 B` burst in 1 DMA |
| **4. Zero-Wait BULK Kick Cave** | `w0x1266..1268` + `w0x0E6A..0E89` (`32w`) | Hook → `PC=0x0736`, return `PC=0x0B35`, kick `PC=0x0659` | `~4 µs` back-to-back BULK DMA re-kick right from ISR exit (replaces `125 µs` EOPF wait) |
| **5. DWC2 TX FIFOs (`4 KB`/EP)** | `w0xC890` | `0xA342 → 0xA241` | Expand `DIEPTXF1` & `DIEPTXF2` from `512 B` to `4096 B` each |
| **6. Non-Aliasing `2×4 KB` Rings** | `w0x5371, 53AD..53AE, 4CEA..4CED, 5393, 5395, 53CD, 53D6` | Depth `2`, ring `0x1FF0`, wrap `0x2000`, stride `0x1000` | Eliminate 13-bit hardware streamer SRAM aliasing across EP1 & EP2 |
| **7. `3072 B` DMA & HW Packetizer** | `w0x4D1C..4D1D, 4D22..4D23, 5377/5380, 53B2/53B4, 4CB7..4CB8, 4CA5/4CAC` | `0x0780 / 0x06E0 → 0x0C00` | Bump EP1 & EP2 DMA submit & hardware packetizer burst sizes (`4CA5`/`4CAC` compiler-interleaved!) |

---

## Section 7: Sony PlayStation 3 Eye (`OV534` / `OV7720`) Native WinUSB RAW8 Bayer Driver

Used in **Multikonnect v3.0** (`kononect/multikonnect/sources.py`, `PS3EyeNode`):

- **USB Identity:** `VID 0x1415, PID 0x2000`, Bulk Video IN Endpoint **`0x81`** (`512 B` wMaxPacketSize, `2048 B` UVC payload chunks with 12-byte PTS/FID/EOF headers).
- **Control & SCCB Protocol:** Vendor control `bmRequestType = 0x40` (write) / `0xC0` (read), `bRequest = 0x01`, `wIndex = reg`; OV534 SCCB bridge registers `0xF1=0x42` (OV7720 slave), `0xF2` (subaddr), `0xF3` (write), `0xF4` (read), `0xF5` (op `0x37`/`0x33`/`0xF9`), `0xF6` (status `0x00=OK`).
- **RAW8 Processed Bayer Mode (`0x12=0x01` VGA / `0x41` QVGA, `GRBG` → `cv2.COLOR_BAYER_GR2RGB`):** Cuts USB payload in half (`307,200 B` VGA / `76,800 B` QVGA) vs. YUYV, enabling live verified **`70.4 FPS` VGA**, **`187.4 FPS` QVGA**, and **`241.4 Hz` simultaneous Multikonnect** (`Kinect 1473 + PS3 Eye`) on a single shared USB hub!

---

## Section 8: `bulk_3072_v4_multisync` Multi-Kinect Hardware TDM & Wireless Optical Sync Firmware

Layered cleanly on top of `bulk_3072_v3` (**Bank B `0x060000` ONLY**; Factory Bank A `0x010000`, bootloader, and `REF_IMAGE` remain 100% untouched; seamlessly upgradeable from BOTH stock `5.1.4` and existing `bulk_3072_v3`, with 100% backward-compatible `mode = 0` single-Kinect default at boot):

| Model | SoC / Chip ID | Bank B Words | Stock CRC | `bulk_3072_v3` CRC | **`bulk_3072_v4_multisync` CRC** | `SYNC_BLK` RAM (`22w`) | `TDM_CAVE` (`74w`) | `VEC_CAVE` (`126w`) | `ADC_CAVE` (`20w`) |
|---|---|---:|---|---|---|---|---|---|---|
| **Model 1473** | `PS1080A6` (`0x00212020`) | `66,064` | `0xC155` | `0x34A6` | **`0x19F8`** | `0x07E9..0x07FE` (`w0x07EB`) | `PC 0x04D6..0x0519` (`68/74w`) | `PC 0x0082..0x00FF` (`126/126w`) | `PC 0x0417..0x0428` (`18/20w`) |
| **Model 1414** | `PS1080` (`0x00202020`) | `62,526` | `0xF899` | `0x7F80` | **`0xC970`** | `0x064E..0x0663` (`w0x0650`) | `PC 0x0756..0x0799` (`68/74w`) | `PC 0x0082..0x00FF` (`126/894w`) | `PC 0x0697..0x06AA` (`20/20w`) |

### 8.1 Firmware Architecture & Verified Hook Sites

1. **USB `EOPF` Hardware `SOFFN` TDM Engine (`1473 PC 0x03D6..0x03D8` / `1414 PC 0x0656..0x0658`):**
   - Hooked strictly BEFORE `bulk_3072_v3`'s `FAST_STARTER` kick-cave entry (`0x03D9` / `0x0659`) so ONLY genuine `125 µs` USB 2.0 `EOPF` microframes execute `TDM_CAVE` (`0` overhead on BULK burst turnarounds).
   - Reads DWC2 `DSTS (0x2800_0808)` `[21:8]` (`SOFFN`, 14-bit `0..16383`, exact `8.000` ticks/ms locked to host xHCI crystal), stores live `cur_soffn`, and in `mode = 2` evaluates:
     `pos = (SOFFN + phase_offset) & cycle_mask`, enabling the 830 nm IR laser iff `win_start <= pos < win_end`.
   - Power-of-2 `cycle_mask` (`0x00FF` = 32 ms, `0x01FF` = 64 ms, `0x03FF` = 128 ms, `0x07FF` = 256 ms, `0x0FFF` = 512 ms) divides `16384 = 2^14` cleanly with **0 µs wrap discontinuity** across `16383 -> 0`.
   - Writes hardware `PWM_ENABLE` (`0x2A00_4400`, AHB word addr `0x1500_2200`) strictly `0` (OFF) or `1` (ON) ONLY on `0 <-> 1` gate transitions via internal `ahb_write32_isr` (`1473: 0x93A4` / `1414: 0x0BA8`), leaving the factory-calibrated eye-safe `PWM_DUTY` (`0x2A00_440C`) **100% untouched in silicon**!
2. **Periodic APC PID & Photodiode Watchdog Gate (`1473 PC 0x4705..0x4707` / `1414 PC 0x8A7A..0x8A7C`):**
   - Hooks the periodic APC task (`0x46F6` / `0x8A6E`), suppressing APC PID drift and open-circuit photodiode `0x000D` / `0x000F` watchdog latch ONLY when `mode != 0 && flags != 0`; when `mode == 0`, stock APC runs 100% untouched.
3. **EP2 Depth SOF Hardware Timestamper (`1473 PC 0x3083..0x3085` / `1414 PC 0x4669..0x466B`):**
   - Hooks the live hardware streamer `0x7100` Depth SOF packet inspector, latching `cur_soffn -> depth_sof_soffn` and incrementing `depth_frame_cnt` on every real hardware Depth frame start so host software knows the exact `125 µs` timestamp of every `MT9M001` rolling-shutter frame!
4. **Eye-Safe ADC Under-Limit Blanking Gate (`1473 PC 0x49E5..0x49E7` / `1414 PC 0x8E35..0x8E37`):**
   - Placed in the proven-dead `20`-word ISO `SetEvenFr/SetOddFr` block (`0x0417..0x042A` / `0x0697..0x06AA`, zero external branches) already bypassed by `bulk_3072_v3`.
   - When `mode != 0 && flags != 0`, skips **only** the `sample < min` dark-photodiode / low-current branch during intentional blanking while **always** executing the `max < sample` branch so hardware over-power, over-current, and over-temperature safety shutdowns remain **100% active in silicon**. When `mode == 0`, stock under-limit checks run untouched.

### 8.2 Custom Vendor Opcodes (`STD_OP_TBL` `0x1A` & `0x1B`, `unlock_req = 0`)

- **Eye-Safe By Construction:** `OP 0x1B` accepts **NO laser power/duty argument** and `TDM_CAVE` NEVER writes `PWM_DUTY` (`0x2A00_440C`) — it strictly toggles `PWM_ENABLE` (`0x2A00_4400`) between `0` and `1`! On `mode 0 -> nonzero`, firmware reads `0x2A00_440C` via `ahb_read32` (`1473: 0x93B6`, `1414: 0x0BBA`) for live duty telemetry. On `mode nonzero -> 0`, `OP 0x1B` immediately restores `0x2A00_4400 = 1` before stock APC resumes.

| Opcode | Name | Request Payload | Reply (`16 × uint16` = `32 B` `SYNC_BLK`, 4-word aligned) |
|---|---|---|---|
| **`0x1A`** | `GET_SYNC_STATUS` | Empty (`0 B`) | `[0] magic=0x4B53 ("KS")`, `[1] version=4`, `[2] mode (0=off,1=manual,2=tdm)`, `[3] cycle_mask`, `[4] win_start`, `[5] win_end`, `[6] phase_offset`, `[7] flags`, `[8] cur_gate_state`, `[9] cur_soffn`, `[10] gate_transitions`, `[11] saved_duty`, `[12] depth_sof_soffn`, `[13] depth_frame_cnt`, `[14] saved_duty_hi (0)`, `[15] applied_mode` |
| **`0x1B`** | `SET_SYNC_CONFIG` | `6 × uint16`: `(mode, cycle_mask, win_start, win_end, phase_offset, flags)` | Echoes updated 16-word `SYNC_BLK` (identical wire layout to `OP 0x1A`) |

### 8.3 Zero-Wire Wireless Optical Structured-Light Sync (`--kinect-sync wireless_optical`)

Built directly on `bulk_3072_v4_multisync` (`kononect/multikonnect/kinect_sync.py`):
- **Physics:** Leader Kinect strobes its 830 nm DOE projector in `OP 0x1B mode = 2` (`< 50 µs` sharp PWM edges). Each Follower's `MT9M001` rolling shutter scans 480 rows across `~16–28 ms` (`~33–58 µs/row`), recording a crisp horizontal transition at row `y_edge` directly inside its live `Depth16Z` valid-pixel row profile (or raw IR frame) with zero stream restarts.
- **Exact Zero-Wire Phase Lock:** Combining `y_edge` with the Follower's local hardware `depth_sof_soffn` (`OP 0x1A`):
  `leader_edge_soffn = (depth_sof_soffn + round((y_edge / H) * readout_uframes)) & 0x3FFF`
  locks Follower's `phase_offset` (`OP 0x1B`) to **`±0.25–0.5 ms`** (`±2–4` microframes) even across completely independent PCIe xHCI controllers or separate PCs with ZERO wires!
- **Continuous Drift Tracking:** Once locked, `compute_depth_band_phase_error()` compares top-band vs. bottom-band `Depth16Z` valid density and nudges `phase_offset` by `±1..4` microframes whenever independent crystals drift (`±20–50 ppm`), maintaining `0.0%` optical overlap indefinitely.

---

## Section 9: `bulk_3072_v5_pace` PROTOTYPE (Model 1473) and what the sensor can give at most

**Runs on a real Kinect 1473 since 2027-01-01:** first in volatile memory (9.6), then flashed. Since the same evening both Kinects have **revision 1** (9.8). The simulator alone had missed two mistakes (9.7).

### 9.1 What it does

Everything of v4 stays (streams, laser time sharing, commands `0x1A`/`0x1B`). New, both off after power-on:

| | |
|---|---|
| **Time stamp in depth pictures** | Bytes 8-11 of a depth picture's first packet: USB frame clock (14 bit, 125 us) and picture number. Stock puts zero there, because the register it reads (`0x2A0018CC`) is never filled |
| **Exact pace of depth pictures** | Sets the infrared sensor's exposure (`Reg 0x09`) anew for every picture, with a 16-bit fraction. 1809.73 lines = 1809 or 1810 in the right mixture |
| **Phase shift** | A number of lines added for the next n pictures |
| **Every n-th picture with another exposure** | For example long ones for dark surfaces among short ones for fast movement |

| Command | Request | Reply: 16 words |
|---|---|---|
| `0x12` get | - | magic `0x3550`, stamp, pace, lines, fraction, slew pictures, slew lines, every, other lines, sum, nth, last picture, written lines, writes, errors, spare |
| `0x18` set | 8 words: stamp .. other lines | the same |

It does not touch the laser or its safety checks. Exposures outside 64..2560 lines are ignored.

### 9.2 Where it sits

- 180 words at `0x3466`, in the body of a **test picture generator** (parameter `0x0300`) that nothing uses; its entrance (`0x3464`) now jumps to its end. Its variables (`0x03AE`) hold the settings;
  outside the generator they are only read (`0x33EF`, `0x3457`).
- The stamp goes in at `0x30AF`, where the stock code stores its own, always zero, time in the header. v4's hook at `0x4705` (main loop) leads to the pacing first. The sensor is written from the main
  loop, never from an interrupt.
- Checksums: stock `0xC155`, v4 `0x19F8`, **v5 `0x0C4B`**. Model 1414 is not supported.

### 9.3 Trying it, and going back

```powershell
python firmware\kononect_flasher.py --install --firmware v5_pace
```

Saves the whole flash and the current Bank B first, replaces Bank B only, and never happens by default. Close Studio before. To try it without flashing: 9.6.
From reading the code, the new parts run only while depth is streaming. If the Kinect stops answering then: unplug USB *and* power, plug in again, do not start
depth, and run `--restore` with the backup. That way back was tested on a simulated device only. If a Kinect did not start at all, only a flash programmer would help.

### 9.6 Changing the running program in volatile memory

`firmware/kononect_ram.py`. Nothing is written to flash; unplugging USB and power brings the flash version back.

- **Program memory is on the bus at `0x20020000 + 2 * code address`, data memory at `0x20000000 + 2 * data address`.** Found in the firmware's own overlay loader (`0xA98E`, table at data `0x0000`, count at `0x0018`):
  word from flash at `0x22000000 + 2 * position`, store at `0x20020000 + 2 * 0xCF54` upward. `READ_AHB` (`0x14`) and `WRITE_AHB` (`0x15`) reach it. On both Kinects all 53,076 words of running code could be compared with the image.
- The boot loader (48 words at flash word `0xF000`) uses the processor instead: `ADF4` turns stores into program-memory stores, `ACF4` ends that. It is the only place in the whole flash that does.
- A jump of two words (`movl`, `movh`) in a running loop cannot be changed in one write. In between it must lead somewhere valid: see `plan_v4_to_v5`.
- `--check` compares, `--load-v5` changes v4 into v5, `--undo` goes back. 94 writes of 32 bits, each checked before and after.

### 9.7 Measured on real hardware (Kinect 0 with v5, Kinect 1 with v4 beside it, `scripts/test_v5_live.py`)

| | Result |
|---|---|
| Streams with everything off | same as v4: 33.10 depth and 30.46 color pictures per second, nothing lost |
| Time stamps | one tick = 125.00 us; 4,569 pictures in 150 s without a gap in their numbers |
| Exact pace | 1700.5 lines asked, 1701.42 measured by the stamps (one line is overhead); 1809.73 asked, 1810.58 measured |
| Depth in step with color (`depth_in_step`) | both Kinects, v5 and v4: median 0.2 ms apart over 150 s, 90 % within 1 ms. v5 lost 2 depth and 1 color picture, v4 none and 1 |
| Laser time sharing | 16 switches per second on both, as v4 |
| Every n-th picture with another exposure | revision 0: order irregular. Corrected in revision 1 (9.8) |
| After "pace off" | the last exposure stays. Revision 1 can write the normal one once and stop (pace = 2) |

Two mistakes that only the device showed:

1. The stamp was overwritten a few instructions later by the stock code, at `0x30B1`.
2. **`movi` and `cmpi` take a signed number.** `movi r4, 9` loads `0xFFF9`. About 600 writes went to sensor register `0xF9` instead of `0x09`, without visible effect. The assembler now refuses 8-15, and the simulator does as the chip.

### 9.8 Revision 1 (checksum `0x0C4B`; revision 0 was `0xD1E9`)

- **Exposure is written 3 ms after a picture starts**, not at once. Revision 0 wrote it within 0.4 ms of the start, which is when the sensor takes it over: chance decided which picture got it.
- Each other exposure now covers exactly two pictures, so "every 4th" gives long-long-short-short without exception. It is not used: 300 to 900 lines add at most 0.1 % of the picture to 1664 lines,
  2500 lines 1.3-1.6 %.
- `pace = 2`: write the exposure once, then stop. The last word of the answer is the revision.
- On the PC: time stamps are on with v5, and depth is kept in step with color unless `KONONECT_DEPTH_IN_STEP=0`. The control uses the chips' clocks instead of the arrival at the PC and learns the crystal's
  error: 90 % of depth pictures within 0.24 ms of color after a minute (1 ms before). Studio shows it under each depth picture.
- Replacing an older v5: `--install --firmware v5_pace --base YOUR_V4_BACKUP.bin`.
- Seen once: a wrong value when the PC read the exposure register while the Kinect wrote it every picture. The pictures were right.

### 9.4 Corrections to earlier sections

- **11 of v3's 69 words do nothing** in normal use: `w0x3F11..0x3F76` (queue depth, ring stride and wrap, submit lengths) belong to the test picture generator. Harmless.
  The effective changes are the bulk pipes, the fast path, the kick at the end of the interrupt, the packet sizes and the USB buffers.
- Commands live in an overlay: code address `0xCF54` is used by three blocks at file positions `0xCF54`, `0xE1DA`, `0xE6D6` (+ `0x098C`). Commands are in the third. Relative calls
  (`0x1xxx`) count in steps of two words.

### 9.5 The sensor's limits

| | Limit | Why |
|---|---|---|
| Full depth picture | **55.6 per second**; reached: 55-57 | 992 lines of 18.14 us at 84 MHz. Above that, the image gets too noisy |
| 200 / 132 depth rows | 127 / 186 per second; reached: 123 / 173 | the same arithmetic |
| Age of a depth picture on arrival | 26 ms long exposure, 18 ms short, 7.5 ms with 200 rows | half the read-out plus half the exposure. Firmware cannot change it |
| Streams | All depth and color leave through a 8 KB buffer that only USB can empty | So firmware cannot skip pictures, and a slow color clock helps several Kinects by spreading traffic out |
| Larger USB buffers | no gain | one 3072-byte packet is under way at a time, 4096 fit already |
| Better compression | not in this chip | fixed hardware; the processor is far too slow for 10 MB/s |

So for a single Kinect the earlier versions have reached the hardware's limits. What firmware can still add is exact timing, and that is what v5 does.
