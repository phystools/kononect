# Kinect v2 (Kinect for Xbox One) sensor: firmware research

Written 2026-12-31, rewritten the same night after taking Microsoft's own packages apart, prototype image added 2027-01-01
(section 9). Covers the **sensor** only; the Xbox console was not looked at. No sensor was opened, commanded or flashed, and
nothing below was tested on hardware.

How claims are marked:

- **[A]** read in the firmware or host program by static analysis here. Strong for what the code does, **untested on a sensor**.
- **[V]** verified in another primary source (source code, Microsoft page, paper), or measured here.
- **[R]** reported by one person, a teardown, press, an abstract or a search excerpt.
- **[C]** calculated here. **[G]** guess or inference.

Numbers such as [S3] refer to the source table in section 11.

## 0. Added after the analysis

- **Microsoft's own library contains a sync control loop.** `NuiSensorLib.lib` has a function named `NuiSensorInternal_ExecuteVSyncStateMachine`, next to
  `NuiSensor_SetDesiredVSyncPhaseOffset` and `NuiSensor_GetActualVSyncPhaseOffset` [V, symbol names only; not disassembled]. That supports route 1.
- `kononect/kinect_v2.py` decodes raw pictures to depth and builds the bytes of command 0x46. Simulated only, sends nothing. See `TRACKING_WORKLOG.md`.
- libfreenect2's source and the library are in `kinect_re/v2_sources/`.

## 1. Summary and recommendation

**Custom firmware looks possible in principle, and some of what you want may need none.** Three routes, best first:

1. **Stock firmware, commands nobody uses (most promising).** The firmware accepts an open command that shifts the depth
   frame, shifts the color frame and trims the frame period in steps of about 1 us [A]. That is enough, on paper, to lock
   several v2 sensors together or stagger them, steered from the PC. Another open command selects hidden depth modes,
   including a single-exposure mode [A]. Neither needs flashing.
2. **Microsoft's built-in development mode.** The firmware has a stored lock state. On an unlocked unit it accepts unsigned
   firmware, and also lets the PC load a **new depth capture plan into memory without flashing**: frequencies, exposures,
   timing [A]. It can also read and write the flash chip over USB, so a **full backup without opening the sensor** [A].
   Unlocking is refused unless an input on the board has the right level [A]. Whether retail units allow it is unknown. Two
   read-only queries answer that.
3. **Writing the flash chip directly.** The signature is checked only when a file arrives over USB. The start-up code we can
   see checks a plain CRC32, and the updater does not store the signature at all [A]. So nothing visible would reject
   changed contents written with a chip programmer. The unknown is whether the chip's built-in ROM checks the first loader.

**A prototype image now exists** (section 9): fewer exposures at almost the same depth noise, and a depth stream cut by up to two
thirds. A second image adds USB settings meant to let 2 to 4 sensors share one controller. It is unsigned, untested, and stays at 30 pictures per second, because the light-on time could not be established.

What this changes: the first version of this document said signing probably blocks custom firmware. The analysis shows a
check at upload, and no signature check at start-up in any code we have.

Still true:

- The PC computes depth from raw pictures, so replacing the **depth algorithm** needs no firmware.
- There is **no v2 sensor on this PC** and Windows has no record of one [V].
- v2 runs at 30 depth pictures per second; our patched 360 reaches about 55.
- Better depth gives joints less than it gives surfaces (`TRACKING_WORKLOG.md`).
- **Eye safety depends partly on firmware** [A]. See section 7.

**License, plainly.** Both the SDK 2.0 agreement [S13] and the license inside the Runtime 2.0 installer [A] forbid reverse
engineering except where the law allows it. The SDK agreement also forbids using sensor features its software does not expose
[V]. An earlier draft repeated a forum claim that the Runtime has no such terms; that is wrong. You asked for this analysis.
Some countries allow it for interoperability; this is not legal advice. Microsoft's files stay in
`kinect_re/v2_firmware/` and must never be committed or shared.

## 2. Hardware

| Part | What is known | Mark |
|---|---|---|
| Main chip | Microsoft **X871141-001**, probably made by STMicroelectronics. Firmware name "Sela" | [R, S2]; name [V, S15] |
| Processor | ARM Cortex-R type: memory protection unit, no Thumb code seen | [A] |
| **Power controller** | A separate small **STM8** microcontroller ("PMC") with its own firmware | name [V, S15]; STM8 [C] from its start-up table |
| Depth sensor | 512 x 424, up to 130 MHz modulation [R, S4]. Firmware names: "Hugo", revisions B1 and C0 | [A] |
| Infrared light | Three emitters; driver "likely" Intersil ISL58302 [R, S2]. Peak 850 nm [R, S5] | |
| Flash | Macronix MX25L25635F, 32 MB, serial, 2.7 to 3.6 V, SOP-16 or WSON-8 | [R, S1], one person |
| Memory | 128 MB DDR3 | [R, S2] |
| USB | `045E:02C4` = "Petra", `045E:02D8` = "Metra" in Microsoft's driver file. `02D9` is the adapter hub | [V]; hub [R] |

## 3. Firmware files

### 3.1 What was analyzed

| Package | SHA-256 (start) | Microsoft signature | Firmware inside |
|---|---|---|---|
| `KinectRuntime-v2.0_1409-Setup.exe` | `a01eca1ec27f7cf4` | valid | **4.0.3911.0** |
| `KinectRuntime-v2.2_1905.zip` | `79b91e83a0734cd0` | zip has none; programs and driver catalog inside are valid | **4.0.3916.0** |

Both came from download.microsoft.com and were unpacked without running anything. The firmware is a resource inside
`KinectService.exe`, as reported in 2015 [S1]. Sensors with 4.0.3917.0 exist [R, S1, S11]; no PC package with it was found.

### 3.2 The seven files

IDs and names are Microsoft's own, from a header it published [V, S15]. Sizes are for 4.0.3916.0, with the signature block.

| ID | Name | Loads at | Bytes | Role | In a normal update |
|---|---|---|---|---|---|
| 0 | SELA_1BL | 0xFFFF0000 (start address) | 15,592 | First loader; marked critical | skipped |
| 1, 2 | SELA_2BL_0, _1 | 0x20400000 | 114,596 each | Second loader, two copies with the same content | yes |
| 3 | SELA_APP | 0x20010000 | 827,336 | Main program | yes |
| 4 | PMC_BL | power controller | 588 | Its loader; marked critical | skipped |
| 5, 6 | PMC_APP_0, _1 | power controller | 4,300 each | Its program, two copies | yes |

So the "unknown 256-byte file 4" and the "3,968-byte files 5 and 6" are **power controller code**, not settings.
All files differ between the two versions. Nothing is encrypted [A].

### 3.3 Signature

Each file starts with a 268-byte `Sign` block: marker, length, key number, 256-byte signature. It is **RSA-2048, PSS, SHA-256**.
All 14 signatures were checked here against the public key inside the firmware, and all are valid [V]. The firmware holds two
public keys; only key 0 counts on a locked unit [A]. Both versions carry the same keys.

### 3.4 Who checks what

| Moment | Check | Mark |
|---|---|---|
| PC service | Version, size, and "critical" files kept separate. **No signature check** | [A] |
| Upload over USB | Header CRC, file type, board compatibility fields, body CRC, then the RSA signature | [A] |
| Same, unlocked unit or early engineering board | Signature result is ignored | [A] |
| Writing to flash | The signature block is dropped, **not stored** | [A] |
| Power-on, first loader | CRC32 of the second loader; if bad, tries the second copy | [A] |
| Power-on, second loader | CRC32 of the main program | [A] |
| Power-on, before the first loader | **Unknown**: fixed ROM or hardware. Not in any file | - |

The ROM cannot re-check Microsoft's signature on an updated first loader from what the updater writes, because the updater does not
write it [G from the above]. It could still use something else, such as a fixed hash. Custom firmware would not need to touch the first loader.

### 3.5 Recovery

- **Main program damaged:** the second loader carries on by itself, with USB and the update commands working [A]. Microsoft's own
  service could then send the stock file again. That is a real recovery path.
- **One second loader damaged:** the other copy is used [A].
- **First loader damaged:** no recovery seen in the code. Only rewriting the flash chip from that unit's own backup remains.
- **Built-in protection:** the flash write commands refuse to touch the first loader, and refuse one second-loader copy unless the other
  is intact [A]. They do not check what is written into the main program area as far as was read.
- **Power controller damaged:** it also has two program copies, but its behavior was not analyzed.

No person was found who has tried any of this.

## 4. USB commands

About 70 commands exist in the main program [A]; libfreenect2 knows about 14. Open = works on a locked unit.

### 4.1 Reading

| Code | Meaning | Access |
|---|---|---|
| 0x02 / 0x03 / 0x14 | Versions / application information / hardware information | open, read only |
| 0x05 | State of an update | open, read only |
| **0x16** | **Read a numbered parameter** | open, read only |
| 0x22 | Serial number, P0 tables, lens data | open, read only |
| 0x26 | Internal measurements (temperatures, laser data) | open, read only |
| 0x47 | Current frame timing (four numbers) | open, read only |
| 0x3A | One depth status value | open, read only |
| 0x35 | Flash chip information | open, read only |
| **0x3B** | **Read the flash chip** by address and length, up to 2 MB at a time | open, but a locked unit only returns one 64 KB area; **unlocked: the whole chip** |
| 0x06, 0x07, 0x08, 0x2D, 0x0F, 0x30, 0x32, 0x34 | Memory, board inputs, depth sensor registers, internal buses. Exact split not fully worked out | **locked** |

A locked unit does not return its firmware: the 64 KB area lies outside all the program areas. Its contents are unknown.
Some open commands were not decoded (0x13, 0x28, 0x29 and others). **Do not send undecoded commands.**

### 4.2 Changing things

| Code | Meaning | Access | Value to us |
|---|---|---|---|
| **0x46** | **Frame timing**: depth offset, color offset, period trim | **open** | Synchronization, see 5.1 |
| 0x48 | Resets timing and switches between 30 Hz and a half-rate color mode | open | Color in low light |
| **0x39** | **Hidden depth modes** 0 to 6 | **open** | See 5.2 |
| 0x09 / 0x0A | Start / stop the depth sensor | open | Coarse on/off of the light |
| 0x17 | Set a parameter; most need an unlocked unit | mixed | |
| 0x0C | **Load a new capture plan into memory** | **locked** | The biggest prize, see 5.3 |
| 0x10, 0x2E, 0x31, 0x33 | Write depth sensor registers, board outputs, internal buses | **locked** | Includes safety parts |
| 0x04 | Firmware upload | open, signature checked | Never send by accident |
| 0x3C, 0x3D | Write / erase flash | the same 64 KB area when locked, more when unlocked | **Never send.** A wrong write is permanent |

Two further commands store the lock state. Their numbers and values are left out here on purpose; they are in the local
listings. Unlocking is refused when a certain board input has the wrong level [A].

Useful read-only parameters for 0x16: `0x000D0001` to `3` = the three frequencies; `0x00010004` = stored lock word;
`0x00010005` = whether this board allows unlocking; `0x00020000` up = counters. Boot count, watchdog count and hours are
confirmed by Microsoft's header [V, S15].

## 5. What low-level access offers

### 5.1 Synchronizing several v2 sensors, stock firmware

The firmware runs a hardware timing generator at 245.76 MHz. It sends separate start pulses to the depth and color sensors,
and the depth sensor is set to follow them: its setting is literally named `B_FSYNC_SLAVE` [A]. Which pulse goes to depth is
inferred from how half-rate color mode works [G].

Command 0x46 takes four numbers in units of 1/960 ms:

| Number | Effect | Range |
|---|---|---|
| 1 | Offset of the depth start pulse | 0 to 33,000 (one frame is 32,000) |
| 2 | Offset of the color start pulse | same; libfreenect2's sample value 14,400 = 15 ms |
| 3 | Lengthens the period | 0 to 350; sample value 55 gives 33.39 ms |
| 4 | No use found | - |

- One step of number 3 changes the period by **1.04 us, or 31 parts per million** [C]. That is fine enough to cancel the drift
  between two crystals. Running at a middle value leaves room to speed up and slow down.
- Microsoft's library has matching functions for a desired and an actual phase offset [V, S15], so steering the camera's phase
  was clearly intended.
- This is the same kind of control loop we already run on the 360 Kinects.
- **Open question:** can two sensors be staggered so that their lights never overlap? That needs the light-on time within the
  33 ms, which is not known. If all ten exposures fill most of the frame, staggering reduces interference but cannot remove it.

**Laser gating** on stock firmware is only start/stop of the whole depth stream (0x0A, 0x09) [A]. Its speed is unknown and one old
forum post warns of warm-up. No open "light off but keep streaming" command was found.

**Wireless optical sync.** The v2's infrared pictures could show another device's flash, as with our 360 method. Then 0x46
closes the loop. Two limits: the v2 exposes the whole picture at once rather than row by row, so timing precision comes only from
the ten raw pictures [G], and 850 nm filtering may hide our 830 nm lasers. Whether a 360 can see v2 light is also untested.

### 5.2 Hidden depth modes, stock firmware

The stock plan is called `F3P3S3G1+CM` or `F3P3S2G1+CM`, depending on sensor revision [A]: 3 frequencies, 3 phases, 3 or 2 exposures ("shutters")
per picture, 1 gain, plus a **common mode** picture. That explains the tenth raw picture that papers call unexplained [S16]: it is an
ordinary infrared image, exposed for about 0.5 ms.

| 0x39 mode | Setting |
|---|---|
| 0 | Normal |
| 1 | Test pattern |
| 2, 4 | Single exposure, other gains |
| 3, 5 | Single exposure, with a changed common mode picture |
| 6 | Column calibration |

Single exposure should cut motion blur, at the price of noise and range [G]. It does not raise the 30 Hz rate. Stock depth code
expects normal mode, so our own depth kernels would have to handle it.

### 5.3 With an unlocked or modified unit

The capture plan is a table of register numbers and values that the main program loads into the depth sensor at start [A]. So
most gains need a **new table, not new code**:

| Goal | Change | Notes |
|---|---|---|
| Different frequencies | Modulation settings in the table | Stock 80, 16, 120 MHz. The published paper used 52 to 72 MHz [V, S12]. Needs new P0 calibration |
| Sensors that ignore each other | A different frequency set per sensor | Often better than time slots |
| More than 30 per second | Fewer pictures per frame (two frequencies), shorter exposures, timing generator at a shorter period | USB allows about 89 per second with 10 pictures and 148 with 6 [C]. Light-on and read-out time are the unknowns (section 9.3) |
| Light gating per frame | Table variant without light, or code that skips pulses | Gives true time sharing |
| Exact timestamps | Already present per raw picture [V, S15] | Needs no change |
| Optical or wired sync | Code that adjusts the timing generator from a detected flash or a board input | Needs code, not just a table |
| Depth computed in the sensor | - | Not worthwhile: raw data gives us more |

### 5.4 Host side, no firmware at all

- **Better phase unwrapping** (Järemo Lawin et al. 2016): about 52 % more valid pixels at full range, smaller gain under 8 m; about 200
  per second on a GTX 760 with a 3x3 window [V, S17].
- **Three depth readings per picture**, one per frequency, up to about 90 updates per second [G].
- **Motion correction** between raw pictures. In simulation a network cut median error from 25.7 to 10.2 mm [V, S18].
- **Multipath correction**: 29 mm to about 0 median in simulation [V, S18]. Exact separation needs 2K+1 frequencies for K paths [V, S12].
- **Disturbed-pixel check**: the three phase steps should add up to about zero [G].
- **Dark-surface correction**: up to 33 mm error at 1 m [R, S16].

Standard decoding takes 1.4 ms on a GTX 1050 in an open Rust port [R, S11]. No integrated-GPU figure was found.

## 6. Who had modified firmware before

- **Microsoft Research with MIT** [V, S12]: a retail Kinect One "with modified firmware that allows custom modulation
  frequencies", 21 frequencies from 52 to 72 MHz. Three authors were at Microsoft Research Cambridge, so it most likely came from
  inside Microsoft [G]. The paper does not say how it was made or offer it.
- Another paper states that five frequencies needed changed firmware, and avoided that route [V, S17].
- No academic program, released tool, or other group with such access was found. The only official route is to **write to the
  authors**. Chances are low after ten years, but it costs nothing.
- **Open alternatives with real low-level access:** Azure Kinect has documented hardware sync, with 160 us offsets to avoid interference [V, S23].
  Analog Devices sells a time-of-flight kit with an open SDK [R, S24]. Worth comparing before much work goes into the v2.

## 7. Risk and eye safety

- The firmware holds per-emitter settings in groups of three, per-emitter fault flags, and temperature limits [A]. All can only be
  changed on an unlocked unit. So at least **part of the safety lives in firmware**. Whether separate hardware also cuts the light is
  unknown; no laser class for the v2 was found.
- **A new capture plan also changes light output**, because it sets how long and how often the light is on. Unchanged current is
  not enough.
- Rules, like those for our 360 firmware: never change emitter current, fault handling, temperature limits or the power
  controller. Never exceed the stock light-on time per second. Only ever switch the light **off** more often. Measure light output
  against stock before anyone stands in front of a modified unit.
- Calibration (P0 tables, lens data) is per unit. Save it first, through read-only commands.
- Raw flash backups contain the unit's serial number and calibration. Never share them.
- UsbDk and libusbK change USB drivers and can disturb other devices [R, S20]. Do not use this PC while Studio runs.

## 8. Plan

### 8.1 Decision tree, safest first

1. **Read only.** Versions, lock word, "unlock allowed", frequencies, frame timing, calibration.
   - Already unlocked: read the whole flash twice as a backup, then go to 4. No flashing needed.
   - Unlocking allowed: it is a stored change. Decide then.
   - Not allowed: continue with 2; locked features need 5.
2. **Record raw pictures with their timestamps**, and measure the light with a photodiode. Answers light-on time and whether staggering can work.
3. **Open commands that only change running state** (0x46, 0x39). Nothing found here that stores them, so a power cycle should restore stock [A].
4. **Unlocked unit:** load a changed capture plan into memory. A power cycle removes it.
5. **Spare board, chip reader:** read the flash twice and compare. Look for anything the ROM could check. Write the **unchanged** image back and
   confirm it starts.
6. **Gate.** Only if 5 works: the prototype image with no mode switched on, which should behave exactly like stock. If the unit does not start, the ROM or something
   else checks more than we know. Restore and stop.
7. Then a changed capture plan, with the light rules of section 7.

A modified main program now exists for step 7 (section 9). No unlock tool and no signature bypass was made.

### 8.2 Effort and chance of success

These are judgements, not measurements.

| Route | Effort | Chance |
|---|---|---|
| Our own depth from raw data | medium | high |
| Several v2 locked in time through 0x46 | small to medium | good |
| No interference at all through staggering | small once locked | uncertain, depends on light-on time |
| Development mode on a retail unit | small to test | low to medium |
| Modified main program through the flash chip | large: soldering, spare units | medium |
| Prototype image: crop and drop modes | built | high, once the image runs at all |
| Prototype image: skip 16 MHz | built; host decoding still to write | medium |
| More than 30 depth pictures per second | large | low to medium; about 45 at most without more light than stock |

### 8.3 First three steps with a sensor

1. Connect it to libfreenect2 on a PC **without Microsoft's runtime** (which may update the sensor), and run step 1 of the tree.
2. Record one minute of raw data at rest and with motion, plus the photodiode trace.
3. Try frame timing (0x46) on one sensor, then on two, and measure how well they stay aligned.

Microsoft's open-licensed library (MIT) contains ready-made functions for much of this, and its header names them [V, S15].

## 9. Prototype images (built 2027-01-01, never run on a sensor)

> **WARNING: first use of "skip 16 MHz" (flag 1) only with a photodiode on the emitters and NOBODY in front of the sensor.**
> It changes the program inside the depth sensor. If our decoding of that program is wrong, the light is undefined.
> **After every depth start, read command 0x58.** State 15 means depth is off although the start command answered "ok".
> `describe_state()` in the patcher file decodes it. Cropping, dropping and the USB settings do not touch the depth sensor.

`firmware/kinect_v2_patcher.py` turns **your own** stock main program into a modified one. It checks the file's SHA-256 and every word before changing it,
repairs the checksums, and refuses if the result could emit more light. It cannot talk to a device. The repo holds only our own code, addresses, hashes, and
the few single stock words it compares against.

| File | SHA-256 |
|---|---|
| Stock SELA_APP 4.0.3916.0, without signature block | `b594023710706fc2aa25a358f9a0cf80de2cc0a0622e9c742447bf9cb6de073a` |
| `kinect_re/v2_firmware/custom/SELA_APP_4.0.3916.0_kononect1.bin` | `38d57e44c89719319fb1b02d565d3241b78e7c7a82a356e90c427c06a98a6536` |
| same folder, `SELA_APP_4.0.3916.0_kononect1_usb.bin` (option `--extra-settings`, section 9.2) | `a3db1010dca7c2696bffa138b2139bd89238ee1e996e956927c8aa92be599ce5` |

### 9.1 What it does

It starts exactly like stock. Two new commands, 0x57 (set) and 0x58 (read back), switch on:

| Mode | Effect | Gain | Cost |
|---|---|---|---|
| **Skip 16 MHz** (flag 1) | The depth sensor takes 6 instead of 9 depth pictures, plus the common mode picture | One third fewer depth exposures. Depth noise only **0.6 % higher** [C], so about 1.48 times more depth information per exposure, if exposures are equal. Shorter time between first and last picture, so less motion error and lower latency (amount unknown) | Distance repeats every **3.75 m** instead of 18.7 m [C]. The host must choose the right repeat from the last frame, the body model or another camera. Stock libfreenect2 cannot decode it |
| **Drop pictures** (mask) | Chosen raw pictures are taken but not sent | 10 % of the stream each | Dropping the common mode picture costs no depth. Others cost their frequency |
| **Crop rows** (0 to 96, top and bottom) | Outer rows are not sent | Up to 45 % of the stream | Narrower view; remaining rows are unchanged, bit for bit |

Depth stream in MB/s at 29.95 pictures per second [C]:

| Rows kept (vertical view, approx.) | All 10 | Without common mode | Skip 16 MHz | Both |
|---|---|---|---|---|
| 424 (60 degrees) | 89.4 | 80.5 | 62.6 | 53.7 |
| 344 (50 degrees) | 72.6 | 65.3 | 50.8 | 43.5 |
| 304 (45 degrees) | 64.1 | 57.7 | 44.9 | 38.5 |
| 232 (35 degrees) | 49.0 | 44.1 | 34.3 | 29.4 |

All of this is lossless for what is sent. Nothing was found that could compress raw infrared: the data goes from the sensor to USB without passing the processor,
and 90 MB/s is too much to pack in software on the side [G]. The 11-bit packing has no spare bits. A 10-bit or 8-bit format would need hardware we did not find.

### 9.2 Reserved bandwidth: the second image

The modes above lower the bandwidth **used**. What limits the number of sensors per controller is the bandwidth **reserved**: 270 MB/s in stock. The second image
adds three alternate settings to the infrared USB interface. Setting 1 stays exactly as it is.

| USB setting | Burst x multiplier | Reserved | Time per raw picture, all rows | Sensors per 5 Gbit/s controller | Rows |
|---|---|---|---|---|---|
| 1 (stock) | 11 x 3 | 270 MB/s | 1.125 ms | 1 | all |
| **2** | 11 x 2 | 180 MB/s | 1.75 ms | 2 | all |
| **3** | 15 x 1 | 123 MB/s | 2.5 ms | 3 | all |
| **4** | 11 x 1 | 90 MB/s | 3.375 ms, too slow; 2.625 ms with crop 46 | 4 | at most 332 (crop 46 or more) |

Use in MB/s, and what fits [C]:

| Mode | Used, all rows | Used, crop 46 | Settings that fit |
|---|---|---|---|
| All 10 pictures | 89.4 | 70.0 | 2, 3; 4 with crop 46 |
| Without common mode | 80.5 | 63.0 | same |
| Skip 16 MHz | 62.6 | 49.0 | same |
| Skip 16 MHz, without common mode | 53.7 | 42.0 | same |

- **Dropping or skipping pictures does not allow a smaller setting**, because each remaining picture still has to leave before the next one arrives. Only cropping does.
- **Assumption about the bus:** sources disagree whether periodic traffic may use 80 % or 90 % of a SuperSpeed controller [R, forum answers; the specification was not read].
  The sensor counts are the same for both: 46 or 52 packets per interval, at 1,068 bytes per packet [C]. Real controllers may stop earlier.
- **Assumption about the sensor:** the ten pictures are spread evenly over the frame, 3.34 ms apart, with 20 % to spare [G]. If they come in a tighter bunch, the slow settings will
  overwrite a picture before it is sent. The timestamps of one recording decide this; until then prefer setting 2.
- Color needs about 27 MB/s per sensor on top, from what is not reserved. Four sensors with color on one controller would use about 390 MB/s, close to the practical limit [G].

**How the sensor uses these values** [A, and run in emulation]: selecting a setting calls a stock routine that reads the endpoint and companion descriptors. The burst goes into
the controller's "configure endpoint" command (code 0x401, bits 22 to 25). The bytes per interval cap each block when a picture is queued. The controller matches a Synopsys DWC3 [G, from its command
codes and register layout]. So no second table had to change. The firmware looks endpoints up by setting number and only knows 0 and 1, so two small patches treat 2 to 4 as 1 for that lookup.

**Stock hosts should keep working, without any saving:** Microsoft's driver selects setting 1 by number [A], and so does libfreenect2 [V, source]. VID, PID and all other descriptors are unchanged.
A host gains only if it selects setting 2, 3 or 4 and uses that packet size. Ours does not do that yet.

### 9.3 Timing and frame rate

**Light-on time was not established.** The main processor never times it. It lives in a small program that runs inside the depth sensor, in an instruction set
nobody has documented. What was worked out:

- The capture plan is that program plus a table of ten picture records and up to 41 waveform records [A]. Jumps, calls, returns and waveform starts could be
  identified: all 501 jump and call targets in the four plans land on instruction starts [V]. Delay units and waits for hardware could not.
- Every depth picture uses the same exposure routine, or for 16 MHz on newer sensors a near copy that looks slightly longer [A].
- The timing generator's clock is confirmed: its third channel counts exactly 245,760 steps per millisecond [C].

Limits on frame rate:

| Limit | 10 pictures | 7 (skip 16 MHz) | 6 |
|---|---|---|---|
| USB setting 1, 9 intervals per picture [C, emulated] | 89 per second | 127 | 148 |
| USB setting 2 / 3 [C] | 57 / 40 | 82 / 57 | 95 / 67 |
| Internal link, 8 Gbit/s [R, S4] | 0.3 ms per picture, no limit | | |
| Same light per second as stock, **if** all nine exposures are equal [C] | 30 | 45 | 45 |
| Exposure plus sensor read-out | **unknown** | | |

(An earlier version gave 67 to 121 per second for USB. The stock code packs the parts of a picture more tightly than assumed.)

So 45 per second with six depth pictures is the most that could be argued under "never more light than stock", and it needs two unproven things: equal exposures, and a
frame that fits in 22.2 ms. **The image therefore keeps 30 per second.** A photodiode on one sensor would settle both.

Worth knowing: three pictures make one depth reading, so the host can already produce up to 90 readings per second from stock data (section 5.4).

### 9.4 Color

No patch needed [A]: parameter `0x000F0000` accepts 15 or 30 and starts at 15, which fits the known drop to 15 pictures per second in low light [G]. `0x000F0008` accepts 0, 15 or 30
and looks like a fixed rate [G]. Both are open. Color can also simply not be started. JPEG quality control was not found.

### 9.5 Several cameras together

- Commands 0x46, 0x47 and 0x48, start, stop, 0x39 and all timestamps are stock code. In emulation, 0x46 to 0x48 gave identical results in stock and in the new modes.
- The frame period is unchanged, so 0x46 keeps its units and limits. A shorter period would **not** be safe with stock 0x46: it always writes a 33.3 or 66.7 ms period
  and checks offsets against 33,000 units.
- Picture numbers stay 0 to 9 if the sensor reports the record it used; if it counts instead, they become 0 to 6 [unknown]. Each footer states its own size. Timestamps are in
  units of about 0.125 ms [V, S6].
- USB identity is unchanged. The first image changes no descriptor; the second only adds alternate settings 2 to 4.

| Mode | 360 Kinect in the same room | Webcams |
|---|---|---|
| Stock v2 | Emits about 850 nm, modulated; the 360's filter passes light near 830 nm, so some may leak in as even brightness, not as dots [G] | Infrared may show faintly in cameras with weak filters [G] |
| Skip 16 MHz | A third fewer depth exposures, so never worse than stock v2 [C, from fewer exposures] | Same |
| Drop pictures, crop rows | No change in light [C] | No change; frees USB traffic [C] |
| 360's dots seen by v2 | 830 nm is outside the v2's 843 to 859 nm emission band [R, S5]; its filter is unknown. Steady light adds noise, not a distance error [G] | - |

### 9.6 What was proven, and what was not

Proven offline, 25 tests in `tests/test_kinect_v2_patcher.py`, running Microsoft's own routines in a small ARM interpreter:

- Only the listed words differ. Frame generator, emitter settings and all exposure data are byte-identical.
- The stock plan loader writes exactly the same registers from both images, for all four plans.
- Until a mode is set, depth start and streaming behave exactly like stock. Switching back restores the plan.
- The skip changes one word of the sensor's program, only while it is stopped, and reads it back. The stock loader uses the same read-back.
- An unknown plan is left alone (state 14). If the write cannot be confirmed, the depth sensor stays off (state 15). Stock code then still answers "ok", so the host must read 0x58.
- The second loader's own routines accept both new headers and the checksum method.
- Second image: the firmware's own routines produce the stock USB configuration plus exactly three settings (66 bytes more). If memory runs out while adding them, stock settings remain.
- Second image: for each setting, the configure command and the blocks per interval match the descriptor, and all bytes of a picture are sent once. After trying 2 to 4, setting 1 is
  programmed exactly like stock.

Only argued:

- That the depth sensor's program really jumps as decoded. If not, its behavior is **undefined**, and that includes the light.
- That 120 MHz settles in time when it follows 80 MHz directly. The switch code is the same as in stock, but it normally follows 16 MHz.
- That Windows and Linux accept the extra settings, that the controller hardware has enough buffer for them, and that raw pictures are spaced widely enough.
- That a retail unit uses one of the four known plans, and that the new code runs on the real processor (memory rights and caches were read, not tested).

**First use of flag 1: nobody in front of the sensor, and a photodiode showing that the light is neither longer nor stronger than stock.**

### 9.7 Installing and recovery

The image has **no signature**. A locked sensor refuses it over USB. Two ways exist, and both wait for your decision:

1. **Chip programmer:** replace only the main program area (flash address 0x80000) in a copy of **that unit's own** full backup. Read the chip twice first, and prove that the
   unchanged backup starts.
2. **A unit that already is in development mode.** No unlocking tool was made.

If the main program does not start, the second loader still offers USB updates [A]; otherwise write the backup back. Connecting the sensor to a PC with Microsoft's runtime may leave the image alone or replace it:
it carries the stock version number.

## 10. Fit with Kononect

- **USB:** raw infrared is 89.6 MB/s and color roughly 27 MB/s, but the sensor reserves 270 MB/s [C]. Plan one USB 3 controller per v2 with stock firmware or the first image; section 9.2 shows what the second image may allow. Intel and NEC/Renesas
  work; reports on ASMedia disagree [S7, S20].
- `sources.py`: new `Kinect2Node(CameraNode)`. `CallbackCameraNode.push` cannot pass `depth_intrinsics` and leaves `flip_depth_x=True`. `discover_all_cameras` knows only
  the 360 Kinects.
- `types.py`: `CameraObservation` fits as it is. Use `depth_is_kinect_ir=False`, since that flag means the 360's lens and baseline.
- Lens distortion must be removed, and color aligned to depth, inside the new node.
- `chrono_gpu_depth.py` **must be skipped**: it works in the 360's 1/8-pixel steps.
- `body_surface.py` rejects anything but 480x640 depth from a 360 Kinect.
- `chrono_gpu_gaussian_splat.py` resizes depth to 640x480; `cloud_fusion.py` assumes a 1.2 cm depth step in one check.
- `kinect_sync.py`: a v2 backend would use 0x46 instead of laser slots.

| | 360 Kinect (ours) | Kinect v2 |
|---|---|---|
| Depth noise at 1 / 2 / 3 / 4 m | about 2 / 8 / 18 / 32 mm [C] | 0.4 to 14 mm across the tested range [R, S16] |
| Constant error | grows to about 40 mm | about -18 mm, nearly constant [R, S21] |
| Two sensors overlapping | 2.4 to 5.5 times more holes on the body (our test) | 25 % of pictures disturbed, up to 19 mm [R, S16] |
| Sunlight / dark room | fails / works | partly works / works |
| Weak points | holes, coarse steps | shallow angles, dark clothing, edges, motion |

One study found the v1 more repeatable than the v2 [R, S21]. Expect clearly better surfaces and only a few millimetres on visible joints [G].
Four v2 sensors with Microsoft's skeleton still averaged 87 mm joint error [R, S22].

## 11. Sources

| # | Source |
|---|---|
| S1 | github.com/OpenKinect/libfreenect2/issues/460 |
| S2 | ifixit.com/Teardown/Xbox+One+Kinect+Teardown/19725 |
| S3 | semiaccurate.com, 2013-10-15 and 2013-10-16 |
| S4 | Bamji et al., IEEE JSSC 2015, doi 10.1109/JSSC.2014.2364270 (abstract) |
| S5 | Naeemabadi et al., PLOS ONE 2018, 10.1371/journal.pone.0204052 |
| S6 | libfreenect2 source, master |
| S7 | libfreenect2 README |
| S8, S9, S10 | microsoft.com/en-us/download/details.aspx, id 44559 / 100067 / 44561 |
| S11 | github.com/james19hadley/openkinect-rs |
| S12 | Feigin, Bhandari et al., "Resolving Multipath Interference in Kinect", Microsoft Research PDF `chr_mpi_cvpr_15.pdf` |
| S13 | Kinect SDK 2.0 EULA, section 3 |
| S14 | github.com/yoshimoto/gspca-kinect2 |
| S15 | github.com/microsoft/MixedRealityCompanionKit, `KinectIPD/NuiSensor/NuiSensorLib.h`; repository license MIT |
| S16 | Sarbolandi, Lefloch, Kolb, arXiv 1505.05459 |
| S17 | Järemo Lawin, Forssén, Ovrén, arXiv 1608.05209 |
| S18 | Guo et al., arXiv 1807.10376 |
| S19 | Stühmer et al., ICCV 2015, tracking at 300 Hz on raw v2 data (excerpt) |
| S20 | docs.ipisoft.com, "Multiple Kinects v2 on a Single PC" |
| S21 | Wasenmüller and Stricker 2016 (excerpt) |
| S22 | arXiv 2212.14771 |
| S23 | learn.microsoft.com/azure/kinect-dk/multi-camera-sync (excerpt) |
| S24 | analog.com EVAL-ADTF3175, github.com/analogdevicesinc/ToF (excerpt) |

Web pages were mostly read through a summarizing tool, so check values before coding. A few pages refused automated reading and were left alone.
One paper says "below 50 MHz" for the v2 [S18]; the firmware's own values (80, 16, 120) settle that.

**Local analysis files** in `../kinect_re/v2_firmware/`: `dl_*` (downloads), `x_*` (unpacked), `fw_2.0` and `fw_2.2` (the seven files),
`scripts` (own tools), `work` (listings, about 212,000 lines for the main program). Only parts of it were read, so absence of a feature here is not proof.

**Not worked out:** the chip's ROM, the power controller program, light-on time (section 9.3), which board input gates unlocking in practice, several commands, and the full
update loop of the PC service.

## 12. Decisions and approvals needed

1. **Sensor:** is there a v2 with the Windows adapter, or should one be bought? Route 3 needs a second, spare unit.
2. **libfreenect2 source**, github.com/OpenKinect/libfreenect2 (Apache 2.0 or GPL 2, size not checked): reference for raw capture.
3. **`NuiSensorLib.lib`**, from Microsoft's archived MixedRealityCompanionKit repository (MIT, size not checked): shows how the unused commands are called, without
   the license problem of the SDK.
4. **Capstone** for Python, from PyPI (BSD license, size not checked): optional, a better disassembler for going deeper.
5. **UsbDk**, Daynix GitHub releases (size not checked), and which PC gets it. Only once a sensor is here.
6. **Later, each needs its own yes:** sending 0x46 or 0x39, changing the lock state, opening a unit, writing any flash, and
   switching on flag 1 of the prototype image for the first time (with a photodiode, nobody in front).
7. **Smaller USB reservation** (section 9.2): built as the second image. To use it, our host code must select settings 2 to 4. Which one is safe depends on
   one recording of picture timestamps.
8. Optional: a mail from you to the authors of [S12].
