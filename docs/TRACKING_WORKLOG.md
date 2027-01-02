# Tracking worklog

What was changed in multi-camera tracking, splats and calibration, why, what was measured, and what did not work.
Written for later review by people and by other agents. Newest section first. Add to it when you change this area.

**How to read the numbers**

- *Clip*: `kononect_clip_20261231_161834` (98 s, 2,107 frames, two Kinect 1473 facing each other plus two PS3 Eyes). Real, no ground truth.
- *Left-out camera*: track without one Kinect, then compare with the 3D joints that Kinect measured. The best check of
  accuracy on real footage. Its reference has errors of its own (several cm), so it does not reach zero.
- *Simulation*: `scripts/bench_multikonnect_occlusion.py`, exact truth, rendered mannequin, real detector.
- *Jump*: a joint that moves more than 15 cm between two frames.

## 2027-01-02: Kinect "already in use" on Linux

**Report:** on Linux the Kinect showed up twice, as a Kinect and as a webcam. The webcam worked, the Kinect failed. After an update the
webcam was gone, the error was not.

**Cause:** Linux binds a webcam driver of its own (`gspca_kinect`, for the PS3 Eye `gspca_ov534`) as soon as the camera is plugged in, and
Kononect never asked for the camera back. `libusb_claim_interface` then fails with BUSY. Since v4.2.0 webcams that Linux calls built in
are hidden, which probably hid the second entry without touching the cause.

**Checked:** virtual Kinect and PS3 Eye (usbip) in Ubuntu 24.04, held by another kernel driver (`usbserial`; that kernel has no
`gspca_kinect`). A plain claim: "Device or resource busy". A claim that makes the driver let go: works, for both.

**Changed**

- `bench_stream.claim_interface` lets libusb detach the kernel driver, and give the camera back when Kononect closes it. Linux only. Used
  for Kinect and PS3 Eye; the firmware tools do the same through `claim_camera`.
- Kinect and PS3 Eye are no longer offered as webcams on Linux, going by their USB numbers. Before, looking for webcams opened them.
- A PS3 Eye that libusb may not open falls back to its own `/dev/videoN`. Before, it took the N-th webcam of the system, whatever that was.
- The permission rule for Linux covers all parts of the Kinect and the PS3 Eye; `install.sh` shows it if it is missing.

**Kononect's own code on those virtual cameras, with libusb 1.0.30**

| | v4.3.0 | v4.3.1 |
|---|---|---|
| Kinect | `KINECT_BUSY` | opens, answers, goes back to the kernel driver; twice in a row |
| PS3 Eye | busy (-6) | opens, goes back to the kernel driver |

**Not tested:** a real Kinect on Linux, so neither its picture stream nor `gspca_kinect` itself.

## 2027-01-02, night: covered joints, small freezes, and a camera too many (for v4.3)

### Joints covered by the person's own body

With one Kinect, the sideways position of a covered elbow was usable (6-13 cm off), its distance was not (20-30 cm). Measured on the dance, where the other cameras see the joint (7,968 detections): networks also place
covered joints, with medium confidence, and the depth read there belongs to the chest or the other arm.

| Depth at the detection is that of something in front | Confidence 0.45-0.6 | 0.6-0.7 | 0.7-0.8 | over 0.8 | How far in front |
|---|---|---|---|---|---|
| Shoulder | 80 % | 64 % | 39 % | 9 % | 17 +- 5 cm |
| Elbow | 85 % | 78 % | 68 % | 7 % | 32 +- 9 cm |
| Wrist | 63 % | 43 % | 28 % | 6 % | 37 +- 10 cm |

The body model took every reading for right with 85 %. Now the chance follows from joint and confidence (`_CLEAR_A`, `_CLEAR_B`), and the other possibility is a joint at its typical distance behind the reading (`_COVER`).

| 3D error, mean / median in cm | Kinect 0 only | Kinect 1 only | Kinect 1 + Eye 1 | Both Kinects |
|---|---|---|---|---|
| Medium confidence, before | 16.3 / 9.4 | 14.9 / 10.2 | 11.8 / 7.0 | 6.9 / 4.0 |
| after | 14.2 / 7.6 | 12.4 / 8.6 | 10.6 / 6.4 | 6.7 / 4.0 |
| Hidden, before | 28.3 / 27.6 | 29.0 / 23.4 | 31.5 / 29.9 | too few |
| after | 26.3 / 24.9 | 27.4 / 20.4 | 31.0 / 25.9 | too few |
| Visible, before | 6.2 / 4.0 | 6.1 / 4.6 | 3.7 / 2.7 | 3.1 / 2.4 |
| after | 5.9 / 3.9 | 5.9 / 4.5 | 3.5 / 2.6 | 3.3 / 2.4 |

The constants were measured on the same dance, so a second recording should confirm them. The reference is the old model with all cameras where two cameras confirm it. Scored only
in the pictures of the other cameras, hidden joints come out worse with Kinect 1 (24.3 -> 25.6 cm) and Kinect 1 + Eye 1 (24.1 -> 26.7), from about 20 to 26 s, when the whole body is misplaced.
At the desk, seen from the side: the far shoulder no longer lies on the near one (26 -> 31 cm apart). A hand at the face that no camera shows clearly still hangs down.

Dropped: "a hidden joint cannot be where a depth camera looks past it", pushing it to the nearest place where it could hide. 9-28 % of the hidden joints were in such places, but with Kinect 1 the error rose from 24.3 to 29.4 cm.

### Desk

Two recordings of somebody bent forward and turned away, replayed from nothing: tracked from the first picture, and after 0.4 s. So that posture starts now; dark clothes in front of a dark closet were not tried again.

### Small freezes

Seen by the user, and right: measuring the room held up the poses. A probe in the running program showed two causes.

| | Before | Now |
|---|---|---|
| Floor measured for the alignment of the cameras: 2 x 8-17 ms inside a step, every 1.1 s, forever | steps of 50-70 ms at that beat | on a thread of its own, and each look that agrees with the earlier ones doubles the wait, up to half a minute |
| Python looking through 170,000-360,000 objects for garbage | 120-200 ms, every 14 s while recording | what is loaded and stays is exempt (`gc.freeze`) |
| Camera poses solved again | every 20 s, forever | the wait doubles up to 5 min while nothing improves; a bumped camera resets it |

Live without recording, 40 s: 64 measured poses per second, longest pause 66 ms, none over 80.

### A camera more or less

A forgotten third PS3 Eye facing the carpet changed the names of the others, and Studio threw away the alignment of all cameras because one was unknown. The saved alignment now remembers the USB socket of each camera
(`usb_ports`, `RigCalibration.for_cameras`). Known cameras keep their places, a new one finds its own while somebody moves, and one that was never placed is not saved. A picture without light says so in Studio.

### USB, live

Studio ran 27 minutes with both Kinects, three PS3 Eyes and its longer exposure: no dropout, no restart command, clean disconnect.

New tests: `test_covered_joints.py`, `test_quiet_realignment.py`, `test_camera_ports.py`.

## 2027-01-02, later: Kinects that drop out, a blue screen, and the installer (for v4.3)

### "KINECT_PROTOCOL_DESYNC"

Live, both Kinects stopped at the same moment, and connecting them again failed. Three causes, one after the other:

1. After a short stall at least twelve depth pictures were missing. `_keep_in_step` then fitted a line through a single picture (0/0), and the exception ended the USB thread of each Kinect.
   `picture_pace.rhythm` now says nothing when fewer than six pictures are left. What caused the stall is not known.
2. The thread ended without taking back its USB transfers. Now it always does, and the memory of transfers that do not come back is kept.
3. An answer that nobody had read was still waiting in the Kinect. While that is so, the chip ignores the next command (seen on the real one). `send_cmd` now skips old answers and sends its command again.

New: each Kinect has a watcher. A connection that has delivered pictures and then none for 2 s is opened again, and the tracker and Studio only see a pause. If it does not hold, the pauses between tries grow up to
30 s. The Kinect is recognized by its USB port, because both have the serial number 0 and get a new address after a reset.

**On the real Kinects** only this was tried: USB thread broken off on purpose, back after 2.8 s with full picture rate. Everything written after that is tested with stand-ins only (`tests/test_kinect_repair.py`).

Final code, both replugged and connected the normal way for 20 s (profile `hub3_30hz`): 30.2-30.6 color and 55 depth pictures per second from each, no error, clean disconnect, no transfer left over. Not covered: Studio's
longer exposure, with which depth is kept in step with color, and a dropout on the real ones.

### Never restart a Kinect that streams

A fault test sent the restart command (opcode 0x06) to a streaming Kinect. Windows most likely went down by that: blue screen 0xB8, a driver waiting where it must not. A second one with the same code followed within
five minutes; no command of ours is known from that time. The watcher never sends that command. It is still used in two older places, both without running transfers: when the user connects and the laser reports an error, and when
leaving a mode with reduced resolution. No more fault tests on real hardware without the user's yes.

### The installer (GitHub issue 1)

It saved Studio into `Kononect/tools` and then ran `git clone` into `Kononect`, which git refuses because the folder is not empty. Installer (`SdkFetcher.cs`) and Studio's Install button now set up the repository in the
existing folder, leave foreign files and checkouts of other projects alone, complete an installation that broke off, and fall back to the source archive if git fails. Tested with a local repository, not with a download from GitHub.

Versions are 4.3.0 now; `install.ps1` and `install.sh` still said 4.1.5.

Tests: 468 pass on the 4090, five fail, all known from before. New: `tests/test_kinect_repair.py`, `tests/test_sdk_bootstrap.py`.

## 2027-01-02: a pose at any moment, cheap searching, and the built EXE

### 1000 poses per second and more (`kononect/pose_stream.py`)

Cameras deliver 30 and 60 pictures per second, and a step takes 15 ms on the laptop. What lies between two results is a prediction, whoever makes it. So the tracker no longer only hands
out finished poses: it publishes the movement (place, speed, and what is left of earlier corrections), and every reader computes the pose for the moment that counts for it. One pose costs
13 us in Python, needs no GPU, and no process has to run 1000 times per second for it.

Scored on the recorded dance with the laptop's arrival times and step costs, one pose per millisecond, each compared with the reference at its own moment:

| | Mean error | 1.5-3 m/s | over 3 m/s | Jolts between two poses, 99th percentile |
|---|---|---|---|---|
| Last pose held (as before) | 4.71 cm | 5.70 | 7.46 | 69 mm |
| Movement, correction at once | 4.74 cm | 5.18 | 7.26 | 70 mm |
| Movement, correction within 4 ms | 4.78 cm | 5.38 | 7.22 | 11 mm |
| **Within 8 ms** (built: 6) | 4.85 cm | 5.62 | 7.47 | 6 mm |
| Within 30 ms | 5.24 cm | 7.10 | 9.22 | 2 mm |

These errors are larger than the 3.7 cm of the filter itself because they include the delay. Letting the speed fade (30 or 60 ms) did not help.
Live with four cameras, a second program got 999-1000 poses per second for 7-8 % of one core. Nobody has compared the in-between poses with anything but the recording.

### Cameras that do not see the person no longer search in every step

Measured in the EXE: one Kinect saw the person at the desk, three cameras did not, and each of the three searched its whole picture in every step: 57 ms per step, 16 poses per second.
Now a lost camera looks where the body model says the person is. If that is outside its picture, it looks around every 2 s on another thread, and every 0.1 s if no camera is sure. If nobody
is tracked, one camera is searched per step, those with depth three times as often, each picture once, at most 40 per second.
Live afterwards, with somebody at the same desk: 53 steps per second instead of 16. Replayed on the laptop, such a step takes 9.6 ms (median; 12.0 on average).

| 4090, ms per step (median) | Before | Background search every 0.25 s (suggested in the Amethyst work) | Now |
|---|---|---|---|
| Recording of the desk, 3 of 4 cameras without the person | 34-37 | 6 | 5 |
| Dance, cameras blocked in turn | 15 | 8 | 6 |
| Dance, two cameras blocked, on and off | 26 | 7 | 6 |
| Dance, two cameras blocked for 23 s | 27 | 7 | 9 |

Mean error of the dance with blocked cameras, old / background / now (two or three runs): on and off 5.03-5.07 / 4.94 / 5.08-5.14 cm, one camera 4.03-4.13 / 4.34 / 3.93-4.18, 23 s 5.80 / 5.97 /
5.57-5.74, all cameras seeing 3.73 / - / 3.73-3.78. Runs of one version differ by up to 0.25 cm, so these are ties. A blocked camera has the person back after 65 ms (median) as before, with the
background search after 140-250 ms.

Dropped: not searching while nothing moves in the picture. It overlooked somebody who sat still at the desk for 10 s.
Somebody far away whom the detector recognizes only now and then can take longer to be found in a replay with 16 steps per second (1-3 s instead of 0.15 s). Live there are more steps, and a Kinect is
searched about as often as before.

### Who sits still at a desk was taken for a chair

Live, somebody at the desk was not tracked for 10 s although the detector saw the person in every picture. The rule against empty chairs (`_is_furniture`) refuses to start a body that is
recognized vaguely and lies on surfaces that have not moved for 4 s. It judged by the mean over all joints, and who sits at a desk hides the legs. Now the best six joints decide, averaged
over several pictures:

| Best six joints, chance to be right | Median | Single pictures |
|---|---|---|
| Empty gaming chair, rule switched off | 0.23 | 1 % above 0.60, at most 0.70 |
| Person at the desk, four recordings | 0.6-0.75 | 10 % below 0.58-0.70 |

Limit 0.45 on the average. A limit of 0.65 on single pictures failed live, when the person had the arms stretched forward (0.58-0.64).
Replay with the person sitting still for 5 s before the color pictures begin: never found before (two recordings), within 0.1-0.4 s now (the limit on single pictures 0.07 s, the average 0.35 s). Live in the EXE: tracked 100 % of the time at the desk.
The same rule also watches a body that is already tracked, and there it still judged by all joints: live, the skeleton at the desk came and went every one or two seconds (tracked 49 % of 9 s). Both places
use the best six joints now (limit 0.35, averaged over a second). Replay of those 9 s: tracked without a break once found. A chair that is let in on purpose is dropped after 1.0 s.
Still open: bent forward and turned away from the only Kinect, in dark clothes in front of a dark closet, somebody at the desk is hardly recognized at all (detector above its limit in 4 % of the pictures).
Empty room, 1920 steps: a phantom 0 % of the time in the light (11 % before), 34 % in the dark (39 % before; still open).

### Less processor time

- While the GPU computes, 4 ms per step for the pose and 8 ms for a search, the thread kept asking whether it was done. Now it sleeps until shortly before the expected end (`gpu_nap.py`): 14.0 -> 9.8 ms
  of processor time per step, 56 -> 38 % of a core at 31 steps per second, 28 -> 13 % while searching; the steps take as long as before. The first version learned the duration also from late awakenings: on a
  simulated busy computer it ended up sleeping 726 ms for 8 ms of work. Now only steps without sleep count, one in sixteen, and no sleep is longer than 12 ms.
- Studio's window: OpenCV's helper threads took 1.2 cores for small jobs. With one thread the window takes 2.1-2.2 cores instead of 2.9, drawing 33-36 ms as before.

### Fixed

- After a look at the point cloud, the left heel was moved along with the right ankle, and the right small toe and heel with the wrists.

### The built EXE

Built from 0f2f5bd, run with its own home folder and its own SDK copy: both Kinects, both PS3 Eyes, avatar. 47 poses per second, 16 ms per step, as from source. It closes without leaving processes
or files behind. What it showed:

- **First start:** the installer did not compile the code for several cameras. With a fresh SDK the tracker was ready after 5 min 47 s, the first step took another 32 s, and when the first person came
  into view it stalled for another minute and a half. Now `precompile` tracks a drawn figure with two cameras and loads the networks. The installer's step takes 354 s from nothing (laptop, other
  programs running), and the first start after it 31 s, with nothing left to compile.
- **Older SDK:** the message that it has to be updated came after 289 s. Now it comes at once.
- **Final state**, somebody sitting at the desk, seen by one Kinect: 58 steps per second over 20 s, 12.1 ms per step (median; 95 %: 25 ms), tracked all the time, 1000 poses per second from the stream, and 1.5-1.7 cores for the window
  instead of 3-4.
- The EXE has no Chrono GPU runtime, so depth smoothing and splats are off in its window, as in v4.2.0. The tracker is not affected.

### Still open

- One step takes 10-15 ms on the laptop, so there are about 50 measured poses per second; everything between them is predicted. About 6 ms of a step are the body model and what surrounds it.
- The stream once moved a joint 23 cm within a millisecond, a few seconds after the start. In the 20 s recorded after that, no joint moved more than 5 cm between two steps. Probably the body finding
  its place at the beginning; not proven.
- Phantoms in the dark. A second dance. The user's own impression of the in-between poses.
- Amethyst does not use the stream yet; it has its own prediction.

Tests with the final code on the laptop: 496 pass, three fail, all known (`test_kinect_1414_range_mode` x2, `test_rig_v11_32ch`). On the 4090, right before the last change to `gpu_nap.py`: 451 pass, six fail: the
five known ones and `test_gpu_autotune_dml_static_free_dim_overrides`. That one also fails there with an older copy of the code that passed before; other programs were using nearly all of that GPU's
memory, and the cause is not known. New: `tests/test_pose_stream.py`, `tests/test_lost_camera_search.py`, `tests/test_gpu_nap.py`.

## 2027-01-01, night, last: less delay, no lost pictures

How it was measured: the real Studio with both Kinects, both PS3 Eyes, USB and decoding, but with the contents of the pictures replaced by the recorded dance. 12 s per run, laptop
(RX 6800S) with other programs open, so single numbers vary by 10-20 %. "Before" is one run of commit 217bf31; its time to the screen is from an intermediate version
with the same drawing code. "Now": the last two runs.

**Disturbed runs:** between 18:51 and 20:08 another program used the same Kinects and GPU on and off. "Before" (18:50) and "Now" (20:15, 20:17) lie outside. Inside lie: the 60 ms from
pose to screen before (and so the 125 ms), the 8 ms between two steps, and the tests of priority and thread switching. Repeat those before building on them.

| | Before | Now |
|---|---|---|
| Kinect pictures per second that reach the tracker (30.5 are taken) | 28 | 30 |
| Poses per second | 36 | 46-53 |
| Age of a Kinect picture when a step starts | 47-52 ms | 43-45 ms |
| One step | 18 ms | 15-17 ms |
| From the finished pose to the screen | about 60 ms | 20-22 ms |
| **From exposure to the screen** | **about 125 ms** | **about 80 ms** |

20 ms of it are the Kinect reading out and sending the picture, 5-6 more the depth picture that follows.

### What was changed

1. **Pictures no longer go through the window** (`picture_feed.py`). The window's 16 ms loop collected, flipped and aligned them. Now cameras wake a thread that passes them on at once. A color
   picture waits up to 9 ms for the depth picture of its moment. Depth is aligned by the tracker itself, overlapped with its GPU work, and separately for the display.
2. **A mailbox instead of question and answer** (`picture_mailbox.py`): three buffers per camera in shared memory. The tracker always takes the newest picture. Time between two steps: 8 -> 2 ms.
3. **The pose is for the moment at which it is finished** (`BodyFilter.ahead_s`). Simulated on the dance, error at that moment for joints at 1.5-3 m/s: 5.9 -> 4.9 cm.
4. **Drawing**: once per pose instead of once per picture, camera strips beside the 3D view, bones drawn in one call per color, and the newest pose is fetched right before the avatar is drawn.

### Tried and dropped

| Idea | Result |
|---|---|
| Two pictures per step instead of four (13.7 instead of 18.5 ms) | Poses 1 ms earlier, 8 % of the pictures unused, error the same or worse (simulated) |
| Higher GPU and CPU priority for the tracker | No difference (disturbed run) |
| Shorter thread switching interval in Python | Slower (disturbed run) |

### Worth knowing

- Studio needs an SDK of the same version for its tracker process now; an older one is refused with a message. Not tried in a built EXE.
- Two programs on one Kinect: its picture rate collapses for both.
- Still open: drawing takes 35-40 ms, so the screen shows about half of the poses. A step spends 8 of 15 ms on the processor.

Tests: 440 pass on the 4090, the same five known failures. New: `tests/test_picture_path.py`.

## 2027-01-01, late night: tuned on a real dance, and a webcam that looked at the wall

30 s of the user dancing, recorded inside Studio's tracking process (`multikonnect/input_recorder.py`: every picture once, with its own time).
Two Kinects, two PS3 Eyes; wrists up to 3.6 m/s, ankles 3.2 m/s (95 %). References: ViTPose++-huge on every picture. On the 4090 machine: `kononect_work/dance/`
(`dr.py` replays the tracker, `bfd.py` and `co.py` score filters).

### 1. Webcams were searched in the wrong place (live only)

Studio hands 320x240 webcams over at 640x480, their calibration is for 320x240. The tracker looked for the person at half the coordinates, in the upper left corner.
PS3 Eye 0 had a confidence of 0.17 during the whole dance; fixed, it is 0.87, as good as a Kinect. Replays had the original picture size and never showed it. Studio now also
passes small pictures on as they are.

### 2. The step to "now" used an old speed (`BodyFilter.shown`)

Pictures are 30-57 ms old when they are used. That was made up for with a speed averaged over 100 ms. Now the filter's own, current speed.

### 3. Trust depends on movement

While the person moves, detections are trusted more, at rest less. "Moving" is measured by speed now; derived from effort it fed on itself and stuck after a dance, with webcams.

### Result on the dance

| Error, cm | This morning | New filter, as in the section below | Now |
|---|---|---|---|
| Mean | 6.74 | 5.19 | **3.71** |
| Joints at 1.5-3 m/s, median | 9.7 | 7.6 | **3.8** |
| Joints over 3 m/s, median | 15.1 | 10.8 | **5.5** |

Of the second column, 0.8 cm were the webcam. Left-out Kinect: 8.25 (webcam fixed, old filter) -> 7.35. Older clip: 3.34 / 8.26 cm (was 3.44 / 7.95). Shake at rest in simulation: two Kinects
6.3 mm (old filter 6.3), with webcams 6.7 (7.2), so the extra shake with webcams reported below is gone. Empty room: 11 % in the light (10 %), 39 % in the dark (27 %), still open.
The settings were tuned on this one dance; a second one would show how well they carry over.

Tried and dropped: believing uncertain detections more (+0.7 in `_GOOD_A`): 0.05 cm better on the dance, but hidden legs jump by 10-14 cm and the phantom stays longer.

### 4. Also

- Saving a calibration while only the Kinects are connected threw the webcams out of `multikonnect_rig.json`. They stay now (`RigCalibration.save`).
- `python -m kononect.multikonnect.input_recorder --seconds 30 --delay 10` records a running Studio. `--all-cameras` with `--connect` starts with Kinects and webcams.

### Open

- Live, the tracker got 24 of 30 Kinect pictures per second, with gaps up to 131 ms; one step takes 19 ms (median) and 40 ms (90 %), and Studio needs another 9 ms between steps.
- Above 3 Hz the relative error is still about 1.1: timing, and 24-30 pictures per second.

Tests: 437 pass on the 4090, the same five known failures. New: `tests/test_input_recorder.py`, webcam size in `tests/test_fast_motion.py`.

## 2027-01-01, night: quick movements were smoothed away

Report from the user, live: tracking looks good, but fast movements and shuffle dancing came out too filtered, small expression in motion was lost.
**Confirmed and fixed in `multikonnect/body_filter.py`.** Live, one look: a person with both arms stretched out is followed in two Kinects and two webcams.
Fast dancing with the new filter has not been measured live.

### Cause

- One fixed assumption about accelerations gave hands and feet a bandwidth of 3-4 Hz. Detections are much better than the filter thought: only 5-8 mm of their
  error is new in every picture, the rest is an offset that stays for a while.
- A foot that outran the model was then taken for a wrong detection, and trusted even less.
- The scores used so far did not show it: they are means over mostly slow joints.

### New scores

- `scripts/bench_fast_motion.py`: simulated standing, waving, small gestures, shuffle, spin, dance-then-freeze. Exact truth, detector errors as measured on the clip,
  one step per picture as in Studio.
- The clip at twice the speed with every second picture (on the 4090 machine, `bench/bfx.py`, `clipq.py`): real detections, and movements as quick as a dance.

### What was changed

1. **Effort.** Each part of the body (torso, arms, legs) is calm, quick or explosive; every picture says how likely each is, depth included. While the person is moving at
   all, every part that is seen is allowed to be quick.
2. **Detections count twice**: weakly as a place, strongly as a movement (with the camera's own offset for that joint taken off).
3. **Separate uncertainty for place and movement** (`Pplace`). With one for both, the model believed it knew the place to 12 mm when it was 25 mm off, and stopped correcting it.
4. Outliers are judged against the joint's own uncertainty. The older a picture, the less it says about the movement since.
5. `time_offsets.py`: delays were also learned from a person standing still, up to 95 ms wrong. Now both cameras must see real movement.

### Result

| Share of the movement that arrives (error in place) | Before | Now |
|---|---|---|
| Shuffle, two Kinects: ankles, 1-3 Hz | 1 % (329 mm) | 109 % (48 mm) |
| Shuffle: knees | 19 % (160 mm) | 107 % (60 mm) |
| Fast waving: wrists | -4 % (135 mm) | 110 % (39 mm) |
| Hand gestures of 2-5 cm during the shuffle | 83 %, 38 ms late | 109 %, 17 ms late |
| Clip at twice the speed, ankles, 1-3 / 3-7 Hz | 47 / 12 % | about 94 / 62 % |
| Clip at twice the speed, knees | 22 / 0 % | about 102 / 70 % |

| | Before | Now |
|---|---|---|
| Clip, all cameras / left-out camera, mean | 3.44 / 7.95 cm | 3.3-3.4 / 8.2 cm (varies by run) |
| Clip, joints over 1.5 m/s, median | 3.41 cm | 2.77 cm |
| Shake at rest, two Kinects: wrists / ankles | 7.6 / 8.5 mm | 7.4 / 8.6 mm |
| Shake at rest, with two webcams | 6.4 / 7.1 mm | 7.9 / 10.0 mm |
| Filter per picture, laptop | 1.8 ms | 2.4 ms |

Worse: shake at rest with webcams, and 3-4 % on the left-out camera. Darkness: 5.7-6.8 cm (was 5.2-7.2 in the section below). Shares over 100 % are a slight overshoot.
Above 3 Hz the relative error stays at 0.7-0.9: with 30 pictures per second, what is left is mostly delay.

### Tried and dropped

| Idea | Result |
|---|---|
| Only allowing larger accelerations | Ankles arrive, but resting joints shake 50 % more |
| Measuring how much each camera's detections tremble | Quick steps look like trembling: ankles at double speed 94 -> 84 % |
| Judging effort by single pictures | With pictures 16 ms apart no picture can tell, so the prior decides and resting joints shake |
| Liveliness for hidden limbs too | Guessed legs jump 4-5 cm instead of 2-3 |

### A phantom that stayed

Right after the restart, the skeleton stood at the door of the empty room and did not leave. Steps without any detection left "how well seen" as it was, for good; only
luck had kept that below the limit for release. Now it fades after 0.15 s without a detection, and the uncertainty grows (`BodyFilter.predict`). Recorded empty room:

| Phantom, share of the time | Before | New filter | With fading |
|---|---|---|---|
| In the light | 10 % | 24 % | 11 % |
| Total darkness | 27 % | 30 % | 38 %, longest still 3.3 s |

Darkness is worse and **open**. Also seen live: for some seconds after a start with four cameras, the skeleton sat on the gaming chair instead of on the person.

Tests: 434 pass on the 4090, the same five known failures. New: `tests/test_fast_motion.py`.

## 2027-01-01, evening: v5 revision 1 on both Kinects, depth in step by default

- Firmware v5 revision 1 flashed to both Kinects after trying it in volatile memory (map section 9.8). Backups in `../kinect_re/firmware_backups/`.
- Depth and color are kept in step automatically with v5. Measured on both: 90 % within 0.24 ms. Studio shows "RGB-D sync" under each depth picture and the firmware version in the status line.
- Not checked: tracking of a real person with all of this.

## 2027-01-01, afternoon: firmware v5 on a real Kinect

- Way found to read and change a Kinect's running program in volatile memory: `firmware/kononect_ram.py`, map section 9.6.
- v5 tried that way on Kinect 0 (port 2.1.2), two mistakes found and corrected (9.7), then **flashed to Kinect 0**. Kinect 1 (port 2.3.3.2) keeps v4. Full backups of both: `../kinect_re/firmware_backups/`.
- Depth in step with color now measured on real hardware: median 0.2 ms, 90 % within 1 ms, on v4 and v5. Still off by default (`KONONECT_DEPTH_IN_STEP=1`).
- New tests: `tests/test_firmware_ram.py`. Live test: `scripts/test_v5_live.py` (needs both Kinects and no Studio).

## 2027-01-01: when a picture was taken, late cameras, prototype firmware for both Kinects

Nothing was flashed and no register was written. Studio was not restarted, so **none of this has run live yet**. No person in front of the cameras either.

### 1. Delays between cameras, learned from motion (`multikonnect/time_offsets.py`)

Two cameras that see the same moving joint: at one moment, both lines of sight meet. If one picture is older than it says, they miss each other by
delay x speed. A plain regression of that gap gives the delay. No body model takes part.

| Clip, one camera's time stamps shifted on purpose | Should be found | Found |
|---|---|---|
| PS3 Eye 0 +20 ms, Kinect 0 -10 ms | +17.5 / -12.5 ms | +17.5 / -9.7 ms |
| PS3 Eye 0 +60 ms (like a slow webcam) | +45 ms | +44 ms |

(Only differences between cameras can be seen, so their mean is zero; that is why 60 becomes 45.) Accuracy with learned delays equals that with the true ones
given (3.69 / 3.70 cm). Depth pictures are compared with the body model: 12-20 ms older than labelled in the clip, as measured separately before.

Two versions that failed first: residuals against the body model find a tenth of a delay, because the model has already followed the late camera.

### 2. Late pictures are compared with the path that was really taken (`body_filter.py`)

Before: lag x smoothed speed. Now the last 50 ms of the tracked path, and a straight line beyond that. A correction moves the remembered path too; without
that, the model swings (10 cm error at 60 ms lag, 14.5 cm in the unit test at 100 ms). The model now stands at the newest moment that any camera has
seen and is moved on for display.

The tracker also trailed fast joints by about 12 ms. 10 ms of that are made up for, in proportion to real movement, so resting joints do not shake more.

| Median error by speed of the joint | Before | Now |
|---|---|---|
| over 1.5 m/s, all cameras / left-out | 3.83 / 7.75 cm | **3.06 / 6.84 cm** |
| 0.8-1.5 m/s | 2.42 / 5.75 | 2.17 / 5.45 |
| slower | 2.40 / 6.06 | 2.42 / 6.06 |
| Mean of everything | 3.42 / 8.01 | 3.44 / 7.93 |

The mean hardly moves because most joints are slow most of the time. Darkness: 5.2-7.2 cm (was 5-8). Empty room: phantom 2.2 s at the start in light, 27 % in
darkness (was 23-26 %). "Jumps" per run vary from 18 to 75 between identical runs; no conclusion can be drawn from them.

### 3. True age of a picture (`KinectTurboCapture._picture_timing`)

- Depth line = 1524 pixel clocks = 18.14 us. Fits both exposure modes that were measured (1001 lines: 55.1/s, 1921 lines: 34.85 ms).
- With the long exposure, a depth picture's middle is **26 ms** before its arrival. 17 were assumed.
- A picture's *last* packet arrives promptly. Its *first* one waits until 60 KB have come together: 6-10 ms. That explains the odd "transfer times" of 9 and
  21 ms in the section below. So times are counted back from the end.
- Each joint now gets the time of its own picture row. In the clip this makes **no measurable difference** (runs without it are as good). Kept, because it is right and costs nothing.

### 4. Depth in step with color (`multikonnect/picture_pace.py`), off by default

Both sensors of a Kinect run from one crystal but at their own pace, so depth is 0-17 ms away from color, changing all the time. An exposure of 1808.7 instead of
1920 lines makes both equally long. A controller steers by single lines. Simulated: within 1 ms of each other for good. Works with today's firmware (whole lines)
and with v5 (fractions). To try: `KONONECT_DEPTH_IN_STEP=1`. **It writes the infrared sensor's exposure register a few times per second**, which is why it is off.

### 5. Firmware for the 360 Kinect: v5 prototype

`firmware/kononect_v5.py`, described in `HARDWARE_AND_FIRMWARE_MAP.md`, section 9. Simulator only.

### 6. Firmware for the Kinect v2

`firmware/kinect_v2_patcher.py`, described in `KINECT_V2_FIRMWARE_RESEARCH.md`, section 9. Emulated only, no sensor. Checked independently here: hashes, tests, and that
only 620 and 916 bytes differ from stock, nearly all in space that was empty. `kononect/kinect_v2.py` does not understand its cropped pictures yet.

### Tests

New: `test_time_offsets.py`, `test_picture_pace.py`, `test_firmware_v5.py`, `test_kinect_v2_patcher.py`. Whole suite: the same five failures as before.

## 2026-12-31 (late night): live check in Studio, phantom people, Kinect v2 decoder

Studio was restarted with the new code on two Kinect 1473, in a dim and empty room. A monitor outside the repository recorded picture times and
tracker results. No register writes beyond what Studio always does. **No person was in view, so live tracking of a person is still unchecked.**

### 1. Camera clocks: work, after three corrections

| | By arrival | Now, as the tracker receives it |
|---|---|---|
| Jitter of the interval between pictures | 1.4-2.3 ms | 0.05-0.17 ms |

- Bytes 8-11 are the chip's clock: 100.80 MHz, **lowest byte first**, in the first packet of color pictures.
- **Depth pictures carry zero there.** They are timed by their number instead: same crystal, steady pace (`FrameRhythm`).
- One Kinect writes about one stamp in a hundred 8.2 ms wrong, and its clock jumped once by 3 ms. Least squares failed on that; the
  median of all slopes does not.
- The first version never took effect: it assumed a picture takes a whole period to arrive. It is about 21 ms for color and 9 ms for depth, so the
  plausibility check refused every time. The usual transfer time is measured now.

Not settled: how long before its first packet a depth picture was *exposed*. In the clip, depth was 12-20 ms older than labelled.

### 2. Phantom people (`multikonnect/still_room.py`)

In the dim, empty room the tracker saw a person in the gaming chair about half of the time. Offline it happens **with and without the dark
mode**, so it is older than that; total darkness makes it worse. 22 s of that room are kept as `bench/empty.npz` on the 4090 machine (`er.py`).

`StillRoom` remembers since when each patch of depth has been where it is. A vaguely recognized body on surfaces that have not moved for 4 s is
furniture. Clear recognition always wins.

| Empty room | Before | Now |
|---|---|---|
| Recording, color | 71 % of the time | 4.8 s at the start, then never |
| Recording, total darkness | 100 % | 23-26 %: 3.3 s at the start, then flashes under 1 s |
| Live, color | 43-53 % | 0 % in 108 s |
| Live, color blacked out in the tracker for 25 s | - | 9 % |

Margins, clip with a real person: at most about 10 % of the joints lie on unmoved surfaces (chair: 100 %). Mean error 3.46 / 7.89 cm, unchanged.
The person in the clip moves. **Somebody sitting still for long in bad light is not covered by a recording.**

Live step rate on this PC: 35 per second in light, about 23 in the dark, where drawing the depth pictures costs the difference.

### 3. Kinect v2 (`kononect/kinect_v2.py`), no sensor

Raw frame assembly, calibration pages, depth and infrared on the PC, bytes of the timing command, and a control loop that keeps two sensors
together. Simulated raw pictures, compared with libfreenect2's formulas without its filters:

| Noise of a raw value | Valid, ours / theirs | More than 30 cm off, ours / theirs |
|---|---|---|
| 8 | 99.9 / 100 % | 0 / 0 % |
| 16 | 97.7 / 96.7 % | 0.01 / 0.95 % |
| 30 | 80.9 / 86.1 % | 0.17 / 6.57 % |

About 12 ms per frame on the CPU while Studio was running. The noise of a real sensor is unknown, and so are all effects that a simulation leaves out. Not
connected to USB or to the tracker.

### Tests

New: `test_kinect_v2.py`, more in `test_device_clock.py` and `test_in_the_dark.py`. Whole suite: the same five failures as before.

## 2026-12-31 (night): tracking in the dark, device clocks, mathematics instead of networks

| | Before this section | Now |
|---|---|---|
| Mean error in total darkness, clip | about 40 cm | **5-8 cm**, tracked 100 % of the time |
| Mean error in the light, all cameras / left-out camera | 3.42 / 8.01 cm | 3.43 / 7.90 cm |
| Step in the dark, 4090, four cameras | - | about 18 ms median, 10-11 of them for the drawing |

"Darkness" is the lit clip with its color pictures replaced by black ones plus sensor noise. Depth is the real recording. Not tried in
a really dark room. Spread between identical runs is about 0.03 cm.

### 1. Dark rooms (`multikonnect/dark_view.py`, `body_surface.py`, `rig.py`)

- A Kinect lights its own depth picture. When its color is black, or recognition keeps failing in it, depth is **drawn as a shaded gray
  picture** and given to the same pose network. Best drawing: 62 % of joints within 15 px, against 83 % in color.
- Color is tried again once per second.
- The tracker also remembers the **person's surface** (`BodySurface`) attached to the bones. If recognition finds nothing in the drawing either, that
  surface is fitted to the new depth for up to 3 s. In gaps of 0.5-1 s, arms were 5.5 cm off instead of 20.7 with prediction only.
- PS3 Eyes have no depth and are left out while black.

| Time in the dark | Torso | Arms | Legs | Mean |
|---|---|---|---|---|
| 0-2 s | 3.7 | 5.1 | 13.8 | 7.9 cm |
| 2-6 s | 4.1 | 4.5 | 8.8 | 6.0 |
| 6-14 s | 4.3 | 3.6 | 11.1 | 5.9 |
| 14-21 s | 5.0 | 3.5 | 10.0 | 6.0 |

(Medians per body part. One switch-off only, so the first row is uncertain; an almost identical version gave 6.8.)

Two mistakes found by comparing with the feature switched off in the light. Both cost accuracy when a Kinect is missing (8.22 instead of 7.89):

- PS3 Eyes were dropped when they recognized nothing for 0.4 s. Now only when black.
- The surface overruled weak detections in normal light. Now it leads only while a Kinect has no usable color.

Fitting the surface *all the time* is also worse: in the dark, 10-20 cm instead of 6.

### 2. Clocks of the cameras (`multikonnect/device_clock.py`)

**Outdated: checked live and corrected, see the section above.**

USB packets arrive late by a varying amount. The device's own clock does not. `DeviceClock` learns rate and offset from the earliest arrivals.

- 360 Kinect: bytes 8-11 of each packet header, read as the chip's clock. That meaning comes from open drivers, **not from a measurement here**.
  The code tries the byte orders, checks that the values behave like a clock, and otherwise keeps the arrival time.
- PS3 Eye: the time stamp in its USB video header.
- In the clip, depth pictures are 12-20 ms older than their time stamp, varying by about 12 ms. That is what this should remove.

To check after restarting Studio: does `DeviceClock.valid` become true, and what is `error_ms`?

### 3. Mathematics instead of networks

| Idea | Result | Decision |
|---|---|---|
| Optical flow carries joints, network sees 2 of 4 views | 3.86 cm (3.42 with all views) | no; fails in the dark too |
| Skip the network when alignment explains the picture | 20 % fewer runs, 3.47-3.51 cm | no |
| Smaller matrices (low rank) in the network, 96 % / 83 % of the work | score 9.09 / 9.92 instead of 8.94 | no: the matrices are full |
| Fewer features in the network's last part, 192 / 128 of 256 | 9.00 / 9.26 instead of 8.94 | no |
| Averaging pictures along their motion | no gain in accuracy, 15 % less shake, over 3 ms | no |
| Surface and prediction bridge what recognition misses | see 1. | **built in** |

So nothing made the network cheaper without losing accuracy. The mathematics paid off where the network sees nothing.

### 4. Our own depth from the infrared dots (prototype, `scripts/depth_research/own_depth_from_ir.py`)

The factory pattern in the Kinect's flash is readable: 1024 rows of 1536 symbols, 2 bits each. Matching saved infrared pictures of the same
unit against it gives a full depth picture on the PC.

| Half-size picture (the fast mode) | Measured | Noise, half-size pixels |
|---|---|---|
| Ours, window 9 | 92 % | 0.073 |
| Ours, window 13 | 94-95 % | 0.036-0.045 |
| Ours, window 17 | 94 % | 0.031 |
| The chip, one saved raw picture of **another scene** | 93 % | 0.058 |

**Not shown to be better than the chip.** Less noise comes with a larger window, which blurs edges. Time on the 4090 in plain torch: 4.9 ms for a
picture, 1.0 ms for a region around a person. Nothing is converted to metres yet. Possible gains, all untested: no quarter-pixel steps, averaging
over time, windows that follow edges, subtracting the other Kinect's dots. Needs infrared instead of color over USB, which suits the dark mode.
Deciding needs infrared and depth of the same moment (`0x2A003C00 = 0x03FF001D`).

### 5. Time stamps over light

`OPTICAL_TIME_BUS.md`: messages like I2C over the projector's on-time. Written and simulated, not connected. Only needed between several PCs.

### 6. Kinect v2

`KINECT_V2_FIRMWARE_RESEARCH.md`. Reading only, no sensor here. Microsoft's files are in `kinect_re/v2_firmware/` and must not be committed.

### Tests

New: `test_in_the_dark.py`, `test_device_clock.py`, `test_optical_time_bus.py`. Whole suite on the 4090: five failures, the same as before this
section: `test_kinect_1414_range_mode` (2), `test_rig_v11_32ch`, `test_flasher_dpi_and_1414_clocks` (installer source not copied there),
`test_v415_fixes` (Rust library not built there).

Studio was restarted with these changes later that night.

## 2026-12-31 (evening): jumps, iGPU kernels, depth between color pictures

| | Before this section | Now |
|---|---|---|
| Step, RX 6800S, four cameras: median / slowest 5 % | 22 / 36 ms | 18 / 25 ms |
| Step, Radeon 680M (iGPU), four cameras | 40 ms | 34 ms |
| Movements over 15 cm between two pictures, clip | 15 | 7-9 |
| Mean error, all cameras / left-out camera | 3.43 / 7.92 cm | 3.42 / 8.01 cm |

Studio's own tracking process, fed with the clip at live pace (color 30, depth 55 per second, four cameras, no window, no
Kinects): **65 steps per second** on the RX 6800S (`live.py`).

### 1. Jumps (`BodyFilter.shown`)

Of the 15, seven were probably real (hands that the references move too, feet at walking speed toward a camera). Eight were
corrections: the joint had been 15-40 cm off and snapped back. Corrections of more than 6 cm now glide for about 80 ms, in
the published skeleton only. Not in the first 0.3 s, where the start is being corrected.

Dropped: starting the update also from where the detections place a joint. 0.03 cm better, but 46 instead of 37 wrong steps.

### 2. Studio gave pictures the wrong time (live only, replays did not show it)

Studio stamped a Kinect's picture with the time at which its window loop noticed a new color *or* depth picture. So each of
the 55 depth pictures per second made the old color picture look new, and it was analysed and counted again. Now:

- the time is that of the color picture, and depth has its own (`CameraObservation.depth_timestamp`);
- joints are compared with a depth reading after moving it to the time of the color picture (up to 3.6 cm at 2 m/s);
- the delay between the picture and the step is compensated as well;
- pictures less than 3 ms apart are the same picture.

### 3. Less CPU work per step

The CPU work beside the GPU had become longer than the GPU's. Calibration and the feet in the point cloud now take turns,
320x240 pictures go to the GPU as they are (same 2D joints to 0.04 px), and depth clean-up is one recorded GPU graph per camera.

### 4. Depth between color pictures: not built

Error of pure prediction compared with having a color picture, joints faster than 0.8 m/s: +1.0 cm after 50 ms, +3.1 after
94, +6.1 after 139. That extrapolates to about 2 mm for the 18 ms that depth could bridge. A prototype that lets limbs follow
their surface in the depth picture was worse than prediction (4.9 against 3.7 cm): surfaces slide along each other without
changing in depth, above all under a loose coat.

### 5. iGPU matrix kernels: nothing gained

All variants give identical output.

| | Result |
|---|---|
| 8x8 instead of 8x4 values per thread, longer blocks, prefetching | Not faster |
| Six tile shapes, rows or columns first | At best 6 % on `fc2` |
| Attention with keys and values in shared memory, 32 queries per group | Almost twice as slow (571 against 314 us) |
| Detector and depth clean-up on the iGPU while the other GPU runs the pose network | No gain: the CPU was the limit |

Where the time goes: storing results costs 20-75 us per kernel at about 30 GB/s, and even pure arithmetic in this structure
reaches only 2.0-2.3 of 3.4 TMAC/s. The remark below that there is "room" up to the peak is too optimistic. A launch costs 3-5 us
inside a graph and 18 us outside. The disassembler that comes with the ROCm package could not be run (access denied), so the
machine code was not inspected.

Traps met here: kernels compiled with the wrong group size or element conversion look fast because they skip work, so
compare the output first. `__builtin_bit_cast` of a vector element always read the first element.

### Tests

356 passed on the 4090, the same five known failures. New tests: gliding, depth time, one picture once, Kinect depth time.
Not tested: live on the Kinects, and in a built EXE.

## 2026-12-31 (later): overlapped stages, a better body model, less work per step

Accuracy below is measured against ViTPose++-huge, in cm across the line of sight, on the whole clip. *Left-out* means
tracked without kinect1 and scored in kinect1's picture, so that no camera judges its own detections.

| | Before | Now |
|---|---|---|
| Mean error, all cameras | 4.76 cm | 3.43 cm |
| Mean error, left-out camera | 10.86 cm | 7.92 cm |
| Knees / ankles, median, all cameras | 9.3 / 10.1 cm | 5.2 / 4.9 cm |
| Simulation, mean: clear / close-up / cropped / furniture | 22.1 / 23.5 / 30.9 / 43.9 mm | 21.1 / 21.6 / 28.8 / 35.5 mm |
| Step, laptop RX 6800S, four cameras | 37.8 ms | 22 ms |
| Step, laptop iGPU (Radeon 680M), four cameras | 64 ms | 40 ms |

Laptop times were taken with Studio open. The iGPU also draws the desktop, so its times vary by 10-20 %.

### 1. What made it more accurate (`multikonnect/body_filter.py`)

- **A detection is right or junk, not merely imprecise.** The pose network answers even for a leg outside the picture, with
  a guess inside it. Three cameras guessing at 5-10 % confidence pulled an ankle 15 cm away from the one camera that saw it.
  Confidence now gives the *probability* of being right (measured: ankles below 0.1 are right 3-6 % of the time).
  4.74 -> 4.36 cm, as much as the 2.5 times larger network brought before.
- **Bones are not new evidence in every frame.** All other evidence was discounted for repeating itself, bone lengths were
  not. Discounting them as well: 4.39 -> 3.62 cm with unchanged stiffness. Bones vary by 1.3 %.
- **Depth reveals blocked views.** If the depth at a detected joint does not fit, something is in the way, and the detection
  itself counts less. Simulated furniture 37.4 -> 33.3 mm (mean of three motions), neutral elsewhere.
- **Visible means that a camera saw it.** Agreement of a guess with the model does not count (`test_legs_outside_every_picture`).
- Constants came from a search on alternating 7-second blocks, checked on the other blocks and in simulation.
- With a perfect 2D network the old filter reached 3.84 cm, so the filter was the limit, not the network.

Worse than before: simulated jitter in the clear scene is 6.4 instead of 5.5 mm, and on the clip 15 joint movements exceed
15 cm between two pictures instead of 5. Some are real fast movements that used to be smoothed away; not examined one by one.

### 2. What made it faster

- **Overlap.** Depth clean-up and the pose network are handed to the GPU first. Calibration (with the previous pictures), the
  floor and the feet in the point cloud are done on the same thread meanwhile, so no delay is added. Feet are found around
  the expected ankles and moved with them afterwards. 37.8 -> 26.3 ms by itself.
- **Solver compiled as a whole**, Cholesky form: 4.5 -> 1.8 ms, same results to 1e-12. Most of the time had been Python around
  tiny arrays, not the matrix inversion.
- **Detector every 2 s per camera instead of every 16 steps, and no masks.** Stale masks misled. Never running it: 3.56 vs 3.52.
- **Depth edges** only at pixels near a depth step, from a coarse color grid: 6.5 -> 4.3 ms per picture on the iGPU.
- **Every picture is used once.** Steps can now be faster than cameras; the same picture used to count twice.
- `max_views_per_step` keeps the first Kinect and picks the others by expected gain. Two of four views: 3.93 cm, but shakier.
  Off by default.

Correction to the section below: Studio created `DepthRegistration` without a GPU, so smoothing and edges were not active
there until now.

### 3. Tried and dropped

| | Result |
|---|---|
| Tighter picture sections | 14 % better against the references, but not on the left-out camera: the references use such sections themselves |
| Skipping background patches in the pose network | 160 of 192 patches: 1 % worse. 128: 12 % worse |
| Other tile sizes and orders for the matrix kernels (iGPU) | Identical output, no measurable gain. One looked 11 % faster because it ran with half its threads and was wrong |
| MLP layers in halves to stay in cache | Slower |
| Mixture for depth readings on their own | No gain |
| Correcting a constant offset of the network | 0.7 px at most, differs by camera |

The matrix kernels reach about 40 % of the measured peak (3.4 TMAC/s iGPU, 8.5 dGPU), so there is room, but not by re-tiling.

### 4. Larger network

With the new filter the base network gives 3.23 instead of 3.42 cm with all cameras, and no gain on the left-out camera
(8.15 vs 8.07). It takes 24 instead of 9 ms on the RX 6800S.

### Tests

353 passed on the 4090, the same five known failures as below. Changed on purpose:
`test_adaptive_max_views_scheduler_12_cameras` asks that no camera is neglected (4-9 turns) instead of exactly equal turns.
Not tested: live on the Kinects, and in a built EXE.

### How to repeat the scores

On the 4090 machine, `kononect_work/bench/`: `rp.py` replays the clip, `acc.py` scores it, `pre_dump.py` records the inputs of the
body filter, and `bfr.py` replays only the filter for five camera sets in 8 seconds (`tune.py` searches with it).

## 2026-12-31: lens offset, Chrono everywhere, depth smoothing and edges, frame rate study

Measured on the 98 s clip unless stated otherwise. "4090" is a desktop with an RTX 4090, "laptop" is the RX 6800S machine.

### 1. Lens offset

- Cause: the sign of the distance between the infrared and the color lens was wrong, and the infrared picture center was
  compensating for it. That only works at one distance. Now `CX_IR = 330.0` (was 339.3) and a baseline of -25.4 mm, in
  `kinect_turbo_capture.py` and everything that copies it (Python and both C# files).
- `DepthRegistration` now learns offset, size and turn instead of offset only. Remaining error 1-2 px at all distances,
  except 4-6 px vertically on the far wall of kinect0. Old `depth_registration.json` files are ignored and relearned.
- Same joint seen by both Kinects: 9.9 -> 9.6 cm apart. A small gain; most of that distance is not the lens.
- Left alone on purpose: `depth_completer.py` (its network was trained with its own constants) and
  `scripts/capture_stock_sdk18_compare.py` (reproduces the stock SDK).

### 2. Camera poses are solved together (`multikonnect/rig_refine.py`)

After the lens fix, room landmarks that the solver never sees got worse (6.8 -> 12.1 px). Cameras were corrected one after
another, so an error of the second Kinect was handed on to the PS3 Eyes.

| | Landmark error |
|---|---|
| One after another | 12.1 px |
| Together, accepted only if the samples fit 7 % better | 14.5 px (good solutions were rejected) |
| Together, accepted if two halves of the samples agree | 6.4 px |

It is about as good as before the lens fix, not better. Offline runs reached 5.0 px, so the order of events matters.

### 3. No DirectML in tracking

- `chrono_gpu_detector.py` runs YOLO11-seg on the Chrono runtime. Same boxes, scores and masks as ONNX Runtime on the CPU.
  4.9 ms (11n) and 8.2 ms (11s) on the 4090.
- `DirectML.dll` is not loaded by the multi-Kinect tracker or by `BodyTracker` (single Kinect), on either machine.
- It remains as a fallback where Chrono has no GPU, and in optional paths (`depth_completer.py`, the secondary graphics
  chip in `occlusion_tracker_3d.py`).
- Intel graphics: the driver's "metacommands" return garbage for the detector (a clearly visible person scores 0.002
  instead of 0.87). `gpu_autotune.dml_provider` turns them off for Intel.

### 4. Depth smoothing and edges (`kononect/chrono_gpu_depth.py`)

One GPU pass per depth picture, called from `DepthRegistration.apply`, so Studio and the tracker share it. The method is
described in the file. Without a Chrono GPU, depth is only registered, as before.

| | Before | After |
|---|---|---|
| Flicker in a still room, kinect0 / kinect1 (disparity steps) | 0.62 / 0.53 | 0.30 / 0.20 |
| Depth outline within 2 px of the color outline | 45 % / 50 % | 66 % / 63 % |
| Jumps over 15 cm, all joints, fixed calibration | 14 | 5-7 |
| Shake of visible joints | 1.4-1.7 cm | the same |
| Lag at 0 / 0.3 / 1 / 2 m/s toward the sensor (simulated) | 0 | 0 / 2.4 / 0.3 / 0.1 mm |
| Time per picture, 4090 / laptop | - | 1.7 / 2.9 ms |

- The gain for the skeleton is small, because the body model already averages depth over many pixels. The splat should
  profit more; that has not been judged by eye.
- Skipping the color sums away from edges saved 2 ms on the laptop, but at first let pixels beside the band vote with
  leftovers from the previous picture. `test_result_does_not_depend_on_earlier_pictures` guards against that.
- A picture that arrives twice must not be averaged twice; `process` recognises it.
- Single-Kinect tracking (`kononect/tracker.py`) does not use this yet.

### 5. Frame rate and USB bandwidth (study only, nothing changed on the hardware)

**All four cameras share one USB 2.0 link.** Both Kinects and both PS3 Eyes hang on a chain of hubs on one port of the
laptop, which has five USB controllers. Depth size was measured by re-encoding the clip exactly as the Kinect does
(124 and 128 KB per picture); RGB (232 KB) is from the hardware map, PS3 Eyes are at 320x240.

| | MB/s on one link (about 42 usable) |
|---|---|
| Two Kinects at 30 RGB + 55 depth, two PS3 Eyes at 60 | 37 |
| Two Kinects at 40 RGB + 55 depth, two PS3 Eyes at 60 | 42, full |
| Two links, each: one Kinect at 61 RGB + 55 depth, one PS3 Eye at 640x480, 30 | 30 per link |

These are upper limits: with laser time-sharing active, depth pictures are smaller.

**The laptop is the tighter limit at the moment.** The Kinects delivered 30.5 pictures per second while the clip was being
recorded, but only 21.7 per second were recorded. One tracking step takes about 42 ms there with profiling on and Studio
open (pose 14, body solver 9, depth clean-up 7, calibration 5), against 14-20 ms on the 4090.

Tracking the clip at half the rate (11 instead of 22 per second) moved hands by 1.7 cm at 1-2 m/s (median) and feet by
7-9 cm. Higher rates therefore mostly help feet, fast movements and delay. Movements above 2 m/s are too rare in the clip
to judge.

Proposals, in order of gain for the effort:

1. Move one Kinect and one PS3 Eye to a port on another USB controller. The code then picks 61 Hz RGB by itself. Which
   port belongs to which controller has to be tried out.
2. Overlap the stages: clean up depth and update calibration while the pose network runs. The longest stage, about 15 ms,
   would then set the rate. This is an estimate, not a measurement.
3. Use the 55 Hz depth between RGB pictures: move the body model with depth alone.
4. Run tracking on the 4090 and send it the pictures over the network.
5. Full body does not fit into a cropped depth picture, so the 120 Hz and faster modes only suit seated or upper-body use.

### Traps

- **Numba copies imported constants into its compiled code** and only rebuilds when that same file changes. After changing
  lens constants, `solver.py`, `occlusion_tracker_3d.py` and `pose_estimator_dml.py` must be touched as well.
- **Numba refuses NumPy 2.6.** Everything still runs then, about 400 times slower. `body_filter.py` now prints a warning.
- Editing `occlusion_tracker_3d.py` makes the next start of the single-Kinect tracker rebuild once: 3.5 minutes on the laptop.

### Tests

Full suite on the 4090: 343 passed. Failed: three known old ones (`test_kinect_1414_range_mode` twice,
`test_rig_v11_32ch`), two because the installer source and the Rust library are not copied to that machine, and two that
were corrected afterwards and pass: `test_gpu_profile_autodetect` did not know the CUDA backend, and a limit in the new
`test_chrono_depth_and_detector.py` was too tight. The new tests and the splat tests also pass on the laptop.

## 2026-12-31: raw depth and edges, findings (smoothing, edges and lens offset are implemented, see above)

Offline study of the same clip. Prototypes are in `scripts/depth_research/`; they are research scripts with fixed paths
to temporary data, not product code.

**1. The sign of the distance between depth lens and color lens looks wrong.** `T_IR_TO_RGB` is +2.54 cm in
`kinect_turbo_capture.py` and copies of it (`rig.py`, `silhouette_skeleton.py`, `skeleton_schema.py`).

- Fitted freely it comes out negative: -3.1 cm (kinect0) and -1.7 cm (kinect1).
- Checked a second way: with +2.54 cm the best sideways shift changes with distance (kinect0 -12 px near, -7 px far;
  kinect1 -8 near, +1 far). With -2.54 cm it stays constant (+6/+3 and +12/+11).
- Consequence: the constant shift in `depth_registration.py` fits walls but is up to about 10 px off on a near body.
- Plan: flip the sign everywhere at once, let the registration fit shift, scale and roll, and learn saved shifts again.
  Check the mirrored single-Kinect path (`flip_depth_x=True`) and near mode first; neither was tested.

**2. Exposure.** Studio's first-listed depth mode is "Max-Signal 30 Hz", about 32 ms of motion blur. Turbo (55 Hz) has about
17 ms. The code notes credit max-signal with only 14 % less noise, less than averaging two turbo frames should give.
Not tested; it needs the hardware.

**3. Averaging that follows motion** (`proto_fuse.py`): static noise 0.69 -> 0.40 depth steps, lag under 1 mm in a synthetic
1 m/s test, where plain averaging lagged 26 mm. Steadier surfaces, but joints barely gain.

**4. Edges placed by color** (`l_edge.py`): person edges within 2 px of the color edge rise from 26-60 % to 62-68 %. Needs (1)
first and a GPU version. The score uses the same picture that guides it, so it is not fully independent.

What the noise is: one depth step is 1/8 px (12 mm at 2 m, 28 mm at 3 m); noise is about 0.65 step at any distance; a fixed
pattern of about the same size stays and cannot be averaged away. Flicker sits at dark or weak spots, not in the other
Kinect's beam. The other beam does cause 2.4-5.5 times more holes on the body. Time-sharing the two projectors was
probably off in the clip: `auto` allows both when the Kinects face each other.

Rejected: velocity state in the depth filter; holding lost pixels for 1-4 frames (19-25 % of them wrong once the person
moved); a front-surface joint sampler (worse shins).

## 2026-12-31: body model, splat noise, camera alignment

Starting point was the report "splat very noisy with some interference, RGB camera splats misaligned, out-of-frame legs
jitter or get confused". The yellow in the PS3 Eye pictures is the white wall without white balance, not a fault.

### 1. Splat (`kononect/chrono_gpu_gaussian_splat.py`)

| Finding | Measurement |
|---|---|
| Stereo splats from the PS3 Eyes floated in mid-air | 85-91 % lay in space a Kinect saw to be empty |
| Reason: each Eye was matched against kinect0, 61 deg and 1.1 m away, instead of the other Eye 15 cm away | patches do not look alike at that angle, however good the calibration |
| The background map kept everything seen in any 5 frames, forever | full (196,608 entries) by frame 460; up to 37 % of what it drew was floating |

Changes:

- Stereo partners must look in similar directions (within 32 deg). Matches are compared with Kinect depth where there is
  any; a pair that is mostly wrong adds nothing in that frame. Stricter match score (0.93, was 0.76).
- Background surfels lose their standing when a depth camera looks through them, and unconfirmed ones fade. The map is
  compacted when it fills up. Only measured depth can become background.
- Live readings of known surfaces slide onto the remembered surface, which removes shimmer.
- Lens distortion of RGB cameras is applied. Webcam colors are matched to the Kinects automatically.
- Depth points now include the 2.5 cm between the Kinect's depth lens and color lens.
- Rings on walls: splats of one surface no longer hide each other within 1 % of the distance.

Result in the empty room: floating background splats 11,011 -> 62, color flicker about halved. Build time 8.4 -> 10 ms.

On this clip the two Eyes' pair is not trusted often (votes near 50 %), so the PS3 Eyes currently add hardly any splats.

### 2. Depth and color picture of a Kinect do not line up (`multikonnect/depth_registration.py`)

The shared lens constants describe an average Kinect. In these two units depth is off by about 18 px vertically
(kinect1) and 10 px horizontally (kinect0), measured by matching depth outlines to color outlines. Three separate parts
of the clip agree within 2 px. Depth was therefore read beside thin limbs.

The offset is now learned from normal footage and the depth picture is shifted. With it, the floors seen by both
Kinects agree in height to 0.1 cm without being told to (before: 7-10 cm).

### 3. Camera poses (`multikonnect/rig_refine.py`, `recalibrator.py`)

- The bump watchdog never ran in splat mode. It does now.
- `RigRefiner` collects joints from all over the room for as long as the tracker runs, and accepts a pose only if it
  explains samples it was not fitted to. Error on fixed room landmarks that were never used for fitting: 16.1 -> 6.8 px.
- The old calibration file is copied to `*.before_auto_align.json` once, before the first change.

What did not work:

- Fitting focal length and distortion together with the pose: worse on landmarks, and the two halves of the clip
  disagreed by 24 cm. Lenses stay at their known values.
- A tight constraint on floor *tilt*: kinect0 sees only patches of floor and misjudges its tilt by 1-3 deg. Only floor
  *height* is used firmly.

### 4. Body model (`multikonnect/body_filter.py`, on by default: `MultikonnectTracker.use_body_model`)

Replaces per-joint triangulation, One-Euro filters, occlusion rules, pose repair and left/right votes with one iterated
Kalman filter over all 17 joints. Reason: each of those steps made yes/no decisions that could flip between frames, and
every flip was a jump. Set `use_body_model = False` for the previous behavior.

What made the difference, in order of effect:

1. **All joints in one state, linked by bones, with measured detection errors.** Knee and ankle jumps on the clip fell
   from 1,025 to about 1.
2. **Shared motion.** A body or limb accelerates as a whole; detection errors do not. Lag in a sudden 1.2 m/s dash:
   59 -> 14 mm at almost the same smoothness.
3. **Skin thickness is learned.** Depth measures clothing, not the joint. Visible joints in simulation: 42 -> 26 mm.
4. **Unseen limbs follow inverse kinematics** in the prediction step: feet on the measured floor below the center of
   mass, knees from the two-bone solution. Its influence follows the detections' evidence, so nothing switches.
5. **Gravity comes from the floor.** The old code took kinect0's vertical axis as "up"; that Kinect is tilted 17 deg.
6. **Mirrored-body hypothesis** compared over time, including evidence that needs no left/right label (a nose points
   forward). Mirrored frames without kinect0: 58 % -> 2-4 %.

What did not work:

| Idea | Result |
|---|---|
| Dropping detections outside the picture | Wrong premise: at equal confidence they are as good as those inside |
| Reading motion from differences of detections (colored noise with the previous pose in the state) | Accumulates fresh noise like a random walk: 50 mm instead of 29 mm |
| Detector drift as a state of its own | Dash lag 59 -> 46 mm only, solve time tripled |
| Relaxed posture as evidence in every frame | Strong enough to help unseen legs, it also pulled visible ones: 26 -> 47 mm |
| Virtual views of the splat as extra cameras | 1-3 mm better, but 55 instead of 17 ms per frame. Off: `splat_views_in_body_model` |
| Feet below the hips | 15-20 cm behind the real ones when leaning; below the center of mass is right |

Detector quality, against ViTPose++-huge on the same pictures: about 1 cm when confident, of which 0.6-1 cm is new in
each frame. Differences of 3-4 cm between cameras therefore come from calibration, clothing and joint definition.

Final comparison on the clip (whole pipeline, RX 6800S):

| | Old solver | Body model |
|---|---|---|
| Knee and ankle jumps, all cameras | 1,025 | 2 |
| Time per frame, median | 75-79 ms | 24-32 ms (solver itself about 2 ms) |
| Sudden body flips (frames) | 50 | 0 |

Simulation, mean error old -> new: clear 29 -> 24.5 mm, close-up 32 -> 25, cropped 67.5 -> 33, furniture 45 -> 45.5.

### 5. Avatar limbs came off (`kononect/blend_avatar.py`)

- The name matcher looked for "ear" to find ears and hair, and "for*ear*m" contains it: on the Miku 10th rig both
  forearms were attached to the head. `ball_r` (right toes) landed on the left shin, because it contains "l_".
- The `.glb` loader pivoted each part at the average of all its bones, so shins turned about the middle of the calf and
  came apart at the knee. Parts now pivot where they join their parent.
- Limb twist was taken from the chest's forward direction and flipped when a limb pointed forward. Limbs now turn by the
  smallest rotation from their parent bone.

The lag in avatar recordings came from the skeleton feed (about 13 poses per second with the old solver), not from the
video writer, whose files are steady.

### Bugs found on the way

- Any camera picture other than 640x480 crashed the tracker after its first re-detection (`_rgb_640_buf`).
- After the person left, detectors kept searching where the old skeleton had been.

### Test limits changed

Both were tuned to the old solver, which had the test person's bone lengths built in:

- `test_multikonnect_tracks_feet_from_ps3eye_even_when_hidden_from_kinect`: 25 -> 40 mm (after a single picture), and its
  synthetic depth now lies on the skin.
- `test_adaptive_max_views_scheduler_12_cameras`: 15 -> 18 mm.

### Open points

- Unseen ankles are still 20-30 cm off on the clip. Most of that is unknowable foot placement.
- Simulated furniture scene: no gain on average, and legs behind the desk got worse (260 vs 208 mm, only 26 samples).
- Avatar skirts and long hair are rigid; they pass through limbs in extreme poses.
- Interference between the two Kinects: causes extra holes on the body, not the flicker (see the depth section above).
- First live start on hardware 2026-12-31 18:18 (two Kinects): depth registration learned its offsets by itself. Not yet
  judged by eye, and not run in a built EXE.

- The splat tests have since been run on both GPUs (RTX 4090 and RX 6800S) and pass.

### Reproducing

- Strong reference poses were made on the 4090 machine in `kononect_work/` with `teacher.py`.
- Simulation: `python scripts/bench_multikonnect_occlusion.py --mode views --frames 120`, old solver with
  `--set use_body_model=0`.
