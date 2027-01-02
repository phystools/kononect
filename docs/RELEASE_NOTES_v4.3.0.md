# Kononect v4.3.0: quick movements, hidden joints, and Kinects that come back

Tracking with several cameras was rebuilt. It keeps quick movements, answers sooner, and copes with cameras that see nothing or drop out.

## Amethyst users: recalibrate once

**After updating, run Amethyst's calibration again.** A calibration saved with v4.2.0 or earlier and a single Kinect is
upside down, and it stays upside down until you replace it. Update the Amethyst plugin as well.

## Tracking with several cameras

- **One body model for all cameras.** Instead of solving and smoothing every joint by itself, one filter weighs all pictures, depth readings and bones together. Smoothing follows the movement, so dance steps and
  small gestures arrive and a resting body stays calm.
- **Joints covered by your own body** are now placed behind what the depth camera measures there, not on it. Typical error of half-hidden joints with one Kinect: 9-10 -> 8-9 cm.
- **Less delay.** Cameras hand their pictures straight to the tracker. From exposure to the screen: about 125 -> 80 ms (estimate, two Kinects and two PS3 Eyes).
- **A pose at any moment.** Other programs can ask for more than 1000 poses per second (`kononect.pose_stream`) for under a tenth of a processor core. Between two pictures they are predicted; about 50-60 per second are measured.
- **Cameras that do not see you no longer slow everything down**, and somebody who sits at a desk is recognized instead of being taken for a chair.
- **Tracking in the dark** from depth alone.
- **No more small freezes.** Checking the room and the cameras' places runs beside tracking, and ever less often while nothing changes. Longest pause in 40 s live while recording: 197 -> 109 ms; without recording it is 66 ms now.

| Error on 30 s of real dancing, 2 Kinects + 2 PS3 Eyes | Early in this work | v4.3.0 |
|---|---|---|
| Mean | 6.7 cm | 3.7 cm |
| Joints at 1.5-3 m/s, median | 9.7 cm | 3.8 cm |
| Joints over 3 m/s, median | 15.1 cm | 5.5 cm |

"Early in this work" is not v4.2.0, which was not measured this way. All tuning was done on this one dance.

## Cameras and alignment

- **A Kinect that drops out comes back by itself**, and `KINECT_PROTOCOL_DESYNC` no longer ends tracking. Tested mostly with simulated Kinects.
- **The alignment survives replugging and additional cameras.** It goes by USB socket now. New cameras find their place while somebody moves; the others keep theirs.
- Studio says so when a camera gets no light.
- **Firmware v5 for Kinect 1473 (optional):** time stamps from the Kinect's own clock and depth in step with color. `firmware/kononect_ram.py` tries firmware in volatile memory first; replugging undoes it.

## Studio

- Avatar view and avatar video recording.
- The processor does less: 1.5-1.7 instead of 3-4 cores for the window.
- The installer compiles the code for several cameras in advance (about 6 minutes), so the first start takes about half a minute instead of several.

## Installer

- **"destination path already exists and is not an empty directory"** (#1): installer and Studio's Install button now set up the SDK in a folder that already contains something, and complete an installation that broke off. Your own
  files there stay.
- Studio needs an SDK of the same version. Update it in Studio's Install tab; an older one is refused with a message.

## NVIDIA GTX 10-series (Pascal)

- Kernels are compiled for what the card can really load, and one engine that fails no longer disables the others. The installer links ChronoLogic Engine 0.2.1, which has kernels for these cards.
- All CUDA kernels are compiled once more on the first start.
- **Not tried on a real GTX 10 card**, and not with engine 0.2.1 on any NVIDIA card. Reports are welcome.

## New: Amethyst without Studio

- **The Amethyst plugin starts the tracker by itself.** Select the device in Amethyst and it opens all your Kinects and PS3
  Eyes, without a window, and closes them together with Amethyst. It fuses them like Studio does and uses the camera
  alignment you made there. Needs the current state of the
  [plugin repository](https://github.com/phystools/kononectplugin); its v1.0.0 download is older.
- **Control panel.** *Open control panel* in Amethyst's device settings shows the body, each camera, speed and delay, and
  the log. You can switch cameras on and off, change quality, sync, distance and exposure, and align the cameras. While it
  is closed it costs nothing. Without Amethyst: `python -m kononect.headless --panel`.
- **Studio feeds Amethyst too.** If Studio is tracking, Amethyst shows the body that Studio shows.
- The Kinects can be used by one program at a time: close Studio before Amethyst starts the tracker, or the other way round.

## Fixed for Amethyst

- **Calibration turned all trackers upside down (single Kinect).** The Kinect's color picture is mirrored, and Kononect
  sent Amethyst a mirror image of your body. Amethyst can only rotate and move the body to match your headset, so it
  ended up standing it on its head. Poses are now un-mirrored before they leave Kononect, including left and right.
- **Two Kinects were never used together with Amethyst.** Multi-Kinect tracking stopped with an error at start-up and
  fell back to one Kinect.
- **Shaking trackers.** The prediction that hides camera delay (added in v4.1.5) made joints jump at every new camera
  frame and amplified noise. It now moves evenly between frames, and it is only as strong as the measured speed is
  reliable. Positions themselves are not smoothed more, so quick small movements stay.
- **Bent and lagging body in Amethyst.** Amethyst's own filters delayed each tracker differently, so a knee trailed behind
  its foot. The updated plugin delivers finished joints and switches these filters off.

  | Simulated shake, 110 position updates per second | v4.2.0 | Now |
  |---|---|---|
  | Standing still | 5.3 mm | 2.0 mm |
  | Moving at 0.5 m/s | 8.7 mm | 3.1 mm |
  | Moving at 1.5 m/s | 10.4 mm | 3.9 mm |

- **The separate tracker (`launch_amethyst.bat`) was slow:** it used a heavy depth step that Studio does not use. 10 instead
  of 23 ms per picture. It also no longer reports a tracked body for ever when the camera stops.
- **Hands and toes** now move together with the wrist and ankle when the prediction moves those ahead.

## Changed for OSC and UDP receivers

- **UDP (single Kinect):** X now points to the sensor's right, and `l_` / `r_` joints are the person's real left and
  right. Before, X was negated and the names were swapped. If your receiver corrected for that, remove the correction.
  Multi-Kinect UDP output is unchanged.
- **VRChat OSC:** with one Kinect, left and right feet, knees and elbows were swapped; positions are otherwise the same.
  With several Kinects or another camera, the body was a mirror image. Both are fixed.

## Known limits

- In total darkness, an empty room shows a phantom body about a third of the time.
- A hidden hand that no camera shows clearly is a guess: it hangs down even if it rests on your face.
- Studio's download has no Chrono GPU runtime, so depth smoothing and splats are off in its window, as in v4.2.0. Tracking is not affected.
- The cause of the short USB stall behind `KINECT_PROTOCOL_DESYNC` is not known.

## For developers

- `kononect.headless` is the tracker without a window; its panel listens on 127.0.0.1 only. `python -m kononect.headless
  --register` writes `~/.kononect/sdk.json`, which tells the plugin where the SDK is. Every start does this too.
- The Amethyst shared memory now says which moment the joints describe and which process writes them (24 bytes at offset
  2048). Older plugins ignore it.
- `Skeleton3DFrame.source_mirrored` says whether a pose came from a mirrored picture, and `Skeleton3DFrame.unmirrored()`
  returns the real-room pose. `AmethystBridge`, `OSCSkeletonSink` and `UDPSkeletonSink` call it for you.
- `BodyTracker.step(packet)` marks Kinect packets as mirrored. `BodyTracker.process_rgbd(...)` assumes an ordinary,
  un-mirrored camera; pass `source_mirrored=True` if you feed it raw Kinect color pictures.
- The joints returned by `BodyTracker` keep the layout of the input picture, as before.
