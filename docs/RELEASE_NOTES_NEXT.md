# Release notes: fixes after v4.2.0

## Amethyst users: recalibrate once

**After updating, run Amethyst's calibration again.** A calibration saved with v4.2.0 or earlier and a single Kinect is
upside down, and it stays upside down until you replace it. The Amethyst plugin itself does not need an update.

## Fixed

- **Calibration turned all trackers upside down (single Kinect).** The Kinect's color picture is mirrored, and Kononect
  sent Amethyst a mirror image of your body. Amethyst can only rotate and move the body to match your headset, so it
  ended up standing it on its head. Poses are now un-mirrored before they leave Kononect, including left and right.
- **Two Kinects were never used together with Amethyst.** Multi-Kinect tracking stopped with an error at start-up and
  fell back to one Kinect.
- **Shaking trackers.** The prediction that hides camera delay (added in v4.1.5) made joints jump at every new camera
  frame and amplified noise. It now moves evenly between frames, and it is only as strong as the measured speed is
  reliable. Positions themselves are not smoothed more, so quick small movements stay.

  | Simulated shake, 110 position updates per second | v4.2.0 | Now |
  |---|---|---|
  | Standing still | 5.3 mm | 2.0 mm |
  | Moving at 0.5 m/s | 8.7 mm | 3.1 mm |
  | Moving at 1.5 m/s | 10.4 mm | 3.9 mm |

- **Hands and toes** now move together with the wrist and ankle when the prediction moves those ahead.

## Changed for OSC and UDP receivers

- **UDP (single Kinect):** X now points to the sensor's right, and `l_` / `r_` joints are the person's real left and
  right. Before, X was negated and the names were swapped. If your receiver corrected for that, remove the correction.
  Multi-Kinect UDP output is unchanged.
- **VRChat OSC:** with one Kinect, left and right feet, knees and elbows were swapped; positions are otherwise the same.
  With several Kinects or another camera, the body was a mirror image. Both are fixed.

## For developers

- `Skeleton3DFrame.source_mirrored` says whether a pose came from a mirrored picture, and `Skeleton3DFrame.unmirrored()`
  returns the real-room pose. `AmethystBridge`, `OSCSkeletonSink` and `UDPSkeletonSink` call it for you.
- `BodyTracker.step(packet)` marks Kinect packets as mirrored. `BodyTracker.process_rgbd(...)` assumes an ordinary,
  un-mirrored camera; pass `source_mirrored=True` if you feed it raw Kinect color pictures.
- The joints returned by `BodyTracker` keep the layout of the input picture, as before.
