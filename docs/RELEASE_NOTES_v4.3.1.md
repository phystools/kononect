# Kononect v4.3.1

A fix for Linux. On Windows nothing changes for tracking; updating is optional there.

## Fixed on Linux

- **"Kinect is already in use" although no other program used it.** Linux has a webcam driver of its own for the Kinect, which takes the
  camera as soon as it is plugged in. Kononect now takes the camera from that driver, and gives it back when it closes. The PS3 Eye had
  the same problem, and the firmware tools too.
- **The Kinect also showed up as a webcam.** Kinect and PS3 Eye are no longer listed a second time.
- **A PS3 Eye that may not be opened directly** now uses its own webcam entry. Before, Kononect could open a different camera instead.
- **Permissions.** Linux lets only root open the cameras until a rule allows it. `./install.sh` now prints the two lines to run, and the
  error message names a rule that covers every part of the Kinect and the PS3 Eye.

## If it still says "access denied"

Run these two lines, then replug the cameras:

```bash
printf '%s\n' 'SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02ae|02bf|02b0|02ad|02bb|02be|02c2", MODE="0666"' 'SUBSYSTEM=="usb", ATTR{idVendor}=="1415", ATTR{idProduct}=="2000", MODE="0666"' | sudo tee /etc/udev/rules.d/51-kononect.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

## Tested

On Ubuntu 24.04 with a virtual Kinect and a virtual PS3 Eye, each held by another driver of the system: v4.3.0 fails with `KINECT_BUSY`,
v4.3.1 opens both and gives them back. **Not tested with a real Kinect on Linux.** If it still fails for you, please open an issue with the
complete error text.

## Updating

- **Linux:** `git pull && ./install.sh`
- **Windows:** run the new installer on your existing folder.

Everything else is as in [v4.3.0](https://github.com/phystools/kononect/releases/tag/v4.3.0).
