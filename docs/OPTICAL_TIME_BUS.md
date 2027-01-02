# Time stamps over the optical sync

Status 2026-12-31: messages designed, written (`kononect/multikonnect/optical_time_bus.py`) and **simulated only**. Not connected to
the live sync and never tried on a Kinect. No firmware change is needed for the slow version below.

## What is missing today

The optical sync (`HARDWARE_AND_FIRMWARE_MAP.md`, section 8.3) tells a Kinect *when within a cycle* another one switched its
projector, to 0.25-0.5 ms. It does not say *which* cycle it was. With 128 ms cycles, two PCs can be wrong by whole cycles.

On **one PC this is not needed**: all cameras are stamped with the same clock, and `device_clock.py` removes most of the USB delay. The bus
is for several PCs without a network connection, and as an independent check of network time.

## Compared with I2C

| I2C | Here |
|---|---|
| Clock line | Switching on: happens once per cycle at a known place |
| Data line | How much earlier the projector goes off: 0, 2, 4 or 6 ms = 2 bits |
| Start condition | 10 ms earlier, never used for data |
| Address, data | 3 bits sender, 2 bits kind, 14 bits cycle number |
| Checksum | 5 bits (I2C itself has none) |
| ACK | The receiver answers in its own time slot with the number it understood |
| Arbitration | None needed: everybody has a time slot |
| Queue | `Sender.put()`: time, acknowledge, "start recording at cycle N", "stop at cycle N" |

One message takes 13 cycles: **1.7 s** at 128 ms, about 14 bits per second. That is enough, because the message only has to *number* a cycle.
The fine time comes from the edge itself. The cycle number repeats after 35 minutes at 128 ms.

The projector is only ever switched off *earlier* than in normal operation. Power is not touched, and light per cycle can only go down.

## Simulation

Six runs of 192 s each. A device accepts a cycle number after two messages agree.

| Precision of an edge | Edges missed | Messages that arrive | Agreement, median / worst |
|---|---|---|---|
| 0.25 ms | 0 % | 100 % | 3.2 / 3.2 s |
| 0.25 ms | 10 % | 53 % | 4.9 / 6.5 s |
| 0.25 ms | 20 % | 17 % | 13 / 23 s |
| 0.5 ms | 0 % | 62 % | 4.9 / 9.9 s |
| 0.5 ms | 10 % | 28 % | 6.5 / 17 s |
| 0.5 ms | 20 % | 7 % | 25 / 78 s |

One wrong message got past the checksum. No wrong agreement occurred, because two messages must agree.

Simulated errors are random. Real ones will not be: 128 ms is not a multiple of the camera's picture time, so missed edges follow a
pattern, and that may be better or worse.

## Limits

- **One symbol per cycle.** A camera row is exposed for several milliseconds and a picture is taken every 18-33 ms. Blinking faster inside
  one picture would carry more, but it was not tested how sharp such edges stay.
- The receiver needs an edge in every cycle. With depth pictures, edges only show where both projectors overlap; raw infrared is safer.
- The window must be rewritten once per cycle over USB (`OP 0x1B`), outside the time around the switch. Whether that is reliable at 8 per
  second while streaming is unknown.
- A projector that blinks costs depth pictures. Send time only now and then, not all the time.

## Next steps, each needs the Kinects and the owner's OK

1. One Kinect sends, the other records raw infrared: measure precision and missed edges for the five window lengths.
2. Connect `Sender` to `OP 0x1B` and `Receiver` to `detect_optical_strobe_edge_row`.
3. Two PCs: compare with network time.
4. Only if more speed is needed: let the firmware read the window lengths from a small table, so the PC does not have to keep up.
