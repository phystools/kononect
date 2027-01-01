"""Depth from the raw pictures of a Kinect v2 (Kinect for Xbox One), on the PC (`kononect.kinect_v2`).

The v2 sends ten infrared pictures per frame: three light frequencies (80, 16, 120 MHz) at three phase steps each, and one
plain picture. The distance is in the phases, and computing it is the PC's job, so this needs no firmware.

NOT tried on a sensor, there was none. Checked against simulated raw pictures and against libfreenect2's formulas.
The raw format, the calibration layout and the lens formula come from libfreenect2 (Apache 2.0, see CREDITS.md). Finding the
number of whole light periods and combining the frequencies is done differently, by least squares over all candidates.

Nothing here talks to a device. `timing_command` only builds bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct

import numpy as np
from numba import njit, prange

WIDTH, HEIGHT = 512, 424
IMAGES = 10
IMAGE_BYTES = WIDTH * HEIGHT * 11 // 8
RAW_BYTES = IMAGES * IMAGE_BYTES
_FOOTER = struct.Struct("<6I")                      # two magic numbers, time stamp, frame, image number, length; then 32 more words
FOOTER_BYTES = _FOOTER.size + 32 * 4
# Distances in units of 0.625 m, which is where all three frequencies have whole periods: 3, 15 and 2 units
UNIT_M = 0.625
_PERIOD = (3.0, 15.0, 2.0)
_GAIN = (1.322581, 1.0, 1.612903)                   # evens out the three frequencies' brightness
_EMITTER_M = 0.045                                  # from the lens to the infrared lights
_SATURATED = 32767


def _lookup() -> np.ndarray:
    """11-bit code -> signed brightness; finer steps for small values."""
    out = np.zeros(2048, dtype=np.int16)
    y = 0
    for x in range(1024):
        out[x], out[1024 + x] = y, -y
        y += 1 << (x // 128 - (x >= 128))
    out[1024] = _SATURATED
    return out


LOOKUP = _lookup()


class FrameAssembler:
    """Collects the ten pictures of a frame from the USB transfers of the infrared endpoint."""

    def __init__(self) -> None:
        self._part = bytearray()
        self._frame = bytearray(RAW_BYTES)
        self._have = 0
        self._number: int | None = None
        self._ticks = 0
        self.incomplete = 0

    def feed(self, data: bytes) -> tuple[bytes, int, int] | None:
        """One transfer. Returns (raw frame, the sensor's time stamp, frame number) when a frame is complete.

        An empty transfer marks the boundary between pictures.
        """
        if not data:
            self._part.clear()
            return None
        self._part += data
        if len(self._part) < IMAGE_BYTES + FOOTER_BYTES:
            return None
        if len(self._part) > IMAGE_BYTES + FOOTER_BYTES:
            self._part.clear()                       # a picture's end was missed
            return None
        _, _, ticks, number, image, length = _FOOTER.unpack_from(self._part, IMAGE_BYTES)
        if length == IMAGE_BYTES and image < IMAGES:
            if number != self._number:
                self.incomplete += self._have not in (0, (1 << IMAGES) - 1)
                self._number, self._have, self._ticks = number, 0, ticks
            self._frame[image * IMAGE_BYTES:(image + 1) * IMAGE_BYTES] = memoryview(self._part)[:IMAGE_BYTES]
            self._have |= 1 << image
        self._part.clear()
        if self._have == (1 << IMAGES) - 1 and self._number == number:
            self._have = 0
            return bytes(self._frame), self._ticks, number
        return None


@dataclass(frozen=True)
class Lens:
    """The infrared camera's own calibration, as the sensor reports it."""

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0

    @classmethod
    def from_response(cls, data: bytes) -> "Lens":
        """Answer to command 0x22, page 3."""
        fx, fy, _, cx, cy, k1, k2, p1, p2, k3 = struct.unpack_from("<10f", data, 0)
        return cls(fx, fy, cx, cy, k1, k2, k3, p1, p2)

    def rays(self) -> tuple[np.ndarray, np.ndarray]:
        """Undistorted x and y at 1 m distance, per pixel."""
        u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
        xd, yd = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        x, y = xd.copy(), yd.copy()
        for _ in range(25):
            r2 = x * x + y * y
            k = 1.0 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
            x = (xd - self.p2 * (r2 + 2 * x * x) - 2 * self.p1 * x * y) / k
            y = (yd - self.p1 * (r2 + 2 * y * y) - 2 * self.p2 * x * y) / k
        return x.astype(np.float32), y.astype(np.float32)


def phase_offsets(data: bytes) -> np.ndarray:
    """`(3, 424, 512)` start phases in radians from the answer to command 0x22, page 2."""
    n = WIDTH * HEIGHT
    words = np.frombuffer(data, dtype="<u2", count=16 + 3 * (n + 2))
    tables = np.stack([words[16 + i * (n + 2) + 1:][:n] for i in range(3)]).reshape(3, HEIGHT, WIDTH)
    return tables.astype(np.float32) * np.float32(0.000031 * math.pi)


@njit(cache=True, inline="always")
def _value(raw, lookup, base, row, x):
    bit = ((x >> 2) + ((x & 3) << 7)) * 11
    w = base + row * 704 + 2 * (bit >> 4)
    word = np.uint32(raw[w]) | (np.uint32(raw[w + 1]) << 8) | (np.uint32(raw[w + 2]) << 16) | (np.uint32(raw[w + 3]) << 24)
    return lookup[(word >> (bit & 15)) & 2047]


@njit(cache=True, parallel=True, fastmath=True, nogil=True)
def _decode(raw, lookup, cos_sin, rx, slant, sigma_rad, min_light, max_units, misfit, depth, infrared):
    """Per pixel: brightness -> phases -> the distance that all three frequencies agree on -> depth along the optical axis."""
    two_pi = 2.0 * np.pi
    for y in prange(HEIGHT):
        r = np.int64(y)
        row = r if r < 212 else 635 - r                            # the sensor is read from both edges toward the middle
        for x in range(WIDTH):
            depth[y, x] = 0.0
            infrared[y, x] = 0.0
            if x == 0 or x == WIDTH - 1:
                continue
            t0 = t1 = t2 = a0 = a1 = a2 = 0.0
            saturated = False
            for f in range(3):
                a = b = 0.0
                for k in range(3):
                    m = _value(raw, lookup, (3 * f + k) * IMAGE_BYTES, row, x)
                    saturated |= m == _SATURATED
                    a += cos_sin[y, x, f, k, 0] * m
                    b -= cos_sin[y, x, f, k, 1] * m
                p = math.atan2(b, a) / two_pi
                p = p + 1.0 if p < 0.0 else p
                amp = math.sqrt(a * a + b * b) / 1.5
                if f == 0:
                    t0, a0 = 3.0 * p, amp
                elif f == 1:
                    t1, a1 = 15.0 * p, amp
                else:
                    t2, a2 = 2.0 * p, amp
            if saturated:
                infrared[y, x] = 65535.0
                continue
            light = (_GAIN[0] * a0 + _GAIN[1] * a1 + _GAIN[2] * a2) / 3.0
            infrared[y, x] = light
            if light < min_light or a0 < 0.3 * min_light or a1 < 0.3 * min_light or a2 < 0.3 * min_light:
                continue
            # Trust per frequency: the same phase error is a smaller distance for a faster light, and a smaller one in strong light
            w0, w1, w2 = (a0 / 3.0) ** 2, (a1 / 15.0) ** 2, (a2 / 2.0) ** 2
            best, second, at = 1e30, 1e30, 0.0
            n = 0
            while t2 + 2.0 * n < max_units + 1.0:
                l2 = t2 + 2.0 * n
                # Both neighbors in the slower lights: rounding to the nearest is wrong when noise is near half a period
                l0 = t0 + 3.0 * math.floor((l2 - t0) / 3.0 + 0.5)
                l1 = t1 + 15.0 * math.floor((l2 - t1) / 15.0 + 0.5)
                mean = (w0 * l0 + w1 * l1 + w2 * l2) / (w0 + w1 + w2)
                e = w0 * (l0 - mean) ** 2 + w1 * (l1 - mean) ** 2 + w2 * (l2 - mean) ** 2
                if e < best:
                    best, second, at = e, best, mean
                elif e < second:
                    second = e
                n += 1
            # `e` is in (brightness x periods)^2. A right answer leaves only noise; an ambiguous one has a rival
            noise = (sigma_rad / two_pi) ** 2
            if best > misfit * noise or second - best < 9.0 * noise or not 0.0 < at < max_units:
                continue
            way = 2.0 * UNIT_M * at
            z = way * way / (2.0 * (way * slant[y, x] - rx[y, x] * _EMITTER_M))
            depth[y, x] = z if z > 0.0 else 0.0


class DepthDecoder:
    """Raw frame -> depth in metres and infrared, both `(424, 512)` and as the camera sees the room (not mirrored back)."""

    def __init__(self, lens: Lens, offsets: np.ndarray, max_m: float = 8.0, noise: float = 8.0, min_light: float | None = None) -> None:
        """`offsets`: see `phase_offsets`. `max_m`: along the ray. `noise`: of one raw brightness, to be measured on a sensor."""
        self.lens = lens
        self.rx, self.ry = lens.rays()
        self._slant = np.sqrt(self.rx**2 + self.ry**2 + 1.0).astype(np.float32)
        step = np.arange(3, dtype=np.float32) * np.float32(2.0 * math.pi / 3.0)
        angle = step[None, None, None, :] - np.moveaxis(np.asarray(offsets, dtype=np.float32), 0, -1)[..., None]
        self._cos_sin = np.stack([np.cos(angle), np.sin(angle)], axis=-1).astype(np.float32)
        self.max_units = float(max_m) / UNIT_M
        # Error of a phase times its brightness, the same at every brightness
        self._sigma = float(noise) * math.sqrt(2.0 / 3.0)
        self.min_light = 3.5 * float(noise) if min_light is None else float(min_light)

    def decode(self, raw: bytes) -> tuple[np.ndarray, np.ndarray]:
        data = np.frombuffer(raw, dtype=np.uint8)
        if data.size != RAW_BYTES:
            raise ValueError(f"expected {RAW_BYTES} bytes, got {data.size}")
        depth, infrared = np.empty((HEIGHT, WIDTH), np.float32), np.empty((HEIGHT, WIDTH), np.float32)
        # 14 = nearly all right answers, whose misfit follows a chi-square distribution with two degrees of freedom
        _decode(data, LOOKUP, self._cos_sin, self.rx, self._slant, self._sigma, self.min_light, self.max_units, 14.0, depth, infrared)
        return depth, infrared


def timing_command(sequence: int, depth_ticks: int = 0, color_ticks: int = 14400, longer: int = 0) -> bytes:
    """Bytes of command 0x46, which shifts the frame start and stretches the period (ticks of 1/960 ms).

    ONLY BUILDS THEM. Found by reading the firmware, never sent to a sensor: see docs/KINECT_V2_FIRMWARE_RESEARCH.md.
    """
    if not (0 <= depth_ticks <= 33000 and 0 <= color_ticks <= 33000 and 0 <= longer <= 350):
        raise ValueError("outside the range the firmware accepts")
    return struct.pack("<9I", 0x06022009, sequence, 0, 0x46, 0, depth_ticks, color_ticks, longer, 0)


class PhaseLock:
    """Chooses `longer` for a follower, so that its frames start a fixed time after the leader's. One call per measurement."""

    FRAME_MS = 32000 / 960.0                          # the sensor's own period with `longer` = 0
    TICK_MS = 1 / 960.0

    def __init__(self, offset_ms: float = 0.0, middle: int = 100) -> None:
        """Both sensors run `middle` ticks longer than their shortest period, which leaves room in both directions."""
        self.offset_ms, self.middle = float(offset_ms), int(middle)
        self._drift = 0.0

    def update(self, leader_start_ms: float, follower_start_ms: float, frames_since_last: int = 30) -> int:
        period = self.FRAME_MS + self.middle * self.TICK_MS
        late = (follower_start_ms - leader_start_ms - self.offset_ms + period / 2) % period - period / 2
        want = -late / (max(frames_since_last, 1) * self.TICK_MS)        # ticks per frame that would remove it by next time
        if abs(want) < self.middle:
            self._drift += 0.15 * want                                   # the two crystals' lasting difference
        ticks = self.middle + self._drift + 0.5 * want
        return int(round(min(max(ticks, 0), 2 * self.middle)))


__all__ = ["DepthDecoder", "FrameAssembler", "Lens", "PhaseLock", "phase_offsets", "timing_command"]
