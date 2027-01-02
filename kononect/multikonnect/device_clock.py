"""When a picture was really taken (`kononect.multikonnect.device_clock`).

The PC notices a picture when its last USB packet has been handled: late, and by a different amount every time. The cameras
know better. A 360 Kinect puts its chip's clock into the first packet of each color picture (bytes 8-11 of the `RB` header,
lowest byte first, 100.8 MHz with our clock setup; measured on two 1473). Its depth pictures carry zero there, but come at
the steady pace of the same crystal, so their number is a clock too. Every PS3 Eye packet carries a time stamp (`PTS`).
`DeviceClock` learns how such a clock relates to the PC's, `FrameRhythm` applies it to numbered pictures.

It needs no data sheet: rate, offset and direction are measured. Delays can only make a packet late, never early, so the
earliest arrivals show the true relation. If the values do not behave like a clock, it says so and nothing changes.
"""
from __future__ import annotations

from collections import deque
import math
from statistics import median


class DeviceClock:
    """Converts a camera's own 32-bit clock to `time.perf_counter()`. One instance per device; feed it from one thread."""

    WINDOW_S = 12.0             # history that the relation is learned from
    SLICE_S = 0.5               # only the earliest packet of each slice counts
    TRUST_MS = 2.0              # how well the slices must lie on one line

    def __init__(self, bits: int = 32) -> None:
        self._span = 1 << bits
        self._last: int | None = None
        self._high = 0
        self._slices: deque[list[float]] = deque()               # [slice number, ticks, arrival]
        self._t0: float | None = None
        self._tick0 = 0
        self.rate = 0.0                                          # ticks per second
        self._offset = 0.0
        self.error_ms = float("inf")
        self.rejected = 0

    @property
    def valid(self) -> bool:
        return self.error_ms < self.TRUST_MS

    def reset(self) -> None:
        self.__init__(self._span.bit_length() - 1)  # type: ignore[misc]

    def _unwrap(self, ticks: int) -> int:
        """Ticks since the first observation. Color and depth packets mix, so a value may also be a little older than the last."""
        if self._last is None:
            self._last = self._tick0 = ticks
        d = (ticks - self._last) % self._span
        if d >= self._span // 2:
            d -= self._span
        value = self._high + d
        if d > 0:
            self._last, self._high = ticks, value
        return value

    def observe(self, ticks: int, arrived: float) -> float | None:
        """Note a packet, and return when it was stamped, in the PC's time; None while the relation is not known."""
        n = self._unwrap(int(ticks))
        if self._t0 is None:
            self._t0 = arrived
        if self.valid:
            late = arrived - self.when(n)
            if not -0.05 < late < 1.0:                            # device restarted, or stream changed
                self.rejected += 1
                if self.rejected > 20:
                    self.reset()
                    return self.observe(ticks, arrived)
                return None
            if late < -1e-3 * self.TRUST_MS:                       # arrived before it was sent: a wrong stamp, or a new pace
                self.rejected += 1
                if self.rejected > 20:
                    self.reset()
                return None
            self.rejected = 0
        k = math.floor((arrived - self._t0) / self.SLICE_S)
        if self._slices:
            k = max(k, int(self._slices[-1][0]))
        if not self._slices or self._slices[-1][0] != k:
            if len(self._slices) >= 3:
                self._fit()
            self._slices.append([k, float(n), arrived])
            while self._slices and arrived - self._slices[0][2] > self.WINDOW_S:
                self._slices.popleft()
        elif self.rate > 0.0:
            s = self._slices[-1]
            if arrived - n / self.rate < s[2] - s[1] / self.rate:
                s[1], s[2] = float(n), arrived
        return self.when(n) if self.valid else None

    def when(self, n: float) -> float:
        return self._offset + n / self.rate

    def _fit(self) -> None:
        """The line most slices agree on, shifted to the earliest arrival. Single wrong stamps (some chips write them) have no say."""
        s = list(self._slices)
        slopes = [(b[2] - a[2]) / (b[1] - a[1]) for i, a in enumerate(s) for b in s[i + 1:] if b[1] != a[1]]
        slope = median(slopes) if slopes else 0.0                  # s per tick
        # A clock that runs over in under two seconds is none: bytes read in the wrong order look like one, as long as the
        # packets come at regular intervals
        if slope <= 0.0 or s[-1][2] - s[0][2] < 1.0 or self._span * slope < 2.0:
            self.error_ms = float("inf")
            return
        first = self.rate <= 0.0
        self.rate = 1.0 / slope
        r = [x[2] - slope * (x[1] - s[0][1]) for x in s]
        mid = median(r)
        good = [x for x in r if abs(x - mid) < 1e-3 * self.TRUST_MS]
        if first or len(good) < 0.6 * len(r):
            # The first slices could not be chosen as the earliest of their kind yet, because that takes the rate
            self.error_ms = float("inf")
            if first:
                self._slices.clear()
            return
        self._offset = min(good) - slope * s[0][1]
        mean = sum(good) / len(good)
        self.error_ms = 1e3 * math.sqrt(sum((x - mean) ** 2 for x in good) / len(good))


class FrameRhythm:
    """When each picture of a stream began, from its number: a sensor takes its pictures at a steady pace."""

    def __init__(self) -> None:
        self.clock = DeviceClock()
        self._n = 0
        self._lost = 0
        self._arrived = 0.0

    def began(self, arrived: float, lost: int = 0) -> float | None:
        """Call once per picture. `arrived`: its first packet. `lost`: packets lost so far. None while the pace is not known."""
        gap = 1
        if lost != self._lost and self.clock.rate > 0.0:           # whole pictures may be missing
            gap = max(1, round((arrived - self._arrived) * self.clock.rate))
        self._n, self._lost, self._arrived = self._n + gap, lost, arrived
        return self.clock.observe(self._n, arrived)


__all__ = ["DeviceClock", "FrameRhythm"]
