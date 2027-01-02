"""Depth pictures in step with color pictures (`kononect.multikonnect.picture_pace`).

A 360 Kinect takes both with two sensors that run freely: about 32.8 ms per color picture and 34.9 ms per depth picture in
the two-Kinect setup. So their distance in time wanders through everything from 0 to 17 ms, and depth edges hang behind a
moving arm or lead it.

The exposure of the infrared sensor, counted in lines of 18.14 us, decides how long its picture takes. Both sensors run from
one crystal, so the right number of lines keeps them in step for good: 32.833 ms are 1808.7 lines and one more. One line
more or less moves depth against color by 18 us per picture, which brings the two together and holds them there.

`PicturePace` is the controller. It only calculates; the capture code writes the register. With firmware v5 the
fraction goes to the Kinect, which mixes the two line counts itself. Without, the PC changes the count a few times per second.
"""
from __future__ import annotations

import math

import numpy as np

LINE_S = 1524 / 84e6          # 84 MHz pixel clock; measured: 1001 lines -> 55.1 pictures/s, 1921 lines -> 34.85 ms
_REACH_S = 4.0                # an error is worked off in about this time
_MAX_TRIM = 24                # lines; keeps exposure and brightness nearly the same meanwhile
_LEARN_S = 15.0               # the crystal is some 50 ppm off its nominal rate, 0.1 lines: learned in about this time


def rhythm(times: np.ndarray, newest: int) -> tuple[float, float] | None:
    """When the last of these pictures came by the clockwork behind them, and s per picture. `newest`: how many pictures back to look.

    Lost pictures count, so after a pause there may be too few left to say anything: then None.
    """
    t = np.asarray(times, dtype=np.float64)
    if len(t) < 2:
        return None
    gaps = np.diff(t)
    usual = float(np.median(gaps))
    if not usual > 1e-4:                                       # several with the same time stamp
        return None
    n = np.concatenate([[0.0], np.cumsum(np.maximum(1.0, np.rint(gaps / usual)))])
    k = n > n[-1] - newest
    if int(k.sum()) < 6:
        return None
    x, y = n[k] - n[-1], t[k] - t[-1]
    dx = x - x.mean()
    per = float(dx @ y / (dx @ dx))
    return float(t[-1] + y.mean() - per * x.mean()), per


class PicturePace:
    def __init__(self, lines: int, rows: int = 976, offset_s: float = 0.0) -> None:
        """`lines`: the exposure that the user chose. `offset_s`: how long after color's middle depth's middle shall be."""
        self.wanted = int(lines)
        self.rows = int(rows)
        self.offset_s = float(offset_s)
        self.error_s: float | None = None
        self._rest = 0.0
        self._crystal = 0.0                                    # lines
        self.ratio: tuple[int, int] | None = None             # depth pictures per color pictures

    def _choose(self, color_s: float, line_s: float) -> tuple[int, int] | None:
        """The simple ratio whose exposure is closest to the chosen one, if one is near enough."""
        best = None
        for n_color in (1, 2):
            for n_depth in (1, 2, 3):
                if math.gcd(n_color, n_depth) > 1:
                    continue
                lines = color_s * n_color / n_depth / line_s - 1.0
                if lines < self.rows + 16:                     # the sensor cannot be faster than its rows
                    continue
                off = abs(math.log(lines / self.wanted))
                if off < 0.15 and (best is None or off < best[0]):
                    best = (off, (n_depth, n_color))
        return best[1] if best else None

    def update(self, color_at: float, color_s: float, depth_at: float, depth_s: float, since_s: float, line_s: float = LINE_S) -> float | None:
        """Lines for the next pictures, with fraction; None if no simple ratio is near the chosen exposure.

        `color_at`, `depth_at`: middle of the newest picture of each. `color_s`, `depth_s`: time per picture. `since_s`: s since the last call.
        """
        self.ratio = self._choose(color_s, line_s)
        if self.ratio is None:
            self.error_s = None
            return None
        n_depth, n_color = self.ratio
        period = color_s * n_color / n_depth
        grid = color_s / n_depth                               # depth pictures may fall on any of these moments
        e = (depth_at - color_at - self.offset_s) % grid
        self.error_s = e - grid if e > 0.5 * grid else e       # positive: depth is late
        trim = -self.error_s / _REACH_S * period / line_s
        if abs(trim) < 1.0:                                    # in step but for a little: what remains is the crystal
            self._crystal = min(max(self._crystal + trim * min(since_s, 1.0) / _LEARN_S, -2.0), 2.0)
        return period / line_s - 1.0 + self._crystal + min(max(trim, -_MAX_TRIM), _MAX_TRIM)

    def whole(self, lines: float) -> int:
        """For firmware without fractions: what is rounded off now is made up for next time."""
        n = round(lines + self._rest)
        self._rest = min(max(lines + self._rest - n, -1.0), 1.0)
        return int(n)


__all__ = ["LINE_S", "PicturePace", "rhythm"]
