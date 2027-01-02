"""Seeing in the dark: a picture for the pose network, drawn from infrared depth (`kononect.multikonnect.dark_view`).

A Kinect lights the scene with its own infrared projector, so its depth does not depend on the room's light at all. Drawn as
if a lamp shone on it, a person in the depth picture looks enough like a person in a photograph for an ordinary pose network
to find shoulders and elbows within about 8 pixels. It is right less often than with a color picture, hence `TRUST`.
How it is drawn matters a lot: 39 to 62 % of all joints within 15 pixels, over about 25 ways of drawing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from kinect_turbo_capture import CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB, T_IR_TO_RGB

from .body_filter import njit

TRUST = 0.85                # factor on the network's confidence in drawn pictures
_LENS = np.array([FX_IR, FY_IR, CX_IR, CY_IR, FX_RGB, FY_RGB, CX_RGB, CY_RGB, *(float(v) for v in T_IR_TO_RGB)], dtype=np.float64)
_EMPTY = 190                # gray value of the background and where there is no reading
_SOFT = 0.6                 # strength of the relief


@njit(cache=True, nogil=True, fastmath=True)
def _half(dep, x0, y0, x1, y1, out):
    """Nearness (1 / m) at half size: the mean of the readings that belong to the nearest surface, small holes filled. 0 = none."""
    h, w = dep.shape
    for y in range(y0, y1):
        for x in range(x0, x1):
            near = 0.0
            for v in range(2 * y, 2 * y + 2):
                for u in range(2 * x, 2 * x + 2):
                    z = dep[v, u]
                    if z > 0.4:
                        near = max(near, 1.0 / z)
            if near == 0.0:
                for v in range(max(2 * y - 4, 0), min(2 * y + 6, h), 2):
                    for u in range(max(2 * x - 4, 0), min(2 * x + 6, w), 2):
                        z = dep[v, u]
                        if z > 0.4:
                            near = max(near, 1.0 / z)
                out[y - y0, x - x0] = near
                continue
            s = n = 0.0
            for v in range(2 * y, 2 * y + 2):
                for u in range(2 * x, 2 * x + 2):
                    z = dep[v, u]
                    if z > 0.4 and near - 1.0 / z < 0.02:
                        s += 1.0 / z
                        n += 1.0
            out[y - y0, x - x0] = s / n


@njit(cache=True, nogil=True, fastmath=True)
def _shade(q, x0, y0, k, half_dcol, person, out):
    """Draw the smoothed nearness `q` (region at x0, y0 of the half-size depth picture) as the color camera would see it."""
    h, w = q.shape
    fx, fy, cx, cy = 0.5 * k[0], 0.5 * k[1], 0.5 * (k[2] - half_dcol) - 0.25, 0.5 * k[3] - 0.25
    g = np.empty((h, w), np.float32)
    for v in range(h):
        for u in range(w):
            if q[v, u] <= 0.0:
                g[v, u] = _EMPTY
                continue
            z = 1.0 / q[v, u]
            if person > 0.0 and not person - 0.9 < z < person + 0.55:
                g[v, u] = _EMPTY                                   # a plain background: noise on the walls distracts the network
                continue
            dx = dy = 0.0
            if 0 < v < h - 1 and 0 < u < w - 1:
                for a, f in ((-1, 1.0), (0, 2.0), (1, 1.0)):
                    l, r, t, b = q[v + a, u - 1], q[v + a, u + 1], q[v - 1, u + a], q[v + 1, u + a]
                    if l > 0.0 and r > 0.0:
                        dx += f * (1.0 / r - 1.0 / l)
                    if t > 0.0 and b > 0.0:
                        dy += f * (1.0 / b - 1.0 / t)
            nx, ny = _SOFT * dx / 8.0 * fx / z, _SOFT * dy / 8.0 * fy / z
            light = max((0.30 * nx - 0.50 * ny + 0.81) / math.sqrt(nx * nx + ny * ny + 1.0), 0.0)        # a lamp above, near the camera
            g[v, u] = 255.0 * (0.18 + 0.72 * light) * min(max(1.25 - 0.22 * z, 0.35), 1.0)
    oh, ow = out.shape[:2]
    z = person if person > 0.0 else 2.0
    for y in range(max(0, y0 - 8), min(oh, y0 + h + 8)):
        rv = (2.0 * y + 0.5 - k[7]) / k[5]
        for x in range(max(0, x0 - 20), min(ow, x0 + w + 20)):
            ru = (2.0 * x + 0.5 - k[6]) / k[4]
            fu = fv = -1.0
            for _ in range(2):                                     # the distance along this line of sight; neighbours are a good guess
                i = 1.0 / max(z - k[10], 0.3)
                fu, fv = (ru * z - k[8]) * i * fx + cx - x0, (rv * z - k[9]) * i * fy + cy - y0
                a, b = int(fu + 0.5), int(fv + 0.5)
                if not (0 <= a < w and 0 <= b < h) or q[b, a] <= 0.0:
                    break
                z = 1.0 / q[b, a] + k[10]
            a, b = int(math.floor(fu)), int(math.floor(fv))
            if not (0 <= a < w - 1 and 0 <= b < h - 1):
                continue
            fu, fv = fu - a, fv - b
            c = (1.0 - fv) * ((1.0 - fu) * g[b, a] + fu * g[b, a + 1]) + fv * ((1.0 - fu) * g[b + 1, a] + fu * g[b + 1, a + 1])
            out[y, x, 0] = out[y, x, 1] = out[y, x, 2] = np.uint8(min(max(c, 0.0), 255.0))


def draw(depth_m: np.ndarray, dcol: int = 0, box: tuple[float, float, float, float] | None = None, person_m: float | None = None) -> np.ndarray:
    """A registered depth picture as a 320x240 BGR picture from the color camera's place.

    Half size is as much as the pose network takes in of a person. `box` (x0, y0, x1, y1 in 640x480): draw only there.
    `person_m`: about how far away the person is; the rest of the room then becomes a plain background.
    """
    out = np.full((240, 320, 3), _EMPTY, np.uint8)
    x0, y0, x1, y1 = (0, 0, 320, 240) if box is None else (max(0, int(box[0] / 2) - 16), max(0, int(box[1] / 2) - 8), min(320, int(box[2] / 2) + 16), min(240, int(box[3] / 2) + 8))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return out
    q = np.empty((y1 - y0, x1 - x0), np.float32)
    _half(np.ascontiguousarray(depth_m, dtype=np.float32), x0, y0, x1, y1, q)
    # Steps of the sensor would cover everything with ripples once it is shaded. The range (1 / m) keeps outlines sharp.
    q = cv2.bilateralFilter(q, 9, 0.02, 2.4)
    _shade(q, x0, y0, _LENS, 0.5 * dcol, person_m or 0.0, out)
    return out


def is_black(rgb: np.ndarray) -> bool:
    small = rgb[::24, ::24]
    return float(small.mean()) < 12.0 and float(np.percentile(small, 98)) < 48.0


@dataclass
class ColorWatch:
    """Decides for one camera whether its color picture is of any use, and looks again now and then while it is not."""

    PROBE_S: float = 1.0
    PATIENCE_S: float = 0.4
    useless: bool = False
    _bad_since: float | None = None
    _probe_at: float = -1e9
    _probing: bool = False
    history: list[float] = field(default_factory=list)

    def use_color(self, rgb: np.ndarray, now: float) -> bool:
        if is_black(rgb):
            self.useless, self._bad_since, self._probing = True, None, False
            return False
        if not self.useless:
            return True
        self._probing = now >= self._probe_at or now < self._probe_at - 10.0 * self.PROBE_S
        if self._probing:
            self._probe_at = now + self.PROBE_S
        return self._probing

    def judge(self, right: float, expected: bool, now: float) -> None:
        """`right`: mean probability that the color picture's detections are right; `expected`: the person should be in view."""
        if self.useless:
            if self._probing and right > 0.5:
                self.useless, self._bad_since = False, None
            return
        if right > 0.25 or not expected:
            self._bad_since = None
        elif self._bad_since is None or now < self._bad_since:
            self._bad_since = now
        elif now - self._bad_since > self.PATIENCE_S:
            self.useless, self._probe_at = True, now + self.PROBE_S


__all__ = ["ColorWatch", "TRUST", "draw", "is_black"]
