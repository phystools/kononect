"""How late each camera really is, learned from motion (`kononect.multikonnect.time_offsets`).

A picture's time stamp says when the PC or the chip counted it, not when its light was collected. In between lie half the
exposure, the read-out, the camera's own processing and the driver. That differs by camera and changes with the light, from a
few ms for a PS3 Eye to a tenth of a second for some webcams.

Two cameras that look at the same moving joint give it away. At one moment, both lines of sight meet. If one picture is
older than it says, they miss each other by the delay times the joint's speed, to one side when it moves one way and to the
other when it moves back; an error of the calibration does not change sides like that. So the delay between two cameras is a
plain regression of that gap on its speed. No body model takes part: it would have followed the late camera already, and
hide most of what is to be measured.

Only differences between cameras can be seen, so the mean of all color cameras stays zero. A depth picture is compared with
the body model instead, whose own lag (what all color cameras show in common) is taken off.
"""
from __future__ import annotations

from collections import deque
import math
import sys

import numpy as np

try:
    from numba import njit
except ImportError as _exc:  # pragma: no cover
    print(f"[Kononect] WARNING: Numba is not usable ({_exc}). Learning camera delays runs slowly without it.", file=sys.stderr, flush=True)

    def njit(*a, **k):  # type: ignore[misc]
        return a[0] if a and callable(a[0]) else (lambda f: f)

LIMIT_S = 0.15               # webcams can be this late
_KEEP = 9                    # pictures per camera; enough to look a picture up that is LIMIT_S off
_START = 15.0                # m^2/s^2, summed over joints and pictures: motion seen before steps count in full
_MEMORY = 500.0              # the same unit: a few minutes of walking about
_ERR_M = 0.04                # lines of sight that miss each other by more than a few of these have other reasons
_SLOW = 0.15                 # m/s; slower joints show noise only
_SURE = 0.35                 # m/s that each of two cameras must see by itself: detection noise alone looks like 0.2 m/s


@njit(cache=True)
def _at(ts, xy, conf, roll, k, t):
    """Joint `k` of one camera at time `t`: position, velocity (0 if unknown). `ts`: picture times, oldest first."""
    for i in range(ts.shape[0] - 2, 0, -1):
        a, b = ts[i] + roll[i, k], ts[i + 1] + roll[i + 1, k]
        if a <= t <= b and b - a < 0.12 and conf[i, k] >= 0.5 and conf[i + 1, k] >= 0.5:
            p = ts[i - 1] + roll[i - 1, k]
            if conf[i - 1, k] < 0.5 or a - p > 0.12 or a - p < 1e-3:
                return False, 0.0, 0.0, 0.0, 0.0
            w = (t - a) / (b - a)
            vx, vy = (xy[i + 1, k, 0] - xy[i - 1, k, 0]) / (b - p), (xy[i + 1, k, 1] - xy[i - 1, k, 1]) / (b - p)
            return True, xy[i, k, 0] * (1 - w) + xy[i + 1, k, 0] * w, xy[i, k, 1] * (1 - w) + xy[i + 1, k, 1] * w, vx, vy
    return False, 0.0, 0.0, 0.0, 0.0


@njit(cache=True)
def _gap(t, ta, xa, ca, ra, tb, xb, cb, rb, F, Rab, tab):
    """Regression sums of the gap between two cameras' lines of sight on its speed: (delay of a minus b) x motion, motion."""
    hit = mot = 0.0
    la, lb = np.empty(3), np.empty(3)
    for k in range(xa.shape[1]):
        oa, ax, ay, avx, avy = _at(ta, xa, ca, ra, k, t)
        if not oa:
            continue
        ob, bx, by, bvx, bvy = _at(tb, xb, cb, rb, k, t)
        if not ob:
            continue
        for i in range(3):
            lb[i] = F[i, 0] * ax + F[i, 1] * ay + F[i, 2]          # line of a's ray in b's picture
            la[i] = F[0, i] * bx + F[1, i] * by + F[2, i]          # line of b's ray in a's picture
        e = bx * lb[0] + by * lb[1] + lb[2]
        n2 = lb[0] * lb[0] + lb[1] * lb[1] + la[0] * la[0] + la[1] * la[1]
        if n2 < 1e-9:
            continue
        # Distance from camera b, by intersecting the two lines of sight
        dx, dy, dz = Rab[0, 0] * ax + Rab[0, 1] * ay + Rab[0, 2], Rab[1, 0] * ax + Rab[1, 1] * ay + Rab[1, 2], Rab[2, 0] * ax + Rab[2, 1] * ay + Rab[2, 2]
        cx, cy, cz = dy - by * dz, bx * dz - dx, dx * by - dy * bx  # d x (bx, by, 1)
        mx, my, mz = tab[1] - by * tab[2], bx * tab[2] - tab[0], tab[0] * by - tab[1] * bx
        c2 = cx * cx + cy * cy + cz * cz
        if c2 < 0.03:
            continue                                               # almost the same line, or exactly opposite: no depth from it
        za = -(mx * cx + my * cy + mz * cz) / c2
        zb = za * dz + tab[2]
        if not (0.5 < za < 7.0 and 0.5 < zb < 7.0):
            continue
        s = math.sqrt(za * zb / n2)                                # to meters, roughly
        # The gap stays 0 while both cameras follow the joint, so both pictures tell its speed, with opposite signs
        ga, gb = s * (la[0] * avx + la[1] * avy), -s * (lb[0] * bvx + lb[1] * bvy)
        g = 0.5 * (ga + gb)
        if min(abs(ga), abs(gb)) < _SURE or ga * gb < 0.0 or abs(g) > 8.0:
            continue
        e *= s
        w = 1.0 / (1.0 + (e / (3.0 * _ERR_M)) ** 2)
        hit -= w * e * g
        mot += w * g * g
    return hit, mot


class _Track:
    def __init__(self) -> None:
        self.ts: deque[float] = deque(maxlen=_KEEP)
        self.xy: deque[np.ndarray] = deque(maxlen=_KEEP)
        self.conf: deque[np.ndarray] = deque(maxlen=_KEEP)
        self.roll: deque[np.ndarray] = deque(maxlen=_KEEP)
        self.R, self.t = np.eye(3), np.zeros(3)

    def arrays(self, late: float):
        return np.array(self.ts) - late, np.array(self.xy), np.array(self.conf), np.array(self.roll)


class TimeOffsets:
    """`color[name]` and `depth[name]`: seconds to add to the age of that camera's picture."""

    def __init__(self) -> None:
        self.color: dict[str, float] = {}
        self.depth: dict[str, float] = {}
        self._motion: dict[tuple[str, str], float] = {}          # how much motion each value rests on
        self._tracks: dict[str, _Track] = {}

    def forget_motion(self) -> None:
        """The person was lost: do not connect the pictures before and after."""
        self._tracks.clear()

    def see(self, name: str, ts: float, R: np.ndarray, t: np.ndarray, xyn: np.ndarray, conf: np.ndarray, roll: np.ndarray) -> None:
        """Detections of one picture. `ts`: its time stamp. `roll`: how long after it each joint's row was taken."""
        tr = self._tracks.setdefault(name, _Track())
        if tr.ts and ts <= tr.ts[-1] + 1e-4:
            return
        if tr.ts and ts - tr.ts[-1] > 0.5:
            tr = self._tracks[name] = _Track()
        tr.ts.append(float(ts))
        tr.xy.append(np.asarray(xyn, dtype=np.float64))
        tr.conf.append(np.asarray(conf, dtype=np.float64))
        tr.roll.append(np.asarray(roll, dtype=np.float64))
        tr.R, tr.t = np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64)

    def compare(self, now: float) -> None:
        """One look at all pairs of cameras, at a moment that all of them have pictures around."""
        ready = [(n, tr) for n, tr in self._tracks.items() if len(tr.ts) >= 4 and now - tr.ts[-1] < 0.2]
        if len(ready) < 2:
            return
        data = {n: (*tr.arrays(self.color.get(n, 0.0)), tr) for n, tr in ready}
        t = min(d[0][-2] for d in data.values())
        names = list(data)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                A, B = data[a], data[b]
                Rab = B[4].R @ A[4].R.T                            # camera a -> camera b
                tab = B[4].t - Rab @ A[4].t
                if float(tab @ tab) < 0.15**2:
                    continue                                       # side by side: the gap says nothing
                T = np.array([[0.0, -tab[2], tab[1]], [tab[2], 0.0, -tab[0]], [-tab[1], tab[0], 0.0]])
                hit, mot = _gap(t, A[0], A[1], A[2], A[3], B[0], B[1], B[2], B[3], T @ Rab, Rab, tab)
                if mot <= 0.0:
                    continue
                key = (a, b) if a < b else (b, a)
                seen = self._motion[key] = min(self._motion.get(key, 0.0) + mot, _MEMORY)
                step = hit / (seen + _START)
                self.color[a] = float(np.clip(self.color.get(a, 0.0) + 0.5 * step, -LIMIT_S, LIMIT_S))
                self.color[b] = float(np.clip(self.color.get(b, 0.0) - 0.5 * step, -LIMIT_S, LIMIT_S))
        if self.color:
            mean = sum(self.color.values()) / len(self.color)
            for n in self.color:
                self.color[n] -= mean

    def see_depth(self, names: list[str], res_xy: np.ndarray, vel_xy: np.ndarray, w_xy: np.ndarray,
                  res_z: np.ndarray, vel_z: np.ndarray, w_z: np.ndarray) -> None:
        """Residuals (seen minus body model) and velocities in meters across and along each camera's line of sight.

        Shapes `(cameras, joints, 2)` and `(cameras, joints)`.
        """
        w = w_xy / (1.0 + (res_xy**2).sum(axis=2) / (3.0 * _ERR_M) ** 2)
        total = float((w * (vel_xy**2).sum(axis=2)).sum())
        if total < 1e-3:
            return
        common = -float((w * (res_xy * vel_xy).sum(axis=2)).sum()) / total
        # The body model follows depth noise a little, so the speed of a resting joint agrees with it and looks like a delay
        wz = np.where(np.abs(vel_z) > _SLOW, w_z, 0.0) / (1.0 + (res_z / (3.0 * _ERR_M)) ** 2)
        late, motion = -(wz * res_z * vel_z).sum(axis=1), (wz * vel_z**2).sum(axis=1)
        for n, h, m in zip(names, late, motion):
            if n and m > 0.0:
                seen = self._motion[n, "depth"] = min(self._motion.get((n, "depth"), 0.0) + float(m), _MEMORY)
                self.depth[n] = float(np.clip(self.depth.get(n, 0.0) + (h - common * m) / (0.5 * seen + _START), -LIMIT_S, LIMIT_S))


__all__ = ["LIMIT_S", "TimeOffsets"]
