"""The pose at any moment, a thousand times per second or more (`kononect.pose_stream`).

Cameras take 30 to 60 pictures per second, and the tracker needs some milliseconds for each. Between two results the body does not stand
still, and the body model knows how every joint moves. So the tracker does not publish a finished pose but the movement, and whoever needs
a pose computes it for exactly the moment that counts for them, such as when a headset shows its next picture. That takes a few
microseconds and needs neither the tracker nor the GPU, so there is no upper limit to the rate and no process that has to keep up with it.

    from kononect.pose_stream import PoseStream

    stream = PoseStream()                   # the tracker of a running Studio
    pose = stream.pose()                    # now; or stream.pose(time.perf_counter() + 0.011)
    for pose in stream.poses(rate=1000):    # evenly spaced, until you stop
        ...

What lies between two pictures is a prediction. New pictures correct it, which is spread over some milliseconds instead of a jump.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import math
from multiprocessing.shared_memory import SharedMemory
import time

import numpy as np

JOINTS = 26                  # 20 of the skeleton, then big toe, small toe and heel, left and right
NAME = "KononectMovement"
_CATCH_UP_S = 0.006          # in which a correction by new pictures is taken over
_REACH_S = 0.1               # beyond that a movement says nothing any more: stop there
_SLOTS, _HEAD = 4, 64
_NUMBERS = 8 + JOINTS * (4 * 3 + 1)
_SIZE = _HEAD + _SLOTS * _NUMBERS * 8


@dataclass(frozen=True)
class Movement:
    """Where the joints are at the time `at_s`, and how they go on from there. Times are those of `time.perf_counter`."""

    at_s: float
    joints: np.ndarray       # (26, 3) m, world
    speed: np.ndarray        # (26, 3) m/s
    conf: np.ndarray         # (26,)
    active: bool = True
    fading: np.ndarray | None = None         # part of `joints` that vanishes with `fading_s`: an earlier correction that still glides in
    fading_s: float = 0.08
    since_s: float = 0.0     # when it was published
    rest: np.ndarray | None = None           # what it was off from the movement before, at `since_s`

    def joints_at(self, t: float) -> np.ndarray:
        s = min(t - self.at_s, _REACH_S)
        out = self.joints + s * self.speed
        if self.fading is not None and s > 0.0:
            out += (math.exp(-s / self.fading_s) - 1.0) * self.fading
        if self.rest is not None:
            out += math.exp(-max(t - self.since_s, 0.0) / _CATCH_UP_S) * self.rest
        return out


@dataclass(frozen=True)
class Pose:
    t: float
    joints: np.ndarray       # (26, 3) m, world
    conf: np.ndarray         # (26,)
    active: bool
    age_s: float             # since the tracker last published something


class PoseWriter:
    """The tracker's end. There is one; it never waits for readers."""

    def __init__(self, name: str = NAME) -> None:
        try:
            self._mem, self._owner = SharedMemory(name=name, create=True, size=_SIZE), True
        except FileExistsError:                                   # a reader still holds that of an earlier tracker
            self._mem, self._owner = SharedMemory(name=name), False
        self._head, self._slots = _views(self._mem)
        self._serial, self._last = int(self._head[0]), None

    def publish(self, m: Movement) -> Movement:
        """Returns the movement as readers see it: it starts where the one before has arrived."""
        now, last = time.perf_counter(), self._last
        rest = last.joints_at(now) - Movement(m.at_s, m.joints, m.speed, m.conf, fading=m.fading, fading_s=m.fading_s).joints_at(now) if last is not None and last.active and m.active else None
        m = self._last = Movement(m.at_s, m.joints, m.speed, m.conf, m.active, m.fading, m.fading_s, now, rest)
        row, none = self._slots[(self._serial + 1) % _SLOTS], np.zeros((JOINTS, 3))
        row[:5] = self._serial + 1, m.at_s, m.since_s, m.fading_s, m.active
        row[8:] = np.concatenate([np.ravel(a) for a in (m.joints, m.speed, none if m.fading is None else m.fading, none if rest is None else rest, m.conf)])
        self._serial += 1
        self._head[0] = self._serial                              # only now do readers look at it
        return m

    def close(self) -> None:
        self._head = self._slots = None
        self._mem.close()
        if self._owner:
            try:
                self._mem.unlink()
            except FileNotFoundError:
                pass


class PoseStream:
    """A reader's end. There can be any number, in any process on this computer."""

    def __init__(self, name: str = NAME) -> None:
        """Raises `FileNotFoundError` while no tracker is running."""
        self._mem = SharedMemory(name=name)
        self._head, self._slots = _views(self._mem)
        self._at, self._movement = 0, None

    def movement(self) -> Movement | None:
        """The newest one; None before the first."""
        while (n := int(self._head[0])) != self._at:
            row = self._slots[n % _SLOTS].copy()
            if int(self._head[0]) - n >= _SLOTS - 1 or int(row[0]) != n:
                continue                                          # overwritten while it was read
            b = row[8 : 8 + JOINTS * 12].reshape(4, JOINTS, 3)
            self._at, self._movement = n, Movement(row[1], b[0], b[1], row[8 + JOINTS * 12 :], bool(row[4]), b[2], row[3], row[2], b[3])
        return self._movement

    def pose(self, t: float | None = None) -> Pose | None:
        """The pose at `t` by `time.perf_counter`, or now. None before the first picture."""
        m, now = self.movement(), time.perf_counter()
        if m is None:
            return None
        t = now if t is None else t
        return Pose(t, m.joints_at(t), m.conf, m.active and now - m.since_s < 1.0, now - m.since_s)

    def poses(self, rate: float = 1000.0, ahead_s: float = 0.0) -> Iterator[Pose]:
        """A pose every `1 / rate` s, each for the moment `ahead_s` after it is handed out. Moments that were missed are left out."""
        step, due = 1.0 / rate, time.perf_counter()
        while True:
            wait = due - time.perf_counter()
            if wait > 0.0:
                time.sleep(wait)
            p = self.pose(time.perf_counter() + ahead_s)
            if p is not None:
                yield p
            now = time.perf_counter()
            due = due + step if now - due < 5.0 * step else now

    def close(self) -> None:
        self._head = self._slots = None
        self._mem.close()


def _views(mem: SharedMemory) -> tuple[np.ndarray, np.ndarray]:
    return np.ndarray(1, np.int64, mem.buf, 0), np.ndarray((_SLOTS, _NUMBERS), np.float64, mem.buf, _HEAD)


__all__ = ["JOINTS", "Movement", "Pose", "PoseStream", "PoseWriter"]
