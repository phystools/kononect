"""Sleeping while the GPU computes (`kononect.gpu_nap`).

The fastest way to learn that the GPU has finished is to ask all the time, and that is what drivers do: the thread costs as much as if it were
computing itself. But the same network takes the same time again. So sleep until shortly before the expected end, and only then ask.

How long the work takes is learned only from times when nobody slept. On a busy computer a sleeping thread wakes up late, and whoever took that
for the GPU's time would sleep longer and longer.
"""
from __future__ import annotations

from collections import deque
import time
from typing import Any

_MARGIN_S = 0.0012           # how long before the expected end the thread is awake again; Windows wakes it up to 1 ms late
_LONGEST_S = 0.012           # never sleep longer, whatever was learned
_LOOK_EVERY = 16             # this often the thread stays awake to see how long it takes now


class GpuNap:
    def __init__(self) -> None:
        self._looks: dict[Any, deque[float]] = {}                 # the last times from launch to result, without sleep, per kind of work
        self._takes: dict[Any, float] = {}
        self._count: dict[Any, int] = {}

    def sleep(self, kind: Any, launched: float) -> float:
        """Call this before waiting for the GPU. Returns what `woke_up` needs."""
        n = self._count[kind] = self._count.get(kind, -1) + 1
        rest = min(self._takes.get(kind, 0.0) - _MARGIN_S - (time.perf_counter() - launched), _LONGEST_S)
        if n < 3 or n % _LOOK_EVERY == 0 or rest < 0.0005:
            return -time.perf_counter()
        time.sleep(rest)
        return time.perf_counter()

    def woke_up(self, kind: Any, launched: float, before: float) -> None:
        """Call this right after waiting for the GPU."""
        now = time.perf_counter()
        if before < 0.0:
            if now + before > 0.00015:                             # it was still busy, so this is when it finished
                looks = self._looks.setdefault(kind, deque(maxlen=3))
                looks.append(now - launched)
                self._takes[kind] = min(looks)
        elif now - before < 0.0003:                                # it had finished before: less to do than expected, or woken up late
            self._takes[kind] *= 0.8


__all__ = ["GpuNap"]
