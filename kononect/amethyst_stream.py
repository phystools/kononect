"""Sends the skeleton that Studio shows to Amethyst as well (`kononect.amethyst_stream`).

Studio fuses all its cameras; the separate Amethyst tracker sees at most the Kinects, and both cannot use the same camera. So
Studio's skeleton worker hands over its own result, one call per pose. The Amethyst plugin does the rest: it moves the joints from
the moment of the pose to the one Amethyst asks for.
"""
from __future__ import annotations

from dataclasses import replace
import time
from typing import Any, Callable

from amethyst_bridge import AmethystSharedMemoryBridge, DEFAULT_SHM_NAME, read_amethyst_shm_snapshot
from occlusion_tracker_3d import Skeleton3DFrame


def aimed_ahead_s(tracker: Any) -> float:
    """How far after its time stamp a tracker already aims its pose, s. The plugin must not add that time again."""
    return float(getattr(getattr(tracker, "body", None), "ahead_s", 0.0))


class AmethystStream:
    """`publish` never raises: a failing output must not stop the tracking it is attached to."""

    def __init__(self, log: Callable[[str], None] = lambda _msg: None, shm_name: str = DEFAULT_SHM_NAME) -> None:
        self._log = log
        self._name = shm_name
        self._bridge: AmethystSharedMemoryBridge | None = None
        self._retry_at = 0.0
        self._last = 0.0
        self._hz = 30.0

    def publish(self, skel: Skeleton3DFrame, *, mirrored: bool = False, ahead_s: float = 0.0) -> None:
        """Send one pose. `mirrored`: it was tracked in a left-right mirrored picture. `ahead_s`: see `aimed_ahead_s`."""
        now = time.perf_counter()
        if now < self._retry_at:
            return
        try:
            if self._bridge is None:
                self._open(now)
            elif self._bridge.other_producer_alive():
                self._give_way(now)
            if self._bridge is None:
                return
            if 0.0 < now - self._last < 0.5:
                self._hz += 0.1 * (1.0 / (now - self._last) - self._hz)
            self._last = now
            self._bridge.publish(replace(skel, source_mirrored=mirrored, timestamp=skel.timestamp + ahead_s), pose_hz=self._hz, out_hz=self._hz)
        except Exception as exc:
            self._log(f"Amethyst output failed, next try in 10 s: {exc!r}")
            self.close()
            self._retry_at = now + 10.0

    def _open(self, now: float) -> None:
        # Creating the bridge clears the shared page: look first whether the separate tracker is using it
        snap = read_amethyst_shm_snapshot(self._name)
        if snap is not None and snap["seq"] > 0 and 0 <= snap["age_ms"] < 500:
            self._retry_at = now + 1.0
            return
        self._bridge = AmethystSharedMemoryBridge(self._name, tracking_detail="feet")
        self._log("Amethyst output ready")

    def _give_way(self, now: float) -> None:
        # Without close(): that would mark the other tracker's page as offline
        self._log("Another tracker feeds Amethyst, waiting")
        self._bridge.abandon()
        self._bridge = None
        self._retry_at = now + 1.0

    def close(self) -> None:
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None
