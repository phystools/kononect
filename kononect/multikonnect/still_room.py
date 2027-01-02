"""Tells furniture from people by what never moves (`kononect.multikonnect.still_room`).

In a dim room a pose network sees a seated person in an empty gaming chair. No threshold on its confidence separates that from
a real person in bad light. Time does: nobody keeps every limb within a few centimetres for long, a chair always does.

For patches of each Kinect's depth picture this remembers since when the surface has been where it is.
"""
from __future__ import annotations

import numpy as np

from .body_surface import DepthView

_STEP = 8                   # pixels between the watched points


class StillRoom:
    def __init__(self, still_s: float = 4.0) -> None:
        self.still_s = float(still_s)
        self._seen: dict[str, tuple[np.ndarray, np.ndarray]] = {}          # depth, since when

    def observe(self, view: DepthView, now: float) -> None:
        z = view.depth_m[_STEP // 2::_STEP, _STEP // 2::_STEP]
        old = self._seen.get(view.cam_id)
        if old is None:
            self._seen[view.cam_id] = z.copy(), np.full(z.shape, now)
            return
        ref, since = old
        there = z > 0.3
        moved = there & (np.abs(z - ref) > 0.03 + 0.006 * z * z)           # beyond the noise of a 360 Kinect
        ref[moved] = z[moved]
        since[moved] = now
        np.minimum(since, now, out=since)                                 # a replay may start over

    def share(self, views: list[DepthView], joints: np.ndarray, now: float) -> float:
        """Share of the world `joints` that lie on a surface which has not moved for `still_s`. Unseen ones do not count."""
        still = np.zeros(len(joints), dtype=bool)
        seen = np.zeros(len(joints), dtype=bool)
        for v in views:
            old = self._seen.get(v.cam_id)
            if old is None:
                continue
            ref, since = old
            q = v.joints(joints)
            z = np.maximum(q[:, 2], 0.3)
            c = np.floor((v.lens[0] * q[:, 0] / z + v.lens[2]) / _STEP)
            r = np.floor((v.lens[1] * q[:, 1] / z + v.lens[3]) / _STEP)
            ok = np.isfinite(q).all(axis=1) & (q[:, 2] > 0.4) & (c >= 1) & (c < ref.shape[1] - 1) & (r >= 1) & (r < ref.shape[0] - 1)
            for j in np.flatnonzero(ok):
                box = np.s_[int(r[j]) - 1:int(r[j]) + 2, int(c[j]) - 1:int(c[j]) + 2]
                near = np.abs(ref[box] - q[j, 2]) < 0.35
                if near.sum() >= 3:
                    seen[j] = True
                    still[j] |= bool(np.median(now - since[box][near]) >= self.still_s)
        return float(still.sum() / seen.sum()) if seen.sum() >= 3 else 0.0


__all__ = ["StillRoom"]
