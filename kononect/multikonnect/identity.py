"""Left/right identity check for the fused skeleton (`kononect.multikonnect.identity`).

The solver resolves each frame's left/right ambiguity against the previous skeleton, which removes single-frame
flips. On its own that also makes a wrong start permanent: every later, correct detection gets "corrected" to match
the wrong history. This class adds the way back. It accumulates what the cameras' raw labels say and reports the
joint pairs whose history has been contradicted for long enough that the history must be wrong.
"""

from __future__ import annotations

import math

import numpy as np

from .types import CameraObservation

# Shoulders, elbows, wrists, hips, knees, ankles (COCO-17 indices)
LIMB_PAIRS: tuple[tuple[int, int], ...] = ((5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
_HEAD_PAIRS: tuple[tuple[int, int], ...] = ((1, 2), (3, 4))


# (left parent, right parent, left child, right child, default bone length)
_CHAINS: tuple[tuple[int, int, int, int, float], ...] = (
    (5, 6, 7, 8, 0.28), (7, 8, 9, 10, 0.25), (11, 12, 13, 14, 0.43), (13, 14, 15, 16, 0.42),
)


def fix_impossible_limb_labels(
    observations: dict[str, CameraObservation],
    poses_2d: dict[str, np.ndarray],
    joints_world: np.ndarray,
    bone_lengths: dict[int, float],
    min_conf: float = 0.30,
) -> dict[str, np.ndarray]:
    """Exchange left/right joints within one camera where only the exchanged labels fit the bone lengths.

    Pose models sometimes swap just the wrists or ankles and keep doing so for seconds. With two cameras that is a tie
    no vote can settle, but a wrist farther from its elbow than a forearm reaches is impossible. The previous skeleton
    is used only for the person's distance from the camera. Input arrays are never modified.
    """
    out = poses_2d
    for cid, k in poses_2d.items():
        obs = observations.get(cid)
        if obs is None:
            continue
        _, z = obs.extrinsics.project_world(joints_world[:17].astype(np.float64), obs.intrinsics)
        f = float(obs.intrinsics.fx)
        for pl, pr, cl, cr, default in _CHAINS:
            if min(k[pl, 2], k[pr, 2], k[cl, 2], k[cr, 2]) < min_conf:
                continue
            length = max(float(bone_lengths.get(cl, default)), float(bone_lengths.get(cr, default)))
            near = min(float(z[pl]), float(z[pr])) - length   # the limb may point straight at the camera
            if near < 0.30:
                continue
            limit = 1.20 * length * f / near + 10.0
            own = max(math.dist(k[pl, :2], k[cl, :2]), math.dist(k[pr, :2], k[cr, :2]))
            if own <= limit or max(math.dist(k[pl, :2], k[cr, :2]), math.dist(k[pr, :2], k[cl, :2])) > limit:
                continue
            if out is poses_2d:
                out = dict(poses_2d)
            k = k.copy()
            k[[cl, cr]] = k[[cr, cl]]
            out[cid] = k
    return out


class LeftRightIdentityMonitor:
    def __init__(self, *, flip_after_s: float = 0.22, memory_s: float = 0.60, min_conf: float = 0.35) -> None:
        self.flip_after_s = float(flip_after_s)   # time to flip when well-separated cameras agree unanimously
        self.memory_s = float(memory_s)
        self.min_conf = float(min_conf)
        self.score = np.zeros(len(LIMB_PAIRS), dtype=np.float64)
        self.flips = 0

    def reset(self) -> None:
        self.score[:] = 0.0

    def update(
        self,
        observations: dict[str, CameraObservation],
        poses_2d: dict[str, np.ndarray],
        cam_weights: dict[str, float],
        joints_world: np.ndarray,
        dt: float,
    ) -> list[tuple[int, int]]:
        """Return joint pairs of the current skeleton whose left/right labels should be exchanged."""
        num = np.zeros(len(LIMB_PAIRS))
        den = np.zeros(len(LIMB_PAIRS))
        for cid, k in poses_2d.items():
            obs = observations.get(cid)
            w = float(cam_weights.get(cid, 1.0))
            if obs is None or w <= 0.05:
                continue
            uv, z = obs.extrinsics.project_world(joints_world[:17].astype(np.float64), obs.intrinsics)
            f = float(obs.intrinsics.fx)
            for i, (a, b) in enumerate(LIMB_PAIRS):
                c = min(float(k[a, 2]), float(k[b, 2]))
                if c < self.min_conf or z[a] < 0.25 or z[b] < 0.25:
                    continue
                sep = float(np.hypot(*(uv[a] - uv[b])))
                # Side-on, the two joints overlap in the image and say nothing about which is which
                need = 0.09 * f / (0.5 * float(z[a] + z[b]))
                if sep < 0.35 * need:
                    continue
                same = float(np.hypot(*(k[a, :2] - uv[a])) + np.hypot(*(k[b, :2] - uv[b])))
                swap = float(np.hypot(*(k[a, :2] - uv[b])) + np.hypot(*(k[b, :2] - uv[a])))
                s = max(-1.0, min(1.0, (swap - same) / (2.0 * sep)))
                g = w * c * min(1.0, sep / need)
                num[i] += g * s
                den[i] += g
        step = min(max(dt, 0.0), 0.10)
        decay = math.exp(-step / self.memory_s)
        out: list[tuple[int, int]] = []
        for i, pair in enumerate(LIMB_PAIRS):
            # A single weak view counts for less than several strong ones
            vote = num[i] / max(den[i], 0.9) if den[i] > 0.0 else 0.0
            self.score[i] = max(-self.flip_after_s, min(self.flip_after_s, self.score[i] * decay + vote * step))
            if self.score[i] <= -0.75 * self.flip_after_s:
                self.score[i] = 0.25 * self.flip_after_s
                out.append(pair)
        if out:
            self.flips += 1
            if (5, 6) in out:
                out.extend(_HEAD_PAIRS)
        return out


__all__ = ["LIMB_PAIRS", "LeftRightIdentityMonitor", "fix_impossible_limb_labels"]
