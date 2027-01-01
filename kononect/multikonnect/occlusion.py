"""Per-camera joint visibility and kinematic recovery of joints no camera can see (`kononect.multikonnect.occlusion`).

A 2D pose model returns a confident position for a leg behind a desk too. This module checks every joint against
each camera's frame and measured depth, so that such guesses are not reported as VISIBLE. Limb joints nobody sees are then posed by two-bone IK from the joints that are seen, aiming at the last known
position and steering clear of space that a depth camera can see is empty.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from kinect_turbo_capture import CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB, T_IR_TO_RGB

from ..ik_solver import solve_2bone_swivel_ik
from .biomechanics import estimate_body_forward
from .types import CameraObservation

SEEN, HIDDEN, OUT_OF_FRAME, UNKNOWN = 1, 0, -1, -2

_ARMS = ((5, 7, 9), (6, 8, 10))
_LEGS = ((11, 13, 15), (12, 14, 16))
_ANKLE_ABOVE_FLOOR = 0.055
_SIGHT_GAP_M = np.full(17, 0.15)  # limb thickness plus noise; the torso joints sit deeper inside the body
_SIGHT_GAP_M[[5, 6, 11, 12]] = 0.25
_FREE_GAP_M = 0.22         # surface this much farther means the joint is not there
_dy, _dx = (a.ravel().astype(np.float64) for a in np.mgrid[-1:2, -1:2])


def depth_at_world_points(obs: CameraObservation, pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(in_rgb_frame, expected_z, measured_z)` of world points in a camera; `measured_z` is NaN without depth."""
    uv, z = obs.extrinsics.project_world(np.asarray(pts_w, dtype=np.float64), obs.intrinsics)
    w, h = float(obs.intrinsics.width), float(obs.intrinsics.height)
    u, v = uv[:, 0], uv[:, 1]
    ok = (z > 0.25) & np.isfinite(u) & np.isfinite(v)
    inside = ok & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    meas = np.full(len(z), np.nan)
    d = obs.depth_m
    if d is None or d.size == 0 or not inside.any():
        return inside, z, meas
    dh, dw = d.shape[:2]
    if obs.depth_is_kinect_ir:
        zz = np.maximum(z, 0.28)
        ur = (dw - 1.0 - u) if obs.flip_depth_x else u
        z_ir = np.maximum(zz - float(T_IR_TO_RGB[2]), 0.25)
        ui = ((ur - CX_RGB) * zz / FX_RGB - float(T_IR_TO_RGB[0])) * FX_IR / z_ir + CX_IR - 0.5 * float(obs.dcol)
        vi = ((v - CY_RGB) * zz / FY_RGB - float(T_IR_TO_RGB[1])) * FY_IR / z_ir + CY_IR
        if obs.flip_depth_x:
            ui = dw - 1.0 - ui
    else:
        ui, vi = u * dw / w, v * dh / h
    k = np.nonzero(inside)[0]
    step = max(1.0, 3.0 * dw / 640.0)
    px = np.rint(ui[k, None] + step * _dx).astype(np.int64)
    py = np.rint(vi[k, None] + step * _dy).astype(np.int64)
    good = (px >= 0) & (px < dw) & (py >= 0) & (py < dh)
    s = np.where(good, d[np.clip(py, 0, dh - 1), np.clip(px, 0, dw - 1)], 0.0).astype(np.float64)
    s[(s < 0.30) | (s > 6.5)] = np.nan
    n = np.isfinite(s).sum(axis=1)
    k2 = k[n >= 3]
    if k2.size:
        srt = np.sort(s[n >= 3], axis=1)  # NaN sorts last
        meas[k2] = srt[np.arange(k2.size), (n[n >= 3] - 1) // 2]
    return inside, z, meas


def with_shared_depth(observations: dict[str, CameraObservation], stride: int = 7) -> dict[str, CameraObservation]:
    """Give RGB-only cameras a coarse depth map made from what the depth cameras see.

    A webcam cannot tell that the desk in its view hides the legs. A Kinect that sees the same desk can.
    The maps are for visibility tests only, never for measuring joints.
    """
    rgb_only = [o for o in observations.values() if o.depth_m is None or o.depth_m.size == 0]
    if not rgb_only:
        return observations
    clouds = [_depth_to_world(o, stride) for o in observations.values() if o.depth_m is not None and o.depth_m.size > 0]
    if not clouds:
        return observations
    cloud = np.concatenate(clouds)
    out = dict(observations)
    gw, gh = 64, 48
    for o in rgb_only:
        uv, z = o.extrinsics.project_world(cloud, o.intrinsics)
        gx = np.floor(uv[:, 0] * gw / o.intrinsics.width)
        gy = np.floor(uv[:, 1] * gh / o.intrinsics.height)
        ok = (z > 0.3) & (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
        flat = np.full(gw * gh, np.inf, dtype=np.float32)
        np.minimum.at(flat, gy[ok].astype(np.int64) * gw + gx[ok].astype(np.int64), z[ok].astype(np.float32))
        flat[~np.isfinite(flat)] = 0.0
        out[o.cam_id] = replace(o, depth_m=flat.reshape(gh, gw), depth_is_kinect_ir=False)
    return out


def _depth_to_world(obs: CameraObservation, stride: int) -> np.ndarray:
    d = obs.depth_m
    assert d is not None
    dh, dw = d.shape[:2]
    vi, ui = np.mgrid[stride // 2 : dh : stride, stride // 2 : dw : stride]
    z = d[vi, ui].astype(np.float64)
    ok = (z > 0.35) & (z < 5.5)
    ui, vi, z = ui[ok].astype(np.float64), vi[ok].astype(np.float64), z[ok]
    i = obs.intrinsics
    if obs.depth_is_kinect_ir:
        if obs.flip_depth_x:
            ui = dw - 1.0 - ui
        x = (ui + 0.5 * float(obs.dcol) - CX_IR) * z / FX_IR + float(T_IR_TO_RGB[0])
        y = (vi - CY_IR) * z / FY_IR + float(T_IR_TO_RGB[1])
        z = z + float(T_IR_TO_RGB[2])
        u, v = x * FX_RGB / z + CX_RGB, y * FY_RGB / z + CY_RGB
        if obs.flip_depth_x:
            u = dw - 1.0 - u
    else:
        u, v = ui * i.width / dw, vi * i.height / dh
    cam = np.stack([(u - i.cx) * z / i.fx, (v - i.cy) * z / i.fy, z], axis=1)
    return obs.extrinsics.cam_to_world(cam)


def drop_out_of_frame(observations: dict[str, CameraObservation], poses_2d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Zero the confidence of joints that a pose model placed outside the picture or on its border.

    Pose models complete a cropped body and can be quite sure about it, but every camera completes it differently.
    """
    out = poses_2d
    for cid, k in poses_2d.items():
        obs = observations.get(cid)
        if obs is None or k is None:
            continue
        w, h = float(obs.intrinsics.width), float(obs.intrinsics.height)
        m = 0.006 * w
        bad = (k[:17, 0] < m) | (k[:17, 0] > w - m) | (k[:17, 1] < m) | (k[:17, 1] > h - m)
        if (bad & (k[:17, 2] > 0.0)).any():
            if out is poses_2d:
                out = dict(poses_2d)
            k = k.copy()
            k[:17, 2][bad] = 0.0
            out[cid] = k
    return out


def classify_visibility(
    observations: dict[str, CameraObservation], poses_2d: dict[str, np.ndarray], joints_world: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`(seen, tracked)`, both `(17,)` bool.

    `seen`: at least one physical camera has a clear line of sight to the joint. `tracked`: a camera is at least sure
    of its 2D position, for example a leg behind the other leg, so it needs no prediction.
    """
    seen = np.zeros(17, dtype=bool)
    tracked = np.zeros(17, dtype=bool)
    for cid, obs in observations.items():
        inside, z, meas = depth_at_world_points(obs, joints_world[:17])
        k = poses_2d.get(cid)
        has_d = np.isfinite(meas)
        clear = has_d & (meas > z - _SIGHT_GAP_M) & (meas < z + 0.30)
        if k is None:
            seen |= clear
        else:
            # No depth here (webcam, or a hole): trust the pose model when it is sure and agrees with the 3D joint
            uv, _ = obs.extrinsics.project_world(joints_world[:17].astype(np.float64), obs.intrinsics)
            err = np.hypot(k[:17, 0] - uv[:, 0], k[:17, 1] - uv[:, 1]) * np.maximum(z, 0.3) / obs.intrinsics.fx
            # Depth alone is no proof: a coat or the other leg can be at the same distance
            seen |= clear & (k[:17, 2] >= 0.30) & (err < 0.20)
            sure = inside & (k[:17, 2] >= 0.55) & (err < 0.10)
            seen |= sure & ~has_d
            tracked |= sure
    return seen, tracked | seen


class HiddenLimbSolver:
    """Keeps the arms and legs that no camera sees in a plausible, steady pose."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._hidden_s = np.zeros(17)
        self._arm_local: dict[int, np.ndarray] = {}   # wrist offset from the shoulder, in body axes
        self._foot_world: dict[int, np.ndarray] = {}  # last foothold
        self.trust = np.ones(17)                      # 1 = measured, 0 = predicted, in between while changing over
        self._out: np.ndarray | None = None           # last pose returned

    def update_trust(self, tracked: np.ndarray, dt: float) -> np.ndarray:
        """Let go of a lost joint within 0.15 s, take a found one back over 0.3 s, so that flicker cannot make it jump."""
        dt = float(min(max(dt, 1e-3), 0.10))
        self.trust = np.clip(self.trust + np.where(tracked[:17], dt / 0.30, -dt / 0.15), 0.0, 1.0)
        return self.trust

    def apply(
        self,
        pos: np.ndarray,
        seen: np.ndarray,
        observations: dict[str, CameraObservation],
        bone_lengths: dict[int, float],
        floor_y: float | None,
        dt: float,
    ) -> list[int]:
        """Update unseen elbows, wrists, knees and ankles of `pos` in place and return their indices.

        `seen` marks joints to leave alone. With `update_trust` in use, pass `trust >= 1`: joints that are changing
        over are then mixed from the measured and the predicted position.
        """
        measured = pos[:17].astype(np.float64)
        p = measured.copy()
        if self._out is not None:
            p[7:17][~seen[7:17]] = self._out[7:17][~seen[7:17]]
            p[11:13] = measured[11:13]
        dt = float(min(max(dt, 1e-3), 0.10))
        self._hidden_s = np.where(seen[:17], 0.0, self._hidden_s + dt)
        left = (p[5] - p[6]) + (p[11] - p[12])
        left[1] = 0.0
        n = float(np.linalg.norm(left))
        if n < 0.08:
            return []
        left /= n
        _, _, fwd = estimate_body_forward(pos, np.ones(len(pos), dtype=bool))
        fwd = np.array([float(fwd[0]), 0.0, float(fwd[2])])
        fwd -= (fwd @ left) * left
        fn = float(np.linalg.norm(fwd))
        if fn < 1e-3:
            return []
        fwd /= fn
        axes = np.stack([left, np.array([0.0, 1.0, 0.0]), fwd])
        changed: list[int] = []

        for (hip, knee, ank), side in zip(_LEGS, (1.0, -1.0)):
            if seen[ank]:
                self._foot_world[ank] = p[ank].copy()
            elif self.trust[ank] > 0.0 and ank not in self._foot_world:
                self._foot_world[ank] = p[ank].copy()
            if seen[knee] and seen[ank]:
                continue
            l1, l2 = float(bone_lengths.get(knee, 0.43)), float(bone_lengths.get(ank, 0.42))
            stand_y = (floor_y + _ANKLE_ABOVE_FLOOR) if floor_y is not None else float(p[hip, 1]) - 0.97 * (l1 + l2)
            under = p[hip] + side * 0.03 * left
            under[1] = max(stand_y, float(p[hip, 1]) - 0.995 * (l1 + l2))
            if not seen[ank]:
                foot = self._foot_world.get(ank, under)
                # A planted foot stays put while the body can still reach it, otherwise it steps under the hip
                planted = foot.copy()
                planted[1] += (under[1] - planted[1]) * min(1.0, dt / 0.25)
                off = planted - p[hip]
                flat = math.hypot(off[0], off[2])
                too_far = float(np.linalg.norm(off)) > 1.02 * (l1 + l2) or flat > 0.42
                goal = under if too_far else planted
                if seen[knee]:
                    goal = p[knee] + _unit(goal - p[knee], np.array([0.0, -1.0, 0.0])) * l2
                goal = self._avoid_empty_space(goal, p[ank], observations)
                p[ank] = self._approach(ank, p[ank], goal, dt, 0.16)
                self._foot_world[ank] = p[ank].copy()
                changed.append(ank)
            if not seen[knee]:
                knee_p, ank_p = solve_2bone_swivel_ik(p[hip], p[ank], l1, l2, fwd + 0.15 * side * left, prev_mid=p[knee], prev_swivel_weight=0.45)
                p[knee] = knee_p
                if not seen[ank]:
                    p[ank] = ank_p
                changed.append(knee)
            elif not seen[ank]:
                p[ank] = p[knee] + _unit(p[ank] - p[knee], np.array([0.0, -1.0, 0.0])) * l2

        for (sho, elb, wri), side in zip(_ARMS, (1.0, -1.0)):
            if seen[wri]:
                self._arm_local[wri] = axes @ (p[wri] - p[sho])
            if seen[elb] and seen[wri]:
                continue
            l1, l2 = float(bone_lengths.get(elb, 0.28)), float(bone_lengths.get(wri, 0.25))
            rest = np.array([0.10 * side, -0.93 * (l1 + l2), 0.10])
            if not seen[wri]:
                held = self._arm_local.get(wri, rest)
                # Hold the last body-relative position, then slowly let the arm hang
                w = math.exp(-max(0.0, float(self._hidden_s[wri]) - 0.6) / 2.5)
                goal = p[sho] + (w * held + (1.0 - w) * rest) @ axes
                if seen[elb]:
                    goal = p[elb] + _unit(goal - p[elb], np.array([0.0, -1.0, 0.0])) * l2
                goal = self._avoid_empty_space(goal, p[wri], observations)
                p[wri] = self._approach(wri, p[wri], goal, dt, 0.08)
                if seen[elb]:
                    p[wri] = p[elb] + _unit(p[wri] - p[elb], np.array([0.0, -1.0, 0.0])) * l2
                changed.append(wri)
            if not seen[elb]:
                pole = -0.6 * fwd - np.array([0.0, 0.6, 0.0]) + 0.35 * side * left
                e, w_p = solve_2bone_swivel_ik(p[sho], p[wri], l1, l2, pole, prev_mid=p[elb], prev_swivel_weight=0.6)
                p[elb] = e
                if not seen[wri]:
                    p[wri] = w_p
                changed.append(elb)

        if changed:
            t = np.where(self.trust[changed] >= 1.0, 0.0, self.trust[changed])   # 1 but not seen: `update_trust` is not in use
            t = (t * t * (3.0 - 2.0 * t))[:, None]
            p[changed] = t * measured[changed] + (1.0 - t) * p[changed]
            pos[changed] = p[changed].astype(pos.dtype)
        self._out = pos[:17].astype(np.float64)
        return changed

    def _approach(self, j: int, cur: np.ndarray, goal: np.ndarray, dt: float, tau: float) -> np.ndarray:
        return cur + (goal - cur) * (1.0 - math.exp(-dt / tau))

    @staticmethod
    def _avoid_empty_space(goal: np.ndarray, cur: np.ndarray, observations: dict[str, CameraObservation]) -> np.ndarray:
        """Move `goal` to the nearest candidate that no depth camera sees through."""
        r = np.array([0.0, 0.10, 0.20, 0.32])
        a = np.arange(8) * (math.pi / 4.0)
        cand = [goal]
        for rr in r[1:]:
            cand += [goal + rr * np.array([math.cos(x), 0.0, math.sin(x)]) for x in a]
            cand += [goal + (0.0, rr, 0.0)]
        c = np.asarray(cand)
        cost = np.linalg.norm(c - goal, axis=1) + 0.25 * np.linalg.norm(c - cur, axis=1)
        for obs in observations.values():
            if obs.depth_m is None:
                continue
            inside, z, meas = depth_at_world_points(obs, c)
            cost += 0.6 * (inside & np.isfinite(meas) & (meas > z + _FREE_GAP_M))
        return c[int(np.argmin(cost))]


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else fallback


__all__ = ["HiddenLimbSolver", "classify_visibility", "depth_at_world_points", "with_shared_depth"]
