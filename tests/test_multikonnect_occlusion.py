"""Left/right identity, late cameras, and joints that cameras cannot see. Pure geometry: no pose model, no GPU."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kononect.multikonnect import occlusion as occ
from kononect.multikonnect.identity import LeftRightIdentityMonitor, fix_impossible_limb_labels
from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
from kononect.multikonnect.solver import _drop_crossed_limb_anchors_njit, _intersect_ray_bone_sphere_njit
from kononect.multikonnect.sources import CallbackCameraNode
from kononect.multikonnect.types import (
    CameraExtrinsics,
    CameraIntrinsics,
    CameraModality,
    CameraObservation,
    MultiViewFrame,
)

BONES = {7: 0.29, 8: 0.29, 9: 0.25, 10: 0.25, 13: 0.42, 14: 0.42, 15: 0.41, 16: 0.41}


def person(z: float = 2.2) -> np.ndarray:
    """Standing person facing the first camera; the left side is at +X."""
    j = np.zeros((20, 3), np.float32)
    j[0] = (0.0, 0.62, z - 0.08)
    j[1], j[2] = (0.03, 0.65, z - 0.06), (-0.03, 0.65, z - 0.06)
    j[3], j[4] = (0.08, 0.63, z), (-0.08, 0.63, z)
    for s, a, b, c, d, e, f in ((1, 5, 7, 9, 11, 13, 15), (-1, 6, 8, 10, 12, 14, 16)):
        j[a], j[b], j[c] = (0.18 * s, 0.40, z), (0.30 * s, 0.14, z), (0.36 * s, -0.10, z - 0.03)
        j[d], j[e], j[f] = (0.11 * s, -0.08, z), (0.12 * s, -0.50, z - 0.02), (0.13 * s, -0.91, z)
    j[17], j[18], j[19] = 0.5 * (j[5] + j[6]), 0.5 * (j[11] + j[12]), (0.0, 0.16, z)
    return j


def camera(cid: str, pos=(0.0, 0.0, 0.0), depth: np.ndarray | None = None, ts: float = 0.0) -> CameraObservation:
    intr = CameraIntrinsics.kinect_rgb_vga()
    return CameraObservation(
        cam_id=cid, modality=CameraModality.RGB if depth is None else CameraModality.RGBD, timestamp=ts, intrinsics=intr,
        extrinsics=CameraExtrinsics.look_at(pos, (0.0, -0.1, 2.2)), rgb_bgr=np.zeros((480, 640, 3), np.uint8), depth_m=depth,
        depth_intrinsics=intr if depth is not None else None, flip_depth_x=False, depth_is_kinect_ir=False,
    )


def keypoints(obs: CameraObservation, joints: np.ndarray, conf: float = 0.9) -> np.ndarray:
    uv, _ = obs.extrinsics.project_world(joints[:17].astype(np.float64), obs.intrinsics)
    return np.column_stack([uv, np.full(17, conf)]).astype(np.float32)


def swapped(k: np.ndarray, *pairs: tuple[int, int]) -> np.ndarray:
    k = k.copy()
    for a, b in pairs:
        k[[a, b]] = k[[b, a]]
    return k


def make_tracker(poses: dict[str, object], obs: dict[str, CameraObservation]) -> MultikonnectTracker:
    nodes = [CallbackCameraNode(cam_id=c, modality=o.modality, intrinsics=o.intrinsics, extrinsics=o.extrinsics) for c, o in obs.items()]
    return MultikonnectTracker(
        MultikonnectRig(nodes, require_depth_anchor=False), pose_fn=lambda o: poses[o.cam_id], auto_recalibrate=False,
        async_seg=False, use_splat_skeleton=False,
    )


def test_wrong_history_is_corrected_but_brief_flips_are_not() -> None:
    truth, wrong = person(), person()
    wrong[[13, 14]], wrong[[15, 16]] = wrong[[14, 13]], wrong[[16, 15]]
    obs = {"a": camera("a"), "b": camera("b", (1.8, 0.2, 0.9))}
    good = {c: keypoints(o, truth) for c, o in obs.items()}
    mon, flips, t = LeftRightIdentityMonitor(), [], 0
    while not flips and t < 60:
        flips, t = mon.update(obs, good, {}, wrong, 1 / 30), t + 1
    assert (13, 14) in flips and (15, 16) in flips and (11, 12) not in flips
    assert 3 <= t <= 15  # slower than a glitch, faster than half a second

    mon = LeftRightIdentityMonitor()
    bad = {c: swapped(k, (13, 14), (15, 16)) for c, k in good.items()}
    for i in range(60):  # every third frame mislabelled
        assert mon.update(obs, bad if i % 3 == 0 else good, {}, truth, 1 / 30) == []


def test_wrist_labels_that_would_need_a_metre_long_forearm_are_exchanged() -> None:
    j = person()
    j[7], j[9] = (0.46, 0.38, 2.2), (0.70, 0.42, 2.2)
    j[8], j[10] = (-0.46, 0.38, 2.2), (-0.70, 0.42, 2.2)
    obs = {"a": camera("a")}
    k = keypoints(obs["a"], j)
    bad = {"a": swapped(k, (9, 10))}
    before = bad["a"].copy()
    np.testing.assert_allclose(fix_impossible_limb_labels(obs, bad, j, BONES)["a"], k)
    np.testing.assert_array_equal(bad["a"], before)  # the input is not modified
    assert fix_impossible_limb_labels(obs, {"a": k}, j, BONES)["a"] is k


def test_crossed_leg_depth_is_dropped_for_the_hidden_leg_only() -> None:
    prior = person().astype(np.float64)[:17]
    prior[13, 2] -= 0.35  # left knee well in front of the right one
    anc = np.zeros((1, 17, 3))
    anc[0, 13] = prior[13]
    anc[0, 14] = prior[13] + (0.02, 0.0, 0.0)  # depth at the right knee's pixel hits the left leg
    ok = np.zeros((1, 17), dtype=bool)
    ok[0, [13, 14]] = True
    _drop_crossed_limb_anchors_njit(1, anc, ok, prior)
    assert ok[0, 13] and not ok[0, 14]


def test_single_ray_depth_is_stable_when_the_ray_grazes_the_bone_sphere() -> None:
    hip, knee = np.array([0.0, 0.0, 2.2]), np.array([0.0, -0.42, 2.2])
    d = knee / np.linalg.norm(knee)
    for bone in (0.40, 0.42, 0.44):  # 2 cm of bone-length error
        p = np.array(_intersect_ray_bone_sphere_njit(0, 0, 0, *d, *hip, bone, True, *(knee + (0, 0, 0.02)), True))
        assert np.linalg.norm(p - knee) < 0.07
    # A foreshortened limb is still placed by its length
    tgt = hip + 0.42 * np.array([0.0, -0.5, -math.sqrt(0.75)])
    p = np.array(_intersect_ray_bone_sphere_njit(0, 0, 0, *(tgt / np.linalg.norm(tgt)), *hip, 0.42, True, *(tgt * 1.05), True))
    assert np.linalg.norm(p - tgt) < 0.04


@pytest.mark.parametrize("kinect_ir,flip,dcol", [(True, True, 8), (True, False, 0), (False, False, 0)])
def test_depth_lookup_matches_depth_unprojection(kinect_ir: bool, flip: bool, dcol: int) -> None:
    d = np.repeat((1.6 + 0.5 * np.linspace(0, 1, 480)[:, None]).astype(np.float32), 640, axis=1)
    o = camera("k", (1.5, 0.3, 0.4), d)
    o.depth_is_kinect_ir, o.flip_depth_x, o.dcol = kinect_ir, flip, dcol
    pts = occ._depth_to_world(o, 16)
    inside, z, meas = occ.depth_at_world_points(o, pts)
    ok = inside & np.isfinite(meas)
    assert ok.mean() > 0.9
    assert np.abs(z - meas)[ok].max() < 0.01


def test_obstacle_seen_by_the_kinect_hides_legs_from_kinect_and_webcam() -> None:
    j = person()
    depth = np.full((480, 640), 3.5, np.float32)
    depth[300:, :] = 1.2  # desk across the lower part of the picture
    obs = {"k": camera("k", depth=depth), "w": camera("w", (-0.25, 0.05, 0.0))}
    seen, tracked = occ.classify_visibility(occ.with_shared_depth(obs), {c: keypoints(o, j, 0.3) for c, o in obs.items()}, j)
    assert not seen[[13, 14, 15, 16]].any() and not tracked[[13, 14, 15, 16]].any()


def test_hidden_legs_keep_bone_lengths_and_stay_on_the_floor() -> None:
    solver, truth = occ.HiddenLimbSolver(), person()
    seen = np.ones(17, dtype=bool)
    solver.apply(truth.copy(), seen, {}, BONES, -0.965, 1 / 30)
    seen[[13, 14, 15, 16]] = False
    pos = truth.copy()
    for i in range(60):
        moved = person()
        moved[:, 0] += 0.01 * i  # walks 60 cm sideways behind an obstacle
        moved[[13, 14, 15, 16]] = pos[[13, 14, 15, 16]]
        pos = moved
        assert set(solver.apply(pos, seen, {}, BONES, -0.965, 1 / 30)) == {13, 14, 15, 16}
    assert np.isfinite(pos).all()
    for hip, knee, ank in ((11, 13, 15), (12, 14, 16)):
        assert np.linalg.norm(pos[knee] - pos[hip]) == pytest.approx(0.42, abs=0.03)
        assert np.linalg.norm(pos[ank] - pos[knee]) == pytest.approx(0.41, abs=0.03)
        assert abs(pos[ank, 0] - pos[hip, 0]) < 0.45  # the feet followed the body
        assert -1.0 < pos[ank, 1] < -0.80


def test_virtual_views_stay_on_sides_that_depth_cameras_saw() -> None:
    from kononect.multikonnect.splat_skeleton import _covered_view_yaws

    center = np.array([0.0, 0.0, 2.0])
    yaws = _covered_view_yaws(math.pi, (0.0, -48.0, 48.0), center, [np.zeros(3)])  # heading flipped to face away
    assert all(abs(math.degrees(y)) <= 32.5 for y in yaws)
    gaps = [abs(a - b) for i, a in enumerate(yaws) for b in yaws[:i]]
    assert math.degrees(min(gaps)) > 10.0


def test_late_webcam_is_motion_compensated_and_frozen_webcam_is_ignored() -> None:
    truth = person()
    cams = {"k": camera("k", depth=np.full((480, 640), 2.2, np.float32)), "w": camera("w", (1.8, 0.2, 0.9))}
    poses = {c: keypoints(o, truth) for c, o in cams.items()}
    tr = make_tracker(poses, cams)
    try:
        def frame(t: float, lag: float) -> MultiViewFrame:
            cams["k"].timestamp, cams["w"].timestamp = t, t - lag
            return MultiViewFrame(timestamp=t, observations=dict(cams), max_skew_ms=lag * 1e3)

        w0 = tr.recalibrator.get_camera_weights()
        kept, w = tr._apply_camera_lag(frame(1.0, 0.10), w0)
        assert set(kept.observations) == {"k", "w"} and 0.45 <= w["w"] < w0.get("w", 1.0)
        kept, _ = tr._apply_camera_lag(frame(1.0, 0.60), w0)
        assert set(kept.observations) == {"k"}

        tr._apply_camera_lag(frame(1.0, 0.10), w0)
        tr._active = True
        tr._pos[:] = truth
        tr._vel[:] = (0.5, 0.0, 0.0)
        now = truth + np.float32((0.05, 0.0, 0.0))  # 0.5 m/s for 0.10 s
        out = tr._advance_late_keypoints(cams, poses)
        np.testing.assert_allclose(out["w"][:, :2], keypoints(cams["w"], now)[:, :2], atol=0.5)
        assert out["k"] is poses["k"]
    finally:
        tr.close()
