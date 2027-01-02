"""A camera that does not see the person must not hold up the poses that the other cameras allow."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
from kononect.multikonnect.sources import CallbackCameraNode
from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation, MultiViewFrame
from kononect.precompile import warm_up_multikonnect

BOX = np.array([100.0, 50.0, 500.0, 450.0], np.float32)


class _Engine:
    """Recognizes the joints in the pictures of the cameras in `sees`."""

    backbone = "vitpose-plus-base"

    def __init__(self) -> None:
        self.boxes: list[Any] = []

    def infer_vitpose_batch(self, rgbs_bgr: Any, bboxes: Any, predicted_kpts_list: Any, **_: Any) -> Any:
        self.boxes = list(bboxes)
        return [(k.copy(), np.full(17, 0.9 if im.any() else 0.05, np.float32), None) for im, k in zip(rgbs_bgr, predicted_kpts_list)]

    def close(self) -> None:
        pass


@pytest.fixture
def tracker():
    pin = CameraIntrinsics.default_pinhole(640, 480, hfov_deg=60.0)
    away = CameraExtrinsics(np.diag([-1.0, 1.0, -1.0]), np.zeros(3))
    nodes = [
        CallbackCameraNode(cam_id=c, modality=CameraModality.RGB, intrinsics=pin, extrinsics=e, provider=None, label="")
        for c, e in (("sees", CameraExtrinsics.identity_kononect_world()), ("blocked", CameraExtrinsics.identity_kononect_world()), ("elsewhere", away))
    ]
    t = MultikonnectTracker(MultikonnectRig(nodes, require_depth_anchor=False), pose_fn=lambda *_: None, auto_recalibrate=False, async_seg=False)
    t._custom_pose_fn, t.pose_engine, t.async_seg = None, _Engine(), True
    t._pos[:] = (0.0, 0.0, 2.5)
    t._pos[:, 1] += np.linspace(-0.7, 0.7, 20)
    t._pos[:, 0] += np.linspace(-0.2, 0.2, 20)
    t.searched, t.beside = [], []
    t._infer_2d_for_obs = lambda obs, **_: t.searched.append(obs.cam_id)
    t._dispatch_async_seg = lambda cam_id, *_, **__: t.beside.append(cam_id)
    yield t
    t.async_seg = False
    t.close()


def _look(t: MultikonnectTracker, now: float, light: int = 90) -> dict[str, np.ndarray]:
    def picture(c: str) -> np.ndarray:
        return np.full((480, 640, 3), light if c == "sees" or not t._active else 0, np.uint8)

    obs = {
        n.cam_id: CameraObservation(cam_id=n.cam_id, modality=CameraModality.RGB, timestamp=now, intrinsics=n.intrinsics, extrinsics=n.extrinsics, rgb_bgr=picture(n.cam_id))
        for n in t.rig.nodes.values()
    }
    return t._infer_2d_all_views(obs, {})


def test_cameras_that_lost_the_person_do_not_search(tracker) -> None:
    _look(tracker, 0.0)
    tracker.searched.clear()
    tracker._active = tracker.body.active = True
    tracker._cam_pose_states["sees"].update(_last_bbox=BOX.copy(), _misses=0)
    tracker.detect_every_s = 1.0
    for i in range(60):
        found = _look(tracker, 2.0 + i / 30)
        assert set(found) == {"sees"} and len(tracker.pose_engine.boxes) == 2        # it also looks where the blocked one should see them
    assert not tracker.searched
    assert 1 <= tracker.beside.count("elsewhere") <= 3


def test_blocked_camera_is_back_with_the_next_picture(tracker) -> None:
    test_cameras_that_lost_the_person_do_not_search(tracker)
    real = tracker._infer_2d_all_views
    tracker.pose_engine.infer_vitpose_batch = lambda rgbs_bgr, bboxes, predicted_kpts_list, **_: [(k.copy(), np.full(17, 0.9, np.float32), None) for k in predicted_kpts_list]
    assert real is not None and set(_look(tracker, 5.0)) == {"sees", "blocked"}
    assert tracker._cam_pose_states["blocked"]["_misses"] == 0


def test_one_search_per_step_and_no_picture_twice(tracker) -> None:
    for i in range(3):
        _look(tracker, i / 30)
    assert sorted(tracker.searched) == ["blocked", "elsewhere", "sees"]              # one after the other
    tracker.searched.clear()
    for _ in range(5):
        _look(tracker, 2 / 30)
    assert not tracker.searched                                                     # all of this has been looked at
    for i in range(200):
        _look(tracker, 1.0 + i / 200)
    assert 25 <= len(tracker.searched) <= 42                                        # however fast the steps come


def test_warm_up_tracks_its_figure() -> None:
    warm_up_multikonnect()


def test_feet_follow_their_own_ankle() -> None:
    nodes = [CallbackCameraNode(cam_id="kinect0", modality=CameraModality.RGBD, intrinsics=CameraIntrinsics.kinect_rgb_vga(), extrinsics=CameraExtrinsics.identity_kononect_world(), provider=None, label="")]
    t = MultikonnectTracker(MultikonnectRig(nodes), pose_fn=lambda *_: None, auto_recalibrate=False)
    try:
        b = t.body
        b.start(np.column_stack([np.linspace(-0.3, 0.3, 17), np.linspace(-0.7, 0.9, 17), np.full(17, 2.0)]), np.full(17, 0.01), 1.0)
        t._feet_3d, t._feet_conf = np.zeros((6, 3), np.float32), np.ones(6, np.float32)
        t._feet_at = np.zeros((20, 3), np.float32)
        from kononect.multikonnect.solver import MultiViewJointSolution

        none = np.zeros(17, np.int32)
        sol = MultiViewJointSolution(joints_world=b.x.astype(np.float32), confidence=np.ones(17, np.float32), n_rays_used=none, n_depth_used=none, reproj_err_px=np.zeros(17, np.float32), valid_mask=np.ones(17, bool))
        t._adopt_body(sol, MultiViewFrame(timestamp=1.0, observations={}, max_skew_ms=0.0), None, {}, 1.0)
        np.testing.assert_allclose(t._feet_3d[:3], np.tile(b.x[15], (3, 1)), atol=1e-5)
        np.testing.assert_allclose(t._feet_3d[3:], np.tile(b.x[16], (3, 1)), atol=1e-5)
    finally:
        t.close()


def test_who_sits_still_at_a_desk_is_no_furniture(monkeypatch) -> None:
    """Hidden legs and no movement for a minute, before the tracker has ever seen the person."""
    seen: list[bool] = []
    monkeypatch.setattr(MultikonnectTracker, "_is_furniture", lambda self, depth, points, vague, now, limit=0.5: seen.append(vague) or vague)
    for legs, arms, found in ((0.05, 0.75, True), (0.3, 0.3, False)):        # a person, a chair
        seen.clear()
        conf = np.full(17, arms, np.float32)
        conf[11:17] = legs
        nodes = [CallbackCameraNode(cam_id="kinect0", modality=CameraModality.RGBD, intrinsics=CameraIntrinsics.kinect_rgb_vga(), extrinsics=CameraExtrinsics.identity_kononect_world(), provider=None, label="")]
        uv = np.column_stack([320 + np.linspace(-60, 60, 17), np.linspace(120, 400, 17)])
        uv[5:17:2, 0], uv[6:17:2, 0] = 380, 260
        uv[5:17, 1] = np.repeat([180, 240, 290, 300, 380, 440], 2)
        t = MultikonnectTracker(MultikonnectRig(nodes), pose_fn=lambda *_: np.column_stack([uv, conf]).astype(np.float32), auto_recalibrate=False, depth_registration=False, calibration_save_path=None)
        try:
            for i in range(12):
                o = CameraObservation(
                    cam_id="kinect0", modality=CameraModality.RGBD, timestamp=1.0 + i / 30, intrinsics=nodes[0].intrinsics, extrinsics=nodes[0].extrinsics,
                    rgb_bgr=np.full((480, 640, 3), 90, np.uint8), depth_m=np.full((480, 640), 2.0, np.float32), depth_intrinsics=CameraIntrinsics.kinect_depth_vga(),
                    depth_is_kinect_ir=True, depth_timestamp=1.0 + i / 30,
                )
                t.step(MultiViewFrame(timestamp=1.01 + i / 30, observations={"kinect0": o}, max_skew_ms=0.0))
            assert seen[0] and t.body.active is found             # never believed at first sight
        finally:
            t.close()
