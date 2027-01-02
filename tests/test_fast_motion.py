"""Quick movements arrive, resting joints stay calm, and delays are not learned from noise."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import bench_fast_motion as bench  # noqa: E402

from kononect.multikonnect import body_filter as B  # noqa: E402


@pytest.mark.parametrize("together", [False, True])
def test_a_shuffle_dance_arrives(together: bool) -> None:
    """A filter with a fixed smoothness lost 98 % of the ankles' movement here and was 33 cm off."""
    r = bench.run(B, "shuffle", seconds=10.0, together=together)
    for part in ("ankles", "knees", "wrists"):
        error, share, *_, off = r[part]
        assert error < 0.65 and 0.85 < share < 1.25 and off < 85.0, (part, r[part])


def test_small_gestures_survive_the_dance() -> None:
    share, late = bench.small_gestures(B, "shuffle")
    assert share > 0.9 and late < 30.0


@pytest.mark.parametrize("scene, webcams", [("still", False), ("still", True), ("freeze", False)])
def test_resting_joints_stay_calm(scene: str, webcams: bool) -> None:
    """With four cameras this blew up when delays between cameras were learned from noise."""
    r = bench.run(B, scene, webcams, seconds=12.0)
    assert max(v[4] for v in r.values()) < 13.0                                # mm
    assert max(v[5] for v in r.values()) < 60.0


def test_delays_are_not_learned_from_a_person_who_stands_still() -> None:
    b = B.BodyFilter(1.70)
    b.set_floor(np.array([0.0, 1.0, 0.0]), 0.0)
    for now, views in bench.detections(bench.motion("still", 15.0), True, B._SKIN):
        V = [B.BodyView(**v) for v in views]
        if b.active or b.bootstrap(V, now):
            b.update(V, now)
    assert max(abs(v) for v in [0.0, *b.offsets.color.values()]) < 0.03
    assert max(abs(v) for v in [0.0, *b.offsets.depth.values()]) < 0.05


def test_walking_towards_the_only_camera_shows_effort() -> None:
    """Only depth shows movement along the line of sight."""
    b = B.BodyFilter(1.70)
    x0 = bench.motion("still", 1.0)[0]
    _, R, t, _, _ = bench.camera_rig(False)[0]
    off = []
    for i in range(60):
        x = x0 - (0.0, 0.0, 0.25 * np.sin(2 * np.pi * 1.0 * i / 30))
        q = x @ R.T + t
        v = B.BodyView(R=R, t=t, f=525.0, xyn=q[:, :2] / q[:, 2:], conf=np.full(17, 0.9), depth=q[:, 2] - B._SKIN, name="kinect0")
        if b.active or b.bootstrap([v], i / 30):
            b.update([v], i / 30)
            off.append(np.abs(b.x[5:, 2] - x[5:, 2]).mean())
    assert np.mean(off[20:]) < 0.06


def test_a_webcam_picture_may_be_larger_than_its_calibration() -> None:
    """Studio hands 320x240 webcams over at 640x480. The person was then looked for at half the coordinates, in the upper left corner."""
    from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
    from kononect.multikonnect.sources import CallbackCameraNode
    from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation

    seen = {}

    class Engine:
        backbone = "vitpose-plus-base"

        def infer_vitpose_batch(self, rgbs_bgr, bboxes, predicted_kpts_list, **_):
            seen["asked"] = predicted_kpts_list[0].copy(), bboxes[0].copy()
            return [(predicted_kpts_list[0].copy(), np.full(17, 0.9, np.float32), None)]

        def close(self) -> None:
            pass

    small = CameraIntrinsics.default_pinhole(320, 240, hfov_deg=60.0)
    node = CallbackCameraNode(cam_id="eye", modality=CameraModality.RGB, intrinsics=small, extrinsics=CameraExtrinsics.identity_kononect_world(), provider=None, label="")
    t = MultikonnectTracker(MultikonnectRig([node], require_depth_anchor=False), pose_fn=lambda *_: None, auto_recalibrate=False, async_seg=False)
    t._custom_pose_fn, t.pose_engine = None, Engine()
    t._active = True
    t._pos[:] = (0.3, 0.2, 2.0)
    t._pos[:, 1] += np.linspace(-0.5, 0.3, 20)
    uv, _ = node.extrinsics.project_world(t._pos[:17], small)
    for w, h in ((320, 240), (640, 480)):
        t._cam_pose_states["eye"] = {
            "_last_bbox": np.array([0.0, 0.0, 640.0, 480.0], np.float32), "_last_yolo_bbox": None, "_last_person_mask": None, "_last_occ_mask": None,
            "_last_occ_mask_dil": None, "_last_all_furn_mask_dil": None, "_last_person_score": 0.0, "_frames_since_seg": 0, "_misses": 0, "_last_seg_kpts": None,
            "_frame_idx": 0, "_rgb_640_buf": None,
        }
        obs = CameraObservation(cam_id="eye", modality=CameraModality.RGB, timestamp=float(w), intrinsics=small, extrinsics=node.extrinsics, rgb_bgr=np.zeros((h, w, 3), np.uint8))
        found = t._infer_2d_all_views({"eye": obs}, {"eye": 1.0})["eye"]
        assert np.allclose(seen["asked"][0], 2.0 * uv, atol=0.01)                # the network works at 640x480, whatever the picture
        assert np.allclose(found[:, :2], uv, atol=0.01)                          # the answer is in the calibration's pixels
