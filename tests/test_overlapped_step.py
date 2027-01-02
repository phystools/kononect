"""CPU work beside the GPU, and every picture used once."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
from kononect.multikonnect.solver import _sample_kinect_rgbd_3d_cam, read_view
from kononect.multikonnect.sources import CallbackCameraNode
from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation

ROOT = Path(__file__).resolve().parents[1]


def _obs(cid: str = "k", ts: float = 0.0, dist: bool = False, flip: bool = False, seed: int = 0) -> CameraObservation:
    g = np.random.default_rng(seed)
    i = CameraIntrinsics(width=640, height=480, fx=530.0, fy=527.0, cx=322.0, cy=240.0,
                         dist_coeffs=np.array([0.1, -0.2, 0.001, 0.002, 0.05]) if dist else np.zeros(5))
    d = np.where(g.random((480, 640)) < 0.3, 0.0, g.uniform(0.3, 5.0, (480, 640))).astype(np.float32)
    return CameraObservation(cam_id=cid, modality=CameraModality.RGBD, timestamp=ts, intrinsics=i, extrinsics=CameraExtrinsics(np.eye(3), np.zeros(3)),
                             rgb_bgr=np.zeros((480, 640, 3), np.uint8), depth_m=d, depth_intrinsics=CameraIntrinsics.kinect_depth_vga(), flip_depth_x=flip)


@pytest.mark.parametrize("dist", [False, True])
@pytest.mark.parametrize("flip", [False, True])
def test_reading_all_joints_at_once_equals_one_by_one(dist, flip):
    o = _obs(dist=dist, flip=flip)
    g = np.random.default_rng(1)
    k = np.column_stack([g.uniform(-20, 660, 17), g.uniform(-20, 500, 17), g.random(17)]).astype(np.float32)
    xyn, dep = read_view(o, k, True)
    for j in range(17):
        u, v = float(k[j, 0]), float(k[j, 1])
        z = _sample_kinect_rgbd_3d_cam(o, u, v) if 2 < u < 638 and 2 < v < 478 else None
        z = np.nan if z is None or not 0.35 < z < 6.0 else z
        assert np.allclose(xyn[j], o.intrinsics.undistort_point(u, v), atol=1e-9)
        assert np.allclose(dep[j], z, atol=1e-6, equal_nan=True)


def _tracker() -> MultikonnectTracker:
    nodes = [CallbackCameraNode(cam_id=c, modality=CameraModality.RGBD, intrinsics=_obs().intrinsics, extrinsics=_obs().extrinsics, provider=None, label=c) for c in ("a", "b", "c")]
    return MultikonnectTracker(MultikonnectRig(nodes), pose_fn=lambda *a, **k: None, auto_recalibrate=False)


def test_a_picture_is_evidence_only_once():
    t = _tracker()
    t._active = t.body.active = True
    first = {c: _obs(c, 1.0) for c in "abc"}
    assert len(t._select_active_obs(first)) == 3
    assert t._select_active_obs(first) == []
    again = {**first, "b": _obs("b", 1.03)}
    assert [o.cam_id for o in t._select_active_obs(again)] == ["b"]


def test_limited_views_go_to_the_cameras_that_tell_most():
    t = _tracker()
    t._active = t.body.active = True
    t.max_views_per_step = 2
    t._view_sight = {"a": (np.full(17, 0.05), 1.0), "b": (np.full(17, 0.3), 1.0), "c": (np.full(17, 0.95), 1.0)}
    assert [o.cam_id for o in t._select_active_obs({c: _obs(c, 1.03) for c in "abc"})] == ["a", "c"]        # "a" is the main Kinect


def test_work_beside_the_gpu_changes_nothing_and_runs_once():
    path = ROOT / "models" / "vitpose_plus_small_fp16.onnx"
    if not path.is_file():
        pytest.skip("no pose model")
    try:
        from gpu_autotune import detect_gpu_profile
        from kinect_chrono_gpu import ChronoViTPoseHIP

        b = detect_gpu_profile().backend
        net = ChronoViTPoseHIP(path, device_id=0, backend="cuda" if b == "chrono_cuda" else "rocm")
    except Exception as exc:
        pytest.skip(f"no Chrono GPU: {exc}")
    im = [np.random.default_rng(i).integers(0, 255, (480, 640, 3), np.uint8) for i in range(3)]
    m = [np.array([[2.0, 0, 100], [0, 1.8, 10]], np.float32)] * 3
    ran = []
    for n in (1, 3):
        want = net.infer_peaks_batch(im[:n], m[:n])
        assert np.array_equal(net.infer_peaks_batch(im[:n], m[:n], lambda: ran.append(n)), want)
    assert ran == [1, 3]
    net.close()


def test_a_wavering_time_does_not_make_an_old_picture_new():
    t = _tracker()
    t._active = t.body.active = True
    assert len(t._select_active_obs({"a": _obs("a", 1.0)})) == 1
    assert t._select_active_obs({"a": _obs("a", 1.0011)}) == []
    assert len(t._select_active_obs({"a": _obs("a", 1.0167)})) == 1


def test_kinect_reports_when_its_depth_was_taken():
    from types import SimpleNamespace

    from kononect.multikonnect.sources import KinectNode

    n = KinectNode.__new__(KinectNode)
    o = _obs()
    n.cam_id, n.modality, n.unmirror_rgb, n.flip_depth_x = "k", CameraModality.RGBD, False, False
    n.intrinsics, n.extrinsics, n.depth_intrinsics = o.intrinsics, o.extrinsics, o.depth_intrinsics
    pkt = SimpleNamespace(rgb_bgr=o.rgb_bgr, depth_m=o.depth_m, rgb_ts=10.000, depth_ts=10.012, rgb_fps=30.0, depth_fps=55.0, rgb_seq=3, depth_seq=7, dcol=0,
                          rgb_age_s=0.02, rgb_readout_s=0.031, depth_age_s=0.026, depth_readout_s=0.0177)
    n.camera = SimpleNamespace(get_latest=lambda: pkt)
    got = n.get_latest()
    assert got.timestamp == pytest.approx(9.980) and got.depth_timestamp == pytest.approx(9.986)
    assert (got.readout_s, got.depth_readout_s) == (0.031, 0.0177)
