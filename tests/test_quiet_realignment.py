"""Checking the cameras' places must not hold up poses, and must not go on forever at full pace."""
import threading
import time

import numpy as np

from kononect.multikonnect import rig_refine as rr
from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation


def _obs(cid: str) -> CameraObservation:
    return CameraObservation(
        cam_id=cid, modality=CameraModality.RGBD, timestamp=0.0, intrinsics=CameraIntrinsics.kinect_rgb_vga(),
        extrinsics=CameraExtrinsics.identity_kononect_world(), depth_m=np.ones((480, 640), np.float32),
    )


FLOOR = (np.array([0.0, 1.0, 0.0]), np.array([0.0, -0.9, 2.0]), 5000)


def test_floor_is_looked_at_ever_less_until_it_changes(monkeypatch):
    looks, floor = [], [FLOOR]
    monkeypatch.setattr(rr, "fit_floor", lambda o: looks.append(o.cam_id) or floor[0])
    f, obs = rr.FloorTracker(), {"kinect0": _obs("kinect0"), "kinect1": _obs("kinect1")}
    for _ in range(7200):                                         # two minutes at 60 steps per second
        plane = f.observe(obs)
    assert abs(plane[1] + 0.9) < 1e-9 and {"kinect0", "kinect1"} == set(looks)
    assert len(looks) < 25                                        # it was 240 before
    floor[0] = (FLOOR[0], FLOOR[1] + (0.0, 0.10, 0.0), 5000)
    for _ in range(3600):
        plane = f.observe(obs)
    assert abs(plane[1] + 0.8) < 1e-9


def test_floor_measurement_does_not_hold_up_a_step(monkeypatch):
    on = []
    monkeypatch.setattr(rr, "fit_floor", lambda o: (on.append(threading.current_thread() is threading.main_thread()), time.sleep(0.05), FLOOR)[2])
    got = []
    f, obs, worst = rr.FloorTracker(background=True, on_fit=lambda c, fl: got.append(c)), {"kinect0": _obs("kinect0")}, 0.0
    for _ in range(150):
        t = time.perf_counter()
        plane = f.observe(obs)
        worst = max(worst, time.perf_counter() - t)
        time.sleep(0.002)
    assert plane is not None and got and not any(on) and worst < 0.04


def test_a_bumped_camera_is_looked_at_often_again():
    ref = rr.RigRefiner(None, "kinect0", lambda *a: None, own_floor=False)
    ref.add_floor("kinect1", FLOOR)
    ref._pause_s = 320.0
    assert ref.forget("kinect1") and ref._pause_s == ref.solve_every_s
    assert not ref.forget("kinect1")                              # nothing left: no reason to look again and again
