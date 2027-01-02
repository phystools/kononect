"""Recording what the tracker gets, and calibrations that keep cameras which are not connected."""
from __future__ import annotations

import json
import time

import numpy as np

from kononect.multikonnect.input_recorder import REQUEST, InputRecorder, Recording
from kononect.multikonnect.types import (
    CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation, RigCalibration, RigCameraEntry,
)


def _seen(ts: float, depth_ts: float, level: int) -> dict[str, CameraObservation]:
    return {"kinect0": CameraObservation(
        cam_id="kinect0", modality=CameraModality.RGBD, timestamp=ts, intrinsics=CameraIntrinsics.kinect_rgb_vga(), extrinsics=CameraExtrinsics.identity_kononect_world(),
        rgb_bgr=np.full((480, 640, 3), level, np.uint8), depth_m=np.full((480, 640), level * 0.01, np.float32), depth_timestamp=depth_ts,
    )}


def test_every_picture_is_kept_once_with_its_own_time(tmp_path) -> None:
    r = InputRecorder(tmp_path)
    r.step(_seen(0.0, 0.0, 1), 0.0, None)
    assert r.out is None                                                       # nobody asked
    out = tmp_path / "rec"
    (tmp_path / REQUEST).write_text(json.dumps({"seconds": 1.0, "out": str(out)}))
    shared = _seen(0.0, 0.0, 0)
    for i in range(70):                                                        # 60 steps per second; color and depth change at every second step
        k = i // 2
        o = shared["kinect0"]
        o.rgb_bgr[:], o.depth_m[:] = 2 * k, 1.0 + 0.01 * k                      # shared memory: overwritten in place
        o.timestamp, o.depth_timestamp = k / 30, k / 30 + 0.002
        r.step(shared, i / 60, None, {"ms": 1.0})
    end = time.time() + 10
    while not (out / "done").exists() and time.time() < end:
        time.sleep(0.02)
    rec = Recording(out)
    rows = [s["cams"]["kinect0"] for s in rec.steps]
    color, depth = [c["rgb"] for c in rows if "rgb" in c], [c["depth"] for c in rows if "depth" in c]
    assert color == list(range(len(color))) and depth == list(range(len(depth))) and 30 <= len(color) <= 31
    assert abs(float(rec.picture("kinect0.jpg", 20).mean()) - 40.0) < 1.5
    assert abs(float(rec.picture("kinect0.depth", 20).mean()) - 1.20) < 1e-3
    assert not (tmp_path / REQUEST).exists() and r.out is None


def test_saving_keeps_cameras_that_are_not_connected(tmp_path) -> None:
    """Studio with two Kinects used to throw away what it had learned about the webcams."""
    def entry(c: str, x: float) -> RigCameraEntry:
        e = CameraExtrinsics.identity_kononect_world() if x == 0.0 else CameraExtrinsics(np.eye(3), np.array([x, 0.0, 0.0]))
        return RigCameraEntry(cam_id=c, modality=CameraModality.RGB, intrinsics=CameraIntrinsics.kinect_rgb_vga(), extrinsics=e, label=c)

    p = tmp_path / "rig.json"
    RigCalibration({"kinect0": entry("kinect0", 0.0), "kinect1": entry("kinect1", 1.0), "ps3eye0": entry("ps3eye0", 2.0)}, 0.0, "a").save(p)
    RigCalibration({"kinect0": entry("kinect0", 0.0), "kinect1": entry("kinect1", 1.5)}, 0.0, "b").save(p)
    got = RigCalibration.load(p).cameras
    assert set(got) == {"kinect0", "kinect1", "ps3eye0"}
    assert got["kinect1"].extrinsics.t_world_to_cam.ravel()[0] == 1.5 and got["ps3eye0"].extrinsics.t_world_to_cam.ravel()[0] == 2.0
    RigCalibration({"kinect1": entry("kinect1", 0.0)}, 0.0, "another world").save(p)
    assert set(RigCalibration.load(p).cameras) == {"kinect1"}
