"""The saved places of the cameras survive replugging and additional cameras."""
import json

import numpy as np

from kononect.multikonnect.sources import CallbackCameraNode, usb_ports
from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, RigCalibration


def _node(name: str, port: str, x: float, placed: bool = True) -> CallbackCameraNode:
    depth = name.startswith("kinect")
    n = CallbackCameraNode(
        cam_id=name, modality=CameraModality.RGBD if depth else CameraModality.RGB, intrinsics=CameraIntrinsics.kinect_rgb_vga(),
        extrinsics=CameraExtrinsics(np.eye(3), np.array([x, 0.0, 0.0])), provider=None, label=name,
    )
    n.port, n.placed = port, placed
    return n


def _places(cal: RigCalibration) -> dict[str, float]:
    return {c: float(e.extrinsics.t_world_to_cam[0]) for c, e in cal.cameras.items()}


RIG = [_node("kinect0", "5-1", 0.0), _node("kinect1", "5-2", 1.0), _node("ps3eye0", "5-3", 2.0), _node("ps3eye1", "5-4", 3.0)]


def test_additional_camera_shifts_the_names_but_not_the_places(tmp_path):
    f = tmp_path / "rig.json"
    RigCalibration.of(RIG, 0.0, "test").save(f)
    now = {"kinect0": "5-1", "kinect1": "5-2", "ps3eye0": "5-3", "ps3eye1": "5-9", "ps3eye2": "5-4"}
    cal = RigCalibration.load(f).for_cameras(now)
    assert _places(cal) == {"kinect0": 0.0, "kinect1": 1.0, "ps3eye0": 2.0, "ps3eye2": 3.0}      # the new one is not known
    assert cal.cameras["ps3eye2"].cam_id == "ps3eye2"


def test_kinects_that_changed_their_order_keep_their_places(tmp_path):
    f = tmp_path / "rig.json"
    RigCalibration.of(RIG, 0.0, "test").save(f)
    assert _places(RigCalibration.load(f).for_cameras({"kinect0": "5-2", "kinect1": "5-1"})) == {"kinect0": 1.0, "kinect1": 0.0}


def test_moved_to_another_socket_and_files_without_ports_go_by_name(tmp_path):
    f = tmp_path / "rig.json"
    RigCalibration.of(RIG, 0.0, "test").save(f)
    now = {"kinect0": "5-1", "kinect1": "5-7"}
    assert _places(RigCalibration.load(f).for_cameras(now)) == {"kinect0": 0.0, "kinect1": 1.0}
    old = json.loads(f.read_text())
    for c in old["cameras"].values():
        del c["port"]
    f.write_text(json.dumps(old))
    assert _places(RigCalibration.load(f).for_cameras(now)) == {"kinect0": 0.0, "kinect1": 1.0}


def test_a_camera_that_was_never_placed_is_not_saved(tmp_path):
    f = tmp_path / "rig.json"
    RigCalibration.of(RIG, 0.0, "test").save(f)
    # An additional camera that faces the floor; the former ps3eye1 is called ps3eye2 now
    now = [RIG[0], RIG[1], RIG[2], _node("ps3eye1", "5-9", 99.0, placed=False), _node("ps3eye2", "5-4", 3.0)]
    RigCalibration.of(now, 0.0, "test").save(f)
    assert _places(RigCalibration.load(f)) == {"kinect0": 0.0, "kinect1": 1.0, "ps3eye0": 2.0, "ps3eye2": 3.0}
    # Taken away again
    back = RigCalibration.load(f).for_cameras({n.cam_id: n.port for n in RIG})
    assert _places(back) == {"kinect0": 0.0, "kinect1": 1.0, "ps3eye0": 2.0, "ps3eye1": 3.0}


def test_listing_the_ports_works_without_cameras():
    assert all(isinstance(c, str) and isinstance(p, str) for c, p in usb_ports().items())
