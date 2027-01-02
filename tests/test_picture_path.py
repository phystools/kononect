"""From the cameras to the tracker: nothing waits for the window, nothing is lost, nothing is torn."""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from types import SimpleNamespace

import numpy as np

from kononect.multikonnect.sources import CallbackCameraNode, KinectNode
from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality
from kononect.picture_feed import PictureFeed
from kononect.picture_mailbox import PictureMailbox


def test_mailbox_always_gives_the_newest_whole_picture() -> None:
    a = PictureMailbox(2)
    b = PictureMailbox(2, a.name)
    stop, torn, got = threading.Event(), [], []

    def read() -> None:
        last = 0
        while not stop.is_set():
            if b.newest(1) == last:
                time.sleep(0.0002)
                continue
            m = b.take(1)
            first, later = int(m.rgb[0, 0, 0]), (m.rgb[::97, ::89].min(), m.rgb[::97, ::89].max(), int(m.depth_mm[-1, -1]))
            if not (later[0] == later[1] == first == m.serial % 251 and later[2] == 1000 + m.serial % 251 and m.serial > last):
                torn.append((m.serial, first, later))
            last = m.serial
            got.append(last)

    try:
        assert b.take(0) is None and b.newest(0) == 0
        t = threading.Thread(target=read)
        t.start()
        color, depth = np.empty((480, 640, 3), np.uint8), np.empty((480, 640), np.float32)
        for i in range(1, 300):
            color[:], depth[:] = i % 251, (1000 + i % 251) * 1e-3
            a.put(1, color, depth, ts=float(i))
        time.sleep(0.05)
        stop.set()
        t.join()
        assert not torn and got[-1] == 299 and len(got) > 20
        a.put(0, np.full((240, 320, 3), 7, np.uint8), None, ts=1.5, fps=60.0)
        m = b.take(0)
        assert m.rgb.shape == (240, 320, 3) and m.depth_mm is None and m.ts == 1.5 and m.fps == 60.0
    finally:
        m = None
        b.close()
        a.close()


@dataclass
class _View:
    cam_id: str
    rgb_bgr: object = None
    depth_m: object = None
    dcol: int = 0
    flip_depth_x: bool = False
    ts: float = 0.0
    depth_ts: float = 0.0
    rest: dict = field(default_factory=dict)


def _view(**k) -> _View:
    own = {n: k.pop(n) for n in ("cam_id", "rgb_bgr", "depth_m", "dcol", "flip_depth_x", "ts", "depth_ts")if n in k}
    return _View(**own, rest=k)


class _Capture:
    """A Kinect that delivers what the test says."""

    def __init__(self) -> None:
        self.on_picture, self.in_step_ms, self.kinect_model = None, 0.2, "1473"
        self.p = SimpleNamespace(rgb_bgr=None, rgb_seq=0, rgb_ts=0.0, rgb_age_s=0.02, depth_m=None, depth_seq=0, depth_ts=0.0, depth_age_s=0.025, dcol=0, rgb_fps=30.0, depth_fps=30.0, rgb_lost=0, depth_lost=0, rgb_readout_s=0.02, depth_readout_s=0.02)

    def get_latest(self):
        return SimpleNamespace(**vars(self.p))

    def color(self, taken: float) -> None:
        self.p.rgb_bgr, self.p.rgb_ts, self.p.rgb_seq = np.zeros((480, 640, 3), np.uint8), taken + 0.02, self.p.rgb_seq + 1
        self.on_picture()

    def depth(self, taken: float) -> None:
        self.p.depth_m, self.p.depth_ts, self.p.depth_seq = np.ones((480, 640), np.float32), taken + 0.025, self.p.depth_seq + 1
        self.on_picture()


def _feed():
    node = KinectNode.__new__(KinectNode)
    node.cam_id, node.modality, node.flip_depth_x, node.unmirror_rgb = "kinect0", CameraModality.RGBD, False, True
    node.intrinsics = node.depth_intrinsics = CameraIntrinsics.kinect_rgb_vga()
    node.extrinsics, node.camera = CameraExtrinsics.identity_kononect_world(), _Capture()
    eye = CallbackCameraNode(cam_id="eye", modality=CameraModality.RGB, intrinsics=CameraIntrinsics.kinect_rgb_vga(), extrinsics=node.extrinsics, provider=None, label="")
    hold = SimpleNamespace(get_held_depth=lambda c: None, update_depth=lambda c, d, dcol, now, tdm_active: (d, dcol, d is not None))
    slow = threading.Event()

    def apply(*_):
        slow.wait(0.3)                                            # the display's preparation is stuck
        return np.zeros((480, 640), np.float32)

    reg = SimpleNamespace(warp={}, observe=lambda *a: None, apply=apply)
    got: list[tuple[float, list[_View]]] = []
    f = PictureFeed([node, eye], _view, hold, reg, lambda v: got.append((time.perf_counter(), v)))
    return f, node.camera, eye, got


def test_a_color_picture_waits_for_its_depth_but_not_for_the_display(monkeypatch) -> None:
    f, kinect, _, got = _feed()
    f.start()
    try:
        for i in range(8):
            t = time.perf_counter() - 0.02
            kinect.color(t)
            time.sleep(0.004)
            kinect.depth(t)
            time.sleep(0.012)
        assert f.error is None
        assert [round(v[0].ts - v[0].depth_ts, 3) for _, v in got] == [0.0] * 8        # all of them, each with the depth of its own moment
        t = time.perf_counter()
        kinect.color(t)                                           # its depth picture got lost
        time.sleep(0.05)
        assert len(got) == 9 and got[-1][0] - t < 0.03
    finally:
        f.stop()


def test_a_waiting_color_picture_does_not_hold_up_other_cameras() -> None:
    f, kinect, eye, got = _feed()
    f.start()
    try:
        t0 = time.perf_counter()
        kinect.color(t0)
        kinect.depth(t0)
        time.sleep(0.02)
        got.clear()
        t1 = time.perf_counter()
        kinect.color(t1)
        time.sleep(0.001)
        eye.push(rgb_bgr=np.zeros((480, 640, 3), np.uint8), timestamp=t1)
        time.sleep(0.003)
        seen = {v.cam_id: v.ts for v in got[0][1]} if got else {}
        assert seen.get("eye") == t1 and abs(seen["kinect0"] - t0) < 1e-6          # the eye at once, of the Kinect the picture before
    finally:
        f.stop()
