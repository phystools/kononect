"""Linux binds a webcam driver of its own to the Kinect and the PS3 Eye. Kononect has to take the camera from it, and not offer it twice."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import bench_stream
from kononect.multikonnect import sources

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "firmware"))


class _Usb:
    """A camera held by a kernel driver, as libusb 1.0 on Linux shows it."""

    def __init__(self) -> None:
        self.auto = False

        def detach(_handle, on):
            self.auto = bool(on)
            return 0

        def claim(_handle, _number):
            return 0 if self.auto else -6

        self.libusb_set_auto_detach_kernel_driver = detach
        self.libusb_claim_interface = claim


def test_the_webcam_driver_of_linux_gives_up_the_camera(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    usb = _Usb()
    assert usb.libusb_claim_interface(None, 0) == -6               # what the reporter of this fault saw as "already in use"
    assert bench_stream.claim_interface(usb, None) == 0


@pytest.mark.parametrize("system", ["win32", "darwin"])
def test_other_systems_claim_as_before(monkeypatch, system):
    monkeypatch.setattr(sys, "platform", system)
    usb = _Usb()
    bench_stream.claim_interface(usb, None)
    assert not usb.auto


def test_firmware_tools_take_the_camera_too(monkeypatch):
    probe = pytest.importorskip("probe_ps1080")
    steps = []

    class Dev:
        def is_kernel_driver_active(self, _):
            return True

        def detach_kernel_driver(self, _):
            steps.append("detach")

    monkeypatch.setattr(probe.usb.util, "claim_interface", lambda *_: steps.append("claim"))
    monkeypatch.setattr(sys, "platform", "linux")
    probe.claim_camera(Dev())
    monkeypatch.setattr(sys, "platform", "win32")
    probe.claim_camera(Dev())
    assert steps == ["detach", "claim", "claim"]


@pytest.fixture
def linux(monkeypatch, tmp_path):
    """Three webcams in the eyes of Linux: a Kinect, a PS3 Eye and a real one."""
    for n, (vid, pid, bus, dev) in enumerate([("045e", "02ae", 1, 5), ("1415", "2000", 1, 6), ("046d", "082d", 1, 7)]):
        node = tmp_path / f"video{n}"
        (node / "device").mkdir(parents=True)
        for name, text in (("idVendor", vid), ("idProduct", pid), ("busnum", bus), ("devnum", dev), ("name", f"Camera {n}")):
            (node / name).write_text(f"{text}\n")
    opened = []

    class Capture:
        def __init__(self, index, *_):
            self.ok = (tmp_path / f"video{index}").exists()
            opened.append(index)

        def isOpened(self):
            return self.ok

        def read(self):
            return self.ok, np.zeros((480, 640, 3), np.uint8)

        def get(self, _):
            return 30.0

        def set(self, *_):
            return True

        def release(self):
            pass

    monkeypatch.setattr(sources, "_V4L_ROOT", tmp_path)
    monkeypatch.setattr(sources.platform, "system", lambda: "Linux")
    monkeypatch.setattr(sources.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(sources, "list_ps3_eye_devices", lambda: [{"device_index": 0, "bus": 1, "address": 6}])
    return opened


def test_kinect_and_ps3_eye_are_not_offered_as_webcams(linux):
    left_out = []
    assert [c["device_index"] for c in sources.list_uvc_cameras(_filtered_out=left_out)] == [2]
    assert not {0, 1} & set(linux)                                 # not even opened
    assert [c["reason"] for c in left_out] == ["duplicate_native_driver"] * 2


def _no_access(*_, **__):
    raise RuntimeError("no access")


def test_ps3_eye_without_usb_access_uses_its_own_webcam(linux, monkeypatch):
    monkeypatch.setattr(sources, "_OV534LibusbDriver", _no_access)
    eye = sources.PS3EyeNode(device_index=0)
    eye.start()
    eye.stop()
    assert linux == [1]                                            # and not /dev/video0, which is the Kinect


def test_ps3_eye_without_webcam_says_why(linux, monkeypatch):
    monkeypatch.setattr(sources, "_OV534LibusbDriver", _no_access)
    with pytest.raises(RuntimeError, match="no access"):
        sources.PS3EyeNode(bus=3, address=9).start()
    assert linux == []
