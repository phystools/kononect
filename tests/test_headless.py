"""The tracker without a window: settings, control panel, errors, and its life with Amethyst."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

import kononect.headless as hl
from occlusion_tracker_3d import Skeleton3DFrame

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _own_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("SETTINGS_FILE", "STATUS_FILE", "SDK_FILE", "LOG_FILE"):
        monkeypatch.setattr(hl, name, tmp_path / getattr(hl, name).name)
    monkeypatch.setattr(hl, "HOME", tmp_path)


def _skel(active: bool = True) -> Skeleton3DFrame:
    f32 = np.float32
    return Skeleton3DFrame(
        timestamp=time.perf_counter() - 0.02, joints_3d=np.ones((20, 3), f32), joints_vel=np.zeros((20, 3), f32),
        joints_2d=np.zeros((20, 2), f32), confidence=np.ones(20, f32), states=["VISIBLE"] * 20, occluded_time=np.zeros(20, f32),
        uncertainty_m=np.zeros(20, f32), torso_z=2.0, recommended_range="near", active=active,
    )


def _until(what, seconds: float = 5.0) -> None:
    end = time.time() + seconds
    while not what():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


@pytest.fixture
def tracker(monkeypatch: pytest.MonkeyPatch):
    """A tracker whose cameras and body model are replaced by `t.step`."""
    t = hl.HeadlessTracker(hl.Settings())
    t.step = lambda: (time.sleep(0.005), _skel())[1]
    t.sent, t.runs = [], []

    def track() -> None:
        t.runs.append(time.time())
        t._loop(lambda: t.step(), t.sent.append)

    monkeypatch.setattr(t, "_track", track)
    monkeypatch.setattr(t, "RETRY_S", 0.05)
    yield t
    t.step = lambda: None
    t.close()


@pytest.fixture
def panel(tracker):
    port, quit_evt = [0], threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", 0), hl._handler(tracker, port, quit_evt))
    port[0] = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(method: str, path: str, body: str | None = None, key: bool = True, host: str | None = None) -> tuple[int, bytes]:
        c = http.client.HTTPConnection("127.0.0.1", port[0], timeout=5)
        headers = ({hl.HEADER: "1"} if key else {}) | {"Host": host or f"127.0.0.1:{port[0]}"}
        c.request(method, path, body, headers)
        r = c.getresponse()
        return r.status, r.read()

    ask.quit = quit_evt
    yield ask
    server.shutdown()


def test_tracks_sends_and_stops(tracker) -> None:
    tracker.open()
    _until(lambda: tracker.state == "tracking" and len(tracker.sent) > 20)
    s = tracker.status()
    assert s["pose_hz"] > 20 and 10 < s["delay_ms"] < 80 and len(s["body"]["joints"]) == 20
    tracker.step = lambda: (time.sleep(0.005), _skel(False))[1]
    _until(lambda: tracker.state == "waiting")
    assert tracker.status()["body"] is None
    tracker.command("stop")
    _until(lambda: tracker.state == "stopped")
    tracker.command("start")
    _until(lambda: len(tracker.runs) == 2)


def test_tries_again_after_an_error_and_explains_it(tracker) -> None:
    from kononect.kinect_errors import KinectError

    def broken():
        raise KinectError(code="X", title="Kinect is busy", summary="Another program uses it.", fixes=("Close it.",))

    tracker.step = broken
    tracker.open()
    _until(lambda: tracker.state == "error" and len(tracker.runs) > 2)
    assert tracker.message == "Kinect is busy: Another program uses it."
    tracker.step = lambda: (time.sleep(0.005), _skel())[1]
    _until(lambda: tracker.state == "tracking")


def test_a_hanging_camera_is_reported(tracker) -> None:
    release = threading.Event()
    tracker.step = lambda: (release.wait(20), _skel())[1]
    tracker.open()
    _until(lambda: tracker.state == "error", 9.0)
    assert "does not answer" in tracker.message and any("Hangs at" in x for x in tracker.log_lines)
    release.set()
    _until(lambda: tracker.state == "tracking")


def test_compiling_at_first_use_is_no_camera_fault(tracker) -> None:
    scope: dict = {"time": time}
    exec(compile("def build(): time.sleep(6.5)", "site-packages/numba/core/compiler.py", "exec"), scope)
    tracker.step = lambda: (scope["build"](), _skel())[1]
    tracker.open()
    _until(lambda: "first use" in tracker.message, 9.0)
    assert tracker.state == "starting"
    tracker.step = lambda: (time.sleep(0.005), _skel())[1]
    _until(lambda: tracker.state == "tracking", 9.0)


def test_settings_survive_and_refuse_nonsense(tmp_path: Path) -> None:
    s = hl.Settings()
    assert s.set("quality", "mocap") and s.set("cameras_off", ["ps3eye1"]) and s.set("laser", False)
    assert not any((s.set("quality", "x"), s.set("laser", 1), s.set("cameras_off", "kinect0"), s.set("save", 1)))
    s.save()
    assert hl.Settings.load() == s
    hl.SETTINGS_FILE.write_text("[broken", encoding="utf-8")
    assert hl.Settings.load() == hl.Settings()


def test_panel_steers_the_tracker(tracker, panel) -> None:
    tracker.open()
    _until(lambda: tracker.state == "tracking")
    assert b"Kononect tracking" in panel("GET", "/", key=False)[1]
    assert json.loads(panel("GET", "/state")[1])["state"] == "tracking"
    assert panel("POST", "/", '{"do": "set", "value": {"quality": "mocap"}}')[0] == 200
    _until(lambda: len(tracker.runs) == 2)                    # quality needs a restart
    assert hl.Settings.load().quality == "mocap"
    for bad in ('{"do": "set", "value": {"quality": "x"}}', '{"do": "format"}', "[1]", "{"):
        assert panel("POST", "/", bad)[0] == 400
    assert panel("GET", "/picture/../../secret")[0] == 404
    assert panel("POST", "/", '{"do": "quit"}')[0] == 200 and panel.quit.is_set()


def test_other_web_pages_cannot_use_the_panel(tracker, panel) -> None:
    assert panel("POST", "/", '{"do": "quit"}', key=False)[0] == 403
    assert panel("GET", "/state", key=False)[0] == 403
    assert panel("GET", "/state", host="evil.example")[0] == 403
    assert not panel.quit.is_set()


def test_same_cameras_as_studio(monkeypatch: pytest.MonkeyPatch) -> None:
    import kononect.multikonnect.sources as src

    found = {
        "kinects": [{"status": "ready", "bus": 5, "address": 1}, {"status": "ready", "bus": 5, "address": 2}],
        "ps3_eyes": [{"bus": 3}], "webcams": [{"spec": "webcam:0:640x480@60"}],
    }
    monkeypatch.setattr(src, "discover_all_cameras", lambda **_k: {k: list(v) for k, v in found.items()})
    t = hl.HeadlessTracker(hl.Settings(cameras_off=["kinect1"]))
    use = t._find_cameras()
    assert [c["id"] for c in t.cameras] == ["kinect0", "kinect1", "ps3eye0"]
    assert [u.split(":")[0] for u in use] == ["kinect", "ps3eye"]
    assert "hub3" in use[0], "two Kinects on one USB bus need the slower camera speed"
    t.settings.cameras_off = ["kinect0", "kinect1"]
    with pytest.raises(RuntimeError, match="at least one Kinect"):
        t._find_cameras()
    found["kinects"] = [{"status": "busy"}]
    with pytest.raises(RuntimeError, match="another program"):
        t._find_cameras()


@pytest.mark.skipif(sys.platform != "win32", reason="the plugin is for Windows")
def test_ends_with_its_parent(tmp_path: Path) -> None:
    """The real program, without cameras: it must not outlive the Amethyst that started it."""
    env = os.environ | {"USERPROFILE": str(tmp_path), "KONONECT_NO_AUTOINSTALL": "1"}
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    code = ("import sys, kononect.headless as h\n"
            "h.HeadlessTracker._track = lambda self: self._loop(lambda: None, None)\n"
            f"sys.exit(h.main(['--port', '0', '--parent-pid', '{parent.pid}']))")
    child = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
    status, sdk = tmp_path / ".kononect" / "headless.json", tmp_path / ".kononect" / "sdk.json"
    try:
        _until(status.exists, 60.0)
        assert child.poll() is None and json.loads(sdk.read_text())["root"] == str(ROOT)
        parent.kill()
        assert child.wait(20) == 0
        assert json.loads(status.read_text())["state"] == "stopped"
    finally:
        parent.kill()
        child.kill()
