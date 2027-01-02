"""Body tracking for Amethyst without Studio (`kononect.headless`).

Uses the same cameras, alignment file and trackers as Studio, but no window: nothing is drawn unless the control panel is open.
The Amethyst plugin starts it and ends it together with Amethyst. By hand:

    python -m kononect.headless            # track, print the address of the panel
    python -m kononect.headless --panel    # also open the panel (or only the panel, if a tracker already runs)

The panel is a page served on this computer only (127.0.0.1).
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
import urllib.request

import numpy as np

HOME = Path.home() / ".kononect"          # not AppData: the plugin and all Python versions see the same files here
STATUS_FILE = HOME / "headless.json"
SETTINGS_FILE = HOME / "headless_settings.json"
SDK_FILE = HOME / "sdk.json"
LOG_FILE = HOME / "headless.log"
RIG_FILE = Path.home() / "Documents" / "KononectRecordings" / "multikonnect_rig.json"   # Studio's camera alignment
PORT = 47473
HEADER = "X-Kononect"                     # a web page elsewhere cannot send it, so it cannot steer the tracker

CHOICES: dict[str, tuple[str, ...]] = {
    "quality": ("balanced", "mocap", "fast"),
    "profile": ("auto", "safe", "hub3_40hz", "hub3_30hz", "ultra", "max", "extreme", "roi120"),
    "sync": ("auto", "fw_tdm", "opposite", "wireless_optical", "laser_gate", "none"),
    "range_mode": ("auto", "normal", "near", "ultra_near"),
    "ir_exposure": ("max_signal", "balanced", "turbo", "ultra_snr"),
}
NEEDS_RESTART = {"quality", "profile", "cameras_off", "webcams"}


@dataclass
class Settings:
    quality: str = "balanced"
    profile: str = "auto"
    sync: str = "auto"
    range_mode: str = "normal"
    ir_exposure: str = "max_signal"
    laser: bool = True
    webcams: bool = False                  # ordinary webcams only on request; Kinects and PS3 Eyes are always used
    cameras_off: list[str] = field(default_factory=list)

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        try:
            for k, v in json.loads(SETTINGS_FILE.read_text(encoding="utf-8")).items():
                s.set(k, v)
        except (OSError, ValueError, AttributeError):
            pass
        return s

    def set(self, name: str, value: Any) -> bool:
        """Take over one value. False if it is unknown or not allowed."""
        if name in CHOICES:
            if value not in CHOICES[name]:
                return False
        elif name in ("laser", "webcams"):
            if not isinstance(value, bool):
                return False
        elif name == "cameras_off":
            if not (isinstance(value, list) and all(isinstance(c, str) for c in value)):
                return False
        else:
            return False
        setattr(self, name, value)
        return True

    def save(self) -> None:
        HOME.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")


def register_sdk() -> None:
    """Note where this SDK lives, so that the Amethyst plugin can start it."""
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"python": sys.executable, "root": str(Path(__file__).resolve().parent.parent)})
        if not SDK_FILE.exists() or SDK_FILE.read_text(encoding="utf-8") != text:
            SDK_FILE.write_text(text, encoding="utf-8")
    except OSError:
        pass


def _explain(exc: Exception) -> str:
    """One line for the user. Kinect errors bring their own short text; the long one goes to the log."""
    title, summary = getattr(exc, "title", ""), getattr(exc, "summary", "")
    return f"{title}: {summary}" if title and summary else (str(exc).splitlines() or [repr(exc)])[0] or repr(exc)


class HeadlessTracker:
    """Cameras -> skeleton -> Amethyst, on one thread that can be started and stopped."""

    RETRY_S = 5.0

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.log_lines: deque[str] = deque(maxlen=300)
        self._log_file = None
        self.state = "stopped"             # stopped | starting | tracking | waiting | error
        self.message = ""
        self.wanted = False
        self._wake = threading.Event()
        self._quit = threading.Event()
        self._commands: deque[tuple[str, Any]] = deque()
        self.cameras: list[dict[str, Any]] = []
        self._cams: list[Any] = []         # the running Kinects
        self.skel: Any = None
        self.observations: dict[str, Any] = {}
        self.calibrated = False
        self.pose_hz = self.step_ms = self.delay_ms = 0.0
        self.backend = ""
        self.sync_mode = ""
        self._tracker: Any = None
        self._beat = 0.0                   # last sign of life of the tracking loop, 0 = not in it
        self._thread = threading.Thread(target=self._run, name="HeadlessTracking", daemon=True)

    # -- called from any thread
    def log(self, text: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {text}"
        self.log_lines.append(line)
        print(line, flush=True)
        try:
            if self._log_file is None:
                HOME.mkdir(parents=True, exist_ok=True)
                self._log_file = open(LOG_FILE, "w", encoding="utf-8")
            self._log_file.write(line + "\n")
            self._log_file.flush()
        except OSError:
            pass

    def open(self) -> None:
        self._thread.start()
        threading.Thread(target=self._watch, name="HeadlessWatch", daemon=True).start()
        self.start()

    def start(self) -> None:
        self.wanted = True
        self._wake.set()

    def stop(self) -> None:
        self.wanted = False
        self._wake.set()

    def close(self) -> None:
        self._quit.set()
        self.stop()
        if self._thread.is_alive():
            self._thread.join(timeout=15.0)

    def command(self, name: str, value: Any = None) -> bool:
        """Carry out one request of the panel. False if it makes no sense."""
        if name == "start":
            self.start()
        elif name == "stop":
            self.stop()
        elif name in ("align", "reset_background"):
            self._commands.append((name, None))
        elif name == "set" and isinstance(value, dict) and len(value) == 1:
            key, v = next(iter(value.items()))
            if not self.settings.set(str(key), v):
                return False
            self.settings.save()
            self._commands.append(("restart" if key in NEEDS_RESTART else "apply", key))
        else:
            return False
        return True

    def status(self) -> dict[str, Any]:
        """Everything the panel shows."""
        now = time.perf_counter()
        health = {}
        tracker = self._tracker
        if tracker is not None and hasattr(tracker, "get_camera_health"):
            health = tracker.get_camera_health()
        cams = []
        for c in self.cameras:
            o = self.observations.get(c["id"])
            h = health.get(c["id"])
            cams.append({
                **c,
                "fps": round(float(o.fps), 1) if o is not None else 0.0,
                "age_ms": round((now - o.timestamp) * 1e3) if o is not None else None,
                "align": h.state if h is not None else "",
                "error_px": round(float(h.median_err_px), 1) if h is not None else None,
            })
        body = None
        skel = self.skel
        if skel is not None and skel.active:
            s = skel.unmirrored()
            body = {"joints": np.round(s.joints_3d[:20], 3).tolist(), "conf": np.round(s.confidence[:20], 2).tolist(), "states": "".join(x[0] for x in s.states[:20])}
        return {
            "state": self.state, "message": self.message, "pose_hz": round(self.pose_hz, 1), "step_ms": round(self.step_ms, 1),
            "delay_ms": round(self.delay_ms), "backend": self.backend, "sync": self.sync_mode, "calibrated": self.calibrated,
            "cameras": cams, "body": body, "settings": asdict(self.settings), "choices": CHOICES, "log": list(self.log_lines)[-60:],
        }

    def picture(self, cam_id: str) -> bytes | None:
        """Small JPEG of a camera's newest picture. Only made when the panel asks."""
        import cv2

        o = self.observations.get(cam_id)
        if o is None:
            return None
        if o.rgb_bgr is not None:
            img = cv2.resize(o.rgb_bgr, (320, 240), interpolation=cv2.INTER_AREA)
        elif o.depth_m is not None:
            img = cv2.applyColorMap(cv2.resize(np.clip(o.depth_m * 60.0, 0, 255).astype(np.uint8), (320, 240)), cv2.COLORMAP_TURBO)
        else:
            return None
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()

    # -- tracking thread
    def _run(self) -> None:
        while not self._quit.is_set():
            if not self.wanted:
                self._set("stopped", "")
                self._wake.wait()
                self._wake.clear()
                continue
            try:
                self._set("starting", "Opening cameras")
                self._track()
            except Exception as exc:
                self._set("error", _explain(exc))
                self.log(f"{exc!r}. Next try in {self.RETRY_S:.0f} s")
                self._wake.clear()
                self._wake.wait(self.RETRY_S)
            finally:
                self._beat = 0.0
                self._tracker = None
                self.skel = None
                self.observations = {}
                self.pose_hz = self.step_ms = self.delay_ms = 0.0

    def _watch(self) -> None:
        """Say so when a step takes long, and why: compiling at first use, or a camera driver that does not answer."""
        told = False
        while not self._quit.wait(1.0):
            hangs = self._beat > 0.0 and time.perf_counter() - self._beat > 4.0
            if hangs and not told:
                where = traceback.format_stack(sys._current_frames().get(self._thread.ident or 0))
                if any("numba" in line for line in where):
                    self._set("starting", "Preparing for first use. This takes up to a few minutes after an update")
                else:
                    self.log("Hangs at:\n" + "".join(where[-8:]))
                    self._set("error", "A camera does not answer. Is another program using it?")
            told = hangs

    def _set(self, state: str, message: str) -> None:
        if (state, message) != (self.state, self.message):
            self.state, self.message = state, message
            if message:
                self.log(message)
            write_status(state, message)

    def _find_cameras(self) -> list[str]:
        from .multikonnect.cli import _build_auto_camera_specs
        from .multikonnect.kinect_sync import recommend_single_hub_profile
        from .multikonnect.sources import discover_all_cameras

        found = discover_all_cameras(probe_webcams=self.settings.webcams)
        if not self.settings.webcams:
            found["webcams"] = []
        kinects = list(found.get("kinects", []))
        ready = [k for k in kinects if str(k.get("status", "ready")) == "ready"]
        if not ready:
            busy = any(str(k.get("status")) == "busy" for k in kinects)
            raise RuntimeError(
                "The Kinect is used by another program. Close Kononect Studio or whatever uses it." if busy
                else "No Kinect found. Check its power supply and USB cable."
            )
        profile = self.settings.profile
        if profile == "auto" and len(ready) >= 2:
            buses = [k["bus"] for k in ready if k.get("bus") is not None]
            shared = max((buses.count(b) for b in buses), default=len(ready))
            if shared >= 2:
                profile, _ = recommend_single_hub_profile(shared, kinect_model="1473", tdm_active=True)
        specs = [s.replace(":auto", f":{profile}") if s.startswith("kinect:") else s for s in _build_auto_camera_specs(found)]
        self.cameras = [{"id": "".join(s.split(":")[:2]), "spec": s, "on": "".join(s.split(":")[:2]) not in self.settings.cameras_off, "note": ""} for s in specs]
        use = [c["spec"] for c in self.cameras if c["on"]]
        if not any(s.startswith("kinect:") for s in use):
            raise RuntimeError("Switch on at least one Kinect.")
        return use

    def _track(self) -> None:
        specs = self._find_cameras()
        if len(specs) == 1:
            self._track_one(specs[0])
        else:
            self._track_many(specs)

    def _track_one(self, spec: str) -> None:
        from .amethyst_stream import AmethystStream
        from .camera import KinectCamera
        from .multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation
        from .tracker import BodyTracker

        _, index, _, profile = spec.split(":")
        cam_id = f"kinect{index}"
        follow = self.settings.range_mode == "auto"
        cam = KinectCamera(profile=profile, range_mode="near" if follow else self.settings.range_mode, device_index=int(index))
        stream = AmethystStream(self.log)
        self._cams, self.sync_mode, self.calibrated = [cam], "", True
        intr, ext = CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world()
        self._set("starting", "Loading the tracker")
        with BodyTracker(quality=self.settings.quality, gpu="auto", async_neural_depth=True) as tracker:
            self.backend = str(getattr(tracker, "active_backend_display", tracker.gpu_profile.backend))
            try:
                cam.start()
                self._apply("ir_exposure")
                self._apply("laser")
                seq = 0

                def step() -> Any:
                    nonlocal seq
                    pkt = cam.get_latest()
                    if pkt.error_message:
                        raise RuntimeError(pkt.error_message)
                    if pkt.rgb_bgr is None or pkt.rgb_seq == seq:
                        return None
                    seq = pkt.rgb_seq
                    skel = tracker.step(pkt, camera=cam if follow else None)
                    ts = pkt.rgb_ts - 0.5 / max(pkt.rgb_fps, 30.0)
                    self.observations = {cam_id: CameraObservation(
                        cam_id=cam_id, modality=CameraModality.RGBD, timestamp=ts, intrinsics=intr, extrinsics=ext,
                        rgb_bgr=pkt.rgb_bgr[:, ::-1], depth_m=pkt.depth_m, fps=pkt.rgb_fps, seq=seq,
                    )}
                    return skel

                self._loop(step, lambda s: stream.publish(s, mirrored=True))
            finally:
                stream.close()
                cam.stop()

    def _track_many(self, specs: list[str]) -> None:
        from .amethyst_stream import AmethystStream, aimed_ahead_s
        from .multikonnect.kinect_sync import MultiKinectSyncCoordinator
        from .multikonnect.rig import MultikonnectRig, MultikonnectTracker
        from .multikonnect.sources import KinectNode, usb_ports
        from .multikonnect.types import RigCalibration
        from .recorder import _parse_recorder_cam_spec

        started: list[Any] = []
        failed: list[Exception] = []
        stream = tracker = None
        try:
            for i, spec in enumerate(specs):
                node = _parse_recorder_cam_spec(spec, i)
                row = next(c for c in self.cameras if c["spec"] == spec)
                if isinstance(node, KinectNode) and self.settings.range_mode != "auto":
                    node.camera._cap.range_mode = self.settings.range_mode
                try:
                    node.start()
                except Exception as exc:
                    row["note"] = _explain(exc)
                    self.log(f"{node.cam_id} did not start: {exc}")
                    if isinstance(node, KinectNode):
                        failed.append(exc)
                    continue
                started.append(node)
            if not any(isinstance(n, KinectNode) for n in started):
                raise failed[0]
            if len(started) == 1:
                raise RuntimeError("Only one camera started. Switch the others off to track with it alone.")
            self._cams = [n.camera for n in started if isinstance(n, KinectNode)]
            cal = None
            ports = usb_ports()
            for n in started:
                n.port = ports.get(n.cam_id, "")
            if RIG_FILE.is_file():
                try:
                    cand = RigCalibration.load(RIG_FILE).for_cameras({n.cam_id: n.port for n in started})
                    cal = cand if all(n.cam_id in cand.cameras for n in started if isinstance(n, KinectNode)) else None
                except Exception as exc:
                    self.log(f"Alignment file not readable: {exc}")
            self.calibrated = cal is not None
            if cal is None or len(cal.cameras) < len(started):
                from .studio import default_multikinect_extrinsics

                for i, (node, pose) in enumerate(zip(started, default_multikinect_extrinsics(len(started)))):
                    if cal is None or node.cam_id not in cal.cameras:
                        node.extrinsics, node.placed = pose, i == 0
            rig = MultikonnectRig(started, calibration=cal)
            self._set("starting", f"Loading the tracker for {len(started)} cameras")

            def new_sync() -> Any:
                return MultiKinectSyncCoordinator([n for n in started if isinstance(n, KinectNode)], mode=self.settings.sync, calibration=cal)

            self._new_sync = new_sync
            self._sync = new_sync()
            tracker = MultikonnectTracker(
                rig, quality=self.settings.quality, gpu="auto", use_cloud_fusion=True, tracking_detail="feet",
                sync_coordinator=self._sync, auto_recalibrate=True, calibration_save_path=str(RIG_FILE),
            )
            self._tracker = tracker
            self.backend = str(getattr(tracker, "active_backend_display", ""))
            if cal is None:
                tracker.trigger_recalibrate()
                self.log("Cameras are not aligned yet. Walk around for a few seconds, or align them in Studio.")
            else:
                for n in started:
                    if not n.placed:
                        tracker.trigger_recalibrate(n.cam_id)
                        self.log(f"{n.cam_id} is new and not aligned yet. Walk around for a few seconds.")
            self._sync.start()
            self.sync_mode = str(self._sync.active_mode)
            self._apply("ir_exposure")
            self._apply("laser")
            stream = AmethystStream(self.log)
            late = getattr(tracker, "max_late_s", None)
            silent: set[str] = set()

            def step() -> Any:
                frame = rig.grab_sync() if late is None else rig.grab_sync(late)
                if frame is None:
                    for n in started:
                        if getattr(n, "last_error", None) is not None:
                            raise n.last_error
                    return None
                self.observations = {**self.observations, **frame.observations}
                for cid, o in self.observations.items():
                    frozen = time.perf_counter() - o.timestamp > 3.0
                    if frozen and cid not in silent:
                        self.log(f"{cid} stopped sending pictures, going on without it")
                    (silent.add if frozen else silent.discard)(cid)
                return tracker.step(frame)

            self._loop(step, lambda s: stream.publish(s, ahead_s=aimed_ahead_s(tracker)))
        finally:
            sync, self._sync, self._tracker = self._sync, None, None
            for thing, end in ((sync, "stop"), (stream, "close"), (tracker, "close"), *((n, "stop") for n in started)):
                try:
                    if thing is not None:
                        getattr(thing, end)()
                except Exception as exc:
                    self.log(f"Closing: {exc!r}")

    def _loop(self, step: Any, publish: Any) -> None:
        last = time.perf_counter()
        while self.wanted and not self._quit.is_set():
            while self._commands:
                name, key = self._commands.popleft()
                if name == "restart":
                    self.log(f"Restarting with the new {key.replace('_', ' ')}")
                    return
                self._do(name, key)
            t0 = self._beat = time.perf_counter()
            skel = step()
            now = time.perf_counter()
            if skel is None:
                if now - last > 3.0:
                    self._set("waiting", "No pictures from the cameras")
                time.sleep(0.001)
                continue
            publish(skel)
            self.skel = skel
            k = 0.1
            self.step_ms += k * ((now - t0) * 1e3 - self.step_ms)
            self.pose_hz += k * (1.0 / max(now - last, 1e-3) - self.pose_hz)
            self.delay_ms += k * ((now - float(skel.timestamp)) * 1e3 - self.delay_ms)
            last = now
            self._set("tracking" if skel.active else "waiting", "" if skel.active else "Nobody in view")

    _sync: Any = None
    _new_sync: Any = None

    def _do(self, name: str, key: str | None) -> None:
        if name == "apply" and key is not None:
            self._apply(key)
        elif self._tracker is None:
            self.log("This needs two or more cameras")
        elif name == "align":
            self._tracker.trigger_recalibrate()
            self.log("Aligning cameras: walk around slowly, in view of all of them")
        elif name == "reset_background" and hasattr(self._tracker, "reset_splat_background"):
            self._tracker.reset_splat_background()
            self.log("Background forgotten")

    def _apply(self, key: str) -> None:
        """Give a setting to the running cameras."""
        s = self.settings
        caps = [c._cap for c in self._cams]
        if key == "ir_exposure":
            for c in caps:
                if hasattr(c, "set_ir_exposure_mode"):
                    c.set_ir_exposure_mode(s.ir_exposure)
        elif key == "range_mode" and s.range_mode != "auto":
            for c in caps:
                c.set_range_mode(s.range_mode)
        elif key == "laser":
            if not s.laser or self.state != "starting":
                for c in caps:
                    c.set_ir_laser(s.laser)
        elif key == "sync" and self._sync is not None:
            self._sync.stop()
            self._sync = self._new_sync()
            if hasattr(self._tracker, "sync_coordinator"):
                self._tracker.sync_coordinator = self._sync
            self._sync.start()
            self.sync_mode = str(self._sync.active_mode)


# ------------------------------------------------------------------------------------------------------------ panel
def _handler(tracker: HeadlessTracker, port: list[int], quit_evt: threading.Event) -> type[BaseHTTPRequestHandler]:
    page = (Path(__file__).resolve().parent / "assets" / "headless_panel.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a: Any) -> None:
            pass

        def _send(self, code: int, body: bytes = b"", kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _allowed(self) -> bool:
            # The name check keeps out web pages that point their own address at this computer
            host = self.headers.get("Host", "")
            ok = host in (f"127.0.0.1:{port[0]}", f"localhost:{port[0]}") and ((self.command == "GET" and self.path == "/") or self.headers.get(HEADER) == "1")
            if not ok:
                self._send(403)
            return ok

        def do_GET(self) -> None:
            if not self._allowed():
                return
            if self.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/state":
                self._send(200, json.dumps(tracker.status()).encode())
            elif self.path.startswith("/picture/"):
                jpg = tracker.picture(self.path[len("/picture/"):])
                self._send(200, jpg, "image/jpeg") if jpg else self._send(404)
            else:
                self._send(404)

        def do_POST(self) -> None:
            if not self._allowed():
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(size)) if 0 < size < 10_000 else {}
                name, value = str(req.get("do", "")), req.get("value")
            except (ValueError, AttributeError):
                self._send(400)
                return
            if name == "quit":
                self._send(200, b"{}")
                quit_evt.set()
                return
            self._send(200 if tracker.command(name, value) else 400, b"{}")

    return Handler


_status: dict[str, Any] = {}


def write_status(state: str, message: str) -> None:
    """For the plugin: where the panel is, and what to tell the user."""
    if not _status:
        return                             # not started from the command line
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        tmp = STATUS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({**_status, "state": state, "message": message}), encoding="utf-8")
        os.replace(tmp, STATUS_FILE)
    except OSError:
        pass


def running_panel() -> str | None:
    """Address of the panel of a tracker that already runs."""
    try:
        port = int(json.loads(STATUS_FILE.read_text(encoding="utf-8"))["port"])
        req = urllib.request.Request(f"http://127.0.0.1:{port}/state", headers={HEADER: "1"})
        with urllib.request.urlopen(req, timeout=1.0) as r:
            if "pose_hz" in json.loads(r.read()):
                return f"http://127.0.0.1:{port}/"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def open_panel(url: str) -> None:
    """In a window of its own if Edge is there, else in the browser."""
    for root in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        edge = Path(root or "") / "Microsoft" / "Edge" / "Application" / "msedge.exe"
        if root and edge.is_file():
            subprocess.Popen([str(edge), f"--app={url}", "--window-size=1100,820"])
            return
    import webbrowser

    webbrowser.open(url)


def _quit_with(pid: int, quit_evt: threading.Event) -> None:
    """End when that process ends, however it ends."""
    import ctypes

    k = ctypes.windll.kernel32
    k.OpenProcess.restype = ctypes.c_void_p
    handle = k.OpenProcess(0x00100000, False, pid)   # SYNCHRONIZE
    if handle:
        k.WaitForSingleObject(ctypes.c_void_p(handle), 0xFFFFFFFF)
    quit_evt.set()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Body tracking for Amethyst without Studio")
    ap.add_argument("--panel", action="store_true", help="Open the control panel")
    ap.add_argument("--port", type=int, default=PORT, help="Port of the control panel on this computer")
    ap.add_argument("--parent-pid", type=int, default=0, help="End together with this process (used by the Amethyst plugin)")
    ap.add_argument("--register", action="store_true", help="Only note where this SDK is, for the Amethyst plugin")
    a = ap.parse_args(argv)
    register_sdk()
    if a.register:
        return 0
    url = running_panel()
    if url is not None:
        print(f"Already running: {url}", flush=True)
        if a.panel:
            open_panel(url)
        return 0

    tracker = HeadlessTracker(Settings.load())
    quit_evt = threading.Event()
    port = [a.port]
    handler = _handler(tracker, port, quit_evt)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), handler)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)   # taken by another program
    server.daemon_threads = True
    port[0] = server.server_address[1]
    threading.Thread(target=server.serve_forever, name="Panel", daemon=True).start()
    url = f"http://127.0.0.1:{port[0]}/"
    _status.update(port=port[0], pid=os.getpid())
    write_status("starting", "")
    tracker.log(f"Panel: {url}")
    if a.parent_pid:
        threading.Thread(target=_quit_with, args=(a.parent_pid, quit_evt), daemon=True).start()
    if a.panel:
        open_panel(url)
    tracker.open()
    try:
        while not quit_evt.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    tracker.close()
    server.shutdown()
    write_status("stopped", "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
