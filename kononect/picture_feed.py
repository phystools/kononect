"""Brings pictures from the cameras to the tracker without a detour through Studio's window (`kononect.picture_feed`).

The window's loop used to ask every camera for its latest picture every 16 ms, prepare them, and hand them on. A picture waited for the
loop, and when drawing took long, pictures were missed altogether. Here a thread of its own sleeps until a camera delivers a picture,
and passes it on at once, untouched: the tracker lines up depth with color by itself, overlapped with its other work. What the window shows
is prepared on a second thread, which waits for the GPU as long as it has to without holding up the first.

A Kinect's depth picture arrives some milliseconds after the color picture of the same moment. The tracker reads the joints' depth from it, so a
color picture waits for it, but not for longer than `PAIR_S`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import threading
import time
from typing import Any

import cv2
import numpy as np

from .multikonnect.depth_registration import IDENTITY
from .multikonnect.sources import CameraNode, KinectNode

PAIR_S = 0.009               # s that a color picture waits for its depth picture
SAME_S = 0.012               # s apart that both may have been taken


class _Kinect:
    """What is kept between two looks at one Kinect."""

    def __init__(self) -> None:
        self.seqs = (-1, -1)
        self.ts = self.depth_ts = 0.0
        self.came = 0.0                                           # when the color picture was first seen
        self.ring: list[np.ndarray | None] = [None] * 4
        self.at = 0
        self.rgb: np.ndarray | None = None


class PictureFeed:
    """Call `start`, then `latest` for display. `deliver` gets the views as soon as there is a new color picture; it must not block."""

    def __init__(
        self,
        nodes: list[CameraNode],
        make_view: Callable[..., Any],
        hold: Any,
        registration: Any,
        deliver: Callable[[list[Any]], None],
        sync_mode: Callable[[], str] = lambda: "",
        accent: Callable[[int], tuple[int, int, int]] = lambda i: (255, 255, 255),
    ) -> None:
        self.nodes, self.make_view, self.hold, self.registration = list(nodes), make_view, hold, registration
        self.deliver, self.sync_mode, self.accent = deliver, sync_mode, accent
        self._kinects = {n.cam_id: _Kinect() for n in self.nodes if isinstance(n, KinectNode)}
        self._ready: dict[str, Any] = {}                          # the last complete view per camera
        self._pause = 0.005 if any(getattr(n, "_provider", None) is not None for n in self.nodes) else 0.05      # some have to be asked
        self._sent: dict[str, float] = {}                         # time stamp of the last picture handed to the tracker, per camera
        self._wake, self._show, self._stop = threading.Event(), threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._raw: list[Any] = []                                 # newest pictures as they came
        self._views: list[Any] = []                               # the same, prepared for display
        self._generation = 0
        self._lined_up: dict[str, tuple[Any, tuple[float, ...], np.ndarray]] = {}
        self._threads: list[threading.Thread] = []
        self.error: BaseException | None = None

    def start(self) -> None:
        for n in self.nodes:
            (n.camera if isinstance(n, KinectNode) else n).on_picture = self._wake.set
        self._threads = [threading.Thread(target=t, name=n, daemon=True) for t, n in ((self._run, "PictureFeed"), (self._prepare, "PictureDisplay"))]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        self._show.set()
        for n in self.nodes:
            (n.camera if isinstance(n, KinectNode) else n).on_picture = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def latest(self) -> tuple[list[Any], int]:
        """The newest views of all cameras for display, and a number that changes with every new picture."""
        with self._lock:
            return self._views, self._generation

    # ------------------------------------------------------------
    def _run(self) -> None:
        wait = 0.05
        while not self._stop.is_set():
            self._wake.wait(wait)
            self._wake.clear()
            if self._stop.is_set():
                return
            try:
                wait = self._look(time.perf_counter())
                self.error = None
            except Exception as exc:                              # a camera that is being unplugged must not end the feed
                self.error, wait = exc, 0.05

    def _look(self, now: float) -> float:
        """One round over all cameras. Returns how long to sleep at most."""
        views, news, changed, wait, waiting = [], False, False, self._pause, set()
        for i, n in enumerate(self.nodes):
            if isinstance(n, KinectNode):
                v, new, rest = self._kinect(n, self.accent(i), now)
                wait = min(wait, rest)
                if rest < 0.05:
                    waiting.add(n.cam_id)
            else:
                v, new = self._webcam(n, self.accent(i))
            if v is None:
                continue
            views.append(v)
            changed = changed or new
            if n.cam_id not in waiting:
                self._ready[n.cam_id] = v
                news = news or self._sent.get(n.cam_id) != v.ts
        if news:
            # Of a camera whose color picture still waits for its depth, the tracker gets the pictures before
            pairs = [self._ready[v.cam_id] for v in views if v.cam_id in self._ready]
            for v in pairs:
                self._sent[v.cam_id] = v.ts
            self.deliver(pairs)
        if changed:
            self._raw = views
            self._show.set()
        return max(wait, 0.0005)

    def _kinect(self, n: KinectNode, color: tuple[int, int, int], now: float) -> tuple[Any, bool, float]:
        """View, whether it holds something new, and s until its color picture stops waiting for depth (0.05: does not wait)."""
        k, p = self._kinects[n.cam_id], n.camera.get_latest()
        seqs = (int(p.rgb_seq), int(p.depth_seq))
        new_rgb, new_depth = seqs[0] != k.seqs[0], seqs[1] != k.seqs[1]
        k.seqs = seqs
        mode = self.sync_mode()
        if p.rgb_bgr is not None and (new_rgb or k.rgb is None):
            k.ts = float(p.rgb_ts) - p.rgb_age_s if p.rgb_ts > 0.0 else now
            k.came = now
            if n.unmirror_rgb:
                k.at = (k.at + 1) % len(k.ring)
                if k.ring[k.at] is None or k.ring[k.at].shape != p.rgb_bgr.shape:
                    k.ring[k.at] = np.empty_like(p.rgb_bgr)
                k.rgb = cv2.flip(p.rgb_bgr, 1, dst=k.ring[k.at])
            else:
                k.rgb = p.rgb_bgr
        elif p.rgb_bgr is None and new_depth:
            k.ts = float(p.depth_ts) - p.depth_age_s if p.depth_ts > 0.0 else now
            k.came = -1.0                                         # nothing to wait for
        held = self.hold.get_held_depth(n.cam_id)
        if new_depth or held is None:
            depth, dcol, fresh = self.hold.update_depth(n.cam_id, p.depth_m, int(p.dcol), now, tdm_active=mode.lower() in ("fw_tdm", "wireless_optical", "laser_gate", "tdm"))
        else:
            depth, dcol, fresh = held[0], held[1], False
        if fresh:
            k.depth_ts = float(p.depth_ts) - p.depth_age_s if p.depth_ts > 0.0 else now
        rest = 0.05
        if n.camera.in_step_ms is not None and k.depth_ts < k.ts - SAME_S and 0.0 <= now - k.came < PAIR_S:
            rest = PAIR_S - (now - k.came)
        v = self.make_view(
            cam_id=n.cam_id, rgb_bgr=k.rgb, depth_m=depth, dcol=dcol, extrinsics=n.extrinsics, intrinsics=n.intrinsics,
            depth_intrinsics=n.depth_intrinsics, flip_depth_x=n.flip_depth_x, depth_is_kinect_ir=True, color_bgr=color,
            rgb_fps=float(p.rgb_fps), depth_fps=float(p.depth_fps), rgb_lost=int(p.rgb_lost), depth_lost=int(p.depth_lost),
            depth_clean=depth is not None, sync_tag=mode, model_tag=n.kinect_model, ts=k.ts, depth_ts=k.depth_ts,
            readout_s=float(p.rgb_readout_s), depth_readout_s=float(p.depth_readout_s), in_step_ms=n.camera.in_step_ms,
        )
        return v, new_rgb or fresh, rest

    def _prepare(self) -> None:
        """Line up depth with color for the window."""
        while not self._stop.is_set():
            self._show.wait(0.05)
            if self._stop.is_set():
                return
            if not self._show.is_set():
                continue
            self._show.clear()
            views = []
            for v in self._raw:
                if v.depth_m is not None and v.cam_id in self._kinects and not v.flip_depth_x:
                    warp, old = self.registration.warp.get(v.cam_id, IDENTITY), self._lined_up.get(v.cam_id)
                    if old is None or old[0] != v.depth_ts or old[1] != warp:
                        try:
                            self.registration.observe(v.cam_id, v.depth_m, v.rgb_bgr, int(v.dcol))
                            old = self._lined_up[v.cam_id] = v.depth_ts, warp, self.registration.apply(v.cam_id, v.depth_m, v.rgb_bgr, int(v.dcol))
                        except Exception as exc:
                            self.error = exc
                    if old is not None:
                        v = replace(v, depth_m=old[2])
                views.append(v)
            with self._lock:
                self._views = views
                self._generation += 1

    def _webcam(self, n: CameraNode, color: tuple[int, int, int]) -> tuple[Any, bool]:
        o = n.get_latest()
        if o is None:
            return None, False
        v = self.make_view(
            cam_id=n.cam_id, rgb_bgr=o.rgb_bgr, depth_m=o.depth_m, dcol=int(o.dcol), extrinsics=n.extrinsics, intrinsics=n.intrinsics,
            depth_intrinsics=o.depth_intrinsics, flip_depth_x=bool(o.flip_depth_x), depth_is_kinect_ir=bool(o.depth_is_kinect_ir), color_bgr=color,
            rgb_fps=float(o.fps), depth_fps=float(o.fps) if o.depth_m is not None else 0.0, model_tag=n.modality.value, ts=float(o.timestamp),
            readout_s=float(o.readout_s),
        )
        return v, self._sent.get(n.cam_id) != v.ts


__all__ = ["PictureFeed"]
