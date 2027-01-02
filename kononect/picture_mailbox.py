"""Shared memory through which one process hands pictures to another without either waiting (`kononect.picture_mailbox`).

Each camera has three buffers. The writer fills one that is neither the newest nor being read, then declares it the newest. The reader
marks the newest one as being read and looks again whether it still is. So the writer never waits, the reader always gets the newest complete
picture, and no picture changes under its hands. There is one writer and one reader.
"""
from __future__ import annotations

from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import cv2
import numpy as np

_H, _W = 480, 640
_RGB, _DEPTH = _H * _W * 3, _H * _W * 2
_META = 128                                                       # bytes per buffer: 16 numbers
_BUFFER = _META + _RGB + _DEPTH
_HEAD = 64                                                        # bytes per camera: newest buffer, buffer being read
_FIELDS = ("serial", "ts", "depth_ts", "readout", "depth_readout", "fps", "dcol", "has_rgb", "small", "has_depth")


@dataclass
class Letter:
    """One camera's picture. The arrays are the shared memory itself: valid until the next `take` for this camera."""

    rgb: np.ndarray | None
    depth_mm: np.ndarray | None
    serial: int
    ts: float
    depth_ts: float
    readout: float
    depth_readout: float
    fps: float
    dcol: int


class PictureMailbox:
    def __init__(self, cameras: int, name: str | None = None) -> None:
        """Without a name, a new mailbox; with one, the other end of an existing one."""
        self.cameras = int(cameras)
        self._owner = name is None
        self._mem = SharedMemory(name=name, create=self._owner, size=self.size(self.cameras) if self._owner else 0)
        self.name = self._mem.name
        buf = self._mem.buf
        self._heads = [np.ndarray(2, np.int64, buf, i * _HEAD) for i in range(self.cameras)]
        start = self.cameras * _HEAD
        self._meta, self._rgb, self._depth = [], [], []
        for i in range(self.cameras):
            at = [start + (3 * i + k) * _BUFFER for k in range(3)]
            self._meta.append([np.ndarray(16, np.float64, buf, a) for a in at])
            self._rgb.append([np.ndarray((_H, _W, 3), np.uint8, buf, a + _META) for a in at])
            self._depth.append([np.ndarray((_H, _W), np.uint16, buf, a + _META + _RGB) for a in at])
        if self._owner:
            for h in self._heads:
                h[:] = -1
        self._count = [0] * self.cameras

    @staticmethod
    def size(cameras: int) -> int:
        return cameras * (_HEAD + 3 * _BUFFER)

    def put(self, camera: int, rgb: np.ndarray | None, depth_m: np.ndarray | None, **meta: float) -> None:
        head = self._heads[camera]
        k = next(i for i in range(3) if i != head[0] and i != head[1])
        small = rgb is not None and depth_m is None and rgb.shape == (_H // 2, _W // 2, 3)
        if small:                                                 # as it is: the tracker samples it better than an enlarged one
            self._rgb[camera][k].reshape(-1)[: rgb.size] = rgb.reshape(-1)
        elif rgb is not None:
            if rgb.shape[:2] == (_H, _W):
                cv2.copyTo(rgb, None, self._rgb[camera][k])
            else:
                cv2.resize(rgb, (_W, _H), dst=self._rgb[camera][k], interpolation=cv2.INTER_LINEAR)
        if depth_m is not None:
            d = depth_m if depth_m.shape == (_H, _W) else cv2.resize(depth_m, (_W, _H), interpolation=cv2.INTER_NEAREST)
            out = self._depth[camera][k]
            if d.dtype == np.uint16:
                np.copyto(out, d)
            else:
                cv2.multiply(np.ascontiguousarray(d, dtype=np.float32), 1000.0, dst=out, dtype=cv2.CV_16U)
                cv2.threshold(out, 65534, 0, cv2.THRESH_TOZERO_INV, dst=out)
        self._count[camera] += 1
        v: dict[str, Any] = {**meta, "serial": self._count[camera], "has_rgb": rgb is not None, "small": small, "has_depth": depth_m is not None}
        self._meta[camera][k][: len(_FIELDS)] = [float(v.get(f, 0.0)) for f in _FIELDS]
        head[0] = k

    def newest(self, camera: int) -> int:
        """Serial number of the newest picture, 0 if there is none yet."""
        k = int(self._heads[camera][0])
        return 0 if k < 0 else int(self._meta[camera][k][0])

    def take(self, camera: int) -> Letter | None:
        head = self._heads[camera]
        k = int(head[0])
        if k < 0:
            return None
        while True:
            head[1] = k
            now = int(head[0])
            if now == k:
                break
            k = now
        m = dict(zip(_FIELDS, self._meta[camera][k].tolist()))
        rgb = None
        if m["has_rgb"]:
            rgb = self._rgb[camera][k]
            if m["small"]:
                rgb = rgb.reshape(-1)[: _RGB // 4].reshape(_H // 2, _W // 2, 3)
        return Letter(
            rgb=rgb, depth_mm=self._depth[camera][k] if m["has_depth"] else None, serial=int(m["serial"]), ts=m["ts"], depth_ts=m["depth_ts"],
            readout=m["readout"], depth_readout=m["depth_readout"], fps=m["fps"], dcol=int(m["dcol"]),
        )

    def close(self) -> None:
        self._heads = self._meta = self._rgb = self._depth = []
        try:
            self._mem.close()
        except BufferError:                                       # somebody still holds a picture; the memory goes with the process
            pass
        if self._owner:
            try:
                self._mem.unlink()
            except FileNotFoundError:
                pass


__all__ = ["Letter", "PictureMailbox"]
