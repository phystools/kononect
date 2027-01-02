"""Line up each Kinect's depth picture with its color picture.

The lens constants in `kinect_turbo_capture` describe an average Kinect. Individual units differ: the depth picture can
sit 10-20 px away from where the color picture says it should be, a little larger or smaller, and slightly rotated.
Joints are found in color and then looked up in depth, so such an offset reads the depth beside a hand or shin instead of
on it, tilts the whole point cloud by a degree or two, and paints the wrong colors onto it.

`DepthRegistration` measures the difference from ordinary footage: outlines in depth must coincide with outlines in color,
at every distance at once. It then warps the depth picture, after which the shared constants hold for that unit.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np

from kinect_turbo_capture import CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB, T_IR_TO_RGB

_R = 26                    # largest offset searched, in color pixels
_PER_ROUND = 6             # frames per measurement
_MIN_EDGE_PX = 500
_LENS_MODEL = 2            # raise when the shared lens constants change: saved corrections belong to them


Warp = tuple[float, float, float, float]     # right px, down px, enlargement, clockwise turn in rad; about the picture center
IDENTITY: Warp = (0.0, 0.0, 0.0, 0.0)


def warp_depth(depth: np.ndarray, warp: Warp) -> np.ndarray:
    """Move, enlarge and turn a depth picture. Readings are moved, never mixed; uncovered pixels become 0 (no reading)."""
    if warp == IDENTITY:
        return depth
    h, w = depth.shape
    dx, dy, e, r = warp
    c, s = (1.0 + e) * np.cos(r), (1.0 + e) * np.sin(r)
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    M = np.array([[c, -s, cx + dx - c * cx + s * cy], [s, c, cy + dy - s * cx - c * cy]])
    return cv2.warpAffine(depth, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _outlines(depth_m: np.ndarray, rgb_bgr: np.ndarray, dcol: int) -> tuple[np.ndarray, np.ndarray] | None:
    """`(color edge strength, depth outline points in color pixels)`, or None if there are too few outlines."""
    if depth_m.shape != (480, 640):
        return None
    if rgb_bgr.shape[:2] != (480, 640):
        rgb_bgr = cv2.resize(rgb_bgr, (640, 480), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    grad = np.minimum(grad, float(np.percentile(grad[::4, ::4], 95)))
    grad = cv2.GaussianBlur((grad - float(grad.mean())) / max(float(grad.std()), 1e-3), (0, 0), 2.0)

    # The near side of every step in depth
    d = np.where(depth_m > 0.3, depth_m, np.nan).astype(np.float32)
    step = np.zeros(d.shape, dtype=bool)
    for ax, k in ((0, 3), (0, -3), (1, 3), (1, -3)):
        with np.errstate(invalid="ignore"):
            step |= (np.roll(d, k, axis=ax) - d) > 0.25
    step[:8] = step[-8:] = False
    step[:, :8] = step[:, -8:] = False
    v, u = np.nonzero(step)
    if u.size < _MIN_EDGE_PX:
        return None
    z = d[v, u]
    zr = z + float(T_IR_TO_RGB[2])
    pts = np.column_stack([
        ((u + 0.5 * dcol - CX_IR) * z / FX_IR + float(T_IR_TO_RGB[0])) * FX_RGB / zr + CX_RGB,
        ((v - CY_IR) * z / FY_IR + float(T_IR_TO_RGB[1])) * FY_RGB / zr + CY_RGB,
    ]).astype(np.float32)
    # Each distance counts alike: a cluttered back wall must not drown out the person in front of it
    band = np.digitize(z, (1.4, 1.9, 2.4, 2.9, 3.5))
    keep = np.concatenate([i[:: max(1, i.size // 500)][:500] for i in (np.flatnonzero(band == k) for k in range(6)) if i.size])
    return grad, pts[keep]


def outline_match(depth_m: np.ndarray, rgb_bgr: np.ndarray, dcol: int = 0) -> np.ndarray | None:
    """Agreement of depth and color outlines for every shift, `[dy + _R, dx + _R]`, or None if there are too few outlines."""
    o = _outlines(depth_m, rgb_bgr, dcol)
    return None if o is None else _shift_scores(*o)


def _shift_scores(grad: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = np.rint(pts).astype(int)
    q = q[(q[:, 0] >= 0) & (q[:, 0] < 640) & (q[:, 1] >= 0) & (q[:, 1] < 480)]
    mask = np.zeros((480, 640), np.float32)
    mask[q[:, 1], q[:, 0]] = 1.0
    pad = cv2.copyMakeBorder(grad, _R, _R, _R, _R, cv2.BORDER_CONSTANT, value=0.0)
    return cv2.matchTemplate(pad, mask, cv2.TM_CCORR) / max(float(mask.sum()), 1.0)


def _score(looks: list[tuple[np.ndarray, np.ndarray]], w: np.ndarray) -> float:
    """Mean color edge strength under the warped depth outlines."""
    c, s = (1.0 + w[2]) * np.cos(w[3]), (1.0 + w[2]) * np.sin(w[3])
    tot = 0.0
    for grad, p in looks:
        x, y = p[:, 0] - 319.5, p[:, 1] - 239.5
        q = np.column_stack([c * x - s * y + 319.5 + w[0], s * x + c * y + 239.5 + w[1]]).astype(np.float32)
        tot += float(cv2.remap(grad, q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0).mean())
    # Shrinking everything onto the picture's middle must not pay: large corrections cost a little
    return tot / len(looks) - 60.0 * float(w[2]) ** 2 - 60.0 * float(w[3]) ** 2


def _refine(looks: list[tuple[np.ndarray, np.ndarray]], dx: float, dy: float) -> tuple[np.ndarray, float]:
    """Climb from the best shift to the best shift, enlargement and turn together."""
    w = np.array([dx, dy, 0.0, 0.0])
    best = _score(looks, w)
    step = np.array([3.0, 3.0, 0.012, 0.010])
    while step[0] > 0.2:
        moved = False
        for i in range(4):
            for sg in (1.0, -1.0):
                t = w.copy()
                t[i] += sg * step[i]
                v = _score(looks, t)
                if v > best:
                    w, best, moved = t, v, True
        if not moved:
            step *= 0.5
    return w, best


class DepthRegistration:
    """Learns how each Kinect's depth picture has to be moved, in the background, and applies it."""

    def __init__(self, save_path: str | Path | None = None, *, every: int = 12, device_id: int | None = None) -> None:
        """With `device_id`, `apply` also smooths the pictures and sharpens their outlines on that GPU (`chrono_gpu_depth`)."""
        self.device_id = device_id
        self._refiner: Any = None
        self._refiner_lock = threading.Lock()
        self.save_path = Path(save_path) if save_path is not None else None
        self.every = max(1, int(every))
        self.warp: dict[str, Warp] = {}
        self._lock = threading.Lock()
        self._looks: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self._tick: dict[str, int] = {}
        self._votes: dict[str, list[np.ndarray]] = {}
        self._busy = False
        if self.save_path is not None and self.save_path.is_file():
            try:
                raw = json.loads(self.save_path.read_text(encoding="utf-8"))
                if raw.get("lens_model") == _LENS_MODEL:
                    self.warp = {str(k): tuple(float(x) for x in v) for k, v in raw["warp"].items() if len(v) == 4 and max(abs(v[0]), abs(v[1])) <= 45}  # type: ignore[misc]
            except Exception:
                self.warp = {}

    @property
    def refiner(self) -> Any:
        """The GPU refiner, built at first use; None without a Chrono GPU."""
        if self.device_id is not None and self._refiner is None:
            with self._refiner_lock:
                if self.device_id is not None and self._refiner is None:
                    try:
                        from ..chrono_gpu_depth import ChronoDepthRefiner

                        self._refiner = ChronoDepthRefiner(self.device_id)
                    except Exception as exc:
                        self.device_id = None
                        print(f"[DepthRegistration] depth smoothing needs a Chrono GPU ({exc}); using unsmoothed depth", flush=True)
        return self._refiner

    def begin(self, cam_id: str, depth_m: np.ndarray, rgb_bgr: np.ndarray | None = None, dcol: int = 0) -> bool:
        """Start `apply` on the GPU without waiting. True: pick the result up with `refiner.finish(cam_id)`."""
        if depth_m.shape != (480, 640) or self.refiner is None:
            return False
        self.refiner.begin(cam_id, depth_m, rgb_bgr, self.warp.get(cam_id, IDENTITY), dcol)
        return True

    def apply(self, cam_id: str, depth_m: np.ndarray, rgb_bgr: np.ndarray | None = None, dcol: int = 0) -> np.ndarray:
        w = self.warp.get(cam_id, IDENTITY)
        if depth_m.shape == (480, 640) and self.refiner is not None:
            return self.refiner.process(cam_id, depth_m, rgb_bgr, w, dcol)
        return warp_depth(depth_m, w) if depth_m.shape == (480, 640) else depth_m

    def observe(self, cam_id: str, depth_m: np.ndarray | None, rgb_bgr: np.ndarray | None, dcol: int = 0, *, sync: bool = False) -> None:
        """Look at one raw (unshifted) frame now and then. Costs a counter increment on all other frames."""
        t = self._tick[cam_id] = self._tick.get(cam_id, -1) + 1
        if t % self.every or depth_m is None or rgb_bgr is None or (len(self._votes.get(cam_id, ())) >= 6 and t % (self.every * 20)):
            return
        if sync:
            self._measure(cam_id, depth_m, rgb_bgr, dcol)
            return
        with self._lock:
            if self._busy:
                return
            self._busy = True
        args = (cam_id, depth_m.copy(), rgb_bgr.copy(), dcol)
        threading.Thread(target=self._measure_bg, args=args, name="DepthRegistration", daemon=True).start()

    def _measure_bg(self, *args: Any) -> None:
        try:
            self._measure(*args)
        except Exception as exc:
            print(f"[DepthRegistration] skipped: {exc}", flush=True)
        finally:
            self._busy = False

    def _measure(self, cam_id: str, depth_m: np.ndarray, rgb_bgr: np.ndarray, dcol: int) -> None:
        o = _outlines(depth_m, rgb_bgr, dcol)
        if o is None:
            return
        looks = self._looks.setdefault(cam_id, [])
        looks.append(o)
        if len(looks) < _PER_ROUND:
            return
        del self._looks[cam_id]
        m = np.mean([_shift_scores(*x) for x in looks], axis=0)
        iy, ix = np.unravel_index(int(np.argmax(m)), m.shape)
        yy, xx = np.ogrid[: m.shape[0], : m.shape[1]]
        elsewhere = float(m[(yy - iy) ** 2 + (xx - ix) ** 2 > 12**2].max())
        at_edge = min(iy, ix, 2 * _R - iy, 2 * _R - ix) < 2
        if at_edge or m[iy, ix] < 0.6 or m[iy, ix] - elsewhere < 0.15:
            return                                     # no single clear answer in this scene
        w, _ = _refine(looks, float(ix - _R), float(iy - _R))
        w[:2] *= FX_IR / FX_RGB                        # color pixels -> depth pixels
        votes = self._votes.setdefault(cam_id, [])
        votes.append(w)
        del votes[:-7]
        if len(votes) < 2:
            return
        v = np.array(votes)
        med = np.median(v, axis=0)
        reach = np.array([1.0, 1.0, 250.0, 250.0])      # effect in pixels toward the picture's edge
        if (np.abs(v - med) * reach).max(axis=1).mean() > 3.5:
            return
        old = np.array(self.warp.get(cam_id, IDENTITY))
        if float((np.abs(med - old) * reach).max()) < 2.0:       # smaller changes are measurement noise
            return
        self.warp[cam_id] = (round(float(med[0]), 1), round(float(med[1]), 1), round(float(med[2]), 4), round(float(med[3]), 4))
        w4 = self.warp[cam_id]
        print(f"[DepthRegistration] {cam_id}: depth picture moved {w4[0]:+.1f}, {w4[1]:+.1f} px, size {100 * w4[2]:+.1f} %, turn {np.degrees(w4[3]):+.1f} deg to match its color picture", flush=True)
        if self.save_path is not None:
            try:
                self.save_path.write_text(json.dumps({"lens_model": _LENS_MODEL, "warp": {k: list(x) for k, x in self.warp.items()}}, indent=1), encoding="utf-8")
            except Exception:
                pass


__all__ = ["IDENTITY", "DepthRegistration", "Warp", "outline_match", "warp_depth"]
