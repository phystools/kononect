"""Slow, careful refinement of camera poses while people simply use the tracker.

`AutoRecalibrator` reacts to a bumped camera within seconds from about a hundred joint samples. That is enough to find
a camera again, but not to place it well: 2D joints are off by 10-30 px on loose clothing, so a pose fitted to a few
seconds of them stays off by many centimeters. This module keeps collecting for as long as the tracker runs:

  - joints from all over the room, thinned so that standing still in one place does not dominate,
  - the floor as each depth camera sees it. Cameras must agree on its height, which joints cannot fix well. Its tilt
    counts only loosely: a camera that sees a few patches of floor between furniture misjudges it by degrees,
  - joints that two neighbouring RGB cameras see at the same moment. The detector makes nearly the same mistake in both
    pictures, so they fix the cameras' poses relative to each other precisely,
  - lenses keep their known focal length: fitting it together with the pose makes both worse.

All cameras are solved together. One after another, an error of the second Kinect would be handed on to every camera that is
placed by its joints; together, each pair of views holds both of its cameras in place.

Samples are split by time into two halves, each solved on its own. New poses are accepted only if both halves lead to the
same ones.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import threading
import time
from typing import Any, Callable

import numpy as np

from .cloud_fusion import estimate_floor_plane_from_depth
from .solver import _sample_kinect_rgbd_3d_cam
from .types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation

_JOINTS = np.array((5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
_MIRROR = np.array((1, 0, 3, 2, 5, 4, 7, 6, 9, 8))      # left <-> right, as positions in _JOINTS
_FLIP_Y = np.array((1.0, -1.0, 1.0))
_BLOCK_S = 2.0            # samples alternate between the two halves in blocks of this length
_CELL_M = 0.20            # one spot in the room...
_PER_CELL = 6             # ...keeps this many samples per joint and half
_EFFECTIVE_N = 60.0       # joint samples are strongly correlated; together they count as this many independent ones


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array(((0.0, -k[2], k[1]), (k[2], 0.0, -k[0]), (-k[1], k[0], 0.0)))
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _moved(ext: CameraExtrinsics, d: np.ndarray) -> CameraExtrinsics:
    """`ext` turned by `d[:3]` (radians) about the camera itself and shifted by `d[3:]` (meters, world)."""
    c = ext.camera_center_world() + d[3:]
    R = _rodrigues(d[:3]) @ np.asarray(ext.R_world_to_cam, dtype=np.float64)
    return CameraExtrinsics(R_world_to_cam=R, t_world_to_cam=-R @ (c * _FLIP_Y))


def fit_floor(obs: CameraObservation) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Floor seen by a depth camera: `(unit normal pointing up, point on it, readings on it)`, in OpenCV coordinates."""
    est = estimate_floor_plane_from_depth(
        obs.depth_m, depth_intrinsics=obs.depth_intrinsics, dcol=int(obs.dcol), flip_depth_x=bool(obs.flip_depth_x),
        depth_is_kinect_ir=bool(obs.depth_is_kinect_ir),
    )
    if est is None:
        return None
    from .cloud_fusion import backproject_depth_to_world

    pts, _ = backproject_depth_to_world(
        obs.depth_m, None, depth_intrinsics=obs.depth_intrinsics, dcol=int(obs.dcol), flip_depth_x=bool(obs.flip_depth_x),
        depth_is_kinect_ir=bool(obs.depth_is_kinect_ir), stride=4,
    )
    if pts.shape[0] < 400:
        return None
    P = pts.astype(np.float64)
    n = np.asarray(est.normal, dtype=np.float64)
    m = -float(est.height_m) * n
    for tol in (0.08, 0.05, 0.04, 0.04):
        near = P[np.abs((P - m) @ n) < tol]
        if near.shape[0] < 300:
            return None
        m = near.mean(axis=0)
        q = near - m
        n2 = np.linalg.eigh(q.T @ q)[1][:, 0]
        n = n2 if n2 @ n > 0 else -n2
    return n * _FLIP_Y, m * _FLIP_Y, int(near.shape[0])


@dataclass
class _Samples:
    """Joint sightings of one camera pair, thinned per spot, joint and half."""

    cells: dict[tuple, list[np.ndarray]] = field(default_factory=dict)
    seen: int = 0

    def add(self, half: int, joint: int, where: np.ndarray, row: np.ndarray, rng: np.random.Generator) -> None:
        self.seen += 1
        key = (half, joint, *np.floor(where / _CELL_M).astype(int).tolist())
        cell = self.cells.setdefault(key, [])
        if len(cell) < _PER_CELL:
            cell.append(row)
        else:  # prefer recent sightings, so that a camera that moved is followed
            cell[int(rng.integers(_PER_CELL))] = row

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        rows, half = [], []
        for key, cell in self.cells.items():
            rows += cell
            half += [key[0]] * len(cell)
        return (np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 6))), np.asarray(half, dtype=int)


@dataclass
class _Block:
    """Samples of one ordered camera pair. `a` in the first camera's coordinates, `b` as seen by the second."""

    src: str
    dst: str
    src_depth: bool               # a: 3D joints; otherwise lines of sight (z = 1)
    lens: CameraIntrinsics | None  # None: b is 3D as well; otherwise b is in pixels of this lens
    a: np.ndarray
    b: np.ndarray
    half: np.ndarray

    @property
    def sigma(self) -> float:
        return 0.06 if self.lens is None else (12.0 if self.src_depth else 3.0)

    def residual(self, es: CameraExtrinsics, ed: CameraExtrinsics, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Meters between 3D joints, pixels between projected and detected joints, or pixels off the other camera's line of sight."""
        if self.lens is None:
            return ed.cam_to_world(b) - es.cam_to_world(a)
        if self.src_depth:
            uv, z = ed.project_world(es.cam_to_world(a), self.lens)
            r = uv - b[:, :2]
            r[z < 0.2] = 200.0
            return np.clip(r, -200.0, 200.0)
        p, zp = ed.project_world(es.cam_to_world(a), self.lens)
        q, zq = ed.project_world(es.cam_to_world(4.0 * a), self.lens)
        t = q - p
        r = ((b[:, 0] - p[:, 0]) * t[:, 1] - (b[:, 1] - p[:, 1]) * t[:, 0]) / np.maximum(np.linalg.norm(t, axis=1), 1.0)
        r[(zp < 0.2) | (zq < 0.2)] = 100.0
        return np.clip(r, -100.0, 100.0)[:, None]


@dataclass
class RefineReport:
    cam_id: str
    accepted: bool
    before: float                 # systematic error on held-out samples: cm for depth cameras, px for RGB cameras
    after: float
    moved_cm: float
    turned_deg: float
    floor_before_cm: float = 0.0  # height difference between this camera's floor and the reference camera's
    floor_after_cm: float = 0.0


class FloorTracker:
    """The floor plane in world coordinates, from all depth cameras together.

    Neither floors nor cameras move by themselves. As long as new looks agree with the earlier ones, the next one comes twice as late.
    With `background`, a look takes place on a thread of its own, and poses do not wait for it.
    """

    SLOWEST = 64                         # times `every`: about half a minute

    def __init__(self, every: int = 30, keep: int = 11, background: bool = False, on_fit: Callable[[str, tuple], None] | None = None) -> None:
        self.every, self.keep = int(every), int(keep)
        self.background, self.on_fit = bool(background), on_fit
        self._fits: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {}
        self._tick = self._next = self._looks = 0
        self._slow = 1
        self._thread: threading.Thread | None = None
        self._found: list[tuple[str, tuple | None]] = []
        self.plane: tuple[np.ndarray, float] | None = None       # (up, up @ point)

    def observe(self, observations: dict[str, CameraObservation]) -> tuple[np.ndarray, float] | None:
        cams = [o for o in observations.values() if o.depth_m is not None and o.depth_m.size > 0]
        t, self._tick = self._tick, self._tick + 1
        busy = self._thread is not None and self._thread.is_alive()
        if cams and t >= self._next and not busy:
            o = cams[self._looks % len(cams)]                     # cameras take turns
            self._looks += 1
            # A few looks right away, then rarely
            self._next = t + (3 if self._looks < 4 * len(cams) else self.every * self._slow)
            if self.background:
                self._thread = threading.Thread(target=self._look, args=(replace(o, depth_m=o.depth_m.copy()),), name="Floor", daemon=True)
                self._thread.start()
            else:
                self._look(o)
        if not self._found:
            return self.plane
        found, self._found = self._found, []
        for cid, fl in found:
            if fl is None:
                continue
            self._slow = min(2 * self._slow, self.SLOWEST) if self._agrees(self._fits.get(cid, []), fl) else 1
            self._fits.setdefault(cid, []).append(fl)
            del self._fits[cid][: -self.keep]
            if self.on_fit is not None:
                self.on_fit(cid, fl)
        planes = []
        for c in cams:
            f = self._fits.get(c.cam_id)
            if not f:
                continue
            n = np.median([a[0] for a in f], axis=0)
            m = np.median([a[1] for a in f], axis=0)
            org, tip, m_w = c.extrinsics.cam_to_world(np.array([np.zeros(3), n / np.linalg.norm(n), m]))
            planes.append((float(np.median([a[2] for a in f])), tip - org, m_w))
        if planes:
            planes.sort(key=lambda p: -p[0])
            _, n0, m0 = planes[0]
            same = [p for p in planes if p[1] @ n0 > math.cos(math.radians(12.0)) and abs((p[2] - m0) @ n0) < 0.30]
            w = np.array([p[0] for p in same]) / sum(p[0] for p in same)
            up = np.sum([a * p[1] for a, p in zip(w, same)], axis=0)
            up /= np.linalg.norm(up)
            self.plane = (up, float(np.sum([a * (p[2] @ up) for a, p in zip(w, same)])))
        return self.plane

    def look_again(self) -> None:
        """Something about the cameras has changed: look often for a while."""
        self._slow = 1
        self._next = min(self._next, self._tick + self.every)

    def _look(self, o: CameraObservation) -> None:
        try:
            fl = fit_floor(o)
        except Exception:                                         # one picture without a floor is nothing special
            fl = None
        self._found = [*self._found, (o.cam_id, fl)]

    @staticmethod
    def _agrees(before: list[tuple[np.ndarray, np.ndarray, int]], fl: tuple[np.ndarray, np.ndarray, int]) -> bool:
        if len(before) < 3:
            return False
        n = np.median([f[0] for f in before], axis=0)
        n /= np.linalg.norm(n)
        m = np.median([f[1] for f in before], axis=0)
        return bool(fl[0] @ n > math.cos(math.radians(2.0)) and abs((fl[1] - m) @ n) < 0.03)


class RigRefiner:
    """Collects samples in `observe` and refines all non-reference cameras on a background thread.

    Once the poses no longer change, it looks less often and solves ever more rarely, until something is forgotten.
    """

    def __init__(
        self,
        rig: Any,
        ref_cam_id: str | None,
        on_commit: Callable[[str, CameraExtrinsics, RefineReport], None],
        *,
        enabled: bool = True,
        solve_every_s: float = 20.0,
        min_conf: float = 0.62,
        own_floor: bool = True,
    ) -> None:
        """`own_floor`: measure the floor here; otherwise somebody else does and calls `add_floor`."""
        self.rig = rig
        self.own_floor = bool(own_floor)
        self.ref_cam_id = ref_cam_id
        self.on_commit = on_commit
        self.enabled = bool(enabled)
        self.solve_every_s = self._pause_s = float(solve_every_s)
        self.min_conf = float(min_conf)
        self.every = 2                       # looks at every second call
        self.last_reports: dict[str, RefineReport] = {}
        self._rng = np.random.default_rng(0)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._pairs: dict[tuple[str, str], _Samples] = {}
            self._floors: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
            self._prev: dict[str, tuple[float, np.ndarray]] = {}
            self._t0: float | None = None
            self._last_solve = -1e9
            self._tick = 0
            self._pause_s = self.solve_every_s

    def forget(self, cam_id: str) -> bool:
        """Drop everything learned about a camera, for example because it was bumped. True if there was anything."""
        with self._lock:
            old = [k for k in self._pairs if cam_id in k]
            for k in old:
                del self._pairs[k]
            had = self._floors.pop(cam_id, None) is not None or bool(old)
            if had:
                self._pause_s = self.solve_every_s
            return had

    def add_floor(self, cam_id: str, fit: tuple) -> None:
        with self._lock:
            self._floors.setdefault(cam_id, []).append(fit)
            del self._floors[cam_id][:-15]

    # ------------------------------------------------------------ collecting
    def _lift(self, obs: CameraObservation, k: np.ndarray) -> np.ndarray:
        """Joints in the camera's own 3D coordinates, NaN where depth or detection is not trustworthy."""
        out = np.full((len(_JOINTS), 3), np.nan)
        w, h = float(obs.intrinsics.width), float(obs.intrinsics.height)
        for i, j in enumerate(_JOINTS):
            u, v, c = float(k[j, 0]), float(k[j, 1]), float(k[j, 2])
            if c < self.min_conf or not (8 < u < w - 8 and 8 < v < h - 8):
                continue
            z = _sample_kinect_rgbd_3d_cam(obs, u, v, joint_idx=int(j), apply_joint_radius=True)
            if z is None or not 0.45 < z < 4.0:
                continue
            x, y = obs.intrinsics.undistort_point(u, v)
            out[i] = (x * z, y * z, z)
        return out

    def _usable(self, k: np.ndarray, o: CameraObservation) -> np.ndarray:
        w, h = float(o.intrinsics.width), float(o.intrinsics.height)
        return (k[:, 2] >= self.min_conf) & (k[:, 0] > 8) & (k[:, 0] < w - 8) & (k[:, 1] > 8) & (k[:, 1] < h - 8)

    def observe(self, observations: dict[str, CameraObservation], poses_2d: dict[str, np.ndarray], *, sync: bool = False) -> None:
        if not self.enabled or self.ref_cam_id is None or len(observations) < 2:
            return
        self._tick += 1
        if self._tick % (self.every * (4 if self._pause_s > 2.0 * self.solve_every_s else 1)):
            return
        now = max(o.timestamp for o in observations.values())
        if self._t0 is None or now < self._t0:
            self._t0 = self._last_solve = now
        lifted: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
        for cid, o in observations.items():
            if o.depth_m is None or o.depth_m.size == 0:
                continue
            if self.own_floor and self._tick % (30 * self.every) == self.every:
                fl = fit_floor(o)
                if fl is not None:
                    self.add_floor(cid, fl)
            k = poses_2d.get(cid)
            if k is None or o.rgb_bgr is None:
                continue
            p = self._lift(o, k)
            prev = self._prev.get(cid)
            self._prev[cid] = (o.timestamp, p)
            if prev is None or not 0.0 < o.timestamp - prev[0] < 0.25:
                continue
            vel = (p - prev[1]) / (o.timestamp - prev[0])
            vel[np.linalg.norm(vel, axis=1) > 1.5] = np.nan      # too fast to compare cameras that expose at other times
            lifted[cid] = (o.timestamp, p, vel)
        half = int((now - self._t0) // _BLOCK_S) % 2
        with self._lock:
            for src, (ts, p, vel) in lifted.items():
                src_ext = observations[src].extrinsics
                for dst, o in observations.items():
                    if dst == src or (dst in lifted and src != self.ref_cam_id):
                        continue
                    if abs(o.timestamp - ts) > 0.08:
                        continue
                    at = p + vel * (o.timestamp - ts)
                    ok = np.isfinite(at[:, 0])
                    if dst in lifted:
                        theirs = lifted[dst][1]
                        ok2 = np.isfinite(theirs[:, 0])
                        a_w, b_w = src_ext.cam_to_world(np.nan_to_num(at)), o.extrinsics.cam_to_world(np.nan_to_num(theirs))
                        err = np.linalg.norm(a_w - b_w, axis=1)
                        err_m = np.linalg.norm(a_w - b_w[_MIRROR], axis=1)
                        extra = theirs
                    elif o.modality == CameraModality.RGB and poses_2d.get(dst) is not None:
                        k = poses_2d[dst][_JOINTS]
                        ok2 = self._usable(k, o)
                        a_w = src_ext.cam_to_world(np.nan_to_num(at))
                        uv, z = o.extrinsics.project_world(a_w, o.intrinsics)
                        ok = ok & (z > 0.3)
                        err = np.linalg.norm(uv - k[:, :2], axis=1)
                        err_m = np.linalg.norm(uv - k[_MIRROR, :2], axis=1)
                        extra = np.column_stack([k[:, :2], np.zeros(len(k))])
                    else:
                        continue
                    same, mirrored = ok & ok2, ok & ok2[_MIRROR]
                    if int(same.sum()) < 4:
                        continue
                    if int(mirrored.sum()) >= 4 and np.median(err_m[mirrored]) < np.median(err[same]):
                        continue                                 # one of the two confuses left and right in this frame
                    bank = self._pairs.setdefault((src, dst), _Samples())
                    for i in np.flatnonzero(same):
                        bank.add(half, i, a_w[i], np.concatenate([at[i], extra[i]]), self._rng)
            rgb = [(c, o) for c, o in observations.items() if c not in lifted and o.modality == CameraModality.RGB and poses_2d.get(c) is not None]
            for a, oa in rgb:
                for b, ob in rgb:
                    if a == b or abs(oa.timestamp - ob.timestamp) > 0.025 or _view_angle_deg(oa.extrinsics, ob.extrinsics) > 35.0:
                        continue
                    ka, kb = poses_2d[a][_JOINTS], poses_2d[b][_JOINTS]
                    ok = self._usable(ka, oa) & self._usable(kb, ob)
                    if int(ok.sum()) < 4:
                        continue
                    bank = self._pairs.setdefault((a, b), _Samples())
                    for i in np.flatnonzero(ok):
                        row = np.array([ka[i, 0], ka[i, 1], 0.0, kb[i, 0], kb[i, 1], 0.0])
                        bank.add(half, i, row[:3] * (_CELL_M / 40.0), row, self._rng)     # one spot = 40 px
            due = now - self._last_solve >= self._pause_s
            if not due or (self._thread is not None and self._thread.is_alive()):
                return
            self._last_solve = now
            snap = {k: v.arrays() for k, v in self._pairs.items()}
            floors = {k: list(v) for k, v in self._floors.items()}
        cams = {cid: (o.intrinsics, o.extrinsics, o.depth_m is not None) for cid, o in observations.items()}
        if sync:
            self._refine(cams, snap, floors)
        else:
            self._thread = threading.Thread(target=self._refine_safely, args=(cams, snap, floors), name="RigRefine", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------ solving
    def _refine_safely(self, *args: Any) -> None:
        try:
            self._refine(*args)
        except Exception as exc:
            print(f"[RigRefine] skipped: {exc}", flush=True)

    @staticmethod
    def _floor_of(floors: dict[str, list[tuple[np.ndarray, np.ndarray]]], cid: str) -> tuple[np.ndarray, np.ndarray] | None:
        """The camera's floor, if repeated estimates agree on it."""
        fl = floors.get(cid, [])
        if len(fl) < 3:
            return None
        ns = np.array([f[0] for f in fl])
        n = np.median(ns, axis=0)
        n /= np.linalg.norm(n)
        good = ns @ n > math.cos(math.radians(1.5))
        if good.sum() < 3 or good.mean() < 0.6:
            return None
        return n, np.median(np.array([f[1] for f in fl])[good], axis=0)

    def _refine(self, cams: dict, snap: dict, floors: dict) -> None:
        ref = self.ref_cam_id
        if ref not in cams:
            return
        exts = {cid: c[1] for cid, c in cams.items()}
        blocks = self._blocks(cams, snap)
        # Only cameras that some depth camera's joints place directly, with enough samples in both halves
        free = [c for c in cams if c != ref and min(sum((b.half == h).sum() for b in blocks if b.dst == c and b.src_depth) for h in (0, 1)) >= 250]
        blocks = [b for b in blocks if (b.src in free or b.src == ref) and b.dst in free]
        wide = {c: np.concatenate([exts[b.src].cam_to_world(b.a) for b in blocks if b.dst == c and b.src_depth] or [np.zeros((1, 3))]) for c in free}
        free = [c for c in free if np.linalg.norm(np.ptp(wide[c], axis=0)) >= 0.9]
        blocks = [b for b in blocks if (b.src in free or b.src == ref) and b.dst in free]
        if not free or not blocks:
            return
        fls = self._shared_floors(cams, exts, floors, free)
        both = [self._solve_all(exts, free, blocks, fls, h) for h in (0, 1)]
        old = [self._bias_all(exts, blocks, h) for h in (0, 1)]
        new = [self._bias_all(both[1 - h], blocks, h) for h in (0, 1)]
        before = math.sqrt(np.mean([v**2 for o in old for v in o.values()]))
        after = math.sqrt(np.mean([v**2 for o in new for v in o.values()]))
        final = self._solve_all(exts, free, blocks, fls, None)
        gap0 = {c: self._floor_gap(exts[c], fls.get(c)) for c in free}
        gap1 = {c: self._floor_gap(final[c], fls.get(c)) for c in free}
        # More samples give a better answer; on recordings that was so every time. What has to be ruled out is an answer
        # that the samples do not determine, and then the two halves disagree.
        sane = after < 1.25 * before
        for c in free:
            unit = 6.0 if cams[c][2] else 12.0                    # sigma of the residuals, in cm or px
            mine = [k for k in old[0] if k[1] == c]
            b0, b1 = (unit * math.sqrt(np.mean([o[k] ** 2 for o in w for k in mine])) for w in (old, new))
            shift = float(np.linalg.norm(final[c].camera_center_world() - exts[c].camera_center_world()))
            turn = _angle_deg(final[c], exts[c])
            agree = (
                np.linalg.norm(both[0][c].camera_center_world() - both[1][c].camera_center_world()) < 0.20
                and _angle_deg(both[0][c], both[1][c]) < 5.0
            )
            ok = bool(sane and agree and shift < 0.60 and turn < 20.0)
            rep = RefineReport(c, ok, b0, b1, 100.0 * shift, turn, 100.0 * gap0[c], 100.0 * gap1[c])
            self.last_reports[c] = rep
        # The poses belong together: all of them, or none
        moved = [c for c in free if self.last_reports[c].moved_cm > 1.0 or self.last_reports[c].turned_deg > 0.3]
        if moved and all(self.last_reports[c].accepted for c in moved):
            self._pause_s = self.solve_every_s
            for c in moved:
                self.on_commit(c, final[c], self.last_reports[c])
        else:
            # Nothing to improve, or nothing that is certain: more of the same will not change that soon
            self._pause_s = min(2.0 * self._pause_s, 16.0 * self.solve_every_s)
            for c in free:
                self.last_reports[c].accepted = False

    def _blocks(self, cams: dict, snap: dict) -> list["_Block"]:
        out = []
        for (src, dst), (rows, half) in snap.items():
            if src not in cams or dst not in cams or len(rows) < 160 or min((half == 0).sum(), (half == 1).sum()) < 80:
                continue
            sd, dd = cams[src][2], cams[dst][2]
            if sd:
                out.append(_Block(src, dst, True, None if dd else cams[dst][0], rows[:, :3], rows[:, 3:6], half))
            elif not dd:
                n = np.array([(*cams[src][0].undistort_point(float(u), float(v)), 1.0) for u, v in rows[:, :2]])
                out.append(_Block(src, dst, False, cams[dst][0], n, rows[:, 3:5], half))
        return out

    def _shared_floors(self, cams: dict, exts: dict, floors: dict, free: list[str]) -> dict[str, tuple]:
        ref_floor = self._floor_of(floors, self.ref_cam_id)
        out: dict[str, tuple] = {}
        if ref_floor is None:
            return out
        n_r, m_r = self._floor_world(exts[self.ref_cam_id], ref_floor)
        for c in free:
            own = self._floor_of(floors, c) if cams[c][2] else None
            if own is None:
                continue
            n_c, m_c = self._floor_world(exts[c], own)
            if n_r @ n_c > math.cos(math.radians(12.0)) and abs((m_c - m_r) @ n_r) < 0.30:       # the same floor
                out[c] = (n_r, m_r, own)
        return out

    def _solve_all(self, exts0: dict, free: list[str], blocks: list["_Block"], fls: dict, half: int | None) -> dict:
        """Poses of all `free` cameras that explain the samples of one half (None = all) best."""
        prior = 1.0 / np.array([math.radians(8.0)] * 3 + [0.25] * 3)
        use = []
        for b in blocks:
            i = np.arange(len(b.half)) if half is None else np.flatnonzero(b.half == half)
            i = i[:: max(1, len(i) // 700)]                       # evenly over the room; more adds time, not accuracy
            use.append((b, b.a[i], b.b[i]))
        d = {c: np.zeros(6) for c in free}
        exts = dict(exts0)

        def rest(c: str, e: CameraExtrinsics, dc: np.ndarray) -> np.ndarray:
            out = [dc * prior]
            if c in fls:
                n_r, m_r, own = fls[c]
                n, m = self._floor_world(e, own)
                out += [(n - n_r) / math.radians(2.5), [float((m - m_r) @ n_r) / 0.015]]
            return np.concatenate(out)

        at = {c: 6 * i for i, c in enumerate(free)}
        eps = 1e-5
        for _ in range(20):
            H, g = np.zeros((6 * len(free),) * 2), np.zeros(6 * len(free))
            tweak = {c: [_moved(exts0[c], d[c] + eps * np.eye(6)[i]) for i in range(6)] for c in free}
            for b, A, B in use:
                r = b.residual(exts[b.src], exts[b.dst], A, B)
                sg = b.sigma
                w = math.sqrt(_EFFECTIVE_N / len(r)) / sg / np.sqrt(1.0 + (np.linalg.norm(r, axis=1) / (1.5 * sg)) ** 2)[:, None]
                r0 = (w * r).ravel()
                J = {c: np.stack([((w * b.residual(tweak[c][i] if c == b.src else exts[b.src], tweak[c][i] if c == b.dst else exts[b.dst], A, B)).ravel() - r0) / eps for i in range(6)], 1)
                     for c in (b.src, b.dst) if c in at}
                for c, Jc in J.items():
                    g[at[c]:at[c] + 6] -= Jc.T @ r0
                    for e, Je in J.items():
                        H[at[c]:at[c] + 6, at[e]:at[e] + 6] += Jc.T @ Je
            for c in free:
                r0 = rest(c, exts[c], d[c])
                Jc = np.stack([(rest(c, tweak[c][i], d[c] + eps * np.eye(6)[i]) - r0) / eps for i in range(6)], 1)
                g[at[c]:at[c] + 6] -= Jc.T @ r0
                H[at[c]:at[c] + 6, at[c]:at[c] + 6] += Jc.T @ Jc
            step = np.linalg.solve(H + 1e-6 * np.eye(len(g)), g).reshape(-1, 6)
            step *= min(1.0, 0.15 / max(float(np.abs(step[:, :3]).max()), 1e-9), 0.25 / max(float(np.abs(step[:, 3:]).max()), 1e-9))
            for c in free:
                d[c] = d[c] + step[at[c] // 6]
                exts[c] = _moved(exts0[c], d[c])
            if float(np.abs(step).max()) < 2e-4:
                break
            time.sleep(0.002)                                     # tracking goes first
        return exts

    @staticmethod
    def _bias_all(exts: dict, blocks: list["_Block"], half: int) -> dict[tuple[str, str], float]:
        """Systematic error per camera pair, in units of the expected noise.

        Detection noise averages out within a spot of the room; a wrong camera pose does not.
        """
        out = {}
        for b in blocks:
            m = b.half == half
            r = b.residual(exts[b.src], exts[b.dst], b.a[m], b.b[m])
            if not b.src_depth:
                out[(b.src, b.dst)] = float(np.median(np.abs(r))) / b.sigma
                continue
            _, inv = np.unique(np.floor(exts[b.src].cam_to_world(b.a[m]) / 0.35).astype(int), axis=0, return_inverse=True)
            inv = inv.ravel()
            meds = [np.linalg.norm(np.median(r[inv == c], axis=0)) for c in range(inv.max() + 1) if (inv == c).sum() >= 8]
            out[(b.src, b.dst)] = (float(np.sqrt(np.mean(np.square(meds)))) if len(meds) >= 4 else float(np.linalg.norm(np.median(r, axis=0)))) / b.sigma
        return out

    @staticmethod
    def _floor_world(ext: CameraExtrinsics, fl: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        o, tip, m = ext.cam_to_world(np.array([np.zeros(3), fl[0], fl[1]]))
        return tip - o, m

    def _floor_gap(self, ext: CameraExtrinsics, fl: tuple | None) -> float:
        if fl is None:
            return 0.0
        _, m = self._floor_world(ext, fl[2])
        return abs(float((m - fl[1]) @ fl[0]))


def _angle_deg(a: CameraExtrinsics, b: CameraExtrinsics) -> float:
    R = np.asarray(a.R_world_to_cam) @ np.asarray(b.R_world_to_cam).T
    return math.degrees(math.acos(float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))))


def _view_angle_deg(a: CameraExtrinsics, b: CameraExtrinsics) -> float:
    return math.degrees(math.acos(float(np.clip(np.asarray(a.R_world_to_cam)[2] @ np.asarray(b.R_world_to_cam)[2], -1.0, 1.0))))


__all__ = ["FloorTracker", "RefineReport", "RigRefiner", "fit_floor"]
