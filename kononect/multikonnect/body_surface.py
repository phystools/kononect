"""The person's own surface, attached to the body model (`kononect.multikonnect.body_surface`).

A Kinect measures depth with its own infrared light, so it sees a person in a pitch-black room just as well as by day. Pose
networks and optical flow need a lit picture. `BodySurface` keeps tracking on depth alone:

- While the pose is known, the depth pixels on the person are attached to the bones: to the nearest limb, which turns with
  its bone, or to the torso. This is the person as they really look, loose clothes included, not a generic shape.
- When the body model has moved on, the surface moves with the bones to where it should be by now. The next depth picture
  shows how far off that is, along the surface normals, and where the surface has slid off its place in the picture, sideways.
- All of it together is one more piece of evidence for the body model, with the uncertainty that it really has: a surface
  says nothing about sliding along itself, and pictures are never timed perfectly.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from kinect_turbo_capture import CX_IR, CY_IR, FX_IR, FY_IR, T_IR_TO_RGB

from . import body_filter as bf
from .body_filter import njit
from .types import CameraObservation

_A = np.array([5, 6, 7, 8, 11, 12, 13, 14, 5])                # bones: eight limbs, then the torso
_B = np.array([7, 8, 9, 10, 13, 14, 15, 16, 6])
_RADIUS = np.array([0.06, 0.06, 0.05, 0.05, 0.09, 0.09, 0.07, 0.07])
_TORSO = 8
_LENS = np.array([FX_IR, FY_IR, CX_IR, CY_IR], dtype=np.float64)
_BASE = np.asarray(T_IR_TO_RGB, dtype=np.float64)

_STRIDE = 5                 # pixels between surface points
_REACH = 0.06               # m beyond a limb's usual radius that still belongs to it
_GATE = 0.06                # m in depth within which a reading is taken for the same surface
_LOOK = 10                  # pixels around its place in which a surface that is gone there is looked for
_SIGMA = 0.02               # m of one point
_POINTS = 12.0              # independent points per limb at most; neighbours err together
_SHAPE = 0.008              # m by which a limb's surface misplaces it as a whole (folds, hair, soft tissue)
_MIN = 8.0                  # points that a limb needs


@njit(cache=True)
def _torso_frame(x, out):
    """Rows: to the left, up, to the front."""
    for a in range(3):
        out[0, a] = (x[5, a] - x[6, a]) + (x[11, a] - x[12, a])
        out[1, a] = (x[5, a] + x[6, a]) - (x[11, a] + x[12, a])
    n = math.sqrt(out[0, 0] ** 2 + out[0, 1] ** 2 + out[0, 2] ** 2) + 1e-9
    for a in range(3):
        out[0, a] /= n
    d = out[0, 0] * out[1, 0] + out[0, 1] * out[1, 1] + out[0, 2] * out[1, 2]
    for a in range(3):
        out[1, a] -= d * out[0, a]
    n = math.sqrt(out[1, 0] ** 2 + out[1, 1] ** 2 + out[1, 2] ** 2) + 1e-9
    for a in range(3):
        out[1, a] /= n
    out[2, 0] = out[0, 1] * out[1, 2] - out[0, 2] * out[1, 1]
    out[2, 1] = out[0, 2] * out[1, 0] - out[0, 0] * out[1, 2]
    out[2, 2] = out[0, 0] * out[1, 1] - out[0, 1] * out[1, 0]


@njit(cache=True)
def _turns(x0, x1, T):
    """Rotation of every bone from pose x0 to pose x1: the smallest one for limbs, the full one for the torso."""
    for k in range(8):
        a0 = a1 = a2 = b0 = b1 = b2 = 0.0
        p, q = _A[k], _B[k]
        a0, a1, a2 = x0[q, 0] - x0[p, 0], x0[q, 1] - x0[p, 1], x0[q, 2] - x0[p, 2]
        b0, b1, b2 = x1[q, 0] - x1[p, 0], x1[q, 1] - x1[p, 1], x1[q, 2] - x1[p, 2]
        n, m = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2) + 1e-9, math.sqrt(b0 * b0 + b1 * b1 + b2 * b2) + 1e-9
        a0, a1, a2, b0, b1, b2 = a0 / n, a1 / n, a2 / n, b0 / m, b1 / m, b2 / m
        c = a0 * b0 + a1 * b1 + a2 * b2
        w0, w1, w2 = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
        h = 1.0 / (1.0 + c) if c > -0.99 else 0.0
        T[k, 0, 0], T[k, 0, 1], T[k, 0, 2] = c + h * w0 * w0, h * w0 * w1 - w2, h * w0 * w2 + w1
        T[k, 1, 0], T[k, 1, 1], T[k, 1, 2] = h * w0 * w1 + w2, c + h * w1 * w1, h * w1 * w2 - w0
        T[k, 2, 0], T[k, 2, 1], T[k, 2, 2] = h * w0 * w2 - w1, h * w1 * w2 + w0, c + h * w2 * w2
    f0, f1 = np.empty((3, 3)), np.empty((3, 3))
    _torso_frame(x0, f0)
    _torso_frame(x1, f1)
    for a in range(3):
        for b in range(3):
            T[_TORSO, a, b] = f1[0, a] * f0[0, b] + f1[1, a] * f0[1, b] + f1[2, a] * f0[2, b]


@njit(cache=True)
def _attach(dep, x, lens, stride, reach, radius, P, K):
    """Surface points of the person whose joints are `x` (all in the depth camera's frame).

    P: offset from the bone (3), normal (3), place along the bone; for the torso: across and up, 0..1. K: bone. Returns their number.
    """
    h, w = dep.shape
    fx, fy, cx, cy = lens[0], lens[1], lens[2], lens[3]
    u0, u1, v0, v1 = 1e9, -1e9, 1e9, -1e9
    for j in range(5, 17):
        z = x[j, 2]
        if z < 0.4:
            continue
        m = 0.2 / z * fx
        u, v = x[j, 0] / z * fx + cx, x[j, 1] / z * fy + cy
        u0, u1, v0, v1 = min(u0, u - m), max(u1, u + m), min(v0, v - m), max(v1, v + m)
    if u1 < u0:
        return 0
    F = np.empty((3, 3))
    _torso_frame(x, F)
    c0 = 0.25 * (x[5, 0] + x[6, 0] + x[11, 0] + x[12, 0])
    c1 = 0.25 * (x[5, 1] + x[6, 1] + x[11, 1] + x[12, 1])
    c2 = 0.25 * (x[5, 2] + x[6, 2] + x[11, 2] + x[12, 2])
    half_w = 0.5 * math.sqrt((x[5, 0] - x[6, 0]) ** 2 + (x[5, 1] - x[6, 1]) ** 2 + (x[5, 2] - x[6, 2]) ** 2) + 0.05
    half_h = 0.25 * math.sqrt((x[5, 0] + x[6, 0] - x[11, 0] - x[12, 0]) ** 2 + (x[5, 1] + x[6, 1] - x[11, 1] - x[12, 1]) ** 2 + (x[5, 2] + x[6, 2] - x[11, 2] - x[12, 2]) ** 2)
    n = 0
    for v in range(max(3, int(v0)), min(h - 3, int(v1)), stride):
        for u in range(max(3, int(u0)), min(w - 3, int(u1)), stride):
            z = dep[v, u]
            if not 0.4 < z < 5.0:
                continue
            zl, zr, zu, zd = dep[v, u - 2], dep[v, u + 2], dep[v - 2, u], dep[v + 2, u]
            step = 0.06 + 0.04 * z
            if min(zl, zr, zu, zd) < 0.4 or abs(zr - zl) > step or abs(zd - zu) > step:
                continue                                           # an outline has no normal
            p0, p1, p2 = (u - cx) * z / fx, (v - cy) * z / fy, z
            best, bone, along = reach, -1, 0.0
            for k in range(8):
                a, e = _A[k], _B[k]
                d0, d1, d2 = x[e, 0] - x[a, 0], x[e, 1] - x[a, 1], x[e, 2] - x[a, 2]
                r0, r1, r2 = p0 - x[a, 0], p1 - x[a, 1], p2 - x[a, 2]
                s = (d0 * r0 + d1 * r1 + d2 * r2) / (d0 * d0 + d1 * d1 + d2 * d2 + 1e-9)
                s = min(max(s, 0.0), 1.0)
                r0, r1, r2 = r0 - s * d0, r1 - s * d1, r2 - s * d2
                r = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2) - radius[k]
                if r < best:
                    best, bone, along = r, k, s
            r0, r1, r2 = p0 - c0, p1 - c1, p2 - c2
            ta = F[0, 0] * r0 + F[0, 1] * r1 + F[0, 2] * r2
            tb = F[1, 0] * r0 + F[1, 1] * r1 + F[1, 2] * r2
            tc = F[2, 0] * r0 + F[2, 1] * r1 + F[2, 2] * r2
            if max(abs(ta) - half_w + 0.04, abs(tb) - half_h, abs(tc) - 0.17) < min(best, 0.05):
                bone = _TORSO
            if bone < 0 or n >= P.shape[0]:
                continue
            e0, e1, e2 = ((u + 2 - cx) * zr - (u - 2 - cx) * zl) / fx, (v - cy) * (zr - zl) / fy, zr - zl
            g0, g1, g2 = (u - cx) * (zd - zu) / fx, ((v + 2 - cy) * zd - (v - 2 - cy) * zu) / fy, zd - zu
            n0, n1, n2 = e1 * g2 - e2 * g1, e2 * g0 - e0 * g2, e0 * g1 - e1 * g0
            ln = math.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
            if ln < 1e-9:
                continue
            if n0 * p0 + n1 * p1 + n2 * p2 > 0.0:                  # toward the camera
                ln = -ln
            if bone < 8:
                a, e = _A[bone], _B[bone]
                P[n, 0] = p0 - x[a, 0] - along * (x[e, 0] - x[a, 0])
                P[n, 1] = p1 - x[a, 1] - along * (x[e, 1] - x[a, 1])
                P[n, 2] = p2 - x[a, 2] - along * (x[e, 2] - x[a, 2])
                P[n, 6] = along
            else:
                P[n, 0], P[n, 1], P[n, 2] = r0, r1, r2
                P[n, 6] = min(max(0.5 + 0.5 * ta / max(half_w - 0.05, 0.05), -0.1), 1.1)
                P[n, 7] = min(max(0.5 + 0.5 * tb / max(half_h, 0.05), -0.1), 1.1)
            P[n, 3], P[n, 4], P[n, 5] = n0 / ln, n1 / ln, n2 / ln
            K[n] = bone
            n += 1
    return n


@njit(cache=True)
def _compare(P, K, n, T, y, dep, lens, gate, look, sigma, L, b, count, fit):
    """Where the surface of pose `y` is, against where the depth picture shows it.

    L (9, 12, 12), b (9, 12): normal equations for each bone's two joints, or the torso's four (5, 6, 11, 12).
    fit (9, 3): sum of distances, points that should be visible, points found.
    """
    h, w = dep.shape
    fx, fy, cx, cy = lens[0], lens[1], lens[2], lens[3]
    W = np.empty(4)
    m = np.empty(3)
    c0 = 0.25 * (y[5, 0] + y[6, 0] + y[11, 0] + y[12, 0])
    c1 = 0.25 * (y[5, 1] + y[6, 1] + y[11, 1] + y[12, 1])
    c2 = 0.25 * (y[5, 2] + y[6, 2] + y[11, 2] + y[12, 2])
    for i in range(n):
        k = K[i]
        o0, o1, o2, t0, t1, t2 = P[i, 0], P[i, 1], P[i, 2], P[i, 3], P[i, 4], P[i, 5]
        p0 = T[k, 0, 0] * o0 + T[k, 0, 1] * o1 + T[k, 0, 2] * o2
        p1 = T[k, 1, 0] * o0 + T[k, 1, 1] * o1 + T[k, 1, 2] * o2
        p2 = T[k, 2, 0] * o0 + T[k, 2, 1] * o1 + T[k, 2, 2] * o2
        if k < 8:
            a, e, s = _A[k], _B[k], P[i, 6]
            p0 += (1.0 - s) * y[a, 0] + s * y[e, 0]
            p1 += (1.0 - s) * y[a, 1] + s * y[e, 1]
            p2 += (1.0 - s) * y[a, 2] + s * y[e, 2]
            W[0], W[1], nj = 1.0 - s, s, 2
        else:
            p0, p1, p2 = p0 + c0, p1 + c1, p2 + c2
            s, q = P[i, 6], P[i, 7]
            W[0], W[1], W[2], W[3], nj = s * q, (1.0 - s) * q, s * (1.0 - q), (1.0 - s) * (1.0 - q), 4
        if p2 < 0.4:
            continue
        u, v = int(p0 / p2 * fx + cx + 0.5), int(p1 / p2 * fy + cy + 0.5)
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            continue
        m[0] = T[k, 0, 0] * t0 + T[k, 0, 1] * t1 + T[k, 0, 2] * t2
        m[1] = T[k, 1, 0] * t0 + T[k, 1, 1] * t1 + T[k, 1, 2] * t2
        m[2] = T[k, 2, 0] * t0 + T[k, 2, 1] * t1 + T[k, 2, 2] * t2
        if m[2] > -0.2:
            continue                                               # turned away from the camera
        fit[k, 1] += 1.0
        z = dep[v, u]
        slid = False
        if not (z > 0.4 and abs(z - p2) < gate):
            if 0.4 < z < p2:
                continue                                           # something is in front of it: that says nothing
            best, bu, bv = 1 << 30, -1, -1
            for dv in range(-look, look + 1, 2):
                for du in range(-look, look + 1, 2):
                    if 0 <= u + du < w and 0 <= v + dv < h and du * du + dv * dv < best:
                        z2 = dep[v + dv, u + du]
                        if z2 > 0.4 and abs(z2 - p2) < gate:
                            best, bu, bv = du * du + dv * dv, u + du, v + dv
            if bu < 0:
                continue
            u, v, z, slid = bu, bv, dep[bv, bu], True
        r0, r1, r2 = (u - cx) * z / fx - p0, (v - cy) * z / fy - p1, z - p2
        if slid:
            ln = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
            if ln < 1e-6:
                continue
            m[0], m[1], m[2] = r0 / ln, r1 / ln, r2 / ln
        r = r0 * m[0] + r1 * m[1] + r2 * m[2]
        wt = 1.0 / (1.0 + (r / (1.5 * sigma)) ** 2)
        count[k] += wt
        fit[k, 0] += abs(r)
        fit[k, 2] += 1.0
        for a in range(nj):
            for i1 in range(3):
                f = wt * W[a] * m[i1]
                b[k, 3 * a + i1] += f * r
                for c in range(nj):
                    for i2 in range(3):
                        L[k, 3 * a + i1, 3 * c + i2] += f * W[c] * m[i2]


@njit(cache=True)
def _collect(L, b, count, speed, R, jitter, out_L, out_b, seen):
    """Weigh every bone's equations by what they are worth, and turn them from the camera's frame into the world's."""
    J = np.zeros(4, np.int64)
    Q = np.empty((3, 3))
    for k in range(9):
        if count[k] < _MIN:
            continue
        pts = min(_POINTS * (3.0 if k == _TORSO else 1.0), count[k])
        f = 1.0 / (_SIGMA**2 / pts + _SHAPE**2 + (jitter * speed[k]) ** 2) / count[k]
        if k < 8:
            J[0], J[1], nj = _A[k], _B[k], 2
        else:
            J[0], J[1], J[2], J[3], nj = 5, 6, 11, 12, 4
        for a in range(nj):
            seen[J[a]] += count[k] / nj
            for i in range(3):
                for q in range(3):
                    out_b[3 * J[a] + i] += f * R[q, i] * b[k, 3 * a + q]
            for c in range(nj):
                for i in range(3):
                    for j in range(3):
                        Q[i, j] = L[k, 3 * a + i, 3 * c] * R[0, j] + L[k, 3 * a + i, 3 * c + 1] * R[1, j] + L[k, 3 * a + i, 3 * c + 2] * R[2, j]
                for i in range(3):
                    for j in range(3):
                        out_L[3 * J[a] + i, 3 * J[c] + j] += f * (R[0, i] * Q[0, j] + R[1, i] * Q[1, j] + R[2, i] * Q[2, j])


@dataclass
class DepthView:
    """One Kinect's registered depth picture."""

    cam_id: str
    depth_m: np.ndarray
    R: np.ndarray             # world -> color camera (OpenCV)
    t: np.ndarray
    lens: np.ndarray
    lag: float                # s by which it is older than the time given to `BodySurface`

    @classmethod
    def of(cls, o: CameraObservation, now: float) -> "DepthView | None":
        if o.depth_m is None or o.depth_m.shape != (480, 640) or not o.depth_is_kinect_ir or o.flip_depth_x:
            return None
        taken = o.timestamp if o.depth_timestamp is None else o.depth_timestamp
        lens = _LENS.copy()
        lens[2] -= 0.5 * o.dcol
        return cls(
            o.cam_id, np.ascontiguousarray(o.depth_m, dtype=np.float32), np.ascontiguousarray(np.asarray(o.extrinsics.R_world_to_cam, dtype=np.float64) * (1.0, -1.0, 1.0)),
            np.asarray(o.extrinsics.t_world_to_cam, dtype=np.float64).reshape(3), lens, float(np.clip(now - taken, 0.0, 0.15)),
        )

    def joints(self, x: np.ndarray) -> np.ndarray:
        """World joints in the depth camera's frame."""
        return np.ascontiguousarray(x @ self.R.T + self.t - _BASE)


class BodySurface:
    """Remembers the surface per camera and aligns a `BodyFilter` with new depth pictures."""

    def __init__(self, time_jitter_s: float = 0.017) -> None:
        self.time_jitter_s = float(time_jitter_s)        # how far apart two pictures' times may be wrong together
        self._skin: dict[str, tuple[np.ndarray, np.ndarray, int, np.ndarray]] = {}
        self.learned_at = -1e9
        self.misfit_m = float("nan")                     # mean distance between expected and measured surface, last `align`
        self.found = 0.0                                 # share of the surface that should be visible and was there

    def reset(self) -> None:
        self._skin.clear()
        self.learned_at = -1e9

    @property
    def ready(self) -> bool:
        return bool(self._skin)

    def learn(self, body: bf.BodyFilter, views: list[DepthView], now: float) -> None:
        """Attach what the cameras see now to the body as it is now."""
        for v in views:
            x = v.joints(body.x - body.v * v.lag)
            P, K = np.empty((4096, 8)), np.empty(4096, dtype=np.int64)
            n = _attach(v.depth_m, x, v.lens, _STRIDE, _REACH, _RADIUS, P, K)
            if n >= 40:
                self._skin[v.cam_id] = (P, K, n, x)
        self.learned_at = now

    def align(self, body: bf.BodyFilter, views: list[DepthView], now: float, iterations: int = 3) -> np.ndarray:
        """Move the body model on to `now` and correct it. Returns the number of surface points that support each joint."""
        body.predict(now)
        views = [v for v in views if v.cam_id in self._skin]
        none = np.zeros((0, bf.N))
        C = 0.5 * (body.Ppp + body.Ppp.T)
        bf._cholesky(C)
        x0, y = body.x.copy(), body.x.copy()
        A = np.empty_like(C)
        sig = body.links * np.sqrt(1.0 / body._link_info + bf._LTOL**2)
        sp = np.linalg.norm(body.v, axis=1)
        speed = np.append(0.5 * (sp[_A[:8]] + sp[_B[:8]]), sp[[5, 6, 11, 12]].mean())
        L = b = None
        seen = np.zeros(bf.N)
        fit = np.zeros((9, 3))
        for _ in range(iterations):
            L, b, _s = bf._linearize(
                y, np.zeros((0, bf.N, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros((0, bf.N, 2)), none, none, np.zeros(0), none, none,
                bf._LA, bf._LB, body.links, sig, body.up, body.floor_d or 0.0, body.floor_d is not None, bf._body_axes(y, body.up)[1],
                9.0, bf._NU, none, np.ones(bf.N), bf._JUNK, np.zeros((0, bf.N, 3)), none, none,
            )
            seen[:], fit[:] = 0.0, 0.0
            for v in views:
                P, K, n, at = self._skin[v.cam_id]
                yc = v.joints(y - body.v * v.lag)
                T = np.empty((9, 3, 3))
                _turns(at, yc, T)
                Lk, bk, cnt = np.zeros((9, 12, 12)), np.zeros((9, 12)), np.zeros(9)
                _compare(P, K, n, T, yc, v.depth_m, v.lens, _GATE, _LOOK, _SIGMA, Lk, bk, cnt, fit)
                _collect(Lk, bk, cnt, speed, v.R, self.time_jitter_s, L, b, seen)
            bf._information(C, L, A)
            d = bf._step(C, A, b, (x0 - y).ravel())
            b = b + L @ (y - x0).ravel()
            y = y + d.reshape(bf.N, 3) * min(1.0, 0.15 / max(float(np.abs(d).max()), 1e-9))
        body._own()
        bf._posterior(C, A, L, b, body.v, body.Ppp, body.Pvp, body.Pvv)
        body.x = y
        self.found = float(fit[:, 2].sum() / max(fit[:, 1].sum(), 1.0))
        self.misfit_m = float(fit[:, 0].sum() / max(fit[:, 2].sum(), 1.0))
        return seen


__all__ = ["BodySurface", "DepthView"]
