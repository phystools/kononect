"""Camera delays learned from motion, and pictures that are read out row by row."""
from __future__ import annotations

import numpy as np
import pytest

from kononect.multikonnect.body_filter import BodyFilter, BodyView
from kononect.multikonnect.time_offsets import TimeOffsets


def _camera(yaw_deg: float, dist: float = 2.5, height: float = 1.2):
    """World (Y up) -> camera (Y down), looking at the middle of the room."""
    a = np.radians(yaw_deg)
    pos = np.array([dist * np.sin(a), height, -dist * np.cos(a)])
    z = np.array([-np.sin(a), 0.0, np.cos(a)])
    y = np.array([0.0, -1.0, 0.0])
    R = np.array([np.cross(y, z), y, z])
    return R, -R @ pos


REST = np.array([
    [0, 1.60, -.08], [.03, 1.63, -.05], [-.03, 1.63, -.05], [.07, 1.6, 0], [-.07, 1.6, 0], [.18, 1.4, 0], [-.18, 1.4, 0], [.25, 1.12, 0], [-.25, 1.12, 0],
    [.27, .88, -.05], [-.27, .88, -.05], [.11, .9, 0], [-.11, .9, 0], [.12, .48, -.02], [-.12, .48, -.02], [.12, .08, 0], [-.12, .08, 0]])


SWING = np.zeros((17, 3))
SWING[[7, 9, 8, 10]] = np.outer([0.5, 1.0, -0.5, -1.0], [0.05, 0.1, 0.25])


def _body(t) -> np.ndarray:
    """Walks about and swings the arms. `t`: one time, or one per joint."""
    t = np.broadcast_to(np.asarray(t, dtype=float), (17,))[:, None]
    return REST + np.hstack([0.5 * np.sin(1.9 * t), 0.02 * np.sin(7 * t), 0.4 * np.sin(1.3 * t + 1)]) + SWING * np.sin(5 * t)


def _run(delay: dict[str, float], depth_late: dict[str, float] = {}, readout: float = 0.0, tell_rows: bool = True, seconds: float = 40.0, learn: bool = True):  # noqa: B006
    cams = {"a": _camera(0), "b": _camera(75), "c": _camera(200)}
    g, f = np.random.default_rng(3), BodyFilter()
    if not learn:
        f.offsets.compare = lambda *_: None  # type: ignore[method-assign]
        f.offsets.see_depth = lambda *_: None  # type: ignore[method-assign]
    err = []
    for i in range(int(30 * seconds)):
        now = 10.0 + i / 30.0
        views = []
        for c, (R, t) in cams.items():
            stamp = now - g.uniform(0, 0.02)
            true = stamp - delay.get(c, 0.0)
            row = np.zeros(17)
            for _ in range(2 if readout else 1):                  # the row a joint is in says when it was seen
                q = _body(true + row) @ R.T + t
                row = np.clip(1.1 * q[:, 1] / q[:, 2], -0.5, 0.5) * readout
            dz = _body(stamp - depth_late.get(c, 0.0)) @ R[2] + t[2]
            views.append(BodyView(
                R=R, t=t, f=525.0, xyn=q[:, :2] / q[:, 2:] + g.normal(0, 0.004, (17, 2)), conf=np.full(17, 0.9),
                depth=dz - 0.05 + g.normal(0, 0.01, 17) if c in depth_late else np.full(17, np.nan), lag=now - stamp,
                roll=row if tell_rows else None, name=c))
        if not f.active:
            f.start(_body(now), np.full(17, 0.1), now)
        else:
            f.update(views, now)
        if i > 0.6 * 30 * seconds:
            err.append(np.linalg.norm(f.shown - _body(now - np.mean([delay.get(c, 0.0) for c in cams])), axis=1)[5:])
    return f.offsets, 100 * float(np.mean(err))


def test_delays_between_cameras_are_found():
    delay = {"a": 0.0, "b": 0.020, "c": 0.070}
    got, err = _run(delay)
    mean = np.mean(list(delay.values()))
    for c, d in delay.items():
        assert got.color[c] == pytest.approx(d - mean, abs=0.005), got.color
    _, blind = _run(delay, learn=False)
    assert err < 0.92 * blind, (err, blind)                       # 2.1 instead of 2.5 cm; the rest has other reasons


def test_equal_cameras_stay_equal():
    got, _ = _run({})
    assert max(abs(v) for v in got.color.values()) < 0.003


def test_late_depth_is_found():
    got, _ = _run({}, {"a": 0.030, "b": 0.0})
    assert got.depth["a"] - got.depth["b"] == pytest.approx(0.030, abs=0.010), got.depth


def test_rows_have_their_own_time():
    _, told = _run({}, readout=0.033)
    _, untold = _run({}, readout=0.033, tell_rows=False)
    assert told < untold


def test_nobody_moves_nothing_is_learned():
    o = TimeOffsets()
    R, t = _camera(0)
    R2, t2 = _camera(90)
    for i in range(50):
        for n, (A, b) in {"a": (R, t), "b": (R2, t2)}.items():
            q = REST @ A.T + b
            o.see(n, i / 30, A, b, q[:, :2] / q[:, 2:], np.ones(17), np.zeros(17))
        o.compare(i / 30)
    assert all(abs(v) < 1e-6 for v in o.color.values())
