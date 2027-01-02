"""A pose for any moment, from the movement that the tracker publishes."""
from __future__ import annotations

import time

import numpy as np
import pytest

from kononect.multikonnect.body_filter import GLIDE_TAU, BodyFilter
from kononect.pose_stream import JOINTS, Movement, PoseStream, PoseWriter


def _movement(t: float, x: float, v: float, active: bool = True) -> Movement:
    joints, speed = np.zeros((JOINTS, 3)), np.zeros((JOINTS, 3))
    joints[:, 0], speed[:, 0] = x, v
    return Movement(t, joints, speed, np.full(JOINTS, 0.9), active)


@pytest.fixture
def ends():
    name = f"KononectTest{time.perf_counter_ns()}"
    w = PoseWriter(name)
    r = PoseStream(name)
    yield w, r
    r.close()
    w.close()


def test_pose_is_for_the_moment_asked_for(ends) -> None:
    w, r = ends
    assert r.pose() is None
    t = time.perf_counter()
    w.publish(_movement(t, 1.0, 2.0))
    assert r.pose(t + 0.010).joints[4, 0] == pytest.approx(1.020, abs=1e-9)
    assert r.pose(t + 0.050).joints[4, 0] == pytest.approx(1.100, abs=1e-9)
    assert r.pose(t + 9.0).joints[4, 0] == pytest.approx(1.2)      # no movement goes on for ever


def test_correction_is_no_jump(ends) -> None:
    w, r = ends
    t = time.perf_counter()
    w.publish(_movement(t, 0.0, 0.0))
    m = w.publish(_movement(t, 0.05, 0.0))                       # the new pictures say: 5 cm further
    x = [float(r.pose(m.since_s + k * 1e-3).joints[0, 0]) for k in range(40)]
    assert abs(x[0]) < 1e-6 and max(np.abs(np.diff(x))) < 0.009
    assert x[-1] == pytest.approx(0.05, abs=2e-4)


def test_thousand_poses_per_second(ends) -> None:
    w, r = ends
    t0, n = time.perf_counter(), 0
    w.publish(_movement(t0, 0.0, 1.0))
    while time.perf_counter() - t0 < 0.5:
        assert r.pose() is not None
        n += 1
    assert n > 2500                                              # computed on demand, 5000 per second even on a busy computer


def test_reader_never_sees_half_a_movement(ends) -> None:
    w, r = ends
    for i in range(1, 400):
        w.publish(_movement(0.0, float(i), 0.0, active=False))
        m = r.movement()
        assert m is not None and (m.joints[:, 0] == m.joints[0, 0]).all() and not m.active


def test_movement_goes_on_like_the_body_model() -> None:
    """What `shown` would be later is what the published movement says."""
    b = BodyFilter()
    b.x = np.random.default_rng(1).normal(size=(17, 3))
    b.v = np.random.default_rng(2).normal(size=(17, 3))
    b._behind = np.random.default_rng(3).normal(size=(17, 3)) * 0.05
    b.lead, b.ahead_s = 0.03, 0.01

    def padded(a: np.ndarray) -> np.ndarray:
        return np.vstack([a, np.zeros((JOINTS - 17, 3))])

    m = Movement(5.0, padded(b.shown), padded(b.pace), np.ones(JOINTS), fading=padded(b.gliding), fading_s=GLIDE_TAU)
    b.ahead_s = 0.035
    np.testing.assert_allclose(m.joints_at(5.025)[:17], b.shown, atol=1e-9)
