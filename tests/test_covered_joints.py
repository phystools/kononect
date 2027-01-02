"""A joint covered by the person's own body lies behind what the depth camera measures there, not on it."""
import numpy as np

from kononect.multikonnect import body_filter as bf
from kononect.multikonnect.body_filter import BodyFilter, BodyView

F = 525.0


def _person() -> np.ndarray:
    """Seen from the side: the left half of the body is the far one (larger z)."""
    x = np.zeros((17, 3))
    x[:5] = [(0.12, 1.55, 2.5), (0.10, 1.58, 2.53), (0.10, 1.58, 2.47), (0.0, 1.57, 2.58), (0.0, 1.57, 2.42)]
    for i, z in ((0, 2.67), (1, 2.33)):
        x[5 + i], x[7 + i], x[9 + i] = (0.0, 1.38, z), (0.03, 1.11, z), (0.12, 0.88, z)
        x[11 + i], x[13 + i], x[15 + i] = (0.0, 0.90, z + (-0.07 if i == 0 else 0.07)), (0.02, 0.49, z + (-0.07 if i == 0 else 0.07)), (0.0, 0.09, z + (-0.07 if i == 0 else 0.07))
    return x


def _views(x: np.ndarray, conf_far: float, front: np.ndarray) -> list[BodyView]:
    R, t = np.diag([1.0, -1.0, 1.0]), np.array([0.0, 1.0, 0.0])
    q = x @ R.T + t
    conf = np.full(17, 0.92)
    conf[[5, 7, 9]] = conf_far
    return [BodyView(R=R, t=t, f=F, xyn=q[:, :2] / q[:, 2:], conf=conf, depth=front.copy(), name="kinect0")]


def _track(conf_far: float, covered: bool) -> np.ndarray:
    x = _person()
    front = x[:, 2] - bf._SKIN
    if covered:                                                   # the depth there is that of the near arm and the chest
        front[5], front[7], front[9] = front[5] - 0.17, front[7] - 0.32, front[9] - 0.37
    b = BodyFilter()
    b.set_floor(np.array([0.0, 1.0, 0.0]), 0.0)
    b.start(x + np.random.default_rng(1).normal(0, 0.02, x.shape), np.full(17, 0.1), 0.0)
    for i in range(1, 61):
        b.update(_views(x, conf_far, front), i / 30.0)
    return 100.0 * (b.x - x)[:, 2]


def test_covered_arm_is_not_pulled_onto_the_near_one():
    e = _track(0.5, covered=True)
    assert np.abs(e[[5, 7]]).max() < 8.0, e.round(1)


def test_visible_arm_follows_its_depth():
    e = _track(0.92, covered=False)
    assert np.abs(e[[5, 7, 9]]).max() < 2.5, e.round(1)
