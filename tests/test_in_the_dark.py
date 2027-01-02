"""Tracking without usable color pictures: the drawn depth picture, the color check, and the person's own surface."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_body_filter import FLOOR, H, UP, person  # noqa: E402

from kinect_turbo_capture import CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB, T_IR_TO_RGB  # noqa: E402
from kononect.multikonnect.body_filter import BodyFilter  # noqa: E402
from kononect.multikonnect.body_surface import _LENS, BodySurface, DepthView  # noqa: E402
from kononect.multikonnect.dark_view import ColorWatch, draw  # noqa: E402
from kononect.multikonnect.rig import MultikonnectTracker  # noqa: E402
from kononect.multikonnect.still_room import StillRoom  # noqa: E402
from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation, MultiViewFrame  # noqa: E402

R = np.diag([1.0, -1.0, 1.0])            # the world's Y points up, the camera's down
LIMBS = ((5, 7, 0.05), (7, 9, 0.045), (6, 8, 0.05), (8, 10, 0.045), (11, 13, 0.08), (13, 15, 0.06), (12, 14, 0.08), (14, 16, 0.06))


def depth_of(x: np.ndarray) -> np.ndarray:
    """What a Kinect at the origin measures of a person made of tubes and a flat torso, before a wall at 3.8 m."""
    v, u = np.mgrid[:480, :640]
    ray = np.stack([(u - CX_IR) / FX_IR, (v - CY_IR) / FY_IR, np.ones_like(u, float)], -1)
    d = np.full((480, 640), 3.8)
    q = x @ R.T - np.asarray(T_IR_TO_RGB)
    for a, b, r in (*LIMBS, (5, 6, 0.07), (11, 12, 0.09), (5, 11, 0.1), (6, 12, 0.1), (5, 12, 0.11), (6, 11, 0.11)):
        for s in np.linspace(0, 1, 36):
            c = q[a] + s * (q[b] - q[a])
            cu, cv, m = c[0] / c[2] * FX_IR + CX_IR, c[1] / c[2] * FY_IR + CY_IR, int(1.3 * r / c[2] * FX_IR) + 3
            box = np.s_[max(0, int(cv) - m):max(0, int(cv) + m), max(0, int(cu) - m):max(0, int(cu) + m)]
            w = ray[box]
            k, n = w @ c, (w**2).sum(-1)
            disc = k * k - n * (c @ c - r * r)
            d[box] = np.minimum(d[box], np.where(disc > 0, (k - np.sqrt(np.maximum(disc, 0))) / n, 9.0))
    return d.astype(np.float32)


def view(x: np.ndarray) -> DepthView:
    return DepthView("k", depth_of(x), R, np.zeros(3), _LENS.copy(), 0.0)


def test_the_surface_tells_where_the_person_has_moved():
    b = BodyFilter(H)
    b.set_floor(UP, FLOOR)
    x = person(0.0)
    b.start(x, np.full(17, 0.01), 0.0)
    s = BodySurface()
    s.learn(b, [view(x)], 0.0)
    assert s.ready
    moved = x + (0.03, 0.0, 0.06)
    b.Ppp = b.Ppp + np.kron(np.ones((17, 17)), np.eye(3)) * 0.1**2
    points = s.align(b, [view(moved)], 0.02)
    assert s.found > 0.6 and points[5:17].min() > 0
    off = (b.x - moved)[[5, 6, 7, 8, 11, 12, 13, 14]]
    assert np.abs(off[:, 2]).max() < 0.02                            # toward the camera: seen directly
    assert abs(np.median(off[:, 0])) < 0.02                          # sideways: from the outline


def test_nothing_is_found_where_nobody_is():
    b = BodyFilter(H)
    x = person(0.0)
    b.start(x, np.full(17, 0.02), 0.0)
    s = BodySurface()
    s.learn(b, [view(x)], 0.0)
    s.align(b, [DepthView("k", np.full((480, 640), 3.8, np.float32), R, np.zeros(3), _LENS.copy(), 0.0)], 0.02)
    assert s.found < 0.1
    assert np.abs(b.x - x).max() < 0.05


def test_the_drawing_shows_the_person_where_the_color_camera_would():
    x = person(0.0)
    im = draw(depth_of(x), 0, None, 2.2)
    assert im.shape == (240, 320, 3) and im.dtype == np.uint8
    q = x @ R.T
    for j in (7, 8, 13, 14, 5, 6):
        u, v = q[j, 0] / q[j, 2] * FX_RGB + CX_RGB, q[j, 1] / q[j, 2] * FY_RGB + CY_RGB
        assert im[int(v / 2), int(u / 2), 0] != 190, j                # drawn, not background
    assert im[20, 20, 0] == 190 and im[120, 300, 0] == 190


def test_color_is_given_up_in_the_dark_and_taken_up_again():
    w = ColorWatch()
    lit, black = np.full((480, 640, 3), 90, np.uint8), np.random.default_rng(0).integers(0, 7, (480, 640, 3), np.uint8)
    assert w.use_color(lit, 0.0)
    assert not w.use_color(black, 0.1)
    used = [w.use_color(lit, 0.2 + i / 30) for i in range(60)]
    assert 1 <= sum(used) <= 4                                        # looks again now and then
    w2 = ColorWatch()
    w2.use_color(black, 0.0)
    assert w2.use_color(lit, 5.0)
    w2.judge(0.9, True, 5.0)
    assert all(w2.use_color(lit, 5.0 + i / 30) for i in range(1, 30))


def test_color_is_given_up_when_recognition_keeps_failing_in_it():
    w = ColorWatch()
    glare = np.full((480, 640, 3), 250, np.uint8)
    for i in range(30):
        if w.use_color(glare, i / 30):
            w.judge(0.02, True, i / 30)
    assert w.useless
    w = ColorWatch()
    for i in range(30):
        assert w.use_color(glare, i / 30)
        w.judge(0.02, False, i / 30)                                  # nobody expected in view: no reason to blame the light




def _tracker() -> MultikonnectTracker:
    """Only the part that decides which picture each camera contributes; the rest needs a pose network."""
    t = MultikonnectTracker.__new__(MultikonnectTracker)
    t._drawn, t._blind, t._color_watch, t._drawing, t._draw_pool, t._active = set(), set(), {}, {}, None, False
    return t


def _frame(kinect: np.ndarray, eye: np.ndarray, at: float) -> MultiViewFrame:
    lens, pose = CameraIntrinsics(640, 480, 525.0, 525.0, 320.0, 240.0), CameraExtrinsics()
    return MultiViewFrame(at, {
        "kinect0": CameraObservation("kinect0", CameraModality.RGBD, at, lens, pose, kinect, depth_of(person(0.0)), flip_depth_x=False, depth_is_kinect_ir=True),
        "ps3eye0": CameraObservation("ps3eye0", CameraModality.RGB, at, lens, pose, eye),
    }, 0.0)


def test_in_the_light_every_picture_is_passed_on_untouched():
    t, lit = _tracker(), np.full((480, 640, 3), 90, np.uint8)
    for i in range(40):
        f = _frame(lit, lit, i / 30)
        # A camera without depth may recognize nothing for a while, say from behind: that is no reason to drop it
        t._color_watch.setdefault("ps3eye0", ColorWatch()).judge(0.0, True, i / 30)
        assert t._replace_useless_color(f, []) is f
    assert not t._drawn and not t._blind


def test_in_the_dark_depth_is_drawn_and_cameras_without_it_are_left_out():
    t, black = _tracker(), np.zeros((480, 640, 3), np.uint8)
    out = t._replace_useless_color(_frame(black, black, 1.0), []).observations
    assert set(out) == {"kinect0"} and t._drawn == {"kinect0"} and t._blind == {"ps3eye0"}
    assert out["kinect0"].rgb_bgr.shape == (240, 320, 3) and out["kinect0"].rgb_bgr.std() > 5


def test_an_empty_chair_is_furniture_and_a_person_is_not():
    """A vague body on surfaces that never move is no person; one who moves now and then is, and so is a clearly recognized one."""
    t = _tracker()
    x = person(0.0)
    still, alive = StillRoom(), StillRoom()
    for i in range(0, 200, 5):
        now = i / 30
        still.observe(view(x), now)
        alive.observe(view(x + (0.12 * np.sin(now), 0.0, 0.1 * np.cos(1.3 * now))), now)
    assert still.share([view(x)], x[5:17], now) > 0.9
    assert alive.share([view(x)], x[5:17], now) < 0.3
    t.room = still
    assert t._is_furniture([view(x)], x[5:17], True, now)
    assert not t._is_furniture([view(x)], x[5:17], False, now)
    t.room = alive
    assert not t._is_furniture([view(x)], x[5:17], True, now)
