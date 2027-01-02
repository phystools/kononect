"""The probabilistic body model: unseen joints, identity, outliers, late cameras."""
from __future__ import annotations

import math

import numpy as np

from kononect.multikonnect.body_filter import _LLEN, _SKIN, BodyFilter, BodyView

H = 1.68
UP = np.array([0.0, 1.0, 0.0])
FLOOR = -1.0
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def person(t: float = 0.0, sway: float = 0.12) -> np.ndarray:
    """Standing 2.2 m away, facing the camera at the origin (left side at +X), swaying, waving the left arm."""
    ln = _LLEN * H
    x = np.zeros((17, 3))
    c = np.array([sway * math.sin(1.5 * t), 0.0, 2.2])
    hip_y = FLOOR + 0.08 + 0.995 * (ln[4] + ln[6])
    x[11], x[12] = c + (0.5 * ln[9], hip_y, 0.0), c + (-0.5 * ln[9], hip_y, 0.0)
    x[5], x[6] = c + (0.5 * ln[8], hip_y + 0.475, 0.0), c + (-0.5 * ln[8], hip_y + 0.475, 0.0)
    a = 0.5 + 0.5 * math.sin(3.0 * t)
    x[7] = x[5] + ln[0] * np.array([math.sin(a), -math.cos(a), 0.0])
    x[9] = x[7] + ln[2] * np.array([math.sin(a), 0.0, -math.cos(a)])
    x[8] = x[6] + (0.0, -ln[1], 0.0)
    x[10] = x[8] + ln[3] * np.array([0.0, -0.85, -math.sqrt(1 - 0.85**2)])
    for hip, knee, ank in ((11, 13, 15), (12, 14, 16)):
        x[ank] = (x[hip][0], FLOOR + 0.08, 2.2)
        x[knee] = 0.5 * (x[hip] + x[ank]) + (0.0, 0.0, -0.04)
    neck = 0.5 * (x[5] + x[6])
    x[0] = neck + (0.0, 0.17, -0.10)
    x[1], x[2] = neck + (0.03, 0.20, -0.08), neck + (-0.03, 0.20, -0.08)
    x[3], x[4] = neck + (0.075, 0.18, 0.0), neck + (-0.075, 0.18, 0.0)
    return x


def view(x: np.ndarray, pos: tuple, conf: np.ndarray, rng=None, depth: bool = True, noise: float = 0.0, lag: float = 0.0) -> BodyView:
    """Camera at `pos` looking at the person's chest."""
    f = np.array([0.0, 0.0, 2.2]) - np.array(pos)
    f /= np.linalg.norm(f)
    r = np.cross(UP, f)
    r /= np.linalg.norm(r)
    R = np.stack([r, -np.cross(f, r), f])
    q = (x - np.array(pos)) @ R.T
    if rng is not None:
        q = q + rng.normal(0, noise, q.shape)
    return BodyView(R=R, t=-R @ np.array(pos, float), f=530.0, xyn=q[:, :2] / q[:, 2:], conf=conf.copy(),
                    depth=np.where(conf > 0.4, q[:, 2] - _SKIN, np.nan) if depth else np.full(17, np.nan), lag=lag)


def track(frames: int, make, dt: float = 1 / 30) -> tuple[BodyFilter, np.ndarray]:
    b = BodyFilter(H)
    b.set_floor(UP, FLOOR)
    out = []
    for i in range(frames):
        vs = make(i * dt)
        if not b.active:
            assert b.bootstrap(vs, i * dt)
        b.update(vs, i * dt)
        out.append(b.x.copy())
    return b, np.array(out)


def test_follows_a_visible_person() -> None:
    rng = np.random.default_rng(0)
    c = np.full(17, 0.9)
    _, out = track(90, lambda t: [view(person(t), (0, 0, 0), c, rng, noise=0.01), view(person(t), (1.6, 0.2, 0.8), c, rng, noise=0.01)])
    truth = np.array([person(i / 30) for i in range(90)])
    assert np.median(np.linalg.norm(out - truth, axis=2)[30:]) < 0.035


def test_legs_outside_every_picture_stay_steady_and_plausible() -> None:
    """Cameras guess the cut-off legs differently and wildly in every frame, as pose models do."""
    rng = np.random.default_rng(1)
    c = np.full(17, 0.9)
    c[13:] = (0.30, 0.30, 0.15, 0.15)

    def make(t: float) -> list[BodyView]:
        vs = []
        for p in ((0, 0, 0), (1.6, 0.2, 0.8)):
            x = person(t)
            x[13:15] += rng.normal(0, 0.15, (2, 3))
            x[15:17] += rng.normal(0, 0.30, (2, 3))
            vs.append(view(x, p, c, rng, noise=0.01))
        return vs

    b, out = track(150, make)
    legs, truth = out[60:, 13:17], np.array([person(i / 30) for i in range(150)])[60:, 13:17]
    assert np.linalg.norm(np.diff(legs, axis=0), axis=2).max() < 0.04          # no jumps
    assert np.median(np.linalg.norm(legs - truth, axis=2)) < 0.12
    assert (legs[:, 2:, 1] > FLOOR).all()
    conf = b.confidence()
    assert conf[13:].max() < 0.5 < 0.8 < conf[[5, 6, 11, 12]].min()            # 0.5: reported as visible


def test_one_camera_with_exchanged_labels_changes_nothing() -> None:
    c = np.full(17, 0.9)

    def make(t: float) -> list[BodyView]:
        x = person(t)
        wrong = 1.0 < t < 1.6
        return [view(x, (0, 0, 0), c), view(x[MIRROR] if wrong else x, (1.6, 0.2, 0.8), c)]

    _, out = track(75, make)
    truth = np.array([person(i / 30) for i in range(75)])
    assert np.linalg.norm(out - truth, axis=2)[15:].max() < 0.12


def test_recovers_from_a_mirrored_start() -> None:
    c = np.full(17, 0.9)
    _, out = track(120, lambda t: [view(person(t)[MIRROR] if t < 0.05 else person(t), p, c) for p in ((0, 0, 0), (1.6, 0.2, 0.8))])
    err = np.linalg.norm(out - np.array([person(i / 30) for i in range(120)]), axis=2)
    assert np.median(err[75:]) < 0.05


def test_a_wild_detection_does_not_pull() -> None:
    c = np.full(17, 0.9)

    def make(t: float) -> list[BodyView]:
        x = person(t)
        y = x.copy()
        if 1.0 < t < 1.2:
            y[9] += (-0.8, 0.5, 0.0)
        return [view(y, (0, 0, 0), c), view(x, (1.6, 0.2, 0.8), c), view(x, (-1.5, 0.2, 0.9), c)]

    _, out = track(60, make)
    truth = np.array([person(i / 30) for i in range(60)])
    assert np.linalg.norm(out[:, 9] - truth[:, 9], axis=1)[15:].max() < 0.12


def test_late_camera_is_compared_with_the_past() -> None:
    c = np.full(17, 0.9)

    def run(lag: float) -> float:
        def make(t: float) -> list[BodyView]:
            return [view(person(t, 0.4), (0, 0, 0), c), view(person(t - 0.1, 0.4), (1.6, 0.2, 0.8), c, depth=False, lag=lag)]
        _, out = track(120, make)
        truth = np.array([person(i / 30, 0.4) for i in range(120)])
        return float(np.linalg.norm(out - truth, axis=2)[30:, 5:13].mean())

    assert run(0.1) < 0.75 * run(0.0)


def test_covariance_stays_healthy_without_any_detection() -> None:
    c = np.full(17, 0.9)
    b, _ = track(30, lambda t: [view(person(t), (0, 0, 0), c)])
    s0 = b.sigma().copy()
    for i in range(30, 90):
        b.update([], i / 30)
    assert np.isfinite(b.x).all() and (np.linalg.eigvalsh(b.Ppp) > -1e-9).all()
    assert (b.sigma()[5:] > s0[5:]).all() and np.linalg.norm(b.x - person(29 / 30), axis=1).max() < 0.8


def test_cameras_that_see_nothing_do_not_outvote_the_one_that_does() -> None:
    """Three cameras cut off the left ankle and guess it inside their pictures, always at the same wrong place; one sees it."""
    sure, guess = np.full(17, 0.9), np.full(17, 0.9)
    sure[15], guess[15] = 0.46, 0.08

    def make(t: float) -> list[BodyView]:
        x = person(t)
        wrong = x.copy()
        wrong[15] += (0.05, 0.35, 0.0)
        return [view(x, (0, 0, 0), sure)] + [view(wrong, p, guess) for p in ((1.6, 0.2, 0.8), (-1.6, 0.2, 0.8), (0.8, 0.3, 0.2))]

    _, out = track(90, make)
    truth = np.array([person(i / 30) for i in range(90)])
    assert np.median(np.linalg.norm(out - truth, axis=2)[45:, 15]) < 0.015        # 0.039 when guesses count as imprecise sightings


def test_a_correction_glides_while_a_fast_movement_is_shown_at_once() -> None:
    def play(wrist, seen_from: float) -> tuple[np.ndarray, np.ndarray]:
        b = BodyFilter(H)
        b.set_floor(UP, FLOOR)
        shown, est = [], []
        for i in range(90):
            c = np.full(17, 0.9)
            if 0.3 < i / 30 < seen_from:
                c[[7, 9]] = 0.03                                  # nobody sees the arm: the model lets it hang down
            x = person(0.0)
            x[9] += wrist(i / 30)
            vs = [view(x, (0, 0, 0), c), view(x, (1.6, 0.2, 0.8), c)]
            if not b.active:
                assert b.bootstrap(vs, i / 30)
            b.update(vs, i / 30)
            shown.append(b.shown[9].copy())
            lead = b.shown[9] - b.x[9] - b._behind[9]             # what makes up for the filter's own lag
            est.append(b.x[9] + lead)
        return np.array(shown), np.array(est)

    shown, est = play(lambda t: np.zeros(3), 2.0)                 # the arm was raised all along
    step = lambda p: np.linalg.norm(np.diff(p, axis=0), axis=1)[50:].max()  # noqa: E731
    assert step(est) > 0.07
    assert step(shown) < step(est) - 0.004
    assert np.linalg.norm(shown[-1] - est[-1]) < 1e-3
    shown, est = play(lambda t: np.array([0.0, 0.15 * np.sin(2 * np.pi * 1.5 * t), 0.0]), 0.0)      # 1.4 m/s back and forth
    assert np.linalg.norm(shown - est, axis=1)[20:].max() < 0.02


def test_depth_taken_at_another_time_than_the_color_picture() -> None:
    """Walking toward a single camera at 1.5 m/s, depth pictures 18 ms older than the color pictures."""
    c = np.full(17, 0.9)

    def error(told: float) -> float:
        b = BodyFilter(H)
        b.set_floor(UP, FLOOR)
        err = []
        for i in range(45):
            at = lambda t: person(0.0) + (0.0, 0.0, 1.0 - 1.5 * t)  # noqa: E731, B023
            v, old = view(at(i / 30), (0, 0, 0), c), view(at(i / 30 - 0.018), (0, 0, 0), c)
            v.depth, v.depth_lag = old.depth, told
            if not b.active:
                assert b.bootstrap([v], i / 30)
            b.update([v], i / 30)
            err.append(np.abs(np.median(b.x[5:, 2] - at(i / 30)[5:, 2])))
        return float(np.median(err[25:]))

    assert error(0.0) > 0.018
    assert error(0.018) < 0.5 * error(0.0)


def test_who_is_no_longer_detected_is_forgotten() -> None:
    """Steps without a detection used to leave `confidence` as it was, for good: a person seen in a coat on the door stayed there."""
    c = np.full(17, 0.9)
    b, _ = track(30, lambda t: [view(person(t), (0, 0, 0), c)])
    b.predict(1.0 + 1 / 60)
    assert b.confidence()[5:].min() > 0.7                                      # a step between two pictures changes nothing
    sigma = b.sigma().copy()
    for i in range(180):
        b.predict(1.05 + i / 60)
    assert b.confidence().max() < 0.25
    assert (b.sigma() > 3.0 * sigma).all()
