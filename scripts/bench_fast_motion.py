"""How much of a fast movement does the body model keep, and how calm is it at rest?

Exact truth: a simulated person stands still, waves, makes small quick gestures, shuffle dances and spins in front of two Kinects that
face each other (and two webcams if wanted). Detections carry the errors measured on a recording against a much larger network: a slow
offset per camera and joint, errors that last about a fifth of a second, 5-8 mm of new error in every picture, more of it in motion,
and now and then a guess that is plainly wrong.

    python scripts/bench_fast_motion.py            # body filter of this repository

Columns: relative error in 1-3 Hz and 3-8 Hz (0 = perfect, 1 = the movement is lost), share of the movement that arrives, and at rest
the shake in mm.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FS = 240.0
SCENES = ("still", "wave", "gestures", "shuffle", "spin", "freeze")
GROUPS = {"wrists": (9, 10), "elbows": (7, 8), "ankles": (15, 16), "knees": (13, 14), "torso": (5, 6, 11, 12)}
BANDS = ((1.0, 3.0), (3.0, 8.0))


def _two_bone(a: np.ndarray, c: np.ndarray, l1: float, l2: float, pole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Middle joint between `a` and `c`, and `c` moved within reach."""
    d = c - a
    n = np.linalg.norm(d, axis=1, keepdims=True)
    r = np.minimum(n, 0.999 * (l1 + l2))
    u = d / n
    along = (l1 * l1 - l2 * l2 + r * r) / (2.0 * r)
    side = pole - (pole * u).sum(1, keepdims=True) * u
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    return a + along * u + np.sqrt(np.maximum(l1 * l1 - along**2, 0.0)) * side, a + r * u


def _snap(phase: np.ndarray, sharp: float = 2.0) -> np.ndarray:
    """A swing between -1 and 1 that moves quickly and rests at the ends, like a dance step."""
    return np.tanh(sharp * np.sin(2.0 * np.pi * phase)) / np.tanh(sharp)


def motion(scene: str, seconds: float, seed: int = 0, flicks: bool = False) -> np.ndarray:
    """`(samples, 17, 3)` joints at `FS`; x right, y up, standing at z = 2.2. `flicks`: small quick hand gestures on top of anything else."""
    t = np.arange(int(seconds * FS)) / FS
    rng = np.random.default_rng(seed)
    o = np.zeros_like(t)
    beat = 2.2 * t                                                            # steps per second, 132 bpm
    sway = 0.006 * np.sin(2 * np.pi * 0.25 * t)
    hip = np.stack([sway, 0.93 + o, o], 1)
    yaw = 0.05 * np.sin(2 * np.pi * 0.1 * t)
    foot = [np.stack([s * 0.11 + o, 0.08 + o, o], 1) for s in (1, -1)]
    hand = [np.stack([s * 0.26 + o, 0.93 + o, 0.10 + o], 1) for s in (1, -1)]
    if scene == "wave":
        for s, h in zip((1, -1), hand):
            h[:] = np.stack([s * (0.45 + 0.16 * np.sin(2 * np.pi * 2.6 * t)), 1.55 + 0.05 * np.sin(2 * np.pi * 5.2 * t + s), 0.25 + o], 1)
    if scene == "gestures":                                                   # flicks of 2-5 cm that last about a tenth of a second
        for s, h in zip((1, -1), hand):
            h[:] = np.stack([s * 0.22 + 0.03 * np.sin(2 * np.pi * 0.5 * t), 1.15 + o, 0.35 + o], 1)
            for t0 in np.arange(1.0, seconds - 1.0, 0.45) + rng.uniform(-0.1, 0.1, len(np.arange(1.0, seconds - 1.0, 0.45))):
                h += rng.normal(0.0, 0.025, 3) * np.exp(-0.5 * ((t - t0) / 0.05) ** 2)[:, None]
        hip[:, 1] += 0.012 * np.sin(2 * np.pi * 2.2 * t)
    if scene in ("shuffle", "freeze"):                                        # running man: slide, lift, kick, with a bounce on every beat
        hip[:, 1] += -0.06 + 0.03 * np.cos(2 * np.pi * beat)
        hip[:, 0] += 0.10 * np.sin(2 * np.pi * beat / 8)
        for i, s in enumerate((1, -1)):
            p = beat / 2 + 0.5 * i
            lift = np.maximum(np.sin(2 * np.pi * p), 0.0) ** 1.5
            foot[i] = np.stack([s * 0.11 + 0.06 * _snap(p / 2) + hip[:, 0], 0.08 + 0.28 * lift, 0.24 * _snap(p + 0.2)], 1)
            hand[i] = np.stack([s * 0.24 + 0.08 * _snap(p), 1.15 + 0.14 * _snap(p + 0.1), 0.25 + 0.16 * _snap(p + 0.5)], 1)
        yaw = 0.35 * _snap(beat / 4)
    if scene == "spin":
        yaw = 2 * np.pi * (t / 1.6)
        for i, s in enumerate((1, -1)):
            hand[i][:, 0], hand[i][:, 1] = s * 0.60, 1.25
            foot[i][:, 1] += 0.06 * np.maximum(np.sin(2 * np.pi * (2 * t + 0.5 * i)), 0.0)
    if flicks:
        for h in hand:
            for t0 in np.arange(2.0, seconds - 1.0, 0.45) + rng.uniform(-0.1, 0.1, len(np.arange(2.0, seconds - 1.0, 0.45))):
                h += rng.normal(0.0, 0.025, 3) * np.exp(-0.5 * ((t - t0) / 0.05) ** 2)[:, None]
    x = np.zeros((len(t), 17, 3))
    left, up, fwd = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    neck = hip + [0.0, 0.49, 0.02]
    for i, s in enumerate((1, -1)):
        x[:, 5 + i], x[:, 11 + i] = neck + s * 0.175 * left, hip + s * 0.105 * left
        x[:, 7 + i], x[:, 9 + i] = _two_bone(x[:, 5 + i], hand[i], 0.28, 0.25, np.array([s * 0.5, -0.6, -0.6]))
        x[:, 13 + i], x[:, 15 + i] = _two_bone(x[:, 11 + i], foot[i], 0.415, 0.40, fwd + 0.05 * s * left)
        x[:, 1 + i] = neck + s * 0.033 * left + 0.20 * up + 0.085 * fwd
        x[:, 3 + i] = neck + s * 0.075 * left + 0.185 * up
    x[:, 0] = neck + 0.17 * up + 0.10 * fwd
    c, n = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    X, Z = x[..., 0].copy(), x[..., 2].copy()
    x[..., 0], x[..., 2] = c * X + n * Z, -n * X + c * Z + 2.2
    if scene == "freeze":                                                     # the dance stops after 6 s
        k = np.arange(len(t))
        x = x[np.minimum(k, int(6.0 * FS))]
    return gaussian_filter1d(x, 0.008 * FS, axis=0)                           # bodies have mass


def _ou(rng: np.random.Generator, n: int, dt: float, tau: float, shape: tuple) -> np.ndarray:
    f = np.exp(-dt / tau)
    out = np.empty((n, *shape))
    out[0] = rng.normal(size=shape)
    e = rng.normal(size=(n, *shape)) * np.sqrt(1 - f * f)
    for i in range(1, n):
        out[i] = f * out[i - 1] + e[i]
    return out


def camera_rig(webcams: bool) -> list[tuple[str, np.ndarray, np.ndarray, float, float]]:
    """name, world -> camera rotation, translation, pictures per second, size of the errors"""
    out = []
    for name, pos, fps, k in (("kinect0", (0.0, 1.0, 0.0), 30.0, 1.0), ("kinect1", (0.3, 1.2, 4.4), 30.0, 1.0),
                              ("eye0", (-1.9, 1.5, 0.9), 30.0, 1.5), ("eye1", (1.9, 1.5, 0.9), 30.0, 1.5))[: 4 if webcams else 2]:
        p = np.array(pos)
        z = np.array([0.0, 0.95, 2.2]) - p
        z /= np.linalg.norm(z)
        r = np.cross([0.0, -1.0, 0.0], z)
        r /= np.linalg.norm(r)
        R = np.stack([r, np.cross(z, r), z])
        out.append((name, R, -R @ p, fps, k))
    return out


def detections(x: np.ndarray, webcams: bool, skin: np.ndarray, seed: int = 0, together: bool = False) -> list[tuple[float, list[dict]]]:
    """What the tracker would get, one set of views per step."""
    rng = np.random.default_rng(seed)
    v = np.linalg.norm(np.gradient(x, axis=0), axis=2) * FS
    per: list[list[tuple[float, dict]]] = []
    for name, R, t, fps, k in camera_rig(webcams):
        at = np.arange(rng.uniform(0, 1 / fps), len(x) / FS - 0.02, 1 / fps)
        n = len(at)
        leg = np.r_[np.ones(13), 1.5 * np.ones(4)]
        slow = (_ou(rng, n, 1 / fps, 6.0, (17, 2)) * 0.017 + _ou(rng, n, 1 / fps, 0.2, (17, 2)) * 0.007) * leg[:, None] * k
        conf_w = _ou(rng, n, 1 / fps, 0.3, (17,)) * 0.05
        out = []
        for i, s in enumerate(at):
            j = int(s * FS)
            q = x[j] @ R.T + t
            new = rng.normal(size=(17, 2)) * (0.0055 * leg * k + 0.004 * v[j])[:, None]
            conf = np.clip(0.90 - 0.05 * v[j] + conf_w[i], 0.05, 0.97)
            uv = q[:, :2] + slow[i] + new
            guess = rng.random(17) < 0.02
            uv[guess] += rng.normal(0.0, 0.3, (int(guess.sum()), 2))
            conf[guess] = rng.uniform(0.15, 0.6, int(guess.sum()))
            depth = np.full(17, np.nan)
            if name.startswith("kinect"):
                depth = q[:, 2] - skin + rng.normal(0.0, 0.012, 17)
                off = rng.random(17) < 0.04
                depth[off] += rng.choice([-0.3, 0.8], int(off.sum()))
                depth[rng.random(17) < 0.1] = np.nan
            out.append((s, dict(R=R, t=t, f=525.0, xyn=uv / q[:, 2:3], conf=conf, depth=depth, weight=1.0, name=name)))
        per.append(out)
    if not together:                                                          # a step for every picture as it arrives, as in Studio
        return sorted(((s + 0.004, [dict(d, lag=0.004)]) for p in per for s, d in p), key=lambda a: a[0])
    steps = []
    for i in range(min(len(p) for p in per) - 1):                             # a step when the newest Kinect picture is there
        got = [p[i] for p in per]
        now = max(s for s, _ in got) + 0.004
        steps.append((now, [dict(d, lag=now - s) for s, d in got]))
    return steps


def band(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return gaussian_filter1d(y, FS * 0.1325 / hi, axis=0) - gaussian_filter1d(y, FS * 0.1325 / lo, axis=0)


def follow(B, x: np.ndarray, webcams: bool, seed: int, together: bool) -> tuple[np.ndarray, float]:
    """What the filter shows at every sample of `x`, and when the last picture came."""
    steps = detections(x, webcams, B._SKIN, seed, together)
    b = B.BodyFilter(1.70)
    b.set_floor(np.array([0.0, 1.0, 0.0]), 0.0)
    T, J = [], []
    for now, views in steps:
        V = [B.BodyView(**v) for v in views]
        if not b.active and not b.bootstrap(V, now):
            continue
        b.update(V, now)
        T.append(now)
        J.append(b.shown.copy())
    T, J = np.array(T), np.array(J)
    g = np.arange(len(x)) / FS
    return np.stack([np.interp(g, T, J.reshape(len(T), -1)[:, k]) for k in range(51)], 1).reshape(-1, 17, 3), float(T[-1])


def small_gestures(B, scene: str, webcams: bool = False, seed: int = 0, together: bool = False) -> tuple[float, float]:
    """Quick hand gestures of 2-5 cm during `scene`: share that arrives, and delay in ms. Same errors with and without them, so that
    the difference between both runs is what they alone do to the result."""
    x = [motion(scene, 20.0, seed, flicks=f) for f in (False, True)]
    y = [follow(B, a, webcams, seed, together)[0] for a in x]
    want, got = (x[1] - x[0])[480:-240, 9:11].reshape(-1, 6), (y[1] - y[0])[480:-240, 9:11].reshape(-1, 6)
    late = range(0, 31)                                                       # samples
    c = [float((got[k:] * want[: len(want) - k]).sum()) for k in late]
    k = int(np.argmax(c))
    return c[k] / float((want * want).sum()), 1e3 * k / FS


def run(B, scene: str, webcams: bool = False, seconds: float = 20.0, seed: int = 0, together: bool = False) -> dict[str, tuple[float, ...]]:
    x = motion(scene, seconds, seed)
    Y, end = follow(B, x, webcams, seed, together)
    g = np.arange(len(x)) / FS
    use = (g > (7.0 if scene == "freeze" else 2.0)) & (g < end - 0.5)
    out = {}
    for name, js in GROUPS.items():
        r = []
        for lo, hi in BANDS:
            p, q = band(Y[:, js], lo, hi)[use], band(x[:, js], lo, hi)[use]
            r += [float(np.sqrt(((p - q) ** 2).sum() / max((q * q).sum(), 1e-12))), float((p * q).sum() / max((q * q).sum(), 1e-12))]
        e = (Y - x)[use][:, js]
        shake = (gaussian_filter1d(Y, FS * 0.01, axis=0) - gaussian_filter1d(Y, FS * 0.15, axis=0))[use][:, js]
        out[name] = (*r, 1e3 * float(np.sqrt((shake**2).sum(-1).mean())), 1e3 * float(np.linalg.norm(e, axis=-1).mean()))
    return out


def table(B, scenes=SCENES, webcams: bool = False, seeds=(0,), together: bool = False) -> str:
    jobs = [(s, k) for s in scenes for k in seeds]
    first = run(B, "still", webcams, 3.0)                                     # compiles everything once
    del first
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda a: run(B, a[0], webcams, 20.0, a[1], together), jobs))
    lines = []
    for s in scenes:
        r = [q for (a, _), q in zip(jobs, res) if a == s]
        cells = []
        for name in GROUPS:
            m = np.mean([q[name] for q in r], axis=0)
            cells.append(f"{name} {m[4]:4.1f} mm shake, {m[5]:3.0f} off" if s in ("still", "freeze") else
                         f"{name} {m[0]:.2f} ({100 * m[1]:3.0f} %) {m[2]:.2f} ({100 * m[3]:3.0f} %) {m[5]:3.0f} mm")
        lines.append(f"{s:9s} " + " | ".join(cells))
    for s in ("still", "shuffle", "spin"):
        m = np.mean([small_gestures(B, s, webcams, k, together) for k in seeds], axis=0)
        lines.append(f"{s:9s} with hand gestures of 2-5 cm: {100 * m[0]:3.0f} % of them arrive, {m[1]:3.0f} ms late")
    return "\n".join(lines)


def load(path: str | None, settings: dict[str, str] | None = None):
    if path is None:
        from kononect.multikonnect import body_filter as B
    else:
        spec = importlib.util.spec_from_file_location("kononect.multikonnect.bf_alt", path)
        B = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = B
        spec.loader.exec_module(B)
    for k, v in (settings or {}).items():
        assert hasattr(B, k), k
        setattr(B, k, eval(v, {"np": np, **vars(B)}))
    return B


if __name__ == "__main__":
    args = sys.argv[1:]
    path = next((a[4:] for a in args if a.startswith("mod:")), None)
    sets = dict(s.split("=", 1) for a in args if "=" in a for s in a.split(";"))
    print(" ".join(a for a in args if "=" in a) or "base", "+webcams" if "webcams" in args else "two Kinects")
    print(table(load(path, sets), webcams="webcams" in args, together="together" in args))
