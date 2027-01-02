"""End-to-end Multikonnect accuracy benchmark on a rendered person with known joint positions.

Renders a clothed mannequin in a textured room into two simulated Kinects (RGB + depth) and one RGB webcam, then
runs the real tracker (3D Gaussian Splat engine, ViTPose, solver, filters) and scores it against the true joints,
split by how many physical cameras can actually see each joint.

    python scripts/bench_multikonnect_occlusion.py [--scenario clear furniture closeup] [--mode splat views] [--frames 210]

This is a simulation: real sensors, clothing and lighting differ. Use it to compare tracker versions, not as an
absolute accuracy figure.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kononect.blend_avatar import _rasterize_uv_zbuf_njit
from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
from kononect.multikonnect.sources import CallbackCameraNode
from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation, MultiViewFrame

FLOOR_Y = -0.95
SCENARIOS = ("clear", "furniture", "closeup", "cropped")
FPS = 30.0
_LR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


# ---------------------------------------------------------------- motion
def person_joints(t: float, scenario: str) -> np.ndarray:
    """COCO-17 joints of a 1.72 m person. World is X right, Y up, Z away; facing -Z puts the left side at +X."""
    yaw = math.radians(38.0) * math.sin(0.9 * t)
    pel = np.array([0.18 * math.sin(0.6 * t), 0.0, 2.05 + 0.12 * math.sin(0.8 * t)])
    if scenario == "closeup":
        pel += (0.0, 0.0, -0.55 * (0.5 - 0.5 * math.cos(2 * math.pi * t / 5.0)))
        yaw *= 0.5
    elif scenario == "cropped":  # stands too close: legs, and raised hands at times, are outside every camera
        pel += (0.0, 0.0, -0.72 * (0.5 - 0.5 * math.cos(2 * math.pi * t / 4.0)))
        yaw *= 0.6
    left = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
    fwd = np.array([math.sin(yaw), 0.0, -math.cos(yaw)])
    up = np.array([0.0, 1.0, 0.0])
    j = np.zeros((17, 3))
    lift = {+1: 0.30 * max(0.0, math.sin(2.4 * t)), -1: 0.30 * max(0.0, -math.sin(2.4 * t))}
    squat = 0.16 * max(0.0, math.sin(0.7 * t - 1.0))
    pel[1] = FLOOR_Y + 0.08 + 0.86 - squat
    neck = pel + 0.50 * up + 0.05 * math.sin(1.1 * t) * left + 0.05 * squat / 0.16 * fwd
    head = neck + 0.19 * up + 0.03 * fwd
    j[0] = head + 0.10 * fwd
    j[1], j[2] = (head + 0.035 * up + 0.085 * fwd + s * 0.032 * left for s in (1, -1))
    j[3], j[4] = (head + 0.01 * up + s * 0.075 * left for s in (1, -1))
    for s, sh, el, wr in ((1, 5, 7, 9), (-1, 6, 8, 10)):
        j[sh] = neck - 0.03 * up + s * 0.18 * left
        ab = 0.45 + 0.95 * (0.5 + 0.5 * math.sin(1.3 * t + (0.0 if s > 0 else 2.1)))
        fl = 0.55 * math.sin(1.7 * t + (0.0 if s > 0 else math.pi))
        d1 = s * math.sin(ab) * left - math.cos(ab) * up * math.cos(fl) + math.sin(fl) * fwd * math.cos(ab)
        d1 /= np.linalg.norm(d1)
        j[el] = j[sh] + 0.28 * d1
        bend = 0.5 + 0.5 * math.sin(2.1 * t + (0.6 if s > 0 else 0.0))
        d2 = d1 + bend * (0.8 * up + 0.7 * fwd)
        j[wr] = j[el] + 0.25 * d2 / np.linalg.norm(d2)
    for s, hp, kn, an in ((1, 11, 13, 15), (-1, 12, 14, 16)):
        j[hp] = pel + s * 0.10 * left
        ank = np.array([0.0, FLOOR_Y + 0.08 + lift[s], 0.0]) + (pel + s * 0.12 * left) * (1, 0, 1) + 0.25 * lift[s] * fwd
        d = ank - j[hp]
        L = min(float(np.linalg.norm(d)), 0.857)
        u = d / np.linalg.norm(d)
        a = (0.43**2 - 0.43**2 + L * L) / (2 * L)
        pole = fwd - (fwd @ u) * u
        j[kn] = j[hp] + a * u + math.sqrt(max(0.43**2 - a * a, 0.0)) * pole / np.linalg.norm(pole)
        j[an] = j[hp] + L * u
    return j


# ---------------------------------------------------------------- geometry
def _capsule(a: np.ndarray, b: np.ndarray, ra: float, rb: float, flat: float = 1.0, side: np.ndarray | None = None):
    n, prof = 14, [(-1.0, 0.05), (-0.75, 0.68), (-0.3, 0.96)]
    ax = b - a
    ln = float(np.linalg.norm(ax)) or 1e-6
    w = ax / ln
    ref = side if side is not None else (np.array([1.0, 0, 0]) if abs(w[0]) < 0.8 else np.array([0, 0, 1.0]))
    u = ref - (ref @ w) * w
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    rings = [(a + w * ra * h, ra * r) for h, r in prof] + [(a + ax * f, ra + (rb - ra) * f) for f in (0, 0.25, 0.5, 0.75, 1)]
    rings += [(b - w * rb * h, rb * r) for h, r in reversed(prof)]
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circ = np.cos(th)[:, None] * u + flat * np.sin(th)[:, None] * v
    verts = np.concatenate([c + r * circ for c, r in rings])
    i, k = np.meshgrid(np.arange(len(rings) - 1), np.arange(n), indexing="ij")
    p, q = i * n + k, i * n + (k + 1) % n
    tris = np.concatenate([np.stack([p, q, p + n], -1).reshape(-1, 3), np.stack([q, q + n, p + n], -1).reshape(-1, 3)])
    return verts, tris


SKIN, SHIRT, PANTS, SHOE, HAIR, WHITE, DARK, LIP, WALL, FLOOR, WOOD, POSTER = range(12)


def _textures() -> np.ndarray:
    rng = np.random.default_rng(5)
    base = [(140, 170, 215), (70, 60, 190), (110, 70, 45), (45, 45, 50), (30, 40, 60), (245, 245, 245), (25, 25, 30), (90, 80, 190),
            (175, 190, 200), (95, 120, 145), (60, 95, 140), (150, 110, 80)]
    tex = np.empty((len(base), 64, 64, 3), np.float32)
    for i, c in enumerate(base):
        amp = 6 if i < 8 else 26
        n = rng.normal(0, amp, (16, 16, 1)).repeat(4, 0).repeat(4, 1) + rng.normal(0, amp * 0.4, (64, 64, 1))
        tex[i] = np.clip(np.array(c) + n, 0, 255)
    tex[SHIRT, ::12] = (200, 200, 205)
    return tex.astype(np.uint8)


def _quad_grid(o: np.ndarray, du: np.ndarray, dv: np.ndarray, nu: int, nv: int):
    a, b = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    v = o + a.reshape(-1, 1) * du + b.reshape(-1, 1) * dv
    i, k = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    p = i * (nv + 1) + k
    return v, np.concatenate([np.stack([p, p + 1, p + nv + 1], -1).reshape(-1, 3), np.stack([p + 1, p + nv + 2, p + nv + 1], -1).reshape(-1, 3)])


def scene_mesh(j: np.ndarray, scenario: str):
    parts: list[tuple[np.ndarray, np.ndarray, int]] = []

    def add(m, tex: int) -> None:
        parts.append((m[0], m[1], tex))

    left = j[5] - j[6]
    left /= np.linalg.norm(left)
    hips, sho = 0.5 * (j[11] + j[12]), 0.5 * (j[5] + j[6])
    up = (sho - hips) / np.linalg.norm(sho - hips)
    fwd = np.cross(left, up)
    if fwd @ (j[0] - 0.5 * (j[3] + j[4])) < 0:
        fwd = -fwd
    add(_capsule(hips + 0.02 * up, sho - 0.06 * up, 0.150, 0.165, 0.68, left), SHIRT)
    add(_capsule(hips - 0.03 * up, hips + 0.05 * up, 0.155, 0.150, 0.72, left), PANTS)
    head = 0.5 * (j[3] + j[4])
    add(_capsule(sho, head - 0.06 * up, 0.055, 0.050), SKIN)
    add(_capsule(head - 0.045 * up + 0.015 * fwd, head + 0.045 * up + 0.01 * fwd, 0.072, 0.085, 1.1, left), SKIN)
    add(_capsule(head + 0.075 * up - 0.02 * fwd, head + 0.01 * up - 0.045 * fwd, 0.085, 0.080, 1.0, left), HAIR)
    add(_capsule(j[0] - 0.03 * fwd + 0.02 * up, j[0] - 0.012 * fwd, 0.012, 0.014), SKIN)
    add(_capsule(j[0] - 0.045 * up - 0.028 * fwd - 0.02 * left, j[0] - 0.045 * up - 0.028 * fwd + 0.02 * left, 0.007, 0.007), LIP)
    for e in (1, 2):
        add(_capsule(j[e] - 0.012 * left, j[e] + 0.012 * left, 0.010, 0.010), WHITE)
        add(_capsule(j[e] + 0.006 * fwd, j[e] + 0.008 * fwd, 0.007, 0.007), DARK)
        add(_capsule(j[e] + 0.024 * up - 0.016 * left, j[e] + 0.024 * up + 0.016 * left, 0.005, 0.005), HAIR)
    for e in (3, 4):
        add(_capsule(j[e] - 0.02 * up, j[e] + 0.02 * up, 0.014, 0.017), SKIN)
    for s, e, w in ((5, 7, 9), (6, 8, 10)):
        add(_capsule(j[s], j[s] + 0.72 * (j[e] - j[s]), 0.058, 0.052), SHIRT)
        add(_capsule(j[s] + 0.6 * (j[e] - j[s]), j[e], 0.043, 0.040), SKIN)
        add(_capsule(j[e], j[w], 0.040, 0.029), SKIN)
        d = (j[w] - j[e]) / np.linalg.norm(j[w] - j[e])
        add(_capsule(j[w] + 0.03 * d, j[w] + 0.12 * d, 0.036, 0.024, 0.5), SKIN)
    for h, k, a in ((11, 13, 15), (12, 14, 16)):
        add(_capsule(j[h], j[k], 0.082, 0.058), PANTS)
        add(_capsule(j[k], j[a], 0.058, 0.042), PANTS)
        add(_capsule(j[a] - 0.035 * np.array([0, 1, 0]) - 0.03 * fwd, j[a] - 0.045 * np.array([0, 1, 0]) + 0.15 * fwd, 0.042, 0.036), SHOE)
    n_body = sum(len(p[1]) for p in parts)
    X, Y, Z = np.eye(3)
    add(_quad_grid(np.array([-3.0, FLOOR_Y, -1.5]), 6 * X, 6 * Z, 24, 24), FLOOR)
    add(_quad_grid(np.array([-3.0, FLOOR_Y, 3.6]), 6 * X, 3 * Y, 20, 10), WALL)
    add(_quad_grid(np.array([-3.0, FLOOR_Y, -1.5]), 6 * Z, 3 * Y, 20, 10), WALL)
    add(_quad_grid(np.array([3.0, FLOOR_Y, -1.5]), 6 * Z, 3 * Y, 20, 10), WALL)
    add(_quad_grid(np.array([-1.6, 0.0, 3.58]), 0.9 * X, 0.7 * Y, 4, 4), POSTER)
    if scenario == "furniture":
        # Desk in front of the person: hides the legs from the front Kinect and the webcam
        o, sx, sy, sz = np.array([-0.95, FLOOR_Y, 1.15]), 1.45, 0.86, 0.35
        add(_quad_grid(o, sx * X, sy * Y, 8, 5), WOOD)
        add(_quad_grid(o + sz * Z, sx * X, sy * Y, 8, 5), WOOD)
        add(_quad_grid(o + sy * Y, sx * X, sz * Z, 8, 3), WOOD)
        for xo in (0.0, sx):
            add(_quad_grid(o + xo * X, sz * Z, sy * Y, 3, 5), WOOD)
    off, V, T, I = 0, [], [], []
    for v, t, tex in parts:
        V.append(v)
        T.append(t + off)
        I.append(np.full(len(t), tex, np.int32))
        off += len(v)
    return np.concatenate(V), np.concatenate(T).astype(np.int32), np.concatenate(I), n_body


def make_cameras(scenario: str = "clear") -> dict[str, tuple[CameraModality, CameraIntrinsics, CameraExtrinsics]]:
    tgt = (0.0, -0.10, 2.0)
    cams = {
        "kinect0": (CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world()),
        "kinect1": (CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.look_at((1.95, 0.25, 0.95), tgt)),
        "webcam0": (CameraModality.RGB, CameraIntrinsics.default_pinhole(640, 480, hfov_deg=68.0), CameraExtrinsics.look_at((-1.55, 0.45, 0.75), tgt)),
    }
    if scenario == "cropped":
        del cams["kinect1"]
        cams["webcam0"] = (CameraModality.RGB, cams["webcam0"][1], CameraExtrinsics.look_at((-0.9, 0.35, 0.35), (0.0, 0.25, 1.6)))
    return cams


def render(v: np.ndarray, t: np.ndarray, tex_i: np.ndarray, ext: CameraExtrinsics, intr: CameraIntrinsics, tex: np.ndarray):
    uv, z = ext.project_world(v, intr)
    e1, e2 = v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    shade = (0.62 + 0.42 * np.abs(n @ np.array([-0.30, 0.70, -0.64]))).astype(np.float32)
    c = np.zeros((480, 640, 4), np.uint8)
    zb = np.full((480, 640), 1e6, np.float32)
    uvs = np.zeros((len(t), 3, 2), np.float32)
    uvs[:, 1, 0] = uvs[:, 2, 1] = 0.97
    f32 = lambda a: np.ascontiguousarray(a, np.float32)  # noqa: E731
    _rasterize_uv_zbuf_njit(c, zb, f32(uv[:, 0]), f32(uv[:, 1]), f32(z), t, uvs, shade, tex_i, tex, False, 0, 480)
    return c[:, :, :3].copy(), zb


def build_sequence(scenario: str, n: int, cache_dir: Path, variant: int = 0) -> dict[str, np.ndarray]:
    f = cache_dir / f"mkbench_v2_{scenario}_{n}{f'_v{variant}' if variant else ''}.npz"
    if f.exists():
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    rng, cams, tex = np.random.default_rng(11), make_cameras(scenario), _textures()
    out: dict[str, np.ndarray] = {"gt": np.zeros((n, 17, 3), np.float32), "seen": np.zeros((n, len(cams), 17), bool)}
    for cid in cams:
        out[f"rgb_{cid}"] = np.zeros((n, 480, 640, 3), np.uint8)
        out[f"dep_{cid}"] = np.zeros((n, 480, 640), np.uint16)
    for i in range(n):
        j = person_joints(i / FPS + 4.3 * variant, scenario)
        out["gt"][i] = j
        v, t, ti, _ = scene_mesh(j, scenario)
        for ci, (cid, (mod, intr, ext)) in enumerate(cams.items()):
            rgb, zb = render(v, t, ti, ext, intr, tex)
            uv, z = ext.project_world(j, intr)
            for k in range(17):
                x, y = int(round(uv[k, 0])), int(round(uv[k, 1]))
                if z[k] > 0.3 and 0 <= x < 640 and 0 <= y < 480:
                    out["seen"][i, ci, k] = zb[y, x] > z[k] - 0.13
            out[f"rgb_{cid}"][i] = np.clip(rgb + rng.normal(0, 4.0, rgb.shape), 0, 255)
            if mod == CameraModality.RGBD:
                d = zb + rng.normal(0, 1.0, zb.shape) * 0.0016 * zb * zb  # PS1080-like noise growing with z^2
                q = 0.0028 * zb * zb
                d = np.round(d / np.maximum(q, 1e-4)) * q
                gx = np.abs(np.diff(zb, axis=1, prepend=zb[:, :1])) > 0.10  # IR shadow at depth edges
                d[gx | np.roll(gx, -1, 1) | np.roll(gx, 1, 1) | (zb < 0.5) | (zb > 4.5) | (rng.random(zb.shape) < 0.01)] = 0.0
                out[f"dep_{cid}"][i] = np.round(d * 1000.0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out


def run(scenario: str, mode: str, n: int, cache_dir: Path, warmup: int = 40, attrs: dict[str, float] | None = None, variant: int = 0, lag: int = 0) -> dict[str, object]:
    seq, cams = build_sequence(scenario, n, cache_dir, variant), make_cameras(scenario)
    nodes = [CallbackCameraNode(cam_id=c, modality=m, intrinsics=i, extrinsics=e) for c, (m, i, e) in cams.items()]
    tr = MultikonnectTracker(MultikonnectRig(nodes), auto_recalibrate=False, async_seg=False, use_splat_skeleton=(mode == "splat"))
    for k, val in (attrs or {}).items():
        assert hasattr(tr, k), k
        setattr(tr, k, val)
    est, states, ms, used = np.full((n, 17, 3), np.nan), [], [], 0
    try:
        for i in range(n):
            ts = 100.0 + i / FPS
            obs = {}
            for cid, (mod, intr, ext) in cams.items():
                k = max(0, i - lag) if cid == "webcam0" else i
                d = seq[f"dep_{cid}"][k].astype(np.float32) * 0.001 if mod == CameraModality.RGBD else None
                obs[cid] = CameraObservation(
                    cam_id=cid, modality=mod, timestamp=ts - (i - k) / FPS, intrinsics=intr, extrinsics=ext, rgb_bgr=seq[f"rgb_{cid}"][k], depth_m=d,
                    depth_intrinsics=intr if d is not None else None, flip_depth_x=False, fps=FPS, seq=k, depth_is_kinect_ir=False,
                )
            t0 = time.perf_counter()
            sk = tr.step(MultiViewFrame(timestamp=ts, observations=obs, max_skew_ms=0.0))
            ms.append((time.perf_counter() - t0) * 1e3)
            if sk.active:
                est[i] = sk.joints_3d[:17]
            states.append(list(sk.states[:17]))
            dg = getattr(tr, "last_splat_diagnostics", None)
            used += int(bool(dg is not None and dg.active))
    finally:
        tr.close()
    gt, seen = seq["gt"].astype(float), seq["seen"].sum(1)
    e = np.linalg.norm(est - gt, axis=2) * 1000.0
    body = np.zeros_like(seen, bool)
    body[warmup:, 5:] = True
    ok = np.isfinite(e)
    d2 = np.diff(est - gt, 2, axis=0) * 1000.0
    jit = np.sqrt(np.nanmean((d2[warmup:, 5:] ** 2).sum(-1)))
    eL = np.linalg.norm(est[:, _LR] - gt, axis=2) * 1000.0
    swap = [np.nanmean((eL[warmup:, [a, a + 1]].sum(1) + 60 < e[warmup:, [a, a + 1]].sum(1))) for a in (5, 7, 9, 11, 13, 15)]
    st = np.array(states)

    def m(mask: np.ndarray) -> dict[str, float]:
        x = e[mask & ok]
        return {"mean": round(float(x.mean()), 1), "p95": round(float(np.percentile(x, 95)), 1), "n": int(x.size)} if x.size else {"n": 0}

    r = {
        "all": m(body), "seen2+": m(body & (seen >= 2)), "seen1": m(body & (seen == 1)), "seen0": m(body & (seen == 0)),
        "jitter_mm": round(float(jit), 2), "swap_pct": round(100 * float(np.mean(swap)), 2),
        "lost_pct": round(100 * float((~ok[warmup:]).mean()), 1),
        "seen0_called_visible_pct": round(100 * float((st[body & (seen == 0)] == "VISIBLE").mean()), 1) if (body & (seen == 0)).any() else None,
        "splat_frames_pct": round(100 * used / n), "ms_median": round(float(np.median(ms[warmup:])), 1),
    }
    np.savez(cache_dir / f"mkbench_result_{scenario}_{mode}.npz", est=est, gt=gt, seen=seen, states=st)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    ap.add_argument("--mode", nargs="+", default=["splat", "views"], choices=("splat", "views"))
    ap.add_argument("--frames", type=int, default=210)
    ap.add_argument("--variant", nargs="+", type=int, default=[0], help="different stretches of the motion, reported separately")
    ap.add_argument("--webcam-lag", type=int, default=0, metavar="FRAMES", help="delay the webcam by this many frames")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "kononect_bench")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="override numeric tracker attributes")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    attrs = {k: float(v) for k, v in (x.split("=", 1) for x in a.set)}
    res: dict[str, object] = {}
    for sc in a.scenario:
        for md in a.mode:
            for var in a.variant:
                r = run(sc, md, a.frames, a.cache, attrs=attrs, variant=var, lag=a.webcam_lag)
                key = f"{sc}/{md}" + (f"/{var}" if var else "")
                res[key] = r
                print(f"{key}: " + "  ".join(f"{k}={v if not isinstance(v, dict) else '/'.join(str(x) for x in v.values())}" for k, v in r.items()), flush=True)
    if a.json is not None:
        a.json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
