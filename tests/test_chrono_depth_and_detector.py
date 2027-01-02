"""GPU depth clean-up, the Chrono person detector, and the DirectML settings for Intel graphics."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import kinect_turbo_capture as K
from gpu_autotune import dml_provider
from kononect.multikonnect.depth_registration import IDENTITY, DepthRegistration, warp_depth

ROOT = Path(__file__).resolve().parents[1]
A, B = 3.3309495161, 0.0030711016
SHAPE = (480, 640)


def _to_z(q: np.ndarray) -> np.ndarray:
    return (1.0 / (A - B * q)).astype(np.float32)


def _to_q(z: np.ndarray) -> np.ndarray:
    return (A - 1.0 / z) / B


@pytest.fixture(scope="module")
def refiner():
    try:
        from kononect.chrono_gpu_depth import ChronoDepthRefiner

        return ChronoDepthRefiner(0)
    except Exception as exc:
        pytest.skip(f"no Chrono GPU: {exc}")


@pytest.fixture(autouse=True)
def _defaults(request):
    if "refiner" in request.fixturenames:
        r = request.getfixturevalue("refiner")
        r.smooth = r.snap = True
        r.reset()
    yield


@pytest.mark.parametrize("speed", [0.0, 0.3, 1.0, 2.0])
def test_smoothing_removes_noise_without_trailing_behind(refiner, speed):
    refiner.snap = False
    rng = np.random.default_rng(1)
    err, raw = [], []
    for f in range(30):
        q = np.full(SHAPE, _to_q(np.float64(2.9 - speed * f / 30.0)))
        seen = np.rint(q + rng.normal(0, 0.58, SHAPE))
        out = _to_q(refiner.process("v", _to_z(seen), None, IDENTITY).astype(np.float64))
        if f > 15:
            err.append(out - q)
            raw.append(seen - q)
    e = np.stack(err)[:, 20:-20, 20:-20]
    assert abs(e.mean()) < 0.35                                   # 0.35 steps at 2 m is 5 mm
    assert e.std() < {0.0: 0.4, 0.3: 0.6}.get(speed, 1.0) * np.std(raw)      # measured: 0.34, 0.51, below 0.9


def test_same_picture_twice_is_not_averaged_twice(refiner):
    z = _to_z(np.full(SHAPE, 900.0))
    a = refiner.process("rep", z, None, IDENTITY)
    assert refiner.process("rep", z.copy(), None, IDENTITY) is a


def test_warp_matches_the_cpu_version(refiner):
    refiner.snap = refiner.smooth = False
    z = _to_z(np.random.default_rng(2).integers(600, 1000, SHAPE).astype(np.float64))
    w = (-4.1, 2.2, -0.0083, -0.0088)
    assert np.mean(np.abs(refiner.process("w", z, None, w) - warp_depth(z, w)) > 1e-3) < 1e-3


def _board(zb: float = 2.0, zw: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    """A red board before a blue wall, columns 200..439 in depth; the depth outline is 4 px too wide."""
    u = [((c - K.CX_IR) * zb / K.FX_IR + K.T_IR_TO_RGB[0]) * K.FX_RGB / (zb + K.T_IR_TO_RGB[2]) + K.CX_RGB for c in (200, 440)]
    rgb = np.full((*SHAPE, 3), (200, 60, 40), np.uint8)
    rgb[:, int(round(u[0])):int(round(u[1]))] = (40, 50, 200)
    z = np.full(SHAPE, zw, np.float32)
    z[:, 196:444] = zb
    return z, rgb


def test_color_corrects_the_outline(refiner):
    z, rgb = _board()
    cols = np.flatnonzero(refiner.process("b", z, rgb, IDENTITY)[240] < 2.7)
    assert abs(cols[0] - 200) <= 1 and abs(cols[-1] - 439) <= 1


def test_depth_stays_where_color_cannot_tell(refiner):
    z, rgb = _board()
    out = refiner.process("g", z, np.full_like(rgb, 90), IDENTITY)
    assert np.allclose(out, z, atol=2e-3)


def test_result_does_not_depend_on_earlier_pictures(refiner):
    z, rgb = _board()
    a = refiner.process("first", z, rgb, IDENTITY)
    refiner.process("other", z[:, ::-1].copy(), rgb[:, ::-1].copy(), IDENTITY)
    assert np.array_equal(refiner.process("second", z, rgb, IDENTITY), a)


def test_registration_without_gpu_still_warps():
    reg = DepthRegistration()
    reg.warp["k"] = (3.0, 0.0, 0.0, 0.0)
    z, rgb = _board()
    assert np.array_equal(reg.apply("k", z, rgb, 0), warp_depth(z, reg.warp["k"]))


def test_intel_graphics_run_without_metacommands():
    adapters = [SimpleNamespace(index=0, vendor="nvidia"), SimpleNamespace(index=1, vendor="intel")]
    nv, intel = dml_provider(0, adapters), dml_provider(1, adapters)
    assert "disable_metacommands" not in nv[1]
    assert str(intel[1]["disable_metacommands"]).lower() == "true"


def test_detector_matches_onnxruntime():
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    path = next(iter(sorted((ROOT / "models").rglob("yolo11n-seg*.onnx"))), None)
    if path is None:
        pytest.skip("no detector model")
    try:
        from kononect.chrono_gpu_detector import ChronoYoloSession

        det = ChronoYoloSession(path)
    except Exception as exc:
        pytest.skip(f"no Chrono GPU: {exc}")
    cpu = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    io = cpu.get_inputs()[0]
    bgr = np.random.default_rng(0).integers(0, 255, (det.H, det.W, 3), np.uint8)
    x = (bgr[:, :, ::-1].transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
    want = cpu.run(None, {io.name: x})
    for got in (det.run(None, {io.name: x}), det.run_bgr(bgr)):
        for g, w in zip(got, want):
            assert g.shape == w.shape and np.abs(g - w).max() < 0.02 * max(1.0, float(np.abs(w).max()))
