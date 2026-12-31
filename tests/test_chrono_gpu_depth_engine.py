"""Regression tests for ChronoGpuHoleFreeDepthEngine and Kononect Studio black-surface depth integration."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_studio_lightweight_purity_preserved_with_depth_engine() -> None:
    """Importing kononect.studio MUST NOT pull in torch, onnxruntime, or Chrono GPU runtimes at import time."""
    code = (
        "import sys; import kononect.studio as st; "
        "from kinect_turbo_capture import IR_EXPOSURE_PRESETS, RANGE_PRESETS; "
        "assert any(c == 'chrono_gpu' for _, c in st.STUDIO_DEPTH_ENGINES); "
        "assert any(c == 'raw_silicon' for _, c in st.STUDIO_DEPTH_ENGINES); "
        "assert st.STUDIO_IR_EXPOSURE_MODES[0][1] == 'max_signal'; "
        "assert all(c in IR_EXPOSURE_PRESETS for _, c in st.STUDIO_IR_EXPOSURE_MODES); "
        "assert RANGE_PRESETS['near']['exp'] == 0x03E8; "
        "bad = [m for m in ('torch', 'onnxruntime', 'kononect.chrono_gpu_depth_engine', 'kononect.chrono_gpu_pose') if m in sys.modules]; "
        "assert not bad, f'Impure eager imports: {bad}'; "
        "print('STUDIO_LIGHTWEIGHT_PURITY_OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert "STUDIO_LIGHTWEIGHT_PURITY_OK" in res.stdout


def test_studio_depth_engine_adapter_fail_loud_and_raw_passthrough(monkeypatch) -> None:
    """Adapter must pass raw depth through in raw_silicon mode and report loud CPU ONLY error if GPU init throws."""
    import kononect.studio as st

    raw_d = np.full((480, 640), 2.0, dtype=np.float32)
    raw_d[100:200, 100:200] = 0.0
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)

    ad = st._StudioDepthEngineAdapter()
    # raw_silicon mode returns input untouched without starting GPU init
    out_raw = ad.complete_cached(1, "primary", raw_d, rgb, mode="raw_silicon")
    assert out_raw is raw_d
    assert not ad._init_started

    # Simulate GPU init failure -> must NOT fail silently!
    import builtins
    real_import = builtins.__import__

    def _boom(name, *args, **kwargs):
        if name == "kononect.chrono_gpu_depth_engine":
            raise RuntimeError("Mock no HIP/CUDA device")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _boom)
    ad._init_started = True
    ad._init_bg()
    assert not ad.is_ready
    assert "CPU ONLY" in ad.status_line
    assert "Mock no HIP/CUDA device" in ad.status_line
    ad.close()


def test_chrono_gpu_hole_free_depth_engine_black_surface_and_0lux() -> None:
    """Live HIP/CUDA GPU verification: 0.000% black-surface holes, <15mm valid anchor error, 0-lux safety."""
    try:
        from kononect.chrono_gpu_depth_engine import ChronoGpuHoleFreeDepthEngine
        eng = ChronoGpuHoleFreeDepthEngine(width=640, height=480, iters=20, device_id=0)
    except Exception as exc:
        pytest.skip(f"No live Chrono HIP/CUDA GPU available: {exc}")

    try:
        # Synthetic room: 3.0m light-gray wall + 1.8m matte-black cabinet with giant 80x90 IR absorption hole
        # (only its top/bottom border has valid 1.8m depth speckles, interior is 0.0m!)
        H, W = 480, 640
        dep = np.full((H, W), 3.0, dtype=np.float32)
        rgb = np.full((H, W, 3), 185, dtype=np.uint8)
        # Black cabinet occupies rows 160..300, cols 220..360 at z=1.80m
        rgb[160:300, 220:360] = (22, 22, 24)
        dep[160:300, 220:360] = 1.80
        # Carve an 80x100 black-material IR absorption void inside the cabinet
        dep[178:282, 232:348] = 0.0
        # Add 11-bit quantization noise (+/-10mm) on valid pixels
        rng = np.random.default_rng(42)
        v_mask = dep > 0.3
        dep_noisy = dep.copy()
        dep_noisy[v_mask] += rng.uniform(-0.010, 0.010, size=int(v_mask.sum())).astype(np.float32)

        # 1) Lit black-surface reconstruction (aligned RGB)
        out = eng.complete(dep_noisy, rgb, rgb_already_aligned=True, temporal=False)
        assert out.shape == (H, W) and out.dtype == np.float32
        assert float(np.mean(out < 0.30)) == 0.0, "All black-material holes must be 100% filled!"
        # Interior of black cabinet void should reconstruct cleanly near 1.80m (NOT pulled to 3.0m wall!)
        void_med = float(np.median(out[190:270, 245:335]))
        assert abs(void_med - 1.80) < 0.06, f"Black cabinet void drifted to {void_med:.3f}m (expected ~1.80m)"
        # Valid wall interior must stay locked within PS1080 physical envelope (<15mm median error)
        wall_err = float(np.median(np.abs(out[40:120, 40:160] - 3.0)) * 1000.0)
        assert wall_err < 12.0, f"Wall valid-pixel error too high: {wall_err:.2f}mm"

        # 2) 0-Lux total darkness (rgb=zeros AND rgb=None) must produce 0% holes and zero NaN/Inf
        eng.reset()
        out_dark = eng.complete(dep_noisy, np.zeros_like(rgb), rgb_already_aligned=True, temporal=False)
        assert np.all(np.isfinite(out_dark)) and float(np.mean(out_dark < 0.30)) == 0.0

        eng.reset()
        out_none = eng.complete(dep_noisy, None, temporal=False)
        assert np.all(np.isfinite(out_none)) and float(np.mean(out_none < 0.30)) == 0.0

        # 3) Temporal stability check on 2 consecutive frames
        eng.reset()
        f1 = eng.complete(dep_noisy, rgb, rgb_already_aligned=True, temporal=True)
        f2 = eng.complete(dep_noisy, rgb, rgb_already_aligned=True, temporal=True)
        assert float(np.max(np.abs(f2 - f1))) < 0.02
    finally:
        eng.close()
