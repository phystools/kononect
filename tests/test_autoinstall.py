"""Tests for Kononect cross-platform dependency auto-installer (`kononect/autoinstall.py`)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kononect import autoinstall as ai


def test_select_ort_matrix_across_os_and_gpus() -> None:
    # Windows NVIDIA without CUDA 12 DLLs -> installs nvidia-cuda-nvrtc-cu12 for default Chrono-CUDA, DirectML fallback wheel
    hw_win_nv_nodll = ai.HostHardwareProfile(
        os_name="windows", arch="amd64", gpu_vendor="nvidia",
        gpu_names=("NVIDIA GeForce RTX 3070",), has_cuda12_runtime=False, has_vcredist=True,
    )
    pkg, fb, _ = ai.select_ort_package(hw_win_nv_nodll, "auto")
    assert pkg.startswith("onnxruntime-directml")
    assert fb is not None and fb.startswith("onnxruntime>=")
    plan_nv = ai.plan_dependencies(hw=hw_win_nv_nodll)
    assert any("nvidia-cuda-nvrtc-cu12" in p for p in plan_nv.required_packages)
    assert any("chronologic-engine" in p and "win_amd64.whl" in p for p in plan_nv.required_packages)
    assert plan_nv.optional_packages == ()

    # Windows NVIDIA with CUDA 12 + cuDNN 9 DLLs -> onnxruntime-gpu + nvidia-cuda-nvrtc-cu12 + chronologic-engine
    hw_win_nv_cuda = ai.HostHardwareProfile(
        os_name="windows", arch="amd64", gpu_vendor="nvidia",
        gpu_names=("NVIDIA GeForce RTX 4090",), has_cuda12_runtime=True, has_vcredist=True,
    )
    pkg, fb, _ = ai.select_ort_package(hw_win_nv_cuda, "auto")
    assert pkg.startswith("onnxruntime-gpu")
    assert fb is not None and fb.startswith("onnxruntime-directml")

    # Windows AMD -> DirectML backup wheel + ChronoLogic Engine optional
    hw_win_amd = ai.HostHardwareProfile(
        os_name="windows", arch="amd64", gpu_vendor="amd",
        gpu_names=("AMD Radeon RX 6800S",), has_rocm_runtime=True, has_vcredist=True,
    )
    plan_amd = ai.plan_dependencies(hw=hw_win_amd, installed_ort_dists=("onnxruntime",))
    assert plan_amd.ort_package.startswith("onnxruntime-directml")
    assert plan_amd.conflicting_ort_packages == ("onnxruntime",)
    assert any("chronologic-engine" in p and "win_amd64.whl" in p for p in plan_amd.required_packages)
    assert not any("nvidia-cuda-nvrtc-cu12" in p for p in plan_amd.required_packages)
    assert plan_amd.optional_packages == ()
    assert any("PySide6" in p for p in plan_amd.required_packages)

    # Linux NVIDIA -> onnxruntime-gpu with CPU fallback
    hw_lin_nv = ai.HostHardwareProfile(
        os_name="linux", arch="x86_64", gpu_vendor="nvidia",
        gpu_names=("RTX 4090",), has_cuda12_runtime=True,
    )
    pkg, fb, _ = ai.select_ort_package(hw_lin_nv, "auto")
    assert pkg.startswith("onnxruntime-gpu")
    assert fb is not None and fb.startswith("onnxruntime>=")

    # macOS Apple Silicon -> onnxruntime (CoreML EP built-in)
    hw_mac = ai.HostHardwareProfile(
        os_name="darwin", arch="arm64", gpu_vendor="apple",
        gpu_names=("Apple Silicon (CoreML)",),
    )
    pkg, fb, _ = ai.select_ort_package(hw_mac, "auto")
    assert pkg.startswith("onnxruntime>=")
    assert fb is None


def test_plan_headless_and_vcredist_and_conflict_cleanup() -> None:
    hw = ai.HostHardwareProfile(
        os_name="windows", arch="amd64", gpu_vendor="nvidia",
        gpu_names=("RTX 3080",), has_cuda12_runtime=True, has_vcredist=False,
    )
    plan = ai.plan_dependencies(
        hw=hw,
        include_studio=False,
        include_dev=True,
        models_preset="balanced",
        installed_ort_dists=("onnxruntime-directml", "onnxruntime"),
    )
    assert plan.install_vcredist is True
    assert not any("PySide6" in p for p in plan.required_packages)
    assert any("pytest" in p for p in plan.required_packages)
    assert set(plan.conflicting_ort_packages) == {"onnxruntime-directml", "onnxruntime"}
    assert plan.models_preset == "balanced"


def test_ensure_dependencies_opt_out_and_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fast-path when nothing is missing: never invokes execute_install_plan
    called = []
    monkeypatch.setattr(ai, "find_missing_modules", lambda groups=(): ())
    monkeypatch.setattr(ai, "execute_install_plan", lambda *a, **k: called.append(True) or 0)
    assert ai.ensure_dependencies(("core", "ort")) is True
    assert not called

    # Opt-out via KONONECT_NO_AUTOINSTALL=1
    monkeypatch.setattr(ai, "find_missing_modules", lambda groups=(): ("cv2",))
    monkeypatch.setenv("KONONECT_NO_AUTOINSTALL", "1")
    assert ai.ensure_dependencies(("core", "ort")) is False
    assert not called

    # Auto-install triggers when missing & not opted out
    monkeypatch.delenv("KONONECT_NO_AUTOINSTALL", raising=False)
    calls = {"n": 0}

    def _fake_missing(groups=()):
        calls["n"] += 1
        return ("cv2",) if calls["n"] == 1 else ()

    monkeypatch.setattr(ai, "find_missing_modules", _fake_missing)
    assert ai.ensure_dependencies(("core", "ort")) is True
    assert len(called) == 1


def test_cli_dry_run_and_install_sh_pure_lf() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "install_deps.py"), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, res.stderr
    assert "Kononect Auto-Installer Dry-Run Plan" in res.stdout
    assert "ONNX Runtime" in res.stdout

    # Enforce pure LF (\n) on Linux/macOS shell installer (no CRLF)
    sh_bytes = (REPO_ROOT / "install.sh").read_bytes()
    assert b"\r\n" not in sh_bytes, "install.sh must use pure LF line endings!"
    assert sh_bytes.startswith(b"#!/usr/bin/env bash\n")


def test_bare_stdlib_environment_without_cv2_or_numpy() -> None:
    """Regression test: installers MUST work on a brand-new bare venv with zero 3rd-party packages!"""
    probe = (
        "import sys\n"
        "BLOCKED = {'cv2', 'numpy', 'numba', 'onnx', 'onnxruntime', 'PIL', 'usb', "
        "'libusb_package', 'scipy', 'tqdm', 'PySide6', 'qfluentwidgets'}\n"
        "class _Blocker:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ModuleNotFoundError(f'No module named {name!r}', name=name)\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import kononect\n"
        "from kononect.autoinstall import main, ensure_dependencies, plan_dependencies\n"
        "rc1 = main(['--dry-run'])\n"
        "assert rc1 == 0, f'autoinstall main failed: {rc1}'\n"
        "import runpy\n"
        "sys.argv = ['install_deps.py', '--dry-run']\n"
        "try:\n"
        "    runpy.run_path('install_deps.py', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    assert exc.code in (0, None), f'install_deps.py failed: {exc.code}'\n"
        "print('BARE_STDLIB_AUTOINSTALL_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "BARE_STDLIB_AUTOINSTALL_OK" in res.stdout


def test_kononect_all_lazy_exports_resolve() -> None:
    """Every public symbol in kononect.__all__ must resolve cleanly through PEP 562 __getattr__."""
    import kononect

    for sym in kononect.__all__:
        val = getattr(kononect, sym)
        assert val is not None, f"kononect.{sym} unexpectedly resolved to None!"
