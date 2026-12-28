"""Regression tests for fail-loud GPU init, explicit CPU ONLY warnings, Studio async ND, and mandatory Chrono deps."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _mock_gpu_profile(ga, *, backend: str = "directml", vendor: str = "nvidia", gpu_init_errors: tuple[str, ...] = ()):
    return ga.GpuProfile(
        vendor=vendor,
        backend=backend,
        device_name="Mock RTX 3060 Ti" if vendor == "nvidia" else "CPU",
        arch_name="sm_86" if vendor == "nvidia" else "x86_64-AVX2",
        device_id=0,
        secondary_igpu_id=None,
        secondary_igpu_name="",
        num_multiprocessors=38,
        wave_size=32,
        clock_mhz=1710,
        total_vram_bytes=8 << 30,
        unified_memory=False,
        has_fp16_tc=True,
        has_bf16_tc=True,
        has_fp8_tc=False,
        has_graph_capture=False,
        recommended_quality="balanced",
        recommended_pose_provider="DmlExecutionProvider" if backend != "cpu" else "CPUExecutionProvider",
        recommended_seg_provider="CPUExecutionProvider",
        recommended_sync_mode="fast",
        available_ort_providers=("DmlExecutionProvider", "CPUExecutionProvider") if backend != "cpu" else ("CPUExecutionProvider",),
        adapters=(
            ga.AdapterInfo(0, "nvidia", 0x10DE, 0x2486, "NVIDIA GeForce RTX 3060 Ti", 8 << 30, 8 << 30, False, False),
        ) if vendor != "cpu" else (),
        gpu_init_errors=gpu_init_errors,
    )


def test_create_optimized_ort_session_fails_loud_on_silent_cpu_downgrade(monkeypatch, capsys) -> None:
    """When ORT silently drops DmlExecutionProvider to CPUExecutionProvider, require_gpu=True MUST raise GpuInitializationError."""
    import gpu_autotune as ga

    class _FakeSO:
        def add_session_config_entry(self, k: str, v: str) -> None:
            pass

        def add_free_dimension_override_by_name(self, name: str, val: int) -> None:
            pass

    class _SilentCpuSess:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    fake_ort = MagicMock()
    fake_ort.SessionOptions = _FakeSO
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_ALL = 99
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED = 2
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_BASIC = 1
    fake_ort.ExecutionMode.ORT_SEQUENTIAL = 0
    fake_ort.InferenceSession = lambda *a, **kw: _SilentCpuSess()

    monkeypatch.setattr(ga, "ort", fake_ort)
    monkeypatch.setattr(ga, "_is_chrono_hip_active_on", lambda _d: False)
    monkeypatch.setattr(ga, "_is_chrono_cuda_active_on", lambda _d: False)
    monkeypatch.setattr(ga, "_get_cached_dml_session", lambda *a, **kw: None)

    prof = _mock_gpu_profile(ga, backend="directml")

    # 1) require_gpu=True MUST throw GpuInitializationError and print a loud stderr error!
    with pytest.raises(ga.GpuInitializationError) as exc_info:
        ga.create_optimized_ort_session("vitpose_plus_small_fp16.onnx", profile=prof, role="pose", require_gpu=True)
    assert "CPU ONLY" in str(exc_info.value) or "CPU" in str(exc_info.value)
    err_txt = capsys.readouterr().err
    assert "CPU FALLBACK" in err_txt

    # 2) Even with require_gpu=False, fallback MUST NOT be silent: stderr warning + thread-local reason recorded!
    sess, active = ga.create_optimized_ort_session("vitpose_plus_small_fp16.onnx", profile=prof, role="pose", require_gpu=False)
    assert active == "CPUExecutionProvider"
    assert "silently dropped" in ga.get_last_ort_gpu_fallback_reason()
    assert "CPU FALLBACK" in capsys.readouterr().err


def test_create_optimized_ort_session_fails_loud_when_all_gpu_attempts_throw(monkeypatch, capsys) -> None:
    """When every GPU ORT provider constructor raises an exception, require_gpu=True MUST raise GpuInitializationError."""
    import gpu_autotune as ga

    class _FakeSO:
        def add_session_config_entry(self, k: str, v: str) -> None:
            pass

        def add_free_dimension_override_by_name(self, name: str, val: int) -> None:
            pass

    def _boom(*a, **kw):
        raise RuntimeError("D3D12 device removed (0x887A0005)")

    fake_ort = MagicMock()
    fake_ort.SessionOptions = _FakeSO
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_ALL = 99
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED = 2
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_BASIC = 1
    fake_ort.ExecutionMode.ORT_SEQUENTIAL = 0
    fake_ort.InferenceSession = _boom

    monkeypatch.setattr(ga, "ort", fake_ort)
    monkeypatch.setattr(ga, "_is_chrono_hip_active_on", lambda _d: False)
    monkeypatch.setattr(ga, "_is_chrono_cuda_active_on", lambda _d: False)
    monkeypatch.setattr(ga, "_get_cached_dml_session", lambda *a, **kw: None)

    prof = _mock_gpu_profile(ga, backend="directml")
    with pytest.raises(ga.GpuInitializationError) as exc_info:
        ga.create_optimized_ort_session("vitpose_plus_small_fp16.onnx", profile=prof, role="pose", require_gpu=True)
    assert "0x887A0005" in str(exc_info.value)
    assert "refusing silent CPU fallback" in capsys.readouterr().err


def test_detect_gpu_profile_records_reason_when_physical_gpu_ignored(monkeypatch) -> None:
    """If a physical GPU exists but only CPUExecutionProvider is available, gpu_init_errors MUST explain why."""
    import gpu_autotune as ga

    monkeypatch.setattr(ga, "enumerate_dxgi_adapters", lambda: [
        ga.AdapterInfo(0, "nvidia", 0x10DE, 0x2486, "NVIDIA GeForce RTX 3060 Ti", 8 << 30, 8 << 30, False, False),
    ])
    monkeypatch.setattr(ga, "_available_ort_providers", lambda: ("CPUExecutionProvider",))
    monkeypatch.setattr(ga, "_has_tensorrt_runtime", lambda: False)
    monkeypatch.setattr(ga, "_probe_nvidia_cuda", lambda dev=0: {
        "device_id": 0, "device_name": "NVIDIA GeForce RTX 3060 Ti", "arch_name": "sm_86",
        "cc_major": 8, "cc_minor": 6, "num_multiprocessors": 38, "clock_mhz": 1710,
        "l2_cache_bytes": 4 << 20, "total_vram_bytes": 8 << 30, "unified_memory": False,
        "has_fp16_tc": True, "has_bf16_tc": True, "has_fp8_tc": False, "chrono_cuda_available": False,
    })
    monkeypatch.setattr(ga, "_probe_amd_hip", lambda *a, **kw: None)

    prof = ga.detect_gpu_profile("auto")
    assert prof.backend == "cpu"
    assert len(prof.gpu_init_errors) >= 1
    assert "RTX 3060 Ti" in prof.gpu_init_errors[0]


def test_studio_worker_emits_structured_gpu_error_and_logs(tmp_path, monkeypatch) -> None:
    """Studio skeleton worker MUST emit structured GPU Init Failed / CPU ONLY JSON and log it when GPU fails."""
    import kononect.studio as st
    import kononect.tracker as trk
    from gpu_autotune import GpuInitializationError

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(st, "_get_studio_log_path", lambda: tmp_path / "Kononect" / "logs" / "studio_worker.log")
    (tmp_path / "Kononect" / "logs").mkdir(parents=True, exist_ok=True)

    class _FailingTracker:
        def __init__(self, **kwargs):
            assert kwargs.get("allow_cpu_fallback") is False
            assert kwargs.get("async_neural_depth") is True
            raise GpuInitializationError("Simulated RTX 3060 Ti driver fault", component="pose")

    monkeypatch.setattr(trk, "BodyTracker", _FailingTracker)

    class _FakeOut:
        def __init__(self) -> None:
            self.buffer = io.BytesIO()

        def write(self, s: str) -> int:
            return len(s)

        def flush(self) -> None:
            pass

    fake_out = _FakeOut()
    fake_err = io.StringIO()
    monkeypatch.setattr(sys, "stdout", fake_out)
    monkeypatch.setattr(sys, "stderr", fake_err)

    # Skip slow precompile in unit test
    import kononect.precompile as pc
    monkeypatch.setattr(pc, "precompile_runtime", lambda **kw: 0.0)

    rc = st._run_skeleton_worker_stdio()
    assert rc == 3
    payload = json.loads(fake_out.buffer.getvalue().decode("utf-8").strip().splitlines()[-1])
    assert payload["ready"] is False
    assert payload["cpu_only"] is True
    assert "CPU ONLY" in payload["backend"]
    assert "Simulated RTX 3060 Ti driver fault" in payload["gpu_error"]

    log_txt = (tmp_path / "Kononect" / "logs" / "studio_worker.log").read_text(encoding="utf-8")
    assert "GPU INITIALIZATION FAILED" in log_txt
    assert "Simulated RTX 3060 Ti driver fault" in log_txt


def test_body_tracker_active_backend_display_never_masks_cpu_fallback() -> None:
    """BodyTracker.active_backend_display must report actual CPU ONLY / [CPU FALLBACK] rather than stale gpu_profile."""
    from kononect.tracker import BodyTracker

    bt = object.__new__(BodyTracker)
    bt.gpu_profile = MagicMock(backend="chrono_cuda")
    bt.pose_engine = MagicMock(is_cpu_only=False, cpu_fallback_active=False, _pose_active_provider="ChronoCUDA(sm_86)")
    bt.tracker = MagicMock()
    bt.tracker.get_cpu_fallback_warnings = lambda: ["v20=CPUExecutionProvider (missing ChronoBLAS)", "foot6dof=CPUExecutionProvider (missing ChronoBLAS)"]

    assert bt.active_backend_display == "chrono_cuda [CPU FALLBACK: v20,foot6dof]"
    assert len(bt.get_cpu_fallback_warnings()) == 2

    # When primary pose itself falls back to CPU -> explicit CPU ONLY (GPU FALLBACK)!
    bt.pose_engine = MagicMock(is_cpu_only=True, cpu_fallback_active=True, cpu_fallback_reason="DML failed", _pose_active_provider="CPUExecutionProvider")
    assert bt.active_backend_display == "CPU ONLY (GPU FALLBACK)"


def test_software_gpu_error_never_sets_kinect_red_led() -> None:
    """Kinect LED must NEVER turn red for software errors (only internal hardware/USB faults)."""
    from pathlib import Path

    tracker_src = Path(__file__).resolve().parents[1] / "kinect_120hz_tracker.py"
    txt = tracker_src.read_text(encoding="utf-8")
    assert "LedMode.SOLID_RED" not in txt
    assert "LedMode.FAULT_STALLED" not in txt
