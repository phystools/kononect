"""Regression tests for v4.1.1 DirectML latency fixes & persistent diagnostic telemetry logging."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_fast_cpu_depth_frontend_240_exact_metric_lock_and_hole_fill() -> None:
    """FastCpuDepthFrontend240 must keep valid measured depth exact (0.000 mm drift), fill holes, and avoid webbing."""
    from kononect.depth_completer import FastCpuDepthFrontend240

    fe = FastCpuDepthFrontend240()
    dep = np.full((480, 640), 2.50, dtype=np.float32)
    # Person silhouette closer at 1.40 m
    dep[120:360, 220:420] = 1.40
    # Interior small hole inside person torso (should fill to ~1.40 m)
    dep[230:236, 310:316] = 0.0
    # Stereo IR shadow hole along left edge between person (1.40m) and background wall (2.50m):
    # jump = 1.10 m > 0.35 m -> must snap to background side (~2.50 m), NOT web at 1.95 m!
    dep[200:260, 218:222] = 0.0
    # Isolated flying pixel spike (should be removed)
    dep[50, 50] = 0.70

    pm = np.zeros((120, 160), dtype=np.bool_)
    pm[30:90, 55:105] = True

    dm, fg = fe.run(dep, fg_prior=pm, copy_out=True)
    assert dm.shape == (240, 320) and dm.dtype == np.float32
    assert fg.shape == (240, 320) and fg.dtype == np.float32
    # Exact raw-anchored metric lock on valid measured pixels (0.000 mm distortion!)
    assert abs(float(dm[120, 160]) - 1.40) < 1e-5
    assert abs(float(dm[40, 40]) - 2.50) < 1e-5
    # Interior torso hole filled cleanly to ~1.40 m
    assert abs(float(dm[116, 156]) - 1.40) < 0.02
    # Boundary stereo-shadow hole snapped to background wall (~2.50 m), NOT webbed to foreground
    assert float(dm[115, 109]) >= 2.25
    # Foreground mask lights up person region and stays 0 on static wall
    assert float(fg[120, 160]) > 0.90
    assert float(fg[40, 40]) < 0.05


def test_gpu_autotune_dml_static_free_dim_overrides(monkeypatch) -> None:
    """create_optimized_ort_session must pin batch_size=1 / B=1 on DirectML for static D3D12 metacommand fusion."""
    import gpu_autotune as ga

    recorded_overrides: list[tuple[str, int]] = []

    class _FakeSO:
        def __init__(self) -> None:
            self.log_severity_level = 3
            self.graph_optimization_level = None
            self.execution_mode = None
            self.enable_mem_pattern = True
            self.inter_op_num_threads = 1
            self.intra_op_num_threads = 2

        def add_session_config_entry(self, k: str, v: str) -> None:
            pass

        def add_free_dimension_override_by_name(self, name: str, val: int) -> None:
            recorded_overrides.append((name, int(val)))

    class _FakeSess:
        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

    fake_ort = MagicMock()
    fake_ort.SessionOptions = _FakeSO
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_ALL = 99
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED = 2
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_BASIC = 1
    fake_ort.ExecutionMode.ORT_SEQUENTIAL = 0
    fake_ort.InferenceSession = lambda *a, **kw: _FakeSess()

    monkeypatch.setattr(ga, "ort", fake_ort)
    monkeypatch.setattr(ga, "_is_chrono_hip_active_on", lambda _d: False)
    monkeypatch.setattr(ga, "_get_cached_dml_session", lambda *a, **kw: None)
    monkeypatch.setattr(ga, "retain_dml_session", lambda *a, **kw: None)
    monkeypatch.setattr(ga, "register_active_dml_device", lambda *a, **kw: None)

    prof = ga.GpuProfile(
        vendor="nvidia",
        backend="directml",
        device_name="Mock RTX 3070",
        arch_name="sm_86",
        device_id=0,
        secondary_igpu_id=None,
        secondary_igpu_name="",
        num_multiprocessors=46,
        wave_size=32,
        clock_mhz=1725,
        total_vram_bytes=8 << 30,
        unified_memory=False,
        has_fp16_tc=True,
        has_bf16_tc=True,
        has_fp8_tc=False,
        has_graph_capture=False,
        recommended_quality="balanced",
        recommended_pose_provider="DmlExecutionProvider",
        recommended_seg_provider="CPUExecutionProvider",
        recommended_sync_mode="fast",
        available_ort_providers=("DmlExecutionProvider", "CPUExecutionProvider"),
    )
    sess, active = ga.create_optimized_ort_session("vitpose_plus_small_fp16.onnx", profile=prof, role="pose")
    assert active == "DmlExecutionProvider"
    ov_dict = dict(recorded_overrides)
    assert ov_dict.get("batch_size") == 1
    assert ov_dict.get("B") == 1


def test_probe_only_chrono_rocm_does_not_instantiate_hip_runtime(monkeypatch) -> None:
    """Side-effect-free probe_only=True must NEVER call _HipRuntime.get() or lock out DirectML."""
    import kinect_chrono_gpu as kcg

    called_get = []
    monkeypatch.setattr(kcg._HipRuntime, "get", classmethod(lambda cls, d=0: called_get.append(d)))
    # Call probe_only=True (may return True or False depending on host DLLs, but MUST NOT call _HipRuntime.get)
    _ = kcg.is_chrono_rocm_available(0, probe_only=True)
    assert called_get == [], f"probe_only=True must never instantiate _HipRuntime: {called_get}"


def test_depth_primary_and_foot6dof_respect_use_chrono_gpu_false(monkeypatch) -> None:
    """Passing use_chrono_gpu=False must never probe ChronoGpuPoseContext / ChronoBLAS."""
    from kononect.depth_pose_extractor import DepthPrimaryA2J26Runner
    from kononect.foot_6dof_engine import Foot6DoFEngine

    probed = []
    try:
        import kononect.chrono_gpu_pose as cgp
        monkeypatch.setattr(cgp, "chrono_gpu_pose_available", lambda *a, **kw: probed.append(1) or True)
    except Exception:
        pass

    r = DepthPrimaryA2J26Runner(onnx_path="__missing_v20_omnibody_v3__.onnx", use_chrono_gpu=False)
    f = Foot6DoFEngine(roi_onnx="__missing_roi_v3__.onnx", use_chrono_gpu=False)
    assert r._chrono_v20 is None
    assert f.roi_runner._chrono_engine is None
    assert probed == []


def test_tracker_diag_log_writes_and_rotates(tmp_path, monkeypatch) -> None:
    """_enable_tracker_crash_log + _log_diag must write timestamped telemetry and auto-rotate >2 MB logs."""
    import kinect_120hz_tracker as k120

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    log_dir = tmp_path / "Kononect" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "amethyst_tracker.log"
    # Seed > 2 MB file to exercise auto-rotation
    log_file.write_bytes(b"X" * (2 * 1024 * 1024 + 128))

    fh, p = k120._enable_tracker_crash_log()
    try:
        assert p == log_file
        assert (log_dir / "amethyst_tracker.log.1").is_file()
        k120._log_diag("E2E~19.4ms Pose=66.2Hz")
    finally:
        if fh is not None:
            fh.close()
        k120._DIAG_LOG_FH = None

    txt = log_file.read_text(encoding="utf-8")
    assert "Kononect 120Hz Tracker start" in txt
    assert "E2E~19.4ms Pose=66.2Hz" in txt


def test_nvidia_and_amd_default_to_chrono_kernels_never_directml(monkeypatch) -> None:
    """Both NVIDIA and AMD must default #1 to Chrono kernels and avoid DirectML unless strictly necessary."""
    import gpu_autotune as ga

    monkeypatch.setattr(ga, "enumerate_dxgi_adapters", lambda: [
        ga.AdapterInfo(0, "nvidia", 0x10DE, 0x2684, "NVIDIA GeForce RTX 4090", 24 << 30, 32 << 30, False, False),
    ])
    monkeypatch.setattr(ga, "_available_ort_providers", lambda: (
        "TensorrtExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"
    ))
    monkeypatch.setattr(ga, "_has_tensorrt_runtime", lambda: True)
    monkeypatch.setattr(ga, "_probe_nvidia_cuda", lambda dev=0: {
        "device_id": 0, "device_name": "NVIDIA GeForce RTX 4090", "arch_name": "sm_89",
        "cc_major": 8, "cc_minor": 9, "num_multiprocessors": 128, "clock_mhz": 2520,
        "l2_cache_bytes": 72 << 20, "total_vram_bytes": 24 << 30, "unified_memory": False,
        "has_fp16_tc": True, "has_bf16_tc": True, "has_fp8_tc": True, "chrono_cuda_available": True,
    })

    # 1) NVIDIA default ("auto") MUST pick Chrono-CUDA #1 even when TensorRT, CUDA, & DirectML exist!
    prof_nv = ga.detect_gpu_profile("auto")
    assert prof_nv.backend == "chrono_cuda"
    assert prof_nv.recommended_pose_provider == "ChronoCUDAGraph"

    # 2) NVIDIA single-GPU with only DirectML ORT wheel installed: still picks Chrono-CUDA #1 & keeps seg on CPU (ZERO DML!)
    monkeypatch.setattr(ga, "_available_ort_providers", lambda: ("DmlExecutionProvider", "CPUExecutionProvider"))
    monkeypatch.setattr(ga, "_has_tensorrt_runtime", lambda: False)
    prof_nv_dmlwheel = ga.detect_gpu_profile("auto")
    assert prof_nv_dmlwheel.backend == "chrono_cuda"
    assert prof_nv_dmlwheel.recommended_seg_provider == "CPUExecutionProvider"
    assert ga.build_ort_providers(prof_nv_dmlwheel, role="seg") == ["CPUExecutionProvider"]

    # 3) allow_chrono=False falls back cleanly TensorRT -> CUDA -> DirectML (strictly last resort)
    monkeypatch.setattr(ga, "_available_ort_providers", lambda: ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"))
    prof_nv_no_chrono = ga.detect_gpu_profile("auto", allow_chrono=False)
    assert prof_nv_no_chrono.backend == "cuda"

    # 4) When Chrono-CUDA is active on device 0, build_ort_providers NEVER emits DmlExecutionProvider on device 0!
    monkeypatch.setattr(ga.sys, "platform", "win32")
    monkeypatch.delenv("CHRONO_ALLOW_MIXED_DML", raising=False)
    monkeypatch.setattr(ga, "is_chrono_gpu_active_on", lambda d: int(d) == 0)
    assert ga.build_ort_providers(prof_nv_dmlwheel, role="pose", device_id_override=0) == ["CPUExecutionProvider"]

    # 5) AMD default ("auto") picks Chrono-ROCm #1, and allow_chrono=False falls back cleanly to DirectML
    monkeypatch.setattr(ga, "_probe_nvidia_cuda", lambda dev=0: None)
    monkeypatch.setattr(ga, "enumerate_dxgi_adapters", lambda: [
        ga.AdapterInfo(0, "amd", 0x1002, 0x73EF, "AMD Radeon RX 6800S", 8 << 30, 8 << 30, False, False),
    ])
    monkeypatch.setattr(ga, "_available_ort_providers", lambda: ("DmlExecutionProvider", "CPUExecutionProvider"))
    monkeypatch.setattr(ga, "_is_chrono_hip_active_on", lambda _d: False)
    monkeypatch.setattr(ga, "_probe_amd_hip", lambda dev=0, **kw: {
        "device_id": 0, "device_name": "AMD Radeon RX 6800S", "arch_name": "gfx1032",
        "num_multiprocessors": 32, "clock_mhz": 2000, "l2_cache_bytes": 4 << 20,
        "integrated": False, "wave_size": 32, "total_vram_bytes": 8 << 30,
        "has_fp16_tc": True, "has_bf16_tc": False, "has_fp8_tc": False, "chrono_hip_available": True,
    })
    prof_amd = ga.detect_gpu_profile("auto")
    assert prof_amd.backend == "chrono_rocm"
    assert prof_amd.recommended_pose_provider == "ChronoHIPGraph"
    prof_amd_no_chrono = ga.detect_gpu_profile("auto", allow_chrono=False)
    assert prof_amd_no_chrono.backend == "directml"


def test_probe_only_chrono_cuda_does_not_instantiate_cuda_runtime(monkeypatch) -> None:
    """Side-effect-free probe_only=True must NEVER call _CudaRuntime.get()."""
    import kinect_chrono_gpu as kcg

    called_get = []
    monkeypatch.setattr(kcg._CudaRuntime, "get", classmethod(lambda cls, d=0: called_get.append(d)))
    _ = kcg.is_chrono_cuda_available(0, probe_only=True)
    assert called_get == [], f"probe_only=True must never instantiate _CudaRuntime: {called_get}"
