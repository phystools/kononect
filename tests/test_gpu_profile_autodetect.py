"""Unit tests for `gpu_autotune` WDDM DirectML per-adapter safety & multi-tracker re-init (`BUG-WDDM-DML1-REINIT`)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gpu_autotune as ga


def test_wddm_dml1_active_allows_rocm_device0_reinit(monkeypatch: pytest.MonkeyPatch) -> None:
    """DirectML active ONLY on secondary iGPU (`device_id=1`) must NOT block ROCm HIP on `device_id=0`."""
    monkeypatch.setattr(ga.sys, "platform", "win32")
    monkeypatch.setattr(ga, "_DML_ACTIVE_DEVICE_IDS", set())

    # Simulate `chrono_engine.check_wddm_directml_safety` reporting DirectML.dll loaded in-process
    fake_rep = types.SimpleNamespace(
        platform="win32",
        directml_loaded=True,
        safe_for_rocm_dgpu=False,
        recommendation="DirectML.dll loaded",
    )
    fake_ce = types.SimpleNamespace(check_wddm_directml_safety=lambda device_id=0: fake_rep)
    monkeypatch.setattr(ga, "_get_chrono_engine", lambda: fake_ce)
    monkeypatch.setattr(ga, "_is_chrono_hip_active_on", lambda dev: False)

    # Case 1: External unknown DirectML.dll load (no registered adapters) -> conservative block on dev 0
    s_unknown = ga.check_wddm_directml_safety(device_id=0)
    assert s_unknown["directml_loaded"] is True
    assert s_unknown["safe_for_rocm_dgpu"] is False

    # Case 2: DirectML registered ONLY on secondary iGPU (`device_id=1`) -> SAFE for ROCm HIP on dev 0!
    ga.register_active_dml_device(1)
    s_dml1 = ga.check_wddm_directml_safety(device_id=0)
    assert s_dml1["active_dml_devices"] == [1]
    assert s_dml1["safe_for_rocm_dgpu"] is True

    # Case 3: DirectML actually registered on `device_id=0` -> BLOCK ROCm HIP on dev 0!
    ga.register_active_dml_device(0)
    s_dml0 = ga.check_wddm_directml_safety(device_id=0)
    assert s_dml0["safe_for_rocm_dgpu"] is False

    # Case 4: `_HipRuntime._instances` ALREADY holds `device_id=0` -> MUST stay on ROCm HIP (never fall back to DML[0]!)
    monkeypatch.setattr(ga, "_is_chrono_hip_active_on", lambda dev: int(dev) == 0)
    s_hip_active = ga.check_wddm_directml_safety(device_id=0)
    assert s_hip_active["hip_active_on_device"] is True
    assert s_hip_active["safe_for_rocm_dgpu"] is True
    assert s_hip_active["safe_for_directml_dgpu"] is False


def test_build_ort_providers_blocks_dml0_when_hip0_active(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never emit `DmlExecutionProvider(device_id=0)` when Chrono-HIP already holds `device_id=0`."""
    monkeypatch.setattr(ga.sys, "platform", "win32")
    monkeypatch.delenv("CHRONO_ALLOW_MIXED_DML", raising=False)
    monkeypatch.setattr(ga, "_is_chrono_hip_active_on", lambda dev: int(dev) == 0)

    prof = ga.GpuProfile(
        vendor="amd",
        backend="directml",
        device_name="AMD Radeon RX 6800S",
        arch_name="gfx1032",
        device_id=0,
        secondary_igpu_id=1,
        secondary_igpu_name="AMD Radeon(TM) Graphics",
        num_multiprocessors=32,
        wave_size=32,
        clock_mhz=2000,
        total_vram_bytes=8 * 1024**3,
        unified_memory=False,
        has_fp16_tc=True,
        has_bf16_tc=False,
        has_fp8_tc=False,
        has_graph_capture=False,
        recommended_quality="balanced",
        recommended_pose_provider="DmlExecutionProvider",
        recommended_seg_provider="DmlExecutionProvider",
        recommended_sync_mode="yield",
        available_ort_providers=("DmlExecutionProvider", "CPUExecutionProvider"),
        adapters=(
            ga.AdapterInfo(0, "amd", 0x1002, 0x73EF, "AMD Radeon RX 6800S", 8 * 1024**3, 8 * 1024**3, False, False),
            ga.AdapterInfo(1, "amd", 0x1002, 0x1681, "AMD Radeon(TM) Graphics", 512 * 1024**2, 8 * 1024**3, True, False),
        ),
    )

    # Pose on device 0 must NOT bind DML[0] while HIP[0] is active!
    provs_pose = ga.build_ort_providers(prof, role="pose", device_id_override=0)
    assert provs_pose == ["CPUExecutionProvider"]

    # Seg on secondary iGPU (`device_id=1`) remains allowed!
    provs_seg = ga.build_ort_providers(prof, role="seg")
    assert provs_seg[0] == ("DmlExecutionProvider", {"device_id": 1})


def test_is_chrono_hip_active_on_zero_eager_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_is_chrono_hip_active_on` reads `sys.modules` only and never imports `kinect_chrono_gpu`."""
    monkeypatch.delitem(sys.modules, "kinect_chrono_gpu", raising=False)
    monkeypatch.delitem(sys.modules, "kononect.chrono_gpu_pose", raising=False)      # earlier tests may hold a context on the same GPU
    assert ga._is_chrono_hip_active_on(0) is False
    assert "kinect_chrono_gpu" not in sys.modules

    fake_hip_cls = types.SimpleNamespace(_instances={0: object()})
    fake_mod = types.SimpleNamespace(_HipRuntime=fake_hip_cls)
    monkeypatch.setitem(sys.modules, "kinect_chrono_gpu", fake_mod)
    assert ga._is_chrono_hip_active_on(0) is True
    assert ga._is_chrono_hip_active_on(1) is False
