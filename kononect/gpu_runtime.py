"""Kononect Multi-Vendor GPU Runtime & Roofline Micro-Benchmark (`kononect.gpu_runtime`)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root modules remain importable whether launched via installed package or repo checkout
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gpu_autotune import (  # noqa: E402
    AcceleratedORTSession,
    AdapterInfo,
    GpuProfile,
    build_ort_providers,
    create_optimized_ort_session,
    detect_gpu_profile,
    enumerate_dxgi_adapters,
)


def benchmark_gpu(
    backbone: str = "vitpose-plus-small",
    gpu: str = "auto",
    iters: int = 80,
    warmup: int = 15,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a clean synthetic roofline benchmark on the auto-detected GPU backend."""
    prof = detect_gpu_profile(preferred_backend=gpu)
    mdir = models_dir if models_dir is not None else (_ROOT / "models")
    model_map = {
        "vitpose-plus-small": "vitpose_plus_small_fp16.onnx",
        "vitpose-plus-base": "vitpose_plus_base_dml_fp16.onnx",
    }
    mpath = mdir / model_map.get(backbone, "vitpose_plus_small_fp16.onnx")
    if not mpath.exists():
        return {
            "profile": prof,
            "error": f"Model not found at {mpath}. Run `python download_models.py --preset balanced` first.",
        }

    # Try Chrono-ROCm Native HIP Graph first if AMD ROCm is active
    times_ms: list[float] = []
    backend_used = prof.backend
    if prof.backend == "chrono_rocm":
        try:
            from kinect_chrono_gpu import ChronoViTPoseHIP

            eng = ChronoViTPoseHIP(mpath, device_id=prof.device_id)
            dummy_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            minv = np.array([[1.0, 0.0, 160.0], [0.0, 1.0, 60.0]], dtype=np.float32)
            for _ in range(warmup):
                eng.infer_peaks(dummy_rgb, minv)
            for _ in range(iters):
                t0 = time.perf_counter()
                eng.infer_peaks(dummy_rgb, minv)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            eng.close()
            backend_used = f"Chrono-ROCm HIP Graph ({prof.arch_name})"
        except Exception:
            times_ms.clear()

    if not times_ms:
        sess, prov_name = create_optimized_ort_session(mpath, profile=prof, role="pose", cache_dir=mdir / "trt_cache")
        accel = AcceleratedORTSession(sess, prov_name)
        dummy = np.zeros((1, 3, 256, 192), dtype=np.float32)
        for _ in range(warmup):
            accel.run_single(dummy)
        for _ in range(iters):
            t0 = time.perf_counter()
            accel.run_single(dummy)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        backend_used = f"{prov_name} ({prof.arch_name})"

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p50_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    return {
        "profile": prof,
        "backbone": backbone,
        "backend_used": backend_used,
        "mean_ms": mean_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "throughput_hz": 1000.0 / max(mean_ms, 1e-6),
        "iters": iters,
    }


__all__ = [
    "AcceleratedORTSession",
    "AdapterInfo",
    "GpuProfile",
    "benchmark_gpu",
    "build_ort_providers",
    "create_optimized_ort_session",
    "detect_gpu_profile",
    "enumerate_dxgi_adapters",
]
