"""Kononect Multi-Vendor GPU & iGPU Runtime + Roofline Micro-Benchmark (`kononect.gpu_runtime`)."""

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
    GpuArchTuning,
    GpuInitializationError,
    GpuProfile,
    build_ort_providers,
    create_optimized_ort_session,
    detect_gpu_profile,
    enumerate_dxgi_adapters,
    get_last_ort_gpu_fallback_reason,
    get_physical_cpu_count,
    query_arch_tuning,
)


def _resolve_ort_dummy_feed(sess: Any, batch_size: int = 1) -> dict[str, np.ndarray]:
    """Build exact-dtype, exact-shape dummy feed dict for any ONNX model (FP16/FP32/INT64, static or dynamic batch)."""
    feed: dict[str, np.ndarray] = {}
    for idx, inp in enumerate(sess.get_inputs()):
        t = str(inp.type).lower()
        if "float16" in t:
            dt: Any = np.float16
        elif "int64" in t:
            dt = np.int64
        elif "int32" in t:
            dt = np.int32
        else:
            dt = np.float32
        shape: list[int] = []
        for dim_i, d in enumerate(inp.shape):
            if isinstance(d, int) and d > 0:
                shape.append(d)
            elif dim_i == 0:
                shape.append(max(1, int(batch_size)))
            else:
                shape.append(1)
        if not shape:
            shape = [1]
        arr = np.zeros(tuple(shape), dtype=dt)
        if idx > 0 and dt in (np.int64, np.int32):
            arr.fill(0)
        feed[inp.name] = arr
    return feed


def benchmark_gpu(
    backbone: str = "vitpose-plus-small",
    gpu: str = "auto",
    iters: int = 80,
    warmup: int = 15,
    models_dir: Path | None = None,
    batch_size: int = 1,
    device_id: int = 0,
) -> dict[str, Any]:
    """Run a clean synthetic roofline benchmark on the auto-detected GPU/iGPU backend."""
    prof = detect_gpu_profile(preferred_backend=gpu, device_id=device_id)
    mdir = models_dir if models_dir is not None else (_ROOT / "models")
    B = max(1, int(batch_size))

    model_map = {
        "vitpose-plus-small": "vitpose_plus_small_fp16.onnx",
        "vitpose-plus-base": "vitpose_plus_base_dml_fp16.onnx",
        "st-occnet": "kinect_st_occnet_v8.onnx",
        "st-occnet-v7": "kinect_st_occnet_v7.onnx",
        "st-occnet-v8": "kinect_st_occnet_v8.onnx",
    }
    mpath = mdir / model_map.get(backbone, "vitpose_plus_small_fp16.onnx")
    if backbone == "st-occnet" and not mpath.exists():
        for cand in ("kinect_st_occnet_v7.onnx", "kinect_st_occnet_v6.onnx", "kinect_st_occnet_v5.onnx"):
            cp = mdir / cand
            if cp.exists():
                mpath = cp
                break
    if not mpath.exists():
        return {
            "profile": prof,
            "error": f"Model not found at {mpath}. Run `python download_models.py --preset balanced` first.",
        }

    is_st = "st_occnet" in mpath.name.lower()
    times_ms: list[float] = []
    backend_used = prof.backend

    # Try Chrono-ROCm or Chrono-CUDA Native Graph Engine when active
    if prof.backend in ("chrono_rocm", "chrono_cuda"):
        try:
            c_backend = "cuda" if prof.backend == "chrono_cuda" else "rocm"
            tag = "Chrono-CUDA" if c_backend == "cuda" else "Chrono-ROCm"
            if is_st:
                from kinect_chrono_gpu import ChronoSTOccNetV5HIP

                eng_st = ChronoSTOccNetV5HIP(mpath, device_id=prof.device_id, backend=c_backend)
                try:
                    dummy_feat = np.zeros((1, 48, 20, eng_st.in_dim), dtype=np.float32)
                    for _ in range(warmup):
                        eng_st.infer(dummy_feat)
                    for _ in range(iters):
                        t0 = time.perf_counter()
                        eng_st.infer(dummy_feat)
                        times_ms.append((time.perf_counter() - t0) * 1000.0)
                finally:
                    eng_st.close()
                backend_used = f"{tag} ST-Graph ({prof.arch_name})"
            else:
                from kinect_chrono_gpu import ChronoViTPoseHIP

                eng = ChronoViTPoseHIP(mpath, device_id=prof.device_id, backend=c_backend)
                try:
                    if B == 1:
                        dummy_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                        minv = np.array([[1.0, 0.0, 160.0], [0.0, 1.0, 60.0]], dtype=np.float32)
                        for _ in range(warmup):
                            eng.infer_peaks(dummy_rgb, minv)
                        for _ in range(iters):
                            t0 = time.perf_counter()
                            eng.infer_peaks(dummy_rgb, minv)
                            times_ms.append((time.perf_counter() - t0) * 1000.0)
                    else:
                        rgbs = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(B)]
                        minvs = [np.array([[1.0, 0.0, 160.0], [0.0, 1.0, 60.0]], dtype=np.float32) for _ in range(B)]
                        for _ in range(warmup):
                            eng.infer_peaks_batch(rgbs, minvs)
                        for _ in range(iters):
                            t0 = time.perf_counter()
                            eng.infer_peaks_batch(rgbs, minvs)
                            times_ms.append((time.perf_counter() - t0) * 1000.0)
                finally:
                    eng.close()
                backend_used = f"{tag} Graph ({prof.arch_name})"
        except Exception:
            times_ms.clear()

    if not times_ms:
        sess, prov_name = create_optimized_ort_session(
            mpath,
            profile=prof,
            role="pose",
            device_id_override=prof.device_id,
            cache_dir=mdir / "trt_cache",
        )
        accel = AcceleratedORTSession(sess, prov_name, device_id=prof.device_id)
        feed = _resolve_ort_dummy_feed(sess, batch_size=B)
        for _ in range(warmup):
            accel.run(feed)
        for _ in range(iters):
            t0 = time.perf_counter()
            accel.run(feed)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        backend_used = f"{prov_name} ({prof.arch_name})"

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p50_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    return {
        "profile": prof,
        "backbone": backbone,
        "batch_size": B,
        "backend_used": backend_used,
        "mean_ms": mean_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "throughput_hz": 1000.0 / max(mean_ms, 1e-6),
        "views_per_sec": (float(B) * 1000.0) / max(mean_ms, 1e-6),
        "iters": iters,
    }


__all__ = [
    "AcceleratedORTSession",
    "AdapterInfo",
    "GpuArchTuning",
    "GpuInitializationError",
    "GpuProfile",
    "benchmark_gpu",
    "build_ort_providers",
    "create_optimized_ort_session",
    "detect_gpu_profile",
    "enumerate_dxgi_adapters",
    "get_last_ort_gpu_fallback_reason",
    "get_physical_cpu_count",
    "query_arch_tuning",
]
