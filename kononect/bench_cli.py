"""Chrono-Style Hardware & Multi-Vendor GPU Roofline Benchmark CLI (`kononect-bench`)."""

from __future__ import annotations

import argparse
import time

import numpy as np

from .camera import HARDWARE_PROFILES, KinectCamera, decode_bayer8z, decode_depth16z_lut
from .gpu_runtime import benchmark_gpu, detect_gpu_profile


def main() -> int:
    ap = argparse.ArgumentParser(description="Kononect Hardware Silicon & Multi-Vendor GPU Roofline Benchmark")
    ap.add_argument("--gpu", default="auto", help="GPU backend override (auto|chrono_rocm|tensorrt|cuda|directml|openvino|coreml|cpu)")
    ap.add_argument("--iters", type=int, default=80, help="Benchmark iterations per model")
    ap.add_argument("--live-kinect", action="store_true", help="Also benchmark live Xbox 360 Kinect 1473 hardware capture")
    ap.add_argument("--profile", choices=tuple(HARDWARE_PROFILES.keys()), default="extreme", help="Kinect hardware profile to test")
    args = ap.parse_args()

    prof = detect_gpu_profile(preferred_backend=args.gpu)
    print("=" * 78)
    print("  KONONECT v2.0 — HARDWARE SILICON & MULTI-VENDOR GPU ROOFLINE BENCHMARK")
    print("=" * 78)
    print(f"  Detected Silicon : {prof.summary()}")
    print(f"  ORT Providers    : {list(prof.available_ort_providers)}")
    if prof.adapters:
        for a in prof.adapters:
            kind = "iGPU" if a.is_integrated else "dGPU"
            print(f"    Adapter [{a.index}] ({kind}, {a.vendor:6s}): {a.name} ({a.vram_gb:.1f} GB)")
    print("-" * 78)

    for bb in ("vitpose-plus-small", "vitpose-plus-base"):
        res = benchmark_gpu(backbone=bb, gpu=args.gpu, iters=args.iters)
        if "error" in res:
            print(f"  [{bb:18s}] SKIP: {res['error']}")
        else:
            print(
                f"  [{bb:18s}] {res['backend_used']:30s} | "
                f"mean={res['mean_ms']:5.2f} ms  p50={res['p50_ms']:5.2f} ms  p95={res['p95_ms']:5.2f} ms  "
                f"({res['throughput_hz']:6.1f} Hz)"
            )

    # Codec micro-benchmark (Bayer8Z + Depth16Z Numba nogil decoders)
    syn_b8z = np.full(235000, 0x66, dtype=np.uint8)
    out_b = np.empty(307200, dtype=np.uint8)
    decode_bayer8z(syn_b8z, out_b, 307200)
    t0 = time.perf_counter()
    for _ in range(40):
        decode_bayer8z(syn_b8z, out_b, 307200)
    b8z_ms = (time.perf_counter() - t0) * 1000.0 / 40.0
    print(f"  [Codec Bayer8Z    ] Numba nogil UYVY-3ch decoder     | {b8z_ms:5.2f} ms ({1000.0/b8z_ms:6.1f} FPS)")

    if args.live_kinect:
        print("-" * 78)
        hp = HARDWARE_PROFILES[args.profile]
        print(f"  Live Kinect Test : profile='{hp.name}' ({hp.expected_hz_desc})")
        with KinectCamera(profile=hp, range_mode="near") as cam:
            time.sleep(2.2)
            pkt = cam.get_latest()
            print(
                f"  Measured Live HW : RGB={pkt.rgb_fps:5.2f} FPS (lost={pkt.rgb_lost}, Bayer8Z={pkt.rgb_compressed}) | "
                f"DEP={pkt.depth_fps:5.2f} FPS (lost={pkt.depth_lost}, h={pkt.depth_roi_h}) | "
                f"SUM={pkt.rgb_fps + pkt.depth_fps:6.2f} Hz"
            )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
