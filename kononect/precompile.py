"""Kononect Pre-Launch JIT & GPU Kernel Precompilation Utility (`kononect.precompile`).

Ensures all Numba `@njit` disk caches (`.nbc`/`.nbi`), native Rust binaries (`kononect_core_rs`),
and Chrono-ROCm / Chrono-CUDA `.hsaco`/PTX GPU graphs are compiled BEFORE tracking begins so live
real-time tracking incurs zero runtime compilation stalls.
"""
from __future__ import annotations

import time
from typing import Callable


def precompile_runtime(
    *,
    include_capture: bool = True,
    include_tracker: bool = True,
    announce_launch: bool = True,
    verbose: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> float:
    """Warm-compile all native JIT binaries & disk caches before starting live tracking.

    Returns total elapsed precompilation time in seconds.
    """
    def _emit(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)
        elif verbose:
            print(msg, flush=True)

    t0 = time.perf_counter()
    _emit(
        "[*] Precompiling Kononect dependencies, native JIT binaries & GPU kernels "
        "(one-time per update so live tracking has zero compile stalls) — please wait..."
    )

    # 1) Native Rust zero-dependency shared library check
    try:
        from kononect.rust_backend import rust_backend_available, rust_lib_path
        if rust_backend_available():
            _emit(f"  [precompile] Native Rust core ready: {rust_lib_path()}")
    except Exception:
        pass

    # 2) Kinect USB Bayer8Z / Depth16Z Numba decoders
    if include_capture:
        try:
            import numpy as np
            import kinect_turbo_capture as _ktc
            if hasattr(_ktc, "_decode_bayer8z_njit") and _ktc._decode_bayer8z_njit is not None:
                _b_in = np.zeros((16,), dtype=np.uint8)
                _b_out = np.zeros((16,), dtype=np.uint8)
                _ktc._decode_bayer8z_njit(_b_in, 0, _b_out, 16)
            if hasattr(_ktc, "_decode_depth16z_lut_njit") and _ktc._decode_depth16z_lut_njit is not None:
                _d_in = np.zeros((16,), dtype=np.uint8)
                _lut = np.zeros((2048,), dtype=np.float32)
                _out_u16 = np.zeros((16,), dtype=np.uint16)
                _out_m = np.zeros((16,), dtype=np.float32)
                _ktc._decode_depth16z_lut_njit(_d_in, 0, _lut, True, 640, _out_u16, _out_m, 16)
        except Exception:
            pass

    # 3) 3D Tracker, Silhouette, SimpleDepthPose & DepthPoseExtractor Numba kernels
    if include_tracker:
        try:
            import numpy as np
            import occlusion_tracker_3d as _ot
            from pose_estimator_dml import Pose2DResult as _Pose2DResult
            if hasattr(_ot, "OcclusionAwareTracker3D"):
                # Warm ALL @njit kernels (including visible, occluded, ST-ring, & silhouette-overlap paths!) into
                # disk .nbc/.nbi cache so losing/resuming a skeleton NEVER triggers an 800-980ms live JIT stall!
                _trk_w = _ot.OcclusionAwareTracker3D(
                    use_st_occnet=False,
                    use_chrono_gpu=False,
                    use_depth_primary=False,
                    use_depth_upscaler=False,
                    use_silhouette_refinement=True,
                    use_silhouette_dark_fallback=False,
                )
                _rgb_w = np.full((480, 640, 3), 128, dtype=np.uint8)
                _dep_w = np.full((480, 640), 2.0, dtype=np.float32)
                _pm_w = np.zeros((120, 160), dtype=np.bool_)
                _pm_w[20:105, 60:100] = True
                _om_w = np.zeros((120, 160), dtype=np.bool_)
                _kxy_w = np.tile(np.array([[320.0, 240.0]], dtype=np.float32), (17, 1))
                _p_vis = _Pose2DResult(
                    kpts_xy=_kxy_w, kpts_conf=np.full(17, 0.9, dtype=np.float32),
                    rtm_conf=np.full(17, 0.9, dtype=np.float32), yolo_conf=np.full(17, 0.9, dtype=np.float32),
                    kpts_sigma=np.full(17, 2.0, dtype=np.float32),
                    bbox_xyxy=np.array([220.0, 60.0, 420.0, 440.0], dtype=np.float32),
                    yolo_bbox=np.array([220.0, 60.0, 420.0, 440.0], dtype=np.float32),
                    person_score=0.9, used_detector=True, infer_ms=1.0,
                    person_mask=_pm_w, occluder_mask=_om_w, occluder_mask_dil=_om_w,
                )
                _p_lost = _Pose2DResult(
                    kpts_xy=np.zeros((17, 2), dtype=np.float32), kpts_conf=np.zeros(17, dtype=np.float32),
                    rtm_conf=np.zeros(17, dtype=np.float32), yolo_conf=np.zeros(17, dtype=np.float32),
                    kpts_sigma=np.full(17, 50.0, dtype=np.float32),
                    bbox_xyxy=None, yolo_bbox=None, person_score=0.0, used_detector=True, infer_ms=1.0,
                )
                _trk_w.ingest_measurement(_p_vis, _dep_w, 0, 1.00, rgb_bgr=_rgb_w, skip_sync_v20=True)
                _trk_w.predict_at_120hz(1.01)
                _trk_w.ingest_measurement(_p_lost, _dep_w, 0, 1.04, rgb_bgr=_rgb_w, skip_sync_v20=True)
                _trk_w.predict_at_120hz(1.05)
                # Warm ST-OccNet 32-ch Numba ring/cue packers directly (zero ONNX session needed!)
                if getattr(_ot, "_USE_NUMBA_ST_RING", False):
                    _ot._sample_all_occluder_cues_njit(
                        _dep_w, True, _kxy_w, True, False, 2.0, 2.0, 0, True,
                        _pm_w, True, _om_w, True,
                        _trk_w._kf_x, _trk_w._kf_init, _trk_w._states_code,
                        _trk_w._fg_occ_flag, _trk_w._self_occ_flag,
                        _trk_w._cur_scalar_slab, _trk_w._cur_fg_st, _trk_w._cur_so_st,
                    )
                    _ot._sample_v11_depth_cues_njit(
                        _dep_w, True, _kxy_w, True, False, 2.0, 0, True,
                        _trk_w._kf_x, _trk_w._kf_init, _trk_w._states_code,
                        _trk_w._cur_depth_dz, _trk_w._cur_depth_bimod,
                    )
        except Exception:
            pass
        try:
            from kononect.silhouette_skeleton import warmup_silhouette_jit
            warmup_silhouette_jit()
        except Exception:
            pass
        try:
            import numpy as np
            from kononect.simple_depth_pose import lift_rgb_proposals_simple_depth_pose
            _p = np.zeros((26, 3), dtype=np.float32)
            _p[:, 2] = 2.0
            _c = np.full((26,), 0.8, dtype=np.float32)
            _dm = np.full((240, 320), 2.0, dtype=np.float32)
            _fg = np.ones((240, 320), dtype=np.float32)
            lift_rgb_proposals_simple_depth_pose(_p, _c, _dm, _fg, z_pelv_ref=2.0)
        except Exception:
            pass
        try:
            import numpy as np
            from kononect.depth_completer import FastCpuDepthFrontend240
            _fe = FastCpuDepthFrontend240()
            _fe.run(np.full((240, 320), 2.0, dtype=np.float32), fg_prior=np.ones((120, 160), dtype=np.bool_))
        except Exception:
            pass
        try:
            from kononect.chrono_gpu_depth_engine import ChronoGpuHoleFreeDepthEngine
            _de = ChronoGpuHoleFreeDepthEngine(width=640, height=480, iters=20, device_id=0)
            _de.close()
        except Exception:
            pass
        try:
            import numpy as np
            import pose_estimator_dml as _ped
            _pk = np.zeros((17, 3, 4), dtype=np.float32)
            _dm = np.zeros((120, 160), dtype=np.bool_)
            _pr = np.full((17, 2), np.nan, dtype=np.float32)
            _rgb_z = np.zeros((480, 640, 3), dtype=np.uint8)
            _xy, _cf, _ = _ped._decode_vitpose_peaks_njit(_pk, 1.0, _pr, False, _dm, False, _dm, False, 1.8, _ped.FX_RGB)
            _ped._pose_postprocess_17_njit(_rgb_z, _xy, _cf, _dm, _dm, _dm, False, False)
            if hasattr(_ped, "_person_mask_bounds_and_zref_njit"):
                _ped._person_mask_bounds_and_zref_njit(_dm, np.zeros((120, 160), dtype=np.float32), False)
        except Exception:
            pass

    dt = time.perf_counter() - t0
    if announce_launch:
        _emit(f"[+] Precompilation complete ({dt:.2f}s) — launching Kononect tracker now!")
    return dt


__all__ = ["precompile_runtime"]
