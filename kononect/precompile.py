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
    include_multikonnect: bool = False,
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

    if include_multikonnect:
        _emit("  [precompile] Tracking with several cameras ...")
        try:
            warm_up_multikonnect()
        except Exception as exc:
            _emit(f"  [precompile] skipped: {exc}")

    dt = time.perf_counter() - t0
    if announce_launch:
        _emit(f"[+] Precompilation complete ({dt:.2f}s) — launching Kononect tracker now!")
    return dt


def warm_up_multikonnect() -> None:
    """Track a drawn figure with two cameras, so that everything this needs is compiled before somebody steps in front of real ones.

    Otherwise it is compiled when first used: a minute after the first person has come into view, with nothing to see until then.
    """
    import math

    import numpy as np

    from kononect.multikonnect.body_surface import DepthView
    from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
    from kononect.multikonnect.sources import CallbackCameraNode
    from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation, MultiViewFrame

    body = np.array([  # COCO order, m; y points down, 2 m in front of the first camera
        (0, -.62, 1.88), (-.03, -.65, 1.9), (.03, -.65, 1.9), (-.08, -.63, 1.97), (.08, -.63, 1.97), (-.19, -.42, 2), (.19, -.42, 2), (-.25, -.14, 2), (.25, -.14, 2),
        (-.25, .11, 1.95), (.25, .11, 1.95), (-.11, .1, 2), (.11, .1, 2), (-.12, .5, 1.98), (.12, .5, 1.98), (-.12, .9, 2), (.12, .9, 2),
    ])
    bones = ((0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
    color, ir = CameraIntrinsics.kinect_rgb_vga(), CameraIntrinsics.kinect_depth_vga()
    turn = math.radians(70.0)
    R = np.array([[math.cos(turn), 0, -math.sin(turn)], [0, 1, 0], [math.sin(turn), 0, math.cos(turn)]])
    away = np.array([0.0, 0.0, 2.0])
    eyes = (CameraExtrinsics.identity_kononect_world(), CameraExtrinsics(R, away - R @ away))
    nodes = [CallbackCameraNode(cam_id=f"kinect{i}", modality=CameraModality.RGBD, intrinsics=color, extrinsics=e, provider=None, label="") for i, e in enumerate(eyes)]
    at: dict[str, np.ndarray] = {}
    tracker = MultikonnectTracker(
        MultikonnectRig(nodes, require_depth_anchor=True), pose_fn=lambda obs, _: at[obs.cam_id], auto_recalibrate=False, tracking_detail="feet",
        depth_registration=False, calibration_save_path=None,
    )
    try:
        import cv2

        for i in range(24):
            joints = body + 0.04 * math.sin(0.4 * i) * np.array([1.0, 0.0, 0.5])
            joints[9:11, 1] -= 0.3 * abs(math.sin(0.3 * i))
            views = {}
            for n in nodes:
                uv, z = n.extrinsics.project_world(joints, color)
                at[n.cam_id] = np.column_stack([uv, np.full(17, 0.9)]).astype(np.float32)
                at[n.cam_id][[7, 9], 2] = 0.9 if i < 12 else 0.05         # an arm disappears
                depth = np.full((480, 640), 3.5, np.float32)
                rows = np.arange(480)[:, None]
                floor = 0.95 * ir.fy / np.maximum(rows - ir.cy, 1.0)
                depth = np.minimum(depth, floor.astype(np.float32))
                uv, z = n.extrinsics.project_world(joints, ir)
                for a, b in bones:
                    cv2.line(depth, *(tuple(int(c) for c in uv[k]) for k in (a, b)), float(0.5 * (z[a] + z[b]) - 0.08), 34)
                ts = 1.0 + i / 30.0
                views[n.cam_id] = CameraObservation(
                    cam_id=n.cam_id, modality=CameraModality.RGBD, timestamp=ts, intrinsics=color, extrinsics=n.extrinsics, rgb_bgr=np.full((480, 640, 3), 120, np.uint8),
                    depth_m=depth, depth_intrinsics=ir, depth_is_kinect_ir=True, depth_timestamp=ts,
                )
            skel = tracker.step(MultiViewFrame(timestamp=1.01 + i / 30.0, observations=views, max_skew_ms=0.0))
            tracker.movement(skel)
        tracker.surface.learn(tracker.body, [d for d in (DepthView.of(o, ts) for o in views.values()) if d is not None], ts)
        tracker.surface.align(tracker.body, [d for d in (DepthView.of(o, ts) for o in views.values()) if d is not None], ts + 0.03)
        tracker.solver.fuse(views, at)                                # how a body is found that no single camera shows completely
    finally:
        tracker.close()


__all__ = ["precompile_runtime", "warm_up_multikonnect"]
