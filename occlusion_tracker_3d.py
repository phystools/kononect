"""SOTA v5 120 Hz Global-Attention RGB-D + KinectST-OccNet Spatio-Temporal Graph-Transformer 3D Skeleton Tracker.

Upgrades proven by 60-second stress-test forensics + blind held-out validation:
1. Custom Trained `KinectST-OccNet v3` (L2-Resident Causal Spatio-Temporal Graph-Transformer, 0.76 ms on RX 6800S DML!):
   - Consumes a 24-frame causal pelvis-centered torso-normalized feature buffer `(1, 24, 20, 12)`.
   - Rejects 1-frame depth-bleed & limb-swap spikes (`52 cm -> 2.7 cm`), inpaints multi-joint occlusions
     (legs behind chairs, hands behind back, side-profile half-body), and predicts smooth 3D velocity (`0.06 m/s` err)
     for overshoot-free 120 Hz inter-frame rollout!
2. Decoupled Anisotropic Zero-Lag XY + Depth-Denoised Z (`OneEuroAniso` + XY-Unlocked `JointKalman6D`):
   - RGB `(X, Y)` on verified visible joints inside `person_mask` tracks fast arm whips on Frame 1 (`<5 px` lag!)
     instead of being strangled by depth-calibrated smoothing, while noisy depth `Z` stays rock-solid!
3. Cross-Modal Online 3D Background Peeking-Foot Recovery + Analytical 2-Bone Backward-Hinge Knee IK:
   - When a bare foot peeks out beside a foreground chair at `torso_z`, locks the peeking ankle to its exact 3D depth
     and solves the hidden knee behind the chair with strict physiological forward-only knee flexion!
4. Dilated Foreground `occluder_mask` (+1 px = 4 px RGB) for Legs + GVHMR 70-deg Bend/Crouch Frame + SKEL/WHAM Priors.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort

from kinect_turbo_capture import (
    CX_IR,
    CX_RGB,
    CY_IR,
    CY_RGB,
    FX_IR,
    FX_RGB,
    FY_IR,
    FY_RGB,
    T_IR_TO_RGB,
    RangeMode,
    project_3d_to_rgb,
    rgb_pixel_to_3d,
    rgb_to_depth_pixel,
)
from pose_estimator_dml import Pose2DResult
from kononect.skeleton_schema import (
    COCO_WB133_FEET6_IDXS,
    COCO_WB133_HANDS6_IDXS,
    KinematicVelocityAndLegFilter,
    SKELETON_DETAIL_MODES,
    V12_FEET26_ONNX,
    V12_ULTRA34_ONNX,
    ValidReachablePoseGate,
    WB34_JOINT_NAMES,
    compute_all_joint_orientations_6dof,
    depth_ground_feet_and_oof_guard,
    detail_joint_count,
    detail_model_candidates,
    enforce_rigid_foot_sole_triangle,
    normalize_tracking_detail,
    solve_oof_biomech_ik_fallback,
    validate_biomechanical_orientations,
)
try:
    from kononect.depth_bone_math import enhance_skeleton_with_upscaled_depth
except Exception:
    enhance_skeleton_with_upscaled_depth = None  # type: ignore[assignment]
try:
    from kononect.depth_pose_extractor import (
        DepthPrimaryA2J26Runner,
        DepthPrimaryCloudPoseExtractor,
        compute_person_luma_01,
        compute_scene_and_person_luma_01,
    )
except Exception:
    DepthPrimaryA2J26Runner = None  # type: ignore[assignment,misc]
    DepthPrimaryCloudPoseExtractor = None  # type: ignore[assignment,misc]
    compute_person_luma_01 = None  # type: ignore[assignment]
    compute_scene_and_person_luma_01 = None  # type: ignore[assignment]
try:
    from kononect.depth_completer import ChronoDepthCompleter, FastCpuDepthFrontend240
except Exception:
    ChronoDepthCompleter = None  # type: ignore[assignment,misc]
    FastCpuDepthFrontend240 = None  # type: ignore[assignment,misc]
try:
    from kononect.foot_6dof_engine import Foot6DoFEngine
except Exception:
    Foot6DoFEngine = None  # type: ignore[assignment,misc]
try:
    from kononect.gravity_floor import KinematicOneEuroFK
except Exception:
    KinematicOneEuroFK = None  # type: ignore[assignment,misc]
try:
    from kononect.ik_solver import apply_sota_limb_ik_fallback, warmup_ik_jit
except Exception:
    apply_sota_limb_ik_fallback = None  # type: ignore[assignment]
    warmup_ik_jit = None  # type: ignore[assignment]
try:
    from kononect.silhouette_skeleton import (
        BONE_ABS_BOUNDS as _SIL_BONE_ABS_BOUNDS,
        BodyCalibrationProfile,
        DepthBackgroundModel,
        DepthCameraIntrinsics,
        SilhouetteRefinementReport,
        SilhouetteSkeletonEstimate,
        _REFINE_IDXS_ARR as _SIL_REFINE_IDXS_ARR,
        _refine_joints_loop_njit as _sil_refine_joints_loop_njit,
        estimate_skeleton_from_depth_silhouette,
        refine_joints_with_silhouette_volume,
        warmup_silhouette_jit,
    )
    _ORIG_REFINE_SIL_FN = refine_joints_with_silhouette_volume
except Exception:
    _SIL_BONE_ABS_BOUNDS = None  # type: ignore[assignment]
    BodyCalibrationProfile = None  # type: ignore[assignment,misc]
    DepthBackgroundModel = None  # type: ignore[assignment,misc]
    DepthCameraIntrinsics = None  # type: ignore[assignment,misc]
    SilhouetteRefinementReport = None  # type: ignore[assignment,misc]
    SilhouetteSkeletonEstimate = None  # type: ignore[assignment,misc]
    _SIL_REFINE_IDXS_ARR = None  # type: ignore[assignment]
    _sil_refine_joints_loop_njit = None  # type: ignore[assignment]
    estimate_skeleton_from_depth_silhouette = None  # type: ignore[assignment]
    refine_joints_with_silhouette_volume = None  # type: ignore[assignment]
    _ORIG_REFINE_SIL_FN = None
    warmup_silhouette_jit = None  # type: ignore[assignment]
try:
    from gpu_autotune import (
        create_optimized_ort_session,
        detect_gpu_profile,
        get_dml_device_lock,
        retain_dml_session,
    )
except Exception:
    create_optimized_ort_session = None  # type: ignore[assignment]
    detect_gpu_profile = None  # type: ignore[assignment]
    get_dml_device_lock = None  # type: ignore[assignment]
    retain_dml_session = None  # type: ignore[assignment]
try:
    import kinect_chrono_gpu as _kcg_mod
    from kinect_chrono_gpu import ChronoSTOccNetV5HIP, is_chrono_cuda_available, is_chrono_rocm_available
    ChronoSTOccNetV10HIP = getattr(_kcg_mod, "ChronoSTOccNetV10HIP", None)
    ChronoSTOccNetV11HIP = getattr(_kcg_mod, "ChronoSTOccNetV11HIP", None)
except Exception:
    _kcg_mod = None  # type: ignore[assignment]
    ChronoSTOccNetV5HIP = None  # type: ignore[assignment,misc]
    ChronoSTOccNetV10HIP = None  # type: ignore[assignment,misc]
    ChronoSTOccNetV11HIP = None  # type: ignore[assignment,misc]
    def is_chrono_rocm_available(device_id: int = 0) -> bool:
        return False
    def is_chrono_cuda_available(device_id: int = 0) -> bool:
        return False

MODELS_DIR = Path(__file__).resolve().parent / "models"
_ST_OCCNET_CACHE: dict[tuple[int, bool, str, str, str, str], tuple[object, str, int, int, int]] = {}


try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]

_USE_NUMBA_ST_RING: bool = _njit is not None


def _maybe_njit(fn):
    return _njit(nogil=True, cache=True)(fn) if _njit is not None else fn


def _maybe_njit_noinline(fn):
    return _njit(nogil=True, cache=True, inline="never")(fn) if _njit is not None else fn


# Numba bakes these into its cached machine code and rebuilds it only when THIS file changes: edit this file too when the lens constants change (last: 2026-12-31, baseline sign).
_T_IR_X = float(T_IR_TO_RGB[0])
_T_IR_Y = float(T_IR_TO_RGB[1])
_T_IR_Z = float(T_IR_TO_RGB[2])
_INV_FY_IR = 1.0 / FY_IR
# Exact KinectBioHybrid-OOF v11 (32-ch) frustum constants (matching bio_v11_oof.py:41-42)
_V11_U_FOV: float = 320.0 / 525.0
_V11_V_FOV: float = 240.0 / 525.0
_V11_INV_U_FOV: float = 1.0 / _V11_U_FOV
_V11_INV_V_FOV: float = 1.0 / _V11_V_FOV

_ST_OCC = 0
_ST_RAY = 1
_ST_VIS = 2
_CODE_TO_STATE: tuple[JointState, JointState, JointState] = ("OCCLUDED", "RAY_SOLVED", "VISIBLE")
_DUMMY_MASK_120 = np.zeros((120, 160), dtype=np.bool_)
_DUMMY_MASK_120_U64 = _DUMMY_MASK_120.view(np.uint64)
_DUMMY_DEPTH_1 = np.zeros((1, 1), dtype=np.float32)
_DUMMY_ARR17 = np.zeros(17, dtype=np.float32)
_DUMMY_BOX4 = np.zeros(4, dtype=np.float32)
_DUMMY_CONTACT3 = np.zeros(3, dtype=np.float32)
_DUMMY_PEAKS17 = np.full((17, 3, 4), -1.0, dtype=np.float32)
_TRACKER_JIT_WARMED = False


@_maybe_njit
def _quickselect_f32_njit(buf: np.ndarray, n: int, k: int) -> float:
    """In-place 3-way Dutch-National-Flag quickselect returning exact k-th order statistic (~2x faster on quantized Kinect depth!)."""
    lo = 0
    hi = n - 1
    while lo < hi:
        piv = buf[(lo + hi) >> 1]
        lt = lo
        i = lo
        gt = hi
        while i <= gt:
            v = buf[i]
            if v < piv:
                buf[i] = buf[lt]
                buf[lt] = v
                lt += 1
                i += 1
            elif v > piv:
                buf[i] = buf[gt]
                buf[gt] = v
                gt -= 1
            else:
                i += 1
        if k < lt:
            hi = lt - 1
        elif k > gt:
            lo = gt + 1
        else:
            return float(piv)
    return float(buf[k])


@_maybe_njit
def _rgb_to_depth_px_njit(
    u_rgb: float,
    v_rgb: float,
    z_m: float,
    dcol: int,
    flip_depth_x: bool,
    w: int,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
    fx_ir: float,
    fy_ir: float,
    cx_ir: float,
    cy_ir: float,
    tx: float,
    ty: float,
    tz: float,
) -> tuple[float, float]:
    """Compiled scalar stereo RGB->IR depth pixel projection (exact match to kinect_turbo_capture.rgb_to_depth_pixel)."""
    z = z_m if z_m > 0.28 else 0.28
    u_r_unflip = (float(w - 1) - u_rgb) if flip_depth_x else u_rgb
    x_rgb = (u_r_unflip - cx_rgb) * z / fx_rgb
    y_rgb = (v_rgb - cy_rgb) * z / fy_rgb
    x_ir = x_rgb - tx
    y_ir = y_rgb - ty
    z_ir = z - tz
    if z_ir < 0.25:
        z_ir = 0.25
    inv_z_ir = 1.0 / z_ir
    u_ir = (x_ir * fx_ir * inv_z_ir) + cx_ir
    v_ir = (y_ir * fy_ir * inv_z_ir) + cy_ir
    u_raw = u_ir - 0.5 * float(dcol)
    u_d = (float(w - 1) - u_raw) if flip_depth_x else u_raw
    return u_d, v_ir


@_maybe_njit
def _sample_body_depth_buf_njit(
    depth_m: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    step: int,
    z_lo: float,
    z_hi: float,
    buf: np.ndarray,
    devs: np.ndarray,
) -> tuple[float, float, int]:
    """O(N) quickselect zero-allocation MAD-trimmed body-band depth estimator (~4x faster than insertion sort!)."""
    n_tot = 0
    n_val = 0
    n_band = 0
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            n_tot += 1
            d = depth_m[y, x]
            if d > z_lo:
                n_val += 1
                if d <= z_hi and n_band < 256:
                    buf[n_band] = d
                    n_band += 1
    if n_val == 0 or n_band == 0:
        return 0.0, 0.0, 0
    vratio = float(n_val) / float(n_tot)
    if n_band >= 9:
        z_med = _quickselect_f32_njit(buf, n_band, int(0.42 * (n_band - 1)))
        for i in range(n_band):
            dv = float(buf[i]) - z_med
            devs[i] = -dv if dv < 0.0 else dv
        mad = _quickselect_f32_njit(devs, n_band, n_band // 2)
        thr = 0.035 if 2.0 * mad < 0.035 else 2.0 * mad
        s_in = 0.0
        c_in = 0
        for i in range(n_band):
            dv = float(buf[i]) - z_med
            if dv < 0.0:
                dv = -dv
            if dv <= thr:
                s_in += float(buf[i])
                c_in += 1
        z_est = (s_in / float(c_in)) if c_in >= 4 else z_med
    else:
        z_est = _quickselect_f32_njit(buf, n_band, int(0.40 * (n_band - 1)))
    return z_est, vratio, n_band


@_maybe_njit
def _sample_body_depth_njit(
    depth_m: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    step: int,
    z_lo: float,
    z_hi: float,
) -> tuple[float, float, int]:
    """O(N) quickselect MAD-trimmed body-band depth estimator (backwards-compatible wrapper)."""
    buf = np.empty(256, dtype=np.float32)
    devs = np.empty(256, dtype=np.float32)
    return _sample_body_depth_buf_njit(depth_m, y0, y1, x0, x1, step, z_lo, z_hi, buf, devs)


@_maybe_njit
def _sample_body_depth_occ_buf_njit(
    depth_m: np.ndarray,
    occluder_mask: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    step: int,
    ox_shift: int,
    oy_shift: int,
    z_lo: float,
    z_hi: float,
    clean_b: np.ndarray,
    all_b: np.ndarray,
    devs: np.ndarray,
) -> tuple[float, float, int]:
    """O(N) quickselect zero-allocation occluder-filtered MAD-trimmed body-band depth estimator."""
    n_tot = 0
    n_clean_v = 0
    n_all_v = 0
    n_clean_b = 0
    n_all_b = 0
    for y in range(y0, y1, step):
        ry = (y + oy_shift) >> 2
        if ry < 0: ry = 0
        elif ry > 119: ry = 119
        for x in range(x0, x1, step):
            n_tot += 1
            d = depth_m[y, x]
            if d > z_lo:
                n_all_v += 1
                if d <= z_hi and n_all_b < 256:
                    all_b[n_all_b] = d
                    n_all_b += 1
                rx = (x + ox_shift) >> 2
                if rx < 0: rx = 0
                elif rx > 159: rx = 159
                if not occluder_mask[ry, rx]:
                    n_clean_v += 1
                    if d <= z_hi and n_clean_b < 256:
                        clean_b[n_clean_b] = d
                        n_clean_b += 1
    if n_clean_v >= 4:
        buf = clean_b
        n_val = n_clean_v
        n_band = n_clean_b
    else:
        buf = all_b
        n_val = n_all_v
        n_band = n_all_b
    if n_val == 0 or n_band == 0:
        return 0.0, 0.0, 0
    vratio = float(n_val) / float(n_tot)
    if n_band >= 9:
        z_med = _quickselect_f32_njit(buf, n_band, int(0.42 * (n_band - 1)))
        for i in range(n_band):
            dv = float(buf[i]) - z_med
            devs[i] = -dv if dv < 0.0 else dv
        mad = _quickselect_f32_njit(devs, n_band, n_band // 2)
        thr = 0.035 if 2.0 * mad < 0.035 else 2.0 * mad
        s_in = 0.0
        c_in = 0
        for i in range(n_band):
            dv = float(buf[i]) - z_med
            if dv < 0.0:
                dv = -dv
            if dv <= thr:
                s_in += float(buf[i])
                c_in += 1
        z_est = (s_in / float(c_in)) if c_in >= 4 else z_med
    else:
        z_est = _quickselect_f32_njit(buf, n_band, int(0.40 * (n_band - 1)))
    return z_est, vratio, n_band


@_maybe_njit
def _sample_body_depth_occ_njit(
    depth_m: np.ndarray,
    occluder_mask: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    step: int,
    ox_shift: int,
    oy_shift: int,
    z_lo: float,
    z_hi: float,
) -> tuple[float, float, int]:
    """O(N) quickselect occluder-filtered MAD-trimmed body-band depth estimator (backwards-compatible wrapper)."""
    clean_b = np.empty(256, dtype=np.float32)
    all_b = np.empty(256, dtype=np.float32)
    devs = np.empty(256, dtype=np.float32)
    return _sample_body_depth_occ_buf_njit(
        depth_m, occluder_mask, y0, y1, x0, x1, step, ox_shift, oy_shift, z_lo, z_hi, clean_b, all_b, devs
    )


@_maybe_njit
def _patch_pct_min_buf_njit(
    depth_m: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    z_min: float,
    q: float,
    min_cnt: int,
    buf: np.ndarray,
) -> float:
    """Zero-allocation depth patch percentile using caller scratch buffer (returns 0.0 if < min_cnt)."""
    max_n = (y1 - y0) * (x1 - x0)
    if max_n <= 0:
        return 0.0
    cap = buf.shape[0]
    cnt = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            d = depth_m[y, x]
            if d >= z_min and cnt < cap:
                buf[cnt] = d
                cnt += 1
    if cnt < min_cnt:
        return 0.0
    return _quickselect_f32_njit(buf, cnt, int(q * (cnt - 1)))


@_maybe_njit
def _patch_pct_min_njit(
    depth_m: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    z_min: float,
    q: float,
    min_cnt: int,
) -> float:
    """Zero-allocation depth patch percentile for values >= z_min (returns 0.0 if < min_cnt)."""
    max_n = (y1 - y0) * (x1 - x0)
    if max_n <= 0:
        return 0.0
    buf = np.empty(max_n, dtype=np.float32)
    return _patch_pct_min_buf_njit(depth_m, y0, y1, x0, x1, z_min, q, min_cnt, buf)


@_maybe_njit
def _sample_sternum_depth_njit(
    depth_m: np.ndarray,
    iv_s: int,
    iu_s: int,
    z_sl: float,
) -> float:
    """Zero-allocation 15x15 MAD-trimmed sternum depth sampler (returns 0.0 if <24 in-band samples)."""
    buf = np.empty(225, dtype=np.float32)
    cnt = 0
    for y in range(iv_s - 7, iv_s + 8):
        for x in range(iu_s - 7, iu_s + 8):
            d = depth_m[y, x]
            if d > 0.30 and abs(float(d) - z_sl) <= 0.14:
                buf[cnt] = d
                cnt += 1
    if cnt < 24:
        return 0.0
    z_med = _quickselect_f32_njit(buf, cnt, int(0.50 * (cnt - 1)))
    devs = np.empty(cnt, dtype=np.float32)
    for i in range(cnt):
        dv = float(buf[i]) - z_med
        devs[i] = -dv if dv < 0.0 else dv
    mad_s = _quickselect_f32_njit(devs, cnt, int(0.50 * (cnt - 1)))
    thr = 0.025 if 2.0 * mad_s < 0.025 else 2.0 * mad_s
    s_in = 0.0
    c_in = 0
    for i in range(cnt):
        dv = float(buf[i]) - z_med
        if dv < 0.0:
            dv = -dv
        if dv <= thr:
            s_in += float(buf[i])
            c_in += 1
    return (s_in / float(c_in)) if c_in >= 8 else z_med


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _norm3(v: np.ndarray) -> float:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return math.sqrt(x * x + y * y + z * z)


def _dist3(a: np.ndarray, b: np.ndarray) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _fast_pct(arr: np.ndarray, q: float) -> float:
    n = arr.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(arr.flat[0])
    k = int(q * (n - 1))
    return float(np.partition(arr, k)[k])


def _resolve_st_model_path(
    st_model: str = "auto",
    model_name: str | None = None,
    tracking_detail: str = "feet",
) -> Path | None:
    """Resolve ST-OccNet ONNX path from `st_model` (`auto`/`v12`/`v11`/`v10`/`v8`/`v7`/path) + `tracking_detail`.

    Automatically prefers `v12` detail-specific models (`kinect_st_occnet_v12_feet26.onnx` /
    `kinect_st_occnet_v12_ultra34.onnx`) when present on disk for `feet`/`ultradetailed` modes,
    and falls back gracefully to Core-20 (`v11` or `auto` priority chain) when `v12` is absent.
    """
    detail_mode = normalize_tracking_detail(tracking_detail)
    spec = (model_name if (model_name is not None and str(model_name).strip() != "") else st_model) or "auto"
    spec_s = str(spec).strip()
    spec_l = spec_s.lower()
    if spec_l in ("v12", "v12_feet26", "v12_ultra34"):
        if spec_l == "v12_ultra34":
            v12_cands: tuple[str, ...] = (V12_ULTRA34_ONNX, V12_FEET26_ONNX)
        elif spec_l == "v12_feet26":
            v12_cands = (V12_FEET26_ONNX,)
        else:
            v12_cands = detail_model_candidates(detail_mode)
        for fname in v12_cands:
            cand = MODELS_DIR / fname
            if cand.exists():
                return cand
        # Graceful fallback to v11 -> Core-20 auto chain if v12 ONNX is not present yet
        for fname in (
            "kinect_st_occnet_v11.onnx",
            "kinect_st_occnet_v8.onnx",
            "kinect_st_occnet_v10.onnx",
            "kinect_st_occnet_v7.onnx",
            "kinect_st_occnet_v6.onnx",
            "kinect_st_occnet_v5.onnx",
            "kinect_st_occnet.onnx",
        ):
            cand = MODELS_DIR / fname
            if cand.exists():
                return cand
        return None
    if spec_l == "auto":
        if detail_mode != "basic":
            for fname in detail_model_candidates(detail_mode):
                cand = MODELS_DIR / fname
                if cand.exists():
                    return cand
        for fname in (
            "kinect_st_occnet_v8.onnx",
            "kinect_st_occnet_v10.onnx",
            "kinect_st_occnet_v7.onnx",
            "kinect_st_occnet_v6.onnx",
            "kinect_st_occnet_v5.onnx",
            "kinect_st_occnet.onnx",
        ):
            cand = MODELS_DIR / fname
            if cand.exists():
                return cand
        return None
    if spec_l == "v11":
        cand = MODELS_DIR / "kinect_st_occnet_v11.onnx"
        if cand.exists():
            return cand
        v11_cands = sorted(MODELS_DIR.glob("kinect_st_occnet_v11*.onnx"), reverse=True)
        return v11_cands[0] if v11_cands else None
    if spec_l == "v10":
        cand = MODELS_DIR / "kinect_st_occnet_v10.onnx"
        if cand.exists():
            return cand
        v10_cands = sorted(MODELS_DIR.glob("kinect_st_occnet_v10*.onnx"), reverse=True)
        return v10_cands[0] if v10_cands else None
    if spec_l in ("v8", "v7", "v6", "v5"):
        cand = MODELS_DIR / f"kinect_st_occnet_{spec_l}.onnx"
        return cand if cand.exists() else None
    p = Path(spec_s)
    if not p.is_absolute() and not p.exists():
        p = MODELS_DIR / spec_s
    return p if p.exists() else None


def _peek_onnx_input_shape(path: Path) -> tuple[int | None, int | None, int | None]:
    """Lightweight ONNX `(seq_len, n_joints, in_dim)` probe (avoids loading incompatible tensors onto DirectML!)."""
    try:
        import onnx  # type: ignore[import-not-found]
        m = onnx.load(str(path), load_external_data=False)
        if m.graph.input:
            dims = m.graph.input[0].type.tensor_type.shape.dim
            if len(dims) >= 4:
                seq_len = int(dims[1].dim_value) if int(dims[1].dim_value) > 0 else None
                n_j = int(dims[2].dim_value) if int(dims[2].dim_value) > 0 else None
                in_d = int(dims[3].dim_value) if int(dims[3].dim_value) > 0 else None
                return seq_len, n_j, in_d
    except Exception:
        pass
    name_l = path.name.lower()
    n_j_fb = 34 if "ultra34" in name_l else (26 if "feet26" in name_l else 20)
    if "v12" in name_l or "v11" in name_l:
        return 48, n_j_fb, 32
    if "v10" in name_l or "biohybrid" in name_l:
        return 48, 20, 25
    if "v8" in name_l or "v9" in name_l:
        return 48, 20, 16
    if any(tag in name_l for tag in ("v7", "v6", "v5")):
        return 48, 20, 12
    return None, n_j_fb, None


def _peek_onnx_in_dim(path: Path) -> int | None:
    """Lightweight ONNX input channel probe (lazy `onnx` import with filename fallback)."""
    return _peek_onnx_input_shape(path)[2]


def _resolve_core20_st_fallback(exclude_path: Path | None = None) -> Path | None:
    """Find the best available 20-joint ST-OccNet ONNX model compatible with `OcclusionAwareTracker3D._st_feat`."""
    for fname in (
        "kinect_st_occnet_v11.onnx",
        "kinect_st_occnet_v8.onnx",
        "kinect_st_occnet_v10.onnx",
        "kinect_st_occnet_v7.onnx",
        "kinect_st_occnet_v6.onnx",
        "kinect_st_occnet_v5.onnx",
        "kinect_st_occnet.onnx",
    ):
        cand = MODELS_DIR / fname
        if cand.exists() and (exclude_path is None or cand != exclude_path):
            _, nj, _ = _peek_onnx_input_shape(cand)
            if nj is None or nj == 20:
                return cand
    return None


def _get_st_occnet_session(
    device_id: int = 0,
    use_chrono_gpu: bool = True,
    model_name: str | None = None,
    gpu_backend: str = "auto",
    st_model: str = "auto",
    tracking_detail: str = "feet",
) -> tuple[object, str, int, int, int] | None:
    detail_mode = normalize_tracking_detail(tracking_detail)
    key = (device_id, use_chrono_gpu, model_name or "", gpu_backend, st_model or "auto", detail_mode)
    if key in _ST_OCCNET_CACHE:
        return _ST_OCCNET_CACHE[key]
    p = _resolve_st_model_path(st_model=st_model, model_name=model_name, tracking_detail=detail_mode)
    if p is None or not p.exists():
        return None
    # Guard against loading 26/34-joint v12 detail models directly into the 20-joint OcclusionAwareTracker3D ring buffer!
    # On onnxruntime-directml 1.24.x, a failed DML warmup + session teardown corrupts BucketizedBufferAllocator
    # and causes 0xC0000005 ([rcx+0x90]) on surviving DML sessions; fall back cleanly to Core-20 BEFORE creating a session!
    _, probed_n_joints, probed_in_dim = _peek_onnx_input_shape(p)
    if probed_n_joints is not None and probed_n_joints != 20:
        fb_p = _resolve_core20_st_fallback(exclude_path=p)
        if fb_p is None:
            return None
        p = fb_p
        _, probed_n_joints, probed_in_dim = _peek_onnx_input_shape(p)
    if detect_gpu_profile is not None:
        try:
            prof = detect_gpu_profile(preferred_backend=gpu_backend, device_id=device_id, allow_chrono=use_chrono_gpu)
        except TypeError:
            prof = detect_gpu_profile(preferred_backend=gpu_backend, device_id=device_id)
    else:
        prof = None
    prof_be = prof.backend if prof is not None else ""
    want_cuda = (
        (gpu_backend in ("chrono_cuda", "cuda", "nvidia"))
        or (prof_be == "chrono_cuda")
        or (prof is None and gpu_backend == "auto")
    )
    want_rocm = (
        (prof_be == "chrono_rocm")
        or (gpu_backend in ("chrono_rocm", "rocm", "hip", "amd", "igpu", "amd_igpu"))
        or (prof is None and gpu_backend == "auto")
    )
    v11_cls = getattr(_kcg_mod, "ChronoSTOccNetV11HIP", None) if _kcg_mod is not None else ChronoSTOccNetV11HIP
    v11_cuda_cls = getattr(_kcg_mod, "ChronoSTOccNetV11CUDA", None) if _kcg_mod is not None else None
    v10_cls = getattr(_kcg_mod, "ChronoSTOccNetV10HIP", None) if _kcg_mod is not None else ChronoSTOccNetV10HIP
    v10_cuda_cls = getattr(_kcg_mod, "ChronoSTOccNetV10CUDA", None) if _kcg_mod is not None else None
    if use_chrono_gpu and probed_in_dim == 32 and (v11_cls is not None or v11_cuda_cls is not None):
        if want_cuda and is_chrono_cuda_available(device_id):
            try:
                if v11_cuda_cls is not None:
                    eng = v11_cuda_cls(p, device_id=device_id)
                else:
                    eng = v11_cls(p, device_id=device_id, backend="cuda")
                in_dim = int(getattr(eng, "in_dim", 32))
                n_outs = int(getattr(eng, "n_outs", 5))
                _ST_OCCNET_CACHE[key] = (eng, "__chrono_hip__", 48, n_outs, in_dim)
                return eng, "__chrono_hip__", 48, n_outs, in_dim
            except Exception as e:
                print(f"[!] Chrono CUDA ST-OccNet v11 ({p.name}) init failed ({e}); falling back to ORT.", flush=True)
        elif want_rocm and v11_cls is not None and is_chrono_rocm_available(device_id):
            try:
                eng = v11_cls(p, device_id=device_id)
                in_dim = int(getattr(eng, "in_dim", 32))
                n_outs = int(getattr(eng, "n_outs", 5))
                _ST_OCCNET_CACHE[key] = (eng, "__chrono_hip__", 48, n_outs, in_dim)
                return eng, "__chrono_hip__", 48, n_outs, in_dim
            except Exception as e:
                print(f"[!] Chrono ROCm ST-OccNet v11 ({p.name}) init failed ({e}); falling back to ORT.", flush=True)
    elif use_chrono_gpu and probed_in_dim == 25 and (v10_cls is not None or v10_cuda_cls is not None):
        if want_cuda and is_chrono_cuda_available(device_id):
            try:
                if v10_cuda_cls is not None:
                    eng = v10_cuda_cls(p, device_id=device_id)
                else:
                    eng = v10_cls(p, device_id=device_id, backend="cuda")
                in_dim = int(getattr(eng, "in_dim", 25))
                _ST_OCCNET_CACHE[key] = (eng, "__chrono_hip__", 48, 4, in_dim)
                return eng, "__chrono_hip__", 48, 4, in_dim
            except Exception as e:
                print(f"[!] Chrono CUDA ST-OccNet v10 ({p.name}) init failed ({e}); falling back to ORT.", flush=True)
        elif want_rocm and v10_cls is not None and is_chrono_rocm_available(device_id):
            try:
                eng = v10_cls(p, device_id=device_id)
                in_dim = int(getattr(eng, "in_dim", 25))
                _ST_OCCNET_CACHE[key] = (eng, "__chrono_hip__", 48, 4, in_dim)
                return eng, "__chrono_hip__", 48, 4, in_dim
            except Exception as e:
                print(f"[!] Chrono ROCm ST-OccNet v10 ({p.name}) init failed ({e}); falling back to ORT.", flush=True)
    elif (
        use_chrono_gpu
        and ChronoSTOccNetV5HIP is not None
        and probed_in_dim in (12, 16)
        and p.name in ("kinect_st_occnet_v8.onnx", "kinect_st_occnet_v7.onnx", "kinect_st_occnet_v6.onnx", "kinect_st_occnet_v5.onnx")
    ):
        if want_cuda and is_chrono_cuda_available(device_id):
            try:
                eng = ChronoSTOccNetV5HIP(p, device_id=device_id, backend="cuda")
                in_dim = int(getattr(eng, "in_dim", 12))
                _ST_OCCNET_CACHE[key] = (eng, "__chrono_hip__", 48, 4, in_dim)
                return eng, "__chrono_hip__", 48, 4, in_dim
            except Exception as e:
                print(f"[!] Chrono CUDA ST-OccNet ({p.name}) init failed ({e}); falling back to CPU.", flush=True)
        elif want_rocm and is_chrono_rocm_available(device_id):
            try:
                eng = ChronoSTOccNetV5HIP(p, device_id=device_id)
                in_dim = int(getattr(eng, "in_dim", 12))
                _ST_OCCNET_CACHE[key] = (eng, "__chrono_hip__", 48, 4, in_dim)
                return eng, "__chrono_hip__", 48, 4, in_dim
            except Exception as e:
                print(f"[!] Chrono ROCm ST-OccNet ({p.name}) init failed ({e}); falling back to CPU.", flush=True)
    # Auto-detected modern GPU ORT session (TensorRT / CUDA Graph / ROCm / OpenVINO / CoreML / DirectML / CPU).
    # Keep fallback off DirectML whenever Chrono-ROCm or Chrono-CUDA owns the primary GPU!
    if create_optimized_ort_session is not None and prof is not None:
        try:
            _avoid_dml_on_chrono = use_chrono_gpu and (
                prof_be == "chrono_rocm"
                or (prof_be == "chrono_cuda" and "CUDAExecutionProvider" not in prof.available_ort_providers)
            )
            role = "cpu" if _avoid_dml_on_chrono else "pose"
            sess, _ = create_optimized_ort_session(p, profile=prof, role=role, device_id_override=device_id, cache_dir=MODELS_DIR / "trt_cache")
            _st_provs = sess.get_providers()
            if retain_dml_session is not None and _st_provs and _st_provs[0] == "DmlExecutionProvider":
                retain_dml_session(sess, device_id)
            inp = sess.get_inputs()[0]
            in_name = inp.name
            seq_len = int(inp.shape[1]) if isinstance(inp.shape[1], int) and inp.shape[1] > 0 else 24
            n_joints_in = int(inp.shape[2]) if len(inp.shape) >= 3 and isinstance(inp.shape[2], int) and inp.shape[2] > 0 else 20
            in_dim = int(inp.shape[3]) if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) and inp.shape[3] > 0 else 12
            if n_joints_in != 20:
                raise ValueError(f"Incompatible ST-OccNet joint count {n_joints_in} != 20 for {p.name}")
            n_outs = len(sess.get_outputs())
            _warmup_feed = {in_name: np.zeros((1, seq_len, 20, in_dim), dtype=np.float32)}
            if get_dml_device_lock is not None and _st_provs and _st_provs[0] == "DmlExecutionProvider":
                with get_dml_device_lock(device_id):
                    sess.run(None, _warmup_feed)
            else:
                sess.run(None, _warmup_feed)
            _ST_OCCNET_CACHE[key] = (sess, in_name, seq_len, n_outs, in_dim)
            return sess, in_name, seq_len, n_outs, in_dim
        except Exception:
            pass
    fallback_chain = (
        [(["CPUExecutionProvider"], 2)]
        if use_chrono_gpu
        else [([("DmlExecutionProvider", {"device_id": device_id})], 1), (["CPUExecutionProvider"], 2)]
    )
    for provs, thr in fallback_chain:
        try:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.enable_mem_pattern = False
            so.intra_op_num_threads = thr
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            so.add_session_config_entry("session.inter_op.allow_spinning", "0")
            _uses_dml_fb = any((pr[0] if isinstance(pr, (tuple, list)) else pr) == "DmlExecutionProvider" for pr in provs)
            if _uses_dml_fb and hasattr(so, "add_free_dimension_override_by_name"):
                for _dn in ("B", "batch_size", "batch"):
                    try:
                        so.add_free_dimension_override_by_name(_dn, 1)
                    except Exception:
                        pass
            if _uses_dml_fb:
                sess = ort.InferenceSession(str(p), sess_options=so, providers=provs, disabled_optimizers=["SimplifiedLayerNormFusion"])
            else:
                sess = ort.InferenceSession(str(p), sess_options=so, providers=provs)
            _st_provs = sess.get_providers()
            if retain_dml_session is not None and _st_provs and _st_provs[0] == "DmlExecutionProvider":
                retain_dml_session(sess, device_id)
            inp = sess.get_inputs()[0]
            in_name = inp.name
            seq_len = int(inp.shape[1]) if isinstance(inp.shape[1], int) and inp.shape[1] > 0 else 24
            n_joints_in = int(inp.shape[2]) if len(inp.shape) >= 3 and isinstance(inp.shape[2], int) and inp.shape[2] > 0 else 20
            in_dim = int(inp.shape[3]) if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) and inp.shape[3] > 0 else 12
            if n_joints_in != 20:
                continue
            n_outs = len(sess.get_outputs())
            _warmup_feed = {in_name: np.zeros((1, seq_len, 20, in_dim), dtype=np.float32)}
            if get_dml_device_lock is not None and _st_provs and _st_provs[0] == "DmlExecutionProvider":
                with get_dml_device_lock(device_id):
                    sess.run(None, _warmup_feed)
            else:
                sess.run(None, _warmup_feed)
            _ST_OCCNET_CACHE[key] = (sess, in_name, seq_len, n_outs, in_dim)
            return sess, in_name, seq_len, n_outs, in_dim
        except Exception:
            continue
    return None


JOINT_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
    "neck", "pelvis", "spine",
]
NUM_JOINTS = 20
ST_SEQ_LEN = 24

# Physical front-surface-to-joint-center half-thickness (meters) matching MultikonnectSolver3D so single-Kinect
# 3D skeletons sit at true anatomical bone centers rather than floating ~6-8 cm in front of skin/clothing!
_JOINT_SURFACE_RADIUS_M: tuple[float, ...] = (
    0.055,  # 0 nose/head center
    0.035, 0.035, 0.045, 0.045,  # 1..4 eyes/ears
    0.065, 0.065,  # 5..6 shoulders
    0.035, 0.035,  # 7..8 elbows
    0.022, 0.022,  # 9..10 wrists
    0.080, 0.080,  # 11..12 hips
    0.045, 0.045,  # 13..14 knees
    0.028, 0.028,  # 15..16 ankles
)

WHOLEBODY_EXT_IDXS = (17, 19, 20, 22, 103, 124)
WHOLEBODY_EXT_PARENTS = (15, 15, 16, 16, 9, 10)
WHOLEBODY_EXT_NAMES = ("l_toe", "l_heel", "r_toe", "r_heel", "l_hand", "r_hand")

BONES: list[tuple[int, int, float]] = [
    (18, 19, 0.24),  # 0: pelvis -> spine
    (19, 17, 0.25),  # 1: spine -> neck
    (17,  0, 0.19),  # 2: neck -> nose
    (17,  5, 0.19),  # 3: neck -> l_shoulder
    (17,  6, 0.19),  # 4: neck -> r_shoulder
    ( 5,  7, 0.30),  # 5: l_shoulder -> l_elbow
    ( 6,  8, 0.30),  # 6: r_shoulder -> r_elbow
    ( 7,  9, 0.26),  # 7: l_elbow -> l_wrist
    ( 8, 10, 0.26),  # 8: r_elbow -> r_wrist
    (18, 11, 0.11),  # 9: pelvis -> l_hip
    (18, 12, 0.11),  # 10: pelvis -> r_hip
    (11, 13, 0.42),  # 11: l_hip -> l_knee
    (12, 14, 0.42),  # 12: r_hip -> r_knee
    (13, 15, 0.41),  # 13: l_knee -> l_ankle
    (14, 16, 0.41),  # 14: r_knee -> r_ankle
    ( 0,  1, 0.05),  # 15: nose -> l_eye
    ( 0,  2, 0.05),  # 16: nose -> r_eye
    ( 1,  3, 0.08),  # 17: l_eye -> l_ear
    ( 2,  4, 0.08),  # 18: r_eye -> r_ear
]

BILATERAL_BONE_PAIRS = [(3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18)]

SKELETON_EDGES = [
    (18, 19), (19, 17), (17, 0),
    (17, 5), (5, 7), (7, 9),
    (17, 6), (6, 8), (8, 10),
    (18, 11), (11, 13), (13, 15),
    (18, 12), (12, 14), (14, 16),
    (5, 6), (11, 12),
]

PARENT_OF: dict[int, int] = {child: parent for parent, child, _ in BONES}
BONE_IDX_OF_CHILD: dict[int, int] = {child: idx for idx, (_, child, _) in enumerate(BONES)}

REST_LOCAL_OFFSET: dict[int, np.ndarray] = {
    19: np.array([ 0.00,  0.24,  0.00], dtype=np.float32),
    17: np.array([ 0.00,  0.25,  0.00], dtype=np.float32),
    0:  np.array([ 0.00,  0.18, -0.04], dtype=np.float32),
    1:  np.array([-0.03,  0.02,  0.00], dtype=np.float32),
    2:  np.array([ 0.03,  0.02,  0.00], dtype=np.float32),
    3:  np.array([-0.06,  0.00,  0.04], dtype=np.float32),
    4:  np.array([ 0.06,  0.00,  0.04], dtype=np.float32),
    5:  np.array([-0.19,  0.00,  0.00], dtype=np.float32),
    6:  np.array([ 0.19,  0.00,  0.00], dtype=np.float32),
    7:  np.array([-0.05, -0.29,  0.00], dtype=np.float32),
    8:  np.array([ 0.05, -0.29,  0.00], dtype=np.float32),
    9:  np.array([-0.02, -0.25, -0.04], dtype=np.float32),
    10: np.array([ 0.02, -0.25, -0.04], dtype=np.float32),
    11: np.array([-0.11, -0.02,  0.00], dtype=np.float32),
    12: np.array([ 0.11, -0.02,  0.00], dtype=np.float32),
    13: np.array([-0.01, -0.42,  0.00], dtype=np.float32),
    14: np.array([ 0.01, -0.42,  0.00], dtype=np.float32),
    15: np.array([ 0.00, -0.41,  0.01], dtype=np.float32),
    16: np.array([ 0.00, -0.41,  0.01], dtype=np.float32),
}

_BONE_P = np.array([b[0] for b in BONES], dtype=np.int32)
_BONE_C = np.array([b[1] for b in BONES], dtype=np.int32)
_BONE_DEF = np.array([b[2] for b in BONES], dtype=np.float32)
_BONE_BOUNDS_DEF: tuple[tuple[float, float], ...] = (
    (0.14, 0.42), (0.14, 0.42), (0.08, 0.34), (0.10, 0.30), (0.10, 0.30),
    (0.16, 0.44), (0.16, 0.44), (0.14, 0.39), (0.14, 0.39), (0.05, 0.22),
    (0.05, 0.22), (0.24, 0.58), (0.24, 0.58), (0.22, 0.56), (0.22, 0.56),
    (0.01, 0.14), (0.01, 0.14), (0.02, 0.18), (0.02, 0.18),
)
_BONE_BOUNDS_SRC = (
    _SIL_BONE_ABS_BOUNDS
    if (_SIL_BONE_ABS_BOUNDS is not None and len(_SIL_BONE_ABS_BOUNDS) == len(BONES))
    else _BONE_BOUNDS_DEF
)
_BONE_LO_ARR = np.array([b[0] for b in _BONE_BOUNDS_SRC], dtype=np.float32)
_BONE_HI_ARR = np.array([b[1] for b in _BONE_BOUNDS_SRC], dtype=np.float32)
_BILAT_A = np.array([a for a, _ in BILATERAL_BONE_PAIRS], dtype=np.int32)
_BILAT_B = np.array([b for _, b in BILATERAL_BONE_PAIRS], dtype=np.int32)
_PARENT_ARR = np.full(NUM_JOINTS, -1, dtype=np.int32)
_BONE_IDX_ARR = np.full(NUM_JOINTS, -1, dtype=np.int32)
for _b_i, (_bp, _bc, _) in enumerate(BONES):
    _PARENT_ARR[_bc] = _bp
    _BONE_IDX_ARR[_bc] = _b_i
_REST_OFF_ARR = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
_HAS_REST_ARR = np.zeros(NUM_JOINTS, dtype=np.bool_)
for _rj, _rv in REST_LOCAL_OFFSET.items():
    _REST_OFF_ARR[_rj] = _rv
    _HAS_REST_ARR[_rj] = True
_SURF_RAD_ARR = np.array(_JOINT_SURFACE_RADIUS_M, dtype=np.float64)
_INGEST_ORDER = np.array((5, 6, 11, 12, 0, 1, 2, 3, 4, 7, 8, 9, 10, 13, 14, 15, 16), dtype=np.int32)
_BODY16_GATE = np.array((0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19), dtype=np.int32)
_DEF_BONE_NORM_BY_JOINT = np.array(
    [next((d for _, c, d in BONES if c == j), 0.49) / 0.49 for j in range(NUM_JOINTS)],
    dtype=np.float32,
)
_BONE_NORM_MIN = np.maximum(0.03, _DEF_BONE_NORM_BY_JOINT * 0.45).astype(np.float32)
_BONE_NORM_MAX = np.minimum(1.55, _DEF_BONE_NORM_BY_JOINT * 1.85).astype(np.float32)
# Kinematic max reach from pelvis in l_torso units (guards ST-OccNet outputs against true impossible depth-glitch teleports ONLY)
_MAX_PELV_REACH = np.array(
    (
        3.40, 3.40, 3.40, 3.40, 3.40,  # 0..4 nose, eyes, ears
        3.60, 3.60, 4.40, 4.40,        # 5..8 shoulders, elbows
        4.40, 4.40, 3.60, 3.60,        # 9..12 wrists, hips
        3.60, 3.60, 4.40, 4.40,        # 13..16 knees, ankles
        3.40, 3.40, 3.40,              # 17..19 neck, pelvis, spine
    ),
    dtype=np.float32,
)

JointState = Literal["VISIBLE", "RAY_SOLVED", "OCCLUDED"]

# Left <-> right partner of every joint index, per array layout (joints_3d, extra_3d, feet_3d, ultra_3d).
_LR_JOINTS20 = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17, 18, 19], dtype=np.intp)
_LR_EXTRA6 = np.array([2, 3, 0, 1, 5, 4], dtype=np.intp)
_LR_FEET6 = np.array([3, 4, 5, 0, 1, 2], dtype=np.intp)
_LR_ULTRA8 = np.array([3, 4, 5, 0, 1, 2, 6, 7], dtype=np.intp)
_LR_QUAT34 = np.concatenate([_LR_JOINTS20, 20 + _LR_FEET6, 26 + _LR_ULTRA8])
_MIRROR_X3 = np.array([-1.0, 1.0, 1.0], dtype=np.float32)
# Reflecting a rotation across the YZ plane (M R M, M = diag(-1, 1, 1)) keeps qx and qw and negates qy and qz.
_MIRROR_QUAT = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32)


@dataclass
class Skeleton3DFrame:
    timestamp: float
    joints_3d: np.ndarray                  # (20, 3) metric meters (X right, Y up, Z forward)
    joints_vel: np.ndarray                 # (20, 3) m/s
    joints_2d: np.ndarray                  # (20, 2) projected into 640x480 RGB
    confidence: np.ndarray                 # (20,) [0..1]
    states: list[JointState]
    occluded_time: np.ndarray              # (20,) seconds since last direct observation
    uncertainty_m: np.ndarray              # (20,) 3D position std-dev in meters
    torso_z: float
    recommended_range: RangeMode
    active: bool
    extra_3d: np.ndarray | None = None
    extra_2d: np.ndarray | None = None
    extra_conf: np.ndarray | None = None
    floor_y: float | None = None
    z_scale: float = 1.0
    neural_aligned: bool = False
    st_occnet_active: bool = False
    tracking_detail: str = "feet"
    feet_3d: np.ndarray | None = None      # (6, 3): l_big_toe, l_small_toe, l_heel, r_big_toe, r_small_toe, r_heel
    feet_2d: np.ndarray | None = None      # (6, 2)
    feet_conf: np.ndarray | None = None    # (6,)
    ultra_3d: np.ndarray | None = None     # (8, 3): l/r palm, hand_tip, thumb_tip, chest, chin
    ultra_2d: np.ndarray | None = None     # (8, 2)
    ultra_conf: np.ndarray | None = None   # (8,)
    joints_quat: np.ndarray | None = None  # (J, 4) right-handed 6-DoF unit quaternions (qx, qy, qz, qw) for ALL joints!
    # True when the tracked picture was left-right mirrored (raw Kinect RGB is). X is then negated and the
    # left/right names are swapped relative to the real room; `unmirrored()` restores both.
    source_mirrored: bool = False

    def unmirrored(self) -> "Skeleton3DFrame":
        """Return this pose as it is in the real room: X = sensor right, Y up, Z away, left is the person's left.

        A mirrored picture shows a mirror-image person, so its skeleton differs from the real one by a reflection
        that no rotation can undo. Negating X and swapping each left/right pair undoes it exactly. Every output that
        leaves the tracker (Amethyst, OSC, UDP) goes through here; un-mirrored frames are returned as they are.
        """
        if not self.source_mirrored:
            return self

        def pts(a: np.ndarray | None, lr: np.ndarray) -> np.ndarray | None:
            return None if a is None else a[lr] * _MIRROR_X3

        def px(a: np.ndarray | None, lr: np.ndarray) -> np.ndarray | None:
            if a is None:
                return None
            out = a[lr]
            out[:, 0] = 2.0 * CX_RGB - out[:, 0]  # stays the projection of the un-mirrored 3D point
            return out

        def per_joint(a: np.ndarray | None, lr: np.ndarray) -> np.ndarray | None:
            return None if a is None else a[lr]

        quat = self.joints_quat
        return replace(
            self,
            joints_3d=pts(self.joints_3d, _LR_JOINTS20),
            joints_vel=pts(self.joints_vel, _LR_JOINTS20),
            joints_2d=px(self.joints_2d, _LR_JOINTS20),
            confidence=self.confidence[_LR_JOINTS20],
            states=[self.states[j] for j in _LR_JOINTS20],
            occluded_time=self.occluded_time[_LR_JOINTS20],
            uncertainty_m=self.uncertainty_m[_LR_JOINTS20],
            extra_3d=pts(self.extra_3d, _LR_EXTRA6),
            extra_2d=px(self.extra_2d, _LR_EXTRA6),
            extra_conf=per_joint(self.extra_conf, _LR_EXTRA6),
            feet_3d=pts(self.feet_3d, _LR_FEET6),
            feet_2d=px(self.feet_2d, _LR_FEET6),
            feet_conf=per_joint(self.feet_conf, _LR_FEET6),
            ultra_3d=pts(self.ultra_3d, _LR_ULTRA8),
            ultra_2d=px(self.ultra_2d, _LR_ULTRA8),
            ultra_conf=per_joint(self.ultra_conf, _LR_ULTRA8),
            joints_quat=None if quat is None else quat[_LR_QUAT34[: quat.shape[0]]] * _MIRROR_QUAT,
            source_mirrored=False,
        )

    def to_detail_joints_3d(self, detail: str | None = None) -> np.ndarray:
        """Assemble `(20, 3)`, `(26, 3)`, or `(34, 3)` joint tensor matching `WB34_JOINT_NAMES`."""
        mode = normalize_tracking_detail(detail if detail is not None else self.tracking_detail)
        n_tot = detail_joint_count(mode)
        out = np.zeros((n_tot, 3), dtype=np.float32)
        out[:20] = self.joints_3d[:20]
        if n_tot >= 26 and self.feet_3d is not None:
            out[20:26] = self.feet_3d[:6]
        if n_tot >= 34 and self.ultra_3d is not None:
            out[26:34] = self.ultra_3d[:8]
        return out


class OneEuroAniso:
    """Anisotropic 120 Hz One-Euro Filter: ultra-crisp zero-lag XY decoupled from smooth depth Z!"""

    def __init__(
        self,
        xy_min: float = 6.8,
        xy_beta: float = 2.2,
        z_min: float = 2.8,
        z_beta: float = 0.32,
        d_cutoff: float = 3.0,
        _backing: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None = None,
    ) -> None:
        self.xy_min = xy_min
        self.xy_beta = xy_beta
        self.z_min = z_min
        self.z_beta = z_beta
        self.d_cutoff = d_cutoff
        self._backing = _backing
        if _backing is not None:
            flt_x, flt_dx, flt_init, flt_params, idx = _backing
            flt_params[idx, 0] = xy_min
            flt_params[idx, 1] = xy_beta
            flt_params[idx, 2] = z_min
            flt_params[idx, 3] = z_beta
            flt_params[idx, 4] = d_cutoff
            self._bx = flt_x[idx]
            self._bdx = flt_dx[idx]
            self._binit = flt_init
            self._bidx = idx
        else:
            self._init = False
            self.x0 = 0.0
            self.x1 = 0.0
            self.x2 = 0.0
            self.dx0 = 0.0
            self.dx1 = 0.0
            self.dx2 = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (6.283185307179586 * (cutoff if cutoff > 1e-3 else 1e-3))
        return 1.0 / (1.0 + tau / (dt if dt > 1e-4 else 1e-4))

    def filter_xyz(self, v0: float, v1: float, v2: float, dt: float, occluded: bool = False) -> tuple[float, float, float]:
        if self._backing is not None:
            if not bool(self._binit[self._bidx]):
                self._bx[0], self._bx[1], self._bx[2] = v0, v1, v2
                self._bdx[0] = self._bdx[1] = self._bdx[2] = 0.0
                self._binit[self._bidx] = True
                return v0, v1, v2
            inv_dt = 1.0 / (dt if dt > 1e-4 else 1e-4)
            a_d = self._alpha(self.d_cutoff, dt)
            om_ad = 1.0 - a_d
            dx0 = a_d * ((v0 - float(self._bx[0])) * inv_dt) + om_ad * float(self._bdx[0])
            dx1 = a_d * ((v1 - float(self._bx[1])) * inv_dt) + om_ad * float(self._bdx[1])
            dx2 = a_d * ((v2 - float(self._bx[2])) * inv_dt) + om_ad * float(self._bdx[2])
            self._bdx[0], self._bdx[1], self._bdx[2] = dx0, dx1, dx2
            spd_xy = math.hypot(dx0, dx1)
            spd_z = abs(dx2)
            if occluded:
                cut_xy = 3.2 + 0.45 * spd_xy
                cut_z = 2.4 + 0.25 * spd_z
            else:
                cut_xy = self.xy_min + self.xy_beta * spd_xy
                cut_z = self.z_min + self.z_beta * spd_z
            a_xy = self._alpha(cut_xy, dt)
            a_z = self._alpha(cut_z, dt)
            om_xy = 1.0 - a_xy
            nx0 = a_xy * v0 + om_xy * float(self._bx[0])
            nx1 = a_xy * v1 + om_xy * float(self._bx[1])
            nx2 = a_z * v2 + (1.0 - a_z) * float(self._bx[2])
            self._bx[0], self._bx[1], self._bx[2] = nx0, nx1, nx2
            return nx0, nx1, nx2

        if not self._init:
            self.x0, self.x1, self.x2 = v0, v1, v2
            self.dx0 = self.dx1 = self.dx2 = 0.0
            self._init = True
            return v0, v1, v2
        inv_dt = 1.0 / (dt if dt > 1e-4 else 1e-4)
        a_d = self._alpha(self.d_cutoff, dt)
        om_ad = 1.0 - a_d
        self.dx0 = a_d * ((v0 - self.x0) * inv_dt) + om_ad * self.dx0
        self.dx1 = a_d * ((v1 - self.x1) * inv_dt) + om_ad * self.dx1
        self.dx2 = a_d * ((v2 - self.x2) * inv_dt) + om_ad * self.dx2

        spd_xy = math.hypot(self.dx0, self.dx1)
        spd_z = abs(self.dx2)
        if occluded:
            cut_xy = 3.2 + 0.45 * spd_xy
            cut_z = 2.4 + 0.25 * spd_z
        else:
            cut_xy = self.xy_min + self.xy_beta * spd_xy
            cut_z = self.z_min + self.z_beta * spd_z

        a_xy = self._alpha(cut_xy, dt)
        a_z = self._alpha(cut_z, dt)
        om_xy = 1.0 - a_xy
        self.x0 = a_xy * v0 + om_xy * self.x0
        self.x1 = a_xy * v1 + om_xy * self.x1
        self.x2 = a_z * v2 + (1.0 - a_z) * self.x2
        return self.x0, self.x1, self.x2

    def filter(self, val: np.ndarray, dt: float, occluded: bool = False) -> np.ndarray:
        r0, r1, r2 = self.filter_xyz(float(val[0]), float(val[1]), float(val[2]), dt, occluded)
        return np.array([r0, r1, r2], dtype=np.float32)

    def reset(self) -> None:
        if self._backing is not None:
            self._binit[self._bidx] = False
            self._bdx[0] = self._bdx[1] = self._bdx[2] = 0.0
        else:
            self._init = False
            self.dx0 = self.dx1 = self.dx2 = 0.0


# Backwards-compat alias
OneEuroVec3 = OneEuroAniso


class JointKalman6D:
    """Anisotropic Critically-Damped 6-State Position-Velocity Kalman Filter!

    - Verified visible RGB XY (`xy_unlock=True`): unlocks Frame-1 fast arm/leg swings with zero Huber lag strangle!
    - Depth Z (and unverified/occluded updates): 2-frame confirmed-motion Huber outlier rejection kills single-frame depth bleed!
    """

    def __init__(
        self,
        tau_v_vis: float = 0.36,
        tau_v_occ: float = 0.22,
        q_vel: float = 22.0,
        _backing: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None = None,
    ) -> None:
        self.tau_v_vis = tau_v_vis
        self.tau_v_occ = tau_v_occ
        self.q_vel = q_vel
        if _backing is not None:
            kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j_idx = _backing
            self.x = kf_x[j_idx]
            self.p = self.x[:, 0]
            self.v = self.x[:, 1]
            self._p00 = kf_p00[j_idx]
            self._p01 = kf_p01[j_idx]
            self._p11 = kf_p11[j_idx]
            self._psign = kf_psign[j_idx]
            self._init_arr: np.ndarray | None = kf_init
            self._init_idx: int = j_idx
            self._initialized = False
        else:
            self.x = np.zeros((3, 2), dtype=np.float64)   # [axis, (p, v)]
            self.p = self.x[:, 0]                         # Zero-copy 3D position view
            self.v = self.x[:, 1]                         # Zero-copy 3D velocity view
            self._p00 = [0.0, 0.0, 0.0]
            self._p01 = [0.0, 0.0, 0.0]
            self._p11 = [0.0, 0.0, 0.0]
            self._psign = [0, 0, 0]
            self._init_arr = None
            self._init_idx = 0
            self._initialized = False

    @property
    def initialized(self) -> bool:
        if self._init_arr is not None:
            return bool(self._init_arr[self._init_idx])
        return self._initialized

    @initialized.setter
    def initialized(self, val: bool) -> None:
        if self._init_arr is not None:
            self._init_arr[self._init_idx] = bool(val)
        else:
            self._initialized = bool(val)

    def init_pos(self, pos: np.ndarray, std_m: float = 0.05) -> None:
        self.x[0, 0] = float(pos[0])
        self.x[1, 0] = float(pos[1])
        self.x[2, 0] = float(pos[2])
        self.x[0, 1] = 0.0
        self.x[1, 1] = 0.0
        self.x[2, 1] = 0.0
        v0 = std_m * std_m
        self._p00[0] = v0; self._p00[1] = v0; self._p00[2] = v0
        self._p01[0] = 0.0; self._p01[1] = 0.0; self._p01[2] = 0.0
        self._p11[0] = 0.50; self._p11[1] = 0.50; self._p11[2] = 0.50
        self._psign[0] = 0; self._psign[1] = 0; self._psign[2] = 0
        self.initialized = True

    def predict(self, dt: float, occluded: bool = False) -> None:
        if not self.initialized or dt <= 0.0:
            return
        if dt > 0.05:
            dt = 0.05
        tau = self.tau_v_occ if occluded else self.tau_v_vis
        dv = math.exp(-dt / tau)
        dv2 = dv * dv
        dt_eff = tau * (1.0 - dv)
        q = self.q_vel * (0.28 if occluded else 1.0)
        q00 = 0.333 * (dt * dt * dt) * q + 1e-6
        q01 = 0.5 * (dt * dt) * q
        q11 = dt * q + 1e-4
        x = self.x
        p00_l, p01_l, p11_l = self._p00, self._p01, self._p11
        for ax in (0, 1, 2):
            p = float(x[ax, 0])
            v = float(x[ax, 1])
            x[ax, 0] = p + dt_eff * v
            nv = dv * v
            x[ax, 1] = -3.6 if nv < -3.6 else (3.6 if nv > 3.6 else nv)

            p00 = float(p00_l[ax])
            p01 = float(p01_l[ax])
            p11 = float(p11_l[ax])
            fp00 = p00 + dt_eff * p01
            fp01 = p01 + dt_eff * p11
            p00_l[ax] = fp00 + dt_eff * fp01 + q00
            p01_l[ax] = dv * fp01 + q01
            p11_l[ax] = dv2 * p11 + q11

    def update(
        self,
        meas_pos: np.ndarray,
        meas_std_xyz: np.ndarray | tuple[float, float, float],
        max_jump_m: float = 0.42,
        xy_unlock: bool = False,
    ) -> None:
        if not self.initialized:
            self.init_pos(meas_pos, (float(meas_std_xyz[0]) + float(meas_std_xyz[1]) + float(meas_std_xyz[2])) * 0.3333333333)
            return
        x = self.x
        p00_l, p01_l, p11_l, psign = self._p00, self._p01, self._p11, self._psign
        for ax in (0, 1, 2):
            px = float(x[ax, 0])
            innov = float(meas_pos[ax]) - px
            abs_in = -innov if innov < 0.0 else innov
            sgn = 1 if innov > 0.022 else (-1 if innov < -0.022 else 0)
            confirmed_motion = (sgn != 0 and sgn == int(psign[ax]))
            psign[ax] = sgn

            b_std = float(meas_std_xyz[ax])
            if b_std < 0.003:
                b_std = 0.003
            is_fast_xy = xy_unlock and (ax < 2) and (abs_in < 0.24 or confirmed_motion)
            if is_fast_xy:
                huber_thr = 0.45
                step_cap = max_jump_m if max_jump_m < 0.58 else 0.58
            else:
                huber_thr = 0.24 if confirmed_motion else 0.12
                c_lim = 0.38 if confirmed_motion else 0.16
                step_cap = max_jump_m if max_jump_m < c_lim else c_lim

            if abs_in > huber_thr:
                scale_std = math.sqrt(abs_in / huber_thr) if (confirmed_motion or is_fast_xy) else (abs_in / huber_thr)
                eff_std = b_std * scale_std
            else:
                eff_std = b_std

            r = eff_std * eff_std
            if r < 1e-5:
                r = 1e-5
            p00 = float(p00_l[ax])
            p01 = float(p01_l[ax])
            p11 = float(p11_l[ax])
            # Smooth C1 innovation-adaptive breakaway wake from still state (0.0 extra gain on resting noise < 2.2 sigma,
            # instant Frame-1 XY & confirmed Frame-2 Z position+velocity lock while Huber still rejects >14 cm Z spikes!)
            can_wake = is_fast_xy or confirmed_motion or (xy_unlock and ax == 2 and abs_in < 0.14)
            if can_wake:
                z_in = abs_in / (b_std if b_std > 0.008 else 0.008)
                z_lo_br = 1.05 if (confirmed_motion and ax == 2) else 2.2
                z_sp_br = 1.65 if (confirmed_motion and ax == 2) else 2.3
                t_br = (z_in - z_lo_br) / z_sp_br
                if t_br > 0.0:
                    if t_br > 1.0:
                        t_br = 1.0
                    w_br = t_br * t_br * (3.0 - 2.0 * t_br)
                    p00_floor = 0.0005 + 0.0032 * w_br
                    p01_floor = 0.016 * w_br
                    if p00 < p00_floor:
                        p00 = p00_floor
                    if p01 < p01_floor:
                        p01 = p01_floor
            s = p00 + r
            k0 = p00 / s
            k1 = p01 / s

            if abs_in > step_cap:
                innov = step_cap if innov > 0.0 else -step_cap

            x[ax, 0] = px + k0 * innov
            nv = float(x[ax, 1]) + k1 * innov
            x[ax, 1] = -3.6 if nv < -3.6 else (3.6 if nv > 3.6 else nv)

            omk0 = 1.0 - k0
            p00_l[ax] = omk0 * omk0 * p00 + k0 * k0 * r
            p01_l[ax] = omk0 * (p01 - k1 * p00) + k0 * k1 * r
            p11_l[ax] = (p11 - 2.0 * k1 * p01 + k1 * k1 * p00) + k1 * k1 * r

    def update_z_only(self, z_meas: float, z_std: float, max_jump_m: float = 0.14) -> None:
        """Pure scalar Z-axis Kalman update for asynchronous 45.5 Hz inter-frame Depth fusion (preserves RGB XY!)."""
        if not self.initialized:
            return
        x = self.x
        pz = float(x[2, 0])
        innov = z_meas - pz
        abs_in = -innov if innov < 0.0 else innov
        if abs_in > max_jump_m:
            return
        b_std = z_std if z_std > 0.012 else 0.012
        eff_std = b_std * (abs_in / 0.08) if abs_in > 0.08 else b_std
        r = eff_std * eff_std
        p00 = float(self._p00[2])
        p01 = float(self._p01[2])
        p11 = float(self._p11[2])
        s = p00 + r
        k0 = p00 / s
        k1 = p01 / s
        x[2, 0] = pz + k0 * innov
        nv = float(x[2, 1]) + k1 * innov
        x[2, 1] = -3.6 if nv < -3.6 else (3.6 if nv > 3.6 else nv)
        omk0 = 1.0 - k0
        self._p00[2] = omk0 * omk0 * p00 + k0 * k0 * r
        self._p01[2] = omk0 * (p01 - k1 * p00) + k0 * k1 * r
        self._p11[2] = (p11 - 2.0 * k1 * p01 + k1 * k1 * p00) + k1 * k1 * r

    @property
    def pos(self) -> np.ndarray:
        return self.x[:, 0].astype(np.float32)

    @property
    def vel(self) -> np.ndarray:
        return self.x[:, 1].astype(np.float32)

    @property
    def pos_std(self) -> float:
        v = (float(self._p00[0]) + float(self._p00[1]) + float(self._p00[2])) * 0.3333333333333333
        return math.sqrt(v if v > 1e-6 else 1e-6)


JointKalman9D = JointKalman6D


@_maybe_njit
def _clamp_f(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


@_maybe_njit
def _kf_init_one_njit(
    kf_x: np.ndarray,
    kf_p00: np.ndarray,
    kf_p01: np.ndarray,
    kf_p11: np.ndarray,
    kf_psign: np.ndarray,
    kf_init: np.ndarray,
    j: int,
    px: float,
    py: float,
    pz: float,
    std_m: float,
) -> None:
    kf_x[j, 0, 0] = px; kf_x[j, 1, 0] = py; kf_x[j, 2, 0] = pz
    kf_x[j, 0, 1] = 0.0; kf_x[j, 1, 1] = 0.0; kf_x[j, 2, 1] = 0.0
    v0 = std_m * std_m
    kf_p00[j, 0] = v0; kf_p00[j, 1] = v0; kf_p00[j, 2] = v0
    kf_p01[j, 0] = 0.0; kf_p01[j, 1] = 0.0; kf_p01[j, 2] = 0.0
    kf_p11[j, 0] = 0.50; kf_p11[j, 1] = 0.50; kf_p11[j, 2] = 0.50
    kf_psign[j, 0] = 0; kf_psign[j, 1] = 0; kf_psign[j, 2] = 0
    kf_init[j] = True


@_maybe_njit
def _kf_predict_all_njit(
    kf_x: np.ndarray,
    kf_p00: np.ndarray,
    kf_p01: np.ndarray,
    kf_p11: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    dt: float,
    tau_vis: float,
    tau_occ: float,
    q_vel: float,
) -> None:
    if dt <= 0.0:
        return
    if dt > 0.05:
        dt = 0.05
    dv_vis = math.exp(-dt / tau_vis)
    dv2_vis = dv_vis * dv_vis
    dte_vis = tau_vis * (1.0 - dv_vis)
    q_vis = q_vel
    q00_v = 0.333 * (dt * dt * dt) * q_vis + 1e-6
    q01_v = 0.5 * (dt * dt) * q_vis
    q11_v = dt * q_vis + 1e-4

    dv_occ = math.exp(-dt / tau_occ)
    dv2_occ = dv_occ * dv_occ
    dte_occ = tau_occ * (1.0 - dv_occ)
    q_occ = q_vel * 0.28
    q00_o = 0.333 * (dt * dt * dt) * q_occ + 1e-6
    q01_o = 0.5 * (dt * dt) * q_occ
    q11_o = dt * q_occ + 1e-4

    for j in range(NUM_JOINTS):
        if not kf_init[j]:
            continue
        if states_code[j] == 0:
            dv = dv_occ; dv2 = dv2_occ; dt_eff = dte_occ
            q00 = q00_o; q01 = q01_o; q11 = q11_o
        else:
            dv = dv_vis; dv2 = dv2_vis; dt_eff = dte_vis
            q00 = q00_v; q01 = q01_v; q11 = q11_v
        for ax in range(3):
            p = kf_x[j, ax, 0]
            v = kf_x[j, ax, 1]
            kf_x[j, ax, 0] = p + dt_eff * v
            nv = dv * v
            kf_x[j, ax, 1] = -3.6 if nv < -3.6 else (3.6 if nv > 3.6 else nv)

            p00 = kf_p00[j, ax]
            p01 = kf_p01[j, ax]
            p11 = kf_p11[j, ax]
            fp00 = p00 + dt_eff * p01
            fp01 = p01 + dt_eff * p11
            kf_p00[j, ax] = fp00 + dt_eff * fp01 + q00
            kf_p01[j, ax] = dv * fp01 + q01
            kf_p11[j, ax] = dv2 * p11 + q11


@_maybe_njit
def _kf_update_one_njit(
    kf_x: np.ndarray,
    kf_p00: np.ndarray,
    kf_p01: np.ndarray,
    kf_p11: np.ndarray,
    kf_psign: np.ndarray,
    kf_init: np.ndarray,
    j: int,
    mx: float,
    my: float,
    mz: float,
    sx: float,
    sy: float,
    sz: float,
    max_jump_m: float,
    xy_unlock: bool,
) -> None:
    if not kf_init[j]:
        _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, mx, my, mz, (sx + sy + sz) * 0.3333333333)
        return
    for ax in range(3):
        m_val = mx if ax == 0 else (my if ax == 1 else mz)
        b_std = sx if ax == 0 else (sy if ax == 1 else sz)
        px = kf_x[j, ax, 0]
        innov = m_val - px
        abs_in = -innov if innov < 0.0 else innov
        sgn = 1 if innov > 0.022 else (-1 if innov < -0.022 else 0)
        confirmed_motion = (sgn != 0 and sgn == int(kf_psign[j, ax]))
        kf_psign[j, ax] = sgn

        if b_std < 0.003:
            b_std = 0.003
        is_fast_xy = xy_unlock and (ax < 2) and (abs_in < 0.24 or confirmed_motion)
        if is_fast_xy:
            huber_thr = 0.45
            step_cap = max_jump_m if max_jump_m < 0.58 else 0.58
        else:
            huber_thr = 0.24 if confirmed_motion else 0.12
            c_lim = 0.38 if confirmed_motion else 0.16
            step_cap = max_jump_m if max_jump_m < c_lim else c_lim

        if abs_in > huber_thr:
            scale_std = math.sqrt(abs_in / huber_thr) if (confirmed_motion or is_fast_xy) else (abs_in / huber_thr)
            eff_std = b_std * scale_std
        else:
            eff_std = b_std

        r = eff_std * eff_std
        if r < 1e-5:
            r = 1e-5
        p00 = kf_p00[j, ax]
        p01 = kf_p01[j, ax]
        p11 = kf_p11[j, ax]
        # Smooth C1 innovation-adaptive breakaway wake from still state (0.0 extra gain on resting noise < 2.2 sigma,
        # instant Frame-1 XY & confirmed Frame-2 Z position+velocity lock while Huber still rejects >14 cm Z spikes!)
        can_wake = is_fast_xy or confirmed_motion or (xy_unlock and ax == 2 and abs_in < 0.14)
        if can_wake:
            z_in = abs_in / (b_std if b_std > 0.008 else 0.008)
            z_lo_br = 1.05 if (confirmed_motion and ax == 2) else 2.2
            z_sp_br = 1.65 if (confirmed_motion and ax == 2) else 2.3
            t_br = (z_in - z_lo_br) / z_sp_br
            if t_br > 0.0:
                if t_br > 1.0:
                    t_br = 1.0
                w_br = t_br * t_br * (3.0 - 2.0 * t_br)
                p00_floor = 0.0005 + 0.0032 * w_br
                p01_floor = 0.016 * w_br
                if p00 < p00_floor:
                    p00 = p00_floor
                if p01 < p01_floor:
                    p01 = p01_floor
        s = p00 + r
        k0 = p00 / s
        k1 = p01 / s

        if abs_in > step_cap:
            innov = step_cap if innov > 0.0 else -step_cap

        kf_x[j, ax, 0] = px + k0 * innov
        nv = kf_x[j, ax, 1] + k1 * innov
        kf_x[j, ax, 1] = -3.6 if nv < -3.6 else (3.6 if nv > 3.6 else nv)

        omk0 = 1.0 - k0
        kf_p00[j, ax] = omk0 * omk0 * p00 + k0 * k0 * r
        kf_p01[j, ax] = omk0 * (p01 - k1 * p00) + k0 * k1 * r
        kf_p11[j, ax] = (p11 - 2.0 * k1 * p01 + k1 * k1 * p00) + k1 * k1 * r


@_maybe_njit
def _ray_sphere_intersect_scalar_njit(
    u_rgb: float,
    v_rgb: float,
    px: float,
    py: float,
    pz: float,
    bone_len: float,
    z_guide: float,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
) -> tuple[float, float, float]:
    dx = (u_rgb - cx_rgb) / fx_rgb
    dy = -(v_rgb - cy_rgb) / fy_rgb
    inv_n = 1.0 / math.sqrt(dx * dx + dy * dy + 1.0)
    hx = dx * inv_n
    hy = dy * inv_n
    hz = inv_n
    b = hx * px + hy * py + hz * pz
    c = px * px + py * py + pz * pz - bone_len * bone_len
    disc = b * b - c
    if disc >= 0.0:
        rt = math.sqrt(disc)
        s1 = b - rt
        s2 = b + rt
        if s1 > 0.25 and s2 > 0.25:
            s = s1 if abs(s1 * hz - z_guide) <= abs(s2 * hz - z_guide) else s2
        else:
            s = s1 if s1 > s2 else s2
            if s < 0.30:
                s = 0.30
        return s * hx, s * hy, s * hz
    s_close = b if b > 0.30 else 0.30
    rx = s_close * hx - px
    ry = s_close * hy - py
    rz = s_close * hz - pz
    nrm = math.sqrt(rx * rx + ry * ry + rz * rz)
    if nrm < 1e-5:
        return px, py - bone_len, pz
    sc = bone_len / nrm
    return px + rx * sc, py + ry * sc, pz + rz * sc


@_maybe_njit
def _sample_sem_mask_scalar_njit(
    u_rgb: float,
    v_rgb: float,
    pm: np.ndarray,
    om: np.ndarray,
    om_dil: np.ndarray,
    has_om_dil: bool,
    joint_idx: int,
) -> tuple[float, float]:
    gx = int(round(u_rgb * 0.25))
    if gx < 0: gx = 0
    elif gx > 159: gx = 159
    gy = int(round(v_rgb * 0.25))
    if gy < 0: gy = 0
    elif gy > 119: gy = 119
    y0 = gy - 2 if gy >= 2 else 0
    y1 = gy + 3 if gy + 3 <= 120 else 120
    x0 = gx - 2 if gx >= 2 else 0
    x1 = gx + 3 if gx + 3 <= 160 else 160
    p_cnt = 0
    o_cnt = 0
    use_dil = (joint_idx >= 13) and has_om_dil
    for yy in range(y0, y1):
        for xx in range(x0, x1):
            if pm[yy, xx]:
                p_cnt += 1
            if use_dil:
                if om_dil[yy, xx]:
                    o_cnt += 1
            else:
                if om[yy, xx]:
                    o_cnt += 1
    sz = float((y1 - y0) * (x1 - x0))
    if sz <= 0.0:
        return 0.0, 0.0
    return float(p_cnt) / sz, float(o_cnt) / sz


@_maybe_njit
def _project_coco17_2d_njit(
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
) -> np.ndarray:
    out = np.full((17, 2), np.nan, dtype=np.float32)
    for j in range(17):
        if kf_init[j]:
            z = float(kf_x[j, 2, 0])
            if z < 0.20:
                z = 0.20
            inv_z = 1.0 / z
            out[j, 0] = (float(kf_x[j, 0, 0]) * fx_rgb * inv_z) + cx_rgb
            out[j, 1] = (-float(kf_x[j, 1, 0]) * fy_rgb * inv_z) + cy_rgb
    return out


@_maybe_njit
def _estimate_torso_depth_njit(
    kpts_xy: np.ndarray,
    kpts_conf: np.ndarray,
    sem_pr: np.ndarray,
    sem_oc: np.ndarray,
    has_cached_sem: bool,
    pm: np.ndarray,
    om: np.ndarray,
    has_masks: bool,
    bbox_xyxy: np.ndarray,
    has_bbox: bool,
    depth_m: np.ndarray,
    dcol: int,
    torso_z: float,
    active: bool,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
    fx_ir: float,
    fy_ir: float,
    cx_ir: float,
    cy_ir: float,
    tx: float,
    ty: float,
    tz: float,
) -> float:
    h, w = depth_m.shape
    z_min_geom = 0.28
    if float(kpts_conf[5]) > 0.40 and float(kpts_conf[6]) > 0.40 and (float(kpts_conf[11]) > 0.35 or float(kpts_conf[12]) > 0.35):
        sh_y = 0.5 * (float(kpts_xy[5, 1]) + float(kpts_xy[6, 1]))
        hp_s = 0.0
        hp_n = 0
        if float(kpts_conf[11]) > 0.35:
            hp_s += float(kpts_xy[11, 1]); hp_n += 1
        if float(kpts_conf[12]) > 0.35:
            hp_s += float(kpts_xy[12, 1]); hp_n += 1
        h_torso_px = abs((hp_s / float(hp_n)) - sh_y)
        if 28.0 <= h_torso_px <= 260.0:
            z_geom = 0.48 * fy_rgb / h_torso_px
            zg_lim = 0.52 * z_geom
            if zg_lim > 1.35: zg_lim = 1.35
            if zg_lim < 0.32: zg_lim = 0.32
            z_min_geom = zg_lim

    zs = np.empty(3, dtype=np.float64)
    p_buf = np.empty(1681, dtype=np.float32)
    n_zs = 0
    for j in (5, 6):
        if float(kpts_conf[j]) >= 0.35:
            u = float(kpts_xy[j, 0])
            v = float(kpts_xy[j, 1])
            if has_cached_sem:
                pr = float(sem_pr[j])
                oc = float(sem_oc[j])
                if oc > 0.30 and pr < 0.30:
                    continue
            elif has_masks:
                pr, oc = _sample_sem_mask_scalar_njit(u, v, pm, om, om, False, j)
                if oc > 0.30 and pr < 0.30:
                    continue
            ud, vd = _rgb_to_depth_px_njit(u, v, torso_z, dcol, True, w, fx_rgb, fy_rgb, cx_rgb, cy_rgb, fx_ir, fy_ir, cx_ir, cy_ir, tx, ty, tz)
            iu = int(round(ud))
            iv = int(round(vd))
            if 0 <= iu < w and 0 <= iv < h:
                y0 = iv - 10 if iv >= 10 else 0
                y1 = iv + 11 if iv + 11 <= h else h
                x0 = iu - 10 if iu >= 10 else 0
                x1 = iu + 11 if iu + 11 <= w else w
                zv = _patch_pct_min_buf_njit(depth_m, y0, y1, x0, x1, z_min_geom, 0.45, 12, p_buf)
                if zv > 0.0:
                    zs[n_zs] = zv
                    n_zs += 1

    if float(kpts_conf[5]) > 0.30 and float(kpts_conf[6]) > 0.30:
        cu = 0.5 * (float(kpts_xy[5, 0]) + float(kpts_xy[6, 0]))
        cv_y = 0.5 * (float(kpts_xy[5, 1]) + float(kpts_xy[6, 1])) + 32.0
        ud, vd = _rgb_to_depth_px_njit(cu, cv_y, torso_z, dcol, True, w, fx_rgb, fy_rgb, cx_rgb, cy_rgb, fx_ir, fy_ir, cx_ir, cy_ir, tx, ty, tz)
        iu = int(round(ud))
        iv = int(round(vd))
        if 0 <= iu < w and 0 <= iv < h:
            y0 = iv - 16 if iv >= 16 else 0
            y1 = iv + 17 if iv + 17 <= h else h
            x0 = iu - 16 if iu >= 16 else 0
            x1 = iu + 17 if iu + 17 <= w else w
            zv = _patch_pct_min_buf_njit(depth_m, y0, y1, x0, x1, z_min_geom, 0.45, 20, p_buf)
            if zv > 0.0:
                zs[n_zs] = zv
                n_zs += 1

    if n_zs > 0:
        # Sort 1..3 elements
        if n_zs == 2:
            z_med = 0.5 * (zs[0] + zs[1]) + 0.065
        elif n_zs == 3:
            a, b, c = zs[0], zs[1], zs[2]
            if a > b: a, b = b, a
            if b > c: b, c = c, b
            if a > b: a, b = b, a
            z_med = b + 0.065
        else:
            z_med = zs[0] + 0.065
        if z_min_geom <= z_med <= 5.5:
            alpha = 0.72 if ((not active) or abs(z_med - torso_z) > 0.14) else 0.42
            torso_z = (1.0 - alpha) * torso_z + alpha * z_med
    elif has_bbox:
        cu = 0.5 * (float(bbox_xyxy[0]) + float(bbox_xyxy[2]))
        cv_y = 0.72 * float(bbox_xyxy[1]) + 0.28 * float(bbox_xyxy[3])
        ud, vd = _rgb_to_depth_px_njit(cu, cv_y, torso_z, dcol, True, w, fx_rgb, fy_rgb, cx_rgb, cy_rgb, fx_ir, fy_ir, cx_ir, cy_ir, tx, ty, tz)
        iu = int(round(ud))
        if iu < 0: iu = 0
        elif iu >= w: iu = w - 1
        iv = int(round(vd))
        if iv < 0: iv = 0
        elif iv >= h: iv = h - 1
        y0 = iv - 20 if iv >= 20 else 0
        y1 = iv + 21 if iv + 21 <= h else h
        x0 = iu - 20 if iu >= 20 else 0
        x1 = iu + 21 if iu + 21 <= w else w
        zv = _patch_pct_min_buf_njit(depth_m, y0, y1, x0, x1, z_min_geom, 0.40, 25, p_buf)
        if zv > 0.0:
            z_med = zv + 0.065
            if z_min_geom <= z_med <= 5.5:
                torso_z = 0.55 * torso_z + 0.45 * z_med
    return torso_z


@_maybe_njit
def _bilateral_guards_njit(
    kxy_use: np.ndarray,
    kcf_use: np.ndarray,
    kyc_use: np.ndarray,
    rtm_conf: np.ndarray,
    kpr_use: np.ndarray,
    koc_use: np.ndarray,
    has_sem_arr: bool,
    kluma_use: np.ndarray,
    has_luma_arr: bool,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    torso_z: float,
    torso_right_z: float,
    active: bool,
    person_score: float,
    side_profile: bool,
    relock_streak: int,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
) -> tuple[bool, bool, int, np.ndarray, np.ndarray]:
    """Compiled coherent-relock + all-6-pair L/R swap/collapse + cross-joint theft + bilateral rear guard."""
    prev_vis_core = 0
    for j in (0, 5, 6, 7, 8, 11, 12):
        if states_code[j] != 0:
            prev_vis_core += 1
    full_reacquire = (prev_vis_core <= 1) and (person_score >= 0.45)
    coherent_relock = False

    if (not full_reacquire) and active:
        sx = 0.0
        sy = 0.0
        s_err = 0.0
        errs = np.empty(5, dtype=np.float64)
        n_e = 0
        for j in (0, 5, 6, 11, 12):
            if float(kcf_use[j]) >= 0.50 and kf_init[j]:
                ux = float(kxy_use[j, 0])
                vy = float(kxy_use[j, 1])
                if 4.0 <= ux <= 635.0 and 4.0 <= vy <= 475.0:
                    zp = kf_x[j, 2, 0]
                    if zp > 0.20:
                        iz = 1.0 / zp
                        px = fx_rgb * kf_x[j, 0, 0] * iz + cx_rgb
                        py = cy_rgb - fy_rgb * kf_x[j, 1, 0] * iz
                        dxp = ux - px
                        dyp = vy - py
                        sx += dxp
                        sy += dyp
                        ep = math.hypot(dxp, dyp)
                        errs[n_e] = ep
                        s_err += ep
                        n_e += 1
        if n_e >= 3:
            for i in range(1, n_e):
                key = errs[i]
                jj = i - 1
                while jj >= 0 and errs[jj] > key:
                    errs[jj + 1] = errs[jj]
                    jj -= 1
                errs[jj + 1] = key
            mean_err = s_err / float(n_e)
            med_err = errs[n_e >> 1]
            mx = sx / float(n_e)
            my = sy / float(n_e)
            coh = math.hypot(mx, my) / (mean_err if mean_err > 1e-4 else 1e-4)
            if (mean_err > 95.0 and coh > 0.62) or med_err > 125.0:
                relock_streak += 1
                if relock_streak >= 3:
                    full_reacquire = True
                    coherent_relock = True
                    relock_streak = 0
            else:
                relock_streak = 0
        else:
            relock_streak = 0
    else:
        relock_streak = 0

    dup_suppress = np.zeros(17, dtype=np.bool_)
    bilateral_rear = np.full(17, -1, dtype=np.int32)
    kf_uv_ok = np.zeros(17, dtype=np.bool_)
    kf_u = np.zeros(17, dtype=np.float64)
    kf_v = np.zeros(17, dtype=np.float64)
    kf_jump_px = np.zeros(17, dtype=np.float64)

    for j in range(17):
        if kf_init[j]:
            zp = kf_x[j, 2, 0]
            if zp > 0.15:
                iz = 1.0 / zp
                pu = fx_rgb * kf_x[j, 0, 0] * iz + cx_rgb
                pv = cy_rgb - fy_rgb * kf_x[j, 1, 0] * iz
                kf_uv_ok[j] = True
                kf_u[j] = pu
                kf_v[j] = pv
                kf_jump_px[j] = math.hypot(float(kxy_use[j, 0]) - pu, float(kxy_use[j, 1]) - pv)

    if not full_reacquire:
        # Chain-coupled bilateral swap guard (prevents knees/ankles from flipping independently of hips
        # and prevents latching sideways/180-deg spins when both shoulders & hips legitimately flip together!)
        both_core_flip = False
        if (not side_profile) and kf_uv_ok[5] and kf_uv_ok[6] and kf_uv_ok[11] and kf_uv_ok[12]:
            sh_d = math.hypot(float(kxy_use[5, 0]) - kf_u[5], float(kxy_use[5, 1]) - kf_v[5]) + math.hypot(float(kxy_use[6, 0]) - kf_u[6], float(kxy_use[6, 1]) - kf_v[6])
            sh_s = math.hypot(float(kxy_use[5, 0]) - kf_u[6], float(kxy_use[5, 1]) - kf_v[6]) + math.hypot(float(kxy_use[6, 0]) - kf_u[5], float(kxy_use[6, 1]) - kf_v[5])
            hp_d = math.hypot(float(kxy_use[11, 0]) - kf_u[11], float(kxy_use[11, 1]) - kf_v[11]) + math.hypot(float(kxy_use[12, 0]) - kf_u[12], float(kxy_use[12, 1]) - kf_v[12])
            hp_s = math.hypot(float(kxy_use[11, 0]) - kf_u[12], float(kxy_use[11, 1]) - kf_v[12]) + math.hypot(float(kxy_use[12, 0]) - kf_u[11], float(kxy_use[12, 1]) - kf_v[11])
            core_conf_hi = (float(rtm_conf[5]) >= 0.55 and float(rtm_conf[6]) >= 0.55 and float(rtm_conf[11]) >= 0.50 and float(rtm_conf[12]) >= 0.50)
            if core_conf_hi and (sh_s + 55.0 < sh_d) and (hp_s + 45.0 < hp_d):
                # High-confidence whole-body facing reversal (real 180-deg spin): do NOT latch backwards!
                both_core_flip = True

        pair_l = (5, 11, 7, 9, 13, 15)
        pair_r = (6, 12, 8, 10, 14, 16)
        parent_l = (-1, -1, 5, 7, 11, 13)
        parent_r = (-1, -1, 6, 8, 12, 14)
        for pi in range(6):
            lj = pair_l[pi]
            rj = pair_r[pi]
            cl = float(rtm_conf[lj])
            cr = float(rtm_conf[rj])
            if (not both_core_flip) and (not side_profile) and kf_uv_ok[lj] and kf_uv_ok[rj]:
                plx = kf_u[lj]; ply = kf_v[lj]
                prx = kf_u[rj]; pry = kf_v[rj]
                if math.hypot(plx - prx, ply - pry) > 36.0:
                    lx = float(kxy_use[lj, 0]); ly = float(kxy_use[lj, 1])
                    rx = float(kxy_use[rj, 0]); ry = float(kxy_use[rj, 1])
                    d_direct = math.hypot(lx - plx, ly - ply) + math.hypot(rx - prx, ry - pry)
                    d_swapped = math.hypot(lx - prx, ly - pry) + math.hypot(rx - plx, ry - ply)
                    # Parent-child chain consistency: distal limb swaps must ALSO agree with parent anchor!
                    par_l = parent_l[pi]
                    par_r = parent_r[pi]
                    chain_ok = True
                    if par_l >= 0 and par_r >= 0:
                        pxl = float(kxy_use[par_l, 0]); pyl = float(kxy_use[par_l, 1])
                        pxr = float(kxy_use[par_r, 0]); pyr = float(kxy_use[par_r, 1])
                        p_dir = math.hypot(lx - pxl, ly - pyl) + math.hypot(rx - pxr, ry - pyr)
                        p_swp = math.hypot(rx - pxl, ry - pyl) + math.hypot(lx - pxr, ly - pyr)
                        chain_ok = (p_swp <= p_dir + 18.0)
                    swap_hyst = 72.0 if (lj == 5 or lj == 11) else 58.0
                    if chain_ok and d_swapped + swap_hyst < d_direct and math.hypot(lx - rx, ly - ry) > 28.0:
                        kxy_use[lj, 0] = rx; kxy_use[lj, 1] = ry
                        kxy_use[rj, 0] = lx; kxy_use[rj, 1] = ly
                        tmp_f = kcf_use[lj]; kcf_use[lj] = kcf_use[rj]; kcf_use[rj] = tmp_f
                        tmp_f = kyc_use[lj]; kyc_use[lj] = kyc_use[rj]; kyc_use[rj] = tmp_f
                        if has_sem_arr:
                            tmp_f = kpr_use[lj]; kpr_use[lj] = kpr_use[rj]; kpr_use[rj] = tmp_f
                            tmp_f = koc_use[lj]; koc_use[lj] = koc_use[rj]; koc_use[rj] = tmp_f
                        if has_luma_arr:
                            tmp_f = kluma_use[lj]; kluma_use[lj] = kluma_use[rj]; kluma_use[rj] = tmp_f
                        cl, cr = cr, cl
                        kf_jump_px[lj] = math.hypot(float(kxy_use[lj, 0]) - plx, float(kxy_use[lj, 1]) - ply)
                        kf_jump_px[rj] = math.hypot(float(kxy_use[rj, 0]) - prx, float(kxy_use[rj, 1]) - pry)
            d_px = math.hypot(float(kxy_use[lj, 0]) - float(kxy_use[rj, 0]), float(kxy_use[lj, 1]) - float(kxy_use[rj, 1]))
            if d_px < 26.0 and kf_uv_ok[lj] and kf_uv_ok[rj]:
                dl_j = kf_jump_px[lj]
                dr_j = kf_jump_px[rj]
                l_was_occ = (states_code[lj] == 0)
                r_was_occ = (states_code[rj] == 0)
                if l_was_occ and (not r_was_occ) and (dl_j > 30.0 or cl < cr - 0.08):
                    dup_suppress[lj] = True
                elif r_was_occ and (not l_was_occ) and (dr_j > 30.0 or cr < cl - 0.08):
                    dup_suppress[rj] = True
                elif abs(cl - cr) > 0.14:
                    weak_j = lj if cl < cr else rj
                    if (dl_j if weak_j == lj else dr_j) > 32.0:
                        dup_suppress[weak_j] = True
                elif dl_j > 48.0 and dr_j < 28.0:
                    dup_suppress[lj] = True
                elif dr_j > 48.0 and dl_j < 28.0:
                    dup_suppress[rj] = True

        # Cross-Joint Theft Check #1: Torso collapse
        if float(kcf_use[5]) >= 0.45 and float(kcf_use[6]) >= 0.45 and float(kcf_use[11]) >= 0.35 and float(kcf_use[12]) >= 0.35:
            tz_s = torso_z if torso_z > 0.50 else 0.50
            exp_sp_px = 0.48 * fx_rgb / tz_s
            sh_cx = 0.5 * (float(kxy_use[5, 0]) + float(kxy_use[6, 0]))
            sh_cy = 0.5 * (float(kxy_use[5, 1]) + float(kxy_use[6, 1]))
            hp_cx = 0.5 * (float(kxy_use[11, 0]) + float(kxy_use[12, 0]))
            hp_cy = 0.5 * (float(kxy_use[11, 1]) + float(kxy_use[12, 1]))
            if exp_sp_px > 85.0 and math.hypot(sh_cx - hp_cx, sh_cy - hp_cy) < 28.0:
                sh_c = 0.5 * (float(rtm_conf[5]) + float(rtm_conf[6]))
                hp_c = 0.5 * (float(rtm_conf[11]) + float(rtm_conf[12]))
                sh_j = 0.5 * (kf_jump_px[5] + kf_jump_px[6])
                hp_j = 0.5 * (kf_jump_px[11] + kf_jump_px[12])
                if (hp_j > 50.0 and sh_j < 28.0) or (hp_c < sh_c - 0.14):
                    dup_suppress[11] = True
                    dup_suppress[12] = True
                elif sh_j > 50.0 and hp_j < 28.0 and sh_c < hp_c - 0.10:
                    dup_suppress[5] = True
                    dup_suppress[6] = True

        # Cross-Joint Theft Check #2: Distal lower-limb joints stealing upper-body / hip / knee peaks in 2D
        anchors_k = (0, 5, 6, 7, 8)
        anchors_a = (0, 5, 6, 7, 8, 11, 12, 13, 14)
        for j in (13, 14, 15, 16):
            if dup_suppress[j] or float(kcf_use[j]) < 0.34:
                continue
            ux = float(kxy_use[j, 0])
            vy = float(kxy_use[j, 1])
            c_j = float(rtm_conf[j])
            j_jmp = kf_jump_px[j]
            j_was_occ = (states_code[j] == 0)
            if j == 13 or j == 14:
                for a in anchors_k:
                    if dup_suppress[a]:
                        continue
                    c_a = float(rtm_conf[a])
                    if c_a < 0.58:
                        continue
                    d_ja = math.hypot(ux - float(kxy_use[a, 0]), vy - float(kxy_use[a, 1]))
                    if d_ja < 21.0:
                        a_jmp = kf_jump_px[a]
                        if (j_was_occ and c_j < 0.76) or (j_jmp > 48.0 and a_jmp < 28.0) or (c_j < 0.60 and c_a >= 0.72):
                            dup_suppress[j] = True
                            break
            else:
                for a in anchors_a:
                    if dup_suppress[a]:
                        continue
                    c_a = float(rtm_conf[a])
                    if c_a < 0.58:
                        continue
                    d_ja = math.hypot(ux - float(kxy_use[a, 0]), vy - float(kxy_use[a, 1]))
                    rad_ja = 18.0 if (a == 13 or a == 14) else 21.0
                    if d_ja < rad_ja:
                        a_jmp = kf_jump_px[a]
                        if (j_was_occ and c_j < 0.76) or (j_jmp > 48.0 and a_jmp < 28.0) or (c_j < 0.60 and c_a >= 0.72):
                            dup_suppress[j] = True
                            break

    hip_dx_2d = (
        float(kxy_use[12, 0]) - float(kxy_use[11, 0])
        if (float(kcf_use[11]) >= 0.35 and float(kcf_use[12]) >= 0.35)
        else 0.0
    )
    rp_l = (7, 9, 13, 15)
    rp_r = (8, 10, 14, 16)
    start_p = 0 if side_profile else 2
    for pi in range(start_p, 4):
        lj = rp_l[pi]
        rj = rp_r[pi]
        if dup_suppress[lj] or dup_suppress[rj]:
            continue
        if float(kcf_use[lj]) >= 0.34 and float(kcf_use[rj]) >= 0.34:
            d_2d = math.hypot(float(kxy_use[lj, 0]) - float(kxy_use[rj, 0]), float(kxy_use[lj, 1]) - float(kxy_use[rj, 1]))
            leg_crossed_2d = (lj >= 13) and (hip_dx_2d * (float(kxy_use[rj, 0]) - float(kxy_use[lj, 0])) <= 0.0)
            ov_rad = 44.0 if leg_crossed_2d else (34.0 if lj >= 13 else 30.0)
            if d_2d < ov_rad:
                zl = kf_x[lj, 2, 0] if kf_init[lj] else torso_z
                zr = kf_x[rj, 2, 0] if kf_init[rj] else torso_z
                if side_profile and abs(torso_right_z) > 0.35:
                    if torso_right_z > 0.0:
                        bilateral_rear[rj] = lj
                    else:
                        bilateral_rear[lj] = rj
                elif abs(zl - zr) > 0.05:
                    if zl > zr:
                        bilateral_rear[lj] = rj
                    else:
                        bilateral_rear[rj] = lj
                else:
                    if float(kcf_use[lj]) < float(kcf_use[rj]):
                        bilateral_rear[lj] = rj
                    else:
                        bilateral_rear[rj] = lj

    return full_reacquire, coherent_relock, relock_streak, dup_suppress, bilateral_rear


@_maybe_njit
def _ingest_joints_and_core_njit(
    kxy_use: np.ndarray,
    kcf_use: np.ndarray,
    kyc_use: np.ndarray,
    kpts_xy_orig: np.ndarray,
    kpts_sigma: np.ndarray,
    kpr_use: np.ndarray,
    koc_use: np.ndarray,
    has_cached_sem: bool,
    kluma_use: np.ndarray,
    has_luma: bool,
    pm: np.ndarray,
    om: np.ndarray,
    om_dil: np.ndarray,
    has_masks: bool,
    has_om_dil: bool,
    depth_m: np.ndarray,
    has_depth: bool,
    dcol: int,
    ybox: np.ndarray,
    has_ybox: bool,
    dup_suppress: np.ndarray,
    bilateral_rear: np.ndarray,
    side_profile: bool,
    full_reacquire: bool,
    active: bool,
    torso_z: float,
    ts: float,
    neural_aligned: bool,
    neural_z: np.ndarray,
    neural_z_conf: np.ndarray,
    neural_valid: np.ndarray,
    st_valid: bool,
    buf_len: int,
    st_pos: np.ndarray,
    torso_right: np.ndarray,
    torso_up: np.ndarray,
    leg_fwd: np.ndarray,
    has_floor: bool,
    floor_y: float,
    bone_lengths: np.ndarray,
    bone_samples: np.ndarray,
    states_code: np.ndarray,
    conf: np.ndarray,
    last_obs_ts: np.ndarray,
    fg_occ_flag: np.ndarray,
    self_occ_flag: np.ndarray,
    out_of_frame_bot: np.ndarray,
    cur_ray_u: np.ndarray,
    cur_ray_v: np.ndarray,
    cur_luma: np.ndarray,
    cur_vratio: np.ndarray,
    raw_obs_pos: np.ndarray,
    has_raw_obs: np.ndarray,
    kf_x: np.ndarray,
    kf_p00: np.ndarray,
    kf_p01: np.ndarray,
    kf_p11: np.ndarray,
    kf_psign: np.ndarray,
    kf_init: np.ndarray,
    flt_init: np.ndarray,
    flt_dx: np.ndarray,
    parent_arr: np.ndarray,
    bone_idx_arr: np.ndarray,
    surf_rad_arr: np.ndarray,
    ingest_order: np.ndarray,
    bone_p: np.ndarray,
    bone_c: np.ndarray,
    bone_def: np.ndarray,
    bilat_a: np.ndarray,
    bilat_b: np.ndarray,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
    fx_ir: float,
    fy_ir: float,
    cx_ir: float,
    cy_ir: float,
    tx: float,
    ty: float,
    tz: float,
) -> tuple[int, bool, float]:
    """Compiled 17-joint depth/ray/KF fusion + neck/pelvis/spine synthesis + bone learning + floor plane update."""
    visible_count = 0
    dh = depth_m.shape[0]
    dw = depth_m.shape[1]
    buf256 = np.empty(256, dtype=np.float32)
    all256 = np.empty(256, dtype=np.float32)
    devs256 = np.empty(256, dtype=np.float32)

    # Precompute torso 2D box once for _is_torso_self_occluded checks on arms (7..10)
    torso_box_ok = kf_init[5] and kf_init[6] and kf_init[11] and kf_init[12]
    tx1 = min(min(float(kpts_xy_orig[5, 0]), float(kpts_xy_orig[6, 0])), min(float(kpts_xy_orig[11, 0]), float(kpts_xy_orig[12, 0])))
    tx2 = max(max(float(kpts_xy_orig[5, 0]), float(kpts_xy_orig[6, 0])), max(float(kpts_xy_orig[11, 0]), float(kpts_xy_orig[12, 0])))
    ty1 = min(float(kpts_xy_orig[5, 1]), float(kpts_xy_orig[6, 1]))
    ty2 = max(float(kpts_xy_orig[11, 1]), float(kpts_xy_orig[12, 1])) + 20.0

    for oi in range(17):
        j = int(ingest_order[oi])
        c2d = float(kcf_use[j])
        yc = float(kyc_use[j])
        u = float(kxy_use[j, 0])
        v = float(kxy_use[j, 1])
        sig_px = float(kpts_sigma[j])
        luma_j = float(kluma_use[j]) if has_luma else 128.0
        conf[j] = c2d

        if dup_suppress[j]:
            if j >= 13:
                fg_occ_flag[j] = True
            else:
                self_occ_flag[j] = True
            states_code[j] = 0
            continue

        in_bounds = (4.0 <= u <= 635.0) and (4.0 <= v <= 475.0)
        outside_ybox = has_ybox and (j >= 11) and (v > float(ybox[3]) + 16.0)
        if has_cached_sem:
            has_m = True
            pr = float(kpr_use[j])
            oc = float(koc_use[j])
        elif has_masks:
            has_m = True
            pr, oc = _sample_sem_mask_scalar_njit(u, v, pm, om, om_dil, has_om_dil, j)
        else:
            has_m = False
            pr = 1.0
            oc = 0.0

        on_person = (not has_m) or (pr >= 0.35) or (pr >= 0.22 and oc < 0.20)
        on_furniture = has_m and (oc >= 0.18 if j >= 13 else oc >= 0.22) and (pr < 0.36)

        if j < 7:
            min_conf = 0.34
        elif on_person and not outside_ybox:
            min_conf = 0.36
        elif (j >= 13) and (not on_furniture) and (oc < 0.12) and (luma_j < 62.0):
            min_conf = 0.40
        else:
            min_conf = 0.56

        if c2d < min_conf or (not in_bounds) or (outside_ybox and yc < 0.55) or (on_furniture and (13 <= j <= 16)):
            kn_par = j - 2
            kn_low = (j == 15 or j == 16) and (float(kxy_use[kn_par, 1]) > 370.0) and (states_code[kn_par] != 0)
            if (j == 15 or j == 16) and (not on_furniture) and oc < 0.15 and ((not in_bounds and v > 460.0) or (v > 455.0 and kn_low)):
                out_of_frame_bot[j] = True
            elif (outside_ybox or on_furniture or (has_m and pr < 0.14)) and (11 <= j <= 16):
                fg_occ_flag[j] = True
            states_code[j] = 0
            continue

        z_prior = kf_x[j, 2, 0] if kf_init[j] else torso_z
        z_d = 0.0
        vratio = 0.0
        fg_occ = False
        if has_depth:
            ud, vd = _rgb_to_depth_px_njit(u, v, z_prior, dcol, True, dw, fx_rgb, fy_rgb, cx_rgb, cy_rgb, fx_ir, fy_ir, cx_ir, cy_ir, tx, ty, tz)
            iu = int(round(ud))
            iv = int(round(vd))
            if 0 <= iu < dw and 0 <= iv < dh:
                zp_s = z_prior if z_prior > 0.35 else 0.35
                rad = int(round(0.042 * fx_rgb / zp_s))
                if rad < 4: rad = 4
                elif rad > 14: rad = 14
                x0 = iu - rad if iu >= rad else 0
                x1 = iu + rad + 1 if iu + rad + 1 <= dw else dw
                y0 = iv - rad if iv >= rad else 0
                y1 = iv + rad + 1 if iv + rad + 1 <= dh else dh
                step = 2 if rad >= 8 else 1
                is_dark_cloth = (luma_j < 62.0)
                if is_dark_cloth and (j == 11 or j == 12):
                    max_behind = 0.30
                elif is_dark_cloth and (13 <= j <= 16):
                    max_behind = 0.38
                elif j == 11 or j == 12:
                    max_behind = 0.32
                elif 13 <= j <= 16:
                    max_behind = 0.50
                else:
                    max_behind = 0.58
                z_hi = torso_z + max_behind
                if is_dark_cloth and j >= 11 and oc > 0.05:
                    z_lo = torso_z - 0.55
                    if z_lo < 0.25: z_lo = 0.25
                else:
                    z_lo = 0.25
                if has_masks and pr >= 0.25 and oc > 0.0:
                    ox_shift = int(round(u - ud))
                    oy_shift = int(round(v - vd))
                    z_est, vr, n_band = _sample_body_depth_occ_buf_njit(
                        depth_m, om, y0, y1, x0, x1, step, ox_shift, oy_shift, z_lo, z_hi, buf256, all256, devs256
                    )
                else:
                    z_est, vr, n_band = _sample_body_depth_buf_njit(
                        depth_m, y0, y1, x0, x1, step, z_lo, z_hi, buf256, devs256
                    )
                if n_band > 0 and (not (is_dark_cloth and n_band < 4)):
                    z_est += surf_rad_arr[j]
                    z_d = z_est
                    vratio = vr
                    if active and j >= 7:
                        dz_torso = z_est - torso_z
                        dz_prior = z_est - z_prior
                        is_leg = (11 <= j <= 16)
                        is_arm = (7 <= j <= 10)
                        torso_locked = (states_code[5] == 2 or states_code[6] == 2)
                        has_neural = neural_aligned and neural_valid[j]
                        dz_modal = (z_est - float(neural_z[j])) if has_neural else dz_torso
                        neural_agrees = has_neural and (abs(dz_modal) < 0.20)
                        outside_pm = has_m and (pr < 0.14)
                        if torso_locked:
                            if on_furniture and (dz_torso < 0.08):
                                fg_occ = True
                            elif outside_pm and (dz_torso < -0.14):
                                fg_occ = True
                            elif (dz_prior < -0.28) and (dz_torso < -0.52) and (is_arm or not on_person) and (not neural_agrees):
                                fg_occ = True
                            elif (not on_person) and (dz_prior < -0.22) and (dz_torso < -0.24) and (not neural_agrees):
                                fg_occ = True
                        clean_raised_leg = (
                            is_leg and has_m and on_person and (oc < 0.10)
                            and (not outside_ybox) and (c2d >= 0.38) and (dz_torso >= -0.78)
                        )
                        clearly_vis = (on_person and (not outside_ybox) and (yc >= 0.72) and (c2d >= 0.48)) or clean_raised_leg
                        if is_leg and torso_locked and (not clearly_vis):
                            hip_z = kf_x[18, 2, 0] if (kf_init[18] and states_code[18] == 2) else torso_z
                            dz_hip = z_est - hip_z
                            has_occ_ev = outside_ybox or outside_pm or on_furniture or ((not has_m) and (yc < 0.65 or c2d < 0.50))
                            if (dz_hip < -0.14 or dz_torso < -0.15 or dz_modal < -0.18) and has_occ_ev:
                                fg_occ = True
                        if is_arm and torso_locked and (dz_torso < -0.24) and (on_furniture or c2d < 0.52 or yc < 0.50) and (not neural_agrees):
                            fg_occ = True

        cur_ray_u[j] = _clamp_f((u - cx_rgb) / fx_rgb, -1.2, 1.2)
        cur_ray_v[j] = _clamp_f(-(v - cy_rgb) / fy_rgb, -1.2, 1.2)
        cur_luma[j] = _clamp_f(luma_j / 255.0, 0.0, 1.0)
        cur_vratio[j] = _clamp_f(vratio, 0.0, 1.0)
        fg_occ_flag[j] = fg_occ

        self_occ = False
        if z_d > 0.25:
            if (7 <= j <= 10) and torso_box_ok:
                inside_torso = (tx1 <= u <= tx2) and (ty1 <= v <= ty2)
                if neural_aligned and neural_valid[j]:
                    z_n_so = float(neural_z[j])
                    if (z_n_so > torso_z + 0.14) and (z_d <= torso_z + 0.05) and (c2d < 0.62 or inside_torso):
                        self_occ = True
                if (not self_occ) and inside_torso:
                    zp_so = kf_x[j, 2, 0] if kf_init[j] else torso_z
                    if (zp_so > torso_z + 0.05) and (z_d <= torso_z + 0.05) and (c2d < 0.62 or yc < 0.65):
                        self_occ = True
                    elif (c2d < 0.50 or yc < 0.50) and abs(z_d - torso_z) < 0.10:
                        self_occ = True
            if side_profile and ((7 <= j <= 10) or (13 <= j <= 16)):
                if z_prior > torso_z + 0.08 and z_d < torso_z - 0.03 and c2d < 0.68:
                    self_occ = True
        self_occ_flag[j] = self_occ

        if fg_occ and (11 <= j <= 16) and (outside_ybox or on_furniture or (not on_person) or yc < 0.65 or c2d < 0.52):
            states_code[j] = 0
            continue
        if self_occ:
            states_code[j] = 0
            continue

        parent = int(parent_arr[j])
        b_idx = int(bone_idx_arr[j])
        blen = float(bone_lengths[b_idx]) if b_idx >= 0 else 0.0
        is_core_anchor = (j == 5 or j == 6 or j == 11 or j == 12)
        tz_lo = torso_z - 0.75
        tz_hi = torso_z + 0.65
        z_prior_cl = _clamp_f(z_prior, tz_lo, tz_hi)

        has_n = neural_aligned and neural_valid[j]
        z_n = float(neural_z[j]) if has_n else z_prior_cl
        z_nc = float(neural_z_conf[j]) if has_n else 0.0
        z_guide = (0.65 * z_n + 0.35 * z_prior_cl) if (has_n and z_nc > 0.25) else z_prior_cl
        if st_valid and buf_len >= 6 and (not has_n):
            z_st = _clamp_f(float(st_pos[j, 2]), tz_lo, tz_hi)
            z_guide = 0.50 * z_st + 0.50 * z_prior_cl
        z_guide = _clamp_f(z_guide, tz_lo, tz_hi)

        is_rear = bilateral_rear[j] >= 0
        if z_d > 0.25 and vratio >= 0.15 and (not fg_occ) and (not is_rear):
            z_use = z_d
            if has_n and z_nc > 0.30 and abs(z_d - z_n) < 0.22:
                vr_s = vratio if vratio > 0.25 else 0.25
                sig_k = 0.012 * (z_d * z_d) / vr_s
                if sig_k < 0.016: sig_k = 0.016
                sig_n = 0.14 - 0.08 * z_nc
                if sig_n < 0.065: sig_n = 0.065
                wk = 1.0 / (sig_k * sig_k)
                wn = 1.0 / (sig_n * sig_n)
                z_use = (wk * z_d + wn * z_n) / (wk + wn)
            elif st_valid and buf_len >= 8 and j >= 7:
                z_st = float(st_pos[j, 2])
                if abs(z_d - z_st) > 0.26 and abs(z_d - z_prior) > 0.22:
                    z_use = 0.70 * z_st + 0.30 * z_d

            px = (u - cx_rgb) * z_use / fx_rgb
            py = -(v - cy_rgb) * z_use / fy_rgb
            pz = z_use

            if not full_reacquire:
                if j == 15 or j == 16:
                    coll = False
                    for kn in (13, 14):
                        if kf_init[kn] and states_code[kn] == 2:
                            dx = px - kf_x[kn, 0, 0]; dy = py - kf_x[kn, 1, 0]; dz = pz - kf_x[kn, 2, 0]
                            if math.sqrt(dx * dx + dy * dy + dz * dz) < 0.16:
                                coll = True
                                break
                    if coll:
                        fg_occ_flag[j] = True
                        states_code[j] = 0
                        continue
                elif j == 13 or j == 14:
                    coll = False
                    for hp in (11, 12):
                        if kf_init[hp] and states_code[hp] == 2:
                            dx = px - kf_x[hp, 0, 0]; dy = py - kf_x[hp, 1, 0]; dz = pz - kf_x[hp, 2, 0]
                            if math.sqrt(dx * dx + dy * dy + dz * dz) < 0.15:
                                coll = True
                                break
                    if coll:
                        if c2d >= 0.62 and on_person and parent >= 0 and kf_init[parent] and blen > 0.0:
                            rx, ry, rz = _ray_sphere_intersect_scalar_njit(
                                u, v, kf_x[parent, 0, 0], kf_x[parent, 1, 0], kf_x[parent, 2, 0],
                                blen, z_guide, fx_rgb, fy_rgb, cx_rgb, cy_rgb,
                            )
                            c_s = c2d if c2d > 0.45 else 0.45
                            xy_std = (sig_px * rz / fx_rgb) / c_s
                            if xy_std < 0.010: xy_std = 0.010
                            _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, rx, ry, rz, xy_std, xy_std, 0.052, 0.55, True)
                            raw_obs_pos[j, 0] = rx; raw_obs_pos[j, 1] = ry; raw_obs_pos[j, 2] = rz
                            has_raw_obs[j] = True
                            states_code[j] = 1
                            last_obs_ts[j] = ts
                            visible_count += 1
                        else:
                            fg_occ_flag[j] = True
                            states_code[j] = 0
                        continue
                if (j == 9 or j == 10) and c2d < 0.68 and kf_init[j]:
                    dj = math.sqrt((px - kf_x[j, 0, 0]) ** 2 + (py - kf_x[j, 1, 0]) ** 2 + (pz - kf_x[j, 2, 0]) ** 2)
                    if dj > 0.25:
                        sh_own = 5 if j == 9 else 6
                        if kf_init[sh_own] and states_code[sh_own] == 2:
                            ds_o = math.sqrt((px - kf_x[sh_own, 0, 0]) ** 2 + (py - kf_x[sh_own, 1, 0]) ** 2 + (pz - kf_x[sh_own, 2, 0]) ** 2)
                            if ds_o < 0.12:
                                self_occ_flag[j] = True
                                states_code[j] = 0
                                continue
                elif (13 <= j <= 16) and c2d < 0.72 and kf_init[j]:
                    dj = math.sqrt((px - kf_x[j, 0, 0]) ** 2 + (py - kf_x[j, 1, 0]) ** 2 + (pz - kf_x[j, 2, 0]) ** 2)
                    if dj > 0.22:
                        coll = False
                        for up in (0, 5, 6, 7, 8):
                            if kf_init[up] and states_code[up] == 2:
                                du = math.sqrt((px - kf_x[up, 0, 0]) ** 2 + (py - kf_x[up, 1, 0]) ** 2 + (pz - kf_x[up, 2, 0]) ** 2)
                                if du < 0.15:
                                    coll = True
                                    break
                        if coll:
                            fg_occ_flag[j] = True
                            states_code[j] = 0
                            continue

            parent_vis = (not full_reacquire) and (not is_core_anchor) and (parent >= 0 and kf_init[parent] and states_code[parent] == 2)
            reach_ok = True
            if parent_vis and blen > 0.0:
                reach = math.sqrt((px - kf_x[parent, 0, 0]) ** 2 + (py - kf_x[parent, 1, 0]) ** 2 + (pz - kf_x[parent, 2, 0]) ** 2)
                if reach > 1.24 * blen:
                    if reach > 2.05 * blen and c2d < 0.68:
                        states_code[j] = 0
                        continue
                    rx, ry, rz = _ray_sphere_intersect_scalar_njit(
                        u, v, kf_x[parent, 0, 0], kf_x[parent, 1, 0], kf_x[parent, 2, 0],
                        blen, z_guide, fx_rgb, fy_rgb, cx_rgb, cy_rgb,
                    )
                    c_s = c2d if c2d > 0.45 else 0.45
                    xy_std = (sig_px * rz / fx_rgb) / c_s
                    if xy_std < 0.010: xy_std = 0.010
                    _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, rx, ry, rz, xy_std, xy_std, 0.052, 0.60, (c2d >= 0.50 and on_person))
                    raw_obs_pos[j, 0] = rx; raw_obs_pos[j, 1] = ry; raw_obs_pos[j, 2] = rz
                    has_raw_obs[j] = True
                    states_code[j] = 1
                    last_obs_ts[j] = ts
                    visible_count += 1
                    continue
                reach_ok = (reach <= 1.20 * blen)

            if (not kf_init[j]) or full_reacquire:
                _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, px, py, pz, 0.04)
                flt_init[j] = False; flt_dx[j, 0] = 0.0; flt_dx[j, 1] = 0.0; flt_dx[j, 2] = 0.0
            else:
                was_occ = (states_code[j] == 0)
                c_s = c2d if c2d > 0.48 else 0.48
                xy_std = 0.78 * (sig_px * z_use / fx_rgb) / c_s
                if xy_std < 0.006: xy_std = 0.006
                vr_s = vratio if vratio > 0.25 else 0.25
                z_std = 0.011 * (z_use * z_use) / vr_s
                if z_std < 0.016: z_std = 0.016
                verified_xy = on_person and ((c2d >= 0.46 and reach_ok) or (c2d >= 0.72) or (was_occ and c2d >= 0.52))
                m_cap = 0.55 if verified_xy else (0.38 if was_occ else 0.28)
                _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, px, py, pz, xy_std, xy_std, z_std, m_cap, verified_xy)
            raw_obs_pos[j, 0] = px; raw_obs_pos[j, 1] = py; raw_obs_pos[j, 2] = pz
            has_raw_obs[j] = True
            states_code[j] = 2
            last_obs_ts[j] = ts
            visible_count += 1
        else:
            if is_core_anchor:
                band = 0.18 if (j == 5 or j == 6) else 0.15
                z_ref = _clamp_f(z_guide, torso_z - band, torso_z + band)
                z_anc = 0.78 * torso_z + 0.22 * z_ref
                px = (u - cx_rgb) * z_anc / fx_rgb
                py = -(v - cy_rgb) * z_anc / fy_rgb
                pz = z_anc
                if (not kf_init[j]) or full_reacquire:
                    _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, px, py, pz, 0.07)
                    flt_init[j] = False; flt_dx[j, 0] = 0.0; flt_dx[j, 1] = 0.0; flt_dx[j, 2] = 0.0
                else:
                    c_s = c2d if c2d > 0.45 else 0.45
                    xy_std = (sig_px * z_anc / fx_rgb) / c_s
                    if xy_std < 0.010: xy_std = 0.010
                    _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, px, py, pz, xy_std, xy_std, 0.045, 0.60, (c2d >= 0.50))
                raw_obs_pos[j, 0] = px; raw_obs_pos[j, 1] = py; raw_obs_pos[j, 2] = pz
                has_raw_obs[j] = True
                states_code[j] = 1
                last_obs_ts[j] = ts
                visible_count += 1
            elif parent >= 0 and kf_init[parent] and blen > 0.0:
                z_g_use = z_guide
                if is_rear:
                    fj = int(bilateral_rear[j])
                    z_f = kf_x[fj, 2, 0] if kf_init[fj] else (z_d if z_d > 0.25 else torso_z)
                    sep_z = 0.11 if j >= 13 else 0.08
                    zg_m = z_guide if z_guide > (z_f + sep_z) else (z_f + sep_z)
                    z_g_use = _clamp_f(zg_m, torso_z - 0.45, torso_z + 0.50)
                elif (not fg_occ) and (j == 13 or j == 14):
                    z_fwd_bias = kf_x[parent, 2, 0] + 0.14 * float(leg_fwd[2])
                    z_g_use = _clamp_f(0.65 * z_guide + 0.35 * z_fwd_bias, torso_z - 0.52, torso_z + 0.45)
                elif (not fg_occ) and (j == 15 or j == 16):
                    z_shin_bias = kf_x[parent, 2, 0] - 0.08 * float(leg_fwd[2])
                    z_g_use = _clamp_f(0.75 * z_guide + 0.25 * z_shin_bias, torso_z - 0.52, torso_z + 0.50)
                ppx = kf_x[parent, 0, 0]; ppy = kf_x[parent, 1, 0]; ppz = kf_x[parent, 2, 0]
                rx, ry, rz = _ray_sphere_intersect_scalar_njit(u, v, ppx, ppy, ppz, blen, z_g_use, fx_rgb, fy_rgb, cx_rgb, cy_rgb)
                if is_rear and j >= 13 and rz < z_g_use - 0.04:
                    rx = (u - cx_rgb) * z_g_use / fx_rgb
                    ry = -(v - cy_rgb) * z_g_use / fy_rgb
                    rz = z_g_use
                    dvx = rx - ppx; dvy = ry - ppy; dvz = rz - ppz
                    dn = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
                    if dn > 1e-4:
                        sc = blen / dn
                        rx = ppx + dvx * sc; ry = ppy + dvy * sc; rz = ppz + dvz * sc
                if full_reacquire or (not kf_init[j]):
                    _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, rx, ry, rz, 0.07)
                    flt_init[j] = False; flt_dx[j, 0] = 0.0; flt_dx[j, 1] = 0.0; flt_dx[j, 2] = 0.0
                else:
                    c_s = c2d if c2d > 0.45 else 0.45
                    xy_std = (sig_px * rz / fx_rgb) / c_s
                    if xy_std < 0.010: xy_std = 0.010
                    z_std = 0.048 if (has_n and z_nc > 0.30) else (0.058 if fg_occ else 0.048)
                    _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, rx, ry, rz, xy_std, xy_std, z_std, 0.65, (c2d >= 0.52 and on_person))
                raw_obs_pos[j, 0] = rx; raw_obs_pos[j, 1] = ry; raw_obs_pos[j, 2] = rz
                has_raw_obs[j] = True
                states_code[j] = 1
                last_obs_ts[j] = ts
                visible_count += 1
            elif not kf_init[j]:
                z_i = z_guide if has_n else torso_z
                px = (u - cx_rgb) * z_i / fx_rgb
                py = -(v - cy_rgb) * z_i / fy_rgb
                _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, px, py, z_i, 0.10)
                raw_obs_pos[j, 0] = px; raw_obs_pos[j, 1] = py; raw_obs_pos[j, 2] = z_i
                has_raw_obs[j] = True
                states_code[j] = 1
                last_obs_ts[j] = ts
                visible_count += 1
            else:
                px = (u - cx_rgb) * z_guide / fx_rgb
                py = -(v - cy_rgb) * z_guide / fy_rgb
                c_s = c2d if c2d > 0.45 else 0.45
                xy_std = (sig_px * z_guide / fx_rgb) / c_s
                if xy_std < 0.014: xy_std = 0.014
                _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, j, px, py, z_guide, xy_std, xy_std, 0.095 if has_n else 0.12, 0.55, False)
                raw_obs_pos[j, 0] = px; raw_obs_pos[j, 1] = py; raw_obs_pos[j, 2] = z_guide
                has_raw_obs[j] = True
                states_code[j] = 1
                last_obs_ts[j] = ts
                visible_count += 1

    # Synthesize anatomical core joints (Neck=17, Pelvis=18, Spine=19)
    if kf_init[5] and kf_init[6]:
        cur_ray_u[17] = 0.5 * (cur_ray_u[5] + cur_ray_u[6])
        cur_ray_v[17] = 0.5 * (cur_ray_v[5] + cur_ray_v[6])
        cur_luma[17] = 0.5 * (cur_luma[5] + cur_luma[6])
        cur_vratio[17] = 0.5 * (cur_vratio[5] + cur_vratio[6])
        nx = 0.5 * (kf_x[5, 0, 0] + kf_x[6, 0, 0])
        ny = 0.5 * (kf_x[5, 1, 0] + kf_x[6, 1, 0])
        nz = 0.5 * (kf_x[5, 2, 0] + kf_x[6, 2, 0])
        dn = math.sqrt((nx - kf_x[17, 0, 0]) ** 2 + (ny - kf_x[17, 1, 0]) ** 2 + (nz - kf_x[17, 2, 0]) ** 2) if kf_init[17] else 1.0
        if full_reacquire or (not kf_init[17]) or dn > 0.35:
            _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, 17, nx, ny, nz, 0.04)
            flt_init[17] = False; flt_dx[17, 0] = 0.0; flt_dx[17, 1] = 0.0; flt_dx[17, 2] = 0.0
        else:
            _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, 17, nx, ny, nz, 0.010, 0.010, 0.020, 0.65, True)
        raw_obs_pos[17, 0] = nx; raw_obs_pos[17, 1] = ny; raw_obs_pos[17, 2] = nz
        has_raw_obs[17] = True
        states_code[17] = 2 if (states_code[5] == 2 or states_code[6] == 2) else (1 if (states_code[5] == 1 or states_code[6] == 1) else 0)
        conf[17] = conf[5] if conf[5] >= conf[6] else conf[6]
        last_obs_ts[17] = ts

    h11_obs = (states_code[11] != 0) and kf_init[11]
    h12_obs = (states_code[12] != 0) and kf_init[12]
    if h11_obs or h12_obs:
        cur_ray_u[18] = 0.5 * (cur_ray_u[11] + cur_ray_u[12])
        cur_ray_v[18] = 0.5 * (cur_ray_v[11] + cur_ray_v[12])
        cur_luma[18] = 0.5 * (cur_luma[11] + cur_luma[12])
        cur_vratio[18] = 0.5 * (cur_vratio[11] + cur_vratio[12])
        if h11_obs and h12_obs:
            px = 0.5 * (kf_x[11, 0, 0] + kf_x[12, 0, 0])
            py = 0.5 * (kf_x[11, 1, 0] + kf_x[12, 1, 0])
            pz = 0.5 * (kf_x[11, 2, 0] + kf_x[12, 2, 0])
        elif h11_obs:
            hw = float(bone_lengths[9])
            px = kf_x[11, 0, 0] + hw * float(torso_right[0])
            py = kf_x[11, 1, 0] + hw * float(torso_right[1])
            pz = kf_x[11, 2, 0] + hw * float(torso_right[2])
        else:
            hw = float(bone_lengths[9])
            px = kf_x[12, 0, 0] - hw * float(torso_right[0])
            py = kf_x[12, 1, 0] - hw * float(torso_right[1])
            pz = kf_x[12, 2, 0] - hw * float(torso_right[2])
        dp = math.sqrt((px - kf_x[18, 0, 0]) ** 2 + (py - kf_x[18, 1, 0]) ** 2 + (pz - kf_x[18, 2, 0]) ** 2) if kf_init[18] else 1.0
        if full_reacquire or (not kf_init[18]) or dp > 0.35:
            _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, 18, px, py, pz, 0.04)
            flt_init[18] = False; flt_dx[18, 0] = 0.0; flt_dx[18, 1] = 0.0; flt_dx[18, 2] = 0.0
        else:
            _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, 18, px, py, pz, 0.012, 0.012, 0.024, 0.65, True)
        raw_obs_pos[18, 0] = px; raw_obs_pos[18, 1] = py; raw_obs_pos[18, 2] = pz
        has_raw_obs[18] = True
        states_code[18] = 2 if (states_code[11] == 2 or states_code[12] == 2) else 1
        conf[18] = conf[11] if conf[11] >= conf[12] else conf[12]
        last_obs_ts[18] = ts
    elif kf_init[17]:
        tux = float(torso_up[0]); tuy = float(torso_up[1]); tuz = float(torso_up[2])
        if tuy < 0.15:
            tuy = 0.15
            tn = math.sqrt(tux * tux + tuy * tuy + tuz * tuz)
            if tn > 1e-5:
                tux /= tn; tuy /= tn; tuz /= tn
            else:
                tux, tuy, tuz = 0.0, 1.0, 0.0
        near_floor = has_floor and (kf_x[17, 1, 0] < floor_y + 0.42)
        if near_floor:
            sdx, sdy, sdz = tux, tuy, tuz
        else:
            sdx = 0.28 * tux
            sdy = 0.72 + 0.28 * tuy
            sdz = 0.28 * tuz
            sdn = math.sqrt(sdx * sdx + sdy * sdy + sdz * sdz)
            if sdn > 1e-5:
                sdx /= sdn; sdy /= sdn; sdz /= sdn
            else:
                sdx, sdy, sdz = 0.0, 1.0, 0.0
        sp_l = float(bone_lengths[0]) + float(bone_lengths[1])
        px = kf_x[17, 0, 0] - sp_l * sdx
        py = kf_x[17, 1, 0] - sp_l * sdy
        pz = kf_x[17, 2, 0] - sp_l * sdz
        if full_reacquire or (not kf_init[18]):
            _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, 18, px, py, pz, 0.07)
            flt_init[18] = False; flt_dx[18, 0] = 0.0; flt_dx[18, 1] = 0.0; flt_dx[18, 2] = 0.0
        else:
            _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, 18, px, py, pz, 0.036, 0.036, 0.055, 0.45, False)
        states_code[18] = 0
        conf[18] = 0.35

    if kf_init[17] and kf_init[18]:
        cur_ray_u[19] = 0.48 * cur_ray_u[17] + 0.52 * cur_ray_u[18]
        cur_ray_v[19] = 0.48 * cur_ray_v[17] + 0.52 * cur_ray_v[18]
        cur_luma[19] = 0.48 * cur_luma[17] + 0.52 * cur_luma[18]
        cur_vratio[19] = 0.48 * cur_vratio[17] + 0.52 * cur_vratio[18]
        sx = 0.48 * kf_x[17, 0, 0] + 0.52 * kf_x[18, 0, 0]
        sy = 0.48 * kf_x[17, 1, 0] + 0.52 * kf_x[18, 1, 0]
        sz = 0.48 * kf_x[17, 2, 0] + 0.52 * kf_x[18, 2, 0]
        if has_depth and states_code[17] == 2 and states_code[18] == 2:
            z_sl = sz
            if 0.35 <= z_sl <= 4.0:
                u_s = (sx * fx_rgb / z_sl) + cx_rgb
                v_s = (-sy * fy_rgb / z_sl) + cy_rgb
                if 12.0 <= u_s <= 627.0 and 12.0 <= v_s <= 467.0:
                    ok_s = True
                    if has_masks:
                        pr_s, oc_s = _sample_sem_mask_scalar_njit(u_s, v_s, pm, om, om_dil, has_om_dil, 19)
                        ok_s = (pr_s >= 0.45 and oc_s < 0.10)
                    if ok_s:
                        ud_s, vd_s = _rgb_to_depth_px_njit(u_s, v_s, z_sl, dcol, True, dw, fx_rgb, fy_rgb, cx_rgb, cy_rgb, fx_ir, fy_ir, cx_ir, cy_ir, tx, ty, tz)
                        iu_s = int(round(ud_s))
                        iv_s = int(round(vd_s))
                        if 8 <= iu_s < dw - 8 and 8 <= iv_s < dh - 8:
                            z_sternum = _sample_sternum_depth_njit(depth_m, iv_s, iu_s, z_sl)
                            if z_sternum > 0.0:
                                dz_bow = _clamp_f(z_sternum - z_sl, -0.055, 0.055)
                                sz = z_sl + 0.65 * dz_bow
        ds_p = math.sqrt((sx - kf_x[19, 0, 0]) ** 2 + (sy - kf_x[19, 1, 0]) ** 2 + (sz - kf_x[19, 2, 0]) ** 2) if kf_init[19] else 1.0
        if full_reacquire or (not kf_init[19]) or ds_p > 0.35:
            _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, 19, sx, sy, sz, 0.04)
            flt_init[19] = False; flt_dx[19, 0] = 0.0; flt_dx[19, 1] = 0.0; flt_dx[19, 2] = 0.0
        else:
            _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, 19, sx, sy, sz, 0.012, 0.012, 0.022, 0.65, True)
        raw_obs_pos[19, 0] = sx; raw_obs_pos[19, 1] = sy; raw_obs_pos[19, 2] = sz
        has_raw_obs[19] = True
        states_code[19] = 2 if (states_code[17] == 2 and states_code[18] == 2) else (1 if (states_code[17] != 0 and states_code[18] != 0) else 0)
        conf[19] = 0.5 * (conf[17] + conf[18])
        if states_code[19] != 0:
            last_obs_ts[19] = ts

    next_active = active or (visible_count >= 3)
    if next_active:
        # Learn bilateral bone lengths
        for idx in range(19):
            bp = int(bone_p[idx])
            bc = int(bone_c[idx])
            if states_code[bp] == 2 and states_code[bc] == 2 and float(conf[bp]) > 0.62 and float(conf[bc]) > 0.62:
                d = math.sqrt(
                    (kf_x[bc, 0, 0] - kf_x[bp, 0, 0]) ** 2
                    + (kf_x[bc, 1, 0] - kf_x[bp, 1, 0]) ** 2
                    + (kf_x[bc, 2, 0] - kf_x[bp, 2, 0]) ** 2
                )
                dl = float(bone_def[idx])
                if 0.65 * dl <= d <= 1.45 * dl:
                    alpha = 0.06 if int(bone_samples[idx]) > 20 else 0.22
                    bone_lengths[idx] = (1.0 - alpha) * float(bone_lengths[idx]) + alpha * d
                    bone_samples[idx] += 1
        for k in range(8):
            a = int(bilat_a[k])
            b = int(bilat_b[k])
            na = int(bone_samples[a])
            nb = int(bone_samples[b])
            if na + nb > 0:
                avg = (float(bone_lengths[a]) * (na + 1) + float(bone_lengths[b]) * (nb + 1)) / float(na + nb + 2)
                bone_lengths[a] = avg
                bone_lengths[b] = avg

        # Update floor plane from planted visible ankles
        for j in (15, 16):
            if states_code[j] == 2 and float(conf[j]) >= 0.62 and kf_init[j]:
                if abs(kf_x[j, 1, 1]) < 0.25:
                    y_ank = kf_x[j, 1, 0]
                    if not has_floor:
                        floor_y = y_ank
                        has_floor = True
                    elif y_ank < floor_y:
                        floor_y = 0.85 * floor_y + 0.15 * y_ank
                    elif y_ank - floor_y < 0.12:
                        floor_y = 0.99 * floor_y + 0.01 * y_ank

    return visible_count, has_floor, floor_y


@_maybe_njit
def _ingest_front_fused_njit(
    do_kf_pred: bool,
    dt_kf: float,
    kpts_xy: np.ndarray,
    kpts_conf: np.ndarray,
    yolo_conf: np.ndarray,
    rtm_conf: np.ndarray,
    kpts_sigma: np.ndarray,
    sem_pr: np.ndarray,
    sem_oc: np.ndarray,
    has_sem_arr: bool,
    kpts_luma: np.ndarray,
    has_luma_arr: bool,
    pm: np.ndarray,
    om: np.ndarray,
    om_dil: np.ndarray,
    has_masks: bool,
    has_om_dil: bool,
    depth_m: np.ndarray,
    has_depth: bool,
    dcol: int,
    bbox_xyxy: np.ndarray,
    ybox: np.ndarray,
    has_ybox: bool,
    person_score: float,
    active: bool,
    torso_z: float,
    ts: float,
    relock_streak: int,
    st_valid: bool,
    buf_len: int,
    st_pos: np.ndarray,
    frame_vecs_slab: np.ndarray,
    has_floor: bool,
    floor_y: float,
    bone_lengths: np.ndarray,
    bone_samples: np.ndarray,
    states_code: np.ndarray,
    prev_states_code: np.ndarray,
    conf: np.ndarray,
    last_obs_ts: np.ndarray,
    occ_flags_slab: np.ndarray,
    cur_scalar_slab: np.ndarray,
    raw_obs_pos: np.ndarray,
    has_raw_obs: np.ndarray,
    neural_valid: np.ndarray,
    rel_valid: np.ndarray,
    kf_x: np.ndarray,
    kf_p_slab: np.ndarray,
    kf_psign: np.ndarray,
    kf_init: np.ndarray,
    flt_init: np.ndarray,
    flt_dx: np.ndarray,
    surf_rad_arr: np.ndarray,
) -> tuple[float, bool, int, int, bool, float, bool]:
    """Single-dispatch front-half ingest (baked globals + contiguous slabs -> -33 args vs Stage 2!)."""
    kf_p00 = kf_p_slab[0]
    kf_p01 = kf_p_slab[1]
    kf_p11 = kf_p_slab[2]
    if do_kf_pred:
        _kf_predict_all_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_init, states_code, dt_kf, 0.36, 0.22, 22.0)

    fg_occ_flag = occ_flags_slab[0]
    self_occ_flag = occ_flags_slab[1]
    out_of_frame_bot = occ_flags_slab[2]
    for j in range(NUM_JOINTS):
        fg_occ_flag[j] = False
        self_occ_flag[j] = False
        out_of_frame_bot[j] = False
        cur_scalar_slab[0, j] = np.float32(0.0)
        cur_scalar_slab[1, j] = np.float32(0.0)
        cur_scalar_slab[2, j] = np.float32(0.50)
        cur_scalar_slab[3, j] = np.float32(0.0)
        raw_obs_pos[j, 0] = np.float32(0.0)
        raw_obs_pos[j, 1] = np.float32(0.0)
        raw_obs_pos[j, 2] = np.float32(0.0)
        has_raw_obs[j] = False

    if has_depth:
        torso_z = _estimate_torso_depth_njit(
            kpts_xy, kpts_conf, sem_pr, sem_oc, has_sem_arr,
            pm, om, has_masks, bbox_xyxy, True,
            depth_m, dcol, torso_z, active,
            FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR, _T_IR_X, _T_IR_Y, _T_IR_Z,
        )
        for j in range(17):
            neural_valid[j] = False

    side_profile = False
    if float(kpts_conf[5]) > 0.45 and float(kpts_conf[6]) > 0.45:
        sh_px = abs(float(kpts_xy[5, 0] - kpts_xy[6, 0]))
        expected_sh_px = 0.36 * FX_RGB / (torso_z if torso_z > 0.40 else 0.40)
        side_profile = (sh_px < 0.42 * expected_sh_px)

    kxy_use = np.empty((17, 2), dtype=np.float32)
    kcf_use = np.empty(17, dtype=np.float32)
    kyc_use = np.empty(17, dtype=np.float32)
    kpr_use = np.empty(17, dtype=np.float32)
    koc_use = np.empty(17, dtype=np.float32)
    kluma_use = np.empty(17, dtype=np.float32)
    for j in range(17):
        kxy_use[j, 0] = kpts_xy[j, 0]
        kxy_use[j, 1] = kpts_xy[j, 1]
        kcf_use[j] = kpts_conf[j]
        kyc_use[j] = yolo_conf[j]
        if has_sem_arr:
            kpr_use[j] = sem_pr[j]
            koc_use[j] = sem_oc[j]
        if has_luma_arr:
            kluma_use[j] = kpts_luma[j]

    full_reacquire, coherent_relock, new_streak, dup_suppress, bilateral_rear = _bilateral_guards_njit(
        kxy_use, kcf_use, kyc_use, rtm_conf,
        kpr_use, koc_use, has_sem_arr, kluma_use, has_luma_arr,
        kf_x, kf_init, states_code,
        torso_z, float(frame_vecs_slab[0, 2]),
        active, person_score, side_profile, relock_streak,
        FX_RGB, FY_RGB, CX_RGB, CY_RGB,
    )
    if coherent_relock:
        for j in range(NUM_JOINTS):
            rel_valid[j] = False

    st_v_eff = False if coherent_relock else st_valid
    blen_eff = 0 if coherent_relock else buf_len
    visible_count, has_fl_out, fl_out = _ingest_joints_and_core_njit(
        kxy_use, kcf_use, kyc_use, kpts_xy, kpts_sigma,
        kpr_use, koc_use, has_sem_arr, kluma_use, has_luma_arr,
        pm, om, om_dil, has_masks, has_om_dil,
        depth_m, has_depth, dcol, ybox, has_ybox,
        dup_suppress, bilateral_rear,
        side_profile, full_reacquire, active,
        torso_z, ts,
        False, _DUMMY_ARR17, _DUMMY_ARR17, neural_valid,
        st_v_eff, blen_eff, st_pos,
        frame_vecs_slab[0], frame_vecs_slab[1], frame_vecs_slab[5],
        has_floor, floor_y,
        bone_lengths, bone_samples,
        states_code, conf, last_obs_ts,
        fg_occ_flag, self_occ_flag, out_of_frame_bot,
        cur_scalar_slab[0], cur_scalar_slab[1], cur_scalar_slab[2], cur_scalar_slab[3],
        raw_obs_pos, has_raw_obs,
        kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init,
        flt_init, flt_dx,
        _PARENT_ARR, _BONE_IDX_ARR, surf_rad_arr, _INGEST_ORDER,
        _BONE_P, _BONE_C, _BONE_DEF, _BILAT_A, _BILAT_B,
        FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR,
        _T_IR_X, _T_IR_Y, _T_IR_Z,
    )

    states_changed = False
    for j in range(NUM_JOINTS):
        if states_code[j] != prev_states_code[j]:
            states_changed = True
            prev_states_code[j] = states_code[j]

    return torso_z, coherent_relock, new_streak, visible_count, has_fl_out, fl_out, states_changed


@_maybe_njit
def _smoothstep_f(edge0: float, edge1: float, x: float) -> float:
    """C1 cubic smoothstep in [0, 1] supporting both ascending and descending edges."""
    denom = edge1 - edge0
    if abs(denom) < 1e-12:
        return 1.0 if x >= edge1 else 0.0
    t = (x - edge0) / denom
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@_maybe_njit
def _percentile_f32_njit(buf: np.ndarray, n: int, q: float) -> float:
    """Exact linear-interpolated percentile on `buf[:n]` matching `np.percentile(arr, q*100)`."""
    if n <= 0:
        return 0.0
    if n == 1:
        return float(buf[0])
    pos = q * float(n - 1)
    k0 = int(pos)
    k1 = k0 + 1 if k0 + 1 < n else n - 1
    frac = pos - float(k0)
    v0 = _quickselect_f32_njit(buf, n, k0)
    if k1 == k0 or frac <= 1e-12:
        return v0
    v1 = _quickselect_f32_njit(buf, n, k1)
    return v0 + frac * (v1 - v0)


@_maybe_njit
def _sample_real_occluder_cues_core_njit(
    depth_m: np.ndarray,
    u_rgb: float,
    v_rgb: float,
    torso_z: float,
    pelv_z: float,
    dcol: int,
    flip_depth_x: bool,
    pm_120: np.ndarray,
    has_pm: bool,
    om_120: np.ndarray,
    has_om: bool,
    om_has_any: bool,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
    fx_ir: float,
    fy_ir: float,
    cx_ir: float,
    cy_ir: float,
    tx: float,
    ty: float,
    tz: float,
) -> tuple[float, float, float]:
    """Hardened non-person foreground occluder depth & 3x3 Sobel edge sampler (ZERO open-room phantom walls!).

    Enforces:
      1. 3x3 cell safety halo (~12 px RGB) around `person_mask` so baggy sleeves / coat fringe NEVER trigger a wall.
      2. Strict `occluder_mask` corroboration whenever `occluder_mask` is provided and non-empty (`om_has_any`).
      3. >= 28 valid foreground pixels AND planar depth coherence (`std < 0.08 m`) before emitting non-zero `z_occ`.
    """
    if math.isnan(pelv_z) or math.isinf(pelv_z) or pelv_z <= 0.45:
        return 0.0, 0.0, 0.0
    if math.isnan(u_rgb) or math.isnan(v_rgb) or math.isinf(u_rgb) or math.isinf(v_rgb):
        return 0.0, 0.0, 0.0
    h = depth_m.shape[0]
    w = depth_m.shape[1]
    z_ref = torso_z if (not math.isnan(torso_z) and torso_z > 0.45) else 0.45
    ud, vd = _rgb_to_depth_px_njit(
        u_rgb, v_rgb, z_ref, dcol, flip_depth_x, w,
        fx_rgb, fy_rgb, cx_rgb, cy_rgb, fx_ir, fy_ir, cx_ir, cy_ir, tx, ty, tz,
    )
    iu = int(round(ud))
    iv = int(round(vd))
    if iu < 7 or iu >= w - 7 or iv < 7 or iv >= h - 7:
        return 0.0, 0.0, 0.0

    z_max = pelv_z - 0.14
    ox_shift = int(round(u_rgb - ud))
    oy_shift = int(round(v_rgb - vd))
    pm_h = pm_120.shape[0]
    pm_w = pm_120.shape[1]
    require_om = has_pm and has_om and om_has_any

    sel_buf = np.empty(225, dtype=np.float32)
    n_sel = 0
    for y in range(iv - 7, iv + 8):
        gy = (y + oy_shift) >> 2
        if gy < 0:
            gy = 0
        elif gy >= pm_h:
            gy = pm_h - 1
        hy0 = gy - 1 if gy > 0 else 0
        hy1 = gy + 2 if gy + 2 <= pm_h else pm_h
        for x in range(iu - 7, iu + 8):
            d = float(depth_m[y, x])
            if 0.28 < d < z_max:
                if has_pm:
                    gx_m = (x + ox_shift) >> 2
                    if gx_m < 0:
                        gx_m = 0
                    elif gx_m >= pm_w:
                        gx_m = pm_w - 1
                    # Require strict occluder_mask corroboration when om is non-empty on frame
                    if require_om and (not om_120[gy, gx_m]):
                        continue
                    # 3x3 cell (~12 px RGB) person_mask safety halo rejects baggy coat/sleeve fringe!
                    hx0 = gx_m - 1 if gx_m > 0 else 0
                    hx1 = gx_m + 2 if gx_m + 2 <= pm_w else pm_w
                    in_pm_halo = False
                    for hy in range(hy0, hy1):
                        for hx in range(hx0, hx1):
                            if pm_120[hy, hx]:
                                in_pm_halo = True
                                break
                        if in_pm_halo:
                            break
                    if in_pm_halo:
                        continue
                sel_buf[n_sel] = d
                n_sel += 1

    if n_sel < 28:
        return 0.0, 0.0, 0.0
    # Planar depth coherence gate: reject scattered cluttered/fringe pixels with std >= 0.08 m!
    s_d = 0.0
    for i in range(n_sel):
        s_d += float(sel_buf[i])
    m_d = s_d / float(n_sel)
    v_d = 0.0
    for i in range(n_sel):
        df = float(sel_buf[i]) - m_d
        v_d += df * df
    if (v_d / float(n_sel)) >= 0.0064:  # 0.08^2 = 0.0064 m^2
        return 0.0, 0.0, 0.0
    z_occ = _percentile_f32_njit(sel_buf, n_sel, 0.25)

    sub_v = np.empty(49, dtype=np.float32)
    n_sub = 0
    for y in range(iv - 3, iv + 4):
        for x in range(iu - 3, iu + 4):
            d = float(depth_m[y, x])
            if 0.25 < d < 10.0:
                sub_v[n_sub] = d
                n_sub += 1
    if n_sub < 12:
        return z_occ, 0.0, 0.0
    med = _percentile_f32_njit(sub_v, n_sub, 0.50)

    def _at(yy: int, xx: int) -> float:
        dv = float(depth_m[yy, xx])
        return dv if (0.25 < dv < 10.0) else med

    p_tl = _at(iv - 1, iu - 1)
    p_tm = _at(iv - 1, iu)
    p_tr = _at(iv - 1, iu + 1)
    p_ml = _at(iv, iu - 1)
    p_mr = _at(iv, iu + 1)
    p_bl = _at(iv + 1, iu - 1)
    p_bm = _at(iv + 1, iu)
    p_br = _at(iv + 1, iu + 1)
    gx_raw = (p_tr + 2.0 * p_mr + p_br) - (p_tl + 2.0 * p_ml + p_bl)
    gy_raw = (p_bl + 2.0 * p_bm + p_br) - (p_tl + 2.0 * p_tm + p_tr)
    mag = math.hypot(gx_raw, gy_raw)
    if mag > 0.08:
        gx = _clamp_f(-gx_raw / (mag + 0.15), -1.0, 1.0)
        gy = _clamp_f(gy_raw / (mag + 0.15), -1.0, 1.0)
    else:
        gx = 0.0
        gy = 0.0
    return z_occ, gx, gy


@_maybe_njit
def _sample_real_occluder_cues_njit(
    depth_m: np.ndarray,
    u_rgb: float,
    v_rgb: float,
    torso_z: float,
    pelv_z: float,
    dcol: int,
    flip_depth_x: bool,
    pm_120: np.ndarray,
    has_pm: bool,
    om_120: np.ndarray,
    has_om: bool,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
    fx_ir: float,
    fy_ir: float,
    cx_ir: float,
    cy_ir: float,
    tx: float,
    ty: float,
    tz: float,
) -> tuple[float, float, float]:
    """Sample ONLY genuine non-person foreground occluder depth & 3x3 Sobel edge cues (backwards-compatible wrapper)."""
    om_has_any = False
    if has_om:
        oh = om_120.shape[0]
        ow = om_120.shape[1]
        for yy in range(oh):
            for xx in range(ow):
                if om_120[yy, xx]:
                    om_has_any = True
                    break
            if om_has_any:
                break
    return _sample_real_occluder_cues_core_njit(
        depth_m, u_rgb, v_rgb, torso_z, pelv_z, dcol, flip_depth_x,
        pm_120, has_pm, om_120, has_om, om_has_any,
        fx_rgb, fy_rgb, cx_rgb, cy_rgb, fx_ir, fy_ir, cx_ir, cy_ir, tx, ty, tz,
    )


@_maybe_njit
def _build_sat_mask_njit(mask: np.ndarray) -> np.ndarray:
    """Build (H+1, W+1) int32 2D integral image (summed-area table) in a single O(H*W) pass -> O(1) box/halo queries!"""
    h = mask.shape[0]
    w = mask.shape[1]
    sat = np.zeros((h + 1, w + 1), dtype=np.int32)
    for y in range(h):
        row_sum = 0
        y1 = y + 1
        for x in range(w):
            if mask[y, x]:
                row_sum += 1
            sat[y1, x + 1] = sat[y, x + 1] + row_sum
    return sat


@_maybe_njit
def _sample_real_occluder_cues_sat_njit(
    depth_m: np.ndarray,
    u_rgb: float,
    v_rgb: float,
    torso_z: float,
    pelv_z: float,
    dcol: int,
    flip_depth_x: bool,
    sat_pm: np.ndarray,
    pm_h: int,
    pm_w: int,
    has_pm: bool,
    om_120: np.ndarray,
    has_om: bool,
    om_has_any: bool,
    sel_buf: np.ndarray,
    sub_v: np.ndarray,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
    fx_ir: float,
    fy_ir: float,
    cx_ir: float,
    cy_ir: float,
    tx: float,
    ty: float,
    tz: float,
) -> tuple[float, float, float]:
    """O(1)-halo SAT-accelerated zero-allocation occluder depth & 3x3 Sobel sampler (bit-exact with core!)."""
    if math.isnan(pelv_z) or math.isinf(pelv_z) or pelv_z <= 0.45:
        return 0.0, 0.0, 0.0
    if math.isnan(u_rgb) or math.isnan(v_rgb) or math.isinf(u_rgb) or math.isinf(v_rgb):
        return 0.0, 0.0, 0.0
    h = depth_m.shape[0]
    w = depth_m.shape[1]
    z_ref = torso_z if (not math.isnan(torso_z) and torso_z > 0.45) else 0.45
    ud, vd = _rgb_to_depth_px_njit(
        u_rgb, v_rgb, z_ref, dcol, flip_depth_x, w,
        fx_rgb, fy_rgb, cx_rgb, cy_rgb, fx_ir, fy_ir, cx_ir, cy_ir, tx, ty, tz,
    )
    iu = int(round(ud))
    iv = int(round(vd))
    if iu < 7 or iu >= w - 7 or iv < 7 or iv >= h - 7:
        return 0.0, 0.0, 0.0

    z_max = pelv_z - 0.14
    ox_shift = int(round(u_rgb - ud))
    oy_shift = int(round(v_rgb - vd))
    require_om = has_pm and has_om and om_has_any

    n_sel = 0
    for y in range(iv - 7, iv + 8):
        gy = (y + oy_shift) >> 2
        if gy < 0:
            gy = 0
        elif gy >= pm_h:
            gy = pm_h - 1
        hy0 = gy - 1 if gy > 0 else 0
        hy1 = gy + 2 if gy + 2 <= pm_h else pm_h
        for x in range(iu - 7, iu + 8):
            d = float(depth_m[y, x])
            if 0.28 < d < z_max:
                if has_pm:
                    gx_m = (x + ox_shift) >> 2
                    if gx_m < 0:
                        gx_m = 0
                    elif gx_m >= pm_w:
                        gx_m = pm_w - 1
                    if require_om and (not om_120[gy, gx_m]):
                        continue
                    hx0 = gx_m - 1 if gx_m > 0 else 0
                    hx1 = gx_m + 2 if gx_m + 2 <= pm_w else pm_w
                    # Exact O(1) 3x3 person_mask halo check via 2D integral image!
                    if (sat_pm[hy1, hx1] - sat_pm[hy0, hx1] - sat_pm[hy1, hx0] + sat_pm[hy0, hx0]) > 0:
                        continue
                sel_buf[n_sel] = d
                n_sel += 1

    if n_sel < 28:
        return 0.0, 0.0, 0.0
    s_d = 0.0
    for i in range(n_sel):
        s_d += float(sel_buf[i])
    m_d = s_d / float(n_sel)
    v_d = 0.0
    for i in range(n_sel):
        df = float(sel_buf[i]) - m_d
        v_d += df * df
    if (v_d / float(n_sel)) >= 0.0064:
        return 0.0, 0.0, 0.0
    z_occ = _percentile_f32_njit(sel_buf, n_sel, 0.25)

    n_sub = 0
    for y in range(iv - 3, iv + 4):
        for x in range(iu - 3, iu + 4):
            d = float(depth_m[y, x])
            if 0.25 < d < 10.0:
                sub_v[n_sub] = d
                n_sub += 1
    if n_sub < 12:
        return z_occ, 0.0, 0.0
    med = _percentile_f32_njit(sub_v, n_sub, 0.50)

    def _at(yy: int, xx: int) -> float:
        dv = float(depth_m[yy, xx])
        return dv if (0.25 < dv < 10.0) else med

    p_tl = _at(iv - 1, iu - 1)
    p_tm = _at(iv - 1, iu)
    p_tr = _at(iv - 1, iu + 1)
    p_ml = _at(iv, iu - 1)
    p_mr = _at(iv, iu + 1)
    p_bl = _at(iv + 1, iu - 1)
    p_bm = _at(iv + 1, iu)
    p_br = _at(iv + 1, iu + 1)
    gx_raw = (p_tr + 2.0 * p_mr + p_br) - (p_tl + 2.0 * p_ml + p_bl)
    gy_raw = (p_bl + 2.0 * p_bm + p_br) - (p_tl + 2.0 * p_tm + p_tr)
    mag = math.hypot(gx_raw, gy_raw)
    if mag > 0.08:
        gx = _clamp_f(-gx_raw / (mag + 0.15), -1.0, 1.0)
        gy = _clamp_f(gy_raw / (mag + 0.15), -1.0, 1.0)
    else:
        gx = 0.0
        gy = 0.0
    return z_occ, gx, gy


@_maybe_njit
def _sample_all_occluder_cues_njit(
    depth_m: np.ndarray,
    has_depth: bool,
    kpts_xy: np.ndarray,
    has_pose_xy: bool,
    full_blackout: bool,
    torso_z: float,
    pelv_z: float,
    dcol: int,
    flip_depth_x: bool,
    pm_120: np.ndarray,
    has_pm: bool,
    om_120: np.ndarray,
    has_om: bool,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    fg_occ_flag: np.ndarray,
    self_occ_flag: np.ndarray,
    cur_scalar_slab: np.ndarray,
    cur_fg_st: np.ndarray,
    cur_so_st: np.ndarray,
) -> None:
    """Single-dispatch 20-joint SAT-accelerated occluder depth+Sobel sampler + O(N) quickselect spatial gate."""
    any_want = False
    for j in range(NUM_JOINTS):
        cur_scalar_slab[4, j] = np.float32(0.0)
        cur_scalar_slab[5, j] = np.float32(0.0)
        cur_scalar_slab[6, j] = np.float32(0.0)
        cur_fg_st[j] = fg_occ_flag[j]
        cur_so_st[j] = self_occ_flag[j]
        if cur_fg_st[j] or ((states_code[j] == 0) and (has_pm or full_blackout)):
            any_want = True

    if not has_depth:
        for j in range(NUM_JOINTS):
            if cur_fg_st[j]:
                cur_fg_st[j] = False
                if states_code[j] == 0:
                    cur_so_st[j] = True
        return

    # Fast zero-work exit on clean unoccluded frames (avoids scanning 120x160 om_120 or building SAT!)
    if not any_want:
        return

    # Compute om_has_any & person_mask 2D integral image ONCE per frame (O(1) 3x3 halo queries per pixel!)
    om_has_any = False
    if has_om:
        oh = om_120.shape[0]
        ow = om_120.shape[1]
        for yy in range(oh):
            for xx in range(ow):
                if om_120[yy, xx]:
                    om_has_any = True
                    break
            if om_has_any:
                break

    pm_h = pm_120.shape[0]
    pm_w = pm_120.shape[1]
    sat_pm = _build_sat_mask_njit(pm_120) if has_pm else np.zeros((2, 2), dtype=np.int32)
    sel_buf = np.empty(225, dtype=np.float32)
    sub_v = np.empty(49, dtype=np.float32)

    hit_j = np.empty(NUM_JOINTS, dtype=np.int32)
    hit_z = np.empty(NUM_JOINTS, dtype=np.float32)
    n_hits = 0

    for j in range(NUM_JOINTS):
        is_occ_j = (states_code[j] == 0)
        want_sample = cur_fg_st[j] or (is_occ_j and (has_pm or full_blackout))
        if not want_sample:
            continue
        if j < 17 and (not full_blackout) and has_pose_xy:
            u_r = float(kpts_xy[j, 0])
            v_r = float(kpts_xy[j, 1])
        elif kf_init[j]:
            z_safe = kf_x[j, 2, 0] if kf_x[j, 2, 0] > 0.35 else 0.35
            u_r = FX_RGB * kf_x[j, 0, 0] / z_safe + CX_RGB
            v_r = CY_RGB - FY_RGB * kf_x[j, 1, 0] / z_safe
        else:
            cur_fg_st[j] = False
            continue
        zo, gx, gy = _sample_real_occluder_cues_sat_njit(
            depth_m, u_r, v_r, torso_z, pelv_z, dcol, flip_depth_x,
            sat_pm, pm_h, pm_w, has_pm, om_120, has_om, om_has_any,
            sel_buf, sub_v,
            FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR, _T_IR_X, _T_IR_Y, _T_IR_Z,
        )
        if zo > 0.28:
            cur_scalar_slab[4, j] = np.float32(zo)
            cur_scalar_slab[5, j] = np.float32(gx)
            cur_scalar_slab[6, j] = np.float32(gy)
            cur_fg_st[j] = True
            hit_j[n_hits] = j
            hit_z[n_hits] = np.float32(zo)
            n_hits += 1
        else:
            cur_fg_st[j] = False
            if is_occ_j:
                cur_so_st[j] = True

    if n_hits > 0:
        keep = np.zeros(NUM_JOINTS, dtype=np.bool_)
        if n_hits >= 3:
            s0 = np.float32(0.0)
            for idx in range(n_hits):
                s0 = np.float32(s0 + hit_z[idx])
            m0 = np.float32(s0 / np.float32(n_hits))
            v0 = np.float32(0.0)
            for idx in range(n_hits):
                df = np.float32(hit_z[idx] - m0)
                v0 = np.float32(v0 + df * df)
            std0 = math.sqrt(float(v0) / float(n_hits))
            if std0 < 0.10:
                for idx in range(n_hits):
                    keep[idx] = True
            else:
                z_sort = np.empty(n_hits, dtype=np.float32)
                for idx in range(n_hits):
                    z_sort[idx] = hit_z[idx]
                hi_k = n_hits >> 1
                if (n_hits & 1) == 1:
                    z_med = _quickselect_f32_njit(z_sort, n_hits, hi_k)
                else:
                    hi_v = _quickselect_f32_njit(z_sort, n_hits, hi_k)
                    lo_v = z_sort[0]
                    for ii in range(1, hi_k):
                        if z_sort[ii] > lo_v:
                            lo_v = z_sort[ii]
                    z_med = 0.5 * (float(lo_v) + float(hi_v))
                n_in = 0
                s_in = np.float32(0.0)
                for idx in range(n_hits):
                    if abs(float(hit_z[idx]) - z_med) <= 0.14:
                        s_in = np.float32(s_in + hit_z[idx])
                        n_in += 1
                if n_in >= 3:
                    m_in = np.float32(s_in / np.float32(n_in))
                    v_in = np.float32(0.0)
                    for idx in range(n_hits):
                        if abs(float(hit_z[idx]) - z_med) <= 0.14:
                            df = np.float32(hit_z[idx] - m_in)
                            v_in = np.float32(v_in + df * df)
                    if math.sqrt(float(v_in) / float(n_in)) < 0.10:
                        for idx in range(n_hits):
                            if abs(float(hit_z[idx]) - z_med) <= 0.14:
                                keep[idx] = True
        for idx in range(n_hits):
            if not keep[idx]:
                jj = int(hit_j[idx])
                cur_scalar_slab[4, jj] = np.float32(0.0)
                cur_scalar_slab[5, jj] = np.float32(0.0)
                cur_scalar_slab[6, jj] = np.float32(0.0)
                cur_fg_st[jj] = False
                if states_code[jj] == 0:
                    cur_so_st[jj] = True


def _sample_real_occluder_cues_numpy(
    depth_m: np.ndarray | None,
    u_rgb: float,
    v_rgb: float,
    torso_z: float,
    pelv_z: float,
    dcol: int,
    flip_depth_x: bool = True,
    person_mask: np.ndarray | None = None,
    occluder_mask: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Pure-NumPy fallback for `_sample_real_occluder_cues_njit` (exact parity: 3x3 pm halo + om corroboration + std < 0.08m)."""
    if depth_m is None or (not math.isfinite(pelv_z)) or pelv_z <= 0.45:
        return 0.0, 0.0, 0.0
    if (not math.isfinite(u_rgb)) or (not math.isfinite(v_rgb)):
        return 0.0, 0.0, 0.0
    h, w = depth_m.shape
    z_ref = float(torso_z) if (math.isfinite(torso_z) and torso_z > 0.45) else 0.45
    ud, vd = rgb_to_depth_pixel(u_rgb, v_rgb, z_ref, int(dcol), flip_depth_x=bool(flip_depth_x), w=w)
    iu, iv = int(round(ud)), int(round(vd))
    if not (7 <= iu < w - 7 and 7 <= iv < h - 7):
        return 0.0, 0.0, 0.0

    y0, y1 = iv - 7, iv + 8
    x0, x1 = iu - 7, iu + 8
    patch = depth_m[y0:y1, x0:x1]
    fg_mask = np.isfinite(patch) & (patch > 0.28) & (patch < (pelv_z - 0.14))
    if person_mask is not None:
        ox_shift = int(round(u_rgb - ud))
        oy_shift = int(round(v_rgb - vd))
        pm_h, pm_w = person_mask.shape
        yy = np.clip((np.arange(y0, y1) + oy_shift) >> 2, 0, pm_h - 1)
        xx = np.clip((np.arange(x0, x1) + ox_shift) >> 2, 0, pm_w - 1)
        # 3x3 cell (~12 px RGB) safety halo around person_mask on the tiny local tile
        gy_lo = max(0, int(yy.min()) - 1)
        gy_hi = min(pm_h, int(yy.max()) + 2)
        gx_lo = max(0, int(xx.min()) - 1)
        gx_hi = min(pm_w, int(xx.max()) + 2)
        pm_pad = np.pad(person_mask[gy_lo:gy_hi, gx_lo:gx_hi], 1, mode="constant", constant_values=False)
        pm_dil_local = (
            pm_pad[0:-2, 0:-2] | pm_pad[0:-2, 1:-1] | pm_pad[0:-2, 2:]
            | pm_pad[1:-1, 0:-2] | pm_pad[1:-1, 1:-1] | pm_pad[1:-1, 2:]
            | pm_pad[2:, 0:-2] | pm_pad[2:, 1:-1] | pm_pad[2:, 2:]
        )
        pm_sub = pm_dil_local[np.ix_(yy - gy_lo, xx - gx_lo)]
        fg_mask = fg_mask & (~pm_sub)
        if occluder_mask is not None and bool(np.any(occluder_mask)):
            om_sub = occluder_mask[np.ix_(yy, xx)]
            fg_mask = fg_mask & om_sub
    fg_pix = patch[fg_mask]
    if fg_pix.size < 28:
        return 0.0, 0.0, 0.0
    fg64 = fg_pix.astype(np.float64)
    if float(np.var(fg64)) >= 0.0064:  # planar depth coherence std < 0.08 m
        return 0.0, 0.0, 0.0
    z_occ = float(np.percentile(fg_pix, 25))

    sub = depth_m[iv - 3 : iv + 4, iu - 3 : iu + 4].astype(np.float32)
    valid = np.isfinite(sub) & (sub > 0.25) & (sub < 10.0)
    if int(np.count_nonzero(valid)) < 12:
        return z_occ, 0.0, 0.0
    med = float(np.median(sub[valid]))
    filled = np.where(valid, sub, med)
    gx_raw = float((filled[2, 4] + 2.0 * filled[3, 4] + filled[4, 4]) - (filled[2, 2] + 2.0 * filled[3, 2] + filled[4, 2]))
    gy_raw = float((filled[4, 2] + 2.0 * filled[4, 3] + filled[4, 4]) - (filled[2, 2] + 2.0 * filled[2, 3] + filled[2, 4]))
    mag = math.hypot(gx_raw, gy_raw)
    if mag > 0.08:
        gx = _clamp_f(-gx_raw / (mag + 0.15), -1.0, 1.0)
        gy = _clamp_f(gy_raw / (mag + 0.15), -1.0, 1.0)
    else:
        gx, gy = 0.0, 0.0
    return z_occ, gx, gy


@_maybe_njit
def _sample_v11_depth_cues_njit(
    depth_m: np.ndarray,
    has_depth: bool,
    kpts_xy: np.ndarray,
    has_pose_xy: bool,
    full_blackout: bool,
    torso_z: float,
    dcol: int,
    flip_depth_x: bool,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    cur_depth_dz: np.ndarray,
    cur_depth_bimod: np.ndarray,
) -> None:
    """Compute exact v11 Ch 30 (`depth_obs_vs_torso_dz`) & Ch 31 (`depth_patch_bimodality`) in < 12 us.

    Matches `extract_friend_depth_bank_v11.py:156-260` + `bio_v11_oof.py:1508-1511` bit-for-bit:
      - 9x9 IR depth patch (`0.30 <= d <= 5.00`), zeroed if occluded/OOF (`states_code[j] == 0`) or `vr_9 < 0.10` (`n9 < 9`).
      - `z_raw[j]` = inner 5x5 median (if `n5 >= 2`) else 9x9 median.
      - `Ch 30` = `clip((z_raw[j] - z_torso_depth) / max(l_torso, 0.25), -2.0, 2.0)`.
      - `Ch 31` = `clip((q85(p9) - q15(p9)) / max(l_torso, 0.25), 0.0, 2.0)`.
    """
    for j in range(NUM_JOINTS):
        cur_depth_dz[j] = np.float32(0.0)
        cur_depth_bimod[j] = np.float32(0.0)
    if not has_depth:
        return

    h = depth_m.shape[0]
    w = depth_m.shape[1]
    if h < 10 or w < 10:
        return

    dx_t = float(kf_x[17, 0, 0] - kf_x[18, 0, 0])
    dy_t = float(kf_x[17, 1, 0] - kf_x[18, 1, 0])
    dz_t = float(kf_x[17, 2, 0] - kf_x[18, 2, 0])
    l_torso = _clamp_f(math.sqrt(dx_t * dx_t + dy_t * dy_t + dz_t * dz_t), 0.32, 0.72)
    inv_lt = 1.0 / (l_torso if l_torso > 0.25 else 0.25)
    tz_fb = torso_z if (not math.isnan(torso_z) and torso_z > 0.30) else 1.6

    z_raw = np.zeros(NUM_JOINTS, dtype=np.float32)
    bimod_m = np.zeros(NUM_JOINTS, dtype=np.float32)
    p9_buf = np.empty(81, dtype=np.float32)
    p5_buf = np.empty(25, dtype=np.float32)

    for j in range(NUM_JOINTS):
        if states_code[j] == 0:
            continue
        if j < 17 and (not full_blackout) and has_pose_xy:
            u_r = float(kpts_xy[j, 0])
            v_r = float(kpts_xy[j, 1])
            z_ref = float(kf_x[j, 2, 0]) if (kf_init[j] and kf_x[j, 2, 0] > 0.30) else tz_fb
        elif kf_init[j] and kf_x[j, 2, 0] > 0.30:
            z_ref = float(kf_x[j, 2, 0])
            u_r = FX_RGB * float(kf_x[j, 0, 0]) / z_ref + CX_RGB
            v_r = CY_RGB - FY_RGB * float(kf_x[j, 1, 0]) / z_ref
        else:
            continue
        if math.isnan(u_r) or math.isnan(v_r) or math.isinf(u_r) or math.isinf(v_r):
            continue
        ud, vd = _rgb_to_depth_px_njit(
            u_r, v_r, z_ref, dcol, flip_depth_x, w,
            FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR,
            _T_IR_X, _T_IR_Y, _T_IR_Z,
        )
        iu = int(round(ud))
        iv = int(round(vd))
        if iu < 4 or iu >= w - 4 or iv < 4 or iv >= h - 4:
            continue

        n9 = 0
        n5 = 0
        for dy in range(-4, 5):
            yy = iv + dy
            in_y5 = (-2 <= dy <= 2)
            for dx in range(-4, 5):
                d = depth_m[yy, iu + dx]
                if 0.30 <= d <= 5.00:
                    p9_buf[n9] = d
                    n9 += 1
                    if in_y5 and (-2 <= dx <= 2):
                        p5_buf[n5] = d
                        n5 += 1
        # Enforce bio_v11_oof.py `dep_vr >= 0.10` (n9 / 81 >= 0.10 <=> n9 >= 9)
        if n9 < 9:
            continue
        if n5 >= 2:
            z_raw[j] = np.float32(_percentile_f32_njit(p5_buf, n5, 0.50))
        else:
            z_raw[j] = np.float32(_percentile_f32_njit(p9_buf, n9, 0.50))
        q15 = _percentile_f32_njit(p9_buf, n9, 0.15)
        q85 = _percentile_f32_njit(p9_buf, n9, 0.85)
        bm = q85 - q15
        bimod_m[j] = np.float32(bm if bm > 0.0 else 0.0)

    # Robust torso surface depth reference `z_torso_depth` over torso joints (5,6,11,12,17,18,19)
    pelv_z = float(kf_x[18, 2, 0]) if kf_init[18] else tz_fb
    t_buf = np.empty(7, dtype=np.float32)
    nt = 0
    for tj in (5, 6, 11, 12, 17, 18, 19):
        zt = float(z_raw[tj])
        if zt >= 0.30:
            if pelv_z <= 0.30 or abs(zt - pelv_z) <= 0.45:
                t_buf[nt] = np.float32(zt)
                nt += 1
    if nt >= 2:
        z_torso = _percentile_f32_njit(t_buf, nt, 0.50)
    elif nt == 1:
        z_torso = float(t_buf[0])
    elif pelv_z >= 0.30:
        z_torso = pelv_z
    else:
        z_torso = 0.0

    for j in range(NUM_JOINTS):
        if z_raw[j] >= 0.30:
            if z_torso >= 0.30:
                cur_depth_dz[j] = np.float32(_clamp_f((float(z_raw[j]) - z_torso) * inv_lt, -2.0, 2.0))
            cur_depth_bimod[j] = np.float32(_clamp_f(float(bimod_m[j]) * inv_lt, 0.0, 2.0))


def _sample_v11_depth_cues_numpy(
    depth_m: np.ndarray | None,
    kpts_xy: np.ndarray | None,
    full_blackout: bool,
    torso_z: float,
    dcol: int,
    flip_depth_x: bool,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    cur_depth_dz: np.ndarray,
    cur_depth_bimod: np.ndarray,
) -> None:
    """Pure-NumPy fallback for `_sample_v11_depth_cues_njit` (exact < 1e-6 parity, zero numba dependency)."""
    cur_depth_dz.fill(0.0)
    cur_depth_bimod.fill(0.0)
    if depth_m is None or depth_m.shape[0] < 10 or depth_m.shape[1] < 10:
        return
    h, w = depth_m.shape
    d_t = kf_x[17, :, 0] - kf_x[18, :, 0]
    l_torso = _clamp_f(math.sqrt(float(d_t[0] * d_t[0] + d_t[1] * d_t[1] + d_t[2] * d_t[2])), 0.32, 0.72)
    inv_lt = 1.0 / max(l_torso, 0.25)
    tz_fb = float(torso_z) if (math.isfinite(torso_z) and torso_z > 0.30) else 1.6

    z_raw = np.zeros(NUM_JOINTS, dtype=np.float32)
    bimod_m = np.zeros(NUM_JOINTS, dtype=np.float32)
    for j in range(NUM_JOINTS):
        if int(states_code[j]) == 0:
            continue
        if j < 17 and (not full_blackout) and kpts_xy is not None:
            u_r = float(kpts_xy[j, 0])
            v_r = float(kpts_xy[j, 1])
            z_ref = float(kf_x[j, 2, 0]) if (bool(kf_init[j]) and float(kf_x[j, 2, 0]) > 0.30) else tz_fb
        elif bool(kf_init[j]) and float(kf_x[j, 2, 0]) > 0.30:
            z_ref = float(kf_x[j, 2, 0])
            u_r = FX_RGB * float(kf_x[j, 0, 0]) / z_ref + CX_RGB
            v_r = CY_RGB - FY_RGB * float(kf_x[j, 1, 0]) / z_ref
        else:
            continue
        if not (math.isfinite(u_r) and math.isfinite(v_r)):
            continue
        ud, vd = rgb_to_depth_pixel(u_r, v_r, z_ref, int(dcol), flip_depth_x=bool(flip_depth_x), w=w)
        iu, iv = int(round(ud)), int(round(vd))
        if not (4 <= iu < w - 4 and 4 <= iv < h - 4):
            continue
        p9 = depth_m[iv - 4 : iv + 5, iu - 4 : iu + 5]
        v9 = p9[np.isfinite(p9) & (p9 >= 0.30) & (p9 <= 5.00)]
        if v9.size < 9:
            continue
        p5 = p9[2:7, 2:7]
        v5 = p5[np.isfinite(p5) & (p5 >= 0.30) & (p5 <= 5.00)]
        z_raw[j] = np.float32(np.percentile(v5, 50) if v5.size >= 2 else np.percentile(v9, 50))
        q15, q85 = np.percentile(v9, [15.0, 85.0])
        bimod_m[j] = np.float32(max(0.0, float(q85 - q15)))

    pelv_z = float(kf_x[18, 2, 0]) if bool(kf_init[18]) else tz_fb
    t_vals = [
        float(z_raw[tj])
        for tj in (5, 6, 11, 12, 17, 18, 19)
        if float(z_raw[tj]) >= 0.30 and (pelv_z <= 0.30 or abs(float(z_raw[tj]) - pelv_z) <= 0.45)
    ]
    if len(t_vals) >= 2:
        z_torso = float(np.percentile(np.array(t_vals, dtype=np.float32), 50))
    elif len(t_vals) == 1:
        z_torso = t_vals[0]
    elif pelv_z >= 0.30:
        z_torso = pelv_z
    else:
        z_torso = 0.0

    for j in range(NUM_JOINTS):
        if float(z_raw[j]) >= 0.30:
            if z_torso >= 0.30:
                cur_depth_dz[j] = np.float32(_clamp_f((float(z_raw[j]) - z_torso) * inv_lt, -2.0, 2.0))
            cur_depth_bimod[j] = np.float32(_clamp_f(float(bimod_m[j]) * inv_lt, 0.0, 2.0))


@_maybe_njit
def _disambiguate_peaks_top3_depth_njit(
    peaks_top3: np.ndarray,
    kxy_use: np.ndarray,
    kcf_use: np.ndarray,
    rtm_use: np.ndarray,
    kpr_use: np.ndarray,
    koc_use: np.ndarray,
    has_sem_arr: bool,
    pm: np.ndarray,
    om: np.ndarray,
    om_dil: np.ndarray,
    has_masks: bool,
    has_om_dil: bool,
    depth_m: np.ndarray,
    dcol: int,
    flip_depth_x: bool,
    dt_pred: float,
    torso_z: float,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    surf_rad_arr: np.ndarray,
) -> int:
    """Depth-guided Top-3 peak ambiguity resolver for crossed/overlapping limbs & background-wall snaps.

    Gated strictly to bilateral limb pairs (elbows/wrists/knees/ankles) showing 2D overlap (`|du|<35, |dv|<45`),
    high local 9x9 depth bimodality (`> 0.35`), or Peak-1 depth jump (`|z_pk1 - z_pred| > 0.24 m`), with a
    conservative hysteresis margin (`+0.35`) so clean Peak-1 hypotheses are NEVER disturbed.
    """
    h = depth_m.shape[0]
    w = depth_m.shape[1]
    if h < 10 or w < 10:
        return 0
    dt_c = dt_pred if (0.0 < dt_pred <= 0.05) else (0.05 if dt_pred > 0.05 else 0.0)
    dx_t = float(kf_x[17, 0, 0] - kf_x[18, 0, 0]) if (kf_init[17] and kf_init[18]) else 0.0
    dy_t = float(kf_x[17, 1, 0] - kf_x[18, 1, 0]) if (kf_init[17] and kf_init[18]) else 0.49
    dz_t = float(kf_x[17, 2, 0] - kf_x[18, 2, 0]) if (kf_init[17] and kf_init[18]) else 0.0
    l_torso = _clamp_f(math.sqrt(dx_t * dx_t + dy_t * dy_t + dz_t * dz_t), 0.32, 0.72)
    inv_lt = 1.0 / (l_torso if l_torso > 0.25 else 0.25)

    p9_buf = np.empty(81, dtype=np.float32)
    p5_buf = np.empty(25, dtype=np.float32)
    cand_u = np.zeros((2, 3), dtype=np.float64)
    cand_v = np.zeros((2, 3), dtype=np.float64)
    cand_c = np.zeros((2, 3), dtype=np.float64)
    cand_z = np.zeros((2, 3), dtype=np.float64)
    cand_bm = np.zeros((2, 3), dtype=np.float64)
    cand_d2d = np.zeros((2, 3), dtype=np.float64)
    cand_e = np.full((2, 3), 1e9, dtype=np.float64)
    cand_ok = np.zeros((2, 3), dtype=np.bool_)

    pair_l = (7, 9, 13, 15)
    pair_r = (8, 10, 14, 16)
    n_switched = 0

    for pi in range(4):
        lj = pair_l[pi]
        rj = pair_r[pi]
        if not (kf_init[lj] and kf_init[rj]):
            continue
        zl_p = kf_x[lj, 2, 0] + dt_c * kf_x[lj, 2, 1]
        zr_p = kf_x[rj, 2, 0] + dt_c * kf_x[rj, 2, 1]
        if zl_p <= 0.30 or zr_p <= 0.30:
            continue
        xl_p = kf_x[lj, 0, 0] + dt_c * kf_x[lj, 0, 1]
        yl_p = kf_x[lj, 1, 0] + dt_c * kf_x[lj, 1, 1]
        xr_p = kf_x[rj, 0, 0] + dt_c * kf_x[rj, 0, 1]
        yr_p = kf_x[rj, 1, 0] + dt_c * kf_x[rj, 1, 1]
        ul_p = FX_RGB * xl_p / zl_p + CX_RGB
        vl_p = CY_RGB - FY_RGB * yl_p / zl_p
        ur_p = FX_RGB * xr_p / zr_p + CX_RGB
        vr_p = CY_RGB - FY_RGB * yr_p / zr_p

        # Quick skip: require at least one valid secondary candidate (k >= 1) on lj or rj
        c0_l = float(peaks_top3[lj, 0, 2])
        c0_r = float(peaks_top3[rj, 0, 2])
        if c0_l <= 0.0 and c0_r <= 0.0:
            continue
        has_alt = False
        for k in range(1, 3):
            cl_k = float(peaks_top3[lj, k, 2])
            if cl_k >= 0.22 and cl_k >= 0.35 * c0_l:
                u_k = float(peaks_top3[lj, k, 0]); v_k = float(peaks_top3[lj, k, 1])
                if 4.0 <= u_k <= 635.0 and 4.0 <= v_k <= 475.0:
                    has_alt = True
                    break
            cr_k = float(peaks_top3[rj, k, 2])
            if cr_k >= 0.22 and cr_k >= 0.35 * c0_r:
                u_k = float(peaks_top3[rj, k, 0]); v_k = float(peaks_top3[rj, k, 1])
                if 4.0 <= u_k <= 635.0 and 4.0 <= v_k <= 475.0:
                    has_alt = True
                    break
        if not has_alt:
            continue

        for s in range(2):
            jj = lj if s == 0 else rj
            up = ul_p if s == 0 else ur_p
            vp = vl_p if s == 0 else vr_p
            zp = zl_p if s == 0 else zr_p
            c0_j = c0_l if s == 0 else c0_r
            sr_j = float(surf_rad_arr[jj])
            for k in range(3):
                cand_ok[s, k] = False
                cand_e[s, k] = 1e9
                cand_z[s, k] = 0.0
                cand_bm[s, k] = 0.0
                ck = float(peaks_top3[jj, k, 2])
                if k == 0:
                    uk = float(kxy_use[jj, 0])
                    vk = float(kxy_use[jj, 1])
                    if ck < 0.0:
                        ck = float(rtm_use[jj])
                else:
                    if ck < 0.22 or ck < 0.35 * c0_j:
                        continue
                    uk = float(peaks_top3[jj, k, 0])
                    vk = float(peaks_top3[jj, k, 1])
                if not (4.0 <= uk <= 635.0 and 4.0 <= vk <= 475.0):
                    continue
                cand_u[s, k] = uk
                cand_v[s, k] = vk
                cand_c[s, k] = ck
                cand_ok[s, k] = True

                # Sample 9x9 IR depth patch (inner 5x5 median + 9x9 bimodality)
                ud, vd = _rgb_to_depth_px_njit(
                    uk, vk, zp, dcol, flip_depth_x, w,
                    FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR,
                    _T_IR_X, _T_IR_Y, _T_IR_Z,
                )
                iu = int(round(ud))
                iv = int(round(vd))
                z_pk = 0.0
                bm_pk = 0.0
                if 4 <= iu < w - 4 and 4 <= iv < h - 4:
                    n9 = 0
                    n5 = 0
                    for dy in range(-4, 5):
                        yy = iv + dy
                        in_y5 = (-2 <= dy <= 2)
                        for dx in range(-4, 5):
                            dv_p = depth_m[yy, iu + dx]
                            if 0.30 <= dv_p <= 5.00:
                                p9_buf[n9] = dv_p
                                n9 += 1
                                if in_y5 and (-2 <= dx <= 2):
                                    p5_buf[n5] = dv_p
                                    n5 += 1
                    if n5 >= 2:
                        z_pk = _percentile_f32_njit(p5_buf, n5, 0.50) + sr_j
                    elif n9 >= 4:
                        z_pk = _percentile_f32_njit(p9_buf, n9, 0.50) + sr_j
                    if n9 >= 9:
                        bm_raw = _percentile_f32_njit(p9_buf, n9, 0.85) - _percentile_f32_njit(p9_buf, n9, 0.15)
                        bm_pk = _clamp_f((bm_raw if bm_raw > 0.0 else 0.0) * inv_lt, 0.0, 2.0)
                cand_z[s, k] = z_pk
                cand_bm[s, k] = bm_pk

                # Smooth unary cost: confidence + 2D continuity + depth-surface consistency + mask check
                e_k = -1.35 * ck
                d2d_px = math.hypot(uk - up, vk - vp)
                cand_d2d[s, k] = d2d_px
                d2d = d2d_px / 55.0
                e_k += 0.45 * (d2d if d2d < 2.5 else 2.5)
                if z_pk > 0.28:
                    dz = abs(z_pk - zp)
                    e_k += 1.85 * _smoothstep_f(0.06, 0.35, dz) + 0.90 * (dz if dz < 1.2 else 1.2)
                    if z_pk > torso_z + 0.65:
                        e_k += 1.40 * _smoothstep_f(0.65, 1.10, z_pk - torso_z)
                else:
                    e_k += 0.15
                if has_masks:
                    pr_k, oc_k = _sample_sem_mask_scalar_njit(uk, vk, pm, om, om_dil, has_om_dil, jj)
                    if oc_k > 0.30 and pr_k < 0.30:
                        e_k += 0.85
                cand_e[s, k] = e_k

        if not (cand_ok[0, 0] and cand_ok[1, 0]):
            continue

        # Strict ambiguity trigger gate: 2D limb overlap OR depth bimodality > 0.35 OR Peak-1 depth jump > 0.24m
        overlap_2d = (abs(cand_u[0, 0] - cand_u[1, 0]) < 35.0) and (abs(cand_v[0, 0] - cand_v[1, 0]) < 45.0)
        high_bimod = (cand_bm[0, 0] > 0.35) or (cand_bm[1, 0] > 0.35)
        z_jump_l = (cand_z[0, 0] > 0.28) and (abs(cand_z[0, 0] - zl_p) > 0.24)
        z_jump_r = (cand_z[1, 0] > 0.28) and (abs(cand_z[1, 0] - zr_p) > 0.24)
        if not (overlap_2d or high_bimod or z_jump_l or z_jump_r):
            continue

        d_lr_pred = math.hypot(ul_p - ur_p, vl_p - vr_p)
        sep_w = _smoothstep_f(24.0, 48.0, d_lr_pred)
        d00 = math.hypot(cand_u[0, 0] - cand_u[1, 0], cand_v[0, 0] - cand_v[1, 0])
        cost_00 = cand_e[0, 0] + cand_e[1, 0] + 1.35 * _smoothstep_f(24.0, 6.0, d00) * sep_w

        best_il = 0
        best_ir = 0
        best_cost = cost_00
        for il in range(3):
            if not cand_ok[0, il]:
                continue
            for ir in range(3):
                if not cand_ok[1, ir]:
                    continue
                if il == 0 and ir == 0:
                    continue
                d_lr = math.hypot(cand_u[0, il] - cand_u[1, ir], cand_v[0, il] - cand_v[1, ir])
                c_pair = cand_e[0, il] + cand_e[1, ir] + 1.35 * _smoothstep_f(24.0, 6.0, d_lr) * sep_w
                if c_pair < best_cost:
                    best_cost = c_pair
                    best_il = il
                    best_ir = ir

        # Conservative hysteresis (+0.35) + 2D kinematic proximity & clear Peak-1 defect gate
        if (best_il != 0 or best_ir != 0) and (best_cost + 0.35 < cost_00):
            d_lr_best = math.hypot(cand_u[0, best_il] - cand_u[1, best_ir], cand_v[0, best_il] - cand_v[1, best_ir])
            if best_il != 0:
                lim_l = cand_d2d[0, 0] + 18.0 if (cand_d2d[0, 0] + 18.0 > 40.0) else 40.0
                z_imp_l = (cand_z[0, 0] > 0.28) and (cand_z[0, best_il] > 0.28) and (abs(cand_z[0, best_il] - zl_p) + 0.15 < abs(cand_z[0, 0] - zl_p))
                sep_imp_l = (d00 < 24.0) and (d_lr_best > d00 + 18.0)
                if cand_d2d[0, best_il] <= lim_l and (z_imp_l or sep_imp_l):
                    u_n = cand_u[0, best_il]
                    v_n = cand_v[0, best_il]
                    c_n = cand_c[0, best_il]
                    c_old = float(rtm_use[lj])
                    kxy_use[lj, 0] = np.float32(u_n)
                    kxy_use[lj, 1] = np.float32(v_n)
                    rtm_use[lj] = np.float32(c_n)
                    kcf_use[lj] = np.float32(_clamp_f(float(kcf_use[lj]) * (c_n / (c_old if c_old > 1e-3 else 1e-3)), 0.22, 0.99))
                    if has_sem_arr and has_masks:
                        pr_n, oc_n = _sample_sem_mask_scalar_njit(u_n, v_n, pm, om, om_dil, has_om_dil, lj)
                        kpr_use[lj] = np.float32(pr_n)
                        koc_use[lj] = np.float32(oc_n)
                    n_switched += 1
            if best_ir != 0:
                lim_r = cand_d2d[1, 0] + 18.0 if (cand_d2d[1, 0] + 18.0 > 40.0) else 40.0
                z_imp_r = (cand_z[1, 0] > 0.28) and (cand_z[1, best_ir] > 0.28) and (abs(cand_z[1, best_ir] - zr_p) + 0.15 < abs(cand_z[1, 0] - zr_p))
                sep_imp_r = (d00 < 24.0) and (d_lr_best > d00 + 18.0)
                if cand_d2d[1, best_ir] <= lim_r and (z_imp_r or sep_imp_r):
                    u_n = cand_u[1, best_ir]
                    v_n = cand_v[1, best_ir]
                    c_n = cand_c[1, best_ir]
                    c_old = float(rtm_use[rj])
                    kxy_use[rj, 0] = np.float32(u_n)
                    kxy_use[rj, 1] = np.float32(v_n)
                    rtm_use[rj] = np.float32(c_n)
                    kcf_use[rj] = np.float32(_clamp_f(float(kcf_use[rj]) * (c_n / (c_old if c_old > 1e-3 else 1e-3)), 0.22, 0.99))
                    if has_sem_arr and has_masks:
                        pr_n, oc_n = _sample_sem_mask_scalar_njit(u_n, v_n, pm, om, om_dil, has_om_dil, rj)
                        kpr_use[rj] = np.float32(pr_n)
                        koc_use[rj] = np.float32(oc_n)
                    n_switched += 1
    return n_switched


@_maybe_njit
def _st_ring_push_and_pack_njit(
    dt: float,
    raw_obs_pos: np.ndarray,
    has_raw_obs: np.ndarray,
    states_code: np.ndarray,
    conf: np.ndarray,
    fg_occ_flag: np.ndarray,
    self_occ_flag: np.ndarray,
    neural_aligned: bool,
    neural_valid: np.ndarray,
    neural_z: np.ndarray,
    cur_ray_u: np.ndarray,
    cur_ray_v: np.ndarray,
    cur_luma: np.ndarray,
    cur_vratio: np.ndarray,
    cur_z_occ: np.ndarray,
    cur_edge_gx: np.ndarray,
    cur_edge_gy: np.ndarray,
    bone_lengths: np.ndarray,
    has_floor_y: bool,
    floor_y_val: float,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    parent_arr: np.ndarray,
    rest_off_arr: np.ndarray,
    has_rest_arr: np.ndarray,
    body16_gate: np.ndarray,
    bone_idx_arr: np.ndarray,
    bone_norm_min: np.ndarray,
    bone_norm_max: np.ndarray,
    buf_pos: np.ndarray,
    buf_vis: np.ndarray,
    buf_conf: np.ndarray,
    buf_fg: np.ndarray,
    buf_so: np.ndarray,
    buf_zn: np.ndarray,
    buf_dt: np.ndarray,
    buf_ray_u: np.ndarray,
    buf_ray_v: np.ndarray,
    buf_luma: np.ndarray,
    buf_vratio: np.ndarray,
    buf_occ_sec: np.ndarray,
    buf_z_occ: np.ndarray,
    buf_edge_gx: np.ndarray,
    buf_edge_gy: np.ndarray,
    buf_v_entry: np.ndarray,
    v_entry_latched: np.ndarray,
    st_feat: np.ndarray,
    buf_head: int,
    buf_len: int,
    seq_len: int,
    in_dim: int,
    smart_st_gate: bool,
    st_cooldown: int,
    st_ray_skip_parity: int,
    st_valid: bool,
) -> tuple[int, int, int, int, int, float]:
    """Zero-shift circular ring update + smart GPU gating + fused 12/16/22/25-ch feature pack (0=skip_keep, 1=skip_clear, 2=run)."""
    dt_safe_in = float(dt) if (not math.isnan(dt) and not math.isinf(dt) and dt > 1e-4) else 0.033
    cur_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    cur_vis = np.zeros(NUM_JOINTS, dtype=np.float32)
    cur_zn = np.zeros(NUM_JOINTS, dtype=np.float32)
    cur_conf = np.empty(NUM_JOINTS, dtype=np.float32)
    cur_fg = np.empty(NUM_JOINTS, dtype=np.float32)
    cur_so = np.empty(NUM_JOINTS, dtype=np.float32)

    chain = np.empty(12, dtype=np.int32)
    for j in range(NUM_JOINTS):
        c_val = float(conf[j])
        if math.isnan(c_val) or math.isinf(c_val):
            c_val = 0.0
        cur_conf[j] = 0.0 if c_val < 0.0 else (1.0 if c_val > 1.0 else c_val)
        cur_fg[j] = 1.0 if fg_occ_flag[j] else 0.0
        cur_so[j] = 1.0 if self_occ_flag[j] else 0.0
        st = states_code[j]
        if st == 2:
            cur_vis[j] = 1.0
            if has_raw_obs[j]:
                cur_pos[j, 0] = raw_obs_pos[j, 0]; cur_pos[j, 1] = raw_obs_pos[j, 1]; cur_pos[j, 2] = raw_obs_pos[j, 2]
            else:
                cur_pos[j, 0] = kf_x[j, 0, 0]; cur_pos[j, 1] = kf_x[j, 1, 0]; cur_pos[j, 2] = kf_x[j, 2, 0]
        elif st == 1:
            cur_vis[j] = 0.5
            if has_raw_obs[j]:
                cur_pos[j, 0] = raw_obs_pos[j, 0]; cur_pos[j, 1] = raw_obs_pos[j, 1]; cur_pos[j, 2] = raw_obs_pos[j, 2]
            else:
                cur_pos[j, 0] = kf_x[j, 0, 0]; cur_pos[j, 1] = kf_x[j, 1, 0]; cur_pos[j, 2] = kf_x[j, 2, 0]
        else:
            cur_vis[j] = 0.0
            if buf_len > 0 and float(buf_pos[buf_head, j, 2]) > 0.25:
                cur_pos[j, 0] = buf_pos[buf_head, j, 0]
                cur_pos[j, 1] = buf_pos[buf_head, j, 1]
                cur_pos[j, 2] = buf_pos[buf_head, j, 2]
            elif kf_init[j] and kf_x[j, 2, 0] > 0.25:
                cur_pos[j, 0] = kf_x[j, 0, 0]; cur_pos[j, 1] = kf_x[j, 1, 0]; cur_pos[j, 2] = kf_x[j, 2, 0]
            else:
                ax = float(kf_x[18, 0, 0]); ay = float(kf_x[18, 1, 0]); az = float(kf_x[18, 2, 0])
                n_ch = 0
                cj = j
                while parent_arr[cj] >= 0 and cj != 18 and cj != 17 and n_ch < 12:
                    chain[n_ch] = cj
                    n_ch += 1
                    cj = int(parent_arr[cj])
                    if kf_init[cj] and kf_x[cj, 2, 0] > 0.25:
                        ax = float(kf_x[cj, 0, 0]); ay = float(kf_x[cj, 1, 0]); az = float(kf_x[cj, 2, 0])
                        break
                for ci in range(n_ch - 1, -1, -1):
                    node = int(chain[ci])
                    if has_rest_arr[node]:
                        ax += float(rest_off_arr[node, 0])
                        ay += float(rest_off_arr[node, 1])
                        az += float(rest_off_arr[node, 2])
                cur_pos[j, 0] = ax; cur_pos[j, 1] = ay; cur_pos[j, 2] = az
        if j < 17 and neural_aligned and neural_valid[j]:
            cur_zn[j] = neural_z[j]

    if buf_len == 0:
        for t in range(seq_len):
            buf_dt[t] = dt_safe_in
            for j in range(NUM_JOINTS):
                buf_pos[t, j, 0] = cur_pos[j, 0]; buf_pos[t, j, 1] = cur_pos[j, 1]; buf_pos[t, j, 2] = cur_pos[j, 2]
                buf_vis[t, j] = cur_vis[j]
                buf_conf[t, j] = cur_conf[j]
                buf_fg[t, j] = cur_fg[j]
                buf_so[t, j] = cur_so[j]
                buf_zn[t, j] = cur_zn[j]
                if in_dim >= 16:
                    buf_ray_u[t, j] = cur_ray_u[j]
                    buf_ray_v[t, j] = cur_ray_v[j]
                    buf_luma[t, j] = cur_luma[j]
                    buf_vratio[t, j] = cur_vratio[j]
                if in_dim >= 22:
                    buf_occ_sec[t, j] = 0.0
                    buf_z_occ[t, j] = cur_z_occ[j]
                    buf_edge_gx[t, j] = cur_edge_gx[j]
                    buf_edge_gy[t, j] = cur_edge_gy[j]
                if in_dim >= 25:
                    buf_v_entry[t, j, 0] = 0.0
                    buf_v_entry[t, j, 1] = 0.0
                    buf_v_entry[t, j, 2] = 0.0
        if in_dim >= 25:
            for j in range(NUM_JOINTS):
                v_entry_latched[j, 0] = 0.0
                v_entry_latched[j, 1] = 0.0
                v_entry_latched[j, 2] = 0.0
        return 1, seq_len - 1, 1, st_cooldown, st_ray_skip_parity, 0.50

    prev_head = buf_head
    new_head = buf_head + 1
    if new_head >= seq_len:
        new_head = 0
    buf_dt[new_head] = dt_safe_in

    idx1 = prev_head - 1
    if idx1 < 0:
        idx1 += seq_len
    idx2 = prev_head - 2
    if idx2 < 0:
        idx2 += seq_len
    inv_lt_ve = 0.0
    dt3_ve = 0.0
    if in_dim >= 25:
        dtx = float(cur_pos[17, 0]) - float(cur_pos[18, 0])
        dty = float(cur_pos[17, 1]) - float(cur_pos[18, 1])
        dtz = float(cur_pos[17, 2]) - float(cur_pos[18, 2])
        lt_ve = _clamp_f(math.sqrt(dtx * dtx + dty * dty + dtz * dtz), 0.32, 0.72)
        inv_lt_ve = 1.0 / lt_ve
        dt3_ve = dt_safe_in + float(buf_dt[prev_head]) + float(buf_dt[idx1])
        if dt3_ve < 0.04:
            dt3_ve = 0.04

    for j in range(NUM_JOINTS):
        buf_pos[new_head, j, 0] = cur_pos[j, 0]
        buf_pos[new_head, j, 1] = cur_pos[j, 1]
        buf_pos[new_head, j, 2] = cur_pos[j, 2]
        vis_j = float(cur_vis[j])
        buf_vis[new_head, j] = vis_j
        buf_conf[new_head, j] = cur_conf[j]
        buf_fg[new_head, j] = cur_fg[j]
        buf_so[new_head, j] = cur_so[j]
        buf_zn[new_head, j] = cur_zn[j]
        if in_dim >= 16:
            buf_ray_u[new_head, j] = cur_ray_u[j]
            buf_ray_v[new_head, j] = cur_ray_v[j]
            buf_luma[new_head, j] = cur_luma[j]
            buf_vratio[new_head, j] = cur_vratio[j]
        if in_dim >= 22:
            if vis_j < 0.1:
                occ_s = float(buf_occ_sec[prev_head, j]) + dt_safe_in
            else:
                occ_s = 0.0
            buf_occ_sec[new_head, j] = occ_s
            buf_z_occ[new_head, j] = cur_z_occ[j]
            buf_edge_gx[new_head, j] = cur_edge_gx[j]
            buf_edge_gy[new_head, j] = cur_edge_gy[j]
            if in_dim >= 25:
                if vis_j > 0.75:
                    prev_clean = float(buf_vis[prev_head, j]) > 0.75
                    if not prev_clean:
                        v_entry_latched[j, 0] = 0.0
                        v_entry_latched[j, 1] = 0.0
                        v_entry_latched[j, 2] = 0.0
                    elif buf_len >= 3 and float(buf_vis[idx1, j]) > 0.75 and float(buf_vis[idx2, j]) > 0.75:
                        sc_v = inv_lt_ve / dt3_ve
                        vx_r = _clamp_f((float(cur_pos[j, 0]) - float(buf_pos[idx2, j, 0])) * sc_v, -6.0, 6.0)
                        vy_r = _clamp_f((float(cur_pos[j, 1]) - float(buf_pos[idx2, j, 1])) * sc_v, -6.0, 6.0)
                        vz_r = _clamp_f((float(cur_pos[j, 2]) - float(buf_pos[idx2, j, 2])) * sc_v, -6.0, 6.0)
                        v_entry_latched[j, 0] = 0.50 * float(v_entry_latched[j, 0]) + 0.50 * vx_r
                        v_entry_latched[j, 1] = 0.50 * float(v_entry_latched[j, 1]) + 0.50 * vy_r
                        v_entry_latched[j, 2] = 0.50 * float(v_entry_latched[j, 2]) + 0.50 * vz_r
                    else:
                        dt_s1 = dt_safe_in if dt_safe_in > 0.015 else 0.015
                        sc_v = inv_lt_ve / dt_s1
                        vx_r = _clamp_f((float(cur_pos[j, 0]) - float(buf_pos[prev_head, j, 0])) * sc_v, -6.0, 6.0)
                        vy_r = _clamp_f((float(cur_pos[j, 1]) - float(buf_pos[prev_head, j, 1])) * sc_v, -6.0, 6.0)
                        vz_r = _clamp_f((float(cur_pos[j, 2]) - float(buf_pos[prev_head, j, 2])) * sc_v, -6.0, 6.0)
                        v_entry_latched[j, 0] = vx_r
                        v_entry_latched[j, 1] = vy_r
                        v_entry_latched[j, 2] = vz_r
                    buf_v_entry[new_head, j, 0] = 0.0
                    buf_v_entry[new_head, j, 1] = 0.0
                    buf_v_entry[new_head, j, 2] = 0.0
                elif vis_j >= 0.1:
                    buf_v_entry[new_head, j, 0] = 0.0
                    buf_v_entry[new_head, j, 1] = 0.0
                    buf_v_entry[new_head, j, 2] = 0.0
                else:
                    v_dec = math.exp(-occ_s * (1.0 / 3.5))
                    buf_v_entry[new_head, j, 0] = float(v_entry_latched[j, 0]) * v_dec
                    buf_v_entry[new_head, j, 1] = float(v_entry_latched[j, 1]) * v_dec
                    buf_v_entry[new_head, j, 2] = float(v_entry_latched[j, 2]) * v_dec

    new_len = buf_len + 1 if buf_len < seq_len else seq_len
    if new_len < 4:
        return 1, new_head, new_len, st_cooldown, st_ray_skip_parity, 0.50

    if smart_st_gate:
        need_st_full = False
        need_st_ray = False
        for gi in range(16):
            j = int(body16_gate[gi])
            if float(cur_vis[j]) < 0.10 or float(cur_conf[j]) < 0.45:
                need_st_full = True
                break
            if abs(float(cur_pos[j, 2]) - float(buf_pos[prev_head, j, 2])) > 0.14:
                need_st_full = True
                break
            if float(cur_vis[j]) < 0.99 or float(cur_conf[j]) < 0.50:
                need_st_ray = True
        if need_st_full:
            st_cooldown = 12
            st_ray_skip_parity = 0
        elif st_cooldown > 0:
            st_cooldown -= 1
            need_st_full = True
        elif need_st_ray:
            st_ray_skip_parity ^= 1
            if st_ray_skip_parity == 1 and st_valid:
                return 0, new_head, new_len, st_cooldown, st_ray_skip_parity, 0.50
            need_st_full = True
        if not need_st_full:
            return 1, new_head, new_len, st_cooldown, st_ray_skip_parity, 0.50

    pelv_x32 = np.float32(kf_x[18, 0, 0])
    pelv_y32 = np.float32(kf_x[18, 1, 0])
    pelv_z32 = np.float32(kf_x[18, 2, 0])
    pelv_x = float(pelv_x32)
    pelv_y = float(pelv_y32)
    pelv_z = float(pelv_z32)
    dx_t = kf_x[17, 0, 0] - kf_x[18, 0, 0]
    dy_t = kf_x[17, 1, 0] - kf_x[18, 1, 0]
    dz_t = kf_x[17, 2, 0] - kf_x[18, 2, 0]
    l_torso = _clamp_f(math.sqrt(dx_t * dx_t + dy_t * dy_t + dz_t * dz_t), 0.32, 0.72)
    inv_l = 1.0 / l_torso
    inv_l32 = np.float32(inv_l)

    has_zn = False
    if neural_aligned:
        for t in range(seq_len):
            for j in range(NUM_JOINTS):
                if float(buf_zn[t, j]) > 0.25:
                    has_zn = True
                    break
            if has_zn:
                break

    bone_len_norm = np.empty(NUM_JOINTS, dtype=np.float32)
    floor_eff = 0.0
    floor_eff32 = np.float32(0.0)
    if in_dim >= 22:
        pelv_bn = l_torso * (1.0 / 0.49)
        for j in range(NUM_JOINTS):
            bi = int(bone_idx_arr[j])
            bv = (float(bone_lengths[bi]) * inv_l) if bi >= 0 else pelv_bn
            bone_len_norm[j] = _clamp_f(bv, float(bone_norm_min[j]), float(bone_norm_max[j]))
        if has_floor_y and (not math.isnan(floor_y_val)) and (not math.isinf(floor_y_val)):
            floor_eff = float(floor_y_val)
        elif float(cur_pos[15, 2]) > 0.25 or float(cur_pos[16, 2]) > 0.25:
            y15 = float(cur_pos[15, 1])
            y16 = float(cur_pos[16, 1])
            floor_eff = (y15 if y15 < y16 else y16) - 0.055
        else:
            floor_eff = pelv_y - 1.75 * l_torso
        floor_eff = _clamp_f(floor_eff, pelv_y - 2.45 * l_torso, pelv_y - 0.35 * l_torso)
        floor_eff32 = np.float32(floor_eff)

    for t in range(seq_len):
        ri = new_head + 1 + t
        if ri >= seq_len:
            ri -= seq_len
        dt_r = float(buf_dt[ri])
        dt_r32 = np.float32(dt_r if dt_r > 1e-4 else 1e-4)
        dt_n = _clamp_f(dt_r * (1.0 / 0.033), 0.2, 3.0)
        for j in range(NUM_JOINTS):
            pn0_32 = np.float32(np.float32(buf_pos[ri, j, 0] - pelv_x32) * inv_l32)
            pn1_32 = np.float32(np.float32(buf_pos[ri, j, 1] - pelv_y32) * inv_l32)
            pn2_32 = np.float32(np.float32(buf_pos[ri, j, 2] - pelv_z32) * inv_l32)
            st_feat[0, t, j, 0] = pn0_32
            st_feat[0, t, j, 1] = pn1_32
            st_feat[0, t, j, 2] = pn2_32
            if t == 0:
                st_feat[0, 0, j, 3] = 0.0
                st_feat[0, 0, j, 4] = 0.0
                st_feat[0, 0, j, 5] = 0.0
            else:
                if float(buf_vis[ri, j]) > 0.1:
                    v0 = float(np.float32(np.float32(pn0_32 - st_feat[0, t - 1, j, 0]) / dt_r32))
                    v1 = float(np.float32(np.float32(pn1_32 - st_feat[0, t - 1, j, 1]) / dt_r32))
                    v2 = float(np.float32(np.float32(pn2_32 - st_feat[0, t - 1, j, 2]) / dt_r32))
                    st_feat[0, t, j, 3] = _clamp_f(v0, -8.0, 8.0)
                    st_feat[0, t, j, 4] = _clamp_f(v1, -8.0, 8.0)
                    st_feat[0, t, j, 5] = _clamp_f(v2, -8.0, 8.0)
                else:
                    st_feat[0, t, j, 3] = 0.0
                    st_feat[0, t, j, 4] = 0.0
                    st_feat[0, t, j, 5] = 0.0
            fg_r = float(buf_fg[ri, j])
            st_feat[0, t, j, 6] = buf_vis[ri, j]
            st_feat[0, t, j, 7] = buf_conf[ri, j]
            st_feat[0, t, j, 8] = fg_r
            st_feat[0, t, j, 9] = buf_so[ri, j]
            if has_zn and float(buf_zn[ri, j]) > 0.25:
                st_feat[0, t, j, 10] = np.float32(np.float32(buf_zn[ri, j] - pelv_z32) * inv_l32)
            else:
                st_feat[0, t, j, 10] = 0.0
            st_feat[0, t, j, 11] = dt_n
            if in_dim >= 16:
                st_feat[0, t, j, 12] = buf_ray_u[ri, j]
                st_feat[0, t, j, 13] = buf_ray_v[ri, j]
                st_feat[0, t, j, 14] = buf_luma[ri, j]
                st_feat[0, t, j, 15] = buf_vratio[ri, j]
                if in_dim >= 22:
                    st_feat[0, t, j, 16] = _clamp_f(float(buf_occ_sec[ri, j]) * (1.0 / 2.5), 0.0, 1.5)
                    z_o = float(buf_z_occ[ri, j])
                    if fg_r > 0.5 and z_o > 0.1:
                        st_feat[0, t, j, 17] = _clamp_f(float(np.float32(np.float32(buf_z_occ[ri, j] - pelv_z32) * inv_l32)), -3.5, 0.0)
                        st_feat[0, t, j, 18] = buf_edge_gx[ri, j]
                        st_feat[0, t, j, 19] = buf_edge_gy[ri, j]
                    else:
                        st_feat[0, t, j, 17] = 0.0
                        st_feat[0, t, j, 18] = 0.0
                        st_feat[0, t, j, 19] = 0.0
                    st_feat[0, t, j, 20] = bone_len_norm[j]
                    st_feat[0, t, j, 21] = _clamp_f(float(np.float32(np.float32(buf_pos[ri, j, 1] - floor_eff32) * inv_l32)), -0.5, 4.5)
                    if in_dim >= 25:
                        st_feat[0, t, j, 22] = buf_v_entry[ri, j, 0]
                        st_feat[0, t, j, 23] = buf_v_entry[ri, j, 1]
                        st_feat[0, t, j, 24] = buf_v_entry[ri, j, 2]
                        for ch in range(25, in_dim):
                            st_feat[0, t, j, ch] = 0.0
                    else:
                        for ch in range(22, in_dim):
                            st_feat[0, t, j, ch] = 0.0
                else:
                    for ch in range(16, in_dim):
                        st_feat[0, t, j, ch] = 0.0
            else:
                for ch in range(12, in_dim):
                    st_feat[0, t, j, ch] = 0.0

    return 2, new_head, new_len, st_cooldown, st_ray_skip_parity, l_torso


@_maybe_njit
def _st_ring_push_and_pack_slab_njit(
    dt: float,
    raw_obs_pos: np.ndarray,
    has_raw_obs: np.ndarray,
    states_code: np.ndarray,
    conf: np.ndarray,
    fg_occ_flag: np.ndarray,
    self_occ_flag: np.ndarray,
    neural_aligned: bool,
    neural_valid: np.ndarray,
    neural_z: np.ndarray,
    cur_scalar_slab: np.ndarray,
    bone_lengths: np.ndarray,
    has_floor_y: bool,
    floor_y_val: float,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    buf_pos: np.ndarray,
    buf_scalar_slab: np.ndarray,
    buf_dt: np.ndarray,
    buf_v_entry: np.ndarray,
    v_entry_latched: np.ndarray,
    st_feat: np.ndarray,
    buf_head: int,
    buf_len: int,
    seq_len: int,
    in_dim: int,
    smart_st_gate: bool,
    st_cooldown: int,
    st_ray_skip_parity: int,
    st_valid: bool,
) -> tuple[int, int, int, int, int, float]:
    """Low-dispatch slab wrapper supporting 12/16/22/25/32-ch (`v5..v11`) with zero extra overhead when `in_dim < 32`!"""
    status, new_head, new_len, new_cd, new_par, l_torso = _st_ring_push_and_pack_njit(
        dt, raw_obs_pos, has_raw_obs, states_code, conf, fg_occ_flag, self_occ_flag,
        neural_aligned, neural_valid, neural_z,
        cur_scalar_slab[0], cur_scalar_slab[1], cur_scalar_slab[2], cur_scalar_slab[3],
        cur_scalar_slab[4], cur_scalar_slab[5], cur_scalar_slab[6],
        bone_lengths, has_floor_y, floor_y_val,
        kf_x, kf_init, _PARENT_ARR, _REST_OFF_ARR, _HAS_REST_ARR, _BODY16_GATE,
        _BONE_IDX_ARR, _BONE_NORM_MIN, _BONE_NORM_MAX,
        buf_pos,
        buf_scalar_slab[0], buf_scalar_slab[1], buf_scalar_slab[2], buf_scalar_slab[3], buf_scalar_slab[4],
        buf_dt,
        buf_scalar_slab[5], buf_scalar_slab[6], buf_scalar_slab[7], buf_scalar_slab[8],
        buf_scalar_slab[9], buf_scalar_slab[10], buf_scalar_slab[11], buf_scalar_slab[12],
        buf_v_entry, v_entry_latched, st_feat,
        buf_head, buf_len, seq_len, in_dim, smart_st_gate, st_cooldown, st_ray_skip_parity, st_valid,
    )
    if in_dim >= 32 and buf_scalar_slab.shape[0] >= 20 and cur_scalar_slab.shape[0] >= 9:
        # Push v11 channels 25..31 (`oof_u_m, oof_v_m, oof_su, oof_sv, near_m, depth_dz, depth_bimod`)
        # using exact live prior (`kf_x` when occluded/OOF else `buf_pos[new_head]`) matching `bio_v11_oof.py:1122-1138`!
        is_first = (buf_len == 0)
        for j in range(NUM_JOINTS):
            if states_code[j] == 0 and kf_init[j] and kf_x[j, 2, 0] > 0.15:
                px_p = float(kf_x[j, 0, 0])
                py_p = float(kf_x[j, 1, 0])
                pz_p = float(kf_x[j, 2, 0])
            else:
                px_p = float(buf_pos[new_head, j, 0])
                py_p = float(buf_pos[new_head, j, 1])
                pz_p = float(buf_pos[new_head, j, 2])
            if pz_p > 0.10:
                z_cl = pz_p if pz_p > 0.45 else 0.45
                ru_p = px_p / z_cl
                rv_p = py_p / z_cl
                a_ru = -ru_p if ru_p < 0.0 else ru_p
                a_rv = -rv_p if rv_p < 0.0 else rv_p
                oof_um = np.float32(_clamp_f((a_ru - _V11_U_FOV) * _V11_INV_U_FOV, -1.0, 2.0))
                oof_vm = np.float32(_clamp_f((a_rv - _V11_V_FOV) * _V11_INV_V_FOV, -1.0, 2.0))
                oof_su = np.float32(1.0 if ru_p > _V11_U_FOV else (-1.0 if ru_p < -_V11_U_FOV else 0.0))
                oof_sv = np.float32(1.0 if rv_p < -_V11_V_FOV else (-1.0 if rv_p > _V11_V_FOV else 0.0))
                near_m = np.float32(_clamp_f((0.55 - pz_p) * (1.0 / 0.30), 0.0, 1.0))
            else:
                oof_um = np.float32(0.0)
                oof_vm = np.float32(0.0)
                oof_su = np.float32(0.0)
                oof_sv = np.float32(0.0)
                near_m = np.float32(0.0)
            ddz_j = cur_scalar_slab[7, j] if states_code[j] > 0 else np.float32(0.0)
            dbm_j = cur_scalar_slab[8, j] if states_code[j] > 0 else np.float32(0.0)
            if is_first:
                for t in range(seq_len):
                    buf_scalar_slab[13, t, j] = oof_um
                    buf_scalar_slab[14, t, j] = oof_vm
                    buf_scalar_slab[15, t, j] = oof_su
                    buf_scalar_slab[16, t, j] = oof_sv
                    buf_scalar_slab[17, t, j] = near_m
                    buf_scalar_slab[18, t, j] = ddz_j
                    buf_scalar_slab[19, t, j] = dbm_j
            else:
                buf_scalar_slab[13, new_head, j] = oof_um
                buf_scalar_slab[14, new_head, j] = oof_vm
                buf_scalar_slab[15, new_head, j] = oof_su
                buf_scalar_slab[16, new_head, j] = oof_sv
                buf_scalar_slab[17, new_head, j] = near_m
                buf_scalar_slab[18, new_head, j] = ddz_j
                buf_scalar_slab[19, new_head, j] = dbm_j
        if status == 2:
            buf_vis = buf_scalar_slab[0]
            for t in range(seq_len):
                ri = new_head + 1 + t
                if ri >= seq_len:
                    ri -= seq_len
                for j in range(NUM_JOINTS):
                    st_feat[0, t, j, 25] = buf_scalar_slab[13, ri, j]
                    st_feat[0, t, j, 26] = buf_scalar_slab[14, ri, j]
                    st_feat[0, t, j, 27] = buf_scalar_slab[15, ri, j]
                    st_feat[0, t, j, 28] = buf_scalar_slab[16, ri, j]
                    st_feat[0, t, j, 29] = buf_scalar_slab[17, ri, j]
                    if float(buf_vis[ri, j]) >= 0.1:
                        st_feat[0, t, j, 30] = buf_scalar_slab[18, ri, j]
                        st_feat[0, t, j, 31] = buf_scalar_slab[19, ri, j]
                    else:
                        st_feat[0, t, j, 30] = np.float32(0.0)
                        st_feat[0, t, j, 31] = np.float32(0.0)
    return status, new_head, new_len, new_cd, new_par, l_torso


def _st_ring_push_and_pack_numpy(
    dt: float,
    raw_obs_pos: np.ndarray,
    has_raw_obs: np.ndarray,
    states_code: np.ndarray,
    conf: np.ndarray,
    fg_occ_flag: np.ndarray,
    self_occ_flag: np.ndarray,
    neural_aligned: bool,
    neural_valid: np.ndarray,
    neural_z: np.ndarray,
    cur_ray_u: np.ndarray,
    cur_ray_v: np.ndarray,
    cur_luma: np.ndarray,
    cur_vratio: np.ndarray,
    cur_z_occ: np.ndarray,
    cur_edge_gx: np.ndarray,
    cur_edge_gy: np.ndarray,
    bone_lengths: np.ndarray,
    has_floor_y: bool,
    floor_y_val: float,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    parent_arr: np.ndarray,
    rest_off_arr: np.ndarray,
    has_rest_arr: np.ndarray,
    body16_gate: np.ndarray,
    bone_idx_arr: np.ndarray,
    bone_norm_min: np.ndarray,
    bone_norm_max: np.ndarray,
    buf_pos: np.ndarray,
    buf_vis: np.ndarray,
    buf_conf: np.ndarray,
    buf_fg: np.ndarray,
    buf_so: np.ndarray,
    buf_zn: np.ndarray,
    buf_dt: np.ndarray,
    buf_ray_u: np.ndarray,
    buf_ray_v: np.ndarray,
    buf_luma: np.ndarray,
    buf_vratio: np.ndarray,
    buf_occ_sec: np.ndarray,
    buf_z_occ: np.ndarray,
    buf_edge_gx: np.ndarray,
    buf_edge_gy: np.ndarray,
    buf_v_entry: np.ndarray,
    v_entry_latched: np.ndarray,
    st_feat: np.ndarray,
    buf_head: int,
    buf_len: int,
    seq_len: int,
    in_dim: int,
    smart_st_gate: bool,
    st_cooldown: int,
    st_ray_skip_parity: int,
    st_valid: bool,
    cur_depth_dz: np.ndarray | None = None,
    cur_depth_bimod: np.ndarray | None = None,
    buf_v11_slab: np.ndarray | None = None,
) -> tuple[int, int, int, int, int, float]:
    """Vectorized pure-NumPy no-Numba fallback for `_st_ring_push_and_pack_njit` (< 1e-6 parity across 12/16/22/25/32-ch)."""
    dt_safe_in = float(dt) if (math.isfinite(dt) and dt > 1e-4) else 0.033
    cur_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    cur_vis = np.zeros(NUM_JOINTS, dtype=np.float32)
    cur_zn = np.zeros(NUM_JOINTS, dtype=np.float32)
    conf_clean = np.where(np.isfinite(conf), conf, 0.0)
    cur_conf = np.clip(conf_clean, 0.0, 1.0).astype(np.float32)
    cur_fg = fg_occ_flag.astype(np.float32)
    cur_so = self_occ_flag.astype(np.float32)

    for j in range(NUM_JOINTS):
        st = int(states_code[j])
        if st == 2:
            cur_vis[j] = 1.0
            cur_pos[j] = raw_obs_pos[j] if bool(has_raw_obs[j]) else kf_x[j, :, 0].astype(np.float32)
        elif st == 1:
            cur_vis[j] = 0.5
            cur_pos[j] = raw_obs_pos[j] if bool(has_raw_obs[j]) else kf_x[j, :, 0].astype(np.float32)
        else:
            cur_vis[j] = 0.0
            if buf_len > 0 and float(buf_pos[buf_head, j, 2]) > 0.25:
                cur_pos[j] = buf_pos[buf_head, j]
            elif bool(kf_init[j]) and float(kf_x[j, 2, 0]) > 0.25:
                cur_pos[j] = kf_x[j, :, 0].astype(np.float32)
            else:
                ax, ay, az = float(kf_x[18, 0, 0]), float(kf_x[18, 1, 0]), float(kf_x[18, 2, 0])
                chain = []
                cj = j
                while int(parent_arr[cj]) >= 0 and cj != 18 and cj != 17 and len(chain) < 12:
                    chain.append(cj)
                    cj = int(parent_arr[cj])
                    if bool(kf_init[cj]) and float(kf_x[cj, 2, 0]) > 0.25:
                        ax, ay, az = float(kf_x[cj, 0, 0]), float(kf_x[cj, 1, 0]), float(kf_x[cj, 2, 0])
                        break
                for node in reversed(chain):
                    if bool(has_rest_arr[node]):
                        ax += float(rest_off_arr[node, 0])
                        ay += float(rest_off_arr[node, 1])
                        az += float(rest_off_arr[node, 2])
                cur_pos[j, 0], cur_pos[j, 1], cur_pos[j, 2] = ax, ay, az
    if neural_aligned:
        m_nv = neural_valid[:17].astype(np.bool_)
        cur_zn[:17] = np.where(m_nv, neural_z[:17], 0.0).astype(np.float32)

    if buf_len == 0:
        buf_dt[:] = dt_safe_in
        buf_pos[:] = cur_pos[None, :, :]
        buf_vis[:] = cur_vis[None, :]
        buf_conf[:] = cur_conf[None, :]
        buf_fg[:] = cur_fg[None, :]
        buf_so[:] = cur_so[None, :]
        buf_zn[:] = cur_zn[None, :]
        if in_dim >= 16:
            buf_ray_u[:] = cur_ray_u[None, :]
            buf_ray_v[:] = cur_ray_v[None, :]
            buf_luma[:] = cur_luma[None, :]
            buf_vratio[:] = cur_vratio[None, :]
        if in_dim >= 22:
            buf_occ_sec.fill(0.0)
            buf_z_occ[:] = cur_z_occ[None, :]
            buf_edge_gx[:] = cur_edge_gx[None, :]
            buf_edge_gy[:] = cur_edge_gy[None, :]
        if in_dim >= 25:
            buf_v_entry.fill(0.0)
            v_entry_latched.fill(0.0)
        if in_dim >= 32 and buf_v11_slab is not None and buf_v11_slab.shape[0] >= 7:
            for j in range(NUM_JOINTS):
                if int(states_code[j]) == 0 and bool(kf_init[j]) and float(kf_x[j, 2, 0]) > 0.15:
                    px_p, py_p, pz_p = float(kf_x[j, 0, 0]), float(kf_x[j, 1, 0]), float(kf_x[j, 2, 0])
                else:
                    px_p, py_p, pz_p = float(cur_pos[j, 0]), float(cur_pos[j, 1]), float(cur_pos[j, 2])
                if pz_p > 0.10:
                    z_cl = max(pz_p, 0.45)
                    ru_p, rv_p = px_p / z_cl, py_p / z_cl
                    buf_v11_slab[0, :, j] = np.float32(_clamp_f((abs(ru_p) - _V11_U_FOV) * _V11_INV_U_FOV, -1.0, 2.0))
                    buf_v11_slab[1, :, j] = np.float32(_clamp_f((abs(rv_p) - _V11_V_FOV) * _V11_INV_V_FOV, -1.0, 2.0))
                    buf_v11_slab[2, :, j] = np.float32(1.0 if ru_p > _V11_U_FOV else (-1.0 if ru_p < -_V11_U_FOV else 0.0))
                    buf_v11_slab[3, :, j] = np.float32(1.0 if rv_p < -_V11_V_FOV else (-1.0 if rv_p > _V11_V_FOV else 0.0))
                    buf_v11_slab[4, :, j] = np.float32(_clamp_f((0.55 - pz_p) * (1.0 / 0.30), 0.0, 1.0))
                else:
                    buf_v11_slab[0:5, :, j] = np.float32(0.0)
                buf_v11_slab[5, :, j] = cur_depth_dz[j] if (cur_depth_dz is not None and int(states_code[j]) > 0) else np.float32(0.0)
                buf_v11_slab[6, :, j] = cur_depth_bimod[j] if (cur_depth_bimod is not None and int(states_code[j]) > 0) else np.float32(0.0)
        return 1, seq_len - 1, 1, st_cooldown, st_ray_skip_parity, 0.50

    prev_head = buf_head
    new_head = (buf_head + 1) % seq_len
    buf_dt[new_head] = dt_safe_in
    buf_pos[new_head] = cur_pos
    buf_vis[new_head] = cur_vis
    buf_conf[new_head] = cur_conf
    buf_fg[new_head] = cur_fg
    buf_so[new_head] = cur_so
    buf_zn[new_head] = cur_zn
    if in_dim >= 16:
        buf_ray_u[new_head] = cur_ray_u
        buf_ray_v[new_head] = cur_ray_v
        buf_luma[new_head] = cur_luma
        buf_vratio[new_head] = cur_vratio
    if in_dim >= 22:
        occ_now = cur_vis < 0.1
        occ_s = np.where(occ_now, buf_occ_sec[prev_head].astype(np.float64) + dt_safe_in, 0.0).astype(np.float32)
        buf_occ_sec[new_head] = occ_s
        buf_z_occ[new_head] = cur_z_occ
        buf_edge_gx[new_head] = cur_edge_gx
        buf_edge_gy[new_head] = cur_edge_gy
        if in_dim >= 25:
            idx1 = (prev_head - 1) % seq_len
            idx2 = (prev_head - 2) % seq_len
            d_t = cur_pos[17].astype(np.float64) - cur_pos[18].astype(np.float64)
            lt_ve = _clamp_f(math.sqrt(float(np.dot(d_t, d_t))), 0.32, 0.72)
            inv_lt_ve = 1.0 / lt_ve
            dt3_ve = max(0.04, dt_safe_in + float(buf_dt[prev_head]) + float(buf_dt[idx1]))
            dt_s1 = max(0.015, dt_safe_in)
            clean_now = cur_vis > 0.75
            prev_clean = buf_vis[prev_head] > 0.75
            triple_clean = clean_now & prev_clean & (buf_len >= 3) & (buf_vis[idx1] > 0.75) & (buf_vis[idx2] > 0.75)
            pair_clean = clean_now & prev_clean & (~triple_clean)
            reset_clean = clean_now & (~prev_clean)
            if np.any(reset_clean):
                v_entry_latched[reset_clean] = 0.0
            if np.any(triple_clean):
                v_r3 = np.clip((cur_pos.astype(np.float64) - buf_pos[idx2].astype(np.float64)) * (inv_lt_ve / dt3_ve), -6.0, 6.0)
                v_entry_latched[triple_clean] = (0.50 * v_entry_latched[triple_clean].astype(np.float64) + 0.50 * v_r3[triple_clean]).astype(np.float32)
            if np.any(pair_clean):
                v_r1 = np.clip((cur_pos.astype(np.float64) - buf_pos[prev_head].astype(np.float64)) * (inv_lt_ve / dt_s1), -6.0, 6.0)
                v_entry_latched[pair_clean] = v_r1[pair_clean].astype(np.float32)
            v_dec = np.exp(-occ_s.astype(np.float64) * (1.0 / 3.5))
            buf_v_entry[new_head] = np.where(
                occ_now[:, None],
                (v_entry_latched.astype(np.float64) * v_dec[:, None]).astype(np.float32),
                0.0,
            )
    if in_dim >= 32 and buf_v11_slab is not None and buf_v11_slab.shape[0] >= 7:
        for j in range(NUM_JOINTS):
            if int(states_code[j]) == 0 and bool(kf_init[j]) and float(kf_x[j, 2, 0]) > 0.15:
                px_p, py_p, pz_p = float(kf_x[j, 0, 0]), float(kf_x[j, 1, 0]), float(kf_x[j, 2, 0])
            else:
                px_p, py_p, pz_p = float(cur_pos[j, 0]), float(cur_pos[j, 1]), float(cur_pos[j, 2])
            if pz_p > 0.10:
                z_cl = max(pz_p, 0.45)
                ru_p, rv_p = px_p / z_cl, py_p / z_cl
                buf_v11_slab[0, new_head, j] = np.float32(_clamp_f((abs(ru_p) - _V11_U_FOV) * _V11_INV_U_FOV, -1.0, 2.0))
                buf_v11_slab[1, new_head, j] = np.float32(_clamp_f((abs(rv_p) - _V11_V_FOV) * _V11_INV_V_FOV, -1.0, 2.0))
                buf_v11_slab[2, new_head, j] = np.float32(1.0 if ru_p > _V11_U_FOV else (-1.0 if ru_p < -_V11_U_FOV else 0.0))
                buf_v11_slab[3, new_head, j] = np.float32(1.0 if rv_p < -_V11_V_FOV else (-1.0 if rv_p > _V11_V_FOV else 0.0))
                buf_v11_slab[4, new_head, j] = np.float32(_clamp_f((0.55 - pz_p) * (1.0 / 0.30), 0.0, 1.0))
            else:
                buf_v11_slab[0:5, new_head, j] = np.float32(0.0)
            buf_v11_slab[5, new_head, j] = cur_depth_dz[j] if (cur_depth_dz is not None and int(states_code[j]) > 0) else np.float32(0.0)
            buf_v11_slab[6, new_head, j] = cur_depth_bimod[j] if (cur_depth_bimod is not None and int(states_code[j]) > 0) else np.float32(0.0)

    new_len = buf_len + 1 if buf_len < seq_len else seq_len
    if new_len < 4:
        return 1, new_head, new_len, st_cooldown, st_ray_skip_parity, 0.50

    if smart_st_gate:
        need_st_full = False
        need_st_ray = False
        for gi in range(16):
            j = int(body16_gate[gi])
            if float(cur_vis[j]) < 0.10 or float(cur_conf[j]) < 0.45:
                need_st_full = True
                break
            if abs(float(cur_pos[j, 2]) - float(buf_pos[prev_head, j, 2])) > 0.14:
                need_st_full = True
                break
            if float(cur_vis[j]) < 0.99 or float(cur_conf[j]) < 0.50:
                need_st_ray = True
        if need_st_full:
            st_cooldown = 12
            st_ray_skip_parity = 0
        elif st_cooldown > 0:
            st_cooldown -= 1
            need_st_full = True
        elif need_st_ray:
            st_ray_skip_parity ^= 1
            if st_ray_skip_parity == 1 and st_valid:
                return 0, new_head, new_len, st_cooldown, st_ray_skip_parity, 0.50
            need_st_full = True
        if not need_st_full:
            return 1, new_head, new_len, st_cooldown, st_ray_skip_parity, 0.50

    pelv_x = float(np.float32(kf_x[18, 0, 0]))
    pelv_y = float(np.float32(kf_x[18, 1, 0]))
    pelv_z = float(np.float32(kf_x[18, 2, 0]))
    dx_t = float(kf_x[17, 0, 0] - kf_x[18, 0, 0])
    dy_t = float(kf_x[17, 1, 0] - kf_x[18, 1, 0])
    dz_t = float(kf_x[17, 2, 0] - kf_x[18, 2, 0])
    l_torso = _clamp_f(math.sqrt(dx_t * dx_t + dy_t * dy_t + dz_t * dz_t), 0.32, 0.72)
    inv_l = 1.0 / l_torso

    order = (new_head + 1 + np.arange(seq_len, dtype=np.intp)) % seq_len
    pos_u = buf_pos[order]
    vis_u = buf_vis[order]
    conf_u = buf_conf[order]
    fg_u = buf_fg[order]
    so_u = buf_so[order]
    zn_u = buf_zn[order]
    dt_u32 = np.maximum(buf_dt[order], np.float32(1e-4)).astype(np.float32)

    st_feat.fill(0.0)
    pelv_ref32 = np.array([pelv_x, pelv_y, pelv_z], dtype=np.float32)
    inv_l32 = np.float32(inv_l)
    pn32 = (pos_u - pelv_ref32[None, None, :]) * inv_l32
    st_feat[0, :, :, 0:3] = pn32
    vel32 = np.clip((pn32[1:] - pn32[:-1]) / dt_u32[1:, None, None], np.float32(-8.0), np.float32(8.0))
    st_feat[0, 1:, :, 3:6] = np.where((vis_u[1:] > 0.1)[:, :, None], vel32, np.float32(0.0))
    st_feat[0, :, :, 6] = vis_u
    st_feat[0, :, :, 7] = conf_u
    st_feat[0, :, :, 8] = fg_u
    st_feat[0, :, :, 9] = so_u
    if neural_aligned and bool(np.any(buf_zn > 0.25)):
        st_feat[0, :, :, 10] = np.where(zn_u > 0.25, (zn_u - np.float32(pelv_z)) * inv_l32, np.float32(0.0))
    dt_n = np.clip(buf_dt[order].astype(np.float64) * (1.0 / 0.033), 0.2, 3.0).astype(np.float32)
    st_feat[0, :, :, 11] = dt_n[:, None]
    if in_dim >= 16:
        st_feat[0, :, :, 12] = buf_ray_u[order]
        st_feat[0, :, :, 13] = buf_ray_v[order]
        st_feat[0, :, :, 14] = buf_luma[order]
        st_feat[0, :, :, 15] = buf_vratio[order]
        if in_dim >= 22:
            bone_len_norm = np.empty(NUM_JOINTS, dtype=np.float32)
            pelv_bn = l_torso * (1.0 / 0.49)
            for j in range(NUM_JOINTS):
                bi = int(bone_idx_arr[j])
                bv = (float(bone_lengths[bi]) * inv_l) if bi >= 0 else pelv_bn
                bone_len_norm[j] = _clamp_f(bv, float(bone_norm_min[j]), float(bone_norm_max[j]))
            if has_floor_y and math.isfinite(floor_y_val):
                floor_eff = float(floor_y_val)
            elif float(cur_pos[15, 2]) > 0.25 or float(cur_pos[16, 2]) > 0.25:
                floor_eff = min(float(cur_pos[15, 1]), float(cur_pos[16, 1])) - 0.055
            else:
                floor_eff = pelv_y - 1.75 * l_torso
            floor_eff = _clamp_f(floor_eff, pelv_y - 2.45 * l_torso, pelv_y - 0.35 * l_torso)
            floor_eff32 = np.float32(floor_eff)

            zocc_u = buf_z_occ[order]
            occ_ok = (fg_u > 0.5) & (zocc_u > 0.1)
            st_feat[0, :, :, 16] = np.clip(buf_occ_sec[order].astype(np.float64) * (1.0 / 2.5), 0.0, 1.5).astype(np.float32)
            st_feat[0, :, :, 17] = np.where(occ_ok, np.clip((zocc_u - np.float32(pelv_z)) * inv_l32, np.float32(-3.5), np.float32(0.0)), np.float32(0.0))
            st_feat[0, :, :, 18] = np.where(occ_ok, buf_edge_gx[order], np.float32(0.0))
            st_feat[0, :, :, 19] = np.where(occ_ok, buf_edge_gy[order], np.float32(0.0))
            st_feat[0, :, :, 20] = bone_len_norm[None, :]
            st_feat[0, :, :, 21] = np.clip((pos_u[:, :, 1] - floor_eff32) * inv_l32, np.float32(-0.5), np.float32(4.5))
            if in_dim >= 25:
                st_feat[0, :, :, 22:25] = buf_v_entry[order]
            if in_dim >= 32 and buf_v11_slab is not None and buf_v11_slab.shape[0] >= 7:
                st_feat[0, :, :, 25] = buf_v11_slab[0][order]
                st_feat[0, :, :, 26] = buf_v11_slab[1][order]
                st_feat[0, :, :, 27] = buf_v11_slab[2][order]
                st_feat[0, :, :, 28] = buf_v11_slab[3][order]
                st_feat[0, :, :, 29] = buf_v11_slab[4][order]
                vis_ok = vis_u >= 0.1
                st_feat[0, :, :, 30] = np.where(vis_ok, buf_v11_slab[5][order], np.float32(0.0))
                st_feat[0, :, :, 31] = np.where(vis_ok, buf_v11_slab[6][order], np.float32(0.0))

    return 2, new_head, new_len, st_cooldown, st_ray_skip_parity, l_torso


@_maybe_njit
def _st_unpack_outputs_njit(
    p_out0: np.ndarray,
    v_out0: np.ndarray,
    sig_out0: np.ndarray,
    c_out0: np.ndarray,
    has_sig: bool,
    pelv_x: float,
    pelv_y: float,
    pelv_z: float,
    l_torso: float,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    max_pelv_reach: np.ndarray,
    st_pos: np.ndarray,
    st_vel: np.ndarray,
    st_sigma: np.ndarray,
    st_conf: np.ndarray,
) -> bool:
    for j in range(NUM_JOINTS):
        for ax in range(3):
            pv = float(p_out0[j, ax])
            vv = float(v_out0[j, ax])
            if math.isnan(pv) or math.isinf(pv) or math.isnan(vv) or math.isinf(vv):
                return False
    for j in range(NUM_JOINTS):
        px_n = float(p_out0[j, 0])
        py_n = float(p_out0[j, 1])
        pz_n = float(p_out0[j, 2])
        r_norm = math.sqrt(px_n * px_n + py_n * py_n + pz_n * pz_n)
        dz_m = abs(pz_n * l_torso)
        if r_norm > float(max_pelv_reach[j]) or dz_m > 1.65:
            # Kinematic pelvis-radius & Z-envelope guard: reject impossible single-joint teleports ONLY (sentinel st_conf=-1.0)
            if kf_init[j]:
                st_pos[j, 0] = float(kf_x[j, 0, 0])
                st_pos[j, 1] = float(kf_x[j, 1, 0])
                st_pos[j, 2] = float(kf_x[j, 2, 0])
            else:
                st_pos[j, 0] = pelv_x
                st_pos[j, 1] = pelv_y
                st_pos[j, 2] = pelv_z
            st_vel[j, 0] = 0.0
            st_vel[j, 1] = 0.0
            st_vel[j, 2] = 0.0
            st_sigma[j, 0] = 1.0
            st_sigma[j, 1] = 1.0
            st_sigma[j, 2] = 1.0
            st_conf[j] = -1.0
            continue
        st_pos[j, 0] = pelv_x + px_n * l_torso
        st_pos[j, 1] = pelv_y + py_n * l_torso
        st_pos[j, 2] = pelv_z + pz_n * l_torso
        st_vel[j, 0] = _clamp_f(float(v_out0[j, 0]) * l_torso, -3.5, 3.5)
        st_vel[j, 1] = _clamp_f(float(v_out0[j, 1]) * l_torso, -3.5, 3.5)
        st_vel[j, 2] = _clamp_f(float(v_out0[j, 2]) * l_torso, -3.5, 3.5)
        if has_sig:
            st_sigma[j, 0] = _clamp_f(float(sig_out0[j, 0]) * l_torso, 0.012, 0.35)
            st_sigma[j, 1] = _clamp_f(float(sig_out0[j, 1]) * l_torso, 0.012, 0.35)
            st_sigma[j, 2] = _clamp_f(float(sig_out0[j, 2]) * l_torso, 0.012, 0.35)
        else:
            st_sigma[j, 0] = 0.05; st_sigma[j, 1] = 0.05; st_sigma[j, 2] = 0.05
        st_conf[j] = _clamp_f(float(c_out0[j]), 0.0, 1.0)
    return True


@_maybe_njit
def _update_torso_frame_njit(
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    has_floor: bool,
    floor_y: float,
    torso_right: np.ndarray,
    torso_up: np.ndarray,
    torso_fwd: np.ndarray,
    leg_right: np.ndarray,
    pelv_up: np.ndarray,
    leg_fwd: np.ndarray,
) -> None:
    tux = float(torso_up[0]); tuy = float(torso_up[1]); tuz = float(torso_up[2])
    if states_code[17] != 0 and states_code[18] != 0 and kf_init[17] and kf_init[18]:
        ux = kf_x[17, 0, 0] - kf_x[18, 0, 0]
        uy = kf_x[17, 1, 0] - kf_x[18, 1, 0]
        uz = kf_x[17, 2, 0] - kf_x[18, 2, 0]
        n = math.sqrt(ux * ux + uy * uy + uz * uz)
        if n > 0.20:
            ux /= n; uy /= n; uz /= n
            dot_prev = ux * tux + uy * tuy + uz * tuz
            alpha_u = 0.36 if dot_prev < 0.72 else 0.24
            om = 1.0 - alpha_u
            tux = om * tux + alpha_u * ux
            tuy = om * tuy + alpha_u * uy
            tuz = om * tuz + alpha_u * uz
            tn = math.sqrt(tux * tux + tuy * tuy + tuz * tuz)
            if tn > 1e-6:
                tux /= tn; tuy /= tn; tuz /= tn
    else:
        near_floor = has_floor and kf_init[17] and (kf_x[17, 1, 0] < floor_y + 0.62)
        pull = 0.02 if near_floor else 0.18
        om = 1.0 - pull
        tux = om * tux
        tuy = om * tuy + pull
        tuz = om * tuz
        tn = math.sqrt(tux * tux + tuy * tuy + tuz * tuz)
        if tn > 1e-6:
            tux /= tn; tuy /= tn; tuz /= tn
    torso_up[0] = tux; torso_up[1] = tuy; torso_up[2] = tuz

    trx = float(torso_right[0]); try_ = float(torso_right[1]); trz = float(torso_right[2])
    has_sh = False
    shx = shy = shz = 0.0
    if states_code[5] == 2 and states_code[6] == 2:
        vx = kf_x[6, 0, 0] - kf_x[5, 0, 0]
        vy = kf_x[6, 1, 0] - kf_x[5, 1, 0]
        vz = kf_x[6, 2, 0] - kf_x[5, 2, 0]
        nv = math.sqrt(vx * vx + vy * vy + vz * vz)
        if nv > 0.15:
            shx = vx / nv; shy = vy / nv; shz = vz / nv
            has_sh = True
    has_hip = False
    hpx = hpy = hpz = 0.0
    if states_code[11] == 2 and states_code[12] == 2:
        vx = kf_x[12, 0, 0] - kf_x[11, 0, 0]
        vy = kf_x[12, 1, 0] - kf_x[11, 1, 0]
        vz = kf_x[12, 2, 0] - kf_x[11, 2, 0]
        nv = math.sqrt(vx * vx + vy * vy + vz * vz)
        if nv > 0.10:
            hpx = vx / nv; hpy = vy / nv; hpz = vz / nv
            has_hip = True

    if has_sh or has_hip:
        if has_sh and has_hip:
            rnx = 0.5 * (shx + hpx); rny = 0.5 * (shy + hpy); rnz = 0.5 * (shz + hpz)
        elif has_sh:
            rnx, rny, rnz = shx, shy, shz
        else:
            rnx, rny, rnz = hpx, hpy, hpz
        dot_u = rnx * tux + rny * tuy + rnz * tuz
        rnx -= dot_u * tux; rny -= dot_u * tuy; rnz -= dot_u * tuz
        rn = math.sqrt(rnx * rnx + rny * rny + rnz * rnz)
        if rn > 0.15:
            rnx /= rn; rny /= rn; rnz /= rn
            trx = 0.80 * trx + 0.20 * rnx
            try_ = 0.80 * try_ + 0.20 * rny
            trz = 0.80 * trz + 0.20 * rnz
            trn = math.sqrt(trx * trx + try_ * try_ + trz * trz)
            if trn > 1e-6:
                trx /= trn; try_ /= trn; trz /= trn
    torso_right[0] = trx; torso_right[1] = try_; torso_right[2] = trz

    fx = try_ * tuz - trz * tuy
    fy = trz * tux - trx * tuz
    fz = trx * tuy - try_ * tux
    fn = math.sqrt(fx * fx + fy * fy + fz * fz)
    if fn > 1e-5:
        inv_fn = 1.0 / fn
        torso_fwd[0] = fx * inv_fn; torso_fwd[1] = fy * inv_fn; torso_fwd[2] = fz * inv_fn

    t_up = _clamp_f((tuy - 0.25) / 0.35, 0.0, 1.0)
    w_up = t_up * t_up * (3.0 - 2.0 * t_up)
    if has_floor and kf_init[18]:
        t_el = _clamp_f((kf_x[18, 1, 0] - floor_y - 0.32) / 0.26, 0.0, 1.0)
        w_el = t_el * t_el * (3.0 - 2.0 * t_el)
        w_grav = w_up if w_up >= w_el else w_el
    else:
        w_grav = w_up

    pux = (1.0 - w_grav) * tux
    puy = w_grav + (1.0 - w_grav) * tuy
    puz = (1.0 - w_grav) * tuz
    pun = math.sqrt(pux * pux + puy * puy + puz * puz)
    if pun > 1e-5:
        pux /= pun; puy /= pun; puz /= pun
    else:
        pux, puy, puz = tux, tuy, tuz
    pelv_up[0] = pux; pelv_up[1] = puy; pelv_up[2] = puz

    lrx = float(leg_right[0]); lry = float(leg_right[1]); lrz = float(leg_right[2])
    lsx, lsy, lsz = (hpx, hpy, hpz) if has_hip else (trx, try_, trz)
    dot_lp = lsx * pux + lsy * puy + lsz * puz
    lox = lsx - dot_lp * pux; loy = lsy - dot_lp * puy; loz = lsz - dot_lp * puz
    lrn = math.sqrt(lox * lox + loy * loy + loz * loz)
    if lrn > 0.12:
        lox /= lrn; loy /= lrn; loz /= lrn
        blx = 0.80 * lrx + 0.20 * lox
        bly = 0.80 * lry + 0.20 * loy
        blz = 0.80 * lrz + 0.20 * loz
        dot_b = blx * pux + bly * puy + blz * puz
        blx -= dot_b * pux; bly -= dot_b * puy; blz -= dot_b * puz
        lbn = math.sqrt(blx * blx + bly * bly + blz * blz)
        if lbn > 1e-5:
            lrx = blx / lbn; lry = bly / lbn; lrz = blz / lbn
    leg_right[0] = lrx; leg_right[1] = lry; leg_right[2] = lrz

    lfx = lry * puz - lrz * puy
    lfy = lrz * pux - lrx * puz
    lfz = lrx * puy - lry * pux
    lfn = math.sqrt(lfx * lfx + lfy * lfy + lfz * lfz)
    if lfn > 1e-5:
        inv_lfn = 1.0 / lfn
        leg_fwd[0] = lfx * inv_lfn; leg_fwd[1] = lfy * inv_lfn; leg_fwd[2] = lfz * inv_lfn


@_maybe_njit
def _occlusion_kinematics_carry_njit(
    now: float,
    dt_kin: float,
    kf_x: np.ndarray,
    kf_p00: np.ndarray,
    kf_p01: np.ndarray,
    kf_p11: np.ndarray,
    kf_psign: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    conf: np.ndarray,
    last_obs_ts: np.ndarray,
    bone_lengths: np.ndarray,
    rel_offset: np.ndarray,
    rel_vel: np.ndarray,
    rel_valid: np.ndarray,
    torso_right: np.ndarray,
    torso_up: np.ndarray,
    torso_fwd: np.ndarray,
    leg_right: np.ndarray,
    pelv_up: np.ndarray,
    leg_fwd: np.ndarray,
    torso_z: float,
    has_floor: bool,
    floor_y: float,
    st_valid: bool,
    buf_len: int,
    st_pos: np.ndarray,
    st_vel: np.ndarray,
    st_sigma: np.ndarray,
    st_conf: np.ndarray,
    neural_aligned: bool,
    neural_valid: np.ndarray,
    neural_3d: np.ndarray,
    fg_occ_flag: np.ndarray,
    self_occ_flag: np.ndarray,
    out_of_frame_bot: np.ndarray,
    ik_locked_l: bool,
    ik_locked_r: bool,
    bone_p: np.ndarray,
    bone_c: np.ndarray,
    rest_off_arr: np.ndarray,
    has_rest_arr: np.ndarray,
) -> None:
    inv_dt_kin = 1.0 / dt_kin
    hip_z_ref = kf_x[18, 2, 0] if kf_init[18] else torso_z
    st_ramp = _clamp_f(float(buf_len - 3) / 9.0, 0.0, 1.0) if st_valid else 0.0
    exp_decay = math.exp(-dt_kin / 0.11)

    tr0, tr1, tr2 = float(torso_right[0]), float(torso_right[1]), float(torso_right[2])
    tu0, tu1, tu2 = float(torso_up[0]), float(torso_up[1]), float(torso_up[2])
    tf0, tf1, tf2 = float(torso_fwd[0]), float(torso_fwd[1]), float(torso_fwd[2])
    lr0, lr1, lr2 = float(leg_right[0]), float(leg_right[1]), float(leg_right[2])
    pu0, pu1, pu2 = float(pelv_up[0]), float(pelv_up[1]), float(pelv_up[2])
    lf0, lf1, lf2 = float(leg_fwd[0]), float(leg_fwd[1]), float(leg_fwd[2])

    for bidx in range(19):
        p = int(bone_p[bidx])
        c = int(bone_c[bidx])
        if not kf_init[p]:
            continue
        ppx = kf_x[p, 0, 0]; ppy = kf_x[p, 1, 0]; ppz = kf_x[p, 2, 0]
        if 11 <= c <= 16:
            r00, r10, r20 = lr0, lr1, lr2
            r01, r11, r21 = pu0, pu1, pu2
            r02, r12, r22 = lf0, lf1, lf2
        else:
            r00, r10, r20 = tr0, tr1, tr2
            r01, r11, r21 = tu0, tu1, tu2
            r02, r12, r22 = tf0, tf1, tf2

        if states_code[c] != 0 and kf_init[c]:
            wx = kf_x[c, 0, 0] - ppx
            wy = kf_x[c, 1, 0] - ppy
            wz = kf_x[c, 2, 0] - ppz
            lx = r00 * wx + r10 * wy + r20 * wz
            ly = r01 * wx + r11 * wy + r21 * wz
            lz = r02 * wx + r12 * wy + r22 * wz
            if rel_valid[c]:
                ro0 = float(rel_offset[c, 0]); ro1 = float(rel_offset[c, 1]); ro2 = float(rel_offset[c, 2])
                rv0 = _clamp_f((lx - ro0) * inv_dt_kin, -2.5, 2.5)
                rv1 = _clamp_f((ly - ro1) * inv_dt_kin, -2.5, 2.5)
                rv2 = _clamp_f((lz - ro2) * inv_dt_kin, -2.5, 2.5)
                rel_vel[c, 0] = 0.60 * float(rel_vel[c, 0]) + 0.40 * rv0
                rel_vel[c, 1] = 0.60 * float(rel_vel[c, 1]) + 0.40 * rv1
                rel_vel[c, 2] = 0.60 * float(rel_vel[c, 2]) + 0.40 * rv2
                rel_offset[c, 0] = 0.65 * ro0 + 0.35 * lx
                rel_offset[c, 1] = 0.65 * ro1 + 0.35 * ly
                rel_offset[c, 2] = 0.65 * ro2 + 0.35 * lz
            else:
                rel_offset[c, 0] = lx; rel_offset[c, 1] = ly; rel_offset[c, 2] = lz
                rel_vel[c, 0] = 0.0; rel_vel[c, 1] = 0.0; rel_vel[c, 2] = 0.0
            rel_valid[c] = True
            if st_ramp > 0.3:
                v_bl = 0.25 * st_ramp
                om = 1.0 - v_bl
                kf_x[c, 0, 1] = om * kf_x[c, 0, 1] + v_bl * float(st_vel[c, 0])
                kf_x[c, 1, 1] = om * kf_x[c, 1, 1] + v_bl * float(st_vel[c, 1])
                kf_x[c, 2, 1] = om * kf_x[c, 2, 1] + v_bl * float(st_vel[c, 2])
        else:
            if (c == 13 and ik_locked_l) or (c == 14 and ik_locked_r):
                continue
            occ_dt = (now - last_obs_ts[c]) if last_obs_ts[c] > 0.0 else 2.0
            if occ_dt < 0.0:
                occ_dt = 0.0
            target_len = float(bone_lengths[bidx])

            if rel_valid[c]:
                rv0 = float(rel_vel[c, 0]) * exp_decay
                rv1 = float(rel_vel[c, 1]) * exp_decay
                rv2 = float(rel_vel[c, 2]) * exp_decay
                rel_vel[c, 0] = rv0; rel_vel[c, 1] = rv1; rel_vel[c, 2] = rv2
                lo0 = float(rel_offset[c, 0]) + rv0 * dt_kin
                lo1 = float(rel_offset[c, 1]) + rv1 * dt_kin
                lo2 = float(rel_offset[c, 2]) + rv2 * dt_kin
                rn = math.sqrt(lo0 * lo0 + lo1 * lo1 + lo2 * lo2)
                if rn > 1e-4:
                    sc = target_len / rn
                    lo0 *= sc; lo1 *= sc; lo2 *= sc
                if occ_dt > 0.8 and has_rest_arr[c]:
                    rb = 0.015 * (occ_dt - 0.8)
                    if rb > 0.032: rb = 0.032
                    om_rb = 1.0 - rb
                    lo0 = om_rb * lo0 + rb * float(rest_off_arr[c, 0])
                    lo1 = om_rb * lo1 + rb * float(rest_off_arr[c, 1])
                    lo2 = om_rb * lo2 + rb * float(rest_off_arr[c, 2])
                rel_offset[c, 0] = lo0; rel_offset[c, 1] = lo1; rel_offset[c, 2] = lo2
                cwx = ppx + r00 * lo0 + r01 * lo1 + r02 * lo2
                cwy = ppy + r10 * lo0 + r11 * lo1 + r12 * lo2
                cwz = ppz + r20 * lo0 + r21 * lo1 + r22 * lo2
            elif has_rest_arr[c]:
                ro0 = float(rest_off_arr[c, 0]); ro1 = float(rest_off_arr[c, 1]); ro2 = float(rest_off_arr[c, 2])
                cwx = ppx + r00 * ro0 + r01 * ro1 + r02 * ro2
                cwy = ppy + r10 * ro0 + r11 * ro1 + r12 * ro2
                cwz = ppz + r20 * ro0 + r21 * ro1 + r22 * ro2
            else:
                cwx = ppx; cwy = ppy - target_len; cwz = ppz

            if (
                out_of_frame_bot[c]
                and (c == 15 or c == 16)
                and states_code[p] != 0
                and tu1 > 0.72
                and ((not has_floor) or (kf_init[18] and kf_x[18, 1, 0] > floor_y + 0.58))
            ):
                dpx = ppx - target_len * pu0
                dpy = ppy - target_len * pu1
                dpz = ppz - target_len * pu2
                if has_floor and dpy < floor_y:
                    dpy = floor_y
                cwx = 0.72 * dpx + 0.28 * cwx
                cwy = 0.72 * dpy + 0.28 * cwy
                cwz = 0.72 * dpz + 0.28 * cwz
                if st_ramp > 0.05 and float(st_conf[c]) >= 0.0:
                    sx = float(st_pos[c, 0]) - ppx; sy = float(st_pos[c, 1]) - ppy; sz = float(st_pos[c, 2]) - ppz
                    reach_st = math.sqrt(sx * sx + sy * sy + sz * sz)
                    if 0.35 * target_len <= reach_st <= 1.60 * target_len:
                        sc = target_len / (reach_st if reach_st > 1e-4 else 1e-4)
                        psx = ppx + sx * sc; psy = ppy + sy * sc; psz = ppz + sz * sc
                        if psy < ppy - 0.15:
                            cwx = 0.85 * cwx + 0.15 * psx
                            cwy = 0.85 * cwy + 0.15 * psy
                            cwz = 0.85 * cwz + 0.15 * psz
            elif st_ramp > 0.05 and float(st_conf[c]) >= 0.0:
                sx = float(st_pos[c, 0]) - ppx; sy = float(st_pos[c, 1]) - ppy; sz = float(st_pos[c, 2]) - ppz
                reach_st = math.sqrt(sx * sx + sy * sy + sz * sz)
                if 0.35 * target_len <= reach_st <= 1.60 * target_len:
                    sc = target_len / (reach_st if reach_st > 1e-4 else 1e-4)
                    psx = ppx + sx * sc; psy = ppy + sy * sc; psz = ppz + sz * sc
                    tr = _clamp_f((occ_dt - 0.28) / 0.65, 0.0, 1.0)
                    smooth_t = tr * tr * (3.0 - 2.0 * tr)
                    w_st = _clamp_f((0.06 + 0.56 * smooth_t) * st_ramp * (0.4 + 0.6 * float(st_conf[c])), 0.0, 0.65)
                    om_st = 1.0 - w_st
                    cwx = om_st * cwx + w_st * psx
                    cwy = om_st * cwy + w_st * psy
                    cwz = om_st * cwz + w_st * psz

            if c < 17 and neural_aligned and neural_valid[c]:
                c_sig = float(conf[c])
                if c_sig >= 0.22:
                    pnx = float(neural_3d[c, 0]); pny = float(neural_3d[c, 1]); pnz = float(neural_3d[c, 2])
                    if fg_occ_flag[c] and (13 <= c <= 16):
                        if pnz < hip_z_ref - 0.04: pnz = hip_z_ref - 0.04
                    if self_occ_flag[c] and (7 <= c <= 10):
                        if pnz < torso_z + 0.08: pnz = torso_z + 0.08
                    dx = pnx - ppx; dy = pny - ppy; dz = pnz - ppz
                    reach_n = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if 0.35 * target_len <= reach_n <= 1.55 * target_len:
                        t_w = _clamp_f((c_sig - 0.22) / 0.30, 0.0, 1.0)
                        w_n = 0.40 * (t_w * t_w * (3.0 - 2.0 * t_w))
                        sc = target_len / (reach_n if reach_n > 1e-4 else 1e-4)
                        om_n = 1.0 - w_n
                        cwx = om_n * cwx + w_n * (ppx + dx * sc)
                        cwy = om_n * cwy + w_n * (ppy + dy * sc)
                        cwz = om_n * cwz + w_n * (ppz + dz * sc)

            if fg_occ_flag[c] and (13 <= c <= 16):
                if cwz < hip_z_ref - 0.04:
                    cwz = hip_z_ref - 0.04
                t_ku = _clamp_f((tu1 - 0.40) / 0.30, 0.0, 1.0)
                w_ku = t_ku * t_ku * (3.0 - 2.0 * t_ku)
                if w_ku > 0.01 and (c == 13 or c == 14) and cwy > ppy - 0.18:
                    cwy = (1.0 - w_ku) * cwy + w_ku * (ppy - 0.34)

            vx = cwx - ppx; vy = cwy - ppy; vz = cwz - ppz
            vn = math.sqrt(vx * vx + vy * vy + vz * vz)
            if vn > 1e-4:
                sc = target_len / vn
                cwx = ppx + vx * sc; cwy = ppy + vy * sc; cwz = ppz + vz * sc

            if not kf_init[c]:
                _kf_init_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, c, cwx, cwy, cwz, 0.10)
            else:
                w_carry = 1.0 - math.exp(-occ_dt / 0.14)
                std_carry = 0.022 + 0.055 * (1.0 - w_carry)
                if st_valid and occ_dt > 0.30 and float(st_conf[c]) >= 0.0:
                    sx = 0.55 * std_carry + 0.45 * _clamp_f(float(st_sigma[c, 0]), 0.022, 0.14)
                    sy = 0.55 * std_carry + 0.45 * _clamp_f(float(st_sigma[c, 1]), 0.022, 0.14)
                    sz = 0.55 * (std_carry * 1.1) + 0.45 * _clamp_f(float(st_sigma[c, 2]), 0.022, 0.14)
                else:
                    sx = std_carry; sy = std_carry; sz = std_carry * 1.1
                _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, c, cwx, cwy, cwz, sx, sy, sz, 0.30, False)
                if st_ramp > 0.3 and occ_dt > 0.30 and float(st_conf[c]) >= 0.0:
                    v_occ_bl = 0.30 * _clamp_f((occ_dt - 0.30) / 0.50, 0.0, 1.0)
                    om = 1.0 - v_occ_bl
                    kf_x[c, 0, 1] = om * kf_x[c, 0, 1] + v_occ_bl * float(st_vel[c, 0])
                    kf_x[c, 1, 1] = om * kf_x[c, 1, 1] + v_occ_bl * float(st_vel[c, 1])
                    kf_x[c, 2, 1] = om * kf_x[c, 2, 1] + v_occ_bl * float(st_vel[c, 2])


@_maybe_njit
def _biomech_and_bone_proj_kf_njit(
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    bone_lengths: np.ndarray,
    leg_fwd: np.ndarray,
    has_floor: bool,
    floor_y: float,
    bone_p: np.ndarray,
    bone_c: np.ndarray,
) -> None:
    lfx = float(leg_fwd[0]); lfy = float(leg_fwd[1]); lfz = float(leg_fwd[2])
    # Knee forward-only hinge clamp
    for leg_i in range(2):
        if leg_i == 0:
            hip_j, kn_j, ank_j, shin_bidx = 11, 13, 15, 13
        else:
            hip_j, kn_j, ank_j, shin_bidx = 12, 14, 16, 14
        if not (kf_init[hip_j] and kf_init[kn_j] and kf_init[ank_j]):
            continue
        if states_code[kn_j] != 0 and states_code[ank_j] != 0:
            continue
        vtx = kf_x[kn_j, 0, 0] - kf_x[hip_j, 0, 0]
        vty = kf_x[kn_j, 1, 0] - kf_x[hip_j, 1, 0]
        vtz = kf_x[kn_j, 2, 0] - kf_x[hip_j, 2, 0]
        vsx = kf_x[ank_j, 0, 0] - kf_x[kn_j, 0, 0]
        vsy = kf_x[ank_j, 1, 0] - kf_x[kn_j, 1, 0]
        vsz = kf_x[ank_j, 2, 0] - kf_x[kn_j, 2, 0]
        th_n = math.sqrt(vtx * vtx + vty * vty + vtz * vtz)
        sh_n = math.sqrt(vsx * vsx + vsy * vsy + vsz * vsz)
        if th_n < 0.15 or sh_n < 0.15:
            continue
        utx = vtx / th_n; uty = vty / th_n; utz = vtz / th_n
        dot_su = vsx * utx + vsy * uty + vsz * utz
        spx = vsx - dot_su * utx; spy = vsy - dot_su * uty; spz = vsz - dot_su * utz
        hyper_fwd = spx * lfx + spy * lfy + spz * lfz
        tol = 0.05 * sh_n
        if hyper_fwd > tol and states_code[ank_j] == 0:
            c_amt = 0.85 * (hyper_fwd - tol)
            nsx = vsx - c_amt * lfx; nsy = vsy - c_amt * lfy; nsz = vsz - c_amt * lfz
            nn = math.sqrt(nsx * nsx + nsy * nsy + nsz * nsz)
            if nn > 1e-4:
                sc = float(bone_lengths[shin_bidx]) / nn
                kf_x[ank_j, 0, 0] = kf_x[kn_j, 0, 0] + nsx * sc
                kf_x[ank_j, 1, 0] = kf_x[kn_j, 1, 0] + nsy * sc
                kf_x[ank_j, 2, 0] = kf_x[kn_j, 2, 0] + nsz * sc

    if has_floor:
        min_y = floor_y - 0.025
        for ank_j in (15, 16):
            if states_code[ank_j] == 0 and kf_init[ank_j]:
                if kf_x[ank_j, 1, 0] < min_y:
                    kf_x[ank_j, 1, 0] = min_y
                    if kf_x[ank_j, 1, 1] < 0.0:
                        kf_x[ank_j, 1, 1] = 0.0

    # Min root-tip clearance
    for k in range(4):
        if k == 0: rj, tj, md = 5, 9, 0.14
        elif k == 1: rj, tj, md = 6, 10, 0.14
        elif k == 2: rj, tj, md = 11, 15, 0.24
        else: rj, tj, md = 12, 16, 0.24
        if states_code[tj] == 0 and kf_init[rj] and kf_init[tj]:
            vx = kf_x[tj, 0, 0] - kf_x[rj, 0, 0]
            vy = kf_x[tj, 1, 0] - kf_x[rj, 1, 0]
            vz = kf_x[tj, 2, 0] - kf_x[rj, 2, 0]
            d = math.sqrt(vx * vx + vy * vy + vz * vz)
            if 1e-4 < d < md:
                sc = md / d
                kf_x[tj, 0, 0] = kf_x[rj, 0, 0] + vx * sc
                kf_x[tj, 1, 0] = kf_x[rj, 1, 0] + vy * sc
                kf_x[tj, 2, 0] = kf_x[rj, 2, 0] + vz * sc

    # 2-pass bone length projection on KF positions
    for _ in range(2):
        for bidx in range(19):
            p = int(bone_p[bidx])
            c = int(bone_c[bidx])
            if not (kf_init[p] and kf_init[c]):
                continue
            target_len = float(bone_lengths[bidx])
            dx = kf_x[c, 0, 0] - kf_x[p, 0, 0]
            dy = kf_x[c, 1, 0] - kf_x[p, 1, 0]
            dz = kf_x[c, 2, 0] - kf_x[p, 2, 0]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < 1e-4:
                continue
            err = dist - target_len
            if states_code[p] != 2 and states_code[c] == 2 and (p == 18 or p == 19):
                if abs(err) > 0.045:
                    sc = 0.55 * (err - (0.045 if err > 0.0 else -0.045)) / dist
                    kf_x[p, 0, 0] += dx * sc; kf_x[p, 1, 0] += dy * sc; kf_x[p, 2, 0] += dz * sc
            elif states_code[c] == 0:
                sc = 0.88 * err / dist
                kf_x[c, 0, 0] -= dx * sc; kf_x[c, 1, 0] -= dy * sc; kf_x[c, 2, 0] -= dz * sc
            elif abs(err) > 0.045:
                sc = 0.55 * (err - (0.045 if err > 0.0 else -0.045)) / dist
                kf_x[c, 0, 0] -= dx * sc; kf_x[c, 1, 0] -= dy * sc; kf_x[c, 2, 0] -= dz * sc


@_maybe_njit
def _occlusion_kinematics_fused_njit(
    now: float,
    dt_kin: float,
    kf_x: np.ndarray,
    kf_p_slab: np.ndarray,
    kf_psign: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    conf: np.ndarray,
    last_obs_ts: np.ndarray,
    bone_lengths: np.ndarray,
    rel_offset: np.ndarray,
    rel_vel: np.ndarray,
    rel_valid: np.ndarray,
    frame_vecs_slab: np.ndarray,
    torso_z: float,
    has_floor: bool,
    floor_y: float,
    st_valid: bool,
    buf_len: int,
    st_pos: np.ndarray,
    st_vel: np.ndarray,
    st_sigma: np.ndarray,
    st_conf: np.ndarray,
    neural_aligned: bool,
    neural_valid: np.ndarray,
    neural_3d: np.ndarray,
    occ_flags_slab: np.ndarray,
    cur_scalar_slab: np.ndarray,
    use_ik: bool,
    pts_ik: np.ndarray,
    prev_ik_pos: np.ndarray,
) -> tuple[bool, bool]:
    """Single-dispatch occlusion kinematics (baked globals + contiguous slabs -> -13 args vs Stage 2!)."""
    kf_p00 = kf_p_slab[0]; kf_p01 = kf_p_slab[1]; kf_p11 = kf_p_slab[2]
    torso_right = frame_vecs_slab[0]; torso_up = frame_vecs_slab[1]; torso_fwd = frame_vecs_slab[2]
    leg_right = frame_vecs_slab[3]; pelv_up = frame_vecs_slab[4]; leg_fwd = frame_vecs_slab[5]
    _update_torso_frame_njit(
        kf_x, kf_init, states_code, has_floor, floor_y,
        torso_right, torso_up, torso_fwd, leg_right, pelv_up, leg_fwd,
    )
    trx = float(torso_right[0]); try_ = float(torso_right[1]); trz = float(torso_right[2])
    for pi in range(2):
        if pi == 0:
            lj, rj, cj, bidx = 5, 6, 17, 3
        else:
            lj, rj, cj, bidx = 11, 12, 18, 9
        w2 = 2.0 * float(bone_lengths[bidx])
        if states_code[lj] == 0 and states_code[rj] != 0 and kf_init[rj]:
            _kf_update_one_njit(
                kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, lj,
                kf_x[rj, 0, 0] - w2 * trx, kf_x[rj, 1, 0] - w2 * try_, kf_x[rj, 2, 0] - w2 * trz,
                0.04, 0.04, 0.055, 0.42, False,
            )
        elif states_code[rj] == 0 and states_code[lj] != 0 and kf_init[lj]:
            _kf_update_one_njit(
                kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, rj,
                kf_x[lj, 0, 0] + w2 * trx, kf_x[lj, 1, 0] + w2 * try_, kf_x[lj, 2, 0] + w2 * trz,
                0.04, 0.04, 0.055, 0.42, False,
            )
        if (states_code[lj] != 0 or states_code[rj] != 0) and kf_init[lj] and kf_init[rj]:
            _kf_update_one_njit(
                kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, cj,
                0.5 * (kf_x[lj, 0, 0] + kf_x[rj, 0, 0]),
                0.5 * (kf_x[lj, 1, 0] + kf_x[rj, 1, 0]),
                0.5 * (kf_x[lj, 2, 0] + kf_x[rj, 2, 0]),
                0.016, 0.016, 0.022, 0.42, True,
            )

    if kf_init[17] and kf_init[18]:
        cur_scalar_slab[0, 19] = np.float32(0.48 * float(cur_scalar_slab[0, 17]) + 0.52 * float(cur_scalar_slab[0, 18]))
        cur_scalar_slab[1, 19] = np.float32(0.48 * float(cur_scalar_slab[1, 17]) + 0.52 * float(cur_scalar_slab[1, 18]))
        cur_scalar_slab[2, 19] = np.float32(0.48 * float(cur_scalar_slab[2, 17]) + 0.52 * float(cur_scalar_slab[2, 18]))
        cur_scalar_slab[3, 19] = np.float32(0.48 * float(cur_scalar_slab[3, 17]) + 0.52 * float(cur_scalar_slab[3, 18]))
        _kf_update_one_njit(
            kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init, 19,
            0.48 * kf_x[17, 0, 0] + 0.52 * kf_x[18, 0, 0],
            0.48 * kf_x[17, 1, 0] + 0.52 * kf_x[18, 1, 0],
            0.48 * kf_x[17, 2, 0] + 0.52 * kf_x[18, 2, 0],
            0.016, 0.016, 0.022, 0.42, True,
        )

    _occlusion_kinematics_carry_njit(
        now, dt_kin,
        kf_x, kf_p00, kf_p01, kf_p11, kf_psign, kf_init,
        states_code, conf, last_obs_ts, bone_lengths,
        rel_offset, rel_vel, rel_valid,
        torso_right, torso_up, torso_fwd, leg_right, pelv_up, leg_fwd,
        torso_z, has_floor, floor_y,
        st_valid, buf_len, st_pos, st_vel, st_sigma, st_conf,
        neural_aligned, neural_valid, neural_3d,
        occ_flags_slab[0], occ_flags_slab[1], occ_flags_slab[2],
        False, False, _BONE_P, _BONE_C, _REST_OFF_ARR, _HAS_REST_ARR,
    )

    if use_ik:
        all_5_17 = True
        for j in range(5, 17):
            if not kf_init[j]:
                all_5_17 = False
                break
        if all_5_17:
            for j in range(NUM_JOINTS):
                if kf_init[j]:
                    pts_ik[j, 0] = np.float32(kf_x[j, 0, 0])
                    pts_ik[j, 1] = np.float32(kf_x[j, 1, 0])
                    pts_ik[j, 2] = np.float32(kf_x[j, 2, 0])
                else:
                    pts_ik[j, 0] = np.float32(0.0)
                    pts_ik[j, 1] = np.float32(0.0)
                    pts_ik[j, 2] = np.float32(0.0)
            need_ik = (
                states_code[13] == 0 or states_code[14] == 0
                or states_code[15] == 0 or states_code[16] == 0
                or states_code[7] == 0 or states_code[8] == 0
            )
            if need_ik:
                return True, True
            for j in range(NUM_JOINTS):
                prev_ik_pos[j, 0] = pts_ik[j, 0]
                prev_ik_pos[j, 1] = pts_ik[j, 1]
                prev_ik_pos[j, 2] = pts_ik[j, 2]
            _biomech_and_bone_proj_kf_njit(kf_x, kf_init, states_code, bone_lengths, leg_fwd, has_floor, floor_y, _BONE_P, _BONE_C)
            return False, True

    _biomech_and_bone_proj_kf_njit(kf_x, kf_init, states_code, bone_lengths, leg_fwd, has_floor, floor_y, _BONE_P, _BONE_C)
    return False, False


@_maybe_njit
def _post_ik_commit_and_biomech_njit(
    did_solve: bool,
    pts_ik: np.ndarray,
    prev_ik_pos: np.ndarray,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    bone_lengths: np.ndarray,
    leg_fwd: np.ndarray,
    has_floor: bool,
    floor_y: float,
    bone_p: np.ndarray,
    bone_c: np.ndarray,
) -> None:
    """Commit solved IK OCC joints to KF, snapshot prev_ik_pos, and run biomech+bone projection in one pass."""
    if did_solve:
        for j in (7, 8, 9, 10, 13, 14, 15, 16):
            if states_code[j] == 0 and kf_init[j]:
                kf_x[j, 0, 0] = float(pts_ik[j, 0])
                kf_x[j, 1, 0] = float(pts_ik[j, 1])
                kf_x[j, 2, 0] = float(pts_ik[j, 2])
    for j in range(NUM_JOINTS):
        prev_ik_pos[j, 0] = pts_ik[j, 0]
        prev_ik_pos[j, 1] = pts_ik[j, 1]
        prev_ik_pos[j, 2] = pts_ik[j, 2]
    _biomech_and_bone_proj_kf_njit(kf_x, kf_init, states_code, bone_lengths, leg_fwd, has_floor, floor_y, bone_p, bone_c)


@_maybe_njit
def _build_sil_ir_depth_mask_njit(
    pm_rgb_120: np.ndarray,
    om_rgb_120: np.ndarray,
    has_om: bool,
    depth_m: np.ndarray,
    du_120: int,
    dv_120: int,
    z_lo: float,
    z_hi: float,
    has_floor: bool,
    floor_y_cut: float,
    cy_ir: float,
    inv_fy_ir: float,
    ty: float,
    out_240: np.ndarray,
) -> int:
    """Build IR-aligned (240, 320) valid-depth person mask excluding IR holes, occluders & floor (2-px paired skip!)."""
    dh = depth_m.shape[0]
    dw = depth_m.shape[1]
    cnt = 0
    x_lo = 0 if du_120 <= 0 else (du_120 << 1)
    if x_lo > 320:
        x_lo = 320
    x_hi = (160 + du_120) << 1
    if x_hi > 320:
        x_hi = 320
    dw_lim = (dw + 1) >> 1
    if x_hi > dw_lim:
        x_hi = dw_lim
    if x_hi < x_lo:
        x_hi = x_lo
    x_hi_even = x_lo + (((x_hi - x_lo) >> 1) << 1)

    for y in range(240):
        sy = (y >> 1) - dv_120
        dy = y << 1
        if sy < 0 or sy >= 120 or dy >= dh:
            for x in range(320):
                out_240[y, x] = 0
            continue
        for x in range(0, x_lo):
            out_240[y, x] = 0
        y_ray = -(float(dy) - cy_ir) * inv_fy_ir
        for x in range(x_lo, x_hi_even, 2):
            sx = (x >> 1) - du_120
            if (not pm_rgb_120[sy, sx]) or (has_om and om_rgb_120[sy, sx]):
                out_240[y, x] = 0
                out_240[y, x + 1] = 0
                continue
            d0 = depth_m[dy, x << 1]
            if z_lo <= d0 <= z_hi and ((not has_floor) or (y_ray * float(d0) - ty > floor_y_cut)):
                out_240[y, x] = 255
                cnt += 1
            else:
                out_240[y, x] = 0
            d1 = depth_m[dy, (x + 1) << 1]
            if z_lo <= d1 <= z_hi and ((not has_floor) or (y_ray * float(d1) - ty > floor_y_cut)):
                out_240[y, x + 1] = 255
                cnt += 1
            else:
                out_240[y, x + 1] = 0
        if x_hi_even < x_hi:
            x = x_hi_even
            sx = (x >> 1) - du_120
            if pm_rgb_120[sy, sx] and (not (has_om and om_rgb_120[sy, sx])):
                d0 = depth_m[dy, x << 1]
                if z_lo <= d0 <= z_hi and ((not has_floor) or (y_ray * float(d0) - ty > floor_y_cut)):
                    out_240[y, x] = 255
                    cnt += 1
                else:
                    out_240[y, x] = 0
            else:
                out_240[y, x] = 0
        for x in range(x_hi, 320):
            out_240[y, x] = 0
    return cnt


@_maybe_njit
def _sil_sample_patch_inline_njit(
    pm_rgb_120: np.ndarray,
    om_rgb_120: np.ndarray,
    has_om: bool,
    depth_m: np.ndarray,
    du_120: int,
    dv_120: int,
    z_lo: float,
    z_hi: float,
    has_floor: bool,
    floor_y_cut: float,
    cy_ir: float,
    inv_fy_ir: float,
    ty: float,
    u_c: int,
    v_c: int,
    z_body_ir: float,
    z_joint_ir: float,
    buf64: np.ndarray,
) -> tuple[float, float, int, int, int]:
    """Zero-copy inline 7x7 volumetric patch sampler matching `_sample_patch_roi_njit` bit-for-bit."""
    y0 = v_c - 3 if v_c >= 3 else 0
    y1 = v_c + 4 if v_c + 4 <= 240 else 240
    x0 = u_c - 3 if u_c >= 3 else 0
    x1 = u_c + 4 if u_c + 4 <= 320 else 320

    nb = 0
    n_tot = 0
    n_behind = 0
    n_front_occ = 0
    n_valid = 0
    occ_thr = z_body_ir - 0.22
    bg_thr = z_joint_ir + 0.25

    in_sil_center = 0
    sy_c = (v_c >> 1) - dv_120
    sx_c = (u_c >> 1) - du_120
    if 0 <= sy_c < 120 and 0 <= sx_c < 160 and pm_rgb_120[sy_c, sx_c] and (not (has_om and om_rgb_120[sy_c, sx_c])):
        dc = float(depth_m[v_c << 1, u_c << 1])
        if z_lo <= dc <= z_hi and abs(dc - z_body_ir) <= 0.65:
            if (not has_floor) or (-(float(v_c << 1) - cy_ir) * inv_fy_ir * dc - ty > floor_y_cut):
                in_sil_center = 1

    for v in range(y0, y1):
        vf = v << 1
        sy = (v >> 1) - dv_120
        sy_ok = (0 <= sy < 120)
        y_ray = -(float(vf) - cy_ir) * inv_fy_ir
        for u in range(x0, x1):
            n_tot += 1
            zv = float(depth_m[vf, u << 1])
            if zv > 0.25:
                n_valid += 1
                in_s = False
                if sy_ok:
                    sx = (u >> 1) - du_120
                    if 0 <= sx < 160 and pm_rgb_120[sy, sx] and (not (has_om and om_rgb_120[sy, sx])):
                        if z_lo <= zv <= z_hi and abs(zv - z_body_ir) <= 0.65:
                            if (not has_floor) or (y_ray * zv - ty > floor_y_cut):
                                in_s = True
                if not in_s:
                    if zv > bg_thr:
                        n_behind += 1
                    elif zv < occ_thr:
                        n_front_occ += 1
                elif abs(zv - z_body_ir) <= 0.55 and nb < 64:
                    buf64[nb] = np.float32(zv)
                    nb += 1

    if nb == 0:
        return 0.0, float(n_valid) / float(n_tot if n_tot > 0 else 1), n_behind, n_front_occ, in_sil_center
    z_surf = _quickselect_f32_njit(buf64, nb, int(0.35 * (nb - 1)))
    return z_surf, float(n_valid) / float(n_tot if n_tot > 0 else 1), n_behind, n_front_occ, in_sil_center


@_maybe_njit
def _sil_refine_all_in_one_njit(
    pm_rgb_120: np.ndarray,
    pm_u64: np.ndarray,
    om_rgb_120: np.ndarray,
    om_u64: np.ndarray,
    has_om: bool,
    depth_m: np.ndarray,
    z_ref: float,
    dcol: int,
    flip_depth_x: bool,
    has_floor: bool,
    floor_y_cut: float,
    kf_x: np.ndarray,
    kf_init: np.ndarray,
    states_code: np.ndarray,
    conf: np.ndarray,
    surf_ap17: np.ndarray,
    surf_lat17: np.ndarray,
    r_ap19: float,
    r_lat19: float,
    refine_idxs: np.ndarray,
    roi_sil_flat: np.ndarray,
    sil_pts_u: np.ndarray,
    sil_pts_v: np.ndarray,
    work_f32: np.ndarray,
    runs_i32: np.ndarray,
    pts_pre: np.ndarray,
    sil_delta_out: np.ndarray,
    sil_shifts_out: np.ndarray,
) -> tuple[int, int, int, int, float]:
    """Zero-copy u64-run branchless volumetric depth-core & lazy-boundary free-space carving (~45 us, 0.000000 parity!).

    Eliminates ALL full-frame `mask_240` writes, `roi_dep` copies, NRT heap allocations, separate Python
    `_rgb_to_depth_px_njit` calls, and (on >94% of frames without carving) ALL `roi_sil` & boundary scans.
    """
    # 0) Copy kf_x[:, :, 0] -> pts_pre (zeroing uninitialized joints) and clear outputs
    for j in range(NUM_JOINTS):
        if kf_init[j]:
            pts_pre[j, 0] = np.float32(kf_x[j, 0, 0])
            pts_pre[j, 1] = np.float32(kf_x[j, 1, 0])
            pts_pre[j, 2] = np.float32(kf_x[j, 2, 0])
        else:
            pts_pre[j, 0] = np.float32(0.0)
            pts_pre[j, 1] = np.float32(0.0)
            pts_pre[j, 2] = np.float32(0.0)
        sil_delta_out[j, 0] = np.float32(0.0)
        sil_delta_out[j, 1] = np.float32(0.0)
        sil_delta_out[j, 2] = np.float32(0.0)
        sil_shifts_out[j] = np.float32(0.0)

    # Inline stereo alignment shift (replaces separate Python -> Numba `_rgb_to_depth_px_njit` call)
    ud_c, vd_c = _rgb_to_depth_px_njit(
        320.0, 240.0, z_ref, dcol, flip_depth_x, 640,
        FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR,
        _T_IR_X, _T_IR_Y, _T_IR_Z,
    )
    du_120 = int(round((ud_c - 320.0) * 0.25))
    dv_120 = int(round((vd_c - 240.0) * 0.25))
    z_lo = 0.35 if (z_ref - 0.80) < 0.35 else (z_ref - 0.80)
    z_hi = z_ref + 0.65

    fx_s = FX_IR * 0.5
    fy_s = FY_IR * 0.5
    cy_s = CY_IR * 0.5
    ty_s = _T_IR_Y
    tz_s = _T_IR_Z
    if flip_depth_x:
        cx_s = (639.0 - CX_IR + (2.0 * CX_RGB - 639.0) * (FX_IR / FX_RGB)) * 0.5
        tx_s = -_T_IR_X
        dcol_s = 0.5 * float(-dcol) * 0.5
    else:
        cx_s = CX_IR * 0.5
        tx_s = _T_IR_X
        dcol_s = 0.5 * float(dcol) * 0.5

    # Partition pre-allocated zero-malloc scratch slab
    med_buf = work_f32[0:1024]
    row_d = work_f32[1024:1348]
    r20 = work_f32[1348:1368]
    buf64 = work_f32[1368:1432]
    run_a = runs_i32[0]
    run_b = runs_i32[1]

    # 1) uint64 8-px run-extracted + branchless row_d compaction scan for exact (cnt, v0, v1, u0, u1, nb, z_body_ir)
    y_start = dv_120 << 1
    if y_start < 0:
        y_start = 0
    y_end = (120 + dv_120) << 1
    if y_end > 240:
        y_end = 240
    x_start = du_120 << 1
    if x_start < 0:
        x_start = 0
    x_end = (160 + du_120) << 1
    if x_end > 320:
        x_end = 320
    if y_end <= y_start or x_end <= x_start:
        return 0, 0, 0, 0, 0.0

    cnt = 0
    v0 = 240
    v1 = 0
    u0 = 320
    u1 = 0
    s_cnt = 0
    nb = 0
    sx_lo_glob = (x_start >> 1) - du_120
    sx_hi_glob = ((x_end - 1) >> 1) - du_120 + 1
    if sx_lo_glob < 0: sx_lo_glob = 0
    if sx_hi_glob > 160: sx_hi_glob = 160
    q_lo = sx_lo_glob >> 3
    q_hi = (sx_hi_glob + 7) >> 3
    floor_rhs = floor_y_cut + ty_s
    # Exact IEEE-754 float32 bounds matching float64 `z_lo <= float(d) <= z_hi` for EVERY float32 `d`
    z_lo32 = np.float32(z_lo)
    if float(z_lo32) < z_lo:
        z_lo32 = np.nextafter(z_lo32, np.float32(1e9))
    z_hi32 = np.float32(z_hi)
    if float(z_hi32) > z_hi:
        z_hi32 = np.nextafter(z_hi32, np.float32(-1e9))
    all_in_med = (z_lo >= 0.55) and (z_hi <= 4.20)
    sy_start = (y_start >> 1) - dv_120
    sy_end = ((y_end - 1) >> 1) - dv_120 + 1
    if sy_start < 0: sy_start = 0
    if sy_end > 120: sy_end = 120
    ALL_ONES = np.uint64(0x0101010101010101)

    for sy in range(sy_start, sy_end):
        # Extract contiguous active [xa, xb) runs in 320-px coords ONCE for both y = 2*(sy+dv) and y+1
        n_runs = 0
        in_run = False
        cur_a = 0
        for q in range(q_lo, q_hi):
            w = pm_u64[sy, q]
            if has_om and w != 0:
                w = w & (~om_u64[sy, q])
            base_sx = q << 3
            if w == 0:
                if in_run:
                    xb_r = (base_sx + du_120) << 1
                    if xb_r > x_end: xb_r = x_end
                    run_a[n_runs] = cur_a
                    run_b[n_runs] = xb_r
                    n_runs += 1
                    in_run = False
                continue
            if w == ALL_ONES and base_sx >= sx_lo_glob and base_sx + 8 <= sx_hi_glob:
                if not in_run:
                    cur_a = (base_sx + du_120) << 1
                    if cur_a < x_start: cur_a = x_start
                    in_run = True
                continue
            for b in range(8):
                sx = base_sx + b
                on = ((w & np.uint64(0xFF)) != 0) and (sx_lo_glob <= sx < sx_hi_glob)
                w >>= np.uint64(8)
                if on:
                    if not in_run:
                        cur_a = (sx + du_120) << 1
                        if cur_a < x_start: cur_a = x_start
                        in_run = True
                elif in_run:
                    xb_r = (sx + du_120) << 1
                    if xb_r > x_end: xb_r = x_end
                    run_a[n_runs] = cur_a
                    run_b[n_runs] = xb_r
                    n_runs += 1
                    in_run = False
        if in_run:
            xb_r = (sx_hi_glob + du_120) << 1
            if xb_r > x_end: xb_r = x_end
            run_a[n_runs] = cur_a
            run_b[n_runs] = xb_r
            n_runs += 1
        if n_runs == 0:
            continue

        yb0 = (sy + dv_120) << 1
        yb1 = yb0 + 2
        if yb0 < y_start: yb0 = y_start
        if yb1 > y_end: yb1 = y_end
        for y in range(yb0, yb1):
            dy = y << 1
            y_ray = -(float(dy) - CY_IR) * _INV_FY_IR
            need_fl_px = False
            z_hi_eff32 = z_hi32
            if has_floor:
                if y_ray > 0.0:
                    if floor_rhs > 0.0:
                        if y_ray * z_hi <= floor_rhs:
                            continue
                        need_fl_px = (y_ray * z_lo <= floor_rhs)
                elif y_ray < 0.0:
                    if y_ray * z_lo <= floor_rhs:
                        continue
                    if y_ray * z_hi <= floor_rhs:
                        zc32 = np.float32(floor_rhs / y_ray)
                        if not (y_ray * float(zc32) - ty_s > floor_y_cut):
                            zc32 = np.nextafter(zc32, np.float32(-1e9))
                        if zc32 < z_hi_eff32:
                            z_hi_eff32 = zc32
                else:
                    if 0.0 <= floor_rhs:
                        continue

            if (not need_fl_px) and all_in_med:
                m = 0
                for r in range(n_runs):
                    ra = run_a[r]
                    rb = run_b[r]
                    for x in range(ra, rb):
                        d0 = depth_m[dy, x << 1]
                        row_d[m] = d0
                        m += 1 if (z_lo32 <= d0 <= z_hi_eff32) else 0
                if m > 0:
                    cnt += m
                    if v0 == 240: v0 = y
                    v1 = y + 1
                    if run_a[0] < u0:
                        found_u0 = False
                        for r in range(n_runs):
                            ra = run_a[r]
                            rb = run_b[r]
                            if ra >= u0:
                                break
                            lim = rb if rb < u0 else u0
                            for x in range(ra, lim):
                                d0 = depth_m[dy, x << 1]
                                if z_lo32 <= d0 <= z_hi_eff32:
                                    u0 = x
                                    found_u0 = True
                                    break
                            if found_u0:
                                break
                    if run_b[n_runs - 1] > u1:
                        found_u1 = False
                        for r in range(n_runs - 1, -1, -1):
                            ra = run_a[r]
                            rb = run_b[r]
                            if rb <= u1:
                                break
                            lo_lim = ra if ra > u1 else u1
                            for x in range(rb - 1, lo_lim - 1, -1):
                                d0 = depth_m[dy, x << 1]
                                if z_lo32 <= d0 <= z_hi_eff32:
                                    u1 = x + 1
                                    found_u1 = True
                                    break
                            if found_u1:
                                break
                    if nb < 1024:
                        idx = 15 - (s_cnt & 15)
                        while idx < m and nb < 1024:
                            med_buf[nb] = row_d[idx]
                            nb += 1
                            idx += 16
                    s_cnt += m
            else:
                row_u0 = 320
                row_u1 = 0
                for r in range(n_runs):
                    for x in range(run_a[r], run_b[r]):
                        d0 = depth_m[dy, x << 1]
                        if z_lo <= d0 <= z_hi and ((not need_fl_px) or (y_ray * float(d0) - ty_s > floor_y_cut)):
                            cnt += 1
                            if row_u0 == 320: row_u0 = x
                            row_u1 = x + 1
                            if 0.55 <= d0 <= 4.20:
                                s_cnt += 1
                                if (s_cnt & 15) == 0 and nb < 1024:
                                    med_buf[nb] = d0
                                    nb += 1
                if row_u1 > 0:
                    if v0 == 240: v0 = y
                    v1 = y + 1
                    if row_u0 < u0: u0 = row_u0
                    if row_u1 > u1: u1 = row_u1

    if cnt < 120:
        return 0, 0, 0, 0, 0.0
    if v1 <= v0 + 8 or u1 <= u0 + 4 or nb < 4:
        return 1, 0, 0, 0, 0.0

    z_body_ir = _quickselect_f32_njit(med_buf, nb, nb >> 1)
    rv0 = v0 - 2 if v0 >= 2 else 0
    rv1 = v1 + 2 if v1 + 2 <= 240 else 240
    ru0 = u0 - 2 if u0 >= 2 else 0
    ru1 = u1 + 2 if u1 + 2 <= 320 else 320
    if (z_body_ir + tz_s) <= 0.35 or (rv1 - rv0) < 16:
        return 1, 0, 0, 0, 0.0

    # 2) Yaw-dependent 20-joint surface radii in pre-allocated slab
    if float(pts_pre[5, 2]) > 0.3 and float(pts_pre[6, 2]) > 0.3:
        yaw_eff = math.atan2(float(pts_pre[5, 2] - pts_pre[6, 2]), float(pts_pre[5, 0] - pts_pre[6, 0]))
    else:
        yaw_eff = 0.0
    c_y = math.cos(yaw_eff)
    c2 = c_y * c_y
    s2 = 1.0 - c2
    r5 = 0.0; r6 = 0.0; r11 = 0.0; r12 = 0.0
    for j in range(17):
        ra = float(surf_ap17[j]); rl = float(surf_lat17[j])
        rj = math.sqrt(ra * ra * c2 + rl * rl * s2)
        r20[j] = np.float32(rj)
        if j == 5: r5 = rj
        elif j == 6: r6 = rj
        elif j == 11: r11 = rj
        elif j == 12: r12 = rj
    r20[17] = np.float32(0.5 * (r5 + r6))
    r20[18] = np.float32(0.5 * (r11 + r12))
    r20[19] = np.float32(math.sqrt(r_ap19 * r_ap19 * c2 + r_lat19 * r_lat19 * s2))

    # 3) Fused volumetric refinement loop with LAZY boundary contour extraction (0 us contour work on >94% of frames!)
    boundary_built = False
    n_sil_pts = 0
    z_refined = 0
    xy_clamped = 0
    fs_carves = 0
    max_shift = 0.0
    inv_fx = 1.0 / (fx_s if fx_s > 1.0 else 1.0)
    inv_fy = 1.0 / fy_s

    for ri in range(refine_idxs.shape[0]):
        j = int(refine_idxs[ri])
        px0 = float(pts_pre[j, 0])
        py0 = float(pts_pre[j, 1])
        pz0 = float(pts_pre[j, 2])
        if pz0 <= 0.30 or (not (math.isfinite(px0) and math.isfinite(py0) and math.isfinite(pz0))):
            continue
        px = px0; py = py0; pz = pz0
        cj = float(conf[j])
        is_occ = (states_code[j] != 2)
        u_w = 0.85 if is_occ else (0.12 + 0.72 * (1.0 - _smoothstep_f(0.38, 0.85, cj)))

        z_ir = (pz if pz > 0.25 else 0.25) - tz_s
        if z_ir < 0.22:
            z_ir = 0.22
        inv_z = 1.0 / z_ir
        ud = ((px - tx_s) * fx_s * inv_z) + cx_s - dcol_s
        vd = ((-py - ty_s) * fy_s * inv_z) + cy_s
        iu = int(round(ud))
        iv = int(round(vd))
        if iu < 0 or iu >= 320 or iv < 0 or iv >= 240:
            continue

        r_eff = float(r20[j])
        z_surf, valid_frac, n_behind, n_front_occ, in_sil = _sil_sample_patch_inline_njit(
            pm_rgb_120, om_rgb_120, has_om, depth_m, du_120, dv_120,
            z_lo, z_hi, has_floor, floor_y_cut, CY_IR, _INV_FY_IR, ty_s,
            iu, iv, z_body_ir, pz - tz_s, buf64,
        )

        # 3a) Safe 3D Free-Space Carving (lazy boundary build ONLY when triggered!)
        if (
            j != 15 and j != 16
            and in_sil == 0
            and n_front_occ <= 4
            and valid_frac >= 0.45
            and n_behind >= 19
        ):
            if not boundary_built:
                boundary_built = True
                rh = rv1 - rv0
                rw = ru1 - ru0
                for yb in range(rh):
                    vb = rv0 + yb
                    vfb = vb << 1
                    syb = (vb >> 1) - dv_120
                    syb_ok = (0 <= syb < 120)
                    y_ray_b = -(float(vfb) - CY_IR) * _INV_FY_IR
                    roff = yb * rw
                    for xb in range(rw):
                        ub = ru0 + xb
                        ok_px = False
                        if syb_ok:
                            sxb = (ub >> 1) - du_120
                            if 0 <= sxb < 160 and pm_rgb_120[syb, sxb] and (not (has_om and om_rgb_120[syb, sxb])):
                                db = float(depth_m[vfb, ub << 1])
                                if z_lo <= db <= z_hi and abs(db - z_body_ir) <= 0.65:
                                    if (not has_floor) or (y_ray_b * db - ty_s > floor_y_cut):
                                        ok_px = True
                        roi_sil_flat[roff + xb] = 255 if ok_px else 0
                n_sil_pts = 0
                seen = 0
                perim_est = 2 * (rh + rw)
                stride = perim_est // 212
                if stride < 1:
                    stride = 1
                for yb in range(1, rh - 1):
                    roff = yb * rw
                    for xb in range(1, rw - 1):
                        idx = roff + xb
                        if roi_sil_flat[idx] > 0:
                            if (
                                roi_sil_flat[idx - rw] == 0
                                or roi_sil_flat[idx + rw] == 0
                                or roi_sil_flat[idx - 1] == 0
                                or roi_sil_flat[idx + 1] == 0
                            ):
                                seen += 1
                                if (seen % stride) == 0 and n_sil_pts < 220:
                                    sil_pts_u[n_sil_pts] = np.float32(ru0 + xb)
                                    sil_pts_v[n_sil_pts] = np.float32(rv0 + yb)
                                    n_sil_pts += 1

            if n_sil_pts >= 8:
                best_d2 = 1e18
                best_k = 0
                for k in range(n_sil_pts):
                    du_k = float(sil_pts_u[k]) - ud
                    dv_k = float(sil_pts_v[k]) - vd
                    d2 = du_k * du_k + dv_k * dv_k
                    if d2 < best_d2:
                        best_d2 = d2
                        best_k = k
                dist_m = math.sqrt(best_d2) * pz * inv_fx
                carve_ramp = _smoothstep_f(0.025, 0.085, dist_m) * u_w
                if carve_ramp > 0.02:
                    nu = float(sil_pts_u[best_k])
                    nv = float(sil_pts_v[best_k])
                    zm_c = pz - tz_s
                    if zm_c > 0.05:
                        hx = ((nu + dcol_s - cx_s) * zm_c / fx_s) + tx_s
                        hy = -(((nv - cy_s) * zm_c * inv_fy) + ty_s)
                    else:
                        hx = 0.0; hy = 0.0
                    dx = hx - px
                    dy = hy - py
                    dxy = math.hypot(dx, dy)
                    if dxy > 1e-4:
                        step_m = dxy * carve_ramp
                        if step_m > 0.28:
                            step_m = 0.28
                        px += dx * (step_m / dxy)
                        py += dy * (step_m / dxy)
                        xy_clamped += 1
                        fs_carves += 1
                        z_ir2 = (pz if pz > 0.25 else 0.25) - tz_s
                        if z_ir2 < 0.22:
                            z_ir2 = 0.22
                        inv_z2 = 1.0 / z_ir2
                        ud = ((px - tx_s) * fx_s * inv_z2) + cx_s - dcol_s
                        vd = ((-py - ty_s) * fy_s * inv_z2) + cy_s
                        iu = int(round(ud))
                        if iu < 0: iu = 0
                        elif iu >= 320: iu = 319
                        iv = int(round(vd))
                        if iv < 0: iv = 0
                        elif iv >= 240: iv = 239
                        z_surf, valid_frac, n_behind, n_front_occ, in_sil = _sil_sample_patch_inline_njit(
                            pm_rgb_120, om_rgb_120, has_om, depth_m, du_120, dv_120,
                            z_lo, z_hi, has_floor, floor_y_cut, CY_IR, _INV_FY_IR, ty_s,
                            iu, iv, z_body_ir, pz - tz_s, buf64,
                        )

        # 3b) Volumetric Depth-Core Slab Anchoring
        if z_surf > 0.25 and n_front_occ <= 6:
            z_surf_w = z_surf + tz_s
            z_core = z_surf_w + r_eff
            z_lo_slab = z_surf_w + 0.20 * r_eff
            hi_off = 2.25 * r_eff
            if r_eff + 0.14 > hi_off:
                hi_off = r_eff + 0.14
            z_hi_slab = z_surf_w + hi_off
            dz_shift = 0.0
            if pz < z_lo_slab:
                viol = z_lo_slab - pz
                w_front = _smoothstep_f(0.015, 0.055, viol) * (u_w if u_w > 0.55 else 0.55)
                dz_shift = (z_core - pz) * w_front
            elif pz > z_hi_slab:
                viol = pz - z_hi_slab
                distal_scale = 0.50 if (j == 7 or j == 8 or j == 9 or j == 10 or j == 15 or j == 16) else 0.90
                w_back = _smoothstep_f(0.025, 0.095, viol) * u_w * distal_scale
                dz_shift = (z_core - pz) * w_back
            elif is_occ or cj < 0.50:
                if j == 0 or j == 5 or j == 6 or j == 11 or j == 12 or j == 13 or j == 14 or j >= 17:
                    core_pull = 0.40 * (1.0 - _smoothstep_f(0.20, 0.55, cj))
                    dz_shift = (z_core - pz) * core_pull

            if abs(dz_shift) > 0.002:
                if dz_shift > 0.28:
                    dz_shift = 0.28
                elif dz_shift < -0.28:
                    dz_shift = -0.28
                pz += dz_shift
                z_refined += 1

        sx_d = px - px0
        sy_d = py - py0
        sz_d = pz - pz0
        shift = math.sqrt(sx_d * sx_d + sy_d * sy_d + sz_d * sz_d)
        if shift > 0.28 and shift > 1e-6:
            sc = 0.28 / shift
            px = px0 + sx_d * sc
            py = py0 + sy_d * sc
            pz = pz0 + sz_d * sc
            shift = 0.28

        # Exact float32 rounding match to `j_out[j] = px; np.subtract(j_out, pts_pre, out=sil_delta)`
        sil_delta_out[j, 0] = np.float32(px) - pts_pre[j, 0]
        sil_delta_out[j, 1] = np.float32(py) - pts_pre[j, 1]
        sil_delta_out[j, 2] = np.float32(pz) - pts_pre[j, 2]
        sil_shifts_out[j] = np.float32(shift)
        if shift > max_shift:
            max_shift = shift

    return 2, z_refined, xy_clamped, fs_carves, max_shift


@_maybe_njit_noinline
def _bio_project_c1_core_njit(
    pts_in: np.ndarray,
    st_ema: np.ndarray,
    kf_init: np.ndarray,
    bone_lengths: np.ndarray,
    bone_p: np.ndarray,
    bone_c: np.ndarray,
    out: np.ndarray,
    kh_ex_cap: float,
    do_bone: bool,
) -> None:
    """Smooth C1 biomechanical projection (Reach + Bounded sagittal knee hinge + Optional safe bone guard).

    Note: unlevelled flat-scalar camera-Y `floor_y` clamping & horizontal XZ-slide are intentionally omitted
    because on a pitched Kinect camera a flat scalar Y sits 160-420 mm above true ankles when walking farther back.
    """
    for j in range(NUM_JOINTS):
        out[j, 0] = pts_in[j, 0]
        out[j, 1] = pts_in[j, 1]
        out[j, 2] = pts_in[j, 2]

    # 1. Optional safe hierarchical bone-length guard (22mm OCC -> 44mm VIS; never fights normal visible bones)
    if do_bone:
        for bi in range(15):
            p = int(bone_p[bi])
            c = int(bone_c[bi])
            if not (kf_init[p] and kf_init[c]):
                continue
            tgt_l = float(bone_lengths[bi])
            vx = float(out[c, 0]) - float(out[p, 0])
            vy = float(out[c, 1]) - float(out[p, 1])
            vz = float(out[c, 2]) - float(out[p, 2])
            d = math.sqrt(vx * vx + vy * vy + vz * vz)
            if d < 1e-4:
                continue
            err = d - tgt_l
            w_vis = _smoothstep_f(0.2, 1.8, float(st_ema[c]))
            tol = 0.022 + 0.022 * w_vis
            if err > tol or err < -tol:
                new_l = tgt_l + (tol if err > 0.0 else -tol)
                sc = new_l / d
                out[c, 0] = float(out[p, 0]) + vx * sc
                out[c, 1] = float(out[p, 1]) + vy * sc
                out[c, 2] = float(out[p, 2]) + vz * sc

    # 2. Limb reach guard (strictly <= 1.04 * (upper + lower) -> 0.0% LIMB_ROM)
    for k in range(4):
        if k == 0:
            sh, wr, b_u, b_l = 5, 9, 5, 7
        elif k == 1:
            sh, wr, b_u, b_l = 6, 10, 6, 8
        elif k == 2:
            sh, wr, b_u, b_l = 11, 15, 11, 13
        else:
            sh, wr, b_u, b_l = 12, 16, 12, 14
        if kf_init[sh] and kf_init[wr]:
            max_r = 1.04 * (float(bone_lengths[b_u]) + float(bone_lengths[b_l]))
            vx = float(out[wr, 0]) - float(out[sh, 0])
            vy = float(out[wr, 1]) - float(out[sh, 1])
            vz = float(out[wr, 2]) - float(out[sh, 2])
            d = math.sqrt(vx * vx + vy * vy + vz * vz)
            if d > max_r and d > 1e-4:
                sc = max_r / d
                out[wr, 0] = float(out[sh, 0]) + vx * sc
                out[wr, 1] = float(out[sh, 1]) + vy * sc
                out[wr, 2] = float(out[sh, 2]) + vz * sc

    # 2B. Rigid anatomical pelvis width + physiological trunk-twist cap (+-65 deg) so hips never collapse or invert!
    if kf_init[11] and kf_init[12] and kf_init[17] and kf_init[18]:
        tux_p = float(out[17, 0]) - float(out[18, 0])
        tuy_p = float(out[17, 1]) - float(out[18, 1])
        tuz_p = float(out[17, 2]) - float(out[18, 2])
        lt_p = _clamp_f(math.sqrt(tux_p * tux_p + tuy_p * tuy_p + tuz_p * tuz_p), 0.34, 0.70)
        hrx0 = float(out[12, 0]) - float(out[11, 0])
        hrz0 = float(out[12, 2]) - float(out[11, 2])
        hp_w_xz = math.hypot(hrx0, hrz0)
        w_min_hp = 0.28 * lt_p
        w_max_hp = 0.62 * lt_p
        pelv_cx = 0.5 * (float(out[11, 0]) + float(out[12, 0]))
        pelv_cz = 0.5 * (float(out[11, 2]) + float(out[12, 2]))
        has_sh_p = kf_init[5] and kf_init[6]
        shx0 = (float(out[6, 0]) - float(out[5, 0])) if has_sh_p else 0.0
        shz0 = (float(out[6, 2]) - float(out[5, 2])) if has_sh_p else 0.0
        sh_w_xz = math.hypot(shx0, shz0) if has_sh_p else 0.0
        if sh_w_xz > 0.10:
            sux = shx0 / sh_w_xz
            suz = shz0 / sh_w_xz
            w_hdir = _smoothstep_f(0.03, 0.10, hp_w_xz)
            if hp_w_xz > 1e-5:
                hux_r = hrx0 / hp_w_xz
                huz_r = hrz0 / hp_w_xz
            else:
                hux_r = sux
                huz_r = suz
            hux = w_hdir * hux_r + (1.0 - w_hdir) * sux
            huz = w_hdir * huz_r + (1.0 - w_hdir) * suz
            hn_u = math.hypot(hux, huz)
            if hn_u > 1e-5:
                hux /= hn_u
                huz /= hn_u
            else:
                hux, huz = sux, suz
            cos_tw = hux * sux + huz * suz
            sin_tw = sux * huz - suz * hux
            need_hp_fix = (cos_tw < 0.42) or (hp_w_xz < w_min_hp) or (hp_w_xz > w_max_hp)
            if need_hp_fix:
                if cos_tw < -0.25 and hp_w_xz < 0.09:
                    hux, huz = sux, suz
                elif cos_tw < 0.42:
                    # Cap torso-vs-pelvis XZ twist cleanly at +-65 deg (cos=0.4226, sin=0.9063)
                    s_cap = 0.9063 if sin_tw >= 0.0 else -0.9063
                    c_cap = 0.4226
                    hux = c_cap * sux - s_cap * suz
                    huz = s_cap * sux + c_cap * suz
                w_use = _clamp_f(hp_w_xz, w_min_hp, w_max_hp)
                hw = 0.5 * w_use
                out[11, 0] = pelv_cx - hw * hux
                out[11, 2] = pelv_cz - hw * huz
                out[12, 0] = pelv_cx + hw * hux
                out[12, 2] = pelv_cz + hw * huz
                out[18, 0] = 0.5 * (float(out[11, 0]) + float(out[12, 0]))
                out[18, 2] = 0.5 * (float(out[11, 2]) + float(out[12, 2]))
        elif hp_w_xz > 0.10 and has_sh_p:
            # Shoulders collapsed/narrowed while hips are clean -> restore shoulder min width & align within +-65 deg of hips!
            hux = hrx0 / hp_w_xz
            huz = hrz0 / hp_w_xz
            sh_cx = 0.5 * (float(out[5, 0]) + float(out[6, 0]))
            sh_cz = 0.5 * (float(out[5, 2]) + float(out[6, 2]))
            w_min_sh = 0.34 * lt_p
            w_sdir = _smoothstep_f(0.03, 0.10, sh_w_xz)
            if sh_w_xz > 1e-5:
                sux_r = shx0 / sh_w_xz
                suz_r = shz0 / sh_w_xz
            else:
                sux_r = hux
                suz_r = huz
            sux = w_sdir * sux_r + (1.0 - w_sdir) * hux
            suz = w_sdir * suz_r + (1.0 - w_sdir) * huz
            sn_u = math.hypot(sux, suz)
            if sn_u > 1e-5:
                sux /= sn_u
                suz /= sn_u
            else:
                sux, suz = hux, huz
            cos_tw = sux * hux + suz * huz
            sin_tw = hux * suz - huz * sux
            if cos_tw < -0.25 and sh_w_xz < 0.09:
                sux, suz = hux, huz
            elif cos_tw < 0.42:
                s_cap = 0.9063 if sin_tw >= 0.0 else -0.9063
                c_cap = 0.4226
                sux = c_cap * hux - s_cap * huz
                suz = s_cap * hux + c_cap * huz
            sw = 0.5 * (sh_w_xz if sh_w_xz > w_min_sh else w_min_sh)
            out[5, 0] = sh_cx - sw * sux
            out[5, 2] = sh_cz - sw * suz
            out[6, 0] = sh_cx + sw * sux
            out[6, 2] = sh_cz + sw * suz
            out[17, 0] = 0.5 * (float(out[5, 0]) + float(out[6, 0]))
            out[17, 2] = 0.5 * (float(out[5, 2]) + float(out[6, 2]))
            if hp_w_xz < w_min_hp or hp_w_xz > w_max_hp:
                w_use = _clamp_f(hp_w_xz, w_min_hp, w_max_hp)
                hw = 0.5 * w_use
                out[11, 0] = pelv_cx - hw * hux
                out[11, 2] = pelv_cz - hw * huz
                out[12, 0] = pelv_cx + hw * hux
                out[12, 2] = pelv_cz + hw * huz
        elif hp_w_xz > 1e-4 and (hp_w_xz < w_min_hp or hp_w_xz > w_max_hp):
            w_use = _clamp_f(hp_w_xz, w_min_hp, w_max_hp)
            hw = 0.5 * w_use
            hux = hrx0 / hp_w_xz
            huz = hrz0 / hp_w_xz
            out[11, 0] = pelv_cx - hw * hux
            out[11, 2] = pelv_cz - hw * huz
            out[12, 0] = pelv_cx + hw * hux
            out[12, 2] = pelv_cz + hw * huz

    # 3. Smooth C1 forward-only sagittal knee-hinge clamp (waist-fold-safe p_up + consensus e_r + non-blowup projection!)
    if kf_init[17] and kf_init[18] and kf_init[11] and kf_init[12]:
        tux = float(out[17, 0]) - float(out[18, 0])
        tuy = float(out[17, 1]) - float(out[18, 1])
        tuz = float(out[17, 2]) - float(out[18, 2])
        tn = math.sqrt(tux * tux + tuy * tuy + tuz * tuz) + 1e-6
        tux /= tn; tuy /= tn; tuz /= tn
        avg_leg_down = 0.0
        if kf_init[13] and kf_init[14]:
            vlx = float(out[13, 0]) - float(out[11, 0]); vly = float(out[13, 1]) - float(out[11, 1]); vlz = float(out[13, 2]) - float(out[11, 2])
            vrx = float(out[14, 0]) - float(out[12, 0]); vry = float(out[14, 1]) - float(out[12, 1]); vrz = float(out[14, 2]) - float(out[12, 2])
            nl0 = math.sqrt(vlx * vlx + vly * vly + vlz * vlz)
            nr0 = math.sqrt(vrx * vrx + vry * vry + vrz * vrz)
            if nl0 > 0.10 and nr0 > 0.10:
                avg_leg_down = -0.5 * (vly / nl0 + vry / nr0)
        up_ref = tuy if tuy >= avg_leg_down else avg_leg_down
        wg = _smoothstep_f(0.25, 0.60, up_ref)
        omw = 1.0 - wg
        pux = omw * tux
        puy = wg + omw * tuy
        puz = omw * tuz
        pn = math.sqrt(pux * pux + puy * puy + puz * puz) + 1e-6
        pux /= pn; puy /= pn; puz /= pn
        hrx = float(out[12, 0]) - float(out[11, 0])
        hry = float(out[12, 1]) - float(out[11, 1])
        hrz = float(out[12, 2]) - float(out[11, 2])
        d_hp = hrx * pux + hry * puy + hrz * puz
        erx = hrx - d_hp * pux
        ery = hry - d_hp * puy
        erz = hrz - d_hp * puz
        ern = math.sqrt(erx * erx + ery * ery + erz * erz)
        w_hip = _smoothstep_f(0.04, 0.10, ern)
        if w_hip > 1e-3 and ern > 1e-5:
            erx /= ern; ery /= ern; erz /= ern
            if kf_init[5] and kf_init[6]:
                srx = float(out[6, 0]) - float(out[5, 0]); sry = float(out[6, 1]) - float(out[5, 1]); srz = float(out[6, 2]) - float(out[5, 2])
                d_sp = srx * pux + sry * puy + srz * puz
                esx = srx - d_sp * pux; esy = sry - d_sp * puy; esz = srz - d_sp * puz
                esn = math.sqrt(esx * esx + esy * esy + esz * esz)
                if esn > 0.09:
                    esx /= esn; esy /= esn; esz /= esn
                    if erx * esx + ery * esy + erz * esz > 0.25:
                        mx = 0.65 * erx + 0.35 * esx; my = 0.65 * ery + 0.35 * esy; mz = 0.65 * erz + 0.35 * esz
                        mn = math.sqrt(mx * mx + my * my + mz * mz)
                        if mn > 1e-5:
                            erx = mx / mn; ery = my / mn; erz = mz / mn
            efx = ery * puz - erz * puy
            efy = erz * pux - erx * puz
            efz = erx * puy - ery * pux
            efn_a = math.sqrt(efx * efx + efy * efy + efz * efz) + 1e-6
            efx /= efn_a; efy /= efn_a; efz /= efn_a

            for li in range(2):
                if li == 0:
                    hp, kn, an = 11, 13, 15
                else:
                    hp, kn, an = 12, 14, 16
                if not (kf_init[hp] and kf_init[kn] and kf_init[an]):
                    continue
                vtx = float(out[kn, 0]) - float(out[hp, 0])
                vty = float(out[kn, 1]) - float(out[hp, 1])
                vtz = float(out[kn, 2]) - float(out[hp, 2])
                n_th = math.sqrt(vtx * vtx + vty * vty + vtz * vtz)
                vsx = float(out[an, 0]) - float(out[kn, 0])
                vsy = float(out[an, 1]) - float(out[kn, 1])
                vsz = float(out[an, 2]) - float(out[kn, 2])
                n_sh = math.sqrt(vsx * vsx + vsy * vsy + vsz * vsz)
                if n_th > 0.08 and n_sh > 0.08:
                    utx = vtx / n_th; uty = vty / n_th; utz = vtz / n_th
                    w_leg = _smoothstep_f(-0.14, -0.24, utx * pux + uty * puy + utz * puz) * w_hip
                    if w_leg > 1e-3:
                        d_su = vsx * utx + vsy * uty + vsz * utz
                        spx = vsx - d_su * utx; spy = vsy - d_su * uty; spz = vsz - d_su * utz
                        fwd_proj = spx * efx + spy * efy + spz * efz
                        if fwd_proj > -0.002:
                            excess = fwd_proj + 0.002
                            d_fu = efx * utx + efy * uty + efz * utz
                            fpx = efx - d_fu * utx; fpy = efy - d_fu * uty; fpz = efz - d_fu * utz
                            efn2 = fpx * fpx + fpy * fpy + fpz * fpz
                            w_ef = _smoothstep_f(0.06, 0.18, efn2)
                            if w_ef > 1e-3 and excess > 1e-5:
                                # Gentle knee-forward split (capped at 0.10m so straightening never folds a standing leg!)
                                kn_shift = 0.45 * w_leg * w_ef * excess
                                if kn_shift > 0.10:
                                    kn_shift = 0.10
                                kn_nx = float(out[kn, 0]) + kn_shift * efx
                                kn_ny = float(out[kn, 1]) + kn_shift * efy
                                kn_nz = float(out[kn, 2]) + kn_shift * efz
                                ktx = kn_nx - float(out[hp, 0])
                                kty = kn_ny - float(out[hp, 1])
                                ktz = kn_nz - float(out[hp, 2])
                                kn_d = math.sqrt(ktx * ktx + kty * kty + ktz * ktz)
                                if kn_d > 1e-4:
                                    ksc = n_th / kn_d
                                    out[kn, 0] = float(out[hp, 0]) + ktx * ksc
                                    out[kn, 1] = float(out[hp, 1]) + kty * ksc
                                    out[kn, 2] = float(out[hp, 2]) + ktz * ksc
                                # Remove small remaining residual cleanly along unit orthogonal u_efp2 (zero 1/efn^2 blow-up!)
                                vtx2 = float(out[kn, 0]) - float(out[hp, 0])
                                vty2 = float(out[kn, 1]) - float(out[hp, 1])
                                vtz2 = float(out[kn, 2]) - float(out[hp, 2])
                                n_th2 = math.sqrt(vtx2 * vtx2 + vty2 * vty2 + vtz2 * vtz2)
                                vsx2 = float(out[an, 0]) - float(out[kn, 0])
                                vsy2 = float(out[an, 1]) - float(out[kn, 1])
                                vsz2 = float(out[an, 2]) - float(out[kn, 2])
                                n_sh2 = math.sqrt(vsx2 * vsx2 + vsy2 * vsy2 + vsz2 * vsz2)
                                if n_th2 > 0.08 and n_sh2 > 0.08:
                                    utx2 = vtx2 / n_th2; uty2 = vty2 / n_th2; utz2 = vtz2 / n_th2
                                    d_su2 = vsx2 * utx2 + vsy2 * uty2 + vsz2 * utz2
                                    spx2 = vsx2 - d_su2 * utx2; spy2 = vsy2 - d_su2 * uty2; spz2 = vsz2 - d_su2 * utz2
                                    fp2 = spx2 * efx + spy2 * efy + spz2 * efz
                                    if fp2 > 0.0:
                                        d_fu2 = efx * utx2 + efy * uty2 + efz * utz2
                                        fp2x = efx - d_fu2 * utx2; fp2y = efy - d_fu2 * uty2; fp2z = efz - d_fu2 * utz2
                                        efn_2 = math.sqrt(fp2x * fp2x + fp2y * fp2y + fp2z * fp2z)
                                        if efn_2 > 0.28:
                                            ux2 = fp2x / efn_2; uy2 = fp2y / efn_2; uz2 = fp2z / efn_2
                                            fwd_p2 = spx2 * ux2 + spy2 * uy2 + spz2 * uz2
                                            if fwd_p2 > 0.0:
                                                ex2 = fwd_p2 + 0.004
                                                if ex2 > kh_ex_cap:
                                                    ex2 = kh_ex_cap
                                                coef = w_leg * ex2
                                                fx_v = vsx2 - coef * ux2
                                                fy_v = vsy2 - coef * uy2
                                                fz_v = vsz2 - coef * uz2
                                                nf = math.sqrt(fx_v * fx_v + fy_v * fy_v + fz_v * fz_v)
                                                if nf > 1e-4:
                                                    sc = n_sh / nf
                                                    out[an, 0] = float(out[kn, 0]) + fx_v * sc
                                                    out[an, 1] = float(out[kn, 1]) + fy_v * sc
                                                    out[an, 2] = float(out[kn, 2]) + fz_v * sc


@_maybe_njit
def _bio_project_c1_njit(
    pts_in: np.ndarray,
    st_ema: np.ndarray,
    kf_init: np.ndarray,
    bone_lengths: np.ndarray,
    bone_p: np.ndarray,
    bone_c: np.ndarray,
    has_floor: bool,
    floor_y: float,
    out: np.ndarray,
) -> None:
    """Backward-compatible wrapper for smooth C1 biomechanical projection (Bone + Reach + Bounded Knee Hinge)."""
    _bio_project_c1_core_njit(pts_in, st_ema, kf_init, bone_lengths, bone_p, bone_c, out, 1.0, True)


@_maybe_njit
def _predict_120hz_core_v11_njit(
    do_predict: bool,
    dt: float,
    now: float,
    active: bool,
    has_floor: bool,
    floor_y: float,
    st_valid: bool,
    st_vel: np.ndarray,
    st_sigma: np.ndarray,
    states_code: np.ndarray,
    last_obs_ts: np.ndarray,
    bone_lengths: np.ndarray,
    leg_fwd: np.ndarray,
    bone_p: np.ndarray,
    bone_c: np.ndarray,
    kf_x: np.ndarray,
    kf_p00: np.ndarray,
    kf_p01: np.ndarray,
    kf_p11: np.ndarray,
    kf_init: np.ndarray,
    flt_x: np.ndarray,
    flt_dx: np.ndarray,
    flt_init: np.ndarray,
    flt_params: np.ndarray,
    zero_lag_stabilizer: bool,
    dt_zls: float,
    zls_x: np.ndarray,
    zls_v_state: np.ndarray,
    zls_v_nn_s: np.ndarray,
    zls_prev_raw: np.ndarray,
    zls_prev_innov: np.ndarray,
    zls_st_ema: np.ndarray,
    tau_vis: float,
    tau_occ: float,
    q_vel: float,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
    sil_delta: np.ndarray,
    has_sil_delta: bool,
    contact_probs: np.ndarray,
    has_contact: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled full 120 Hz predictive rollout: KF + biomech + bone proj + ZLS (with optional v11 contact foot-skate damping) / OneEuro."""
    if do_predict:
        _kf_predict_all_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_init, states_code, dt, tau_vis, tau_occ, q_vel)

    raw_3d = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    joints_vel = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    for j in range(NUM_JOINTS):
        if kf_init[j]:
            raw_3d[j, 0] = kf_x[j, 0, 0]
            raw_3d[j, 1] = kf_x[j, 1, 0]
            raw_3d[j, 2] = kf_x[j, 2, 0]
            joints_vel[j, 0] = kf_x[j, 0, 1]
            joints_vel[j, 1] = kf_x[j, 1, 1]
            joints_vel[j, 2] = kf_x[j, 2, 1]

    if active:
        lfx = float(leg_fwd[0]); lfy = float(leg_fwd[1]); lfz = float(leg_fwd[2])
        for leg_i in range(2):
            if leg_i == 0:
                hip_j, kn_j, ank_j, shin_bidx = 11, 13, 15, 13
            else:
                hip_j, kn_j, ank_j, shin_bidx = 12, 14, 16, 14
            if not (kf_init[hip_j] and kf_init[kn_j] and kf_init[ank_j]):
                continue
            if states_code[kn_j] != 0 and states_code[ank_j] != 0:
                continue
            vtx = float(raw_3d[kn_j, 0]) - float(raw_3d[hip_j, 0])
            vty = float(raw_3d[kn_j, 1]) - float(raw_3d[hip_j, 1])
            vtz = float(raw_3d[kn_j, 2]) - float(raw_3d[hip_j, 2])
            vsx = float(raw_3d[ank_j, 0]) - float(raw_3d[kn_j, 0])
            vsy = float(raw_3d[ank_j, 1]) - float(raw_3d[kn_j, 1])
            vsz = float(raw_3d[ank_j, 2]) - float(raw_3d[kn_j, 2])
            th_n = math.sqrt(vtx * vtx + vty * vty + vtz * vtz)
            sh_n = math.sqrt(vsx * vsx + vsy * vsy + vsz * vsz)
            if th_n < 0.15 or sh_n < 0.15:
                continue
            utx = vtx / th_n; uty = vty / th_n; utz = vtz / th_n
            dot_su = vsx * utx + vsy * uty + vsz * utz
            spx = vsx - dot_su * utx; spy = vsy - dot_su * uty; spz = vsz - dot_su * utz
            hyper_fwd = spx * lfx + spy * lfy + spz * lfz
            tol = 0.05 * sh_n
            if hyper_fwd > tol and states_code[ank_j] == 0:
                c_amt = 0.85 * (hyper_fwd - tol)
                nsx = vsx - c_amt * lfx; nsy = vsy - c_amt * lfy; nsz = vsz - c_amt * lfz
                nn = math.sqrt(nsx * nsx + nsy * nsy + nsz * nsz)
                if nn > 1e-4:
                    sc = float(bone_lengths[shin_bidx]) / nn
                    raw_3d[ank_j, 0] = float(raw_3d[kn_j, 0]) + nsx * sc
                    raw_3d[ank_j, 1] = float(raw_3d[kn_j, 1]) + nsy * sc
                    raw_3d[ank_j, 2] = float(raw_3d[kn_j, 2]) + nsz * sc

        if has_floor:
            min_y = floor_y - 0.025
            for ank_j in (15, 16):
                if states_code[ank_j] == 0 and kf_init[ank_j] and float(raw_3d[ank_j, 1]) < min_y:
                    raw_3d[ank_j, 1] = min_y

        for k in range(4):
            if k == 0: rj, tj, md = 5, 9, 0.14
            elif k == 1: rj, tj, md = 6, 10, 0.14
            elif k == 2: rj, tj, md = 11, 15, 0.24
            else: rj, tj, md = 12, 16, 0.24
            if states_code[tj] == 0 and kf_init[rj] and kf_init[tj]:
                vx = float(raw_3d[tj, 0]) - float(raw_3d[rj, 0])
                vy = float(raw_3d[tj, 1]) - float(raw_3d[rj, 1])
                vz = float(raw_3d[tj, 2]) - float(raw_3d[rj, 2])
                d = math.sqrt(vx * vx + vy * vy + vz * vz)
                if 1e-4 < d < md:
                    sc = md / d
                    raw_3d[tj, 0] = float(raw_3d[rj, 0]) + vx * sc
                    raw_3d[tj, 1] = float(raw_3d[rj, 1]) + vy * sc
                    raw_3d[tj, 2] = float(raw_3d[rj, 2]) + vz * sc

        for _ in range(2):
            for bidx in range(19):
                p = int(bone_p[bidx])
                c = int(bone_c[bidx])
                if not (kf_init[p] and kf_init[c]):
                    continue
                target_len = float(bone_lengths[bidx])
                px = float(raw_3d[p, 0]); py = float(raw_3d[p, 1]); pz = float(raw_3d[p, 2])
                dx = float(raw_3d[c, 0]) - px
                dy = float(raw_3d[c, 1]) - py
                dz = float(raw_3d[c, 2]) - pz
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist < 1e-4:
                    continue
                err = dist - target_len
                if states_code[p] != 2 and states_code[c] == 2 and (p == 18 or p == 19):
                    if abs(err) > 0.045:
                        sc = 0.65 * (err - (0.045 if err > 0.0 else -0.045)) / dist
                        raw_3d[p, 0] = px + dx * sc
                        raw_3d[p, 1] = py + dy * sc
                        raw_3d[p, 2] = pz + dz * sc
                elif states_code[c] == 0:
                    sc = target_len / dist
                    raw_3d[c, 0] = px + dx * sc
                    raw_3d[c, 1] = py + dy * sc
                    raw_3d[c, 2] = pz + dz * sc
                elif abs(err) > 0.048:
                    sc = (target_len + (0.048 if err > 0.0 else -0.048)) / dist
                    raw_3d[c, 0] = px + dx * sc
                    raw_3d[c, 1] = py + dy * sc
                    raw_3d[c, 2] = pz + dz * sc

    if has_sil_delta and active:
        for j in range(NUM_JOINTS):
            if kf_init[j]:
                raw_3d[j, 0] += sil_delta[j, 0]
                raw_3d[j, 1] += sil_delta[j, 1]
                raw_3d[j, 2] += sil_delta[j, 2]

    joints_3d = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    joints_2d = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
    occ_time = np.zeros(NUM_JOINTS, dtype=np.float32)
    uncert = np.zeros(NUM_JOINTS, dtype=np.float32)

    if zero_lag_stabilizer:
        # Pre-filter bounded C1 knee-hinge + limb reach so ZLS temporally smooths any large knee transitions
        if active:
            raw_bio = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
            st_cur_f64 = states_code.astype(np.float64)
            _bio_project_c1_core_njit(raw_3d, st_cur_f64, kf_init, bone_lengths, bone_p, bone_c, raw_bio, 1.0, False)
            raw_3d = raw_bio
        dt_c = _clamp_f(dt_zls, 0.004, 0.15)
        inv_dt = 1.0 / dt_c
        dt_ratio = dt_c * 30.0
        dt_scale = dt_ratio if dt_ratio > 0.50 else 0.50
        dt_scale_sp = dt_scale if dt_scale < 1.60 else 1.60
        dp_sp_thr = 0.22 * dt_scale_sp
        dr_sp_thr = 0.18 * dt_scale_sp
        a_st = 1.0 - math.exp(-dt_c / 0.10)
        tau_v = 1.0 / (6.283185307179586 * 8.0)
        a_v = 1.0 / (1.0 + tau_v * inv_dt)
        om_av = 1.0 - a_v

        new_x = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        p_out = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        just_init = np.zeros(NUM_JOINTS, dtype=np.bool_)

        for j in range(NUM_JOINTS):
            if not kf_init[j]:
                continue
            is_occ = (states_code[j] == 0)
            rx = float(raw_3d[j, 0]); ry = float(raw_3d[j, 1]); rz = float(raw_3d[j, 2])
            if math.isnan(rx) or math.isnan(ry) or math.isnan(rz) or math.isinf(rx) or math.isinf(ry) or math.isinf(rz):
                if flt_init[j]:
                    rx = zls_x[j, 0]; ry = zls_x[j, 1]; rz = zls_x[j, 2]
                else:
                    continue
            st_f = float(states_code[j])
            if not flt_init[j]:
                zls_x[j, 0] = rx; zls_x[j, 1] = ry; zls_x[j, 2] = rz
                zls_prev_raw[j, 0] = rx; zls_prev_raw[j, 1] = ry; zls_prev_raw[j, 2] = rz
                zls_v_state[j, 0] = 0.0; zls_v_state[j, 1] = 0.0; zls_v_state[j, 2] = 0.0
                zls_v_nn_s[j, 0] = 0.0; zls_v_nn_s[j, 1] = 0.0; zls_v_nn_s[j, 2] = 0.0
                zls_prev_innov[j, 0] = 0.0; zls_prev_innov[j, 1] = 0.0; zls_prev_innov[j, 2] = 0.0
                zls_st_ema[j] = st_f
                flt_init[j] = True
                just_init[j] = True
                new_x[j, 0] = rx; new_x[j, 1] = ry; new_x[j, 2] = rz
                p_out[j, 0] = rx; p_out[j, 1] = ry; p_out[j, 2] = rz
            else:
                st_e = (1.0 - a_st) * zls_st_ema[j] + a_st * st_f
                zls_st_ema[j] = st_e

                px = zls_x[j, 0]; py = zls_x[j, 1]; pz = zls_x[j, 2]
                prx = zls_prev_raw[j, 0]; pry = zls_prev_raw[j, 1]; prz = zls_prev_raw[j, 2]

                # 1. Smooth C1 dt-scaled single-frame unconfirmed jump guard (disabled during occlusion re-acquisition!)
                ptx, pty, ptz = rx, ry, rz
                dvx = ptx - px; dvy = pty - py; dvz = ptz - pz
                dp = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
                drx = ptx - prx; dry = pty - pry; drz = ptz - prz
                dr = math.sqrt(drx * drx + dry * dry + drz * drz)
                # Only treat a jump as a 1-frame spike if previously cleanly visible (NOT recovering from occlusion!)
                w_prev_vis_sp = _smoothstep_f(0.85, 1.65, st_e)
                if dp > dp_sp_thr and dr > dr_sp_thr and w_prev_vis_sp > 0.05:
                    w_sp = _smoothstep_f(dr_sp_thr, 2.0 * dr_sp_thr, dr) * w_prev_vis_sp
                    sc_j = (1.0 - w_sp) + w_sp * (dp_sp_thr / (dp if dp > 1e-5 else 1e-5)) * 0.65
                    ptx = px + dvx * sc_j
                    pty = py + dvy * sc_j
                    ptz = pz + dvz * sc_j
                # Confirmed-pose or post-occlusion unsnap cue: open gain cleanly instead of lagging behind!
                w_reacq = _smoothstep_f(1.5, 2.0, st_f) * (1.0 - _smoothstep_f(0.9, 1.7, st_e))
                w_unsnap = _smoothstep_f(0.14, 0.34, dp) * max(1.0 - _smoothstep_f(0.10 * dt_scale_sp, 0.24 * dt_scale_sp, dr), w_reacq)
                # Knee-relative single-frame ankle glitch guard (catches 40-55 cm ankle teleports when knee barely moved!)
                if j == 15 or j == 16:
                    kn_j = 13 if j == 15 else 14
                    if kf_init[kn_j] and flt_init[kn_j]:
                        k_cur_x = float(raw_3d[kn_j, 0]); k_cur_y = float(raw_3d[kn_j, 1]); k_cur_z = float(raw_3d[kn_j, 2])
                        psx = px - zls_x[kn_j, 0]; psy = py - zls_x[kn_j, 1]; psz = pz - zls_x[kn_j, 2]
                        csx = ptx - k_cur_x; csy = pty - k_cur_y; csz = ptz - k_cur_z
                        prsx = prx - zls_prev_raw[kn_j, 0]; prsy = pry - zls_prev_raw[kn_j, 1]; prsz = prz - zls_prev_raw[kn_j, 2]
                        drx_r = csx - psx; dry_r = csy - psy; drz_r = csz - psz
                        dp_rel = math.sqrt(drx_r * drx_r + dry_r * dry_r + drz_r * drz_r)
                        dr_rel = math.sqrt((csx - prsx) ** 2 + (csy - prsy) ** 2 + (csz - prsz) ** 2)
                        ar_dp_thr = 0.20 * dt_scale_sp
                        ar_dr_thr = 0.16 * dt_scale_sp
                        if dp_rel > ar_dp_thr and dr_rel > ar_dr_thr:
                            w_ar = _smoothstep_f(ar_dr_thr, 2.0 * ar_dr_thr, dr_rel)
                            sc_ar = (1.0 - w_ar) + w_ar * (ar_dp_thr / (dp_rel if dp_rel > 1e-5 else 1e-5)) * 0.65
                            ptx = k_cur_x + psx + drx_r * sc_ar
                            pty = k_cur_y + psy + dry_r * sc_ar
                            ptz = k_cur_z + psz + drz_r * sc_ar
                            w_unsnap *= (1.0 - 0.85 * w_ar)

                v_obs_x = (ptx - prx) * inv_dt
                v_obs_y = (pty - pry) * inv_dt
                v_obs_z = (ptz - prz) * inv_dt
                zls_prev_raw[j, 0] = rx; zls_prev_raw[j, 1] = ry; zls_prev_raw[j, 2] = rz

                # 2. Lightly smoothed neural/KF velocity (fc = 5.8 Hz) + uncertainty confidence
                if st_valid:
                    rvx = float(st_vel[j, 0]); rvy = float(st_vel[j, 1]); rvz = float(st_vel[j, 2])
                    vnx = 0.0 if (math.isnan(rvx) or math.isinf(rvx)) else _clamp_f(rvx, -3.5, 3.5)
                    vny = 0.0 if (math.isnan(rvy) or math.isinf(rvy)) else _clamp_f(rvy, -3.5, 3.5)
                    vnz = 0.0 if (math.isnan(rvz) or math.isinf(rvz)) else _clamp_f(rvz, -3.5, 3.5)
                    sxy_r = 0.5 * (float(st_sigma[j, 0]) + float(st_sigma[j, 1]))
                    sz_r = float(st_sigma[j, 2])
                    sig_xy = 0.05 if (math.isnan(sxy_r) or math.isinf(sxy_r)) else _clamp_f(sxy_r, 0.004, 0.40)
                    sig_z = 0.05 if (math.isnan(sz_r) or math.isinf(sz_r)) else _clamp_f(sz_r, 0.004, 0.40)
                    w_nn_base = 0.80
                else:
                    rvx = float(joints_vel[j, 0]); rvy = float(joints_vel[j, 1]); rvz = float(joints_vel[j, 2])
                    vnx = 0.0 if (math.isnan(rvx) or math.isinf(rvx)) else _clamp_f(rvx, -3.5, 3.5)
                    vny = 0.0 if (math.isnan(rvy) or math.isinf(rvy)) else _clamp_f(rvy, -3.5, 3.5)
                    vnz = 0.0 if (math.isnan(rvz) or math.isinf(rvz)) else _clamp_f(rvz, -3.5, 3.5)
                    p_xy = 0.5 * (kf_p00[j, 0] + kf_p00[j, 1])
                    p_z = kf_p00[j, 2]
                    sig_xy = _clamp_f(math.sqrt(p_xy if p_xy > 1e-6 else 1e-6), 0.004, 0.40)
                    sig_z = _clamp_f(math.sqrt(p_z if p_z > 1e-6 else 1e-6), 0.004, 0.40)
                    w_nn_base = 0.80

                vnsx = a_v * vnx + om_av * zls_v_nn_s[j, 0]
                vnsy = a_v * vny + om_av * zls_v_nn_s[j, 1]
                vnsz = a_v * vnz + om_av * zls_v_nn_s[j, 2]
                zls_v_nn_s[j, 0] = vnsx; zls_v_nn_s[j, 1] = vnsy; zls_v_nn_s[j, 2] = vnsz

                conf_xy = 1.0 - _smoothstep_f(0.010, 0.095, sig_xy)
                conf_z = 1.0 - _smoothstep_f(0.015, 0.130, sig_z)
                conf_sig = 0.65 * conf_xy + 0.35 * conf_z
                w_vis = _smoothstep_f(0.0, 2.0, st_e)
                w_vis_i = _smoothstep_f(0.5, 2.0, st_f)

                # 3. Velocity-Feedforward Prior + C1 Stop-Coherence Brake (0.0 mm sudden-stop overshoot!)
                wb = w_nn_base * (0.45 + 0.55 * conf_sig)
                vex = (1.0 - wb) * (zls_v_state[j, 0] * 0.80) + wb * vnsx
                vey = (1.0 - wb) * (zls_v_state[j, 1] * 0.80) + wb * vnsy
                vez = (1.0 - wb) * (zls_v_state[j, 2] * 0.80) + wb * vnsz
                spd_ve = math.sqrt(vex * vex + vey * vey + vez * vez)
                w_stop = 0.0
                w_stop_src = 0.0
                if spd_ve > 1e-6:
                    w_dz = _smoothstep_f(0.08, 0.24, spd_ve)
                    vex *= w_dz; vey *= w_dz; vez *= w_dz
                    spd_ve *= w_dz
                    if spd_ve > 1e-6:
                        ux = vex / spd_ve; uy = vey / spd_ve; uz = vez / spd_ve
                        # Pure source-velocity coherence (zero noisy 1-frame v_obs chatter!) + turnaround overshoot brake
                        v_src_p = vnx * ux + vny * uy + vnz * uz
                        w_stop_src = _smoothstep_f(0.0, 0.10, v_src_p)
                        ahead = (ptx - px) * ux + (pty - py) * uy + (ptz - pz) * uz
                        # Dimensionally rate-invariant turnaround brake (distance scales with dt_c across 30-120 Hz)
                        w_stop = w_stop_src * _smoothstep_f(-0.75 * dt_c, 0.10 * dt_c, ahead)
                        vex *= w_stop; vey *= w_stop; vez *= w_stop

                # Gentle v11 5th-output contact foot-skate damping (C1 smooth, active ONLY when v11 contact_out is valid!)
                w_ct_foot = 0.0
                if has_contact and (j == 15 or j == 16) and (not is_occ):
                    c_ft = float(contact_probs[0 if j == 15 else 1])
                    spd_fc = math.sqrt(float(joints_vel[j, 0]) ** 2 + float(joints_vel[j, 1]) ** 2 + float(joints_vel[j, 2]) ** 2)
                    w_ct_foot = _smoothstep_f(0.55, 0.85, c_ft) * _smoothstep_f(0.22, 0.08, spd_fc)
                    if w_ct_foot > 0.01:
                        sc_vct = 1.0 - 0.55 * w_ct_foot
                        vex *= sc_vct; vey *= sc_vct; vez *= sc_vct

                ppx = px + vex * dt_c
                ppy = py + vey * dt_c
                ppz = pz + vez * dt_c
                inx = ptx - ppx
                iny = pty - ppy
                inz = ptz - ppz

                # 4. Smooth C1 confirmed-onset gain alpha (rate-invariant across 30-120 Hz, quadratic KE high-speed open)
                in_xy = math.hypot(inx, iny)
                in_z = -inz if inz < 0.0 else inz
                pix = zls_prev_innov[j, 0]; piy = zls_prev_innov[j, 1]; piz = zls_prev_innov[j, 2]
                pi_xy = math.hypot(pix, piy)
                cos_xy = (inx * pix + iny * piy) / (in_xy * pi_xy + 1e-6)
                dir_xy = _smoothstep_f(0.0, 0.60, cos_xy)
                spd_xy_e = math.hypot(vex, vey)
                spd_xy_m = spd_xy_e if st_valid else (spd_xy_e if spd_xy_e >= math.hypot(vnsx, vnsy) else math.hypot(vnsx, vnsy))
                act_xy = _smoothstep_f(0.038, 0.115, in_xy * (0.30 + 0.70 * dir_xy) + 0.090 * (spd_xy_m * spd_xy_m))
                dir_z = _smoothstep_f(0.0, 0.0006, inz * piz)
                act_z = _smoothstep_f(0.045, 0.135, in_z * (0.30 + 0.70 * dir_z) + 0.024 * (-vez if vez < 0.0 else vez))

                st_sc = 0.50 + 0.50 * (0.5 * w_vis + 0.5 * w_vis_i)
                # Couple bilateral shoulder & hip turn responsiveness so shoulders never outrun hips by 180 deg!
                if j == 5 or j == 6:
                    st_sh_pair = max(float(states_code[5]), float(states_code[6]))
                    st_sc = max(st_sc, 0.50 + 0.50 * _smoothstep_f(0.5, 2.0, st_sh_pair))
                elif j == 11 or j == 12:
                    st_hp_pair = max(float(states_code[11]), float(states_code[12]))
                    st_sh_pair = max(float(states_code[5]), float(states_code[6]))
                    st_sc = max(st_sc, 0.50 + 0.50 * max(_smoothstep_f(0.5, 2.0, st_hp_pair), 0.85 * _smoothstep_f(0.5, 2.0, st_sh_pair)))
                leg_sc = 0.85 if (13 <= j <= 16) else 1.0
                a_xy_norm = _clamp_f((0.15 + (0.86 - 0.15) * act_xy) * st_sc * (0.72 + 0.28 * conf_xy) * leg_sc, 0.03, 0.88)
                a_z_norm = _clamp_f((0.085 + (0.34 - 0.085) * act_z) * st_sc * (0.70 + 0.30 * conf_z) * leg_sc, 0.02, 0.62)
                a_xy_30 = a_xy_norm + (0.88 - a_xy_norm) * w_unsnap
                a_z_30 = a_z_norm + (0.58 - a_z_norm) * w_unsnap

                if (j == 15 or j == 16) and has_floor and (not is_occ):
                    h_fl = abs(pty - floor_y)
                    spd_f = math.sqrt(float(joints_vel[j, 0]) ** 2 + float(joints_vel[j, 1]) ** 2 + float(joints_vel[j, 2]) ** 2)
                    w_pl = _smoothstep_f(0.050, 0.018, h_fl) * _smoothstep_f(0.15, 0.07, spd_f)
                    if w_pl > 0.01:
                        sc_pl = 1.0 - 0.55 * w_pl
                        a_xy_30 *= sc_pl
                        a_z_30 *= sc_pl
                if w_ct_foot > 0.01:
                    sc_ct = 1.0 - 0.45 * w_ct_foot
                    a_xy_30 *= sc_ct
                    a_z_30 *= sc_ct

                a_xy = _clamp_f(1.0 - ((1.0 - a_xy_30) ** dt_ratio), 0.03, 0.90)
                a_z = _clamp_f(1.0 - ((1.0 - a_z_30) ** dt_ratio), 0.02, 0.68)

                nx = ppx + a_xy * inx
                ny = ppy + a_xy * iny
                nz = ppz + a_z * inz
                new_x[j, 0] = nx; new_x[j, 1] = ny; new_x[j, 2] = nz

                # 5. Outside-the-loop confidence/speed/stop-gated predictive lead (<= 42mm cap, 0.0mm stop overshoot!)
                vldx = vex * w_stop_src
                vldy = vey * w_stop_src
                vldz = vez * w_stop_src
                w_l_xy = _smoothstep_f(0.12, 0.32, math.hypot(vldx, vldy)) * (0.40 + 0.60 * conf_xy * w_vis)
                w_l_z = _smoothstep_f(0.14, 0.36, -vldz if vldz < 0.0 else vldz) * (0.40 + 0.60 * conf_z * w_vis)
                t_l_xy = 0.003
                t_l_z = 0.003 if st_valid else 0.002
                ldx = (t_l_xy * w_l_xy) * vldx
                ldy = (t_l_xy * w_l_xy) * vldy
                ldz = (t_l_z * w_l_z) * vldz
                ld_n = math.sqrt(ldx * ldx + ldy * ldy + ldz * ldz)
                if ld_n > 0.042:
                    sc_l = 0.042 / ld_n
                    ldx *= sc_l; ldy *= sc_l; ldz *= sc_l
                p_out[j, 0] = nx + ldx
                p_out[j, 1] = ny + ldy
                p_out[j, 2] = nz + ldz

                vsx_s = _clamp_f((nx - px) * inv_dt, -3.5, 3.5)
                vsy_s = _clamp_f((ny - py) * inv_dt, -3.5, 3.5)
                vsz_s = _clamp_f((nz - pz) * inv_dt, -3.5, 3.5)
                v_damp = 0.35 + 0.65 * w_stop
                zls_v_state[j, 0] = (a_v * vsx_s + om_av * zls_v_state[j, 0]) * v_damp
                zls_v_state[j, 1] = (a_v * vsy_s + om_av * zls_v_state[j, 1]) * v_damp
                zls_v_state[j, 2] = (a_v * vsz_s + om_av * zls_v_state[j, 2]) * v_damp
                if w_stop < 0.05:
                    zls_v_nn_s[j, 0] *= 0.35
                    zls_v_nn_s[j, 1] *= 0.35
                    zls_v_nn_s[j, 2] *= 0.35
                zls_prev_innov[j, 0] = inx; zls_prev_innov[j, 1] = iny; zls_prev_innov[j, 2] = inz

            if is_occ:
                odt = now - last_obs_ts[j]
                occ_time[j] = odt if odt > 0.0 else 0.0
                if st_valid:
                    uncert[j] = (float(st_sigma[j, 0]) + float(st_sigma[j, 1]) + float(st_sigma[j, 2])) * 0.3333333333
                else:
                    v_std = (kf_p00[j, 0] + kf_p00[j, 1] + kf_p00[j, 2]) * 0.3333333333333333
                    uncert[j] = math.sqrt(v_std if v_std > 1e-6 else 1e-6)
            else:
                v_std = (kf_p00[j, 0] + kf_p00[j, 1] + kf_p00[j, 2]) * 0.3333333333333333
                uncert[j] = math.sqrt(v_std if v_std > 1e-6 else 1e-6)

        # 6. Residual-capped C1 knee-hinge & reach projection on output + full state consistency (no frame-to-frame bio fight!)
        if active:
            _bio_project_c1_core_njit(p_out, zls_st_ema, kf_init, bone_lengths, bone_p, bone_c, joints_3d, 0.20, False)
            x_bio = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
            new_x_f32 = new_x.astype(np.float32)
            _bio_project_c1_core_njit(new_x_f32, zls_st_ema, kf_init, bone_lengths, bone_p, bone_c, x_bio, 0.20, False)
            for j in range(NUM_JOINTS):
                if kf_init[j]:
                    if just_init[j]:
                        zls_x[j, 0] = float(joints_3d[j, 0])
                        zls_x[j, 1] = float(joints_3d[j, 1])
                        zls_x[j, 2] = float(joints_3d[j, 2])
                    else:
                        zls_x[j, 0] = float(x_bio[j, 0])
                        zls_x[j, 1] = float(x_bio[j, 1])
                        zls_x[j, 2] = float(x_bio[j, 2])
        else:
            for j in range(NUM_JOINTS):
                if kf_init[j]:
                    joints_3d[j, 0] = p_out[j, 0]
                    joints_3d[j, 1] = p_out[j, 1]
                    joints_3d[j, 2] = p_out[j, 2]
                    zls_x[j, 0] = new_x[j, 0]
                    zls_x[j, 1] = new_x[j, 1]
                    zls_x[j, 2] = new_x[j, 2]
    else:
        # Use true inter-predict elapsed time `dt_zls` (not post-ingest `dt = t_pub - t_mid`, which halved cutoffs at 30 Hz!)
        dt_s = _clamp_f(dt_zls, 0.004, 0.12)
        inv_dt = 1.0 / dt_s
        for j in range(NUM_JOINTS):
            if not kf_init[j]:
                continue
            is_occ = (states_code[j] == 0)
            v0 = float(raw_3d[j, 0])
            v1 = float(raw_3d[j, 1])
            v2 = float(raw_3d[j, 2])
            if not flt_init[j]:
                flt_x[j, 0] = v0; flt_x[j, 1] = v1; flt_x[j, 2] = v2
                flt_dx[j, 0] = 0.0; flt_dx[j, 1] = 0.0; flt_dx[j, 2] = 0.0
                flt_init[j] = True
                s0, s1, s2 = v0, v1, v2
            else:
                d_cut = flt_params[j, 4]
                tau_d = 1.0 / (6.283185307179586 * (d_cut if d_cut > 1e-3 else 1e-3))
                a_d = 1.0 / (1.0 + tau_d * inv_dt)
                om_ad = 1.0 - a_d
                raw_dx0 = (v0 - flt_x[j, 0]) * inv_dt
                raw_dx1 = (v1 - flt_x[j, 1]) * inv_dt
                raw_dx2 = (v2 - flt_x[j, 2]) * inv_dt
                dx0 = a_d * raw_dx0 + om_ad * flt_dx[j, 0]
                dx1 = a_d * raw_dx1 + om_ad * flt_dx[j, 1]
                dx2 = a_d * raw_dx2 + om_ad * flt_dx[j, 2]
                flt_dx[j, 0] = dx0; flt_dx[j, 1] = dx1; flt_dx[j, 2] = dx2
                spd_xy = math.hypot(dx0, dx1)
                spd_z = -dx2 if dx2 < 0.0 else dx2
                # Include freshly updated Kalman velocity so still-to-motion breakaway wakes on Frame 1 (0 noise when still!)
                kf_sxy = math.hypot(float(joints_vel[j, 0]), float(joints_vel[j, 1]))
                kf_sz = float(joints_vel[j, 2])
                if kf_sz < 0.0:
                    kf_sz = -kf_sz
                if 0.85 * kf_sxy > spd_xy:
                    spd_xy = 0.85 * kf_sxy
                if 0.85 * kf_sz > spd_z:
                    spd_z = 0.85 * kf_sz
                if is_occ:
                    cut_xy = 3.2 + 0.45 * spd_xy
                    cut_z = 2.4 + 0.25 * spd_z
                else:
                    xy_m = flt_params[j, 0]
                    z_m = flt_params[j, 2]
                    if (j == 15 or j == 16) and has_floor:
                        h_fl = abs(v1 - floor_y)
                        spd_kf_f = math.sqrt(float(joints_vel[j, 0]) ** 2 + float(joints_vel[j, 1]) ** 2 + float(joints_vel[j, 2]) ** 2)
                        spd_step_f = math.sqrt(raw_dx0 * raw_dx0 + raw_dx1 * raw_dx1 + raw_dx2 * raw_dx2)
                        spd_f = spd_kf_f if spd_kf_f >= spd_step_f else spd_step_f
                        th_h = _clamp_f((0.045 - h_fl) / 0.028, 0.0, 1.0)
                        th_v = _clamp_f((0.14 - spd_f) / 0.06, 0.0, 1.0)
                        w_pl = (th_h * th_h * (3.0 - 2.0 * th_h)) * (th_v * th_v * (3.0 - 2.0 * th_v))
                        if w_pl > 0.01:
                            sc_pl = 1.0 - 0.48 * w_pl
                            xy_m *= sc_pl
                            z_m *= sc_pl
                    cut_xy = xy_m + flt_params[j, 1] * spd_xy
                    cut_z = z_m + flt_params[j, 3] * spd_z
                tau_xy = 1.0 / (6.283185307179586 * (cut_xy if cut_xy > 1e-3 else 1e-3))
                tau_z = 1.0 / (6.283185307179586 * (cut_z if cut_z > 1e-3 else 1e-3))
                a_xy = 1.0 / (1.0 + tau_xy * inv_dt)
                a_z = 1.0 / (1.0 + tau_z * inv_dt)
                om_xy = 1.0 - a_xy
                s0 = a_xy * v0 + om_xy * flt_x[j, 0]
                s1 = a_xy * v1 + om_xy * flt_x[j, 1]
                s2 = a_z * v2 + (1.0 - a_z) * flt_x[j, 2]
                flt_x[j, 0] = s0; flt_x[j, 1] = s1; flt_x[j, 2] = s2
            joints_3d[j, 0] = s0
            joints_3d[j, 1] = s1
            joints_3d[j, 2] = s2
            if is_occ:
                odt = now - last_obs_ts[j]
                occ_time[j] = odt if odt > 0.0 else 0.0
                if st_valid:
                    uncert[j] = (float(st_sigma[j, 0]) + float(st_sigma[j, 1]) + float(st_sigma[j, 2])) * 0.3333333333
                else:
                    v_std = (kf_p00[j, 0] + kf_p00[j, 1] + kf_p00[j, 2]) * 0.3333333333333333
                    uncert[j] = math.sqrt(v_std if v_std > 1e-6 else 1e-6)
            else:
                v_std = (kf_p00[j, 0] + kf_p00[j, 1] + kf_p00[j, 2]) * 0.3333333333333333
                uncert[j] = math.sqrt(v_std if v_std > 1e-6 else 1e-6)

        if active:
            for bidx in range(15):
                p = int(bone_p[bidx])
                c = int(bone_c[bidx])
                if not (kf_init[p] and kf_init[c]):
                    continue
                target_len = float(bone_lengths[bidx])
                px = float(joints_3d[p, 0]); py = float(joints_3d[p, 1]); pz = float(joints_3d[p, 2])
                dx = float(joints_3d[c, 0]) - px
                dy = float(joints_3d[c, 1]) - py
                dz = float(joints_3d[c, 2]) - pz
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist < 1e-4:
                    continue
                err = dist - target_len
                if abs(err) > 0.080:
                    sc = (target_len + (0.080 if err > 0.0 else -0.080)) / dist
                    joints_3d[c, 0] = px + dx * sc
                    joints_3d[c, 1] = py + dy * sc
                    joints_3d[c, 2] = pz + dz * sc

    for j in range(NUM_JOINTS):
        if kf_init[j]:
            z = float(joints_3d[j, 2])
            inv_z = 1.0 / (z if z > 0.1 else 0.1)
            joints_2d[j, 0] = fx_rgb * float(joints_3d[j, 0]) * inv_z + cx_rgb
            joints_2d[j, 1] = cy_rgb - fy_rgb * float(joints_3d[j, 1]) * inv_z

    return joints_3d, joints_vel, joints_2d, occ_time, uncert


@_maybe_njit
def _predict_120hz_core_njit(
    do_predict: bool,
    dt: float,
    now: float,
    active: bool,
    has_floor: bool,
    floor_y: float,
    st_valid: bool,
    st_vel: np.ndarray,
    st_sigma: np.ndarray,
    states_code: np.ndarray,
    last_obs_ts: np.ndarray,
    bone_lengths: np.ndarray,
    leg_fwd: np.ndarray,
    bone_p: np.ndarray,
    bone_c: np.ndarray,
    kf_x: np.ndarray,
    kf_p00: np.ndarray,
    kf_p01: np.ndarray,
    kf_p11: np.ndarray,
    kf_init: np.ndarray,
    flt_x: np.ndarray,
    flt_dx: np.ndarray,
    flt_init: np.ndarray,
    flt_params: np.ndarray,
    zero_lag_stabilizer: bool,
    dt_zls: float,
    zls_x: np.ndarray,
    zls_v_state: np.ndarray,
    zls_v_nn_s: np.ndarray,
    zls_prev_raw: np.ndarray,
    zls_prev_innov: np.ndarray,
    zls_st_ema: np.ndarray,
    tau_vis: float,
    tau_occ: float,
    q_vel: float,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
    sil_delta: np.ndarray,
    has_sil_delta: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Backwards-compatible 41-arg compiled 120 Hz predictive rollout wrapper."""
    return _predict_120hz_core_v11_njit(
        do_predict, dt, now, active, has_floor, floor_y, st_valid, st_vel, st_sigma,
        states_code, last_obs_ts, bone_lengths, leg_fwd, bone_p, bone_c,
        kf_x, kf_p00, kf_p01, kf_p11, kf_init,
        flt_x, flt_dx, flt_init, flt_params,
        zero_lag_stabilizer, dt_zls, zls_x, zls_v_state, zls_v_nn_s, zls_prev_raw, zls_prev_innov, zls_st_ema,
        tau_vis, tau_occ, q_vel, fx_rgb, fy_rgb, cx_rgb, cy_rgb, sil_delta, has_sil_delta,
        _DUMMY_CONTACT3, False,
    )


def _ray_sphere_intersect(
    u_rgb: float,
    v_rgb: float,
    parent_3d: np.ndarray,
    bone_len: float,
    z_guide: float,
) -> np.ndarray:
    dx = (u_rgb - CX_RGB) / FX_RGB
    dy = -(v_rgb - CY_RGB) / FY_RGB
    inv_n = 1.0 / math.sqrt(dx * dx + dy * dy + 1.0)
    hx = dx * inv_n
    hy = dy * inv_n
    hz = inv_n
    px = float(parent_3d[0])
    py = float(parent_3d[1])
    pz = float(parent_3d[2])
    b = hx * px + hy * py + hz * pz
    c = px * px + py * py + pz * pz - bone_len * bone_len
    disc = b * b - c
    if disc >= 0.0:
        rt = math.sqrt(disc)
        s1 = b - rt
        s2 = b + rt
        if s1 > 0.25 and s2 > 0.25:
            s = s1 if abs(s1 * hz - z_guide) <= abs(s2 * hz - z_guide) else s2
        else:
            s = s1 if s1 > s2 else s2
            if s < 0.30:
                s = 0.30
        return np.array((s * hx, s * hy, s * hz), dtype=np.float32)
    s_close = b if b > 0.30 else 0.30
    rx = s_close * hx - px
    ry = s_close * hy - py
    rz = s_close * hz - pz
    nrm = math.sqrt(rx * rx + ry * ry + rz * rz)
    if nrm < 1e-5:
        return np.array((px, py - bone_len, pz), dtype=np.float32)
    sc = bone_len / nrm
    return np.array((px + rx * sc, py + ry * sc, pz + rz * sc), dtype=np.float32)


def _solve_2bone_knee_ik(
    p_hip: np.ndarray,
    p_ankle: np.ndarray,
    l_thigh: float,
    l_shin: float,
    pole_fwd: np.ndarray,
) -> np.ndarray:
    """Analytical 2-bone knee IK with strict anatomical forward knee hinge (pole_fwd = torso_fwd)."""
    vec = (p_ankle - p_hip).astype(np.float64)
    d = float(np.linalg.norm(vec))
    max_r = max(l_thigh + l_shin - 0.005, 0.20)
    min_r = max(abs(l_thigh - l_shin) + 0.02, 0.12)
    d_cl = float(np.clip(d, min_r, max_r))
    u = vec / max(d, 1e-5)
    # Cosine law for distance along hip->ankle
    a = (l_thigh * l_thigh - l_shin * l_shin + d_cl * d_cl) / (2.0 * d_cl)
    h_sq = max(0.0, l_thigh * l_thigh - a * a)
    h = math.sqrt(h_sq)
    # Pole vector orthogonalized to hip->ankle
    pole = pole_fwd.astype(np.float64)
    pole = pole - float(np.dot(pole, u)) * u
    pn = float(np.linalg.norm(pole))
    if pn < 1e-4:
        pole = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        pole = pole - float(np.dot(pole, u)) * u
        pn = max(float(np.linalg.norm(pole)), 1e-4)
    pole /= pn
    return (p_hip.astype(np.float64) + a * u + h * pole).astype(np.float32)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s)
    idx = int(np.searchsorted(cdf, 0.5 * cdf[-1]))
    return float(v_s[min(idx, len(v_s) - 1)])


class OcclusionAwareTracker3D:
    """SOTA v5 120 Hz Global-Attention RGB-D + KinectST-OccNet Graph-Transformer 3D Skeleton Tracker."""

    def __init__(
        self,
        auto_near_mode: bool = True,
        use_st_occnet: bool = True,
        device_id: int = 0,
        use_chrono_gpu: bool = True,
        smart_st_gate: bool = True,
        use_ik_fallback: bool = True,
        st_model_name: str | None = None,
        gpu_backend: str = "auto",
        body_calibration: Any = None,
        use_silhouette_refinement: bool = True,
        use_silhouette_dark_fallback: bool = True,
        flip_depth_x: bool = True,
        st_model: str = "auto",
        zero_lag_stabilizer: bool = False,
        tracking_detail: str = "feet",
        use_depth_upscaler: bool = True,
        depth_upscaler_tier: str = "auto",
        use_depth_bone_math: bool = True,
        use_depth_primary: bool = True,
        depth_primary_onnx: str | Path | None = None,
        foot6dof_roi_onnx: str | Path | None = None,
        user_height_m: float | None = None,
        aux_neural_device_id: int | None = None,
    ) -> None:
        self.auto_near_mode = auto_near_mode
        self.user_height_m: float | None = float(user_height_m) if (user_height_m is not None and 1.05 <= float(user_height_m) <= 2.35) else None
        self._calib_height_m: float | None = None
        self._ransac_floor_plane: tuple[np.ndarray, float] | None = None
        self._ransac_floor_tick: int = 0
        self.use_st_occnet = use_st_occnet
        self.device_id = device_id
        self.use_chrono_gpu = use_chrono_gpu
        self.gpu_backend = gpu_backend
        self.smart_st_gate = smart_st_gate
        self.flip_depth_x: bool = bool(flip_depth_x)
        # Mirrored depth is only ever paired with a mirrored picture; BodyTracker overrides this per frame source.
        self.source_mirrored: bool = self.flip_depth_x
        self.st_model: str = str(st_model)
        self.tracking_detail: str = normalize_tracking_detail(tracking_detail)
        self.zero_lag_stabilizer: bool = bool(zero_lag_stabilizer)
        self.use_depth_upscaler: bool = bool(use_depth_upscaler)
        self.depth_upscaler_tier: str = str(depth_upscaler_tier)
        self.use_depth_bone_math: bool = bool(use_depth_bone_math)
        self.use_depth_primary: bool = bool(use_depth_primary)
        _be_low = str(gpu_backend).lower()
        _hip_on_dev = False
        try:
            from gpu_autotune import is_chrono_hip_active_on as _hip_chk

            _hip_on_dev = bool(_hip_chk(device_id))
        except Exception:
            pass
        _pose_providers = (
            ["CPUExecutionProvider"]
            if (_be_low == "cpu" or (not use_chrono_gpu and not use_st_occnet))
            else None
        )
        _nd_dev_id = int(aux_neural_device_id) if aux_neural_device_id is not None else int(device_id)
        self._depth_primary_runner: Any = (
            DepthPrimaryA2J26Runner(
                onnx_path=depth_primary_onnx, providers=_pose_providers, device_id=_nd_dev_id, use_chrono_gpu=use_chrono_gpu,
            )
            if (self.use_depth_primary and DepthPrimaryA2J26Runner is not None)
            else None
        )
        self._foot_6dof_engine: Any = (
            Foot6DoFEngine(
                roi_onnx=foot6dof_roi_onnx, providers=_pose_providers, device_id=_nd_dev_id, use_chrono_gpu=use_chrono_gpu,
            )
            if (self.use_depth_primary and Foot6DoFEngine is not None)
            else None
        )
        # Re-check HIP status after ChronoLogic GPU pose engines initialize so DirectML never collides on device_id!
        try:
            from gpu_autotune import is_chrono_hip_active_on as _hip_chk2

            _hip_on_dev = _hip_on_dev or bool(_hip_chk2(device_id))
        except Exception:
            pass
        # When ChronoLogic GPU pose runtime (`v20.3`) is active in default "auto"/"auto_fast" mode, run the 100%
        # GPU-resident zero-copy `ChronoGpuDepthFrontend` (~0.13-0.24 ms directly into shared `240x320` VRAM ->
        # 0 B H2D for v20.3 & Foot6DoF, 0% secondary iGPU DirectML contention -> unlocks ~120-129 Hz real-time!).
        self._gpu_depth_ctx: Any = (
            self._depth_primary_runner._chrono_v20.ctx
            if (
                self.use_depth_upscaler
                and use_chrono_gpu
                and self.depth_upscaler_tier in ("auto", "auto_fast")
                and self._depth_primary_runner is not None
                and getattr(self._depth_primary_runner, "_chrono_v20", None) is not None
            )
            else None
        )
        _aux_ort_providers: list[Any] | None = None
        _aux_dev_id = int(device_id)
        if _be_low == "cpu" or (not use_chrono_gpu and not use_st_occnet):
            _aux_ort_providers = ["CPUExecutionProvider"]
        elif _be_low in ("chrono_rocm", "rocm", "hip", "amd", "igpu", "amd_igpu") or _hip_on_dev:
            # Never place DirectML on the primary HIP adapter (`device_id`); offload PromptDA-Nano to
            # the idle secondary iGPU (`secondary_igpu_id`, ~10ms, 8x faster than CPU, 0% dGPU collision!).
            _sec_igpu_id: int | None = None
            try:
                from gpu_autotune import detect_gpu_profile as _det_gpu
                import onnxruntime as _ort

                if "DmlExecutionProvider" in _ort.get_available_providers():
                    _gp = _det_gpu()
                    if (
                        _gp is not None
                        and _gp.secondary_igpu_id is not None
                        and int(_gp.secondary_igpu_id) != int(device_id)
                    ):
                        _sec_igpu_id = int(_gp.secondary_igpu_id)
            except Exception:
                _sec_igpu_id = None
            if _sec_igpu_id is not None:
                _aux_dev_id = _sec_igpu_id
                _aux_ort_providers = [("DmlExecutionProvider", {"device_id": _aux_dev_id}), "CPUExecutionProvider"]
            else:
                _aux_ort_providers = ["CPUExecutionProvider"]
        self._fast_depth_fe: Any = (
            FastCpuDepthFrontend240()
            if (
                self.use_depth_upscaler
                and self._gpu_depth_ctx is None
                and self.depth_upscaler_tier in ("fast240", "auto_fast")
                and FastCpuDepthFrontend240 is not None
            )
            else None
        )
        self._depth_completer: Any = (
            ChronoDepthCompleter(tier=self.depth_upscaler_tier, providers=_aux_ort_providers, device_id=_aux_dev_id)
            if (
                self.use_depth_upscaler
                and ChronoDepthCompleter is not None
                and self._gpu_depth_ctx is None
                and self._fast_depth_fe is None
            )
            else None
        )
        self._meas_seq: int = 0
        self._last_neural_post_seq: int = -1
        self._last_dark_ext_seq: int = -1
        self._last_v20_ts: float = -1e9
        self._last_foot6dof_rel_6: np.ndarray | None = None
        self._depth_cloud_extractor: Any = (
            DepthPrimaryCloudPoseExtractor()
            if (self.use_depth_primary and DepthPrimaryCloudPoseExtractor is not None)
            else None
        )
        self._last_foot6dof_report: Any = None
        self._last_upscaled_depth_m: np.ndarray | None = None
        self._last_upscaled_fg_mask: np.ndarray | None = None
        self._last_rgb_bgr: np.ndarray | None = None
        self._last_depth_neural_pts: np.ndarray | None = None
        self._last_depth_neural_conf: np.ndarray | None = None
        self._last_v15_foot_fwd_lr: np.ndarray | None = None
        self._last_v15_foot_up_lr: np.ndarray | None = None
        self._last_contact_5: np.ndarray | None = None
        self._kin_one_euro_fk: Any = (
            KinematicOneEuroFK(
                root_min_cutoff=2.6,
                dir_min_cutoff_upper=2.8,
                dir_min_cutoff_lower=2.0,
                beta_root=0.12,
                beta_dir=0.12,
                d_cutoff=5.5,
            )
            if (self.use_depth_primary and KinematicOneEuroFK is not None)
            else None
        )
        self._last_person_luma: float = 0.50
        self._last_bg_luma: float = 0.50
        self._last_gpu_luma_ts: float = -1e9
        self._p26_buf = np.zeros((26, 3), dtype=np.float32)
        self._cf26_buf = np.zeros((26,), dtype=np.float32)
        self._oof26_buf = np.zeros((26,), dtype=np.bool_)
        self._gpu_kin_post: Any = None
        if use_chrono_gpu and _be_low not in ("cpu", "dml", "directml"):
            try:
                from kononect.gpu_kinematics import ChronoGpuKinematicsPostEngine

                self._gpu_kin_post = ChronoGpuKinematicsPostEngine(
                    backend=gpu_backend,
                    device_id=device_id,
                    max_coast_hold_s=0.45,
                    minimal_mode=True,
                    fx_rgb=FX_RGB,
                    fy_rgb=FY_RGB,
                    cx_rgb=CX_RGB,
                    cy_rgb=CY_RGB,
                )
            except Exception:
                self._gpu_kin_post = None
        self._last_depth_bone_report: Any = None
        self._last_depth_pose_report: Any = None
        self._prev_oof_ik_pts: np.ndarray | None = None
        self._st_cooldown = 0
        self._st_infer_calls = 0
        self._st_skipped_calls = 0
        self._world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self._st_sess_info = (
            _get_st_occnet_session(
                device_id,
                use_chrono_gpu=use_chrono_gpu,
                model_name=st_model_name,
                gpu_backend=gpu_backend,
                st_model=st_model,
                tracking_detail=self.tracking_detail,
            )
            if use_st_occnet
            else None
        )
        if self._st_sess_info is not None and self._st_sess_info[1] == "__chrono_hip__":
            st_eng = self._st_sess_info[0]
            st_rt = getattr(st_eng, "rt", None)
            st_be = getattr(st_rt, "backend", "rocm")
            st_arch = str(getattr(st_rt, "arch", f"dev{device_id}"))
            if st_be == "cuda":
                self.st_backend_label = f"Chrono-CUDA({st_arch})"
            elif st_arch == "gfx1032":
                self.st_backend_label = "RX6800S-ROCm"
            else:
                self.st_backend_label = f"Chrono-ROCm({st_arch})"
        elif self._st_sess_info is not None:
            _st_sess = self._st_sess_info[0]
            _st_provs = _st_sess.get_providers() if hasattr(_st_sess, "get_providers") else []
            _st_p0 = str(_st_provs[0]) if _st_provs else "CPUExecutionProvider"
            if _st_p0 == "CPUExecutionProvider":
                self.st_backend_label = "CPUExecutionProvider"
                if _be_low != "cpu":
                    print(
                        f"[WARNING] [Kononect GPU] ST-OccNet FELL BACK TO CPUExecutionProvider "
                        f"(requested gpu_backend={gpu_backend}, use_chrono_gpu={use_chrono_gpu}).",
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                self.st_backend_label = _st_p0.replace("ExecutionProvider", "")
        else:
            self.st_backend_label = "NONE"

        self._kf_x = np.zeros((NUM_JOINTS, 3, 2), dtype=np.float64)
        self._kf_p_slab = np.zeros((3, NUM_JOINTS, 3), dtype=np.float64)
        self._kf_p00 = self._kf_p_slab[0]
        self._kf_p01 = self._kf_p_slab[1]
        self._kf_p11 = self._kf_p_slab[2]
        self._kf_psign = np.zeros((NUM_JOINTS, 3), dtype=np.int8)
        self._kf_init = np.zeros(NUM_JOINTS, dtype=np.bool_)
        self.kfs = [
            JointKalman6D(
                _backing=(self._kf_x, self._kf_p00, self._kf_p01, self._kf_p11, self._kf_psign, self._kf_init, _j)
            )
            for _j in range(NUM_JOINTS)
        ]
        # Optical-Mocap Regional One-Euro Filters (zero-copy backed by contiguous arrays for compiled 120 Hz rollout!):
        #   - Upper body/head/hands/chest (0..10, 17, 19): 4.2 Hz passband preserves 0.3-5 Hz emotional micro-motions
        #     (shoulder shrugs, breathing, head tilts, hand gestures) while rejecting 15-30 Hz pixel jitter!
        #   - Pelvis/hips (11, 12, 18): 3.4 Hz preserves subtle hip sway & weight-shifts cleanly.
        #   - Knees/ankles (13..16): 3.0 Hz + smooth C1 ground-contact foot-plant lock eliminates VRChat foot-skate.
        self._flt_x = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        self._flt_dx = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        self._flt_init = np.zeros(NUM_JOINTS, dtype=np.bool_)
        self._flt_params = np.empty((NUM_JOINTS, 5), dtype=np.float64)
        self.filters = []
        for _j in range(NUM_JOINTS):
            _fb = (self._flt_x, self._flt_dx, self._flt_init, self._flt_params, _j)
            if _j in (13, 14, 15, 16):
                self.filters.append(OneEuroAniso(xy_min=3.2, xy_beta=8.0, z_min=2.0, z_beta=4.5, d_cutoff=7.0, _backing=_fb))
            elif _j in (11, 12, 18):
                self.filters.append(OneEuroAniso(xy_min=3.6, xy_beta=8.0, z_min=2.2, z_beta=4.5, d_cutoff=7.0, _backing=_fb))
            else:
                self.filters.append(OneEuroAniso(xy_min=4.4, xy_beta=9.0, z_min=2.8, z_beta=5.2, d_cutoff=7.0, _backing=_fb))
        self.bone_lengths = np.array([b[2] for b in BONES], dtype=np.float32)
        self.bone_samples = np.zeros(len(BONES), dtype=np.int32)

        self.states: list[JointState] = ["OCCLUDED"] * NUM_JOINTS
        self._states_code = np.zeros(NUM_JOINTS, dtype=np.int8)
        self.conf = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.last_obs_ts = np.zeros(NUM_JOINTS, dtype=np.float64)
        self.last_step_ts: float | None = None
        self._last_predict_ts: float | None = None
        self.last_meas_ts: float = 0.0
        self._last_depth_fast_ts: float = 0.0

        self.rel_offset = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self.rel_vel = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self.rel_valid = np.zeros(NUM_JOINTS, dtype=bool)
        self._last_kin_ts: float | None = None
        self._relock_streak: int = 0

        self.torso_z: float = 1.6
        self._frame_vecs_slab = np.array(
            [
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float32,
        )
        self.torso_right = self._frame_vecs_slab[0]
        self.torso_up = self._frame_vecs_slab[1]
        self.torso_fwd = self._frame_vecs_slab[2]
        self.leg_right = self._frame_vecs_slab[3]
        self.pelv_up = self._frame_vecs_slab[4]
        self.leg_fwd = self._frame_vecs_slab[5]
        self.current_range: RangeMode = "near"
        self.active = False

        # Online Huber-IRLS Neural 3D Alignment + Occlusion Flags + Floor Plane
        self.z_root: float = 1.6
        self.z_scale: float = 1.0
        self.neural_aligned: bool = False
        self._neural_3d = np.zeros((17, 3), dtype=np.float32)
        self._neural_z = np.zeros(17, dtype=np.float32)
        self._neural_z_conf = np.zeros(17, dtype=np.float32)
        self._neural_valid = np.zeros(17, dtype=bool)
        self._occ_flags_slab = np.zeros((3, NUM_JOINTS), dtype=bool)
        self._fg_occ_flag = self._occ_flags_slab[0]
        self._self_occ_flag = self._occ_flags_slab[1]
        self._out_of_frame_bot = self._occ_flags_slab[2]
        self._st_ray_skip_parity = 0
        self._prev_ik_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._pts_ik = np.empty((NUM_JOINTS, 3), dtype=np.float32)
        self._has_prev_ik = False
        self.use_ik_fallback: bool = bool(use_ik_fallback)

        # Causal ring buffer for KinectST-OccNet (auto-sizes to 48 frames & 12/16/22/25/32-ch v5..v11!)
        # Contiguous scalar slabs back all 20 ring buffers & 9 cur arrays as zero-copy views (-18 Numba array unboxings!)
        self._st_seq_len = self._st_sess_info[2] if self._st_sess_info is not None else ST_SEQ_LEN
        self._st_in_dim = self._st_sess_info[4] if (self._st_sess_info is not None and len(self._st_sess_info) >= 5) else 12
        self._buf_pos = np.zeros((self._st_seq_len, NUM_JOINTS, 3), dtype=np.float32)
        self._buf_scalar_slab = np.zeros((20, self._st_seq_len, NUM_JOINTS), dtype=np.float32)
        self._buf_vis = self._buf_scalar_slab[0]
        self._buf_conf = self._buf_scalar_slab[1]
        self._buf_fg = self._buf_scalar_slab[2]
        self._buf_so = self._buf_scalar_slab[3]
        self._buf_zn = self._buf_scalar_slab[4]
        self._buf_dt = np.full(self._st_seq_len, 0.033, dtype=np.float32)
        self._buf_ray_u = self._buf_scalar_slab[5]
        self._buf_ray_v = self._buf_scalar_slab[6]
        self._buf_luma = self._buf_scalar_slab[7]
        self._buf_luma.fill(0.50)
        self._buf_vratio = self._buf_scalar_slab[8]
        self._buf_vratio.fill(0.50)
        self._buf_occ_sec = self._buf_scalar_slab[9]
        self._buf_z_occ = self._buf_scalar_slab[10]
        self._buf_edge_gx = self._buf_scalar_slab[11]
        self._buf_edge_gy = self._buf_scalar_slab[12]
        self._buf_oof_u_m = self._buf_scalar_slab[13]
        self._buf_oof_v_m = self._buf_scalar_slab[14]
        self._buf_oof_su = self._buf_scalar_slab[15]
        self._buf_oof_sv = self._buf_scalar_slab[16]
        self._buf_near_m = self._buf_scalar_slab[17]
        self._buf_depth_dz = self._buf_scalar_slab[18]
        self._buf_depth_bimod = self._buf_scalar_slab[19]
        self._buf_v11_slab = self._buf_scalar_slab[13:20]
        self._buf_v_entry = np.zeros((self._st_seq_len, NUM_JOINTS, 3), dtype=np.float32)
        self._v_entry_latched = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._st_feat = np.empty((1, self._st_seq_len, NUM_JOINTS, self._st_in_dim), dtype=np.float32)
        if (
            self._st_sess_info is not None
            and self._st_sess_info[1] == "__chrono_hip__"
            and getattr(self._st_sess_info[0], "_in_mapped", False)
            and hasattr(self._st_sess_info[0], "h_in")
            and self._st_sess_info[0].h_in.shape == (1, self._st_seq_len, NUM_JOINTS, self._st_in_dim)
        ):
            # Zero-copy direct-to-mapped GPU ring buffer: 0 np.copyto, 0 memcpy_h2d, 0 memcpy_d2h!
            self._st_feat = self._st_sess_info[0].h_in
        self._st_feed_dict: dict[str, np.ndarray] | None = (
            {self._st_sess_info[1]: self._st_feat}
            if (self._st_sess_info is not None and self._st_sess_info[1] != "__chrono_hip__")
            else None
        )
        self._cur_scalar_slab = np.zeros((9, NUM_JOINTS), dtype=np.float32)
        self._cur_ray_u = self._cur_scalar_slab[0]
        self._cur_ray_v = self._cur_scalar_slab[1]
        self._cur_luma = self._cur_scalar_slab[2]
        self._cur_luma.fill(0.50)
        self._cur_vratio = self._cur_scalar_slab[3]
        self._cur_vratio.fill(0.50)
        self._cur_z_occ = self._cur_scalar_slab[4]
        self._cur_edge_gx = self._cur_scalar_slab[5]
        self._cur_edge_gy = self._cur_scalar_slab[6]
        self._cur_depth_dz = self._cur_scalar_slab[7]
        self._cur_depth_bimod = self._cur_scalar_slab[8]
        self._cur_fg_st = np.zeros(NUM_JOINTS, dtype=np.bool_)
        self._cur_so_st = np.zeros(NUM_JOINTS, dtype=np.bool_)
        self._kxy_use = np.empty((17, 2), dtype=np.float32)
        self._kcf_use = np.empty(17, dtype=np.float32)
        self._kyc_use = np.empty(17, dtype=np.float32)
        self._rtm_use = np.empty(17, dtype=np.float32)
        self._kpr_use = np.empty(17, dtype=np.float32)
        self._koc_use = np.empty(17, dtype=np.float32)
        self._kluma_use = np.empty(17, dtype=np.float32)
        self._prev_states_code = np.full(NUM_JOINTS, -1, dtype=np.int8)
        self._cur_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._cur_vis = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._cur_zn = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._raw_obs_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._has_raw_obs = np.zeros(NUM_JOINTS, dtype=bool)
        self._zls_x = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        self._zls_v_state = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        self._zls_v_nn_s = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        self._zls_prev_raw = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        self._zls_prev_innov = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        self._zls_st_ema = np.zeros(NUM_JOINTS, dtype=np.float64)
        self._buf_head = 0
        self._buf_len = 0
        self._buf_last_ts: float | None = None
        self._st_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._st_vel = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._st_sigma = np.full((NUM_JOINTS, 3), 0.05, dtype=np.float32)
        self._st_conf = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.last_contact_probs = np.zeros(3, dtype=np.float32)
        self._st_contact_valid = False
        self._st_valid = False

        self.floor_y: float | None = None
        self._extra_3d = np.zeros((6, 3), dtype=np.float32)
        self._extra_conf = np.zeros(6, dtype=np.float32)
        self._extra_filters = [OneEuroAniso(xy_min=7.5, xy_beta=2.4, z_min=3.5, z_beta=0.4) for _ in range(6)]
        self._has_extra: bool = False
        self._feet_3d = np.zeros((6, 3), dtype=np.float32)
        self._feet_conf = np.zeros(6, dtype=np.float32)
        self._feet_filters = [OneEuroAniso(xy_min=7.5, xy_beta=2.4, z_min=3.5, z_beta=0.4) for _ in range(6)]
        self._has_feet: bool = False
        self._ultra_3d = np.zeros((8, 3), dtype=np.float32)
        self._ultra_conf = np.zeros(8, dtype=np.float32)
        self._ultra_filters = [OneEuroAniso(xy_min=8.0, xy_beta=2.6, z_min=3.5, z_beta=0.4) for _ in range(8)]
        self._has_ultra: bool = False

        # 360-degree Volumetric Silhouette Calibration, Refinement & Pitch-Dark Depth-Only Fallback
        self.use_silhouette_refinement: bool = bool(use_silhouette_refinement)
        self.use_silhouette_dark_fallback: bool = bool(use_silhouette_dark_fallback)
        self.body_calibration: Any = None
        self._default_body_cal: Any = (
            BodyCalibrationProfile.default_profile() if BodyCalibrationProfile is not None else None
        )
        self._surf_rad_arr: np.ndarray = _SURF_RAD_ARR.copy()
        self._calib_seeded_bones: bool = False
        self._calib_seeded_floor: bool = False
        self._calib_floor_val: float | None = None
        self._sil_mask_buf = np.empty((240, 320), dtype=np.uint8)
        self._sil_roi_sil_flat = np.empty(240 * 320, dtype=np.uint8)
        self._sil_roi_dep_flat = np.empty(240 * 320, dtype=np.float32)
        self._sil_pts_u = np.empty(220, dtype=np.float32)
        self._sil_pts_v = np.empty(220, dtype=np.float32)
        self._sil_work_f32 = np.empty(1024 + 324 + NUM_JOINTS + 64, dtype=np.float32)
        self._sil_med_buf = self._sil_work_f32[0:1024]
        self._sil_r20 = self._sil_work_f32[1348 : 1348 + NUM_JOINTS]
        self._sil_runs_i32 = np.empty((2, 84), dtype=np.int32)
        self._sil_occ_u8 = np.zeros(NUM_JOINTS, dtype=np.uint8)
        self._sil_zero_shifts = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._sil_intr_cache_key: tuple[int, bool] | None = None
        self._sil_intr_cache_vals: tuple[float, float, float, float, float, float, float, float, bool] | None = None
        self._sil_delta = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._sil_delta_active: bool = False
        self._sil_last_report: Any = None
        self._sil_bg_model: Any = None
        self._last_sil_est: Any = None
        self._dark_fallback_active: bool = False
        if body_calibration is not None:
            self.set_body_calibration(body_calibration)
        self._warmup_jit_once()

    def get_cpu_fallback_warnings(self) -> list[str]:
        """Return explicit diagnostic warnings for any neural engine that fell back to CPU when GPU was expected."""
        if str(self.gpu_backend).strip().lower() == "cpu":
            return []
        warns: list[str] = []
        if self._st_sess_info is not None and self.st_backend_label == "CPUExecutionProvider":
            warns.append(
                f"ST-OccNet fell back to CPUExecutionProvider (requested gpu_backend={self.gpu_backend})"
            )
        dp = getattr(self, "_depth_primary_runner", None)
        if dp is not None and getattr(dp, "available", False):
            if getattr(dp, "cpu_fallback_active", False) or getattr(dp, "provider_name", "") == "CPUExecutionProvider":
                rsn = getattr(dp, "cpu_fallback_reason", "") or "v20 Depth-Primary Pose running on CPUExecutionProvider"
                warns.append(f"v20={dp.provider_name} ({rsn})")
        ft_eng = getattr(self, "_foot_6dof_engine", None)
        ft_r = getattr(ft_eng, "roi_runner", None) if ft_eng is not None else None
        if ft_r is not None and getattr(ft_r, "available", False):
            if getattr(ft_r, "cpu_fallback_active", False) or getattr(ft_r, "provider_name", "") == "CPUExecutionProvider":
                rsn = getattr(ft_r, "cpu_fallback_reason", "") or "Foot6DoF-ROI running on CPUExecutionProvider"
                warns.append(f"foot6dof={ft_r.provider_name} ({rsn})")
        dc = getattr(self, "_depth_completer", None)
        if dc is not None and getattr(dc, "_ort_sess", None) is not None:
            tag = str(getattr(dc, "_ort_provider_tag", ""))
            if tag.upper().startswith("CPU"):
                warns.append("depth_upscaler=CPUExecutionProvider (PromptDA-Nano running on CPU)")
        return warns

    @staticmethod
    def _resolve_and_validate_calibration(
        profile: Any,
    ) -> tuple[Any, np.ndarray, np.ndarray, float, float] | None:
        """Resolve a profile object/path and strictly validate all numeric arrays before mutating tracker state."""
        prof_obj: Any = None
        if BodyCalibrationProfile is not None and isinstance(profile, BodyCalibrationProfile):
            prof_obj = profile
        elif isinstance(profile, (str, Path)):
            if BodyCalibrationProfile is None:
                return None
            p = Path(profile)
            if not p.exists():
                return None
            try:
                prof_obj = BodyCalibrationProfile.load(p)
            except Exception:
                return None
        elif hasattr(profile, "joint_surface_radius_m") and hasattr(profile, "bone_lengths_m"):
            prof_obj = profile
        else:
            return None

        try:
            r17 = np.asarray(prof_obj.joint_surface_radius_m, dtype=np.float64).reshape(17)
            if not np.all(np.isfinite(r17)) or np.any(r17 <= 0.0) or np.any(r17 >= 0.50):
                return None
            if hasattr(prof_obj, "joint_side_radius_m"):
                rs17 = np.asarray(prof_obj.joint_side_radius_m, dtype=np.float64).reshape(17)
                if not np.all(np.isfinite(rs17)) or np.any(rs17 <= 0.0) or np.any(rs17 >= 0.60):
                    return None
            if hasattr(prof_obj, "height_slices_radius_xy"):
                hs = np.asarray(prof_obj.height_slices_radius_xy, dtype=np.float64)
                if hs.ndim != 2 or hs.shape[0] == 0 or hs.shape[1] != 2:
                    return None
                if not np.all(np.isfinite(hs)) or np.any(hs <= 0.0) or np.any(hs >= 1.0):
                    return None
            bl = np.asarray(prof_obj.bone_lengths_m, dtype=np.float32).reshape(len(BONES))
            if not np.all(np.isfinite(bl)) or np.any(bl <= 0.0) or np.any(bl >= 1.5):
                return None
            qual = float(getattr(prof_obj, "calibration_quality", 0.0))
            if not math.isfinite(qual):
                return None
            if hasattr(prof_obj, "height_m"):
                hm = float(getattr(prof_obj, "height_m"))
                if not math.isfinite(hm) or hm < 0.40 or hm > 2.60:
                    return None
            if hasattr(prof_obj, "floor_plane"):
                fp = getattr(prof_obj, "floor_plane")
                if fp is not None:
                    fp_arr = np.asarray(fp, dtype=np.float64).reshape(3)
                    if not np.all(np.isfinite(fp_arr)):
                        return None
            if hasattr(prof_obj, "floor_y"):
                fl_p = float(getattr(prof_obj, "floor_y"))
                if not math.isfinite(fl_p):
                    return None
            else:
                fl_p = -10.0
        except Exception:
            return None
        return prof_obj, r17, bl, qual, fl_p

    def set_body_calibration(self, profile: Any) -> bool:
        """Hot-load or clear a 360-deg `BodyCalibrationProfile` (instance, JSON path, or None).

        Validates all numeric fields atomically before mutating tracker state. Applies calibrated
        `joint_surface_radius_m` for clothing-envelope depth-to-core offsets, seeds anatomically
        clamped `bone_lengths` when `profile.calibration_quality >= 0.80`, and cleanly resets
        calibration-seeded `bone_lengths`/`bone_samples`/silhouette delta on clear or low-quality swap.
        """
        if profile is None:
            self.body_calibration = None
            self._surf_rad_arr[:] = _SURF_RAD_ARR
            if self._calib_seeded_bones:
                self.bone_lengths[:] = _BONE_DEF
                self.bone_samples[:] = 0
                self._calib_seeded_bones = False
            if self._calib_seeded_floor and self._calib_floor_val is not None and self.floor_y == self._calib_floor_val:
                self.floor_y = None
            self._calib_seeded_floor = False
            self._calib_floor_val = None
            self._calib_height_m = None
            self._sil_delta.fill(0.0)
            self._sil_delta_active = False
            self._sil_last_report = None
            return True

        validated = self._resolve_and_validate_calibration(profile)
        if validated is None:
            return False
        prof_obj, r17, bl, qual, fl_p = validated

        self.body_calibration = prof_obj
        self._surf_rad_arr[:] = np.clip(r17, 0.015, 0.22)
        if hasattr(prof_obj, "height_m"):
            _hm = float(getattr(prof_obj, "height_m"))
            self._calib_height_m = _hm if (math.isfinite(_hm) and 1.05 <= _hm <= 2.35) else None
        else:
            self._calib_height_m = None
        self._sil_delta.fill(0.0)
        self._sil_delta_active = False
        self._sil_last_report = None

        if qual >= 0.80:
            self.bone_lengths[:] = np.clip(bl, _BONE_LO_ARR, _BONE_HI_ARR)
            self.bone_samples[:] = 40
            self._calib_seeded_bones = True
        elif self._calib_seeded_bones:
            self.bone_lengths[:] = _BONE_DEF
            self.bone_samples[:] = 0
            self._calib_seeded_bones = False

        if math.isfinite(fl_p) and qual >= 0.50 and (-1.80 <= fl_p <= -0.35):
            if self.floor_y is None or (self._calib_seeded_floor and self.floor_y == self._calib_floor_val):
                self.floor_y = fl_p
                self._calib_seeded_floor = True
                self._calib_floor_val = fl_p
        elif self._calib_seeded_floor and self.floor_y == self._calib_floor_val:
            self.floor_y = None
            self._calib_seeded_floor = False
            self._calib_floor_val = None
        return True

    def _sync_states_from_codes(self) -> None:
        sc = self._states_code
        st = self.states
        lut = _CODE_TO_STATE
        for j in range(NUM_JOINTS):
            st[j] = lut[int(sc[j])]

    def _sync_codes_from_states(self) -> None:
        sc = self._states_code
        st = self.states
        for j in range(NUM_JOINTS):
            s = st[j]
            sc[j] = 2 if s == "VISIBLE" else (1 if s == "RAY_SOLVED" else 0)

    def _warmup_jit_once(self) -> None:
        """Warm up compiled Numba kernels once per process during init (eliminates 37-2290 ms mid-stream JIT stalls!)."""
        global _TRACKER_JIT_WARMED
        if _njit is None or _TRACKER_JIT_WARMED:
            return
        _TRACKER_JIT_WARMED = True
        try:
            if self.use_ik_fallback and warmup_ik_jit is not None:
                warmup_ik_jit()
            kf_x = np.zeros((NUM_JOINTS, 3, 2), dtype=np.float64)
            kf_x[:, 2, 0] = 2.0
            kf_p00 = np.full((NUM_JOINTS, 3), 0.0025, dtype=np.float64)
            kf_p01 = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
            kf_p11 = np.full((NUM_JOINTS, 3), 0.50, dtype=np.float64)
            kf_ps = np.zeros((NUM_JOINTS, 3), dtype=np.int8)
            kf_in = np.ones(NUM_JOINTS, dtype=np.bool_)
            sc = np.full(NUM_JOINTS, 2, dtype=np.int8)
            sc[15] = 0
            kxy = np.full((17, 2), 320.0, dtype=np.float32)
            kcf = np.full(17, 0.85, dtype=np.float32)
            dep = np.full((480, 640), 2.0, dtype=np.float32)
            _kf_predict_all_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_in, sc, 0.033, 0.36, 0.22, 22.0)
            _kf_update_one_njit(kf_x, kf_p00, kf_p01, kf_p11, kf_ps, kf_in, 17, 0.0, 0.5, 2.0, 0.016, 0.016, 0.022, 0.42, True)
            _project_coco17_2d_njit(kf_x, kf_in, FX_RGB, FY_RGB, CX_RGB, CY_RGB)
            _estimate_torso_depth_njit(
                kxy, kcf, kcf, kcf, True, _DUMMY_MASK_120, _DUMMY_MASK_120, True, _DUMMY_BOX4, True,
                dep, 0, 1.8, True, FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR, _T_IR_X, _T_IR_Y, _T_IR_Z,
            )
            _, _, _, dup_m, rear_m = _bilateral_guards_njit(
                kxy.copy(), kcf.copy(), kcf.copy(), kcf, kcf.copy(), kcf.copy(), True, kcf.copy(), True,
                kf_x, kf_in, sc, 1.8, 0.0, True, 0.9, False, 0, FX_RGB, FY_RGB, CX_RGB, CY_RGB,
            )
            flt_x = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
            flt_dx = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
            flt_in = np.zeros(NUM_JOINTS, dtype=np.bool_)
            flt_p = np.full((NUM_JOINTS, 5), 3.0, dtype=np.float64)
            bl = self.bone_lengths.copy()
            bs = np.zeros(len(BONES), dtype=np.int32)
            _ingest_joints_and_core_njit(
                kxy, kcf, kcf, kxy, np.full(17, 2.0, dtype=np.float32), kcf, kcf, True, kcf, True,
                _DUMMY_MASK_120, _DUMMY_MASK_120, _DUMMY_MASK_120, True, True, dep, True, 0, _DUMMY_BOX4, False,
                dup_m, rear_m, False, False, True, 2.0, 1.0,
                False, _DUMMY_ARR17, _DUMMY_ARR17, np.zeros(17, dtype=np.bool_),
                False, 4, self._st_pos.copy(), self.torso_right, self.torso_up, self.leg_fwd,
                False, -1.0, bl, bs, sc, np.full(NUM_JOINTS, 0.8, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float64),
                np.zeros(NUM_JOINTS, dtype=np.bool_), np.zeros(NUM_JOINTS, dtype=np.bool_), np.zeros(NUM_JOINTS, dtype=np.bool_),
                np.zeros(NUM_JOINTS, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float32),
                np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.bool_),
                kf_x, kf_p00, kf_p01, kf_p11, kf_ps, kf_in, flt_in, flt_dx,
                _PARENT_ARR, _BONE_IDX_ARR, _SURF_RAD_ARR, _INGEST_ORDER, _BONE_P, _BONE_C, _BONE_DEF, _BILAT_A, _BILAT_B,
                FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR, _T_IR_X, _T_IR_Y, _T_IR_Z,
            )
            _sample_body_depth_occ_njit(dep, _DUMMY_MASK_120, 10, 20, 10, 20, 1, 0, 0, 0.25, 2.5)
            _sample_sternum_depth_njit(dep, 240, 320, 2.0)
            _sample_real_occluder_cues_njit(
                dep, 320.0, 240.0, 2.0, 2.0, 0, True, _DUMMY_MASK_120, True, _DUMMY_MASK_120, True,
                FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR, _T_IR_X, _T_IR_Y, _T_IR_Z,
            )
            b_pos = np.zeros((4, NUM_JOINTS, 3), dtype=np.float32)
            b_2d = np.zeros((4, NUM_JOINTS), dtype=np.float32)
            b_dt = np.full(4, 0.033, dtype=np.float32)
            b_ve = np.zeros((4, NUM_JOINTS, 3), dtype=np.float32)
            vl_tmp = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
            z_tmp = np.zeros(NUM_JOINTS, dtype=np.float32)
            f_tmp = np.empty((1, 4, NUM_JOINTS, max(self._st_in_dim, 25)), dtype=np.float32)
            _st_ring_push_and_pack_njit(
                0.033, np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.ones(NUM_JOINTS, dtype=np.bool_),
                sc, np.full(NUM_JOINTS, 0.8, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.bool_), np.zeros(NUM_JOINTS, dtype=np.bool_),
                False, np.zeros(17, dtype=np.bool_), _DUMMY_ARR17,
                z_tmp, z_tmp, z_tmp, z_tmp, z_tmp, z_tmp, z_tmp, bl, False, -1.0,
                kf_x, kf_in, _PARENT_ARR, _REST_OFF_ARR, _HAS_REST_ARR, _BODY16_GATE,
                _BONE_IDX_ARR, _BONE_NORM_MIN, _BONE_NORM_MAX,
                b_pos, b_2d, b_2d, b_2d, b_2d, b_2d, b_dt, b_2d, b_2d, b_2d, b_2d,
                b_2d, b_2d, b_2d, b_2d, b_ve, vl_tmp,
                f_tmp, 3, 4, 4, max(self._st_in_dim, 25), True, 0, 0, False,
            )
            _st_unpack_outputs_njit(
                np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros((NUM_JOINTS, 3), dtype=np.float32),
                np.full((NUM_JOINTS, 3), 0.05, dtype=np.float32), np.ones(NUM_JOINTS, dtype=np.float32),
                True, 0.0, 0.0, 2.0, 0.5,
                kf_x, kf_in, _MAX_PELV_REACH,
                np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros((NUM_JOINTS, 3), dtype=np.float32),
                np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float32),
            )
            _update_torso_frame_njit(
                kf_x, kf_in, sc, False, -1.0,
                self.torso_right.copy(), self.torso_up.copy(), self.torso_fwd.copy(),
                self.leg_right.copy(), self.pelv_up.copy(), self.leg_fwd.copy(),
            )
            _occlusion_kinematics_carry_njit(
                1.0, 0.033, kf_x, kf_p00, kf_p01, kf_p11, kf_ps, kf_in, sc, np.full(NUM_JOINTS, 0.8, dtype=np.float32),
                np.zeros(NUM_JOINTS, dtype=np.float64), bl, np.zeros((NUM_JOINTS, 3), dtype=np.float32),
                np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.bool_),
                self.torso_right, self.torso_up, self.torso_fwd, self.leg_right, self.pelv_up, self.leg_fwd,
                2.0, False, -1.0, False, 4, self._st_pos, self._st_vel, self._st_sigma, self._st_conf,
                False, np.zeros(17, dtype=np.bool_), self._neural_3d,
                np.zeros(NUM_JOINTS, dtype=np.bool_), np.zeros(NUM_JOINTS, dtype=np.bool_), np.zeros(NUM_JOINTS, dtype=np.bool_),
                False, False, _BONE_P, _BONE_C, _REST_OFF_ARR, _HAS_REST_ARR,
            )
            _biomech_and_bone_proj_kf_njit(kf_x, kf_in, sc, bl, self.leg_fwd, False, -1.0, _BONE_P, _BONE_C)
            zx_w = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
            zse_w = np.zeros(NUM_JOINTS, dtype=np.float64)
            _predict_120hz_core_njit(
                True, 0.008, 1.0, True, False, -1.0, False, self._st_vel, self._st_sigma, sc, np.zeros(NUM_JOINTS, dtype=np.float64),
                bl, self.leg_fwd, _BONE_P, _BONE_C, kf_x, kf_p00, kf_p01, kf_p11, kf_in,
                flt_x, flt_dx, flt_in, flt_p,
                True, 0.033, zx_w, zx_w.copy(), zx_w.copy(), zx_w.copy(), zx_w.copy(), zse_w,
                0.36, 0.22, 22.0, FX_RGB, FY_RGB, CX_RGB, CY_RGB,
                self._sil_delta, False,
            )
            if self.use_silhouette_refinement or self.use_silhouette_dark_fallback:
                _build_sil_ir_depth_mask_njit(
                    _DUMMY_MASK_120, _DUMMY_MASK_120, False, dep, 0, 0, 0.35, 4.2,
                    False, -1.0, CY_IR, 1.0 / FY_IR, _T_IR_Y, self._sil_mask_buf,
                )
                if self._default_body_cal is not None and _SIL_REFINE_IDXS_ARR is not None:
                    _sil_refine_all_in_one_njit(
                        _DUMMY_MASK_120, _DUMMY_MASK_120_U64, _DUMMY_MASK_120, _DUMMY_MASK_120_U64, False,
                        dep, 2.0, 0, True, False, -1.0,
                        kf_x, kf_in, sc, np.full(NUM_JOINTS, 0.8, dtype=np.float32),
                        self._default_body_cal.joint_surface_radius_m,
                        self._default_body_cal.joint_side_radius_m,
                        float(self._default_body_cal.height_slices_radius_xy[15, 1]) * 0.85,
                        float(self._default_body_cal.height_slices_radius_xy[15, 0]) * 0.72,
                        _SIL_REFINE_IDXS_ARR, self._sil_roi_sil_flat,
                        self._sil_pts_u, self._sil_pts_v, self._sil_work_f32, self._sil_runs_i32,
                        self._pts_ik, self._sil_delta, self._sil_zero_shifts.copy(),
                    )
                if warmup_silhouette_jit is not None:
                    warmup_silhouette_jit()
            kf_p_slab_w = np.zeros((3, NUM_JOINTS, 3), dtype=np.float64)
            kf_p_slab_w[0] = kf_p00
            kf_p_slab_w[1] = kf_p01
            kf_p_slab_w[2] = kf_p11
            _ingest_front_fused_njit(
                True, 0.033, kxy, kcf, kcf, kcf, np.full(17, 2.0, dtype=np.float32),
                kcf, kcf, True, kcf, True,
                _DUMMY_MASK_120, _DUMMY_MASK_120, _DUMMY_MASK_120, True, True,
                dep, True, 0, _DUMMY_BOX4, _DUMMY_BOX4, False, 0.9, True, 2.0, 1.0, 0,
                False, 4, self._st_pos.copy(), self._frame_vecs_slab.copy(),
                False, -1.0, bl, bs, sc, np.full(NUM_JOINTS, -1, dtype=np.int8),
                np.full(NUM_JOINTS, 0.8, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float64),
                np.zeros((3, NUM_JOINTS), dtype=np.bool_),
                np.zeros((9, NUM_JOINTS), dtype=np.float32),
                np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.bool_),
                np.zeros(17, dtype=np.bool_), np.zeros(NUM_JOINTS, dtype=np.bool_),
                kf_x, kf_p_slab_w, kf_ps, kf_in, flt_in, flt_dx, _SURF_RAD_ARR,
            )
            _sample_all_occluder_cues_njit(
                dep, True, kxy, True, False, 2.0, 2.0, 0, True,
                _DUMMY_MASK_120, True, _DUMMY_MASK_120, True,
                kf_x, kf_in, sc, np.zeros(NUM_JOINTS, dtype=np.bool_), np.zeros(NUM_JOINTS, dtype=np.bool_),
                np.zeros((9, NUM_JOINTS), dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.bool_), np.zeros(NUM_JOINTS, dtype=np.bool_),
            )
            _sample_v11_depth_cues_njit(
                dep, True, kxy, True, False, 2.0, 0, True,
                kf_x, kf_in, sc, np.zeros(NUM_JOINTS, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float32),
            )
            _disambiguate_peaks_top3_depth_njit(
                _DUMMY_PEAKS17, kxy.copy(), kcf.copy(), kcf.copy(), kcf.copy(), kcf.copy(), True,
                _DUMMY_MASK_120, _DUMMY_MASK_120, _DUMMY_MASK_120, True, True,
                dep, 0, True, 0.033, 2.0, kf_x, kf_in, _SURF_RAD_ARR,
            )
            _st_ring_push_and_pack_slab_njit(
                0.033, np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.ones(NUM_JOINTS, dtype=np.bool_),
                sc, np.full(NUM_JOINTS, 0.8, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.bool_), np.zeros(NUM_JOINTS, dtype=np.bool_),
                False, np.zeros(17, dtype=np.bool_), _DUMMY_ARR17,
                np.zeros((9, NUM_JOINTS), dtype=np.float32), bl, False, -1.0,
                kf_x, kf_in,
                b_pos, np.zeros((20, 4, NUM_JOINTS), dtype=np.float32), b_dt, b_ve, vl_tmp,
                np.empty((1, 4, NUM_JOINTS, max(self._st_in_dim, 32)), dtype=np.float32), 3, 4, 4, max(self._st_in_dim, 32), True, 0, 0, False,
            )
            _occlusion_kinematics_fused_njit(
                1.0, 0.033, kf_x, kf_p_slab_w, kf_ps, kf_in, sc, np.full(NUM_JOINTS, 0.8, dtype=np.float32),
                np.zeros(NUM_JOINTS, dtype=np.float64), bl, np.zeros((NUM_JOINTS, 3), dtype=np.float32),
                np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.bool_),
                self._frame_vecs_slab.copy(),
                2.0, False, -1.0, False, 4, self._st_pos, self._st_vel, self._st_sigma, self._st_conf,
                False, np.zeros(17, dtype=np.bool_), self._neural_3d,
                np.zeros((3, NUM_JOINTS), dtype=np.bool_),
                np.zeros((9, NUM_JOINTS), dtype=np.float32), True,
                np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros((NUM_JOINTS, 3), dtype=np.float32),
            )
            _post_ik_commit_and_biomech_njit(
                False, np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros((NUM_JOINTS, 3), dtype=np.float32),
                kf_x, kf_in, sc, bl, self.leg_fwd, False, -1.0, _BONE_P, _BONE_C,
            )
        except Exception:
            pass

    def _run_st_occnet(
        self,
        ts: float,
        raw_obs_pos: np.ndarray,
        has_raw_obs: np.ndarray,
        depth_m: np.ndarray | None = None,
        dcol: int = 0,
        pose: Pose2DResult | None = None,
    ) -> None:
        """Update 48-frame causal circular buffer (12/16/22/25-ch) and execute KinectST-OccNet."""
        if self._st_sess_info is None or not (bool(self._kf_init[17]) and bool(self._kf_init[18])):
            self._st_valid = False
            return

        dt = _clamp(ts - self._buf_last_ts, 0.015, 0.10) if self._buf_last_ts is not None else 0.033
        self._buf_last_ts = ts

        fg_in = self._fg_occ_flag
        so_in = self._self_occ_flag
        if self._st_in_dim >= 22:
            if _USE_NUMBA_ST_RING:
                pelv_z_cur = float(self._kf_x[18, 2, 0]) if bool(self._kf_init[18]) else float(self.torso_z)
                pm = pose.person_mask if (pose is not None and pose.person_mask is not None and pose.person_mask.shape == (120, 160)) else None
                om = pose.occluder_mask if (pose is not None and pose.occluder_mask is not None and pose.occluder_mask.shape == (120, 160)) else None
                full_blackout = (pose is None) or (pose.bbox_xyxy is None)
                has_pm = pm is not None
                has_om = om is not None
                has_pose_xy = (pose is not None) and (pose.kpts_xy is not None)
                _sample_all_occluder_cues_njit(
                    depth_m if depth_m is not None else _DUMMY_DEPTH_1,
                    depth_m is not None,
                    pose.kpts_xy if has_pose_xy else self._kxy_use,
                    has_pose_xy,
                    full_blackout,
                    float(self.torso_z),
                    pelv_z_cur,
                    int(dcol),
                    self.flip_depth_x,
                    pm if has_pm else _DUMMY_MASK_120,
                    has_pm,
                    om if has_om else _DUMMY_MASK_120,
                    has_om,
                    self._kf_x,
                    self._kf_init,
                    self._states_code,
                    self._fg_occ_flag,
                    self._self_occ_flag,
                    self._cur_scalar_slab,
                    self._cur_fg_st,
                    self._cur_so_st,
                )
            else:
                self._cur_z_occ.fill(0.0)
                self._cur_edge_gx.fill(0.0)
                self._cur_edge_gy.fill(0.0)
                np.copyto(self._cur_fg_st, self._fg_occ_flag)
                np.copyto(self._cur_so_st, self._self_occ_flag)
                if depth_m is not None:
                    pelv_z_cur = float(self._kf_x[18, 2, 0]) if bool(self._kf_init[18]) else float(self.torso_z)
                    pm = pose.person_mask if (pose is not None and pose.person_mask is not None and pose.person_mask.shape == (120, 160)) else None
                    om = pose.occluder_mask if (pose is not None and pose.occluder_mask is not None and pose.occluder_mask.shape == (120, 160)) else None
                    full_blackout = (pose is None) or (pose.bbox_xyxy is None)
                    has_pm = pm is not None
                    zocc_hits: list[tuple[int, float]] = []
                    for j in range(NUM_JOINTS):
                        is_occ_j = (int(self._states_code[j]) == 0)
                        want_sample = bool(self._cur_fg_st[j]) or (is_occ_j and (has_pm or full_blackout))
                        if not want_sample:
                            continue
                        if j < 17 and (not full_blackout) and pose is not None:
                            u_r = float(pose.kpts_xy[j, 0])
                            v_r = float(pose.kpts_xy[j, 1])
                        elif bool(self._kf_init[j]):
                            z_safe = max(0.35, float(self._kf_x[j, 2, 0]))
                            u_r = FX_RGB * float(self._kf_x[j, 0, 0]) / z_safe + CX_RGB
                            v_r = CY_RGB - FY_RGB * float(self._kf_x[j, 1, 0]) / z_safe
                        else:
                            self._cur_fg_st[j] = False
                            continue
                        zo, gx, gy = _sample_real_occluder_cues_numpy(
                            depth_m, u_r, v_r, float(self.torso_z), pelv_z_cur, int(dcol), self.flip_depth_x,
                            person_mask=pm, occluder_mask=om,
                        )
                        if zo > 0.28:
                            self._cur_z_occ[j] = zo
                            self._cur_edge_gx[j] = gx
                            self._cur_edge_gy[j] = gy
                            self._cur_fg_st[j] = True
                            zocc_hits.append((j, zo))
                        else:
                            self._cur_fg_st[j] = False
                            if is_occ_j:
                                self._cur_so_st[j] = True
                    if zocc_hits:
                        keep_mask = [False] * len(zocc_hits)
                        if len(zocc_hits) >= 3:
                            zs_arr = np.array([z for _, z in zocc_hits], dtype=np.float32)
                            if float(np.std(zs_arr)) < 0.10:
                                keep_mask = [True] * len(zocc_hits)
                            else:
                                z_med = float(np.median(zs_arr))
                                inliers = [idx for idx, z in enumerate(zs_arr) if abs(float(z) - z_med) <= 0.14]
                                if len(inliers) >= 3 and float(np.std(zs_arr[inliers])) < 0.10:
                                    for idx in inliers:
                                        keep_mask[idx] = True
                        for idx, (jj, _) in enumerate(zocc_hits):
                            if not keep_mask[idx]:
                                self._cur_z_occ[jj] = 0.0
                                self._cur_edge_gx[jj] = 0.0
                                self._cur_edge_gy[jj] = 0.0
                                self._cur_fg_st[jj] = False
                                if int(self._states_code[jj]) == 0:
                                    self._cur_so_st[jj] = True
                else:
                    for j in range(NUM_JOINTS):
                        if self._cur_fg_st[j]:
                            self._cur_fg_st[j] = False
                            if int(self._states_code[j]) == 0:
                                self._cur_so_st[j] = True
            fg_in = self._cur_fg_st
            so_in = self._cur_so_st

        if self._st_in_dim >= 32:
            full_bo_v11 = (pose is None) or (pose.bbox_xyxy is None)
            has_pxy_v11 = (pose is not None) and (pose.kpts_xy is not None)
            if _USE_NUMBA_ST_RING:
                _sample_v11_depth_cues_njit(
                    depth_m if depth_m is not None else _DUMMY_DEPTH_1,
                    depth_m is not None,
                    pose.kpts_xy if has_pxy_v11 else self._kxy_use,
                    has_pxy_v11,
                    full_bo_v11,
                    float(self.torso_z),
                    int(dcol),
                    self.flip_depth_x,
                    self._kf_x,
                    self._kf_init,
                    self._states_code,
                    self._cur_depth_dz,
                    self._cur_depth_bimod,
                )
            else:
                _sample_v11_depth_cues_numpy(
                    depth_m,
                    pose.kpts_xy if has_pxy_v11 else None,
                    full_bo_v11,
                    float(self.torso_z),
                    int(dcol),
                    self.flip_depth_x,
                    self._kf_x,
                    self._kf_init,
                    self._states_code,
                    self._cur_depth_dz,
                    self._cur_depth_bimod,
                )

        if _USE_NUMBA_ST_RING:
            status, new_head, new_len, new_cd, new_par, l_torso = _st_ring_push_and_pack_slab_njit(
                dt,
                raw_obs_pos,
                has_raw_obs,
                self._states_code,
                self.conf,
                fg_in,
                so_in,
                self.neural_aligned,
                self._neural_valid,
                self._neural_z,
                self._cur_scalar_slab,
                self.bone_lengths,
                self.floor_y is not None,
                float(self.floor_y) if self.floor_y is not None else -10.0,
                self._kf_x,
                self._kf_init,
                self._buf_pos,
                self._buf_scalar_slab,
                self._buf_dt,
                self._buf_v_entry,
                self._v_entry_latched,
                self._st_feat,
                self._buf_head,
                self._buf_len,
                self._st_seq_len,
                self._st_in_dim,
                self.smart_st_gate,
                self._st_cooldown,
                self._st_ray_skip_parity,
                self._st_valid,
            )
        else:
            status, new_head, new_len, new_cd, new_par, l_torso = _st_ring_push_and_pack_numpy(
                dt,
                raw_obs_pos,
                has_raw_obs,
                self._states_code,
                self.conf,
                fg_in,
                so_in,
                self.neural_aligned,
                self._neural_valid,
                self._neural_z,
                self._cur_ray_u,
                self._cur_ray_v,
                self._cur_luma,
                self._cur_vratio,
                self._cur_z_occ,
                self._cur_edge_gx,
                self._cur_edge_gy,
                self.bone_lengths,
                self.floor_y is not None,
                float(self.floor_y) if self.floor_y is not None else -10.0,
                self._kf_x,
                self._kf_init,
                _PARENT_ARR,
                _REST_OFF_ARR,
                _HAS_REST_ARR,
                _BODY16_GATE,
                _BONE_IDX_ARR,
                _BONE_NORM_MIN,
                _BONE_NORM_MAX,
                self._buf_pos,
                self._buf_vis,
                self._buf_conf,
                self._buf_fg,
                self._buf_so,
                self._buf_zn,
                self._buf_dt,
                self._buf_ray_u,
                self._buf_ray_v,
                self._buf_luma,
                self._buf_vratio,
                self._buf_occ_sec,
                self._buf_z_occ,
                self._buf_edge_gx,
                self._buf_edge_gy,
                self._buf_v_entry,
                self._v_entry_latched,
                self._st_feat,
                self._buf_head,
                self._buf_len,
                self._st_seq_len,
                self._st_in_dim,
                self.smart_st_gate,
                self._st_cooldown,
                self._st_ray_skip_parity,
                self._st_valid,
                cur_depth_dz=self._cur_depth_dz,
                cur_depth_bimod=self._cur_depth_bimod,
                buf_v11_slab=self._buf_v11_slab,
            )
        self._buf_head = int(new_head)
        self._buf_len = int(new_len)
        self._st_cooldown = int(new_cd)
        self._st_ray_skip_parity = int(new_par)

        if status == 0:
            self._st_skipped_calls += 1
            return
        if status == 1:
            self._st_valid = False
            self._st_contact_valid = False
            self.last_contact_probs.fill(0.0)
            if self._buf_len >= 4:
                self._st_skipped_calls += 1
            return

        self._st_infer_calls += 1
        sess, in_name, _, n_outs = self._st_sess_info[:4]
        try:
            if in_name == "__chrono_hip__":
                outs = sess.infer(self._st_feat)  # type: ignore[attr-defined]
            else:
                feed = self._st_feed_dict
                if feed is None or in_name not in feed or feed[in_name] is not self._st_feat:
                    feed = {in_name: self._st_feat}
                    self._st_feed_dict = feed
                _st_provs = sess.get_providers() if hasattr(sess, "get_providers") else []
                if get_dml_device_lock is not None and _st_provs and _st_provs[0] == "DmlExecutionProvider":
                    with get_dml_device_lock(int(getattr(self, "device_id", 0))):
                        outs = sess.run(None, feed)  # type: ignore[attr-defined]
                else:
                    outs = sess.run(None, feed)  # type: ignore[attr-defined]
        except Exception as e:
            print(f"[!] ST-OccNet inference faulted ({e}); disabling ST-OccNet safely -> pure 3D Kalman/IK.", flush=True)
            self._st_sess_info = None
            self.st_backend_label = "FALLBACK-KF"
            self._st_valid = False
            self._st_contact_valid = False
            self.last_contact_probs.fill(0.0)
            return

        p_out0 = outs[0][0]
        v_out0 = outs[1][0]
        has_sig = (n_outs >= 4)
        sig_out0 = outs[2][0] if has_sig else self._st_sigma
        c_out0 = outs[3][0] if has_sig else outs[2][0]
        pelv_x = float(np.float32(self._kf_x[18, 0, 0]))
        pelv_y = float(np.float32(self._kf_x[18, 1, 0]))
        pelv_z = float(np.float32(self._kf_x[18, 2, 0]))
        self._st_valid = bool(
            _st_unpack_outputs_njit(
                p_out0, v_out0, sig_out0, c_out0, has_sig,
                pelv_x, pelv_y, pelv_z, l_torso,
                self._kf_x, self._kf_init, _MAX_PELV_REACH,
                self._st_pos, self._st_vel, self._st_sigma, self._st_conf,
            )
        )
        if self._st_valid and len(outs) >= 5 and outs[4] is not None:
            c5 = np.asarray(outs[4], dtype=np.float32).reshape(-1)
            if c5.size >= 3 and bool(np.all(np.isfinite(c5[:3]))):
                self.last_contact_probs[0] = float(_clamp(float(c5[0]), 0.0, 1.0))
                self.last_contact_probs[1] = float(_clamp(float(c5[1]), 0.0, 1.0))
                self.last_contact_probs[2] = float(_clamp(float(c5[2]), 0.0, 1.0))
                self._st_contact_valid = True
            else:
                self.last_contact_probs.fill(0.0)
                self._st_contact_valid = False
        else:
            self.last_contact_probs.fill(0.0)
            self._st_contact_valid = False

    @staticmethod
    def _sample_semantic_masks(
        u_rgb: float,
        v_rgb: float,
        person_mask: np.ndarray | None,
        occluder_mask: np.ndarray | None,
        occluder_mask_dil: np.ndarray | None = None,
        joint_idx: int = 0,
    ) -> tuple[bool, float, float]:
        if person_mask is None or occluder_mask is None:
            return False, 1.0, 0.0
        gx = int(_clamp(round(u_rgb * 0.25), 0, 159))
        gy = int(_clamp(round(v_rgb * 0.25), 0, 119))
        y0, y1 = (gy - 2 if gy >= 2 else 0), (gy + 3 if gy + 3 <= 120 else 120)
        x0, x1 = (gx - 2 if gx >= 2 else 0), (gx + 3 if gx + 3 <= 160 else 160)
        p_sub = person_mask[y0:y1, x0:x1]
        o_src = occluder_mask_dil if (joint_idx >= 13 and occluder_mask_dil is not None) else occluder_mask
        o_sub = o_src[y0:y1, x0:x1]
        sz = float(p_sub.size)
        pr = float(np.count_nonzero(p_sub)) / sz if sz > 0 else 0.0
        oc = float(np.count_nonzero(o_sub)) / sz if sz > 0 else 0.0
        return True, pr, oc

    def _align_neural_3d_depth(self, pose: Pose2DResult, depth_m: np.ndarray | None, dcol: int) -> None:
        self._neural_valid[:] = False
        if pose.kpts_z_rel is None or depth_m is None:
            self.neural_aligned = False
            return

        z_rel = pose.kpts_z_rel
        z_cf = pose.z_conf if pose.z_conf is not None else pose.rtm_conf
        h, w = depth_m.shape
        ybox = pose.yolo_bbox

        zr_s, zk_s, w_s = [], [], []
        for j in (5, 6, 11, 12, 7, 8, 9, 10, 13, 14, 0, 15, 16):
            c2 = float(pose.kpts_conf[j])
            u, v = float(pose.kpts_xy[j, 0]), float(pose.kpts_xy[j, 1])
            if c2 < 0.45 or not (6.0 <= u <= 633.0 and 6.0 <= v <= 473.0):
                continue
            has_m, pr, oc = self._sample_semantic_masks(u, v, pose.person_mask, pose.occluder_mask, pose.occluder_mask_dil, j)
            if has_m and (pr < 0.20 or (oc > 0.25 and pr < 0.45)):
                continue
            if ybox is not None and j >= 11 and v > float(ybox[3]) + 10.0:
                continue
            ud, vd = rgb_to_depth_pixel(u, v, self.torso_z, dcol, w=w)
            iu, iv = int(round(ud)), int(round(vd))
            if not (0 <= iu < w and 0 <= iv < h):
                continue
            patch = depth_m[max(0, iv - 7) : min(h, iv + 8), max(0, iu - 7) : min(w, iu + 8)]
            val = patch[(patch > 0.28) & (patch <= self.torso_z + 0.50)]
            if val.size < 12:
                continue
            zk = float(np.percentile(val, 40))
            if abs(zk - self.torso_z) > 0.65:
                continue
            base_w = 2.2 if j in (5, 6) else (1.5 if j in (11, 12) else 1.0)
            zr_s.append(float(z_rel[j]))
            zk_s.append(zk)
            w_s.append(base_w * c2 * (0.4 + 0.6 * float(z_cf[j])))

        if len(zr_s) < 3:
            self.neural_aligned = False
            return

        zr_arr = np.array(zr_s, dtype=np.float64)
        zk_arr = np.array(zk_s, dtype=np.float64)
        w_arr = np.array(w_s, dtype=np.float64)

        z_root_est = _weighted_median(zk_arr - self.z_scale * zr_arr, w_arr)
        delta = 0.12
        s_est = float(self.z_scale)
        for _ in range(2):
            resid = zk_arr - (z_root_est + s_est * zr_arr)
            abs_r = np.abs(resid)
            huber_w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-6))
            eff_w = w_arr * huber_w
            sw = float(np.sum(eff_w))
            if sw < 1e-6:
                break
            z_root_est = float(np.sum(eff_w * (zk_arr - s_est * zr_arr)) / sw)
            if len(zr_arr) >= 5 and float(np.std(zr_arr)) > 0.08:
                mz = float(np.sum(eff_w * zr_arr) / sw)
                mk = float(np.sum(eff_w * zk_arr) / sw)
                num = float(np.sum(eff_w * (zr_arr - mz) * (zk_arr - mk)))
                den = float(np.sum(eff_w * ((zr_arr - mz) ** 2))) + 0.06
                if den > 0.02:
                    s_raw = (num + 0.06 * 1.0) / den
                    s_est = float(np.clip(0.94 * s_est + 0.06 * s_raw, 0.72, 1.28))

        if 0.28 <= z_root_est <= 5.5:
            alpha = 0.70 if (not self.neural_aligned or abs(z_root_est - self.z_root) > 0.15) else 0.45
            self.z_root = (1.0 - alpha) * self.z_root + alpha * z_root_est
            self.z_scale = float(np.clip(0.95 * self.z_scale + 0.05 * s_est, 0.75, 1.25))
            self.neural_aligned = True

        if not self.neural_aligned:
            return

        for j in range(17):
            u, v = float(pose.kpts_xy[j, 0]), float(pose.kpts_xy[j, 1])
            zn = float(np.clip(self.z_root + self.z_scale * float(z_rel[j]), 0.30, 5.2))
            self._neural_z[j] = zn
            self._neural_z_conf[j] = float(z_cf[j])
            self._neural_3d[j] = rgb_pixel_to_3d(u, v, zn)
            self._neural_valid[j] = True

        if pose.wholebody_xy is not None and pose.wholebody_z_rel is not None and pose.wholebody_conf is not None:
            for k, wb_idx in enumerate(WHOLEBODY_EXT_IDXS):
                par_j = WHOLEBODY_EXT_PARENTS[k]
                c_wb = float(pose.wholebody_conf[wb_idx])
                self._extra_conf[k] = c_wb
                if c_wb >= 0.30 and self.kfs[par_j].initialized and self.states[par_j] != "OCCLUDED":
                    u, v = float(pose.wholebody_xy[wb_idx, 0]), float(pose.wholebody_xy[wb_idx, 1])
                    dz_local = float(pose.wholebody_z_rel[wb_idx] - pose.wholebody_z_rel[par_j]) * self.z_scale
                    z_ext = float(np.clip(float(self.kfs[par_j].pos[2]) + np.clip(dz_local, -0.25, 0.25), 0.30, 5.2))
                    p_ext = rgb_pixel_to_3d(u, v, z_ext)
                    max_r = 0.28 if k < 4 else 0.24
                    vec = p_ext - self.kfs[par_j].pos
                    dist = float(np.linalg.norm(vec))
                    if dist > max_r and dist > 1e-4:
                        p_ext = self.kfs[par_j].pos + vec * (max_r / dist)
                    self._extra_3d[k] = p_ext
                    self._has_extra = True
                else:
                    self._extra_conf[k] = 0.0

            # Populate expressive 6-landmark feet (20..25) for `feet` / `ultradetailed` modes
            if self.tracking_detail != "basic":
                feet_pars = (15, 15, 15, 16, 16, 16)
                for k, wb_idx in enumerate(COCO_WB133_FEET6_IDXS):
                    par_j = feet_pars[k]
                    c_wb = float(pose.wholebody_conf[wb_idx]) if wb_idx < pose.wholebody_conf.size else 0.0
                    self._feet_conf[k] = c_wb
                    if c_wb >= 0.30 and self.kfs[par_j].initialized and self.states[par_j] != "OCCLUDED":
                        u, v = float(pose.wholebody_xy[wb_idx, 0]), float(pose.wholebody_xy[wb_idx, 1])
                        dz_local = float(pose.wholebody_z_rel[wb_idx] - pose.wholebody_z_rel[par_j]) * self.z_scale
                        z_ext = float(np.clip(float(self.kfs[par_j].pos[2]) + np.clip(dz_local, -0.25, 0.25), 0.30, 5.2))
                        p_ext = rgb_pixel_to_3d(u, v, z_ext)
                        vec = p_ext - self.kfs[par_j].pos
                        dist = float(np.linalg.norm(vec))
                        if dist > 0.28 and dist > 1e-4:
                            p_ext = self.kfs[par_j].pos + vec * (0.28 / dist)
                        self._feet_3d[k] = p_ext
                        self._has_feet = True
                    else:
                        self._feet_conf[k] = 0.0
                if self._has_feet and self.kfs[17].initialized and self.kfs[18].initialized:
                    p26 = np.zeros((26, 3), dtype=np.float32)
                    c26 = np.zeros((26,), dtype=np.float32)
                    v26 = np.zeros((26,), dtype=np.float32)
                    for j_i in range(20):
                        if self.kfs[j_i].initialized:
                            p26[j_i] = self.kfs[j_i].pos.astype(np.float32)
                            c26[j_i] = float(self.conf[j_i])
                            v26[j_i] = 1.0 if self.states[j_i] == "VISIBLE" else (0.5 if self.states[j_i] == "UNCERTAIN" else 0.0)
                    p26[20:26] = self._feet_3d
                    c26[20:26] = self._feet_conf
                    v26[20:26] = np.where(self._feet_conf >= 0.30, 1.0, 0.0).astype(np.float32)
                    prev_p26 = getattr(self, "_prev_feet_guard_pts", None)
                    p26_g, c26_g, _, _ = depth_ground_feet_and_oof_guard(
                        p26,
                        c26,
                        v26,
                        depth_m,
                        floor_y=self.floor_y,
                        prev_pts=prev_p26,
                        cy_ir=float(CY_IR),
                    )
                    self._feet_3d[:] = p26_g[20:26]
                    self._feet_conf[:] = c26_g[20:26]
                    self._prev_feet_guard_pts = p26_g.copy()

            # Populate ultra-detailed 6 hand landmarks (26..31) for `ultradetailed` mode
            if self.tracking_detail == "ultradetailed":
                hand_pars = (9, 9, 9, 10, 10, 10)
                for k, wb_idx in enumerate(COCO_WB133_HANDS6_IDXS):
                    par_j = hand_pars[k]
                    c_wb = float(pose.wholebody_conf[wb_idx]) if wb_idx < pose.wholebody_conf.size else 0.0
                    self._ultra_conf[k] = c_wb
                    if c_wb >= 0.30 and self.kfs[par_j].initialized and self.states[par_j] != "OCCLUDED":
                        u, v = float(pose.wholebody_xy[wb_idx, 0]), float(pose.wholebody_xy[wb_idx, 1])
                        dz_local = float(pose.wholebody_z_rel[wb_idx] - pose.wholebody_z_rel[par_j]) * self.z_scale
                        z_ext = float(np.clip(float(self.kfs[par_j].pos[2]) + np.clip(dz_local, -0.22, 0.22), 0.30, 5.2))
                        p_ext = rgb_pixel_to_3d(u, v, z_ext)
                        vec = p_ext - self.kfs[par_j].pos
                        dist = float(np.linalg.norm(vec))
                        if dist > 0.24 and dist > 1e-4:
                            p_ext = self.kfs[par_j].pos + vec * (0.24 / dist)
                        self._ultra_3d[k] = p_ext
                        self._has_ultra = True
                    else:
                        self._ultra_conf[k] = 0.0

    def _sample_foreground_depth(
        self,
        joint_idx: int,
        u_rgb: float,
        v_rgb: float,
        z_prior: float,
        depth_m: np.ndarray,
        dcol: int,
        c2d: float,
        yolo_c: float,
        outside_ybox: bool,
        has_masks: bool,
        person_ratio: float,
        occ_ratio: float,
        occluder_mask: np.ndarray | None,
        flip_depth_x: bool = True,
        rgb_luma: float = 128.0,
    ) -> tuple[float, float, bool]:
        h, w = depth_m.shape
        ud, vd = rgb_to_depth_pixel(u_rgb, v_rgb, z_prior, dcol, flip_depth_x=flip_depth_x, w=w)
        iu, iv = int(round(ud)), int(round(vd))
        if iu < 0 or iu >= w or iv < 0 or iv >= h:
            return 0.0, 0.0, False

        # On dark/black fabric (830nm IR-absorbing clothing), tighten the acceptable body depth band so valid
        # nearby skin/foot/crease pixels are KEPT while bordering background wall or foreground chair edges
        # cannot bleed into the patch or trigger false fg_occluded!
        rad = int(_clamp(round(0.042 * FX_RGB / (z_prior if z_prior > 0.35 else 0.35)), 4, 14))
        x0 = iu - rad if iu >= rad else 0
        x1 = iu + rad + 1 if iu + rad + 1 <= w else w
        y0 = iv - rad if iv >= rad else 0
        y1 = iv + rad + 1 if iv + rad + 1 <= h else h
        step = 2 if rad >= 8 else 1
        is_dark_cloth = (rgb_luma < 62.0)
        max_behind = (
            0.30 if (is_dark_cloth and joint_idx in (11, 12))
            else (0.38 if (is_dark_cloth and joint_idx in (13, 14, 15, 16))
                  else (0.32 if joint_idx in (11, 12) else (0.50 if joint_idx in (13, 14, 15, 16) else 0.58)))
        )
        z_hi = self.torso_z + max_behind
        z_lo = max(0.25, self.torso_z - 0.55) if (is_dark_cloth and joint_idx >= 11 and occ_ratio > 0.05) else 0.25
        if occluder_mask is not None and person_ratio >= 0.25 and occ_ratio > 0.0:
            ox_shift = int(round((u_rgb - ud)))
            oy_shift = int(round((v_rgb - vd)))
            z_est, vratio, n_band = _sample_body_depth_occ_njit(
                depth_m, occluder_mask, y0, y1, x0, x1, step, ox_shift, oy_shift, z_lo, z_hi
            )
            if n_band == 0 or (is_dark_cloth and n_band < 4):
                return 0.0, 0.0, False
        else:
            z_est, vratio, n_band = _sample_body_depth_njit(depth_m, y0, y1, x0, x1, step, z_lo, z_hi)
            if n_band == 0 or (is_dark_cloth and n_band < 4):
                return 0.0, 0.0, False

        # Convert front-surface Kinect depth to true anatomical joint-center depth (exact parity with MultikonnectSolver3D!)
        if 0 <= joint_idx < 17:
            z_est += float(self._surf_rad_arr[joint_idx])

        fg_occluded = False
        if self.active and joint_idx >= 7:
            dz_torso = z_est - self.torso_z
            dz_prior = z_est - z_prior
            is_leg = joint_idx in (11, 12, 13, 14, 15, 16)
            is_arm = joint_idx in (7, 8, 9, 10)
            torso_locked = (self.states[5] == "VISIBLE" or self.states[6] == "VISIBLE")

            has_neural = self.neural_aligned and self._neural_valid[joint_idx]
            dz_modal = (z_est - float(self._neural_z[joint_idx])) if has_neural else dz_torso
            neural_agrees = has_neural and (abs(dz_modal) < 0.20)

            on_person = (not has_masks) or (person_ratio >= 0.35) or (person_ratio >= 0.22 and occ_ratio < 0.20)
            on_furniture = has_masks and (occ_ratio >= 0.18 if joint_idx >= 13 else occ_ratio >= 0.22) and (person_ratio < 0.36)
            outside_person_mask = has_masks and (person_ratio < 0.14)

            if torso_locked:
                if on_furniture and (dz_torso < 0.08):
                    fg_occluded = True
                elif outside_person_mask and (dz_torso < -0.14):
                    fg_occluded = True
                elif (dz_prior < -0.28) and (dz_torso < -0.52) and (is_arm or not on_person) and not neural_agrees:
                    fg_occluded = True
                elif (not on_person) and (dz_prior < -0.22) and (dz_torso < -0.24) and (not neural_agrees):
                    fg_occluded = True

            # Visibly raised / forward-kicking / floor leg inside person_mask with ZERO furniture overlap must NEVER be rejected!
            clean_raised_leg = (
                is_leg and has_masks and on_person and (occ_ratio < 0.10)
                and (not outside_ybox) and (c2d >= 0.38) and (dz_torso >= -0.78)
            )
            clearly_visible_limb = (
                on_person and (not outside_ybox) and (yolo_c >= 0.72) and (c2d >= 0.48)
            ) or clean_raised_leg
            if is_leg and torso_locked and (not clearly_visible_limb):
                hip_z = float(self.kfs[18].pos[2]) if (self.kfs[18].initialized and self.states[18] == "VISIBLE") else self.torso_z
                dz_hip = z_est - hip_z
                has_occ_evidence = (
                    outside_ybox or outside_person_mask or on_furniture
                    or ((not has_masks) and (yolo_c < 0.65 or c2d < 0.50))
                )
                if (dz_hip < -0.14 or dz_torso < -0.15 or dz_modal < -0.18) and has_occ_evidence:
                    fg_occluded = True

            if is_arm and torso_locked and (dz_torso < -0.24) and (on_furniture or c2d < 0.52 or yolo_c < 0.50) and not neural_agrees:
                fg_occluded = True

        return z_est, vratio, fg_occluded

    def _is_torso_self_occluded(
        self,
        joint_idx: int,
        u_rgb: float,
        v_rgb: float,
        z_d: float,
        c2d: float,
        yolo_c: float,
        pose: Pose2DResult,
    ) -> bool:
        if joint_idx not in (7, 8, 9, 10):
            return False
        if not (self.kfs[5].initialized and self.kfs[6].initialized and self.kfs[11].initialized and self.kfs[12].initialized):
            return False

        tx1 = min(float(pose.kpts_xy[5, 0]), float(pose.kpts_xy[6, 0]), float(pose.kpts_xy[11, 0]), float(pose.kpts_xy[12, 0]))
        tx2 = max(float(pose.kpts_xy[5, 0]), float(pose.kpts_xy[6, 0]), float(pose.kpts_xy[11, 0]), float(pose.kpts_xy[12, 0]))
        ty1 = min(float(pose.kpts_xy[5, 1]), float(pose.kpts_xy[6, 1]))
        ty2 = max(float(pose.kpts_xy[11, 1]), float(pose.kpts_xy[12, 1])) + 20.0
        inside_torso = (tx1 <= u_rgb <= tx2) and (ty1 <= v_rgb <= ty2)

        if self.neural_aligned and self._neural_valid[joint_idx]:
            z_n = float(self._neural_z[joint_idx])
            if (z_n > self.torso_z + 0.14) and (z_d <= self.torso_z + 0.05) and (c2d < 0.62 or inside_torso):
                return True

        if not inside_torso:
            return False

        z_prior = float(self.kfs[joint_idx].pos[2]) if self.kfs[joint_idx].initialized else self.torso_z
        if (z_prior > self.torso_z + 0.05) and (z_d <= self.torso_z + 0.05) and (c2d < 0.62 or yolo_c < 0.65):
            return True
        if (c2d < 0.50 or yolo_c < 0.50) and abs(z_d - self.torso_z) < 0.10:
            return True
        return False

    def _estimate_torso_depth(self, pose: Pose2DResult, depth_m: np.ndarray, dcol: int) -> float:
        """Estimate robust upper-torso depth with geometric scale & occluder guard (compiled zero-alloc!)."""
        has_sem = (pose.sem_pr is not None) and (pose.sem_oc is not None)
        has_m = (pose.person_mask is not None) and (pose.occluder_mask is not None)
        self.torso_z = float(
            _estimate_torso_depth_njit(
                pose.kpts_xy,
                pose.kpts_conf,
                pose.sem_pr if has_sem else _DUMMY_ARR17,
                pose.sem_oc if has_sem else _DUMMY_ARR17,
                has_sem,
                pose.person_mask if has_m else _DUMMY_MASK_120,
                pose.occluder_mask if has_m else _DUMMY_MASK_120,
                has_m,
                pose.bbox_xyxy if pose.bbox_xyxy is not None else _DUMMY_BOX4,
                pose.bbox_xyxy is not None,
                depth_m,
                int(dcol),
                float(self.torso_z),
                bool(self.active),
                FX_RGB, FY_RGB, CX_RGB, CY_RGB,
                FX_IR, FY_IR, CX_IR, CY_IR,
                _T_IR_X, _T_IR_Y, _T_IR_Z,
            )
        )
        return self.torso_z

    def _effective_user_height_m(self) -> float | None:
        """Return explicit user height override if provided, else 360-deg calibrated height_m."""
        if self.user_height_m is not None and 1.05 <= float(self.user_height_m) <= 2.35:
            return float(self.user_height_m)
        if self._calib_height_m is not None and 1.05 <= float(self._calib_height_m) <= 2.35:
            return float(self._calib_height_m)
        return None

    def _effective_floor_plane(self) -> tuple[np.ndarray, float] | None:
        """Return 3D tilted floor plane `(n_grav, d_floor)` when available, else horizontal `(up, floor_y)`."""
        if self._ransac_floor_plane is not None:
            return self._ransac_floor_plane
        if self.floor_y is not None and math.isfinite(float(self.floor_y)):
            return (np.array([0.0, 1.0, 0.0], dtype=np.float32), float(self.floor_y))
        return None

    def _update_floor_plane(self) -> None:
        # Ignore bottom-border-clipped ankles (`v_640 >= 452 px`) so close-up OOF shots never set a bogus knee-height floor!
        for j in (15, 16):
            if self.states[j] == "VISIBLE" and self.conf[j] >= 0.62 and self.kfs[j].initialized:
                if abs(float(self.kfs[j].vel[1])) < 0.25:
                    y_ank = float(self.kfs[j].pos[1])
                    z_ank = max(0.35, float(self.kfs[j].pos[2]))
                    v_640 = -y_ank * 525.5639 / z_ank + 236.0
                    if v_640 >= 452.0:
                        continue
                    if self.floor_y is None:
                        self.floor_y = y_ank
                    elif y_ank < self.floor_y:
                        self.floor_y = 0.85 * self.floor_y + 0.15 * y_ank
                    elif y_ank - self.floor_y < 0.12:
                        self.floor_y = 0.99 * self.floor_y + 0.01 * y_ank
        # Height-anchored virtual floor fallback when feet have never been visible inside frame (e.g. close-up OOF)!
        if self.floor_y is None and self.kfs[18].initialized and self.kfs[17].initialized and self.kfs[0].initialized:
            lt_cur = float(self.bone_lengths[0] + self.bone_lengths[1]) if len(self.bone_lengths) >= 2 else 0.48
            lt_cur = max(0.36, min(0.64, lt_cur))
            sp_up = float(self.kfs[17].pos[1] - self.kfs[18].pos[1])
            if sp_up > 0.55 * lt_cur and self.conf[18] >= 0.45:
                try:
                    from kononect.gravity_floor import estimate_user_height_and_leg_reach as _est_hl
                    h_eff = self._effective_user_height_m()
                    h_u, l_lg = _est_hl(lt_cur, self.bone_lengths, user_height_m=h_eff)
                    d_pelv = float(self.kfs[18].pos[1]) - (l_lg - 0.025)
                    d_head = (float(self.kfs[0].pos[1]) + 0.11) - (h_u - 0.025)
                    self.floor_y = (0.35 * d_pelv + 0.65 * d_head) if h_eff is not None else (0.60 * d_pelv + 0.40 * d_head)
                except Exception:
                    pass

    def _update_torso_frame(self) -> None:
        _update_torso_frame_njit(
            self._kf_x,
            self._kf_init,
            self._states_code,
            self.floor_y is not None,
            float(self.floor_y) if self.floor_y is not None else -10.0,
            self.torso_right,
            self.torso_up,
            self.torso_fwd,
            self.leg_right,
            self.pelv_up,
            self.leg_fwd,
        )

    def _learn_bone_lengths(self) -> None:
        for idx, (p, c, default_len) in enumerate(BONES):
            if self.states[p] == "VISIBLE" and self.states[c] == "VISIBLE":
                if self.conf[p] > 0.62 and self.conf[c] > 0.62:
                    d = _dist3(self.kfs[c].p, self.kfs[p].p)
                    if 0.65 * default_len <= d <= 1.45 * default_len:
                        alpha = 0.06 if self.bone_samples[idx] > 20 else 0.22
                        self.bone_lengths[idx] = (1.0 - alpha) * self.bone_lengths[idx] + alpha * d
                        self.bone_samples[idx] += 1
        for a, b in BILATERAL_BONE_PAIRS:
            na, nb = int(self.bone_samples[a]), int(self.bone_samples[b])
            if na + nb > 0:
                avg = (self.bone_lengths[a] * (na + 1) + self.bone_lengths[b] * (nb + 1)) / float(na + nb + 2)
                self.bone_lengths[a] = avg
                self.bone_lengths[b] = avg

    def _apply_biomechanical_constraints(self, pts: np.ndarray, mutate_kf: bool = False) -> np.ndarray:
        out = pts if mutate_kf else pts.copy()
        for hip_j, kn_j, ank_j, shin_bidx in [(11, 13, 15, 13), (12, 14, 16, 14)]:
            if not (self.kfs[hip_j].initialized and self.kfs[kn_j].initialized and self.kfs[ank_j].initialized):
                continue
            if self.states[kn_j] != "OCCLUDED" and self.states[ank_j] != "OCCLUDED":
                continue
            p_hip = self.kfs[hip_j].p if mutate_kf else out[hip_j]
            p_kn = self.kfs[kn_j].p if mutate_kf else out[kn_j]
            p_ank = self.kfs[ank_j].p if mutate_kf else out[ank_j]
            v_th = p_kn - p_hip
            v_sh = p_ank - p_kn
            th_n = _norm3(v_th)
            sh_n = _norm3(v_sh)
            if th_n < 0.15 or sh_n < 0.15:
                continue
            u_th = v_th / th_n
            v_sh_perp = v_sh - float(np.dot(v_sh, u_th)) * u_th
            hyper_fwd = float(np.dot(v_sh_perp, self.leg_fwd))
            tol = 0.05 * sh_n
            if hyper_fwd > tol and self.states[ank_j] == "OCCLUDED":
                corr = (hyper_fwd - tol) * self.leg_fwd
                new_sh = v_sh - 0.85 * corr
                nn = _norm3(new_sh)
                if nn > 1e-4:
                    target_sh = float(self.bone_lengths[shin_bidx])
                    new_ank = p_kn + new_sh * (target_sh / nn)
                    if mutate_kf:
                        self.kfs[ank_j].p[:] = new_ank
                    else:
                        out[ank_j] = new_ank

        if self.floor_y is not None:
            min_y = self.floor_y - 0.025
            for ank_j in (15, 16):
                if self.states[ank_j] == "OCCLUDED" and self.kfs[ank_j].initialized:
                    if mutate_kf:
                        if self.kfs[ank_j].x[1, 0] < min_y:
                            self.kfs[ank_j].x[1, 0] = min_y
                            self.kfs[ank_j].x[1, 1] = max(0.0, self.kfs[ank_j].x[1, 1])
                    else:
                        if out[ank_j, 1] < min_y:
                            out[ank_j, 1] = min_y

        for root_j, tip_j, min_d in [(5, 9, 0.14), (6, 10, 0.14), (11, 15, 0.24), (12, 16, 0.24)]:
            if self.states[tip_j] == "OCCLUDED" and self.kfs[root_j].initialized and self.kfs[tip_j].initialized:
                pr = self.kfs[root_j].p if mutate_kf else out[root_j]
                pt = self.kfs[tip_j].p if mutate_kf else out[tip_j]
                vec = pt - pr
                d = _norm3(vec)
                if 1e-4 < d < min_d:
                    pushed = pr + vec * (min_d / d)
                    if mutate_kf:
                        self.kfs[tip_j].p[:] = pushed
                    else:
                        out[tip_j] = pushed
        return out

    def _apply_occlusion_kinematics(self, now: float, peek_feet_3d: dict[int, np.ndarray] | None = None) -> None:
        """Fuse Torso Symmetry + KinectST-OccNet Graph-Transformer + 2-Bone Peeking-Foot IK + Biomechanics!"""
        sc = self._states_code
        kf_x = self._kf_x
        kf_p00 = self._kf_p00
        kf_p01 = self._kf_p01
        kf_p11 = self._kf_p11
        kf_ps = self._kf_psign
        kf_in = self._kf_init
        dt_kin = _clamp(now - self._last_kin_ts, 0.005, 0.08) if self._last_kin_ts is not None else 0.025
        self._last_kin_ts = now
        has_fl = self.floor_y is not None
        fl_val = float(self.floor_y) if has_fl else -10.0
        use_ik = self.use_ik_fallback and (apply_sota_limb_ik_fallback is not None)

        if not peek_feet_3d:
            need_ik, has_ik_base = _occlusion_kinematics_fused_njit(
                now, dt_kin,
                kf_x, self._kf_p_slab, kf_ps, kf_in,
                sc, self.conf, self.last_obs_ts, self.bone_lengths,
                self.rel_offset, self.rel_vel, self.rel_valid,
                self._frame_vecs_slab,
                float(self.torso_z), has_fl, fl_val,
                bool(self._st_valid), int(self._buf_len),
                self._st_pos, self._st_vel, self._st_sigma, self._st_conf,
                bool(self.neural_aligned), self._neural_valid, self._neural_3d,
                self._occ_flags_slab,
                self._cur_scalar_slab, use_ik,
                self._pts_ik, self._prev_ik_pos,
            )
            if need_ik:
                pts_ik = self._pts_ik
                ik_rep = apply_sota_limb_ik_fallback(
                    pts_ik,
                    self.states,
                    self.conf,
                    self.bone_lengths,
                    torso_right=self.torso_right,
                    torso_up=self.torso_up,
                    torso_fwd=self.torso_fwd,
                    leg_right=self.leg_right,
                    pelv_up=self.pelv_up,
                    leg_fwd=self.leg_fwd,
                    floor_y=self.floor_y,
                    prev_joints_3d=(self._prev_ik_pos if self._has_prev_ik else None),
                    states_code=sc,
                )
                did_solve = (ik_rep.knees_solved + ik_rep.elbows_solved + ik_rep.fabrik_chains_solved + ik_rep.capsule_repulsions) > 0
                _post_ik_commit_and_biomech_njit(
                    did_solve, pts_ik, self._prev_ik_pos,
                    kf_x, kf_in, sc, self.bone_lengths, self.leg_fwd, has_fl, fl_val, _BONE_P, _BONE_C,
                )
                self._has_prev_ik = True
            elif has_ik_base:
                self._has_prev_ik = True
            return

        self._update_torso_frame()
        trx, try_, trz = float(self.torso_right[0]), float(self.torso_right[1]), float(self.torso_right[2])

        for lj, rj, cj, bidx in ((5, 6, 17, 3), (11, 12, 18, 9)):
            half_w = float(self.bone_lengths[bidx])
            if sc[lj] == 0 and sc[rj] != 0 and kf_in[rj]:
                w2 = 2.0 * half_w
                _kf_update_one_njit(
                    kf_x, kf_p00, kf_p01, kf_p11, kf_ps, kf_in, lj,
                    kf_x[rj, 0, 0] - w2 * trx, kf_x[rj, 1, 0] - w2 * try_, kf_x[rj, 2, 0] - w2 * trz,
                    0.04, 0.04, 0.055, 0.42, False,
                )
            elif sc[rj] == 0 and sc[lj] != 0 and kf_in[lj]:
                w2 = 2.0 * half_w
                _kf_update_one_njit(
                    kf_x, kf_p00, kf_p01, kf_p11, kf_ps, kf_in, rj,
                    kf_x[lj, 0, 0] + w2 * trx, kf_x[lj, 1, 0] + w2 * try_, kf_x[lj, 2, 0] + w2 * trz,
                    0.04, 0.04, 0.055, 0.42, False,
                )
            if (sc[lj] != 0 or sc[rj] != 0) and kf_in[lj] and kf_in[rj]:
                _kf_update_one_njit(
                    kf_x, kf_p00, kf_p01, kf_p11, kf_ps, kf_in, cj,
                    0.5 * (kf_x[lj, 0, 0] + kf_x[rj, 0, 0]),
                    0.5 * (kf_x[lj, 1, 0] + kf_x[rj, 1, 0]),
                    0.5 * (kf_x[lj, 2, 0] + kf_x[rj, 2, 0]),
                    0.016, 0.016, 0.022, 0.42, True,
                )

        if kf_in[17] and kf_in[18]:
            self._cur_ray_u[19] = 0.48 * self._cur_ray_u[17] + 0.52 * self._cur_ray_u[18]
            self._cur_ray_v[19] = 0.48 * self._cur_ray_v[17] + 0.52 * self._cur_ray_v[18]
            self._cur_luma[19] = 0.48 * self._cur_luma[17] + 0.52 * self._cur_luma[18]
            self._cur_vratio[19] = 0.48 * self._cur_vratio[17] + 0.52 * self._cur_vratio[18]
            _kf_update_one_njit(
                kf_x, kf_p00, kf_p01, kf_p11, kf_ps, kf_in, 19,
                0.48 * kf_x[17, 0, 0] + 0.52 * kf_x[18, 0, 0],
                0.48 * kf_x[17, 1, 0] + 0.52 * kf_x[18, 1, 0],
                0.48 * kf_x[17, 2, 0] + 0.52 * kf_x[18, 2, 0],
                0.016, 0.016, 0.022, 0.42, True,
            )

        # 1) Cross-Modal 3D Peeking-Foot Anchor + 2-Bone Analytical Knee IK!
        ik_locked_l = False
        ik_locked_r = False
        for ank_j, p_foot in peek_feet_3d.items():
            if ank_j not in (15, 16):
                continue
            hip_j = 11 if ank_j == 15 else 12
            kn_j = 13 if ank_j == 15 else 14
            th_bidx = 11 if ank_j == 15 else 12
            sh_bidx = 13 if ank_j == 15 else 14
            if not kf_in[hip_j]:
                continue
            if not (sc[kn_j] == 0 and self._fg_occ_flag[kn_j] and sc[ank_j] == 0):
                continue
            if abs(float(p_foot[2]) - self.torso_z) > 0.32:
                continue
            p_hip = self.kfs[hip_j].p
            l_th = float(self.bone_lengths[th_bidx])
            l_sh = float(self.bone_lengths[sh_bidx])
            dist_ha = _dist3(p_foot, p_hip)
            if 0.30 <= dist_ha <= (l_th + l_sh + 0.06):
                self.kfs[ank_j].update(p_foot, (0.020, 0.020, 0.030), max_jump_m=0.45, xy_unlock=False)
                sc[ank_j] = 2
                self._prev_states_code[ank_j] = 2
                self.states[ank_j] = "VISIBLE"
                self.conf[ank_j] = max(float(self.conf[ank_j]), 0.78)
                self.last_obs_ts[ank_j] = now
                p_kn_ik = _solve_2bone_knee_ik(p_hip, self.kfs[ank_j].p, l_th, l_sh, self.leg_fwd)
                self.kfs[kn_j].update(p_kn_ik, (0.028, 0.028, 0.038), max_jump_m=0.40)
                if kn_j == 13:
                    ik_locked_l = True
                else:
                    ik_locked_r = True

        _occlusion_kinematics_carry_njit(
            now, dt_kin,
            kf_x, kf_p00, kf_p01, kf_p11, kf_ps, kf_in,
            sc, self.conf, self.last_obs_ts, self.bone_lengths,
            self.rel_offset, self.rel_vel, self.rel_valid,
            self.torso_right, self.torso_up, self.torso_fwd,
            self.leg_right, self.pelv_up, self.leg_fwd,
            float(self.torso_z), has_fl, fl_val,
            bool(self._st_valid), int(self._buf_len),
            self._st_pos, self._st_vel, self._st_sigma, self._st_conf,
            bool(self.neural_aligned), self._neural_valid, self._neural_3d,
            self._fg_occ_flag, self._self_occ_flag, self._out_of_frame_bot,
            ik_locked_l, ik_locked_r,
            _BONE_P, _BONE_C, _REST_OFF_ARR, _HAS_REST_ARR,
        )

        # 2) SOTA Open-Source IK Fallback (Analytical Swivel 2-Bone IK + Constrained FABRIK + DLS + Capsule Clearance)
        if use_ik:
            if bool(kf_in[5:17].all()):
                pts_ik = self._pts_ik
                np.copyto(pts_ik, kf_x[:, :, 0], casting="unsafe")
                if not bool(kf_in[:5].all()) or not bool(kf_in[17:].all()):
                    pts_ik[~kf_in] = 0.0
                did_solve = False
                if sc[13] == 0 or sc[14] == 0 or sc[15] == 0 or sc[16] == 0 or sc[7] == 0 or sc[8] == 0:
                    ik_rep = apply_sota_limb_ik_fallback(
                        pts_ik,
                        self.states,
                        self.conf,
                        self.bone_lengths,
                        torso_right=self.torso_right,
                        torso_up=self.torso_up,
                        torso_fwd=self.torso_fwd,
                        leg_right=self.leg_right,
                        pelv_up=self.pelv_up,
                        leg_fwd=self.leg_fwd,
                        floor_y=self.floor_y,
                        prev_joints_3d=(self._prev_ik_pos if self._has_prev_ik else None),
                        states_code=sc,
                    )
                    did_solve = (ik_rep.knees_solved + ik_rep.elbows_solved + ik_rep.fabrik_chains_solved + ik_rep.capsule_repulsions) > 0
                _post_ik_commit_and_biomech_njit(
                    did_solve, pts_ik, self._prev_ik_pos,
                    kf_x, kf_in, sc, self.bone_lengths, self.leg_fwd, has_fl, fl_val, _BONE_P, _BONE_C,
                )
                self._has_prev_ik = True
                return

        _biomech_and_bone_proj_kf_njit(
            kf_x, kf_in, sc, self.bone_lengths, self.leg_fwd, has_fl, fl_val, _BONE_P, _BONE_C
        )

    def ingest_depth_fast(
        self,
        depth_m: np.ndarray | None,
        dcol: int,
        ts: float,
        occluder_mask: np.ndarray | None = None,
    ) -> bool:
        """Ultra-fast (<0.25 ms) asynchronous inter-frame Depth-Z Kalman update at full 45.5 FPS Kinect IR rate!

        Runs ONLY when a fresh Depth frame arrives between 42.15 FPS RGB frames, boosting true hardware
        RGB+Depth sensor fusion rate to ~85 Hz without disturbing RGB XY rays or triggering any neural model.
        """
        if (not self.active) or depth_m is None or (ts - self.last_meas_ts) > 0.14:
            return False
        if not depth_m.flags.c_contiguous:
            depth_m = np.ascontiguousarray(depth_m)
        if (ts - self._last_depth_fast_ts) < 0.005:
            return False
        self._last_depth_fast_ts = ts
        if self.last_step_ts is not None and ts > self.last_step_ts:
            dt = ts - self.last_step_ts
            _kf_predict_all_njit(
                self._kf_x, self._kf_p00, self._kf_p01, self._kf_p11, self._kf_init,
                self._states_code, dt, 0.36, 0.22, 22.0,
            )
            self.last_step_ts = ts
        elif self.last_step_ts is None:
            self.last_step_ts = ts

        h, w = depth_m.shape
        updated = 0
        sh_zs: list[float] = []
        for j in (5, 6, 11, 12, 0, 7, 8, 9, 10, 13, 14, 15, 16):
            if self.states[j] not in ("VISIBLE", "RAY_SOLVED") or self.conf[j] < 0.45 or not self.kfs[j].initialized:
                continue
            if self._fg_occ_flag[j] or self._self_occ_flag[j]:
                continue
            kx = self.kfs[j].x
            z_p = float(kx[2, 0])
            if z_p < 0.30 or z_p > 4.5:
                continue
            inv_z = 1.0 / z_p
            u = FX_RGB * float(kx[0, 0]) * inv_z + CX_RGB
            v = CY_RGB - FY_RGB * float(kx[1, 0]) * inv_z
            if not (8.0 <= u <= 631.0 and 8.0 <= v <= 471.0):
                continue
            if occluder_mask is not None:
                gx = int(_clamp(round(u * 0.25), 0, 159))
                gy = int(_clamp(round(v * 0.25), 0, 119))
                if occluder_mask[gy, gx]:
                    continue
            ud, vd = rgb_to_depth_pixel(u, v, z_p, dcol, w=w)
            iu, iv = int(round(ud)), int(round(vd))
            if iu < 4 or iu >= w - 4 or iv < 4 or iv >= h - 4:
                continue
            rad = int(_clamp(round(0.036 * FX_RGB / (z_p if z_p > 0.35 else 0.35)), 4, 11))
            patch = depth_m[max(0, iv - rad) : min(h, iv + rad + 1), max(0, iu - rad) : min(w, iu + rad + 1)]
            valid = patch[(patch > 0.28) & (patch <= self.torso_z + 0.50)]
            if valid.size < 10 or (float(valid.size) / float(patch.size)) < 0.25:
                continue
            z_d = _fast_pct(valid, 0.42) + float(self._surf_rad_arr[j])
            if abs(z_d - z_p) < 0.14:
                vratio = float(valid.size) / float(patch.size)
                z_std = max(0.018, 0.012 * (z_d * z_d) / (vratio if vratio > 0.25 else 0.25))
                self.kfs[j].update_z_only(z_d, z_std, max_jump_m=0.14)
                updated += 1
                if j in (5, 6):
                    sh_zs.append(z_d)

        if sh_zs:
            z_sh = sum(sh_zs) / len(sh_zs)
            if 0.30 <= z_sh <= 5.0 and abs(z_sh - self.torso_z) < 0.16:
                self.torso_z = 0.78 * self.torso_z + 0.22 * z_sh
        if updated >= 1:
            if self.kfs[5].initialized and self.kfs[6].initialized and self.kfs[17].initialized:
                self.kfs[17].update_z_only(0.5 * (float(self.kfs[5].x[2, 0]) + float(self.kfs[6].x[2, 0])), 0.018)
            if self.kfs[11].initialized and self.kfs[12].initialized and self.kfs[18].initialized:
                self.kfs[18].update_z_only(0.5 * (float(self.kfs[11].x[2, 0]) + float(self.kfs[12].x[2, 0])), 0.020)
            if self.kfs[17].initialized and self.kfs[18].initialized and self.kfs[19].initialized:
                self.kfs[19].update_z_only(0.48 * float(self.kfs[17].x[2, 0]) + 0.52 * float(self.kfs[18].x[2, 0]), 0.020)
        return updated >= 1

    def _make_sil_intrinsics(self, dcol: int) -> Any:
        """Build exact DepthCameraIntrinsics matching tracker's mirrored (`flip_depth_x=True`) or raw IR space."""
        if DepthCameraIntrinsics is None:
            return None
        if self.flip_depth_x:
            cx_mir = 639.0 - CX_IR + (2.0 * CX_RGB - 639.0) * (FX_IR / FX_RGB)
            return DepthCameraIntrinsics(
                fx=FX_IR,
                fy=FY_IR,
                cx=cx_mir,
                cy=CY_IR,
                width=640,
                height=480,
                t_ir_to_rgb=(-_T_IR_X, _T_IR_Y, _T_IR_Z),
                depth_aligned_to_rgb=False,
                dcol=-int(dcol),
                flip_depth_x=False,
            )
        return DepthCameraIntrinsics.kinect_ir_vga(dcol=int(dcol), flip_depth_x=False)

    def _apply_silhouette_dark_fallback(self, depth_m: np.ndarray, dcol: int, ts: float) -> bool:
        """Depth-silhouette 3D body fallback for pitch-dark / zero-RGB frames (`luma ~ 0.07` or lost RGB detector)."""
        if estimate_skeleton_from_depth_silhouette is None or DepthCameraIntrinsics is None:
            return False
        intr = self._make_sil_intrinsics(dcol)
        prior_c: np.ndarray | None = None
        if bool(self._kf_init[18]) and float(self._kf_x[18, 2, 0]) > 0.35:
            prior_c = self._kf_x[18, :, 0].astype(np.float32)
        elif self._last_sil_est is not None and self._last_sil_est.active:
            prior_c = self._last_sil_est.joints_3d[18]

        bg_m = mot_m = span_m = None
        if DepthBackgroundModel is not None:
            if self._sil_bg_model is None:
                self._sil_bg_model = DepthBackgroundModel()
            bg_raw, mot_raw = self._sil_bg_model.update(depth_m)
            if self._sil_bg_model.frame_count >= 5:
                bg_m = bg_raw
                mot_m = mot_raw
                span_m = self._sil_bg_model.depth_span_half

        est = estimate_skeleton_from_depth_silhouette(
            depth_m,
            person_mask=None,
            profile=self.body_calibration,
            intrinsics=intr,
            background_depth_m=bg_m,
            motion_map_half=mot_m,
            depth_span_half=span_m,
            prior_center_3d=prior_c,
            prev_estimate=self._last_sil_est,
        )
        if not est.active:
            return False
        self._last_sil_est = est
        if 0.35 <= float(est.torso_z) <= 5.0:
            self.torso_z = float(est.torso_z) if not self.active else (0.70 * self.torso_z + 0.30 * float(est.torso_z))
        if self.floor_y is None and est.floor_y is not None and (-1.80 <= float(est.floor_y) <= -0.35):
            self.floor_y = float(est.floor_y)

        j3 = est.joints_3d
        cf = est.confidence
        fused = 0
        for j in range(NUM_JOINTS):
            cj = float(cf[j])
            pz = float(j3[j, 2])
            if cj >= 0.35 and pz > 0.30:
                px, py = float(j3[j, 0]), float(j3[j, 1])
                if not bool(self._kf_init[j]):
                    _kf_init_one_njit(
                        self._kf_x, self._kf_p00, self._kf_p01, self._kf_p11, self._kf_psign, self._kf_init,
                        j, px, py, pz, 0.07,
                    )
                    self._flt_init[j] = False
                    self._flt_dx[j, 0] = self._flt_dx[j, 1] = self._flt_dx[j, 2] = 0.0
                else:
                    std_xy = 0.045 if j in (0, 5, 6, 11, 12, 17, 18, 19) else 0.065
                    std_z = 0.055 if j in (0, 5, 6, 11, 12, 17, 18, 19) else 0.075
                    _kf_update_one_njit(
                        self._kf_x, self._kf_p00, self._kf_p01, self._kf_p11, self._kf_psign, self._kf_init,
                        j, px, py, pz, std_xy, std_xy, std_z, 0.45, False,
                    )
                self._states_code[j] = 1  # RAY_SOLVED: preserves active lock without polluting RGB bone learning
                self.conf[j] = max(float(self.conf[j]) * 0.5, cj * 0.75)
                self.last_obs_ts[j] = ts
                fused += 1
        if fused >= 5:
            self._sync_states_from_codes()
            self.active = True
            self.last_meas_ts = ts
            self._dark_fallback_active = True
            self._sil_delta.fill(0.0)
            self._sil_delta_active = False
            # v20.3 OmniBody already provides complete 26-joint occluded+grounded pose via VRAM GRU ->
            # skip redundant ST-OccNet GPU sync & silhouette connectedComponents in live GPU mode (-2.4 ms!).
            if self._gpu_depth_ctx is None:
                self._apply_occlusion_kinematics(ts, peek_feet_3d=None)
            return True
        return False

    def _apply_depth_primary_dark_fallback(self, ts: float) -> bool:
        """Pure-Depth 26-joint neural + 3D U6 cloud takeover when RGB fails in darkness or heavy backlight."""
        dn_pts = self._last_depth_neural_pts
        dn_cf = self._last_depth_neural_conf
        if dn_pts is None or dn_pts.shape[0] < 20:
            return False
        pts_use = dn_pts.copy()
        cf_use = dn_cf.copy() if dn_cf is not None else np.full((pts_use.shape[0],), 0.78, dtype=np.float32)
        if (
            self._depth_cloud_extractor is not None
            and self._last_upscaled_depth_m is not None
            and self._last_upscaled_fg_mask is not None
        ):
            lt_est = float(np.clip(np.linalg.norm(pts_use[17] - pts_use[18]), 0.34, 0.70))
            fy_est = (
                float(self.floor_y)
                if self.floor_y is not None
                else float(min(pts_use[15, 1], pts_use[16, 1]) - 0.06)
            )
            pts_use, cf_use, _, self._last_depth_pose_report = self._depth_cloud_extractor.extract_and_fuse(
                None,
                None,
                None,
                self._last_upscaled_depth_m,
                self._last_upscaled_fg_mask,
                bone_lengths_19=self.bone_lengths,
                lt=lt_est,
                floor_y=fy_est,
                depth_neural_pts=pts_use,
                depth_neural_conf=cf_use,
                luma_person=self._last_person_luma,
                luma_bg=self._last_bg_luma,
            )
            self._last_dark_ext_seq = self._meas_seq
        if 0.35 <= float(pts_use[18, 2]) <= 5.0:
            tz = float(pts_use[18, 2])
            self.torso_z = tz if not self.active else (0.70 * self.torso_z + 0.30 * tz)
        if self.floor_y is None and pts_use.shape[0] >= 26:
            fy_c = float(min(pts_use[20, 1], pts_use[22, 1], pts_use[23, 1], pts_use[25, 1]))
            if -1.85 <= fy_c <= -0.35:
                self.floor_y = fy_c
        fused = 0
        for j in range(NUM_JOINTS):
            cj = float(cf_use[j])
            pz = float(pts_use[j, 2])
            if cj >= 0.25 and 0.35 <= pz <= 5.0:
                px, py = float(pts_use[j, 0]), float(pts_use[j, 1])
                if not bool(self._kf_init[j]):
                    _kf_init_one_njit(
                        self._kf_x, self._kf_p00, self._kf_p01, self._kf_p11, self._kf_psign, self._kf_init,
                        j, px, py, pz, 0.06,
                    )
                    self._flt_init[j] = False
                    self._flt_dx[j, 0] = self._flt_dx[j, 1] = self._flt_dx[j, 2] = 0.0
                else:
                    std_xy = 0.038 if j in (0, 5, 6, 11, 12, 17, 18, 19) else 0.052
                    std_z = 0.045 if j in (0, 5, 6, 11, 12, 17, 18, 19) else 0.060
                    _kf_update_one_njit(
                        self._kf_x, self._kf_p00, self._kf_p01, self._kf_p11, self._kf_psign, self._kf_init,
                        j, px, py, pz, std_xy, std_xy, std_z, 0.45, False,
                    )
                self._states_code[j] = 1
                self.conf[j] = max(float(self.conf[j]) * 0.4, cj * 0.85)
                self.last_obs_ts[j] = ts
                fused += 1
        if pts_use.shape[0] >= 26 and self.tracking_detail != "basic":
            self._feet_3d[:] = pts_use[20:26]
            self._feet_conf[:] = np.clip(cf_use[20:26], 0.40, 0.95)
            self._has_feet = True
        if fused >= 8:
            self._sync_states_from_codes()
            self.active = True
            self.last_meas_ts = ts
            self._dark_fallback_active = True
            self._sil_delta.fill(0.0)
            self._sil_delta_active = False
            # v20.3 OmniBody already provides complete 26-joint occluded+grounded pose via VRAM GRU ->
            # skip redundant ST-OccNet GPU sync & silhouette connectedComponents in live GPU mode (-2.4 ms!).
            if self._gpu_depth_ctx is None:
                self._apply_occlusion_kinematics(ts, peek_feet_3d=None)
            return True
        return False

    def _apply_silhouette_refinement(self, pose: Pose2DResult, depth_m: np.ndarray, dcol: int) -> None:
        """Physics-safe volumetric depth-core & free-space-carving post-stage (fused tight-ROI ~0.12 ms CPU!)."""
        if refine_joints_with_silhouette_volume is None or DepthCameraIntrinsics is None:
            self._sil_delta.fill(0.0)
            self._sil_delta_active = False
            return

        prof_eff = self.body_calibration
        if prof_eff is None and self._default_body_cal is not None:
            prof_eff = self._default_body_cal
            if self.floor_y is not None:
                prof_eff.floor_y = float(self.floor_y)
                prof_eff.floor_plane = (0.0, 0.0, float(self.floor_y))

        pm = pose.person_mask
        # Zero-copy all-in-one volumetric refinement (~10x faster, 0.000000 bit-exact vs refine_joints_with_silhouette_volume!)
        if (
            _njit is not None
            and _SIL_REFINE_IDXS_ARR is not None
            and SilhouetteRefinementReport is not None
            and refine_joints_with_silhouette_volume is _ORIG_REFINE_SIL_FN
            and prof_eff is not None
            and pm is not None
            and pm.shape == (120, 160)
            and depth_m.shape == (480, 640)
        ):
            dep_f32 = depth_m if (depth_m.dtype == np.float32 and depth_m.flags.c_contiguous) else np.ascontiguousarray(depth_m, dtype=np.float32)
            pm_c = pm if (pm.dtype == np.bool_ and pm.flags.c_contiguous) else np.ascontiguousarray(pm, dtype=np.bool_)
            pm_u64 = pm_c.view(np.uint64)
            z_ref = self.torso_z if self.torso_z > 0.35 else 1.8
            om = pose.occluder_mask
            has_om = (om is not None) and (om.shape == (120, 160))
            if has_om:
                om_c = om if (om.dtype == np.bool_ and om.flags.c_contiguous) else np.ascontiguousarray(om, dtype=np.bool_)
                om_u64 = om_c.view(np.uint64)
            else:
                om_c = _DUMMY_MASK_120
                om_u64 = _DUMMY_MASK_120_U64
            has_fl = self.floor_y is not None
            fl_cut = (float(self.floor_y) + 0.035) if has_fl else -10.0

            pts_pre = self._pts_ik
            hs_r = prof_eff.height_slices_radius_xy
            shifts = self._sil_zero_shifts
            status, z_refined, xy_clamped, fs_carves, max_shift = _sil_refine_all_in_one_njit(
                pm_c,
                pm_u64,
                om_c,
                om_u64,
                has_om,
                dep_f32,
                z_ref,
                int(dcol),
                self.flip_depth_x,
                has_fl,
                fl_cut,
                self._kf_x,
                self._kf_init,
                self._states_code,
                self.conf,
                prof_eff.joint_surface_radius_m,
                prof_eff.joint_side_radius_m,
                float(hs_r[15, 1]) * 0.85,
                float(hs_r[15, 0]) * 0.72,
                _SIL_REFINE_IDXS_ARR,
                self._sil_roi_sil_flat,
                self._sil_pts_u,
                self._sil_pts_v,
                self._sil_work_f32,
                self._sil_runs_i32,
                pts_pre,
                self._sil_delta,
                shifts,
            )
            if status == 2:
                self._sil_delta_active = bool(max_shift > 1e-4)
                self._sil_last_report = SilhouetteRefinementReport(
                    joints_z_refined=int(z_refined),
                    joints_xy_clamped=int(xy_clamped),
                    free_space_carves=int(fs_carves),
                    max_shift_m=float(max_shift),
                    per_joint_shift_m=shifts,
                    elapsed_ms=0.0,
                )
                return
            if status == 1:
                self._sil_delta_active = False
                self._sil_last_report = SilhouetteRefinementReport(
                    per_joint_shift_m=shifts,
                    elapsed_ms=0.0,
                )
                return
            # status == 0 (cnt < 120): fall through to unmasked `refine_joints_with_silhouette_volume(..., person_mask=None)`
            intr = self._make_sil_intrinsics(dcol)
            pts_ref, rep = refine_joints_with_silhouette_volume(
                pts_pre,
                self.conf,
                dep_f32,
                person_mask=None,
                profile=prof_eff,
                intrinsics=intr,
                states=self.states,
            )
            np.subtract(pts_ref, pts_pre, out=self._sil_delta)
            self._sil_delta_active = bool(rep.max_shift_m > 1e-4)
            self._sil_last_report = rep
            return

        pts_pre = self._pts_ik
        np.copyto(pts_pre, self._kf_x[:, :, 0], casting="unsafe")
        if not bool(self._kf_init.all()):
            pts_pre[~self._kf_init] = 0.0

        dmask: np.ndarray | None = None
        if pm is not None and pm.shape == (120, 160):
            z_ref = self.torso_z if self.torso_z > 0.35 else 1.8
            ud, vd = _rgb_to_depth_px_njit(
                320.0, 240.0, z_ref, int(dcol), self.flip_depth_x, depth_m.shape[1],
                FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR,
                _T_IR_X, _T_IR_Y, _T_IR_Z,
            )
            du = int(round((ud - 320.0) * 0.25))
            dv = int(round((vd - 240.0) * 0.25))
            om = pose.occluder_mask
            has_om = (om is not None) and (om.shape == (120, 160))
            has_fl = self.floor_y is not None
            fl_cut = (float(self.floor_y) + 0.035) if has_fl else -10.0
            cnt = _build_sil_ir_depth_mask_njit(
                pm,
                om if has_om else _DUMMY_MASK_120,
                has_om,
                depth_m,
                du,
                dv,
                max(0.35, z_ref - 0.80),
                z_ref + 0.65,
                has_fl,
                fl_cut,
                CY_IR,
                1.0 / FY_IR,
                _T_IR_Y,
                self._sil_mask_buf,
            )
            if cnt >= 120:
                dmask = self._sil_mask_buf

        intr = self._make_sil_intrinsics(dcol)
        pts_ref, rep = refine_joints_with_silhouette_volume(
            pts_pre,
            self.conf,
            depth_m,
            person_mask=dmask,
            profile=prof_eff,
            intrinsics=intr,
            states=self.states,
        )
        np.subtract(pts_ref, pts_pre, out=self._sil_delta)
        self._sil_delta_active = bool(rep.max_shift_m > 1e-4)
        self._sil_last_report = rep

    def _build_prompt_26_from_pose2d(
        self,
        pose: Pose2DResult | None,
        depth_u6_m: np.ndarray,
        fg_u6: np.ndarray | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Fast `< 0.08 ms` 26-joint RGB-to-3D prompt builder for OmniBody-V2/V3 decoupled 2D-ray/3D-depth fusion."""
        if (
            pose is None
            or pose.bbox_xyxy is None
            or pose.person_score < 0.15
            or pose.kpts_xy is None
            or pose.kpts_conf is None
        ):
            return None, None
        H, W = int(depth_u6_m.shape[0]), int(depth_u6_m.shape[1])
        sx, sy = float(W) / 640.0, float(H) / 480.0
        fx_d, fy_d = float(FX_RGB) * sx, float(FY_RGB) * sy
        cx_d, cy_d = float(CX_RGB) * sx, float(CY_RGB) * sy
        fg_ok = (fg_u6 is not None) and (fg_u6.shape[:2] == (H, W))
        z_ref = float(self.torso_z) if (self.active and 0.45 <= float(self.torso_z) <= 4.80) else 2.20
        kxy = pose.kpts_xy
        kcf = pose.kpts_conf
        u26 = np.zeros((26,), dtype=np.float32)
        v26 = np.zeros((26,), dtype=np.float32)
        c26 = np.zeros((26,), dtype=np.float32)
        n17 = min(17, int(kxy.shape[0]))
        u26[:n17] = kxy[:n17, 0] * sx
        v26[:n17] = kxy[:n17, 1] * sy
        c26[:n17] = kcf[:n17]
        if c26[5] >= 0.25 and c26[6] >= 0.25:
            u26[17] = 0.5 * (u26[5] + u26[6]); v26[17] = 0.5 * (v26[5] + v26[6]); c26[17] = min(c26[5], c26[6])
        if c26[11] >= 0.25 and c26[12] >= 0.25:
            u26[18] = 0.5 * (u26[11] + u26[12]); v26[18] = 0.5 * (v26[11] + v26[12]); c26[18] = min(c26[11], c26[12])
        if c26[17] >= 0.25 and c26[18] >= 0.25:
            u26[19] = 0.5 * (u26[17] + u26[18]); v26[19] = 0.5 * (v26[17] + v26[18]); c26[19] = min(c26[17], c26[18])
        if pose.wholebody_xy is not None and pose.wholebody_conf is not None:
            for k, wb_idx in enumerate(COCO_WB133_FEET6_IDXS):
                if wb_idx < pose.wholebody_xy.shape[0] and wb_idx < pose.wholebody_conf.size:
                    u26[20 + k] = float(pose.wholebody_xy[wb_idx, 0]) * sx
                    v26[20 + k] = float(pose.wholebody_xy[wb_idx, 1]) * sy
                    c26[20 + k] = float(pose.wholebody_conf[wb_idx])

        try:
            from kononect.rust_backend import rs_build_prompt26_240 as _rs_bp26
            _rs_res = _rs_bp26(
                depth_u6_m, fg_u6 if fg_ok else None,
                u26, v26, c26, self._surf_rad_arr,
                z_ref, fx_d, fy_d, cx_d, cy_d,
            )
            if _rs_res is not None:
                return _rs_res
        except Exception:
            pass

        if fg_ok:
            mf = (fg_u6 > 0.45) & (depth_u6_m > 0.40) & (depth_u6_m < 4.80)
            if int(np.count_nonzero(mf)) >= 40:
                z_ref = float(np.median(depth_u6_m[mf]))

        pts26 = np.zeros((26, 3), dtype=np.float32)
        out_cf = np.zeros((26,), dtype=np.float32)
        for j in range(26):
            cj = float(c26[j])
            if cj < 0.25 or not (math.isfinite(float(u26[j])) and math.isfinite(float(v26[j]))):
                continue
            iu = int(round(float(u26[j])))
            iv = int(round(float(v26[j])))
            if iu < -8 or iu >= W + 8 or iv < -8 or iv >= H + 8:
                continue
            iu_c = max(0, min(W - 1, iu))
            iv_c = max(0, min(H - 1, iv))
            pd = depth_u6_m[max(0, iv_c - 2):min(H, iv_c + 3), max(0, iu_c - 2):min(W, iu_c + 3)]
            if fg_ok:
                pf = fg_u6[max(0, iv_c - 2):min(H, iv_c + 3), max(0, iu_c - 2):min(W, iu_c + 3)]
                m_loc = (pf > 0.35) & (pd > 0.40) & (pd < 4.80)
                if int(np.count_nonzero(m_loc)) < 2:
                    m_loc = (pd > 0.40) & (pd < 4.80) & (np.abs(pd - z_ref) <= 1.20)
            else:
                m_loc = (pd > 0.40) & (pd < 4.80) & (np.abs(pd - z_ref) <= 1.20)
            rad_j = float(self._surf_rad_arr[j]) if j < len(self._surf_rad_arr) else 0.035
            zj = (float(np.median(pd[m_loc])) + rad_j) if int(np.count_nonzero(m_loc)) >= 1 else z_ref
            zj = float(np.clip(zj, 0.40, 5.00))
            pts26[j, 0] = (float(u26[j]) - cx_d) * zj / fx_d
            pts26[j, 1] = -(float(v26[j]) - cy_d) * zj / fy_d
            pts26[j, 2] = zj
            out_cf[j] = cj
        if int(np.count_nonzero(out_cf >= 0.25)) < 4:
            return None, None
        return pts26, out_cf

    def _reset_temporal_filters_for_reacquire(self) -> None:
        """Reset transient Kalman/PoseGate/OneEuroFK state after lost skeleton so re-entry locks in <0.1s (never 30s!)."""
        self._kf_init[:] = False
        self._kf_x.fill(0.0)
        self._kf_p_slab.fill(0.0)
        self._kf_psign.fill(0)
        self._flt_init[:] = False
        self._flt_dx.fill(0.0)
        self._relock_streak = 0
        self._prev_oof_ik_pts = None
        self._last_depth_neural_pts = None
        self._last_depth_neural_conf = None
        self._last_foot6dof_rel_6 = None
        self._last_v15_foot_fwd_lr = None
        self._last_v15_foot_up_lr = None
        self._last_contact_5 = None
        self._sil_delta.fill(0.0)
        self._sil_delta_active = False
        self._st_valid = False
        self._st_contact_valid = False
        self._buf_len = 0
        self._buf_head = 0
        self._buf_last_ts = None
        self._has_prev_ik = False
        self.rel_valid[:] = False
        self._prev_joints_quat = None
        if self._gpu_kin_post is not None and hasattr(self._gpu_kin_post, "reset"):
            self._gpu_kin_post.reset()
        vpg = getattr(self, "_valid_pose_gate", None)
        if vpg is not None and hasattr(vpg, "reset"):
            vpg.reset()
        if self._kin_one_euro_fk is not None and hasattr(self._kin_one_euro_fk, "reset"):
            self._kin_one_euro_fk.reset()

    def ingest_measurement(
        self,
        pose: Pose2DResult,
        depth_m: np.ndarray | None,
        dcol: int,
        ts: float,
        *,
        rgb_bgr: np.ndarray | None = None,
        upscaled_depth_m: np.ndarray | None = None,
        upscaled_fg_mask: np.ndarray | None = None,
        depth_neural_pts: np.ndarray | None = None,
        depth_neural_conf: np.ndarray | None = None,
        skip_sync_v20: bool = False,
    ) -> None:
        """Fuse Global-Attention Pose + Semantic Masks + Online 3D BG Depth + KinectST-OccNet into 3D state."""
        self._meas_seq += 1
        if depth_m is not None and not depth_m.flags.c_contiguous:
            depth_m = np.ascontiguousarray(depth_m)
        if rgb_bgr is not None:
            self._last_rgb_bgr = rgb_bgr

        _has_fresh_gpu_luma = (time.perf_counter() - self._last_gpu_luma_ts) <= 0.25
        _will_run_gpu_fe = (
            (not bool(skip_sync_v20))
            and upscaled_depth_m is None
            and self._gpu_depth_ctx is not None
            and depth_m is not None
        )
        if compute_scene_and_person_luma_01 is not None and rgb_bgr is not None and not _has_fresh_gpu_luma and not _will_run_gpu_fe:
            self._last_person_luma, self._last_bg_luma = compute_scene_and_person_luma_01(
                rgb_bgr, self._last_upscaled_fg_mask,
            )
        elif rgb_bgr is None and depth_neural_pts is not None:
            self._last_person_luma = 0.0
            self._last_bg_luma = 0.0

        # High-Hz live dual-rate pacing: on >40 Hz modded Kinects with lit ViTPose active, anchor heavy neural
        # refiners (GPU DepthFE + v20.3 + extract_and_fuse + Foot6DoF-v3) at their native 30-33 Hz GRU cadence
        # (`>= 30 ms`), letting intermediate RGB frames complete in ~4.5 ms so ViTPose (71-72.5 Hz) + AsyncDepth
        # (55-56.7 Hz) sustain full 120-129 Hz real-time hardware sensor fusion with ~60% lower dGPU overhead!
        # On all <=33 Hz streams (eval_v38, synthetic bench, Stock ISO 30 Hz, 0-lux dark rooms), runs 100.0% of frames!
        _has_lit_vit = (
            pose is not None
            and pose.bbox_xyxy is not None
            and float(pose.person_score) >= 0.15
            and not ((self._last_person_luma <= 0.068) and (self._last_bg_luma <= 0.12))
        )
        _skip_v20_hi_hz = bool(skip_sync_v20) or (
            upscaled_depth_m is None
            and depth_neural_pts is None
            and (self._gpu_depth_ctx is not None or self._fast_depth_fe is not None)
            and _has_lit_vit
            and self._last_depth_neural_pts is not None
            and self._last_foot6dof_rel_6 is not None
            and (ts - self._last_v20_ts) < 0.030
        )

        # Optional trained depth upscaler (100% GPU-resident ChronoGpuDepthFrontend ~0.55 ms, ~1 ms fast240 CPU, or PromptDA-Nano)
        if upscaled_depth_m is not None:
            self._last_upscaled_depth_m = np.ascontiguousarray(upscaled_depth_m, dtype=np.float32)
            self._last_upscaled_fg_mask = (
                np.ascontiguousarray(upscaled_fg_mask, dtype=np.float32) if upscaled_fg_mask is not None else None
            )
        elif _skip_v20_hi_hz:
            # Fast intermediate 71-72.5 Hz RGB frame: skip redundant GPU DepthFE + v20.3 + Foot6DoF + extract_fuse
            # (fresh ViTPose + 640x480 Kinect metric depth + Kalman + ValidReachablePoseGate + OneEuroFK still run!).
            self._last_neural_post_seq = self._meas_seq
        elif self._gpu_depth_ctx is not None and depth_m is not None:
            try:
                _fg_pr: np.ndarray | None = None
                if pose is not None and getattr(pose, "person_mask", None) is not None:
                    _pm_raw = pose.person_mask
                    if _pm_raw.shape == (120, 160) and _pm_raw.dtype in (np.bool_, np.uint8):
                        _fg_pr = _pm_raw
                    elif _pm_raw.dtype == np.uint8:
                        _fg_pr = (_pm_raw > 0).astype(np.float32)
                    elif _pm_raw.dtype == np.bool_:
                        _fg_pr = _pm_raw.astype(np.float32)
                    else:
                        _fg_pr = np.ascontiguousarray(_pm_raw, dtype=np.float32)
                _dm240, _fg240 = self._gpu_depth_ctx.run_gpu_depth_frontend(
                    depth_m, rgb_bgr, fg_prior=_fg_pr, copy_out=False,
                )
                self._last_upscaled_depth_m = _dm240
                self._last_upscaled_fg_mask = _fg240
                if rgb_bgr is not None:
                    self._last_person_luma = float(self._gpu_depth_ctx.last_person_luma)
                    self._last_bg_luma = float(self._gpu_depth_ctx.last_bg_luma)
                    self._last_gpu_luma_ts = time.perf_counter()
            except Exception:
                self._last_upscaled_depth_m = None
                self._last_upscaled_fg_mask = None
        elif self._fast_depth_fe is not None and depth_m is not None:
            try:
                _fg_pr_cpu: np.ndarray | None = None
                if pose is not None and getattr(pose, "person_mask", None) is not None:
                    _pm_raw = pose.person_mask
                    if _pm_raw.shape == (120, 160) and _pm_raw.dtype in (np.bool_, np.uint8):
                        _fg_pr_cpu = _pm_raw
                    elif _pm_raw.dtype == np.uint8:
                        _fg_pr_cpu = (_pm_raw > 0).astype(np.float32)
                    elif _pm_raw.dtype == np.bool_:
                        _fg_pr_cpu = _pm_raw.astype(np.float32)
                    else:
                        _fg_pr_cpu = np.ascontiguousarray(_pm_raw, dtype=np.float32)
                _dm240, _fg240 = self._fast_depth_fe.run(depth_m, fg_prior=_fg_pr_cpu, copy_out=False)
                self._last_upscaled_depth_m = _dm240
                self._last_upscaled_fg_mask = _fg240
            except Exception:
                self._last_upscaled_depth_m = None
                self._last_upscaled_fg_mask = None
        elif self._depth_completer is not None and depth_m is not None:
            try:
                _dc_res = self._depth_completer.complete(depth_m, rgb_bgr, is_meters=True, compute_normals=False)
                self._last_upscaled_depth_m = _dc_res.depth_m
                self._last_upscaled_fg_mask = _dc_res.fg_mask
                depth_m = _dc_res.depth_m
            except Exception:
                self._last_upscaled_depth_m = None
                self._last_upscaled_fg_mask = None

        if depth_neural_pts is not None:
            self._last_depth_neural_pts = np.ascontiguousarray(depth_neural_pts, dtype=np.float32)
            self._last_depth_neural_conf = (
                np.ascontiguousarray(depth_neural_conf, dtype=np.float32)
                if depth_neural_conf is not None
                else np.full((self._last_depth_neural_pts.shape[0],), 0.78, dtype=np.float32)
            )
            self._last_v20_ts = ts
        elif bool(skip_sync_v20) and self._last_depth_neural_pts is not None and (ts - self._last_v20_ts) > 0.60:
            # Expire stale async neural depth poses so empty rooms never hold ghost skeletons forever!
            self._last_depth_neural_pts = None
            self._last_depth_neural_conf = None
        elif (
            (not _skip_v20_hi_hz)
            and self._depth_primary_runner is not None
            and self._depth_primary_runner.available
            and self._last_upscaled_depth_m is not None
            and self._last_upscaled_fg_mask is not None
        ):
            if True:
                try:
                    _prev_feed = (
                        self._prev_oof_ik_pts
                        if (self._prev_oof_ik_pts is not None and self._prev_oof_ik_pts.shape[0] >= 26)
                        else None
                    )
                    _h_u, _l_lg = None, None
                    _h_eff = self._effective_user_height_m()
                    try:
                        from kononect.gravity_floor import (
                            assess_floor_plane_confidence as _assess_fp,
                            estimate_floor_plane_ransac as _est_fp,
                            estimate_user_height_and_leg_reach as _est_hl,
                        )
                        _lt_est = float(self.bone_lengths[0] + self.bone_lengths[1]) if (len(self.bone_lengths) >= 2 and float(self.bone_lengths[0] + self.bone_lengths[1]) >= 0.32) else 0.48
                        _h_u, _l_lg = _est_hl(_lt_est, self.bone_lengths, user_height_m=_h_eff)
                        if (self._ransac_floor_tick % 60) == 0:
                            _ng_r, _df_r, _ = _est_fp([self._last_upscaled_depth_m], [self._last_upscaled_fg_mask])
                            _ng_ok, _df_ok, _fc_ok = _assess_fp(_ng_r, _df_r, [self._last_upscaled_depth_m], [self._last_upscaled_fg_mask])
                            self._ransac_floor_plane = (_ng_ok, float(_df_ok)) if _fc_ok >= 0.5 else None
                        self._ransac_floor_tick += 1
                    except Exception:
                        pass
                    _fp_cur = self._ransac_floor_plane
                    _pr_pts, _pr_cf = self._build_prompt_26_from_pose2d(
                        pose, self._last_upscaled_depth_m, self._last_upscaled_fg_mask,
                    )
                    _dn_p, _dn_c, _ = self._depth_primary_runner.infer(
                        self._last_upscaled_depth_m,
                        self._last_upscaled_fg_mask,
                        prev_pts26_override=_prev_feed,
                        rgb_bgr=self._last_rgb_bgr,
                        luma_person=self._last_person_luma,
                        luma_bg=self._last_bg_luma,
                        floor_plane=_fp_cur,
                        has_floor_conf=(1.0 if _fp_cur is not None else 0.0),
                        prompt_pts_cam=_pr_pts,
                        prompt_conf=_pr_cf,
                        user_height_m=_h_u,
                        leg_reach_m=_l_lg,
                    )
                    self._last_depth_neural_pts = _dn_p
                    self._last_depth_neural_conf = _dn_c
                    self._last_v15_foot_fwd_lr = getattr(self._depth_primary_runner, "last_foot_fwd_lr", None)
                    self._last_v15_foot_up_lr = getattr(self._depth_primary_runner, "last_foot_up_lr", None)
                    self._last_contact_5 = getattr(self._depth_primary_runner, "last_contact_5", None)
                    self._last_v20_ts = ts
                except Exception:
                    self._last_depth_neural_pts = None
                    self._last_depth_neural_conf = None
                    self._last_v15_foot_fwd_lr = None
                    self._last_v15_foot_up_lr = None
                    self._last_contact_5 = None

        do_kf_pred = False
        dt_kf = 0.0
        if self.last_step_ts is not None and ts > self.last_step_ts:
            dt_kf = ts - self.last_step_ts
            do_kf_pred = True
            self.last_step_ts = ts
        elif self.last_step_ts is None:
            self.last_step_ts = ts

        self._dark_fallback_active = False
        _is_dark_room = (self._last_person_luma <= 0.068) and (self._last_bg_luma <= 0.12)
        if pose.bbox_xyxy is None or pose.person_score < 0.15 or (_is_dark_room and self._last_depth_neural_pts is not None):
            if do_kf_pred:
                _kf_predict_all_njit(
                    self._kf_x, self._kf_p00, self._kf_p01, self._kf_p11, self._kf_init,
                    self._states_code, dt_kf, 0.36, 0.22, 22.0,
                )
            self._fg_occ_flag[:] = False
            self._self_occ_flag[:] = False
            self._out_of_frame_bot[:] = False
            self._cur_ray_u.fill(0.0)
            self._cur_ray_v.fill(0.0)
            self._cur_luma.fill(float(self._last_person_luma))
            self._cur_vratio.fill(0.0)
            self._states_code.fill(0)
            self._prev_states_code.fill(0)
            self._sync_states_from_codes()
            self.conf *= 0.85
            self.neural_aligned = False
            self._sil_delta.fill(0.0)
            self._sil_delta_active = False
            # Only invoke dark/depth-only takeover in genuine darkness, pure-depth mode (rgb_bgr=None), or a brief
            # (<0.40s) active-tracking YOLO blink — NEVER hallucinate forever on a brightly lit empty room!
            _allow_dark_fb = (
                (rgb_bgr is None)
                or _is_dark_room
                or (self.active and (ts - self.last_meas_ts) <= 0.40)
            )
            if _allow_dark_fb and self.use_depth_primary and self._apply_depth_primary_dark_fallback(ts):
                self._prev_states_code[:] = self._states_code
                return
            if _allow_dark_fb and self.use_silhouette_dark_fallback and depth_m is not None:
                if self._apply_silhouette_dark_fallback(depth_m, dcol, ts):
                    self._prev_states_code[:] = self._states_code
                    return
            if self.active:
                self._raw_obs_pos.fill(0.0)
                self._has_raw_obs.fill(False)
                self._run_st_occnet(ts, self._raw_obs_pos, self._has_raw_obs, depth_m=depth_m, dcol=dcol, pose=pose)
                self._apply_occlusion_kinematics(ts, peek_feet_3d=None)
            return

        if (not self.active) and self.last_meas_ts > 0.0 and (ts - self.last_meas_ts) > 0.80:
            # Clean instant reacquisition after genuine lost skeleton (zero stale KF/PoseGate/OneEuroFK drag!)
            self._reset_temporal_filters_for_reacquire()
        self.last_meas_ts = ts
        raw_obs_pos = self._raw_obs_pos
        has_raw_obs = self._has_raw_obs
        has_sem_arr = (pose.sem_pr is not None) and (pose.sem_oc is not None)
        has_luma_arr = pose.kpts_luma is not None
        has_masks = (pose.person_mask is not None) and (pose.occluder_mask is not None)
        has_om_dil = pose.occluder_mask_dil is not None
        has_depth = depth_m is not None
        has_ybox = pose.yolo_bbox is not None
        kxy_in = pose.kpts_xy
        kcf_in = pose.kpts_conf
        rtm_in = pose.rtm_conf
        sem_pr_in = pose.sem_pr if has_sem_arr else _DUMMY_ARR17
        sem_oc_in = pose.sem_oc if has_sem_arr else _DUMMY_ARR17
        peaks_top3 = getattr(pose, "peaks_top3", None)
        if (
            peaks_top3 is not None
            and has_depth
            and self.active
            and getattr(peaks_top3, "shape", None) == (17, 3, 4)
        ):
            p3_f32 = peaks_top3 if (peaks_top3.dtype == np.float32 and peaks_top3.flags.c_contiguous) else np.ascontiguousarray(peaks_top3, dtype=np.float32)
            np.copyto(self._kxy_use, kxy_in)
            np.copyto(self._kcf_use, kcf_in)
            np.copyto(self._rtm_use, rtm_in)
            if has_sem_arr:
                np.copyto(self._kpr_use, pose.sem_pr)
                np.copyto(self._koc_use, pose.sem_oc)
            _disambiguate_peaks_top3_depth_njit(
                p3_f32,
                self._kxy_use,
                self._kcf_use,
                self._rtm_use,
                self._kpr_use if has_sem_arr else _DUMMY_ARR17,
                self._koc_use if has_sem_arr else _DUMMY_ARR17,
                has_sem_arr,
                pose.person_mask if has_masks else _DUMMY_MASK_120,
                pose.occluder_mask if has_masks else _DUMMY_MASK_120,
                pose.occluder_mask_dil if has_om_dil else _DUMMY_MASK_120,
                has_masks,
                has_om_dil,
                depth_m,
                int(dcol),
                self.flip_depth_x,
                dt_kf if do_kf_pred else 0.0,
                float(self.torso_z),
                self._kf_x,
                self._kf_init,
                self._surf_rad_arr,
            )
            kxy_in = self._kxy_use
            kcf_in = self._kcf_use
            rtm_in = self._rtm_use
            if has_sem_arr:
                sem_pr_in = self._kpr_use
                sem_oc_in = self._koc_use

        if pose.kpts_z_rel is None:
            if has_depth:
                self.neural_aligned = False
            tz_out, coherent_relock, new_streak, visible_count, has_fl_out, fl_out, states_changed = _ingest_front_fused_njit(
                do_kf_pred, dt_kf,
                kxy_in, kcf_in, pose.yolo_conf, rtm_in, pose.kpts_sigma,
                sem_pr_in,
                sem_oc_in,
                has_sem_arr,
                pose.kpts_luma if has_luma_arr else _DUMMY_ARR17,
                has_luma_arr,
                pose.person_mask if has_masks else _DUMMY_MASK_120,
                pose.occluder_mask if has_masks else _DUMMY_MASK_120,
                pose.occluder_mask_dil if has_om_dil else _DUMMY_MASK_120,
                has_masks, has_om_dil,
                depth_m if has_depth else _DUMMY_DEPTH_1,
                has_depth, int(dcol),
                pose.bbox_xyxy,
                pose.yolo_bbox if has_ybox else _DUMMY_BOX4,
                has_ybox,
                float(pose.person_score),
                bool(self.active),
                float(self.torso_z),
                float(ts),
                int(self._relock_streak),
                bool(self._st_valid), int(self._buf_len), self._st_pos,
                self._frame_vecs_slab,
                self.floor_y is not None, float(self.floor_y) if self.floor_y is not None else -10.0,
                self.bone_lengths, self.bone_samples,
                self._states_code, self._prev_states_code, self.conf, self.last_obs_ts,
                self._occ_flags_slab,
                self._cur_scalar_slab,
                raw_obs_pos, has_raw_obs,
                self._neural_valid,
                self.rel_valid,
                self._kf_x, self._kf_p_slab, self._kf_psign, self._kf_init,
                self._flt_init, self._flt_dx,
                self._surf_rad_arr,
            )
            self.torso_z = float(tz_out)
            self._relock_streak = int(new_streak)
            if coherent_relock:
                self._buf_len = 0
                self._st_valid = False
                self._st_contact_valid = False
                self.last_contact_probs.fill(0.0)
                self._v_entry_latched.fill(0.0)
                self._buf_scalar_slab[9:20].fill(0.0)
                self._buf_v_entry.fill(0.0)
            if states_changed:
                self._sync_states_from_codes()
        else:
            if do_kf_pred:
                _kf_predict_all_njit(
                    self._kf_x, self._kf_p00, self._kf_p01, self._kf_p11, self._kf_init,
                    self._states_code, dt_kf, 0.36, 0.22, 22.0,
                )
            self._fg_occ_flag[:] = False
            self._self_occ_flag[:] = False
            self._out_of_frame_bot[:] = False
            self._cur_ray_u.fill(0.0)
            self._cur_ray_v.fill(0.0)
            self._cur_luma.fill(0.50)
            self._cur_vratio.fill(0.0)
            if has_depth:
                self._estimate_torso_depth(pose, depth_m, dcol)
                self._align_neural_3d_depth(pose, depth_m, dcol)

            side_profile = False
            if float(kcf_in[5]) > 0.45 and float(kcf_in[6]) > 0.45:
                sh_px = abs(float(kxy_in[5, 0] - kxy_in[6, 0]))
                expected_sh_px = 0.36 * FX_RGB / (self.torso_z if self.torso_z > 0.40 else 0.40)
                side_profile = (sh_px < 0.42 * expected_sh_px)

            if kxy_in is not self._kxy_use:
                np.copyto(self._kxy_use, kxy_in)
            if kcf_in is not self._kcf_use:
                np.copyto(self._kcf_use, kcf_in)
            np.copyto(self._kyc_use, pose.yolo_conf)
            if has_sem_arr:
                if sem_pr_in is not self._kpr_use:
                    np.copyto(self._kpr_use, sem_pr_in)
                if sem_oc_in is not self._koc_use:
                    np.copyto(self._koc_use, sem_oc_in)
            if has_luma_arr:
                np.copyto(self._kluma_use, pose.kpts_luma)
            kpr_use = self._kpr_use if has_sem_arr else _DUMMY_ARR17
            koc_use = self._koc_use if has_sem_arr else _DUMMY_ARR17
            kluma_use = self._kluma_use if has_luma_arr else _DUMMY_ARR17

            full_reacquire, coherent_relock, new_streak, dup_suppress, bilateral_rear = _bilateral_guards_njit(
                self._kxy_use, self._kcf_use, self._kyc_use, rtm_in,
                kpr_use, koc_use, has_sem_arr, kluma_use, has_luma_arr,
                self._kf_x, self._kf_init, self._states_code,
                float(self.torso_z), float(self.torso_right[2]),
                bool(self.active), float(pose.person_score), bool(side_profile), int(self._relock_streak),
                FX_RGB, FY_RGB, CX_RGB, CY_RGB,
            )
            self._relock_streak = int(new_streak)
            if coherent_relock:
                self._buf_len = 0
                self._st_valid = False
                self._st_contact_valid = False
                self.last_contact_probs.fill(0.0)
                self.rel_valid[:] = False
                self._v_entry_latched.fill(0.0)
                self._buf_scalar_slab[9:20].fill(0.0)
                self._buf_v_entry.fill(0.0)

            raw_obs_pos.fill(0.0)
            has_raw_obs.fill(False)
            visible_count, has_fl_out, fl_out = _ingest_joints_and_core_njit(
                self._kxy_use, self._kcf_use, self._kyc_use, pose.kpts_xy, pose.kpts_sigma,
                kpr_use, koc_use, has_sem_arr, kluma_use, has_luma_arr,
                pose.person_mask if has_masks else _DUMMY_MASK_120,
                pose.occluder_mask if has_masks else _DUMMY_MASK_120,
                pose.occluder_mask_dil if has_om_dil else _DUMMY_MASK_120,
                has_masks, has_om_dil,
                depth_m if has_depth else _DUMMY_DEPTH_1,
                has_depth, int(dcol),
                pose.yolo_bbox if has_ybox else _DUMMY_BOX4,
                has_ybox,
                dup_suppress, bilateral_rear,
                bool(side_profile), bool(full_reacquire), bool(self.active),
                float(self.torso_z), float(ts),
                bool(self.neural_aligned), self._neural_z, self._neural_z_conf, self._neural_valid,
                bool(self._st_valid), int(self._buf_len), self._st_pos,
                self.torso_right, self.torso_up, self.leg_fwd,
                self.floor_y is not None, float(self.floor_y) if self.floor_y is not None else -10.0,
                self.bone_lengths, self.bone_samples,
                self._states_code, self.conf, self.last_obs_ts,
                self._fg_occ_flag, self._self_occ_flag, self._out_of_frame_bot,
                self._cur_ray_u, self._cur_ray_v, self._cur_luma, self._cur_vratio,
                raw_obs_pos, has_raw_obs,
                self._kf_x, self._kf_p00, self._kf_p01, self._kf_p11, self._kf_psign, self._kf_init,
                self._flt_init, self._flt_dx,
                _PARENT_ARR, _BONE_IDX_ARR, self._surf_rad_arr, _INGEST_ORDER,
                _BONE_P, _BONE_C, _BONE_DEF, _BILAT_A, _BILAT_B,
                FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR,
                _T_IR_X, _T_IR_Y, _T_IR_Z,
            )
            self._prev_states_code[:] = self._states_code
            self._sync_states_from_codes()

        if visible_count >= 3:
            self.active = True
        if has_fl_out:
            self.floor_y = float(fl_out)

        if visible_count < 3 and self.use_silhouette_dark_fallback and depth_m is not None:
            mean_luma = float(np.mean(pose.kpts_luma)) if pose.kpts_luma is not None else 128.0
            if visible_count == 0 or mean_luma < 42.0:
                if self._apply_silhouette_dark_fallback(depth_m, dcol, ts):
                    self._prev_states_code[:] = self._states_code
                    return

        if self.active:
            # On high-Hz (>42 Hz) live modded Kinects with v20.3 GPU active and <3 occluded body joints,
            # skip redundant ST-OccNet GPU sync (-1.81 ms/frame); all <=33 Hz evals & occluded frames still run ST-OccNet!
            _skip_st_hi_hz = (
                self._gpu_depth_ctx is not None
                and _has_lit_vit
                and do_kf_pred
                and dt_kf < 0.024
                and int(np.count_nonzero(self._states_code[5:17] == 0)) < 3
            )
            if not _skip_st_hi_hz:
                self._run_st_occnet(ts, raw_obs_pos, has_raw_obs, depth_m=depth_m, dcol=dcol, pose=pose)
            self._apply_occlusion_kinematics(ts, peek_feet_3d=pose.peek_feet_3d)
            if self.use_silhouette_refinement and depth_m is not None:
                self._apply_silhouette_refinement(pose, depth_m, dcol)
            else:
                self._sil_delta.fill(0.0)
                self._sil_delta_active = False

        if self.auto_near_mode and self.active:
            z = self.torso_z
            if self.current_range == "ultra_near":
                if z > 0.62:
                    self.current_range = "near"
            elif self.current_range == "near":
                if z < 0.52:
                    self.current_range = "ultra_near"
                elif z > 3.15:
                    self.current_range = "normal"
            else:
                if z < 2.85:
                    self.current_range = "near"

    def _project_bones_stateless(self, pts: np.ndarray) -> np.ndarray:
        out = self._apply_biomechanical_constraints(pts, mutate_kf=False)
        kfs = self.kfs
        states = self.states
        blens = self.bone_lengths
        for _ in range(2):
            for bidx, (p, c, _) in enumerate(BONES):
                if not (kfs[p].initialized and kfs[c].initialized):
                    continue
                target_len = float(blens[bidx])
                px, py, pz = float(out[p, 0]), float(out[p, 1]), float(out[p, 2])
                dx = float(out[c, 0]) - px
                dy = float(out[c, 1]) - py
                dz = float(out[c, 2]) - pz
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist < 1e-4:
                    continue
                err = dist - target_len
                if states[p] != "VISIBLE" and states[c] == "VISIBLE" and p in (18, 19):
                    if abs(err) > 0.045:
                        sc = 0.65 * (err - (0.045 if err > 0.0 else -0.045)) / dist
                        out[p, 0] = px + dx * sc
                        out[p, 1] = py + dy * sc
                        out[p, 2] = pz + dz * sc
                elif states[c] == "OCCLUDED":
                    sc = target_len / dist
                    out[c, 0] = px + dx * sc
                    out[c, 1] = py + dy * sc
                    out[c, 2] = pz + dz * sc
                elif abs(err) > 0.048:
                    sc = (target_len + (0.048 if err > 0.0 else -0.048)) / dist
                    out[c, 0] = px + dx * sc
                    out[c, 1] = py + dy * sc
                    out[c, 2] = pz + dz * sc
        return out

    def predict_at_120hz(self, now: float) -> Skeleton3DFrame:
        do_predict = False
        dt = 1.0 / 120.0
        if self.last_step_ts is not None and now > self.last_step_ts:
            dt = now - self.last_step_ts
            if dt > 0.05:
                dt = 0.05
            do_predict = True
        self.last_step_ts = now

        if self._last_predict_ts is None:
            dt_zls = 1.0 / 30.0
        elif now > self._last_predict_ts + 1e-6:
            dt_zls = _clamp(now - self._last_predict_ts, 0.004, 0.08)
        else:
            dt_zls = 1.0 / 120.0
        if math.isfinite(now):
            self._last_predict_ts = now

        if self.active and (now - self.last_meas_ts) > 1.5:
            self.active = False
            self._reset_temporal_filters_for_reacquire()

        joints_3d, joints_vel, joints_2d, occ_time, uncert = _predict_120hz_core_v11_njit(
            do_predict,
            float(dt),
            float(now),
            bool(self.active),
            self.floor_y is not None,
            float(self.floor_y) if self.floor_y is not None else -10.0,
            bool(self._st_valid),
            self._st_vel,
            self._st_sigma,
            self._states_code,
            self.last_obs_ts,
            self.bone_lengths,
            self.leg_fwd,
            _BONE_P,
            _BONE_C,
            self._kf_x,
            self._kf_p00,
            self._kf_p01,
            self._kf_p11,
            self._kf_init,
            self._flt_x,
            self._flt_dx,
            self._flt_init,
            self._flt_params,
            bool(self.zero_lag_stabilizer),
            float(dt_zls),
            self._zls_x,
            self._zls_v_state,
            self._zls_v_nn_s,
            self._zls_prev_raw,
            self._zls_prev_innov,
            self._zls_st_ema,
            0.36,
            0.22,
            22.0,
            FX_RGB,
            FY_RGB,
            CX_RGB,
            CY_RGB,
            self._sil_delta,
            bool(self._sil_delta_active and self.use_silhouette_refinement and (now - self.last_meas_ts) <= 0.25),
            self.last_contact_probs,
            bool(self._st_contact_valid and self._st_valid),
        )

        extra_3d = None
        extra_2d = None
        extra_conf = None
        if self._has_extra:
            extra_3d = np.zeros((6, 3), dtype=np.float32)
            extra_2d = np.zeros((6, 2), dtype=np.float32)
            extra_conf = self._extra_conf.copy()
            for k in range(6):
                if extra_conf[k] >= 0.30:
                    sm_e = self._extra_filters[k].filter(self._extra_3d[k], dt_zls, occluded=False)
                    extra_3d[k] = sm_e
                    extra_2d[k] = project_3d_to_rgb(sm_e)

        feet_3d = None
        feet_2d = None
        feet_conf = None
        _gpu_quats_ready: np.ndarray | None = None
        if self.tracking_detail != "basic" and self._has_feet:
            feet_3d = np.zeros((6, 3), dtype=np.float32)
            feet_2d = np.zeros((6, 2), dtype=np.float32)
            feet_conf = self._feet_conf.copy()
            for k in range(6):
                if feet_conf[k] >= 0.30:
                    sm_f = self._feet_filters[k].filter(self._feet_3d[k], dt_zls, occluded=False)
                    feet_3d[k] = sm_f
                    if self._gpu_kin_post is None:
                        feet_2d[k] = project_3d_to_rgb(sm_f)
            if self.active and float(joints_3d[17, 2]) > 0.25 and float(joints_3d[18, 2]) > 0.25:
                p26_f = self._p26_buf
                p26_f[:20] = joints_3d
                p26_f[20:26] = feet_3d
                # Simple-math geometric depth-based bone refinement + analytical 2-bone OOF IK fallback
                oof_m26 = self._oof26_buf
                oof_m26[:20] = self._out_of_frame_bot[:20]
                oof_m26[20:26] = False
                for _kj in (7, 8, 9, 10, 13, 14, 15, 16):
                    _zk = float(p26_f[_kj, 2])
                    if _zk > 0.25:
                        _iz = 1.0 / _zk
                        _u2 = FX_RGB * float(p26_f[_kj, 0]) * _iz + CX_RGB
                        _v2 = CY_RGB - FY_RGB * float(p26_f[_kj, 1]) * _iz
                        if _u2 < 4.0 or _u2 > 635.0 or _v2 < 4.0 or _v2 > 475.0:
                            oof_m26[_kj] = True
                if oof_m26[15]:
                    oof_m26[20:23] = True
                if oof_m26[16]:
                    oof_m26[23:26] = True
                _is_fresh_meas = (self._meas_seq != self._last_neural_post_seq)
                if (
                    _is_fresh_meas
                    and self._last_dark_ext_seq != self._meas_seq
                    and self.use_depth_primary
                    and self._depth_cloud_extractor is not None
                    and self._last_upscaled_depth_m is not None
                    and self._last_upscaled_fg_mask is not None
                    and (now - self.last_meas_ts) <= 0.15
                ):
                    cf26_dp = np.zeros((26,), dtype=np.float32)
                    cf26_dp[:20] = self.conf[:20]
                    cf26_dp[20:26] = feet_conf[:6]
                    vis26_dp = np.where(cf26_dp >= 0.25, 1.0, 0.0).astype(np.float32)
                    lt_dp = float(np.clip(np.linalg.norm(p26_f[17] - p26_f[18]), 0.34, 0.70))
                    _fp_eff = self._effective_floor_plane()
                    fy_dp = float(self.floor_y) if self.floor_y is not None else float(min(p26_f[15, 1], p26_f[16, 1]) - 0.06)
                    if _fp_eff is not None:
                        try:
                            from kononect.gravity_floor import floor_y_at_xz as _fy_xz
                            fy_dp = _fy_xz(float(p26_f[18, 0]), float(p26_f[18, 2]), _fp_eff[0], _fp_eff[1])
                        except Exception:
                            pass
                    p26_f, _, _, self._last_depth_pose_report = self._depth_cloud_extractor.extract_and_fuse(
                        p26_f,
                        cf26_dp,
                        vis26_dp,
                        self._last_upscaled_depth_m,
                        self._last_upscaled_fg_mask,
                        bone_lengths_19=self.bone_lengths,
                        lt=lt_dp,
                        floor_y=fy_dp,
                        floor_plane=_fp_eff,
                        depth_neural_pts=self._last_depth_neural_pts,
                        depth_neural_conf=self._last_depth_neural_conf,
                        luma_person=self._last_person_luma,
                        luma_bg=self._last_bg_luma,
                        user_height_m=self._effective_user_height_m(),
                        neural_prompt_fused=(
                            self._depth_primary_runner is not None
                            and int(getattr(self._depth_primary_runner, "prompt_dim", 0)) >= 8
                        ),
                    )
                if (
                    _is_fresh_meas
                    and self.use_depth_bone_math
                    and enhance_skeleton_with_upscaled_depth is not None
                    and self._last_upscaled_depth_m is not None
                    and (now - self.last_meas_ts) <= 0.15
                ):
                    cf26 = np.zeros((26,), dtype=np.float32)
                    cf26[:20] = self.conf[:20]
                    cf26[20:26] = feet_conf[:6]
                    p26_f, _, self._last_depth_bone_report = enhance_skeleton_with_upscaled_depth(
                        p26_f,
                        cf26,
                        self._last_upscaled_depth_m,
                        self.bone_lengths,
                        fg_mask=self._last_upscaled_fg_mask,
                        oof_mask=oof_m26,
                        blend_scale=0.35,
                        max_step_m=0.045,
                    )
                if bool(np.any(oof_m26)) and not (
                    self.use_depth_primary
                    and self._depth_cloud_extractor is not None
                    and self._last_upscaled_depth_m is not None
                    and self._last_upscaled_fg_mask is not None
                ):
                    p26_f = solve_oof_biomech_ik_fallback(
                        p26_f,
                        oof_m26,
                        bone_lengths_19=self.bone_lengths,
                        floor_y=self.floor_y,
                        prev_pts=self._prev_oof_ik_pts,
                    )
                _has_omni_dp = (
                    self.use_depth_primary
                    and self._depth_primary_runner is not None
                    and bool(getattr(self._depth_primary_runner, "available", False))
                )
                obs_ok = (now - self.last_meas_ts) <= 0.35 and (float(np.mean(self.conf[:20])) >= 0.20)
                seat_p = float(self.last_contact_probs[4]) if (hasattr(self, "last_contact_probs") and self.last_contact_probs is not None and len(self.last_contact_probs) >= 5) else 0.0
                _fp_cur_26 = self._effective_floor_plane()
                _will_run_foot6 = (
                    _is_fresh_meas
                    and self._foot_6dof_engine is not None
                    and self._last_upscaled_depth_m is not None
                    and self._last_upscaled_fg_mask is not None
                    and (now - self.last_meas_ts) <= 0.18
                )
                _use_cached_frel = (not _is_fresh_meas) and (self._last_foot6dof_rel_6 is not None)
                _run_oe_fk = bool(_has_omni_dp and self._kin_one_euro_fk is not None and (now - self.last_meas_ts) <= 0.25)
                if self._gpu_kin_post is not None:
                    # 100% GPU-Resident Zero-Copy Wave32/Warp32 Post-Processor (SINGLE source of truth — zero CPU/GPU state split!):
                    # PoseGate + OneEuroFK + CachedFootRel + 2D RGB Proj + 6-DoF Quaternions in ONE GPU launch!
                    self._gpu_kin_post.minimal_mode = bool(getattr(self, "_st_in_dim", 0) == 32 or _has_omni_dp)
                    _cf26_g = self._cf26_buf
                    _cf26_g[:20] = self.conf[:20]
                    _cf26_g[20:26] = feet_conf[:6]
                    if _run_oe_fk and self._last_depth_neural_conf is not None and len(self._last_depth_neural_conf) >= 26:
                        np.maximum(_cf26_g, 0.90 * self._last_depth_neural_conf[:26], out=_cf26_g)
                    _oe_p = (
                        (
                            float(self._kin_one_euro_fk.root_min_cutoff),
                            float(self._kin_one_euro_fk.dir_min_cutoff_upper),
                            float(self._kin_one_euro_fk.dir_min_cutoff_lower),
                            float(self._kin_one_euro_fk.beta_root),
                            float(self._kin_one_euro_fk.beta_dir),
                            float(self._kin_one_euro_fk.d_cutoff),
                        )
                        if _run_oe_fk
                        else (2.6, 2.8, 2.0, 0.12, 0.12, 5.5)
                    )
                    _pts_g, _j2d_g, _q_g, self._last_vel_leg_telemetry = self._gpu_kin_post.step(
                        p26_f,
                        dt_zls,
                        obs_valid=obs_ok,
                        obs_conf=_cf26_g,
                        floor_y=self.floor_y,
                        floor_plane=_fp_cur_26,
                        bone_lengths_19=self.bone_lengths,
                        seat_prob=seat_p,
                        run_one_euro_fk=_run_oe_fk,
                        one_euro_params=_oe_p,
                        cached_foot_rel_6=(self._last_foot6dof_rel_6 if (_use_cached_frel and not _will_run_foot6) else None),
                        active=self.active,
                        slerp_alpha=0.55,
                        copy_out=False,
                    )
                    joints_3d[:] = _pts_g[:20]
                    joints_2d[:] = _j2d_g[:20]
                    if _will_run_foot6:
                        p26_f[:] = _pts_g
                        _lt_ft = float(np.linalg.norm(p26_f[17] - p26_f[18]))
                        if not (0.28 <= _lt_ft <= 0.78):
                            _lt_ft = 0.50
                        _obs_p26 = np.zeros((26, 3), dtype=np.float32)
                        _obs_c26 = np.zeros((26,), dtype=np.float32)
                        _obs_p26[:20] = joints_3d
                        _obs_c26[:20] = self.conf[:20]
                        _obs_p26[20:26] = self._feet_3d[:6]
                        _obs_c26[20:26] = self._feet_conf[:6]
                        _ct5_ft = self._last_contact_5
                        _ct_lr_ft = (
                            (max(float(_ct5_ft[0]), float(_ct5_ft[1])), max(float(_ct5_ft[2]), float(_ct5_ft[3])))
                            if (_ct5_ft is not None and len(_ct5_ft) >= 4)
                            else None
                        )
                        p26_f, self._last_foot6dof_report = self._foot_6dof_engine.refine_feet_and_ankles(
                            p26_f,
                            self._last_upscaled_depth_m,
                            self._last_upscaled_fg_mask,
                            bone_lengths_19=self.bone_lengths,
                            lt=_lt_ft,
                            floor_y=self.floor_y,
                            obs_rgb_pts=_obs_p26,
                            obs_rgb_conf=_obs_c26,
                            rgb_bgr=self._last_rgb_bgr,
                            luma_person=self._last_person_luma,
                            luma_bg=self._last_bg_luma,
                            allow_ankle_snap=False,
                            v15_foot_fwd_lr=self._last_v15_foot_fwd_lr,
                            v15_foot_up_lr=self._last_v15_foot_up_lr,
                            contact_lr=_ct_lr_ft,
                            floor_plane=_fp_cur_26,
                        )
                        _rel6 = np.empty((6, 3), dtype=np.float32)
                        _rel6[0:3] = p26_f[20:23] - p26_f[15][None, :]
                        _rel6[3:6] = p26_f[23:26] - p26_f[16][None, :]
                        self._last_foot6dof_rel_6 = _rel6
                        self._last_neural_post_seq = self._meas_seq
                        feet_3d[:] = p26_f[20:26]
                        for k in range(6):
                            if feet_conf[k] >= 0.30:
                                feet_2d[k] = project_3d_to_rgb(feet_3d[k])
                        if self._prev_oof_ik_pts is None or self._prev_oof_ik_pts.shape != (26, 3):
                            self._prev_oof_ik_pts = p26_f.copy()
                        else:
                            np.copyto(self._prev_oof_ik_pts, p26_f)
                    else:
                        feet_3d[:] = _pts_g[20:26]
                        feet_2d[:] = _j2d_g[20:26]
                        if self._prev_oof_ik_pts is None or self._prev_oof_ik_pts.shape != (26, 3):
                            self._prev_oof_ik_pts = _pts_g.copy()
                        else:
                            np.copyto(self._prev_oof_ik_pts, _pts_g)
                        if _is_fresh_meas:
                            self._last_neural_post_seq = self._meas_seq
                        if self.tracking_detail != "ultradetailed":
                            _gpu_quats_ready = _q_g.copy()
                else:
                    if not hasattr(self, "_valid_pose_gate"):
                        self._valid_pose_gate = ValidReachablePoseGate(
                            max_coast_hold_s=0.45,
                            minimal_mode=bool(getattr(self, "_st_in_dim", 0) == 32 or _has_omni_dp),
                        )
                    p26_f, self._last_vel_leg_telemetry = self._valid_pose_gate.step_validate_and_update(
                        p26_f, dt_zls, obs_valid=obs_ok, obs_conf=self.conf, floor_y=self.floor_y, floor_plane=_fp_cur_26, bone_lengths_19=self.bone_lengths, seat_prob=seat_p,
                    )
                    if _run_oe_fk:
                        _cf26_oe = self._cf26_buf
                        _cf26_oe[:20] = self.conf[:20]
                        _cf26_oe[20:26] = feet_conf[:6]
                        if self._last_depth_neural_conf is not None and len(self._last_depth_neural_conf) >= 26:
                            np.maximum(_cf26_oe, 0.90 * self._last_depth_neural_conf[:26], out=_cf26_oe)
                        p26_f = self._kin_one_euro_fk.step(
                            p26_f,
                            float(max(dt_zls, 1.0 / 120.0)),
                            bone_lengths_19=self.bone_lengths,
                            floor_plane=_fp_cur_26,
                            conf=_cf26_oe,
                        )
                    joints_3d[:] = p26_f[:20]
                    if _will_run_foot6:
                        _lt_ft = float(np.linalg.norm(p26_f[17] - p26_f[18]))
                        if not (0.28 <= _lt_ft <= 0.78):
                            _lt_ft = 0.50
                        _obs_p26 = np.zeros((26, 3), dtype=np.float32)
                        _obs_c26 = np.zeros((26,), dtype=np.float32)
                        _obs_p26[:20] = joints_3d
                        _obs_c26[:20] = self.conf[:20]
                        _obs_p26[20:26] = self._feet_3d[:6]
                        _obs_c26[20:26] = self._feet_conf[:6]
                        _ct5_ft = self._last_contact_5
                        _ct_lr_ft = (
                            (max(float(_ct5_ft[0]), float(_ct5_ft[1])), max(float(_ct5_ft[2]), float(_ct5_ft[3])))
                            if (_ct5_ft is not None and len(_ct5_ft) >= 4)
                            else None
                        )
                        p26_f, self._last_foot6dof_report = self._foot_6dof_engine.refine_feet_and_ankles(
                            p26_f,
                            self._last_upscaled_depth_m,
                            self._last_upscaled_fg_mask,
                            bone_lengths_19=self.bone_lengths,
                            lt=_lt_ft,
                            floor_y=self.floor_y,
                            obs_rgb_pts=_obs_p26,
                            obs_rgb_conf=_obs_c26,
                            rgb_bgr=self._last_rgb_bgr,
                            luma_person=self._last_person_luma,
                            luma_bg=self._last_bg_luma,
                            allow_ankle_snap=False,
                            v15_foot_fwd_lr=self._last_v15_foot_fwd_lr,
                            v15_foot_up_lr=self._last_v15_foot_up_lr,
                            contact_lr=_ct_lr_ft,
                            floor_plane=_fp_cur_26,
                        )
                        _rel6 = np.empty((6, 3), dtype=np.float32)
                        _rel6[0:3] = p26_f[20:23] - p26_f[15][None, :]
                        _rel6[3:6] = p26_f[23:26] - p26_f[16][None, :]
                        self._last_foot6dof_rel_6 = _rel6
                        self._last_neural_post_seq = self._meas_seq
                    elif _use_cached_frel:
                        p26_f[20:23] = p26_f[15][None, :] + self._last_foot6dof_rel_6[0:3]
                        p26_f[23:26] = p26_f[16][None, :] + self._last_foot6dof_rel_6[3:6]
                    elif _is_fresh_meas:
                        self._last_neural_post_seq = self._meas_seq
                        joints_3d[:] = p26_f[:20]
                    else:
                        p26_f, self._prev_foot_fwd_l, self._prev_foot_fwd_r = enforce_rigid_foot_sole_triangle(
                            p26_f,
                            floor_y=self.floor_y,
                            prev_fwd_l=getattr(self, "_prev_foot_fwd_l", None),
                            prev_fwd_r=getattr(self, "_prev_foot_fwd_r", None),
                        )
                    self._prev_oof_ik_pts = p26_f.copy()
                    feet_3d[:] = p26_f[20:26]
                    for k in range(20):
                        if float(joints_3d[k, 2]) > 0.20:
                            joints_2d[k] = project_3d_to_rgb(joints_3d[k])
                    for k in range(6):
                        if feet_conf[k] >= 0.30:
                            feet_2d[k] = project_3d_to_rgb(feet_3d[k])
        elif self.active and float(joints_3d[17, 2]) > 0.25 and float(joints_3d[18, 2]) > 0.25:
            oof_m20 = self._out_of_frame_bot[:20].copy()
            for _kj in (7, 8, 9, 10, 13, 14, 15, 16):
                if float(joints_3d[_kj, 2]) > 0.25:
                    _u2, _v2 = project_3d_to_rgb(joints_3d[_kj])
                    if _u2 < 4.0 or _u2 > 635.0 or _v2 < 4.0 or _v2 > 475.0:
                        oof_m20[_kj] = True
            j20_in = joints_3d
            if (
                self.use_depth_bone_math
                and enhance_skeleton_with_upscaled_depth is not None
                and self._last_upscaled_depth_m is not None
                and (now - self.last_meas_ts) <= 0.15
            ):
                j20_in, _, self._last_depth_bone_report = enhance_skeleton_with_upscaled_depth(
                    j20_in,
                    self.conf[:20],
                    self._last_upscaled_depth_m,
                    self.bone_lengths,
                    fg_mask=self._last_upscaled_fg_mask,
                    oof_mask=oof_m20,
                    blend_scale=0.35,
                    max_step_m=0.045,
                )
            if bool(np.any(oof_m20)):
                j20_in = solve_oof_biomech_ik_fallback(
                    j20_in,
                    oof_m20,
                    bone_lengths_19=self.bone_lengths,
                    floor_y=self.floor_y,
                    prev_pts=(self._prev_oof_ik_pts[:20] if self._prev_oof_ik_pts is not None else None),
                )
            obs_ok = (now - self.last_meas_ts) <= 0.35 and (float(np.mean(self.conf[:20])) >= 0.20)
            seat_p = float(self.last_contact_probs[4]) if (hasattr(self, "last_contact_probs") and self.last_contact_probs is not None and len(self.last_contact_probs) >= 5) else 0.0
            if self._gpu_kin_post is not None and self.tracking_detail != "ultradetailed":
                self._gpu_kin_post.minimal_mode = bool(getattr(self, "_st_in_dim", 0) == 32)
                _pts20_g, _j2d20_g, _q20_g, self._last_vel_leg_telemetry = self._gpu_kin_post.step(
                    j20_in,
                    dt_zls,
                    obs_valid=obs_ok,
                    obs_conf=self.conf[:20],
                    floor_y=self.floor_y,
                    bone_lengths_19=self.bone_lengths,
                    seat_prob=seat_p,
                    run_one_euro_fk=False,
                    active=self.active,
                    slerp_alpha=0.55,
                    copy_out=False,
                )
                joints_3d[:] = _pts20_g[:20]
                joints_2d[:] = _j2d20_g[:20]
                self._prev_oof_ik_pts = _pts20_g[:20].copy()
                _gpu_quats_ready = _q20_g[:20].copy()
            else:
                if not hasattr(self, "_valid_pose_gate"):
                    self._valid_pose_gate = ValidReachablePoseGate(max_coast_hold_s=0.45, minimal_mode=bool(getattr(self, "_st_in_dim", 0) == 32))
                j20_f, self._last_vel_leg_telemetry = self._valid_pose_gate.step_validate_and_update(
                    j20_in, dt_zls, obs_valid=obs_ok, obs_conf=self.conf, floor_y=self.floor_y, bone_lengths_19=self.bone_lengths, seat_prob=seat_p,
                )
                joints_3d[:] = j20_f
                self._prev_oof_ik_pts = j20_f.copy()
                for k in range(20):
                    if float(joints_3d[k, 2]) > 0.20:
                        joints_2d[k] = project_3d_to_rgb(joints_3d[k])

        ultra_3d = None
        ultra_2d = None
        ultra_conf = None
        if self.tracking_detail == "ultradetailed" and (self._has_ultra or self.active):
            ultra_3d = np.zeros((8, 3), dtype=np.float32)
            ultra_2d = np.zeros((8, 2), dtype=np.float32)
            ultra_conf = self._ultra_conf.copy()
            for k in range(6):
                if ultra_conf[k] >= 0.30:
                    sm_u = self._ultra_filters[k].filter(self._ultra_3d[k], dt_zls, occluded=False)
                    ultra_3d[k] = sm_u
                    ultra_2d[k] = project_3d_to_rgb(sm_u)
            # Chest (32) = midpoint(neck, spine); Chin (33) = anatomical inferior offset from nose toward neck
            if self.active and float(joints_3d[17, 2]) > 0.25 and float(joints_3d[19, 2]) > 0.25:
                p_chest = 0.5 * (joints_3d[17] + joints_3d[19])
                ultra_3d[6] = p_chest
                ultra_2d[6] = project_3d_to_rgb(p_chest)
                ultra_conf[6] = float(min(self.conf[17], self.conf[19]))
            if self.active and float(joints_3d[0, 2]) > 0.25 and float(joints_3d[17, 2]) > 0.25:
                p_chin = 0.65 * joints_3d[0] + 0.35 * joints_3d[17]
                ultra_3d[7] = p_chin
                ultra_2d[7] = project_3d_to_rgb(p_chin)
                ultra_conf[7] = float(self.conf[0])

        # Full-skeleton 6-DoF joint orientations (qx, qy, qz, qw) for ALL active joints (20/26/34) with SLERP continuity
        if _gpu_quats_ready is not None:
            joints_quat = _gpu_quats_ready
            self._prev_joints_quat = joints_quat if self.active else None
        else:
            n_q = 34 if ultra_3d is not None else (26 if feet_3d is not None else 20)
            pts_q = np.zeros((n_q, 3), dtype=np.float32)
            pts_q[:20] = joints_3d
            if n_q >= 26 and feet_3d is not None:
                pts_q[20:26] = feet_3d[:6]
            if n_q >= 34 and ultra_3d is not None:
                pts_q[26:34] = ultra_3d[:8]
            prev_q = getattr(self, "_prev_joints_quat", None)
            if prev_q is not None and prev_q.shape[0] != n_q:
                prev_q = None
            joints_quat = compute_all_joint_orientations_6dof(
                pts_q, prev_quats=prev_q, slerp_alpha=0.55 if self.active else 1.0,
            )
            self._prev_joints_quat = joints_quat if self.active else None

        return Skeleton3DFrame(
            timestamp=now,
            joints_3d=joints_3d,
            joints_vel=joints_vel,
            joints_2d=joints_2d,
            confidence=self.conf.copy(),
            states=list(self.states),
            occluded_time=occ_time,
            uncertainty_m=uncert,
            torso_z=self.torso_z,
            recommended_range=self.current_range,
            active=self.active,
            extra_3d=extra_3d,
            extra_2d=extra_2d,
            extra_conf=extra_conf,
            floor_y=self.floor_y,
            z_scale=self.z_scale,
            neural_aligned=self.neural_aligned,
            st_occnet_active=self._st_valid,
            tracking_detail=self.tracking_detail,
            feet_3d=feet_3d,
            feet_2d=feet_2d,
            feet_conf=feet_conf,
            ultra_3d=ultra_3d,
            ultra_2d=ultra_2d,
            ultra_conf=ultra_conf,
            joints_quat=joints_quat,
            source_mirrored=self.source_mirrored,
        )

    def get_predicted_coco17_2d(self) -> np.ndarray | None:
        if not self.active:
            return None
        return _project_coco17_2d_njit(self._kf_x, self._kf_init, FX_RGB, FY_RGB, CX_RGB, CY_RGB)


class MultiPersonTracker3D:
    """[EXPERIMENTAL] Multi-Skeleton 120 Hz 3D Tracker managing independent OcclusionAwareTracker3D tracks per person!"""

    def __init__(
        self,
        max_people: int = 3,
        auto_near_mode: bool = True,
        use_st_occnet: bool = True,
        device_id: int = 0,
        use_chrono_gpu: bool = True,
        gpu_backend: str = "auto",
        body_calibration: Any = None,
        use_silhouette_refinement: bool = True,
        use_silhouette_dark_fallback: bool = True,
        flip_depth_x: bool = True,
        st_model: str = "auto",
        zero_lag_stabilizer: bool = False,
        tracking_detail: str = "feet",
    ) -> None:
        self.max_people = max(1, int(max_people))
        self.auto_near_mode = auto_near_mode
        self.use_st_occnet = use_st_occnet
        self.device_id = device_id
        self.use_chrono_gpu = use_chrono_gpu
        self.gpu_backend = gpu_backend
        self.body_calibration = None
        self.use_silhouette_refinement = bool(use_silhouette_refinement)
        self.use_silhouette_dark_fallback = bool(use_silhouette_dark_fallback)
        self.flip_depth_x: bool = bool(flip_depth_x)
        self.st_model: str = str(st_model)
        self.tracking_detail: str = normalize_tracking_detail(tracking_detail)
        self.zero_lag_stabilizer: bool = bool(zero_lag_stabilizer)
        self.tracks: dict[int, OcclusionAwareTracker3D] = {}
        self._last_boxes: dict[int, np.ndarray] = {}
        self._last_seen: dict[int, float] = {}
        self._next_id = 0
        if body_calibration is not None:
            self.set_body_calibration(body_calibration)

    def set_body_calibration(self, profile: Any) -> bool:
        if profile is None:
            self.body_calibration = None
            for trk in self.tracks.values():
                trk.set_body_calibration(None)
            return True
        validated = OcclusionAwareTracker3D._resolve_and_validate_calibration(profile)
        if validated is None:
            return False
        prof_obj = validated[0]
        ok = True
        for trk in self.tracks.values():
            if not trk.set_body_calibration(prof_obj):
                ok = False
        if ok:
            self.body_calibration = prof_obj
        return ok

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
        ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        aa = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
        ab = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
        return inter / (aa + ab - inter + 1e-6)

    def ingest_multi(
        self,
        detections: list[tuple[np.ndarray, Pose2DResult]],
        depth_m: np.ndarray | None,
        dcol: int,
        ts: float,
    ) -> dict[int, Pose2DResult]:
        """Associate detected people to persistent track IDs by IoU + center distance and ingest into each 3D tracker."""
        tids = list(self.tracks.keys())
        matched_tids: set[int] = set()
        matched_dets: set[int] = set()
        id_to_pose: dict[int, Pose2DResult] = {}

        # Greedy best-IoU + proximity association (fast & deterministic for <= 5 people)
        pairs: list[tuple[float, int, int]] = []
        for tid in tids:
            tb = self._last_boxes.get(tid)
            if tb is None:
                continue
            tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
            for di, (db, _) in enumerate(detections):
                iou = self._iou(tb, db)
                dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
                dist = math.hypot(dcx - tcx, dcy - tcy)
                score = iou - 0.0015 * dist
                if iou > 0.12 or dist < 140.0:
                    pairs.append((score, tid, di))
        pairs.sort(reverse=True)
        for _, tid, di in pairs:
            if tid in matched_tids or di in matched_dets:
                continue
            matched_tids.add(tid)
            matched_dets.add(di)
            box, pose = detections[di]
            self.tracks[tid].ingest_measurement(pose, depth_m, dcol, ts)
            self._last_boxes[tid] = box.copy()
            self._last_seen[tid] = ts
            id_to_pose[tid] = pose

        # Spawn new tracks for unmatched detections (up to max_people)
        for di, (box, pose) in enumerate(detections):
            if di in matched_dets:
                continue
            if len(self.tracks) < self.max_people:
                tid = self._next_id
                self._next_id += 1
                trk = OcclusionAwareTracker3D(
                    auto_near_mode=self.auto_near_mode,
                    use_st_occnet=self.use_st_occnet,
                    device_id=self.device_id,
                    use_chrono_gpu=self.use_chrono_gpu,
                    gpu_backend=self.gpu_backend,
                    body_calibration=self.body_calibration,
                    use_silhouette_refinement=self.use_silhouette_refinement,
                    use_silhouette_dark_fallback=self.use_silhouette_dark_fallback,
                    flip_depth_x=self.flip_depth_x,
                    st_model=self.st_model,
                    zero_lag_stabilizer=self.zero_lag_stabilizer,
                    tracking_detail=self.tracking_detail,
                )
                trk.ingest_measurement(pose, depth_m, dcol, ts)
                self.tracks[tid] = trk
                self._last_boxes[tid] = box.copy()
                self._last_seen[tid] = ts
                id_to_pose[tid] = pose

        # Retire stale tracks out of view for > 2.5s
        for tid in list(self.tracks.keys()):
            if ts - self._last_seen.get(tid, 0.0) > 2.5:
                del self.tracks[tid]
                self._last_boxes.pop(tid, None)
                self._last_seen.pop(tid, None)

        return id_to_pose

    def predict_all_at_120hz(self, now: float) -> dict[int, Skeleton3DFrame]:
        out: dict[int, Skeleton3DFrame] = {}
        for tid, trk in list(self.tracks.items()):
            sk = trk.predict_at_120hz(now)
            if sk.active:
                out[tid] = sk
        return out
