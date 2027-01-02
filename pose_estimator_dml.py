"""AMD Radeon RX 6800S DirectML SOTA v5 Global-Attention ViTPose / RTMW3D + Online 3D Background-Depth Pose Engine.

Novel v5 Architecture:
  1. Native 480x640 Semantic Instance Segmentation (`YOLO11s-Seg`, ~9.8 ms every 6 frames = ~1.6 ms amortized):
     - Produces pixel-exact `person_mask` (120x160) & stereo-depth-verified foreground `occluder_mask` (chairs/furniture).
     - Exact calibrated stereo mapping (`align_depth_to_rgb_120x160`, <0.05 ms) eliminates IR/RGB FOV mismatch!
     - Dilates foreground `occluder_mask` (+1 px = 4 px RGB) for legs to block chair-edge ankle snaps!
  2. Online 3D Static Room Background Depth Subtraction + Peeking-Limb Detector (<0.15 ms CPU, 100% causal!):
     - Learns static room wall/floor depth outside dilated `person_mask` online.
     - Detects detached human-depth blobs (`torso_z - 0.24 .. torso_z + 0.32 m`) outside foreground furniture ->
       expands pose crop (`peek_mask`) AND extracts 3D peeking-foot anchors (`peek_feet`) when bare feet poke out behind chairs!
  3. Global-Attention Pose Backbones on AMD RX 6800S DirectML:
     - `vitpose-base`  (`vitpose_base_dml_fp16.onnx`,  ~9.7 ms / 101 Hz): ViT-B/16 global self-attention (zero leg-collapse!)
     - `vitpose-small` (`vitpose_small_dml_fp16.onnx`, ~6.0 ms / 162 Hz): fast ViT-S/16 global self-attention
     - `rtmw3d-l`      (`rtmw3d_l_fp16.onnx`,          ~7.9 ms / 126 Hz): 133 whole-body 3D SimCC (toes/heels/hands/Z)
     - `rtmw3d-x`      (`rtmw3d_x_fp16w.onnx`,        ~15.0 ms /  67 Hz): extra-large 133 whole-body 3D SimCC
     - `rtmpose-m`     (`rtmpose_m_256x192.onnx`,      ~2.3 ms / 434 Hz): ultra-light 2D SimCC fallback
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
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
    rgb_pixel_to_3d,
    rgb_to_depth_pixel,
)
try:
    import gpu_autotune as _gpu_autotune
    from gpu_autotune import (
        AcceleratedORTSession,
        GpuProfile,
        create_optimized_ort_session,
        detect_gpu_profile,
        get_dml_device_lock,
    )
except Exception:
    _gpu_autotune = None  # type: ignore[assignment]
    AcceleratedORTSession = None  # type: ignore[assignment,misc]
    GpuProfile = None  # type: ignore[assignment,misc]
    create_optimized_ort_session = None  # type: ignore[assignment]
    detect_gpu_profile = None  # type: ignore[assignment]
    get_dml_device_lock = None  # type: ignore[assignment]


def _register_session_dml_device(sess: Any, active_provider: str, fallback_device_id: int) -> None:
    """Record & pin an active DirectML adapter session with `gpu_autotune` (safe no-op if unavailable)."""
    if active_provider != "DmlExecutionProvider":
        return
    reg = getattr(_gpu_autotune, "register_active_dml_device", None) if _gpu_autotune is not None else None
    ret = getattr(_gpu_autotune, "retain_dml_session", None) if _gpu_autotune is not None else None
    dml_dev = int(fallback_device_id)
    if sess is not None and hasattr(sess, "get_provider_options"):
        try:
            dml_opts = sess.get_provider_options().get("DmlExecutionProvider")
            if isinstance(dml_opts, dict) and "device_id" in dml_opts:
                dml_dev = int(dml_opts["device_id"])
        except Exception:
            pass
    if reg is not None:
        try:
            reg(dml_dev)
        except Exception:
            pass
    if ret is not None:
        try:
            ret(sess, dml_dev)
        except Exception:
            pass
try:
    from kinect_chrono_gpu import (
        ChronoViTPoseHIP,
        is_chrono_cuda_available,
        is_chrono_rocm_available,
        set_chrono_sync_mode,
    )
except Exception:
    ChronoViTPoseHIP = None  # type: ignore[assignment,misc]
    def is_chrono_rocm_available(device_id: int = 0) -> bool:
        return False
    def is_chrono_cuda_available(device_id: int = 0) -> bool:
        return False
    def set_chrono_sync_mode(mode: str = "fast", device_id: int = 0) -> None:
        pass

MODELS_DIR = Path(__file__).resolve().parent / "models"
IMAGENET_INV_STD = np.array([1.0 / 58.395, 1.0 / 57.12, 1.0 / 57.375], dtype=np.float32).reshape(1, 3, 1, 1)
VIT_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
VIT_INV_STD = np.array([1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
RTMW3D_Z_RANGE = 2.1744869  # Official OpenMMLab Cocktail-14 SimCC-Z metric half-range (meters)

# COCO furniture / foreground obstacle classes for semantic occluder masking:
OCCLUDER_CLASSES = {56, 57, 58, 59, 60, 62, 63, 24, 26, 28}
_OCCLUDER_ROWS = np.array([4 + c for c in sorted(OCCLUDER_CLASSES)], dtype=np.intp)
# Numba bakes these into its cached machine code and rebuilds it only when THIS file changes: edit this file too when the lens constants change (last: 2026-12-31, baseline sign).
_T_IR_X = float(T_IR_TO_RGB[0])
_T_IR_Y = float(T_IR_TO_RGB[1])
_T_IR_Z = float(T_IR_TO_RGB[2])

try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]


def _maybe_njit(fn):
    return _njit(nogil=True, cache=True)(fn) if _njit is not None else fn


_DUMMY_MASK_120 = np.zeros((120, 160), dtype=np.bool_)
_DUMMY_PRED_17 = np.zeros((17, 2), dtype=np.float32)
_DUMMY_RGB_1 = np.zeros((1, 1, 3), dtype=np.uint8)

# L1-resident 256-entry uint8->float32 LUTs (eliminates 3.7 ms blobFromImage page-fault allocs & ViT norm temps!)
_LUT_INV255 = (np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0))
_VIT_LUT_R = ((np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0)) - np.float32(0.485)) * np.float32(1.0 / 0.229)
_VIT_LUT_G = ((np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0)) - np.float32(0.456)) * np.float32(1.0 / 0.224)
_VIT_LUT_B = ((np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0)) - np.float32(0.406)) * np.float32(1.0 / 0.225)

BackboneType = Literal["vitpose-plus-base", "vitpose-plus-small", "vitpose-plus-large", "vitpose-base", "vitpose-small", "rtmw3d-l", "rtmw3d-x", "rtmpose-m"]


_U_R_160 = np.arange(2, 640, 4, dtype=np.float32)
_V_R_120 = np.arange(2, 480, 4, dtype=np.float32)
_U_UNFLIP_160_640 = 639.0 - _U_R_160
_U_R_M_CX = _U_R_160 - CX_RGB
_U_UF_M_CX_640 = _U_UNFLIP_160_640 - CX_RGB
_V_R_M_CY = _V_R_120 - CY_RGB


_ALIGN_TLS = threading.local()


def _clear_align_depth_cache() -> None:
    """Clear per-frame thread-local stereo alignment cache (prevents stale hits when buffers are reused in-place)."""
    _ALIGN_TLS.key = None
    _ALIGN_TLS.ref = None


@_maybe_njit
def _align_depth_120x160_njit(
    depth_m: np.ndarray,
    z: float,
    dcol: int,
    flip_depth_x: bool,
    tx: float,
    ty: float,
    tz: float,
    fx_rgb: float,
    fy_rgb: float,
    cx_rgb: float,
    cy_rgb: float,
    fx_ir: float,
    fy_ir: float,
    cx_ir: float,
    cy_ir: float,
) -> np.ndarray:
    """Zero-intermediate-allocation stereo-calibrated RGB-aligned depth grid (120, 160) in ~0.025 ms."""
    h, w = depth_m.shape
    z_ir = z - tz
    if z_ir < 0.25:
        z_ir = 0.25
    inv_z_ir = 1.0 / z_ir
    z_over_fx = z / fx_rgb
    z_over_fy = z / fy_rgb
    fx_inv_z = fx_ir * inv_z_ir
    fy_inv_z = fy_ir * inv_z_ir
    cx_shift = cx_ir - 0.5 * float(dcol)
    wm1 = float(w - 1)

    iu = np.empty(160, dtype=np.int32)
    for c in range(160):
        ur = float(2 + 4 * c)
        u_unflip = (wm1 - ur) if flip_depth_x else ur
        x_ir = (u_unflip - cx_rgb) * z_over_fx - tx
        u_raw = x_ir * fx_inv_z + cx_shift
        u_f = (wm1 - u_raw) if flip_depth_x else u_raw
        iu[c] = int(round(u_f))

    iv = np.empty(120, dtype=np.int32)
    for r in range(120):
        vr = float(2 + 4 * r)
        y_ir = (vr - cy_rgb) * z_over_fy - ty
        v_f = y_ir * fy_inv_z + cy_ir
        iv[r] = int(round(v_f))

    out = np.empty((120, 160), dtype=np.float32)
    for r in range(120):
        vr_i = iv[r]
        if vr_i < 0 or vr_i >= h:
            for c in range(160):
                out[r, c] = 0.0
        else:
            for c in range(160):
                uc_i = iu[c]
                if 0 <= uc_i < w:
                    out[r, c] = depth_m[vr_i, uc_i]
                else:
                    out[r, c] = 0.0
    return out


@_maybe_njit
def _pm_stats_njit(person_mask: np.ndarray) -> tuple[float, float, float, int]:
    """Single-pass centroid & top-Y stats on (120, 160) bool person_mask (zero np.nonzero allocations)."""
    sx = 0
    sy = 0
    min_y = 120
    cnt = 0
    for r in range(120):
        for c in range(160):
            if person_mask[r, c]:
                sx += c
                sy += r
                if r < min_y:
                    min_y = r
                cnt += 1
    if cnt >= 20:
        inv_c = 4.0 / float(cnt)
        return float(sx) * inv_c, float(sy) * inv_c, float(min_y) * 4.0, cnt
    return 0.0, 0.0, 0.0, cnt


@_maybe_njit
def _bg_update_and_extract_cand_njit(
    ds: np.ndarray,
    bg: np.ndarray,
    person_mask: np.ndarray,
    pm_dil: np.ndarray,
    occ_mask_dil: np.ndarray,
    has_occ: bool,
    all_furn_dil: np.ndarray,
    has_furn: bool,
    rgb_bgr: np.ndarray,
    use_dark_rgb: bool,
    bg_mode: int,
    extract_cand: bool,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    z_band_lo: float,
    z_band_hi: float,
) -> tuple[np.ndarray, int]:
    """Fused causal static-room BG depth EMA update + peeking-limb ROI candidate extraction (zero intermediate masks)."""
    if bg_mode == 1:
        for r in range(120):
            for c in range(160):
                if not pm_dil[r, c]:
                    d = ds[r, c]
                    if d > 0.32:
                        bg[r, c] = d
    elif bg_mode == 2 or bg_mode == 3:
        a_far = 0.20 if bg_mode == 2 else 0.48
        om_far = 1.0 - a_far
        a_cls = 0.008 if bg_mode == 2 else 0.030
        om_cls = 1.0 - a_cls
        for r in range(120):
            for c in range(160):
                if not pm_dil[r, c]:
                    d = ds[r, c]
                    if d > 0.32:
                        b = bg[r, c]
                        if b <= 0.0:
                            bg[r, c] = d
                        elif d > b:
                            bg[r, c] = om_far * b + a_far * d
                        elif d > b - 0.15:
                            bg[r, c] = om_cls * b + a_cls * d
                        else:
                            bg[r, c] = 0.992 * b + 0.008 * d

    if not extract_cand or x1 <= x0 or y1 <= y0:
        return np.zeros((1, 1), dtype=np.uint8), 0

    rh = y1 - y0
    rw = x1 - x0
    cand_u8 = np.zeros((rh, rw), dtype=np.uint8)
    n_cand = 0
    for r in range(y0, y1):
        rr = r - y0
        rgb_r = r * 4 + 2
        for c in range(x0, x1):
            if person_mask[r, c]:
                continue
            if has_occ and occ_mask_dil[r, c]:
                continue
            if has_furn and all_furn_dil[r, c]:
                continue
            d = ds[r, c]
            b = bg[r, c]
            hit = False
            if d > 0.35 and b > 0.40 and d < (b - 0.18) and z_band_lo <= d <= z_band_hi:
                hit = True
            elif use_dark_rgb and d < 0.25 and b > 0.48:
                rgb_c = c * 4 + 2
                s_rgb = int(rgb_bgr[rgb_r, rgb_c, 0]) + int(rgb_bgr[rgb_r, rgb_c, 1]) + int(rgb_bgr[rgb_r, rgb_c, 2])
                if s_rgb < 192:
                    hit = True
            if hit:
                cand_u8[rr, c - x0] = 1
                n_cand += 1
    return cand_u8, n_cand


@_maybe_njit
def _peek_overlap_and_merge_njit(
    lbls: np.ndarray,
    pm_dil: np.ndarray,
    n_lbl: int,
    x0: int,
    y0: int,
) -> np.ndarray:
    """Single-pass per-label overlap count with dilated person_mask over the ROI (replaces n_lbl mask slices)."""
    overlaps = np.zeros(n_lbl, dtype=np.int32)
    rh, rw = lbls.shape
    for r in range(rh):
        gr = y0 + r
        for c in range(rw):
            cid = lbls[r, c]
            if cid > 0 and pm_dil[gr, x0 + c]:
                overlaps[cid] += 1
    return overlaps


@_maybe_njit
def _apply_accepted_peek_blobs_njit(
    person_mask: np.ndarray,
    lbls: np.ndarray,
    accept: np.ndarray,
    x0: int,
    y0: int,
) -> np.ndarray:
    """Copy person_mask and OR all accepted ROI connected components in a single pass."""
    eff_pm = person_mask.copy()
    rh, rw = lbls.shape
    for r in range(rh):
        gr = y0 + r
        for c in range(rw):
            cid = lbls[r, c]
            if cid > 0 and accept[cid]:
                eff_pm[gr, x0 + c] = True
    return eff_pm


@_maybe_njit
def _decode_vitpose_peaks_njit(
    peaks: np.ndarray,
    scale_px: float,
    pred_xy: np.ndarray,
    has_pred: bool,
    person_mask: np.ndarray,
    has_pm: bool,
    occ_mask_dil: np.ndarray,
    has_occ: bool,
    torso_z: float,
    fx_rgb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled Top-3 x Top-3 Cross-Joint Identity & Occlusion Disambiguator (~35x faster than Python loop!)."""
    kpts_xy = np.zeros((17, 2), dtype=np.float32)
    conf = np.zeros(17, dtype=np.float32)
    sharp = np.full(17, 0.65, dtype=np.float32)

    for j in range(5):
        kpts_xy[j, 0] = peaks[j, 0, 0]
        kpts_xy[j, 1] = peaks[j, 0, 1]
        conf[j] = peaks[j, 0, 2]
        sharp[j] = peaks[j, 0, 3]

    # Exact parent->child pair order matching original code
    pair_l = (5, 11, 7, 9, 13, 15)
    pair_r = (6, 12, 8, 10, 14, 16)
    tz_safe = torso_z if torso_z > 0.50 else 0.50

    ex_x = np.empty(10, dtype=np.float64)
    ex_y = np.empty(10, dtype=np.float64)
    ex_rad = np.empty(10, dtype=np.float64)
    ex_w = np.empty(10, dtype=np.float64)
    u_l = np.empty(3, dtype=np.float64)
    u_r = np.empty(3, dtype=np.float64)

    for pi in range(6):
        lj = pair_l[pi]
        rj = pair_r[pi]

        nl = 0
        for k in range(3):
            if float(peaks[lj, k, 2]) < 0.0:
                break
            nl += 1
        nr = 0
        for k in range(3):
            if float(peaks[rj, k, 2]) < 0.0:
                break
            nr += 1

        if nl == 1 and nr == 1:
            kpts_xy[lj, 0] = peaks[lj, 0, 0]
            kpts_xy[lj, 1] = peaks[lj, 0, 1]
            conf[lj] = peaks[lj, 0, 2]
            sharp[lj] = peaks[lj, 0, 3]
            kpts_xy[rj, 0] = peaks[rj, 0, 0]
            kpts_xy[rj, 1] = peaks[rj, 0, 1]
            conf[rj] = peaks[rj, 0, 2]
            sharp[rj] = peaks[rj, 0, 3]
            continue

        if nl == 0 or nr == 0:
            if nl > 0:
                kpts_xy[lj, 0] = peaks[lj, 0, 0]
                kpts_xy[lj, 1] = peaks[lj, 0, 1]
                conf[lj] = peaks[lj, 0, 2]
                sharp[lj] = peaks[lj, 0, 3]
            if nr > 0:
                kpts_xy[rj, 0] = peaks[rj, 0, 0]
                kpts_xy[rj, 1] = peaks[rj, 0, 1]
                conf[rj] = peaks[rj, 0, 2]
                sharp[rj] = peaks[rj, 0, 3]
            continue

        has_pl = has_pred and (not math.isnan(float(pred_xy[lj, 0]))) and (not math.isinf(float(pred_xy[lj, 0])))
        has_pr = has_pred and (not math.isnan(float(pred_xy[rj, 0]))) and (not math.isinf(float(pred_xy[rj, 0])))
        plx = float(pred_xy[lj, 0]) if has_pl else 0.0
        ply = float(pred_xy[lj, 1]) if has_pl else 0.0
        prx = float(pred_xy[rj, 0]) if has_pr else 0.0
        pry = float(pred_xy[rj, 1]) if has_pr else 0.0
        prev_sep = math.hypot(plx - prx, ply - pry) if (has_pl and has_pr) else 80.0

        n_ex = 0
        if lj == 11:
            for aj in (5, 6):
                if float(conf[aj]) >= 0.58:
                    ex_x[n_ex] = float(kpts_xy[aj, 0]); ex_y[n_ex] = float(kpts_xy[aj, 1])
                    ex_rad[n_ex] = 24.0; ex_w[n_ex] = 1.55
                    n_ex += 1
        elif lj == 9:
            for aj in (5, 6, 11, 12):
                if float(conf[aj]) >= 0.62:
                    ex_x[n_ex] = float(kpts_xy[aj, 0]); ex_y[n_ex] = float(kpts_xy[aj, 1])
                    ex_rad[n_ex] = 18.0; ex_w[n_ex] = 1.05
                    n_ex += 1
        elif lj == 13:
            for aj in (0, 5, 6, 7, 8):
                if float(conf[aj]) >= 0.58:
                    ex_x[n_ex] = float(kpts_xy[aj, 0]); ex_y[n_ex] = float(kpts_xy[aj, 1])
                    ex_rad[n_ex] = 22.0; ex_w[n_ex] = 1.45
                    n_ex += 1
        elif lj == 15:
            for aj in (0, 5, 6, 7, 8, 11, 12, 13, 14):
                if float(conf[aj]) >= 0.58:
                    ex_x[n_ex] = float(kpts_xy[aj, 0]); ex_y[n_ex] = float(kpts_xy[aj, 1])
                    ex_rad[n_ex] = 18.0 if (aj == 13 or aj == 14) else 21.0
                    ex_w[n_ex] = 1.55
                    n_ex += 1

        is_leg = (lj >= 13)
        has_par_l = False
        has_par_r = False
        par_lx = 0.0; par_ly = 0.0
        par_rx = 0.0; par_ry = 0.0
        max_b_px = 0.0
        if lj == 13:
            if float(conf[11]) >= 0.45:
                has_par_l = True; par_lx = float(kpts_xy[11, 0]); par_ly = float(kpts_xy[11, 1])
            if float(conf[12]) >= 0.45:
                has_par_r = True; par_rx = float(kpts_xy[12, 0]); par_ry = float(kpts_xy[12, 1])
            max_b_px = 0.68 * fx_rgb / tz_safe
        elif lj == 15:
            if float(conf[13]) >= 0.45:
                has_par_l = True; par_lx = float(kpts_xy[13, 0]); par_ly = float(kpts_xy[13, 1])
            if float(conf[14]) >= 0.45:
                has_par_r = True; par_rx = float(kpts_xy[14, 0]); par_ry = float(kpts_xy[14, 1])
            max_b_px = 0.66 * fx_rgb / tz_safe

        for il in range(nl):
            ux = float(peaks[lj, il, 0])
            vy = float(peaks[lj, il, 1])
            cf = float(peaks[lj, il, 2])
            cost = -1.65 * math.log(cf if cf > 0.05 else 0.05)
            d_pred = 1e9
            if has_pl:
                d_pred = math.hypot(ux - plx, vy - ply)
                r_p = d_pred / 55.0
                cost += 0.45 * (0.5 * r_p * r_p if r_p <= 1.5 else 1.5 * (r_p - 0.75))
            if has_par_l and max_b_px > 20.0:
                d_par = math.hypot(ux - par_lx, vy - par_ly)
                if d_par > max_b_px:
                    ov = (d_par - max_b_px) / max_b_px
                    cost += 1.35 * ov * (1.0 + 0.5 * ov)
            if n_ex > 0 and not (cf >= 0.78 and d_pred < 34.0):
                for ei in range(n_ex):
                    d_ex = math.hypot(ux - ex_x[ei], vy - ex_y[ei])
                    if d_ex < ex_rad[ei]:
                        cost += ex_w[ei] * (1.0 - d_ex / ex_rad[ei])
            if has_pm:
                gx = int(round(ux * 0.25))
                if gx < 0: gx = 0
                elif gx > 159: gx = 159
                gy = int(round(vy * 0.25))
                if gy < 0: gy = 0
                elif gy > 119: gy = 119
                if not person_mask[gy, gx]:
                    cost += 1.35 if is_leg else 0.70
                    if has_occ and is_leg and occ_mask_dil[gy, gx]:
                        cost += 0.85
            u_l[il] = cost

        for ir in range(nr):
            ux = float(peaks[rj, ir, 0])
            vy = float(peaks[rj, ir, 1])
            cf = float(peaks[rj, ir, 2])
            cost = -1.65 * math.log(cf if cf > 0.05 else 0.05)
            d_pred = 1e9
            if has_pr:
                d_pred = math.hypot(ux - prx, vy - pry)
                r_p = d_pred / 55.0
                cost += 0.45 * (0.5 * r_p * r_p if r_p <= 1.5 else 1.5 * (r_p - 0.75))
            if has_par_r and max_b_px > 20.0:
                d_par = math.hypot(ux - par_rx, vy - par_ry)
                if d_par > max_b_px:
                    ov = (d_par - max_b_px) / max_b_px
                    cost += 1.35 * ov * (1.0 + 0.5 * ov)
            if n_ex > 0 and not (cf >= 0.78 and d_pred < 34.0):
                for ei in range(n_ex):
                    d_ex = math.hypot(ux - ex_x[ei], vy - ex_y[ei])
                    if d_ex < ex_rad[ei]:
                        cost += ex_w[ei] * (1.0 - d_ex / ex_rad[ei])
            if has_pm:
                gx = int(round(ux * 0.25))
                if gx < 0: gx = 0
                elif gx > 159: gx = 159
                gy = int(round(vy * 0.25))
                if gy < 0: gy = 0
                elif gy > 119: gy = 119
                if not person_mask[gy, gx]:
                    cost += 1.35 if is_leg else 0.70
                    if has_occ and is_leg and occ_mask_dil[gy, gx]:
                        cost += 0.85
            u_r[ir] = cost

        t_rep = (prev_sep - 22.0) / 26.0
        if t_rep < 0.0: t_rep = 0.0
        elif t_rep > 1.0: t_rep = 1.0
        w_rep = 2.2 * t_rep

        best_tot = 1e9
        best_il = 0
        best_ir = 0
        for il in range(nl):
            clx = float(peaks[lj, il, 0])
            cly = float(peaks[lj, il, 1])
            ul_i = u_l[il]
            for ir in range(nr):
                tot = ul_i + u_r[ir]
                if w_rep > 0.05:
                    d_lr = math.hypot(clx - float(peaks[rj, ir, 0]), cly - float(peaks[rj, ir, 1]))
                    if d_lr < 22.0:
                        tot += w_rep * (1.0 - d_lr / 22.0)
                if tot < best_tot:
                    best_tot = tot
                    best_il = il
                    best_ir = ir

        kpts_xy[lj, 0] = peaks[lj, best_il, 0]
        kpts_xy[lj, 1] = peaks[lj, best_il, 1]
        conf[lj] = peaks[lj, best_il, 2]
        sharp[lj] = peaks[lj, best_il, 3]
        kpts_xy[rj, 0] = peaks[rj, best_ir, 0]
        kpts_xy[rj, 1] = peaks[rj, best_ir, 1]
        conf[rj] = peaks[rj, best_ir, 2]
        sharp[rj] = peaks[rj, best_ir, 3]

    kpts_sigma = np.empty(17, dtype=np.float32)
    for j in range(17):
        s_val = (1.2 + 4.8 * (1.0 - float(sharp[j]))) * scale_px
        if s_val < 1.2: s_val = 1.2
        elif s_val > 11.0: s_val = 11.0
        kpts_sigma[j] = s_val
    return kpts_xy, conf, kpts_sigma


@_maybe_njit
def _pose_postprocess_17_njit(
    rgb_bgr: np.ndarray,
    kpts_xy: np.ndarray,
    rtm_conf: np.ndarray,
    pm: np.ndarray,
    om: np.ndarray,
    om_dil: np.ndarray,
    has_masks: bool,
    has_om_dil: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, float, float, float]:
    """Fused 17-joint 5-point RGB luminance + 5x5 semantic mask ratios + confidence fusion + good-bbox bounds (~0.008 ms!)."""
    h = rgb_bgr.shape[0]
    w = rgb_bgr.shape[1]
    wm2 = w - 2 if w > 2 else 1
    hm2 = h - 2 if h > 2 else 1

    kpts_luma = np.empty(17, dtype=np.float32)
    sem_vis = np.empty(17, dtype=np.float32)
    fused_conf = np.empty(17, dtype=np.float32)
    sem_pr = np.zeros(17, dtype=np.float32)
    sem_oc = np.zeros(17, dtype=np.float32)

    n_good = 0
    min_x = 1e9
    min_y = 1e9
    max_x = -1e9
    max_y = -1e9

    for j in range(17):
        kx = float(kpts_xy[j, 0])
        ky = float(kpts_xy[j, 1])
        ix = int(round(kx))
        if ix < 1: ix = 1
        elif ix > wm2: ix = wm2
        iy = int(round(ky))
        if iy < 1: iy = 1
        elif iy > hm2: iy = hm2

        s_lum = (
            int(rgb_bgr[iy, ix, 0]) + int(rgb_bgr[iy, ix, 1]) + int(rgb_bgr[iy, ix, 2])
            + int(rgb_bgr[iy - 1, ix, 0]) + int(rgb_bgr[iy - 1, ix, 1]) + int(rgb_bgr[iy - 1, ix, 2])
            + int(rgb_bgr[iy + 1, ix, 0]) + int(rgb_bgr[iy + 1, ix, 1]) + int(rgb_bgr[iy + 1, ix, 2])
            + int(rgb_bgr[iy, ix - 1, 0]) + int(rgb_bgr[iy, ix - 1, 1]) + int(rgb_bgr[iy, ix - 1, 2])
            + int(rgb_bgr[iy, ix + 1, 0]) + int(rgb_bgr[iy, ix + 1, 1]) + int(rgb_bgr[iy, ix + 1, 2])
        )
        lum = float(s_lum) * (1.0 / 15.0)
        kpts_luma[j] = lum

        rc = float(rtm_conf[j])
        sv = 0.85
        fc = rc
        if has_masks:
            gx = int(round(kx * 0.25))
            if gx < 0: gx = 0
            elif gx > 159: gx = 159
            gy = int(round(ky * 0.25))
            if gy < 0: gy = 0
            elif gy > 119: gy = 119
            y0 = gy - 2 if gy >= 2 else 0
            y1 = gy + 3 if gy + 3 <= 120 else 120
            x0 = gx - 2 if gx >= 2 else 0
            x1 = gx + 3 if gx + 3 <= 160 else 160
            p_cnt = 0
            o_cnt = 0
            use_dil = (j >= 13) and has_om_dil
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
            pr = float(p_cnt) / sz if sz > 0.0 else 0.0
            oc = float(o_cnt) / sz if sz > 0.0 else 0.0
            sem_pr[j] = pr
            sem_oc[j] = oc
            if pr >= 0.35 or (pr >= 0.22 and oc < 0.22):
                sv = 0.75 + 0.30 * pr
                if sv > 1.0: sv = 1.0
                fc = rc + (0.06 if rc > 0.30 else 0.0)
                if fc < 0.0: fc = 0.0
                elif fc > 1.0: fc = 1.0
            elif oc >= 0.20 and j >= 11:
                sv = 0.08
                fc = rc * 0.42
            elif oc >= 0.35 and (7 <= j <= 10) and rc < 0.62:
                sv = 0.20
                fc = rc * 0.60
            elif pr < 0.08 and j >= 11:
                if oc < 0.12 and lum < 62.0 and rc >= 0.40:
                    sv = 0.45
                    fc = rc * 0.86
                else:
                    sv = 0.15
                    fc = rc * 0.55
            else:
                sv = 0.65
        sem_vis[j] = sv
        fused_conf[j] = fc
        if fc > 0.58 and sv >= 0.50:
            n_good += 1
            if kx < min_x: min_x = kx
            if ky < min_y: min_y = ky
            if kx > max_x: max_x = kx
            if ky > max_y: max_y = ky

    return kpts_luma, sem_pr, sem_oc, sem_vis, fused_conf, n_good, min_x, min_y, max_x, max_y


@_maybe_njit
def _bgr_to_nchw_lut_njit(rgb_bgr: np.ndarray, lut: np.ndarray, out_nchw: np.ndarray) -> None:
    """Zero-allocation BGR uint8 -> RGB NCHW float32 [0,1] via L1 LUT (~7.7x faster than cv2.dnn.blobFromImage!)."""
    h, w, _ = rgb_bgr.shape
    for y in range(h):
        for x in range(w):
            out_nchw[0, 0, y, x] = lut[rgb_bgr[y, x, 2]]
            out_nchw[0, 1, y, x] = lut[rgb_bgr[y, x, 1]]
            out_nchw[0, 2, y, x] = lut[rgb_bgr[y, x, 0]]


@_maybe_njit
def _crop_bgr_to_vit_chw_lut_njit(
    crop_bgr: np.ndarray,
    lut_r: np.ndarray,
    lut_g: np.ndarray,
    lut_b: np.ndarray,
    out_chw: np.ndarray,
) -> None:
    """Zero-allocation ViTPose BGR crop -> ImageNet-normalized RGB CHW float32 via L1 LUT."""
    h, w, _ = crop_bgr.shape
    for y in range(h):
        for x in range(w):
            out_chw[0, y, x] = lut_r[crop_bgr[y, x, 2]]
            out_chw[1, y, x] = lut_g[crop_bgr[y, x, 1]]
            out_chw[2, y, x] = lut_b[crop_bgr[y, x, 0]]


@_maybe_njit
def _decode_mask_roi_njit(
    proto: np.ndarray,
    coeff: np.ndarray,
    iy1: int,
    iy2: int,
    ix1: int,
    ix2: int,
    logit_thr: float,
) -> np.ndarray:
    """ROI-only YOLO11-Seg mask dot-32 + threshold (skips 65-80% wasted outside-bbox pixels & float32 logit alloc!)."""
    m = np.zeros((120, 160), dtype=np.bool_)
    thr32 = np.float32(logit_thr)
    for y in range(iy1, iy2):
        for x in range(ix1, ix2):
            acc = np.float32(0.0)
            for k in range(32):
                acc += coeff[k] * proto[k, y, x]
            if acc > thr32:
                m[y, x] = True
    return m


@_maybe_njit
def _bg_fg_ratio_box_njit(
    ds_fg: np.ndarray,
    bg_depth: np.ndarray,
    rgb_bgr: np.ndarray,
    use_dark: bool,
    gx1: int,
    gy1: int,
    gx2: int,
    gy2: int,
) -> tuple[int, float]:
    """Single-pass foreground/dark-IR ratio inside a 120x160 candidate bbox (strict FP32 parity with NumPy!)."""
    n_known = 0
    n_fg = 0
    c_bg_min = np.float32(0.45)
    c_d_min = np.float32(0.35)
    c_fg_gap = np.float32(0.16)
    c_dark_max = np.float32(0.25)
    for y in range(gy1, gy2):
        ry = y * 4 + 2
        for x in range(gx1, gx2):
            b = np.float32(bg_depth[y, x])
            if b > c_bg_min:
                n_known += 1
                d = np.float32(ds_fg[y, x])
                if d > c_d_min and d < (b - c_fg_gap):
                    n_fg += 1
                elif use_dark and d < c_dark_max:
                    rx = x * 4 + 2
                    if (int(rgb_bgr[ry, rx, 0]) + int(rgb_bgr[ry, rx, 1]) + int(rgb_bgr[ry, rx, 2])) < 192:
                        n_fg += 1
    if n_known == 0:
        return 0, 1.0
    return n_known, float(n_fg) / float(n_known)


@_maybe_njit
def _update_occ_mem_and_filter_njit(
    occ_mask: np.ndarray,
    person_mask: np.ndarray,
    ds_al: np.ndarray,
    occ_mem_z: np.ndarray,
    occ_mem_age: np.ndarray,
    z_ref: float,
) -> None:
    """Single-pass foreground occluder depth gating + 3D chair memory update (strict FP32 NEP-50 parity with NumPy!)."""
    z_out_hi = np.float32(z_ref + 0.03)
    z_in_hi = np.float32(z_ref - 0.14)
    z_chair_hi = np.float32(z_ref - 0.08)
    z_erase_hi = np.float32(z_ref - 0.16)
    c_000 = np.float32(0.0)
    c_025 = np.float32(0.25)
    c_070 = np.float32(0.7)
    c_030 = np.float32(0.3)
    c_014 = np.float32(0.14)
    c_016 = np.float32(0.16)
    for y in range(120):
        for x in range(160):
            d = np.float32(ds_al[y, x])
            d_ok = d > c_025
            pm = person_mask[y, x]
            om = occ_mask[y, x]
            if om:
                if d_ok and ((not pm and d < z_out_hi) or (pm and d < z_in_hi)):
                    mz = np.float32(occ_mem_z[y, x])
                    if mz > c_000:
                        t_m = np.float32(c_070 * mz)
                        t_d = np.float32(c_030 * d)
                        occ_mem_z[y, x] = np.float32(t_m + t_d)
                    else:
                        occ_mem_z[y, x] = d
                    occ_mem_age[y, x] = 0
                else:
                    occ_mask[y, x] = False

            mz = np.float32(occ_mem_z[y, x])
            if mz > c_025:
                age = int(occ_mem_age[y, x]) + 1
                occ_mem_age[y, x] = age
                diff = d - mz
                if diff < c_000:
                    diff = -diff
                depth_matches = d_ok and (diff < c_014)
                stale = (d_ok and (diff >= c_016)) or (age > 45)
                if stale:
                    occ_mem_z[y, x] = c_000
                    occ_mem_age[y, x] = 0
                if depth_matches and d < z_chair_hi:
                    occ_mask[y, x] = True
                    if d < z_erase_hi:
                        person_mask[y, x] = False


@_maybe_njit
def _chair_below_stats_njit(
    occ_mask_dil: np.ndarray,
    ds: np.ndarray,
    tcx: float,
    x_rad_px: float,
    tz: float,
) -> tuple[bool, float, float]:
    """Single-pass foreground-chair-below check (replaces np.nonzero + fancy indexing in peeking-limb refresh!)."""
    n_in_x = 0
    n_oz = 0
    sum_ox = 0.0
    c_025 = np.float32(0.25)
    oz_buf = np.empty(19200, dtype=np.float32)
    oy_buf = np.empty(19200, dtype=np.float32)
    for y in range(120):
        y4 = float(y * 4)
        for x in range(160):
            if occ_mask_dil[y, x]:
                x4 = float(x * 4)
                if abs(x4 - tcx) < x_rad_px:
                    oy_buf[n_in_x] = y4
                    sum_ox += x4
                    n_in_x += 1
                    d = np.float32(ds[y, x])
                    if d > c_025:
                        oz_buf[n_oz] = d
                        n_oz += 1
    if n_in_x < 50 or n_oz < 20:
        return False, 480.0, tcx
    oz_sub = oz_buf[:n_oz]
    k_z = int(0.35 * (n_oz - 1))
    z_p35 = float(np.partition(oz_sub, k_z)[k_z])
    if z_p35 >= tz - 0.10:
        return False, 480.0, tcx
    oy_sub = oy_buf[:n_in_x]
    k_y = int(0.10 * (n_in_x - 1))
    y_top = float(np.partition(oy_sub, k_y)[k_y])
    return True, y_top, sum_ox / float(n_in_x)


@_maybe_njit
def _dark_refine_peak_into_njit(
    hm_j: np.ndarray,
    hh: int,
    hw: int,
    x: int,
    y: int,
    vc: float,
    m00: float,
    m01: float,
    m02: float,
    m10: float,
    m11: float,
    m12: float,
    peaks: np.ndarray,
    j_out: int,
    k_out: int,
) -> None:
    """Exact DARK-Pose 2D log-Gaussian Hessian sub-pixel peak refiner + parabolic fallback + wing sharpness (NaN/Inf-safe!)."""
    if (not (vc == vc)) or vc < -1e20 or vc > 1e20:
        peaks[j_out, k_out, 0] = m02
        peaks[j_out, k_out, 1] = m12
        peaks[j_out, k_out, 2] = 0.0
        peaks[j_out, k_out, 3] = 0.0
        return
    px = float(x)
    py = float(y)
    dark_ok = False
    if 1 <= x < hw - 1 and 1 <= y < hh - 1 and vc > 0.05:
        v00 = float(hm_j[y - 1, x - 1]); l00 = math.log(v00 if (v00 == v00 and 1e-4 < v00 < 1e20) else 1e-4)
        v01 = float(hm_j[y - 1, x]);     l01 = math.log(v01 if (v01 == v01 and 1e-4 < v01 < 1e20) else 1e-4)
        v02 = float(hm_j[y - 1, x + 1]); l02 = math.log(v02 if (v02 == v02 and 1e-4 < v02 < 1e20) else 1e-4)
        v10 = float(hm_j[y, x - 1]);     l10 = math.log(v10 if (v10 == v10 and 1e-4 < v10 < 1e20) else 1e-4)
        l11 = math.log(vc if vc > 1e-4 else 1e-4)
        v12 = float(hm_j[y, x + 1]);     l12 = math.log(v12 if (v12 == v12 and 1e-4 < v12 < 1e20) else 1e-4)
        v20 = float(hm_j[y + 1, x - 1]); l20 = math.log(v20 if (v20 == v20 and 1e-4 < v20 < 1e20) else 1e-4)
        v21 = float(hm_j[y + 1, x]);     l21 = math.log(v21 if (v21 == v21 and 1e-4 < v21 < 1e20) else 1e-4)
        v22 = float(hm_j[y + 1, x + 1]); l22 = math.log(v22 if (v22 == v22 and 1e-4 < v22 < 1e20) else 1e-4)
        dx = 0.5 * (l12 - l10)
        dy = 0.5 * (l21 - l01)
        dxx = l12 - 2.0 * l11 + l10
        dyy = l21 - 2.0 * l11 + l01
        dxy = 0.25 * (l22 - l20 - l02 + l00)
        det = dxx * dyy - dxy * dxy
        if dxx < -1e-4 and dyy < -1e-4 and det > 1e-6:
            ox = -(dyy * dx - dxy * dy) / det
            oy = -(dxx * dy - dxy * dx) / det
            if abs(ox) <= 0.75 and abs(oy) <= 0.75:
                if ox < -0.55: ox = -0.55
                elif ox > 0.55: ox = 0.55
                if oy < -0.55: oy = -0.55
                elif oy > 0.55: oy = 0.55
                px += ox
                py += oy
                dark_ok = True
    if not dark_ok:
        if 1 <= x < hw - 1:
            vl = float(hm_j[y, x - 1]); vr = float(hm_j[y, x + 1])
            if (vl == vl) and (vr == vr) and abs(vl) < 1e20 and abs(vr) < 1e20:
                den = vl - 2.0 * vc + vr
                if abs(den) > 1e-5:
                    dx_p = 0.5 * (vl - vr) / den
                    if dx_p < -0.5: dx_p = -0.5
                    elif dx_p > 0.5: dx_p = 0.5
                    px += dx_p
        if 1 <= y < hh - 1:
            vu = float(hm_j[y - 1, x]); vd = float(hm_j[y + 1, x])
            if (vu == vu) and (vd == vd) and abs(vu) < 1e20 and abs(vd) < 1e20:
                den = vu - 2.0 * vc + vd
                if abs(den) > 1e-5:
                    dy_p = 0.5 * (vu - vd) / den
                    if dy_p < -0.5: dy_p = -0.5
                    elif dy_p > 0.5: dy_p = 0.5
                    py += dy_p

    wl = float(hm_j[y, x - 3 if x >= 3 else 0])
    wr = float(hm_j[y, x + 3 if x + 3 < hw else hw - 1])
    wu = float(hm_j[y - 3 if y >= 3 else 0, x])
    wd = float(hm_j[y + 3 if y + 3 < hh else hh - 1, x])
    if (not (wl == wl)) or abs(wl) > 1e20: wl = 0.0
    if (not (wr == wr)) or abs(wr) > 1e20: wr = 0.0
    if (not (wu == wu)) or abs(wu) > 1e20: wu = 0.0
    if (not (wd == wd)) or abs(wd) > 1e20: wd = 0.0
    wing = 0.25 * (wl + wr + wu + wd)
    denom = vc if vc > 0.08 else 0.08
    sh = (vc - wing) / denom
    if sh < 0.0: sh = 0.0
    elif sh > 1.0: sh = 1.0

    cx_c = (px + 0.5) * 4.0 - 0.5
    cy_c = (py + 0.5) * 4.0 - 0.5
    peaks[j_out, k_out, 0] = m00 * cx_c + m01 * cy_c + m02
    peaks[j_out, k_out, 1] = m10 * cx_c + m11 * cy_c + m12
    cv_cl = vc
    if cv_cl < 0.0: cv_cl = 0.0
    elif cv_cl > 1.0: cv_cl = 1.0
    peaks[j_out, k_out, 2] = cv_cl
    peaks[j_out, k_out, 3] = sh


@_maybe_njit
def _quickselect_f32_njit(buf: np.ndarray, n: int, k: int) -> float:
    """In-place O(N) 3-way Dutch-National-Flag quickselect returning exact k-th order statistic (zero heap alloc)."""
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
def _person_mask_bounds_and_zref_njit(
    person_mask: np.ndarray,
    ds0: np.ndarray,
    has_depth: bool,
) -> tuple[int, int, int, int, int, float]:
    """Single-pass person_mask bbox bounds + upper-torso 45th-percentile depth z_ref (replaces 2x np.nonzero + 2x np.percentile!)."""
    cnt = 0
    min_x = 160
    max_x = -1
    min_y = 120
    max_y = -1
    ys_buf = np.empty(19200, dtype=np.int32)
    for y in range(120):
        for x in range(160):
            if person_mask[y, x]:
                if x < min_x: min_x = x
                if x > max_x: max_x = x
                if y < min_y: min_y = y
                if y > max_y: max_y = y
                ys_buf[cnt] = y
                cnt += 1
    z_ref = 2.0
    if has_depth and cnt >= 20:
        # ys_buf is ALREADY sorted in non-decreasing y order by construction! Exact np.percentile(py_u, 45) in O(1)!
        f_y = 0.45 * float(cnt - 1)
        iy_lo = int(f_y)
        iy_hi = iy_lo + 1 if iy_lo + 1 < cnt else iy_lo
        y_cut = int(float(ys_buf[iy_lo]) + (f_y - float(iy_lo)) * float(ys_buf[iy_hi] - ys_buf[iy_lo]))

        c_032 = np.float32(0.32)
        pz_u = np.empty(cnt, dtype=np.float32)
        nu = 0
        for y in range(y_cut):
            for x in range(min_x, max_x + 1):
                if person_mask[y, x]:
                    d = np.float32(ds0[y, x])
                    if d > c_032:
                        pz_u[nu] = d
                        nu += 1
        if nu >= 15:
            f_z = 0.45 * float(nu - 1)
            iz_lo = int(f_z)
            iz_hi = iz_lo + 1 if iz_lo + 1 < nu else iz_lo
            g = f_z - float(iz_lo)
            b32 = np.float32(_quickselect_f32_njit(pz_u, nu, iz_hi))
            if iz_lo == iz_hi:
                a32 = b32
            else:
                mv = pz_u[0]
                for ii in range(1, iz_hi):
                    if pz_u[ii] > mv:
                        mv = pz_u[ii]
                a32 = mv
            diff32 = np.float32(b32 - a32)
            if g >= 0.5:
                z_ref = float(np.float32(b32 - np.float32(diff32 * np.float32(1.0 - g))))
            else:
                z_ref = float(np.float32(a32 + np.float32(diff32 * np.float32(g))))
        else:
            pz_all = np.empty(cnt, dtype=np.float32)
            na = 0
            for y in range(min_y, max_y + 1):
                for x in range(min_x, max_x + 1):
                    if person_mask[y, x]:
                        d = np.float32(ds0[y, x])
                        if d > c_032:
                            pz_all[na] = d
                            na += 1
            if na >= 15:
                f_z = 0.45 * float(na - 1)
                iz_lo = int(f_z)
                iz_hi = iz_lo + 1 if iz_lo + 1 < na else iz_lo
                g = f_z - float(iz_lo)
                b32 = np.float32(_quickselect_f32_njit(pz_all, na, iz_hi))
                if iz_lo == iz_hi:
                    a32 = b32
                else:
                    mv = pz_all[0]
                    for ii in range(1, iz_hi):
                        if pz_all[ii] > mv:
                            mv = pz_all[ii]
                    a32 = mv
                diff32 = np.float32(b32 - a32)
                if g >= 0.5:
                    z_ref = float(np.float32(b32 - np.float32(diff32 * np.float32(1.0 - g))))
                else:
                    z_ref = float(np.float32(a32 + np.float32(diff32 * np.float32(g))))
    return cnt, min_x, min_y, max_x, max_y, z_ref


@_maybe_njit
def _extract_vitpose_top3_peaks_njit(hm: np.ndarray, M_inv: np.ndarray) -> np.ndarray:
    """Zero-copy row-max-cached float32 DARK-Pose top-3 peak extractor (`(17, H, W)` -> `(17, 3, 4)` FP32, ~10x faster!)."""
    n_k, hh, hw = hm.shape
    peaks = np.full((17, 3, 4), -1.0, dtype=np.float32)
    if hh <= 0 or hw <= 0:
        return peaks
    m00 = float(M_inv[0, 0]); m01 = float(M_inv[0, 1]); m02 = float(M_inv[0, 2])
    m10 = float(M_inv[1, 0]); m11 = float(M_inv[1, 1]); m12 = float(M_inv[1, 2])
    lim_k = 17 if n_k >= 17 else n_k
    neg_inf = np.float32(-1e30)
    hi_lim = np.float32(1e20)
    thr16 = np.float32(0.16)
    rmax = np.empty(hh, dtype=np.float32)
    rarg = np.empty(hh, dtype=np.int32)

    for j in range(lim_k):
        hm_j = hm[j]
        bv0 = neg_inf
        y0 = 0
        x0 = 0
        # Pass k=0: single pure-float32 scan caching per-row max & argmax in L1!
        for yy in range(hh):
            rv = neg_inf
            rx = 0
            for xx in range(hw):
                v = hm_j[yy, xx]
                if v > rv:
                    rv = v
                    rx = xx
            if rv >= hi_lim:
                # Rare poisoned row (+Inf): rescan row safely excluding >= 1e20
                rv = neg_inf
                rx = 0
                for xx in range(hw):
                    v = hm_j[yy, xx]
                    if v > rv and v < hi_lim:
                        rv = v
                        rx = xx
            rmax[yy] = rv
            rarg[yy] = rx
            if rv > bv0:
                bv0 = rv
                y0 = yy
                x0 = rx
        _dark_refine_peak_into_njit(hm_j, hh, hw, x0, y0, float(bv0), m00, m01, m02, m10, m11, m12, peaks, j, 0)
        if j < 5 or bv0 < thr16:
            continue

        # Pass k=1: reuse cached rmax[yy] outside [y0-3..y0+3] (rescan ONLY <= 7 rows -> ~10x fewer pixels!)
        y0_lo = y0 - 3 if y0 >= 3 else 0
        y0_hi = y0 + 3 if y0 + 3 < hh else hh - 1
        x0_lo = x0 - 3
        x0_hi = x0 + 3
        bv1 = neg_inf
        y1 = 0
        x1 = 0
        for yy in range(hh):
            if y0_lo <= yy <= y0_hi:
                rv = neg_inf
                rx = 0
                for xx in range(hw):
                    if x0_lo <= xx <= x0_hi:
                        continue
                    v = hm_j[yy, xx]
                    if v > rv and v < hi_lim:
                        rv = v; rx = xx
                if rv > bv1:
                    bv1 = rv; y1 = yy; x1 = rx
            else:
                rv = rmax[yy]
                if rv > bv1:
                    bv1 = rv; y1 = yy; x1 = int(rarg[yy])
        if bv1 < thr16:
            continue
        _dark_refine_peak_into_njit(hm_j, hh, hw, x1, y1, float(bv1), m00, m01, m02, m10, m11, m12, peaks, j, 1)

        # Pass k=2: reuse cached rmax[yy] outside BOTH 7-row bands!
        y1_lo = y1 - 3 if y1 >= 3 else 0
        y1_hi = y1 + 3 if y1 + 3 < hh else hh - 1
        x1_lo = x1 - 3
        x1_hi = x1 + 3
        bv2 = neg_inf
        y2 = 0
        x2 = 0
        for yy in range(hh):
            in0 = (y0_lo <= yy <= y0_hi)
            in1 = (y1_lo <= yy <= y1_hi)
            if in0 or in1:
                rv = neg_inf
                rx = 0
                for xx in range(hw):
                    if (in0 and x0_lo <= xx <= x0_hi) or (in1 and x1_lo <= xx <= x1_hi):
                        continue
                    v = hm_j[yy, xx]
                    if v > rv and v < hi_lim:
                        rv = v; rx = xx
                if rv > bv2:
                    bv2 = rv; y2 = yy; x2 = rx
            else:
                rv = rmax[yy]
                if rv > bv2:
                    bv2 = rv; y2 = yy; x2 = int(rarg[yy])
        if bv2 < thr16:
            continue
        _dark_refine_peak_into_njit(hm_j, hh, hw, x2, y2, float(bv2), m00, m01, m02, m10, m11, m12, peaks, j, 2)

    return peaks


@_maybe_njit
def _decode_vitpose_top3_peaks_njit(
    hm: np.ndarray,
    M_inv: np.ndarray,
    scale_px: float,
    pred_xy: np.ndarray,
    has_pred: bool,
    person_mask: np.ndarray,
    has_pm: bool,
    occ_mask_dil: np.ndarray,
    has_occ: bool,
    torso_z: float,
    fx_rgb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fused single-call @njit DARK-Pose top-3 peak extraction + cross-joint Hungarian disambiguation!"""
    peaks = _extract_vitpose_top3_peaks_njit(hm, M_inv)
    return _decode_vitpose_peaks_njit(
        peaks, scale_px, pred_xy, has_pred, person_mask, has_pm, occ_mask_dil, has_occ, torso_z, fx_rgb,
    )


def _extract_vitpose_top3_peaks_numpy(hm: np.ndarray, M_inv: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy DARK-Pose top-3 peak extractor (bit-exact no-Numba fallback, NaN-safe!)."""
    n_k, hh, hw = hm.shape
    peaks = np.full((17, 3, 4), -1.0, dtype=np.float32)
    if hh <= 0 or hw <= 0:
        return peaks
    lim_k = min(17, n_k)
    hm_c = np.ascontiguousarray(hm[:lim_k], dtype=np.float32)
    finite_all = bool(np.all(np.isfinite(hm_c)))
    hm_scan = hm_c if finite_all else np.where(np.isfinite(hm_c), hm_c, -np.float32(1e30))

    m00, m01, m02 = float(M_inv[0, 0]), float(M_inv[0, 1]), float(M_inv[0, 2])
    m10, m11, m12 = float(M_inv[1, 0]), float(M_inv[1, 1]), float(M_inv[1, 2])

    def _refine_vec(j_idx: np.ndarray, yy: np.ndarray, xx: np.ndarray, vc: np.ndarray, k_out: int) -> None:
        if j_idx.size == 0:
            return
        px = xx.astype(np.float64)
        py = yy.astype(np.float64)
        vc64 = vc.astype(np.float64)
        valid_peak = np.isfinite(vc64) & (vc64 > -1e20)

        # DARK 3x3 log-Gaussian Hessian refinement on interior peaks with vc > 0.05
        dark_ok = np.zeros(j_idx.size, dtype=np.bool_)
        int_m = valid_peak & (xx >= 1) & (xx < hw - 1) & (yy >= 1) & (yy < hh - 1) & (vc64 > 0.05)
        if np.any(int_m):
            ji = j_idx[int_m]; yi = yy[int_m]; xi = xx[int_m]
            def _lg(arr: np.ndarray) -> np.ndarray:
                a64 = arr.astype(np.float64)
                return np.log(np.where(np.isfinite(a64) & (a64 > 1e-4), a64, 1e-4))
            l00 = _lg(hm_c[ji, yi - 1, xi - 1])
            l01 = _lg(hm_c[ji, yi - 1, xi])
            l02 = _lg(hm_c[ji, yi - 1, xi + 1])
            l10 = _lg(hm_c[ji, yi, xi - 1])
            l11 = np.log(np.maximum(vc64[int_m], 1e-4))
            l12 = _lg(hm_c[ji, yi, xi + 1])
            l20 = _lg(hm_c[ji, yi + 1, xi - 1])
            l21 = _lg(hm_c[ji, yi + 1, xi])
            l22 = _lg(hm_c[ji, yi + 1, xi + 1])
            dx = 0.5 * (l12 - l10)
            dy = 0.5 * (l21 - l01)
            dxx = l12 - 2.0 * l11 + l10
            dyy = l21 - 2.0 * l11 + l01
            dxy = 0.25 * (l22 - l20 - l02 + l00)
            det = dxx * dyy - dxy * dxy
            ok_d = (dxx < -1e-4) & (dyy < -1e-4) & (det > 1e-6)
            det_s = np.where(ok_d, det, 1.0)
            ox = -(dyy * dx - dxy * dy) / det_s
            oy = -(dxx * dy - dxy * dx) / det_s
            ok_d &= (np.abs(ox) <= 0.75) & (np.abs(oy) <= 0.75)
            idx_int = np.nonzero(int_m)[0]
            if np.any(ok_d):
                sel = idx_int[ok_d]
                px[sel] += np.clip(ox[ok_d], -0.55, 0.55)
                py[sel] += np.clip(oy[ok_d], -0.55, 0.55)
                dark_ok[sel] = True

        # Parabolic 1D fallback where DARK did not fire
        fb_m = valid_peak & (~dark_ok)
        if np.any(fb_m):
            fx_m = fb_m & (xx >= 1) & (xx < hw - 1)
            if np.any(fx_m):
                jf = j_idx[fx_m]; yf = yy[fx_m]; xf = xx[fx_m]
                vl = hm_c[jf, yf, xf - 1].astype(np.float64)
                vr = hm_c[jf, yf, xf + 1].astype(np.float64)
                ok_f = np.isfinite(vl) & np.isfinite(vr)
                den = vl - 2.0 * vc64[fx_m] + vr
                ok_f &= np.abs(den) > 1e-5
                den_s = np.where(ok_f, den, 1.0)
                px[fx_m] += np.where(ok_f, np.clip(0.5 * (vl - vr) / den_s, -0.5, 0.5), 0.0)
            fy_m = fb_m & (yy >= 1) & (yy < hh - 1)
            if np.any(fy_m):
                jf = j_idx[fy_m]; yf = yy[fy_m]; xf = xx[fy_m]
                vu = hm_c[jf, yf - 1, xf].astype(np.float64)
                vd = hm_c[jf, yf + 1, xf].astype(np.float64)
                ok_f = np.isfinite(vu) & np.isfinite(vd)
                den = vu - 2.0 * vc64[fy_m] + vd
                ok_f &= np.abs(den) > 1e-5
                den_s = np.where(ok_f, den, 1.0)
                py[fy_m] += np.where(ok_f, np.clip(0.5 * (vu - vd) / den_s, -0.5, 0.5), 0.0)

        xl = np.where(xx >= 3, xx - 3, 0)
        xr = np.where(xx + 3 < hw, xx + 3, hw - 1)
        yu = np.where(yy >= 3, yy - 3, 0)
        yd = np.where(yy + 3 < hh, yy + 3, hh - 1)
        wl = np.where(np.isfinite(hm_c[j_idx, yy, xl]), hm_c[j_idx, yy, xl].astype(np.float64), 0.0)
        wr = np.where(np.isfinite(hm_c[j_idx, yy, xr]), hm_c[j_idx, yy, xr].astype(np.float64), 0.0)
        wu = np.where(np.isfinite(hm_c[j_idx, yu, xx]), hm_c[j_idx, yu, xx].astype(np.float64), 0.0)
        wd = np.where(np.isfinite(hm_c[j_idx, yd, xx]), hm_c[j_idx, yd, xx].astype(np.float64), 0.0)
        wing = 0.25 * (wl + wr + wu + wd)
        sh = np.clip((vc64 - wing) / np.maximum(vc64, 0.08), 0.0, 1.0)
        cx_c = (px + 0.5) * 4.0 - 0.5
        cy_c = (py + 0.5) * 4.0 - 0.5
        peaks[j_idx, k_out, 0] = np.where(valid_peak, m00 * cx_c + m01 * cy_c + m02, m02).astype(np.float32)
        peaks[j_idx, k_out, 1] = np.where(valid_peak, m10 * cx_c + m11 * cy_c + m12, m12).astype(np.float32)
        peaks[j_idx, k_out, 2] = np.where(valid_peak, np.clip(vc64, 0.0, 1.0), 0.0).astype(np.float32)
        peaks[j_idx, k_out, 3] = np.where(valid_peak, sh, 0.0).astype(np.float32)

    # Pass k=0 vectorized across all lim_k joints simultaneously!
    flat0 = hm_scan.reshape(lim_k, -1)
    mi0 = np.argmax(flat0, axis=1)
    yy0 = mi0 // hw
    xx0 = mi0 - yy0 * hw
    j_all = np.arange(lim_k, dtype=np.intp)
    vc0 = hm_scan[j_all, yy0, xx0]
    _refine_vec(j_all, yy0, xx0, vc0, 0)

    # Passes k=1, 2 for body joints 5..16 with 7x7 NMS suppression
    if lim_k > 5:
        active_j = np.array([j for j in range(5, lim_k) if vc0[j] >= np.float32(0.16)], dtype=np.intp)
        if active_j.size > 0:
            work = hm_scan[active_j].copy()
            for ai, j in enumerate(active_j):
                y0, x0 = int(yy0[j]), int(xx0[j])
                work[ai, max(0, y0 - 3) : min(hh, y0 + 4), max(0, x0 - 3) : min(hw, x0 + 4)] = -np.float32(1e30)
            for k_out in (1, 2):
                mi = np.argmax(work.reshape(active_j.size, -1), axis=1)
                yy = mi // hw
                xx = mi - yy * hw
                ai_arr = np.arange(active_j.size, dtype=np.intp)
                vc = work[ai_arr, yy, xx]
                keep = vc >= 0.16
                if not np.any(keep):
                    break
                _refine_vec(active_j[keep], yy[keep], xx[keep], vc[keep], k_out)
                if k_out == 1:
                    active_j = active_j[keep]
                    work = work[keep]
                    yy_k = yy[keep]; xx_k = xx[keep]
                    for ai in range(active_j.size):
                        yk, xk = int(yy_k[ai]), int(xx_k[ai])
                        work[ai, max(0, yk - 3) : min(hh, yk + 4), max(0, xk - 3) : min(hw, xk + 4)] = -np.float32(1e30)
    return peaks


def _decode_vitpose_top3_peaks_numpy(
    hm: np.ndarray,
    M_inv: np.ndarray,
    scale_px: float,
    pred_xy: np.ndarray,
    has_pred: bool,
    person_mask: np.ndarray,
    has_pm: bool,
    occ_mask_dil: np.ndarray,
    has_occ: bool,
    torso_z: float,
    fx_rgb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy DARK-Pose top-3 peak extraction + disambiguation (no-Numba fallback)."""
    peaks = _extract_vitpose_top3_peaks_numpy(hm, M_inv)
    return _decode_vitpose_peaks_njit(
        peaks, scale_px, pred_xy, has_pred, person_mask, has_pm, occ_mask_dil, has_occ, torso_z, fx_rgb,
    )


def align_depth_to_rgb_120x160(depth_m: np.ndarray, z_ref: float, dcol: int, flip_depth_x: bool = True) -> np.ndarray:
    """Exact stereo-calibrated RGB-aligned depth grid (120, 160) in <0.03 ms (with thread-local frame cache!)."""
    if not depth_m.flags.c_contiguous:
        depth_m = np.ascontiguousarray(depth_m)
    h, w = depth_m.shape
    z = float(z_ref) if z_ref > 0.32 else 0.32
    key = (id(depth_m), h, w, int(round(z * 20.0)), int(dcol), bool(flip_depth_x))
    if getattr(_ALIGN_TLS, "key", None) == key and getattr(_ALIGN_TLS, "ref", None) is depth_m:
        return _ALIGN_TLS.out
    if _njit is not None:
        out = _align_depth_120x160_njit(
            depth_m, z, int(dcol), bool(flip_depth_x),
            _T_IR_X, _T_IR_Y, _T_IR_Z,
            FX_RGB, FY_RGB, CX_RGB, CY_RGB,
            FX_IR, FY_IR, CX_IR, CY_IR,
        )
    else:
        z_ir = z - _T_IR_Z
        if z_ir < 0.25:
            z_ir = 0.25
        inv_z_ir = 1.0 / z_ir
        if flip_depth_x and w == 640:
            x_ir = _U_UF_M_CX_640 * (z / FX_RGB) - _T_IR_X
        else:
            u_unflip = ((w - 1.0) - _U_R_160) if flip_depth_x else _U_R_160
            x_ir = (u_unflip - CX_RGB) * (z / FX_RGB) - _T_IR_X
        y_ir = _V_R_M_CY * (z / FY_RGB) - _T_IR_Y
        u_raw = (x_ir * (FX_IR * inv_z_ir)) + (CX_IR - 0.5 * float(dcol))
        u_d = np.rint(((w - 1.0) - u_raw) if flip_depth_x else u_raw).astype(np.int32)
        v_d = np.rint((y_ir * (FY_IR * inv_z_ir)) + CY_IR).astype(np.int32)
        valid_u = (u_d >= 0) & (u_d < w)
        valid_v = (v_d >= 0) & (v_d < h)
        iu = np.clip(u_d, 0, w - 1)
        iv = np.clip(v_d, 0, h - 1)
        out = depth_m[iv[:, None], iu[None, :]]
        if not np.all(valid_v):
            out[~valid_v, :] = 0.0
        if not np.all(valid_u):
            out[:, ~valid_u] = 0.0
    _ALIGN_TLS.key = key
    _ALIGN_TLS.ref = depth_m
    _ALIGN_TLS.out = out
    return out


@dataclass
class Pose2DResult:
    kpts_xy: np.ndarray                         # (17, 2) float32 pixel coordinates in 640x480 RGB
    kpts_conf: np.ndarray                       # (17,) float32 visibility confidence in [0, 1]
    rtm_conf: np.ndarray                        # (17,) float32 raw pose backbone peak confidence
    yolo_conf: np.ndarray                       # (17,) float32 semantic-person mask visibility proxy [0, 1]
    kpts_sigma: np.ndarray                      # (17,) float32 spatial uncertainty in pixels
    bbox_xyxy: np.ndarray | None                # (4,) float32 tracking crop box
    yolo_bbox: np.ndarray | None                # (4,) float32 semantic person bbox
    person_score: float
    used_detector: bool
    infer_ms: float
    # --- SOTA v3/v4/v5 Whole-Body 3D SimCC + Semantic & 3D Background Masks ---
    kpts_z_rel: np.ndarray | None = None        # (17,) float32 root-relative metric Z (-Z=toward cam, +Z=away)
    z_conf: np.ndarray | None = None            # (17,) float32 per-joint 3D depth reliability [0, 1]
    wholebody_xy: np.ndarray | None = None      # (133, 2) float32 whole-body 2D keypoints
    wholebody_z_rel: np.ndarray | None = None   # (133,) float32 whole-body root-relative metric Z
    wholebody_conf: np.ndarray | None = None    # (133,) float32 whole-body scores
    person_mask: np.ndarray | None = None       # (120, 160) bool pixel mask of tracked person (incl. peeking limbs)
    occluder_mask: np.ndarray | None = None     # (120, 160) bool pixel mask of foreground chairs/furniture
    occluder_mask_dil: np.ndarray | None = None # (120, 160) bool +1px dilated foreground chair mask for legs
    peek_feet_3d: dict[int, np.ndarray] = field(default_factory=dict)  # {15 or 16: metric 3D pos of peeking bare foot!}
    backbone: str = "vitpose-base"
    kpts_luma: np.ndarray | None = None         # (17,) float32 local 3x3 RGB luminance [0..255] for dark-cloth IR-hole detection
    sem_pr: np.ndarray | None = None            # (17,) float32 cached person_mask ratio around each keypoint
    sem_oc: np.ndarray | None = None            # (17,) float32 cached occluder_mask ratio around each keypoint


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _fast_pct(arr: np.ndarray, q: float) -> float:
    n = arr.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(arr.flat[0])
    k = int(q * (n - 1))
    return float(np.partition(arr, k)[k])


class DirectMLPoseEngine:
    """High-FPS GPU Global-Attention ViTPose / Whole-Body 3D Pose + Online 3D Background Engine on RX 6800S."""

    def __init__(
        self,
        device_id: int = 0,
        detect_interval: int = 6,
        backbone: BackboneType = "vitpose-base",
        seg_path: Path | None = None,
        rtm_path: Path | None = None,
        seg_device_id: int | None = None,
        use_chrono_gpu: bool = True,
        seg_use_gpu: bool = False,
        seg_model: str = "auto",
        seg_threads: int = 0,
        gpu_sync_mode: str = "fast",
        gpu_backend: str = "auto",
        allow_cpu_fallback: bool = False,
    ) -> None:
        self._requested_gpu_backend = str(gpu_backend or "auto").strip().lower()
        self.allow_cpu_fallback = bool(allow_cpu_fallback) or (self._requested_gpu_backend == "cpu")
        self.gpu_init_errors: list[str] = []
        self.is_cpu_only: bool = False
        self.cpu_fallback_active: bool = False
        self.cpu_fallback_reason: str = ""
        if detect_gpu_profile is not None:
            try:
                self.gpu_profile = detect_gpu_profile(
                    preferred_backend=gpu_backend, device_id=device_id, allow_chrono=use_chrono_gpu
                )
            except TypeError:
                self.gpu_profile = detect_gpu_profile(preferred_backend=gpu_backend, device_id=device_id)
        else:
            self.gpu_profile = None
        if self.gpu_profile is not None and getattr(self.gpu_profile, "gpu_init_errors", ()):
            self.gpu_init_errors.extend(self.gpu_profile.gpu_init_errors)
        self.device_id = device_id if self.gpu_profile is None else (device_id if device_id != 0 else self.gpu_profile.device_id)
        if seg_device_id is None:
            self.seg_device_id = (
                self.gpu_profile.secondary_igpu_id
                if (self.gpu_profile is not None and self.gpu_profile.secondary_igpu_id is not None)
                else self.device_id
            )
        else:
            self.seg_device_id = seg_device_id
        self.detect_interval = detect_interval
        self.backbone: BackboneType = backbone
        prof_be = self.gpu_profile.backend if self.gpu_profile is not None else ""
        want_cuda = (gpu_backend in ("chrono_cuda", "nvidia")) or (prof_be == "chrono_cuda")
        want_rocm = (
            (prof_be == "chrono_rocm")
            or (gpu_backend in ("chrono_rocm", "rocm", "hip", "amd", "igpu", "amd_igpu"))
            or (self.gpu_profile is None and gpu_backend == "auto")
        )
        self.use_chrono_gpu = use_chrono_gpu and (want_cuda or want_rocm)
        self.seg_use_gpu = seg_use_gpu
        self.seg_model = seg_model.lower()
        self.gpu_faulted = False

        if self.seg_model == "off":
            seg_path = None
            self.use_seg = False
        else:
            if seg_path is None:
                if self.seg_model == "n" and (MODELS_DIR / "yolo11n-seg.onnx").exists():
                    seg_path = MODELS_DIR / "yolo11n-seg.onnx"
                elif self.seg_model == "s" and (MODELS_DIR / "yolo11s-seg.onnx").exists():
                    seg_path = MODELS_DIR / "yolo11s-seg.onnx"
                elif (MODELS_DIR / "yolo11s-seg.onnx").exists():
                    seg_path = MODELS_DIR / "yolo11s-seg.onnx"
                elif (MODELS_DIR / "yolo11n-seg.onnx").exists():
                    seg_path = MODELS_DIR / "yolo11n-seg.onnx"
                else:
                    seg_path = MODELS_DIR / "yolo11n-pose.onnx"
            self.use_seg = "seg" in seg_path.name.lower()

        if rtm_path is None:
            if backbone == "vitpose-plus-base" and (MODELS_DIR / "vitpose_plus_base_dml_fp16.onnx").exists():
                rtm_path = MODELS_DIR / "vitpose_plus_base_dml_fp16.onnx"
            elif backbone == "vitpose-plus-small" and (MODELS_DIR / "vitpose_plus_small_fp16.onnx").exists():
                rtm_path = MODELS_DIR / "vitpose_plus_small_fp16.onnx"
            elif backbone == "vitpose-plus-large" and (MODELS_DIR / "vitpose_plus_large_dml_fp16.onnx").exists():
                rtm_path = MODELS_DIR / "vitpose_plus_large_dml_fp16.onnx"
            elif backbone == "vitpose-base" and (MODELS_DIR / "vitpose_base_dml_fp16.onnx").exists():
                rtm_path = MODELS_DIR / "vitpose_base_dml_fp16.onnx"
            elif backbone == "vitpose-small" and (MODELS_DIR / "vitpose_small_dml_fp16.onnx").exists():
                rtm_path = MODELS_DIR / "vitpose_small_dml_fp16.onnx"
            elif backbone == "rtmw3d-l" and (MODELS_DIR / "rtmw3d_l_fp16.onnx").exists():
                rtm_path = MODELS_DIR / "rtmw3d_l_fp16.onnx"
            elif backbone == "rtmw3d-x" and (MODELS_DIR / "rtmw3d_x_fp16w.onnx").exists():
                rtm_path = MODELS_DIR / "rtmw3d_x_fp16w.onnx"
            elif (MODELS_DIR / "vitpose_base_dml_fp16.onnx").exists():
                self.backbone = "vitpose-base"
                rtm_path = MODELS_DIR / "vitpose_base_dml_fp16.onnx"
            elif (MODELS_DIR / "rtmw3d_l_fp16.onnx").exists():
                self.backbone = "rtmw3d-l"
                rtm_path = MODELS_DIR / "rtmw3d_l_fp16.onnx"
            else:
                self.backbone = "rtmpose-m"
                rtm_path = MODELS_DIR / "rtmpose_m_256x192.onnx"

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = False
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        provs_pose = [("DmlExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"]
        provs_seg = [("DmlExecutionProvider", {"device_id": self.seg_device_id}), "CPUExecutionProvider"]

        self._rtm_path = rtm_path
        self._ort_so = so
        self._provs_pose = provs_pose
        self._chrono_vit = None
        self.rtm_sess = None
        self._rtm_accel = None
        self.rtm_in = ""
        self._pose_active_provider = ""
        if (
            self.use_chrono_gpu
            and ChronoViTPoseHIP is not None
            and self.backbone in ("vitpose-plus-base", "vitpose-plus-small", "vitpose-base", "vitpose-small")
        ):
            if want_cuda and is_chrono_cuda_available(self.device_id):
                try:
                    self._chrono_vit = ChronoViTPoseHIP(rtm_path, device_id=self.device_id, backend="cuda")
                    set_chrono_sync_mode(gpu_sync_mode, device_id=self.device_id)
                    self._pose_active_provider = f"ChronoCUDA({self._chrono_vit.rt.arch})"
                except Exception as e:
                    err_s = f"Chrono-CUDA ViTPose init failed: {e}"
                    self.gpu_init_errors.append(err_s)
                    print(f"[!] {err_s}; falling back to auto-detected GPU ORT provider.", file=sys.stderr, flush=True)
                    self._chrono_vit = None
            elif want_rocm and is_chrono_rocm_available(self.device_id):
                try:
                    self._chrono_vit = ChronoViTPoseHIP(rtm_path, device_id=self.device_id)
                    set_chrono_sync_mode(gpu_sync_mode, device_id=self.device_id)
                    self._pose_active_provider = f"ChronoROCm({self._chrono_vit.rt.arch})"
                except Exception as e:
                    err_s = f"Chrono-ROCm ViTPose init failed: {e}"
                    self.gpu_init_errors.append(err_s)
                    print(f"[!] {err_s}; falling back to auto-detected GPU ORT provider.", file=sys.stderr, flush=True)
                    self._chrono_vit = None

        if self._chrono_vit is None:
            _require_pose_gpu = (self._requested_gpu_backend != "cpu") and (not self.allow_cpu_fallback)
            if create_optimized_ort_session is not None and self.gpu_profile is not None:
                try:
                    self.rtm_sess, self._pose_active_provider = create_optimized_ort_session(
                        rtm_path,
                        profile=self.gpu_profile,
                        role=("cpu" if self._requested_gpu_backend == "cpu" else "pose"),
                        device_id_override=self.device_id,
                        cache_dir=MODELS_DIR / "trt_cache",
                        require_gpu=_require_pose_gpu,
                    )
                except Exception as exc:
                    if self.gpu_init_errors and hasattr(exc, "reasons"):
                        # Preserve upstream Chrono errors alongside ORT GPU failure details!
                        from gpu_autotune import GpuInitializationError

                        if isinstance(exc, GpuInitializationError):
                            all_reasons = tuple(dict.fromkeys([*self.gpu_init_errors, *exc.reasons]))
                            raise GpuInitializationError(
                                f"GPU initialization failed for pose ({Path(rtm_path).name}) — CPU ONLY fallback blocked: "
                                f"{' | '.join(all_reasons[-3:])}",
                                component="pose",
                                reasons=all_reasons,
                                detected_gpus=exc.detected_gpus,
                                attempted_providers=exc.attempted_providers,
                            ) from exc
                    raise
                _register_session_dml_device(self.rtm_sess, self._pose_active_provider, self.device_id)
                if AcceleratedORTSession is not None:
                    self._rtm_accel = AcceleratedORTSession(self.rtm_sess, self._pose_active_provider, device_id=self.device_id)
            else:
                self.rtm_sess = ort.InferenceSession(
                    str(rtm_path), sess_options=so, providers=(["CPUExecutionProvider"] if self._requested_gpu_backend == "cpu" else provs_pose),
                    disabled_optimizers=["SimplifiedLayerNormFusion"],
                )
                self._pose_active_provider = (self.rtm_sess.get_providers() or ["CPUExecutionProvider"])[0]
                _register_session_dml_device(self.rtm_sess, self._pose_active_provider, self.device_id)
            self.rtm_in = self.rtm_sess.get_inputs()[0].name

        if self._chrono_vit is None and self._pose_active_provider == "CPUExecutionProvider":
            self.is_cpu_only = True
            if self._requested_gpu_backend != "cpu":
                self.cpu_fallback_active = True
                try:
                    from gpu_autotune import get_last_ort_gpu_fallback_reason
                    _ort_fb = get_last_ort_gpu_fallback_reason()
                    if _ort_fb:
                        self.gpu_init_errors.append(_ort_fb)
                except Exception:
                    pass
                self.cpu_fallback_reason = " | ".join(dict.fromkeys(self.gpu_init_errors)) or (
                    f"No GPU execution provider could initialize for {Path(rtm_path).name}."
                )
                print(
                    f"[ERROR] [Kononect GPU] WARNING — POSE ENGINE FELL BACK TO CPU ONLY: {self.cpu_fallback_reason}",
                    file=sys.stderr,
                    flush=True,
                )
                if not self.allow_cpu_fallback:
                    from gpu_autotune import GpuInitializationError

                    raise GpuInitializationError(
                        f"GPU initialization failed for pose ({Path(rtm_path).name}) — CPU ONLY fallback blocked: {self.cpu_fallback_reason}",
                        component="pose",
                        reasons=tuple(dict.fromkeys(self.gpu_init_errors)) or (self.cpu_fallback_reason,),
                        detected_gpus=(
                            tuple(a.name for a in self.gpu_profile.adapters)
                            if (self.gpu_profile is not None and self.gpu_profile.adapters)
                            else ()
                        ),
                    )
            else:
                print("[!] [Kononect GPU] WARNING: Running in explicit CPU ONLY mode (--gpu cpu).", file=sys.stderr, flush=True)

        # Semantic segmentation backend (auto-offloads onto secondary iGPU when available -> 0% dGPU contention!):
        self.det_sess = None
        self._det_accel = None
        self.det_in = ""
        self.det_in_h = 480
        self.det_in_w = 640
        if seg_path is not None and self._chrono_vit is not None:
            # Same runtime and same card as the pose network: no DirectML, no second graphics chip, exact results
            try:
                from kononect.chrono_gpu_detector import ChronoYoloSession

                self.det_sess = ChronoYoloSession(seg_path, device_id=self.device_id)
            except Exception as exc:
                print(f"[Kononect GPU] Chrono person detector unavailable ({exc}); using ONNX Runtime", file=sys.stderr, flush=True)
        if self.det_sess is not None:
            self.seg_device_id = self.device_id
            self.seg_backend_label = f"Chrono-Seg({'11n' if '11n' in seg_path.name.lower() else '11s'})"
        elif seg_path is None:
            self.seg_backend_label = "NoSeg"
        elif (not self.seg_use_gpu) and (
            self._chrono_vit is not None or self._pose_active_provider == "DmlExecutionProvider"
        ):
            # Single-GPU DirectML & Chrono-ROCm without secondary iGPU: run async YOLO11-Seg on low-thread CPU
            # (~20 ms at 2-3 Hz asynchronously, 0% DML0 lock contention so ViTPose never stalls every 6 frames!)
            so_cpu = ort.SessionOptions()
            so_cpu.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so_cpu.intra_op_num_threads = seg_threads if seg_threads > 0 else (2 if "11n" in seg_path.name.lower() else 4)
            so_cpu.inter_op_num_threads = 1
            so_cpu.add_session_config_entry("session.intra_op.allow_spinning", "0")
            so_cpu.add_session_config_entry("session.inter_op.allow_spinning", "0")
            self.det_sess = ort.InferenceSession(str(seg_path), sess_options=so_cpu, providers=["CPUExecutionProvider"])
            tag_sz = "11n" if "11n" in seg_path.name.lower() else "11s"
            self.seg_backend_label = f"CPU-Seg({tag_sz})"
        else:
            tag_sz = "11n" if "11n" in seg_path.name.lower() else "11s"
            try:
                if create_optimized_ort_session is not None and self.gpu_profile is not None:
                    self.det_sess, seg_act = create_optimized_ort_session(
                        seg_path,
                        profile=self.gpu_profile,
                        role="seg",
                        device_id_override=(self.seg_device_id if self.seg_use_gpu else None),
                        cache_dir=MODELS_DIR / "trt_cache",
                    )
                    _register_session_dml_device(self.det_sess, seg_act, self.seg_device_id)
                    if AcceleratedORTSession is not None:
                        seg_dev = self.seg_device_id if (self.seg_use_gpu and self.seg_device_id is not None) else self.device_id
                        self._det_accel = AcceleratedORTSession(self.det_sess, seg_act, device_id=seg_dev)
                    short_seg = seg_act.replace("ExecutionProvider", "")
                    if short_seg == "Dml":
                        short_seg = f"DML{self.seg_device_id}"
                    self.seg_backend_label = f"{short_seg}-Seg({tag_sz})"
                else:
                    self.det_sess = ort.InferenceSession(
                        str(seg_path), sess_options=so, providers=provs_seg, disabled_optimizers=["SimplifiedLayerNormFusion"]
                    )
                    _register_session_dml_device(
                        self.det_sess, (self.det_sess.get_providers() or ["CPU"])[0], self.seg_device_id,
                    )
                    self.seg_backend_label = f"DML{self.seg_device_id}-Seg({tag_sz})"
            except Exception:
                self.seg_device_id = self.device_id
                self.det_sess = ort.InferenceSession(str(seg_path), sess_options=so, providers=["CPUExecutionProvider"])
                self.seg_backend_label = f"CPU-Seg({tag_sz})"
        if self.det_sess is not None:
            self.det_in = self.det_sess.get_inputs()[0].name
            det_shape = self.det_sess.get_inputs()[0].shape
            self.det_in_h = int(det_shape[2]) if isinstance(det_shape[2], int) and det_shape[2] > 0 else 480
            self.det_in_w = int(det_shape[3]) if isinstance(det_shape[3], int) and det_shape[3] > 0 else 640

        if self._chrono_vit is not None:
            c_be = getattr(getattr(self._chrono_vit, "rt", None), "backend", "rocm")
            c_tag = "Chrono-CUDA" if c_be == "cuda" else "Chrono-ROCm"
            self.backend_label = f"{c_tag}({self._chrono_vit.rt.arch})+{self.seg_backend_label}"
        elif self.is_cpu_only:
            cpu_tag = "CPU ONLY [GPU FALLBACK]" if self.cpu_fallback_active else "CPU ONLY"
            self.backend_label = f"{cpu_tag}+{self.seg_backend_label}"
        elif self.gpu_profile is not None:
            short_p = self._pose_active_provider.replace("ExecutionProvider", "")
            self.backend_label = f"{short_p}({self.gpu_profile.arch_name})+{self.seg_backend_label}"
        else:
            self.backend_label = f"ORT+{self.seg_backend_label}"
        self.rtm_in_h = 384 if self.backbone.startswith("rtmw3d") else 256
        self.rtm_in_w = 288 if self.backbone.startswith("rtmw3d") else 192

        self._det_canvas = np.full((self.det_in_h, self.det_in_w, 3), 114, dtype=np.uint8)
        self._det_blob = np.empty((1, 3, self.det_in_h, self.det_in_w), dtype=np.float32)
        self._vit_crop_buf = np.empty((self.rtm_in_h, self.rtm_in_w, 3), dtype=np.uint8)
        self._vit_inp_buf = np.empty((1, 3, self.rtm_in_h, self.rtm_in_w), dtype=np.float32)
        self._vit_batch_buf: np.ndarray | None = None
        self._morph3 = np.ones((3, 3), dtype=np.uint8)
        self._morph7 = np.ones((7, 7), dtype=np.uint8)
        self._seg_lock = threading.Lock()
        self.reset()
        self._warmup()

    def close(self) -> None:
        if self._chrono_vit is not None:
            self._chrono_vit.close()
            self._chrono_vit = None

    def reset(self) -> None:
        self._frame_idx = 0
        self._frames_since_seg = 99
        self._last_bbox: np.ndarray | None = None
        self._last_yolo_bbox: np.ndarray | None = None
        self._last_person_mask: np.ndarray | None = None
        self._last_occ_mask: np.ndarray | None = None
        self._last_occ_mask_dil: np.ndarray | None = None
        self._last_all_furn_mask_dil: np.ndarray | None = None
        self._last_seg_kpts: np.ndarray | None = None
        self._last_person_score: float = 0.0
        self._last_pose_valid: bool = False
        self._misses = 0
        self._pm_dil_src_id: int = -1
        self._pm_dil_cache: np.ndarray | None = None
        self._pm_stats_cache: tuple[float, float, float, int] | None = None
        # Causal online static room background depth map (120x160 RGB-aligned meters)
        self._bg_depth = np.zeros((120, 160), dtype=np.float32)
        self._bg_frames = 0
        self._bg_cache_ctr = 0
        self._bg_cache_pm_id: int = -1
        self._bg_cache_bounds: tuple[int, int, int, int] | None = None
        self._bg_cache_eff_pm: np.ndarray | None = None
        self._bg_cache_peek_feet: dict[int, np.ndarray] = {}
        # 3D-depth-verified foreground furniture memory (persists chair mask even when hands grab backrest!)
        self._occ_mem_z = np.zeros((120, 160), dtype=np.float32)
        self._occ_mem_age = np.zeros((120, 160), dtype=np.int16)

    def _run_rtm(self, inp: np.ndarray) -> list[np.ndarray]:
        if self._rtm_accel is not None and self._rtm_accel.sess is self.rtm_sess:
            return self._rtm_accel.run_single(inp)
        if get_dml_device_lock is not None and self._pose_active_provider == "DmlExecutionProvider":
            with get_dml_device_lock(self.device_id):
                return self.rtm_sess.run(None, {self.rtm_in: inp})
        return self.rtm_sess.run(None, {self.rtm_in: inp})

    def _run_det(self, inp: np.ndarray) -> list[np.ndarray]:
        if self._det_accel is not None and self._det_accel.sess is self.det_sess:
            return self._det_accel.run_single(inp)
        _det_provs = self.det_sess.get_providers() if self.det_sess is not None else []
        if get_dml_device_lock is not None and _det_provs and _det_provs[0] == "DmlExecutionProvider":
            seg_dev = self.seg_device_id if self.seg_device_id is not None else self.device_id
            with get_dml_device_lock(seg_dev):
                return self.det_sess.run(None, {self.det_in: inp})
        return self.det_sess.run(None, {self.det_in: inp})

    def _fill_det_blob(self, src_bgr: np.ndarray) -> np.ndarray:
        """Fill persistent `(1, 3, det_in_h, det_in_w)` float32 input blob in-place (zero OS page-fault alloc!)."""
        if _njit is not None and src_bgr.flags.c_contiguous:
            _bgr_to_nchw_lut_njit(src_bgr, _LUT_INV255, self._det_blob)
            return self._det_blob
        self._det_blob[0, 0] = _LUT_INV255[src_bgr[:, :, 2]]
        self._det_blob[0, 1] = _LUT_INV255[src_bgr[:, :, 1]]
        self._det_blob[0, 2] = _LUT_INV255[src_bgr[:, :, 0]]
        return self._det_blob

    def _prep_vitpose_crop_into(self, rgb_bgr: np.ndarray, bbox: np.ndarray, out_chw: np.ndarray) -> np.ndarray:
        """Zero-allocation ViTPose affine warp + LUT ImageNet normalization into `out_chw[3, H, W]` -> `M_inv`."""
        w_in, h_in = float(self.rtm_in_w), float(self.rtm_in_h)
        h_img, w_img = rgb_bgr.shape[:2]
        if bbox is None or len(bbox) < 4:
            x1, y1, x2, y2 = 0.0, 0.0, float(w_img), float(h_img)
        else:
            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
                x1, y1, x2, y2 = 0.0, 0.0, float(w_img), float(h_img)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = (x2 - x1 if (x2 - x1) > 32.0 else 32.0) * 1.24
        bh = (y2 - y1 if (y2 - y1) > 32.0 else 32.0) * 1.22
        aspect = w_in / h_in
        if bw > bh * aspect:
            bh = bw / aspect
        else:
            bw = bh * aspect
        ox = cx - 0.5 * bw
        oy = cy - 0.5 * bh
        sx = w_in / bw
        sy = h_in / bh
        M = np.array([[sx, 0.0, -ox * sx], [0.0, sy, -oy * sy]], dtype=np.float32)
        M_inv = np.array([[bw / w_in, 0.0, ox], [0.0, bh / h_in, oy]], dtype=np.float32)
        cv2.warpAffine(
            rgb_bgr, M, (self.rtm_in_w, self.rtm_in_h),
            dst=self._vit_crop_buf, flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114),
        )
        if _njit is not None:
            _crop_bgr_to_vit_chw_lut_njit(self._vit_crop_buf, _VIT_LUT_R, _VIT_LUT_G, _VIT_LUT_B, out_chw)
        else:
            out_chw[0] = _VIT_LUT_R[self._vit_crop_buf[:, :, 2]]
            out_chw[1] = _VIT_LUT_G[self._vit_crop_buf[:, :, 1]]
            out_chw[2] = _VIT_LUT_B[self._vit_crop_buf[:, :, 0]]
        return M_inv

    def _warmup(self) -> None:
        if self.det_sess is not None:
            self._run_det(np.zeros((1, 3, self.det_in_h, self.det_in_w), dtype=np.float32))
        if self.rtm_sess is not None:
            self._run_rtm(np.zeros((1, 3, self.rtm_in_h, self.rtm_in_w), dtype=np.float32))
        if _njit is not None:
            # Warm up compiled CPU kernels during init so live frames never hit cold JIT pauses
            d0 = np.zeros((480, 640), dtype=np.float32)
            rgb0 = np.zeros((480, 640, 3), dtype=np.uint8)
            ds0 = _align_depth_120x160_njit(
                d0, 1.8, 0, True, _T_IR_X, _T_IR_Y, _T_IR_Z,
                FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR,
            )
            bg0 = np.zeros((120, 160), dtype=np.float32)
            _pm_stats_njit(_DUMMY_MASK_120)
            _bg_update_and_extract_cand_njit(
                ds0, bg0, _DUMMY_MASK_120, _DUMMY_MASK_120, _DUMMY_MASK_120, False,
                _DUMMY_MASK_120, False, rgb0, False,
                1, True, 0, 4, 0, 4, 0.35, 2.5,
            )
            lbl0 = np.zeros((4, 4), dtype=np.int32)
            _peek_overlap_and_merge_njit(lbl0, _DUMMY_MASK_120, 2, 0, 0)
            _apply_accepted_peek_blobs_njit(_DUMMY_MASK_120, lbl0, np.zeros(2, dtype=np.bool_), 0, 0)
            _bgr_to_nchw_lut_njit(np.zeros((4, 4, 3), dtype=np.uint8), _LUT_INV255, np.empty((1, 3, 4, 4), dtype=np.float32))
            _crop_bgr_to_vit_chw_lut_njit(np.zeros((4, 4, 3), dtype=np.uint8), _VIT_LUT_R, _VIT_LUT_G, _VIT_LUT_B, np.empty((3, 4, 4), dtype=np.float32))
            _decode_mask_roi_njit(np.zeros((32, 120, 160), dtype=np.float32), np.zeros(32, dtype=np.float32), 0, 2, 0, 2, 0.0)
            _bg_fg_ratio_box_njit(ds0, bg0, rgb0, True, 0, 0, 2, 2)
            _update_occ_mem_and_filter_njit(
                np.zeros((120, 160), dtype=np.bool_), np.zeros((120, 160), dtype=np.bool_),
                ds0, np.zeros((120, 160), dtype=np.float32), np.zeros((120, 160), dtype=np.int16), 1.8,
            )
            _chair_below_stats_njit(_DUMMY_MASK_120, ds0, 320.0, 100.0, 1.8)
            _person_mask_bounds_and_zref_njit(_DUMMY_MASK_120, ds0, True)
            hm0 = np.zeros((17, 64, 48), dtype=np.float32)
            hm0[:, 32, 24] = 0.85
            minv0 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            _decode_vitpose_top3_peaks_njit(
                hm0, minv0, 1.0, _DUMMY_PRED_17, True, _DUMMY_MASK_120, True, _DUMMY_MASK_120, True, 1.8, FX_RGB,
            )
            _pose_postprocess_17_njit(
                rgb0, _DUMMY_PRED_17, np.full(17, 0.8, dtype=np.float32),
                _DUMMY_MASK_120, _DUMMY_MASK_120, _DUMMY_MASK_120, True, True,
            )

    @staticmethod
    def _estimate_bbox_from_depth(depth_m: np.ndarray | None, dcol: int = 0) -> tuple[np.ndarray | None, float]:
        """Ultra-fast (<0.12 ms) zero-YOLO foreground person bbox from RGB-aligned Kinect depth."""
        if depth_m is None:
            return np.array([120.0, 20.0, 520.0, 470.0], dtype=np.float32), 0.60
        ds = align_depth_to_rgb_120x160(depth_m, 1.85, dcol)
        valid = (ds > 0.35) & (ds < 3.60)
        vals = ds[valid]
        if vals.size < 80:
            return np.array([120.0, 20.0, 520.0, 470.0], dtype=np.float32), 0.50
        z_fg = _fast_pct(vals, 0.25)
        fg = valid & (ds >= max(0.32, z_fg - 0.35)) & (ds <= z_fg + 0.55)
        ys, xs = np.nonzero(fg)
        if ys.size < 60:
            return np.array([120.0, 20.0, 520.0, 470.0], dtype=np.float32), 0.50
        x1 = max(0.0, float(xs.min() * 4 - 24))
        y1 = max(0.0, float(ys.min() * 4 - 24))
        x2 = min(640.0, float((xs.max() + 1) * 4 + 24))
        y2 = min(480.0, float((ys.max() + 1) * 4 + 24))
        return np.array([x1, y1, max(x1 + 64.0, x2), max(y1 + 64.0, y2)], dtype=np.float32), 0.85

    def _propose_person_from_bg_depth(
        self,
        depth_m: np.ndarray | None,
        dcol: int = 0,
        occ_mask: np.ndarray | None = None,
        rgb_bgr: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, float, np.ndarray | None]:
        """3D Depth-Background-Subtraction (+ dark-cloth IR-shadow) person proposal fallback!"""
        if depth_m is None or self._bg_frames < 8:
            return None, 0.0, None
        z_align = 1.75
        if self._last_person_mask is not None and np.any(self._last_person_mask):
            ds_tmp = align_depth_to_rgb_120x160(depth_m, 1.75, dcol)
            pz = ds_tmp[self._last_person_mask & (ds_tmp > 0.32)]
            if pz.size >= 15:
                z_align = _clamp(_fast_pct(pz, 0.45), 0.45, 3.40)
        ds = align_depth_to_rgb_120x160(depth_m, z_align, dcol)
        fg = (ds > 0.35) & (ds < 3.50) & (self._bg_depth > 0.42) & (ds < self._bg_depth - 0.18)
        # Black/dark-clothing IR-absorption shadow rescue: a static room wall (bg > 0.48m) that vanished to
        # 0.0m depth while turning dark in RGB (luma < 64) is physically guaranteed foreground dark fabric!
        if rgb_bgr is not None and rgb_bgr.shape[0] == 480 and rgb_bgr.shape[1] == 640 and self._bg_frames >= 16:
            dark_120 = (rgb_bgr[2::4, 2::4, 0].astype(np.uint16) + rgb_bgr[2::4, 2::4, 1] + rgb_bgr[2::4, 2::4, 2]) < 192
            fg |= (ds < 0.25) & (self._bg_depth > 0.48) & dark_120
        has_mem = self._occ_mem_z > 0.25
        if np.any(has_mem):
            fg &= ~(has_mem & (np.abs(ds - self._occ_mem_z) < 0.15))
        if occ_mask is not None and np.any(occ_mask):
            fg &= ~occ_mask
        min_fg_px = 120 if self._last_bbox is None else 50
        if int(np.count_nonzero(fg)) < min_fg_px:
            return None, 0.0, None

        n_lbl, lbls, stats, centroids = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        best_cid = -1
        best_rank = -1.0
        best_z = z_align
        prev_cx = 0.5 * float(self._last_bbox[0] + self._last_bbox[2]) if self._last_bbox is not None else 320.0
        prev_cy = 0.5 * float(self._last_bbox[1] + self._last_bbox[3]) if self._last_bbox is not None else 240.0
        has_prev = self._last_bbox is not None

        for cid in range(1, n_lbl):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_fg_px:
                continue
            cm = (lbls == cid)
            cz_vals = ds[cm]
            cz_pos = cz_vals[cz_vals > 0.30]
            cz = _fast_pct(cz_pos, 0.45) if cz_pos.size >= 10 else z_align
            if not (0.38 <= cz <= 3.40):
                continue
            rank = float(area)
            if has_prev and self._last_pose_valid:
                cx_px = float(centroids[cid, 0]) * 4.0
                cy_px = float(centroids[cid, 1]) * 4.0
                dist_px = math.hypot(cx_px - prev_cx, cy_px - prev_cy)
                rank *= (1.0 + 0.85 * math.exp(-dist_px / 180.0))
            if rank > best_rank:
                best_rank = rank
                best_cid = cid
                best_z = cz

        if best_cid < 0:
            return None, 0.0, None

        blob = (lbls == best_cid)
        bx0 = int(stats[best_cid, cv2.CC_STAT_LEFT])
        by0 = int(stats[best_cid, cv2.CC_STAT_TOP])
        bx1 = bx0 + int(stats[best_cid, cv2.CC_STAT_WIDTH])
        by1 = by0 + int(stats[best_cid, cv2.CC_STAT_HEIGHT])
        # Merge nearby detached limbs (hands/feet/head) at compatible depth within 18 grid cells (72 RGB px)
        for cid in range(1, n_lbl):
            if cid == best_cid:
                continue
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 12:
                continue
            cx0 = int(stats[cid, cv2.CC_STAT_LEFT])
            cy0 = int(stats[cid, cv2.CC_STAT_TOP])
            cx1 = cx0 + int(stats[cid, cv2.CC_STAT_WIDTH])
            cy1 = cy0 + int(stats[cid, cv2.CC_STAT_HEIGHT])
            gap_x = max(0, max(bx0 - cx1, cx0 - bx1))
            gap_y = max(0, max(by0 - cy1, cy0 - by1))
            if gap_x <= 18 and gap_y <= 18:
                cm = (lbls == cid)
                cz = _fast_pct(ds[cm], 0.50)
                if abs(cz - best_z) <= 0.55:
                    blob |= cm

        ys, xs = np.nonzero(blob)
        if ys.size < 50:
            return None, 0.0, None
        x1 = max(0.0, float(xs.min() * 4 - 24))
        y1 = max(0.0, float(ys.min() * 4 - 24))
        x2 = min(640.0, float((xs.max() + 1) * 4 + 24))
        y2 = min(480.0, float((ys.max() + 1) * 4 + 24))
        box = np.array([x1, y1, max(x1 + 64.0, x2), max(y1 + 64.0, y2)], dtype=np.float32)
        return box, 0.58, blob

    @staticmethod
    def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.50, max_k: int = 8) -> list[int]:
        n = int(scores.size)
        if n == 0 or max_k <= 0:
            return []
        if max_k == 1:
            return [int(np.argmax(scores))]
        x1 = boxes[:, 0].astype(np.float64, copy=False)
        y1 = boxes[:, 1].astype(np.float64, copy=False)
        x2 = boxes[:, 2].astype(np.float64, copy=False)
        y2 = boxes[:, 3].astype(np.float64, copy=False)
        areas = np.maximum(1.0, (x2 - x1) * (y2 - y1))
        order = np.argsort(-scores, kind="stable")
        kept: list[int] = []
        while order.size > 0:
            idx = int(order[0])
            kept.append(idx)
            if len(kept) >= max_k or order.size == 1:
                break
            rem = order[1:]
            ix1 = np.maximum(x1[idx], x1[rem])
            iy1 = np.maximum(y1[idx], y1[rem])
            ix2 = np.minimum(x2[idx], x2[rem])
            iy2 = np.minimum(y2[idx], y2[rem])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            iou = inter / (areas[idx] + areas[rem] - inter + 1e-6)
            order = rem[iou <= iou_thr]
        return kept

    def _run_yolo_seg(
        self,
        rgb_bgr: np.ndarray,
        depth_m: np.ndarray | None = None,
        dcol: int = 0,
    ) -> tuple[np.ndarray | None, float, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Run native 480x640 YOLO11s-Seg -> (pbox, score, person_mask, fg_occ_mask, all_furniture_mask)."""
        h, w = rgb_bgr.shape[:2]
        with self._seg_lock:
            if self.det_in_h == h and self.det_in_w == w:
                inp = self._fill_det_blob(rgb_bgr)
                scale, pad_x, pad_y = 1.0, 0, 0
                nh, nw = h, w
            else:
                scale = min(self.det_in_w / float(w), self.det_in_h / float(h))
                nw, nh = int(round(w * scale)), int(round(h * scale))
                pad_x, pad_y = (self.det_in_w - nw) // 2, (self.det_in_h - nh) // 2
                self._det_canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(rgb_bgr, (nw, nh))
                inp = self._fill_det_blob(self._det_canvas)
            det_out, proto_out = self._run_det(inp)
        det = det_out[0]
        proto = proto_out[0]
        ph, pw = proto.shape[1], proto.shape[2]

        p_scores = det[4, :]
        p_mask_idx = np.where(p_scores > 0.22)[0]
        # Extreme-pose recovery (crawling / 90-deg bent-over / inverted): rescue low-score YOLO person candidates
        # verified by either temporal bbox IoU or 3D foreground depth against static room background!
        if p_mask_idx.size == 0:
            low_idx = np.where(p_scores > 0.08)[0]
            if low_idx.size > 0:
                ds_low = (
                    align_depth_to_rgb_120x160(depth_m, 1.75, dcol)
                    if (depth_m is not None and self._bg_frames >= 8)
                    else None
                )
                valid_low: list[int] = []
                for li in low_idx:
                    lx = (float(det[0, li]) - 0.5 * float(det[2, li]) - pad_x) / scale
                    ly = (float(det[1, li]) - 0.5 * float(det[3, li]) - pad_y) / scale
                    lx2 = (float(det[0, li]) + 0.5 * float(det[2, li]) - pad_x) / scale
                    ly2 = (float(det[1, li]) + 0.5 * float(det[3, li]) - pad_y) / scale
                    ok = False
                    if self._last_bbox is not None:
                        ix1 = max(lx, float(self._last_bbox[0]))
                        iy1 = max(ly, float(self._last_bbox[1]))
                        ix2 = min(lx2, float(self._last_bbox[2]))
                        iy2 = min(ly2, float(self._last_bbox[3]))
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        a1 = max(1.0, (lx2 - lx) * (ly2 - ly))
                        a2 = max(1.0, float((self._last_bbox[2] - self._last_bbox[0]) * (self._last_bbox[3] - self._last_bbox[1])))
                        if inter / (a1 + a2 - inter + 1e-6) > 0.15:
                            ok = True
                    if (not ok) and ds_low is not None:
                        gx1 = max(0, int(math.floor(lx * 0.25)))
                        gy1 = max(0, int(math.floor(ly * 0.25)))
                        gx2 = min(160, int(math.ceil(lx2 * 0.25)))
                        gy2 = min(120, int(math.ceil(ly2 * 0.25)))
                        if gx2 > gx1 and gy2 > gy1:
                            ds_b = ds_low[gy1:gy2, gx1:gx2]
                            bg_b = self._bg_depth[gy1:gy2, gx1:gx2]
                            if int(np.count_nonzero((ds_b > 0.35) & (bg_b > 0.42) & (ds_b < bg_b - 0.18))) >= 25:
                                ok = True
                    if ok:
                        valid_low.append(int(li))
                if valid_low:
                    p_mask_idx = np.array(valid_low, dtype=np.int64)
        pbox = None
        p_score = 0.0
        person_mask = np.zeros((120, 160), dtype=bool)
        occ_mask = np.zeros((120, 160), dtype=bool)
        proto_flat = proto.reshape(32, -1)

        def decode_masks_batch(coeffs_mat: np.ndarray, boxes_mat: np.ndarray, thr: float = 0.45) -> list[np.ndarray]:
            n_m = coeffs_mat.shape[1]
            if n_m == 0:
                return []
            logit_thr = float(math.log(thr / max(1.0 - thr, 1e-6)))
            if _njit is not None and pad_x == 0 and pad_y == 0 and ph == 120 and pw == 160 and proto.shape[0] == 32:
                out_masks: list[np.ndarray] = []
                for idx_m in range(n_m):
                    bx = boxes_mat[idx_m]
                    ix1 = max(0, int(math.floor(float(bx[0]) * 0.25)))
                    iy1 = max(0, int(math.floor(float(bx[1]) * 0.25)))
                    ix2 = min(160, int(math.ceil(float(bx[2]) * 0.25)))
                    iy2 = min(120, int(math.ceil(float(bx[3]) * 0.25)))
                    if ix2 > ix1 and iy2 > iy1:
                        c32 = np.ascontiguousarray(coeffs_mat[:, idx_m], dtype=np.float32)
                        out_masks.append(_decode_mask_roi_njit(proto, c32, iy1, iy2, ix1, ix2, logit_thr))
                    else:
                        out_masks.append(np.zeros((120, 160), dtype=bool))
                return out_masks
            logits_all = (coeffs_mat.T @ proto_flat).reshape(-1, ph, pw)
            out_masks = []
            for idx_m in range(logits_all.shape[0]):
                lg = logits_all[idx_m]
                if pad_x > 0 or pad_y > 0:
                    py0, py1 = int(round(pad_y * ph / self.det_in_h)), int(round((pad_y + nh) * ph / self.det_in_h))
                    px0, px1 = int(round(pad_x * pw / self.det_in_w)), int(round((pad_x + nw) * pw / self.det_in_w))
                    lg = cv2.resize(lg[py0:py1, px0:px1], (160, 120), interpolation=cv2.INTER_LINEAR)
                elif ph != 120 or pw != 160:
                    lg = cv2.resize(lg, (160, 120), interpolation=cv2.INTER_LINEAR)
                bx = boxes_mat[idx_m]
                m = np.zeros((120, 160), dtype=bool)
                ix1 = max(0, int(math.floor(float(bx[0]) * 0.25)))
                iy1 = max(0, int(math.floor(float(bx[1]) * 0.25)))
                ix2 = min(160, int(math.ceil(float(bx[2]) * 0.25)))
                iy2 = min(120, int(math.ceil(float(bx[3]) * 0.25)))
                if ix2 > ix1 and iy2 > iy1:
                    m[iy1:iy2, ix1:ix2] = lg[iy1:iy2, ix1:ix2] > logit_thr
                out_masks.append(m)
            return out_masks

        if p_mask_idx.size > 0:
            cd = det[:, p_mask_idx]
            sc = p_scores[p_mask_idx]
            cx, cy, bw, bh = cd[0], cd[1], cd[2], cd[3]
            boxes = np.stack(
                [(cx - 0.5 * bw - pad_x) / scale, (cy - 0.5 * bh - pad_y) / scale,
                 (cx + 0.5 * bw - pad_x) / scale, (cy + 0.5 * bh - pad_y) / scale],
                axis=1,
            )
            kept_p = self._nms_boxes(boxes, sc, iou_thr=0.50, max_k=6)
            boxes = boxes[kept_p]
            sc = sc[kept_p]
            cd = cd[:, kept_p]

            areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
            ranks = sc * 2.5 + np.minimum(areas / float(w * h), 0.50) * 1.4

            if depth_m is not None:
                dh, dw = depth_m.shape
                ds_fg_chk = (
                    align_depth_to_rgb_120x160(depth_m, 1.75, dcol)
                    if self._bg_frames >= 16
                    else None
                )
                use_dark_fg = (ds_fg_chk is not None and h == 480 and w == 640)
                dark_120_chk = (
                    (rgb_bgr[2::4, 2::4, 0].astype(np.uint16) + rgb_bgr[2::4, 2::4, 1] + rgb_bgr[2::4, 2::4, 2]) < 192
                    if (_njit is None and use_dark_fg)
                    else None
                )
                bg_fg_ratios = np.ones(len(kept_p), dtype=np.float32)
                for i in range(len(kept_p)):
                    bcx = 0.5 * (boxes[i, 0] + boxes[i, 2])
                    bcy = 0.35 * boxes[i, 1] + 0.65 * boxes[i, 3]
                    ud, vd = rgb_to_depth_pixel(float(bcx), float(bcy), 1.6, dcol, w=dw)
                    iu, iv = int(np.clip(round(ud), 0, dw - 1)), int(np.clip(round(vd), 0, dh - 1))
                    patch = depth_m[max(0, iv - 16) : min(dh, iv + 17), max(0, iu - 16) : min(dw, iu + 17)]
                    vz = patch[patch > 0.25]
                    if vz.size >= 10:
                        ranks[i] += min(1.3, 1.1 / max(float(_fast_pct(vz, 0.30)), 0.45))
                    # Reject static background false positives (e.g. closets/clutter when real person wears a black trench coat!)
                    if ds_fg_chk is not None:
                        gx1 = max(0, int(math.floor(float(boxes[i, 0]) * 0.25)))
                        gy1 = max(0, int(math.floor(float(boxes[i, 1]) * 0.25)))
                        gx2 = min(160, int(math.ceil(float(boxes[i, 2]) * 0.25)))
                        gy2 = min(120, int(math.ceil(float(boxes[i, 3]) * 0.25)))
                        if gx2 > gx1 and gy2 > gy1:
                            if _njit is not None:
                                n_known, fg_r = _bg_fg_ratio_box_njit(
                                    ds_fg_chk, self._bg_depth,
                                    rgb_bgr if use_dark_fg else _DUMMY_RGB_1, use_dark_fg,
                                    gx1, gy1, gx2, gy2,
                                )
                            else:
                                ds_b = ds_fg_chk[gy1:gy2, gx1:gx2]
                                bg_b = self._bg_depth[gy1:gy2, gx1:gx2]
                                bg_known = bg_b > 0.45
                                n_known = int(np.count_nonzero(bg_known))
                                fg_r = 1.0
                                if n_known >= 20:
                                    fg_m = bg_known & (ds_b > 0.35) & (ds_b < bg_b - 0.16)
                                    if dark_120_chk is not None:
                                        fg_m |= bg_known & (ds_b < 0.25) & dark_120_chk[gy1:gy2, gx1:gx2]
                                    fg_r = float(np.count_nonzero(fg_m)) / float(n_known)
                            if n_known >= 20:
                                bg_fg_ratios[i] = fg_r
                                # When reacquiring after lost skeleton (_last_bbox is None), never penalize genuine
                                # YOLO detections (sc >= 0.30) whose depth spot was absorbed into _bg_depth!
                                _sc_pen_thr = 0.30 if self._last_bbox is None else 0.68
                                if fg_r < 0.05 and float(sc[i]) < _sc_pen_thr:
                                    ranks[i] -= 2.4
                                else:
                                    ranks[i] += 0.90 * min(1.0, fg_r / 0.22)
            else:
                bg_fg_ratios = np.ones(len(kept_p), dtype=np.float32)

            if self._last_bbox is not None and self._last_pose_valid:
                ix1 = np.maximum(boxes[:, 0], self._last_bbox[0])
                iy1 = np.maximum(boxes[:, 1], self._last_bbox[1])
                ix2 = np.minimum(boxes[:, 2], self._last_bbox[2])
                iy2 = np.minimum(boxes[:, 3], self._last_bbox[3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                prev_a = max(1.0, float((self._last_bbox[2] - self._last_bbox[0]) * (self._last_bbox[3] - self._last_bbox[1])))
                ranks = ranks + 1.2 * (inter / (areas + prev_a - inter + 1e-6))

            bi = int(np.argmax(ranks))
            # If the sole winning detection is a weak static-background false positive (<4% moving/dark-IR foreground),
            # reject it so _propose_person_from_bg_depth rescues the real person in dark clothing!
            # When reacquiring (_last_bbox is None), lower rejection ceiling to 0.30 so returning users lock Frame 1!
            _sc_rej_thr = 0.30 if self._last_bbox is None else 0.48
            if not (float(sc[bi]) < _sc_rej_thr and float(bg_fg_ratios[bi]) < 0.04 and self._bg_frames >= 16):
                pbox = np.clip(boxes[bi], [0, 0, 16, 16], [w - 1, h - 1, w, h]).astype(np.float32)
                p_score = float(sc[bi])
                person_mask = decode_masks_batch(cd[84:116, bi : bi + 1], pbox[None, :], thr=0.42)[0]

        # Semantic FOREGROUND Occluder Masks (exact stereo-calibrated depth filter + false-clothing rejection!)
        ds_al = None
        z_ref = 2.0
        ds0 = align_depth_to_rgb_120x160(depth_m, 1.85, dcol) if depth_m is not None else None
        if _njit is not None:
            pm_cnt_z, mx1_i, my1_i, mx2_i, my2_i, z_ref = _person_mask_bounds_and_zref_njit(
                person_mask,
                ds0 if ds0 is not None else self._bg_depth,
                ds0 is not None,
            )
            if pbox is not None and pm_cnt_z >= 40:
                pbox = np.array(
                    [
                        min(float(pbox[0]), float(mx1_i * 4)),
                        min(float(pbox[1]), float(my1_i * 4)),
                        max(float(pbox[2]), float((mx2_i + 1) * 4)),
                        max(float(pbox[3]), float((my2_i + 1) * 4)),
                    ],
                    dtype=np.float32,
                )
            if ds0 is not None:
                ds_al = align_depth_to_rgb_120x160(depth_m, z_ref, dcol)
        else:
            if pbox is not None:
                ys, xs = np.nonzero(person_mask)
                if ys.size >= 40:
                    mx1, my1 = float(xs.min() * 4), float(ys.min() * 4)
                    mx2, my2 = float((xs.max() + 1) * 4), float((ys.max() + 1) * 4)
                    pbox = np.array(
                        [min(float(pbox[0]), mx1), min(float(pbox[1]), my1), max(float(pbox[2]), mx2), max(float(pbox[3]), my2)],
                        dtype=np.float32,
                    )
            if ds0 is not None:
                if np.any(person_mask):
                    py_u, _ = np.nonzero(person_mask)
                    if py_u.size >= 20:
                        y_cut = int(np.percentile(py_u, 45))
                        ds_u = ds0[:y_cut]
                        pz = ds_u[person_mask[:y_cut] & (ds_u > 0.32)]
                        if pz.size >= 15:
                            z_ref = float(np.percentile(pz, 45))
                        else:
                            pz2 = ds0[person_mask & (ds0 > 0.32)]
                            if pz2.size >= 15:
                                z_ref = float(np.percentile(pz2, 45))
                ds_al = align_depth_to_rgb_120x160(depth_m, z_ref, dcol)

        occ_sc = np.max(det[_OCCLUDER_ROWS, :], axis=0)
        o_idx = np.where(occ_sc > 0.24)[0]
        if o_idx.size > 0:
            od = det[:, o_idx]
            osc = occ_sc[o_idx]
            cx, cy, bw, bh = od[0], od[1], od[2], od[3]
            oboxes = np.stack(
                [(cx - 0.5 * bw - pad_x) / scale, (cy - 0.5 * bh - pad_y) / scale,
                 (cx + 0.5 * bw - pad_x) / scale, (cy + 0.5 * bh - pad_y) / scale],
                axis=1,
            )
            kept_o = self._nms_boxes(oboxes, osc, iou_thr=0.45, max_k=6)
            if kept_o:
                has_pm_any = bool(np.any(person_mask))
                for om_k in decode_masks_batch(od[84:116, kept_o], oboxes[kept_o], thr=0.45):
                    om_cnt = int(np.count_nonzero(om_k))
                    if om_cnt < 8:
                        continue
                    # Reject false chair/couch/backpack labels painted onto bent/crawling/lying person's own clothing!
                    if ds_al is not None:
                        oz_v = ds_al[om_k & (ds_al > 0.25)]
                        z_obj = _fast_pct(oz_v, 0.45) if oz_v.size >= 8 else 0.0
                        if has_pm_any:
                            ov_p = float(np.count_nonzero(om_k & person_mask)) / float(om_cnt)
                            if ov_p > 0.42 and (z_obj == 0.0 or z_obj > z_ref - 0.14):
                                continue
                        if self._bg_frames >= 16 and ((not has_pm_any) or z_obj > z_ref - 0.14):
                            bg_v = self._bg_depth[om_k]
                            ds_v = ds_al[om_k]
                            moving_ratio = float(np.count_nonzero((ds_v > 0.25) & (bg_v > 0.42) & (ds_v < bg_v - 0.18))) / float(om_cnt)
                            if moving_ratio > 0.55:
                                continue
                    occ_mask |= om_k

        all_furn_mask = occ_mask.copy()
        if ds_al is not None:
            if _njit is not None:
                _update_occ_mem_and_filter_njit(
                    occ_mask, person_mask, ds_al, self._occ_mem_z, self._occ_mem_age, float(z_ref),
                )
            else:
                if np.any(occ_mask):
                    # Inside person_mask: require strictly foreground (z_ref - 0.14m); outside person_mask: allow up to z_ref + 0.03m
                    fg_out = (~person_mask) & (ds_al > 0.25) & (ds_al < z_ref + 0.03)
                    fg_in = person_mask & (ds_al > 0.25) & (ds_al < z_ref - 0.14)
                    occ_mask &= (fg_out | fg_in)
                    valid_o = occ_mask & (ds_al > 0.25)
                    self._occ_mem_z[valid_o] = np.where(
                        self._occ_mem_z[valid_o] > 0.0,
                        0.7 * self._occ_mem_z[valid_o] + 0.3 * ds_al[valid_o],
                        ds_al[valid_o],
                    )
                    self._occ_mem_age[valid_o] = 0

                has_mem = self._occ_mem_z > 0.25
                if np.any(has_mem):
                    self._occ_mem_age[has_mem] += 1
                    depth_matches = has_mem & (ds_al > 0.25) & (np.abs(ds_al - self._occ_mem_z) < 0.14)
                    stale = has_mem & (
                        ((ds_al > 0.25) & (np.abs(ds_al - self._occ_mem_z) >= 0.16))
                        | (self._occ_mem_age > 45)
                    )
                    self._occ_mem_z[stale] = 0.0
                    self._occ_mem_age[stale] = 0
                    still_fg_chair = depth_matches & (ds_al < z_ref - 0.08)
                    occ_mask |= still_fg_chair
                    # Only clear person_mask where chair is clearly in front of torso (never erase lifted legs!)
                    person_mask &= ~(still_fg_chair & (ds_al < z_ref - 0.16))

        return pbox, p_score, person_mask, occ_mask, all_furn_mask

    def _update_bg_and_detect_peeking_limbs(
        self,
        depth_m: np.ndarray | None,
        dcol: int,
        torso_z: float,
        person_mask: np.ndarray | None,
        occ_mask_dil: np.ndarray | None,
        all_furn_dil: np.ndarray | None,
        crop_box: np.ndarray,
        rgb_bgr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[int, np.ndarray]]:
        """Causal Online 3D Static Background Subtraction -> expands crop & finds peeking bare feet behind chairs!"""
        if depth_m is None or person_mask is None:
            return crop_box, person_mask, {}

        # Fast-path cadence after 0.5s warmup: refresh static BG depth + peeking-limb CC at 1/3 rate (~10-20 Hz)
        # or immediately whenever YOLO11-Seg publishes a fresh person_mask (~1.1 ms/frame saved with zero lag!).
        pm_id = id(person_mask)
        if self._bg_frames >= 16 and pm_id == self._bg_cache_pm_id and self._bg_cache_eff_pm is not None:
            self._bg_cache_ctr += 1
            if (self._bg_cache_ctr % 3) != 0:
                out_box = crop_box.copy()
                b = self._bg_cache_bounds
                if b is not None:
                    p_xmin, p_ymin, p_xmax, p_ymax = b
                    out_box[0] = min(float(out_box[0]), max(0.0, float(p_xmin * 4 - 16)))
                    out_box[1] = min(float(out_box[1]), max(0.0, float(p_ymin * 4 - 16)))
                    out_box[2] = max(float(out_box[2]), min(640.0, float((p_xmax + 1) * 4 + 16)))
                    out_box[3] = max(float(out_box[3]), min(480.0, float((p_ymax + 1) * 4 + 16)))
                return out_box, self._bg_cache_eff_pm, self._bg_cache_peek_feet

        tz = _clamp(float(torso_z), 0.45, 3.8)
        ds = align_depth_to_rgb_120x160(depth_m, tz, dcol)

        # 1) Cache dilated person_mask & centroid stats (person_mask only changes on YOLO-Seg ticks -> saves 5/6 dilations!)
        if pm_id != self._pm_dil_src_id or self._pm_dil_cache is None or self._pm_stats_cache is None:
            self._pm_dil_cache = cv2.dilate(person_mask.astype(np.uint8), self._morph7) > 0
            if _njit is not None:
                self._pm_stats_cache = _pm_stats_njit(person_mask)
            else:
                py_i, px_i = np.nonzero(person_mask)
                if px_i.size >= 20:
                    self._pm_stats_cache = (float(px_i.mean() * 4.0), float(py_i.mean() * 4.0), float(py_i.min() * 4.0), int(px_i.size))
                else:
                    self._pm_stats_cache = (0.0, 0.0, 0.0, int(px_i.size))
            self._pm_dil_src_id = pm_id
        pm_dil = self._pm_dil_cache
        tcx, tcy, head_y, pm_cnt = self._pm_stats_cache

        if self._bg_frames == 0:
            bg_mode = 1
        elif self._bg_frames < 16:
            bg_mode = 2
        elif (self._bg_frames & 3) == 0:
            bg_mode = 3
        else:
            bg_mode = 0

        next_bg_frames = self._bg_frames + 1
        inv_tz = 1.0 / (tz if tz > 0.55 else 0.55)
        can_extract = (next_bg_frames >= 8) and (pm_cnt >= 20)
        if can_extract:
            rx_px = 0.92 * FX_RGB * inv_tz
            ry_dn = 1.45 * FY_RGB * inv_tz
            x0 = max(0, int(math.floor((tcx - rx_px) * 0.25)))
            x1 = min(160, int(math.ceil((tcx + rx_px) * 0.25)))
            y0 = max(0, int(math.floor(max(0.0, head_y - 44.0) * 0.25)))
            y1 = min(120, int(math.ceil(min(480.0, tcy + ry_dn) * 0.25)))
            if x1 <= x0 or y1 <= y0:
                can_extract = False
        else:
            x0 = x1 = y0 = y1 = 0

        use_dark_rgb = (
            can_extract
            and rgb_bgr is not None
            and rgb_bgr.shape[0] == 480
            and rgb_bgr.shape[1] == 640
            and next_bg_frames >= 16
        )

        if _njit is not None:
            cand_u8, n_cand = _bg_update_and_extract_cand_njit(
                ds,
                self._bg_depth,
                person_mask,
                pm_dil,
                occ_mask_dil if occ_mask_dil is not None else _DUMMY_MASK_120,
                occ_mask_dil is not None,
                all_furn_dil if all_furn_dil is not None else _DUMMY_MASK_120,
                all_furn_dil is not None,
                rgb_bgr if use_dark_rgb else _DUMMY_RGB_1,
                use_dark_rgb,
                bg_mode,
                can_extract,
                x0, x1, y0, y1,
                max(0.35, tz - 0.68),
                tz + 0.48,
            )
            self._bg_frames = next_bg_frames
            if not can_extract:
                return crop_box, person_mask, {}
        else:
            if bg_mode == 1:
                non_person = (ds > 0.32) & (~pm_dil)
                self._bg_depth[non_person] = ds[non_person]
            elif bg_mode in (2, 3):
                non_person = (ds > 0.32) & (~pm_dil)
                bg = self._bg_depth
                uninit = non_person & (bg <= 0.0)
                if np.any(uninit):
                    bg[uninit] = ds[uninit]
                bg_pos = non_person & (bg > 0.0)
                a_far = 0.20 if bg_mode == 2 else 0.48
                a_cls = 0.008 if bg_mode == 2 else 0.030
                farther = bg_pos & (ds > bg)
                bg[farther] = (1.0 - a_far) * bg[farther] + a_far * ds[farther]
                closer = bg_pos & (ds <= bg) & (ds > bg - 0.15)
                bg[closer] = (1.0 - a_cls) * bg[closer] + a_cls * ds[closer]
                moved_static = bg_pos & (ds <= bg - 0.15)
                if np.any(moved_static):
                    bg[moved_static] = 0.992 * bg[moved_static] + 0.008 * ds[moved_static]
            self._bg_frames = next_bg_frames
            if not can_extract:
                return crop_box, person_mask, {}
            ds_r = ds[y0:y1, x0:x1]
            bg_r = self._bg_depth[y0:y1, x0:x1]
            cand_r = (
                (~person_mask[y0:y1, x0:x1])
                & (ds_r > 0.35) & (bg_r > 0.40) & (ds_r < bg_r - 0.18)
                & (ds_r >= max(0.35, tz - 0.68)) & (ds_r <= tz + 0.48)
            )
            if use_dark_rgb and rgb_bgr is not None:
                sub_rgb = rgb_bgr[y0 * 4 + 2 : y1 * 4 : 4, x0 * 4 + 2 : x1 * 4 : 4]
                if sub_rgb.shape[0] == (y1 - y0) and sub_rgb.shape[1] == (x1 - x0):
                    dark_r = (sub_rgb[:, :, 0].astype(np.uint16) + sub_rgb[:, :, 1] + sub_rgb[:, :, 2]) < 192
                    cand_r |= (~person_mask[y0:y1, x0:x1]) & (ds_r < 0.25) & (bg_r > 0.48) & dark_r
            if occ_mask_dil is not None:
                cand_r &= (~occ_mask_dil[y0:y1, x0:x1])
            if all_furn_dil is not None:
                cand_r &= (~all_furn_dil[y0:y1, x0:x1])
            n_cand = int(np.count_nonzero(cand_r))
            cand_u8 = cand_r.astype(np.uint8) if n_cand >= 8 else np.zeros((1, 1), dtype=np.uint8)

        if n_cand < 8:
            self._bg_cache_pm_id = pm_id
            self._bg_cache_bounds = None
            self._bg_cache_eff_pm = person_mask
            self._bg_cache_peek_feet = {}
            return crop_box, person_mask, {}

        # Filter out tiny depth speckle via connected components on the reach ROI only!
        ds_r = ds[y0:y1, x0:x1]
        n_lbl, lbls, stats, centroids = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
        peek_feet: dict[int, np.ndarray] = {}

        has_chair_below = False
        chair_y_top = 480.0
        chair_cx = tcx
        if occ_mask_dil is not None:
            if _njit is not None:
                has_chair_below, chair_y_top, chair_cx = _chair_below_stats_njit(
                    occ_mask_dil, ds, float(tcx), 0.36 * FX_RGB * inv_tz, float(tz),
                )
            elif np.any(occ_mask_dil):
                oy_i, ox_i = np.nonzero(occ_mask_dil)
                # Chair must overlap horizontally with person's lower torso/legs AND sit strictly in front of person!
                in_x = np.abs(ox_i * 4.0 - tcx) < (0.36 * FX_RGB * inv_tz)
                if int(np.count_nonzero(in_x)) >= 50:
                    oz = ds[oy_i[in_x], ox_i[in_x]]
                    oz_v = oz[oz > 0.25]
                    if oz_v.size >= 20 and _fast_pct(oz_v, 0.35) < tz - 0.10:
                        has_chair_below = True
                        chair_y_top = _fast_pct((oy_i[in_x] * 4).astype(np.float32), 0.10)
                        chair_cx = float(ox_i[in_x].mean() * 4.0)

        overlaps = _peek_overlap_and_merge_njit(lbls, pm_dil, n_lbl, x0, y0)
        accept = np.zeros(n_lbl, dtype=np.bool_)
        p_xmin = 160
        p_xmax = -1
        p_ymin = 120
        p_ymax = -1
        p_tot = 0
        for cid in range(1, n_lbl):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 8:
                continue
            bx = int(stats[cid, cv2.CC_STAT_LEFT])
            by = int(stats[cid, cv2.CC_STAT_TOP])
            bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
            overlap_pm = int(overlaps[cid])

            # Detached peeking bare foot detection: ONLY when a closer foreground chair blocks lower body,
            # blob is detached from upper person_mask, sits BELOW chair top, and sits right beside the chair!
            is_peek_foot = False
            if has_chair_below and 10 <= area <= 260 and overlap_pm <= 3:
                cx_rgb = float((x0 + centroids[cid, 0]) * 4.0)
                cy_rgb = float((y0 + centroids[cid, 1]) * 4.0)
                if cy_rgb > max(chair_y_top + 28.0, tcy + 55.0):
                    dx_m = (cx_rgb - tcx) * tz / FX_RGB
                    dx_chair_m = abs(cx_rgb - chair_cx) * tz / FX_RGB
                    if 0.14 <= abs(dx_m) <= 0.64 and dx_chair_m <= 0.56:
                        cm_sub = (lbls[by : by + bh_c, bx : bx + bw_c] == cid)
                        z_blob = _fast_pct(ds_r[by : by + bh_c, bx : bx + bw_c][cm_sub], 0.50)
                        if abs(z_blob - tz) <= 0.28:
                            ank_j = 15 if dx_m > 0.0 else 16
                            p3 = rgb_pixel_to_3d(cx_rgb, cy_rgb, z_blob)
                            if ank_j not in peek_feet:
                                peek_feet[ank_j] = p3
                            is_peek_foot = True

            # CRITICAL: Only expand eff_pm and crop_box for foreground blobs physically ATTACHED to the person
            # (outstretched limbs/head) or verified peeking feet! Prevents moved chairs/blankets from bloating crop_box!
            if (overlap_pm >= 2 and area <= 900) or is_peek_foot:
                accept[cid] = True
                p_tot += area
                if x0 + bx < p_xmin:
                    p_xmin = x0 + bx
                if x0 + bx + bw_c - 1 > p_xmax:
                    p_xmax = x0 + bx + bw_c - 1
                if y0 + by < p_ymin:
                    p_ymin = y0 + by
                if y0 + by + bh_c - 1 > p_ymax:
                    p_ymax = y0 + by + bh_c - 1

        eff_pm = _apply_accepted_peek_blobs_njit(person_mask, lbls, accept, x0, y0) if p_tot > 0 else person_mask
        out_box = crop_box.copy()
        bounds_out: tuple[int, int, int, int] | None = None
        if p_tot >= 8 and p_xmax >= p_xmin:
            bounds_out = (p_xmin, p_ymin, p_xmax, p_ymax)
            out_box[0] = min(float(out_box[0]), max(0.0, float(p_xmin * 4 - 16)))
            out_box[1] = min(float(out_box[1]), max(0.0, float(p_ymin * 4 - 16)))
            out_box[2] = max(float(out_box[2]), min(640.0, float((p_xmax + 1) * 4 + 16)))
            out_box[3] = max(float(out_box[3]), min(480.0, float((p_ymax + 1) * 4 + 16)))

        self._bg_cache_pm_id = pm_id
        self._bg_cache_bounds = bounds_out
        self._bg_cache_eff_pm = eff_pm
        self._bg_cache_peek_feet = peek_feet
        return out_box, eff_pm, peek_feet

    def _crop_affine(self, rgb_bgr: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Aspect-preserving padded affine crop matching MMPose / ViTPose (exact analytical M & M_inv)."""
        w_in, h_in = float(self.rtm_in_w), float(self.rtm_in_h)
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = (x2 - x1 if (x2 - x1) > 32.0 else 32.0) * 1.24
        bh = (y2 - y1 if (y2 - y1) > 32.0 else 32.0) * 1.22
        aspect = w_in / h_in
        if bw > bh * aspect:
            bh = bw / aspect
        else:
            bw = bh * aspect

        ox = cx - 0.5 * bw
        oy = cy - 0.5 * bh
        sx = w_in / bw
        sy = h_in / bh
        M = np.array([[sx, 0.0, -ox * sx], [0.0, sy, -oy * sy]], dtype=np.float32)
        M_inv = np.array([[bw / w_in, 0.0, ox], [0.0, bh / h_in, oy]], dtype=np.float32)
        crop = cv2.warpAffine(rgb_bgr, M, (self.rtm_in_w, self.rtm_in_h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        return crop, M_inv

    @staticmethod
    def _subpix_1d(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        n_k, n_b = arr.shape
        j = np.arange(n_k)
        il = np.clip(idx - 1, 0, n_b - 1)
        ir = np.clip(idx + 1, 0, n_b - 1)
        vl, vc, vr = arr[j, il], arr[j, idx], arr[j, ir]
        den = vl - 2.0 * vc + vr
        d = 0.5 * (vl - vr) / np.where(np.abs(den) > 1e-5, den, 1.0)
        return idx.astype(np.float32) + np.clip(d, -0.5, 0.5).astype(np.float32)

    def _compute_affine_minv(self, bbox: np.ndarray) -> np.ndarray:
        """Exact analytical inverse affine matrix matching _crop_affine() with zero OpenCV calls."""
        w_in, h_in = float(self.rtm_in_w), float(self.rtm_in_h)
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = (x2 - x1 if (x2 - x1) > 32.0 else 32.0) * 1.24
        bh = (y2 - y1 if (y2 - y1) > 32.0 else 32.0) * 1.22
        aspect = w_in / h_in
        if bw > bh * aspect:
            bh = bw / aspect
        else:
            bw = bh * aspect
        return np.array(
            [[bw / w_in, 0.0, cx - 0.5 * bw],
             [0.0, bh / h_in, cy - 0.5 * bh]],
            dtype=np.float32,
        )

    def _decode_vitpose_top3_pairs(
        self,
        get_top3,
        scale_px: float,
        kpts_xy: np.ndarray,
        conf: np.ndarray,
        sharp: np.ndarray,
        predicted_kpts_2d: np.ndarray | None = None,
        person_mask: np.ndarray | None = None,
        occ_mask_dil: np.ndarray | None = None,
        torso_z: float = 1.8,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast Top-3 x Top-3 Cross-Joint Identity & Occlusion Disambiguator shared by single & batched paths."""
        has_pred = predicted_kpts_2d is not None
        for lj, rj in ((5, 6), (11, 12), (7, 8), (9, 10), (13, 14), (15, 16)):
            cl_list = get_top3(lj)
            cr_list = get_top3(rj)

            if len(cl_list) == 1 and len(cr_list) == 1:
                kpts_xy[lj], conf[lj], sharp[lj] = cl_list[0]
                kpts_xy[rj], conf[rj], sharp[rj] = cr_list[0]
                continue

            pred_l = predicted_kpts_2d[lj] if (has_pred and np.isfinite(predicted_kpts_2d[lj, 0])) else None
            pred_r = predicted_kpts_2d[rj] if (has_pred and np.isfinite(predicted_kpts_2d[rj, 0])) else None
            prev_sep = (
                math.hypot(float(pred_l[0] - pred_r[0]), float(pred_l[1] - pred_r[1]))
                if (pred_l is not None and pred_r is not None) else 80.0
            )

            excl_anchors: list[tuple[float, float, float, float]] = []
            if lj == 11:
                for aj in (5, 6):
                    if float(conf[aj]) >= 0.58:
                        excl_anchors.append((float(kpts_xy[aj, 0]), float(kpts_xy[aj, 1]), 24.0, 1.55))
            elif lj == 9:
                for aj in (5, 6, 11, 12):
                    if float(conf[aj]) >= 0.62:
                        excl_anchors.append((float(kpts_xy[aj, 0]), float(kpts_xy[aj, 1]), 18.0, 1.05))
            elif lj == 13:
                for aj in (0, 5, 6, 7, 8):
                    if float(conf[aj]) >= 0.58:
                        excl_anchors.append((float(kpts_xy[aj, 0]), float(kpts_xy[aj, 1]), 22.0, 1.45))
            elif lj == 15:
                for aj in (0, 5, 6, 7, 8, 11, 12, 13, 14):
                    if float(conf[aj]) >= 0.58:
                        rad_a = 18.0 if aj in (13, 14) else 21.0
                        excl_anchors.append((float(kpts_xy[aj, 0]), float(kpts_xy[aj, 1]), rad_a, 1.55))

            def unary_cost(
                cand: tuple[np.ndarray, float, float],
                pred_uv: np.ndarray | None,
                is_leg: bool,
                par_uv: tuple[float, float] | None = None,
                max_bone_px: float = 0.0,
            ) -> float:
                uv, cf, _ = cand
                ux, vy = float(uv[0]), float(uv[1])
                cost = -1.65 * math.log(cf if cf > 0.05 else 0.05)
                d_pred = 1e9
                if pred_uv is not None:
                    d_pred = math.hypot(ux - float(pred_uv[0]), vy - float(pred_uv[1]))
                    r = d_pred / 55.0
                    cost += 0.45 * (0.5 * r * r if r <= 1.5 else 1.5 * (r - 0.75))
                # Kinematic parent-chain prior for crossed baggy legs (hip->knee, knee->ankle):
                # discourages l_ankle from grabbing r_ankle's peak across crossed legs when farther than shin length!
                if par_uv is not None and max_bone_px > 20.0:
                    d_par = math.hypot(ux - par_uv[0], vy - par_uv[1])
                    if d_par > max_bone_px:
                        ov = (d_par - max_bone_px) / max_bone_px
                        cost += 1.35 * ov * (1.0 + 0.5 * ov)
                if excl_anchors and not (cf >= 0.78 and d_pred < 34.0):
                    for ax, ay, rad_a, w_a in excl_anchors:
                        d_ex = math.hypot(ux - ax, vy - ay)
                        if d_ex < rad_a:
                            cost += w_a * (1.0 - d_ex / rad_a)
                if person_mask is not None:
                    gx = int(_clamp(round(ux * 0.25), 0, 159))
                    gy = int(_clamp(round(vy * 0.25), 0, 119))
                    if not person_mask[gy, gx]:
                        cost += 1.35 if is_leg else 0.70
                        if occ_mask_dil is not None and is_leg and occ_mask_dil[gy, gx]:
                            cost += 0.85
                return cost

            is_leg_pair = (lj >= 13)
            par_l: tuple[float, float] | None = None
            par_r: tuple[float, float] | None = None
            max_b_px = 0.0
            if lj == 13:
                if float(conf[11]) >= 0.45:
                    par_l = (float(kpts_xy[11, 0]), float(kpts_xy[11, 1]))
                if float(conf[12]) >= 0.45:
                    par_r = (float(kpts_xy[12, 0]), float(kpts_xy[12, 1]))
                max_b_px = 0.68 * FX_RGB / max(float(torso_z), 0.50)
            elif lj == 15:
                if float(conf[13]) >= 0.45:
                    par_l = (float(kpts_xy[13, 0]), float(kpts_xy[13, 1]))
                if float(conf[14]) >= 0.45:
                    par_r = (float(kpts_xy[14, 0]), float(kpts_xy[14, 1]))
                max_b_px = 0.66 * FX_RGB / max(float(torso_z), 0.50)
            u_l = [unary_cost(c, pred_l, is_leg_pair, par_l, max_b_px) for c in cl_list]
            u_r = [unary_cost(c, pred_r, is_leg_pair, par_r, max_b_px) for c in cr_list]

            # Smooth C1 separation repulsion: relaxes when legs genuinely cross (prev_sep small!)
            w_rep = 2.2 * _clamp((prev_sep - 22.0) / 26.0, 0.0, 1.0)
            best_tot = 1e9
            best_pair = (0, 0)
            for il, cl in enumerate(cl_list):
                for ir, cr in enumerate(cr_list):
                    tot = u_l[il] + u_r[ir]
                    if w_rep > 0.05:
                        d_lr = math.hypot(float(cl[0][0] - cr[0][0]), float(cl[0][1] - cr[0][1]))
                        if d_lr < 22.0:
                            tot += w_rep * (1.0 - d_lr / 22.0)
                    if tot < best_tot:
                        best_tot = tot
                        best_pair = (il, ir)

            kpts_xy[lj], conf[lj], sharp[lj] = cl_list[best_pair[0]]
            kpts_xy[rj], conf[rj], sharp[rj] = cr_list[best_pair[1]]

        kpts_sigma = np.clip((1.2 + 4.8 * (1.0 - sharp)) * scale_px, 1.2, 11.0).astype(np.float32)
        return kpts_xy, conf, kpts_sigma

    def infer_vitpose_batch(
        self,
        rgbs_bgr: list[np.ndarray],
        bboxes: list[np.ndarray],
        predicted_kpts_list: list[np.ndarray | None] | None = None,
        person_masks: list[np.ndarray | None] | None = None,
        occ_masks_dil: list[np.ndarray | None] | None = None,
        meanwhile: Any = None,
        half_size: list[bool] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """True multi-view batched ViTPose/ViTPose++ inference (`B = 1..N` views in ONE GPU graph launch!).

        Uses `ChronoViTPoseHIP.infer_peaks_batch()` on AMD ROCm (104.5 Hz @ 4 cams, 81.8 Hz @ 6 cams,
        63.5 Hz @ 8 cams with 0.0000 px parity!) and dynamic-batch ORT on TensorRT/CUDA/DirectML/OpenVINO!

        `half_size[i]`: picture i is 320x240 and lies in the top left quarter of a 640x480 one. Boxes and results stay in
        640x480 coordinates. Needs the Chrono network.

        `meanwhile()` runs at most once, while the GPU computes where the backend allows it. It must not raise.
        """
        todo = [meanwhile] if meanwhile is not None else []
        run_meanwhile = lambda: todo.pop()() if todo else None  # noqa: E731
        n_views = len(rgbs_bgr)
        if n_views == 0:
            return []
        if self.gpu_faulted:
            return [
                (np.zeros((17, 2), dtype=np.float32), np.zeros(17, dtype=np.float32), np.full(17, 50.0, dtype=np.float32))
                for _ in range(n_views)
            ]

        preds = predicted_kpts_list if predicted_kpts_list is not None else [None] * n_views
        pms = person_masks if person_masks is not None else [None] * n_views
        oms = occ_masks_dil if occ_masks_dil is not None else [None] * n_views

        can_chrono = (
            self._chrono_vit is not None
            and all(rgb.shape[0] == 480 and rgb.shape[1] == 640 for rgb in rgbs_bgr)
        )
        if can_chrono:
            minvs = [self._compute_affine_minv(bx) for bx in bboxes]
            take = minvs
            if half_size is not None and any(half_size):
                # Pixel centers: x in the small picture is (X + 0.5) / 2 - 0.5
                take = [np.array([[0.5 * m[0, 0], 0.0, 0.5 * m[0, 2] - 0.25], [0.0, 0.5 * m[1, 1], 0.5 * m[1, 2] - 0.25]], np.float32) if h else m for m, h in zip(minvs, half_size)]
            try:
                peaks_all = self._chrono_vit.infer_peaks_batch(rgbs_bgr, take, run_meanwhile if todo else None)
                if take is not minvs:
                    for m, h in zip(peaks_all, half_size):
                        if h:
                            m[:, :, :2] = np.where(m[:, :, 2:3] >= 0.0, 2.0 * m[:, :, :2] + 0.5, m[:, :, :2])
            except Exception as e:
                self.gpu_faulted = True
                print(f"[!] ChronoViTPoseHIP batched launch faulted ({e}); halting GPU pose submissions safely!", flush=True)
                return [
                    (np.zeros((17, 2), dtype=np.float32), np.zeros(17, dtype=np.float32), np.full(17, 50.0, dtype=np.float32))
                    for _ in range(n_views)
                ]

            results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for bi in range(n_views):
                peaks = peaks_all[bi]
                p_b = preds[bi]
                pm_b = pms[bi]
                om_b = oms[bi]
                results.append(
                    _decode_vitpose_peaks_njit(
                        peaks,
                        float(minvs[bi][0, 0]),
                        p_b if p_b is not None else _DUMMY_PRED_17,
                        p_b is not None,
                        pm_b if pm_b is not None else _DUMMY_MASK_120,
                        pm_b is not None,
                        om_b if om_b is not None else _DUMMY_MASK_120,
                        om_b is not None,
                        1.8,
                        FX_RGB,
                    )
                )
            return results

        run_meanwhile()
        # Multi-vendor ORT fallback: batch dynamically via AcceleratedORTSession IO-Binding + fused DARK-Pose @njit!
        # DirectML pins batch=1 via free_dimension_override for 5.2x metacommand fusion -> loop B=1 cleanly!
        if self.rtm_sess is not None and n_views >= 2 and self._pose_active_provider != "DmlExecutionProvider":
            in_shape = self.rtm_sess.get_inputs()[0].shape
            dyn_batch = (len(in_shape) >= 4) and (not isinstance(in_shape[0], int) or in_shape[0] <= 0)
            if dyn_batch:
                if (
                    self._vit_batch_buf is None
                    or self._vit_batch_buf.shape != (n_views, 3, self.rtm_in_h, self.rtm_in_w)
                ):
                    self._vit_batch_buf = np.empty((n_views, 3, self.rtm_in_h, self.rtm_in_w), dtype=np.float32)
                batch_inp = self._vit_batch_buf
                minvs = [
                    self._prep_vitpose_crop_into(rgb, bx, batch_inp[bi])
                    for bi, (rgb, bx) in enumerate(zip(rgbs_bgr, bboxes))
                ]
                hms = self._run_rtm(batch_inp)[0]
                decode_fn = _decode_vitpose_top3_peaks_njit if _njit is not None else _decode_vitpose_top3_peaks_numpy
                out_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                for bi in range(n_views):
                    hm = hms[bi]
                    M_inv = minvs[bi]
                    scale_px = float(math.hypot(float(M_inv[0, 0]), float(M_inv[1, 0])))
                    p_b = preds[bi]
                    pm_b = pms[bi]
                    om_b = oms[bi]
                    out_list.append(
                        decode_fn(
                            hm,
                            M_inv,
                            scale_px,
                            p_b if p_b is not None else _DUMMY_PRED_17,
                            p_b is not None,
                            pm_b if pm_b is not None else _DUMMY_MASK_120,
                            pm_b is not None,
                            om_b if om_b is not None else _DUMMY_MASK_120,
                            om_b is not None,
                            1.8,
                            FX_RGB,
                        )
                    )
                return out_list

        return [
            self._run_vitpose(
                rgbs_bgr[i], bboxes[i],
                predicted_kpts_2d=preds[i], person_mask=pms[i], occ_mask_dil=oms[i],
            )
            for i in range(n_views)
        ]

    def _run_vitpose(
        self,
        rgb_bgr: np.ndarray,
        bbox: np.ndarray,
        predicted_kpts_2d: np.ndarray | None = None,
        person_mask: np.ndarray | None = None,
        occ_mask_dil: np.ndarray | None = None,
        torso_z: float = 1.8,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run Chrono RDNA2 HIP Graph (or DirectML fallback) ViTPose/ViTPose++ with SOTA v6 Multi-Peak Hungarian Decoder!"""
        if self.gpu_faulted:
            return np.zeros((17, 2), dtype=np.float32), np.zeros(17, dtype=np.float32), np.full(17, 50.0, dtype=np.float32)

        use_chrono = (
            self._chrono_vit is not None
            and rgb_bgr.shape[0] == 480
            and rgb_bgr.shape[1] == 640
        )

        if use_chrono:
            M_inv = self._compute_affine_minv(bbox)
            scale_px = float(M_inv[0, 0])
            try:
                peaks = self._chrono_vit.infer_peaks(rgb_bgr, M_inv)
            except Exception as e:
                self.gpu_faulted = True
                print(f"[!] ChronoViTPoseHIP faulted ({e}); halting GPU pose submissions safely!", flush=True)
                return np.zeros((17, 2), dtype=np.float32), np.zeros(17, dtype=np.float32), np.full(17, 50.0, dtype=np.float32)
            return _decode_vitpose_peaks_njit(
                peaks,
                scale_px,
                predicted_kpts_2d if predicted_kpts_2d is not None else _DUMMY_PRED_17,
                predicted_kpts_2d is not None,
                person_mask if person_mask is not None else _DUMMY_MASK_120,
                person_mask is not None,
                occ_mask_dil if occ_mask_dil is not None else _DUMMY_MASK_120,
                occ_mask_dil is not None,
                float(torso_z),
                FX_RGB,
            )

        if self.rtm_sess is None:
            self.rtm_sess = ort.InferenceSession(
                str(self._rtm_path), sess_options=self._ort_so, providers=self._provs_pose, disabled_optimizers=["SimplifiedLayerNormFusion"]
            )
            self.rtm_in = self.rtm_sess.get_inputs()[0].name
            _register_session_dml_device(
                self.rtm_sess, (self.rtm_sess.get_providers() or ["CPU"])[0], self.device_id,
            )
        M_inv = self._prep_vitpose_crop_into(rgb_bgr, bbox, self._vit_inp_buf[0])
        hm = self._run_rtm(self._vit_inp_buf)[0][0]  # (17, 64, 48)
        scale_px = float(math.hypot(float(M_inv[0, 0]), float(M_inv[1, 0])))
        decode_fn = _decode_vitpose_top3_peaks_njit if _njit is not None else _decode_vitpose_top3_peaks_numpy
        return decode_fn(
            hm,
            M_inv,
            scale_px,
            predicted_kpts_2d if predicted_kpts_2d is not None else _DUMMY_PRED_17,
            predicted_kpts_2d is not None,
            person_mask if person_mask is not None else _DUMMY_MASK_120,
            person_mask is not None,
            occ_mask_dil if occ_mask_dil is not None else _DUMMY_MASK_120,
            occ_mask_dil is not None,
            float(torso_z),
            FX_RGB,
        )

    def _run_rtmw3d_l(
        self, rgb_bgr: np.ndarray, bbox: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        crop_bgr, M_inv = self._crop_affine(rgb_bgr, bbox)
        inp = cv2.dnn.blobFromImage(crop_bgr, scalefactor=1.0, mean=(103.53, 116.28, 123.675), swapRB=True, crop=False)
        inp *= IMAGENET_INV_STD

        kpts_out, scores_out = self._run_rtm(inp)
        k = kpts_out[0]
        sc = np.clip(scores_out[0], 0.0, 1.0).astype(np.float32)

        ones = np.ones((133, 1), dtype=np.float32)
        wb_xy = (np.concatenate([k[:, 0:2], ones], axis=1) @ M_inv.T).astype(np.float32)
        wb_z = k[:, 2].astype(np.float32)

        scale_px = float(np.hypot(M_inv[0, 0], M_inv[1, 0]))
        body_sc = sc[:17]
        kpts_sigma = np.clip((1.4 + 5.5 * (1.0 - body_sc)) * scale_px, 1.4, 12.0).astype(np.float32)
        z_conf = np.clip(body_sc, 0.0, 1.0).astype(np.float32)
        return wb_xy[:17], body_sc, kpts_sigma, wb_z[:17], z_conf, wb_xy, wb_z, sc

    def _run_rtmw3d_x(
        self, rgb_bgr: np.ndarray, bbox: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        crop_bgr, M_inv = self._crop_affine(rgb_bgr, bbox)
        inp = cv2.dnn.blobFromImage(crop_bgr, scalefactor=1.0, mean=(103.53, 116.28, 123.675), swapRB=True, crop=False)
        inp *= IMAGENET_INV_STD

        sx_o, sy_o, sz_o = self._run_rtm(inp)
        sx, sy, sz = sx_o[0], sy_o[0], sz_o[0]
        j_all = np.arange(133)
        ix, iy, iz = np.argmax(sx, axis=1), np.argmax(sy, axis=1), np.argmax(sz, axis=1)
        mx, my, mz = sx[j_all, ix], sy[j_all, iy], sz[j_all, iz]

        px = self._subpix_1d(sx, ix) * 0.5
        py = self._subpix_1d(sy, iy) * 0.5
        pz_bin = self._subpix_1d(sz, iz) * 0.5
        wb_z = ((pz_bin / 144.0 - 1.0) * RTMW3D_Z_RANGE).astype(np.float32)

        ones = np.ones((133, 1), dtype=np.float32)
        wb_xy = (np.concatenate([px[:, None], py[:, None], ones], axis=1) @ M_inv.T).astype(np.float32)
        wb_conf_2d = np.clip(0.5 * (mx + my), 0.0, 1.0).astype(np.float32)

        jb = np.arange(17)
        b_ix, b_iy, b_iz = ix[:17], iy[:17], iz[:17]
        wx = 0.5 * (sx[jb, np.clip(b_ix - 16, 0, 575)] + sx[jb, np.clip(b_ix + 16, 0, 575)])
        wy = 0.5 * (sy[jb, np.clip(b_iy - 16, 0, 767)] + sy[jb, np.clip(b_iy + 16, 0, 767)])
        wz = 0.5 * (sz[jb, np.clip(b_iz - 18, 0, 575)] + sz[jb, np.clip(b_iz + 18, 0, 575)])
        sharp_2d = 0.5 * (
            np.clip((mx[:17] - wx) / np.maximum(mx[:17], 0.08), 0.0, 1.0)
            + np.clip((my[:17] - wy) / np.maximum(my[:17], 0.08), 0.0, 1.0)
        )
        sh_z = np.clip((mz[:17] - wz) / np.maximum(mz[:17], 0.04), 0.0, 1.0)
        scale_px = float(np.hypot(M_inv[0, 0], M_inv[1, 0]))
        kpts_sigma = np.clip((1.3 + 5.5 * (1.0 - sharp_2d)) * scale_px, 1.3, 12.0).astype(np.float32)
        z_conf = np.clip((mz[:17] * 3.0) * (0.4 + 0.6 * sh_z), 0.0, 1.0).astype(np.float32)
        return wb_xy[:17], wb_conf_2d[:17], kpts_sigma, wb_z[:17], z_conf, wb_xy, wb_z, wb_conf_2d

    def _run_rtmpose_2d(self, rgb_bgr: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        crop_bgr, M_inv = self._crop_affine(rgb_bgr, bbox)
        inp = cv2.dnn.blobFromImage(crop_bgr, scalefactor=1.0, mean=(103.53, 116.28, 123.675), swapRB=True, crop=False)
        inp *= IMAGENET_INV_STD

        simcc_x, simcc_y = self._run_rtm(inp)
        sx, sy = simcc_x[0], simcc_y[0]
        j_idx = np.arange(17)
        idx_x, idx_y = np.argmax(sx, axis=1), np.argmax(sy, axis=1)
        max_x, max_y = sx[j_idx, idx_x], sy[j_idx, idx_y]

        px = self._subpix_1d(sx, idx_x) * 0.5
        py = self._subpix_1d(sy, idx_y) * 0.5
        wing_x = 0.5 * (sx[j_idx, np.clip(idx_x - 16, 0, 383)] + sx[j_idx, np.clip(idx_x + 16, 0, 383)])
        wing_y = 0.5 * (sy[j_idx, np.clip(idx_y - 16, 0, 511)] + sy[j_idx, np.clip(idx_y + 16, 0, 511)])
        sharpness = 0.5 * (
            np.clip((max_x - wing_x) / np.maximum(max_x, 0.08), 0.0, 1.0)
            + np.clip((max_y - wing_y) / np.maximum(max_y, 0.08), 0.0, 1.0)
        )
        rtm_conf = np.clip(0.5 * (max_x + max_y), 0.0, 1.0).astype(np.float32)

        ones = np.ones((17, 1), dtype=np.float32)
        kpts_xy = (np.concatenate([px[:, None], py[:, None], ones], axis=1) @ M_inv.T).astype(np.float32)
        scale_px = float(np.hypot(M_inv[0, 0], M_inv[1, 0]))
        kpts_sigma = np.clip((1.3 + 5.5 * (1.0 - sharpness)) * scale_px, 1.4, 12.0).astype(np.float32)
        return kpts_xy, rtm_conf, kpts_sigma

    def update_seg_async(self, rgb_bgr: np.ndarray, depth_m: np.ndarray | None = None, dcol: int = 0) -> None:
        """Run YOLO11-Seg on a background thread (or zero-CPU depth-ROI when seg=off) and publish fresh masks lock-free."""
        _clear_align_depth_cache()
        if not rgb_bgr.flags.c_contiguous:
            rgb_bgr = np.ascontiguousarray(rgb_bgr)
        if depth_m is not None and not depth_m.flags.c_contiguous:
            depth_m = np.ascontiguousarray(depth_m)
        if self.det_sess is None:
            if self._last_bbox is None or self._misses >= 2:
                box, sc = self._estimate_bbox_from_depth(depth_m, dcol=dcol)
                if box is not None:
                    self._last_bbox = box
                    self._last_person_score = sc
                    self._misses = 0
            return
        box, sc, pm, om, afm = self._run_yolo_seg(rgb_bgr, depth_m=depth_m, dcol=dcol)
        if box is not None:
            self._last_yolo_bbox = box.copy()
            self._last_bbox = box.copy() if self._last_bbox is None else (0.85 * box + 0.15 * self._last_bbox)
            self._last_person_mask = pm
            self._last_occ_mask = om
            self._last_occ_mask_dil = (cv2.dilate(om.astype(np.uint8), self._morph3) > 0) if (om is not None and np.any(om)) else om
            self._last_all_furn_mask_dil = (cv2.dilate(afm.astype(np.uint8), self._morph3) > 0) if (afm is not None and np.any(afm)) else afm
            self._last_person_score = sc
            self._misses = 0
            self._frames_since_seg = 0
        else:
            dbox, dsc, dpm = self._propose_person_from_bg_depth(depth_m, dcol=dcol, occ_mask=om, rgb_bgr=rgb_bgr)
            if dbox is not None:
                if self._last_bbox is None:
                    self._last_bbox = dbox.copy()
                else:
                    ix1 = max(float(dbox[0]), float(self._last_bbox[0]))
                    iy1 = max(float(dbox[1]), float(self._last_bbox[1]))
                    ix2 = min(float(dbox[2]), float(self._last_bbox[2]))
                    iy2 = min(float(dbox[3]), float(self._last_bbox[3]))
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    a1 = max(1.0, float((dbox[2] - dbox[0]) * (dbox[3] - dbox[1])))
                    a2 = max(1.0, float((self._last_bbox[2] - self._last_bbox[0]) * (self._last_bbox[3] - self._last_bbox[1])))
                    iou = inter / (a1 + a2 - inter + 1e-6)
                    self._last_bbox = dbox.copy() if iou < 0.25 else (0.75 * dbox + 0.25 * self._last_bbox)
                self._last_yolo_bbox = None
                self._last_person_mask = dpm
                self._last_occ_mask = om
                self._last_occ_mask_dil = (cv2.dilate(om.astype(np.uint8), self._morph3) > 0) if (om is not None and np.any(om)) else om
                self._last_all_furn_mask_dil = (cv2.dilate(afm.astype(np.uint8), self._morph3) > 0) if (afm is not None and np.any(afm)) else afm
                self._last_person_score = dsc
                self._misses = 0
                self._frames_since_seg = 0
            else:
                self._misses += 1
                if self._misses > 5:
                    self._last_bbox = None
                    self._last_yolo_bbox = None
                    self._last_person_mask = None
                    self._last_occ_mask = None
                    self._last_occ_mask_dil = None
                    self._last_all_furn_mask_dil = None

    def infer_multi(
        self,
        rgb_bgr: np.ndarray,
        depth_m: np.ndarray | None = None,
        dcol: int = 0,
        max_people: int = 3,
        prev_preds: dict[int, np.ndarray] | None = None,
    ) -> list[tuple[np.ndarray, Pose2DResult]]:
        """[EXPERIMENTAL] Multi-person RGB-D pose estimation returning up to `max_people` (bbox, Pose2DResult) pairs."""
        t0 = time.perf_counter()
        h, w = rgb_bgr.shape[:2]
        with self._seg_lock:
            if self.det_in_h == h and self.det_in_w == w:
                inp = self._fill_det_blob(rgb_bgr)
                scale, pad_x, pad_y = 1.0, 0, 0
            else:
                scale = min(self.det_in_w / float(w), self.det_in_h / float(h))
                nw, nh = int(round(w * scale)), int(round(h * scale))
                pad_x, pad_y = (self.det_in_w - nw) // 2, (self.det_in_h - nh) // 2
                self._det_canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(rgb_bgr, (nw, nh))
                inp = self._fill_det_blob(self._det_canvas)
            det_out, proto_out = self._run_det(inp)
        det = det_out[0]
        proto = proto_out[0]
        ph, pw = proto.shape[1], proto.shape[2]
        proto_flat = proto.reshape(32, -1)

        p_scores = det[4, :]
        p_idx = np.where(p_scores > 0.32)[0]
        if p_idx.size == 0:
            return []

        cd = det[:, p_idx]
        sc = p_scores[p_idx]
        cx, cy, bw, bh = cd[0], cd[1], cd[2], cd[3]
        boxes = np.stack(
            [(cx - 0.5 * bw - pad_x) / scale, (cy - 0.5 * bh - pad_y) / scale,
             (cx + 0.5 * bw - pad_x) / scale, (cy + 0.5 * bh - pad_y) / scale],
            axis=1,
        )
        kept = self._nms_boxes(boxes, sc, iou_thr=0.45, max_k=max_people)
        boxes = np.clip(boxes[kept], [0, 0, 16, 16], [w - 1, h - 1, w, h]).astype(np.float32)
        sc = sc[kept]
        cd = cd[:, kept]

        # Decode furniture occluder mask once (shared across all detected people)
        occ_mask = np.zeros((120, 160), dtype=bool)
        occ_sc = np.max(det[_OCCLUDER_ROWS, :], axis=0)
        o_idx = np.where(occ_sc > 0.28)[0]
        if o_idx.size > 0:
            od = det[:, o_idx]
            osc = occ_sc[o_idx]
            ocx, ocy, obw, obh = od[0], od[1], od[2], od[3]
            oboxes = np.stack(
                [(ocx - 0.5 * obw - pad_x) / scale, (ocy - 0.5 * obh - pad_y) / scale,
                 (ocx + 0.5 * obw - pad_x) / scale, (ocy + 0.5 * obh - pad_y) / scale],
                axis=1,
            )
            ko = self._nms_boxes(oboxes, osc, iou_thr=0.45, max_k=5)
            if ko:
                lg_o = (od[84:116, ko].T @ proto_flat).reshape(-1, ph, pw)
                for m_i, o_k in enumerate(ko):
                    bx = oboxes[o_k]
                    ix1, iy1 = max(0, int(bx[0] * 0.25)), max(0, int(bx[1] * 0.25))
                    ix2, iy2 = min(160, int(math.ceil(bx[2] * 0.25))), min(120, int(math.ceil(bx[3] * 0.25)))
                    if ix2 > ix1 and iy2 > iy1:
                        occ_mask[iy1:iy2, ix1:ix2] |= (lg_o[m_i, iy1:iy2, ix1:ix2] > -0.20)
        occ_dil = (cv2.dilate(occ_mask.astype(np.uint8), self._morph3) > 0) if np.any(occ_mask) else occ_mask

        # Decode all person masks in one vectorized BLAS GEMM
        lg_p = (cd[84:116, :].T @ proto_flat).reshape(-1, ph, pw)
        ds_multi = align_depth_to_rgb_120x160(depth_m, 1.85, dcol) if (depth_m is not None and np.any(occ_mask)) else None
        results: list[tuple[np.ndarray, Pose2DResult]] = []
        for i in range(len(kept)):
            bx = boxes[i]
            pm = np.zeros((120, 160), dtype=bool)
            ix1, iy1 = max(0, int(bx[0] * 0.25)), max(0, int(bx[1] * 0.25))
            ix2, iy2 = min(160, int(math.ceil(bx[2] * 0.25))), min(120, int(math.ceil(bx[3] * 0.25)))
            if ix2 > ix1 and iy2 > iy1:
                pm[iy1:iy2, ix1:ix2] = lg_p[i, iy1:iy2, ix1:ix2] > -0.32

            # Filter chair mask to foreground relative to this specific person's depth
            om_i = occ_mask.copy()
            om_dil_i = occ_dil.copy()
            if ds_multi is not None and np.any(pm):
                pz = ds_multi[pm & (ds_multi > 0.30)]
                if pz.size >= 15:
                    zr = _fast_pct(pz, 0.45)
                    fg_d = (ds_multi > 0.25) & (ds_multi < zr + 0.05)
                    om_i &= fg_d
                    om_dil_i &= fg_d

            kpts_z_rel = z_conf = wb_xy = wb_z = wb_conf = None
            if self.backbone in ("vitpose-plus-base", "vitpose-plus-small", "vitpose-plus-large", "vitpose-base", "vitpose-small"):
                kpts_xy, rtm_conf, kpts_sigma = self._run_vitpose(rgb_bgr, bx, predicted_kpts_2d=None, person_mask=pm, occ_mask_dil=om_dil_i)
            elif self.backbone == "rtmw3d-l":
                kpts_xy, rtm_conf, kpts_sigma, kpts_z_rel, z_conf, wb_xy, wb_z, wb_conf = self._run_rtmw3d_l(rgb_bgr, bx)
            else:
                kpts_xy, rtm_conf, kpts_sigma = self._run_rtmpose_2d(rgb_bgr, bx)

            sem_vis = np.full(17, 0.85, dtype=np.float32)
            fused_conf = rtm_conf.copy()
            for j in range(17):
                gx = int(_clamp(round(float(kpts_xy[j, 0]) * 0.25), 0, 159))
                gy = int(_clamp(round(float(kpts_xy[j, 1]) * 0.25), 0, 119))
                pr = float(np.mean(pm[max(0, gy - 2) : min(120, gy + 3), max(0, gx - 2) : min(160, gx + 3)]))
                oc = float(np.mean((om_dil_i if j >= 13 else om_i)[max(0, gy - 2) : min(120, gy + 3), max(0, gx - 2) : min(160, gx + 3)]))
                if pr >= 0.35 or (pr >= 0.22 and oc < 0.22):
                    sem_vis[j] = min(1.0, 0.75 + 0.30 * pr)
                elif oc >= 0.20 and j >= 11:
                    sem_vis[j] = 0.08
                    fused_conf[j] *= 0.42

            dt_ms = (time.perf_counter() - t0) * 1000.0
            results.append((
                bx,
                Pose2DResult(
                    kpts_xy=kpts_xy, kpts_conf=fused_conf, rtm_conf=rtm_conf, yolo_conf=sem_vis,
                    kpts_sigma=kpts_sigma, bbox_xyxy=bx.copy(), yolo_bbox=bx.copy(),
                    person_score=float(sc[i]), used_detector=True, infer_ms=dt_ms,
                    kpts_z_rel=kpts_z_rel, z_conf=z_conf, wholebody_xy=wb_xy,
                    wholebody_z_rel=wb_z, wholebody_conf=wb_conf,
                    person_mask=pm, occluder_mask=om_i, occluder_mask_dil=om_dil_i,
                    backbone=self.backbone,
                ),
            ))
        return results

    def infer(
        self,
        rgb_bgr: np.ndarray,
        predicted_kpts_2d: np.ndarray | None = None,
        depth_m: np.ndarray | None = None,
        dcol: int = 0,
        torso_z: float = 1.8,
        force_detect: bool = False,
        skip_detect: bool = False,
    ) -> Pose2DResult:
        t0 = time.perf_counter()
        _clear_align_depth_cache()
        if not rgb_bgr.flags.c_contiguous:
            rgb_bgr = np.ascontiguousarray(rgb_bgr)
        if depth_m is not None and not depth_m.flags.c_contiguous:
            depth_m = np.ascontiguousarray(depth_m)
        h, w = rgb_bgr.shape[:2]
        self._frame_idx += 1
        self._frames_since_seg += 1

        fast_motion = False
        if not skip_detect and self._frames_since_seg >= 4 and predicted_kpts_2d is not None and self._last_seg_kpts is not None:
            valid_m = np.isfinite(predicted_kpts_2d[[9, 10, 13, 14, 15, 16], 0])
            if np.any(valid_m):
                idxs = np.array([9, 10, 13, 14, 15, 16])[valid_m]
                if float(np.max(np.linalg.norm(predicted_kpts_2d[idxs] - self._last_seg_kpts[idxs], axis=1))) > 80.0:
                    fast_motion = True

        need_detect = (not skip_detect) and (
            force_detect
            or fast_motion
            or self._last_bbox is None
            or (self._frames_since_seg >= self.detect_interval)
            or (self._misses >= 2 and self._frames_since_seg >= 3)
        )

        used_detector = False
        if self.det_sess is None:
            if self._last_bbox is None or self._misses >= 3:
                box, sc = self._estimate_bbox_from_depth(depth_m, dcol=dcol)
                self._last_bbox = box
                self._last_person_score = sc
                self._misses = 0
        elif need_detect:
            used_detector = True
            self._frames_since_seg = 0
            box, sc, pm, om, afm = self._run_yolo_seg(rgb_bgr, depth_m=depth_m, dcol=dcol)
            if box is not None:
                self._last_yolo_bbox = box.copy()
                self._last_bbox = box.copy() if self._last_bbox is None else (0.90 * box + 0.10 * self._last_bbox)
                self._last_person_mask = pm
                self._last_occ_mask = om
                self._last_occ_mask_dil = (cv2.dilate(om.astype(np.uint8), self._morph3) > 0) if (om is not None and np.any(om)) else om
                self._last_all_furn_mask_dil = (cv2.dilate(afm.astype(np.uint8), self._morph3) > 0) if (afm is not None and np.any(afm)) else afm
                self._last_person_score = sc
                self._misses = 0
            else:
                dbox, dsc, dpm = self._propose_person_from_bg_depth(depth_m, dcol=dcol, occ_mask=om, rgb_bgr=rgb_bgr)
                if dbox is not None:
                    if self._last_bbox is None:
                        self._last_bbox = dbox.copy()
                    else:
                        ix1 = max(float(dbox[0]), float(self._last_bbox[0]))
                        iy1 = max(float(dbox[1]), float(self._last_bbox[1]))
                        ix2 = min(float(dbox[2]), float(self._last_bbox[2]))
                        iy2 = min(float(dbox[3]), float(self._last_bbox[3]))
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        a1 = max(1.0, float((dbox[2] - dbox[0]) * (dbox[3] - dbox[1])))
                        a2 = max(1.0, float((self._last_bbox[2] - self._last_bbox[0]) * (self._last_bbox[3] - self._last_bbox[1])))
                        iou = inter / (a1 + a2 - inter + 1e-6)
                        self._last_bbox = dbox.copy() if iou < 0.25 else (0.75 * dbox + 0.25 * self._last_bbox)
                    self._last_yolo_bbox = None
                    self._last_person_mask = dpm
                    self._last_occ_mask = om
                    self._last_occ_mask_dil = (cv2.dilate(om.astype(np.uint8), self._morph3) > 0) if (om is not None and np.any(om)) else om
                    self._last_all_furn_mask_dil = (cv2.dilate(afm.astype(np.uint8), self._morph3) > 0) if (afm is not None and np.any(afm)) else afm
                    self._last_person_score = dsc
                    self._misses = 0
                else:
                    self._misses += 1
                    if self._misses > 8:
                        self._last_bbox = None
                        self._last_yolo_bbox = None
                        self._last_person_mask = None
                        self._last_occ_mask = None
                        self._last_occ_mask_dil = None
                        self._last_all_furn_mask_dil = None

        # Snapshot async-seg state atomically so background iGPU-AsyncSeg never mutates mid-frame!
        cur_bbox = self._last_bbox
        cur_pm = self._last_person_mask
        cur_om = self._last_occ_mask
        cur_om_dil = self._last_occ_mask_dil
        cur_afm_dil = self._last_all_furn_mask_dil
        cur_ybox = self._last_yolo_bbox
        cur_pscore = self._last_person_score

        if cur_bbox is None:
            dt = (time.perf_counter() - t0) * 1000.0
            return Pose2DResult(
                kpts_xy=np.zeros((17, 2), dtype=np.float32),
                kpts_conf=np.zeros(17, dtype=np.float32),
                rtm_conf=np.zeros(17, dtype=np.float32),
                yolo_conf=np.zeros(17, dtype=np.float32),
                kpts_sigma=np.full(17, 50.0, dtype=np.float32),
                bbox_xyxy=None,
                yolo_bbox=None,
                person_score=0.0,
                used_detector=used_detector,
                infer_ms=dt,
                backbone=self.backbone,
            )

        # Online 3D static background depth subtraction (+ dark-cloth IR-shadow recovery) -> expands crop & masks!
        crop_box, eff_pm, peek_feet = self._update_bg_and_detect_peeking_limbs(
            depth_m, dcol, torso_z, cur_pm, cur_om_dil, cur_afm_dil, cur_bbox, rgb_bgr=rgb_bgr
        )

        kpts_z_rel = None
        z_conf = None
        wb_xy = None
        wb_z = None
        wb_conf = None

        if self.backbone in ("vitpose-plus-base", "vitpose-plus-small", "vitpose-plus-large", "vitpose-base", "vitpose-small"):
            kpts_xy, rtm_conf, kpts_sigma = self._run_vitpose(
                rgb_bgr, crop_box,
                predicted_kpts_2d=predicted_kpts_2d,
                person_mask=eff_pm if eff_pm is not None else cur_pm,
                occ_mask_dil=cur_om_dil,
                torso_z=torso_z,
            )
        elif self.backbone == "rtmw3d-l":
            kpts_xy, rtm_conf, kpts_sigma, kpts_z_rel, z_conf, wb_xy, wb_z, wb_conf = self._run_rtmw3d_l(rgb_bgr, crop_box)
        elif self.backbone == "rtmw3d-x":
            kpts_xy, rtm_conf, kpts_sigma, kpts_z_rel, z_conf, wb_xy, wb_z, wb_conf = self._run_rtmw3d_x(rgb_bgr, crop_box)
        else:
            kpts_xy, rtm_conf, kpts_sigma = self._run_rtmpose_2d(rgb_bgr, crop_box)

        pm = eff_pm if eff_pm is not None else cur_pm
        om = cur_om
        om_dil = cur_om_dil
        ybox = cur_ybox

        has_masks = (pm is not None) and (om is not None)
        kpts_luma, sem_pr_arr, sem_oc_arr, sem_vis, fused_conf, n_good, min_x, min_y, max_x, max_y = _pose_postprocess_17_njit(
            rgb_bgr,
            kpts_xy,
            rtm_conf,
            pm if pm is not None else _DUMMY_MASK_120,
            om if om is not None else _DUMMY_MASK_120,
            om_dil if om_dil is not None else _DUMMY_MASK_120,
            has_masks,
            om_dil is not None,
        )
        sem_pr: np.ndarray | None = sem_pr_arr if has_masks else None
        sem_oc: np.ndarray | None = sem_oc_arr if has_masks else None

        if used_detector:
            self._last_seg_kpts = kpts_xy.copy()

        # CRITICAL FIX (Eliminates 50 Hz bbox self-shrinking / head decapitation AND prevents bbox ratchet bloat!):
        # Between YOLO-Seg ticks, anchor strictly to ybox (last full-body YOLO box), expanding ONLY for confident
        # on-person outstretched limbs up to +-64 px (never shrinking inward and never ratcheting wider across frames!).
        self._last_pose_valid = (n_good >= 2)
        if n_good >= 4 and not used_detector:
            gx1 = _clamp(min_x - 36.0, 0.0, float(w - 1))
            gy1 = _clamp(min_y - 36.0, 0.0, float(h - 1))
            gx2 = _clamp(max_x + 36.0, gx1 + 32.0, float(w))
            gy2 = _clamp(max_y + 36.0, gy1 + 32.0, float(h))
            base_b = ybox if ybox is not None else cur_bbox
            self._last_bbox = np.array(
                [
                    min(float(base_b[0]), max(float(base_b[0]) - 110.0, gx1)),
                    min(float(base_b[1]), max(float(base_b[1]) - 110.0, gy1)),
                    max(float(base_b[2]), min(float(base_b[2]) + 110.0, gx2)),
                    max(float(base_b[3]), min(float(base_b[3]) + 110.0, gy2)),
                ],
                dtype=np.float32,
            )
        elif n_good < 2:
            self._misses += 1

        dt = (time.perf_counter() - t0) * 1000.0
        return Pose2DResult(
            kpts_xy=kpts_xy,
            kpts_conf=fused_conf,
            rtm_conf=rtm_conf,
            yolo_conf=sem_vis,
            kpts_sigma=kpts_sigma,
            bbox_xyxy=crop_box.copy(),
            yolo_bbox=ybox.copy() if ybox is not None else None,
            person_score=max(cur_pscore, 0.75 if self._misses == 0 else 0.35),
            used_detector=used_detector,
            infer_ms=dt,
            kpts_z_rel=kpts_z_rel,
            z_conf=z_conf,
            wholebody_xy=wb_xy,
            wholebody_z_rel=wb_z,
            wholebody_conf=wb_conf,
            person_mask=pm,
            occluder_mask=om,
            occluder_mask_dil=om_dil,
            peek_feet_3d=peek_feet,
            backbone=self.backbone,
            kpts_luma=kpts_luma,
            sem_pr=sem_pr,
            sem_oc=sem_oc,
        )
