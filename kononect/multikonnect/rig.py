"""Multikonnect v3.1 Rig Manager & 120 Hz Multi-View 3D Body Tracker (`kononect.multikonnect.rig`).

Orchestrates arbitrary mixtures of `RGB-D` (Kinect 1414/1473), `Depth-Only` (bandwidth-saving Kinects),
and `RGB-Only` (PlayStation 3 Eyes at 60-187 Hz, UVC webcams) cameras with:
  - Exposure-midpoint soft synchronization across heterogeneous frame rates
  - Auto-detected multi-vendor GPU 2D pose inference + non-blocking async iGPU YOLO11-Seg (~80-95 Hz Fusion!)
  - Multi-view epipolar L/R disambiguation + depth-bleed-immune Huber IRLS 3D triangulation (<0.4 ms/frame)
  - Biomechanical Human Pose Sanity Checker + analytical 2-bone forward-hinge knee IK + C1 foot-plant anti-skate
  - Smart-gated `KinectST-OccNet v7` causal 48-frame spatio-temporal occlusion recovery (Chrono-ROCm / CPU)
  - Zero-GPU 120.0 Hz predictive rollout emitting `Skeleton3DFrame` directly into Amethyst / VRChat OSC / UDP!
"""

from __future__ import annotations

from dataclasses import replace
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Collection, Sequence

import cv2
import numpy as np

from kinect_turbo_capture import CX_IR, T_IR_TO_RGB
from occlusion_tracker_3d import (
    BILATERAL_BONE_PAIRS,
    BONES,
    NUM_JOINTS,
    PARENT_OF,
    REST_LOCAL_OFFSET,
    JointState,
    OneEuroAniso,
    Skeleton3DFrame,
    _get_st_occnet_session,
)
from pose_estimator_dml import DirectMLPoseEngine
try:
    from pose_estimator_dml import _clear_align_depth_cache as _clear_dml_align_depth_cache
except Exception:
    _clear_dml_align_depth_cache = None  # type: ignore[assignment]
from ..depth_cloud_fit import DepthCloudFitReport, fit_skeleton_to_world_point_cloud
from ..gpu_runtime import GpuProfile, detect_gpu_profile
from ..pose_stream import JOINTS, Movement
from ..skeleton_schema import normalize_tracking_detail
from .biomechanics import BiomechanicalSanityChecker, PoseSanityReport, estimate_body_forward
from .cloud_fusion import (
    TdmCleanDepthHold,
    refine_feet_6dof_from_world_cloud,
    sample_multiview_person_fg_cloud,
)
from .recalibrator import AutoRecalibrator, CameraHealthStatus
from .body_filter import CALM, GLIDE_TAU, BodyFilter, BodyView, likely_right
from .body_surface import BodySurface, DepthView
from .dark_view import TRUST, ColorWatch, draw, is_black
from .depth_registration import IDENTITY, DepthRegistration
from .identity import LeftRightIdentityMonitor, fix_impossible_limb_labels
from .occlusion import HiddenLimbSolver, classify_visibility, drop_out_of_frame, with_shared_depth
from .rig_refine import FloorTracker, RefineReport, RigRefiner
from .solver import MultiViewJointSolution, MultikonnectSolver3D, read_view
from .sources import CameraNode, validate_multikonnect_rig_nodes
from .still_room import StillRoom
from .types import (
    CameraExtrinsics,
    CameraModality,
    CameraObservation,
    MultiViewFrame,
    RigCalibration,
)

Pose2DFn = Callable[[CameraObservation, np.ndarray | None], np.ndarray | None]

# Mapping COCO child joint -> BONES index for feeding person-specific learned bone lengths back into MultikonnectSolver3D
_CHILD_TO_BONE_IDX: dict[int, int] = {
    7: 5, 8: 6, 9: 7, 10: 8, 13: 11, 14: 12, 15: 13, 16: 14,
}
_LIMB_JOINTS: tuple[int, ...] = (7, 8, 9, 10, 13, 14, 15, 16)
_BODY_ST_IDXS: tuple[int, ...] = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
_PARENT_ARR = np.array([PARENT_OF.get(j, -1) for j in range(NUM_JOINTS)], dtype=np.int32)
_HAS_REST_ARR = np.array([j in REST_LOCAL_OFFSET for j in range(NUM_JOINTS)], dtype=np.bool_)
_REST_OFF_ARR = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
for _rj, _roff in REST_LOCAL_OFFSET.items():
    if 0 <= _rj < NUM_JOINTS:
        _REST_OFF_ARR[_rj] = _roff
_BODY_ST_ARR = np.array(_BODY_ST_IDXS, dtype=np.int32)
_BONE_IDX_BY_JOINT = np.array(
    [next((bi for bi, (_, c, _) in enumerate(BONES) if c == j), -1) for j in range(NUM_JOINTS)],
    dtype=np.int32,
)
_DEF_BONE_NORM_BY_JOINT = np.array(
    [next((d for _, c, d in BONES if c == j), 0.49) / 0.49 for j in range(NUM_JOINTS)],
    dtype=np.float32,
)
_BONE_NORM_MIN = np.maximum(0.03, _DEF_BONE_NORM_BY_JOINT * 0.45).astype(np.float32)
_BONE_NORM_MAX = np.minimum(1.55, _DEF_BONE_NORM_BY_JOINT * 1.85).astype(np.float32)
_DUMMY_2D_F32 = np.zeros((1, 1), dtype=np.float32)
_DUMMY_3D_F32 = np.zeros((1, 1, 1), dtype=np.float32)
_DUMMY_1D_F32 = np.zeros(1, dtype=np.float32)

# Locked ST-OccNet v11 (32-ch) Kinect frustum FOV & RGB->IR stereo constants (matching bio_v11_oof.py & occlusion_tracker_3d.py)
_V11_U_FOV: float = 320.0 / 525.0
_V11_V_FOV: float = 240.0 / 525.0
_V11_INV_U_FOV: float = 1.0 / _V11_U_FOV
_V11_INV_V_FOV: float = 1.0 / _V11_V_FOV
_FX_IR: float = 594.2143
_FY_IR: float = 591.0405
_CX_IR: float = float(CX_IR)
_CY_IR: float = 242.7391
_FX_RGB: float = 529.2151
_FY_RGB: float = 525.5639
_CX_RGB: float = 328.9427
_CY_RGB: float = 236.0
_T_IR_X: float = float(T_IR_TO_RGB[0])
_T_IR_Y: float = -0.0007
_T_IR_Z: float = -0.0040

try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]

_USE_NUMBA_ST_RING: bool = _njit is not None


def _maybe_njit(fn):
    return _njit(nogil=True, cache=True)(fn) if _njit is not None else fn


@_maybe_njit
def _clamp_f(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


@_maybe_njit
def _clamp_f32(x: np.float32, lo: np.float32, hi: np.float32) -> np.float32:
    return lo if x < lo else (hi if x > hi else x)


@_maybe_njit
def _mk_sort_f32_njit(arr: np.ndarray, n: int) -> None:
    """In-place iterative shellsort for small depth patch buffers (n <= 81, zero recursion)."""
    gap = 1
    while gap < n // 3:
        gap = gap * 3 + 1
    while gap >= 1:
        for i in range(gap, n):
            v = arr[i]
            j = i
            while j >= gap and arr[j - gap] > v:
                arr[j] = arr[j - gap]
                j -= gap
            arr[j] = v
        gap //= 3


@_maybe_njit
def _mk_sorted_pct_f32_njit(arr: np.ndarray, n: int, q: float) -> float:
    """Exact linear-interpolated percentile on sorted `arr[:n]` (matches `np.percentile(..., method='linear')`)."""
    if n <= 0:
        return 0.0
    if n == 1:
        return float(arr[0])
    pos = q * float(n - 1)
    lo = int(math.floor(pos))
    if lo < 0:
        lo = 0
    elif lo >= n - 1:
        return float(arr[n - 1])
    hi = lo + 1
    frac = pos - float(lo)
    return float(arr[lo]) + frac * (float(arr[hi]) - float(arr[lo]))


@_maybe_njit
def _mk_sample_v11_depth_cues_njit(
    depth_m: np.ndarray,
    j20_obs: np.ndarray,
    v20: np.ndarray,
    sanity_bad: np.ndarray,
    kpts_2d: np.ndarray,
    has_kpts_2d: bool,
    R_wc: np.ndarray,
    t_wc: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dcol: int,
    flip_depth_x: bool,
    depth_is_kinect_ir: bool,
    cur_depth_dz: np.ndarray,
    cur_depth_bimod: np.ndarray,
) -> None:
    """Compute exact v11 Ch 30 (`depth_obs_vs_torso_dz`) & Ch 31 (`depth_patch_bimodality`) in < 10 us."""
    for j in range(NUM_JOINTS):
        cur_depth_dz[j] = np.float32(0.0)
        cur_depth_bimod[j] = np.float32(0.0)
    h = depth_m.shape[0]
    w = depth_m.shape[1]
    if h < 10 or w < 10:
        return

    dx_t = float(j20_obs[17, 0]) - float(j20_obs[18, 0])
    dy_t = float(j20_obs[17, 1]) - float(j20_obs[18, 1])
    dz_t = float(j20_obs[17, 2]) - float(j20_obs[18, 2])
    l_torso = _clamp_f(math.sqrt(dx_t * dx_t + dy_t * dy_t + dz_t * dz_t), 0.32, 0.72)
    inv_lt = 1.0 / (l_torso if l_torso > 0.25 else 0.25)

    p18x = float(j20_obs[18, 0])
    p18y = -float(j20_obs[18, 1])
    p18z = float(j20_obs[18, 2])
    pelv_z = float(R_wc[2, 0]) * p18x + float(R_wc[2, 1]) * p18y + float(R_wc[2, 2]) * p18z + float(t_wc[2])
    tz_fb = pelv_z if (not math.isnan(pelv_z) and pelv_z > 0.30) else 1.6

    z_raw = np.zeros(NUM_JOINTS, dtype=np.float32)
    bimod_m = np.zeros(NUM_JOINTS, dtype=np.float32)
    p9_buf = np.empty(81, dtype=np.float32)
    p5_buf = np.empty(25, dtype=np.float32)

    for j in range(NUM_JOINTS):
        if (not v20[j]) or sanity_bad[j]:
            continue
        wx = float(j20_obs[j, 0])
        wy = -float(j20_obs[j, 1])
        wz = float(j20_obs[j, 2])
        xc = float(R_wc[0, 0]) * wx + float(R_wc[0, 1]) * wy + float(R_wc[0, 2]) * wz + float(t_wc[0])
        yc = float(R_wc[1, 0]) * wx + float(R_wc[1, 1]) * wy + float(R_wc[1, 2]) * wz + float(t_wc[1])
        zc = float(R_wc[2, 0]) * wx + float(R_wc[2, 1]) * wy + float(R_wc[2, 2]) * wz + float(t_wc[2])

        if j < 17 and has_kpts_2d and float(kpts_2d[j, 2]) > 0.10:
            u_r = float(kpts_2d[j, 0])
            v_r = float(kpts_2d[j, 1])
            z_ref = zc if zc > 0.30 else tz_fb
        elif zc > 0.30:
            u_r = fx * (xc / zc) + cx
            v_r = fy * (yc / zc) + cy
            z_ref = zc
        else:
            continue
        if math.isnan(u_r) or math.isnan(v_r) or math.isinf(u_r) or math.isinf(v_r):
            continue

        if depth_is_kinect_ir:
            z_s = z_ref if z_ref > 0.28 else 0.28
            u_unflip = (float(w - 1) - u_r) if flip_depth_x else u_r
            x_rgb = (u_unflip - _CX_RGB) * z_s / _FX_RGB
            y_rgb = (v_r - _CY_RGB) * z_s / _FY_RGB
            x_ir = x_rgb - _T_IR_X
            y_ir = y_rgb - _T_IR_Y
            z_ir = z_s - _T_IR_Z
            if z_ir < 0.25:
                z_ir = 0.25
            u_ir = (x_ir * _FX_IR / z_ir) + _CX_IR
            v_ir = (y_ir * _FY_IR / z_ir) + _CY_IR
            u_raw = u_ir - 0.5 * float(dcol)
            ud = (float(w - 1) - u_raw) if flip_depth_x else u_raw
            vd = v_ir
        else:
            ud = u_r
            vd = v_r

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
        if n9 < 9:
            continue
        _mk_sort_f32_njit(p9_buf, n9)
        if n5 >= 2:
            _mk_sort_f32_njit(p5_buf, n5)
            z_raw[j] = np.float32(_mk_sorted_pct_f32_njit(p5_buf, n5, 0.50))
        else:
            z_raw[j] = np.float32(_mk_sorted_pct_f32_njit(p9_buf, n9, 0.50))
        q15 = _mk_sorted_pct_f32_njit(p9_buf, n9, 0.15)
        q85 = _mk_sorted_pct_f32_njit(p9_buf, n9, 0.85)
        bm = q85 - q15
        bimod_m[j] = np.float32(bm if bm > 0.0 else 0.0)

    t_buf = np.empty(7, dtype=np.float32)
    nt = 0
    for tj in (5, 6, 11, 12, 17, 18, 19):
        zt = float(z_raw[tj])
        if zt >= 0.30:
            if pelv_z <= 0.30 or abs(zt - pelv_z) <= 0.45:
                t_buf[nt] = np.float32(zt)
                nt += 1
    if nt >= 2:
        _mk_sort_f32_njit(t_buf, nt)
        z_torso = _mk_sorted_pct_f32_njit(t_buf, nt, 0.50)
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


def _mk_sample_v11_depth_cues_numpy(
    depth_m: np.ndarray | None,
    j20_obs: np.ndarray,
    v20: np.ndarray,
    sanity_bad: np.ndarray,
    kpts_2d: np.ndarray | None,
    R_wc: np.ndarray,
    t_wc: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dcol: int,
    flip_depth_x: bool,
    depth_is_kinect_ir: bool,
    cur_depth_dz: np.ndarray,
    cur_depth_bimod: np.ndarray,
) -> None:
    """Pure-NumPy fallback for `_mk_sample_v11_depth_cues_njit` (exact < 1e-6 parity, zero numba dependency)."""
    cur_depth_dz.fill(0.0)
    cur_depth_bimod.fill(0.0)
    if depth_m is None or depth_m.shape[0] < 10 or depth_m.shape[1] < 10:
        return
    h, w = depth_m.shape
    d_t = j20_obs[17] - j20_obs[18]
    l_torso = _clamp_f(math.sqrt(float(d_t[0] * d_t[0] + d_t[1] * d_t[1] + d_t[2] * d_t[2])), 0.32, 0.72)
    inv_lt = 1.0 / max(l_torso, 0.25)

    p18_cv = np.array([float(j20_obs[18, 0]), -float(j20_obs[18, 1]), float(j20_obs[18, 2])], dtype=np.float64)
    pelv_z = float(R_wc[2] @ p18_cv + t_wc[2])
    tz_fb = pelv_z if (math.isfinite(pelv_z) and pelv_z > 0.30) else 1.6

    z_raw = np.zeros(NUM_JOINTS, dtype=np.float32)
    bimod_m = np.zeros(NUM_JOINTS, dtype=np.float32)
    for j in range(NUM_JOINTS):
        if (not bool(v20[j])) or bool(sanity_bad[j]):
            continue
        p_cv = np.array([float(j20_obs[j, 0]), -float(j20_obs[j, 1]), float(j20_obs[j, 2])], dtype=np.float64)
        pc = R_wc @ p_cv + t_wc
        zc = float(pc[2])
        if j < 17 and kpts_2d is not None and float(kpts_2d[j, 2]) > 0.10:
            u_r, v_r = float(kpts_2d[j, 0]), float(kpts_2d[j, 1])
            z_ref = zc if zc > 0.30 else tz_fb
        elif zc > 0.30:
            u_r = fx * (float(pc[0]) / zc) + cx
            v_r = fy * (float(pc[1]) / zc) + cy
            z_ref = zc
        else:
            continue
        if not (math.isfinite(u_r) and math.isfinite(v_r)):
            continue
        if depth_is_kinect_ir:
            z_s = max(z_ref, 0.28)
            u_unflip = (float(w - 1) - u_r) if flip_depth_x else u_r
            x_rgb = (u_unflip - _CX_RGB) * z_s / _FX_RGB
            y_rgb = (v_r - _CY_RGB) * z_s / _FY_RGB
            x_ir = x_rgb - _T_IR_X
            y_ir = y_rgb - _T_IR_Y
            z_ir = max(z_s - _T_IR_Z, 0.25)
            u_ir = (x_ir * _FX_IR / z_ir) + _CX_IR
            v_ir = (y_ir * _FY_IR / z_ir) + _CY_IR
            u_raw = u_ir - 0.5 * float(dcol)
            ud = (float(w - 1) - u_raw) if flip_depth_x else u_raw
            vd = v_ir
        else:
            ud, vd = u_r, v_r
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
def _mk_st_ring_push_and_pack_njit(
    j20_obs: np.ndarray,
    c20: np.ndarray,
    v20: np.ndarray,
    sanity_bad: np.ndarray,
    state_is_vis: np.ndarray,
    prev_pos: np.ndarray,
    dt_c: float,
    bone_lengths: np.ndarray,
    has_floor_y: bool,
    floor_y_val: float,
    parent_arr: np.ndarray,
    rest_off_arr: np.ndarray,
    has_rest_arr: np.ndarray,
    body_st_arr: np.ndarray,
    bone_idx_by_joint: np.ndarray,
    bone_norm_min: np.ndarray,
    bone_norm_max: np.ndarray,
    buf_pos: np.ndarray,
    buf_vis: np.ndarray,
    buf_conf: np.ndarray,
    buf_dt: np.ndarray,
    buf_occ_sec: np.ndarray,
    buf_v_entry: np.ndarray,
    v_entry_latched: np.ndarray,
    cur_depth_dz: np.ndarray,
    cur_depth_bimod: np.ndarray,
    buf_v11: np.ndarray,
    cur_pos: np.ndarray,
    cur_vis: np.ndarray,
    st_feat: np.ndarray,
    buf_head: int,
    buf_len: int,
    seq_len: int,
    in_dim: int,
    st_cooldown: int,
) -> tuple[bool, int, int, int, float, float, float, float]:
    """Zero-shift circular ring update + smart body-gate + fused 12/16/22/25/32-ch ST-OccNet feature pack."""
    cur_conf = np.empty(NUM_JOINTS, dtype=np.float32)
    chain = np.empty(12, dtype=np.int32)

    for j in range(NUM_JOINTS):
        cv = float(c20[j])
        cur_conf[j] = 0.0 if cv < 0.0 else (1.0 if cv > 1.0 else cv)
        if v20[j] and (not sanity_bad[j]):
            cur_pos[j, 0] = j20_obs[j, 0]
            cur_pos[j, 1] = j20_obs[j, 1]
            cur_pos[j, 2] = j20_obs[j, 2]
            cur_vis[j] = 1.0 if state_is_vis[j] else 0.55
        else:
            cur_vis[j] = 0.0
            if buf_len > 0 and float(buf_pos[buf_head, j, 2]) > 0.25:
                cur_pos[j, 0] = buf_pos[buf_head, j, 0]
                cur_pos[j, 1] = buf_pos[buf_head, j, 1]
                cur_pos[j, 2] = buf_pos[buf_head, j, 2]
            elif float(prev_pos[j, 2]) > 0.25:
                cur_pos[j, 0] = prev_pos[j, 0]
                cur_pos[j, 1] = prev_pos[j, 1]
                cur_pos[j, 2] = prev_pos[j, 2]
            else:
                ax = float(j20_obs[18, 0])
                ay = float(j20_obs[18, 1])
                az = float(j20_obs[18, 2])
                n_ch = 0
                cj = j
                while parent_arr[cj] >= 0 and cj != 18 and cj != 17 and n_ch < 12:
                    chain[n_ch] = cj
                    n_ch += 1
                    cj = int(parent_arr[cj])
                    if v20[cj] and float(j20_obs[cj, 2]) > 0.25:
                        ax = float(j20_obs[cj, 0])
                        ay = float(j20_obs[cj, 1])
                        az = float(j20_obs[cj, 2])
                        break
                for ci in range(n_ch - 1, -1, -1):
                    node = int(chain[ci])
                    if has_rest_arr[node]:
                        ax += float(rest_off_arr[node, 0])
                        ay += float(rest_off_arr[node, 1])
                        az += float(rest_off_arr[node, 2])
                cur_pos[j, 0] = ax
                cur_pos[j, 1] = ay
                cur_pos[j, 2] = az

    if buf_len == 0:
        for t in range(seq_len):
            buf_dt[t] = dt_c
            for j in range(NUM_JOINTS):
                buf_pos[t, j, 0] = cur_pos[j, 0]
                buf_pos[t, j, 1] = cur_pos[j, 1]
                buf_pos[t, j, 2] = cur_pos[j, 2]
                buf_vis[t, j] = cur_vis[j]
                buf_conf[t, j] = cur_conf[j]
                if in_dim >= 22:
                    buf_occ_sec[t, j] = 0.0
                if in_dim >= 25:
                    buf_v_entry[t, j, 0] = 0.0
                    buf_v_entry[t, j, 1] = 0.0
                    buf_v_entry[t, j, 2] = 0.0
        if in_dim >= 25:
            for j in range(NUM_JOINTS):
                v_entry_latched[j, 0] = 0.0
                v_entry_latched[j, 1] = 0.0
                v_entry_latched[j, 2] = 0.0
        if in_dim >= 32:
            for j in range(NUM_JOINTS):
                vis_j0 = float(cur_vis[j])
                if vis_j0 < 0.1 and float(prev_pos[j, 2]) > 0.15:
                    px_p = float(prev_pos[j, 0])
                    py_p = float(prev_pos[j, 1])
                    pz_p = float(prev_pos[j, 2])
                else:
                    px_p = float(cur_pos[j, 0])
                    py_p = float(cur_pos[j, 1])
                    pz_p = float(cur_pos[j, 2])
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
                ddz_j = cur_depth_dz[j] if vis_j0 > 0.1 else np.float32(0.0)
                dbm_j = cur_depth_bimod[j] if vis_j0 > 0.1 else np.float32(0.0)
                for t in range(seq_len):
                    buf_v11[t, j, 0] = oof_um
                    buf_v11[t, j, 1] = oof_vm
                    buf_v11[t, j, 2] = oof_su
                    buf_v11[t, j, 3] = oof_sv
                    buf_v11[t, j, 4] = near_m
                    buf_v11[t, j, 5] = ddz_j
                    buf_v11[t, j, 6] = dbm_j
        return False, seq_len - 1, 1, st_cooldown, 0.0, 0.0, 0.0, 0.50

    prev_head = buf_head
    new_head = buf_head + 1
    if new_head >= seq_len:
        new_head = 0
    buf_dt[new_head] = dt_c

    idx3 = prev_head - 3
    if idx3 < 0:
        idx3 += seq_len
    inv_dt3_lt = 0.0
    if in_dim >= 25:
        idx1 = prev_head - 1
        if idx1 < 0:
            idx1 += seq_len
        idx2 = prev_head - 2
        if idx2 < 0:
            idx2 += seq_len
        dt3 = float(buf_dt[prev_head]) + float(buf_dt[idx1]) + float(buf_dt[idx2])
        d_prev = buf_pos[prev_head, 17] - buf_pos[prev_head, 18]
        lt_prev = _clamp_f(np.float64(np.sqrt(np.dot(d_prev, d_prev))), 0.32, 0.72)
        if dt3 > 1e-4:
            inv_dt3_lt = 1.0 / (dt3 * lt_prev)

    for j in range(NUM_JOINTS):
        buf_pos[new_head, j, 0] = cur_pos[j, 0]
        buf_pos[new_head, j, 1] = cur_pos[j, 1]
        buf_pos[new_head, j, 2] = cur_pos[j, 2]
        vis_j = float(cur_vis[j])
        buf_vis[new_head, j] = vis_j
        buf_conf[new_head, j] = cur_conf[j]
        if in_dim >= 22:
            if vis_j > 0.1:
                buf_occ_sec[new_head, j] = 0.0
                if in_dim >= 25:
                    v_entry_latched[j, 0] = 0.0
                    v_entry_latched[j, 1] = 0.0
                    v_entry_latched[j, 2] = 0.0
                    buf_v_entry[new_head, j, 0] = 0.0
                    buf_v_entry[new_head, j, 1] = 0.0
                    buf_v_entry[new_head, j, 2] = 0.0
            else:
                occ_s = float(buf_occ_sec[prev_head, j]) + dt_c
                buf_occ_sec[new_head, j] = occ_s
                if in_dim >= 25:
                    if float(buf_vis[prev_head, j]) > 0.1:
                        v_entry_latched[j, 0] = _clamp_f((float(buf_pos[prev_head, j, 0]) - float(buf_pos[idx3, j, 0])) * inv_dt3_lt, -6.0, 6.0)
                        v_entry_latched[j, 1] = _clamp_f((float(buf_pos[prev_head, j, 1]) - float(buf_pos[idx3, j, 1])) * inv_dt3_lt, -6.0, 6.0)
                        v_entry_latched[j, 2] = _clamp_f((float(buf_pos[prev_head, j, 2]) - float(buf_pos[idx3, j, 2])) * inv_dt3_lt, -6.0, 6.0)
                    v_dec = math.exp(-occ_s * (1.0 / 3.5))
                    buf_v_entry[new_head, j, 0] = float(v_entry_latched[j, 0]) * v_dec
                    buf_v_entry[new_head, j, 1] = float(v_entry_latched[j, 1]) * v_dec
                    buf_v_entry[new_head, j, 2] = float(v_entry_latched[j, 2]) * v_dec
        if in_dim >= 32:
            if vis_j < 0.1 and float(prev_pos[j, 2]) > 0.15:
                px_p = float(prev_pos[j, 0])
                py_p = float(prev_pos[j, 1])
                pz_p = float(prev_pos[j, 2])
            else:
                px_p = float(cur_pos[j, 0])
                py_p = float(cur_pos[j, 1])
                pz_p = float(cur_pos[j, 2])
            if pz_p > 0.10:
                z_cl = pz_p if pz_p > 0.45 else 0.45
                ru_p = px_p / z_cl
                rv_p = py_p / z_cl
                a_ru = -ru_p if ru_p < 0.0 else ru_p
                a_rv = -rv_p if rv_p < 0.0 else rv_p
                buf_v11[new_head, j, 0] = np.float32(_clamp_f((a_ru - _V11_U_FOV) * _V11_INV_U_FOV, -1.0, 2.0))
                buf_v11[new_head, j, 1] = np.float32(_clamp_f((a_rv - _V11_V_FOV) * _V11_INV_V_FOV, -1.0, 2.0))
                buf_v11[new_head, j, 2] = np.float32(1.0 if ru_p > _V11_U_FOV else (-1.0 if ru_p < -_V11_U_FOV else 0.0))
                buf_v11[new_head, j, 3] = np.float32(1.0 if rv_p < -_V11_V_FOV else (-1.0 if rv_p > _V11_V_FOV else 0.0))
                buf_v11[new_head, j, 4] = np.float32(_clamp_f((0.55 - pz_p) * (1.0 / 0.30), 0.0, 1.0))
            else:
                buf_v11[new_head, j, 0] = np.float32(0.0)
                buf_v11[new_head, j, 1] = np.float32(0.0)
                buf_v11[new_head, j, 2] = np.float32(0.0)
                buf_v11[new_head, j, 3] = np.float32(0.0)
                buf_v11[new_head, j, 4] = np.float32(0.0)
            buf_v11[new_head, j, 5] = cur_depth_dz[j] if vis_j > 0.1 else np.float32(0.0)
            buf_v11[new_head, j, 6] = cur_depth_bimod[j] if vis_j > 0.1 else np.float32(0.0)

    new_len = buf_len + 1 if buf_len < seq_len else seq_len
    if new_len < 6:
        return False, new_head, new_len, st_cooldown, 0.0, 0.0, 0.0, 0.50

    need_st = False
    n_body = body_st_arr.shape[0]
    for gi in range(n_body):
        j = int(body_st_arr[gi])
        if float(cur_vis[j]) < 0.45 or sanity_bad[j]:
            need_st = True
            break
    if need_st:
        st_cooldown = 4
    elif st_cooldown > 0:
        st_cooldown -= 1
        need_st = True
    if not need_st:
        return False, new_head, new_len, st_cooldown, 0.0, 0.0, 0.0, 0.50

    pelv_x32 = cur_pos[18, 0]
    pelv_y32 = cur_pos[18, 1]
    pelv_z32 = cur_pos[18, 2]
    pelv_x = float(pelv_x32)
    pelv_y = float(pelv_y32)
    pelv_z = float(pelv_z32)
    d_torso = cur_pos[17] - cur_pos[18]
    l_torso = _clamp_f(np.float64(np.sqrt(np.dot(d_torso, d_torso))), 0.32, 0.72)
    inv_l = 1.0 / l_torso
    inv_l32 = np.float32(inv_l)
    neg8 = np.float32(-8.0)
    pos8 = np.float32(8.0)
    neg12 = np.float32(-1.2)
    pos12 = np.float32(1.2)
    zmin32 = np.float32(0.45)
    inv_dt_scale32 = np.float32(1.0 / 0.033)
    dt_lo32 = np.float32(0.2)
    dt_hi32 = np.float32(3.0)
    inv_occ32 = np.float32(1.0 / 2.5)
    zero32 = np.float32(0.0)
    occ_hi32 = np.float32(1.5)
    fl_lo32 = np.float32(-0.5)
    fl_hi32 = np.float32(4.5)
    half32 = np.float32(0.50)

    bone_len_norm = np.empty(NUM_JOINTS, dtype=np.float32)
    floor_eff32 = np.float32(0.0)
    if in_dim >= 22:
        pelv_bn = l_torso * (1.0 / 0.49)
        for j in range(NUM_JOINTS):
            bi = int(bone_idx_by_joint[j])
            bv = (float(bone_lengths[bi]) * inv_l) if bi >= 0 else pelv_bn
            bone_len_norm[j] = _clamp_f(bv, float(bone_norm_min[j]), float(bone_norm_max[j]))
        if has_floor_y:
            floor_eff32 = np.float32(floor_y_val)
        elif float(cur_pos[15, 2]) > 0.25 or float(cur_pos[16, 2]) > 0.25:
            y15 = float(cur_pos[15, 1])
            y16 = float(cur_pos[16, 1])
            floor_eff32 = np.float32((y15 if y15 < y16 else y16) - 0.055)
        else:
            floor_eff32 = np.float32(pelv_y - 0.88)

    # Pure float32 circular-unroll pack (bit-exact with NumPy 2.x NEP-50 float32 arithmetic, zero scratch alloc!)
    for t in range(seq_len):
        ri = new_head + 1 + t
        if ri >= seq_len:
            ri -= seq_len
        dt_r32 = buf_dt[ri]
        dt_n32 = _clamp_f32(np.float32(dt_r32 * inv_dt_scale32), dt_lo32, dt_hi32)
        for j in range(NUM_JOINTS):
            px32 = buf_pos[ri, j, 0]
            py32 = buf_pos[ri, j, 1]
            pz32 = buf_pos[ri, j, 2]
            pn0 = np.float32(np.float32(px32 - pelv_x32) * inv_l32)
            pn1 = np.float32(np.float32(py32 - pelv_y32) * inv_l32)
            pn2 = np.float32(np.float32(pz32 - pelv_z32) * inv_l32)
            st_feat[0, t, j, 0] = pn0
            st_feat[0, t, j, 1] = pn1
            st_feat[0, t, j, 2] = pn2
            vis32 = buf_vis[ri, j]
            is_vis = float(vis32) > 0.1
            if t == 0:
                st_feat[0, 0, j, 3] = zero32
                st_feat[0, 0, j, 4] = zero32
                st_feat[0, 0, j, 5] = zero32
            elif is_vis:
                st_feat[0, t, j, 3] = _clamp_f32(np.float32(np.float32(pn0 - st_feat[0, t - 1, j, 0]) / dt_r32), neg8, pos8)
                st_feat[0, t, j, 4] = _clamp_f32(np.float32(np.float32(pn1 - st_feat[0, t - 1, j, 1]) / dt_r32), neg8, pos8)
                st_feat[0, t, j, 5] = _clamp_f32(np.float32(np.float32(pn2 - st_feat[0, t - 1, j, 2]) / dt_r32), neg8, pos8)
            else:
                st_feat[0, t, j, 3] = zero32
                st_feat[0, t, j, 4] = zero32
                st_feat[0, t, j, 5] = zero32
            st_feat[0, t, j, 6] = vis32
            st_feat[0, t, j, 7] = buf_conf[ri, j]
            st_feat[0, t, j, 8] = zero32
            st_feat[0, t, j, 9] = zero32
            st_feat[0, t, j, 10] = zero32
            st_feat[0, t, j, 11] = dt_n32
            if in_dim >= 16:
                if is_vis:
                    z_s32 = pz32 if pz32 > zmin32 else zmin32
                    st_feat[0, t, j, 12] = _clamp_f32(np.float32(px32 / z_s32), neg12, pos12)
                    st_feat[0, t, j, 13] = _clamp_f32(np.float32(py32 / z_s32), neg12, pos12)
                else:
                    st_feat[0, t, j, 12] = zero32
                    st_feat[0, t, j, 13] = zero32
                st_feat[0, t, j, 14] = half32
                st_feat[0, t, j, 15] = vis32
                if in_dim >= 22:
                    st_feat[0, t, j, 16] = _clamp_f32(np.float32(buf_occ_sec[ri, j] * inv_occ32), zero32, occ_hi32)
                    st_feat[0, t, j, 17] = zero32
                    st_feat[0, t, j, 18] = zero32
                    st_feat[0, t, j, 19] = zero32
                    st_feat[0, t, j, 20] = bone_len_norm[j]
                    st_feat[0, t, j, 21] = _clamp_f32(np.float32(np.float32(py32 - floor_eff32) * inv_l32), fl_lo32, fl_hi32)
                    if in_dim >= 25:
                        st_feat[0, t, j, 22] = buf_v_entry[ri, j, 0]
                        st_feat[0, t, j, 23] = buf_v_entry[ri, j, 1]
                        st_feat[0, t, j, 24] = buf_v_entry[ri, j, 2]
                        if in_dim >= 32:
                            st_feat[0, t, j, 25] = buf_v11[ri, j, 0]
                            st_feat[0, t, j, 26] = buf_v11[ri, j, 1]
                            st_feat[0, t, j, 27] = buf_v11[ri, j, 2]
                            st_feat[0, t, j, 28] = buf_v11[ri, j, 3]
                            st_feat[0, t, j, 29] = buf_v11[ri, j, 4]
                            if is_vis:
                                st_feat[0, t, j, 30] = buf_v11[ri, j, 5]
                                st_feat[0, t, j, 31] = buf_v11[ri, j, 6]
                            else:
                                st_feat[0, t, j, 30] = zero32
                                st_feat[0, t, j, 31] = zero32
                            for ch in range(32, in_dim):
                                st_feat[0, t, j, ch] = zero32
                        else:
                            for ch in range(25, in_dim):
                                st_feat[0, t, j, ch] = zero32
                    else:
                        for ch in range(22, in_dim):
                            st_feat[0, t, j, ch] = zero32
                else:
                    for ch in range(16, in_dim):
                        st_feat[0, t, j, ch] = zero32
            else:
                for ch in range(12, in_dim):
                    st_feat[0, t, j, ch] = zero32

    return True, new_head, new_len, st_cooldown, pelv_x, pelv_y, pelv_z, l_torso


def _mk_st_ring_push_and_pack_numpy(
    j20_obs: np.ndarray,
    c20: np.ndarray,
    v20: np.ndarray,
    sanity_bad: np.ndarray,
    state_is_vis: np.ndarray,
    prev_pos: np.ndarray,
    dt_c: float,
    bone_lengths: np.ndarray,
    has_floor_y: bool,
    floor_y_val: float,
    buf_pos: np.ndarray,
    buf_vis: np.ndarray,
    buf_conf: np.ndarray,
    buf_dt: np.ndarray,
    buf_occ_sec: np.ndarray,
    buf_v_entry: np.ndarray,
    v_entry_latched: np.ndarray,
    cur_pos: np.ndarray,
    cur_vis: np.ndarray,
    st_feat: np.ndarray,
    buf_head: int,
    buf_len: int,
    seq_len: int,
    in_dim: int,
    st_cooldown: int,
    cur_depth_dz: np.ndarray | None = None,
    cur_depth_bimod: np.ndarray | None = None,
    buf_v11: np.ndarray | None = None,
) -> tuple[bool, int, int, int, float, float, float, float]:
    """Pure-NumPy zero-shift circular ring update + vectorized 12/16/22/25/32-ch feature pack (no-Numba fallback)."""
    cur_conf = np.clip(c20, 0.0, 1.0).astype(np.float32, copy=False)
    for j in range(NUM_JOINTS):
        if v20[j] and not sanity_bad[j]:
            cur_pos[j] = j20_obs[j]
            cur_vis[j] = 1.0 if state_is_vis[j] else 0.55
        else:
            cur_vis[j] = 0.0
            if buf_len > 0 and float(buf_pos[buf_head, j, 2]) > 0.25:
                cur_pos[j] = buf_pos[buf_head, j]
            elif float(prev_pos[j, 2]) > 0.25:
                cur_pos[j] = prev_pos[j]
            else:
                p_anc = j20_obs[18].copy()
                chain = []
                cj = j
                while cj in PARENT_OF and cj not in (18, 17):
                    chain.append(cj)
                    cj = PARENT_OF[cj]
                    if v20[cj] and float(j20_obs[cj, 2]) > 0.25:
                        p_anc = j20_obs[cj].copy()
                        break
                for node in reversed(chain):
                    if node in REST_LOCAL_OFFSET:
                        p_anc = p_anc + REST_LOCAL_OFFSET[node]
                cur_pos[j] = p_anc

    if buf_len == 0:
        buf_pos[:] = cur_pos[None, :, :]
        buf_vis[:] = cur_vis[None, :]
        buf_conf[:] = cur_conf[None, :]
        buf_dt[:] = dt_c
        if in_dim >= 22:
            buf_occ_sec.fill(0.0)
        if in_dim >= 25:
            buf_v_entry.fill(0.0)
            v_entry_latched.fill(0.0)
        if in_dim >= 32 and buf_v11 is not None and buf_v11.shape[0] == seq_len:
            for j in range(NUM_JOINTS):
                vis_j0 = float(cur_vis[j])
                if vis_j0 < 0.1 and float(prev_pos[j, 2]) > 0.15:
                    px_p, py_p, pz_p = float(prev_pos[j, 0]), float(prev_pos[j, 1]), float(prev_pos[j, 2])
                else:
                    px_p, py_p, pz_p = float(cur_pos[j, 0]), float(cur_pos[j, 1]), float(cur_pos[j, 2])
                if pz_p > 0.10:
                    z_cl = max(pz_p, 0.45)
                    ru_p, rv_p = px_p / z_cl, py_p / z_cl
                    buf_v11[:, j, 0] = np.float32(_clamp_f((abs(ru_p) - _V11_U_FOV) * _V11_INV_U_FOV, -1.0, 2.0))
                    buf_v11[:, j, 1] = np.float32(_clamp_f((abs(rv_p) - _V11_V_FOV) * _V11_INV_V_FOV, -1.0, 2.0))
                    buf_v11[:, j, 2] = np.float32(1.0 if ru_p > _V11_U_FOV else (-1.0 if ru_p < -_V11_U_FOV else 0.0))
                    buf_v11[:, j, 3] = np.float32(1.0 if rv_p < -_V11_V_FOV else (-1.0 if rv_p > _V11_V_FOV else 0.0))
                    buf_v11[:, j, 4] = np.float32(_clamp_f((0.55 - pz_p) * (1.0 / 0.30), 0.0, 1.0))
                else:
                    buf_v11[:, j, 0:5] = np.float32(0.0)
                buf_v11[:, j, 5] = cur_depth_dz[j] if (cur_depth_dz is not None and vis_j0 > 0.1) else np.float32(0.0)
                buf_v11[:, j, 6] = cur_depth_bimod[j] if (cur_depth_bimod is not None and vis_j0 > 0.1) else np.float32(0.0)
        return False, seq_len - 1, 1, st_cooldown, 0.0, 0.0, 0.0, 0.50

    prev_head = buf_head
    new_head = (buf_head + 1) % seq_len
    buf_pos[new_head] = cur_pos
    buf_vis[new_head] = cur_vis
    buf_conf[new_head] = cur_conf
    buf_dt[new_head] = dt_c

    if in_dim >= 22:
        vis_now = cur_vis > 0.1
        occ_s = np.where(vis_now, 0.0, buf_occ_sec[prev_head] + dt_c).astype(np.float32)
        buf_occ_sec[new_head] = occ_s
        if in_dim >= 25:
            idx1 = (prev_head - 1) % seq_len
            idx2 = (prev_head - 2) % seq_len
            idx3 = (prev_head - 3) % seq_len
            dt3 = float(buf_dt[prev_head]) + float(buf_dt[idx1]) + float(buf_dt[idx2])
            lt_prev = float(np.clip(np.linalg.norm(buf_pos[prev_head, 17] - buf_pos[prev_head, 18]), 0.32, 0.72))
            inv_dt3_lt = (1.0 / (dt3 * lt_prev)) if dt3 > 1e-4 else 0.0
            just_occ = (~vis_now) & (buf_vis[prev_head] > 0.1)
            if np.any(just_occ):
                v_lat = np.clip((buf_pos[prev_head] - buf_pos[idx3]) * inv_dt3_lt, -6.0, 6.0).astype(np.float32)
                v_entry_latched[just_occ] = v_lat[just_occ]
            v_entry_latched[vis_now] = 0.0
            v_dec = np.exp(-occ_s * (1.0 / 3.5)).astype(np.float32)
            buf_v_entry[new_head] = np.where(vis_now[:, None], 0.0, v_entry_latched * v_dec[:, None]).astype(np.float32)
    if in_dim >= 32 and buf_v11 is not None and buf_v11.shape[0] == seq_len:
        for j in range(NUM_JOINTS):
            vis_j = float(cur_vis[j])
            if vis_j < 0.1 and float(prev_pos[j, 2]) > 0.15:
                px_p, py_p, pz_p = float(prev_pos[j, 0]), float(prev_pos[j, 1]), float(prev_pos[j, 2])
            else:
                px_p, py_p, pz_p = float(cur_pos[j, 0]), float(cur_pos[j, 1]), float(cur_pos[j, 2])
            if pz_p > 0.10:
                z_cl = max(pz_p, 0.45)
                ru_p, rv_p = px_p / z_cl, py_p / z_cl
                buf_v11[new_head, j, 0] = np.float32(_clamp_f((abs(ru_p) - _V11_U_FOV) * _V11_INV_U_FOV, -1.0, 2.0))
                buf_v11[new_head, j, 1] = np.float32(_clamp_f((abs(rv_p) - _V11_V_FOV) * _V11_INV_V_FOV, -1.0, 2.0))
                buf_v11[new_head, j, 2] = np.float32(1.0 if ru_p > _V11_U_FOV else (-1.0 if ru_p < -_V11_U_FOV else 0.0))
                buf_v11[new_head, j, 3] = np.float32(1.0 if rv_p < -_V11_V_FOV else (-1.0 if rv_p > _V11_V_FOV else 0.0))
                buf_v11[new_head, j, 4] = np.float32(_clamp_f((0.55 - pz_p) * (1.0 / 0.30), 0.0, 1.0))
            else:
                buf_v11[new_head, j, 0:5] = np.float32(0.0)
            buf_v11[new_head, j, 5] = cur_depth_dz[j] if (cur_depth_dz is not None and vis_j > 0.1) else np.float32(0.0)
            buf_v11[new_head, j, 6] = cur_depth_bimod[j] if (cur_depth_bimod is not None and vis_j > 0.1) else np.float32(0.0)

    new_len = min(buf_len + 1, seq_len)
    if new_len < 6:
        return False, new_head, new_len, st_cooldown, 0.0, 0.0, 0.0, 0.50

    need_st = any((float(cur_vis[j]) < 0.45) or bool(sanity_bad[j]) for j in _BODY_ST_IDXS)
    if need_st:
        st_cooldown = 4
    elif st_cooldown > 0:
        st_cooldown -= 1
        need_st = True
    if not need_st:
        return False, new_head, new_len, st_cooldown, 0.0, 0.0, 0.0, 0.50

    pelv_now = cur_pos[18]
    pelv_x, pelv_y, pelv_z = float(pelv_now[0]), float(pelv_now[1]), float(pelv_now[2])
    l_torso = float(np.clip(np.linalg.norm(cur_pos[17] - pelv_now), 0.32, 0.72))
    inv_l = 1.0 / l_torso

    order = (new_head + 1 + np.arange(seq_len, dtype=np.intp)) % seq_len
    pos_u = buf_pos[order]
    vis_u = buf_vis[order]
    conf_u = buf_conf[order]
    dt_u = buf_dt[order]

    st_feat.fill(0.0)
    p_norm = (pos_u - pelv_now[None, None, :]) * inv_l
    st_feat[0, :, :, 0:3] = p_norm
    vel_s = (p_norm[1:] - p_norm[:-1]) / dt_u[1:, None, None]
    np.clip(vel_s, -8.0, 8.0, out=vel_s)
    vel_s *= (vis_u[1:] > 0.1)[:, :, None]
    st_feat[0, 1:, :, 3:6] = vel_s
    st_feat[0, :, :, 6] = vis_u
    st_feat[0, :, :, 7] = conf_u
    st_feat[0, :, :, 11] = np.clip(dt_u * (1.0 / 0.033), 0.2, 3.0)[:, None]
    if in_dim >= 16:
        z_safe = np.maximum(pos_u[:, :, 2], 0.45)
        vis_m = (vis_u > 0.1).astype(np.float32)
        st_feat[0, :, :, 12] = np.clip(pos_u[:, :, 0] / z_safe, -1.2, 1.2) * vis_m
        st_feat[0, :, :, 13] = np.clip(pos_u[:, :, 1] / z_safe, -1.2, 1.2) * vis_m
        st_feat[0, :, :, 14] = 0.50
        st_feat[0, :, :, 15] = vis_u
    if in_dim >= 22:
        occ_u = buf_occ_sec[order]
        st_feat[0, :, :, 16] = np.clip(occ_u * (1.0 / 2.5), 0.0, 1.5)
        bl_norm = np.empty(NUM_JOINTS, dtype=np.float32)
        bl_norm[18] = float(l_torso * (1.0 / 0.49))
        for bi, (_, child, _) in enumerate(BONES):
            bl_norm[child] = float(bone_lengths[bi]) * inv_l
        np.clip(bl_norm, _BONE_NORM_MIN, _BONE_NORM_MAX, out=bl_norm)
        st_feat[0, :, :, 20] = bl_norm[None, :]
        if has_floor_y:
            floor_eff = floor_y_val
        elif float(cur_pos[15, 2]) > 0.25 or float(cur_pos[16, 2]) > 0.25:
            floor_eff = min(float(cur_pos[15, 1]), float(cur_pos[16, 1])) - 0.055
        else:
            floor_eff = pelv_y - 0.88
        st_feat[0, :, :, 21] = np.clip((pos_u[:, :, 1] - floor_eff) * inv_l, -0.5, 4.5)
    if in_dim >= 25:
        st_feat[0, :, :, 22:25] = buf_v_entry[order]
    if in_dim >= 32 and buf_v11 is not None and buf_v11.shape[0] == seq_len:
        v11_u = buf_v11[order]
        st_feat[0, :, :, 25:30] = v11_u[:, :, 0:5]
        vis_m32 = (vis_u > 0.1).astype(np.float32)[:, :, None]
        st_feat[0, :, :, 30:32] = v11_u[:, :, 5:7] * vis_m32

    return True, new_head, new_len, st_cooldown, pelv_x, pelv_y, pelv_z, l_torso


@_maybe_njit
def _mk_st_unpack_njit(
    p_out0: np.ndarray,
    c_out0: np.ndarray,
    pelv_x: float,
    pelv_y: float,
    pelv_z: float,
    l_torso: float,
    st_pos: np.ndarray,
    st_conf: np.ndarray,
) -> bool:
    """In-place finite-checked ST-OccNet output unpack (zero heap allocation)."""
    for j in range(NUM_JOINTS):
        for ax in range(3):
            pv = float(p_out0[j, ax])
            if math.isnan(pv) or math.isinf(pv):
                return False
    for j in range(NUM_JOINTS):
        st_pos[j, 0] = pelv_x + float(p_out0[j, 0]) * l_torso
        st_pos[j, 1] = pelv_y + float(p_out0[j, 1]) * l_torso
        st_pos[j, 2] = pelv_z + float(p_out0[j, 2]) * l_torso
        cv = float(c_out0[j])
        if math.isnan(cv) or math.isinf(cv) or cv < 0.0:
            st_conf[j] = 0.0
        elif cv > 1.0:
            st_conf[j] = 1.0
        else:
            st_conf[j] = cv
    return True


@_maybe_njit
def _mk_predict_rollout_njit(
    pos_in: np.ndarray,
    vel_in: np.ndarray,
    conf_in: np.ndarray,
    last_obs_ts: np.ndarray,
    ts: float,
    lead: float,
    exp_decay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused 120 Hz critically-damped rollout + occ_time + uncertainty (zero intermediate NumPy allocations)."""
    pos = np.empty((NUM_JOINTS, 3), dtype=np.float32)
    vel = np.empty((NUM_JOINTS, 3), dtype=np.float32)
    conf = np.empty(NUM_JOINTS, dtype=np.float32)
    occ_time = np.empty(NUM_JOINTS, dtype=np.float32)
    unc = np.empty(NUM_JOINTS, dtype=np.float32)
    lead_f = np.float32(lead)
    dec_f = np.float32(exp_decay)
    for j in range(NUM_JOINTS):
        pos[j, 0] = pos_in[j, 0] + vel_in[j, 0] * lead_f
        pos[j, 1] = pos_in[j, 1] + vel_in[j, 1] * lead_f
        pos[j, 2] = pos_in[j, 2] + vel_in[j, 2] * lead_f
        vel[j, 0] = vel_in[j, 0] * dec_f
        vel[j, 1] = vel_in[j, 1] * dec_f
        vel[j, 2] = vel_in[j, 2] * dec_f
        cj = float(conf_in[j])
        conf[j] = cj
        t_obs = float(last_obs_ts[j])
        if t_obs > -1e8:
            dt_o = ts - t_obs
            occ_time[j] = dt_o if dt_o > 0.0 else 0.0
        else:
            occ_time[j] = 9.9
        u = 0.015 + 0.08 * (1.0 - cj)
        unc[j] = 0.01 if u < 0.01 else (0.30 if u > 0.30 else u)
    return pos, vel, conf, occ_time, unc


@_maybe_njit
def _fuse_mask_conf_njit(
    kpts_xy: np.ndarray,
    rtm_conf: np.ndarray,
    pm: np.ndarray,
    om: np.ndarray,
    om_dil: np.ndarray,
    has_om_dil: bool,
    out_conf: np.ndarray,
    out_sem: np.ndarray,
) -> None:
    """Zero-allocation compiled 17-joint semantic person/occluder mask confidence fusion for batched multi-view pose."""
    h = pm.shape[0]
    w = pm.shape[1]
    for j in range(17):
        gx = int(round(float(kpts_xy[j, 0]) * 0.25))
        gy = int(round(float(kpts_xy[j, 1]) * 0.25))
        if gx < 0:
            gx = 0
        elif gx >= w:
            gx = w - 1
        if gy < 0:
            gy = 0
        elif gy >= h:
            gy = h - 1
        y0 = gy - 2 if gy >= 2 else 0
        y1 = gy + 3 if gy + 3 <= h else h
        x0 = gx - 2 if gx >= 2 else 0
        x1 = gx + 3 if gx + 3 <= w else w
        p_cnt = 0
        o_cnt = 0
        tot = (y1 - y0) * (x1 - x0)
        use_dil = has_om_dil and (j >= 13)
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
        inv_sz = (1.0 / float(tot)) if tot > 0 else 0.0
        pr = float(p_cnt) * inv_sz
        oc = float(o_cnt) * inv_sz
        rc = float(rtm_conf[j])
        if pr >= 0.35 or (pr >= 0.22 and oc < 0.22):
            sv = 0.75 + 0.30 * pr
            out_sem[j] = 1.0 if sv > 1.0 else sv
            fc = rc + (0.06 if rc > 0.30 else 0.0)
            out_conf[j] = 1.0 if fc > 1.0 else (0.0 if fc < 0.0 else fc)
        elif oc >= 0.20 and j >= 11:
            out_sem[j] = 0.08
            out_conf[j] = rc * 0.42
        elif oc >= 0.35 and (j == 7 or j == 8 or j == 9 or j == 10) and rc < 0.62:
            out_sem[j] = 0.20
            out_conf[j] = rc * 0.60
        elif pr < 0.08 and j >= 11:
            out_sem[j] = 0.15
            out_conf[j] = rc * 0.55
        else:
            out_sem[j] = 0.65
            out_conf[j] = rc


class MultikonnectRig:
    """Manages a heterogeneous set of `CameraNode`s with optional `RigCalibration` and soft sync."""

    def __init__(
        self,
        nodes: Sequence[CameraNode],
        calibration: RigCalibration | str | None = None,
        max_skew_s: float = 0.040,
        require_depth_anchor: bool = True,
    ) -> None:
        validate_multikonnect_rig_nodes(nodes, require_depth_anchor=bool(require_depth_anchor))
        self.nodes: dict[str, CameraNode] = {n.cam_id: n for n in nodes}
        if len(self.nodes) != len(nodes):
            raise ValueError("Duplicate cam_id detected in MultikonnectRig nodes")
        self.max_skew_s = float(max_skew_s)
        self.calibration: RigCalibration | None = None
        if calibration is not None:
            if isinstance(calibration, str):
                from pathlib import Path as _Path
                if _Path(calibration).exists():
                    self.apply_calibration(RigCalibration.load(calibration))
            else:
                self.apply_calibration(calibration)

    def apply_calibration(self, cal: RigCalibration) -> None:
        self.calibration = cal
        for cid, entry in cal.cameras.items():
            if cid in self.nodes:
                self.nodes[cid].intrinsics = entry.intrinsics
                self.nodes[cid].extrinsics = entry.extrinsics

    def start(self) -> None:
        started: list[CameraNode] = []
        try:
            for node in self.nodes.values():
                node.start()
                started.append(node)
        except Exception:
            for node in reversed(started):
                try:
                    node.stop()
                except Exception:
                    pass
            raise

    def stop(self) -> None:
        for node in self.nodes.values():
            try:
                node.stop()
            except Exception:
                pass

    def __enter__(self) -> "MultikonnectRig":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()

    def grab_sync(self, max_age_s: float | None = None) -> MultiViewFrame | None:
        """Collect latest observations from all nodes and discard those more than `max_skew_s` older than the newest.

        `max_age_s` admits later cameras than that. The tracker uses it, because it can compensate for the delay.
        """
        limit_s = self.max_skew_s if max_age_s is None else max(self.max_skew_s, float(max_age_s))
        raw_obs: dict[str, CameraObservation] = {}
        newest_ts = -1e18
        oldest_ts = 1e18
        for cid, node in self.nodes.items():
            obs = node.get_latest()
            if obs is not None:
                raw_obs[cid] = obs
                ts = obs.timestamp
                if ts > newest_ts:
                    newest_ts = ts
                if ts < oldest_ts:
                    oldest_ts = ts
        if not raw_obs:
            return None
        skew_s = newest_ts - oldest_ts
        if skew_s <= limit_s:
            return MultiViewFrame(
                timestamp=newest_ts,
                observations=raw_obs,
                max_skew_ms=float(skew_s * 1000.0),
            )
        fresh: dict[str, CameraObservation] = {}
        oldest_f = 1e18
        for cid, o in raw_obs.items():
            ts = o.timestamp
            if (newest_ts - ts) <= limit_s:
                fresh[cid] = o
                if ts < oldest_f:
                    oldest_f = ts
        if not fresh:
            fresh = raw_obs
            oldest_f = oldest_ts
        return MultiViewFrame(
            timestamp=newest_ts,
            observations=fresh,
            max_skew_ms=float((newest_ts - oldest_f) * 1000.0),
        )


def _coco17_to_kononect20(
    joints17: np.ndarray,
    conf17: np.ndarray,
    valid17: np.ndarray,
    out: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive 20-joint Kononect/Amethyst skeleton (`17=neck, 18=pelvis, 19=spine`) from COCO-17 world joints."""
    if out is None:
        j20 = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        c20 = np.zeros(NUM_JOINTS, dtype=np.float32)
        v20 = np.zeros(NUM_JOINTS, dtype=bool)
    else:
        j20, c20, v20 = out
        j20[17:] = 0.0
        c20[17:] = 0.0
        v20[17:] = False
    j20[:17] = joints17
    c20[:17] = conf17
    v20[:17] = valid17

    v5 = bool(v20[5])
    v6 = bool(v20[6])
    if v5 and v6:
        j20[17] = 0.5 * (j20[5] + j20[6])
        c20[17] = 0.5 * (c20[5] + c20[6])
        v20[17] = True
    elif v5 or v6:
        k = 5 if v5 else 6
        j20[17] = j20[k]
        c20[17] = c20[k] * 0.7
        v20[17] = True

    v11 = bool(v20[11])
    v12 = bool(v20[12])
    if v11 and v12:
        j20[18] = 0.5 * (j20[11] + j20[12])
        c20[18] = 0.5 * (c20[11] + c20[12])
        v20[18] = True
    elif v11 or v12:
        k = 11 if v11 else 12
        j20[18] = j20[k]
        c20[18] = c20[k] * 0.7
        v20[18] = True

    if v20[17] and v20[18]:
        j20[19] = 0.5 * (j20[17] + j20[18])
        c20[19] = 0.5 * (c20[17] + c20[18])
        v20[19] = True
    return j20, c20, v20


def _bones19_to_cloud17(bl19: np.ndarray) -> np.ndarray:
    """Map Kononect 19-bone vector (`occlusion_tracker_3d.BONES`) to `depth_cloud_fit` 17-slot bone array."""
    b17 = np.zeros(17, dtype=np.float32)
    b17[0] = float(bl19[0])                          # pelvis -> spine
    b17[1] = float(bl19[1])                          # spine -> neck
    b17[2] = float(bl19[2])                          # neck -> nose
    b17[3] = 0.5 * (float(bl19[9]) + float(bl19[10]))  # pelvis -> hip half-width
    b17[4] = 0.5 * (float(bl19[3]) + float(bl19[4]))   # neck -> shoulder half-width
    b17[5] = float(bl19[5])                          # L upper arm
    b17[6] = float(bl19[6])                          # R upper arm
    b17[7] = float(bl19[7])                          # L forearm
    b17[8] = float(bl19[8])                          # R forearm
    b17[9] = float(bl19[11])                         # L thigh
    b17[10] = float(bl19[12])                        # R thigh
    b17[11] = float(bl19[13])                        # L shin
    b17[12] = float(bl19[14])                        # R shin
    return b17


class MultikonnectTracker:
    """Real-time Heterogeneous Multi-Camera 3D Body Tracker (`RGB-D` + `Depth-Only` + `RGB-Only` / PS3 Eyes)."""

    def __init__(
        self,
        rig: MultikonnectRig,
        quality: str = "auto",
        gpu: str = "auto",
        device_id: int = 0,
        solver: MultikonnectSolver3D | None = None,
        pose_fn: Pose2DFn | None = None,
        auto_recalibrate: bool = True,
        calibration_save_path: str | None = None,
        detect_interval: int = 16,
        use_st_occnet: bool = True,
        async_seg: bool = True,
        sanity_checker: BiomechanicalSanityChecker | None = None,
        sync_coordinator: Any | None = None,
        max_views_per_step: int = 0,
        st_model_name: str | None = None,
        use_cloud_fusion: bool = True,
        use_splat_skeleton: bool = True,
        tracking_detail: str = "feet",
        allow_cpu_fallback: bool = True,
        depth_registration: DepthRegistration | bool = True,
    ) -> None:
        """`depth_registration=False`: the caller already lines up depth with color (see `DepthRegistration`)."""
        self.rig = rig
        self.solver = solver if solver is not None else MultikonnectSolver3D()
        self.sanity_checker = sanity_checker if sanity_checker is not None else BiomechanicalSanityChecker()
        self.sync_coordinator = sync_coordinator
        self.max_views_per_step = max(0, int(max_views_per_step))
        self.use_cloud_fusion = bool(use_cloud_fusion)
        self.use_splat_skeleton = bool(use_splat_skeleton) and (len(rig.nodes) >= 2)
        self.tracking_detail: str = normalize_tracking_detail(tracking_detail)
        self.allow_cpu_fallback = bool(allow_cpu_fallback) or (str(gpu or "auto").strip().lower() == "cpu")
        self._custom_pose_fn = pose_fn
        self.detect_interval = max(4, int(detect_interval))
        self.async_seg = bool(async_seg)
        self.gpu_profile: GpuProfile | None = None
        self.pose_engine: DirectMLPoseEngine | None = None
        self.recalibrator = AutoRecalibrator(
            rig=rig,
            save_path=calibration_save_path,
            enabled=auto_recalibrate,
        )
        if isinstance(depth_registration, DepthRegistration):
            self.depth_registration: DepthRegistration | None = depth_registration
        else:
            self.depth_registration = DepthRegistration() if depth_registration and auto_recalibrate else None
        # One probabilistic body model replaces per-joint triangulation, filtering, occlusion IK and pose repair.
        # Off = previous behavior.
        self.use_body_model: bool = True
        self.body = BodyFilter()
        self._calib_next: tuple[dict[str, CameraObservation], dict[str, np.ndarray]] | None = None
        self._floor_ready = False
        self._feet_at: np.ndarray | None = None
        self.see_in_the_dark: bool = True
        self.surface = BodySurface()
        self.room = StillRoom()
        self._recognized = 0.0                                            # how surely the person is recognized, last second
        self._still_share = 0.0
        self.surface_memory_s: float = 3.0                                # how long the surface may lead
        self._surface_led = False
        self._color_watch: dict[str, ColorWatch] = {}
        self._blind: set[str] = set()                                     # cameras without depth whose picture is useless
        self._drawn: set[str] = set()                                     # cameras whose picture is drawn from depth in this step
        self._drawing: dict[str, tuple[float, np.ndarray]] = {}
        self._draw_pool: ThreadPoolExecutor | None = None
        self._used_picture: dict[str, float] = {}
        self._looked_at: set[str] = set()
        self._view_sight: dict[str, tuple[np.ndarray, float]] = {}           # per camera: chance that it sees each joint, when
        self._seen_at = np.full(17, -1e9)
        self.use_person_masks: bool = False
        self.search_every_s: float = 0.025                 # one camera at a time, while nobody is tracked
        self.detect_every_s: float = 2.0                   # per camera, while the person is tracked
        self._next_detection: dict[str, float] = {}
        self._searched: dict[str, float] = {}              # when the whole picture of a camera was last searched
        self._searched_picture: dict[str, float] = {}      # and when that picture was taken
        self._last_search = -math.inf
        self._likely_person = 0.0                          # whether what is found on surfaces that never move is a person, 0..1
        # Virtual views of the splat add 1-3 mm of accuracy to the body model but triple the time per frame
        self.splat_views_in_body_model: bool = False
        self._misfit_since: float | None = None
        self._depth_warp_used: dict[str, tuple[float, ...]] = {}
        self.refiner = RigRefiner(
            rig, self.recalibrator.ref_cam_id, self._commit_refined, enabled=auto_recalibrate and pose_fn is None, own_floor=False
        )
        self.floor = FloorTracker(background=pose_fn is None, on_fit=self.refiner.add_floor)

        use_chrono = gpu in (
            "auto", "chrono_rocm", "chrono_cuda", "rocm", "hip", "amd", "igpu", "amd_igpu", "nvidia",
        )
        if pose_fn is None:
            try:
                cv2.setNumThreads(1)
            except Exception:
                pass
            self.gpu_profile = detect_gpu_profile(preferred_backend=gpu, device_id=device_id)
            use_chrono = self.gpu_profile.backend in ("chrono_rocm", "chrono_cuda") or use_chrono
            q = self.gpu_profile.recommended_quality if quality == "auto" else quality
            bb = "vitpose-plus-base" if q == "mocap" else "vitpose-plus-small"
            sm = "s" if q == "mocap" else "n"
            seg_use_gpu = (
                self.gpu_profile.secondary_igpu_id is not None
                or self.gpu_profile.backend in ("tensorrt", "cuda", "coreml")
                or (self.gpu_profile.backend == "chrono_cuda" and "CUDAExecutionProvider" in self.gpu_profile.available_ort_providers)
            )
            self.pose_engine = DirectMLPoseEngine(
                device_id=self.gpu_profile.device_id,
                detect_interval=self.detect_interval,
                backbone=bb,  # type: ignore[arg-type]
                seg_device_id=self.gpu_profile.secondary_igpu_id,
                use_chrono_gpu=use_chrono,
                seg_use_gpu=seg_use_gpu,
                seg_model=sm,
                gpu_sync_mode=self.gpu_profile.recommended_sync_mode,
                gpu_backend=gpu,
                allow_cpu_fallback=self.allow_cpu_fallback,
            )

        # Smart-gated KinectST-OccNet v7/v8/v10.x causal 48-frame spatio-temporal occlusion recovery (zero-shift ring!)
        if use_chrono and self.depth_registration is not None and not isinstance(depth_registration, DepthRegistration):
            self.depth_registration.device_id = self.gpu_profile.device_id if self.gpu_profile is not None else device_id
        st_dev = self.gpu_profile.device_id if self.gpu_profile is not None else device_id
        self._st_sess_info = (
            _get_st_occnet_session(device_id=st_dev, use_chrono_gpu=use_chrono, model_name=st_model_name)
            if (use_st_occnet and pose_fn is None)
            else None
        )
        self._st_seq_len = self._st_sess_info[2] if self._st_sess_info is not None else 48
        self._st_in_dim = self._st_sess_info[4] if (self._st_sess_info is not None and len(self._st_sess_info) >= 5) else 12
        self._buf_pos = np.zeros((self._st_seq_len, NUM_JOINTS, 3), dtype=np.float32)
        self._buf_vis = np.zeros((self._st_seq_len, NUM_JOINTS), dtype=np.float32)
        self._buf_conf = np.zeros((self._st_seq_len, NUM_JOINTS), dtype=np.float32)
        self._buf_dt = np.full(self._st_seq_len, 0.033, dtype=np.float32)
        self._buf_occ_sec = (
            np.zeros((self._st_seq_len, NUM_JOINTS), dtype=np.float32)
            if self._st_in_dim >= 22
            else _DUMMY_2D_F32
        )
        self._buf_v_entry = (
            np.zeros((self._st_seq_len, NUM_JOINTS, 3), dtype=np.float32)
            if self._st_in_dim >= 25
            else _DUMMY_3D_F32
        )
        self._v_entry_latched = (
            np.zeros((NUM_JOINTS, 3), dtype=np.float32)
            if self._st_in_dim >= 25
            else _DUMMY_2D_F32
        )
        self._buf_v11 = (
            np.zeros((self._st_seq_len, NUM_JOINTS, 7), dtype=np.float32)
            if self._st_in_dim >= 32
            else _DUMMY_3D_F32
        )
        self._cur_depth_dz = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._cur_depth_bimod = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._st_feat = np.zeros((1, self._st_seq_len, NUM_JOINTS, self._st_in_dim), dtype=np.float32)
        self._st_feed_dict: dict[str, np.ndarray] | None = None
        self._st_cur_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._st_cur_vis = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._st_state_is_vis = np.zeros(NUM_JOINTS, dtype=np.bool_)
        self._buf_head = self._st_seq_len - 1
        self._buf_len = 0
        self._st_pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._st_conf = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.last_contact_probs = np.zeros(3, dtype=np.float32)
        self._st_contact_valid: bool = False
        self._st_valid = False
        self._st_cooldown = 0

        # Persistent single background YOLO11-Seg worker w/ 2-slot ping-pong RGB+Depth staging (zero thread spawn, zero heap copy, zero ORT race!)
        self._async_seg_lock = threading.Lock()
        self._async_seg_cond = threading.Condition(self._async_seg_lock)
        self._async_seg_stop = False
        self._async_seg_busy_cid: str | None = None
        self._async_seg_busy_slot: int = -1
        self._async_seg_pending_cid: str | None = None
        self._async_seg_staging = [np.empty((480, 640, 3), dtype=np.uint8), np.empty((480, 640, 3), dtype=np.uint8)]
        self._async_seg_depth_staging: list[np.ndarray] | None = None
        self._async_seg_has_depth = [False, False]
        self._async_seg_dcol = [0, 0]
        self._async_seg_pending_slot: int = -1
        self._async_seg_ready: dict[str, tuple[np.ndarray | None, float, Any, Any, Any, Any]] = {}
        self._async_seg_thread: threading.Thread | None = None
        if self.async_seg and self.pose_engine is not None and self.pose_engine.det_sess is not None:
            self._async_seg_thread = threading.Thread(target=self._async_seg_worker_loop, name="MK-AsyncSegWorker", daemon=True)
            self._async_seg_thread.start()

        # Temporal 120 Hz state (regional optical-mocap OneEuroAniso + velocity + online bilateral bone lengths)
        self._filters: list[OneEuroAniso] = []
        for j in range(NUM_JOINTS):
            if j in (13, 14, 15, 16):
                self._filters.append(OneEuroAniso(xy_min=3.2, xy_beta=4.8, z_min=2.4, z_beta=2.4))
            elif j in (11, 12, 18):
                self._filters.append(OneEuroAniso(xy_min=3.6, xy_beta=4.8, z_min=2.8, z_beta=2.4))
            else:
                self._filters.append(OneEuroAniso(xy_min=4.5, xy_beta=5.5, z_min=3.4, z_beta=2.8))

        self._pos = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._vel = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._conf = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._states: list[JointState] = ["OCCLUDED"] * NUM_JOINTS
        self._last_obs_ts = np.full(NUM_JOINTS, -1e9, dtype=np.float64)
        self._bone_lengths = np.array([b[2] for b in BONES], dtype=np.float32)
        self._bone_samples = np.zeros(len(BONES), dtype=np.int32)
        self._last_meas_ts: float = -1e9
        self._active: bool = False
        self._floor_y: float | None = None
        self.last_solution: MultiViewJointSolution | None = None
        self.last_sanity_report: PoseSanityReport | None = None
        self.last_poses_2d: dict[str, np.ndarray] = {}
        self._cam_pose_states: dict[str, dict[str, Any]] = {}
        self._step_counter: int = 0
        self._cam_order: list[str] = list(rig.nodes.keys())
        self._cam_idx_map: dict[str, int] = {cid: idx for idx, cid in enumerate(self._cam_order)}
        self._cam_last_kpts_640: dict[str, np.ndarray] = {}
        self._rr_cursor: int = 0
        # Reusable scratch buffers for zero-GC batched mask fusion, step(), & 120 Hz predict() projection
        self._fuse_conf_buf = np.empty(17, dtype=np.float32)
        self._fuse_sem_buf = np.empty(17, dtype=np.float32)
        self._proj_26_buf = np.empty((NUM_JOINTS + 6, 3), dtype=np.float32)
        self._j20_sane_buf = np.empty((NUM_JOINTS, 3), dtype=np.float32)
        self._j20_buf = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._c20_buf = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._v20_buf = np.zeros(NUM_JOINTS, dtype=bool)
        self._sanity_bad_buf = np.zeros(NUM_JOINTS, dtype=bool)
        self._clean_v20_buf = np.zeros(NUM_JOINTS, dtype=bool)
        self._learned_bones_cache: dict[int, float] = {ch: float(self._bone_lengths[bi]) for ch, bi in _CHILD_TO_BONE_IDX.items()}
        self._dummy_mask_u8 = np.zeros((1, 1), dtype=np.bool_)
        # Multi-Kinect TDM clean-depth hold cache + combined world point-cloud capsule alignment state
        self._tdm_depth_hold = TdmCleanDepthHold(hold_ttl_s=3.0, peak_ratio=0.76)
        self._feet_3d: np.ndarray | None = None
        self._feet_conf: np.ndarray | None = None
        self._last_world_fg_pts: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self.last_cloud_fit_report: DepthCloudFitReport | None = None
        self.last_cloud_cam_counts: dict[str, int] = {}
        self._splat_skel: Any = None
        self.last_splat_diagnostics: Any = None
        # Weight of each virtual splat view next to the physical cameras. The virtual views share one splat, so
        # their errors are correlated and must not outvote real cameras.
        self.splat_view_weight: float = 0.15
        self._identity = LeftRightIdentityMonitor()
        # Cameras up to this much behind the newest one still contribute (slow or laggy webcams)
        self.max_late_s: float = 0.15
        self._cam_lag_s: dict[str, float] = {}
        # Visibility checks and IK for joints no camera sees. Depth-only math; off = previous behavior.
        self.use_occlusion_ik: bool = True
        self._hidden_limbs = HiddenLimbSolver()
        self._sight_obs: dict[str, CameraObservation] = {}     # physical cameras of this step, with depth to test sight lines
        self._sight_poses: dict[str, np.ndarray] = {}          # their 2D poses
        self.joint_seen = np.ones(NUM_JOINTS, dtype=bool)
        self._splat_fg_pts_step: np.ndarray | None = None
        if self.use_splat_skeleton and self._custom_pose_fn is None:
            try:
                from .splat_skeleton import SplatCanonicalSkeletonEngine
                dev_s = self.gpu_profile.device_id if self.gpu_profile is not None else device_id
                self._splat_skel = SplatCanonicalSkeletonEngine(device_id=dev_s)
            except Exception:
                self._splat_skel = None

    def reset_splat_background(self) -> None:
        """Reset the GPU persistent room-background Gaussian map used by Full-Splat 3D Skeleton tracking."""
        if self._splat_skel is not None:
            self._splat_skel.reset_background()

    @property
    def active_backend_display(self) -> str:
        base = self.gpu_profile.backend if self.gpu_profile is not None else "custom"
        if self.pose_engine is not None and getattr(self.pose_engine, "is_cpu_only", False):
            return "CPU ONLY (GPU FALLBACK)" if getattr(self.pose_engine, "cpu_fallback_active", False) else "CPU ONLY"
        if self.last_splat_diagnostics is not None and getattr(self.last_splat_diagnostics, "active", False):
            return f"MK-{base}+3DGS-Splat"
        return f"MK-{base}"

    def get_cpu_fallback_warnings(self) -> list[str]:
        warns: list[str] = []
        if self.pose_engine is not None and getattr(self.pose_engine, "cpu_fallback_active", False):
            warns.append(f"pose=CPU ONLY ({getattr(self.pose_engine, 'cpu_fallback_reason', '')})")
        return warns

    def _fuse_multiview_world_depth_cloud(
        self,
        observations: dict[str, CameraObservation],
        depth_clean_mask: dict[str, bool] | None,
        cam_w: dict[str, float],
        sol: MultiViewJointSolution,
        now: float,
    ) -> None:
        """Align the 26-joint skeleton directly against the merged multi-Kinect 3D foreground point cloud (<0.5 ms)."""
        # 1) Maintain copy-safe TDM full-ON clean-depth hold cache (rejects dark OFF & rolling-shutter wipes;
        #    copies into private double-buffered slots so live capture buffers NEVER overwrite held depth!)
        merged_obs: dict[str, CameraObservation] = {}
        merged_clean: dict[str, bool] = {}
        tdm_on = self.sync_coordinator is not None and getattr(self.sync_coordinator, "active_mode", "none") in (
            "fw_tdm", "wireless_optical", "laser_gate", "tdm"
        )
        ref_cid = next(iter(self.rig.nodes.keys()), next(iter(observations.keys()), ""))
        for cid, obs in observations.items():
            if obs.depth_m is None or obs.depth_m.size == 0:
                continue
            # Never inject uncalibrated / low-weight auxiliary camera depth into the 3D body cloud!
            if cid != ref_cid and float(cam_w.get(cid, 0.0)) < 0.40:
                continue
            d_clean, dcol_clean, _ = self._tdm_depth_hold.update_depth(
                cid, obs.depth_m, int(obs.dcol), now, tdm_active=tdm_on,
            )
            if d_clean is None:
                continue
            c_obs = CameraObservation(
                cam_id=obs.cam_id,
                modality=obs.modality,
                timestamp=obs.timestamp,
                intrinsics=obs.intrinsics,
                extrinsics=obs.extrinsics,
                rgb_bgr=obs.rgb_bgr,
                depth_m=d_clean,
                depth_intrinsics=obs.depth_intrinsics,
                dcol=dcol_clean,
                flip_depth_x=obs.flip_depth_x,
                fps=obs.fps,
                seq=obs.seq,
                exposure_s=obs.exposure_s,
                depth_is_kinect_ir=obs.depth_is_kinect_ir,
            )
            merged_obs[cid] = c_obs
            merged_clean[cid] = True

        if not merged_obs:
            self.last_cloud_fit_report = None
            self.last_cloud_cam_counts = {}
            return

        person_masks = {
            cid: st.get("_last_person_mask")
            for cid, st in self._cam_pose_states.items()
            if isinstance(st, dict)
        }
        if self._splat_fg_pts_step is not None and self._splat_fg_pts_step.shape[0] >= 64:
            fg_pts = self._splat_fg_pts_step
            cam_counts = {"splat_3dgs": int(fg_pts.shape[0])}
        else:
            fg_pts, cam_counts = sample_multiview_person_fg_cloud(
                merged_obs,
                self._pos,
                valid_mask=(self._conf > 0.15),
                depth_clean_mask=merged_clean,
                person_masks=person_masks,
                cam_weights=cam_w,
                max_pts=1024,
                body_pad_m=0.25,
                floor_y=self._floor_y,
                stride=6,
            )
        self._last_world_fg_pts = fg_pts
        self.last_cloud_cam_counts = cam_counts

        _, _, fwd_u = estimate_body_forward(self._pos, self._conf > 0.10)
        feet_6, feet_c = refine_feet_6dof_from_world_cloud(
            self._pos,
            self._conf,
            fg_pts,
            body_forward_xz=(float(fwd_u[0]), float(fwd_u[2])),
            floor_y=self._floor_y,
            prev_feet_6=self._feet_3d,
        )

        if fg_pts.shape[0] < 32:
            self._feet_3d = feet_6
            self._feet_conf = feet_c
            self.last_cloud_fit_report = None
            return

        # Assemble 26-joint skeleton + per-joint uncertainty sigma_xyz:
        #   - Multi-ray confident visible joints: tight 0.025m (preserve crisp optical triangulation!)
        #   - Single-ray / occluded / low-conf limbs & bare feet: wider 0.09-0.20m (pull strongly onto 360-deg cloud!)
        j26 = np.empty((26, 3), dtype=np.float32)
        j26[:NUM_JOINTS] = self._pos
        j26[NUM_JOINTS:26] = feet_6

        sig = np.full((26, 3), 0.06, dtype=np.float32)
        for j in range(NUM_JOINTS):
            nr = int(sol.n_rays_used[j]) if j < 17 else 2
            cf = float(self._conf[j])
            st_j = self._states[j]
            if st_j == "OCCLUDED" or cf < 0.35:
                s_val = 0.20
            elif nr >= 2 and cf >= 0.72:
                s_val = 0.025
            elif nr >= 2:
                s_val = 0.045
            else:
                s_val = 0.095
            sig[j, :] = s_val
        sig[20:26, :] = 0.16

        b17 = _bones19_to_cloud17(self._bone_lengths)
        j26_fit, rep = fit_skeleton_to_world_point_cloud(
            j26, sig, fg_pts, b17, n_iters=3, max_disp_m=0.09,
        )
        self.last_cloud_fit_report = rep

        # Non-destructive complex-pose cloud refinement:
        #   - Preserve crisp visible optical joints (`conf >= 0.45`) 100% untouched (prevents nearby chairs/floor
        #     from pulling kicks, crouches, or sprawls off the true limbs!).
        #   - Gently anchor truly OCCLUDED or low-confidence (`< 0.40`) joints onto the calibrated 3D body cloud,
        #     and always update expressive 6-DoF bare feet cleanly BEFORE final biomechanical repair!
        if rep.n_fg_points >= 32 and bool(np.all(np.isfinite(j26_fit))):
            n_active_depth_cams = sum(1 for c in cam_counts.values() if c >= 16)
            for j in range(NUM_JOINTS):
                st_j = self._states[j]
                cf_j = float(self._conf[j])
                if st_j == "OCCLUDED" or cf_j < 0.35:
                    w_bl = 0.42 if n_active_depth_cams >= 2 else 0.25
                elif cf_j < 0.45 and n_active_depth_cams >= 2:
                    w_bl = 0.18
                else:
                    w_bl = 0.0
                if w_bl > 0.0:
                    self._pos[j] = (1.0 - w_bl) * self._pos[j] + w_bl * j26_fit[j]
            self._feet_3d = j26_fit[20:26].copy()
            self._feet_conf = feet_c
        else:
            self._feet_3d = feet_6
            self._feet_conf = feet_c

    def _select_active_obs(self, observations: dict[str, CameraObservation]) -> list[CameraObservation]:
        """The pictures to look at in this step: all new ones, or the most telling `max_views_per_step` of them."""
        rgb_obs = [
            obs for obs in observations.values()
            if obs.modality != CameraModality.DEPTH and obs.rgb_bgr is not None
        ]
        by_value = self.use_body_model and self._active and self.body.active
        if by_value:
            # Steps can come faster than pictures. One picture is one piece of evidence, however often it is offered.
            # Its time may waver a little, because cameras estimate it with their current frame rate.
            rgb_obs = [o for o in rgb_obs if abs(o.timestamp - self._used_picture.get(o.cam_id, -1e9)) > 0.003]
        if 0 < self.max_views_per_step < len(rgb_obs) and by_value:
            # The first depth camera always takes part: it alone fixes how far away everything is
            main = next((o for o in rgb_obs if o.modality == CameraModality.RGBD), None)
            value = [math.inf if o is main else v for o, v in zip(rgb_obs, self._view_values(rgb_obs))]
            rgb_obs = [o for _, o in sorted(zip(value, rgb_obs), key=lambda p: -p[0])[: self.max_views_per_step]]
        if by_value:
            for o in rgb_obs:
                self._used_picture[o.cam_id] = o.timestamp
        if self.max_views_per_step <= 0 or len(rgb_obs) <= self.max_views_per_step:
            return rgb_obs
        # Always keep primary RGB-D (or first) camera + rotate remaining secondary views!
        primary = next((o for o in rgb_obs if o.modality == CameraModality.RGBD), rgb_obs[0])
        others = [o for o in rgb_obs if o.cam_id != primary.cam_id]
        k_sec = max(0, self.max_views_per_step - 1)
        if not others or k_sec == 0:
            return [primary]
        n_o = len(others)
        chosen = [primary]
        for i in range(min(k_sec, n_o)):
            chosen.append(others[(self._rr_cursor + i) % n_o])
        self._rr_cursor = (self._rr_cursor + k_sec) % n_o
        return chosen

    def _samples_half_pictures(self) -> bool:
        pe = self.pose_engine
        return self._custom_pose_fn is None and pe is not None and getattr(pe, "_chrono_vit", None) is not None and not pe.gpu_faulted and len(self.rig.nodes) <= 8

    def _whose_turn(self, selected: list[CameraObservation]) -> str | None:
        """The one lost camera whose whole picture may be searched in this step: the one that has waited longest, where waiting counts three
        times for a camera with depth. Only from its pictures can a body start alone."""
        lost = [o for o in selected if (st := self._cam_pose_states.get(o.cam_id)) is None or st["_last_bbox"] is None or int(st["_misses"]) >= 3]
        now = max((o.timestamp for o in selected), default=0.0)
        waited = lambda o: (now - self._searched.get(o.cam_id, -1e9)) * (3.0 if o.modality == CameraModality.RGBD else 1.0)
        return max(lost, key=waited).cam_id if lost else None

    def _seen_by_another(self, cam_id: str, selected: list[CameraObservation]) -> bool:
        """Is the body tracked, with another of these cameras on the person?"""
        if not (self.body.active if self.use_body_model else self._active):
            return False
        states = (self._cam_pose_states.get(o.cam_id) for o in selected if o.cam_id != cam_id)
        return any(s is not None and s["_last_bbox"] is not None and int(s["_misses"]) < 3 for s in states)

    def _search_beside(self, obs: CameraObservation, rgb: np.ndarray, rgb_in: np.ndarray, half: bool) -> None:
        """Look for the person in the whole picture on another thread. A later step takes the result."""
        if not self.async_seg:
            return
        dep = obs.depth_m if (obs.modality == CameraModality.RGBD and obs.depth_m is not None and obs.depth_is_kinect_ir and obs.flip_depth_x) else None
        pic = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_LINEAR) if half else rgb_in
        self._dispatch_async_seg(obs.cam_id, pic, depth_m=dep, dcol=obs.dcol if dep is not None else 0)

    def _worth_searching(self, cam_id: str, ts: float, now: float) -> bool:
        """Not the same picture twice, and while nobody is tracked, no more often than somebody can walk in."""
        if abs(ts - self._searched_picture.get(cam_id, -math.inf)) <= 0.003 or (not self._active and 0.0 <= now - self._last_search < self.search_every_s):
            return False
        self._searched_picture[cam_id], self._searched[cam_id], self._last_search = ts, now, now
        return True

    def _view_values(self, observations: list[CameraObservation]) -> list[float]:
        """How much each camera's picture would tell about the joints, in nats: unsure joints that it has been seeing well."""
        var = self.body.sigma() ** 2 + 0.02**2
        out = []
        for o in observations:
            seen, at = self._view_sight.get(o.cam_id, (np.ones(17), -1e9))
            age = o.timestamp - at
            hope = seen + (1.0 - seen) * (1.0 - math.exp(-max(age, 0.0) / 1.0))      # what it did not see a while ago it may see now
            out.append(float(np.sum(hope * np.log1p(var / 0.045**2))) * (1.0 + 2.0 * max(age, 0.0)))
        return out

    def _infer_2d_all_views(
        self,
        observations: dict[str, CameraObservation],
        cam_w: dict[str, float],
        meanwhile: Callable[[], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Run batched multi-view GPU ViTPose++ (`B = 1..8+` in ONE launch!) with per-view fallback."""
        selected = self._select_active_obs(observations)
        self._looked_at = {o.cam_id for o in selected}
        if not selected:
            return {}

        pe = self.pose_engine
        can_batch = (
            self._custom_pose_fn is None
            and pe is not None
            and pe.backbone in ("vitpose-plus-base", "vitpose-plus-small", "vitpose-plus-large", "vitpose-base", "vitpose-small")
        )
        if not can_batch:
            poses_2d: dict[str, np.ndarray] = {}
            for obs in selected:
                kpts = self._infer_2d_for_obs(obs, cam_weight=float(cam_w.get(obs.cam_id, 1.0)))
                if kpts is not None:
                    poses_2d[obs.cam_id] = kpts
            return poses_2d

        assert pe is not None
        poses_2d = {}
        turn, now = self._whose_turn(selected), max(o.timestamp for o in observations.values())
        batch_meta: list[tuple[CameraObservation, np.ndarray, np.ndarray, np.ndarray | None, Any, Any, Any, Any]] = []
        n_cams = max(len(self._cam_order), 1)

        for obs in selected:
            cid = obs.cam_id
            cam_weight = float(cam_w.get(cid, 1.0))
            pred_2d = None
            if self._active:
                uv_p, z_p = obs.extrinsics.project_world(self._pos[:17], obs.intrinsics)
                pred_2d = np.where((z_p[:, None] > 0.20), uv_p, np.nan).astype(np.float32)

            rgb = obs.rgb_bgr
            assert rgb is not None
            st = self._cam_pose_states.get(cid)
            if st is None:
                st = {
                    "_last_bbox": None,
                    "_last_yolo_bbox": None,
                    "_last_person_mask": None,
                    "_last_occ_mask": None,
                    "_last_occ_mask_dil": None,
                    "_last_all_furn_mask_dil": None,
                    "_last_person_score": 0.0,
                    "_frames_since_seg": 99,
                    "_misses": 0,
                    "_last_seg_kpts": None,
                    "_frame_idx": 0,
                    "_rgb_640_buf": None,
                }
                self._cam_pose_states[cid] = st

            h, w = rgb.shape[:2]
            half = st["_half"] = w == 320 and h == 240 and self._samples_half_pictures()
            if w != 640 or h != 480:
                buf640 = st.get("_rgb_640_buf")
                if buf640 is None:
                    buf640 = np.full((480, 640, 3), 114, dtype=np.uint8)       # what the network's sampler sees outside a picture
                    st["_rgb_640_buf"] = buf640
                if half:
                    buf640[:240, :320] = rgb            # the GPU samples the original; enlarging it first costs time and sharpness
                else:
                    cv2.resize(rgb, (640, 480), dst=buf640, interpolation=cv2.INTER_LINEAR)
                rgb_in = buf640
            else:
                rgb_in = rgb
            if pred_2d is not None:                     # by the size the calibration is for, which need not be that of the picture
                pred_2d *= (640.0 / float(obs.intrinsics.width), 480.0 / float(obs.intrinsics.height))

            # Ingest any finished async YOLO11-Seg result in O(1) (dilation already done on background thread!)
            with self._async_seg_lock:
                async_res = self._async_seg_ready.pop(cid, None)
            if async_res is not None:
                box_a, sc_a, pm_a, om_a, om_dil_a, afm_dil_a = async_res
                if box_a is not None:
                    st["_last_yolo_bbox"] = box_a.copy()
                    st["_last_bbox"] = (
                        box_a.copy() if st["_last_bbox"] is None
                        else (0.85 * box_a + 0.15 * st["_last_bbox"])
                    )
                    st["_last_person_mask"] = pm_a
                    st["_last_occ_mask"] = om_a
                    st["_last_occ_mask_dil"] = om_dil_a
                    st["_last_all_furn_mask_dil"] = afm_dil_a
                    st["_last_person_score"] = sc_a
                    st["_misses"] = 0
                    st["_frames_since_seg"] = 0

            if self.use_body_model and not self.use_person_masks:
                # Masks decided which joints to believe. The body model weighs that better, and an old mask misleads:
                # without them, tracking a recording was more accurate at a quarter of the detector's work.
                st["_last_person_mask"] = st["_last_occ_mask"] = st["_last_occ_mask_dil"] = st["_last_all_furn_mask_dil"] = None

            # 3D-guided + 2D-guided robust crop box (zero NumPy mask allocs!)
            prev_k640 = self._cam_last_kpts_640.get(cid)
            if prev_k640 is not None:
                fast_box, n_hi_prev = self._bbox_from_kpts_xyc(prev_k640, 0.35, 640, 480)
            else:
                fast_box, n_hi_prev = None, 0
            proj_box = self._bbox_from_2d_points(pred_2d, 640, 480) if (pred_2d is not None and cam_weight >= 0.50) else None
            if proj_box is not None:
                if fast_box is None or n_hi_prev < 6 or self._box_iou(fast_box, proj_box) < 0.20:
                    fast_box = proj_box
                else:
                    fast_box = np.array(
                        [
                            min(float(fast_box[0]), float(proj_box[0])),
                            min(float(fast_box[1]), float(proj_box[1])),
                            max(float(fast_box[2]), float(proj_box[2])),
                            max(float(fast_box[3]), float(proj_box[3])),
                        ],
                        dtype=np.float32,
                    )
            if fast_box is not None and st["_last_bbox"] is not None:
                st["_last_bbox"] = 0.72 * fast_box + 0.28 * st["_last_bbox"]

            # Cold-start or lost camera -> run single-view sync YOLO detector acquisition
            need_sync_det = (st["_last_bbox"] is None) or (int(st["_misses"]) >= 3)
            if need_sync_det and cid in self._drawn and proj_box is not None and self.body.active:
                st["_last_bbox"], st["_misses"], need_sync_det = proj_box, 0, False      # the body model knows better where to look
            elif need_sync_det and ((seen := self._seen_by_another(cid, selected)) or (proj_box is not None and self.async_seg and self.body.active)):
                # Something blocks the view, or the person is not in this picture. The body model and the other cameras tell which, so no
                # step has to wait for a search of all of it, which takes longer than everything else. In case they are wrong, one runs on
                # another thread. The camera stays lost until it recognizes joints again.
                self._cam_last_kpts_640.pop(cid, None)
                if (proj_box is None or not seen) and now - self._searched.get(cid, -math.inf) > (self.detect_every_s if seen else 0.1):
                    self._searched[cid] = now
                    self._search_beside(obs, rgb, rgb_in, half)
                if proj_box is None:
                    continue
                st["_last_bbox"], need_sync_det = proj_box, False
            if need_sync_det and cid != turn:
                continue
            if need_sync_det:
                if not self._worth_searching(cid, obs.timestamp, now):
                    continue
                kpts = self._infer_2d_for_obs(obs, cam_weight=cam_weight)
                if kpts is not None:
                    poses_2d[cid] = kpts
                continue

            # Staggered non-blocking async YOLO11-Seg refresh (0.0 ms main-loop stall, forwards RGB-D Kinect depth!)
            cam_idx = self._cam_idx_map.get(cid, 0)
            stagger_phase = (cam_idx * max(1, self.detect_interval // n_cams)) % self.detect_interval
            if self.use_body_model:
                # The body model keeps the picture section on the person by itself. The detector only confirms it now and then.
                due = self._next_detection.setdefault(cid, obs.timestamp + self.detect_every_s * (cam_idx + 1) / n_cams)
                refresh = obs.timestamp >= due or obs.timestamp < due - 2.0 * self.detect_every_s
                if refresh:
                    self._next_detection[cid] = obs.timestamp + self.detect_every_s
            else:
                refresh = (self._step_counter % self.detect_interval) == stagger_phase
            if refresh:
                self._search_beside(obs, rgb, rgb_in, half)

            st["_frame_idx"] = int(st["_frame_idx"]) + 1
            st["_frames_since_seg"] = int(st["_frames_since_seg"]) + 1
            batch_meta.append((
                obs, rgb_in, st["_last_bbox"], pred_2d,
                st["_last_person_mask"], st["_last_occ_mask"], st["_last_occ_mask_dil"], st["_last_yolo_bbox"],
            ))

        if not batch_meta:
            return poses_2d

        # BATCHED GPU LAUNCH FOR ALL READY VIEWS (1 launch for B<=8; auto-chunks by 8 for 9..32+ camera rigs!)
        if len(batch_meta) <= 8:
            batch_outs = pe.infer_vitpose_batch(
                rgbs_bgr=[m[1] for m in batch_meta],
                bboxes=[m[2] for m in batch_meta],
                predicted_kpts_list=[m[3] for m in batch_meta],
                person_masks=[m[4] for m in batch_meta],
                occ_masks_dil=[m[6] for m in batch_meta],
                meanwhile=meanwhile,
                half_size=[self._cam_pose_states[m[0].cam_id]["_half"] for m in batch_meta],
            )
        else:
            batch_outs = []
            for cs in range(0, len(batch_meta), 8):
                chunk = batch_meta[cs : cs + 8]
                batch_outs.extend(
                    pe.infer_vitpose_batch(
                        rgbs_bgr=[m[1] for m in chunk],
                        bboxes=[m[2] for m in chunk],
                        predicted_kpts_list=[m[3] for m in chunk],
                        person_masks=[m[4] for m in chunk],
                        occ_masks_dil=[m[6] for m in chunk],
                    )
                )

        fused_conf = self._fuse_conf_buf
        sem_vis = self._fuse_sem_buf
        dummy_m = self._dummy_mask_u8
        for meta, (kpts_xy, rtm_conf, _) in zip(batch_meta, batch_outs):
            obs, _, cur_bbox, _, pm, om, om_dil, ybox = meta
            cid = obs.cam_id
            st = self._cam_pose_states[cid]

            if pm is not None and om is not None:
                _fuse_mask_conf_njit(
                    kpts_xy,
                    rtm_conf,
                    pm,
                    om,
                    om_dil if om_dil is not None else dummy_m,
                    om_dil is not None,
                    fused_conf,
                    sem_vis,
                )
            else:
                fused_conf[:] = rtm_conf[:17]
                sem_vis.fill(0.85)

            # Update non-ratcheting anchor bbox cleanly (zero NumPy mask/slice allocs!)
            fc_l = fused_conf.tolist()
            sv_l = sem_vis.tolist()
            xy_l = kpts_xy[:17].tolist()
            n_good = 0
            max_fc = -1.0
            min_x = 1e9
            min_y = 1e9
            max_x = -1e9
            max_y = -1e9
            for j in range(17):
                fc_j = fc_l[j]
                if fc_j > max_fc:
                    max_fc = fc_j
                if fc_j > 0.58 and sv_l[j] >= 0.50:
                    n_good += 1
                    px = xy_l[j][0]
                    py = xy_l[j][1]
                    if px < min_x:
                        min_x = px
                    if px > max_x:
                        max_x = px
                    if py < min_y:
                        min_y = py
                    if py > max_y:
                        max_y = py
            if n_good >= 4:
                st["_misses"] = 0
                gx1 = max(0.0, min(639.0, min_x - 36.0))
                gy1 = max(0.0, min(479.0, min_y - 36.0))
                gx2 = max(gx1 + 32.0, min(640.0, max_x + 36.0))
                gy2 = max(gy1 + 32.0, min(480.0, max_y + 36.0))
                base_b = ybox if ybox is not None else cur_bbox
                st["_last_bbox"] = np.array(
                    [
                        min(float(base_b[0]), max(float(base_b[0]) - 64.0, gx1)),
                        min(float(base_b[1]), max(float(base_b[1]) - 64.0, gy1)),
                        max(float(base_b[2]), min(float(base_b[2]) + 64.0, gx2)),
                        max(float(base_b[3]), min(float(base_b[3]) + 64.0, gy2)),
                    ],
                    dtype=np.float32,
                )
            elif n_good < 2:
                st["_misses"] = int(st["_misses"]) + 1

            if max_fc < 0.20:
                self._cam_last_kpts_640.pop(cid, None)
                continue
            kpts = np.empty((17, 3), dtype=np.float32)
            kpts[:, :2] = kpts_xy[:17]
            kpts[:, 2] = fused_conf[:17]
            self._cam_last_kpts_640[cid] = kpts.copy()
            if obs.intrinsics.width != 640 or obs.intrinsics.height != 480:
                kpts[:, 0] *= float(obs.intrinsics.width) / 640.0
                kpts[:, 1] *= float(obs.intrinsics.height) / 480.0
            poses_2d[cid] = kpts

        return poses_2d

    def trigger_recalibrate(self, cam_id: str | None = None) -> None:
        """Manually trigger non-blocking background recalibration for one or all secondary cameras."""
        self.recalibrator.trigger_recalibrate(cam_id=cam_id)

    def get_camera_health(self) -> dict[str, CameraHealthStatus]:
        return self.recalibrator.get_statuses()

    @staticmethod
    def _bbox_from_2d_points(pts_xy: np.ndarray, w: int = 640, h: int = 480) -> np.ndarray | None:
        """Build a tight padded person crop [x1, y1, x2, y2] from finite 2D joint points (skips YOLO!)."""
        pts_l = pts_xy.tolist()
        lo_x = -40.0
        hi_x = float(w) + 40.0
        lo_y = -40.0
        hi_y = float(h) + 40.0
        x1 = 1e9
        y1 = 1e9
        x2 = -1e9
        y2 = -1e9
        cnt = 0
        for row in pts_l:
            x = row[0]
            y = row[1]
            if lo_x <= x <= hi_x and lo_y <= y <= hi_y:  # NaN comparisons are False!
                if x < x1:
                    x1 = x
                if x > x2:
                    x2 = x
                if y < y1:
                    y1 = y
                if y > y2:
                    y2 = y
                cnt += 1
        if cnt < 5:
            return None
        bw = x2 - x1
        if bw < 60.0:
            bw = 60.0
        bh = y2 - y1
        if bh < 80.0:
            bh = 80.0
        pad_x = 0.24 * bw + 18.0
        pad_y = 0.20 * bh + 18.0
        return np.array(
            [
                max(0.0, x1 - pad_x),
                max(0.0, y1 - pad_y),
                min(float(w - 1), x2 + pad_x),
                min(float(h - 1), y2 + pad_y),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _bbox_from_kpts_xyc(
        kpts_xyc: np.ndarray,
        min_conf: float = 0.35,
        w: int = 640,
        h: int = 480,
    ) -> tuple[np.ndarray | None, int]:
        """Single-pass tight padded person crop [x1, y1, x2, y2] from (N, 3) `(x, y, conf)` (zero NumPy mask allocs!)."""
        rows = kpts_xyc.tolist()
        lo_x = -40.0
        hi_x = float(w) + 40.0
        lo_y = -40.0
        hi_y = float(h) + 40.0
        x1 = 1e9
        y1 = 1e9
        x2 = -1e9
        y2 = -1e9
        n_hi = 0
        cnt = 0
        for row in rows:
            if row[2] >= min_conf:
                n_hi += 1
                x = row[0]
                y = row[1]
                if lo_x <= x <= hi_x and lo_y <= y <= hi_y:
                    if x < x1:
                        x1 = x
                    if x > x2:
                        x2 = x
                    if y < y1:
                        y1 = y
                    if y > y2:
                        y2 = y
                    cnt += 1
        if n_hi < 5 or cnt < 5:
            return None, n_hi
        bw = x2 - x1
        if bw < 60.0:
            bw = 60.0
        bh = y2 - y1
        if bh < 80.0:
            bh = 80.0
        pad_x = 0.24 * bw + 18.0
        pad_y = 0.20 * bh + 18.0
        return (
            np.array(
                [
                    max(0.0, x1 - pad_x),
                    max(0.0, y1 - pad_y),
                    min(float(w - 1), x2 + pad_x),
                    min(float(h - 1), y2 + pad_y),
                ],
                dtype=np.float32,
            ),
            n_hi,
        )

    @staticmethod
    def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
        ix1 = max(float(a[0]), float(b[0]))
        iy1 = max(float(a[1]), float(b[1]))
        ix2 = min(float(a[2]), float(b[2]))
        iy2 = min(float(a[3]), float(b[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        aa = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
        ab = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
        return inter / (aa + ab - inter + 1e-6)

    def _async_seg_worker_loop(self) -> None:
        """Persistent serialized background YOLO11-Seg worker (zero OS thread spawn, zero heap copy, zero ORT race, RGB-D depth assisted!)."""
        while True:
            with self._async_seg_cond:
                while not self._async_seg_stop and self._async_seg_pending_cid is None:
                    self._async_seg_cond.wait(timeout=0.10)
                if self._async_seg_stop:
                    return
                cam_id = self._async_seg_pending_cid
                slot = self._async_seg_pending_slot
                has_dep = self._async_seg_has_depth[slot] if slot >= 0 else False
                dcol_s = self._async_seg_dcol[slot] if slot >= 0 else 0
                dep_buf = (
                    self._async_seg_depth_staging[slot]
                    if (has_dep and slot >= 0 and self._async_seg_depth_staging is not None)
                    else None
                )
                self._async_seg_pending_cid = None
                self._async_seg_pending_slot = -1
                self._async_seg_busy_cid = cam_id
                self._async_seg_busy_slot = slot
            if cam_id is None or slot < 0:
                continue
            try:
                pe = self.pose_engine
                if pe is not None:
                    # Clear worker-thread stereo alignment cache because ping-pong depth slot is reused in-place!
                    if dep_buf is not None and _clear_dml_align_depth_cache is not None:
                        _clear_dml_align_depth_cache()
                    box_a, sc_a, pm_a, om_a, afm_a = pe._run_yolo_seg(
                        self._async_seg_staging[slot],
                        depth_m=dep_buf,
                        dcol=dcol_s,
                    )
                    om_dil_a = (
                        (cv2.dilate(om_a.astype(np.uint8), pe._morph3) > 0)
                        if (om_a is not None and np.any(om_a)) else om_a
                    )
                    afm_dil_a = (
                        (cv2.dilate(afm_a.astype(np.uint8), pe._morph3) > 0)
                        if (afm_a is not None and np.any(afm_a)) else afm_a
                    )
                    with self._async_seg_lock:
                        self._async_seg_ready[cam_id] = (box_a, sc_a, pm_a, om_a, om_dil_a, afm_dil_a)
            except Exception:
                pass
            finally:
                with self._async_seg_lock:
                    self._async_seg_busy_cid = None
                    self._async_seg_busy_slot = -1

    def _dispatch_async_seg(
        self,
        cam_id: str,
        rgb_in: np.ndarray,
        depth_m: np.ndarray | None = None,
        dcol: int = 0,
    ) -> None:
        """Enqueue YOLO11-Seg onto persistent worker using ping-pong RGB+Depth staging (zero alloc, zero thread spawn, zero tearing!)."""
        if self.pose_engine is None or self.pose_engine.det_sess is None or self._async_seg_thread is None:
            return
        with self._async_seg_cond:
            if self._async_seg_stop or self._async_seg_busy_cid == cam_id:
                return
            # Always write strictly to the idle slot opposite _async_seg_busy_slot (zero overwrite race across N cams!)
            slot = (1 - self._async_seg_busy_slot) if self._async_seg_busy_slot >= 0 else 0
            np.copyto(self._async_seg_staging[slot], rgb_in)
            if depth_m is not None:
                if self._async_seg_depth_staging is None:
                    self._async_seg_depth_staging = [
                        np.empty((480, 640), dtype=np.float32),
                        np.empty((480, 640), dtype=np.float32),
                    ]
                dst_d = self._async_seg_depth_staging[slot]
                if depth_m.shape == (480, 640):
                    np.copyto(dst_d, depth_m)
                else:
                    src_d = depth_m if depth_m.dtype == np.float32 else depth_m.astype(np.float32)
                    cv2.resize(src_d, (640, 480), dst=dst_d, interpolation=cv2.INTER_NEAREST)
                self._async_seg_has_depth[slot] = True
                self._async_seg_dcol[slot] = int(dcol)
            else:
                self._async_seg_has_depth[slot] = False
                self._async_seg_dcol[slot] = 0
            self._async_seg_pending_cid = cam_id
            self._async_seg_pending_slot = slot
            self._async_seg_cond.notify()

    def _swap_pose_engine_state(self, cam_id: str, save: bool = False) -> None:
        assert self.pose_engine is not None
        pe = self.pose_engine
        fields = (
            "_last_bbox",
            "_last_yolo_bbox",
            "_last_person_mask",
            "_last_occ_mask",
            "_last_occ_mask_dil",
            "_last_all_furn_mask_dil",
            "_last_person_score",
            "_frames_since_seg",
            "_misses",
            "_last_seg_kpts",
            "_frame_idx",
        )
        if save:
            self._cam_pose_states[cam_id] = {f: getattr(pe, f, None) for f in fields}
            return
        st = self._cam_pose_states.get(cam_id)
        if st is None:
            pe._last_bbox = None
            pe._last_yolo_bbox = None
            pe._last_person_mask = None
            pe._last_occ_mask = None
            pe._last_occ_mask_dil = None
            pe._last_all_furn_mask_dil = None
            pe._last_person_score = 0.0
            pe._frames_since_seg = 99
            pe._misses = 0
            pe._last_seg_kpts = None
            pe._frame_idx = 0
        else:
            for f, v in st.items():
                setattr(pe, f, v)

    def _infer_2d_for_obs(self, obs: CameraObservation, cam_weight: float = 1.0) -> np.ndarray | None:
        if obs.modality == CameraModality.DEPTH or obs.rgb_bgr is None:
            return None
        pred_2d = None
        if self._active:
            uv_p, z_p = obs.extrinsics.project_world(self._pos[:17], obs.intrinsics)
            pred_2d = np.where((z_p[:, None] > 0.20), uv_p, np.nan).astype(np.float32)

        if self._custom_pose_fn is not None:
            return self._custom_pose_fn(obs, pred_2d)

        assert self.pose_engine is not None
        rgb = obs.rgb_bgr
        h, w = rgb.shape[:2]
        if w != 640 or h != 480:
            st_c = self._cam_pose_states.get(obs.cam_id)
            buf640 = st_c.get("_rgb_640_buf") if st_c is not None else None
            if buf640 is None:
                buf640 = np.empty((480, 640, 3), dtype=np.uint8)
                if st_c is not None:
                    st_c["_rgb_640_buf"] = buf640
            cv2.resize(rgb, (640, 480), dst=buf640, interpolation=cv2.INTER_LINEAR)
            rgb_in = buf640
        else:
            rgb_in = rgb
        if pred_2d is not None:
            pred_2d *= (640.0 / float(obs.intrinsics.width), 480.0 / float(obs.intrinsics.height))

        self._swap_pose_engine_state(obs.cam_id, save=False)

        # Ingest any finished async YOLO11-Seg result in O(1) with ZERO GPU/CPU stall!
        with self._async_seg_lock:
            async_res = self._async_seg_ready.pop(obs.cam_id, None)
        if async_res is not None:
            box_a, sc_a, pm_a, om_a, om_dil_a, afm_dil_a = async_res
            if box_a is not None:
                self.pose_engine._last_yolo_bbox = box_a.copy()
                self.pose_engine._last_bbox = (
                    box_a.copy() if self.pose_engine._last_bbox is None
                    else (0.85 * box_a + 0.15 * self.pose_engine._last_bbox)
                )
                self.pose_engine._last_person_mask = pm_a
                self.pose_engine._last_occ_mask = om_a
                self.pose_engine._last_occ_mask_dil = om_dil_a
                self.pose_engine._last_all_furn_mask_dil = afm_dil_a
                self.pose_engine._last_person_score = sc_a
                self.pose_engine._misses = 0
                self.pose_engine._frames_since_seg = 0

        cam_idx = self._cam_idx_map.get(obs.cam_id, 0)
        n_cams = max(len(self._cam_order), 1)
        stagger_phase = (cam_idx * max(1, self.detect_interval // n_cams)) % self.detect_interval
        is_det_tick = (self._step_counter % self.detect_interval) == stagger_phase

        # 3D-guided + 2D-guided robust crop box (prevents PS3 Eye losing crouching/floor poses into corners!)
        prev_k640 = self._cam_last_kpts_640.get(obs.cam_id)
        if prev_k640 is not None:
            fast_box, n_hi_prev = self._bbox_from_kpts_xyc(prev_k640, 0.35, 640, 480)
        else:
            fast_box, n_hi_prev = None, 0

        proj_box = None
        if pred_2d is not None and cam_weight >= 0.50:
            proj_box = self._bbox_from_2d_points(pred_2d, 640, 480)

        # If camera is calibrated and previous 2D crop drifted far from 3D projection (e.g. floor crouch!),
        # rescue the crop using the 3D reprojected skeleton box!
        if proj_box is not None:
            if fast_box is None or n_hi_prev < 6 or self._box_iou(fast_box, proj_box) < 0.20:
                fast_box = proj_box
            else:
                # Union gently so limbs extending beyond previous frame stay cleanly inside crop
                fast_box = np.array(
                    [
                        min(float(fast_box[0]), float(proj_box[0])),
                        min(float(fast_box[1]), float(proj_box[1])),
                        max(float(fast_box[2]), float(proj_box[2])),
                        max(float(fast_box[3]), float(proj_box[3])),
                    ],
                    dtype=np.float32,
                )

        if fast_box is not None and self.pose_engine._last_bbox is not None:
            self.pose_engine._last_bbox = 0.72 * fast_box + 0.28 * self.pose_engine._last_bbox

        # Non-blocking async YOLO11-Seg refresh when already tracking (0.0 ms stall on main loop, forwards RGB-D Kinect depth!)
        need_sync_det = (self.pose_engine._last_bbox is None) or (self.pose_engine._misses >= 3)
        dep_kinect = (
            obs.depth_m
            if (obs.modality == CameraModality.RGBD and obs.depth_m is not None and obs.depth_is_kinect_ir and obs.flip_depth_x)
            else None
        )
        if is_det_tick and (not need_sync_det) and self.async_seg:
            self._dispatch_async_seg(obs.cam_id, rgb_in, depth_m=dep_kinect, dcol=obs.dcol if dep_kinect is not None else 0)
            skip_det = True
        else:
            skip_det = (not is_det_tick) and (not need_sync_det)

        try:
            pose = self.pose_engine.infer(
                rgb_in,
                predicted_kpts_2d=pred_2d,
                depth_m=dep_kinect,
                dcol=obs.dcol,
                torso_z=float(np.clip(self._pos[18, 2], 0.5, 4.5)) if self._active else 1.8,
                force_detect=need_sync_det,
                skip_detect=skip_det,
            )
        finally:
            self._swap_pose_engine_state(obs.cam_id, save=True)

        if pose is None or pose.kpts_xy is None or float(np.max(pose.kpts_conf)) < 0.20:
            self._cam_last_kpts_640.pop(obs.cam_id, None)
            return None
        kpts = np.zeros((17, 3), dtype=np.float32)
        kpts[:, :2] = pose.kpts_xy[:17]
        kpts[:, 2] = pose.kpts_conf[:17]
        self._cam_last_kpts_640[obs.cam_id] = kpts.copy()
        if obs.intrinsics.width != 640 or obs.intrinsics.height != 480:
            kpts[:, 0] *= float(obs.intrinsics.width) / 640.0
            kpts[:, 1] *= float(obs.intrinsics.height) / 480.0
        return kpts

    def _run_st_occnet(
        self,
        j20_obs: np.ndarray,
        c20: np.ndarray,
        v20: np.ndarray,
        dt: float,
        sanity_bad: np.ndarray,
        observations: dict[str, CameraObservation] | None = None,
        poses_2d: dict[str, np.ndarray] | None = None,
        cur_depth_dz: np.ndarray | None = None,
        cur_depth_bimod: np.ndarray | None = None,
    ) -> None:
        """Zero-shift circular ring update + smart-gated 12/16/22/25/32-ch KinectST-OccNet v7/v8/v10/v11 inference."""
        if self._st_sess_info is None or not (v20[17] and v20[18]):
            self._st_valid = False
            self._st_contact_valid = False
            self.last_contact_probs.fill(0.0)
            return

        seq_len = self._st_seq_len
        in_dim = self._st_in_dim
        if in_dim >= 22 and self._buf_occ_sec.shape[0] != seq_len:
            self._buf_occ_sec = np.zeros((seq_len, NUM_JOINTS), dtype=np.float32)
        if in_dim >= 25 and self._buf_v_entry.shape[0] != seq_len:
            self._buf_v_entry = np.zeros((seq_len, NUM_JOINTS, 3), dtype=np.float32)
            self._v_entry_latched = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        if in_dim >= 32 and (self._buf_v11.ndim != 3 or self._buf_v11.shape[0] != seq_len or self._buf_v11.shape[2] != 7):
            self._buf_v11 = np.zeros((seq_len, NUM_JOINTS, 7), dtype=np.float32)
        if self._st_feat.shape != (1, seq_len, NUM_JOINTS, in_dim):
            self._st_feat = np.zeros((1, seq_len, NUM_JOINTS, in_dim), dtype=np.float32)
            self._st_feed_dict = None

        ddz_arr = self._cur_depth_dz
        dbm_arr = self._cur_depth_bimod
        if in_dim >= 32:
            if cur_depth_dz is not None and cur_depth_bimod is not None:
                ddz_arr = np.asarray(cur_depth_dz, dtype=np.float32)
                dbm_arr = np.asarray(cur_depth_bimod, dtype=np.float32)
            else:
                ddz_arr.fill(0.0)
                dbm_arr.fill(0.0)
                if observations:
                    dep_obs = next(
                        (o for o in observations.values() if o.modality == CameraModality.RGBD and o.depth_m is not None),
                        None,
                    )
                    if dep_obs is None:
                        dep_obs = next((o for o in observations.values() if o.depth_m is not None), None)
                    if dep_obs is not None and dep_obs.depth_m is not None:
                        k2d = poses_2d.get(dep_obs.cam_id) if poses_2d else None
                        if _USE_NUMBA_ST_RING:
                            _mk_sample_v11_depth_cues_njit(
                                dep_obs.depth_m,
                                j20_obs,
                                v20,
                                sanity_bad,
                                k2d if k2d is not None else _DUMMY_2D_F32,
                                k2d is not None,
                                dep_obs.extrinsics.R_world_to_cam,
                                dep_obs.extrinsics.t_world_to_cam,
                                float(dep_obs.intrinsics.fx),
                                float(dep_obs.intrinsics.fy),
                                float(dep_obs.intrinsics.cx),
                                float(dep_obs.intrinsics.cy),
                                int(dep_obs.dcol),
                                bool(dep_obs.flip_depth_x),
                                bool(dep_obs.depth_is_kinect_ir),
                                ddz_arr,
                                dbm_arr,
                            )
                        else:
                            _mk_sample_v11_depth_cues_numpy(
                                dep_obs.depth_m,
                                j20_obs,
                                v20,
                                sanity_bad,
                                k2d,
                                dep_obs.extrinsics.R_world_to_cam,
                                dep_obs.extrinsics.t_world_to_cam,
                                float(dep_obs.intrinsics.fx),
                                float(dep_obs.intrinsics.fy),
                                float(dep_obs.intrinsics.cx),
                                float(dep_obs.intrinsics.cy),
                                int(dep_obs.dcol),
                                bool(dep_obs.flip_depth_x),
                                bool(dep_obs.depth_is_kinect_ir),
                                ddz_arr,
                                dbm_arr,
                            )

        vis_flags = self._st_state_is_vis
        states = self._states
        for j in range(NUM_JOINTS):
            vis_flags[j] = states[j] == "VISIBLE"

        dt_c = 0.012 if dt < 0.012 else (0.10 if dt > 0.10 else float(dt))
        has_floor = self._floor_y is not None
        floor_v = float(self._floor_y) if has_floor else 0.0

        if _USE_NUMBA_ST_RING:
            should_run, new_head, new_len, new_cd, pelv_x, pelv_y, pelv_z, l_torso = _mk_st_ring_push_and_pack_njit(
                j20_obs,
                c20,
                v20,
                sanity_bad,
                vis_flags,
                self._pos,
                dt_c,
                self._bone_lengths,
                has_floor,
                floor_v,
                _PARENT_ARR,
                _REST_OFF_ARR,
                _HAS_REST_ARR,
                _BODY_ST_ARR,
                _BONE_IDX_BY_JOINT,
                _BONE_NORM_MIN,
                _BONE_NORM_MAX,
                self._buf_pos,
                self._buf_vis,
                self._buf_conf,
                self._buf_dt,
                self._buf_occ_sec,
                self._buf_v_entry,
                self._v_entry_latched,
                ddz_arr,
                dbm_arr,
                self._buf_v11,
                self._st_cur_pos,
                self._st_cur_vis,
                self._st_feat,
                self._buf_head,
                self._buf_len,
                seq_len,
                in_dim,
                self._st_cooldown,
            )
        else:
            should_run, new_head, new_len, new_cd, pelv_x, pelv_y, pelv_z, l_torso = _mk_st_ring_push_and_pack_numpy(
                j20_obs,
                c20,
                v20,
                sanity_bad,
                vis_flags,
                self._pos,
                dt_c,
                self._bone_lengths,
                has_floor,
                floor_v,
                self._buf_pos,
                self._buf_vis,
                self._buf_conf,
                self._buf_dt,
                self._buf_occ_sec,
                self._buf_v_entry,
                self._v_entry_latched,
                self._st_cur_pos,
                self._st_cur_vis,
                self._st_feat,
                self._buf_head,
                self._buf_len,
                seq_len,
                in_dim,
                self._st_cooldown,
                cur_depth_dz=ddz_arr,
                cur_depth_bimod=dbm_arr,
                buf_v11=self._buf_v11,
            )

        self._buf_head = new_head
        self._buf_len = new_len
        self._st_cooldown = new_cd
        if not should_run:
            self._st_valid = False
            self._st_contact_valid = False
            self.last_contact_probs.fill(0.0)
            return

        feat = self._st_feat
        sess, in_name, _, n_outs = self._st_sess_info[:4]
        try:
            if in_name in ("__chrono_hip__", "__chrono_cuda__"):
                outs = sess.infer(feat)  # type: ignore[attr-defined]
            else:
                feed = self._st_feed_dict
                if feed is None or in_name not in feed or feed[in_name] is not feat:
                    feed = {in_name: feat}
                    self._st_feed_dict = feed
                outs = sess.run(None, feed)  # type: ignore[attr-defined]
            p_out0 = np.asarray(outs[0][0], dtype=np.float32)
            c_out0 = np.asarray(outs[3][0] if n_outs >= 4 else outs[2][0], dtype=np.float32).reshape(-1)
            if _mk_st_unpack_njit(p_out0, c_out0, pelv_x, pelv_y, pelv_z, l_torso, self._st_pos, self._st_conf):
                self._st_valid = True
                if len(outs) >= 5 and outs[4] is not None:
                    c5 = np.asarray(outs[4], dtype=np.float32).reshape(-1)
                    if c5.size >= 3 and bool(np.all(np.isfinite(c5[:3]))):
                        self.last_contact_probs[0] = float(_clamp_f(float(c5[0]), 0.0, 1.0))
                        self.last_contact_probs[1] = float(_clamp_f(float(c5[1]), 0.0, 1.0))
                        self.last_contact_probs[2] = float(_clamp_f(float(c5[2]), 0.0, 1.0))
                        self._st_contact_valid = True
                    else:
                        self.last_contact_probs.fill(0.0)
                        self._st_contact_valid = False
                else:
                    self.last_contact_probs.fill(0.0)
                    self._st_contact_valid = False
                return
        except Exception:
            self._st_sess_info = None
        self._st_valid = False
        self._st_contact_valid = False
        self.last_contact_probs.fill(0.0)

    def _update_bone_lengths(self, j20: np.ndarray, c20: np.ndarray, v20: np.ndarray) -> None:
        j_l = j20.tolist()
        c_l = c20.tolist()
        v_l = v20.tolist()
        bl = self._bone_lengths
        bs = self._bone_samples
        for bi, (p_idx, c_idx, default_len) in enumerate(BONES):
            if v_l[p_idx] and v_l[c_idx] and c_l[p_idx] >= 0.72 and c_l[c_idx] >= 0.72:
                pp = j_l[p_idx]
                cc = j_l[c_idx]
                dx = cc[0] - pp[0]
                dy = cc[1] - pp[1]
                dz = cc[2] - pp[2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if 0.55 * default_len <= d <= 1.55 * default_len:
                    n = int(bs[bi])
                    alpha = 0.22 if n < 15 else 0.025
                    bl[bi] = (1.0 - alpha) * float(bl[bi]) + alpha * d
                    bs[bi] = n + 1 if n < 10000 else 10000
        for a, b in BILATERAL_BONE_PAIRS:
            if bs[a] > 3 and bs[b] > 3:
                avg = 0.5 * (float(bl[a]) + float(bl[b]))
                bl[a] = avg
                bl[b] = avg
        cache = self._learned_bones_cache
        for ch, bi in _CHILD_TO_BONE_IDX.items():
            cache[ch] = float(bl[bi])

    def _learned_bone_dict(self) -> dict[int, float]:
        return self._learned_bones_cache

    def step(self, mv_frame: MultiViewFrame | None = None) -> Skeleton3DFrame:
        """Process one synchronized `MultiViewFrame` (or grab one from `self.rig`) and return `Skeleton3DFrame`."""
        frame = mv_frame if mv_frame is not None else self.rig.grab_sync(self.max_late_s)
        now = time.perf_counter() if frame is None else frame.timestamp
        if frame is None or not frame.observations:
            return self.predict(now)

        self._step_counter += 1
        self._feet_at, self._floor_ready = None, False
        # Depth clean-up, then the pose network, run on the GPU while this thread does the work that needs neither:
        # calibration (from the previous pictures), the floor, and the feet in the point cloud
        overlap = self.use_body_model and not self.splat_views_in_body_model and self._active
        picks_up: list[str] = []
        frame = self._register_depth(frame, picks_up if overlap else None)
        cam_w = self.recalibrator.get_camera_weights()
        if self.use_body_model and self.see_in_the_dark and self._custom_pose_fn is None:
            frame = self._replace_useless_color(frame, picks_up)
        frame, cam_w = self._apply_camera_lag(frame, cam_w)
        self._splat_fg_pts_step = None

        # Respect safe OP 0x1F multi-Kinect laser-gating settling windows (if sync coordinator is active!)
        depth_clean_mask: dict[str, bool] | None = None
        if self.sync_coordinator is not None and hasattr(self.sync_coordinator, "is_depth_clean"):
            depth_clean_mask = {
                cid: bool(self.sync_coordinator.is_depth_clean(cid, obs.timestamp))
                for cid, obs in frame.observations.items()
            }

        # FULL-SPLAT CANONICAL 3D SKELETON MODE:
        # When >= 2 calibrated cameras are active (e.g. aligned dual Kinects + PS3 Eyes/Webcams), run pose
        # tracking directly on the unified persistent-background-subtracted 3D Human Gaussian Splat (3 clean
        # unoccluded canonical virtual RGB-D views @ exact 0.000 px depth parity) to eliminate 4-feed ambiguity
        # and jitter! Falls back seamlessly to physical multi-view tracking while cameras are calibrating.
        sol: MultiViewJointSolution | None = None
        poses_2d: dict[str, np.ndarray] = {}
        n_cal_cams = sum(1 for cid in frame.observations if float(cam_w.get(cid, 1.0)) >= 0.45)
        n_cal_depth = sum(
            1 for cid, o in frame.observations.items()
            if float(cam_w.get(cid, 1.0)) >= 0.45 and o.depth_m is not None and o.depth_m.size > 0
        )
        if self.use_splat_skeleton and self._splat_skel is not None and (not self.use_body_model or self.splat_views_in_body_model) and n_cal_cams >= 2 and n_cal_depth >= 1:
            # Build clean TDM-held depth observations for the GPU splat builder so no OFF frames enter the splat
            splat_obs: dict[str, CameraObservation] = {}
            tdm_on = self.sync_coordinator is not None and getattr(self.sync_coordinator, "active_mode", "none") in (
                "fw_tdm", "wireless_optical", "laser_gate", "tdm"
            )
            for cid, obs in frame.observations.items():
                if obs.depth_m is not None and obs.depth_m.size > 0:
                    d_c, dcol_c, _ = self._tdm_depth_hold.update_depth(cid, obs.depth_m, int(obs.dcol), now, tdm_active=tdm_on)
                    if d_c is not None:
                        splat_obs[cid] = CameraObservation(
                            cam_id=obs.cam_id, modality=obs.modality, timestamp=obs.timestamp,
                            intrinsics=obs.intrinsics, extrinsics=obs.extrinsics,
                            rgb_bgr=obs.rgb_bgr, depth_m=d_c, depth_intrinsics=obs.depth_intrinsics,
                            dcol=dcol_c, flip_depth_x=obs.flip_depth_x, fps=obs.fps, seq=obs.seq,
                            exposure_s=obs.exposure_s, depth_is_kinect_ir=obs.depth_is_kinect_ir,
                        )
                        continue
                splat_obs[cid] = obs

            # Every calibrated physical camera is solved together with the virtual views
            phys_obs = {cid: o for cid, o in frame.observations.items() if float(cam_w.get(cid, 1.0)) >= 0.45}
            phys_poses = self._infer_2d_all_views(phys_obs, cam_w)
            self._watch_calibration(phys_obs, phys_poses)

            def _fuse_all(v_obs: dict[str, CameraObservation], v_poses_in: dict[str, np.ndarray]) -> MultiViewJointSolution:
                all_obs = {**phys_obs, **v_obs}
                all_poses = {**phys_poses, **v_poses_in}
                w_all = {**cam_w, **{cid: self.splat_view_weight for cid in v_obs}}
                clean = {cid: (depth_clean_mask is None or depth_clean_mask.get(cid, True)) for cid in phys_obs}
                clean.update({cid: True for cid in v_obs})
                return self._fuse_views(all_obs, all_poses, w_all, clean, now, virtual=v_obs)

            sol_sp, v_poses, fg_pts_sp, sp_diag = self._splat_skel.solve_from_observations(
                splat_obs,
                cam_w,
                solver=self.solver,
                pose_engine=self.pose_engine,
                custom_pose_fn=self._custom_pose_fn,
                prior_joints_20=self._pos if self._active else None,
                prior_conf_20=self._conf if self._active else None,
                bone_lengths=self._learned_bone_dict() if self._active else None,
                floor_y=self._floor_y,
                timestamp=now,
                stride=3,
                fuse_fn=_fuse_all,
            )
            self.last_splat_diagnostics = sp_diag
            if sol_sp is not None:
                sol = sol_sp
                poses_2d = {**phys_poses, **v_poses}
                self.last_poses_2d = poses_2d
                if fg_pts_sp.shape[0] >= 64:
                    self._splat_fg_pts_step = fg_pts_sp
                # If any uncalibrated auxiliary camera (e.g. newly plugged PS3 Eye) still needs AutoRecalibrator
                # samples, periodically run lightweight 2D detection on ONLY that uncalibrated aux view so it
                # finishes calibrating in the background and automatically joins the unified 3D Gaussian Splat!
                uncal_obs = {
                    cid: obs for cid, obs in frame.observations.items()
                    if float(cam_w.get(cid, 1.0)) < 0.45 and obs.rgb_bgr is not None
                }
                if uncal_obs and (self._step_counter % 4 == 0) and self._active:
                    ref_obs_0 = next(
                        (o for cid, o in frame.observations.items() if float(cam_w.get(cid, 1.0)) >= 0.45 and o.depth_m is not None),
                        None,
                    )
                    if ref_obs_0 is not None:
                        uv_ref, z_ref = ref_obs_0.extrinsics.project_world(self._pos[:17], ref_obs_0.intrinsics)
                        k_ref = np.zeros((17, 3), dtype=np.float32)
                        k_ref[:, :2] = uv_ref
                        k_ref[:, 2] = np.where(z_ref > 0.25, self._conf[:17], 0.0)
                        rec_poses = {ref_obs_0.cam_id: k_ref}
                        rec_obs = {ref_obs_0.cam_id: ref_obs_0}
                        for ucid, uobs in uncal_obs.items():
                            uk = self._infer_2d_for_obs(uobs, cam_weight=0.0)
                            if uk is not None:
                                rec_poses[ucid] = uk
                                rec_obs[ucid] = uobs
                        if len(rec_poses) >= 2:
                            self.recalibrator.observe(rec_obs, rec_poses)
                            cam_w = self.recalibrator.get_camera_weights()

        if sol is None:
            if overlap:
                done: list[BaseException | None] = []

                def meanwhile() -> None:
                    try:
                        self._work_beside_gpu(frame, picks_up, depth_clean_mask, cam_w, now)
                        done.append(None)
                    except BaseException as exc:                  # not the GPU's fault: raised below, outside the pose engine
                        done.append(exc)

                poses_2d = self._infer_2d_all_views(frame.observations, cam_w, meanwhile)
                if not done:
                    meanwhile()
                if done[0] is not None:
                    raise done[0]
                self._calib_next = (frame.observations, poses_2d)
            else:
                poses_2d = self._infer_2d_all_views(frame.observations, cam_w)
                # Non-blocking background camera-bump watchdog & hybrid Essential+Metric self-recalibrator
                self._watch_calibration(frame.observations, poses_2d)
                cam_w = self.recalibrator.get_camera_weights()
            # Cameras without a new picture keep their joints on display
            self.last_poses_2d = {**{c: k for c, k in self.last_poses_2d.items() if c in frame.observations and c not in self._looked_at}, **poses_2d}

            sol = self._fuse_views(frame.observations, poses_2d, cam_w, depth_clean_mask, now)
        self.last_solution = sol
        if self.use_body_model:
            self._adopt_body(sol, frame, depth_clean_mask, cam_w, now)
            return self.predict(now, observations=frame.observations)

        j20, c20, v20 = _coco17_to_kononect20(
            sol.joints_world,
            sol.confidence,
            sol.valid_mask,
            out=(self._j20_buf, self._c20_buf, self._v20_buf),
        )
        n_valid = int(np.count_nonzero(v20[:17]))
        if n_valid >= 4:
            if self._last_meas_ts > -1e8:
                dt = now - self._last_meas_ts
                dt = 0.002 if dt < 0.002 else (0.25 if dt > 0.25 else float(dt))
            else:
                dt = 0.033

            # 1) Biomechanical Human Pose Sanity Check BEFORE filtering (@njit <0.02 ms!)
            pre_rep = self.sanity_checker.check_pose(
                j20,
                conf_20=c20,
                valid_20=v20,
                prev_joints_20=self._pos if self._active else None,
                dt=dt,
                learned_bones=self._bone_lengths,
                floor_y=self._floor_y,
                build_messages=False,
            )
            sanity_bad = np.logical_not(pre_rep.joint_ok, out=self._sanity_bad_buf)

            # 2) Smart-gated KinectST-OccNet v7/v8/v10/v11 for occluded / sanity-flagged joints
            self._run_st_occnet(j20, c20, v20, dt, sanity_bad, observations=frame.observations, poses_2d=poses_2d)

            # Update per-person bone lengths ONLY from biomechanically sane, high-confidence observations!
            clean_v20 = np.logical_and(v20, pre_rep.joint_ok, out=self._clean_v20_buf)
            self._update_bone_lengths(j20, c20, clean_v20)

            # 3) Repair ONLY genuinely implausible structural body joints with ST-OccNet (zero lag on fast visible kicks!)
            j20_sane = self._j20_sane_buf
            np.copyto(j20_sane, j20)
            if self._st_valid:
                for j in _BODY_ST_IDXS:
                    if sanity_bad[j] and float(self._st_conf[j]) >= 0.40:
                        w_st = min(0.65, 0.25 + 0.20 * float(pre_rep.joint_penalties[j]))
                        j20_sane[j] = (1.0 - w_st) * j20_sane[j] + w_st * self._st_pos[j]
                        c20[j] *= 0.72

            j20_sane, post_rep = self.sanity_checker.repair_pose(
                j20_sane,
                conf_20=c20,
                valid_20=v20,
                learned_bones=self._bone_lengths,
                prev_joints_20=self._pos if self._active else None,
                dt=dt,
                floor_y=self._floor_y,
                report=pre_rep,
            )
            self.last_sanity_report = post_rep

            # 3.5) Limb joints that no physical camera really shows must not steer the skeleton
            self.joint_seen[:] = True
            limb_trust: np.ndarray | None = None
            if self.use_occlusion_ik and self._sight_obs:
                at = np.where(v20[:17, None], j20_sane[:17], self._pos[:17])
                seen, tracked = classify_visibility(self._sight_obs, self._sight_poses, at)
                self.joint_seen[:17] = seen
                tracked = tracked & v20[:17]
                limb_trust = self._hidden_limbs.update_trust(tracked, dt)
                for j in _LIMB_JOINTS:
                    if not tracked[j]:
                        v20[j] = False

            # 4) Regional OneEuroAniso temporal filtering + C1 foot-plant anti-skate + ST-OccNet occlusion hold (0 heap allocs!)
            pos_arr = self._pos
            vel_arr = self._vel
            conf_arr = self._conf
            obs_ts = self._last_obs_ts
            states = self._states
            filters = self._filters
            sane_l = j20_sane.tolist()
            pos_l = pos_arr.tolist()
            vel_l = vel_arr.tolist()
            v20_l = v20.tolist()
            c20_l = c20.tolist()
            sbad_l = sanity_bad.tolist()
            n_rays_l = sol.n_rays_used.tolist()
            n_dep_l = sol.n_depth_used.tolist()
            inv_dt = 1.0 / dt
            dt_plant_inv = 1.0 / (dt if dt > 0.012 else 0.012)
            vel_decay = math.exp(-6.5 * dt)
            conf_decay = math.exp(-2.5 * dt)
            dt_occ = dt if dt < 0.04 else 0.04
            floor_y = self._floor_y
            active_now = self._active
            st_valid = self._st_valid
            st_pos_l = self._st_pos.tolist() if st_valid else None
            st_conf_l = self._st_conf.tolist() if st_valid else None

            for j in range(NUM_JOINTS):
                if v20_l[j]:
                    pp = pos_l[j]
                    ppx, ppy, ppz = pp[0], pp[1], pp[2]
                    tp = sane_l[j]
                    tpx, tpy, tpz = tp[0], tp[1], tp[2]
                    # C1 smooth ground-contact foot-plant stabilization (eliminates VRChat foot-skate!)
                    if active_now and (j == 15 or j == 16) and floor_y is not None:
                        h_above = tpy - (floor_y + 0.055)
                        horiz_spd = math.hypot(tpx - ppx, tpz - ppz) * dt_plant_inv
                        if h_above < 0.09 and horiz_spd < 0.26:
                            sh = (0.09 - h_above) * (1.0 / 0.09)
                            if sh < 0.0:
                                sh = 0.0
                            elif sh > 1.0:
                                sh = 1.0
                            sv = (0.26 - horiz_spd) * (1.0 / 0.22)
                            if sv < 0.0:
                                sv = 0.0
                            elif sv > 1.0:
                                sv = 1.0
                            w_plant = 0.72 * (sh * sh * (3.0 - 2.0 * sh)) * (sv * sv * (3.0 - 2.0 * sv))
                            om_p = 1.0 - w_plant
                            tpx = om_p * tpx + w_plant * ppx
                            tpz = om_p * tpz + w_plant * ppz

                    if not active_now or obs_ts[j] <= -1e8 or (j in _LIMB_JOINTS and now - obs_ts[j] > 0.15):
                        filters[j].reset()
                        fx, fy, fz = filters[j].filter_xyz(tpx, tpy, tpz, dt)
                        vx = vy = vz = 0.0
                    else:
                        fx, fy, fz = filters[j].filter_xyz(tpx, tpy, tpz, dt, occluded=bool(sbad_l[j]))
                        rvx = (fx - ppx) * inv_dt
                        rvy = (fy - ppy) * inv_dt
                        rvz = (fz - ppz) * inv_dt
                        vn2 = rvx * rvx + rvy * rvy + rvz * rvz
                        if vn2 > 30.25:  # 5.5^2
                            s_v = 5.5 / math.sqrt(vn2)
                            rvx *= s_v
                            rvy *= s_v
                            rvz *= s_v
                        ov = vel_l[j]
                        vx = 0.55 * ov[0] + 0.45 * rvx
                        vy = 0.55 * ov[1] + 0.45 * rvy
                        vz = 0.55 * ov[2] + 0.45 * rvz
                    pos_arr[j, 0] = fx
                    pos_arr[j, 1] = fy
                    pos_arr[j, 2] = fz
                    vel_arr[j, 0] = vx
                    vel_arr[j, 1] = vy
                    vel_arr[j, 2] = vz
                    conf_arr[j] = c20_l[j]
                    obs_ts[j] = now
                    if j < 17 and (n_rays_l[j] >= 2 or n_dep_l[j] >= 1):
                        states[j] = "VISIBLE"
                    else:
                        states[j] = "RAY_SOLVED"
                else:
                    ov = vel_l[j]
                    nvx = ov[0] * vel_decay
                    nvy = ov[1] * vel_decay
                    nvz = ov[2] * vel_decay
                    vel_arr[j, 0] = nvx
                    vel_arr[j, 1] = nvy
                    vel_arr[j, 2] = nvz
                    pp = pos_l[j]
                    ox = pp[0] + nvx * dt_occ
                    oy = pp[1] + nvy * dt_occ
                    oz = pp[2] + nvz * dt_occ
                    if st_valid and st_conf_l is not None and st_pos_l is not None and st_conf_l[j] >= 0.30:
                        sp = st_pos_l[j]
                        pos_arr[j, 0] = 0.65 * ox + 0.35 * sp[0]
                        pos_arr[j, 1] = 0.65 * oy + 0.35 * sp[1]
                        pos_arr[j, 2] = 0.65 * oz + 0.35 * sp[2]
                    else:
                        pos_arr[j, 0] = ox
                        pos_arr[j, 1] = oy
                        pos_arr[j, 2] = oz
                    conf_arr[j] = float(conf_arr[j]) * conf_decay
                    states[j] = "OCCLUDED"

            # 4.5) Combined Multi-Kinect 3D World Point-Cloud Refinement (strictly BEFORE final biomechanical repair!)
            if self.use_cloud_fusion:
                self._fuse_multiview_world_depth_cloud(frame.observations, depth_clean_mask, cam_w, sol, now)

            # 4.6) Limb joints that no physical camera sees: replace the 2D model's guess with a two-bone IK pose
            if limb_trust is not None:
                for j in np.nonzero(~self.joint_seen[:17])[0]:
                    if self._states[j] == "VISIBLE":
                        self._states[j] = "RAY_SOLVED"
                        self._conf[j] = min(float(self._conf[j]), 0.55)
                posed = self._hidden_limbs.apply(
                    self._pos, limb_trust >= 1.0, self._sight_obs, self._learned_bone_dict(), self._floor_y, dt
                )
                for j in posed:
                    if limb_trust[j] > 0.5:
                        continue
                    self._states[j] = "PREDICTED"
                    self._conf[j] = min(float(self._conf[j]), 0.35)
                    self._vel[j] *= 0.5

            # 5) Final fast biomechanical pass guarantees output skeleton NEVER violates human anatomy (reuses pre_rep!)
            self._pos, _ = self.sanity_checker.repair_pose(
                self._pos,
                conf_20=self._conf,
                valid_20=(self._conf > 0.12),
                learned_bones=self._bone_lengths,
                prev_joints_20=None,
                dt=dt,
                floor_y=self._floor_y,
                report=pre_rep,
            )

            # Online floor plane tracking from lowest confident visible ankle (Y up in Kononect World)
            for aj in (15, 16):
                if v20[aj] and c20[aj] >= 0.50 and pre_rep.joint_ok[aj] and self.joint_seen[aj]:
                    est_floor = float(self._pos[aj, 1]) - 0.055
                    if self._floor_y is None:
                        self._floor_y = est_floor
                    elif est_floor < self._floor_y and (self._floor_y - est_floor) < 0.35:
                        self._floor_y = 0.72 * self._floor_y + 0.28 * est_floor
                    else:
                        self._floor_y = 0.996 * self._floor_y + 0.004 * est_floor

            self._last_meas_ts = now
            self._active = True

        return self.predict(now, observations=frame.observations)

    def _replace_useless_color(self, frame: MultiViewFrame, picks_up: list[str]) -> MultiViewFrame:
        """In the dark, or in light that no pose network can cope with, a Kinect's depth drawn as a picture takes color's place."""
        self._drawn, self._blind = set(), set()
        out = dict(frame.observations)
        todo: dict[str, tuple[float, Callable[..., np.ndarray], tuple[Any, ...]]] = {}
        for cid, o in frame.observations.items():
            if o.rgb_bgr is None:
                continue
            if o.depth_m is None and o.modality == CameraModality.RGB:
                if is_black(o.rgb_bgr) and len(out) > 1:          # a poor picture is kept: there is nothing better to put in its place
                    del out[cid]
                    self._blind.add(cid)
                continue
            if o.depth_m is None or o.depth_m.shape != (480, 640) or not o.depth_is_kinect_ir or o.flip_depth_x:
                continue
            watch = self._color_watch.setdefault(cid, ColorWatch())
            if watch.use_color(o.rgb_bgr, o.timestamp):
                continue
            if cid in picks_up:                                   # this picture is needed now, not beside the GPU
                picks_up.remove(cid)
                o = replace(o, depth_m=self.depth_registration.refiner.finish(cid))  # type: ignore[union-attr]
            taken = o.timestamp if o.depth_timestamp is None else o.depth_timestamp
            last = self._drawing.get(cid)
            if last is None or abs(last[0] - taken) > 0.003:
                todo[cid] = (taken, draw, (o.depth_m, int(o.dcol), *self._expected_place(o)))
            out[cid] = replace(o, timestamp=taken, depth_timestamp=taken)
            self._drawn.add(cid)
        if len(todo) > 1:
            if self._draw_pool is None:
                self._draw_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="DarkView")
            jobs = {cid: self._draw_pool.submit(f, *a) for cid, (_, f, a) in todo.items()}
            self._drawing.update({cid: (todo[cid][0], j.result()) for cid, j in jobs.items()})
        else:
            self._drawing.update({cid: (at, f(*a)) for cid, (at, f, a) in todo.items()})
        for cid in self._drawn:
            out[cid] = replace(out[cid], rgb_bgr=self._drawing[cid][1])
        return MultiViewFrame(timestamp=frame.timestamp, observations=out, max_skew_ms=frame.max_skew_ms) if self._drawn or self._blind else frame

    def _expected_place(self, o: CameraObservation) -> tuple[tuple[float, float, float, float] | None, float | None]:
        """Generously where the person should be in a 640x480 picture, and how far away; None = unknown."""
        if not (self._active and self.body.active):
            return None, None
        uv, z = o.extrinsics.project_world(self._pos[:17], o.intrinsics)
        if not (z > 0.4).all() or not np.isfinite(uv).all():
            return None, None
        uv = uv * (640.0 / o.intrinsics.width, 480.0 / o.intrinsics.height)
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        m = 0.35 * float(max(hi - lo)) + 40.0
        return (float(lo[0] - m), float(lo[1] - m), float(hi[0] + m), float(hi[1] + m)), float(z[[5, 6, 11, 12]].mean())

    def _follow_surface(self, views: list[BodyView], observations: dict[str, CameraObservation], now: float) -> None:
        """When recognition finds nothing, neither in color nor in the drawn depth, the person's own surface leads for a while.

        Only then. Aligned all the time, its small errors add up and outvote recognition: 6 cm of error became 10-15 in the dark.
        """
        b = self.body
        right = np.max([likely_right(v.conf) for v in views] or [np.zeros(17)], axis=0)[5:17]
        found = int(np.count_nonzero(right > 0.35))
        self._surface_led = False
        if found < 4 and self.surface.ready and now - self.surface.learned_at < self.surface_memory_s:
            depth = [d for d in (DepthView.of(o, now) for o in observations.values()) if d is not None]
            if depth:
                since = now - b.ts
                points = self.surface.align(b, depth, now)
                self._surface_led = self.surface.found > 0.4
                if self._surface_led:
                    self._last_meas_ts = now
                    # A joint whose surface was found has been seen, if not by recognition
                    k = math.exp(-since / 0.15)
                    b.evidence = b.evidence * k + np.minimum(points / 30.0, 1.0) * 220.0 * (1.0 - k)
                    self._seen_at[points > 15.0] = now

    def _remember_surface(self, views: list[BodyView], observations: dict[str, CameraObservation], now: float) -> None:
        """Attach the surface to a pose that recognition vouches for."""
        if now - self.surface.learned_at < 0.25:
            return
        right = np.max([likely_right(v.conf) for v in views] or [np.zeros(17)], axis=0)[5:17]
        if int(np.count_nonzero(right > 0.5)) >= 7:
            depth = [d for d in (DepthView.of(o, now) for o in observations.values()) if d is not None]
            if depth:
                self.surface.learn(self.body, depth, now)

    def _work_beside_gpu(
        self, frame: MultiViewFrame, picks_up: list[str], depth_clean_mask: dict[str, bool] | None, cam_w: dict[str, float], now: float,
    ) -> None:
        """Everything of a step that can be done before its 2D joints are known."""
        # Calibration and the feet take turns: neither changes much from one step to the next
        feet_turn = self._step_counter % 2 == 0
        if self._calib_next is not None and not feet_turn:
            self.refiner.every = 1
            self._watch_calibration(*self._calib_next)
            self._calib_next = None
        for cid in picks_up:
            if cid in frame.observations:          # not dropped for being late
                frame.observations[cid] = replace(frame.observations[cid], depth_m=self.depth_registration.refiner.finish(cid))  # type: ignore[union-attr]
        self._floor_ready = self._observe_floor(frame.observations)
        if self.use_cloud_fusion and self._active and not feet_turn and self._feet_3d is not None:
            self._feet_at = self._pos.copy()                      # they move along with the ankles until the next look
        elif self.use_cloud_fusion and self._active and self.last_solution is not None:
            # With the body where it should be by now; `_adopt_body` moves the feet along with the ankles that come out
            keep = self._pos.copy()
            self._pos += self._vel * min(max(now - self._last_meas_ts, 0.0), 0.1)
            self._feet_at = self._pos.copy()
            self._fuse_multiview_world_depth_cloud(frame.observations, depth_clean_mask, cam_w, self.last_solution, now)
            self._pos[:] = keep

    def _observe_floor(self, observations: dict[str, CameraObservation]) -> bool:
        plane = self.floor.observe(observations)
        if plane is not None:
            self.body.set_floor(*plane)
        return True

    def _register_depth(self, frame: MultiViewFrame, later: list[str] | None = None) -> MultiViewFrame:
        """Shift each Kinect's depth picture so that it matches its color picture, learning the shift on the way.

        With `later`, the GPU only starts on them; cameras whose picture has to be picked up are added to that list.
        """
        reg = self.depth_registration
        if reg is None:
            return frame
        out: dict[str, CameraObservation] = {}
        for cid, o in frame.observations.items():
            if o.depth_m is None or o.depth_m.size == 0 or not o.depth_is_kinect_ir or o.flip_depth_x:
                out[cid] = o
                continue
            reg.observe(cid, o.depth_m, o.rgb_bgr, int(o.dcol))
            warp = reg.warp.get(cid, IDENTITY)
            if warp != self._depth_warp_used.get(cid, warp):
                self.refiner.forget(cid)          # samples taken with the old correction no longer fit
            self._depth_warp_used[cid] = warp
            if later is not None and reg.begin(cid, o.depth_m, o.rgb_bgr, int(o.dcol)):
                later.append(cid)
                out[cid] = o
                continue
            d = reg.apply(cid, o.depth_m, o.rgb_bgr, int(o.dcol))
            out[cid] = o if d is o.depth_m else replace(o, depth_m=d)
        return MultiViewFrame(timestamp=frame.timestamp, observations=out, max_skew_ms=frame.max_skew_ms)

    def _watch_calibration(self, observations: dict[str, CameraObservation], poses_2d: dict[str, np.ndarray]) -> None:
        """Notice bumped cameras and slowly improve all camera poses."""
        self.recalibrator.observe(observations, poses_2d)
        if not self.refiner.enabled:
            return
        w = self.recalibrator.get_camera_weights()
        for cid in observations:
            if w.get(cid, 1.0) < 0.45 and self.refiner.forget(cid):
                self.floor.look_again()
        self.refiner.observe({c: o for c, o in observations.items() if w.get(c, 1.0) >= 0.45}, poses_2d)

    def _commit_refined(self, cid: str, ext: CameraExtrinsics, rep: RefineReport) -> None:
        unit = "cm" if self.rig.nodes[cid].modality == CameraModality.RGBD else "px"
        self.recalibrator.commit_refined(
            cid, ext, rep.after if unit == "px" else 0.0,
            f"moved {rep.moved_cm:.1f} cm, turned {rep.turned_deg:.1f} deg, error {rep.before:.1f} -> {rep.after:.1f} {unit}",
        )

    def _fuse_views(
        self,
        observations: dict[str, CameraObservation],
        poses_2d: dict[str, np.ndarray],
        cam_w: dict[str, float],
        depth_clean_mask: dict[str, bool] | None,
        now: float,
        virtual: Collection[str] = (),
    ) -> MultiViewJointSolution:
        """Solve all views against the previous skeleton, first correcting it if its left/right labels are wrong."""
        if self.use_body_model:
            return self._solve_body(observations, poses_2d, cam_w, depth_clean_mask, now, virtual)
        self._sight_obs = {}
        poses_2d = self._advance_late_keypoints(observations, poses_2d)
        if self.use_occlusion_ik:
            poses_2d = drop_out_of_frame(observations, poses_2d)
        if self._active:
            bones = self._learned_bone_dict()
            poses_2d = fix_impossible_limb_labels(observations, poses_2d, self._pos, bones)
            if self.use_occlusion_ik:
                obs_d = with_shared_depth({
                    cid: o for cid, o in observations.items()
                    if cid not in virtual and float(cam_w.get(cid, 1.0)) >= 0.45
                })
                self._sight_obs = obs_d
                self._sight_poses = poses_2d
            for a, b in self._identity.update(observations, poses_2d, cam_w, self._pos, now - self._last_meas_ts):
                self._swap_joint_history(a, b)
        else:
            self._identity.reset()
            self._hidden_limbs.reset()
        return self.solver.fuse(
            observations,
            poses_2d,
            prior_joints_world=self._pos[:17] if self._active else None,
            cam_weights=cam_w,
            bone_lengths=self._learned_bone_dict() if self._active else None,
            depth_clean_mask=depth_clean_mask,
        )

    def _solve_body(
        self,
        observations: dict[str, CameraObservation],
        poses_2d: dict[str, np.ndarray],
        cam_w: dict[str, float],
        depth_clean_mask: dict[str, bool] | None,
        now: float,
        virtual: Collection[str] = (),
    ) -> MultiViewJointSolution:
        """Update the body model with every view of this moment."""
        if not self._floor_ready:
            self._observe_floor({c: o for c, o in observations.items() if c not in virtual})
        self._floor_ready = False
        views: list[BodyView] = []
        newest = max(o.timestamp for o in observations.values())
        for cid, k in poses_2d.items():
            o = observations.get(cid)
            if o is None or k is None:
                continue
            read_depth = o.depth_m is not None and o.depth_m.size > 0 and (depth_clean_mask is None or depth_clean_mask.get(cid, True))
            if cid in self._drawn:
                k = k.copy()
                k[:, 2] *= TRUST
            xyn, depth = read_view(o, k, read_depth)             # the body model adds the depth of the joint under the skin
            row = np.clip(k[:17, 1] / o.intrinsics.height, 0.0, 1.0) - 0.5      # depth and color look the same way: the same row, roughly
            views.append(BodyView(
                R=np.asarray(o.extrinsics.R_world_to_cam, dtype=np.float64) * (1.0, -1.0, 1.0),
                t=np.asarray(o.extrinsics.t_world_to_cam, dtype=np.float64).reshape(3),
                f=float(o.intrinsics.fx), xyn=xyn, conf=np.nan_to_num(k[:17, 2]).astype(np.float64), depth=depth,
                weight=float(cam_w.get(cid, 1.0)), lag=0.0 if cid in virtual else max(now, newest) - o.timestamp,
                depth_lag=0.0 if o.depth_timestamp is None else o.timestamp - o.depth_timestamp,
                roll=row * (o.depth_readout_s if cid in self._drawn else o.readout_s), depth_roll=row * o.depth_readout_s,
                name="" if cid in virtual else f"{cid} drawn" if cid in self._drawn else cid,
            ))
        b = self.body
        cids = [c for c, k in poses_2d.items() if k is not None and c in observations]
        for v, c in zip(views, cids):
            if c in self._color_watch and c not in self._drawn:
                o = observations[c]
                uv, z = o.extrinsics.project_world(b.x[5:17], o.intrinsics)
                inside = (z > 0.4) & (uv[:, 0] > 0) & (uv[:, 0] < o.intrinsics.width) & (uv[:, 1] > 0) & (uv[:, 1] < o.intrinsics.height)
                self._color_watch[c].judge(float(np.sort(likely_right(v.conf)[5:17])[-6:].mean()), bool(b.active and inside.sum() >= 6), o.timestamp)
        before = b.ts
        depth = [d for d in (DepthView.of(o, now) for o in observations.values()) if d is not None]
        for d in depth:
            self.room.observe(d, now)
        right = np.max([likely_right(v.conf) for v in views], axis=0)[5:17] if views else np.zeros(12)
        sure = float(np.sort(right)[-6:].mean())                  # the best half: who sits at a desk hides the other joints
        if b.active:
            self._recognized += (sure - self._recognized) * (1.0 - math.exp(-max(now - before, 0.0)))
            if views and self._is_furniture(depth, b.x[5:17], self._recognized < 0.35, now):
                self._release_body()
        if b.active and self._drawn:                                 # in the light, even weak detections are better than the surface
            self._follow_surface(views, observations, now)
        lost = b.active and now - self._last_meas_ts > 1.5
        if b.active and not lost and views and not self._drawn and b.fit(views) < 0.4:
            # The person is somewhere else than the model (left and came back, or it started on a wrong detection)
            self._misfit_since = now if self._misfit_since is None else self._misfit_since
            lost = now - self._misfit_since > 0.4
        else:
            self._misfit_since = None
        if lost:
            self._release_body()
        if not b.active and views:
            if not b.bootstrap(views, now):
                seed = self.solver.fuse(observations, poses_2d, prior_joints_world=None, cam_weights=cam_w, bone_lengths=None, depth_clean_mask=depth_clean_mask)
                if int(np.count_nonzero(seed.valid_mask[[5, 6, 11, 12]])) >= 3:
                    b.start_partial(seed.joints_world.astype(np.float64), seed.valid_mask.astype(bool), now)
            self._misfit_since = None
            self._recognized = sure
            if b.active:                                          # judged by what was detected, not by the limbs assumed below it
                hits = [(v.conf > 0.2) & np.isfinite(v.depth) for v in views]
                on = np.concatenate([(np.column_stack([v.xyn[h] * v.depth[h, None], v.depth[h]]) - v.t) @ v.R for v, h in zip(views, hits)])
                # Judged over several pictures: `sure` is 0.5 to 0.75 for a person who sits still with the legs out of sight, and 0.2 for an
                # empty chair, but for single pictures of it up to 0.7.
                self._likely_person += 0.25 * (sure - self._likely_person)
                if self._is_furniture(depth, on, self._likely_person < 0.45, now, 0.2):
                    b.active = False
        if b.active and views:
            b.update(views, now, since=now - before)
            if self.see_in_the_dark:
                self._remember_surface(views, observations, now)
        elif b.active:
            b.predict(now, CALM)                                 # no new picture: nobody has become less visible by that
        conf = b.confidence() if b.active else np.zeros(17)
        n_rays, n_dep = np.zeros(17, dtype=np.int32), np.zeros(17, dtype=np.int32)
        self.joint_seen[:] = True
        for v, cid in zip(views, [c for c, k in poses_2d.items() if k is not None and c in observations]):
            hit = v.conf >= 0.35
            n_rays += hit
            n_dep += hit & np.isfinite(v.depth)
            if cid not in virtual:
                o, k = observations[cid], poses_2d[cid]
                hit = hit & (k[:17, 0] > 0) & (k[:17, 0] < o.intrinsics.width) & (k[:17, 1] > 0) & (k[:17, 1] < o.intrinsics.height)
                self._seen_at[hit] = now
                self._view_sight[cid] = (likely_right(v.conf), o.timestamp)
        self.joint_seen[:17] = now - self._seen_at < (0.1 if self.max_views_per_step else 0.05)      # cameras may take turns
        return MultiViewJointSolution(
            joints_world=b.shown.astype(np.float32), confidence=conf.astype(np.float32), n_rays_used=n_rays, n_depth_used=n_dep,
            reproj_err_px=np.zeros(17, dtype=np.float32), valid_mask=np.full(17, b.active, dtype=bool),
        )

    def _is_furniture(self, depth: list[DepthView], points: np.ndarray, vague: bool, now: float, limit: float = 0.5) -> bool:
        """A vague body on surfaces that have not moved for seconds is a chair, not a person.

        Measured: a moving person has up to 10 % of the joints on such surfaces, an empty gaming chair all of them, and so has a person who
        sits still. What tells those two apart is how well the best half of the joints is recognized.
        """
        self._still_share = self.room.share(depth, points, now) if vague else 0.0
        return self._still_share > limit

    def _release_body(self) -> None:
        """The person is gone or was misjudged: let the detectors search the whole picture again."""
        self._likely_person = 0.0
        self.body.active = False
        for w in self._color_watch.values():
            w.useless, w._bad_since = False, None                 # that was judged by someone who may not be there
        self.surface.reset()
        self._active = False
        self._cam_last_kpts_640.clear()
        for st in self._cam_pose_states.values():
            st["_last_bbox"] = st["_last_yolo_bbox"] = None
            st["_misses"] = 0
        self._feet_3d = self._feet_conf = None

    def _adopt_body(
        self,
        sol: MultiViewJointSolution,
        frame: MultiViewFrame,
        depth_clean_mask: dict[str, bool] | None,
        cam_w: dict[str, float],
        now: float,
    ) -> None:
        """Publish the body model's pose as the tracker state."""
        b = self.body
        if not b.active:
            self._conf[:] = 0.0
            return
        j20, c20, _ = _coco17_to_kononect20(sol.joints_world, sol.confidence, sol.valid_mask, out=(self._j20_buf, self._c20_buf, self._v20_buf))
        self._pos[:] = j20
        self._conf[:] = c20
        self._vel[:17] = b.v
        self._vel[17] = 0.5 * (b.v[5] + b.v[6])
        self._vel[18] = 0.5 * (b.v[11] + b.v[12])
        self._vel[19] = 0.5 * (self._vel[17] + self._vel[18])
        up, d = b.up, b.floor_d
        if d is not None and abs(float(up[1])) > 0.3:      # height of the floor right below the person
            p = 0.5 * (b.x[15] + b.x[16])
            self._floor_y = float((d - up[0] * p[0] - up[2] * p[2]) / up[1])
        for j in range(NUM_JOINTS):
            c = float(c20[j])
            seen = bool(self.joint_seen[j])
            self._states[j] = "VISIBLE" if (seen and c >= 0.5) else ("RAY_SOLVED" if c >= 0.30 else "PREDICTED")
            if c >= 0.30:
                self._last_obs_ts[j] = now
        for child, i in _CHILD_TO_BONE_IDX.items():
            self._bone_lengths[i] = b.links[{7: 0, 8: 1, 9: 2, 10: 3, 13: 4, 14: 5, 15: 6, 16: 7}[child]]
        if int(np.count_nonzero(sol.confidence[5:17] >= 0.25)) >= 3 or not self._active:
            self._last_meas_ts = now
        self._active = True
        if self._feet_at is not None:      # found in the point cloud beside the GPU, relative to where the ankles were expected
            if self._feet_3d is not None:
                for j, foot in ((15, self._feet_3d[:3]), (16, self._feet_3d[3:])):
                    foot += self._pos[j] - self._feet_at[j]
            self._feet_at = None
        elif self.use_cloud_fusion:        # only for the feet; the joints stay as solved
            keep = self._pos.copy()
            self._fuse_multiview_world_depth_cloud(frame.observations, depth_clean_mask, cam_w, sol, now)
            self._pos[:] = keep

    def _apply_camera_lag(
        self, frame: MultiViewFrame, cam_w: dict[str, float]
    ) -> tuple[MultiViewFrame, dict[str, float]]:
        """Drop cameras whose picture is older than `max_late_s` (frozen) and trust late ones less."""
        self._cam_lag_s = {}
        newest = max(o.timestamp for o in frame.observations.values())
        lag = {cid: newest - o.timestamp for cid, o in frame.observations.items()}
        if max(lag.values()) <= 0.012:
            return frame, cam_w
        keep = {cid: o for cid, o in frame.observations.items() if lag[cid] <= self.max_late_s}
        self._cam_lag_s = {cid: lag[cid] for cid in keep if lag[cid] > 0.012}
        cam_w = dict(cam_w)
        for cid, s in self._cam_lag_s.items():
            # Never below 0.55 of its weight, so that lag alone cannot demote a calibrated camera to "uncalibrated"
            cam_w[cid] = float(cam_w.get(cid, 1.0)) * (1.0 - 0.45 * min(1.0, s / 0.15))
        if len(keep) < len(frame.observations):
            frame = MultiViewFrame(timestamp=frame.timestamp, observations=keep, max_skew_ms=frame.max_skew_ms)
        return frame, cam_w

    def _advance_late_keypoints(
        self, observations: dict[str, CameraObservation], poses_2d: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Move the 2D joints of late RGB cameras to where the tracked motion has carried them since the exposure.

        Cameras with depth are left alone: their depth has to be read where the joint was in that same exposure.
        """
        if not self._active or not self._cam_lag_s:
            return poses_2d
        out = poses_2d
        p0 = self._pos[:17].astype(np.float64)
        for cid, lag_s in self._cam_lag_s.items():
            obs, k = observations.get(cid), poses_2d.get(cid)
            if obs is None or k is None or (obs.depth_m is not None and obs.depth_m.size > 0):
                continue
            uv0, z0 = obs.extrinsics.project_world(p0, obs.intrinsics)
            uv1, z1 = obs.extrinsics.project_world(p0 + self._vel[:17].astype(np.float64) * lag_s, obs.intrinsics)
            ok = (z0 > 0.3) & (z1 > 0.3) & (k[:17, 2] > 0.0)
            if out is poses_2d:
                out = dict(poses_2d)
            k = k.copy()
            k[:17, :2][ok] += np.clip(uv1 - uv0, -80.0, 80.0)[ok].astype(k.dtype)
            out[cid] = k
        return out

    def _swap_joint_history(self, a: int, b: int) -> None:
        for arr in (self._pos, self._vel, self._conf, self._last_obs_ts):
            arr[[a, b]] = arr[[b, a]]
        self._filters[a], self._filters[b] = self._filters[b], self._filters[a]
        self._states[a], self._states[b] = self._states[b], self._states[a]

    def _compute_extra_feet_and_hands(self, pos: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute 3D `[l_toe, l_heel, r_toe, r_heel, l_hand, r_hand]` (`extra_3d`) in pure scalar math (120 Hz hot path!)."""
        extra_3d = np.empty((6, 3), dtype=np.float32)
        extra_c = np.empty(6, dtype=np.float32)

        _, _, fwd_u = estimate_body_forward(pos, conf > 0.10)
        fhx = float(fwd_u[0])
        fhz = float(fwd_u[2])
        fhn = math.hypot(fhx, fhz)
        if fhn > 0.05:
            inv_f = 1.0 / fhn
            fhx *= inv_f
            fhz *= inv_f
        else:
            fhx, fhz = 0.0, -1.0

        p_l = pos.tolist()
        c_l = conf.tolist()
        floor_y = self._floor_y

        for hip_j, knee_j, ank_j, toe_slot, heel_slot in (
            (11, 13, 15, 0, 1),
            (12, 14, 16, 2, 3),
        ):
            ph = p_l[hip_j]
            pk = p_l[knee_j]
            pa = p_l[ank_j]
            utx, uty, utz = pk[0] - ph[0], pk[1] - ph[1], pk[2] - ph[2]
            usx, usy, usz = pa[0] - pk[0], pa[1] - pk[1], pa[2] - pk[2]
            tn = math.sqrt(utx * utx + uty * uty + utz * utz)
            sn = math.sqrt(usx * usx + usy * usy + usz * usz)
            fdx, fdz = fhx, fhz
            if tn > 0.10 and sn > 0.10:
                inv_t = 1.0 / tn
                inv_s = 1.0 / sn
                bx = utx * inv_t - usx * inv_s
                bz = utz * inv_t - usz * inv_s
                bn = math.hypot(bx, bz)
                if bn > 0.18 and (bx * fhx + bz * fhz) > 0.0:
                    w_b = (bn - 0.18) * (1.0 / 0.35)
                    if w_b > 0.75:
                        w_b = 0.75
                    om_b = 1.0 - w_b
                    inv_b = 1.0 / bn
                    mx = om_b * fhx + w_b * (bx * inv_b)
                    mz = om_b * fhz + w_b * (bz * inv_b)
                    mn = math.hypot(mx, mz)
                    if mn > 1e-4:
                        inv_m = 1.0 / mn
                        fdx = mx * inv_m
                        fdz = mz * inv_m

            toe_y = pa[1] - 0.035
            heel_y = pa[1] - 0.045
            if floor_y is not None:
                if toe_y < floor_y:
                    toe_y = floor_y
                if heel_y < floor_y:
                    heel_y = floor_y
            extra_3d[toe_slot, 0] = pa[0] + 0.15 * fdx
            extra_3d[toe_slot, 1] = toe_y
            extra_3d[toe_slot, 2] = pa[2] + 0.15 * fdz
            extra_3d[heel_slot, 0] = pa[0] - 0.05 * fdx
            extra_3d[heel_slot, 1] = heel_y
            extra_3d[heel_slot, 2] = pa[2] - 0.05 * fdz
            ca = c_l[ank_j]
            extra_c[toe_slot] = ca
            extra_c[heel_slot] = ca

        for elb_j, wr_j, h_slot in ((7, 9, 4), (8, 10, 5)):
            pe_j = p_l[elb_j]
            pw_j = p_l[wr_j]
            dx = pw_j[0] - pe_j[0]
            dy = pw_j[1] - pe_j[1]
            dz = pw_j[2] - pe_j[2]
            dn = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dn > 0.05:
                s_h = 0.08 / dn
                extra_3d[h_slot, 0] = pw_j[0] + s_h * dx
                extra_3d[h_slot, 1] = pw_j[1] + s_h * dy
                extra_3d[h_slot, 2] = pw_j[2] + s_h * dz
            else:
                extra_3d[h_slot, 0] = pw_j[0]
                extra_3d[h_slot, 1] = pw_j[1]
                extra_3d[h_slot, 2] = pw_j[2]
            extra_c[h_slot] = c_l[wr_j]

        return extra_3d, extra_c

    def movement(self, skel: Skeleton3DFrame) -> Movement:
        """How the joints of `skel`, the result of the last step, go on from there (`pose_stream`)."""
        b, joints, conf = self.body, np.zeros((JOINTS, 3)), np.zeros(JOINTS)
        joints[:20], conf[:20] = skel.joints_3d[:20], skel.confidence[:20]
        if skel.feet_3d is not None and skel.feet_conf is not None and skel.feet_3d.shape == (6, 3):
            joints[20:], conf[20:] = skel.feet_3d, skel.feet_conf
        if not (self.use_body_model and b.active and skel.active):
            return Movement(skel.timestamp, joints, np.zeros((JOINTS, 3)), conf, active=bool(skel.active))

        def all_of(a: np.ndarray) -> np.ndarray:                  # the other joints go along with those of the body model
            neck, pelvis = 0.5 * (a[5] + a[6]), 0.5 * (a[11] + a[12])
            return np.vstack([a, neck, pelvis, 0.5 * (neck + pelvis), a[[15, 15, 15, 16, 16, 16]]])

        return Movement(skel.timestamp + b.ahead_s, joints, all_of(b.pace), conf, fading=all_of(b.gliding), fading_s=GLIDE_TAU)

    def predict(
        self,
        timestamp: float | None = None,
        observations: dict[str, CameraObservation] | None = None,
    ) -> Skeleton3DFrame:
        """Zero-GPU 120.0 Hz critically-damped rollout emitting `Skeleton3DFrame` for Amethyst / OSC / UDP."""
        ts = time.perf_counter() if timestamp is None else float(timestamp)
        if self._last_meas_ts > -1e8:
            dt = ts - self._last_meas_ts
            if dt < 0.0:
                dt = 0.0
            elif dt > 0.05:
                dt = 0.05
        else:
            dt = 0.0
        exp_decay = math.exp(-dt * (1.0 / 0.06))
        lead = 0.06 * (1.0 - exp_decay)
        pos, vel, conf_out, occ_time, unc = _mk_predict_rollout_njit(
            self._pos,
            self._vel,
            self._conf,
            self._last_obs_ts,
            ts,
            lead,
            exp_decay,
        )
        extra_3d, extra_conf = self._compute_extra_feet_and_hands(pos, conf_out)
        # Expressive 6-point 3D foot triangles (L/R BigToe, SmallToe, Heel) translated cleanly with rollout!
        if self._feet_3d is not None and self._feet_conf is not None and self._feet_3d.shape == (6, 3):
            feet_3d_out = self._feet_3d.copy()
            feet_3d_out[0:3] += (pos[15] - self._pos[15])
            feet_3d_out[3:6] += (pos[16] - self._pos[16])
            feet_conf_out = self._feet_conf.copy()
            # Also sync legacy extra_3d toe/heel slots so downstream viewers see the cloud-aligned feet!
            extra_3d[0] = feet_3d_out[0]
            extra_3d[1] = feet_3d_out[2]
            extra_3d[2] = feet_3d_out[3]
            extra_3d[3] = feet_3d_out[5]
        else:
            feet_3d_out = np.empty((6, 3), dtype=np.float32)
            feet_3d_out[0] = extra_3d[0]
            feet_3d_out[1] = extra_3d[0] + np.array([-0.035, 0.0, -0.02], dtype=np.float32)
            feet_3d_out[2] = extra_3d[1]
            feet_3d_out[3] = extra_3d[2]
            feet_3d_out[4] = extra_3d[2] + np.array([0.035, 0.0, -0.02], dtype=np.float32)
            feet_3d_out[5] = extra_3d[3]
            feet_conf_out = np.array(
                [extra_conf[0], extra_conf[0], extra_conf[1], extra_conf[2], extra_conf[2], extra_conf[3]],
                dtype=np.float32,
            )

        ref_obs = next(iter(observations.values())) if observations else None
        if ref_obs is not None:
            p26 = self._proj_26_buf
            p26[:NUM_JOINTS] = pos
            p26[NUM_JOINTS:] = extra_3d
            uv26, _ = ref_obs.extrinsics.project_world(p26, ref_obs.intrinsics)
            uv26_f32 = uv26.astype(np.float32)
            j20_2d = uv26_f32[:NUM_JOINTS]
            extra_2d = uv26_f32[NUM_JOINTS:]
            uv_ft, _ = ref_obs.extrinsics.project_world(feet_3d_out, ref_obs.intrinsics)
            feet_2d_out = uv_ft.astype(np.float32)
        elif self.rig.nodes:
            ref_node = next(iter(self.rig.nodes.values()))
            p26 = self._proj_26_buf
            p26[:NUM_JOINTS] = pos
            p26[NUM_JOINTS:] = extra_3d
            uv26, _ = ref_node.extrinsics.project_world(p26, ref_node.intrinsics)
            uv26_f32 = uv26.astype(np.float32)
            j20_2d = uv26_f32[:NUM_JOINTS]
            extra_2d = uv26_f32[NUM_JOINTS:]
            uv_ft, _ = ref_node.extrinsics.project_world(feet_3d_out, ref_node.intrinsics)
            feet_2d_out = uv_ft.astype(np.float32)
        else:
            j20_2d = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
            extra_2d = np.zeros((6, 2), dtype=np.float32)
            feet_2d_out = np.zeros((6, 2), dtype=np.float32)

        torso_z = float(pos[18, 2]) if self._active and float(pos[18, 2]) > 0.2 else 1.8

        return Skeleton3DFrame(
            timestamp=ts,
            joints_3d=pos,
            joints_vel=vel,
            joints_2d=j20_2d,
            confidence=conf_out,
            states=list(self._states),
            occluded_time=occ_time,
            uncertainty_m=unc,
            torso_z=torso_z,
            recommended_range="near" if torso_z < 2.4 else "normal",
            active=self._active and ((ts - self._last_meas_ts) < 1.5 if self._last_meas_ts > -1e8 else False),
            extra_3d=extra_3d,
            extra_2d=extra_2d,
            extra_conf=extra_conf,
            feet_3d=feet_3d_out,
            feet_2d=feet_2d_out,
            feet_conf=feet_conf_out,
            tracking_detail=self.tracking_detail,
            floor_y=self._floor_y,
            st_occnet_active=bool(self._st_valid),
        )

    def close(self) -> None:
        with self._async_seg_cond:
            self._async_seg_stop = True
            self._async_seg_cond.notify_all()
        if self._async_seg_thread is not None:
            self._async_seg_thread.join(timeout=1.5)
            self._async_seg_thread = None
        if self._splat_skel is not None:
            try:
                self._splat_skel.close()
            except Exception:
                pass
            self._splat_skel = None
        if self.pose_engine is not None:
            self.pose_engine.close()

    def __enter__(self) -> "MultikonnectTracker":
        return self

    def __exit__(self, *args) -> None:
        self.close()
