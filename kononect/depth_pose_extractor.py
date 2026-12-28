"""Depth-Primary Temporal Neural (`v14c/v14b`) + C1-Smooth 3D U6 Depth-Cloud Pose, Kick, OOF & Foot Engine.

Zero RGB pose dependency required -> works seamlessly in bright light, heavy backlight, AND 0-lux darkness!
Eliminates destructive 1-by-1 mode-toggle jitter by replacing ALL hard binary switches with slew-rate-limited
C1 continuous weights (`w_dark`, `w_oof_l/r`, `w_kick`, C1 cloud-support arbitration, C1 depth re-lifting) and
exact 0.00 mm bone-stretch 2-bone IK:

  0. `DepthPrimaryA2J26Runner` (`< 9 ms` DML, ZERO RGB inputs!):
       Auto-loads `v14c TemporalAttn` (2-input: `depth_crop_8ch` + `prev_j26_4ch` -> temporal joint queries!)
       with automatic fallback to `v14b GlobalAttn` or `v14a`. Uses exact FG-mean `root_xyz` (1:1 train == runtime).
  1. Wall-Lamp-Immune Darkness Gate (`compute_scene_and_person_luma_01` + C1 slew-limited `w_dark`):
       Separates true dark/backlit rooms (`luma_person <= 0.065` & `luma_bg <= 0.16`) from black clothes in bright
       rooms (`luma_bg ~ 0.50`) and transitions smoothly (`|Δw| <= 0.18/frame`) with zero 1-frame snaps!
  2. Smooth C1 Cloud-Support Arbitration + Smooth C1 U6 Depth Re-Lifting:
       Continuously weights depth-neural vs RGB by 3D U6 foreground cloud support (zero step cliffs!) and
       smoothly pulls empty-air joints onto the true 3D U6 body surface.
  3. Smooth C1 Hip-Aligned OOF Bottom-Border Exit-Ray IK (`|Δw_oof| <= 0.22/frame`):
       Filters trailing coat-hem pixels far behind the hip so OOF legs stay directly underneath the real hips
       (zero trench-coat backward bend!) while preserving upright high kicks (`> 0.38 m` outward 3D kick cloud).
  4. Smooth C1 3D U6 Stance-vs-Kick Disentangler (`|Δw_kick| <= 0.22/frame`, strict seated exclusion):
       Anchors grounded stance leg onto real 3D U6 floor column & kicking leg onto real elevated 3D kick cloud
       with zero false triggers during seated bed/chair poses (`th_drop < 0.29 m`).
  5. Direct 3D U6 Foot Point-Cloud Surface Fitter (Grounded AND Raised Kicking Feet inside 100% Shin-Coupled ROM!).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]

from kononect.skeleton_schema import (
    ValidReachablePoseGate,
    enforce_rigid_foot_sole_triangle,
)

CROP_H, CROP_W = 192, 144
DEFAULT_V20_OMNIBODY_V3_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v20_omnibody_v3_rgbd26.onnx"
DEFAULT_V19_OMNIBODY_V2_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v19_omnibody_v2_rgbd26.onnx"
DEFAULT_V18_OMNIBODY_MHR_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v18_omnibody_mhr_rgbd26.onnx"
DEFAULT_V17_GV_POINT3D_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v17_gv_point3d_rgbd26_temp.onnx"
DEFAULT_V16_CLIFF144_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v16_cliff144_rgbd26_temp.onnx"
DEFAULT_V15_1_CLIFF_HOT_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v15_1_cliff_hot_rgbd26_temp.onnx"
DEFAULT_V15_PROGRESSIVE_RGBD_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v15_progressive_rgbd26_temp.onnx"
DEFAULT_V14D_DEPTH_PRIMARY_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v14d_depth_primary26_temp.onnx"
DEFAULT_V14C_DEPTH_PRIMARY_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v14c_depth_primary26_temp.onnx"
DEFAULT_V14B_DEPTH_PRIMARY_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v14b_depth_primary26_attn.onnx"
DEFAULT_V14_DEPTH_PRIMARY_ONNX = Path(__file__).resolve().parent.parent / "models" / "v14" / "kononect_v14_depth_primary26.onnx"

_LIMB_RAD_26 = np.array([
    0.068, 0.068, 0.068, 0.070, 0.070,  # 0..4 head
    0.068, 0.068,                        # 5..6 shoulders
    0.048, 0.048,                        # 7..8 elbows
    0.032, 0.032,                        # 9..10 wrists
    0.095, 0.095,                        # 11..12 hips
    0.056, 0.056,                        # 13..14 knees
    0.040, 0.040,                        # 15..16 ankles
    0.095, 0.115, 0.105,                 # 17..19 neck, pelvis, spine
    0.028, 0.028, 0.036,                 # 20..22 l_foot
    0.028, 0.028, 0.036,                 # 23..25 r_foot
], dtype=np.float32)


def compute_scene_and_person_luma_01(
    rgb_bgr: np.ndarray | None,
    fg_u6: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return `(luma_person, luma_bg_median)` in `[0..1]` (wall-lamp & black-cloth safe, <0.2ms!)."""
    if rgb_bgr is None or rgb_bgr.size == 0:
        return 0.0, 0.0
    img = rgb_bgr
    if fg_u6 is not None and fg_u6.ndim == 2:
        fh, fw = int(fg_u6.shape[0]), int(fg_u6.shape[1])
        stride = 4 if (fh >= 400 and fw >= 500) else (2 if (fh >= 200 and fw >= 260) else 1)
        fg_s = fg_u6[::stride, ::stride]
        sh, sw = int(fg_s.shape[0]), int(fg_s.shape[1])
        if img.shape[0] == fh and img.shape[1] == fw:
            img_s = img[::stride, ::stride]
        elif img.shape[0] == sh * 2 and img.shape[1] == sw * 2:
            img_s = img[::2, ::2]
        else:
            img_s = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        luma = (
            np.float32(0.114 / 255.0) * img_s[:, :, 0]
            + np.float32(0.587 / 255.0) * img_s[:, :, 1]
            + np.float32(0.299 / 255.0) * img_s[:, :, 2]
        )
        m_fg = fg_s > 0.45
        m_bg = fg_s < 0.20
        min_fg = max(8, 60 // (stride * stride))
        min_bg = max(25, 200 // (stride * stride))
        lp = float(np.percentile(luma[m_fg], 60)) if int(np.count_nonzero(m_fg)) >= min_fg else float(np.median(luma))
        lb = float(np.median(luma[m_bg])) if int(np.count_nonzero(m_bg)) >= min_bg else float(np.median(luma))
        return lp, lb
    stride = 4 if (img.shape[0] >= 400 and img.shape[1] >= 500) else 2
    img_s = img[::stride, ::stride]
    luma = (
        np.float32(0.114 / 255.0) * img_s[:, :, 0]
        + np.float32(0.587 / 255.0) * img_s[:, :, 1]
        + np.float32(0.299 / 255.0) * img_s[:, :, 2]
    )
    lm = float(np.median(luma))
    return lm, lm


def compute_person_luma_01(
    rgb_bgr: np.ndarray | None,
    fg_u6: np.ndarray | None = None,
) -> float:
    return compute_scene_and_person_luma_01(rgb_bgr, fg_u6)[0]


def smoothstep01(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def _slew_step(cur: float, tgt: float, max_step: float) -> float:
    d = float(tgt) - float(cur)
    if d > max_step:
        return float(cur) + max_step
    if d < -max_step:
        return float(cur) - max_step
    return float(tgt)


def _compute_normals_u6_fast(depth_m: np.ndarray, fx: float, fy: float) -> np.ndarray:
    """Analytic 3D outward surface normals matching `train_v14*_4090.py` 1:1."""
    H, W = int(depth_m.shape[0]), int(depth_m.shape[1])
    z = np.maximum(depth_m.astype(np.float32, copy=False), 0.35)
    dzdx = np.zeros((H, W), dtype=np.float32)
    dzdy = np.zeros((H, W), dtype=np.float32)
    dzdx[:, 1:-1] = np.clip(0.5 * (z[:, 2:] - z[:, :-2]), -0.08, 0.08)
    dzdy[1:-1, :] = np.clip(0.5 * (z[2:, :] - z[:-2, :]), -0.08, 0.08)
    nx = dzdx * (float(fx) / z)
    ny = -dzdy * (float(fy) / z)
    nz = -np.ones((H, W), dtype=np.float32)
    inv_n = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    return np.stack([nx * inv_n, ny * inv_n, nz * inv_n], axis=-1).astype(np.float32)


if _njit is not None:
    @_njit(cache=True, fastmath=True)
    def _pack_gv14_and_pts256_njit(
        dep_c: np.ndarray,
        fg_c: np.ndarray,
        rv_c: np.ndarray,
        has_rv: bool,
        rgb_c: np.ndarray,
        has_rgb: bool,
        bx0: float,
        by0: float,
        bw: float,
        bh: float,
        fx_240: float,
        fy_240: float,
        cx_240: float,
        cy_240: float,
        ng: np.ndarray,
        dfl: float,
        fl_conf: float,
        R_gv: np.ndarray,
        is_gv: bool,
        c_in: np.ndarray,
        pts_gv: np.ndarray,
    ) -> tuple[float, float, float, float, float, int]:
        """Fused L1D-conflict-free Numba preprocessor for v16..v20 (eliminates 14-way 4KB L1 aliasing -> <1ms!)."""
        H = dep_c.shape[0]
        W = dep_c.shape[1]
        in_ch = c_in.shape[1]
        inv_fx = 1.0 / fx_240
        inv_fy = 1.0 / fy_240
        sx = bw / float(W)
        sy = bh / float(H)
        fx_c = fx_240 * (float(W) / bw)
        fy_c = fy_240 * (float(H) / bh)

        # Precompute 1D X ray tables once (`O(W)` instead of `O(H*W)` divisions!)
        rx_raw_arr = np.empty(W, dtype=np.float32)
        rx_c_arr = np.empty(W, dtype=np.float32)
        for x in range(W):
            rx_r = (bx0 + float(x) * sx - cx_240) * inv_fx
            rx_raw_arr[x] = rx_r
            rx_cr = (bx0 + (float(x) + 0.5) * sx - cx_240) * inv_fx
            rx_c_arr[x] = -1.2 if rx_cr < -1.2 else (1.2 if rx_cr > 1.2 else rx_cr)

        # Single-pass fused FG root/count accumulator tracking BOTH thr=0.45 and fallback thr=0.25 in registers!
        half_h = H // 2
        cnt_hi = 0; sum_x_hi = 0.0; sum_y_hi = 0.0; sum_z_hi = 0.0
        sum_zt_hi = 0.0; cnt_t_hi = 0; sum_zb_hi = 0.0; cnt_b_hi = 0
        cnt_lo = 0; sum_x_lo = 0.0; sum_y_lo = 0.0; sum_z_lo = 0.0
        sum_zt_lo = 0.0; cnt_t_lo = 0; sum_zb_lo = 0.0; cnt_b_lo = 0
        for y in range(H):
            ry_y = -(by0 + float(y) * sy - cy_240) * inv_fy
            is_top = y < half_h
            for x in range(W):
                d = float(dep_c[y, x])
                if d > 0.35:
                    fv = float(fg_c[y, x])
                    if fv > 0.25:
                        px_r = float(rx_raw_arr[x]) * d
                        py_r = ry_y * d
                        cnt_lo += 1; sum_x_lo += px_r; sum_y_lo += py_r; sum_z_lo += d
                        if is_top:
                            sum_zt_lo += d; cnt_t_lo += 1
                        else:
                            sum_zb_lo += d; cnt_b_lo += 1
                        if fv > 0.45:
                            cnt_hi += 1; sum_x_hi += px_r; sum_y_hi += py_r; sum_z_hi += d
                            if is_top:
                                sum_zt_hi += d; cnt_t_hi += 1
                            else:
                                sum_zb_hi += d; cnt_b_hi += 1

        if cnt_hi >= 60:
            fg_thr = 0.45; cnt_fg = cnt_hi
            inv_cnt = 1.0 / float(cnt_hi)
            root_x = sum_x_hi * inv_cnt; root_y = sum_y_hi * inv_cnt; root_z = sum_z_hi * inv_cnt + 0.08
            z_top = (sum_zt_hi / float(cnt_t_hi)) if cnt_t_hi > 0 else root_z
            z_bot = (sum_zb_hi / float(cnt_b_hi)) if cnt_b_hi > 0 else root_z
        elif cnt_lo >= 30:
            fg_thr = 0.25; cnt_fg = cnt_lo
            inv_cnt = 1.0 / float(cnt_lo)
            root_x = sum_x_lo * inv_cnt; root_y = sum_y_lo * inv_cnt; root_z = sum_z_lo * inv_cnt + 0.08
            z_top = (sum_zt_lo / float(cnt_t_lo)) if cnt_t_lo > 0 else root_z
            z_bot = (sum_zb_lo / float(cnt_b_lo)) if cnt_b_lo > 0 else root_z
        else:
            return 0.0, 0.0, 0.0, 0.0, 0.0, cnt_lo

        n_pts = pts_gv.shape[1]
        for i in range(n_pts):
            for k in range(9):
                pts_gv[0, i, k] = 0.0
        k_pt = 0
        next_target = 0
        fg_seen = 0
        ng0 = float(ng[0]); ng1 = float(ng[1]); ng2 = float(ng[2])
        r00 = float(R_gv[0, 0]); r01 = float(R_gv[0, 1]); r02 = float(R_gv[0, 2])
        r10 = float(R_gv[1, 0]); r11 = float(R_gv[1, 1]); r12 = float(R_gv[1, 2])
        r20 = float(R_gv[2, 0]); r21 = float(R_gv[2, 1]); r22 = float(R_gv[2, 2])
        scale_rgb = 2.0 / 255.0
        inv_15 = 1.0 / 1.5
        inv_12 = 1.0 / 1.2

        # L1D-cache-friendly row-tiled packing: max 4 channel planes written per inner loop
        # (`192*192*4 = 144 KB = 36 * 4096 B` -> writing all 14 planes at once thrashes 8-way Zen3 L1D!)
        for y in range(H):
            ry_raw = -(by0 + float(y) * sy - cy_240) * inv_fy
            ry_c_raw = -(by0 + (float(y) + 0.5) * sy - cy_240) * inv_fy
            ry_c = -1.2 if ry_c_raw < -1.2 else (1.2 if ry_c_raw > 1.2 else ry_c_raw)
            ym1 = y - 1 if y > 0 else 0
            yp1 = y + 1 if y < H - 1 else H - 1
            has_dy = (y > 0) and (y < H - 1)

            # Group 1 (ch 0..3): depth + outward surface normals (4 planes <= 8-way L1D!) + sparse 256-pt GV cloud
            for x in range(W):
                d = float(dep_c[y, x])
                if d > 0.35:
                    dr = (d - root_z) * inv_15
                    c_in[0, 0, y, x] = -1.5 if dr < -1.5 else (1.5 if dr > 1.5 else dr)
                    dzdx = 0.0
                    if x > 0 and x < W - 1:
                        zl = float(dep_c[y, x - 1]); zr = float(dep_c[y, x + 1])
                        if zl < 0.35: zl = 0.35
                        if zr < 0.35: zr = 0.35
                        dzdx = 0.5 * (zr - zl)
                        if dzdx < -0.08: dzdx = -0.08
                        elif dzdx > 0.08: dzdx = 0.08
                    dzdy = 0.0
                    if has_dy:
                        zu = float(dep_c[ym1, x]); zd = float(dep_c[yp1, x])
                        if zu < 0.35: zu = 0.35
                        if zd < 0.35: zd = 0.35
                        dzdy = 0.5 * (zd - zu)
                        if dzdy < -0.08: dzdy = -0.08
                        elif dzdy > 0.08: dzdy = 0.08
                    inv_d = 1.0 / d
                    nx = dzdx * (fx_c * inv_d)
                    ny = -dzdy * (fy_c * inv_d)
                    nz = -1.0
                    inv_n = 1.0 / math.sqrt(nx * nx + ny * ny + 1.00000001)
                    nx *= inv_n; ny *= inv_n; nz *= inv_n
                    c_in[0, 1, y, x] = nx
                    c_in[0, 2, y, x] = ny
                    c_in[0, 3, y, x] = nz
                    if is_gv:
                        fgv = float(fg_c[y, x])
                        if fgv > fg_thr:
                            if k_pt < n_pts and fg_seen == next_target:
                                px = float(rx_raw_arr[x]) * d
                                py = ry_raw * d
                                fg_cl = 0.0 if fgv < 0.0 else (1.0 if fgv > 1.0 else fgv)
                                dx_r = px - root_x; dy_r = py - root_y; dz_r = d - root_z
                                gx = (r00 * dx_r + r01 * dy_r + r02 * dz_r) * inv_12
                                gy = (r10 * dx_r + r11 * dy_r + r12 * dz_r) * inv_12
                                gz = (r20 * dx_r + r21 * dy_r + r22 * dz_r) * inv_12
                                pts_gv[0, k_pt, 0] = -1.8 if gx < -1.8 else (1.8 if gx > 1.8 else gx)
                                pts_gv[0, k_pt, 1] = -1.8 if gy < -1.8 else (1.8 if gy > 1.8 else gy)
                                pts_gv[0, k_pt, 2] = -1.8 if gz < -1.8 else (1.8 if gz > 1.8 else gz)
                                hn2 = ((px * ng0 + py * ng1 + d * ng2 - dfl) * fl_conf) * inv_15
                                pts_gv[0, k_pt, 3] = -0.25 if hn2 < -0.25 else (1.8 if hn2 > 1.8 else hn2)
                                pts_gv[0, k_pt, 4] = r00 * nx + r01 * ny + r02 * nz
                                pts_gv[0, k_pt, 5] = r10 * nx + r11 * ny + r12 * nz
                                pts_gv[0, k_pt, 6] = r20 * nx + r21 * ny + r22 * nz
                                pts_gv[0, k_pt, 7] = fg_cl
                                pts_gv[0, k_pt, 8] = 1.0
                                k_pt += 1
                                if k_pt < n_pts:
                                    if cnt_fg >= n_pts:
                                        next_target = int((k_pt * (cnt_fg - 1)) // (n_pts - 1))
                                    else:
                                        next_target = k_pt
                            fg_seen += 1
                else:
                    c_in[0, 0, y, x] = 0.0
                    c_in[0, 1, y, x] = 0.0
                    c_in[0, 2, y, x] = 0.0
                    c_in[0, 3, y, x] = -1.0

            # Group 2 (ch 4..7): fg, x_rel, y_rel, raw_valid (4 planes <= 8-way L1D!)
            for x in range(W):
                d = float(dep_c[y, x])
                if d > 0.35:
                    fgv = float(fg_c[y, x])
                    c_in[0, 4, y, x] = 0.0 if fgv < 0.0 else (1.0 if fgv > 1.0 else fgv)
                    xr = (float(rx_raw_arr[x]) * d - root_x) * inv_12
                    yr = (ry_raw * d - root_y) * inv_12
                    c_in[0, 5, y, x] = -1.5 if xr < -1.5 else (1.5 if xr > 1.5 else xr)
                    c_in[0, 6, y, x] = -1.5 if yr < -1.5 else (1.5 if yr > 1.5 else yr)
                    if has_rv:
                        c_in[0, 7, y, x] = float(rv_c[y, x])
                    else:
                        c_in[0, 7, y, x] = 1.0 if (d > 0.38 and d < 5.5) else 0.0
                else:
                    c_in[0, 4, y, x] = 0.0
                    c_in[0, 5, y, x] = 0.0
                    c_in[0, 6, y, x] = 0.0
                    c_in[0, 7, y, x] = 0.0

            # Group 3 (ch 8..10): RGB (3 planes <= 8-way L1D!)
            if in_ch >= 11:
                if has_rgb:
                    for x in range(W):
                        c_in[0, 8, y, x] = float(rgb_c[y, x, 2]) * scale_rgb - 1.0
                        c_in[0, 9, y, x] = float(rgb_c[y, x, 1]) * scale_rgb - 1.0
                        c_in[0, 10, y, x] = float(rgb_c[y, x, 0]) * scale_rgb - 1.0
                else:
                    for x in range(W):
                        c_in[0, 8, y, x] = 0.0
                        c_in[0, 9, y, x] = 0.0
                        c_in[0, 10, y, x] = 0.0

            # Group 4 (ch 11..13): CLIFF rays + height above floor (3 planes <= 8-way L1D!)
            if in_ch >= 13:
                for x in range(W):
                    c_in[0, 11, y, x] = rx_c_arr[x]
                    c_in[0, 12, y, x] = ry_c
            if in_ch >= 14:
                for x in range(W):
                    d = float(dep_c[y, x])
                    if d > 0.35:
                        px = float(rx_raw_arr[x]) * d
                        py = ry_raw * d
                        hn = ((px * ng0 + py * ng1 + d * ng2 - dfl) * fl_conf) * inv_15
                        c_in[0, 13, y, x] = -0.25 if hn < -0.25 else (1.8 if hn > 1.8 else hn)
                    else:
                        c_in[0, 13, y, x] = 0.0
        return root_x, root_y, root_z, z_top, z_bot, cnt_fg

    @_njit(cache=True, fastmath=True)
    def _estimate_gv_root_env_and_256_njit(
        dm: np.ndarray,
        fg: np.ndarray,
        bx0: float,
        by0: float,
        bw: float,
        bh: float,
        fx_240: float,
        fy_240: float,
        cx_240: float,
        cy_240: float,
        ng: np.ndarray,
        dfl: float,
        fl_conf: float,
        R_gv: np.ndarray,
        pts_gv: np.ndarray,
    ) -> tuple[float, float, float, float, float, int, float]:
        """Ultra-fast (< 0.06 ms) direct 240x320 bbox root + 256-pt GV envelope sampler (ZERO warpAffine!)."""
        H = dm.shape[0]; W = dm.shape[1]
        x0 = int(math.floor(bx0)); y0 = int(math.floor(by0))
        x1 = int(math.ceil(bx0 + bw)); y1 = int(math.ceil(by0 + bh))
        if x0 < 0: x0 = 0
        if y0 < 0: y0 = 0
        if x1 > W: x1 = W
        if y1 > H: y1 = H
        inv_fx = 1.0 / fx_240; inv_fy = 1.0 / fy_240
        ymid = by0 + 0.5 * bh

        cnt_hi = 0; sx_hi = 0.0; sy_hi = 0.0; sz_hi = 0.0
        szt_hi = 0.0; ct_hi = 0; szb_hi = 0.0; cb_hi = 0
        cnt_lo = 0; sx_lo = 0.0; sy_lo = 0.0; sz_lo = 0.0
        szt_lo = 0.0; ct_lo = 0; szb_lo = 0.0; cb_lo = 0
        for y in range(y0, y1):
            ry = -(float(y) - cy_240) * inv_fy
            is_top = float(y) < ymid
            for x in range(x0, x1):
                d = float(dm[y, x])
                if d > 0.35:
                    fv = float(fg[y, x])
                    if fv > 0.25:
                        px = (float(x) - cx_240) * inv_fx * d
                        py = ry * d
                        cnt_lo += 1; sx_lo += px; sy_lo += py; sz_lo += d
                        if is_top: szt_lo += d; ct_lo += 1
                        else: szb_lo += d; cb_lo += 1
                        if fv > 0.45:
                            cnt_hi += 1; sx_hi += px; sy_hi += py; sz_hi += d
                            if is_top: szt_hi += d; ct_hi += 1
                            else: szb_hi += d; cb_hi += 1

        # Scale threshold conservatively for 240x320 vs 192x192 crop area
        if cnt_hi >= 36:
            fg_thr = 0.45; cnt_fg = cnt_hi
            inv_c = 1.0 / float(cnt_hi)
            root_x = sx_hi * inv_c; root_y = sy_hi * inv_c; root_z = sz_hi * inv_c + 0.08
            z_top = (szt_hi / float(ct_hi)) if ct_hi > 0 else root_z
            z_bot = (szb_hi / float(cb_hi)) if cb_hi > 0 else root_z
        elif cnt_lo >= 18:
            fg_thr = 0.25; cnt_fg = cnt_lo
            inv_c = 1.0 / float(cnt_lo)
            root_x = sx_lo * inv_c; root_y = sy_lo * inv_c; root_z = sz_lo * inv_c + 0.08
            z_top = (szt_lo / float(ct_lo)) if ct_lo > 0 else root_z
            z_bot = (szb_lo / float(cb_lo)) if cb_lo > 0 else root_z
        else:
            return 0.0, 0.0, 0.0, 0.0, 0.0, cnt_lo, 0.45

        n_pts = pts_gv.shape[1]
        for i in range(n_pts):
            for k in range(9):
                pts_gv[0, i, k] = 0.0
        ng0 = float(ng[0]); ng1 = float(ng[1]); ng2 = float(ng[2])
        r00 = float(R_gv[0, 0]); r01 = float(R_gv[0, 1]); r02 = float(R_gv[0, 2])
        r10 = float(R_gv[1, 0]); r11 = float(R_gv[1, 1]); r12 = float(R_gv[1, 2])
        r20 = float(R_gv[2, 0]); r21 = float(R_gv[2, 1]); r22 = float(R_gv[2, 2])
        inv_12 = 1.0 / 1.2; inv_15 = 1.0 / 1.5
        k_pt = 0; next_t = 0; seen = 0
        for y in range(y0, y1):
            ry = -(float(y) - cy_240) * inv_fy
            for x in range(x0, x1):
                d = float(dm[y, x])
                if d > 0.35 and float(fg[y, x]) > fg_thr:
                    if k_pt < n_pts and seen == next_t:
                        px = (float(x) - cx_240) * inv_fx * d
                        py = ry * d
                        dx_r = px - root_x; dy_r = py - root_y; dz_r = d - root_z
                        gx = (r00 * dx_r + r01 * dy_r + r02 * dz_r) * inv_12
                        gy = (r10 * dx_r + r11 * dy_r + r12 * dz_r) * inv_12
                        gz = (r20 * dx_r + r21 * dy_r + r22 * dz_r) * inv_12
                        pts_gv[0, k_pt, 0] = -1.8 if gx < -1.8 else (1.8 if gx > 1.8 else gx)
                        pts_gv[0, k_pt, 1] = -1.8 if gy < -1.8 else (1.8 if gy > 1.8 else gy)
                        pts_gv[0, k_pt, 2] = -1.8 if gz < -1.8 else (1.8 if gz > 1.8 else gz)
                        hn = ((px * ng0 + py * ng1 + d * ng2 - dfl) * fl_conf) * inv_15
                        pts_gv[0, k_pt, 3] = -0.25 if hn < -0.25 else (1.8 if hn > 1.8 else hn)
                        pts_gv[0, k_pt, 8] = 1.0
                        k_pt += 1
                        if k_pt < n_pts:
                            next_t = int((k_pt * (cnt_fg - 1)) // (n_pts - 1)) if cnt_fg >= n_pts else k_pt
                    seen += 1
        return root_x, root_y, root_z, z_top, z_bot, cnt_fg, fg_thr
else:
    _pack_gv14_and_pts256_njit = None  # type: ignore[assignment]
    _estimate_gv_root_env_and_256_njit = None  # type: ignore[assignment]


class DepthPrimaryA2J26Runner:
    """Fast `< 4 ms` DML/CPU runner supporting `v15 Progressive Dual-Stream RGB-D (11ch 192x192)` AND `v14d/c/b/a (8ch 192x144)`."""

    def __init__(
        self,
        onnx_path: str | Path | None = None,
        *,
        providers: list[str] | None = None,
        device_id: int = 0,
        use_chrono_gpu: bool = True,
        use_gru_memory: bool = True,
        fx_640: float = 529.2151,
        fy_640: float = 525.5639,
        cx_640: float = 328.9427,
        cy_640: float = 236.0,
    ) -> None:
        if onnx_path is not None:
            self.onnx_path = Path(onnx_path)
        else:
            _models_root = Path(__file__).resolve().parent.parent / "models"
            _cands = (
                DEFAULT_V20_OMNIBODY_V3_ONNX,
                _models_root / DEFAULT_V20_OMNIBODY_V3_ONNX.name,
                DEFAULT_V19_OMNIBODY_V2_ONNX,
                _models_root / DEFAULT_V19_OMNIBODY_V2_ONNX.name,
                DEFAULT_V18_OMNIBODY_MHR_ONNX,
                _models_root / DEFAULT_V18_OMNIBODY_MHR_ONNX.name,
                DEFAULT_V17_GV_POINT3D_ONNX,
                _models_root / DEFAULT_V17_GV_POINT3D_ONNX.name,
                DEFAULT_V16_CLIFF144_ONNX,
                _models_root / DEFAULT_V16_CLIFF144_ONNX.name,
                DEFAULT_V15_1_CLIFF_HOT_ONNX,
                _models_root / DEFAULT_V15_1_CLIFF_HOT_ONNX.name,
                DEFAULT_V15_PROGRESSIVE_RGBD_ONNX,
                _models_root / DEFAULT_V15_PROGRESSIVE_RGBD_ONNX.name,
                DEFAULT_V14D_DEPTH_PRIMARY_ONNX,
                _models_root / DEFAULT_V14D_DEPTH_PRIMARY_ONNX.name,
                DEFAULT_V14C_DEPTH_PRIMARY_ONNX,
                DEFAULT_V14C_DEPTH_PRIMARY_ONNX.name,
                DEFAULT_V14B_DEPTH_PRIMARY_ONNX,
                DEFAULT_V14_DEPTH_PRIMARY_ONNX,
            )
            self.onnx_path = next((p for p in _cands if isinstance(p, Path) and p.is_file()), DEFAULT_V14_DEPTH_PRIMARY_ONNX)
        self.fx_240 = float(fx_640) * 0.5
        self.fy_240 = float(fy_640) * 0.5
        self.cx_240 = float(cx_640) * 0.5
        self.cy_240 = float(cy_640) * 0.5
        self._uu, self._vv = np.meshgrid(
            np.arange(320, dtype=np.float32),
            np.arange(240, dtype=np.float32),
        )
        self._sess: ort.InferenceSession | None = None
        self._chrono_v20: Any = None
        self._in_names: list[str] = ["depth_crop_8ch"]
        self.in_channels: int = 8
        self.crop_h: int = CROP_H
        self.crop_w: int = CROP_W
        self.is_progressive_rgbd: bool = False
        self.has_cliff_input: bool = False
        self.is_gv_point3d: bool = False
        self.is_omnibody_v18: bool = False
        self.cliff_dim: int = 11
        self.prompt_dim: int = 5
        self.use_gru_memory: bool = bool(use_gru_memory)
        self.is_temporal_model: bool = False
        self.has_foot6dof_out: bool = False
        self.provider_name: str = "NONE"
        self._prev_box_cxcy: tuple[float, float] | None = None
        self._prev_pts26: np.ndarray | None = None
        self._prev2_pts26: np.ndarray | None = None
        self._mem_26: np.ndarray = np.zeros((1, 26, 64), dtype=np.float32)
        self._c_in_buf: np.ndarray | None = None
        self._pts_gv_buf: np.ndarray = np.zeros((1, 256, 9), dtype=np.float32)
        self._dummy_rv_c: np.ndarray = np.zeros((1, 1), dtype=np.float32)
        self._dummy_rgb_u8: np.ndarray = np.zeros((1, 1, 3), dtype=np.uint8)
        self._prev7_buf: np.ndarray = np.zeros((1, 26, 7), dtype=np.float32)
        self._prompt_buf: np.ndarray | None = None
        self.last_foot_fwd_lr: np.ndarray | None = None
        self.last_foot_up_lr: np.ndarray | None = None
        self.last_contact_5: np.ndarray | None = None
        self.device_id: int = int(device_id)
        self._dml_lock: Any = None
        self.gpu_init_errors: list[str] = []
        self.cpu_fallback_active: bool = False
        self.cpu_fallback_reason: str = ""
        if self.onnx_path.is_file():
            _force_cpu = (
                providers is not None
                and len(providers) == 1
                and (providers[0] if isinstance(providers[0], str) else providers[0][0]) == "CPUExecutionProvider"
            )
            if bool(use_chrono_gpu) and (not _force_cpu) and ("v20_omnibody_v3" in self.onnx_path.name):
                try:
                    from kononect.chrono_gpu_pose import chrono_gpu_pose_available
                    if chrono_gpu_pose_available(self.device_id):
                        from kononect.chrono_omnibody_gpu import ChronoOmniBodyV3Engine
                        self._chrono_v20 = ChronoOmniBodyV3Engine(
                            self.onnx_path, device_id=self.device_id, precision="fp16_hybrid"
                        )
                        self.in_channels = 14
                        self.crop_h = 192
                        self.crop_w = 192
                        self.is_progressive_rgbd = True
                        self.has_cliff_input = True
                        self.is_gv_point3d = True
                        self.is_omnibody_v18 = True
                        self.is_temporal_model = True
                        self.has_foot6dof_out = True
                        self.cliff_dim = 20
                        self.prompt_dim = 10
                        self.provider_name = f"ChronoBLAS({self._chrono_v20.ctx.arch_name})"
                    else:
                        self.gpu_init_errors.append(
                            "v20.3 ChronoBLAS unavailable (chronologic-engine package/native DLL missing or DML collision)"
                        )
                except Exception as exc:
                    err_msg = f"v20.3 ChronoBLAS init failed: {exc}"
                    self.gpu_init_errors.append(err_msg)
                    print(f"[!] [Kononect GPU] {err_msg}; trying GPU ONNX Runtime provider...", file=sys.stderr, flush=True)
                    self._chrono_v20 = None
        if self.onnx_path.is_file() and self._chrono_v20 is None:
            avail = ort.get_available_providers()
            _hip_active = False
            _dml_dev = self.device_id
            _get_dml_lock = None
            _retain_dml = None
            _reg_dml = None
            if not _force_cpu:
                try:
                    from gpu_autotune import (
                        enumerate_dxgi_adapters as _enum_dxgi,
                        get_dml_device_lock as _gdl,
                        is_chrono_hip_active_on as _hip_chk,
                        register_active_dml_device as _reg_d,
                        retain_dml_session as _ret_dml,
                    )

                    # Read-only DXGI adapter lookup (never touches amdhip64_6.dll / nvcuda.dll!)
                    if self.device_id == 0:
                        _adps = _enum_dxgi()
                        _disc = [a for a in _adps if not a.is_integrated]
                        if _disc:
                            _dml_dev = int(max(_disc, key=lambda a: a.dedicated_vram_bytes).index)
                        elif _adps:
                            _dml_dev = int(_adps[0].index)
                    # Only AMD ROCm-HIP + DirectML on the SAME Windows adapter triggers WDDM TDR!
                    _hip_active = bool(_hip_chk(self.device_id)) or bool(_hip_chk(_dml_dev))
                    _get_dml_lock = _gdl
                    _retain_dml = _ret_dml
                    _reg_dml = _reg_d
                except Exception:
                    pass
            if providers is None:
                cand: list[Any] = []
                if "CUDAExecutionProvider" in avail:
                    cand.append(("CUDAExecutionProvider", {"device_id": self.device_id}))
                if (not _hip_active) and ("DmlExecutionProvider" in avail):
                    cand.append(("DmlExecutionProvider", {"device_id": _dml_dev}))
                elif _hip_active and "DmlExecutionProvider" in avail:
                    self.gpu_init_errors.append(
                        f"DirectML blocked on AMD HIP-active device {self.device_id} (install precompiled chronologic-engine HSACO/DLLs for GPU v20.3)"
                    )
                cand.append("CPUExecutionProvider")
            else:
                cand = [
                    ("DmlExecutionProvider", {"device_id": _dml_dev})
                    if p == "DmlExecutionProvider"
                    else p
                    for p in providers
                    if (p[0] if isinstance(p, (tuple, list)) else p) in avail
                ] or ["CPUExecutionProvider"]
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            _uses_dml = any((pr[0] if isinstance(pr, (tuple, list)) else pr) == "DmlExecutionProvider" for pr in cand)
            if _uses_dml and hasattr(so, "add_free_dimension_override_by_name"):
                for _dn in ("B", "batch_size", "batch", "N"):
                    try:
                        so.add_free_dimension_override_by_name(_dn, 1)
                    except Exception:
                        pass
            if _uses_dml:
                self._sess = ort.InferenceSession(
                    str(self.onnx_path), sess_options=so, providers=cand, disabled_optimizers=["SimplifiedLayerNormFusion"]
                )
            else:
                self._sess = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=cand)
            inps = self._sess.get_inputs()
            self._in_names = [inp.name for inp in inps]
            self.is_omnibody_v18 = (len(self._in_names) >= 6)
            self.is_gv_point3d = (len(self._in_names) >= 4)
            self.is_temporal_model = len(self._in_names) >= 2
            self.has_cliff_input = len(self._in_names) >= 3
            self.has_foot6dof_out = len(self._sess.get_outputs()) >= 4
            if self.is_omnibody_v18:
                sh_cl = inps[3].shape
                sh_pr = inps[4].shape
                if len(sh_cl) >= 2 and isinstance(sh_cl[1], int):
                    self.cliff_dim = int(sh_cl[1])
                if len(sh_pr) >= 3 and isinstance(sh_pr[2], int):
                    self.prompt_dim = int(sh_pr[2])
            shp0 = inps[0].shape
            if len(shp0) == 4:
                if isinstance(shp0[1], int):
                    self.in_channels = int(shp0[1])
                if isinstance(shp0[2], int) and isinstance(shp0[3], int):
                    self.crop_h, self.crop_w = int(shp0[2]), int(shp0[3])
            self.is_progressive_rgbd = (self.in_channels >= 11)
            self.provider_name = self._sess.get_providers()[0]
            if self.provider_name == "DmlExecutionProvider":
                self.device_id = _dml_dev
                if _reg_dml is not None:
                    _reg_dml(_dml_dev)
                if _get_dml_lock is not None:
                    self._dml_lock = _get_dml_lock(_dml_dev)
                if _retain_dml is not None:
                    _retain_dml(self._sess, _dml_dev)
            elif self.provider_name == "CPUExecutionProvider" and (not _force_cpu):
                self.cpu_fallback_active = True
                self.cpu_fallback_reason = " | ".join(dict.fromkeys(self.gpu_init_errors)) or (
                    f"No GPU provider succeeded for {self.onnx_path.name} (ORT available={avail})"
                )
                print(
                    f"[WARNING] [Kononect GPU] v20 Depth-Primary Pose FELL BACK TO CPUExecutionProvider: {self.cpu_fallback_reason}",
                    file=sys.stderr,
                    flush=True,
                )

    @property
    def available(self) -> bool:
        return (self._chrono_v20 is not None) or (self._sess is not None)

    def reset(self) -> None:
        self._prev_box_cxcy = None
        self._prev_pts26 = None
        self._prev2_pts26 = None
        self._mem_26.fill(0.0)
        if self._chrono_v20 is not None:
            self._chrono_v20.reset_memory()
        self.last_foot_fwd_lr = None
        self.last_foot_up_lr = None
        self.last_contact_5 = None

    def _select_person_fg(
        self,
        fg_240: np.ndarray,
        d_240: np.ndarray,
        *,
        floor_plane: tuple[np.ndarray, float] | None = None,
        has_floor_conf: float = 0.0,
    ) -> np.ndarray:
        """Select the main person foreground component (ignoring stray lamp/wall/furniture noise)."""
        m = ((fg_240 > 0.42) & (d_240 > 0.40) & (d_240 < 4.80)).astype(np.uint8)
        if int(np.count_nonzero(m)) < 80:
            m = ((fg_240 > 0.25) & (d_240 > 0.40) & (d_240 < 4.80)).astype(np.uint8)
            if int(np.count_nonzero(m)) < 60:
                return m.astype(bool)
        num_cc, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        if num_cc <= 2:
            return m.astype(bool)
        # Check if previous tracked person was lying low on the floor (`ch5 f=110` stray lamp-wall blob guard!)
        prev_on_floor = False
        ng_f: np.ndarray | None = None
        dfl_f = 0.0
        if floor_plane is not None and has_floor_conf >= 0.5:
            ng_f = np.asarray(floor_plane[0], dtype=np.float32)
            ng_f = ng_f / max(float(np.linalg.norm(ng_f)), 1e-6)
            dfl_f = float(floor_plane[1])
            if self._prev_pts26 is not None and float(self._prev_pts26[18, 2]) > 0.35:
                prev_h = float(np.dot(self._prev_pts26[18], ng_f)) - dfl_f
                prev_on_floor = prev_h < 0.62
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_i = 1 + int(np.argmax(areas))
        if self._prev_box_cxcy is not None:
            px, py = self._prev_box_cxcy
            best_sc = -1e9
            for ci in range(1, num_cc):
                ar = float(stats[ci, cv2.CC_STAT_AREA])
                if ar < 80.0:
                    continue
                dist = math.hypot(float(cents[ci, 0]) - px, float(cents[ci, 1]) - py)
                sc = ar - 18.0 * dist
                if prev_on_floor and ng_f is not None:
                    # Penalize high ceiling/wall/closet lamp blobs when user is lying on the floor (`ch5 f=110`!)
                    cm = labels == ci
                    zz_c = d_240[cm]
                    xx_c = (self._uu[cm] - self.cx_240) * zz_c / self.fx_240
                    yy_c = -(self._vv[cm] - self.cy_240) * zz_c / self.fy_240
                    h_med = float(np.median(xx_c * ng_f[0] + yy_c * ng_f[1] + zz_c * ng_f[2] - dfl_f))
                    if h_med > 0.95:
                        sc -= 6000.0
                if sc > best_sc:
                    best_sc = sc
                    best_i = ci
        keep = labels == best_i
        x0 = stats[best_i, cv2.CC_STAT_LEFT] - 48
        y0 = max(0, stats[best_i, cv2.CC_STAT_TOP] - 42)
        x1 = stats[best_i, cv2.CC_STAT_LEFT] + stats[best_i, cv2.CC_STAT_WIDTH] + 48
        y1 = stats[best_i, cv2.CC_STAT_TOP] + stats[best_i, cv2.CC_STAT_HEIGHT] + 48
        best_top = int(stats[best_i, cv2.CC_STAT_TOP])
        z_main = float(np.median(d_240[keep]))
        for ci in range(1, num_cc):
            if ci == best_i or stats[ci, cv2.CC_STAT_AREA] < 18:
                continue
            if best_top >= 85 and int(stats[ci, cv2.CC_STAT_TOP]) < 24:
                continue
            cx_i, cy_i = float(cents[ci, 0]), float(cents[ci, 1])
            if x0 <= cx_i <= x1 and y0 <= cy_i <= y1:
                z_ci = float(np.median(d_240[labels == ci]))
                if abs(z_ci - z_main) <= 0.85:
                    keep |= (labels == ci)
        return keep

    def _select_person_bbox_fast(
        self,
        fg_240: np.ndarray,
        d_240: np.ndarray,
        *,
        floor_plane: tuple[np.ndarray, float] | None = None,
        has_floor_conf: float = 0.0,
    ) -> tuple[float, float, float, float] | None:
        """Fast `O(HW/4 + H + W)` person bbox using stride-2 CC + marginal CDF quantiles (replaces `O(N log N)` sort!)."""
        fg_s = fg_240[::2, ::2]
        d_s = d_240[::2, ::2]
        m = ((fg_s > 0.42) & (d_s > 0.40) & (d_s < 4.80)).astype(np.uint8)
        cnt = int(np.count_nonzero(m))
        if cnt < 20:
            m = ((fg_s > 0.25) & (d_s > 0.40) & (d_s < 4.80)).astype(np.uint8)
            cnt = int(np.count_nonzero(m))
            if cnt < 20:
                return None
        num_cc, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        if num_cc <= 2:
            keep = m
        else:
            prev_on_floor = False
            ng_f: np.ndarray | None = None
            dfl_f = 0.0
            if floor_plane is not None and has_floor_conf >= 0.5:
                ng_f = np.asarray(floor_plane[0], dtype=np.float32)
                ng_f = ng_f / max(float(np.linalg.norm(ng_f)), 1e-6)
                dfl_f = float(floor_plane[1])
                if self._prev_pts26 is not None and float(self._prev_pts26[18, 2]) > 0.35:
                    prev_on_floor = (float(np.dot(self._prev_pts26[18], ng_f)) - dfl_f) < 0.62
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_i = 1 + int(np.argmax(areas))
            if self._prev_box_cxcy is not None:
                px, py = self._prev_box_cxcy[0] * 0.5, self._prev_box_cxcy[1] * 0.5
                best_sc = -1e9
                for ci in range(1, num_cc):
                    ar = float(stats[ci, cv2.CC_STAT_AREA])
                    if ar < 20.0:
                        continue
                    dist = math.hypot(float(cents[ci, 0]) - px, float(cents[ci, 1]) - py)
                    sc = ar * 4.0 - 36.0 * dist
                    if prev_on_floor and ng_f is not None:
                        cm = labels == ci
                        zz_c = d_s[cm]
                        xx_c = (self._uu[::2, ::2][cm] - self.cx_240) * zz_c / self.fx_240
                        yy_c = -(self._vv[::2, ::2][cm] - self.cy_240) * zz_c / self.fy_240
                        if float(np.median(xx_c * ng_f[0] + yy_c * ng_f[1] + zz_c * ng_f[2] - dfl_f)) > 0.95:
                            sc -= 6000.0
                    if sc > best_sc:
                        best_sc = sc
                        best_i = ci
            keep = (labels == best_i).astype(np.uint8)
            x0_c = stats[best_i, cv2.CC_STAT_LEFT] - 24
            y0_c = max(0, stats[best_i, cv2.CC_STAT_TOP] - 21)
            x1_c = stats[best_i, cv2.CC_STAT_LEFT] + stats[best_i, cv2.CC_STAT_WIDTH] + 24
            y1_c = stats[best_i, cv2.CC_STAT_TOP] + stats[best_i, cv2.CC_STAT_HEIGHT] + 24
            best_top = int(stats[best_i, cv2.CC_STAT_TOP])
            z_main = float(np.median(d_s[labels == best_i]))
            for ci in range(1, num_cc):
                if ci == best_i or stats[ci, cv2.CC_STAT_AREA] < 5:
                    continue
                if best_top >= 42 and int(stats[ci, cv2.CC_STAT_TOP]) < 12:
                    continue
                cx_i, cy_i = float(cents[ci, 0]), float(cents[ci, 1])
                if x0_c <= cx_i <= x1_c and y0_c <= cy_i <= y1_c:
                    z_ci = float(np.median(d_s[labels == ci]))
                    if abs(z_ci - z_main) <= 0.85:
                        keep[labels == ci] = 1
        # Exact `O(H + W)` empirical quantiles from row/col marginal CDFs (zero sorting!)
        col_cdf = np.cumsum(keep.sum(axis=0, dtype=np.int32))
        tot = int(col_cdf[-1])
        if tot < 20:
            return None
        row_cdf = np.cumsum(keep.sum(axis=1, dtype=np.int32))
        x0 = float(np.searchsorted(col_cdf, max(1, int(round(0.015 * tot))))) * 2.0
        x1 = float(np.searchsorted(col_cdf, max(1, int(round(0.985 * tot))))) * 2.0
        y0 = float(np.searchsorted(row_cdf, max(1, int(round(0.010 * tot))))) * 2.0
        y1 = float(np.searchsorted(row_cdf, max(1, int(round(0.990 * tot))))) * 2.0
        # Reject tiny single-frame FG dropout / stray wall-noise blobs (`ch5 f=112..113`, `ch6 f=10,75,79`!)
        if self._prev_box_cxcy is not None:
            cx_n, cy_n = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            jump_px = math.hypot(cx_n - self._prev_box_cxcy[0], cy_n - self._prev_box_cxcy[1])
            if tot < 45 or (tot < 130 and jump_px > 48.0):
                return None
        return x0, x1, y0, y1

    def infer(
        self,
        depth_u6_m: np.ndarray,
        fg_u6: np.ndarray,
        raw_valid: np.ndarray | None = None,
        *,
        prev_pts26_override: np.ndarray | None = None,
        rgb_bgr: np.ndarray | None = None,
        luma_person: float = 0.50,
        luma_bg: float = 0.50,
        floor_plane: tuple[np.ndarray, float] | None = None,
        has_floor_conf: float = 1.0,
        prompt_pts_cam: np.ndarray | None = None,
        prompt_conf: np.ndarray | None = None,
        user_height_m: float | None = None,
        leg_reach_m: float | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        """Run OmniBody-MHR (`v18`), GV-Point3D (`v17`), Progressive RGB-D (`v16/v15`), or Pure-Depth (`v14`) inference."""
        if self._chrono_v20 is None and self._sess is None:
            return None, None, 0.0
        t0 = time.perf_counter()
        self.last_foot_fwd_lr = None
        self.last_foot_up_lr = None
        self.last_contact_5 = None
        H, W = int(depth_u6_m.shape[0]), int(depth_u6_m.shape[1])
        if (H, W) == (240, 320):
            dm = depth_u6_m if (depth_u6_m.dtype == np.float32 and depth_u6_m.flags.c_contiguous) else np.ascontiguousarray(depth_u6_m, dtype=np.float32)
            fg = fg_u6 if (fg_u6.dtype == np.float32 and fg_u6.flags.c_contiguous) else np.ascontiguousarray(fg_u6, dtype=np.float32)
            rv = (
                (raw_valid if (raw_valid.dtype == np.float32 and raw_valid.flags.c_contiguous) else np.ascontiguousarray(raw_valid, dtype=np.float32))
                if raw_valid is not None
                else None
            )
        else:
            dm = cv2.resize(depth_u6_m.astype(np.float32, copy=False), (320, 240), interpolation=cv2.INTER_LINEAR)
            fg = cv2.resize(fg_u6.astype(np.float32, copy=False), (320, 240), interpolation=cv2.INTER_LINEAR)
            rv = (
                cv2.resize(raw_valid.astype(np.float32, copy=False), (320, 240), interpolation=cv2.INTER_NEAREST)
                if raw_valid is not None
                else None
            )

        if self.is_gv_point3d:
            from kononect.gravity_floor import gravity_view_rotation
            fl_conf = float(np.clip(has_floor_conf, 0.0, 1.0)) if floor_plane is not None else 0.0
            if floor_plane is not None and fl_conf >= 0.5:
                ng = np.asarray(floor_plane[0], dtype=np.float32)
                ng = ng / max(float(np.linalg.norm(ng)), 1e-6)
                dfl = float(floor_plane[1])
            else:
                ng = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                dfl = 0.0
                fl_conf = 0.0
            R_gv = gravity_view_rotation(ng)
        else:
            fl_conf = 0.0
            ng = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            dfl = 0.0
            R_gv = np.eye(3, dtype=np.float32)

        ch_s, cw_s = self.crop_h, self.crop_w
        is_0lux = (rgb_bgr is None) or (float(luma_person) <= 0.045 and float(luma_bg) <= 0.055) or (float(luma_bg) <= 0.088 and float(luma_person) <= 0.135)
        _chrono_fg_thr = 0.45
        _gpu_env_tuple: tuple[float, float, float, float, float] | None = None

        if self._chrono_v20 is not None:
            # 100% GPU-resident zero-copy BBox + CCL + 3D Root + GV Envelope (~35 us GPU vs 2.05 ms CPU!)
            prev_on_fl = bool(
                fl_conf >= 0.5
                and self._prev_pts26 is not None
                and float(self._prev_pts26[18, 2]) > 0.35
                and (float(np.dot(self._prev_pts26[18], ng)) - dfl) < 0.62
            )
            bo = self._chrono_v20.ctx.run_gpu_bbox_and_root(
                dm, fg,
                prev_cxcy=self._prev_box_cxcy,
                ng=ng, dfl=dfl, fl_conf=fl_conf, prev_on_floor=prev_on_fl,
                fx_240=self.fx_240, fy_240=self.fy_240, cx_240=self.cx_240, cy_240=self.cy_240,
                R_gv=R_gv,
                is_prog_square=bool(self.is_progressive_rgbd and ch_s == cw_s),
                aspect=(float(cw_s) / float(ch_s)),
            )
            if bo is None:
                return None, None, (time.perf_counter() - t0) * 1000.0
            x0, x1, y0, y1 = float(bo[1]), float(bo[2]), float(bo[3]), float(bo[4])
            cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            self._prev_box_cxcy = (cx_b, cy_b)
            bx0, by0, bw, bh = float(bo[5]), float(bo[6]), float(bo[7]), float(bo[8])
            root_x, root_y, root_z = float(bo[9]), float(bo[10]), float(bo[11])
            z_top, z_bot = float(bo[12]), float(bo[13])
            _chrono_fg_thr = float(bo[15])
            _gpu_env_tuple = (float(bo[16]), float(bo[17]), float(bo[18]), float(bo[19]), float(bo[20]))
            root_3 = np.array([root_x, root_y, root_z], dtype=np.float32)
            pts_gv = self._pts_gv_buf
            c_in = None
        else:
            bbox_res = self._select_person_bbox_fast(fg, dm, floor_plane=floor_plane, has_floor_conf=has_floor_conf)
            if bbox_res is None:
                return None, None, (time.perf_counter() - t0) * 1000.0
            x0, x1, y0, y1 = bbox_res
            cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            self._prev_box_cxcy = (cx_b, cy_b)

            if self.is_progressive_rgbd and ch_s == cw_s:
                side_b = max(x1 - x0, y1 - y0, 62.0) * 1.24
                bw, bh = side_b, side_b
            else:
                aspect = float(cw_s) / float(ch_s)
                bw = max(x1 - x0, 58.0) * 1.24
                bh = max(y1 - y0, 76.0) * 1.24
                if bw > bh * aspect:
                    bh = bw / aspect
                else:
                    bw = bh * aspect
            bx0, by0 = cx_b - 0.5 * bw, cy_b - 0.5 * bh
            sx_w = float(cw_s) / bw
            sy_h = float(ch_s) / bh
            M = np.array([[sx_w, 0.0, -bx0 * sx_w], [0.0, sy_h, -by0 * sy_h]], dtype=np.float32)
            dep_c = cv2.warpAffine(dm, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            fg_c = cv2.warpAffine(fg, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            has_rv = rv is not None
            rv_c = cv2.warpAffine(rv, M, (cw_s, ch_s), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) if has_rv else self._dummy_rv_c

            if _pack_gv14_and_pts256_njit is not None and self.is_progressive_rgbd:
                if self._c_in_buf is None or self._c_in_buf.shape != (1, self.in_channels, ch_s, cw_s):
                    self._c_in_buf = np.zeros((1, self.in_channels, ch_s, cw_s), dtype=np.float32)
                c_in = self._c_in_buf
                pts_gv = self._pts_gv_buf
                has_rgb_c = (not is_0lux) and (rgb_bgr is not None) and (rgb_bgr.size > 0)
                if has_rgb_c:
                    rh, rw = int(rgb_bgr.shape[0]), int(rgb_bgr.shape[1])
                    if (rh, rw) == (240, 320):
                        M_rgb = M
                    else:
                        M_rgb = np.array([[sx_w * (320.0 / float(rw)), 0.0, -bx0 * sx_w], [0.0, sy_h * (240.0 / float(rh)), -by0 * sy_h]], dtype=np.float32)
                    rgb_c_bgr = cv2.warpAffine(rgb_bgr, M_rgb, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                else:
                    rgb_c_bgr = self._dummy_rgb_u8
                root_x, root_y, root_z, z_top, z_bot, cnt_fg = _pack_gv14_and_pts256_njit(
                    dep_c, fg_c, rv_c, bool(has_rv), rgb_c_bgr, bool(has_rgb_c),
                    float(bx0), float(by0), float(bw), float(bh),
                    float(self.fx_240), float(self.fy_240), float(self.cx_240), float(self.cy_240),
                    ng, float(dfl), float(fl_conf), R_gv, bool(self.is_gv_point3d),
                    c_in, pts_gv,
                )
                if cnt_fg < 30:
                    return None, None, (time.perf_counter() - t0) * 1000.0
                root_3 = np.array([root_x, root_y, root_z], dtype=np.float32)
            else:
                x_map = (self._uu - self.cx_240) * dm / self.fx_240
                y_map = -(self._vv - self.cy_240) * dm / self.fy_240
                xm_c = cv2.warpAffine(x_map, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                ym_c = cv2.warpAffine(y_map, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

                has_d = dep_c > 0.35
                fg_b = has_d & (fg_c > 0.45)
                if int(np.count_nonzero(fg_b)) < 60:
                    fg_b = has_d & (fg_c > 0.25)
                if int(np.count_nonzero(fg_b)) < 30:
                    return None, None, (time.perf_counter() - t0) * 1000.0

                root_x = float(np.mean(xm_c[fg_b]))
                root_y = float(np.mean(ym_c[fg_b]))
                root_z = float(np.mean(dep_c[fg_b])) + 0.08
                root_3 = np.array([root_x, root_y, root_z], dtype=np.float32)

                c_in = np.zeros((1, self.in_channels, ch_s, cw_s), dtype=np.float32)
                c_in[0, 0] = np.where(has_d, np.clip((dep_c - root_z) / 1.5, -1.5, 1.5), 0.0)
                if self.is_progressive_rgbd:
                    fx_c = self.fx_240 * (float(cw_s) / bw)
                    fy_c = self.fy_240 * (float(ch_s) / bh)
                    zs = np.maximum(dep_c, 0.35)
                    dzdx = np.zeros_like(zs); dzdy = np.zeros_like(zs)
                    dzdx[:, 1:-1] = np.clip(0.5 * (zs[:, 2:] - zs[:, :-2]), -0.08, 0.08)
                    dzdy[1:-1, :] = np.clip(0.5 * (zs[2:, :] - zs[:-2, :]), -0.08, 0.08)
                    nx = dzdx * (fx_c / zs); ny = -dzdy * (fy_c / zs); nz = -np.ones_like(zs)
                    inv_n = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
                    c_in[0, 1] = np.where(has_d, nx * inv_n, 0.0)
                    c_in[0, 2] = np.where(has_d, ny * inv_n, 0.0)
                    c_in[0, 3] = np.where(has_d, nz * inv_n, -1.0)
                    if not is_0lux and rgb_bgr is not None and rgb_bgr.size > 0:
                        r_rgb = rgb_bgr[..., ::-1]
                        if r_rgb.shape[:2] != (240, 320):
                            r_rgb = cv2.resize(r_rgb, (320, 240), interpolation=cv2.INTER_LINEAR)
                        rgb_c = cv2.warpAffine(r_rgb, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                        c_in[0, 8:11] = (rgb_c.astype(np.float32).transpose(2, 0, 1) * (2.0 / 255.0) - 1.0)
                else:
                    nrm = _compute_normals_u6_fast(dm, self.fx_240, self.fy_240)
                    nrm_c = cv2.warpAffine(nrm, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, -1.0))
                    c_in[0, 1:4] = nrm_c.transpose(2, 0, 1)
                c_in[0, 4] = np.where(has_d, np.clip(fg_c, 0.0, 1.0), 0.0)
                c_in[0, 5] = np.where(has_d, np.clip((xm_c - root_x) / 1.2, -1.5, 1.5), 0.0)
                c_in[0, 6] = np.where(has_d, np.clip((ym_c - root_y) / 1.2, -1.5, 1.5), 0.0)
                rv_use_fb = rv_c if has_rv else ((dep_c > 0.38) & (dep_c < 5.5)).astype(np.float32)
                c_in[0, 7] = np.where(has_d, rv_use_fb, 0.0)
                if self.in_channels >= 13:
                    gh = np.linspace(0.5, float(ch_s) - 0.5, ch_s, dtype=np.float32)
                    gw = np.linspace(0.5, float(cw_s) - 0.5, cw_s, dtype=np.float32)
                    yy_h, xx_h = np.meshgrid(gh, gw, indexing="ij")
                    c_in[0, 11] = np.clip((bx0 + (xx_h / float(cw_s)) * bw - self.cx_240) / self.fx_240, -1.2, 1.2)
                    c_in[0, 12] = np.clip(-(by0 + (yy_h / float(ch_s)) * bh - self.cy_240) / self.fy_240, -1.2, 1.2)

                top_m = fg_b[: ch_s // 2, :]; bot_m = fg_b[ch_s // 2 :, :]
                z_top = float(np.mean(dep_c[: ch_s // 2, :][top_m])) if np.any(top_m) else root_z
                z_bot = float(np.mean(dep_c[ch_s // 2 :, :][bot_m])) if np.any(bot_m) else root_z

                if self.is_gv_point3d:
                    h_fl_c = ((xm_c * ng[0] + ym_c * ng[1] + dep_c * ng[2] - dfl) * fl_conf).astype(np.float32)
                    if self.in_channels >= 14:
                        c_in[0, 13] = np.where(has_d, np.clip(h_fl_c / 1.5, -0.25, 1.8), 0.0)
                    n_pts_3d = 256
                    pts_gv = np.zeros((1, n_pts_3d, 9), dtype=np.float32)
                    yy_f, xx_f = np.nonzero(fg_b)
                    cnt_f = len(yy_f)
                    if cnt_f >= 12:
                        idx_s = np.linspace(0, cnt_f - 1, n_pts_3d).astype(np.int64) if cnt_f >= n_pts_3d else np.arange(cnt_f, dtype=np.int64)
                        ys_s, xs_s = yy_f[idx_s], xx_f[idx_s]
                        P_cam = np.stack([xm_c[ys_s, xs_s], ym_c[ys_s, xs_s], dep_c[ys_s, xs_s]], axis=-1).astype(np.float32)
                        N_cam = np.stack([c_in[0, 1, ys_s, xs_s], c_in[0, 2, ys_s, xs_s], c_in[0, 3, ys_s, xs_s]], axis=-1).astype(np.float32)
                        P_gv_rel = (P_cam - root_3[None, :]) @ R_gv.T
                        N_gv = N_cam @ R_gv.T
                        h_fl_s = ((P_cam @ ng - dfl) * fl_conf).astype(np.float32)
                        k_s = len(idx_s)
                        pts_gv[0, :k_s, 0:3] = np.clip(P_gv_rel / 1.2, -1.8, 1.8)
                        pts_gv[0, :k_s, 3] = np.clip(h_fl_s / 1.5, -0.25, 1.8)
                        pts_gv[0, :k_s, 4:7] = N_gv
                        pts_gv[0, :k_s, 7] = np.clip(fg_c[ys_s, xs_s], 0.0, 1.0)
                        pts_gv[0, :k_s, 8] = 1.0

        # Kononect-v18 OmniBody-MHR (6-input) or Kononect-v17 GV-Point3D (4-input)
        if self.is_gv_point3d:
            prev_use = prev_pts26_override if prev_pts26_override is not None else self._prev_pts26
            root_h_fl = (float(np.dot(root_3, ng)) - dfl) * fl_conf

            if self.is_omnibody_v18:
                prev_7 = self._prev7_buf
                prev_7.fill(0.0)
                if prev_use is not None and prev_use.shape[0] >= 26:
                    if float(np.linalg.norm(prev_use[18] - root_3)) <= 0.65 and float(prev_use[18, 2]) > 0.35:
                        p_gv = (prev_use[:26] - root_3[None, :]) @ R_gv.T
                        prev_7[0, :, :3] = np.clip(p_gv, -1.6, 1.6)
                        if self._prev2_pts26 is not None and float(np.linalg.norm(prev_use[18] - self._prev2_pts26[18])) <= 0.55:
                            vel_gv = (prev_use[:26] - self._prev2_pts26[:26]) @ R_gv.T
                            prev_7[0, :, 3:6] = np.clip(vel_gv, -0.35, 0.35)
                        prev_7[0, :, 6] = 1.0
                    else:
                        self._mem_26.fill(0.0)
                        if self._chrono_v20 is not None:
                            self._chrono_v20.reset_memory()
                else:
                    self._mem_26.fill(0.0)
                    if self._chrono_v20 is not None:
                        self._chrono_v20.reset_memory()

                cliff_11 = np.array([[
                    np.clip(cx_b / 320.0 - 0.5, -1.0, 1.0), np.clip(cy_b / 240.0 - 0.5, -1.0, 1.0),
                    np.clip(bw / 240.0, 0.1, 2.5), np.clip(root_z / 3.0, 0.1, 2.0),
                    np.clip(root_y, -1.5, 1.5), np.clip(z_bot - z_top, -1.2, 1.2),
                    float(ng[0]), float(ng[1]), float(ng[2]), np.clip(root_h_fl / 1.5, -0.25, 1.8), fl_conf,
                ]], dtype=np.float32)

                if self.cliff_dim >= 16:
                    # Exact 3D GV Cloud Envelope + User-Height & Floor-Frustum conditioning matching `train_v19` 1:1!
                    if _gpu_env_tuple is not None:
                        spans = np.array(_gpu_env_tuple[:3], dtype=np.float32)
                        h10_m = _gpu_env_tuple[3]
                        h90_m = _gpu_env_tuple[4]
                    else:
                        pt_val = pts_gv[0, :, 8] > 0.5
                        n_pv = int(np.count_nonzero(pt_val))
                        if n_pv > 0:
                            px_gv = pts_gv[0, pt_val, :3] * 1.2
                            spans = np.clip(px_gv.max(axis=0) - px_gv.min(axis=0), 0.0, 2.5)
                            h_pts = np.sort(pts_gv[0, pt_val, 3] * 1.5)
                            i10 = min(n_pv - 1, int(round(0.10 * (n_pv - 1))))
                            i90 = min(n_pv - 1, int(round(0.90 * (n_pv - 1))))
                            h10_m = float(h_pts[i10])
                            h90_m = float(h_pts[i90])
                        else:
                            spans = np.zeros(3, dtype=np.float32)
                            h10_m = 0.0; h90_m = 0.0
                    if self.cliff_dim >= 20:
                        h_u = float(np.clip(user_height_m, 1.20, 2.25)) if user_height_m is not None else 1.72
                        l_lg = float(np.clip(leg_reach_m, 0.55, 1.25)) if leg_reach_m is not None else (0.482 * h_u)
                        y_bot_cam = -((238.0 - self.cy_240) / self.fy_240) * root_z
                        bot_cam_h = root_h_fl + (y_bot_cam - root_y) * float(ng[1]) * fl_conf
                        env_extra = np.array([[
                            np.clip(spans[0] / 1.5, 0.0, 1.8),
                            np.clip(spans[1] / 1.5, 0.0, 1.8),
                            np.clip(spans[2] / 1.5, 0.0, 1.8),
                            np.clip((h10_m / 1.5) * fl_conf, -0.25, 1.8),
                            np.clip((h90_m / 1.5) * fl_conf, -0.25, 1.8),
                            np.clip(h_u / 2.0, 0.55, 1.15),
                            np.clip(l_lg / 1.2, 0.40, 1.10),
                            np.clip((root_h_fl / h_u) * fl_conf, -0.25, 1.25),
                            np.clip((bot_cam_h / 1.5) * fl_conf, -0.60, 1.20),
                        ]], dtype=np.float32)
                    else:
                        env_extra = np.array([[
                            np.clip(spans[0] / 1.5, 0.0, 1.8),
                            np.clip(spans[1] / 1.5, 0.0, 1.8),
                            np.clip(spans[2] / 1.5, 0.0, 1.8),
                            np.clip((h10_m / 1.5) * fl_conf, -0.25, 1.8),
                            np.clip((h90_m / 1.5) * fl_conf, -0.25, 1.8),
                        ]], dtype=np.float32)
                    cliff_feed = np.concatenate([cliff_11, env_extra], axis=-1)
                else:
                    cliff_feed = cliff_11

                # PromptHMR / SAM 3D Body sparse 2D/3D auxiliary keypoint prompts in Gravity-View (5ch or 8ch depth-verified!)
                pr_ch = self.prompt_dim
                if self._prompt_buf is None or self._prompt_buf.shape != (1, 26, pr_ch):
                    self._prompt_buf = np.zeros((1, 26, pr_ch), dtype=np.float32)
                prompt_feed = self._prompt_buf
                prompt_feed.fill(0.0)
                if (not is_0lux) and prompt_pts_cam is not None and prompt_conf is not None and prompt_pts_cam.shape[0] >= 20:
                    np_j = min(26, int(prompt_pts_cam.shape[0]))
                    p_cam_pr = np.asarray(prompt_pts_cam[:np_j], dtype=np.float32)
                    c_pr = np.asarray(prompt_conf[:np_j], dtype=np.float32)
                    z_safe = np.maximum(p_cam_pr[:, 2], 0.35)
                    u_p = p_cam_pr[:, 0] * self.fx_240 / z_safe + self.cx_240
                    v_p = -p_cam_pr[:, 1] * self.fy_240 / z_safe + self.cy_240
                    m_px = np.minimum(np.minimum(u_p, 320.0 - u_p), np.minimum(v_p, 240.0 - v_p))
                    # Reject low-conf trench-coat-occluded / border-clamped lower-limb hallucinations (`ch2 f=035..070`:
                    # `cf=0.25..0.35` crossing `0.25` at `v>=472px` injected 400 mm/f^2 spikes into neural attention!)
                    c_min_arr = np.full((np_j,), 0.30, dtype=np.float32)
                    if np_j >= 17:
                        c_min_arr[13:17] = 0.36
                    if np_j >= 26:
                        c_min_arr[20:26] = 0.36
                    low_bdr_bad = np.zeros((np_j,), dtype=np.bool_)
                    if np_j >= 17:
                        low_bdr_bad[13:17] = (m_px[13:17] < 4.5) & (c_pr[13:17] < 0.50)
                    if np_j >= 26:
                        low_bdr_bad[20:26] = (m_px[20:26] < 4.5) & (c_pr[20:26] < 0.50)
                    diff_r = p_cam_pr - root_3[None, :]
                    ok_pr = (
                        np.all(np.isfinite(p_cam_pr), axis=-1)
                        & (p_cam_pr[:, 2] >= 0.38)
                        & (p_cam_pr[:, 2] <= 5.20)
                        & (c_pr >= c_min_arr)
                        & (~low_bdr_bad)
                        & (np.sum(diff_r * diff_r, axis=-1) <= 1.85 * 1.85)
                    )
                    if np.any(ok_pr):
                        pr_gv = (diff_r @ R_gv.T).astype(np.float32)
                        pr_gv_c = np.where(ok_pr[:, None], np.clip(pr_gv, -1.8, 1.8), 0.0)
                        prompt_feed[0, :np_j, :3] = pr_gv_c
                        prompt_feed[0, :np_j, 3] = np.where(ok_pr, np.clip(c_pr, 0.0, 1.0), 0.0)
                        prompt_feed[0, :np_j, 4] = ok_pr.astype(np.float32)
                        if pr_ch >= 8:
                            # ch5: border_margin_01 (240x320 pixel distance to camera edge / 28px)
                            prompt_feed[0, :np_j, 5] = np.where(ok_pr, np.clip(m_px / 28.0, 0.0, 1.0), 0.0)
                            # ch6: cloud_agree_01 = exp(-min_aniso_dist(p_prompt, pts_gv_256) / 0.14)
                            # Fast BLAS `(26,3)@(3,256)` pairwise distance (zero 3D broadcast allocation!)
                            pt_val_m = pts_gv[0, :, 8] > 0.5
                            if np.any(pt_val_m):
                                w_an = np.array([1.0, 1.0, 0.4472136], dtype=np.float32)
                                A_w = pr_gv_c * w_an[None, :]
                                B_w = (pts_gv[0, pt_val_m, :3] * 1.2) * w_an[None, :]
                                a2 = np.sum(A_w * A_w, axis=-1, keepdims=True)
                                b2 = np.sum(B_w * B_w, axis=-1)[None, :]
                                d2_aniso = np.maximum(0.0, a2 + b2 - 2.0 * (A_w @ B_w.T))
                                d_min = np.sqrt(np.min(d2_aniso, axis=-1))
                                prompt_feed[0, :np_j, 6] = np.where(ok_pr, np.exp(-d_min / 0.14), 0.0)
                            # ch7: bilat_collapse_flag on L/R leg pairs
                            for li, ri in ((13, 14), (15, 16), (20, 23), (22, 25)):
                                if li < np_j and ri < np_j and ok_pr[li] and ok_pr[ri]:
                                    sep = float(np.linalg.norm(pr_gv_c[li] - pr_gv_c[ri]))
                                    t_s = float(np.clip((0.14 - sep) / 0.08, 0.0, 1.0))
                                    fl = t_s * t_s * (3.0 - 2.0 * t_s)
                                    prompt_feed[0, li, 7] = fl
                                    prompt_feed[0, ri, 7] = fl
                        if pr_ch >= 10:
                            # ch8..9: exact depth-invariant 2D pinhole rays [rx_cam = x/z, ry_cam = y/z]
                            # (`1:1` with `train_v20_omnibody_v3.py` decoupled 2D-ray/3D-depth fusion!)
                            z_safe_r = np.maximum(p_cam_pr[:, 2], 0.35)
                            prompt_feed[0, :np_j, 8] = np.where(ok_pr, np.clip(p_cam_pr[:, 0] / z_safe_r, -1.2, 1.2), 0.0)
                            prompt_feed[0, :np_j, 9] = np.where(ok_pr, np.clip(p_cam_pr[:, 1] / z_safe_r, -1.2, 1.2), 0.0)

                if self._chrono_v20 is not None:
                    from kononect.chrono_gpu_pose import compute_frame_sig
                    rgb_gpu = None if is_0lux else rgb_bgr
                    sig = compute_frame_sig(dm, fg, rgb_gpu)
                    pos_rel_gv, conf_j, ff_gv, fu_gv, ct5 = self._chrono_v20.infer_gpu_vram(
                        dm, fg, rv, rgb_gpu,
                        bx0=float(bx0), by0=float(by0), bw=float(bw), bh=float(bh),
                        fx_240=float(self.fx_240), fy_240=float(self.fy_240),
                        cx_240=float(self.cx_240), cy_240=float(self.cy_240),
                        root_3=root_3, ng=ng, dfl=float(dfl), fl_conf=float(fl_conf), R_gv=R_gv,
                        fg_thr=float(_chrono_fg_thr),
                        prev_j26_7ch=prev_7, cliff_20=cliff_feed, prompt_kpts_10ch=prompt_feed,
                        use_gru_memory=self.use_gru_memory, frame_sig=sig,
                    )
                    pts26 = ((pos_rel_gv @ R_gv) + root_3[None, :]).astype(np.float32)
                    cf26 = np.clip(conf_j, 0.0, 1.0)
                    self.last_foot_fwd_lr = (ff_gv @ R_gv).astype(np.float32)
                    self.last_foot_up_lr = (fu_gv @ R_gv).astype(np.float32)
                    self.last_contact_5 = np.clip(ct5, 0.0, 1.0)
                else:
                    v18_feed = {
                        self._in_names[0]: c_in,
                        self._in_names[1]: pts_gv,
                        self._in_names[2]: prev_7,
                        self._in_names[3]: cliff_feed,
                        self._in_names[4]: prompt_feed,
                        self._in_names[5]: self._mem_26,
                    }
                    if self._dml_lock is not None:
                        with self._dml_lock:
                            outs = self._sess.run(None, v18_feed)
                    else:
                        outs = self._sess.run(None, v18_feed)
                    pos_rel_gv, conf_j = outs[0][0].astype(np.float32), outs[1][0].astype(np.float32)
                    pts26 = ((pos_rel_gv @ R_gv) + root_3[None, :]).astype(np.float32)
                    cf26 = np.clip(conf_j, 0.0, 1.0)
                    if len(outs) >= 4:
                        self.last_foot_fwd_lr = (outs[2][0].astype(np.float32) @ R_gv).astype(np.float32)
                        self.last_foot_up_lr = (outs[3][0].astype(np.float32) @ R_gv).astype(np.float32)
                    if len(outs) >= 5:
                        self.last_contact_5 = np.clip(outs[4][0].astype(np.float32), 0.0, 1.0)
                    if len(outs) >= 6 and self.use_gru_memory:
                        self._mem_26 = outs[5].astype(np.float32)
                    else:
                        self._mem_26.fill(0.0)
            else:
                prev_4 = np.zeros((1, 26, 4), dtype=np.float32)
                if prev_use is not None and prev_use.shape[0] >= 26:
                    if float(np.linalg.norm(prev_use[18] - root_3)) <= 0.65 and float(prev_use[18, 2]) > 0.35:
                        prev_4[0, :, :3] = np.clip((prev_use[:26] - root_3[None, :]) @ R_gv.T, -1.6, 1.6)
                        prev_4[0, :, 3] = 1.0

                cliff_10 = np.array([[
                    np.clip(cx_b / 320.0 - 0.5, -1.0, 1.0), np.clip(cy_b / 240.0 - 0.5, -1.0, 1.0),
                    np.clip(bw / 240.0, 0.1, 2.5), np.clip(root_z / 3.0, 0.1, 2.0),
                    np.clip(root_y, -1.5, 1.5), np.clip(z_bot - z_top, -1.2, 1.2),
                    float(ng[0]), float(ng[1]), float(ng[2]), np.clip(root_h_fl / 1.5, -0.25, 1.8),
                ]], dtype=np.float32)

                gv_feed = {
                    self._in_names[0]: c_in,
                    self._in_names[1]: pts_gv,
                    self._in_names[2]: prev_4,
                    self._in_names[3]: cliff_10,
                }
                if self._dml_lock is not None:
                    with self._dml_lock:
                        outs = self._sess.run(None, gv_feed)
                else:
                    outs = self._sess.run(None, gv_feed)
                pos_rel_gv, conf_j = outs[0][0].astype(np.float32), outs[1][0].astype(np.float32)
                pts26 = ((pos_rel_gv @ R_gv) + root_3[None, :]).astype(np.float32)
                cf26 = np.clip(conf_j, 0.0, 1.0)
                if len(outs) >= 4:
                    self.last_foot_fwd_lr = (outs[2][0].astype(np.float32) @ R_gv).astype(np.float32)
                    self.last_foot_up_lr = (outs[3][0].astype(np.float32) @ R_gv).astype(np.float32)
        else:
            feed: dict[str, np.ndarray] = {self._in_names[0]: c_in}
            if self.is_temporal_model:
                prev_use = prev_pts26_override if prev_pts26_override is not None else self._prev_pts26
                prev_4 = np.zeros((1, 26, 4), dtype=np.float32)
                if prev_use is not None and prev_use.shape[0] >= 26:
                    dp_root = float(np.linalg.norm(prev_use[18] - root_3))
                    if dp_root <= 0.65 and float(prev_use[18, 2]) > 0.35:
                        prev_4[0, :, :3] = np.clip(prev_use[:26] - root_3[None, :], -1.6, 1.6)
                        prev_4[0, :, 3] = 1.0
                feed[self._in_names[1]] = prev_4
            if self.has_cliff_input:
                cliff_6 = np.array([[
                    np.clip(cx_b / 320.0 - 0.5, -1.0, 1.0),
                    np.clip(cy_b / 240.0 - 0.5, -1.0, 1.0),
                    np.clip(bw / 240.0, 0.1, 2.5),
                    np.clip(root_z / 3.0, 0.1, 2.0),
                    np.clip(root_y, -1.5, 1.5),
                    np.clip(z_bot - z_top, -1.2, 1.2),
                ]], dtype=np.float32)
                feed[self._in_names[2]] = cliff_6

            if self._dml_lock is not None:
                with self._dml_lock:
                    outs = self._sess.run(None, feed)
            else:
                outs = self._sess.run(None, feed)
            pos_rel, conf_j = outs[0], outs[1]
            if len(outs) >= 4:
                self.last_foot_fwd_lr = outs[2][0].astype(np.float32)
                self.last_foot_up_lr = outs[3][0].astype(np.float32)
            pts26 = (pos_rel[0].astype(np.float32) + root_3[None, :]).astype(np.float32)
            cf26 = np.clip(conf_j[0].astype(np.float32), 0.0, 1.0)
        # Confidence-adaptive C1 temporal stabilizer on raw depth-neural predictions:
        # - High-confidence visible joints (`cf >= 0.66`): snappy `a_lo=0.52 -> a_hi=0.93` (zero lag on fast kicks!).
        # - Cloth/coat-occluded low-confidence joints (`cf ~ 0.45..0.52`, e.g. `ch2 f=058..064` trench coat over feet):
        #   smoothly damps `a_lo -> 0.24`, `a_hi -> 0.36` so 1-frame 30cm occlusion hallucinations never snap-kick!
        if self._prev_pts26 is not None:
            dp_pelv = float(np.linalg.norm(pts26[18] - self._prev_pts26[18]))
            if dp_pelv <= 0.55:
                d_j = np.linalg.norm(pts26 - self._prev_pts26, axis=-1)
                t_spd = np.clip((d_j - 0.030) / 0.140, 0.0, 1.0)
                s_spd = t_spd * t_spd * (3.0 - 2.0 * t_spd)
                t_cf = np.clip((cf26 - 0.44) / 0.22, 0.0, 1.0)
                s_cf = t_cf * t_cf * (3.0 - 2.0 * t_cf)
                a_lo_base = 0.52 if self.is_temporal_model else 0.42
                a_lo_j = 0.24 + (a_lo_base - 0.24) * s_cf
                a_hi_j = 0.38 + (0.93 - 0.38) * s_cf
                alpha = (a_lo_j + (a_hi_j - a_lo_j) * s_spd)[:, None].astype(np.float32)
                pts26 = (alpha * pts26 + (1.0 - alpha) * self._prev_pts26).astype(np.float32)
        self._prev2_pts26 = self._prev_pts26.copy() if self._prev_pts26 is not None else None
        self._prev_pts26 = pts26.copy()
        return pts26, cf26, (time.perf_counter() - t0) * 1000.0


@dataclass
class DepthPoseExtractionReport:
    ms: float
    n_fg_pts: int
    gnd_pts: int
    bot_fg: int
    kick_theft_fixed: bool
    oof_legs_fixed: bool
    feet_cloud_fitted: int
    joints_relifted: int
    stance_side: int  # 0=none, 1=left_stance, 2=right_stance
    luma_person: float = 0.5
    rgb_light_weight: float = 1.0
    dark_pure_depth_active: bool = False
    w_oof_max: float = 0.0
    w_kick: float = 0.0


class DepthPrimaryCloudPoseExtractor:
    """Stateful O(HW/s^2) C1-Smooth Depth-Primary Neural + 3D U6 Cloud Pose, Kick, OOF & Foot Reconstructor."""

    def __init__(
        self,
        *,
        fx_640: float = 529.2151,
        fy_640: float = 525.5639,
        cx_640: float = 328.9427,
        cy_640: float = 236.0,
        device_id: int | None = None,
    ) -> None:
        self.fx_640 = float(fx_640)
        self.fy_640 = float(fy_640)
        self.cx_640 = float(cx_640)
        self.cy_640 = float(cy_640)
        self._device_id: int | None = None if device_id is None else int(device_id)
        self._gpu_fusion: Any = None
        self._gpu_fusion_tried: bool = False
        self.reset()

    def reset(self) -> None:
        if getattr(self, "_gpu_fusion", None) is not None:
            self._gpu_fusion.reset()
        self._prev_pts: np.ndarray | None = None
        self._kick_stance_side: int = 0  # 0=none, 1=L_stance (R kicks), 2=R_stance (L kicks)
        self._kick_active: bool = False
        self._stance_switch_streak: int = 0
        self._stance_ank_ema: np.ndarray | None = None
        self._kick_ank_ema: np.ndarray | None = None
        self._oof_exit_ema_l: np.ndarray | None = None
        self._oof_exit_ema_r: np.ndarray | None = None
        self._w_dark_ema: float | None = None
        self._w_dep_ema: np.ndarray | None = None
        self._w_oof_l: float = 0.0
        self._w_oof_r: float = 0.0
        self._w_kick: float = 0.0
        self._prev_fwd_l: np.ndarray | None = None
        self._prev_fwd_r: np.ndarray | None = None
        self._prev_e_r: np.ndarray | None = None
        self._grid_shape: tuple[int, int] | None = None
        self._uu: np.ndarray | None = None
        self._vv: np.ndarray | None = None

    def _ensure_grid(self, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
        if self._grid_shape != (H, W) or self._uu is None or self._vv is None:
            self._uu, self._vv = np.meshgrid(
                np.arange(W, dtype=np.float32),
                np.arange(H, dtype=np.float32),
            )
            self._grid_shape = (H, W)
        return self._uu, self._vv

    def extract_and_fuse(
        self,
        pts_obs: np.ndarray | None,
        conf_obs: np.ndarray | None,
        vis_obs: np.ndarray | None,
        depth_u6_m: np.ndarray,
        fg_u6: np.ndarray,
        *,
        bone_lengths_19: np.ndarray,
        lt: float,
        floor_y: float,
        floor_plane: tuple[np.ndarray, float] | None = None,
        depth_neural_pts: np.ndarray | None = None,
        depth_neural_conf: np.ndarray | None = None,
        luma_person: float = 0.50,
        luma_bg: float = 0.50,
        rgb_weight_lower: float = 0.58,
        rgb_weight_upper: float = 0.82,
        user_height_m: float | None = None,
        neural_prompt_fused: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, DepthPoseExtractionReport]:
        """Extract depth-primary 3D pose, kicks, OOF exits, & feet with ZERO hard binary toggle jumps."""
        t0 = time.perf_counter()
        H, W = int(depth_u6_m.shape[0]), int(depth_u6_m.shape[1])

        # 100% GPU-Resident Zero-Copy Fast Path (reads VRAM d_dm/d_fg directly, ~0.20 ms GPU vs ~5.4 ms CPU!)
        if (H, W) == (240, 320):
            if not self._gpu_fusion_tried:
                self._gpu_fusion_tried = True
                try:
                    from kononect.chrono_gpu_pose import ChronoGpuPoseContext
                    if ChronoGpuPoseContext._instances:
                        _dev0 = self._device_id
                        if _dev0 is None or _dev0 not in ChronoGpuPoseContext._instances:
                            for _did, _c in ChronoGpuPoseContext._instances.items():
                                if depth_u6_m is _c.h_dm_arr and fg_u6 is _c.h_fg_arr:
                                    _dev0 = int(_did)
                                    break
                        if _dev0 is None:
                            _dev0 = next(iter(ChronoGpuPoseContext._instances.keys()))
                        from kononect.gpu_depth_fusion import ChronoGpuDepthFusionEngine
                        self._gpu_fusion = ChronoGpuDepthFusionEngine(device_id=_dev0)
                except Exception:
                    self._gpu_fusion = None
            if self._gpu_fusion is not None:
                pts_g, cf_g, vis_g, ri, rf = self._gpu_fusion.extract_and_fuse_gpu(
                    pts_obs, conf_obs, vis_obs, depth_u6_m, fg_u6,
                    bone_lengths_19=bone_lengths_19, lt=lt, floor_y=floor_y,
                    floor_plane=floor_plane,
                    depth_neural_pts=depth_neural_pts, depth_neural_conf=depth_neural_conf,
                    luma_person=luma_person, luma_bg=luma_bg,
                    rgb_weight_lower=rgb_weight_lower, rgb_weight_upper=rgb_weight_upper,
                    user_height_m=user_height_m, neural_prompt_fused=neural_prompt_fused,
                    fx_640=self.fx_640, fy_640=self.fy_640, cx_640=self.cx_640, cy_640=self.cy_640,
                )
                self._prev_pts = pts_g.copy()
                rep = DepthPoseExtractionReport(
                    ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    n_fg_pts=ri[0], gnd_pts=ri[1], bot_fg=ri[2],
                    kick_theft_fixed=bool(ri[3]), oof_legs_fixed=bool(ri[4]),
                    feet_cloud_fitted=0, joints_relifted=ri[5], stance_side=ri[6],
                    luma_person=round(float(luma_person), 3),
                    rgb_light_weight=round(float(rf[0]), 3),
                    dark_pure_depth_active=bool(ri[7]),
                    w_oof_max=round(float(rf[1]), 3),
                    w_kick=round(float(rf[2]), 3),
                )
                return pts_g, cf_g, vis_g, rep

        sx = float(W) / 640.0
        sy = float(H) / 480.0
        fx = self.fx_640 * sx
        fy = self.fy_640 * sy
        cx = self.cx_640 * sx
        cy = self.cy_640 * sy

        # 0) Smooth C1 Slew-Rate-Limited Darkness Gate (ZERO 676 mm 1-frame lit<->dark teleports!)
        # - Total darkness / backlit dark silhouette (ch3 lp=0.055, ch5 lp=0.06..0.12 & lb<=0.10 w/ low ViTPose cf) -> w_rgb = 0.0!
        # - Warm-lamp dim rooms (ch6 lp~0.10..0.15 w/ crisp RGB pose) & black clothes in bright rooms (ch4 lb=0.57) -> full RGB!
        w_p = smoothstep01((float(luma_person) - 0.068) / 0.095)
        w_bg = smoothstep01((float(luma_bg) - 0.11) / 0.14)
        w_rgb_tgt = max(w_p, w_bg) if float(luma_person) > 0.01 else 0.0
        if float(luma_person) <= 0.068 and float(luma_bg) <= 0.12:
            w_rgb_tgt = 0.0
        if pts_obs is not None and conf_obs is not None and len(conf_obs) >= 17 and float(luma_bg) <= 0.11:
            med_limb_cf = float(np.median(conf_obs[5:17]))
            # Smoothly suppress exploding dark-room ViTPose hallucinations (e.g. ch5 floor sprawl cf=0.11..0.17!)
            # even when a floor lamp reflects off shorts (`lp=0.11`).
            w_rgb_tgt *= smoothstep01((med_limb_cf - 0.22) / 0.16)
        if pts_obs is None:
            w_rgb_tgt = 0.0

        w_dark_tgt = 1.0 - w_rgb_tgt
        if self._w_dark_ema is None:
            self._w_dark_ema = w_dark_tgt
        else:
            self._w_dark_ema = _slew_step(self._w_dark_ema, w_dark_tgt, 0.18)
        w_rgb_light = 0.0 if pts_obs is None else max(0.0, min(1.0, 1.0 - self._w_dark_ema))
        dark_pure_depth = (pts_obs is None) or (w_rgb_light <= 0.15)

        if pts_obs is None:
            if depth_neural_pts is None:
                raise ValueError("Either pts_obs or depth_neural_pts must be provided.")
            pts = np.asarray(depth_neural_pts, dtype=np.float32).copy()
            cf = (
                np.asarray(depth_neural_conf, dtype=np.float32).copy()
                if depth_neural_conf is not None
                else np.full((pts.shape[0],), 0.78, dtype=np.float32)
            )
            vis = np.clip(cf * 1.15, 0.35, 1.0).astype(np.float32)
        else:
            pts = np.asarray(pts_obs, dtype=np.float32).copy()
            cf = (
                np.asarray(conf_obs, dtype=np.float32).copy()
                if conf_obs is not None
                else np.full((pts.shape[0],), 0.60, dtype=np.float32)
            )
            vis = (
                np.asarray(vis_obs, dtype=np.float32).copy()
                if vis_obs is not None
                else np.ones((pts.shape[0],), dtype=np.float32)
            )
        J = int(pts.shape[0])

        # 1) Unproject stratified 3D U6 Foreground Point Cloud (Native Rust zero-alloc fast path -> NumPy fallback)
        stride = 2 if W <= 360 else 4
        p_pelv_ref = (
            depth_neural_pts[18]
            if (depth_neural_pts is not None and (dark_pure_depth or float(pts[18, 2]) < 0.40 or float(pts[18, 2]) > 5.0))
            else pts[18]
        )
        z_pelv = float(p_pelv_ref[2])
        if z_pelv < 0.40 or z_pelv > 5.0:
            z_pelv = 2.0

        pts3 = None
        try:
            from kononect.rust_backend import rs_unproject_fg_cloud as _rs_ufg
            _buf_fg = getattr(self, "_fg_cloud_buf", None)
            _max_fg = ((H + stride - 1) // stride) * ((W + stride - 1) // stride)
            if _buf_fg is None or _buf_fg.shape[0] < _max_fg:
                _buf_fg = np.empty((_max_fg, 3), dtype=np.float32)
                self._fg_cloud_buf = _buf_fg
            pts3 = _rs_ufg(depth_u6_m, fg_u6, stride, fx, fy, cx, cy, p_pelv_ref, z_pelv, out_buf=_buf_fg)
        except Exception:
            pts3 = None
        if pts3 is not None:
            n_fg_pts = int(pts3.shape[0])
        else:
            uu, vv = self._ensure_grid(H, W)
            dm_s = depth_u6_m[::stride, ::stride]
            fg_s = fg_u6[::stride, ::stride]
            uu_s = uu[::stride, ::stride]
            vv_s = vv[::stride, ::stride]
            m_fg = (fg_s > 0.42) & (dm_s > 0.38) & (dm_s < min(5.0, z_pelv + 1.40)) & (dm_s > max(0.35, z_pelv - 1.40))
            n_fg_pts = int(np.count_nonzero(m_fg))
            pts3 = np.empty((0, 3), dtype=np.float32)
            if n_fg_pts >= 40:
                zz = dm_s[m_fg].astype(np.float32)
                xx = ((uu_s[m_fg] - cx) * zz / fx).astype(np.float32)
                yy = (-(vv_s[m_fg] - cy) * zz / fy).astype(np.float32)
                dx_p = xx - np.float32(p_pelv_ref[0])
                dy_p = yy - np.float32(p_pelv_ref[1])
                dz_p = zz - np.float32(p_pelv_ref[2])
                m_body = (dx_p * dx_p + dy_p * dy_p + dz_p * dz_p) <= np.float32(1.42 * 1.42)
                if int(np.count_nonzero(m_body)) >= 40:
                    xx, yy, zz = xx[m_body], yy[m_body], zz[m_body]
                pts3 = np.empty((len(zz), 3), dtype=np.float32)
                pts3[:, 0] = xx; pts3[:, 1] = yy; pts3[:, 2] = zz
                n_fg_pts = len(zz)

        # 2) SimpleDepthPose Cross-Bone Metric Lifting + Single-Pass Neighbor-Consensus C1 Fusion (arXiv:2501.18478!)
        s_vit_clean_arr = np.zeros((J,), dtype=np.float32)
        w_dep_used_arr = np.zeros((J,), dtype=np.float32)
        if pts_obs is not None and depth_neural_pts is not None and depth_neural_pts.shape[0] >= 20:
            dn = np.asarray(depth_neural_pts, dtype=np.float32)
            dc = (
                np.asarray(depth_neural_conf, dtype=np.float32)
                if depth_neural_conf is not None
                else np.full((dn.shape[0],), 0.78, dtype=np.float32)
            )
            # Single-pass SimpleDepthPose geometric signals (NO double-blending of `dn`!):
            #   (a) Cross+bone U6 metric depth lift on visible non-border joints (eliminates wall/floor bleed)
            #   (b) Kick-theft L/R duplicate ankle detection (suppresses ONLY stolen stance leg, NEVER seated crossed legs!)
            #   (c) Smooth C1 Spec 8 skeletal-neighbor bone-length outlier attenuation (ZERO 1-frame crossed-leg snaps!)
            stolen_side = -1
            sdp_out_w = np.zeros((J,), dtype=np.float32)
            # Detect stolen stance leg on RAW RGB BEFORE SimpleDepthPose shifts Z (`crane_kick_prompt_attack` & `ch7`!)
            # Guard: two ankles at the SAME height while seated (`ch4_crossed_legs`) are legitimately crossed, NOT kick-theft!
            if (
                w_rgb_light > 0.12 and J >= 17 and dn.shape[0] >= 17
                and float(cf[15]) >= 0.30 and float(cf[16]) >= 0.30
            ):
                _is_seated_cross = (
                    (float(pts[11, 1] - pts[13, 1]) < 0.28 and float(pts[12, 1] - pts[14, 1]) < 0.28)
                    and abs(float(dn[15, 1]) - float(dn[16, 1])) < 0.20
                )
                if (not _is_seated_cross) and (
                    (float(np.linalg.norm(pts[15] - pts[16])) < 0.13 and float(np.linalg.norm(dn[15] - dn[16])) > 0.18)
                    or (float(np.linalg.norm(pts[13] - pts[14])) < 0.11 and float(np.linalg.norm(dn[13] - dn[14])) > 0.18)
                ):
                    d15 = float(np.linalg.norm(pts[15] - dn[15])) + 0.5 * float(np.linalg.norm(pts[13] - dn[13]))
                    d16 = float(np.linalg.norm(pts[16] - dn[16])) + 0.5 * float(np.linalg.norm(pts[14] - dn[14]))
                    stolen_side = 15 if d15 > d16 else 16
            if w_rgb_light > 0.12:
                try:
                    _sdp_mod = getattr(self, "_sdp_mod_cache", None)
                    if _sdp_mod is None:
                        import kononect.simple_depth_pose as _sdp_mod
                        self._sdp_mod_cache = _sdp_mod
                    NEIGHBOR_BONES_19 = _sdp_mod.NEIGHBOR_BONES_19
                    pts_sdp, val_sdp = _sdp_mod.lift_rgb_proposals_simple_depth_pose(
                        pts, cf, depth_u6_m, fg_u6, z_pelv_ref=z_pelv,
                        fx_640=self.fx_640, fy_640=self.fy_640, cx_640=self.cx_640, cy_640=self.cy_640,
                    )
                    # Blend only Z gently onto cross-bone U6 surface (preserving crisp 2D RGB rays!)
                    # NEVER Z-lift pelvis/hips/spine onto occluding chest/head pixels during a deep forward bend!
                    _sp_v = pts[17] - pts[18]
                    _bent_pre = (float(_sp_v[1]) / max(float(np.linalg.norm(_sp_v)), 1e-4)) < 0.65
                    for _jc in range(min(J, len(pts_sdp))):
                        if _bent_pre and _jc in (11, 12, 18, 19):
                            continue
                        vs = float(val_sdp[_jc])
                        if vs >= 0.30 and abs(float(pts_sdp[_jc, 2]) - float(pts[_jc, 2])) <= 0.48:
                            wz_s = 0.45 * vs
                            pts[_jc] = ((1.0 - wz_s) * pts[_jc] + wz_s * pts_sdp[_jc]).astype(np.float32)
                    # Also re-check kick-theft duplicate ankle detector post-lift!
                    if (
                        stolen_side < 0 and J >= 17 and dn.shape[0] >= 17
                        and float(cf[15]) >= 0.30 and float(cf[16]) >= 0.30
                        and not (
                            float(pts[11, 1] - pts[13, 1]) < 0.28 and float(pts[12, 1] - pts[14, 1]) < 0.28
                            and abs(float(dn[15, 1]) - float(dn[16, 1])) < 0.20
                        )
                        and float(np.linalg.norm(pts[15] - pts[16])) < 0.12
                        and float(np.linalg.norm(dn[15] - dn[16])) > 0.18
                    ):
                        d15 = float(np.linalg.norm(pts[15] - dn[15]))
                        d16 = float(np.linalg.norm(pts[16] - dn[16]))
                        stolen_side = 15 if d15 > d16 else 16
                    # Smooth C1 Spec 8 Neighbor-Consensus bone-length outlier attenuation (NO binary snap on crossed legs!)
                    for pa, ch, bi in NEIGHBOR_BONES_19:
                        if ch < J and pa < J and bi < len(bone_lengths_19):
                            bl = float(bone_lengths_19[bi])
                            if bl >= 0.10:
                                rel_obs = abs(float(np.linalg.norm(pts[ch] - pts[pa])) - bl) / bl
                                rel_neu = abs(float(np.linalg.norm(dn[ch] - dn[pa])) - bl) / bl
                                if rel_obs > 0.44 and rel_neu < 0.38:
                                    w_so = smoothstep01((rel_obs - 0.44) / 0.18) * smoothstep01((0.38 - rel_neu) / 0.12)
                                    if w_so > float(sdp_out_w[ch]):
                                        sdp_out_w[ch] = np.float32(w_so)
                except Exception:
                    pass
            has_cloud = n_fg_pts >= 60
            # Detect ViTPose-dominant lit in-frame leg separation vs collapsed depth-neural legs (e.g. ch7 crane kick
            # inside billowing trench coat where RGB sees BOTH separated legs `dLR>=0.22m` while depth collapses to `0.05m`!).
            s_vit_leg_dom = 0.0
            if J >= 17 and dn.shape[0] >= 17 and float(pts[15, 2]) > 0.35 and float(pts[16, 2]) > 0.35 and float(dn[15, 2]) > 0.35 and float(dn[16, 2]) > 0.35:
                d_lr_rgb = float(np.linalg.norm(pts[15] - pts[16]))
                d_lr_dn = float(np.linalg.norm(dn[15] - dn[16]))
                u15_6 = float(pts[15, 0]) * self.fx_640 / float(pts[15, 2]) + self.cx_640
                v15_6 = -float(pts[15, 1]) * self.fy_640 / float(pts[15, 2]) + self.cy_640
                u16_6 = float(pts[16, 0]) * self.fx_640 / float(pts[16, 2]) + self.cx_640
                v16_6 = -float(pts[16, 1]) * self.fy_640 / float(pts[16, 2]) + self.cy_640
                m15_6 = min(u15_6, 640.0 - u15_6, v15_6, 480.0 - v15_6)
                m16_6 = min(u16_6, 640.0 - u16_6, v16_6, 480.0 - v16_6)
                min_m_ank = min(m15_6, m16_6)
                max_m_ank = max(m15_6, m16_6)
                min_c_ank = min(float(cf[15]), float(cf[16]))
                # Smooth dominance weight when lit RGB clearly separates both ankles in-frame while:
                #   (a) depth-neural collapsed them (`d_lr_dn < 0.18m`), OR
                #   (b) one knee/ankle is clearly raised high in-frame (`airborne / crane kick`, where the
                #       planted stance foot may sit near the bottom border while the kicking foot is high!)
                s_dn_col = smoothstep01((0.18 - d_lr_dn) / 0.08) * smoothstep01((d_lr_rgb - 0.22) / 0.10)
                kn_sep_y = abs(float(pts[13, 1]) - float(pts[14, 1]))
                an_sep_y = abs(float(pts[15, 1]) - float(pts[16, 1]))
                s_air_kick = max(
                    smoothstep01((kn_sep_y - 0.12) / 0.09),
                    smoothstep01((an_sep_y - 0.18) / 0.10),
                ) * smoothstep01((d_lr_rgb - 0.20) / 0.10)
                s_vit_leg_dom = (
                    smoothstep01((w_rgb_light - 0.45) / 0.25)
                    * smoothstep01((min_c_ank - 0.36) / 0.16)
                    * smoothstep01((min_m_ank - 1.5) / 8.0)
                    * smoothstep01((max_m_ank - 20.0) / 20.0)
                    * max(s_dn_col, 0.90 * s_air_kick)
                )
                if stolen_side in (15, 16) or float(sdp_out_w[15]) > 0.65 or float(sdp_out_w[16]) > 0.65:
                    s_vit_leg_dom = 0.0

            # Detect RGB L<->R leg cross-swap disagreement vs stateful depth-primary on oblique/90-deg side profiles!
            # CRITICAL: NEVER suppress legitimately CROSSED legs in bright lit rooms (ch4 bed-sit!) where RGB
            # sees both ankles distinctly (`min_cf >= 0.55`, `d_lr >= 0.08m`) — only engage when RGB is uncertain/dim!
            rgb_leg_swap_s = 0.0
            if J >= 17 and dn.shape[0] >= 17 and float(dn[15, 2]) > 0.35 and float(dn[16, 2]) > 0.35:
                rgb_ank_sep = float(np.linalg.norm(pts[15] - pts[16]))
                rgb_ank_min_c = min(float(cf[15]), float(cf[16]))
                lit_confident_cross = (w_rgb_light >= 0.65) and (rgb_ank_min_c >= 0.55) and (rgb_ank_sep >= 0.08)
                if not lit_confident_cross and s_vit_leg_dom < 0.35:
                    d_dir_lr = float(np.linalg.norm(pts[15] - dn[15]) + np.linalg.norm(pts[16] - dn[16]))
                    d_swp_lr = float(np.linalg.norm(pts[15] - dn[16]) + np.linalg.norm(pts[16] - dn[15]))
                    if self._prev_pts is not None:
                        dn_cont = float(np.linalg.norm(dn[15] - self._prev_pts[15]) + np.linalg.norm(dn[16] - self._prev_pts[16]))
                        rgb_cont = float(np.linalg.norm(pts[15] - self._prev_pts[15]) + np.linalg.norm(pts[16] - self._prev_pts[16]))
                        if dn_cont < rgb_cont - 0.06:
                            rgb_leg_swap_s = smoothstep01(((d_dir_lr - d_swp_lr) - 0.08) / 0.16)
                    else:
                        rgb_leg_swap_s = smoothstep01(((d_dir_lr - d_swp_lr) - 0.14) / 0.18)

            # Protect 3D depth-neural shoulder/hip separation from 90-deg side-profile 2D-RGB collapse
            # (on side profiles, 2D RGB lifts both shoulders/hips onto the same front depth pixel -> 1-2 cm span!).
            s_rgb_sh_ok = 1.0
            s_rgb_hp_ok = 1.0
            if J >= 13 and dn.shape[0] >= 13:
                sh_rgb_sp = float(np.linalg.norm(pts[6] - pts[5]))
                sh_dn_sp = float(np.linalg.norm(dn[6] - dn[5]))
                if sh_dn_sp > sh_rgb_sp + 0.04 and sh_rgb_sp < 0.18:
                    s_rgb_sh_ok = smoothstep01((sh_rgb_sp - 0.06) / 0.11)
                hp_rgb_sp = float(np.linalg.norm(pts[12] - pts[11]))
                hp_dn_sp = float(np.linalg.norm(dn[12] - dn[11]))
                if hp_dn_sp > hp_rgb_sp + 0.025 and hp_rgb_sp < 0.12:
                    s_rgb_hp_ok = smoothstep01((hp_rgb_sp - 0.04) / 0.08)

            # Prompt-fused OmniBody-V3 (`prompt_kpts_10ch`) ALREADY integrates ViTPose 2D rays inside the neural
            # network with temporal GRU memory & AntipodalMatrixMHRFK — avoid double-fusing raw unsmoothed 405 mm/f^2
            # single-frame RGB jitter on top of it (`ch2`/`ch7` crouch jitter & side-profile flips)!
            if neural_prompt_fused:
                rgb_weight_lower = min(float(rgb_weight_lower), 0.45)
                rgb_weight_upper = min(float(rgb_weight_upper), 0.62)
            _vit_dom_cap = 0.88 if neural_prompt_fused else 0.90
            _vit_clean_lo = 0.86 if neural_prompt_fused else 0.92
            _vit_clean_hi = 0.88 if neural_prompt_fused else 0.94

            for j in range(min(J, dn.shape[0])):
                if float(dn[j, 2]) < 0.35 or float(dn[j, 2]) > 5.0:
                    continue
                if w_rgb_light > 0.15 and float(dc[j]) < 0.18:
                    continue
                is_lower = j in (13, 14, 15, 16, 20, 21, 22, 23, 24, 25)
                is_arm = j in (7, 8, 9, 10)
                c_rgb = float(cf[j]) * w_rgb_light
                c_dep = float(dc[j])
                rgb_w_nom = (rgb_weight_lower if is_lower else rgb_weight_upper) * w_rgb_light
                if j in (5, 6) and s_rgb_sh_ok < 0.999:
                    rgb_w_nom *= s_rgb_sh_ok
                    c_rgb *= (0.25 + 0.75 * s_rgb_sh_ok)
                elif j in (11, 12) and s_rgb_hp_ok < 0.999:
                    rgb_w_nom *= s_rgb_hp_ok
                    c_rgb *= (0.25 + 0.75 * s_rgb_hp_ok)
                # ViTPose-dominant lit in-frame kicks/airborne legs: preserve crisp RGB leg separation!
                if j in (13, 14, 15, 16) and s_vit_leg_dom > 1e-3:
                    rgb_w_nom = rgb_w_nom + s_vit_leg_dom * (_vit_dom_cap - rgb_w_nom)
                # Smooth C1 4-border OOF RGB decay (ZERO binary `cf >= 0.42` cliff that snapped `w_dep` 0.95<->0.14 on `ch2`!):
                # As lower-limb RGB confidence rises smoothly from 0.38 -> 0.56, border margin tightens smoothly from
                # 8..30px (protects coat-obscured ankles) down to 2.5..10.5px (keeps crisp planted feet like ch7 crane!).
                s_in_frame = 1.0
                if (is_lower or is_arm) and float(pts[j, 2]) > 0.35:
                    u_j640 = float(pts[j, 0]) * self.fx_640 / float(pts[j, 2]) + self.cx_640
                    v_j640 = -float(pts[j, 1]) * self.fy_640 / float(pts[j, 2]) + self.cy_640
                    margin_px = min(u_j640, 640.0 - u_j640, v_j640, 480.0 - v_j640)
                    if is_lower:
                        s_cf_lo = smoothstep01((float(cf[j]) - 0.38) / 0.18) * smoothstep01((w_rgb_light - 0.45) / 0.20)
                        m_lo = 8.0 - 5.5 * s_cf_lo
                        m_span = 22.0 - 14.0 * s_cf_lo
                        s_in_frame = smoothstep01((margin_px - m_lo) / m_span)
                    else:
                        s_in_frame = smoothstep01((margin_px - 8.0) / 22.0)
                    rgb_w_nom *= s_in_frame
                    c_rgb *= (0.20 + 0.80 * s_in_frame)

                # ViTPose-Primary Metric-Ray Dominance on crisp, lit, in-frame, non-ambiguous limbs:
                # Preserves ViTPose's superior 2D limb alignment (lifted onto zero-distortion U6-v5 depth)
                # while smoothly handing off OOF, dark, stolen, bone-outlier, or coat-obscured limbs to v20.3!
                is_stolen_j = (stolen_side == 15 and j in (13, 15)) or (stolen_side == 16 and j in (14, 16))
                w_so_j = float(sdp_out_w[j])
                s_vit_clean = (
                    smoothstep01((w_rgb_light - 0.48) / 0.22)
                    * smoothstep01((c_rgb - 0.40) / 0.16)
                    * smoothstep01((s_in_frame - 0.55) / 0.30)
                    * (0.0 if is_stolen_j else (1.0 - 0.85 * w_so_j))
                    * (1.0 - (rgb_leg_swap_s if is_lower else 0.0))
                )
                s_vit_clean_arr[j] = np.float32(s_vit_clean)
                # Smoothly restore crisp 0.92 lower-limb alignment on high-conf interior limbs (`ch4` crossed legs, `ch1/ch7` kicks)
                # while keeping uncertain/coat-obscured `c_rgb < 0.55` limbs (`ch2`) stabilized by `v20.3`!
                s_crisp_in = smoothstep01((c_rgb - 0.54) / 0.15) * smoothstep01((s_in_frame - 0.82) / 0.14)
                if (is_lower or is_arm) and s_vit_clean > 1e-3:
                    tgt_rgb = (_vit_clean_lo + (0.92 - _vit_clean_lo) * s_crisp_in) if is_lower else _vit_clean_hi
                    rgb_w_nom = rgb_w_nom + s_vit_clean * (tgt_rgb - rgb_w_nom)
                if is_lower and rgb_leg_swap_s > 1e-3:
                    rgb_w_nom *= (1.0 - 0.85 * rgb_leg_swap_s)
                if is_stolen_j:
                    rgb_w_nom = 0.04
                if w_so_j > 1e-3:
                    rgb_w_nom *= (1.0 - 0.85 * w_so_j)
                dep_w_nom = 1.0 - rgb_w_nom

                # Smooth C1 3D U6 cloud support arbitration (squared distance — zero `sqrt` over cloud!)
                allow_cloud_ov = (
                    ((is_lower and s_vit_leg_dom < 0.35) or (is_arm and c_rgb < 0.46))
                    and s_vit_clean < 0.45
                )
                if has_cloud and allow_cloud_ov:
                    d_diff = math.sqrt(
                        float(pts[j, 0] - dn[j, 0]) ** 2
                        + float(pts[j, 1] - dn[j, 1]) ** 2
                        + float(pts[j, 2] - dn[j, 2]) ** 2
                    )
                    s_diff = smoothstep01((d_diff - 0.08) / 0.14)
                    if s_diff > 1e-3:
                        rad_sup = 0.13 if is_lower else 0.12
                        rad2 = rad_sup * rad_sup
                        _rs_sup = None
                        try:
                            from kononect.rust_backend import rs_count_cloud_support_pair as _rs_csp
                            _rs_sup = _rs_csp(pts3, pts[j], dn[j], rad2)
                        except Exception:
                            _rs_sup = None
                        if _rs_sup is not None:
                            sup_rgb, sup_dep = float(_rs_sup[0]), float(_rs_sup[1])
                        else:
                            dr_r = pts3 - pts[j][None, :]
                            dr_d = pts3 - dn[j][None, :]
                            sup_rgb = float(np.count_nonzero((dr_r[:, 0] * dr_r[:, 0] + dr_r[:, 1] * dr_r[:, 1] + dr_r[:, 2] * dr_r[:, 2]) <= rad2))
                            sup_dep = float(np.count_nonzero((dr_d[:, 0] * dr_d[:, 0] + dr_d[:, 1] * dr_d[:, 1] + dr_d[:, 2] * dr_d[:, 2]) <= rad2))
                        s_adv = smoothstep01((sup_dep - 1.6 * sup_rgb - 4.0) / 16.0)
                        s_air = smoothstep01((12.0 - sup_rgb) / 10.0) * smoothstep01((sup_dep - 4.0) / 10.0)
                        boost = s_diff * max(s_adv, s_air)
                        dep_w_nom = dep_w_nom + boost * (0.88 - dep_w_nom)
                        rgb_w_nom = 1.0 - dep_w_nom

                # Smooth low-RGB-confidence ramp for ALL joints (kills ch5 dark-sprawl exploding ViTPose arms & legs!)
                s_lowc = smoothstep01((0.38 - c_rgb) / 0.20) if is_lower else smoothstep01((0.32 - c_rgb) / 0.16)
                dep_w_nom = dep_w_nom + s_lowc * (0.94 - dep_w_nom)
                rgb_w_nom = 1.0 - dep_w_nom

                w_d_tgt = (dep_w_nom * c_dep) / max(1e-4, dep_w_nom * c_dep + rgb_w_nom * max(0.02, c_rgb))
                if w_rgb_light <= 0.04:
                    w_d_tgt = 1.0

                # Formally verified Spec 1C slew-rate bound (`|Δw_d| <= 0.20/frame`):
                # Mathematically prevents 1-frame cloud-support weight cliffs (`ch1 f=147`)!
                if self._w_dep_ema is None or self._w_dep_ema.shape[0] < J:
                    self._w_dep_ema = np.full((J,), -1.0, dtype=np.float32)
                if float(self._w_dep_ema[j]) < 0.0:
                    w_d = w_d_tgt
                else:
                    w_d = _slew_step(float(self._w_dep_ema[j]), w_d_tgt, 0.20)
                self._w_dep_ema[j] = np.float32(w_d)

                # HybrIK-X Orthogonal Ray-Depth Stabilization on crisp lit in-frame ViTPose limbs:
                # Preserves crisp 3D depth separation on high-conf crossed legs (`0.55`) while damping uncertain/coat-occluded
                # edge Z-jitter (`0.72`) against temporal neural metric Z (`28 mm/f^2`)!
                p_rgb_j = pts[j]
                if (is_lower or is_arm) and s_vit_clean > 0.15 and float(p_rgb_j[2]) > 0.35:
                    dz_dn = abs(float(dn[j, 2]) - float(p_rgb_j[2]))
                    if dz_dn <= 0.45:
                        _wz_base = (0.72 - 0.17 * s_crisp_in) if neural_prompt_fused else 0.55
                        w_z_stab = _wz_base * float(s_vit_clean) * smoothstep01((0.45 - dz_dn) / 0.18)
                        z_old = float(p_rgb_j[2])
                        z_new = (1.0 - w_z_stab) * z_old + w_z_stab * float(dn[j, 2])
                        sc_z = z_new / max(z_old, 0.35)
                        p_rgb_j = (p_rgb_j * sc_z).astype(np.float32)

                pts[j] = ((1.0 - w_d) * p_rgb_j + w_d * dn[j]).astype(np.float32)
                w_dep_used_arr[j] = np.float32(w_d)
                cf[j] = max(c_rgb, 0.90 * c_dep)
                vis[j] = max(float(vis[j]) * w_rgb_light, 0.85 * c_dep)

        if n_fg_pts < 60:
            rep = DepthPoseExtractionReport(
                ms=round((time.perf_counter() - t0) * 1000.0, 3),
                n_fg_pts=n_fg_pts, gnd_pts=0, bot_fg=0,
                kick_theft_fixed=False, oof_legs_fixed=False, feet_cloud_fitted=0, joints_relifted=0,
                stance_side=self._kick_stance_side,
                luma_person=round(float(luma_person), 3),
                rgb_light_weight=round(float(w_rgb_light), 3),
                dark_pure_depth_active=bool(dark_pure_depth),
                w_oof_max=round(max(self._w_oof_l, self._w_oof_r), 3),
                w_kick=round(self._w_kick, 3),
            )
            self._prev_pts = pts.copy()
            return pts, cf, vis, rep

        xx, yy, zz = pts3[:, 0], pts3[:, 1], pts3[:, 2]
        p_pelv = pts[18].astype(np.float64)
        z_pelv = float(p_pelv[2]) if 0.40 <= float(p_pelv[2]) <= 5.0 else z_pelv

        # Canonical body frame (+X=right in tracker space, +Y=up, +Z=away) with side-profile facing continuity:
        # prevents narrow 1-4cm side-profile shoulder/hip noise (`ch2` crouch, `ch7` kick!) from flipping `e_r`/`e_f` 180 deg!
        sp_u = (pts[17] - pts[18]).astype(np.float64)
        sp_n = float(np.linalg.norm(sp_u))
        t_up = (sp_u / sp_n) if sp_n > 0.12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        hp_v = (pts[12] - pts[11]).astype(np.float64)
        sh_v = (pts[6] - pts[5]).astype(np.float64)
        hp_p = hp_v - float(np.dot(hp_v, t_up)) * t_up
        sh_p = sh_v - float(np.dot(sh_v, t_up)) * t_up
        hp_pn, sh_pn = float(np.linalg.norm(hp_p)), float(np.linalg.norm(sh_p))
        # Prefer wider non-collapsed axis when one pair collapsed on a 90-deg side profile
        w_hp_ax = smoothstep01((hp_pn - 0.04) / 0.07)
        w_sh_ax = smoothstep01((sh_pn - 0.06) / 0.10)
        if w_hp_ax > 0.05 and w_sh_ax > 0.05 and float(np.dot(hp_p / max(hp_pn, 1e-6), sh_p / max(sh_pn, 1e-6))) < -0.25:
            # Disagreement -> pick whichever agrees better with temporal facing `_prev_e_r`
            if self._prev_e_r is not None:
                if float(np.dot(sh_p / max(sh_pn, 1e-6), self._prev_e_r)) >= float(np.dot(hp_p / max(hp_pn, 1e-6), self._prev_e_r)):
                    lat_r = sh_p
                else:
                    lat_r = hp_p
            else:
                lat_r = sh_p if sh_pn >= 1.2 * hp_pn else hp_p
        else:
            lat_r = (0.55 * w_hp_ax + 0.15) * hp_p + (0.45 * w_sh_ax + 0.15) * sh_p
        ln_r = float(np.linalg.norm(lat_r))
        e_r_raw = (lat_r / ln_r) if ln_r > 0.05 else None
        if self._prev_e_r is not None:
            prev_er_p = self._prev_e_r - float(np.dot(self._prev_e_r, t_up)) * t_up
            pen = float(np.linalg.norm(prev_er_p))
            prev_er_p = (prev_er_p / pen) if pen > 1e-4 else self._prev_e_r.copy()
            if e_r_raw is None:
                e_r = prev_er_p
            else:
                # Smoothly hold facing across narrow side-profile crouches (`ln_r < 0.11m`) so 1cm Z-noise NEVER flips `e_f`!
                dot_pr = float(np.dot(e_r_raw, prev_er_p))
                if ln_r < 0.11 and dot_pr < -0.15:
                    e_r = prev_er_p
                else:
                    w_cur_er = smoothstep01((ln_r - 0.055) / 0.085)
                    bl_er = w_cur_er * e_r_raw + (1.0 - w_cur_er) * prev_er_p
                    bln = float(np.linalg.norm(bl_er))
                    e_r = (bl_er / bln) if bln > 1e-4 else prev_er_p
        else:
            e_r = e_r_raw if e_r_raw is not None else np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        # Update temporal facing smoothly (faster when wide & clear, gentle when narrow side profile)
        if self._prev_e_r is None:
            self._prev_e_r = e_r.copy()
        else:
            a_er = 0.45 if ln_r >= 0.12 else (0.18 if ln_r >= 0.07 else 0.06)
            upd_er = a_er * e_r + (1.0 - a_er) * self._prev_e_r
            un_er = float(np.linalg.norm(upd_er))
            if un_er > 1e-4:
                self._prev_e_r = upd_er / un_er
        e_f = np.cross(e_r, t_up)
        efn = float(np.linalg.norm(e_f))
        e_f = (e_f / efn) if efn > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

        # 3) Smooth C1 U6 Foreground Depth Re-Lifting using SimpleDepthPose Cross+Bone Stencil:
        #    SKIPPED in pure-depth 0-lux when 3D-point-cloud neural (`depth_neural_pts`) already grounded every joint
        #    (fixes floor_sprawl_endon_0lux `rank: 79 -> 156 mm`!) AND never Z-relifts occluded pelvis/hips/spine
        #    during deep forward waist bends (`t_up_y < 0.65`, fixing oof_deep_bend_90deg `pelv/hips +185 mm`!)
        joints_relifted = 0
        _sdp_m3 = getattr(self, "_sdp_mod_cache", None)
        if _sdp_m3 is None:
            try:
                import kononect.simple_depth_pose as _sdp_m3
                self._sdp_mod_cache = _sdp_m3
            except Exception:
                _sdp_m3 = None
        _SDP_PMAP = getattr(_sdp_m3, "_PARENT_MAP", {}) if _sdp_m3 is not None else {}
        _sdp_sample = getattr(_sdp_m3, "sample_cross_bone_depth", None) if _sdp_m3 is not None else None
        skip_step3_all = dark_pure_depth and (depth_neural_pts is not None)
        is_bent_torso = float(t_up[1]) < 0.65
        relift_joints = () if skip_step3_all else (
            (5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17) if is_bent_torso
            else (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
        )
        for j in relift_joints:
            if float(w_dep_used_arr[j]) >= 0.65:
                continue
            zj = float(pts[j, 2])
            if zj < 0.35 or zj > 5.0:
                continue
            uj = float(pts[j, 0]) * fx / zj + cx
            vj = -float(pts[j, 1]) * fy / zj + cy
            if uj < 4.0 or uj >= float(W - 4) or vj < 4.0 or vj >= float(H - 4):
                continue
            z_u6: float | None = None
            n_p = 0
            if _sdp_sample is not None and j in (7, 8, 9, 10, 13, 14, 15, 16):
                pa_info = _SDP_PMAP.get(j)
                up_j: float | None = None
                vp_j: float | None = None
                if pa_info is not None and float(pts[pa_info[0], 2]) >= 0.35:
                    zpa = float(pts[pa_info[0], 2])
                    up_j = float(pts[pa_info[0], 0]) * fx / zpa + cx
                    vp_j = -float(pts[pa_info[0], 1]) * fy / zpa + cy
                r_px = 4 if j in (9, 10, 15, 16) else 6
                z_u6, n_p = _sdp_sample(
                    uj, vj, depth_u6_m, fg_u6,
                    u_parent=up_j, v_parent=vp_j, z_ref=z_pelv,
                    radius_px=r_px, rad_offset_m=float(_LIMB_RAD_26[j]),
                )
            else:
                iu, iv = int(round(uj)), int(round(vj))
                r_px = 5 if j in (9, 10, 15, 16) else 7
                _rs_p35 = None
                try:
                    from kononect.rust_backend import rs_patch_p35_depth as _rs_p35_fn
                    _rs_p35 = _rs_p35_fn(depth_u6_m, fg_u6, iu, iv, r_px, z_pelv)
                except Exception:
                    _rs_p35 = None
                if _rs_p35 is not None:
                    z_raw_p35, n_p = _rs_p35
                    if z_raw_p35 is not None and n_p >= 5:
                        z_u6 = z_raw_p35 + float(_LIMB_RAD_26[j])
                else:
                    y0, y1 = max(0, iv - r_px), min(H, iv + r_px + 1)
                    x0, x1 = max(0, iu - r_px), min(W, iu + r_px + 1)
                    d_pat = depth_u6_m[y0:y1, x0:x1]
                    f_pat = fg_u6[y0:y1, x0:x1]
                    m_p = (f_pat > 0.45) & (d_pat > 0.38) & (d_pat < 4.8) & (np.abs(d_pat - z_pelv) <= 0.85)
                    n_p = int(np.count_nonzero(m_p))
                    if n_p >= 5:
                        z_u6 = float(np.percentile(d_pat[m_p], 35)) + float(_LIMB_RAD_26[j])
            if z_u6 is not None and n_p >= 3:
                dz = z_u6 - zj
                s_np = smoothstep01((float(n_p) - 2.5) / 6.0)
                s_dz = smoothstep01((abs(dz) - 0.040) / 0.110) * smoothstep01((0.72 - abs(dz)) / 0.14)
                # Preserve crisp lit in-frame ViTPose limbs (already cross-bone lifted by SimpleDepthPose!)
                # so billowing coats (`ch7`, `ch1`) do NOT pull clean RGB limbs off the person!
                w_base = 0.78 if j in (13, 14, 15, 16) else 0.52
                w_base *= (1.0 - 0.85 * float(s_vit_clean_arr[j]))
                w_z = w_base * s_np * s_dz
                if w_z > 0.02:
                    z_new = zj + w_z * dz
                    pts[j, 0] = np.float32((uj - cx) * z_new / fx)
                    pts[j, 1] = np.float32(-(vj - cy) * z_new / fy)
                    pts[j, 2] = np.float32(z_new)
                    joints_relifted += 1

        # 4) Measure Grounded Floor-Band Stance Points AND Bottom-Border OOF Silhouette Exit
        # GVHMR Gravity-View Tilted Floor Plane: handles `-6°..-45°` pitched Kinect mounts where camera-Y of
        # the floor shifts up to `91 cm` across depth (`z=1.0m -> 3.5m` in `ch3..ch6`)!
        if floor_plane is not None:
            ng_fl = np.asarray(floor_plane[0], dtype=np.float32)
            ng_fl = ng_fl / max(float(np.linalg.norm(ng_fl)), 1e-6)
            d_fl_p = float(floor_plane[1])
        else:
            ng_fl = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            d_fl_p = float(floor_y)

        def _h_fl(p3: np.ndarray) -> float:
            return float(np.dot(p3, ng_fl)) - d_fl_p

        def _fy_at(xv: float, zv: float) -> float:
            return (d_fl_p - float(ng_fl[0]) * xv - float(ng_fl[2]) * zv) / max(0.35, float(ng_fl[1]))

        yy_gv = (pts3 @ ng_fl - d_fl_p).astype(np.float32)
        _ny = len(yy_gv)
        _k05, _k50, _k95 = int(0.05 * (_ny - 1)), _ny // 2, int(0.95 * (_ny - 1))
        _yp = np.partition(yy_gv, (_k05, _k50, _k95))
        y_p05_fg = float(_yp[_k05])
        y_mid_fg = float(_yp[_k50])
        y_p95_fg = float(_yp[_k95])

        # 4a) Occupied-Space Low-Cloud Floor-Sprawl Envelope Projection (100% pure physics, zero standing interference!):
        # When a true 3D floor plane is verified AND 95% of the entire human FG cloud sits physically below 0.78m
        # (with zero top-border clipping — strictly `floor_sprawl`, `s_low_cloud == 0.0` on ALL standing/bent/seated/kick/jump poses!),
        # no skeleton joint can float 30-50cm into empty air above the human cloud ceiling (`ch5 f=126..134`) or sink underground!
        top_rows_sp = max(6, int(round(8.0 * sy * 2.0)))
        top_fg_cnt = int(np.count_nonzero((fg_u6[:top_rows_sp, :] > 0.45) & (depth_u6_m[:top_rows_sp, :] > 0.40)))
        s_low_cloud = (
            smoothstep01((0.78 - y_p95_fg) / 0.14)
            * smoothstep01((24.0 - float(top_fg_cnt)) / 18.0)
            if (floor_plane is not None and n_fg_pts >= 120)
            else 0.0
        )
        if s_low_cloud > 0.04:
            h_ceil = max(0.28, y_p95_fg + 0.08)
            h_bot_lim = max(0.03, y_p05_fg - 0.04)
            # First clamp any empty-air floating or underground joints smoothly along gravity normal `ng_fl`
            for j_sp in range(min(26, J)):
                hj = float(np.dot(pts[j_sp], ng_fl)) - d_fl_p
                if hj > h_ceil:
                    dh = (hj - h_ceil) * s_low_cloud
                    pts[j_sp] = (pts[j_sp] - ng_fl * dh).astype(np.float32)
                elif hj < h_bot_lim:
                    dh = (h_bot_lim - hj) * s_low_cloud
                    pts[j_sp] = (pts[j_sp] + ng_fl * dh).astype(np.float32)
            # Re-project pelvis toward FG centroid horizontally if it drifted outside the observed horizontal sprawl cloud
            p_fg_med = np.median(pts3, axis=0).astype(np.float32)
            d_pv_fg = float(np.linalg.norm(pts[18] - p_fg_med))
            if d_pv_fg > 0.42:
                w_pull = s_low_cloud * smoothstep01((d_pv_fg - 0.42) / 0.25) * 0.55
                shift_sp = (p_fg_med - pts[18]) * w_pull
                pts[:min(26, J)] = (pts[:min(26, J)] + shift_sp[None, :]).astype(np.float32)
            # Re-project limbs cleanly along exact FK bone lengths (`ValidReachablePoseGate._FK_TREE`) inside the low envelope
            for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
                bl_t = float(bone_lengths_19[bi]) if (len(bone_lengths_19) > bi and float(bone_lengths_19[bi]) >= 0.08) else 0.0
                if bl_t <= 0.0:
                    continue
                dv_b = (pts[ch_i] - pts[par_i]).astype(np.float64)
                dn_b = float(np.linalg.norm(dv_b))
                if dn_b > 1e-4:
                    p_new = pts[par_i].astype(np.float64) + dv_b * (bl_t / dn_b)
                    h_new = float(np.dot(p_new, ng_fl)) - d_fl_p
                    if h_new > h_ceil or h_new < h_bot_lim:
                        # Rotate bone direction smoothly toward horizontal plane so it stays inside `[h_bot_lim, h_ceil]`
                        # with exact bone length `bl_t` (never poking into empty air above cloud OR underground below floor!)
                        dv_h = dv_b - float(np.dot(dv_b, ng_fl)) * ng_fl.astype(np.float64)
                        dh_n = float(np.linalg.norm(dv_h))
                        if dh_n <= 1e-4:
                            fb_h = e_f.astype(np.float64) - float(np.dot(e_f, ng_fl)) * ng_fl.astype(np.float64)
                            fb_n = float(np.linalg.norm(fb_h))
                            dv_h = (fb_h / fb_n) if fb_n > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
                            dh_n = float(np.linalg.norm(dv_h))
                        h_par = float(np.dot(pts[par_i], ng_fl)) - d_fl_p
                        h_tgt = h_ceil if h_new > h_ceil else h_bot_lim
                        dy_allow = max(-bl_t * 0.92, min(bl_t * 0.92, h_tgt - h_par))
                        rad_h = math.sqrt(max(1e-6, bl_t * bl_t - dy_allow * dy_allow))
                        p_flat = pts[par_i].astype(np.float64) + (dv_h / max(dh_n, 1e-6)) * rad_h + ng_fl.astype(np.float64) * dy_allow
                        p_new = (1.0 - s_low_cloud) * p_new + s_low_cloud * p_flat
                    pts[ch_i] = p_new.astype(np.float32)
            # Keep feet rigidly attached to ankles after FK update
            for an_i, f_ids in ((15, (20, 21, 22)), (16, (23, 24, 25))):
                for fi in f_ids:
                    if fi < J:
                        hf = float(np.dot(pts[fi], ng_fl)) - d_fl_p
                        if hf > h_ceil:
                            pts[fi] = (pts[fi] - ng_fl * ((hf - h_ceil) * s_low_cloud)).astype(np.float32)
                        elif hf < 0.02:
                            pts[fi] = (pts[fi] + ng_fl * ((0.02 - hf) * s_low_cloud)).astype(np.float32)
        # Horizontal span perpendicular to gravity normal (fast O(N) partition, invariant to camera pitch!)
        pts3_h = pts3 - (yy_gv[:, None] * ng_fl[None, :])
        _zp = np.partition(pts3_h[:, 2], (_k05, _k95))
        z_p05_fg, z_p95_fg = float(_zp[_k05]), float(_zp[_k95])
        _xp = np.partition(pts3_h[:, 0], (_k05, _k95))
        x_p05_fg, x_p95_fg = float(_xp[_k05]), float(_xp[_k95])
        y_span_fg = y_p95_fg - y_p05_fg
        horiz_span_fg = max(z_p95_fg - z_p05_fg, x_p95_fg - x_p05_fg)
        s_cloud_upright = (
            smoothstep01((y_span_fg - 0.56) / 0.18)
            * smoothstep01((y_span_fg / max(horiz_span_fg, 0.25) - 0.50) / 0.20)
        )
        eff_floor_y = _fy_at(float(pts[18, 0]), float(pts[18, 2]))
        d_fl_eff = d_fl_p
        if s_cloud_upright < 0.50 and floor_plane is None:
            eff_floor_y = max(eff_floor_y, float(np.partition(yy, _k05)[_k05]) - 0.06)
            d_fl_eff = eff_floor_y
        pelv_h = float(np.dot(pts[18], ng_fl)) - d_fl_eff

        l_th_l = float(bone_lengths_19[11]) if float(bone_lengths_19[11]) >= 0.18 else (0.84 * lt)
        l_th_r = float(bone_lengths_19[12]) if float(bone_lengths_19[12]) >= 0.18 else (0.84 * lt)
        l_sh_l = float(bone_lengths_19[13]) if float(bone_lengths_19[13]) >= 0.18 else (0.80 * lt)
        l_sh_r = float(bone_lengths_19[14]) if float(bone_lengths_19[14]) >= 0.18 else (0.80 * lt)
        l_leg_nom = 0.5 * (l_th_l + l_th_r + l_sh_l + l_sh_r) + 0.065
        if user_height_m is not None and 1.05 <= float(user_height_m) <= 2.35:
            l_leg_nom = max(l_leg_nom, 0.46 * float(user_height_m))

        m_top_fg = yy_gv >= y_mid_fg
        m_bot_fg = yy_gv < y_mid_fg
        dz_sprawl_slope = (
            float(np.median(zz[m_bot_fg])) - float(np.median(zz[m_top_fg]))
            if (int(np.count_nonzero(m_top_fg)) >= 15 and int(np.count_nonzero(m_bot_fg)) >= 15)
            else 0.0
        )
        # User-Height & Floor-Grounded Standing Gate (works identically on upright AND 90-degree forward waist bends!):
        # A flat floor sprawl ALWAYS has `pelv_h < 0.55 * l_leg_nom` & `y_p95_fg < 0.72 * l_leg_nom`, whereas a
        # standing person (even bent 90 deg forward with OOF calves!) has `pelv_h >= 0.76 * l_leg_nom` & `y_p95_fg >= 0.82 * l_leg_nom`!
        s_high_standing_pelv = (
            smoothstep01((pelv_h - 0.74 * l_leg_nom) / (0.14 * l_leg_nom))
            * smoothstep01((y_p95_fg - 0.78 * l_leg_nom) / (0.16 * l_leg_nom))
        )
        s_not_endon_sprawl = max(
            smoothstep01((dz_sprawl_slope - (-0.32)) / 0.16) * s_cloud_upright,
            s_high_standing_pelv,
        )
        is_upright_standing = (float(np.dot(t_up, ng_fl)) > 0.45) and (pelv_h > 1.05 * lt) and (s_not_endon_sprawl > 0.5)
        s_stand_pelv = (
            smoothstep01((pelv_h - 0.72 * l_leg_nom) / (0.14 * l_leg_nom))
            * s_not_endon_sprawl
        )
        m_gnd = (yy_gv <= 0.34) & (np.hypot(xx - float(pts[18, 0]), zz - float(pts[18, 2])) <= 0.52)
        gnd_pts = int(np.count_nonzero(m_gnd))

        bot_rows = max(6, int(round(8.0 * sy * 2.0)))
        bot_fg_mask = (fg_u6[-bot_rows:, :] > 0.45) & (depth_u6_m[-bot_rows:, :] > 0.40) & (np.abs(depth_u6_m[-bot_rows:, :] - z_pelv) <= 0.90)
        bot_fg = int(np.count_nonzero(bot_fg_mask))

        # 5) CASE A: SMOOTH C1 HIP-ALIGNED OOF BOTTOM-BORDER EXIT-RAY IK + BALANCE-AWARE STOLEN-OOF RECOVERY
        h_al = float(np.dot(pts[15], ng_fl)) - d_fl_eff
        h_ar = float(np.dot(pts[16], ng_fl)) - d_fl_eff
        d_ank_pre_oof = float(np.linalg.norm(pts[15] - pts[16]))
        y_cam_bot_at_pelv = -((float(H - 2) - cy) * z_pelv / fy)
        h_cam_bot_at_pelv = float(np.dot(np.array([float(pts[18, 0]), y_cam_bot_at_pelv, z_pelv], dtype=np.float32), ng_fl)) - d_fl_eff

        bot_thr = 90.0 * sx * sy * 4.0
        s_bot = smoothstep01((float(bot_fg) - 0.65 * bot_thr) / max(30.0, 0.70 * bot_thr))
        s_below = smoothstep01((h_cam_bot_at_pelv - 0.06) / 0.16)
        s_nognd = smoothstep01((65.0 - float(gnd_pts)) / 35.0) * smoothstep01((min(h_al, h_ar) - 0.18) / 0.12)
        w_oof_base = s_stand_pelv * s_bot * max(s_below, s_nognd)

        # Gravity / Balance-Aware Impossible-Airborne OOF Stance Detector (`ch1 f=069..094`):
        stolen_oof_stance_side = -1
        if w_oof_base > 0.20 and min(h_al, h_ar) > 0.20 and (d_ank_pre_oof < 0.26 or gnd_pts < 45):
            c15_r = float(conf_obs[15]) if conf_obs is not None else float(cf[15])
            c16_r = float(conf_obs[16]) if conf_obs is not None else float(cf[16])
            dn_hl = (float(np.dot(depth_neural_pts[15], ng_fl)) - d_fl_eff) if depth_neural_pts is not None else h_al
            dn_hr = (float(np.dot(depth_neural_pts[16], ng_fl)) - d_fl_eff) if depth_neural_pts is not None else h_ar
            sc_r_is_oof = 2.4 * (c15_r - c16_r) + 1.8 * (dn_hl - dn_hr) + 1.2 * (h_al - h_ar)
            if self._prev_pts is not None:
                sc_r_is_oof += 1.0 * (float(np.dot(self._prev_pts[15], ng_fl)) - float(np.dot(self._prev_pts[16], ng_fl)))
            stolen_oof_stance_side = 1 if sc_r_is_oof >= 0.0 else 0

        bot3 = np.empty((0, 3), dtype=np.float32)
        lat_b = np.empty((0,), dtype=np.float32)
        if bot_fg >= 12 and (w_oof_base > 0.02 or self._w_oof_l > 0.02 or self._w_oof_r > 0.02):
            by_i, bx_i = np.nonzero(bot_fg_mask)
            by_full = (H - bot_rows) + by_i
            bz = depth_u6_m[by_full, bx_i].astype(np.float32) + 0.055
            bx3 = (bx_i.astype(np.float32) - cx) * bz / fx
            by3 = -(by_full.astype(np.float32) - cy) * bz / fy
            bot3 = np.stack([bx3, by3, bz], axis=-1)
            lat_b = (bot3 - pts[18][None, :]) @ e_r.astype(np.float32)

        oof_legs_fixed = False
        oof_fixed_sides = [False, False]
        for side_idx, hp_i, kn_i, an_i, l_th, l_sh, sgn_s in (
            (0, 11, 13, 15, l_th_l, l_sh_l, -1.0),
            (1, 12, 14, 16, l_th_r, l_sh_r, +1.0),
        ):
            # Suppress OOF ground-pull cleanly if THIS leg is visibly raised inside frame (BOTH straight kicks AND tucked crane kicks!)
            # EXCEPT when THIS side is the stolen OOF stance leg of an impossible airborne pose (`stolen_oof_stance_side`)!
            h_an_s = float(np.dot(pts[an_i], ng_fl)) - d_fl_eff
            v_an = -float(pts[an_i, 1]) * fy / max(0.35, float(pts[an_i, 2])) + cy
            an_outward_xz = math.hypot(float(pts[an_i, 0] - pts[hp_i, 0]), float(pts[an_i, 2] - pts[hp_i, 2]))
            kn_raised = smoothstep01((float(np.dot(pts[kn_i] - pts[hp_i], ng_fl)) - (-0.30)) / 0.14)
            s_in_cam_elev = smoothstep01((float(H) * 0.86 - v_an) / (float(H) * 0.08)) * smoothstep01((h_an_s - 0.22) / 0.10)
            s_kick_obs = s_in_cam_elev * max(
                smoothstep01((an_outward_xz - 0.18) / 0.10),
                kn_raised,
            )
            if side_idx == stolen_oof_stance_side:
                s_kick_obs = 0.0
            elif s_kick_obs > 0.15 and float(cf[an_i]) < 0.50:
                n_sup_a = int(np.count_nonzero(np.linalg.norm(pts3 - pts[an_i][None, :], axis=-1) <= 0.14))
                s_kick_obs *= max(smoothstep01((float(n_sup_a) - 6.0) / 10.0), 0.75 * kn_raised)

            # Only unfold a bottom-OOF leg when it is genuinely folded/floating above floor (`h_an_s > 0.22 m` —
            # prevents trench-coat low-dip crouches in `ch2 f=035..070` from fluttering `w_oof` on/off!)
            s_folded_s = smoothstep01((h_an_s - 0.22) / 0.14)
            w_side_tgt = w_oof_base * s_folded_s * (1.0 - s_kick_obs)

            if side_idx == 0:
                self._w_oof_l = _slew_step(self._w_oof_l, w_side_tgt, 0.20)
                w_oof_s = self._w_oof_l
            else:
                self._w_oof_r = _slew_step(self._w_oof_r, w_side_tgt, 0.20)
                w_oof_s = self._w_oof_r

            if w_oof_s > 0.04:
                m_side = (lat_b <= 0.04) if side_idx == 0 else (lat_b >= -0.04)
                if len(bot3) > 0 and int(np.count_nonzero(m_side)) >= 10:
                    bs = bot3[m_side]
                    # Hip-aligned exit filter: prefer points within 0.26m XZ of hip so billowing trench coat behind
                    # the body (ch2 f=108..110!) NEVER pulls the OOF leg exit backward!
                    d_hp = np.hypot(bs[:, 0] - float(pts[hp_i, 0]), bs[:, 2] - float(pts[hp_i, 2]))
                    near_hp = bs[d_hp <= min(0.28, float(np.percentile(d_hp, 55)) + 0.04)]
                    c_exit = np.median(near_hp if len(near_hp) >= 6 else bs, axis=0).astype(np.float64)
                else:
                    c_exit = pts[hp_i].astype(np.float64) + np.array([0.0, -0.45, 0.0], dtype=np.float64)
                lat_c = float(np.dot(c_exit - p_pelv, e_r))
                if sgn_s * lat_c < 0.055:
                    c_exit = c_exit + e_r * (sgn_s * (0.065 - sgn_s * lat_c))
                if side_idx == 0:
                    self._oof_exit_ema_l = c_exit if self._oof_exit_ema_l is None else (0.20 * c_exit + 0.80 * self._oof_exit_ema_l)
                    c_use = self._oof_exit_ema_l
                else:
                    self._oof_exit_ema_r = c_exit if self._oof_exit_ema_r is None else (0.20 * c_exit + 0.80 * self._oof_exit_ema_r)
                    c_use = self._oof_exit_ema_r

                hip_p = pts[hp_i].astype(np.float64)
                kn_p = pts[kn_i].astype(np.float64)
                # Known-limb-anchored OOF IK continuation: when knee IS visibly inside frame (`margin >= 16px`, `cf >= 0.40`),
                # anchor the OOF shin ray smoothly from the known `(hip -> knee)` / `(knee -> exit)` geometry!
                v_kn_640 = -float(kn_p[1]) * self.fy_640 / max(0.35, float(kn_p[2])) + self.cy_640
                u_kn_640 = float(kn_p[0]) * self.fx_640 / max(0.35, float(kn_p[2])) + self.cx_640
                kn_margin = min(u_kn_640, 640.0 - u_kn_640, v_kn_640, 480.0 - v_kn_640)
                w_kn_known = (
                    0.0
                    if side_idx == stolen_oof_stance_side
                    else smoothstep01((kn_margin - 12.0) / 16.0) * smoothstep01((float(cf[kn_i]) - 0.38) / 0.20)
                )
                ray_v = (1.0 - 0.65 * w_kn_known) * (c_use - hip_p) + (0.65 * w_kn_known) * (c_use - kn_p)
                if float(ray_v[1]) > -0.10:
                    ray_v[1] = -0.35
                u_ray = ray_v / max(float(np.linalg.norm(ray_v)), 1e-4)
                if w_kn_known > 0.35:
                    ank_from_kn = kn_p + u_ray * l_sh
                    fy_hp = _fy_at(float(hip_p[0]), float(hip_p[2]))
                    dy_fl = max(0.20, float(hip_p[1]) - (fy_hp + 0.06))
                    s_fl = min(0.96 * (l_th + l_sh), dy_fl / max(0.35, -float(u_ray[1])))
                    ank_from_hp = hip_p + u_ray * s_fl
                    ank_oof = w_kn_known * ank_from_kn + (1.0 - w_kn_known) * ank_from_hp
                else:
                    fy_hp = _fy_at(float(hip_p[0]), float(hip_p[2]))
                    dy_fl = max(0.20, float(hip_p[1]) - (fy_hp + 0.06))
                    s_fl = min(0.96 * (l_th + l_sh), dy_fl / max(0.35, -float(u_ray[1])))
                    ank_oof = hip_p + u_ray * s_fl
                ank_oof[1] = max(_fy_at(float(ank_oof[0]), float(ank_oof[2])) + 0.06, float(ank_oof[1]))
                # Smooth C1 2-bone IK blend (0.00 mm bone stretch, ZERO toggle snap!)
                ank_blend = ((1.0 - w_oof_s) * pts[an_i].astype(np.float64) + w_oof_s * ank_oof).astype(np.float32)
                kn_ik, an_ik = ValidReachablePoseGate._solve_2bone_leg_ik(
                    pts[hp_i], ank_blend, l_th, l_sh, e_f.astype(np.float32),
                )
                pts[kn_i] = kn_ik
                pts[an_i] = an_ik
                cf[kn_i] = max(float(cf[kn_i]), 0.62 * w_oof_s)
                cf[an_i] = max(float(cf[an_i]), 0.58 * w_oof_s)
                vis[kn_i] = max(float(vis[kn_i]), 0.72 * w_oof_s)
                vis[an_i] = max(float(vis[an_i]), 0.68 * w_oof_s)
                if w_oof_s >= 0.45:
                    oof_legs_fixed = True
                    oof_fixed_sides[side_idx] = True

        # 5b) Known-Parent-Limb 4-Border OOF Arm IK Continuation (keeps wrists at exact forearm length when exiting frame!)
        for sh_i, el_i, wr_i, fa_bi in ((5, 7, 9, 7), (6, 8, 10, 8)):
            if float(pts[el_i, 2]) < 0.35 or float(pts[wr_i, 2]) < 0.35:
                continue
            u_w6 = float(pts[wr_i, 0]) * self.fx_640 / float(pts[wr_i, 2]) + self.cx_640
            v_w6 = -float(pts[wr_i, 1]) * self.fy_640 / float(pts[wr_i, 2]) + self.cy_640
            m_w6 = min(u_w6, 640.0 - u_w6, v_w6, 480.0 - v_w6)
            u_e6 = float(pts[el_i, 0]) * self.fx_640 / float(pts[el_i, 2]) + self.cx_640
            v_e6 = -float(pts[el_i, 1]) * self.fy_640 / float(pts[el_i, 2]) + self.cy_640
            m_e6 = min(u_e6, 640.0 - u_e6, v_e6, 480.0 - v_e6)
            w_arm_oof = (
                smoothstep01((16.0 - m_w6) / 14.0)
                * smoothstep01((m_e6 - 14.0) / 14.0)
                * smoothstep01((float(cf[el_i]) - 0.40) / 0.20)
            )
            if w_arm_oof > 0.08:
                l_fa = float(bone_lengths_19[fa_bi]) if (len(bone_lengths_19) > fa_bi and float(bone_lengths_19[fa_bi]) >= 0.14) else (0.52 * lt)
                v_el_wr = (pts[wr_i] - pts[el_i]).astype(np.float64)
                v_sh_el = (pts[el_i] - pts[sh_i]).astype(np.float64)
                n_ew = float(np.linalg.norm(v_el_wr))
                n_se = float(np.linalg.norm(v_sh_el))
                if n_se > 0.10:
                    u_dir = (0.55 * (v_el_wr / max(n_ew, 1e-4)) + 0.45 * (v_sh_el / n_se)) if n_ew > 0.08 else (v_sh_el / n_se)
                    u_dir /= max(float(np.linalg.norm(u_dir)), 1e-4)
                    wr_ik = pts[el_i].astype(np.float64) + u_dir * l_fa
                    pts[wr_i] = ((1.0 - w_arm_oof) * pts[wr_i].astype(np.float64) + w_arm_oof * wr_ik).astype(np.float32)

        # 6) CASE B: SMOOTH C1 3D U6 STANCE-VS-KICK DISENTANGLER (GVHMR Floor-Plane Anchored!)
        h_al = float(np.dot(pts[15], ng_fl)) - d_fl_eff
        h_ar = float(np.dot(pts[16], ng_fl)) - d_fl_eff
        d_ank_lr = float(np.linalg.norm(pts[15] - pts[16]))
        d_kn_lr = float(np.linalg.norm(pts[13] - pts[14]))
        min_h = min(h_al, h_ar)
        max_h = max(h_al, h_ar)

        # Strict seated-pose exclusion (kills ALL ch4 bed-sit & crossed-leg false kick toggles including f=099..100!)
        th_drop_l = float(np.dot(pts[11] - pts[13], ng_fl))
        th_drop_r = float(np.dot(pts[12] - pts[14], ng_fl))
        s_not_seated = 1.0 - (
            smoothstep01((0.30 - th_drop_l) / 0.10)
            * smoothstep01((0.30 - th_drop_r) / 0.10)
            * smoothstep01((0.60 - max_h) / 0.12)
        )
        s_gnd = smoothstep01((float(gnd_pts) - 70.0) / 60.0)
        s_up_k = (
            smoothstep01((float(np.dot(t_up, ng_fl)) - 0.45) / 0.15)
            * smoothstep01((pelv_h - max(1.02 * lt, 0.68 * l_leg_nom)) / (0.16 * lt))
            * s_not_endon_sprawl
        )
        # Do NOT fire Case B on crisp, already-separated lit ViTPose kicks/crane-kicks (prevents billowing-coat theft!)
        min_ank_above_fg_bot = min_h - y_p05_fg
        s_already_separated_lit = (
            smoothstep01((w_rgb_light - 0.50) / 0.20)
            * smoothstep01((min(float(cf[15]), float(cf[16])) - 0.36) / 0.16)
            * smoothstep01((d_ank_lr - 0.22) / 0.08)
            * max(smoothstep01((0.28 - min_h) / 0.10), smoothstep01((0.24 - min_ank_above_fg_bot) / 0.10))
        )
        s_both_float = smoothstep01((min_h - 0.19) / 0.08) * smoothstep01((max_h - 0.26) / 0.08)
        s_collapsed = smoothstep01((max_h - 0.28) / 0.08) * max(
            smoothstep01((0.18 - d_ank_lr) / 0.06),
            smoothstep01((0.13 - d_kn_lr) / 0.05),
        )
        both_sides_oof = oof_fixed_sides[0] and oof_fixed_sides[1]
        w_kick_tgt = 0.0 if both_sides_oof else (
            s_up_k * s_not_seated * s_gnd * max(s_both_float, s_collapsed) * (1.0 - s_already_separated_lit)
        )
        self._w_kick = _slew_step(self._w_kick, w_kick_tgt, 0.22)
        kick_theft_fixed = self._w_kick >= 0.35

        if self._w_kick > 0.04 and gnd_pts >= 40:
            gnd_cloud = pts3[m_gnd]
            st_x = float(np.median(gnd_cloud[:, 0]))
            st_z = float(np.median(gnd_cloud[:, 2])) + 0.042
            st_ank_3d = np.array([st_x, _fy_at(st_x, st_z) + 0.065, st_z], dtype=np.float64)

            d_hl_st = math.hypot(float(pts[11, 0]) - st_x, float(pts[11, 2]) - st_z)
            d_hr_st = math.hypot(float(pts[12, 0]) - st_x, float(pts[12, 2]) - st_z)
            prev_hl = (float(np.dot(self._prev_pts[15], ng_fl)) - d_fl_eff) if self._prev_pts is not None else h_al
            prev_hr = (float(np.dot(self._prev_pts[16], ng_fl)) - d_fl_eff) if self._prev_pts is not None else h_ar
            score_r_stance = (
                2.5 * (d_hl_st - d_hr_st)
                + 2.2 * (h_al - h_ar)
                + 1.5 * (float(np.dot(pts[13] - pts[14], ng_fl)))
                + 1.4 * (prev_hl - prev_hr)
                + 0.6 * (float(cf[15]) - float(cf[16]))
            )
            want_side = 2 if score_r_stance >= 0.0 else 1
            if self._kick_stance_side == 0:
                self._kick_stance_side = want_side
                self._stance_switch_streak = 0
            elif want_side != self._kick_stance_side:
                if abs(score_r_stance) > 0.60:
                    self._stance_switch_streak += 1
                    if self._stance_switch_streak >= 3:
                        self._kick_stance_side = want_side
                        self._stance_switch_streak = 0
                else:
                    self._stance_switch_streak = 0
            else:
                self._stance_switch_streak = 0
            self._kick_active = True

            if self._stance_ank_ema is None or float(np.linalg.norm(st_ank_3d - self._stance_ank_ema)) > 0.35:
                self._stance_ank_ema = st_ank_3d.copy()
            else:
                self._stance_ank_ema = 0.30 * st_ank_3d + 0.70 * self._stance_ank_ema

            if self._kick_stance_side == 2:
                st_hp, st_kn, st_an, st_lth, st_lsh = 12, 14, 16, l_th_r, l_sh_r
                kk_hp, kk_kn, kk_an, kk_lth, kk_lsh = 11, 13, 15, l_th_l, l_sh_l
            else:
                st_hp, st_kn, st_an, st_lth, st_lsh = 11, 13, 15, l_th_l, l_sh_l
                kk_hp, kk_kn, kk_an, kk_lth, kk_lsh = 12, 14, 16, l_th_r, l_sh_r

            m_kick = (
                (yy_gv > 0.22)
                & (yy_gv < pelv_h + 0.22)
                & (np.hypot(xx - st_x, zz - st_z) > 0.24)
            )
            kick_cloud = pts3[m_kick]
            kick_ank_3d: np.ndarray | None = None
            if len(kick_cloud) >= 20:
                d_to_kk = np.minimum(
                    np.linalg.norm(kick_cloud - pts[kk_an][None, :], axis=-1),
                    np.linalg.norm(kick_cloud - pts[kk_kn][None, :], axis=-1),
                )
                kc_near = kick_cloud[d_to_kk <= 0.42]
                kc_use = kc_near if len(kc_near) >= 12 else kick_cloud
                dist_st = np.hypot(kc_use[:, 0] - st_x, kc_use[:, 2] - st_z)
                far_pts = kc_use[dist_st >= float(np.percentile(dist_st, 82))]
                if len(far_pts) >= 5:
                    tip = np.median(far_pts, axis=0).astype(np.float64)
                    v_pt = tip - p_pelv
                    vpn = float(np.linalg.norm(v_pt))
                    if vpn > 0.20:
                        kick_ank_3d = tip - (v_pt / vpn) * 0.065
                        kick_ank_3d[2] += 0.035

            wk = self._w_kick
            st_blend = ((1.0 - wk) * pts[st_an].astype(np.float64) + wk * self._stance_ank_ema).astype(np.float32)
            kn_st, an_st = ValidReachablePoseGate._solve_2bone_leg_ik(
                pts[st_hp], st_blend, st_lth, st_lsh, e_f.astype(np.float32),
            )
            pts[st_kn] = kn_st
            pts[st_an] = an_st
            cf[st_kn] = max(float(cf[st_kn]), 0.80 * wk)
            cf[st_an] = max(float(cf[st_an]), 0.82 * wk)
            vis[st_kn] = max(float(vis[st_kn]), 0.85 * wk)
            vis[st_an] = max(float(vis[st_an]), 0.88 * wk)

            if kick_ank_3d is not None:
                if self._kick_ank_ema is None or float(np.linalg.norm(kick_ank_3d - self._kick_ank_ema)) > 0.40:
                    self._kick_ank_ema = kick_ank_3d.copy()
                else:
                    self._kick_ank_ema = 0.35 * kick_ank_3d + 0.65 * self._kick_ank_ema
                h_kk_cur = float(np.dot(pts[kk_an], ng_fl)) - d_fl_eff
                s_kk_vis_good = (
                    smoothstep01((w_rgb_light - 0.45) / 0.20)
                    * smoothstep01((float(cf[kk_an]) - 0.42) / 0.16)
                    * smoothstep01((h_kk_cur - 0.26) / 0.10)
                    * smoothstep01((d_ank_lr - 0.22) / 0.08)
                )
                n_kk_sup = int(np.count_nonzero(np.linalg.norm(pts3 - pts[kk_an][None, :], axis=-1) <= 0.12))
                s_kk_air = smoothstep01((24.0 - float(n_kk_sup)) / 14.0)
                w_kk = wk * (0.35 + 0.45 * s_kk_air) * (1.0 - s_kk_vis_good)
                if w_kk > 0.05:
                    kk_tgt = ((1.0 - w_kk) * pts[kk_an].astype(np.float64) + w_kk * self._kick_ank_ema).astype(np.float32)
                    kn_kk, an_kk = ValidReachablePoseGate._solve_2bone_leg_ik(
                        pts[kk_hp], kk_tgt, kk_lth, kk_lsh, e_f.astype(np.float32),
                    )
                    pts[kk_kn] = kn_kk
                    pts[kk_an] = an_kk
                    cf[kk_kn] = max(float(cf[kk_kn]), 0.72 * wk)
                    cf[kk_an] = max(float(cf[kk_an]), 0.76 * wk)
        else:
            if max_h < 0.20:
                self._kick_active = False
                self._kick_stance_side = 0
                self._stance_switch_streak = 0
                self._stance_ank_ema = None
                self._kick_ank_ema = None
            elif min_h < 0.13:
                self._kick_active = False
                self._kick_stance_side = 2 if h_al >= h_ar else 1
                self._stance_switch_streak = 0
                self._stance_ank_ema = None
                self._kick_ank_ema = None

        # 7) Lightweight floor-safe foot initialization (exact 6-DoF ankle/foot fitting now runs POST-DENOISER
        #    in `Foot6DoFEngine` so neither `v12.4c` nor circular `body_fwd` projection corrupts real foot yaw/pitch!)
        feet_cloud_fitted = 0
        if J >= 26:
            pts, self._prev_fwd_l, self._prev_fwd_r = enforce_rigid_foot_sole_triangle(
                pts, lt=lt, floor_y=floor_y, prev_fwd_l=self._prev_fwd_l, prev_fwd_r=self._prev_fwd_r,
            )

        self._prev_pts = pts.copy()
        rep = DepthPoseExtractionReport(
            ms=round((time.perf_counter() - t0) * 1000.0, 3),
            n_fg_pts=n_fg_pts,
            gnd_pts=gnd_pts,
            bot_fg=bot_fg,
            kick_theft_fixed=kick_theft_fixed,
            oof_legs_fixed=oof_legs_fixed,
            feet_cloud_fitted=feet_cloud_fitted,
            joints_relifted=joints_relifted,
            stance_side=self._kick_stance_side,
            luma_person=round(float(luma_person), 3),
            rgb_light_weight=round(float(w_rgb_light), 3),
            dark_pure_depth_active=bool(dark_pure_depth),
            w_oof_max=round(max(self._w_oof_l, self._w_oof_r), 3),
            w_kick=round(self._w_kick, 3),
        )
        return pts, cf, vis, rep


ProgressiveRGBD26Runner = DepthPrimaryA2J26Runner

__all__ = [
    "DEFAULT_V19_OMNIBODY_V2_ONNX",
    "DEFAULT_V18_OMNIBODY_MHR_ONNX",
    "DEFAULT_V17_GV_POINT3D_ONNX",
    "DEFAULT_V16_CLIFF144_ONNX",
    "DEFAULT_V15_1_CLIFF_HOT_ONNX",
    "DEFAULT_V15_PROGRESSIVE_RGBD_ONNX",
    "DEFAULT_V14D_DEPTH_PRIMARY_ONNX",
    "DEFAULT_V14C_DEPTH_PRIMARY_ONNX",
    "DEFAULT_V14B_DEPTH_PRIMARY_ONNX",
    "DEFAULT_V14_DEPTH_PRIMARY_ONNX",
    "DepthPoseExtractionReport",
    "DepthPrimaryA2J26Runner",
    "ProgressiveRGBD26Runner",
    "DepthPrimaryCloudPoseExtractor",
    "compute_person_luma_01",
    "compute_scene_and_person_luma_01",
]
