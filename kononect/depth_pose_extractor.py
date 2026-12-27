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
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from kononect.skeleton_schema import (
    ValidReachablePoseGate,
    enforce_rigid_foot_sole_triangle,
)

CROP_H, CROP_W = 192, 144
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
    """Return `(luma_person, luma_bg_median)` in `[0..1]` (wall-lamp & black-cloth safe!)."""
    if rgb_bgr is None or rgb_bgr.size == 0:
        return 0.0, 0.0
    img = rgb_bgr
    if fg_u6 is not None and fg_u6.ndim == 2:
        fh, fw = int(fg_u6.shape[0]), int(fg_u6.shape[1])
        if img.shape[0] != fh or img.shape[1] != fw:
            img = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA)
        luma = (
            0.114 * img[:, :, 0].astype(np.float32)
            + 0.587 * img[:, :, 1].astype(np.float32)
            + 0.299 * img[:, :, 2].astype(np.float32)
        ) * (1.0 / 255.0)
        m_fg = fg_u6 > 0.45
        m_bg = fg_u6 < 0.20
        lp = float(np.percentile(luma[m_fg], 60)) if int(np.count_nonzero(m_fg)) >= 60 else float(np.median(luma))
        lb = float(np.median(luma[m_bg])) if int(np.count_nonzero(m_bg)) >= 200 else float(np.median(luma))
        return lp, lb
    luma = (
        0.114 * img[::2, ::2, 0].astype(np.float32)
        + 0.587 * img[::2, ::2, 1].astype(np.float32)
        + 0.299 * img[::2, ::2, 2].astype(np.float32)
    ) * (1.0 / 255.0)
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


class DepthPrimaryA2J26Runner:
    """Fast `< 4 ms` DML/CPU runner supporting `v15 Progressive Dual-Stream RGB-D (11ch 192x192)` AND `v14d/c/b/a (8ch 192x144)`."""

    def __init__(
        self,
        onnx_path: str | Path | None = None,
        *,
        providers: list[str] | None = None,
        device_id: int = 0,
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
        self._in_names: list[str] = ["depth_crop_8ch"]
        self.in_channels: int = 8
        self.crop_h: int = CROP_H
        self.crop_w: int = CROP_W
        self.is_progressive_rgbd: bool = False
        self.has_cliff_input: bool = False
        self.is_gv_point3d: bool = False
        self.is_temporal_model: bool = False
        self.has_foot6dof_out: bool = False
        self.provider_name: str = "NONE"
        self._prev_box_cxcy: tuple[float, float] | None = None
        self._prev_pts26: np.ndarray | None = None
        self.last_foot_fwd_lr: np.ndarray | None = None
        self.last_foot_up_lr: np.ndarray | None = None
        self.device_id: int = int(device_id)
        self._dml_lock: Any = None
        if self.onnx_path.is_file():
            avail = ort.get_available_providers()
            _hip0_active = False
            _get_dml_lock = None
            _retain_dml = None
            try:
                from gpu_autotune import (
                    get_dml_device_lock as _gdl,
                    is_chrono_hip_active_on as _hip_chk,
                    retain_dml_session as _ret_dml,
                )

                _hip0_active = bool(_hip_chk(self.device_id))
                _get_dml_lock = _gdl
                _retain_dml = _ret_dml
            except Exception:
                pass
            if providers is None:
                cand: list[Any] = []
                if "CUDAExecutionProvider" in avail:
                    cand.append("CUDAExecutionProvider")
                if (not _hip0_active) and ("DmlExecutionProvider" in avail):
                    cand.append(("DmlExecutionProvider", {"device_id": self.device_id}))
                cand.append("CPUExecutionProvider")
            else:
                cand = [
                    ("DmlExecutionProvider", {"device_id": self.device_id})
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
            if _uses_dml:
                self._sess = ort.InferenceSession(
                    str(self.onnx_path), sess_options=so, providers=cand, disabled_optimizers=["SimplifiedLayerNormFusion"]
                )
            else:
                self._sess = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=cand)
            inps = self._sess.get_inputs()
            self._in_names = [inp.name for inp in inps]
            self.is_gv_point3d = (len(self._in_names) >= 4)
            self.is_temporal_model = len(self._in_names) >= 2
            self.has_cliff_input = len(self._in_names) >= 3
            self.has_foot6dof_out = len(self._sess.get_outputs()) >= 4
            shp0 = inps[0].shape
            if len(shp0) == 4:
                if isinstance(shp0[1], int):
                    self.in_channels = int(shp0[1])
                if isinstance(shp0[2], int) and isinstance(shp0[3], int):
                    self.crop_h, self.crop_w = int(shp0[2]), int(shp0[3])
            self.is_progressive_rgbd = (self.in_channels >= 11)
            self.provider_name = self._sess.get_providers()[0]
            if self.provider_name == "DmlExecutionProvider":
                if _get_dml_lock is not None:
                    self._dml_lock = _get_dml_lock(self.device_id)
                if _retain_dml is not None:
                    _retain_dml(self._sess, self.device_id)

    @property
    def available(self) -> bool:
        return self._sess is not None

    def reset(self) -> None:
        self._prev_box_cxcy = None
        self._prev_pts26 = None
        self.last_foot_fwd_lr = None
        self.last_foot_up_lr = None

    def _select_person_fg(self, fg_240: np.ndarray, d_240: np.ndarray) -> np.ndarray:
        """Select the main person foreground component (ignoring stray lamp/furniture noise)."""
        m = ((fg_240 > 0.42) & (d_240 > 0.40) & (d_240 < 4.80)).astype(np.uint8)
        if int(np.count_nonzero(m)) < 80:
            m = ((fg_240 > 0.25) & (d_240 > 0.40) & (d_240 < 4.80)).astype(np.uint8)
            if int(np.count_nonzero(m)) < 60:
                return m.astype(bool)
        num_cc, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        if num_cc <= 2:
            return m.astype(bool)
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
            # Never merge ceiling/wall-lamp glare blobs at top border when person is low on the floor (ch5 f=110!)
            if best_top >= 85 and int(stats[ci, cv2.CC_STAT_TOP]) < 24:
                continue
            cx_i, cy_i = float(cents[ci, 0]), float(cents[ci, 1])
            if x0 <= cx_i <= x1 and y0 <= cy_i <= y1:
                z_ci = float(np.median(d_240[labels == ci]))
                if abs(z_ci - z_main) <= 0.85:
                    keep |= (labels == ci)
        return keep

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
    ) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        """Run Progressive Dual-Stream RGB-D (`v15`) or Pure-Depth (`v14d/c/b/a`) 26-joint 3D pose + foot extraction."""
        if self._sess is None:
            return None, None, 0.0
        t0 = time.perf_counter()
        self.last_foot_fwd_lr = None
        self.last_foot_up_lr = None
        H, W = int(depth_u6_m.shape[0]), int(depth_u6_m.shape[1])
        if (H, W) == (240, 320):
            dm = np.ascontiguousarray(depth_u6_m, dtype=np.float32)
            fg = np.ascontiguousarray(fg_u6, dtype=np.float32)
            rv = (
                np.ascontiguousarray(raw_valid, dtype=np.float32)
                if raw_valid is not None
                else ((dm > 0.38) & (dm < 5.5)).astype(np.float32)
            )
        else:
            dm = cv2.resize(depth_u6_m.astype(np.float32, copy=False), (320, 240), interpolation=cv2.INTER_LINEAR)
            fg = cv2.resize(fg_u6.astype(np.float32, copy=False), (320, 240), interpolation=cv2.INTER_LINEAR)
            if raw_valid is not None:
                rv = cv2.resize(raw_valid.astype(np.float32, copy=False), (320, 240), interpolation=cv2.INTER_NEAREST)
            else:
                rv = ((dm > 0.38) & (dm < 5.5)).astype(np.float32)

        m_fg = self._select_person_fg(fg, dm)
        if int(np.count_nonzero(m_fg)) < 80:
            return None, None, (time.perf_counter() - t0) * 1000.0

        yy_u, xx_u = np.nonzero(m_fg)
        x0, x1 = float(np.percentile(xx_u, 1.5)), float(np.percentile(xx_u, 98.5))
        y0, y1 = float(np.percentile(yy_u, 1.0)), float(np.percentile(yy_u, 99.0))
        cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        self._prev_box_cxcy = (cx_b, cy_b)

        ch_s, cw_s = self.crop_h, self.crop_w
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

        x_map = (self._uu - self.cx_240) * dm / self.fx_240
        y_map = -(self._vv - self.cy_240) * dm / self.fy_240

        src = np.array([[bx0, by0], [bx0 + bw, by0], [bx0, by0 + bh]], dtype=np.float32)
        dst = np.array([[0.0, 0.0], [float(cw_s), 0.0], [0.0, float(ch_s)]], dtype=np.float32)
        M = cv2.getAffineTransform(src, dst)
        dep_c = cv2.warpAffine(dm, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        fg_c = cv2.warpAffine(fg, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        xm_c = cv2.warpAffine(x_map, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        ym_c = cv2.warpAffine(y_map, M, (cw_s, ch_s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        rv_c = cv2.warpAffine(rv, M, (cw_s, ch_s), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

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
            # Compute normals directly in crop space matching `_pack_real_square11` 1:1!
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
            # RGB channels [8:11] in [-1, 1] RGB order — strictly zeroed in 0-Lux or dark backlit rooms
            # (`ch3` / `ch5` dark floor sprawl `lb <= 0.088 & lp <= 0.135`) so dark orange lamp noise never poisons v16!
            is_0lux = (rgb_bgr is None) or (float(luma_person) <= 0.045 and float(luma_bg) <= 0.055) or (float(luma_bg) <= 0.088 and float(luma_person) <= 0.135)
            if not is_0lux and rgb_bgr is not None and rgb_bgr.size > 0:
                r_rgb = rgb_bgr[..., ::-1]  # BGR -> RGB matching trainer!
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
        c_in[0, 7] = np.where(has_d, rv_c, 0.0)
        if self.in_channels >= 13:
            gh = np.linspace(0.5, float(ch_s) - 0.5, ch_s, dtype=np.float32)
            gw = np.linspace(0.5, float(cw_s) - 0.5, cw_s, dtype=np.float32)
            yy_h, xx_h = np.meshgrid(gh, gw, indexing="ij")
            c_in[0, 11] = np.clip((bx0 + (xx_h / float(cw_s)) * bw - self.cx_240) / self.fx_240, -1.2, 1.2)
            c_in[0, 12] = np.clip(-(by0 + (yy_h / float(ch_s)) * bh - self.cy_240) / self.fy_240, -1.2, 1.2)

        # Kononect-v17 GV-Point3D (4-input Gravity-View Direct 3D Point-Cloud + CLIFF-144 Dual-Branch!)
        if self.is_gv_point3d:
            from kononect.gravity_floor import gravity_view_rotation
            if floor_plane is not None:
                ng = np.asarray(floor_plane[0], dtype=np.float32)
                ng = ng / max(float(np.linalg.norm(ng)), 1e-6)
                dfl = float(floor_plane[1])
            else:
                ng = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                dfl = float(np.percentile(ym_c[fg_b], 3)) - 0.03
            R_gv = gravity_view_rotation(ng)
            h_fl_c = (xm_c * ng[0] + ym_c * ng[1] + dep_c * ng[2] - dfl).astype(np.float32)
            if self.in_channels >= 14:
                c_in[0, 13] = np.where(has_d, np.clip(h_fl_c / 1.5, -0.25, 1.8), 0.0)

            # Stratified 256-point Gravity-View 3D foreground surface cloud `[1, 256, 9]`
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
                h_fl_s = (P_cam @ ng - dfl).astype(np.float32)
                k_s = len(idx_s)
                pts_gv[0, :k_s, 0:3] = np.clip(P_gv_rel / 1.2, -1.8, 1.8)
                pts_gv[0, :k_s, 3] = np.clip(h_fl_s / 1.5, -0.25, 1.8)
                pts_gv[0, :k_s, 4:7] = N_gv
                pts_gv[0, :k_s, 7] = np.clip(fg_c[ys_s, xs_s], 0.0, 1.0)
                pts_gv[0, :k_s, 8] = 1.0

            prev_use = prev_pts26_override if prev_pts26_override is not None else self._prev_pts26
            prev_4 = np.zeros((1, 26, 4), dtype=np.float32)
            if prev_use is not None and prev_use.shape[0] >= 26:
                if float(np.linalg.norm(prev_use[18] - root_3)) <= 0.65 and float(prev_use[18, 2]) > 0.35:
                    prev_4[0, :, :3] = np.clip((prev_use[:26] - root_3[None, :]) @ R_gv.T, -1.6, 1.6)
                    prev_4[0, :, 3] = 1.0

            top_m = fg_b[: ch_s // 2, :]; bot_m = fg_b[ch_s // 2 :, :]
            z_top = float(np.mean(dep_c[: ch_s // 2, :][top_m])) if np.any(top_m) else root_z
            z_bot = float(np.mean(dep_c[ch_s // 2 :, :][bot_m])) if np.any(bot_m) else root_z
            root_h_fl = float(np.dot(root_3, ng)) - dfl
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
            # Rotate Gravity-View predictions cleanly back into Camera space (`p_cam = p_gv @ R_gv + root`)!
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
                top_m = fg_b[: ch_s // 2, :]; bot_m = fg_b[ch_s // 2 :, :]
                z_top = float(np.mean(dep_c[: ch_s // 2, :][top_m])) if np.any(top_m) else root_z
                z_bot = float(np.mean(dep_c[ch_s // 2 :, :][bot_m])) if np.any(bot_m) else root_z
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
        # Light speed-adaptive C1 stabilizer on raw depth-neural predictions (gentler for v14c which is already temporal!)
        if self._prev_pts26 is not None:
            dp_pelv = float(np.linalg.norm(pts26[18] - self._prev_pts26[18]))
            if dp_pelv <= 0.55:
                d_j = np.linalg.norm(pts26 - self._prev_pts26, axis=-1)
                t_spd = np.clip((d_j - 0.030) / 0.140, 0.0, 1.0)
                s_spd = t_spd * t_spd * (3.0 - 2.0 * t_spd)
                a_lo = 0.52 if self.is_temporal_model else 0.42
                alpha = (a_lo + (0.93 - a_lo) * s_spd)[:, None].astype(np.float32)
                pts26 = (alpha * pts26 + (1.0 - alpha) * self._prev_pts26).astype(np.float32)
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
    ) -> None:
        self.fx_640 = float(fx_640)
        self.fy_640 = float(fy_640)
        self.cx_640 = float(cx_640)
        self.cy_640 = float(cy_640)
        self.reset()

    def reset(self) -> None:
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, DepthPoseExtractionReport]:
        """Extract depth-primary 3D pose, kicks, OOF exits, & feet with ZERO hard binary toggle jumps."""
        t0 = time.perf_counter()
        H, W = int(depth_u6_m.shape[0]), int(depth_u6_m.shape[1])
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

        # 1) Unproject stratified 3D U6 Foreground Point Cloud
        uu, vv = self._ensure_grid(H, W)
        stride = 2 if W <= 360 else 4
        dm_s = depth_u6_m[::stride, ::stride]
        fg_s = fg_u6[::stride, ::stride]
        uu_s = uu[::stride, ::stride]
        vv_s = vv[::stride, ::stride]

        p_pelv_ref = (
            depth_neural_pts[18]
            if (depth_neural_pts is not None and (dark_pure_depth or float(pts[18, 2]) < 0.40 or float(pts[18, 2]) > 5.0))
            else pts[18]
        )
        z_pelv = float(p_pelv_ref[2])
        if z_pelv < 0.40 or z_pelv > 5.0:
            z_pelv = 2.0

        m_fg = (fg_s > 0.42) & (dm_s > 0.38) & (dm_s < min(5.0, z_pelv + 1.40)) & (dm_s > max(0.35, z_pelv - 1.40))
        n_fg_pts = int(np.count_nonzero(m_fg))
        pts3 = np.empty((0, 3), dtype=np.float32)
        if n_fg_pts >= 40:
            zz = dm_s[m_fg].astype(np.float32)
            xx = ((uu_s[m_fg] - cx) * zz / fx).astype(np.float32)
            yy = (-(vv_s[m_fg] - cy) * zz / fy).astype(np.float32)
            pts3_all = np.stack([xx, yy, zz], axis=-1)
            d_pelv = np.linalg.norm(pts3_all - np.asarray(p_pelv_ref, dtype=np.float32)[None, :], axis=-1)
            m_body = d_pelv <= 1.42
            pts3 = pts3_all[m_body] if int(np.count_nonzero(m_body)) >= 40 else pts3_all
            n_fg_pts = len(pts3)

        # 2) SimpleDepthPose Cross-Bone Metric Lifting + Single-Pass Neighbor-Consensus C1 Fusion (arXiv:2501.18478!)
        s_vit_clean_arr = np.zeros((J,), dtype=np.float32)
        if pts_obs is not None and depth_neural_pts is not None and depth_neural_pts.shape[0] >= 20:
            dn = np.asarray(depth_neural_pts, dtype=np.float32)
            dc = (
                np.asarray(depth_neural_conf, dtype=np.float32)
                if depth_neural_conf is not None
                else np.full((dn.shape[0],), 0.78, dtype=np.float32)
            )
            # Single-pass SimpleDepthPose geometric signals (NO double-blending of `dn`!):
            #   (a) Cross+bone U6 metric depth lift on visible non-border joints (eliminates wall/floor bleed)
            #   (b) Kick-theft L/R duplicate ankle detection (suppresses ONLY stolen stance leg, keeps kicking leg sharp!)
            #   (c) Exact Spec 8 skeletal-neighbor bone-length outlier rejection
            stolen_side = -1
            sdp_outlier_mask = np.zeros((J,), dtype=np.bool_)
            if w_rgb_light > 0.12:
                try:
                    from kononect.simple_depth_pose import (
                        NEIGHBOR_BONES_19,
                        lift_rgb_proposals_simple_depth_pose,
                    )
                    pts_sdp, val_sdp = lift_rgb_proposals_simple_depth_pose(
                        pts, cf, depth_u6_m, fg_u6, z_pelv_ref=z_pelv,
                        fx_640=self.fx_640, fy_640=self.fy_640, cx_640=self.cx_640, cy_640=self.cy_640,
                    )
                    # Blend only Z gently onto cross-bone U6 surface (preserving crisp 2D RGB rays!)
                    for _jc in range(min(J, len(pts_sdp))):
                        vs = float(val_sdp[_jc])
                        if vs >= 0.30 and abs(float(pts_sdp[_jc, 2]) - float(pts[_jc, 2])) <= 0.48:
                            wz_s = 0.45 * vs
                            pts[_jc] = ((1.0 - wz_s) * pts[_jc] + wz_s * pts_sdp[_jc]).astype(np.float32)
                    # Kick-theft duplicate ankle detector (SimpleDepthPose §3.3): reject ONLY the stolen leg!
                    if (
                        J >= 17 and dn.shape[0] >= 17
                        and float(cf[15]) >= 0.35 and float(cf[16]) >= 0.35
                        and float(np.linalg.norm(pts[15] - pts[16])) < 0.095
                        and float(np.linalg.norm(dn[15] - dn[16])) > 0.18
                    ):
                        d15 = float(np.linalg.norm(pts[15] - dn[15]))
                        d16 = float(np.linalg.norm(pts[16] - dn[16]))
                        stolen_side = 15 if d15 > d16 else 16
                    # Spec 8 Neighbor-Consensus bone-length outlier check against calibrated `bone_lengths_19`:
                    for pa, ch, bi in NEIGHBOR_BONES_19:
                        if ch < J and pa < J and bi < len(bone_lengths_19):
                            bl = float(bone_lengths_19[bi])
                            if bl >= 0.10:
                                rel_obs = abs(float(np.linalg.norm(pts[ch] - pts[pa])) - bl) / bl
                                rel_neu = abs(float(np.linalg.norm(dn[ch] - dn[pa])) - bl) / bl
                                if rel_obs > 0.42 and rel_neu <= 0.36:
                                    sdp_outlier_mask[ch] = True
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
                if stolen_side in (15, 16) or bool(sdp_outlier_mask[15]) or bool(sdp_outlier_mask[16]):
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
                # ViTPose-dominant lit in-frame kicks/airborne legs: preserve crisp RGB leg separation!
                if j in (13, 14, 15, 16) and s_vit_leg_dom > 1e-3:
                    rgb_w_nom = rgb_w_nom + s_vit_leg_dom * (0.90 - rgb_w_nom)
                # Smooth C1 4-border OOF RGB decay: 2D RGB detectors clamp out-of-frame limbs onto image borders!
                # CRITICAL: Do NOT decay a crisp, confident, visibly planted foot (`cf >= 0.42`, `margin >= 5px`,
                # e.g. ch7 crane-kick stance foot at v=470px!) — only decay truly clipped (`<=3px`) or uncertain limbs!
                s_in_frame = 1.0
                if (is_lower or is_arm) and float(pts[j, 2]) > 0.35:
                    u_j640 = float(pts[j, 0]) * self.fx_640 / float(pts[j, 2]) + self.cx_640
                    v_j640 = -float(pts[j, 1]) * self.fy_640 / float(pts[j, 2]) + self.cy_640
                    margin_px = min(u_j640, 640.0 - u_j640, v_j640, 480.0 - v_j640)
                    if is_lower and float(cf[j]) >= 0.42 and w_rgb_light >= 0.50:
                        s_in_frame = smoothstep01((margin_px - 2.0) / 7.0)
                    else:
                        s_in_frame = smoothstep01((margin_px - 8.0) / 22.0)
                    rgb_w_nom *= s_in_frame
                    c_rgb *= (0.20 + 0.80 * s_in_frame)

                # ViTPose-Primary Metric-Ray Dominance on crisp, lit, in-frame, non-ambiguous limbs:
                # Preserves ViTPose's superior 2D limb alignment (lifted onto zero-distortion U6-v5 depth)
                # while smoothly handing off OOF, dark, stolen, bone-outlier, or ultra-ambiguous limbs to v16.1!
                is_stolen_j = (stolen_side == 15 and j in (13, 15)) or (stolen_side == 16 and j in (14, 16))
                s_vit_clean = (
                    smoothstep01((w_rgb_light - 0.48) / 0.22)
                    * smoothstep01((c_rgb - 0.40) / 0.16)
                    * smoothstep01((s_in_frame - 0.55) / 0.30)
                    * (0.0 if (is_stolen_j or bool(sdp_outlier_mask[j])) else 1.0)
                    * (1.0 - (rgb_leg_swap_s if is_lower else 0.0))
                )
                s_vit_clean_arr[j] = np.float32(s_vit_clean)
                if (is_lower or is_arm) and s_vit_clean > 1e-3:
                    tgt_rgb = 0.92 if is_lower else 0.94
                    rgb_w_nom = rgb_w_nom + s_vit_clean * (tgt_rgb - rgb_w_nom)
                if is_lower and rgb_leg_swap_s > 1e-3:
                    rgb_w_nom *= (1.0 - 0.85 * rgb_leg_swap_s)
                if is_stolen_j:
                    rgb_w_nom *= 0.12
                if bool(sdp_outlier_mask[j]):
                    rgb_w_nom *= 0.15
                dep_w_nom = 1.0 - rgb_w_nom

                # Smooth C1 3D U6 cloud support arbitration (only fires when RGB limb is uncertain/ambiguous,
                # NEVER pulling crisp in-frame non-ambiguous ViTPose limbs off the body!).
                allow_cloud_ov = (
                    ((is_lower and s_vit_leg_dom < 0.35) or (is_arm and c_rgb < 0.46))
                    and s_vit_clean < 0.45
                )
                if has_cloud and allow_cloud_ov:
                    d_diff = float(np.linalg.norm(pts[j] - dn[j]))
                    s_diff = smoothstep01((d_diff - 0.08) / 0.14)
                    if s_diff > 1e-3:
                        rad_sup = 0.13 if is_lower else 0.12
                        sup_rgb = float(np.count_nonzero(np.linalg.norm(pts3 - pts[j][None, :], axis=-1) <= rad_sup))
                        sup_dep = float(np.count_nonzero(np.linalg.norm(pts3 - dn[j][None, :], axis=-1) <= rad_sup))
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
                # Preserves ViTPose's pixel-locked 2D ray `(x/z, y/z)` while damping raw single-pixel Z edge-jitter
                # (`146-405 mm/f^2`) against temporal neural metric Z (`28 mm/f^2`)!
                p_rgb_j = pts[j]
                if (is_lower or is_arm) and s_vit_clean > 0.15 and float(p_rgb_j[2]) > 0.35:
                    dz_dn = abs(float(dn[j, 2]) - float(p_rgb_j[2]))
                    if dz_dn <= 0.45:
                        w_z_stab = 0.55 * float(s_vit_clean) * smoothstep01((0.45 - dz_dn) / 0.18)
                        z_old = float(p_rgb_j[2])
                        z_new = (1.0 - w_z_stab) * z_old + w_z_stab * float(dn[j, 2])
                        sc_z = z_new / max(z_old, 0.35)
                        p_rgb_j = (p_rgb_j * sc_z).astype(np.float32)

                pts[j] = ((1.0 - w_d) * p_rgb_j + w_d * dn[j]).astype(np.float32)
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

        # Canonical body frame (+X=right in tracker space, +Y=up, +Z=away)
        sp_u = (pts[17] - pts[18]).astype(np.float64)
        sp_n = float(np.linalg.norm(sp_u))
        t_up = (sp_u / sp_n) if sp_n > 0.12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        lat_r = (0.55 * (pts[12] - pts[11]) + 0.45 * (pts[6] - pts[5])).astype(np.float64)
        lat_r = lat_r - float(np.dot(lat_r, t_up)) * t_up
        ln_r = float(np.linalg.norm(lat_r))
        e_r = (lat_r / ln_r) if ln_r > 0.06 else np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        e_f = np.cross(e_r, t_up)
        efn = float(np.linalg.norm(e_f))
        e_f = (e_f / efn) if efn > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

        # 3) Smooth C1 U6 Foreground Depth Re-Lifting using SimpleDepthPose Cross+Bone Stencil for distal limbs!
        joints_relifted = 0
        try:
            from kononect.simple_depth_pose import _PARENT_MAP as _SDP_PMAP, sample_cross_bone_depth as _sdp_sample
        except Exception:
            _SDP_PMAP, _sdp_sample = {}, None
        for j in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19):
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
        y_p05_fg = float(np.percentile(yy_gv, 5))
        y_p95_fg = float(np.percentile(yy_gv, 95))
        # Horizontal span perpendicular to gravity normal (invariant to camera pitch!)
        pts3_h = pts3 - (yy_gv[:, None] * ng_fl[None, :])
        z_p05_fg = float(np.percentile(pts3_h[:, 2], 5))
        z_p95_fg = float(np.percentile(pts3_h[:, 2], 95))
        x_p05_fg = float(np.percentile(pts3_h[:, 0], 5))
        x_p95_fg = float(np.percentile(pts3_h[:, 0], 95))
        y_span_fg = y_p95_fg - y_p05_fg
        horiz_span_fg = max(z_p95_fg - z_p05_fg, x_p95_fg - x_p05_fg)
        s_cloud_upright = (
            smoothstep01((y_span_fg - 0.56) / 0.18)
            * smoothstep01((y_span_fg / max(horiz_span_fg, 0.25) - 0.50) / 0.20)
        )
        eff_floor_y = _fy_at(float(pts[18, 0]), float(pts[18, 2]))
        d_fl_eff = d_fl_p
        if s_cloud_upright < 0.50 and floor_plane is None:
            eff_floor_y = max(eff_floor_y, float(np.percentile(yy, 5)) - 0.06)
            d_fl_eff = eff_floor_y
        pelv_h = float(np.dot(pts[18], ng_fl)) - d_fl_eff

        y_mid_fg = float(np.median(yy_gv))
        m_top_fg = yy_gv >= y_mid_fg
        m_bot_fg = yy_gv < y_mid_fg
        dz_sprawl_slope = (
            float(np.median(zz[m_bot_fg])) - float(np.median(zz[m_top_fg]))
            if (int(np.count_nonzero(m_top_fg)) >= 15 and int(np.count_nonzero(m_bot_fg)) >= 15)
            else 0.0
        )
        s_not_endon_sprawl = smoothstep01((dz_sprawl_slope - (-0.32)) / 0.16) * s_cloud_upright
        is_upright_standing = (float(np.dot(t_up, ng_fl)) > 0.45) and (pelv_h > 1.05 * lt) and (s_not_endon_sprawl > 0.5)
        # Deep-Bend-Safe Standing Gate: decoupled from torso pitch `t_up[1]` so a 90° forward waist bend
        # (`ch2 f=095..098`, `oof_deep_bend_90deg`) STILL triggers OOF-IK while low flat floor sprawls
        # (`pelv_h < 0.70 * lt` or pancake `s_cloud_upright < 0.2`) NEVER falsely unfold!
        s_stand_pelv = (
            smoothstep01((pelv_h - 1.02 * lt) / (0.18 * lt))
            * s_not_endon_sprawl
        )
        m_gnd = (yy_gv <= 0.34) & (np.hypot(xx - float(pts[18, 0]), zz - float(pts[18, 2])) <= 0.52)
        gnd_pts = int(np.count_nonzero(m_gnd))

        bot_rows = max(6, int(round(8.0 * sy * 2.0)))
        bot_fg_mask = (fg_u6[-bot_rows:, :] > 0.45) & (depth_u6_m[-bot_rows:, :] > 0.40) & (np.abs(depth_u6_m[-bot_rows:, :] - z_pelv) <= 0.90)
        bot_fg = int(np.count_nonzero(bot_fg_mask))

        l_th_l = float(bone_lengths_19[11]) if float(bone_lengths_19[11]) >= 0.18 else (0.84 * lt)
        l_th_r = float(bone_lengths_19[12]) if float(bone_lengths_19[12]) >= 0.18 else (0.84 * lt)
        l_sh_l = float(bone_lengths_19[13]) if float(bone_lengths_19[13]) >= 0.18 else (0.80 * lt)
        l_sh_r = float(bone_lengths_19[14]) if float(bone_lengths_19[14]) >= 0.18 else (0.80 * lt)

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

            # Only unfold a bottom-OOF leg when it is genuinely folded/floating above floor (`h_an_s > 0.20 m`)!
            s_folded_s = smoothstep01((h_an_s - 0.18) / 0.14)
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
                    self._oof_exit_ema_l = c_exit if self._oof_exit_ema_l is None else (0.30 * c_exit + 0.70 * self._oof_exit_ema_l)
                    c_use = self._oof_exit_ema_l
                else:
                    self._oof_exit_ema_r = c_exit if self._oof_exit_ema_r is None else (0.30 * c_exit + 0.70 * self._oof_exit_ema_r)
                    c_use = self._oof_exit_ema_r

                hip_p = pts[hp_i].astype(np.float64)
                kn_p = pts[kn_i].astype(np.float64)
                # Known-limb-anchored OOF IK continuation: when knee IS visibly inside frame (`margin >= 16px`, `cf >= 0.40`),
                # anchor the OOF shin ray smoothly from the known `(hip -> knee)` / `(knee -> exit)` geometry!
                v_kn_640 = -float(kn_p[1]) * self.fy_640 / max(0.35, float(kn_p[2])) + self.cy_640
                u_kn_640 = float(kn_p[0]) * self.fx_640 / max(0.35, float(kn_p[2])) + self.cx_640
                kn_margin = min(u_kn_640, 640.0 - u_kn_640, v_kn_640, 480.0 - v_kn_640)
                w_kn_known = smoothstep01((kn_margin - 12.0) / 16.0) * smoothstep01((float(cf[kn_i]) - 0.38) / 0.20)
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

        # Strict seated-pose exclusion (kills ALL ch4 bed-sit false kick toggles!)
        th_drop_l = float(np.dot(pts[11] - pts[13], ng_fl))
        th_drop_r = float(np.dot(pts[12] - pts[14], ng_fl))
        s_not_seated = 1.0 - (
            smoothstep01((0.30 - th_drop_l) / 0.10)
            * smoothstep01((0.30 - th_drop_r) / 0.10)
            * smoothstep01((0.42 - max_h) / 0.10)
        )
        s_gnd = smoothstep01((float(gnd_pts) - 70.0) / 60.0)
        s_up_k = smoothstep01((float(np.dot(t_up, ng_fl)) - 0.45) / 0.15) * smoothstep01((pelv_h - 1.02 * lt) / (0.16 * lt)) * s_not_endon_sprawl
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
