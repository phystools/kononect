"""360-Degree Turnaround Depth-Silhouette Body Calibrator & Real-Time Medial-Axis 3D Skeleton Extractor.

Pure-NumPy / OpenCV geometric module (optional Numba `@njit` acceleration with automatic pure-Python
fallback; zero `onnxruntime`, `torch`, `scipy`, or `PIL` imports so `STUDIO_LIGHTWEIGHT_PURITY_OK`
is strictly preserved).

Provides three core SOTA geometric capabilities:
  1. **360-Degree Turnaround Depth-Silhouette Body Calibrator** (`TurnaroundBodyCalibrator` +
     `BodyCalibrationProfile` JSON save/load):
     - Tracks a subject slowly turning 360 degrees across 12 yaw sectors (30-deg bins), either using
       optional 3D pose hints OR purely from depth silhouettes via exact closed-form elliptical-cylinder
       surface-slope + width-modulation phase geometry (`2*theta = atan2(m*r^2, r^2 - (a^2+b^2)/2)`).
     - Solves personalized standing height `height_m`, `floor_y` / `floor_plane`, 19 anatomical bone
       lengths `bone_lengths_m` (exact `occlusion_tracker_3d.BONES` ordering), 17 personalized front/back
       & lateral surface-to-bone-center radii (`joint_surface_radius_m`, `joint_side_radius_m` — directly
       measuring clothing envelope thickness such as baggy clothes or trenchcoats!), and a 24-slice
       volumetric body cross-section table `height_slices_radius_xy` `(r_x(h), r_z(h))`.
  2. **Real-Time Depth-Silhouette Medial-Axis Bone & Joint Extractor** (`estimate_skeleton_from_depth_silhouette`):
     - Runs in `< 1.5 ms/frame` on CPU for `640x480` depth maps (works in pitch-dark rooms with ZERO RGB!).
     - Coarse-to-fine automatic foreground segmentation (`160x120` connected components + anthropometric
       head-taper/floor/motion scoring -> `320x240` tight-ROI distance transform & IR-hole closing)
       or uses a supplied `person_mask`.
     - Computes tight-ROI 2D Euclidean Distance Transform (`cv2.distanceTransform`) + medial-axis ridge
       extraction for head/neck/shoulders/spine/pelvis/legs + upper-body protruding-arm geodesic extrema,
       projecting each landmark into metric 3D bone centers using calibrated surface radii & torso yaw.
  3. **Volumetric Silhouette Containment & Depth-Core Refinement** (`refine_joints_with_silhouette_volume`):
     - Smooth C1 confidence-weighted depth-core anchoring + safe 3D free-space carving (`< 0.6 ms/frame`)
       that pulls hallucinated or occluded joints back inside the live 3D body hull while strictly
       respecting foreground occluders (`z < z_body - 0.22m`) and black-clothing IR voids (`depth == 0`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np

try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]


def _maybe_njit(fn):
    return _njit(nogil=True, cache=True)(fn) if _njit is not None else fn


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


def _fast_quantile_1d(arr: np.ndarray, q: float) -> float:
    """Exact O(N) linear-interpolated quantile via `np.partition` (matches `np.percentile(arr, q*100)` without O(N log N) sort)."""
    a = np.asarray(arr, dtype=np.float64).ravel()
    n = int(a.size)
    if n == 0:
        return 0.0
    if n == 1:
        return float(a[0])
    pos = float(q) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo < 0:
        lo = 0
    elif lo >= n:
        lo = n - 1
    if hi < 0:
        hi = 0
    elif hi >= n:
        hi = n - 1
    if lo == hi:
        return float(np.partition(a, lo)[lo])
    p = np.partition(a, (lo, hi))
    frac = pos - float(lo)
    return float(p[lo] + frac * (p[hi] - p[lo]))


def _hist_quantile(hist: np.ndarray, total: int, q: float, lo: float, bin_w: float) -> float:
    """O(1) constant-bin quantile lookup from a fixed physical histogram (zero sort, zero array copy)."""
    if total <= 0:
        return lo
    target = float(q) * float(total - 1)
    acc = 0
    n_bins = int(hist.size)
    for bi in range(n_bins):
        c = int(hist[bi])
        if c <= 0:
            continue
        if float(acc + c) > target:
            # Linear intra-bin interpolation for sub-bin accuracy
            frac = (target - float(acc)) / float(c)
            return lo + (float(bi) + frac) * bin_w
        acc += c
    return lo + float(n_bins - 1) * bin_w


# ---------------------------------------------------------------------------
# Exact Kononect 20-Joint / 19-Bone & Kinect v1 Stereo Constants
# (Duplicated locally so this module has ZERO heavy top-level dependencies!)
# ---------------------------------------------------------------------------

JOINT_NAMES: tuple[str, ...] = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
    "neck", "pelvis", "spine",
)
NUM_JOINTS: int = 20
NUM_YAW_SECTORS: int = 12
NUM_HEIGHT_SLICES: int = 24

# Exact 19-bone hierarchy matching `occlusion_tracker_3d.BONES`
BONES: tuple[tuple[int, int, float], ...] = (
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
)

BILATERAL_BONE_PAIRS: tuple[tuple[int, int], ...] = (
    (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
)

SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (18, 19), (19, 17), (17, 0),
    (17, 5), (5, 7), (7, 9),
    (17, 6), (6, 8), (8, 10),
    (18, 11), (11, 13), (13, 15),
    (18, 12), (12, 14), (14, 16),
    (5, 6), (11, 12),
)

# Exact adult/child physiological bone-length bounds matching `kononect.multikonnect.biomechanics`
BONE_ABS_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.14, 0.42),  # 0: pelvis -> spine
    (0.14, 0.42),  # 1: spine -> neck
    (0.08, 0.34),  # 2: neck -> nose
    (0.10, 0.30),  # 3: neck -> l_shoulder
    (0.10, 0.30),  # 4: neck -> r_shoulder
    (0.16, 0.44),  # 5: l_shoulder -> l_elbow
    (0.16, 0.44),  # 6: r_shoulder -> r_elbow
    (0.14, 0.39),  # 7: l_elbow -> l_wrist
    (0.14, 0.39),  # 8: r_elbow -> r_wrist
    (0.05, 0.22),  # 9: pelvis -> l_hip
    (0.05, 0.22),  # 10: pelvis -> r_hip
    (0.24, 0.58),  # 11: l_hip -> l_knee
    (0.24, 0.58),  # 12: r_hip -> r_knee
    (0.22, 0.56),  # 13: l_knee -> l_ankle
    (0.22, 0.56),  # 14: r_knee -> r_ankle
    (0.01, 0.14),  # 15: nose -> l_eye
    (0.01, 0.14),  # 16: nose -> r_eye
    (0.02, 0.18),  # 17: l_eye -> l_ear
    (0.02, 0.18),  # 18: r_eye -> r_ear
)

# Exact default front-surface-to-joint-center half-thickness (meters) matching `occlusion_tracker_3d`
DEFAULT_JOINT_SURFACE_RADIUS_M: tuple[float, ...] = (
    0.055,  # 0 nose/head
    0.035, 0.035, 0.045, 0.045,  # 1..4 eyes/ears
    0.065, 0.065,  # 5..6 shoulders
    0.035, 0.035,  # 7..8 elbows
    0.022, 0.022,  # 9..10 wrists
    0.080, 0.080,  # 11..12 hips
    0.045, 0.045,  # 13..14 knees
    0.028, 0.028,  # 15..16 ankles
)

DEFAULT_JOINT_SIDE_RADIUS_M: tuple[float, ...] = (
    0.075,  # 0 head side
    0.055, 0.055, 0.045, 0.045,  # 1..4 eyes/ears
    0.095, 0.095,  # 5..6 deltoid side
    0.040, 0.040,  # 7..8 elbows
    0.026, 0.026,  # 9..10 wrists
    0.115, 0.115,  # 11..12 hips lateral
    0.055, 0.055,  # 13..14 knees
    0.034, 0.034,  # 15..16 ankles
)

# Lean-body baseline normalized 24-slice profile (lateral r_x, AP r_z) in meters for 1.70m reference adult
_BASE_SLICE_RX_M = np.array([
    0.050, 0.048, 0.056, 0.062, 0.060, 0.056,  # 0..5: ankle -> mid-shin -> knee
    0.064, 0.075, 0.086, 0.098, 0.125, 0.155,  # 6..11: knee -> thigh -> crotch -> pelvis
    0.165, 0.152, 0.148, 0.155, 0.168, 0.185,  # 12..17: hips -> waist -> chest
    0.205, 0.185, 0.062, 0.072, 0.082, 0.068,  # 18..23: shoulders -> neck -> head -> crown
], dtype=np.float32)

_BASE_SLICE_RZ_M = np.array([
    0.045, 0.044, 0.052, 0.058, 0.056, 0.054,  # 0..5: ankle -> shin -> knee
    0.062, 0.074, 0.084, 0.094, 0.104, 0.112,  # 6..11: thigh -> pelvis
    0.115, 0.106, 0.105, 0.112, 0.118, 0.122,  # 12..17: hips -> waist -> chest
    0.112, 0.095, 0.060, 0.082, 0.095, 0.078,  # 18..23: shoulders -> neck -> head -> crown
], dtype=np.float32)

# Default Xbox 360 Kinect 1414/1473 intrinsics & stereo baseline (matching `kinect_turbo_capture.py`)
FX_IR: float = 594.2143
FY_IR: float = 591.0405
CX_IR: float = 330.0  # keep equal to kinect_turbo_capture.CX_IR
CY_IR: float = 242.7391
FX_RGB: float = 529.2151
FY_RGB: float = 525.5639
CX_RGB: float = 328.9427
CY_RGB: float = 236.0
T_IR_TO_RGB: tuple[float, float, float] = (-0.0254, -0.0007, -0.0040)

_BONE_P_ARR = np.array([b[0] for b in BONES], dtype=np.int32)
_BONE_C_ARR = np.array([b[1] for b in BONES], dtype=np.int32)
_BONE_DEF_ARR = np.array([b[2] for b in BONES], dtype=np.float32)
_BONE_LO_ARR = np.array([b[0] for b in BONE_ABS_BOUNDS], dtype=np.float32)
_BONE_HI_ARR = np.array([b[1] for b in BONE_ABS_BOUNDS], dtype=np.float32)
_DEF_SURF_R_ARR = np.array(DEFAULT_JOINT_SURFACE_RADIUS_M, dtype=np.float32)
_DEF_SIDE_R_ARR = np.array(DEFAULT_JOINT_SIDE_RADIUS_M, dtype=np.float32)
_MORPH_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_MORPH_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_DUMMY_BG_1 = np.zeros((1, 1), dtype=np.float32)
_DUMMY_MOT_1 = np.zeros((1, 1), dtype=np.float32)
_DUMMY_PTS_1 = np.zeros(1, dtype=np.float32)
_REFINE_IDXS_ARR = np.array((0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19), dtype=np.int32)
_RAY_TABLE_CACHE: dict[tuple[int, int, float, float, float, float, float, bool], tuple[np.ndarray, np.ndarray]] = {}
_JIT_WARMED = False


# ---------------------------------------------------------------------------
# Camera Intrinsics & Exact Coordinate Transforms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DepthCameraIntrinsics:
    """Pinhole depth-camera intrinsics & optional IR->RGB stereo offset into Kononect World (X right, Y up, Z fwd)."""

    fx: float = FX_IR
    fy: float = FY_IR
    cx: float = CX_IR
    cy: float = CY_IR
    width: int = 640
    height: int = 480
    t_ir_to_rgb: tuple[float, float, float] = T_IR_TO_RGB
    depth_aligned_to_rgb: bool = False
    dcol: int = 0
    flip_depth_x: bool = False

    @classmethod
    def kinect_ir_vga(cls, dcol: int = 0, flip_depth_x: bool = False) -> "DepthCameraIntrinsics":
        return cls(
            fx=FX_IR, fy=FY_IR, cx=CX_IR, cy=CY_IR, width=640, height=480,
            t_ir_to_rgb=T_IR_TO_RGB, depth_aligned_to_rgb=False,
            dcol=int(dcol), flip_depth_x=bool(flip_depth_x),
        )

    @classmethod
    def kinect_rgb_vga(cls, flip_depth_x: bool = False) -> "DepthCameraIntrinsics":
        return cls(
            fx=FX_RGB, fy=FY_RGB, cx=CX_RGB, cy=CY_RGB, width=640, height=480,
            t_ir_to_rgb=(0.0, 0.0, 0.0), depth_aligned_to_rgb=True,
            dcol=0, flip_depth_x=bool(flip_depth_x),
        )

    def scaled(self, new_width: int, new_height: int) -> "DepthCameraIntrinsics":
        if new_width == self.width and new_height == self.height:
            return self
        sx = float(new_width) / max(float(self.width), 1.0)
        sy = float(new_height) / max(float(self.height), 1.0)
        return DepthCameraIntrinsics(
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            width=int(new_width),
            height=int(new_height),
            t_ir_to_rgb=self.t_ir_to_rgb,
            depth_aligned_to_rgb=self.depth_aligned_to_rgb,
            dcol=self.dcol,
            flip_depth_x=self.flip_depth_x,
        )


def _ensure_depth_f32(depth_m: np.ndarray) -> np.ndarray:
    """Normalize depth array to C-contiguous float32 (zero copy when already compliant; avoids Numba layout recompiles)."""
    if depth_m.dtype != np.float32 or not depth_m.flags.c_contiguous:
        return np.ascontiguousarray(depth_m, dtype=np.float32)
    return depth_m


def _resolve_intrinsics(intrinsics: DepthCameraIntrinsics | None, h: int, w: int) -> DepthCameraIntrinsics:
    base = DepthCameraIntrinsics.kinect_ir_vga() if intrinsics is None else intrinsics
    return base.scaled(w, h)


def _get_ray_tables(intr: DepthCameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Cached 1D pinhole ray multipliers `(x_ray[W], y_ray_up[H])` for fast depth->world projection."""
    key = (
        intr.width, intr.height,
        round(intr.fx, 4), round(intr.fy, 4), round(intr.cx, 4), round(intr.cy, 4),
        float(intr.dcol), bool(intr.flip_depth_x),
    )
    cached = _RAY_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    sx = float(intr.width) / 640.0
    u = np.arange(intr.width, dtype=np.float32)
    u_raw = (float(intr.width - 1) - u) if intr.flip_depth_x else u
    u_ir = u_raw + 0.5 * float(intr.dcol) * sx
    x_ray = ((u_ir - float(intr.cx)) / max(float(intr.fx), 1.0)).astype(np.float32)
    if intr.flip_depth_x:
        x_ray = -x_ray
    v = np.arange(intr.height, dtype=np.float32)
    y_ray = (-(v - float(intr.cy)) / max(float(intr.fy), 1.0)).astype(np.float32)
    _RAY_TABLE_CACHE[key] = (x_ray, y_ray)
    return x_ray, y_ray


def depth_pixel_to_world_xyz(
    u: float,
    v: float,
    z_m: float,
    intrinsics: DepthCameraIntrinsics | None = None,
) -> np.ndarray:
    """Back-project depth pixel `(u, v)` at metric depth `z_m` into Kononect World `(X right, Y up, Z fwd)`."""
    intr = DepthCameraIntrinsics.kinect_ir_vga() if intrinsics is None else intrinsics
    z = float(z_m)
    if z <= 0.05:
        return np.zeros(3, dtype=np.float32)
    sx = float(intr.width) / 640.0
    u_raw = (float(intr.width - 1) - float(u)) if intr.flip_depth_x else float(u)
    u_ir = u_raw + 0.5 * float(intr.dcol) * sx
    x_ir = (u_ir - intr.cx) * z / max(intr.fx, 1.0)
    y_ir_down = (float(v) - intr.cy) * z / max(intr.fy, 1.0)
    tx, ty, tz = (0.0, 0.0, 0.0) if intr.depth_aligned_to_rgb else intr.t_ir_to_rgb
    x_w = x_ir + tx
    if intr.flip_depth_x:
        x_w = -x_w
    y_w = -(y_ir_down + ty)
    z_w = z + tz
    return np.array((x_w, y_w, z_w), dtype=np.float32)


def world_xyz_to_depth_pixel(
    pt_3d: np.ndarray,
    intrinsics: DepthCameraIntrinsics | None = None,
) -> tuple[float, float]:
    """Project a Kononect World 3D point `(X right, Y up, Z fwd)` onto depth pixel `(u_d, v_d)`."""
    intr = DepthCameraIntrinsics.kinect_ir_vga() if intrinsics is None else intrinsics
    x_w = float(pt_3d[0])
    y_w = float(pt_3d[1])
    z_w = max(float(pt_3d[2]), 0.25)
    tx, ty, tz = (0.0, 0.0, 0.0) if intr.depth_aligned_to_rgb else intr.t_ir_to_rgb
    x_unflip = -x_w if intr.flip_depth_x else x_w
    x_ir = x_unflip - tx
    y_ir_down = -y_w - ty
    z_ir = max(z_w - tz, 0.22)
    sx = float(intr.width) / 640.0
    u_ir = (x_ir * intr.fx / z_ir) + intr.cx
    v_ir = (y_ir_down * intr.fy / z_ir) + intr.cy
    u_raw = u_ir - 0.5 * float(intr.dcol) * sx
    u_d = (float(intr.width - 1) - u_raw) if intr.flip_depth_x else u_raw
    return float(u_d), float(v_ir)


def world_xyz_to_rgb_pixel(
    pt_3d: np.ndarray,
    width: int = 640,
    height: int = 480,
) -> tuple[float, float]:
    """Project Kononect World 3D point `(X right, Y up, Z fwd)` onto RGB `(u, v)` matching `project_3d_to_rgb`."""
    z = max(float(pt_3d[2]), 0.20)
    sx = float(width) / 640.0
    sy = float(height) / 480.0
    u = (float(pt_3d[0]) * (FX_RGB * sx) / z) + (CX_RGB * sx)
    v = (-float(pt_3d[1]) * (FY_RGB * sy) / z) + (CY_RGB * sy)
    return float(u), float(v)


# ---------------------------------------------------------------------------
# Fast Fused Numba Hot Kernels (with Fast Vectorized Pure-Python Fallbacks!)
# ---------------------------------------------------------------------------


@_maybe_njit
def _smoothstep_njit(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = (x - edge0) / (edge1 - edge0)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@_maybe_njit
def _world_to_px_scalar(
    xw: float, yw: float, zw: float,
    fx: float, fy: float, cx: float, cy: float,
    tx: float, ty: float, tz: float,
    dcol_shift: float, flip_x: bool, w: int,
) -> tuple[float, float]:
    z_w = zw if zw > 0.25 else 0.25
    x_unflip = -xw if flip_x else xw
    x_ir = x_unflip - tx
    y_ir_down = -yw - ty
    z_ir = z_w - tz
    if z_ir < 0.22:
        z_ir = 0.22
    inv_z = 1.0 / z_ir
    u_ir = (x_ir * fx * inv_z) + cx
    v_ir = (y_ir_down * fy * inv_z) + cy
    u_raw = u_ir - dcol_shift
    u_d = (float(w - 1) - u_raw) if flip_x else u_raw
    return u_d, v_ir


@_maybe_njit
def _px_to_world_scalar(
    u: float, v: float, z_m: float,
    fx: float, fy: float, cx: float, cy: float,
    tx: float, ty: float, tz: float,
    dcol_shift: float, flip_x: bool, w: int,
) -> tuple[float, float, float]:
    if z_m <= 0.05:
        return 0.0, 0.0, 0.0
    u_raw = (float(w - 1) - u) if flip_x else u
    u_ir = u_raw + dcol_shift
    x_ir = (u_ir - cx) * z_m / fx
    y_ir_down = (v - cy) * z_m / fy
    x_w = x_ir + tx
    if flip_x:
        x_w = -x_w
    y_w = -(y_ir_down + ty)
    z_w = z_m + tz
    return x_w, y_w, z_w


@_maybe_njit
def _estimate_floor_plane_njit(
    depth_m: np.ndarray,
    y_ray_full: np.ndarray,
    tz: float,
    z_min: float,
    z_max: float,
) -> tuple[float, float, int]:
    """Zero-allocation O(N) floor-plane estimator (`< 0.05 ms` on 640x480!) resistant to desks/doorframes."""
    h = depth_m.shape[0]
    w = depth_m.shape[1]
    v_start = int(0.58 * h)
    n_bins = 16
    bin_ymin = np.full(n_bins, 1e6, dtype=np.float64)
    bin_zsum = np.zeros(n_bins, dtype=np.float64)
    bin_ysum = np.zeros(n_bins, dtype=np.float64)
    bin_cnt = np.zeros(n_bins, dtype=np.int32)
    z_span = max(z_max - z_min, 0.5)
    inv_span = float(n_bins) / z_span

    # Pass 1: collect lowest-Y samples strictly below -0.45m (never desks/doorframes!)
    global_ymin = 1e6
    n_low = 0
    for v in range(v_start, h, 4):
        yr = float(y_ray_full[v])
        if yr >= -0.08:
            continue
        for u in range(0, w, 8):
            z = float(depth_m[v, u])
            if z < z_min or z > z_max:
                continue
            yw = yr * z
            if yw > -0.45 or yw < -2.10:
                continue
            n_low += 1
            if yw < global_ymin:
                global_ymin = yw
            bi = int((z - z_min) * inv_span)
            if bi < 0:
                bi = 0
            elif bi >= n_bins:
                bi = n_bins - 1
            if yw < bin_ymin[bi]:
                bin_ymin[bi] = yw

    if n_low < 12 or global_ymin > -0.45:
        return 0.0, -0.95, 0

    # Pass 2: keep bins within +0.22m of global floor minimum (prevents elevated furniture skewing pitch!)
    y_ceil_global = global_ymin + 0.22
    for v in range(v_start, h, 4):
        yr = float(y_ray_full[v])
        if yr >= -0.08:
            continue
        for u in range(0, w, 8):
            z = float(depth_m[v, u])
            if z < z_min or z > z_max:
                continue
            yw = yr * z
            if yw > -0.45 or yw < -2.10:
                continue
            bi = int((z - z_min) * inv_span)
            if bi < 0:
                bi = 0
            elif bi >= n_bins:
                bi = n_bins - 1
            bmin = bin_ymin[bi]
            if bmin <= y_ceil_global and yw <= bmin + 0.050:
                bin_zsum[bi] += z + tz
                bin_ysum[bi] += yw
                bin_cnt[bi] += 1

    cz = np.empty(n_bins, dtype=np.float64)
    cy = np.empty(n_bins, dtype=np.float64)
    cw = np.empty(n_bins, dtype=np.float64)
    nb = 0
    z_lo_b = 1e9
    z_hi_b = -1e9
    for bi in range(n_bins):
        c = bin_cnt[bi]
        if c >= 3:
            zb = bin_zsum[bi] / float(c)
            yb = bin_ysum[bi] / float(c)
            cz[nb] = zb
            cy[nb] = yb
            cw[nb] = 1.0
            if zb < z_lo_b:
                z_lo_b = zb
            if zb > z_hi_b:
                z_hi_b = zb
            nb += 1

    if nb == 0:
        return 0.0, float(global_ymin + 0.02), 0
    if nb < 3 or (z_hi_b - z_lo_b) < 0.65:
        ys_sum = 0.0
        for i in range(nb):
            ys_sum += cy[i]
        return 0.0, ys_sum / float(nb), n_low

    b_slope = 0.0
    c_int = cy[0]
    for _ in range(3):
        sw = 0.0
        sz = 0.0
        sy = 0.0
        szz = 0.0
        szy = 0.0
        for i in range(nb):
            wi = cw[i]
            zi = cz[i]
            yi = cy[i]
            sw += wi
            sz += wi * zi
            sy += wi * yi
            szz += wi * zi * zi
            szy += wi * zi * yi
        denom = sw * szz - sz * sz
        if denom > 1e-6:
            # Strict physical camera pitch bound <= +-7 deg (|b| <= 0.12)
            b_try = (sw * szy - sz * sy) / denom
            if b_try > 0.12:
                b_try = 0.12
            elif b_try < -0.12:
                b_try = -0.12
            c_try = (sy - b_try * sz) / sw
        else:
            b_try = 0.0
            c_try = sy / max(sw, 1e-6)
        b_slope = b_try
        c_int = c_try
        for i in range(nb):
            res = abs(cy[i] - (b_slope * cz[i] + c_int))
            cw[i] = 1.0 / (res if res > 0.02 else 0.02)

    # Physical floor height sanity: floor must remain <= -0.45m across z in [1.0, 4.2]
    if (b_slope * 1.0 + c_int) > -0.45 or (b_slope * 4.2 + c_int) > -0.45:
        b_slope = 0.0
        c_int = min(-0.55, global_ymin + 0.03)

    n_inl = 0
    for v in range(v_start, h, 4):
        yr = float(y_ray_full[v])
        if yr >= -0.08:
            continue
        for u in range(0, w, 8):
            z = float(depth_m[v, u])
            if z < z_min or z > z_max:
                continue
            yw = yr * z
            if abs(yw - (b_slope * (z + tz) + c_int)) <= 0.055:
                n_inl += 1

    return float(b_slope), float(c_int), n_inl


@_maybe_njit
def _prep_coarse_fg_njit(
    depth_m: np.ndarray,
    y_ray_c: np.ndarray,
    step_c: int,
    z_min: float,
    z_max: float,
    fp_valid: bool,
    fp_b: float,
    fp_c: float,
    tz: float,
    floor_margin: float,
    use_bg: bool,
    bg_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarse 160x120 foreground & depth-edge splitter (`~0.09 ms` on 640x480 depth!)."""
    hc = (depth_m.shape[0] + step_c - 1) // step_c
    wc = (depth_m.shape[1] + step_c - 1) // step_c
    dep_c = np.empty((hc, wc), dtype=np.float32)
    fg_c = np.zeros((hc, wc), dtype=np.uint8)

    for v in range(hc):
        vs = v * step_c
        yr = float(y_ray_c[v])
        for u in range(wc):
            d = float(depth_m[vs, u * step_c])
            dep_c[v, u] = d
            if d >= z_min and d <= z_max:
                if fp_valid and (yr * d <= fp_b * (d + tz) + fp_c + floor_margin):
                    continue
                if use_bg:
                    bgv = float(bg_c[v, u])
                    if bgv <= 0.25 or d < bgv - 0.14:
                        fg_c[v, u] = 1
                else:
                    fg_c[v, u] = 1

    if not use_bg:
        for v in range(hc):
            for u in range(wc - 1):
                d0 = float(dep_c[v, u])
                d1 = float(dep_c[v, u + 1])
                if d0 > 0.25 and d1 > 0.25 and abs(d0 - d1) > 0.15:
                    fg_c[v, u] = 0
                    fg_c[v, u + 1] = 0
        for v in range(hc - 1):
            for u in range(wc):
                d0 = float(dep_c[v, u])
                d1 = float(dep_c[v + 1, u])
                if d0 > 0.25 and d1 > 0.25 and abs(d0 - d1) > 0.15:
                    fg_c[v, u] = 0
                    fg_c[v + 1, u] = 0

    return dep_c, fg_c


@_maybe_njit
def _score_components_njit(
    labels: np.ndarray,
    dep_c: np.ndarray,
    stats: np.ndarray,
    centroids: np.ndarray,
    n_labels: int,
    x_ray: np.ndarray,
    y_ray: np.ndarray,
    fx: float,
    fy: float,
    tz: float,
    z_min: float,
    z_max: float,
    fp_valid: bool,
    fp_b: float,
    fp_c: float,
    has_prior: bool,
    px: float,
    py: float,
    pz: float,
    use_motion: bool,
    mot_half: np.ndarray,
    use_static_span: bool,
    span_half: np.ndarray,
    mot_scale: int,
) -> tuple[int, float, int, int, int, int, float]:
    """Zero-allocation human anthropometric + ceiling-rejection + head-taper + static-furniture rejection (`~0.03 ms`)."""
    hc = dep_c.shape[0]
    wc = dep_c.shape[1]
    mh = mot_half.shape[0]
    mw = mot_half.shape[1]
    min_area = max(24, int(0.0020 * hc * wc))
    max_area = int(0.55 * hc * wc)
    best_lbl = -1
    best_score = -1e9
    best_z = 0.0
    best_dp = 1e9
    b_v0 = 0
    b_v1 = 0
    b_u0 = 0
    b_u1 = 0

    buf = np.empty(256, dtype=np.float32)

    for lbl in range(1, n_labels):
        area = int(stats[lbl, 4])
        if area < min_area or area > max_area:
            continue
        bx = int(stats[lbl, 0])
        by = int(stats[lbl, 1])
        bw = int(stats[lbl, 2])
        bh = int(stats[lbl, 3])
        if bh < max(12, hc // 9) or bw < max(4, wc // 32):
            continue

        nb = 0
        mot_hits = 0
        mot_tot = 0
        stat_hits = 0
        stat_tot = 0
        step_y = 2 if bh > 28 else 1
        step_x = 2 if bw > 20 else 1
        for v in range(by, by + bh, step_y):
            mv = v * mot_scale
            if mv >= mh:
                mv = mh - 1
            for u in range(bx, bx + bw, step_x):
                if labels[v, u] == lbl:
                    zv = float(dep_c[v, u])
                    if zv > 0.25 and nb < 256:
                        buf[nb] = zv
                        nb += 1
                    if use_motion or use_static_span:
                        mu = u * mot_scale
                        if mu >= mw:
                            mu = mw - 1
                        if use_motion:
                            mot_tot += 1
                            if float(mot_half[mv, mu]) > 0.14:
                                mot_hits += 1
                        if use_static_span:
                            stat_tot += 1
                            if float(span_half[mv, mu]) < 0.065:
                                stat_hits += 1
        if nb < 8:
            continue

        zc = _quickselect_f32_njit(buf, nb, nb >> 1)
        if zc < z_min or zc > z_max:
            continue

        hm = float(bh) * zc / max(fy, 1.0)
        wm = float(bw) * zc / max(fx, 1.0)
        area_m2 = float(area) * (zc * zc) / max(fx * fy, 1.0)
        if hm < 0.58 or hm > 2.35 or wm < 0.16 or wm > 2.10 or area_m2 < 0.12 or area_m2 > 1.75:
            continue
        if bw > int(0.86 * wc) and wm > 1.85:
            continue

        v_bot_i = min(hc - 1, by + bh - 1)
        y_bot = float(y_ray[v_bot_i]) * zc
        if y_bot > 0.10:
            continue

        cx_px = float(centroids[lbl, 0])
        cy_px = float(centroids[lbl, 1])
        iu_c = int(cx_px + 0.5)
        if iu_c < 0:
            iu_c = 0
        elif iu_c >= wc:
            iu_c = wc - 1
        iv_c = int(cy_px + 0.5)
        if iv_c < 0:
            iv_c = 0
        elif iv_c >= hc:
            iv_c = hc - 1
        xw_c = float(x_ray[iu_c]) * zc
        yw_c = float(y_ray[iv_c]) * zc
        zw_c = zc + tz
        if yw_c > 0.65:
            continue

        spans_full_h = (by <= 1) and (by + bh >= hc - 2)
        flush_side = (bx <= 1) or (bx + bw >= wc - 2)
        if spans_full_h and flush_side and hm < 1.25:
            continue

        v_head = by + max(1, int(0.08 * bh))
        v_mid = by + max(2, int(0.32 * bh))
        w_head = 0
        w_mid = 0
        for u in range(bx, bx + bw):
            if labels[v_head, u] == lbl:
                w_head += 1
            if labels[v_mid, u] == lbl:
                w_mid += 1
        taper = float(w_head) / float(max(1, w_mid))
        taper_score = 0.65 if (0.18 <= taper <= 0.78) else (-0.45 if taper > 0.92 else 0.10)

        floor_score = 0.0
        if fp_valid:
            y_fl = fp_b * zw_c + fp_c
            fl_gap = abs(y_bot - y_fl)
            floor_score = 0.75 * max(0.0, 1.0 - fl_gap / 0.55)

        h_score = 1.0 - min(1.0, abs(hm - 1.60) / 0.85)
        w_score = 1.0 - min(1.0, abs(wm - 0.52) / 0.65)
        a_score = 1.0 - min(1.0, abs(area_m2 - 0.52) / 0.60)
        aspect = hm / max(wm, 0.15)
        asp_score = 1.0 if (1.20 <= aspect <= 5.2) else max(0.0, 1.0 - abs(aspect - 2.5) / 3.0)
        border_pen = (0.85 if spans_full_h else 0.0) + (0.50 if flush_side else 0.0)
        center_pen = 0.30 * abs((cx_px / float(wc)) - 0.5)

        score = (
            1.65 * h_score
            + 0.75 * w_score
            + 0.95 * a_score
            + 0.80 * asp_score
            + taper_score
            + floor_score
            - border_pen
            - center_pen
        )

        if use_motion and mot_tot >= 6:
            mot_frac = float(mot_hits) / float(mot_tot)
            score += 3.2 * min(1.0, mot_frac * 2.8)

        # Suppress 100% rigid static room furniture (coat racks, chairs, shelves whose depth never varied!)
        if use_static_span and stat_tot >= 8:
            stat_frac = float(stat_hits) / float(stat_tot)
            if stat_frac > 0.85:
                score -= 4.5 * ((stat_frac - 0.85) / 0.15)

        dp = 1e9
        if has_prior:
            dp = math.sqrt((xw_c - px) ** 2 + (yw_c - py) ** 2 + (zw_c - pz) ** 2)
            score += 4.5 * math.exp(-dp * 1.8)

        if score > best_score:
            best_score = score
            best_lbl = lbl
            best_z = zw_c
            best_dp = dp
            b_v0 = by
            b_v1 = by + bh
            b_u0 = bx
            b_u1 = bx + bw

    return best_lbl, best_z, b_v0, b_v1, b_u0, b_u1, best_dp


@_maybe_njit
def _extract_prior_corridor_roi_njit(
    depth_m: np.ndarray,
    x_ray_s: np.ndarray,
    y_ray_s: np.ndarray,
    step_s: int,
    px: float,
    py: float,
    pz: float,
    tx: float,
    tz: float,
    flip_x: bool,
    fp_valid: bool,
    fp_b: float,
    fp_c: float,
    floor_margin: float,
    fx_s: float,
    fy_s: float,
    cx_s: float,
    cy_s: float,
    dcol_s: float,
) -> tuple[np.ndarray, np.ndarray, float, int, int, int, int]:
    """Direct metric 3D corridor segmentation around `prior_center_3d` (rescues wall/couch-merged poses in `~0.06 ms`!)."""
    hs = (depth_m.shape[0] + step_s - 1) // step_s
    ws = (depth_m.shape[1] + step_s - 1) // step_s
    z_ir_p = max(0.45, pz - tz)
    u_c, v_c = _world_to_px_scalar(px, py, pz, fx_s, fy_s, cx_s, cy_s, tx, 0.0, tz, dcol_s, flip_x, ws)
    rad_u = int(math.ceil(0.68 * fx_s / z_ir_p))
    rad_v_up = int(math.ceil(1.05 * fy_s / z_ir_p))
    rad_v_dn = int(math.ceil(1.05 * fy_s / z_ir_p))

    rv0 = max(0, int(v_c) - rad_v_up)
    rv1 = min(hs, int(v_c) + rad_v_dn)
    ru0 = max(0, int(u_c) - rad_u)
    ru1 = min(ws, int(u_c) + rad_u)
    if rv1 <= rv0 + 10 or ru1 <= ru0 + 6:
        return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), 0.0, 0, 0, 0, 0

    rh = rv1 - rv0
    rw = ru1 - ru0
    roi_sil = np.zeros((rh, rw), dtype=np.uint8)
    roi_dep = np.empty((rh, rw), dtype=np.float32)
    x_sign = -1.0 if flip_x else 1.0

    fv0 = rh
    fv1 = 0
    fu0 = rw
    fu1 = 0
    z_sum = 0.0
    z_cnt = 0

    for y in range(rh):
        v = rv0 + y
        vs = v * step_s
        yr = float(y_ray_s[v])
        for x in range(rw):
            u = ru0 + x
            d = float(depth_m[vs, u * step_s])
            roi_dep[y, x] = d
            if d < 0.35 or d > 4.60:
                continue
            if abs(d - z_ir_p) > 0.38:
                continue
            yw = yr * d
            if fp_valid and (yw <= fp_b * (d + tz) + fp_c + floor_margin):
                continue
            xw = float(x_ray_s[u]) * d + x_sign * tx
            if abs(xw - px) > 0.65:
                continue
            roi_sil[y, x] = 255
            z_sum += d + tz
            z_cnt += 1
            if y < fv0:
                fv0 = y
            if y + 1 > fv1:
                fv1 = y + 1
            if x < fu0:
                fu0 = x
            if x + 1 > fu1:
                fu1 = x + 1

    if z_cnt < 35 or fv1 <= fv0 + 8 or fu1 <= fu0 + 4:
        return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), 0.0, 0, 0, 0, 0
    return roi_sil, roi_dep, z_sum / float(z_cnt), rv0, rv1, ru0, ru1


@_maybe_njit
def _extract_half_roi_and_fill_njit(
    depth_m: np.ndarray,
    labels_c: np.ndarray,
    best_lbl: int,
    y_ray_s: np.ndarray,
    step_s: int,
    c_ratio: int,
    v0: int,
    v1: int,
    u0: int,
    u1: int,
    best_z_ir: float,
    fp_valid: bool,
    fp_b: float,
    fp_c: float,
    tz: float,
    floor_margin: float,
) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    """Extract tight 320x240 ROI silhouette & depth directly from 640x480 depth (zero full-frame copy!)."""
    rh = v1 - v0
    rw = u1 - u0
    hc = labels_c.shape[0]
    wc = labels_c.shape[1]
    roi_sil = np.zeros((rh, rw), dtype=np.uint8)
    roi_dep = np.empty((rh, rw), dtype=np.float32)

    fv0 = rh
    fv1 = 0
    fu0 = rw
    fu1 = 0

    for y in range(rh):
        v = v0 + y
        vs = v * step_s
        vc = v // c_ratio
        if vc >= hc:
            vc = hc - 1
        yr = float(y_ray_s[v])
        for x in range(rw):
            u = u0 + x
            d = float(depth_m[vs, u * step_s])
            roi_dep[y, x] = d
            if d < 0.35 or d > 4.60:
                continue
            if fp_valid and (yr * d <= fp_b * (d + tz) + fp_c + floor_margin):
                continue
            uc = u // c_ratio
            if uc >= wc:
                uc = wc - 1
            in_core = labels_c[vc, uc] == best_lbl
            if not in_core and abs(d - best_z_ir) <= 0.44:
                # Check 3x3 coarse neighborhood around core (bridges arms & black-cloth IR gaps!)
                for dv in range(-1, 2):
                    vv = vc + dv
                    if vv < 0 or vv >= hc:
                        continue
                    for du in range(-1, 2):
                        uu = uc + du
                        if uu >= 0 and uu < wc and labels_c[vv, uu] == best_lbl:
                            in_core = True
                            break
                    if in_core:
                        break
            if in_core:
                roi_sil[y, x] = 255
                if y < fv0:
                    fv0 = y
                if y + 1 > fv1:
                    fv1 = y + 1
                if x < fu0:
                    fu0 = x
                if x + 1 > fu1:
                    fu1 = x + 1

    return roi_sil, roi_dep, fv0, fv1, fu0, fu1


@_maybe_njit
def _fill_ir_holes_roi_inplace_njit(roi_sil: np.ndarray, roi_dep: np.ndarray, fallback_z: float) -> tuple[int, int, int, int]:
    """Fill IR zero-depth voids inside closed tight-ROI silhouette in-place and return tight bbox."""
    rh = roi_sil.shape[0]
    rw = roi_sil.shape[1]
    fv0 = rh
    fv1 = 0
    fu0 = rw
    fu1 = 0
    for y in range(rh):
        rs = 0.0
        rc = 0
        for x in range(rw):
            if roi_sil[y, x] > 0:
                if y < fv0:
                    fv0 = y
                if y + 1 > fv1:
                    fv1 = y + 1
                if x < fu0:
                    fu0 = x
                if x + 1 > fu1:
                    fu1 = x + 1
                zv = float(roi_dep[y, x])
                if zv > 0.25:
                    rs += zv
                    rc += 1
        if rc == 0 and fv1 <= y:
            continue
        row_z = (rs / float(rc)) if rc > 0 else fallback_z
        last_z = row_z
        for x in range(rw):
            if roi_sil[y, x] > 0:
                zv = float(roi_dep[y, x])
                if zv > 0.25:
                    last_z = zv
                else:
                    roi_dep[y, x] = 0.5 * (last_z + row_z)
    return fv0, fv1, fu0, fu1


@_maybe_njit
def _mask_prep_roi_njit(
    depth_m: np.ndarray,
    mask_in: np.ndarray,
    step_d: int,
    step_m: int,
    z_min: float,
    z_max: float,
    tz: float,
) -> tuple[np.ndarray, np.ndarray, float, int, int, int, int]:
    """Single-pass person_mask tight-ROI extractor + IR-hole fill (`~0.16 ms` on 640x480!)."""
    hs = (depth_m.shape[0] + step_d - 1) // step_d
    ws = (depth_m.shape[1] + step_d - 1) // step_d
    v0 = hs
    v1 = 0
    u0 = ws
    u1 = 0
    buf = np.empty(1024, dtype=np.float32)
    nb = 0
    s_cnt = 0

    # Exact full-grid bbox + uniform subsampled median depth (bit-exact with pure-Python fallback!)
    for v in range(hs):
        vd = v * step_d
        vm = v * step_m
        for u in range(ws):
            if mask_in[vm, u * step_m] > 0:
                if v < v0:
                    v0 = v
                if v + 1 > v1:
                    v1 = v + 1
                if u < u0:
                    u0 = u
                if u + 1 > u1:
                    u1 = u + 1
                d = float(depth_m[vd, u * step_d])
                if d >= z_min and d <= z_max:
                    s_cnt += 1
                    if (s_cnt & 15) == 0 and nb < 1024:
                        buf[nb] = d
                        nb += 1

    if v1 <= v0 + 8 or u1 <= u0 + 4 or nb < 4:
        return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), 0.0, 0, 0, 0, 0

    z_body_ir = _quickselect_f32_njit(buf, nb, nb >> 1)

    pad = 2
    rv0 = max(0, v0 - pad)
    rv1 = min(hs, v1 + pad)
    ru0 = max(0, u0 - pad)
    ru1 = min(ws, u1 + pad)
    rh = rv1 - rv0
    rw = ru1 - ru0
    roi_sil = np.zeros((rh, rw), dtype=np.uint8)
    roi_dep = np.empty((rh, rw), dtype=np.float32)

    for y in range(rh):
        v = rv0 + y
        vd = v * step_d
        vm = v * step_m
        rs = 0.0
        rc = 0
        for x in range(rw):
            u = ru0 + x
            d = float(depth_m[vd, u * step_d])
            roi_dep[y, x] = d
            if mask_in[vm, u * step_m] > 0:
                is_val = (d > 0.25) and (d < 1e6)
                if (not is_val) or abs(d - z_body_ir) <= 0.65:
                    roi_sil[y, x] = 255
                    if is_val:
                        rs += d
                        rc += 1
        row_z = (rs / float(rc)) if rc > 0 else z_body_ir
        last_z = row_z
        for x in range(rw):
            if roi_sil[y, x] > 0:
                d = float(roi_dep[y, x])
                if (d > 0.25) and (d < 1e6):
                    last_z = d
                else:
                    roi_dep[y, x] = 0.5 * (last_z + row_z)

    return roi_sil, roi_dep, z_body_ir + tz, rv0, rv1, ru0, ru1


@_maybe_njit
def _extract_slice_stats_roi_njit(
    roi_sil: np.ndarray,
    roi_dep: np.ndarray,
    dt_roi: np.ndarray,
    x_ray: np.ndarray,
    y_ray: np.ndarray,
    rv0: int,
    ru0: int,
    y_sole: float,
    inv_h: float,
    tx: float,
    tz: float,
    flip_x: bool,
    n_slices: int,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]:
    """Single-pass zero-allocation 24-slice geometry & OLS front-slope extractor on tight ROI (`~0.10 ms`)."""
    rh = roi_sil.shape[0]
    rw = roi_sil.shape[1]
    ws_lim = x_ray.shape[0] - 1

    sl_rx_core = np.zeros(n_slices, dtype=np.float32)
    sl_rx_full = np.zeros(n_slices, dtype=np.float32)
    sl_xc = np.zeros(n_slices, dtype=np.float32)
    sl_z_front = np.zeros(n_slices, dtype=np.float32)
    sl_z_slope = np.zeros(n_slices, dtype=np.float32)
    sl_dt_max = np.zeros(n_slices, dtype=np.float32)
    sl_cnt = np.zeros(n_slices, dtype=np.int32)
    sl_nruns = np.zeros(n_slices, dtype=np.float32)
    sl_l_x = np.zeros(n_slices, dtype=np.float32)
    sl_r_x = np.zeros(n_slices, dtype=np.float32)
    sl_lr_cnt = np.zeros(n_slices, dtype=np.int32)

    x_sign = -1.0 if flip_x else 1.0
    r_start = np.empty(16, dtype=np.int32)
    r_end = np.empty(16, dtype=np.int32)
    r_dt = np.empty(16, dtype=np.float32)

    for y in range(rh):
        v = rv0 + y
        n_runs = 0
        in_run = False
        best_run = -1
        best_run_dt = -1.0
        best_x = -1
        best_dt = 0.0
        row_x_min = 999999
        row_x_max = -1

        for x in range(rw):
            if roi_sil[y, x] > 0:
                if x < row_x_min:
                    row_x_min = x
                if x > row_x_max:
                    row_x_max = x
                d_val = float(dt_roi[y, x])
                if d_val > best_dt:
                    best_dt = d_val
                    best_x = x
                if not in_run:
                    in_run = True
                    if n_runs < 16:
                        r_start[n_runs] = x
                        r_dt[n_runs] = d_val
                else:
                    if n_runs < 16 and d_val > r_dt[n_runs]:
                        r_dt[n_runs] = d_val
            else:
                if in_run:
                    if n_runs < 16:
                        r_end[n_runs] = x - 1
                        if r_dt[n_runs] > best_run_dt:
                            best_run_dt = r_dt[n_runs]
                            best_run = n_runs
                        n_runs += 1
                    in_run = False
        if in_run and n_runs < 16:
            r_end[n_runs] = rw - 1
            if r_dt[n_runs] > best_run_dt:
                best_run_dt = r_dt[n_runs]
                best_run = n_runs
            n_runs += 1

        if n_runs == 0 or best_run < 0 or best_x < 0:
            continue

        c_x0 = r_start[best_run]
        c_x1 = r_end[best_run]
        c_mid = 0.5 * float(c_x0 + c_x1)
        c_half = max(1.0, 0.5 * float(c_x1 - c_x0))
        i_x0 = int(c_mid - 0.65 * c_half)
        i_x1 = int(c_mid + 0.65 * c_half)
        if i_x0 < c_x0:
            i_x0 = c_x0
        if i_x1 > c_x1:
            i_x1 = c_x1

        sx_sum = 0.0
        sz_sum = 0.0
        sxx_sum = 0.0
        sxz_sum = 0.0
        sn = 0
        z_sum_core = 0.0
        z_cnt_core = 0
        for x in range(i_x0, i_x1 + 1):
            zv = float(roi_dep[y, x])
            if zv > 0.25:
                xw = float(x_ray[ru0 + x]) * zv + x_sign * tx
                zw = zv + tz
                sx_sum += xw
                sz_sum += zw
                sxx_sum += xw * xw
                sxz_sum += xw * zw
                sn += 1
                z_sum_core += zw
                z_cnt_core += 1

        if z_cnt_core == 0:
            for x in range(c_x0, c_x1 + 1):
                zv = float(roi_dep[y, x])
                if zv > 0.25:
                    z_sum_core += zv + tz
                    z_cnt_core += 1
        if z_cnt_core == 0:
            continue

        z_row = z_sum_core / float(z_cnt_core)
        z_ir = z_row - tz
        y_row = float(y_ray[v]) * z_ir
        h_norm = (y_row - y_sole) * inv_h
        s_idx = int(h_norm * float(n_slices))
        if s_idx < 0:
            s_idx = 0
        elif s_idx >= n_slices:
            s_idx = n_slices - 1

        x_c0 = float(x_ray[ru0 + c_x0]) * z_ir + x_sign * tx
        x_c1 = float(x_ray[ru0 + c_x1]) * z_ir + x_sign * tx
        rx_c = 0.5 * abs(x_c1 - x_c0)
        xc = 0.5 * (x_c0 + x_c1)

        x_f0 = float(x_ray[ru0 + row_x_min]) * z_ir + x_sign * tx
        x_f1 = float(x_ray[ru0 + row_x_max]) * z_ir + x_sign * tx
        rx_f = 0.5 * abs(x_f1 - x_f0)

        ub = ru0 + best_x
        dx_per_px = abs(float(x_ray[min(ws_lim, ub + 1)] - x_ray[max(0, ub - 1)])) * 0.5 * z_ir
        dt_m = best_dt * dx_per_px

        slope = 0.0
        if sn >= 5:
            mx = sx_sum / float(sn)
            mz = sz_sum / float(sn)
            var_x = sxx_sum - float(sn) * mx * mx
            if var_x > 1e-5:
                slope = (sxz_sum - float(sn) * mx * mz) / var_x
                if slope > 2.2:
                    slope = 2.2
                elif slope < -2.2:
                    slope = -2.2

        sl_rx_core[s_idx] += rx_c
        sl_rx_full[s_idx] += rx_f
        sl_xc[s_idx] += xc
        sl_z_front[s_idx] += z_row
        sl_z_slope[s_idx] += slope
        sl_dt_max[s_idx] += dt_m
        sl_nruns[s_idx] += float(n_runs)
        sl_cnt[s_idx] += 1

        if n_runs >= 2:
            r1 = -1
            r2 = -1
            w1 = -1
            w2 = -1
            for ri in range(n_runs):
                rw_i = r_end[ri] - r_start[ri] + 1
                if rw_i >= 3:
                    if rw_i > w1:
                        w2 = w1
                        r2 = r1
                        w1 = rw_i
                        r1 = ri
                    elif rw_i > w2:
                        w2 = rw_i
                        r2 = ri
            if r1 >= 0 and r2 >= 0:
                m1 = ru0 + ((r_start[r1] + r_end[r1]) >> 1)
                m2 = ru0 + ((r_start[r2] + r_end[r2]) >> 1)
                x1 = float(x_ray[m1]) * z_ir + x_sign * tx
                x2 = float(x_ray[m2]) * z_ir + x_sign * tx
                if x1 <= x2:
                    sl_r_x[s_idx] += x1
                    sl_l_x[s_idx] += x2
                else:
                    sl_r_x[s_idx] += x2
                    sl_l_x[s_idx] += x1
                sl_lr_cnt[s_idx] += 1

    for s in range(n_slices):
        c = sl_cnt[s]
        if c > 0:
            inv_c = 1.0 / float(c)
            sl_rx_core[s] *= inv_c
            sl_rx_full[s] *= inv_c
            sl_xc[s] *= inv_c
            sl_z_front[s] *= inv_c
            sl_z_slope[s] *= inv_c
            sl_dt_max[s] *= inv_c
            sl_nruns[s] *= inv_c
        lc = sl_lr_cnt[s]
        if lc > 0:
            inv_lc = 1.0 / float(lc)
            sl_l_x[s] *= inv_lc
            sl_r_x[s] *= inv_lc

    return (
        sl_rx_core, sl_rx_full, sl_xc, sl_z_front,
        sl_z_slope, sl_dt_max, sl_cnt, sl_nruns,
        sl_l_x, sl_r_x, sl_lr_cnt,
    )


@_maybe_njit
def _extract_leg_runs_roi_njit(
    roi_sil: np.ndarray,
    roi_dep: np.ndarray,
    dt_roi: np.ndarray,
    y_start: int,
    rv0: int,
    ru0: int,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scan lower tight-ROI rows to locate dual leg medial-axis trajectories (`~0.03 ms`)."""
    rh = roi_sil.shape[0]
    rw = roi_sil.shape[1]
    ys = y_start if y_start >= 0 else 0
    if ys >= rh:
        ys = rh - 1
    n_rows = max(1, rh - ys)
    has_two = np.zeros(n_rows, dtype=np.uint8)
    u_neg = np.zeros(n_rows, dtype=np.float32)
    u_pos = np.zeros(n_rows, dtype=np.float32)
    z_neg = np.zeros(n_rows, dtype=np.float32)
    z_pos = np.zeros(n_rows, dtype=np.float32)

    r_s = np.empty(12, dtype=np.int32)
    r_e = np.empty(12, dtype=np.int32)
    r_pk_x = np.empty(12, dtype=np.int32)
    r_pk_d = np.empty(12, dtype=np.float32)
    two_cnt = 0

    for idx in range(n_rows):
        y = ys + idx
        nr = 0
        in_r = False
        for x in range(rw):
            if roi_sil[y, x] > 0:
                dv = float(dt_roi[y, x])
                if not in_r:
                    in_r = True
                    if nr < 12:
                        r_s[nr] = x
                        r_pk_x[nr] = x
                        r_pk_d[nr] = dv
                else:
                    if nr < 12 and dv > r_pk_d[nr]:
                        r_pk_d[nr] = dv
                        r_pk_x[nr] = x
            else:
                if in_r:
                    if nr < 12:
                        r_e[nr] = x - 1
                        nr += 1
                    in_r = False
        if in_r and nr < 12:
            r_e[nr] = rw - 1
            nr += 1

        a = -1
        b = -1
        wa = -1
        wb = -1
        for i in range(nr):
            w = r_e[i] - r_s[i] + 1
            if w >= 3:
                if w > wa:
                    wb = wa
                    b = a
                    wa = w
                    a = i
                elif w > wb:
                    wb = w
                    b = i
        if a >= 0 and b >= 0:
            if r_pk_x[a] > r_pk_x[b]:
                tmp = a
                a = b
                b = tmp
            if r_s[b] - r_e[a] >= 2:
                has_two[idx] = 1
                two_cnt += 1
                u_neg[idx] = float(ru0 + r_pk_x[a])
                u_pos[idx] = float(ru0 + r_pk_x[b])
                sza = 0.0
                ca = 0
                for x in range(r_s[a], r_e[a] + 1):
                    zv = float(roi_dep[y, x])
                    if zv > 0.25:
                        sza += zv
                        ca += 1
                szb = 0.0
                cb = 0
                for x in range(r_s[b], r_e[b] + 1):
                    zv = float(roi_dep[y, x])
                    if zv > 0.25:
                        szb += zv
                        cb += 1
                z_neg[idx] = (sza / float(ca)) if ca > 0 else 0.0
                z_pos[idx] = (szb / float(cb)) if cb > 0 else 0.0
        elif a >= 0:
            u_mid = float(ru0 + r_pk_x[a])
            u_neg[idx] = u_mid
            u_pos[idx] = u_mid
            sz = 0.0
            cc = 0
            for x in range(r_s[a], r_e[a] + 1):
                zv = float(roi_dep[y, x])
                if zv > 0.25:
                    sz += zv
                    cc += 1
            zm = (sz / float(cc)) if cc > 0 else 0.0
            z_neg[idx] = zm
            z_pos[idx] = zm

    return two_cnt, has_two, u_neg, u_pos, z_neg, z_pos


@_maybe_njit
def _sample_leg_band_njit(
    has_two: np.ndarray,
    u_neg: np.ndarray,
    u_pos: np.ndarray,
    z_neg: np.ndarray,
    z_pos: np.ndarray,
    v_leg0: int,
    v_target: float,
    z_body_ir: float,
) -> tuple[int, float, float, float, float, float]:
    """Zero-allocation median leg-band sampler returning `(is_two, u_neg_m, u_pos_m, z_neg_m, z_pos_m, v_m)`."""
    n_lr = has_two.shape[0]
    if n_lr == 0:
        return 0, 0.0, 0.0, z_body_ir, z_body_ir, v_target
    idx_c = int(round(v_target)) - v_leg0
    if idx_c < 0:
        idx_c = 0
    elif idx_c >= n_lr:
        idx_c = n_lr - 1
    lo = max(0, idx_c - 4)
    hi = min(n_lr, idx_c + 5)

    un_sum = 0.0
    up_sum = 0.0
    zn_sum = 0.0
    zp_sum = 0.0
    zn_c = 0
    zp_c = 0
    v_sum = 0.0
    cnt2 = 0
    for i in range(lo, hi):
        if has_two[i] > 0:
            un_sum += float(u_neg[i])
            up_sum += float(u_pos[i])
            v_sum += float(v_leg0 + i)
            cnt2 += 1
            if float(z_neg[i]) > 0.25:
                zn_sum += float(z_neg[i])
                zn_c += 1
            if float(z_pos[i]) > 0.25:
                zp_sum += float(z_pos[i])
                zp_c += 1
    if cnt2 >= 2:
        inv = 1.0 / float(cnt2)
        zn = (zn_sum / float(zn_c)) if zn_c > 0 else z_body_ir
        zp = (zp_sum / float(zp_c)) if zp_c > 0 else z_body_ir
        return 1, un_sum * inv, up_sum * inv, zn, zp, v_sum * inv

    um_sum = 0.0
    zm_sum = 0.0
    zm_c = 0
    cnt1 = 0
    for i in range(lo, hi):
        if float(u_neg[i]) > 0.0:
            um_sum += float(u_neg[i])
            cnt1 += 1
            if float(z_neg[i]) > 0.25:
                zm_sum += float(z_neg[i])
                zm_c += 1
    if cnt1 == 0:
        return 0, 0.0, 0.0, z_body_ir, z_body_ir, float(v_leg0 + idx_c)
    um = um_sum / float(cnt1)
    zm = (zm_sum / float(zm_c)) if zm_c > 0 else z_body_ir
    return 0, um, um, zm, zm, float(v_leg0 + idx_c)


@_maybe_njit
def _extract_protruding_arm_roi_njit(
    roi_sil: np.ndarray,
    roi_dep: np.ndarray,
    dt_roi: np.ndarray,
    y_ray: np.ndarray,
    slices_xy: np.ndarray,
    rv0: int,
    ru0: int,
    u_sh: float,
    v_sh: float,
    side_sign_u: int,
    u_torso_mid: float,
    y_sole: float,
    inv_h: float,
    z_body: float,
    z_body_ir: float,
    fx_s: float,
    cos2_y: float,
    sin2_y: float,
    y_bot_arm: int,
) -> tuple[int, float, float, float, float, float, float, float]:
    """Zero-allocation upper-body protruding-arm medial-ridge detector (`< 0.02 ms`!)."""
    rh = roi_sil.shape[0]
    rw = roi_sil.shape[1]
    y_lim = y_bot_arm if y_bot_arm < rh else rh
    if y_lim <= 2:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    n_sl = slices_xy.shape[0]
    px_scale = 1.08 * fx_s / max(z_body, 0.5)
    torso_hw = np.empty(y_lim, dtype=np.float32)
    for y in range(y_lim):
        yv = float(y_ray[rv0 + y]) * z_body_ir
        hv = (yv - y_sole) * inv_h
        if hv < 0.0:
            hv = 0.0
        elif hv > 1.0:
            hv = 1.0
        si = int(hv * float(n_sl - 1))
        rx_v = float(slices_xy[si, 0])
        rz_v = float(slices_xy[si, 1])
        r_proj = math.sqrt(rx_v * rx_v * cos2_y + rz_v * rz_v * sin2_y) * px_scale
        torso_hw[y] = r_proj if r_proj > 6.0 else 6.0

    max_d2 = 0.0
    n_px = 0
    for y in range(y_lim):
        hw = float(torso_hw[y])
        if side_sign_u > 0:
            xa = int(math.ceil(u_torso_mid + hw + 3.0)) - ru0
            if xa < 0:
                xa = 0
            xb = rw
        else:
            xa = 0
            xb = int(math.floor(u_torso_mid - hw - 3.0)) - ru0
            if xb > rw:
                xb = rw
        v = rv0 + y
        dv = float(v) - v_sh
        for x in range(xa, xb):
            if roi_sil[y, x] > 0:
                u = ru0 + x
                du = float(u) - u_sh
                if side_sign_u * du < -6.0:
                    continue
                d2 = du * du + dv * dv
                if d2 <= 16900.0:
                    n_px += 1
                    if d2 > max_d2:
                        max_d2 = d2

    if n_px < 16 or max_d2 < 144.0:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    max_d = math.sqrt(max_d2)
    far_thr = 0.88 * max_d
    mid_lo = 0.42 * max_d
    mid_hi = 0.64 * max_d

    far_u = 0.0
    far_v = 0.0
    far_z = 0.0
    far_zc = 0
    far_n = 0

    mid_u = 0.0
    mid_v = 0.0
    mid_w = 0.0
    mid_z = 0.0
    mid_zc = 0

    all_z = 0.0
    all_zc = 0

    for y in range(y_lim):
        hw = float(torso_hw[y])
        if side_sign_u > 0:
            xa = int(math.ceil(u_torso_mid + hw + 3.0)) - ru0
            if xa < 0:
                xa = 0
            xb = rw
        else:
            xa = 0
            xb = int(math.floor(u_torso_mid - hw - 3.0)) - ru0
            if xb > rw:
                xb = rw
        v = rv0 + y
        dv = float(v) - v_sh
        for x in range(xa, xb):
            if roi_sil[y, x] > 0:
                u = ru0 + x
                du = float(u) - u_sh
                if side_sign_u * du < -6.0:
                    continue
                d = math.sqrt(du * du + dv * dv)
                if d > 130.0:
                    continue
                zv = float(roi_dep[y, x])
                if zv > 0.25:
                    all_z += zv
                    all_zc += 1
                if d >= far_thr:
                    far_u += float(u)
                    far_v += float(v)
                    far_n += 1
                    if zv > 0.25:
                        far_z += zv
                        far_zc += 1
                elif d >= mid_lo and d <= mid_hi:
                    w = float(dt_roi[y, x])
                    if w < 0.5:
                        w = 0.5
                    mid_u += float(u) * w
                    mid_v += float(v) * w
                    mid_w += w
                    if zv > 0.25:
                        mid_z += zv
                        mid_zc += 1

    if far_n == 0 or all_zc == 0:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    u_tip = far_u / float(far_n)
    v_tip = far_v / float(far_n)
    u_wri = u_tip - 0.14 * (u_tip - u_sh)
    v_wri = v_tip - 0.14 * (v_tip - v_sh)
    if mid_w > 0.0:
        u_elb = mid_u / mid_w
        v_elb = mid_v / mid_w
    else:
        u_elb = 0.52 * u_sh + 0.48 * u_wri
        v_elb = 0.52 * v_sh + 0.48 * v_wri

    z_all_m = all_z / float(all_zc)
    z_w = (far_z / float(far_zc)) if far_zc > 0 else z_all_m
    z_e = (mid_z / float(mid_zc)) if mid_zc > 0 else z_w
    return 1, u_elb, v_elb, z_e, u_wri, v_wri, z_w, max_d


@_maybe_njit
def _sample_patch_roi_njit(
    roi_dep: np.ndarray,
    roi_sil: np.ndarray,
    depth_full: np.ndarray,
    step_s: int,
    rv0: int,
    ru0: int,
    u_c: int,
    v_c: int,
    rad: int,
    z_body_ir: float,
    z_joint_ir: float,
    z_band: float,
) -> tuple[float, float, int, int, int]:
    """Sample surface depth on tight ROI & check foreground occluders / free-space directly on depth_full."""
    rh = roi_sil.shape[0]
    rw = roi_sil.shape[1]
    hf = depth_full.shape[0]
    wf = depth_full.shape[1]
    hs = (hf + step_s - 1) // step_s
    ws = (wf + step_s - 1) // step_s

    y0 = max(0, v_c - rad)
    y1 = min(hs, v_c + rad + 1)
    x0 = max(0, u_c - rad)
    x1 = min(ws, u_c + rad + 1)

    buf = np.empty(64, dtype=np.float32)
    nb = 0
    n_tot = 0
    n_behind = 0
    n_front_occ = 0
    n_valid = 0
    occ_thr = z_body_ir - 0.22
    bg_thr = z_joint_ir + 0.25

    in_sil_center = 0
    cy_r = v_c - rv0
    cx_r = u_c - ru0
    if 0 <= cy_r < rh and 0 <= cx_r < rw and roi_sil[cy_r, cx_r] > 0:
        in_sil_center = 1

    for v in range(y0, y1):
        ry = v - rv0
        in_ry = (ry >= 0) and (ry < rh)
        vf = v * step_s
        for u in range(x0, x1):
            n_tot += 1
            rx = u - ru0
            in_s = False
            zv = 0.0
            if in_ry and rx >= 0 and rx < rw:
                if roi_sil[ry, rx] > 0:
                    in_s = True
                zv = float(roi_dep[ry, rx])
            else:
                zv = float(depth_full[vf, u * step_s])
            if zv > 0.25:
                n_valid += 1
                if not in_s:
                    if zv > bg_thr:
                        n_behind += 1
                    elif zv < occ_thr:
                        n_front_occ += 1
                elif abs(zv - z_body_ir) <= z_band and nb < 64:
                    buf[nb] = zv
                    nb += 1

    if nb == 0:
        return 0.0, float(n_valid) / float(max(1, n_tot)), n_behind, n_front_occ, in_sil_center

    z_surf = _quickselect_f32_njit(buf, nb, int(0.35 * (nb - 1)))
    return z_surf, float(n_valid) / float(max(1, n_tot)), n_behind, n_front_occ, in_sil_center


@_maybe_njit
def _refine_joints_loop_njit(
    j_in: np.ndarray,
    c_in: np.ndarray,
    is_occ_arr: np.ndarray,
    surf_r_20: np.ndarray,
    roi_dep: np.ndarray,
    roi_sil: np.ndarray,
    depth_full: np.ndarray,
    step_s: int,
    rv0: int,
    ru0: int,
    sil_pts_u: np.ndarray,
    sil_pts_v: np.ndarray,
    n_sil_pts: int,
    z_body_ir: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    tx: float,
    ty: float,
    tz: float,
    dcol_shift: float,
    flip_x: bool,
    ws: int,
    hs: int,
    max_corr: float,
    enable_carve: bool,
    enable_core: bool,
    refine_idxs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, int, int, float]:
    """Single compiled pass for volumetric free-space carving + calibrated depth-core anchoring (`< 0.08 ms`!)."""
    n_j = j_in.shape[0]
    j_out = j_in.copy()
    shifts = np.zeros(NUM_JOINTS, dtype=np.float32)
    z_refined = 0
    xy_clamped = 0
    fs_carves = 0
    max_shift = 0.0

    for ri in range(refine_idxs.shape[0]):
        j = int(refine_idxs[ri])
        if j >= n_j:
            continue
        px0 = float(j_out[j, 0])
        py0 = float(j_out[j, 1])
        pz0 = float(j_out[j, 2])
        if pz0 <= 0.30 or not (math.isfinite(px0) and math.isfinite(py0) and math.isfinite(pz0)):
            continue

        px = px0
        py = py0
        pz = pz0
        cj = float(c_in[j]) if j < c_in.shape[0] else 0.5
        is_occ = is_occ_arr[j] > 0
        u_w = 0.85 if is_occ else (0.12 + 0.72 * (1.0 - _smoothstep_njit(0.38, 0.85, cj)))

        ud, vd = _world_to_px_scalar(px, py, pz, fx, fy, cx, cy, tx, ty, tz, dcol_shift, flip_x, ws)
        iu = int(round(ud))
        iv = int(round(vd))
        if iu < 0 or iu >= ws or iv < 0 or iv >= hs:
            continue

        r_eff = float(surf_r_20[j])
        z_surf, valid_frac, n_behind, n_front_occ, in_sil = _sample_patch_roi_njit(
            roi_dep, roi_sil, depth_full, step_s, rv0, ru0, iu, iv, 3, z_body_ir, pz - tz, 0.55
        )

        # 1. Safe 3D Free-Space Carving
        # Skip floor-contact ankles (15, 16): floor-plane removal legitimately strips feet/shoes from `roi_sil`!
        if (
            enable_carve
            and j != 15
            and j != 16
            and in_sil == 0
            and n_sil_pts >= 8
            and n_front_occ <= 4
            and valid_frac >= 0.45
            and n_behind >= 19
        ):
            best_d2 = 1e18
            best_k = 0
            for k in range(n_sil_pts):
                du_k = float(sil_pts_u[k]) - ud
                dv_k = float(sil_pts_v[k]) - vd
                d2 = du_k * du_k + dv_k * dv_k
                if d2 < best_d2:
                    best_d2 = d2
                    best_k = k
            dist_m = math.sqrt(best_d2) * pz / max(fx, 1.0)
            carve_ramp = _smoothstep_njit(0.025, 0.085, dist_m) * u_w
            if carve_ramp > 0.02:
                nu = float(sil_pts_u[best_k])
                nv = float(sil_pts_v[best_k])
                hx, hy, _ = _px_to_world_scalar(nu, nv, pz - tz, fx, fy, cx, cy, tx, ty, tz, dcol_shift, flip_x, ws)
                dx = hx - px
                dy = hy - py
                dxy = math.hypot(dx, dy)
                if dxy > 1e-4:
                    step_m = min(dxy * carve_ramp, max_corr)
                    px += dx * (step_m / dxy)
                    py += dy * (step_m / dxy)
                    xy_clamped += 1
                    fs_carves += 1
                    ud, vd = _world_to_px_scalar(px, py, pz, fx, fy, cx, cy, tx, ty, tz, dcol_shift, flip_x, ws)
                    iu = max(0, min(ws - 1, int(round(ud))))
                    iv = max(0, min(hs - 1, int(round(vd))))
                    z_surf, valid_frac, n_behind, n_front_occ, in_sil = _sample_patch_roi_njit(
                        roi_dep, roi_sil, depth_full, step_s, rv0, ru0, iu, iv, 3, z_body_ir, pz - tz, 0.55
                    )

        # 2. Volumetric Depth-Core Slab Anchoring
        if enable_core and z_surf > 0.25 and n_front_occ <= 6:
            z_surf_w = z_surf + tz
            z_core = z_surf_w + r_eff
            z_lo_slab = z_surf_w + 0.20 * r_eff
            z_hi_slab = z_surf_w + max(2.25 * r_eff, r_eff + 0.14)
            dz_shift = 0.0
            if pz < z_lo_slab:
                viol = z_lo_slab - pz
                w_front = _smoothstep_njit(0.015, 0.055, viol) * max(0.55, u_w)
                dz_shift = (z_core - pz) * w_front
            elif pz > z_hi_slab:
                viol = pz - z_hi_slab
                distal_scale = 0.50 if (j == 7 or j == 8 or j == 9 or j == 10 or j == 15 or j == 16) else 0.90
                w_back = _smoothstep_njit(0.025, 0.095, viol) * u_w * distal_scale
                dz_shift = (z_core - pz) * w_back
            elif is_occ or cj < 0.50:
                if j == 0 or j == 5 or j == 6 or j == 11 or j == 12 or j == 13 or j == 14 or j >= 17:
                    core_pull = 0.40 * (1.0 - _smoothstep_njit(0.20, 0.55, cj))
                    dz_shift = (z_core - pz) * core_pull

            if abs(dz_shift) > 0.002:
                if dz_shift > max_corr:
                    dz_shift = max_corr
                elif dz_shift < -max_corr:
                    dz_shift = -max_corr
                pz += dz_shift
                z_refined += 1

        sx = px - px0
        sy = py - py0
        sz = pz - pz0
        shift = math.sqrt(sx * sx + sy * sy + sz * sz)
        if shift > max_corr and shift > 1e-6:
            sc = max_corr / shift
            px = px0 + sx * sc
            py = py0 + sy * sc
            pz = pz0 + sz * sc
            shift = max_corr

        j_out[j, 0] = px
        j_out[j, 1] = py
        j_out[j, 2] = pz
        if j < NUM_JOINTS:
            shifts[j] = shift
        if shift > max_shift:
            max_shift = shift

    return j_out, shifts, z_refined, xy_clamped, fs_carves, max_shift


@_maybe_njit
def _project_bones_soft_njit(
    j3: np.ndarray,
    conf: np.ndarray,
    bone_lengths: np.ndarray,
    bone_p: np.ndarray,
    bone_c: np.ndarray,
    strength: float,
    iters: int,
) -> None:
    """In-place soft hierarchical bone-length projection preserving root & high-confidence joints."""
    nb = bone_p.shape[0]
    for _ in range(iters):
        for bi in range(nb):
            p = bone_p[bi]
            c = bone_c[bi]
            target = float(bone_lengths[bi])
            if target <= 0.01:
                continue
            dx = float(j3[c, 0] - j3[p, 0])
            dy = float(j3[c, 1] - j3[p, 1])
            dz = float(j3[c, 2] - j3[p, 2])
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < 1e-5:
                continue
            err = d - target
            cp = float(conf[p])
            cc = float(conf[c])
            w_c = 0.80 if cp >= cc else 0.65
            w_p = 1.0 - w_c
            if p == 18:
                w_p = 0.0
                w_c = 1.0
            sc = (strength * err) / d
            j3[c, 0] -= w_c * sc * dx
            j3[c, 1] -= w_c * sc * dy
            j3[c, 2] -= w_c * sc * dz
            j3[p, 0] += w_p * sc * dx
            j3[p, 1] += w_p * sc * dy
            j3[p, 2] += w_p * sc * dz


@_maybe_njit
def _project_20_joints_2d_njit(
    j3: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    tx: float, ty: float, tz: float,
    dcol_shift: float, flip_x: bool, w: int,
) -> np.ndarray:
    j2 = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
    for j in range(NUM_JOINTS):
        z = float(j3[j, 2])
        if z > 0.25:
            u, v = _world_to_px_scalar(
                float(j3[j, 0]), float(j3[j, 1]), z,
                fx, fy, cx, cy, tx, ty, tz, dcol_shift, flip_x, w,
            )
            j2[j, 0] = u
            j2[j, 1] = v
    return j2


@_maybe_njit
def _update_bg_motion_njit(
    depth_m: np.ndarray,
    step: int,
    bg_max: np.ndarray,
    bg_min: np.ndarray,
    span_out: np.ndarray,
    prev_dep: np.ndarray,
    mot_acc: np.ndarray,
    decay: float,
) -> None:
    """Update running static-room max/min depth span & decaying temporal motion mask (`< 0.06 ms`)."""
    h = bg_max.shape[0]
    w = bg_max.shape[1]
    for v in range(h):
        vs = v * step
        for u in range(w):
            d = float(depth_m[vs, u * step])
            p = float(prev_dep[v, u])
            m = float(mot_acc[v, u]) * decay
            if d > 0.35 and d < 5.0:
                bmax = float(bg_max[v, u])
                bmin = float(bg_min[v, u])
                if bmax <= 0.25 or d > bmax:
                    bmax = d
                    bg_max[v, u] = d
                if bmin <= 0.25 or d < bmin:
                    bmin = d
                    bg_min[v, u] = d
                span_out[v, u] = bmax - bmin
                if p > 0.35 and abs(d - p) > 0.055:
                    m += 0.45
                    if m > 1.0:
                        m = 1.0
                prev_dep[v, u] = d
            mot_acc[v, u] = m


@_maybe_njit
def _collect_boundary_pts_njit(roi_sil: np.ndarray, rv0: int, ru0: int, max_pts: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract subsampled tight-ROI silhouette contour points in zero cv2.erode / np.nonzero overhead (`~0.015 ms`)."""
    rh = roi_sil.shape[0]
    rw = roi_sil.shape[1]
    pu = np.empty(max_pts, dtype=np.float32)
    pv = np.empty(max_pts, dtype=np.float32)
    cnt = 0
    seen = 0
    # Estimate stride ~ (perimeter / max_pts)
    perim_est = max(1, 2 * (rh + rw))
    stride = max(1, perim_est // max(1, max_pts - 8))
    for y in range(1, rh - 1):
        for x in range(1, rw - 1):
            if roi_sil[y, x] > 0:
                if roi_sil[y - 1, x] == 0 or roi_sil[y + 1, x] == 0 or roi_sil[y, x - 1] == 0 or roi_sil[y, x + 1] == 0:
                    seen += 1
                    if (seen % stride) == 0 and cnt < max_pts:
                        pu[cnt] = float(ru0 + x)
                        pv[cnt] = float(rv0 + y)
                        cnt += 1
    return pu, pv, cnt


# ---------------------------------------------------------------------------
# Fast Floor Plane, Temporal Background Model & Coarse-to-Fine Segmentation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FloorPlane:
    """Linear floor model `y = a*x + b*z + c` in Kononect World (Y up) meters."""

    a: float = 0.0
    b: float = 0.0
    c: float = -0.95
    valid: bool = False
    inlier_count: int = 0

    def y_at(self, x: float, z: float) -> float:
        return self.a * float(x) + self.b * float(z) + self.c

    def as_tuple(self) -> tuple[float, float, float]:
        return (float(self.a), float(self.b), float(self.c))


class DepthBackgroundModel:
    """Lightweight temporal static-room background, depth-span & motion tracker (`< 0.06 ms/frame`).

    Eliminates static room furniture (doorframes, coat racks, desks, chairs, shelves) automatically
    whenever a subject moves or turns in front of the camera — zero empty-room capture required!
    """

    def __init__(self, decay: float = 0.94) -> None:
        self.decay = float(np.clip(decay, 0.70, 0.995))
        self.bg_max_half: np.ndarray | None = None
        self.bg_min_half: np.ndarray | None = None
        self.depth_span_half: np.ndarray | None = None
        self._prev_half: np.ndarray | None = None
        self.motion_half: np.ndarray | None = None
        self.frame_count: int = 0

    def reset(self) -> None:
        self.bg_max_half = None
        self.bg_min_half = None
        self.depth_span_half = None
        self._prev_half = None
        self.motion_half = None
        self.frame_count = 0

    def update(self, depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        depth_m = _ensure_depth_f32(depth_m)
        h, w = depth_m.shape[:2]
        step = 2 if (h >= 320 and w >= 320) else 1
        hs = (h + step - 1) // step
        ws = (w + step - 1) // step
        if self.bg_max_half is None or self.bg_max_half.shape != (hs, ws):
            dep_s = depth_m[::step, ::step]
            init_v = np.where((dep_s > 0.35) & (dep_s < 5.0), dep_s, 0.0).astype(np.float32)
            self.bg_max_half = init_v.copy()
            self.bg_min_half = init_v.copy()
            self.depth_span_half = np.zeros((hs, ws), dtype=np.float32)
            self._prev_half = dep_s.astype(np.float32, copy=True)
            self.motion_half = np.zeros((hs, ws), dtype=np.float32)
            self.frame_count = 1
            return self.bg_max_half, self.motion_half

        assert self._prev_half is not None and self.motion_half is not None and self.bg_min_half is not None and self.depth_span_half is not None
        if _njit is not None:
            _update_bg_motion_njit(
                depth_m, step, self.bg_max_half, self.bg_min_half, self.depth_span_half,
                self._prev_half, self.motion_half, self.decay,
            )
        else:
            dep_s = depth_m[::step, ::step]
            val = (dep_s > 0.35) & (dep_s < 5.0)
            dep_safe = np.where(val, dep_s, 0.0)
            np.maximum(self.bg_max_half, dep_safe, out=self.bg_max_half)
            upd_min = val & ((self.bg_min_half <= 0.25) | (dep_safe < self.bg_min_half))
            self.bg_min_half[upd_min] = dep_safe[upd_min]
            np.subtract(self.bg_max_half, self.bg_min_half, out=self.depth_span_half)
            moved = val & (self._prev_half > 0.35) & (np.abs(dep_safe - self._prev_half) > 0.055)
            self.motion_half *= self.decay
            self.motion_half[moved] = np.minimum(1.0, self.motion_half[moved] + 0.45)
            self._prev_half[val] = dep_safe[val]
        self.frame_count += 1
        return self.bg_max_half, self.motion_half


def estimate_floor_plane(
    depth_m: np.ndarray,
    intrinsics: DepthCameraIntrinsics | None = None,
    *,
    z_min: float = 0.70,
    z_max: float = 4.60,
    prev_floor: FloorPlane | None = None,
) -> FloorPlane:
    """Fast algebraic floor-plane estimator (`~0.04 ms` Numba / `~0.3 ms` pure NumPy, bit-exact parity!)."""
    depth_m = _ensure_depth_f32(depth_m)
    h, w = depth_m.shape[:2]
    intr = _resolve_intrinsics(intrinsics, h, w)
    _, y_ray_full = _get_ray_tables(intr)
    tz = 0.0 if intr.depth_aligned_to_rgb else intr.t_ir_to_rgb[2]

    if _njit is not None:
        b_slope, c_int, n_inl = _estimate_floor_plane_njit(depth_m, y_ray_full, tz, z_min, z_max)
    else:
        # Exact vectorized NumPy mirror of `_estimate_floor_plane_njit` (matches b_slope, c_int & inlier_count!)
        v_start = int(0.58 * h)
        sub = depth_m[v_start::4, ::8]
        yr = y_ray_full[v_start::4, None]
        val = (yr < -0.08) & (sub >= z_min) & (sub <= z_max)
        sub_safe = np.where(val, sub, 0.0)
        yw = yr * sub_safe
        ok = val & (yw <= -0.45) & (yw >= -2.10)
        n_low = int(ok.sum())
        if n_low < 12:
            b_slope, c_int, n_inl = 0.0, -0.95, 0
        else:
            z_ok = sub[ok].astype(np.float64)
            y_ok = yw[ok].astype(np.float64)
            global_ymin = float(y_ok.min())
            if global_ymin > -0.45:
                b_slope, c_int, n_inl = 0.0, -0.95, 0
            else:
                n_bins = 16
                inv_span = float(n_bins) / max(z_max - z_min, 0.5)
                bi = np.clip(((z_ok - z_min) * inv_span).astype(np.int32), 0, n_bins - 1)
                bin_ymin = np.full(n_bins, 1e6, dtype=np.float64)
                np.minimum.at(bin_ymin, bi, y_ok)
                y_ceil_global = global_ymin + 0.22
                bmin_pt = bin_ymin[bi]
                keep = (bmin_pt <= y_ceil_global) & (y_ok <= bmin_pt + 0.050)
                bin_cnt = np.bincount(bi[keep], minlength=n_bins)
                bin_zsum = np.bincount(bi[keep], weights=(z_ok[keep] + tz), minlength=n_bins)
                bin_ysum = np.bincount(bi[keep], weights=y_ok[keep], minlength=n_bins)
                good_b = bin_cnt >= 3
                nb = int(good_b.sum())
                if nb == 0:
                    b_slope, c_int, n_inl = 0.0, float(global_ymin + 0.02), 0
                else:
                    cz = bin_zsum[good_b] / bin_cnt[good_b]
                    cy = bin_ysum[good_b] / bin_cnt[good_b]
                    if nb < 3 or float(cz.max() - cz.min()) < 0.65:
                        b_slope, c_int, n_inl = 0.0, float(cy.mean()), n_low
                    else:
                        cw = np.ones(nb, dtype=np.float64)
                        b_slope = 0.0
                        c_int = float(cy[0])
                        for _ in range(3):
                            sw = float(cw.sum())
                            sz = float(np.dot(cw, cz))
                            sy = float(np.dot(cw, cy))
                            szz = float(np.dot(cw, cz * cz))
                            szy = float(np.dot(cw, cz * cy))
                            denom = sw * szz - sz * sz
                            if denom > 1e-6:
                                b_try = float(np.clip((sw * szy - sz * sy) / denom, -0.12, 0.12))
                                c_try = (sy - b_try * sz) / sw
                            else:
                                b_try = 0.0
                                c_try = sy / max(sw, 1e-6)
                            b_slope, c_int = b_try, c_try
                            cw = 1.0 / np.maximum(np.abs(cy - (b_slope * cz + c_int)), 0.02)
                        if (b_slope * 1.0 + c_int) > -0.45 or (b_slope * 4.2 + c_int) > -0.45:
                            b_slope = 0.0
                            c_int = min(-0.55, global_ymin + 0.03)
                        z_v = sub[val].astype(np.float64)
                        y_v = yw[val].astype(np.float64)
                        n_inl = int(np.sum(np.abs(y_v - (b_slope * (z_v + tz) + c_int)) <= 0.055))

    if n_inl < 10:
        return prev_floor if (prev_floor is not None and prev_floor.valid) else FloorPlane(a=0.0, b=0.0, c=float(c_int), valid=(n_inl > 0), inlier_count=n_inl)

    if prev_floor is not None and prev_floor.valid:
        alpha = 0.25
        b_slope = (1.0 - alpha) * prev_floor.b + alpha * b_slope
        c_int = (1.0 - alpha) * prev_floor.c + alpha * c_int

    return FloorPlane(a=0.0, b=float(b_slope), c=float(c_int), valid=True, inlier_count=int(n_inl))


def _segment_person_roi(
    depth_m: np.ndarray,
    *,
    person_mask: np.ndarray | None = None,
    intrinsics: DepthCameraIntrinsics | None = None,
    background_depth_m: np.ndarray | None = None,
    motion_map_half: np.ndarray | None = None,
    depth_span_half: np.ndarray | None = None,
    floor_plane: FloorPlane | None = None,
    prior_center_3d: np.ndarray | None = None,
    z_min: float = 0.55,
    z_max: float = 4.20,
    floor_margin_m: float = 0.035,
) -> tuple[np.ndarray, np.ndarray, FloorPlane, float, tuple[int, int, int, int], DepthCameraIntrinsics, int]:
    """Ultra-fast coarse-to-fine tight-ROI foreground person segmenter (`~0.18-0.55 ms` on 640x480!).

    Returns `(roi_sil_u8, roi_dep_f32, floor_plane, z_body, (rv0, rv1, ru0, ru1), intr_half, step_s)`.
    """
    depth_m = _ensure_depth_f32(depth_m)
    h_full, w_full = depth_m.shape[:2]
    step_s = 2 if (h_full >= 320 and w_full >= 320) else 1
    hs = (h_full + step_s - 1) // step_s
    ws = (w_full + step_s - 1) // step_s
    intr_s = _resolve_intrinsics(intrinsics, h_full, w_full).scaled(ws, hs)
    tz = 0.0 if intr_s.depth_aligned_to_rgb else intr_s.t_ir_to_rgb[2]

    fp = floor_plane if (floor_plane is not None and floor_plane.valid) else estimate_floor_plane(depth_m, intrinsics=intrinsics)

    # Fast path 1: caller supplied person_mask
    if person_mask is not None:
        mh, mw = person_mask.shape[:2]
        if (mh, mw) == (hs, ws):
            m_src = person_mask
            step_m = 1
        elif (mh, mw) == (h_full, w_full):
            m_src = person_mask
            step_m = step_s
        else:
            m_src = cv2.resize(person_mask.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST)
            step_m = 1

        if _njit is not None:
            roi_sil, roi_dep, z_body, rv0, rv1, ru0, ru1 = _mask_prep_roi_njit(
                depth_m, m_src, step_s, step_m, z_min, z_max, tz
            )
            return roi_sil, roi_dep, fp, z_body, (rv0, rv1, ru0, ru1), intr_s, step_s

        # Pure-NumPy tight-ROI fallback (bit-exact mirror of `_mask_prep_roi_njit`!)
        m_half = (m_src[::step_m, ::step_m] > 0) if step_m > 1 else (m_src > 0)
        ys, xs = np.nonzero(m_half)
        if ys.size == 0:
            return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), fp, 0.0, (0, 0, 0, 0), intr_s, step_s
        v0, v1 = int(ys.min()), int(ys.max()) + 1
        u0, u1 = int(xs.min()), int(xs.max()) + 1
        if v1 <= v0 + 8 or u1 <= u0 + 4:
            return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), fp, 0.0, (0, 0, 0, 0), intr_s, step_s
        rv0 = max(0, v0 - 2)
        rv1 = min(hs, v1 + 2)
        ru0 = max(0, u0 - 2)
        ru1 = min(ws, u1 + 2)
        roi_dep = np.ascontiguousarray(depth_m[rv0 * step_s : rv1 * step_s : step_s, ru0 * step_s : ru1 * step_s : step_s], dtype=np.float32)
        roi_sil = m_half[rv0:rv1, ru0:ru1].astype(np.uint8) * 255
        d_in = roi_dep[roi_sil > 0]
        d_val = d_in[(d_in >= z_min) & (d_in <= z_max)]
        # Exact same 1-in-16 subsampling & median index as `_mask_prep_roi_njit`
        d_sub = d_val[15::16][:1024]
        if d_sub.size < 4:
            return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), fp, 0.0, (0, 0, 0, 0), intr_s, step_s
        k_mid = int(d_sub.size) >> 1
        z_body_ir = float(np.partition(d_sub, k_mid)[k_mid])
        z_body = z_body_ir + tz
        d_fin = (roi_dep > 0.25) & (roi_dep < 1e6)
        d_safe = np.where(d_fin, roi_dep, 0.0)
        bad = d_fin & (np.abs(d_safe - z_body_ir) > 0.65)
        roi_sil[bad] = 0
        hole_mask = (roi_sil > 0) & ~d_fin
        if np.any(hole_mask):
            for y_h in np.nonzero(np.any(hole_mask, axis=1))[0]:
                row_s = roi_sil[y_h] > 0
                row_d = roi_dep[y_h]
                val_d = row_d[row_s & d_fin[y_h]]
                row_z = float(val_d.mean()) if val_d.size > 0 else float(z_body_ir)
                last_z = row_z
                for x_h in np.nonzero(row_s)[0]:
                    if d_fin[y_h, x_h]:
                        last_z = float(row_d[x_h])
                    else:
                        row_d[x_h] = 0.5 * (last_z + row_z)
        return roi_sil, roi_dep, fp, z_body, (rv0, rv1, ru0, ru1), intr_s, step_s

    # Fast path 2: coarse 160x120 connected components -> crisp 320x240 tight ROI!
    c_ratio = 2 if (hs >= 160 and ws >= 160) else 1
    step_c = step_s * c_ratio
    hc = (h_full + step_c - 1) // step_c
    wc = (w_full + step_c - 1) // step_c
    intr_c = _resolve_intrinsics(intrinsics, h_full, w_full).scaled(wc, hc)
    x_ray_c, y_ray_c = _get_ray_tables(intr_c)
    _, y_ray_s = _get_ray_tables(intr_s)

    use_bg = background_depth_m is not None
    if use_bg and background_depth_m is not None:
        if background_depth_m.shape[:2] == (hc, wc):
            bg_c = np.ascontiguousarray(background_depth_m, dtype=np.float32)
        elif background_depth_m.shape[:2] == (h_full, w_full):
            bg_c = np.ascontiguousarray(background_depth_m[::step_c, ::step_c], dtype=np.float32)
        elif background_depth_m.shape[:2] == (hs, ws):
            bg_c = np.ascontiguousarray(background_depth_m[::c_ratio, ::c_ratio], dtype=np.float32)
        else:
            bg_c = cv2.resize(background_depth_m.astype(np.float32), (wc, hc), interpolation=cv2.INTER_NEAREST)
    else:
        bg_c = _DUMMY_BG_1

    if _njit is not None:
        dep_c, fg_c = _prep_coarse_fg_njit(
            depth_m, y_ray_c, step_c, z_min, z_max,
            bool(fp.valid), float(fp.b), float(fp.c), tz, float(floor_margin_m),
            use_bg, bg_c,
        )
    else:
        dep_c = np.ascontiguousarray(depth_m[::step_c, ::step_c], dtype=np.float32)
        valid = (dep_c >= z_min) & (dep_c <= z_max)
        dep_c_safe = np.where(valid, dep_c, 0.0)
        if fp.valid:
            valid &= (y_ray_c[:, None] * dep_c_safe) > (fp.b * (dep_c_safe + tz) + fp.c + floor_margin_m)
        if use_bg:
            bg_fin = np.isfinite(bg_c) & (bg_c > 0.25)
            bg_safe = np.where(bg_fin, bg_c, 0.0)
            fg_m = valid & (~bg_fin | (dep_c_safe < bg_safe - 0.14))
        else:
            fg_m = valid.copy()
            # Match `_prep_coarse_fg_njit`: only split across finite valid (>0.25m) neighbors (ignore IR depth=0 & Inf!)
            c_fin = (dep_c > 0.25) & np.isfinite(dep_c)
            c_safe = np.where(c_fin, dep_c, 0.0)
            dz_x = c_fin[:, 1:] & c_fin[:, :-1] & (np.abs(c_safe[:, 1:] - c_safe[:, :-1]) > 0.15)
            dz_y = c_fin[1:, :] & c_fin[:-1, :] & (np.abs(c_safe[1:, :] - c_safe[:-1, :]) > 0.15)
            fg_m[:, 1:] &= ~dz_x
            fg_m[:, :-1] &= ~dz_x
            fg_m[1:, :] &= ~dz_y
            fg_m[:-1, :] &= ~dz_y
        fg_c = fg_m.astype(np.uint8)

    n_labels, labels_c, stats_c, centroids_c = cv2.connectedComponentsWithStats(fg_c, connectivity=4)
    if n_labels <= 1:
        return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), fp, 0.0, (0, 0, 0, 0), intr_s, step_s

    has_prior = prior_center_3d is not None and float(prior_center_3d[2]) > 0.30
    px = float(prior_center_3d[0]) if has_prior else 0.0
    py = float(prior_center_3d[1]) if has_prior else 0.0
    pz = float(prior_center_3d[2]) if has_prior else 0.0
    use_mot = motion_map_half is not None and motion_map_half.shape == (hs, ws)
    mot_arr = motion_map_half if (use_mot and motion_map_half is not None) else _DUMMY_MOT_1
    use_span = depth_span_half is not None and depth_span_half.shape == (hs, ws)
    span_arr = depth_span_half if (use_span and depth_span_half is not None) else _DUMMY_MOT_1

    best_lbl, best_z, cy0, cy1, cx0, cx1, best_dp = _score_components_njit(
        labels_c, dep_c, stats_c, centroids_c, int(n_labels),
        x_ray_c, y_ray_c, float(intr_c.fx), float(intr_c.fy), tz, z_min, z_max,
        bool(fp.valid), float(fp.b), float(fp.c),
        has_prior, px, py, pz, use_mot, mot_arr, use_span, span_arr, c_ratio,
    )

    # If a 3D prior center is given and global components missed it (e.g. person merged with wall/sofa!),
    # rescue immediately via local metric 3D corridor segmentation around `(px, py, pz)`!
    if has_prior and (best_lbl < 0 or best_dp > 0.55):
        x_ray_s, _ = _get_ray_tables(intr_s)
        tx = 0.0 if intr_s.depth_aligned_to_rgb else intr_s.t_ir_to_rgb[0]
        dcol_s = 0.5 * float(intr_s.dcol) * (float(ws) / 640.0)
        c_sil, c_dep, c_z, crv0, crv1, cru0, cru1 = _extract_prior_corridor_roi_njit(
            depth_m, x_ray_s, y_ray_s, step_s, px, py, pz, tx, tz, bool(intr_s.flip_depth_x),
            bool(fp.valid), float(fp.b), float(fp.c), float(floor_margin_m),
            float(intr_s.fx), float(intr_s.fy), float(intr_s.cx), float(intr_s.cy), float(dcol_s),
        )
        if c_z > 0.35 and crv1 > crv0 + 10 and cru1 > cru0 + 6:
            c_sil = cv2.morphologyEx(c_sil, cv2.MORPH_CLOSE, _MORPH_K5)
            fv0, fv1, fu0, fu1 = _fill_ir_holes_roi_inplace_njit(c_sil, c_dep, c_z - tz)
            if fv1 > fv0 + 8 and fu1 > fu0 + 4:
                tv0 = max(0, fv0 - 2)
                tv1 = min(c_sil.shape[0], fv1 + 2)
                tu0 = max(0, fu0 - 2)
                tu1 = min(c_sil.shape[1], fu1 + 2)
                return (
                    np.ascontiguousarray(c_sil[tv0:tv1, tu0:tu1]),
                    np.ascontiguousarray(c_dep[tv0:tv1, tu0:tu1]),
                    fp, c_z,
                    (crv0 + tv0, crv0 + tv1, cru0 + tu0, cru0 + tu1),
                    intr_s, step_s,
                )

    if best_lbl < 0:
        return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), fp, 0.0, (0, 0, 0, 0), intr_s, step_s

    # Map coarse bbox -> padded half-res ROI (320x240)
    by0, by1 = cy0 * c_ratio, min(hs, cy1 * c_ratio)
    bx0, bx1 = cx0 * c_ratio, min(ws, cx1 * c_ratio)
    pad_x = max(12, int(0.24 * (bx1 - bx0)))
    pad_y = max(10, int(0.12 * (by1 - by0)))
    rv0 = max(0, by0 - pad_y)
    rv1 = min(hs, by1 + pad_y)
    ru0 = max(0, bx0 - pad_x)
    ru1 = min(ws, bx1 + pad_x)

    if _njit is not None:
        roi_raw, roi_dep, fv0, fv1, fu0, fu1 = _extract_half_roi_and_fill_njit(
            depth_m, labels_c, best_lbl, y_ray_s, step_s, c_ratio,
            rv0, rv1, ru0, ru1, best_z - tz,
            bool(fp.valid), float(fp.b), float(fp.c), tz, float(floor_margin_m),
        )
        if fv1 <= fv0 + 8 or fu1 <= fu0 + 4:
            return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), fp, 0.0, (0, 0, 0, 0), intr_s, step_s
        roi_sil = cv2.morphologyEx(roi_raw, cv2.MORPH_CLOSE, _MORPH_K5)
        fv0, fv1, fu0, fu1 = _fill_ir_holes_roi_inplace_njit(roi_sil, roi_dep, best_z - tz)
    else:
        # Exact vectorized NumPy mirror of `_extract_half_roi_and_fill_njit` + `_fill_ir_holes_roi_inplace_njit`!
        roi_dep = np.ascontiguousarray(depth_m[rv0 * step_s : rv1 * step_s : step_s, ru0 * step_s : ru1 * step_s : step_s], dtype=np.float32)
        hc_l, wc_l = labels_c.shape[:2]
        vc = np.minimum(np.arange(rv0, rv1, dtype=np.int32) // c_ratio, hc_l - 1)
        uc = np.minimum(np.arange(ru0, ru1, dtype=np.int32) // c_ratio, wc_l - 1)
        core_c = (labels_c == best_lbl).astype(np.uint8)
        dil_c = cv2.dilate(core_c, np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
        in_core = core_c[vc[:, None], uc[None, :]] > 0
        in_nbr = dil_c[vc[:, None], uc[None, :]]
        best_z_ir = best_z - tz
        valid_r = (roi_dep >= 0.35) & (roi_dep <= 4.60)
        roi_dep_safe = np.where(valid_r, roi_dep, 0.0)
        if fp.valid:
            valid_r &= (y_ray_s[rv0:rv1, None] * roi_dep_safe) > (fp.b * (roi_dep_safe + tz) + fp.c + floor_margin_m)
        # Keep ALL core pixels (no depth clamp) and 3x3 coarse neighbors within +-0.44m (exact @njit parity!)
        kept = valid_r & (in_core | (in_nbr & (np.abs(roi_dep_safe - best_z_ir) <= 0.44)))
        ys_raw, xs_raw = np.nonzero(kept)
        if ys_raw.size == 0:
            return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), fp, 0.0, (0, 0, 0, 0), intr_s, step_s
        if int(ys_raw.max()) + 1 <= int(ys_raw.min()) + 8 or int(xs_raw.max()) + 1 <= int(xs_raw.min()) + 4:
            return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), fp, 0.0, (0, 0, 0, 0), intr_s, step_s
        roi_sil = cv2.morphologyEx(kept.astype(np.uint8) * 255, cv2.MORPH_CLOSE, _MORPH_K5)
        ys_f, xs_f = np.nonzero(roi_sil)
        if ys_f.size == 0:
            return np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32), fp, 0.0, (0, 0, 0, 0), intr_s, step_s
        fv0, fv1 = int(ys_f.min()), int(ys_f.max()) + 1
        fu0, fu1 = int(xs_f.min()), int(xs_f.max()) + 1
        # Exact row-local IR-hole fill on rows that actually have zero-depth voids inside `roi_sil`
        hole_mask = (roi_sil > 0) & ~(roi_dep > 0.25)
        if np.any(hole_mask):
            hole_rows = np.nonzero(np.any(hole_mask, axis=1))[0]
            for y_h in hole_rows:
                row_s = roi_sil[y_h] > 0
                row_d = roi_dep[y_h]
                val_d = row_d[row_s & (row_d > 0.25)]
                row_z = float(val_d.mean()) if val_d.size > 0 else float(best_z_ir)
                last_z = row_z
                for x_h in np.nonzero(row_s)[0]:
                    zv = float(row_d[x_h])
                    if zv > 0.25:
                        last_z = zv
                    else:
                        row_d[x_h] = 0.5 * (last_z + row_z)

    # Crop tightly with 2-px padding for cv2.distanceTransform
    tv0 = max(0, fv0 - 2)
    tv1 = min(roi_sil.shape[0], fv1 + 2)
    tu0 = max(0, fu0 - 2)
    tu1 = min(roi_sil.shape[1], fu1 + 2)
    return (
        np.ascontiguousarray(roi_sil[tv0:tv1, tu0:tu1]),
        np.ascontiguousarray(roi_dep[tv0:tv1, tu0:tu1]),
        fp,
        best_z,
        (rv0 + tv0, rv0 + tv1, ru0 + tu0, ru0 + tu1),
        intr_s,
        step_s,
    )


def segment_person_from_depth(
    depth_m: np.ndarray,
    *,
    person_mask: np.ndarray | None = None,
    intrinsics: DepthCameraIntrinsics | None = None,
    background_depth_m: np.ndarray | None = None,
    motion_map_half: np.ndarray | None = None,
    floor_plane: FloorPlane | None = None,
    prior_center_3d: np.ndarray | None = None,
    z_min: float = 0.55,
    z_max: float = 4.20,
    floor_margin_m: float = 0.035,
) -> tuple[np.ndarray, np.ndarray, FloorPlane, float, tuple[int, int, int, int], DepthCameraIntrinsics]:
    """Public half-res (`H/2 x W/2`) foreground person silhouette segmenter returning full half-res arrays."""
    roi_sil, roi_dep, fp, z_body, (rv0, rv1, ru0, ru1), intr_s, step_s = _segment_person_roi(
        depth_m,
        person_mask=person_mask,
        intrinsics=intrinsics,
        background_depth_m=background_depth_m,
        motion_map_half=motion_map_half,
        floor_plane=floor_plane,
        prior_center_3d=prior_center_3d,
        z_min=z_min,
        z_max=z_max,
        floor_margin_m=floor_margin_m,
    )
    hs, ws = intr_s.height, intr_s.width
    sil_full = np.zeros((hs, ws), dtype=np.uint8)
    dep_full = np.ascontiguousarray(depth_m[::step_s, ::step_s], dtype=np.float32)
    if z_body > 0.30 and rv1 > rv0 and ru1 > ru0:
        sil_full[rv0:rv1, ru0:ru1] = roi_sil
        dep_full[rv0:rv1, ru0:ru1] = roi_dep
    return sil_full, dep_full, fp, z_body, (rv0, rv1, ru0, ru1), intr_s


# ---------------------------------------------------------------------------
# Capability 1: 360-Degree Turnaround Depth-Silhouette Body Calibrator
# ---------------------------------------------------------------------------


@dataclass
class BodyCalibrationProfile:
    """Personalized 3D volumetric body calibration solved from a 360-degree turnaround depth scan."""

    height_m: float
    floor_y: float
    floor_plane: tuple[float, float, float]
    bone_lengths_m: np.ndarray           # (19,) float32 matching occlusion_tracker_3d.BONES
    joint_surface_radius_m: np.ndarray   # (17,) float32 front/back AP surface-to-bone-center radii
    joint_side_radius_m: np.ndarray      # (17,) float32 lateral side-profile surface-to-bone-center radii
    height_slices_radius_xy: np.ndarray  # (24, 2) float32: [:, 0]=lateral r_x(h), [:, 1]=AP r_z(h)
    clothing_bulk_index: float = 1.0
    sectors_covered: int = 0
    frames_used: int = 0
    calibration_quality: float = 0.0
    subject_id: str = "default"
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    version: int = 1

    def __post_init__(self) -> None:
        self.bone_lengths_m = np.asarray(self.bone_lengths_m, dtype=np.float32).reshape(len(BONES))
        self.joint_surface_radius_m = np.asarray(self.joint_surface_radius_m, dtype=np.float32).reshape(17)
        self.joint_side_radius_m = np.asarray(self.joint_side_radius_m, dtype=np.float32).reshape(17)
        self.height_slices_radius_xy = np.asarray(self.height_slices_radius_xy, dtype=np.float32).reshape(NUM_HEIGHT_SLICES, 2)

    @classmethod
    def default_profile(cls, height_m: float = 1.70, floor_y: float = -0.95, subject_id: str = "default") -> "BodyCalibrationProfile":
        scale = float(np.clip(height_m / 1.70, 0.72, 1.32))
        bones = np.clip(_BONE_DEF_ARR * scale, _BONE_LO_ARR, _BONE_HI_ARR).astype(np.float32)
        slices = np.column_stack((_BASE_SLICE_RX_M * scale, _BASE_SLICE_RZ_M * scale)).astype(np.float32)
        return cls(
            height_m=float(height_m),
            floor_y=float(floor_y),
            floor_plane=(0.0, 0.0, float(floor_y)),
            bone_lengths_m=bones,
            joint_surface_radius_m=(_DEF_SURF_R_ARR * scale).astype(np.float32),
            joint_side_radius_m=(_DEF_SIDE_R_ARR * scale).astype(np.float32),
            height_slices_radius_xy=slices,
            clothing_bulk_index=1.0,
            sectors_covered=0,
            frames_used=0,
            calibration_quality=0.0,
            subject_id=subject_id,
        )

    def surface_radius_for_yaw(self, joint_idx: int, yaw_rad: float = 0.0) -> float:
        """Elliptical depth-to-bone-center radius at `yaw_rad` (0=front/back -> AP radius; pi/2=profile -> side)."""
        if joint_idx == 17:
            r_ap = 0.5 * float(self.joint_surface_radius_m[5] + self.joint_surface_radius_m[6])
            r_lat = 0.5 * float(self.joint_side_radius_m[5] + self.joint_side_radius_m[6])
        elif joint_idx == 18:
            r_ap = 0.5 * float(self.joint_surface_radius_m[11] + self.joint_surface_radius_m[12])
            r_lat = 0.5 * float(self.joint_side_radius_m[11] + self.joint_side_radius_m[12])
        elif joint_idx == 19:
            r_ap = float(self.height_slices_radius_xy[15, 1]) * 0.85
            r_lat = float(self.height_slices_radius_xy[15, 0]) * 0.72
        else:
            j = min(16, max(0, int(joint_idx)))
            r_ap = float(self.joint_surface_radius_m[j])
            r_lat = float(self.joint_side_radius_m[j])
        c = math.cos(float(yaw_rad))
        s = math.sin(float(yaw_rad))
        return math.sqrt(r_ap * r_ap * c * c + r_lat * r_lat * s * s)

    def all_20_surface_radii_for_yaw(self, yaw_rad: float = 0.0) -> np.ndarray:
        """Vectorized 20-joint effective surface radii at `yaw_rad`."""
        c2 = math.cos(float(yaw_rad)) ** 2
        s2 = 1.0 - c2
        r20 = np.empty(NUM_JOINTS, dtype=np.float32)
        r17 = np.sqrt(self.joint_surface_radius_m * self.joint_surface_radius_m * c2 + self.joint_side_radius_m * self.joint_side_radius_m * s2)
        r20[:17] = r17
        r20[17] = 0.5 * (r17[5] + r17[6])
        r20[18] = 0.5 * (r17[11] + r17[12])
        r_ap19 = float(self.height_slices_radius_xy[15, 1]) * 0.85
        r_lat19 = float(self.height_slices_radius_xy[15, 0]) * 0.72
        r20[19] = math.sqrt(r_ap19 * r_ap19 * c2 + r_lat19 * r_lat19 * s2)
        return r20

    def slice_radii_at_height(self, h_norm: float) -> tuple[float, float]:
        """Linearly interpolate `(r_x, r_z)` meters at normalized body height `h_norm in [0..1]`."""
        u = float(np.clip(h_norm, 0.0, 1.0)) * float(NUM_HEIGHT_SLICES - 1)
        i0 = int(math.floor(u))
        i1 = min(NUM_HEIGHT_SLICES - 1, i0 + 1)
        t = u - float(i0)
        rx = (1.0 - t) * float(self.height_slices_radius_xy[i0, 0]) + t * float(self.height_slices_radius_xy[i1, 0])
        rz = (1.0 - t) * float(self.height_slices_radius_xy[i0, 1]) + t * float(self.height_slices_radius_xy[i1, 1])
        return rx, rz

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "subject_id": str(self.subject_id),
            "created_utc": str(self.created_utc),
            "height_m": round(float(self.height_m), 5),
            "floor_y": round(float(self.floor_y), 5),
            "floor_plane": [round(float(v), 6) for v in self.floor_plane],
            "bone_lengths_m": [round(float(v), 5) for v in self.bone_lengths_m.tolist()],
            "joint_surface_radius_m": [round(float(v), 5) for v in self.joint_surface_radius_m.tolist()],
            "joint_side_radius_m": [round(float(v), 5) for v in self.joint_side_radius_m.tolist()],
            "height_slices_radius_xy": [
                [round(float(r[0]), 5), round(float(r[1]), 5)]
                for r in self.height_slices_radius_xy.tolist()
            ],
            "clothing_bulk_index": round(float(self.clothing_bulk_index), 4),
            "sectors_covered": int(self.sectors_covered),
            "frames_used": int(self.frames_used),
            "calibration_quality": round(float(self.calibration_quality), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BodyCalibrationProfile":
        fp = data.get("floor_plane", [0.0, 0.0, float(data.get("floor_y", -0.95))])
        return cls(
            height_m=float(data["height_m"]),
            floor_y=float(data["floor_y"]),
            floor_plane=(float(fp[0]), float(fp[1]), float(fp[2])),
            bone_lengths_m=np.asarray(data["bone_lengths_m"], dtype=np.float32),
            joint_surface_radius_m=np.asarray(data["joint_surface_radius_m"], dtype=np.float32),
            joint_side_radius_m=np.asarray(
                data.get("joint_side_radius_m", DEFAULT_JOINT_SIDE_RADIUS_M), dtype=np.float32
            ),
            height_slices_radius_xy=np.asarray(data["height_slices_radius_xy"], dtype=np.float32),
            clothing_bulk_index=float(data.get("clothing_bulk_index", 1.0)),
            sectors_covered=int(data.get("sectors_covered", 0)),
            frames_used=int(data.get("frames_used", 0)),
            calibration_quality=float(data.get("calibration_quality", 0.0)),
            subject_id=str(data.get("subject_id", "default")),
            created_utc=str(data.get("created_utc", "")),
            version=int(data.get("version", 1)),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "BodyCalibrationProfile":
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


@dataclass
class TurnaroundProgress:
    """Live per-frame status & user guidance during 360-degree turnaround calibration."""

    accepted: bool
    yaw_deg: float
    sector_idx: int
    sectors_covered: int
    sector_counts: tuple[int, ...]
    progress_pct: float
    ready_to_finalize: bool
    guidance: str
    estimated_height_m: float
    standing_quality: float


@dataclass
class _TurnaroundSample:
    yaw_rad: float
    yaw_from_hint: bool
    height_m: float
    y_sole: float
    y_crown: float
    floor_y: float
    z_body: float
    sl_rx_core: np.ndarray     # (24,)
    sl_rx_full: np.ndarray     # (24,)
    sl_z_front: np.ndarray     # (24,)
    sl_z_slope: np.ndarray     # (24,)
    sl_dt_max: np.ndarray      # (24,)
    sl_cnt: np.ndarray         # (24,)
    sl_lr_cnt: np.ndarray      # (24,)
    sl_l_x: np.ndarray         # (24,)
    sl_r_x: np.ndarray         # (24,)
    h_neck: float
    h_shoulder: float
    h_crotch: float
    torso_rx: float
    torso_slope: float
    profile_skew_x: float
    arm_span_m: float
    hint_bones: np.ndarray | None
    hint_surf_dz: np.ndarray | None


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _fit_ellipse_radii_from_sectors(
    angles_rad: np.ndarray,
    radii_m: np.ndarray,
    fallback_rx: float,
    fallback_rz: float,
) -> tuple[float, float]:
    """Solve `r(theta)^2 = A + B*cos(2*theta) + C*sin(2*theta)` -> exact `(r_x_max, r_z_min)`."""
    valid = np.isfinite(radii_m) & (radii_m > 0.012) & (radii_m < 0.65)
    th = angles_rad[valid]
    r = radii_m[valid]
    if r.size < 3:
        if r.size > 0:
            rm = float(np.median(r))
            return rm, max(0.015, rm * (fallback_rz / max(fallback_rx, 1e-3)))
        return fallback_rx, fallback_rz

    r_hi = float(np.percentile(r, 90.0))
    r_lo = float(np.percentile(r, 12.0))
    if r.size < 5:
        return max(r_hi, r_lo), min(r_hi, r_lo)

    y = (r * r).astype(np.float64)
    X = np.column_stack((np.ones_like(th), np.cos(2.0 * th), np.sin(2.0 * th))).astype(np.float64)
    ridge = 0.03 if r.size >= 8 else 0.14
    XtX = X.T @ X
    XtX[1, 1] += ridge
    XtX[2, 2] += ridge
    Xty = X.T @ y
    try:
        sol = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        return max(r_hi, r_lo), min(r_hi, r_lo)

    A = float(sol[0])
    amp = math.hypot(float(sol[1]), float(sol[2]))
    r_max_sq = A + amp
    r_min_sq = A - amp
    if r_max_sq <= 1e-4 or r_min_sq <= 1e-5:
        return max(r_hi, r_lo), min(r_hi, r_lo)

    rx = math.sqrt(r_max_sq)
    rz = math.sqrt(r_min_sq)
    # Convex-projection invariant: min_theta r(theta) == r_z <= r(theta) <= r_x == max_theta r(theta)
    rx = float(np.clip(0.65 * rx + 0.35 * r_hi, max(r_lo, 0.92 * r_hi), 1.08 * r_hi))
    rz = float(np.clip(0.65 * rz + 0.35 * r_lo, 0.92 * r_lo, min(rx, 1.06 * r_lo)))
    return rx, rz


def _detect_silhouette_landmarks(
    sl_rx_core: np.ndarray,
    sl_rx_full: np.ndarray,
    sl_cnt: np.ndarray,
    sl_lr_cnt: np.ndarray,
) -> tuple[float, float, float]:
    """Extract normalized landmark heights `(h_neck, h_shoulder, h_crotch)` from 24 silhouette slices."""
    h_neck = 0.835
    best_neck_w = 1e9
    for s in range(18, 22):
        if sl_cnt[s] > 0 and sl_rx_core[s] > 0.02:
            score = float(sl_rx_core[s]) + 0.015 * abs(s - 20)
            if score < best_neck_w:
                best_neck_w = score
                h_neck = (float(s) + 0.5) / float(NUM_HEIGHT_SLICES)

    h_shoulder = min(h_neck - 0.035, 0.805)
    best_sh_w = -1.0
    s_top = min(20, max(17, int(h_neck * NUM_HEIGHT_SLICES) - 1))
    for s in range(16, s_top + 1):
        if sl_cnt[s] > 0 and float(sl_rx_core[s]) > best_sh_w:
            best_sh_w = float(sl_rx_core[s])
            h_shoulder = (float(s) + 0.5) / float(NUM_HEIGHT_SLICES)

    h_crotch = 0.455
    for s in range(12, 3, -1):
        if sl_cnt[s] > 0 and sl_lr_cnt[s] >= max(1, int(0.45 * sl_cnt[s])):
            h_crotch = (float(s) + 1.0) / float(NUM_HEIGHT_SLICES)
            break

    return float(np.clip(h_neck, 0.79, 0.89)), float(np.clip(h_shoulder, 0.73, 0.84)), float(np.clip(h_crotch, 0.36, 0.53))


class TurnaroundBodyCalibrator:
    """Interactive 360-degree turnaround depth-silhouette body calibrator across 12 yaw sectors (30-deg bins).

    Works with EITHER optional `joints_3d_hint` OR 100% pure depth silhouettes (zero RGB, zero neural nets!).
    Includes a built-in lightweight `DepthBackgroundModel` to suppress static room furniture during turns.
    """

    def __init__(
        self,
        intrinsics: DepthCameraIntrinsics | None = None,
        *,
        min_sectors_ready: int = 10,
        min_frames_per_sector: int = 2,
        subject_id: str = "default",
        target_turn_direction: str = "right",
        background_depth_m: np.ndarray | None = None,
        use_motion_lock: bool = True,
    ) -> None:
        self.intrinsics = intrinsics
        self.min_sectors_ready = int(max(4, min(NUM_YAW_SECTORS, min_sectors_ready)))
        self.min_frames_per_sector = int(max(1, min_frames_per_sector))
        self.subject_id = str(subject_id)
        self.target_turn_direction = "left" if target_turn_direction == "left" else "right"
        self.background_depth_m = background_depth_m
        self.use_motion_lock = bool(use_motion_lock)
        self._bg_model = DepthBackgroundModel(decay=0.95)
        self.reset()

    def reset(self) -> None:
        self._samples: list[_TurnaroundSample] = []
        self._sector_counts = np.zeros(NUM_YAW_SECTORS, dtype=np.int32)
        self._floor_plane = FloorPlane()
        self._last_center_3d: np.ndarray | None = None
        self._bg_model.reset()
        self._unwrapped_yaw: float | None = None
        self._prev_two_theta: float | None = None
        self._prev_ts: float | None = None
        self._torso_rx_hist: list[float] = []
        self._height_samples: list[float] = []
        # O(1) fixed-bin physical histograms (zero per-frame array rebuild / sort!)
        self._rx_hist_bins = np.zeros(90, dtype=np.int32)   # [0.075, 0.300] m in 2.5 mm bins
        self._rx_hist_count: int = 0
        self._rx_max_seen: float = 0.0
        self._h_hist_bins = np.zeros(260, dtype=np.int32)   # [0.950, 2.250] m in 5.0 mm bins
        self._h_hist_count: int = 0
        self._cached_h_med: float = 0.0
        self._cached_h_p88: float = 0.0

    @property
    def sectors_covered(self) -> int:
        return int(np.sum(self._sector_counts >= self.min_frames_per_sector))

    @property
    def total_samples(self) -> int:
        return len(self._samples)

    def _estimate_yaw_from_hint(self, joints_3d_hint: np.ndarray) -> float | None:
        j3 = np.asarray(joints_3d_hint, dtype=np.float32)
        if j3.ndim != 2 or j3.shape[0] < 13 or j3.shape[1] < 3:
            return None
        vx, vz = 0.0, 0.0
        w_sum = 0.0
        if float(j3[5, 2]) > 0.30 and float(j3[6, 2]) > 0.30:
            dx = float(j3[5, 0] - j3[6, 0])
            dz = float(j3[5, 2] - j3[6, 2])
            if math.hypot(dx, dz) > 0.14:
                vx += 0.65 * dx
                vz += 0.65 * dz
                w_sum += 0.65
        if float(j3[11, 2]) > 0.30 and float(j3[12, 2]) > 0.30:
            dx = float(j3[11, 0] - j3[12, 0])
            dz = float(j3[11, 2] - j3[12, 2])
            if math.hypot(dx, dz) > 0.08:
                vx += 0.35 * dx
                vz += 0.35 * dz
                w_sum += 0.35
        if w_sum <= 0.0 or math.hypot(vx, vz) < 0.05:
            return None
        return math.atan2(vz, vx) % (2.0 * math.pi)

    def _estimate_yaw_pure_depth(
        self,
        torso_rx: float,
        torso_slope: float,
        profile_skew_x: float,
    ) -> float:
        """Exact closed-form elliptical-cylinder 2*theta unwrapping with O(1) fixed-bin physical quantile (a, b)."""
        rx_clamped = 0.075 if torso_rx < 0.075 else (0.30 if torso_rx > 0.30 else float(torso_rx))
        self._rx_hist_count += 1
        if rx_clamped > self._rx_max_seen:
            self._rx_max_seen = rx_clamped
        bi = int((rx_clamped - 0.075) * 400.0)  # 1 / 0.0025 m
        if bi < 0:
            bi = 0
        elif bi >= 90:
            bi = 89
        self._rx_hist_bins[bi] += 1
        n_h = self._rx_hist_count
        if n_h >= 6:
            a_raw = _hist_quantile(self._rx_hist_bins, n_h, 0.92, 0.075, 0.0025)
            a = 0.145 if a_raw < 0.145 else (0.28 if a_raw > 0.28 else a_raw)
            b_emp = _hist_quantile(self._rx_hist_bins, n_h, 0.08, 0.075, 0.0025)
            b = min(b_emp, 0.85 * a) if (b_emp < 0.88 * a) else (0.64 * a)
        else:
            a = max(self._rx_max_seen, 0.165)
            b = 0.64 * a
        b = max(0.068, min(b, 0.88 * a))

        r2 = rx_clamped * rx_clamped
        mid_sq = 0.5 * (a * a + b * b)
        u_sig = r2 - mid_sq
        v_sig = torso_slope * r2
        two_theta = math.atan2(v_sig, u_sig)

        if self._unwrapped_yaw is None or self._prev_two_theta is None:
            yaw0 = 0.5 * two_theta
            self._unwrapped_yaw = yaw0
            self._prev_two_theta = two_theta
            return yaw0 % (2.0 * math.pi)

        d_two = _wrap_pi(two_theta - self._prev_two_theta)
        half_d = 0.5 * d_two
        d_yaw = -0.70 if half_d < -0.70 else (0.70 if half_d > 0.70 else half_d)
        self._unwrapped_yaw += d_yaw
        self._prev_two_theta = two_theta

        yaw_mod = self._unwrapped_yaw % (2.0 * math.pi)
        if abs(profile_skew_x) > 0.025 and abs(math.cos(yaw_mod)) < 0.30:
            expected_sin = 1.0 if profile_skew_x > 0.0 else -1.0
            if math.sin(yaw_mod) * expected_sin < -0.5 and len(self._samples) < 8:
                self._unwrapped_yaw += math.pi
                yaw_mod = self._unwrapped_yaw % (2.0 * math.pi)

        return yaw_mod

    def _build_guidance(self, accepted: bool, reason: str, sectors_cov: int) -> str:
        if sectors_cov >= NUM_YAW_SECTORS:
            return f"Calibration complete! {sectors_cov}/{NUM_YAW_SECTORS} angles captured."
        if sectors_cov >= self.min_sectors_ready:
            return f"Almost done — keep turning slowly ({sectors_cov}/{NUM_YAW_SECTORS} angles, ready to finish)."
        if not accepted and reason:
            return f"{reason} ({sectors_cov}/{NUM_YAW_SECTORS} angles)"
        direction = "right" if self.target_turn_direction == "right" else "left"
        return f"Turn slowly to your {direction}... {sectors_cov}/{NUM_YAW_SECTORS} angles"

    def update(
        self,
        depth_m: np.ndarray,
        person_mask: np.ndarray | None = None,
        joints_3d_hint: np.ndarray | None = None,
        timestamp: float | None = None,
    ) -> TurnaroundProgress:
        """Ingest one live depth frame during the 360-degree turnaround and return live progress & guidance."""
        if depth_m is None or depth_m.ndim != 2:
            return TurnaroundProgress(
                accepted=False, yaw_deg=0.0, sector_idx=-1,
                sectors_covered=self.sectors_covered,
                sector_counts=tuple(int(x) for x in self._sector_counts),
                progress_pct=100.0 * self.sectors_covered / float(NUM_YAW_SECTORS),
                ready_to_finalize=self.sectors_covered >= self.min_sectors_ready,
                guidance="Waiting for valid depth frame...",
                estimated_height_m=self._cached_h_med,
                standing_quality=0.0,
            )
        depth_m = _ensure_depth_f32(depth_m)

        mot_half: np.ndarray | None = None
        span_half: np.ndarray | None = None
        if person_mask is None and self.use_motion_lock:
            _, mot_half = self._bg_model.update(depth_m)
            if self._bg_model.frame_count < 3:
                mot_half = None
            elif self._bg_model.frame_count >= 8:
                span_half = self._bg_model.depth_span_half

        prior_c = self._last_center_3d
        if joints_3d_hint is not None:
            jh = np.asarray(joints_3d_hint, dtype=np.float32)
            if jh.ndim == 2 and jh.shape[0] >= 13 and float(jh[11, 2]) > 0.3 and float(jh[12, 2]) > 0.3:
                prior_c = 0.5 * (jh[11, :3] + jh[12, :3])

        roi_sil, roi_dep, fp, z_body, (rv0, rv1, ru0, ru1), intr_s, step_s = _segment_person_roi(
            depth_m,
            person_mask=person_mask,
            intrinsics=self.intrinsics,
            background_depth_m=self.background_depth_m,
            motion_map_half=mot_half,
            depth_span_half=span_half,
            floor_plane=self._floor_plane if self._floor_plane.valid else None,
            prior_center_3d=prior_c,
        )
        if fp.valid:
            self._floor_plane = fp

        hs, ws = intr_s.height, intr_s.width
        est_h = self._cached_h_med
        if z_body <= 0.45 or (rv1 - rv0) < 28 or (ru1 - ru0) < 10:
            return TurnaroundProgress(
                accepted=False, yaw_deg=0.0, sector_idx=-1,
                sectors_covered=self.sectors_covered,
                sector_counts=tuple(int(x) for x in self._sector_counts),
                progress_pct=100.0 * self.sectors_covered / float(NUM_YAW_SECTORS),
                ready_to_finalize=self.sectors_covered >= self.min_sectors_ready,
                guidance=self._build_guidance(False, "Step into camera view", self.sectors_covered),
                estimated_height_m=est_h, standing_quality=0.0,
            )

        top_clipped = rv0 <= 2
        bot_clipped = rv1 >= hs - 2
        if top_clipped and bot_clipped:
            return TurnaroundProgress(
                accepted=False, yaw_deg=0.0, sector_idx=-1,
                sectors_covered=self.sectors_covered,
                sector_counts=tuple(int(x) for x in self._sector_counts),
                progress_pct=100.0 * self.sectors_covered / float(NUM_YAW_SECTORS),
                ready_to_finalize=self.sectors_covered >= self.min_sectors_ready,
                guidance=self._build_guidance(False, "Step slightly back so full body fits in frame", self.sectors_covered),
                estimated_height_m=est_h, standing_quality=0.1,
            )

        x_ray, y_ray = _get_ray_tables(intr_s)
        tx = 0.0 if intr_s.depth_aligned_to_rgb else intr_s.t_ir_to_rgb[0]
        tz = 0.0 if intr_s.depth_aligned_to_rgb else intr_s.t_ir_to_rgb[2]

        # Fast crown & sole world heights from tight ROI
        ys_r, xs_r = np.nonzero(roi_sil[::2, ::2])
        if ys_r.size < 20:
            return TurnaroundProgress(
                accepted=False, yaw_deg=0.0, sector_idx=-1,
                sectors_covered=self.sectors_covered,
                sector_counts=tuple(int(x) for x in self._sector_counts),
                progress_pct=100.0 * self.sectors_covered / float(NUM_YAW_SECTORS),
                ready_to_finalize=self.sectors_covered >= self.min_sectors_ready,
                guidance=self._build_guidance(False, "Step into camera view", self.sectors_covered),
                estimated_height_m=est_h, standing_quality=0.0,
            )
        z_px = roi_dep[::2, ::2][ys_r, xs_r]
        y_px = y_ray[rv0 + ys_r * 2] * z_px
        y_crown = float(np.percentile(y_px, 99.2))
        y_sole_raw = float(np.percentile(y_px, 0.8))
        floor_y_at_body = fp.y_at(0.0, z_body) if fp.valid else y_sole_raw
        if not bot_clipped and fp.valid and abs(y_sole_raw - floor_y_at_body) <= 0.14:
            y_sole = min(y_sole_raw, floor_y_at_body + 0.01)
        elif bot_clipped and fp.valid and floor_y_at_body < y_sole_raw:
            y_sole = floor_y_at_body
        else:
            y_sole = y_sole_raw

        height_m = y_crown - y_sole
        if not (0.95 <= height_m <= 2.25):
            return TurnaroundProgress(
                accepted=False, yaw_deg=0.0, sector_idx=-1,
                sectors_covered=self.sectors_covered,
                sector_counts=tuple(int(x) for x in self._sector_counts),
                progress_pct=100.0 * self.sectors_covered / float(NUM_YAW_SECTORS),
                ready_to_finalize=self.sectors_covered >= self.min_sectors_ready,
                guidance=self._build_guidance(False, "Stand upright facing the camera", self.sectors_covered),
                estimated_height_m=est_h, standing_quality=0.2,
            )

        if self._h_hist_count >= 8:
            h_ref = self._cached_h_p88
            if height_m < 0.84 * h_ref:
                return TurnaroundProgress(
                    accepted=False, yaw_deg=0.0, sector_idx=-1,
                    sectors_covered=self.sectors_covered,
                    sector_counts=tuple(int(x) for x in self._sector_counts),
                    progress_pct=100.0 * self.sectors_covered / float(NUM_YAW_SECTORS),
                    ready_to_finalize=self.sectors_covered >= self.min_sectors_ready,
                    guidance=self._build_guidance(False, "Stand tall while turning", self.sectors_covered),
                    estimated_height_m=est_h, standing_quality=0.35,
                )

        dt_roi = cv2.distanceTransform(roi_sil, cv2.DIST_L2, 3)

        (
            sl_rx_core, sl_rx_full, sl_xc, sl_z_front,
            sl_z_slope, sl_dt_max, sl_cnt, _sl_nruns,
            sl_l_x, sl_r_x, sl_lr_cnt,
        ) = _extract_slice_stats_roi_njit(
            roi_sil, roi_dep, dt_roi, x_ray, y_ray,
            rv0, ru0, y_sole, 1.0 / max(height_m, 0.5),
            tx, tz, bool(intr_s.flip_depth_x), NUM_HEIGHT_SLICES,
        )

        torso_sl = np.arange(13, 19)
        t_ok = sl_cnt[torso_sl] > 0
        if int(t_ok.sum()) < 3:
            return TurnaroundProgress(
                accepted=False, yaw_deg=0.0, sector_idx=-1,
                sectors_covered=self.sectors_covered,
                sector_counts=tuple(int(x) for x in self._sector_counts),
                progress_pct=100.0 * self.sectors_covered / float(NUM_YAW_SECTORS),
                ready_to_finalize=self.sectors_covered >= self.min_sectors_ready,
                guidance=self._build_guidance(False, "Keep torso visible", self.sectors_covered),
                estimated_height_m=est_h, standing_quality=0.25,
            )

        torso_rx = float(np.median(sl_rx_core[torso_sl[t_ok]]))
        torso_slope = float(np.median(sl_z_slope[torso_sl[t_ok]]))
        torso_xc = float(np.median(sl_xc[torso_sl[t_ok]]))
        self._last_center_3d = np.array((torso_xc, y_sole + 0.55 * height_m, z_body), dtype=np.float32)

        head_ok = sl_cnt[21:24] > 0
        foot_ok = sl_cnt[0:3] > 0
        skew_h = float(np.mean(sl_xc[21:24][head_ok]) - torso_xc) if np.any(head_ok) else 0.0
        skew_f = float(np.mean(sl_xc[0:3][foot_ok]) - torso_xc) if np.any(foot_ok) else 0.0
        profile_skew_x = 0.55 * skew_h + 0.45 * skew_f

        arm_sl = sl_rx_full[11:20][sl_cnt[11:20] > 0]
        arm_span_m = 2.0 * float(np.max(arm_sl)) if arm_sl.size > 0 else 0.0
        h_neck, h_shoulder, h_crotch = _detect_silhouette_landmarks(sl_rx_core, sl_rx_full, sl_cnt, sl_lr_cnt)

        hint_yaw = self._estimate_yaw_from_hint(joints_3d_hint) if joints_3d_hint is not None else None
        if hint_yaw is not None:
            yaw_rad = hint_yaw
            yaw_from_hint = True
        else:
            yaw_rad = self._estimate_yaw_pure_depth(torso_rx, torso_slope, profile_skew_x)
            yaw_from_hint = False

        hint_bones: np.ndarray | None = None
        hint_surf_dz: np.ndarray | None = None
        if joints_3d_hint is not None:
            jh = np.asarray(joints_3d_hint, dtype=np.float32)
            if jh.ndim == 2 and jh.shape[0] >= 17 and jh.shape[1] >= 3:
                j20 = np.zeros((20, 3), dtype=np.float32)
                n_copy = min(20, jh.shape[0])
                j20[:n_copy] = jh[:n_copy, :3]
                if jh.shape[0] < 20:
                    if float(j20[5, 2]) > 0.3 and float(j20[6, 2]) > 0.3:
                        j20[17] = 0.5 * (j20[5] + j20[6])
                    if float(j20[11, 2]) > 0.3 and float(j20[12, 2]) > 0.3:
                        j20[18] = 0.5 * (j20[11] + j20[12])
                    if float(j20[17, 2]) > 0.3 and float(j20[18, 2]) > 0.3:
                        j20[19] = 0.5 * (j20[17] + j20[18])
                hb = np.full(len(BONES), np.nan, dtype=np.float32)
                for bi, (pa, ch, _) in enumerate(BONES):
                    if float(j20[pa, 2]) > 0.3 and float(j20[ch, 2]) > 0.3:
                        bl = float(np.linalg.norm(j20[ch] - j20[pa]))
                        if _BONE_LO_ARR[bi] <= bl <= _BONE_HI_ARR[bi]:
                            hb[bi] = bl
                hint_bones = hb

                hdz = np.full(17, np.nan, dtype=np.float32)
                z_body_ir = z_body - tz
                for j in range(17):
                    if float(j20[j, 2]) > 0.35:
                        ud, vd = world_xyz_to_depth_pixel(j20[j], intr_s)
                        iu, iv = int(round(ud)), int(round(vd))
                        if 0 <= iu < ws and 0 <= iv < hs:
                            z_surf, _, _, _, _ = _sample_patch_roi_njit(
                                roi_dep, roi_sil, depth_m, step_s, rv0, ru0, iu, iv, 3, z_body_ir, float(j20[j, 2]) - tz, 0.35
                            )
                            if z_surf > 0.25:
                                dz = float(j20[j, 2]) - (z_surf + tz)
                                if 0.008 <= dz <= 0.24:
                                    hdz[j] = dz
                hint_surf_dz = hdz

        yaw_deg = math.degrees(yaw_rad) % 360.0
        sector_idx = int(yaw_deg // (360.0 / float(NUM_YAW_SECTORS))) % NUM_YAW_SECTORS

        self._height_samples.append(height_m)
        self._h_hist_count += 1
        h_bi = int((height_m - 0.95) * 200.0)  # 1 / 0.005 m
        if h_bi < 0:
            h_bi = 0
        elif h_bi >= 260:
            h_bi = 259
        self._h_hist_bins[h_bi] += 1
        self._cached_h_med = _hist_quantile(self._h_hist_bins, self._h_hist_count, 0.50, 0.95, 0.005)
        self._cached_h_p88 = _hist_quantile(self._h_hist_bins, self._h_hist_count, 0.88, 0.95, 0.005)
        self._sector_counts[sector_idx] += 1
        self._samples.append(
            _TurnaroundSample(
                yaw_rad=yaw_rad,
                yaw_from_hint=yaw_from_hint,
                height_m=height_m,
                y_sole=y_sole,
                y_crown=y_crown,
                floor_y=floor_y_at_body,
                z_body=z_body,
                sl_rx_core=sl_rx_core,
                sl_rx_full=sl_rx_full,
                sl_z_front=sl_z_front,
                sl_z_slope=sl_z_slope,
                sl_dt_max=sl_dt_max,
                sl_cnt=sl_cnt,
                sl_lr_cnt=sl_lr_cnt,
                sl_l_x=sl_l_x,
                sl_r_x=sl_r_x,
                h_neck=h_neck,
                h_shoulder=h_shoulder,
                h_crotch=h_crotch,
                torso_rx=torso_rx,
                torso_slope=torso_slope,
                profile_skew_x=profile_skew_x,
                arm_span_m=arm_span_m,
                hint_bones=hint_bones,
                hint_surf_dz=hint_surf_dz,
            )
        )
        if timestamp is not None:
            self._prev_ts = float(timestamp)

        sec_cov = self.sectors_covered
        est_h_now = self._cached_h_p88 if self._h_hist_count >= 5 else height_m
        standing_q = float(np.clip(1.0 - (0.25 if top_clipped else 0.0) - (0.25 if bot_clipped else 0.0), 0.2, 1.0))

        return TurnaroundProgress(
            accepted=True,
            yaw_deg=yaw_deg,
            sector_idx=sector_idx,
            sectors_covered=sec_cov,
            sector_counts=tuple(int(x) for x in self._sector_counts),
            progress_pct=round(100.0 * float(sec_cov) / float(NUM_YAW_SECTORS), 1),
            ready_to_finalize=sec_cov >= self.min_sectors_ready,
            guidance=self._build_guidance(True, "", sec_cov),
            estimated_height_m=est_h_now,
            standing_quality=standing_q,
        )

    def _refine_pure_depth_yaws(self) -> np.ndarray:
        """Globally refine pure-depth yaws once full turnaround min/max torso widths are observed."""
        n = len(self._samples)
        yaws = np.array([s.yaw_rad for s in self._samples], dtype=np.float64)
        if n < 6 or any(s.yaw_from_hint for s in self._samples):
            return yaws

        trx = np.clip(np.array([s.torso_rx for s in self._samples], dtype=np.float64), 0.075, 0.30)
        tsl = np.array([s.torso_slope for s in self._samples], dtype=np.float64)
        a = _fast_quantile_1d(trx, 0.92)
        b = _fast_quantile_1d(trx, 0.08)
        if a <= b + 0.015:
            return yaws

        mid_sq = 0.5 * (a * a + b * b)
        r2 = trx * trx
        two_th = np.arctan2(tsl * r2, r2 - mid_sq)
        unwrapped = np.empty(n, dtype=np.float64)
        unwrapped[0] = 0.5 * two_th[0]
        for i in range(1, n):
            d2 = _wrap_pi(float(two_th[i] - two_th[i - 1]))
            unwrapped[i] = unwrapped[i - 1] + float(np.clip(0.5 * d2, -0.70, 0.70))
        return unwrapped % (2.0 * math.pi)

    def finalize(self) -> BodyCalibrationProfile:
        """Solve the personalized volumetric `BodyCalibrationProfile` from all captured 360-deg turnaround frames."""
        if not self._samples:
            return BodyCalibrationProfile.default_profile(subject_id=self.subject_id)

        yaws = self._refine_pure_depth_yaws()
        n = len(self._samples)

        sec_bins = (np.floor(np.degrees(yaws) / (360.0 / float(NUM_YAW_SECTORS))).astype(np.int32)) % NUM_YAW_SECTORS
        sec_counts = np.bincount(sec_bins, minlength=NUM_YAW_SECTORS)
        sec_cov = int(np.sum(sec_counts >= 1))

        heights = np.array([s.height_m for s in self._samples], dtype=np.float64)
        height_m = float(np.clip(_fast_quantile_1d(heights, 0.90), 1.05, 2.20))
        floor_y = _fast_quantile_1d(np.array([s.floor_y for s in self._samples], dtype=np.float64), 0.50)
        fp_tup = self._floor_plane.as_tuple() if self._floor_plane.valid else (0.0, 0.0, floor_y)
        h_scale = height_m / 1.70

        slices_xy = np.zeros((NUM_HEIGHT_SLICES, 2), dtype=np.float32)
        all_rx_core = np.array([s.sl_rx_core for s in self._samples], dtype=np.float64)
        all_cnt = np.array([s.sl_cnt for s in self._samples], dtype=np.int32)
        all_lr_cnt = np.array([s.sl_lr_cnt for s in self._samples], dtype=np.int32)

        # Single-pass O(N) sector bucket groupby (eliminates 24x12=288 full-array boolean mask scans!)
        sector_buckets: list[list[int]] = [[] for _ in range(NUM_YAW_SECTORS)]
        for i_s, k_s in enumerate(sec_bins.tolist()):
            sector_buckets[k_s].append(i_s)
        sec_rx_by_k: list[np.ndarray | None] = [None] * NUM_YAW_SECTORS
        sec_cnt_by_k: list[np.ndarray | None] = [None] * NUM_YAW_SECTORS
        sec_ang_by_k: list[float] = [
            (float(k) + 0.5) * (2.0 * math.pi / float(NUM_YAW_SECTORS))
            for k in range(NUM_YAW_SECTORS)
        ]
        active_sectors: list[int] = []
        for k in range(NUM_YAW_SECTORS):
            b_idx = sector_buckets[k]
            if b_idx:
                idx_arr = np.asarray(b_idx, dtype=np.intp)
                sec_rx_by_k[k] = all_rx_core[idx_arr]
                sec_cnt_by_k[k] = all_cnt[idx_arr]
                active_sectors.append(k)

        for sl in range(NUM_HEIGHT_SLICES):
            fb_rx = float(_BASE_SLICE_RX_M[sl]) * h_scale
            fb_rz = float(_BASE_SLICE_RZ_M[sl]) * h_scale
            sec_ang: list[float] = []
            sec_rad: list[float] = []
            for k in active_sectors:
                rx_k = sec_rx_by_k[k]
                cnt_k = sec_cnt_by_k[k]
                assert rx_k is not None and cnt_k is not None
                vals = rx_k[cnt_k[:, sl] > 0, sl]
                if vals.size == 0:
                    continue
                sec_ang.append(sec_ang_by_k[k])
                sec_rad.append(_fast_quantile_1d(vals, 0.50))
            rx, rz = _fit_ellipse_radii_from_sectors(
                np.asarray(sec_ang, dtype=np.float64),
                np.asarray(sec_rad, dtype=np.float64),
                fb_rx, fb_rz,
            )
            rx = float(np.clip(rx, 0.025 * h_scale, 0.34 * h_scale))
            rz = float(np.clip(rz, 0.022 * h_scale, min(rx * 1.05, 0.28 * h_scale)))
            slices_xy[sl, 0] = rx
            slices_xy[sl, 1] = rz

        sm = slices_xy.copy()
        for sl in range(1, NUM_HEIGHT_SLICES - 1):
            if sl in (19, 20, 21):
                continue
            sm[sl] = 0.20 * slices_xy[sl - 1] + 0.60 * slices_xy[sl] + 0.20 * slices_xy[sl + 1]
        slices_xy = sm

        lean_torso_rz = float(np.mean(_BASE_SLICE_RZ_M[11:18])) * h_scale
        meas_torso_rz = float(np.mean(slices_xy[11:18, 1]))
        clothing_bulk = float(np.clip(meas_torso_rz / max(lean_torso_rz, 0.05), 0.72, 2.25))

        r_head_x, r_head_z = float(np.mean(slices_xy[21:23, 0])), float(np.mean(slices_xy[21:23, 1]))
        r_sh_x, r_sh_z = float(slices_xy[18, 0]), float(slices_xy[18, 1])
        r_hip_x, r_hip_z = float(np.mean(slices_xy[11:13, 0])), float(np.mean(slices_xy[11:13, 1]))

        leg_sep_frac = float(np.mean(all_lr_cnt[:, 3:9] > 0))
        r_knee_raw_x, r_knee_raw_z = float(np.mean(slices_xy[5:7, 0])), float(np.mean(slices_xy[5:7, 1]))
        r_ank_raw_x, r_ank_raw_z = float(np.mean(slices_xy[0:2, 0])), float(np.mean(slices_xy[0:2, 1]))
        if leg_sep_frac < 0.25:
            r_knee_ap = float(np.clip(r_knee_raw_z * 0.78, 0.035, 0.16))
            r_knee_lat = float(np.clip(r_knee_raw_x * 0.55, 0.040, 0.18))
            r_ank_ap = float(np.clip(r_ank_raw_z * 0.65, 0.022, 0.12))
            r_ank_lat = float(np.clip(r_ank_raw_x * 0.50, 0.026, 0.14))
        else:
            r_knee_ap = float(np.clip(r_knee_raw_z * 0.85, 0.032, 0.14))
            r_knee_lat = float(np.clip(r_knee_raw_x * 0.85, 0.036, 0.15))
            r_ank_ap = float(np.clip(r_ank_raw_z * 0.72, 0.020, 0.095))
            r_ank_lat = float(np.clip(r_ank_raw_x * 0.75, 0.024, 0.105))

        arm_bulk = 0.55 + 0.45 * clothing_bulk
        surf_r = np.array([
            np.clip(r_head_z * 0.68, 0.040, 0.105),
            np.clip(r_head_z * 0.44, 0.025, 0.075),
            np.clip(r_head_z * 0.44, 0.025, 0.075),
            np.clip(r_head_x * 0.58, 0.030, 0.085),
            np.clip(r_head_x * 0.58, 0.030, 0.085),
            np.clip(r_sh_z * 0.76, 0.045, 0.150),
            np.clip(r_sh_z * 0.76, 0.045, 0.150),
            np.clip(0.035 * h_scale * arm_bulk, 0.024, 0.085),
            np.clip(0.035 * h_scale * arm_bulk, 0.024, 0.085),
            np.clip(0.022 * h_scale * (0.7 + 0.3 * clothing_bulk), 0.016, 0.055),
            np.clip(0.022 * h_scale * (0.7 + 0.3 * clothing_bulk), 0.016, 0.055),
            np.clip(r_hip_z * 0.85, 0.055, 0.180),
            np.clip(r_hip_z * 0.85, 0.055, 0.180),
            r_knee_ap,
            r_knee_ap,
            r_ank_ap,
            r_ank_ap,
        ], dtype=np.float32)

        side_r = np.array([
            np.clip(r_head_x * 0.90, 0.055, 0.120),
            np.clip(r_head_x * 0.65, 0.035, 0.090),
            np.clip(r_head_x * 0.65, 0.035, 0.090),
            np.clip(r_head_z * 0.55, 0.030, 0.085),
            np.clip(r_head_z * 0.55, 0.030, 0.085),
            np.clip(r_sh_x * 0.52, 0.065, 0.175),
            np.clip(r_sh_x * 0.52, 0.065, 0.175),
            np.clip(0.040 * h_scale * arm_bulk, 0.028, 0.095),
            np.clip(0.040 * h_scale * arm_bulk, 0.028, 0.095),
            np.clip(0.026 * h_scale * (0.7 + 0.3 * clothing_bulk), 0.018, 0.060),
            np.clip(0.026 * h_scale * (0.7 + 0.3 * clothing_bulk), 0.018, 0.060),
            np.clip(r_hip_x * 0.72, 0.075, 0.210),
            np.clip(r_hip_x * 0.72, 0.075, 0.210),
            r_knee_lat,
            r_knee_lat,
            r_ank_lat,
            r_ank_lat,
        ], dtype=np.float32)

        hint_dz_list = [s.hint_surf_dz for s in self._samples if s.hint_surf_dz is not None]
        if len(hint_dz_list) >= 5:
            hdz_arr = np.asarray(hint_dz_list, dtype=np.float64)
            for j in range(17):
                vj = hdz_arr[:, j]
                vj = vj[np.isfinite(vj)]
                if vj.size >= 5:
                    med_dz = _fast_quantile_1d(vj, 0.50)
                    w_h = min(0.55, float(vj.size) / 30.0)
                    surf_r[j] = float((1.0 - w_h) * surf_r[j] + w_h * med_dz)
            for a_j, b_j in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)):
                avg = 0.5 * (float(surf_r[a_j]) + float(surf_r[b_j]))
                surf_r[a_j] = avg
                surf_r[b_j] = avg

        h_neck_med = _fast_quantile_1d(np.array([s.h_neck for s in self._samples], dtype=np.float64), 0.50)
        crotch_vals = [s.h_crotch for s in self._samples if np.any(s.sl_lr_cnt[4:12] > 0)]
        h_crotch_med = _fast_quantile_1d(np.asarray(crotch_vals, dtype=np.float64), 0.50) if len(crotch_vals) >= 3 else 0.458

        y_neck_rel = h_neck_med * height_m
        y_pelvis_rel = float(np.clip((h_crotch_med + 0.048) * height_m, 0.46 * height_m, 0.56 * height_m))
        y_ankle_rel = 0.044 * height_m
        torso_len = float(np.clip(y_neck_rel - y_pelvis_rel, 0.34, 0.68))
        leg_len = float(np.clip(y_pelvis_rel - y_ankle_rel, 0.52, 1.05))
        head_h = float(np.clip(height_m - y_neck_rel, 0.16, 0.32))

        deltoid_cap = float(np.clip(0.38 * r_sh_z, 0.032, 0.075))
        l_sh_half = float(np.clip(r_sh_x - deltoid_cap, 0.125, 0.255))

        hip_ratio = 0.58 / max(0.85, min(1.35, clothing_bulk))
        l_hip_half = float(np.clip(r_hip_x * hip_ratio, 0.075, 0.155))
        thigh_seps = []
        for s in self._samples:
            if s.sl_lr_cnt[8] > 0 or s.sl_lr_cnt[9] > 0:
                sl_t = 9 if s.sl_lr_cnt[9] > 0 else 8
                sep = abs(float(s.sl_l_x[sl_t] - s.sl_r_x[sl_t]))
                if 0.12 <= sep <= 0.36:
                    thigh_seps.append(0.5 * sep)
        if len(thigh_seps) >= 4:
            l_hip_half = float(0.55 * l_hip_half + 0.45 * _fast_quantile_1d(np.asarray(thigh_seps, dtype=np.float64), 0.65))

        max_span = _fast_quantile_1d(np.array([s.arm_span_m for s in self._samples], dtype=np.float64), 0.95)
        if max_span > 2.0 * r_sh_x + 0.45:
            arm_len = float(np.clip(0.5 * max_span - l_sh_half - 0.095 * height_m, 0.36, 0.72))
            l_uarm = 0.535 * arm_len
            l_farm = 0.465 * arm_len
        else:
            l_uarm = 0.168 * height_m
            l_farm = 0.146 * height_m

        bones = np.array([
            0.49 * torso_len,
            0.51 * torso_len,
            float(np.clip(0.62 * head_h, 0.11, 0.24)),
            l_sh_half,
            l_sh_half,
            l_uarm,
            l_uarm,
            l_farm,
            l_farm,
            l_hip_half,
            l_hip_half,
            0.512 * leg_len,
            0.512 * leg_len,
            0.488 * leg_len,
            0.488 * leg_len,
            float(np.clip(0.52 * r_head_x, 0.032, 0.068)),
            float(np.clip(0.52 * r_head_x, 0.032, 0.068)),
            float(np.clip(0.88 * r_head_z, 0.055, 0.115)),
            float(np.clip(0.88 * r_head_z, 0.055, 0.115)),
        ], dtype=np.float32)

        hint_b_list = [s.hint_bones for s in self._samples if s.hint_bones is not None]
        if len(hint_b_list) >= 4:
            hb_arr = np.asarray(hint_b_list, dtype=np.float64)
            for bi in range(len(BONES)):
                vb = hb_arr[:, bi]
                vb = vb[np.isfinite(vb)]
                if vb.size >= 4:
                    med_b = _fast_quantile_1d(vb, 0.50)
                    w_h = min(0.75, float(vb.size) / 24.0)
                    bones[bi] = float((1.0 - w_h) * bones[bi] + w_h * med_b)

        for ba, bb in BILATERAL_BONE_PAIRS:
            avg = 0.5 * (float(bones[ba]) + float(bones[bb]))
            bones[ba] = avg
            bones[bb] = avg
        bones = np.clip(bones, _BONE_LO_ARR, _BONE_HI_ARR).astype(np.float32)

        cov_q = float(sec_cov) / float(NUM_YAW_SECTORS)
        cnt_q = min(1.0, float(n) / 36.0)
        h_std = float(np.std(heights)) if heights.size > 2 else 0.05
        stab_q = float(np.clip(1.0 - h_std / 0.18, 0.25, 1.0))
        quality = float(np.clip(0.55 * cov_q + 0.25 * cnt_q + 0.20 * stab_q, 0.0, 1.0))

        return BodyCalibrationProfile(
            height_m=height_m,
            floor_y=floor_y,
            floor_plane=fp_tup,
            bone_lengths_m=bones,
            joint_surface_radius_m=surf_r,
            joint_side_radius_m=side_r,
            height_slices_radius_xy=slices_xy,
            clothing_bulk_index=clothing_bulk,
            sectors_covered=sec_cov,
            frames_used=n,
            calibration_quality=quality,
            subject_id=self.subject_id,
        )


# ---------------------------------------------------------------------------
# Capability 2: Real-Time Depth-Silhouette Medial-Axis Bone & Joint Extractor
# ---------------------------------------------------------------------------


@dataclass
class SilhouetteSkeletonEstimate:
    """Single-frame 20-joint metric 3D skeleton extracted purely from depth silhouette geometry."""

    joints_3d: np.ndarray                 # (20, 3) float32 Kononect world (X right, Y up, Z fwd) meters
    joints_2d: np.ndarray                 # (20, 2) float32 projected into full-res depth/RGB pixels
    confidence: np.ndarray                # (20,) float32 [0..1]
    active: bool
    torso_z: float
    floor_y: float | None
    estimated_yaw_rad: float
    arm_abducted: tuple[bool, bool]
    legs_separated: bool
    person_mask_half: np.ndarray | None = None
    elapsed_ms: float = 0.0


def estimate_skeleton_from_depth_silhouette(
    depth_m: np.ndarray,
    person_mask: np.ndarray | None = None,
    profile: BodyCalibrationProfile | None = None,
    *,
    intrinsics: DepthCameraIntrinsics | None = None,
    background_depth_m: np.ndarray | None = None,
    motion_map_half: np.ndarray | None = None,
    depth_span_half: np.ndarray | None = None,
    prior_center_3d: np.ndarray | None = None,
    prev_estimate: SilhouetteSkeletonEstimate | None = None,
    prev_yaw_rad: float | None = None,
    return_mask: bool = False,
) -> SilhouetteSkeletonEstimate:
    """Real-time (`< 1.5 ms/frame` CPU) 20-joint 3D skeleton extractor purely from a depth silhouette.

    Uses coarse-to-fine foreground segmentation -> tight-ROI 2D Euclidean Distance Transform
    (`cv2.distanceTransform`) -> medial-axis ridge tracking + torso surface-slope yaw estimation +
    calibrated bone-center surface radii. Works with ZERO RGB (e.g. pitch-dark rooms!).
    """
    t0 = time.perf_counter()
    depth_m = _ensure_depth_f32(depth_m)
    h_full, w_full = depth_m.shape[:2]

    prior_c = prior_center_3d
    if prior_c is None and prev_estimate is not None and prev_estimate.active:
        prior_c = prev_estimate.joints_3d[18]

    prof_fp = None
    if profile is not None:
        a, b, c = profile.floor_plane
        prof_fp = FloorPlane(a=a, b=b, c=c, valid=True, inlier_count=100)

    roi_sil, roi_dep, fp, z_body, (rv0, rv1, ru0, ru1), intr_s, step_s = _segment_person_roi(
        depth_m,
        person_mask=person_mask,
        intrinsics=intrinsics,
        background_depth_m=background_depth_m,
        motion_map_half=motion_map_half,
        depth_span_half=depth_span_half,
        floor_plane=prof_fp,
        prior_center_3d=prior_c,
    )
    hs, ws = intr_s.height, intr_s.width

    if z_body <= 0.35 or (rv1 - rv0) < 20 or (ru1 - ru0) < 8:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SilhouetteSkeletonEstimate(
            joints_3d=np.zeros((NUM_JOINTS, 3), dtype=np.float32),
            joints_2d=np.zeros((NUM_JOINTS, 2), dtype=np.float32),
            confidence=np.zeros(NUM_JOINTS, dtype=np.float32),
            active=False,
            torso_z=0.0,
            floor_y=fp.c if fp.valid else None,
            estimated_yaw_rad=0.0 if prev_yaw_rad is None else float(prev_yaw_rad),
            arm_abducted=(False, False),
            legs_separated=False,
            person_mask_half=None,
            elapsed_ms=dt_ms,
        )

    # 1. Tight-ROI 2D Euclidean Distance Transform (`~0.04 ms`!)
    dt_roi = cv2.distanceTransform(roi_sil, cv2.DIST_L2, 3)

    x_ray, y_ray = _get_ray_tables(intr_s)
    tx, ty, tz = (0.0, 0.0, 0.0) if intr_s.depth_aligned_to_rgb else intr_s.t_ir_to_rgb
    dcol_s = 0.5 * float(intr_s.dcol) * (float(ws) / 640.0)
    flip_x = bool(intr_s.flip_depth_x)

    z_body_ir = z_body - tz
    y_crown = float(y_ray[min(hs - 1, rv0 + 2)]) * z_body_ir
    y_sole_raw = float(y_ray[min(hs - 1, max(0, rv1 - 3))]) * z_body_ir
    floor_y_val = fp.y_at(0.0, z_body) if fp.valid else y_sole_raw
    bot_clipped = rv1 >= hs - 2
    if profile is not None:
        y_sole = min(y_sole_raw, y_crown - profile.height_m) if bot_clipped else y_sole_raw
    else:
        y_sole = min(y_sole_raw, floor_y_val) if (bot_clipped and fp.valid) else y_sole_raw
    sil_h_m = max(0.55, y_crown - y_sole)

    # 2. Single-pass 24-slice medial-axis extraction on tight ROI (`~0.10 ms`)
    (
        sl_rx_core, sl_rx_full, sl_xc, sl_z_front,
        sl_z_slope, sl_dt_max, sl_cnt, _sl_nruns,
        sl_l_x, sl_r_x, sl_lr_cnt,
    ) = _extract_slice_stats_roi_njit(
        roi_sil, roi_dep, dt_roi, x_ray, y_ray,
        rv0, ru0, y_sole, 1.0 / sil_h_m,
        tx, tz, flip_x, NUM_HEIGHT_SLICES,
    )

    prof = profile if profile is not None else BodyCalibrationProfile.default_profile(
        height_m=float(np.clip(sil_h_m, 1.35, 2.05)), floor_y=floor_y_val
    )
    blens = prof.bone_lengths_m

    # 3. Torso yaw from chest surface slope dz/dx + calibrated ellipse axes (scalar mean, zero np.median!)
    t_rx_sum = 0.0
    t_sl_sum = 0.0
    t_xc_sum = 0.0
    t_zf_sum = 0.0
    t_n = 0
    for s in range(13, 19):
        if sl_cnt[s] > 0:
            t_rx_sum += float(sl_rx_core[s])
            t_sl_sum += float(sl_z_slope[s])
            t_xc_sum += float(sl_xc[s])
            t_zf_sum += float(sl_z_front[s])
            t_n += 1
    if t_n > 0:
        inv_tn = 1.0 / float(t_n)
        torso_rx = t_rx_sum * inv_tn
        torso_slope = t_sl_sum * inv_tn
        torso_xc = t_xc_sum * inv_tn
        torso_z_surf = t_zf_sum * inv_tn
    else:
        torso_rx = float(prof.height_slices_radius_xy[16, 0])
        torso_slope = 0.0
        torso_xc = float(x_ray[(ru0 + ru1) >> 1]) * z_body_ir
        torso_z_surf = z_body

    a_t = 0.2 * float(
        prof.height_slices_radius_xy[14, 0] + prof.height_slices_radius_xy[15, 0]
        + prof.height_slices_radius_xy[16, 0] + prof.height_slices_radius_xy[17, 0]
        + prof.height_slices_radius_xy[18, 0]
    )
    b_t = 0.2 * float(
        prof.height_slices_radius_xy[14, 1] + prof.height_slices_radius_xy[15, 1]
        + prof.height_slices_radius_xy[16, 1] + prof.height_slices_radius_xy[17, 1]
        + prof.height_slices_radius_xy[18, 1]
    )
    if a_t > b_t + 0.012:
        r2 = torso_rx * torso_rx
        two_th = math.atan2(torso_slope * r2, r2 - 0.5 * (a_t * a_t + b_t * b_t))
        yaw_cand_a = 0.5 * two_th
        yaw_cand_b = yaw_cand_a + math.pi
        if prev_yaw_rad is not None:
            da = abs(_wrap_pi(yaw_cand_a - float(prev_yaw_rad)))
            db = abs(_wrap_pi(yaw_cand_b - float(prev_yaw_rad)))
            yaw_rad = yaw_cand_a if da <= db else yaw_cand_b
        else:
            yaw_rad = yaw_cand_a
    else:
        yaw_rad = 0.0 if prev_yaw_rad is None else float(prev_yaw_rad)
    yaw_rad = float(yaw_rad % (2.0 * math.pi))

    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    x_pol = -1.0 if flip_x else 1.0
    lx, lz = x_pol * cos_y, sin_y
    fx_v, fz_v = x_pol * sin_y, -cos_y

    # 4. Anatomical height landmarks
    h_neck, h_shoulder, h_crotch = _detect_silhouette_landmarks(sl_rx_core, sl_rx_full, sl_cnt, sl_lr_cnt)

    def _slice_xz(h_n: float, fb_x: float, fb_z: float) -> tuple[float, float]:
        s = int(round(h_n * float(NUM_HEIGHT_SLICES) - 0.5))
        if s < 0:
            s = 0
        elif s >= NUM_HEIGHT_SLICES:
            s = NUM_HEIGHT_SLICES - 1
        for d in (0, -1, 1, -2, 2):
            si = s + d
            if 0 <= si < NUM_HEIGHT_SLICES and sl_cnt[si] > 0:
                return float(sl_xc[si]), float(sl_z_front[si])
        return fb_x, fb_z

    r20 = prof.all_20_surface_radii_for_yaw(yaw_rad)
    j3 = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    conf = np.zeros(NUM_JOINTS, dtype=np.float32)

    # 5. Head (0..4) & Neck (17)
    hx, hz = _slice_xz(min(0.95, 0.5 * (1.0 + h_neck)), torso_xc, torso_z_surf)
    nx, nz = _slice_xz(h_neck, torso_xc, torso_z_surf)
    y_neck = y_sole + h_neck * sil_h_m
    y_head = y_sole + min(0.945, h_neck + 0.56 * (1.0 - h_neck)) * sil_h_m

    j3[17, 0], j3[17, 1], j3[17, 2] = nx, y_neck, nz + float(r20[17])
    hcx, hcy, hcz = hx, y_head, hz + float(r20[0])
    j3[0, 0], j3[0, 1], j3[0, 2] = hcx + 0.035 * fx_v, hcy, hcz + 0.035 * fz_v
    b15, b16, b17, b18 = float(blens[15]), float(blens[16]), float(blens[17]), float(blens[18])
    j3[1, 0], j3[1, 1], j3[1, 2] = j3[0, 0] + b15 * (0.72 * lx - 0.35 * fx_v), j3[0, 1] + 0.45 * b15, j3[0, 2] + b15 * (0.72 * lz - 0.35 * fz_v)
    j3[2, 0], j3[2, 1], j3[2, 2] = j3[0, 0] + b16 * (-0.72 * lx - 0.35 * fx_v), j3[0, 1] + 0.45 * b16, j3[0, 2] + b16 * (-0.72 * lz - 0.35 * fz_v)
    j3[3, 0], j3[3, 1], j3[3, 2] = hcx + b17 * lx, hcy, hcz + b17 * lz
    j3[4, 0], j3[4, 1], j3[4, 2] = hcx - b18 * lx, hcy, hcz - b18 * lz
    conf[0] = 0.86 if sl_cnt[22] > 0 else 0.55
    conf[1:5] = 0.50
    conf[17] = 0.88

    # 6. Spine (19), Pelvis (18), Shoulders (5, 6), Hips (11, 12)
    h_pelvis = max(0.44, min(0.56, h_crotch + 0.048))
    if profile is not None and sil_h_m < 0.86 * profile.height_m:
        y_pelvis = max(y_sole + 0.25 * sil_h_m, y_neck - float(blens[0] + blens[1]))
        h_pelvis = max(0.22, min(0.58, (y_pelvis - y_sole) / sil_h_m))
    else:
        y_pelvis = y_sole + h_pelvis * sil_h_m

    px, pz = _slice_xz(h_pelvis, torso_xc, torso_z_surf)
    spx, spz = _slice_xz(0.5 * (h_neck + h_pelvis), torso_xc, torso_z_surf)
    j3[18, 0], j3[18, 1], j3[18, 2] = px, y_pelvis, pz + float(r20[18])
    j3[19, 0], j3[19, 1], j3[19, 2] = spx, 0.5 * (y_neck + y_pelvis), spz + float(r20[19])
    conf[18] = 0.88
    conf[19] = 0.90

    sh_x_mid, sh_z_mid = _slice_xz(h_shoulder, nx, nz)
    y_sh = y_sole + h_shoulder * sil_h_m
    r_sh = float(r20[5])
    l_sh = float(blens[3])
    sh_zc = sh_z_mid + r_sh
    j3[5, 0], j3[5, 1], j3[5, 2] = sh_x_mid + l_sh * lx, y_sh, sh_zc + l_sh * lz
    j3[6, 0], j3[6, 1], j3[6, 2] = sh_x_mid - l_sh * lx, y_sh, sh_zc - l_sh * lz

    for sj in (5, 6):
        us, vs = _world_to_px_scalar(float(j3[sj, 0]), float(j3[sj, 1]), float(j3[sj, 2]), intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
        iu, iv = int(round(us)), int(round(vs))
        if 0 <= iu < ws and 0 <= iv < hs:
            zs, vr, _, _, _ = _sample_patch_roi_njit(roi_dep, roi_sil, depth_m, step_s, rv0, ru0, iu, iv, 3, z_body_ir, float(j3[sj, 2]) - tz, 0.35)
            if zs > 0.25:
                j3[sj, 2] = 0.55 * (zs + tz + r_sh) + 0.45 * float(j3[sj, 2])
                conf[sj] = 0.84 if vr > 0.4 else 0.65
            else:
                conf[sj] = 0.65
        else:
            conf[sj] = 0.60

    l_hip = float(blens[9])
    j3[11, 0], j3[11, 1], j3[11, 2] = j3[18, 0] + l_hip * lx, j3[18, 1] - 0.02, j3[18, 2] + l_hip * lz
    j3[12, 0], j3[12, 1], j3[12, 2] = j3[18, 0] - l_hip * lx, j3[18, 1] - 0.02, j3[18, 2] - l_hip * lz
    conf[11] = 0.80
    conf[12] = 0.80

    # 7. Dual-Leg Medial Axis Extraction on tight ROI
    _, v_pelv_px = _world_to_px_scalar(float(j3[18, 0]), float(j3[18, 1]), float(j3[18, 2]), intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
    y_leg0 = max(4, min(roi_sil.shape[0] - 2, int(round(v_pelv_px)) - rv0))
    v_leg0 = rv0 + y_leg0
    two_cnt, has_two, u_neg, u_pos, z_neg, z_pos = _extract_leg_runs_roi_njit(roi_sil, roi_dep, dt_roi, y_leg0, rv0, ru0)
    legs_separated = (float(two_cnt) / float(max(1, has_two.shape[0]))) >= 0.22

    u_lhip, _ = _world_to_px_scalar(float(j3[11, 0]), float(j3[11, 1]), float(j3[11, 2]), intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
    u_rhip, _ = _world_to_px_scalar(float(j3[12, 0]), float(j3[12, 1]), float(j3[12, 2]), intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
    left_is_pos_u = u_lhip >= u_rhip

    l_thigh = float(blens[11])
    l_shin = float(blens[13])
    y_knee_exp = max(y_sole + 0.14 * sil_h_m, y_pelvis - l_thigh)
    y_ank_exp = max(y_sole + 0.035 * sil_h_m, y_knee_exp - l_shin)
    _, v_knee_f = _world_to_px_scalar(px, y_knee_exp, pz + float(r20[18]), intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
    _, v_ank_f = _world_to_px_scalar(px, y_ank_exp, pz + float(r20[18]), intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)

    for (j_l, j_r, v_tgt, rad_m, c_scale) in (
        (13, 14, v_knee_f, float(r20[13]), 1.0),
        (15, 16, v_ank_f, float(r20[15]), 0.75 if bot_clipped else 1.0),
    ):
        is_two, un, up, zn, zp, vm = _sample_leg_band_njit(has_two, u_neg, u_pos, z_neg, z_pos, v_leg0, v_tgt, z_body_ir)
        if is_two > 0:
            xn, yn, znw = _px_to_world_scalar(un, vm, zn + rad_m, intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
            xp, yp, zpw = _px_to_world_scalar(up, vm, zp + rad_m, intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
            if left_is_pos_u:
                j3[j_l, 0], j3[j_l, 1], j3[j_l, 2] = xp, yp, zpw
                j3[j_r, 0], j3[j_r, 1], j3[j_r, 2] = xn, yn, znw
            else:
                j3[j_l, 0], j3[j_l, 1], j3[j_l, 2] = xn, yn, znw
                j3[j_r, 0], j3[j_r, 1], j3[j_r, 2] = xp, yp, zpw
            conf[j_l] = 0.80 * c_scale
            conf[j_r] = 0.80 * c_scale
        elif un > 0.0:
            xm, ym, zmw = _px_to_world_scalar(un, vm, zn + rad_m, intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
            off_l = 0.78 * l_hip
            j3[j_l, 0], j3[j_l, 1], j3[j_l, 2] = xm + off_l * lx, ym, zmw + off_l * lz
            j3[j_r, 0], j3[j_r, 1], j3[j_r, 2] = xm - off_l * lx, ym, zmw - off_l * lz
            conf[j_l] = 0.44 * c_scale
            conf[j_r] = 0.44 * c_scale
        else:
            pa_l, pa_r = (11, 12) if j_l == 13 else (13, 14)
            dy_fb = -l_thigh if j_l == 13 else -l_shin
            j3[j_l, 0], j3[j_l, 1], j3[j_l, 2] = j3[pa_l, 0], j3[pa_l, 1] + dy_fb, j3[pa_l, 2]
            j3[j_r, 0], j3[j_r, 1], j3[j_r, 2] = j3[pa_r, 0], j3[pa_r, 1] + dy_fb, j3[pa_r, 2]
            conf[j_l] = 0.28 * c_scale
            conf[j_r] = 0.28 * c_scale

    # 8. Extended / Abducted Arms strictly above pelvis (`y < y_leg0`, zero NumPy allocations!)
    y_bot_arm = max(6, min(roi_sil.shape[0], y_leg0))
    u_torso_mid, _ = _world_to_px_scalar(torso_xc, y_sh, torso_z_surf, intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
    u_lsh, v_lsh = _world_to_px_scalar(float(j3[5, 0]), float(j3[5, 1]), float(j3[5, 2]), intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
    u_rsh, v_rsh = _world_to_px_scalar(float(j3[6, 0]), float(j3[6, 1]), float(j3[6, 2]), intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
    r_elb = float(r20[7])
    r_wri = float(r20[9])
    l_uarm = float(blens[5])
    l_farm = float(blens[7])
    l_side_u = 1 if u_lsh >= u_rsh else -1
    r_side_u = -l_side_u
    cos2_y = cos_y * cos_y
    sin2_y = sin_y * sin_y
    inv_sil_h = 1.0 / sil_h_m

    arm_flags = [False, False]
    for a_idx, (sh_j, elb_j, wri_j, u_sh, v_sh, side_u, sgn_l) in enumerate((
        (5, 7, 9, u_lsh, v_lsh, l_side_u, 1.0),
        (6, 8, 10, u_rsh, v_rsh, r_side_u, -1.0),
    )):
        ok_a, ue, ve, ze, uw, vw, zw, max_px = _extract_protruding_arm_roi_njit(
            roi_sil, roi_dep, dt_roi, y_ray, prof.height_slices_radius_xy,
            rv0, ru0, u_sh, v_sh, side_u, u_torso_mid,
            y_sole, inv_sil_h, z_body, z_body_ir, float(intr_s.fx), cos2_y, sin2_y, y_bot_arm,
        )
        accepted_arm = False
        if ok_a > 0:
            ex, ey, ez = _px_to_world_scalar(ue, ve, ze + r_elb, intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
            wx, wy, wz = _px_to_world_scalar(uw, vw, zw + r_wri, intr_s.fx, intr_s.fy, intr_s.cx, intr_s.cy, tx, ty, tz, dcol_s, flip_x, ws)
            reach = math.sqrt((wx - float(j3[sh_j, 0])) ** 2 + (wy - float(j3[sh_j, 1])) ** 2 + (wz - float(j3[sh_j, 2])) ** 2)
            if 0.14 <= reach <= 1.38 * (l_uarm + l_farm):
                j3[elb_j, 0], j3[elb_j, 1], j3[elb_j, 2] = ex, ey, ez
                j3[wri_j, 0], j3[wri_j, 1], j3[wri_j, 2] = wx, wy, wz
                c_arm = max(0.55, min(0.85, 0.55 + 0.30 * min(1.0, max_px / 40.0)))
                conf[elb_j] = c_arm
                conf[wri_j] = c_arm * 0.95
                accepted_arm = True
        if not accepted_arm:
            j3[elb_j, 0] = float(j3[sh_j, 0]) + 0.03 * sgn_l * lx
            j3[elb_j, 1] = float(j3[sh_j, 1]) - l_uarm * 0.97
            j3[elb_j, 2] = float(j3[sh_j, 2]) + 0.03 * sgn_l * lz
            j3[wri_j, 0] = float(j3[elb_j, 0]) + 0.04 * fx_v
            j3[wri_j, 1] = float(j3[elb_j, 1]) - l_farm * 0.95
            j3[wri_j, 2] = float(j3[elb_j, 2]) + 0.04 * fz_v
            conf[elb_j] = 0.28
            conf[wri_j] = 0.22
        arm_flags[a_idx] = accepted_arm

    # 9. Soft hierarchical bone-length projection & floor contact clamp
    _project_bones_soft_njit(j3, conf, blens, _BONE_P_ARR, _BONE_C_ARR, 0.45, 2)
    if fp.valid:
        for aj in (15, 16):
            fy_min = fp.y_at(float(j3[aj, 0]), float(j3[aj, 2])) + 0.04
            if float(j3[aj, 1]) < fy_min:
                j3[aj, 1] = fy_min

    intr_full = _resolve_intrinsics(intrinsics, h_full, w_full)
    dcol_f = 0.5 * float(intr_full.dcol) * (float(w_full) / 640.0)
    j2 = _project_20_joints_2d_njit(
        j3, intr_full.fx, intr_full.fy, intr_full.cx, intr_full.cy, tx, ty, tz, dcol_f, flip_x, w_full
    )

    mask_out: np.ndarray | None = None
    if return_mask:
        mask_out = np.zeros((hs, ws), dtype=np.uint8)
        mask_out[rv0:rv1, ru0:ru1] = roi_sil

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return SilhouetteSkeletonEstimate(
        joints_3d=j3,
        joints_2d=j2,
        confidence=conf,
        active=True,
        torso_z=float(j3[18, 2]),
        floor_y=fp.c if fp.valid else None,
        estimated_yaw_rad=yaw_rad,
        arm_abducted=(arm_flags[0], arm_flags[1]),
        legs_separated=bool(legs_separated),
        person_mask_half=mask_out,
        elapsed_ms=dt_ms,
    )


# ---------------------------------------------------------------------------
# Capability 3: Volumetric Silhouette Containment & Depth-Core Refinement
# ---------------------------------------------------------------------------


@dataclass
class SilhouetteRefinementReport:
    """Observable diagnostics for every volumetric depth-core & free-space-carving refinement."""

    joints_z_refined: int = 0
    joints_xy_clamped: int = 0
    free_space_carves: int = 0
    max_shift_m: float = 0.0
    per_joint_shift_m: np.ndarray = field(default_factory=lambda: np.zeros(NUM_JOINTS, dtype=np.float32))
    elapsed_ms: float = 0.0


def refine_joints_with_silhouette_volume(
    joints_3d: np.ndarray,
    confidence: np.ndarray,
    depth_m: np.ndarray,
    *,
    person_mask: np.ndarray | None = None,
    profile: BodyCalibrationProfile | None = None,
    intrinsics: DepthCameraIntrinsics | None = None,
    states: Sequence[str] | None = None,
    max_correction_m: float = 0.28,
    enable_free_space_carve: bool = True,
    enable_depth_core: bool = True,
    yaw_rad: float | None = None,
) -> tuple[np.ndarray, SilhouetteRefinementReport]:
    """Refine any predicted 3D skeleton against live depth silhouette volume + calibrated `BodyCalibrationProfile`.

    Two strictly physics-backed, C1-smooth refinements (`< 0.6 ms/frame` CPU):
      1. **Safe 3D Free-Space Carving**: Pulls a joint's `(X, Y)` smoothly back inside the live 2D person
         silhouette ONLY when depth positively proves empty background space behind the joint
         (`depth_obs > z_joint + 0.25m`, outside silhouette), NEVER carving across foreground occluders
         (`depth_obs < z_body - 0.22m`) or black-clothing IR absorption voids (`depth == 0`)!
      2. **Volumetric Depth-Core Slab Anchoring**: When live person surface depth `z_surf` is directly
         observed on the person silhouette at `(u, v)`, prevents joints from floating in empty air in front
         of the body (`z < z_surf + 0.20*r`) or bleeding behind the calibrated body hull
         (`z > z_surf + max(2.25*r, r + 0.14)`), and smoothly pulls low-confidence/occluded joints toward
         `z_surf + r_eff(yaw)`!
    """
    t0 = time.perf_counter()
    j_in = np.ascontiguousarray(joints_3d, dtype=np.float32)
    n_j = j_in.shape[0]
    c_in = np.ascontiguousarray(confidence, dtype=np.float32).reshape(-1)
    shifts = np.zeros(NUM_JOINTS, dtype=np.float32)

    if depth_m is None or depth_m.ndim != 2 or n_j < 17:
        return j_in.copy(), SilhouetteRefinementReport(per_joint_shift_m=shifts, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    depth_m = _ensure_depth_f32(depth_m)

    if n_j >= 19 and float(j_in[18, 2]) > 0.35:
        prior_c = j_in[18, :3]
    elif float(j_in[11, 2]) > 0.35 and float(j_in[12, 2]) > 0.35:
        prior_c = 0.5 * (j_in[11, :3] + j_in[12, :3])
    else:
        prior_c = None

    prof_fp = None
    if profile is not None:
        a, b, c = profile.floor_plane
        prof_fp = FloorPlane(a=a, b=b, c=c, valid=True, inlier_count=100)

    roi_sil, roi_dep, _fp, z_body, (rv0, rv1, ru0, ru1), intr_s, step_s = _segment_person_roi(
        depth_m,
        person_mask=person_mask,
        intrinsics=intrinsics,
        floor_plane=prof_fp,
        prior_center_3d=prior_c,
    )
    hs, ws = intr_s.height, intr_s.width
    if z_body <= 0.35 or (rv1 - rv0) < 16:
        return j_in.copy(), SilhouetteRefinementReport(per_joint_shift_m=shifts, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    if yaw_rad is None:
        if float(j_in[5, 2]) > 0.3 and float(j_in[6, 2]) > 0.3:
            yaw_eff = math.atan2(float(j_in[5, 2] - j_in[6, 2]), float(j_in[5, 0] - j_in[6, 0]))
        else:
            yaw_eff = 0.0
    else:
        yaw_eff = float(yaw_rad)

    prof = profile if profile is not None else BodyCalibrationProfile.default_profile()
    r20 = prof.all_20_surface_radii_for_yaw(yaw_eff)
    tx, ty, tz = (0.0, 0.0, 0.0) if intr_s.depth_aligned_to_rgb else intr_s.t_ir_to_rgb
    dcol_s = 0.5 * float(intr_s.dcol) * (float(ws) / 640.0)
    z_body_ir = z_body - tz

    if enable_free_space_carve:
        sil_pts_u, sil_pts_v, n_sil_pts = _collect_boundary_pts_njit(roi_sil, rv0, ru0, 220)
    else:
        sil_pts_u, sil_pts_v, n_sil_pts = _DUMMY_PTS_1, _DUMMY_PTS_1, 0

    is_occ_arr = np.zeros(NUM_JOINTS, dtype=np.uint8)
    if states is not None:
        for k in range(min(NUM_JOINTS, len(states))):
            if states[k] != "VISIBLE":
                is_occ_arr[k] = 1

    j_out, shifts, z_refined, xy_clamped, fs_carves, max_shift = _refine_joints_loop_njit(
        j_in, c_in, is_occ_arr, r20,
        roi_dep, roi_sil, depth_m, step_s, rv0, ru0,
        sil_pts_u, sil_pts_v, n_sil_pts, z_body_ir,
        float(intr_s.fx), float(intr_s.fy), float(intr_s.cx), float(intr_s.cy),
        float(tx), float(ty), float(tz), float(dcol_s), bool(intr_s.flip_depth_x),
        ws, hs, float(max_correction_m), bool(enable_free_space_carve), bool(enable_depth_core),
        _REFINE_IDXS_ARR,
    )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return j_out, SilhouetteRefinementReport(
        joints_z_refined=int(z_refined),
        joints_xy_clamped=int(xy_clamped),
        free_space_carves=int(fs_carves),
        max_shift_m=float(max_shift),
        per_joint_shift_m=shifts,
        elapsed_ms=dt_ms,
    )


def warmup_silhouette_jit() -> float:
    """Pre-compile Numba kernels on a dummy 640x480 depth frame so live frame 1 incurs zero JIT pause."""
    global _JIT_WARMED
    t0 = time.perf_counter()
    if _JIT_WARMED:
        return 0.0
    dummy_d = np.full((480, 640), 3.4, dtype=np.float32)
    dummy_d[70:430, 260:380] = 2.0
    dummy_m = (dummy_d < 2.5).astype(np.uint8) * 255
    dummy_m240 = dummy_m[::2, ::2].copy()
    bg = DepthBackgroundModel()
    bg.update(dummy_d)
    bg.update(dummy_d)
    est = estimate_skeleton_from_depth_silhouette(dummy_d, person_mask=None)
    estimate_skeleton_from_depth_silhouette(dummy_d, person_mask=dummy_m)
    refine_joints_with_silhouette_volume(est.joints_3d, est.confidence, dummy_d, person_mask=dummy_m)
    refine_joints_with_silhouette_volume(est.joints_3d, est.confidence, dummy_d, person_mask=dummy_m240)
    _JIT_WARMED = True
    return (time.perf_counter() - t0) * 1000.0


__all__ = [
    "BILATERAL_BONE_PAIRS",
    "BONES",
    "BONE_ABS_BOUNDS",
    "BodyCalibrationProfile",
    "DEFAULT_JOINT_SIDE_RADIUS_M",
    "DEFAULT_JOINT_SURFACE_RADIUS_M",
    "DepthBackgroundModel",
    "DepthCameraIntrinsics",
    "FloorPlane",
    "JOINT_NAMES",
    "NUM_HEIGHT_SLICES",
    "NUM_JOINTS",
    "NUM_YAW_SECTORS",
    "SKELETON_EDGES",
    "SilhouetteRefinementReport",
    "SilhouetteSkeletonEstimate",
    "TurnaroundBodyCalibrator",
    "TurnaroundProgress",
    "depth_pixel_to_world_xyz",
    "estimate_floor_plane",
    "estimate_skeleton_from_depth_silhouette",
    "refine_joints_with_silhouette_volume",
    "segment_person_from_depth",
    "warmup_silhouette_jit",
    "world_xyz_to_depth_pixel",
    "world_xyz_to_rgb_pixel",
]
