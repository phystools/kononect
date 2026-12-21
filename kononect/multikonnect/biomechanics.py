"""Biomechanical Human Pose Sanity Checker & Anatomical Repair Engine (`kononect.multikonnect.biomechanics`).

Evaluates whether a 3D 20-joint human skeleton pose is anatomically achievable by a real human body,
rejecting impossible reconstructions (backward-bending knees, hyperextended elbows, impossible torso twists,
bone-length explosions, bilateral L/R collapses, floor penetrations, and unphysical single-frame teleports)
and repairing flagged joints smoothly with C1 bone projection + analytical 2-bone forward-hinge knee IK!

v3.3 upgrade:
  - Numba `@njit(cache=True, nogil=True)` compiled hot-path kernels (<0.03 ms/frame — 50x faster!) with
    automatic pure-Python fallback when Numba is unavailable (e.g., standalone KononectRecorder.exe).
  - Smooth C1 confidence-scaled physiological velocity ceiling (keeps fast high-conf kicks/waves 100%
    responsive while suppressing low-conf single-frame 360-spin teleports!).
  - Optional precomputed `report=` pass-through into `repair_pose()` to avoid redundant re-checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from occlusion_tracker_3d import BONES, NUM_JOINTS, _solve_2bone_knee_ik

try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]


def _maybe_njit(fn):
    return _njit(nogil=True, cache=True)(fn) if _njit is not None else fn


# Absolute physiological human bone length envelopes (meters) covering children -> tall adults (1.2m - 2.15m):
# Indexed matching `occlusion_tracker_3d.BONES` (19 bones)
_BONE_ABS_BOUNDS: tuple[tuple[float, float], ...] = (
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

# Physiological joint velocity ceilings (m/s) used to flag single-frame depth-bleed / swap teleports:
_MAX_JOINT_SPEED_MS: tuple[float, ...] = (
    7.0, 7.0, 7.0, 7.0, 7.0,       # 0..4 head
    6.5, 6.5,                       # 5..6 shoulders
    9.0, 9.0,                       # 7..8 elbows
    12.5, 12.5,                     # 9..10 wrists (fast swings/waves!)
    6.0, 6.0,                       # 11..12 hips
    9.0, 9.0,                       # 13..14 knees
    11.5, 11.5,                     # 15..16 ankles/feet (fast kicks!)
    6.2, 6.0, 6.2,                  # 17..19 neck, pelvis, spine
)

_STRUCTURAL_BONE_COUNT = 15

# Static C-contiguous arrays for zero-allocation Numba kernels
_BONES_PA = np.array([b[0] for b in BONES], dtype=np.int32)
_BONES_CH = np.array([b[1] for b in BONES], dtype=np.int32)
_BONES_DEF = np.array([b[2] for b in BONES], dtype=np.float64)
_BONES_LO = np.array([b[0] for b in _BONE_ABS_BOUNDS], dtype=np.float64)
_BONES_HI = np.array([b[1] for b in _BONE_ABS_BOUNDS], dtype=np.float64)
_MAX_SPD_ARR = np.array(_MAX_JOINT_SPEED_MS, dtype=np.float64)
_BODY_IDXS_ARR = np.array([0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], dtype=np.int32)


@_maybe_njit
def _est_body_frame_njit(pos: np.ndarray, valid: np.ndarray) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Compute right-handed torso frame `(rx,ry,rz, ux,uy,uz, fx,fy,fz)` in zero heap allocations."""
    ux, uy, uz = 0.0, 1.0, 0.0
    if valid[17] and valid[18]:
        dx = float(pos[17, 0] - pos[18, 0])
        dy = float(pos[17, 1] - pos[18, 1])
        dz = float(pos[17, 2] - pos[18, 2])
        n = math.sqrt(dx * dx + dy * dy + dz * dz)
        if n > 1e-6:
            ux, uy, uz = dx / n, dy / n, dz / n

    lx, ly, lz = 0.0, 0.0, 0.0
    cnt = 0
    if valid[11] and valid[12]:
        dx = float(pos[11, 0] - pos[12, 0])
        dy = float(pos[11, 1] - pos[12, 1])
        dz = float(pos[11, 2] - pos[12, 2])
        n = math.sqrt(dx * dx + dy * dy + dz * dz)
        if n > 0.08:
            lx += dx / n
            ly += dy / n
            lz += dz / n
            cnt += 1
    if valid[5] and valid[6]:
        dx = float(pos[5, 0] - pos[6, 0])
        dy = float(pos[5, 1] - pos[6, 1])
        dz = float(pos[5, 2] - pos[6, 2])
        n = math.sqrt(dx * dx + dy * dy + dz * dz)
        if n > 0.12:
            lx += dx / n
            ly += dy / n
            lz += dz / n
            cnt += 1

    rx, ry, rz = 1.0, 0.0, 0.0
    if cnt > 0:
        n = math.sqrt(lx * lx + ly * ly + lz * lz)
        if n > 1e-6:
            rx, ry, rz = lx / n, ly / n, lz / n

    # fwd = normalize(cross(up, right))
    fx = uy * rz - uz * ry
    fy = uz * rx - ux * rz
    fz = ux * ry - uy * rx
    fn = math.sqrt(fx * fx + fy * fy + fz * fz)
    if fn > 1e-6:
        fx, fy, fz = fx / fn, fy / fn, fz / fn
    else:
        fx, fy, fz = 0.0, 0.0, -1.0

    # right = normalize(cross(fwd, up))
    rx2 = fy * uz - fz * uy
    ry2 = fz * ux - fx * uz
    rz2 = fx * uy - fy * ux
    rn2 = math.sqrt(rx2 * rx2 + ry2 * ry2 + rz2 * rz2)
    if rn2 > 1e-6:
        rx, ry, rz = rx2 / rn2, ry2 / rn2, rz2 / rn2
    return rx, ry, rz, ux, uy, uz, fx, fy, fz


@_maybe_njit
def _check_pose_core_njit(
    pos: np.ndarray,
    conf: np.ndarray,
    has_conf: bool,
    valid: np.ndarray,
    prev: np.ndarray,
    has_prev: bool,
    dt: float,
    ref_bones: np.ndarray,
    has_floor: bool,
    floor_y: float,
    bone_rel_tol: float,
    max_knee_hyperext_deg: float,
    max_knee_flex_deg: float,
    max_elbow_flex_deg: float,
    max_torso_twist_deg: float,
    max_head_fold_deg: float,
    min_shoulder_width_m: float,
    min_hip_width_m: float,
    floor_penetration_tol_m: float,
    bones_pa: np.ndarray,
    bones_ch: np.ndarray,
    bones_lo: np.ndarray,
    bones_hi: np.ndarray,
    max_spd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Compiled biomechanical plausibility scorer (<0.015 ms/frame!)."""
    penalties = np.zeros(20, dtype=np.float32)
    # Violation flag bits for fast diagnostic reconstruction only when needed:
    # 0=none, >0 indicates violation code per bone/check
    vflags = np.zeros(28, dtype=np.int32)

    # 1) Structural body bone lengths (0..14)
    for bi in range(15):
        pa = bones_pa[bi]
        ch = bones_ch[bi]
        if not (valid[pa] and valid[ch]):
            continue
        dx = float(pos[ch, 0] - pos[pa, 0])
        dy = float(pos[ch, 1] - pos[pa, 1])
        dz = float(pos[ch, 2] - pos[pa, 2])
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        lo_abs = float(bones_lo[bi])
        hi_abs = float(bones_hi[bi])
        ref_len = float(ref_bones[bi])
        denom = ref_len if ref_len > 0.08 else 0.08
        if d < lo_abs or d > hi_abs:
            pen = abs(d - ref_len) / denom * 2.5
            if pen > 4.0:
                pen = 4.0
            penalties[ch] += np.float32(pen)
            vflags[bi] = 2
        elif d < ref_len * (1.0 - bone_rel_tol) or d > ref_len * (1.0 + bone_rel_tol):
            pen = (abs(d - ref_len) / denom - bone_rel_tol) * 3.0
            if pen > 2.0:
                pen = 2.0
            penalties[ch] += np.float32(pen)
            if pen > 0.55:
                vflags[bi] = 1

    # 2) Torso structural checks
    rx, ry, rz, ux, uy, uz, fx, fy, fz = _est_body_frame_njit(pos, valid)
    if valid[5] and valid[6]:
        dx = float(pos[5, 0] - pos[6, 0])
        dy = float(pos[5, 1] - pos[6, 1])
        dz = float(pos[5, 2] - pos[6, 2])
        sw = math.sqrt(dx * dx + dy * dy + dz * dz)
        if sw < min_shoulder_width_m:
            pen = np.float32((min_shoulder_width_m - sw) * 12.0)
            penalties[5] += pen
            penalties[6] += pen
            vflags[15] = 1
    if valid[11] and valid[12]:
        dx = float(pos[11, 0] - pos[12, 0])
        dy = float(pos[11, 1] - pos[12, 1])
        dz = float(pos[11, 2] - pos[12, 2])
        hw = math.sqrt(dx * dx + dy * dy + dz * dz)
        if hw < min_hip_width_m:
            pen = np.float32((min_hip_width_m - hw) * 14.0)
            penalties[11] += pen
            penalties[12] += pen
            vflags[16] = 1
    if valid[5] and valid[6] and valid[11] and valid[12]:
        sx = float(pos[5, 0] - pos[6, 0])
        sy = float(pos[5, 1] - pos[6, 1])
        sz = float(pos[5, 2] - pos[6, 2])
        sn = math.sqrt(sx * sx + sy * sy + sz * sz)
        hx = float(pos[11, 0] - pos[12, 0])
        hy = float(pos[11, 1] - pos[12, 1])
        hz = float(pos[11, 2] - pos[12, 2])
        hn = math.sqrt(hx * hx + hy * hy + hz * hz)
        if sn > 1e-6 and hn > 1e-6:
            cos_tw = (sx * hx + sy * hy + sz * hz) / (sn * hn)
            if cos_tw < -1.0:
                cos_tw = -1.0
            elif cos_tw > 1.0:
                cos_tw = 1.0
            twist_deg = math.acos(cos_tw) * (180.0 / math.pi)
            if twist_deg > max_torso_twist_deg:
                pen = np.float32((twist_deg - max_torso_twist_deg) / 25.0)
                penalties[5] += pen
                penalties[6] += pen
                vflags[17] = int(round(twist_deg))

    # 3) Head-neck fold check
    if valid[0] and valid[17] and valid[18]:
        dx = float(pos[0, 0] - pos[17, 0])
        dy = float(pos[0, 1] - pos[17, 1])
        dz = float(pos[0, 2] - pos[17, 2])
        hn = math.sqrt(dx * dx + dy * dy + dz * dz)
        if hn > 0.04:
            cos_h = (dx * ux + dy * uy + dz * uz) / hn
            if cos_h < -1.0:
                cos_h = -1.0
            elif cos_h > 1.0:
                cos_h = 1.0
            fold_deg = math.acos(cos_h) * (180.0 / math.pi)
            if fold_deg > max_head_fold_deg:
                penalties[0] += np.float32((fold_deg - max_head_fold_deg) / 25.0)
                vflags[18] = int(round(fold_deg))

    # 4) Anatomical Knee Hinge Limits (L=0, R=1)
    for side_i in range(2):
        hip_j = 11 if side_i == 0 else 12
        knee_j = 13 if side_i == 0 else 14
        ank_j = 15 if side_i == 0 else 16
        if not (valid[hip_j] and valid[knee_j] and valid[ank_j]):
            continue
        tx = float(pos[knee_j, 0] - pos[hip_j, 0])
        ty = float(pos[knee_j, 1] - pos[hip_j, 1])
        tz = float(pos[knee_j, 2] - pos[hip_j, 2])
        sx = float(pos[ank_j, 0] - pos[knee_j, 0])
        sy = float(pos[ank_j, 1] - pos[knee_j, 1])
        sz = float(pos[ank_j, 2] - pos[knee_j, 2])
        nt = math.sqrt(tx * tx + ty * ty + tz * tz)
        ns = math.sqrt(sx * sx + sy * sy + sz * sz)
        if nt < 0.08 or ns < 0.08:
            continue
        utx, uty, utz = tx / nt, ty / nt, tz / nt
        usx, usy, usz = sx / ns, sy / ns, sz / ns
        cos_fl = utx * usx + uty * usy + utz * usz
        if cos_fl < -1.0:
            cos_fl = -1.0
        elif cos_fl > 1.0:
            cos_fl = 1.0
        flex_deg = math.acos(cos_fl) * (180.0 / math.pi)
        if flex_deg > max_knee_flex_deg:
            penalties[knee_j] += np.float32((flex_deg - max_knee_flex_deg) / 15.0)
            penalties[ank_j] += np.float32((flex_deg - max_knee_flex_deg) / 20.0)
            vflags[19 + side_i] = 2
        elif flex_deg > max_knee_hyperext_deg:
            bx = utx - usx
            by = uty - usy
            bz = utz - usz
            bn = math.sqrt(bx * bx + by * by + bz * bz)
            if bn > 1e-4:
                fwd_align = (bx * fx + by * fy + bz * fz) / bn
                if fwd_align < -0.30:
                    sev = (-fwd_align - 0.30) * (flex_deg / 30.0) * 2.2
                    penalties[knee_j] += np.float32(sev)
                    penalties[ank_j] += np.float32(0.6 * sev)
                    vflags[19 + side_i] = 1

    # 5) Anatomical Elbow Hinge Limits
    for side_i in range(2):
        sh_j = 5 if side_i == 0 else 6
        el_j = 7 if side_i == 0 else 8
        wr_j = 9 if side_i == 0 else 10
        if not (valid[sh_j] and valid[el_j] and valid[wr_j]):
            continue
        ux0 = float(pos[el_j, 0] - pos[sh_j, 0])
        uy0 = float(pos[el_j, 1] - pos[sh_j, 1])
        uz0 = float(pos[el_j, 2] - pos[sh_j, 2])
        fx0 = float(pos[wr_j, 0] - pos[el_j, 0])
        fy0 = float(pos[wr_j, 1] - pos[el_j, 1])
        fz0 = float(pos[wr_j, 2] - pos[el_j, 2])
        nu = math.sqrt(ux0 * ux0 + uy0 * uy0 + uz0 * uz0)
        nf = math.sqrt(fx0 * fx0 + fy0 * fy0 + fz0 * fz0)
        if nu < 0.06 or nf < 0.06:
            continue
        cos_el = (ux0 * fx0 + uy0 * fy0 + uz0 * fz0) / (nu * nf)
        if cos_el < -1.0:
            cos_el = -1.0
        elif cos_el > 1.0:
            cos_el = 1.0
        flex_deg = math.acos(cos_el) * (180.0 / math.pi)
        if flex_deg > max_elbow_flex_deg:
            penalties[wr_j] += np.float32((flex_deg - max_elbow_flex_deg) / 15.0)
            vflags[21 + side_i] = 1

    # 6) Floor penetration check
    if has_floor:
        min_y = floor_y - floor_penetration_tol_m
        for idx_k in range(4):
            j = 13 + idx_k
            if valid[j] and float(pos[j, 1]) < min_y:
                penalties[j] += np.float32((min_y - float(pos[j, 1])) * 10.0)
                vflags[23 + idx_k] = 1

    # 7) Confidence-scaled C1 Physiological Velocity / Single-Frame Teleport Check
    if has_prev and dt > 1e-4:
        dt_eff = dt if dt > 0.012 else 0.012
        for j in range(20):
            if not valid[j]:
                continue
            pnorm = math.sqrt(float(prev[j, 0] ** 2 + prev[j, 1] ** 2 + prev[j, 2] ** 2))
            if pnorm < 0.05:
                continue
            dx = float(pos[j, 0] - prev[j, 0])
            dy = float(pos[j, 1] - prev[j, 1])
            dz = float(pos[j, 2] - prev[j, 2])
            spd = math.sqrt(dx * dx + dy * dy + dz * dz) / dt_eff
            base_lim = float(max_spd[j])
            # Smooth C1 confidence scaling: high-conf (>=0.70) gets 100% speed ceiling; low-conf occluded spikes get tighter guard!
            if has_conf:
                c_rel = float(conf[j]) / 0.70
                if c_rel < 0.0:
                    c_rel = 0.0
                elif c_rel > 1.0:
                    c_rel = 1.0
                c_smooth = c_rel * c_rel * (3.0 - 2.0 * c_rel)
                lim = base_lim * (0.50 + 0.50 * c_smooth)
            else:
                lim = base_lim
            if spd > lim:
                denom = lim * 0.4
                if denom < 1.0:
                    denom = 1.0
                pen = (spd - lim) / denom
                if pen > 4.0:
                    pen = 4.0
                penalties[j] += np.float32(pen)
                if spd > lim * 1.45:
                    vflags[27] += 1

    # Compute overall plausibility score on structural body joints (exclude tiny face landmarks 1..4)
    total_pen = 0.0
    all_body_ok = True
    for j in range(20):
        if j >= 1 and j <= 4:
            continue
        p = float(penalties[j])
        total_pen += p
        if p >= 1.25:
            all_body_ok = False
    score = math.exp(-0.22 * total_pen)
    is_plausible = all_body_ok and (score >= 0.45)
    return penalties, vflags, score, is_plausible


@_maybe_njit
def _repair_pose_core_njit(
    out: np.ndarray,
    conf_20: np.ndarray,
    valid_20: np.ndarray,
    joint_ok: np.ndarray,
    learned_bones: np.ndarray,
    prev: np.ndarray,
    has_prev: bool,
    dt: float,
    has_floor: bool,
    floor_y: float,
    max_knee_hyperext_deg: float,
    min_shoulder_width_m: float,
    min_hip_width_m: float,
    bones_pa: np.ndarray,
    bones_ch: np.ndarray,
    max_spd: np.ndarray,
) -> tuple[bool, bool]:
    """Compiled C1 velocity clamp + bone-length projection + collapse prevention + floor clamp.
    Returns `(need_l_knee_ik, need_r_knee_ik)` so rare backward-knee IK runs only when actually triggered!
    """
    # 1) Smooth C1 physiological velocity clamp BEFORE bone projection
    if has_prev and dt > 1e-4:
        dt_eff = dt if dt > 0.012 else 0.012
        if dt_eff > 0.08:
            dt_eff = 0.08
        for j in range(20):
            if not valid_20[j]:
                continue
            pnorm = math.sqrt(float(prev[j, 0] ** 2 + prev[j, 1] ** 2 + prev[j, 2] ** 2))
            if pnorm < 0.05:
                continue
            dx = float(out[j, 0] - prev[j, 0])
            dy = float(out[j, 1] - prev[j, 1])
            dz = float(out[j, 2] - prev[j, 2])
            step = math.sqrt(dx * dx + dy * dy + dz * dz)
            c_rel = float(conf_20[j]) / 0.70
            if c_rel < 0.0:
                c_rel = 0.0
            elif c_rel > 1.0:
                c_rel = 1.0
            c_smooth = c_rel * c_rel * (3.0 - 2.0 * c_rel)
            max_step = float(max_spd[j]) * (0.50 + 0.50 * c_smooth) * dt_eff
            if step > max_step:
                cap = max_step * (1.0 if not joint_ok[j] else 1.25)
                if step > cap and step > 1e-6:
                    sc = cap / step
                    out[j, 0] = np.float32(float(prev[j, 0]) + dx * sc)
                    out[j, 1] = np.float32(float(prev[j, 1]) + dy * sc)
                    out[j, 2] = np.float32(float(prev[j, 2]) + dz * sc)

    # 2) Detect backward-bending knees (exact 2-bone IK applied in caller if triggered)
    _, _, _, _, _, _, fx, fy, fz = _est_body_frame_njit(out, valid_20)
    need_ik = np.zeros(2, dtype=np.bool_)
    for side_i in range(2):
        hip_j = 11 if side_i == 0 else 12
        knee_j = 13 if side_i == 0 else 14
        ank_j = 15 if side_i == 0 else 16
        if valid_20[hip_j] and valid_20[knee_j] and valid_20[ank_j]:
            tx = float(out[knee_j, 0] - out[hip_j, 0])
            ty = float(out[knee_j, 1] - out[hip_j, 1])
            tz = float(out[knee_j, 2] - out[hip_j, 2])
            sx = float(out[ank_j, 0] - out[knee_j, 0])
            sy = float(out[ank_j, 1] - out[knee_j, 1])
            sz = float(out[ank_j, 2] - out[knee_j, 2])
            nt = math.sqrt(tx * tx + ty * ty + tz * tz)
            ns = math.sqrt(sx * sx + sy * sy + sz * sz)
            if nt >= 0.06 and ns >= 0.06:
                utx, uty, utz = tx / nt, ty / nt, tz / nt
                usx, usy, usz = sx / ns, sy / ns, sz / ns
                cos_f = utx * usx + uty * usy + utz * usz
                if cos_f < -1.0:
                    cos_f = -1.0
                elif cos_f > 1.0:
                    cos_f = 1.0
                flex_deg = math.acos(cos_f) * (180.0 / math.pi)
                bx, by, bz = utx - usx, uty - usy, utz - usz
                bn = math.sqrt(bx * bx + by * by + bz * bz)
                if flex_deg > max_knee_hyperext_deg and bn > 1e-4 and ((bx * fx + by * fy + bz * fz) / bn) < -0.25:
                    need_ik[side_i] = True

    return bool(need_ik[0]), bool(need_ik[1])


@_maybe_njit
def _project_bones_and_floor_njit(
    out: np.ndarray,
    conf_20: np.ndarray,
    valid_20: np.ndarray,
    joint_ok: np.ndarray,
    learned_bones: np.ndarray,
    has_floor: bool,
    floor_y: float,
    min_shoulder_width_m: float,
    min_hip_width_m: float,
    bones_pa: np.ndarray,
    bones_ch: np.ndarray,
) -> None:
    """Hierarchical C1 bone-length projection + shoulder/hip collapse prevention + floor clamp."""
    n_bones = bones_pa.shape[0]
    for bi in range(n_bones):
        pa = bones_pa[bi]
        ch = bones_ch[bi]
        if float(conf_20[pa]) < 0.20:
            continue
        target = float(learned_bones[bi])
        dx = float(out[ch, 0] - out[pa, 0])
        dy = float(out[ch, 1] - out[pa, 1])
        dz = float(out[ch, 2] - out[pa, 2])
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d < 1e-5:
            continue
        denom = target if target > 0.06 else 0.06
        rel_err = abs(d - target) / denom
        if float(conf_20[ch]) < 0.45 or not joint_ok[ch]:
            blend = 0.90
        elif rel_err > 0.06:
            t = (rel_err - 0.06) / 0.19
            if t > 1.0:
                t = 1.0
            blend = 0.82 * (t * t * (3.0 - 2.0 * t))
        else:
            blend = 0.0
        if blend > 0.0:
            sc = target / d
            px = float(out[pa, 0]) + dx * sc
            py = float(out[pa, 1]) + dy * sc
            pz = float(out[pa, 2]) + dz * sc
            omb = 1.0 - blend
            out[ch, 0] = np.float32(omb * float(out[ch, 0]) + blend * px)
            out[ch, 1] = np.float32(omb * float(out[ch, 1]) + blend * py)
            out[ch, 2] = np.float32(omb * float(out[ch, 2]) + blend * pz)

    # Bilateral shoulder & hip collapse guard
    for pair_i in range(2):
        lj = 5 if pair_i == 0 else 11
        rj = 6 if pair_i == 0 else 12
        min_w = min_shoulder_width_m if pair_i == 0 else min_hip_width_m
        if valid_20[lj] and valid_20[rj]:
            dx = float(out[lj, 0] - out[rj, 0])
            dy = float(out[lj, 1] - out[rj, 1])
            dz = float(out[lj, 2] - out[rj, 2])
            w_cur = math.sqrt(dx * dx + dy * dy + dz * dz)
            if 1e-4 < w_cur < min_w:
                mx = 0.5 * (float(out[lj, 0]) + float(out[rj, 0]))
                my = 0.5 * (float(out[lj, 1]) + float(out[rj, 1]))
                mz = 0.5 * (float(out[lj, 2]) + float(out[rj, 2]))
                half = 0.5 * min_w / w_cur
                out[lj, 0] = np.float32(mx + dx * half)
                out[lj, 1] = np.float32(my + dy * half)
                out[lj, 2] = np.float32(mz + dz * half)
                out[rj, 0] = np.float32(mx - dx * half)
                out[rj, 1] = np.float32(my - dy * half)
                out[rj, 2] = np.float32(mz - dz * half)

    # Smooth floor plane non-penetration clamp
    if has_floor:
        min_ank_y = floor_y + 0.02
        for aj in (15, 16):
            if float(out[aj, 1]) < min_ank_y:
                out[aj, 1] = np.float32(0.25 * float(out[aj, 1]) + 0.75 * min_ank_y)

    # Keep derived torso spine/neck/pelvis strictly consistent
    if valid_20[5] and valid_20[6]:
        out[17, 0] = np.float32(0.5 * (float(out[5, 0]) + float(out[6, 0])))
        out[17, 1] = np.float32(0.5 * (float(out[5, 1]) + float(out[6, 1])))
        out[17, 2] = np.float32(0.5 * (float(out[5, 2]) + float(out[6, 2])))
    if valid_20[11] and valid_20[12]:
        out[18, 0] = np.float32(0.5 * (float(out[11, 0]) + float(out[12, 0])))
        out[18, 1] = np.float32(0.5 * (float(out[11, 1]) + float(out[12, 1])))
        out[18, 2] = np.float32(0.5 * (float(out[11, 2]) + float(out[12, 2])))
    if valid_20[17] and valid_20[18]:
        out[19, 0] = np.float32(0.5 * (float(out[17, 0]) + float(out[18, 0])))
        out[19, 1] = np.float32(0.5 * (float(out[17, 1]) + float(out[18, 1])))
        out[19, 2] = np.float32(0.5 * (float(out[17, 2]) + float(out[18, 2])))


def estimate_body_forward(joints_20: np.ndarray, valid_20: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute right-handed torso frame `(right_u, up_u, fwd_u)` in Kononect World (X right, Y up, Z forward)."""
    pos = np.ascontiguousarray(joints_20, dtype=np.float64)
    v = np.ones(NUM_JOINTS, dtype=np.bool_) if valid_20 is None else np.ascontiguousarray(valid_20, dtype=np.bool_)
    rx, ry, rz, ux, uy, uz, fx, fy, fz = _est_body_frame_njit(pos, v)
    return (
        np.array([rx, ry, rz], dtype=np.float64),
        np.array([ux, uy, uz], dtype=np.float64),
        np.array([fx, fy, fz], dtype=np.float64),
    )


@dataclass
class PoseSanityReport:
    """Biomechanical feasibility diagnostic for one 20-joint 3D human skeleton."""

    is_plausible: bool
    plausibility_score: float             # [0..1], 1.0 = fully anatomical human pose
    joint_ok: np.ndarray                  # (20,) bool: True if joint passes all anatomical checks
    joint_penalties: np.ndarray           # (20,) float32: continuous biomechanical penalty (>=0)
    violations: list[str] = field(default_factory=list)


_DUMMY_PREV = np.zeros((20, 3), dtype=np.float64)
_DUMMY_CONF = np.ones(20, dtype=np.float32)


class BiomechanicalSanityChecker:
    """Ultra-fast (<0.03 ms @njit) human biomechanical plausibility verifier & anatomical pose repairer."""

    def __init__(
        self,
        bone_rel_tol: float = 0.24,
        max_knee_hyperext_deg: float = 14.0,
        max_knee_flex_deg: float = 160.0,
        max_elbow_flex_deg: float = 165.0,
        max_torso_twist_deg: float = 115.0,
        max_head_fold_deg: float = 105.0,
        min_shoulder_width_m: float = 0.17,
        min_hip_width_m: float = 0.10,
        floor_penetration_tol_m: float = 0.06,
    ) -> None:
        self.bone_rel_tol = float(bone_rel_tol)
        self.max_knee_hyperext_deg = float(max_knee_hyperext_deg)
        self.max_knee_flex_deg = float(max_knee_flex_deg)
        self.max_elbow_flex_deg = float(max_elbow_flex_deg)
        self.max_torso_twist_deg = float(max_torso_twist_deg)
        self.max_head_fold_deg = float(max_head_fold_deg)
        self.min_shoulder_width_m = float(min_shoulder_width_m)
        self.min_hip_width_m = float(min_hip_width_m)
        self.floor_penetration_tol_m = float(floor_penetration_tol_m)

    def check_pose(
        self,
        joints_20: np.ndarray,
        conf_20: np.ndarray | None = None,
        valid_20: np.ndarray | None = None,
        prev_joints_20: np.ndarray | None = None,
        dt: float = 0.033,
        learned_bones: np.ndarray | None = None,
        floor_y: float | None = None,
        build_messages: bool = True,
    ) -> PoseSanityReport:
        """Evaluate whether `joints_20` represents an anatomically achievable human pose."""
        pos = np.ascontiguousarray(joints_20, dtype=np.float64)
        valid = np.ones(NUM_JOINTS, dtype=np.bool_) if valid_20 is None else np.ascontiguousarray(valid_20, dtype=np.bool_)
        has_conf = conf_20 is not None
        conf_arr = np.ascontiguousarray(conf_20, dtype=np.float32) if has_conf else _DUMMY_CONF
        if has_conf:
            valid = valid & (conf_arr > 0.08)

        has_prev = prev_joints_20 is not None
        prev_arr = np.ascontiguousarray(prev_joints_20, dtype=np.float64) if has_prev else _DUMMY_PREV
        ref_bones = (
            np.ascontiguousarray(learned_bones, dtype=np.float64)
            if learned_bones is not None
            else _BONES_DEF
        )
        has_floor = floor_y is not None
        fy_val = float(floor_y) if has_floor else 0.0

        penalties, vflags, score, is_plausible = _check_pose_core_njit(
            pos,
            conf_arr,
            has_conf,
            valid,
            prev_arr,
            has_prev,
            float(dt),
            ref_bones,
            has_floor,
            fy_val,
            self.bone_rel_tol,
            self.max_knee_hyperext_deg,
            self.max_knee_flex_deg,
            self.max_elbow_flex_deg,
            self.max_torso_twist_deg,
            self.max_head_fold_deg,
            self.min_shoulder_width_m,
            self.min_hip_width_m,
            self.floor_penetration_tol_m,
            _BONES_PA,
            _BONES_CH,
            _BONES_LO,
            _BONES_HI,
            _MAX_SPD_ARR,
        )

        violations: list[str] = []
        if build_messages and np.any(vflags != 0):
            for bi in range(_STRUCTURAL_BONE_COUNT):
                if vflags[bi] == 2:
                    violations.append(f"bone_abs[{_BONES_PA[bi]}->{_BONES_CH[bi]}]")
                elif vflags[bi] == 1:
                    violations.append(f"bone_rel[{_BONES_PA[bi]}->{_BONES_CH[bi]}]")
            if vflags[15]:
                violations.append("shoulder_collapse")
            if vflags[16]:
                violations.append("hip_collapse")
            if vflags[17]:
                violations.append(f"impossible_torso_twist: {int(vflags[17])}deg")
            if vflags[18]:
                violations.append(f"head_fold: {int(vflags[18])}deg")
            for si, lbl in ((0, "L"), (1, "R")):
                if vflags[19 + si] == 2:
                    violations.append(f"knee_overflex_{lbl}")
                elif vflags[19 + si] == 1:
                    violations.append(f"knee_backward_{lbl}")
                if vflags[21 + si]:
                    violations.append(f"elbow_overflex_{lbl}")
            for k in range(4):
                if vflags[23 + k]:
                    violations.append(f"floor_penetration[j{13 + k}]")
            if vflags[27]:
                violations.append(f"teleport({int(vflags[27])})")

        return PoseSanityReport(
            is_plausible=bool(is_plausible),
            plausibility_score=float(score),
            joint_ok=(penalties < 1.25),
            joint_penalties=penalties,
            violations=violations,
        )

    def repair_pose(
        self,
        joints_20: np.ndarray,
        conf_20: np.ndarray,
        valid_20: np.ndarray,
        learned_bones: np.ndarray,
        prev_joints_20: np.ndarray | None = None,
        dt: float = 0.033,
        floor_y: float | None = None,
        report: PoseSanityReport | None = None,
    ) -> tuple[np.ndarray, PoseSanityReport]:
        """Verify biomechanical plausibility and smoothly project impossible joints back to achievable human anatomy."""
        out = np.ascontiguousarray(joints_20, dtype=np.float32).copy()
        conf_arr = np.ascontiguousarray(conf_20, dtype=np.float32)
        valid_arr = np.ascontiguousarray(valid_20, dtype=np.bool_)
        bones_arr = np.ascontiguousarray(learned_bones, dtype=np.float64)

        if report is None:
            report = self.check_pose(
                out,
                conf_20=conf_arr,
                valid_20=valid_arr,
                prev_joints_20=prev_joints_20,
                dt=dt,
                learned_bones=bones_arr,
                floor_y=floor_y,
                build_messages=False,
            )

        has_prev = prev_joints_20 is not None
        prev_arr = np.ascontiguousarray(prev_joints_20, dtype=np.float32) if has_prev else _DUMMY_PREV.astype(np.float32)
        has_floor = floor_y is not None
        fy_val = float(floor_y) if has_floor else 0.0

        need_l_ik, need_r_ik = _repair_pose_core_njit(
            out,
            conf_arr,
            valid_arr,
            report.joint_ok,
            bones_arr,
            prev_arr,
            has_prev,
            float(dt),
            has_floor,
            fy_val,
            self.max_knee_hyperext_deg,
            self.min_shoulder_width_m,
            self.min_hip_width_m,
            _BONES_PA,
            _BONES_CH,
            _MAX_SPD_ARR,
        )

        # Rare backward-knee 2-bone analytical forward-hinge IK (only runs when triggered!)
        if need_l_ik or need_r_ik:
            _, _, fwd_u = estimate_body_forward(out, valid_arr)
            if need_l_ik:
                ik_k = _solve_2bone_knee_ik(out[11], out[15], float(bones_arr[11]), float(bones_arr[13]), fwd_u)
                out[13] = 0.20 * out[13] + 0.80 * ik_k
            if need_r_ik:
                ik_k = _solve_2bone_knee_ik(out[12], out[16], float(bones_arr[12]), float(bones_arr[14]), fwd_u)
                out[14] = 0.20 * out[14] + 0.80 * ik_k

        _project_bones_and_floor_njit(
            out,
            conf_arr,
            valid_arr,
            report.joint_ok,
            bones_arr,
            has_floor,
            fy_val,
            self.min_shoulder_width_m,
            self.min_hip_width_m,
            _BONES_PA,
            _BONES_CH,
        )
        return out, report
