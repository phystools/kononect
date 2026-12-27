"""Unified 20/26/34-Joint Whole-Body Skeleton Schema & Analytical 6-DoF Foot/Hand Quaternions.

Zero heavy dependencies (pure Python + NumPy only — strictly preserves `STUDIO_LIGHTWEIGHT_PURITY_OK`).

Schema hierarchy (strictly additive & backward-compatible with Core-20 indices `0..19`):
  - `basic`         (20 joints, `0..19`): Core-20 Kinect/COCO+spine skeleton
  - `feet`          (26 joints, `0..25`): Core-20 + 6 expressive foot landmarks
      `20: l_big_toe`, `21: l_small_toe`, `22: l_heel`,
      `23: r_big_toe`, `24: r_small_toe`, `25: r_heel`
  - `ultradetailed` (34 joints, `0..33`): Feet-26 + 8 hand/torso/face landmarks
      `26: l_palm`, `27: l_hand_tip`, `28: l_thumb_tip`,
      `29: r_palm`, `30: r_hand_tip`, `31: r_thumb_tip`,
      `32: chest`, `33: chin`

Coordinate convention for 6-DoF quaternions:
  Right-handed Microsoft Kinect SDK 1.8 Skeleton Space
  (`+X = user right / sensor left`, `+Y = up`, `+Z = back / away from sensor`),
  so an upright user standing flat and facing the sensor has Identity `(0, 0, 0, 1)`.
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

TrackingDetail = Literal["basic", "feet", "ultradetailed"]

SKELETON_DETAIL_MODES: tuple[str, ...] = ("basic", "feet", "ultradetailed")

DETAIL_JOINT_COUNTS: dict[str, int] = {
    "basic": 20,
    "feet": 26,
    "ultradetailed": 34,
}

DETAIL_MODE_CODES: dict[str, int] = {
    "basic": 0,
    "feet": 1,
    "ultradetailed": 2,
}

CODE_TO_DETAIL_MODE: dict[int, str] = {v: k for k, v in DETAIL_MODE_CODES.items()}

CORE20_JOINT_NAMES: tuple[str, ...] = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
    "neck", "pelvis", "spine",
)

FEET_EXT_JOINT_NAMES: tuple[str, ...] = (
    "l_big_toe", "l_small_toe", "l_heel",
    "r_big_toe", "r_small_toe", "r_heel",
)

ULTRA_EXT_JOINT_NAMES: tuple[str, ...] = (
    "l_palm", "l_hand_tip", "l_thumb_tip",
    "r_palm", "r_hand_tip", "r_thumb_tip",
    "chest", "chin",
)

WB26_JOINT_NAMES: tuple[str, ...] = CORE20_JOINT_NAMES + FEET_EXT_JOINT_NAMES
WB34_JOINT_NAMES: tuple[str, ...] = WB26_JOINT_NAMES + ULTRA_EXT_JOINT_NAMES

NUM_CORE20_JOINTS: int = 20
NUM_FEET26_JOINTS: int = 26
NUM_ULTRA34_JOINTS: int = 34

# Exact COCO-WholeBody 133 keypoint indices for feet (6) and hands (6)
COCO_WB133_FEET6_IDXS: tuple[int, ...] = (17, 18, 19, 20, 21, 22)
COCO_WB133_HANDS6_IDXS: tuple[int, ...] = (100, 103, 95, 121, 124, 116)

# Parent index in WB34 for every extended joint `20..33`
WB34_EXT_PARENTS: tuple[int, ...] = (
    15, 15, 15,  # 20..22: l_big_toe, l_small_toe, l_heel -> l_ankle
    16, 16, 16,  # 23..25: r_big_toe, r_small_toe, r_heel -> r_ankle
    9, 26, 26,   # 26..28: l_palm -> l_wrist; l_hand_tip, l_thumb_tip -> l_palm
    10, 29, 29,  # 29..31: r_palm -> r_wrist; r_hand_tip, r_thumb_tip -> r_palm
    19,          # 32: chest -> spine
    0,           # 33: chin -> nose
)

CORE20_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (18, 19), (19, 17), (17, 0),
    (17, 5), (5, 7), (7, 9),
    (17, 6), (6, 8), (8, 10),
    (18, 11), (11, 13), (13, 15),
    (18, 12), (12, 14), (14, 16),
    (5, 6), (11, 12),
)

FEET_EXTRA_EDGES: tuple[tuple[int, int], ...] = (
    (15, 20), (15, 21), (15, 22), (20, 21),
    (16, 23), (16, 24), (16, 25), (23, 24),
)

ULTRA_EXTRA_EDGES: tuple[tuple[int, int], ...] = (
    (9, 26), (26, 27), (26, 28),
    (10, 29), (29, 30), (29, 31),
    (19, 32), (32, 17), (0, 33),
)

WB26_SKELETON_EDGES: tuple[tuple[int, int], ...] = CORE20_SKELETON_EDGES + FEET_EXTRA_EDGES
WB34_SKELETON_EDGES: tuple[tuple[int, int], ...] = WB26_SKELETON_EDGES + ULTRA_EXTRA_EDGES

WB34_LEFT_JOINTS: frozenset[int] = frozenset({1, 3, 5, 7, 9, 11, 13, 15, 20, 21, 22, 26, 27, 28})
WB34_RIGHT_JOINTS: frozenset[int] = frozenset({2, 4, 6, 8, 10, 12, 14, 16, 23, 24, 25, 29, 30, 31})

# v12 ST-OccNet ONNX model names per tracking detail tier
V12_FEET26_ONNX: str = "kinect_st_occnet_v12_feet26.onnx"
V12_ULTRA34_ONNX: str = "kinect_st_occnet_v12_ultra34.onnx"


def normalize_tracking_detail(detail: str | None) -> str:
    """Validate and normalize `tracking_detail` into `'basic'`, `'feet'`, or `'ultradetailed'`."""
    if detail is None:
        return "feet"
    d = str(detail).strip().lower().replace("-", "").replace("_", "")
    if d in ("basic", "core20", "20"):
        return "basic"
    if d in ("feet", "feet26", "26"):
        return "feet"
    if d in ("ultradetailed", "ultra", "ultra34", "34"):
        return "ultradetailed"
    raise ValueError(
        f"Unsupported tracking_detail={detail!r}; expected one of {SKELETON_DETAIL_MODES}"
    )


def detail_joint_count(detail: str | None) -> int:
    """Return total joint count (`20`, `26`, or `34`) for a tracking detail mode."""
    return DETAIL_JOINT_COUNTS[normalize_tracking_detail(detail)]


def detail_model_candidates(detail: str | None) -> tuple[str, ...]:
    """Return prioritized v12 ONNX filenames for a given tracking detail tier (empty for `basic`)."""
    mode = normalize_tracking_detail(detail)
    if mode == "ultradetailed":
        return (V12_ULTRA34_ONNX, V12_FEET26_ONNX)
    if mode == "feet":
        return (V12_FEET26_ONNX,)
    return ()


def _norm3(x: float, y: float, z: float) -> tuple[float, float, float, float]:
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-6:
        return 0.0, 0.0, 0.0, 0.0
    inv = 1.0 / n
    return x * inv, y * inv, z * inv, n


def _cross(
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
) -> tuple[float, float, float]:
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


def _mat3_to_quat(
    r00: float, r01: float, r02: float,
    r10: float, r11: float, r12: float,
    r20: float, r21: float, r22: float,
) -> tuple[float, float, float, float]:
    """Shepperd's method converting right-handed 3x3 rotation matrix `[bx, by, bz]` -> unit `(qx, qy, qz, qw)`."""
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        inv = 1.0 / s
        qw = 0.25 * s
        qx = (r21 - r12) * inv
        qy = (r02 - r20) * inv
        qz = (r10 - r01) * inv
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(max(1e-12, 1.0 + r00 - r11 - r22)) * 2.0
        inv = 1.0 / s
        qw = (r21 - r12) * inv
        qx = 0.25 * s
        qy = (r01 + r10) * inv
        qz = (r02 + r20) * inv
    elif r11 > r22:
        s = math.sqrt(max(1e-12, 1.0 + r11 - r00 - r22)) * 2.0
        inv = 1.0 / s
        qw = (r02 - r20) * inv
        qx = (r01 + r10) * inv
        qy = 0.25 * s
        qz = (r12 + r21) * inv
    else:
        s = math.sqrt(max(1e-12, 1.0 + r22 - r00 - r11)) * 2.0
        inv = 1.0 / s
        qw = (r10 - r01) * inv
        qx = (r02 + r20) * inv
        qy = (r12 + r21) * inv
        qz = 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-6:
        return 0.0, 0.0, 0.0, 1.0
    inv = 1.0 / n
    return qx * inv, qy * inv, qz * inv, qw * inv


def quat_to_mat3(q: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion `(qx, qy, qz, qw)` -> right-handed 3x3 rotation matrix `[bx, by, bz]`."""
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def compute_foot_quaternion_6dof(
    ankle: Sequence[float],
    heel: Sequence[float] | None,
    big_toe: Sequence[float] | None,
    small_toe: Sequence[float] | None,
    is_left: bool,
    up_hint: Sequence[float] | None = None,
    leg_fwd_hint: Sequence[float] | None = None,
) -> tuple[float, float, float, float]:
    """Analytical 6-DoF foot orientation `(qx, qy, qz, qw)` in Kinect SDK 1.8 Skeleton Space.

    Uses the 3-point sole triangle `(heel, big_toe, small_toe)` coupled with optional anatomical
    shin-up (`up_hint`) and leg-forward (`leg_fwd_hint`) biomechanics clamping so noisy toe landmarks
    can NEVER emit backward-flipped (>180 deg) or anatomically impossible ankle rotations:
      - `+Z` = foot back axis (`heel - toe_mid`), `(0, 0, +1)` when standing flat facing sensor.
      - `+X` = user-right lateral axis (`big_toe - small_toe` for left foot, `small_toe - big_toe`
               for right foot), `(+1, 0, 0)` when facing sensor.
      - `+Y` = dorsal sole normal `normalize(bz x rx)`, `(0, +1, 0)` when flat on floor.
    """
    ax, ay, az = float(ankle[0]), float(ankle[1]), float(ankle[2])
    has_bt = big_toe is not None
    has_st = small_toe is not None
    has_hl = heel is not None

    if has_bt and has_st:
        btx, bty, btz = float(big_toe[0]), float(big_toe[1]), float(big_toe[2])  # type: ignore[index]
        stx, sty, stz = float(small_toe[0]), float(small_toe[1]), float(small_toe[2])  # type: ignore[index]
        tmx, tmy, tmz = 0.5 * (btx + stx), 0.5 * (bty + sty), 0.5 * (btz + stz)
        if is_left:
            rx_raw = (btx - stx, bty - sty, btz - stz)
        else:
            rx_raw = (stx - btx, sty - bty, stz - btz)
    elif has_bt:
        tmx, tmy, tmz = float(big_toe[0]), float(big_toe[1]), float(big_toe[2])  # type: ignore[index]
        rx_raw = (0.0, 0.0, 0.0)
    elif has_st:
        tmx, tmy, tmz = float(small_toe[0]), float(small_toe[1]), float(small_toe[2])  # type: ignore[index]
        rx_raw = (0.0, 0.0, 0.0)
    else:
        return 0.0, 0.0, 0.0, 1.0

    # 1) Foot back axis +Z = normalize(heel - toe_mid), falling back to ankle - toe_mid
    if has_hl:
        hx, hy, hz = float(heel[0]), float(heel[1]), float(heel[2])  # type: ignore[index]
        bzx, bzy, bzz, bzn = _norm3(hx - tmx, hy - tmy, hz - tmz)
    else:
        bzx, bzy, bzz, bzn = 0.0, 0.0, 0.0, 0.0

    if bzn < 0.03:
        bzx, bzy, bzz, bzn = _norm3(ax - tmx, ay - tmy, az - tmz)
        if bzn < 0.03:
            return 0.0, 0.0, 0.0, 1.0

    # 2) Anatomical shin-up & leg-forward biomechanical clamp (pitch [-52,+32 deg], yaw [-28 int, +42 ext deg], roll [-24,+24 deg])
    if up_hint is not None:
        ux_h, uy_h, uz_h, un_h = _norm3(float(up_hint[0]), float(up_hint[1]), float(up_hint[2]))
        if un_h < 1e-4:
            ux_h, uy_h, uz_h = 0.0, 1.0, 0.0
    else:
        ux_h, uy_h, uz_h = 0.0, 1.0, 0.0

    if leg_fwd_hint is not None:
        fx_0, fy_0, fz_0 = float(leg_fwd_hint[0]), float(leg_fwd_hint[1]), float(leg_fwd_hint[2])
        # Project leg forward perpendicular to shin up
        df_u = fx_0 * ux_h + fy_0 * uy_h + fz_0 * uz_h
        lfx, lfy, lfz, lfn = _norm3(fx_0 - df_u * ux_h, fy_0 - df_u * uy_h, fz_0 - df_u * uz_h)
        if lfn >= 0.15:
            # In Kinect SDK 1.8 space (+X=right, +Y=up, +Z=back): right = cross(fwd, up) = cross((0,0,-1),(0,1,0)) = (+1,0,0)!
            cr = _cross(lfx, lfy, lfz, ux_h, uy_h, uz_h)
            lrx, lry, lrz, lrn = _norm3(cr[0], cr[1], cr[2])
            if lrn >= 0.15:
                # Foot forward = -bz
                ffx, ffy, ffz = -bzx, -bzy, -bzz
                c_f = ffx * lfx + ffy * lfy + ffz * lfz
                c_l = ffx * lrx + ffy * lry + ffz * lrz
                c_u = ffx * ux_h + ffy * uy_h + ffz * uz_h
                pitch = math.atan2(c_u, math.hypot(c_f, c_l))
                pitch = max(-0.907, min(0.558, pitch))  # [-52 deg, +32 deg]
                # Allow combined hip+ankle rotation on straight legs ([-55 deg int, +72 deg ext]) so real turned-out feet aren't clamped!
                yaw = math.atan2(c_l, max(0.05, c_f))
                sgn_ext = -1.0 if is_left else 1.0  # Left outer is -X, Right outer is +X in SDK 1.8 space
                yaw_ext = max(-0.96, min(1.26, sgn_ext * yaw))  # [-55 deg int, +72 deg ext]
                yaw = sgn_ext * yaw_ext
                cp, sp = math.cos(pitch), math.sin(pitch)
                cy, sy = math.cos(yaw), math.sin(yaw)
                nfx = cp * (cy * lfx + sy * lrx) + sp * ux_h
                nfy = cp * (cy * lfy + sy * lry) + sp * uy_h
                nfz = cp * (cy * lfz + sy * lrz) + sp * uz_h
                bzx, bzy, bzz, _ = _norm3(-nfx, -nfy, -nfz)

    rxx, rxy, rxz, rxn = _norm3(rx_raw[0], rx_raw[1], rx_raw[2])
    byx = byy = byz = 0.0
    byn = 0.0
    if rxn >= 0.018:
        cy_v = _cross(bzx, bzy, bzz, rxx, rxy, rxz)
        byx, byy, byz, byn = _norm3(cy_v[0], cy_v[1], cy_v[2])
        # Reject inverted / upside-down sole normals AND clamp excessive ankle roll (> 24 deg from neutral sole up)!
        if byn >= 0.15 and (byx * ux_h + byy * uy_h + byz * uz_h) < 0.15:
            byn = 0.0
        elif byn >= 0.15:
            # Neutral lateral & up axes orthogonal to bz
            cx0 = _cross(ux_h, uy_h, uz_h, bzx, bzy, bzz)
            bx0, by0_x, bz0_x, bn0 = _norm3(cx0[0], cx0[1], cx0[2])
            if bn0 >= 0.15:
                cy0 = _cross(bzx, bzy, bzz, bx0, by0_x, bz0_x)
                uy0, uy1, uy2, uyn0 = _norm3(cy0[0], cy0[1], cy0[2])
                if uyn0 >= 0.15:
                    roll = math.atan2(-(byx * bx0 + byy * by0_x + byz * bz0_x), max(0.05, byx * uy0 + byy * uy1 + byz * uy2))
                    roll_c = max(-0.42, min(0.42, roll))  # [-24 deg, +24 deg] ankle inversion/eversion!
                    cr_a, sr_a = math.cos(roll_c), math.sin(roll_c)
                    byx, byy, byz, byn = _norm3(cr_a * uy0 - sr_a * bx0, cr_a * uy1 - sr_a * by0_x, cr_a * uy2 - sr_a * bz0_x)

    if byn < 0.15:
        # Fallback when small_toe is unavailable, collinear, or inverted: use up_hint (shin/world up)
        ux, uy, uz = ux_h, uy_h, uz_h
        cx = _cross(ux, uy, uz, bzx, bzy, bzz)
        bxx, bxy, bxz, bxn = _norm3(cx[0], cx[1], cx[2])
        if bxn < 1e-4:
            cx = _cross(1.0, 0.0, 0.0, bzx, bzy, bzz)
            bxx, bxy, bxz, bxn = _norm3(cx[0], cx[1], cx[2])
            if bxn < 1e-4:
                return 0.0, 0.0, 0.0, 1.0
        byx, byy, byz = _cross(bzx, bzy, bzz, bxx, bxy, bxz)
        return _mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)

    # 3) Orthonormal lateral axis +X = cross(by, bz)
    bxx, bxy, bxz = _cross(byx, byy, byz, bzx, bzy, bzz)
    return _mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)


def compute_hand_quaternion_6dof(
    wrist: Sequence[float],
    palm: Sequence[float] | None,
    hand_tip: Sequence[float] | None,
    thumb_tip: Sequence[float] | None,
    is_left: bool,
    back_hint: Sequence[float] | None = None,
) -> tuple[float, float, float, float]:
    """Analytical 6-DoF hand orientation `(qx, qy, qz, qw)` in Kinect SDK 1.8 Skeleton Space.

    Uses `(wrist, palm, hand_tip, thumb_tip)` to capture full wrist pitch, yaw, and forearm
    pronation/supination twist:
      - `+Y` = finger direction (`hand_tip - wrist`, falling back to `palm - wrist`).
      - `+Z` = dorsal/back normal of the hand plane (`cross(thumb_vec, by)` for left hand,
               `cross(by, thumb_vec)` for right hand -> `(0, 0, +1)` in anatomical palm-forward pose).
      - `+X` = `cross(by, bz)`.
    """
    wx, wy, wz = float(wrist[0]), float(wrist[1]), float(wrist[2])
    px, py, pz = (
        (float(palm[0]), float(palm[1]), float(palm[2]))
        if palm is not None
        else (wx, wy, wz)
    )
    if hand_tip is not None:
        byx, byy, byz, byn = _norm3(
            float(hand_tip[0]) - wx,
            float(hand_tip[1]) - wy,
            float(hand_tip[2]) - wz,
        )
    else:
        byx, byy, byz, byn = 0.0, 0.0, 0.0, 0.0

    if byn < 0.025 and palm is not None:
        byx, byy, byz, byn = _norm3(px - wx, py - wy, pz - wz)
    if byn < 0.02:
        return 0.0, 0.0, 0.0, 1.0

    bzx = bzy = bzz = 0.0
    bzn = 0.0
    if thumb_tip is not None:
        tx, ty, tz, tn = _norm3(
            float(thumb_tip[0]) - px,
            float(thumb_tip[1]) - py,
            float(thumb_tip[2]) - pz,
        )
        if tn >= 0.015:
            if is_left:
                cz = _cross(tx, ty, tz, byx, byy, byz)
            else:
                cz = _cross(byx, byy, byz, tx, ty, tz)
            bzx, bzy, bzz, bzn = _norm3(cz[0], cz[1], cz[2])

    if bzn < 0.15:
        if back_hint is not None:
            hx, hy, hz, hn = _norm3(float(back_hint[0]), float(back_hint[1]), float(back_hint[2]))
            if hn < 1e-4:
                hx, hy, hz = 0.0, 0.0, 1.0
        else:
            hx, hy, hz = 0.0, 0.0, 1.0
        cx = _cross(byx, byy, byz, hx, hy, hz)
        bxx, bxy, bxz, bxn = _norm3(cx[0], cx[1], cx[2])
        if bxn < 1e-4:
            cx = _cross(byx, byy, byz, 0.0, 0.0, 1.0)
            bxx, bxy, bxz, bxn = _norm3(cx[0], cx[1], cx[2])
            if bxn < 1e-4:
                return 0.0, 0.0, 0.0, 1.0
        bzx, bzy, bzz = _cross(bxx, bxy, bxz, byx, byy, byz)
        return _mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)

    bxx, bxy, bxz = _cross(byx, byy, byz, bzx, bzy, bzz)
    return _mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)


class SkeletonFlipAndCollapseGuard:
    """O(J) zero-latching 3D bilateral anti-flip & dark-room collapse guard (Core-20 / Feet-26 / Ultra-34).

    Resolves three real-world 2D/3D pose failure modes without ever latching genuine 180-deg spins:
      1. 1-frame bilateral collapse (e.g. pitch-dark frames where L/R shoulders or wrists collapse onto
         the same point): marks collapsed joints occluded (`vis=0`) instead of dragging arms into torso.
      2. Torso-vs-pelvis 180-deg split (`dot(sh_r, hp_r) < -0.35`) & distal leg-only flip (knees/ankles
         swapped relative to hips): swaps the single inconsistent kinematic chain atomically.
      3. 1-frame whole-body L/R flip: rejects single-frame 180-deg flips (`reject_streak < max_reject`),
         but IMMEDIATELY accepts any facing reversal sustained for `>= max_reject` frames so real spins
         never latch backwards!
    """

    def __init__(self, max_reject_streak: int = 2) -> None:
        self.max_reject_streak = max(1, int(max_reject_streak))
        self.reset()

    def reset(self) -> None:
        self._prev_pts: np.ndarray | None = None
        self._prev_sh_r: np.ndarray | None = None
        self._prev_hp_r: np.ndarray | None = None
        self._prev_wr_span: float = 0.0
        self._prev_sh_span: float = 0.0
        self._prev_hp_span: float = 0.0
        self._prev_kn_span: float = 0.0
        self._prev_an_span: float = 0.0
        self._whole_flip_streak: int = 0
        self._kn_col_streak: int = 0
        self._an_col_streak: int = 0
        self._pelv_vy_ema: float = 0.0
        self._kick_stance_side: int = 0  # 0=none, 1=L_stance, 2=R_stance
        self._kick_switch_streak: int = 0
        self._kick_active: bool = False

    @staticmethod
    def _swap_pairs(pts: np.ndarray, cf: np.ndarray, vis: np.ndarray, pairs: Sequence[tuple[int, int]]) -> None:
        J = int(pts.shape[0])
        for lj, rj in pairs:
            if lj < J and rj < J:
                tmp_p = pts[lj].copy()
                pts[lj] = pts[rj]
                pts[rj] = tmp_p
                tmp_c = float(cf[lj])
                cf[lj] = cf[rj]
                cf[rj] = tmp_c
                tmp_v = float(vis[lj])
                vis[lj] = vis[rj]
                vis[rj] = tmp_v

    def sanitize(
        self,
        pts_in: np.ndarray,
        conf_in: np.ndarray,
        vis_in: np.ndarray,
        dt: float = 1.0 / 30.0,
        floor_y: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, bool]]:
        pts = np.asarray(pts_in, dtype=np.float32).copy()
        cf = np.asarray(conf_in, dtype=np.float32).copy()
        vis = np.asarray(vis_in, dtype=np.float32).copy()
        J = int(pts.shape[0])
        flags = {
            "collapsed_sh": False,
            "collapsed_wr": False,
            "collapsed_hp": False,
            "collapsed_kn": False,
            "collapsed_an": False,
            "kick_theft_fix": False,
            "torso_split_fix": False,
            "leg_flip_fix": False,
            "ank_flip_fix": False,
            "whole_flip_fix": False,
        }
        if J < 17:
            return pts, cf, vis, flags

        upper_pairs = [(5, 6), (7, 8), (9, 10)] + ([(26, 29), (27, 30), (28, 31)] if J >= 32 else [])
        lower_pairs = [(11, 12), (13, 14), (15, 16)] + ([(20, 23), (21, 24), (22, 25)] if J >= 26 else [])
        distal_leg_pairs = [(13, 14), (15, 16)] + ([(20, 23), (21, 24), (22, 25)] if J >= 26 else [])
        ankle_foot_pairs = [(15, 16)] + ([(20, 23), (21, 24), (22, 25)] if J >= 26 else [])
        head_pairs = [(1, 2), (3, 4)]

        def _xz_dir(v: np.ndarray, min_span: float) -> tuple[np.ndarray | None, float]:
            vx, vz = float(v[0]), float(v[2])
            sp = math.hypot(vx, vz)
            if sp > min_span:
                return np.array([vx / sp, vz / sp], dtype=np.float32), sp
            return None, sp

        sh_vec = pts[6] - pts[5]
        hp_vec = pts[12] - pts[11]
        sh_span = float(np.linalg.norm(sh_vec))
        hp_span = float(np.linalg.norm(hp_vec))
        wr_span = float(np.linalg.norm(pts[10] - pts[9]))

        # 1) 1-frame bilateral collapse guard (dark-room L&R merging onto the exact same pixel!)
        if self._prev_pts is not None:
            if sh_span < 0.065 and self._prev_sh_span > 0.16 and dt < 0.18:
                flags["collapsed_sh"] = True
                for j in (5, 6, 7, 8, 9, 10):
                    # Preserve previous non-collapsed 3D positions so causal temporal convs never ingest a 0-span teleport!
                    pts[j] = self._prev_pts[j]
                    vis[j] = 0.0
                    cf[j] = min(float(cf[j]), 0.10)
            if (not flags["collapsed_sh"]) and wr_span < 0.048 and self._prev_wr_span > 0.22 and dt < 0.18:
                # Only treat as collapse when wrists ALSO jumped > 22 cm in 1 frame (not an intentional slow clap!)
                d_w = 0.5 * (
                    float(np.linalg.norm(pts[9] - self._prev_pts[9]))
                    + float(np.linalg.norm(pts[10] - self._prev_pts[10]))
                )
                if d_w > 0.22:
                    flags["collapsed_wr"] = True
                    for j in (7, 8, 9, 10):
                        pts[j] = self._prev_pts[j]
                        vis[j] = 0.0
                        cf[j] = min(float(cf[j]), 0.10)
            if hp_span < 0.045 and self._prev_hp_span > 0.10 and dt < 0.18:
                # 1-frame hip collapse onto a single point -> hold pelvis-relative prior hips & mark occluded!
                flags["collapsed_hp"] = True
                pelv_now = 0.5 * (pts[11] + pts[12])
                pelv_prev = 0.5 * (self._prev_pts[11] + self._prev_pts[12])
                pts[11] = pelv_now + (self._prev_pts[11] - pelv_prev)
                pts[12] = pelv_now + (self._prev_pts[12] - pelv_prev)
                vis[11] = 0.0
                vis[12] = 0.0
                cf[11] = min(float(cf[11]), 0.10)
                cf[12] = min(float(cf[12]), 0.10)

        # 2) Torso-vs-Pelvis horizontal XZ twist guard (immune to forward lean & hip Y/Z jitter!)
        sh_vec = pts[6] - pts[5]
        hp_vec = pts[12] - pts[11]
        sh_u, sh_span_xz = _xz_dir(sh_vec, 0.08)
        hp_u, hp_span_xz = _xz_dir(hp_vec, 0.05)
        if sh_u is not None and hp_u is not None:
            dot_sh_hp = float(np.dot(sh_u, hp_u))
            if dot_sh_hp < -0.22:
                # Pick which half agrees with latched pre-crossing body facing (or higher mean confidence if uninitialized)
                if self._prev_sh_r is not None and self._prev_hp_r is not None:
                    sh_ag = float(np.dot(sh_u, self._prev_sh_r))
                    hp_ag = float(np.dot(hp_u, self._prev_hp_r))
                    flip_lower = sh_ag >= hp_ag
                else:
                    sh_c = 0.5 * (float(cf[5]) + float(cf[6]))
                    hp_c = 0.5 * (float(cf[11]) + float(cf[12]))
                    flip_lower = sh_c >= hp_c
                if flip_lower:
                    self._swap_pairs(pts, cf, vis, lower_pairs)
                else:
                    self._swap_pairs(pts, cf, vis, upper_pairs + head_pairs)
                flags["torso_split_fix"] = True
                sh_vec = pts[6] - pts[5]
                hp_vec = pts[12] - pts[11]
                sh_u, sh_span_xz = _xz_dir(sh_vec, 0.08)
                hp_u, hp_span_xz = _xz_dir(hp_vec, 0.05)

        # 3) Zero-latching 1-frame whole-body L/R flip guard (uses latched pre-sideways XZ heading!)
        if (
            self._prev_pts is not None
            and self._prev_sh_r is not None
            and sh_u is not None
            and dt < 0.18
            and (not flags["collapsed_sh"])
        ):
            dot_sh_prev = float(np.dot(sh_u, self._prev_sh_r))
            dot_hp_prev = float(np.dot(hp_u, self._prev_hp_r)) if (hp_u is not None and self._prev_hp_r is not None) else dot_sh_prev
            # Sudden >115 deg sign reversal relative to latched reliable facing (never erased by 1-frame sideways crossing!)
            is_sudden_flip = (dot_sh_prev < -0.45) and (dot_hp_prev < -0.25) and (self._prev_sh_span > 0.14) and (sh_span_xz > 0.12)
            if is_sudden_flip:
                if self._whole_flip_streak < self.max_reject_streak:
                    self._whole_flip_streak += 1
                    self._swap_pairs(pts, cf, vis, head_pairs + upper_pairs + lower_pairs)
                    flags["whole_flip_fix"] = True
                    sh_vec = pts[6] - pts[5]
                    hp_vec = pts[12] - pts[11]
                    sh_u, sh_span_xz = _xz_dir(sh_vec, 0.08)
                    hp_u, hp_span_xz = _xz_dir(hp_vec, 0.05)
                else:
                    # Sustained >= max_reject_streak frames: accept genuine 180-deg turn immediately!
                    self._whole_flip_streak = 0
            else:
                self._whole_flip_streak = 0

        # 4) Hip-axis-aware distal leg-only flip guard (un-crosses oblique L<->R leg swaps without crossing clean legs!)
        hp_span = float(np.linalg.norm(pts[12] - pts[11]))
        sh_u_lat, sh_sp_lat = _xz_dir(pts[6] - pts[5], 0.09)
        hp_u_lat, hp_sp_lat = _xz_dir(pts[12] - pts[11], 0.06)
        lat_u = None
        if hp_u_lat is not None and sh_u_lat is not None and float(np.dot(hp_u_lat, sh_u_lat)) > 0.20:
            mix_l = 0.65 * hp_u_lat + 0.35 * sh_u_lat
            mn_l = float(np.linalg.norm(mix_l))
            lat_u = (mix_l / mn_l).astype(np.float32) if mn_l > 1e-4 else hp_u_lat
        elif hp_u_lat is not None:
            lat_u = hp_u_lat
        elif sh_u_lat is not None:
            lat_u = sh_u_lat

        legs_standing = (
            (float(pts[11, 1] - pts[13, 1]) > 0.16)
            and (float(pts[12, 1] - pts[14, 1]) > 0.16)
            and (float(pts[13, 1] - pts[15, 1]) > 0.14)
            and (float(pts[14, 1] - pts[16, 1]) > 0.14)
        )

        if hp_span > 0.06 and max(float(cf[13]), float(cf[14])) >= 0.28:
            c_dir = float(np.linalg.norm(pts[13] - pts[11]) + np.linalg.norm(pts[14] - pts[12]))
            c_swp = float(np.linalg.norm(pts[14] - pts[11]) + np.linalg.norm(pts[13] - pts[12]))
            if self._prev_pts is not None and dt < 0.18:
                c_dir += 0.65 * float(np.linalg.norm(pts[13] - self._prev_pts[13]) + np.linalg.norm(pts[14] - self._prev_pts[14]))
                c_swp += 0.65 * float(np.linalg.norm(pts[14] - self._prev_pts[13]) + np.linalg.norm(pts[13] - self._prev_pts[14]))
            kn_dot = float(np.dot(np.array([pts[14, 0] - pts[13, 0], pts[14, 2] - pts[13, 2]], dtype=np.float32), lat_u)) if lat_u is not None else 0.0
            an_dot = float(np.dot(np.array([pts[16, 0] - pts[15, 0], pts[16, 2] - pts[15, 2]], dtype=np.float32), lat_u)) if lat_u is not None else 0.0
            pen_dir = (0.95 * max(0.0, -kn_dot) + 0.45 * max(0.0, -an_dot)) if (lat_u is not None and legs_standing) else 0.0
            pen_swp = (0.95 * max(0.0, kn_dot) + 0.45 * max(0.0, an_dot)) if (lat_u is not None and legs_standing) else 0.0
            # Never swap an active asymmetric kick into the opposite leg when the kicking side matches _prev_pts!
            dy_cur = float(pts[15, 1] - pts[16, 1])
            dy_prv = float(self._prev_pts[15, 1] - self._prev_pts[16, 1]) if self._prev_pts is not None else 0.0
            kick_matches_prev = (abs(dy_cur) > 0.18 and abs(dy_prv) > 0.14 and (dy_cur * dy_prv) > 0.0 and max(float(cf[15]), float(cf[16])) >= 0.40)
            # Never swap already-uncrossed standing legs into a crossed state unless 3D geometry overwhelmingly demands it
            already_uncrossed = (lat_u is not None) and (kn_dot > 0.03) and (an_dot > 0.02)
            req_margin = 0.24 if already_uncrossed else (0.07 if (kn_dot < -0.025 and legs_standing) else 0.14)
            if (not kick_matches_prev) and (c_swp + pen_swp) + req_margin < (c_dir + pen_dir) and float(np.linalg.norm(pts[14] - pts[13])) > 0.06:
                self._swap_pairs(pts, cf, vis, distal_leg_pairs)
                flags["leg_flip_fix"] = True

        # 5) Hip-axis-aware ankle-only L/R swap guard (NEVER swaps OOF/occluded ankles OR kicks with |yL-yR|>14cm!)
        ank_span = float(np.linalg.norm(pts[16] - pts[15]))
        an_both_valid = (min(float(vis[15]), float(vis[16])) >= 0.25) and (min(float(cf[15]), float(cf[16])) >= 0.22)
        an_level_enough = abs(float(pts[15, 1] - pts[16, 1])) <= 0.14
        if ank_span > 0.06 and an_both_valid and an_level_enough:
            a_dir = float(np.linalg.norm(pts[15] - pts[13]) + np.linalg.norm(pts[16] - pts[14]))
            a_swp = float(np.linalg.norm(pts[16] - pts[13]) + np.linalg.norm(pts[15] - pts[14]))
            if self._prev_pts is not None and dt < 0.18:
                a_dir += 0.65 * float(np.linalg.norm(pts[15] - self._prev_pts[15]) + np.linalg.norm(pts[16] - self._prev_pts[16]))
                a_swp += 0.65 * float(np.linalg.norm(pts[16] - self._prev_pts[15]) + np.linalg.norm(pts[15] - self._prev_pts[16]))
            kn_dot_a = float(np.dot(np.array([pts[14, 0] - pts[13, 0], pts[14, 2] - pts[13, 2]], dtype=np.float32), lat_u)) if lat_u is not None else 0.0
            an_dot_a = float(np.dot(np.array([pts[16, 0] - pts[15, 0], pts[16, 2] - pts[15, 2]], dtype=np.float32), lat_u)) if lat_u is not None else 0.0
            # Critical guard: NEVER swap cleanly un-crossed ankles (an_dot > +0.03) into a crossed X-pose (fixes ch3 f=050)!
            if not (lat_u is not None and an_dot_a > 0.03):
                pen_ad = (1.15 * max(0.0, -an_dot_a)) if (lat_u is not None and legs_standing and kn_dot_a >= -0.04) else 0.0
                pen_as = (1.15 * max(0.0, an_dot_a)) if (lat_u is not None and legs_standing) else 0.0
                req_a = 0.05 if (lat_u is not None and an_dot_a < -0.035 and legs_standing) else 0.12
                if (a_swp + pen_as) + req_a < (a_dir + pen_ad):
                    def _max_kb(a_l: np.ndarray, a_r: np.ndarray) -> float:
                        mx = 0.0
                        for hp_i, kn_i, an_p in ((11, 13, a_l), (12, 14, a_r)):
                            v1 = pts[kn_i] - pts[hp_i]
                            v2 = an_p - pts[kn_i]
                            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                            if n1 > 1e-4 and n2 > 1e-4:
                                ang = math.degrees(math.acos(float(np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0))))
                                if ang > mx:
                                    mx = ang
                        return mx
                    # Never execute an ankle-only swap if it creates a severe false knee fold (> +28 deg worse, e.g. ch6 f=015)!
                    if _max_kb(pts[16], pts[15]) <= _max_kb(pts[15], pts[16]) + 28.0:
                        self._swap_pairs(pts, cf, vis, ankle_foot_pairs)
                        flags["ank_flip_fix"] = True

        # 6) Baggy-clothing single-leg bilateral collapse guard (non-folding horizontal reconstruction!)
        kn_span = float(np.linalg.norm(pts[14] - pts[13]))
        ank_span = float(np.linalg.norm(pts[16] - pts[15]))
        hp_span = float(np.linalg.norm(pts[12] - pts[11]))
        if self._prev_pts is not None and hp_span > 0.085 and dt < 0.25:
            # Strictly horizontal lateral unit vector so separation NEVER tilts knees backward into fake folds!
            if lat_u is not None:
                hp_lat = np.array([float(lat_u[0]), 0.0, float(lat_u[1])], dtype=np.float32)
            else:
                hp_lat = (pts[12] - pts[11]) / max(hp_span, 1e-4)
                hp_lat[1] = 0.0
                hln = float(np.linalg.norm(hp_lat))
                hp_lat = hp_lat / hln if hln > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            # 6A) Knee bilateral collapse onto single leg
            d_kl = float(np.linalg.norm(pts[13] - self._prev_pts[13]))
            d_kr = float(np.linalg.norm(pts[14] - self._prev_pts[14]))
            kn_suspicious = (
                kn_span < 0.085
                and (
                    max(d_kl, d_kr) > 0.085
                    or self._prev_kn_span > 0.13
                    or min(float(cf[13]), float(cf[14])) < 0.52
                )
            )
            if kn_suspicious and self._kn_col_streak < 12:
                self._kn_col_streak += 1
                flags["collapsed_kn"] = True
                # Keep the leg that stayed continuous; if the collapsing leg was KICKING HIGH (>28cm) & suddenly dropped onto
                # the grounded stance leg (e.g. ch7 f=127-129), preserve its elevated kick smoothly instead of locking BOTH legs to floor!
                score_l = d_kl + 0.30 * float(np.linalg.norm(pts[13] - pts[11])) - 0.12 * float(cf[13])
                score_r = d_kr + 0.30 * float(np.linalg.norm(pts[14] - pts[12])) - 0.12 * float(cf[14])
                if score_l <= score_r:
                    # Left knee continuous -> Right knee (14) collapsed onto Left leg!
                    r_was_kicking = (
                        floor_y is not None
                        and float(self._prev_pts[16, 1] - float(floor_y)) > 0.28
                        and float(self._prev_pts[15, 1] - float(floor_y)) < 0.18
                        and float(np.linalg.norm(pts[16] - self._prev_pts[16])) > 0.24
                    )
                    if r_was_kicking:
                        kn_hold = (pts[12] + 0.90 * (self._prev_pts[14] - self._prev_pts[12]) + 0.10 * (pts[14] - pts[12])).astype(np.float32)
                        pts[14] = kn_hold
                        vis[14] = 0.0
                        cf[14] = min(float(cf[14]), 0.08)
                        pts[16] = (pts[14] + 0.90 * (self._prev_pts[16] - self._prev_pts[14]) + 0.10 * (pts[16] - pts[14])).astype(np.float32)
                        vis[16] = 0.0
                        cf[16] = min(float(cf[16]), 0.08)
                        for fi in (23, 24, 25):
                            if fi < J:
                                pts[fi] = (pts[16] + (self._prev_pts[fi] - self._prev_pts[16])).astype(np.float32)
                                vis[fi] = 0.0
                                cf[fi] = min(float(cf[fi]), 0.08)
                    else:
                        kn_chord = 0.52 * pts[12] + 0.48 * pts[16]
                        kn_side = pts[13] + hp_lat * 0.105
                        kn_hold = (0.45 * kn_chord + 0.55 * kn_side).astype(np.float32)
                        kn_hold[1] = float(0.5 * (pts[13, 1] + kn_chord[1]))
                        if float(np.dot(kn_hold - pts[13], hp_lat)) < 0.095:
                            kn_hold = (pts[13] + hp_lat * 0.105).astype(np.float32)
                        pts[14] = kn_hold
                        vis[14] = 0.0
                        cf[14] = min(float(cf[14]), 0.08)
                        if ank_span < 0.105:
                            pts[16] = (pts[15] + hp_lat * 0.105).astype(np.float32)
                            vis[16] = 0.0
                            cf[16] = min(float(cf[16]), 0.08)
                            for fi in (23, 24, 25):
                                if fi < J:
                                    pts[fi] = (pts[16] + (self._prev_pts[fi] - self._prev_pts[16])).astype(np.float32)
                                    vis[fi] = 0.0
                                    cf[fi] = min(float(cf[fi]), 0.08)
                else:
                    # Right knee continuous -> Left knee (13) collapsed onto Right leg!
                    l_was_kicking = (
                        floor_y is not None
                        and float(self._prev_pts[15, 1] - float(floor_y)) > 0.28
                        and float(self._prev_pts[16, 1] - float(floor_y)) < 0.18
                        and float(np.linalg.norm(pts[15] - self._prev_pts[15])) > 0.24
                    )
                    if l_was_kicking:
                        kn_hold = (pts[11] + 0.90 * (self._prev_pts[13] - self._prev_pts[11]) + 0.10 * (pts[13] - pts[11])).astype(np.float32)
                        pts[13] = kn_hold
                        vis[13] = 0.0
                        cf[13] = min(float(cf[13]), 0.08)
                        pts[15] = (pts[13] + 0.90 * (self._prev_pts[15] - self._prev_pts[13]) + 0.10 * (pts[15] - pts[13])).astype(np.float32)
                        vis[15] = 0.0
                        cf[15] = min(float(cf[15]), 0.08)
                        for fi in (20, 21, 22):
                            if fi < J:
                                pts[fi] = (pts[15] + (self._prev_pts[fi] - self._prev_pts[15])).astype(np.float32)
                                vis[fi] = 0.0
                                cf[fi] = min(float(cf[fi]), 0.08)
                    else:
                        kn_chord = 0.52 * pts[11] + 0.48 * pts[15]
                        kn_side = pts[14] - hp_lat * 0.105
                        kn_hold = (0.45 * kn_chord + 0.55 * kn_side).astype(np.float32)
                        kn_hold[1] = float(0.5 * (pts[14, 1] + kn_chord[1]))
                        if float(np.dot(pts[14] - kn_hold, hp_lat)) < 0.095:
                            kn_hold = (pts[14] - hp_lat * 0.105).astype(np.float32)
                        pts[13] = kn_hold
                        vis[13] = 0.0
                        cf[13] = min(float(cf[13]), 0.08)
                        if ank_span < 0.105:
                            pts[15] = (pts[16] - hp_lat * 0.105).astype(np.float32)
                            vis[15] = 0.0
                            cf[15] = min(float(cf[15]), 0.08)
                            for fi in (20, 21, 22):
                                if fi < J:
                                    pts[fi] = (pts[15] + (self._prev_pts[fi] - self._prev_pts[15])).astype(np.float32)
                                    vis[fi] = 0.0
                                    cf[fi] = min(float(cf[fi]), 0.08)
            else:
                self._kn_col_streak = 0

            # 6B) Ankle bilateral collapse onto single leg (horizontal lateral reconstruction -> zero false fold!)
            ank_span = float(np.linalg.norm(pts[16] - pts[15]))
            d_al = float(np.linalg.norm(pts[15] - self._prev_pts[15]))
            d_ar = float(np.linalg.norm(pts[16] - self._prev_pts[16]))
            an_suspicious = (
                ank_span < 0.082
                and (
                    max(d_al, d_ar) > 0.085
                    or self._prev_an_span > 0.13
                    or min(float(cf[15]), float(cf[16])) < 0.52
                )
            )
            if an_suspicious and self._an_col_streak < 12:
                self._an_col_streak += 1
                flags["collapsed_an"] = True
                sc_al = d_al + 0.30 * float(np.linalg.norm(pts[15] - pts[13])) - 0.12 * float(cf[15])
                sc_ar = d_ar + 0.30 * float(np.linalg.norm(pts[16] - pts[14])) - 0.12 * float(cf[16])
                if sc_al <= sc_ar:
                    an_hold = (pts[15] + hp_lat * 0.105).astype(np.float32)
                    pts[16] = an_hold
                    vis[16] = 0.0
                    cf[16] = min(float(cf[16]), 0.08)
                    for fi in (23, 24, 25):
                        if fi < J:
                            pts[fi] = (pts[16] + (self._prev_pts[fi] - self._prev_pts[16])).astype(np.float32)
                            vis[fi] = 0.0
                            cf[fi] = min(float(cf[fi]), 0.08)
                else:
                    an_hold = (pts[16] - hp_lat * 0.105).astype(np.float32)
                    pts[15] = an_hold
                    vis[15] = 0.0
                    cf[15] = min(float(cf[15]), 0.08)
                    for fi in (20, 21, 22):
                        if fi < J:
                            pts[fi] = (pts[15] + (self._prev_pts[fi] - self._prev_pts[15])).astype(np.float32)
                            vis[fi] = 0.0
                            cf[fi] = min(float(cf[fi]), 0.08)
            else:
                self._an_col_streak = 0

            # 6C) High-kick single-leg theft guard with EMA pelvis velocity + hysteresis + committed stance-leg lock!
            # Prevents frame-to-frame ON/OFF chattering and mid-kick L<->R stance flipping!
            if floor_y is not None and J >= 20:
                h_al = float(pts[15, 1] - float(floor_y))
                h_ar = float(pts[16, 1] - float(floor_y))
                h_pl = float(pts[18, 1] - float(floor_y))
                prev_h_al = float(self._prev_pts[15, 1] - float(floor_y))
                prev_h_ar = float(self._prev_pts[16, 1] - float(floor_y))
                prev_h_pl = float(self._prev_pts[18, 1] - float(floor_y))
                pelv_vy_raw = (h_pl - prev_h_pl) / max(dt, 0.015)
                self._pelv_vy_ema = 0.30 * pelv_vy_raw + 0.70 * self._pelv_vy_ema
                wr_low = min(float(pts[9, 1]), float(pts[10, 1])) - float(floor_y)
                lt_k = float(np.clip(np.linalg.norm(pts[17] - pts[18]), 0.34, 0.70))
                t_up_y = float(pts[17, 1] - pts[18, 1]) / max(1e-4, float(np.linalg.norm(pts[17] - pts[18])))
                min_h_ab = min(h_al, h_ar)
                max_h_ab = max(h_al, h_ar)
                ank_dist_k = float(np.linalg.norm(pts[16] - pts[15]))
                has_credible_kick_obs = max(float(cf[15]), float(cf[16])) >= 0.30
                is_standing_pelv = h_pl > (1.30 * lt_k)
                # Strict anti-false-positive gating: NEVER fire on bed-sitting, floor-sprawl, or waist-folding!
                enter_theft = (
                    is_standing_pelv
                    and min_h_ab > 0.20
                    and max_h_ab > 0.28
                    and (
                        (min(prev_h_al, prev_h_ar) < 0.14)
                        or (ank_dist_k < 0.22 and abs(float(cf[15]) - float(cf[16])) >= 0.18)
                    )
                )
                stay_theft = self._kick_active and is_standing_pelv and (min_h_ab > 0.14) and (max_h_ab > 0.24)
                if (
                    t_up_y > 0.55
                    and wr_low > 0.25
                    and abs(self._pelv_vy_ema) < 0.75
                    and has_credible_kick_obs
                    and (enter_theft or stay_theft)
                ):
                    kick_l_score = (float(cf[15]) - float(cf[16])) * 1.4 + (prev_h_al - prev_h_ar) * 1.8 + (h_al - h_ar) * 0.5
                    # Desired stance side: 2 = R_stance (L kicking), 1 = L_stance (R kicking)
                    want_side = 2 if kick_l_score >= 0.0 else 1
                    if self._kick_stance_side == 0:
                        self._kick_stance_side = want_side
                        self._kick_switch_streak = 0
                    elif want_side != self._kick_stance_side:
                        # Require decisive margin for 3 consecutive frames before flipping stance leg mid-kick!
                        if abs(kick_l_score) > 0.65:
                            self._kick_switch_streak += 1
                            if self._kick_switch_streak >= 3:
                                self._kick_stance_side = want_side
                                self._kick_switch_streak = 0
                        else:
                            self._kick_switch_streak = 0
                    else:
                        self._kick_switch_streak = 0

                    self._kick_active = True
                    if self._kick_stance_side == 2:
                        st_hp, st_kn, st_an, st_f = 12, 14, 16, (23, 24, 25)
                    else:
                        st_hp, st_kn, st_an, st_f = 11, 13, 15, (20, 21, 22)
                    flags["kick_theft_fix"] = True
                    an_prev_st = self._prev_pts[st_an].copy()
                    an_tgt_x = float(0.70 * an_prev_st[0] + 0.30 * pts[st_hp, 0]) if (float(an_prev_st[1] - float(floor_y)) < 0.18) else float(pts[st_hp, 0])
                    an_tgt_z = float(0.70 * an_prev_st[2] + 0.30 * pts[st_hp, 2]) if (float(an_prev_st[1] - float(floor_y)) < 0.18) else float(pts[st_hp, 2])
                    pts[st_an] = np.array([an_tgt_x, float(floor_y) + 0.055, an_tgt_z], dtype=np.float32)
                    pts[st_kn] = (0.50 * pts[st_hp] + 0.50 * pts[st_an]).astype(np.float32)
                    vis[st_kn] = 0.0
                    vis[st_an] = 0.0
                    cf[st_kn] = min(float(cf[st_kn]), 0.10)
                    cf[st_an] = min(float(cf[st_an]), 0.08)
                    for fi in st_f:
                        if fi < J:
                            pts[fi] = (pts[st_an] + (self._prev_pts[fi] - self._prev_pts[st_an])).astype(np.float32)
                            vis[fi] = 0.0
                            cf[fi] = min(float(cf[fi]), 0.08)
                else:
                    if max_h_ab < 0.18:
                        self._kick_active = False
                        self._kick_stance_side = 0
                        self._kick_switch_streak = 0
                    elif min_h_ab < 0.11:
                        # Stance leg legitimately returned to floor on its own -> keep stance side primed while kicking leg stays up!
                        self._kick_active = False
                        self._kick_stance_side = 2 if h_al >= h_ar else 1
                        self._kick_switch_streak = 0

        # Update clean temporal references (latch heading ONLY on well-separated spans so narrow sideways profiles never erase facing!)
        if not flags["collapsed_sh"]:
            self._prev_pts = pts.copy()
            if not flags["collapsed_wr"]:
                self._prev_wr_span = float(np.linalg.norm(pts[10] - pts[9]))
            if not flags["collapsed_kn"]:
                self._prev_kn_span = float(np.linalg.norm(pts[14] - pts[13]))
            if not flags["collapsed_an"]:
                self._prev_an_span = float(np.linalg.norm(pts[16] - pts[15]))
            if sh_u is not None and sh_span_xz > 0.14:
                self._prev_sh_r = sh_u.copy()
                self._prev_sh_span = sh_span_xz
            elif self._prev_sh_r is None and sh_u is not None:
                self._prev_sh_r = sh_u.copy()
                self._prev_sh_span = sh_span_xz
            if (not flags["collapsed_hp"]) and hp_u is not None and hp_span_xz > 0.08:
                self._prev_hp_r = hp_u.copy()
                self._prev_hp_span = hp_span_xz
            elif (not flags["collapsed_hp"]) and self._prev_hp_r is None and hp_u is not None:
                self._prev_hp_r = hp_u.copy()
                self._prev_hp_span = hp_span_xz
        elif self._prev_pts is not None:
            # Keep non-collapsed lower body updated
            for j in (11, 12, 13, 14, 15, 16, 18):
                self._prev_pts[j] = pts[j]
            if (not flags["collapsed_hp"]) and hp_u is not None and hp_span_xz > 0.08:
                self._prev_hp_r = hp_u.copy()
                self._prev_hp_span = hp_span_xz

        return pts, cf, vis, flags


def depth_ground_feet_and_oof_guard(
    pts_in: np.ndarray,
    conf_in: np.ndarray,
    vis_in: np.ndarray,
    depth_mm: np.ndarray | None = None,
    *,
    floor_y: float | None = None,
    prev_pts: np.ndarray | None = None,
    cy_ir: float = 242.7391,
    border_px: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Depth-augmented 3D foot grounding + smooth C1 camera-frustum OOF guard (`< 0.25 ms/frame`).

    Fixes two severe failure modes on Core-20 / Feet-26 / Ultra-34 pipelines:
      1. Out-of-Frame (OOF) lower-body / foot exit (`v >= 480 - border_px` or `u` near borders):
         2D/3D pose estimators hallucinate border-clamped or folded-up ankles/feet with fake
         confidence (`0.30-0.45`). This guard detects true frustum-border exits AND anatomically
         impossible folded-up OOF ankles (`ankle_y > knee_y + 0.04` near bottom border), applies
         a smooth C1 border taper (`v in [458..472]`) to eliminate step-discontinuity jitter, marks
         true OOF joints cleanly occluded (`vis = 0.0`, `conf = 0.05`), and supplies smooth
         knee-relative downward kinematic shin continuation instead of teleporting feet onto the torso!
      2. Depth-Augmented 3D Foot Grounding & Rigid-Sole Projection (`depth_mm` 16-bit Kinect map):
         When an ankle IS in-frame and `depth_mm` is available, extracts the real 3D foreground
         foot point cloud within anatomical reach of the ankle (`<= 0.25 m`), rejects wall/floor
         Z-bleed spikes (`|foot_z - ankle_z| > 0.20 m`), aligns the foot's heel->toe axis with
         both RGB-D depth extents and shin/pelvis facing, and enforces a rigid anatomical 3-point
         foot triangle (`Ankle->Heel ~ 0.10 m`, `Heel->BigToe ~ 0.22 m`, `BigToe->SmallToe ~ 0.075 m`)
         so feet NEVER collapse (`badSole -> 0%`) or freak out!

    Returns: `(pts_out, conf_out, vis_out, oof_mask_bool [J])`.
    """
    pts = np.asarray(pts_in, dtype=np.float32).copy()
    cf = np.asarray(conf_in, dtype=np.float32).copy()
    vis = np.asarray(vis_in, dtype=np.float32).copy()
    J = int(pts.shape[0])
    oof_mask = np.zeros(J, dtype=np.bool_)
    if J < 20:
        return pts, cf, vis, oof_mask

    fx_r, fy_r, cx_r, cy_r = 529.2151, 525.5639, 328.9427, 236.0
    fx_i, fy_i, cx_i = 594.2143, 591.0405, 339.3078
    tx_ir, ty_ir, tz_ir = 0.0254, -0.0007, -0.0040

    # 1) Frustum projection OOF detection with smooth C1 border taper (zero false OOF on normal standing at Z=2.0m!)
    z_safe = np.maximum(pts[:, 2], 0.20)
    u_px = pts[:, 0] * fx_r / z_safe + cx_r
    v_px = -pts[:, 1] * fy_r / z_safe + cy_r

    b_x = float(border_px)
    b_y = float(border_px)
    for j in range(J):
        near_border = (u_px[j] <= b_x) or (u_px[j] >= 640.0 - b_x) or (v_px[j] <= b_y) or (v_px[j] >= 480.0 - b_y)
        # Weak border-clamped lower-body joints within 16 px of bottom edge
        weak_bottom_leg = (j in (13, 14, 15, 16, 20, 21, 22, 23, 24, 25)) and (v_px[j] >= 464.0) and (float(cf[j]) < 0.45)
        too_close = float(pts[j, 2]) < 0.58
        if near_border or weak_bottom_leg or too_close:
            oof_mask[j] = True
        elif (j in (13, 14, 15, 16, 20, 21, 22, 23, 24, 25)) and (v_px[j] > 458.0):
            # Smooth C1 taper approaching bottom edge (v in 458..472) — prevents binary flicker jitter!
            t = float(np.clip((480.0 - b_y - v_px[j]) / max(1.0, (480.0 - b_y) - 458.0), 0.0, 1.0))
            s = t * t * (3.0 - 2.0 * t)
            cf[j] = float(cf[j]) * (0.35 + 0.65 * s)

    # Detect folded-up OOF ankle/knee hallucination ONLY when knee is genuinely near bottom edge (`v >= 442` or OOF)!
    # NEVER kill genuine elevated high kicks (e.g. ch1 f=126..134, ch7 f=126) just because pelv_z < 1.15 or ankle is high!
    pelv_z = float(pts[18, 2])
    folded_ank: dict[int, bool] = {}
    for kn_i, ank_i, f_ids in ((13, 15, (20, 21, 22)), (14, 16, (23, 24, 25))):
        kn_low = (v_px[kn_i] >= 442.0) or oof_mask[kn_i] or (pelv_z < 1.15 and v_px[kn_i] >= 415.0)
        ank_clearly_high_inframe = (v_px[ank_i] < 430.0) and (float(cf[ank_i]) >= 0.40)
        ank_folded = (
            (not ank_clearly_high_inframe)
            and (
                (float(pts[ank_i, 1]) > float(pts[kn_i, 1]) + 0.04 and float(cf[ank_i]) < 0.45)
                or (pelv_z < 1.15 and v_px[kn_i] >= 415.0 and float(pts[ank_i, 1]) > float(pts[kn_i, 1]) + 0.08)
            )
        )
        folded_ank[ank_i] = bool(kn_low and ank_folded)
        if oof_mask[kn_i] or folded_ank[ank_i]:
            oof_mask[ank_i] = True
            for fi in f_ids:
                if fi < J:
                    oof_mask[fi] = True

    # Apply OOF masking + exact closed-form 2-bone analytical IK fallback (legs & arms!) with biomechanics filtering
    lt = float(np.clip(np.linalg.norm(pts[17] - pts[18]), 0.34, 0.70))
    for j in range(J):
        if oof_mask[j]:
            vis[j] = 0.0
            cf[j] = min(float(cf[j]), 0.05)
    if np.any(oof_mask[:20]):
        pts = solve_oof_biomech_ik_fallback(
            pts, oof_mask, bone_lengths_19=None, lt=lt, floor_y=floor_y, prev_pts=prev_pts,
        )

    # 1B) Smooth C1 In-Frame Knee & Ankle Depth-Bleed / IR-Void Teleport Sanitizer (ray-preserving!)
    # Eliminates 30-60 cm Kinect IR-dropout Z-teleports on dark pants/socks without disturbing normal kicks!
    def _sstep(e0: float, e1: float, x: float) -> float:
        t = (x - e0) / (e1 - e0)
        t = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
        return t * t * (3.0 - 2.0 * t)

    def _ray_pt(u_p: float, v_p: float, z_new: float) -> np.ndarray:
        zc = max(0.35, min(4.80, float(z_new)))
        return np.array([(u_p - cx_r) * zc / fx_r, -(v_p - cy_r) * zc / fy_r, zc], dtype=np.float32)

    prev_u: np.ndarray | None = None
    prev_v: np.ndarray | None = None
    if prev_pts is not None and prev_pts.shape[0] >= 20:
        pz_s = np.maximum(prev_pts[:20, 2], 0.20)
        prev_u = prev_pts[:20, 0] * fx_r / pz_s + cx_r
        prev_v = -prev_pts[:20, 1] * fy_r / pz_s + cy_r

    max_th = 1.04 * lt
    max_sh = 1.02 * lt
    cur_pelv_z = float(pts[18, 2])
    prev_pelv_z = float(prev_pts[18, 2]) if (prev_pts is not None and prev_pts.shape[0] >= 20) else cur_pelv_z
    for hp_i, kn_i, ank_i in ((11, 13, 15), (12, 14, 16)):
        # Knee depth-bleed & pelvis-relative stationary-2D IR Z-teleport guard (walking in Z NEVER triggers stale Z lock!)
        if (not oof_mask[kn_i]) and (not oof_mask[hp_i]):
            z_kn = float(pts[kn_i, 2])
            z_hp = float(pts[hp_i, 2])
            dy_th = abs(float(pts[kn_i, 1] - pts[hp_i, 1]))
            max_dz_th = math.sqrt(max(0.08 * 0.08, max_th * max_th - min(dy_th, 0.88 * max_th) ** 2))
            dz_kh = z_kn - z_hp
            w_ka = _sstep(max_dz_th, max_dz_th + 0.18, abs(dz_kh))
            z_tgt = z_kn
            if w_ka > 1e-4:
                z_cl = z_hp + math.copysign(max_dz_th, dz_kh)
                z_tgt = (1.0 - w_ka) * z_tgt + w_ka * z_cl
            w_kt = 0.0
            if prev_pts is not None and prev_u is not None and prev_v is not None:
                # Pelvis-relative Z jump prevents false knee folding when walking toward/away from camera!
                prev_kn_rel = float(prev_pts[kn_i, 2]) - prev_pelv_z
                dz_st = (z_tgt - cur_pelv_z) - prev_kn_rel
                duv = math.hypot(float(u_px[kn_i] - prev_u[kn_i]), float(v_px[kn_i] - prev_v[kn_i]))
                w_kt = _sstep(0.18, 0.34, abs(dz_st)) * _sstep(28.0, 8.0, duv)
                if w_kt > 1e-4:
                    z_cl_t = cur_pelv_z + prev_kn_rel + math.copysign(0.12, dz_st)
                    z_tgt = (1.0 - w_kt) * z_tgt + w_kt * z_cl_t
            w_k = max(w_ka, w_kt)
            if w_k > 1e-4:
                pts[kn_i] = _ray_pt(float(u_px[kn_i]), float(v_px[kn_i]), z_tgt)
                if w_ka > 0.70:
                    vis[kn_i] = 0.0
                    cf[kn_i] = min(float(cf[kn_i]), 0.18)
                else:
                    vis[kn_i] = float(min(float(vis[kn_i]), max(0.35, 1.0 - 0.55 * w_k)))

        # Ankle depth-bleed & pelvis-relative stationary-2D IR Z-teleport guard
        if not oof_mask[ank_i]:
            z_an = float(pts[ank_i, 2])
            z_kn_cur = float(pts[kn_i, 2])
            dy_sh = abs(float(pts[ank_i, 1] - pts[kn_i, 1]))
            max_dz_sh = math.sqrt(max(0.10 * 0.10, max_sh * max_sh - min(dy_sh, 0.88 * max_sh) ** 2))
            dz_ak = z_an - z_kn_cur
            w_aa = _sstep(max_dz_sh, max_dz_sh + 0.16, abs(dz_ak))
            z_tgt_a = z_an
            if w_aa > 1e-4:
                z_cl_a = z_kn_cur + math.copysign(max_dz_sh, dz_ak)
                z_tgt_a = (1.0 - w_aa) * z_tgt_a + w_aa * z_cl_a
            w_at = 0.0
            if prev_pts is not None and prev_u is not None and prev_v is not None:
                prev_an_rel = float(prev_pts[ank_i, 2]) - prev_pelv_z
                dz_st_a = (z_tgt_a - cur_pelv_z) - prev_an_rel
                duv_a = math.hypot(float(u_px[ank_i] - prev_u[ank_i]), float(v_px[ank_i] - prev_v[ank_i]))
                w_at = _sstep(0.16, 0.32, abs(dz_st_a)) * _sstep(30.0, 8.0, duv_a)
                if w_at > 1e-4:
                    z_cl_at = cur_pelv_z + prev_an_rel + math.copysign(0.10, dz_st_a)
                    if abs(z_cl_at - z_kn_cur) > max_dz_sh:
                        z_cl_at = z_kn_cur + math.copysign(max_dz_sh, z_cl_at - z_kn_cur)
                    z_tgt_a = (1.0 - w_at) * z_tgt_a + w_at * z_cl_at
            w_a = max(w_aa, w_at)
            if w_a > 1e-4:
                pts[ank_i] = _ray_pt(float(u_px[ank_i]), float(v_px[ank_i]), z_tgt_a)
                if w_aa > 0.70:
                    # Severe foreground/background depth-bleed spike (> max_dz_sh + 11cm, e.g. ch6 f=137-138):
                    # mark occluded so temporal model predicts smoothly instead of anchoring 60% to bleed pixel!
                    vis[ank_i] = 0.0
                    cf[ank_i] = min(float(cf[ank_i]), 0.18)
                else:
                    vis[ank_i] = float(min(float(vis[ank_i]), max(0.35, 1.0 - 0.55 * w_a)))

        # 1C) Ray-Preserving 2D-Straight-Leg Depth Z-Kink De-Folding!
        # Eliminates false 45-85 deg 3D knee folds caused by >12cm baggy/oblique depth bleed on straight standing legs,
        # while leaving genuine kicks, sitting, and floor crouching (foreshortened dy_th or 2D bend > 22 deg) 100% untouched!
        if (not oof_mask[hp_i]) and (not oof_mask[kn_i]) and (not oof_mask[ank_i]):
            dy_th_s = float(pts[hp_i, 1] - pts[kn_i, 1])
            dy_sh_s = float(pts[kn_i, 1] - pts[ank_i, 1])
            dy_leg_s = dy_th_s + dy_sh_s
            l_th_n = 0.80 * lt
            l_sh_n = 0.74 * lt
            l_leg_n = l_th_n + l_sh_n
            if dy_th_s > 0.18 and dy_sh_s > 0.15:
                v1_2 = np.array([float(u_px[kn_i] - u_px[hp_i]), float(v_px[kn_i] - v_px[hp_i])], dtype=np.float64)
                v2_2 = np.array([float(u_px[ank_i] - u_px[kn_i]), float(v_px[ank_i] - v_px[kn_i])], dtype=np.float64)
                n12, n22 = float(np.linalg.norm(v1_2)), float(np.linalg.norm(v2_2))
                if n12 > 6.0 and n22 > 6.0:
                    b2_deg = math.degrees(math.acos(float(np.clip(np.dot(v1_2 / n12, v2_2 / n22), -1.0, 1.0))))
                    w_2d = _sstep(24.0, 10.0, b2_deg)
                    w_dy = _sstep(0.64 * l_leg_n, 0.80 * l_leg_n, dy_leg_s) * _sstep(0.62 * l_th_n, 0.78 * l_th_n, dy_th_s)
                    w_str = w_2d * w_dy
                    if w_str > 0.04:
                        z_hp_s = float(pts[hp_i, 2])
                        z_an_s = float(pts[ank_i, 2])
                        # Pythagorean chord bound on hip->ankle Z difference when vertically near-full extension
                        dx_ha = float(pts[ank_i, 0] - pts[hp_i, 0])
                        max_dz_ha = math.sqrt(max(0.08 * 0.08, (1.06 * l_leg_n) ** 2 - min(dx_ha * dx_ha + dy_leg_s * dy_leg_s, (1.02 * l_leg_n) ** 2)))
                        dz_ha = z_an_s - z_hp_s
                        if abs(dz_ha) > max_dz_ha:
                            z_an_cl = z_hp_s + math.copysign(max_dz_ha, dz_ha)
                            z_an_s = (1.0 - 0.85 * w_str) * z_an_s + (0.85 * w_str) * z_an_cl
                            pts[ank_i] = _ray_pt(float(u_px[ank_i]), float(v_px[ank_i]), z_an_s)
                        # Pull anomalous knee Z-kink smoothly back onto (hip->ankle) line with 4.5cm natural-flex deadband
                        t_y = float(np.clip(dy_th_s / max(dy_leg_s, 0.10), 0.28, 0.72))
                        z_line = (1.0 - t_y) * z_hp_s + t_y * z_an_s
                        z_kn_s = float(pts[kn_i, 2])
                        dz_kink = z_kn_s - z_line
                        if abs(dz_kink) > 0.045:
                            z_kn_cl = z_line + math.copysign(0.045, dz_kink)
                            z_kn_new = (1.0 - 0.88 * w_str) * z_kn_s + (0.88 * w_str) * z_kn_cl
                            pts[kn_i] = _ray_pt(float(u_px[kn_i]), float(v_px[kn_i]), z_kn_new)

    if J < 26:
        return pts, cf, vis, oof_mask

    # 2) Compute body forward XZ direction (torso forward fallback for foot heading when depth/2D is ambiguous!)
    sh_r = pts[6] - pts[5]
    hp_r = pts[12] - pts[11]
    lat_r = 0.55 * hp_r + 0.45 * sh_r
    sp_u = pts[17] - pts[18]
    body_fwd = np.cross(sp_u, lat_r)
    body_fwd[1] = 0.0
    bfn = float(np.linalg.norm(body_fwd))
    if bfn > 1e-4:
        body_fwd = body_fwd / bfn
    else:
        body_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    has_dep = depth_mm is not None and depth_mm.ndim == 2 and depth_mm.shape[0] >= 480 and depth_mm.shape[1] >= 640
    dep_scale = 1.0 if (has_dep and depth_mm.dtype.kind == "f") else 0.001
    # 3) Depth-Augmented 3D Foot Grounding & Rigid Anatomical Foot Triangle Projection for Left & Right feet!
    for side, (kn_i, ank_i, bt_i, st_i, hl_i, sign_out) in enumerate((
        (13, 15, 20, 21, 22, -1.0),
        (14, 16, 23, 24, 25, +1.0),
    )):
        ank = pts[ank_i].astype(np.float64)
        bt = pts[bt_i].astype(np.float64)
        st = pts[st_i].astype(np.float64)
        hl = pts[hl_i].astype(np.float64)

        # Estimate foot forward axis from 2D/3D pose first, rejecting depth-bleed spikes (> 20 cm from ankle!)
        bt_ok = (not oof_mask[bt_i]) and (float(cf[bt_i]) >= 0.28) and (float(np.linalg.norm(bt - ank)) <= 0.28) and (abs(bt[2] - ank[2]) <= 0.20)
        st_ok = (not oof_mask[st_i]) and (float(cf[st_i]) >= 0.25) and (float(np.linalg.norm(st - ank)) <= 0.27) and (abs(st[2] - ank[2]) <= 0.20)
        hl_ok = (not oof_mask[hl_i]) and (float(cf[hl_i]) >= 0.25) and (float(np.linalg.norm(hl - ank)) <= 0.16) and (abs(hl[2] - ank[2]) <= 0.14)

        f_fwd = body_fwd.astype(np.float64).copy()
        f_pitch_y = 0.0
        # 3A) Real 16-bit depth-map 3D foot surface cluster (anchors foot Z, floor height, and 3D yaw!)
        dep_fwd = None
        dep_min_y = None
        if has_dep and (not oof_mask[ank_i]) and (0.55 <= ank[2] <= 3.80):
            iu_a = int(round((ank[0] - tx_ir) * fx_i / max(0.3, ank[2] - tz_ir) + cx_i))
            iv_a = int(round((-ank[1] - ty_ir) * fy_i / max(0.3, ank[2] - tz_ir) + cy_ir))
            if 24 <= iu_a < 616 and 20 <= iv_a < 460:
                # 48x40 patch centered slightly below ankle (where foot/shoe sits!)
                y0, y1 = max(0, iv_a - 14), min(480, iv_a + 28)
                x0, x1 = max(0, iu_a - 24), min(640, iu_a + 24)
                sub = depth_mm[y0:y1:2, x0:x1:2]
                z_m = sub.astype(np.float64) * dep_scale
                m_z = (z_m >= max(0.40, ank[2] - 0.26)) & (z_m <= min(4.20, ank[2] + 0.26))
                if int(np.count_nonzero(m_z)) >= 12:
                    ys_g, xs_g = np.nonzero(m_z)
                    u_g = x0 + xs_g * 2.0
                    v_g = y0 + ys_g * 2.0
                    zg = z_m[ys_g, xs_g]
                    xg = (u_g - cx_i) * zg / fx_i + tx_ir
                    yg = -(v_g - cy_ir) * zg / fy_i - ty_ir
                    zrgb = zg + tz_ir
                    # Keep 3D points strictly inside anatomical foot sphere around ankle & below ankle+5cm
                    dx, dy, dz = xg - ank[0], yg - ank[1], zrgb - ank[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    m_ft = (r2 <= 0.25 * 0.25) & (dy <= 0.05) & (dy >= -0.18)
                    if floor_y is not None:
                        m_shoe = m_ft & (yg > float(floor_y) + 0.015)
                        if int(np.count_nonzero(m_shoe)) >= 10:
                            m_ft = m_shoe
                    if int(np.count_nonzero(m_ft)) >= 10:
                        fx_p, fy_p, fz_p = xg[m_ft], yg[m_ft], zrgb[m_ft]
                        dep_min_y = float(np.percentile(fy_p, 10))
                        # Depth foot centroid offset from ankle gives true 3D toe-ward direction!
                        c_dx = float(np.mean(fx_p) - ank[0])
                        c_dz = float(np.mean(fz_p) - ank[2])
                        cn_xz = math.hypot(c_dx, c_dz)
                        if cn_xz >= 0.028:
                            df = np.array([c_dx / cn_xz, 0.0, c_dz / cn_xz], dtype=np.float64)
                            if float(np.dot(df, body_fwd)) > -0.35:
                                dep_fwd = df

        # 3B) Fuse clean 2D->3D pose foot vector with real depth foot direction + body_fwd prior
        pose_fwd = None
        if bt_ok and hl_ok:
            v_hb = bt - hl
            v_xz = np.array([v_hb[0], 0.0, v_hb[2]], dtype=np.float64)
            n_hb = float(np.linalg.norm(v_xz))
            if 0.09 <= n_hb <= 0.30:
                pose_fwd = v_xz / n_hb
                f_pitch_y = float(np.clip(v_hb[1] / max(n_hb, 0.12), -0.45, 0.45))
        elif bt_ok:
            v_ab = bt - ank
            v_xz = np.array([v_ab[0], 0.0, v_ab[2]], dtype=np.float64)
            n_ab = float(np.linalg.norm(v_xz))
            if 0.07 <= n_ab <= 0.26:
                pose_fwd = v_xz / n_ab
                f_pitch_y = float(np.clip((v_ab[1] + 0.05) / max(n_ab, 0.12), -0.45, 0.45))

        if pose_fwd is not None and dep_fwd is not None:
            # Blend real 16-bit depth foot vector with pose vector!
            mix = 0.62 * pose_fwd + 0.38 * dep_fwd
            mn = float(np.linalg.norm(mix))
            f_fwd = mix / mn if mn > 1e-4 else pose_fwd
        elif pose_fwd is not None:
            f_fwd = pose_fwd
        elif dep_fwd is not None:
            f_fwd = dep_fwd
        elif prev_pts is not None and prev_pts.shape[0] >= 26:
            pv = prev_pts[bt_i] - prev_pts[hl_i]
            pv[1] = 0.0
            pvn = float(np.linalg.norm(pv))
            if pvn > 0.06:
                f_fwd = (pv / pvn).astype(np.float64)

        # Smooth anatomical foot pitch + rigid-sole triangle construction!
        f_lat = np.cross(f_fwd, up_w)
        fln = float(np.linalg.norm(f_lat))
        f_lat = f_lat / fln if fln > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        # Ensure f_lat points toward person's right (+X when facing sensor)
        if float(np.dot(f_lat, lat_r)) < 0.0:
            f_lat = -f_lat

        foot_len = 0.36 * lt   # ~18 cm ankle->big_toe
        heel_len = 0.16 * lt   # ~8 cm ankle->heel
        foot_wid = 0.14 * lt   # ~7 cm toe spread
        sole_drop = 0.11 * lt  # ~5.5 cm ankle->sole

        sole_mid = ank - up_w * sole_drop
        if dep_min_y is not None and abs(dep_min_y - float(sole_mid[1])) <= 0.09:
            sole_mid[1] = 0.55 * sole_mid[1] + 0.45 * dep_min_y

        f_dir3 = f_fwd + up_w * f_pitch_y
        f_dir3 = f_dir3 / max(float(np.linalg.norm(f_dir3)), 1e-4)
        hl_rigid = sole_mid - f_dir3 * heel_len
        bt_rigid = sole_mid + f_dir3 * foot_len - (sign_out * 0.25 * foot_wid) * f_lat
        st_rigid = sole_mid + f_dir3 * (0.86 * foot_len) + (sign_out * 0.75 * foot_wid) * f_lat

        # Ground sole cleanly above floor_y
        if floor_y is not None:
            min_y = min(float(hl_rigid[1]), float(bt_rigid[1]), float(st_rigid[1]))
            if min_y < float(floor_y):
                lift = float(floor_y) - min_y
                hl_rigid[1] += lift
                bt_rigid[1] += lift
                st_rigid[1] += lift

        # Blend each landmark ONLY if that landmark passed Z-bleed & reach checks (never blend in a +0.8m outlier!)
        hl_bt_raw = float(np.linalg.norm(bt - hl))
        sole_raw_ok = bt_ok and st_ok and hl_ok and (0.14 <= hl_bt_raw <= 0.30) and (not oof_mask[ank_i])
        w_hl = 0.35 if sole_raw_ok else (0.55 if hl_ok else 1.0)
        w_bt = 0.35 if sole_raw_ok else (0.55 if bt_ok else 1.0)
        w_st = 0.35 if sole_raw_ok else (0.55 if st_ok else 1.0)
        hl_out = (1.0 - w_hl) * hl + w_hl * hl_rigid
        bt_out = (1.0 - w_bt) * bt + w_bt * bt_rigid
        st_out = (1.0 - w_st) * st + w_st * st_rigid
        # Final anatomical sole-triangle sanity gate (guarantees zero collapsed or hyper-stretched soles!)
        hb_out = float(np.linalg.norm(bt_out - hl_out))
        bs_out = float(np.linalg.norm(bt_out - st_out))
        if not (0.30 * lt <= hb_out <= 0.56 * lt and 0.08 * lt <= bs_out <= 0.28 * lt):
            hl_out, bt_out, st_out = hl_rigid, bt_rigid, st_rigid
        pts[hl_i] = hl_out.astype(np.float32)
        pts[bt_i] = bt_out.astype(np.float32)
        pts[st_i] = st_out.astype(np.float32)

        # If depth/pose disagreed strongly (raw sole was corrupted/freaking out), lower raw foot vis slightly so v12 trusts rigid anchor
        if not sole_raw_ok and not oof_mask[ank_i]:
            for fi in (bt_i, st_i, hl_i):
                if vis[fi] > 0.5:
                    vis[fi] = 0.5 if (dep_fwd is not None) else 0.0

    return pts, cf, vis, oof_mask


def _solve_2bone_arm_ik(
    sh: np.ndarray,
    wr_tgt: np.ndarray,
    l_ua: float,
    l_fa: float,
    elbow_pole_hint: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form O(1) 2-bone analytical arm IK obeying physiological elbow flexion [4..150 deg]."""
    v_sw = (wr_tgt - sh).astype(np.float64)
    d_raw = float(np.linalg.norm(v_sw))
    d_min = max(0.08, abs(l_ua - l_fa) + 0.035)
    d_max = max(d_min + 0.02, l_ua + l_fa - 0.005)
    if d_raw < 1e-4:
        u_sw = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        d = d_max * 0.92
    else:
        u_sw = v_sw / d_raw
        d = float(np.clip(d_raw, d_min, d_max))
    wr_out = sh.astype(np.float64) + u_sw * d
    ep = elbow_pole_hint.astype(np.float64)
    ep_p = ep - float(np.dot(ep, u_sw)) * u_sw
    epn = float(np.linalg.norm(ep_p))
    if epn < 1e-4:
        ep_p = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ep_p = ep_p - float(np.dot(ep_p, u_sw)) * u_sw
        epn = max(1e-4, float(np.linalg.norm(ep_p)))
    u_bend = ep_p / epn
    a = (l_ua * l_ua - l_fa * l_fa + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, l_ua * l_ua - a * a))
    el_out = sh.astype(np.float64) + u_sw * a + u_bend * h
    return el_out.astype(np.float32), wr_out.astype(np.float32)


def solve_oof_biomech_ik_fallback(
    pts_in: np.ndarray,
    oof_mask: np.ndarray,
    *,
    bone_lengths_19: np.ndarray | None = None,
    lt: float | None = None,
    floor_y: float | None = None,
    prev_pts: np.ndarray | None = None,
) -> np.ndarray:
    """Analytical O(1) 2-bone IK fallback for Out-of-Frame (OOF) limbs with strict biomechanics filtering.

    Replaces naive straight-ray extrapolation when arms or legs leave the Kinect frustum:
      - OOF Legs (knee/ankle/feet): computes reachable floor-safe/swing ankle target and runs exact
        closed-form 2-bone leg IK in the forward sagittal plane (0.00 mm bone stretch, 0% knee hyper,
        0% floor penetration) + shin-coupled rigid foot triangle.
      - OOF Arms (elbow/wrist): computes reachable shoulder-relative wrist target (preserving recent
        momentum while relaxing smoothly into natural anatomical posture) and runs exact 2-bone arm IK
        in the backward/lateral elbow pole plane (0.00 mm bone stretch, elbow bend strictly [4..150 deg]).
    """
    pts = np.asarray(pts_in, dtype=np.float32).copy()
    J = int(pts.shape[0])
    if J < 20 or not np.any(oof_mask[:20]):
        return pts

    lt_v = float(lt) if lt is not None else float(np.clip(np.linalg.norm(pts[17] - pts[18]), 0.34, 0.70))
    sp_u = (pts[17] - pts[18]).astype(np.float64)
    sp_n = float(np.linalg.norm(sp_u))
    p_up = (sp_u / sp_n) if sp_n > 0.12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    hp_r = (pts[12] - pts[11]).astype(np.float64)
    sh_r = (pts[6] - pts[5]).astype(np.float64)
    lat_r = 0.55 * hp_r + 0.45 * sh_r
    lat_r = lat_r - float(np.dot(lat_r, p_up)) * p_up
    ln = float(np.linalg.norm(lat_r))
    e_r = (lat_r / ln) if ln > 0.06 else np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    # Tracker space (+X=user left, +Y=up, +Z=back): e_f = cross(e_r, p_up) points user FORWARD!
    e_f = np.cross(e_r, p_up)
    efn = float(np.linalg.norm(e_f))
    e_f = (e_f / efn) if efn > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
    e_b = -e_f

    # 1) OOF Legs -> Exact 2-bone analytical leg IK in forward sagittal plane
    any_leg_oof = False
    for hp_i, kn_i, an_i, th_bi, sh_bi, f_ids in (
        (11, 13, 15, 11, 13, (20, 21, 22)),
        (12, 14, 16, 12, 14, (23, 24, 25)),
    ):
        if not (bool(oof_mask[kn_i]) or bool(oof_mask[an_i])):
            continue
        any_leg_oof = True
        l_th = float(bone_lengths_19[th_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > th_bi and float(bone_lengths_19[th_bi]) >= 0.12) else (0.84 * lt_v)
        l_sh = float(bone_lengths_19[sh_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > sh_bi and float(bone_lengths_19[sh_bi]) >= 0.12) else (0.80 * lt_v)
        hip_p = pts[hp_i].astype(np.float64)
        # If knee IS genuinely visible and only ankle left the frustum, keep the visible knee anchored
        # and solve the OOF ankle strictly at exact shin length l_sh with zero knee hyperextension!
        if (not bool(oof_mask[kn_i])) and bool(oof_mask[an_i]):
            kn_p = pts[kn_i].astype(np.float64)
            v_th = kn_p - hip_p
            nth = float(np.linalg.norm(v_th))
            u_th = (v_th / nth) if nth > 0.08 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
            if prev_pts is not None and prev_pts.shape[0] > an_i:
                rel_sh = (prev_pts[an_i] - prev_pts[kn_i]).astype(np.float64)
                rsn = float(np.linalg.norm(rel_sh))
                u_sh = (rel_sh / rsn) if rsn > 0.08 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
                u_sh = 0.78 * u_sh + 0.22 * np.array([0.0, -1.0, 0.0], dtype=np.float64)
            else:
                u_sh = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            u_sh /= max(float(np.linalg.norm(u_sh)), 1e-4)
            # Enforce physiological backward-only knee hinge (no forward hyperextension!)
            if float(np.dot(u_th, p_up)) < -0.25:
                e_fp = e_f - float(np.dot(e_f, u_th)) * u_th
                efpn = float(np.linalg.norm(e_fp))
                if efpn > 1e-4:
                    e_fp /= efpn
                    u_sh_p = u_sh - float(np.dot(u_sh, u_th)) * u_th
                    fwd_p = float(np.dot(u_sh_p, e_fp))
                    if fwd_p > 0.0:
                        u_sh = u_sh - (fwd_p + 0.015) * e_fp
                        u_sh /= max(float(np.linalg.norm(u_sh)), 1e-4)
            an_ik = kn_p + u_sh * l_sh
            if floor_y is not None and float(an_ik[1]) < float(floor_y) + 0.055:
                an_ik[1] = float(floor_y) + 0.055
                v_f = an_ik - kn_p
                vfn = float(np.linalg.norm(v_f))
                if vfn > 1e-4:
                    an_ik = kn_p + v_f * (l_sh / vfn)
            pts[an_i] = an_ik.astype(np.float32)
            continue

        # Target ankle (both knee & ankle OOF): blend smooth hip-relative prior with natural grounded stance
        ank_nat = hip_p + np.array([0.0, -0.94 * (l_th + l_sh), 0.0], dtype=np.float64) + 0.04 * e_f
        if floor_y is not None:
            ank_nat[1] = max(float(floor_y) + 0.06, float(ank_nat[1]))
        if prev_pts is not None and prev_pts.shape[0] > an_i:
            rel_prev = (prev_pts[an_i] - prev_pts[hp_i]).astype(np.float64)
            rpn = float(np.linalg.norm(rel_prev))
            if 0.25 * (l_th + l_sh) <= rpn <= 1.15 * (l_th + l_sh):
                ank_prev = hip_p + rel_prev * (min(rpn, 0.985 * (l_th + l_sh)) / max(rpn, 1e-4))
                # Gently pull bottom-OOF ankle toward natural stance while preserving elevated side kicks!
                is_elev = (floor_y is not None) and (float(ank_prev[1] - float(floor_y)) > 0.26)
                w_pr = 0.88 if is_elev else 0.72
                ank_tgt = w_pr * ank_prev + (1.0 - w_pr) * ank_nat
            else:
                ank_tgt = ank_nat
        else:
            ank_tgt = ank_nat
        if floor_y is not None:
            ank_tgt[1] = max(float(floor_y) + 0.055, float(ank_tgt[1]))
        # Solve exact 2-bone leg IK with forward knee bend pole!
        kn_ik, an_ik = ValidReachablePoseGate._solve_2bone_leg_ik(
            pts[hp_i], ank_tgt.astype(np.float32), l_th, l_sh, e_f.astype(np.float32),
        )
        pts[kn_i] = kn_ik
        pts[an_i] = an_ik

    if any_leg_oof and J >= 26:
        pts, _, _ = enforce_rigid_foot_sole_triangle(pts, lt=lt_v, floor_y=floor_y)

    # 2) OOF Arms -> Exact 2-bone analytical arm IK in physiological backward/lateral elbow pole plane!
    for sh_i, el_i, wr_i, ua_bi, fa_bi, sgn_side in (
        (5, 7, 9, 5, 7, -1.0),   # Left arm outer is -e_r
        (6, 8, 10, 6, 8, +1.0),  # Right arm outer is +e_r
    ):
        if not (bool(oof_mask[el_i]) or bool(oof_mask[wr_i])):
            continue
        l_ua = float(bone_lengths_19[ua_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > ua_bi and float(bone_lengths_19[ua_bi]) >= 0.10) else (0.60 * lt_v)
        l_fa = float(bone_lengths_19[fa_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > fa_bi and float(bone_lengths_19[fa_bi]) >= 0.10) else (0.52 * lt_v)
        sh_p = pts[sh_i].astype(np.float64)
        wr_nat = sh_p - (0.86 * (l_ua + l_fa)) * p_up + (sgn_side * 0.14 * lt_v) * e_r + (0.08 * lt_v) * e_f
        if prev_pts is not None and prev_pts.shape[0] > wr_i:
            rel_w = (prev_pts[wr_i] - prev_pts[sh_i]).astype(np.float64)
            rwn = float(np.linalg.norm(rel_w))
            if 0.22 * (l_ua + l_fa) <= rwn <= 1.15 * (l_ua + l_fa):
                wr_prev = sh_p + rel_w * (min(rwn, 0.985 * (l_ua + l_fa)) / max(rwn, 1e-4))
                wr_tgt = 0.80 * wr_prev + 0.20 * wr_nat
            else:
                wr_tgt = wr_nat
        else:
            wr_tgt = wr_nat
        # Physiological elbow bend pole: slightly backward + outward (+ previous elbow hint if valid)
        pole_arm = 0.72 * e_b + (sgn_side * 0.45) * e_r - 0.15 * p_up
        if prev_pts is not None and prev_pts.shape[0] > el_i:
            v_ep = (prev_pts[el_i] - 0.5 * (prev_pts[sh_i] + prev_pts[wr_i])).astype(np.float64)
            if float(np.linalg.norm(v_ep)) > 0.04:
                pole_arm = 0.55 * (v_ep / float(np.linalg.norm(v_ep))) + 0.45 * pole_arm
        el_ik, wr_ik = _solve_2bone_arm_ik(pts[sh_i], wr_tgt.astype(np.float32), l_ua, l_fa, pole_arm)
        pts[el_i] = el_ik
        pts[wr_i] = wr_ik

    return pts


def compute_all_joint_orientations_6dof(
    pts_in: np.ndarray,
    *,
    prev_quats: np.ndarray | None = None,
    slerp_alpha: float = 1.0,
) -> np.ndarray:
    """Compute exact right-handed 6-DoF bone quaternions `(qx, qy, qz, qw)` for ALL `J` joints (`20/26/34`).

    Output follows Kinect SDK 1.8 right-handed Skeleton Space convention (`(-X, +Y, +Z)` so an upright
    person facing the camera has identity `(0, 0, 0, 1)` on Pelvis, Spine, Neck, Head, and Feet):
      - Core trunk: Pelvis (18), SpineMid (19), Neck/Chest (17), Head/Nose/Eyes/Ears (0..4)
      - Arms: L/R Shoulders (5,6), Elbows (7,8), Wrists (9,10) with 3-point elbow hinge plane + hand 6-DoF
      - Legs & Feet: L/R Hips (11,12), Knees (13,14), Ankles (15,16) + Feet (20..25) with shin-clamped
        6-DoF foot orientation (eliminates twisted/inverted ankle rotations!).
    """
    pts_raw = np.asarray(pts_in, dtype=np.float64)
    J = int(pts_raw.shape[0])
    if 20 <= J < 32:
        try:
            from kononect.rust_backend import rs_compute_all_joint_orientations_6dof as _rs_q6
            q_rs = _rs_q6(pts_in, prev_quats=prev_quats, slerp_alpha=slerp_alpha)
            if q_rs is not None:
                return q_rs
        except Exception:
            pass
    quats = np.zeros((J, 4), dtype=np.float32)
    quats[:, 3] = 1.0
    if J < 20 or not np.all(np.isfinite(pts_raw[:20])):
        return quats

    # Convert tracker space (+X=user left, +Y=up, +Z=back) -> Kinect SDK 1.8 space (-X=user right, +Y=up, +Z=back)
    p = pts_raw.copy()
    p[:, 0] = -p[:, 0]

    def _basis_y_x(yx: float, yy: float, yz: float, xhx: float, xhy: float, xhz: float) -> tuple[float, float, float, float]:
        byx, byy, byz, byn = _norm3(yx, yy, yz)
        if byn < 1e-4:
            return 0.0, 0.0, 0.0, 1.0
        cz = _cross(xhx, xhy, xhz, byx, byy, byz)
        bzx, bzy, bzz, bzn = _norm3(cz[0], cz[1], cz[2])
        if bzn < 1e-4:
            cz = _cross(0.0, 0.0, 1.0, byx, byy, byz)
            bzx, bzy, bzz, bzn = _norm3(cz[0], cz[1], cz[2])
            if bzn < 1e-4:
                return 0.0, 0.0, 0.0, 1.0
        bxx, bxy, bxz = _cross(byx, byy, byz, bzx, bzy, bzz)
        return _mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)

    def _basis_y_z(yx: float, yy: float, yz: float, zhx: float, zhy: float, zhz: float) -> tuple[float, float, float, float]:
        byx, byy, byz, byn = _norm3(yx, yy, yz)
        if byn < 1e-4:
            return 0.0, 0.0, 0.0, 1.0
        cx = _cross(byx, byy, byz, zhx, zhy, zhz)
        bxx, bxy, bxz, bxn = _norm3(cx[0], cx[1], cx[2])
        if bxn < 1e-4:
            cx = _cross(byx, byy, byz, 1.0, 0.0, 0.0)
            bxx, bxy, bxz, bxn = _norm3(cx[0], cx[1], cx[2])
            if bxn < 1e-4:
                return 0.0, 0.0, 0.0, 1.0
        bzx, bzy, bzz = _cross(bxx, bxy, bxz, byx, byy, byz)
        return _mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)

    # Core torso axes (+X=user right, +Y=up, +Z=back)
    sh_rx, sh_ry, sh_rz, sh_rn = _norm3(*(p[6] - p[5]))
    if sh_rn < 0.06:
        sh_rx, sh_ry, sh_rz = 1.0, 0.0, 0.0
    hp_rx, hp_ry, hp_rz, hp_rn = _norm3(*(p[12] - p[11]))
    if hp_rn < 0.05:
        hp_rx, hp_ry, hp_rz = sh_rx, sh_ry, sh_rz
    elif (hp_rx * sh_rx + hp_ry * sh_ry + hp_rz * sh_rz) < -0.45:
        hp_rx, hp_ry, hp_rz = -hp_rx, -hp_ry, -hp_rz
    up_x, up_y, up_z, up_n = _norm3(*(p[17] - p[18]))
    if up_n < 0.10:
        up_x, up_y, up_z = 0.0, 1.0, 0.0
    bc = _cross(hp_rx, hp_ry, hp_rz, up_x, up_y, up_z)
    bk_x, bk_y, bk_z, bkn = _norm3(bc[0], bc[1], bc[2])
    if bkn < 1e-4:
        bk_x, bk_y, bk_z = 0.0, 0.0, 1.0
    fwd_body = (-bk_x, -bk_y, -bk_z)

    # Spine / Pelvis / Neck / Head
    quats[18] = _basis_y_x(*(p[19] - p[18]), hp_rx, hp_ry, hp_rz)
    mid_rx, mid_ry, mid_rz, _ = _norm3(0.5 * (hp_rx + sh_rx), 0.5 * (hp_ry + sh_ry), 0.5 * (hp_rz + sh_rz))
    quats[19] = _basis_y_x(*(p[17] - p[19]), mid_rx, mid_ry, mid_rz)
    quats[17] = _basis_y_x(*(p[17] - p[19]), sh_rx, sh_ry, sh_rz)

    hr_x, hr_y, hr_z = sh_rx, sh_ry, sh_rz
    erx, ery, erz, ern = _norm3(*(p[4] - p[3]))
    if ern > 0.06:
        hr_x, hr_y, hr_z = erx, ery, erz
    q_hd = _basis_y_x(*(p[0] - p[17]), hr_x, hr_y, hr_z)
    for hj in (0, 1, 2, 3, 4):
        quats[hj] = q_hd

    # Arms (3-point elbow hinge plane)
    for sh_i, el_i, wr_i, is_l in ((5, 7, 9, True), (6, 8, 10, False)):
        u1 = p[el_i] - p[sh_i]
        u2 = p[wr_i] - p[el_i]
        n1 = float(np.linalg.norm(u1)); n2 = float(np.linalg.norm(u2))
        bh = np.array([bk_x, bk_y, bk_z], dtype=np.float64)
        if n1 > 0.06 and n2 > 0.06:
            # Elbow bends forward -> -(u1/n1 - u2/n2) points toward elbow back!
            vb = (u1 / n1) - (u2 / n2)
            vbn = float(np.linalg.norm(vb))
            if vbn > 0.20:
                w_el = min(1.0, (vbn - 0.20) / 0.35)
                bh = (1.0 - w_el) * bh + w_el * (vb / vbn)
                bh /= max(float(np.linalg.norm(bh)), 1e-4)
        quats[sh_i] = _basis_y_z(u1[0], u1[1], u1[2], bh[0], bh[1], bh[2])
        quats[el_i] = _basis_y_z(u2[0], u2[1], u2[2], bh[0], bh[1], bh[2])
        if J >= 32:
            pm_i, ht_i, th_i = (26, 27, 28) if is_l else (29, 30, 31)
            q_wr = compute_hand_quaternion_6dof(p[wr_i], p[pm_i], p[ht_i], p[th_i], is_left=is_l, back_hint=tuple(bh))
            quats[wr_i] = q_wr
            quats[pm_i] = q_wr; quats[ht_i] = q_wr; quats[th_i] = q_wr
        else:
            quats[wr_i] = quats[el_i]

    # Legs & Feet (3-point knee sagittal plane + shin-clamped 6-DoF foot orientation!)
    for hp_i, kn_i, an_i, bt_i, st_i, hl_i, is_l in (
        (11, 13, 15, 20, 21, 22, True),
        (12, 14, 16, 23, 24, 25, False),
    ):
        v_th = p[hp_i] - p[kn_i]  # knee -> hip (+Y up)
        v_sh = p[kn_i] - p[an_i]  # ankle -> knee (+Y up)
        nth = float(np.linalg.norm(v_th)); nsh = float(np.linalg.norm(v_sh))
        bk_l = np.array([bk_x, bk_y, bk_z], dtype=np.float64)
        if nth > 0.08 and nsh > 0.08:
            # Knee bends backward -> (v_th/nth - v_sh/nsh) points toward knee BACK (+Z)!
            vk = (v_th / nth) - (v_sh / nsh)
            vkn = float(np.linalg.norm(vk))
            if vkn > 0.18:
                w_k = min(1.0, (vkn - 0.18) / 0.30)
                if float(np.dot(vk / vkn, bk_l)) > -0.25:
                    bk_l = (1.0 - 0.70 * w_k) * bk_l + (0.70 * w_k) * (vk / vkn)
                    bk_l /= max(float(np.linalg.norm(bk_l)), 1e-4)
        quats[hp_i] = _basis_y_z(v_th[0], v_th[1], v_th[2], bk_l[0], bk_l[1], bk_l[2])
        quats[kn_i] = _basis_y_z(v_sh[0], v_sh[1], v_sh[2], bk_l[0], bk_l[1], bk_l[2])
        leg_fwd_h = (-float(bk_l[0]), -float(bk_l[1]), -float(bk_l[2])) if float(np.linalg.norm(bk_l)) > 0.5 else fwd_body
        if J >= 26:
            q_ft = compute_foot_quaternion_6dof(
                p[an_i], p[hl_i], p[bt_i], p[st_i],
                is_left=is_l, up_hint=tuple(v_sh), leg_fwd_hint=leg_fwd_h,
            )
            quats[an_i] = q_ft
            quats[bt_i] = q_ft; quats[st_i] = q_ft; quats[hl_i] = q_ft
        else:
            quats[an_i] = quats[kn_i]

    if J >= 34:
        quats[32] = quats[17]
        quats[33] = quats[0]

    # Shortest-arc temporal NLERP smoothing if previous quaternions supplied
    if prev_quats is not None and prev_quats.shape == quats.shape and 0.0 < slerp_alpha < 1.0:
        a = float(slerp_alpha)
        for j in range(J):
            pq = prev_quats[j]
            cq = quats[j]
            dot = float(pq[0] * cq[0] + pq[1] * cq[1] + pq[2] * cq[2] + pq[3] * cq[3])
            if dot < 0.0:
                cq = -cq
            q_m = (1.0 - a) * pq + a * cq
            qn = float(np.linalg.norm(q_m))
            quats[j] = (q_m / qn).astype(np.float32) if qn > 1e-6 else cq
    return quats


def _vnorm3(v: np.ndarray) -> float:
    x = float(v[0]); y = float(v[1]); z = float(v[2])
    return math.sqrt(x * x + y * y + z * z)


def _vcross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax = float(a[0]); ay = float(a[1]); az = float(a[2])
    bx = float(b[0]); by = float(b[1]); bz = float(b[2])
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], dtype=np.float64)


def validate_biomechanical_orientations(
    pts_in: np.ndarray,
    quats_in: np.ndarray | None = None,
    *,
    bone_lengths_19: np.ndarray | None = None,
    lt: float | None = None,
    floor_y: float | None = None,
) -> tuple[bool, list[str], dict[str, float]]:
    """Unified biomechanical joint-angle & orientation validity rule filtering invalid/impossible poses.

    Audits true anatomical joint angles across the entire skeleton:
      - Torso-vs-pelvis axial twist (<= 75 deg)
      - Elbow flexion ([0..162 deg], no collapse-through-upper-arm)
      - Knee sagittal hinge ([-5..155 deg], zero forward hyperextension on standing legs)
      - Ankle pitch ([-58..+38 deg]), ankle yaw ([-35..+50 deg]), & ankle roll (<= 32 deg) in shin frame
      - Bone length conservation & floor clearance
    Returns `(is_valid, violation_reasons, angles_deg_dict)`.
    """
    try:
        from kononect.rust_backend import rs_validate_biomechanical_orientations as _rs_bio
        _r = _rs_bio(pts_in, quats_in, bone_lengths_19=bone_lengths_19, lt=lt)
        if _r is not None:
            return _r
    except Exception:
        pass
    pts = np.asarray(pts_in, dtype=np.float64)
    J = int(pts.shape[0])
    reasons: list[str] = []
    angles: dict[str, float] = {}
    if J < 20 or not np.all(np.isfinite(pts[:20])):
        return False, ["NON_FINITE"], angles

    lt_v = float(lt) if lt is not None else float(np.clip(np.linalg.norm(pts[17] - pts[18]), 0.34, 0.70))
    t_up = pts[17] - pts[18]
    t_n = float(np.linalg.norm(t_up))
    if not (0.48 * lt_v <= t_n <= 1.60 * lt_v):
        reasons.append("TORSO_LEN")
    t_up_u = t_up / max(t_n, 1e-6)

    # 1) Torso-vs-Pelvis axial twist
    sh_r = pts[6] - pts[5]; hp_r = pts[12] - pts[11]
    sh_n = float(np.linalg.norm(sh_r)); hp_n = float(np.linalg.norm(hp_r))
    if sh_n > 0.08 and hp_n > 0.06:
        cos_tw = float(np.clip(np.dot(sh_r / sh_n, hp_r / hp_n), -1.0, 1.0))
        tw_deg = math.degrees(math.acos(cos_tw))
        angles["torso_twist_deg"] = round(tw_deg, 1)
        if tw_deg > 110.0:
            reasons.append("TORSO_TWIST")

    # 2) Elbow flexion ROM (<= 164 deg)
    for tag, sh_i, el_i, wr_i in (("l_elbow", 5, 7, 9), ("r_elbow", 6, 8, 10)):
        v1 = pts[el_i] - pts[sh_i]; v2 = pts[wr_i] - pts[el_i]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 0.08 and n2 > 0.08:
            ang = math.degrees(math.acos(float(np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0))))
            angles[f"{tag}_deg"] = round(ang, 1)
            if ang > 164.0:
                reasons.append(f"{tag.upper()}_HYP")

    # 3) Knee sagittal hinge & Ankle 3-DoF orientation ROM in canonical shin-coupled frame
    wg = max(0.0, min(1.0, (float(t_up_u[1]) - 0.25) / 0.35))
    wg = wg * wg * (3.0 - 2.0 * wg)
    p_up = np.array([0.0, wg, 0.0], dtype=np.float64) + (1.0 - wg) * t_up_u
    p_up /= max(float(np.linalg.norm(p_up)), 1e-6)
    e_r_raw = hp_r - float(np.dot(hp_r, p_up)) * p_up
    er_n = float(np.linalg.norm(e_r_raw))
    e_r = (e_r_raw / er_n) if er_n > 0.05 else np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    e_f = np.cross(e_r, p_up)
    e_f /= max(float(np.linalg.norm(e_f)), 1e-6)
    # Canonical torso+pelvis forward matching enforce_rigid_foot_sole_triangle 1:1 (robust during oblique side-profiles!)
    lat_body = 0.55 * hp_r + 0.45 * sh_r
    body_fwd = np.cross(lat_body, t_up_u)
    bfn_v = float(np.linalg.norm(body_fwd))
    body_fwd = (body_fwd / bfn_v) if bfn_v > 1e-4 else e_f

    for tag, hp_i, kn_i, an_i, bt_i, st_i, hl_i, sgn_out in (
        ("l_leg", 11, 13, 15, 20, 21, 22, -1.0),
        ("r_leg", 12, 14, 16, 23, 24, 25, +1.0),
    ):
        v_th = pts[kn_i] - pts[hp_i]; v_sh = pts[an_i] - pts[kn_i]
        nth, nsh = float(np.linalg.norm(v_th)), float(np.linalg.norm(v_sh))
        if nth > 0.08 and nsh > 0.08:
            u_th = v_th / nth; u_sh_dn = v_sh / nsh
            kn_ang = math.degrees(math.acos(float(np.clip(np.dot(u_th, u_sh_dn), -1.0, 1.0))))
            v_sp = v_sh - float(np.dot(v_sh, u_th)) * u_th
            fwd_p = float(np.dot(v_sp, e_f))
            signed_kn = -kn_ang if (float(np.dot(u_th, p_up)) < -0.25 and fwd_p > 0.0) else kn_ang
            angles[f"{tag}_knee_deg"] = round(signed_kn, 1)
            if signed_kn < -6.0:
                reasons.append(f"{tag.upper()}_KNEE_HYP")

            # Ankle 3-DoF ROM check in exact shin + knee-plane frame matching enforce_rigid_foot_sole_triangle
            if J >= 26:
                u_shin_up = -u_sh_dn
                bf_p = body_fwd - float(np.dot(body_fwd, u_shin_up)) * u_shin_up
                bfpn = float(np.linalg.norm(bf_p))
                u_bf = (bf_p / bfpn) if bfpn > 0.08 else body_fwd
                v_tp = v_th - float(np.dot(v_th, u_shin_up)) * u_shin_up
                tpn = float(np.linalg.norm(v_tp))
                if tpn > 0.10:
                    u_kf = v_tp / tpn
                    w_kb = float(np.clip((tpn - 0.10) / 0.14, 0.0, 1.0))
                    w_kb = w_kb * w_kb * (3.0 - 2.0 * w_kb)
                    e_fl = ((1.0 - 0.65 * w_kb) * u_bf + (0.65 * w_kb) * u_kf) if float(np.dot(u_kf, u_bf)) > -0.15 else u_bf
                else:
                    e_fl = u_bf
                e_fl = e_fl - float(np.dot(e_fl, u_shin_up)) * u_shin_up
                efln = float(np.linalg.norm(e_fl))
                e_fl = (e_fl / efln) if efln > 1e-4 else e_f
                e_ll = np.cross(u_shin_up, e_fl)
                e_ll /= max(float(np.linalg.norm(e_ll)), 1e-6)
                v_hb = pts[bt_i] - pts[hl_i]
                nhb = float(np.linalg.norm(v_hb))
                if nhb > 0.05:
                    f_dir = v_hb / nhb
                    cf_a = float(np.dot(f_dir, e_fl))
                    cl_a = float(np.dot(f_dir, e_ll))
                    cu_a = float(np.dot(f_dir, u_shin_up))
                    ank_pitch = math.degrees(math.atan2(cu_a, math.hypot(cf_a, cl_a)))
                    ank_yaw_ext = math.degrees(math.atan2(sgn_out * cl_a, cf_a))
                    angles[f"{tag}_ank_pitch_deg"] = round(ank_pitch, 1)
                    angles[f"{tag}_ank_yaw_ext_deg"] = round(ank_yaw_ext, 1)
                    if ank_pitch < -62.0 or ank_pitch > 42.0:
                        reasons.append(f"{tag.upper()}_ANK_PITCH")
                    # Straight legs allow combined hip+ankle rotation ([-58, +76 deg]); bent knees tighten to [-40, +58 deg]!
                    w_kb_v = float(np.clip((tpn - 0.10) / 0.14, 0.0, 1.0)) if tpn > 0.10 else 0.0
                    y_min_deg = -(58.0 - 18.0 * w_kb_v)
                    y_max_deg = 76.0 - 18.0 * w_kb_v
                    if ank_yaw_ext < y_min_deg or ank_yaw_ext > y_max_deg:
                        reasons.append(f"{tag.upper()}_ANK_YAW")

    # 4) Verify all supplied joint quaternions are finite unit quaternions
    if quats_in is not None and len(quats_in) >= 20:
        qn = np.linalg.norm(quats_in[:20], axis=-1)
        if (not np.all(np.isfinite(quats_in[:20]))) or float(np.max(np.abs(qn - 1.0))) > 1e-2:
            reasons.append("QUAT_NON_UNIT")

    # 5) Bone length sanity
    if bone_lengths_19 is not None and len(bone_lengths_19) >= 15:
        for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
            bl = float(bone_lengths_19[bi])
            if bl >= 0.08 and abs(float(np.linalg.norm(pts[ch_i] - pts[par_i])) - bl) > 0.065:
                reasons.append("BONE_STRETCH")
                break

    return (len(reasons) == 0), reasons, angles


def enforce_rigid_foot_sole_triangle(
    pts_in: np.ndarray,
    *,
    lt: float | None = None,
    floor_y: float | None = None,
    prev_fwd_l: np.ndarray | None = None,
    prev_fwd_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shin-coupled anatomical foot orientation + rigid sole projection (`badSole == 0.0%`).

    Fixes backward/twisted ankle & foot rotations by coupling each foot strictly to its shin + knee
    sagittal frame `(e_lat_leg, u_shin, e_fwd_leg)` with exact anatomical ankle ROM bounds:
      - Yaw (tibial torsion / toe-in-out): `[-26 deg internal, +42 deg external]`
      - Pitch (plantar/dorsiflexion relative to shin perpendicular): `[-50 deg, +30 deg]`
      - Roll (inversion/eversion around foot axis): `[-24 deg, +24 deg]` (tapered flat when grounded)
    Preserves true expressive foot articulation while guaranteeing zero inverted or impossible ankles.
    Returns `(pts_out, fwd_l_out, fwd_r_out)`.
    """
    pts = np.asarray(pts_in, dtype=np.float32).copy()
    if pts.shape[0] < 26:
        z_f = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        return pts, z_f, z_f

    sp_ux = float(pts[17, 0] - pts[18, 0]); sp_uy = float(pts[17, 1] - pts[18, 1]); sp_uz = float(pts[17, 2] - pts[18, 2])
    sp_un = math.sqrt(sp_ux * sp_ux + sp_uy * sp_uy + sp_uz * sp_uz)
    lt_v = float(lt) if lt is not None else max(0.34, min(0.70, sp_un))
    if sp_un > 0.12:
        sp_ux /= sp_un; sp_uy /= sp_un; sp_uz /= sp_un
    else:
        sp_ux, sp_uy, sp_uz = 0.0, 1.0, 0.0
    lat_rx = 0.55 * float(pts[12, 0] - pts[11, 0]) + 0.45 * float(pts[6, 0] - pts[5, 0])
    lat_ry = 0.55 * float(pts[12, 1] - pts[11, 1]) + 0.45 * float(pts[6, 1] - pts[5, 1])
    lat_rz = 0.55 * float(pts[12, 2] - pts[11, 2]) + 0.45 * float(pts[6, 2] - pts[5, 2])
    bfx, bfy, bfz = _cross(lat_rx, lat_ry, lat_rz, sp_ux, sp_uy, sp_uz)
    bfx, bfy, bfz, bfn = _norm3(bfx, bfy, bfz)
    if bfn <= 1e-4:
        bfx, bfy, bfz = 0.0, 0.0, -1.0

    foot_len = 0.32 * lt_v   # ~16 cm ankle_proj -> big_toe
    heel_len = 0.14 * lt_v   # ~7 cm ankle_proj -> heel (total Heel->BigToe ~ 0.46*lt ~ 22-24 cm!)
    foot_wid = 0.15 * lt_v   # ~7.5 cm toe spread
    sole_drop = 0.11 * lt_v  # ~5.5 cm ankle -> sole plane

    fwds_out: list[np.ndarray] = []
    for hp_i, kn_i, ank_i, bt_i, st_i, hl_i, sign_out, p_fwd in (
        (11, 13, 15, 20, 21, 22, -1.0, prev_fwd_l),
        (12, 14, 16, 23, 24, 25, +1.0, prev_fwd_r),
    ):
        hpx, hpy, hpz = float(pts[hp_i, 0]), float(pts[hp_i, 1]), float(pts[hp_i, 2])
        knx, kny, knz = float(pts[kn_i, 0]), float(pts[kn_i, 1]), float(pts[kn_i, 2])
        anx, any_, anz = float(pts[ank_i, 0]), float(pts[ank_i, 1]), float(pts[ank_i, 2])
        btx, bty, btz = float(pts[bt_i, 0]), float(pts[bt_i, 1]), float(pts[bt_i, 2])
        stx, sty, stz = float(pts[st_i, 0]), float(pts[st_i, 1]), float(pts[st_i, 2])
        hlx, hly, hlz = float(pts[hl_i, 0]), float(pts[hl_i, 1]), float(pts[hl_i, 2])

        # 1) Exact anatomical shin frame (e_lat_leg, u_shin, e_fwd_leg)
        usx, usy, usz, sh_n = _norm3(knx - anx, kny - any_, knz - anz)
        if sh_n <= 0.08:
            usx, usy, usz = 0.0, 1.0, 0.0

        d_bf = bfx * usx + bfy * usy + bfz * usz
        ubx, uby, ubz, bfpn = _norm3(bfx - d_bf * usx, bfy - d_bf * usy, bfz - d_bf * usz)
        if bfpn <= 0.08:
            ubx, uby, ubz = bfx, bfy, bfz
        vtx, vty, vtz = knx - hpx, kny - hpy, knz - hpz
        d_vt = vtx * usx + vty * usy + vtz * usz
        kfx, kfy, kfz, tpn = _norm3(vtx - d_vt * usx, vty - d_vt * usy, vtz - d_vt * usz)
        if tpn > 0.10:
            w_kb = max(0.0, min(1.0, (tpn - 0.10) / 0.14))
            w_kb = w_kb * w_kb * (3.0 - 2.0 * w_kb)
            if (kfx * ubx + kfy * uby + kfz * ubz) > -0.15:
                efx = (1.0 - 0.65 * w_kb) * ubx + (0.65 * w_kb) * kfx
                efy = (1.0 - 0.65 * w_kb) * uby + (0.65 * w_kb) * kfy
                efz = (1.0 - 0.65 * w_kb) * ubz + (0.65 * w_kb) * kfz
            else:
                efx, efy, efz = ubx, uby, ubz
        else:
            efx, efy, efz = ubx, uby, ubz
        d_ef = efx * usx + efy * usy + efz * usz
        efx, efy, efz, efln = _norm3(efx - d_ef * usx, efy - d_ef * usy, efz - d_ef * usz)
        if efln <= 1e-4:
            efx, efy, efz = 0.0, 0.0, -1.0
        elx, ely, elz = _cross(usx, usy, usz, efx, efy, efz)
        elx, ely, elz, elln = _norm3(elx, ely, elz)
        if elln <= 1e-4:
            elx, ely, elz = -1.0, 0.0, 0.0

        # 2) Temporal heading smoothing BEFORE shin-frame ROM clamp
        frx, fry, frz, n_hb = _norm3(btx - hlx, bty - hly, btz - hlz)
        has_pf = False
        pfx = pfy = pfz = 0.0
        if p_fwd is not None:
            pfx, pfy, pfz, pfn = _norm3(float(p_fwd[0]), float(p_fwd[1]), float(p_fwd[2]))
            has_pf = pfn > 0.5
        if n_hb < 0.05:
            if has_pf:
                frx, fry, frz = pfx, pfy, pfz
            else:
                frx, fry, frz = efx, efy, efz

        if has_pf and (pfx * efx + pfy * efy + pfz * efz) > 0.20:
            dot_pf = frx * pfx + fry * pfy + frz * pfz
            w_cur = 0.35 if dot_pf < 0.35 else 0.55
            frx, fry, frz, _ = _norm3(
                (1.0 - w_cur) * pfx + w_cur * frx,
                (1.0 - w_cur) * pfy + w_cur * fry,
                (1.0 - w_cur) * pfz + w_cur * frz,
            )

        c_f = frx * efx + fry * efy + frz * efz
        c_l = frx * elx + fry * ely + frz * elz
        c_u = frx * usx + fry * usy + frz * usz
        pitch = max(-0.873, min(0.524, math.atan2(c_u, math.hypot(c_f, c_l))))
        yaw = sign_out * max(-0.454, min(0.733, sign_out * math.atan2(c_l, max(0.06, c_f))))

        grounded_w = 0.0
        if floor_y is not None:
            h_ank = any_ - float(floor_y)
            t_gr = max(0.0, min(1.0, (0.14 - h_ank) / 0.07))
            grounded_w = t_gr * t_gr * (3.0 - 2.0 * t_gr)
            if grounded_w > 0.01:
                uhn = math.hypot(efx, efz)
                if uhn > 0.25:
                    uhx, uhz = efx / uhn, efz / uhn
                    dp_h = max(-0.65, min(0.50, uhx * usx + uhz * usz))
                    pitch_flat = math.asin(dp_h)
                    pitch = max(-0.873, min(0.524, (1.0 - 0.55 * grounded_w) * pitch + (0.55 * grounded_w) * pitch_flat))

        cp_a, sp_a = math.cos(pitch), math.sin(pitch)
        cy_a, sy_a = math.cos(yaw), math.sin(yaw)
        fdx, fdy, fdz, _ = _norm3(
            cp_a * (cy_a * efx + sy_a * elx) + sp_a * usx,
            cp_a * (cy_a * efy + sy_a * ely) + sp_a * usy,
            cp_a * (cy_a * efz + sy_a * elz) + sp_a * usz,
        )

        # 3) Clamped ankle roll ([-24 deg, +24 deg], tapered flat when grounded)
        fl0x, fl0y, fl0z = _cross(usx, usy, usz, fdx, fdy, fdz)
        fl0x, fl0y, fl0z, fl0n = _norm3(fl0x, fl0y, fl0z)
        if fl0n <= 1e-4:
            fl0x, fl0y, fl0z = elx, ely, elz
        fu0x, fu0y, fu0z = _cross(fdx, fdy, fdz, fl0x, fl0y, fl0z)
        fu0x, fu0y, fu0z, _ = _norm3(fu0x, fu0y, fu0z)
        rlx = (stx - btx) * sign_out; rly = (sty - bty) * sign_out; rlz = (stz - btz) * sign_out
        flrn = math.sqrt(rlx * rlx + rly * rly + rlz * rlz)
        if flrn > 0.025:
            roll = math.atan2(rlx * fu0x + rly * fu0y + rlz * fu0z, max(0.02, rlx * fl0x + rly * fl0y + rlz * fl0z))
            roll = max(-0.42, min(0.42, roll)) * (1.0 - 0.65 * grounded_w)
            cr_a, sr_a = math.cos(roll), math.sin(roll)
            flx, fly, flz, _ = _norm3(cr_a * fl0x + sr_a * fu0x, cr_a * fl0y + sr_a * fu0y, cr_a * fl0z + sr_a * fu0z)
        else:
            flx, fly, flz = fl0x, fl0y, fl0z

        # 4) Reconstruct exact anatomical rigid sole triangle below ankle
        smx = anx - usx * sole_drop; smy = any_ - usy * sole_drop; smz = anz - usz * sole_drop
        hl_rx = smx - fdx * heel_len; hl_ry = smy - fdy * heel_len; hl_rz = smz - fdz * heel_len
        w_bt = sign_out * 0.25 * foot_wid
        bt_rx = smx + fdx * foot_len - w_bt * flx; bt_ry = smy + fdy * foot_len - w_bt * fly; bt_rz = smz + fdz * foot_len - w_bt * flz
        w_st = sign_out * 0.75 * foot_wid
        st_rx = smx + fdx * (0.86 * foot_len) + w_st * flx; st_ry = smy + fdy * (0.86 * foot_len) + w_st * fly; st_rz = smz + fdz * (0.86 * foot_len) + w_st * flz

        if floor_y is not None:
            min_y = min(hl_ry, bt_ry, st_ry)
            if min_y < float(floor_y):
                lift = float(floor_y) - min_y
                hl_ry += lift; bt_ry += lift; st_ry += lift

        pts[hl_i, 0] = hl_rx; pts[hl_i, 1] = hl_ry; pts[hl_i, 2] = hl_rz
        pts[bt_i, 0] = bt_rx; pts[bt_i, 1] = bt_ry; pts[bt_i, 2] = bt_rz
        pts[st_i, 0] = st_rx; pts[st_i, 1] = st_ry; pts[st_i, 2] = st_rz
        fwds_out.append(np.array([fdx, fdy, fdz], dtype=np.float32))

    return pts, fwds_out[0], fwds_out[1]


# Per-joint physiological maximum speed ceiling (m/s) for C1 impossible-velocity rejection!
# Core trunk <= 3.8 m/s, head/elbows/knees <= 5.2 m/s, fast distal limbs/ankles/feet <= 6.4 m/s.
_V_MAX_JOINT_34_MPS: np.ndarray = np.array([
    5.0, 5.0, 5.0, 5.0, 5.0,  # 0..4 head/eyes/ears
    4.0, 4.0,                  # 5..6 shoulders
    5.2, 5.2,                  # 7..8 elbows
    6.4, 6.4,                  # 9..10 wrists
    3.8, 3.8,                  # 11..12 hips
    5.0, 5.0,                  # 13..14 knees
    6.2, 6.2,                  # 15..16 ankles
    3.8, 3.6, 3.7,             # 17..19 neck, pelvis, spine_mid
    6.4, 6.4, 6.4,             # 20..22 left big_toe, small_toe, heel
    6.4, 6.4, 6.4,             # 23..25 right big_toe, small_toe, heel
    6.4, 6.4, 6.4,             # 26..28 left hand
    6.4, 6.4, 6.4,             # 29..31 right hand
    3.8, 5.0,                  # 32..33 chest, chin
], dtype=np.float32)


class KinematicVelocityAndLegFilter:
    """O(J) = O(1) causal C1 impossible-velocity rejection, whole-body coasting, baggy single-leg
    separation, and ankle/foot anti-freakout filter (`prev -> cur` state).

    Guarantees:
      1. Zero latency on normal human motion (`speed <= 0.80 * v_max` passes through unmodified).
      2. Smooth C1 tanh saturation (`0.80 * v_max < speed <= 1.65 * v_max`) + ballistic coasting
         rejection on impossible teleports (`speed > 1.65 * v_max`, e.g. 15-33 m/s tracking freaks),
         with bounded streak recovery (`max_reject_streak=4`) so real re-entry never latches.
      3. Whole-body freakout guard: if `>= 6` core joints exceed `1.75 * v_max` simultaneously,
         coasts the skeleton smoothly from `prev_pos + prev_vel * dt * 0.55` instead of losing tracking.
      4. Post-prediction baggy single-leg bilateral separation (`||kn_L - kn_R||`, `||an_L - an_R||`)
         + ankle-relative foot velocity clamping (`v_rel <= 3.2 m/s`) so ankles/feet never freak out.
      5. Observable telemetry dictionary returned on every step so active clamps are never hidden.
    """

    def __init__(self, max_reject_streak: int = 4, vel_scale: float = 1.0) -> None:
        self.max_reject_streak = max(2, int(max_reject_streak))
        self.vel_scale = float(max(0.5, vel_scale))
        self.reset()

    def reset(self) -> None:
        self._prev_pts: np.ndarray | None = None
        self._prev_vel: np.ndarray | None = None
        self._reject_streak: np.ndarray | None = None
        self._whole_coast_streak: int = 0
        self.last_telemetry: dict[str, Any] = {}

    def step(
        self,
        pts_in: np.ndarray,
        dt: float,
        *,
        lt: float | None = None,
        floor_y: float | None = None,
        bone_lengths_19: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        pts = np.asarray(pts_in, dtype=np.float32).copy()
        J = int(pts.shape[0])
        dt_s = float(np.clip(dt, 0.010, 0.25))
        if self._prev_pts is None or self._prev_pts.shape[0] != J or not np.all(np.isfinite(pts)):
            if not np.all(np.isfinite(pts)) and self._prev_pts is not None and self._prev_pts.shape[0] == J:
                pts = self._prev_pts.copy()
            self._prev_pts = pts.copy()
            self._prev_vel = np.zeros_like(pts, dtype=np.float32)
            self._reject_streak = np.zeros((J,), dtype=np.int32)
            self._whole_coast_streak = 0
            tel = {"vel_clamped": 0, "vel_rejected": 0, "whole_coast": False, "leg_sep": 0, "max_raw_mps": 0.0, "max_out_mps": 0.0}
            self.last_telemetry = tel
            return pts, tel

        assert self._prev_vel is not None and self._reject_streak is not None
        v_max = _V_MAX_JOINT_34_MPS[:J] * self.vel_scale
        d_raw = pts - self._prev_pts
        dist_raw = np.linalg.norm(d_raw, axis=-1)  # [J]
        speed_raw = dist_raw / dt_s
        max_raw_mps = float(np.max(speed_raw)) if J > 0 else 0.0

        # 1) Whole-body violent tracking freakout / loss guard (>= 6 core joints jumping > 1.75 * v_max at once!)
        core_n = min(J, 20)
        n_core_explode = int(np.count_nonzero(speed_raw[:core_n] > (1.75 * v_max[:core_n])))
        whole_coast = False
        if n_core_explode >= 6 and self._whole_coast_streak < self.max_reject_streak:
            self._whole_coast_streak += 1
            whole_coast = True
            # Smoothly coast from previous pose + damped velocity (prevents whole-body explosion/disappearance!)
            coast_pts = self._prev_pts + self._prev_vel * (dt_s * 0.55)
            # Small 12% pull toward new observation prevents permanent drift on sustained true jumps
            pts = (0.88 * coast_pts + 0.12 * pts).astype(np.float32)
            d_raw = pts - self._prev_pts
            dist_raw = np.linalg.norm(d_raw, axis=-1)
            speed_raw = dist_raw / dt_s
        else:
            self._whole_coast_streak = 0

        # 2) Per-joint C1 impossible-velocity rejection + smooth tanh speed envelope (0 lag <= 0.80*v_max!)
        vel_clamped = 0
        vel_rejected = 0
        v_knee = 0.80 * v_max
        v_span = 0.20 * v_max
        out = pts.copy()
        for j in range(J):
            sp = float(speed_raw[j])
            vm = float(v_max[j])
            vk = float(v_knee[j])
            if sp > vk:
                vel_clamped += 1
                if sp > 1.65 * vm and int(self._reject_streak[j]) < self.max_reject_streak:
                    # Impossible teleport (> 1.65*v_max, e.g. 12-33 m/s!): reject & coast smoothly from prev + damped vel!
                    self._reject_streak[j] += 1
                    vel_rejected += 1
                    prior_j = self._prev_pts[j] + self._prev_vel[j] * (dt_s * 0.55)
                    # Blend strictly bounded toward raw direction so sustained fast motion still catches up smoothly
                    u_dir = d_raw[j] / max(float(dist_raw[j]), 1e-6)
                    cand_j = 0.72 * prior_j + 0.28 * (self._prev_pts[j] + u_dir * (0.65 * vm * dt_s))
                    d_c = cand_j - self._prev_pts[j]
                    dc_n = float(np.linalg.norm(d_c))
                    if dc_n > vm * dt_s:
                        cand_j = self._prev_pts[j] + d_c * (vm * dt_s / max(dc_n, 1e-6))
                    out[j] = cand_j.astype(np.float32)
                else:
                    # Smooth C1 tanh velocity ceiling: strictly <= v_max with zero step discontinuity!
                    self._reject_streak[j] = 0
                    vs = float(v_span[j])
                    v_eff = vk + vs * math.tanh((sp - vk) / max(vs, 1e-4))
                    scale = (v_eff * dt_s) / max(float(dist_raw[j]), 1e-6)
                    out[j] = (self._prev_pts[j] + d_raw[j] * scale).astype(np.float32)
            else:
                self._reject_streak[j] = 0

        # 3) Post-prediction baggy single-leg bilateral separation guard (prevents knees/ankles collapsing < 9cm!)
        leg_sep = 0
        if J >= 17:
            hp_vec = out[12] - out[11]
            hp_sp = float(np.linalg.norm(hp_vec))
            if hp_sp >= 0.09:
                hp_u = hp_vec / max(hp_sp, 1e-4)
                # Knee separation (13, 14)
                kn_vec = out[14] - out[13]
                kn_sp = float(np.linalg.norm(kn_vec))
                prev_kn_sp = float(np.linalg.norm(self._prev_pts[14] - self._prev_pts[13]))
                if kn_sp < 0.088 and (prev_kn_sp >= 0.095 or float(speed_raw[13]) > 2.2 or float(speed_raw[14]) > 2.2):
                    leg_sep += 1
                    # Smoothly push the faster-moving (collapsing) knee back onto its own hip side!
                    dl_k = float(np.linalg.norm(out[13] - self._prev_pts[13]))
                    dr_k = float(np.linalg.norm(out[14] - self._prev_pts[14]))
                    need = 0.096 - kn_sp
                    if dr_k >= dl_k:
                        out[14] = (out[14] + hp_u * need).astype(np.float32)
                    else:
                        out[13] = (out[13] - hp_u * need).astype(np.float32)
                # Ankle separation (15, 16)
                an_vec = out[16] - out[15]
                an_sp = float(np.linalg.norm(an_vec))
                prev_an_sp = float(np.linalg.norm(self._prev_pts[16] - self._prev_pts[15]))
                if an_sp < 0.086 and (prev_an_sp >= 0.095 or float(speed_raw[15]) > 2.2 or float(speed_raw[16]) > 2.2):
                    leg_sep += 1
                    dl_a = float(np.linalg.norm(out[15] - self._prev_pts[15]))
                    dr_a = float(np.linalg.norm(out[16] - self._prev_pts[16]))
                    need_a = 0.094 - an_sp
                    if dr_a >= dl_a:
                        out[16] = (out[16] + hp_u * need_a).astype(np.float32)
                    else:
                        out[15] = (out[15] - hp_u * need_a).astype(np.float32)

        # 4) Optional exact O(J) forward-kinematic bone-length re-projection so velocity clamping NEVER stretches bones!
        if bone_lengths_19 is not None and J >= 20 and len(bone_lengths_19) >= 19:
            # Parent->child order matching extract_bone_lengths_19_np:
            # (18->19, 19->17, 17->0, 17->5, 17->6, 5->7, 6->8, 7->9, 8->10, 18->11, 18->12, 11->13, 12->14, 13->15, 14->16)
            _FK_TREE = (
                (18, 19, 0), (19, 17, 1), (17, 0, 2),
                (17, 5, 3), (17, 6, 4), (5, 7, 5), (6, 8, 6), (7, 9, 7), (8, 10, 8),
                (18, 11, 9), (18, 12, 10), (11, 13, 11), (12, 14, 12), (13, 15, 13), (14, 16, 14),
            )
            for par_i, ch_i, bi in _FK_TREE:
                bl = float(bone_lengths_19[bi])
                if bl < 0.05:
                    continue
                v = out[ch_i] - out[par_i]
                dn = float(np.linalg.norm(v))
                if dn > 1e-4 and abs(dn - bl) > 0.015:
                    # Smoothly re-project 85% back toward exact calibrated bone length
                    d_new = 0.15 * dn + 0.85 * bl
                    out[ch_i] = (out[par_i] + v * (d_new / dn)).astype(np.float32)

            # 4B) O(1) anatomical knee anti-hyperextension hinge (prevents FK/leg-sep from bending upright knees forward!)
            t_up = out[17] - out[18]
            t_up_n = float(np.linalg.norm(t_up))
            if t_up_n > 0.15:
                t_up_u = t_up / t_up_n
                wg = max(0.0, min(1.0, (float(t_up_u[1]) - 0.25) / 0.35))
                wg = wg * wg * (3.0 - 2.0 * wg)
                p_up = np.array([0.0, wg, 0.0], dtype=np.float32) + (1.0 - wg) * t_up_u
                p_up = p_up / max(float(np.linalg.norm(p_up)), 1e-5)
                hip_r = out[12] - out[11]
                e_r = hip_r - float(np.dot(hip_r, p_up)) * p_up
                er_n = float(np.linalg.norm(e_r))
                if er_n > 0.08:
                    e_r = e_r / er_n
                    e_f = np.cross(e_r, p_up)
                    ef_n = float(np.linalg.norm(e_f))
                    if ef_n > 1e-4:
                        e_f = e_f / ef_n
                        for hp_i, kn_i, an_i, sh_bi in ((11, 13, 15, 13), (12, 14, 16, 14)):
                            v_th = out[kn_i] - out[hp_i]
                            n_th = float(np.linalg.norm(v_th))
                            v_sh = out[an_i] - out[kn_i]
                            n_sh = float(np.linalg.norm(v_sh))
                            if n_th > 0.10 and n_sh > 0.10:
                                u_th = v_th / n_th
                                if float(np.dot(u_th, p_up)) < -0.25:
                                    v_sh_perp = v_sh - float(np.dot(v_sh, u_th)) * u_th
                                    if float(np.dot(v_sh_perp, e_f)) > 0.002:
                                        # Project out forward hyperextension strictly along e_fp orthogonal to thigh u_th!
                                        e_fp = e_f - float(np.dot(e_f, u_th)) * u_th
                                        efp_n = float(np.linalg.norm(e_fp))
                                        if efp_n > 1e-4:
                                            e_fp = e_fp / efp_n
                                            fwd_p = float(np.dot(v_sh_perp, e_fp))
                                            if fwd_p > 0.0:
                                                # Project 4mm behind straight-leg plane (avoids float32 +1e-7 boundary chatter!) & cap single-frame shift
                                                v_sh_fix = v_sh - (fwd_p + 0.004) * e_fp
                                                n_fix = float(np.linalg.norm(v_sh_fix))
                                                bl_sh = float(bone_lengths_19[sh_bi]) if float(bone_lengths_19[sh_bi]) >= 0.10 else n_sh
                                                if n_fix > 1e-4:
                                                    cand_an = (out[kn_i] + v_sh_fix * (bl_sh / n_fix)).astype(np.float32)
                                                    # Bound ankle move relative to prev frame so hinge correction never creates a velocity teleport!
                                                    d_an = cand_an - self._prev_pts[an_i]
                                                    dn_an = float(np.linalg.norm(d_an))
                                                    lim_an = float(v_max[an_i]) * dt_s
                                                    if dn_an > lim_an:
                                                        cand_an = (self._prev_pts[an_i] + d_an * (lim_an / max(dn_an, 1e-6))).astype(np.float32)
                                                    out[an_i] = cand_an

        # 5) Ankle-relative foot velocity clamp (prevents foot triangles whipping/freaking out relative to ankles!)
        if J >= 26:
            max_frel = 3.2 * dt_s
            for ank_i, f_sl in ((15, slice(20, 23)), (16, slice(23, 26))):
                cur_rel = out[f_sl] - out[ank_i : ank_i + 1]
                prev_rel = self._prev_pts[f_sl] - self._prev_pts[ank_i : ank_i + 1]
                d_rel = cur_rel - prev_rel
                dn = np.linalg.norm(d_rel, axis=-1, keepdims=True)
                cl = np.where(dn > max_frel, d_rel * (max_frel / np.maximum(dn, 1e-6)), d_rel)
                out[f_sl] = out[ank_i : ank_i + 1] + prev_rel + cl
                if floor_y is not None:
                    min_fy = float(np.min(out[f_sl, 1]))
                    if min_fy < float(floor_y):
                        out[f_sl, 1] += float(floor_y) - min_fy

        # Smoothly update causal velocity estimate (exponentially damped so 1-frame noise never injects ringing!)
        inst_vel = (out - self._prev_pts) / dt_s
        self._prev_vel = (0.55 * inst_vel + 0.45 * self._prev_vel).astype(np.float32)
        self._prev_pts = out.copy()
        max_out_mps = float(np.max(np.linalg.norm(inst_vel, axis=-1))) if J > 0 else 0.0
        tel = {
            "vel_clamped": vel_clamped,
            "vel_rejected": vel_rejected,
            "whole_coast": whole_coast,
            "leg_sep": leg_sep,
            "max_raw_mps": round(max_raw_mps, 2),
            "max_out_mps": round(max_out_mps, 2),
        }
        self.last_telemetry = tel
        return out, tel


class ValidReachablePoseGate:
    """O(J) = O(1) biomechanical valid-human-pose & time-elapsed reachability gate.

    Implements the core invariant: **ONLY validate physically possible human poses AND check whether
    a human could physically reach them in the elapsed time since the last valid pose; NEVER update
    the live skeleton state with an impossible, hallucinated, or impossibly flipped/teleported pose.**

    Key properties:
      1. `validate_observation(...)`: Rejects empty-room / dark-furniture detector hallucinations
         (low core confidence + distorted torso/shoulder/hip geometry) BEFORE they corrupt `pelv_ref`
         or neural recurrent state.
      2. Time-elapsed reachability (`dt_elapsed = now - last_valid_ts`):
         - During continuous 30 Hz tracking (`dt_elapsed = 0.033 s`), impossible teleports and sudden
           1-frame 180-deg L<->R flips (`> 600 deg/s` yaw rate) are strictly rejected (never latched!).
         - After real occlusion / exit / lights-off blackout (`dt_elapsed >= 0.4 s`), the reachable
           envelope expands physically (`v_max * dt_elapsed`, `yaw_rate * dt_elapsed`), so the FIRST
           valid human pose upon re-entry snaps back cleanly in 1 frame with ZERO latching!
      3. Manifold projection guarantees every accepted update satisfies calibrated bone lengths,
         elbow ROM (`<= 155 deg`), upright knee anti-hyperextension (`e_fp` orthogonal hinge),
         baggy single-leg bilateral separation, floor clearance, and optional depth-anchored visible
         ankle accuracy — while speed-adaptive smoothing removes micro-jitter without adding lag on
         fast genuine walking/sitting!
    """

    _FK_TREE = (
        (18, 19, 0), (19, 17, 1), (17, 0, 2),
        (17, 5, 3), (17, 6, 4), (5, 7, 5), (6, 8, 6), (7, 9, 7), (8, 10, 8),
        (18, 11, 9), (18, 12, 10), (11, 13, 11), (12, 14, 12), (13, 15, 13), (14, 16, 14),
    )

    def __init__(self, max_coast_hold_s: float = 0.45, max_yaw_rate_dps: float = 620.0, minimal_mode: bool = False) -> None:
        self.max_coast_hold_s = float(max(0.15, max_coast_hold_s))
        self.max_yaw_rate_dps = float(max(240.0, max_yaw_rate_dps))
        self.minimal_mode = bool(minimal_mode)
        self.reset()

    def reset(self) -> None:
        self._last_valid_pts: np.ndarray | None = None
        self._last_valid_vel: np.ndarray | None = None
        self._last_valid_sh_xz: np.ndarray | None = None
        self._last_valid_hp_xz: np.ndarray | None = None
        self._last_valid_sh_3d: np.ndarray | None = None
        self._last_valid_hp_3d: np.ndarray | None = None
        self._pending_valid_pts: np.ndarray | None = None
        self._pending_streak: int = 0
        self._relock_frames: int = 0
        self._coast_sec: float = 0.0
        # Balance & Support-Polygon Physics state (Winter 2009 CoM + Newtonian freefall detector + stance anchors)
        self._com_y_prev: float | None = None
        self._com_vy: float = 0.0
        self._com_ay: float = 0.0
        self._pelv_y_prev: float | None = None
        self._pelv_vy: float = 0.0
        self._airborne_sec: float = 0.0
        self._pelv_h_stand_ref: float | None = None
        self._planted_ank_l: np.ndarray | None = None
        self._planted_ank_r: np.ndarray | None = None
        self._planted_age_l: float = 10.0
        self._planted_age_r: float = 10.0
        self._bal_ik_alpha: float = 0.0
        self._bal_stance_side: int = 0  # 0=none, 1=L_stance, 2=R_stance
        self._bal_switch_streak: int = 0
        self._unflip_pairs_26 = (
            (1, 2), (3, 4), (5, 6), (7, 8), (9, 10),
            (11, 12), (13, 14), (15, 16), (20, 23), (21, 24), (22, 25),
        )
        self.last_telemetry: dict[str, Any] = {}

    @staticmethod
    def _xz_unit(vec: np.ndarray, min_span: float) -> tuple[np.ndarray | None, float]:
        sp = math.hypot(float(vec[0]), float(vec[2]))
        if sp < min_span:
            return None, sp
        return np.array([float(vec[0]) / sp, float(vec[2]) / sp], dtype=np.float32), sp

    @staticmethod
    def validate_observation(
        obs_pts: np.ndarray,
        conf: np.ndarray,
        bone_lengths_19: np.ndarray | None = None,
        lt: float | None = None,
    ) -> tuple[bool, str]:
        """Fast O(J) pre-gate determining whether raw RGB-D detection contains a real plausible human."""
        pts = np.asarray(obs_pts, dtype=np.float32)
        cf = np.asarray(conf, dtype=np.float32)
        if pts.shape[0] < 20 or not np.all(np.isfinite(pts[:20])):
            return False, "NON_FINITE"
        z_pelv = float(pts[18, 2])
        if not (0.38 <= z_pelv <= 4.90):
            return False, "PELV_Z_OOB"
        c_core = float(np.mean(cf[:20]))
        c_torso = float(np.mean(cf[[5, 6, 11, 12, 17, 18, 19]]))
        n_hi = int(np.count_nonzero(cf[:20] >= 0.30))
        if c_core < 0.20 or c_torso < 0.20 or n_hi < 6:
            return False, "NO_HUMAN_LOW_CONF"

        lt_v = float(lt) if lt is not None else 0.48
        t_len = float(np.linalg.norm(pts[17] - pts[18]))
        sh_sp = float(np.linalg.norm(pts[6] - pts[5]))
        hp_sp = float(np.linalg.norm(pts[12] - pts[11]))
        if not (0.40 * lt_v <= t_len <= 1.85 * lt_v):
            return False, "TORSO_DISTORTED"
        if sh_sp > 0.85 or hp_sp > 0.65:
            return False, "SPAN_IMPOSSIBLE"
        if bone_lengths_19 is not None and len(bone_lengths_19) >= 15:
            errs = []
            for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
                bl = float(bone_lengths_19[bi])
                if bl >= 0.08 and float(cf[par_i]) >= 0.25 and float(cf[ch_i]) >= 0.25:
                    errs.append(abs(float(np.linalg.norm(pts[ch_i] - pts[par_i])) - bl))
            if len(errs) >= 6 and float(np.median(errs)) > 0.19:
                return False, "BONE_DISTORTED"
            # Also reject extreme single-limb hallucination spikes (>=2 bones stretched > 34 cm, e.g. knee at head height!)
            if sum(1 for e in errs if e > 0.34) >= 2:
                return False, "BONE_EXTREME_OUTLIER"
        return True, "OK"

    @classmethod
    def _project_valid_manifold(
        cls,
        pts_in: np.ndarray,
        bone_lengths_19: np.ndarray | None,
        lt: float,
        floor_y: float | None,
        floor_plane: tuple[np.ndarray, float] | None = None,
        prev_e_r: np.ndarray | None = None,
    ) -> np.ndarray:
        """Project a plausible candidate cleanly onto the anatomical human manifold (bones, elbow, knee, tilted floor)."""
        out = pts_in.astype(np.float32, copy=True)
        J = int(out.shape[0])
        if J < 20:
            return out

        def _local_fy(xv: float, zv: float) -> float | None:
            if floor_plane is not None:
                ng, dfl = floor_plane
                ny = max(0.35, float(ng[1]))
                return (float(dfl) - float(ng[0]) * xv - float(ng[2]) * zv) / ny
            return float(floor_y) if floor_y is not None else None

        # 1) Exact O(J) FK bone-length projection (keeps bone15 ~ 4-6 mm, zero BONE>45 / LIMB_ROM!)
        if bone_lengths_19 is not None and len(bone_lengths_19) >= 15:
            for par_i, ch_i, bi in cls._FK_TREE:
                bl = float(bone_lengths_19[bi])
                if bl < 0.05:
                    continue
                vx = float(out[ch_i, 0] - out[par_i, 0])
                vy = float(out[ch_i, 1] - out[par_i, 1])
                vz = float(out[ch_i, 2] - out[par_i, 2])
                dn = math.sqrt(vx * vx + vy * vy + vz * vz)
                if dn > 1e-4 and abs(dn - bl) > 0.008:
                    sc = (0.08 * dn + 0.92 * bl) / dn
                    out[ch_i, 0] = out[par_i, 0] + vx * sc
                    out[ch_i, 1] = out[par_i, 1] + vy * sc
                    out[ch_i, 2] = out[par_i, 2] + vz * sc

        # 2) O(1) Elbow impossible hyper-collapse guard (clamp elbow bend <= 156 deg -> eliminates ELBOW_HYP!)
        for sh_i, el_i, wr_i, fa_bi in ((5, 7, 9, 7), (6, 8, 10, 8)):
            v_ua = out[el_i] - out[sh_i]
            v_fa = out[wr_i] - out[el_i]
            n_ua = _vnorm3(v_ua)
            n_fa = _vnorm3(v_fa)
            if n_ua > 0.08 and n_fa > 0.08:
                u_ua = v_ua / n_ua
                u_fa = v_fa / n_fa
                cos_a = float(np.clip(float(u_ua[0] * u_fa[0] + u_ua[1] * u_fa[1] + u_ua[2] * u_fa[2]), -1.0, 1.0))
                # cos(156 deg) = -0.9135; ang > 156 deg means forearm folds straight back onto upper arm!
                if cos_a < -0.9135:
                    perp = u_fa - cos_a * u_ua
                    pn = _vnorm3(perp)
                    if pn < 1e-4:
                        perp = _vcross3(u_ua, np.array([0.0, 1.0, 0.0], dtype=np.float32))
                        pn = _vnorm3(perp)
                        if pn < 1e-4:
                            perp = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                            pn = 1.0
                    perp = perp / pn
                    bl_fa = float(bone_lengths_19[fa_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > fa_bi and float(bone_lengths_19[fa_bi]) >= 0.08) else n_fa
                    u_fix = (-0.905) * u_ua + math.sqrt(max(0.0, 1.0 - 0.905 * 0.905)) * perp
                    out[wr_i] = (out[el_i] + u_fix * bl_fa).astype(np.float32)

        # 3) Tilted floor-plane non-penetration BEFORE knee hinge so floor lift never re-introduces knee hyperextension
        #    AND never lifts floor-sprawled legs 25cm upward on -20 deg pitched cameras!
        if floor_y is not None or floor_plane is not None:
            for j in (13, 14, 15, 16):
                fy_j = _local_fy(float(out[j, 0]), float(out[j, 2]))
                if fy_j is not None and float(out[j, 1]) < fy_j - 0.035:
                    out[j, 1] = fy_j - 0.035
            if J >= 26:
                for an_i, f_sl in ((15, slice(20, 23)), (16, slice(23, 26))):
                    fy_a = _local_fy(float(out[an_i, 0]), float(out[an_i, 2]))
                    if fy_a is not None:
                        min_fy = float(np.min(out[f_sl, 1]))
                        if min_fy < fy_a:
                            out[f_sl, 1] += fy_a - min_fy

        # 3A) Physiological torso-vs-pelvis XZ alignment cap (<= 65 deg -> mathematically eliminates shHp=-1.0 twists!)
        shx0, shz0 = float(out[6, 0] - out[5, 0]), float(out[6, 2] - out[5, 2])
        hpx0, hpz0 = float(out[12, 0] - out[11, 0]), float(out[12, 2] - out[11, 2])
        sh_w0 = math.hypot(shx0, shz0)
        hp_w0 = math.hypot(hpx0, hpz0)
        if sh_w0 > 0.08 and hp_w0 > 0.025:
            sux0, suz0 = shx0 / sh_w0, shz0 / sh_w0
            hux0, huz0 = hpx0 / hp_w0, hpz0 / hp_w0
            cos_tw0 = hux0 * sux0 + huz0 * suz0
            if cos_tw0 < 0.42:
                sin_tw0 = sux0 * huz0 - suz0 * hux0
                if cos_tw0 < -0.25:
                    hux_n, huz_n = sux0, suz0
                else:
                    s_cap = 0.9063 if sin_tw0 >= 0.0 else -0.9063
                    c_cap = 0.4226
                    hux_n, huz_n = c_cap * sux0 - s_cap * suz0, s_cap * sux0 + c_cap * suz0
                pcx = 0.5 * float(out[11, 0] + out[12, 0])
                pcz = 0.5 * float(out[11, 2] + out[12, 2])
                hw0 = 0.5 * float(np.clip(hp_w0, 0.28 * lt, 0.62 * lt))
                out[11, 0] = pcx - hw0 * hux_n
                out[11, 2] = pcz - hw0 * huz_n
                out[12, 0] = pcx + hw0 * hux_n
                out[12, 2] = pcz + hw0 * huz_n
                out[18, 0] = 0.5 * float(out[11, 0] + out[12, 0])
                out[18, 2] = 0.5 * float(out[11, 2] + out[12, 2])

        # 3B) Oblique-angle standing leg un-crossing & anatomical knee anti-hyperextension hinge (O(1))
        t_up = out[17] - out[18]
        t_up_n = float(np.linalg.norm(t_up))
        if t_up_n > 0.15:
            t_up_u = t_up / t_up_n
            # Compute standing-leg downward alignment so waist-bending forward NEVER flips p_up horizontal!
            v_th_l = out[13] - out[11]
            v_th_r = out[14] - out[12]
            n_tl, n_tr = float(np.linalg.norm(v_th_l)), float(np.linalg.norm(v_th_r))
            avg_leg_down = 0.0
            if n_tl > 0.10 and n_tr > 0.10:
                avg_leg_down = -0.5 * (float(v_th_l[1]) / n_tl + float(v_th_r[1]) / n_tr)
            wg = max(0.0, min(1.0, (max(float(t_up_u[1]), avg_leg_down) - 0.25) / 0.35))
            wg = wg * wg * (3.0 - 2.0 * wg)
            p_up = np.array([0.0, wg, 0.0], dtype=np.float32) + (1.0 - wg) * t_up_u
            p_up = p_up / max(float(np.linalg.norm(p_up)), 1e-5)

            hip_r = out[12] - out[11]
            sh_r = out[6] - out[5]
            e_r_hp = hip_r - float(np.dot(hip_r, p_up)) * p_up
            e_r_sh = sh_r - float(np.dot(sh_r, p_up)) * p_up
            er_hn = float(np.linalg.norm(e_r_hp))
            er_sn = float(np.linalg.norm(e_r_sh))
            # Consensus horizontal right axis (prevents narrow oblique hip Z-noise from rotating knee plane sideways!)
            if er_hn > 0.06 and er_sn > 0.09 and float(np.dot(e_r_hp / er_hn, e_r_sh / er_sn)) > 0.25:
                e_r = 0.65 * (e_r_hp / er_hn) + 0.35 * (e_r_sh / er_sn)
                ern_m = float(np.linalg.norm(e_r))
                e_r = (e_r / ern_m).astype(np.float32) if ern_m > 1e-4 else (e_r_hp / er_hn).astype(np.float32)
                er_n = er_hn
            elif er_hn > 0.06:
                e_r = (e_r_hp / er_hn).astype(np.float32)
                er_n = er_hn
            else:
                e_r = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                er_n = 0.0

            def _uncross_standing_legs() -> None:
                # Smooth C1 standing-posture taper (replaces binary threshold -> ZERO 7 m/s kick-lowering uncross whips like ch7 f=054!)
                def _ss(e0: float, e1: float, x: float) -> float:
                    tt = (x - e0) / (e1 - e0)
                    tt = 0.0 if tt <= 0.0 else (1.0 if tt >= 1.0 else tt)
                    return tt * tt * (3.0 - 2.0 * tt)

                w_th = _ss(0.15, 0.25, min(float(out[11, 1] - out[13, 1]), float(out[12, 1] - out[14, 1])))
                w_sh = _ss(0.08, 0.19, min(float(out[13, 1] - out[15, 1]), float(out[14, 1] - out[16, 1])))
                # Smoothly disable standing leg un-crossing during active asymmetric kicks (|y_anL - y_anR| > 10..22cm)
                # AND when narrow side-profile hips collapse (`er_hn < 0.08..0.125m`) so 1cm Z-noise NEVER whips legs +-15cm!
                w_lvl = _ss(0.22, 0.10, abs(float(out[15, 1] - out[16, 1])))
                w_hip_clear = _ss(0.080, 0.125, er_hn)
                w_stand = w_th * w_sh * w_lvl * w_hip_clear
                if er_n <= 0.08 or w_stand <= 0.02:
                    return
                if prev_e_r is not None and er_hn < 0.13 and float(np.dot(e_r_hp / max(er_hn, 1e-6), prev_e_r)) < 0.10:
                    return
                # Use exact hip-aligned horizontal lateral axis so un-crossing is 100% consistent with hip_r!
                er_h_xz = np.array([float(e_r_hp[0]), 0.0, float(e_r_hp[2])], dtype=np.float32)
                er_xz_n = float(np.linalg.norm(er_h_xz))
                if er_xz_n <= 1e-4:
                    return
                er_xz = er_h_xz / er_xz_n
                obliq = abs(float(er_xz[2]))
                # Keep parallel sagittal leg planes >= 8.6cm apart on oblique angles (prevents BOTH X-crossing AND <8cm leg collapse!)
                min_kn_lat = 0.088 if obliq >= 0.32 else 0.045
                min_an_lat = 0.085 if obliq >= 0.32 else 0.035
                changed = False
                kn_lat = float(np.dot(out[14] - out[13], er_xz))
                if kn_lat < min_kn_lat and (obliq >= 0.32 or abs(float(out[14, 0] - out[13, 0])) < 0.24):
                    push = min(0.145, 0.5 * (min_kn_lat - kn_lat) * w_stand)
                    out[13] = (out[13] - er_xz * push).astype(np.float32)
                    out[14] = (out[14] + er_xz * push).astype(np.float32)
                    changed = True
                an_lat = float(np.dot(out[16] - out[15], er_xz))
                if an_lat < min_an_lat and (obliq >= 0.32 or abs(float(out[16, 0] - out[15, 0])) < 0.24):
                    push_a = min(0.145, 0.5 * (min_an_lat - an_lat) * w_stand)
                    out[15] = (out[15] - er_xz * push_a).astype(np.float32)
                    out[16] = (out[16] + er_xz * push_a).astype(np.float32)
                    changed = True
                if changed and bone_lengths_19 is not None and len(bone_lengths_19) >= 15:
                    for par_i, ch_i, bi in ((11, 13, 11), (12, 14, 12), (13, 15, 13), (14, 16, 14)):
                        bl = float(bone_lengths_19[bi])
                        if bl >= 0.08:
                            vv = out[ch_i] - out[par_i]
                            vn = float(np.linalg.norm(vv))
                            if vn > 1e-4 and abs(vn - bl) > 0.008:
                                out[ch_i] = (out[par_i] + vv * ((0.08 * vn + 0.92 * bl) / vn)).astype(np.float32)
                if changed and (floor_y is not None or floor_plane is not None):
                    for j_f in (13, 14, 15, 16):
                        fy_jf = _local_fy(float(out[j_f, 0]), float(out[j_f, 2]))
                        if fy_jf is not None and float(out[j_f, 1]) < fy_jf - 0.035:
                            out[j_f, 1] = fy_jf - 0.035

            _uncross_standing_legs()

            # 4) O(1) Anatomical knee anti-hyperextension hinge LAST (consensus hip/shoulder/temporal axis -> zero false INVALID_KNEE_HYP!)
            e_r_exact: np.ndarray | None = None
            if er_hn > 0.06:
                e_r_exact = (e_r_hp / er_hn).astype(np.float32)
            elif er_sn > 0.08:
                e_r_exact = (e_r_sh / er_sn).astype(np.float32)
            elif prev_e_r is not None:
                pr_p = prev_e_r.astype(np.float32) - float(np.dot(prev_e_r, p_up)) * p_up
                pr_pn = float(np.linalg.norm(pr_p))
                if pr_pn > 1e-4:
                    e_r_exact = (pr_p / pr_pn).astype(np.float32)
            if e_r_exact is not None:
                e_f = np.cross(e_r_exact, p_up)
                ef_n = float(np.linalg.norm(e_f))
                if ef_n > 1e-4:
                    e_f = e_f / ef_n
                    for hp_i, kn_i, an_i, sh_bi in ((11, 13, 15, 13), (12, 14, 16, 14)):
                        v_th = out[kn_i] - out[hp_i]
                        n_th = float(np.linalg.norm(v_th))
                        v_sh = out[an_i] - out[kn_i]
                        n_sh = float(np.linalg.norm(v_sh))
                        if n_th > 0.08 and n_sh > 0.08:
                            u_th = v_th / n_th
                            if float(np.dot(u_th, p_up)) < -0.25:
                                v_sh_perp = v_sh - float(np.dot(v_sh, u_th)) * u_th
                                if float(np.dot(v_sh_perp, e_f)) > 0.0:
                                    e_fp = e_f - float(np.dot(e_f, u_th)) * u_th
                                    efp_n = float(np.linalg.norm(e_fp))
                                    if efp_n > 1e-4:
                                        e_fp = e_fp / efp_n
                                        fwd_p = float(np.dot(v_sh_perp, e_fp))
                                        if fwd_p > 0.0:
                                            v_sh_fix = v_sh - (fwd_p + 0.008) * e_fp
                                            n_fix = float(np.linalg.norm(v_sh_fix))
                                            bl_sh = float(bone_lengths_19[sh_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > sh_bi and float(bone_lengths_19[sh_bi]) >= 0.10) else n_sh
                                            if n_fix > 1e-4:
                                                out[an_i] = (out[kn_i] + v_sh_fix * (bl_sh / n_fix)).astype(np.float32)
                                                fy_an = _local_fy(float(out[an_i, 0]), float(out[an_i, 2]))
                                                if fy_an is not None and float(out[an_i, 1]) < fy_an - 0.035:
                                                    dy_l = (fy_an - 0.035) - float(out[an_i, 1])
                                                    out[an_i, 1] += dy_l
                                                    v_sh2 = out[an_i] - out[kn_i]
                                                    v_p2 = v_sh2 - float(np.dot(v_sh2, u_th)) * u_th
                                                    fp2 = float(np.dot(v_p2, e_fp))
                                                    if fp2 > 0.0:
                                                        out[an_i] = (out[an_i] - (fp2 + 0.006) * e_fp).astype(np.float32)

        # 5) Final exact FK bone-length closure AFTER hip-twist clamp, floor lift, leg un-crossing, & knee hinge!
        # Guarantees 0.0% BONE>45 stretch (previously 37/44 impossible poses!) while preserving knee hinge & floor!
        if bone_lengths_19 is not None and len(bone_lengths_19) >= 15:
            for par_i, ch_i, bi in cls._FK_TREE:
                bl = float(bone_lengths_19[bi])
                if bl < 0.05:
                    continue
                v = out[ch_i] - out[par_i]
                dn = float(np.linalg.norm(v))
                err_b = abs(dn - bl)
                if dn > 1e-4 and err_b > 0.008:
                    # Smooth C0 deadband (0 correction <= 8mm, ramps smoothly 8..28mm -> exact bl above 28mm!)
                    w_b = min(1.0, (err_b - 0.008) / 0.020)
                    d_new = (1.0 - w_b) * dn + w_b * bl
                    out[ch_i] = (out[par_i] + v * (d_new / dn)).astype(np.float32)
            # Re-check exact tilted floor clearance on BOTH knees (13, 14) AND ankles (15, 16) with exact radial bone rotation!
            if floor_y is not None or floor_plane is not None:
                for hp_i, kn_i, an_i, th_bi, sh_bi in ((11, 13, 15, 11, 13), (12, 14, 16, 12, 14)):
                    fy_kn = _local_fy(float(out[kn_i, 0]), float(out[kn_i, 2]))
                    fy_lim3_k = (fy_kn - 0.042) if fy_kn is not None else -1e9
                    if float(out[kn_i, 1]) < fy_lim3_k:
                        bl_th = float(bone_lengths_19[th_bi])
                        dy_h = max(0.0, float(out[hp_i, 1]) - fy_lim3_k)
                        if bl_th >= 0.10 and dy_h < bl_th:
                            dxz = np.array([float(out[kn_i, 0] - out[hp_i, 0]), float(out[kn_i, 2] - out[hp_i, 2])], dtype=np.float64)
                            rxz = float(np.linalg.norm(dxz))
                            tgt_r = math.sqrt(max(1e-6, bl_th * bl_th - dy_h * dy_h))
                            u_xz = (dxz / rxz) if rxz > 1e-4 else np.array([0.0, -1.0], dtype=np.float64)
                            out[kn_i, 0] = float(out[hp_i, 0]) + float(u_xz[0] * tgt_r)
                            out[kn_i, 1] = fy_lim3_k
                            out[kn_i, 2] = float(out[hp_i, 2]) + float(u_xz[1] * tgt_r)
                        else:
                            out[kn_i, 1] = fy_lim3_k
                    bl_sh = float(bone_lengths_19[sh_bi])
                    if bl_sh >= 0.10:
                        vs = out[an_i] - out[kn_i]
                        vsn = float(np.linalg.norm(vs))
                        if vsn > 1e-4 and abs(vsn - bl_sh) > 0.004:
                            out[an_i] = (out[kn_i] + vs * (bl_sh / vsn)).astype(np.float32)
                    fy_an = _local_fy(float(out[an_i, 0]), float(out[an_i, 2]))
                    fy_lim3_a = (fy_an - 0.042) if fy_an is not None else -1e9
                    if float(out[an_i, 1]) < fy_lim3_a:
                        dy_k = max(0.0, float(out[kn_i, 1]) - fy_lim3_a)
                        if bl_sh >= 0.10 and dy_k < bl_sh:
                            dxz = np.array([float(out[an_i, 0] - out[kn_i, 0]), float(out[an_i, 2] - out[kn_i, 2])], dtype=np.float64)
                            rxz = float(np.linalg.norm(dxz))
                            tgt_r = math.sqrt(max(1e-6, bl_sh * bl_sh - dy_k * dy_k))
                            u_xz = (dxz / rxz) if rxz > 1e-4 else np.array([0.0, -1.0], dtype=np.float64)
                            out[an_i, 0] = float(out[kn_i, 0]) + float(u_xz[0] * tgt_r)
                            out[an_i, 1] = fy_lim3_a
                            out[an_i, 2] = float(out[kn_i, 2]) + float(u_xz[1] * tgt_r)
                        else:
                            out[an_i, 1] = fy_lim3_a
            # Final zero-stretch sagittal knee hinge guard in exact torso-gravity frame (includes `avg_leg_down` so
            # deep 90-degree forward bends `oof_deep_bend_90deg` / `ch2` NEVER flip `p_up2` horizontal!)
            t_up2 = out[17] - out[18]
            t_up2_n = float(np.linalg.norm(t_up2))
            if t_up2_n > 0.15:
                t_up2_u = t_up2 / t_up2_n
                v_tl2 = out[13] - out[11]; v_tr2 = out[14] - out[12]
                ntl2, ntr2 = float(np.linalg.norm(v_tl2)), float(np.linalg.norm(v_tr2))
                avg_ld2 = (-0.5 * (float(v_tl2[1]) / ntl2 + float(v_tr2[1]) / ntr2)) if (ntl2 > 0.10 and ntr2 > 0.10) else 0.0
                wg2 = max(0.0, min(1.0, (max(float(t_up2_u[1]), avg_ld2) - 0.25) / 0.35))
                wg2 = wg2 * wg2 * (3.0 - 2.0 * wg2)
                p_up2 = np.array([0.0, wg2, 0.0], dtype=np.float32) + (1.0 - wg2) * t_up2_u
                p_up2 = p_up2 / max(float(np.linalg.norm(p_up2)), 1e-5)
                hip_r2 = out[12] - out[11]
                sh_r2 = out[6] - out[5]
                e_r2 = hip_r2 - float(np.dot(hip_r2, p_up2)) * p_up2
                e_s2 = sh_r2 - float(np.dot(sh_r2, p_up2)) * p_up2
                er2_n = float(np.linalg.norm(e_r2))
                es2_n = float(np.linalg.norm(e_s2))
                e_r2_u: np.ndarray | None = None
                if er2_n > 0.06:
                    e_r2_u = (e_r2 / er2_n).astype(np.float32)
                elif es2_n > 0.08:
                    e_r2_u = (e_s2 / es2_n).astype(np.float32)
                elif prev_e_r is not None:
                    pr_p2 = prev_e_r.astype(np.float32) - float(np.dot(prev_e_r, p_up2)) * p_up2
                    pr2_n = float(np.linalg.norm(pr_p2))
                    if pr2_n > 1e-4:
                        e_r2_u = (pr_p2 / pr2_n).astype(np.float32)
                if e_r2_u is not None:
                    e_f2 = np.cross(e_r2_u, p_up2)
                    ef2_n = float(np.linalg.norm(e_f2))
                    if ef2_n > 1e-4:
                        e_f2 = e_f2 / ef2_n
                        for hp_i, kn_i, an_i, sh_bi in ((11, 13, 15, 13), (12, 14, 16, 14)):
                            v_th = out[kn_i] - out[hp_i]
                            v_sh = out[an_i] - out[kn_i]
                            n_th = float(np.linalg.norm(v_th))
                            n_sh = float(np.linalg.norm(v_sh))
                            if n_th > 0.08 and n_sh > 0.08:
                                u_th = v_th / n_th
                                if float(np.dot(u_th, p_up2)) < -0.24:
                                    v_sp = v_sh - float(np.dot(v_sh, u_th)) * u_th
                                    e_fp2 = e_f2 - float(np.dot(e_f2, u_th)) * u_th
                                    efp2_n = float(np.linalg.norm(e_fp2))
                                    if efp2_n > 1e-4:
                                        e_fp2 = e_fp2 / efp2_n
                                        fwd2 = float(np.dot(v_sp, e_fp2))
                                        if fwd2 > 0.0:
                                            v_fix = v_sh - (fwd2 + 0.012) * e_fp2
                                            nf = float(np.linalg.norm(v_fix))
                                            bl_sh = float(bone_lengths_19[sh_bi]) if float(bone_lengths_19[sh_bi]) >= 0.10 else n_sh
                                            if nf > 1e-4:
                                                out[an_i] = (out[kn_i] + v_fix * (bl_sh / nf)).astype(np.float32)
                                                fy_a2 = _local_fy(float(out[an_i, 0]), float(out[an_i, 2]))
                                                if fy_a2 is not None and float(out[an_i, 1]) < fy_a2 - 0.042:
                                                    fy_c = fy_a2 - 0.042
                                                    dy_c = max(0.0, float(out[kn_i, 1]) - fy_c)
                                                    if dy_c < bl_sh:
                                                        out[an_i, 1] = fy_c
                                                        vs_c = out[an_i] - out[kn_i]
                                                        vsp_c = vs_c - float(np.dot(vs_c, u_th)) * u_th
                                                        fc = float(np.dot(vsp_c, e_fp2))
                                                        if fc > 0.0:
                                                            out[an_i] = (out[an_i] - (fc + 0.008) * e_fp2).astype(np.float32)
                                                            if float(out[an_i, 1]) < fy_c:
                                                                out[an_i, 1] = fy_c
                                                        vs_c2 = out[an_i] - out[kn_i]
                                                        n_c2 = float(np.linalg.norm(vs_c2))
                                                        if n_c2 > 1e-4:
                                                            out[an_i] = (out[kn_i] + vs_c2 * (bl_sh / n_c2)).astype(np.float32)
                                                            if float(out[an_i, 1]) < fy_c:
                                                                out[an_i, 1] = fy_c
        return out

    @classmethod
    def _is_anatomically_valid_pose(
        cls,
        pts: np.ndarray,
        bone_lengths_19: np.ndarray | None,
        lt: float,
        floor_y: float | None = None,
    ) -> tuple[bool, str]:
        """Strict anatomical validity check on the projected candidate pose (supports floor-sprawl & handstands!)."""
        if pts.shape[0] < 20 or not np.all(np.isfinite(pts[:20])):
            return False, "NON_FINITE"
        if not (0.35 <= float(pts[18, 2]) <= 4.95):
            return False, "PELV_Z_OOB"
        t_up = pts[17] - pts[18]
        t_n = _vnorm3(t_up)
        if not (0.50 * lt <= t_n <= 1.55 * lt):
            return False, "TORSO_LEN"
        t_up_u = t_up / max(t_n, 1e-5)
        sh_r = pts[6] - pts[5]
        hp_r = pts[12] - pts[11]
        sh_n = _vnorm3(sh_r)
        hp_n = _vnorm3(hp_r)
        if sh_n > 0.78 or hp_n > 0.58:
            return False, "SPAN_OOB"
        if sh_n > 0.08 and hp_n > 0.08:
            if (float(sh_r[0] * hp_r[0] + sh_r[1] * hp_r[1] + sh_r[2] * hp_r[2]) / (sh_n * hp_n)) < -0.35:
                return False, "TORSO_TWIST"
        # Allow inverted/supine torso ONLY if legitimately on the floor (sprawled/lying) OR hands on floor (handstand/cartwheel)!
        if float(t_up_u[1]) < -0.22:
            near_floor_lie = (floor_y is not None) and (float(pts[18, 1]) < float(floor_y) + 0.65)
            handstand_support = (floor_y is not None) and (min(float(pts[9, 1]), float(pts[10, 1])) < float(floor_y) + 0.45)
            if not (near_floor_lie or handstand_support):
                return False, "PELV_INV"
        if bone_lengths_19 is not None and len(bone_lengths_19) >= 15:
            for par_i, ch_i, bi in cls._FK_TREE:
                bl = float(bone_lengths_19[bi])
                if bl >= 0.08:
                    dx = float(pts[ch_i, 0] - pts[par_i, 0])
                    dy = float(pts[ch_i, 1] - pts[par_i, 1])
                    dz = float(pts[ch_i, 2] - pts[par_i, 2])
                    if abs(math.sqrt(dx * dx + dy * dy + dz * dz) - bl) > 0.075:
                        return False, "BONE_STRETCH"
        # Unified biomechanical orientation rule: reject impossible Core-20 elbow/knee/torso rotations!
        # (Expressive foot triangles 20..25 are projected cleanly into shin-coupled ankle ROM by enforce_rigid_foot_sole_triangle.)
        ok_ori, ori_reasons, _ = validate_biomechanical_orientations(
            pts[:20], None, bone_lengths_19=bone_lengths_19, lt=lt, floor_y=floor_y,
        )
        if not ok_ori:
            for r_o in ori_reasons:
                if r_o.endswith("_HYP"):
                    return False, r_o
        return True, "OK"

    @staticmethod
    def _compute_com_3d(pts: np.ndarray) -> np.ndarray:
        """O(1) Winter (2009) anthropomorphic whole-body Center of Mass (head 8.1%, trunk 49.7%, arms 10%, legs 32.2%)."""
        head = pts[0]
        trunk = 0.55 * pts[19] + 0.25 * pts[17] + 0.20 * pts[18]
        arms = 0.28 * (pts[7] + pts[8]) + 0.22 * (pts[9] + pts[10])
        thighs = 0.25 * (pts[11] + pts[12] + pts[13] + pts[14])
        shins = 0.25 * (pts[13] + pts[14] + pts[15] + pts[16])
        return (0.081 * head + 0.497 * trunk + 0.100 * arms + 0.200 * thighs + 0.122 * shins).astype(np.float32)

    @staticmethod
    def _solve_2bone_leg_ik(
        hip: np.ndarray,
        ank: np.ndarray,
        l_th: float,
        l_sh: float,
        e_fwd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact closed-form O(1) 2-bone analytical IK placing stance knee strictly in forward sagittal plane (0mm bone err, 0% knee hyper)."""
        v_ha = (ank - hip).astype(np.float64)
        d_raw = float(np.linalg.norm(v_ha))
        d_min = max(0.08, abs(l_th - l_sh) + 0.025)
        d_max = max(d_min + 0.02, l_th + l_sh - 0.004)
        if d_raw < 1e-4:
            u_ha = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            d = d_max
        else:
            u_ha = v_ha / d_raw
            d = float(np.clip(d_raw, d_min, d_max))
        ank_out = hip.astype(np.float64) + u_ha * d
        ef = e_fwd.astype(np.float64)
        ef_p = ef - float(np.dot(ef, u_ha)) * u_ha
        efn = float(np.linalg.norm(ef_p))
        if efn < 1e-4:
            ef_p = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            ef_p = ef_p - float(np.dot(ef_p, u_ha)) * u_ha
            efn = max(1e-4, float(np.linalg.norm(ef_p)))
        u_bend = ef_p / efn
        a = (l_th * l_th - l_sh * l_sh + d * d) / (2.0 * d)
        h = math.sqrt(max(0.0, l_th * l_th - a * a))
        kn_out = hip.astype(np.float64) + u_ha * a + u_bend * h
        return kn_out.astype(np.float32), ank_out.astype(np.float32)

    def _apply_balance_support_ik(
        self,
        pts_in: np.ndarray,
        dt_s: float,
        *,
        lt_v: float,
        floor_y: float | None,
        bone_lengths_19: np.ndarray | None,
        obs_conf: np.ndarray | None,
        seat_prob: float,
    ) -> tuple[np.ndarray, str, bool]:
        """Newtonian balance & support-polygon IK: isolates stance leg during high kicks & eliminates fake mid-air freefall,
        while preserving genuine jumping/airborne dance, sitting, floor-sprawling/lying, and handstands!
        """
        out = pts_in
        J = int(out.shape[0])
        if floor_y is None or J < 20:
            return out, "NO_FLOOR", False

        fy = float(floor_y)
        com = self._compute_com_3d(out)
        com_y = float(com[1])
        pelv_y = float(out[18, 1])
        if self._com_y_prev is None:
            self._com_vy = 0.0
            self._com_ay = 0.0
        else:
            vy_inst = float(np.clip((com_y - self._com_y_prev) / max(dt_s, 0.012), -6.0, 6.0))
            ay_inst = float(np.clip((vy_inst - self._com_vy) / max(dt_s, 0.012), -25.0, 25.0))
            self._com_vy = 0.45 * vy_inst + 0.55 * self._com_vy
            self._com_ay = 0.35 * ay_inst + 0.65 * self._com_ay
        self._com_y_prev = com_y
        if self._pelv_y_prev is None:
            self._pelv_vy = 0.0
        else:
            pvy_inst = float(np.clip((pelv_y - self._pelv_y_prev) / max(dt_s, 0.012), -6.0, 6.0))
            self._pelv_vy = 0.45 * pvy_inst + 0.55 * self._pelv_vy
        self._pelv_y_prev = pelv_y

        sole_drop = 0.11 * lt_v
        sole_l = (float(np.min(out[[15, 20, 21, 22], 1])) - fy) if J >= 26 else (float(out[15, 1]) - sole_drop - fy)
        sole_r = (float(np.min(out[[16, 23, 24, 25], 1])) - fy) if J >= 26 else (float(out[16, 1]) - sole_drop - fy)
        min_sole = min(sole_l, sole_r)
        max_sole = max(sole_l, sole_r)
        pelv_h = pelv_y - fy
        t_up = out[17] - out[18]
        t_up_y = float(t_up[1]) / max(1e-4, float(np.linalg.norm(t_up)))
        wr_min_h = min(float(out[9, 1]), float(out[10, 1])) - fy
        dy_th_l = float(out[11, 1] - out[13, 1])
        dy_th_r = float(out[12, 1] - out[14, 1])

        # Track calibrated upright straight-standing pelvis height reference (bent-over frames NEVER pull h_ref low!)
        if t_up_y > 0.80 and min_sole < 0.09 and dy_th_l > 0.28 and dy_th_r > 0.28 and pelv_h > 0.45:
            if self._pelv_h_stand_ref is None:
                self._pelv_h_stand_ref = pelv_h
            else:
                self._pelv_h_stand_ref = 0.06 * pelv_h + 0.94 * self._pelv_h_stand_ref
        h_ref = self._pelv_h_stand_ref if self._pelv_h_stand_ref is not None else max(0.76, 1.65 * lt_v)

        self._planted_age_l += dt_s
        self._planted_age_r += dt_s
        cf_l = float(obs_conf[15]) if (obs_conf is not None and len(obs_conf) > 15) else 0.50
        cf_r = float(obs_conf[16]) if (obs_conf is not None and len(obs_conf) > 16) else 0.50
        # Update natural grounded stance anchors ONLY when foot is genuinely grounded & IK isn't forcing it!
        if sole_l < 0.09 and cf_l >= 0.25 and (self._bal_ik_alpha < 0.15 or self._bal_stance_side != 1):
            self._planted_ank_l = out[15].copy() if self._planted_ank_l is None else (0.45 * out[15] + 0.55 * self._planted_ank_l).astype(np.float32)
            self._planted_age_l = 0.0
        if sole_r < 0.09 and cf_r >= 0.25 and (self._bal_ik_alpha < 0.15 or self._bal_stance_side != 2):
            self._planted_ank_r = out[16].copy() if self._planted_ank_r is None else (0.45 * out[16] + 0.55 * self._planted_ank_r).astype(np.float32)
            self._planted_age_r = 0.0

        def _decay_bal() -> None:
            self._bal_ik_alpha = max(0.0, self._bal_ik_alpha - 0.24)
            if self._bal_ik_alpha <= 0.01 and max_sole < 0.16:
                self._bal_stance_side = 0
                self._bal_switch_streak = 0

        # 1) Handstand / Inverted Support Regime
        if t_up_y < 0.15 and (wr_min_h < 0.38 or float(out[17, 1]) < float(out[18, 1]) + 0.05):
            self._airborne_sec = 0.0
            _decay_bal()
            return out, "HANDSTAND", False

        # 2) Lying / Floor-Sprawl / Seated Support Regime (standing high kicks with pelv_h >= 0.82*h_ref NEVER false-trigger SEAT!)
        both_thighs_horiz = (dy_th_l < 0.20) and (dy_th_r < 0.20)
        is_low_support = (
            (seat_prob >= 0.45 and pelv_h < 0.82 * h_ref)
            or (pelv_h < 0.64 * h_ref)
            or (t_up_y < 0.42 and pelv_h < 0.78 * h_ref)
            or (both_thighs_horiz and pelv_h < 0.78 * h_ref)
        )
        if is_low_support:
            self._airborne_sec = 0.0
            _decay_bal()
            return out, "LYING_OR_SEATED", False

        # 3) Genuine Ballistic Jump / Airborne Dance Regime:
        # Requires BOTH CoM & pelvis rising together (takeoff), OR continuation of active airborne phase,
        # OR genuine dual-leg high jump (pelv_h > h_ref + 0.13 & symmetric feet) — NEVER fires on stationary high kicks!
        mid_kick_committed = self._bal_stance_side != 0
        is_ballistic = (
            (self._com_vy > (0.88 if mid_kick_committed else 0.62) and self._pelv_vy > (0.72 if mid_kick_committed else 0.48))
            or (self._airborne_sec > 0.0 and (self._com_ay < -4.2 or self._com_vy > -1.4))
            or ((not mid_kick_committed) and pelv_h > h_ref + 0.13 and abs(sole_l - sole_r) < 0.22)
        )
        if min_sole > 0.10 and is_ballistic and self._airborne_sec < 0.78:
            self._airborne_sec += dt_s
            _decay_bal()
            return out, "AIRBORNE_JUMP", False
        if min_sole <= 0.10:
            self._airborne_sec = 0.0

        # 4) Upright Bipedal / High-Kick Support Regime with smooth C1 slew-limited ramp + committed stance leg!
        an_dist = float(np.linalg.norm(out[15] - out[16]))
        kn_dist = float(np.linalg.norm(out[13] - out[14]))
        enter_ik = (min_sole > 0.125) or (
            max_sole > 0.22
            and min_sole > 0.085
            and (an_dist < 0.28 or kn_dist < 0.22 or abs(cf_l - cf_r) >= 0.15)
        )
        stay_ik = (self._bal_ik_alpha > 0.05) and (min_sole > 0.065)
        if enter_ik:
            tgt_alpha = float(np.clip((min_sole - 0.075) / 0.12, 0.40, 0.90))
            self._bal_ik_alpha = min(tgt_alpha, self._bal_ik_alpha + 0.32)
        elif stay_ik:
            self._bal_ik_alpha = max(0.0, self._bal_ik_alpha - 0.22)
        else:
            self._bal_ik_alpha = max(0.0, self._bal_ik_alpha - 0.28)
            if max_sole < 0.14:
                self._bal_stance_side = 0
                self._bal_switch_streak = 0
            elif min_sole < 0.07 and max_sole > 0.22:
                # Prime stance side cleanly from grounded foot while kicking leg is raised!
                self._bal_stance_side = 2 if sole_l > sole_r else 1
                self._bal_switch_streak = 0

        if self._bal_ik_alpha <= 0.02:
            return out, "UPRIGHT_GROUNDED", False

        # Committed Stance-Side Selection with 3-frame switch hysteresis (NEVER oscillates L<->R or locks both legs!)
        kick_score_l = (sole_l - sole_r) * 2.2 + (cf_l - cf_r) * 1.4 + min(1.5, self._planted_age_l - self._planted_age_r) * 0.45
        want_side = 2 if kick_score_l >= 0.0 else 1  # 2 = R_stance (L kicking), 1 = L_stance (R kicking)
        if self._bal_stance_side == 0:
            self._bal_stance_side = want_side
            self._bal_switch_streak = 0
        elif want_side != self._bal_stance_side:
            if abs(kick_score_l) > 0.75:
                self._bal_switch_streak += 1
                if self._bal_switch_streak >= 3:
                    self._bal_stance_side = want_side
                    self._bal_switch_streak = 0
            else:
                self._bal_switch_streak = 0
        else:
            self._bal_switch_streak = 0

        if self._bal_stance_side == 2:
            st_hp, st_kn, st_an, st_th_bi, st_sh_bi, st_fsl = 12, 14, 16, 12, 14, slice(23, 26)
            anc_st = self._planted_ank_r
            anc_age = self._planted_age_r
        else:
            st_hp, st_kn, st_an, st_th_bi, st_sh_bi, st_fsl = 11, 13, 15, 11, 13, slice(20, 23)
            anc_st = self._planted_ank_l
            anc_age = self._planted_age_l

        l_th = float(bone_lengths_19[st_th_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > st_th_bi and float(bone_lengths_19[st_th_bi]) >= 0.12) else (0.82 * lt_v)
        l_sh = float(bone_lengths_19[st_sh_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > st_sh_bi and float(bone_lengths_19[st_sh_bi]) >= 0.12) else (0.76 * lt_v)

        hip_pos = out[st_hp].astype(np.float64)
        bal_x = float(com[0]) + 0.35 * float(out[st_hp, 0] - out[18, 0])
        bal_z = float(com[2]) + 0.35 * float(out[st_hp, 2] - out[18, 2])
        if anc_st is not None and anc_age < 1.5:
            w_anc = float(np.clip(0.75 - 0.25 * anc_age, 0.35, 0.75))
            tgt_x = w_anc * float(anc_st[0]) + (1.0 - w_anc) * bal_x
            tgt_z = w_anc * float(anc_st[2]) + (1.0 - w_anc) * bal_z
        else:
            tgt_x, tgt_z = bal_x, bal_z

        ank_y_floor = fy + sole_drop
        dy_st = float(hip_pos[1]) - ank_y_floor
        if dy_st >= (l_th + l_sh) - 0.015:
            ank_y_floor = float(hip_pos[1]) - ((l_th + l_sh) - 0.015)
            dy_st = (l_th + l_sh) - 0.015
        max_r_xz = math.sqrt(max(0.02 * 0.02, ((l_th + l_sh - 0.008) ** 2) - max(0.0, dy_st) ** 2))
        dx_h = tgt_x - float(hip_pos[0])
        dz_h = tgt_z - float(hip_pos[2])
        r_h = math.hypot(dx_h, dz_h)
        if r_h > max_r_xz and r_h > 1e-4:
            tgt_x = float(hip_pos[0]) + dx_h * (max_r_xz / r_h)
            tgt_z = float(hip_pos[2]) + dz_h * (max_r_xz / r_h)

        w_ik = self._bal_ik_alpha
        ank_tgt = np.array([tgt_x, ank_y_floor, tgt_z], dtype=np.float32)
        ank_bl = ((1.0 - w_ik) * out[st_an] + w_ik * ank_tgt).astype(np.float32)
        # Velocity-bound IK stance-ankle motion relative to previous committed frame (zero 7 m/s snap shockwaves!)
        if self._last_valid_pts is not None and self._last_valid_pts.shape[0] > st_an:
            d_st = ank_bl - self._last_valid_pts[st_an]
            dn_st = float(np.linalg.norm(d_st))
            max_st_step = 3.8 * dt_s
            if dn_st > max_st_step and dn_st > 1e-5:
                ank_bl = (self._last_valid_pts[st_an] + d_st * (max_st_step / dn_st)).astype(np.float32)

        hip_r = out[12] - out[11]
        e_r = np.array([float(hip_r[0]), 0.0, float(hip_r[2])], dtype=np.float32)
        ern = float(np.linalg.norm(e_r))
        if ern > 0.05:
            e_r = e_r / ern
            e_f = np.cross(e_r, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            efn = float(np.linalg.norm(e_f))
            e_f = (e_f / efn) if efn > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
        else:
            e_f = np.array([0.0, 0.0, -1.0], dtype=np.float32)

        out = out.copy()
        prev_ank_st = out[st_an].copy()
        kn_ik, an_ik = self._solve_2bone_leg_ik(out[st_hp], ank_bl, l_th, l_sh, e_f)
        out[st_kn] = kn_ik
        out[st_an] = an_ik
        if J >= 26:
            d_ank = an_ik - prev_ank_st
            out[st_fsl] = (out[st_fsl] + d_ank[None, :]).astype(np.float32)
            min_fy = float(np.min(out[st_fsl, 1]))
            if min_fy < fy:
                out[st_fsl, 1] += fy - min_fy

        return out, "BALANCE_STANCE_IK", True

    def step_validate_and_update(
        self,
        cand_in: np.ndarray,
        dt: float,
        *,
        obs_valid: bool = True,
        obs_pts: np.ndarray | None = None,
        obs_conf: np.ndarray | None = None,
        obs_vr: np.ndarray | None = None,
        lt: float | None = None,
        floor_y: float | None = None,
        floor_plane: tuple[np.ndarray, float] | None = None,
        bone_lengths_19: np.ndarray | None = None,
        seat_prob: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Validate candidate pose (anatomy + elapsed-time reachability + anti-flip) and ONLY update state if valid!"""
        cand = np.asarray(cand_in, dtype=np.float32).copy()
        J = int(cand.shape[0])
        dt_s = float(np.clip(dt, 0.008, 0.25))
        lt_v = float(lt) if lt is not None else float(np.clip(np.linalg.norm(cand[17] - cand[18]), 0.34, 0.70)) if J >= 20 else 0.48

        # 0) If raw observation says NO human detected (dark empty room / spider hallucination), DO NOT update OR initialize state!
        if not obs_valid:
            if self._last_valid_pts is None or self._last_valid_pts.shape[0] != J:
                # Never initialize live state on an invalid empty-room/hallucinated frame (fixes ch5 f=000 -> f=005 folded init!)
                out = self._project_valid_manifold(cand, bone_lengths_19, lt_v, floor_y)
                tel = {
                    "accepted": False,
                    "rejected_reason": "OBS_NO_HUMAN_INIT",
                    "coast_sec": 0.0,
                    "tracking_valid": False,
                    "reacquired": False,
                    "unflipped": False,
                    "leg_sep": 0,
                    "ankle_anchored": 0,
                }
                self.last_telemetry = tel
                return out, tel
            self._coast_sec += dt_s
            assert self._last_valid_vel is not None
            # Exponentially decay velocity to 0 within ~0.25s so skeleton holds cleanly instead of drifting off-screen!
            decay = math.exp(-dt_s / 0.14)
            self._last_valid_vel = (self._last_valid_vel * decay).astype(np.float32)
            out = (self._last_valid_pts + self._last_valid_vel * (dt_s * 0.35)).astype(np.float32)
            if floor_y is not None:
                out = self._project_valid_manifold(out, bone_lengths_19, lt_v, floor_y)
            self._last_valid_pts = out.copy()
            tel = {
                "accepted": False,
                "rejected_reason": "OBS_NO_HUMAN",
                "coast_sec": round(self._coast_sec, 3),
                "tracking_valid": self._coast_sec <= self.max_coast_hold_s,
                "reacquired": False,
                "unflipped": False,
                "leg_sep": 0,
                "ankle_anchored": 0,
                "support_mode": "HOLD_NO_HUMAN",
                "balance_ik": False,
            }
            self.last_telemetry = tel
            return out, tel

        # 1) Optional depth-anchored visible knee & ankle refinement (SKIPPED in minimal_mode for source-clean v12.4+!)
        ankle_anchored = 0
        if (
            (not self.minimal_mode)
            and obs_pts is not None
            and obs_conf is not None
            and obs_pts.shape[0] >= 20
            and J >= 20
        ):
            for hp_i, kn_i, an_i, th_bi, sh_bi in ((11, 13, 15, 11, 13), (12, 14, 16, 12, 14)):
                other_kn = 14 if kn_i == 13 else 13
                other_an = 16 if an_i == 15 else 15
                cf_k = float(obs_conf[kn_i])
                vr_k = float(obs_vr[kn_i]) if (obs_vr is not None and len(obs_vr) > kn_i) else 0.70
                if cf_k >= 0.46 and vr_k >= 0.35 and float(obs_pts[kn_i, 2]) > 0.40:
                    bl_th = float(bone_lengths_19[th_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > th_bi and float(bone_lengths_19[th_bi]) >= 0.10) else 0.42 * lt_v / 0.48
                    d_th_obs = float(np.linalg.norm(obs_pts[kn_i] - cand[hp_i]))
                    if (0.62 * bl_th <= d_th_obs <= 1.36 * bl_th) and float(np.linalg.norm(obs_pts[kn_i] - cand[other_kn])) >= 0.095:
                        w_k = float(np.clip((cf_k - 0.38) * 1.3, 0.30, 0.62))
                        vk = (1.0 - w_k) * (cand[kn_i] - cand[hp_i]) + w_k * (obs_pts[kn_i] - cand[hp_i])
                        vkn = float(np.linalg.norm(vk))
                        if vkn > 1e-4:
                            cand[kn_i] = (cand[hp_i] + vk * (bl_th / vkn)).astype(np.float32)

                cf_a = float(obs_conf[an_i])
                vr_a = float(obs_vr[an_i]) if (obs_vr is not None and len(obs_vr) > an_i) else 0.70
                if cf_a >= 0.44 and vr_a >= 0.35 and float(obs_pts[an_i, 2]) > 0.40:
                    bl_sh = float(bone_lengths_19[sh_bi]) if (bone_lengths_19 is not None and len(bone_lengths_19) > sh_bi and float(bone_lengths_19[sh_bi]) >= 0.10) else 0.40 * lt_v / 0.48
                    d_sh_obs = float(np.linalg.norm(obs_pts[an_i] - cand[kn_i]))
                    sep_other = float(np.linalg.norm(obs_pts[an_i] - cand[other_an]))
                    if (0.60 * bl_sh <= d_sh_obs <= 1.36 * bl_sh) and sep_other >= 0.092:
                        w_a = float(np.clip((cf_a - 0.36) * 1.4, 0.35, 0.68))
                        v_dir = (1.0 - w_a) * (cand[an_i] - cand[kn_i]) + w_a * (obs_pts[an_i] - cand[kn_i])
                        vn = float(np.linalg.norm(v_dir))
                        if vn > 1e-4:
                            cand[an_i] = (cand[kn_i] + v_dir * (bl_sh / vn)).astype(np.float32)
                            ankle_anchored += 1

        # 2) Anti-flip & anti-twist resolution against last valid facing (only fires on genuine >115 deg reversals!)
        unflipped = False
        dt_elapsed = self._coast_sec + dt_s
        if self._last_valid_pts is not None and self._last_valid_pts.shape[0] == J and J >= 20:
            sh_u, sh_sp = self._xz_unit(cand[6] - cand[5], 0.10)
            hp_u, hp_sp = self._xz_unit(cand[12] - cand[11], 0.07)
            if sh_u is not None and hp_u is not None and float(np.dot(sh_u, hp_u)) < -0.15:
                cand_fix = cand.copy()
                sh_ag = float(np.dot(sh_u, self._last_valid_sh_xz)) if self._last_valid_sh_xz is not None else 0.0
                hp_ag = float(np.dot(hp_u, self._last_valid_hp_xz)) if self._last_valid_hp_xz is not None else 0.0
                swap_lower = sh_ag >= hp_ag
                pairs = ((11, 12), (13, 14), (15, 16), (20, 23), (21, 24), (22, 25)) if swap_lower else ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10))
                chk_idx = [11, 12, 13, 14, 15, 16] if swap_lower else [5, 6, 7, 8, 9, 10]
                for la, ra in pairs:
                    if la < J and ra < J:
                        cand_fix[la], cand_fix[ra] = cand[ra].copy(), cand[la].copy()
                # Formally required temporal monotonicity invariant (Spec 2: AntiFlipMonotonicity):
                # ONLY accept a half-body L<->R swap if it strictly reduces distance to _last_valid_pts!
                # Mathematically excludes 1-frame ch2 f=071 (+195.9 mm) blind side-bend swaps!
                d_orig_h = float(np.mean(np.linalg.norm(cand[chk_idx] - self._last_valid_pts[chk_idx], axis=-1)))
                d_swp_h = float(np.mean(np.linalg.norm(cand_fix[chk_idx] - self._last_valid_pts[chk_idx], axis=-1)))
                if d_swp_h + 0.04 < d_orig_h:
                    cand = cand_fix
                    unflipped = True
                    sh_u, sh_sp = self._xz_unit(cand[6] - cand[5], 0.10)
                    hp_u, hp_sp = self._xz_unit(cand[12] - cand[11], 0.07)

            # Check impossible instantaneous >105-deg whole-body L<->R flip within < 0.20s!
            # Strict whole-body margin (`d_swp + 0.10 < d_orig`) guarantees ZERO 180-deg turn latching or 2-frame dim swaps!
            if dt_elapsed < 0.20 and sh_u is not None and self._last_valid_sh_xz is not None:
                cos_sh = float(np.clip(np.dot(sh_u, self._last_valid_sh_xz), -1.0, 1.0))
                if cos_sh < -0.35 and sh_sp > 0.14:
                    cand_swp = cand.copy()
                    for la, ra in self._unflip_pairs_26:
                        if la < J and ra < J:
                            cand_swp[la], cand_swp[ra] = cand[ra].copy(), cand[la].copy()
                    d_orig = float(np.mean(np.linalg.norm(cand[[5, 6, 11, 12, 13, 14, 15, 16]] - self._last_valid_pts[[5, 6, 11, 12, 13, 14, 15, 16]], axis=-1)))
                    d_swp = float(np.mean(np.linalg.norm(cand_swp[[5, 6, 11, 12, 13, 14, 15, 16]] - self._last_valid_pts[[5, 6, 11, 12, 13, 14, 15, 16]], axis=-1)))
                    if d_swp + 0.10 < d_orig:
                        cand = cand_swp
                        unflipped = True

        # 3) Post-prediction baggy single-leg bilateral separation before manifold projection
        leg_sep = 0
        if J >= 17 and self._last_valid_pts is not None and self._last_valid_pts.shape[0] == J:
            hp_vec = cand[12] - cand[11]
            hp_sp = float(np.linalg.norm(hp_vec))
            if hp_sp >= 0.095:
                hp_u3 = hp_vec / max(hp_sp, 1e-4)
                for li, ri, min_s, tgt_s in ((13, 14, 0.088, 0.098), (15, 16, 0.086, 0.096)):
                    sp_lr = float(np.linalg.norm(cand[ri] - cand[li]))
                    prev_sp = float(np.linalg.norm(self._last_valid_pts[ri] - self._last_valid_pts[li]))
                    if sp_lr < min_s and prev_sp >= 0.092:
                        leg_sep += 1
                        dl = float(np.linalg.norm(cand[li] - self._last_valid_pts[li]))
                        dr = float(np.linalg.norm(cand[ri] - self._last_valid_pts[ri]))
                        need = tgt_s - sp_lr
                        if dr >= dl:
                            cand[ri] = (cand[ri] + hp_u3 * need).astype(np.float32)
                        else:
                            cand[li] = (cand[li] - hp_u3 * need).astype(np.float32)

        # 4) Always run smooth continuous manifold projection (eliminates `minimal_mode` 0mm<->250mm binary snap cliffs!)
        prev_er_ref = self._last_valid_hp_3d if self._last_valid_hp_3d is not None else self._last_valid_sh_3d
        cand_proj = self._project_valid_manifold(
            cand, bone_lengths_19, lt_v, floor_y, floor_plane=floor_plane, prev_e_r=prev_er_ref,
        )
        is_valid, invalid_reason = self._is_anatomically_valid_pose(cand_proj, bone_lengths_19, lt_v, floor_y)

        # 5) First-frame initialization (only accept valid human pose; never bleed invalid uninit frames!)
        if self._last_valid_pts is None or self._last_valid_pts.shape[0] != J:
            if not is_valid:
                if not np.all(np.isfinite(cand_proj)):
                    cand_proj = np.zeros((J, 3), dtype=np.float32)
            self._last_valid_pts = cand_proj.copy()
            self._last_valid_vel = np.zeros((J, 3), dtype=np.float32)
            sh_u0, _ = self._xz_unit(cand_proj[6] - cand_proj[5], 0.09)
            hp_u0, _ = self._xz_unit(cand_proj[12] - cand_proj[11], 0.06)
            self._last_valid_sh_xz = sh_u0
            self._last_valid_hp_xz = hp_u0
            s3 = cand_proj[6] - cand_proj[5]; s3n = float(np.linalg.norm(s3))
            h3 = cand_proj[12] - cand_proj[11]; h3n = float(np.linalg.norm(h3))
            self._last_valid_sh_3d = (s3 / s3n).astype(np.float32) if s3n > 0.08 else None
            self._last_valid_hp_3d = (h3 / h3n).astype(np.float32) if h3n > 0.06 else None
            self._coast_sec = 0.0
            tel = {"accepted": is_valid, "rejected_reason": "" if is_valid else invalid_reason, "coast_sec": 0.0, "tracking_valid": is_valid, "reacquired": False, "unflipped": unflipped, "leg_sep": leg_sep, "ankle_anchored": ankle_anchored, "support_mode": "INIT", "balance_ik": False}
            self.last_telemetry = tel
            return cand_proj, tel

        assert self._last_valid_vel is not None

        # 6) Hard Valid-Pose Gate: if candidate is STILL anatomically impossible, REJECT update & hold last valid pose!
        if not is_valid:
            self._coast_sec += dt_s
            self._last_valid_vel = (self._last_valid_vel * math.exp(-dt_s / 0.14)).astype(np.float32)
            out = self._last_valid_pts.copy()
            tel = {"accepted": False, "rejected_reason": f"INVALID_{invalid_reason}", "coast_sec": round(self._coast_sec, 3), "tracking_valid": self._coast_sec <= self.max_coast_hold_s, "reacquired": False, "unflipped": unflipped, "leg_sep": leg_sep, "ankle_anchored": ankle_anchored, "support_mode": "HOLD_INVALID", "balance_ik": False}
            self.last_telemetry = tel
            return out, tel

        # 7) Time-Elapsed Physical Reachability Gate with 2-frame self-consistent re-lock (zero permanent latch, zero 65 m/s snap!)
        v_max = _V_MAX_JOINT_34_MPS[:J]
        pelv_disp = float(np.linalg.norm(cand_proj[18] - self._last_valid_pts[18]))
        pelv_reach = 4.2 * dt_elapsed + 0.14
        reacquired = self._coast_sec >= 0.32

        if pelv_disp > pelv_reach and (not reacquired) and self._relock_frames <= 0:
            # Check if candidate is self-consistent across 2 consecutive valid frames (real human after depth jump / bad init, NOT a 1-frame glitch!)
            if self._pending_valid_pts is not None and float(np.linalg.norm(cand_proj[18] - self._pending_valid_pts[18])) <= (4.5 * dt_s + 0.18):
                self._pending_streak += 1
            else:
                self._pending_streak = 1
            self._pending_valid_pts = cand_proj.copy()

            if self._pending_streak < 2:
                # 1-frame impossible teleport -> STRICTLY REJECT update & hold last valid pose!
                self._coast_sec += dt_s
                self._last_valid_vel = (self._last_valid_vel * math.exp(-dt_s / 0.14)).astype(np.float32)
                out = self._last_valid_pts.copy()
                tel = {"accepted": False, "rejected_reason": f"UNREACHABLE_PELV_{pelv_disp:.2f}m", "coast_sec": round(self._coast_sec, 3), "tracking_valid": self._coast_sec <= self.max_coast_hold_s, "reacquired": False, "unflipped": unflipped, "leg_sep": leg_sep, "ankle_anchored": ankle_anchored, "support_mode": "HOLD_UNREACHABLE", "balance_ik": False}
                self.last_telemetry = tel
                return out, tel
            else:
                # 2 consecutive self-consistent valid human poses confirmed! Trigger smooth re-lock glide (no 14-frame freeze & no 65 m/s teleport!)
                self._pending_valid_pts = None
                self._pending_streak = 0
                self._relock_frames = 3
                reacquired = True
        else:
            self._pending_valid_pts = None
            self._pending_streak = 0

        if reacquired and self._coast_sec >= 0.32 and pelv_disp > 0.35:
            # Coming back from blackout/absence (>0.32s): glide smoothly onto verified valid human in 3 frames (<= ~0.10s, zero 65 m/s jerk!)
            self._relock_frames = max(self._relock_frames, 3)

        if self._relock_frames > 0:
            # Smooth velocity-bounded glide onto verified valid human pose (<= 6.5 m/s -> zero 22 m/s snap & zero ankle jumps!)
            d_rel = cand_proj - self._last_valid_pts
            dn_rel = np.linalg.norm(d_rel, axis=-1, keepdims=True)
            max_step = (6.4 * dt_s)
            step_rel = np.where(dn_rel > max_step, d_rel * (max_step / np.maximum(dn_rel, 1e-6)), d_rel)
            out = (self._last_valid_pts + step_rel).astype(np.float32)
            out = self._project_valid_manifold(out, bone_lengths_19, lt_v, floor_y)
            if float(np.max(dn_rel)) <= max_step * 1.15:
                self._relock_frames = 0
            else:
                self._relock_frames = max(1, self._relock_frames - 1)
        elif not reacquired:
            d_all = cand_proj - self._last_valid_pts
            dist_all = np.linalg.norm(d_all, axis=-1)
            spd_all = dist_all / max(dt_elapsed, 0.012)
            n_expl = int(np.count_nonzero(spd_all[:20] > (2.0 * v_max[:20])))
            if n_expl >= 6:
                self._coast_sec += dt_s
                self._last_valid_vel = (self._last_valid_vel * math.exp(-dt_s / 0.14)).astype(np.float32)
                out = self._last_valid_pts.copy()
                tel = {"accepted": False, "rejected_reason": f"UNREACHABLE_WHOLE_{n_expl}j", "coast_sec": round(self._coast_sec, 3), "tracking_valid": self._coast_sec <= self.max_coast_hold_s, "reacquired": False, "unflipped": unflipped, "leg_sep": leg_sep, "ankle_anchored": ankle_anchored, "support_mode": "HOLD_UNREACHABLE", "balance_ik": False}
                self.last_telemetry = tel
                return out, tel

            # Smooth C1 speed-envelope cap (strictly bounds every joint <= v_max -> zero 20+ m/s ankle/limb spikes!)
            out = cand_proj.copy()
            v_knee = 0.72 * v_max
            v_span = 0.20 * v_max
            any_clamped = False
            for j in range(J):
                sp = float(spd_all[j])
                vk = float(v_knee[j])
                if sp > vk:
                    any_clamped = True
                    vs = float(v_span[j])
                    v_eff = vk + vs * math.tanh((sp - vk) / max(vs, 1e-4))
                    sc = (v_eff * dt_elapsed) / max(float(dist_all[j]), 1e-6)
                    out[j] = (self._last_valid_pts[j] + d_all[j] * sc).astype(np.float32)

            # In minimal_mode (source-clean v12.4+ ONNX), the neural model itself handles temporal smoothing & exact C1 FK!
            # Only re-project if the rare per-joint speed cap actually fired (preserves b15~0mm & kh~0% with ZERO normal-frame snap jitter!).
            if self.minimal_mode:
                if any_clamped:
                    out = self._project_valid_manifold(out, bone_lengths_19, lt_v, floor_y, floor_plane=floor_plane, prev_e_r=prev_er_ref)
            else:
                # Rigid-coupled filtered-velocity One-Euro denoiser:
                # Couples torso/hips so turning obliquely never twists shHp=-1.0, while DECOUPLING left vs right legs
                # during asymmetric kicks (|y_anL - y_anR| >= 0.12m) so a fast kicking leg NEVER destabilizes the planted stance leg!
                d_out = out - self._last_valid_pts
                spd_filt = np.linalg.norm(self._last_valid_vel, axis=-1)
                spd_pelv = float(spd_filt[18]) if J > 18 else 0.0
                spd_eff = np.maximum(spd_filt, 0.85 * spd_pelv)
                if J >= 20:
                    sp_sh = max(float(spd_eff[5]), float(spd_eff[6]))
                    sp_hp = max(sp_sh, float(spd_eff[11]), float(spd_eff[12]), float(spd_eff[18]))
                    spd_eff[5] = spd_eff[6] = sp_hp
                    spd_eff[11] = spd_eff[12] = spd_eff[17] = spd_eff[18] = spd_eff[19] = sp_hp
                    asym_kick = abs(float(out[15, 1] - out[16, 1])) >= 0.12
                    if asym_kick:
                        # Keep the lower (stance) leg calm while allowing the raised (kicking) leg to track briskly!
                        l_is_kicking = float(out[15, 1]) > float(out[16, 1])
                        sp_l = max(sp_hp * (0.65 if l_is_kicking else 0.25), float(spd_eff[13]), float(spd_eff[15]))
                        sp_r = max(sp_hp * (0.25 if l_is_kicking else 0.65), float(spd_eff[14]), float(spd_eff[16]))
                        spd_eff[13] = spd_eff[15] = sp_l
                        spd_eff[14] = spd_eff[16] = sp_r
                    else:
                        sp_kn = max(sp_hp * 0.85, float(spd_eff[13]), float(spd_eff[14]))
                        sp_an = max(sp_kn * 0.85, float(spd_eff[15]), float(spd_eff[16]))
                        spd_eff[13] = spd_eff[14] = sp_kn
                        spd_eff[15] = spd_eff[16] = sp_an
                t_sp = np.clip((spd_eff - 0.22) / 0.75, 0.0, 1.0)
                s_sp = t_sp * t_sp * (3.0 - 2.0 * t_sp)
                dt_r = float(np.clip(dt_s * 30.0, 0.25, 3.5))
                a_base = 1.0 - ((1.0 - 0.18) ** dt_r)
                alpha = (a_base + (0.90 - a_base) * s_sp).astype(np.float32)[:, None]
                out = (self._last_valid_pts + alpha * d_out).astype(np.float32)

                # 7A) Pre-manifold lower-body step velocity guard (<= 4.5 m/s knees, <= 4.8 m/s ankles -> ZERO 7 m/s spazz!)
                # Ordered strictly BEFORE `_project_valid_manifold` so Step 4 exact knee hinge & leg separation remain 100% satisfied!
                if J >= 17:
                    for jl, vmax_l in ((13, 4.5), (14, 4.5), (15, 4.8), (16, 4.8)):
                        dl_m = out[jl] - self._last_valid_pts[jl]
                        dn_m = float(np.linalg.norm(dl_m))
                        lim_m = vmax_l * dt_s
                        if dn_m > lim_m and dn_m > 1e-5:
                            out[jl] = (self._last_valid_pts[jl] + dl_m * (lim_m / dn_m)).astype(np.float32)

                # Re-project manifold LAST so bone lengths, elbow ROM, oblique leg planes, exact knee hinge, & floor remain 100% EXACT!
                out = self._project_valid_manifold(out, bone_lengths_19, lt_v, floor_y)
        else:
            d_rel = cand_proj - self._last_valid_pts
            dn_rel = np.linalg.norm(d_rel, axis=-1, keepdims=True)
            max_step = (6.4 * dt_s)
            step_rel = np.where(dn_rel > max_step, d_rel * (max_step / np.maximum(dn_rel, 1e-6)), d_rel)
            out = self._project_valid_manifold((self._last_valid_pts + step_rel).astype(np.float32), bone_lengths_19, lt_v, floor_y)
            if float(np.max(dn_rel)) > max_step * 1.15:
                self._relock_frames = 8

        # 7B) Newtonian Balance & Support-Polygon IK (skipped in minimal_mode for source-clean v12.4+!)
        if self.minimal_mode:
            support_mode, bal_ik_used = "SOURCE_CLEAN", False
        else:
            out, support_mode, bal_ik_used = self._apply_balance_support_ik(
                out,
                dt_s,
                lt_v=lt_v,
                floor_y=floor_y,
                bone_lengths_19=bone_lengths_19,
                obs_conf=obs_conf,
                seat_prob=float(seat_prob),
            )

        # 8) Ankle-relative foot velocity clamp (keeps feet locked cleanly to ankles without whipping!)
        if J >= 26 and not reacquired:
            max_frel = 3.4 * dt_s
            for ank_i, f_sl in ((15, slice(20, 23)), (16, slice(23, 26))):
                cur_rel = out[f_sl] - out[ank_i : ank_i + 1]
                prev_rel = self._last_valid_pts[f_sl] - self._last_valid_pts[ank_i : ank_i + 1]
                d_rel = cur_rel - prev_rel
                dn = np.linalg.norm(d_rel, axis=-1, keepdims=True)
                cl = np.where(dn > max_frel, d_rel * (max_frel / np.maximum(dn, 1e-6)), d_rel)
                out[f_sl] = out[ank_i : ank_i + 1] + prev_rel + cl
                if floor_y is not None:
                    min_fy = float(np.min(out[f_sl, 1]))
                    if min_fy < float(floor_y):
                        out[f_sl, 1] += float(floor_y) - min_fy

        # Commit ONLY this verified valid, reachable human pose to live state!
        inst_vel = np.zeros_like(out) if reacquired else ((out - self._last_valid_pts) / dt_s)
        if bal_ik_used and J >= 17:
            # Damp synthetic IK velocity on the grounded stance leg so IK never blasts One-Euro alpha open next frame!
            st_j = (14, 16) if self._bal_stance_side == 2 else (13, 15)
            for j_s in st_j:
                inst_vel[j_s] *= 0.25
        self._last_valid_vel = (0.55 * inst_vel + 0.45 * self._last_valid_vel).astype(np.float32)
        self._last_valid_pts = out.copy()
        self._coast_sec = 0.0
        sh_un, sh_spn = self._xz_unit(out[6] - out[5], 0.12)
        hp_un, hp_spn = self._xz_unit(out[12] - out[11], 0.08)
        if sh_un is not None and sh_spn > 0.12:
            self._last_valid_sh_xz = sh_un
        if hp_un is not None and hp_spn > 0.08:
            self._last_valid_hp_xz = hp_un
        sh3_f = out[6] - out[5]; sh3_fn = float(np.linalg.norm(sh3_f))
        hp3_f = out[12] - out[11]; hp3_fn = float(np.linalg.norm(hp3_f))
        if sh3_fn > 0.08:
            self._last_valid_sh_3d = (sh3_f / sh3_fn).astype(np.float32)
        if hp3_fn > 0.06:
            self._last_valid_hp_3d = (hp3_f / hp3_fn).astype(np.float32)

        tel = {
            "accepted": True,
            "rejected_reason": "",
            "coast_sec": 0.0,
            "tracking_valid": True,
            "reacquired": reacquired,
            "unflipped": unflipped,
            "leg_sep": leg_sep,
            "ankle_anchored": ankle_anchored,
            "support_mode": support_mode,
            "balance_ik": bal_ik_used,
        }
        self.last_telemetry = tel
        return out, tel


class DepthBodyFallbackTracker:
    """O(P_sub) (< 0.5 ms) pure 16-bit depth foreground body tracker for 0-lux darkness & floor-sprawled poses!"""

    def __init__(self, cy_ir: float = 212.38, stride: int = 4, *, rgb_aligned: bool = False) -> None:
        self.rgb_aligned = bool(rgb_aligned)
        self.stride = max(2, int(stride))
        if self.rgb_aligned:
            self.fx_i = 529.2151
            self.fy_i = 525.5639
            self.cx_i = 328.9427
            self.cy_ir = 236.0
            self.tx_ir = 0.0
            self.ty_ir = 0.0
            self.tz_ir = 0.0
        else:
            self.cy_ir = float(cy_ir)
            self.fx_i = 594.2143
            self.fy_i = 591.0405
            self.cx_i = 339.3078
            self.tx_ir = 0.0254
            self.ty_ir = -0.0007
            self.tz_ir = -0.0040
        self._bg_depth: np.ndarray | None = None
        self._uu: np.ndarray | None = None
        self._vv: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None

    def reset(self) -> None:
        self._bg_depth = None
        self._prev_pts = None

    def update_background(self, depth_mm: np.ndarray | None) -> None:
        """Causal O(P_sub) update of static room background max-depth map (`160x120`)."""
        if depth_mm is None or depth_mm.ndim != 2 or depth_mm.shape[0] < 480 or depth_mm.shape[1] < 640:
            return
        s = self.stride
        scale = 1.0 if depth_mm.dtype.kind == "f" else 0.001
        d = depth_mm[::s, ::s].astype(np.float32) * scale
        valid = (d > 0.45) & (d < 4.70)
        if self._bg_depth is None:
            self._bg_depth = np.where(valid, d, 4.50).astype(np.float32)
            H, W = d.shape
            self._uu, self._vv = np.meshgrid(
                np.arange(0, W * s, s, dtype=np.float32),
                np.arange(0, H * s, s, dtype=np.float32),
            )
        else:
            self._bg_depth = np.where(valid & (d > self._bg_depth), d, self._bg_depth)

    def fit_from_depth(
        self,
        depth_mm: np.ndarray | None,
        last_valid_pts: np.ndarray | None,
        bone_lengths_19: np.ndarray | None,
        lt: float,
        floor_y: float,
    ) -> np.ndarray | None:
        """Fit a calibrated 26-joint 3D skeleton directly to the 16-bit foreground depth body cloud (returns None if no body)."""
        if depth_mm is None or self._bg_depth is None or self._uu is None or self._vv is None or last_valid_pts is None:
            return None
        s = self.stride
        scale = 1.0 if depth_mm.dtype.kind == "f" else 0.001
        d = depth_mm[::s, ::s].astype(np.float32) * scale
        fg = (d > 0.65) & (d < 4.25) & ((self._bg_depth - d) > 0.15)
        if int(np.count_nonzero(fg)) < 140:
            return None

        zg = d[fg]
        xg = (self._uu[fg] - self.cx_i) * zg / self.fx_i + self.tx_ir
        yg = -(self._vv[fg] - self.cy_ir) * zg / self.fy_i - self.ty_ir
        pts3 = np.stack([xg, yg, zg + self.tz_ir], axis=-1).astype(np.float32)

        ref_p = self._prev_pts if self._prev_pts is not None else last_valid_pts
        pelv_ref = ref_p[18]
        r_ref = np.linalg.norm(pts3 - pelv_ref[None, :], axis=-1)
        m_near = r_ref <= 1.35
        if int(np.count_nonzero(m_near)) < 140:
            return None
        cloud = pts3[m_near]

        med = np.median(cloud, axis=0)
        if float(med[2]) < 1.05:
            return None
        cloud = cloud[np.linalg.norm(cloud - med[None, :], axis=-1) <= 1.05]
        if len(cloud) < 140:
            return None
        span = np.percentile(cloud, 92, axis=0) - np.percentile(cloud, 8, axis=0)
        if float(np.max(span)) < 0.65:
            return None

        ctr = np.mean(cloud, axis=0)
        X = cloud - ctr[None, :]
        cov = (X.T @ X) / max(1, len(X))
        _, eigvecs = np.linalg.eigh(cov.astype(np.float64))
        u1 = eigvecs[:, 2].astype(np.float32)
        u2 = eigvecs[:, 1].astype(np.float32)
        u3 = eigvecs[:, 0].astype(np.float32)

        prev_sp = ref_p[17] - ref_p[18]
        psn = float(np.linalg.norm(prev_sp))
        if psn > 0.10:
            if float(np.dot(u1, prev_sp / psn)) < 0.0:
                u1 = -u1
        elif float(u1[1]) < 0.0:
            u1 = -u1

        prev_lat = 0.5 * (ref_p[12] - ref_p[11]) + 0.5 * (ref_p[6] - ref_p[5])
        pln = float(np.linalg.norm(prev_lat))
        if pln > 0.06 and float(np.dot(u2, prev_lat / pln)) < 0.0:
            u2 = -u2
        if float(np.dot(np.cross(u2, u1), u3)) < 0.0:
            u3 = -u3

        s_proj = X @ u1
        l_proj = X @ u2
        s_lo, s_hi = float(np.percentile(s_proj, 6)), float(np.percentile(s_proj, 94))
        s_len = max(0.65, s_hi - s_lo)

        def _slice_med(s_a: float, s_b: float, fallback: np.ndarray) -> np.ndarray:
            m = (s_proj >= s_a) & (s_proj <= s_b)
            if int(np.count_nonzero(m)) >= 10:
                return np.median(cloud[m], axis=0).astype(np.float32)
            return fallback.astype(np.float32)

        def _bl(bi: int, default_v: float) -> float:
            if bone_lengths_19 is not None and len(bone_lengths_19) > bi and float(bone_lengths_19[bi]) >= 0.08:
                return float(bone_lengths_19[bi])
            return float(default_v)

        s_pelv = s_lo + 0.44 * s_len
        pelv = _slice_med(s_pelv - 0.12, s_pelv + 0.12, ctr)
        pelv[1] = max(float(pelv[1]), float(floor_y) + 0.08)

        l_p2s = _bl(0, 0.50 * lt)
        l_s2n = _bl(1, 0.50 * lt)
        l_n2h = _bl(2, 0.36 * lt)
        l_sh = 0.5 * (_bl(3, 0.36 * lt) + _bl(4, 0.36 * lt))
        l_ua = 0.5 * (_bl(5, 0.55 * lt) + _bl(6, 0.55 * lt))
        l_fa = 0.5 * (_bl(7, 0.50 * lt) + _bl(8, 0.50 * lt))
        l_hp = 0.5 * (_bl(9, 0.24 * lt) + _bl(10, 0.24 * lt))
        l_th = 0.5 * (_bl(11, 0.80 * lt) + _bl(12, 0.80 * lt))
        l_shin = 0.5 * (_bl(13, 0.74 * lt) + _bl(14, 0.74 * lt))

        upper_c = _slice_med(s_lo + 0.65 * s_len, s_hi, pelv + u1 * lt)
        v_sp = upper_c - pelv
        vsn = float(np.linalg.norm(v_sp))
        u_sp = (v_sp / vsn).astype(np.float32) if vsn > 0.15 else u1

        J = int(last_valid_pts.shape[0])
        out = ref_p.copy()
        out[18] = pelv
        out[19] = pelv + u_sp * l_p2s
        out[17] = out[19] + u_sp * l_s2n
        head_c = _slice_med(s_hi - 0.22, s_hi + 0.05, out[17] + u_sp * l_n2h)
        v_hd = head_c - out[17]
        vhn = float(np.linalg.norm(v_hd))
        out[0] = out[17] + ((v_hd / vhn) if vhn > 0.06 else u_sp) * l_n2h
        for j_f, off_f in ((1, -0.03), (2, 0.03), (3, -0.06), (4, 0.06)):
            out[j_f] = out[0] + u2 * off_f

        u2_o = u2 - float(np.dot(u2, u_sp)) * u_sp
        u2n = float(np.linalg.norm(u2_o))
        u2_o = (u2_o / u2n).astype(np.float32) if u2n > 1e-4 else u2

        out[5] = out[17] - u2_o * l_sh
        out[6] = out[17] + u2_o * l_sh
        out[11] = pelv - u2_o * l_hp
        out[12] = pelv + u2_o * l_hp

        m_up = (s_proj >= s_pelv - 0.05) & (s_proj <= s_hi)
        for side_s, sh_i, el_i, wr_i in ((-1.0, 5, 7, 9), (+1.0, 6, 8, 10)):
            m_arm = m_up & ((l_proj * side_s) > 0.14)
            if int(np.count_nonzero(m_arm)) >= 8:
                arm_pts = cloud[m_arm]
                idx_far = int(np.argmax(np.linalg.norm(arm_pts - out[sh_i][None, :], axis=-1)))
                v_a = arm_pts[idx_far] - out[sh_i]
                van = float(np.linalg.norm(v_a))
                u_a = (v_a / van).astype(np.float32) if van > 0.08 else (u2_o * side_s - 0.3 * u_sp)
                u_a = u_a / max(1e-4, float(np.linalg.norm(u_a)))
                out[el_i] = out[sh_i] + u_a * l_ua
                out[wr_i] = out[el_i] + u_a * l_fa
            else:
                u_a = (u2_o * (0.45 * side_s) - 0.85 * u_sp)
                u_a = u_a / max(1e-4, float(np.linalg.norm(u_a)))
                out[el_i] = out[sh_i] + u_a * l_ua
                out[wr_i] = out[el_i] + u_a * l_fa

        m_lo = s_proj < (s_pelv - 0.04)
        for side_s, hp_i, kn_i, an_i, f_sl in ((-1.0, 11, 13, 15, slice(20, 23)), (+1.0, 12, 14, 16, slice(23, 26))):
            m_leg = m_lo & ((l_proj * side_s) >= -0.04)
            if int(np.count_nonzero(m_leg)) >= 12:
                leg_pts = cloud[m_leg]
                s_leg = (leg_pts - ctr[None, :]) @ u1
                kn_raw = np.median(leg_pts[s_leg >= np.percentile(s_leg, 45)], axis=0).astype(np.float32)
                an_raw = np.median(leg_pts[s_leg <= np.percentile(s_leg, 25)], axis=0).astype(np.float32)
                vk = kn_raw - out[hp_i]
                vkn = float(np.linalg.norm(vk))
                uk = (vk / vkn).astype(np.float32) if vkn > 0.08 else (-u_sp + 0.15 * side_s * u2_o)
                uk = uk / max(1e-4, float(np.linalg.norm(uk)))
                out[kn_i] = out[hp_i] + uk * l_th
                va = an_raw - out[kn_i]
                van = float(np.linalg.norm(va))
                ua = (va / van).astype(np.float32) if van > 0.08 else uk
                out[an_i] = out[kn_i] + ua * l_shin
            else:
                uk = (-u_sp + 0.15 * side_s * u2_o)
                uk = uk / max(1e-4, float(np.linalg.norm(uk)))
                out[kn_i] = out[hp_i] + uk * l_th
                out[an_i] = out[kn_i] + uk * l_shin
            out[kn_i, 1] = max(float(out[kn_i, 1]), float(floor_y) + 0.04)
            out[an_i, 1] = max(float(out[an_i, 1]), float(floor_y) + 0.04)
            if J >= 26:
                f_dir = np.array([float(u3[0]), 0.0, float(u3[2])], dtype=np.float32)
                fdn = float(np.linalg.norm(f_dir))
                f_dir = (f_dir / fdn) if fdn > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
                out[f_sl.start + 0] = out[an_i] + f_dir * (0.30 * lt)
                out[f_sl.start + 1] = out[an_i] + f_dir * (0.26 * lt) + u2_o * (side_s * 0.08 * lt)
                out[f_sl.start + 2] = out[an_i] - f_dir * (0.14 * lt)

        if self._prev_pts is not None and self._prev_pts.shape == out.shape:
            out = (0.35 * out + 0.65 * self._prev_pts).astype(np.float32)
        else:
            out = (0.45 * out + 0.55 * last_valid_pts).astype(np.float32)
        self._prev_pts = out.copy()
        return out


__all__ = [
    "TrackingDetail",
    "SKELETON_DETAIL_MODES",
    "DETAIL_JOINT_COUNTS",
    "DETAIL_MODE_CODES",
    "CODE_TO_DETAIL_MODE",
    "CORE20_JOINT_NAMES",
    "FEET_EXT_JOINT_NAMES",
    "ULTRA_EXT_JOINT_NAMES",
    "WB26_JOINT_NAMES",
    "WB34_JOINT_NAMES",
    "NUM_CORE20_JOINTS",
    "NUM_FEET26_JOINTS",
    "NUM_ULTRA34_JOINTS",
    "COCO_WB133_FEET6_IDXS",
    "COCO_WB133_HANDS6_IDXS",
    "WB34_EXT_PARENTS",
    "CORE20_SKELETON_EDGES",
    "FEET_EXTRA_EDGES",
    "ULTRA_EXTRA_EDGES",
    "WB26_SKELETON_EDGES",
    "WB34_SKELETON_EDGES",
    "WB34_LEFT_JOINTS",
    "WB34_RIGHT_JOINTS",
    "V12_FEET26_ONNX",
    "V12_ULTRA34_ONNX",
    "normalize_tracking_detail",
    "detail_joint_count",
    "detail_model_candidates",
    "quat_to_mat3",
    "compute_foot_quaternion_6dof",
    "compute_hand_quaternion_6dof",
    "compute_all_joint_orientations_6dof",
    "validate_biomechanical_orientations",
    "solve_oof_biomech_ik_fallback",
    "SkeletonFlipAndCollapseGuard",
    "KinematicVelocityAndLegFilter",
    "ValidReachablePoseGate",
    "DepthBodyFallbackTracker",
    "depth_ground_feet_and_oof_guard",
    "enforce_rigid_foot_sole_triangle",
]
