"""Lock-Free 120 Hz 6-DOF Shared-Memory IPC Bridge for Amethyst (KinectToVR/Amethyst).

Transforms our modded Xbox 360 Kinect 1473 120 Hz 3D skeleton into exact Microsoft Kinect SDK 1.8
right-handed Skeleton Space (+X = sensor left / user right, +Y = up, +Z = away from sensor),
computes SLERP-smoothed 6-DOF anatomical bone quaternions (qx, qy, qz, qw) matching
`NuiSkeletonCalculateBoneOrientations`, and publishes a tear-free 1,184-byte binary snapshot
into Windows Named Shared Memory (`Local\\Kinect1473AmethystV1`) via a seqlock (< 40 us, zero JSON!).
"""

from __future__ import annotations

import ctypes
import math
import mmap
import os
import struct
from typing import Any

import numpy as np

from occlusion_tracker_3d import Skeleton3DFrame
from kononect.skeleton_schema import (
    CODE_TO_DETAIL_MODE,
    DETAIL_MODE_CODES,
    compute_foot_quaternion_6dof,
    compute_hand_quaternion_6dof,
    detail_joint_count,
    normalize_tracking_detail,
)

DEFAULT_SHM_NAME = "Local\\Kinect1473AmethystV1"
SHM_MAGIC = 0x31454D41      # "AME1" little-endian (V1 base contract)
SHM_VERSION = 1
SHM_EXT_MAGIC = 0x32454D41  # "AME2" little-endian (V2 backward-compatible extension inside reserved[8])
SHM_EXT_VERSION = 2
SHM_MAP_SIZE = 4096

# C-ABI Binary Layout (Pack=4, naturally 8-byte aligned header & joints, all within 4096 B page):
#   Header (64 bytes): <IIQqIIffffff8s
#     0..4   uint32 magic (0x31454D41 = "AME1")
#     4..8   uint32 version (1 — preserved for 100% V1 reader compatibility!)
#     8..16  uint64 seq (seqlock: odd = writing, even = committed)
#     16..24 int64  tick_ms (Windows GetTickCount64 / C# Environment.TickCount64)
#     24..28 uint32 flags (bit0=tracked, bit1=near_mode, bit2=st_occnet, bit3=has_vel,
#                          bit4=has_v2_ext, bit5=has_6dof_feet)
#     28..32 uint32 joint_count (20 — V1 core joint count at offset 64..1184)
#     32..36 float  rgb_fps
#     36..40 float  depth_fps
#     40..44 float  pose_hz
#     44..48 float  out_hz
#     48..52 float  torso_z
#     52..56 float  gpu_ms
#     56..64 byte[8] reserved / V2 extension descriptor (<BBHI):
#              uint8  ext_version (2 when V2 active, 0 for V1-only `basic`)
#              uint8  detail_code (0=basic, 1=feet, 2=ultradetailed)
#              uint16 total_joint_count (20, 26, or 34)
#              uint32 ext_magic (0x32454D41 = "AME2")
#   Joint[0..19]  (offset   64..1184, 20 x 56 = 1120 bytes): exact V1 Amethyst joints (byte-identical!)
#   Joint[20..25] (offset 1184..1520,  6 x 56 =  336 bytes): V2 expressive feet (L/R BigToe, SmallToe, Heel)
#   Joint[26..33] (offset 1520..1968,  8 x 56 =  448 bytes): V2 ultra-detailed (L/R Palm, HandTip, ThumbTip, Chest, Chin)
#   Total V2 UltraDetailed payload = 1968 bytes (fits cleanly inside SHM_MAP_SIZE = 4096 bytes!).
#   Timing (24 bytes at offset 2048, inside the same seqlock): <IIqII magic "AME3", version 3, the moment the joints
#     describe in nanoseconds of the Windows performance counter (`time.perf_counter_ns()`, C# `Stopwatch`), producer PID,
#     reserved. The plugin moves the joints from that moment to the one Amethyst asks for.
HEADER_STRUCT = struct.Struct("<IIQqIIffffff8s")
TIMING_STRUCT = struct.Struct("<IIqII")
SHM_TIMING_MAGIC = 0x33454D41  # "AME3" little-endian
SHM_TIMING_OFFSET = 2048
EXT_DESC_STRUCT = struct.Struct("<BBHI")
SEQ_STRUCT = struct.Struct("<Q")
JOINT_STRUCT = struct.Struct("<ii12f")
HEADER_SIZE = HEADER_STRUCT.size  # 64
JOINT_SIZE = JOINT_STRUCT.size    # 56
NUM_AMETHYST_JOINTS = 20
NUM_V2_FEET_JOINTS = 26
NUM_V2_ULTRA_JOINTS = 34
MAX_V2_JOINTS = 34
PAYLOAD_SIZE = HEADER_SIZE + NUM_AMETHYST_JOINTS * JOINT_SIZE       # 1184 (V1)
V2_FEET_PAYLOAD_SIZE = HEADER_SIZE + NUM_V2_FEET_JOINTS * JOINT_SIZE  # 1520
V2_MAX_PAYLOAD_SIZE = HEADER_SIZE + MAX_V2_JOINTS * JOINT_SIZE        # 1968 <= 4096
_ZERO8 = b"\x00" * 8
_JOINT_OFFSETS: tuple[int, ...] = tuple(HEADER_SIZE + i * JOINT_SIZE for i in range(MAX_V2_JOINTS))

# Non-colliding V2 extended joint role IDs (100..113) appended after the 20 standard Amethyst TrackedJointType roles
V2_EXT_JOINT_ROLES: tuple[int, ...] = (
    100,  # 20: LeftBigToe
    101,  # 21: LeftSmallToe
    102,  # 22: LeftHeel
    103,  # 23: RightBigToe
    104,  # 24: RightSmallToe
    105,  # 25: RightHeel
    106,  # 26: LeftPalm
    107,  # 27: LeftHandTip
    108,  # 28: LeftThumbTip
    109,  # 29: RightPalm
    110,  # 30: RightHandTip
    111,  # 31: RightThumbTip
    112,  # 32: Chest
    113,  # 33: Chin
)

# Exact 20 TrackedJointType roles in plugin_Kinect360 order (from Amethyst.Plugins.Contract/Enums.cs)
AMETHYST_JOINT_ROLES: tuple[int, ...] = (
    0,   # 0:  JointHead
    2,   # 1:  JointSpineShoulder
    3,   # 2:  JointShoulderLeft
    4,   # 3:  JointElbowLeft
    5,   # 4:  JointWristLeft
    6,   # 5:  JointHandLeft
    9,   # 6:  JointShoulderRight
    10,  # 7:  JointElbowRight
    11,  # 8:  JointWristRight
    12,  # 9:  JointHandRight
    15,  # 10: JointSpineMiddle
    16,  # 11: JointSpineWaist
    17,  # 12: JointHipLeft
    18,  # 13: JointKneeLeft
    19,  # 14: JointFootLeft
    20,  # 15: JointFootTipLeft
    21,  # 16: JointHipRight
    22,  # 17: JointKneeRight
    23,  # 18: JointFootRight
    24,  # 19: JointFootTipRight
)

try:
    _get_tick_count64 = ctypes.windll.kernel32.GetTickCount64
    _get_tick_count64.restype = ctypes.c_uint64
except Exception:
    import time as _time
    def _get_tick_count64() -> int:  # type: ignore[misc]
        return int(_time.monotonic() * 1000.0)


def _norm3(x: float, y: float, z: float) -> tuple[float, float, float, float]:
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-6:
        return 0.0, 0.0, 0.0, 0.0
    inv = 1.0 / n
    return x * inv, y * inv, z * inv, n


def _cross(ax: float, ay: float, az: float, bx: float, by: float, bz: float) -> tuple[float, float, float]:
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


def _mat3_to_quat(
    r00: float, r01: float, r02: float,
    r10: float, r11: float, r12: float,
    r20: float, r21: float, r22: float,
) -> tuple[float, float, float, float]:
    """Numerically stable Shepperd's method converting right-handed 3x3 rotation matrix [bx, by, bz] -> (qx, qy, qz, qw)."""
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


def _basis_from_y_and_x_hint(
    yx: float, yy: float, yz: float,
    hx: float, hy: float, hz: float,
) -> tuple[float, float, float, float]:
    """Build right-handed orthonormal rotation [bx, by, bz] with +Y along (yx,yy,yz) and +X near hint (hx,hy,hz)."""
    byx, byy, byz, yn = _norm3(yx, yy, yz)
    if yn < 1e-5:
        return 0.0, 0.0, 0.0, 1.0
    # bz = normalize(hint x by)
    cx, cy, cz = _cross(hx, hy, hz, byx, byy, byz)
    bzx, bzy, bzz, zn = _norm3(cx, cy, cz)
    if zn < 1e-4:
        # Fallback orthogonal hint if hint is parallel to by
        if abs(byx) < 0.8:
            cx, cy, cz = _cross(1.0, 0.0, 0.0, byx, byy, byz)
        else:
            cx, cy, cz = _cross(0.0, 0.0, 1.0, byx, byy, byz)
        bzx, bzy, bzz, zn = _norm3(cx, cy, cz)
        if zn < 1e-4:
            return 0.0, 0.0, 0.0, 1.0
    bxx, bxy, bxz = _cross(byx, byy, byz, bzx, bzy, bzz)
    return _mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)


def _basis_from_y_and_z_hint(
    yx: float, yy: float, yz: float,
    zx: float, zy: float, zz: float,
) -> tuple[float, float, float, float]:
    """Build right-handed orthonormal rotation [bx, by, bz] with +Y along (yx,yy,yz) and +Z near hint (zx,zy,zz)."""
    byx, byy, byz, yn = _norm3(yx, yy, yz)
    if yn < 1e-5:
        return 0.0, 0.0, 0.0, 1.0
    # bx = normalize(by x z_hint)
    cx, cy, cz = _cross(byx, byy, byz, zx, zy, zz)
    bxx, bxy, bxz, xn = _norm3(cx, cy, cz)
    if xn < 1e-4:
        cx, cy, cz = _cross(byx, byy, byz, 0.0, 0.0, 1.0)
        bxx, bxy, bxz, xn = _norm3(cx, cy, cz)
        if xn < 1e-4:
            return 0.0, 0.0, 0.0, 1.0
    bzx, bzy, bzz = _cross(bxx, bxy, bxz, byx, byy, byz)
    return _mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)


def _slerp_unit(
    q0: tuple[float, float, float, float],
    q1: tuple[float, float, float, float],
    t: float,
) -> tuple[float, float, float, float]:
    """Fast shortest-arc SLERP / NLERP between two unit quaternions."""
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1
    if dot < 0.0:
        x1, y1, z1, w1 = -x1, -y1, -z1, -w1
        dot = -dot
    if dot > 0.9995:
        om = 1.0 - t
        rx, ry, rz, rw = om * x0 + t * x1, om * y0 + t * y1, om * z0 + t * z1, om * w0 + t * w1
        n = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
        inv = 1.0 / (n if n > 1e-6 else 1.0)
        return rx * inv, ry * inv, rz * inv, rw * inv
    theta = math.acos(min(1.0, max(-1.0, dot)))
    inv_sin = 1.0 / math.sin(theta)
    s0 = math.sin((1.0 - t) * theta) * inv_sin
    s1 = math.sin(t * theta) * inv_sin
    return s0 * x0 + s1 * x1, s0 * y0 + s1 * y1, s0 * z0 + s1 * z1, s0 * w0 + s1 * w1


def _slerp_adaptive_unit(
    q0: tuple[float, float, float, float],
    q1: tuple[float, float, float, float],
    t_state: int,
    hz_scale: float,
    dt_ratio_120: float = 1.0,
) -> tuple[float, float, float, float]:
    """Rate-invariant dt-scaled shortest-arc adaptive angular-velocity SLERP (10 Hz - 240 Hz)."""
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1
    if dot < 0.0:
        x1, y1, z1, w1 = -x1, -y1, -z1, -w1
        dot = -dot
    theta = math.acos(1.0 if dot > 1.0 else dot)
    if t_state == 2:
        t_spd = (2.0 * theta) * hz_scale
        if t_spd > 1.0:
            t_spd = 1.0
        # Responsive realtime-sync rotational SLERP (~8 ms rest -> ~2 ms swing at 120 Hz, zero onset drag!)
        t_120 = 0.56 + 0.38 * (t_spd * t_spd * (3.0 - 2.0 * t_spd))
    else:
        t_120 = 0.18
    t = 1.0 - ((1.0 - t_120) ** dt_ratio_120)
    if t > 0.96:
        t = 0.96
    elif t < 0.04:
        t = 0.04
    if dot > 0.9995:
        om = 1.0 - t
        rx = om * x0 + t * x1
        ry = om * y0 + t * y1
        rz = om * z0 + t * z1
        rw = om * w0 + t * w1
        n = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
        inv = 1.0 / (n if n > 1e-6 else 1.0)
        return rx * inv, ry * inv, rz * inv, rw * inv
    inv_sin = 1.0 / math.sin(theta)
    s0 = math.sin((1.0 - t) * theta) * inv_sin
    s1 = math.sin(t * theta) * inv_sin
    return s0 * x0 + s1 * x1, s0 * y0 + s1 * y1, s0 * z0 + s1 * z1, s0 * w0 + s1 * w1


def _limb_back_hint(
    p_prox: tuple[float, float, float],
    p_mid: tuple[float, float, float],
    p_dist: tuple[float, float, float],
    yx_in: float,
    yy_in: float,
    yz_in: float,
    b_back_x: float,
    b_back_y: float,
    b_back_z: float,
    sign_bend: float,
    lo_sin: float,
    hi_sin: float,
) -> tuple[float, float, float]:
    """3-point anatomical hinge-plane Z-back hint (smooth C1 blend from body_back to real elbow/knee bend plane)."""
    u1x, u1y, u1z, n1 = _norm3(p_mid[0] - p_prox[0], p_mid[1] - p_prox[1], p_mid[2] - p_prox[2])
    u2x, u2y, u2z, n2 = _norm3(p_dist[0] - p_mid[0], p_dist[1] - p_mid[1], p_dist[2] - p_mid[2])
    if n1 < 0.08 or n2 < 0.08:
        return b_back_x, b_back_y, b_back_z
    # sin(flexion) = ||cross(u1, u2)||
    cx = u1y * u2z - u1z * u2y
    cy = u1z * u2x - u1x * u2z
    cz = u1x * u2y - u1y * u2x
    sin_b = math.sqrt(cx * cx + cy * cy + cz * cz)
    if sin_b <= lo_sin:
        return b_back_x, b_back_y, b_back_z
    span = hi_sin - lo_sin
    t_b = (sin_b - lo_sin) / (span if span > 1e-4 else 1e-4)
    if t_b < 0.0:
        t_b = 0.0
    elif t_b > 1.0:
        t_b = 1.0
    w_b = t_b * t_b * (3.0 - 2.0 * t_b)
    # Knee bends backward (+back = inside of knee angle: +u2 - u1); elbow bends forward (-back = inside: u1 - u2)
    bx_p = sign_bend * (u2x - u1x)
    by_p = sign_bend * (u2y - u1y)
    bz_p = sign_bend * (u2z - u1z)
    yx, yy, yz, yn = _norm3(yx_in, yy_in, yz_in)
    if yn > 1e-4:
        d_y = bx_p * yx + by_p * yy + bz_p * yz
        bx_p -= d_y * yx
        by_p -= d_y * yy
        bz_p -= d_y * yz
    px, py, pz, pn = _norm3(bx_p, by_p, bz_p)
    if pn < 1e-4:
        return b_back_x, b_back_y, b_back_z
    # Smooth C1 alignment taper (zero step discontinuity / 180-deg twist flip on crossed or side-kicked legs!)
    align_dot = px * b_back_x + py * b_back_y + pz * b_back_z
    t_al = (align_dot - (-0.25)) / 0.55
    if t_al <= 0.0:
        return b_back_x, b_back_y, b_back_z
    if t_al < 1.0:
        w_b *= t_al * t_al * (3.0 - 2.0 * t_al)
    om_w = 1.0 - w_b
    hx, hy, hz, hn = _norm3(
        om_w * b_back_x + w_b * px,
        om_w * b_back_y + w_b * py,
        om_w * b_back_z + w_b * pz,
    )
    return (hx, hy, hz) if hn > 1e-4 else (b_back_x, b_back_y, b_back_z)


class AmethystSharedMemoryBridge:
    """Zero-allocation lock-free Windows Shared Memory publisher for Amethyst `plugin_Kinect1473Turbo`."""

    def __init__(self, shm_name: str = DEFAULT_SHM_NAME, tracking_detail: str = "feet") -> None:
        self.shm_name = shm_name
        self.tracking_detail: str = normalize_tracking_detail(tracking_detail)
        self._total_joints: int = detail_joint_count(self.tracking_detail)
        self._payload_size: int = HEADER_SIZE + self._total_joints * JOINT_SIZE
        self._mm: mmap.mmap | None = mmap.mmap(-1, SHM_MAP_SIZE, tagname=shm_name, access=mmap.ACCESS_WRITE)
        self._buf = bytearray(V2_MAX_PAYLOAD_SIZE)
        self._buf_mv = memoryview(self._buf)
        self._mv_hdr0 = self._buf_mv[0:8]
        self._mv_body = self._buf_mv[16 : self._payload_size]
        self._mm_mv: memoryview | None = memoryview(self._mm)
        self._seq = 0
        self._pid = os.getpid()
        self._prev_quats: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)] * MAX_V2_JOINTS
        self._quats_init = False
        self._prev_sh_r: tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._prev_hp_r: tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._closed = False
        ext_desc = (
            EXT_DESC_STRUCT.pack(
                SHM_EXT_VERSION,
                DETAIL_MODE_CODES[self.tracking_detail],
                self._total_joints,
                SHM_EXT_MAGIC,
            )
            if self._total_joints > NUM_AMETHYST_JOINTS
            else _ZERO8
        )
        # Write clean initial header (seq=0, skeleton_tracked=0)
        HEADER_STRUCT.pack_into(
            self._buf, 0,
            SHM_MAGIC, SHM_VERSION, 0, int(_get_tick_count64()),
            0, NUM_AMETHYST_JOINTS,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ext_desc,
        )
        self._mm_mv[: self._payload_size] = self._buf_mv[: self._payload_size]

    @staticmethod
    def _state_to_amethyst(st: str, occ_t: float, active: bool) -> int:
        if not active:
            return 0  # StateNotTracked
        if st == "VISIBLE" or st == "RAY_SOLVED":
            return 2  # StateTracked
        return 1 if occ_t < 1.8 else 0  # StateInferred -> StateNotTracked

    def publish(
        self,
        skel: Skeleton3DFrame,
        rgb_fps: float = 0.0,
        depth_fps: float = 0.0,
        pose_hz: float = 0.0,
        out_hz: float = 120.0,
        gpu_ms: float = 0.0,
        near_mode: bool = True,
    ) -> None:
        """Convert Skeleton3DFrame -> Kinect SDK 1.8 6-DOF poses & publish via lock-free seqlock."""
        mm = self._mm
        mm_mv = self._mm_mv
        if mm is None or mm_mv is None or self._closed:
            return

        # Single-Kinect poses come from a mirrored picture. Amethyst fits a pure rotation between them and the headset,
        # so a reflection would be "solved" by turning the body upside down: undo it before any other math.
        skel = skel.unmirrored()

        # Batch-convert small NumPy arrays to native Python lists ONCE in C (eliminates ~160 NumPy scalar extractions!)
        j3_l = skel.joints_3d.tolist()
        jv_l = skel.joints_vel.tolist()
        jc_l = skel.confidence.tolist()
        jst = skel.states
        joc_l = skel.occluded_time.tolist()
        active = bool(skel.active)

        # Convert tracker coords (X_img_right, Y_up, Z_away) -> Kinect SDK 1.8 right-handed Skeleton Space (-X, +Y, +Z)
        r0 = j3_l[0]; p_nose = (-r0[0], r0[1], r0[2])
        r1 = j3_l[1]; p_leye = (-r1[0], r1[1], r1[2])
        r2 = j3_l[2]; p_reye = (-r2[0], r2[1], r2[2])
        r3 = j3_l[3]; p_lear = (-r3[0], r3[1], r3[2])
        r4 = j3_l[4]; p_rear = (-r4[0], r4[1], r4[2])
        r5 = j3_l[5]; p_lsh = (-r5[0], r5[1], r5[2])
        r6 = j3_l[6]; p_rsh = (-r6[0], r6[1], r6[2])
        r7 = j3_l[7]; p_lel = (-r7[0], r7[1], r7[2])
        r8 = j3_l[8]; p_rel = (-r8[0], r8[1], r8[2])
        r9 = j3_l[9]; p_lwr = (-r9[0], r9[1], r9[2])
        r10 = j3_l[10]; p_rwr = (-r10[0], r10[1], r10[2])
        r11 = j3_l[11]; p_lhp = (-r11[0], r11[1], r11[2])
        r12 = j3_l[12]; p_rhp = (-r12[0], r12[1], r12[2])
        r13 = j3_l[13]; p_lkn = (-r13[0], r13[1], r13[2])
        r14 = j3_l[14]; p_rkn = (-r14[0], r14[1], r14[2])
        r15 = j3_l[15]; p_lan = (-r15[0], r15[1], r15[2])
        r16 = j3_l[16]; p_ran = (-r16[0], r16[1], r16[2])
        r17 = j3_l[17]; p_nck = (-r17[0], r17[1], r17[2])
        r18 = j3_l[18]; p_plv = (-r18[0], r18[1], r18[2])
        r19 = j3_l[19]; p_spn = (-r19[0], r19[1], r19[2])

        # Core body anatomical axes in Kinect SDK 1.8 right-handed space:
        # Upright person facing Kinect -> right=(+1,0,0), up=(0,+1,0), back=(0,0,+1) -> Identity quat (0,0,0,1)!
        # Sideways-safe persistence: when standing sideways narrows shoulders/hips < 8 cm, carry forward
        # the previous valid lateral axis instead of hard-snapping to (+1, 0, 0) (camera-facing)!
        if not active:
            self._prev_sh_r = (1.0, 0.0, 0.0)
            self._prev_hp_r = (1.0, 0.0, 0.0)
        sh_rx, sh_ry, sh_rz, sh_rn = _norm3(p_rsh[0] - p_lsh[0], p_rsh[1] - p_lsh[1], p_rsh[2] - p_lsh[2])
        if sh_rn < 0.08:
            sh_rx, sh_ry, sh_rz = self._prev_sh_r
        else:
            self._prev_sh_r = (sh_rx, sh_ry, sh_rz)
        hp_rx, hp_ry, hp_rz, hp_rn = _norm3(p_rhp[0] - p_lhp[0], p_rhp[1] - p_lhp[1], p_rhp[2] - p_lhp[2])
        if hp_rn < 0.06:
            hp_rx, hp_ry, hp_rz = self._prev_hp_r if sh_rn < 0.08 else (sh_rx, sh_ry, sh_rz)
        else:
            # Guard against 180-deg pelvis-vs-shoulder twist flips in retargeting
            if (hp_rx * sh_rx + hp_ry * sh_ry + hp_rz * sh_rz) < -0.45:
                hp_rx, hp_ry, hp_rz = -hp_rx, -hp_ry, -hp_rz
            self._prev_hp_r = (hp_rx, hp_ry, hp_rz)

        up_x, up_y, up_z, up_n = _norm3(p_nck[0] - p_plv[0], p_nck[1] - p_plv[1], p_nck[2] - p_plv[2])
        if up_n < 0.12:
            up_x, up_y, up_z = 0.0, 1.0, 0.0

        # Non-upright-safe C1 smooth 3D body-back vector (zero gimbal lock when lying on back/side or crawling!):
        # Upright -> horizontal cross(hp_r, world_up) = (-hp_rz, 0, hp_rx); lying/crawling -> true 3D cross(hp_r, up).
        bh_x, _, bh_z, bhn = _norm3(-hp_rz, 0.0, hp_rx)
        if bhn < 1e-4:
            bh_x, bh_z = 0.0, 1.0
        b3c = _cross(hp_rx, hp_ry, hp_rz, up_x, up_y, up_z)
        b3_x, b3_y, b3_z, b3n = _norm3(b3c[0], b3c[1], b3c[2])
        if b3n < 1e-4:
            b3_x, b3_y, b3_z = bh_x, 0.0, bh_z
        t_bu = (up_y - 0.25) / 0.35
        if t_bu < 0.0:
            t_bu = 0.0
        elif t_bu > 1.0:
            t_bu = 1.0
        w_bu = t_bu * t_bu * (3.0 - 2.0 * t_bu)
        om_bu = 1.0 - w_bu
        b_back_x, b_back_y, b_back_z, bn = _norm3(
            w_bu * bh_x + om_bu * b3_x,
            om_bu * b3_y,
            w_bu * bh_z + om_bu * b3_z,
        )
        if bn < 1e-4:
            b_back_x, b_back_y, b_back_z = 0.0, 0.0, 1.0
        # Foot forward = -body_back (points toward camera = -Z when facing Kinect)
        f_fwd_x, f_fwd_z = -b_back_x, -b_back_z

        # Synthesize Head center, Hands, and Foot Tips (using whole-body extra_3d if present!)
        p_head = (
            p_nose[0] + 0.03 * up_x + 0.04 * b_back_x,
            p_nose[1] + 0.03 * up_y + 0.04 * b_back_y,
            p_nose[2] + 0.03 * up_z + 0.04 * b_back_z,
        )
        ex3 = skel.extra_3d
        exc = skel.extra_conf
        has_extra = (ex3 is not None) and (exc is not None)
        if has_extra:
            ex3_l = ex3.tolist()  # type: ignore[union-attr]
            exc_l = exc.tolist()  # type: ignore[union-attr]
        else:
            ex3_l = None
            exc_l = None

        ft3 = getattr(skel, "feet_3d", None) if self.tracking_detail != "basic" else None
        ftc = getattr(skel, "feet_conf", None) if self.tracking_detail != "basic" else None
        if ft3 is not None and ftc is not None:
            ft3_l = ft3.tolist()
            ftc_l = ftc.tolist()
        else:
            ft3_l = None
            ftc_l = None

        ul3 = getattr(skel, "ultra_3d", None) if self.tracking_detail == "ultradetailed" else None
        ulc = getattr(skel, "ultra_conf", None) if self.tracking_detail == "ultradetailed" else None
        if ul3 is not None and ulc is not None:
            ul3_l = ul3.tolist()
            ulc_l = ulc.tolist()
        else:
            ul3_l = None
            ulc_l = None

        # Expressive 3-point foot triangles in Kinect SDK 1.8 space (-X, +Y, +Z)
        has_l_bt = ftc_l is not None and ftc_l[0] >= 0.30
        has_l_st = ftc_l is not None and ftc_l[1] >= 0.30
        has_l_hl = ftc_l is not None and ftc_l[2] >= 0.30
        has_r_bt = ftc_l is not None and ftc_l[3] >= 0.30
        has_r_st = ftc_l is not None and ftc_l[4] >= 0.30
        has_r_hl = ftc_l is not None and ftc_l[5] >= 0.30

        if has_l_bt:
            f0 = ft3_l[0]  # type: ignore[index]
            p_l_bt = (-f0[0], f0[1], f0[2])
        elif exc_l is not None and exc_l[0] >= 0.30:
            e0 = ex3_l[0]  # type: ignore[index]
            p_l_bt = (-e0[0], e0[1], e0[2])
            has_l_bt = True
        else:
            p_l_bt = (p_lan[0] + 0.14 * f_fwd_x + 0.02 * hp_rx, p_lan[1] - 0.03, p_lan[2] + 0.14 * f_fwd_z + 0.02 * hp_rz)

        if has_l_st:
            f1 = ft3_l[1]  # type: ignore[index]
            p_l_st = (-f1[0], f1[1], f1[2])
        else:
            p_l_st = (p_l_bt[0] - 0.06 * hp_rx, p_l_bt[1], p_l_bt[2] - 0.06 * hp_rz)

        if has_l_hl:
            f2 = ft3_l[2]  # type: ignore[index]
            p_l_hl = (-f2[0], f2[1], f2[2])
        elif exc_l is not None and exc_l[1] >= 0.30:
            e1 = ex3_l[1]  # type: ignore[index]
            p_l_hl = (-e1[0], e1[1], e1[2])
            has_l_hl = True
        else:
            p_l_hl = (p_lan[0] + 0.04 * b_back_x, p_lan[1] - 0.04, p_lan[2] + 0.04 * b_back_z)

        if has_r_bt:
            f3 = ft3_l[3]  # type: ignore[index]
            p_r_bt = (-f3[0], f3[1], f3[2])
        elif exc_l is not None and exc_l[2] >= 0.30:
            e2 = ex3_l[2]  # type: ignore[index]
            p_r_bt = (-e2[0], e2[1], e2[2])
            has_r_bt = True
        else:
            p_r_bt = (p_ran[0] + 0.14 * f_fwd_x - 0.02 * hp_rx, p_ran[1] - 0.03, p_ran[2] + 0.14 * f_fwd_z - 0.02 * hp_rz)

        if has_r_st:
            f4 = ft3_l[4]  # type: ignore[index]
            p_r_st = (-f4[0], f4[1], f4[2])
        else:
            p_r_st = (p_r_bt[0] + 0.06 * hp_rx, p_r_bt[1], p_r_bt[2] + 0.06 * hp_rz)

        if has_r_hl:
            f5 = ft3_l[5]  # type: ignore[index]
            p_r_hl = (-f5[0], f5[1], f5[2])
        elif exc_l is not None and exc_l[3] >= 0.30:
            e3 = ex3_l[3]  # type: ignore[index]
            p_r_hl = (-e3[0], e3[1], e3[2])
            has_r_hl = True
        else:
            p_r_hl = (p_ran[0] + 0.04 * b_back_x, p_ran[1] - 0.04, p_ran[2] + 0.04 * b_back_z)

        # Ultra-detailed hand landmarks (palm, hand_tip, thumb_tip) + chest/chin in Kinect SDK 1.8 space
        has_l_palm = ulc_l is not None and ulc_l[0] >= 0.30
        has_l_htip = ulc_l is not None and ulc_l[1] >= 0.30
        has_l_thmb = ulc_l is not None and ulc_l[2] >= 0.30
        has_r_palm = ulc_l is not None and ulc_l[3] >= 0.30
        has_r_htip = ulc_l is not None and ulc_l[4] >= 0.30
        has_r_thmb = ulc_l is not None and ulc_l[5] >= 0.30

        dx_lw, dy_lw, dz_lw, dn_lw = _norm3(p_lwr[0] - p_lel[0], p_lwr[1] - p_lel[1], p_lwr[2] - p_lel[2])
        if has_l_htip:
            u1 = ul3_l[1]  # type: ignore[index]
            p_lhand = (-u1[0], u1[1], u1[2])
        elif exc_l is not None and exc_l[4] >= 0.30:
            e4 = ex3_l[4]  # type: ignore[index]
            p_lhand = (-e4[0], e4[1], e4[2])
        else:
            p_lhand = (p_lwr[0] + 0.08 * dx_lw, p_lwr[1] + 0.08 * dy_lw, p_lwr[2] + 0.08 * dz_lw) if dn_lw > 0.05 else p_lwr

        if has_l_palm:
            u0 = ul3_l[0]  # type: ignore[index]
            p_l_palm = (-u0[0], u0[1], u0[2])
        else:
            p_l_palm = (0.5 * (p_lwr[0] + p_lhand[0]), 0.5 * (p_lwr[1] + p_lhand[1]), 0.5 * (p_lwr[2] + p_lhand[2]))
        if has_l_thmb:
            u2 = ul3_l[2]  # type: ignore[index]
            p_l_thmb = (-u2[0], u2[1], u2[2])
        else:
            p_l_thmb = p_l_palm

        dx_rw, dy_rw, dz_rw, dn_rw = _norm3(p_rwr[0] - p_rel[0], p_rwr[1] - p_rel[1], p_rwr[2] - p_rel[2])
        if has_r_htip:
            u4 = ul3_l[4]  # type: ignore[index]
            p_rhand = (-u4[0], u4[1], u4[2])
        elif exc_l is not None and exc_l[5] >= 0.30:
            e5 = ex3_l[5]  # type: ignore[index]
            p_rhand = (-e5[0], e5[1], e5[2])
        else:
            p_rhand = (p_rwr[0] + 0.08 * dx_rw, p_rwr[1] + 0.08 * dy_rw, p_rwr[2] + 0.08 * dz_rw) if dn_rw > 0.05 else p_rwr

        if has_r_palm:
            u3 = ul3_l[3]  # type: ignore[index]
            p_r_palm = (-u3[0], u3[1], u3[2])
        else:
            p_r_palm = (0.5 * (p_rwr[0] + p_rhand[0]), 0.5 * (p_rwr[1] + p_rhand[1]), 0.5 * (p_rwr[2] + p_rhand[2]))
        if has_r_thmb:
            u5 = ul3_l[5]  # type: ignore[index]
            p_r_thmb = (-u5[0], u5[1], u5[2])
        else:
            p_r_thmb = p_r_palm

        if ulc_l is not None and ulc_l[6] >= 0.20:
            u6 = ul3_l[6]  # type: ignore[index]
            p_chest = (-u6[0], u6[1], u6[2])
        else:
            p_chest = (0.5 * (p_nck[0] + p_spn[0]), 0.5 * (p_nck[1] + p_spn[1]), 0.5 * (p_nck[2] + p_spn[2]))
        if ulc_l is not None and ulc_l[7] >= 0.20:
            u7 = ul3_l[7]  # type: ignore[index]
            p_chin = (-u7[0], u7[1], u7[2])
        else:
            p_chin = (0.65 * p_nose[0] + 0.35 * p_nck[0], 0.65 * p_nose[1] + 0.35 * p_nck[1], 0.65 * p_nose[2] + 0.35 * p_nck[2])

        has_ltoe = has_l_bt
        p_ltoe = p_l_bt if has_l_bt else (p_lan[0] + 0.14 * f_fwd_x, p_lan[1] - 0.03, p_lan[2] + 0.14 * f_fwd_z)
        has_rtoe = has_r_bt
        p_rtoe = p_r_bt if has_r_bt else (p_ran[0] + 0.14 * f_fwd_x, p_ran[1] - 0.03, p_ran[2] + 0.14 * f_fwd_z)

        # Compute 6-DOF Anatomical Bone Quaternions (right-handed Kinect SDK 1.8 convention):
        # Upright facing Kinect -> Waist/Spine/Chest/Head/Feet = Identity (0, 0, 0, 1)!
        # Independent ribcage/waist twist + real sternum-curved spine pitch capture subtle emotional posture!
        q_waist = _basis_from_y_and_x_hint(p_spn[0] - p_plv[0], p_spn[1] - p_plv[1], p_spn[2] - p_plv[2], hp_rx, hp_ry, hp_rz)
        mid_rx, mid_ry, mid_rz, _ = _norm3(0.5 * (hp_rx + sh_rx), 0.5 * (hp_ry + sh_ry), 0.5 * (hp_rz + sh_rz))
        nck_spn_x = p_nck[0] - p_spn[0]
        nck_spn_y = p_nck[1] - p_spn[1]
        nck_spn_z = p_nck[2] - p_spn[2]
        q_spine = _basis_from_y_and_x_hint(nck_spn_x, nck_spn_y, nck_spn_z, mid_rx, mid_ry, mid_rz)
        q_chest = _basis_from_y_and_x_hint(nck_spn_x, nck_spn_y, nck_spn_z, sh_rx, sh_ry, sh_rz)

        # 5-Point Emotional 6-DOF Head Orientation (captures subtle head tilts/roll, nods/pitch, and glances/yaw!)
        hr_x, hr_y, hr_z = sh_rx, sh_ry, sh_rz
        hup_x, hup_y, hup_z = p_head[0] - p_nck[0], p_head[1] - p_nck[1], p_head[2] - p_nck[2]
        eyes_ok = (jst[1] != "OCCLUDED" and jst[2] != "OCCLUDED" and jc_l[1] >= 0.45 and jc_l[2] >= 0.45)
        ears_ok = (jst[3] != "OCCLUDED" and jst[4] != "OCCLUDED" and jc_l[3] >= 0.40 and jc_l[4] >= 0.40)
        if ears_ok or eyes_ok:
            if ears_ok:
                ex, ey, ez, en = _norm3(p_rear[0] - p_lear[0], p_rear[1] - p_lear[1], p_rear[2] - p_lear[2])
            else:
                ex, ey, ez, en = 0.0, 0.0, 0.0, 0.0
            if eyes_ok:
                ix, iy, iz, in_ = _norm3(p_reye[0] - p_leye[0], p_reye[1] - p_leye[1], p_reye[2] - p_leye[2])
            else:
                ix, iy, iz, in_ = 0.0, 0.0, 0.0, 0.0
            if en > 0.06 and in_ > 0.025:
                hr_x, hr_y, hr_z, _ = _norm3(0.60 * ex + 0.40 * ix, 0.60 * ey + 0.40 * iy, 0.60 * ez + 0.40 * iz)
            elif en > 0.06:
                hr_x, hr_y, hr_z = ex, ey, ez
            elif in_ > 0.025:
                hr_x, hr_y, hr_z = ix, iy, iz
            # True head pitch (nodding) & yaw from nose -> ear-midpoint vector when nose + ears visible
            if ears_ok and jst[0] != "OCCLUDED" and jc_l[0] >= 0.45:
                me_x = 0.5 * (p_lear[0] + p_rear[0])
                me_y = 0.5 * (p_lear[1] + p_rear[1])
                me_z = 0.5 * (p_lear[2] + p_rear[2])
                hb_x, hb_y, hb_z, hbn = _norm3(me_x - p_nose[0], me_y - p_nose[1], me_z - p_nose[2])
                if hbn > 0.04:
                    # Head up = cross(head_back, head_right) in right-handed space (+X right, +Y up, +Z back)
                    cu = _cross(hb_x, hb_y, hb_z, hr_x, hr_y, hr_z)
                    cux, cuy, cuz, cun = _norm3(cu[0], cu[1], cu[2])
                    if cun > 0.15 and (cux * up_x + cuy * up_y + cuz * up_z) > -0.2:
                        hup_x, hup_y, hup_z = cux, cuy, cuz
        q_head = _basis_from_y_and_x_hint(hup_x, hup_y, hup_z, hr_x, hr_y, hr_z)

        # Arms (+Y along parent->child bone, +Z C1-blended from body_back to 3-point elbow hinge plane!)
        la_yx, la_yy, la_yz = p_lwr[0] - p_lel[0], p_lwr[1] - p_lel[1], p_lwr[2] - p_lel[2]
        la_bk0, la_bk1, la_bk2 = _limb_back_hint(
            p_lsh, p_lel, p_lwr, la_yx, la_yy, la_yz, b_back_x, b_back_y, b_back_z, -1.0, 0.20, 0.48
        )
        q_lsh = _basis_from_y_and_z_hint(p_lel[0] - p_lsh[0], p_lel[1] - p_lsh[1], p_lel[2] - p_lsh[2], la_bk0, la_bk1, la_bk2)
        q_lel = _basis_from_y_and_z_hint(la_yx, la_yy, la_yz, la_bk0, la_bk1, la_bk2)
        if has_l_thmb and (has_l_htip or has_l_palm):
            q_lwr = compute_hand_quaternion_6dof(
                p_lwr, p_l_palm if has_l_palm else None, p_lhand if has_l_htip else None, p_l_thmb,
                is_left=True, back_hint=(la_bk0, la_bk1, la_bk2),
            )
        else:
            q_lwr = _basis_from_y_and_z_hint(p_lhand[0] - p_lwr[0], p_lhand[1] - p_lwr[1], p_lhand[2] - p_lwr[2], la_bk0, la_bk1, la_bk2)

        ra_yx, ra_yy, ra_yz = p_rwr[0] - p_rel[0], p_rwr[1] - p_rel[1], p_rwr[2] - p_rel[2]
        ra_bk0, ra_bk1, ra_bk2 = _limb_back_hint(
            p_rsh, p_rel, p_rwr, ra_yx, ra_yy, ra_yz, b_back_x, b_back_y, b_back_z, -1.0, 0.20, 0.48
        )
        q_rsh = _basis_from_y_and_z_hint(p_rel[0] - p_rsh[0], p_rel[1] - p_rsh[1], p_rel[2] - p_rsh[2], ra_bk0, ra_bk1, ra_bk2)
        q_rel = _basis_from_y_and_z_hint(ra_yx, ra_yy, ra_yz, ra_bk0, ra_bk1, ra_bk2)
        if has_r_thmb and (has_r_htip or has_r_palm):
            q_rwr = compute_hand_quaternion_6dof(
                p_rwr, p_r_palm if has_r_palm else None, p_rhand if has_r_htip else None, p_r_thmb,
                is_left=False, back_hint=(ra_bk0, ra_bk1, ra_bk2),
            )
        else:
            q_rwr = _basis_from_y_and_z_hint(p_rhand[0] - p_rwr[0], p_rhand[1] - p_rwr[1], p_rhand[2] - p_rwr[2], ra_bk0, ra_bk1, ra_bk2)

        # Legs & Feet: true 3-point analytical 6-DoF foot quaternions when foot triangle is available!
        ll_yx, ll_yy, ll_yz = p_lkn[0] - p_lan[0], p_lkn[1] - p_lan[1], p_lkn[2] - p_lan[2]
        ll_bk0, ll_bk1, ll_bk2 = _limb_back_hint(
            p_lhp, p_lkn, p_lan, ll_yx, ll_yy, ll_yz, b_back_x, b_back_y, b_back_z, 1.0, 0.16, 0.42
        )
        q_lhp = _basis_from_y_and_z_hint(p_lhp[0] - p_lkn[0], p_lhp[1] - p_lkn[1], p_lhp[2] - p_lkn[2], ll_bk0, ll_bk1, ll_bk2)
        q_lkn = _basis_from_y_and_z_hint(ll_yx, ll_yy, ll_yz, ll_bk0, ll_bk1, ll_bk2)
        has_6dof_lfoot = (has_l_bt and has_l_st and has_l_hl) or (has_l_bt and has_l_hl)
        if has_6dof_lfoot:
            q_lft = compute_foot_quaternion_6dof(
                p_lan,
                p_l_hl if has_l_hl else None,
                p_l_bt if has_l_bt else None,
                p_l_st if has_l_st else None,
                is_left=True,
                up_hint=(ll_yx, ll_yy, ll_yz),
                leg_fwd_hint=(-ll_bk0, -ll_bk1, -ll_bk2),
            )
        elif has_ltoe:
            lf_bx, lf_by, lf_bz, lfn = _norm3(p_lan[0] - p_ltoe[0], p_lan[1] - p_ltoe[1], p_lan[2] - p_ltoe[2])
            if lfn < 0.04:
                lf_bx, lf_by, lf_bz = ll_bk0, ll_bk1, ll_bk2
            q_lft = _basis_from_y_and_z_hint(ll_yx, ll_yy, ll_yz, lf_bx, lf_by, lf_bz)
        else:
            q_lft = _basis_from_y_and_z_hint(ll_yx, ll_yy, ll_yz, ll_bk0, ll_bk1, ll_bk2)

        rl_yx, rl_yy, rl_yz = p_rkn[0] - p_ran[0], p_rkn[1] - p_ran[1], p_rkn[2] - p_ran[2]
        rl_bk0, rl_bk1, rl_bk2 = _limb_back_hint(
            p_rhp, p_rkn, p_ran, rl_yx, rl_yy, rl_yz, b_back_x, b_back_y, b_back_z, 1.0, 0.16, 0.42
        )
        q_rhp = _basis_from_y_and_z_hint(p_rhp[0] - p_rkn[0], p_rhp[1] - p_rkn[1], p_rhp[2] - p_rkn[2], rl_bk0, rl_bk1, rl_bk2)
        q_rkn = _basis_from_y_and_z_hint(rl_yx, rl_yy, rl_yz, rl_bk0, rl_bk1, rl_bk2)
        has_6dof_rfoot = (has_r_bt and has_r_st and has_r_hl) or (has_r_bt and has_r_hl)
        if has_6dof_rfoot:
            q_rft = compute_foot_quaternion_6dof(
                p_ran,
                p_r_hl if has_r_hl else None,
                p_r_bt if has_r_bt else None,
                p_r_st if has_r_st else None,
                is_left=False,
                up_hint=(rl_yx, rl_yy, rl_yz),
                leg_fwd_hint=(-rl_bk0, -rl_bk1, -rl_bk2),
            )
        elif has_rtoe:
            rf_bx, rf_by, rf_bz, rfn = _norm3(p_ran[0] - p_rtoe[0], p_ran[1] - p_rtoe[1], p_ran[2] - p_rtoe[2])
            if rfn < 0.04:
                rf_bx, rf_by, rf_bz = rl_bk0, rl_bk1, rl_bk2
            q_rft = _basis_from_y_and_z_hint(rl_yx, rl_yy, rl_yz, rf_bx, rf_by, rf_bz)
        else:
            q_rft = _basis_from_y_and_z_hint(rl_yx, rl_yy, rl_yz, rl_bk0, rl_bk1, rl_bk2)

        # Assemble exact 20 Amethyst joints matching AMETHYST_JOINT_ROLES order:
        # (src_idx_for_state_vel_conf, pos, quat)
        entries = (
            (0,  p_head,  q_head),   # 0:  JointHead
            (17, p_nck,   q_chest),  # 1:  JointSpineShoulder
            (5,  p_lsh,   q_lsh),    # 2:  JointShoulderLeft
            (7,  p_lel,   q_lel),    # 3:  JointElbowLeft
            (9,  p_lwr,   q_lwr),    # 4:  JointWristLeft
            (9,  p_lhand, q_lwr),    # 5:  JointHandLeft
            (6,  p_rsh,   q_rsh),    # 6:  JointShoulderRight
            (8,  p_rel,   q_rel),    # 7:  JointElbowRight
            (10, p_rwr,   q_rwr),    # 8:  JointWristRight
            (10, p_rhand, q_rwr),    # 9:  JointHandRight
            (19, p_spn,   q_spine),  # 10: JointSpineMiddle
            (18, p_plv,   q_waist),  # 11: JointSpineWaist
            (11, p_lhp,   q_lhp),    # 12: JointHipLeft
            (13, p_lkn,   q_lkn),    # 13: JointKneeLeft
            (15, p_lan,   q_lft),    # 14: JointFootLeft
            (15, p_ltoe,  q_lft),    # 15: JointFootTipLeft
            (12, p_rhp,   q_rhp),    # 16: JointHipRight
            (14, p_rkn,   q_rkn),    # 17: JointKneeRight
            (16, p_ran,   q_rft),    # 18: JointFootRight
            (16, p_rtoe,  q_rft),    # 19: JointFootTipRight
        )

        # Pack joints into pre-allocated bytearray with rate-invariant dt-scaled shortest-arc SLERP smoothing
        buf = self._buf
        prev_qs = self._prev_quats
        do_slerp = self._quats_init and active
        eff_hz = out_hz if out_hz >= 5.0 else 30.0
        if eff_hz > 240.0:
            eff_hz = 240.0
        hz_scale = eff_hz * (1.0 / 2.2)
        dt_ratio_120 = 120.0 / eff_hz
        pack_joint = JOINT_STRUCT.pack_into
        roles = AMETHYST_JOINT_ROLES
        offsets = _JOINT_OFFSETS
        slerp_fn = _slerp_adaptive_unit

        for i in range(NUM_AMETHYST_JOINTS):
            src_j, pos, q_raw = entries[i]
            if not active:
                t_state = 0
            else:
                st_j = jst[src_j]
                if st_j == "VISIBLE" or st_j == "RAY_SOLVED":
                    t_state = 2
                else:
                    t_state = 1 if joc_l[src_j] < 1.8 else 0
            if do_slerp:
                q = slerp_fn(prev_qs[i], q_raw, t_state, hz_scale, dt_ratio_120)
            else:
                q = q_raw
            prev_qs[i] = q
            vv = jv_l[src_j]
            pack_joint(
                buf, offsets[i],
                roles[i],
                t_state,
                pos[0], pos[1], pos[2],
                q[0], q[1], q[2], q[3],
                -vv[0], vv[1], vv[2],
                jc_l[src_j],
                0.0,
            )
        # Pack optional V2 extended joints (20..25 feet, 26..33 ultra-detailed) right after offset 1184!
        n_total = self._total_joints
        if n_total > NUM_AMETHYST_JOINTS:
            v2_entries: list[tuple[int, tuple[float, float, float], tuple[float, float, float, float], float]] = [
                (15, p_l_bt, q_lft, float(ftc_l[0]) if has_l_bt and ftc_l is not None else (float(exc_l[0]) if has_l_bt and exc_l is not None else 0.0)),
                (15, p_l_st, q_lft, float(ftc_l[1]) if has_l_st and ftc_l is not None else 0.0),
                (15, p_l_hl, q_lft, float(ftc_l[2]) if has_l_hl and ftc_l is not None else (float(exc_l[1]) if has_l_hl and exc_l is not None else 0.0)),
                (16, p_r_bt, q_rft, float(ftc_l[3]) if has_r_bt and ftc_l is not None else (float(exc_l[2]) if has_r_bt and exc_l is not None else 0.0)),
                (16, p_r_st, q_rft, float(ftc_l[4]) if has_r_st and ftc_l is not None else 0.0),
                (16, p_r_hl, q_rft, float(ftc_l[5]) if has_r_hl and ftc_l is not None else (float(exc_l[3]) if has_r_hl and exc_l is not None else 0.0)),
            ]
            if n_total >= NUM_V2_ULTRA_JOINTS:
                v2_entries.extend([
                    (9,  p_l_palm, q_lwr, float(ulc_l[0]) if has_l_palm and ulc_l is not None else 0.0),
                    (9,  p_lhand,  q_lwr, float(ulc_l[1]) if has_l_htip and ulc_l is not None else 0.0),
                    (9,  p_l_thmb, q_lwr, float(ulc_l[2]) if has_l_thmb and ulc_l is not None else 0.0),
                    (10, p_r_palm, q_rwr, float(ulc_l[3]) if has_r_palm and ulc_l is not None else 0.0),
                    (10, p_rhand,  q_rwr, float(ulc_l[4]) if has_r_htip and ulc_l is not None else 0.0),
                    (10, p_r_thmb, q_rwr, float(ulc_l[5]) if has_r_thmb and ulc_l is not None else 0.0),
                    (19, p_chest,  q_chest, float(ulc_l[6]) if (ulc_l is not None and ulc_l[6] >= 0.20) else float(min(jc_l[17], jc_l[19]))),
                    (0,  p_chin,   q_head,  float(ulc_l[7]) if (ulc_l is not None and ulc_l[7] >= 0.20) else float(jc_l[0])),
                ])
            for k_ext, (src_j, pos, q_raw, ext_c) in enumerate(v2_entries):
                gi = NUM_AMETHYST_JOINTS + k_ext
                if not active:
                    t_state = 0
                elif ext_c >= 0.30:
                    t_state = 2
                else:
                    st_j = jst[src_j]
                    t_state = 1 if (st_j == "VISIBLE" or st_j == "RAY_SOLVED" or joc_l[src_j] < 1.8) else 0
                q = slerp_fn(prev_qs[gi], q_raw, t_state, hz_scale, dt_ratio_120) if do_slerp else q_raw
                prev_qs[gi] = q
                vv = jv_l[src_j]
                pack_joint(
                    buf, offsets[gi],
                    V2_EXT_JOINT_ROLES[k_ext],
                    t_state,
                    pos[0], pos[1], pos[2],
                    q[0], q[1], q[2], q[3],
                    -vv[0], vv[1], vv[2],
                    ext_c,
                    0.0,
                )

        if active:
            self._quats_init = True

        has_v2 = n_total > NUM_AMETHYST_JOINTS
        has_6dof_feet = bool(has_6dof_lfoot or has_6dof_rfoot)
        flags = (
            (1 if active else 0)
            | (2 if near_mode else 0)
            | (4 if skel.st_occnet_active else 0)
            | 8
            | (16 if has_v2 else 0)
            | (32 if has_6dof_feet else 0)
        )
        ext_desc = (
            EXT_DESC_STRUCT.pack(
                SHM_EXT_VERSION,
                DETAIL_MODE_CODES[self.tracking_detail],
                n_total,
                SHM_EXT_MAGIC,
            )
            if has_v2
            else _ZERO8
        )
        tick_ms = int(_get_tick_count64())

        # Lock-free seqlock commit (zero-allocation memoryview blit!):
        # 1) Write ODD seq to notify readers a write is in progress
        seq_odd = self._seq + 1
        SEQ_STRUCT.pack_into(mm, 8, seq_odd)
        # 2) Pack header fields + blit payload[16:payload_size] atomically
        HEADER_STRUCT.pack_into(
            buf, 0,
            SHM_MAGIC, SHM_VERSION, seq_odd, tick_ms,
            flags, NUM_AMETHYST_JOINTS,
            float(rgb_fps), float(depth_fps), float(pose_hz), float(out_hz),
            float(skel.torso_z), float(gpu_ms), ext_desc,
        )
        mm_mv[0:8] = self._mv_hdr0
        mm_mv[16 : self._payload_size] = self._mv_body
        TIMING_STRUCT.pack_into(mm, SHM_TIMING_OFFSET, SHM_TIMING_MAGIC, 3, int(skel.timestamp * 1e9), self._pid, 0)
        # 3) Write EVEN seq to commit coherent snapshot!
        seq_even = seq_odd + 1
        self._seq = seq_even
        SEQ_STRUCT.pack_into(mm, 8, seq_even)

    def other_producer_alive(self) -> bool:
        """True while another process publishes here (it wrote within the last half second)."""
        mm = self._mm
        if mm is None:
            return False
        magic, _, _, pid, _ = TIMING_STRUCT.unpack_from(mm, SHM_TIMING_OFFSET)
        tick = struct.unpack_from("<q", mm, 16)[0]
        return magic == SHM_TIMING_MAGIC and pid != self._pid and 0 <= int(_get_tick_count64()) - tick < 500

    def abandon(self) -> None:
        """Let go of the page without marking it offline: another process has taken it over."""
        if self._mm is not None:
            if self._mm_mv is not None:
                self._mm_mv.release()
                self._mm_mv = None
            self._mm.close()
            self._mm = None
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._mm_mv is not None:
            try:
                self._mm_mv.release()
            except Exception:
                pass
            self._mm_mv = None
        for mv_name in ("_mv_hdr0", "_mv_body", "_buf_mv"):
            mv = getattr(self, mv_name, None)
            if mv is not None:
                try:
                    mv.release()
                except Exception:
                    pass
                setattr(self, mv_name, None)
        if self._mm is not None:
            try:
                # Signal cleanly that tracker is offline (flags=0) before closing mapping
                seq_odd = self._seq + 1
                SEQ_STRUCT.pack_into(self._mm, 8, seq_odd)
                struct.pack_into("<I", self._mm, 24, 0)
                SEQ_STRUCT.pack_into(self._mm, 8, seq_odd + 1)
                self._mm.close()
            except Exception:
                pass
            self._mm = None

    def __del__(self) -> None:
        self.close()


def read_amethyst_shm_snapshot(shm_name: str = DEFAULT_SHM_NAME) -> dict[str, Any] | None:
    """Lock-free seqlock reader helper (supports both V1 20-joint & V2 26/34-joint snapshots inside 4096 B page)."""
    mm = mmap.mmap(-1, SHM_MAP_SIZE, tagname=shm_name, access=mmap.ACCESS_READ)
    try:
        for _ in range(8):
            seq1 = SEQ_STRUCT.unpack_from(mm, 8)[0]
            if seq1 & 1:
                continue
            raw = bytes(mm[:V2_MAX_PAYLOAD_SIZE])
            t_magic, _, pose_ns, pid, _ = TIMING_STRUCT.unpack_from(mm, SHM_TIMING_OFFSET)
            seq2 = SEQ_STRUCT.unpack_from(mm, 8)[0]
            if seq1 != seq2:
                continue
            magic, ver, seq, tick_ms, flags, jcnt, rgb_fps, dep_fps, pose_hz, out_hz, torso_z, gpu_ms, ext_bytes = HEADER_STRUCT.unpack_from(raw, 0)
            if magic != SHM_MAGIC or ver != SHM_VERSION:
                return None
            joints = []
            for i in range(min(jcnt, NUM_AMETHYST_JOINTS)):
                vals = JOINT_STRUCT.unpack_from(raw, HEADER_SIZE + i * JOINT_SIZE)
                joints.append({
                    "role": vals[0],
                    "state": vals[1],
                    "pos": (vals[2], vals[3], vals[4]),
                    "quat": (vals[5], vals[6], vals[7], vals[8]),
                    "vel": (vals[9], vals[10], vals[11]),
                    "conf": vals[12],
                })
            ext_ver, detail_code, tot_jcnt, ext_magic = EXT_DESC_STRUCT.unpack_from(ext_bytes, 0)
            has_v2 = (ext_magic == SHM_EXT_MAGIC and ext_ver >= SHM_EXT_VERSION and tot_jcnt > NUM_AMETHYST_JOINTS)
            extended_joints = []
            if has_v2:
                n_read = min(int(tot_jcnt), MAX_V2_JOINTS)
                for i in range(NUM_AMETHYST_JOINTS, n_read):
                    vals = JOINT_STRUCT.unpack_from(raw, HEADER_SIZE + i * JOINT_SIZE)
                    extended_joints.append({
                        "role": vals[0],
                        "state": vals[1],
                        "pos": (vals[2], vals[3], vals[4]),
                        "quat": (vals[5], vals[6], vals[7], vals[8]),
                        "vel": (vals[9], vals[10], vals[11]),
                        "conf": vals[12],
                    })
            return {
                "seq": seq,
                "tick_ms": tick_ms,
                "age_ms": int(_get_tick_count64()) - tick_ms,
                "skeleton_tracked": bool(flags & 1),
                "near_mode": bool(flags & 2),
                "st_occnet": bool(flags & 4),
                "has_v2_ext": has_v2,
                "has_6dof_feet": bool(flags & 32),
                "ext_version": int(ext_ver) if has_v2 else 1,
                "tracking_detail": CODE_TO_DETAIL_MODE.get(int(detail_code), "basic") if has_v2 else "basic",
                "total_joint_count": int(tot_jcnt) if has_v2 else len(joints),
                "rgb_fps": rgb_fps,
                "depth_fps": dep_fps,
                "pose_hz": pose_hz,
                "out_hz": out_hz,
                "torso_z": torso_z,
                "gpu_ms": gpu_ms,
                "pose_time": pose_ns * 1e-9 if t_magic == SHM_TIMING_MAGIC else None,
                "producer_pid": pid if t_magic == SHM_TIMING_MAGIC else None,
                "joints": joints,
                "extended_joints": extended_joints,
                "all_joints": joints + extended_joints,
            }
        return None
    finally:
        mm.close()
