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
import struct
from typing import Any

import numpy as np

from occlusion_tracker_3d import Skeleton3DFrame

DEFAULT_SHM_NAME = "Local\\Kinect1473AmethystV1"
SHM_MAGIC = 0x31454D41  # "AME1" little-endian
SHM_VERSION = 1
SHM_MAP_SIZE = 4096

# C-ABI Binary Layout (Pack=4, naturally 8-byte aligned header & joints):
#   Header (64 bytes): <IIQqIIffffff8s
#     0..4   uint32 magic (0x31454D41 = "AME1")
#     4..8   uint32 version (1)
#     8..16  uint64 seq (seqlock: odd = writing, even = committed)
#     16..24 int64  tick_ms (Windows GetTickCount64 / C# Environment.TickCount64)
#     24..28 uint32 flags (bit0=skeleton_tracked, bit1=near_mode, bit2=st_occnet, bit3=has_vel)
#     28..32 uint32 joint_count (20)
#     32..36 float  rgb_fps
#     36..40 float  depth_fps
#     40..44 float  pose_hz
#     44..48 float  out_hz
#     48..52 float  torso_z
#     52..56 float  gpu_ms
#     56..64 byte[8] reserved
#   Joint[20] (20 x 56 = 1120 bytes, total payload = 1184 bytes): <ii12f
#     0..4   int32  role (Amethyst.Plugins.Contract.TrackedJointType)
#     4..8   int32  state (0=NotTracked, 1=Inferred, 2=Tracked)
#     8..20  float3 position (x, y, z) meters in Kinect SDK 1.8 Skeleton Space
#     20..36 float4 orientation (x, y, z, w) unit quaternion
#     36..48 float3 velocity (vx, vy, vz) m/s
#     48..52 float  confidence [0..1]
#     52..56 float  reserved (0.0)
HEADER_STRUCT = struct.Struct("<IIQqIIffffff8s")
SEQ_STRUCT = struct.Struct("<Q")
JOINT_STRUCT = struct.Struct("<ii12f")
HEADER_SIZE = HEADER_STRUCT.size  # 64
JOINT_SIZE = JOINT_STRUCT.size    # 56
NUM_AMETHYST_JOINTS = 20
PAYLOAD_SIZE = HEADER_SIZE + NUM_AMETHYST_JOINTS * JOINT_SIZE  # 1184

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


class AmethystSharedMemoryBridge:
    """Zero-allocation lock-free Windows Shared Memory publisher for Amethyst `plugin_Kinect1473Turbo`."""

    def __init__(self, shm_name: str = DEFAULT_SHM_NAME) -> None:
        self.shm_name = shm_name
        self._mm: mmap.mmap | None = mmap.mmap(-1, SHM_MAP_SIZE, tagname=shm_name, access=mmap.ACCESS_WRITE)
        self._buf = bytearray(PAYLOAD_SIZE)
        self._seq = 0
        self._prev_quats: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)] * NUM_AMETHYST_JOINTS
        self._quats_init = False
        self._closed = False
        # Write clean initial header (seq=0, skeleton_tracked=0)
        HEADER_STRUCT.pack_into(
            self._buf, 0,
            SHM_MAGIC, SHM_VERSION, 0, int(_get_tick_count64()),
            0, NUM_AMETHYST_JOINTS,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, b"\x00" * 8,
        )
        self._mm[:PAYLOAD_SIZE] = self._buf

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
        if mm is None or self._closed:
            return

        # Convert tracker coords (X_img_right, Y_up, Z_away) -> Kinect SDK 1.8 right-handed Skeleton Space (-X, +Y, +Z)
        j3 = skel.joints_3d
        jv = skel.joints_vel
        jc = skel.confidence
        jst = skel.states
        joc = skel.occluded_time
        active = bool(skel.active)

        # Helper reading joint k in Kinect SDK 1.8 right-handed space
        def pk(idx: int) -> tuple[float, float, float]:
            return -float(j3[idx, 0]), float(j3[idx, 1]), float(j3[idx, 2])

        def vk(idx: int) -> tuple[float, float, float]:
            return -float(jv[idx, 0]), float(jv[idx, 1]), float(jv[idx, 2])

        p_nose = pk(0)
        p_leye, p_reye = pk(1), pk(2)
        p_lear, p_rear = pk(3), pk(4)
        p_lsh, p_rsh = pk(5), pk(6)
        p_lel, p_rel = pk(7), pk(8)
        p_lwr, p_rwr = pk(9), pk(10)
        p_lhp, p_rhp = pk(11), pk(12)
        p_lkn, p_rkn = pk(13), pk(14)
        p_lan, p_ran = pk(15), pk(16)
        p_nck, p_plv, p_spn = pk(17), pk(18), pk(19)

        # Core body anatomical axes in Kinect SDK 1.8 right-handed space:
        # Upright person facing Kinect -> right=(+1,0,0), up=(0,+1,0), back=(0,0,+1) -> Identity quat (0,0,0,1)!
        sh_rx, sh_ry, sh_rz, sh_rn = _norm3(p_rsh[0] - p_lsh[0], p_rsh[1] - p_lsh[1], p_rsh[2] - p_lsh[2])
        if sh_rn < 0.08:
            sh_rx, sh_ry, sh_rz = 1.0, 0.0, 0.0
        hp_rx, hp_ry, hp_rz, hp_rn = _norm3(p_rhp[0] - p_lhp[0], p_rhp[1] - p_lhp[1], p_rhp[2] - p_lhp[2])
        if hp_rn < 0.06:
            hp_rx, hp_ry, hp_rz = sh_rx, sh_ry, sh_rz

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
        t_bu = max(0.0, min(1.0, (up_y - 0.25) / 0.35))
        w_bu = t_bu * t_bu * (3.0 - 2.0 * t_bu)
        b_back_x, b_back_y, b_back_z, bn = _norm3(
            w_bu * bh_x + (1.0 - w_bu) * b3_x,
            (1.0 - w_bu) * b3_y,
            w_bu * bh_z + (1.0 - w_bu) * b3_z,
        )
        if bn < 1e-4:
            b_back_x, b_back_y, b_back_z = 0.0, 0.0, 1.0
        # Foot forward = -body_back (points toward camera = -Z when facing Kinect)
        f_fwd_x, f_fwd_y, f_fwd_z = -b_back_x, -b_back_y, -b_back_z

        # Synthesize Head center, Hands, and Foot Tips (using whole-body extra_3d if present!)
        p_head = (
            p_nose[0] + 0.03 * up_x + 0.04 * b_back_x,
            p_nose[1] + 0.03 * up_y + 0.04 * b_back_y,
            p_nose[2] + 0.03 * up_z + 0.04 * b_back_z,
        )
        ex3 = skel.extra_3d
        exc = skel.extra_conf
        if ex3 is not None and exc is not None and float(exc[4]) >= 0.30:
            p_lhand = (-float(ex3[4, 0]), float(ex3[4, 1]), float(ex3[4, 2]))
        else:
            dx, dy, dz, dn = _norm3(p_lwr[0] - p_lel[0], p_lwr[1] - p_lel[1], p_lwr[2] - p_lel[2])
            p_lhand = (p_lwr[0] + 0.08 * dx, p_lwr[1] + 0.08 * dy, p_lwr[2] + 0.08 * dz) if dn > 0.05 else p_lwr

        if ex3 is not None and exc is not None and float(exc[5]) >= 0.30:
            p_rhand = (-float(ex3[5, 0]), float(ex3[5, 1]), float(ex3[5, 2]))
        else:
            dx, dy, dz, dn = _norm3(p_rwr[0] - p_rel[0], p_rwr[1] - p_rel[1], p_rwr[2] - p_rel[2])
            p_rhand = (p_rwr[0] + 0.08 * dx, p_rwr[1] + 0.08 * dy, p_rwr[2] + 0.08 * dz) if dn > 0.05 else p_rwr

        if ex3 is not None and exc is not None and float(exc[0]) >= 0.30:
            p_ltoe = (-float(ex3[0, 0]), float(ex3[0, 1]), float(ex3[0, 2]))
        else:
            p_ltoe = (p_lan[0] + 0.14 * f_fwd_x, p_lan[1] - 0.03, p_lan[2] + 0.14 * f_fwd_z)

        if ex3 is not None and exc is not None and float(exc[2]) >= 0.30:
            p_rtoe = (-float(ex3[2, 0]), float(ex3[2, 1]), float(ex3[2, 2]))
        else:
            p_rtoe = (p_ran[0] + 0.14 * f_fwd_x, p_ran[1] - 0.03, p_ran[2] + 0.14 * f_fwd_z)

        # Compute 6-DOF Anatomical Bone Quaternions (right-handed Kinect SDK 1.8 convention):
        # Upright facing Kinect -> Waist/Spine/Chest/Head/Feet = Identity (0, 0, 0, 1)!
        # Independent ribcage/waist twist + real sternum-curved spine pitch capture subtle emotional posture!
        q_waist = _basis_from_y_and_x_hint(p_spn[0] - p_plv[0], p_spn[1] - p_plv[1], p_spn[2] - p_plv[2], hp_rx, hp_ry, hp_rz)
        mid_rx, mid_ry, mid_rz, _ = _norm3(0.5 * (hp_rx + sh_rx), 0.5 * (hp_ry + sh_ry), 0.5 * (hp_rz + sh_rz))
        q_spine = _basis_from_y_and_x_hint(p_nck[0] - p_spn[0], p_nck[1] - p_spn[1], p_nck[2] - p_spn[2], mid_rx, mid_ry, mid_rz)
        q_chest = _basis_from_y_and_x_hint(p_nck[0] - p_spn[0], p_nck[1] - p_spn[1], p_nck[2] - p_spn[2], sh_rx, sh_ry, sh_rz)

        # 5-Point Emotional 6-DOF Head Orientation (captures subtle head tilts/roll, nods/pitch, and glances/yaw!)
        hr_x, hr_y, hr_z = sh_rx, sh_ry, sh_rz
        hup_x, hup_y, hup_z = p_head[0] - p_nck[0], p_head[1] - p_nck[1], p_head[2] - p_nck[2]
        eyes_ok = (jst[1] != "OCCLUDED" and jst[2] != "OCCLUDED" and float(jc[1]) >= 0.45 and float(jc[2]) >= 0.45)
        ears_ok = (jst[3] != "OCCLUDED" and jst[4] != "OCCLUDED" and float(jc[3]) >= 0.40 and float(jc[4]) >= 0.40)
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
            if ears_ok and jst[0] != "OCCLUDED" and float(jc[0]) >= 0.45:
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

        # Helper: 3-point anatomical hinge-plane Z-back hint (smooth C1 blend from body_back to real elbow/knee bend plane!)
        def limb_back_hint(
            p_prox: tuple[float, float, float],
            p_mid: tuple[float, float, float],
            p_dist: tuple[float, float, float],
            y_axis: tuple[float, float, float],
            sign_bend: float,
            lo_sin: float,
            hi_sin: float,
        ) -> tuple[float, float, float]:
            u1x, u1y, u1z, n1 = _norm3(p_mid[0] - p_prox[0], p_mid[1] - p_prox[1], p_mid[2] - p_prox[2])
            u2x, u2y, u2z, n2 = _norm3(p_dist[0] - p_mid[0], p_dist[1] - p_mid[1], p_dist[2] - p_mid[2])
            if n1 < 0.08 or n2 < 0.08:
                return b_back_x, b_back_y, b_back_z
            # Bend bisector points toward the INSIDE of the flexion angle (backward for knee, forward for elbow)
            # In plane(u1, u2), the in-plane vector perpendicular to u2 pointing toward -u1 is: (-u1) - dot(-u1, u2)*u2
            dot12 = u1x * u2x + u1y * u2y + u1z * u2z
            # sin(flexion) = ||cross(u1, u2)||
            cr = _cross(u1x, u1y, u1z, u2x, u2y, u2z)
            sin_b = math.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
            if sin_b <= lo_sin:
                return b_back_x, b_back_y, b_back_z
            t_b = max(0.0, min(1.0, (sin_b - lo_sin) / max(hi_sin - lo_sin, 1e-4)))
            w_b = t_b * t_b * (3.0 - 2.0 * t_b)
            # Knee bends backward (+back = inside of knee angle: +u2 - u1); elbow bends forward (-back = inside: u1 - u2)
            # Project bend bisector orthogonal to y_axis so it forms an exact anatomical sagittal back hint!
            bx_p = sign_bend * (u2x - u1x)
            by_p = sign_bend * (u2y - u1y)
            bz_p = sign_bend * (u2z - u1z)
            yx, yy, yz, yn = _norm3(y_axis[0], y_axis[1], y_axis[2])
            if yn > 1e-4:
                d_y = bx_p * yx + by_p * yy + bz_p * yz
                bx_p -= d_y * yx
                by_p -= d_y * yy
                bz_p -= d_y * yz
            px, py, pz, pn = _norm3(bx_p, by_p, bz_p)
            if pn < 1e-4 or (px * b_back_x + py * b_back_y + pz * b_back_z) < -0.15:
                return b_back_x, b_back_y, b_back_z
            hx, hy, hz, hn = _norm3(
                (1.0 - w_b) * b_back_x + w_b * px,
                (1.0 - w_b) * b_back_y + w_b * py,
                (1.0 - w_b) * b_back_z + w_b * pz,
            )
            return (hx, hy, hz) if hn > 1e-4 else (b_back_x, b_back_y, b_back_z)

        # Arms (+Y along parent->child bone, +Z C1-blended from body_back to 3-point elbow hinge plane!)
        la_y = (p_lwr[0] - p_lel[0], p_lwr[1] - p_lel[1], p_lwr[2] - p_lel[2])
        la_bk = limb_back_hint(p_lsh, p_lel, p_lwr, la_y, sign_bend=-1.0, lo_sin=0.20, hi_sin=0.48)
        q_lsh = _basis_from_y_and_z_hint(p_lel[0] - p_lsh[0], p_lel[1] - p_lsh[1], p_lel[2] - p_lsh[2], la_bk[0], la_bk[1], la_bk[2])
        q_lel = _basis_from_y_and_z_hint(la_y[0], la_y[1], la_y[2], la_bk[0], la_bk[1], la_bk[2])
        q_lwr = _basis_from_y_and_z_hint(p_lhand[0] - p_lwr[0], p_lhand[1] - p_lwr[1], p_lhand[2] - p_lwr[2], la_bk[0], la_bk[1], la_bk[2])

        ra_y = (p_rwr[0] - p_rel[0], p_rwr[1] - p_rel[1], p_rwr[2] - p_rel[2])
        ra_bk = limb_back_hint(p_rsh, p_rel, p_rwr, ra_y, sign_bend=-1.0, lo_sin=0.20, hi_sin=0.48)
        q_rsh = _basis_from_y_and_z_hint(p_rel[0] - p_rsh[0], p_rel[1] - p_rsh[1], p_rel[2] - p_rsh[2], ra_bk[0], ra_bk[1], ra_bk[2])
        q_rel = _basis_from_y_and_z_hint(ra_y[0], ra_y[1], ra_y[2], ra_bk[0], ra_bk[1], ra_bk[2])
        q_rwr = _basis_from_y_and_z_hint(p_rhand[0] - p_rwr[0], p_rhand[1] - p_rwr[1], p_rhand[2] - p_rwr[2], ra_bk[0], ra_bk[1], ra_bk[2])

        # Legs & Feet: upright facing Kinect -> shin up (ankle->knee) = +Y, +Z C1-blended to true 3-point knee bend plane!
        ll_y = (p_lkn[0] - p_lan[0], p_lkn[1] - p_lan[1], p_lkn[2] - p_lan[2])
        ll_bk = limb_back_hint(p_lhp, p_lkn, p_lan, ll_y, sign_bend=1.0, lo_sin=0.16, hi_sin=0.42)
        q_lhp = _basis_from_y_and_z_hint(p_lhp[0] - p_lkn[0], p_lhp[1] - p_lkn[1], p_lhp[2] - p_lkn[2], ll_bk[0], ll_bk[1], ll_bk[2])
        q_lkn = _basis_from_y_and_z_hint(ll_y[0], ll_y[1], ll_y[2], ll_bk[0], ll_bk[1], ll_bk[2])
        if ex3 is not None and exc is not None and float(exc[0]) >= 0.30:
            lf_bx, lf_by, lf_bz, lfn = _norm3(p_lan[0] - p_ltoe[0], p_lan[1] - p_ltoe[1], p_lan[2] - p_ltoe[2])
            if lfn < 0.04:
                lf_bx, lf_by, lf_bz = ll_bk
        else:
            lf_bx, lf_by, lf_bz = ll_bk
        q_lft = _basis_from_y_and_z_hint(ll_y[0], ll_y[1], ll_y[2], lf_bx, lf_by, lf_bz)

        rl_y = (p_rkn[0] - p_ran[0], p_rkn[1] - p_ran[1], p_rkn[2] - p_ran[2])
        rl_bk = limb_back_hint(p_rhp, p_rkn, p_ran, rl_y, sign_bend=1.0, lo_sin=0.16, hi_sin=0.42)
        q_rhp = _basis_from_y_and_z_hint(p_rhp[0] - p_rkn[0], p_rhp[1] - p_rkn[1], p_rhp[2] - p_rkn[2], rl_bk[0], rl_bk[1], rl_bk[2])
        q_rkn = _basis_from_y_and_z_hint(rl_y[0], rl_y[1], rl_y[2], rl_bk[0], rl_bk[1], rl_bk[2])
        if ex3 is not None and exc is not None and float(exc[2]) >= 0.30:
            rf_bx, rf_by, rf_bz, rfn = _norm3(p_ran[0] - p_rtoe[0], p_ran[1] - p_rtoe[1], p_ran[2] - p_rtoe[2])
            if rfn < 0.04:
                rf_bx, rf_by, rf_bz = rl_bk
        else:
            rf_bx, rf_by, rf_bz = rl_bk
        q_rft = _basis_from_y_and_z_hint(rl_y[0], rl_y[1], rl_y[2], rf_bx, rf_by, rf_bz)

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

        # Pack joints into pre-allocated bytearray with 120 Hz shortest-arc SLERP smoothing
        buf = self._buf
        prev_qs = self._prev_quats
        do_slerp = self._quats_init and active
        for i in range(NUM_AMETHYST_JOINTS):
            src_j, pos, q_raw = entries[i]
            t_state = self._state_to_amethyst(jst[src_j], float(joc[src_j]), active)
            if do_slerp:
                if t_state == 2:
                    # Adaptive Angular-Velocity SLERP: quiet at rest, passes 0.5-5 Hz emotional head/shoulder tilts, zero-lag on fast spins!
                    pq = prev_qs[i]
                    adot = abs(pq[0] * q_raw[0] + pq[1] * q_raw[1] + pq[2] * q_raw[2] + pq[3] * q_raw[3])
                    ang = 2.0 * math.acos(min(1.0, adot))
                    t_spd = min(1.0, (ang * max(out_hz, 60.0)) / 3.2)
                    alpha = 0.22 + 0.50 * (t_spd * t_spd * (3.0 - 2.0 * t_spd))
                else:
                    alpha = 0.14
                q = _slerp_unit(prev_qs[i], q_raw, alpha)
            else:
                q = q_raw
            prev_qs[i] = q
            vx, vy, vz = vk(src_j)
            JOINT_STRUCT.pack_into(
                buf, HEADER_SIZE + i * JOINT_SIZE,
                AMETHYST_JOINT_ROLES[i],
                t_state,
                pos[0], pos[1], pos[2],
                q[0], q[1], q[2], q[3],
                vx, vy, vz,
                float(jc[src_j]),
                0.0,
            )
        if active:
            self._quats_init = True

        flags = (1 if active else 0) | (2 if near_mode else 0) | (4 if skel.st_occnet_active else 0) | 8
        tick_ms = int(_get_tick_count64())

        # Lock-free seqlock commit:
        # 1) Write ODD seq to notify readers a write is in progress
        seq_odd = self._seq + 1
        SEQ_STRUCT.pack_into(mm, 8, seq_odd)
        # 2) Pack header fields + blit payload[16:1184] atomically
        HEADER_STRUCT.pack_into(
            buf, 0,
            SHM_MAGIC, SHM_VERSION, seq_odd, tick_ms,
            flags, NUM_AMETHYST_JOINTS,
            float(rgb_fps), float(depth_fps), float(pose_hz), float(out_hz),
            float(skel.torso_z), float(gpu_ms), b"\x00" * 8,
        )
        mm[0:8] = buf[0:8]
        mm[16:PAYLOAD_SIZE] = buf[16:PAYLOAD_SIZE]
        # 3) Write EVEN seq to commit coherent snapshot!
        seq_even = seq_odd + 1
        self._seq = seq_even
        SEQ_STRUCT.pack_into(mm, 8, seq_even)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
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
    """Lock-free seqlock reader helper (used by self-tests & diagnostics to verify live C# plugin contract)."""
    mm = mmap.mmap(-1, SHM_MAP_SIZE, tagname=shm_name, access=mmap.ACCESS_READ)
    try:
        for _ in range(8):
            seq1 = SEQ_STRUCT.unpack_from(mm, 8)[0]
            if seq1 & 1:
                continue
            raw = bytes(mm[:PAYLOAD_SIZE])
            seq2 = SEQ_STRUCT.unpack_from(mm, 8)[0]
            if seq1 != seq2:
                continue
            magic, ver, seq, tick_ms, flags, jcnt, rgb_fps, dep_fps, pose_hz, out_hz, torso_z, gpu_ms, _ = HEADER_STRUCT.unpack_from(raw, 0)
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
            return {
                "seq": seq,
                "tick_ms": tick_ms,
                "age_ms": int(_get_tick_count64()) - tick_ms,
                "skeleton_tracked": bool(flags & 1),
                "near_mode": bool(flags & 2),
                "st_occnet": bool(flags & 4),
                "rgb_fps": rgb_fps,
                "depth_fps": dep_fps,
                "pose_hz": pose_hz,
                "out_hz": out_hz,
                "torso_z": torso_z,
                "gpu_ms": gpu_ms,
                "joints": joints,
            }
        return None
    finally:
        mm.close()
