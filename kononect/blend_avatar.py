"""Pure-Python `.glb`/`.gltf` & Blender `.blend` Rigged Avatar Loader + 60 FPS Per-Pixel UV Rasterizer (`kononect.blend_avatar`).

Supports BOTH:
  1. **glTF 2.0 (`.glb`, `.gltf`, and Sketchfab `.zip` bundles)** — parses embedded meshes, `TEXCOORD_0`
     UVs, PBR `baseColorTexture` PNG/JPEG atlases, `JOINTS_0`/`WEIGHTS_0` skinning weights, and node/bone
     rest transforms cleanly in pure Python + NumPy + OpenCV.
  2. **Blender 3.x / 4.x (`.blend`)** — parses Blender's self-describing `DNA1` SDNA schema directly
     with zero Blender installation required (supports `MirrorModifierData`, `UVMap`, `MDeformVert`,
     and Auto-Rig Pro / Mixamo / Rigify bones).

Real-Time Rendering:
  - 16-bone Forward-Kinematics-chained Linear Blend Skinning (LBS) driven live by Kononect's 20-joint
    3D skeleton (single Kinect or Multikonnect).
  - Compiled Numba `@njit` per-pixel UV-textured Z-buffered triangle rasterizer. Without Numba (the
    standalone `KononectStudio` EXE) an OpenCV painter's-algorithm fallback draws flat per-triangle colors.

Handedness:
  Avatar meshes are stored with the character's LEFT side at -X, facing -Z ("native" space). In Kononect's
  world (X right, Y up, Z away from the camera) an unmirrored person facing the camera has their left side
  at +X, so skinning reflects X on the way in and out. See `skin_to_skeleton(native_handed=...)`.

Credits & Attribution:
  - Hatsune Miku - Plush Character, Rigged by Avri (`@Avrigami`, CC Attribution 4.0):
    https://sketchfab.com/3d-models/hatsune-miku-plush-character-rigged-ecb988999b524f9dbec7246e89d40a3d
  - Hatsune Miku - Idle Animation by `fatymazali` (CC Attribution 4.0):
    https://sketchfab.com/3d-models/hatsune-miku-idle-animation-b06131c534314462b43005a404c6e84b
  - Hatsune Miku 10th Edition Rig by Keven (`@keyframechef`, non-commercial personal local use only;
    not redistributed in repository):
    https://keyframechef.gumroad.com/l/Miku10thEdition
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import re
import os
from pathlib import Path
import struct
import sys
import threading
import zipfile
from typing import Any

import cv2
import numpy as np

try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]


def _maybe_njit(fn):
    return _njit(nogil=True, cache=True, fastmath=True)(fn) if _njit is not None else fn


_NUM_LBS_BONES = 16
_BONE_JOINT_PAIRS: tuple[tuple[int, int], ...] = (
    (18, 19),  # 0: pelvis / lower spine
    (19, 17),  # 1: chest / upper spine
    (17, 0),   # 2: neck
    (17, 0),   # 3: head + hair + twintails
    (17, 5),   # 4: l_shoulder
    (17, 6),   # 5: r_shoulder
    (5, 7),    # 6: l_upper_arm
    (7, 9),    # 7: l_forearm
    (7, 9),    # 8: l_hand
    (6, 8),    # 9: r_upper_arm
    (8, 10),   # 10: r_forearm
    (8, 10),   # 11: r_hand
    (11, 13),  # 12: l_thigh
    (13, 15),  # 13: l_shin + foot
    (12, 14),  # 14: r_thigh
    (14, 16),  # 15: r_shin + foot
)


_BONE_PARENT: tuple[int, ...] = (-1, 0, 1, 2, 1, 1, 4, 6, 7, 5, 9, 10, 0, 12, 0, 14)
_LR_SWAP_20 = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17, 18, 19], dtype=np.int64)
_ANKLE_TO_SOLE_M = 0.07


def estimate_skeleton_height_m(joints_3d: np.ndarray, joint_ok: np.ndarray | None = None) -> float:
    """Standing height from bone lengths (pose-independent), falling back to 1.70 m when too little is tracked."""
    j = np.asarray(joints_3d[:20], dtype=np.float32)
    ok = np.ones(20, dtype=bool) if joint_ok is None else joint_ok

    def seg(a: int, b: int) -> float | None:
        return float(np.linalg.norm(j[a] - j[b])) if (ok[a] and ok[b]) else None

    legs = [t + s for t, s in ((seg(11, 13), seg(13, 15)), (seg(12, 14), seg(14, 16))) if t is not None and s is not None]
    torso = seg(17, 18)
    if not legs or torso is None:
        return 1.70
    head = seg(17, 0)
    # neck->nose plus nose->crown, and ankle->sole
    h = float(np.mean(legs)) + torso + (head if head is not None else 0.20) + 0.14 + _ANKLE_TO_SOLE_M
    return float(np.clip(h, 0.95, 2.15))


def _map_vgroup_to_lbs_bone(vg_name: str) -> int:
    """Map Auto-Rig Pro / Mixamo / MMD / VRM / Rigify bone names to Kononect's 16 canonical LBS bones."""
    n = vg_name.strip().lower()
    # The ending decides; only then look inside the name ("ball_r" contains "l_", "hair_l" contains "r_")
    is_l = n.endswith((".l", "_l", "-l", " l"))
    is_r = n.endswith((".r", "_r", "-r", " r"))
    if not (is_l or is_r):
        is_l = "left" in n or "左" in n or re.search(r"(?<![a-z])l[._]", n) is not None
        is_r = not is_l and ("right" in n or "右" in n or re.search(r"(?<![a-z])r[._]", n) is not None)

    # Before the head: "forearm" contains "ear"
    if any(k in n for k in ("forearm", "lowerarm", "lower_arm", "elbow", "ひじ", "肘")):
        return 7 if is_l else (10 if is_r else 1)
    if any(k in n for k in ("head", "face", "eye", "jaw", "hair", "tail", "ribbon", "頭", "髪", "ツイン")) or re.search(r"(?<![a-z])ears?(?![a-z])", n):
        return 3
    if "neck" in n or "首" in n:
        return 2
    if any(k in n for k in ("spine_03", "spine3", "spine_02", "spine2", "spine1", "chest", "upper_spine", "torso", "upperbody", "上半身")):
        return 1
    if any(k in n for k in ("root", "hips", "pelvis", "spine", "skirt", "lowerbody", "センター", "下半身")):
        return 0
    if "shoulder" in n or "clavicle" in n or "肩" in n:
        return 4 if is_l else (5 if is_r else 1)
    if any(k in n for k in ("hand", "wrist", "thumb", "index", "middle", "ring", "pinky", "finger", "手首", "指")):
        return 8 if is_l else (11 if is_r else 1)
    if any(k in n for k in ("arm", "upperarm", "bicep", "腕")):
        return 6 if is_l else (9 if is_r else 1)
    if any(k in n for k in ("thigh", "upleg", "upperleg", "upper_leg", "hip", "足", "太もも")):
        return 12 if is_l else (14 if is_r else 0)
    if any(k in n for k in ("leg", "shin", "calf", "knee", "foot", "ankle", "toe", "shoe", "ひざ", "足首")) or re.search(r"(?<![a-z])ball(?![a-z])", n):
        return 13 if is_l else (15 if is_r else 0)
    return 0


def _swap_lr_name(name: str) -> str:
    for a, b in ((".l", ".r"), (".r", ".l"), (".L", ".R"), (".R", ".L")):
        if name.endswith(a):
            return name[: -len(a)] + b
    return name


def _blender_to_kononect_xyz(pts_b: np.ndarray) -> np.ndarray:
    """Right-handed (det=+1) map: Blender (+X left, -Y fwd, +Z up) -> Kononect (-X left, -Z fwd, +Y up)."""
    out = np.empty_like(pts_b, dtype=np.float32)
    out[..., 0] = -pts_b[..., 0]
    out[..., 1] = pts_b[..., 2]
    out[..., 2] = pts_b[..., 1]
    return out


def _gltf_to_kononect_xyz(pts_g: np.ndarray) -> np.ndarray:
    """Right-handed (det=+1) map: glTF (+X left, +Y up, +Z fwd) -> Kononect (-X left, +Y up, -Z fwd)."""
    out = np.empty_like(pts_g, dtype=np.float32)
    out[..., 0] = -pts_g[..., 0]
    out[..., 1] = pts_g[..., 1]
    out[..., 2] = -pts_g[..., 2]
    return out


def _orthonormal_basis_from_dir(d: np.ndarray, ref_fwd: np.ndarray) -> np.ndarray:
    y = np.asarray(d, dtype=np.float32)
    yn = float(np.linalg.norm(y))
    y = (y / yn) if yn >= 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    f = np.asarray(ref_fwd, dtype=np.float32)
    f = f - float(np.dot(f, y)) * y
    fn = float(np.linalg.norm(f))
    if fn < 1e-4:
        alt = np.array([0.0, 0.0, -1.0], dtype=np.float32) if abs(float(y[2])) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        f = alt - float(np.dot(alt, y)) * y
        fn = max(float(np.linalg.norm(f)), 1e-6)
    f = f / fn
    x = np.cross(y, f)
    x = x / max(float(np.linalg.norm(x)), 1e-6)
    f = np.cross(x, y)
    return np.stack([x, y, f], axis=1).astype(np.float32)


def _place_pivots(b_head: np.ndarray, found: dict[int, list[np.ndarray]] | list[list[np.ndarray]]) -> None:
    """Put each body part's pivot where it joins its parent, in place.

    Several rig bones can belong to one part: knee and foot to the shin, wrist and fingers to the hand, skull and hair
    to the head. The part turns about the one next to its parent; their average would be somewhere inside the limb.
    """
    thighs = [min(found[b], key=lambda q: -float(q[1])) for b in (12, 14) if len(found[b])]
    if len(found[0]):
        hips = np.mean(thighs, axis=0) if thighs else b_head[0]
        b_head[0] = min(found[0], key=lambda q: float(np.linalg.norm(q - hips)))
    for b in (1, 12, 14, 2, 4, 5, 3, 6, 9, 7, 10, 8, 11, 13, 15):        # parents before children
        if len(found[b]):
            par = b_head[_BONE_PARENT[b]]
            b_head[b] = min(found[b], key=lambda q: float(np.linalg.norm(q - par)))


def _swing(a: np.ndarray, b: np.ndarray, axis_if_opposite: np.ndarray) -> np.ndarray:
    """Smallest rotation that turns direction `a` into direction `b`."""
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    b = b / max(float(np.linalg.norm(b)), 1e-9)
    c = float(np.dot(a, b))
    v = np.cross(a, b)
    if c < -0.9999:
        k = axis_if_opposite - float(np.dot(axis_if_opposite, a)) * a
        k = k / max(float(np.linalg.norm(k)), 1e-9)
        return (2.0 * np.outer(k, k) - np.eye(3)).astype(np.float32)
    K = np.array(((0.0, -v[2], v[1]), (v[2], 0.0, -v[0]), (-v[1], v[0], 0.0)))
    return (np.eye(3) + K + K @ K / (1.0 + c)).astype(np.float32)


@_maybe_njit
def _lbs_skin_njit(
    verts_rest: np.ndarray,
    skin_idx: np.ndarray,
    skin_w: np.ndarray,
    bone_rest_head: np.ndarray,
    R_delta: np.ndarray,
    p_live: np.ndarray,
    b_scale: np.ndarray,
) -> np.ndarray:
    """Fast Numba 4-bone Linear Blend Skinning (~0.15 ms for 10k verts vs ~12 ms in NumPy einsum!)."""
    n_v = verts_rest.shape[0]
    v_out = np.zeros((n_v, 3), dtype=np.float32)
    for i in range(n_v):
        vx = verts_rest[i, 0]
        vy = verts_rest[i, 1]
        vz = verts_rest[i, 2]
        ox = np.float32(0.0)
        oy = np.float32(0.0)
        oz = np.float32(0.0)
        for k in range(4):
            w = skin_w[i, k]
            if w > 1e-4:
                b = skin_idx[i, k]
                rx = vx - bone_rest_head[b, 0]
                ry = vy - bone_rest_head[b, 1]
                rz = vz - bone_rest_head[b, 2]
                sc = b_scale[b]
                tx = (R_delta[b, 0, 0] * rx + R_delta[b, 0, 1] * ry + R_delta[b, 0, 2] * rz) * sc + p_live[b, 0]
                ty = (R_delta[b, 1, 0] * rx + R_delta[b, 1, 1] * ry + R_delta[b, 1, 2] * rz) * sc + p_live[b, 1]
                tz = (R_delta[b, 2, 0] * rx + R_delta[b, 2, 1] * ry + R_delta[b, 2, 2] * rz) * sc + p_live[b, 2]
                ox += w * tx
                oy += w * ty
                oz += w * tz
        v_out[i, 0] = ox
        v_out[i, 1] = oy
        v_out[i, 2] = oz
    return v_out


@_maybe_njit
def _project_and_shade_njit(
    verts_w: np.ndarray,
    tris: np.ndarray,
    cam_pos: np.ndarray,
    r_cam: np.ndarray,
    f_px: float,
    cx_o: float,
    cy_o: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused camera projection + per-triangle Lambert shading (~0.25 ms for 13k tris!)."""
    n_v = verts_w.shape[0]
    su = np.empty(n_v, dtype=np.float32)
    sv = np.empty(n_v, dtype=np.float32)
    vz = np.empty(n_v, dtype=np.float32)
    cpx = cam_pos[0]; cpy = cam_pos[1]; cpz = cam_pos[2]
    r00 = r_cam[0, 0]; r01 = r_cam[0, 1]; r02 = r_cam[0, 2]
    r10 = r_cam[1, 0]; r11 = r_cam[1, 1]; r12 = r_cam[1, 2]
    r20 = r_cam[2, 0]; r21 = r_cam[2, 1]; r22 = r_cam[2, 2]
    ff = np.float32(f_px); cx = np.float32(cx_o); cy = np.float32(cy_o)
    for i in range(n_v):
        dx = verts_w[i, 0] - cpx
        dy = verts_w[i, 1] - cpy
        dz = verts_w[i, 2] - cpz
        xc = r00 * dx + r01 * dy + r02 * dz
        yc = r10 * dx + r11 * dy + r12 * dz
        zc = r20 * dx + r21 * dy + r22 * dz
        vz[i] = zc
        denom = zc if zc > np.float32(0.14) else np.float32(0.14)
        inv_z = ff / denom
        su[i] = xc * inv_z + cx
        sv[i] = -yc * inv_z + cy

    n_f = tris.shape[0]
    tri_shade = np.empty(n_f, dtype=np.float32)
    lx = np.float32(-0.26); ly = np.float32(0.62); lz = np.float32(-0.74)
    for fi in range(n_f):
        i0 = tris[fi, 0]; i1 = tris[fi, 1]; i2 = tris[fi, 2]
        e1x = verts_w[i1, 0] - verts_w[i0, 0]
        e1y = verts_w[i1, 1] - verts_w[i0, 1]
        e1z = verts_w[i1, 2] - verts_w[i0, 2]
        e2x = verts_w[i2, 0] - verts_w[i0, 0]
        e2y = verts_w[i2, 1] - verts_w[i0, 1]
        e2z = verts_w[i2, 2] - verts_w[i0, 2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl < 1e-6:
            nl = 1e-6
        nd = abs((nx * lx + ny * ly + nz * lz) / nl)
        sh = 0.68 + 0.36 * nd
        if sh < 0.58:
            sh = 0.58
        elif sh > 1.06:
            sh = 1.06
        tri_shade[fi] = np.float32(sh)
    return su, sv, vz, tri_shade


@_maybe_njit
def _rasterize_uv_zbuf_njit(
    canvas_bgra: np.ndarray,
    zbuf: np.ndarray,
    su: np.ndarray,
    sv: np.ndarray,
    vz: np.ndarray,
    tris: np.ndarray,
    tri_uvs: np.ndarray,
    tri_shade: np.ndarray,
    tri_tex_idx: np.ndarray,
    tex_atlas: np.ndarray,
    tint_rf_ghost: bool,
    band_y0: int,
    band_y1: int,
) -> int:
    """UV-textured Z-buffered rasterizer for rows `[band_y0, band_y1)`; solves each row's covered span directly."""
    out_h, out_w = canvas_bgra.shape[0], canvas_bgra.shape[1]
    n_tex, th, tw = tex_atlas.shape[0], tex_atlas.shape[1], tex_atlas.shape[2]
    tw_m1 = float(tw - 1)
    th_m1 = float(th - 1)
    n_tris = tris.shape[0]
    drawn = 0

    for fi in range(n_tris):
        i0 = tris[fi, 0]
        i1 = tris[fi, 1]
        i2 = tris[fi, 2]
        z0 = vz[i0]; z1 = vz[i1]; z2 = vz[i2]
        if z0 <= 0.16 or z1 <= 0.16 or z2 <= 0.16:
            continue

        x0 = su[i0]; y0 = sv[i0]
        x1 = su[i1]; y1 = sv[i1]
        x2 = su[i2]; y2 = sv[i2]

        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if area > -0.25 and area < 0.25:
            continue

        # Normalize triangle winding so signed area > 0 (enables double-sided anime hair/skirts cleanly)
        u0 = tri_uvs[fi, 0, 0]; v0 = tri_uvs[fi, 0, 1]
        u1 = tri_uvs[fi, 1, 0]; v1 = tri_uvs[fi, 1, 1]
        u2 = tri_uvs[fi, 2, 0]; v2 = tri_uvs[fi, 2, 1]
        if area < 0.0:
            x1, x2 = x2, x1
            y1, y2 = y2, y1
            z1, z2 = z2, z1
            u1, u2 = u2, u1
            v1, v2 = v2, v1
            area = -area

        min_x = int(math.floor(min(x0, min(x1, x2))))
        max_x = int(math.ceil(max(x0, max(x1, x2))))
        min_y = int(math.floor(min(y0, min(y1, y2))))
        max_y = int(math.ceil(max(y0, max(y1, y2))))
        if max_x < 0 or min_x >= out_w or max_y < band_y0 or min_y >= band_y1:
            continue
        if min_x < 0: min_x = 0
        if max_x >= out_w: max_x = out_w - 1
        if min_y < band_y0: min_y = band_y0
        if max_y >= band_y1: max_y = band_y1 - 1

        inv_area = 1.0 / area
        sh = tri_shade[fi]
        ti = tri_tex_idx[fi]
        if ti < 0 or ti >= n_tex:
            ti = 0

        # Pre-scaled barycentric plane coefficients: b_k(fx, fy) = w_k * inv_area
        a0 = (y1 - y2) * inv_area; b0_y = (x2 - x1) * inv_area
        a1 = (y2 - y0) * inv_area; b1_y = (x0 - x2) * inv_area
        a2 = (y0 - y1) * inv_area; b2_y = (x1 - x0) * inv_area

        fx0 = min_x + 0.5
        fy0 = min_y + 0.5
        w0_row = ((fx0 - x1) * (y1 - y2) + (fy0 - y1) * (x2 - x1)) * inv_area
        w1_row = ((fx0 - x2) * (y2 - y0) + (fy0 - y2) * (x0 - x2)) * inv_area
        w2_row = ((fx0 - x0) * (y0 - y1) + (fy0 - y0) * (x1 - x0)) * inv_area

        # Precompute linear screen-space gradients for z, u, v (zero barycentric multiplies in inner loop!)
        dz_dx = a0 * z0 + a1 * z1 + a2 * z2
        du_dx = a0 * u0 + a1 * u1 + a2 * u2
        dv_dx = a0 * v0 + a1 * v1 + a2 * v2

        any_px = False
        for py in range(min_y, max_y + 1):
            # Intersect the three half-planes w_k(x) >= -eps to get this row's covered pixel span
            lo = 0.0
            hi = float(max_x - min_x)
            for wk, ak in ((w0_row, a0), (w1_row, a1), (w2_row, a2)):
                if ak > 1e-12:
                    lo = max(lo, (-1e-4 - wk) / ak)
                elif ak < -1e-12:
                    hi = min(hi, (-1e-4 - wk) / ak)
                elif wk < -1e-4:
                    hi = -1.0
            if hi >= lo:
                k0 = int(math.ceil(lo))
                k1 = int(math.floor(hi))
                w0 = w0_row + k0 * a0
                w1 = w1_row + k0 * a1
                w2 = w2_row + k0 * a2
                zc = w0 * z0 + w1 * z1 + w2 * z2
                uu = w0 * u0 + w1 * u1 + w2 * u2
                vv = w0 * v0 + w1 * v1 + w2 * v2
                for px in range(min_x + k0, min_x + k1 + 1):
                    if zc < zbuf[py, px]:
                        zbuf[py, px] = zc
                        u_w = uu
                        if u_w < 0.0 or u_w >= 1.0:
                            u_w = u_w - math.floor(u_w)
                        v_w = vv
                        if v_w < 0.0 or v_w >= 1.0:
                            v_w = v_w - math.floor(v_w)
                        tx = int(u_w * tw_m1)
                        ty = int((1.0 - v_w) * th_m1)

                        cb = tex_atlas[ti, ty, tx, 0] * sh
                        cg = tex_atlas[ti, ty, tx, 1] * sh
                        cr = tex_atlas[ti, ty, tx, 2] * sh
                        if tint_rf_ghost:
                            cb = cb * 0.65 + 82.25
                            cg = cg * 0.65 + 50.75
                            cr = cr * 0.65 + 68.25
                        if cb > 255.0: cb = 255.0
                        if cg > 255.0: cg = 255.0
                        if cr > 255.0: cr = 255.0
                        canvas_bgra[py, px, 0] = int(cb)
                        canvas_bgra[py, px, 1] = int(cg)
                        canvas_bgra[py, px, 2] = int(cr)
                        canvas_bgra[py, px, 3] = 255
                        any_px = True
                    zc += dz_dx
                    uu += du_dx
                    vv += dv_dx
            w0_row += b0_y
            w1_row += b1_y
            w2_row += b2_y
        if any_px:
            drawn += 1
    return drawn


@dataclass
class SkinnedBlendAvatar:
    """Rigged 3D humanoid avatar (loaded from `.glb`, `.gltf`, Sketchfab `.zip`, or `.blend`)."""

    name: str
    credit: str
    verts_rest: np.ndarray       # (V, 3) float32 in Kononect rest space (Y up, -Z forward)
    tris: np.ndarray             # (F, 3) int32 triangle vertex indices
    tri_uvs: np.ndarray          # (F, 3, 2) float32 per-corner UV coordinates (V up)
    tri_tex_idx: np.ndarray      # (F,) int32 index into `tex_atlas`
    tex_atlas: np.ndarray        # (N_tex, H, W, 3) uint8 BGR textures (resized to common 512x512!)
    tri_bgr: np.ndarray          # (F, 3) uint8 fallback flat BGR color per triangle (when Numba absent)
    skin_idx: np.ndarray         # (V, 4) int32 top-4 bone indices (0..15)
    skin_w: np.ndarray           # (V, 4) float32 normalized weights summing to 1.0
    bone_rest_head: np.ndarray   # (16, 3) float32 rest head positions in Kononect coords
    bone_rest_tail: np.ndarray   # (16, 3) float32 rest tail positions in Kononect coords
    bone_rest_rot: np.ndarray    # (16, 3, 3) float32 rest orthonormal frames
    rest_height_m: float
    rest_pelvis_y: float

    def skin_to_skeleton(
        self,
        joints_3d: np.ndarray,
        states: tuple[str, ...] | list[str] | None = None,
        *,
        native_handed: bool = False,
        height_m: float | None = None,
    ) -> np.ndarray:
        """Retarget & skin all vertices `(V, 3)` onto a live Kononect 20-joint 3D skeleton.

        `native_handed=False` (default) is an unmirrored Kononect world: a person facing -Z has their left
        side at +X. Pass `True` for joints that were reflected along X (Studio's "Mirror Horizontal").
        `height_m` pins the avatar height; otherwise it is measured from this frame's bone lengths.
        """
        j3 = np.asarray(joints_3d[:20], dtype=np.float32).copy()
        j_ok = np.isfinite(j3).all(axis=1) & (np.abs(j3).sum(axis=1) > 0.05)
        if states is not None:
            for ji in range(min(20, len(states))):
                if states[ji] == "UNSEEN":
                    j_ok[ji] = False
        j3[~np.isfinite(j3)] = 0.0
        if not native_handed:
            j3[:, 0] *= -1.0
        pelv = j3[18]
        neck = j3[17]
        torso_up = neck - pelv
        tu_n = float(np.linalg.norm(torso_up))
        torso_up = (torso_up / tu_n) if tu_n >= 0.08 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

        sh_v = j3[6] - j3[5]
        if float(np.linalg.norm(sh_v)) > 0.08:
            torso_right = sh_v - float(np.dot(sh_v, torso_up)) * torso_up
            rn = float(np.linalg.norm(torso_right))
            torso_right = (torso_right / rn) if rn > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            torso_right = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        torso_fwd = np.cross(torso_up, torso_right)
        fn = float(np.linalg.norm(torso_fwd))
        torso_fwd = (torso_fwd / fn) if fn > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float32)

        # Height comes from bone lengths, not head-to-foot distance, so crouching never shrinks the avatar.
        live_height = float(height_m) if height_m is not None else estimate_skeleton_height_m(j3, j_ok)
        char_scale = float(np.clip(live_height / max(self.rest_height_m, 0.50), 0.25, 3.0))

        R_delta = np.empty((_NUM_LBS_BONES, 3, 3), dtype=np.float32)
        p_live = np.empty((_NUM_LBS_BONES, 3), dtype=np.float32)
        b_scale = np.full(_NUM_LBS_BONES, char_scale, dtype=np.float32)

        for b in range(_NUM_LBS_BONES):
            pa, ch = _BONE_JOINT_PAIRS[b]
            rest_dir = self.bone_rest_tail[b] - self.bone_rest_head[b]
            live_dir = j3[ch] - j3[pa]
            if b in (2, 3):
                # The nose sits in front of the skull axis; remove most of that lean so the head stays upright.
                live_dir = live_dir - 0.05 * torso_fwd
            if not (j_ok[pa] and j_ok[ch]) or float(np.linalg.norm(live_dir)) < 1e-4:
                # Untracked limb: keep its rest pose relative to the parent bone rather than to the world.
                par = _BONE_PARENT[b]
                live_dir = (R_delta[par] @ rest_dir) if par >= 0 else torso_up
            if b < 6:       # torso, neck, head and shoulders face where the chest faces
                R_delta[b] = _orthonormal_basis_from_dir(live_dir, torso_fwd) @ self.bone_rest_rot[b].T
                continue
            # Limbs turn with the bone they hang on, by the smallest rotation. Taking their twist from the chest's
            # forward direction instead makes it spin whenever a limb points forward, which wrings the mesh at the joint.
            R_par = R_delta[_BONE_PARENT[b]]
            was = R_par @ rest_dir
            if b in (6, 9):
                # An arm reaches almost everywhere. Going by way of "straight out to the side" puts the one direction
                # where the smallest rotation is undefined inside the chest, where no arm points.
                out = R_par @ np.array([-1.0 if b == 6 else 1.0, 0.0, 0.0], dtype=np.float32)
                R_delta[b] = _swing(out, live_dir, torso_up) @ _swing(was, out, torso_fwd) @ R_par
            else:
                R_delta[b] = _swing(was, live_dir, torso_right) @ R_par

        # Plant the lowest sole on the live foot level using the *posed* leg length, so squats and kicks keep
        # the standing foot on the floor. With no tracked ankle, hang the body from the live pelvis instead.
        sole_y = []
        for th, sh in ((12, 13), (14, 15)):
            knee = R_delta[0] @ (self.bone_rest_head[th] - self.bone_rest_head[0])
            knee = knee + R_delta[th] @ (self.bone_rest_head[sh] - self.bone_rest_head[th])
            sole = knee + R_delta[sh] @ np.array([0.0, -float(self.bone_rest_head[sh, 1]), 0.0], dtype=np.float32)
            sole_y.append(char_scale * float(sole[1]))
        p_live[0] = j3[18]
        ank = [float(j3[a, 1]) for a in (15, 16) if j_ok[a]]
        if ank:
            p_live[0, 1] = (min(ank) - _ANKLE_TO_SOLE_M) - min(sole_y)

        def _chain(parent_b: int, child_b: int) -> None:
            offset_rest = self.bone_rest_head[child_b] - self.bone_rest_head[parent_b]
            p_live[child_b] = p_live[parent_b] + char_scale * (R_delta[parent_b] @ offset_rest)

        _chain(0, 1); _chain(1, 2); _chain(2, 3)
        _chain(1, 4); _chain(1, 5)
        _chain(4, 6); _chain(6, 7); _chain(7, 8)
        _chain(5, 9); _chain(9, 10); _chain(10, 11)
        _chain(0, 12); _chain(12, 13)
        _chain(0, 14); _chain(14, 15)

        if _njit is not None:
            v_nat = _lbs_skin_njit(
                self.verts_rest,
                self.skin_idx,
                self.skin_w,
                self.bone_rest_head,
                R_delta,
                p_live,
                b_scale,
            )
            if not native_handed:
                v_nat[:, 0] *= -1.0
            return v_nat

        v_out = np.zeros_like(self.verts_rest, dtype=np.float32)
        for k in range(4):
            wk = self.skin_w[:, k]
            mask = wk > 1e-4
            if not np.any(mask):
                continue
            bk = self.skin_idx[mask, k]
            rel = self.verts_rest[mask] - self.bone_rest_head[bk]
            rot = R_delta[bk]
            trans = np.einsum("mij,mj->mi", rot, rel) * b_scale[bk, None] + p_live[bk]
            v_out[mask] += wk[mask, None] * trans
        if not native_handed:
            v_out[:, 0] *= -1.0
        return v_out


def _pack_texture_atlas(tex_list: list[np.ndarray], target_sz: int = 512) -> np.ndarray:
    """Stack list of BGR textures into contiguous `(N, target_sz, target_sz, 3)` uint8 atlas."""
    if not tex_list:
        return np.full((1, 64, 64, 3), (205, 215, 225), dtype=np.uint8)
    packed = np.empty((len(tex_list), target_sz, target_sz, 3), dtype=np.uint8)
    for i, img in enumerate(tex_list):
        if img.shape[0] != target_sz or img.shape[1] != target_sz:
            packed[i] = cv2.resize(img, (target_sz, target_sz), interpolation=cv2.INTER_AREA)
        else:
            packed[i] = img
    return np.ascontiguousarray(packed)


def _compute_fallback_tri_bgr(tri_uvs: np.ndarray, tri_tex_idx: np.ndarray, tex_atlas: np.ndarray) -> np.ndarray:
    """Precompute average per-triangle BGR color for fast fallback when Numba isn't installed."""
    n_f = tri_uvs.shape[0]
    out = np.full((n_f, 3), (205, 215, 225), dtype=np.uint8)
    n_t, th, tw = tex_atlas.shape[0], tex_atlas.shape[1], tex_atlas.shape[2]
    uv_c = np.mean(tri_uvs, axis=1)
    ix = np.clip(np.rint(np.mod(uv_c[:, 0], 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
    iy = np.clip(np.rint((1.0 - np.mod(uv_c[:, 1], 1.0)) * (th - 1)).astype(np.int32), 0, th - 1)
    ti = np.clip(tri_tex_idx, 0, n_t - 1)
    out[:] = tex_atlas[ti, iy, ix]
    return out


# ============================================================================
# Loader 1: Pure-Python glTF 2.0 (`.glb`, `.gltf`, Sketchfab `.zip`)
# ============================================================================


def _gltf_read_accessor(gltf: dict[str, Any], buffers: list[bytes], acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    cnt_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dt = np.dtype(comp_map[acc["componentType"]])
    n_comp = cnt_map[acc["type"]]
    count = int(acc["count"])
    buf = buffers[bv.get("buffer", 0)]
    base_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    elem_sz = dt.itemsize * n_comp
    if stride == 0 or stride == elem_sz:
        arr = np.frombuffer(buf, dtype=dt, count=count * n_comp, offset=base_off).copy()
        return arr.reshape(count, n_comp) if n_comp > 1 else arr
    out = np.empty((count, n_comp), dtype=dt)
    for i in range(count):
        out[i] = np.frombuffer(buf, dtype=dt, count=n_comp, offset=base_off + i * stride)
    return out if n_comp > 1 else out.reshape(count)


def _decode_image_bytes_bgr(raw: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bg = np.array([196.0, 210.0, 245.0], dtype=np.float32)[None, None, :]
        return (img[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    return img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def load_gltf_avatar(path: str | Path, *, credit: str = "") -> SkinnedBlendAvatar:
    """Load a rigged glTF 2.0 `.glb`, `.gltf`, or Sketchfab `.zip` humanoid avatar directly in pure Python."""
    p = Path(path)
    zip_files: dict[str, bytes] = {}
    base_dir = p.parent

    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as zf:
            for nm in zf.namelist():
                zip_files[nm.replace("\\", "/")] = zf.read(nm)
        glb_cand = next((k for k in zip_files if k.lower().endswith(".glb")), None)
        gltf_cand = next((k for k in zip_files if k.lower().endswith(".gltf")), None)
        if glb_cand:
            raw_main = zip_files[glb_cand]
            is_glb = True
        elif gltf_cand:
            raw_main = zip_files[gltf_cand]
            is_glb = False
            base_dir = Path(gltf_cand).parent
        else:
            raise ValueError(f"No .glb or .gltf found inside {p.name}")
    else:
        raw_main = p.read_bytes()
        is_glb = raw_main[:4] == b"glTF"

    buffers: list[bytes] = []
    if is_glb:
        magic, _ver, _tot = struct.unpack_from("<4sII", raw_main, 0)
        assert magic == b"glTF"
        pos = 12
        j_len, j_type = struct.unpack_from("<II", raw_main, pos); pos += 8
        gltf = json.loads(raw_main[pos : pos + j_len].decode("utf-8"))
        pos += j_len
        if pos + 8 <= len(raw_main):
            b_len, _b_type = struct.unpack_from("<II", raw_main, pos); pos += 8
            buffers.append(raw_main[pos : pos + b_len])
    else:
        gltf = json.loads(raw_main.decode("utf-8"))
        for b_def in gltf.get("buffers", []):
            uri = b_def.get("uri", "")
            if uri.startswith("data:"):
                import base64
                buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            elif zip_files:
                key = str((base_dir / uri).as_posix()).lstrip("./")
                hit = next((v for k, v in zip_files.items() if k.endswith(key) or k.endswith(Path(uri).name)), b"")
                buffers.append(hit)
            else:
                buffers.append((base_dir / uri).read_bytes())

    # Decode textures
    tex_imgs: list[np.ndarray] = []
    img_to_tex: dict[int, int] = {}
    for ti, t_def in enumerate(gltf.get("textures", [])):
        src_i = t_def.get("source")
        if src_i is None or src_i >= len(gltf.get("images", [])):
            continue
        im_def = gltf["images"][src_i]
        raw_im: bytes | None = None
        if "bufferView" in im_def:
            bv = gltf["bufferViews"][im_def["bufferView"]]
            off = int(bv.get("byteOffset", 0))
            raw_im = buffers[bv.get("buffer", 0)][off : off + int(bv["byteLength"])]
        elif "uri" in im_def:
            uri = im_def["uri"]
            if uri.startswith("data:"):
                import base64
                raw_im = base64.b64decode(uri.split(",", 1)[1])
            elif zip_files:
                raw_im = next((v for k, v in zip_files.items() if k.endswith(Path(uri).name)), None)
            else:
                fp = base_dir / uri
                raw_im = fp.read_bytes() if fp.is_file() else None
        if raw_im:
            dec = _decode_image_bytes_bgr(raw_im)
            if dec is not None:
                img_to_tex[ti] = len(tex_imgs)
                tex_imgs.append(dec)

    # Compute node world transforms
    nodes = gltf.get("nodes", [])
    n_nodes = len(nodes)
    parent_of = [-1] * n_nodes
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[ch] = ni

    def _node_local(nd: dict[str, Any]) -> np.ndarray:
        if "matrix" in nd:
            return np.asarray(nd["matrix"], dtype=np.float32).reshape(4, 4).T
        m = np.eye(4, dtype=np.float32)
        t = nd.get("translation", [0.0, 0.0, 0.0])
        r = nd.get("rotation", [0.0, 0.0, 0.0, 1.0])
        s = nd.get("scale", [1.0, 1.0, 1.0])
        qx, qy, qz, qw = [float(v) for v in r]
        rot = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ], dtype=np.float32)
        m[:3, :3] = rot * np.asarray(s, dtype=np.float32)[None, :]
        m[:3, 3] = np.asarray(t, dtype=np.float32)
        return m

    world_mats: list[np.ndarray | None] = [None] * n_nodes
    def _world(ni: int) -> np.ndarray:
        if world_mats[ni] is not None:
            return world_mats[ni]  # type: ignore[return-value]
        loc = _node_local(nodes[ni])
        wm = (_world(parent_of[ni]) @ loc) if parent_of[ni] >= 0 else loc
        world_mats[ni] = wm
        return wm

    for ni in range(n_nodes):
        _world(ni)

    # Extract skin joints & build canonical rest bone positions
    skins = gltf.get("skins", [])
    all_verts, all_tris, all_uvs, all_tids, all_si, all_sw = [], [], [], [], [], []
    v_off = 0
    bone_pos_accum: dict[int, list[np.ndarray]] = {b: [] for b in range(_NUM_LBS_BONES)}
    mat_solid_tex: dict[int, int] = {}
    has_image_textures = bool(tex_imgs)

    def _get_solid_material_tex(mat_idx: int | None) -> int:
        key = -1 if mat_idx is None else int(mat_idx)
        if key in mat_solid_tex:
            return mat_solid_tex[key]
        lin_rgb = [0.75, 0.80, 0.85]
        emis_rgb = [0.0, 0.0, 0.0]
        if mat_idx is not None and 0 <= mat_idx < len(gltf.get("materials", [])):
            mat_d = gltf["materials"][mat_idx]
            pbr_d = mat_d.get("pbrMetallicRoughness", {})
            bcf = pbr_d.get("baseColorFactor")
            if bcf and len(bcf) >= 3:
                lin_rgb = [float(bcf[0]), float(bcf[1]), float(bcf[2])]
            ef = mat_d.get("emissiveFactor")
            if ef and len(ef) >= 3:
                emis_rgb = [float(ef[0]), float(ef[1]), float(ef[2])]
        # glTF PBR baseColorFactor is linear RGB; convert to sRGB + blend subtle emissive glow!
        srgb = [
            int(round(min(1.0, max(0.0, lin_rgb[c]) ** (1.0 / 2.2) + 0.35 * max(0.0, emis_rgb[c])) * 255.0))
            for c in range(3)
        ]
        swatch = np.full((16, 16, 3), (srgb[2], srgb[1], srgb[0]), dtype=np.uint8)
        tid = len(tex_imgs)
        tex_imgs.append(swatch)
        mat_solid_tex[key] = tid
        return tid

    for ni, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        mesh = gltf["meshes"][nd["mesh"]]
        wm = _world(ni)
        skin_idx_node = nd.get("skin")
        joint_to_lbs: list[int] = []
        if skin_idx_node is not None and skin_idx_node < len(skins):
            sk = skins[skin_idx_node]
            for j_node in sk.get("joints", []):
                j_name = nodes[j_node].get("name", "")
                jn_l = j_name.strip().lower()
                bi = _map_vgroup_to_lbs_bone(j_name)
                joint_to_lbs.append(bi)
                # Exclude ground-level scene root/armature/weapon/finger helper nodes from canonical joint anchors!
                if any(skip in jn_l for skip in ("gun_", "finger", "thumb", "index", "middle", "ring", "pinky", "twist", "ball_", "toe")):
                    continue
                if jn_l in ("root", "armature", "scene_root", "rootnode"):
                    continue
                j_pos = _gltf_to_kononect_xyz(_world(j_node)[:3, 3])
                bone_pos_accum[bi].append(j_pos)

        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            v_loc = _gltf_read_accessor(gltf, buffers, attrs["POSITION"]).astype(np.float32)
            nv = v_loc.shape[0]
            vh = np.concatenate([v_loc, np.ones((nv, 1), dtype=np.float32)], axis=1)
            v_k = _gltf_to_kononect_xyz((vh @ wm.T)[:, :3])

            if "indices" in prim:
                idxs = _gltf_read_accessor(gltf, buffers, prim["indices"]).astype(np.int32).reshape(-1)
            else:
                idxs = np.arange(nv, dtype=np.int32)
            n_t = idxs.size // 3
            if n_t < 1:
                continue
            tris = idxs[: n_t * 3].reshape(n_t, 3) + v_off

            if "TEXCOORD_0" in attrs:
                uv_v = _gltf_read_accessor(gltf, buffers, attrs["TEXCOORD_0"]).astype(np.float32)
                # glTF V=0 is top; our rasterizer expects Blender V=0 bottom -> flip V!
                uv_v = uv_v.copy()
                uv_v[:, 1] = 1.0 - uv_v[:, 1]
                tri_uv = uv_v[idxs[: n_t * 3]].reshape(n_t, 3, 2)
            else:
                tri_uv = np.full((n_t, 3, 2), 0.5, dtype=np.float32)

            # Material baseColorTexture OR per-material sRGB baseColorFactor swatch -> tex_atlas index
            mat_i = prim.get("material")
            tex_i = -1
            if mat_i is not None and mat_i < len(gltf.get("materials", [])):
                pbr = gltf["materials"][mat_i].get("pbrMetallicRoughness", {})
                bct = pbr.get("baseColorTexture")
                if bct is not None and bct.get("index") in img_to_tex:
                    tex_i = img_to_tex[bct["index"]]
            if tex_i < 0:
                tex_i = _get_solid_material_tex(mat_i)

            si = np.zeros((nv, 4), dtype=np.int32)
            sw = np.zeros((nv, 4), dtype=np.float32)
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs and joint_to_lbs:
                j0 = _gltf_read_accessor(gltf, buffers, attrs["JOINTS_0"]).astype(np.int32)
                w0 = _gltf_read_accessor(gltf, buffers, attrs["WEIGHTS_0"]).astype(np.float32)
                jl_arr = np.asarray(joint_to_lbs, dtype=np.int32)
                si = jl_arr[np.clip(j0, 0, len(jl_arr) - 1)]
                w_sum = np.sum(w0, axis=1, keepdims=True)
                sw = np.where(w_sum > 1e-4, w0 / np.maximum(w_sum, 1e-6), np.array([1, 0, 0, 0], dtype=np.float32))
            else:
                sw[:, 0] = 1.0

            all_verts.append(v_k)
            all_tris.append(tris)
            all_uvs.append(tri_uv)
            all_tids.append(np.full(n_t, tex_i, dtype=np.int32))
            all_si.append(si)
            all_sw.append(sw)
            v_off += nv

    if not all_verts:
        raise RuntimeError(f"No drawable meshes found in {p.name}")

    verts = np.concatenate(all_verts, axis=0)
    tris = np.concatenate(all_tris, axis=0)
    uvs = np.concatenate(all_uvs, axis=0)
    tids = np.concatenate(all_tids, axis=0)
    si = np.concatenate(all_si, axis=0)
    sw = np.concatenate(all_sw, axis=0)

    # Normalize scale if authored in centimeters (e.g. height > 10.0)
    y_min, y_max = float(np.min(verts[:, 1])), float(np.max(verts[:, 1]))
    raw_h = max(y_max - y_min, 1e-3)
    scale_fix = (1.58 / raw_h) if (raw_h > 4.0 or raw_h < 0.35) else 1.0
    if abs(scale_fix - 1.0) > 1e-3:
        verts = (verts - np.array([0.0, y_min, 0.0], dtype=np.float32)) * scale_fix
        for b in bone_pos_accum:
            bone_pos_accum[b] = [(bp - np.array([0.0, y_min, 0.0], dtype=np.float32)) * scale_fix for bp in bone_pos_accum[b]]
        y_min, y_max = float(np.min(verts[:, 1])), float(np.max(verts[:, 1]))
        raw_h = max(y_max - y_min, 0.5)

    # Build canonical 16 rest bone heads/tails from skin joints (or proportional anthropometric template!)
    h_s = raw_h / 1.58
    def_h = np.array([
        [0.0, 0.84, 0.0], [0.0, 1.02, 0.0], [0.0, 1.24, 0.0], [0.0, 1.32, 0.0],
        [-0.04, 1.20, 0.0], [0.04, 1.20, 0.0], [-0.16, 1.18, 0.0], [-0.28, 0.96, 0.0], [-0.36, 0.74, 0.0],
        [0.16, 1.18, 0.0], [0.28, 0.96, 0.0], [0.36, 0.74, 0.0],
        [-0.09, 0.82, 0.0], [-0.10, 0.44, 0.0], [0.09, 0.82, 0.0], [0.10, 0.44, 0.0],
    ], dtype=np.float32) * h_s + np.array([0.0, y_min, 0.0], dtype=np.float32)
    def_t = np.array([
        [0.0, 1.02, 0.0], [0.0, 1.24, 0.0], [0.0, 1.32, 0.0], [0.0, 1.56, 0.0],
        [-0.16, 1.18, 0.0], [0.16, 1.18, 0.0], [-0.28, 0.96, 0.0], [-0.36, 0.74, 0.0], [-0.42, 0.66, 0.0],
        [0.28, 0.96, 0.0], [0.36, 0.74, 0.0], [0.42, 0.66, 0.0],
        [-0.10, 0.44, 0.0], [-0.10, 0.06, 0.0], [0.10, 0.44, 0.0], [0.10, 0.06, 0.0],
    ], dtype=np.float32) * h_s + np.array([0.0, y_min, 0.0], dtype=np.float32)

    b_head = def_h.copy()
    b_tail = def_t.copy()
    _place_pivots(b_head, bone_pos_accum)
    # Connect tails to child heads where available
    child_link = {0: 1, 1: 2, 2: 3, 4: 6, 5: 9, 6: 7, 7: 8, 9: 10, 10: 11, 12: 13, 14: 15}
    for pb, cb in child_link.items():
        if float(np.linalg.norm(b_head[cb] - b_head[pb])) > 0.03:
            b_tail[pb] = b_head[cb]
    # Leaf bones: template tails can miss the real mesh and bend straight legs, so derive them from the rig.
    for sh in (13, 15):
        if bone_pos_accum[sh]:
            b_tail[sh] = (b_head[sh, 0], y_min + 0.04 * raw_h, b_head[sh, 2])
    for fa, hd in ((7, 8), (10, 11)):
        if bone_pos_accum[fa] and bone_pos_accum[hd]:
            b_tail[hd] = b_head[hd] + 0.5 * (b_head[hd] - b_head[fa])
    b_rot = np.stack([_orthonormal_basis_from_dir(b_tail[b] - b_head[b], np.array([0.0, 0.0, -1.0], np.float32)) for b in range(_NUM_LBS_BONES)], axis=0)

    atlas = _pack_texture_atlas(tex_imgs, target_sz=512 if has_image_textures else 16)
    tri_bgr = _compute_fallback_tri_bgr(uvs, tids, atlas)
    auto_credit = credit
    if not auto_credit:
        if "miku_character_rigged" in p.stem.lower() or "plush" in str(p).lower():
            auto_credit = (
                "Hatsune Miku - Plush Character, Rigged by Avri (@Avrigami, CC BY 4.0) — "
                "https://sketchfab.com/3d-models/hatsune-miku-plush-character-rigged-ecb988999b524f9dbec7246e89d40a3d"
            )
        else:
            auto_credit = f"3D Avatar: {p.stem}"
    return SkinnedBlendAvatar(
        name=p.stem,
        credit=auto_credit,
        verts_rest=np.ascontiguousarray(verts, dtype=np.float32),
        tris=np.ascontiguousarray(tris, dtype=np.int32),
        tri_uvs=np.ascontiguousarray(uvs, dtype=np.float32),
        tri_tex_idx=np.ascontiguousarray(tids, dtype=np.int32),
        tex_atlas=atlas,
        tri_bgr=tri_bgr,
        skin_idx=np.ascontiguousarray(si, dtype=np.int32),
        skin_w=np.ascontiguousarray(sw, dtype=np.float32),
        bone_rest_head=b_head,
        bone_rest_tail=b_tail,
        bone_rest_rot=b_rot,
        rest_height_m=raw_h,
        rest_pelvis_y=max(0.2, float(b_head[0, 1] - y_min)),
    )


# ============================================================================
# Loader 2: Pure-Python Blender 3.x / 4.x `.blend` DNA1 Parser
# ============================================================================


def _parse_blend_dna(buf: bytes, ptr_size: int, endian: str) -> list[tuple[str, int, list[tuple[str, str, int, int, int]]]]:
    p = 4
    align4 = lambda o: (o + 3) & ~3
    assert buf[p : p + 4] == b"NAME"; p += 4
    n_names = struct.unpack_from(f"{endian}I", buf, p)[0]; p += 4
    names: list[str] = []
    for _ in range(n_names):
        z = buf.index(0, p); names.append(buf[p:z].decode("ascii", errors="replace")); p = z + 1
    p = align4(p)
    assert buf[p : p + 4] == b"TYPE"; p += 4
    n_types = struct.unpack_from(f"{endian}I", buf, p)[0]; p += 4
    types: list[str] = []
    for _ in range(n_types):
        z = buf.index(0, p); types.append(buf[p:z].decode("ascii", errors="replace")); p = z + 1
    p = align4(p)
    assert buf[p : p + 4] == b"TLEN"; p += 4
    tlens = struct.unpack_from(f"{endian}{n_types}H", buf, p)
    p = align4(p + 2 * n_types)
    assert buf[p : p + 4] == b"STRC"; p += 4
    n_strc = struct.unpack_from(f"{endian}I", buf, p)[0]; p += 4
    structs: list[tuple[str, int, list[tuple[str, str, int, int, int]]]] = []
    for _ in range(n_strc):
        t_idx, n_fields = struct.unpack_from(f"{endian}HH", buf, p); p += 4
        fields: list[tuple[str, str, int, int, int]] = []
        off = 0
        for _ in range(n_fields):
            ft_idx, fn_idx = struct.unpack_from(f"{endian}HH", buf, p); p += 4
            fn, ft = names[fn_idx], types[ft_idx]
            mult = 1
            if "[" in fn:
                for pt in fn.split("[")[1:]:
                    mult *= int(pt.split("]")[0])
            fsz = (ptr_size if ("*" in fn or "(" in fn) else tlens[ft_idx]) * mult
            fields.append((ft, fn, off, fsz, mult)); off += fsz
        structs.append((types[t_idx], tlens[t_idx], fields))
    return structs


def load_blend_avatar(blend_path: str | Path, *, credit: str = "") -> SkinnedBlendAvatar:
    """Parse an uncompressed/gzipped Blender 3.x/4.x `.blend` rig into a 60 FPS per-pixel UV LBS avatar."""
    p = Path(blend_path)
    raw = p.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        import gzip
        raw = gzip.decompress(raw)
    if raw[:7] != b"BLENDER":
        raise ValueError(f"Not a supported Blender .blend file: {p.name}")

    ptr_size = 8 if raw[7:8] == b"-" else 4
    endian = "<" if raw[8:9] == b"v" else ">"
    ptr_fmt = "Q" if ptr_size == 8 else "I"
    bhead_fmt = f"{endian}4sI{ptr_fmt}II"
    bhead_sz = struct.calcsize(bhead_fmt)

    pos = 12
    blocks: list[tuple[bytes, int, int, int, bytes]] = []
    dna_raw: bytes | None = None
    while pos + bhead_sz <= len(raw):
        code, size, old_ptr, sdna_idx, count = struct.unpack_from(bhead_fmt, raw, pos)
        pos += bhead_sz
        payload = raw[pos : pos + size]
        pos += size
        blocks.append((code, old_ptr, sdna_idx, count, payload))
        if code == b"DNA1":
            dna_raw = payload
        if code == b"ENDB":
            break
    if dna_raw is None:
        raise ValueError("Missing DNA1 schema block inside .blend file.")

    structs = _parse_blend_dna(dna_raw, ptr_size, endian)
    s_by_name = {s[0]: i for i, s in enumerate(structs)}
    by_ptr = {old_ptr: (code, s_idx, cnt, pay) for (code, old_ptr, s_idx, cnt, pay) in blocks if old_ptr != 0}

    def gf(s_idx: int, fname: str, item_idx: int = 0) -> tuple[str, str, int, int, int] | None:
        _, ssize, fields = structs[s_idx]
        base = item_idx * ssize
        for ft, fn, off, fsz, mult in fields:
            if fn.lstrip("*").split("[")[0] == fname:
                return ft, fn, base + off, fsz, mult
        return None

    def rstr(pay: bytes, off: int, fsz: int) -> str:
        sub = pay[off : off + fsz]; z = sub.find(b"\x00")
        return (sub[:z] if z >= 0 else sub).decode("utf-8", errors="replace")

    def id_name(s_idx: int, pay: bytes) -> str:
        idf = gf(s_idx, "id"); nf = gf(s_by_name["ID"], "name")
        assert idf is not None and nf is not None
        return rstr(pay, idf[2] + nf[2], nf[3])

    tex_main: np.ndarray | None = None
    tex_dir = p.parent / "Textures"
    if tex_dir.is_dir():
        for tf in sorted(tex_dir.glob("*.png")):
            if "expr" in tf.name.lower():
                continue
            dec = _decode_image_bytes_bgr(tf.read_bytes())
            if dec is not None and ("main" in tf.name.lower() or tex_main is None):
                tex_main = dec

    raw_bones: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for _code, _ptr, s_idx, _cnt, pay in blocks:
        if structs[s_idx][0] == "Bone":
            nf, hf, tf_b = gf(s_idx, "name"), gf(s_idx, "arm_head"), gf(s_idx, "arm_tail")
            if nf and hf and tf_b:
                bn = rstr(pay, nf[2], nf[3])
                ah = np.array(struct.unpack_from(f"{endian}3f", pay, hf[2]), dtype=np.float32)
                at = np.array(struct.unpack_from(f"{endian}3f", pay, tf_b[2]), dtype=np.float32)
                raw_bones[bn.lower()] = (_blender_to_kononect_xyz(ah), _blender_to_kononect_xyz(at))

    def _pick_bone(cands: tuple[str, ...], dh: tuple[float, float, float], dt: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
        for c in cands:
            if c in raw_bones:
                return raw_bones[c]
        return np.array(dh, dtype=np.float32), np.array(dt, dtype=np.float32)

    bone_specs: list[tuple[tuple[str, ...], tuple[float, float, float], tuple[float, float, float]]] = [
        (("spine_01.x", "root.x", "hips"), (0.0, 0.71, 0.0), (0.0, 0.81, 0.0)),
        (("spine_02.x", "chest"), (0.0, 0.81, 0.0), (0.0, 0.89, 0.0)),
        (("neck.x", "neck"), (0.0, 0.89, 0.0), (0.0, 0.97, 0.0)),
        (("head.x", "head"), (0.0, 0.97, 0.0), (0.0, 1.33, 0.0)),
        (("shoulder.l",), (-0.02, 0.85, 0.0), (-0.12, 0.80, 0.0)),
        (("shoulder.r",), (0.02, 0.85, 0.0), (0.12, 0.80, 0.0)),
        (("arm_stretch.l", "upperarm.l"), (-0.12, 0.80, 0.0), (-0.165, 0.74, 0.0)),
        (("forearm_stretch.l", "forearm.l"), (-0.165, 0.74, 0.0), (-0.24, 0.63, 0.0)),
        (("hand.l",), (-0.24, 0.63, 0.0), (-0.29, 0.57, 0.0)),
        (("arm_stretch.r", "upperarm.r"), (0.12, 0.80, 0.0), (0.165, 0.74, 0.0)),
        (("forearm_stretch.r", "forearm.r"), (0.165, 0.74, 0.0), (0.24, 0.63, 0.0)),
        (("hand.r",), (0.24, 0.63, 0.0), (0.29, 0.57, 0.0)),
        (("thigh_stretch.l", "thigh.l"), (-0.07, 0.45, 0.0), (-0.074, 0.30, 0.0)),
        (("leg_stretch.l", "shin.l"), (-0.074, 0.30, 0.0), (-0.08, 0.04, 0.0)),
        (("thigh_stretch.r", "thigh.r"), (0.07, 0.45, 0.0), (0.074, 0.30, 0.0)),
        (("leg_stretch.r", "shin.r"), (0.074, 0.30, 0.0), (0.08, 0.04, 0.0)),
    ]
    b_head = np.zeros((_NUM_LBS_BONES, 3), dtype=np.float32)
    b_tail = np.zeros((_NUM_LBS_BONES, 3), dtype=np.float32)
    b_rot = np.zeros((_NUM_LBS_BONES, 3, 3), dtype=np.float32)
    rest_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    for bi, (cands, dh, dt) in enumerate(bone_specs):
        b_head[bi], b_tail[bi] = _pick_bone(cands, dh, dt)
    b_tail[7] = b_head[8]
    b_tail[10] = b_head[11]
    if "foot.l" in raw_bones: b_tail[13] = raw_bones["foot.l"][0]
    if "foot.r" in raw_bones: b_tail[15] = raw_bones["foot.r"][0]
    for bi in range(_NUM_LBS_BONES):
        b_rot[bi] = _orthonormal_basis_from_dir(b_tail[bi] - b_head[bi], rest_fwd)

    cd_s = s_by_name["CustomData"]
    dvert_s = s_by_name["MDeformVert"]
    dw_s = s_by_name["MDeformWeight"]
    dw_sz = structs[dw_s][1]

    def _read_custom_layers(pay: bytes, cd_off: int) -> list[tuple[int, str, int]]:
        nl = struct.unpack_from(f"{endian}i", pay, cd_off + gf(cd_s, "totlayer")[2])[0]  # type: ignore[index]
        lptr = struct.unpack_from(f"{endian}{ptr_fmt}", pay, cd_off + gf(cd_s, "layers")[2])[0]  # type: ignore[index]
        if lptr not in by_ptr:
            return []
        _, ls_idx, lcnt, lpay = by_ptr[lptr]
        res: list[tuple[int, str, int]] = []
        for li in range(min(nl, lcnt)):
            lt = struct.unpack_from(f"{endian}i", lpay, gf(ls_idx, "type", li)[2])[0]  # type: ignore[index]
            ln_f = gf(ls_idx, "name", li); assert ln_f is not None
            ln = rstr(lpay, ln_f[2], ln_f[3])
            ldp = struct.unpack_from(f"{endian}{ptr_fmt}", lpay, gf(ls_idx, "data", li)[2])[0]  # type: ignore[index]
            res.append((lt, ln, ldp))
        return res

    all_verts, all_tris, all_uvs, all_si, all_sw = [], [], [], [], []
    v_offset = 0

    for code, _ptr, s_idx, _cnt, pay in blocks:
        if code != b"OB\x00\x00":
            continue
        oname = id_name(s_idx, pay)
        otype = struct.unpack_from(f"{endian}h", pay, gf(s_idx, "type")[2])[0]  # type: ignore[index]
        if otype != 1 or oname.startswith("OBcs_") or "ctrl" in oname.lower():
            continue
        dptr = struct.unpack_from(f"{endian}{ptr_fmt}", pay, gf(s_idx, "data")[2])[0]  # type: ignore[index]
        if dptr not in by_ptr:
            continue
        _, ms_idx, _, mpay = by_ptr[dptr]
        if id_name(ms_idx, mpay).startswith("MEcs_"):
            continue
        tv = struct.unpack_from(f"{endian}i", mpay, gf(ms_idx, "totvert")[2])[0]  # type: ignore[index]
        tp = struct.unpack_from(f"{endian}i", mpay, gf(ms_idx, "totpoly")[2])[0]  # type: ignore[index]
        tl = struct.unpack_from(f"{endian}i", mpay, gf(ms_idx, "totloop")[2])[0]  # type: ignore[index]
        if tv < 3 or tp < 1 or tl < 3:
            continue

        om_f = gf(s_idx, "object_to_world") or gf(s_idx, "obmat")
        assert om_f is not None
        obmat = np.array(struct.unpack_from(f"{endian}16f", pay, om_f[2]), dtype=np.float32).reshape(4, 4).T

        has_mirror = False
        mod_lb = gf(s_idx, "modifiers")
        if mod_lb is not None:
            cur_m = struct.unpack_from(f"{endian}{ptr_fmt}", pay, mod_lb[2])[0]
            while cur_m and cur_m in by_ptr:
                _, mds_idx, _, mdpay = by_ptr[cur_m]
                if structs[mds_idx][0] == "MirrorModifierData":
                    has_mirror = True
                cur_m = struct.unpack_from(f"{endian}{ptr_fmt}", mdpay, 0)[0]

        vg_names: list[str] = []
        vgn_f = gf(ms_idx, "vertex_group_names") or gf(s_idx, "defbase")
        vgn_pay = mpay if gf(ms_idx, "vertex_group_names") else pay
        if vgn_f is not None:
            cur_vg = struct.unpack_from(f"{endian}{ptr_fmt}", vgn_pay, vgn_f[2])[0]
            while cur_vg and cur_vg in by_ptr:
                _, vgs_idx, _, vgpay = by_ptr[cur_vg]
                nf_vg = gf(vgs_idx, "name")
                if nf_vg is not None:
                    vg_names.append(rstr(vgpay, nf_vg[2], nf_vg[3]))
                cur_vg = struct.unpack_from(f"{endian}{ptr_fmt}", vgpay, 0)[0]

        v_layers = _read_custom_layers(mpay, gf(ms_idx, "vdata")[2])  # type: ignore[index]
        l_layers = _read_custom_layers(mpay, gf(ms_idx, "ldata")[2])  # type: ignore[index]
        pos_ptr = next((dp for lt, ln, dp in v_layers if lt == 48 and ln == "position"), 0)
        dvert_ptr = next((dp for lt, ln, dp in v_layers if lt == 2), 0)
        cvert_ptr = next((dp for lt, ln, dp in l_layers if ln == ".corner_vert"), 0)
        uv_ptr = next((dp for lt, ln, dp in l_layers if lt == 49), 0)
        poff_f = gf(ms_idx, "poly_offset_indices") or gf(ms_idx, "face_offset_indices")
        poff_ptr = struct.unpack_from(f"{endian}{ptr_fmt}", mpay, poff_f[2])[0] if poff_f else 0
        if pos_ptr not in by_ptr or cvert_ptr not in by_ptr or poff_ptr not in by_ptr:
            continue

        verts_local = np.frombuffer(by_ptr[pos_ptr][3], dtype=f"{endian}f4", count=tv * 3).reshape(tv, 3).copy()
        corner_verts = np.frombuffer(by_ptr[cvert_ptr][3], dtype=f"{endian}i4", count=tl)
        poly_offs = np.frombuffer(by_ptr[poff_ptr][3], dtype=f"{endian}i4", count=tp + 1)
        uv_loops = (
            np.frombuffer(by_ptr[uv_ptr][3], dtype=f"{endian}f4", count=tl * 2).reshape(tl, 2).copy()
            if (uv_ptr in by_ptr and len(by_ptr[uv_ptr][3]) >= tl * 8)
            else np.zeros((tl, 2), dtype=np.float32)
        )

        def _build_skin(swap_lr: bool) -> tuple[np.ndarray, np.ndarray]:
            si = np.zeros((tv, 4), dtype=np.int32)
            sw = np.zeros((tv, 4), dtype=np.float32)
            mapped_vgs = [_map_vgroup_to_lbs_bone(_swap_lr_name(vn) if swap_lr else vn) for vn in vg_names]
            if dvert_ptr in by_ptr and mapped_vgs:
                dv_pay = by_ptr[dvert_ptr][3]
                dv_sz = structs[dvert_s][1]
                dw_p_off = gf(dvert_s, "dw")[2]  # type: ignore[index]
                tw_off = gf(dvert_s, "totweight")[2]  # type: ignore[index]
                for vi in range(min(tv, len(dv_pay) // dv_sz)):
                    base_dv = vi * dv_sz
                    dwp = struct.unpack_from(f"{endian}{ptr_fmt}", dv_pay, base_dv + dw_p_off)[0]
                    tw_n = struct.unpack_from(f"{endian}i", dv_pay, base_dv + tw_off)[0]
                    if dwp in by_ptr and tw_n > 0:
                        wpay = by_ptr[dwp][3]
                        accum: dict[int, float] = {}
                        for wi in range(min(tw_n, len(wpay) // dw_sz)):
                            g_nr, w_val = struct.unpack_from(f"{endian}if", wpay, wi * dw_sz)
                            if 0 <= g_nr < len(mapped_vgs) and w_val > 1e-4:
                                bi = mapped_vgs[g_nr]
                                accum[bi] = accum.get(bi, 0.0) + float(w_val)
                        if accum:
                            top4 = sorted(accum.items(), key=lambda kv: -kv[1])[:4]
                            s_tot = sum(v for _, v in top4) + 1e-8
                            for k_i, (bi, wv) in enumerate(top4):
                                si[vi, k_i] = bi
                                sw[vi, k_i] = wv / s_tot
            return si, sw

        for do_mir in ((False, True) if has_mirror else (False,)):
            v_loc = verts_local.copy()
            if do_mir:
                v_loc[:, 0] = -v_loc[:, 0]
            vh = np.concatenate([v_loc, np.ones((tv, 1), dtype=np.float32)], axis=1)
            v_k = _blender_to_kononect_xyz((vh @ obmat.T)[:, :3])

            si, sw = _build_skin(swap_lr=do_mir)
            unweighted = np.sum(sw, axis=1) < 1e-3
            if np.any(unweighted):
                b_mids = 0.5 * (b_head + b_tail)
                d2 = np.sum((v_k[unweighted, None, :] - b_mids[None, :, :]) ** 2, axis=2)
                si[unweighted, 0] = np.argmin(d2, axis=1)
                sw[unweighted, 0] = 1.0

            tris_obj, uvs_obj = [], []
            for pi in range(tp):
                l0, l1 = int(poly_offs[pi]), int(poly_offs[pi + 1])
                if l1 - l0 < 3:
                    continue
                i0 = int(corner_verts[l0])
                u0 = (float(uv_loops[l0, 0]), float(uv_loops[l0, 1]))
                for k_f in range(1, l1 - l0 - 1):
                    ia, ib = int(corner_verts[l0 + k_f]), int(corner_verts[l0 + k_f + 1])
                    ua = (float(uv_loops[l0 + k_f, 0]), float(uv_loops[l0 + k_f, 1]))
                    ub = (float(uv_loops[l0 + k_f + 1, 0]), float(uv_loops[l0 + k_f + 1, 1]))
                    if do_mir:
                        tris_obj.append((v_offset + i0, v_offset + ib, v_offset + ia))
                        uvs_obj.append((u0, ub, ua))
                    else:
                        tris_obj.append((v_offset + i0, v_offset + ia, v_offset + ib))
                        uvs_obj.append((u0, ua, ub))
            if tris_obj:
                all_verts.append(v_k)
                all_tris.append(np.asarray(tris_obj, dtype=np.int32))
                all_uvs.append(np.asarray(uvs_obj, dtype=np.float32))
                all_si.append(si)
                all_sw.append(sw)
                v_offset += tv

    if not all_verts:
        raise RuntimeError(f"No drawable humanoid meshes found inside {p.name}")

    verts = np.ascontiguousarray(np.concatenate(all_verts, axis=0), dtype=np.float32)
    tris = np.ascontiguousarray(np.concatenate(all_tris, axis=0), dtype=np.int32)
    uvs = np.ascontiguousarray(np.concatenate(all_uvs, axis=0), dtype=np.float32)
    tids = np.zeros(tris.shape[0], dtype=np.int32)
    si = np.ascontiguousarray(np.concatenate(all_si, axis=0), dtype=np.int32)
    sw = np.ascontiguousarray(np.concatenate(all_sw, axis=0), dtype=np.float32)
    atlas = _pack_texture_atlas([tex_main] if tex_main is not None else [], target_sz=512)
    tri_bgr = _compute_fallback_tri_bgr(uvs, tids, atlas)

    rest_h = float(np.max(verts[:, 1]) - np.min(verts[:, 1]))
    pelv_y = float(b_head[0, 1] - np.min(verts[:, 1]))
    return SkinnedBlendAvatar(
        name=p.stem,
        credit=credit or "Hatsune Miku 10th Edition Rig by Keven (@keyframechef) — https://keyframechef.gumroad.com/l/Miku10thEdition",
        verts_rest=verts,
        tris=tris,
        tri_uvs=uvs,
        tri_tex_idx=tids,
        tex_atlas=atlas,
        tri_bgr=tri_bgr,
        skin_idx=si,
        skin_w=sw,
        bone_rest_head=b_head,
        bone_rest_tail=b_tail,
        bone_rest_rot=b_rot,
        rest_height_m=max(0.5, rest_h),
        rest_pelvis_y=max(0.2, pelv_y),
    )


def load_avatar(path: str | Path, *, credit: str = "") -> SkinnedBlendAvatar:
    """Unified loader accepting `.glb`, `.gltf`, Sketchfab `.zip`, or Blender `.blend` rigged avatars."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".glb", ".gltf", ".zip"):
        return load_gltf_avatar(p, credit=credit)
    if ext == ".blend":
        return load_blend_avatar(p, credit=credit)
    raise ValueError(f"Unsupported avatar format {ext!r}; expected .glb, .gltf, .zip, or .blend")


_AVATAR_TLS = threading.local()


def _get_tls_zbuf(out_h: int, out_w: int) -> np.ndarray:
    buf = getattr(_AVATAR_TLS, "zbuf", None)
    if buf is None or buf.shape != (out_h, out_w):
        buf = np.empty((out_h, out_w), dtype=np.float32)
        _AVATAR_TLS.zbuf = buf
    buf.fill(1e6)
    return buf


_RASTER_BANDS = max(1, min(4, (os.cpu_count() or 2) // 2))
_RASTER_POOL: ThreadPoolExecutor | None = None
_RASTER_POOL_LOCK = threading.Lock()


def _raster_pool() -> ThreadPoolExecutor:
    global _RASTER_POOL
    with _RASTER_POOL_LOCK:
        if _RASTER_POOL is None:
            _RASTER_POOL = ThreadPoolExecutor(max_workers=_RASTER_BANDS, thread_name_prefix="AvatarRaster")
        return _RASTER_POOL


def to_display_joints(
    joints_3d: np.ndarray,
    states: tuple[str, ...] | list[str] | None = None,
    *,
    lr_swapped: bool = False,
    mirror: bool = False,
    floor_level: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """World-space skeleton -> the space Studio draws in: `mirror`, then `floor_level`, as for the wireframe.

    `lr_swapped` marks skeletons whose left/right labels are exchanged (the single-Kinect tracker runs on a
    mirrored image). Missing joints come back as "UNSEEN".
    """
    j3 = np.asarray(joints_3d[:20], dtype=np.float32).copy()
    st20 = list(states[:20]) if states is not None else ["VISIBLE"] * 20
    st20 += ["VISIBLE"] * (20 - len(st20))
    if lr_swapped:
        j3 = j3[_LR_SWAP_20]
        st20 = [st20[int(k)] for k in _LR_SWAP_20]
    # The floor transform would turn an all-zero "missing" joint into a plausible point, so flag it first.
    bad = ~(np.isfinite(j3).all(axis=1) & (np.abs(j3).sum(axis=1) > 0.05))
    for ji in np.nonzero(bad)[0]:
        st20[int(ji)] = "UNSEEN"
    j3[bad] = 0.0
    if mirror:
        j3[:, 0] *= -1.0
    if floor_level is not None:
        j3 = j3 @ np.asarray(floor_level[0], dtype=np.float32).T + np.asarray(floor_level[1], dtype=np.float32)[None, :]
    return j3, tuple(st20)


def render_skinned_avatar_onto_bgra(
    canvas_bgra: np.ndarray,
    avatar: SkinnedBlendAvatar,
    joints_3d: np.ndarray,
    *,
    cam_pos: np.ndarray,
    r_cam: np.ndarray,
    f_px: float,
    cx_o: float,
    cy_o: float,
    states: tuple[str, ...] | list[str] | None = None,
    mirror: bool = False,
    lr_swapped: bool = False,
    floor_level: tuple[np.ndarray, np.ndarray] | None = None,
    height_m: float | None = None,
    tint_rf_ghost: bool = False,
) -> int:
    """Draw the avatar, posed by an unmirrored world-space skeleton, onto `canvas_bgra` (alpha 255 where drawn)."""
    j3, st20 = to_display_joints(joints_3d, states, lr_swapped=lr_swapped, mirror=mirror, floor_level=floor_level)
    return render_display_avatar(
        canvas_bgra, avatar, j3, st20, native_handed=bool(mirror), cam_pos=cam_pos, r_cam=r_cam,
        f_px=f_px, cx_o=cx_o, cy_o=cy_o, height_m=height_m, tint_rf_ghost=tint_rf_ghost,
    )


def render_display_avatar(
    canvas_bgra: np.ndarray,
    avatar: SkinnedBlendAvatar,
    joints_disp: np.ndarray,
    states: tuple[str, ...] | list[str] | None,
    *,
    native_handed: bool,
    cam_pos: np.ndarray,
    r_cam: np.ndarray,
    f_px: float,
    cx_o: float,
    cy_o: float,
    height_m: float | None = None,
    tint_rf_ghost: bool = False,
) -> int:
    """Draw the avatar from joints already in display space (see `to_display_joints`)."""
    out_h, out_w = canvas_bgra.shape[:2]
    verts_w = avatar.skin_to_skeleton(joints_disp, states=states, native_handed=native_handed, height_m=height_m)
    if _njit is not None:
        su, sv, vz, tri_shade = _project_and_shade_njit(
            verts_w,
            avatar.tris,
            np.asarray(cam_pos, dtype=np.float32),
            np.asarray(r_cam, dtype=np.float32),
            float(f_px),
            float(cx_o),
            float(cy_o),
        )
        zbuf = _get_tls_zbuf(out_h, out_w)
        ys = sv[vz > 0.16]
        if ys.size == 0:
            return 0
        y_lo = int(np.clip(float(ys.min()) - 1.0, 0, out_h))
        y_hi = int(np.clip(float(ys.max()) + 2.0, 0, out_h))
        if y_hi <= y_lo:
            return 0

        def _band(y0: int, y1: int) -> int:
            return int(_rasterize_uv_zbuf_njit(
                canvas_bgra, zbuf, su, sv, vz, avatar.tris, avatar.tri_uvs,
                tri_shade, avatar.tri_tex_idx, avatar.tex_atlas, bool(tint_rf_ghost), y0, y1,
            ))

        n_b = _RASTER_BANDS if (y_hi - y_lo) >= 400 else 1
        if n_b == 1:
            return _band(y_lo, y_hi)
        # Bands write disjoint rows of the canvas and Z-buffer, and the kernel releases the GIL
        edges = np.linspace(y_lo, y_hi, n_b + 1).astype(int)
        return max(_raster_pool().map(_band, edges[:-1].tolist(), edges[1:].tolist()))

    cam_c = (verts_w - cam_pos[None, :]) @ r_cam.T
    vz = np.ascontiguousarray(cam_c[:, 2], dtype=np.float32)
    inv_z = f_px / np.maximum(vz, 0.14)
    su = np.ascontiguousarray(cam_c[:, 0] * inv_z + cx_o, dtype=np.float32)
    sv = np.ascontiguousarray(-cam_c[:, 1] * inv_z + cy_o, dtype=np.float32)

    t0, t1, t2 = avatar.tris[:, 0], avatar.tris[:, 1], avatar.tris[:, 2]
    e1 = verts_w[t1] - verts_w[t0]
    e2 = verts_w[t2] - verts_w[t0]
    nrm = np.cross(e1, e2)
    n_len = np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
    n_unit = nrm / n_len
    light_dir = np.array([-0.26, 0.62, -0.74], dtype=np.float32)
    tri_shade = np.ascontiguousarray(np.clip(0.68 + 0.36 * np.abs(n_unit @ light_dir), 0.58, 1.06), dtype=np.float32)

    # Zero-Numba fast OpenCV painter's fallback (used inside lean KononectStudio.exe!)
    vis_mask = (vz[t0] > 0.16) & (vz[t1] > 0.16) & (vz[t2] > 0.16)
    idx_v = np.nonzero(vis_mask)[0]
    if idx_v.size == 0:
        return 0
    tri_z = (vz[t0[idx_v]] + vz[t1[idx_v]] + vz[t2[idx_v]]) * (1.0 / 3.0)
    order = np.argsort(-tri_z)
    idx_s = idx_v[order]
    cols = np.clip(avatar.tri_bgr[idx_s].astype(np.float32) * tri_shade[idx_s, None], 0, 255).astype(np.int32)
    # Batch the vertex gather in NumPy so the Python loop only issues the fills
    lim = 4.0 * max(out_w, out_h)
    pts = np.stack([np.clip(su, -lim, lim), np.clip(sv, -lim, lim)], axis=1).astype(np.int32)[avatar.tris[idx_s]]
    px, py = pts[:, :, 0], pts[:, :, 1]
    on = (px.max(1) >= 0) & (px.min(1) < out_w) & (py.max(1) >= 0) & (py.min(1) < out_h)
    pts, cols = pts[on], cols[on]
    fill = cv2.fillConvexPoly
    for tri, (cb, cg, cr) in zip(pts, cols.tolist()):
        fill(canvas_bgra, tri, (cb, cg, cr, 255))
    return int(pts.shape[0])


def local_avatar_dirs(repo_root: Path | None = None) -> list[Path]:
    """Folders searched for the user's own avatars (never committed; see `.gitignore`)."""
    if repo_root is not None:
        return [Path(repo_root) / "assets" / "local_avatars"]
    dirs = [Path.home() / "Documents" / "KononectRecordings" / "avatars"]
    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).resolve().parent / "assets" / "local_avatars")
    else:
        dirs.append(Path(__file__).resolve().parent.parent / "assets" / "local_avatars")
    return dirs


def find_default_local_avatar(repo_root: Path | None = None) -> Path | None:
    """First `.glb`, `.gltf`, Sketchfab `.zip`, or `.blend` avatar in `local_avatar_dirs()`, or None."""
    for d in local_avatar_dirs(repo_root):
        if d.is_dir():
            hit = _find_avatar_in(d)
            if hit is not None:
                return hit
    return None


def _find_avatar_in(local_dir: Path) -> Path | None:
    for pattern in ("*.glb", "*.gltf"):
        hits = sorted(local_dir.rglob(pattern))
        if hits:
            return hits[0]
    for zf_p in sorted(local_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zf_p, "r") as zf:
                if any(n.lower().endswith((".glb", ".gltf")) for n in zf.namelist()):
                    return zf_p
        except Exception:
            continue
    hits_b = sorted(local_dir.rglob("*.blend"))
    if hits_b:
        return hits_b[0]
    return None


__all__ = [
    "SkinnedBlendAvatar",
    "load_avatar",
    "load_gltf_avatar",
    "load_blend_avatar",
    "render_skinned_avatar_onto_bgra",
    "render_display_avatar",
    "to_display_joints",
    "estimate_skeleton_height_m",
    "find_default_local_avatar",
    "local_avatar_dirs",
]
