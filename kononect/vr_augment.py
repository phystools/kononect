"""Physically Grounded Synthetic VR Headset (HMD) & Controller RGB-D Training Overlay (`kononect.vr_augment`).

Generates realistic VR-user training data from any recorded RGB or RGB-D dataset (without needing to wear a
physical headset during capture!) by projecting 3D-oriented VR HMDs, head straps, and optional hand controllers
consistently into BOTH:
  1. **RGB imagery** (front/oblique/side/back views with realistic lighting match, facial gasket, tracking cameras,
     and side/top head straps — properly hiding eyes/nose/ears just like a real headset!).
  2. **Metric 16-bit Depth (`depth_m`)** aligned via Kinect stereo calibration:
       - Matte white HMDs (`quest3`): add realistic `+8..10 cm` forward depth protrusion in front of the face.
       - Glossy black HMDs (`index`, `vive_pro`, `beyond`): reproduce **830 nm Kinect IR absorption (`0.0 m` voids)**
         on the dark/glossy visor so models & trackers train directly against real VR IR-hole physics!

Usage (Python):
    from kononect.vr_augment import overlay_vr_headset_rgbd, augment_dataset_bundle_with_vr_hmd
    rgb_vr, dep_vr, meta = overlay_vr_headset_rgbd(rgb, depth_m, kpts_2d, kpts_conf, style="quest3")

Usage (CLI):
    python -m kononect.vr_augment --input clip.zip --output clip_vr.zip --style random
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from kinect_turbo_capture import (
    CX_RGB,
    CY_RGB,
    FX_RGB,
    FY_RGB,
    rgb_to_depth_pixel,
)

HMDStyle = Literal["quest3", "index", "beyond", "vive_pro", "random"]


@dataclass(frozen=True)
class _HMDSpec:
    name: str
    width_m: float          # total visor width (X)
    height_m: float         # total visor height (Y)
    depth_m: float          # front-to-back visor thickness (Z protrusion)
    body_bgr: tuple[int, int, int]
    face_bgr: tuple[int, int, int]
    gasket_bgr: tuple[int, int, int]
    strap_bgr: tuple[int, int, int]
    accent_bgr: tuple[int, int, int]
    ir_absorb_prob: float   # probability of 830nm Kinect IR dropout (0.0 m void) on visor pixels
    has_triple_pills: bool = False
    gloss_strength: float = 0.25


HMD_SPECS: dict[str, _HMDSpec] = {
    "quest3": _HMDSpec(
        name="quest3",
        width_m=0.168,
        height_m=0.088,
        depth_m=0.078,
        body_bgr=(216, 218, 222),
        face_bgr=(224, 226, 230),
        gasket_bgr=(34, 34, 38),
        strap_bgr=(195, 198, 202),
        accent_bgr=(28, 30, 34),
        ir_absorb_prob=0.12,
        has_triple_pills=True,
        gloss_strength=0.18,
    ),
    "index": _HMDSpec(
        name="index",
        width_m=0.178,
        height_m=0.094,
        depth_m=0.098,
        body_bgr=(38, 38, 42),
        face_bgr=(20, 20, 24),
        gasket_bgr=(24, 24, 28),
        strap_bgr=(44, 44, 48),
        accent_bgr=(64, 68, 76),
        ir_absorb_prob=0.84,
        has_triple_pills=False,
        gloss_strength=0.45,
    ),
    "beyond": _HMDSpec(
        name="beyond",
        width_m=0.146,
        height_m=0.056,
        depth_m=0.048,
        body_bgr=(34, 34, 38),
        face_bgr=(26, 26, 30),
        gasket_bgr=(22, 22, 24),
        strap_bgr=(32, 32, 36),
        accent_bgr=(85, 80, 74),
        ir_absorb_prob=0.58,
        has_triple_pills=False,
        gloss_strength=0.22,
    ),
    "vive_pro": _HMDSpec(
        name="vive_pro",
        width_m=0.186,
        height_m=0.100,
        depth_m=0.104,
        body_bgr=(58, 38, 26),
        face_bgr=(44, 28, 20),
        gasket_bgr=(26, 26, 30),
        strap_bgr=(52, 36, 26),
        accent_bgr=(175, 115, 45),
        ir_absorb_prob=0.62,
        has_triple_pills=False,
        gloss_strength=0.30,
    ),
}

_STYLE_NAMES: tuple[str, ...] = ("quest3", "index", "beyond", "vive_pro")


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-5 else fallback.copy()


def _estimate_head_frame_3d(
    kpts_2d: np.ndarray,
    kpts_conf: np.ndarray,
    depth_m: np.ndarray | None,
    kpts_3d: np.ndarray | None,
    dcol: int,
    fx: float = FX_RGB,
    fy: float = FY_RGB,
    cx: float = CX_RGB,
    cy: float = CY_RGB,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Estimate metric 3D head `(center_m, right, up, fwd, z_head)` in Kononect World (X right, Y up, Z forward)."""
    # 1) Determine head center & depth
    has_3d = (
        kpts_3d is not None
        and kpts_3d.shape[0] >= 7
        and np.isfinite(kpts_3d[:7]).all()
        and float(kpts_3d[0, 2]) > 0.30
    )

    def _px_to_3d(u: float, v: float, z: float) -> np.ndarray:
        return np.array([(u - cx) * z / fx, -(v - cy) * z / fy, z], dtype=np.float64)

    # Estimate head Z from kpts_3d, depth_m, or shoulder-width pinhole prior
    z_head = 0.0
    if has_3d:
        z_head = float(kpts_3d[0, 2])
    elif depth_m is not None:
        h, w = depth_m.shape[:2]
        zs = []
        for j in (0, 1, 2, 5, 6):
            if j < len(kpts_conf) and float(kpts_conf[j]) >= 0.35:
                ud, vd = rgb_to_depth_pixel(float(kpts_2d[j, 0]), float(kpts_2d[j, 1]), 1.8, dcol, w=w)
                iu, iv = int(round(ud)), int(round(vd))
                if 4 <= iu < w - 4 and 4 <= iv < h - 4:
                    pat = depth_m[iv - 4 : iv + 5, iu - 4 : iu + 5]
                    val = pat[(pat > 0.35) & (pat < 4.5)]
                    if val.size >= 6:
                        zs.append(float(np.median(val)))
        if zs:
            z_head = float(np.median(zs))
    if z_head < 0.35:
        # Fallback from 2D shoulder width (~0.36m) or ear/eye span
        if float(kpts_conf[5]) >= 0.35 and float(kpts_conf[6]) >= 0.35:
            sh_px = float(np.hypot(kpts_2d[5, 0] - kpts_2d[6, 0], kpts_2d[5, 1] - kpts_2d[6, 1]))
            if sh_px > 24.0:
                z_head = float(np.clip(0.36 * fx / sh_px, 0.55, 4.2))
        if z_head < 0.35:
            z_head = 1.80

    # Gather available head landmarks in 3D
    pts: dict[int, np.ndarray] = {}
    for j in (0, 1, 2, 3, 4, 5, 6):
        if j < len(kpts_conf) and float(kpts_conf[j]) >= 0.28:
            if has_3d and float(kpts_3d[j, 2]) > 0.30:
                pts[j] = kpts_3d[j].astype(np.float64)
            else:
                pts[j] = _px_to_3d(float(kpts_2d[j, 0]), float(kpts_2d[j, 1]), z_head)

    head_pts = [pts[j] for j in (0, 1, 2, 3, 4) if j in pts]
    if not head_pts:
        # Fall back to neck/shoulders if face completely turned away
        if 5 in pts and 6 in pts:
            neck = 0.5 * (pts[5] + pts[6])
            center = neck + np.array([0.0, 0.19, 0.0], dtype=np.float64)
            right = _unit(pts[6] - pts[5], np.array([1.0, 0.0, 0.0]))
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            fwd = _unit(np.cross(right, up), np.array([0.0, 0.0, -1.0]))
            return center, right, up, fwd, float(center[2])
        return None

    # Head right axis: from left_ear/eye -> right_ear/eye (in person anatomy, COCO 1=L_eye, 2=R_eye, 3=L_ear, 4=R_ear;
    # when facing camera, person's LEFT is on image +X right, person's RIGHT is on image -X left -> anatomical right_to_left = L - R)
    # Use consistent camera-oriented basis: right_axis points from person's RIGHT ear/eye (2,4) -> LEFT ear/eye (1,3)
    # so when facing camera, right_axis ~= +X, up_axis ~= +Y, fwd_axis (face normal pointing OUT of face toward camera) ~= -Z!
    right_vec = None
    if 3 in pts and 4 in pts and float(np.linalg.norm(pts[3] - pts[4])) > 0.04:
        right_vec = pts[3] - pts[4]
    elif 1 in pts and 2 in pts and float(np.linalg.norm(pts[1] - pts[2])) > 0.025:
        right_vec = pts[1] - pts[2]
    elif 5 in pts and 6 in pts and float(np.linalg.norm(pts[5] - pts[6])) > 0.08:
        right_vec = pts[5] - pts[6]
    right = _unit(right_vec if right_vec is not None else np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))

    # Head up axis: from neck -> eye/ear midpoint, else world +Y
    up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if 5 in pts and 6 in pts:
        neck = 0.5 * (pts[5] + pts[6])
        eye_mid = (
            0.5 * (pts[1] + pts[2]) if (1 in pts and 2 in pts)
            else (0.5 * (pts[3] + pts[4]) if (3 in pts and 4 in pts) else pts[0])
        )
        cand_up = eye_mid - neck
        if float(np.linalg.norm(cand_up)) > 0.06:
            up_vec = cand_up
    # Orthogonalize up against right
    up = _unit(up_vec - float(np.dot(up_vec, right)) * right, np.array([0.0, 1.0, 0.0]))

    # Face forward normal (pointing OUT of the front of the face): right x up
    # Check with nose vs ear midpoint to resolve front vs back facing!
    fwd = _unit(np.cross(up, right), np.array([0.0, 0.0, -1.0]))
    # Verify: when facing camera, right ~= (+1,0,0), up ~= (0,+1,0) -> cross(up, right) = (0, 0, -1) (toward camera!).
    if 0 in pts and (3 in pts or 4 in pts):
        ear_ref = 0.5 * (pts[3] + pts[4]) if (3 in pts and 4 in pts) else (pts[3] if 3 in pts else pts[4])
        nose_dir = pts[0] - ear_ref
        if float(np.linalg.norm(nose_dir)) > 0.025:
            # Blend yaw/pitch from nose vector smoothly so side profiles & head turns orient the visor accurately!
            nd = _unit(nose_dir, fwd)
            if float(np.dot(nd, fwd)) < -0.25:
                fwd = -fwd
            else:
                fwd = _unit(0.55 * fwd + 0.45 * nd, fwd)
            right = _unit(np.cross(fwd, up), right)
            up = _unit(np.cross(right, fwd), up)

    # Center of head (cranium center between ears, slightly above nose)
    if 3 in pts and 4 in pts:
        center = 0.5 * (pts[3] + pts[4]) + 0.015 * up
    elif 1 in pts and 2 in pts:
        center = 0.5 * (pts[1] + pts[2]) - 0.065 * fwd
    elif 0 in pts:
        center = pts[0] + 0.025 * up - 0.085 * fwd
    else:
        center = np.mean(head_pts, axis=0)

    # Place visor front-center cleanly over the eyes/nose bridge
    return center, right, up, fwd, float(center[2])


def _project_pts(
    pts_3d: np.ndarray,
    fx: float = FX_RGB,
    fy: float = FY_RGB,
    cx: float = CX_RGB,
    cy: float = CY_RGB,
) -> tuple[np.ndarray, np.ndarray]:
    z = np.maximum(pts_3d[:, 2], 0.15)
    u = fx * pts_3d[:, 0] / z + cx
    v = cy - fy * pts_3d[:, 1] / z
    return np.stack([u, v], axis=1), z


def _match_scene_lighting(rgb_bgr: np.ndarray, center_uv: tuple[float, float], base_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Scale synthetic HMD albedo smoothly to match local room illumination so overlays look physically natural."""
    h, w = rgb_bgr.shape[:2]
    cu = int(np.clip(round(center_uv[0]), 24, max(24, w - 25)))
    cv_y = int(np.clip(round(center_uv[1]), 24, max(24, h - 25)))
    roi = rgb_bgr[max(0, cv_y - 40) : min(h, cv_y + 40), max(0, cu - 40) : min(w, cu + 40)]
    if roi.size == 0:
        return base_bgr
    # Use 85th-percentile local brightness (ignoring black hair/clothing) to estimate room illumination
    illum = float(np.percentile(roi, 85)) / 185.0
    scale = float(np.clip(illum, 0.45, 1.18))
    return tuple(int(np.clip(round(c * scale), 6, 250)) for c in base_bgr)  # type: ignore[return-value]


def _render_box_3d(
    rgb_out: np.ndarray,
    visor_mask: np.ndarray,
    visor_depth: np.ndarray,
    center: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    hx: float,
    hy: float,
    hz: float,
    face_colors: dict[str, tuple[int, int, int]],
    fx: float = FX_RGB,
    fy: float = FY_RGB,
    cx: float = CX_RGB,
    cy: float = CY_RGB,
    gloss: float = 0.25,
    triple_pills: bool = False,
) -> None:
    """Painter's-algorithm depth-sorted 3D oriented box renderer (writes RGB, mask, and per-pixel metric depth)."""
    # 8 corners in local frame: sx in {-1,+1}, sy in {-1,+1}, sz in {-1,+1} (+fwd = front face)
    corners = np.empty((8, 3), dtype=np.float64)
    idx = 0
    for sz in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sx in (-1.0, 1.0):
                corners[idx] = center + (sx * hx) * right + (sy * hy) * up + (sz * hz) * fwd
                idx += 1

    # 6 faces: (corner indices, local normal, face key)
    faces = [
        ((4, 5, 7, 6),  fwd,   "front"),
        ((0, 2, 3, 1), -fwd,   "back"),
        ((1, 3, 7, 5),  right, "right"),
        ((0, 4, 6, 2), -right, "left"),
        ((2, 6, 7, 3),  up,    "top"),
        ((0, 1, 5, 4), -up,    "bottom"),
    ]
    uv_all, z_all = _project_pts(corners, fx, fy, cx, cy)
    # Camera is at origin (0,0,0), viewing vector toward face center is +face_center
    light_dir = _unit(np.array([-0.25, 0.72, -0.65], dtype=np.float64), np.array([0.0, 1.0, 0.0]))

    draw_list = []
    for c_idxs, normal, key in faces:
        fc = np.mean(corners[list(c_idxs)], axis=0)
        # Back-face cull: keep faces whose outward normal points toward the camera at origin (dot(normal, -fc) > 0)
        view_dot = float(np.dot(normal, -fc))
        if view_dot <= 0.0:
            continue
        draw_list.append((float(fc[2]), c_idxs, normal, key, fc))

    # Paint far-to-near
    draw_list.sort(key=lambda item: -item[0])
    h, w = rgb_out.shape[:2]
    for z_mid, c_idxs, normal, key, fc in draw_list:
        poly = np.rint(uv_all[list(c_idxs)]).astype(np.int32)
        base_col = face_colors.get(key, face_colors["side"])
        lambert = 0.62 + 0.38 * max(0.0, float(np.dot(normal, light_dir)))
        # Subtle Blinn-Phong specular highlight on visor front
        v_dir = _unit(-fc, np.array([0.0, 0.0, -1.0]))
        half_v = _unit(light_dir + v_dir, light_dir)
        spec = (max(0.0, float(np.dot(normal, half_v))) ** 14) * gloss * 95.0 if key == "front" else 0.0
        col = tuple(int(np.clip(round(c * lambert + spec), 4, 252)) for c in base_col)

        fmask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(fmask, poly, 255, lineType=cv2.LINE_AA)
        m_bool = fmask > 127
        if not np.any(m_bool):
            continue
        rgb_out[m_bool] = col
        # Slight edge shading for realism
        cv2.polylines(rgb_out, [poly], True, tuple(max(4, c - 26) for c in col), 1, cv2.LINE_AA)
        visor_mask[m_bool] = True
        z_face = float(np.mean(z_all[list(c_idxs)]))
        # Keep closest depth at each pixel
        closer = m_bool & ((visor_depth <= 0.0) | (z_face < visor_depth))
        visor_depth[closer] = z_face

        # Quest-3 style triple front camera pills
        if key == "front" and triple_pills:
            pill_col = face_colors.get("accent", (24, 26, 30))
            for ox in (-0.52 * hx, 0.0, 0.52 * hx):
                p_top = center + ox * right + (0.28 * hy) * up + (hz * 1.02) * fwd
                p_bot = center + ox * right - (0.28 * hy) * up + (hz * 1.02) * fwd
                p_uv, _ = _project_pts(np.stack([p_top, p_bot], axis=0), fx, fy, cx, cy)
                rad_px = max(2, int(round(0.008 * fx / max(z_face, 0.35))))
                p0 = (int(round(p_uv[0, 0])), int(round(p_uv[0, 1])))
                p1 = (int(round(p_uv[1, 0])), int(round(p_uv[1, 1])))
                cv2.line(rgb_out, p0, p1, pill_col, max(2, rad_px * 2), cv2.LINE_AA)


def _draw_head_straps(
    rgb_out: np.ndarray,
    center: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    spec: _HMDSpec,
    strap_col: tuple[int, int, int],
    fx: float = FX_RGB,
    fy: float = FY_RGB,
    cx: float = CX_RGB,
    cy: float = CY_RGB,
) -> None:
    """Draw side & top elastic/rigid head straps wrapping around the cranium (visible from oblique/side/back views!)."""
    rx = 0.5 * spec.width_m * 0.94
    rz_front = 0.055
    rz_back = 0.115
    thick = max(2, int(round(0.022 * fx / max(float(center[2]), 0.35))))

    # Left & right side straps from visor temples around rear skull
    for sgn in (-1.0, 1.0):
        pts = []
        for t in np.linspace(0.0, 1.0, 7):
            ang = t * (math.pi * 0.52)
            px = sgn * rx * math.cos(ang * 0.72)
            pz = rz_front * (1.0 - t) - rz_back * math.sin(ang)
            py = 0.015 * math.sin(t * math.pi)
            p3 = center + px * right + py * up + pz * fwd
            # Only draw segments facing camera (or rear half when turned around)
            if float(np.dot(p3 - center, -p3)) > -0.02:
                pts.append(p3)
        if len(pts) >= 2:
            uv, _ = _project_pts(np.asarray(pts), fx, fy, cx, cy)
            cv2.polylines(rgb_out, [np.rint(uv).astype(np.int32)], False, strap_col, thick, cv2.LINE_AA)

    # Top over-crown strap
    top_pts = []
    for t in np.linspace(0.0, 1.0, 7):
        ang = t * math.pi
        pz = 0.075 * math.cos(ang) - 0.02
        py = 0.045 + 0.088 * math.sin(ang)
        p3 = center + py * up + pz * fwd
        top_pts.append(p3)
    uv_t, _ = _project_pts(np.asarray(top_pts), fx, fy, cx, cy)
    cv2.polylines(rgb_out, [np.rint(uv_t).astype(np.int32)], False, strap_col, max(2, int(thick * 0.85)), cv2.LINE_AA)


def _draw_vr_controllers(
    rgb_out: np.ndarray,
    depth_out: np.ndarray | None,
    kpts_2d: np.ndarray,
    kpts_conf: np.ndarray,
    kpts_3d: np.ndarray | None,
    spec: _HMDSpec,
    dcol: int,
    rng: np.random.Generator,
    fx: float = FX_RGB,
    fy: float = FY_RGB,
    cx: float = CX_RGB,
    cy: float = CY_RGB,
) -> int:
    """Overlay lightweight VR hand controllers (tracking ring + grip) on visible wrists (9, 10)."""
    drawn = 0
    h, w = rgb_out.shape[:2]
    for wj, ej in ((9, 7), (10, 8)):
        if float(kpts_conf[wj]) < 0.45:
            continue
        wu, wv = float(kpts_2d[wj, 0]), float(kpts_2d[wj, 1])
        if not (16.0 <= wu <= w - 16.0 and 16.0 <= wv <= h - 16.0):
            continue
        z_w = float(kpts_3d[wj, 2]) if (kpts_3d is not None and float(kpts_3d[wj, 2]) > 0.30) else 1.80
        # Forearm direction -> hand center slightly past wrist
        du, dv = 0.0, 1.0
        if float(kpts_conf[ej]) >= 0.35:
            vx, vy = wu - float(kpts_2d[ej, 0]), wv - float(kpts_2d[ej, 1])
            vn = math.hypot(vx, vy)
            if vn > 6.0:
                du, dv = vx / vn, vy / vn
        px_per_m = fx / max(z_w, 0.35)
        hu = int(round(wu + du * 0.065 * px_per_m))
        hv = int(round(wv + dv * 0.065 * px_per_m))
        r_ring = max(5, int(round(0.048 * px_per_m)))
        col_c = _match_scene_lighting(rgb_out, (hu, hv), spec.body_bgr)
        col_g = _match_scene_lighting(rgb_out, (hu, hv), spec.gasket_bgr)
        # Grip + halo ring
        p_grip = (int(round(hu - du * 0.055 * px_per_m)), int(round(hv - dv * 0.055 * px_per_m)))
        cv2.line(rgb_out, (hu, hv), p_grip, col_g, max(3, int(round(0.022 * px_per_m))), cv2.LINE_AA)
        cv2.ellipse(
            rgb_out,
            (hu, hv),
            (r_ring, max(3, int(round(r_ring * 0.65)))),
            math.degrees(math.atan2(dv, du)),
            0, 360,
            col_c,
            max(2, int(round(0.011 * px_per_m))),
            cv2.LINE_AA,
        )
        if depth_out is not None and spec.ir_absorb_prob > 0.50:
            ud, vd = rgb_to_depth_pixel(float(hu), float(hv), z_w, dcol, w=depth_out.shape[1])
            iu, iv = int(round(ud)), int(round(vd))
            rd = max(2, r_ring // 2)
            y0, y1 = max(0, iv - rd), min(depth_out.shape[0], iv + rd)
            x0, x1 = max(0, iu - rd), min(depth_out.shape[1], iu + rd)
            if y1 > y0 and x1 > x0:
                drop = rng.random((y1 - y0, x1 - x0)) < (spec.ir_absorb_prob * 0.65)
                depth_out[y0:y1, x0:x1][drop] = 0.0
        drawn += 1
    return drawn


def overlay_vr_headset_rgbd(
    rgb_bgr: np.ndarray,
    depth_m: np.ndarray | None,
    kpts_2d: np.ndarray,
    kpts_conf: np.ndarray,
    *,
    kpts_3d: np.ndarray | None = None,
    style: HMDStyle = "random",
    include_controllers: bool = True,
    dcol: int = 0,
    fx: float = FX_RGB,
    fy: float = FY_RGB,
    cx: float = CX_RGB,
    cy: float = CY_RGB,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Composite a 3D-oriented VR headset + straps (+ optional controllers) consistently onto RGB and metric Depth!

    Returns `(aug_rgb_bgr, aug_depth_m, meta)` where `meta` records `applied`, `style`, `visor_pixels`,
    `ir_drop_pixels`, and `controllers_drawn`.
    """
    gen = rng if rng is not None else np.random.default_rng()
    chosen = str(gen.choice(_STYLE_NAMES)) if style == "random" else style
    spec = HMD_SPECS.get(chosen, HMD_SPECS["quest3"])

    out_rgb = rgb_bgr.copy()
    out_dep = depth_m.copy() if depth_m is not None else None

    frame = _estimate_head_frame_3d(kpts_2d, kpts_conf, depth_m, kpts_3d, dcol=dcol, fx=fx, fy=fy, cx=cx, cy=cy)
    if frame is None:
        return out_rgb, out_dep, {"applied": False, "style": spec.name, "visor_pixels": 0, "ir_drop_pixels": 0, "controllers_drawn": 0}

    center, right, up, fwd, z_head = frame
    # Project head center to match scene lighting
    c_uv, _ = _project_pts(center[None, :], fx, fy, cx, cy)
    body_c = _match_scene_lighting(rgb_bgr, (float(c_uv[0, 0]), float(c_uv[0, 1])), spec.body_bgr)
    face_c = _match_scene_lighting(rgb_bgr, (float(c_uv[0, 0]), float(c_uv[0, 1])), spec.face_bgr)
    gask_c = _match_scene_lighting(rgb_bgr, (float(c_uv[0, 0]), float(c_uv[0, 1])), spec.gasket_bgr)
    strap_c = _match_scene_lighting(rgb_bgr, (float(c_uv[0, 0]), float(c_uv[0, 1])), spec.strap_bgr)
    acc_c = _match_scene_lighting(rgb_bgr, (float(c_uv[0, 0]), float(c_uv[0, 1])), spec.accent_bgr)

    # 1) Draw head straps first so front visor naturally occludes straps when facing camera
    _draw_head_straps(out_rgb, center, right, up, fwd, spec, strap_c, fx=fx, fy=fy, cx=cx, cy=cy)

    # 2) Render 3D visor box positioned in front of eye bridge (+0.075m along face forward normal)
    h, w = out_rgb.shape[:2]
    visor_mask = np.zeros((h, w), dtype=bool)
    visor_depth = np.zeros((h, w), dtype=np.float32)

    # Dark facial interface gasket right behind the main visor shell
    gasket_center = center + (0.068 * fwd) + (0.008 * up)
    _render_box_3d(
        out_rgb, visor_mask, visor_depth,
        gasket_center, right, up, fwd,
        hx=0.47 * spec.width_m, hy=0.47 * spec.height_m, hz=0.022,
        face_colors={"front": gask_c, "back": gask_c, "side": gask_c, "left": gask_c, "right": gask_c, "top": gask_c, "bottom": gask_c},
        fx=fx, fy=fy, cx=cx, cy=cy, gloss=0.05,
    )

    # Main HMD visor housing protruding forward
    visor_center = center + (0.075 + 0.5 * spec.depth_m) * fwd + (0.008 * up)
    _render_box_3d(
        out_rgb, visor_mask, visor_depth,
        visor_center, right, up, fwd,
        hx=0.50 * spec.width_m, hy=0.50 * spec.height_m, hz=0.50 * spec.depth_m,
        face_colors={
            "front": face_c, "back": gask_c, "side": body_c,
            "left": body_c, "right": body_c, "top": body_c, "bottom": body_c, "accent": acc_c,
        },
        fx=fx, fy=fy, cx=cx, cy=cy, gloss=spec.gloss_strength, triple_pills=spec.has_triple_pills,
    )

    # Subtle 3x3 feather along visor boundary so edges blend naturally without harsh synthetic aliasing
    visor_px = int(np.count_nonzero(visor_mask))
    ir_drop_px = 0
    if visor_px > 0:
        ker = np.ones((3, 3), dtype=np.uint8)
        v_u8 = visor_mask.astype(np.uint8)
        border = (cv2.dilate(v_u8, ker) - cv2.erode(v_u8, ker)) > 0
        if np.any(border):
            blurred = cv2.GaussianBlur(out_rgb, (3, 3), 0)
            out_rgb[border] = blurred[border]

        # 3) Update metric depth_m via stereo RGB->Depth pixel mapping (either protrusion OR glossy-black IR absorption!)
        if out_dep is not None:
            dh, dw = out_dep.shape[:2]
            ys, xs = np.nonzero(visor_mask)
            zs = visor_depth[ys, xs]
            # Vectorized approximate shift using average visor depth (sub-pixel accurate across the 16 cm HMD!)
            z_avg = float(np.median(zs)) if zs.size > 0 else z_head
            ud0, vd0 = rgb_to_depth_pixel(float(c_uv[0, 0]), float(c_uv[0, 1]), z_avg, dcol, w=dw)
            du_shift = ud0 - float(c_uv[0, 0])
            dv_shift = vd0 - float(c_uv[0, 1])
            xd = np.rint(xs.astype(np.float32) + du_shift).astype(np.int32)
            yd = np.rint(ys.astype(np.float32) + dv_shift).astype(np.int32)
            inb = (xd >= 0) & (xd < dw) & (yd >= 0) & (yd < dh)
            xd, yd, zs = xd[inb], yd[inb], zs[inb]
            if xd.size > 0:
                if spec.ir_absorb_prob > 0.0:
                    # Spatially correlated PS1080 9x9 structured-light speckle dropout patches (matches real Kinect IR holes!)
                    coarse = gen.random((max(4, dh // 5), max(4, dw // 5))).astype(np.float32)
                    field = cv2.resize(coarse, (dw, dh), interpolation=cv2.INTER_LINEAR)
                    # Blend 75% correlated patch field + 25% pixel-edge noise so holes form realistic blobs
                    p_field = 0.75 * field[yd, xd] + 0.25 * gen.random(xd.size)
                    drop = p_field < spec.ir_absorb_prob
                    ir_drop_px = int(np.count_nonzero(drop))
                    out_dep[yd[drop], xd[drop]] = 0.0
                    keep = ~drop
                    if np.any(keep):
                        # Small realistic Kinect quantization jitter (+-3 mm)
                        noise = gen.normal(0.0, 0.003, size=int(np.count_nonzero(keep))).astype(np.float32)
                        out_dep[yd[keep], xd[keep]] = np.maximum(0.35, zs[keep] + noise)
                else:
                    out_dep[yd, xd] = np.maximum(0.35, zs)

    ctrl_n = 0
    if include_controllers:
        ctrl_n = _draw_vr_controllers(
            out_rgb, out_dep, kpts_2d, kpts_conf, kpts_3d, spec, dcol=dcol, rng=gen, fx=fx, fy=fy, cx=cx, cy=cy
        )

    return out_rgb, out_dep, {
        "applied": visor_px > 0,
        "style": spec.name,
        "visor_pixels": visor_px,
        "ir_drop_pixels": ir_drop_px,
        "controllers_drawn": ctrl_n,
    }


def augment_dataset_bundle_with_vr_hmd(
    input_zip: str | Path,
    output_zip: str | Path,
    *,
    style: HMDStyle = "random",
    include_controllers: bool = True,
    seed: int = 42,
    max_frames: int | None = None,
) -> Path:
    """Convert any recorded Kononect `.zip` dataset into a verified VR-headset-augmented `.zip` training bundle!

    Runs our pose detector on each original (un-occluded) camera view to locate true head & wrist landmarks,
    then composites a consistent VR HMD + straps (+ optional controllers) onto EVERY camera's RGB & metric Depth!
    """
    from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation, MultiViewFrame
    from kononect.recorder import KononectBundlePlayer, KononectDatasetRecorder, verify_dataset_bundle
    from pose_estimator_dml import DirectMLPoseEngine

    in_p = Path(input_zip)
    out_p = Path(output_zip)
    rng = np.random.default_rng(seed)
    chosen_style: HMDStyle = str(rng.choice(_STYLE_NAMES)) if style == "random" else style  # type: ignore[assignment]

    pe = DirectMLPoseEngine(device_id=0, detect_interval=4, backbone="vitpose-plus-small", seg_model="n")
    try:
        with KononectBundlePlayer(in_p) as pl:
            # Build dummy metadata nodes matching the source bundle
            class _StubNode:
                def __init__(self, cid: str, has_dep: bool) -> None:
                    self.cam_id = cid
                    self.modality = CameraModality.RGBD if has_dep else CameraModality.RGB
                    self.intrinsics = CameraIntrinsics.kinect_rgb_vga() if has_dep else CameraIntrinsics.ps3_eye_vga()
                    self.extrinsics = CameraExtrinsics.identity_kononect_world()
                    self.label = f"VR-Aug({cid})"

            nodes = [_StubNode(cid, cid in pl._depth_frames) for cid in pl.cam_ids]
            rec = KononectDatasetRecorder(
                out_dir=out_p.with_suffix(""),
                nodes=nodes,  # type: ignore[arg-type]
                privacy="none",
                target_fps=pl.target_fps,
                notes=f"Synthetic VR-HMD ({chosen_style}, controllers={include_controllers}) augmented from {in_p.name}",
            )
            n_tot = pl.num_frames if max_frames is None else min(pl.num_frames, int(max_frames))
            for fi in range(n_tot):
                meta, cams = pl.read_frame(fi)
                t_rel = float(meta.get("t_rel", fi / max(pl.target_fps, 1.0)))
                obs_map: dict[str, CameraObservation] = {}
                for cid in pl.cam_ids:
                    rgb, dep = cams.get(cid, (None, None))
                    if rgb is None:
                        continue
                    cmeta = meta.get("cameras", {}).get(cid, {})
                    dcol = int(cmeta.get("dcol", 0))
                    # Per-camera 2D pose from original clean frame so HMD anchors accurately in every view!
                    pe.reset()
                    p2d = pe.infer(rgb, depth_m=dep, dcol=dcol, force_detect=True)
                    intr = CameraIntrinsics.kinect_rgb_vga() if dep is not None else CameraIntrinsics.ps3_eye_vga()
                    if p2d.bbox_xyxy is not None:
                        aug_rgb, aug_dep, _ = overlay_vr_headset_rgbd(
                            rgb, dep, p2d.kpts_xy, p2d.rtm_conf,
                            style=chosen_style,
                            include_controllers=include_controllers,
                            dcol=dcol,
                            fx=intr.fx, fy=intr.fy, cx=intr.cx, cy=intr.cy,
                            rng=rng,
                        )
                    else:
                        aug_rgb, aug_dep = rgb, dep
                    obs_map[cid] = CameraObservation(
                        cam_id=cid,
                        modality=CameraModality.RGBD if aug_dep is not None else CameraModality.RGB,
                        timestamp=t_rel,
                        intrinsics=intr,
                        extrinsics=CameraExtrinsics.identity_kononect_world(),
                        rgb_bgr=aug_rgb,
                        depth_m=aug_dep,
                        fps=pl.target_fps,
                        seq=fi,
                        dcol=dcol,
                        flip_depth_x=bool(cmeta.get("flip_depth_x", True)),
                        depth_is_kinect_ir=bool(cmeta.get("depth_is_kinect_ir", aug_dep is not None)),
                    )
                rec.write_frame(MultiViewFrame(timestamp=t_rel, observations=obs_map, max_skew_ms=0.0))
            zp = rec.finalize_bundle(out_p)
            verify_dataset_bundle(zp)
            return zp
    finally:
        pe.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply synthetic 3D VR Headset + Controller RGB-D overlay to a Kononect .zip dataset.")
    ap.add_argument("--input", required=True, help="Source recorded .zip bundle")
    ap.add_argument("--output", required=True, help="Output VR-HMD augmented .zip bundle")
    ap.add_argument("--style", choices=("random", "quest3", "index", "beyond", "vive_pro"), default="random")
    ap.add_argument("--no-controllers", action="store_true", help="Disable hand controller overlay")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-frames", type=int, default=0, help="Optional frame limit (0 = all)")
    args = ap.parse_args()
    out = augment_dataset_bundle_with_vr_hmd(
        args.input,
        args.output,
        style=args.style,
        include_controllers=not args.no_controllers,
        seed=args.seed,
        max_frames=args.max_frames if args.max_frames > 0 else None,
    )
    print(f"Saved VR-HMD augmented training dataset -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
