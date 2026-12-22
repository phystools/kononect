"""Kononect Studio — Windows 11 Fluent UI Standalone SDK Previewer, 3D Point Cloud Inspector & Clip Player.

Built with **Fluent UI** (`PySide6` + `PySide6-Fluent-Widgets`, `MSFluentWindow` + Windows 11 Mica dark mode)
with zero ML/GPU runtime dependencies (optional lightweight Tkinter fallback if PySide6 is not installed):
  - Untouched **Stock Xbox 360 Kinect 1414 & 1473** (30 Hz ISO — zero firmware flash, zero webcam needed!)
  - **Modded `bulk_3072_v3` Kinect 1414 & 1473** (60–129 Hz BULK + live Optical Near Mode & safe `OP 0x1F` IR laser toggle!)
  - **PlayStation 3 Eyes (`60–187 Hz`)** and optional **USB Webcams / RTSP streams**
  - **Kinect Studio 2×2 Quad View**: RGB | Colorized Metric Depth (+ histogram) | Interactive 3D Point Cloud (drag-to-orbit, scroll-to-zoom) | RGB-D Stereo Alignment Overlay
  - **Interactive Cursor 3D Probe**: Hover RGB, Depth, or Alignment to read live `(u, v)`, metric `Z`, and 3D world `(X, Y, Z)` meters
  - **Raw Recording, `.zip` Timeline Scrubber & `.ply` 3D Export**: Record raw / blurred / depth-only `.zip` clips, scrub any saved clip frame-by-frame, and export colored `.ply` 3D point clouds + 16-bit depth PNGs!
  - **Built-In Kinect Diagnostics & Driver Troubleshooter**: Real-time detection of missing 12 V power (`045E:02B0` motor-only), missing WinUSB driver (`-12`), busy/in-use (`-6`), and stream stalls with plain-English fixes!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from kinect_turbo_capture import CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB, T_IR_TO_RGB
from .kinect_errors import KinectError
from .multikonnect.sources import CameraNode, KinectNode, discover_all_cameras
from .multikonnect.types import MultiViewFrame
from .recorder import (
    KononectBundlePlayer,
    KononectDatasetRecorder,
    PrivacyMode,
    _LightweightCaptureRig,
    _parse_recorder_cam_spec,
    render_depth_colormap,
    verify_dataset_bundle,
)

STUDIO_CMAPS: dict[str, int] = {
    "TURBO": cv2.COLORMAP_TURBO,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "JET": cv2.COLORMAP_JET,
    "VIRIDIS": cv2.COLORMAP_VIRIDIS,
    "BONE": cv2.COLORMAP_BONE,
}

STUDIO_LAYOUTS: tuple[str, ...] = (
    "Quad (RGB | Depth | 3D | Align)",
    "Split (RGB | Depth)",
    "3D Point Cloud",
    "RGB-D Alignment Overlay",
    "RGB Only",
    "Depth Only",
)


# ============================================================================
# Headless-Testable Core Visualization, Stereo Alignment & 3D Point Cloud Engine
# ============================================================================

def bgr_to_tk_ppm(bgr: np.ndarray) -> bytes:
    """Zero-Pillow conversion of `(H, W, 3)` uint8 BGR -> binary PPM `P6` bytes (used by Tkinter fallback)."""
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    h, w = rgb.shape[:2]
    return f"P6 {w} {h} 255\n".encode("ascii") + rgb.tobytes()


def pixel_depth_to_world_xyz(
    u: float,
    v: float,
    z_m: float,
    width: int = 640,
    height: int = 480,
    is_depth_frame: bool = True,
) -> tuple[float, float, float]:
    """Back-project pixel `(u, v)` at metric depth `z_m` into right-handed Kononect World `(X right, Y up, Z fwd)`."""
    if z_m <= 0.05:
        return 0.0, 0.0, 0.0
    sx = float(width) / 640.0
    sy = float(height) / 480.0
    fx = (FX_IR if is_depth_frame else FX_RGB) * sx
    fy = (FY_IR if is_depth_frame else FY_RGB) * sy
    cx = (CX_IR if is_depth_frame else CX_RGB) * sx
    cy = (CY_IR if is_depth_frame else CY_RGB) * sy
    x = (float(u) - cx) * float(z_m) / max(fx, 1.0)
    y = -(float(v) - cy) * float(z_m) / max(fy, 1.0)
    return float(x), float(y), float(z_m)


def render_depth_histogram_overlay(
    vis_bgr: np.ndarray,
    depth_m: np.ndarray,
    z_min: float = 0.40,
    z_max: float = 4.50,
) -> np.ndarray:
    """Draw a compact translucent live metric depth histogram sparkline in the top-right corner."""
    out = vis_bgr.copy()
    h, w = out.shape[:2]
    box_w, box_h = min(168, w // 3), 56
    x0 = w - box_w - 8
    y0 = 32
    if x0 < 8 or y0 + box_h >= h - 22:
        return out

    d = depth_m[::4, ::4]
    valid = d[np.isfinite(d) & (d >= z_min) & (d <= z_max)]
    sub = out[y0 : y0 + box_h, x0 : x0 + box_w]
    sub[:] = (sub.astype(np.float32) * 0.35 + np.array([18, 22, 30], dtype=np.float32) * 0.65).astype(np.uint8)
    cv2.rectangle(out, (x0, y0), (x0 + box_w, y0 + box_h), (70, 85, 105), 1)
    if valid.size > 0:
        bins = 32
        hist, _ = np.histogram(valid, bins=bins, range=(z_min, z_max))
        peak = max(int(hist.max()), 1)
        bar_w = max(1, (box_w - 8) // bins)
        for bi, cnt in enumerate(hist):
            bh = int(round((float(cnt) / float(peak)) * (box_h - 18)))
            bx0 = x0 + 4 + bi * bar_w
            bx1 = min(x0 + box_w - 4, bx0 + max(1, bar_w - 1))
            if bh > 0:
                cv2.rectangle(out, (bx0, y0 + box_h - 14 - bh), (bx1, y0 + box_h - 14), (168, 213, 88), -1)
    cv2.putText(out, f"{z_min:.1f}m", (x0 + 4, y0 + box_h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (190, 205, 220), 1, cv2.LINE_AA)
    cv2.putText(out, f"{z_max:.1f}m", (x0 + box_w - 34, y0 + box_h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (190, 205, 220), 1, cv2.LINE_AA)
    return out


def render_rgbd_alignment_overlay(
    rgb_bgr: np.ndarray | None,
    depth_m: np.ndarray | None,
    dcol: int = 0,
    cmap: int = cv2.COLORMAP_TURBO,
    z_min: float = 0.40,
    z_max: float = 4.50,
    alpha: float = 0.48,
    out_w: int = 480,
    out_h: int = 360,
) -> np.ndarray:
    """Project metric Kinect depth onto RGB using calibrated stereo extrinsics (`T_IR_TO_RGB` + `dcol`) for alignment QA."""
    if rgb_bgr is None and depth_m is None:
        blank = np.full((out_h, out_w, 3), 24, dtype=np.uint8)
        cv2.putText(blank, "No RGB-D stream", (20, out_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 165, 185), 1, cv2.LINE_AA)
        return blank
    if rgb_bgr is None:
        assert depth_m is not None
        return cv2.resize(render_depth_colormap(depth_m, cmap=cmap, z_min=z_min, z_max=z_max), (out_w, out_h))
    if depth_m is None:
        return cv2.resize(rgb_bgr, (out_w, out_h))

    dh, dw = depth_m.shape[:2]
    d_sub = depth_m[::2, ::2]
    sh, sw = d_sub.shape
    ys, xs = np.mgrid[0:sh, 0:sw]
    u_ir = (xs.astype(np.float32) * 2.0) * (640.0 / float(dw)) + 0.5 * float(dcol)
    v_ir = (ys.astype(np.float32) * 2.0) * (480.0 / float(dh))
    valid = np.isfinite(d_sub) & (d_sub >= z_min) & (d_sub <= z_max)

    aligned_d = np.zeros((sh, sw), dtype=np.float32)
    if np.any(valid):
        z = d_sub[valid]
        x_ir = (u_ir[valid] - CX_IR) * z / FX_IR
        y_ir = (v_ir[valid] - CY_IR) * z / FY_IR
        x_rgb = x_ir + float(T_IR_TO_RGB[0])
        y_rgb = y_ir + float(T_IR_TO_RGB[1])
        z_rgb = np.maximum(z + float(T_IR_TO_RGB[2]), 0.25)
        u_r = np.rint(((x_rgb * FX_RGB / z_rgb) + CX_RGB) * (sw / 640.0)).astype(np.int32)
        v_r = np.rint(((y_rgb * FY_RGB / z_rgb) + CY_RGB) * (sh / 480.0)).astype(np.int32)
        inb = (u_r >= 0) & (u_r < sw) & (v_r >= 0) & (v_r < sh)
        aligned_d[v_r[inb], u_r[inb]] = z[inb]

    dep_vis = render_depth_colormap(aligned_d, cmap=cmap, z_min=z_min, z_max=z_max, annotate=False)
    dep_vis = cv2.resize(dep_vis, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    rgb_rs = cv2.resize(rgb_bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize((aligned_d > 0.1).astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST) > 0
    blended = rgb_rs.copy()
    blended[mask] = (
        rgb_rs[mask].astype(np.float32) * (1.0 - alpha) + dep_vis[mask].astype(np.float32) * alpha
    ).astype(np.uint8)
    return blended


def render_point_cloud_view(
    depth_m: np.ndarray | None,
    rgb_bgr: np.ndarray | None = None,
    *,
    yaw_deg: float = -22.0,
    pitch_deg: float = 16.0,
    zoom: float = 1.0,
    out_w: int = 480,
    out_h: int = 360,
    z_min: float = 0.35,
    z_max: float = 4.50,
    dcol: int = 0,
    cmap: int = cv2.COLORMAP_TURBO,
    stride: int = 3,
) -> np.ndarray:
    """Fast pure-NumPy/OpenCV interactive 3D Point Cloud renderer (~3 ms!) with floor grid, frustum, & RGB coloring."""
    canvas = np.full((out_h, out_w, 3), (24, 21, 18), dtype=np.uint8)

    target = np.array([0.0, -0.02, 1.95], dtype=np.float32)
    dist = float(np.clip(2.85 / max(zoom, 0.25), 0.7, 9.0))
    yr = math.radians(yaw_deg)
    pr = math.radians(np.clip(pitch_deg, -80.0, 80.0))
    cam_pos = target + np.array(
        [
            dist * math.cos(pr) * math.sin(yr),
            dist * math.sin(pr),
            -dist * math.cos(pr) * math.cos(yr),
        ],
        dtype=np.float32,
    )
    fwd = target - cam_pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up_w)
    rn = float(np.linalg.norm(right))
    right = (right / rn) if rn > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = np.cross(right, fwd)
    f_px = float(min(out_w, out_h)) * 1.05
    cx_o, cy_o = out_w * 0.5, out_h * 0.5

    def project_pts(pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts_w - cam_pos[None, :]
        xc = rel @ right
        yc = rel @ up
        zc = rel @ fwd
        ok = zc > 0.12
        inv_z = np.where(ok, 1.0 / np.maximum(zc, 0.12), 0.0)
        u = (xc * inv_z * f_px + cx_o).astype(np.int32)
        v = (-yc * inv_z * f_px + cy_o).astype(np.int32)
        return u, v, zc

    # 1) 3D floor grid
    floor_y = -0.85
    grid_lines: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for gx in np.linspace(-2.0, 2.0, 9):
        grid_lines.append(((float(gx), floor_y, 0.5), (float(gx), floor_y, 4.0)))
    for gz in np.linspace(0.5, 4.0, 8):
        grid_lines.append(((-2.0, floor_y, float(gz)), (2.0, floor_y, float(gz))))
    for p0, p1 in grid_lines:
        seg = np.array([p0, p1], dtype=np.float32)
        uu, vv, zz = project_pts(seg)
        if zz[0] > 0.15 and zz[1] > 0.15:
            cv2.line(canvas, (int(uu[0]), int(vv[0])), (int(uu[1]), int(vv[1])), (52, 46, 40), 1, cv2.LINE_AA)

    # 2) Sensor frustum + XYZ axes at origin
    frust = np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.28, 0.21, 0.50],
            [0.28, 0.21, 0.50],
            [0.28, -0.21, 0.50],
            [-0.28, -0.21, 0.50],
            [0.35, 0.0, 0.0],
            [0.0, 0.35, 0.0],
            [0.0, 0.0, 0.45],
        ],
        dtype=np.float32,
    )
    fu, fv, fz = project_pts(frust)
    for a, b in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
        if fz[a] > 0.12 and fz[b] > 0.12:
            cv2.line(canvas, (int(fu[a]), int(fv[a])), (int(fu[b]), int(fv[b])), (165, 130, 82), 1, cv2.LINE_AA)
    for idx_ax, col_ax in ((5, (70, 90, 240)), (6, (90, 225, 120)), (7, (240, 170, 70))):
        if fz[0] > 0.12 and fz[idx_ax] > 0.12:
            cv2.line(canvas, (int(fu[0]), int(fv[0])), (int(fu[idx_ax]), int(fv[idx_ax])), col_ax, 2, cv2.LINE_AA)

    # 3) Back-project and paint far-to-near colored 3D point cloud
    n_pts = 0
    if depth_m is not None and depth_m.size > 0:
        dh, dw = depth_m.shape[:2]
        st = max(1, int(stride))
        d_sub = depth_m[::st, ::st]
        sh, sw = d_sub.shape
        ys, xs = np.mgrid[0:sh, 0:sw]
        u_ir = xs.astype(np.float32) * float(st) * (640.0 / float(dw)) + 0.5 * float(dcol)
        v_ir = ys.astype(np.float32) * float(st) * (480.0 / float(dh))
        valid = np.isfinite(d_sub) & (d_sub >= z_min) & (d_sub <= z_max)
        if np.any(valid):
            z = d_sub[valid]
            x = (u_ir[valid] - CX_IR) * z / FX_IR
            y = -(v_ir[valid] - CY_IR) * z / FY_IR
            pts = np.stack([x, y, z], axis=-1)

            if rgb_bgr is not None and rgb_bgr.size > 0:
                rh, rw = rgb_bgr.shape[:2]
                x_rgb = x + float(T_IR_TO_RGB[0])
                y_rgb = -y + float(T_IR_TO_RGB[1])
                z_rgb = np.maximum(z + float(T_IR_TO_RGB[2]), 0.25)
                ur = np.clip(np.rint(((x_rgb * FX_RGB / z_rgb) + CX_RGB) * (rw / 640.0)).astype(np.int32), 0, rw - 1)
                vr = np.clip(np.rint(((y_rgb * FY_RGB / z_rgb) + CY_RGB) * (rh / 480.0)).astype(np.int32), 0, rh - 1)
                cols = rgb_bgr[vr, ur]
            else:
                norm = np.clip((z_max - z) / max(z_max - z_min, 0.1), 0.0, 1.0)
                u8 = np.rint(norm * 255.0).astype(np.uint8).reshape(-1, 1)
                cols = cv2.applyColorMap(u8, int(cmap)).reshape(-1, 3)

            pu, pv, pz = project_pts(pts)
            inb = (pz > 0.15) & (pu >= 1) & (pu < out_w - 1) & (pv >= 1) & (pv < out_h - 1)
            if np.any(inb):
                pu, pv, pz, cols = pu[inb], pv[inb], pz[inb], cols[inb]
                order = np.argsort(-pz)
                pu, pv, cols = pu[order], pv[order], cols[order]
                canvas[pv, pu] = cols
                canvas[pv, pu + 1] = cols
                canvas[pv + 1, pu] = cols
                n_pts = int(pu.size)

    cv2.rectangle(canvas, (0, out_h - 24), (out_w, out_h), (20, 22, 28), -1)
    footer = f"3D Cloud ({n_pts:,} pts) | drag: orbit  wheel: zoom  2x: reset | yaw {yaw_deg:+.0f} pitch {pitch_deg:+.0f}"
    if out_w < 540:
        footer = f"{n_pts:,} pts | drag: orbit  wheel: zoom | {yaw_deg:+.0f}/{pitch_deg:+.0f}"
    cv2.putText(
        canvas,
        footer,
        (10, out_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (205, 220, 235),
        1,
        cv2.LINE_AA,
    )
    return canvas


def export_point_cloud_ply(
    out_path: str | Path,
    depth_m: np.ndarray,
    rgb_bgr: np.ndarray | None = None,
    *,
    z_min: float = 0.30,
    z_max: float = 5.00,
    dcol: int = 0,
    stride: int = 2,
) -> int:
    """Export a standard ASCII `.ply` colored 3D point cloud (opens directly in MeshLab, CloudCompare, Blender!)."""
    dh, dw = depth_m.shape[:2]
    st = max(1, int(stride))
    d_sub = depth_m[::st, ::st]
    sh, sw = d_sub.shape
    ys, xs = np.mgrid[0:sh, 0:sw]
    u_ir = xs.astype(np.float32) * float(st) * (640.0 / float(dw)) + 0.5 * float(dcol)
    v_ir = ys.astype(np.float32) * float(st) * (480.0 / float(dh))
    valid = np.isfinite(d_sub) & (d_sub >= z_min) & (d_sub <= z_max)
    if not np.any(valid):
        Path(out_path).write_text("ply\nformat ascii 1.0\nelement vertex 0\nend_header\n", encoding="ascii")
        return 0

    z = d_sub[valid]
    x = (u_ir[valid] - CX_IR) * z / FX_IR
    y = -(v_ir[valid] - CY_IR) * z / FY_IR
    if rgb_bgr is not None and rgb_bgr.size > 0:
        rh, rw = rgb_bgr.shape[:2]
        x_rgb = x + float(T_IR_TO_RGB[0])
        y_rgb = -y + float(T_IR_TO_RGB[1])
        z_rgb = np.maximum(z + float(T_IR_TO_RGB[2]), 0.25)
        ur = np.clip(np.rint(((x_rgb * FX_RGB / z_rgb) + CX_RGB) * (rw / 640.0)).astype(np.int32), 0, rw - 1)
        vr = np.clip(np.rint(((y_rgb * FY_RGB / z_rgb) + CY_RGB) * (rh / 480.0)).astype(np.int32), 0, rh - 1)
        bgr = rgb_bgr[vr, ur]
        r_c, g_c, b_c = bgr[:, 2], bgr[:, 1], bgr[:, 0]
    else:
        r_c = g_c = b_c = np.full(z.shape, 200, dtype=np.uint8)

    n = int(z.size)
    hdr = (
        "ply\n"
        "format ascii 1.0\n"
        "comment Exported by Kononect Studio (phystools/kononect)\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    lines = [
        f"{float(x[i]):.4f} {float(y[i]):.4f} {float(z[i]):.4f} {int(r_c[i])} {int(g_c[i])} {int(b_c[i])}\n"
        for i in range(n)
    ]
    with open(out_path, "w", encoding="ascii") as fp:
        fp.write(hdr)
        fp.writelines(lines)
    return n


def _stamp_pane_header(img: np.ndarray, title: str, accent_bgr: tuple[int, int, int] = (168, 213, 88)) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (28, 25, 22), -1)
    cv2.rectangle(out, (0, 0), (4, 28), accent_bgr, -1)
    cv2.putText(out, title, (12, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (238, 244, 250), 1, cv2.LINE_AA)
    return out


def compose_studio_canvas(
    rgb_bgr: np.ndarray | None,
    depth_m: np.ndarray | None,
    *,
    layout: str = STUDIO_LAYOUTS[0],
    cmap: int = cv2.COLORMAP_TURBO,
    z_min: float = 0.40,
    z_max: float = 4.50,
    mirror: bool = False,
    show_hist: bool = True,
    yaw_deg: float = -22.0,
    pitch_deg: float = 16.0,
    zoom: float = 1.0,
    dcol: int = 0,
    cam_label: str = "kinect0",
    error_banner: str = "",
    canvas_w: int = 960,
    canvas_h: int = 680,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Compose the active Kononect Studio viewport image + pane hit-boxes (`rgb`, `depth`, `cloud`, `align`)."""
    r_in = cv2.flip(rgb_bgr, 1) if (mirror and rgb_bgr is not None) else rgb_bgr
    d_in = depth_m[:, ::-1] if (mirror and depth_m is not None) else depth_m
    rects: dict[str, tuple[int, int, int, int]] = {}

    def make_rgb(pw: int, ph: int) -> np.ndarray:
        if r_in is not None and r_in.size > 0:
            im = cv2.resize(r_in, (pw, ph), interpolation=cv2.INTER_LINEAR)
        else:
            im = np.full((ph, pw, 3), 26, dtype=np.uint8)
            cv2.putText(im, "Connect a Kinect or Open a .zip Clip", (20, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 170, 195), 1, cv2.LINE_AA)
        return _stamp_pane_header(im, f"COLOR RGB  |  {cam_label}", (255, 190, 100))

    def make_depth(pw: int, ph: int) -> np.ndarray:
        if d_in is not None and d_in.size > 0:
            im = cv2.resize(
                render_depth_colormap(d_in, cmap=cmap, z_min=z_min, z_max=z_max, annotate=False),
                (pw, ph),
                interpolation=cv2.INTER_NEAREST,
            )
            if show_hist:
                im = render_depth_histogram_overlay(im, d_in, z_min=z_min, z_max=z_max)
            v_ok = np.isfinite(d_in) & (d_in >= 0.25) & (d_in <= 6.5)
            pct = 100.0 * float(np.mean(v_ok))
            ch, cw = d_in.shape[0] // 2, d_in.shape[1] // 2
            patch = d_in[max(0, ch - 3) : ch + 4, max(0, cw - 3) : cw + 4]
            p_ok = patch[np.isfinite(patch) & (patch >= 0.25) & (patch <= 6.5)]
            cz = float(np.median(p_ok)) if p_ok.size > 0 else 0.0
            cv2.rectangle(im, (0, ph - 24), (pw, ph), (20, 22, 28), -1)
            cz_txt = f"{cz:.2f}m" if cz > 0.15 else "---"
            cv2.putText(
                im,
                f"Valid: {pct:4.1f}%  |  Center Z: {cz_txt}",
                (10, ph - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (215, 232, 225),
                1,
                cv2.LINE_AA,
            )
        else:
            im = np.full((ph, pw, 3), 26, dtype=np.uint8)
            cv2.putText(im, "No Depth stream", (20, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 170, 195), 1, cv2.LINE_AA)
        return _stamp_pane_header(im, f"METRIC DEPTH ({z_min:.1f}m - {z_max:.1f}m)", (168, 213, 88))

    def make_cloud(pw: int, ph: int) -> np.ndarray:
        im = render_point_cloud_view(
            d_in, r_in, yaw_deg=yaw_deg, pitch_deg=pitch_deg, zoom=zoom,
            out_w=pw, out_h=ph, z_min=z_min, z_max=z_max, dcol=dcol, cmap=cmap,
        )
        return _stamp_pane_header(im, "3D POINT CLOUD (Interactive Orbit)", (85, 185, 255))

    def make_align(pw: int, ph: int) -> np.ndarray:
        im = render_rgbd_alignment_overlay(
            r_in, d_in, dcol=dcol, cmap=cmap, z_min=z_min, z_max=z_max, out_w=pw, out_h=ph
        )
        return _stamp_pane_header(im, "RGB-D STEREO ALIGNMENT OVERLAY", (255, 130, 200))

    gap = 4
    if layout == STUDIO_LAYOUTS[0]:  # 2x2 Quad View
        pw = max(160, (canvas_w - gap) // 2)
        ph = max(120, (canvas_h - gap) // 2)
        p_rgb = make_rgb(pw, ph)
        p_dep = make_depth(pw, ph)
        p_cld = make_cloud(pw, ph)
        p_aln = make_align(pw, ph)
        vgap = np.full((ph, gap, 3), 18, dtype=np.uint8)
        top = np.hstack([p_rgb, vgap, p_dep])
        bot = np.hstack([p_cld, vgap, p_aln])
        hgap = np.full((gap, top.shape[1], 3), 18, dtype=np.uint8)
        out = np.vstack([top, hgap, bot])
        rects = {
            "rgb": (0, 0, pw, ph),
            "depth": (pw + gap, 0, pw, ph),
            "cloud": (0, ph + gap, pw, ph),
            "align": (pw + gap, ph + gap, pw, ph),
        }
    elif layout == STUDIO_LAYOUTS[1]:  # Split RGB | Depth
        pw = max(160, (canvas_w - gap) // 2)
        ph = max(120, canvas_h)
        vgap = np.full((ph, gap, 3), 18, dtype=np.uint8)
        out = np.hstack([make_rgb(pw, ph), vgap, make_depth(pw, ph)])
        rects = {"rgb": (0, 0, pw, ph), "depth": (pw + gap, 0, pw, ph)}
    elif layout == STUDIO_LAYOUTS[2]:
        out = make_cloud(canvas_w, canvas_h)
        rects = {"cloud": (0, 0, canvas_w, canvas_h)}
    elif layout == STUDIO_LAYOUTS[3]:
        out = make_align(canvas_w, canvas_h)
        rects = {"align": (0, 0, canvas_w, canvas_h)}
    elif layout == STUDIO_LAYOUTS[4]:
        out = make_rgb(canvas_w, canvas_h)
        rects = {"rgb": (0, 0, canvas_w, canvas_h)}
    else:
        out = make_depth(canvas_w, canvas_h)
        rects = {"depth": (0, 0, canvas_w, canvas_h)}

    if error_banner:
        cv2.rectangle(out, (12, out.shape[0] - 58), (out.shape[1] - 12, out.shape[0] - 12), (28, 28, 165), -1)
        cv2.rectangle(out, (12, out.shape[0] - 58), (out.shape[1] - 12, out.shape[0] - 12), (100, 120, 255), 1)
        cv2.putText(
            out,
            f"KINECT ERROR: {error_banner[:105]}",
            (22, out.shape[0] - 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out, rects


# ============================================================================
# Windows 11 Fluent UI Desktop Application (`PySide6` + `PySide6-Fluent-Widgets`)
# ============================================================================

def is_fluent_ui_available() -> bool:
    """Return True if PySide6 + PySide6-Fluent-Widgets are installed."""
    try:
        import PySide6  # noqa: F401
        import qfluentwidgets  # noqa: F401
        return True
    except Exception:
        return False


def launch_fluent_studio(
    initial_zip: Path | None = None,
    auto_connect: bool = False,
    *,
    _test_rgb: np.ndarray | None = None,
    _test_depth: np.ndarray | None = None,
    _grab_screenshot: Path | None = None,
    _grab_all_tabs_dir: Path | None = None,
) -> int:
    """Launch the native Windows 11 Fluent UI **Kononect Studio** (`MSFluentWindow` + dark Fluent design)."""
    os.environ.setdefault("QFLUENTWIDGETS_DISABLE_TIPS", "1")

    from PySide6.QtCore import QProcess, QRect, Qt, QTimer, Signal
    from PySide6.QtGui import QColor, QFont, QIcon, QImage, QKeySequence, QMouseEvent, QPainter, QPixmap, QShortcut, QWheelEvent
    from PySide6.QtWidgets import (
        QApplication,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QListWidget,
        QListWidgetItem,
        QPlainTextEdit,
        QSizePolicy,
        QSplitter,
        QVBoxLayout,
        QWidget,
    )
    from qfluentwidgets import (
        BodyLabel,
        CaptionLabel,
        CardWidget,
        CheckBox,
        ComboBox,
        DoubleSpinBox,
        FluentIcon as FIF,
        InfoBar,
        InfoBarPosition,
        LineEdit,
        MSFluentWindow,
        MessageBox,
        NavigationItemPosition,
        PrimaryPushButton,
        ProgressBar,
        PushButton,
        ScrollArea,
        SimpleCardWidget,
        Slider,
        StrongBodyLabel,
        SubtitleLabel,
        SwitchButton,
        Theme,
        TitleLabel,
        ToolButton,
        setTheme,
        setThemeColor,
    )

    class _FluentViewportWidget(QWidget):
        """Hardware-accelerated zero-copy QImage viewport with 3D Point Cloud orbit/zoom & cursor 3D probe."""

        hovered = Signal(int, int)
        orbited = Signal(float, float)
        zoomed = Signal(float)
        reset_orbit = Signal()

        def __init__(self, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self.setMouseTracking(True)
            self.setMinimumSize(640, 460)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self._bgr: np.ndarray | None = None
            self._qimg: QImage | None = None
            self._pane_rects: dict[str, tuple[int, int, int, int]] = {}
            self._drag_last: tuple[int, int] | None = None

        def set_frame(self, bgr: np.ndarray, rects: dict[str, tuple[int, int, int, int]]) -> None:
            self._bgr = np.ascontiguousarray(bgr)
            h, w = self._bgr.shape[:2]
            self._qimg = QImage(self._bgr.data, w, h, w * 3, QImage.Format.Format_BGR888)
            self._pane_rects = rects
            self.update()

        def _in_cloud(self, x: int, y: int) -> bool:
            r = self._pane_rects.get("cloud")
            return r is not None and (r[0] <= x < r[0] + r[2]) and (r[1] <= y < r[1] + r[3])

        def paintEvent(self, _event: Any) -> None:
            p = QPainter(self)
            p.fillRect(self.rect(), QColor(18, 20, 26))
            if self._qimg is not None:
                p.drawImage(QRect(0, 0, self.width(), self.height()), self._qimg)
            p.end()

        def mouseMoveEvent(self, evt: QMouseEvent) -> None:
            pt = evt.position()
            x, y = int(pt.x()), int(pt.y())
            self.hovered.emit(x, y)
            if self._drag_last is not None:
                dx = x - self._drag_last[0]
                dy = y - self._drag_last[1]
                self._drag_last = (x, y)
                self.orbited.emit(dx * 0.45, dy * 0.35)

        def mousePressEvent(self, evt: QMouseEvent) -> None:
            pt = evt.position()
            x, y = int(pt.x()), int(pt.y())
            if evt.button() == Qt.MouseButton.LeftButton and self._in_cloud(x, y):
                self._drag_last = (x, y)

        def mouseReleaseEvent(self, _evt: QMouseEvent) -> None:
            self._drag_last = None

        def mouseDoubleClickEvent(self, evt: QMouseEvent) -> None:
            pt = evt.position()
            if self._in_cloud(int(pt.x()), int(pt.y())):
                self.reset_orbit.emit()

        def wheelEvent(self, evt: QWheelEvent) -> None:
            pt = evt.position()
            if self._in_cloud(int(pt.x()), int(pt.y())):
                delta = evt.angleDelta().y()
                self.zoomed.emit(1.12 if delta > 0 else (1.0 / 1.12))

    def _make_studio_icon() -> QIcon:
        pm = QPixmap(64, 64)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(24, 30, 38))
        p.setPen(QColor(88, 213, 168))
        p.drawRoundedRect(3, 3, 58, 58, 12, 12)
        p.setPen(QColor(88, 213, 168))
        p.setFont(QFont("Segoe UI", 30, QFont.Weight.Bold))
        p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "K")
        p.end()
        return QIcon(pm)

    class KononectStudioWindow(MSFluentWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("Kononect Studio — phystools | Kononect SDK Previewer")
            self.setWindowIcon(_make_studio_icon())
            self.resize(1380, 860)
            self.setMinimumSize(1080, 700)
            # Disable transparent DWM Mica so Theme.DARK stays crisp and high-contrast even on Light-mode Windows 11
            try:
                self.setMicaEffectEnabled(False)
            except Exception:
                pass
            try:
                self.setCustomBackgroundColor(QColor(24, 27, 34), QColor(24, 27, 34))
            except Exception:
                pass
            self.setStyleSheet(
                "MSFluentWindow { background-color: #181b22; }"
                "QSplitter::handle { background: rgba(255,255,255,0.06); width: 3px; }"
            )

            self._rig: _LightweightCaptureRig | None = None
            self._nodes: list[CameraNode] = []
            self._recorder: KononectDatasetRecorder | None = None
            self._rec_zip_target: Path | None = None
            self._rec_t0: float = 0.0
            self._rec_next_t: float = 0.0
            self._player: KononectBundlePlayer | None = None
            self._play_idx: int = 0
            self._play_paused: bool = False
            self._play_last_t: float = 0.0
            self._play_speed: float = 1.0
            self._scrubbing_prog: bool = False

            self._last_rgb: np.ndarray | None = _test_rgb
            self._last_depth: np.ndarray | None = _test_depth
            self._last_dcol: int = 0
            self._pane_rects: dict[str, tuple[int, int, int, int]] = {}
            self._shown_error_code: str = ""
            self._yaw_deg: float = -22.0
            self._pitch_deg: float = 16.0
            self._zoom: float = 1.0
            self._hover_xy: tuple[int, int] = (-1, -1)
            self._cam_specs: list[tuple[str, str]] = []
            self._save_dir = Path.home() / "Documents" / "KononectRecordings"
            self._save_dir.mkdir(parents=True, exist_ok=True)
            self._install_proc: QProcess | None = None
            local_root = Path(__file__).resolve().parent.parent
            self._default_install_dir = (
                local_root if (not getattr(sys, "frozen", False) and (local_root / "install.ps1").exists())
                else (Path.home() / "Kononect")
            )

            # Build 3 Fluent Navigation Pages
            self._page_studio = self._build_live_studio_page()
            self._page_clips = self._build_clips_page()
            self._page_diag = self._build_diagnostics_page()

            self.addSubInterface(self._page_studio, FIF.CAMERA, "Live Studio")
            self.addSubInterface(self._page_clips, FIF.MOVIE, "Clips")
            self.addSubInterface(self._page_diag, FIF.DOWNLOAD, "Install", position=NavigationItemPosition.BOTTOM)

            # Keyboard shortcuts for timeline scrubbing
            QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._toggle_play)
            QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self._step_play(-1))
            QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self._step_play(1))

            self._rescan_cameras()
            self._refresh_clips_list()

            if initial_zip is not None and initial_zip.exists():
                self._open_clip_path(initial_zip)
            elif auto_connect and self._cam_specs:
                self._connect_live()

            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(30)
            self._tick()

        # ---------- Page 1: Live Studio ----------
        def _build_live_studio_page(self) -> QWidget:
            page = QWidget(self)
            page.setObjectName("LiveStudioPage")
            root_l = QVBoxLayout(page)
            root_l.setContentsMargins(14, 10, 14, 10)
            root_l.setSpacing(10)

            # Top Fluent Command Bar Card
            top_card = SimpleCardWidget(page)
            top_l = QHBoxLayout(top_card)
            top_l.setContentsMargins(12, 8, 12, 8)
            top_l.setSpacing(8)

            self._cam_combo = ComboBox(top_card)
            self._cam_combo.setMinimumWidth(220)
            self._cam_combo.setMaximumWidth(320)
            top_l.addWidget(self._cam_combo)

            btn_rescan = ToolButton(FIF.SYNC, top_card)
            btn_rescan.setToolTip("Rescan USB Kinects, PS3 Eyes & Webcams")
            btn_rescan.clicked.connect(self._rescan_cameras)
            top_l.addWidget(btn_rescan)

            self._btn_connect = PrimaryPushButton(FIF.PLAY, "Connect Live", top_card)
            self._btn_connect.clicked.connect(self._toggle_connect)
            top_l.addWidget(self._btn_connect)

            self._btn_record = PushButton(FIF.VIDEO, "Record Raw (.zip)", top_card)
            self._btn_record.clicked.connect(self._toggle_record)
            top_l.addWidget(self._btn_record)

            btn_open = PushButton(FIF.FOLDER, "Open Clip", top_card)
            btn_open.clicked.connect(self._on_open_clip)
            top_l.addWidget(btn_open)

            btn_snap = PushButton(FIF.PHOTO, "Snapshot + .PLY", top_card)
            btn_snap.clicked.connect(self._on_snapshot)
            top_l.addWidget(btn_snap)

            btn_install = PushButton(FIF.DOWNLOAD, "One-Click Install", top_card)
            btn_install.setToolTip("Install Kononect SDK, FP16 GPU Tracking Models & Amethyst VR Plugin")
            btn_install.clicked.connect(lambda: self.switchTo(self._page_diag))
            top_l.addWidget(btn_install)

            top_l.addStretch(1)
            self._status_lbl = StrongBodyLabel("DISCONNECTED", top_card)
            self._status_lbl.setStyleSheet(
                "color: #b0bcc9; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); "
                "border-radius: 11px; padding: 3px 12px;"
            )
            top_l.addWidget(self._status_lbl)
            root_l.addWidget(top_card)

            # Main Splitter: Left Fluent Inspector Cards | Right Hardware-Accelerated Viewport
            splitter = QSplitter(Qt.Orientation.Horizontal, page)
            splitter.setChildrenCollapsible(False)

            scroll = ScrollArea(splitter)
            scroll.setWidgetResizable(True)
            scroll.setFixedWidth(332)
            scroll.enableTransparentBackground()
            insp = QWidget()
            insp.setStyleSheet("background: transparent;")
            insp_l = QVBoxLayout(insp)
            insp_l.setContentsMargins(0, 0, 8, 0)
            insp_l.setSpacing(10)

            # Card A: Sensor & Hardware Controls
            c_hw = CardWidget(insp)
            hw_l = QVBoxLayout(c_hw)
            hw_l.setContentsMargins(12, 10, 12, 10)
            hw_l.setSpacing(8)
            hw_l.addWidget(StrongBodyLabel("Sensor & Hardware", c_hw))

            self._cam_hint = CaptionLabel("Scanning USB cameras...", c_hw)
            self._cam_hint.setWordWrap(True)
            hw_l.addWidget(self._cam_hint)

            hw_l.addWidget(CaptionLabel("Kinect Hardware Profile", c_hw))
            self._prof_combo = ComboBox(c_hw)
            self._prof_combo.addItems(["auto", "stock", "safe", "ultra", "max", "extreme", "worldrecord", "roi120"])
            hw_l.addWidget(self._prof_combo)

            hw_l.addWidget(CaptionLabel("Optical Range Mode (Modded Hot-Switch)", c_hw))
            self._range_combo = ComboBox(c_hw)
            self._range_combo.addItems(["normal", "near", "ultra_near"])
            self._range_combo.currentTextChanged.connect(self._apply_live_range)
            hw_l.addWidget(self._range_combo)

            r_las = QHBoxLayout()
            r_las.addWidget(BodyLabel("IR Laser (830 nm)", c_hw))
            r_las.addStretch(1)
            self._laser_sw = SwitchButton(c_hw)
            self._laser_sw.setOnText("")
            self._laser_sw.setOffText("")
            self._laser_sw.setChecked(True)
            self._laser_sw.checkedChanged.connect(self._apply_live_laser)
            r_las.addWidget(self._laser_sw)
            hw_l.addLayout(r_las)

            hw_l.addWidget(CaptionLabel("Recording Privacy / Raw Mode", c_hw))
            self._priv_combo = ComboBox(c_hw)
            self._priv_combo.addItems([
                "Full Raw (RGB + 16-bit Depth)",
                "Blur Faces (Community Upload)",
                "Depth Only (Zero RGB)",
            ])
            hw_l.addWidget(self._priv_combo)
            insp_l.addWidget(c_hw)

            # Card B: Viewport & Depth Display
            c_vp = CardWidget(insp)
            vp_l = QVBoxLayout(c_vp)
            vp_l.setContentsMargins(12, 10, 12, 10)
            vp_l.setSpacing(8)
            vp_l.addWidget(StrongBodyLabel("Viewport & Depth", c_vp))

            self._layout_combo = ComboBox(c_vp)
            self._layout_combo.addItems(list(STUDIO_LAYOUTS))
            vp_l.addWidget(self._layout_combo)

            self._cmap_combo = ComboBox(c_vp)
            self._cmap_combo.addItems(list(STUDIO_CMAPS.keys()))
            vp_l.addWidget(self._cmap_combo)

            r_z = QHBoxLayout()
            self._zmin_spin = DoubleSpinBox(c_vp)
            self._zmin_spin.setRange(0.25, 3.0)
            self._zmin_spin.setSingleStep(0.1)
            self._zmin_spin.setValue(0.40)
            self._zmin_spin.setSuffix(" m")
            self._zmax_spin = DoubleSpinBox(c_vp)
            self._zmax_spin.setRange(1.0, 6.5)
            self._zmax_spin.setSingleStep(0.2)
            self._zmax_spin.setValue(4.50)
            self._zmax_spin.setSuffix(" m")
            r_z.addWidget(self._zmin_spin)
            r_z.addWidget(self._zmax_spin)
            vp_l.addLayout(r_z)

            r_mir = QHBoxLayout()
            r_mir.addWidget(BodyLabel("Mirror Horizontal", c_vp))
            r_mir.addStretch(1)
            self._mirror_sw = SwitchButton(c_vp)
            self._mirror_sw.setOnText("")
            self._mirror_sw.setOffText("")
            r_mir.addWidget(self._mirror_sw)
            vp_l.addLayout(r_mir)

            r_hst = QHBoxLayout()
            r_hst.addWidget(BodyLabel("Depth Histogram", c_vp))
            r_hst.addStretch(1)
            self._hist_sw = SwitchButton(c_vp)
            self._hist_sw.setOnText("")
            self._hist_sw.setOffText("")
            self._hist_sw.setChecked(True)
            r_hst.addWidget(self._hist_sw)
            vp_l.addLayout(r_hst)
            insp_l.addWidget(c_vp)

            # Card C: Live Telemetry & 3D Cursor Probe
            c_tel = CardWidget(insp)
            tel_l = QVBoxLayout(c_tel)
            tel_l.setContentsMargins(12, 10, 12, 10)
            tel_l.setSpacing(6)
            tel_l.addWidget(StrongBodyLabel("Telemetry & 3D Cursor Probe", c_tel))
            self._telem_lbl = QLabel("Model: ---\nTransport: ---\nFPS: ---\nValid Depth: ---\nCursor: hover RGB or Depth", c_tel)
            self._telem_lbl.setFont(QFont("Consolas", 9))
            self._telem_lbl.setStyleSheet(
                "color: #8be9c8; background: rgba(12, 15, 22, 0.85); "
                "border: 1px solid rgba(88, 213, 168, 0.22); border-radius: 6px; padding: 8px;"
            )
            self._telem_lbl.setWordWrap(True)
            tel_l.addWidget(self._telem_lbl)
            insp_l.addWidget(c_tel)
            insp_l.addStretch(1)

            scroll.setWidget(insp)
            splitter.addWidget(scroll)

            vp_card = SimpleCardWidget(splitter)
            vp_card_l = QVBoxLayout(vp_card)
            vp_card_l.setContentsMargins(6, 6, 6, 6)
            self._viewport = _FluentViewportWidget(vp_card)
            self._viewport.hovered.connect(self._on_hover)
            self._viewport.orbited.connect(self._on_orbit)
            self._viewport.zoomed.connect(self._on_zoom)
            self._viewport.reset_orbit.connect(self._on_reset_orbit)
            vp_card_l.addWidget(self._viewport)
            splitter.addWidget(vp_card)
            splitter.setStretchFactor(1, 1)
            root_l.addWidget(splitter, 1)

            # Bottom Timeline & Playback Scrubber Card
            tl_card = SimpleCardWidget(page)
            tl_l = QHBoxLayout(tl_card)
            tl_l.setContentsMargins(12, 6, 12, 6)
            tl_l.setSpacing(8)

            self._btn_play = ToolButton(FIF.PLAY, tl_card)
            self._btn_play.setToolTip("Play / Pause (Space)")
            self._btn_play.clicked.connect(self._toggle_play)
            tl_l.addWidget(self._btn_play)

            btn_prev = ToolButton(FIF.LEFT_ARROW, tl_card)
            btn_prev.setToolTip("Step Back 1 Frame (Left Arrow)")
            btn_prev.clicked.connect(lambda: self._step_play(-1))
            tl_l.addWidget(btn_prev)

            btn_next = ToolButton(FIF.RIGHT_ARROW, tl_card)
            btn_next.setToolTip("Step Forward 1 Frame (Right Arrow)")
            btn_next.clicked.connect(lambda: self._step_play(1))
            tl_l.addWidget(btn_next)

            self._speed_combo = ComboBox(tl_card)
            self._speed_combo.addItems(["0.25x", "0.5x", "1.0x", "2.0x"])
            self._speed_combo.setCurrentIndex(2)
            self._speed_combo.setFixedWidth(84)
            self._speed_combo.currentTextChanged.connect(lambda s: setattr(self, "_play_speed", float(s.rstrip("x"))))
            tl_l.addWidget(self._speed_combo)

            self._scrub = Slider(Qt.Orientation.Horizontal, tl_card)
            self._scrub.setRange(0, 0)
            self._scrub.valueChanged.connect(self._on_scrub)
            tl_l.addWidget(self._scrub, 1)

            self._tl_lbl = CaptionLabel("Live Mode — connect camera or open a .zip clip", tl_card)
            self._tl_lbl.setMinimumWidth(250)
            self._tl_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            tl_l.addWidget(self._tl_lbl)
            root_l.addWidget(tl_card)
            return page

        # ---------- Page 2: Saved Clips Library ----------
        def _build_clips_page(self) -> QWidget:
            page = QWidget(self)
            page.setObjectName("ClipsPage")
            lay = QVBoxLayout(page)
            lay.setContentsMargins(20, 16, 20, 20)
            lay.setSpacing(12)

            hdr = QHBoxLayout()
            hdr.addWidget(TitleLabel("Recorded Clips & Community Upload", page))
            hdr.addStretch(1)
            btn_ref = PushButton(FIF.SYNC, "Refresh", page)
            btn_ref.clicked.connect(self._refresh_clips_list)
            hdr.addWidget(btn_ref)
            btn_dir = PushButton(FIF.FOLDER, "Open Recordings Folder", page)
            btn_dir.clicked.connect(self._open_save_folder)
            hdr.addWidget(btn_dir)
            lay.addLayout(hdr)

            lbl_cl = BodyLabel(
                f"Stored in {self._save_dir} — double-click any .zip clip to inspect RGB, lossless 16-bit depth, and 3D point cloud in Live Studio!",
                page,
            )
            lbl_cl.setWordWrap(True)
            lay.addWidget(lbl_cl)

            self._clips_list = QListWidget(page)
            self._clips_list.setMinimumHeight(180)
            self._clips_list.setStyleSheet(
                "QListWidget { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); border-radius: 8px; padding: 6px; color: #e6edf3; font-size: 13px; }"
                "QListWidget::item { padding: 8px; border-radius: 4px; }"
                "QListWidget::item:selected { background: rgba(88, 213, 168, 0.25); }"
            )
            self._clips_list.itemDoubleClicked.connect(self._play_selected_clip)
            lay.addWidget(self._clips_list, 1)

            act = QHBoxLayout()
            b_play = PrimaryPushButton(FIF.PLAY, "Load Selected in Studio", page)
            b_play.clicked.connect(self._play_selected_clip)
            act.addWidget(b_play)
            b_ver = PushButton(FIF.ACCEPT, "Verify SHA-256", page)
            b_ver.clicked.connect(self._verify_selected_clip)
            act.addWidget(b_ver)
            act.addStretch(1)
            act.addWidget(CaptionLabel("Share training clips with @resonite on Discord via:", page))
            for name, url in (("catbox.moe", "https://catbox.moe/"), ("Google Drive", "https://drive.google.com/"), ("MediaFire", "https://www.mediafire.com/")):
                bt = PushButton(name, page)
                bt.clicked.connect(lambda _c=False, u=url: webbrowser.open(u))
                act.addWidget(bt)
            lay.addLayout(act)
            return page

        # ---------- Page 3: One-Click Installer, Hardware Diagnostics & Driver Setup ----------
        def _build_diagnostics_page(self) -> QWidget:
            outer = QWidget(self)
            outer.setObjectName("DiagnosticsPage")
            outer_l = QVBoxLayout(outer)
            outer_l.setContentsMargins(16, 12, 16, 12)
            outer_l.setSpacing(10)

            hdr = QHBoxLayout()
            hdr.addWidget(TitleLabel("One-Click Install & Kinect Diagnostics", outer))
            hdr.addStretch(1)
            b_scan = PushButton(FIF.SYNC, "Run USB Health Scan", outer)
            b_scan.clicked.connect(self._rescan_cameras)
            hdr.addWidget(b_scan)
            b_zadig = PushButton(FIF.GLOBE, "Download Zadig (WinUSB)", outer)
            b_zadig.clicked.connect(lambda: webbrowser.open("https://zadig.akeo.ie/"))
            hdr.addWidget(b_zadig)
            outer_l.addLayout(hdr)

            scroll = ScrollArea(outer)
            scroll.setWidgetResizable(True)
            scroll.enableTransparentBackground()
            page = QWidget()
            page.setStyleSheet("background: transparent;")
            lay = QVBoxLayout(page)
            lay.setContentsMargins(0, 0, 8, 0)
            lay.setSpacing(10)

            # Card 1: One-Click Kononect SDK, GPU Models & Amethyst VR Installer
            c_inst = CardWidget(page)
            il = QVBoxLayout(c_inst)
            il.setContentsMargins(14, 12, 14, 12)
            il.setSpacing(8)
            il.addWidget(SubtitleLabel("One-Click Kononect SDK & Amethyst VR Installer", c_inst))
            il.addWidget(
                CaptionLabel(
                    "Installs or updates Kononect (.venv + auto-detected GPU backend), downloads verified FP16 ONNX models, "
                    "and installs the Amethyst VR plugin (phystools/kononectplugin) in one click.",
                    c_inst,
                )
            )

            r_dir = QHBoxLayout()
            r_dir.addWidget(BodyLabel("Install Folder:", c_inst))
            self._inst_dir_edit = LineEdit(c_inst)
            self._inst_dir_edit.setText(str(self._default_install_dir))
            r_dir.addWidget(self._inst_dir_edit, 1)
            b_br = PushButton(FIF.FOLDER, "Browse", c_inst)
            b_br.clicked.connect(self._browse_install_dir)
            r_dir.addWidget(b_br)
            il.addLayout(r_dir)

            r_opts = QHBoxLayout()
            self._inst_models_cb = CheckBox("Download FP16 ONNX Models", c_inst)
            self._inst_models_cb.setChecked(True)
            r_opts.addWidget(self._inst_models_cb)
            self._inst_preset_combo = ComboBox(c_inst)
            self._inst_preset_combo.addItems(["balanced", "mocap", "all"])
            self._inst_preset_combo.setFixedWidth(110)
            r_opts.addWidget(self._inst_preset_combo)
            r_opts.addSpacing(12)
            self._inst_plugin_cb = CheckBox("Install Amethyst VR Plugin", c_inst)
            self._inst_plugin_cb.setChecked(True)
            r_opts.addWidget(self._inst_plugin_cb)
            r_opts.addSpacing(12)
            self._inst_flash_cb = CheckBox("Flash High-Hz Bank B Firmware (1414/1473)", c_inst)
            self._inst_flash_cb.setChecked(False)
            r_opts.addWidget(self._inst_flash_cb)
            r_opts.addStretch(1)
            il.addLayout(r_opts)

            r_go = QHBoxLayout()
            self._btn_oneclick_install = PrimaryPushButton(FIF.DOWNLOAD, "Start One-Click Install", c_inst)
            self._btn_oneclick_install.clicked.connect(self._start_one_click_install)
            r_go.addWidget(self._btn_oneclick_install)
            self._inst_prog = ProgressBar(c_inst)
            self._inst_prog.setRange(0, 100)
            self._inst_prog.setValue(0)
            r_go.addWidget(self._inst_prog, 1)
            il.addLayout(r_go)

            self._inst_log = QPlainTextEdit(c_inst)
            self._inst_log.setReadOnly(True)
            self._inst_log.setFixedHeight(110)
            self._inst_log.setFont(QFont("Consolas", 9))
            self._inst_log.setStyleSheet(
                "QPlainTextEdit { color: #c8f3e3; background: rgba(12,15,22,0.88); "
                "border: 1px solid rgba(255,255,255,0.09); border-radius: 6px; padding: 6px; }"
            )
            self._inst_log.setPlaceholderText("Click 'Start One-Click Install' to install Kononect SDK, FP16 models & Amethyst VR plugin...")
            il.addWidget(self._inst_log)
            lay.addWidget(c_inst)

            # Card 2: Live USB Hardware Report
            c_scan = CardWidget(page)
            sl = QVBoxLayout(c_scan)
            sl.setContentsMargins(14, 12, 14, 12)
            sl.addWidget(SubtitleLabel("Live USB Hardware Report", c_scan))
            self._diag_report = QLabel("Scanning...", c_scan)
            self._diag_report.setFont(QFont("Consolas", 9))
            self._diag_report.setStyleSheet("color: #d2e4f8; background: rgba(12,15,22,0.8); border-radius: 6px; padding: 10px;")
            self._diag_report.setWordWrap(True)
            sl.addWidget(self._diag_report)
            lay.addWidget(c_scan)

            # Card 3: Common Fixes
            c_help = CardWidget(page)
            hl = QVBoxLayout(c_help)
            hl.setContentsMargins(14, 12, 14, 12)
            hl.setSpacing(6)
            hl.addWidget(SubtitleLabel("Common Xbox 360 Kinect Fixes (Stock 1414/1473 & Modded)", c_help))
            for title, body in (
                ("1. KINECT_NO_12V_POWER (Motor 045E:02B0 seen, Camera 045E:02AE missing)",
                 "USB 5V alone cannot power the RGB/IR cameras. Plug the Kinect's external 12V AC wall power brick into an outlet (green LED ON), reseat the breakaway plug, wait 3s, and click Run USB Health Scan."),
                ("2. KINECT_DRIVER_NOT_WINUSB (LIBUSB_ERROR_NOT_SUPPORTED / -12)",
                 "Open Zadig -> Options -> List All Devices -> select 'Xbox NUI Camera' (VID 045E, PID 02AE, NOT Motor!) -> select 'WinUSB' (recommended over libusbK for Windows 11 stability) -> Replace Driver."),
                ("3. KINECT_BUSY (-6) / KINECT_USB_STALL (-9) / KINECT_ISO_BANDWIDTH",
                 "Close Amethyst / Kinect Studio / other recorder windows. If stalled or 0 frames on Stock ISO, unplug BOTH 12V wall power and USB for 5 seconds, then plug directly into a dedicated PC USB port (off crowded hubs)."),
            ):
                hl.addWidget(StrongBodyLabel(title, c_help))
                bl = BodyLabel(body, c_help)
                bl.setWordWrap(True)
                hl.addWidget(bl)
            lay.addWidget(c_help)
            lay.addStretch(1)

            scroll.setWidget(page)
            outer_l.addWidget(scroll, 1)
            return outer

        def _browse_install_dir(self) -> None:
            picked = QFileDialog.getExistingDirectory(self, "Choose Kononect Install Folder", self._inst_dir_edit.text())
            if picked:
                self._inst_dir_edit.setText(picked)

        def _start_one_click_install(self) -> None:
            if self._install_proc is not None and self._install_proc.state() != QProcess.ProcessState.NotRunning:
                InfoBar.info("Install Running", "Kononect One-Click Install is already in progress.", duration=3000, position=InfoBarPosition.TOP, parent=self)
                return
            if platform.system() != "Windows":
                InfoBar.warning("Windows Installer", "Use `pip install -e .` on Linux/macOS; One-Click Install runs PowerShell install.ps1 on Windows.", duration=5000, position=InfoBarPosition.TOP, parent=self)
                return

            target_dir = Path(self._inst_dir_edit.text().strip() or str(self._default_install_dir))
            preset = self._inst_preset_combo.currentText() or "balanced"
            flags = [f"-Preset '{preset}'", "-NonInteractive"]
            if not self._inst_models_cb.isChecked():
                flags.append("-SkipModels")
            if not self._inst_plugin_cb.isChecked():
                flags.append("-SkipPlugin")
            else:
                flags.append("-InstallPlugin")
            if self._inst_flash_cb.isChecked():
                flags.append("-FlashFirmware")
            else:
                flags.append("-SkipFirmware")

            ps_dir = str(target_dir).replace("'", "''")
            flag_str = " ".join(flags)
            bootstrap_ps = (
                "$ErrorActionPreference = 'Stop'; "
                f"$Dir = '{ps_dir}'; "
                "if (-not (Test-Path (Join-Path $Dir 'install.ps1'))) { "
                "  Write-Host '[0/5] Downloading latest Kononect SDK into ' $Dir; "
                "  New-Item -ItemType Directory -Path $Dir -Force | Out-Null; "
                "  if (Get-Command git -ErrorAction SilentlyContinue) { "
                "    git clone --depth 1 https://github.com/phystools/kononect.git $Dir "
                "  } else { "
                "    $zip = Join-Path $env:TEMP 'kononect_main.zip'; "
                "    Invoke-WebRequest -Uri 'https://github.com/phystools/kononect/archive/refs/heads/main.zip' -OutFile $zip -UseBasicParsing; "
                "    $tmp = Join-Path $env:TEMP 'kononect_extract'; "
                "    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }; "
                "    Expand-Archive -Path $zip -DestinationPath $tmp -Force; "
                "    Copy-Item -Path (Join-Path $tmp 'kononect-main\\*') -Destination $Dir -Recurse -Force; "
                "  } "
                "}; "
                f"& (Join-Path $Dir 'install.ps1') {flag_str}"
            )

            self._inst_log.clear()
            self._inst_log.appendPlainText(f"[*] Starting One-Click Install -> {target_dir} ({flag_str})")
            self._btn_oneclick_install.setEnabled(False)
            self._btn_oneclick_install.setText("Installing...")
            self._inst_prog.setRange(0, 0)  # indeterminate pulsing Fluent bar

            proc = QProcess(self)
            proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            proc.readyReadStandardOutput.connect(
                lambda: self._inst_log.appendPlainText(bytes(proc.readAllStandardOutput()).decode("utf-8", errors="replace").rstrip())
            )
            proc.finished.connect(self._on_install_finished)
            self._install_proc = proc
            proc.start("powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", bootstrap_ps])

        def _on_install_finished(self, exit_code: int, _exit_status: Any) -> None:
            self._btn_oneclick_install.setEnabled(True)
            self._btn_oneclick_install.setText("Start One-Click Install")
            self._inst_prog.setRange(0, 100)
            if exit_code == 0:
                self._inst_prog.setValue(100)
                self._inst_log.appendPlainText("[+] One-Click Install completed successfully!")
                InfoBar.success("Install Complete!", "Kononect SDK, FP16 models & Amethyst plugin are ready!", duration=6000, position=InfoBarPosition.TOP, parent=self)
            else:
                self._inst_prog.setValue(0)
                self._inst_log.appendPlainText(f"[!] Installer exited with code {exit_code}. Check messages above.")
                InfoBar.error("Install Failed", f"Installer exited with code {exit_code}. Check the log box for details.", duration=7000, position=InfoBarPosition.TOP, parent=self)

        # ---------- Actions & State ----------
        def _rescan_cameras(self) -> None:
            found = discover_all_cameras(probe_webcams=True)
            self._cam_specs.clear()
            self._cam_combo.clear()
            diag_lines: list[str] = []
            hint_txt = ""

            for idx, k in enumerate(found.get("kinects", [])):
                st = str(k.get("status", "ready"))
                tag = "READY" if st == "ready" else st.upper()
                lbl = f"Xbox 360 Kinect #{idx} (bus {k.get('bus')}:{k.get('address')}) [{tag}]"
                self._cam_specs.append((lbl, f"kinect:{idx}:rgbd:__PROF__"))
                self._cam_combo.addItem(lbl)
                diag_lines.append(f"[Kinect #{idx}] PID=0x{int(k.get('pid', 0x02AE)):04X} bus={k.get('bus')} addr={k.get('address')} serial={k.get('serial') or 'n/a'} -> {tag}")
                if st == "needs_winusb":
                    hint_txt = "Kinect found, but needs WinUSB driver — open the Setup tab!"
                elif st == "busy":
                    hint_txt = "Kinect is busy — close Amethyst / Kinect Studio / other apps."
                elif not hint_txt:
                    hint_txt = "Kinect ready (Stock ISO & Modded BULK supported — no webcam needed!)"

            for idx, p in enumerate(found.get("ps3_eyes", [])):
                lbl = f"PS3 Eye #{idx} (640x480@50, bus {p.get('bus')})"
                self._cam_specs.append((lbl, f"ps3eye:{idx}:640x480@50"))
                self._cam_combo.addItem(lbl)
                diag_lines.append(f"[PS3 Eye #{idx}] bus={p.get('bus')} addr={p.get('address')} -> READY")

            for w in found.get("webcams", []):
                lbl = f"USB Webcam #{w['device_index']} ({w['width']}x{w['height']}@{w['fps']:.0f})"
                self._cam_specs.append((lbl, w["spec"]))
                self._cam_combo.addItem(lbl)
                diag_lines.append(f"[Webcam #{w['device_index']}] {w['width']}x{w['height']}@{w['fps']:.0f}fps ({w['backend']}) -> READY")

            if not self._cam_specs:
                self._cam_combo.addItem("(No cameras detected)")
                if found.get("kinect_aux_no_power"):
                    hint_txt = "Kinect Motor (045E:02B0) seen, Camera missing -> plug in 12V wall power!"
                    diag_lines.append("[WARNING] KINECT_NO_12V_POWER: Xbox NUI Motor (045E:02B0) detected on 5V USB, but Xbox NUI Camera (045E:02AE) is NOT present! Plug in the external 12V wall power brick.")
                else:
                    hint_txt = "No cameras found — plug in Kinect (12V + WinUSB) or open a .zip clip."
                    diag_lines.append("[INFO] 0 Kinects, 0 PS3 Eyes, 0 Webcams detected. Check 12V wall power + WinUSB driver in Zadig.")

            self._cam_hint.setText(hint_txt)
            self._diag_report.setText("\n".join(diag_lines))

        def _toggle_connect(self) -> None:
            if self._rig is not None:
                self._disconnect_live()
            else:
                self._connect_live()

        def _connect_live(self) -> None:
            self._close_player()
            cur_lbl = self._cam_combo.currentText()
            spec = next((sp for lb, sp in self._cam_specs if lb == cur_lbl), "")
            if not spec:
                InfoBar.warning(
                    title="No Camera Selected",
                    content="Plug in your Xbox 360 Kinect (12V power + WinUSB) and click Rescan, or click Open Clip to inspect a .zip.",
                    orient=Qt.Orientation.Horizontal,
                    isClosable=True,
                    position=InfoBarPosition.TOP,
                    duration=5000,
                    parent=self,
                )
                return
            spec = spec.replace("__PROF__", self._prof_combo.currentText() or "auto")
            try:
                node = _parse_recorder_cam_spec(spec, 0)
                if isinstance(node, KinectNode):
                    # Sync Studio's selected Optical Range Mode (default: normal = full-room 0.65-5.0 m)
                    rm_sel = self._range_combo.currentText() or "normal"
                    node.camera._cap.range_mode = rm_sel  # type: ignore[assignment]
                rig = _LightweightCaptureRig([node])
                rig.__enter__()
                self._nodes = [node]
                self._rig = rig
                self._shown_error_code = ""
                self._laser_sw.blockSignals(True)
                self._laser_sw.setChecked(True)
                self._laser_sw.blockSignals(False)
                self._btn_connect.setText("Disconnect")
                self._btn_connect.setIcon(FIF.PAUSE)
                if isinstance(node, KinectNode):
                    if node.stock_mode:
                        tr = "STOCK ISO 30Hz"
                    elif getattr(node.camera._cap, "_no_numba_clamped", False):
                        tr = "MODDED BULK 87Hz"
                    else:
                        tr = "MODDED BULK"
                    self._status_lbl.setText(f"LIVE: KINECT {node.kinect_model} ({tr})")
                    self._range_combo.blockSignals(True)
                    self._range_combo.setCurrentText(node.camera._cap.range_mode)
                    self._range_combo.blockSignals(False)
                else:
                    self._status_lbl.setText(f"LIVE: {node.cam_id}")
                self._status_lbl.setStyleSheet(
                    "color: #58d5a8; background: rgba(88,213,168,0.14); border: 1px solid rgba(88,213,168,0.45); "
                    "border-radius: 11px; padding: 3px 12px;"
                )
                self._tl_lbl.setText("Live Sensor Stream Active")
            except KinectError as exc:
                self._status_lbl.setText(f"ERROR: {exc.code}")
                self._status_lbl.setStyleSheet(
                    "color: #ff7b72; background: rgba(255,123,114,0.14); border: 1px solid rgba(255,123,114,0.45); "
                    "border-radius: 11px; padding: 3px 12px;"
                )
                MessageBox(exc.title, str(exc), self).exec()
            except Exception as exc:
                MessageBox("Connection Error", str(exc), self).exec()

        def _disconnect_live(self) -> None:
            if self._recorder is not None:
                self._stop_recording()
            if self._rig is not None:
                try:
                    self._rig.__exit__(None, None, None)
                except Exception:
                    pass
                self._rig = None
                self._nodes = []
            self._btn_connect.setText("Connect Live")
            self._btn_connect.setIcon(FIF.PLAY)
            if self._player is None:
                self._status_lbl.setText("DISCONNECTED")
                self._status_lbl.setStyleSheet(
                    "color: #b0bcc9; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); "
                    "border-radius: 11px; padding: 3px 12px;"
                )

        def _apply_live_range(self, mode_s: str) -> None:
            for n in self._nodes:
                if isinstance(n, KinectNode):
                    if n.stock_mode:
                        self._range_combo.setCurrentText("normal")
                        InfoBar.info("Stock Firmware", "Optical Near Mode requires Kononect modded firmware.", duration=3500, position=InfoBarPosition.TOP, parent=self)
                        return
                    n.set_range_mode(mode_s)  # type: ignore[arg-type]

        def _apply_live_laser(self, checked: bool) -> None:
            for n in self._nodes:
                if isinstance(n, KinectNode):
                    ok = n.camera._cap.set_ir_laser(bool(checked), fast_gate=False)
                    if not ok:
                        self._laser_sw.blockSignals(True)
                        self._laser_sw.setChecked(not checked)
                        self._laser_sw.blockSignals(False)
                        InfoBar.warning("IR Laser Control", "Kinect did not accept the IR laser toggle command.", duration=3500, position=InfoBarPosition.TOP, parent=self)

        def _selected_privacy(self) -> PrivacyMode:
            idx = self._priv_combo.currentIndex()
            return ("none", "blur-face", "depth-and-pose")[idx]  # type: ignore[return-value]

        def _toggle_record(self) -> None:
            if self._recorder is not None:
                self._stop_recording()
            else:
                self._start_recording()

        def _start_recording(self) -> None:
            if self._rig is None or not self._nodes:
                InfoBar.warning("Not Connected", "Click 'Connect Live' first to record from your camera.", duration=3500, position=InfoBarPosition.TOP, parent=self)
                return
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self._rec_zip_target = self._save_dir / f"kononect_clip_{stamp}.zip"
            self._recorder = KononectDatasetRecorder(
                out_dir=self._rec_zip_target.with_suffix(""),
                nodes=self._nodes,
                privacy=self._selected_privacy(),
                target_fps=30.0,
            )
            self._rec_t0 = time.perf_counter()
            self._rec_next_t = self._rec_t0
            self._btn_record.setText("Stop Recording")

        def _stop_recording(self) -> None:
            if self._recorder is None:
                return
            rec = self._recorder
            target = self._rec_zip_target
            self._recorder = None
            self._rec_zip_target = None
            self._btn_record.setText("Record Raw (.zip)")
            if rec.frames_written <= 0 or target is None:
                rec.finalize_bundle(target)
                InfoBar.warning("Empty Recording", "0 frames captured.", duration=3500, position=InfoBarPosition.TOP, parent=self)
                return
            zp = rec.finalize_bundle(target)
            ver = verify_dataset_bundle(zp)
            self._refresh_clips_list()
            InfoBar.success(
                title="Recording Verified!",
                content=f"{zp.name} ({ver['size_mb']:.1f} MB, {ver['frames']} frames, privacy={ver['privacy_mode']})",
                duration=6000,
                position=InfoBarPosition.TOP,
                parent=self,
            )

        def _on_snapshot(self) -> None:
            if self._last_rgb is None and self._last_depth is None:
                InfoBar.info("No Frame Yet", "Connect live or open a .zip clip before saving a snapshot.", duration=3000, position=InfoBarPosition.TOP, parent=self)
                return
            stamp = time.strftime("%Y%m%d_%H%M%S")
            saved: list[str] = []
            if self._last_rgb is not None:
                p = self._save_dir / f"studio_{stamp}_rgb.png"
                cv2.imwrite(str(p), self._last_rgb)
                saved.append(p.name)
            if self._last_depth is not None:
                p16 = self._save_dir / f"studio_{stamp}_depth_mm16.png"
                dmm = np.clip(np.rint(self._last_depth * 1000.0), 0.0, 65535.0).astype(np.uint16)
                cv2.imwrite(str(p16), dmm)
                saved.append(p16.name)
                pvis = self._save_dir / f"studio_{stamp}_depth_vis.png"
                cv2.imwrite(str(pvis), render_depth_colormap(self._last_depth, cmap=STUDIO_CMAPS.get(self._cmap_combo.currentText(), cv2.COLORMAP_TURBO)))
                saved.append(pvis.name)
                pply = self._save_dir / f"studio_{stamp}_cloud.ply"
                nv = export_point_cloud_ply(pply, self._last_depth, self._last_rgb, dcol=self._last_dcol)
                saved.append(f"{pply.name} ({nv:,} pts)")
            InfoBar.success("Snapshot + .PLY Saved!", f"Saved {', '.join(saved)} in {self._save_dir}", duration=6000, position=InfoBarPosition.TOP, parent=self)

        # ---------- Clip Playback & Library ----------
        def _on_open_clip(self) -> None:
            picked, _ = QFileDialog.getOpenFileName(
                self, "Open Recorded Kononect Clip (.zip)", str(self._save_dir), "Kononect Clips (*.zip);;All Files (*)"
            )
            if picked:
                self._open_clip_path(Path(picked))

        def _open_clip_path(self, path: Path) -> None:
            self._disconnect_live()
            self._close_player()
            try:
                self._player = KononectBundlePlayer(path)
            except Exception as exc:
                MessageBox("Cannot Open Clip", str(exc), self).exec()
                return
            self._play_idx = 0
            self._play_paused = False
            self._play_last_t = time.perf_counter()
            self._scrubbing_prog = True
            self._scrub.setRange(0, max(0, self._player.num_frames - 1))
            self._scrub.setValue(0)
            self._scrubbing_prog = False
            self._btn_play.setIcon(FIF.PAUSE)
            self._status_lbl.setText(f"CLIP: {path.name}")
            self._status_lbl.setStyleSheet(
                "color: #79c0ff; background: rgba(121,192,255,0.14); border: 1px solid rgba(121,192,255,0.45); "
                "border-radius: 11px; padding: 3px 12px;"
            )
            self.switchTo(self._page_studio)

        def _close_player(self) -> None:
            if self._player is not None:
                try:
                    self._player.close()
                except Exception:
                    pass
                self._player = None
                self._scrubbing_prog = True
                self._scrub.setRange(0, 0)
                self._scrub.setValue(0)
                self._scrubbing_prog = False

        def _toggle_play(self) -> None:
            if self._player is not None:
                self._play_paused = not self._play_paused
                self._btn_play.setIcon(FIF.PLAY if self._play_paused else FIF.PAUSE)
                self._play_last_t = time.perf_counter()

        def _step_play(self, delta: int) -> None:
            if self._player is not None and self._player.num_frames > 0:
                self._play_paused = True
                self._btn_play.setIcon(FIF.PLAY)
                self._play_idx = (self._play_idx + int(delta)) % self._player.num_frames
                self._scrubbing_prog = True
                self._scrub.setValue(self._play_idx)
                self._scrubbing_prog = False

        def _on_scrub(self, val: int) -> None:
            if not self._scrubbing_prog and self._player is not None and self._player.num_frames > 0:
                self._play_idx = max(0, min(self._player.num_frames - 1, int(val)))

        def _refresh_clips_list(self) -> None:
            self._clips_list.clear()
            zips = sorted(self._save_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
            for zp in zips:
                mb = zp.stat().st_size / (1024.0 * 1024.0)
                it = QListWidgetItem(f"{zp.name}   ({mb:.1f} MB)")
                it.setData(Qt.ItemDataRole.UserRole, str(zp))
                self._clips_list.addItem(it)

        def _play_selected_clip(self) -> None:
            it = self._clips_list.currentItem()
            if it is not None:
                self._open_clip_path(Path(it.data(Qt.ItemDataRole.UserRole)))

        def _verify_selected_clip(self) -> None:
            it = self._clips_list.currentItem()
            if it is None:
                return
            zp = Path(it.data(Qt.ItemDataRole.UserRole))
            try:
                ver = verify_dataset_bundle(zp)
                InfoBar.success(
                    "SHA-256 Verified!",
                    f"{zp.name}: {ver['frames']} frames | {ver['size_mb']:.1f} MB | privacy={ver['privacy_mode']} | skew={ver['median_skew_ms']} ms",
                    duration=5000,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
            except Exception as exc:
                MessageBox("Verification Failed", str(exc), self).exec()

        def _open_save_folder(self) -> None:
            if platform.system() == "Windows":
                subprocess.Popen(["explorer", str(self._save_dir.resolve())])
            else:
                webbrowser.open(str(self._save_dir.resolve()))

        # ---------- Viewport Mouse Events ----------
        def _on_hover(self, x: int, y: int) -> None:
            self._hover_xy = (x, y)

        def _on_orbit(self, dyaw: float, dpitch: float) -> None:
            self._yaw_deg = (self._yaw_deg + dyaw) % 360.0
            if self._yaw_deg > 180.0:
                self._yaw_deg -= 360.0
            self._pitch_deg = float(np.clip(self._pitch_deg + dpitch, -78.0, 78.0))

        def _on_zoom(self, factor: float) -> None:
            self._zoom = float(np.clip(self._zoom * factor, 0.35, 3.5))

        def _on_reset_orbit(self) -> None:
            self._yaw_deg, self._pitch_deg, self._zoom = -22.0, 16.0, 1.0

        # ---------- 30 Hz Render Tick ----------
        def _tick(self) -> None:
            now = time.perf_counter()
            cam_label = "Idle"
            err_banner = ""
            fps_line = "RGB: --- | Depth: ---"
            model_line = "Model: --- | Transport: ---"

            if self._rig is not None and self._nodes:
                mv = self._rig.grab_sync()
                n0 = self._nodes[0]
                cam_label = n0.cam_id
                err_n: KinectError | None = getattr(n0, "last_error", None)
                if err_n is not None:
                    err_banner = err_n.short_banner()
                    if err_n.code != self._shown_error_code:
                        self._shown_error_code = err_n.code
                        self._status_lbl.setText(f"ERROR: {err_n.code}")
                        self._status_lbl.setStyleSheet("color: #ff7b72; padding: 2px 8px;")
                        InfoBar.error(
                            title=err_n.title,
                            content=err_n.summary + (f" Fix: {err_n.fixes[0]}" if err_n.fixes else ""),
                            duration=9000,
                            position=InfoBarPosition.TOP,
                            parent=self,
                        )
                if isinstance(n0, KinectNode):
                    pkt = n0.camera.get_latest()
                    tr = "STOCK ISO" if n0.stock_mode else "MODDED BULK"
                    model_line = f"Model: {n0.kinect_model} ({n0.camera.rgb_sensor}) | {tr}"
                    fps_line = f"RGB: {pkt.rgb_fps:4.1f}fps | Dep: {pkt.depth_fps:4.1f}fps | Lost: {pkt.rgb_lost}/{pkt.depth_lost}"
                if mv is not None:
                    o0 = mv.observations.get(n0.cam_id)
                    if o0 is not None:
                        self._last_rgb = o0.rgb_bgr
                        self._last_depth = o0.depth_m
                        self._last_dcol = int(o0.dcol)
                        if not isinstance(n0, KinectNode):
                            model_line = f"Camera: {n0.label} ({o0.modality.value})"
                            fps_line = f"Stream FPS: {o0.fps:4.1f} fps"
                    if self._recorder is not None and now >= self._rec_next_t:
                        self._recorder.write_frame(mv)
                        self._rec_next_t = now + (1.0 / 30.0)
                        el = now - self._rec_t0
                        self._tl_lbl.setText(f"REC {el:5.1f}s | {self._recorder.frames_written} frames")
            elif self._player is not None and self._player.num_frames > 0:
                if not self._play_paused:
                    dt_f = 1.0 / max(self._player.target_fps * self._play_speed, 1.0)
                    if (now - self._play_last_t) >= dt_f:
                        self._play_idx = (self._play_idx + 1) % self._player.num_frames
                        self._scrubbing_prog = True
                        self._scrub.setValue(self._play_idx)
                        self._scrubbing_prog = False
                        self._play_last_t = now
                meta, cams = self._player.read_frame(self._play_idx)
                cid0 = self._player.cam_ids[0] if self._player.cam_ids else "kinect0"
                cam_label = f"{cid0} (clip)"
                self._last_rgb, self._last_depth = cams.get(cid0, (None, None))
                self._last_dcol = int(meta.get("cameras", {}).get(cid0, {}).get("dcol", 0))
                t_rel = float(meta.get("t_rel", 0.0))
                model_line = f"Clip: {self._player.zip_path.name} ({self._player.privacy_mode})"
                fps_line = f"Frame {self._play_idx + 1}/{self._player.num_frames} | t={t_rel:5.2f}s"
                self._tl_lbl.setText(f"{'PAUSED' if self._play_paused else f'PLAY {self._play_speed:.2f}x'} | f {self._play_idx + 1}/{self._player.num_frames} ({t_rel:5.2f}s)")
            elif self._last_rgb is not None or self._last_depth is not None:
                cam_label = "Kinect 1473 (Preview)"
                model_line = "Model: 1473 (MT9M114) | PREVIEW"
                fps_line = "RGB: 60.0fps | Dep: 56.0fps | Lost: 0/0"

            vw = max(640, int(self._viewport.width()))
            vh = max(460, int(self._viewport.height()))
            z_min = float(self._zmin_spin.value())
            z_max = max(z_min + 0.2, float(self._zmax_spin.value()))
            cmap = STUDIO_CMAPS.get(self._cmap_combo.currentText(), cv2.COLORMAP_TURBO)

            img, rects = compose_studio_canvas(
                self._last_rgb,
                self._last_depth,
                layout=self._layout_combo.currentText(),
                cmap=cmap,
                z_min=z_min,
                z_max=z_max,
                mirror=bool(self._mirror_sw.isChecked()),
                show_hist=bool(self._hist_sw.isChecked()),
                yaw_deg=self._yaw_deg,
                pitch_deg=self._pitch_deg,
                zoom=self._zoom,
                dcol=self._last_dcol,
                cam_label=cam_label,
                error_banner=err_banner,
                canvas_w=vw,
                canvas_h=vh,
            )
            self._pane_rects = rects
            self._viewport.set_frame(img, rects)

            probe_line = "Cursor: hover RGB, Depth, or Align"
            val_line = "Valid Depth: ---"
            if self._last_depth is not None and self._last_depth.size > 0:
                dm = self._last_depth[:, ::-1] if self._mirror_sw.isChecked() else self._last_depth
                v_ok = np.isfinite(dm) & (dm >= 0.25) & (dm <= 6.5)
                val_line = f"Valid Depth: {100.0 * float(np.mean(v_ok)):4.1f}%"
                hx, hy = self._hover_xy
                for pname in ("depth", "rgb", "align"):
                    r = rects.get(pname)
                    if r is not None and r[0] <= hx < r[0] + r[2] and r[1] <= hy < r[1] + r[3]:
                        du = int((hx - r[0]) * dm.shape[1] / max(r[2], 1))
                        dv = int((hy - r[1]) * dm.shape[0] / max(r[3], 1))
                        if 0 <= dv < dm.shape[0] and 0 <= du < dm.shape[1]:
                            zv = float(dm[dv, du])
                            if zv > 0.15:
                                wx, wy, wz = pixel_depth_to_world_xyz(du, dv, zv, dm.shape[1], dm.shape[0])
                                probe_line = f"({du:3d},{dv:3d}) Z={zv:.3f}m\nXYZ=({wx:+.2f}, {wy:+.2f}, {wz:.2f})m"
                            else:
                                probe_line = f"({du:3d},{dv:3d}) Z=--- (shadow)"
                        break
            self._telem_lbl.setText(f"{model_line}\n{fps_line}\n{val_line}\n{probe_line}")

        def closeEvent(self, evt: Any) -> None:
            self._timer.stop()
            self._disconnect_live()
            self._close_player()
            super().closeEvent(evt)

    app = QApplication.instance() or QApplication(sys.argv)
    setTheme(Theme.DARK)
    setThemeColor("#58D5A8")
    win = KononectStudioWindow()
    win.show()

    if _grab_screenshot is not None or _grab_all_tabs_dir is not None:
        # Process layout + paint frames cleanly, save screenshot(s), and exit for automated visual QA
        app.processEvents()
        win._tick()
        app.processEvents()
        if _grab_screenshot is not None:
            win.grab().save(str(_grab_screenshot))
        if _grab_all_tabs_dir is not None:
            _grab_all_tabs_dir.mkdir(parents=True, exist_ok=True)
            def _settle_and_save(page_w: QWidget, fname: str, tick: bool = False) -> None:
                win.switchTo(page_w)
                t_end = time.perf_counter() + 0.25
                while time.perf_counter() < t_end:
                    app.processEvents()
                    time.sleep(0.01)
                if tick:
                    win._tick()
                    app.processEvents()
                win.grab().save(str(_grab_all_tabs_dir / fname))
            _settle_and_save(win._page_studio, "tab1_live_studio.png", tick=True)
            _settle_and_save(win._page_clips, "tab2_clips.png")
            _settle_and_save(win._page_diag, "tab3_setup_diagnostics.png")
        win.close()
        return 0

    return int(app.exec())


def main() -> int:
    """CLI entry point for `kononect-studio` / `KononectStudio-Windows-x64.exe`."""
    ap = argparse.ArgumentParser(
        description="Kononect Studio — Windows 11 Fluent UI SDK Previewer, 3D Point Cloud Inspector & Clip Player"
    )
    ap.add_argument("--list", action="store_true", help="List connected Kinects (with driver status), PS3 Eyes & webcams and exit")
    ap.add_argument("--smoke-test", action="store_true", help="Verify Fluent UI + OpenCV + NumPy + libusb startup and exit 0")
    ap.add_argument("--smoke-out", type=Path, default=None, help="Optional file path to write smoke-test status line (for --windowed CI checks)")
    ap.add_argument("--open", type=Path, default=None, help="Open a recorded kononect_clip_*.zip clip immediately on launch")
    ap.add_argument("--connect", action="store_true", help="Auto-connect to the first detected camera on launch")
    args = ap.parse_args()

    if args.smoke_test:
        assert is_fluent_ui_available(), "PySide6 / PySide6-Fluent-Widgets missing!"
        found = discover_all_cameras(probe_webcams=False)
        msg = f"KONONECT_STUDIO_FLUENT_SMOKE_OK kinects={len(found.get('kinects', []))}"
        print(msg)
        if args.smoke_out is not None:
            args.smoke_out.write_text(msg + "\n", encoding="utf-8")
        return 0

    if args.list:
        print(json.dumps(discover_all_cameras(probe_webcams=True), indent=2))
        return 0

    if not is_fluent_ui_available():
        print(
            "[!] Kononect Studio requires Fluent UI (`PySide6` + `PySide6-Fluent-Widgets`).\n"
            "    Install with:  pip install PySide6 PySide6-Fluent-Widgets\n"
            "    Or download the zero-install standalone `KononectStudio-Windows-x64.exe` from GitHub Releases!",
            file=sys.stderr,
        )
        return 1

    return launch_fluent_studio(initial_zip=args.open, auto_connect=args.connect)


if __name__ == "__main__":
    raise SystemExit(main())
