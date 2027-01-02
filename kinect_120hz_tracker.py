"""Real-Time 120 Hz GPU Occlusion-Aware 3D Skeleton Tracker for Modded Xbox 360 Kinect 1473.

Architecture (3 decoupled real-time threads):
  1. USB Bulk Thread (`KinectTurboCapture`):
     Streams simultaneous 640x480 RGB (~42-45 FPS) + 640x480 Optical Near-Mode 11-bit Depth (~45-47 FPS)
     over our permanently flashed Zero-Wait USB 2.0 Bulk `bulk_3072` firmware at 504 MHz PLL.
  2. GPU Pose Thread (`DirectMLPoseEngine` on AMD Radeon RX 6800S):
     Runs YOLO11n-Pose (~4.7 ms) + RTMPose-M SimCC (~2.3 ms) on every fresh RGB frame (~3 ms avg)
     and fuses 2D keypoints + Near-Mode metric depth into the 3D tracker.
  3. 120.0 Hz Fixed-Tick Physics/Kinematics & Telemetry Thread (`OcclusionAwareTracker3D`):
     Steps continuous-time 9-state 3D Kalman + Torso-Plane Symmetry + Parent-Carried Rigid Bone
     Occlusion Predictor + Adaptive One-Euro Filter at exact 120.0 Hz (8.33 ms tick), emitting
     UDP/JSON packets and feeding the live 2D+3D OpenCV HUD!

Controls in live viewer:
  [N] Cycle Near Mode: AUTO -> NEAR (0.40m) -> ULTRA-NEAR (0.32m) -> NORMAL (0.75m)
  [O] Toggle synthetic occlusion stress-test bar (blacks out RGB+Depth to test live occlusion prediction!)
  [S] Save HUD screenshot to kinect_re/captures/
  [Q] / [ESC] Clean shutdown (ramps PLL safely back to 240 MHz)
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import argparse
import ctypes
import faulthandler
import json
import math
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:
    from kononect.autoinstall import ensure_dependencies as _ensure_kononect_deps

    _ensure_kononect_deps(("core", "ort"))
    import cv2
    import numpy as np

from kinect_turbo_capture import (
    CX_RGB,
    CY_RGB,
    FX_RGB,
    FY_RGB,
    RANGE_PRESETS,
    FramePacket,
    KinectTurboCapture,
    RangeMode,
    rgb_to_depth_pixel,
)
from kononect.skeleton_schema import SKELETON_DETAIL_MODES, normalize_tracking_detail
from occlusion_tracker_3d import (
    BONES,
    JOINT_NAMES,
    NUM_JOINTS,
    SKELETON_EDGES,
    WHOLEBODY_EXT_NAMES,
    WHOLEBODY_EXT_PARENTS,
    MultiPersonTracker3D,
    OcclusionAwareTracker3D,
    Skeleton3DFrame,
)

MULTI_COLORS = [(70, 255, 110), (255, 200, 60), (255, 100, 240), (80, 220, 255), (140, 255, 210)]
from pose_estimator_dml import BackboneType, DirectMLPoseEngine, Pose2DResult
from amethyst_bridge import AmethystSharedMemoryBridge, DEFAULT_SHM_NAME
from verify_rgbd_alignment import project_depth_to_rgb_overlay
try:
    from gpu_autotune import detect_gpu_profile
except Exception:
    detect_gpu_profile = None  # type: ignore[assignment]

CAPS = Path(__file__).resolve().parent / "captures"
CAPS.mkdir(exist_ok=True)


def draw_dashed_line(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2, dash: int = 7) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = float(np.hypot(dx, dy))
    if dist < 1.0:
        return
    steps = max(1, int(dist // dash))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        a = (int(round(p1[0] + dx * t0)), int(round(p1[1] + dy * t0)))
        b = (int(round(p1[0] + dx * t1)), int(round(p1[1] + dy * t1)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def render_3d_panel(skel: Skeleton3DFrame, width: int = 360, height: int = 480) -> np.ndarray:
    """Render dual 3D viewport: Top = Front (X-Y), Bottom = Top-Down (X-Z depth) with camera frustum."""
    panel = np.full((height, width, 3), 18, dtype=np.uint8)
    half_h = height // 2

    # Divider & titles
    cv2.line(panel, (0, half_h), (width, half_h), (60, 60, 70), 1)
    cv2.putText(panel, "3D FRONT VIEW (X-Y meters)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "3D TOP-DOWN VIEW (X-Z depth)", (10, half_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 255, 210), 1, cv2.LINE_AA)

    # Top-down camera frustum & range rings (0.4m Near, 0.8m Stock, 1.5m, 2.5m, 3.5m)
    cam_pt = (width // 2, height - 18)
    scale_xz = (half_h - 46) / 3.8
    for r_m, col, lbl in [
        (0.40, (0, 220, 255), "0.4m NEAR"),
        (0.80, (90, 90, 110), "0.8m"),
        (1.50, (55, 55, 65), "1.5m"),
        (2.50, (55, 55, 65), "2.5m"),
        (3.50, (55, 55, 65), "3.5m"),
    ]:
        rad = int(round(r_m * scale_xz))
        cv2.ellipse(panel, cam_pt, (rad, rad), 0, 235, 305, col, 1, cv2.LINE_AA)
        cv2.putText(panel, lbl, (cam_pt[0] + int(rad * 0.56), cam_pt[1] - int(rad * 0.80)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)
    cv2.circle(panel, cam_pt, 4, (255, 255, 255), -1)

    if not skel.active:
        cv2.putText(panel, "Searching for person...", (70, half_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 140), 1, cv2.LINE_AA)
        return panel

    pts = skel.joints_3d
    # Center front view on torso spine/neck
    center = pts[19] if np.linalg.norm(pts[19]) > 0.1 else np.mean(pts, axis=0)
    scale_xy = 115.0  # pixels per meter

    def to_front(p: np.ndarray) -> tuple[int, int]:
        u = int(round(width * 0.5 + (p[0] - center[0]) * scale_xy))
        v = int(round(half_h * 0.52 - (p[1] - center[1]) * scale_xy))
        return u, v

    def to_top(p: np.ndarray) -> tuple[int, int]:
        u = int(round(cam_pt[0] + p[0] * scale_xz))
        v = int(round(cam_pt[1] - p[2] * scale_xz))
        return u, v

    # Draw bones in both 3D projections
    for a, b in SKELETON_EDGES:
        occ = (skel.states[a] == "OCCLUDED") or (skel.states[b] == "OCCLUDED")
        ray = (skel.states[a] == "RAY_SOLVED") or (skel.states[b] == "RAY_SOLVED")
        col = (0, 140, 255) if occ else ((255, 230, 60) if ray else (80, 255, 120))
        fa, fb = to_front(pts[a]), to_front(pts[b])
        ta, tb = to_top(pts[a]), to_top(pts[b])
        if occ:
            draw_dashed_line(panel, fa, fb, col, 2, 6)
            draw_dashed_line(panel, ta, tb, col, 2, 6)
        else:
            cv2.line(panel, fa, fb, col, 2, cv2.LINE_AA)
            cv2.line(panel, ta, tb, col, 2, cv2.LINE_AA)

    for j in range(NUM_JOINTS):
        if j in (1, 2, 3, 4):  # declutter face eyes/ears in 3D inset
            continue
        st = skel.states[j]
        col = (0, 120, 255) if st == "OCCLUDED" else ((255, 240, 80) if st == "RAY_SOLVED" else (80, 255, 130))
        fp = to_front(pts[j])
        tp = to_top(pts[j])
        cv2.circle(panel, fp, 4 if st != "OCCLUDED" else 5, col, -1 if st != "OCCLUDED" else 1, cv2.LINE_AA)
        cv2.circle(panel, tp, 3, col, -1, cv2.LINE_AA)

    # Render clean expressive foot triangles (default `feet` mode) & optional ultra-detailed extremities in 3D front view!
    if skel.tracking_detail != "basic" and skel.feet_3d is not None and skel.feet_conf is not None:
        for par_j, off in ((15, 0), (16, 3)):
            if skel.states[par_j] == "OCCLUDED":
                continue
            fp_a = to_front(pts[par_j])
            for k in (off, off + 1, off + 2):
                if skel.feet_conf[k] >= 0.30:
                    fp_k = to_front(skel.feet_3d[k])
                    cv2.line(panel, fp_a, fp_k, (220, 255, 160), 1, cv2.LINE_AA)
                    cv2.circle(panel, fp_k, 2, (230, 255, 180), -1, cv2.LINE_AA)
            if skel.feet_conf[off] >= 0.30 and skel.feet_conf[off + 1] >= 0.30:
                cv2.line(panel, to_front(skel.feet_3d[off]), to_front(skel.feet_3d[off + 1]), (220, 255, 160), 1, cv2.LINE_AA)
    elif skel.tracking_detail != "basic" and skel.extra_3d is not None and skel.extra_conf is not None:
        max_ext = 6 if skel.tracking_detail == "ultradetailed" else 4
        for k in range(max_ext):
            par_j = WHOLEBODY_EXT_PARENTS[k]
            if skel.extra_conf[k] >= 0.30 and skel.states[par_j] != "OCCLUDED":
                fp0 = to_front(pts[par_j])
                fp1 = to_front(skel.extra_3d[k])
                cv2.line(panel, fp0, fp1, (220, 255, 160), 1, cv2.LINE_AA)
                cv2.circle(panel, fp1, 2, (230, 255, 180), -1, cv2.LINE_AA)
    if skel.floor_y is not None:
        fy_px = int(round(half_h * 0.52 - (skel.floor_y - center[1]) * scale_xy))
        if 30 < fy_px < half_h - 24:
            draw_dashed_line(panel, (12, fy_px), (width - 12, fy_px), (75, 95, 110), 1, 6)

    tag_3d = " | ST-OccNet" if skel.st_occnet_active else ""
    if skel.neural_aligned:
        tag_3d += f"+3DSimCC({skel.z_scale:.2f})"
    cv2.putText(
        panel,
        f"Torso Z: {skel.torso_z:.2f} m | {skel.recommended_range.upper()}{tag_3d}",
        (10, half_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (210, 230, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def render_hud(
    pkt: FramePacket,
    skel: Skeleton3DFrame,
    pose: Pose2DResult | None,
    stats: dict[str, Any],
    range_policy: str,
    occ_box: tuple[int, int, int, int] | None,
) -> np.ndarray:
    """Compose real-time 1640x480 HUD: RGB+Skeleton | Near-Mode Depth+Skeleton | 3D Front+Top Views."""
    rgb = pkt.rgb_bgr.copy() if pkt.rgb_bgr is not None else np.zeros((480, 640, 3), dtype=np.uint8)
    if pkt.depth_m is not None:
        cfg = RANGE_PRESETS[pkt.range_mode]
        z_lo, z_hi = float(cfg["z_min"]), float(cfg["z_max"])
        valid = pkt.depth_m > 0.20
        zn = np.clip((z_hi - pkt.depth_m) / max(z_hi - z_lo, 0.5), 0.0, 1.0)
        z_u8 = (zn * 255).astype(np.uint8)
        dep_vis = cv2.applyColorMap(z_u8, cv2.COLORMAP_TURBO)
        dep_vis[~valid] = 16
    else:
        dep_vis = np.zeros((480, 640, 3), dtype=np.uint8)

    # Visualize active synthetic occlusion mask if enabled
    if occ_box is not None:
        ox1, oy1, ox2, oy2 = occ_box
        cv2.rectangle(rgb, (ox1, oy1), (ox2, oy2), (25, 25, 35), -1)
        cv2.rectangle(rgb, (ox1, oy1), (ox2, oy2), (0, 120, 255), 2)
        cv2.putText(rgb, "OCCLUDER TEST", (ox1 + 8, oy1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)
        cv2.rectangle(dep_vis, (ox1, oy1), (ox2, oy2), (20, 20, 28), -1)
        cv2.rectangle(dep_vis, (ox1, oy1), (ox2, oy2), (0, 120, 255), 2)

    # Draw 2D projected 120 Hz skeleton on BOTH RGB and aligned Depth!
    if skel.active:
        if pose is not None and pose.occluder_mask is not None and np.any(pose.occluder_mask):
            cnts, _ = cv2.findContours(pose.occluder_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                if cv2.contourArea(c) >= 35:
                    cv2.drawContours(rgb, [c * 4], -1, (40, 60, 210), 1, cv2.LINE_AA)
        if pose is not None and pose.bbox_xyxy is not None:
            bx = pose.bbox_xyxy.astype(int)
            cv2.rectangle(rgb, (bx[0], bx[1]), (bx[2], bx[3]), (70, 110, 80), 1)

        pts2 = skel.joints_2d
        for a, b in SKELETON_EDGES:
            pa = (int(round(pts2[a, 0])), int(round(pts2[a, 1])))
            pb = (int(round(pts2[b, 0])), int(round(pts2[b, 1])))
            occ = (skel.states[a] == "OCCLUDED") or (skel.states[b] == "OCCLUDED")
            ray = (skel.states[a] == "RAY_SOLVED") or (skel.states[b] == "RAY_SOLVED")
            col = (0, 140, 255) if occ else ((255, 235, 60) if ray else (70, 255, 110))
            if occ:
                draw_dashed_line(rgb, pa, pb, col, 2, 8)
            else:
                cv2.line(rgb, pa, pb, col, 2, cv2.LINE_AA)

            # Also project onto depth pane
            da = rgb_to_depth_pixel(pts2[a, 0], pts2[a, 1], float(skel.joints_3d[a, 2]), pkt.dcol)
            db = rgb_to_depth_pixel(pts2[b, 0], pts2[b, 1], float(skel.joints_3d[b, 2]), pkt.dcol)
            pda, pdb = (int(round(da[0])), int(round(da[1]))), (int(round(db[0])), int(round(db[1])))
            if occ:
                draw_dashed_line(dep_vis, pda, pdb, col, 2, 8)
            else:
                cv2.line(dep_vis, pda, pdb, col, 2, cv2.LINE_AA)

        for j in range(NUM_JOINTS):
            px, py = int(round(pts2[j, 0])), int(round(pts2[j, 1]))
            st = skel.states[j]
            if st == "OCCLUDED":
                # Draw amber hollow target + uncertainty halo proportional to Kalman std-dev
                r_unc = int(np.clip(skel.uncertainty_m[j] * 140.0, 6, 26))
                cv2.circle(rgb, (px, py), r_unc, (0, 120, 255), 1, cv2.LINE_AA)
                cv2.circle(rgb, (px, py), 4, (0, 165, 255), -1, cv2.LINE_AA)
            elif st == "RAY_SOLVED":
                cv2.circle(rgb, (px, py), 4, (255, 240, 60), -1, cv2.LINE_AA)
            else:
                cv2.circle(rgb, (px, py), 4, (60, 255, 100), -1, cv2.LINE_AA)

        # Draw clean expressive foot triangles (default `feet`) & optional ultra-detailed extremities!
        if skel.tracking_detail != "basic" and skel.feet_2d is not None and skel.feet_conf is not None:
            for par_j, off in ((15, 0), (16, 3)):
                if skel.states[par_j] == "OCCLUDED":
                    continue
                p0 = (int(round(pts2[par_j, 0])), int(round(pts2[par_j, 1])))
                for k in (off, off + 1, off + 2):
                    if skel.feet_conf[k] >= 0.30:
                        pk = (int(round(skel.feet_2d[k, 0])), int(round(skel.feet_2d[k, 1])))
                        cv2.line(rgb, p0, pk, (200, 255, 160), 1, cv2.LINE_AA)
                        cv2.circle(rgb, pk, 3, (220, 255, 180), -1, cv2.LINE_AA)
                if skel.feet_conf[off] >= 0.30 and skel.feet_conf[off + 1] >= 0.30:
                    p_bt = (int(round(skel.feet_2d[off, 0])), int(round(skel.feet_2d[off, 1])))
                    p_st = (int(round(skel.feet_2d[off + 1, 0])), int(round(skel.feet_2d[off + 1, 1])))
                    cv2.line(rgb, p_bt, p_st, (200, 255, 160), 1, cv2.LINE_AA)
        elif skel.tracking_detail != "basic" and skel.extra_2d is not None and skel.extra_conf is not None:
            max_ext = 6 if skel.tracking_detail == "ultradetailed" else 4
            for k in range(max_ext):
                par_j = WHOLEBODY_EXT_PARENTS[k]
                if skel.extra_conf[k] >= 0.30 and skel.states[par_j] != "OCCLUDED":
                    p0 = (int(round(pts2[par_j, 0])), int(round(pts2[par_j, 1])))
                    p1 = (int(round(skel.extra_2d[k, 0])), int(round(skel.extra_2d[k, 1])))
                    cv2.line(rgb, p0, p1, (200, 255, 160), 1, cv2.LINE_AA)
                    cv2.circle(rgb, p1, 3, (220, 255, 180), -1, cv2.LINE_AA)

    # Telemetry header bar on RGB & Depth
    n_vis = sum(1 for s in skel.states if s == "VISIBLE")
    n_ray = sum(1 for s in skel.states if s == "RAY_SOLVED")
    n_occ = sum(1 for s in skel.states if s == "OCCLUDED")
    cv2.rectangle(rgb, (0, 0), (640, 48), (16, 18, 24), -1)
    cv2.putText(
        rgb,
        f"TRACKER: {stats['out_hz']:5.1f} Hz | {stats.get('backend', 'RX6800S')}: {stats['gpu_ms']:4.1f}ms ({stats['pose_hz']:4.1f}Hz / S:{stats.get('sensor_hz', stats['pose_hz']):4.1f}Hz)",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (90, 255, 150),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        rgb,
        f"RGB: {pkt.rgb_fps:4.1f}fps | DEP: {pkt.depth_fps:4.1f}fps | VIS:{n_vis} RAY:{n_ray} PRED:{n_occ}",
        (10, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 230, 245),
        1,
        cv2.LINE_AA,
    )

    cv2.rectangle(dep_vis, (0, 0), (640, 48), (16, 18, 24), -1)
    cfg = RANGE_PRESETS[pkt.range_mode]
    cv2.putText(
        dep_vis,
        f"OPTICAL NEAR MODE: {pkt.range_mode.upper()} ({range_policy}) | dCol=+{pkt.dcol} ({cfg['z_min']:.2f}-{cfg['z_max']:.1f}m)",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (0, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        dep_vis,
        "[N] NearMode  [O] OcclusionTest  [S] Snapshot  [Q] Quit   GREEN=Obs CYAN=Ray AMBER=Pred",
        (10, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (190, 200, 215),
        1,
        cv2.LINE_AA,
    )

    panel3d = render_3d_panel(skel, width=360, height=480)
    return np.hstack([rgb, dep_vis, panel3d])


# Parent joints of extra_3d (l/r toe+heel, l/r hand) and ultra_3d (l/r palm, hand tip, thumb tip, chest, chin)
_EXTRA_PARENTS = np.array([15, 15, 16, 16, 9, 10], dtype=np.intp)
_ULTRA_PARENTS = np.array([9, 9, 9, 10, 10, 10, 19, 0], dtype=np.intp)


def _project_rgb(pts: np.ndarray) -> np.ndarray:
    z = np.maximum(pts[:, 2], 0.25)
    return np.stack([FX_RGB * (pts[:, 0] / z) + CX_RGB, CY_RGB - FY_RGB * (pts[:, 1] / z)], axis=1).astype(np.float32)


class LockFreeSkeletonBuffer:
    """Turns irregular pose snapshots into a smooth 120 Hz output with a predictive lead.

    Output = snapshot + (velocity x snapshot age) + lead + a short blend from the previously emitted position.
      - The age term alone carries joints from one pose to the next at full speed, so there is no step at a new pose.
      - The lead (hides camera + GPU latency) is constant between poses. It uses a lightly smoothed velocity, scaled by
        how certain that velocity is, and fades out once the next pose is overdue.
      - Only the prediction is smoothed, never the measured position, so quick small movements pass unchanged.
    `_swap_lock` is held only to swap or read references (never across GPU/IK/USB calls).
    """

    AGE_TAU_S = 0.055        # velocity decay while coasting on an old snapshot (stretched at low pose rates)
    LEAD_VEL_TAU_S = 0.030   # smoothing of the velocity used for the lead only
    CERTAINTY_TAU_S = 0.150  # memory of the velocity-error estimate
    LEAD_SOFT_CAP_M = 0.042  # smooth limit of the lead displacement: bounds overshoot on abrupt stops
    LEAD_POSE_DT_S = 0.045   # pose interval at which the lead is halved (~1 at 55 Hz, ~0.8 at 30 Hz, < 0.1 at 12 Hz)
    STALLED_S = 1.0          # without a new snapshot for this long (camera stopped), nobody is tracked any more
    BLEND_TAU_S = 0.009      # decay of the correction when a new snapshot disagrees with the last output

    def __init__(self, initial_skel: Skeleton3DFrame, *, realtime_sync: bool = True) -> None:
        self._swap_lock = threading.Lock()
        self._pub_skel: Skeleton3DFrame = initial_skel
        self._pub_multi: dict[int, Skeleton3DFrame] = {}
        self._pub_pose: Pose2DResult | None = None
        self._realtime_sync: bool = bool(realtime_sync)
        self._out_skel: Skeleton3DFrame = initial_skel
        self._out_multi: dict[int, Skeleton3DFrame] = {}
        self._publish_count: int = 0
        self._max_lock_hold_ms: float = 0.0
        # Double-buffered preallocated rollout arrays owned exclusively by the 120 Hz tick thread
        self._roll_pos = (np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros((NUM_JOINTS, 3), dtype=np.float32))
        self._roll_vel = (np.zeros((NUM_JOINTS, 3), dtype=np.float32), np.zeros((NUM_JOINTS, 3), dtype=np.float32))
        self._roll_2d = (np.zeros((NUM_JOINTS, 2), dtype=np.float32), np.zeros((NUM_JOINTS, 2), dtype=np.float32))
        self._roll_occ = (np.zeros(NUM_JOINTS, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float32))
        self._roll_feet = (np.zeros((6, 3), dtype=np.float32), np.zeros((6, 3), dtype=np.float32))
        self._roll_feet_2d = (np.zeros((6, 2), dtype=np.float32), np.zeros((6, 2), dtype=np.float32))
        self._roll_slot: int = 0
        # Prediction belonging to `_pub_skel`
        self._age_vel: np.ndarray | None = None   # velocity for the age term (None = snapshot velocity)
        self._lead_disp: np.ndarray | None = None  # lead displacement at age 0
        self._pose_dt_s: float = 1.0 / 30.0        # running mean interval between snapshots
        self._snap_err = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        self._snap_t0: float = 0.0
        # Velocity certainty state (pose thread only)
        self._hist: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=8)  # (timestamp, positions, velocities)
        self._vel_err2 = np.zeros(NUM_JOINTS, dtype=np.float32)  # mean squared error of past velocities, (m/s)^2
        self._lead_vel = np.zeros((NUM_JOINTS, 3), dtype=np.float32)

    def _update_prediction(self, skel: Skeleton3DFrame, lead_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (age velocity, lead displacement) for a fresh snapshot, each scaled by velocity certainty."""
        ts = float(skel.timestamp)
        pos = skel.joints_3d.astype(np.float32, copy=True)
        vel = skel.joints_vel.astype(np.float32, copy=True)
        hist = self._hist
        dt = ts - hist[-1][0] if hist else 0.0
        if not (0.0 < dt <= 0.25):
            # First snapshot, or a gap too long to learn from: take the tracker's velocity at face value
            hist.clear()
            self._vel_err2.fill(0.0)
            self._lead_vel = vel.copy()
        else:
            self._pose_dt_s += 0.15 * (dt - self._pose_dt_s)
            if 0.004 <= dt <= 0.12:
                # Breakaway from rest: the Kalman velocity lags the first moving frame, its displacement does not.
                # Zero on resting jitter (< 1.2 cm per snapshot).
                d_pos = pos - hist[-1][1]
                d_norm = np.sqrt(np.einsum("ij,ij->i", d_pos, d_pos))
                t_brk = np.clip((d_norm - 0.012) * (1.0 / 0.016), 0.0, 1.0)
                spd_kf = np.sqrt(np.einsum("ij,ij->i", vel, vel))
                boost = t_brk * t_brk * (3.0 - 2.0 * t_brk) * np.clip(1.0 - spd_kf / 0.45, 0.0, 0.65)
                vel += boost[:, None] * (np.clip(d_pos / dt, -3.2, 3.2) - vel)
            # How wrong was an earlier velocity about the motion that followed, over the time span the lead predicts?
            # At low pose rates that span is a whole pose interval, so the same measurement covers the pose rate.
            span = max(lead_s, dt)
            t_i, pos_i, vel_i = min(hist, key=lambda h: abs((ts - h[0]) - span))
            miss = vel_i - (pos - pos_i) / (ts - t_i)
            k_err = 1.0 - math.exp(-dt / self.CERTAINTY_TAU_S)
            self._vel_err2 += k_err * (np.einsum("ij,ij->i", miss, miss) - self._vel_err2)
            self._lead_vel = self._lead_vel + (1.0 - math.exp(-dt / self.LEAD_VEL_TAU_S)) * (vel - self._lead_vel)
        hist.append((ts, pos, vel))

        # Certainty = share of the squared speed not explained by velocity error (positive-part James-Stein shrinkage):
        # ~1 for clear motion, including its very first frame after rest, and 0 when the velocity is only noise.
        err2 = self._vel_err2
        spd2 = np.einsum("ij,ij->i", vel, vel)
        age_vel = vel * np.maximum(0.0, 1.0 - err2 / np.maximum(spd2, 1e-8))[:, None]
        if lead_s <= 1e-5:
            return age_vel, np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        lead_vel = self._lead_vel
        lspd2 = np.einsum("ij,ij->i", lead_vel, lead_vel)
        lspd = np.sqrt(np.maximum(lspd2, 1e-8))
        gain = np.maximum(0.0, 1.0 - err2 / np.maximum(lspd2, 1e-8))
        # Smoothing must not outlive a stop: follow any slowdown that is larger than the velocity error
        gain *= np.minimum(1.0, (np.sqrt(spd2) + np.sqrt(err2)) / lspd)
        # Never lead occluded or low-confidence joints
        gain *= [1.0 if (st != "OCCLUDED" and c >= 0.40) else 0.0 for st, c in zip(skel.states, skel.confidence.tolist())]
        # Between rare poses the motion changes more than any velocity can foresee: fade the lead with the pose rate
        gain *= 1.0 / (1.0 + (self._pose_dt_s / self.LEAD_POSE_DT_S) ** 4)
        disp = gain * lspd * lead_s
        gain /= (1.0 + (disp / self.LEAD_SOFT_CAP_M) ** 4) ** 0.25
        return age_vel, (lead_vel * (gain * lead_s)[:, None]).astype(np.float32)

    def publish(
        self,
        skel: Skeleton3DFrame,
        pose: Pose2DResult | None = None,
        multi_skels: dict[int, Skeleton3DFrame] | None = None,
        lead_s: float = 0.0,
    ) -> None:
        """Atomically publish a freshly ingested snapshot (lock held ONLY for reference swap < 0.01 ms)."""
        prev_out = self._out_skel
        eff_lead = float(max(0.0, min(0.042, lead_s))) if self._realtime_sync else 0.0
        snap_next = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        snap_t0 = 0.0
        if not skel.active:
            self._hist.clear()
            age_vel, lead_disp = None, None
        else:
            age_vel, lead_disp = self._update_prediction(skel, eff_lead)
            # Continue from the last emitted position if it was recent: compare it with what the new prediction gives
            # at that same instant (not with the bare snapshot, which would count the lead and the age twice).
            back = float(skel.timestamp) - float(prev_out.timestamp)
            if prev_out.active and -0.025 < back < 0.025:
                new_then = skel.joints_3d + lead_disp - age_vel * back
                if skel.floor_y is not None:
                    np.maximum(new_then[:, 1], float(skel.floor_y), out=new_then[:, 1])
                err = (prev_out.joints_3d - new_then).astype(np.float32)
                # Large teleports / re-acquisitions are applied at once
                if float(np.linalg.norm(err[18])) <= 0.22:
                    snap_t0 = float(prev_out.timestamp)
                    snap_next = np.clip(err, -0.025, 0.025)
                    # Directional anti-pullback: a joint breaking away WITH its velocity is never dragged back toward rest
                    step_n = np.sqrt(np.einsum("ij,ij->i", err, err))
                    fwd_mask = (np.einsum("ij,ij->i", err, age_vel) < 0.0) & (step_n > 0.008)
                    if np.any(fwd_mask):
                        t_pb = np.clip((step_n[fwd_mask] - 0.008) * (1.0 / 0.016), 0.0, 1.0)
                        snap_next[fwd_mask] *= (1.0 - (t_pb * t_pb * (3.0 - 2.0 * t_pb))).astype(np.float32)[:, None]
        t0 = time.perf_counter()
        with self._swap_lock:
            self._pub_skel = skel
            self._age_vel = age_vel
            self._lead_disp = lead_disp
            self._snap_err = snap_next
            self._snap_t0 = snap_t0
            if pose is not None:
                self._pub_pose = pose
            if multi_skels is not None:
                self._pub_multi = multi_skels
            self._publish_count += 1
        hold_ms = (time.perf_counter() - t0) * 1000.0
        if hold_ms > self._max_lock_hold_ms:
            self._max_lock_hold_ms = hold_ms

    @classmethod
    def _rollout_frame_into(
        cls,
        base: Skeleton3DFrame,
        tick_t: float,
        pos_dst: np.ndarray,
        vel_dst: np.ndarray,
        p2d_dst: np.ndarray,
        occ_dst: np.ndarray,
        feet_dst: np.ndarray | None = None,
        feet2d_dst: np.ndarray | None = None,
        snap_err: np.ndarray | None = None,
        snap_t0: float = 0.0,
        age_vel: np.ndarray | None = None,
        lead_disp: np.ndarray | None = None,
        pose_dt_s: float = 0.0,
    ) -> Skeleton3DFrame:
        dt = tick_t - float(base.timestamp)
        if dt < 0.0:
            dt = 0.0
        if (dt <= 1e-6 and lead_disp is None) or (not base.active):
            return base
        if dt > cls.STALLED_S:
            return replace(base, timestamp=tick_t, active=False)
        # Coast along the velocity, which decays exponentially: nothing freezes, however late the next pose is.
        # At low pose rates the decay is slower so that joints still reach the next pose instead of stepping to it.
        tau = max(cls.AGE_TAU_S, 2.5 * pose_dt_s)
        decay = math.exp(-dt / tau)
        np.multiply(base.joints_vel if age_vel is None else age_vel, tau * (1.0 - decay), out=pos_dst)
        if lead_disp is not None:
            # Flat while poses arrive on time, smoothly to zero once the next one is overdue
            pos_dst += lead_disp * (1.0 / (1.0 + (dt / (3.0 * max(pose_dt_s, 0.020))) ** 4))
        np.add(base.joints_3d, pos_dst, out=pos_dst)
        if snap_err is not None and snap_t0 > 0.0:
            dt_snap = tick_t - snap_t0
            if dt_snap >= 0.0:
                w_snap = math.exp(-dt_snap / cls.BLEND_TAU_S)
                if w_snap > 1e-3:
                    pos_dst += snap_err * w_snap
        if base.floor_y is not None:
            fl = float(base.floor_y)
            np.maximum(pos_dst[:, 1], fl, out=pos_dst[:, 1])
        np.multiply(base.joints_vel, float(decay), out=vel_dst)
        z_safe = np.maximum(pos_dst[:, 2], 0.25)
        p2d_dst[:, 0] = FX_RGB * (pos_dst[:, 0] / z_safe) + CX_RGB
        p2d_dst[:, 1] = CY_RGB - FY_RGB * (pos_dst[:, 1] / z_safe)
        # Rigidly carry 6-DoF feet with rolled-out ankle deltas (eliminates 30 Hz foot-stepping jitter vs 120 Hz ankles!)
        feet_out = base.feet_3d
        feet2d_out = base.feet_2d
        if base.feet_3d is not None and feet_dst is not None and feet2d_dst is not None and base.feet_3d.shape[0] >= 6:
            d_al = pos_dst[15] - base.joints_3d[15]
            d_ar = pos_dst[16] - base.joints_3d[16]
            feet_dst[0:3] = base.feet_3d[0:3] + d_al[None, :]
            feet_dst[3:6] = base.feet_3d[3:6] + d_ar[None, :]
            if base.floor_y is not None:
                np.maximum(feet_dst[:, 1], float(base.floor_y), out=feet_dst[:, 1])
            fz_safe = np.maximum(feet_dst[:, 2], 0.25)
            feet2d_dst[:, 0] = FX_RGB * (feet_dst[:, 0] / fz_safe) + CX_RGB
            feet2d_dst[:, 1] = CY_RGB - FY_RGB * (feet_dst[:, 1] / fz_safe)
            feet_out = feet_dst
            feet2d_out = feet2d_dst
        # Toes, hands, palm and face points ride on their parent joint: left behind, they would bend hands and feet
        delta = pos_dst - base.joints_3d
        extra_out, extra2d_out = base.extra_3d, base.extra_2d
        if extra_out is not None:
            extra_out = extra_out + delta[_EXTRA_PARENTS]
            extra2d_out = _project_rgb(extra_out)
        ultra_out, ultra2d_out = base.ultra_3d, base.ultra_2d
        if ultra_out is not None:
            ultra_out = ultra_out + delta[_ULTRA_PARENTS]
            ultra2d_out = _project_rgb(ultra_out)
        np.add(base.occluded_time, float(dt), out=occ_dst)
        for j, st in enumerate(base.states):
            if st != "OCCLUDED":
                occ_dst[j] = base.occluded_time[j]
        return Skeleton3DFrame(
            timestamp=tick_t,
            joints_3d=pos_dst,
            joints_vel=vel_dst,
            joints_2d=p2d_dst,
            confidence=base.confidence,
            states=base.states,
            occluded_time=occ_dst,
            uncertainty_m=base.uncertainty_m,
            torso_z=base.torso_z,
            recommended_range=base.recommended_range,
            active=base.active,
            extra_3d=extra_out,
            extra_2d=extra2d_out,
            extra_conf=base.extra_conf,
            floor_y=base.floor_y,
            z_scale=base.z_scale,
            neural_aligned=base.neural_aligned,
            st_occnet_active=base.st_occnet_active,
            tracking_detail=base.tracking_detail,
            feet_3d=feet_out,
            feet_2d=feet2d_out,
            feet_conf=base.feet_conf,
            ultra_3d=ultra_out,
            ultra_2d=ultra2d_out,
            ultra_conf=base.ultra_conf,
            joints_quat=base.joints_quat,
            source_mirrored=base.source_mirrored,
        )

    def rollout_at(self, tick_t: float) -> tuple[Skeleton3DFrame, dict[int, Skeleton3DFrame]]:
        """120 Hz damped rollout into the inactive double-buffer slot."""
        with self._swap_lock:
            base = self._pub_skel
            multi_base = self._pub_multi
            snap_err = self._snap_err
            snap_t0 = self._snap_t0
            age_vel = self._age_vel
            lead_disp = self._lead_disp
        slot = self._roll_slot ^ 1
        self._roll_slot = slot
        skel_out = self._rollout_frame_into(
            base,
            tick_t,
            self._roll_pos[slot],
            self._roll_vel[slot],
            self._roll_2d[slot],
            self._roll_occ[slot],
            feet_dst=self._roll_feet[slot],
            feet2d_dst=self._roll_feet_2d[slot],
            snap_err=snap_err,
            snap_t0=snap_t0,
            age_vel=age_vel,
            lead_disp=lead_disp,
            pose_dt_s=self._pose_dt_s,
        )
        if multi_base:
            multi_out = {
                tid: self._rollout_frame_into(
                    msk,
                    tick_t,
                    np.empty_like(msk.joints_3d),
                    np.empty_like(msk.joints_vel),
                    np.empty_like(msk.joints_2d),
                    np.empty_like(msk.occluded_time),
                )
                for tid, msk in multi_base.items()
            }
        else:
            multi_out = {}
        self._out_skel = skel_out
        self._out_multi = multi_out
        return skel_out, multi_out

    def latest_snapshot(self) -> tuple[Skeleton3DFrame, Pose2DResult | None, dict[int, Skeleton3DFrame]]:
        return self._out_skel, self._pub_pose, self._out_multi


class Kinect120HzSystem:
    """Orchestrates USB Bulk capture, RX 6800S DirectML inference, 120 Hz 3D tracker, and UDP stream."""

    def __init__(
        self,
        range_mode: RangeMode = "near",
        auto_near: bool = True,
        target_hz: float = 120.0,
        udp_port: int = 9000,
        device_id: int = 0,
        backbone: BackboneType = "vitpose-plus-base",
        async_seg: bool = True,
        seg_device_id: int | None = None,
        seg_use_gpu: bool = False,
        seg_model: str = "auto",
        gpu_sync_mode: str = "fast",
        gpu_backend: str = "auto",
        smart_st_gate: bool = True,
        shm_name: str | None = DEFAULT_SHM_NAME,
        multi_skeleton: bool = False,
        max_people: int = 3,
        use_chrono_gpu: bool = True,
        hw_profile: str = "ultra",
        dynamic_roi: bool = False,
        max_pose_hz: float = 0.0,
        min_gpu_gap_ms: float = 0.0,
        adaptive_hz: bool = False,
        idle_pose_hz: float = 60.0,
        tracking_detail: str = "feet",
        amethyst_mode: bool = False,
        user_height_m: float | None = None,
        enable_microphone: bool = True,
        allow_cpu_fallback: bool = False,
        realtime_sync: bool = True,
        sync_lead_ms: float = -1.0,
    ) -> None:
        # Eliminate OpenCV 16-thread active spin-wait barriers on tiny 640x480 Bayer/morph ops (-40% capture CPU!)
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass
        self.range_policy = "AUTO" if auto_near else range_mode.upper()
        self.auto_near = auto_near
        self.target_hz = target_hz
        self.tracking_detail: str = normalize_tracking_detail(tracking_detail)
        self.amethyst_mode: bool = bool(amethyst_mode)
        self.udp_port = 0 if (self.amethyst_mode and int(udp_port) <= 0) else int(udp_port)
        self.udp_addr = ("127.0.0.1", self.udp_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if (self.udp_port > 0 and not self.amethyst_mode) else None
        self.amethyst_bridge = (
            AmethystSharedMemoryBridge(shm_name, tracking_detail=self.tracking_detail) if shm_name else None
        )
        self.async_seg = async_seg and (not multi_skeleton) and (seg_model.lower() != "off")
        self.multi_skeleton = multi_skeleton
        self.max_people = max_people
        self.use_chrono_gpu = use_chrono_gpu
        self.hw_profile = hw_profile
        self.dynamic_roi = bool(dynamic_roi) and (not multi_skeleton) and (hw_profile in ("extreme", "worldrecord", "max", "ultra"))
        self._dyn_roi_cur_h: int = 480
        self._dyn_roi_cand_h: int = 480
        self._dyn_roi_cand_since: float = 0.0
        self._dyn_roi_last_switch: float = 0.0
        self._dyn_roi_switches: int = 0
        self.max_pose_hz = float(max_pose_hz)
        self.min_pose_period_s = (1.0 / self.max_pose_hz) if self.max_pose_hz > 0.0 else 0.0
        self.min_gpu_gap_s = max(0.0, float(min_gpu_gap_ms) * 0.001)
        self.adaptive_hz = bool(adaptive_hz)
        self.idle_pose_period_s = (1.0 / max(float(idle_pose_hz), 15.0)) if self.adaptive_hz else 0.0
        self._motion_wake_until: float = 0.0
        self._last_body_vis_ts: float = 0.0
        self._prev_dep_thumb: np.ndarray | None = None
        self._prev_kpt_2d: np.ndarray | None = None
        self._seg_urgent: bool = False
        self._max_body_vel: float = 0.0
        self._occ_body_cnt: int = 0
        self._any_upper_vis: bool = False
        self.realtime_sync: bool = bool(realtime_sync)
        self.sync_lead_ms: float = float(sync_lead_ms)
        self._active_lead_ms: float = 0.0

        if hw_profile == "safe":
            self.cap = KinectTurboCapture(pll_mhz=504, cpu_div=6, ir_div=7, rgb_div=15, hblank=90, vblank=8, rgb_frame_lines=676, rgb_compressed=False, depth_compressed=False, range_mode=range_mode)
        elif hw_profile == "worldrecord":
            # Verified 129.21 Hz full-VGA: 600 MHz PLL (2.50x stock!) + bit-exact Bayer8Z (72.5 FPS) + Depth16Z (56.7 FPS)!
            self.cap = KinectTurboCapture(pll_mhz=600, cpu_div=5, ir_div=7, rgb_div=14, hblank=0, vblank=4, rgb_frame_lines=500, rgb_compressed=True, depth_compressed=True, range_mode=range_mode)
        elif hw_profile == "extreme":
            # Verified 126.74 Hz full-VGA: 588 MHz PLL (2.45x stock, peak 84.6% IR valid!) + Bayer8Z (71.1 FPS) + Depth16Z (55.7 FPS)!
            self.cap = KinectTurboCapture(pll_mhz=588, cpu_div=5, ir_div=7, rgb_div=14, hblank=0, vblank=4, rgb_frame_lines=500, rgb_compressed=True, depth_compressed=True, range_mode=range_mode)
        elif hw_profile == "max":
            # Verified 121.40 Hz literal zero-loss full-VGA: 588 MHz PLL + Bayer8Z (66.3 FPS, lost=0) + Depth16Z (55.1 FPS, lost=0, 84.8% valid)!
            self.cap = KinectTurboCapture(pll_mhz=588, cpu_div=5, ir_div=7, rgb_div=15, hblank=0, vblank=4, rgb_frame_lines=500, rgb_compressed=True, depth_compressed=True, range_mode=range_mode)
        elif hw_profile == "roi120":
            self.cap = KinectTurboCapture(pll_mhz=504, cpu_div=5, ir_div=6, rgb_div=14, hblank=0, vblank=4, rgb_frame_lines=500, rgb_compressed=True, depth_compressed=True, depth_height=200, range_mode=range_mode)
        elif hw_profile == "turbo260":
            # Verified 285.23 Hz full-640px-wide: 640x180 RGB (~137 FPS) + 640x160 lossless Depth (~148 FPS)!
            self.cap = KinectTurboCapture(pll_mhz=504, cpu_div=5, ir_div=6, rgb_div=14, hblank=0, vblank=4, rgb_frame_lines=196, rgb_width=640, rgb_height=180, rgb_compressed=False, depth_compressed=True, depth_height=160, range_mode=range_mode)
        elif hw_profile == "turbo300":
            # Verified 325.48 Hz combined: 320x180 RGB (~169 FPS @ rdiv=13) + 640x160 lossless Depth (~156 FPS)!
            self.cap = KinectTurboCapture(pll_mhz=504, cpu_div=5, ir_div=6, rgb_div=13, hblank=0, vblank=4, rgb_frame_lines=196, rgb_width=320, rgb_height=180, rgb_compressed=False, depth_compressed=True, depth_height=160, range_mode=range_mode)
        else:  # "ultra": conservative 504 MHz zero-loss Bayer8Z (60.9 FPS) + Depth16Z (56.0 FPS) = 116.9 Hz full-VGA!
            self.cap = KinectTurboCapture(pll_mhz=504, cpu_div=5, ir_div=6, rgb_div=14, hblank=0, vblank=4, rgb_frame_lines=500, rgb_compressed=True, depth_compressed=True, range_mode=range_mode)
        self.cap.enable_microphone = bool(enable_microphone)
        self.pose_engine = DirectMLPoseEngine(
            device_id=device_id,
            detect_interval=6,
            backbone=backbone,
            seg_device_id=(seg_device_id if self.async_seg else device_id),
            use_chrono_gpu=use_chrono_gpu,
            seg_use_gpu=seg_use_gpu,
            seg_model=seg_model,
            gpu_sync_mode=gpu_sync_mode,
            gpu_backend=gpu_backend,
            allow_cpu_fallback=allow_cpu_fallback,
        )
        # Never run async YOLO11-Seg concurrently on the SAME DirectML GPU adapter as ViTPose
        # (prevents native 0xC0000005 Access Violations on single-GPU NVIDIA/AMD DirectML setups).
        _pose_is_dml = getattr(self.pose_engine, "_pose_active_provider", "") == "DmlExecutionProvider"
        _seg_provs = (
            self.pose_engine.det_sess.get_providers()
            if getattr(self.pose_engine, "det_sess", None) is not None
            else []
        )
        _seg_is_dml = bool(_seg_provs and _seg_provs[0] == "DmlExecutionProvider")
        if (
            self.async_seg
            and _pose_is_dml
            and _seg_is_dml
            and int(getattr(self.pose_engine, "seg_device_id", device_id)) == int(getattr(self.pose_engine, "device_id", device_id))
        ):
            self.async_seg = False
        # On dual-GPU DirectML setups (dGPU + idle secondary iGPU), offload async v20.3 + Foot6DoF-ROI-v3
        # onto the secondary iGPU (`seg_device_id != device_id`) -> 0.00 ms DML0 lock contention with ViTPose!
        _aux_nd_dev_id: int | None = None
        if (
            not use_chrono_gpu
            and _pose_is_dml
            and getattr(self.pose_engine, "gpu_profile", None) is not None
            and self.pose_engine.gpu_profile.secondary_igpu_id is not None
            and int(self.pose_engine.gpu_profile.secondary_igpu_id) != int(self.pose_engine.device_id)
        ):
            _aux_nd_dev_id = int(self.pose_engine.gpu_profile.secondary_igpu_id)
        self.tracker = OcclusionAwareTracker3D(
            auto_near_mode=auto_near,
            device_id=device_id,
            gpu_backend=gpu_backend,
            use_chrono_gpu=use_chrono_gpu,
            smart_st_gate=smart_st_gate,
            tracking_detail=self.tracking_detail,
            user_height_m=user_height_m,
            # Same tier as BodyTracker: "auto" ran the full CPU depth completion in the pose thread (23 instead of 10 ms)
            depth_upscaler_tier=("auto_fast" if use_chrono_gpu else "fast240"),
            aux_neural_device_id=_aux_nd_dev_id,
        )
        self.multi_tracker = (
            MultiPersonTracker3D(
                max_people=max_people,
                auto_near_mode=auto_near,
                device_id=device_id,
                use_chrono_gpu=use_chrono_gpu,
                tracking_detail=self.tracking_detail,
            )
            if multi_skeleton else None
        )

        self._stop = threading.Event()
        self._seg_wake = threading.Event()
        self._pose_wake = threading.Event()
        self._state_lock = threading.Lock()
        init_skel = self.tracker.predict_at_120hz(time.perf_counter())
        self._skel_buf = LockFreeSkeletonBuffer(init_skel, realtime_sync=self.realtime_sync)
        self._latest_pose: Pose2DResult | None = None
        self._latest_skel: Skeleton3DFrame = init_skel
        self._latest_multi_skels: dict[int, Skeleton3DFrame] = {}

        self.synthetic_occlusion = False
        self._occ_box: tuple[int, int, int, int] | None = None

        self._gpu_ms_ema = 10.0
        self._ingest_ms_ema = 2.0
        self._e2e_ms_ema = 16.0
        self._gpu_ms_hist: deque[float] = deque(maxlen=400)
        self._e2e_ms_hist: deque[float] = deque(maxlen=400)
        self._pose_ts: deque[float] = deque(maxlen=60)
        self._sensor_ts: deque[float] = deque(maxlen=120)
        self._depth_fast_updates = 0
        self._out_ts: deque[float] = deque(maxlen=120)
        self._out_dt_ms: deque[float] = deque(maxlen=600)
        self._udp_packets = 0
        self._cached_out_hz: float = float(target_hz)
        self._cached_pose_hz: float = 0.0
        self._stats_tick_ctr: int = 0

        self._seg_thread: threading.Thread | None = None
        self._pose_thread: threading.Thread | None = None
        self._tick_thread: threading.Thread | None = None
        self._nd_thread: threading.Thread | None = None

        # Decoupled Asynchronous Neural Depth Refiner (GPU DepthFE or ~1 ms FastCpuDepthFrontend240 +
        # v20.3 OmniBody + Foot6DoF-ROI-v3):
        # Active on ALL GPU backends (Chrono-ROCm/CUDA, DirectML, CUDA, TensorRT, OpenVINO, CoreML, CPU!)
        # so the primary RGB+Depth _pose_worker loop stays at ~5-7 ms (60-72 Hz RGB + 55-57 Hz AsyncDepth =
        # ~115-129 Hz real-time hardware sensor fusion!) while continuously anchoring OOF limbs, kicks,
        # sprawls, 0-lux dark rooms, and 6-DoF feet in parallel without blocking ViTPose!
        self._nd_wake = threading.Event()
        self._nd_req: tuple[Any, ...] | None = None
        self._nd_res: tuple[Any, ...] | None = None
        self._nd_res_seq: int = 0
        self._nd_runs: int = 0
        self._nd_ms_ema: float = 0.0
        self._nd_enabled: bool = False
        self._nd_shares_dml: bool = False
        self._nd_ctx = None
        self._nd_fast_fe = None
        self._nd_v20 = None
        self._nd_foot6dof = None
        self._nd_cloud_ext = None
        if (
            self.multi_tracker is None
            and getattr(self.tracker, "_depth_primary_runner", None) is not None
            and getattr(self.tracker._depth_primary_runner, "available", False)
        ):
            self._nd_ctx = getattr(self.tracker, "_gpu_depth_ctx", None)
            if self._nd_ctx is None:
                self._nd_fast_fe = getattr(self.tracker, "_fast_depth_fe", None)
                if self._nd_fast_fe is None:
                    try:
                        from kononect.depth_completer import FastCpuDepthFrontend240
                        self._nd_fast_fe = FastCpuDepthFrontend240()
                    except Exception:
                        self._nd_fast_fe = None
            if self._nd_ctx is not None or self._nd_fast_fe is not None:
                self._nd_enabled = True
                self._nd_v20 = self.tracker._depth_primary_runner
                self._nd_foot6dof = getattr(self.tracker, "_foot_6dof_engine", None)
                self._nd_cloud_ext = getattr(self.tracker, "_depth_cloud_extractor", None)
                v20_prov = str(getattr(self._nd_v20, "provider_name", ""))
                self._nd_shares_dml = bool(
                    _pose_is_dml
                    and (v20_prov == "DmlExecutionProvider")
                    and (int(getattr(self._nd_v20, "device_id", device_id)) == int(getattr(self.pose_engine, "device_id", device_id)))
                )
                # Detach heavy synchronous neural refiners from primary _pose_worker hot path!
                self.tracker._gpu_depth_ctx = None
                self.tracker._fast_depth_fe = None
                self.tracker._depth_primary_runner = None
                self.tracker._foot_6dof_engine = None
                self.tracker._depth_completer = None
                # Gate redundant ST-OccNet GPU sync when async v20.3 is active & <5 body joints hidden
                _orig_run_st = self.tracker._run_st_occnet
                def _gated_run_st(*st_a: Any, **st_kw: Any) -> None:
                    if (
                        self.synthetic_occlusion
                        or (not self.tracker.active)
                        or int(np.count_nonzero(self.tracker._states_code[5:17] == 0)) >= 5
                    ):
                        _orig_run_st(*st_a, **st_kw)
                self.tracker._run_st_occnet = _gated_run_st  # type: ignore[method-assign]

    def _compute_occlusion_box(self, now: float) -> tuple[int, int, int, int] | None:
        if not self.synthetic_occlusion:
            return None
        # Atomic reference read (zero lock wait!)
        latest_pose = self._latest_pose
        bbox = latest_pose.bbox_xyxy if latest_pose is not None else None
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            cx = 0.5 * (x1 + x2)
            ox1 = int(np.clip(cx, 0, 600))
            ox2 = int(np.clip(x2 + 25, ox1 + 40, 640))
            oy1 = int(np.clip(y1 - 10, 0, 440))
            oy2 = int(np.clip(y2 + 20, oy1 + 40, 480))
            return (ox1, oy1, ox2, oy2)
        # Fallback sweep bar across center
        x = int(200 + 120 * np.sin(now * 1.5))
        return (x, 80, x + 160, 460)

    def _seg_worker(self) -> None:
        """Adaptive low-overhead YOLO11-Seg thread with instant Frame-1 still-to-motion onset wake."""
        last_rgb_seq = 0
        last_seg_t = 0.0
        lbl = self.pose_engine.seg_backend_label
        is_cpu = lbl.startswith("CPU-Seg")
        fast_period = 0.24 if is_cpu else 0.14
        idle_period = 0.40 if is_cpu else 0.30
        urgent_min_period = 0.055 if is_cpu else 0.040
        while not self._stop.is_set():
            pkt = self.cap.get_latest()
            now_s = time.perf_counter()
            urgent = bool(self._seg_urgent)
            want_fast = (
                urgent
                or (now_s < self._motion_wake_until)
                or (self.pose_engine._last_bbox is None)
                or (self._occ_body_cnt > 0)
                or (self._max_body_vel > 0.14)
            )
            seg_period = urgent_min_period if urgent else (fast_period if want_fast else idle_period)
            rem = seg_period - (now_s - last_seg_t)
            if pkt.rgb_bgr is None or pkt.rgb_seq == last_rgb_seq or rem > 0.0:
                self._seg_wake.wait(timeout=min(0.03, max(0.006, rem if rem > 0.0 else 0.012)))
                self._seg_wake.clear()
                continue
            self._seg_urgent = False
            last_rgb_seq = pkt.rgb_seq
            last_seg_t = now_s
            try:
                self.pose_engine.update_seg_async(pkt.rgb_bgr, depth_m=pkt.depth_m, dcol=pkt.dcol)
            except Exception as e:
                print(f"[!] AsyncSeg error ({e}); backing off 50ms", flush=True)
                self._stop.wait(timeout=0.05)

    def _neural_depth_worker(self) -> None:
        """Non-blocking ~30 Hz async GPU DepthFE + v20.3 OmniBody + Foot6DoF-ROI-v3 refiner thread."""
        last_run_t = 0.0
        ransac_tick = 0
        ransac_fp: tuple[np.ndarray, float] | None = None
        prev_pts26: np.ndarray | None = None
        while not self._stop.is_set():
            req = self._nd_req
            now_s = time.perf_counter()
            if req is None:
                self._nd_wake.wait(timeout=0.02)
                self._nd_wake.clear()
                continue
            dep_m, rgb_b, pm_120, pose_snap, obs_p26, obs_c26, bl19, floor_y, luma_p, luma_b, user_h, ts_req = req
            truly_dark = (luma_p <= 0.068 and luma_b <= 0.12)
            missing_pose = (pose_snap is None) or (pose_snap.bbox_xyxy is None)
            is_dark = truly_dark or missing_pose
            # Only run uncapped (`min_per = 0.0`) in genuinely dark 0-lux rooms where ViTPose cannot see.
            # In lit rooms (including empty-room/missing-pose frames), pace background neural depth so it
            # never starves ViTPose on a shared single-GPU DirectML adapter (`0.16s` shared / `0.055s` dedicated)!
            if truly_dark:
                min_per = 0.0
            elif missing_pose:
                min_per = 0.16
            elif self._nd_shares_dml:
                min_per = 0.16
            else:
                min_per = 0.055
            rem = min_per - (now_s - last_run_t)
            if rem > 0.001:
                self._nd_wake.wait(timeout=min(0.02, rem))
                self._nd_wake.clear()
                continue
            self._nd_req = None
            last_run_t = time.perf_counter()
            if dep_m is None or self._nd_v20 is None or (self._nd_ctx is None and self._nd_fast_fe is None):
                continue
            t0 = time.perf_counter()
            try:
                fg_pr = pm_120 if (pm_120 is not None and pm_120.shape == (120, 160) and pm_120.dtype in (np.bool_, np.uint8)) else None
                if self._nd_ctx is not None:
                    dm240, fg240 = self._nd_ctx.run_gpu_depth_frontend(dep_m, rgb_b, fg_prior=fg_pr, copy_out=False)
                    if rgb_b is not None:
                        luma_p = float(self._nd_ctx.last_person_luma)
                        luma_b = float(self._nd_ctx.last_bg_luma)
                        self.tracker._last_person_luma = luma_p
                        self.tracker._last_bg_luma = luma_b
                        self.tracker._last_gpu_luma_ts = time.perf_counter()
                else:
                    dm240, fg240 = self._nd_fast_fe.run(dep_m, fg_prior=fg_pr, copy_out=False)
                h_u, l_lg = None, None
                try:
                    from kononect.gravity_floor import (
                        assess_floor_plane_confidence as _assess_fp,
                        estimate_floor_plane_ransac as _est_fp,
                        estimate_user_height_and_leg_reach as _est_hl,
                    )
                    lt_est = float(bl19[0] + bl19[1]) if (len(bl19) >= 2 and float(bl19[0] + bl19[1]) >= 0.32) else 0.48
                    h_u, l_lg = _est_hl(lt_est, bl19, user_height_m=user_h)
                    if (ransac_tick % 60) == 0:
                        ng_r, df_r, _ = _est_fp([dm240], [fg240])
                        ng_ok, df_ok, fc_ok = _assess_fp(ng_r, df_r, [dm240], [fg240])
                        ransac_fp = (ng_ok, float(df_ok)) if fc_ok >= 0.5 else None
                    ransac_tick += 1
                except Exception:
                    pass

                pr_pts, pr_cf = (
                    self.tracker._build_prompt_26_from_pose2d(pose_snap, dm240, fg240)
                    if (pose_snap is not None and not is_dark)
                    else (None, None)
                )
                dn_p, dn_c, _ = self._nd_v20.infer(
                    dm240,
                    fg240,
                    prev_pts26_override=prev_pts26,
                    rgb_bgr=rgb_b,
                    luma_person=luma_p,
                    luma_bg=luma_b,
                    floor_plane=ransac_fp,
                    has_floor_conf=(1.0 if ransac_fp is not None else 0.0),
                    prompt_pts_cam=pr_pts,
                    prompt_conf=pr_cf,
                    user_height_m=h_u,
                    leg_reach_m=l_lg,
                )
                if dn_p is None:
                    continue
                p26_f = dn_p.copy()
                cf26_f = dn_c.copy() if dn_c is not None else np.full((26,), 0.78, dtype=np.float32)
                lt_cur = float(np.clip(np.linalg.norm(p26_f[17] - p26_f[18]), 0.34, 0.70))
                fy_cur = float(floor_y) if floor_y is not None else float(min(p26_f[15, 1], p26_f[16, 1]) - 0.06)
                if self._nd_cloud_ext is not None:
                    vis_obs = np.where(obs_c26 >= 0.25, 1.0, 0.0).astype(np.float32) if obs_c26 is not None else None
                    p26_f, cf26_f, _, _ = self._nd_cloud_ext.extract_and_fuse(
                        obs_p26 if (not is_dark) else None,
                        obs_c26 if (not is_dark) else None,
                        vis_obs if (not is_dark) else None,
                        dm240,
                        fg240,
                        bone_lengths_19=bl19,
                        lt=lt_cur,
                        floor_y=fy_cur,
                        floor_plane=ransac_fp,
                        depth_neural_pts=dn_p,
                        depth_neural_conf=dn_c,
                        luma_person=luma_p,
                        luma_bg=luma_b,
                        user_height_m=user_h,
                        neural_prompt_fused=True,
                    )
                rel6: np.ndarray | None = None
                ff_lr = getattr(self._nd_v20, "last_foot_fwd_lr", None)
                fu_lr = getattr(self._nd_v20, "last_foot_up_lr", None)
                ct5 = getattr(self._nd_v20, "last_contact_5", None)
                if self._nd_foot6dof is not None and p26_f.shape[0] >= 26:
                    ct_lr = (
                        (max(float(ct5[0]), float(ct5[1])), max(float(ct5[2]), float(ct5[3])))
                        if (ct5 is not None and len(ct5) >= 4)
                        else None
                    )
                    p26_ft, _ = self._nd_foot6dof.refine_feet_and_ankles(
                        p26_f,
                        dm240,
                        fg240,
                        bone_lengths_19=bl19,
                        lt=lt_cur,
                        floor_y=fy_cur,
                        obs_rgb_pts=obs_p26,
                        obs_rgb_conf=obs_c26,
                        rgb_bgr=rgb_b,
                        luma_person=luma_p,
                        luma_bg=luma_b,
                        allow_ankle_snap=False,
                        v15_foot_fwd_lr=ff_lr,
                        v15_foot_up_lr=fu_lr,
                        contact_lr=ct_lr,
                        floor_plane=ransac_fp,
                    )
                    rel6 = np.empty((6, 3), dtype=np.float32)
                    rel6[0:3] = p26_ft[20:23] - p26_ft[15][None, :]
                    rel6[3:6] = p26_ft[23:26] - p26_ft[16][None, :]
                prev_pts26 = p26_f.copy()
                self._nd_res_seq += 1
                self._nd_res = (p26_f, cf26_f, rel6, ff_lr, fu_lr, ct5, ransac_fp, time.perf_counter(), self._nd_res_seq)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._nd_runs += 1
                self._nd_ms_ema = dt_ms if self._nd_runs == 1 else (0.85 * self._nd_ms_ema + 0.15 * dt_ms)
            except Exception:
                self._stop.wait(timeout=0.05)

    def _predict_fast_depth_frame(self, now: float) -> Skeleton3DFrame:
        """Ultra-fast (<0.08 ms) nogil Kalman rollout for inter-frame 56.7 Hz AsyncDepth updates."""
        tr = self.tracker
        import occlusion_tracker_3d as _ot
        do_predict = False
        dt = 1.0 / 120.0
        if tr.last_step_ts is not None and now > tr.last_step_ts:
            dt = min(0.05, now - tr.last_step_ts)
            do_predict = True
        tr.last_step_ts = now
        if tr._last_predict_ts is None:
            dt_oe = max(dt, 1.0 / 60.0)
        elif now > tr._last_predict_ts + 1e-6:
            dt_oe = max(0.004, min(0.08, now - tr._last_predict_ts))
        else:
            dt_oe = 1.0 / 120.0
        tr._last_predict_ts = now
        joints_3d, joints_vel, joints_2d, occ_time, uncert = _ot._predict_120hz_core_v11_njit(
            do_predict,
            float(dt),
            float(now),
            bool(tr.active),
            tr.floor_y is not None,
            float(tr.floor_y) if tr.floor_y is not None else -10.0,
            bool(tr._st_valid),
            tr._st_vel,
            tr._st_sigma,
            tr._states_code,
            tr.last_obs_ts,
            tr.bone_lengths,
            tr.leg_fwd,
            _ot._BONE_P,
            _ot._BONE_C,
            tr._kf_x,
            tr._kf_p00,
            tr._kf_p01,
            tr._kf_p11,
            tr._kf_init,
            tr._flt_x,
            tr._flt_dx,
            tr._flt_init,
            tr._flt_params,
            bool(tr.zero_lag_stabilizer),
            float(dt_oe),
            tr._zls_x,
            tr._zls_v_state,
            tr._zls_v_nn_s,
            tr._zls_prev_raw,
            tr._zls_prev_innov,
            tr._zls_st_ema,
            0.36,
            0.22,
            22.0,
            FX_RGB,
            FY_RGB,
            CX_RGB,
            CY_RGB,
            tr._sil_delta,
            bool(tr._sil_delta_active and tr.use_silhouette_refinement and (now - tr.last_meas_ts) <= 0.25),
            tr.last_contact_probs,
            bool(tr._st_contact_valid and tr._st_valid),
        )
        # Zero-lag exact topological FK bone-length projection (preserves <=3.5 mm live rigidity with 0 ms extra low-pass lag!)
        if tr.active and float(joints_3d[18, 2]) > 0.25:
            bl19 = tr.bone_lengths
            for pa, ch, bi in (
                (18, 19, 0), (19, 17, 1), (17, 0, 2),
                (17, 5, 3), (17, 6, 4), (5, 7, 5), (6, 8, 6), (7, 9, 7), (8, 10, 8),
                (18, 11, 9), (18, 12, 10), (11, 13, 11), (12, 14, 12), (13, 15, 13), (14, 16, 14),
            ):
                bl = float(bl19[bi])
                if bl >= 0.06 and tr._kf_init[pa] and tr._kf_init[ch]:
                    dx = float(joints_3d[ch, 0] - joints_3d[pa, 0])
                    dy = float(joints_3d[ch, 1] - joints_3d[pa, 1])
                    dz = float(joints_3d[ch, 2] - joints_3d[pa, 2])
                    dn = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if dn > 1e-4:
                        sc = bl / dn
                        joints_3d[ch, 0] = joints_3d[pa, 0] + dx * sc
                        joints_3d[ch, 1] = joints_3d[pa, 1] + dy * sc
                        joints_3d[ch, 2] = joints_3d[pa, 2] + dz * sc
            _jz = np.maximum(joints_3d[:, 2], 0.20)
            joints_2d[:, 0] = FX_RGB * (joints_3d[:, 0] / _jz) + CX_RGB
            joints_2d[:, 1] = CY_RGB - FY_RGB * (joints_3d[:, 1] / _jz)
        feet_3d = None
        feet_2d = None
        feet_conf = None
        if tr.tracking_detail != "basic" and tr._has_feet and tr._last_foot6dof_rel_6 is not None:
            rel6 = tr._last_foot6dof_rel_6
            feet_3d = np.empty((6, 3), dtype=np.float32)
            feet_3d[0:3] = joints_3d[15][None, :] + rel6[0:3]
            feet_3d[3:6] = joints_3d[16][None, :] + rel6[3:6]
            feet_conf = tr._feet_conf.copy()
            feet_2d = np.empty((6, 2), dtype=np.float32)
            fz = np.maximum(feet_3d[:, 2], 0.20)
            feet_2d[:, 0] = FX_RGB * (feet_3d[:, 0] / fz) + CX_RGB
            feet_2d[:, 1] = CY_RGB - FY_RGB * (feet_3d[:, 1] / fz)
        joints_quat = getattr(tr, "_prev_joints_quat", None)
        return Skeleton3DFrame(
            timestamp=now,
            joints_3d=joints_3d,
            joints_vel=joints_vel,
            joints_2d=joints_2d,
            confidence=tr.conf.copy(),
            states=list(tr.states),
            occluded_time=occ_time,
            uncertainty_m=uncert,
            torso_z=tr.torso_z,
            recommended_range=tr.current_range,
            active=tr.active,
            floor_y=tr.floor_y,
            z_scale=tr.z_scale,
            neural_aligned=tr.neural_aligned,
            st_occnet_active=tr._st_valid,
            tracking_detail=tr.tracking_detail,
            feet_3d=feet_3d,
            feet_2d=feet_2d,
            feet_conf=feet_conf,
            joints_quat=joints_quat,
            source_mirrored=tr.source_mirrored,
        )

    def _pose_worker(self) -> None:
        last_rgb_seq = 0
        last_depth_seq = 0
        last_gpu_start = 0.0
        last_gpu_end = 0.0
        while not self._stop.is_set():
            pkt = self.cap.get_latest()
            t_now = time.perf_counter()

            # Unconditional Frame-1 Motion-Onset Detector (<0.04 ms 16x16 depth diff):
            # wakes BOTH adaptive pose cadence AND async YOLO11-Seg immediately when moving from a still state!
            if self.multi_tracker is None and pkt.depth_m is not None and pkt.depth_seq != last_depth_seq:
                thumb = pkt.depth_m[::16, ::16]
                if self._prev_dep_thumb is not None and thumb.shape == self._prev_dep_thumb.shape:
                    valid_t = (thumb > 0.35) & (thumb < 3.6) & (self._prev_dep_thumb > 0.35) & (self._prev_dep_thumb < 3.6)
                    if int(np.count_nonzero(valid_t & (np.abs(thumb - self._prev_dep_thumb) > 0.024))) >= 4:
                        was_idle = t_now >= self._motion_wake_until
                        self._motion_wake_until = t_now + 0.35
                        if was_idle and self.async_seg:
                            self._seg_urgent = True
                            self._seg_wake.set()
                self._prev_dep_thumb = thumb.copy()

            # Adaptive Motion-Wake Cadence: full rate whenever moving/occluded; standby ONLY on truly empty room!
            eff_period = self.min_pose_period_s
            if self.adaptive_hz and self.multi_tracker is None:
                if (not self.tracker.active) or (
                    self._occ_body_cnt >= 12
                    and (not self._any_upper_vis)
                    and (t_now - self._last_body_vis_ts) > 2.5
                ):
                    # Truly empty room (nobody tracked, or all 12 body joints + head absent >2.5s): 15 Hz standby.
                    # Never throttle seated/close-up users whose legs are below a desk while upper body is tracked!
                    eff_period = max(eff_period, 1.0 / 15.0)
                elif t_now >= self._motion_wake_until and self._occ_body_cnt == 0 and self._max_body_vel < 0.055:
                    eff_period = max(eff_period, self.idle_pose_period_s)

            gpu_ready = (
                not self.pose_engine.gpu_faulted
                and (eff_period <= 0.0 or (t_now - last_gpu_start) >= eff_period)
                and (self.min_gpu_gap_s <= 0.0 or (t_now - last_gpu_end) >= self.min_gpu_gap_s)
            )
            has_new_rgb = (pkt.rgb_bgr is not None and pkt.rgb_seq != last_rgb_seq and gpu_ready)
            if not has_new_rgb:
                # Inter-frame asynchronous 56-57 FPS Optical Near-Mode Depth fusion (~120-129 Hz combined, 0% GPU!)
                if (
                    self.multi_tracker is None
                    and pkt.depth_m is not None
                    and pkt.depth_seq != last_depth_seq
                    and not self.synthetic_occlusion
                ):
                    last_depth_seq = pkt.depth_seq
                    # Exact physical mid-exposure hardware timestamp (~8.7 ms prior to USB EOF at 57.3 FPS!)
                    t_dep_phys = pkt.depth_ts - (0.5 / max(pkt.depth_fps, 30.0))
                    # Pose worker is the sole owner of self.tracker -> ZERO lock held during ingest_depth_fast!
                    latest_p = self._latest_pose
                    om = latest_p.occluder_mask if latest_p is not None else None
                    did_upd = self.tracker.ingest_depth_fast(pkt.depth_m, pkt.dcol, t_dep_phys, occluder_mask=om)
                    if did_upd:
                        t_pub = time.perf_counter()
                        skel_snap = self._predict_fast_depth_frame(t_pub)
                        lead_cur = self._compute_realtime_lead_s()
                        self._skel_buf.publish(skel_snap, lead_s=lead_cur)
                        self._depth_fast_updates += 1
                        self._sensor_ts.append(t_pub)
                    continue
                if hasattr(self.cap, "wait_for_frame"):
                    self.cap.wait_for_frame(
                        wait_for="any",
                        last_rgb_seq=last_rgb_seq,
                        last_depth_seq=last_depth_seq,
                        timeout=0.004,
                    )
                else:
                    self._pose_wake.wait(timeout=0.001)
                    self._pose_wake.clear()
                continue
            last_rgb_seq = pkt.rgb_seq
            last_depth_seq = pkt.depth_seq
            last_gpu_start = t_now
            if self.async_seg:
                self._seg_wake.set()

            # Exact physical mid-exposure hardware timestamp (~8.1 ms prior to USB EOF at 61-65 FPS!)
            # so 120 Hz critically-damped Kalman naturally eliminates exposure+USB readout latency!
            now = pkt.rgb_ts - (0.5 / max(pkt.rgb_fps, 30.0))
            occ_box = self._compute_occlusion_box(now)
            self._occ_box = occ_box

            rgb_in = pkt.rgb_bgr
            dep_in = pkt.depth_m
            if occ_box is not None:
                ox1, oy1, ox2, oy2 = occ_box
                rgb_in = rgb_in.copy()
                rgb_in[oy1:oy2, ox1:ox2] = 0
                if dep_in is not None:
                    dep_in = dep_in.copy()
                    dep_in[oy1:oy2, ox1:ox2] = 0.0

            pending_range_mode: RangeMode | None = None
            pending_roi_h: int | None = None
            try:
                if self.multi_tracker is not None:
                    t0 = time.perf_counter()
                    dets = self.pose_engine.infer_multi(rgb_in, depth_m=dep_in, dcol=pkt.dcol, max_people=self.max_people)
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                    # Pose worker exclusively owns multi_tracker -> ZERO coarse lock during ingest!
                    id_poses = self.multi_tracker.ingest_multi(dets, dep_in, pkt.dcol, now)
                    t_pub = time.perf_counter()
                    m_skels = self.multi_tracker.predict_all_at_120hz(t_pub)
                    first_pose = next(iter(id_poses.values()), None)
                    first_skel = next(iter(m_skels.values()), self._latest_skel)
                    self._latest_pose = first_pose
                    self._skel_buf.publish(first_skel, pose=first_pose, multi_skels=m_skels)
                else:
                    pred_2d = self.tracker.get_predicted_coco17_2d()
                    tz_cur = self.tracker.torso_z

                    # When async seg thread is active (CPU-Seg by default), NEVER call det_sess from pose thread!
                    pose = self.pose_engine.infer(
                        rgb_in, predicted_kpts_2d=pred_2d, depth_m=dep_in, dcol=pkt.dcol, torso_z=tz_cur, skip_detect=self.async_seg
                    )
                    infer_ms = pose.infer_ms

                    # Pull latest async v20.3 + Foot6DoF-ROI-v3 anchor (zero-wait atomic read!)
                    nd_pts: np.ndarray | None = None
                    nd_cf: np.ndarray | None = None
                    nd_rel6: np.ndarray | None = None
                    if self._nd_enabled:
                        nd_res = self._nd_res
                        if nd_res is not None and (time.perf_counter() - float(nd_res[7])) <= 0.45:
                            nd_pts = nd_res[0]
                            nd_cf = nd_res[1]
                            nd_rel6 = nd_res[2]
                            self.tracker._last_v15_foot_fwd_lr = nd_res[3]
                            self.tracker._last_v15_foot_up_lr = nd_res[4]
                            self.tracker._last_contact_5 = nd_res[5]
                            if nd_res[6] is not None:
                                self.tracker._ransac_floor_plane = nd_res[6]
                            if nd_rel6 is not None:
                                self.tracker._last_foot6dof_rel_6 = nd_rel6

                    # Pose worker exclusively owns self.tracker -> ZERO lock held across ingest/ST-OccNet/IK!
                    t_ing0 = time.perf_counter()
                    self.tracker.ingest_measurement(
                        pose, dep_in, pkt.dcol, now, rgb_bgr=rgb_in,
                        depth_neural_pts=nd_pts, depth_neural_conf=nd_cf,
                    )
                    if nd_rel6 is not None and self.tracker.active and self.tracker.tracking_detail != "basic":
                        if self.tracker.kfs[15].initialized and self.tracker.kfs[16].initialized:
                            self.tracker._feet_3d[0:3] = self.tracker.kfs[15].p + nd_rel6[0:3]
                            self.tracker._feet_3d[3:6] = self.tracker.kfs[16].p + nd_rel6[3:6]
                            self.tracker._feet_conf[:] = np.maximum(self.tracker._feet_conf, 0.72)
                            self.tracker._has_feet = True
                    t_pub = time.perf_counter()
                    skel_snap = self.tracker.predict_at_120hz(t_pub)
                    ing_ms = (time.perf_counter() - t_ing0) * 1000.0
                    self._ingest_ms_ema = 0.85 * self._ingest_ms_ema + 0.15 * ing_ms
                    e2e_ms = max(0.0, (time.perf_counter() - pkt.rgb_ts) * 1000.0 + (500.0 / max(pkt.rgb_fps, 30.0)))
                    self._e2e_ms_ema = 0.85 * self._e2e_ms_ema + 0.15 * e2e_ms
                    self._e2e_ms_hist.append(e2e_ms)
                    lead_cur = self._compute_realtime_lead_s()
                    self._latest_pose = pose
                    self._skel_buf.publish(skel_snap, pose=pose, lead_s=lead_cur)

                    # Dispatch non-blocking snapshot to async v20.3 + Foot6DoF worker
                    if self._nd_enabled and dep_in is not None:
                        obs_p26 = None
                        obs_c26 = None
                        if skel_snap.active:
                            obs_p26 = np.zeros((26, 3), dtype=np.float32)
                            obs_c26 = np.zeros((26,), dtype=np.float32)
                            obs_p26[:20] = skel_snap.joints_3d
                            obs_c26[:20] = skel_snap.confidence
                            if skel_snap.feet_3d is not None and skel_snap.feet_conf is not None:
                                obs_p26[20:26] = skel_snap.feet_3d
                                obs_c26[20:26] = skel_snap.feet_conf
                        self._nd_req = (
                            dep_in,
                            rgb_in,
                            pose.person_mask,
                            pose,
                            obs_p26,
                            obs_c26,
                            self.tracker.bone_lengths.copy(),
                            self.tracker.floor_y,
                            float(self.tracker._last_person_luma),
                            float(self.tracker._last_bg_luma),
                            self.tracker._effective_user_height_m(),
                            now,
                        )
                        self._nd_wake.set()

                    # Instant 2D keypoint breakaway detector (wakes _seg_worker & adaptive_hz on Frame 1 of lateral XY moves
                    # or whenever a limb steps outside the frozen resting person_mask / near ybox edge!)
                    if pose is not None and pose.kpts_xy is not None and pose.rtm_conf is not None:
                        k_cur = pose.kpts_xy
                        k_rc = pose.rtm_conf
                        seg_need_now = False
                        if self._prev_kpt_2d is not None and self._prev_kpt_2d.shape == k_cur.shape:
                            for jm_k in range(5, 17):
                                if float(k_rc[jm_k]) >= 0.45:
                                    dpx = math.hypot(
                                        float(k_cur[jm_k, 0] - self._prev_kpt_2d[jm_k, 0]),
                                        float(k_cur[jm_k, 1] - self._prev_kpt_2d[jm_k, 1]),
                                    )
                                    if dpx >= 4.5:
                                        self._motion_wake_until = t_pub + 0.35
                                        if dpx >= 8.5:
                                            seg_need_now = True
                        self._prev_kpt_2d = k_cur.copy()
                        if (not seg_need_now) and pose.sem_pr is not None and pose.sem_oc is not None:
                            for jm_k in range(7, 17):
                                if float(k_rc[jm_k]) >= 0.52 and float(pose.sem_pr[jm_k]) < 0.22 and float(pose.sem_oc[jm_k]) < 0.15:
                                    seg_need_now = True
                                    break
                        if (not seg_need_now) and pose.yolo_bbox is not None:
                            yb = pose.yolo_bbox
                            for jm_k in range(5, 17):
                                if float(k_rc[jm_k]) >= 0.50:
                                    ux, uy = float(k_cur[jm_k, 0]), float(k_cur[jm_k, 1])
                                    if ux < float(yb[0]) + 18.0 or ux > float(yb[2]) - 18.0 or uy < float(yb[1]) + 18.0 or uy > float(yb[3]) - 18.0:
                                        seg_need_now = True
                                        break
                        if seg_need_now and self.async_seg:
                            self._seg_urgent = True
                            self._seg_wake.set()

                    # Update lightweight motion/occlusion signals for adaptive pose & seg cadence
                    occ_n = 0
                    max_v = 0.0
                    for j_m in range(5, 17):
                        if self.tracker.states[j_m] != "VISIBLE":
                            occ_n += 1
                        kv = self.tracker.kfs[j_m].v
                        vn = math.sqrt(float(kv[0]) * float(kv[0]) + float(kv[1]) * float(kv[1]) + float(kv[2]) * float(kv[2]))
                        if vn > max_v:
                            max_v = vn
                    self._occ_body_cnt = occ_n
                    self._max_body_vel = max_v
                    any_up = any(self.tracker.states[ju] == "VISIBLE" for ju in (0, 5, 6, 7, 8, 9, 10, 17, 19))
                    self._any_upper_vis = any_up
                    if occ_n < 12 or any_up:
                        self._last_body_vis_ts = t_pub
                    if self.tracker.active and ((0 < occ_n < 12) or max_v >= 0.045):
                        self._motion_wake_until = t_pub + 0.35
                    if self.auto_near and self.tracker.current_range != self.cap.range_mode:
                        pending_range_mode = self.tracker.current_range
                    # Hysteretic Zero-Blind-Spot Dynamic Hardware Depth ROI (USB transfer deferred OUTSIDE locks!)
                    if self.dynamic_roi:
                        now_roi = t_pub
                        want_h = 480
                        if self.tracker.active and pose.bbox_xyxy is not None:
                            y_bot = float(pose.bbox_xyxy[3])
                            vis_ys = pose.kpts_xy[pose.kpts_conf >= 0.25, 1]
                            if vis_ys.size > 0:
                                y_bot = max(y_bot, float(vis_ys.max()) + 16.0)
                            y_need = y_bot + 44.0
                            if y_need <= 200.0:
                                want_h = 200
                            elif y_need <= 280.0:
                                want_h = 280
                            elif y_need <= 360.0:
                                want_h = 360
                            else:
                                want_h = 480
                        cur_h = self._dyn_roi_cur_h
                        if want_h > cur_h:
                            self._dyn_roi_cur_h = want_h
                            self._dyn_roi_cand_h = want_h
                            self._dyn_roi_last_switch = now_roi
                            self._dyn_roi_switches += 1
                            pending_roi_h = want_h
                        elif want_h < cur_h:
                            if want_h != self._dyn_roi_cand_h:
                                self._dyn_roi_cand_h = want_h
                                self._dyn_roi_cand_since = now_roi
                            elif (now_roi - self._dyn_roi_cand_since) >= 0.75 and (now_roi - self._dyn_roi_last_switch) >= 1.0:
                                self._dyn_roi_cur_h = want_h
                                self._dyn_roi_last_switch = now_roi
                                self._dyn_roi_switches += 1
                                pending_roi_h = want_h
                        else:
                            self._dyn_roi_cand_h = cur_h
            except Exception as e:
                print(f"[!] Pose worker GPU error ({e}); backing off 250ms to protect WDDM driver!", flush=True)
                last_gpu_end = time.perf_counter()
                self._stop.wait(timeout=0.25)
                continue

            # Execute USB control transfers COMPLETELY OUTSIDE any tracker/snapshot lock!
            if pending_range_mode is not None:
                self.cap.set_range_mode(pending_range_mode)
            if pending_roi_h is not None:
                self.cap.set_depth_roi_height(pending_roi_h)

            t_done = time.perf_counter()
            last_gpu_end = t_done
            self._gpu_ms_ema = 0.85 * self._gpu_ms_ema + 0.15 * infer_ms
            self._gpu_ms_hist.append(infer_ms)
            self._pose_ts.append(t_done)
            self._sensor_ts.append(t_done)
            if self.min_gpu_gap_s > 0.0:
                self._stop.wait(timeout=self.min_gpu_gap_s)

    def _tick_120hz_worker(self) -> None:
        # Request 1 ms Windows kernel timer resolution so Event.wait() releases the GIL with zero spin-wait!
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass
        period = 1.0 / self.target_hz
        next_t = time.perf_counter()
        prev_t = next_t
        try:
            while not self._stop.is_set():
                now = time.perf_counter()
                sleep_s = next_t - now
                if sleep_s > 0.0005:
                    if self._stop.wait(timeout=sleep_s):
                        break
                tick_t = time.perf_counter()
                next_t += period
                if tick_t - next_t > 0.05:
                    next_t = tick_t + period

                # Zero-stall lock-free 120 Hz double-buffered rollout (NEVER blocks on pose/GPU/USB!)
                skel, m_skels = self._skel_buf.rollout_at(tick_t)
                self._latest_skel = skel
                if self.multi_tracker is not None:
                    self._latest_multi_skels = m_skels

                # Throttle rate calculations to ~10 Hz (every 12 ticks) instead of scanning on every 120 Hz tick!
                self._stats_tick_ctr += 1
                if self._stats_tick_ctr >= 12:
                    self._stats_tick_ctr = 0
                    ots = self._out_ts
                    if len(ots) >= 2:
                        dt_o = ots[-1] - ots[0]
                        if dt_o > 0.0:
                            self._cached_out_hz = (len(ots) - 1) / dt_o
                    pts = self._pose_ts
                    if len(pts) >= 2:
                        dt_p = pts[-1] - pts[0]
                        if dt_p > 0.0:
                            self._cached_pose_hz = (len(pts) - 1) / dt_p

                # Publish 120 Hz 6-DOF binary snapshot to Amethyst Shared Memory (<40 us, zero JSON/GC!)
                if self.amethyst_bridge is not None:
                    self.amethyst_bridge.publish(
                        skel,
                        rgb_fps=self.cap._rgb_fps,
                        depth_fps=self.cap._depth_fps,
                        pose_hz=self._cached_pose_hz,
                        out_hz=self._cached_out_hz,
                        gpu_ms=self._gpu_ms_ema,
                        near_mode=(self.cap.range_mode != "normal"),
                    )

                # Emit compact UDP JSON packet at 120 Hz ONLY when UDP is explicitly active (gated off in --amethyst / port<=0!)
                if skel.active and (self.sock is not None) and (not self.amethyst_mode) and self.udp_port > 0:
                    skel = skel.unmirrored()
                    payload = {
                        "ts": round(skel.timestamp, 5),
                        "hz": round(self._cached_out_hz, 1),
                        "range": self.cap.range_mode,
                        "detail": self.tracking_detail,
                        "torso_z": round(skel.torso_z, 3),
                        "joints": {
                            JOINT_NAMES[j]: [
                                round(float(skel.joints_3d[j, 0]), 4),
                                round(float(skel.joints_3d[j, 1]), 4),
                                round(float(skel.joints_3d[j, 2]), 4),
                                skel.states[j][0],  # 'V', 'R', or 'O'
                            ]
                            for j in range(NUM_JOINTS)
                        },
                        "extremities": (
                            {
                                WHOLEBODY_EXT_NAMES[k]: [
                                    round(float(skel.extra_3d[k, 0]), 4),
                                    round(float(skel.extra_3d[k, 1]), 4),
                                    round(float(skel.extra_3d[k, 2]), 4),
                                ]
                                for k in range(6)
                                if skel.extra_conf is not None and skel.extra_conf[k] >= 0.30
                            }
                            if skel.extra_3d is not None
                            else {}
                        ),
                    }
                    if self.multi_tracker is not None:
                        payload["people"] = [
                            {
                                "id": int(tid),
                                "torso_z": round(msk.torso_z, 3),
                                "joints": {
                                    JOINT_NAMES[j]: [
                                        round(float(msk.joints_3d[j, 0]), 4),
                                        round(float(msk.joints_3d[j, 1]), 4),
                                        round(float(msk.joints_3d[j, 2]), 4),
                                        msk.states[j][0],
                                    ]
                                    for j in range(NUM_JOINTS)
                                },
                            }
                            for tid, msk in ((tid, m.unmirrored()) for tid, m in m_skels.items())
                        ]
                    try:
                        self.sock.sendto(json.dumps(payload, separators=(",", ":")).encode("ascii"), self.udp_addr)
                        self._udp_packets += 1
                    except OSError:
                        pass

                dt_ms = (tick_t - prev_t) * 1000.0
                prev_t = tick_t
                self._out_dt_ms.append(dt_ms)
                self._out_ts.append(tick_t)
        finally:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass

    def _compute_realtime_lead_s(self) -> float:
        """Compute bounded realtime-sync predictive lead (seconds) matching live capture+GPU+filter phase lag."""
        if not self.realtime_sync:
            self._active_lead_ms = 0.0
            return 0.0
        if self.sync_lead_ms >= 0.0:
            lead_ms = max(0.0, min(42.0, float(self.sync_lead_ms)))
        else:
            # Compensate measured capture+USB+GPU E2E + ~10 ms OneEuro/FK filter group delay, hard-capped at 36 ms
            # so fast motions track in realtime sync with zero rubber-band overshoot on stops!
            lead_ms = max(10.0, min(36.0, float(self._e2e_ms_ema) * 0.85 + 10.0))
        self._active_lead_ms = lead_ms
        return lead_ms * 0.001

    def get_stats(self) -> dict[str, Any]:
        try:
            pts = self._pose_ts
            pose_hz = (len(pts) - 1) / (pts[-1] - pts[0]) if len(pts) >= 2 and pts[-1] > pts[0] else 0.0
        except IndexError:
            pose_hz = 0.0
        try:
            sts = self._sensor_ts
            sensor_hz = (len(sts) - 1) / (sts[-1] - sts[0]) if len(sts) >= 2 and sts[-1] > sts[0] else pose_hz
        except IndexError:
            sensor_hz = pose_hz
        try:
            ots = self._out_ts
            out_hz = (len(ots) - 1) / (ots[-1] - ots[0]) if len(ots) >= 2 and ots[-1] > ots[0] else 0.0
        except IndexError:
            out_hz = 0.0
        return {
            "gpu_ms": self._gpu_ms_ema,
            "ingest_ms": self._ingest_ms_ema,
            "nd_ms": self._nd_ms_ema,
            "nd_runs": float(self._nd_runs),
            "e2e_ms": self._e2e_ms_ema,
            "sync_lead_ms": self._active_lead_ms,
            "pose_hz": pose_hz,
            "sensor_hz": sensor_hz,
            "depth_fast_cnt": float(self._depth_fast_updates),
            "out_hz": out_hz,
            "udp_pkts": float(self._udp_packets),
            "backend": self.pose_engine.backend_label,
            "st_backend": self.tracker.st_backend_label,
            "detail": self.tracking_detail,
        }

    def cycle_range_mode(self) -> None:
        order = ["AUTO", "NEAR", "ULTRA_NEAR", "NORMAL"]
        idx = (order.index(self.range_policy) + 1) % len(order) if self.range_policy in order else 0
        nxt = order[idx]
        self.range_policy = nxt
        if nxt == "AUTO":
            self.auto_near = True
            self.tracker.auto_near_mode = True
        else:
            self.auto_near = False
            self.tracker.auto_near_mode = False
            self.cap.set_range_mode(nxt.lower())  # type: ignore[arg-type]

    def start(self) -> None:
        self.cap.start()
        if hasattr(self.cap, "set_led_api_connected"):
            self.cap.set_led_api_connected(True)
        self._stop.clear()
        if self.async_seg:
            self._seg_thread = threading.Thread(target=self._seg_worker, name=f"Async-{self.pose_engine.seg_backend_label}", daemon=True)
            self._seg_thread.start()
        if self._nd_enabled:
            self._nd_thread = threading.Thread(target=self._neural_depth_worker, name="Async-v20-Foot6DoF", daemon=True)
            self._nd_thread.start()
        self._pose_thread = threading.Thread(target=self._pose_worker, name="RX6800S-Pose", daemon=True)
        self._tick_thread = threading.Thread(target=self._tick_120hz_worker, name="Tracker-120Hz", daemon=True)
        self._pose_thread.start()
        self._tick_thread.start()

    def stop(self) -> None:
        if hasattr(self.cap, "set_led_api_connected"):
            self.cap.set_led_api_connected(False)
        self._stop.set()
        self._seg_wake.set()
        self._nd_wake.set()
        self._pose_wake.set()
        if self._seg_thread:
            self._seg_thread.join(timeout=2.0)
        if self._nd_thread:
            self._nd_thread.join(timeout=2.0)
        if self._pose_thread:
            self._pose_thread.join(timeout=2.0)
        if self._tick_thread:
            self._tick_thread.join(timeout=2.0)
        self.cap.stop()
        self.pose_engine.close()
        if self.amethyst_bridge is not None:
            self.amethyst_bridge.close()
        if self.sock is not None:
            self.sock.close()

    def get_snapshot(self) -> tuple[FramePacket, Skeleton3DFrame, Pose2DResult | None, dict[str, Any]]:
        pkt = self.cap.get_latest()
        skel, pose, _ = self._skel_buf.latest_snapshot()
        return pkt, skel, pose, self.get_stats()


def run_benchmark(sys_obj: Kinect120HzSystem, duration_s: float, save_snapshots: bool) -> None:
    print(f"[*] Running live 120 Hz GPU Occlusion-Aware Tracker benchmark for {duration_s:.1f}s...", flush=True)
    t0 = time.perf_counter()
    saved_normal = False
    saved_occ = False
    saved_align = False

    bone_err_normal: list[float] = []
    bone_err_occ: list[float] = []
    occ_pred_counts: list[int] = []
    vis_counts: list[int] = []

    while time.perf_counter() - t0 < duration_s:
        elapsed = time.perf_counter() - t0
        # Trigger synthetic occlusion test in the middle third of the benchmark!
        in_occ = (duration_s * 0.45 <= elapsed <= duration_s * 0.78)
        sys_obj.synthetic_occlusion = in_occ

        pkt, skel, pose, st = sys_obj.get_snapshot()
        if skel.active:
            n_vis = sum(1 for s in skel.states if s == "VISIBLE")
            n_occ = sum(1 for s in skel.states if s == "OCCLUDED")
            vis_counts.append(n_vis)
            if in_occ:
                occ_pred_counts.append(n_occ)
            # Check bone-length preservation error (mm) across all anatomical bones!
            errs = []
            for idx, (p, c, _) in enumerate(BONES[:15]):
                d = float(np.linalg.norm(skel.joints_3d[c] - skel.joints_3d[p]))
                errs.append(abs(d - float(sys_obj.tracker.bone_lengths[idx])) * 1000.0)
            if in_occ:
                bone_err_occ.append(float(np.mean(errs)))
            else:
                bone_err_normal.append(float(np.mean(errs)))

        if save_snapshots and not saved_align and elapsed > 1.2 and pkt.rgb_bgr is not None and pkt.depth_m is not None:
            ov = project_depth_to_rgb_overlay(pkt.rgb_bgr, pkt.depth_m, pkt.dcol, flip_depth_x=True)
            cv2.imwrite(str(CAPS / "hud_live_rgbd_align.png"), ov)
            saved_align = True

        if save_snapshots and not saved_normal and elapsed > duration_s * 0.35 and pkt.rgb_bgr is not None:
            hud = render_hud(pkt, skel, pose, st, sys_obj.range_policy, sys_obj._occ_box)
            cv2.imwrite(str(CAPS / "hud_live_normal.png"), hud)
            saved_normal = True

        if save_snapshots and not saved_occ and in_occ and elapsed > duration_s * 0.62 and pkt.rgb_bgr is not None:
            hud = render_hud(pkt, skel, pose, st, sys_obj.range_policy, sys_obj._occ_box)
            cv2.imwrite(str(CAPS / "hud_live_occluded.png"), hud)
            saved_occ = True

        time.sleep(0.025)

    sys_obj.synthetic_occlusion = False
    pkt, skel, pose, st = sys_obj.get_snapshot()
    gpu_arr = np.array(sys_obj._gpu_ms_hist, dtype=np.float32) if sys_obj._gpu_ms_hist else np.array([0.0])
    e2e_arr = np.array(sys_obj._e2e_ms_hist, dtype=np.float32) if sys_obj._e2e_ms_hist else np.array([0.0])
    dt_arr = np.array(sys_obj._out_dt_ms, dtype=np.float32) if sys_obj._out_dt_ms else np.array([0.0])
    report_lines = [
        "\n================ LIVE 120 Hz TRACKER BENCHMARK REPORT ================",
        f"  Hardware Capture : RGB = {pkt.rgb_fps:5.2f} FPS (lost={pkt.rgb_lost}) | NEAR-MODE Depth = {pkt.depth_fps:5.2f} FPS (lost={pkt.depth_lost})",
        f"  GPU Pose Engine  : {st['pose_hz']:5.2f} Hz (Sensor Fusion={st['sensor_hz']:5.2f} Hz, AsyncDepth={int(st['depth_fast_cnt'])}, AsyncND={int(st['nd_runs'])} @{st['nd_ms']:.1f}ms) | {st['backend']} + ST({st['st_backend']}): mean={gpu_arr.mean():.2f}ms  p50={np.median(gpu_arr):.2f}ms  p95={np.percentile(gpu_arr, 95):.2f}ms",
        f"  Latency Profile  : ingest={st['ingest_ms']:.2f}ms | Est E2E Capture->SHM: mean={e2e_arr.mean():.1f}ms  p50={np.median(e2e_arr):.1f}ms  p95={np.percentile(e2e_arr, 95):.1f}ms",
        f"  120 Hz Output    : {st['out_hz']:6.2f} Hz | tick dt: mean={dt_arr.mean():.3f}ms  std={dt_arr.std():.3f}ms | UDP pkts={int(st['udp_pkts'])}",
        f"  Active Track     : {skel.active} | Torso Z = {skel.torso_z:.2f} m | Range Mode = {pkt.range_mode.upper()} (dCol=+{pkt.dcol})",
    ]
    if sys_obj.multi_skeleton:
        with sys_obj._state_lock:
            n_m = len(sys_obj._latest_multi_skels)
        report_lines.append(f"  [EXP] Multi-Skel : {n_m} active tracks (max_people={sys_obj.max_people})")
    if bone_err_normal:
        report_lines.append(f"  Bone Rigidity    : Normal mean err = {np.mean(bone_err_normal):.1f} mm | During Synthetic Occlusion = {np.mean(bone_err_occ) if bone_err_occ else 0.0:.1f} mm")
    if occ_pred_counts:
        report_lines.append(f"  Occlusion Pred   : Avg predicted hidden joints during stress-test = {np.mean(occ_pred_counts):.1f} / 20")
    report_lines.append("======================================================================")
    for _ln in report_lines:
        print(_ln, flush=True)
        _log_diag(_ln)


def run_interactive(sys_obj: Kinect120HzSystem) -> None:
    win = "Kinect 360 Modded 120Hz 3D Skeleton Tracker (RX 6800S + Optical Near Mode)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1440, 422)
    snap_idx = 0
    print("[*] Live HUD open! Hotkeys: [N] Near Mode | [O] Occlusion Test | [S] Snapshot | [Q/ESC] Quit", flush=True)
    while True:
        pkt, skel, pose, st = sys_obj.get_snapshot()
        hud = render_hud(pkt, skel, pose, st, sys_obj.range_policy, sys_obj._occ_box)
        if sys_obj.multi_skeleton:
            with sys_obj._state_lock:
                m_skels = dict(sys_obj._latest_multi_skels)
            cv2.putText(hud, f"EXP MULTI-SKELETON: {len(m_skels)} tracked", (360, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 180, 80), 2, cv2.LINE_AA)
            for tid, msk in m_skels.items():
                col = MULTI_COLORS[tid % len(MULTI_COLORS)]
                p2 = msk.joints_2d
                for a, b in SKELETON_EDGES:
                    cv2.line(hud, (int(p2[a, 0]), int(p2[a, 1])), (int(p2[b, 0]), int(p2[b, 1])), col, 2, cv2.LINE_AA)
                nx, ny = int(p2[0, 0]), max(60, int(p2[0, 1]) - 18)
                cv2.putText(hud, f"P{tid} ({msk.torso_z:.2f}m)", (nx - 24, ny), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2, cv2.LINE_AA)
        cv2.imshow(win, hud)
        key = cv2.waitKey(8) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("n"), ord("N")):
            sys_obj.cycle_range_mode()
            print(f"[*] Range policy -> {sys_obj.range_policy} (HW={sys_obj.cap.range_mode})", flush=True)
        elif key in (ord("o"), ord("O")):
            sys_obj.synthetic_occlusion = not sys_obj.synthetic_occlusion
            print(f"[*] Synthetic occlusion test -> {'ON' if sys_obj.synthetic_occlusion else 'OFF'}", flush=True)
        elif key in (ord("s"), ord("S")):
            snap_idx += 1
            p = CAPS / f"live_hud_snap_{snap_idx:02d}.png"
            cv2.imwrite(str(p), hud)
            print(f"[+] Saved snapshot: {p}", flush=True)
    cv2.destroyAllWindows()


def run_headless(sys_obj: Kinect120HzSystem) -> None:
    """Zero-GUI low-overhead daemon loop for Amethyst VR full-body tracking (Ctrl+C to stop cleanly)."""
    shm_tag = sys_obj.amethyst_bridge.shm_name if sys_obj.amethyst_bridge is not None else "DISABLED"
    nd_tag = (
        f"AsyncND({'ChronoGPU' if sys_obj._nd_ctx is not None else 'FastCPU240'}+{getattr(sys_obj._nd_v20, 'provider_name', '?')})"
        if sys_obj._nd_enabled
        else "SyncND"
    )
    banner = (
        f"[*] Kinect 1473 Turbo Headless Amethyst Daemon running! "
        f"SHM='{shm_tag}' | Backbone={sys_obj.pose_engine.backbone} ({sys_obj.pose_engine.backend_label}) | "
        f"ST={sys_obj.tracker.st_backend_label} | {nd_tag} | AsyncSeg={sys_obj.async_seg} | "
        f"Profile={sys_obj.hw_profile} | Press Ctrl+C to stop cleanly."
    )
    print(banner, flush=True)
    _log_diag(banner)
    last_log = 0.0
    try:
        while not sys_obj._stop.is_set():
            sys_obj._stop.wait(timeout=0.25)
            now = time.perf_counter()
            if now - last_log >= 5.0:
                last_log = now
                pkt, skel, _, st = sys_obj.get_snapshot()
                n_vis = sum(1 for s in skel.states if s == "VISIBLE")
                n_occ = sum(1 for s in skel.states if s == "OCCLUDED")
                line = (
                    f"  [120Hz SHM] RGB={pkt.rgb_fps:5.1f}fps DEP={pkt.depth_fps:5.1f}fps | "
                    f"Pose={st['pose_hz']:5.1f}Hz ({st['gpu_ms']:4.2f}ms+ing={st['ingest_ms']:4.1f}ms) "
                    f"Fusion={st['sensor_hz']:5.1f}Hz ND={int(st['nd_runs'])}({st['nd_ms']:4.1f}ms) | "
                    f"E2E~{st['e2e_ms']:4.1f}ms SyncLead={st.get('sync_lead_ms', 0.0):4.1f}ms Out={st['out_hz']:5.1f}Hz | "
                    f"Tracked={skel.active} (VIS={n_vis} OCC={n_occ} Z={skel.torso_z:.2f}m) | "
                    f"ST-OccNet calls={sys_obj.tracker._st_infer_calls} skipped={sys_obj.tracker._st_skipped_calls}"
                )
                print(line, flush=True)
                _log_diag(line)
    except KeyboardInterrupt:
        print("\n[*] Stopping Kinect 1473 Amethyst Daemon cleanly (ramping PLL -> 240 MHz)...", flush=True)
        _log_diag("[*] Stopping Kinect 1473 Amethyst Daemon cleanly (KeyboardInterrupt).")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--amethyst", action="store_true", help="Ultra-low-overhead Amethyst VR preset (headless + adaptive motion-wake pose + iGPU YOLO-Seg + 120Hz lock-free SHM + zero JSON)")
    ap.add_argument("--detail", choices=SKELETON_DETAIL_MODES, default="feet", help="Skeleton detail tier: basic (20-joint core), feet (26-joint 6-DoF feet, default), ultradetailed (34-joint feet+hands+chest+chin)")
    ap.add_argument("--quality", choices=("auto", "balanced", "mocap", "eco"), default=None, help="Compute/accuracy preset: auto (GPU-profile tuned), balanced (vitpose-plus-small 3.4ms + y11n-seg + adaptive-hz), mocap (vitpose-plus-base + y11s-seg), eco (<=40Hz cap)")
    ap.add_argument("--gpu", choices=("auto", "igpu", "chrono_rocm", "chrono_cuda", "tensorrt", "cuda", "rocm", "directml", "openvino", "coreml", "cpu"), default="auto", help="GPU acceleration backend (default: auto-detect; use 'igpu' for integrated GPU baseline / 0%% dGPU overhead)")
    ap.add_argument("--precompile-only", action="store_true", help="Precompile all native JIT & GPU kernels to disk cache and exit cleanly (used by installer)")
    ap.add_argument("--dynamic-roi", action="store_true", help="Enable live 17ms auto-tracking hardware Depth ROI (480->360->280->200 rows -> up to ~190 Hz combined with full 640x480 RGB8Z!)")
    ap.add_argument("--adaptive-hz", action="store_true", default=None, help="Enable motion-wake adaptive pose cadence (full 65Hz on motion/occlusion, 30Hz quiet idle -> ~50%% less dGPU)")
    ap.add_argument("--no-adaptive-hz", action="store_true", help="Disable adaptive motion-wake cadence (always run full camera pose rate)")
    ap.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window for minimal CPU/GPU overhead")
    ap.add_argument("--range-mode", choices=("near", "ultra_near", "normal"), default="near")
    ap.add_argument("--no-auto-near", action="store_true")
    ap.add_argument("--hz", type=float, default=120.0)
    ap.add_argument("--udp-port", type=int, default=-1, help="UDP JSON port (default: 9000 normal, 0 in --amethyst mode; 0 disables JSON)")
    ap.add_argument("--shm-name", type=str, default=DEFAULT_SHM_NAME, help="Windows Shared Memory name for Amethyst C# plugin (empty disables)")
    ap.add_argument("--device-id", type=int, default=0, help="Primary GPU index (0=AMD Radeon RX 6800S)")
    ap.add_argument("--backbone", choices=("vitpose-plus-base", "vitpose-plus-small", "vitpose-plus-large", "vitpose-base", "vitpose-small", "rtmw3d-l", "rtmw3d-x", "rtmpose-m"), default=None, help="SOTA pose backbone (default: vitpose-plus-small in --amethyst, vitpose-plus-base otherwise)")
    ap.add_argument("--no-async-seg", action="store_true", help="Disable asynchronous YOLO-Seg offloading")
    ap.add_argument("--no-chrono-gpu", action="store_true", help="Disable Chrono native RDNA2 ROCm/HIP Graph engine (use DirectML fallback)")
    ap.add_argument("--allow-cpu-fallback", action="store_true", help="Allow running in CPU ONLY mode (with loud warning) if GPU initialization fails")
    ap.add_argument("--no-mic-boot", action="store_true", help="Skip automatic Kinect UAC microphone array RAM boot on startup")
    ap.add_argument("--hw-profile", choices=("ultra", "max", "extreme", "worldrecord", "roi120", "turbo260", "turbo300", "safe", "hub3_40hz", "hub3_30hz"), default=None, help="Kinect hardware profile: max (588MHz 66+55=121.4Hz zero-loss Bayer8Z+Depth16Z, default in --amethyst), extreme (588MHz 71.1+55.7=126.8Hz), worldrecord (600MHz 72.5+56.7=129.2Hz), ultra (504MHz 116.9Hz), hub3_40hz (2 Kinects on 1 hub), hub3_30hz (3 Kinects on 1 hub), roi120, turbo260, turbo300, safe")
    ap.add_argument("--multikinect", choices=("auto", "off", "on"), default="auto", help="Multi-Kinect autodetect mode: auto (auto-engages fused multi-Kinect TDM + world point-cloud skeleton when >=2 Kinects are connected), on (require >=2 Kinects), off (single Kinect only)")
    ap.add_argument("--kinect-sync", choices=("auto", "fw_tdm", "wireless_optical", "laser_gate", "opposite", "none"), default="auto", help="Multi-Kinect 830 nm IR anti-interference sync mode (default: auto -> fw_tdm on Rev 4 firmware)")
    ap.add_argument("--rig-calib", type=Path, default=None, help="Optional multikonnect_rig.json path for multi-Kinect extrinsics (default: auto-discover & auto-calibrate)")
    ap.add_argument("--max-pose-hz", type=float, default=0.0, help="Optional GPU pose cadence cap in Hz (default 0.0 = uncapped full camera rate; set e.g. 45 to cap VR dGPU budget)")
    ap.add_argument("--min-gpu-gap-ms", type=float, default=0.0, help="Optional inter-launch GPU yield gap in ms (default 0.0)")
    ap.add_argument("--gpu-sync", choices=("fast", "yield"), default=None, help="HIP stream sync mode: yield=low-CPU hipEventQuery sleep (default in --amethyst), fast=hipStreamSynchronize")
    ap.add_argument("--seg-model", choices=("auto", "n", "s", "off"), default=None, help="YOLO segmentation model: n (yolo11n-seg 11.7MB), s (yolo11s-seg 40.6MB), off (zero-YOLO depth ROI)")
    ap.add_argument("--seg-use-gpu", action="store_true", default=None, help="Run YOLO-Seg on DirectML GPU (Radeon 680M iGPU --seg-device-id 1 -> 0%% dGPU & <0.5%% CPU!)")
    ap.add_argument("--seg-cpu", action="store_true", help="Force YOLO-Seg on CPU even in --amethyst mode")
    ap.add_argument("--seg-device-id", type=int, default=-1, help="DirectML GPU index for YOLO-Seg (-1=auto-detect secondary iGPU)")
    ap.add_argument("--no-smart-st-gate", action="store_true", help="Run ST-OccNet v5 on every frame instead of smart occlusion/glitch gating")
    ap.add_argument("--multi-skeleton", action="store_true", help="[EXPERIMENTAL] Enable multi-person 3D skeleton tracking")
    ap.add_argument("--max-people", type=int, default=3, help="Max simultaneous people in --multi-skeleton mode")
    ap.add_argument("--user-height-m", type=float, default=None, help="Optional user standing height in meters (e.g. 1.75) to anchor floor plane & out-of-frame leg IK")
    ap.add_argument("--sync-lead-ms", type=float, default=-1.0, help="Realtime sync predictive lead in ms (-1=auto matching capture+GPU+filter lag, 0=disabled)")
    ap.add_argument("--no-realtime-sync", action="store_true", help="Disable velocity-gated realtime sync predictive lead")
    ap.add_argument("--benchmark", type=float, default=0.0, help="Run headless benchmark for N seconds instead of opening GUI")
    ap.add_argument("--save-snapshots", action="store_true")
    return ap


_DIAG_LOG_FH: Any = None
_DIAG_LOG_LOCK = threading.Lock()


def _log_diag(msg: str) -> None:
    """Append a timestamped diagnostic line to `%LOCALAPPDATA%/Kononect/logs/amethyst_tracker.log` (never throws)."""
    fh = _DIAG_LOG_FH
    if fh is None:
        return
    try:
        ts = time.strftime("%H:%M:%S")
        with _DIAG_LOG_LOCK:
            fh.write(f"[{ts}] {msg.rstrip()}\n")
            fh.flush()
    except Exception:
        pass


def _enable_tracker_crash_log() -> tuple[Any, Path | None]:
    """Enable persistent telemetry + native SEH (0xC0000005) crash logging to `%LOCALAPPDATA%/Kononect/logs/amethyst_tracker.log`."""
    global _DIAG_LOG_FH
    try:
        base = Path(os.environ["LOCALAPPDATA"]) if os.environ.get("LOCALAPPDATA") else Path(__file__).resolve().parent
        log_dir = (base / "Kononect" / "logs") if os.environ.get("LOCALAPPDATA") else (base / "logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "amethyst_tracker.log"
        # Auto-rotate when log exceeds 2 MB so user diagnostics stay fast & easy to share
        try:
            if log_path.is_file() and log_path.stat().st_size > 2 * 1024 * 1024:
                prev_log = log_dir / "amethyst_tracker.log.1"
                if prev_log.exists():
                    prev_log.unlink()
                log_path.replace(prev_log)
        except Exception:
            pass
        fh = open(log_path, "a", encoding="utf-8", buffering=1)
        fh.write(f"\n=== Kononect 120Hz Tracker start ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
        faulthandler.enable(file=fh, all_threads=True)
        _DIAG_LOG_FH = fh
        return fh, log_path
    except Exception:
        _DIAG_LOG_FH = None
        return None, None


def _run_multikinect_120hz(
    args: argparse.Namespace,
    ready_kinects: list[dict[str, Any]],
    *,
    quality: str,
    eff_gpu_arg: str,
    eff_device_id: int,
    udp_port: int,
) -> int:
    """Auto-detected Multi-Kinect 120 Hz Fused-Cloud Amethyst/UDP daemon (TDM + shared-hub auto-shaping + 26-joint cloud feet)."""
    from kononect.multikonnect.kinect_sync import MultiKinectSyncCoordinator, recommend_single_hub_profile
    from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
    from kononect.multikonnect.sources import KinectNode
    from kononect.multikonnect.types import CameraExtrinsics, CameraModality, RigCalibration

    n_k = len(ready_kinects)
    bus_counts: dict[int, int] = {}
    for k in ready_kinects:
        if k.get("bus") is not None:
            b = int(k["bus"])
            bus_counts[b] = bus_counts.get(b, 0) + 1
    max_shared = max(bus_counts.values()) if bus_counts else 1
    if args.hw_profile is not None:
        eff_prof = str(args.hw_profile)
    elif max_shared >= 2:
        eff_prof, _ = recommend_single_hub_profile(max_shared, kinect_model="1473", tdm_active=True)
    else:
        eff_prof = "ultra"

    # Discover saved multikonnect_rig.json (explicit --rig-calib -> Documents/KononectRecordings -> repo root)
    default_save_calib = Path.home() / "Documents" / "KononectRecordings" / "multikonnect_rig.json"
    default_save_calib.parent.mkdir(parents=True, exist_ok=True)
    calib_cands = [p for p in (args.rig_calib, default_save_calib, Path(__file__).resolve().parent / "multikonnect_rig.json") if p is not None]
    cam_ids = [f"kinect{i}" for i in range(n_k)]
    loaded_cal: RigCalibration | None = None
    save_cal_path = args.rig_calib if args.rig_calib is not None else default_save_calib
    for cp in calib_cands:
        if cp.is_file():
            try:
                cand = RigCalibration.load(cp)
                if all(cid in cand.cameras for cid in cam_ids):
                    loaded_cal = cand
                    save_cal_path = cp
                    break
            except Exception:
                pass

    nodes: list[KinectNode] = []
    for i in range(n_k):
        cid = f"kinect{i}"
        ext = (
            loaded_cal.cameras[cid].extrinsics
            if (loaded_cal is not None and cid in loaded_cal.cameras)
            else (
                CameraExtrinsics.identity_kononect_world()
                if i == 0
                else CameraExtrinsics.look_at((0.90 * i, 0.0, 0.25), (0.0, 0.0, 2.0))
            )
        )
        nodes.append(
            KinectNode(
                cam_id=cid,
                device_index=i,
                modality=CameraModality.RGBD,
                profile=eff_prof,
                range_mode=args.range_mode,
                extrinsics=ext,
            )
        )

    rig = MultikonnectRig(nodes, calibration=loaded_cal)
    sync_coord = MultiKinectSyncCoordinator(nodes, mode=args.kinect_sync, calibration=loaded_cal)
    tracker = MultikonnectTracker(
        rig,
        quality=quality,
        gpu=eff_gpu_arg,
        device_id=eff_device_id,
        use_cloud_fusion=True,
        tracking_detail=args.detail,
        allow_cpu_fallback=bool(args.allow_cpu_fallback) or (eff_gpu_arg == "cpu"),
        sync_coordinator=sync_coord,
        auto_recalibrate=True,
        calibration_save_path=str(save_cal_path),
    )
    if loaded_cal is None:
        tracker.trigger_recalibrate()

    shm_bridge = (
        AmethystSharedMemoryBridge(shm_name=args.shm_name, tracking_detail=args.detail)
        if args.shm_name
        else None
    )
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if udp_port > 0 else None
    stop_evt = threading.Event()
    latest_lock = threading.Lock()
    latest_skel: list[Skeleton3DFrame | None] = [None]
    stats_mk = {"pose_hz": 0.0, "gpu_ms": 0.0, "cloud_pts": 0, "out_hz": 0.0}

    def _pose_worker() -> None:
        n_f = 0
        t0_w = time.perf_counter()
        while not stop_evt.is_set():
            t_s = time.perf_counter()
            mv = rig.grab_sync()
            if mv is None:
                time.sleep(0.002)
                continue
            sk = tracker.step(mv)
            dt_ms = (time.perf_counter() - t_s) * 1000.0
            n_f += 1
            now_w = time.perf_counter()
            with latest_lock:
                latest_skel[0] = sk
                stats_mk["gpu_ms"] = 0.8 * stats_mk["gpu_ms"] + 0.2 * dt_ms if stats_mk["gpu_ms"] > 0 else dt_ms
                rep_cf = tracker.last_cloud_fit_report
                stats_mk["cloud_pts"] = int(rep_cf.n_fg_points) if rep_cf is not None else 0
                if now_w - t0_w >= 1.0:
                    stats_mk["pose_hz"] = n_f / max(now_w - t0_w, 1e-3)
                    n_f = 0
                    t0_w = now_w

    print(
        f"[*] Multi-Kinect Autodetect ACTIVE ({n_k} Kinects | Profile={eff_prof} | Sync={sync_coord.active_mode} | "
        f"CloudFusion=ON | Calib={'LOADED' if loaded_cal else 'AUTO-CALIBRATING'} | Backend={tracker.active_backend_display})",
        flush=True,
    )
    _log_diag(f"Multi-Kinect 120Hz started: n={n_k} prof={eff_prof} sync={sync_coord.active_mode} cal={loaded_cal is not None}")

    try:
        with rig:
            sync_coord.start()
            t_pose = threading.Thread(target=_pose_worker, name="MK120HzPose", daemon=True)
            t_pose.start()
            t_end_bench = (time.perf_counter() + float(args.benchmark)) if args.benchmark > 0 else 0.0
            period = 1.0 / max(float(args.hz), 10.0)
            next_tick = time.perf_counter()
            out_cnt = 0
            out_t0 = next_tick
            last_log = next_tick
            while not stop_evt.is_set():
                now = time.perf_counter()
                if t_end_bench > 0.0 and now >= t_end_bench:
                    break
                if now < next_tick:
                    time.sleep(min(0.004, next_tick - now))
                    continue
                next_tick += period
                if now - next_tick > period * 3.0:
                    next_tick = now + period
                sk_out = tracker.predict(now)
                out_cnt += 1
                if now - out_t0 >= 1.0:
                    stats_mk["out_hz"] = out_cnt / max(now - out_t0, 1e-3)
                    out_cnt = 0
                    out_t0 = now
                if shm_bridge is not None:
                    pkt0 = nodes[0].camera.get_latest()
                    shm_bridge.publish(
                        sk_out,
                        rgb_fps=float(pkt0.rgb_fps),
                        depth_fps=float(pkt0.depth_fps),
                        pose_hz=float(stats_mk["pose_hz"]),
                        out_hz=float(stats_mk["out_hz"]),
                        gpu_ms=float(stats_mk["gpu_ms"]),
                    )
                if udp_sock is not None:
                    try:
                        payload = json.dumps({
                            "active": bool(sk_out.active),
                            "joints_3d": np.round(sk_out.joints_3d, 4).tolist(),
                            "states": list(sk_out.states),
                            "multikinect": n_k,
                            "cloud_pts": int(stats_mk["cloud_pts"]),
                        }).encode("utf-8")
                        udp_sock.sendto(payload, ("127.0.0.1", int(udp_port)))
                    except Exception:
                        pass
                if now - last_log >= 5.0:
                    last_log = now
                    pkt0 = nodes[0].camera.get_latest()
                    n_vis = sum(1 for s in sk_out.states if s == "VISIBLE")
                    line = (
                        f"  [MK-120Hz] {n_k}×Kinect ({sync_coord.active_mode}) | K0={pkt0.rgb_fps:.0f}/{pkt0.depth_fps:.0f}Hz | "
                        f"Pose={stats_mk['pose_hz']:.1f}Hz ({stats_mk['gpu_ms']:.1f}ms) CloudPts={stats_mk['cloud_pts']} | "
                        f"Out={stats_mk['out_hz']:.1f}Hz | Tracked={sk_out.active} (VIS={n_vis}/20 Z={sk_out.torso_z:.2f}m)"
                    )
                    print(line, flush=True)
                    _log_diag(line)
    except KeyboardInterrupt:
        print("\n[*] Stopping Multi-Kinect 120 Hz daemon cleanly...", flush=True)
    finally:
        stop_evt.set()
        try:
            sync_coord.stop()
        except Exception:
            pass
        tracker.close()
        if shm_bridge is not None:
            shm_bridge.close()
        if udp_sock is not None:
            udp_sock.close()
    return 0


def main() -> int:
    global _DIAG_LOG_FH
    _crash_fh, _crash_log_path = _enable_tracker_crash_log()
    ap = build_arg_parser()
    args = ap.parse_args()
    if _crash_log_path is not None:
        print(f"[Kononect Log] {_crash_log_path}", flush=True)
    try:
        import onnxruntime as _ort_diag
        _ort_info = f"ORT={_ort_diag.__version__} providers={_ort_diag.get_available_providers()}"
    except Exception:
        _ort_info = "ORT=unavailable"
    _log_diag(f"CLI args: {' '.join(sys.argv[1:])} | Python={sys.version.split()[0]} | {_ort_info}")

    # Resolve --quality / --amethyst compute-optimal defaults without overriding explicit user flags:
    #   balanced (default in --amethyst): vitpose-plus-small (3.4ms HIP Graph / 5.6ms static DML) + yolo11n-seg + adaptive motion-wake!
    #   mocap   (default interactive):    vitpose-plus-base  (7.9ms HIP Graph / 13ms DML) + yolo11s-seg + adaptive motion-wake!
    #   eco     (minimum VR overhead):    vitpose-plus-small + yolo11n-seg + 40 Hz cap + adaptive motion-wake (~6-10% dGPU)!
    eff_gpu_arg = args.gpu
    if detect_gpu_profile is not None:
        try:
            gpu_prof = detect_gpu_profile(
                preferred_backend=eff_gpu_arg, device_id=args.device_id, allow_chrono=not args.no_chrono_gpu
            )
        except TypeError:
            gpu_prof = detect_gpu_profile(preferred_backend=eff_gpu_arg, device_id=args.device_id)
    else:
        gpu_prof = None
    if gpu_prof is not None:
        _gpu_line = f"[Kononect GPU] {gpu_prof.summary()}"
        print(_gpu_line, flush=True)
        _log_diag(_gpu_line)
    eff_device_id = int(gpu_prof.device_id) if (gpu_prof is not None and args.gpu == "igpu") else int(args.device_id)
    if args.quality is None or args.quality == "auto":
        quality = (gpu_prof.recommended_quality if (gpu_prof is not None and not args.amethyst) else ("balanced" if args.amethyst else "mocap"))
    else:
        quality = args.quality
    headless = args.headless or args.amethyst
    if args.backbone is not None:
        backbone = args.backbone
    elif quality in ("balanced", "eco"):
        backbone = "vitpose-plus-small"
    else:
        backbone = "vitpose-plus-base"
    if args.seg_model is not None:
        seg_model = args.seg_model
    elif quality in ("balanced", "eco"):
        seg_model = "n" if args.amethyst else "auto"
    else:
        seg_model = "s" if args.amethyst else "auto"
    hw_profile = args.hw_profile if args.hw_profile is not None else ("extreme" if args.amethyst else "max")
    max_pose_hz = args.max_pose_hz if args.max_pose_hz > 0.0 else (40.0 if quality == "eco" else 0.0)
    if args.no_adaptive_hz:
        adaptive_hz = False
    elif args.adaptive_hz is not None:
        adaptive_hz = bool(args.adaptive_hz)
    else:
        adaptive_hz = bool(args.amethyst or quality in ("balanced", "eco"))
    if args.seg_cpu or args.gpu == "igpu":
        seg_use_gpu = False
    elif args.seg_use_gpu is not None:
        seg_use_gpu = bool(args.seg_use_gpu)
    else:
        seg_use_gpu = bool(args.amethyst and (gpu_prof is None or gpu_prof.secondary_igpu_id is not None or gpu_prof.backend in ("tensorrt", "cuda", "coreml")))
    seg_dev_id: int | None = None if args.seg_device_id < 0 else args.seg_device_id
    gpu_sync = args.gpu_sync if args.gpu_sync is not None else ("yield" if args.amethyst else (gpu_prof.recommended_sync_mode if gpu_prof is not None else "fast"))
    udp_port = args.udp_port if args.udp_port >= 0 else (0 if args.amethyst else 9000)

    # Precompile all native JIT & GPU kernels BEFORE opening Kinect USB / starting live tracking
    _t_precompile_start = time.perf_counter()
    try:
        from kononect.precompile import precompile_runtime
        precompile_runtime(
            include_capture=True,
            include_tracker=True,
            include_multikonnect=bool(args.precompile_only),
            announce_launch=bool(args.precompile_only),
            verbose=True,
        )
    except Exception:
        pass
    if args.precompile_only:
        # Also warm-compile native Chrono-CUDA / Chrono-ROCm PTX/HSACO kernels & graphs without touching Kinect USB
        try:
            import kinect_chrono_gpu as _kcg_pre
            if not args.no_chrono_gpu:
                if _kcg_pre.is_chrono_cuda_available(eff_device_id, probe_only=True):
                    _kcg_pre.is_chrono_cuda_available(eff_device_id, probe_only=False)
                elif _kcg_pre.is_chrono_rocm_available(eff_device_id, probe_only=True):
                    _kcg_pre.is_chrono_rocm_available(eff_device_id, probe_only=False)
        except Exception:
            pass
        try:
            from kononect.chrono_gpu_pose import ChronoGpuPoseContext, chrono_gpu_pose_available
            if (not args.no_chrono_gpu) and chrono_gpu_pose_available(eff_device_id):
                ChronoGpuPoseContext.get(eff_device_id)
        except Exception:
            pass
        try:                                                       # the networks for several cameras, with everything around them
            from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
            from kononect.multikonnect.sources import CallbackCameraNode
            from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality

            _nodes = [
                CallbackCameraNode(
                    cam_id=f"kinect{i}", modality=CameraModality.RGBD, intrinsics=CameraIntrinsics.kinect_rgb_vga(),
                    extrinsics=CameraExtrinsics.identity_kononect_world(), provider=None, label="",
                )
                for i in range(2)
            ]
            MultikonnectTracker(MultikonnectRig(_nodes), quality="balanced", gpu="auto", allow_cpu_fallback=False, auto_recalibrate=False).close()
        except Exception as exc:
            print(f"  [precompile] networks for several cameras skipped: {exc}", flush=True)
        print(f"[+] All dependencies, JIT binaries & GPU kernels precompiled ({time.perf_counter() - _t_precompile_start:.2f}s)!", flush=True)
        return 0

    # Auto-detect >= 2 ready Kinects and engage fused Multi-Kinect TDM + World Point-Cloud 120 Hz tracking!
    if args.multikinect in ("auto", "on"):
        try:
            from kononect.multikonnect.sources import discover_all_cameras as _disc_mk

            _found_mk = _disc_mk(probe_webcams=False)
            _ready_mk = [k for k in _found_mk.get("kinects", []) if str(k.get("status", "ready")) == "ready"]
        except Exception:
            _ready_mk = []
        if len(_ready_mk) >= 2:
            try:
                return _run_multikinect_120hz(
                    args,
                    _ready_mk,
                    quality=quality,
                    eff_gpu_arg=eff_gpu_arg,
                    eff_device_id=eff_device_id,
                    udp_port=udp_port,
                )
            except Exception as _mk_exc:
                if args.multikinect == "on":
                    raise
                print(f"[!] Multi-Kinect autodetect fallback to single Kinect ({_mk_exc})", file=sys.stderr, flush=True)
                _log_diag(f"Multi-Kinect autodetect fallback: {_mk_exc}")
        elif args.multikinect == "on":
            print(f"[!] --multikinect on requires >=2 ready Kinects, found {len(_ready_mk)}.", file=sys.stderr, flush=True)
            return 2

    try:
        from gpu_autotune import GpuInitializationError
    except Exception:
        GpuInitializationError = RuntimeError  # type: ignore[misc,assignment]

    try:
        sys_obj = Kinect120HzSystem(
            range_mode=args.range_mode,
            auto_near=not args.no_auto_near,
            target_hz=args.hz,
            udp_port=udp_port,
            device_id=eff_device_id,
            backbone=backbone,
            async_seg=not args.no_async_seg,
            seg_device_id=seg_dev_id,
            seg_use_gpu=seg_use_gpu,
            seg_model=seg_model,
            gpu_sync_mode=gpu_sync,
            gpu_backend=eff_gpu_arg,
            smart_st_gate=not args.no_smart_st_gate,
            shm_name=(args.shm_name if args.shm_name else None),
            multi_skeleton=args.multi_skeleton,
            max_people=args.max_people,
            use_chrono_gpu=(not args.no_chrono_gpu) and (eff_gpu_arg in ("auto", "igpu", "chrono_rocm", "chrono_cuda", "rocm", "hip", "amd", "nvidia")),
            hw_profile=hw_profile,
            dynamic_roi=args.dynamic_roi,
            max_pose_hz=max_pose_hz,
            min_gpu_gap_ms=args.min_gpu_gap_ms,
            adaptive_hz=adaptive_hz,
            tracking_detail=args.detail,
            amethyst_mode=bool(args.amethyst),
            user_height_m=args.user_height_m,
            enable_microphone=not bool(args.no_mic_boot),
            allow_cpu_fallback=bool(args.allow_cpu_fallback) or (eff_gpu_arg == "cpu"),
            realtime_sync=not bool(args.no_realtime_sync),
            sync_lead_ms=float(args.sync_lead_ms),
        )
    except GpuInitializationError as gpu_exc:
        err_banner = (
            "\n========================================================================\n"
            "  [ERROR] KONONECT GPU INITIALIZATION FAILED — CPU ONLY!\n"
            f"  Reason  : {gpu_exc}\n"
            f"  Log File: {_crash_log_path}\n"
            "  Fix     : Re-run install.bat / install_deps.py to install GPU drivers &\n"
            "            ChronoLogic Engine, OR pass --gpu cpu / --allow-cpu-fallback\n"
            "            to explicitly force CPU ONLY mode.\n"
            "========================================================================\n"
        )
        print(err_banner, file=sys.stderr, flush=True)
        _log_diag(f"[ERROR] GPU INITIALIZATION FAILED — CPU ONLY: {gpu_exc}")
        if _crash_fh is not None:
            try:
                _crash_fh.close()
            except Exception:
                pass
        return 3

    _cpu_warns: list[str] = []
    if getattr(sys_obj.pose_engine, "cpu_fallback_active", False):
        _cpu_warns.append(f"pose=CPU ONLY ({getattr(sys_obj.pose_engine, 'cpu_fallback_reason', '')})")
    if hasattr(sys_obj.tracker, "get_cpu_fallback_warnings"):
        _cpu_warns.extend(sys_obj.tracker.get_cpu_fallback_warnings())
    _log_diag(
        f"Init complete: backbone={backbone} pose={sys_obj.pose_engine.backend_label} "
        f"st={sys_obj.tracker.st_backend_label} async_seg={sys_obj.async_seg} "
        f"async_nd={sys_obj._nd_enabled}({('ChronoGPU' if sys_obj._nd_ctx is not None else 'FastCPU240')}) "
        f"v20={getattr(sys_obj._nd_v20 or sys_obj.tracker._depth_primary_runner, 'provider_name', 'NONE')} "
        f"foot6dof={getattr(getattr(sys_obj._nd_foot6dof or sys_obj.tracker._foot_6dof_engine, 'roi_runner', None), 'provider_name', 'NONE')} "
        f"hw_profile={hw_profile} detail={args.detail}"
    )
    if _cpu_warns:
        warn_box = (
            "\n========================================================================\n"
            "  [WARNING] GPU FALLBACK TO CPU DETECTED (DEGRADED PERFORMANCE)!\n"
            + "".join(f"  - {w}\n" for w in _cpu_warns)
            + f"  Log File: {_crash_log_path}\n"
            "========================================================================\n"
        )
        print(warn_box, file=sys.stderr, flush=True)
        _log_diag(f"[WARNING] GPU FALLBACK TO CPU DETECTED: {' ; '.join(_cpu_warns)}")
    elif eff_gpu_arg == "cpu":
        print("[!] [Kononect GPU] WARNING: Running in explicit CPU ONLY mode (--gpu cpu).", file=sys.stderr, flush=True)
        _log_diag("[WARNING] Explicit CPU ONLY mode (--gpu cpu).")
    print(
        f"[+] Precompilation complete ({time.perf_counter() - _t_precompile_start:.2f}s) — launching Kononect tracker now!",
        flush=True,
    )
    from kononect.kinect_errors import KinectError

    try:
        sys_obj.start()
        _log_diag(
            f"Capture started: model={getattr(sys_obj.cap, 'kinect_model', '?')} "
            f"transport={getattr(sys_obj.cap, 'transport', '?')} "
            f"range={getattr(sys_obj.cap, 'range_mode', '?')} mic={getattr(sys_obj.cap, 'mic_status', 'n/a')}"
        )
    except KinectError as exc:
        _log_diag(f"KinectError on start: {exc}")
        print(f"\n{exc}\n", file=sys.stderr)
        return 2
    try:
        if args.benchmark > 0:
            run_benchmark(sys_obj, args.benchmark, args.save_snapshots)
        elif headless:
            run_headless(sys_obj)
        else:
            run_interactive(sys_obj)
    except KinectError as exc:
        _log_diag(f"KinectError during run: {exc}")
        print(f"\n{exc}\n", file=sys.stderr)
        return 2
    except Exception as exc:
        import traceback
        _log_diag(f"Unhandled exception: {exc}\n{traceback.format_exc()}")
        raise
    finally:
        sys_obj.stop()
        _log_diag("=== Kononect 120Hz Tracker stopped cleanly ===")
        _DIAG_LOG_FH = None
        if _crash_fh is not None:
            try:
                faulthandler.disable()
            except Exception:
                pass
            try:
                _crash_fh.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
