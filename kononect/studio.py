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
import gc
from dataclasses import dataclass
import json
import math
import os
import platform
import struct
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:
    from .autoinstall import ensure_dependencies as _ensure_studio_core_deps

    _ensure_studio_core_deps(("core", "studio"))
    import cv2
    import numpy as np

from kinect_turbo_capture import CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB, T_IR_TO_RGB, project_3d_to_rgb
from .kinect_errors import KinectError
from .multikonnect.cloud_fusion import (
    MULTIKINECT_CAM_COLORS_BGR,
    CloudAlignmentResult,
    FloorPlaneEstimate,
    ForegroundMotionAutoAligner,
    TdmCleanDepthHold,
    align_multikinect_clouds_floor_icp,
    backproject_depth_to_world,
    build_floor_level_transform,
    estimate_floor_plane_from_depth,
    get_camera_accent_color_bgr,
    level_secondary_extrinsics_to_floor,
)
from .multikonnect.depth_registration import DepthRegistration
from .multikonnect.kinect_sync import MultiKinectSyncCoordinator, recommend_single_hub_profile
from .multikonnect.sources import (
    CameraNode,
    KinectNode,
    discover_all_cameras,
    recommend_ps3_eye_mode,
    usb_ports,
    validate_multikonnect_rig_nodes,
)
from .multikonnect.types import (
    CameraExtrinsics,
    CameraIntrinsics,
    CameraModality,
    CameraObservation,
    MultiViewFrame,
    RigCalibration,
)
from .recorder import (
    KononectBundlePlayer,
    KononectDatasetRecorder,
    PrivacyMode,
    _FaceBlurrer,
    _LightweightCaptureRig,
    _parse_recorder_cam_spec,
    render_depth_colormap,
    verify_dataset_bundle,
)

from .picture_feed import PictureFeed
from .picture_mailbox import Letter, PictureMailbox
from .pose_stream import PoseStream
from .skeleton_schema import (
    CORE20_SKELETON_EDGES,
    FEET_EXTRA_EDGES,
    ULTRA_EXTRA_EDGES,
    WB34_LEFT_JOINTS,
    WB34_RIGHT_JOINTS,
    WB34_SKELETON_EDGES,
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
    "Multi-Kinect Combined (Depths | 3D Cloud)",
    "Multi-Kinect Grid (RGB + Depths | 3D Cloud)",
    "Avatar Only (Custom Background)",
)

STUDIO_AVATAR_BACKGROUNDS: tuple[tuple[str, str], ...] = (
    ("Solid Color", "color"),
    ("Green Screen", "green"),
    ("Image", "image"),
    ("Video (looped)", "video"),
    ("Transparent", "transparent"),
)

STUDIO_AVATAR_VIDEO_SIZES: tuple[tuple[str, tuple[int, int]], ...] = (
    ("1080p (1920x1080)", (1920, 1080)),
    ("720p (1280x720)", (1280, 720)),
    ("Portrait (1080x1920)", (1080, 1920)),
    ("Square (1080x1080)", (1080, 1080)),
    ("4K (3840x2160)", (3840, 2160)),
)

STUDIO_CLOUD_COLOR_MODES: tuple[tuple[str, str], ...] = (
    ("True RGB", "rgb"),
    ("Per-Kinect Color", "camera"),
    ("Metric Depth", "depth"),
)

STUDIO_DEPTH_ENGINES: tuple[tuple[str, str], ...] = (
    ("Hole-Free Black-Surface (Chrono GPU)", "chrono_gpu"),
    ("PS1080 Silicon-Tuned (Raw ASIC)", "raw_silicon"),
)

STUDIO_3D_RENDER_MODES: tuple[tuple[str, str], ...] = (
    ("3D Gaussian Splats (Chrono GPU)", "gaussian_splat"),
    ("Point Cloud (Classic Dots)", "point_cloud"),
)

STUDIO_IR_EXPOSURE_MODES: tuple[tuple[str, str], ...] = (
    ("Max-Signal 30 Hz (Best Black Surfaces)", "max_signal"),
    ("Balanced 43 Hz (High-SNR + Smooth)", "balanced"),
    ("Turbo 55 Hz (High-FPS VR Tracking)", "turbo"),
    ("Ultra-SNR 22 Hz (Extreme Black/Dark)", "ultra_snr"),
)

STUDIO_SYNC_MODES: tuple[str, ...] = (
    "auto",
    "fw_tdm",
    "opposite",
    "wireless_optical",
    "laser_gate",
    "none",
)

STUDIO_RIG_PLACEMENTS: tuple[str, ...] = (
    "Auto-Detect 360° (No Setup)",
    "Opposite (Facing 180°)",
    "Angled (90° Corner)",
    "Side-by-Side (Parallel)",
)


def default_multikinect_extrinsics(
    num_cams: int,
    placement: str = STUDIO_RIG_PLACEMENTS[0],
) -> list[CameraExtrinsics]:
    """Build clean default room extrinsics for uncalibrated multi-camera live previews (scales cleanly to ANY N cameras!)."""
    n = max(1, int(num_cams))
    exts: list[CameraExtrinsics] = [CameraExtrinsics.identity_kononect_world()]
    if n == 1:
        return exts
    p_low = str(placement or "").lower()
    if "auto" in p_low or "opposite" in p_low or "180" in p_low:
        # Cam 1 directly opposite across the room (~3.6 m); cameras 2..N-1 spaced evenly around the 360° room ring!
        exts.append(CameraExtrinsics.look_at((0.0, 0.0, 3.60), (0.0, 0.0, 1.80)))
        rem = n - 2
        if rem == 1:
            exts.append(CameraExtrinsics.look_at((1.80, 0.0, 1.80), (0.0, 0.0, 1.80)))
        elif rem == 2:
            exts.append(CameraExtrinsics.look_at((1.80, 0.0, 1.80), (0.0, 0.0, 1.80)))
            exts.append(CameraExtrinsics.look_at((-1.80, 0.0, 1.80), (0.0, 0.0, 1.80)))
        else:
            # Place extra cameras evenly on the left & right arcs around room center (0, 0, 1.80)
            for k in range(rem):
                ang = math.radians(360.0 * (k + 1) / float(rem + 2))
                if abs(math.sin(ang)) < 0.08:
                    ang += math.radians(22.0)
                cx = 1.85 * math.sin(ang)
                cz = 1.80 - 1.85 * math.cos(ang)
                exts.append(CameraExtrinsics.look_at((cx, 0.0, cz), (0.0, 0.0, 1.80)))
    elif "90" in p_low or "angled" in p_low or "corner" in p_low:
        step_deg = 90.0 if n <= 4 else (360.0 / float(n))
        for i in range(1, n):
            ang = math.radians(step_deg * i)
            cx = 1.80 * math.sin(ang)
            cz = 1.80 - 1.80 * math.cos(ang)
            exts.append(CameraExtrinsics.look_at((cx, 0.0, cz), (0.0, 0.0, 1.80)))
    else:
        for i in range(1, n):
            side = 1.0 if (i % 2 == 1) else -1.0
            rank = (i + 1) // 2
            exts.append(CameraExtrinsics.look_at((0.85 * side * rank, 0.0, 0.25), (0.0, 0.0, 2.00)))
    return exts

# Core-20 edges (17) + expressive 6-DoF feet (20..25) + ultra-detailed hands/chest/chin (26..33).
# Renderers guard `a < n_j and b < n_j`, so 20-joint, 26-joint, and 34-joint frames all draw cleanly!
STUDIO_CORE_SKELETON_EDGES: tuple[tuple[int, int], ...] = CORE20_SKELETON_EDGES
STUDIO_FEET_SKELETON_EDGES: tuple[tuple[int, int], ...] = FEET_EXTRA_EDGES
STUDIO_ULTRA_SKELETON_EDGES: tuple[tuple[int, int], ...] = ULTRA_EXTRA_EDGES
STUDIO_SKELETON_EDGES: tuple[tuple[int, int], ...] = WB34_SKELETON_EDGES
_LEFT_JOINTS = WB34_LEFT_JOINTS
_RIGHT_JOINTS = WB34_RIGHT_JOINTS


@dataclass
class StudioCameraView:
    """Per-camera live RGB-D snapshot & extrinsics for Kononect Studio multi-Kinect combined views."""

    cam_id: str
    rgb_bgr: np.ndarray | None
    depth_m: np.ndarray | None
    dcol: int = 0
    extrinsics: CameraExtrinsics | None = None
    intrinsics: CameraIntrinsics | None = None
    depth_intrinsics: CameraIntrinsics | None = None
    flip_depth_x: bool = False
    depth_is_kinect_ir: bool = True
    color_bgr: tuple[int, int, int] = (168, 220, 92)
    rgb_fps: float = 0.0
    depth_fps: float = 0.0
    rgb_lost: int = 0
    depth_lost: int = 0
    depth_clean: bool = True
    sync_tag: str = ""
    model_tag: str = ""
    ts: float = 0.0   # perf_counter() time of this picture; 0 = unknown, treated as current
    depth_ts: float = 0.0   # the same for its depth picture, which the Kinect takes at times of its own
    readout_s: float = 0.0  # s from the picture's first row to its last
    depth_readout_s: float = 0.0
    in_step_ms: float | None = None  # time between its depth and color pictures while the Kinect keeps them in step


def build_studio_camera_entries(
    found: dict[str, Any],
) -> tuple[list[tuple[str, list[str]]], str, list[str]]:
    """Build Studio camera dropdown entries with automatic Multi-Kinect & Mixed Kinect+Webcam detection.

    Enforces the Multikonnect minimum-1-Kinect rule:
      - When `>= 1` Kinect + `>= 1` PS3 Eye / USB Webcam are connected, offers a one-click Mixed Multikonnect entry
        combining ALL Kinects + ALL Webcams/PS3 Eyes (scales cleanly to arbitrary device counts!).
      - When `>= 2` Kinects are connected, offers `"All N Kinects (Multi-Kinect Auto-Sync...)"` (at index 0 when
        no auxiliary webcams are present, or right beside the Mixed entry when webcams are present).
      - Standalone USB Webcams / PS3 Eyes are clearly labeled as RGB Preview Only (pair with >= 1 Kinect for 3D!).
    """
    entries: list[tuple[str, list[str]]] = []
    diag_lines: list[str] = []
    hint_txt = ""

    kinects = list(found.get("kinects", []))
    ps3_eyes = list(found.get("ps3_eyes", []))
    webcams = list(found.get("webcams", []))
    ignored_webcams = list(found.get("ignored_webcams", []))
    ready_k_idxs: list[int] = []
    ready_k_buses: list[int] = []
    for idx, k in enumerate(kinects):
        st = str(k.get("status", "ready"))
        if st == "ready":
            ready_k_idxs.append(idx)
            if k.get("bus") is not None:
                ready_k_buses.append(int(k["bus"]))

    ps3_bus_counts: dict[int, int] = {}
    for p in ps3_eyes:
        pb = p.get("bus")
        if pb is not None:
            ps3_bus_counts[int(pb)] = ps3_bus_counts.get(int(pb), 0) + 1

    aux_specs: list[str] = []
    ps3_specs_by_idx: list[tuple[str, str]] = []
    for idx, p in enumerate(ps3_eyes):
        pb = p.get("bus")
        n_on_bus = ps3_bus_counts.get(int(pb), 1) if pb is not None else len(ps3_eyes)
        pw, ph, pfps = recommend_ps3_eye_mode(p, kinects, total_ps3_eyes_on_bus=n_on_bus)
        sp_p = f"ps3eye:{idx}:{pw}x{ph}@{pfps}"
        aux_specs.append(sp_p)
        ps3_specs_by_idx.append((sp_p, f"{pw}x{ph}@{pfps}"))
    for w in webcams:
        aux_specs.append(str(w["spec"]))

    multi_k_specs = [f"kinect:{idx}:rgbd:__PROF__" for idx in ready_k_idxs]
    hub_tag = ""
    if len(ready_k_idxs) >= 2:
        n_k = len(ready_k_idxs)
        bus_counts: dict[int, int] = {}
        for b in ready_k_buses:
            bus_counts[b] = bus_counts.get(b, 0) + 1
        max_shared = max(bus_counts.values()) if bus_counts else 1
        if max_shared >= 2:
            prof_rec, rdiv_rec = recommend_single_hub_profile(max_shared, kinect_model="1473", tdm_active=True)
            shared_bus = next((b for b, c in bus_counts.items() if c == max_shared), 0)
            hub_tag = f" · Hub {prof_rec}"
            multi_lbl = f"All {n_k} Kinects (Multi-Kinect Auto-Sync{hub_tag})"
            hint_txt = (
                f"Multi-Kinect autodetected ({n_k} Kinects on shared USB bus {shared_bus}) — "
                f"auto-selects `{prof_rec}` (rgb_div={rdiv_rec}) + fw_tdm sync for 0-loss combined depth & 3D cloud!"
            )
            diag_lines.append(
                f"[Multi-Kinect] AUTODETECTED {n_k} ready Kinects (shared bus={shared_bus}, max_per_bus={max_shared}) "
                f"-> recommended profile `{prof_rec}` (rgb_div={rdiv_rec}) + fw_tdm!"
            )
        else:
            multi_lbl = f"All {n_k} Kinects (Multi-Kinect Auto-Sync)"
            hint_txt = (
                f"Multi-Kinect autodetected ({n_k} Kinects on independent USB buses) — "
                f"full-speed fw_tdm sync + combined live depth & 3D point cloud ready!"
            )
            diag_lines.append(
                f"[Multi-Kinect] AUTODETECTED {n_k} ready Kinects on independent USB buses -> full-rate fw_tdm ready!"
            )
        entries.append((multi_lbl, multi_k_specs))

    # One-click Mixed Multikonnect entry whenever >= 1 Kinect AND >= 1 USB Webcam / PS3 Eye are connected!
    if len(ready_k_idxs) >= 1 and len(aux_specs) >= 1:
        n_k = len(ready_k_idxs)
        n_aux = len(aux_specs)
        n_tot = n_k + n_aux
        k_word = "Kinect" if n_k == 1 else "Kinects"
        aux_parts: list[str] = []
        if ps3_eyes:
            aux_parts.append(f"{len(ps3_eyes)} PS3 Eye" + ("" if len(ps3_eyes) == 1 else "s"))
        if webcams:
            aux_parts.append(f"{len(webcams)} Webcam" + ("" if len(webcams) == 1 else "s"))
        aux_desc = " + ".join(aux_parts)
        mix_lbl = f"Mixed Multikonnect: {n_k} {k_word} + {aux_desc} ({n_tot} Cams{hub_tag})"
        mix_specs = multi_k_specs + aux_specs
        # Put Mixed Multikonnect right at index 0 when 1 Kinect + webcams (or right after All N Kinects when 2+ Kinects!)
        if len(ready_k_idxs) == 1:
            entries.insert(0, (mix_lbl, mix_specs))
        else:
            entries.insert(1, (mix_lbl, mix_specs))
        diag_lines.append(
            f"[Multikonnect Mixed] Ready: {n_k} {k_word} + {aux_desc} = {n_tot} cameras (click 'Mix Cams' for custom subsets)!"
        )
        if not hint_txt:
            hint_txt = (
                f"Mixed Multikonnect ready ({n_k} {k_word} + {aux_desc}) — Kinect provides metric 3D depth scale, "
                f"auxiliary cameras auto-calibrate & boost 360° tracking!"
            )

    for idx, k in enumerate(kinects):
        st = str(k.get("status", "ready"))
        tag = "READY" if st == "ready" else st.upper()
        lbl = f"Xbox 360 Kinect #{idx} (bus {k.get('bus')}:{k.get('address')}) [{tag}]"
        entries.append((lbl, [f"kinect:{idx}:rgbd:__PROF__"]))
        diag_lines.append(
            f"[Kinect #{idx}] PID=0x{int(k.get('pid', 0x02AE)):04X} bus={k.get('bus')} addr={k.get('address')} "
            f"serial={k.get('serial') or 'n/a'} -> {tag}"
        )
        if st == "needs_winusb" and not hint_txt:
            hint_txt = "Kinect found, but needs WinUSB driver — open the Setup tab!"
        elif st == "busy" and not hint_txt:
            hint_txt = "Kinect is busy — close Amethyst / Kinect Studio / other apps."
        elif not hint_txt:
            hint_txt = "Kinect ready (Stock ISO & Modded BULK supported — add any USB webcams via Mix Cams!)"

    for idx, p in enumerate(ps3_eyes):
        sp_p, mode_lbl = ps3_specs_by_idx[idx]
        lbl = f"PS3 Eye #{idx} ({mode_lbl}, bus {p.get('bus')}) [RGB Preview — Pair w/ Kinect]"
        entries.append((lbl, [sp_p]))
        diag_lines.append(f"[PS3 Eye #{idx}] bus={p.get('bus')} addr={p.get('address')} mode={mode_lbl} -> READY (WinUSB RGB aux)")

    for w in webcams:
        wname = str(w.get("name") or f"USB Webcam #{w['device_index']}")
        lbl = f"{wname} ({w['width']}x{w['height']}@{w['fps']:.0f}) [RGB Preview — Pair w/ Kinect]"
        entries.append((lbl, [w["spec"]]))
        diag_lines.append(
            f"[Webcam #{w['device_index']}] {wname} {w['width']}x{w['height']}@{w['fps']:.0f}fps ({w['backend']}) -> READY (RGB aux)"
        )

    if ignored_webcams:
        ign_names = ", ".join(f"{iw.get('name', '?')} ({iw.get('reason', 'filtered')})" for iw in ignored_webcams[:5])
        diag_lines.append(f"[Auto-Ignored] {len(ignored_webcams)} built-in/virtual/duplicate DirectShow cam(s): {ign_names}")

    if len(ready_k_idxs) == 0 and aux_specs:
        hint_txt = (
            "RGB Webcam/PS3 Eye detected, but Multikonnect 3D tracking requires at least 1 Xbox 360 Kinect "
            "(metric depth anchor). Connect a Kinect to unlock mixed multi-camera tracking!"
        )

    if not entries:
        if found.get("kinect_aux_no_power"):
            hint_txt = "Kinect Motor (045E:02B0) seen, Camera missing -> plug in 12V wall power!"
            diag_lines.append(
                "[WARNING] KINECT_NO_12V_POWER: Xbox NUI Motor (045E:02B0) detected on 5V USB, "
                "but Xbox NUI Camera (045E:02AE) is NOT present! Plug in the external 12V wall power brick."
            )
        else:
            hint_txt = "No cameras found — plug in Kinect (12V + WinUSB) or open a .zip clip."
            diag_lines.append(
                "[INFO] 0 Kinects, 0 PS3 Eyes, 0 Webcams detected. Check 12V wall power + WinUSB driver in Zadig."
            )

    return entries, hint_txt, diag_lines


@dataclass(frozen=True)
class StudioSkeletonOverlay:
    """Lightweight 20/26/34-joint 2D + 3D skeleton snapshot for Kononect Studio viewport rendering.

    Defaults to `tracking_detail="feet"` (clean stock-SDK-like 20-joint core + 6 expressive foot
    triangle landmarks = 26 joints, zero visual clutter); `ultradetailed` (34 joints) is opt-in.
    """

    joints_3d: np.ndarray  # (N, 3) float32 in right-handed world (X right, Y up, Z forward) meters (N=20/26/34)
    joints_2d: np.ndarray  # (N, 2) float32 in (640, 480) pixel coordinates
    states: tuple[str, ...]  # N tracking states: VISIBLE / OCCLUDED / PREDICTED / UNSEEN
    active: bool = False
    torso_z: float = 0.0
    infer_ms: float = 0.0
    backend: str = ""
    fps: float = 0.0
    conf: np.ndarray | None = None
    tracking_detail: str = "feet"
    # True when left/right labels are exchanged: the single-Kinect tracker runs on the mirrored sensor image.
    lr_swapped: bool = False

    @property
    def visible_count(self) -> int:
        return sum(1 for s in self.states if s == "VISIBLE")


@dataclass(frozen=True)
class StudioCalibrationOverlay:
    """Lightweight immutable 360-degree turnaround calibration HUD state for viewport rendering."""

    active: bool = False
    sector_counts: tuple[int, ...] = (0,) * 12
    min_frames_per_sector: int = 2
    sectors_covered: int = 0
    total_sectors: int = 12
    current_sector: int = -1
    yaw_deg: float = 0.0
    progress_pct: float = 0.0
    ready_to_finalize: bool = False
    guidance: str = "Turn slowly in a circle"
    estimated_height_m: float = 0.0
    frames_used: int = 0


# ----------------------------------------------------------------------------
# Pure-NumPy / OpenCV Lookup Caches & Precomputed 3D Scene Geometry
# (Zero ML/JIT/SciPy deps — preserves STUDIO_LIGHTWEIGHT_PURITY_OK!)
# ----------------------------------------------------------------------------

_DEPTH_LUT_CV_CACHE: dict[int, np.ndarray] = {}
_DEPTH_LUT_U32_CACHE: dict[int, np.ndarray] = {}
_IR_RAY_1D_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}
_ALIGN_GRID_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray, int, int]] = {}
_TLS = threading.local()


def _tls_buf(key: str, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    """Thread-local reusable contiguous scratch buffer (zero per-frame heap churn, thread-safe)."""
    cache: dict[str, np.ndarray] | None = getattr(_TLS, "bufs", None)
    if cache is None:
        cache = {}
        _TLS.bufs = cache
    arr = cache.get(key)
    if arr is None or arr.shape != shape or arr.dtype != dtype:
        arr = np.empty(shape, dtype=dtype)
        cache[key] = arr
    return arr

_CLOUD_BG_BGR: tuple[int, int, int] = (24, 21, 18)
_CLOUD_BG_BGRA: tuple[int, int, int, int] = (24, 21, 18, 255)
_CLOUD_BG_U32 = np.uint32(24 | (21 << 8) | (18 << 16) | (255 << 24))
_CLOUD_FRUST_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1),
)
_CLOUD_AXIS_EDGES: tuple[tuple[int, tuple[int, int, int, int]], ...] = (
    (5, (70, 90, 240, 255)),
    (6, (90, 225, 120, 255)),
    (7, (240, 170, 70, 255)),
)


def _build_cloud_static_pts() -> np.ndarray:
    floor_y = -0.85
    pts: list[tuple[float, float, float]] = []
    # Wide 6.0 m x 6.0 m floor grid (0.5 m spacing) covering full opposite-facing multi-Kinect rooms!
    for gx in np.linspace(-3.0, 3.0, 13):
        pts.append((float(gx), floor_y, -0.5))
        pts.append((float(gx), floor_y, 5.5))
    for gz in np.linspace(-0.5, 5.5, 13):
        pts.append((-3.0, floor_y, float(gz)))
        pts.append((3.0, floor_y, float(gz)))
    pts.extend([
        (0.0, 0.0, 0.0),
        (-0.28, 0.21, 0.50),
        (0.28, 0.21, 0.50),
        (0.28, -0.21, 0.50),
        (-0.28, -0.21, 0.50),
        (0.35, 0.0, 0.0),
        (0.0, 0.35, 0.0),
        (0.0, 0.0, 0.45),
    ])
    return np.asarray(pts, dtype=np.float32)


_CLOUD_STATIC_PTS: np.ndarray = _build_cloud_static_pts()
_CLOUD_GRID_SEGS: int = 26  # first 52 vertices = 26 floor grid segments; last 8 = frustum + axes


def _get_depth_lut_cv(cmap: int) -> np.ndarray:
    """Cached `(256, 1, 3)` uint8 user colormap for `cv2.applyColorMap` (index 0 = dark hole `(20, 22, 28)`)."""
    key = int(cmap)
    lut = _DEPTH_LUT_CV_CACHE.get(key)
    if lut is None:
        arr = np.empty((256, 1, 3), dtype=np.uint8)
        arr[0, 0] = (20, 22, 28)
        ramp = np.rint(np.linspace(0.0, 255.0, 255)).astype(np.uint8).reshape(255, 1)
        arr[1:] = cv2.applyColorMap(ramp, key)
        _DEPTH_LUT_CV_CACHE[key] = arr
        lut = arr
    return lut


def _get_depth_lut_u32(cmap: int) -> np.ndarray:
    """Cached `(256,)` uint32 packed BGRA colormap for 3D point cloud depth-only splatting."""
    key = int(cmap)
    lut = _DEPTH_LUT_U32_CACHE.get(key)
    if lut is None:
        bgr = _get_depth_lut_cv(key).reshape(256, 3)
        bgra = np.empty((256, 4), dtype=np.uint8)
        bgra[:, :3] = bgr
        bgra[:, 3] = 255
        lut = bgra.view(np.uint32).ravel().copy()
        _DEPTH_LUT_U32_CACHE[key] = lut
    return lut


def _get_ir_ray_1d(dh: int, dw: int, stride: int, dcol: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached 1D normalized IR camera rays `(u_ray[sw], v_ray_down[sh])` eliminating per-frame `np.mgrid`."""
    key = (int(dh), int(dw), int(stride), int(dcol))
    hit = _IR_RAY_1D_CACHE.get(key)
    if hit is not None:
        return hit
    sh = (dh + stride - 1) // stride
    sw = (dw + stride - 1) // stride
    u_ir = np.arange(sw, dtype=np.float32) * (float(stride) * 640.0 / float(dw)) + 0.5 * float(dcol)
    v_ir = np.arange(sh, dtype=np.float32) * (float(stride) * 480.0 / float(dh))
    u_ray = np.ascontiguousarray((u_ir - float(CX_IR)) / float(FX_IR), dtype=np.float32)
    v_ray = np.ascontiguousarray((v_ir - float(CY_IR)) / float(FY_IR), dtype=np.float32)
    if len(_IR_RAY_1D_CACHE) >= 32:
        _IR_RAY_1D_CACHE.clear()
    _IR_RAY_1D_CACHE[key] = (u_ray, v_ray)
    return u_ray, v_ray


def _get_align_proj_grid(dh: int, dw: int, dcol: int, stride: int = 2) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Cached flattened pre-scaled IR->RGB stereo ray grids for alignment projection."""
    st = max(1, int(stride))
    key = (int(dh), int(dw), int(dcol), st)
    hit = _ALIGN_GRID_CACHE.get(key)
    if hit is not None:
        return hit
    u_ray, v_ray = _get_ir_ray_1d(dh, dw, st, dcol)
    sw = int(u_ray.shape[0])
    sh = int(v_ray.shape[0])
    fx_s = float(FX_RGB) * (float(sw) / 640.0)
    fy_s = float(FY_RGB) * (float(sh) / 480.0)
    u2_fx = np.ascontiguousarray(np.broadcast_to((u_ray * fx_s)[None, :], (sh, sw)).reshape(-1), dtype=np.float32)
    v2_fy = np.ascontiguousarray(np.broadcast_to((v_ray * fy_s)[:, None], (sh, sw)).reshape(-1), dtype=np.float32)
    if len(_ALIGN_GRID_CACHE) >= 24:
        _ALIGN_GRID_CACHE.clear()
    _ALIGN_GRID_CACHE[key] = (u2_fx, v2_fy, sw, sh)
    return u2_fx, v2_fy, sw, sh


def _fast_depth_colormap_bgr(
    depth_m: np.ndarray,
    *,
    cmap: int = cv2.COLORMAP_TURBO,
    z_min: float = 0.40,
    z_max: float = 4.50,
    out_w: int | None = None,
    out_h: int | None = None,
    dst: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """AVX2 OpenCV depth colorizer (~10-14x faster than Python-masked applyColorMap) + valid depth %."""
    d = depth_m if (depth_m.dtype == np.float32 and depth_m.flags.c_contiguous) else np.ascontiguousarray(depth_m, dtype=np.float32)
    dh, dw = d.shape[:2]
    resized_first = False
    if out_w is not None and out_h is not None and (out_w < dw or out_h < dh):
        d_work = _tls_buf("dep_dwork", (out_h, out_w), np.float32)
        cv2.resize(d, (out_w, out_h), dst=d_work, interpolation=cv2.INTER_NEAREST)
        resized_first = True
    else:
        d_work = d

    wh, ww = d_work.shape[:2]
    valid = _tls_buf("dep_valid", (wh, ww), np.uint8)
    cv2.inRange(d_work, 0.25, 6.5, dst=valid)
    valid_pct = 100.0 * float(cv2.countNonZero(valid)) / float(max(d_work.size, 1))
    span = max(float(z_max) - float(z_min), 0.1)
    tmp = _tls_buf("dep_tmp", (wh, ww), np.float32)
    cv2.min(d_work, float(z_max), dst=tmp)
    cv2.max(tmp, float(z_min), dst=tmp)
    u8 = _tls_buf("dep_u8", (wh, ww), np.uint8)
    cv2.convertScaleAbs(tmp, dst=u8, alpha=-254.0 / span, beta=float(z_max) * (254.0 / span) + 1.0)
    cv2.bitwise_and(u8, valid, dst=u8)

    lut_cv = _get_depth_lut_cv(cmap)
    need_up = (not resized_first) and (out_w is not None) and (out_h is not None) and (ww != out_w or wh != out_h)
    if need_up:
        assert out_w is not None and out_h is not None
        vis_small = _tls_buf("dep_vis_small", (wh, ww, 3), np.uint8)
        cv2.applyColorMap(u8, lut_cv, dst=vis_small)
        if dst is not None and dst.shape == (out_h, out_w, 3) and dst.dtype == np.uint8:
            cv2.resize(vis_small, (out_w, out_h), dst=dst, interpolation=cv2.INTER_NEAREST)
            return dst, valid_pct
        return cv2.resize(vis_small, (out_w, out_h), interpolation=cv2.INTER_NEAREST), valid_pct

    if dst is not None and dst.shape == (wh, ww, 3) and dst.dtype == np.uint8:
        cv2.applyColorMap(u8, lut_cv, dst=dst)
        return dst, valid_pct
    return cv2.applyColorMap(u8, lut_cv), valid_pct


def _joint_state_bgr(idx: int, state: str) -> tuple[int, int, int]:
    if state in ("OCCLUDED", "INFERRED"):
        return (65, 200, 255)  # Warm amber for occluded/inpainted joints
    if state == "PREDICTED":
        return (245, 205, 90)  # Sky cyan for Kalman-predicted joints
    if idx in _LEFT_JOINTS:
        return (175, 240, 105)  # Kononect mint-green (left side)
    if idx in _RIGHT_JOINTS:
        return (255, 195, 95)   # Crisp cool blue-cyan (right side)
    return (168, 213, 88)       # Spine / head mint


def draw_skeleton_2d_overlay(
    img_bgr: np.ndarray,
    skeleton: StudioSkeletonOverlay | None,
    *,
    mirror: bool = False,
    in_place: bool = False,
) -> np.ndarray:
    """Draw a high-contrast 20-joint 2D skeleton overlay onto RGB, Depth, or Alignment panes."""
    if skeleton is None or not skeleton.active:
        return img_bgr
    out = img_bgr if in_place else img_bgr.copy()
    ph, pw = out.shape[:2]
    sx = float(pw) / 640.0
    sy = float(ph) / 480.0
    j2 = skeleton.joints_2d
    j3 = skeleton.joints_3d
    st = skeleton.states
    det = getattr(skeleton, "tracking_detail", "feet")
    max_j = 20 if det == "basic" else (34 if det == "ultradetailed" else 26)
    n_draw = min(len(j2), max_j)

    pts: list[tuple[int, int] | None] = []
    for i in range(n_draw):
        if i < len(st) and st[i] == "UNSEEN":
            pts.append(None)
            continue
        if i < len(j3) and float(j3[i, 2]) <= 0.15:
            pts.append(None)
            continue
        u = float(j2[i, 0])
        v = float(j2[i, 1])
        if not (math.isfinite(u) and math.isfinite(v)):
            pts.append(None)
            continue
        if mirror:
            u = 639.0 - u
        px = int(round(u * sx))
        py = int(round(v * sy))
        if -40 <= px < pw + 40 and -40 <= py < ph + 40:
            pts.append((px, py))
        else:
            pts.append(None)

    # Lines of one color go to OpenCV together: a call per bone and joint took longer than everything else in a pane
    thick = 2 if pw >= 420 else 1
    rad = 4 if pw >= 420 else 3
    bones: dict[tuple[int, int, int], list[np.ndarray]] = {}
    for a, b in STUDIO_SKELETON_EDGES:
        if a < len(pts) and b < len(pts) and pts[a] is not None and pts[b] is not None:
            sa = st[a] if a < len(st) else "VISIBLE"
            sb = st[b] if b < len(st) else "VISIBLE"
            col = (65, 200, 255) if (sa != "VISIBLE" or sb != "VISIBLE") else _joint_state_bgr(b, sb)
            bones.setdefault(col, []).append(np.array((pts[a], pts[b]), dtype=np.int32))
    joints: dict[tuple[int, int, int], list[np.ndarray]] = {}
    for i, pt in enumerate(pts):
        if pt is not None:
            joints.setdefault(_joint_state_bgr(i, st[i] if i < len(st) else "VISIBLE"), []).append(np.array((pt, pt), dtype=np.int32))
    dark = (16, 20, 26)
    if bones:
        cv2.polylines(out, [q for group in bones.values() for q in group], False, dark, thick + 2, cv2.LINE_AA)
    for col, group in bones.items():
        cv2.polylines(out, group, False, col, thick, cv2.LINE_AA)
    if joints:                                                    # a thick line without length is a disc
        cv2.polylines(out, [q for group in joints.values() for q in group], False, dark, 2 * rad + 3, cv2.LINE_AA)
    for col, group in joints.items():
        cv2.polylines(out, group, False, col, 2 * rad + 1, cv2.LINE_AA)
    return out


def draw_skeleton_reprojected_2d(
    img_bgr: np.ndarray,
    skeleton: StudioSkeletonOverlay | None,
    extrinsics: CameraExtrinsics | None,
    intrinsics: CameraIntrinsics | None,
    *,
    mirror: bool = False,
    in_place: bool = False,
) -> np.ndarray:
    """Reproject a World 3D `StudioSkeletonOverlay` through any Kinect's `(extrinsics, intrinsics)` onto its 2D view."""
    if skeleton is None or not skeleton.active:
        return img_bgr
    if extrinsics is None or intrinsics is None:
        return draw_skeleton_2d_overlay(img_bgr, skeleton, mirror=mirror, in_place=in_place)
    j3 = np.asarray(skeleton.joints_3d, dtype=np.float32)
    if j3.ndim != 2 or j3.shape[1] != 3 or j3.shape[0] < 17:
        return img_bgr
    uv, zc = extrinsics.project_world(j3.astype(np.float64), intrinsics)
    sx_n = 640.0 / float(max(intrinsics.width, 1))
    sy_n = 480.0 / float(max(intrinsics.height, 1))
    j2 = np.empty((j3.shape[0], 2), dtype=np.float32)
    j2[:, 0] = uv[:, 0].astype(np.float32) * sx_n
    j2[:, 1] = uv[:, 1].astype(np.float32) * sy_n
    st_list = list(skeleton.states)
    for i in range(j3.shape[0]):
        if float(zc[i]) <= 0.15 or not (math.isfinite(float(j2[i, 0])) and math.isfinite(float(j2[i, 1]))):
            if i < len(st_list):
                st_list[i] = "UNSEEN"
            j2[i, 0] = float("nan")
            j2[i, 1] = float("nan")
    proj_ov = StudioSkeletonOverlay(
        joints_3d=j3,
        joints_2d=j2,
        states=tuple(st_list),
        active=skeleton.active,
        torso_z=skeleton.torso_z,
        infer_ms=skeleton.infer_ms,
        backend=skeleton.backend,
        fps=skeleton.fps,
        conf=skeleton.conf,
        tracking_detail=skeleton.tracking_detail,
        lr_swapped=skeleton.lr_swapped,
    )
    return draw_skeleton_2d_overlay(img_bgr, proj_ov, mirror=mirror, in_place=in_place)


def draw_calibration_overlay(
    img_bgr: np.ndarray,
    calibration: StudioCalibrationOverlay | None,
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Draw a crisp 12-sector circular yaw-progress ring & status banner for 360-degree body calibration."""
    if calibration is None or not calibration.active:
        return img_bgr
    out = img_bgr if in_place else img_bgr.copy()
    ph, pw = out.shape[:2]
    if ph < 96 or pw < 180:
        return out

    n_sec = max(1, min(12, int(calibration.total_sectors)))
    min_req = max(1, int(calibration.min_frames_per_sector))
    rad = max(24, min(42, int(min(pw, ph) * 0.11)))
    thick = max(5, rad // 6)
    pad_bg = rad + thick + 10
    cx = 12 + pad_bg
    cy = 34 + pad_bg

    # 1) 12-sector circular yaw-progress ring (top-left, clear of header & top-right histogram)
    if (cx + pad_bg < pw - 10) and (cy + pad_bg < ph - 58):
        x0 = max(0, cx - pad_bg)
        y0 = max(0, cy - pad_bg)
        x1 = min(pw, cx + pad_bg + 1)
        y1 = min(ph, cy + pad_bg + 1)
        sub = out[y0:y1, x0:x1]
        disc = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.circle(disc, (cx - x0, cy - y0), pad_bg - 1, 255, -1, cv2.LINE_AA)
        m = disc > 0
        sub[m] = np.clip(sub[m].astype(np.float32) * 0.28 + np.array((14.0, 18.0, 24.0), dtype=np.float32), 0, 255).astype(np.uint8)
        cv2.circle(out, (cx, cy), pad_bg - 1, (68, 86, 98), 1, cv2.LINE_AA)

        step_deg = 360.0 / float(n_sec)
        for k in range(n_sec):
            a0 = -90.0 + float(k) * step_deg + 4.5
            a1 = -90.0 + float(k + 1) * step_deg - 4.5
            cnt = int(calibration.sector_counts[k]) if k < len(calibration.sector_counts) else 0
            is_cov = cnt >= min_req
            is_cur = k == int(calibration.current_sector)
            if is_cov and is_cur:
                col = (165, 255, 145)
            elif is_cov:
                col = (168, 220, 92)
            elif cnt > 0:
                col = (75, 205, 255)
            elif is_cur:
                col = (255, 215, 105)
            else:
                col = (64, 74, 88)
            cv2.ellipse(out, (cx, cy), (rad, rad), 0.0, a0, a1, col, thick, cv2.LINE_AA)

        # Crisp dark radial dividers so all 12 sectors read as distinct wedges at any ring thickness
        r_in = max(4, rad - thick // 2 - 2)
        r_out = rad + thick // 2 + 2
        for k in range(n_sec):
            ang_d = math.radians(-90.0 + float(k) * step_deg)
            ca, sa = math.cos(ang_d), math.sin(ang_d)
            p0 = (int(round(cx + r_in * ca)), int(round(cy + r_in * sa)))
            p1 = (int(round(cx + r_out * ca)), int(round(cy + r_out * sa)))
            cv2.line(out, p0, p1, (18, 22, 28), 2, cv2.LINE_AA)

        yaw_f = float(calibration.yaw_deg)
        if int(calibration.current_sector) >= 0 and math.isfinite(yaw_f):
            ang_r = math.radians(-90.0 + yaw_f)
            nx = int(round(cx + (rad + thick // 2 + 4) * math.cos(ang_r)))
            ny = int(round(cy + (rad + thick // 2 + 4) * math.sin(ang_r)))
            cv2.circle(out, (nx, ny), 4, (248, 252, 255), -1, cv2.LINE_AA)

        pct_raw = float(calibration.progress_pct)
        pct_safe = float(min(100.0, max(0.0, pct_raw))) if math.isfinite(pct_raw) else 0.0
        pct_i = int(round(pct_safe))
        sec_cov = max(0, min(n_sec, int(calibration.sectors_covered)))

        pct_txt = f"{pct_i}%"
        sc_pct = 0.48 if rad >= 34 else 0.40
        (tw1, th1), _ = cv2.getTextSize(pct_txt, cv2.FONT_HERSHEY_SIMPLEX, sc_pct, 1)
        cv2.putText(out, pct_txt, (cx - tw1 // 2, cy + 2), cv2.FONT_HERSHEY_SIMPLEX, sc_pct, (245, 250, 255), 1, cv2.LINE_AA)

        cnt_txt = f"{sec_cov}/{n_sec}"
        sc_cnt = 0.34 if rad >= 34 else 0.30
        (tw2, _), _ = cv2.getTextSize(cnt_txt, cv2.FONT_HERSHEY_SIMPLEX, sc_cnt, 1)
        cv2.putText(out, cnt_txt, (cx - tw2 // 2, cy + th1 + 6), cv2.FONT_HERSHEY_SIMPLEX, sc_cnt, (168, 232, 130), 1, cv2.LINE_AA)

    # 2) Translucent status banner right above bottom pane footer (ASCII-safe for cv2.putText)
    by1 = ph - 28
    by0 = max(30, by1 - 26)
    bx0, bx1 = 8, pw - 8
    if by1 > by0 + 16 and bx1 > bx0 + 80:
        bsub = out[by0:by1, bx0:bx1]
        cv2.add(cv2.convertScaleAbs(bsub, alpha=0.26), (16, 26, 28, 0), dst=bsub)
        accent = (145, 245, 130) if calibration.ready_to_finalize else ((168, 220, 92) if calibration.current_sector >= 0 else (75, 200, 255))
        cv2.rectangle(out, (bx0, by0), (bx0 + 4, by1), accent, -1)
        cv2.rectangle(out, (bx0, by0), (bx1, by1), (72, 118, 108), 1)
        pct_raw_b = float(calibration.progress_pct)
        pct_i_b = int(round(min(100.0, max(0.0, pct_raw_b)))) if math.isfinite(pct_raw_b) else 0
        sec_cov_b = max(0, min(n_sec, int(calibration.sectors_covered)))
        est_h_f = float(calibration.estimated_height_m)
        if calibration.ready_to_finalize:
            msg = f"360 CALIBRATE: Complete! Saving ({sec_cov_b}/{n_sec} | {pct_i_b}%)"
        elif calibration.current_sector < 0 and calibration.guidance:
            g_ascii = calibration.guidance.encode("ascii", "ignore").decode("ascii").strip()
            msg = f"360 CALIBRATE: {g_ascii}"
        else:
            h_part = f" | ~{est_h_f:.2f}m" if (math.isfinite(est_h_f) and est_h_f >= 0.8) else ""
            msg = f"360 CALIBRATE: Turn slowly in a circle ({sec_cov_b}/{n_sec} | {pct_i_b}%{h_part})"
        f_sc = 0.41 if pw >= 500 else 0.35
        max_chars = max(24, int((bx1 - bx0 - 18) / (7.5 if f_sc >= 0.40 else 6.4)))
        cv2.putText(out, msg[:max_chars], (bx0 + 10, by1 - 8), cv2.FONT_HERSHEY_SIMPLEX, f_sc, (226, 248, 238), 1, cv2.LINE_AA)
    return out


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
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Draw a compact translucent live metric depth histogram sparkline in the top-right corner."""
    out = vis_bgr if in_place else vis_bgr.copy()
    h, w = out.shape[:2]
    box_w, box_h = min(168, w // 3), 56
    x0 = w - box_w - 8
    y0 = 32
    if x0 < 8 or y0 + box_h >= h - 22:
        return out

    d = depth_m[::4, ::4]
    valid = d[(d >= z_min) & (d <= z_max)]
    sub = out[y0 : y0 + box_h, x0 : x0 + box_w]
    cv2.add(cv2.convertScaleAbs(sub, alpha=0.35), (12, 14, 20, 0), dst=sub)
    cv2.rectangle(out, (x0, y0), (x0 + box_w, y0 + box_h), (70, 85, 105), 1)
    if valid.size > 0:
        bins = 32
        span = max(float(z_max) - float(z_min), 1e-4)
        bi_arr = np.clip(((valid - float(z_min)) * (float(bins) / span)).astype(np.int32), 0, bins - 1)
        hist = np.bincount(bi_arr, minlength=bins)
        peak = max(int(hist.max()), 1)
        bar_w = max(1, (box_w - 8) // bins)
        scale_h = float(box_h - 18) / float(peak)
        y_base = y0 + box_h - 14
        for bi in range(bins):
            cnt = int(hist[bi])
            if cnt > 0:
                bh = int(round(cnt * scale_h))
                if bh > 0:
                    bx0 = x0 + 4 + bi * bar_w
                    bx1 = min(x0 + box_w - 4, bx0 + max(1, bar_w - 1))
                    cv2.rectangle(out, (bx0, y_base - bh), (bx1, y_base), (168, 213, 88), -1)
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
    *,
    stride: int = 2,
    _dst: np.ndarray | None = None,
    _rgb_in_dst: bool = False,
) -> np.ndarray:
    """Project metric Kinect depth onto RGB using calibrated stereo extrinsics (`T_IR_TO_RGB` + `dcol`) for alignment QA."""
    use_dst = _dst is not None and _dst.shape == (out_h, out_w, 3) and _dst.dtype == np.uint8
    if rgb_bgr is None and depth_m is None:
        blank = _dst if use_dst else np.empty((out_h, out_w, 3), dtype=np.uint8)
        assert blank is not None
        blank.fill(24)
        cv2.putText(blank, "No RGB-D stream", (20, out_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 165, 185), 1, cv2.LINE_AA)
        return blank
    if rgb_bgr is None:
        assert depth_m is not None
        vis, _ = _fast_depth_colormap_bgr(depth_m, cmap=cmap, z_min=z_min, z_max=z_max, out_w=out_w, out_h=out_h, dst=_dst if use_dst else None)
        return vis
    if use_dst:
        assert _dst is not None
        rgb_rs = _dst
        if not _rgb_in_dst:
            cv2.resize(rgb_bgr, (out_w, out_h), dst=rgb_rs, interpolation=cv2.INTER_LINEAR)
    else:
        rgb_rs = cv2.resize(rgb_bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    if depth_m is None or depth_m.size == 0:
        return rgb_rs

    dh, dw = depth_m.shape[:2]
    st = max(1, int(stride))
    d_sub = np.ascontiguousarray(depth_m[::st, ::st], dtype=np.float32)
    u2_fx, v2_fy, sw, sh = _get_align_proj_grid(dh, dw, dcol, st)
    valid = _tls_buf("aln_valid", (sh, sw), np.uint8)
    cv2.inRange(d_sub, float(z_min), float(z_max), dst=valid)
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return rgb_rs

    # Compute stereo projection strictly on guaranteed-finite valid pixels (zero NaN/Inf warnings!)
    z_v = d_sub.ravel()[idx]
    tx_fx = float(T_IR_TO_RGB[0]) * float(FX_RGB) * (float(sw) / 640.0)
    ty_fy = float(T_IR_TO_RGB[1]) * float(FY_RGB) * (float(sh) / 480.0)
    tz = float(T_IR_TO_RGB[2])
    cx_s = float(CX_RGB) * (float(sw) / 640.0) + 0.5
    cy_s = float(CY_RGB) * (float(sh) / 480.0) + 0.5

    inv_zr = 1.0 / np.maximum(z_v + tz, 0.25)
    u_r = ((u2_fx[idx] * z_v + tx_fx) * inv_zr + cx_s).astype(np.int32)
    v_r = ((v2_fy[idx] * z_v + ty_fy) * inv_zr + cy_s).astype(np.int32)
    inb = (u_r >= 0) & (u_r < sw) & (v_r >= 0) & (v_r < sh)
    if not np.any(inb):
        return rgb_rs

    span = max(float(z_max) - float(z_min), 0.1)
    al_2d = _tls_buf("aln_u8", (sh, sw), np.uint8)
    al_2d.fill(0)
    z_u8 = np.clip((float(z_max) - z_v[inb]) * (254.0 / span) + 1.5, 1.0, 255.0).astype(np.uint8)
    al_2d.ravel()[v_r[inb] * sw + u_r[inb]] = z_u8

    dep_small = _tls_buf("aln_dep_small", (sh, sw, 3), np.uint8)
    cv2.applyColorMap(al_2d, _get_depth_lut_cv(cmap), dst=dep_small)
    dep_vis = _tls_buf("aln_dep_vis", (out_h, out_w, 3), np.uint8)
    cv2.resize(dep_small, (out_w, out_h), dst=dep_vis, interpolation=cv2.INTER_NEAREST)
    mask_u8 = _tls_buf("aln_mask_u8", (out_h, out_w), np.uint8)
    cv2.resize(al_2d, (out_w, out_h), dst=mask_u8, interpolation=cv2.INTER_NEAREST)
    mixed = _tls_buf("aln_mixed", (out_h, out_w, 3), np.uint8)
    a = float(alpha)
    cv2.addWeighted(rgb_rs, 1.0 - a, dep_vis, a, 0.0, dst=mixed)
    cv2.copyTo(mixed, mask_u8, rgb_rs)
    return rgb_rs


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
    skeleton: StudioSkeletonOverlay | None = None,
    mirror: bool = False,
    floor_level: tuple[np.ndarray, np.ndarray] | None = None,
    gaussian_splat_adapter: Any = None,
    cloud_render_mode: str = "point_cloud",
    persist_bg_splats: bool = True,
    frame_gen: int = 0,
    avatar: Any = None,
    avatar_pose: Any = None,
    _dst: np.ndarray | None = None,
) -> np.ndarray:
    """Fast pure-NumPy/OpenCV interactive 3D Point Cloud + optional 3D Skeleton renderer with floor grid & frustum."""
    # Render in thread-local 4-byte BGRA so fill, RGB lookup, and 3-px L-splat execute as scalar uint32 ops!
    canvas_bgra = _tls_buf("cloud_bgra", (out_h, out_w, 4), np.uint8)
    canvas_u32 = canvas_bgra.view(np.uint32).ravel()
    canvas_u32.fill(_CLOUD_BG_U32)

    target = np.array([0.0, -0.15, 2.05], dtype=np.float32)
    dist = float(np.clip(2.95 / max(zoom, 0.25), 0.7, 11.0))
    yr = math.radians(yaw_deg)
    pr = math.radians(np.clip(pitch_deg, -80.0, 80.0))
    cos_p = math.cos(pr)
    cam_pos = target + np.array(
        [
            dist * cos_p * math.sin(yr),
            dist * math.sin(pr),
            -dist * cos_p * math.cos(yr),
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
    # Wider 3D explorer virtual lens (~66 deg) so room corners and full depth FOV stay in frame!
    f_px = float(min(out_w, out_h)) * 0.78
    cx_o, cy_o = out_w * 0.5, out_h * 0.5

    r_cam = np.stack([right, up, fwd], axis=0)  # (3, 3) float32
    fl_R = np.asarray(floor_level[0], dtype=np.float32) if floor_level is not None else None
    fl_t = np.asarray(floor_level[1], dtype=np.float32) if floor_level is not None else None

    def project_small(pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cam_c = (pts_w - cam_pos[None, :]) @ r_cam.T
        zc = cam_c[:, 2]
        inv_z = np.where(zc > 0.12, f_px / np.maximum(zc, 0.12), 0.0)
        u = (cam_c[:, 0] * inv_z + cx_o).astype(np.int32)
        v = (-cam_c[:, 1] * inv_z + cy_o).astype(np.int32)
        return u, v, zc

    # 1 & 2) Vectorized single-pass projection of 3D floor grid (level at y=-0.85) + sensor frustum & XYZ axes
    f_off = _CLOUD_GRID_SEGS * 2
    su_g, sv_g, sz_g = project_small(_CLOUD_STATIC_PTS[:f_off])
    for si in range(_CLOUD_GRID_SEGS):
        i0 = si * 2
        i1 = i0 + 1
        if sz_g[i0] > 0.15 and sz_g[i1] > 0.15:
            cv2.line(
                canvas_bgra,
                (int(su_g[i0]), int(sv_g[i0])),
                (int(su_g[i1]), int(sv_g[i1])),
                (52, 46, 40, 255),
                1,
                cv2.LINE_AA,
            )
    frust_pts = _CLOUD_STATIC_PTS[f_off:]
    if fl_R is not None and fl_t is not None:
        frust_pts = (frust_pts @ fl_R.T) + fl_t[None, :]
    fu, fv, fz = project_small(frust_pts)
    for a, b in _CLOUD_FRUST_EDGES:
        if fz[a] > 0.12 and fz[b] > 0.12:
            cv2.line(canvas_bgra, (int(fu[a]), int(fv[a])), (int(fu[b]), int(fv[b])), (165, 130, 82, 255), 1, cv2.LINE_AA)
    for idx_ax, col_ax in _CLOUD_AXIS_EDGES:
        if fz[0] > 0.12 and fz[idx_ax] > 0.12:
            cv2.line(canvas_bgra, (int(fu[0]), int(fv[0])), (int(fu[idx_ax]), int(fv[idx_ax])), col_ax, 2, cv2.LINE_AA)

    # 3) Back-project and paint 3D scene (Live Chrono GPU 3D Gaussian Splats OR Classic CPU Point Cloud)
    n_pts = 0
    gs_stats = None
    if (
        depth_m is not None
        and depth_m.size > 0
        and cloud_render_mode == "gaussian_splat"
        and gaussian_splat_adapter is not None
        and getattr(gaussian_splat_adapter, "is_ready", False)
    ):
        single_vw = StudioCameraView(
            cam_id="primary",
            rgb_bgr=rgb_bgr,
            depth_m=depth_m,
            dcol=int(dcol),
            extrinsics=CameraExtrinsics.identity_kononect_world(),
            intrinsics=CameraIntrinsics.kinect_rgb_vga(),
            depth_intrinsics=CameraIntrinsics.kinect_depth_vga(),
            flip_depth_x=False,
            depth_is_kinect_ir=True,
        )
        p_box_1: tuple[np.ndarray, np.ndarray] | None = None
        if skeleton is not None and skeleton.active and skeleton.joints_3d is not None and skeleton.joints_3d.shape[0] >= 10:
            j3_s = np.asarray(skeleton.joints_3d[:20], dtype=np.float32)
            v_s = np.isfinite(j3_s).all(axis=1) & (j3_s[:, 2] > 0.25) & (j3_s[:, 2] < 6.0)
            if int(np.count_nonzero(v_s)) >= 4:
                jp = j3_s[v_s].copy()
                if mirror:
                    jp[:, 0] *= -1.0
                p_box_1 = (
                    np.min(jp, axis=0) - np.array([0.40, 0.22, 0.40], dtype=np.float32),
                    np.max(jp, axis=0) + np.array([0.40, 0.30, 0.40], dtype=np.float32),
                )
        gs_stats = gaussian_splat_adapter.render_views_into_bgra(
            frame_gen=frame_gen,
            views=[single_vw],
            canvas_bgra=canvas_bgra,
            cam_pos=cam_pos,
            right=right,
            up=up,
            fwd=fwd,
            f_px=f_px,
            cx_o=cx_o,
            cy_o=cy_o,
            z_min=z_min,
            z_max=z_max,
            stride=2 if (out_w >= 480) else 3,
            color_mode="rgb" if (rgb_bgr is not None and rgb_bgr.size > 0) else "depth",
            mirror_world_x=mirror,
            rig_calibrated=False,
            enable_mv_rgb=False,
            floor_level=floor_level,
            persist_background=bool(persist_bg_splats),
            enable_gap_fill=bool(persist_bg_splats),
            person_box=p_box_1,
        )
        if gs_stats is not None:
            n_pts = int(gs_stats.total_gaussians)

    if gs_stats is None and depth_m is not None and depth_m.size > 0:
        dh, dw = depth_m.shape[:2]
        st = max(1, int(stride))
        d_sub = np.ascontiguousarray(depth_m[::st, ::st], dtype=np.float32)
        u_ray, v_ray_dn = _get_ir_ray_1d(dh, dw, st, dcol)
        valid = (d_sub >= float(z_min)) & (d_sub <= float(z_max))
        vy, vx = np.nonzero(valid)
        if vy.size > 0:
            z = d_sub[vy, vx]
            x = u_ray[vx] * z
            y = -v_ray_dn[vy] * z
            if fl_R is not None and fl_t is not None:
                x_raw, y_raw, z_raw = x, y, z
                x = x_raw * float(fl_R[0, 0]) + y_raw * float(fl_R[0, 1]) + z_raw * float(fl_R[0, 2]) + float(fl_t[0])
                y = x_raw * float(fl_R[1, 0]) + y_raw * float(fl_R[1, 1]) + z_raw * float(fl_R[1, 2]) + float(fl_t[1])
                z_d = x_raw * float(fl_R[2, 0]) + y_raw * float(fl_R[2, 1]) + z_raw * float(fl_R[2, 2]) + float(fl_t[2])
            else:
                x_raw, y_raw, z_raw = x, y, z
                z_d = z

            r0, r1, r2 = float(right[0]), float(right[1]), float(right[2])
            u0, u1, u2 = float(up[0]), float(up[1]), float(up[2])
            f0, f1, f2 = float(fwd[0]), float(fwd[1]), float(fwd[2])
            cam_r = float(cam_pos[0]) * r0 + float(cam_pos[1]) * r1 + float(cam_pos[2]) * r2
            cam_u = float(cam_pos[0]) * u0 + float(cam_pos[1]) * u1 + float(cam_pos[2]) * u2
            cam_f = float(cam_pos[0]) * f0 + float(cam_pos[1]) * f1 + float(cam_pos[2]) * f2

            pz = x * f0 + y * f1 + z_d * f2 - cam_f
            xc = x * r0 + y * r1 + z_d * r2 - cam_r
            yc = x * u0 + y * u1 + z_d * u2 - cam_u
            inv_z = f_px / np.maximum(pz, 0.12)
            pu = (xc * inv_z + cx_o).astype(np.int32)
            pv = (-yc * inv_z + cy_o).astype(np.int32)

            inb = (pz > 0.15) & (pu >= 1) & (pu < out_w - 1) & (pv >= 1) & (pv < out_h - 1)
            if np.any(inb):
                pu_i = pu[inb]
                pv_i = pv[inb]
                pz_i = pz[inb]
                z_i = z_raw[inb]

                if rgb_bgr is not None and rgb_bgr.size > 0:
                    rh, rw = rgb_bgr.shape[:2]
                    x_i = x_raw[inb]
                    y_i = y_raw[inb]
                    inv_zr = 1.0 / np.maximum(z_i + float(T_IR_TO_RGB[2]), 0.25)
                    sx_r = float(rw) / 640.0
                    sy_r = float(rh) / 480.0
                    ur = np.clip(
                        (((x_i + float(T_IR_TO_RGB[0])) * (float(FX_RGB) * sx_r)) * inv_zr + (float(CX_RGB) * sx_r + 0.5)).astype(np.int32),
                        0,
                        rw - 1,
                    )
                    vr = np.clip(
                        (((-y_i + float(T_IR_TO_RGB[1])) * (float(FY_RGB) * sy_r)) * inv_zr + (float(CY_RGB) * sy_r + 0.5)).astype(np.int32),
                        0,
                        rh - 1,
                    )
                    rgb_bgra = _tls_buf("cloud_rgb_bgra", (rh, rw, 4), np.uint8)
                    cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2BGRA, dst=rgb_bgra)
                    rgb_u32 = rgb_bgra.view(np.uint32).ravel()
                    cols_u32 = rgb_u32[vr * rw + ur]
                else:
                    span = max(float(z_max) - float(z_min), 0.1)
                    idx_c = np.clip(((float(z_max) - z_i) * (254.0 / span) + 1.5).astype(np.int32), 1, 255)
                    cols_u32 = _get_depth_lut_u32(cmap)[idx_c]

                # O(N) integer uint16 Z-buffer splat (zero argsort, thread-local scratch, exact nearest-point occlusion!)
                zbuf = _tls_buf("cloud_zbuf_u16", (out_h * out_w,), np.uint16)
                zbuf.fill(65535)
                z_key = np.clip(pz_i * 5000.0, 0.0, 65534.0).astype(np.uint16)
                flat_idx = pv_i * out_w + pu_i
                np.minimum.at(zbuf, flat_idx, z_key)
                win0 = z_key == zbuf[flat_idx]
                w_idx = flat_idx[win0]
                w_col = cols_u32[win0]
                w_zk = z_key[win0]
                canvas_u32[w_idx] = w_col
                m_r = w_zk < zbuf[w_idx + 1]
                canvas_u32[w_idx[m_r] + 1] = w_col[m_r]
                m_d = w_zk < zbuf[w_idx + out_w]
                canvas_u32[w_idx[m_d] + out_w] = w_col[m_d]
                n_pts = int(flat_idx.size)

    # 4) Optional 3D avatar, or the 3D wireframe skeleton orbiting right inside the 3D point cloud (20/26/34 joints)!
    if avatar is not None and avatar_pose is not None and avatar_pose.active:
        avatar.draw_in_cloud(canvas_bgra, avatar_pose, cam_pos=cam_pos, r_cam=r_cam, f_px=f_px, cx_o=cx_o, cy_o=cy_o)
    elif skeleton is not None and skeleton.active and skeleton.joints_3d.ndim == 2 and skeleton.joints_3d.shape[1] == 3 and skeleton.joints_3d.shape[0] >= 20:
        det = getattr(skeleton, "tracking_detail", "feet")
        max_j = 20 if det == "basic" else (34 if det == "ultradetailed" else 26)
        n_j = min(int(skeleton.joints_3d.shape[0]), max_j)
        j3 = skeleton.joints_3d[:n_j].astype(np.float32).copy()
        if mirror:
            j3[:, 0] *= -1.0
        if fl_R is not None and fl_t is not None:
            j3 = (j3 @ fl_R.T) + fl_t[None, :]
        su, sv, sz = project_small(j3)
        st_s = skeleton.states
        valid_j = [
            ((i >= len(st_s) or st_s[i] != "UNSEEN") and float(j3[i, 2]) > 0.15 and float(sz[i]) > 0.12)
            for i in range(n_j)
        ]
        for a, b in STUDIO_SKELETON_EDGES:
            if a < n_j and b < n_j and valid_j[a] and valid_j[b]:
                pa = (int(su[a]), int(sv[a]))
                pb = (int(su[b]), int(sv[b]))
                sa = st_s[a] if a < len(st_s) else "VISIBLE"
                sb = st_s[b] if b < len(st_s) else "VISIBLE"
                occ = (sa != "VISIBLE" or sb != "VISIBLE")
                col = (65, 200, 255) if occ else _joint_state_bgr(b, sb)
                cv2.line(canvas_bgra, pa, pb, (12, 16, 22, 255), 5 if b < 20 else 3, cv2.LINE_AA)
                cv2.line(canvas_bgra, pa, pb, (*col, 255), 3 if b < 20 else 2, cv2.LINE_AA)
        for i in range(n_j):
            if valid_j[i]:
                pt = (int(su[i]), int(sv[i]))
                si = st_s[i] if i < len(st_s) else "VISIBLE"
                col = _joint_state_bgr(i, si)
                r_o = 6 if i < 20 else 4
                r_i = 4 if i < 20 else 3
                cv2.circle(canvas_bgra, pt, r_o, (12, 16, 22, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas_bgra, pt, r_i, (*col, 255), -1, cv2.LINE_AA)

    cv2.rectangle(canvas_bgra, (0, out_h - 24), (out_w, out_h), (20, 22, 28, 255), -1)
    if gs_stats is not None:
        footer = f"3D Gaussian Splats ({n_pts:,} splats, {gs_stats.total_ms:.1f}ms) | drag: orbit  wheel: zoom | yaw {yaw_deg:+.0f} pitch {pitch_deg:+.0f}"
        if out_w < 540:
            footer = f"3DGS {n_pts:,} ({gs_stats.total_ms:.1f}ms) | {yaw_deg:+.0f}/{pitch_deg:+.0f}"
    else:
        footer = f"3D Cloud ({n_pts:,} pts) | drag: orbit  wheel: zoom  2x: reset | yaw {yaw_deg:+.0f} pitch {pitch_deg:+.0f}"
        if out_w < 540:
            footer = f"{n_pts:,} pts | drag: orbit  wheel: zoom | {yaw_deg:+.0f}/{pitch_deg:+.0f}"
    cv2.putText(
        canvas_bgra,
        footer,
        (10, out_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (205, 220, 235, 255),
        1,
        cv2.LINE_AA,
    )
    if _dst is not None and _dst.shape == (out_h, out_w, 3) and _dst.dtype == np.uint8:
        cv2.cvtColor(canvas_bgra, cv2.COLOR_BGRA2BGR, dst=_dst)
        return _dst
    return cv2.cvtColor(canvas_bgra, cv2.COLOR_BGRA2BGR)


def render_combined_point_cloud_view(
    views: list[StudioCameraView] | tuple[StudioCameraView, ...],
    *,
    yaw_deg: float = -22.0,
    pitch_deg: float = 16.0,
    zoom: float = 1.0,
    out_w: int = 640,
    out_h: int = 400,
    z_min: float = 0.35,
    z_max: float = 4.50,
    cmap: int = cv2.COLORMAP_TURBO,
    stride: int = 4,
    color_mode: str = "rgb",
    skeleton: StudioSkeletonOverlay | None = None,
    mirror: bool = False,
    rig_calibrated: bool = True,
    floor_level: tuple[np.ndarray, np.ndarray] | None = None,
    gaussian_splat_adapter: Any = None,
    cloud_render_mode: str = "point_cloud",
    enable_mv_rgb_splats: bool = True,
    persist_bg_splats: bool = True,
    frame_gen: int = 0,
    avatar: Any = None,
    avatar_pose: Any = None,
    newest: Callable[[], tuple[Any, Any]] | None = None,
    _dst: np.ndarray | None = None,
) -> np.ndarray:
    """Fast O(N) Z-buffered interactive 3D combined multi-Kinect point cloud + frustums + fused 3D skeleton!"""
    canvas_bgra = _tls_buf("mcloud_bgra", (out_h, out_w, 4), np.uint8)
    canvas_u32 = canvas_bgra.view(np.uint32).ravel()
    canvas_u32.fill(_CLOUD_BG_U32)

    target = np.array([0.0, -0.12, 1.95], dtype=np.float32)
    dist = float(np.clip(3.45 / max(zoom, 0.25), 0.75, 13.0))
    yr = math.radians(yaw_deg)
    pr = math.radians(np.clip(pitch_deg, -80.0, 80.0))
    cos_p = math.cos(pr)
    cam_pos = target + np.array(
        [
            dist * cos_p * math.sin(yr),
            dist * math.sin(pr),
            -dist * cos_p * math.cos(yr),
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
    # Wide ~68 deg 3D explorer virtual lens so opposite-facing multi-Kinect rooms fit cleanly without FOV clipping!
    f_px = float(min(out_w, out_h)) * 0.74
    cx_o, cy_o = out_w * 0.5, out_h * 0.5
    r_cam = np.stack([right, up, fwd], axis=0)
    fl_R = np.asarray(floor_level[0], dtype=np.float32) if floor_level is not None else None
    fl_t = np.asarray(floor_level[1], dtype=np.float32) if floor_level is not None else None

    def project_small(pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cam_c = (pts_w - cam_pos[None, :]) @ r_cam.T
        zc = cam_c[:, 2]
        inv_z = np.where(zc > 0.12, f_px / np.maximum(zc, 0.12), 0.0)
        u = (cam_c[:, 0] * inv_z + cx_o).astype(np.int32)
        v = (-cam_c[:, 1] * inv_z + cy_o).astype(np.int32)
        return u, v, zc

    # 1) World floor grid
    su_all, sv_all, sz_all = project_small(_CLOUD_STATIC_PTS[: _CLOUD_GRID_SEGS * 2])
    for si in range(_CLOUD_GRID_SEGS):
        i0 = si * 2
        i1 = i0 + 1
        if sz_all[i0] > 0.15 and sz_all[i1] > 0.15:
            cv2.line(
                canvas_bgra,
                (int(su_all[i0]), int(sv_all[i0])),
                (int(su_all[i1]), int(sv_all[i1])),
                (52, 46, 40, 255),
                1,
                cv2.LINE_AA,
            )

    # 2) Per-Kinect 3D camera frustums in World coordinates (color-coded!)
    frust_local_cv = np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.24, -0.18, 0.42],
            [0.24, -0.18, 0.42],
            [0.24, 0.18, 0.42],
            [-0.24, 0.18, 0.42],
        ],
        dtype=np.float64,
    )
    for vi, vw in enumerate(views):
        col = vw.color_bgr if vw.color_bgr else get_camera_accent_color_bgr(vi)
        if vw.extrinsics is not None:
            pts_f = vw.extrinsics.cam_to_world(frust_local_cv).astype(np.float32)
        else:
            pts_f = np.column_stack([frust_local_cv[:, 0], -frust_local_cv[:, 1], frust_local_cv[:, 2]]).astype(np.float32)
        if mirror:
            pts_f[:, 0] *= -1.0
        if fl_R is not None and fl_t is not None:
            pts_f = (pts_f @ fl_R.T) + fl_t[None, :]
        fu, fv, fz = project_small(pts_f)
        for a, b in _CLOUD_FRUST_EDGES:
            if fz[a] > 0.12 and fz[b] > 0.12:
                cv2.line(canvas_bgra, (int(fu[a]), int(fv[a])), (int(fu[b]), int(fv[b])), (*col, 255), 2, cv2.LINE_AA)
        if fz[0] > 0.15 and 4 <= int(fu[0]) < out_w - 60 and 24 <= int(fv[0]) < out_h - 28:
            cv2.circle(canvas_bgra, (int(fu[0]), int(fv[0])), 4, (*col, 255), -1, cv2.LINE_AA)
            is_rgb_only = vw.depth_m is None or vw.depth_m.size == 0
            flbl = f"{vw.cam_id} (RGB)" if is_rgb_only else vw.cam_id
            cv2.putText(
                canvas_bgra,
                flbl,
                (int(fu[0]) + 7, int(fv[0]) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (*col, 255),
                1,
                cv2.LINE_AA,
            )

    # 3) Render unified multi-camera 3D scene: Live Chrono GPU 3D Gaussian Splats (default!) OR Classic CPU Point Cloud
    n_pts = 0
    active_cams = sum(1 for v in views if (v.depth_m is not None and v.depth_m.size > 0))
    gs_stats = None
    if (
        active_cams >= 1
        and cloud_render_mode == "gaussian_splat"
        and gaussian_splat_adapter is not None
        and getattr(gaussian_splat_adapter, "is_ready", False)
    ):
        gs_stride = 2 if active_cams <= 2 else 3
        p_box_m: tuple[np.ndarray, np.ndarray] | None = None
        if skeleton is not None and skeleton.active and skeleton.joints_3d is not None and skeleton.joints_3d.shape[0] >= 10:
            j3_s = np.asarray(skeleton.joints_3d[:20], dtype=np.float32)
            v_s = np.isfinite(j3_s).all(axis=1) & (j3_s[:, 2] > 0.25) & (j3_s[:, 2] < 6.0)
            if int(np.count_nonzero(v_s)) >= 4:
                jp = j3_s[v_s].copy()
                if mirror:
                    jp[:, 0] *= -1.0
                p_box_m = (
                    np.min(jp, axis=0) - np.array([0.42, 0.22, 0.42], dtype=np.float32),
                    np.max(jp, axis=0) + np.array([0.42, 0.30, 0.42], dtype=np.float32),
                )
        gs_stats = gaussian_splat_adapter.render_views_into_bgra(
            frame_gen=frame_gen,
            views=views,
            canvas_bgra=canvas_bgra,
            cam_pos=cam_pos,
            right=right,
            up=up,
            fwd=fwd,
            f_px=f_px,
            cx_o=cx_o,
            cy_o=cy_o,
            z_min=z_min,
            z_max=z_max,
            stride=gs_stride,
            color_mode=str(color_mode or "rgb").lower(),
            mirror_world_x=mirror,
            rig_calibrated=rig_calibrated,
            enable_mv_rgb=enable_mv_rgb_splats,
            floor_level=floor_level,
            persist_background=bool(persist_bg_splats),
            enable_gap_fill=bool(persist_bg_splats),
            person_box=p_box_m,
        )
        if gs_stats is not None:
            n_pts = int(gs_stats.total_gaussians)

    if gs_stats is None:
        zbuf = _tls_buf("mcloud_zbuf_u16", (out_h * out_w,), np.uint16)
        zbuf.fill(65535)
        active_cams = 0
        r0, r1, r2 = float(right[0]), float(right[1]), float(right[2])
        u0, u1, u2 = float(up[0]), float(up[1]), float(up[2])
        f0, f1, f2 = float(fwd[0]), float(fwd[1]), float(fwd[2])
        cam_r = float(cam_pos[0]) * r0 + float(cam_pos[1]) * r1 + float(cam_pos[2]) * r2
        cam_u = float(cam_pos[0]) * u0 + float(cam_pos[1]) * u1 + float(cam_pos[2]) * u2
        cam_f = float(cam_pos[0]) * f0 + float(cam_pos[1]) * f1 + float(cam_pos[2]) * f2
        depth_lut = _get_depth_lut_u32(cmap)
        span = max(float(z_max) - float(z_min), 0.1)
        cmode = str(color_mode or "rgb").lower()

        for vi, vw in enumerate(views):
            if vw.depth_m is None or vw.depth_m.size == 0:
                continue
            use_rgb = (cmode == "rgb") and (vw.rgb_bgr is not None) and (vw.rgb_bgr.size > 0)
            pts_w, cols_bgr = backproject_depth_to_world(
                vw.depth_m,
                vw.extrinsics,
                rgb_bgr=vw.rgb_bgr if use_rgb else None,
                depth_intrinsics=vw.depth_intrinsics,
                dcol=int(vw.dcol),
                flip_depth_x=bool(vw.flip_depth_x),
                depth_is_kinect_ir=bool(vw.depth_is_kinect_ir),
                z_min=z_min,
                z_max=z_max,
                stride=max(2, int(stride)),
                mirror_world_x=mirror,
            )
            if pts_w.shape[0] == 0:
                continue
            active_cams += 1
            if fl_R is not None and fl_t is not None:
                pts_disp = (pts_w @ fl_R.T) + fl_t[None, :]
            else:
                pts_disp = pts_w
            x = pts_disp[:, 0]
            y = pts_disp[:, 1]
            z = pts_disp[:, 2]
            pz = x * f0 + y * f1 + z * f2 - cam_f
            xc = x * r0 + y * r1 + z * r2 - cam_r
            yc = x * u0 + y * u1 + z * u2 - cam_u
            inv_z = f_px / np.maximum(pz, 0.12)
            pu = (xc * inv_z + cx_o).astype(np.int32)
            pv = (-yc * inv_z + cy_o).astype(np.int32)

            inb = (pz > 0.15) & (pu >= 1) & (pu < out_w - 1) & (pv >= 1) & (pv < out_h - 1)
            if not np.any(inb):
                continue
            pu_i = pu[inb]
            pv_i = pv[inb]
            pz_i = pz[inb]

            if cmode == "camera":
                cb = vw.color_bgr if vw.color_bgr else get_camera_accent_color_bgr(vi)
                # Shade per-camera accent color gently by distance for crisp 3D depth perception
                shade = np.clip(1.15 - 0.18 * pz_i, 0.45, 1.05).astype(np.float32)
                bgra_c = np.empty((pu_i.size, 4), dtype=np.uint8)
                bgra_c[:, 0] = np.clip(float(cb[0]) * shade, 0, 255).astype(np.uint8)
                bgra_c[:, 1] = np.clip(float(cb[1]) * shade, 0, 255).astype(np.uint8)
                bgra_c[:, 2] = np.clip(float(cb[2]) * shade, 0, 255).astype(np.uint8)
                bgra_c[:, 3] = 255
                cols_u32 = bgra_c.view(np.uint32).ravel()
            elif use_rgb and cols_bgr is not None and cols_bgr.shape[0] == pts_w.shape[0]:
                c_in = cols_bgr[inb]
                bgra_c = np.empty((c_in.shape[0], 4), dtype=np.uint8)
                bgra_c[:, :3] = c_in
                bgra_c[:, 3] = 255
                cols_u32 = bgra_c.view(np.uint32).ravel()
            else:
                d_dist = np.linalg.norm(pts_w[inb], axis=1)
                idx_c = np.clip(((float(z_max) - d_dist) * (254.0 / span) + 1.5).astype(np.int32), 1, 255)
                cols_u32 = depth_lut[idx_c]

            z_key = np.clip(pz_i * 5000.0, 0.0, 65534.0).astype(np.uint16)
            flat_idx = pv_i * out_w + pu_i
            np.minimum.at(zbuf, flat_idx, z_key)
            win0 = z_key == zbuf[flat_idx]
            w_idx = flat_idx[win0]
            w_col = cols_u32[win0]
            w_zk = z_key[win0]
            canvas_u32[w_idx] = w_col
            m_r = w_zk < zbuf[w_idx + 1]
            canvas_u32[w_idx[m_r] + 1] = w_col[m_r]
            m_d = w_zk < zbuf[w_idx + out_w]
            canvas_u32[w_idx[m_d] + out_w] = w_col[m_d]
            n_pts += int(flat_idx.size)

    # 4) Avatar, or the fused 3D skeleton, orbiting right inside the combined multi-Kinect cloud!
    if newest is not None and skeleton is not None:
        late_skeleton, late_pose = newest()                       # drawing the cloud took a while
        skeleton, avatar_pose = late_skeleton or skeleton, late_pose or avatar_pose
    if avatar is not None and avatar_pose is not None and avatar_pose.active:
        avatar.draw_in_cloud(canvas_bgra, avatar_pose, cam_pos=cam_pos, r_cam=r_cam, f_px=f_px, cx_o=cx_o, cy_o=cy_o)
    elif skeleton is not None and skeleton.active and skeleton.joints_3d.ndim == 2 and skeleton.joints_3d.shape[1] == 3 and skeleton.joints_3d.shape[0] >= 20:
        det = getattr(skeleton, "tracking_detail", "feet")
        max_j = 20 if det == "basic" else (34 if det == "ultradetailed" else 26)
        n_j = min(int(skeleton.joints_3d.shape[0]), max_j)
        j3 = skeleton.joints_3d[:n_j].astype(np.float32).copy()
        if mirror:
            j3[:, 0] *= -1.0
        if fl_R is not None and fl_t is not None:
            j3 = (j3 @ fl_R.T) + fl_t[None, :]
        su, sv, sz = project_small(j3)
        st_s = skeleton.states
        valid_j = [
            ((i >= len(st_s) or st_s[i] != "UNSEEN") and float(np.linalg.norm(j3[i])) > 0.15 and float(sz[i]) > 0.12)
            for i in range(n_j)
        ]
        for a, b in STUDIO_SKELETON_EDGES:
            if a < n_j and b < n_j and valid_j[a] and valid_j[b]:
                pa = (int(su[a]), int(sv[a]))
                pb = (int(su[b]), int(sv[b]))
                sa = st_s[a] if a < len(st_s) else "VISIBLE"
                sb = st_s[b] if b < len(st_s) else "VISIBLE"
                occ = (sa != "VISIBLE" or sb != "VISIBLE")
                col_e = (65, 200, 255) if occ else _joint_state_bgr(b, sb)
                cv2.line(canvas_bgra, pa, pb, (12, 16, 22, 255), 5 if b < 20 else 3, cv2.LINE_AA)
                cv2.line(canvas_bgra, pa, pb, (*col_e, 255), 3 if b < 20 else 2, cv2.LINE_AA)
        for i in range(n_j):
            if valid_j[i]:
                pt = (int(su[i]), int(sv[i]))
                si = st_s[i] if i < len(st_s) else "VISIBLE"
                col_j = _joint_state_bgr(i, si)
                cv2.circle(canvas_bgra, pt, 6 if i < 20 else 4, (12, 16, 22, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas_bgra, pt, 4 if i < 20 else 3, (*col_j, 255), -1, cv2.LINE_AA)

    # Legend chips in top-right corner when 2+ cameras are combined
    if len(views) >= 2 and out_w >= 340:
        lx = out_w - 10
        ly = 42
        for vi in range(len(views) - 1, -1, -1):
            vw = views[vi]
            col_c = vw.color_bgr if vw.color_bgr else get_camera_accent_color_bgr(vi)
            chip_txt = f"{vw.cam_id}"
            (tw, _), _ = cv2.getTextSize(chip_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            cw = tw + 18
            lx -= cw
            if lx < 12:
                break
            cv2.rectangle(canvas_bgra, (lx, ly - 11), (lx + cw - 4, ly + 4), (24, 28, 36, 255), -1)
            cv2.circle(canvas_bgra, (lx + 6, ly - 3), 3, (*col_c, 255), -1, cv2.LINE_AA)
            cv2.putText(canvas_bgra, chip_txt, (lx + 12, ly + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 238, 248, 255), 1, cv2.LINE_AA)

    cv2.rectangle(canvas_bgra, (0, out_h - 24), (out_w, out_h), (20, 22, 28, 255), -1)
    cal_tag = "ALIGNED" if rig_calibrated else "AUTO-ALIGNING"
    fl_tag = " | FLOOR LVL" if fl_R is not None else ""
    n_rgb_aux = sum(1 for v in views if (v.depth_m is None or v.depth_m.size == 0))
    if n_rgb_aux > 0:
        cam_desc = f"{active_cams} Depth + {n_rgb_aux} RGB = {len(views)} Cams"
    else:
        cam_desc = f"{active_cams}/{len(views)} Kinects"
    if gs_stats is not None:
        extras = []
        if getattr(gs_stats, "persistent_bg_gaussians", 0) > 0:
            extras.append(f"+{gs_stats.persistent_bg_gaussians:,} BG")
        if gs_stats.multiview_rgb_gaussians > 0:
            extras.append(f"+{gs_stats.multiview_rgb_gaussians:,} RGB")
        mv_part = f" ({', '.join(extras)})" if extras else ""
        footer = f"3D Gaussian Splats: {n_pts:,}{mv_part} ({cam_desc}) | {cal_tag}{fl_tag} | {gs_stats.total_ms:.1f}ms | {yaw_deg:+.0f}/{pitch_deg:+.0f}"
        if out_w < 620:
            footer = f"3DGS {n_pts:,}{mv_part} ({gs_stats.total_ms:.1f}ms) | {yaw_deg:+.0f}/{pitch_deg:+.0f}"
    else:
        footer = f"Combined 3D Cloud: {n_pts:,} pts ({cam_desc}) | {cal_tag}{fl_tag} | {yaw_deg:+.0f}/{pitch_deg:+.0f}"
        if out_w < 620:
            footer = f"{n_pts:,} pts ({len(views)} cams) | {'ALN' if rig_calibrated else 'AUTO'}{fl_tag} | {yaw_deg:+.0f}/{pitch_deg:+.0f}"
    cv2.putText(
        canvas_bgra,
        footer,
        (10, out_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (205, 225, 238, 255),
        1,
        cv2.LINE_AA,
    )
    if _dst is not None and _dst.shape == (out_h, out_w, 3) and _dst.dtype == np.uint8:
        cv2.cvtColor(canvas_bgra, cv2.COLOR_BGRA2BGR, dst=_dst)
        return _dst
    return cv2.cvtColor(canvas_bgra, cv2.COLOR_BGRA2BGR)


def export_combined_point_cloud_ply(
    out_path: str | Path,
    views: list[StudioCameraView] | tuple[StudioCameraView, ...],
    *,
    z_min: float = 0.30,
    z_max: float = 5.00,
    stride: int = 2,
    binary: bool = False,
) -> int:
    """Export a merged multi-Kinect colored `.ply` 3D point cloud in unified World meters."""
    all_pts: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    for vi, vw in enumerate(views):
        if vw.depth_m is None or vw.depth_m.size == 0:
            continue
        pts_w, cols_bgr = backproject_depth_to_world(
            vw.depth_m,
            vw.extrinsics,
            rgb_bgr=vw.rgb_bgr,
            depth_intrinsics=vw.depth_intrinsics,
            dcol=int(vw.dcol),
            flip_depth_x=bool(vw.flip_depth_x),
            depth_is_kinect_ir=bool(vw.depth_is_kinect_ir),
            z_min=z_min,
            z_max=z_max,
            stride=stride,
        )
        if pts_w.shape[0] == 0:
            continue
        all_pts.append(pts_w)
        if cols_bgr is not None and cols_bgr.shape[0] == pts_w.shape[0]:
            all_rgb.append(cols_bgr[:, ::-1])  # BGR -> RGB
        else:
            cb = vw.color_bgr if vw.color_bgr else get_camera_accent_color_bgr(vi)
            all_rgb.append(np.tile(np.array([cb[2], cb[1], cb[0]], dtype=np.uint8), (pts_w.shape[0], 1)))

    fmt_tag = "binary_little_endian 1.0" if binary else "ascii 1.0"
    if not all_pts:
        Path(out_path).write_bytes(f"ply\nformat {fmt_tag}\nelement vertex 0\nend_header\n".encode("ascii"))
        return 0

    pts = np.vstack(all_pts).astype(np.float32, copy=False)
    rgb = np.vstack(all_rgb).astype(np.uint8, copy=False)
    n = int(pts.shape[0])
    hdr = (
        "ply\n"
        f"format {fmt_tag}\n"
        f"comment Exported by Kononect Studio Multi-Kinect ({len(all_pts)} cameras)\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    if binary:
        ply_dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        verts = np.empty(n, dtype=ply_dt)
        verts["x"] = pts[:, 0]
        verts["y"] = pts[:, 1]
        verts["z"] = pts[:, 2]
        verts["red"] = rgb[:, 0]
        verts["green"] = rgb[:, 1]
        verts["blue"] = rgb[:, 2]
        with open(out_path, "wb") as fp:
            fp.write(hdr.encode("ascii"))
            verts.tofile(fp)
    else:
        fmt_row = "%.4f %.4f %.4f %d %d %d\n".__mod__
        rows = map(
            fmt_row,
            zip(
                pts[:, 0].tolist(),
                pts[:, 1].tolist(),
                pts[:, 2].tolist(),
                rgb[:, 0].tolist(),
                rgb[:, 1].tolist(),
                rgb[:, 2].tolist(),
            ),
        )
        with open(out_path, "w", encoding="ascii", newline="\n") as fp:
            fp.write(hdr)
            fp.writelines(rows)
    return n


def export_point_cloud_ply(
    out_path: str | Path,
    depth_m: np.ndarray,
    rgb_bgr: np.ndarray | None = None,
    *,
    z_min: float = 0.30,
    z_max: float = 5.00,
    dcol: int = 0,
    stride: int = 2,
    binary: bool = False,
) -> int:
    """Export a colored `.ply` 3D point cloud (fast ASCII or zero-loop binary little-endian; MeshLab/Blender/CloudCompare)."""
    dh, dw = depth_m.shape[:2]
    st = max(1, int(stride))
    d_sub = np.ascontiguousarray(depth_m[::st, ::st], dtype=np.float32)
    u_ray, v_ray_dn = _get_ir_ray_1d(dh, dw, st, dcol)
    valid = (d_sub >= float(z_min)) & (d_sub <= float(z_max))
    vy, vx = np.nonzero(valid)
    fmt_tag = "binary_little_endian 1.0" if binary else "ascii 1.0"
    if vy.size == 0:
        Path(out_path).write_bytes(f"ply\nformat {fmt_tag}\nelement vertex 0\nend_header\n".encode("ascii"))
        return 0

    z = d_sub[vy, vx]
    x = u_ray[vx] * z
    y = -v_ray_dn[vy] * z
    if rgb_bgr is not None and rgb_bgr.size > 0:
        rh, rw = rgb_bgr.shape[:2]
        inv_zr = 1.0 / np.maximum(z + float(T_IR_TO_RGB[2]), 0.25)
        sx_r = float(rw) / 640.0
        sy_r = float(rh) / 480.0
        ur = np.clip(
            (((x + float(T_IR_TO_RGB[0])) * (float(FX_RGB) * sx_r)) * inv_zr + (float(CX_RGB) * sx_r + 0.5)).astype(np.int32),
            0,
            rw - 1,
        )
        vr = np.clip(
            (((-y + float(T_IR_TO_RGB[1])) * (float(FY_RGB) * sy_r)) * inv_zr + (float(CY_RGB) * sy_r + 0.5)).astype(np.int32),
            0,
            rh - 1,
        )
        bgr = rgb_bgr[vr, ur]
        r_c, g_c, b_c = bgr[:, 2], bgr[:, 1], bgr[:, 0]
    else:
        r_c = g_c = b_c = np.full(z.shape, 200, dtype=np.uint8)

    n = int(z.size)
    hdr = (
        "ply\n"
        f"format {fmt_tag}\n"
        "comment Exported by Kononect Studio (phystools/kononect)\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    if binary:
        ply_dt = np.dtype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
        )
        verts = np.empty(n, dtype=ply_dt)
        verts["x"] = x
        verts["y"] = y
        verts["z"] = z
        verts["red"] = r_c
        verts["green"] = g_c
        verts["blue"] = b_c
        with open(out_path, "wb") as fp:
            fp.write(hdr.encode("ascii"))
            verts.tofile(fp)
    else:
        fmt_row = "%.4f %.4f %.4f %d %d %d\n".__mod__
        rows = map(fmt_row, zip(x.tolist(), y.tolist(), z.tolist(), r_c.tolist(), g_c.tolist(), b_c.tolist()))
        with open(out_path, "w", encoding="ascii", newline="\n") as fp:
            fp.write(hdr)
            fp.writelines(rows)
    return n


def _avatar_rest_pose() -> Any:
    from .avatar_video import AvatarPose

    j = np.zeros((20, 3), dtype=np.float32)
    j[:, 2] = 2.0
    return AvatarPose(t=0.0, joints=j, states=("UNSEEN",) * 18 + ("VISIBLE",) * 2)


def _stamp_pane_header(
    img: np.ndarray,
    title: str,
    accent_bgr: tuple[int, int, int] = (168, 213, 88),
    *,
    in_place: bool = False,
) -> np.ndarray:
    out = img if in_place else img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (28, 25, 22), -1)
    cv2.rectangle(out, (0, 0), (4, 28), accent_bgr, -1)
    cv2.putText(out, title, (12, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (238, 244, 250), 1, cv2.LINE_AA)
    return out


def _draw_error_banner(out: np.ndarray, error_banner: str) -> None:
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


_STRIP_POOL: list[ThreadPoolExecutor] = []


def _strip_pool() -> ThreadPoolExecutor:
    """One thread that draws the cameras' pictures while another one draws the 3D view."""
    if not _STRIP_POOL:
        _STRIP_POOL.append(ThreadPoolExecutor(1, "StudioStrip"))
    return _STRIP_POOL[0]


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
    skeleton: StudioSkeletonOverlay | None = None,
    skel_status: str = "",
    calibration: StudioCalibrationOverlay | None = None,
    canvas_w: int = 960,
    canvas_h: int = 680,
    out_buf: np.ndarray | None = None,
    multi_views: list[StudioCameraView] | tuple[StudioCameraView, ...] | None = None,
    cloud_color_mode: str = "rgb",
    rig_calibrated: bool = True,
    floor_level: tuple[np.ndarray, np.ndarray] | None = None,
    gaussian_splat_adapter: Any = None,
    cloud_render_mode: str = "point_cloud",
    enable_mv_rgb_splats: bool = True,
    persist_bg_splats: bool = True,
    frame_gen: int = 0,
    avatar: Any = None,
    avatar_pose: Any = None,
    newest: Callable[[], tuple[Any, Any]] | None = None,
    avatar_background: Any = None,
    avatar_out_size: tuple[int, int] = (1920, 1080),
    avatar_time_s: float = 0.0,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Compose the active Kononect Studio viewport image + pane hit-boxes (`rgb`, `depth`, `cloud`, `align`).

    Pass a preallocated contiguous `(canvas_h, canvas_w, 3)` uint8 `out_buf` to render all panes directly into
    the destination buffer with zero per-frame full-canvas heap allocations!
    When `multi_views` has `>= 2` views (or a Multi-Kinect layout is active), renders combined live depth
    streams and a unified multi-Kinect 3D point cloud with per-camera frustums and reprojected 3D skeleton!
    `avatar` is an `avatar_video.AvatarPreview`; with an `avatar_pose` it replaces the wireframe in 3D panes.
    `newest` returns the current skeleton and avatar pose. It is asked right before they are drawn, after the slow parts.
    """
    if newest is not None and layout == STUDIO_LAYOUTS[8]:
        avatar_pose = newest()[1] or avatar_pose
    if layout == STUDIO_LAYOUTS[8]:
        out_a = out_buf if (out_buf is not None and out_buf.shape == (canvas_h, canvas_w, 3)) else np.empty((canvas_h, canvas_w, 3), np.uint8)
        if avatar is not None and avatar_background is not None:
            avatar.render_scene_into(out_a, avatar_pose, avatar_background, out_size=avatar_out_size, t=avatar_time_s)
            hint = "" if (avatar_pose is not None and avatar_pose.active) else (skel_status or "Waiting for a tracked person")
        else:
            out_a.fill(26)
            hint = "Load an avatar in the '3D Avatar' card"
        if hint:
            cv2.putText(out_a, hint[:70], (20, canvas_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (12, 16, 22), 4, cv2.LINE_AA)
            cv2.putText(out_a, hint[:70], (20, canvas_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 238, 248), 1, cv2.LINE_AA)
        if error_banner:
            _draw_error_banner(out_a, error_banner)
        return out_a, {"cloud": (0, 0, canvas_w, canvas_h)}  # "cloud" panes accept orbit and zoom
    is_multi_layout = layout in (STUDIO_LAYOUTS[6], STUDIO_LAYOUTS[7])
    active_views: list[StudioCameraView] = list(multi_views) if (multi_views is not None and len(multi_views) > 0) else []
    if is_multi_layout and not active_views:
        active_views = [
            StudioCameraView(
                cam_id=cam_label or "kinect0",
                rgb_bgr=rgb_bgr,
                depth_m=depth_m,
                dcol=dcol,
                extrinsics=CameraExtrinsics.identity_kononect_world(),
                intrinsics=CameraIntrinsics.kinect_rgb_vga(),
                depth_intrinsics=CameraIntrinsics.kinect_depth_vga(),
                color_bgr=MULTIKINECT_CAM_COLORS_BGR[0],
            )
        ]
    has_multi = len(active_views) >= 2

    # Only prepare/flip streams actually consumed by the active layout!
    need_rgb = layout != STUDIO_LAYOUTS[5]
    need_depth = layout != STUDIO_LAYOUTS[4]
    if need_rgb and rgb_bgr is not None:
        if mirror:
            r_in = _tls_buf("compose_rgb_flip", rgb_bgr.shape, rgb_bgr.dtype)
            cv2.flip(rgb_bgr, 1, dst=r_in)
        else:
            r_in = rgb_bgr
    else:
        r_in = None
    d_in = (depth_m[:, ::-1] if mirror else depth_m) if (need_depth and depth_m is not None) else None
    rects: dict[str, tuple[int, int, int, int]] = {}
    skel_on = skeleton is not None and skeleton.active
    if skel_on:
        assert skeleton is not None
        vis_c = skeleton.visible_count
        sk_tag = f"  |  SKELETON {vis_c}/20" if vis_c > 0 else "  |  SKELETON 2D-RAY"
    elif skel_status:
        sk_tag = f"  |  SKEL: {skel_status[:26]}"
    else:
        sk_tag = ""

    def _acquire_out(oh: int, ow: int) -> np.ndarray:
        if (
            out_buf is not None
            and out_buf.shape == (oh, ow, 3)
            and out_buf.dtype == np.uint8
            and out_buf.flags.c_contiguous
        ):
            return out_buf
        return np.empty((oh, ow, 3), dtype=np.uint8)

    def _render_view_depth_tile(dst: np.ndarray, vw: StudioCameraView, idx_v: int) -> None:
        ph, pw = dst.shape[:2]
        col = vw.color_bgr if vw.color_bgr else get_camera_accent_color_bgr(idx_v)
        dm = vw.depth_m[:, ::-1] if (mirror and vw.depth_m is not None) else vw.depth_m
        if dm is not None and dm.size > 0:
            _, pct = _fast_depth_colormap_bgr(dm, cmap=cmap, z_min=z_min, z_max=z_max, out_w=pw, out_h=ph, dst=dst)
            if skel_on:
                draw_skeleton_reprojected_2d(
                    dst, skeleton, vw.extrinsics, vw.depth_intrinsics or vw.intrinsics, mirror=mirror, in_place=True
                )
            if show_hist and pw >= 260 and ph >= 140:
                render_depth_histogram_overlay(dst, dm, z_min=z_min, z_max=z_max, in_place=True)
            ch, cw = dm.shape[0] // 2, dm.shape[1] // 2
            patch = dm[max(0, ch - 3) : ch + 4, max(0, cw - 3) : cw + 4]
            p_ok = patch[(patch >= 0.25) & (patch <= 6.5)]
            cz = float(np.median(p_ok)) if p_ok.size > 0 else 0.0
            cv2.rectangle(dst, (0, ph - 22), (pw, ph), (20, 22, 28), -1)
            cz_txt = f"{cz:.2f}m" if cz > 0.15 else "---"
            fps_s = f" | {vw.depth_fps:.0f}Hz" if vw.depth_fps > 0.5 else ""
            tdm_s = f" | {vw.sync_tag}" if vw.sync_tag else ""
            cv2.putText(
                dst,
                f"Valid: {pct:4.1f}% | Z:{cz_txt}{fps_s}{tdm_s}" + (f" | RGB-D sync {vw.in_step_ms:.1f} ms" if vw.in_step_ms is not None else ""),
                (8, ph - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (215, 232, 225),
                1,
                cv2.LINE_AA,
            )
            hdr = f"DEPTH · {vw.cam_id}" + (f" ({vw.model_tag})" if vw.model_tag else "")
            _stamp_pane_header(dst, hdr, col, in_place=True)
        elif vw.rgb_bgr is not None and vw.rgb_bgr.size > 0:
            # RGB-only auxiliary camera (USB Webcam / PS3 Eye / IP Cam) inside Mixed Multikonnect rig!
            rb = vw.rgb_bgr
            if mirror:
                tmp_r = cv2.flip(rb, 1)
                cv2.resize(tmp_r, (pw, ph), dst=dst, interpolation=cv2.INTER_LINEAR)
            else:
                cv2.resize(rb, (pw, ph), dst=dst, interpolation=cv2.INTER_LINEAR)
            if skel_on:
                draw_skeleton_reprojected_2d(dst, skeleton, vw.extrinsics, vw.intrinsics, mirror=mirror, in_place=True)
            cv2.rectangle(dst, (0, ph - 22), (pw, ph), (20, 22, 28), -1)
            fps_s = f"{vw.rgb_fps:.0f}Hz" if vw.rgb_fps > 0.5 else "LIVE"
            cv2.putText(
                dst,
                f"RGB AUX RAY VIEW | {fps_s} | " + ("NO LIGHT: lens covered?" if float(np.median(rb[::16, ::16])) < 25.0 else "Auto-Calib via Kinect"),
                (8, ph - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (215, 228, 245),
                1,
                cv2.LINE_AA,
            )
            _stamp_pane_header(dst, f"RGB AUX · {vw.cam_id}", col, in_place=True)
        else:
            dst.fill(26)
            cv2.putText(dst, f"{vw.cam_id}: Waiting...", (16, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 170, 195), 1, cv2.LINE_AA)
            hdr = f"CAM · {vw.cam_id}" + (f" ({vw.model_tag})" if vw.model_tag else "")
            _stamp_pane_header(dst, hdr, col, in_place=True)

    def _render_view_rgb_tile(dst: np.ndarray, vw: StudioCameraView, idx_v: int) -> None:
        ph, pw = dst.shape[:2]
        col = vw.color_bgr if vw.color_bgr else get_camera_accent_color_bgr(idx_v)
        rb = vw.rgb_bgr
        if rb is not None and rb.size > 0:
            if mirror:
                tmp_r = cv2.flip(rb, 1)
                cv2.resize(tmp_r, (pw, ph), dst=dst, interpolation=cv2.INTER_LINEAR)
            else:
                cv2.resize(rb, (pw, ph), dst=dst, interpolation=cv2.INTER_LINEAR)
            if skel_on:
                draw_skeleton_reprojected_2d(dst, skeleton, vw.extrinsics, vw.intrinsics, mirror=mirror, in_place=True)
        else:
            dst.fill(26)
            cv2.putText(dst, f"{vw.cam_id}: No RGB", (16, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 170, 195), 1, cv2.LINE_AA)
        fps_s = f" · {vw.rgb_fps:.0f}Hz" if vw.rgb_fps > 0.5 else ""
        _stamp_pane_header(dst, f"RGB · {vw.cam_id}{fps_s}", col, in_place=True)

    def _render_multi_strip(dst: np.ndarray, mode: str, base_x: int, base_y: int) -> None:
        sh, sw = dst.shape[:2]
        dst.fill(18)
        n_v = len(active_views)
        if n_v == 0:
            return
        g_in = 3
        if mode == "rgb_depth" and n_v <= 4:
            # 2 rows (top=RGB, bottom=Depth/Aux) x N columns for <= 4 cams (for 5+ cams, falls through to scalable 2D grid!)
            r_h1 = max(80, (sh - g_in) // 2)
            r_h2 = max(80, sh - g_in - r_h1)
            col_w = max(80, (sw - g_in * (n_v - 1)) // n_v)
            for i, vw in enumerate(active_views):
                x0 = i * (col_w + g_in)
                cw = (sw - x0) if i == n_v - 1 else col_w
                if cw < 40:
                    continue
                _render_view_rgb_tile(dst[0:r_h1, x0 : x0 + cw], vw, i)
                _render_view_depth_tile(dst[r_h1 + g_in : r_h1 + g_in + r_h2, x0 : x0 + cw], vw, i)
                rects[f"rgb:{vw.cam_id}"] = (base_x + x0, base_y, cw, r_h1)
                rects[f"depth:{vw.cam_id}"] = (base_x + x0, base_y + r_h1 + g_in, cw, r_h2)
                if i == 0:
                    rects["rgb"] = (base_x + x0, base_y, cw, r_h1)
                    rects["depth"] = (base_x + x0, base_y + r_h1 + g_in, cw, r_h2)
            return

        # Single row for <= 3 cams, 2x2 grid for >= 4 cams
        n_cols = n_v if n_v <= 3 else int(math.ceil(math.sqrt(n_v)))
        n_rows = int(math.ceil(n_v / float(n_cols)))
        tile_w = max(80, (sw - g_in * (n_cols - 1)) // n_cols)
        tile_h = max(80, (sh - g_in * (n_rows - 1)) // n_rows)
        for i, vw in enumerate(active_views):
            rr, cc = divmod(i, n_cols)
            x0 = cc * (tile_w + g_in)
            y0 = rr * (tile_h + g_in)
            cw = (sw - x0) if cc == n_cols - 1 else tile_w
            ch = (sh - y0) if rr == n_rows - 1 else tile_h
            if cw < 40 or ch < 40:
                continue
            roi = dst[y0 : y0 + ch, x0 : x0 + cw]
            if mode == "rgb":
                _render_view_rgb_tile(roi, vw, i)
                rects[f"rgb:{vw.cam_id}"] = (base_x + x0, base_y + y0, cw, ch)
                if i == 0:
                    rects["rgb"] = (base_x + x0, base_y + y0, cw, ch)
            else:
                _render_view_depth_tile(roi, vw, i)
                rects[f"depth:{vw.cam_id}"] = (base_x + x0, base_y + y0, cw, ch)
                if i == 0:
                    rects["depth"] = (base_x + x0, base_y + y0, cw, ch)

    def render_rgb_into(dst: np.ndarray, *, already_resized: bool = False) -> None:
        if has_multi:
            _render_multi_strip(dst, "rgb", 0, 0)
            return
        ph, pw = dst.shape[:2]
        if already_resized:
            if skel_on:
                draw_skeleton_2d_overlay(dst, skeleton, mirror=mirror, in_place=True)
        elif r_in is not None and r_in.size > 0:
            cv2.resize(r_in, (pw, ph), dst=dst, interpolation=cv2.INTER_LINEAR)
            if skel_on:
                draw_skeleton_2d_overlay(dst, skeleton, mirror=mirror, in_place=True)
        else:
            dst.fill(26)
            cv2.putText(dst, "Connect a Kinect or Open a .zip Clip", (20, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 170, 195), 1, cv2.LINE_AA)
        if (not skel_on) and skel_status and ph >= 80 and pw >= 220:
            # High-contrast live skeleton startup/searching badge right on the video feed
            msg_s = f"SKELETON: {skel_status[:48]}"
            cv2.rectangle(dst, (0, ph - 26), (pw, ph), (22, 34, 38), -1)
            cv2.rectangle(dst, (0, ph - 26), (4, ph), (88, 213, 168), -1)
            cv2.putText(dst, msg_s, (10, ph - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (168, 240, 215), 1, cv2.LINE_AA)
        if calibration is not None and calibration.active:
            draw_calibration_overlay(dst, calibration, in_place=True)
        _stamp_pane_header(dst, f"COLOR RGB  |  {cam_label}{sk_tag}", (255, 190, 100), in_place=True)

    def render_depth_into(dst: np.ndarray, *, base_x: int = 0, base_y: int = 0) -> None:
        if has_multi:
            _render_multi_strip(dst, "depth", base_x, base_y)
            return
        ph, pw = dst.shape[:2]
        if d_in is not None and d_in.size > 0:
            _, pct = _fast_depth_colormap_bgr(d_in, cmap=cmap, z_min=z_min, z_max=z_max, out_w=pw, out_h=ph, dst=dst)
            if skel_on:
                draw_skeleton_2d_overlay(dst, skeleton, mirror=mirror, in_place=True)
            if show_hist:
                render_depth_histogram_overlay(dst, d_in, z_min=z_min, z_max=z_max, in_place=True)
            ch, cw = d_in.shape[0] // 2, d_in.shape[1] // 2
            patch = d_in[max(0, ch - 3) : ch + 4, max(0, cw - 3) : cw + 4]
            p_ok = patch[(patch >= 0.25) & (patch <= 6.5)]
            cz = float(np.median(p_ok)) if p_ok.size > 0 else 0.0
            cv2.rectangle(dst, (0, ph - 24), (pw, ph), (20, 22, 28), -1)
            cz_txt = f"{cz:.2f}m" if cz > 0.15 else "---"
            cv2.putText(
                dst,
                f"Valid: {pct:4.1f}%  |  Center Z: {cz_txt}",
                (10, ph - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (215, 232, 225),
                1,
                cv2.LINE_AA,
            )
        else:
            dst.fill(26)
            cv2.putText(dst, "No Depth stream", (20, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 170, 195), 1, cv2.LINE_AA)
        if calibration is not None and calibration.active:
            draw_calibration_overlay(dst, calibration, in_place=True)
        _stamp_pane_header(dst, f"METRIC DEPTH ({z_min:.1f}m - {z_max:.1f}m)", (168, 213, 88), in_place=True)

    def render_cloud_into(dst: np.ndarray) -> None:
        ph, pw = dst.shape[:2]
        use_3dgs = (
            cloud_render_mode == "gaussian_splat"
            and gaussian_splat_adapter is not None
            and getattr(gaussian_splat_adapter, "is_ready", False)
        )
        if has_multi or is_multi_layout:
            pc_stride = 4 if (len(active_views) <= 2 and pw >= 560) else 5
            render_combined_point_cloud_view(
                active_views,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                zoom=zoom,
                out_w=pw,
                out_h=ph,
                z_min=z_min,
                z_max=z_max,
                cmap=cmap,
                stride=pc_stride,
                color_mode=cloud_color_mode,
                skeleton=skeleton,
                mirror=mirror,
                rig_calibrated=rig_calibrated,
                floor_level=floor_level,
                gaussian_splat_adapter=gaussian_splat_adapter,
                cloud_render_mode=cloud_render_mode,
                enable_mv_rgb_splats=enable_mv_rgb_splats,
                persist_bg_splats=persist_bg_splats,
                frame_gen=frame_gen,
                avatar=avatar,
                avatar_pose=avatar_pose,
                newest=newest,
                _dst=dst,
            )
            mode_tag = "3D GAUSSIAN SPLATS (CHRONO GPU)" if use_3dgs else "3D POINT CLOUD"
            hdr_c = (
                f"COMBINED {len(active_views)}-CAM {mode_tag} + 3D SKELETON"
                if skel_on
                else f"COMBINED {len(active_views)}-CAM {mode_tag}{sk_tag}"
            )
            _stamp_pane_header(dst, hdr_c, (85, 235, 195) if use_3dgs else (85, 205, 255), in_place=True)
            return
        # Dense stride=4 in small Quad panes (still ~16k 2x2 splatted points in 504x353 -> 2x faster); stride=3 full-pane!
        pc_stride = 4 if (pw <= 560 and d_in is not None and d_in.shape[1] >= 640) else 3
        render_point_cloud_view(
            d_in, r_in, yaw_deg=yaw_deg, pitch_deg=pitch_deg, zoom=zoom,
            out_w=pw, out_h=ph, z_min=z_min, z_max=z_max, dcol=dcol, cmap=cmap,
            stride=pc_stride, skeleton=skeleton, mirror=mirror, floor_level=floor_level,
            gaussian_splat_adapter=gaussian_splat_adapter, cloud_render_mode=cloud_render_mode,
            persist_bg_splats=persist_bg_splats, frame_gen=frame_gen,
            avatar=avatar, avatar_pose=avatar_pose, _dst=dst,
        )
        mode_tag = "3D GAUSSIAN SPLATS (CHRONO GPU)" if use_3dgs else "3D POINT CLOUD"
        hdr_c = f"{mode_tag} + 3D SKELETON" if skel_on else f"{mode_tag} (Interactive Orbit)"
        _stamp_pane_header(dst, hdr_c, (85, 235, 195) if use_3dgs else (85, 185, 255), in_place=True)

    def render_align_into(dst: np.ndarray, *, rgb_in_dst: bool = False) -> None:
        ph, pw = dst.shape[:2]
        aln_stride = 3 if (pw <= 560 and d_in is not None and d_in.shape[1] >= 640) else 2
        render_rgbd_alignment_overlay(
            r_in, d_in, dcol=dcol, cmap=cmap, z_min=z_min, z_max=z_max, out_w=pw, out_h=ph,
            stride=aln_stride, _dst=dst, _rgb_in_dst=rgb_in_dst,
        )
        if skel_on:
            draw_skeleton_2d_overlay(dst, skeleton, mirror=mirror, in_place=True)
        _stamp_pane_header(dst, "RGB-D STEREO ALIGNMENT OVERLAY", (255, 130, 200), in_place=True)

    gap = 4
    if layout == STUDIO_LAYOUTS[6]:  # Multi-Kinect Combined: Top = Combined Depth Streams | Bottom = Combined 3D Point Cloud
        ph_top = max(140, int((canvas_h - gap) * 0.44))
        ph_bot = max(160, canvas_h - gap - ph_top)
        out = _acquire_out(ph_top + gap + ph_bot, canvas_w)
        out[ph_top : ph_top + gap, :] = 18
        strip = _strip_pool().submit(_render_multi_strip, out[0:ph_top, 0:canvas_w], "depth", 0, 0)      # while the cloud waits for the GPU
        try:
            render_cloud_into(out[ph_top + gap : ph_top + gap + ph_bot, 0:canvas_w])
        finally:
            strip.result()
        rects["cloud"] = (0, ph_top + gap, canvas_w, ph_bot)
        if "depth" not in rects:
            rects["depth"] = (0, 0, canvas_w, ph_top)
    elif layout == STUDIO_LAYOUTS[7]:  # Multi-Kinect Grid: Top = RGB + Depth pairs | Bottom = Combined 3D Point Cloud
        ph_top = max(180, int((canvas_h - gap) * 0.50))
        ph_bot = max(160, canvas_h - gap - ph_top)
        out = _acquire_out(ph_top + gap + ph_bot, canvas_w)
        out[ph_top : ph_top + gap, :] = 18
        strip = _strip_pool().submit(_render_multi_strip, out[0:ph_top, 0:canvas_w], "rgb_depth", 0, 0)      # while the cloud waits for the GPU
        try:
            render_cloud_into(out[ph_top + gap : ph_top + gap + ph_bot, 0:canvas_w])
        finally:
            strip.result()
        rects["cloud"] = (0, ph_top + gap, canvas_w, ph_bot)
    elif layout == STUDIO_LAYOUTS[0]:  # 2x2 Quad View (direct ROI renders into single preallocated canvas!)
        pw1 = max(160, (canvas_w - gap) // 2)
        pw2 = max(160, canvas_w - gap - pw1)
        ph1 = max(120, (canvas_h - gap) // 2)
        ph2 = max(120, canvas_h - gap - ph1)
        out_w = pw1 + gap + pw2
        out_h = ph1 + gap + ph2
        out = _acquire_out(out_h, out_w)
        out[:, pw1 : pw1 + gap] = 18
        out[ph1 : ph1 + gap, :] = 18

        rgb_roi = out[0:ph1, 0:pw1]
        dep_roi = out[0:ph1, pw1 + gap : out_w]
        cld_roi = out[ph1 + gap : out_h, 0:pw1]
        aln_roi = out[ph1 + gap : out_h, pw1 + gap : out_w]

        rgb_pre = False
        aln_pre = False
        if (not has_multi) and r_in is not None and r_in.size > 0:
            cv2.resize(r_in, (pw1, ph1), dst=rgb_roi, interpolation=cv2.INTER_LINEAR)
            rgb_pre = True
            if pw2 == pw1 and ph2 == ph1:
                cv2.copyTo(rgb_roi, None, aln_roi)
                aln_pre = True

        render_rgb_into(rgb_roi, already_resized=rgb_pre)
        render_depth_into(dep_roi, base_x=pw1 + gap, base_y=0)
        render_cloud_into(cld_roi)
        render_align_into(aln_roi, rgb_in_dst=aln_pre)
        rects.update({
            "rgb": (0, 0, pw1, ph1),
            "depth": (pw1 + gap, 0, pw2, ph1),
            "cloud": (0, ph1 + gap, pw1, ph2),
            "align": (pw1 + gap, ph1 + gap, pw2, ph2),
        })
    elif layout == STUDIO_LAYOUTS[1]:  # Split RGB | Depth (direct ROI renders, exact canvas_w x canvas_h)
        pw1 = max(160, (canvas_w - gap) // 2)
        pw2 = max(160, canvas_w - gap - pw1)
        ph = max(120, canvas_h)
        out_w = pw1 + gap + pw2
        out = _acquire_out(ph, out_w)
        out[:, pw1 : pw1 + gap] = 18
        render_rgb_into(out[:, 0:pw1])
        render_depth_into(out[:, pw1 + gap : out_w], base_x=pw1 + gap, base_y=0)
        rects.update({"rgb": (0, 0, pw1, ph), "depth": (pw1 + gap, 0, pw2, ph)})
    elif layout == STUDIO_LAYOUTS[2]:
        out = _acquire_out(canvas_h, canvas_w)
        render_cloud_into(out)
        if calibration is not None and calibration.active:
            draw_calibration_overlay(out, calibration, in_place=True)
        rects = {"cloud": (0, 0, canvas_w, canvas_h)}
    elif layout == STUDIO_LAYOUTS[3]:
        out = _acquire_out(canvas_h, canvas_w)
        render_align_into(out)
        if calibration is not None and calibration.active:
            draw_calibration_overlay(out, calibration, in_place=True)
        rects = {"align": (0, 0, canvas_w, canvas_h)}
    elif layout == STUDIO_LAYOUTS[4]:
        out = _acquire_out(canvas_h, canvas_w)
        render_rgb_into(out)
        rects.setdefault("rgb", (0, 0, canvas_w, canvas_h))
    else:
        out = _acquire_out(canvas_h, canvas_w)
        render_depth_into(out)
        rects.setdefault("depth", (0, 0, canvas_w, canvas_h))

    if error_banner:
        _draw_error_banner(out, error_banner)
    return out, rects


# ============================================================================
# Lightweight On-Demand Skeleton Worker (In-Process BodyTracker OR External .venv Bridge)
# ============================================================================

def _has_pose_models(models_dir: Path) -> bool:
    if not models_dir.is_dir():
        return False
    return any(
        (models_dir / fn).exists()
        for fn in ("vitpose_plus_small_fp16.onnx", "vitpose_plus_small.onnx", "vitpose_small_fp16.onnx", "vitpose_plus_base_fp16.onnx")
    )


def _discover_external_sdk_worker(preferred_root: Path | None = None) -> tuple[Path, Path] | None:
    """Locate an installed Kononect SDK `.venv` Python + repo root (keeps standalone `.exe` 100% lightweight!)."""
    py_rel = Path("Scripts/python.exe") if platform.system() == "Windows" else Path("bin/python")
    roots: list[Path] = []
    if preferred_root is not None:
        roots.append(preferred_root)
    roots.extend([
        Path.home() / "Kononect",
        Path.cwd(),
        Path(__file__).resolve().parent.parent,
    ])
    # Also scan parent/sibling `.venv` folders for developer checkouts
    for base in (Path.cwd(), Path.cwd().parent, Path(__file__).resolve().parent.parent.parent):
        if base.exists():
            roots.append(base)
    seen: set[Path] = set()
    repo_cands: list[Path] = []
    py_cands: list[Path] = []
    for r in roots:
        try:
            rr = r.resolve()
        except Exception:
            continue
        if rr in seen:
            continue
        seen.add(rr)
        if (rr / "kononect" / "tracker.py").exists() and _has_pose_models(rr / "models"):
            repo_cands.append(rr)
        vp = rr / ".venv" / py_rel
        if vp.exists():
            py_cands.append(vp)
        # Check direct children (e.g. sibling `kinect_re/.venv` + `kononect_repo/`)
        try:
            for child in rr.iterdir():
                if not child.is_dir():
                    continue
                if (child / "kononect" / "tracker.py").exists() and _has_pose_models(child / "models"):
                    repo_cands.append(child)
                cvp = child / ".venv" / py_rel
                if cvp.exists():
                    py_cands.append(cvp)
        except Exception:
            pass
    for repo in repo_cands:
        same_py = repo / ".venv" / py_rel
        if same_py.exists():
            return same_py, repo
    if repo_cands and py_cands:
        return py_cands[0], repo_cands[0]
    return None


def _skeleton_frame_to_overlay(
    skel: Any,
    infer_ms: float,
    backend: str,
    unmirror_x: bool = True,
    fps: float = 0.0,
) -> StudioSkeletonOverlay:
    """Convert `Skeleton3DFrame` (from mirrored Kinect BodyTracker space) into Studio unmirrored 2D+3D overlay."""
    j3 = np.asarray(skel.joints_3d, dtype=np.float32).copy()
    j2 = np.zeros((20, 2), dtype=np.float32)
    for i in range(20):
        if float(j3[i, 2]) > 0.15:
            u_m, v_m = project_3d_to_rgb(j3[i])
            if unmirror_x:
                u_u = 639.0 - float(u_m)
                j2[i, 0], j2[i, 1] = u_u, float(v_m)
                j3[i, 0] = (u_u - CX_RGB) * float(j3[i, 2]) / FX_RGB
            else:
                j2[i, 0], j2[i, 1] = float(u_m), float(v_m)
    states = tuple(str(s) for s in skel.states[:20])
    raw_conf = getattr(skel, "conf", None)
    if raw_conf is None:
        raw_conf = getattr(skel, "confidence", None)
    if raw_conf is not None:
        c_arr = np.asarray(raw_conf, dtype=np.float32).reshape(-1)
        conf_20 = np.zeros(20, dtype=np.float32)
        n_c = min(20, int(c_arr.size))
        if n_c > 0:
            conf_20[:n_c] = np.where(np.isfinite(c_arr[:n_c]), c_arr[:n_c], 0.0)
    else:
        conf_20 = np.array([1.0 if s == "VISIBLE" else 0.0 for s in states] + [0.0] * max(0, 20 - len(states)), dtype=np.float32)[:20]
    return StudioSkeletonOverlay(
        joints_3d=j3,
        joints_2d=j2,
        states=states,
        active=bool(skel.active),
        torso_z=float(skel.torso_z),
        infer_ms=float(infer_ms),
        backend=str(backend),
        fps=float(fps),
        conf=conf_20,
        lr_swapped=bool(unmirror_x),
    )


# Compact zero-extra-copy SHM layout (1,536,512 B total vs old 2,150,400 B = -613.9 KB SHM!):
#   [0 .. 921,600)          : (480, 640, 3) uint8 RGB (flipped in-place directly into SHM!)
#   [921,600 .. 1,536,000)  : (480, 640)    uint16 mm Depth (614 KB vs 1.23 MB FP32, flipped in-place!)
#   [1,536,000 .. 1,536,512): 512 B fixed binary skeleton output slot (zero blocking text JSON pipe!)
_SKEL_SHM_RGB_BYTES = 480 * 640 * 3
_SKEL_SHM_DEP_BYTES = 480 * 640 * 2
_SKEL_SHM_LEGACY_DEP_BYTES = 480 * 640 * 4
_SKEL_SHM_OUT_OFFSET = _SKEL_SHM_RGB_BYTES + _SKEL_SHM_DEP_BYTES
_SKEL_SHM_OUT_BYTES = 512
_SKEL_SHM_TOTAL_BYTES = _SKEL_SHM_OUT_OFFSET + _SKEL_SHM_OUT_BYTES
# Allocate >= legacy v3.6.0 size (2,150,400 B virtual) so cross-version shm_proto=1 SDK workers never fail on view sizing;
# on shm_proto=2 bytes past _SKEL_SHM_TOTAL_BYTES are untouched (0 extra page faults or RAM traffic!).
_SKEL_SHM_ALLOC_BYTES = max(_SKEL_SHM_TOTAL_BYTES, _SKEL_SHM_RGB_BYTES + _SKEL_SHM_LEGACY_DEP_BYTES)
_CALIB_AUTOLOAD_MIN_QUALITY = 0.70
_SKEL_FLAG_UNMIRROR = 1
_SKEL_FLAG_HAS_DEPTH = 2
_SKEL_FLAG_PREFLIPPED = 4
_SKEL_FLAG_CALIB_CTRL = 16

# Fixed 512 B binary output layout at `_SKEL_SHM_OUT_OFFSET`:
#   0..24   (24 B): <IBBBBffff  (seq, msg_type, active, calib_loaded, calib_flags, torso_z, infer_ms, calib_prog, calib_yaw)
#  24..264 (240 B): (20, 3) float32 joints_3d
# 264..424 (160 B): (20, 2) float32 joints_2d (exact IEEE-754 float32 — zero scaling/clipping overhead!)
# 424..464  (40 B): (20,)   float16 conf
# 464..484  (20 B): (20,)   uint8   states enum
# 484..512  (28 B): reserved zero padding
_SKEL_OUT_HDR_STRUCT = struct.Struct("<IBBBBffff")
_SKEL_OUT_ACK_STRUCT = struct.Struct("<I")
_SKEL_OUT_MSG_FRAME = 1
_SKEL_OUT_MSG_CALIB_ACK = 2
_SKEL_OUT_J3_OFF = 24
_SKEL_OUT_J2_OFF = 264
_SKEL_OUT_CONF_OFF = 424
_SKEL_OUT_ST_OFF = 464
_SKEL_STATE_DECODE: tuple[str, ...] = ("UNSEEN", "VISIBLE", "OCCLUDED", "PREDICTED", "INFERRED", "RAY_SOLVED")
_SKEL_STATE_ENCODE: dict[str, int] = {s: i for i, s in enumerate(_SKEL_STATE_DECODE)}


def _read_exact(stream: Any, n: int) -> bytes:
    """Read exactly `n` bytes from a binary pipe (handles partial reads cleanly; returns `b''` on EOF)."""
    if n <= 0:
        return b""
    buf = stream.read(n)
    if not buf or len(buf) == n:
        return buf or b""
    chunks = [buf]
    rem = n - len(buf)
    while rem > 0:
        part = stream.read(rem)
        if not part:
            return b""
        chunks.append(part)
        rem -= len(part)
    return b"".join(chunks)


def _pack_skel_shm_input(
    rgb: np.ndarray,
    dep: np.ndarray | None,
    shm_rgb: np.ndarray,
    shm_dep_u16: np.ndarray,
    *,
    flip_x: bool,
    dep_rsz_f32: np.ndarray | None = None,
) -> bool:
    """Write RGB + compact `uint16` mm depth directly into SHM with in-place flip (1 copy instead of 2!)."""
    if rgb.shape[:2] == (480, 640):
        if flip_x:
            cv2.flip(rgb, 1, dst=shm_rgb)
        else:
            cv2.copyTo(rgb, None, shm_rgb)
    else:
        cv2.resize(rgb, (640, 480), dst=shm_rgb, interpolation=cv2.INTER_LINEAR)
        if flip_x:
            cv2.flip(shm_rgb, 1, dst=shm_rgb)

    has_dep = dep is not None and dep.size > 0
    if not has_dep:
        return False
    assert dep is not None
    if dep.dtype == np.uint16:
        # Direct raw uint16 mm pass-through (zero float conversion!)
        if dep.shape[:2] == (480, 640):
            if flip_x:
                cv2.flip(dep, 1, dst=shm_dep_u16)
            else:
                cv2.copyTo(dep, None, shm_dep_u16)
        else:
            cv2.resize(dep, (640, 480), dst=shm_dep_u16, interpolation=cv2.INTER_NEAREST)
            if flip_x:
                cv2.flip(shm_dep_u16, 1, dst=shm_dep_u16)
        return True

    if dep.shape[:2] == (480, 640) and dep.dtype == np.float32:
        d640 = dep if dep.flags.c_contiguous else np.ascontiguousarray(dep)
    else:
        d_f = dep if dep.dtype == np.float32 else dep.astype(np.float32, copy=False)
        if dep_rsz_f32 is not None and dep_rsz_f32.shape == (480, 640):
            cv2.resize(d_f, (640, 480), dst=dep_rsz_f32, interpolation=cv2.INTER_NEAREST)
            d640 = dep_rsz_f32
        else:
            d640 = cv2.resize(d_f, (640, 480), interpolation=cv2.INTER_NEAREST)
    # Fused AVX2 float32 -> uint16 mm pack (zero RuntimeWarnings on NaN/Inf/neg); zero 65535 sentinel
    cv2.multiply(d640, 1000.0, dst=shm_dep_u16, dtype=cv2.CV_16U)
    cv2.threshold(shm_dep_u16, 65534, 0, cv2.THRESH_TOZERO_INV, dst=shm_dep_u16)
    if flip_x:
        cv2.flip(shm_dep_u16, 1, dst=shm_dep_u16)
    return True


def _write_skel_shm_output(
    out_buf: Any,
    out_j3: np.ndarray,
    out_conf: np.ndarray,
    out_j2: np.ndarray,
    out_st: np.ndarray,
    *,
    seq: int,
    msg_type: int,
    ov: StudioSkeletonOverlay | None = None,
    calib_loaded: bool = False,
    calib_flags: int = 0,
    calib_prog: float = 0.0,
    calib_yaw: float = 0.0,
) -> None:
    """Write a 512 B binary skeleton result or calibration ack directly into SHM (zero JSON/text)."""
    if ov is not None and msg_type == _SKEL_OUT_MSG_FRAME:
        j3 = ov.joints_3d
        if j3.shape == (20, 3) and j3.dtype == np.float32:
            out_j3[...] = j3
        else:
            out_j3[...] = np.asarray(j3, dtype=np.float32).reshape(20, 3)
        if not np.all(np.isfinite(out_j3)):
            out_j3[~np.isfinite(out_j3)] = 0.0
        j2 = ov.joints_2d
        if j2.shape == (20, 2) and j2.dtype == np.float32:
            out_j2[...] = j2
        else:
            out_j2[...] = np.asarray(j2, dtype=np.float32).reshape(20, 2)
        if not np.all(np.isfinite(out_j2)):
            out_j2[~np.isfinite(out_j2)] = 0.0
        if ov.conf is not None:
            c_in = np.asarray(ov.conf, dtype=np.float32).reshape(20)
            out_conf[...] = np.where(np.isfinite(c_in), np.clip(c_in, 0.0, 1.0), 0.0).astype(np.float16)
        else:
            out_conf.fill(0.0)
        st = ov.states
        n_st = min(20, len(st))
        enc = _SKEL_STATE_ENCODE
        for i in range(n_st):
            out_st[i] = enc.get(st[i], 0)
        if n_st < 20:
            out_st[n_st:] = 0
        tz = float(ov.torso_z) if math.isfinite(ov.torso_z) else 0.0
        ims = float(ov.infer_ms) if math.isfinite(ov.infer_ms) else 0.0
        act_b = 1 if ov.active else 0
    else:
        tz = 0.0
        ims = 0.0
        act_b = 0
    _SKEL_OUT_HDR_STRUCT.pack_into(
        out_buf,
        0,
        int(seq) & 0xFFFFFFFF,
        int(msg_type) & 0xFF,
        act_b,
        1 if calib_loaded else 0,
        int(calib_flags) & 0xFF,
        tz,
        ims,
        float(calib_prog),
        float(calib_yaw),
    )


def _read_skel_shm_output(
    out_buf: Any,
    out_j3: np.ndarray,
    out_conf: np.ndarray,
    out_j2: np.ndarray,
    out_st: np.ndarray,
    *,
    backend: str,
    fps: float,
) -> tuple[int, int, StudioSkeletonOverlay | None, bool, float, float]:
    """Read the 512 B binary SHM output slot into a `StudioSkeletonOverlay` (~0.015 ms, zero JSON)."""
    seq, msg_type, act_b, cal_b, _cal_flags, tz, ims, cal_prog, cal_yaw = _SKEL_OUT_HDR_STRUCT.unpack_from(out_buf, 0)
    calib_loaded = bool(cal_b)
    if msg_type != _SKEL_OUT_MSG_FRAME:
        return int(seq), int(msg_type), None, calib_loaded, float(cal_prog), float(cal_yaw)
    dec = _SKEL_STATE_DECODE
    n_dec = len(dec)
    states = tuple(dec[c] if c < n_dec else "UNSEEN" for c in out_st.tolist())
    ov = StudioSkeletonOverlay(
        joints_3d=out_j3.copy(),
        joints_2d=out_j2.copy(),
        states=states,
        active=bool(act_b),
        torso_z=float(tz),
        infer_ms=float(ims),
        backend=backend,
        fps=float(fps),
        conf=out_conf.astype(np.float32),
        lr_swapped=True,
    )
    return int(seq), int(msg_type), ov, calib_loaded, float(cal_prog), float(cal_yaw)


def _inspect_calibration_file(path: str | Path | None) -> dict[str, Any] | None:
    """Pure-JSON summary of a saved `BodyCalibrationProfile` (zero heavy imports — preserves lightweight purity)."""
    if path is None or str(path).strip() == "":
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        q = float(data.get("calibration_quality", 0.0))
        h = float(data.get("height_m", 0.0))
        bulk = float(data.get("clothing_bulk_index", 1.0))
        sec = int(data.get("sectors_covered", 0))
        fr = int(data.get("frames_used", 0))
        if not (0.50 <= h <= 2.50):
            return None
        return {
            "path": p,
            "height_m": h,
            "clothing_bulk_index": bulk,
            "calibration_quality": q,
            "sectors_covered": sec,
            "frames_used": fr,
            "autoload_ok": q >= _CALIB_AUTOLOAD_MIN_QUALITY,
        }
    except Exception:
        return None


def _apply_tracker_calibration(tracker: Any, calib_path: str | Path | None, *, min_quality: float = 0.0) -> bool:
    """Apply or clear a `BodyCalibrationProfile` JSON path on `BodyTracker` without restarting the GPU engine."""
    if not hasattr(tracker, "set_body_calibration"):
        return False
    if calib_path is None or str(calib_path).strip() == "":
        try:
            tracker.set_body_calibration(None)
        except Exception:
            pass
        return False
    p = Path(calib_path)
    if not p.is_file():
        return False
    if min_quality > 0.0:
        info = _inspect_calibration_file(p)
        if info is None or float(info["calibration_quality"]) < float(min_quality):
            return False
    try:
        return bool(tracker.set_body_calibration(p))
    except Exception:
        return False


def _get_studio_log_path() -> Path:
    """Return a writable persistent log path (`%LOCALAPPDATA%/Kononect/logs/studio_worker.log` or repo `logs/`)."""
    base = Path(os.environ.get("LOCALAPPDATA", "")) if os.environ.get("LOCALAPPDATA") else (Path(__file__).resolve().parent.parent)
    log_dir = (base / "Kononect" / "logs") if os.environ.get("LOCALAPPDATA") else (base / "logs")
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir / "studio_worker.log"
    except Exception:
        fallback = Path(__file__).resolve().parent.parent / "logs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback / "studio_worker.log"


def _run_skeleton_worker_stdio(shm_name: str = "", body_calibration: str = "") -> int:
    """Isolated zero-GIL-contention BodyTracker subprocess worker (SharedMemory 0.2ms IPC + live calibration hot-reload)."""
    # Protect JSON protocol on stdout from any stray backend/ORT/Numba prints during init or inference!
    proto_out = sys.stdout.buffer
    orig_stderr = sys.stderr
    sys.stdout = orig_stderr

    # Write native Windows SEH crashes (0xC0000005), ALL GPU/stderr warnings, startup summary & periodic FPS telemetry to Studio log!
    _log_fh = None
    _log_path = _get_studio_log_path()
    try:
        import faulthandler

        try:
            if _log_path.is_file() and _log_path.stat().st_size > 2 * 1024 * 1024:
                _prev = _log_path.with_name(_log_path.name + ".1")
                if _prev.exists():
                    _prev.unlink()
                _log_path.replace(_prev)
        except Exception:
            pass
        _log_fh = open(_log_path, "a", encoding="utf-8", buffering=1)
        _log_fh.write(f"\n=== Kononect Studio Skeleton Worker start ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
        faulthandler.enable(file=_log_fh, all_threads=True)

        class _TeeLogStream:
            def __init__(self, primary: Any, log_file: Any) -> None:
                self._primary = primary
                self._log = log_file

            def write(self, data: str) -> int:
                n = 0
                try:
                    n = self._primary.write(data)
                except Exception:
                    pass
                try:
                    if data:
                        self._log.write(data)
                        if "\n" in data:
                            self._log.flush()
                except Exception:
                    pass
                return n

            def flush(self) -> None:
                try:
                    self._primary.flush()
                except Exception:
                    pass
                try:
                    self._log.flush()
                except Exception:
                    pass

            def fileno(self) -> int:
                return self._primary.fileno()

        _tee = _TeeLogStream(orig_stderr, _log_fh)
        sys.stderr = _tee  # type: ignore[assignment]
        sys.stdout = _tee  # type: ignore[assignment]
    except Exception:
        _log_fh = None

    def _wlog(msg: str) -> None:
        if _log_fh is not None:
            try:
                _log_fh.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
                _log_fh.flush()
            except Exception:
                pass

    import inspect
    try:
        from kononect.precompile import precompile_runtime
        precompile_runtime(include_capture=False, include_tracker=True, announce_launch=False, verbose=True)
    except Exception:
        pass
    from kononect.amethyst_stream import AmethystStream
    from kononect.tracker import BodyTracker

    init_calib_path: Path | None = None
    if body_calibration and str(body_calibration).strip():
        meta = _inspect_calibration_file(body_calibration)
        if meta is not None and bool(meta.get("autoload_ok", False)):
            init_calib_path = Path(body_calibration)

    bt_kwargs: dict[str, Any] = {
        "quality": "balanced",
        "gpu": "auto",
        "allow_cpu_fallback": False,
        "async_neural_depth": True,
    }
    passed_init_calib = False
    try:
        bt_sig_params = inspect.signature(BodyTracker.__init__).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in bt_sig_params.values())
        if init_calib_path is not None and ("body_calibration" in bt_sig_params or has_varkw):
            bt_kwargs["body_calibration"] = init_calib_path
            passed_init_calib = True
        if "allow_cpu_fallback" not in bt_sig_params and not has_varkw:
            bt_kwargs.pop("allow_cpu_fallback", None)
        if "async_neural_depth" not in bt_sig_params and not has_varkw:
            bt_kwargs.pop("async_neural_depth", None)
    except Exception:
        passed_init_calib = False

    try:
        from kononect.gpu_runtime import GpuInitializationError
    except Exception:
        GpuInitializationError = RuntimeError  # type: ignore[misc,assignment]

    try:
        tracker = BodyTracker(**bt_kwargs)
    except GpuInitializationError as gpu_exc:
        _wlog(f"[ERROR] GPU INITIALIZATION FAILED — CPU ONLY (refusing silent CPU execution): {gpu_exc}")
        proto_out.write(
            (
                json.dumps(
                    {
                        "ready": False,
                        "gpu_error": str(gpu_exc),
                        "cpu_only": True,
                        "backend": "CPU ONLY (GPU INIT FAILED)",
                        "log_path": str(_log_path),
                    }
                )
                + "\n"
            ).encode("utf-8")
        )
        proto_out.flush()
        if _log_fh is not None:
            try:
                _log_fh.close()
            except Exception:
                pass
        return 3

    if init_calib_path is not None:
        if passed_init_calib:
            inner_trk = getattr(tracker, "tracker", tracker)
            calib_loaded = bool(getattr(inner_trk, "body_calibration", None) is not None)
        else:
            calib_loaded = _apply_tracker_calibration(tracker, init_calib_path, min_quality=_CALIB_AUTOLOAD_MIN_QUALITY)
    else:
        calib_loaded = False

    backend = str(getattr(tracker, "active_backend_display", tracker.gpu_profile.backend))
    amethyst = AmethystStream(_wlog)
    cpu_warnings = (
        list(tracker.get_cpu_fallback_warnings())
        if hasattr(tracker, "get_cpu_fallback_warnings")
        else []
    )
    _v20_obj = getattr(tracker, "_nd_v20", None) or getattr(tracker.tracker, "_depth_primary_runner", None)
    _ft_obj = getattr(tracker, "_nd_foot6dof", None) or getattr(tracker.tracker, "_foot_6dof_engine", None)
    _v20_prov = getattr(_v20_obj, "provider_name", "NONE")
    _ft_prov = getattr(getattr(_ft_obj, "roi_runner", None), "provider_name", "NONE")
    _up_tag = (
        "ChronoGPU"
        if (getattr(tracker, "_nd_ctx", None) is not None or getattr(tracker.tracker, "_gpu_depth_ctx", None) is not None)
        else (
            "FastCPU240"
            if (getattr(tracker, "_nd_fast_fe", None) is not None or getattr(tracker.tracker, "_fast_depth_fe", None) is not None)
            else getattr(getattr(tracker.tracker, "_depth_completer", None), "_ort_provider_tag", "NONE")
        )
    )
    _wlog(
        f"Ready: GPU={tracker.gpu_profile.summary()} | pose={tracker.pose_engine.backend_label} | "
        f"st={tracker.tracker.st_backend_label} | v20={_v20_prov} | foot6dof={_ft_prov} | "
        f"depth_fe={_up_tag} | async_seg={tracker.async_seg} | async_nd={getattr(tracker, '_nd_enabled', False)} | calib={calib_loaded}"
    )
    if cpu_warnings:
        _wlog(f"[WARNING] GPU FALLBACK TO CPU DETECTED: {' ; '.join(cpu_warnings)}")
    proto_out.write(
        (
            json.dumps(
                {
                    "ready": True,
                    "backend": backend,
                    "calib_loaded": calib_loaded,
                    "shm_proto": 2,
                    "cpu_warnings": cpu_warnings,
                    "log_path": str(_log_path),
                }
            )
            + "\n"
        ).encode("utf-8")
    )
    proto_out.flush()
    _stat_t0 = time.perf_counter()
    _stat_n = 0
    _stat_ms_sum = 0.0
    stdin_b = sys.stdin.buffer
    shm = None
    shm_rgb = None
    shm_dep_u16 = None
    shm_out_mv = None
    out_j3 = None
    out_conf = None
    out_j2 = None
    out_st = None
    try:
        rgb_flip: np.ndarray | None = None
        dep_f32 = np.empty((480, 640), dtype=np.float32)
        if shm_name:
            from multiprocessing.shared_memory import SharedMemory

            shm = SharedMemory(name=shm_name, create=False)
            shm_rgb = np.ndarray((480, 640, 3), dtype=np.uint8, buffer=shm.buf, offset=0)
            shm_dep_u16 = np.ndarray((480, 640), dtype=np.uint16, buffer=shm.buf, offset=_SKEL_SHM_RGB_BYTES)
            shm_out_mv = shm.buf[_SKEL_SHM_OUT_OFFSET : _SKEL_SHM_OUT_OFFSET + _SKEL_SHM_OUT_BYTES]
            out_j3 = np.ndarray((20, 3), dtype=np.float32, buffer=shm.buf, offset=_SKEL_SHM_OUT_OFFSET + _SKEL_OUT_J3_OFF)
            out_j2 = np.ndarray((20, 2), dtype=np.float32, buffer=shm.buf, offset=_SKEL_SHM_OUT_OFFSET + _SKEL_OUT_J2_OFF)
            out_conf = np.ndarray((20,), dtype=np.float16, buffer=shm.buf, offset=_SKEL_SHM_OUT_OFFSET + _SKEL_OUT_CONF_OFF)
            out_st = np.ndarray((20,), dtype=np.uint8, buffer=shm.buf, offset=_SKEL_SHM_OUT_OFFSET + _SKEL_OUT_ST_OFF)
            trig_s = struct.Struct("<ii")  # dcol (or path_len for ctrl), flags (bit0=unmirror, bit1=has_depth, bit2=preflipped, bit4=calib_ctrl; flags<0 => exit)
            out_seq = 0
            while True:
                hdr = _read_exact(stdin_b, trig_s.size)
                if len(hdr) < trig_s.size:
                    break
                dcol, flags = trig_s.unpack(hdr)
                if flags < 0:
                    break
                if flags & _SKEL_FLAG_CALIB_CTRL:
                    path_len = max(0, int(dcol))
                    path_raw = _read_exact(stdin_b, path_len) if path_len > 0 else b""
                    if len(path_raw) < path_len:
                        break
                    path_s = path_raw.decode("utf-8", errors="replace").strip()
                    calib_loaded = _apply_tracker_calibration(tracker, path_s or None, min_quality=0.0)
                    out_seq += 1
                    _write_skel_shm_output(
                        shm_out_mv, out_j3, out_conf, out_j2, out_st,
                        seq=out_seq, msg_type=_SKEL_OUT_MSG_CALIB_ACK, calib_loaded=calib_loaded,
                    )
                    proto_out.write(_SKEL_OUT_ACK_STRUCT.pack(out_seq))
                    proto_out.flush()
                    continue
                unmirror_in = bool(flags & _SKEL_FLAG_UNMIRROR)
                has_dep = bool(flags & _SKEL_FLAG_HAS_DEPTH)
                preflipped = bool(flags & _SKEL_FLAG_PREFLIPPED)
                if unmirror_in and not preflipped:
                    if rgb_flip is None:
                        rgb_flip = np.empty((480, 640, 3), dtype=np.uint8)
                    cv2.flip(shm_rgb, 1, dst=rgb_flip)
                    rgb_in = rgb_flip
                    if has_dep:
                        cv2.multiply(shm_dep_u16, 0.001, dst=dep_f32, dtype=cv2.CV_32F)
                        cv2.flip(dep_f32, 1, dst=dep_f32)
                        dep_in: np.ndarray | None = dep_f32
                    else:
                        dep_in = None
                else:
                    # Zero-copy pre-flipped SHM RGB + fused AVX2 uint16 mm -> float32 m unpack!
                    rgb_in = shm_rgb
                    if has_dep:
                        cv2.multiply(shm_dep_u16, 0.001, dst=dep_f32, dtype=cv2.CV_32F)
                        dep_in = dep_f32
                    else:
                        dep_in = None
                t0 = time.perf_counter()
                skel = tracker.process_rgbd(rgb_in, depth_m=dep_in, dcol=int(dcol))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                _stat_n += 1
                _stat_ms_sum += dt_ms
                _now_st = time.perf_counter()
                if _now_st - _stat_t0 >= 5.0 and _stat_n > 0:
                    _fps = _stat_n / max(_now_st - _stat_t0, 1e-3)
                    _wlog(f"[Studio SHM] fps={_fps:.1f} mean_ms={_stat_ms_sum/_stat_n:.2f} tracked={skel.active} z={skel.torso_z:.2f}m")
                    _stat_t0 = _now_st
                    _stat_n = 0
                    _stat_ms_sum = 0.0
                amethyst.publish(skel, mirrored=unmirror_in)
                ov = _skeleton_frame_to_overlay(skel, dt_ms, backend, unmirror_x=unmirror_in)
                out_seq += 1
                _write_skel_shm_output(
                    shm_out_mv, out_j3, out_conf, out_j2, out_st,
                    seq=out_seq, msg_type=_SKEL_OUT_MSG_FRAME, ov=ov, calib_loaded=calib_loaded,
                )
                proto_out.write(_SKEL_OUT_ACK_STRUCT.pack(out_seq))
                proto_out.flush()
        else:
            rgb_flip = np.empty((480, 640, 3), dtype=np.uint8)
            hdr_s = struct.Struct("<IIii")  # rgb_len, dep_len, dcol, flags (rgb_len==0 & flags==16 => calib_ctrl with dep_len bytes path)
            while True:
                hdr = _read_exact(stdin_b, hdr_s.size)
                if len(hdr) < hdr_s.size:
                    break
                rgb_len, dep_len, dcol, unmirror_in = hdr_s.unpack(hdr)
                if rgb_len == 0:
                    if unmirror_in & _SKEL_FLAG_CALIB_CTRL:
                        path_raw = _read_exact(stdin_b, dep_len) if dep_len > 0 else b""
                        if len(path_raw) < dep_len:
                            break
                        path_s = path_raw.decode("utf-8", errors="replace").strip()
                        calib_loaded = _apply_tracker_calibration(tracker, path_s or None, min_quality=0.0)
                        proto_out.write((json.dumps({"calib_ack": True, "calib_loaded": calib_loaded}) + "\n").encode("utf-8"))
                        proto_out.flush()
                        continue
                    break
                rgb_raw = _read_exact(stdin_b, rgb_len)
                dep_raw = _read_exact(stdin_b, dep_len) if dep_len > 0 else b""
                if len(rgb_raw) < rgb_len or len(dep_raw) < dep_len:
                    break
                rgb = np.frombuffer(rgb_raw, dtype=np.uint8).reshape(480, 640, 3)
                dep_u16 = np.frombuffer(dep_raw, dtype=np.uint16).reshape(480, 640) if dep_len > 0 else None
                unm = bool(unmirror_in & _SKEL_FLAG_UNMIRROR)
                if unm:
                    cv2.flip(rgb, 1, dst=rgb_flip)
                    rgb_in = rgb_flip
                    if dep_u16 is not None:
                        cv2.multiply(dep_u16, 0.001, dst=dep_f32, dtype=cv2.CV_32F)
                        cv2.flip(dep_f32, 1, dst=dep_f32)
                        dep_in = dep_f32
                    else:
                        dep_in = None
                else:
                    rgb_in = rgb
                    if dep_u16 is not None:
                        cv2.multiply(dep_u16, 0.001, dst=dep_f32, dtype=cv2.CV_32F)
                        dep_in = dep_f32
                    else:
                        dep_in = None
                t0 = time.perf_counter()
                skel = tracker.process_rgbd(rgb_in, depth_m=dep_in, dcol=int(dcol))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                amethyst.publish(skel, mirrored=unm)
                ov = _skeleton_frame_to_overlay(skel, dt_ms, backend, unmirror_x=unm)
                payload = {
                    "active": ov.active,
                    "torso_z": round(ov.torso_z, 3),
                    "infer_ms": round(ov.infer_ms, 2),
                    "backend": ov.backend,
                    "calib_loaded": calib_loaded,
                    "states": list(ov.states),
                    "j3": np.round(ov.joints_3d, 4).tolist(),
                    "j2": np.round(ov.joints_2d, 1).tolist(),
                }
                proto_out.write((json.dumps(payload) + "\n").encode("utf-8"))
                proto_out.flush()
    finally:
        if shm_out_mv is not None:
            try:
                shm_out_mv.release()
            except Exception:
                pass
        del shm_rgb, shm_dep_u16, shm_out_mv, out_j3, out_conf, out_j2, out_st
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
        amethyst.close()
        tracker.close()
        if _log_fh is not None:
            try:
                import faulthandler

                faulthandler.disable()
            except Exception:
                pass
            try:
                _log_fh.close()
            except Exception:
                pass
    return 0


class _StudioSkeletonRunner:
    """Async isolated-process skeleton tracker for Kononect Studio (0 GIL freeze, 0 cv2.setNumThreads(1) pollution!)."""

    def __init__(
        self,
        preferred_install_dir: Path | None = None,
        body_calibration_path: Path | None = None,
    ) -> None:
        self._preferred = preferred_install_dir
        self._init_calib_path: Path | None = body_calibration_path
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._pending: tuple[np.ndarray, np.ndarray | None, int, bool] | None = None
        self._pending_calib: str | None = None  # "" => clear calibration; non-empty => hot-reload path
        self._calib_loaded: bool = False
        self._latest: StudioSkeletonOverlay | None = None
        self._latest_gen: int = 0
        self._ready: bool = False
        self._start_ts: float = 0.0
        self._status: str = "Loading GPU pose model..."
        self._error: str = ""
        self._cpu_warning: str = ""
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._using_shm: bool = False

    def start(self) -> tuple[bool, str]:
        """Start the isolated async tracker subprocess (zero GIL/OpenCV contention with Studio UI!)."""
        worker_env: tuple[Path, Path] | None = None
        repo_root = Path(__file__).resolve().parent.parent
        # Prefer isolated subprocess even in-venv so BodyTracker's LLVM/HIPRTC init & cv2.setNumThreads(1)
        # NEVER stall Studio's 60 Hz UI thread or throttle OpenCV compositing!
        if not getattr(sys, "frozen", False):
            try:
                import importlib.util

                if importlib.util.find_spec("onnxruntime") is not None and _has_pose_models(repo_root / "models"):
                    worker_env = (Path(sys.executable), repo_root)
            except Exception:
                worker_env = None

        if worker_env is None:
            worker_env = _discover_external_sdk_worker(self._preferred)

        if worker_env is None:
            return (
                False,
                "Skeleton tracking requires the Kononect SDK & FP16 ONNX models (excluded from the lightweight "
                "standalone .exe to keep it compact).\n\nClick 'Open Install Tab' to run One-Click Install automatically!",
            )

        self._stop = False
        self._error = ""
        self._cpu_warning = ""
        self._ready = False
        self._start_ts = time.perf_counter()
        self._status = "Loading GPU tracker..."
        self._thread = threading.Thread(
            target=self._run_external_worker,
            args=worker_env,
            name="StudioSkeletonWorker",
            daemon=True,
        )
        self._thread.start()
        return True, f"isolated:{worker_env[1].name}"

    def submit(self, rgb_bgr: np.ndarray, depth_m: np.ndarray | None, dcol: int, unmirror_input: bool = True) -> None:
        with self._cond:
            self._pending = (rgb_bgr, depth_m, int(dcol), bool(unmirror_input))
            self._cond.notify()

    def set_body_calibration(self, path: str | Path | None) -> None:
        """Hot-reload or clear `BodyCalibrationProfile` in the live worker subprocess without restarting GPU."""
        p_str = str(path) if path is not None else ""
        with self._cond:
            self._pending_calib = p_str
            self._cond.notify()

    @property
    def calib_loaded(self) -> bool:
        with self._lock:
            return self._calib_loaded

    @property
    def cpu_warning(self) -> str:
        with self._lock:
            return self._cpu_warning

    def get_latest(self) -> tuple[StudioSkeletonOverlay | None, str, str]:
        ov, _gen, st, err = self.get_latest_with_gen()
        return ov, st, err

    def get_latest_with_gen(self) -> tuple[StudioSkeletonOverlay | None, int, str, str]:
        with self._lock:
            st = self._status
            if (not self._ready) and (not self._error) and self._start_ts > 0.0:
                el = time.perf_counter() - self._start_ts
                st = f"Loading GPU tracker ({el:.1f}s)..."
            return self._latest, self._latest_gen, st, self._error

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        proc = self._proc
        if proc is not None:
            try:
                if proc.stdin:
                    if self._using_shm:
                        proc.stdin.write(struct.pack("<ii", 0, -1))
                    else:
                        proc.stdin.write(struct.pack("<IIii", 0, 0, 0, 0))
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        self._proc = None

    def _run_external_worker(self, py_exe: Path, repo_root: Path) -> None:
        from multiprocessing.shared_memory import SharedMemory

        shm: SharedMemory | None = None
        shm_rgb: np.ndarray | None = None
        shm_dep_u16: np.ndarray | None = None
        shm_dep_f32: np.ndarray | None = None
        shm_out_mv: memoryview | None = None
        out_j3: np.ndarray | None = None
        out_conf: np.ndarray | None = None
        out_j2: np.ndarray | None = None
        out_st: np.ndarray | None = None
        dep_rsz_f32: np.ndarray | None = None
        proc: subprocess.Popen[bytes] | None = None
        stderr_tail: list[str] = []
        stderr_t: threading.Thread | None = None
        try:
            try:
                shm = SharedMemory(create=True, size=_SKEL_SHM_ALLOC_BYTES)
                shm_rgb = np.ndarray((480, 640, 3), dtype=np.uint8, buffer=shm.buf, offset=0)
                shm_dep_u16 = np.ndarray((480, 640), dtype=np.uint16, buffer=shm.buf, offset=_SKEL_SHM_RGB_BYTES)
                shm_out_mv = shm.buf[_SKEL_SHM_OUT_OFFSET : _SKEL_SHM_OUT_OFFSET + _SKEL_SHM_OUT_BYTES]
                out_j3 = np.ndarray((20, 3), dtype=np.float32, buffer=shm.buf, offset=_SKEL_SHM_OUT_OFFSET + _SKEL_OUT_J3_OFF)
                out_j2 = np.ndarray((20, 2), dtype=np.float32, buffer=shm.buf, offset=_SKEL_SHM_OUT_OFFSET + _SKEL_OUT_J2_OFF)
                out_conf = np.ndarray((20,), dtype=np.float16, buffer=shm.buf, offset=_SKEL_SHM_OUT_OFFSET + _SKEL_OUT_CONF_OFF)
                out_st = np.ndarray((20,), dtype=np.uint8, buffer=shm.buf, offset=_SKEL_SHM_OUT_OFFSET + _SKEL_OUT_ST_OFF)
                self._using_shm = True
            except Exception:
                shm = None
                self._using_shm = False

            cmd = [
                str(py_exe),
                "-W", "ignore:'kononect.studio' found in sys.modules:RuntimeWarning",
                "-m", "kononect.studio",
                "--skeleton-worker",
            ]
            if shm is not None:
                cmd.extend(["--skeleton-shm", shm.name])
            if self._init_calib_path is not None:
                cmd.extend(["--body-calibration", str(self._init_calib_path)])
            env = os.environ.copy()
            # Ensure repo_root is always importable even when Studio was launched from another CWD
            old_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{old_pp}" if old_pp else str(repo_root)
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=creation_flags,
            )
            self._proc = proc
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

            def _drain_stderr(pipe: Any) -> None:
                try:
                    for raw_ln in pipe:
                        txt = raw_ln.decode("utf-8", errors="replace").strip()
                        if txt:
                            stderr_tail.append(txt)
                            if len(stderr_tail) > 12:
                                del stderr_tail[:-12]
                except Exception:
                    pass

            stderr_t = threading.Thread(target=_drain_stderr, args=(proc.stderr,), name="SkelWorkerStderr", daemon=True)
            stderr_t.start()

            def _format_worker_exit_err(prefix: str) -> str:
                rc = proc.poll() if proc is not None else None
                rc_tag = ""
                if rc is not None and rc != 0:
                    rc_u32 = rc & 0xFFFFFFFF
                    rc_tag = f" [exit 0x{rc_u32:08X}]" if rc_u32 >= 0x80000000 else f" [exit {rc}]"
                clean_tail = [ln for ln in stderr_tail if "found in sys.modules" not in ln]
                hint = " | ".join(clean_tail[-2:]) if clean_tail else (f"native crash{rc_tag}" if rc_tag else "worker stopped unexpectedly")
                log_p = _get_studio_log_path()
                return f"{prefix}{rc_tag}: {hint} (log: {log_p})"

            ready_line = proc.stdout.readline()
            if not ready_line:
                if stderr_t is not None:
                    stderr_t.join(timeout=0.5)
                raise RuntimeError(_format_worker_exit_err("Skeleton worker failed to start"))
            info = json.loads(ready_line.decode("utf-8", errors="replace"))
            if not info.get("ready", True) or info.get("gpu_error"):
                g_err = str(info.get("gpu_error") or "GPU initialization failed")
                log_p = str(info.get("log_path") or _get_studio_log_path())
                with self._lock:
                    self._status = "CPU ONLY — GPU Init Failed"
                    self._cpu_warning = f"CPU ONLY — GPU Init Failed: {g_err}"
                raise RuntimeError(f"GPU Init Failed (CPU ONLY): {g_err} (log: {log_p})")
            backend = str(info.get("backend", "sdk"))
            cpu_warns = [str(w) for w in (info.get("cpu_warnings") or []) if str(w).strip()]
            use_bin_out = bool(shm is not None and shm_out_mv is not None and int(info.get("shm_proto", 1)) >= 2)
            if shm is not None and not use_bin_out:
                shm_dep_f32 = np.ndarray((480, 640), dtype=np.float32, buffer=shm.buf, offset=_SKEL_SHM_RGB_BYTES)
            with self._lock:
                self._ready = True
                self._calib_loaded = bool(info.get("calib_loaded", False))
                if cpu_warns:
                    log_p = str(info.get("log_path") or _get_studio_log_path())
                    self._cpu_warning = f"GPU fallback to CPU active: {'; '.join(cpu_warns)} (log: {log_p})"
                elif backend.upper().startswith("CPU"):
                    self._cpu_warning = f"Running in {backend} mode (GPU not active)."
                self._status = f"Ready ({backend}) — searching..."
            trig_s = struct.Struct("<ii")
            hdr_s = struct.Struct("<IIii")
            last_done_t = 0.0
            fps_ewma = 0.0
            while True:
                with self._cond:
                    while not self._stop and self._pending is None and self._pending_calib is None:
                        self._cond.wait(timeout=0.1)
                    if self._stop:
                        break
                    calib_cmd = self._pending_calib
                    self._pending_calib = None
                    job = None if calib_cmd is not None else self._pending
                    if job is not None:
                        self._pending = None
                if calib_cmd is not None:
                    p_bytes = calib_cmd.encode("utf-8")
                    if shm_rgb is not None and shm_dep_u16 is not None:
                        proc.stdin.write(trig_s.pack(len(p_bytes), _SKEL_FLAG_CALIB_CTRL))
                        if p_bytes:
                            proc.stdin.write(p_bytes)
                        proc.stdin.flush()
                    else:
                        proc.stdin.write(hdr_s.pack(0, len(p_bytes), 0, _SKEL_FLAG_CALIB_CTRL))
                        if p_bytes:
                            proc.stdin.write(p_bytes)
                        proc.stdin.flush()
                    if use_bin_out and shm_out_mv is not None and out_j3 is not None and out_conf is not None and out_j2 is not None and out_st is not None:
                        ack_raw = _read_exact(proc.stdout, _SKEL_OUT_ACK_STRUCT.size)
                        if len(ack_raw) < _SKEL_OUT_ACK_STRUCT.size:
                            if not self._stop:
                                raise RuntimeError(_format_worker_exit_err("Skeleton worker exited during calib reload"))
                            break
                        _, _, _, cal_loaded, _, _ = _read_skel_shm_output(
                            shm_out_mv, out_j3, out_conf, out_j2, out_st, backend=backend, fps=fps_ewma
                        )
                        with self._lock:
                            self._calib_loaded = cal_loaded
                    else:
                        ack_line = proc.stdout.readline()
                        if not ack_line:
                            if not self._stop:
                                raise RuntimeError(_format_worker_exit_err("Skeleton worker exited during calib reload"))
                            break
                        ack = json.loads(ack_line.decode("utf-8", errors="replace"))
                        with self._lock:
                            self._calib_loaded = bool(ack.get("calib_loaded", False))
                    continue
                if job is None:
                    continue
                rgb, dep, dcol, unmir = job
                if shm_rgb is not None and shm_dep_u16 is not None:
                    if use_bin_out:
                        if dep is not None and (dep.shape[:2] != (480, 640) or dep.dtype != np.float32) and dep.dtype != np.uint16:
                            if dep_rsz_f32 is None:
                                dep_rsz_f32 = np.empty((480, 640), dtype=np.float32)
                        has_dep = _pack_skel_shm_input(
                            rgb, dep, shm_rgb, shm_dep_u16, flip_x=unmir, dep_rsz_f32=dep_rsz_f32
                        )
                        flags = (
                            (_SKEL_FLAG_UNMIRROR if unmir else 0)
                            | (_SKEL_FLAG_HAS_DEPTH if has_dep else 0)
                            | (_SKEL_FLAG_PREFLIPPED if unmir else 0)
                        )
                    else:
                        # Legacy shm_proto=1 (v3.6.0 SDK worker): unflipped RGB + FP32 meters depth, no pre-flip flag!
                        assert shm_dep_f32 is not None
                        if rgb.shape[:2] == (480, 640):
                            cv2.copyTo(rgb, None, shm_rgb)
                        else:
                            cv2.resize(rgb, (640, 480), dst=shm_rgb, interpolation=cv2.INTER_LINEAR)
                        has_dep = dep is not None and dep.size > 0
                        if has_dep:
                            assert dep is not None
                            if dep.dtype == np.uint16:
                                d_u = dep if dep.shape[:2] == (480, 640) else cv2.resize(dep, (640, 480), interpolation=cv2.INTER_NEAREST)
                                cv2.multiply(d_u, 0.001, dst=shm_dep_f32, dtype=cv2.CV_32F)
                            elif dep.shape[:2] == (480, 640) and dep.dtype == np.float32:
                                cv2.copyTo(dep if dep.flags.c_contiguous else np.ascontiguousarray(dep), None, shm_dep_f32)
                            else:
                                d_f = dep if dep.dtype == np.float32 else dep.astype(np.float32, copy=False)
                                cv2.resize(d_f, (640, 480), dst=shm_dep_f32, interpolation=cv2.INTER_NEAREST)
                        flags = (_SKEL_FLAG_UNMIRROR if unmir else 0) | (_SKEL_FLAG_HAS_DEPTH if has_dep else 0)
                    proc.stdin.write(trig_s.pack(int(dcol), flags))
                    proc.stdin.flush()
                else:
                    r640 = np.ascontiguousarray(cv2.resize(rgb, (640, 480)) if rgb.shape[:2] != (480, 640) else rgb)
                    rgb_b = r640.tobytes()
                    if dep is not None and dep.size > 0:
                        tmp_u16 = np.empty((480, 640), dtype=np.uint16)
                        if dep.dtype == np.uint16:
                            if dep.shape[:2] == (480, 640):
                                cv2.copyTo(dep, None, tmp_u16)
                            else:
                                cv2.resize(dep, (640, 480), dst=tmp_u16, interpolation=cv2.INTER_NEAREST)
                        else:
                            d640 = cv2.resize(dep.astype(np.float32, copy=False), (640, 480), interpolation=cv2.INTER_NEAREST) if dep.shape[:2] != (480, 640) else dep.astype(np.float32, copy=False)
                            cv2.multiply(d640, 1000.0, dst=tmp_u16, dtype=cv2.CV_16U)
                            cv2.threshold(tmp_u16, 65534, 0, cv2.THRESH_TOZERO_INV, dst=tmp_u16)
                        dep_b = tmp_u16.tobytes()
                    else:
                        dep_b = b""
                    proc.stdin.write(hdr_s.pack(len(rgb_b), len(dep_b), int(dcol), _SKEL_FLAG_UNMIRROR if unmir else 0))
                    proc.stdin.write(rgb_b)
                    if dep_b:
                        proc.stdin.write(dep_b)
                    proc.stdin.flush()

                if use_bin_out and shm_out_mv is not None and out_j3 is not None and out_conf is not None and out_j2 is not None and out_st is not None:
                    ack_raw = _read_exact(proc.stdout, _SKEL_OUT_ACK_STRUCT.size)
                    if len(ack_raw) < _SKEL_OUT_ACK_STRUCT.size:
                        if not self._stop:
                            raise RuntimeError(_format_worker_exit_err("Skeleton worker exited"))
                        break
                    t_done = time.perf_counter()
                    if last_done_t > 0.0:
                        dt_cad = t_done - last_done_t
                        if 0.001 <= dt_cad <= 1.0:
                            inst = 1.0 / dt_cad
                            fps_ewma = inst if fps_ewma <= 0.0 else (0.8 * fps_ewma + 0.2 * inst)
                        elif dt_cad > 1.0:
                            fps_ewma = 0.0
                    last_done_t = t_done
                    _, _, ov_bin, cal_loaded, _, _ = _read_skel_shm_output(
                        shm_out_mv, out_j3, out_conf, out_j2, out_st, backend=backend, fps=fps_ewma
                    )
                    if ov_bin is None:
                        continue
                    with self._lock:
                        self._latest = ov_bin
                        self._latest_gen += 1
                        self._calib_loaded = cal_loaded
                        self._status = f"{ov_bin.backend} ({ov_bin.infer_ms:.1f} ms)" if ov_bin.active else f"{ov_bin.backend} (searching...)"
                else:
                    res_line = proc.stdout.readline()
                    if not res_line:
                        if not self._stop:
                            raise RuntimeError(_format_worker_exit_err("Skeleton worker exited"))
                        break
                    t_done = time.perf_counter()
                    if last_done_t > 0.0:
                        dt_cad = t_done - last_done_t
                        if 0.001 <= dt_cad <= 1.0:
                            inst = 1.0 / dt_cad
                            fps_ewma = inst if fps_ewma <= 0.0 else (0.8 * fps_ewma + 0.2 * inst)
                        elif dt_cad > 1.0:
                            fps_ewma = 0.0
                    last_done_t = t_done
                    res = json.loads(res_line.decode("utf-8", errors="replace"))
                    ov = StudioSkeletonOverlay(
                        joints_3d=np.asarray(res["j3"], dtype=np.float32),
                        joints_2d=np.asarray(res["j2"], dtype=np.float32),
                        states=tuple(res["states"]),
                        active=bool(res["active"]),
                        torso_z=float(res["torso_z"]),
                        infer_ms=float(res["infer_ms"]),
                        backend=str(res.get("backend", backend)),
                        fps=fps_ewma,
                        lr_swapped=True,
                    )
                    with self._lock:
                        self._latest = ov
                        self._latest_gen += 1
                        if "calib_loaded" in res:
                            self._calib_loaded = bool(res["calib_loaded"])
                        self._status = f"{ov.backend} ({ov.infer_ms:.1f} ms)" if ov.active else f"{ov.backend} (searching...)"
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._status = "Worker error"
        finally:
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            self._proc = None
            if shm_out_mv is not None:
                try:
                    shm_out_mv.release()
                except Exception:
                    pass
            del shm_rgb, shm_dep_u16, shm_dep_f32, shm_out_mv, out_j3, out_conf, out_j2, out_st
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass




def _run_multikinect_skeleton_worker_stdio(
    shm_name: str,
    num_cams: int = 2,
    rig_calibration: str = "",
    cams_json: str = "",
) -> int:
    """Isolated zero-GIL Heterogeneous Multi-Camera (N Kinects + M Webcams/PS3 Eyes) Skeleton + Cloud worker."""
    proto_out = sys.stdout.buffer
    orig_stderr = sys.stderr
    sys.stdout = orig_stderr

    _log_fh = None
    _log_path = _get_studio_log_path()
    try:
        import faulthandler

        _log_fh = open(_log_path, "a", encoding="utf-8", buffering=1)
        _log_fh.write(f"\n=== Kononect Studio Multikonnect Skeleton Worker start (N={num_cams}, {time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
        faulthandler.enable(file=_log_fh, all_threads=True)
    except Exception:
        _log_fh = None

    def _wlog(msg: str) -> None:
        if _log_fh is not None:
            try:
                _log_fh.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
                _log_fh.flush()
            except Exception:
                pass

    try:
        from kononect.precompile import precompile_runtime
        precompile_runtime(include_capture=False, include_tracker=True, include_multikonnect=True, announce_launch=False, verbose=False)
    except Exception:
        pass

    from kononect.amethyst_stream import AmethystStream, aimed_ahead_s
    from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
    from kononect.multikonnect.sources import CallbackCameraNode
    try:
        from kononect.gpu_runtime import GpuInitializationError
    except Exception:
        GpuInitializationError = RuntimeError  # type: ignore[misc,assignment]

    # Support ANY number of mixed devices (N >= 1 Kinects + M >= 0 Webcams/PS3 Eyes — zero hardcoded 8-cam cap!)
    parsed_descs: list[dict[str, Any]] = []
    if cams_json and str(cams_json).strip():
        try:
            raw_d = json.loads(cams_json)
            if isinstance(raw_d, list) and len(raw_d) >= 2:
                parsed_descs = [d for d in raw_d if isinstance(d, dict)]
        except Exception:
            parsed_descs = []
    n_slots = max(2, len(parsed_descs) if parsed_descs else int(num_cams))
    if not parsed_descs:
        parsed_descs = [
            {"cam_id": f"kinect{i}", "modality": "rgbd", "label": f"Kinect(kinect{i})"}
            for i in range(n_slots)
        ]
    cam_ids = [str(d.get("cam_id", f"cam{i}")) for i, d in enumerate(parsed_descs)]
    calib_path = Path(rig_calibration) if (rig_calibration and str(rig_calibration).strip()) else None
    loaded_cal: RigCalibration | None = None
    if calib_path is not None and calib_path.is_file():
        try:
            cand = RigCalibration.load(calib_path)
            cand = cand.for_cameras({cid: str(d.get("port", "")) for cid, d in zip(cam_ids, parsed_descs)})
            if all(cid in cand.cameras for cid, d in zip(cam_ids, parsed_descs) if str(d.get("modality", "rgbd")).lower() != CameraModality.RGB.value):
                loaded_cal = cand
        except Exception:
            loaded_cal = None

    # Build lightweight CallbackCameraNodes matching the live Kinects, PS3 Eyes, and USB Webcams
    default_exts = default_multikinect_extrinsics(n_slots, STUDIO_RIG_PLACEMENTS[0])
    nodes: list[CallbackCameraNode] = []
    for i, desc in enumerate(parsed_descs):
        cid = cam_ids[i]
        mod = CameraModality(str(desc.get("modality", "rgbd")).lower())
        if loaded_cal is not None and cid in loaded_cal.cameras:
            intr = loaded_cal.cameras[cid].intrinsics
            ext = loaded_cal.cameras[cid].extrinsics
        else:
            if all(k in desc for k in ("width", "height", "fx", "fy", "cx", "cy")):
                intr = CameraIntrinsics(
                    width=int(desc["width"]),
                    height=int(desc["height"]),
                    fx=float(desc["fx"]),
                    fy=float(desc["fy"]),
                    cx=float(desc["cx"]),
                    cy=float(desc["cy"]),
                )
            elif mod == CameraModality.RGB:
                intr = CameraIntrinsics.default_pinhole(640, 480, hfov_deg=68.0)
            else:
                intr = CameraIntrinsics.kinect_rgb_vga()
            ext = CameraExtrinsics.identity_kononect_world() if i == 0 else default_exts[i]
        nodes.append(
            CallbackCameraNode(
                cam_id=cid,
                modality=mod,
                intrinsics=intr,
                extrinsics=ext,
                provider=None,
                label=str(desc.get("label", cid)),
            )
        )
        nodes[-1].port = str(desc.get("port", ""))
        nodes[-1].placed = i == 0 or (loaded_cal is not None and cid in loaded_cal.cameras)
    rig = MultikonnectRig(nodes, calibration=loaded_cal, require_depth_anchor=True)
    # Depth comes as the Kinect took it. Studio's main process learns the same correction for its display and keeps the file.
    registration = DepthRegistration(calib_path.parent / "depth_registration.json" if calib_path is not None else None)
    registration.save_path = None
    try:
        tracker = MultikonnectTracker(
            rig,
            quality="balanced",
            gpu="auto",
            use_cloud_fusion=True,
            tracking_detail="feet",
            allow_cpu_fallback=False,
            auto_recalibrate=True,
            depth_registration=registration,
            calibration_save_path=str(calib_path) if calib_path is not None else None,
        )
    except GpuInitializationError as gpu_exc:
        _wlog(f"[ERROR] Multi-Kinect GPU INITIALIZATION FAILED — CPU ONLY: {gpu_exc}")
        proto_out.write(
            (
                json.dumps({
                    "ready": False,
                    "gpu_error": str(gpu_exc),
                    "cpu_only": True,
                    "backend": "CPU ONLY (GPU INIT FAILED)",
                    "log_path": str(_log_path),
                }) + "\n"
            ).encode("utf-8")
        )
        proto_out.flush()
        return 3

    registration.device_id = tracker.gpu_profile.device_id if tracker.gpu_profile is not None else 0
    if loaded_cal is None:
        # Automatically arm zero-prop background self-calibration on secondary Kinects so moving for ~2-3s aligns clouds!
        tracker.trigger_recalibrate()
    else:
        for nd in nodes:                                          # cameras that have been added since; the others keep their places
            if not nd.placed:
                tracker.trigger_recalibrate(nd.cam_id)

    backend = str(getattr(tracker, "active_backend_display", "MK-GPU"))
    amethyst = AmethystStream(_wlog)
    cpu_warnings = list(tracker.get_cpu_fallback_warnings()) if hasattr(tracker, "get_cpu_fallback_warnings") else []
    _wlog(f"Multi-Kinect worker ready: cams={cam_ids} backend={backend} loaded_cal={loaded_cal is not None}")
    proto_out.write(
        (
            json.dumps({
                "ready": True,
                "backend": backend,
                "rig_calibrated": loaded_cal is not None,
                "cpu_warnings": cpu_warnings,
                "log_path": str(_log_path),
                "mailbox": True,
            }) + "\n"
        ).encode("utf-8")
    )
    proto_out.flush()

    mailbox = PictureMailbox(n_slots, shm_name)
    letters: dict[int, Letter] = {}                               # the picture of each camera that is in use
    deps_f32 = [np.empty((480, 640), dtype=np.float32) for _ in range(n_slots)]
    last_recal_counts: dict[str, int] = {cid: 0 for cid in cam_ids}
    from kononect.multikonnect.input_recorder import InputRecorder

    from kononect.pose_stream import PoseWriter

    recorder = InputRecorder(calib_path.parent) if calib_path is not None else None
    stream = PoseWriter()                                         # for everybody who needs a pose more often than there are pictures
    dep_intr = CameraIntrinsics.kinect_depth_vga()
    orders: SimpleQueue[str] = SimpleQueue()

    def listen() -> None:
        for raw_line in iter(sys.stdin.buffer.readline, b""):
            orders.put(str(json.loads(raw_line.decode("utf-8", errors="replace")).get("cmd", "")))
        orders.put("stop")                                        # Studio is gone

    threading.Thread(target=listen, name="Orders", daemon=True).start()
    seen_since: float | None = None
    try:
        while True:
            cmd = "" if orders.empty() else orders.get()
            if cmd == "stop":
                break
            if cmd == "recalibrate":
                tracker.trigger_recalibrate()
            elif cmd == "reset_bg" and hasattr(tracker, "reset_splat_background"):
                tracker.reset_splat_background()
            # The newest pictures of all cameras. Nobody has to be asked for them, and none waits for another.
            picked = [si for si in range(n_slots) if mailbox.newest(si) != (letters[si].serial if si in letters else 0)]
            if not picked:
                time.sleep(0.0005)
                continue
            now_ts = time.perf_counter()
            for si in picked:
                letter = mailbox.take(si)
                if letter is not None:
                    letters[si] = letter
                    if letter.depth_mm is not None:
                        cv2.multiply(letter.depth_mm, 0.001, dst=deps_f32[si], dtype=cv2.CV_32F)
            obs_map: dict[str, CameraObservation] = {}
            for si, letter in letters.items():
                cid = cam_ids[si]
                node = rig.nodes.get(cid)
                if node is None:
                    continue
                has_dep = letter.depth_mm is not None and node.modality != CameraModality.RGB
                obs_map[cid] = CameraObservation(
                    cam_id=cid,
                    modality=CameraModality.RGB if not has_dep else CameraModality.DEPTH if letter.rgb is None else CameraModality.RGBD,
                    timestamp=min(letter.ts, now_ts) if letter.ts > 0.0 else now_ts,
                    intrinsics=node.intrinsics,
                    extrinsics=node.extrinsics,
                    rgb_bgr=letter.rgb,
                    depth_m=deps_f32[si] if has_dep else None,
                    depth_intrinsics=dep_intr if has_dep else None,
                    dcol=letter.dcol,
                    flip_depth_x=False,
                    fps=letter.fps,
                    seq=letter.serial,
                    depth_is_kinect_ir=bool(has_dep and "kinect" in cid.lower()),
                    depth_timestamp=min(letter.depth_ts, now_ts) if has_dep and letter.depth_ts > 0.0 else None,
                    readout_s=letter.readout,
                    depth_readout_s=letter.depth_readout,
                )

            mv = MultiViewFrame(timestamp=now_ts, observations=obs_map, max_skew_ms=0.0)
            t0 = time.perf_counter()
            skel = tracker.step(mv)
            stream.publish(tracker.movement(skel))
            if skel.active and seen_since != 0.0:
                # By now everything is loaded that will stay. Python would look through all of it for garbage again and again, and
                # every time the poses would stand still for 0.1-0.2 s.
                seen_since = seen_since or now_ts
                if now_ts - seen_since > 3.0:
                    gc.freeze()
                    seen_since = 0.0
            dt_ms = (time.perf_counter() - t0) * 1000.0
            amethyst.publish(skel, ahead_s=aimed_ahead_s(tracker))     # before anything changes the aim
            # The pose is for the moment at which it will be handed back
            tracker.body.ahead_s += 0.1 * (min(time.perf_counter() + 0.001 - now_ts, 0.05) - tracker.body.ahead_s)
            if recorder is not None:
                recorder.step(obs_map, now_ts, skel, {"ms": round(dt_ms, 2), "began": t0, "depth_lined_up": False})

            # Build 26-joint (20 core + 6 cloud-fitted feet) World 3D payload!
            if skel.feet_3d is not None and skel.feet_2d is not None and skel.feet_conf is not None and skel.feet_3d.shape == (6, 3):
                j3_out = np.vstack([skel.joints_3d[:20], skel.feet_3d[:6]]).astype(np.float32)
                j2_out = np.vstack([skel.joints_2d[:20], skel.feet_2d[:6]]).astype(np.float32)
                st_out = list(skel.states[:20]) + [
                    "VISIBLE" if float(skel.feet_conf[k]) >= 0.30 else "OCCLUDED" for k in range(6)
                ]
                cf_out = np.concatenate([skel.confidence[:20], skel.feet_conf[:6]]).astype(np.float32)
            else:
                j3_out = skel.joints_3d[:20].astype(np.float32)
                j2_out = skel.joints_2d[:20].astype(np.float32)
                st_out = list(skel.states[:20])
                cf_out = skel.confidence[:20].astype(np.float32)

            # Check if AutoRecalibrator solved/healed any camera extrinsics -> stream live back to Studio!
            health = tracker.get_camera_health()
            updated_exts: dict[str, dict[str, Any]] = {}
            recal_summary: dict[str, dict[str, Any]] = {}
            for cid_h, hst in health.items():
                recal_summary[cid_h] = {
                    "state": hst.state,
                    "collected": int(hst.collected_pts),
                    "target": int(hst.target_pts),
                    "rmse": round(float(hst.last_healed_rmse_px), 2),
                }
                if int(hst.recal_count) > last_recal_counts.get(cid_h, 0):
                    last_recal_counts[cid_h] = int(hst.recal_count)
                    nd_h = rig.nodes.get(cid_h)
                    if nd_h is not None:
                        updated_exts[cid_h] = nd_h.extrinsics.to_dict()

            rep_cf = tracker.last_cloud_fit_report
            payload: dict[str, Any] = {
                "active": bool(skel.active),
                "torso_z": round(float(skel.torso_z), 3),
                "infer_ms": round(dt_ms, 2),
                "backend": str(getattr(tracker, "active_backend_display", backend)),
                "states": st_out,
                "j3": np.round(j3_out, 4).tolist(),
                "j2": np.round(j2_out, 1).tolist(),
                "conf": np.round(cf_out, 3).tolist(),
                "cloud_pts": int(rep_cf.n_fg_points) if rep_cf is not None else 0,
                "cloud_cams": dict(tracker.last_cloud_cam_counts),
                "recal": recal_summary,
            }
            if updated_exts:
                payload["updated_extrinsics"] = updated_exts
            proto_out.write((json.dumps(payload) + "\n").encode("utf-8"))
            proto_out.flush()
    finally:
        letters.clear()
        stream.close()
        try:
            mailbox.close()
        except Exception:
            pass
        amethyst.close()
        tracker.close()
        if _log_fh is not None:
            try:
                import faulthandler
                faulthandler.disable()
            except Exception:
                pass
            try:
                _log_fh.close()
            except Exception:
                pass
    return 0


class _StudioMultiSkeletonRunner:
    """Async isolated Heterogeneous Multi-Camera (N Kinects + M Webcams/PS3 Eyes) skeleton + cloud worker."""

    def __init__(
        self,
        num_cams: int,
        rig_calibration_path: Path | None = None,
        preferred_install_dir: Path | None = None,
        cam_descriptors: list[dict[str, Any]] | None = None,
    ) -> None:
        self._cam_descriptors: list[dict[str, Any]] = list(cam_descriptors) if cam_descriptors else []
        self._num_cams = max(2, len(self._cam_descriptors) if self._cam_descriptors else int(num_cams))
        self._rig_calib_path = rig_calibration_path
        self._preferred = preferred_install_dir
        self._lock = threading.Lock()
        self._stop = False
        self._mail: PictureMailbox | None = None
        self._mail_lock = threading.Lock()
        self._stream: PoseStream | None = None
        self._slots = {str(d.get("cam_id", f"cam{i}")): i for i, d in enumerate(self._cam_descriptors)} or {f"kinect{i}": i for i in range(self._num_cams)}
        self._mailed: dict[int, tuple[float, float]] = {}
        self._orders: list[str] = []
        self._latest: StudioSkeletonOverlay | None = None
        self._latest_gen: int = 0
        self.on_pose: Callable[[], None] | None = None            # called from the worker's thread after every pose
        self._latest_cloud_pts: int = 0
        self._latest_recal_info: dict[str, dict[str, Any]] = {}
        self._pending_extrinsics: dict[str, CameraExtrinsics] = {}
        self._ready: bool = False
        self._start_ts: float = 0.0
        self._status: str = "Loading Multi-Kinect GPU tracker..."
        self._error: str = ""
        self._cpu_warning: str = ""
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def generation(self) -> int:
        """Changes with every pose."""
        return self._latest_gen

    @property
    def calib_loaded(self) -> bool:
        return False

    @property
    def cpu_warning(self) -> str:
        with self._lock:
            return self._cpu_warning

    def start(self) -> tuple[bool, str]:
        worker_env: tuple[Path, Path] | None = None
        repo_root = Path(__file__).resolve().parent.parent
        if not getattr(sys, "frozen", False):
            try:
                import importlib.util
                if importlib.util.find_spec("onnxruntime") is not None and _has_pose_models(repo_root / "models"):
                    worker_env = (Path(sys.executable), repo_root)
            except Exception:
                worker_env = None
        if worker_env is None:
            worker_env = _discover_external_sdk_worker(self._preferred)
        if worker_env is None:
            return (
                False,
                "Multi-Kinect skeleton tracking requires the Kononect SDK & FP16 ONNX models.\n\n"
                "Click 'Open Install Tab' to run One-Click Install automatically!",
            )
        if not (worker_env[1] / "kononect" / "pose_stream.py").is_file():
            return False, "The installed Kononect SDK is older than this Studio and cannot work with it.\n\nClick 'Open Install Tab' to update it."
        self._stop = False
        self._error = ""
        self._cpu_warning = ""
        self._ready = False
        self._start_ts = time.perf_counter()
        self._status = f"Loading {self._num_cams}-Kinect GPU tracker..."
        self._thread = threading.Thread(
            target=self._run_worker,
            args=worker_env,
            name="StudioMultiSkeletonWorker",
            daemon=True,
        )
        self._thread.start()
        return True, f"multikinect:{self._num_cams}"

    def submit_views(self, views: list[StudioCameraView]) -> None:
        """Put new pictures into the tracker's mailbox. Takes as long as copying them; call it from one thread at a time."""
        with self._mail_lock:
            mail = self._mail
            if mail is None:
                return
            for vw in views:
                si = self._slots.get(vw.cam_id)
                if si is None:
                    si = self._slots[vw.cam_id] = len(self._slots)
                when = (float(vw.ts), float(vw.depth_ts))
                if si >= self._num_cams or (when[0] > 0.0 and when == self._mailed.get(si)):
                    continue
                self._mailed[si] = when
                mail.put(
                    si,
                    vw.rgb_bgr if vw.rgb_bgr is not None and vw.rgb_bgr.size > 0 else None,
                    vw.depth_m if vw.depth_m is not None and vw.depth_m.size > 0 else None,
                    ts=when[0], depth_ts=when[1], readout=vw.readout_s, depth_readout=vw.depth_readout_s,
                    fps=max(vw.rgb_fps, vw.depth_fps, 30.0), dcol=vw.dcol,
                )

    def _order(self, cmd: str) -> None:
        with self._lock:
            if not self._ready or self._proc is None or self._proc.stdin is None:
                self._orders.append(cmd)                          # once it runs
                return
            try:
                self._proc.stdin.write((json.dumps({"cmd": cmd}) + "\n").encode("utf-8"))
                self._proc.stdin.flush()
            except OSError:
                pass

    def trigger_recalibrate(self) -> None:
        self._order("recalibrate")

    def reset_splat_background(self) -> None:
        self._order("reset_bg")

    def pop_updated_extrinsics(self) -> dict[str, CameraExtrinsics]:
        with self._lock:
            out = dict(self._pending_extrinsics)
            self._pending_extrinsics.clear()
            return out

    def get_latest_with_gen(self) -> tuple[StudioSkeletonOverlay | None, int, str, str]:
        with self._lock:
            st = self._status
            if (not self._ready) and (not self._error) and self._start_ts > 0.0:
                el = time.perf_counter() - self._start_ts
                st = f"Loading {self._num_cams}-Kinect GPU tracker ({el:.1f}s)..."
            return self._latest, self._latest_gen, st, self._error

    def pose_at(self, t: float) -> np.ndarray | None:
        """World joints at the time `t` by `time.perf_counter`, or None if nobody is tracked. Any thread may ask, as often as it likes."""
        try:
            if self._stream is None:
                if not self._ready:
                    return None
                self._stream = PoseStream()
            p = self._stream.pose(t)
        except (OSError, TypeError):                              # the tracker is not there yet, or is being stopped
            return None
        return p.joints if p is not None and p.active else None

    def get_cloud_and_recal_status(self) -> tuple[int, dict[str, dict[str, Any]]]:
        with self._lock:
            return self._latest_cloud_pts, {k: dict(v) for k, v in self._latest_recal_info.items()}

    def stop(self) -> None:
        self._stop = True
        proc = self._proc
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.write(b'{"cmd":"stop"}\n')
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.2)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        self._proc = None
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()

    def _run_worker(self, py_exe: Path, repo_root: Path) -> None:
        mail: PictureMailbox | None = None
        proc: subprocess.Popen[bytes] | None = None
        stderr_tail: list[str] = []
        try:
            mail = PictureMailbox(self._num_cams)
            with self._mail_lock:
                self._mail, self._mailed = mail, {}
            cmd = [
                str(py_exe),
                "-W", "ignore:'kononect.studio' found in sys.modules:RuntimeWarning",
                "-m", "kononect.studio",
                "--multikinect-skeleton-worker",
                "--multikinect-shm", mail.name,
                "--multikinect-cams", str(self._num_cams),
            ]
            if self._cam_descriptors:
                cmd.extend(["--multikinect-cams-json", json.dumps(self._cam_descriptors)])
            if self._rig_calib_path is not None:
                cmd.extend(["--rig-calibration", str(self._rig_calib_path)])
            env = os.environ.copy()
            old_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{old_pp}" if old_pp else str(repo_root)
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=creation_flags,
            )
            self._proc = proc
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

            def _drain(pipe: Any) -> None:
                try:
                    for raw_ln in pipe:
                        txt = raw_ln.decode("utf-8", errors="replace").strip()
                        if txt:
                            stderr_tail.append(txt)
                            if len(stderr_tail) > 12:
                                del stderr_tail[:-12]
                except Exception:
                    pass

            threading.Thread(target=_drain, args=(proc.stderr,), name="MultiSkelStderr", daemon=True).start()
            ready_line = proc.stdout.readline()
            if not ready_line:
                raise RuntimeError("Multi-Kinect worker failed to start: " + " | ".join(stderr_tail[-2:]))
            info = json.loads(ready_line.decode("utf-8", errors="replace"))
            if not info.get("ready", True) or info.get("gpu_error"):
                g_err = str(info.get("gpu_error") or "GPU init failed")
                with self._lock:
                    self._status = "CPU ONLY — GPU Init Failed"
                    self._cpu_warning = f"CPU ONLY — GPU Init Failed: {g_err}"
                raise RuntimeError(f"GPU Init Failed (CPU ONLY): {g_err}")
            if not info.get("mailbox"):
                raise RuntimeError("The installed Kononect SDK is older than this Studio. Please update it in the Install tab.")
            backend = str(info.get("backend", "MK-GPU"))
            cpu_warns = [str(w) for w in (info.get("cpu_warnings") or []) if str(w).strip()]
            with self._lock:
                self._ready = True
                if cpu_warns:
                    self._cpu_warning = f"GPU fallback to CPU active: {'; '.join(cpu_warns)}"
                self._status = f"Ready ({backend}) — fusing {self._num_cams} Kinects..."

            last_done_t = 0.0
            fps_ewma = 0.0
            waiting, self._orders = self._orders, []
            for order in waiting:
                self._order(order)
            while not self._stop:
                res_line = proc.stdout.readline()
                if not res_line:
                    if not self._stop:
                        raise RuntimeError("Multi-Kinect worker exited: " + " | ".join(stderr_tail[-2:]))
                    break
                t_done = time.perf_counter()
                if last_done_t > 0.0:
                    dt_c = t_done - last_done_t
                    if 0.001 <= dt_c <= 1.0:
                        inst = 1.0 / dt_c
                        fps_ewma = inst if fps_ewma <= 0.0 else (0.8 * fps_ewma + 0.2 * inst)
                last_done_t = t_done

                res = json.loads(res_line.decode("utf-8", errors="replace"))
                j3_a = np.asarray(res["j3"], dtype=np.float32)
                j2_a = np.asarray(res["j2"], dtype=np.float32)
                cf_a = np.asarray(res.get("conf", [0.0] * len(j3_a)), dtype=np.float32)
                ov = StudioSkeletonOverlay(
                    joints_3d=j3_a,
                    joints_2d=j2_a,
                    states=tuple(res["states"]),
                    active=bool(res["active"]),
                    torso_z=float(res["torso_z"]),
                    infer_ms=float(res["infer_ms"]),
                    backend=str(res.get("backend", backend)),
                    fps=fps_ewma,
                    conf=cf_a,
                    tracking_detail="feet" if j3_a.shape[0] >= 26 else "basic",
                )
                upd_exts = res.get("updated_extrinsics") or {}
                c_pts = int(res.get("cloud_pts", 0))
                rec_info = res.get("recal") or {}
                with self._lock:
                    self._latest = ov
                    self._latest_gen += 1
                    self._latest_cloud_pts = c_pts
                    tell = self.on_pose
                    self._latest_recal_info = rec_info
                    for cid_u, ext_d in upd_exts.items():
                        try:
                            self._pending_extrinsics[cid_u] = CameraExtrinsics.from_dict(ext_d)
                        except Exception:
                            pass
                    if ov.active:
                        self._status = f"{ov.backend} ({ov.infer_ms:.1f}ms · {c_pts} cloud pts)"
                    else:
                        self._status = f"{ov.backend} (searching {self._num_cams} Kinects...)"
                if tell is not None:
                    tell()
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._status = "Multi-Kinect worker error"
        finally:
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            self._proc = None
            with self._mail_lock:
                self._mail = None
            if mail is not None:
                mail.close()


class _StudioCalibratorWorker:
    """Background 360-degree TurnaroundBodyCalibrator worker (keeps GUI _tick <0.5ms even during Numba JIT / pure-Python!)."""

    def __init__(self, on_update: Any = None, dcol: int = 0) -> None:
        self._on_update = on_update
        self._init_dcol = int(dcol)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._busy = False
        self._finalize_req = False
        self._finished = False
        self._pending: tuple[np.ndarray, np.ndarray | None, int] | None = None
        self._dep_buf: np.ndarray | None = None
        self._overlay = StudioCalibrationOverlay(active=True, guidance="Stand upright and turn slowly in a circle")
        self._gen = 1
        self._final_profile: Any = None
        self._error: str = ""
        self._thread = threading.Thread(target=self._loop, name="StudioCalibratorWorker", daemon=True)
        self._thread.start()

    def submit(self, depth_m: np.ndarray, joints_3d_hint: np.ndarray | None, dcol: int) -> bool:
        """Non-blocking latest-frame submit (drops when busy so GUI never stalls or builds backlog)."""
        with self._cond:
            if self._stop or self._finished or self._finalize_req or self._busy or self._pending is not None:
                return False
            if self._dep_buf is None or self._dep_buf.shape != depth_m.shape or self._dep_buf.dtype != np.float32:
                self._dep_buf = np.empty(depth_m.shape, dtype=np.float32)
            if depth_m.dtype == np.float32:
                cv2.copyTo(depth_m, None, self._dep_buf)
            else:
                self._dep_buf[...] = depth_m.astype(np.float32, copy=False)
            j_copy = np.array(joints_3d_hint, dtype=np.float32, copy=True) if joints_3d_hint is not None else None
            self._pending = (self._dep_buf, j_copy, int(dcol))
            self._cond.notify()
            return True

    def request_finalize(self) -> None:
        with self._cond:
            if not self._finished and not self._stop:
                self._finalize_req = True
                self._pending = None
                self._cond.notify()

    def poll(self) -> tuple[StudioCalibrationOverlay, int, Any, str, bool]:
        with self._lock:
            return self._overlay, self._gen, self._final_profile, self._error, self._finished

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        self._thread.join(timeout=1.5)

    def _emit_update(self) -> None:
        cb = self._on_update
        if cb is not None:
            try:
                cb()
            except Exception:
                pass

    def _loop(self) -> None:
        try:
            # Lazy import preserves instant Studio startup and STUDIO_LIGHTWEIGHT_PURITY_OK!
            from .silhouette_skeleton import DepthCameraIntrinsics, TurnaroundBodyCalibrator

            cur_dcol = self._init_dcol
            cal = TurnaroundBodyCalibrator(
                intrinsics=DepthCameraIntrinsics.kinect_ir_vga(dcol=cur_dcol, flip_depth_x=False),
                use_motion_lock=True,
            )
            min_fps = int(cal.min_frames_per_sector)
            while True:
                with self._cond:
                    while not self._stop and not self._finalize_req and self._pending is None:
                        self._cond.wait(timeout=0.1)
                    if self._stop:
                        return
                    do_fin = self._finalize_req
                    job = None if do_fin else self._pending
                    self._pending = None
                    if job is not None:
                        self._busy = True

                if do_fin:
                    prof = cal.finalize() if cal.total_samples > 0 else None
                    with self._lock:
                        self._final_profile = prof
                        self._finished = True
                        self._gen += 1
                    self._emit_update()
                    return

                assert job is not None
                dep_m, j3_hint, dcol = job
                try:
                    if dcol != cur_dcol:
                        cur_dcol = int(dcol)
                        cal.intrinsics = DepthCameraIntrinsics.kinect_ir_vga(dcol=cur_dcol, flip_depth_x=False)
                    prog = cal.update(dep_m, joints_3d_hint=j3_hint)
                    ov = StudioCalibrationOverlay(
                        active=True,
                        sector_counts=tuple(int(x) for x in prog.sector_counts),
                        min_frames_per_sector=min_fps,
                        sectors_covered=int(prog.sectors_covered),
                        total_sectors=len(prog.sector_counts),
                        current_sector=int(prog.sector_idx),
                        yaw_deg=float(prog.yaw_deg),
                        progress_pct=float(prog.progress_pct),
                        ready_to_finalize=bool(prog.ready_to_finalize),
                        guidance=str(prog.guidance),
                        estimated_height_m=float(prog.estimated_height_m),
                        frames_used=int(cal.total_samples),
                    )
                    if prog.ready_to_finalize:
                        prof = cal.finalize()
                        with self._lock:
                            self._overlay = ov
                            self._final_profile = prof
                            self._finished = True
                            self._busy = False
                            self._gen += 1
                        self._emit_update()
                        return
                    with self._lock:
                        self._overlay = ov
                        self._busy = False
                        self._gen += 1
                    self._emit_update()
                finally:
                    with self._lock:
                        self._busy = False
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._finished = True
                self._busy = False
                self._gen += 1
            self._emit_update()


class _StudioDepthEngineAdapter:
    """Zero-startup-cost background wrapper around `ChronoGpuHoleFreeDepthEngine` (preserves STUDIO_LIGHTWEIGHT_PURITY_OK!).

    Lazy-compiles / loads the single-graph HIP/CUDA black-surface depth engine on a daemon thread so the
    Studio window opens instantly, caches completed 640x480 metric depth by `(frame_gen, cam_id, mode)` so
    3D orbiting is 0.0 ms, and fails loudly if HIP/CUDA init is unavailable (zero silent CPU downgrades!).
    """

    def __init__(self, on_ready: Any = None) -> None:
        self._lock = threading.Lock()
        self._on_ready = on_ready
        self._engine: Any = None
        self._init_started = False
        self._init_done = False
        self._failed_reason: str = ""
        self._backend_label: str = "Compiling Chrono GPU Depth..."
        self._last_ms: float = 0.0
        self._cache: dict[str, tuple[int, str, np.ndarray]] = {}
        self._latest_by_cam: dict[str, np.ndarray] = {}
        self._closed = False

    def ensure_started(self) -> None:
        with self._lock:
            if self._init_started or self._closed:
                return
            self._init_started = True
        threading.Thread(target=self._init_bg, name="StudioDepthEngineInit", daemon=True).start()

    def _init_bg(self) -> None:
        try:
            from kononect.chrono_gpu_depth_engine import ChronoGpuHoleFreeDepthEngine
            eng = ChronoGpuHoleFreeDepthEngine(width=640, height=480, iters=12, device_id=0)
            with self._lock:
                if self._closed:
                    eng.close()
                    return
                self._engine = eng
                self._backend_label = eng.backend_label
                self._init_done = True
            if self._on_ready is not None:
                try:
                    self._on_ready()
                except Exception:
                    pass
        except Exception as exc:
            err_s = f"CPU ONLY — GPU Depth Init Failed: {exc}"
            print(f"[Kononect Studio] [ERROR] {err_s}", file=sys.stderr)
            with self._lock:
                self._engine = None
                self._failed_reason = str(exc)
                self._backend_label = err_s
                self._init_done = True
            if self._on_ready is not None:
                try:
                    self._on_ready()
                except Exception:
                    pass

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._engine is not None

    @property
    def status_line(self) -> str:
        with self._lock:
            if self._engine is not None:
                ms_s = f" ({self._last_ms:.1f}ms)" if self._last_ms > 0.0 else ""
                return f"Depth Engine: {self._backend_label}{ms_s}"
            if self._failed_reason:
                return f"Depth Engine: {self._backend_label}"
            if self._init_started:
                return "Depth Engine: Compiling Chrono GPU Graph..."
            return "Depth Engine: PS1080 Silicon-Tuned (Raw ASIC)"

    def reset_temporal(self) -> None:
        with self._lock:
            self._cache.clear()
            self._latest_by_cam.clear()
            eng = self._engine
        if eng is not None:
            try:
                eng.reset()
            except Exception:
                pass

    def get_latest_depth(self, cam_id: str, fallback: np.ndarray | None) -> np.ndarray | None:
        with self._lock:
            cached = self._latest_by_cam.get(cam_id)
        return cached if cached is not None else fallback

    def complete_cached(
        self,
        frame_gen: int,
        cam_id: str,
        depth_m: np.ndarray | None,
        rgb_bgr: np.ndarray | None,
        *,
        mode: str = "chrono_gpu",
        temporal: bool = True,
    ) -> np.ndarray | None:
        if depth_m is None or depth_m.size == 0 or mode != "chrono_gpu":
            return depth_m
        self.ensure_started()
        with self._lock:
            hit = self._cache.get(cam_id)
            if hit is not None and hit[0] == frame_gen and hit[1] == mode:
                return hit[2]
            eng = self._engine
        if eng is None:
            return depth_m
        try:
            out = eng.complete(
                depth_m,
                rgb_bgr,
                flip_x=False,
                rgb_already_aligned=False,
                temporal=bool(temporal),
                copy_out=True,
                cam_key=str(cam_id),
            )
            ms = float(eng.last_ms)
            with self._lock:
                self._last_ms = ms if self._last_ms <= 0.0 else (0.8 * self._last_ms + 0.2 * ms)
                self._cache[cam_id] = (int(frame_gen), mode, out)
                self._latest_by_cam[cam_id] = out
            return out
        except Exception:
            return depth_m

    def close(self) -> None:
        with self._lock:
            self._closed = True
            eng = self._engine
            self._engine = None
            self._cache.clear()
            self._latest_by_cam.clear()
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass


class _StudioGaussianSplatAdapter:
    """Zero-startup-cost background wrapper around `ChronoGpuGaussianSplatEngine` (preserves STUDIO_LIGHTWEIGHT_PURITY_OK!).

    Lazy-compiles / loads the HIP/CUDA 3D Gaussian Splatting engine on a daemon thread, caches `build_scene()`
    per frame generation so orbiting the 3D Explorer runs ONLY GPU EWA splatting (`~1.4 ms`, `700 Hz`!), and fuses
    calibrated PS3 Eye / USB Webcam RGB streams directly into the live 3D Gaussian cloud!
    """

    def __init__(self, on_ready: Any = None) -> None:
        self._lock = threading.Lock()
        self._on_ready = on_ready
        self._engine: Any = None
        self._init_started = False
        self._failed_reason: str = ""
        self._backend_label: str = "Compiling Chrono GPU 3DGS..."
        self._last_build_key: tuple[Any, ...] | None = None
        self._last_stats: Any = None
        self._closed = False

    def ensure_started(self) -> None:
        with self._lock:
            if self._init_started or self._closed:
                return
            self._init_started = True
        threading.Thread(target=self._init_bg, name="StudioGaussianSplatInit", daemon=True).start()

    def _init_bg(self) -> None:
        try:
            from kononect.chrono_gpu_gaussian_splat import ChronoGpuGaussianSplatEngine
            eng = ChronoGpuGaussianSplatEngine(max_gaussians=262_144, max_fb_w=1280, max_fb_h=800, device_id=0)
            with self._lock:
                if self._closed:
                    eng.close()
                    return
                self._engine = eng
                self._backend_label = eng.backend_label
            if self._on_ready is not None:
                try:
                    self._on_ready()
                except Exception:
                    pass
        except Exception as exc:
            err_s = f"3DGS GPU Init Failed: {exc}"
            print(f"[Kononect Studio] [WARNING] {err_s}", file=sys.stderr)
            with self._lock:
                self._engine = None
                self._failed_reason = str(exc)
                self._backend_label = err_s
            if self._on_ready is not None:
                try:
                    self._on_ready()
                except Exception:
                    pass

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._engine is not None

    @property
    def status_line(self) -> str:
        with self._lock:
            if self._engine is not None:
                st = self._last_stats
                if st is not None and st.total_gaussians > 0:
                    tags: list[str] = []
                    if getattr(st, "persistent_bg_gaussians", 0) > 0:
                        tags.append(f"+{st.persistent_bg_gaussians // 1000}k BG")
                    if st.multiview_rgb_gaussians > 0:
                        tags.append(f"+{st.multiview_rgb_gaussians:,} RGB")
                    tag_s = ", ".join(tags) if tags else "Kinect"
                    return f"3DGS: {st.total_gaussians // 1000}k splats ({tag_s}) · {st.total_ms:.1f}ms"
                return f"3DGS: {self._backend_label} ready"
            if self._failed_reason:
                return f"3DGS: Fallback Point Cloud ({self._failed_reason[:40]})"
            if self._init_started:
                return "3DGS: Compiling Chrono GPU Kernels..."
            return "3DGS: Classic Point Cloud Mode"

    def invalidate_scene(self) -> None:
        with self._lock:
            self._last_build_key = None

    def reset_background(self) -> None:
        with self._lock:
            self._last_build_key = None
            eng = self._engine
        if eng is not None and hasattr(eng, "reset_background"):
            try:
                eng.reset_background()
            except Exception:
                pass

    def render_views_into_bgra(
        self,
        *,
        frame_gen: int,
        views: list[StudioCameraView] | tuple[StudioCameraView, ...],
        canvas_bgra: np.ndarray,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        f_px: float,
        cx_o: float,
        cy_o: float,
        z_min: float,
        z_max: float,
        stride: int,
        color_mode: str,
        mirror_world_x: bool,
        rig_calibrated: bool,
        enable_mv_rgb: bool,
        floor_level: tuple[np.ndarray, np.ndarray] | None,
        persist_background: bool = True,
        enable_gap_fill: bool = True,
        person_box: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Any:
        self.ensure_started()
        with self._lock:
            eng = self._engine
            last_bk = self._last_build_key
        if eng is None:
            return None
        build_key = (
            int(frame_gen),
            len(views),
            int(stride),
            str(color_mode),
            bool(mirror_world_x),
            bool(rig_calibrated),
            bool(enable_mv_rgb),
            bool(persist_background),
            round(float(z_min), 3),
            round(float(z_max), 3),
        )
        try:
            if build_key != last_bk:
                eng.build_scene(
                    views,
                    z_min=z_min,
                    z_max=z_max,
                    stride=stride,
                    color_mode=color_mode,
                    mirror_world_x=mirror_world_x,
                    rig_calibrated=rig_calibrated,
                    enable_multiview_rgb=enable_mv_rgb,
                    enable_plane_sweep_stereo=enable_mv_rgb,
                    persist_background=bool(persist_background),
                    person_box=person_box,
                )
                with self._lock:
                    self._last_build_key = build_key
            eng.render_splats_into_bgra(
                canvas_bgra,
                cam_pos=cam_pos,
                right=right,
                up=up,
                fwd=fwd,
                f_px=f_px,
                cx_o=cx_o,
                cy_o=cy_o,
                floor_level=floor_level,
                backface_cull=True,
                enable_gap_fill=bool(enable_gap_fill),
                return_depth=False,
            )
            st = eng.last_stats
            with self._lock:
                self._last_stats = st
            return st
        except Exception:
            return None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            eng = self._engine
            self._engine = None
            self._last_build_key = None
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass


class _StudioRenderWorker:
    """Triple-buffered zero-extra-copy BGR compositor so heavy Quad/3D rendering NEVER blocks the Qt GUI thread!"""

    def __init__(
        self,
        on_ready: Any = None,
        depth_engine: _StudioDepthEngineAdapter | None = None,
        gsplat_engine: _StudioGaussianSplatAdapter | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._on_ready = on_ready
        self._depth_engine = depth_engine
        self._gsplat_engine = gsplat_engine
        self._pending: tuple[tuple[Any, ...], dict[str, Any]] | None = None
        self._bgr_slots: list[np.ndarray | None] = [None, None, None]
        self._front_idx: int = -1  # Currently referenced by Qt QImage(Format_BGR888) paintEvent
        self._ready_idx: int = -1  # Latest completed BGR slot waiting for GUI swap
        self._ready_meta: tuple[dict[str, tuple[int, int, int, int]], float, tuple[Any, ...], float] | None = None
        self._thread = threading.Thread(target=self._loop, name="StudioRenderWorker", daemon=True)
        self._thread.start()

    def submit(self, render_key: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        with self._cond:
            if not self._stop:
                self._pending = (render_key, kwargs)
                self._cond.notify()

    def take_ready(self) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]], float, tuple[Any, ...], float] | None:
        with self._lock:
            ri = self._ready_idx
            meta = self._ready_meta
            if ri < 0 or meta is None:
                return None
            bgr = self._bgr_slots[ri]
            if bgr is None:
                return None
            self._front_idx = ri
            self._ready_idx = -1
            self._ready_meta = None
            rects, ren_ms, key, t_done = meta
            return bgr, rects, ren_ms, key, t_done

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        self._thread.join(timeout=1.5)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop and self._pending is None:
                    self._cond.wait(timeout=0.1)
                if self._stop:
                    break
                job = self._pending
                self._pending = None
                # Choose the free triple-buffer slot guaranteed NOT used by Qt front or unread ready!
                busy = {self._front_idx, self._ready_idx}
                write_idx = 0 if 0 not in busy else (1 if 1 not in busy else 2)
            if job is None:
                continue
            key, kw = job
            vw = int(kw["canvas_w"])
            vh = int(kw["canvas_h"])
            try:
                t0 = time.perf_counter()
                d_mode = str(kw.pop("_depth_engine_mode", "raw_silicon"))
                f_gen = int(kw.pop("_frame_gen", 0))
                if self._gsplat_engine is not None and kw.get("cloud_render_mode") == "gaussian_splat":
                    kw["gaussian_splat_adapter"] = self._gsplat_engine
                    kw["frame_gen"] = f_gen
                if d_mode == "chrono_gpu" and self._depth_engine is not None:
                    mvs = kw.get("multi_views")
                    if mvs is not None and len(mvs) >= 2:
                        from dataclasses import replace as _dc_replace
                        new_mvs = []
                        for vw_i in mvs:
                            if vw_i.depth_m is not None and vw_i.depth_m.size > 0:
                                d_comp = self._depth_engine.complete_cached(
                                    f_gen, vw_i.cam_id, vw_i.depth_m, vw_i.rgb_bgr, mode=d_mode, temporal=False
                                )
                                new_mvs.append(_dc_replace(vw_i, depth_m=d_comp))
                            else:
                                new_mvs.append(vw_i)
                        kw["multi_views"] = new_mvs
                        if new_mvs and new_mvs[0].depth_m is not None:
                            kw["depth_m"] = new_mvs[0].depth_m
                    elif kw.get("depth_m") is not None:
                        kw["depth_m"] = self._depth_engine.complete_cached(
                            f_gen, "primary", kw.get("depth_m"), kw.get("rgb_bgr"), mode=d_mode, temporal=True
                        )
                slot = self._bgr_slots[write_idx]
                if slot is None or slot.shape != (vh, vw, 3):
                    slot = np.empty((vh, vw, 3), dtype=np.uint8)
                    self._bgr_slots[write_idx] = slot
                bgr, rects = compose_studio_canvas(out_buf=slot, **kw)
                if bgr is not slot:
                    self._bgr_slots[write_idx] = bgr if bgr.flags.c_contiguous else np.ascontiguousarray(bgr)
                t1 = time.perf_counter()
                ren_ms = (t1 - t0) * 1000.0
                with self._lock:
                    if not self._stop:
                        self._ready_idx = write_idx
                        self._ready_meta = (rects, ren_ms, key, t1)
                        cb = self._on_ready
                    else:
                        cb = None
                if cb is not None:
                    try:
                        cb()
                    except Exception:
                        pass
            except Exception:
                pass


# ============================================================================
# Windows 11 Fluent UI Desktop Application (`PySide6` + `PySide6-Fluent-Widgets`)
# ============================================================================

def compute_dpi_safe_window_rect(
    avail_x: int,
    avail_y: int,
    avail_w: int,
    avail_h: int,
    ideal_w: int,
    ideal_h: int,
    min_w: int,
    min_h: int,
    margin: int = 32,
) -> tuple[int, int, int, int, int, int]:
    """Return `(x, y, w, h, eff_min_w, eff_min_h)` guaranteed to fit inside a screen's working area at any DPI scale."""
    aw = max(320, int(avail_w))
    ah = max(240, int(avail_h))
    m = max(0, int(margin))
    max_w = max(320, aw - m) if aw > m + 320 else aw
    max_h = max(240, ah - m) if ah > m + 240 else ah
    eff_min_w = min(int(min_w), max_w)
    eff_min_h = min(int(min_h), max_h)
    w = max(eff_min_w, min(int(ideal_w), max_w))
    h = max(eff_min_h, min(int(ideal_h), max_h))
    x = int(avail_x) + max(0, (aw - w) // 2)
    y = int(avail_y) + max(0, (ah - h) // 2)
    return x, y, w, h, eff_min_w, eff_min_h


def is_fluent_ui_available() -> bool:
    """Return True if PySide6 + PySide6-Fluent-Widgets are installed."""
    try:
        import PySide6  # noqa: F401
        import qfluentwidgets  # noqa: F401
        return True
    except Exception:
        return False


def sdk_bootstrap_script(target_dir: Path, flags: str, url: str = "https://github.com/phystools/kononect") -> str:
    """PowerShell that brings the SDK into `target_dir` and runs its `install.ps1`.

    The folder need not be empty: the installer puts Studio itself into `tools` there, and `git clone` refuses a folder that holds anything.
    """
    return f"""
$ErrorActionPreference = 'Stop'
$Dir = '{str(target_dir).replace("'", "''")}'
$Url = '{url}'
$Ps1 = Join-Path $Dir 'install.ps1'
$HasGit = [bool](Get-Command git -ErrorAction SilentlyContinue)
if (-not (Test-Path $Ps1)) {{
  Write-Host "[0/5] Downloading latest Kononect SDK into $Dir"
  New-Item -ItemType Directory -Path $Dir -Force | Out-Null
  $Meta = Join-Path $Dir '.git'
  $Ours = -not (Test-Path $Meta)
  if ($HasGit) {{
    if (-not $Ours) {{
      $Origin = git -C $Dir config remote.origin.url
      if ($Origin -and ($Origin.TrimEnd('/') -replace '\\.git$', '') -notmatch '[/\\\\]kononect$') {{ throw "$Dir is a checkout of another project. Please choose another folder." }}
    }}
    git init -q $Dir
    if ($LASTEXITCODE -eq 0) {{ git -C $Dir config remote.origin.url "$Url.git" }}
    if ($LASTEXITCODE -eq 0) {{ git -C $Dir config remote.origin.fetch '+refs/heads/*:refs/remotes/origin/*' }}
    if ($LASTEXITCODE -eq 0) {{ git -C $Dir fetch --depth 1 origin main }}
    if ($LASTEXITCODE -eq 0) {{ git -C $Dir checkout -q -f -B main --track origin/main }}
  }}
  if (-not (Test-Path $Ps1)) {{
    if ($Ours -and (Test-Path $Meta)) {{ Remove-Item $Meta -Recurse -Force }}
    $Zip = Join-Path $env:TEMP 'kononect_main.zip'
    Invoke-WebRequest -Uri "$Url/archive/refs/heads/main.zip" -OutFile $Zip -UseBasicParsing
    $Tmp = Join-Path $env:TEMP 'kononect_extract'
    if (Test-Path $Tmp) {{ Remove-Item $Tmp -Recurse -Force }}
    Expand-Archive -Path $Zip -DestinationPath $Tmp -Force
    Copy-Item -Path (Join-Path $Tmp 'kononect-main\\*') -Destination $Dir -Recurse -Force
  }}
}} elseif ($HasGit -and (Test-Path (Join-Path $Dir '.git'))) {{
  Write-Host '[0/5] Updating existing Kononect checkout via git pull --ff-only...'
  git -C $Dir pull --ff-only
  if ($LASTEXITCODE -ne 0) {{ Write-Host '[*] git pull skipped; continuing with local files.' }}
}}
& $Ps1 {flags}
"""


def launch_fluent_studio(
    initial_zip: Path | None = None,
    auto_connect: bool = False,
    all_cameras: bool = False,
    *,
    avatar_path: Path | None = None,
    _test_rgb: np.ndarray | None = None,
    _test_depth: np.ndarray | None = None,
    _test_skeleton: StudioSkeletonOverlay | None = None,
    _test_calibration: StudioCalibrationOverlay | None = None,
    _grab_screenshot: Path | None = None,
    _grab_all_tabs_dir: Path | None = None,
) -> int:
    """Launch the native Windows 11 Fluent UI **Kononect Studio** (`MSFluentWindow` + dark Fluent design)."""
    os.environ.setdefault("QFLUENTWIDGETS_DISABLE_TIPS", "1")
    cv2.setNumThreads(1)                                          # every job here is small: waiting helpers cost more than half a core and gain nothing

    from PySide6.QtCore import QProcess, QProcessEnvironment, QRect, Qt, QTimer, Signal
    from PySide6.QtGui import QColor, QFont, QIcon, QImage, QKeySequence, QMouseEvent, QPainter, QPixmap, QShortcut, QWheelEvent
    from PySide6.QtWidgets import (
        QApplication,
        QColorDialog,
        QDialog,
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
        FlowLayout,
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
        TogglePushButton,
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
        resized = Signal()

        def __init__(self, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self.setMouseTracking(True)
            self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
            self.setMinimumSize(360, 240)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self._frame_buf: np.ndarray | None = None
            self._qimg: QImage | None = None
            self._pane_rects: dict[str, tuple[int, int, int, int]] = {}
            self._drag_last: tuple[int, int] | None = None

        def set_frame(self, bgr: np.ndarray, rects: dict[str, tuple[int, int, int, int]]) -> None:
            """Zero-copy presentation of a contiguous BGR888 canvas (eliminates BGR->BGRA conversion copy!)."""
            buf = bgr if (bgr.dtype == np.uint8 and bgr.flags.c_contiguous) else np.ascontiguousarray(bgr, dtype=np.uint8)
            h, w = buf.shape[:2]
            self._frame_buf = buf
            self._qimg = QImage(buf.data, w, h, int(buf.strides[0]), QImage.Format.Format_BGR888)
            self._pane_rects = rects
            self.update()

        def set_bgr_frame(self, bgr: np.ndarray, rects: dict[str, tuple[int, int, int, int]]) -> None:
            """Zero-copy presentation of a triple-buffered BGR888 slot from `_StudioRenderWorker`."""
            h, w = bgr.shape[:2]
            self._frame_buf = bgr
            self._qimg = QImage(bgr.data, w, h, int(bgr.strides[0]), QImage.Format.Format_BGR888)
            self._pane_rects = rects
            self.update()

        def set_bgra_frame(self, frame: np.ndarray, rects: dict[str, tuple[int, int, int, int]]) -> None:
            """Backwards-compatible presentation accepting either triple-buffered BGR888 or BGRA/RGB32 slots."""
            if frame.ndim == 3 and frame.shape[2] == 3:
                self.set_bgr_frame(frame, rects)
                return
            h, w = frame.shape[:2]
            self._frame_buf = frame
            self._qimg = QImage(frame.data, w, h, int(frame.strides[0]), QImage.Format.Format_RGB32)
            self._pane_rects = rects
            self.update()

        def _in_cloud(self, x: int, y: int) -> bool:
            r = self._pane_rects.get("cloud")
            return r is not None and (r[0] <= x < r[0] + r[2]) and (r[1] <= y < r[1] + r[3])

        def resizeEvent(self, evt: Any) -> None:
            super().resizeEvent(evt)
            self.resized.emit()

        def paintEvent(self, _event: Any) -> None:
            p = QPainter(self)
            if self._qimg is not None:
                if self._qimg.width() == self.width() and self._qimg.height() == self.height():
                    p.drawImage(0, 0, self._qimg)
                else:
                    p.fillRect(self.rect(), QColor(18, 20, 26))
                    p.drawImage(QRect(0, 0, self.width(), self.height()), self._qimg)
            else:
                p.fillRect(self.rect(), QColor(18, 20, 26))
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
        _render_ready_sig = Signal()
        _calib_update_sig = Signal()
        _pose_sig = Signal()
        _pose_asked_at, _until_seen_s, _avatar_floor = 0.0, 0.02, None
        _kinect_restarts = 0
        _depth_ready_sig = Signal()
        _gsplat_ready_sig = Signal()
        _connect_done_sig = Signal(object)
        _avatar_loaded_sig = Signal(object, str, str)

        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("Kononect Studio — phystools | Kononect SDK Previewer")
            self.setWindowIcon(_make_studio_icon())
            self._ideal_size = (1320, 820)
            self._base_min_size = (760, 500)
            self._fit_to_current_screen(center=True)
            self._screen_hooked = False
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
            self._connecting_live: bool = False
            self._connect_req_id: int = 0
            self._connect_done_sig.connect(self._on_connect_live_done, Qt.ConnectionType.QueuedConnection)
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
            self._frame_gen: int = 1 if (_test_rgb is not None or _test_depth is not None) else 0
            self._last_kinect_seqs: tuple[int, int] = (-1, -1)
            self._last_cam_seq: int = -1
            self._cached_clip_idx: int = -1
            self._cached_clip_t_rel: float = 0.0
            self._skel_runner: _StudioSkeletonRunner | None = None
            self._skel_enabled: bool = _test_skeleton is not None
            self._last_skeleton: StudioSkeletonOverlay | None = _test_skeleton
            self._last_skel_gen: int = 0
            self._last_skel_submitted_gen: int = -1
            self._skel_ready_announced: bool = False
            self._skel_err_shown: str = ""
            self._calib_worker: _StudioCalibratorWorker | None = None
            self._calib_active: bool = _test_calibration is not None and _test_calibration.active
            self._last_calib_overlay: StudioCalibrationOverlay | None = _test_calibration
            self._last_calib_gen: int = 1 if self._calib_active else 0
            self._last_calib_submitted_gen: int = -1
            self._last_calib_submit_ts: float = 0.0
            self._calib_summary: dict[str, Any] | None = None
            self._pane_rects: dict[str, tuple[int, int, int, int]] = {}
            self._canvas_buf: np.ndarray | None = None
            self._rgb_flip_ring: list[np.ndarray | None] = [None, None, None]
            self._rgb_flip_idx: int = 0
            self._preview_face_blur: _FaceBlurrer | None = None
            self._cached_blur_gen: int = -1
            self._cached_blur_rgb: np.ndarray | None = None
            self._render_ready_sig.connect(self._present_ready_frame, Qt.ConnectionType.QueuedConnection)
            self._calib_update_sig.connect(self._on_calib_worker_update, Qt.ConnectionType.QueuedConnection)
            self._pose_sig.connect(self._tick, Qt.ConnectionType.QueuedConnection)      # draw a new pose now, not at the next round
            self._depth_ready_sig.connect(self._on_depth_engine_ready, Qt.ConnectionType.QueuedConnection)
            self._gsplat_ready_sig.connect(self._on_gsplat_engine_ready, Qt.ConnectionType.QueuedConnection)
            self._depth_engine: _StudioDepthEngineAdapter = _StudioDepthEngineAdapter(on_ready=self._depth_ready_sig.emit)
            self._gsplat_engine: _StudioGaussianSplatAdapter = _StudioGaussianSplatAdapter(on_ready=self._gsplat_ready_sig.emit)
            self._render_worker: _StudioRenderWorker = _StudioRenderWorker(
                on_ready=self._render_ready_sig.emit,
                depth_engine=self._depth_engine,
                gsplat_engine=self._gsplat_engine,
            )
            self._last_submitted_render_key: tuple[Any, ...] | None = None
            self._last_render_key: tuple[Any, ...] | None = None
            self._last_valid_pct: float | None = None
            self._valid_pct_gen: int = -1
            self._ui_fps_ewma: float = 0.0
            self._ui_render_ms_ewma: float = 0.0
            self._last_render_ts: float = 0.0
            self._last_telem_push_ts: float = 0.0
            self._last_tl_txt: str = ""
            self._redraw_queued: bool = False
            self._timer_interval_ms: int = 100
            self._hi_res_timer_on: bool = False
            self._last_model_line: str = "Model: --- | Transport: ---"
            self._last_fps_line: str = "Sensor: RGB --- | Dep ---"
            self._last_skel_line: str = ""
            self._last_telem_txt: str = ""
            self._shown_error_code: str = ""
            self._yaw_deg: float = -22.0
            self._pitch_deg: float = 16.0
            self._zoom: float = 1.0
            # 3D avatar: loaded on demand so Studio starts without the renderer's imports
            self._avatar: Any = None                # avatar_video.AvatarPreview
            self._avatar_pose: Any = None
            self._avatar_stab: Any = None
            self._avatar_pose_key: tuple[Any, ...] | None = None
            self._avatar_loading: bool = False
            self._avatar_orbit: tuple[float, float, float] = (0.0, 4.0, 1.0)
            self._avatar_bg_color: tuple[int, int, int] = (46, 32, 24)
            self._avatar_bg_files: dict[str, str] = {"image": "", "video": ""}
            self._avatar_rec: Any = None            # recording now
            self._avatar_rec_t0: float = 0.0
            self._avatar_finishing: list[Any] = []  # stopped, still rendering their last frames
            self._avatar_loaded_sig.connect(self._on_avatar_loaded, Qt.ConnectionType.QueuedConnection)
            self._hover_xy: tuple[int, int] = (-1, -1)
            self._cam_specs: list[tuple[str, list[str]]] = []
            self._last_found_cameras: dict[str, Any] = {}
            self._sync_coord: MultiKinectSyncCoordinator | None = None
            self._last_multi_views: list[StudioCameraView] = []
            self._feed: PictureFeed | None = None
            self._feed_gen = -1
            self._pose_seen_at = -1e9
            self._tdm_depth_hold = TdmCleanDepthHold(hold_ttl_s=3.0, peak_ratio=0.76)
            self._multi_skel_runner: _StudioMultiSkeletonRunner | None = None
            self._save_dir = Path.home() / "Documents" / "KononectRecordings"
            self._save_dir.mkdir(parents=True, exist_ok=True)
            self._calib_path = self._save_dir / "body_calibration.json"
            self._rig_calib_path = self._save_dir / "multikonnect_rig.json"
            self._depth_reg = DepthRegistration(self._save_dir / "depth_registration.json", device_id=0)
            self._rig_calibration: RigCalibration | None = None
            self._rig_calibrated: bool = False
            self._floor_est_ref: FloorPlaneEstimate | None = None
            self._floor_level_xf: tuple[np.ndarray, np.ndarray] | None = None
            self._floor_est_ts: float = 0.0
            self._floor_gen: int = 0
            self._auto_align_pending: bool = False
            self._auto_align_t0: float = 0.0
            self._cloud_align_lock = threading.Lock()
            self._cloud_align_busy: bool = False
            self._cloud_align_results: list[tuple[str, CloudAlignmentResult, bool]] = []
            self._fg_motion_aligners: dict[str, ForegroundMotionAutoAligner] = {}
            self._fg_motion_last_ts: float = 0.0
            self._calib_summary = _inspect_calibration_file(self._calib_path)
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
            self._refresh_calibration_ui()

            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)

            if avatar_path is not None:
                self._load_avatar(Path(avatar_path))
            if initial_zip is not None and initial_zip.exists():
                self._open_clip_path(initial_zip)
            elif auto_connect and self._cam_specs:
                if all_cameras:
                    self._cam_combo.setCurrentText(next((lb for lb, _ in self._cam_specs if lb.startswith("Mixed")), self._cam_combo.currentText()))
                self._connect_live()

            self._update_timer_pacing()
            self._tick(force_render=True)

        def _fit_to_current_screen(self, *, center: bool = False) -> None:
            scr = self.screen() or QApplication.primaryScreen()
            if scr is None:
                self.setMinimumSize(*self._base_min_size)
                self.resize(*self._ideal_size)
                return
            avail = scr.availableGeometry()
            cur_w = self.width() if (not center and self.width() > 0) else self._ideal_size[0]
            cur_h = self.height() if (not center and self.height() > 0) else self._ideal_size[1]
            x, y, w, h, min_w, min_h = compute_dpi_safe_window_rect(
                avail.x(),
                avail.y(),
                avail.width(),
                avail.height(),
                cur_w,
                cur_h,
                self._base_min_size[0],
                self._base_min_size[1],
                margin=32,
            )
            self.setMinimumSize(min_w, min_h)
            self.resize(w, h)
            if center or (self.x() + w > avail.x() + avail.width()) or (self.y() + h > avail.y() + avail.height()):
                self.move(x, y)

        def showEvent(self, evt: Any) -> None:
            super().showEvent(evt)
            if not self._screen_hooked:
                self._screen_hooked = True
                self._fit_to_current_screen(center=True)
                wh = self.windowHandle()
                if wh is not None:
                    wh.screenChanged.connect(lambda _s: self._fit_to_current_screen(center=False))

        # ---------- Page 1: Live Studio ----------
        def _build_live_studio_page(self) -> QWidget:
            page = QWidget(self)
            page.setObjectName("LiveStudioPage")
            root_l = QVBoxLayout(page)
            root_l.setContentsMargins(14, 10, 14, 10)
            root_l.setSpacing(10)

            # Top Fluent Command Bar Card (FlowLayout wraps cleanly on high-DPI / 150-200% scaled TVs so zero buttons clip!)
            top_card = SimpleCardWidget(page)
            top_l = FlowLayout(top_card, needAni=False)
            top_l.setContentsMargins(10, 8, 10, 8)
            top_l.setHorizontalSpacing(6)
            top_l.setVerticalSpacing(6)

            self._cam_combo = ComboBox(top_card)
            self._cam_combo.setMinimumWidth(145)
            self._cam_combo.setMaximumWidth(210)
            top_l.addWidget(self._cam_combo)

            btn_rescan = ToolButton(FIF.SYNC, top_card)
            btn_rescan.setToolTip("Rescan USB Kinects, PS3 Eyes & Webcams")
            btn_rescan.clicked.connect(self._rescan_cameras)
            top_l.addWidget(btn_rescan)

            btn_mix = PushButton(FIF.ADD_TO, "Mix Cams", top_card)
            btn_mix.setToolTip(
                "Build a custom Multikonnect rig combining >= 1 Kinect with ANY number of USB Webcams, PS3 Eyes, or IP/RTSP streams"
            )
            btn_mix.clicked.connect(self._on_open_rig_mixer)
            top_l.addWidget(btn_mix)

            self._btn_connect = PrimaryPushButton(FIF.PLAY, "Connect Live", top_card)
            self._btn_connect.clicked.connect(self._toggle_connect)
            top_l.addWidget(self._btn_connect)

            self._btn_record = PushButton(FIF.VIDEO, "Record", top_card)
            self._btn_record.setToolTip("Record raw/blurred/depth-only RGB-D clip (.zip)")
            self._btn_record.clicked.connect(self._toggle_record)
            top_l.addWidget(self._btn_record)

            btn_open = PushButton(FIF.FOLDER, "Open Clip", top_card)
            btn_open.clicked.connect(self._on_open_clip)
            top_l.addWidget(btn_open)

            btn_snap = PushButton(FIF.PHOTO, "Snap .PLY", top_card)
            btn_snap.setToolTip("Save RGB PNG, 16-bit depth PNG, depth colormap, and colored 3D .PLY cloud")
            btn_snap.clicked.connect(self._on_snapshot)
            top_l.addWidget(btn_snap)

            self._btn_skeleton = TogglePushButton(FIF.PEOPLE, "Skeleton", top_card)
            self._btn_skeleton.setToolTip("Toggle real-time 20-joint 2D & 3D Skeleton Tracking (on-demand — zero overhead when OFF)")
            self._btn_skeleton.setChecked(self._skel_enabled)
            self._btn_skeleton.toggled.connect(self._toggle_skeleton)
            top_l.addWidget(self._btn_skeleton)

            self._btn_calibrate = TogglePushButton(FIF.ROTATE, "360° Calibrate", top_card)
            self._btn_calibrate.setToolTip(
                "360° Turnaround Body Calibration — turn slowly in a full circle to calibrate height, bone lengths & clothing bulk"
            )
            self._btn_calibrate.setChecked(self._calib_active)
            self._btn_calibrate.toggled.connect(self._toggle_calibration)
            top_l.addWidget(self._btn_calibrate)

            self._btn_align_rig = PushButton(FIF.ALIGNMENT, "Align Kinects", top_card)
            self._btn_align_rig.setToolTip(
                "Zero-prop Multi-Kinect Auto-Alignment — aligns multiple Kinects' depth clouds & 3D skeleton in ~3 seconds"
            )
            self._btn_align_rig.setEnabled(False)
            self._btn_align_rig.clicked.connect(self._on_align_kinects)
            top_l.addWidget(self._btn_align_rig)

            btn_install = PushButton(FIF.DOWNLOAD, "Install", top_card)
            btn_install.setToolTip("One-Click Install Kononect SDK, FP16 GPU Tracking Models & Amethyst VR Plugin")
            btn_install.clicked.connect(lambda: self.switchTo(self._page_diag))
            top_l.addWidget(btn_install)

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
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setMinimumWidth(318)
            scroll.setMaximumWidth(360)
            scroll.enableTransparentBackground()
            insp = QWidget()
            insp.setStyleSheet("background: transparent;")
            insp_l = QVBoxLayout(insp)
            insp_l.setContentsMargins(0, 0, 12, 0)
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
            self._prof_combo.addItems(["auto", "stock", "safe", "hub3_40hz", "hub3_30hz", "ultra", "max", "extreme", "worldrecord", "roi120"])
            hw_l.addWidget(self._prof_combo)

            hw_l.addWidget(CaptionLabel("Multi-Kinect IR Sync Mode", c_hw))
            self._sync_combo = ComboBox(c_hw)
            self._sync_combo.addItems(list(STUDIO_SYNC_MODES))
            self._sync_combo.setToolTip("auto = Firmware 125 us USB-SOFFN TDM (fw_tdm) on Rev 4 Kinects; 'opposite' keeps both lasers ON continuously for 180-deg facing Kinects")
            self._sync_combo.currentTextChanged.connect(self._apply_live_sync_mode)
            hw_l.addWidget(self._sync_combo)

            hw_l.addWidget(CaptionLabel("Multi-Kinect Room Placement", c_hw))
            self._placement_combo = ComboBox(c_hw)
            self._placement_combo.addItems(list(STUDIO_RIG_PLACEMENTS))
            self._placement_combo.setToolTip("Auto-Detect 360° automatically detects any camera angle & distance with zero user setup; pick a preset only to constrain search")
            self._placement_combo.currentTextChanged.connect(self._apply_live_rig_placement)
            hw_l.addWidget(self._placement_combo)

            hw_l.addWidget(CaptionLabel("Optical Range Mode (Modded Hot-Switch)", c_hw))
            self._range_combo = ComboBox(c_hw)
            self._range_combo.addItems(["normal", "near", "ultra_near"])
            self._range_combo.currentTextChanged.connect(self._apply_live_range)
            hw_l.addWidget(self._range_combo)

            hw_l.addWidget(CaptionLabel("Onboard IR Exposure (Real Silicon SNR)", c_hw))
            self._ir_exp_combo = ComboBox(c_hw)
            self._ir_exp_combo.addItems([lbl for lbl, _ in STUDIO_IR_EXPOSURE_MODES])
            self._ir_exp_combo.setToolTip(
                "Extends passive MT9M001 IR CMOS shutter integration (zero laser overdrive!) to capture +9,600..+14,600 "
                "more real physical depth pixels off matte-black surfaces inside the PS1080 ASIC BEFORE Chrono GPU refinement!"
            )
            self._ir_exp_combo.currentTextChanged.connect(self._apply_live_ir_exposure)
            hw_l.addWidget(self._ir_exp_combo)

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
            self._priv_combo.currentIndexChanged.connect(lambda _idx: self._request_redraw())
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
            self._layout_combo.currentTextChanged.connect(lambda _t: self._request_redraw())
            vp_l.addWidget(self._layout_combo)

            self._cmap_combo = ComboBox(c_vp)
            self._cmap_combo.addItems(list(STUDIO_CMAPS.keys()))
            self._cmap_combo.currentTextChanged.connect(lambda _t: self._request_redraw())
            vp_l.addWidget(self._cmap_combo)

            vp_l.addWidget(CaptionLabel("3D Cloud Render Mode", c_vp))
            self._cloud_mode_combo = ComboBox(c_vp)
            self._cloud_mode_combo.addItems([lbl for lbl, _ in STUDIO_3D_RENDER_MODES])
            self._cloud_mode_combo.setToolTip(
                "3D Gaussian Splats (Chrono GPU): 100% VRAM-resident HIP/CUDA anisotropic EWA 3D Gaussian Splatting "
                "with live multi-view RGB fusion & stereo Gaussian spawning from calibrated PS3 Eyes/Webcams (~2-4 ms, 0 DirectML!)."
            )
            self._cloud_mode_combo.currentTextChanged.connect(self._on_cloud_mode_changed)
            vp_l.addWidget(self._cloud_mode_combo)

            r_mvgs = QHBoxLayout()
            r_mvgs.addWidget(BodyLabel("RGB Aux → 3D Splat Fusion", c_vp))
            r_mvgs.addStretch(1)
            self._mv_splat_sw = SwitchButton(c_vp)
            self._mv_splat_sw.setOnText("")
            self._mv_splat_sw.setOffText("")
            self._mv_splat_sw.setChecked(True)
            self._mv_splat_sw.setToolTip(
                "When enabled on calibrated rigs, PS3 Eyes & external Webcams fuse multi-view albedo and run GPU "
                "plane-sweep ZNCC stereo to spawn new metric 3D Gaussians inside Kinect blind spots & black voids!"
            )
            self._mv_splat_sw.checkedChanged.connect(lambda _c: self._request_redraw())
            r_mvgs.addWidget(self._mv_splat_sw)
            vp_l.addLayout(r_mvgs)

            r_pbg = QHBoxLayout()
            r_pbg.addWidget(BodyLabel("Persist BG & Gap-Fill", c_vp))
            r_pbg.addStretch(1)
            self._persist_bg_sw = SwitchButton(c_vp)
            self._persist_bg_sw.setOnText("")
            self._persist_bg_sw.setOffText("")
            self._persist_bg_sw.setChecked(True)
            self._persist_bg_sw.setToolTip(
                "Maintains a GPU 4 cm spatial-hashed persistent room background map (fills occlusion voids behind "
                "moving users & separates clean 3D foreground human for Full-Splat Skeleton tracking) + GPU interior crack closure."
            )
            self._persist_bg_sw.checkedChanged.connect(lambda _c: self._request_redraw())
            r_pbg.addWidget(self._persist_bg_sw)
            vp_l.addLayout(r_pbg)

            btn_reset_bg = PushButton(FIF.SYNC, "Reset Persisted BG Map", c_vp)
            btn_reset_bg.setToolTip("Clear persisted static background 3D Gaussians if you move furniture or cameras")
            btn_reset_bg.clicked.connect(self._on_reset_splat_bg)
            vp_l.addWidget(btn_reset_bg)

            vp_l.addWidget(CaptionLabel("Combined 3D Cloud Coloring", c_vp))
            self._cloud_color_combo = ComboBox(c_vp)
            self._cloud_color_combo.addItems([lbl for lbl, _ in STUDIO_CLOUD_COLOR_MODES])
            self._cloud_color_combo.currentTextChanged.connect(lambda _t: self._request_redraw())
            vp_l.addWidget(self._cloud_color_combo)

            vp_l.addWidget(CaptionLabel("Depth Engine (Black-Surface Fix)", c_vp))
            self._depth_engine_combo = ComboBox(c_vp)
            self._depth_engine_combo.addItems([lbl for lbl, _ in STUDIO_DEPTH_ENGINES])
            self._depth_engine_combo.setToolTip(
                "Hole-Free Black-Surface (Chrono GPU): Pass 112 PS1080 silicon tuning + 100% GPU-resident "
                "Chrono HIP/CUDA Graph anisotropic diffusion (~2.6 ms, 0.00% holes on black surfaces, 0-lux safe, zero DirectML)."
            )
            self._depth_engine_combo.currentTextChanged.connect(self._on_depth_engine_changed)
            vp_l.addWidget(self._depth_engine_combo)

            r_z = QHBoxLayout()
            self._zmin_spin = DoubleSpinBox(c_vp)
            self._zmin_spin.setMinimumWidth(84)
            self._zmin_spin.setRange(0.25, 3.0)
            self._zmin_spin.setSingleStep(0.1)
            self._zmin_spin.setValue(0.40)
            self._zmin_spin.setSuffix(" m")
            self._zmin_spin.valueChanged.connect(lambda _v: self._request_redraw())
            self._zmax_spin = DoubleSpinBox(c_vp)
            self._zmax_spin.setMinimumWidth(84)
            self._zmax_spin.setRange(1.0, 8.0)
            self._zmax_spin.setSingleStep(0.2)
            self._zmax_spin.setValue(4.50)
            self._zmax_spin.setSuffix(" m")
            self._zmax_spin.valueChanged.connect(lambda _v: self._request_redraw())
            r_z.addWidget(self._zmin_spin)
            r_z.addWidget(self._zmax_spin)
            vp_l.addLayout(r_z)

            r_mir = QHBoxLayout()
            r_mir.addWidget(BodyLabel("Mirror Horizontal", c_vp))
            r_mir.addStretch(1)
            self._mirror_sw = SwitchButton(c_vp)
            self._mirror_sw.setOnText("")
            self._mirror_sw.setOffText("")
            self._mirror_sw.checkedChanged.connect(lambda _c: self._request_redraw())
            r_mir.addWidget(self._mirror_sw)
            vp_l.addLayout(r_mir)

            r_hst = QHBoxLayout()
            r_hst.addWidget(BodyLabel("Depth Histogram", c_vp))
            r_hst.addStretch(1)
            self._hist_sw = SwitchButton(c_vp)
            self._hist_sw.setOnText("")
            self._hist_sw.setOffText("")
            self._hist_sw.setChecked(True)
            self._hist_sw.checkedChanged.connect(lambda _c: self._request_redraw())
            r_hst.addWidget(self._hist_sw)
            vp_l.addLayout(r_hst)

            r_fl = QHBoxLayout()
            r_fl.addWidget(BodyLabel("Level Floor in 3D", c_vp))
            r_fl.addStretch(1)
            self._level_floor_sw = SwitchButton(c_vp)
            self._level_floor_sw.setOnText("")
            self._level_floor_sw.setOffText("")
            self._level_floor_sw.setChecked(True)
            self._level_floor_sw.setToolTip("Automatically aligns the physical room floor flat onto the 3D Explorer grid!")
            self._level_floor_sw.checkedChanged.connect(lambda _c: self._request_redraw())
            r_fl.addWidget(self._level_floor_sw)
            vp_l.addLayout(r_fl)
            insp_l.addWidget(c_vp)

            insp_l.addWidget(self._build_avatar_card(insp))

            # Card C: Live Telemetry & 3D Cursor Probe
            c_tel = CardWidget(insp)
            tel_l = QVBoxLayout(c_tel)
            tel_l.setContentsMargins(12, 10, 12, 10)
            tel_l.setSpacing(6)
            tel_l.addWidget(StrongBodyLabel("Telemetry & 3D Cursor Probe", c_tel))
            self._telem_lbl = QLabel("Model: --- | Transport: ---\nSensor: RGB --- | Dep ---\nUI: Idle | Valid Depth: ---\nCursor: hover RGB, Depth, or Align", c_tel)
            self._telem_lbl.setFont(QFont("Consolas", 9))
            self._telem_lbl.setStyleSheet(
                "color: #8be9c8; background: rgba(12, 15, 22, 0.85); "
                "border: 1px solid rgba(88, 213, 168, 0.22); border-radius: 6px; padding: 8px;"
            )
            self._telem_lbl.setWordWrap(True)
            tel_l.addWidget(self._telem_lbl)

            self._calib_badge_lbl = CaptionLabel("360° Calib: Default proportions", c_tel)
            self._calib_badge_lbl.setWordWrap(True)
            tel_l.addWidget(self._calib_badge_lbl)
            self._btn_clear_calib = PushButton(FIF.DELETE, "Clear 360° Calib", c_tel)
            self._btn_clear_calib.setToolTip("Delete saved body_calibration.json and reset skeleton tracker to default proportions")
            self._btn_clear_calib.clicked.connect(self._clear_body_calibration)
            tel_l.addWidget(self._btn_clear_calib)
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
            self._viewport.resized.connect(self._request_redraw)
            vp_card_l.addWidget(self._viewport)
            splitter.addWidget(vp_card)
            splitter.setStretchFactor(0, 0)
            splitter.setStretchFactor(1, 1)
            splitter.setSizes([328, 900])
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
            self._tl_lbl.setMinimumWidth(160)
            self._tl_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            tl_l.addWidget(self._tl_lbl)
            root_l.addWidget(tl_card)
            return page

        # ---------- 3D Avatar card, preview and recording ----------
        def _build_avatar_card(self, parent: QWidget) -> QWidget:
            card = CardWidget(parent)
            av_l = QVBoxLayout(card)
            av_l.setContentsMargins(12, 10, 12, 10)
            av_l.setSpacing(8)
            r_sw = QHBoxLayout()
            r_sw.addWidget(StrongBodyLabel("3D Avatar", card))
            r_sw.addStretch(1)
            self._avatar_sw = SwitchButton(card)
            self._avatar_sw.setOnText("")
            self._avatar_sw.setOffText("")
            self._avatar_sw.setToolTip("Replace the 3D wireframe skeleton with a rigged character that follows you")
            self._avatar_sw.checkedChanged.connect(self._on_avatar_toggled)
            r_sw.addWidget(self._avatar_sw)
            av_l.addLayout(r_sw)

            self._avatar_lbl = CaptionLabel("No avatar loaded", card)
            self._avatar_lbl.setWordWrap(True)
            av_l.addWidget(self._avatar_lbl)
            btn_load = PushButton(FIF.FOLDER, "Load Avatar", card)
            btn_load.setToolTip("Open a rigged humanoid: .glb, .gltf, .blend, or a Sketchfab .zip")
            btn_load.clicked.connect(self._on_load_avatar)
            av_l.addWidget(btn_load)

            av_l.addWidget(CaptionLabel("Background", card))
            r_bg = QHBoxLayout()
            self._avatar_bg_combo = ComboBox(card)
            self._avatar_bg_combo.addItems([lbl for lbl, _ in STUDIO_AVATAR_BACKGROUNDS])
            self._avatar_bg_combo.currentTextChanged.connect(self._on_avatar_bg_changed)
            r_bg.addWidget(self._avatar_bg_combo, 1)
            self._btn_avatar_bg = ToolButton(FIF.EDIT, card)
            self._btn_avatar_bg.setToolTip("Choose the background color, image, or video")
            self._btn_avatar_bg.clicked.connect(self._choose_avatar_background)
            r_bg.addWidget(self._btn_avatar_bg)
            av_l.addLayout(r_bg)

            av_l.addWidget(CaptionLabel("Video", card))
            r_out = QHBoxLayout()
            self._avatar_size_combo = ComboBox(card)
            self._avatar_size_combo.addItems([lbl for lbl, _ in STUDIO_AVATAR_VIDEO_SIZES])
            self._avatar_size_combo.currentTextChanged.connect(lambda _t: self._request_redraw())
            r_out.addWidget(self._avatar_size_combo, 1)
            self._avatar_fps_combo = ComboBox(card)
            self._avatar_fps_combo.addItems(["30 fps", "60 fps"])
            self._avatar_fps_combo.setMinimumWidth(84)
            r_out.addWidget(self._avatar_fps_combo)
            av_l.addLayout(r_out)

            self._btn_avatar_rec = PushButton(FIF.VIDEO, "Record Avatar", card)
            self._btn_avatar_rec.setToolTip("Record a video of only the avatar over the chosen background (no camera image)")
            self._btn_avatar_rec.clicked.connect(self._toggle_avatar_record)
            av_l.addWidget(self._btn_avatar_rec)
            self._avatar_rec_lbl = CaptionLabel("", card)
            self._avatar_rec_lbl.setWordWrap(True)
            self._avatar_rec_lbl.hide()
            av_l.addWidget(self._avatar_rec_lbl)
            return card

        def _on_avatar_toggled(self, checked: bool) -> None:
            if checked and self._avatar is None and not self._avatar_loading:
                from .blend_avatar import find_default_local_avatar

                found = find_default_local_avatar()
                if found is not None:
                    self._load_avatar(found)
                elif not self._on_load_avatar():
                    self._set_avatar_switch(False)
                    return
            if checked and not self._skel_enabled:
                self._btn_skeleton.setChecked(True)  # the avatar is driven by the tracked skeleton
            self._request_redraw()

        def _set_avatar_switch(self, on: bool) -> None:
            self._avatar_sw.blockSignals(True)
            self._avatar_sw.setChecked(on)
            self._avatar_sw.blockSignals(False)

        def _on_load_avatar(self) -> bool:
            path, _ = QFileDialog.getOpenFileName(
                self, "Load 3D Avatar", str(self._save_dir), "Rigged avatars (*.glb *.gltf *.blend *.zip)"
            )
            if not path:
                return False
            self._load_avatar(Path(path))
            return True

        def _load_avatar(self, path: Path) -> None:
            if self._avatar_loading:
                return
            self._avatar_loading = True
            self._avatar_lbl.setText(f"Loading {path.name}...")

            def _work() -> None:
                try:
                    from .avatar_video import AvatarPreview
                    from .blend_avatar import load_avatar

                    pv = AvatarPreview(load_avatar(path))
                    # First draw compiles the renderer; do it here instead of on the GUI or render thread
                    pv.draw_in_cloud(
                        np.zeros((64, 64, 4), dtype=np.uint8), _avatar_rest_pose(), cam_pos=np.array([0.0, 0.0, -1.0], dtype=np.float32),
                        r_cam=np.eye(3, dtype=np.float32), f_px=60.0, cx_o=32.0, cy_o=32.0,
                    )
                    self._avatar_loaded_sig.emit(pv, path.name, "")
                except Exception as exc:
                    self._avatar_loaded_sig.emit(None, path.name, f"{type(exc).__name__}: {exc}")

            threading.Thread(target=_work, name="StudioAvatarLoad", daemon=True).start()

        def _on_avatar_loaded(self, preview: Any, name: str, err: str) -> None:
            self._avatar_loading = False
            if preview is None:
                self._avatar_lbl.setText(f"Avatar: {self._avatar.avatar.name}" if self._avatar is not None else "No avatar loaded")
                if self._avatar is None:
                    self._set_avatar_switch(False)
                InfoBar.error("Could Not Load Avatar", f"{name}: {err}"[:240], duration=8000, position=InfoBarPosition.TOP, parent=self)
                return
            old, self._avatar = self._avatar, preview
            if old is not None:
                old.close()
            self._avatar_pose_key = None
            self._avatar_lbl.setText(f"Avatar: {name}")
            if not self._avatar_sw.isChecked():
                self._avatar_sw.setChecked(True)
            self._request_redraw()

        def _avatar_bg_kind(self) -> str:
            lbl = self._avatar_bg_combo.currentText()
            return next((k for name, k in STUDIO_AVATAR_BACKGROUNDS if name == lbl), "color")

        def _avatar_background(self) -> Any:
            """Current `AvatarBackground`, or None when an image/video still has to be chosen."""
            from .avatar_video import AvatarBackground

            kind = self._avatar_bg_kind()
            if kind in ("image", "video"):
                path = self._avatar_bg_files[kind]
                return AvatarBackground(kind, path=path) if path else None
            if kind == "green":
                return AvatarBackground("color", color_bgr=(64, 177, 0))
            return AvatarBackground(kind, color_bgr=self._avatar_bg_color)

        def _on_avatar_bg_changed(self, _txt: str) -> None:
            kind = self._avatar_bg_kind()
            self._btn_avatar_bg.setEnabled(kind in ("color", "image", "video"))
            if kind in ("image", "video") and not self._avatar_bg_files[kind]:
                self._choose_avatar_background()
            self._request_redraw()

        def _choose_avatar_background(self) -> None:
            kind = self._avatar_bg_kind()
            if kind == "color":
                b, g, r = self._avatar_bg_color
                col = QColorDialog.getColor(QColor(r, g, b), self, "Avatar Background Color")
                if col.isValid():
                    self._avatar_bg_color = (col.blue(), col.green(), col.red())
            elif kind in ("image", "video"):
                flt = "Images (*.png *.jpg *.jpeg *.bmp *.webp)" if kind == "image" else "Videos (*.mp4 *.mov *.mkv *.avi *.webm)"
                path, _ = QFileDialog.getOpenFileName(self, f"Avatar Background {kind.title()}", str(Path.home()), flt)
                if path:
                    self._avatar_bg_files[kind] = path
                elif not self._avatar_bg_files[kind]:
                    self._avatar_bg_combo.setCurrentIndex(0)
            self._request_redraw()

        def _avatar_out_size(self) -> tuple[int, int]:
            lbl = self._avatar_size_combo.currentText()
            return next((sz for name, sz in STUDIO_AVATAR_VIDEO_SIZES if name == lbl), (1920, 1080))

        def _toggle_avatar_record(self) -> None:
            if self._avatar_rec is not None:
                self._stop_avatar_recording()
                return
            if self._avatar is None or not self._avatar_sw.isChecked():
                InfoBar.warning("No Avatar", "Load an avatar and turn on '3D Avatar' first.", duration=3500, position=InfoBarPosition.TOP, parent=self)
                return
            bg = self._avatar_background()
            if bg is None:
                self._choose_avatar_background()
                bg = self._avatar_background()
                if bg is None:
                    return
            from .avatar_video import AvatarVideoRecorder

            w, h = self._avatar_out_size()
            now = time.perf_counter()
            try:
                self._avatar_rec = AvatarVideoRecorder(
                    self._avatar.avatar,
                    self._save_dir / f"kononect_avatar_{time.strftime('%Y%m%d_%H%M%S')}",
                    background=bg, width=w, height=h,
                    fps=float(self._avatar_fps_combo.currentText().split()[0]),
                    supersample=1 if h * w > 1920 * 1080 else 2,
                    t0=now,
                )
            except Exception as exc:
                InfoBar.error("Could Not Start Avatar Recording", str(exc)[:240], duration=8000, position=InfoBarPosition.TOP, parent=self)
                return
            self._avatar_rec_t0 = now
            self._avatar_pose_key = None  # push the current pose as frame 0
            self._btn_avatar_rec.setText("Stop Avatar Recording")
            if not self._avatar_layout_on():
                self._layout_combo.setCurrentText(STUDIO_LAYOUTS[8])
            self._update_timer_pacing()
            self._request_redraw()

        def _stop_avatar_recording(self) -> None:
            rec = self._avatar_rec
            if rec is None:
                return
            self._avatar_rec = None
            rec.request_stop()
            self._avatar_finishing.append(rec)
            self._btn_avatar_rec.setText("Record Avatar")

        def _pose_for_screen(self) -> tuple[Any, Any]:
            """Skeleton and avatar for the moment at which the picture being drawn will be seen. Called by the drawing thread."""
            sk, av, runner = self._last_skeleton, self._avatar_pose, self._multi_skel_runner
            self._pose_asked_at = now = time.perf_counter()
            j = runner.pose_at(now + self._until_seen_s) if runner is not None and sk is not None and sk.active else None
            if j is None:
                return sk, av
            from dataclasses import replace as _dc_replace

            late = _dc_replace(sk, joints_3d=j[: sk.joints_3d.shape[0]].astype(np.float32))
            if av is not None and av.active:
                from .blend_avatar import to_display_joints

                fl = self._avatar_floor
                was, then = (to_display_joints(s.joints_3d, s.states, lr_swapped=s.lr_swapped, mirror=av.native_handed, floor_level=fl)[0] for s in (sk, late))
                if np.abs(av.joints - was).max() < 1e-3:          # else it holds another pose on purpose
                    av = _dc_replace(av, joints=then, t=now + self._until_seen_s)
            return late, av

        def _update_avatar(self, now: float) -> None:
            """Refresh the avatar pose from the newest skeleton, feed the recorder, and report finished videos."""
            on = self._avatar is not None and self._avatar_sw.isChecked()
            if on:
                sk = self._last_skeleton if self._skel_enabled else None
                fl = self._avatar_floor = self._floor_level_xf if self._level_floor_sw.isChecked() else None
                key = (self._last_skel_gen, id(sk), self._mirror_sw.isChecked(), self._floor_gen if fl is not None else -1, self._avatar_orbit)
                if key != self._avatar_pose_key:
                    self._avatar_pose_key = key
                    if self._avatar_stab is None:
                        from .avatar_video import AvatarPoseStabilizer

                        self._avatar_stab = AvatarPoseStabilizer()
                    if sk is not None:
                        y, p, z = self._avatar_orbit
                        self._avatar_pose = self._avatar_stab.update(
                            now, sk.joints_3d, sk.states, lr_swapped=sk.lr_swapped, mirror=self._mirror_sw.isChecked(),
                            floor_level=fl, yaw_deg=y, pitch_deg=p, zoom=z, active=sk.active,
                        )
                        if self._avatar_rec is not None:
                            self._avatar_rec.push_pose(self._avatar_pose)
                    else:
                        self._avatar_pose = None
                elif self._avatar_rec is not None and self._avatar_pose is not None and now - self._avatar_pose.t > 0.10:
                    # Paused clip or idle tracker: keep the avatar standing instead of letting the pose expire
                    from dataclasses import replace as _dc_replace

                    self._avatar_pose = _dc_replace(self._avatar_pose, t=now)
                    self._avatar_rec.push_pose(self._avatar_pose)

            txt = ""
            if self._avatar_rec is not None:
                if self._avatar_rec.result is not None:  # the encoder failed mid-recording
                    self._stop_avatar_recording()
                else:
                    txt = f"Recording {now - self._avatar_rec_t0:.0f} s"
            for rec in list(self._avatar_finishing):
                if rec.result is None:
                    txt = txt or f"Finishing video: {rec.frames_written}/{rec.total_frames} frames"
                    continue
                self._avatar_finishing.remove(rec)
                r = rec.result
                if r.error or r.frames == 0:
                    InfoBar.error("Avatar Recording Failed", (r.error or "0 frames written")[:240], duration=9000, position=InfoBarPosition.TOP, parent=self)
                else:
                    InfoBar.success("Avatar Video Saved", f"{r.path.name} ({r.duration_s:.1f} s, {r.codec}) in {r.path.parent}", duration=8000, position=InfoBarPosition.TOP, parent=self)
            if txt != self._avatar_rec_lbl.text():
                self._avatar_rec_lbl.setText(txt)
                self._avatar_rec_lbl.setVisible(bool(txt))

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

            r_opts_wrap = QWidget(c_inst)
            r_opts = FlowLayout(r_opts_wrap, needAni=False)
            r_opts.setContentsMargins(0, 0, 0, 0)
            r_opts.setHorizontalSpacing(10)
            r_opts.setVerticalSpacing(6)
            self._inst_models_cb = CheckBox("Download FP16 ONNX Models", r_opts_wrap)
            self._inst_models_cb.setChecked(True)
            r_opts.addWidget(self._inst_models_cb)
            self._inst_preset_combo = ComboBox(r_opts_wrap)
            self._inst_preset_combo.addItems(["balanced", "mocap", "all"])
            self._inst_preset_combo.setFixedWidth(110)
            r_opts.addWidget(self._inst_preset_combo)
            self._inst_plugin_cb = CheckBox("Install Amethyst VR Plugin", r_opts_wrap)
            self._inst_plugin_cb.setChecked(True)
            r_opts.addWidget(self._inst_plugin_cb)
            self._inst_flash_cb = CheckBox("Flash High-Hz Bank B Firmware (1414/1473)", r_opts_wrap)
            self._inst_flash_cb.setChecked(False)
            r_opts.addWidget(self._inst_flash_cb)
            il.addWidget(r_opts_wrap)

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

            flag_str = " ".join(flags)
            bootstrap_ps = sdk_bootstrap_script(target_dir, flag_str)

            self._inst_log.clear()
            self._inst_log.appendPlainText(f"[*] Starting One-Click Install -> {target_dir} ({flag_str})")
            self._btn_oneclick_install.setEnabled(False)
            self._btn_oneclick_install.setText("Installing...")
            self._inst_prog.setRange(0, 0)  # indeterminate pulsing Fluent bar

            proc = QProcess(self)
            proc_env = QProcessEnvironment.systemEnvironment()
            proc_env.insert("PYTHONUNBUFFERED", "1")
            proc.setProcessEnvironment(proc_env)
            proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            proc.readyReadStandardOutput.connect(
                lambda: self._inst_log.appendPlainText(bytes(proc.readAllStandardOutput()).decode("utf-8", errors="replace").rstrip())
            )
            proc.finished.connect(self._on_install_finished)
            self._install_proc = proc
            proc.start("powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", bootstrap_ps])
            proc.closeWriteChannel()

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
            self._last_found_cameras = found
            entries, hint_txt, diag_lines = build_studio_camera_entries(found)
            self._cam_specs = entries
            self._cam_combo.clear()
            if entries:
                for lbl, _ in entries:
                    self._cam_combo.addItem(lbl)
                self._cam_combo.setCurrentIndex(0)
            else:
                self._cam_combo.addItem("(No cameras detected)")
            self._cam_hint.setText(hint_txt)
            self._diag_report.setText("\n".join(diag_lines))

        def _on_open_rig_mixer(self) -> None:
            """Interactive Multikonnect Rig Builder: combine >= 1 Kinect with ANY number of external Webcams, PS3 Eyes, or IP cams."""
            found = self._last_found_cameras or discover_all_cameras(probe_webcams=True)

            dlg = QDialog(self)
            dlg.setWindowTitle("Multikonnect Rig Builder — Mix Kinects + External Cameras (Unlimited Scaling)")
            dlg.setMinimumWidth(540)
            dlg.setStyleSheet("QDialog { background-color: #1c2028; color: #e6edf5; }")
            lay = QVBoxLayout(dlg)
            lay.setSpacing(10)
            lay.addWidget(StrongBodyLabel("Select Cameras for Your Multikonnect Rig", dlg))
            lay.addWidget(
                CaptionLabel(
                    "Mix any number of Xbox 360 Kinects, PlayStation 3 Eyes, external USB Webcams, or RTSP/HTTP cameras "
                    "(scales until USB/system bandwidth limit). Minimum requirement: at least 1 Xbox 360 Kinect "
                    "for metric 3D depth scale & floor grounding. Built-in laptop & virtual cameras are hidden by default.",
                    dlg,
                )
            )

            cb_show_builtin = CheckBox("Include built-in laptop & virtual cameras (off by default)", dlg)
            cb_show_builtin.setChecked(False)
            lay.addWidget(cb_show_builtin)

            sc = ScrollArea(dlg)
            sc.setWidgetResizable(True)
            sc.setMaximumHeight(280)
            box_w = QWidget()
            box_l = QVBoxLayout(box_w)
            box_l.setSpacing(6)
            sc.setWidget(box_w)
            lay.addWidget(sc)
            checks: list[tuple[CheckBox, str, bool]] = []  # (checkbox, spec, is_kinect)

            extra_edit = LineEdit(dlg)
            extra_edit.setPlaceholderText("Optional extra specs (comma-separated): webcam:4:640x480@30, rtsp://192.168.1.50/stream")
            lay.addWidget(CaptionLabel("Extra USB Webcam Indices / IP Camera URLs (scales to any count):", dlg))
            lay.addWidget(extra_edit)

            summary_lbl = CaptionLabel("", dlg)
            lay.addWidget(summary_lbl)

            btn_row = QHBoxLayout()
            btn_cancel = PushButton("Cancel", dlg)
            btn_apply = PrimaryPushButton("Use This Rig", dlg)
            btn_row.addStretch(1)
            btn_row.addWidget(btn_cancel)
            btn_row.addWidget(btn_apply)
            lay.addLayout(btn_row)

            def _refresh_counts() -> None:
                n_k = sum(1 for cb, _, is_k in checks if is_k and cb.isChecked())
                n_a = sum(1 for cb, _, is_k in checks if (not is_k) and cb.isChecked())
                extras = [s.strip() for s in extra_edit.text().split(",") if s.strip()]
                n_k_ex = sum(1 for s in extras if s.lower().startswith("kinect:"))
                n_k_tot = n_k + n_k_ex
                n_a_tot = n_a + (len(extras) - n_k_ex)
                if n_k_tot < 1:
                    summary_lbl.setText(f"Selected: 0 Kinects + {n_a_tot} Aux — at least 1 Kinect is required for 3D tracking!")
                    summary_lbl.setStyleSheet("color: #ff7b72;")
                    btn_apply.setEnabled(False)
                else:
                    summary_lbl.setText(f"Selected: {n_k_tot} Kinect(s) + {n_a_tot} Webcam/Aux = {n_k_tot + n_a_tot} total cameras (READY)")
                    summary_lbl.setStyleSheet("color: #58d5a8;")
                    btn_apply.setEnabled(True)

            def _populate_camera_checks(found_dict: dict[str, Any]) -> None:
                checks.clear()
                while box_l.count():
                    it = box_l.takeAt(0)
                    w_it = it.widget() if it is not None else None
                    if w_it is not None:
                        w_it.deleteLater()
                kinects_l = list(found_dict.get("kinects", []))
                ps3_l = list(found_dict.get("ps3_eyes", []))
                webcams_l = list(found_dict.get("webcams", []))
                ign_l = list(found_dict.get("ignored_webcams", []))
                p_bus_cnt: dict[int, int] = {}
                for p in ps3_l:
                    pb = p.get("bus")
                    if pb is not None:
                        p_bus_cnt[int(pb)] = p_bus_cnt.get(int(pb), 0) + 1

                for idx, k in enumerate(kinects_l):
                    st = str(k.get("status", "ready"))
                    cb = CheckBox(f"Xbox 360 Kinect #{idx} (bus {k.get('bus')}:{k.get('address')}) [{st.upper()}]", box_w)
                    cb.setChecked(st == "ready")
                    cb.setEnabled(st == "ready")
                    cb.stateChanged.connect(lambda _s: _refresh_counts())
                    box_l.addWidget(cb)
                    checks.append((cb, f"kinect:{idx}:rgbd:__PROF__", True))

                for idx, p in enumerate(ps3_l):
                    pb = p.get("bus")
                    pw, ph, pfps = recommend_ps3_eye_mode(p, kinects_l, total_ps3_eyes_on_bus=p_bus_cnt.get(int(pb), 1) if pb is not None else len(ps3_l))
                    cb = CheckBox(f"PlayStation 3 Eye #{idx} ({pw}x{ph}@{pfps}, bus {pb}) [WinUSB RGB Aux]", box_w)
                    cb.setChecked(True)
                    cb.stateChanged.connect(lambda _s: _refresh_counts())
                    box_l.addWidget(cb)
                    checks.append((cb, f"ps3eye:{idx}:{pw}x{ph}@{pfps}", False))

                for w in webcams_l:
                    wname = str(w.get("name") or f"USB Webcam #{w['device_index']}")
                    tag = "Built-in" if w.get("is_builtin") else ("Virtual" if w.get("is_virtual") else "External USB")
                    cb = CheckBox(
                        f"{wname} (#{w['device_index']}, {w['width']}x{w['height']}@{w['fps']:.0f}fps) [{tag}]",
                        box_w,
                    )
                    cb.setChecked(not bool(w.get("is_builtin") or w.get("is_virtual")))
                    cb.stateChanged.connect(lambda _s: _refresh_counts())
                    box_l.addWidget(cb)
                    checks.append((cb, str(w["spec"]), False))

                if ign_l and not cb_show_builtin.isChecked():
                    ign_lbl = CaptionLabel(
                        f"Auto-ignored {len(ign_l)} built-in/virtual cam(s): "
                        + ", ".join(str(x.get("name", "?")) for x in ign_l[:4]),
                        box_w,
                    )
                    ign_lbl.setStyleSheet("color: #8899aa;")
                    box_l.addWidget(ign_lbl)

                if not checks:
                    box_l.addWidget(BodyLabel("No cameras detected yet — plug in >= 1 Kinect + any external webcams, then click Rescan.", box_w))
                box_l.addStretch(1)
                _refresh_counts()

            def _on_toggle_builtin(state: int) -> None:
                inc = bool(cb_show_builtin.isChecked())
                refound = discover_all_cameras(probe_webcams=True, include_builtin=inc, include_virtual=inc)
                _populate_camera_checks(refound)

            cb_show_builtin.stateChanged.connect(_on_toggle_builtin)
            _populate_camera_checks(found)
            extra_edit.textChanged.connect(lambda _t: _refresh_counts())
            btn_cancel.clicked.connect(dlg.reject)
            btn_apply.clicked.connect(dlg.accept)

            if dlg.exec() == QDialog.DialogCode.Accepted:
                chosen_specs = [sp for cb, sp, _ in checks if cb.isChecked()]
                chosen_specs.extend(s.strip() for s in extra_edit.text().split(",") if s.strip())
                if not chosen_specs:
                    return
                n_k_sel = sum(1 for s in chosen_specs if s.lower().startswith("kinect:"))
                n_aux_sel = len(chosen_specs) - n_k_sel
                lbl = f"Custom Mix: {n_k_sel} Kinect{'s' if n_k_sel != 1 else ''} + {n_aux_sel} Aux ({len(chosen_specs)} Cams)"
                self._cam_specs = [(l, sp) for l, sp in self._cam_specs if not l.startswith("Custom Mix:")]
                self._cam_specs.insert(0, (lbl, chosen_specs))
                self._cam_combo.clear()
                for l, _ in self._cam_specs:
                    self._cam_combo.addItem(l)
                self._cam_combo.setCurrentIndex(0)
                if self._rig is not None:
                    self._disconnect_live()
                self._connect_live()

        def _refresh_calibration_ui(self) -> None:
            self._calib_summary = _inspect_calibration_file(self._calib_path)
            if not hasattr(self, "_calib_badge_lbl"):
                return
            if self._calib_summary is not None:
                h = float(self._calib_summary["height_m"])
                blk = float(self._calib_summary["clothing_bulk_index"])
                q_pct = float(self._calib_summary["calibration_quality"]) * 100.0
                auto_ok = bool(self._calib_summary["autoload_ok"])
                tag = "ACTIVE" if auto_ok else "LOW-Q"
                self._calib_badge_lbl.setText(f"360° Calib ({tag}): {h:.2f}m · bulk {blk:.2f}x · Q {q_pct:.0f}%")
                self._calib_badge_lbl.setStyleSheet("color: #58d5a8;" if auto_ok else "color: #f0b85a;")
                self._btn_clear_calib.setEnabled(True)
            else:
                self._calib_badge_lbl.setText("360° Calib: Not calibrated")
                self._calib_badge_lbl.setStyleSheet("color: #9aa7b8;")
                self._btn_clear_calib.setEnabled(self._calib_path.exists())

        def _toggle_calibration(self, checked: bool) -> None:
            if checked:
                has_depth_source = (
                    (self._last_depth is not None and self._last_depth.size > 0)
                    or (self._rig is not None and any(isinstance(n, KinectNode) for n in self._nodes))
                    or (self._player is not None)
                )
                if not has_depth_source:
                    self._btn_calibrate.blockSignals(True)
                    self._btn_calibrate.setChecked(False)
                    self._btn_calibrate.blockSignals(False)
                    InfoBar.warning(
                        "Depth Stream Required",
                        "Connect a Kinect or open an RGB-D .zip clip before starting 360° Body Calibration.",
                        duration=4500,
                        position=InfoBarPosition.TOP,
                        parent=self,
                    )
                    return
                if self._player is not None and self._play_paused:
                    self._play_paused = False
                    self._btn_play.setIcon(FIF.PAUSE)
                    self._play_last_t = time.perf_counter()
                    self._update_timer_pacing()
                if self._calib_worker is not None:
                    self._calib_worker.stop()
                self._calib_worker = _StudioCalibratorWorker(
                    on_update=self._calib_update_sig.emit,
                    dcol=self._last_dcol,
                )
                self._calib_active = True
                self._last_calib_overlay = StudioCalibrationOverlay(
                    active=True,
                    guidance="Stand upright and turn slowly in a circle",
                )
                self._last_calib_gen += 1
                self._last_calib_submitted_gen = -1
                self._last_calib_submit_ts = 0.0
                self._btn_calibrate.setText("Finish 360°")
                InfoBar.info(
                    "360° Calibration Active",
                    "Stand upright in full view and turn slowly in a circle (12 sectors). Auto-finishes when ready!",
                    duration=5000,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                self._request_redraw()
            else:
                if self._calib_worker is not None:
                    ov, _, final_prof, cerr, fin = self._calib_worker.poll()
                    if fin:
                        # Worker already auto-finalized before Qt delivered _calib_update_sig: preserve result!
                        self._on_calibration_finished(final_prof, cerr)
                        return
                    if ov.frames_used >= 6 and ov.sectors_covered >= 4:
                        self._btn_calibrate.setEnabled(False)
                        self._calib_worker.request_finalize()
                        return
                was_active = self._abort_active_calibration()
                if was_active:
                    InfoBar.info(
                        "360° Calibration Cancelled",
                        "Turnaround stopped before enough sectors were captured — previous calibration unchanged.",
                        duration=3500,
                        position=InfoBarPosition.TOP,
                        parent=self,
                    )
                self._request_redraw()

        def _abort_active_calibration(self) -> bool:
            """Stop any in-progress 360° calibration worker and reset calibration UI cleanly."""
            was_active = bool(self._calib_active or self._calib_worker is not None)
            if self._calib_worker is not None:
                self._calib_worker.stop()
                self._calib_worker = None
            self._calib_active = False
            self._last_calib_overlay = None
            if hasattr(self, "_btn_calibrate"):
                self._btn_calibrate.blockSignals(True)
                self._btn_calibrate.setChecked(False)
                self._btn_calibrate.setEnabled(True)
                self._btn_calibrate.setText("360° Calibrate")
                self._btn_calibrate.blockSignals(False)
            return was_active

        def _on_calib_worker_update(self) -> None:
            self._poll_calibration_worker()
            self._request_redraw()

        def _poll_calibration_worker(self) -> None:
            worker = self._calib_worker
            if worker is None:
                return
            ov, cgen, final_prof, cerr, finished = worker.poll()
            self._last_calib_overlay = ov
            self._last_calib_gen = cgen
            if finished:
                self._on_calibration_finished(final_prof, cerr)

        def _on_calibration_finished(self, profile: Any, err: str) -> None:
            if self._calib_worker is not None:
                self._calib_worker.stop()
                self._calib_worker = None
            self._calib_active = False
            self._last_calib_overlay = None
            self._btn_calibrate.blockSignals(True)
            self._btn_calibrate.setChecked(False)
            self._btn_calibrate.setEnabled(True)
            self._btn_calibrate.setText("360° Calibrate")
            self._btn_calibrate.blockSignals(False)

            if err:
                InfoBar.error(
                    "360° Calibration Failed",
                    err[:180],
                    duration=6000,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                self._request_redraw()
                return

            if profile is None or int(getattr(profile, "frames_used", 0)) < 1:
                InfoBar.warning(
                    "360° Calibration Incomplete",
                    "No valid body frames were captured. Step into full camera view and try again.",
                    duration=4500,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                self._request_redraw()
                return

            try:
                saved_path = profile.save(self._calib_path)
            except OSError as exc:
                InfoBar.error(
                    "360° Calibration Save Failed",
                    f"Could not write {self._calib_path}: {str(exc)[:140]}",
                    duration=6000,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                self._request_redraw()
                return
            self._refresh_calibration_ui()
            hot_note = ""
            if self._skel_runner is not None:
                self._skel_runner.set_body_calibration(saved_path)
                hot_note = " · Applied live to Skeleton Tracker!"
            InfoBar.success(
                "360° Body Calibration Saved!",
                (
                    f"Height {profile.height_m:.2f}m · Clothing bulk {profile.clothing_bulk_index:.2f}x · "
                    f"Quality {profile.calibration_quality * 100.0:.0f}% ({profile.sectors_covered}/12 sectors) -> "
                    f"{saved_path}{hot_note}"
                ),
                duration=7500,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            self._refresh_telemetry_label(time.perf_counter(), force=True)
            self._request_redraw()

        def _clear_body_calibration(self) -> None:
            self._abort_active_calibration()
            existed = self._calib_path.exists()
            try:
                self._calib_path.unlink(missing_ok=True)
            except Exception as exc:
                InfoBar.warning("Clear Calibration Failed", str(exc), duration=4500, position=InfoBarPosition.TOP, parent=self)
                return
            self._refresh_calibration_ui()
            if self._skel_runner is not None:
                self._skel_runner.set_body_calibration(None)
            InfoBar.info(
                "360° Calibration Cleared",
                (
                    "Deleted body_calibration.json and reset tracker to default proportions."
                    if existed
                    else "Tracker calibration reset to default proportions."
                ),
                duration=4000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            self._refresh_telemetry_label(time.perf_counter(), force=True)
            self._request_redraw()

        def _selected_cloud_color_mode(self) -> str:
            lbl = self._cloud_color_combo.currentText() if hasattr(self, "_cloud_color_combo") else "True RGB"
            return next((code for name, code in STUDIO_CLOUD_COLOR_MODES if name == lbl), "rgb")

        def _selected_cloud_render_mode(self) -> str:
            lbl = self._cloud_mode_combo.currentText() if hasattr(self, "_cloud_mode_combo") else ""
            return next((code for name, code in STUDIO_3D_RENDER_MODES if name == lbl), "gaussian_splat")

        def _on_cloud_mode_changed(self, _txt: str = "") -> None:
            if hasattr(self, "_gsplat_engine") and self._gsplat_engine is not None:
                self._gsplat_engine.invalidate_scene()
                if self._selected_cloud_render_mode() == "gaussian_splat":
                    self._gsplat_engine.ensure_started()
            self._request_redraw()

        def _on_gsplat_engine_ready(self) -> None:
            self._request_redraw()
            self._refresh_telemetry_label(time.perf_counter(), force=True)

        def _on_reset_splat_bg(self) -> None:
            if hasattr(self, "_gsplat_engine") and self._gsplat_engine is not None:
                self._gsplat_engine.reset_background()
            if getattr(self, "_multi_skel_runner", None) is not None:
                self._multi_skel_runner.reset_splat_background()
            InfoBar.info(
                "Persisted Background Reset",
                "Cleared 3D Gaussian background map (Explorer + Splat Skeleton) — re-learning static room geometry automatically.",
                duration=3500,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            self._request_redraw()

        def _selected_depth_engine_mode(self) -> str:
            lbl = self._depth_engine_combo.currentText() if hasattr(self, "_depth_engine_combo") else ""
            return next((code for name, code in STUDIO_DEPTH_ENGINES if name == lbl), "chrono_gpu")

        def _on_depth_engine_changed(self, _txt: str = "") -> None:
            if hasattr(self, "_depth_engine") and self._depth_engine is not None:
                self._depth_engine.reset_temporal()
                if self._selected_depth_engine_mode() == "chrono_gpu":
                    self._depth_engine.ensure_started()
            self._valid_pct_gen = -1
            self._request_redraw()

        def _on_depth_engine_ready(self) -> None:
            self._valid_pct_gen = -1
            self._request_redraw()
            self._refresh_telemetry_label(time.perf_counter(), force=True)

        def _apply_live_sync_mode(self, mode_s: str) -> None:
            kinect_nodes = [n for n in self._nodes if isinstance(n, KinectNode)]
            if len(kinect_nodes) < 2:
                return
            if self._sync_coord is not None:
                try:
                    self._sync_coord.stop()
                except Exception:
                    pass
                self._sync_coord = None
            self._tdm_depth_hold.reset_peaks()
            self._sync_coord = MultiKinectSyncCoordinator(
                kinect_nodes,
                mode=mode_s,  # type: ignore[arg-type]
                calibration=self._rig_calibration,
            )
            self._sync_coord.start()
            act = self._sync_coord.active_mode
            models_s = "+".join(n.kinect_model for n in kinect_nodes)
            prof_s = getattr(kinect_nodes[0].camera.profile, "name", "bulk")
            self._status_lbl.setText(f"LIVE: {len(kinect_nodes)}× KINECT ({models_s} · {prof_s} · {act.upper()})")
            self._request_redraw()

        def _apply_live_rig_placement(self, placement_s: str) -> None:
            if len(self._nodes) < 2:
                return
            exts = default_multikinect_extrinsics(len(self._nodes), placement_s)
            for i, nd in enumerate(self._nodes):
                if i < len(exts):
                    nd.extrinsics, nd.placed = exts[i], i == 0
            for i, vw in enumerate(self._last_multi_views):
                if i < len(exts):
                    vw.extrinsics = exts[i]
            self._rig_calibrated = False
            self._fg_motion_aligners.clear()
            self._auto_align_pending = True
            self._auto_align_t0 = time.perf_counter()
            self._frame_gen += 1
            self._request_redraw()

        def _load_matching_rig_calibration(self, nodes: list[CameraNode]) -> RigCalibration | None:
            """The saved places of these cameras, if those with depth are all known. Others find theirs while somebody moves."""
            for cand_path in (self._rig_calib_path, Path(__file__).resolve().parent.parent / "multikonnect_rig.json"):
                if cand_path.is_file():
                    try:
                        cal = RigCalibration.load(cand_path).for_cameras({n.cam_id: n.port for n in nodes})
                        if all(n.cam_id in cal.cameras for n in nodes if n.modality != CameraModality.RGB):
                            return cal
                    except Exception:
                        pass
            return None

        def _start_cloud_align_async(self, *, auto_triggered: bool = False) -> bool:
            """Run zero-prior full-360° ORB RGB-D + Floor RANSAC + 8-ch BEV + 3D Trimmed ICP across depth-capable Kinects."""
            if len(self._last_multi_views) < 2 or len(self._nodes) < 2:
                return False
            with self._cloud_align_lock:
                if self._cloud_align_busy:
                    return False
                depth_views = [vw for vw in self._last_multi_views if vw.depth_m is not None and vw.depth_m.size > 0]
                if len(depth_views) < 2:
                    return False
                ref_vw = depth_views[0]
                jobs: list[tuple[str, np.ndarray, np.ndarray | None, CameraExtrinsics, CameraIntrinsics | None, int, bool]] = []
                for vw in depth_views[1:]:
                    if vw.extrinsics is not None:
                        s_rgb_cp = vw.rgb_bgr.copy() if (vw.rgb_bgr is not None and vw.rgb_bgr.size > 0) else None
                        jobs.append((
                            vw.cam_id,
                            vw.depth_m.copy(),
                            s_rgb_cp,
                            vw.extrinsics,
                            vw.depth_intrinsics,
                            int(vw.dcol),
                            bool(vw.flip_depth_x),
                        ))
                if not jobs:
                    return False
                ref_dep_copy = ref_vw.depth_m.copy()
                ref_rgb_copy = ref_vw.rgb_bgr.copy() if (ref_vw.rgb_bgr is not None and ref_vw.rgb_bgr.size > 0) else None
                ref_ext_snap = ref_vw.extrinsics or CameraExtrinsics.identity_kononect_world()
                ref_intr_snap = ref_vw.depth_intrinsics
                ref_dcol_snap = int(ref_vw.dcol)
                ref_flip_snap = bool(ref_vw.flip_depth_x)
                pl_s = self._placement_combo.currentText() if hasattr(self, "_placement_combo") else STUDIO_RIG_PLACEMENTS[0]
                full_360 = ("auto" in str(pl_s).lower())
                self._cloud_align_busy = True

            def _worker() -> None:
                out_list: list[tuple[str, CloudAlignmentResult, bool]] = []
                try:
                    for cid_s, s_dep, s_rgb, s_ext, s_intr, s_dcol, s_flip in jobs:
                        res = align_multikinect_clouds_floor_icp(
                            ref_dep_copy,
                            s_dep,
                            s_ext,
                            ref_ext=ref_ext_snap,
                            ref_rgb_bgr=ref_rgb_copy,
                            sec_rgb_bgr=s_rgb,
                            ref_depth_intr=ref_intr_snap,
                            sec_depth_intr=s_intr,
                            ref_dcol=ref_dcol_snap,
                            sec_dcol=s_dcol,
                            ref_flip_x=ref_flip_snap,
                            sec_flip_x=s_flip,
                            depth_is_kinect_ir=True,
                            search_full_360=full_360,
                            yaw_search_half_deg=52.0,
                            yaw_step_deg=4.0,
                        )
                        out_list.append((cid_s, res, auto_triggered))
                finally:
                    with self._cloud_align_lock:
                        self._cloud_align_results.extend(out_list)
                        self._cloud_align_busy = False

            threading.Thread(target=_worker, name="StudioCloudAutoAlign", daemon=True).start()
            return True

        def _poll_cloud_align_results(self) -> None:
            with self._cloud_align_lock:
                if not self._cloud_align_results:
                    return
                done_items = list(self._cloud_align_results)
                self._cloud_align_results.clear()

            any_applied = False
            any_converged = False
            summaries: list[str] = []
            was_auto = True
            for cid_s, res, is_auto in done_items:
                was_auto = was_auto and is_auto
                if res.floor_ref is not None:
                    self._floor_est_ref = res.floor_ref
                    self._floor_level_xf = build_floor_level_transform(
                        res.floor_ref.normal, res.floor_ref.height_m, target_floor_y=-0.85
                    )
                    self._floor_gen += 1
                # Apply aligned extrinsics if converged OR if floor leveling itself improved pitch/roll/height!
                if res.converged or (res.floor_ref is not None and res.floor_sec is not None):
                    for nd in self._nodes:
                        if nd.cam_id == cid_s:
                            nd.extrinsics, nd.placed = res.extrinsics, nd.placed or res.converged
                    for vw in self._last_multi_views:
                        if vw.cam_id == cid_s:
                            vw.extrinsics = res.extrinsics
                    any_applied = True
                    if res.converged:
                        any_converged = True
                        summaries.append(
                            f"{cid_s}: yaw={res.yaw_deg:+.0f}°, d={res.baseline_m:.2f}m, {res.rmse_m * 100.0:.1f}cm RMSE, {res.overlap_frac * 100:.0f}% overlap"
                        )
            if any_applied:
                self._frame_gen += 1
            if any_converged:
                self._rig_calibrated = True
                self._fg_motion_aligners.clear()
                try:
                    cal = RigCalibration.of(self._nodes, 0.0, "skeleton_free_floor_bev_icp")
                    cal.save(self._rig_calib_path)
                    self._rig_calibration = cal
                except Exception:
                    pass
                InfoBar.success(
                    "Multi-Kinect 3D Clouds Aligned (No Skeleton Needed!)",
                    " | ".join(summaries) + f" — saved to {self._rig_calib_path.name}.",
                    duration=6500,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
            elif any_applied:
                # Room has low/disjoint static overlap (e.g. opposite walls): floors & room enclosure are leveled
                # immediately, and zero-skeleton ForegroundMotionAutoAligner arms automatically to lock total alignment
                # to < 5 cm the moment anyone takes 2 steps in view — zero clicks or skeleton toggle needed!
                for cid_s, res, _ in done_items:
                    if not res.converged:
                        al = ForegroundMotionAutoAligner(min_samples=6, min_span_m=0.55)
                        if res.floor_ref is not None:
                            al._floor_ref = res.floor_ref
                            al._R0, _ = build_floor_level_transform(res.floor_ref.normal, res.floor_ref.height_m, target_floor_y=0.0)
                            al._h0 = float(res.floor_ref.height_m)
                        if res.floor_sec is not None:
                            al._floor_sec = res.floor_sec
                            al._R1, _ = build_floor_level_transform(res.floor_sec.normal, res.floor_sec.height_m, target_floor_y=0.0)
                            al._h1 = float(res.floor_sec.height_m)
                        self._fg_motion_aligners[cid_s] = al
                if not was_auto:
                    InfoBar.info(
                        "Floor Leveled — Live Motion Auto-Align Armed",
                        "Room walls have minimal static overlap; floors & room bounds are leveled. Take 2 steps in view of both Kinects (~2s) to lock exact 3D alignment automatically (no skeleton needed)!",
                        duration=7000,
                        position=InfoBarPosition.TOP,
                        parent=self,
                    )

        def _on_align_kinects(self) -> None:
            if len(self._nodes) < 2:
                InfoBar.info("Multi-Camera Required", "Connect 2+ cameras (>= 1 Kinect + additional Kinects/Webcams) first to align.", duration=4000, position=InfoBarPosition.TOP, parent=self)
                return
            self._rig_calibrated = False
            self._fg_motion_aligners.clear()
            has_2_depth = sum(1 for n in self._nodes if isinstance(n, KinectNode)) >= 2
            started = self._start_cloud_align_async(auto_triggered=False) if has_2_depth else False
            if started:
                InfoBar.info(
                    "Aligning Multi-Kinect 3D Clouds (Skeleton-Free)...",
                    "Running floor-plane leveling + global 2D/3D room ICP across all connected Kinects...",
                    duration=3500,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
            elif not has_2_depth:
                InfoBar.info(
                    "Aligning Mixed Kinect + Webcam Rig...",
                    "RGB Webcams auto-calibrate via Kinect metric 3D skeleton — enable Skeleton and move in view of both cameras for ~2-3s!",
                    duration=5500,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
            if self._skel_enabled and self._multi_skel_runner is not None:
                self._multi_skel_runner.trigger_recalibrate()

        def _stop_all_skeleton_runners(self) -> None:
            if self._skel_runner is not None:
                self._skel_runner.stop()
                self._skel_runner = None
            if self._multi_skel_runner is not None:
                self._multi_skel_runner.stop()
                self._multi_skel_runner = None

        def _toggle_skeleton(self, checked: bool) -> None:
            if checked:
                inst_dir = Path(self._inst_dir_edit.text().strip()) if hasattr(self, "_inst_dir_edit") else self._default_install_dir
                # Enforce minimum-1-Kinect rule for live skeleton tracking (clip playback already carries Kinect RGB-D!)
                if self._rig is not None and not any(isinstance(n, KinectNode) for n in self._nodes):
                    self._btn_skeleton.blockSignals(True)
                    self._btn_skeleton.setChecked(False)
                    self._btn_skeleton.blockSignals(False)
                    self._skel_enabled = False
                    InfoBar.warning(
                        "At Least 1 Kinect Required",
                        "Kononect 3D skeleton tracking requires at least 1 Xbox 360 Kinect for metric depth scale. "
                        "Use 'Mix Cams' or select a Mixed Kinect + Webcam preset!",
                        duration=6500,
                        position=InfoBarPosition.TOP,
                        parent=self,
                    )
                    return
                use_multi = len(self._nodes) >= 2 or len(self._last_multi_views) >= 2
                if use_multi:
                    if self._skel_runner is not None:
                        self._skel_runner.stop()
                        self._skel_runner = None
                    cam_descs: list[dict[str, Any]] = []
                    for nd in self._nodes:
                        intr_n = nd.intrinsics
                        cam_descs.append({
                            "cam_id": nd.cam_id,
                            "modality": nd.modality.value,
                            "width": int(intr_n.width),
                            "height": int(intr_n.height),
                            "fx": float(intr_n.fx),
                            "fy": float(intr_n.fy),
                            "cx": float(intr_n.cx),
                            "cy": float(intr_n.cy),
                            "label": str(nd.label),
                            "port": nd.port,
                        })
                    n_cams = max(len(cam_descs), len(self._last_multi_views), 2)
                    if self._multi_skel_runner is None:
                        m_runner = _StudioMultiSkeletonRunner(
                            num_cams=n_cams,
                            rig_calibration_path=self._rig_calib_path,
                            preferred_install_dir=inst_dir,
                            cam_descriptors=cam_descs if len(cam_descs) >= 2 else None,
                        )
                        ok, msg = m_runner.start()
                        if not ok:
                            self._btn_skeleton.blockSignals(True)
                            self._btn_skeleton.setChecked(False)
                            self._btn_skeleton.blockSignals(False)
                            self._skel_enabled = False
                            mb = MessageBox("Skeleton Tracking Requires SDK Models", msg, self)
                            mb.yesButton.setText("Open Install Tab")
                            mb.cancelButton.setText("Cancel")
                            if mb.exec():
                                self.switchTo(self._page_diag)
                            return
                        m_runner.on_pose = self._pose_sig.emit
                        self._multi_skel_runner = m_runner
                        if not self._rig_calibrated:
                            m_runner.trigger_recalibrate()
                else:
                    if self._multi_skel_runner is not None:
                        self._multi_skel_runner.stop()
                        self._multi_skel_runner = None
                    if self._skel_runner is None:
                        self._refresh_calibration_ui()
                        init_calib = (
                            self._calib_path
                            if (self._calib_summary is not None and bool(self._calib_summary.get("autoload_ok", False)))
                            else None
                        )
                        runner = _StudioSkeletonRunner(preferred_install_dir=inst_dir, body_calibration_path=init_calib)
                        ok, msg = runner.start()
                        if not ok:
                            self._btn_skeleton.blockSignals(True)
                            self._btn_skeleton.setChecked(False)
                            self._btn_skeleton.blockSignals(False)
                            self._skel_enabled = False
                            mb = MessageBox("Skeleton Tracking Requires SDK Models", msg, self)
                            mb.yesButton.setText("Open Install Tab")
                            mb.cancelButton.setText("Cancel")
                            if mb.exec():
                                self.switchTo(self._page_diag)
                            return
                        self._skel_runner = runner
                self._skel_enabled = True
                self._skel_err_shown = ""
                self._skel_ready_announced = False
                self._last_skel_submitted_gen = -1
                if use_multi:
                    al_note = (
                        " Using saved multikonnect_rig.json."
                        if self._rig_calibrated
                        else " Unaligned rig — move in view of all Kinects for ~3s to auto-align 3D clouds!"
                    )
                    InfoBar.info(
                        "Launching Multi-Kinect Fused Cloud Tracker...",
                        f"Starting batched GPU ViTPose + combined multi-Kinect 3D point-cloud capsule alignment.{al_note}",
                        duration=6500,
                        position=InfoBarPosition.TOP,
                        parent=self,
                    )
                else:
                    cal_note = (
                        f" Auto-loading 360° calibration ({self._calib_summary['height_m']:.2f}m, Q={self._calib_summary['calibration_quality'] * 100.0:.0f}%)."
                        if (self._calib_summary is not None and bool(self._calib_summary.get("autoload_ok", False)))
                        else ""
                    )
                    InfoBar.info(
                        "Precompiling Dependencies & Binaries...",
                        f"Precompiling native JIT binaries & GPU kernels in background (one-time per update so tracking has zero compile stalls). Video stays live!{cal_note}",
                        duration=6500,
                        position=InfoBarPosition.TOP,
                        parent=self,
                    )
            else:
                self._skel_enabled = False
                self._last_skeleton = None
                self._last_skel_gen = 0
                self._skel_ready_announced = False
                self._stop_all_skeleton_runners()
            self._request_redraw()

        def _toggle_connect(self) -> None:
            if self._connecting_live:
                # Cancel in-flight connect cleanly
                self._connect_req_id += 1
                self._connecting_live = False
                self._btn_connect.setEnabled(True)
                self._btn_connect.setText("Connect Live")
                self._btn_connect.setIcon(FIF.PLAY)
                self._status_lbl.setText("DISCONNECTED")
                return
            if self._rig is not None:
                self._disconnect_live()
            else:
                self._connect_live()

        def _connect_live(self) -> None:
            if self._connecting_live:
                return
            self._close_player()
            cur_lbl = self._cam_combo.currentText()
            raw_specs = next((sp for lb, sp in self._cam_specs if lb == cur_lbl), [])
            if not raw_specs:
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

            prof_sel = self._prof_combo.currentText() or "auto"
            k_specs_n = sum(1 for sp in raw_specs if sp.startswith("kinect:"))
            eff_prof = prof_sel
            if k_specs_n >= 2 and prof_sel == "auto":
                kin_list = list(self._last_found_cameras.get("kinects", []))
                buses = [int(k["bus"]) for k in kin_list if str(k.get("status", "ready")) == "ready" and k.get("bus") is not None]
                b_cnt: dict[int, int] = {}
                for b in buses:
                    b_cnt[b] = b_cnt.get(b, 0) + 1
                max_shared = max(b_cnt.values()) if b_cnt else k_specs_n
                if max_shared >= 2:
                    eff_prof, _ = recommend_single_hub_profile(max_shared, kinect_model="1473", tdm_active=True)

            specs = [sp.replace("__PROF__", eff_prof) for sp in raw_specs]
            rm_sel = self._range_combo.currentText() or "normal"
            pl_s = self._placement_combo.currentText() if hasattr(self, "_placement_combo") else STUDIO_RIG_PLACEMENTS[0]
            exp_code = self._selected_ir_exposure_mode()
            sync_mode = self._sync_combo.currentText() or "auto"

            # Non-blocking async camera connect — USB enumeration / firmware init NEVER freezes the Qt GUI thread!
            self._connecting_live = True
            self._connect_req_id += 1
            req_id = self._connect_req_id
            self._btn_connect.setText("Connecting...")
            self._btn_connect.setIcon(FIF.SYNC)
            self._status_lbl.setText(f"CONNECTING {len(specs)} CAM{'S' if len(specs) != 1 else ''}...")
            self._status_lbl.setStyleSheet(
                "color: #f0b85a; background: rgba(240,184,90,0.14); border: 1px solid rgba(240,184,90,0.45); "
                "border-radius: 11px; padding: 3px 12px;"
            )

            def _bg_connect() -> None:
                try:
                    nodes: list[CameraNode] = []
                    for i, sp in enumerate(specs):
                        nd = _parse_recorder_cam_spec(sp, i)
                        if isinstance(nd, KinectNode):
                            nd.camera._cap.range_mode = rm_sel  # type: ignore[assignment]
                        nodes.append(nd)

                    kinect_nodes = [n for n in nodes if isinstance(n, KinectNode)]
                    if len(nodes) >= 2:
                        validate_multikonnect_rig_nodes(nodes, require_depth_anchor=True)
                    if len(nodes) >= 2 and not isinstance(nodes[0], KinectNode):
                        nodes.sort(key=lambda n: 0 if isinstance(n, KinectNode) else 1)

                    ports = usb_ports()
                    for n in nodes:
                        n.port = ports.get(n.cam_id, "")
                    cal = self._load_matching_rig_calibration(nodes) if len(nodes) >= 2 else None
                    if len(nodes) >= 2:
                        exts_def = default_multikinect_extrinsics(len(nodes), pl_s)
                        for i, n in enumerate(nodes):
                            known = cal.cameras.get(n.cam_id) if cal is not None else None
                            n.placed = i == 0 or known is not None
                            n.extrinsics = exts_def[i]
                            if known is not None:
                                n.intrinsics, n.extrinsics = known.intrinsics, known.extrinsics

                    rig = _LightweightCaptureRig(nodes, skip_failed_aux=True)
                    rig.__enter__()
                    # Keep only live-started nodes if any aux camera failed cleanly
                    live_nodes = [n for n in nodes if n.cam_id in rig.nodes]
                    skipped = list(rig.skipped_cameras)
                    self._connect_done_sig.emit({
                        "req_id": req_id,
                        "ok": True,
                        "rig": rig,
                        "nodes": live_nodes,
                        "cal": cal,
                        "eff_prof": eff_prof,
                        "exp_code": exp_code,
                        "sync_mode": sync_mode,
                        "skipped": skipped,
                    })
                except Exception as exc:
                    self._connect_done_sig.emit({
                        "req_id": req_id,
                        "ok": False,
                        "exc": exc,
                    })

            threading.Thread(target=_bg_connect, name="StudioLiveConnect", daemon=True).start()

        def _on_connect_live_done(self, payload: dict[str, Any]) -> None:
            req_id = int(payload.get("req_id", -1))
            if req_id != self._connect_req_id:
                # Stale/cancelled connect -> clean up any opened rig immediately
                rig_stale = payload.get("rig")
                if rig_stale is not None:
                    try:
                        rig_stale.__exit__(None, None, None)
                    except Exception:
                        pass
                return
            self._connecting_live = False
            if not payload.get("ok"):
                self._btn_connect.setText("Connect Live")
                self._btn_connect.setIcon(FIF.PLAY)
                exc = payload.get("exc")
                if isinstance(exc, KinectError):
                    self._status_lbl.setText(f"ERROR: {exc.code}")
                    self._status_lbl.setStyleSheet(
                        "color: #ff7b72; background: rgba(255,123,114,0.14); border: 1px solid rgba(255,123,114,0.45); "
                        "border-radius: 11px; padding: 3px 12px;"
                    )
                    MessageBox(exc.title, str(exc), self).exec()
                else:
                    self._status_lbl.setText("DISCONNECTED")
                    self._status_lbl.setStyleSheet(
                        "color: #b0bcc9; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); "
                        "border-radius: 11px; padding: 3px 12px;"
                    )
                    MessageBox("Connection Error", str(exc), self).exec()
                return

            rig: _LightweightCaptureRig = payload["rig"]
            nodes: list[CameraNode] = payload["nodes"]
            cal: RigCalibration | None = payload["cal"]
            eff_prof: str = str(payload["eff_prof"])
            exp_code: str = str(payload["exp_code"])
            sync_mode: str = str(payload["sync_mode"])
            skipped: list[tuple[str, str]] = list(payload.get("skipped", []))

            kinect_nodes = [n for n in nodes if isinstance(n, KinectNode)]
            cam_ids = [n.cam_id for n in nodes]
            self._rig_calibration = cal
            self._rig_calibrated = cal is not None
            self._nodes = nodes
            self._rig = rig
            self._last_kinect_seqs = (-1, -1)
            self._kinect_restarts = 0
            self._tdm_depth_hold.clear()
            self._last_multi_views = []
            self._start_feed()
            # Nothing of what a running connection keeps is garbage, and looking through all of it held up the pictures for 0.1 s each time
            gc.unfreeze()
            gc.collect()
            QTimer.singleShot(15000, gc.freeze)
            self._floor_est_ref = None
            self._floor_level_xf = None
            self._floor_est_ts = 0.0
            self._floor_gen += 1
            self._fg_motion_aligners.clear()
            self._auto_align_pending = (len(kinect_nodes) >= 2 and not self._rig_calibrated)
            self._auto_align_t0 = time.perf_counter()
            self._last_cam_seq = -1
            self._shown_error_code = ""
            self._laser_sw.blockSignals(True)
            self._laser_sw.setChecked(True)
            self._laser_sw.blockSignals(False)
            self._btn_connect.setText("Disconnect")
            self._btn_connect.setIcon(FIF.PAUSE)
            self._btn_align_rig.setEnabled(len(nodes) >= 2)

            if skipped:
                sk_txt = "; ".join(f"{cid}: {err[:90]}" for cid, err in skipped)
                InfoBar.warning(
                    title=f"Skipped {len(skipped)} Aux Camera(s)",
                    content=sk_txt,
                    duration=8000,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )

            # Apply selected Onboard IR Exposure profile to ALL connected Kinects
            for kn in kinect_nodes:
                if hasattr(kn.camera._cap, "set_ir_exposure_mode"):
                    try:
                        kn.camera._cap.set_ir_exposure_mode(exp_code)  # type: ignore[arg-type]
                    except Exception:
                        pass

            if len(nodes) >= 2:
                act_sync = "SINGLE-IR"
                if len(kinect_nodes) >= 2:
                    self._sync_coord = MultiKinectSyncCoordinator(
                        kinect_nodes,
                        mode=sync_mode,  # type: ignore[arg-type]
                        calibration=self._rig_calibration,
                    )
                    self._sync_coord.start()
                    act_sync = self._sync_coord.active_mode.upper()
                if self._layout_combo.currentText() not in (STUDIO_LAYOUTS[6], STUDIO_LAYOUTS[7]):
                    self._layout_combo.setCurrentText(STUDIO_LAYOUTS[6])
                n_aux_live = len(nodes) - len(kinect_nodes)
                models_s = "+".join(n.kinect_model + (f" v{n.camera.firmware_version}" if n.camera.firmware_version else "") for n in kinect_nodes)
                prof_s = getattr(kinect_nodes[0].camera.profile, "name", eff_prof) if kinect_nodes else "rgb"
                if n_aux_live > 0:
                    self._status_lbl.setText(
                        f"LIVE: {len(kinect_nodes)}× KINECT + {n_aux_live}× AUX ({len(nodes)} CAMS · {act_sync})"
                    )
                else:
                    self._status_lbl.setText(f"LIVE: {len(kinect_nodes)}× KINECT ({models_s} · {prof_s} · {act_sync})")
                self._status_lbl.setToolTip(
                    f"Multikonnect live rig ({len(kinect_nodes)} Kinects + {n_aux_live} RGB aux cams, "
                    f"sync={act_sync}, profile={prof_s}, rig_calibrated={self._rig_calibrated})."
                )
                if kinect_nodes:
                    self._sync_zmin_for_range(kinect_nodes[0].camera._cap.range_mode)
                if self._skel_enabled and self._multi_skel_runner is None:
                    self._stop_all_skeleton_runners()
                    self._toggle_skeleton(True)
            elif len(nodes) == 1 and isinstance(nodes[0], KinectNode):
                node = nodes[0]
                cap = node.camera._cap
                if node.stock_mode:
                    tr = "STOCK ISO 30+30 Hz"
                    pill_tip = "Stock untouched Kinect firmware (USB Isochronous: 30 Hz RGB + 30 Hz Depth = 60 Hz combined)."
                elif getattr(cap, "_no_numba_clamped", False):
                    tr = "MODDED RAW 32+38 Hz"
                    pill_tip = (
                        "No native fast codec (Rust or Numba) loaded, so lossless Bayer8Z/Depth16Z is off and "
                        "uncompressed USB 2.0 is clamped to zero-loss raw timing (32-42 Hz RGB + 38 Hz Depth). "
                        "Ensure kononect_core_rs.dll or Numba is present for full 87-129 Hz compressed capture."
                    )
                    InfoBar.info(
                        title="Raw USB Mode (32-42 RGB + 38 Depth)",
                        content=(
                            "Native fast codec unavailable (lossless Bayer8Z/Depth16Z off), so modded capture "
                            "uses zero-drop raw timing. Reinstall or launch via SDK for full 87-129 Hz compressed mode."
                        ),
                        duration=7000,
                        position=InfoBarPosition.TOP,
                        parent=self,
                    )
                else:
                    prof_name = getattr(node.camera.profile, "name", "bulk")
                    codec_tag = str(cap.capture_diagnostics().get("codec_backend", "fast")).upper()
                    tr = f"MODDED BULK ({prof_name} · {codec_tag})"
                    pill_tip = (
                        f"Modded bulk_3072_v4 profile '{prof_name}' [{codec_tag} codec] "
                        f"(RGB {'Bayer8Z' if cap.rgb_compressed else 'Raw'} + Depth {'Depth16Z' if cap.depth_compressed else 'Raw'})."
                    )
                self._status_lbl.setText(f"LIVE: KINECT {node.kinect_model} ({tr})")
                self._status_lbl.setToolTip(pill_tip)
                self._range_combo.blockSignals(True)
                self._range_combo.setCurrentText(cap.range_mode)
                self._range_combo.blockSignals(False)
                self._sync_zmin_for_range(cap.range_mode)
            else:
                self._status_lbl.setText(f"LIVE: {', '.join(cam_ids)}")
                self._status_lbl.setToolTip("")
            self._status_lbl.setStyleSheet(
                "color: #58d5a8; background: rgba(88,213,168,0.14); border: 1px solid rgba(88,213,168,0.45); "
                "border-radius: 11px; padding: 3px 12px;"
            )
            self._tl_lbl.setText(
                f"Multi-Kinect Live ({len(nodes)} cameras synced)" if len(nodes) >= 2 else "Live Sensor Stream Active"
            )
            self._update_timer_pacing()
            self._request_redraw()

        def _start_feed(self) -> None:
            """With two or more cameras, a thread of its own brings their pictures to the tracker. Drawing cannot hold it up."""
            self._stop_feed()
            if len(self._nodes) < 2:
                return

            def deliver(views: list[StudioCameraView]) -> None:
                runner = self._multi_skel_runner
                if runner is not None and len(views) >= 2:
                    runner.submit_views(views)

            self._feed = PictureFeed(
                self._nodes, StudioCameraView, self._tdm_depth_hold, self._depth_reg, deliver,
                sync_mode=lambda: self._sync_coord.active_mode.upper() if self._sync_coord is not None else "",
                accent=get_camera_accent_color_bgr,
            )
            self._feed.start()

        @staticmethod
        def _set_up_sync_again(coord: Any) -> None:
            """A Kinect that has been connected again does not know its turn with the laser any more."""
            try:
                coord.stop()
                coord.start()
            except Exception as exc:
                print(f"[KinectSync] could not be set up again: {exc}", file=sys.stderr, flush=True)

        def _stop_feed(self) -> None:
            if self._feed is not None:
                self._feed.stop()
                self._feed = None

        def _disconnect_live(self) -> None:
            self._abort_active_calibration()
            if self._recorder is not None:
                self._stop_recording()
            if self._sync_coord is not None:
                try:
                    self._sync_coord.stop()
                except Exception:
                    pass
                self._sync_coord = None
            self._stop_feed()
            if self._rig is not None:
                try:
                    self._rig.__exit__(None, None, None)
                except Exception:
                    pass
                self._rig = None
                self._nodes = []
            self._last_kinect_seqs = (-1, -1)
            self._tdm_depth_hold.clear()
            self._last_multi_views = []
            self._last_cam_seq = -1
            if hasattr(self, "_btn_align_rig"):
                self._btn_align_rig.setEnabled(False)
            self._btn_connect.setText("Connect Live")
            self._btn_connect.setIcon(FIF.PLAY)
            if self._player is None:
                self._status_lbl.setText("DISCONNECTED")
                self._status_lbl.setToolTip("")
                self._status_lbl.setStyleSheet(
                    "color: #b0bcc9; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); "
                    "border-radius: 11px; padding: 3px 12px;"
                )
            self._update_timer_pacing()
            self._request_redraw()

        def _sync_zmin_for_range(self, mode_s: str) -> None:
            """Ensure Studio's depth display z_min does not clip close-range ultra_near (0.28 m) / near (0.36 m) pixels."""
            target_zmin = 0.28 if mode_s == "ultra_near" else (0.36 if mode_s == "near" else None)
            if target_zmin is not None and float(self._zmin_spin.value()) > target_zmin:
                self._zmin_spin.blockSignals(True)
                self._zmin_spin.setValue(target_zmin)
                self._zmin_spin.blockSignals(False)

        def _selected_ir_exposure_mode(self) -> str:
            lbl = self._ir_exp_combo.currentText() if hasattr(self, "_ir_exp_combo") else ""
            return next((code for name, code in STUDIO_IR_EXPOSURE_MODES if name == lbl), "max_signal")

        def _apply_live_ir_exposure(self, _txt: str = "") -> None:
            exp_code = self._selected_ir_exposure_mode()
            for n in self._nodes:
                if isinstance(n, KinectNode):
                    cap = n.camera._cap
                    if hasattr(cap, "set_ir_exposure_mode"):
                        cap.set_ir_exposure_mode(exp_code)  # type: ignore[arg-type]
            if hasattr(self, "_depth_engine") and self._depth_engine is not None:
                self._depth_engine.reset_temporal()
            self._valid_pct_gen = -1
            self._request_redraw()

        def _apply_live_range(self, mode_s: str) -> None:
            for n in self._nodes:
                if isinstance(n, KinectNode):
                    near_ok = bool(getattr(n.camera, "near_mode_supported", not n.stock_mode))
                    if not near_ok and mode_s != "normal":
                        self._range_combo.blockSignals(True)
                        self._range_combo.setCurrentText("normal")
                        self._range_combo.blockSignals(False)
                        InfoBar.info(
                            "Debug Unlock Required",
                            "Optical Near / Ultra Near Mode requires Kononect DEBUG_PARAMS unlock on your Kinect.",
                            duration=3500,
                            position=InfoBarPosition.TOP,
                            parent=self,
                        )
                        return
                    n.set_range_mode(mode_s)  # type: ignore[arg-type]
                    self._sync_zmin_for_range(mode_s)
                    self._request_redraw()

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
            self._btn_record.setText("Record")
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
            if len(self._last_multi_views) >= 2:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                saved: list[str] = []
                d_mode = self._selected_depth_engine_mode()
                from dataclasses import replace as _dc_replace
                export_views = []
                for vw in self._last_multi_views:
                    d_use = (
                        self._depth_engine.get_latest_depth(vw.cam_id, vw.depth_m)
                        if (d_mode == "chrono_gpu" and self._depth_engine is not None)
                        else vw.depth_m
                    )
                    export_views.append(_dc_replace(vw, depth_m=d_use))
                    if vw.rgb_bgr is not None:
                        p = self._save_dir / f"studio_{stamp}_{vw.cam_id}_rgb.png"
                        cv2.imwrite(str(p), vw.rgb_bgr)
                        saved.append(p.name)
                    if d_use is not None:
                        p16 = self._save_dir / f"studio_{stamp}_{vw.cam_id}_depth_mm16.png"
                        dmm = np.clip(np.rint(d_use * 1000.0), 0.0, 65535.0).astype(np.uint16)
                        cv2.imwrite(str(p16), dmm)
                        saved.append(p16.name)
                pply = self._save_dir / f"studio_{stamp}_combined_cloud.ply"
                nv = export_combined_point_cloud_ply(pply, export_views)
                saved.append(f"{pply.name} ({nv:,} pts)")
                InfoBar.success("Combined Multi-Kinect .PLY Saved!", f"Saved {', '.join(saved)} in {self._save_dir}", duration=6000, position=InfoBarPosition.TOP, parent=self)
                return
            if self._last_rgb is None and self._last_depth is None:
                InfoBar.info("No Frame Yet", "Connect live or open a .zip clip before saving a snapshot.", duration=3000, position=InfoBarPosition.TOP, parent=self)
                return
            stamp = time.strftime("%Y%m%d_%H%M%S")
            saved: list[str] = []
            d_mode = self._selected_depth_engine_mode()
            d_snap = (
                self._depth_engine.get_latest_depth("primary", self._last_depth)
                if (d_mode == "chrono_gpu" and self._depth_engine is not None)
                else self._last_depth
            )
            if self._last_rgb is not None:
                p = self._save_dir / f"studio_{stamp}_rgb.png"
                cv2.imwrite(str(p), self._last_rgb)
                saved.append(p.name)
            if d_snap is not None:
                p16 = self._save_dir / f"studio_{stamp}_depth_mm16.png"
                dmm = np.clip(np.rint(d_snap * 1000.0), 0.0, 65535.0).astype(np.uint16)
                cv2.imwrite(str(p16), dmm)
                saved.append(p16.name)
                pvis = self._save_dir / f"studio_{stamp}_depth_vis.png"
                cv2.imwrite(str(pvis), render_depth_colormap(d_snap, cmap=STUDIO_CMAPS.get(self._cmap_combo.currentText(), cv2.COLORMAP_TURBO)))
                saved.append(pvis.name)
                pply = self._save_dir / f"studio_{stamp}_cloud.ply"
                nv = export_point_cloud_ply(pply, d_snap, self._last_rgb, dcol=self._last_dcol)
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
            self._cached_clip_idx = -1
            self._cached_clip_t_rel = 0.0
            self._play_paused = False
            self._play_last_t = time.perf_counter()
            self._scrubbing_prog = True
            self._scrub.setRange(0, max(0, self._player.num_frames - 1))
            self._scrub.setValue(0)
            self._scrubbing_prog = False
            self._btn_play.setIcon(FIF.PAUSE)
            self._status_lbl.setText(f"CLIP: {path.name}")
            self._status_lbl.setToolTip(str(path))
            self._status_lbl.setStyleSheet(
                "color: #79c0ff; background: rgba(121,192,255,0.14); border: 1px solid rgba(121,192,255,0.45); "
                "border-radius: 11px; padding: 3px 12px;"
            )
            self.switchTo(self._page_studio)
            self._update_timer_pacing()
            self._request_redraw()

        def _close_player(self) -> None:
            self._abort_active_calibration()
            if self._player is not None:
                try:
                    self._player.close()
                except Exception:
                    pass
                self._player = None
                self._cached_clip_idx = -1
                self._scrubbing_prog = True
                self._scrub.setRange(0, 0)
                self._scrub.setValue(0)
                self._scrubbing_prog = False
                self._update_timer_pacing()

        def _toggle_play(self) -> None:
            if self._player is not None:
                self._play_paused = not self._play_paused
                self._btn_play.setIcon(FIF.PLAY if self._play_paused else FIF.PAUSE)
                self._play_last_t = time.perf_counter()
                self._update_timer_pacing()
                self._request_redraw()

        def _step_play(self, delta: int) -> None:
            if self._player is not None and self._player.num_frames > 0:
                self._play_paused = True
                self._btn_play.setIcon(FIF.PLAY)
                self._play_idx = (self._play_idx + int(delta)) % self._player.num_frames
                self._scrubbing_prog = True
                self._scrub.setValue(self._play_idx)
                self._scrubbing_prog = False
                self._update_timer_pacing()
                self._request_redraw()

        def _on_scrub(self, val: int) -> None:
            if not self._scrubbing_prog and self._player is not None and self._player.num_frames > 0:
                self._play_idx = max(0, min(self._player.num_frames - 1, int(val)))
                self._request_redraw()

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

        # ---------- Viewport Mouse Events & Adaptive Pacing ----------
        def _set_win_hi_res_timer(self, enabled: bool) -> None:
            if sys.platform != "win32" or bool(enabled) == self._hi_res_timer_on:
                return
            try:
                import ctypes

                winmm = ctypes.WinDLL("winmm")
                if enabled:
                    winmm.timeBeginPeriod(1)
                    self._hi_res_timer_on = True
                else:
                    winmm.timeEndPeriod(1)
                    self._hi_res_timer_on = False
            except Exception:
                pass

        def _update_timer_pacing(self) -> None:
            if not hasattr(self, "_timer"):
                return
            active_stream = (self._rig is not None) or (self._player is not None and not self._play_paused)
            # 16 ms PreciseTimer (+ Win32 1 ms clock) for locked 60 Hz display cadence; 100 ms CoarseTimer when idle
            target_ms = 16 if active_stream else 100
            self._set_win_hi_res_timer(active_stream)
            if (not self._timer.isActive()) or target_ms != self._timer_interval_ms:
                self._timer_interval_ms = target_ms
                self._timer.setTimerType(Qt.TimerType.PreciseTimer if active_stream else Qt.TimerType.CoarseTimer)
                self._timer.start(target_ms)

        def _request_redraw(self) -> None:
            if not hasattr(self, "_timer") or self._redraw_queued:
                return
            self._redraw_queued = True
            QTimer.singleShot(0, self._flush_redraw)

        def _flush_redraw(self) -> None:
            self._redraw_queued = False
            self._tick()

        def _on_hover(self, x: int, y: int) -> None:
            self._hover_xy = (x, y)
            self._refresh_telemetry_label(time.perf_counter(), force=True)

        def _avatar_layout_on(self) -> bool:
            return self._layout_combo.currentText() == STUDIO_LAYOUTS[8]

        def _on_orbit(self, dyaw: float, dpitch: float) -> None:
            if self._avatar_layout_on():
                y, p, z = self._avatar_orbit
                self._avatar_orbit = ((y + dyaw + 180.0) % 360.0 - 180.0, float(np.clip(p + dpitch, -78.0, 78.0)), z)
                self._request_redraw()
                return
            self._yaw_deg = (self._yaw_deg + dyaw) % 360.0
            if self._yaw_deg > 180.0:
                self._yaw_deg -= 360.0
            self._pitch_deg = float(np.clip(self._pitch_deg + dpitch, -78.0, 78.0))
            self._request_redraw()

        def _on_zoom(self, factor: float) -> None:
            if self._avatar_layout_on():
                y, p, z = self._avatar_orbit
                self._avatar_orbit = (y, p, float(np.clip(z * factor, 0.35, 4.0)))
                self._request_redraw()
                return
            self._zoom = float(np.clip(self._zoom * factor, 0.35, 3.5))
            self._request_redraw()

        def _on_reset_orbit(self) -> None:
            if self._avatar_layout_on():
                self._avatar_orbit = (0.0, 4.0, 1.0)
                self._request_redraw()
                return
            self._yaw_deg, self._pitch_deg, self._zoom = -22.0, 16.0, 1.0
            self._request_redraw()

        def _set_tl_text(self, txt: str) -> None:
            if txt != self._last_tl_txt:
                self._last_tl_txt = txt
                self._tl_lbl.setText(txt)

        def _refresh_telemetry_label(self, now: float, *, force: bool = False) -> None:
            # Throttle QLabel text relayout to 10 Hz during streaming (immediate on hover / force)
            if (not force) and (now - self._last_telem_push_ts) < 0.10:
                return
            self._last_telem_push_ts = now
            probe_line = "Cursor: hover RGB, Depth, or Align"
            val_txt = "---"
            d_mode_t = self._selected_depth_engine_mode()
            dm_active = (
                self._depth_engine.get_latest_depth(
                    self._last_multi_views[0].cam_id if len(self._last_multi_views) >= 2 else "primary",
                    self._last_depth,
                )
                if (d_mode_t == "chrono_gpu" and hasattr(self, "_depth_engine") and self._depth_engine is not None)
                else self._last_depth
            )
            if dm_active is not None and dm_active.size > 0:
                if self._valid_pct_gen != self._frame_gen:
                    d_arr = (
                        dm_active
                        if (dm_active.dtype == np.float32 and dm_active.flags.c_contiguous)
                        else np.ascontiguousarray(dm_active, dtype=np.float32)
                    )
                    self._last_valid_pct = 100.0 * float(cv2.countNonZero(cv2.inRange(d_arr, 0.25, 7.8))) / float(max(d_arr.size, 1))
                    self._valid_pct_gen = self._frame_gen
                if self._last_valid_pct is not None:
                    val_txt = f"{self._last_valid_pct:4.1f}%"
                hx, hy = self._hover_xy
                if hx >= 0 and hy >= 0 and self._pane_rects:
                    dm = dm_active
                    dh, dw = dm.shape[:2]
                    mir = bool(self._mirror_sw.isChecked())
                    for pname in ("depth", "rgb", "align"):
                        r = self._pane_rects.get(pname)
                        if r is not None and r[0] <= hx < r[0] + r[2] and r[1] <= hy < r[1] + r[3]:
                            du = int((hx - r[0]) * dw / max(r[2], 1))
                            dv = int((hy - r[1]) * dh / max(r[3], 1))
                            if 0 <= dv < dh and 0 <= du < dw:
                                zv = float(dm[dv, (dw - 1 - du) if mir else du])
                                if zv > 0.15:
                                    wx, wy, wz = pixel_depth_to_world_xyz(du, dv, zv, dw, dh)
                                    probe_line = f"({du:3d},{dv:3d}) Z={zv:.3f}m\nXYZ=({wx:+.2f}, {wy:+.2f}, {wz:.2f})m"
                                else:
                                    probe_line = f"({du:3d},{dv:3d}) Z=--- (shadow)"
                            break

            if self._last_render_ts > 0.0 and (now - self._last_render_ts) <= 0.65 and self._ui_fps_ewma > 0.1:
                ui_str = f"UI: {self._ui_fps_ewma:4.1f} Hz ({self._ui_render_ms_ewma:.1f}ms)"
            elif self._ui_render_ms_ewma > 0.0:
                ui_str = f"UI: Idle ({self._ui_render_ms_ewma:.1f}ms)"
            else:
                ui_str = "UI: Idle"

            cal_line = ""
            if self._calib_active and self._last_calib_overlay is not None:
                ov_c = self._last_calib_overlay
                cal_line = f"\n360° Calib: {ov_c.sectors_covered}/{ov_c.total_sectors} ({ov_c.progress_pct:.0f}%)"
            elif self._calib_summary is not None:
                h_c = float(self._calib_summary["height_m"])
                b_c = float(self._calib_summary["clothing_bulk_index"])
                q_c = float(self._calib_summary["calibration_quality"]) * 100.0
                live_tag = " [LIVE]" if (self._skel_runner is not None and self._skel_runner.calib_loaded) else ""
                cal_line = f"\n360° Calib: {h_c:.2f}m | bulk {b_c:.2f}x | Q={q_c:.0f}%{live_tag}"

            de_line = ""
            if d_mode_t == "chrono_gpu" and hasattr(self, "_depth_engine") and self._depth_engine is not None:
                de_line = f"\n{self._depth_engine.status_line}"
            else:
                de_line = "\nDepth Engine: PS1080 Silicon-Tuned (Raw ASIC)"
            gs_line = ""
            if hasattr(self, "_gsplat_engine") and self._gsplat_engine is not None and self._selected_cloud_render_mode() == "gaussian_splat":
                gs_line = f"\n{self._gsplat_engine.status_line}"

            txt = f"{self._last_model_line}\n{self._last_fps_line}\n{ui_str} | Valid: {val_txt}{de_line}{gs_line}{self._last_skel_line}{cal_line}\n{probe_line}"
            if txt != self._last_telem_txt:
                self._last_telem_txt = txt
                self._telem_lbl.setText(txt)

        def _present_ready_frame(self) -> None:
            ready = self._render_worker.take_ready()
            if ready is None:
                return
            bgr_r, rects_r, ren_ms, key_r, t_done = ready
            self._pane_rects = rects_r
            self._viewport.set_bgr_frame(bgr_r, rects_r)
            took = time.perf_counter() - self._pose_asked_at
            if 0.0 < took < 0.1:
                self._until_seen_s += 0.1 * (took + 0.008 - self._until_seen_s)      # half a picture of a 60 Hz screen on average
            self._ui_render_ms_ewma = ren_ms if self._ui_render_ms_ewma <= 0.0 else (0.8 * self._ui_render_ms_ewma + 0.2 * ren_ms)
            if self._last_render_ts > 0.0:
                dt_ren = t_done - self._last_render_ts
                if 0.002 <= dt_ren <= 0.75:
                    inst_ui = 1.0 / dt_ren
                    self._ui_fps_ewma = inst_ui if self._ui_fps_ewma <= 0.0 else (0.85 * self._ui_fps_ewma + 0.15 * inst_ui)
                elif dt_ren > 0.75:
                    self._ui_fps_ewma = 0.0
            self._last_render_ts = t_done
            self._last_render_key = key_r

        # ---------- Adaptive Display-Paced Render Tick (60 Hz live / 10 Hz idle, non-blocking triple-buffered) ----------
        def _tick(self, force_render: bool = False) -> None:
            now = time.perf_counter()
            cam_label = "Idle"
            err_banner = ""
            fps_line = "Sensor: RGB --- | Dep ---"
            model_line = "Model: --- | Transport: ---"

            # 1) Present any completed triple-buffered BGR888 frame from _StudioRenderWorker immediately (<0.15 ms!)
            self._present_ready_frame()

            if self._rig is not None and len(self._nodes) >= 2:
                # Multi-Kinect live poll with per-camera TDM clean-depth hold buffer (0 black-frame flicker!)
                need_rec = (self._recorder is not None) and (now >= self._rec_next_t)
                mv_rec = self._rig.grab_sync() if need_rec else None
                sync_mode_s = self._sync_coord.active_mode.upper() if self._sync_coord is not None else ""
                caps = [nd.camera._cap for nd in self._nodes if isinstance(nd, KinectNode)]
                restarts = sum(getattr(c, "restarts", 0) for c in caps)
                if restarts != self._kinect_restarts:
                    self._kinect_restarts = restarts
                    if restarts and self._sync_coord is not None and sync_mode_s.lower() in ("fw_tdm", "wireless_optical", "laser_gate", "tdm"):
                        threading.Thread(target=self._set_up_sync_again, args=(self._sync_coord,), name="SyncAgain", daemon=True).start()
                for nd in self._nodes:
                    if isinstance(nd, KinectNode) and getattr(nd.camera._cap, "healing", None) and not err_banner:
                        err_banner = f"{nd.cam_id}: connecting again ({nd.camera._cap.healing})"
                    err_n_i: KinectError | None = getattr(nd, "last_error", None)
                    if err_n_i is not None and not err_banner:
                        err_banner = err_n_i.short_banner()
                        if err_n_i.code != self._shown_error_code:
                            self._shown_error_code = err_n_i.code
                            InfoBar.error(title=err_n_i.title, content=err_n_i.summary, duration=9000, position=InfoBarPosition.TOP, parent=self)
                # The pictures come from a thread of their own, which has already handed them to the tracker
                views_now, feed_gen = self._feed.latest() if self._feed is not None else ([], self._feed_gen)
                any_adv = feed_gen != self._feed_gen
                if any_adv and self._skel_enabled and self._multi_skel_runner is not None and now - self._pose_seen_at < 0.1:
                    # While poses come, each is drawn once, with the pictures of that moment: pictures alone would only keep the GPU busy
                    any_adv = self._multi_skel_runner.generation != self._last_skel_gen
                if any_adv:
                    self._feed_gen = feed_gen
                fps_parts: list[str] = []
                for vw in views_now:
                    if vw.depth_m is not None:
                        step_s = f" sync {vw.in_step_ms:.1f}ms" if vw.in_step_ms is not None else ""
                        fps_parts.append(f"{vw.cam_id}:{vw.rgb_fps:.0f}/{vw.depth_fps:.0f}Hz({vw.rgb_lost}/{vw.depth_lost}){step_s}")
                    else:
                        fps_parts.append(f"{vw.cam_id}:{vw.rgb_fps:.0f}Hz")
                self._last_multi_views = views_now
                if views_now:
                    self._last_rgb = views_now[0].rgb_bgr
                    self._last_depth = views_now[0].depth_m
                    self._last_dcol = int(views_now[0].dcol)
                if any_adv:
                    self._frame_gen += 1
                cam_label = f"Multi-Kinect ({len(views_now)} cams)"
                cal_tag = "ALIGNED" if self._rig_calibrated else "AUTO-ALIGNING"
                model_line = f"Multi-Rig: {len(views_now)} Kinects | {sync_mode_s or 'SYNC'} | {cal_tag}"
                fps_line = " | ".join(fps_parts[:3])
                if need_rec and mv_rec is not None and self._recorder is not None:
                    self._recorder.write_frame(mv_rec)
                    self._rec_next_t = now + (1.0 / 30.0)
                    el = now - self._rec_t0
                    self._set_tl_text(f"REC {len(self._nodes)}× {el:5.1f}s | {self._recorder.frames_written} frames")
            elif self._rig is not None and self._nodes:
                self._last_multi_views = []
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
                need_rec = (self._recorder is not None) and (now >= self._rec_next_t)
                mv: MultiViewFrame | None = None
                if isinstance(n0, KinectNode):
                    pkt = n0.camera.get_latest()
                    cap = n0.camera._cap
                    if n0.stock_mode:
                        tr_s = "STOCK ISO (30+30)"
                    elif getattr(cap, "_no_numba_clamped", False):
                        tr_s = "MODDED RAW (32+38)"
                    else:
                        tr_s = f"MODDED BULK ({getattr(n0.camera.profile, 'name', 'bulk')})"
                    model_line = f"Model: {n0.kinect_model} ({n0.camera.rgb_sensor}) | {tr_s}"
                    fps_line = f"Sensor: RGB {pkt.rgb_fps:4.1f} Hz | Dep {pkt.depth_fps:4.1f} Hz | Lost {pkt.rgb_lost}/{pkt.depth_lost}"
                    seqs = (int(pkt.rgb_seq), int(pkt.depth_seq))
                    if need_rec:
                        mv = self._rig.grab_sync()
                        if mv is not None:
                            o0 = mv.observations.get(n0.cam_id)
                            if o0 is not None:
                                self._last_rgb = o0.rgb_bgr
                                self._last_depth = o0.depth_m
                                self._last_dcol = int(o0.dcol)
                                if seqs != self._last_kinect_seqs:
                                    self._last_kinect_seqs = seqs
                                    self._frame_gen += 1
                    elif seqs != self._last_kinect_seqs:
                        prev_rgb_seq, _ = self._last_kinect_seqs
                        self._last_kinect_seqs = seqs
                        self._last_depth = pkt.depth_m
                        self._last_dcol = int(pkt.dcol)
                        # Only unmirror RGB when rgb_seq actually advanced; 3-slot ping-pong ring is race-free & zero-alloc!
                        if pkt.rgb_bgr is not None and (seqs[0] != prev_rgb_seq or self._last_rgb is None):
                            if n0.unmirror_rgb:
                                ri = self._rgb_flip_idx
                                self._rgb_flip_idx = (ri + 1) % 3
                                slot = self._rgb_flip_ring[ri]
                                if slot is None or slot.shape != pkt.rgb_bgr.shape:
                                    slot = np.empty_like(pkt.rgb_bgr)
                                    self._rgb_flip_ring[ri] = slot
                                cv2.flip(pkt.rgb_bgr, 1, dst=slot)
                                self._last_rgb = slot
                            else:
                                self._last_rgb = pkt.rgb_bgr
                        elif pkt.rgb_bgr is None:
                            self._last_rgb = None
                        self._frame_gen += 1
                else:
                    mv = self._rig.grab_sync()
                    if mv is not None:
                        o0 = mv.observations.get(n0.cam_id)
                        if o0 is not None:
                            model_line = f"Camera: {n0.label} ({o0.modality.value})"
                            fps_line = f"Sensor: Stream {o0.fps:4.1f} Hz"
                            if int(o0.seq) != self._last_cam_seq:
                                self._last_cam_seq = int(o0.seq)
                                self._last_rgb = o0.rgb_bgr
                                self._last_depth = o0.depth_m
                                self._last_dcol = int(o0.dcol)
                                self._frame_gen += 1
                if need_rec and mv is not None and self._recorder is not None:
                    self._recorder.write_frame(mv)
                    self._rec_next_t = now + (1.0 / 30.0)
                    el = now - self._rec_t0
                    self._set_tl_text(f"REC {el:5.1f}s | {self._recorder.frames_written} frames")
            elif self._player is not None and self._player.num_frames > 0:
                if not self._play_paused:
                    dt_f = 1.0 / max(self._player.target_fps * self._play_speed, 1.0)
                    el_p = now - self._play_last_t
                    if el_p >= dt_f:
                        steps = min(4, int(el_p / dt_f))
                        self._play_idx = (self._play_idx + steps) % self._player.num_frames
                        self._scrubbing_prog = True
                        self._scrub.setValue(self._play_idx)
                        self._scrubbing_prog = False
                        self._play_last_t = (self._play_last_t + steps * dt_f) if el_p < (dt_f * 5.0) else now
                cid0 = self._player.cam_ids[0] if self._player.cam_ids else "kinect0"
                cam_label = f"{cid0} (clip)" if len(self._player.cam_ids) <= 1 else f"Multi-Clip ({len(self._player.cam_ids)} cams)"
                # Decode clip frame ONLY when frame index changed (zero redundant MJPEG/zlib seeks when paused!)
                if self._play_idx != self._cached_clip_idx:
                    meta, cams = self._player.read_frame(self._play_idx)
                    self._last_rgb, self._last_depth = cams.get(cid0, (None, None))
                    self._last_dcol = int(meta.get("cameras", {}).get(cid0, {}).get("dcol", 0))
                    if len(self._player.cam_ids) >= 2:
                        m_views: list[StudioCameraView] = []
                        cam_meta_all = self._player.manifest.get("cameras", {})
                        for ci, cid_i in enumerate(self._player.cam_ids):
                            r_i, d_i = cams.get(cid_i, (None, None))
                            cm_i = cam_meta_all.get(cid_i, {})
                            ext_i = CameraExtrinsics.from_dict(cm_i["extrinsics"]) if "extrinsics" in cm_i else CameraExtrinsics.identity_kononect_world()
                            intr_i = CameraIntrinsics.from_dict(cm_i["intrinsics"]) if "intrinsics" in cm_i else CameraIntrinsics.kinect_rgb_vga()
                            m_views.append(
                                StudioCameraView(
                                    cam_id=cid_i,
                                    rgb_bgr=r_i,
                                    depth_m=d_i,
                                    dcol=int(meta.get("cameras", {}).get(cid_i, {}).get("dcol", 0)),
                                    extrinsics=ext_i,
                                    intrinsics=intr_i,
                                    depth_intrinsics=CameraIntrinsics.kinect_depth_vga(),
                                    color_bgr=get_camera_accent_color_bgr(ci),
                                )
                            )
                        self._last_multi_views = m_views
                    else:
                        self._last_multi_views = []
                    self._cached_clip_t_rel = float(meta.get("t_rel", 0.0))
                    self._cached_clip_idx = self._play_idx
                    self._frame_gen += 1
                t_rel = self._cached_clip_t_rel
                eff_hz = self._player.target_fps * self._play_speed
                model_line = f"Clip: {self._player.zip_path.name} ({self._player.privacy_mode})"
                fps_line = f"Clip: f {self._play_idx + 1}/{self._player.num_frames} ({t_rel:5.2f}s) | {eff_hz:4.1f} Hz"
                self._set_tl_text(f"{'PAUSED' if self._play_paused else f'PLAY {self._play_speed:.2f}x'} | f {self._play_idx + 1}/{self._player.num_frames} ({t_rel:5.2f}s)")
            elif self._last_rgb is not None or self._last_depth is not None:
                cam_label = "Kinect 1473 (Preview)"
                model_line = "Model: 1473 (MT9M114) | PREVIEW"
                fps_line = "Sensor: RGB 60.0 Hz | Dep 56.0 Hz | Lost 0/0"

            # Feed isolated async skeleton tracker ONLY on genuinely new frames (0 overhead when OFF or idle!)
            skel_line = ""
            skel_badge = ""
            if self._skel_enabled:
                if self._multi_skel_runner is not None and len(self._last_multi_views) >= 2:
                    if self._feed is None and self._frame_gen != self._last_skel_submitted_gen:      # live, the picture feed does this
                        self._multi_skel_runner.submit_views(self._last_multi_views)
                        self._last_skel_submitted_gen = self._frame_gen
                    ov, sgen, st_txt, sk_err = self._multi_skel_runner.get_latest_with_gen()
                    # Apply any freshly solved camera extrinsics LIVE so the Combined 3D Cloud snaps together!
                    upd_exts = self._multi_skel_runner.pop_updated_extrinsics()
                    if upd_exts:
                        for nd in self._nodes:
                            if nd.cam_id in upd_exts:
                                nd.extrinsics, nd.placed = upd_exts[nd.cam_id], True
                        for vw_u in self._last_multi_views:
                            if vw_u.cam_id in upd_exts:
                                vw_u.extrinsics = upd_exts[vw_u.cam_id]
                        self._rig_calibrated = True
                        self._frame_gen += 1
                        InfoBar.success(
                            "Multi-Kinect 3D Clouds Aligned!",
                            f"Solved exact metric extrinsics for {', '.join(upd_exts.keys())} and saved to {self._rig_calib_path.name}!",
                            duration=6000,
                            position=InfoBarPosition.TOP,
                            parent=self,
                        )
                    if ov is not None:
                        if sgen != self._last_skel_gen:
                            self._pose_seen_at = now
                        self._last_skeleton = ov
                        self._last_skel_gen = sgen
                    if sk_err and sk_err != self._skel_err_shown:
                        self._skel_err_shown = sk_err
                        InfoBar.error("Multi-Kinect Skeleton Tracker", sk_err[:240], duration=12000, position=InfoBarPosition.TOP, parent=self)
                    c_pts, rec_map = self._multi_skel_runner.get_cloud_and_recal_status()
                    rec_hint = ""
                    for cid_r, r_st in rec_map.items():
                        if r_st.get("state") in ("COLLECTING", "SOLVING"):
                            rec_hint = f" | Align {cid_r}: {r_st.get('collected', 0)}/{r_st.get('target', 90)}"
                            break
                    if self._last_skeleton is not None and self._last_skeleton.active:
                        if not self._skel_ready_announced:
                            self._skel_ready_announced = True
                            InfoBar.success(
                                "Multi-Kinect Fused Skeleton Active!",
                                f"Tracking on {self._last_skeleton.backend} ({self._last_skeleton.infer_ms:.1f} ms) with combined 3D point-cloud fusion.",
                                duration=4000,
                                position=InfoBarPosition.TOP,
                                parent=self,
                            )
                        sk_rate = (
                            f"{self._last_skeleton.fps:4.1f} Hz ({self._last_skeleton.infer_ms:.1f}ms)"
                            if self._last_skeleton.fps > 0.1
                            else f"{self._last_skeleton.infer_ms:.1f}ms"
                        )
                        skel_line = f"\nSkel(MK): {self._last_skeleton.visible_count}/{len(self._last_skeleton.states)} | {sk_rate} | {c_pts}pts{rec_hint}"
                    else:
                        skel_badge = f"Error: {sk_err[:40]}" if sk_err else (st_txt + rec_hint)
                        skel_line = f"\nSkel(MK): {skel_badge}"
                elif self._skel_runner is not None:
                    if self._last_rgb is not None and self._frame_gen != self._last_skel_submitted_gen:
                        self._skel_runner.submit(self._last_rgb, self._last_depth, self._last_dcol, unmirror_input=True)
                        self._last_skel_submitted_gen = self._frame_gen
                    ov, sgen, st_txt, sk_err = self._skel_runner.get_latest_with_gen()
                    if ov is not None:
                        self._last_skeleton = ov
                        self._last_skel_gen = sgen
                    if sk_err and sk_err != self._skel_err_shown:
                        self._skel_err_shown = sk_err
                        if "GPU Init Failed" in sk_err or "CPU ONLY" in sk_err:
                            InfoBar.error("GPU Init Failed — CPU ONLY", sk_err[:260], duration=15000, position=InfoBarPosition.TOP, parent=self)
                        else:
                            InfoBar.warning("Skeleton Tracker", sk_err[:160], duration=7000, position=InfoBarPosition.TOP, parent=self)
                    sk_cpu_warn = getattr(self._skel_runner, "cpu_warning", "")
                    if sk_cpu_warn and sk_cpu_warn != getattr(self, "_skel_cpu_warn_shown", ""):
                        self._skel_cpu_warn_shown = sk_cpu_warn
                        InfoBar.error(
                            "CPU Fallback Warning — GPU Init Failed",
                            sk_cpu_warn[:260],
                            duration=15000,
                            position=InfoBarPosition.TOP,
                            parent=self,
                        )
                    if self._last_skeleton is not None and self._last_skeleton.active:
                        if not self._skel_ready_announced:
                            self._skel_ready_announced = True
                            if sk_cpu_warn or str(self._last_skeleton.backend).upper().startswith("CPU") or "CPU FALLBACK" in str(self._last_skeleton.backend).upper():
                                InfoBar.warning(
                                    "Tracker Active — CPU Fallback Warning",
                                    f"Tracking on {self._last_skeleton.backend} ({self._last_skeleton.infer_ms:.1f} ms). Check studio_worker.log for GPU details.",
                                    duration=10000,
                                    position=InfoBarPosition.TOP,
                                    parent=self,
                                )
                            else:
                                InfoBar.success(
                                    "Precompilation Complete — Launching Tracker!",
                                    f"All binaries ready — live tracking active on {self._last_skeleton.backend} ({self._last_skeleton.infer_ms:.1f} ms) across all panes.",
                                    duration=3500,
                                    position=InfoBarPosition.TOP,
                                    parent=self,
                                )
                        sk_rate = (
                            f"{self._last_skeleton.fps:4.1f} Hz ({self._last_skeleton.infer_ms:.1f}ms)"
                            if self._last_skeleton.fps > 0.1
                            else f"{self._last_skeleton.infer_ms:.1f}ms"
                        )
                        skel_line = f"\nSkel: {self._last_skeleton.visible_count}/20 vis | {sk_rate} | {self._last_skeleton.backend}"
                    else:
                        if sk_err and ("GPU Init Failed" in sk_err or "CPU ONLY" in sk_err):
                            skel_badge = f"CPU ONLY — GPU Init Failed"
                        else:
                            skel_badge = f"Error: {sk_err[:40]}" if sk_err else st_txt
                        skel_line = f"\nSkel: {skel_badge}"
                elif self._last_skeleton is not None and self._last_skeleton.active:
                    sk_rate = (
                        f"{self._last_skeleton.fps:4.1f} Hz ({self._last_skeleton.infer_ms:.1f}ms)"
                        if self._last_skeleton.fps > 0.1
                        else f"{self._last_skeleton.infer_ms:.1f}ms"
                    )
                    skel_line = f"\nSkel: {self._last_skeleton.visible_count}/20 vis | {sk_rate} | {self._last_skeleton.backend}"

            self._last_model_line = model_line
            self._last_fps_line = fps_line
            self._last_skel_line = skel_line

            # Feed non-blocking background 360° turnaround calibrator when active (up to ~30 Hz, <0.15ms GUI cost!)
            if self._calib_active and self._calib_worker is not None:
                if (
                    self._last_depth is not None
                    and self._last_depth.size > 0
                    and self._frame_gen != self._last_calib_submitted_gen
                    and (now - self._last_calib_submit_ts) >= 0.030
                ):
                    j3_hint = (
                        self._last_skeleton.joints_3d
                        if (self._skel_enabled and self._last_skeleton is not None and self._last_skeleton.active)
                        else None
                    )
                    if self._calib_worker.submit(self._last_depth, j3_hint, self._last_dcol):
                        self._last_calib_submitted_gen = self._frame_gen
                        self._last_calib_submit_ts = now
                self._poll_calibration_worker()

            # Poll background skeleton-free multi-Kinect cloud auto-alignment & floor-plane leveling!
            self._poll_cloud_align_results()
            depth_multi = [vw for vw in self._last_multi_views if vw.depth_m is not None and vw.depth_m.size > 0]
            if self._auto_align_pending and len(depth_multi) >= 2 and (now - self._auto_align_t0) >= 0.75:
                if self._start_cloud_align_async(auto_triggered=True):
                    self._auto_align_pending = False

            # Continuous zero-skeleton live motion auto-aligner across depth Kinects when static room overlap was disjoint!
            if (
                not self._rig_calibrated
                and not self._cloud_align_busy
                and not self._auto_align_pending
                and len(depth_multi) >= 2
                and (now - self._fg_motion_last_ts) >= 0.090
            ):
                ref_vw = depth_multi[0]
                if ref_vw.depth_m is not None and ref_vw.depth_m.size > 0:
                    self._fg_motion_last_ts = now
                    any_motion_solved = False
                    m_summaries: list[str] = []
                    for vw_s in depth_multi[1:]:
                        if vw_s.depth_m is None or vw_s.depth_m.size == 0:
                            continue
                        al_m = self._fg_motion_aligners.get(vw_s.cam_id)
                        if al_m is None:
                            al_m = ForegroundMotionAutoAligner(min_samples=6, min_span_m=0.55)
                            self._fg_motion_aligners[vw_s.cam_id] = al_m
                        if al_m.solved_result is not None:
                            continue
                        res_m = al_m.update(
                            ref_vw.depth_m,
                            vw_s.depth_m,
                            floor_ref=self._floor_est_ref,
                            ref_depth_intr=ref_vw.depth_intrinsics,
                            sec_depth_intr=vw_s.depth_intrinsics,
                            ref_dcol=int(ref_vw.dcol),
                            sec_dcol=int(vw_s.dcol),
                            ref_flip_x=bool(ref_vw.flip_depth_x),
                            sec_flip_x=bool(vw_s.flip_depth_x),
                            depth_is_kinect_ir=bool(ref_vw.depth_is_kinect_ir),
                        )
                        if res_m is not None and res_m.converged:
                            for nd in self._nodes:
                                if nd.cam_id == vw_s.cam_id:
                                    nd.extrinsics, nd.placed = res_m.extrinsics, True
                            vw_s.extrinsics = res_m.extrinsics
                            any_motion_solved = True
                            m_summaries.append(
                                f"{vw_s.cam_id}: yaw={res_m.yaw_deg:+.0f}°, d={res_m.baseline_m:.2f}m, {res_m.rmse_m * 100.0:.1f}cm RMSE"
                            )
                    if any_motion_solved:
                        self._frame_gen += 1
                        all_solved = all(
                            (vw_s.cam_id in self._fg_motion_aligners and self._fg_motion_aligners[vw_s.cam_id].solved_result is not None)
                            for vw_s in depth_multi[1:]
                        )
                        if all_solved:
                            self._rig_calibrated = True
                            self._fg_motion_aligners.clear()
                            try:
                                cal = RigCalibration.of(self._nodes, 0.0, "auto_live_motion_3d_kabsch")
                                cal.save(self._rig_calib_path)
                                self._rig_calibration = cal
                            except Exception:
                                pass
                            InfoBar.success(
                                "Multi-Kinect Total Alignment Locked (Auto-Motion!)",
                                " | ".join(m_summaries) + f" — saved to {self._rig_calib_path.name}.",
                                duration=7000,
                                position=InfoBarPosition.TOP,
                                parent=self,
                            )

            level_floor_on = bool(self._level_floor_sw.isChecked()) if hasattr(self, "_level_floor_sw") else True
            if level_floor_on and self._last_depth is not None and self._last_depth.size > 0:
                if self._floor_level_xf is None or (now - self._floor_est_ts) >= 2.0:
                    self._floor_est_ts = now
                    fl_new = estimate_floor_plane_from_depth(
                        self._last_depth,
                        dcol=int(self._last_dcol),
                        flip_depth_x=False,
                        depth_is_kinect_ir=True,
                        z_min=0.45,
                        z_max=5.80,
                    )
                    if fl_new is not None:
                        if self._floor_est_ref is not None:
                            # Smooth EMA normal/height when floor estimate is stable (eliminates 3D view micro-jitter!)
                            n_blend = 0.75 * self._floor_est_ref.normal + 0.25 * fl_new.normal
                            n_blend /= max(float(np.linalg.norm(n_blend)), 1e-9)
                            h_blend = 0.75 * self._floor_est_ref.height_m + 0.25 * fl_new.height_m
                            self._floor_est_ref = FloorPlaneEstimate(
                                normal=n_blend,
                                height_m=h_blend,
                                inlier_count=fl_new.inlier_count,
                                inlier_ratio=fl_new.inlier_ratio,
                                pitch_deg=fl_new.pitch_deg,
                                roll_deg=fl_new.roll_deg,
                            )
                        else:
                            self._floor_est_ref = fl_new
                        self._floor_level_xf = build_floor_level_transform(
                            self._floor_est_ref.normal,
                            self._floor_est_ref.height_m,
                            target_floor_y=-0.85,
                        )
                        self._floor_gen += 1

            self._update_avatar(now)

            # Skip heavy viewport compositing when hidden on Clips/Install tab or when nothing changed!
            vp_visible = force_render or self._viewport.isVisible()
            if vp_visible:
                vw = max(640, int(self._viewport.width()))
                vh = max(460, int(self._viewport.height()))
                z_min = float(self._zmin_spin.value())
                z_max = max(z_min + 0.2, float(self._zmax_spin.value()))
                layout_s = self._layout_combo.currentText()
                cmap = STUDIO_CMAPS.get(self._cmap_combo.currentText(), cv2.COLORMAP_TURBO)
                mir_on = bool(self._mirror_sw.isChecked())
                hist_on = bool(self._hist_sw.isChecked())
                # Quantize loading badge text to 0.5s ticks so we don't needlessly re-render static frames every 16ms
                badge_key = skel_badge if (not skel_badge.startswith("Loading GPU tracker")) else f"load:{int(now * 2)}"
                blur_preview_on = (self._rig is not None) and (self._selected_privacy() == "blur-face") and (self._last_rgb is not None)
                disp_rgb = self._last_rgb
                if blur_preview_on and self._last_rgb is not None:
                    if self._cached_blur_gen != self._frame_gen or self._cached_blur_rgb is None:
                        if self._preview_face_blur is None:
                            try:
                                self._preview_face_blur = _FaceBlurrer(detect_interval_s=0.065)
                            except Exception:
                                self._preview_face_blur = None
                        if self._preview_face_blur is not None and self._preview_face_blur.is_active:
                            self._cached_blur_rgb = self._preview_face_blur.blur(
                                "studio_preview", self._last_rgb, in_place=False, timestamp=now
                            )
                            self._cached_blur_gen = self._frame_gen
                    if self._cached_blur_rgb is not None:
                        disp_rgb = self._cached_blur_rgb
                    cam_label = f"{cam_label} [FACE BLUR]"
                cloud_cmode = self._selected_cloud_color_mode()
                cloud_rmode = self._selected_cloud_render_mode()
                mv_splat_on = bool(self._mv_splat_sw.isChecked()) if hasattr(self, "_mv_splat_sw") else True
                persist_bg_on = bool(self._persist_bg_sw.isChecked()) if hasattr(self, "_persist_bg_sw") else True
                if cloud_rmode == "gaussian_splat" and hasattr(self, "_gsplat_engine") and self._gsplat_engine is not None:
                    self._gsplat_engine.ensure_started()
                gs_ready_flag = bool(self._gsplat_engine.is_ready) if (cloud_rmode == "gaussian_splat" and hasattr(self, "_gsplat_engine") and self._gsplat_engine is not None) else False
                depth_emode = self._selected_depth_engine_mode()
                de_ready_flag = bool(self._depth_engine.is_ready) if (depth_emode == "chrono_gpu" and self._depth_engine is not None) else False
                avatar_on = self._avatar is not None and self._avatar_sw.isChecked()
                avatar_scene_on = avatar_on and layout_s == STUDIO_LAYOUTS[8]
                avatar_bg = self._avatar_background() if avatar_scene_on else None
                if avatar_scene_on and avatar_bg is None:
                    from .avatar_video import AvatarBackground

                    avatar_bg = AvatarBackground("transparent")
                avatar_key = (
                    (id(self._avatar), self._avatar_pose_key, avatar_bg, self._avatar_out_size() if avatar_scene_on else None,
                     int(now * 30.0) if (avatar_bg is not None and avatar_bg.kind == "video") else 0)
                    if avatar_on else None
                )
                render_key = (
                    self._frame_gen,
                    self._last_skel_gen if self._skel_enabled else -1,
                    self._skel_enabled,
                    self._calib_active,
                    self._last_calib_gen if self._calib_active else -1,
                    badge_key,
                    blur_preview_on,
                    layout_s,
                    cmap,
                    cloud_cmode,
                    cloud_rmode,
                    mv_splat_on,
                    persist_bg_on,
                    gs_ready_flag,
                    depth_emode,
                    de_ready_flag,
                    self._rig_calibrated,
                    len(self._last_multi_views),
                    level_floor_on,
                    self._floor_gen if level_floor_on else -1,
                    round(z_min, 3),
                    round(z_max, 3),
                    mir_on,
                    hist_on,
                    round(self._yaw_deg, 2),
                    round(self._pitch_deg, 2),
                    round(self._zoom, 3),
                    self._last_dcol,
                    cam_label,
                    err_banner,
                    vw,
                    vh,
                    avatar_key,
                )
                render_kw: dict[str, Any] = {
                    "rgb_bgr": disp_rgb,
                    "depth_m": self._last_depth,
                    "layout": layout_s,
                    "cmap": cmap,
                    "z_min": z_min,
                    "z_max": z_max,
                    "mirror": mir_on,
                    "show_hist": hist_on,
                    "yaw_deg": self._yaw_deg,
                    "pitch_deg": self._pitch_deg,
                    "zoom": self._zoom,
                    "dcol": self._last_dcol,
                    "cam_label": cam_label,
                    "error_banner": err_banner,
                    "skeleton": self._last_skeleton if self._skel_enabled else None,
                    "skel_status": skel_badge,
                    "calibration": self._last_calib_overlay if self._calib_active else None,
                    "canvas_w": vw,
                    "canvas_h": vh,
                    "multi_views": list(self._last_multi_views) if len(self._last_multi_views) >= 2 else None,
                    "cloud_color_mode": cloud_cmode,
                    "cloud_render_mode": cloud_rmode,
                    "enable_mv_rgb_splats": mv_splat_on,
                    "persist_bg_splats": persist_bg_on,
                    "rig_calibrated": self._rig_calibrated,
                    "floor_level": self._floor_level_xf if level_floor_on else None,
                }
                if avatar_on:
                    render_kw.update(
                        avatar=self._avatar, avatar_pose=self._avatar_pose, avatar_background=avatar_bg,
                        newest=self._pose_for_screen if self._skel_enabled else None,
                        avatar_out_size=self._avatar_out_size(), avatar_time_s=now,
                    )
                if force_render:
                    t_ren0 = time.perf_counter()
                    if cloud_rmode == "gaussian_splat" and hasattr(self, "_gsplat_engine") and self._gsplat_engine is not None:
                        render_kw["gaussian_splat_adapter"] = self._gsplat_engine
                        render_kw["frame_gen"] = self._frame_gen
                    if depth_emode == "chrono_gpu" and self._depth_engine is not None:
                        mvs_f = render_kw.get("multi_views")
                        if mvs_f is not None and len(mvs_f) >= 2:
                            from dataclasses import replace as _dc_replace
                            new_mvs_f = [
                                _dc_replace(
                                    vw_i,
                                    depth_m=self._depth_engine.complete_cached(
                                        self._frame_gen, vw_i.cam_id, vw_i.depth_m, vw_i.rgb_bgr, mode=depth_emode, temporal=False
                                    ),
                                )
                                if (vw_i.depth_m is not None and vw_i.depth_m.size > 0)
                                else vw_i
                                for vw_i in mvs_f
                            ]
                            render_kw["multi_views"] = new_mvs_f
                            if new_mvs_f and new_mvs_f[0].depth_m is not None:
                                render_kw["depth_m"] = new_mvs_f[0].depth_m
                        elif render_kw.get("depth_m") is not None:
                            render_kw["depth_m"] = self._depth_engine.complete_cached(
                                self._frame_gen, "primary", render_kw.get("depth_m"), render_kw.get("rgb_bgr"), mode=depth_emode, temporal=True
                            )
                    if self._canvas_buf is None or self._canvas_buf.shape != (vh, vw, 3):
                        self._canvas_buf = np.empty((vh, vw, 3), dtype=np.uint8)
                    img, rects = compose_studio_canvas(out_buf=self._canvas_buf, **render_kw)
                    self._pane_rects = rects
                    self._viewport.set_frame(img, rects)
                    t_ren1 = time.perf_counter()
                    ren_ms = (t_ren1 - t_ren0) * 1000.0
                    self._ui_render_ms_ewma = ren_ms if self._ui_render_ms_ewma <= 0.0 else (0.8 * self._ui_render_ms_ewma + 0.2 * ren_ms)
                    self._last_render_ts = t_ren1
                    self._last_render_key = render_key
                    self._last_submitted_render_key = render_key
                elif render_key != self._last_submitted_render_key:
                    self._last_submitted_render_key = render_key
                    render_kw["_depth_engine_mode"] = depth_emode
                    render_kw["_frame_gen"] = self._frame_gen
                    self._render_worker.submit(render_key, render_kw)

            self._refresh_telemetry_label(now, force=force_render)

        def closeEvent(self, evt: Any) -> None:
            self._timer.stop()
            self._stop_avatar_recording()
            for rec in self._avatar_finishing:
                # Let short tails finish; a long backlog is cut so the file still closes properly
                if rec.wait(20.0) is None:
                    rec.abort()
                    rec.wait(10.0)
            self._set_win_hi_res_timer(False)
            self._render_worker.stop()
            if hasattr(self, "_depth_engine") and self._depth_engine is not None:
                self._depth_engine.close()
            if hasattr(self, "_gsplat_engine") and self._gsplat_engine is not None:
                self._gsplat_engine.close()
            if self._calib_worker is not None:
                self._calib_worker.stop()
                self._calib_worker = None
            self._stop_all_skeleton_runners()
            self._disconnect_live()
            self._close_player()
            super().closeEvent(evt)

    if QApplication.instance() is None:
        try:
            QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        except Exception:
            pass
    app = QApplication.instance() or QApplication(sys.argv)
    setTheme(Theme.DARK)
    setThemeColor("#58D5A8")
    win = KononectStudioWindow()
    win.show()

    if _grab_screenshot is not None or _grab_all_tabs_dir is not None:
        # Process layout + paint frames cleanly, save screenshot(s), and exit for automated visual QA
        app.processEvents()
        win._tick(force_render=True)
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
                    win._tick(force_render=True)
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
    ap.add_argument("--skeleton-worker", action="store_true", help="Internal lightweight BodyTracker worker bridge for Studio")
    ap.add_argument("--skeleton-shm", type=str, default="", help="Internal SharedMemory buffer name for zero-copy skeleton worker IPC")
    ap.add_argument("--body-calibration", type=str, default="", help="Internal optional BodyCalibrationProfile JSON path for skeleton worker")
    ap.add_argument("--multikinect-skeleton-worker", action="store_true", help="Internal Multi-Kinect fused-cloud skeleton worker for Studio")
    ap.add_argument("--multikinect-shm", type=str, default="", help="Internal Multi-Kinect SharedMemory buffer name")
    ap.add_argument("--multikinect-cams", type=int, default=2, help="Number of cameras in Multi-Kinect SharedMemory worker")
    ap.add_argument("--multikinect-cams-json", type=str, default="", help="Optional JSON list of per-camera descriptors (cam_id, modality, intrinsics) for mixed Kinect+Webcam rigs")
    ap.add_argument("--rig-calibration", type=str, default="", help="Optional multikonnect_rig.json path for Multi-Kinect worker")
    ap.add_argument("--open", type=Path, default=None, help="Open a recorded kononect_clip_*.zip clip immediately on launch")
    ap.add_argument("--avatar", type=Path, default=None, help="3D avatar (.glb/.gltf/.blend/Sketchfab .zip) driven by the tracked skeleton")
    ap.add_argument("--connect", action="store_true", help="Auto-connect to the first detected camera on launch")
    ap.add_argument("--all-cameras", action="store_true", help="With --connect: all Kinects together with all PS3 Eyes and webcams")
    args = ap.parse_args()

    if args.multikinect_skeleton_worker:
        return _run_multikinect_skeleton_worker_stdio(
            shm_name=args.multikinect_shm,
            num_cams=args.multikinect_cams,
            rig_calibration=args.rig_calibration,
            cams_json=args.multikinect_cams_json,
        )

    if args.skeleton_worker:
        return _run_skeleton_worker_stdio(shm_name=args.skeleton_shm, body_calibration=args.body_calibration)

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

    if not getattr(sys, "frozen", False):
        from .headless import register_sdk

        register_sdk()                     # so that the Amethyst plugin can start the tracker later

    if not is_fluent_ui_available():
        try:
            from .autoinstall import ensure_dependencies as _ensure_studio_deps

            _ensure_studio_deps(("core", "studio"))
        except Exception:
            pass
    if not is_fluent_ui_available():
        print(
            "[!] Kononect Studio requires Fluent UI (`PySide6` + `PySide6-Fluent-Widgets`).\n"
            "    Auto-install with:  python install_deps.py\n"
            "    Or manually with:   pip install PySide6 PySide6-Fluent-Widgets\n"
            "    Or download the zero-install standalone `KononectStudio-Windows-x64.exe` from GitHub Releases!",
            file=sys.stderr,
        )
        return 1

    return launch_fluent_studio(initial_zip=args.open, auto_connect=args.connect, avatar_path=args.avatar, all_cameras=args.all_cameras)


if __name__ == "__main__":
    raise SystemExit(main())
