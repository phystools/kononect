"""Multikonnect v3.0 Command-Line Interfaces (`kononect-multikonnect` and `kononect-calibrate`)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from occlusion_tracker_3d import SKELETON_EDGES, Skeleton3DFrame
from ..kinect_errors import KinectError
from ..sinks import AmethystBridge, OSCSkeletonSink, UDPSkeletonSink
from .calibration import (
    calibrate_rig_from_world_anchors,
    detect_bright_led_blob,
    detect_chessboard_corners,
)
from .kinect_sync import KinectSyncMode, MultiKinectSyncCoordinator
from .rig import MultikonnectRig, MultikonnectTracker
from .solver import _sample_kinect_rgbd_3d_cam
from .sources import (
    CameraNode,
    KinectNode,
    PS3EyeNode,
    UVCCameraNode,
    discover_all_cameras,
    recommend_ps3_eye_mode,
    validate_multikonnect_rig_nodes,
)
from .types import CameraExtrinsics, CameraIntrinsics, CameraModality, RigCalibration

COCO17_EDGES = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 5), (0, 6),
)
# Reliable body landmarks for zero-prop walk-around calibration (head, shoulders, elbows, wrists, hips, knees)
CALIB_JOINT_IDXS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)


def _parse_camera_spec(spec: str, idx: int) -> CameraNode:
    """Parse CLI camera spec strings such as:
      - `kinect:0` or `kinect:0:rgbd:ultra` or `kinect:1:depth:roi120`
      - `ps3eye:0` or `ps3eye:0:640x480@50` or `ps3eye:1:320x240@125:libusb`
      - `uvc:0` or `uvc:0:640x480@60`
    """
    spec_s = spec.strip()
    low_s = spec_s.lower()
    if low_s.startswith(("rtsp://", "http://", "https://", "url:")):
        url = spec_s[4:] if low_s.startswith("url:") else spec_s
        return UVCCameraNode(cam_id=f"netcam{idx}", device_index=url, width=640, height=480, fps=30)

    parts = [p.strip() for p in spec_s.split(":")]
    kind = parts[0].lower()
    dev_idx = int(parts[1]) if len(parts) > 1 and parts[1] else idx

    if kind == "kinect":
        mod = CameraModality(parts[2].lower()) if len(parts) > 2 and parts[2] else CameraModality.RGBD
        prof = parts[3] if len(parts) > 3 and parts[3] else "ultra"
        return KinectNode(cam_id=f"kinect{dev_idx}", device_index=dev_idx, modality=mod, profile=prof)

    if kind in ("ps3eye", "pseye"):
        w, h, fps = 640, 480, 50
        if len(parts) > 2 and parts[2]:
            res_fps = parts[2].lower()
            if "@" in res_fps:
                res_s, fps_s = res_fps.split("@", 1)
                fps = int(fps_s)
            else:
                res_s = res_fps
            if "x" in res_s:
                ws, hs = res_s.split("x", 1)
                w, h = int(ws), int(hs)
        backend = parts[3].lower() if len(parts) > 3 and parts[3] else "auto"
        return PS3EyeNode(
            cam_id=f"ps3eye{dev_idx}",
            device_index=dev_idx,
            width=w,
            height=h,
            fps=fps,
            backend=backend,
            auto_exposure=True,
        )

    if kind in ("uvc", "webcam", "cam"):
        w, h, fps = 640, 480, 60
        hfov = 68.0
        flip_x = False
        if len(parts) > 2 and parts[2]:
            res_fps = parts[2].lower()
            if "@" in res_fps:
                res_s, fps_s = res_fps.split("@", 1)
                fps = int(fps_s)
            else:
                res_s = res_fps
            if "x" in res_s:
                ws, hs = res_s.split("x", 1)
                w, h = int(ws), int(hs)
        for extra in parts[3:]:
            ex = extra.lower()
            if ex in ("flip", "mirror"):
                flip_x = True
            elif ex.startswith("fov"):
                hfov = float(ex[3:])
        return UVCCameraNode(
            cam_id=f"webcam{dev_idx}" if kind != "uvc" else f"uvc{dev_idx}",
            device_index=dev_idx,
            width=w,
            height=h,
            fps=fps,
            hfov_deg=hfov,
            flip_x=flip_x,
        )

    if kind in ("rtsp", "http", "https", "url"):
        url = spec[4:] if kind == "url" and spec.lower().startswith("url:") else spec
        return UVCCameraNode(cam_id=f"netcam{idx}", device_index=url, width=640, height=480, fps=30)

    raise ValueError(
        f"Unknown camera spec '{spec}' (expected kinect:..., ps3eye:..., webcam:..., uvc:..., or rtsp:// / http://)"
    )


def _draw_coco17(img: np.ndarray, kpts: np.ndarray, intr: CameraIntrinsics, color: tuple[int, int, int]) -> None:
    h, w = img.shape[:2]
    sx = float(w) / float(intr.width)
    sy = float(h) / float(intr.height)
    for a, b in COCO17_EDGES:
        if kpts[a, 2] >= 0.35 and kpts[b, 2] >= 0.35:
            p1 = (int(kpts[a, 0] * sx), int(kpts[a, 1] * sy))
            p2 = (int(kpts[b, 0] * sx), int(kpts[b, 1] * sy))
            cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)
    for j in range(17):
        if kpts[j, 2] >= 0.35:
            p = (int(kpts[j, 0] * sx), int(kpts[j, 1] * sy))
            cv2.circle(img, p, 4, color, -1, cv2.LINE_AA)


def _draw_reproj_3d(
    img: np.ndarray,
    skel: Skeleton3DFrame,
    ext: CameraExtrinsics,
    intr: CameraIntrinsics,
    color: tuple[int, int, int] = (0, 255, 110),
) -> None:
    if not skel.active:
        return
    h, w = img.shape[:2]
    sx = float(w) / float(intr.width)
    sy = float(h) / float(intr.height)
    uv, z = ext.project_world(skel.joints_3d, intr)
    for a, b in SKELETON_EDGES:
        if z[a] > 0.25 and z[b] > 0.25 and skel.confidence[a] > 0.15 and skel.confidence[b] > 0.15:
            p1 = (int(uv[a, 0] * sx), int(uv[a, 1] * sy))
            p2 = (int(uv[b, 0] * sx), int(uv[b, 1] * sy))
            cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)
    for j in range(skel.joints_3d.shape[0]):
        if z[j] > 0.25 and skel.confidence[j] > 0.15:
            p = (int(uv[j, 0] * sx), int(uv[j, 1] * sy))
            c_j = color if skel.states[j] != "OCCLUDED" else (0, 140, 255)
            cv2.circle(img, p, 5, c_j, -1, cv2.LINE_AA)
    # Draw tracked 3D feet (ankle -> toe & heel in magenta) so foot tracking is clearly visible!
    if skel.extra_3d is not None and skel.extra_conf is not None:
        uv_e, z_e = ext.project_world(skel.extra_3d, intr)
        for ank_j, toe_i, heel_i in ((15, 0, 1), (16, 2, 3)):
            if z[ank_j] > 0.25 and z_e[toe_i] > 0.25 and skel.extra_conf[toe_i] > 0.15:
                pa = (int(uv[ank_j, 0] * sx), int(uv[ank_j, 1] * sy))
                pt = (int(uv_e[toe_i, 0] * sx), int(uv_e[toe_i, 1] * sy))
                ph = (int(uv_e[heel_i, 0] * sx), int(uv_e[heel_i, 1] * sy))
                cv2.line(img, ph, pt, (255, 80, 240), 3, cv2.LINE_AA)
                cv2.line(img, pa, pt, (255, 110, 255), 2, cv2.LINE_AA)
                cv2.circle(img, pt, 5, (255, 80, 240), -1, cv2.LINE_AA)


def _render_topdown_map(
    rig: MultikonnectRig,
    skel: Skeleton3DFrame,
    size: int = 360,
) -> np.ndarray:
    """Render a live top-down XZ room view showing all calibrated cameras and the fused 3D skeleton."""
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    # World range: X in [-2.5, +2.5], Z in [-0.5, +4.5]
    def w2px(x: float, z: float) -> tuple[int, int]:
        px = int(round((x + 2.5) / 5.0 * size))
        py = int(round((1.0 - (z + 0.5) / 5.0) * size))
        return max(4, min(size - 5, px)), max(4, min(size - 5, py))

    # 1m grid
    for gx in range(-2, 3):
        cv2.line(canvas, w2px(gx, -0.5), w2px(gx, 4.5), (44, 48, 56), 1)
    for gz in range(0, 5):
        cv2.line(canvas, w2px(-2.5, gz), w2px(2.5, gz), (44, 48, 56), 1)
        cv2.putText(canvas, f"{gz}m", (6, w2px(-2.5, gz)[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 115, 125), 1)

    # Cameras & viewing frustums
    cam_colors = [(255, 200, 60), (240, 110, 255), (80, 220, 255), (120, 255, 140)]
    for ci, (cid, node) in enumerate(rig.nodes.items()):
        cc = node.extrinsics.camera_center_world()
        _, fwd = node.extrinsics.unproject_ray_world(node.intrinsics.cx, node.intrinsics.cy, node.intrinsics)
        p0 = w2px(float(cc[0]), float(cc[2]))
        p1 = w2px(float(cc[0] + fwd[0] * 0.75), float(cc[2] + fwd[2] * 0.75))
        col = cam_colors[ci % len(cam_colors)]
        cv2.arrowedLine(canvas, p0, p1, col, 2, tipLength=0.25)
        cv2.circle(canvas, p0, 6, col, -1)
        cv2.putText(canvas, cid, (p0[0] + 8, p0[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    # Fused 3D skeleton top-down
    if skel.active:
        for a, b in SKELETON_EDGES:
            pa = w2px(float(skel.joints_3d[a, 0]), float(skel.joints_3d[a, 2]))
            pb = w2px(float(skel.joints_3d[b, 0]), float(skel.joints_3d[b, 2]))
            cv2.line(canvas, pa, pb, (0, 255, 120), 2, cv2.LINE_AA)
        for j in range(skel.joints_3d.shape[0]):
            pj = w2px(float(skel.joints_3d[j, 0]), float(skel.joints_3d[j, 2]))
            cv2.circle(canvas, pj, 3, (180, 255, 200), -1)
    cv2.putText(canvas, "Top-Down 3D Rig (XZ)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 225, 235), 1, cv2.LINE_AA)
    return canvas


def _compose_panel_grid(panels: list[np.ndarray]) -> np.ndarray:
    """Wrap an arbitrary number of `N` HUD camera panels cleanly into a 2D grid (scales to 6, 8, 12, 16+ cameras!)."""
    if not panels:
        return np.zeros((360, 480, 3), dtype=np.uint8)
    if len(panels) <= 3:
        return np.hstack(panels)
    import math as _m
    n = len(panels)
    n_cols = int(_m.ceil(_m.sqrt(n)))
    n_rows = int(_m.ceil(n / float(n_cols)))
    ph, pw = panels[0].shape[:2]
    # Scale tiles down gracefully when 5+ cameras are shown so the HUD fits on a standard 1080p monitor
    scale = 1.0 if n <= 4 else (0.75 if n <= 9 else 0.55)
    tw, th = max(200, int(round(pw * scale))), max(150, int(round(ph * scale)))
    grid = np.full((n_rows * th, n_cols * tw, 3), 18, dtype=np.uint8)
    for i, p in enumerate(panels):
        r, c = divmod(i, n_cols)
        tile = p if (p.shape[1] == tw and p.shape[0] == th) else cv2.resize(p, (tw, th), interpolation=cv2.INTER_LINEAR)
        grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    return grid


def _build_auto_camera_specs(found: dict[str, Any], *, include_webcams: bool = True) -> list[str]:
    """Build camera spec list from ALL ready Kinects + optional ALL PS3 Eyes & USB Webcams (requires >= 1 Kinect)."""
    specs: list[str] = []
    for idx, k in enumerate(found.get("kinects", [])):
        if str(k.get("status", "ready")) == "ready":
            specs.append(f"kinect:{idx}:rgbd:auto")
    if not specs:
        raise ValueError(
            "No ready Xbox 360 Kinect detected! Multikonnect requires at least 1 Kinect (RGB-D / Depth anchor) "
            "and cannot run on webcams alone."
        )
    if include_webcams:
        kinects = list(found.get("kinects", []))
        ps3s = list(found.get("ps3_eyes", []))
        p_bus_cnt: dict[int, int] = {}
        for p in ps3s:
            pb = p.get("bus")
            if pb is not None:
                p_bus_cnt[int(pb)] = p_bus_cnt.get(int(pb), 0) + 1
        for idx, p in enumerate(ps3s):
            pb = p.get("bus")
            pw, ph, pfps = recommend_ps3_eye_mode(
                p, kinects, total_ps3_eyes_on_bus=p_bus_cnt.get(int(pb), 1) if pb is not None else len(ps3s)
            )
            specs.append(f"ps3eye:{idx}:{pw}x{ph}@{pfps}")
        for w in found.get("webcams", []):
            specs.append(str(w["spec"]))
    return specs


def main_calibrate() -> int:
    """Interactive visual `kononect-calibrate` CLI for Multikonnect v3.0 rigs.

    Supports three modes:
      - `person` (DEFAULT, zero props!): Stand/move/wave in front of both cameras — uses high-confidence
        2D body landmarks + Kinect metric 3D depth anchors -> solvePnPRansac + global LM bundle adjustment!
      - `wand`: Wave a phone flashlight or bright LED across both views anchored to Kinect metric depth.
      - `checkerboard`: Hold a printed checkerboard visible to both cameras.
    """
    ap = argparse.ArgumentParser(description="Multikonnect v3.0 Interactive Multi-Camera Calibration")
    ap.add_argument("--list", action="store_true", help="List all connected Kinects (1414/1473), PS3 Eyes & USB Webcams")
    ap.add_argument(
        "--auto",
        action="store_true",
        help="Auto-detect and combine ALL connected Kinects + PS3 Eyes + USB Webcams (requires >= 1 Kinect)",
    )
    ap.add_argument(
        "--cam",
        action="append",
        default=[],
        help="Camera spec (repeatable), e.g. --cam kinect:0:rgbd:ultra --cam webcam:0:640x480@60 --cam ps3eye:0",
    )
    ap.add_argument(
        "--mode",
        choices=("person", "wand", "checkerboard"),
        default="person",
        help="Calibration mode: 'person' (zero-prop walk-around!), 'wand' (LED/flashlight), or 'checkerboard'",
    )
    ap.add_argument("--samples", type=int, default=220, help="Target 3D-2D point correspondences (default: 220)")
    ap.add_argument("--board-cols", type=int, default=9, help="Checkerboard inner columns (default: 9)")
    ap.add_argument("--board-rows", type=int, default=6, help="Checkerboard inner rows (default: 6)")
    ap.add_argument("--square-m", type=float, default=0.025, help="Checkerboard square size in meters (default: 0.025)")
    ap.add_argument("--no-gui", action="store_true", help="Run headless without OpenCV preview window")
    ap.add_argument("--gpu", default="auto", help="GPU backend for 'person' mode (default: auto)")
    ap.add_argument("--out", type=Path, default=Path("multikonnect_rig.json"), help="Output calibration JSON path")
    args = ap.parse_args()

    if args.list or (not args.cam and not args.auto):
        found = discover_all_cameras(probe_webcams=True)
        print(json.dumps(found, indent=2))
        if not args.cam and not args.auto:
            print(
                "\nExamples:\n"
                "  kononect-calibrate --auto --out multikonnect_rig.json\n"
                "  kononect-calibrate --cam kinect:0:rgbd:ultra --cam webcam:0:640x480@60 --out multikonnect_rig.json"
            )
        return 0

    cam_specs = list(args.cam)
    if args.auto:
        try:
            cam_specs = _build_auto_camera_specs(discover_all_cameras(probe_webcams=True), include_webcams=True)
        except ValueError as exc:
            print(f"[!] {exc}", file=sys.stderr)
            return 2

    nodes = [_parse_camera_spec(spec, i) for i, spec in enumerate(cam_specs)]
    try:
        validate_multikonnect_rig_nodes(nodes, require_depth_anchor=True)
    except ValueError as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 2
    rig = MultikonnectRig(nodes)
    ref_node = next((n for n in nodes if n.modality == CameraModality.RGBD), nodes[0])
    mode = args.mode
    tracker_for_person: MultikonnectTracker | None = None
    if mode == "person" or not args.no_gui:
        tracker_for_person = MultikonnectTracker(rig, quality="balanced", gpu=args.gpu)

    print(f"[*] Multikonnect Interactive Calibrator (mode={mode}) | Reference: {ref_node.cam_id}")
    if not args.no_gui:
        print("    [SPACE] Start/Pause capture | [M] Switch Person/Wand mode | [C] Solve now | [R] Reset | [Q] Quit")

    world_pts: list[np.ndarray] = []
    obs_idx: dict[str, list[int]] = {n.cam_id: [] for n in nodes}
    obs_uv: dict[str, list[np.ndarray]] = {n.cam_id: [] for n in nodes}
    capturing = bool(args.no_gui)  # In GUI mode, let user aim cameras first then press SPACE!
    calibrated: RigCalibration | None = None
    last_cap_t = 0.0

    def try_solve() -> RigCalibration | None:
        obs_2d_clean = {
            cid: (np.asarray(obs_idx[cid], dtype=np.int32), np.asarray(obs_uv[cid], dtype=np.float64))
            for cid in obs_idx
            if len(obs_idx[cid]) >= 12
        }
        if len(obs_2d_clean) < 2:
            print(f"[!] Need >= 12 matched points in at least 2 cameras (counts: { {k: len(v) for k, v in obs_idx.items()} })")
            return None
        cal = calibrate_rig_from_world_anchors(
            world_points=np.asarray(world_pts, dtype=np.float64),
            observations_2d=obs_2d_clean,
            intrinsics={n.cam_id: n.intrinsics for n in nodes},
            modalities={n.cam_id: n.modality for n in nodes},
            reference_cam_id=ref_node.cam_id,
            reference_extrinsics=CameraExtrinsics.identity_kononect_world(),
            labels={n.cam_id: n.label for n in nodes},
            scale_source=f"{mode}_kinect_metric_depth" if mode != "checkerboard" else "checkerboard_meters",
        )
        cal.save(args.out)
        rig.apply_calibration(cal)
        print(f"\n[+] CALIBRATED & SAVED -> {args.out.resolve()} (reproj RMSE = {cal.reproj_rmse_px:.2f} px)")
        for cid, entry in cal.cameras.items():
            cc = entry.extrinsics.camera_center_world()
            print(f"    - {cid:10s}: pos=({cc[0]:+.2f}m, {cc[1]:+.2f}m, {cc[2]:+.2f}m)")
        return cal

    try:
        with rig:
            time.sleep(0.5)
            while True:
                mv = rig.grab_sync()
                if mv is None or ref_node.cam_id not in mv.observations:
                    time.sleep(0.01)
                    continue
                ref_obs = mv.observations[ref_node.cam_id]
                if ref_obs.rgb_bgr is None:
                    time.sleep(0.01)
                    continue

                now = time.perf_counter()
                poses_now: dict[str, np.ndarray] = {}
                wand_hits: dict[str, tuple[float, float, float]] = {}

                if mode == "person" and tracker_for_person is not None:
                    for cid, o in mv.observations.items():
                        k = tracker_for_person._infer_2d_for_obs(o)
                        if k is not None:
                            poses_now[cid] = k
                    if capturing and calibrated is None and (now - last_cap_t >= 0.14):
                        ref_k = poses_now.get(ref_node.cam_id)
                        if ref_k is not None and ref_obs.depth_m is not None:
                            added_this = 0
                            for j in CALIB_JOINT_IDXS:
                                if float(ref_k[j, 2]) < 0.62:
                                    continue
                                u_r, v_r = float(ref_k[j, 0]), float(ref_k[j, 1])
                                z_m = _sample_kinect_rgbd_3d_cam(ref_obs, u_r, v_r)
                                if z_m is None or z_m < 0.45 or z_m > 3.8:
                                    continue
                                sec_j: dict[str, tuple[float, float]] = {}
                                for cid, sk in poses_now.items():
                                    if cid == ref_node.cam_id:
                                        continue
                                    if float(sk[j, 2]) >= 0.62:
                                        sec_j[cid] = (float(sk[j, 0]), float(sk[j, 1]))
                                if not sec_j:
                                    continue
                                xn, yn = ref_obs.intrinsics.undistort_point(u_r, v_r)
                                p_w = ref_obs.extrinsics.cam_to_world(np.array([xn * z_m, yn * z_m, z_m], dtype=np.float64))
                                pt_idx = len(world_pts)
                                world_pts.append(p_w)
                                obs_idx[ref_node.cam_id].append(pt_idx)
                                obs_uv[ref_node.cam_id].append(np.array([u_r, v_r], dtype=np.float64))
                                for cid, (us, vs) in sec_j.items():
                                    obs_idx[cid].append(pt_idx)
                                    obs_uv[cid].append(np.array([us, vs], dtype=np.float64))
                                added_this += 1
                            if added_this > 0:
                                last_cap_t = now
                                print(f"  [+] Collected {len(world_pts):3d}/{args.samples} 3D-2D correspondences (+{added_this})", flush=True)

                elif mode == "wand":
                    for cid, o in mv.observations.items():
                        if o.rgb_bgr is not None:
                            h_w = detect_bright_led_blob(o.rgb_bgr)
                            if h_w is not None:
                                wand_hits[cid] = h_w
                    if capturing and calibrated is None and (now - last_cap_t >= 0.08) and ref_node.cam_id in wand_hits:
                        u_r, v_r, _ = wand_hits[ref_node.cam_id]
                        if ref_obs.depth_m is not None:
                            z_m = _sample_kinect_rgbd_3d_cam(ref_obs, u_r, v_r)
                            if z_m is not None and 0.40 <= z_m <= 4.2 and len(wand_hits) >= 2:
                                xn, yn = ref_obs.intrinsics.undistort_point(u_r, v_r)
                                p_w = ref_obs.extrinsics.cam_to_world(np.array([xn * z_m, yn * z_m, z_m], dtype=np.float64))
                                pt_idx = len(world_pts)
                                world_pts.append(p_w)
                                for cid, (ux, vy, _) in wand_hits.items():
                                    obs_idx[cid].append(pt_idx)
                                    obs_uv[cid].append(np.array([ux, vy], dtype=np.float64))
                                last_cap_t = now
                                print(f"  [+] Wand sample {len(world_pts):3d}/{args.samples} | Z={z_m:.2f}m", flush=True)

                elif mode == "checkerboard" and capturing and calibrated is None and (now - last_cap_t >= 0.25):
                    pat = (args.board_cols, args.board_rows)
                    corners_ref = detect_chessboard_corners(ref_obs.rgb_bgr, pat)
                    if corners_ref is not None:
                        obj_b = np.zeros((pat[0] * pat[1], 3), dtype=np.float64)
                        obj_b[:, :2] = np.mgrid[0 : pat[0], 0 : pat[1]].T.reshape(-1, 2) * float(args.square_m)
                        ok, rv, tv = cv2.solvePnP(obj_b, corners_ref, ref_obs.intrinsics.k_matrix(), ref_obs.intrinsics.dist_coeffs)
                        if ok:
                            Rb, _ = cv2.Rodrigues(rv)
                            pts_w = ref_obs.extrinsics.cam_to_world((obj_b @ Rb.T) + tv.reshape(1, 3))
                            sec_c = {
                                cid: sc
                                for cid, o in mv.observations.items()
                                if cid != ref_node.cam_id and o.rgb_bgr is not None
                                for sc in [detect_chessboard_corners(o.rgb_bgr, pat)]
                                if sc is not None
                            }
                            if sec_c:
                                base_idx = len(world_pts)
                                for k in range(pts_w.shape[0]):
                                    world_pts.append(pts_w[k])
                                    obs_idx[ref_node.cam_id].append(base_idx + k)
                                    obs_uv[ref_node.cam_id].append(corners_ref[k])
                                    for cid, sc in sec_c.items():
                                        obs_idx[cid].append(base_idx + k)
                                        obs_uv[cid].append(sc[k])
                                last_cap_t = now
                                print(f"  [+] Board snapshot ({len(world_pts)} corners)", flush=True)

                # Auto-solve once target samples collected
                if capturing and calibrated is None and len(world_pts) >= args.samples:
                    calibrated = try_solve()
                    capturing = False
                    if args.no_gui and calibrated is not None:
                        return 0

                if not args.no_gui:
                    panels: list[np.ndarray] = []
                    # If already calibrated, also run fused 3D tracking so user sees live pixel-accurate verification!
                    skel_ver: Skeleton3DFrame | None = None
                    if calibrated is not None and tracker_for_person is not None:
                        skel_ver = tracker_for_person.step(mv)

                    for n in nodes:
                        o = mv.observations.get(n.cam_id)
                        if o is None or o.rgb_bgr is None:
                            vis = np.zeros((360, 480, 3), dtype=np.uint8)
                        else:
                            vis = cv2.resize(o.rgb_bgr, (480, 360), interpolation=cv2.INTER_LINEAR)
                            if n.cam_id in poses_now:
                                _draw_coco17(vis, poses_now[n.cam_id], o.intrinsics, (255, 220, 40))
                            if n.cam_id in wand_hits:
                                ux, vy, _ = wand_hits[n.cam_id]
                                px = int(ux * 480.0 / o.intrinsics.width)
                                py = int(vy * 360.0 / o.intrinsics.height)
                                cv2.circle(vis, (px, py), 10, (0, 255, 255), 2)
                            if skel_ver is not None:
                                _draw_reproj_3d(vis, skel_ver, n.extrinsics, o.intrinsics, (0, 255, 110))
                        cv2.putText(
                            vis,
                            f"{n.cam_id} ({n.modality.value}) {o.fps if o else 0:.0f}fps | pts={len(obs_idx[n.cam_id])}",
                            (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        panels.append(vis)

                    mosaic = _compose_panel_grid(panels)
                    bar = np.full((64, mosaic.shape[1], 3), 24, dtype=np.uint8)
                    if calibrated is not None:
                        st_txt = f"CALIBRATED! RMSE={calibrated.reproj_rmse_px:.2f}px saved -> {args.out.name} | GREEN = Fused 3D Reproj | [R] Recalibrate  [Q] Done"
                        col_st = (60, 255, 130)
                    elif capturing:
                        st_txt = f"RECORDING ({mode.upper()}): {len(world_pts)}/{args.samples} pts — Move slowly & wave arms! | [SPACE] Pause  [C] Solve Now"
                        col_st = (60, 220, 255)
                    else:
                        st_txt = f"AIM CAMERAS ({mode.upper()}): Make sure BOTH views see you! | [SPACE] Start Capture  [M] Mode  [Q] Quit"
                        col_st = (240, 240, 240)
                    cv2.putText(bar, st_txt, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col_st, 1, cv2.LINE_AA)
                    # Progress bar
                    frac = min(1.0, len(world_pts) / float(max(args.samples, 1)))
                    bw = int((mosaic.shape[1] - 28) * frac)
                    cv2.rectangle(bar, (14, 40), (mosaic.shape[1] - 14, 54), (60, 65, 75), -1)
                    if bw > 0:
                        cv2.rectangle(bar, (14, 40), (14 + bw, 54), (60, 240, 140), -1)
                    cv2.imshow("Multikonnect v3.0 — Live Calibration", np.vstack([mosaic, bar]))

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key == ord(" "):
                        if calibrated is None:
                            capturing = not capturing
                            print(f"[*] Capture {'STARTED' if capturing else 'PAUSED'}")
                    elif key == ord("m"):
                        mode = "wand" if mode == "person" else "person"
                        print(f"[*] Switched calibration mode -> {mode}")
                    elif key == ord("c") and calibrated is None:
                        calibrated = try_solve()
                        if calibrated is not None:
                            capturing = False
                    elif key == ord("r"):
                        world_pts.clear()
                        for k in obs_idx:
                            obs_idx[k].clear()
                            obs_uv[k].clear()
                        calibrated = None
                        capturing = False
                        print("[*] Calibration buffer reset.")
    except KinectError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2
    finally:
        if not args.no_gui:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if tracker_for_person is not None:
            tracker_for_person.close()

    return 0


def main_multikonnect() -> int:
    """Live `kononect-multikonnect` 120 Hz heterogeneous multi-camera skeletal tracking CLI."""
    try:
        return _main_multikonnect_impl()
    except KinectError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2


def _main_multikonnect_impl() -> int:
    ap = argparse.ArgumentParser(description="Multikonnect v3.0 — Multi-Kinect & Multi-Camera 120 Hz Mocap Tracker")
    ap.add_argument("--list", action="store_true", help="List connected Kinects, PS3 Eyes & USB Webcams and exit")
    ap.add_argument(
        "--auto",
        action="store_true",
        help="Auto-detect and combine ALL connected Kinects + PS3 Eyes + USB Webcams (requires >= 1 Kinect)",
    )
    ap.add_argument(
        "--cam",
        action="append",
        default=[],
        help="Camera spec (repeatable), e.g. --cam kinect:0:rgbd:ultra --cam webcam:0:640x480@60 --cam ps3eye:0",
    )
    ap.add_argument("--calibration", type=Path, default=None, help="Path to multikonnect_rig.json")
    ap.add_argument("--quality", choices=("auto", "fast", "balanced", "mocap"), default="balanced")
    ap.add_argument("--gpu", default="auto", help="GPU backend override (auto|cuda|tensorrt|chrono_rocm|dml|openvino|coreml|cpu)")
    ap.add_argument("--viewer", action="store_true", help="Show live multi-camera + top-down 3D OpenCV HUD")
    ap.add_argument("--no-auto-recalibrate", action="store_true", help="Disable automatic background camera-bump recalibration")
    ap.add_argument(
        "--kinect-sync",
        choices=("auto", "none", "opposite", "rgb_only_secondary", "laser_gate", "tdm", "fw_tdm", "wireless_optical", "shake_n_sense"),
        default="auto",
        help="Multi-Kinect 830nm IR structured-light anti-interference sync mode (default: auto; supports fw_tdm & wireless_optical on v4_multisync)",
    )
    ap.add_argument(
        "--max-views",
        type=int,
        default=0,
        help="Adaptive active-view cap per frame for 6-12+ camera rigs on smaller GPUs (0 = all views batched)",
    )
    ap.add_argument("--amethyst", action="store_true", help="Stream 120 Hz fused skeleton into Amethyst shared memory")
    ap.add_argument("--osc", type=str, default=None, help="Stream VRChat OSC trackers to host:port (e.g. 127.0.0.1:9000)")
    ap.add_argument("--udp", type=str, default=None, help="Stream JSON UDP skeleton to host:port (e.g. 127.0.0.1:9999)")
    ap.add_argument("--duration", type=float, default=0.0, help="Optional run duration in seconds (0 = run until Q / Ctrl+C)")
    args = ap.parse_args()

    if args.list or (not args.cam and not args.auto):
        found = discover_all_cameras(probe_webcams=True)
        print(json.dumps(found, indent=2))
        if not args.cam and not args.auto:
            print(
                "\nExamples:\n"
                "  kononect-multikonnect --auto --viewer --amethyst\n"
                "  kononect-multikonnect --cam kinect:0:rgbd:ultra --cam webcam:0:640x480@60 --viewer --amethyst"
            )
        return 0

    cam_specs = list(args.cam)
    if args.auto:
        try:
            cam_specs = _build_auto_camera_specs(discover_all_cameras(probe_webcams=True), include_webcams=True)
        except ValueError as exc:
            print(f"[!] {exc}", file=sys.stderr)
            return 2

    nodes = [_parse_camera_spec(spec, i) for i, spec in enumerate(cam_specs)]
    try:
        validate_multikonnect_rig_nodes(nodes, require_depth_anchor=True)
    except ValueError as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 2
    rig = MultikonnectRig(nodes, calibration=str(args.calibration) if args.calibration else None)
    kinect_sync = MultiKinectSyncCoordinator(
        kinect_nodes=[n for n in nodes if isinstance(n, KinectNode)],
        mode=args.kinect_sync,  # type: ignore[arg-type]
        calibration=rig.calibration,
    )
    sinks: list[Any] = []
    if args.amethyst:
        sinks.append(AmethystBridge())
    if args.osc:
        host, port_s = args.osc.rsplit(":", 1)
        sinks.append(OSCSkeletonSink(host=host, port=int(port_s)))
    if args.udp:
        host, port_s = args.udp.rsplit(":", 1)
        sinks.append(UDPSkeletonSink(host=host, port=int(port_s)))

    print(
        f"[*] Starting Multikonnect v3.0 with {len(nodes)} camera(s): "
        f"{[f'{n.cam_id}({n.modality.value})' for n in nodes]} | cal={args.calibration}"
    )

    stop_evt = threading.Event()
    out_hz_box = [0.0]

    # Enable 1 ms Windows multimedia timer precision for rock-solid 120.0 Hz Amethyst SHM tick!
    winmm = None
    try:
        import ctypes, platform
        if platform.system() == "Windows":
            winmm = ctypes.windll.winmm
            winmm.timeBeginPeriod(1)
    except Exception:
        winmm = None

    with rig, MultikonnectTracker(
        rig,
        quality=args.quality,
        gpu=args.gpu,
        auto_recalibrate=(not args.no_auto_recalibrate),
        calibration_save_path=str(args.calibration) if args.calibration else None,
        detect_interval=24,
        sync_coordinator=kinect_sync,
        max_views_per_step=args.max_views,
    ) as tracker:
        # If no saved calibration file existed yet, arm background auto-calibration immediately on startup!
        if rig.calibration is None and len(nodes) >= 2 and not args.no_auto_recalibrate:
            tracker.trigger_recalibrate()
        kinect_sync.start()
        # Dedicated 120.0 Hz zero-GPU predictive publisher thread for buttery Amethyst/OSC/UDP output!
        def pub_loop() -> None:
            period = 1.0 / 120.0
            t_next = time.perf_counter()
            t_w = t_next
            cnt = 0
            while not stop_evt.is_set():
                now = time.perf_counter()
                rem = t_next - now
                if rem > 0.0015:
                    time.sleep(rem - 0.001)
                    continue
                elif rem > 0.0:
                    time.sleep(0.0)
                    continue
                t_next += period
                if now - t_next > period * 2.0:
                    t_next = now + period
                skel_120 = tracker.predict(now)
                for s in sinks:
                    if hasattr(s, "publish"):
                        s.publish(skel_120)
                    elif hasattr(s, "send"):
                        s.send(skel_120)
                cnt += 1
                if now - t_w >= 2.0:
                    out_hz_box[0] = cnt / (now - t_w)
                    t_w = now
                    cnt = 0

        pub_thr = threading.Thread(target=pub_loop, name="Multikonnect120Hz", daemon=True) if sinks else None
        if pub_thr is not None:
            pub_thr.start()

        t_start = time.perf_counter()
        t_log = t_start
        t_hud = 0.0
        n_steps = 0
        last_fusion_hz = 0.0
        try:
            while True:
                mv = rig.grab_sync(tracker.max_late_s)
                if mv is None:
                    for n in nodes:
                        err_n = getattr(n, "last_error", None)
                        if err_n is not None:
                            raise err_n
                    time.sleep(0.001)
                    continue
                skel = tracker.step(mv)
                n_steps += 1
                now = time.perf_counter()

                # Decouple OpenCV HUD rendering to 30 Hz so GPU fusion runs at 45-60+ Hz!
                if args.viewer and (now - t_hud) >= (1.0 / 30.0):
                    t_hud = now
                    health = tracker.get_camera_health()
                    panels: list[np.ndarray] = []
                    for n in nodes:
                        o = mv.observations.get(n.cam_id)
                        if o is None or o.rgb_bgr is None:
                            vis = np.zeros((360, 480, 3), dtype=np.uint8)
                        else:
                            vis = cv2.resize(o.rgb_bgr, (480, 360), interpolation=cv2.INTER_LINEAR)
                            k2d = tracker.last_poses_2d.get(n.cam_id)
                            if k2d is not None:
                                _draw_coco17(vis, k2d, o.intrinsics, (255, 210, 40))
                            _draw_reproj_3d(vis, skel, n.extrinsics, o.intrinsics, (0, 255, 110))
                        cv2.putText(
                            vis,
                            f"{n.cam_id} ({n.modality.value}) {o.fps if o else 0:.1f}fps",
                            (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        st = health.get(n.cam_id)
                        if st is not None:
                            if st.state == "LOCKED":
                                badge, bcol = f"CAL LOCKED ({st.median_err_px:.1f}px)", (80, 245, 130)
                            elif st.state == "HEALED":
                                badge, bcol = f"AUTO-HEALED! ({st.last_healed_rmse_px:.1f}px)", (255, 255, 80)
                            elif st.state == "SOLVING":
                                badge, bcol = "SOLVING NEW POSE...", (80, 210, 255)
                            else:
                                badge, bcol = f"{st.state} {st.collected_pts}/{st.target_pts} ({st.median_err_px:.0f}px)", (60, 175, 255)
                            cv2.putText(vis, badge, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, bcol, 1, cv2.LINE_AA)
                        panels.append(vis)
                    topdown = _render_topdown_map(rig, skel, size=360)
                    hud = _compose_panel_grid(panels + [topdown])
                    sol = tracker.last_solution
                    mean_views = float(np.mean(sol.n_rays_used)) if sol is not None else 0.0
                    reproj = float(np.mean(sol.reproj_err_px[sol.valid_mask])) if (sol is not None and np.any(sol.valid_mask)) else 0.0
                    cv2.putText(
                        hud,
                        f"Multikonnect v3.0 | Fusion={last_fusion_hz:.0f}Hz Out={out_hz_box[0]:.0f}Hz | skew={mv.max_skew_ms:.1f}ms | views={mean_views:.1f} reproj={reproj:.1f}px | [R] Recalibrate  [Q] Quit",
                        (10, hud.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (80, 255, 160),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("Multikonnect v3.0 — Live Multi-View 3D Mocap", hud)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key == ord("r"):
                        tracker.trigger_recalibrate()

                if now - t_log >= 2.0:
                    last_fusion_hz = n_steps / (now - t_log)
                    vis_cnt = sum(1 for st in skel.states if st != "OCCLUDED")
                    sol = tracker.last_solution
                    reproj = float(np.mean(sol.reproj_err_px[sol.valid_mask])) if (sol is not None and np.any(sol.valid_mask)) else 0.0
                    fps_str = " ".join(f"{c}={o.fps:.0f}fps" for c, o in mv.observations.items())
                    h_str = " ".join(f"{c}:{s.state}({s.median_err_px:.0f}px)" for c, s in tracker.get_camera_health().items())
                    print(
                        f"  [Multikonnect] Fusion={last_fusion_hz:5.1f}Hz Out={out_hz_box[0]:5.1f}Hz | {fps_str} skew={mv.max_skew_ms:.1f}ms | "
                        f"active={skel.active} VIS={vis_cnt:2d}/20 reproj={reproj:.1f}px Z={skel.torso_z:.2f}m | {h_str}",
                        flush=True,
                    )
                    t_log = now
                    n_steps = 0

                if args.duration > 0 and (now - t_start) >= args.duration:
                    break
        except KeyboardInterrupt:
            print("\n[*] Multikonnect stopped cleanly.")
        finally:
            kinect_sync.stop()
            stop_evt.set()
            if pub_thr is not None:
                pub_thr.join(timeout=1.5)
            if winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:
                    pass
            if args.viewer:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
            for s in sinks:
                if hasattr(s, "close"):
                    s.close()
    return 0
