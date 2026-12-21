"""Multikonnect v3.0 Command-Line Interfaces (`kononect-multikonnect` and `kononect-calibrate`)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..sinks import AmethystBridge, OSCSkeletonSink, UDPSkeletonSink
from .calibration import (
    calibrate_rig_from_world_anchors,
    detect_bright_led_blob,
    detect_chessboard_corners,
)
from .rig import MultikonnectRig, MultikonnectTracker
from .sources import (
    CameraNode,
    KinectNode,
    PS3EyeNode,
    UVCCameraNode,
    discover_all_cameras,
)
from .types import CameraExtrinsics, CameraIntrinsics, CameraModality, RigCalibration


def _parse_camera_spec(spec: str, idx: int) -> CameraNode:
    """Parse CLI camera spec strings such as:
      - `kinect:0` or `kinect:0:rgbd:extreme` or `kinect:1:depth:roi120`
      - `ps3eye:0` or `ps3eye:0:640x480@60` or `ps3eye:1:320x240@125:libusb`
      - `uvc:0` or `uvc:0:640x480@60`
    """
    parts = [p.strip() for p in spec.split(":")]
    kind = parts[0].lower()
    dev_idx = int(parts[1]) if len(parts) > 1 and parts[1] else idx

    if kind == "kinect":
        mod = CameraModality(parts[2].lower()) if len(parts) > 2 and parts[2] else CameraModality.RGBD
        prof = parts[3] if len(parts) > 3 and parts[3] else "extreme"
        return KinectNode(cam_id=f"kinect{dev_idx}", device_index=dev_idx, modality=mod, profile=prof)

    if kind in ("ps3eye", "pseye"):
        w, h, fps = 640, 480, 60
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
        return PS3EyeNode(cam_id=f"ps3eye{dev_idx}", device_index=dev_idx, width=w, height=h, fps=fps, backend=backend)

    if kind == "uvc":
        w, h, fps = 640, 480, 60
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
        return UVCCameraNode(cam_id=f"uvc{dev_idx}", device_index=dev_idx, width=w, height=h, fps=fps)

    raise ValueError(f"Unknown camera spec '{spec}' (expected kinect:..., ps3eye:..., or uvc:...)")


def main_calibrate() -> int:
    """Interactive `kononect-calibrate` CLI for Multikonnect v3.0 rigs."""
    ap = argparse.ArgumentParser(description="Multikonnect v3.0 Multi-Camera Extrinsic Calibration")
    ap.add_argument("--list", action="store_true", help="List all connected Kinects (1414/1473) & PlayStation 3 Eyes")
    ap.add_argument(
        "--cam",
        action="append",
        default=[],
        help="Camera spec (repeatable), e.g. --cam kinect:0:rgbd --cam ps3eye:0:640x480@60 --cam ps3eye:1:640x480@60",
    )
    ap.add_argument(
        "--mode",
        choices=("wand", "checkerboard"),
        default="wand",
        help="Calibration mode: 'wand' (bright LED/phone flashlight anchored to Kinect depth) or 'checkerboard'",
    )
    ap.add_argument("--samples", type=int, default=60, help="Target synchronized multi-camera samples (default: 60)")
    ap.add_argument("--board-cols", type=int, default=9, help="Checkerboard inner columns (default: 9)")
    ap.add_argument("--board-rows", type=int, default=6, help="Checkerboard inner rows (default: 6)")
    ap.add_argument("--square-m", type=float, default=0.025, help="Checkerboard square size in meters (default: 0.025)")
    ap.add_argument("--out", type=Path, default=Path("multikonnect_rig.json"), help="Output calibration JSON path")
    args = ap.parse_args()

    if args.list or not args.cam:
        found = discover_all_cameras()
        print(json.dumps(found, indent=2))
        if not args.cam:
            print("\nExample: kononect-calibrate --cam kinect:0:rgbd --cam ps3eye:0:640x480@60 --out multikonnect_rig.json")
        return 0

    nodes = [_parse_camera_spec(spec, i) for i, spec in enumerate(args.cam)]
    rig = MultikonnectRig(nodes)
    ref_node = next((n for n in nodes if n.modality == CameraModality.RGBD), nodes[0])
    print(f"[*] Multikonnect Calibrator ({args.mode}) | Reference camera: {ref_node.cam_id} ({ref_node.modality.value})")
    print(f"[*] Wave {'a bright flashlight/LED' if args.mode == 'wand' else 'the checkerboard'} across all cameras...")

    world_pts: list[np.ndarray] = []
    obs_idx: dict[str, list[int]] = {n.cam_id: [] for n in nodes}
    obs_uv: dict[str, list[np.ndarray]] = {n.cam_id: [] for n in nodes}

    with rig:
        time.sleep(0.5)
        while len(world_pts) < args.samples:
            mv = rig.grab_sync()
            if mv is None or ref_node.cam_id not in mv.observations:
                time.sleep(0.01)
                continue
            ref_obs = mv.observations[ref_node.cam_id]
            if ref_obs.rgb_bgr is None:
                time.sleep(0.01)
                continue

            if args.mode == "wand":
                hit = detect_bright_led_blob(ref_obs.rgb_bgr)
                if hit is None:
                    time.sleep(0.01)
                    continue
                u_r, v_r, _ = hit
                if ref_obs.depth_m is None:
                    time.sleep(0.01)
                    continue
                from .solver import _sample_kinect_rgbd_3d_cam

                z_m = _sample_kinect_rgbd_3d_cam(ref_obs, u_r, v_r)
                if z_m is None or z_m < 0.4 or z_m > 4.2:
                    time.sleep(0.01)
                    continue
                xn, yn = ref_obs.intrinsics.undistort_point(u_r, v_r)
                p_w = ref_obs.extrinsics.cam_to_world(np.array([xn * z_m, yn * z_m, z_m], dtype=np.float64))
                pt_idx = len(world_pts)
                found_other = False
                sec_hits: dict[str, tuple[float, float]] = {}
                for cid, o in mv.observations.items():
                    if cid == ref_node.cam_id or o.rgb_bgr is None:
                        continue
                    sh = detect_bright_led_blob(o.rgb_bgr)
                    if sh is not None:
                        sec_hits[cid] = (sh[0], sh[1])
                        found_other = True
                if not found_other:
                    time.sleep(0.01)
                    continue
                world_pts.append(p_w)
                obs_idx[ref_node.cam_id].append(pt_idx)
                obs_uv[ref_node.cam_id].append(np.array([u_r, v_r], dtype=np.float64))
                for cid, (us, vs) in sec_hits.items():
                    obs_idx[cid].append(pt_idx)
                    obs_uv[cid].append(np.array([us, vs], dtype=np.float64))
                print(f"  [+] Sample {len(world_pts):3d}/{args.samples} | Z={z_m:.2f}m | views={1+len(sec_hits)}", flush=True)
                time.sleep(0.08)
            else:
                pat = (args.board_cols, args.board_rows)
                corners_ref = detect_chessboard_corners(ref_obs.rgb_bgr, pat)
                if corners_ref is None:
                    time.sleep(0.02)
                    continue
                # Construct board 3D points in camera-0 world frame via solvePnP on ref camera
                obj_b = np.zeros((pat[0] * pat[1], 3), dtype=np.float64)
                obj_b[:, :2] = np.mgrid[0 : pat[0], 0 : pat[1]].T.reshape(-1, 2) * float(args.square_m)
                import cv2

                ok, rv, tv = cv2.solvePnP(obj_b, corners_ref, ref_obs.intrinsics.k_matrix(), ref_obs.intrinsics.dist_coeffs)
                if not ok:
                    continue
                Rb, _ = cv2.Rodrigues(rv)
                pts_cam = (obj_b @ Rb.T) + tv.reshape(1, 3)
                pts_w = ref_obs.extrinsics.cam_to_world(pts_cam)
                sec_corners: dict[str, np.ndarray] = {}
                for cid, o in mv.observations.items():
                    if cid == ref_node.cam_id or o.rgb_bgr is None:
                        continue
                    sc = detect_chessboard_corners(o.rgb_bgr, pat)
                    if sc is not None:
                        sec_corners[cid] = sc
                if not sec_corners:
                    continue
                base_idx = len(world_pts)
                for k in range(pts_w.shape[0]):
                    world_pts.append(pts_w[k])
                    obs_idx[ref_node.cam_id].append(base_idx + k)
                    obs_uv[ref_node.cam_id].append(corners_ref[k])
                    for cid, sc in sec_corners.items():
                        obs_idx[cid].append(base_idx + k)
                        obs_uv[cid].append(sc[k])
                print(f"  [+] Board snapshot ({len(world_pts)} corners, views={1+len(sec_corners)})", flush=True)
                time.sleep(0.25)

    obs_2d_clean = {
        cid: (np.asarray(obs_idx[cid], dtype=np.int32), np.asarray(obs_uv[cid], dtype=np.float64))
        for cid in obs_idx
        if len(obs_idx[cid]) >= 6
    }
    cal = calibrate_rig_from_world_anchors(
        world_points=np.asarray(world_pts, dtype=np.float64),
        observations_2d=obs_2d_clean,
        intrinsics={n.cam_id: n.intrinsics for n in nodes},
        modalities={n.cam_id: n.modality for n in nodes},
        reference_cam_id=ref_node.cam_id,
        reference_extrinsics=CameraExtrinsics.identity_kononect_world(),
        labels={n.cam_id: n.label for n in nodes},
        scale_source="kinect_metric_depth" if args.mode == "wand" else "checkerboard_meters",
    )
    cal.save(args.out)
    print(f"\n[+] Saved Multikonnect rig calibration -> {args.out} (reproj RMSE = {cal.reproj_rmse_px:.2f} px)")
    return 0


def main_multikonnect() -> int:
    """Live `kononect-multikonnect` 120 Hz heterogeneous multi-camera skeletal tracking CLI."""
    ap = argparse.ArgumentParser(description="Multikonnect v3.0 — Multi-Kinect & Multi-Camera 120 Hz Mocap Tracker")
    ap.add_argument("--list", action="store_true", help="List connected Kinects & PS3 Eyes and exit")
    ap.add_argument(
        "--cam",
        action="append",
        default=[],
        help="Camera spec (repeatable), e.g. --cam kinect:0:rgbd --cam kinect:1:depth --cam ps3eye:0:640x480@60",
    )
    ap.add_argument("--calibration", type=Path, default=None, help="Path to multikonnect_rig.json")
    ap.add_argument("--quality", choices=("auto", "fast", "balanced", "mocap"), default="auto")
    ap.add_argument("--gpu", default="auto", help="GPU backend override (auto|cuda|tensorrt|chrono_rocm|dml|openvino|coreml|cpu)")
    ap.add_argument("--amethyst", action="store_true", help="Stream 120 Hz fused skeleton into Amethyst shared memory")
    ap.add_argument("--osc", type=str, default=None, help="Stream VRChat OSC trackers to host:port (e.g. 127.0.0.1:9000)")
    ap.add_argument("--udp", type=str, default=None, help="Stream JSON UDP skeleton to host:port (e.g. 127.0.0.1:9999)")
    args = ap.parse_args()

    if args.list or not args.cam:
        found = discover_all_cameras()
        print(json.dumps(found, indent=2))
        if not args.cam:
            print(
                "\nExample: kononect-multikonnect --cam kinect:0:rgbd:extreme --cam ps3eye:0:640x480@60 "
                "--calibration multikonnect_rig.json --amethyst"
            )
        return 0

    nodes = [_parse_camera_spec(spec, i) for i, spec in enumerate(args.cam)]
    rig = MultikonnectRig(nodes, calibration=str(args.calibration) if args.calibration else None)
    sinks: list[Any] = []
    if args.amethyst:
        sinks.append(AmethystBridge())
    if args.osc:
        host, port_s = args.osc.rsplit(":", 1)
        sinks.append(OSCSkeletonSink(host=host, port=int(port_s)))
    if args.udp:
        host, port_s = args.udp.rsplit(":", 1)
        sinks.append(UDPSkeletonSink(host=host, port=int(port_s)))

    print(f"[*] Starting Multikonnect v3.0 with {len(nodes)} camera(s): {[f'{n.cam_id}({n.modality.value})' for n in nodes]}")
    with rig, MultikonnectTracker(rig, quality=args.quality, gpu=args.gpu) as tracker:
        t_log = time.perf_counter()
        n_steps = 0
        try:
            while True:
                skel = tracker.step()
                for s in sinks:
                    if hasattr(s, "publish"):
                        s.publish(skel)
                    elif hasattr(s, "send"):
                        s.send(skel)
                n_steps += 1
                now = time.perf_counter()
                if now - t_log >= 2.0:
                    hz = n_steps / (now - t_log)
                    vis = sum(1 for st in skel.states if st != "OCCLUDED")
                    print(
                        f"  [Multikonnect] {hz:5.1f} Hz | active={skel.active} | VIS={vis:2d}/20 | Z={skel.torso_z:.2f}m",
                        flush=True,
                    )
                    t_log = now
                    n_steps = 0
        except KeyboardInterrupt:
            print("\n[*] Multikonnect stopped cleanly.")
        finally:
            for s in sinks:
                if hasattr(s, "close"):
                    s.close()
    return 0
