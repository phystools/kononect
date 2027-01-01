"""Comprehensive unit tests for Model 1414 firmware support & Multikonnect v3.0 multi-camera fusion."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "firmware") not in sys.path:
    sys.path.insert(0, str(ROOT / "firmware"))

import kononect
from kononect.multikonnect.solver import _JOINT_SURFACE_RADIUS_M
from kononect.multikonnect import (
    AutoRecalibrator,
    CallbackCameraNode,
    CameraExtrinsics,
    CameraIntrinsics,
    CameraModality,
    MultikonnectRig,
    MultikonnectSolver3D,
    MultikonnectTracker,
    RigCalibration,
    calibrate_rgb_pair_essential,
    calibrate_rig_from_world_anchors,
    detect_bright_led_blob,
)
from firmware.grab_kinect_firmware import VERIFIED_PROFILES, classify_device, crc16_ps1080
from firmware.kononect_flasher import (
    BANK_B_1414_WORDS,
    MODDED_1414_BANK_B_CRC,
    STOCK_1414_BANK_B_CRC,
    patch_stock_1414_to_bulk_3072_v3,
)


def _make_sample_coco17_world(shift_x: float = 0.0, shift_z: float = 2.0) -> np.ndarray:
    """Realistic standing human COCO-17 skeleton in Kononect World coords (X right, Y up, Z forward, meters)."""
    pts = np.array(
        [
            [0.00, 0.72, 0.00],   # 0 nose
            [-0.03, 0.74, -0.02], # 1 l_eye
            [0.03, 0.74, -0.02],  # 2 r_eye
            [-0.07, 0.73, 0.02],  # 3 l_ear
            [0.07, 0.73, 0.02],   # 4 r_ear
            [-0.19, 0.50, 0.00],  # 5 l_shoulder
            [0.19, 0.50, 0.00],   # 6 r_shoulder
            [-0.31, 0.25, -0.08], # 7 l_elbow
            [0.31, 0.25, -0.08],  # 8 r_elbow
            [-0.25, 0.12, -0.28], # 9 l_wrist
            [0.25, 0.12, -0.28],  # 10 r_wrist
            [-0.11, 0.00, 0.00],  # 11 l_hip
            [0.11, 0.00, 0.00],   # 12 r_hip
            [-0.12, -0.42, -0.03],# 13 l_knee
            [0.12, -0.42, -0.03], # 14 r_knee
            [-0.12, -0.83, 0.01], # 15 l_ankle
            [0.12, -0.83, 0.01],  # 16 r_ankle
        ],
        dtype=np.float64,
    )
    pts[:, 0] += shift_x
    pts[:, 2] += shift_z
    return pts


def _make_depth_map_for_joints(
    pts_w: np.ndarray,
    intr: CameraIntrinsics,
    ext: CameraExtrinsics,
    patch_r: int = 8,
    noise_m: float = 0.0,
    rng: np.random.Generator | None = None,
    on_skin: bool = False,
) -> np.ndarray:
    """Render metric depth patches around each projected joint into a (H, W) float32 depth map.

    `on_skin`: at the body surface in front of the joint, where a real sensor measures, instead of at the joint itself.
    """
    depth = np.zeros((intr.height, intr.width), dtype=np.float32)
    uv, z = ext.project_world(pts_w, intr)
    for k in range(pts_w.shape[0]):
        if z[k] <= 0.3:
            continue
        u, v = int(round(uv[k, 0])), int(round(uv[k, 1]))
        x0, x1 = max(0, u - patch_r), min(intr.width, u + patch_r + 1)
        y0, y1 = max(0, v - patch_r), min(intr.height, v + patch_r + 1)
        if x1 > x0 and y1 > y0:
            dz = float(rng.normal(0.0, noise_m)) if (rng is not None and noise_m > 0) else 0.0
            depth[y0:y1, x0:x1] = max(0.35, float(z[k]) + dz - (_JOINT_SURFACE_RADIUS_M[k] if on_skin else 0.0))
    return depth


def test_model_1414_classification_and_safety_guard() -> None:
    """Model 1414 (0x00202020) stock & modded profiles classify cleanly and refuse corrupted blobs."""
    assert ("0x00202020", 0x060000, BANK_B_1414_WORDS, STOCK_1414_BANK_B_CRC) in VERIFIED_PROFILES
    assert ("0x00202020", 0x060000, BANK_B_1414_WORDS, MODDED_1414_BANK_B_CRC) in VERIFIED_PROFILES

    ver = {"chip_id": "0x00202020", "chip_name": "PS1080", "version_swapped_major_minor": "5.1.4"}
    files_stock = [
        {"id": 12, "type": 6, "offset": 0x010000, "size_words": 62732, "crc": 0x6DE5},
        {"id": 28, "type": 6, "offset": 0x060000, "size_words": 62526, "crc": 0xF899},
    ]
    c_stock = classify_device(ver, files_stock)
    assert c_stock["status"] == "SUPPORTED_STOCK"
    assert c_stock["model"] == "1414"
    assert c_stock["modded_crc"] == 0x7F80

    files_mod = [
        {"id": 12, "type": 6, "offset": 0x010000, "size_words": 62732, "crc": 0x6DE5},
        {"id": 28, "type": 6, "offset": 0x060000, "size_words": 62526, "crc": 0x7F80},
    ]
    c_mod = classify_device(ver, files_mod)
    assert c_mod["status"] == "ALREADY_MODDED"
    assert c_mod["model"] == "1414"

    # Safety guard MUST refuse a random/wrong-CRC blob before touching any word
    bad = b"\x00" * (BANK_B_1414_WORDS * 2)
    try:
        patch_stock_1414_to_bulk_3072_v3(bad)
        raise AssertionError("Expected RuntimeError for invalid CRC blob")
    except RuntimeError as exc:
        assert "Refusing to patch 1414" in str(exc)


def test_multikonnect_heterogeneous_rgbd_depth_ps3eye_fusion_and_outlier_rejection() -> None:
    """1x Kinect RGB-D + 1x Kinect Depth-Only + 3x PS3 Eye RGB-Only with a severe +180px limb swap!"""
    rng = np.random.default_rng(42)
    gt = _make_sample_coco17_world(shift_x=0.1, shift_z=2.1)
    center = np.array([0.0, 0.1, 2.0])

    nodes = [
        CallbackCameraNode("kinect_front", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world()),
        CallbackCameraNode("kinect_side_d", CameraModality.DEPTH, CameraIntrinsics.kinect_depth_vga(), CameraExtrinsics.look_at((-1.6, 0.3, 1.6), center)),
        CallbackCameraNode("ps3eye_left", CameraModality.RGB, CameraIntrinsics.ps3_eye_vga(True), CameraExtrinsics.look_at((-1.4, 0.4, 0.6), center)),
        CallbackCameraNode("ps3eye_right", CameraModality.RGB, CameraIntrinsics.ps3_eye_vga(True), CameraExtrinsics.look_at((1.5, 0.3, 0.7), center)),
        CallbackCameraNode("ps3eye_rear", CameraModality.RGB, CameraIntrinsics.ps3_eye_qvga(True), CameraExtrinsics.look_at((0.8, 0.5, 3.8), center)),
    ]

    obs_map = {}
    poses_2d = {}
    for n in nodes:
        dep = _make_depth_map_for_joints(gt, n.intrinsics, n.extrinsics, noise_m=0.008, rng=rng) if n.modality != CameraModality.RGB else None
        rgb = np.zeros((n.intrinsics.height, n.intrinsics.width, 3), dtype=np.uint8) if n.modality != CameraModality.DEPTH else None
        obs = n.push(rgb_bgr=rgb, depth_m=dep, timestamp=10.0, depth_is_kinect_ir=False)
        obs_map[n.cam_id] = obs
        if n.modality != CameraModality.DEPTH:
            uv, _ = n.extrinsics.project_world(gt, n.intrinsics)
            noisy = uv + rng.normal(0.0, 1.2, size=uv.shape)
            kpts = np.concatenate([noisy, np.full((17, 1), 0.92)], axis=1).astype(np.float32)
            # Inject SEVERE occlusion / limb-swap corruption (+180 px!) into front Kinect's right wrist (joint 10)
            if n.cam_id == "kinect_front":
                kpts[10, 0] += 180.0
                kpts[10, 1] -= 95.0
            poses_2d[n.cam_id] = kpts

    solver = MultikonnectSolver3D()
    sol = solver.fuse(obs_map, poses_2d)
    assert bool(np.all(sol.valid_mask))
    err_mm = np.linalg.norm(sol.joints_world - gt, axis=1) * 1000.0
    assert float(np.mean(err_mm)) < 10.0, f"Mean 3D error too high: {np.mean(err_mm):.2f} mm"
    # Even the severely +180 px corrupted right wrist (joint 10) MUST be recovered accurately via Huber IRLS!
    assert float(err_mm[10]) < 15.0, f"Corrupted joint 10 not rejected by Huber IRLS: {err_mm[10]:.2f} mm"
    # Depth-only secondary Kinect must have incremented depth anchor support
    assert int(np.sum(sol.n_depth_used >= 2)) >= 10


def test_multikonnect_rgb_only_ps3eye_triangulation_no_kinect() -> None:
    """Pure 3x PlayStation 3 Eye RGB-Only rig (ZERO Kinects!) triangulates exact metric 3D skeleton."""
    gt = _make_sample_coco17_world(shift_x=-0.15, shift_z=2.0)
    center = np.array([0.0, 0.0, 2.0])
    nodes = [
        CallbackCameraNode("ps3_0", CameraModality.RGB, CameraIntrinsics.ps3_eye_vga(True), CameraExtrinsics.look_at((-1.5, 0.4, 0.4), center)),
        CallbackCameraNode("ps3_1", CameraModality.RGB, CameraIntrinsics.ps3_eye_vga(True), CameraExtrinsics.look_at((1.5, 0.4, 0.4), center)),
        CallbackCameraNode("ps3_2", CameraModality.RGB, CameraIntrinsics.ps3_eye_qvga(True), CameraExtrinsics.look_at((0.0, 0.7, 3.8), center)),
    ]
    obs_map = {}
    poses_2d = {}
    for n in nodes:
        obs_map[n.cam_id] = n.push(rgb_bgr=np.zeros((n.intrinsics.height, n.intrinsics.width, 3), dtype=np.uint8), timestamp=1.0)
        uv, _ = n.extrinsics.project_world(gt, n.intrinsics)
        poses_2d[n.cam_id] = np.concatenate([uv, np.full((17, 1), 0.95)], axis=1).astype(np.float32)

    sol = MultikonnectSolver3D().fuse(obs_map, poses_2d)
    assert bool(np.all(sol.valid_mask))
    assert int(np.sum(sol.n_depth_used)) == 0
    max_err_mm = float(np.max(np.linalg.norm(sol.joints_world - gt, axis=1)) * 1000.0)
    assert max_err_mm < 2.5, f"Pure RGB-Only PS3 Eye max error too high: {max_err_mm:.2f} mm"


def test_multikonnect_calibration_bundle_adjustment_and_persistence(tmp_path: Path) -> None:
    """Verify solvePnPRansac + global LM bundle adjustment + Essential-matrix RGB calibration + JSON persistence."""
    rng = np.random.default_rng(7)
    # 50 3D world points across a 2m x 2m x 2m capture volume
    pts_w = np.column_stack(
        [
            rng.uniform(-0.9, 0.9, size=50),
            rng.uniform(-0.7, 0.9, size=50),
            rng.uniform(1.3, 3.1, size=50),
        ]
    )
    center = np.array([0.0, 0.1, 2.2])
    gt_ext = {
        "kinect0": CameraExtrinsics.identity_kononect_world(),
        "ps3eye0": CameraExtrinsics.look_at((-1.4, 0.5, 0.8), center),
        "ps3eye1": CameraExtrinsics.look_at((1.3, 0.4, 0.9), center),
    }
    intr = {
        "kinect0": CameraIntrinsics.kinect_rgb_vga(),
        "ps3eye0": CameraIntrinsics.ps3_eye_vga(True),
        "ps3eye1": CameraIntrinsics.ps3_eye_qvga(True),
    }
    mods = {"kinect0": CameraModality.RGBD, "ps3eye0": CameraModality.RGB, "ps3eye1": CameraModality.RGB}

    obs_2d = {}
    idxs = np.arange(50, dtype=np.int32)
    for cid in gt_ext:
        uv, _ = gt_ext[cid].project_world(pts_w, intr[cid])
        noisy = uv + rng.normal(0.0, 0.4, size=uv.shape)
        # Add 2 strong outlier detections in secondary cameras to test RANSAC + Huber robustness
        if cid != "kinect0":
            noisy[3] += np.array([95.0, -70.0])
            noisy[17] += np.array([-80.0, 65.0])
        obs_2d[cid] = (idxs, noisy)

    cal = calibrate_rig_from_world_anchors(
        world_points=pts_w,
        observations_2d=obs_2d,
        intrinsics=intr,
        modalities=mods,
        reference_cam_id="kinect0",
        scale_source="kinect_metric_depth",
    )
    for cid in ("ps3eye0", "ps3eye1"):
        c_gt = gt_ext[cid].camera_center_world()
        c_est = cal.cameras[cid].extrinsics.camera_center_world()
        pos_err_mm = float(np.linalg.norm(c_gt - c_est) * 1000.0)
        assert pos_err_mm < 15.0, f"{cid} calibrated center error too high: {pos_err_mm:.2f} mm"

    # Verify save/load JSON roundtrip
    cal_path = tmp_path / "multikonnect_rig.json"
    cal.save(cal_path)
    loaded = RigCalibration.load(cal_path)
    assert set(loaded.cameras.keys()) == {"kinect0", "ps3eye0", "ps3eye1"}
    assert np.allclose(
        loaded.cameras["ps3eye0"].extrinsics.t_world_to_cam,
        cal.cameras["ps3eye0"].extrinsics.t_world_to_cam,
    )

    # Verify Essential-matrix RGB-only pair calibration (zero Kinects!)
    uv_a, _ = gt_ext["kinect0"].project_world(pts_w, intr["kinect0"])
    uv_b, _ = gt_ext["ps3eye0"].project_world(pts_w, intr["ps3eye0"])
    baseline = float(np.linalg.norm(gt_ext["ps3eye0"].camera_center_world() - gt_ext["kinect0"].camera_center_world()))
    _, ext_b, inliers = calibrate_rgb_pair_essential(uv_a, uv_b, intr["kinect0"], intr["ps3eye0"], baseline_m=baseline)
    assert int(np.sum(inliers)) >= 40
    assert float(np.linalg.norm(ext_b.camera_center_world() - gt_ext["ps3eye0"].camera_center_world())) < 0.03


def test_multikonnect_tracker_end_to_end_and_led_detector() -> None:
    """End-to-end MultikonnectRig + MultikonnectTracker 120 Hz rollout + bright LED wand detector."""
    # 1. Verify bright LED detector
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    import cv2

    cv2.circle(img, (213, 147), 6, (255, 255, 255), -1)
    hit = detect_bright_led_blob(img)
    assert hit is not None
    assert abs(hit[0] - 213.0) < 1.0 and abs(hit[1] - 147.0) < 1.0

    # 2. End-to-end MultikonnectTracker moving across 8 frames
    center = np.array([0.0, 0.0, 2.0])
    n0 = CallbackCameraNode("kinect0", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world())
    n1 = CallbackCameraNode("ps3eye0", CameraModality.RGB, CameraIntrinsics.ps3_eye_vga(True), CameraExtrinsics.look_at((1.4, 0.3, 0.8), center))
    rig = MultikonnectRig([n0, n1])

    gt_now = [_make_sample_coco17_world(0.0, 2.0)]

    def fake_pose(obs, _pred):
        uv, _ = obs.extrinsics.project_world(gt_now[0], obs.intrinsics)
        return np.concatenate([uv, np.full((17, 1), 0.94)], axis=1).astype(np.float32)

    tracker = MultikonnectTracker(rig, pose_fn=fake_pose)
    skel = None
    for k in range(8):
        ts = 100.0 + k * (1.0 / 60.0)
        gt_now[0] = _make_sample_coco17_world(shift_x=0.02 * k, shift_z=2.0)
        dep = _make_depth_map_for_joints(gt_now[0], n0.intrinsics, n0.extrinsics, on_skin=True)
        n0.push(rgb_bgr=np.zeros((480, 640, 3), dtype=np.uint8), depth_m=dep, timestamp=ts, depth_is_kinect_ir=False)
        n1.push(rgb_bgr=np.zeros((480, 640, 3), dtype=np.uint8), timestamp=ts, depth_is_kinect_ir=False)
        skel = tracker.step()

    assert skel is not None and skel.active
    assert skel.joints_3d.shape == (20, 3)
    err_mm = float(np.mean(np.linalg.norm(skel.joints_3d[:17] - gt_now[0], axis=1)) * 1000.0)
    assert err_mm < 20.0, f"End-to-end MultikonnectTracker error too high: {err_mm:.2f} mm"
    roll = tracker.predict(100.0 + 7 * (1.0 / 60.0) + 0.008)
    assert roll.active and roll.joints_3d.shape == (20, 3)
    import re

    _pyproj_text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    _m_ver = re.search(r'^version\s*=\s*"([^"]+)"', _pyproj_text, re.MULTILINE)
    assert _m_ver is not None
    assert kononect.__version__ == _m_ver.group(1)


def test_auto_recalibrator_recovers_from_physical_camera_bump(tmp_path: Path) -> None:
    """Simulate bumping a calibrated PS3 Eye mid-stream (+14 deg yaw + 18cm shift) and verify automatic healing!"""
    center = np.array([0.0, 0.0, 2.0])
    old_ps3_ext = CameraExtrinsics.look_at((-1.2, 0.3, 0.7), center)
    bumped_ps3_ext = CameraExtrinsics.look_at((-1.38, 0.42, 0.85), np.array([0.25, 0.10, 2.15]))

    n0 = CallbackCameraNode("kinect0", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world())
    n1 = CallbackCameraNode("ps3eye0", CameraModality.RGB, CameraIntrinsics.ps3_eye_vga(True), old_ps3_ext)
    rig = MultikonnectRig([n0, n1])
    save_p = tmp_path / "healed_rig.json"
    recal = AutoRecalibrator(
        rig=rig,
        save_path=save_p,
        bump_thresh_px=20.0,
        bump_streak_frames=5,
        min_solve_pts=40,
    )

    # Stream frames where PS3 Eye is physically at `bumped_ps3_ext`, while rig still thinks `old_ps3_ext`!
    for k in range(18):
        gt = _make_sample_coco17_world(shift_x=-0.35 + 0.05 * k, shift_z=1.7 + 0.04 * (k % 5))
        dep = _make_depth_map_for_joints(gt, n0.intrinsics, n0.extrinsics)
        obs0 = n0.push(rgb_bgr=np.zeros((480, 640, 3), dtype=np.uint8), depth_m=dep, timestamp=10.0 + 0.1 * k)
        obs1 = n1.push(rgb_bgr=np.zeros((480, 640, 3), dtype=np.uint8), timestamp=10.0 + 0.1 * k)
        uv0, _ = n0.extrinsics.project_world(gt, n0.intrinsics)
        # True physical camera is at `bumped_ps3_ext`!
        uv1, _ = bumped_ps3_ext.project_world(gt, n1.intrinsics)
        poses = {
            "kinect0": np.concatenate([uv0, np.full((17, 1), 0.95)], axis=1).astype(np.float32),
            "ps3eye0": np.concatenate([uv1, np.full((17, 1), 0.95)], axis=1).astype(np.float32),
        }
        recal.observe({"kinect0": obs0, "ps3eye0": obs1}, poses, sync=True)

    st = recal.get_statuses()["ps3eye0"]
    assert st.recal_count >= 1, f"Expected bump auto-recalibration to trigger & heal, got state={st}"
    assert st.state == "HEALED"
    assert save_p.exists()
    healed_center = rig.nodes["ps3eye0"].extrinsics.camera_center_world()
    true_center = bumped_ps3_ext.camera_center_world()
    err_mm = float(np.linalg.norm(healed_center - true_center) * 1000.0)
    assert err_mm < 15.0, f"Auto-healed camera center error too high: {err_mm:.2f} mm"
    assert recal.get_camera_weights()["ps3eye0"] == 1.0


def test_multikonnect_tracks_feet_from_ps3eye_even_when_hidden_from_kinect() -> None:
    """When ankles/feet drop below Kinect's vertical FOV, PS3 Eye ray + knee sphere still solves exact 3D feet & toes!"""
    gt = _make_sample_coco17_world(shift_x=0.0, shift_z=1.8)
    center = np.array([0.0, 0.0, 1.8])
    n0 = CallbackCameraNode("kinect0", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world())
    n1 = CallbackCameraNode("ps3eye0", CameraModality.RGB, CameraIntrinsics.ps3_eye_vga(True), CameraExtrinsics.look_at((-1.2, 0.8, 0.9), center))
    rig = MultikonnectRig([n0, n1])

    def pose_with_kinect_feet_cutoff(obs, _pred):
        uv, _ = obs.extrinsics.project_world(gt, obs.intrinsics)
        k = np.concatenate([uv, np.full((17, 1), 0.95)], axis=1).astype(np.float32)
        # Simulate feet completely cut off below Kinect FOV (zero confidence in kinect0, visible in ps3eye0!)
        if obs.cam_id == "kinect0":
            k[15, 2] = 0.0
            k[16, 2] = 0.0
        return k

    tracker = MultikonnectTracker(rig, pose_fn=pose_with_kinect_feet_cutoff, auto_recalibrate=False)
    dep = _make_depth_map_for_joints(gt, n0.intrinsics, n0.extrinsics, on_skin=True)
    n0.push(rgb_bgr=np.zeros((480, 640, 3), dtype=np.uint8), depth_m=dep, timestamp=1.0)
    n1.push(rgb_bgr=np.zeros((480, 640, 3), dtype=np.uint8), timestamp=1.0)
    skel = tracker.step()

    assert skel.active
    assert skel.states[15] != "OCCLUDED" and skel.states[16] != "OCCLUDED"
    l_foot_err_mm = float(np.linalg.norm(skel.joints_3d[15] - gt[15]) * 1000.0)
    r_foot_err_mm = float(np.linalg.norm(skel.joints_3d[16] - gt[16]) * 1000.0)
    # After one picture the body model does not know this person's bone lengths yet (it learns them)
    assert l_foot_err_mm < 40.0 and r_foot_err_mm < 40.0, f"Single-ray PS3 Eye foot errors: L={l_foot_err_mm:.1f}mm R={r_foot_err_mm:.1f}mm"
    # Verify 3D foot tips (l_toe=0, r_toe=2) are populated for Amethyst 6-DOF feet!
    assert skel.extra_3d is not None and skel.extra_conf is not None
    assert float(skel.extra_conf[0]) > 0.35 and float(skel.extra_conf[2]) > 0.35
    assert float(np.linalg.norm(skel.extra_3d[0] - skel.joints_3d[15])) > 0.10


def test_biomechanical_sanity_checker_rejects_backward_knee_and_repairs() -> None:
    """BiomechanicalSanityChecker flags impossible backward-bending knees & teleports and repairs them with 2-bone IK!"""
    from kononect.multikonnect import BiomechanicalSanityChecker
    from kononect.multikonnect.rig import _coco17_to_kononect20
    from occlusion_tracker_3d import BONES

    gt17 = _make_sample_coco17_world(0.0, 2.0)
    # In Kononect World (facing camera = -Z): l_hip(11) is on +X, r_hip(12) on -X for unmirrored camera
    gt17[[5, 7, 9, 11, 13, 15], 0] *= -1.0
    gt17[[6, 8, 10, 12, 14, 16], 0] *= -1.0
    j20, c20, v20 = _coco17_to_kononect20(gt17.astype(np.float32), np.ones(17, dtype=np.float32), np.ones(17, dtype=bool))
    checker = BiomechanicalSanityChecker()
    bones = np.array([b[2] for b in BONES], dtype=np.float32)

    rep_ok = checker.check_pose(j20, c20, v20, learned_bones=bones)
    assert rep_ok.is_plausible, f"Healthy standing pose flagged implausible: {rep_ok.violations}"

    # Inject IMPOSSIBLE backward-bending left knee (+0.26 m toward +Z behind leg!) + wrist teleport
    bad = j20.copy()
    bad[13, 2] += 0.26
    bad[9] += np.array([1.2, 0.8, 0.0], dtype=np.float32)
    rep_bad = checker.check_pose(bad, c20, v20, prev_joints_20=j20, dt=0.033, learned_bones=bones)
    assert not rep_bad.is_plausible
    assert any("knee_backward" in v for v in rep_bad.violations), f"Expected backward knee violation, got {rep_bad.violations}"
    assert not rep_bad.joint_ok[13] and not rep_bad.joint_ok[9]

    repaired, _ = checker.repair_pose(bad, c20, v20, learned_bones=bones, prev_joints_20=j20, dt=0.033)
    # Repaired knee must no longer protrude backward behind hip->ankle chord!
    assert float(repaired[13, 2]) < float(bad[13, 2]) - 0.10
    # Repaired wrist must be pulled back close to physiological velocity envelope
    assert float(np.linalg.norm(repaired[9] - j20[9])) < 0.60


def test_epipolar_lr_swap_disambiguation_and_depth_bleed_rejection() -> None:
    """MultikonnectSolver3D fixes single-camera L/R wrist swaps and rejects +1.4 m wall/chair depth bleed!"""
    gt = _make_sample_coco17_world(0.0, 2.0)
    center = np.array([0.0, 0.0, 2.0])
    n0 = CallbackCameraNode("kinect0", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world())
    n1 = CallbackCameraNode("ps3eye0", CameraModality.RGB, CameraIntrinsics.ps3_eye_vga(True), CameraExtrinsics.look_at((1.5, 0.6, 1.0), center))

    dep = _make_depth_map_for_joints(gt, n0.intrinsics, n0.extrinsics)
    # Corrupt Kinect depth on right wrist (joint 10) with +1.4 m background wall bleed!
    uv_w, _ = n0.extrinsics.project_world(gt[10], n0.intrinsics)
    dep[max(0, int(uv_w[1]) - 10) : int(uv_w[1]) + 11, max(0, int(uv_w[0]) - 10) : int(uv_w[0]) + 11] = 3.45

    obs0 = n0.push(rgb_bgr=np.zeros((480, 640, 3), dtype=np.uint8), depth_m=dep, timestamp=1.0, depth_is_kinect_ir=False)
    obs1 = n1.push(rgb_bgr=np.zeros((480, 640, 3), dtype=np.uint8), timestamp=1.0)
    uv0, _ = n0.extrinsics.project_world(gt, n0.intrinsics)
    uv1, _ = n1.extrinsics.project_world(gt, n1.intrinsics)
    k0 = np.concatenate([uv0, np.full((17, 1), 0.92)], axis=1).astype(np.float32)
    k1 = np.concatenate([uv1, np.full((17, 1), 0.92)], axis=1).astype(np.float32)
    # Inject a complete L/R wrist swap in ps3eye0!
    k1[[9, 10]] = k1[[10, 9]]

    sol = MultikonnectSolver3D().fuse({"kinect0": obs0, "ps3eye0": obs1}, {"kinect0": k0, "ps3eye0": k1}, prior_joints_world=gt)
    assert sol.swaps_fixed >= 1, "Expected solver to catch and un-swap ps3eye0 L/R wrists"
    err_l_mm = float(np.linalg.norm(sol.joints_world[9] - gt[9]) * 1000.0)
    err_r_mm = float(np.linalg.norm(sol.joints_world[10] - gt[10]) * 1000.0)
    assert err_l_mm < 15.0 and err_r_mm < 15.0, f"Swap/depth-bleed recovery failed: L={err_l_mm:.1f}mm R={err_r_mm:.1f}mm"


def test_multi_kinect_ir_overlap_and_interference_detector() -> None:
    """analyze_kinect_ir_overlap detects frontal cross-talk risk vs safe opposite placement, and hole detector works!"""
    from kononect.multikonnect import analyze_kinect_ir_overlap, estimate_ir_interference_score
    from kononect.multikonnect.types import RigCameraEntry

    center = np.array([0.0, 0.0, 2.0])
    cal_frontal = RigCalibration(
        cameras={
            "kinect0": RigCameraEntry("kinect0", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world()),
            "kinect1": RigCameraEntry("kinect1", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.look_at((0.8, 0.0, 0.1), center)),
        }
    )
    reps_f = analyze_kinect_ir_overlap(cal_frontal)
    assert len(reps_f) == 1 and reps_f[0].risk == "HIGH"

    cal_opp = RigCalibration(
        cameras={
            "kinect0": RigCameraEntry("kinect0", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world()),
            "kinect1": RigCameraEntry("kinect1", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.look_at((0.0, 0.0, 4.0), center)),
        }
    )
    reps_o = analyze_kinect_ir_overlap(cal_opp)
    assert len(reps_o) == 1 and reps_o[0].risk == "LOW" and reps_o[0].viewing_angle_deg >= 170.0

    clean_d = np.full((480, 640), 1.8, dtype=np.float32)
    noisy_d = clean_d.copy()
    noisy_d[::2, :] = 0.0  # 50% speckle cross-talk holes
    assert estimate_ir_interference_score(clean_d) < 0.05
    assert estimate_ir_interference_score(noisy_d) > 0.60


def test_community_dataset_recorder_kdepz_lossless_and_zip_verify(tmp_path: Path) -> None:
    """Verify bit-exact lossless .kdepz depth compression (>6x ratio), privacy modes, and SHA-256 zip verification!"""
    from kononect.multikonnect.cli import _parse_camera_spec
    from kononect.recorder import (
        KononectDatasetRecorder,
        decode_depth16_kdepz_frame,
        encode_depth16_kdepz_frame,
        verify_dataset_bundle,
    )

    # 1) Bit-exact lossless .kdepz roundtrip on realistic gradient + hole depth frame
    yy, xx = np.mgrid[0:480, 0:640]
    dep_mm = (1200 + (xx // 3) + (yy // 4)).astype(np.uint16)
    dep_mm[100:140, 200:260] = 0
    comp = encode_depth16_kdepz_frame(dep_mm)
    dec = decode_depth16_kdepz_frame(comp, 640, 480)
    assert np.array_equal(dec, dep_mm), "kdepz depth roundtrip was not bit-exact!"
    ratio = (dep_mm.size * 2) / len(comp)
    assert ratio > 6.0, f"Expected >6x lossless compression, got {ratio:.1f}x"

    # 2) Full recorder -> zip -> SHA-256 verify roundtrip
    n0 = CallbackCameraNode("kinect0", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world())
    rig = MultikonnectRig([n0])
    rec = KononectDatasetRecorder(tmp_path / "clip", [n0], privacy="blur-face", contributor="test_user")
    for k in range(4):
        n0.push(
            rgb_bgr=np.full((480, 640, 3), 120 + k, dtype=np.uint8),
            depth_m=dep_mm.astype(np.float32) * 0.001,
            timestamp=10.0 + 0.033 * k,
        )
        mv = rig.grab_sync()
        assert mv is not None
        rec.write_frame(mv)
    zpath = rec.finalize_bundle(tmp_path / "clip.zip")
    ver = verify_dataset_bundle(zpath)
    assert ver["valid"] is True and ver["frames"] == 4 and ver["privacy_mode"] == "blur-face"

    # 3) Universal webcam & RTSP CLI camera spec parsing
    wc = _parse_camera_spec("webcam:1:1280x720@60:flip:fov78", 0)
    assert wc.cam_id == "webcam1" and wc.width == 1280 and wc.height == 720 and wc.fps == 60 and wc.flip_x is True
    nc = _parse_camera_spec("rtsp://192.168.1.50:8080/h264", 2)
    assert nc.cam_id == "netcam2" and nc.source == "rtsp://192.168.1.50:8080/h264"


def test_stock_iso_usb_descriptor_parser_and_preview_player(tmp_path: Path) -> None:
    """Verify Stock ISO vs Modded BULK USB config descriptor parsing, depth preview rendering, & .zip playback!"""
    from bench_stream import parse_usb_config_ep_transport
    from kononect.recorder import (
        KononectBundlePlayer,
        KononectDatasetRecorder,
        compose_camera_panel,
        render_depth_colormap,
    )

    # 1) Stock Microsoft Kinect 1414/1473 Alt0 ISO descriptor: EP 0x81 & 0x82 ISO wMaxPacketSize=0x0BC0 (2x960=1920 B)
    stock_cfg = bytes(
        [
            9, 2, 32, 0, 1, 1, 0, 0x80, 250,          # Config descriptor
            9, 4, 0, 0, 2, 0xFF, 0, 0, 0,             # Interface 0, AltSetting 0
            7, 5, 0x81, 0x05, 0xC0, 0x0B, 1,          # EP 0x81 ISO 2x960 = 1920 B
            7, 5, 0x82, 0x05, 0xC0, 0x0B, 1,          # EP 0x82 ISO 2x960 = 1920 B
        ]
    )
    tr_stock = parse_usb_config_ep_transport(stock_cfg)
    assert tr_stock[0x81] == ("iso", 1920) and tr_stock[0x82] == ("iso", 1920)

    # 2) Modded bulk_3072_v3 Alt0 BULK descriptor: EP 0x81 & 0x82 BULK 512 B
    mod_cfg = bytes(
        [
            9, 2, 32, 0, 1, 1, 0, 0x80, 250,
            9, 4, 0, 0, 2, 0xFF, 0, 0, 0,
            7, 5, 0x81, 0x02, 0x00, 0x02, 0,          # EP 0x81 BULK 512 B
            7, 5, 0x82, 0x02, 0x00, 0x02, 0,          # EP 0x82 BULK 512 B
        ]
    )
    tr_mod = parse_usb_config_ep_transport(mod_cfg)
    assert tr_mod[0x81] == ("bulk", 512) and tr_mod[0x82] == ("bulk", 512)

    # 3) Live depth colormap + split/overlay/rgb/depth panel composer (including depth-only & no-webcam!)
    rgb = np.full((480, 640, 3), 110, dtype=np.uint8)
    dep = np.full((480, 640), 1.85, dtype=np.float32)
    dep[0:40, :] = 0.0
    vis_d = render_depth_colormap(dep)
    assert vis_d.shape == (480, 640, 3) and vis_d.dtype == np.uint8
    assert compose_camera_panel("kinect0", rgb, dep, view_mode="split").shape == (360, 960, 3)
    assert compose_camera_panel("kinect0", rgb, dep, view_mode="overlay").shape == (360, 480, 3)
    assert compose_camera_panel("kinect0", None, dep, view_mode="split").shape == (360, 480, 3)

    # 4) Raw unblurred RGB + lossless 16-bit depth recording -> KononectBundlePlayer seek & bit-exact depth playback!
    n0 = CallbackCameraNode("kinect0", CameraModality.RGBD, CameraIntrinsics.kinect_rgb_vga(), CameraExtrinsics.identity_kononect_world())
    rig = MultikonnectRig([n0])
    rec = KononectDatasetRecorder(tmp_path / "raw_clip", [n0], privacy="none", contributor="friend_1414")
    gt_depths = []
    for k in range(5):
        dm = np.full((480, 640), 1.20 + 0.15 * k, dtype=np.float32)
        dm[:20, :20] = 0.0
        gt_depths.append(dm)
        n0.push(rgb_bgr=np.full((480, 640, 3), 40 * (k + 1), dtype=np.uint8), depth_m=dm, timestamp=10.0 + 0.033 * k)
        mv = rig.grab_sync()
        assert mv is not None
        rec.write_frame(mv)
    zpath = rec.finalize_bundle(tmp_path / "raw_clip.zip")

    with KononectBundlePlayer(zpath) as player:
        assert player.num_frames == 5 and player.privacy_mode == "none" and player.cam_ids == ["kinect0"]
        for fi in (0, 4, 2):
            meta, cams = player.read_frame(fi)
            assert int(meta["frame"]) == fi
            fr_rgb, fr_dep = cams["kinect0"]
            assert fr_rgb is not None and fr_rgb.shape == (480, 640, 3)
            assert fr_dep is not None and np.allclose(fr_dep, gt_depths[fi], atol=1e-3)


def test_kinect_error_diagnostics_clear_messages() -> None:
    """Verify every common Kinect USB, power, driver, firmware, and stream failure yields clear fix steps!"""
    import pytest
    from kononect.camera import KinectCamera
    from kononect.kinect_errors import (
        KinectBusyError,
        KinectDriverError,
        KinectError,
        KinectIOError,
        KinectNotFoundError,
        KinectStreamError,
        diagnose_kinect_open_failure,
        diagnose_libusb_error,
        diagnose_ps1080_protocol_error,
        diagnose_stream_stall,
    )

    # 1) Missing 12V wall power (USB motor 02B0 present, camera 02AE missing)
    e_pwr = diagnose_kinect_open_failure(candidates=[], open_errors=[], auxiliary_only=True)
    assert isinstance(e_pwr, KinectNotFoundError) and e_pwr.code == "KINECT_NO_12V_POWER"
    assert "12V" in str(e_pwr) and "045E:02B0" in str(e_pwr)

    # 2) Not plugged in at all
    e_none = diagnose_kinect_open_failure(candidates=[], open_errors=[], auxiliary_only=False)
    assert isinstance(e_none, KinectNotFoundError) and e_none.code == "KINECT_NOT_FOUND"
    assert "12V" in str(e_none)

    # 3) Missing WinUSB driver (-12 LIBUSB_ERROR_NOT_SUPPORTED)
    c0 = {"bus": 1, "address": 7, "pid": 0x02AE}
    e_drv = diagnose_kinect_open_failure(candidates=[c0], open_errors=[(c0, -12)])
    assert isinstance(e_drv, KinectDriverError) and e_drv.code == "KINECT_DRIVER_NOT_WINUSB"
    assert "Zadig" in str(e_drv) and "WinUSB" in str(e_drv) and "Xbox NUI Camera" in str(e_drv)

    # 4) Busy (-6 LIBUSB_ERROR_BUSY) & Access Denied (-3)
    e_busy = diagnose_kinect_open_failure(candidates=[c0], open_errors=[(c0, -6)])
    assert isinstance(e_busy, KinectBusyError) and e_busy.code == "KINECT_BUSY" and "Amethyst" in str(e_busy)
    e_acc = diagnose_kinect_open_failure(candidates=[c0], open_errors=[(c0, -3)])
    assert isinstance(e_acc, KinectDriverError) and e_acc.code == "KINECT_ACCESS_DENIED"

    # 5) Wrong device_index selector
    e_sel = diagnose_kinect_open_failure(candidates=[c0], open_errors=[], device_index=2)
    assert isinstance(e_sel, KinectNotFoundError) and e_sel.code == "KINECT_SELECTOR_MISMATCH" and "index=2" in str(e_sel)

    # 6) USB pipe stall (-9), timeout (-7), disconnect (-4), ISO bandwidth rejection (-2)
    assert diagnose_libusb_error("ctrl OUT", -9).code == "KINECT_USB_STALL"
    assert diagnose_libusb_error("ctrl IN", -7).code == "KINECT_TIMEOUT"
    assert diagnose_libusb_error("ctrl OUT", -4).code == "KINECT_DISCONNECTED"
    e_iso = diagnose_libusb_error("libusb_submit_transfer", -2, transport="iso")
    assert isinstance(e_iso, KinectStreamError) and e_iso.code == "KINECT_ISO_BANDWIDTH" and "Isochronous" in str(e_iso)

    # 7) Stock firmware locked AHB command, 0x000D emitter safety latch & stream watchdog stall
    e_fw = diagnose_ps1080_protocol_error(0x14, err_code=0x0001)
    assert isinstance(e_fw, KinectIOError) and e_fw.code == "KINECT_STOCK_FW_LOCKED" and "stock" in str(e_fw).lower()
    e_latch = diagnose_ps1080_protocol_error(0x03, err_code=0x000D, reason="0x0006=2")
    assert isinstance(e_latch, KinectIOError) and e_latch.code == "KINECT_EMITTER_LATCH" and "0x000D" in str(e_latch)
    e_stall = diagnose_stream_stall(transport="iso", kinect_model="1414", elapsed_s=5.1)
    assert isinstance(e_stall, KinectStreamError) and e_stall.code == "KINECT_STREAM_NO_FRAMES" and "1414" in str(e_stall)
    assert len(e_stall.short_banner()) > 20

    # 8) Invalid hardware profile error
    with pytest.raises(KinectError) as ei:
        KinectCamera(profile="nonexistent_profile")
    assert ei.value.code == "KINECT_INVALID_PROFILE" and "auto" in str(ei.value) and "stock" in str(ei.value)


def test_kononect_studio_and_fluent_recorder_core(tmp_path: Path) -> None:
    """Verify Kononect Studio rendering/PLY/3D-probe engine and Data Collector privacy checkbox resolution."""
    from kononect.recorder import resolve_recorder_privacy
    from kononect.studio import (
        STUDIO_LAYOUTS,
        STUDIO_SKELETON_EDGES,
        StudioSkeletonOverlay,
        bgr_to_tk_ppm,
        compose_studio_canvas,
        draw_skeleton_2d_overlay,
        export_point_cloud_ply,
        pixel_depth_to_world_xyz,
        render_depth_histogram_overlay,
        render_point_cloud_view,
        render_rgbd_alignment_overlay,
    )

    # 1) Data Collector checkbox privacy resolution (Face Blur ON by default!)
    assert resolve_recorder_privacy(blur_faces=True, depth_only=False) == "blur-face"
    assert resolve_recorder_privacy(blur_faces=False, depth_only=False) == "none"
    assert resolve_recorder_privacy(blur_faces=True, depth_only=True) == "depth-and-pose"
    assert resolve_recorder_privacy(blur_faces=False, depth_only=True) == "depth-and-pose"

    # 2) Studio 3D point cloud, stereo alignment, histogram, all 6 layouts, and error banner
    h, w = 240, 320
    rgb = np.full((h, w, 3), (60, 120, 180), dtype=np.uint8)
    depth = np.full((h, w), 2.10, dtype=np.float32)
    depth[60:180, 100:220] = 1.45

    pc = render_point_cloud_view(depth, rgb, out_w=320, out_h=240, stride=4)
    assert pc.shape == (240, 320, 3) and pc.dtype == np.uint8

    aln = render_rgbd_alignment_overlay(rgb, depth, out_w=320, out_h=240)
    assert aln.shape == (240, 320, 3)

    hist_img = render_depth_histogram_overlay(rgb, depth)
    assert hist_img.shape == rgb.shape

    for lay in STUDIO_LAYOUTS:
        canvas, rects = compose_studio_canvas(rgb, depth, layout=lay, error_banner="Test error", canvas_w=640, canvas_h=480)
        assert canvas.ndim == 3 and canvas.shape[2] == 3 and len(rects) >= 1

    # 3) Back-projection 3D cursor probe (exact optical center -> X=0, Y=0, Z=2.0)
    from kinect_turbo_capture import CX_IR, CY_IR
    wx, wy, wz = pixel_depth_to_world_xyz(CX_IR, CY_IR, 2.0, width=640, height=480)
    assert abs(wz - 2.0) < 1e-4 and abs(wx) < 1e-4 and abs(wy) < 1e-4

    # 4) Colored ASCII .PLY 3D point cloud export + PPM conversion
    ply_path = tmp_path / "studio_test.ply"
    n_verts = export_point_cloud_ply(ply_path, depth, rgb, stride=4)
    assert n_verts > 1000 and ply_path.exists()
    txt = ply_path.read_text(encoding="ascii")
    assert "ply\nformat ascii 1.0" in txt and f"element vertex {n_verts}" in txt

    ppm = bgr_to_tk_ppm(rgb[:16, :16])
    assert ppm.startswith(b"P6 16 16 255\n") and len(ppm) == len(b"P6 16 16 255\n") + 16 * 16 * 3

    # 5) 2D + 3D Studio skeleton overlay rendering (Core-20 + expressive feet/ultra edges)
    assert len(STUDIO_SKELETON_EDGES) >= 17
    j3_s = np.zeros((20, 3), dtype=np.float32)
    j3_s[:, 2] = 2.0
    j3_s[:, 1] = np.linspace(0.6, -0.8, 20, dtype=np.float32)
    j2_s = np.column_stack([np.full(20, 320.0, dtype=np.float32), np.linspace(80.0, 420.0, 20, dtype=np.float32)])
    sk = StudioSkeletonOverlay(
        joints_3d=j3_s,
        joints_2d=j2_s,
        states=tuple("VISIBLE" for _ in range(20)),
        active=True,
        torso_z=2.0,
        infer_ms=3.5,
        backend="test",
    )
    ov_im = draw_skeleton_2d_overlay(rgb, sk, mirror=False)
    assert ov_im.shape == rgb.shape and not np.array_equal(ov_im, rgb)
    c_sk, _ = compose_studio_canvas(rgb, depth, layout=STUDIO_LAYOUTS[0], skeleton=sk, canvas_w=640, canvas_h=480)
    assert c_sk.shape[2] == 3


def test_vr_headset_rgbd_overlay_all_styles() -> None:
    """Verify synthetic 3D VR HMD + controller RGB-D training overlay produces valid protrusion & IR absorption holes."""
    from kononect.vr_augment import HMD_SPECS, overlay_vr_headset_rgbd

    rgb = np.full((480, 640, 3), 140, dtype=np.uint8)
    depth = np.full((480, 640), 1.85, dtype=np.float32)
    k2d = np.zeros((17, 2), dtype=np.float32)
    kcf = np.full(17, 0.90, dtype=np.float32)
    # Upright front-facing head + shoulders + wrists
    k2d[0] = (320.0, 120.0)   # nose
    k2d[1] = (330.0, 112.0)   # l_eye
    k2d[2] = (310.0, 112.0)   # r_eye
    k2d[3] = (344.0, 115.0)   # l_ear
    k2d[4] = (296.0, 115.0)   # r_ear
    k2d[5] = (365.0, 190.0)   # l_shoulder
    k2d[6] = (275.0, 190.0)   # r_shoulder
    k2d[7] = (385.0, 260.0)   # l_elbow
    k2d[8] = (255.0, 260.0)   # r_elbow
    k2d[9] = (395.0, 320.0)   # l_wrist
    k2d[10] = (245.0, 320.0)  # r_wrist

    rng = np.random.default_rng(99)
    for style_name in HMD_SPECS:
        aug_rgb, aug_dep, meta = overlay_vr_headset_rgbd(
            rgb, depth, k2d, kcf, style=style_name, include_controllers=True, rng=rng
        )
        assert meta["applied"] is True and meta["visor_pixels"] > 300
        assert meta["controllers_drawn"] == 2
        assert aug_rgb.shape == rgb.shape and not np.array_equal(aug_rgb, rgb)
        assert aug_dep is not None and aug_dep.shape == depth.shape
        if style_name == "index":
            # Glossy black Index visor must induce measurable 830nm IR absorption holes (0.0m)
            assert meta["ir_drop_pixels"] > 200 and int(np.count_nonzero(aug_dep == 0.0)) > 200
        elif style_name == "quest3":
            # Matte white Quest 3 visor must protrude closer in front of the 1.85m face
            assert float(aug_dep[(aug_dep > 0.35) & (aug_dep < 1.82)].size) > 200


def test_sota_ik_fallback_solvers() -> None:
    """Verify Analytical Swivel-Angle 2-Bone IK, Constrained FABRIK, DLS IK, and Bilateral Capsule Anti-Collision."""
    from kononect.ik_solver import (
        apply_sota_limb_ik_fallback,
        resolve_bilateral_capsule_collisions,
        solve_2bone_swivel_ik,
        solve_constrained_fabrik,
        solve_dls_limb_ik,
    )

    # 1) Analytical 2-bone knee IK: hip at (0, 0, 2.0), ankle lifted forward/up -> knee bends strictly forward (-Z)!
    hip = np.array([0.0, 0.0, 2.0], dtype=np.float32)
    ank = np.array([0.0, -0.58, 1.85], dtype=np.float32)
    l_th, l_sh = 0.42, 0.41
    pole_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    kn, ank_c = solve_2bone_swivel_ik(hip, ank, l_th, l_sh, pole_fwd)
    assert abs(float(np.linalg.norm(kn - hip)) - l_th) < 1e-3
    assert abs(float(np.linalg.norm(ank_c - kn)) - l_sh) < 1e-3
    assert float(kn[2]) < float(hip[2])  # knee bends strictly forward toward camera (-Z), never backward!

    # 2) Constrained FABRIK with floor contact clamping (never penetrates floor_y!)
    kn_f, ank_f = solve_constrained_fabrik(
        hip,
        np.array([0.0, -0.40, 1.95], dtype=np.float32),
        np.array([0.0, -0.90, 2.00], dtype=np.float32),
        np.array([0.0, -0.95, 1.95], dtype=np.float32),
        l_th, l_sh,
        pole_dir=pole_fwd,
        floor_y=-0.75,
        iters=5,
    )
    assert float(ank_f[1]) >= -0.751
    assert abs(float(np.linalg.norm(kn_f - hip)) - l_th) < 2e-3

    # 3) DLS Null-Space Elbow IK (singularity-free near full reach!)
    sh = np.array([0.19, 0.45, 2.0], dtype=np.float32)
    wr = np.array([0.22, 0.02, 1.80], dtype=np.float32)
    el, wr_c = solve_dls_limb_ik(sh, wr, 0.30, 0.26, pole_dir=np.array([0.5, -0.5, 0.7], dtype=np.float32))
    assert abs(float(np.linalg.norm(el - sh)) - 0.30) < 1e-3
    assert abs(float(np.linalg.norm(wr_c - el)) - 0.26) < 1e-3

    # 4) Bilateral leg-capsule anti-interpenetration pushes overlapping soft legs apart
    j3 = np.zeros((20, 3), dtype=np.float32)
    j3[11] = [-0.11, 0.0, 2.0]; j3[12] = [0.11, 0.0, 2.0]
    j3[13] = [0.0, -0.40, 1.95]; j3[14] = [0.0, -0.40, 1.95]  # collapsed knees!
    j3[15] = [0.0, -0.80, 1.98]; j3[16] = [0.0, -0.80, 1.98]
    sts = ["VISIBLE"] * 20
    sts[13] = "OCCLUDED"; sts[15] = "OCCLUDED"
    n_rep = resolve_bilateral_capsule_collisions(j3, sts, min_leg_clearance_m=0.08)
    assert n_rep >= 1 and float(np.linalg.norm(j3[13] - j3[14])) > 0.02

    # 5) Full apply_sota_limb_ik_fallback solves hidden knee when ankle is visible
    j3[5] = [-0.19, 0.48, 2.0]; j3[6] = [0.19, 0.48, 2.0]
    j3[7] = [-0.22, 0.18, 2.0]; j3[8] = [0.22, 0.18, 2.0]
    j3[9] = [-0.20, -0.05, 1.9]; j3[10] = [0.20, -0.05, 1.9]
    sts[13] = "OCCLUDED"; sts[15] = "VISIBLE"
    j3[15] = [-0.10, -0.60, 1.85]
    cf = np.full(20, 0.85, dtype=np.float32)
    cf[13] = 0.15
    bl = np.array([0.24, 0.25, 0.19, 0.19, 0.19, 0.30, 0.30, 0.26, 0.26, 0.11, 0.11, 0.42, 0.42, 0.41, 0.41, 0.05, 0.05, 0.08, 0.08], dtype=np.float32)
    rep = apply_sota_limb_ik_fallback(
        j3, sts, cf, bl,
        torso_right=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        torso_up=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        torso_fwd=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        leg_right=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        pelv_up=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        leg_fwd=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        floor_y=-0.85,
    )
    assert rep.knees_solved >= 1


def _render_synthetic_person_depth(
    yaw_rad: float = 0.0,
    z_m: float = 2.0,
    height_m: float = 1.72,
    floor_y: float = -0.88,
    flip_depth_x: bool = False,
) -> np.ndarray:
    """Render a clean synthetic standing 3D human silhouette depth map (480x640, float32) at arbitrary yaw."""
    from kononect.silhouette_skeleton import DepthCameraIntrinsics, _get_ray_tables

    h, w = 480, 640
    intr = DepthCameraIntrinsics.kinect_ir_vga(dcol=0, flip_depth_x=flip_depth_x)
    x_ray, y_ray = _get_ray_tables(intr)
    dep = np.full((h, w), 3.9, dtype=np.float32)

    # Background floor plane: y_w = y_ray * z - ty <= floor_y => z = (floor_y + ty) / y_ray for y_ray < 0
    ty = float(intr.t_ir_to_rgb[1])
    floor_mask = y_ray < -0.10
    z_fl = np.where(floor_mask, (floor_y + ty) / np.minimum(y_ray, -1e-4), 9.0)
    z_fl_2d = np.broadcast_to(z_fl[:, None], (h, w))
    use_fl = (z_fl_2d > 0.6) & (z_fl_2d < dep)
    dep[use_fl] = z_fl_2d[use_fl].astype(np.float32)

    # Standing elliptical body parts spanning [floor_y, floor_y + height_m]
    c_y, s_y = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    rx_body = 0.19 * abs(c_y) + 0.12 * abs(s_y)
    rz_body = 0.12 * abs(c_y) + 0.19 * abs(s_y)
    xw = x_ray[None, :] * z_m + (float(intr.t_ir_to_rgb[0]) * (-1.0 if flip_depth_x else 1.0))
    yw = y_ray[:, None] * z_m - ty
    h_frac = (yw - floor_y) / max(height_m, 0.5)

    # Torso (0.48..0.84), head (0.85..1.00), two legs (0.02..0.49)
    torso = (h_frac >= 0.48) & (h_frac <= 0.84) & (np.abs(xw) <= rx_body)
    head = (h_frac >= 0.84) & (h_frac <= 1.00) & (np.abs(xw) <= 0.095)
    leg_off = 0.095 * abs(c_y)
    leg_r = 0.070
    legs = (h_frac >= 0.02) & (h_frac <= 0.49) & (
        (np.abs(xw - leg_off) <= leg_r) | (np.abs(xw + leg_off) <= leg_r)
    )
    body = torso | head | legs
    # Subtle convex surface depth profile
    dx_norm = np.clip(xw / max(rx_body, 0.08), -1.0, 1.0)
    z_surf = np.broadcast_to(
        (z_m - rz_body * np.sqrt(np.maximum(0.0, 1.0 - 0.65 * dx_norm * dx_norm))).astype(np.float32),
        (h, w),
    )
    dep[body] = np.minimum(dep[body], z_surf[body])
    return dep


def test_silhouette_skeleton_exports_and_turnaround_calibration(tmp_path: Path) -> None:
    """Verify top-level silhouette_skeleton exports, JSON round-trip, TurnaroundBodyCalibrator & refinement."""
    import warnings

    for sym in (
        "BodyCalibrationProfile",
        "DepthBackgroundModel",
        "DepthCameraIntrinsics",
        "FloorPlane",
        "SilhouetteRefinementReport",
        "SilhouetteSkeletonEstimate",
        "SilhouetteSkeletonResult",
        "TurnaroundBodyCalibrator",
        "TurnaroundProgress",
        "estimate_skeleton_from_depth_silhouette",
        "refine_joints_with_silhouette_volume",
        "warmup_silhouette_jit",
    ):
        assert hasattr(kononect, sym), f"Missing top-level export kononect.{sym}"
    assert kononect.SilhouetteSkeletonResult is kononect.SilhouetteSkeletonEstimate

    # 1) BodyCalibrationProfile JSON round-trip
    prof0 = kononect.BodyCalibrationProfile.default_profile()
    prof0.height_m = 1.78
    prof0.calibration_quality = 0.88
    prof0.sectors_covered = 10
    prof0.frames_used = 36
    cal_p = prof0.save(tmp_path / "body_calibration.json")
    assert cal_p.is_file()
    prof1 = kononect.BodyCalibrationProfile.load(cal_p)
    assert abs(prof1.height_m - 1.78) < 1e-4
    assert abs(prof1.calibration_quality - 0.88) < 1e-4
    assert prof1.sectors_covered == 10 and prof1.frames_used == 36
    assert len(prof1.joint_surface_radius_m) == 17 and len(prof1.bone_lengths_m) == 19

    # 2) TurnaroundBodyCalibrator + depth-only skeleton + volumetric refinement under -W error::RuntimeWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cal = kononect.TurnaroundBodyCalibrator(use_motion_lock=False)
        for deg in range(0, 360, 15):
            dep = _render_synthetic_person_depth(yaw_rad=float(np.deg2rad(deg)), z_m=2.65, height_m=1.72, floor_y=-0.90)
            prog = cal.update(dep)
            assert len(prog.sector_counts) == 12
        prof_turn = cal.finalize()
        assert prof_turn.frames_used >= 1 and 1.35 <= prof_turn.height_m <= 2.15

        dep_front = _render_synthetic_person_depth(yaw_rad=0.0, z_m=2.65, height_m=1.72, floor_y=-0.90)
        est = kononect.estimate_skeleton_from_depth_silhouette(dep_front, profile=prof_turn)
        assert est.active is True and est.joints_3d.shape == (20, 3) and np.all(np.isfinite(est.joints_3d))
        assert 2.25 <= est.torso_z <= 3.05

        conf = np.full(20, 0.85, dtype=np.float32)
        pts_ref, rep = kononect.refine_joints_with_silhouette_volume(
            est.joints_3d.copy(), conf, dep_front, profile=prof_turn,
        )
        assert pts_ref.shape == (20, 3) and np.all(np.isfinite(pts_ref)) and rep.max_shift_m >= 0.0


def test_tracker_body_calibration_gates_and_near_mode_parity(tmp_path: Path) -> None:
    """Verify calibration safety gates (>=0.80 bones, clean None reset, atomic NaN rejection) & Near Mode parity."""
    import inspect
    import warnings
    from kinect_turbo_capture import rgb_pixel_to_3d, rgb_to_depth_pixel
    from kononect.silhouette_skeleton import BodyCalibrationProfile, world_xyz_to_depth_pixel
    from kononect.tracker import BodyTracker
    from occlusion_tracker_3d import (
        _BONE_DEF,
        _BONE_HI_ARR,
        _BONE_LO_ARR,
        _SURF_RAD_ARR,
        MultiPersonTracker3D,
        OcclusionAwareTracker3D,
    )
    from pose_estimator_dml import Pose2DResult

    # 1) Shared BodyTracker contract signatures
    bt_sig = inspect.signature(BodyTracker.__init__).parameters
    for arg in ("body_calibration", "use_silhouette_refinement", "use_silhouette_dark_fallback"):
        assert arg in bt_sig, f"Missing BodyTracker.__init__ param {arg}"
    assert callable(getattr(BodyTracker, "set_body_calibration", None))

    trk = OcclusionAwareTracker3D(use_st_occnet=False, use_chrono_gpu=False)
    mtrk = MultiPersonTracker3D(use_st_occnet=False, use_chrono_gpu=False)

    # 2) qual < 0.80 updates surface radii ONLY, never seeds bone_lengths
    p_low = BodyCalibrationProfile.default_profile()
    p_low.calibration_quality = 0.79
    p_low.joint_surface_radius_m = np.array([float(r) + 0.02 for r in _SURF_RAD_ARR[:17]], dtype=np.float32)
    p_low.bone_lengths_m = np.array([float(b) * 1.15 for b in _BONE_DEF], dtype=np.float32)
    assert trk.set_body_calibration(p_low) is True
    assert np.allclose(trk._surf_rad_arr, np.clip(p_low.joint_surface_radius_m, 0.015, 0.22))
    assert np.allclose(trk.bone_lengths, _BONE_DEF)

    # 3) qual >= 0.80 seeds bone_lengths (clipped to BONE_ABS_BOUNDS) & bone_samples, then clear(None) resets ALL!
    p_hi = BodyCalibrationProfile.default_profile()
    p_hi.calibration_quality = 0.86
    p_hi.floor_y = -0.92
    p_hi.bone_lengths_m = np.array([float(b) * 1.12 for b in _BONE_DEF], dtype=np.float32)
    hi_path = p_hi.save(tmp_path / "hi_calib.json")
    assert trk.set_body_calibration(hi_path) is True
    assert mtrk.set_body_calibration(hi_path) is True
    expected_bl = np.clip(np.asarray(p_hi.bone_lengths_m, dtype=np.float32), _BONE_LO_ARR, _BONE_HI_ARR)
    assert np.allclose(trk.bone_lengths, expected_bl, atol=1e-5)
    assert int(np.min(trk.bone_samples)) >= 40 and trk.floor_y == -0.92

    # Swapping high -> low resets calibration-seeded bones back to _BONE_DEF
    assert trk.set_body_calibration(p_low) is True
    assert np.allclose(trk.bone_lengths, _BONE_DEF, atol=1e-6) and int(np.max(trk.bone_samples)) == 0

    # Re-load high, then clear with None -> full reset (bones, samples, radii, floor, sil_delta)
    assert trk.set_body_calibration(p_hi) is True
    assert trk.set_body_calibration(None) is True and mtrk.set_body_calibration(None) is True
    assert trk.body_calibration is None and mtrk.body_calibration is None
    assert np.allclose(trk._surf_rad_arr, _SURF_RAD_ARR, atol=1e-6)
    assert np.allclose(trk.bone_lengths, _BONE_DEF, atol=1e-6)
    assert int(np.max(trk.bone_samples)) == 0 and trk.floor_y is None and trk._sil_delta_active is False

    # 4) Atomic rejection of hostile profiles (NaN radius, negative/zero bone, missing/corrupt JSON)
    assert trk.set_body_calibration(p_hi) is True
    snap_r = trk._surf_rad_arr.copy()
    snap_b = trk.bone_lengths.copy()

    p_nan = BodyCalibrationProfile.default_profile()
    p_nan.calibration_quality = 0.95
    bad_r = np.array(_SURF_RAD_ARR[:17], dtype=np.float32); bad_r[5] = np.nan
    p_nan.joint_surface_radius_m = bad_r
    assert trk.set_body_calibration(p_nan) is False and mtrk.set_body_calibration(p_nan) is False

    p_neg = BodyCalibrationProfile.default_profile()
    p_neg.calibration_quality = 0.95
    bad_b = np.array(_BONE_DEF, dtype=np.float32); bad_b[0] = -1.5
    p_neg.bone_lengths_m = bad_b
    assert trk.set_body_calibration(p_neg) is False

    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    assert trk.set_body_calibration(bad_json) is False
    assert trk.set_body_calibration(tmp_path / "missing.json") is False
    assert np.allclose(trk._surf_rad_arr, snap_r) and np.allclose(trk.bone_lengths, snap_b)

    # 5) Mirrored Optical Near Mode (dcol=0, 32, 48) stereo projection parity (< 0.15 px)
    for dcol in (0, 32, 48):
        intr_m = trk._make_sil_intrinsics(dcol)
        for z in (1.2, 1.8, 2.8):
            for u in (140.0, 260.0, 320.0, 480.0):
                ud_ref, vd_ref = rgb_to_depth_pixel(u, 240.0, z, dcol, flip_depth_x=True, w=640)
                pt = rgb_pixel_to_3d(u, 240.0, z)
                ud_sil, vd_sil = world_xyz_to_depth_pixel(pt, intr_m)
                assert abs(ud_sil - ud_ref) < 0.15, f"dcol={dcol} z={z} u={u}: du={ud_sil - ud_ref}"
                assert abs(vd_sil - vd_ref) < 0.15, f"dcol={dcol} z={z} u={u}: dv={vd_sil - vd_ref}"

    # 6) 0-lux depth-only dark fallback + hostile depth resilience under -W error::RuntimeWarning
    empty_pose = Pose2DResult(
        kpts_xy=np.zeros((17, 2), dtype=np.float32),
        kpts_conf=np.zeros(17, dtype=np.float32),
        yolo_conf=np.zeros(17, dtype=np.float32),
        rtm_conf=np.zeros(17, dtype=np.float32),
        kpts_sigma=np.ones(17, dtype=np.float32),
        bbox_xyxy=None,
        yolo_bbox=None,
        person_score=0.0,
        used_detector=True,
        infer_ms=1.0,
    )
    trk_dark = OcclusionAwareTracker3D(use_st_occnet=False, use_chrono_gpu=False, flip_depth_x=False)
    dep_person = _render_synthetic_person_depth(yaw_rad=0.0, z_m=2.0, height_m=1.72, flip_depth_x=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trk_dark.ingest_measurement(empty_pose, dep_person, 0, 10.0)
        assert trk_dark.active is True and trk_dark._dark_fallback_active is True
        fr = trk_dark.predict_at_120hz(10.01)
        assert fr.active is True and np.all(np.isfinite(fr.joints_3d))

        for bad_dep in (
            np.zeros((480, 640), dtype=np.float32),
            np.full((480, 640), np.nan, dtype=np.float32),
            np.full((480, 640), np.inf, dtype=np.float32),
        ):
            trk_dark.ingest_measurement(empty_pose, bad_dep, 0, 10.2)
            fr_b = trk_dark.predict_at_120hz(10.21)
            assert np.all(np.isfinite(fr_b.joints_3d))


def test_studio_360_calibration_overlay_and_helpers(tmp_path: Path) -> None:
    """Verify Studio 12-sector calibration HUD overlay (incl. NaN guards), JSON quality gate & tracker hot-reload."""
    import warnings
    from kononect.silhouette_skeleton import BodyCalibrationProfile
    from kononect.studio import (
        STUDIO_LAYOUTS,
        StudioCalibrationOverlay,
        _apply_tracker_calibration,
        _inspect_calibration_file,
        compose_studio_canvas,
        draw_calibration_overlay,
    )

    rgb = np.full((240, 320, 3), 75, dtype=np.uint8)
    dep = np.full((240, 320), 1.9, dtype=np.float32)
    ov = StudioCalibrationOverlay(
        active=True,
        sector_counts=(3, 2, 1, 0, 2, 2, 0, 0, 2, 1, 0, 0),
        min_frames_per_sector=2,
        sectors_covered=5,
        total_sectors=12,
        current_sector=2,
        yaw_deg=72.5,
        progress_pct=41.7,
        ready_to_finalize=False,
        guidance="Turn slowly °·✓",
        estimated_height_m=1.74,
        frames_used=13,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for lay in STUDIO_LAYOUTS:
            for mir in (False, True):
                out, _ = compose_studio_canvas(rgb, dep, layout=lay, mirror=mir, calibration=ov, canvas_w=511, canvas_h=353)
                assert out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8

        # Hostile non-finite overlay fields must NEVER raise ValueError or RuntimeWarning
        ov_nan = StudioCalibrationOverlay(
            active=True,
            yaw_deg=float("nan"),
            progress_pct=float("nan"),
            estimated_height_m=float("inf"),
            current_sector=1,
        )
        drawn = draw_calibration_overlay(rgb, ov_nan, in_place=False)
        assert drawn.shape == rgb.shape and not np.array_equal(drawn, rgb)

    # Pure-JSON auto-load quality gate (>= 0.70) & tracker apply/clear helper
    p_lo = BodyCalibrationProfile.default_profile()
    p_lo.calibration_quality = 0.65
    p_lo.height_m = 1.70
    lo_path = p_lo.save(tmp_path / "lo.json")

    p_hi = BodyCalibrationProfile.default_profile()
    p_hi.calibration_quality = 0.85
    p_hi.height_m = 1.76
    hi_path = p_hi.save(tmp_path / "hi.json")

    meta_lo = _inspect_calibration_file(lo_path)
    meta_hi = _inspect_calibration_file(hi_path)
    assert meta_lo is not None and meta_lo["autoload_ok"] is False
    assert meta_hi is not None and meta_hi["autoload_ok"] is True
    assert _inspect_calibration_file(tmp_path / "nope.json") is None

    class _FakeTracker:
        def __init__(self) -> None:
            self.last = "UNSET"

        def set_body_calibration(self, val: object) -> bool:
            self.last = val
            return val is not None

    ft = _FakeTracker()
    assert _apply_tracker_calibration(ft, lo_path, min_quality=0.70) is False
    assert _apply_tracker_calibration(ft, hi_path, min_quality=0.70) is True and ft.last == hi_path
    assert _apply_tracker_calibration(ft, None) is False and ft.last is None

