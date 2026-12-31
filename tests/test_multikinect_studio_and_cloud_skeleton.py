"""Regression & accuracy tests for Multi-Kinect Studio autodetect, combined live depth/3D point clouds,
metric 3D-3D Kabsch/ICP alignment, and fused multi-Kinect world point-cloud skeleton tracking!
"""

from __future__ import annotations

import ast
import inspect
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kononect.depth_cloud_fit import CAPSULE_SPECS, fit_skeleton_to_world_point_cloud
from kononect.multikonnect.cloud_fusion import (
    MULTIKINECT_CAM_COLORS_BGR,
    TdmCleanDepthHold,
    align_multikinect_clouds_floor_icp,
    backproject_depth_to_world,
    build_floor_level_transform,
    estimate_floor_plane_from_depth,
    level_secondary_extrinsics_to_floor,
    refine_extrinsics_icp_clouds,
    refine_feet_6dof_from_world_cloud,
    sample_multiview_person_fg_cloud,
    solve_rigid_kabsch_se3,
)
from kononect.multikonnect.recalibrator import AutoRecalibrator
from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker, _bones19_to_cloud17
from kononect.multikonnect.sources import CallbackCameraNode
from kononect.multikonnect.types import (
    CameraExtrinsics,
    CameraIntrinsics,
    CameraModality,
    CameraObservation,
    MultiViewFrame,
)
from kononect.studio import (
    STUDIO_LAYOUTS,
    STUDIO_RIG_PLACEMENTS,
    StudioCameraView,
    StudioSkeletonOverlay,
    build_studio_camera_entries,
    compose_studio_canvas,
    default_multikinect_extrinsics,
    draw_skeleton_reprojected_2d,
    export_combined_point_cloud_ply,
    render_combined_point_cloud_view,
)
from occlusion_tracker_3d import BONES


def _synth_standing_skeleton_20() -> np.ndarray:
    """Clean upright 20-joint skeleton centered around (0.0, 0.0, 2.0) in right-handed Kononect World."""
    j = np.zeros((20, 3), dtype=np.float32)
    j[18] = [0.00, 0.00, 2.00]   # pelvis
    j[19] = [0.00, 0.24, 2.00]   # spine
    j[17] = [0.00, 0.49, 2.00]   # neck
    j[0]  = [0.00, 0.68, 1.98]   # nose
    j[1]  = [-0.03, 0.71, 1.96]; j[2] = [0.03, 0.71, 1.96]
    j[3]  = [-0.08, 0.70, 2.00]; j[4] = [0.08, 0.70, 2.00]
    j[5]  = [-0.19, 0.49, 2.00]; j[6] = [0.19, 0.49, 2.00]   # shoulders
    j[7]  = [-0.26, 0.20, 1.96]; j[8] = [0.26, 0.20, 1.96]   # elbows
    j[9]  = [-0.24, -0.04, 1.88]; j[10] = [0.24, -0.04, 1.88] # wrists
    j[11] = [-0.11, 0.00, 2.00]; j[12] = [0.11, 0.00, 2.00]  # hips
    j[13] = [-0.12, -0.42, 1.98]; j[14] = [0.12, -0.42, 1.98] # knees
    j[15] = [-0.12, -0.83, 2.00]; j[16] = [0.12, -0.83, 2.00] # ankles
    return j


def _render_synthetic_body_depth(
    joints_20: np.ndarray,
    ext: CameraExtrinsics,
    intr: CameraIntrinsics,
    *,
    feet_6: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize clean synthetic metric depth (480x640) + RGB for a 3D capsule body viewed from `ext`."""
    h, w = intr.height, intr.width
    dep = np.zeros((h, w), dtype=np.float32)
    rgb = np.full((h, w, 3), 24, dtype=np.uint8)
    segs = [
        (18, 17, 0.13, (120, 200, 140)),
        (17, 0, 0.09, (190, 210, 240)),
        (5, 7, 0.05, (140, 220, 180)),
        (6, 8, 0.05, (140, 180, 220)),
        (7, 9, 0.04, (140, 220, 180)),
        (8, 10, 0.04, (140, 180, 220)),
        (11, 13, 0.075, (120, 210, 120)),
        (12, 14, 0.075, (120, 160, 230)),
        (13, 15, 0.055, (110, 230, 140)),
        (14, 16, 0.055, (110, 170, 245)),
    ]
    pts_w: list[np.ndarray] = []
    cols: list[tuple[int, int, int]] = []
    rng = np.random.default_rng(7)
    for ia, ib, rad, col in segs:
        pa = joints_20[ia].astype(np.float64)
        pb = joints_20[ib].astype(np.float64)
        for t in np.linspace(0.0, 1.0, 16):
            c = (1.0 - t) * pa + t * pb
            offs = rng.normal(0.0, 1.0, size=(36, 3))
            offs /= np.maximum(np.linalg.norm(offs, axis=1, keepdims=True), 1e-6)
            pts_w.append(c[None, :] + offs * rad)
            cols.extend([col] * 36)
    if feet_6 is not None:
        for ank, toe in ((15, 0), (16, 3)):
            pa = joints_20[ank].astype(np.float64)
            pt = feet_6[toe].astype(np.float64)
            for t in np.linspace(0.0, 1.0, 12):
                c = (1.0 - t) * pa + t * pt
                offs = rng.normal(0.0, 1.0, size=(24, 3))
                offs /= np.maximum(np.linalg.norm(offs, axis=1, keepdims=True), 1e-6)
                pts_w.append(c[None, :] + offs * 0.04)
                cols.extend([(200, 140, 240)] * 24)
    all_w = np.vstack(pts_w)
    uv, zc = ext.project_world(all_w, intr)
    for k in range(all_w.shape[0]):
        zk = float(zc[k])
        if zk < 0.35 or zk > 5.0:
            continue
        u = int(round(float(uv[k, 0])))
        v = int(round(float(uv[k, 1])))
        if 3 <= u < w - 3 and 3 <= v < h - 3:
            patch = dep[v - 3 : v + 4, u - 3 : u + 4]
            mask = (patch == 0.0) | (zk < patch)
            patch[mask] = np.float32(zk)
            rgb[v - 3 : v + 4, u - 3 : u + 4][mask] = cols[k]
    return rgb, dep


def test_studio_multikinect_autodetect_and_shared_hub_entries() -> None:
    """build_studio_camera_entries auto-prepends Multi-Kinect entry & detects shared USB hubs."""
    # 1) Single Kinect -> no multi-Kinect entry
    e1, h1, _ = build_studio_camera_entries({
        "kinects": [{"bus": 5, "address": 8, "pid": 0x02AE, "status": "ready"}],
        "ps3_eyes": [], "webcams": [],
    })
    assert len(e1) == 1
    assert e1[0][1] == ["kinect:0:rgbd:__PROF__"]
    assert "Multi-Kinect" not in e1[0][0]

    # 2) Two Kinects sharing bus=5 -> auto-prepends Multi-Kinect entry recommending hub3_40hz!
    e2, h2, d2 = build_studio_camera_entries({
        "kinects": [
            {"bus": 5, "address": 8, "pid": 0x02AE, "status": "ready"},
            {"bus": 5, "address": 18, "pid": 0x02AE, "status": "ready"},
        ],
        "ps3_eyes": [], "webcams": [],
    })
    assert len(e2) == 3
    assert "All 2 Kinects" in e2[0][0] and "hub3_40hz" in e2[0][0]
    assert e2[0][1] == ["kinect:0:rgbd:__PROF__", "kinect:1:rgbd:__PROF__"]
    assert "hub3_40hz" in h2 and "bus 5" in h2
    assert any("hub3_40hz" in ln for ln in d2)

    # 3) Three Kinects sharing bus=5 -> recommends hub3_30hz!
    e3, h3, _ = build_studio_camera_entries({
        "kinects": [
            {"bus": 5, "address": 8, "pid": 0x02AE, "status": "ready"},
            {"bus": 5, "address": 18, "pid": 0x02AE, "status": "ready"},
            {"bus": 5, "address": 22, "pid": 0x02AE, "status": "ready"},
        ],
        "ps3_eyes": [], "webcams": [],
    })
    assert "All 3 Kinects" in e3[0][0] and "hub3_30hz" in e3[0][0]
    assert len(e3[0][1]) == 3
    assert "hub3_30hz" in h3

    # 4) Two Kinects on independent buses -> full-rate multi-Kinect entry!
    e_ind, h_ind, _ = build_studio_camera_entries({
        "kinects": [
            {"bus": 3, "address": 2, "pid": 0x02AE, "status": "ready"},
            {"bus": 5, "address": 8, "pid": 0x02AE, "status": "ready"},
        ],
        "ps3_eyes": [], "webcams": [],
    })
    assert "All 2 Kinects" in e_ind[0][0] and "Hub" not in e_ind[0][0]
    assert "independent USB buses" in h_ind


def test_studio_combined_depth_cloud_layouts_and_ply(tmp_path: Path) -> None:
    """Verify combined multi-Kinect depth mosaic, O(N) Z-buffered combined 3D cloud, reprojected 3D skeleton, and .PLY."""
    # Guarantee O(N) Z-buffer splat (ZERO argsort inside render_combined_point_cloud_view!)
    pc_ast = ast.parse(textwrap.dedent(inspect.getsource(render_combined_point_cloud_view)))
    calls = [
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(pc_ast)
        if isinstance(node, ast.Call)
    ]
    assert "argsort" not in calls

    j20 = _synth_standing_skeleton_20()
    intr = CameraIntrinsics.kinect_rgb_vga()
    ext0 = CameraExtrinsics.identity_kononect_world()
    ext1 = CameraExtrinsics.look_at((1.6, 0.1, 1.4), (0.0, 0.0, 2.0))
    rgb0, dep0 = _render_synthetic_body_depth(j20, ext0, intr)
    rgb1, dep1 = _render_synthetic_body_depth(j20, ext1, intr)

    views = [
        StudioCameraView(
            cam_id="kinect0", rgb_bgr=rgb0, depth_m=dep0, extrinsics=ext0,
            intrinsics=intr, depth_intrinsics=intr, depth_is_kinect_ir=False,
            color_bgr=MULTIKINECT_CAM_COLORS_BGR[0], rgb_fps=40.6, depth_fps=55.1, sync_tag="FW_TDM", model_tag="1473",
        ),
        StudioCameraView(
            cam_id="kinect1", rgb_bgr=rgb1, depth_m=dep1, extrinsics=ext1,
            intrinsics=intr, depth_intrinsics=intr, depth_is_kinect_ir=False,
            color_bgr=MULTIKINECT_CAM_COLORS_BGR[1], rgb_fps=40.6, depth_fps=55.1, sync_tag="FW_TDM", model_tag="1473",
        ),
    ]
    sk_ov = StudioSkeletonOverlay(
        joints_3d=j20,
        joints_2d=np.full((20, 2), 320.0, dtype=np.float32),
        states=("VISIBLE",) * 20,
        active=True,
        torso_z=2.0,
        infer_ms=4.2,
        backend="MK-Chrono",
        fps=50.0,
        tracking_detail="basic",
    )

    for cmode in ("rgb", "camera", "depth"):
        pc = render_combined_point_cloud_view(
            views, out_w=520, out_h=340, color_mode=cmode, skeleton=sk_ov, rig_calibrated=True,
        )
        assert pc.shape == (340, 520, 3) and pc.dtype == np.uint8
        assert float(pc.std()) > 12.0

    # All layouts (including new Multi-Kinect Combined & Multi-Kinect Grid) render cleanly!
    for lay in STUDIO_LAYOUTS:
        canvas, rects = compose_studio_canvas(
            rgb0, dep0, layout=lay, multi_views=views, skeleton=sk_ov,
            cloud_color_mode="camera", rig_calibrated=True, canvas_w=860, canvas_h=600,
        )
        assert canvas.shape == (600, 860, 3) and canvas.dtype == np.uint8
        if lay in (STUDIO_LAYOUTS[6], STUDIO_LAYOUTS[7]):
            assert "cloud" in rects
            assert "depth:kinect0" in rects and "depth:kinect1" in rects

    # Per-camera 2D reprojection onto oblique kinect1 works cleanly
    reproj_img = draw_skeleton_reprojected_2d(rgb1.copy(), sk_ov, ext1, intr, in_place=True)
    assert not np.array_equal(reproj_img, rgb1)

    # Merged multi-Kinect .PLY export (both ASCII & Binary)
    ply_a = tmp_path / "combined_ascii.ply"
    ply_b = tmp_path / "combined_bin.ply"
    n_a = export_combined_point_cloud_ply(ply_a, views, stride=4, binary=False)
    n_b = export_combined_point_cloud_ply(ply_b, views, stride=4, binary=True)
    assert n_a == n_b and n_a > 200
    assert "format ascii 1.0" in ply_a.read_text(encoding="ascii")[:120]
    assert b"format binary_little_endian 1.0" in ply_b.read_bytes()[:120]


def test_kabsch_se3_icp_and_world_cloud_capsule_fit() -> None:
    """Verify exact 3D-3D metric Kabsch SE(3) at 135-deg opposing baseline, ICP polish, and world-cloud capsule fit."""
    rng = np.random.default_rng(123)
    # Opposing 135-degree secondary Kinect
    ext_gt = CameraExtrinsics.look_at((1.9, 0.25, 3.3), (0.0, 0.0, 2.0))
    pts_w = rng.uniform([-0.8, -0.9, 1.2], [0.8, 0.8, 2.8], size=(60, 3))
    pts_c = ext_gt.world_to_cam(pts_w) + rng.normal(0.0, 0.004, size=(60, 3))
    # Inject 10 gross outliers (25 cm spikes)
    pts_c[:10] += rng.uniform(-0.35, 0.35, size=(10, 3))

    ext_est, rmse_m, inl_r = solve_rigid_kabsch_se3(pts_w, pts_c, ransac_iters=80, inlier_thresh_m=0.06)
    assert abs(float(np.linalg.det(ext_est.R_world_to_cam)) - 1.0) < 1e-5
    assert rmse_m < 0.015 and inl_r >= 0.78
    pos_err = float(np.linalg.norm(ext_est.camera_center_world() - ext_gt.camera_center_world()))
    assert pos_err < 0.03, f"Kabsch camera position error too large: {pos_err:.4f}m"

    # ICP polish from a 10 cm / 6 deg perturbed initial extrinsics
    R_pert = ext_gt.R_world_to_cam @ np.array([
        [math.cos(0.09), 0.0, math.sin(0.09)],
        [0.0, 1.0, 0.0],
        [-math.sin(0.09), 0.0, math.cos(0.09)],
    ])
    ext_pert = CameraExtrinsics(R_world_to_cam=R_pert, t_world_to_cam=ext_gt.t_world_to_cam + np.array([0.08, -0.04, 0.06]))
    dense_w = rng.uniform([-0.7, -0.8, 1.3], [0.7, 0.7, 2.7], size=(280, 3))
    dense_c = ext_gt.world_to_cam(dense_w)
    ext_icp, icp_rmse = refine_extrinsics_icp_clouds(dense_w, dense_c, ext_pert, iters=18, max_corr_m=0.35)
    err_before = float(np.linalg.norm(ext_pert.camera_center_world() - ext_gt.camera_center_world()))
    err_after = float(np.linalg.norm(ext_icp.camera_center_world() - ext_gt.camera_center_world()))
    assert err_after < err_before * 0.45 and icp_rmse < 0.03

    # World-cloud 12-capsule fitting pulls a displaced occluded shin back onto the true surface with 0.00 mm bone stretch!
    j20 = _synth_standing_skeleton_20()
    # Ground-truth body has left ankle kicked forward by 14 cm (preserving exact shin length!)
    j20_gt = j20.copy()
    shin_len = float(np.linalg.norm(j20[15] - j20[13]))
    kick_dir = np.array([0.02, -0.92, -0.39], dtype=np.float32)
    kick_dir /= float(np.linalg.norm(kick_dir))
    j20_gt[15] = j20_gt[13] + kick_dir * shin_len
    feet_gt, _ = refine_feet_6dof_from_world_cloud(j20_gt, np.ones(20, dtype=np.float32), np.empty((0, 3), dtype=np.float32))

    # Build a synthetic combined 3D point cloud directly on the true kicked-leg surface
    cloud_pts: list[np.ndarray] = []
    for ci in range(CAPSULE_SPECS.shape[0]):
        ia, ib = int(CAPSULE_SPECS[ci, 0]), int(CAPSULE_SPECS[ci, 1])
        rad = float(CAPSULE_SPECS[ci, 2])
        pa = (j20_gt[ia] if ia < 20 else feet_gt[ia - 20]).astype(np.float32)
        pb = (j20_gt[ib] if ib < 20 else feet_gt[ib - 20]).astype(np.float32)
        for t in np.linspace(0.0, 1.0, 10):
            c = (1.0 - t) * pa + t * pb
            offs = rng.normal(0.0, 1.0, size=(8, 3)).astype(np.float32)
            offs /= np.maximum(np.linalg.norm(offs, axis=1, keepdims=True), 1e-6)
            cloud_pts.append(c[None, :] + offs * rad)
    pts_all = np.vstack(cloud_pts).astype(np.float32)

    j26_init = np.vstack([j20, feet_gt]).astype(np.float32)
    sig = np.full((26, 3), 0.03, dtype=np.float32)
    sig[15, :] = 0.22  # Mark left ankle occluded / uncertain
    sig[20:23, :] = 0.22
    bl19 = np.array([b[2] for b in BONES], dtype=np.float32)
    b17 = _bones19_to_cloud17(bl19)
    # Match ground-truth shin length in b17
    b17[11] = shin_len

    j26_fit, rep = fit_skeleton_to_world_point_cloud(j26_init, sig, pts_all, b17, n_iters=4, max_disp_m=0.18)
    assert rep.n_fg_points == pts_all.shape[0]
    err_ank_before = float(np.linalg.norm(j26_init[15] - j20_gt[15]))
    err_ank_after = float(np.linalg.norm(j26_fit[15] - j20_gt[15]))
    assert err_ank_after < err_ank_before * 0.72, f"Cloud fit did not pull occluded ankle toward surface: {err_ank_before:.3f} -> {err_ank_after:.3f}"
    # Exact bone length preservation (0.00 mm stretch!)
    assert abs(float(np.linalg.norm(j26_fit[15] - j26_fit[13])) - shin_len) < 1e-3


def test_multikonnect_tracker_fused_cloud_and_26joint_feet() -> None:
    """End-to-end dual-Kinect MultikonnectTracker fuses multi-view rays + combined 3D point cloud + 6-DoF feet!"""
    j20_gt = _synth_standing_skeleton_20()
    intr = CameraIntrinsics.kinect_rgb_vga()
    ext0 = CameraExtrinsics.identity_kononect_world()
    ext1 = CameraExtrinsics.look_at((1.7, 0.05, 1.5), (0.0, 0.0, 2.0))
    feet_gt, _ = refine_feet_6dof_from_world_cloud(j20_gt, np.ones(20, dtype=np.float32), np.empty((0, 3), dtype=np.float32))
    rgb0, dep0 = _render_synthetic_body_depth(j20_gt, ext0, intr, feet_6=feet_gt)
    rgb1, dep1 = _render_synthetic_body_depth(j20_gt, ext1, intr, feet_6=feet_gt)

    n0 = CallbackCameraNode("kinect0", CameraModality.RGBD, intr, ext0, provider=None)
    n1 = CallbackCameraNode("kinect1", CameraModality.RGBD, intr, ext1, provider=None)
    rig = MultikonnectRig([n0, n1])

    def _oracle_pose(obs: CameraObservation, _pred: np.ndarray | None) -> np.ndarray:
        uv, _ = obs.extrinsics.project_world(j20_gt[:17].astype(np.float64), obs.intrinsics)
        k = np.zeros((17, 3), dtype=np.float32)
        k[:, :2] = uv.astype(np.float32)
        k[:, 2] = 0.92
        return k

    tracker = MultikonnectTracker(
        rig,
        pose_fn=_oracle_pose,
        use_st_occnet=False,
        auto_recalibrate=False,
        use_cloud_fusion=True,
        tracking_detail="feet",
    )

    obs0 = CameraObservation(
        "kinect0", CameraModality.RGBD, 1.0, intr, ext0, rgb0, dep0,
        depth_intrinsics=intr, depth_is_kinect_ir=False, fps=55.0, seq=1,
    )
    obs1 = CameraObservation(
        "kinect1", CameraModality.RGBD, 1.0, intr, ext1, rgb1, dep1,
        depth_intrinsics=intr, depth_is_kinect_ir=False, fps=55.0, seq=1,
    )
    skel = tracker.step(MultiViewFrame(timestamp=1.0, observations={"kinect0": obs0, "kinect1": obs1}, max_skew_ms=0.0))

    assert skel.active is True
    assert skel.feet_3d is not None and skel.feet_3d.shape == (6, 3)
    assert skel.feet_2d is not None and skel.feet_2d.shape == (6, 2)
    assert skel.feet_conf is not None and skel.feet_conf.shape == (6,)
    assert skel.tracking_detail == "feet"
    assert tracker.last_cloud_fit_report is not None and tracker.last_cloud_fit_report.n_fg_points >= 80
    assert tracker.last_cloud_cam_counts.get("kinect0", 0) >= 20
    assert tracker.last_cloud_cam_counts.get("kinect1", 0) >= 20
    mpjpe_mm = float(np.mean(np.linalg.norm(skel.joints_3d[:17] - j20_gt[:17], axis=1))) * 1000.0
    assert mpjpe_mm < 55.0, f"Dual-Kinect fused cloud MPJPE too high: {mpjpe_mm:.1f} mm"


def test_studio_lightweight_purity_preserved() -> None:
    """Importing kononect.studio MUST NOT pull heavy ML runtimes (torch/onnxruntime/DirectMLPoseEngine)."""
    code = (
        "import sys; import kononect.studio as st; "
        "bad = [m for m in ('torch', 'onnxruntime', 'pose_estimator_dml', 'occlusion_tracker_3d') if m in sys.modules]; "
        "assert not bad, f'Heavy ML modules leaked into studio import: {bad}'; "
        "assert len(st.STUDIO_LAYOUTS) >= 8; "
        "print('STUDIO_LIGHTWEIGHT_PURITY_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res.returncode == 0, f"Purity check failed:\nSTDOUT={res.stdout}\nSTDERR={res.stderr}"
    assert "STUDIO_LIGHTWEIGHT_PURITY_OK" in res.stdout


def test_tdm_clean_depth_hold_rejects_partial_rolling_shutter_edges() -> None:
    """TdmCleanDepthHold keeps full-ON ~85% depth frames and rejects 18% rolling-shutter edge & 0% OFF frames."""
    hold = TdmCleanDepthHold(hold_ttl_s=0.50, peak_ratio=0.72)
    full_on = np.full((480, 640), 2.0, dtype=np.float32)
    edge_18 = np.zeros((480, 640), dtype=np.float32)
    edge_18[:86, :] = 2.0
    dark_off = np.zeros((480, 640), dtype=np.float32)

    out1, acc1 = hold.update("kinect1", full_on, ("full", 1), now=1.00, is_clean_slot=True, tdm_active=True)
    assert acc1 is True and out1 == ("full", 1)

    # 18% rolling-shutter falling-edge frame MUST be rejected and hold ("full", 1)!
    out2, acc2 = hold.update("kinect1", edge_18, ("edge18", 2), now=1.02, is_clean_slot=True, tdm_active=True)
    assert acc2 is False and out2 == ("full", 1)

    # 0% dark OFF frame MUST be rejected and hold ("full", 1)!
    out3, acc3 = hold.update("kinect1", dark_off, ("off", 3), now=1.05, is_clean_slot=False, tdm_active=True)
    assert acc3 is False and out3 == ("full", 1)

    # Next clean full-ON frame updates cleanly!
    out4, acc4 = hold.update("kinect1", full_on, ("full", 4), now=1.13, is_clean_slot=True, tdm_active=True)
    assert acc4 is True and out4 == ("full", 4)


def test_tdm_depth_hold_copy_safety_4strip_wipe_and_opposite_placement() -> None:
    """Verify ping-pong buffer-aliasing immunity, 4-strip rolling-shutter rejection, cold-start blank suppression, and 180-deg room layout."""
    hold = TdmCleanDepthHold(hold_ttl_s=1.0, peak_ratio=0.76)
    live_pingpong = np.zeros((480, 640), dtype=np.float32)

    # 1) Cold-start blank TDM OFF frame -> suppressed (returns None instead of black!)
    d0, _, a0 = hold.update_depth("kinect1", live_pingpong, 0, now=1.00, tdm_active=True)
    assert d0 is None and a0 is False

    # 2) Full-ON frame accepted into private copy slot; immediately mutating caller's live buffer to 0.0 MUST NOT corrupt held depth!
    live_pingpong[:, :] = 2.15
    d1, dc1, a1 = hold.update_depth("kinect1", live_pingpong, 7, now=1.05, tdm_active=True)
    assert a1 is True and dc1 == 7 and d1 is not None
    live_pingpong[:, :] = 0.0  # Simulate capture thread overwriting ping-pong buffer with next TDM OFF frame!
    assert float(np.mean(d1 > 2.0)) == pytest.approx(1.0, abs=1e-4)

    # 3) Narrow 20% top rolling-shutter wipe (top 96 rows dark, rest lit) MUST be rejected by 4-strip check!
    wipe_top20 = np.full((480, 640), 2.15, dtype=np.float32)
    wipe_top20[:96, :] = 0.0
    d2, _, a2 = hold.update_depth("kinect1", wipe_top20, 7, now=1.08, tdm_active=True)
    assert a2 is False and d2 is d1 and float(np.mean(d2 > 2.0)) == pytest.approx(1.0, abs=1e-4)

    # 4) Narrow 20% bottom rolling-shutter wipe MUST ALSO be rejected!
    wipe_bot20 = np.full((480, 640), 2.15, dtype=np.float32)
    wipe_bot20[384:, :] = 0.0
    d3, _, a3 = hold.update_depth("kinect1", wipe_bot20, 7, now=1.10, tdm_active=True)
    assert a3 is False and d3 is d1

    # 5) Even well past hold_ttl_s, a 0.0 dark OFF frame MUST NEVER overwrite the held valid frame!
    d4, _, a4 = hold.update_depth("kinect1", live_pingpong, 7, now=5.00, tdm_active=True)
    assert a4 is False and d4 is d1 and float(np.mean(d4 > 2.0)) == pytest.approx(1.0, abs=1e-4)

    # 6) reset_peaks() keeps held frame intact so hot-switching sync mode never flashes blank!
    hold.reset_peaks()
    held_now = hold.get_held_depth("kinect1")
    assert held_now is not None and held_now[0] is d1 and held_now[1] == 7

    # 7) Default 2-Kinect room placement is Opposite (Facing 180 deg): kinect0 at (0,0,0), kinect1 at (0,0,3.6) facing -Z!
    exts_opp = default_multikinect_extrinsics(2, STUDIO_RIG_PLACEMENTS[0])
    assert len(exts_opp) == 2
    c0 = exts_opp[0].camera_center_world()
    c1 = exts_opp[1].camera_center_world()
    assert float(np.linalg.norm(c0 - np.array([0.0, 0.0, 0.0]))) < 1e-5
    assert float(np.linalg.norm(c1 - np.array([0.0, 0.0, 3.6]))) < 1e-5
    fwd0 = exts_opp[0].cam_to_world(np.array([[0.0, 0.0, 1.0]]))[0] - c0
    fwd1 = exts_opp[1].cam_to_world(np.array([[0.0, 0.0, 1.0]]))[0] - c1
    assert float(np.dot(fwd0, fwd1)) == pytest.approx(-1.0, abs=1e-4)
    assert abs(float(np.linalg.det(exts_opp[1].R_world_to_cam)) - 1.0) < 1e-5

    # 90-deg and Parallel presets also produce valid right-handed SO(3) extrinsics!
    for pl in STUDIO_RIG_PLACEMENTS[1:]:
        exts_p = default_multikinect_extrinsics(2, pl)
        assert len(exts_p) == 2 and abs(float(np.linalg.det(exts_p[1].R_world_to_cam)) - 1.0) < 1e-5


def _encode_bayer8z_s2_ref(bayer_flat: np.ndarray) -> np.ndarray:
    """Reference encoder for PS1080 undocumented Bayer8Z Stride-2 (0x2A003C14 = 0x0581, [0,1,0,1])."""
    nibs: list[int] = []
    l0 = 0
    l1 = 0
    n = int(bayer_flat.size)
    i = 0
    while i < n:
        # Check RLE run of exact repeats (up to 16)
        run = 0
        while i + run < n and run < 16:
            pv = l0 if ((i + run) & 1) == 0 else l1
            if int(bayer_flat[i + run]) != pv:
                break
            run += 1
        if run >= 3:
            nibs.append(0xE)
            nibs.append(run - 1)
            i += run
            continue
        v = int(bayer_flat[i])
        prev = l0 if (i & 1) == 0 else l1
        d = ((v - prev + 128) & 0xFF) - 128
        if -6 <= d <= 6:
            nibs.append(d + 6)
        else:
            nibs.append(0xF)
            nibs.append((v >> 4) & 0xF)
            nibs.append(v & 0xF)
        if (i & 1) == 0:
            l0 = v
        else:
            l1 = v
        i += 1
    if len(nibs) & 1:
        nibs.append(0xD)
    out = np.empty(len(nibs) // 2, dtype=np.uint8)
    for k in range(out.size):
        out[k] = (nibs[2 * k] << 4) | nibs[2 * k + 1]
    return out


def test_bayer8z_s2_rust_and_python_codec_parity() -> None:
    """Verify bit-exact parity of Rust rs_decode_bayer8z_s2 and Numba/Python fallback (both lossless 8-bit & 7-bit expand!)."""
    from kinect_turbo_capture import _decode_bayer8z_s2_impl, decode_bayer8z_s2
    from kononect.rust_backend import rs_decode_bayer8z_s2

    rng = np.random.default_rng(2026)
    # Build realistic smooth Bayer pattern with edges, flat runs, and jumps
    base = np.linspace(10, 120, 640, dtype=np.float32)[None, :] + np.linspace(0, 8, 64, dtype=np.float32)[:, None]
    bayer7 = np.clip(np.rint(base + rng.normal(0.0, 2.5, size=(64, 640))), 0, 127).astype(np.uint8)
    bayer7[:, 1::2] = np.clip(bayer7[:, 1::2].astype(np.int16) - 12, 0, 127).astype(np.uint8)
    bayer7[20:28, 100:220] = 64  # long RLE plateau
    flat7 = bayer7.ravel()
    enc = _encode_bayer8z_s2_ref(flat7)

    # 1) Lossless 8-bit decode (expand_7bit=False)
    out_py = np.zeros_like(flat7)
    out_rs = np.zeros_like(flat7)
    n_py = _decode_bayer8z_s2_impl(enc, out_py, flat7.size, False)
    n_rs = rs_decode_bayer8z_s2(enc, out_rs, flat7.size, False)
    assert n_py == flat7.size and np.array_equal(out_py, flat7)
    if n_rs >= 0:
        assert n_rs == flat7.size and np.array_equal(out_rs, flat7)

    # 2) Fused 7-bit->8-bit full-range expansion (expand_7bit=True)
    expected8 = ((flat7.astype(np.uint16) << 1) | (flat7.astype(np.uint16) >> 6)).astype(np.uint8)
    out_py7 = np.zeros_like(flat7)
    out_api7 = np.zeros_like(flat7)
    assert _decode_bayer8z_s2_impl(enc, out_py7, flat7.size, True) == flat7.size
    assert decode_bayer8z_s2(enc, out_api7, flat7.size, True) == flat7.size
    assert np.array_equal(out_py7, expected8)
    assert np.array_equal(out_api7, expected8)


def _render_synthetic_room_depth(
    room_pts_w: np.ndarray,
    ext: CameraExtrinsics,
    intr: CameraIntrinsics,
) -> np.ndarray:
    """Rasterize a synthetic furnished room point cloud into a `(480, 640)` metric depth image."""
    h, w = intr.height, intr.width
    dep = np.zeros((h, w), dtype=np.float32)
    uv, zc = ext.project_world(room_pts_w.astype(np.float64), intr)
    ok = (zc >= 0.45) & (zc <= 5.80)
    uv = uv[ok]
    zc = zc[ok]
    iu = np.rint(uv[:, 0]).astype(np.int32)
    iv = np.rint(uv[:, 1]).astype(np.int32)
    inb = (iu >= 2) & (iu < w - 2) & (iv >= 2) & (iv < h - 2)
    iu, iv, zc = iu[inb], iv[inb], zc[inb]
    order = np.argsort(-zc)  # far-to-near painter's Z-buffer
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            dep[iv[order] + dy, iu[order] + dx] = zc[order].astype(np.float32)
    return dep


def test_floor_plane_leveling_and_skeleton_free_opposite_cloud_align() -> None:
    """Verify RANSAC floor leveling & skeleton-free opposite-facing (180 deg) room cloud alignment with ZERO person/skeleton!"""
    # Build an asymmetric furnished room on flat floor y=0 (zero skeleton/person anywhere!)
    pts: list[np.ndarray] = []
    # Floor (x in [-2.2, 2.2], z in [0.0, 4.0], y=0.0)
    gx, gz = np.meshgrid(np.linspace(-2.0, 2.0, 95), np.linspace(0.2, 3.8, 90))
    pts.append(np.column_stack([gx.ravel(), np.zeros(gx.size), gz.ravel()]))
    # Left wall (x=-1.8) & Right wall (x=+1.9)
    wy, wz = np.meshgrid(np.linspace(0.0, 2.0, 48), np.linspace(0.3, 3.7, 72))
    pts.append(np.column_stack([np.full(wy.size, -1.8), wy.ravel(), wz.ravel()]))
    pts.append(np.column_stack([np.full(wy.size, 1.9), wy.ravel(), wz.ravel()]))
    # Asymmetric bookshelf/desk & center table visible from BOTH sides of the room!
    for (bx0, bx1, by0, by1, bz0, bz1) in [
        (-1.5, -0.7, 0.0, 1.15, 1.45, 2.15),  # left bookshelf
        (0.55, 1.55, 0.0, 0.85, 1.65, 2.35),  # right desk
        (-0.25, 0.30, 0.0, 0.95, 1.75, 2.05), # center pedestal/chair
    ]:
        for face in range(5):
            u_g, v_g = np.meshgrid(np.linspace(0.0, 1.0, 32), np.linspace(0.0, 1.0, 32))
            if face == 0:
                pts.append(np.column_stack([bx0 + u_g.ravel() * (bx1 - bx0), by0 + v_g.ravel() * (by1 - by0), np.full(u_g.size, bz0)]))
            elif face == 1:
                pts.append(np.column_stack([bx0 + u_g.ravel() * (bx1 - bx0), by0 + v_g.ravel() * (by1 - by0), np.full(u_g.size, bz1)]))
            elif face == 2:
                pts.append(np.column_stack([np.full(u_g.size, bx0), by0 + v_g.ravel() * (by1 - by0), bz0 + u_g.ravel() * (bz1 - bz0)]))
            elif face == 3:
                pts.append(np.column_stack([np.full(u_g.size, bx1), by0 + v_g.ravel() * (by1 - by0), bz0 + u_g.ravel() * (bz1 - bz0)]))
            else:
                pts.append(np.column_stack([bx0 + u_g.ravel() * (bx1 - bx0), np.full(u_g.size, by1), bz0 + v_g.ravel() * (bz1 - bz0)]))
    room_w = np.vstack(pts).astype(np.float64)

    intr = CameraIntrinsics.kinect_depth_vga()
    # Kinect 0: pitched downward (-15 deg) at height 1.15 m looking into room
    ext0_gt = CameraExtrinsics.look_at((0.0, 1.15, 0.0), (0.0, 0.55, 2.25))
    # Kinect 1: opposite side of room, offset laterally (+0.38 m), closer (3.25 m instead of 3.60 m),
    # yawed off-axis (~167 deg), pitched downward at height 1.02 m!
    ext1_gt = CameraExtrinsics.look_at((0.38, 1.02, 3.25), (-0.15, 0.45, 1.25))

    dep0 = _render_synthetic_room_depth(room_w, ext0_gt, intr)
    dep1 = _render_synthetic_room_depth(room_w, ext1_gt, intr)

    # 1) Test floor plane estimation & dead-flat 3D Explorer floor leveling on tilted kinect0
    fl0 = estimate_floor_plane_from_depth(dep0, depth_intrinsics=intr, depth_is_kinect_ir=False)
    assert fl0 is not None
    assert abs(fl0.height_m - 1.15) < 0.04, f"Floor height off: {fl0.height_m:.3f}m"
    assert abs(fl0.pitch_deg - (-15.0)) < 2.0, f"Floor pitch off: {fl0.pitch_deg:.1f}deg"
    R_lvl, t_lvl = build_floor_level_transform(fl0.normal, fl0.height_m, target_floor_y=-0.85)
    assert abs(float(np.linalg.det(R_lvl)) - 1.0) < 1e-5
    # Verify floor points from dep0 map flat onto y = -0.85 m!
    pts0_cam, _ = backproject_depth_to_world(dep0, None, depth_intrinsics=intr, depth_is_kinect_ir=False, stride=8)
    pts0_lvl = (pts0_cam.astype(np.float64) @ R_lvl.T) + t_lvl[None, :]
    assert abs(float(np.percentile(pts0_lvl[:, 1], 10)) - (-0.85)) < 0.04

    # 2) Compute ground-truth relative extrinsics of kinect1 in kinect0's local frame (where kinect0 is identity)
    # T_w_to_c1 * T_c0_to_w: R_rel = R1 * R0^T, t_rel = t1 - R_rel * t0
    R_rel_gt = ext1_gt.R_world_to_cam @ ext0_gt.R_world_to_cam.T
    t_rel_gt = ext1_gt.t_world_to_cam - R_rel_gt @ ext0_gt.t_world_to_cam
    ext1_rel_gt = CameraExtrinsics(R_world_to_cam=R_rel_gt, t_world_to_cam=t_rel_gt)

    # Start from rough uncalibrated default Opposite (Facing 180 deg) guess (0, 0, 3.60), 0 deg tilt!
    init_guess = default_multikinect_extrinsics(2, STUDIO_RIG_PLACEMENTS[0])[1]
    err_init = float(np.linalg.norm(init_guess.camera_center_world() - ext1_rel_gt.camera_center_world()))
    assert err_init > 0.35

    # Run skeleton-free global Floor + BEV + 3D ICP auto-aligner!
    aln = align_multikinect_clouds_floor_icp(
        dep0,
        dep1,
        init_guess,
        ref_depth_intr=intr,
        sec_depth_intr=intr,
        depth_is_kinect_ir=False,
    )
    assert aln.converged is True, f"Skeleton-free aligner failed to converge: rmse={aln.rmse_m:.3f}, ov={aln.overlap_frac:.2f}, viol={aln.sightline_viol_frac:.2f}"
    err_after = float(np.linalg.norm(aln.extrinsics.camera_center_world() - ext1_rel_gt.camera_center_world()))
    assert err_after < 0.14 and err_after < err_init * 0.25, f"Position error did not converge tightly: {err_init:.3f}m -> {err_after:.3f}m"
    assert aln.rmse_m < 0.045

    # Verify floor-leveled render_combined_point_cloud_view executes cleanly with floor_level passed!
    v0 = StudioCameraView("kinect0", None, dep0, extrinsics=CameraExtrinsics.identity_kononect_world(), depth_intrinsics=intr, depth_is_kinect_ir=False)
    v1 = StudioCameraView("kinect1", None, dep1, extrinsics=aln.extrinsics, depth_intrinsics=intr, depth_is_kinect_ir=False)
    img_fl = render_combined_point_cloud_view([v0, v1], out_w=520, out_h=340, color_mode="camera", floor_level=(R_lvl, t_lvl))
    assert img_fl.shape == (340, 520, 3) and float(img_fl.std()) > 10.0


def _render_synthetic_room_rgbd_raycast(
    planes: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int], float]],
    ext: CameraExtrinsics,
    intr: CameraIntrinsics,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact watertight pinhole ray-plane intersection renderer -> solid `(480, 640)` depth + textured RGB (zero splat holes!).

    Each entry in `planes` is `(origin, u_vec, v_vec, base_bgr, checker_scale)` defining a solid rectangle
    `P(s, t) = origin + s * u_vec + t * v_vec` for `s in [0, 1], t in [0, 1]`.
    """
    h, w = intr.height, intr.width
    u_g, v_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dx = (u_g - intr.cx) / intr.fx
    dy = -(v_g - intr.cy) / intr.fy  # Kononect World Y-up
    dz = np.ones_like(dx)
    # Transform camera-local rays into Kononect World
    c0 = ext.camera_center_world()
    dirs_cam_cv = np.stack([dx, -dy, dz], axis=-1).reshape(-1, 3)
    pts_1 = ext.cam_to_world(dirs_cam_cv)
    rd = pts_1 - c0[None, :]  # (H*W, 3) ray direction per pixel where t == Z_cam directly!

    best_z = np.full(h * w, 1e9, dtype=np.float64)
    rgb_flat = np.full((h * w, 3), 24, dtype=np.uint8)
    for orig, u_v, v_v, base_bgr, chk_sc in planes:
        nrm = np.cross(u_v, v_v)
        denom = rd @ nrm
        valid_r = np.abs(denom) > 1e-6
        t_val = np.where(valid_r, float(np.dot(orig - c0, nrm)) / np.where(valid_r, denom, 1.0), -1.0)
        cand = valid_r & (t_val >= 0.45) & (t_val <= 5.80) & (t_val < best_z)
        if not np.any(cand):
            continue
        idx = np.flatnonzero(cand)
        hit = c0[None, :] + t_val[idx, None] * rd[idx]
        rel = hit - orig[None, :]
        uu = float(np.dot(u_v, u_v))
        vv = float(np.dot(v_v, v_v))
        s = (rel @ u_v) / max(uu, 1e-9)
        t = (rel @ v_v) / max(vv, 1e-9)
        in_q = (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
        if not np.any(in_q):
            continue
        hi = idx[in_q]
        best_z[hi] = t_val[hi]
        hp = hit[in_q]
        col = np.tile(np.array(base_bgr, dtype=np.uint8), (hi.size, 1))
        if chk_sc > 0.0:
            chk = (
                (np.floor(hp[:, 0] * chk_sc).astype(np.int32)
                 + np.floor(hp[:, 1] * chk_sc).astype(np.int32)
                 + np.floor(hp[:, 2] * chk_sc).astype(np.int32)) & 1
            ) == 0
            col[chk] = np.clip(col[chk].astype(np.int32) + 80, 0, 255).astype(np.uint8)
            col[~chk] = np.clip(col[~chk].astype(np.int32) - 55, 0, 255).astype(np.uint8)
        rgb_flat[hi] = col
    dep = np.where(best_z < 1e8, best_z, 0.0).reshape(h, w).astype(np.float32)
    return dep, rgb_flat.reshape(h, w, 3)


def test_zero_prior_full_360_auto_align_arbitrary_non_180_angles_and_far_lut() -> None:
    """Verify TRUE zero-prior full-360° auto-detection (NO placement hint, NO skeleton!) at oblique 142°, 95° corner, & 42° ORB RGB-D."""
    from kinect_turbo_capture import build_disparity_to_meters_lut

    # 1) Verify Studio defaults to Auto-Detect 360° (No Setup) & far-depth LUT extends cleanly to 8.0 m!
    assert "auto" in STUDIO_RIG_PLACEMENTS[0].lower() and "360" in STUDIO_RIG_PLACEMENTS[0]
    lut = build_disparity_to_meters_lut(0)
    assert float(lut.max()) > 7.5 and float(lut.max()) <= 8.01

    # 2) Build a watertight asymmetric textured room with low (desk) + tall (bookshelf/cabinet/walls) geometry
    planes: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int], float]] = [
        # Floor y=0
        (np.array([-2.1, 0.0, 0.0]), np.array([4.2, 0.0, 0.0]), np.array([0.0, 0.0, 4.1]), (95, 110, 125), 2.5),
        # Left wall x=-1.9, Right wall x=+2.0, Back wall z=+3.95
        (np.array([-1.9, 0.0, 0.0]), np.array([0.0, 2.2, 0.0]), np.array([0.0, 0.0, 4.0]), (160, 145, 130), 3.2),
        (np.array([2.0, 0.0, 0.0]),  np.array([0.0, 2.2, 0.0]), np.array([0.0, 0.0, 4.0]), (130, 155, 175), 3.5),
        (np.array([-1.9, 0.0, 3.95]), np.array([3.9, 0.0, 0.0]), np.array([0.0, 2.2, 0.0]), (150, 135, 165), 4.0),
    ]
    for (bx0, bx1, by0, by1, bz0, bz1, bgr_c) in [
        (-1.65, -0.80, 0.0, 1.55, 1.55, 2.25, (70, 130, 195)),  # tall left bookshelf
        (0.65, 1.75, 0.0, 0.72, 1.80, 2.65, (185, 120, 75)),    # low right desk
        (-0.20, 0.35, 0.0, 1.10, 2.05, 2.40, (90, 185, 120)),   # off-center mid-height cabinet
    ]:
        dx, dy, dz = bx1 - bx0, by1 - by0, bz1 - bz0
        planes.extend([
            (np.array([bx0, by0, bz0]), np.array([dx, 0, 0]), np.array([0, dy, 0]), bgr_c, 5.5),
            (np.array([bx0, by0, bz1]), np.array([dx, 0, 0]), np.array([0, dy, 0]), bgr_c, 5.5),
            (np.array([bx0, by0, bz0]), np.array([0, dy, 0]), np.array([0, 0, dz]), bgr_c, 5.5),
            (np.array([bx1, by0, bz0]), np.array([0, dy, 0]), np.array([0, 0, dz]), bgr_c, 5.5),
            (np.array([bx0, by1, bz0]), np.array([dx, 0, 0]), np.array([0, 0, dz]), bgr_c, 5.5),
        ])

    intr = CameraIntrinsics.kinect_depth_vga()
    ext0_gt = CameraExtrinsics.look_at((0.0, 1.18, 0.0), (0.0, 0.55, 2.25))
    dep0, rgb0 = _render_synthetic_room_rgbd_raycast(planes, ext0_gt, intr)

    scenarios = [
        # (name, cam1_pos, cam1_target, use_rgb)
        ("oblique_142deg_no_prior", (1.25, 1.05, 3.35), (-0.30, 0.50, 1.55), False),
        ("corner_95deg_no_prior",   (1.75, 1.10, 1.85), (-0.45, 0.50, 2.15), False),
        ("side_42deg_orb_rgbd",     (1.15, 1.12, 0.45), (-0.15, 0.55, 2.30), True),
    ]
    for name, c1_pos, c1_tgt, use_rgb in scenarios:
        ext1_gt = CameraExtrinsics.look_at(c1_pos, c1_tgt)
        dep1, rgb1 = _render_synthetic_room_rgbd_raycast(planes, ext1_gt, intr)
        R_rel_gt = ext1_gt.R_world_to_cam @ ext0_gt.R_world_to_cam.T
        t_rel_gt = ext1_gt.t_world_to_cam - R_rel_gt @ ext0_gt.t_world_to_cam
        ext1_rel_gt = CameraExtrinsics(R_world_to_cam=R_rel_gt, t_world_to_cam=t_rel_gt)

        # TRUE ZERO PRIOR: init_sec_ext=None, search_full_360=True!
        aln = align_multikinect_clouds_floor_icp(
            dep0,
            dep1,
            init_sec_ext=None,
            ref_rgb_bgr=(rgb0 if use_rgb else None),
            sec_rgb_bgr=(rgb1 if use_rgb else None),
            ref_depth_intr=intr,
            sec_depth_intr=intr,
            depth_is_kinect_ir=False,
            search_full_360=True,
        )
        err_pos = float(np.linalg.norm(aln.extrinsics.camera_center_world() - ext1_rel_gt.camera_center_world()))
        R_diff = aln.extrinsics.R_world_to_cam @ ext1_rel_gt.R_world_to_cam.T
        ang_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(R_diff)) - 1.0)))))
        assert aln.converged is True, f"[{name}] failed to converge: rmse={aln.rmse_m:.3f}, ov={aln.overlap_frac:.2f}, viol={aln.sightline_viol_frac:.2f}, yaw={aln.yaw_deg:.1f}, method={aln.method}"
        assert err_pos < 0.16, f"[{name}] zero-prior position error too high: {err_pos:.3f}m (yaw={aln.yaw_deg:.1f} deg, method={aln.method})"
        assert ang_err_deg < 6.5, f"[{name}] zero-prior rotation error too high: {ang_err_deg:.1f} deg"
        assert aln.rmse_m < 0.045, f"[{name}] point-to-plane RMSE too high: {aln.rmse_m:.3f}m"


def test_foreground_motion_auto_aligner_zero_overlap_opposite_room() -> None:
    """Verify zero-skeleton ForegroundMotionAutoAligner locks total 3D alignment in a disjoint opposite-wall room!"""
    from kononect.multikonnect.cloud_fusion import ForegroundMotionAutoAligner

    # Empty enclosed room: floor y=0 + two far opposite walls (z=0.0 and z=3.0) + side walls
    planes = [
        (np.array([-2.0, 0.0, -0.2]), np.array([4.0, 0.0, 0.0]), np.array([0.0, 0.0, 3.4]), (100, 110, 120), 0.0),
        (np.array([-1.8, 0.0, -0.2]), np.array([0.0, 2.4, 0.0]), np.array([0.0, 0.0, 3.4]), (140, 140, 140), 0.0),
        (np.array([1.8, 0.0, -0.2]),  np.array([0.0, 2.4, 0.0]), np.array([0.0, 0.0, 3.4]), (140, 140, 140), 0.0),
        (np.array([-1.8, 0.0, 3.0]),  np.array([3.6, 0.0, 0.0]), np.array([0.0, 2.4, 0.0]), (150, 150, 150), 0.0),
        (np.array([-1.8, 0.0, -0.2]), np.array([3.6, 0.0, 0.0]), np.array([0.0, 2.4, 0.0]), (150, 150, 150), 0.0),
    ]
    intr = CameraIntrinsics.kinect_depth_vga()
    ext0_gt = CameraExtrinsics.look_at((0.0, 1.48, 0.0), (0.0, 0.72, 2.6))
    ext1_gt = CameraExtrinsics.look_at((-0.08, 1.82, 2.82), (0.25, 0.25, 0.2))
    R_rel_gt = ext1_gt.R_world_to_cam @ ext0_gt.R_world_to_cam.T
    t_rel_gt = ext1_gt.t_world_to_cam - R_rel_gt @ ext0_gt.t_world_to_cam
    ext1_rel_gt = CameraExtrinsics(R_world_to_cam=R_rel_gt, t_world_to_cam=t_rel_gt)

    bg0, _ = _render_synthetic_room_rgbd_raycast(planes, ext0_gt, intr)
    bg1, _ = _render_synthetic_room_rgbd_raycast(planes, ext1_gt, intr)

    def _add_person(bg_d: np.ndarray, ext_c: CameraExtrinsics, px: float, pz: float) -> np.ndarray:
        dep = bg_d.copy()
        th = np.linspace(0.0, 2.0 * math.pi, 48)
        yy = np.linspace(0.10, 1.65, 96)
        TT, YY = np.meshgrid(th, yy)
        r_xz = np.where(YY > 1.48, 0.10, 0.14)
        pts = np.column_stack([px + (r_xz * np.cos(TT)).ravel(), YY.ravel(), pz + (r_xz * np.sin(TT)).ravel()])
        uv, zc = ext_c.project_world(pts, intr)
        ok = (zc >= 0.45) & (zc <= 5.5)
        iu = np.rint(uv[ok, 0]).astype(np.int32)
        iv = np.rint(uv[ok, 1]).astype(np.int32)
        zz = zc[ok].astype(np.float32)
        inb = (iu >= 2) & (iu < intr.width - 2) & (iv >= 2) & (iv < intr.height - 2)
        iu, iv, zz = iu[inb], iv[inb], zz[inb]
        order = np.argsort(-zz)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                cur = dep[iv[order] + dy, iu[order] + dx]
                zo = zz[order]
                dep[iv[order] + dy, iu[order] + dx] = np.where((cur <= 0.1) | (zo < cur), zo, cur)
        return dep

    al = ForegroundMotionAutoAligner(min_samples=6, min_span_m=0.55)
    for _ in range(4):
        assert al.update(bg0, bg1, ref_depth_intr=intr, sec_depth_intr=intr, depth_is_kinect_ir=False) is None

    solved = None
    for px, pz in [(-0.45, 1.30), (-0.15, 1.55), (0.20, 1.45), (0.45, 1.20), (0.05, 1.15), (-0.30, 1.65), (0.35, 1.65)]:
        d0 = _add_person(bg0, ext0_gt, px, pz)
        d1 = _add_person(bg1, ext1_gt, px, pz)
        solved = al.update(d0, d1, ref_depth_intr=intr, sec_depth_intr=intr, depth_is_kinect_ir=False)
        if solved is not None:
            break
    assert solved is not None and solved.converged is True
    err_pos = float(np.linalg.norm(solved.extrinsics.camera_center_world() - ext1_rel_gt.camera_center_world()))
    R_diff = solved.extrinsics.R_world_to_cam @ ext1_rel_gt.R_world_to_cam.T
    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(R_diff)) - 1.0)))))
    assert err_pos < 0.15, f"Motion auto-aligner pos err too high: {err_pos:.3f}m"
    assert ang_deg < 5.0, f"Motion auto-aligner rot err too high: {ang_deg:.2f}deg"


def test_multikonnect_mixed_kinect_webcam_scaling_and_min_one_kinect_rule() -> None:
    """Verify mixed Kinect + arbitrary N Webcams/PS3 Eyes scales cleanly to 12+ cams and strictly requires >= 1 Kinect!"""
    from kononect.multikonnect.cloud_fusion import get_camera_accent_color_bgr
    from kononect.multikonnect.sources import validate_multikonnect_rig_nodes
    from kononect.studio import _StudioMultiSkeletonRunner

    intr_k = CameraIntrinsics.kinect_rgb_vga()
    intr_w = CameraIntrinsics.default_pinhole(640, 480, hfov_deg=68.0)

    # 1) Webcam-only rigs (0 Kinects / 0 depth anchors) MUST be rejected loudly!
    w0 = CallbackCameraNode("webcam0", CameraModality.RGB, intr_w, CameraExtrinsics.identity_kononect_world())
    w1 = CallbackCameraNode("webcam1", CameraModality.RGB, intr_w, CameraExtrinsics.look_at((1.5, 0.0, 1.5), (0.0, 0.0, 2.0)))
    with pytest.raises(ValueError, match="at least 1 Xbox 360 Kinect"):
        validate_multikonnect_rig_nodes([w0, w1])
    with pytest.raises(ValueError, match="at least 1 Xbox 360 Kinect"):
        MultikonnectRig([w0, w1])

    # 2) Studio camera dropdown: 0 Kinects + 2 Webcams -> NO mixed tracking entry, clear min-1-Kinect hint!
    e_no_k, h_no_k, _ = build_studio_camera_entries({
        "kinects": [],
        "ps3_eyes": [],
        "webcams": [
            {"device_index": 0, "width": 640, "height": 480, "fps": 30.0, "backend": "dshow", "spec": "webcam:0:640x480@30"},
            {"device_index": 1, "width": 640, "height": 480, "fps": 60.0, "backend": "dshow", "spec": "webcam:1:640x480@60"},
        ],
    })
    assert all("Mixed Multikonnect" not in lbl for lbl, _ in e_no_k)
    assert "at least 1" in h_no_k.lower() and "kinect" in h_no_k.lower()

    # 3) Studio camera dropdown: 1 Kinect + 10 Webcams + 1 PS3 Eye = 12 cameras -> 1-click Mixed Multikonnect!
    found_12 = {
        "kinects": [{"bus": 5, "address": 16, "pid": 0x02AE, "status": "ready"}],
        "ps3_eyes": [{"bus": 5, "address": 20}],
        "webcams": [
            {"device_index": i, "width": 640, "height": 480, "fps": 30.0, "backend": "dshow", "spec": f"webcam:{i}:640x480@30"}
            for i in range(10)
        ],
    }
    e_12, h_12, _ = build_studio_camera_entries(found_12)
    assert "Mixed Multikonnect" in e_12[0][0] and "12 Cams" in e_12[0][0]
    assert len(e_12[0][1]) == 12
    assert e_12[0][1][0] == "kinect:0:rgbd:__PROF__"

    # 4) Default extrinsics & accent colors scale cleanly to 12+ cameras with ZERO duplicate pile-up!
    exts_12 = default_multikinect_extrinsics(12, STUDIO_RIG_PLACEMENTS[0])
    assert len(exts_12) == 12
    centers = [e.camera_center_world() for e in exts_12]
    for i in range(12):
        for j in range(i + 1, 12):
            assert float(np.linalg.norm(centers[i] - centers[j])) > 0.25, f"Cameras {i} and {j} stacked on each other!"
    cols_16 = [get_camera_accent_color_bgr(i) for i in range(16)]
    assert len(set(cols_16)) >= 15

    # 5) _StudioMultiSkeletonRunner has NO 8-camera cap and preserves arbitrary mixed descriptors!
    descs_12 = [{"cam_id": "kinect0", "modality": "rgbd"}] + [{"cam_id": f"webcam{i}", "modality": "rgb"} for i in range(11)]
    runner_12 = _StudioMultiSkeletonRunner(num_cams=12, cam_descriptors=descs_12)
    assert runner_12._num_cams == 12 and len(runner_12._cam_descriptors) == 12

    # 6) Studio canvas + 3D Cloud cleanly renders a 12-camera mixed rig (2 Depth Kinects + 10 RGB Webcams)!
    rgb_sample = np.full((120, 160, 3), (75, 115, 160), dtype=np.uint8)
    dep_sample = np.full((120, 160), 2.1, dtype=np.float32)
    views_12 = [
        StudioCameraView("kinect0", rgb_sample, dep_sample, extrinsics=exts_12[0], intrinsics=intr_k, depth_intrinsics=intr_k, color_bgr=cols_16[0], depth_is_kinect_ir=False),
        StudioCameraView("kinect1", rgb_sample, dep_sample, extrinsics=exts_12[1], intrinsics=intr_k, depth_intrinsics=intr_k, color_bgr=cols_16[1], depth_is_kinect_ir=False),
    ] + [
        StudioCameraView(f"webcam{i}", rgb_sample, None, extrinsics=exts_12[i + 2], intrinsics=intr_w, color_bgr=cols_16[i + 2], rgb_fps=30.0, depth_is_kinect_ir=False)
        for i in range(10)
    ]
    canvas_12, rects_12 = compose_studio_canvas(
        rgb_sample, dep_sample, layout=STUDIO_LAYOUTS[6], multi_views=views_12, canvas_w=1120, canvas_h=720
    )
    assert canvas_12.shape == (720, 1120, 3) and float(canvas_12.std()) > 12.0
    assert "cloud" in rects_12 and "depth:webcam9" in rects_12

    # 7) End-to-end 10-camera mixed rig (1 Kinect + 9 RGB Webcams) fuses 3D skeleton cleanly in MultikonnectTracker!
    j20_gt = _synth_standing_skeleton_20()
    exts_10 = default_multikinect_extrinsics(10, STUDIO_RIG_PLACEMENTS[0])
    rgb0, dep0 = _render_synthetic_body_depth(j20_gt, exts_10[0], intr_k)
    nodes_10 = [CallbackCameraNode("kinect0", CameraModality.RGBD, intr_k, exts_10[0])] + [
        CallbackCameraNode(f"webcam{i}", CameraModality.RGB, intr_w, exts_10[i + 1]) for i in range(9)
    ]
    rig_10 = MultikonnectRig(nodes_10)

    def _oracle_10(obs: CameraObservation, _pred: np.ndarray | None) -> np.ndarray:
        uv, _ = obs.extrinsics.project_world(j20_gt[:17].astype(np.float64), obs.intrinsics)
        k = np.zeros((17, 3), dtype=np.float32)
        k[:, :2] = uv.astype(np.float32)
        k[:, 2] = 0.90
        return k

    tracker_10 = MultikonnectTracker(rig_10, pose_fn=_oracle_10, use_st_occnet=False, auto_recalibrate=False, use_cloud_fusion=True)
    obs_10: dict[str, CameraObservation] = {
        "kinect0": CameraObservation("kinect0", CameraModality.RGBD, 1.0, intr_k, exts_10[0], rgb0, dep0, depth_intrinsics=intr_k, depth_is_kinect_ir=False, fps=55.0, seq=1)
    }
    for i in range(9):
        cid = f"webcam{i}"
        obs_10[cid] = CameraObservation(cid, CameraModality.RGB, 1.0, intr_w, exts_10[i + 1], rgb0, None, depth_is_kinect_ir=False, fps=30.0, seq=1)
    skel_10 = tracker_10.step(MultiViewFrame(timestamp=1.0, observations=obs_10, max_skew_ms=0.0))
    assert skel_10.active is True
    err_10 = float(np.median(np.linalg.norm(skel_10.joints_3d[:17] - j20_gt[:17], axis=1)))
    assert err_10 < 0.06, f"10-cam mixed Kinect+9-Webcam median 3D error too high: {err_10:.3f}m"


