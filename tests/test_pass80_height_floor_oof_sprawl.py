"""Unit tests for Pass 80 User-Height + Floor-Plane OOF, Tilted-Floor Manifold Gate, and Bogus Upward-Floor Rejection."""
from __future__ import annotations

import math
import numpy as np
import pytest

from kononect.gravity_floor import (
    anchor_floor_plane_to_person,
    assess_floor_plane_confidence,
    estimate_user_height_and_leg_reach,
    floor_y_at_xz,
)
from kononect.skeleton_schema import ValidReachablePoseGate


def test_estimate_user_height_and_leg_reach_explicit_and_auto() -> None:
    b19 = np.full((19,), 0.35, dtype=np.float32)
    b19[11] = b19[12] = 0.42
    b19[13] = b19[14] = 0.40
    h_u, l_leg = estimate_user_height_and_leg_reach(0.48, b19, user_height_m=1.80)
    assert abs(h_u - 1.80) < 1e-4
    assert 0.84 <= l_leg <= 0.90

    # Clipped/underestimated leg bones should never produce unrealistically short auto leg reach!
    b19_clip = b19.copy()
    b19_clip[11] = b19_clip[12] = 0.28
    b19_clip[13] = b19_clip[14] = 0.26
    h_auto, l_auto = estimate_user_height_and_leg_reach(0.48, b19_clip)
    assert h_auto >= 1.55
    assert l_auto >= 0.82


def test_assess_floor_plane_rejects_bogus_upward_bottom_clipped_plane() -> None:
    # Simulate ch7 close-up: bottom border 100% clipped AND RANSAC fit a bogus +15 deg upward-sloping couch!
    N, H, W = 8, 240, 320
    dep = np.full((N, H, W), 2.0, dtype=np.float32)
    fg = np.zeros((N, H, W), dtype=np.float32)
    fg[:, 40:, 100:220] = 0.95  # 100% bottom-clipped person!
    ng_bogus = np.array([0.0, math.cos(math.radians(15.0)), math.sin(math.radians(15.0))], dtype=np.float32)
    ng_out, _, flc = assess_floor_plane_confidence(ng_bogus, -0.34, dep, fg)
    assert flc == 0.0
    assert abs(float(ng_out[1]) - 1.0) < 1e-4


def test_anchor_floor_plane_ignores_bottom_clipped_feet_and_uses_user_height() -> None:
    # Person standing at z=1.5m, pelvis y=+0.05m, head nose y=+0.70m, feet clamped to bottom border (v=472 -> y=-0.45m)
    j3 = np.zeros((10, 26, 3), dtype=np.float32)
    j3[:, 18] = [0.0, 0.05, 1.50]
    j3[:, 19] = [0.0, 0.29, 1.50]
    j3[:, 17] = [0.0, 0.53, 1.50]
    j3[:, 0] = [0.0, 0.70, 1.50]
    for fi in (20, 22, 23, 25):
        j3[:, fi] = [0.0, -0.68, 1.50]  # v = -(-0.68)*525.56/1.5 + 236 = 474.3 >= 452 (bottom-clipped!)
    b19 = np.full((19,), 0.40, dtype=np.float32)
    ng, dfl = anchor_floor_plane_to_person(
        np.array([0.0, 1.0, 0.0], dtype=np.float32), -0.95, j3, b19, 0.48, fg_p05_h=0.40, user_height_m=1.76,
    )
    # True floor should sit ~0.85m below pelvis (dfl ~ -0.80..-0.95m), NOT at clipped knee/shin height (-0.68m)!
    assert dfl < -0.78


def test_valid_pose_gate_tilted_floor_does_not_lift_floor_sprawl_legs() -> None:
    # Person lying flat end-on on a -20 deg tilted floor plane!
    pitch = math.radians(-20.0)
    ng = np.array([0.0, math.cos(pitch), math.sin(pitch)], dtype=np.float32)
    dfl = -1.90
    pts = np.zeros((26, 3), dtype=np.float32)
    z_pelv, z_ank = 2.85, 2.05
    y_pelv = floor_y_at_xz(0.0, z_pelv, ng, dfl) + 0.14
    y_ank = floor_y_at_xz(0.0, z_ank, ng, dfl) + 0.06
    pts[18] = [0.0, y_pelv, z_pelv]
    pts[19] = [0.0, floor_y_at_xz(0.0, z_pelv + 0.24, ng, dfl) + 0.14, z_pelv + 0.24]
    pts[17] = [0.0, floor_y_at_xz(0.0, z_pelv + 0.48, ng, dfl) + 0.14, z_pelv + 0.48]
    pts[0] = [0.0, floor_y_at_xz(0.0, z_pelv + 0.64, ng, dfl) + 0.14, z_pelv + 0.64]
    pts[5] = [-0.18, pts[17, 1], pts[17, 2]]; pts[6] = [0.18, pts[17, 1], pts[17, 2]]
    pts[7] = [-0.30, pts[17, 1], pts[17, 2] + 0.25]; pts[9] = [-0.32, pts[17, 1], pts[17, 2] + 0.48]
    pts[8] = [0.30, pts[17, 1], pts[17, 2] + 0.25]; pts[10] = [0.32, pts[17, 1], pts[17, 2] + 0.48]
    pts[11] = [-0.10, y_pelv, z_pelv]; pts[12] = [0.10, y_pelv, z_pelv]
    pts[13] = [-0.14, floor_y_at_xz(-0.14, 2.45, ng, dfl) + 0.10, 2.45]
    pts[14] = [0.14, floor_y_at_xz(0.14, 2.45, ng, dfl) + 0.10, 2.45]
    pts[15] = [-0.18, y_ank, z_ank]
    pts[16] = [0.18, y_ank, z_ank]
    b19 = np.zeros(19, dtype=np.float32)
    for pa, ch, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(pts[ch] - pts[pa]))
    fy_pelv = floor_y_at_xz(0.0, z_pelv, ng, dfl)
    out = ValidReachablePoseGate._project_valid_manifold(pts, b19, 0.48, fy_pelv, floor_plane=(ng, dfl))
    # Ankles MUST remain within 4 cm of their true tilted-floor height (NOT lifted +25cm to pelvis floor_y!)
    h_l = float(out[15] @ ng - dfl)
    h_r = float(out[16] @ ng - dfl)
    assert abs(h_l - 0.06) < 0.05
    assert abs(h_r - 0.06) < 0.05


def test_anchor_floor_plane_rejects_airborne_kicking_foot_and_uses_height() -> None:
    # Simulate ch7 crane kick: stance foot clipped at bottom border, ONLY airborne kicking right foot inside frame!
    j3 = np.zeros((16, 26, 3), dtype=np.float32)
    j3[:, 18] = [0.0, -0.21, 1.90]
    j3[:, 19] = [0.0, 0.02, 1.90]
    j3[:, 17] = [0.0, 0.25, 1.90]
    j3[:, 0] = [0.0, 0.42, 1.90]
    # Stance left foot bottom-clipped (v > 465)
    j3[:, 20] = [-0.08, -0.84, 1.90]
    j3[:, 22] = [-0.08, -0.84, 1.90]
    # Kicking right foot airborne inside frame (v ~ 420, y = -0.68 -> 38 cm off the true floor!)
    j3[:, 23] = [0.12, -0.68, 1.90]
    j3[:, 25] = [0.12, -0.66, 1.90]
    b19 = np.full((19,), 0.40, dtype=np.float32)
    _, dfl = anchor_floor_plane_to_person(
        np.array([0.0, 1.0, 0.0], dtype=np.float32), -0.95, j3, b19, 0.46, fg_p05_h=0.40, user_height_m=1.68,
    )
    # Must fall back to stature-anchored virtual floor (~ -1.08..-1.16m), NOT airborne kicking foot (-0.70m)!
    assert dfl < -1.00


def test_occlusion_tracker_height_and_clipped_ankle_floor_guard() -> None:
    from occlusion_tracker_3d import OcclusionAwareTracker3D
    from kononect.silhouette_skeleton import BodyCalibrationProfile

    trk = OcclusionAwareTracker3D(use_st_occnet=False, use_chrono_gpu=False, use_depth_upscaler=False, use_depth_primary=False)
    prof = BodyCalibrationProfile.default_profile(height_m=1.82, floor_y=-1.02)
    assert trk.set_body_calibration(prof)
    assert trk._effective_user_height_m() == pytest.approx(1.82, abs=1e-3)
    assert trk.set_body_calibration(None)
    assert trk._effective_user_height_m() is None

    # Bottom-clipped ankle (v_640 >= 452) must NOT corrupt floor_y, and upright stature fallback should anchor it!
    trk.user_height_m = 1.78
    trk.floor_y = None
    for j, pos in ((0, [0.0, 0.62, 1.50]), (17, [0.0, 0.45, 1.50]), (18, [0.0, -0.04, 1.50]), (15, [-0.1, -0.68, 1.50])):
        trk.kfs[j].init_pos(np.array(pos, dtype=np.float64))
        trk.states[j] = "VISIBLE"
        trk.conf[j] = 0.85
    trk._update_floor_plane()
    # Clipped ankle is at y=-0.68 (v=474 >= 452), so virtual stature floor must sit near head(0.73)-1.78 = -1.05m!
    assert trk.floor_y is not None and trk.floor_y < -0.90


def test_occupied_space_low_cloud_sprawl_envelope_blocks_empty_air_standing() -> None:
    from kononect.depth_pose_extractor import DepthPrimaryCloudPoseExtractor

    # Construct a 240x320 flat floor-sprawl cloud sitting strictly at h=0.10..0.50m above a level floor (`d_fl = -1.20`)
    H, W = 240, 320
    ng = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    dfl = -1.20
    dep = np.full((H, W), 3.5, dtype=np.float32)
    fg = np.zeros((H, W), dtype=np.float32)
    # Place low person blob at z=2.4m, v=195..230 -> y = -(v-118)*2.4/262.78 = -0.70..-1.02m -> h = 0.18..0.50m
    dep[195:230, 110:210] = 2.40
    fg[195:230, 110:210] = 0.95

    # Feed a hallucinated "standing in empty air" neural skeleton (`h_head = 1.05m`, `h_ank = -0.25m`)
    dn = np.zeros((26, 3), dtype=np.float32)
    dn[18] = [0.0, dfl + 0.65, 2.40]
    dn[19] = [0.0, dfl + 0.89, 2.40]
    dn[17] = [0.0, dfl + 1.13, 2.40]
    dn[0] = [0.0, dfl + 1.29, 2.40]
    dn[5] = [-0.18, dfl + 1.13, 2.40]; dn[6] = [0.18, dfl + 1.13, 2.40]
    dn[7] = [-0.24, dfl + 0.88, 2.40]; dn[8] = [0.24, dfl + 0.88, 2.40]
    dn[9] = [-0.24, dfl + 0.64, 2.40]; dn[10] = [0.24, dfl + 0.64, 2.40]
    dn[11] = [-0.10, dfl + 0.65, 2.40]; dn[12] = [0.10, dfl + 0.65, 2.40]
    dn[13] = [-0.12, dfl + 0.25, 2.40]; dn[14] = [0.12, dfl + 0.25, 2.40]
    dn[15] = [-0.12, dfl - 0.25, 2.40]; dn[16] = [0.12, dfl - 0.25, 2.40]
    b19 = np.full((19,), 0.30, dtype=np.float32)
    b19[0] = b19[1] = 0.24; b19[2] = 0.16; b19[11] = b19[12] = 0.40; b19[13] = b19[14] = 0.38

    ext = DepthPrimaryCloudPoseExtractor()
    out, _, _, _ = ext.extract_and_fuse(
        None, None, None, dep, fg,
        bone_lengths_19=b19, lt=0.48, floor_y=dfl, floor_plane=(ng, dfl),
        depth_neural_pts=dn, depth_neural_conf=np.full((26,), 0.85, dtype=np.float32),
        luma_person=0.0, luma_bg=0.0,
    )
    # Head and neck MUST be pulled cleanly down onto the observed <=0.58m sprawl cloud ceiling, never floating at 1.29m!
    assert float(out[0, 1] - dfl) < 0.65
    assert float(out[17, 1] - dfl) < 0.65
    assert float(out[15, 1] - dfl) >= 0.01


def test_prompt_kpts_10ch_pinhole_ray_invariance_under_z_bleed() -> None:
    """Verify v20 `prompt_kpts_10ch` ch 8..9 recover exact depth-invariant pinhole rays under +35cm Z-bleed."""
    from kononect.depth_pose_extractor import DepthPrimaryA2J26Runner

    captured: dict[str, np.ndarray] = {}

    class _DummyInp:
        def __init__(self, name: str, shape: list[int]) -> None:
            self.name = name
            self.shape = shape

    class _DummySess:
        def get_inputs(self):
            return [
                _DummyInp("rgbd_14ch", [1, 14, 192, 192]),
                _DummyInp("pts_gv_256", [1, 256, 9]),
                _DummyInp("prev_j26_7ch", [1, 26, 7]),
                _DummyInp("cliff_20", [1, 20]),
                _DummyInp("prompt_kpts_10ch", [1, 26, 10]),
                _DummyInp("mem_in", [1, 26, 64]),
            ]

        def get_outputs(self):
            return [None] * 6

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _, feed):
            captured["prompt"] = feed["prompt_kpts_10ch"].copy()
            return [
                np.zeros((1, 26, 3), dtype=np.float32),
                np.full((1, 26), 0.9, dtype=np.float32),
                np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (1, 2, 1)),
                np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (1, 2, 1)),
                np.zeros((1, 5), dtype=np.float32),
                np.zeros((1, 26, 64), dtype=np.float32),
            ]

    runner = DepthPrimaryA2J26Runner(onnx_path="__nonexistent__.onnx")
    runner._sess = _DummySess()  # type: ignore[assignment]
    runner._in_names = [i.name for i in runner._sess.get_inputs()]
    runner.is_omnibody_v18 = True
    runner.is_gv_point3d = True
    runner.is_temporal_model = True
    runner.has_cliff_input = True
    runner.is_progressive_rgbd = True
    runner.in_channels = 14
    runner.crop_h = runner.crop_w = 192
    runner.cliff_dim = 20
    runner.prompt_dim = 10

    dep = np.full((240, 320), 2.0, dtype=np.float32)
    fg = np.zeros((240, 320), dtype=np.float32)
    fg[40:210, 110:210] = 0.95
    rgb = np.full((240, 320, 3), 140, dtype=np.uint8)

    p_clean = np.zeros((26, 3), dtype=np.float32)
    p_clean[:, 2] = 2.0
    p_clean[16] = [0.24, -0.36, 1.60]  # True bare kicking right ankle (rx=0.15, ry=-0.225)
    p_bleed = p_clean.copy()
    # Bleed Z by +35cm strictly along the pinhole camera ray!
    scale_b = (1.60 + 0.35) / 1.60
    p_bleed[16] = p_clean[16] * scale_b
    cf = np.full((26,), 0.85, dtype=np.float32)

    runner.infer(dep, fg, rgb_bgr=rgb, prompt_pts_cam=p_clean, prompt_conf=cf)
    r_clean = captured["prompt"][0, 16, 8:10].copy()
    runner.infer(dep, fg, rgb_bgr=rgb, prompt_pts_cam=p_bleed, prompt_conf=cf)
    r_bleed = captured["prompt"][0, 16, 8:10].copy()
    assert np.allclose(r_clean, np.array([0.15, -0.225], dtype=np.float32), atol=1e-4)
    assert np.allclose(r_clean, r_bleed, atol=1e-5)


def test_occlusion_tracker_build_prompt_26_from_pose2d() -> None:
    """Verify live RGB 26-joint prompt builder unprojects 2D ViTPose + WholeBody feet cleanly."""
    from occlusion_tracker_3d import OcclusionAwareTracker3D
    from pose_estimator_dml import Pose2DResult

    trk = OcclusionAwareTracker3D(use_st_occnet=False, use_chrono_gpu=False, use_depth_upscaler=False, use_depth_primary=False)
    dep = np.full((240, 320), 2.0, dtype=np.float32)
    fg = np.zeros((240, 320), dtype=np.float32)
    fg[40:220, 100:220] = 0.95

    kxy = np.full((17, 2), 320.0, dtype=np.float32)
    kxy[:, 1] = 240.0
    kxy[5] = [280.0, 160.0]; kxy[6] = [360.0, 160.0]
    kxy[11] = [295.0, 280.0]; kxy[12] = [345.0, 280.0]
    kxy[15] = [290.0, 400.0]; kxy[16] = [350.0, 400.0]
    kcf = np.full((17,), 0.88, dtype=np.float32)
    wb_xy = np.zeros((133, 2), dtype=np.float32)
    wb_cf = np.zeros((133,), dtype=np.float32)
    wb_xy[17:23] = [[285, 420], [278, 418], [295, 412], [355, 420], [362, 418], [345, 412]]
    wb_cf[17:23] = 0.82

    pose = Pose2DResult(
        kpts_xy=kxy, kpts_conf=kcf, rtm_conf=kcf, yolo_conf=kcf,
        kpts_sigma=np.full((17,), 4.0, dtype=np.float32),
        bbox_xyxy=np.array([200, 80, 440, 440], dtype=np.float32),
        yolo_bbox=None, person_score=0.92, used_detector=True, infer_ms=5.0,
        wholebody_xy=wb_xy, wholebody_conf=wb_cf,
    )
    pts26, cf26 = trk._build_prompt_26_from_pose2d(pose, dep, fg)
    assert pts26 is not None and cf26 is not None
    assert pts26.shape == (26, 3) and cf26.shape == (26,)
    assert float(cf26[17]) >= 0.80 and float(cf26[18]) >= 0.80 and float(cf26[19]) >= 0.80
    assert float(cf26[20]) >= 0.80 and float(cf26[25]) >= 0.80
    assert 1.85 <= float(pts26[18, 2]) <= 2.25


def test_foot6dof_airborne_plantarflexion_stays_within_rom() -> None:
    """Verify airborne crane-kick plantarflexion stays strictly inside biomechanical ROM (`100% valid`)."""
    from kononect.foot_6dof_engine import Foot6DoFEngine
    from kononect.skeleton_schema import compute_all_joint_orientations_6dof, validate_biomechanical_orientations

    eng = Foot6DoFEngine(roi_onnx="__nonexistent__.onnx")
    pts = np.zeros((26, 3), dtype=np.float32)
    pts[18] = [0.0, -0.05, 2.0]; pts[19] = [0.0, 0.19, 2.0]; pts[17] = [0.0, 0.43, 2.0]; pts[0] = [0.0, 0.60, 2.0]
    pts[5] = [-0.18, 0.43, 2.0]; pts[6] = [0.18, 0.43, 2.0]
    pts[7] = [-0.24, 0.16, 2.0]; pts[8] = [0.24, 0.16, 2.0]
    pts[9] = [-0.24, -0.08, 2.0]; pts[10] = [0.24, -0.08, 2.0]
    pts[11] = [-0.10, -0.05, 2.0]; pts[12] = [0.10, -0.05, 2.0]
    pts[13] = [-0.10, -0.45, 2.0]; pts[15] = [-0.10, -0.84, 2.0]
    # Raised tucked right crane kick (ankle at h = +0.55m above floor!)
    pts[14] = [0.18, 0.08, 1.72]; pts[16] = [0.16, -0.30, 1.82]
    pts[20] = [-0.10, -0.88, 1.84]; pts[21] = [-0.14, -0.88, 1.86]; pts[22] = [-0.10, -0.89, 2.06]
    pts[23] = [0.16, -0.45, 1.76]; pts[24] = [0.20, -0.45, 1.78]; pts[25] = [0.16, -0.26, 1.86]
    b19 = np.zeros((19,), dtype=np.float32)
    for pa, ch, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(pts[ch] - pts[pa]))
    dep = np.full((240, 320), 2.0, dtype=np.float32)
    fg = np.zeros((240, 320), dtype=np.float32)
    # Strongly plantarflexed airborne right-foot target (~-75 deg vs shin -> clamps cleanly near -55 deg, strictly inside -62 deg ROM!)
    v15_fwd = np.array([[0.0, 0.0, -1.0], [0.0, -0.985, 0.17]], dtype=np.float32)
    out, _ = eng.refine_feet_and_ankles(
        pts, dep, fg, bone_lengths_19=b19, lt=0.48, floor_y=-0.92,
        v15_foot_fwd_lr=v15_fwd, contact_lr=(1.0, 0.0),
    )
    q26 = compute_all_joint_orientations_6dof(out)
    ok, reasons, angles = validate_biomechanical_orientations(out, q26, bone_lengths_19=b19, lt=0.48, floor_y=-0.92)
    assert ok, f"Unexpected ROM violation: {reasons} {angles}"
    assert angles["r_leg_ank_pitch_deg"] <= -50.0 and angles["r_leg_ank_pitch_deg"] >= -62.0


def test_kinematic_one_euro_fk_prevents_knee_hyperextension_zero_stretch() -> None:
    """Verify KinematicOneEuroFK eliminates post-filter knee hyperextension with 0.00 mm bone stretch."""
    from kononect.gravity_floor import KinematicOneEuroFK
    from kononect.skeleton_schema import compute_all_joint_orientations_6dof, validate_biomechanical_orientations

    pts = np.zeros((20, 3), dtype=np.float32)
    pts[18] = [0.0, 0.0, 2.0]; pts[19] = [0.0, 0.24, 2.0]; pts[17] = [0.0, 0.48, 2.0]; pts[0] = [0.0, 0.64, 2.0]
    pts[5] = [0.18, 0.48, 2.0]; pts[6] = [-0.18, 0.48, 2.0]
    pts[7] = [0.22, 0.22, 2.0]; pts[8] = [-0.22, 0.22, 2.0]
    pts[9] = [0.22, 0.0, 2.0]; pts[10] = [-0.22, 0.0, 2.0]
    pts[11] = [0.10, 0.0, 2.0]; pts[12] = [-0.10, 0.0, 2.0]
    pts[13] = [0.10, -0.40, 2.0]; pts[14] = [-0.10, -0.40, 2.0]
    # Deliberately hyperextend left knee forward (-Z) by 15 degrees!
    pts[15] = [0.10, -0.78, 1.89]; pts[16] = [-0.10, -0.79, 2.03]
    b19 = np.zeros((19,), dtype=np.float32)
    for pa, ch, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(pts[ch] - pts[pa]))
    flt = KinematicOneEuroFK()
    out = flt.step(pts, 1.0 / 30.0, bone_lengths_19=b19)
    q20 = compute_all_joint_orientations_6dof(out)
    ok, reasons, angles = validate_biomechanical_orientations(out, q20, bone_lengths_19=b19, lt=0.48)
    assert ok, f"Knee hyperextension leaked past KinematicOneEuroFK: {reasons} {angles}"
    assert abs(float(np.linalg.norm(out[15] - out[13])) - float(b19[13])) < 1e-4


def test_side_profile_rgb_collapse_preserves_3d_depth_neural_width() -> None:
    """Verify collapsed 2D-RGB side-profile shoulders/hips (`1-2 cm`) NEVER crush 3D depth-neural width."""
    from kononect.depth_pose_extractor import DepthPrimaryCloudPoseExtractor

    ext = DepthPrimaryCloudPoseExtractor()
    dn = np.zeros((26, 3), dtype=np.float32)
    dn[18] = [0.0, 0.0, 1.6]; dn[19] = [0.15, 0.18, 1.6]; dn[17] = [0.30, 0.36, 1.6]; dn[0] = [0.42, 0.48, 1.6]
    # 90-deg side profile: true 3D shoulders 0.34m apart in Z, hips 0.20m apart in Z!
    dn[5] = [0.30, 0.36, 1.77]; dn[6] = [0.30, 0.36, 1.43]
    dn[7] = [0.35, 0.10, 1.77]; dn[8] = [0.35, 0.10, 1.43]
    dn[9] = [0.42, -0.10, 1.77]; dn[10] = [0.42, -0.10, 1.43]
    dn[11] = [0.0, 0.0, 1.70]; dn[12] = [0.0, 0.0, 1.50]
    dn[13] = [0.16, -0.34, 1.70]; dn[14] = [0.16, -0.34, 1.50]
    dn[15] = [0.02, -0.72, 1.70]; dn[16] = [0.02, -0.72, 1.50]
    for an_i, sl in ((15, slice(20, 23)), (16, slice(23, 26))):
        dn[sl] = dn[an_i] + np.array([[0.14, -0.04, 0.0], [0.13, -0.04, 0.04], [-0.06, -0.04, 0.0]], dtype=np.float32)

    # Corrupt RGB input: snap BOTH shoulders & hips onto front Z surface (`~1 cm` separation!)
    obs = dn.copy()
    obs[5] = dn[6] + np.array([0.005, 0.0, 0.008], dtype=np.float32)
    obs[11] = dn[12] + np.array([0.005, 0.0, 0.008], dtype=np.float32)
    cf = np.full((26,), 0.85, dtype=np.float32)
    vis = np.ones((26,), dtype=np.float32)
    b19 = np.zeros((19,), dtype=np.float32)
    for pa, ch, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(dn[ch] - dn[pa]))
    dep = np.full((240, 320), 1.6, dtype=np.float32)
    fg = np.zeros((240, 320), dtype=np.float32)
    fg[40:230, 110:210] = 0.95

    out, _, _, _ = ext.extract_and_fuse(
        obs, cf, vis, dep, fg,
        bone_lengths_19=b19, lt=0.47, floor_y=-0.78,
        depth_neural_pts=dn, depth_neural_conf=np.full((26,), 0.85, dtype=np.float32),
        luma_person=0.50, luma_bg=0.55,
    )
    assert float(np.linalg.norm(out[6] - out[5])) >= 0.22, f"Shoulders collapsed: {np.linalg.norm(out[6] - out[5])}"
    assert float(np.linalg.norm(out[12] - out[11])) >= 0.12, f"Hips collapsed: {np.linalg.norm(out[12] - out[11])}"


def test_kinematic_one_euro_fk_slerp_spin_preserves_hip_width() -> None:
    """Verify SLERP bone-direction filtering never collapses antipodal hips/shoulders through 0 during 180-deg spins."""
    from kononect.gravity_floor import KinematicOneEuroFK

    flt = KinematicOneEuroFK()
    b19 = np.full((19,), 0.25, dtype=np.float32)
    b19[0] = b19[1] = 0.24; b19[2] = 0.17; b19[3] = b19[4] = 0.18; b19[9] = b19[10] = 0.11
    b19[11] = b19[12] = 0.40; b19[13] = b19[14] = 0.39
    min_hp_sp = 1e9
    for k in range(18):
        yaw = k * (math.pi / 12.0)  # Smooth 15 deg/frame spin through 90 & 180 deg!
        tr = np.array([-math.cos(yaw), 0.0, -math.sin(yaw)], dtype=np.float32)
        ef = np.array([math.sin(yaw), 0.0, -math.cos(yaw)], dtype=np.float32)
        pts = np.zeros((20, 3), dtype=np.float32)
        pts[18] = [0.0, 0.0, 2.0]; pts[19] = [0.0, 0.24, 2.0]; pts[17] = [0.0, 0.48, 2.0]; pts[0] = [0.0, 0.65, 2.0]
        pts[5] = pts[17] - 0.18 * tr; pts[6] = pts[17] + 0.18 * tr
        pts[7] = pts[5] + np.array([0.0, -0.25, 0.0], dtype=np.float32); pts[9] = pts[7] + np.array([0.0, -0.25, 0.0], dtype=np.float32)
        pts[8] = pts[6] + np.array([0.0, -0.25, 0.0], dtype=np.float32); pts[10] = pts[8] + np.array([0.0, -0.25, 0.0], dtype=np.float32)
        pts[11] = pts[18] - 0.11 * tr; pts[12] = pts[18] + 0.11 * tr
        pts[13] = pts[11] + np.array([0.0, -0.38, 0.0], dtype=np.float32) + 0.12 * ef
        pts[14] = pts[12] + np.array([0.0, -0.38, 0.0], dtype=np.float32) + 0.12 * ef
        pts[15] = pts[13] + np.array([0.0, -0.39, 0.0], dtype=np.float32)
        pts[16] = pts[14] + np.array([0.0, -0.39, 0.0], dtype=np.float32)
        out = flt.step(pts, 1.0 / 30.0, bone_lengths_19=b19)
        min_hp_sp = min(min_hp_sp, float(np.linalg.norm(out[12] - out[11])))
    assert min_hp_sp >= 0.20, f"SLERP spin collapsed hip width to {min_hp_sp:.3f}m!"
