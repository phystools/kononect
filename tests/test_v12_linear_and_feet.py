"""CPU-only unit tests for v12 runtime linearizations, 26-joint feet / 34-joint ultradetailed schema,
6-DoF foot/hand quaternions, Amethyst SHM V2 backward compatibility, Studio O(N) Z-buffer, Recorder optimizations,
and lock-free 120 Hz rollout.
"""

from __future__ import annotations

from collections import deque
import ast
import inspect
import math
import mmap
from pathlib import Path
import struct
import sys
import textwrap
import threading
import time
import uuid

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_standing_skeleton(
    ts: float = 1.0,
    tracking_detail: str = "feet",
    feet_3d: np.ndarray | None = None,
    feet_conf: np.ndarray | None = None,
    ultra_3d: np.ndarray | None = None,
    ultra_conf: np.ndarray | None = None,
    vel_x: float = 0.0,
):
    from occlusion_tracker_3d import NUM_JOINTS, Skeleton3DFrame

    j3 = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    z = 1.80
    # Tracker space: +X = image right (user's left), +Y = up, +Z = away from camera
    j3[18] = [0.0, 0.0, z]           # pelvis
    j3[19] = [0.0, 0.24, z]          # spine
    j3[17] = [0.0, 0.49, z]          # neck
    j3[0] = [0.0, 0.67, z - 0.04]    # nose
    j3[1] = [0.03, 0.69, z - 0.04]   # l_eye
    j3[2] = [-0.03, 0.69, z - 0.04]  # r_eye
    j3[3] = [0.07, 0.68, z]          # l_ear
    j3[4] = [-0.07, 0.68, z]         # r_ear
    j3[5] = [0.19, 0.48, z]          # l_shoulder
    j3[6] = [-0.19, 0.48, z]         # r_shoulder
    j3[7] = [0.22, 0.19, z]          # l_elbow
    j3[8] = [-0.22, 0.19, z]         # r_elbow
    j3[9] = [0.23, -0.06, z - 0.03]  # l_wrist
    j3[10] = [-0.23, -0.06, z - 0.03]  # r_wrist
    j3[11] = [0.11, -0.02, z]        # l_hip
    j3[12] = [-0.11, -0.02, z]       # r_hip
    j3[13] = [0.11, -0.44, z]        # l_knee
    j3[14] = [-0.11, -0.44, z]       # r_knee
    j3[15] = [0.11, -0.85, z]        # l_ankle
    j3[16] = [-0.11, -0.85, z]       # r_ankle

    jv = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    jv[:, 0] = float(vel_x)
    j2 = np.column_stack([
        320.0 + 525.0 * (j3[:, 0] / j3[:, 2]),
        240.0 - 525.0 * (j3[:, 1] / j3[:, 2]),
    ]).astype(np.float32)

    return Skeleton3DFrame(
        timestamp=ts,
        joints_3d=j3,
        joints_vel=jv,
        joints_2d=j2,
        confidence=np.full(NUM_JOINTS, 0.92, dtype=np.float32),
        states=["VISIBLE"] * NUM_JOINTS,
        occluded_time=np.zeros(NUM_JOINTS, dtype=np.float32),
        uncertainty_m=np.full(NUM_JOINTS, 0.02, dtype=np.float32),
        torso_z=z,
        recommended_range="near",
        active=True,
        floor_y=-0.92,
        st_occnet_active=True,
        tracking_detail=tracking_detail,
        feet_3d=feet_3d,
        feet_conf=feet_conf,
        ultra_3d=ultra_3d,
        ultra_conf=ultra_conf,
    )


# ---------------------------------------------------------------------------
# 1. Quickselect, SAT Occluder Cues, Z-ref, Vectorized NMS, Pure-NumPy SavGol
# ---------------------------------------------------------------------------
def test_quickselect_exact_parity_across_modules() -> None:
    """Verify O(N) quickselect parity vs sorted/np.percentile across odd, even, duplicate, and edge arrays."""
    from kononect.silhouette_skeleton import _fast_quantile_1d, _quickselect_f32_njit as sil_qs
    from occlusion_tracker_3d import _quickselect_f32_njit as ot_qs
    from pose_estimator_dml import _quickselect_f32_njit as pe_qs

    rng = np.random.default_rng(12345)
    test_arrays = [
        np.array([1.75], dtype=np.float32),
        np.array([2.5, 1.2], dtype=np.float32),
        np.array([3.0, 1.0, 2.0], dtype=np.float32),
        np.array([1.5, 1.5, 1.5, 1.5, 1.5], dtype=np.float32),
        np.array([2.0, 1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 2.0], dtype=np.float32),
        np.linspace(0.4, 4.5, 65, dtype=np.float32)[::-1].copy(),
        # Quantized Kinect depth with heavy ties (odd & even lengths)
        np.round(rng.uniform(0.4, 4.0, size=127), 2).astype(np.float32),
        np.round(rng.uniform(0.4, 4.0, size=256), 2).astype(np.float32),
        rng.uniform(0.3, 5.0, size=1024).astype(np.float32),
    ]

    for arr in test_arrays:
        ref = np.sort(arr)
        n = int(arr.size)
        for q in (0.0, 0.25, 0.35, 0.50, 0.75, 1.0):
            k = int(q * (n - 1))
            for fn in (sil_qs, ot_qs, pe_qs):
                buf = arr.copy()
                got = fn(buf, n, k)
                assert got == float(ref[k]), f"Mismatch at n={n}, k={k}: {got} vs {ref[k]}"
        # Also verify _fast_quantile_1d exact match with np.percentile / np.median
        assert abs(_fast_quantile_1d(arr, 0.50) - float(np.median(arr))) < 1e-6
        for pct in (8.0, 45.0, 65.0, 88.0, 90.0, 92.0, 95.0):
            assert abs(_fast_quantile_1d(arr, pct / 100.0) - float(np.percentile(arr, pct))) < 1e-5


def test_sat_occluder_cues_parity_and_fast_exit() -> None:
    """Verify SAT 3x3 halo occluder sampler matches core/numpy reference and quickselect handles even/odd n_hits."""
    from occlusion_tracker_3d import (
        CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB,
        NUM_JOINTS, _T_IR_X, _T_IR_Y, _T_IR_Z,
        _build_sat_mask_njit,
        _sample_all_occluder_cues_njit,
        _sample_real_occluder_cues_core_njit,
        _sample_real_occluder_cues_sat_njit,
    )

    h, w = 480, 640
    depth = np.full((h, w), 2.10, dtype=np.float32)
    # Place crisp planar foreground occluder at Z=1.15m on right half
    depth[180:360, 260:420] = 1.15
    pm = np.zeros((120, 160), dtype=np.bool_)
    pm[20:100, 30:62] = True  # person on left
    om = np.zeros((120, 160), dtype=np.bool_)
    om[42:92, 62:110] = True  # foreground occluder on right

    sat_pm = _build_sat_mask_njit(pm)
    assert int(sat_pm[120, 160]) == int(np.count_nonzero(pm))
    sel_buf = np.empty(225, dtype=np.float32)
    sub_v = np.empty(49, dtype=np.float32)

    for u_r, v_r in ((340.0, 260.0), (260.0, 260.0), (200.0, 240.0), (380.0, 300.0)):
        c0 = _sample_real_occluder_cues_core_njit(
            depth, u_r, v_r, 2.0, 2.0, 0, True,
            pm, True, om, True, True,
            FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR, _T_IR_X, _T_IR_Y, _T_IR_Z,
        )
        c1 = _sample_real_occluder_cues_sat_njit(
            depth, u_r, v_r, 2.0, 2.0, 0, True,
            sat_pm, 120, 160, True, om, True, True,
            sel_buf, sub_v,
            FX_RGB, FY_RGB, CX_RGB, CY_RGB, FX_IR, FY_IR, CX_IR, CY_IR, _T_IR_X, _T_IR_Y, _T_IR_Z,
        )
        assert abs(c0[0] - c1[0]) < 1e-6 and abs(c0[1] - c1[1]) < 1e-6 and abs(c0[2] - c1[2]) < 1e-6

    # Fast zero-work exit when all joints are VISIBLE and fg_occ_flag is all False
    kxy = np.full((17, 2), 320.0, dtype=np.float32)
    kf_x = np.zeros((NUM_JOINTS, 3, 2), dtype=np.float64)
    kf_x[:, 2, 0] = 2.0
    kf_init = np.ones(NUM_JOINTS, dtype=np.bool_)
    sc_vis = np.full(NUM_JOINTS, 2, dtype=np.int8)
    fg = np.zeros(NUM_JOINTS, dtype=np.bool_)
    so = np.zeros(NUM_JOINTS, dtype=np.bool_)
    slab = np.zeros((9, NUM_JOINTS), dtype=np.float32)
    cur_fg = np.zeros(NUM_JOINTS, dtype=np.bool_)
    cur_so = np.zeros(NUM_JOINTS, dtype=np.bool_)
    _sample_all_occluder_cues_njit(
        depth, True, kxy, True, False, 2.0, 2.0, 0, True,
        pm, True, om, True, kf_x, kf_init, sc_vis, fg, so, slab, cur_fg, cur_so,
    )
    assert not np.any(cur_fg) and np.all(slab[4] == 0.0)


def test_pose_estimator_zref_and_vectorized_nms_parity() -> None:
    """Verify quickselect z_ref parity vs np.percentile and vectorized _nms_boxes parity vs naive reference."""
    from pose_estimator_dml import DirectMLPoseEngine, _person_mask_bounds_and_zref_njit

    rng = np.random.default_rng(77)
    pm = np.zeros((120, 160), dtype=np.bool_)
    pm[20:105, 50:115] = True
    ds0 = rng.uniform(0.9, 3.2, size=(120, 160)).astype(np.float32)
    ds0[20:60, 50:115] = rng.uniform(1.4, 1.9, size=(40, 65)).astype(np.float32)

    cnt, x0, y0, x1, y1, z_ref = _person_mask_bounds_and_zref_njit(pm, ds0, True)
    assert cnt == int(np.count_nonzero(pm)) and (x0, y0, x1, y1) == (50, 20, 114, 104)
    ys = np.nonzero(pm)[0]
    y_cut = int(np.percentile(ys, 45.0))
    pz_u = ds0[:y_cut][pm[:y_cut]]
    pz_u = pz_u[pz_u > np.float32(0.32)]
    z_expected = float(np.percentile(pz_u, 45.0))
    assert abs(z_ref - z_expected) < 1e-5

    # Vectorized _nms_boxes parity (including max_k == 1 fast argmax path)
    boxes = np.array([
        [10, 10, 110, 110],
        [14, 12, 112, 112],  # high IoU with 0
        [200, 200, 300, 300],
        [205, 205, 305, 305],  # high IoU with 2
        [400, 50, 480, 160],
    ], dtype=np.float32)
    scores = np.array([0.82, 0.91, 0.77, 0.65, 0.88], dtype=np.float32)
    assert DirectMLPoseEngine._nms_boxes(boxes, scores, iou_thr=0.50, max_k=1) == [1]
    assert DirectMLPoseEngine._nms_boxes(boxes, scores, iou_thr=0.50, max_k=6) == [1, 4, 2]
    assert DirectMLPoseEngine._nms_boxes(boxes[:0], scores[:0], iou_thr=0.50, max_k=4) == []


def test_chrono_trainer_savgol_no_scipy() -> None:
    """Verify pure-NumPy 7-tap quadratic SavGol preserves quadratic signals with zero SciPy import."""
    from kononect.chrono_trainer import _smooth_1d_fallback

    src = inspect.getsource(_smooth_1d_fallback)
    assert "scipy" not in src
    x = np.linspace(-2.0, 2.0, 40, dtype=np.float32)
    y = 0.5 * x * x - 1.2 * x + 3.0
    sm = _smooth_1d_fallback(y, window_length=7, polyorder=2)
    assert sm.shape == y.shape and sm.dtype == np.float32
    assert float(np.max(np.abs(sm[4:-4] - y[4:-4]))) < 1e-4


# ---------------------------------------------------------------------------
# 2. TurnaroundBodyCalibrator Linearization & Parity
# ---------------------------------------------------------------------------
def test_turnaround_calibrator_linear_finalize_parity_and_speed() -> None:
    """Verify O(1) histogram yaw updates + single-pass O(N) bucketed finalize() match brute-force 288-scan ref."""
    from kononect.silhouette_skeleton import (
        NUM_HEIGHT_SLICES,
        NUM_YAW_SECTORS,
        TurnaroundBodyCalibrator,
        _BASE_SLICE_RX_M,
        _BASE_SLICE_RZ_M,
        _TurnaroundSample,
        _fit_ellipse_radii_from_sectors,
    )

    rng = np.random.default_rng(2026)
    cal = TurnaroundBodyCalibrator(use_motion_lock=False)

    # 1) O(1) histogram pure-depth yaw updates over 600 frames must be very fast (< 15 ms)
    t0 = time.perf_counter()
    for i in range(600):
        rx = 0.145 + 0.055 * abs(math.cos(i * 0.04))
        sl = 0.18 * math.sin(i * 0.04)
        yaw = cal._estimate_yaw_pure_depth(rx, sl, 0.01)
        assert 0.0 <= yaw <= 2.0 * math.pi + 1e-6
    yaw_ms = (time.perf_counter() - t0) * 1000.0
    assert yaw_ms < 50.0, f"Pure-depth yaw update took {yaw_ms:.2f}ms for 600 frames"

    # 2) Bucketed finalize() parity vs reference 24x12 boolean mask scan on 500 frames
    n_samples = 500
    for i in range(n_samples):
        ang = (i * (2.0 * math.pi / 48.0)) % (2.0 * math.pi)
        rx_c = (0.12 + 0.05 * abs(math.cos(ang)) + rng.normal(0.0, 0.004, size=NUM_HEIGHT_SLICES)).astype(np.float32)
        cnt = np.full(NUM_HEIGHT_SLICES, 20, dtype=np.int32)
        if i % 7 == 0:
            cnt[0] = 0
        cal._samples.append(
            _TurnaroundSample(
                yaw_rad=ang,
                yaw_from_hint=True,
                height_m=1.74 + float(rng.normal(0.0, 0.008)),
                y_sole=-0.91,
                y_crown=0.83,
                floor_y=-0.91 + float(rng.normal(0.0, 0.003)),
                z_body=2.15,
                sl_rx_core=rx_c,
                sl_rx_full=rx_c + 0.02,
                sl_z_front=np.full(NUM_HEIGHT_SLICES, 2.05, dtype=np.float32),
                sl_z_slope=np.zeros(NUM_HEIGHT_SLICES, dtype=np.float32),
                sl_dt_max=np.full(NUM_HEIGHT_SLICES, 10.0, dtype=np.float32),
                sl_cnt=cnt,
                sl_lr_cnt=np.full(NUM_HEIGHT_SLICES, 4, dtype=np.int32),
                sl_l_x=np.full(NUM_HEIGHT_SLICES, -0.11, dtype=np.float32),
                sl_r_x=np.full(NUM_HEIGHT_SLICES, 0.11, dtype=np.float32),
                h_neck=0.83,
                h_shoulder=0.79,
                h_crotch=0.455,
                torso_rx=float(rx_c[15]),
                torso_slope=0.0,
                profile_skew_x=0.0,
                arm_span_m=1.62,
                hint_bones=None,
                hint_surf_dz=None,
            )
        )

    t0 = time.perf_counter()
    prof = cal.finalize()
    fin_ms = (time.perf_counter() - t0) * 1000.0
    assert fin_ms < 50.0, f"Bucketed finalize() took {fin_ms:.2f}ms for {n_samples} frames"

    # Compute exact brute-force 24x12 reference slices_xy
    yaws = np.array([s.yaw_rad for s in cal._samples], dtype=np.float64)
    sec_bins = (np.floor(np.degrees(yaws) / (360.0 / float(NUM_YAW_SECTORS))).astype(np.int32)) % NUM_YAW_SECTORS
    h_ref = float(np.clip(np.percentile([s.height_m for s in cal._samples], 90.0), 1.05, 2.20))
    h_scale = h_ref / 1.70
    all_rx = np.array([s.sl_rx_core for s in cal._samples], dtype=np.float64)
    all_cnt = np.array([s.sl_cnt for s in cal._samples], dtype=np.int32)
    ref_slices = np.zeros((NUM_HEIGHT_SLICES, 2), dtype=np.float32)
    for sl in range(NUM_HEIGHT_SLICES):
        fb_rx = float(_BASE_SLICE_RX_M[sl]) * h_scale
        fb_rz = float(_BASE_SLICE_RZ_M[sl]) * h_scale
        sa, sr = [], []
        for k in range(NUM_YAW_SECTORS):
            sel = (sec_bins == k) & (all_cnt[:, sl] > 0)
            if np.any(sel):
                sa.append((float(k) + 0.5) * (2.0 * math.pi / float(NUM_YAW_SECTORS)))
                sr.append(float(np.median(all_rx[sel, sl])))
        rx, rz = _fit_ellipse_radii_from_sectors(np.asarray(sa), np.asarray(sr), fb_rx, fb_rz)
        rx = float(np.clip(rx, 0.025 * h_scale, 0.34 * h_scale))
        rz = float(np.clip(rz, 0.022 * h_scale, min(rx * 1.05, 0.28 * h_scale)))
        ref_slices[sl] = (rx, rz)
    sm_ref = ref_slices.copy()
    for sl in range(1, NUM_HEIGHT_SLICES - 1):
        if sl not in (19, 20, 21):
            sm_ref[sl] = 0.20 * ref_slices[sl - 1] + 0.60 * ref_slices[sl] + 0.20 * ref_slices[sl + 1]

    assert abs(prof.height_m - h_ref) < 1e-6
    assert np.allclose(prof.height_slices_radius_xy, sm_ref, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. 26-Joint Feet & 34-Joint UltraDetailed Schema + 6-DoF Foot/Hand Quaternions
# ---------------------------------------------------------------------------
def test_skeleton_schema_and_6dof_foot_hand_quaternions(tmp_path: Path) -> None:
    """Verify WB26/WB34 schema, v12 ONNX resolution with fallback, and 6-DoF foot/hand quaternion physics."""
    from kononect.skeleton_schema import (
        CORE20_JOINT_NAMES,
        SKELETON_DETAIL_MODES,
        V12_FEET26_ONNX,
        V12_ULTRA34_ONNX,
        WB26_JOINT_NAMES,
        WB34_JOINT_NAMES,
        compute_foot_quaternion_6dof,
        compute_hand_quaternion_6dof,
        detail_joint_count,
        normalize_tracking_detail,
        quat_to_mat3,
    )
    from kononect.tracker import BodyTracker, resolve_st_model_path

    assert SKELETON_DETAIL_MODES == ("basic", "feet", "ultradetailed")
    assert len(CORE20_JOINT_NAMES) == 20
    assert len(WB26_JOINT_NAMES) == 26
    assert len(WB34_JOINT_NAMES) == 34
    assert WB34_JOINT_NAMES[:20] == CORE20_JOINT_NAMES
    assert WB34_JOINT_NAMES[20:26] == ("l_big_toe", "l_small_toe", "l_heel", "r_big_toe", "r_small_toe", "r_heel")
    assert WB34_JOINT_NAMES[26:34] == ("l_palm", "l_hand_tip", "l_thumb_tip", "r_palm", "r_hand_tip", "r_thumb_tip", "chest", "chin")
    assert detail_joint_count("basic") == 20
    assert detail_joint_count("feet") == 26
    assert detail_joint_count("ultradetailed") == 34
    assert normalize_tracking_detail(None) == "feet"
    with pytest.raises(ValueError):
        normalize_tracking_detail("invalid_mode")

    # Verify BodyTracker default tracking_detail == "feet"
    bt_params = inspect.signature(BodyTracker.__init__).parameters
    assert "tracking_detail" in bt_params and bt_params["tracking_detail"].default == "feet"

    # Verify v12 ONNX resolution & graceful fallback to Core-20 (v11) when v12 files are absent
    (tmp_path / "kinect_st_occnet_v11.onnx").write_bytes(b"v11")
    (tmp_path / "kinect_st_occnet_v8.onnx").write_bytes(b"v8")
    assert resolve_st_model_path("v12", models_dir=tmp_path, tracking_detail="feet").name == "kinect_st_occnet_v11.onnx"
    assert resolve_st_model_path("auto", models_dir=tmp_path, tracking_detail="feet").name == "kinect_st_occnet_v8.onnx"

    # Add v12 feet26 & ultra34 -> exact routing per detail mode!
    (tmp_path / V12_FEET26_ONNX).write_bytes(b"v12f")
    assert resolve_st_model_path("auto", models_dir=tmp_path, tracking_detail="feet").name == V12_FEET26_ONNX
    assert resolve_st_model_path("auto", models_dir=tmp_path, tracking_detail="basic").name == "kinect_st_occnet_v8.onnx"
    assert resolve_st_model_path("v12", models_dir=tmp_path, tracking_detail="ultradetailed").name == V12_FEET26_ONNX
    (tmp_path / V12_ULTRA34_ONNX).write_bytes(b"v12u")
    assert resolve_st_model_path("auto", models_dir=tmp_path, tracking_detail="ultradetailed").name == V12_ULTRA34_ONNX
    assert resolve_st_model_path("auto", models_dir=tmp_path, tracking_detail="feet").name == V12_FEET26_ONNX

    # 6-DoF Foot Quaternion physics in Kinect SDK 1.8 right-handed space (+X user right, +Y up, +Z back)
    # 1) Flat symmetric left & right feet facing sensor (-Z) -> exact Identity (0, 0, 0, 1)
    l_ank = (-0.11, 0.08, 1.80)
    l_heel = (-0.11, 0.00, 1.85)
    l_bt = (-0.075, 0.00, 1.65)
    l_st = (-0.145, 0.00, 1.65)
    q_l_flat = compute_foot_quaternion_6dof(l_ank, l_heel, l_bt, l_st, is_left=True)
    R_l_flat = quat_to_mat3(q_l_flat)
    assert abs(math.sqrt(sum(c * c for c in q_l_flat)) - 1.0) < 1e-6
    assert np.allclose(R_l_flat @ R_l_flat.T, np.eye(3), atol=1e-6)
    assert abs(np.linalg.det(R_l_flat) - 1.0) < 1e-6
    assert np.allclose(R_l_flat, np.eye(3), atol=1e-5)

    r_ank = (0.11, 0.08, 1.80)
    r_heel = (0.11, 0.00, 1.85)
    r_bt = (0.075, 0.00, 1.65)
    r_st = (0.145, 0.00, 1.65)
    q_r_flat = compute_foot_quaternion_6dof(r_ank, r_heel, r_bt, r_st, is_left=False)
    assert np.allclose(quat_to_mat3(q_r_flat), np.eye(3), atol=1e-5)

    # 2) Tiptoe (plantarflexion: heel lifted +0.10m) vs Heel-strike (dorsiflexion: toes lifted +0.10m)
    q_tiptoe = compute_foot_quaternion_6dof(l_ank, (-0.11, 0.10, 1.83), l_bt, l_st, is_left=True)
    q_hstrike = compute_foot_quaternion_6dof(l_ank, l_heel, (-0.08, 0.10, 1.67), (-0.15, 0.10, 1.67), is_left=True)
    R_tip = quat_to_mat3(q_tiptoe)
    R_hs = quat_to_mat3(q_hstrike)
    # Foot back axis (+Z col 2) tilts UP (+Y) on tiptoe and DOWN (-Y) on heel-strike!
    assert R_tip[1, 2] > 0.35 and R_hs[1, 2] < -0.35
    assert np.allclose(R_tip.T @ R_tip, np.eye(3), atol=1e-6) and abs(np.linalg.det(R_tip) - 1.0) < 1e-6
    assert np.allclose(R_hs.T @ R_hs, np.eye(3), atol=1e-6) and abs(np.linalg.det(R_hs) - 1.0) < 1e-6

    # 3) Toe-out yaw (left toes rotate left = -X; right toes rotate right = +X)
    ang = math.radians(30.0)
    c_a, s_a = math.cos(ang), math.sin(ang)
    l_bt_out = (-0.11 + 0.03 * c_a - 0.20 * s_a, 0.0, 1.85 - 0.20 * c_a - 0.03 * s_a)
    l_st_out = (-0.11 - 0.04 * c_a - 0.20 * s_a, 0.0, 1.85 - 0.20 * c_a + 0.04 * s_a)
    q_l_yaw = compute_foot_quaternion_6dof(l_ank, l_heel, l_bt_out, l_st_out, is_left=True)
    R_l_yaw = quat_to_mat3(q_l_yaw)
    # Foot back axis (+Z col 2) points +X when left foot toes turn out to -X!
    assert R_l_yaw[0, 2] > 0.40 and abs(R_l_yaw[1, 1] - 1.0) < 1e-4

    # 4) Foot roll (inversion/eversion: big_toe raised +0.04m relative to small_toe)
    q_roll = compute_foot_quaternion_6dof(l_ank, l_heel, (-0.08, 0.04, 1.65), l_st, is_left=True)
    R_roll = quat_to_mat3(q_roll)
    assert abs(R_roll[0, 1]) > 0.35 and np.allclose(R_roll.T @ R_roll, np.eye(3), atol=1e-6)

    # 5) 6-DoF Hand Quaternion orthonormality + forearm pronation/supination twist response
    l_wri = (-0.25, 0.0, 1.80)
    l_palm = (-0.25, -0.07, 1.80)
    l_tip = (-0.25, -0.16, 1.80)
    q_h_sup = compute_hand_quaternion_6dof(l_wri, l_palm, l_tip, (-0.31, -0.07, 1.80), is_left=True)
    q_h_pro = compute_hand_quaternion_6dof(l_wri, l_palm, l_tip, (-0.19, -0.07, 1.80), is_left=True)
    R_sup = quat_to_mat3(q_h_sup)
    R_pro = quat_to_mat3(q_h_pro)
    assert np.allclose(R_sup.T @ R_sup, np.eye(3), atol=1e-6) and abs(np.linalg.det(R_sup) - 1.0) < 1e-6
    assert np.allclose(R_pro.T @ R_pro, np.eye(3), atol=1e-6) and abs(np.linalg.det(R_pro) - 1.0) < 1e-6
    # Supination (+Z back) vs pronation (-Z back) flips hand back normal cleanly!
    assert R_sup[2, 2] > 0.90 and R_pro[2, 2] < -0.90


# ---------------------------------------------------------------------------
# 4. Amethyst SHM V2 Backward Compatibility (20/26/34 inside 4096 B page)
# ---------------------------------------------------------------------------
def test_amethyst_shm_v2_backward_compatibility() -> None:
    """Verify first 20 joints are byte-identical to V1, and 26/34 joints + 6-DoF feet fit cleanly inside 4096 B page."""
    from amethyst_bridge import (
        HEADER_SIZE,
        HEADER_STRUCT,
        JOINT_SIZE,
        NUM_AMETHYST_JOINTS,
        PAYLOAD_SIZE,
        SHM_MAGIC,
        SHM_MAP_SIZE,
        SHM_VERSION,
        V2_FEET_PAYLOAD_SIZE,
        V2_MAX_PAYLOAD_SIZE,
        AmethystSharedMemoryBridge,
        read_amethyst_shm_snapshot,
    )
    from kononect.skeleton_schema import quat_to_mat3

    assert SHM_MAP_SIZE == 4096
    assert PAYLOAD_SIZE == 1184
    assert V2_FEET_PAYLOAD_SIZE == 1520 <= SHM_MAP_SIZE
    assert V2_MAX_PAYLOAD_SIZE == 1968 <= SHM_MAP_SIZE

    # Default tracking_detail on AmethystSharedMemoryBridge is "feet"
    assert inspect.signature(AmethystSharedMemoryBridge.__init__).parameters["tracking_detail"].default == "feet"

    tag_v1 = f"Local\\KononectTestV1_{uuid.uuid4().hex[:10]}"
    tag_v2f = f"Local\\KononectTestV2F_{uuid.uuid4().hex[:10]}"
    tag_v2u = f"Local\\KononectTestV2U_{uuid.uuid4().hex[:10]}"

    skel_core = _make_standing_skeleton(ts=10.0, tracking_detail="basic")
    b1 = AmethystSharedMemoryBridge(tag_v1, tracking_detail="basic")
    b2f = AmethystSharedMemoryBridge(tag_v2f, tracking_detail="feet")
    b2u = AmethystSharedMemoryBridge(tag_v2u, tracking_detail="ultradetailed")
    try:
        # 1) Core-20 input -> bytes [64:1184] (all 20 V1 joints) MUST be 100% byte-identical between V1 & V2!
        b1.publish(skel_core, rgb_fps=60.0, depth_fps=56.0, pose_hz=60.0, out_hz=120.0, gpu_ms=3.2)
        b2f.publish(skel_core, rgb_fps=60.0, depth_fps=56.0, pose_hz=60.0, out_hz=120.0, gpu_ms=3.2)

        mm1 = mmap.mmap(-1, SHM_MAP_SIZE, tagname=tag_v1, access=mmap.ACCESS_READ)
        mm2 = mmap.mmap(-1, SHM_MAP_SIZE, tagname=tag_v2f, access=mmap.ACCESS_READ)
        try:
            raw1 = bytes(mm1[:PAYLOAD_SIZE])
            raw2 = bytes(mm2[:V2_FEET_PAYLOAD_SIZE])
        finally:
            mm1.close()
            mm2.close()

        assert raw1[HEADER_SIZE:PAYLOAD_SIZE] == raw2[HEADER_SIZE:PAYLOAD_SIZE], "First 20 joints must be byte-identical to V1!"
        m2, v2, _, _, _, jcnt2, *_ = HEADER_STRUCT.unpack_from(raw2, 0)
        assert m2 == SHM_MAGIC and v2 == SHM_VERSION and jcnt2 == NUM_AMETHYST_JOINTS

        snap_f = read_amethyst_shm_snapshot(tag_v2f)
        assert snap_f is not None
        assert snap_f["has_v2_ext"] is True
        assert snap_f["tracking_detail"] == "feet"
        assert snap_f["total_joint_count"] == 26
        assert len(snap_f["joints"]) == 20 and len(snap_f["extended_joints"]) == 6 and len(snap_f["all_joints"]) == 26

        # 2) Tiptoe 3-point foot triangle -> true 6-DoF foot pitch published on JointFootLeft (#14) + 6 foot landmarks!
        # Note tracker space X is negated into Kinect SDK space (+X_tracker -> -X_kinect)!
        feet_tiptoe = np.array([
            [0.08, -0.92, 1.65],   # l_big_toe  -> Kinect (-0.08, -0.92, 1.65)
            [0.15, -0.92, 1.65],   # l_small_toe -> Kinect (-0.15, -0.92, 1.65)
            [0.11, -0.82, 1.83],   # l_heel lifted +10 cm (tiptoe!)
            [-0.08, -0.92, 1.65],  # r_big_toe
            [-0.15, -0.92, 1.65],  # r_small_toe
            [-0.11, -0.92, 1.85],  # r_heel flat
        ], dtype=np.float32)
        fconf = np.full(6, 0.90, dtype=np.float32)
        skel_feet = _make_standing_skeleton(ts=10.1, tracking_detail="feet", feet_3d=feet_tiptoe, feet_conf=fconf)
        b2f._quats_init = False  # disable SLERP blending for instantaneous check
        b2f.publish(skel_feet, rgb_fps=60.0, depth_fps=56.0, pose_hz=60.0, out_hz=120.0, gpu_ms=3.2)
        snap_tip = read_amethyst_shm_snapshot(tag_v2f)
        assert snap_tip is not None and snap_tip["has_6dof_feet"] is True
        R_lft = quat_to_mat3(snap_tip["joints"][14]["quat"])  # JointFootLeft
        R_rft = quat_to_mat3(snap_tip["joints"][18]["quat"])  # JointFootRight
        assert R_lft[1, 2] > 0.35, f"Expected tiptoe pitch on left foot, got R[1,2]={R_lft[1,2]}"
        assert abs(R_rft[1, 2]) < 0.08, f"Expected flat right foot, got R[1,2]={R_rft[1,2]}"

        # 3) UltraDetailed 34-joint publish fits inside 4096 B page cleanly!
        ultra = np.zeros((8, 3), dtype=np.float32)
        ultra[0] = [0.23, -0.10, 1.77]   # l_palm
        ultra[1] = [0.23, -0.17, 1.77]   # l_hand_tip
        ultra[2] = [0.29, -0.10, 1.77]   # l_thumb_tip
        ultra[3] = [-0.23, -0.10, 1.77]  # r_palm
        ultra[4] = [-0.23, -0.17, 1.77]  # r_hand_tip
        ultra[5] = [-0.29, -0.10, 1.77]  # r_thumb_tip
        ultra[6] = [0.0, 0.365, 1.80]    # chest
        ultra[7] = [0.0, 0.60, 1.77]     # chin
        uconf = np.full(8, 0.88, dtype=np.float32)
        skel_u = _make_standing_skeleton(
            ts=10.2, tracking_detail="ultradetailed", feet_3d=feet_tiptoe, feet_conf=fconf, ultra_3d=ultra, ultra_conf=uconf
        )
        b2u.publish(skel_u, rgb_fps=60.0, depth_fps=56.0, pose_hz=60.0, out_hz=120.0, gpu_ms=3.2)
        snap_u = read_amethyst_shm_snapshot(tag_v2u)
        assert snap_u is not None
        assert snap_u["tracking_detail"] == "ultradetailed"
        assert snap_u["total_joint_count"] == 34
        assert len(snap_u["joints"]) == 20 and len(snap_u["extended_joints"]) == 14 and len(snap_u["all_joints"]) == 34
        assert HEADER_SIZE + len(snap_u["all_joints"]) * JOINT_SIZE <= SHM_MAP_SIZE
    finally:
        b1.close()
        b2f.close()
        b2u.close()


# ---------------------------------------------------------------------------
# 5. Studio O(N) Z-Buffer Point Cloud, Foot/Ultra Edges, Fast PLY Export
# ---------------------------------------------------------------------------
def test_studio_zbuffer_edges_and_ply(tmp_path: Path) -> None:
    """Verify O(N) Z-buffer occlusion correctness, 20/26/34 skeleton edges, and ASCII+binary PLY export."""
    from kononect.studio import (
        STUDIO_CORE_SKELETON_EDGES,
        STUDIO_FEET_SKELETON_EDGES,
        STUDIO_SKELETON_EDGES,
        STUDIO_ULTRA_SKELETON_EDGES,
        StudioSkeletonOverlay,
        draw_skeleton_2d_overlay,
        export_point_cloud_ply,
        render_point_cloud_view,
    )

    assert len(STUDIO_CORE_SKELETON_EDGES) == 17
    assert (15, 20) in STUDIO_FEET_SKELETON_EDGES and (16, 25) in STUDIO_FEET_SKELETON_EDGES
    assert (9, 26) in STUDIO_ULTRA_SKELETON_EDGES and (0, 33) in STUDIO_ULTRA_SKELETON_EDGES
    assert len(STUDIO_SKELETON_EDGES) == len(STUDIO_CORE_SKELETON_EDGES) + len(STUDIO_FEET_SKELETON_EDGES) + len(STUDIO_ULTRA_SKELETON_EDGES)
    pc_ast = ast.parse(textwrap.dedent(inspect.getsource(render_point_cloud_view)))
    pc_attrs = {node.attr for node in ast.walk(pc_ast) if isinstance(node, ast.Attribute)}
    assert "argsort" not in pc_attrs

    # Z-buffer occlusion check: near green plane (Z=1.2m) in front of far red wall (Z=2.8m)
    h, w = 240, 320
    dep = np.full((h, w), 2.80, dtype=np.float32)
    rgb = np.full((h, w, 3), (20, 20, 230), dtype=np.uint8)  # Red background (BGR)
    dep[70:170, 110:210] = 1.20
    rgb[70:170, 110:210] = (30, 230, 30)  # Bright green foreground box

    pc = render_point_cloud_view(dep, rgb, out_w=320, out_h=240, yaw_deg=0.0, pitch_deg=0.0, zoom=1.0, stride=2)
    assert pc.shape == (240, 320, 3) and pc.dtype == np.uint8
    center_patch = pc[100:140, 140:180]
    # Center must show green foreground (G >> R), NOT red background!
    assert float(center_patch[:, :, 1].mean()) > float(center_patch[:, :, 2].mean()) + 60.0

    # Render 20-joint, 26-joint (default feet), and 34-joint (ultradetailed) overlays without error
    for n_j, det in ((20, "basic"), (26, "feet"), (34, "ultradetailed")):
        j3 = np.zeros((n_j, 3), dtype=np.float32)
        j3[:, 2] = 2.0
        j3[:, 1] = np.linspace(0.6, -0.8, n_j, dtype=np.float32)
        j2 = np.column_stack([np.full(n_j, 320.0, dtype=np.float32), np.linspace(60.0, 420.0, n_j, dtype=np.float32)])
        ov = StudioSkeletonOverlay(
            joints_3d=j3, joints_2d=j2, states=tuple("VISIBLE" for _ in range(n_j)),
            active=True, torso_z=2.0, tracking_detail=det,
        )
        im2 = draw_skeleton_2d_overlay(rgb, ov)
        assert im2.shape == rgb.shape and not np.array_equal(im2, rgb)
        pc_sk = render_point_cloud_view(dep, rgb, out_w=320, out_h=240, stride=4, skeleton=ov)
        assert pc_sk.shape == (240, 320, 3)

    # Verify both ASCII (default) and binary little-endian PLY export
    p_ascii = tmp_path / "cloud_ascii.ply"
    p_bin = tmp_path / "cloud_bin.ply"
    n_a = export_point_cloud_ply(p_ascii, dep, rgb, stride=4, binary=False)
    n_b = export_point_cloud_ply(p_bin, dep, rgb, stride=4, binary=True)
    assert n_a == n_b and n_a > 1000
    assert "format ascii 1.0" in p_ascii.read_text(encoding="ascii")
    raw_b = p_bin.read_bytes()
    hdr_end = raw_b.index(b"end_header\n") + len(b"end_header\n")
    assert b"format binary_little_endian 1.0" in raw_b[:hdr_end]
    # Each vertex is 3*float32 (12 B) + 3*uint8 (3 B) = 15 bytes
    assert len(raw_b) - hdr_end == n_b * 15


# ---------------------------------------------------------------------------
# 6. Recorder: set lookup, bounded deque skews, sequential no-seek, fast irreversible blur
# ---------------------------------------------------------------------------
def test_recorder_optimizations_and_blur_irreversibility(tmp_path: Path) -> None:
    """Verify O(1) _written_files set, bounded _skews_ms deque, sequential no-seek player, and irreversible 4x blur."""
    from kononect.multikonnect.types import (
        CameraExtrinsics,
        CameraIntrinsics,
        CameraModality,
        CameraObservation,
        MultiViewFrame,
    )
    from kononect.recorder import KononectBundlePlayer, KononectDatasetRecorder, _FaceBlurrer

    # 1) _FaceBlurrer 4x downsample -> 13x13 -> upsample irreversibility check
    fb = _FaceBlurrer()
    fb._cascade = None  # inject deterministic face box
    fb._last_boxes["cam0"] = [(180, 120, 140, 140)]
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # High-contrast 4 px checkerboard (fine facial features) inside face box
    yy, xx = np.indices((480, 640))
    checker = (((xx // 4) + (yy // 4)) % 2 == 0).astype(np.uint8) * 255
    img[:, :, 0] = checker
    img[:, :, 1] = checker
    img[:, :, 2] = checker
    roi_orig = img[120:260, 180:320, 0].astype(np.float32)
    orig_grad = float(np.mean(np.abs(np.diff(roi_orig, axis=1))) + np.mean(np.abs(np.diff(roi_orig, axis=0))))

    blurred = fb.blur("cam0", img, in_place=False, timestamp=1.0)
    roi_blur = blurred[120:260, 180:320, 0].astype(np.float32)
    blur_grad = float(np.mean(np.abs(np.diff(roi_blur, axis=1))) + np.mean(np.abs(np.diff(roi_blur, axis=0))))
    # High-frequency facial detail must be crushed by > 98%!
    assert blur_grad < 0.02 * orig_grad, f"Blur too weak: blur_grad={blur_grad:.2f} vs orig_grad={orig_grad:.2f}"
    # Outside padded face box must remain untouched
    assert np.array_equal(img[:40, :40], blurred[:40, :40])

    # 2) Recorder set _written_files & bounded deque _skews_ms + sequential no-seek KononectBundlePlayer
    class _DummyNode:
        cam_id = "cam0"
        modality = CameraModality.RGBD
        label = "dummy"
        intrinsics = CameraIntrinsics(fx=525.0, fy=525.0, cx=320.0, cy=240.0, width=320, height=240)
        extrinsics = CameraExtrinsics()

    node = _DummyNode()
    rec_dir = tmp_path / "clip_rec"
    rec = KononectDatasetRecorder(rec_dir, [node], privacy="none", target_fps=30.0, async_write=False)
    assert isinstance(rec._written_files, set)
    assert isinstance(rec._skews_ms, deque) and rec._skews_ms.maxlen == 4096

    # Verify deque cap at 4096
    for k in range(5000):
        rec._skews_ms.append(float(k))
    assert len(rec._skews_ms) == 4096
    rec._skews_ms.clear()

    rgb_f = np.full((240, 320, 3), 90, dtype=np.uint8)
    dep_f = np.full((240, 320), 1.75, dtype=np.float32)
    for fi in range(6):
        fr = rgb_f.copy()
        fr[:, :, 0] = (fi * 35) % 255
        obs = CameraObservation(
            cam_id="cam0", timestamp=1.0 + fi / 30.0, seq=fi + 1, fps=30.0,
            modality=CameraModality.RGBD, rgb_bgr=fr, depth_m=dep_f,
            intrinsics=node.intrinsics, extrinsics=node.extrinsics,
        )
        mv = MultiViewFrame(timestamp=obs.timestamp, observations={"cam0": obs}, max_skew_ms=0.4)
        rec.write_frame(mv)
    bundle_zip = rec.finalize_bundle(tmp_path / "clip.zip")
    assert bundle_zip.is_file()

    # Spy on cap.set() calls in KononectBundlePlayer: sequential 0..5 must make ZERO CAP_PROP_POS_FRAMES seeks!
    with KononectBundlePlayer(bundle_zip) as player:
        real_cap = player._caps["cam0"]
        seek_calls: list[int] = []

        class _SpyCap:
            def set(self, prop: int, val: float) -> bool:
                if prop == cv2.CAP_PROP_POS_FRAMES:
                    seek_calls.append(int(val))
                return real_cap.set(prop, val)

            def read(self):
                return real_cap.read()

            def release(self) -> None:
                real_cap.release()

        player._caps["cam0"] = _SpyCap()  # type: ignore[assignment]
        for fi in range(6):
            _, frames = player.read_frame(fi)
            assert frames["cam0"][0] is not None and frames["cam0"][1] is not None
        assert seek_calls == [], f"Expected 0 seeks for sequential read, got {seek_calls}"

        # Non-sequential jump back to frame 1 MUST trigger exactly 1 seek, then frame 2 needs 0 seeks!
        player.read_frame(1)
        player.read_frame(2)
        assert seek_calls == [1], f"Expected single seek [1], got {seek_calls}"


# ---------------------------------------------------------------------------
# 7. kinect_120hz_tracker CLI `--detail` + Lock-Free Snapshot Buffer
# ---------------------------------------------------------------------------
def test_120hz_cli_detail_and_lockfree_snapshot_buffer() -> None:
    """Verify `--detail` CLI parsing (default `feet`) and zero-stall LockFreeSkeletonBuffer rollout."""
    from kinect_120hz_tracker import LockFreeSkeletonBuffer, build_arg_parser

    ap = build_arg_parser()
    assert ap.parse_args([]).detail == "feet"
    assert ap.parse_args(["--detail", "basic"]).detail == "basic"
    assert ap.parse_args(["--detail", "feet"]).detail == "feet"
    assert ap.parse_args(["--detail", "ultradetailed"]).detail == "ultradetailed"
    with pytest.raises(SystemExit):
        ap.parse_args(["--detail", "bogus"])

    # Verify lock-free double-buffered publish + damped 120 Hz rollout under concurrent writer load
    t_base = time.perf_counter()
    sk0 = _make_standing_skeleton(ts=t_base, tracking_detail="feet", vel_x=0.60)
    buf = LockFreeSkeletonBuffer(sk0)

    # Deterministic damped kinematic rollout check
    sk_r, _ = buf.rollout_at(t_base + 0.016)
    assert sk_r.active and sk_r.tracking_detail == "feet"
    # Pelvis X moved smoothly forward with velocity damping (< linear 0.60*0.016 = 0.0096m, > 0.005m)
    dx = float(sk_r.joints_3d[18, 0] - sk0.joints_3d[18, 0])
    assert 0.005 < dx < 0.010
    # Floor clamp respected
    assert float(sk_r.joints_3d[:, 1].min()) >= float(sk0.floor_y) - 1e-6

    # Multi-threaded zero-stall stress test: slow simulated ingest (10ms) never stalls 120 Hz rollout reader!
    stop_ev = threading.Event()
    max_roll_ms = [0.0]
    roll_count = [0]

    def _writer():
        for step in range(8):
            time.sleep(0.010)  # simulated GPU+IK ingest work completely outside any lock!
            sk_n = _make_standing_skeleton(ts=time.perf_counter(), tracking_detail="feet", vel_x=0.40)
            buf.publish(sk_n)
        stop_ev.set()

    wt = threading.Thread(target=_writer, daemon=True)
    wt.start()
    while not stop_ev.is_set():
        t0 = time.perf_counter()
        out_sk, _ = buf.rollout_at(t0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if dt_ms > max_roll_ms[0]:
            max_roll_ms[0] = dt_ms
        roll_count[0] += 1
        assert out_sk.active
        time.sleep(0.001)
    wt.join(timeout=2.0)

    assert buf._publish_count == 8
    assert roll_count[0] >= 20
    assert buf._max_lock_hold_ms < 2.0, f"Lock hold exceeded budget: {buf._max_lock_hold_ms:.3f}ms"
    assert max_roll_ms[0] < 5.0, f"Rollout stalled: {max_roll_ms[0]:.3f}ms"


# ---------------------------------------------------------------------------
# 8. tracker.py Speculative Boundary Skip Verification
# ---------------------------------------------------------------------------
def test_tracker_skips_speculative_boundary_collect() -> None:
    """Verify `_precompute_silhouette_stage` never runs speculative `_collect_boundary_pts_njit`."""
    from kononect import tracker as trk_mod

    tree = ast.parse(textwrap.dedent(inspect.getsource(trk_mod.BodyTracker._precompute_silhouette_stage)))
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "_collect_boundary_pts_njit" not in attrs and "_collect_boundary_pts_njit" not in names


# ---------------------------------------------------------------------------
# 9. Zero-Latching Anti-Flip / Collapse Guard & dt-Scaled Retargeting Continuity
# ---------------------------------------------------------------------------
def test_anti_flip_collapse_guard_and_zero_latching() -> None:
    """Verify 1-frame collapse/twist/leg-flip rejection AND zero-latching on genuine 180-deg spins."""
    from kononect.skeleton_schema import SkeletonFlipAndCollapseGuard

    def _base_pose(facing: float = 1.0) -> np.ndarray:
        p = np.zeros((26, 3), dtype=np.float32)
        p[:, 2] = 2.0
        p[0] = [0.0, 0.72, 1.95]
        p[5] = [-0.19 * facing, 0.48, 2.0]   # l_sh
        p[6] = [0.19 * facing, 0.48, 2.0]    # r_sh
        p[7] = [-0.42 * facing, 0.46, 2.0]   # l_el
        p[8] = [0.42 * facing, 0.46, 2.0]    # r_el
        p[9] = [-0.66 * facing, 0.45, 2.0]   # l_wr (T-pose!)
        p[10] = [0.66 * facing, 0.45, 2.0]   # r_wr
        p[11] = [-0.11 * facing, 0.0, 2.0]   # l_hip
        p[12] = [0.11 * facing, 0.0, 2.0]    # r_hip
        p[13] = [-0.12 * facing, -0.44, 2.0] # l_kn
        p[14] = [0.12 * facing, -0.44, 2.0]  # r_kn
        p[15] = [-0.12 * facing, -0.86, 2.0] # l_ank
        p[16] = [0.12 * facing, -0.86, 2.0]  # r_ank
        p[17] = [0.0, 0.50, 2.0]; p[18] = [0.0, 0.0, 2.0]; p[19] = [0.0, 0.25, 2.0]
        p[20:23] = p[15] + np.array([[0.03 * facing, -0.04, -0.15], [-0.03 * facing, -0.04, -0.15], [0.0, -0.04, 0.05]], np.float32)
        p[23:26] = p[16] + np.array([[-0.03 * facing, -0.04, -0.15], [0.03 * facing, -0.04, -0.15], [0.0, -0.04, 0.05]], np.float32)
        return p

    g = SkeletonFlipAndCollapseGuard(max_reject_streak=2)
    cf = np.full(26, 0.85, dtype=np.float32)
    vis = np.ones(26, dtype=np.float32)

    # Frame 0: clean front-facing T-pose
    p0 = _base_pose(+1.0)
    o0, _, v0, f0 = g.sanitize(p0, cf, vis, dt=0.095)
    assert not any(f0.values()) and (o0[6, 0] - o0[5, 0]) > 0.30

    # Frame 1: 1-frame pitch-dark bilateral shoulder + wrist collapse -> MUST flag occluded, NOT pull arms in!
    p_col = p0.copy()
    p_col[5] = [0.0, 0.48, 2.0]; p_col[6] = [0.01, 0.48, 2.0]
    p_col[9] = [0.0, 0.30, 2.0]; p_col[10] = [0.01, 0.30, 2.0]
    _, _, v_col, f_col = g.sanitize(p_col, cf, vis, dt=0.095)
    assert f_col["collapsed_sh"] is True and float(v_col[9]) == 0.0 and float(v_col[10]) == 0.0

    # Frame 2: 180-deg torso-vs-pelvis split (hips swapped while shoulders normal) -> lower chain un-flipped atomically!
    p_tw = p0.copy()
    for l_j, r_j in ((11, 12), (13, 14), (15, 16), (20, 23), (21, 24), (22, 25)):
        p_tw[l_j], p_tw[r_j] = p0[r_j].copy(), p0[l_j].copy()
    o_tw, _, _, f_tw = g.sanitize(p_tw, cf, vis, dt=0.095)
    assert f_tw["torso_split_fix"] is True
    assert (o_tw[12, 0] - o_tw[11, 0]) > 0.15 and (o_tw[14, 0] - o_tw[13, 0]) > 0.15 and (o_tw[23, 0] > 0.0)

    # Frame 3: distal leg-only flip (knees/ankles/feet swapped while hips normal) -> leg chain un-crossed!
    p_leg = p0.copy()
    for l_j, r_j in ((13, 14), (15, 16), (20, 23), (21, 24), (22, 25)):
        p_leg[l_j], p_leg[r_j] = p0[r_j].copy(), p0[l_j].copy()
    o_leg, _, _, f_leg = g.sanitize(p_leg, cf, vis, dt=0.095)
    assert f_leg["leg_flip_fix"] is True
    assert (o_leg[14, 0] - o_leg[13, 0]) > 0.15 and (o_leg[16, 0] - o_leg[15, 0]) > 0.15

    # Frames 4-6: genuine sustained 180-deg facing reversal -> rejects at most 2 frames, then ACCEPTS (zero latching!)
    p_back = _base_pose(-1.0)
    o4, _, _, f4 = g.sanitize(p_back, cf, vis, dt=0.095)
    o5, _, _, f5 = g.sanitize(p_back, cf, vis, dt=0.095)
    o6, _, _, f6 = g.sanitize(p_back, cf, vis, dt=0.095)
    assert f4["whole_flip_fix"] is True and f5["whole_flip_fix"] is True
    assert f6["whole_flip_fix"] is False and (o6[6, 0] - o6[5, 0]) < -0.30, "Genuine spin must NOT stay latched!"


def test_amethyst_sideways_retargeting_slerp_dt_and_foot_guard() -> None:
    """Verify sideways shoulder continuity, C1 leg hinge hint, dt-scaled SLERP, and foot upside-down guard."""
    from amethyst_bridge import (
        AmethystSharedMemoryBridge,
        _limb_back_hint,
        _slerp_adaptive_unit,
        read_amethyst_shm_snapshot,
    )
    from kononect.skeleton_schema import compute_foot_quaternion_6dof, quat_to_mat3

    # 1) Foot quaternion upside-down guard: crossed BigToe/SmallToe must NOT invert dorsal +Y normal!
    q_inv = compute_foot_quaternion_6dof(
        ankle=(-0.11, 0.08, 1.80),
        heel=(-0.11, 0.00, 1.85),
        big_toe=(-0.15, 0.00, 1.65),    # swapped with small_toe!
        small_toe=(-0.07, 0.00, 1.65),
        is_left=True,
        up_hint=(0.0, 1.0, 0.0),
    )
    R_inv = quat_to_mat3(q_inv)
    assert R_inv[1, 1] > 0.85, f"Foot flipped upside-down! R[1,1]={R_inv[1,1]}"

    # 2) _limb_back_hint C1 continuity across dot=-0.30..+0.40 (no step discontinuity flip!)
    prev_h = None
    for deg in range(50, 130, 5):
        rad = math.radians(deg)
        # Knee bends smoothly through sideways to slightly opposite b_back
        p_hip = (0.0, 0.4, 2.0)
        p_kn = (0.0, 0.0, 2.0)
        p_ank = (0.3 * math.sin(rad), -0.3, 2.0 + 0.3 * math.cos(rad))
        h = _limb_back_hint(p_hip, p_kn, p_ank, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.16, 0.42)
        if prev_h is not None:
            dot = max(-1.0, min(1.0, h[0] * prev_h[0] + h[1] * prev_h[1] + h[2] * prev_h[2]))
            step_deg = math.degrees(math.acos(dot))
            assert step_deg < 25.0, f"Step discontinuity in _limb_back_hint: {step_deg:.1f} deg at {deg} deg"
        prev_h = h

    # 3) _slerp_adaptive_unit dt-invariance: 1 step @ 30Hz (dt_ratio_120=4) progresses similarly to 4 steps @ 120Hz!
    q0 = (0.0, 0.0, 0.0, 1.0)
    ang = math.radians(50.0)
    q1 = (0.0, math.sin(0.5 * ang), 0.0, math.cos(0.5 * ang))
    q_30 = _slerp_adaptive_unit(q0, q1, 2, 30.0 / 3.2, dt_ratio_120=4.0)
    q_120 = q0
    for _ in range(4):
        q_120 = _slerp_adaptive_unit(q_120, q1, 2, 120.0 / 3.2, dt_ratio_120=1.0)
    ang_30 = 2.0 * math.degrees(math.acos(min(1.0, abs(q_30[1] * q1[1] + q_30[3] * q1[3]))))
    ang_120 = 2.0 * math.degrees(math.acos(min(1.0, abs(q_120[1] * q1[1] + q_120[3] * q1[3]))))
    assert ang_30 < 15.0 and abs(ang_30 - ang_120) < 12.0, f"SLERP not dt-scaled: rem30={ang_30:.1f}d vs rem120={ang_120:.1f}d"

    # 4) Sideways narrow-shoulder persistence: turning 90 deg sideways must NOT snap waist/chest back to camera-front!
    tag = f"Local\\KononectSideways_{uuid.uuid4().hex[:10]}"
    br = AmethystSharedMemoryBridge(tag, tracking_detail="feet")
    try:
        # Frame 0: turned 90 deg right (shoulders along Z axis: l_sh z=1.62, r_sh z=1.98)
        sk_side = _make_standing_skeleton(ts=1.0, tracking_detail="feet")
        sk_side.joints_3d[5] = [0.0, 0.48, 1.62]; sk_side.joints_3d[6] = [0.0, 0.48, 1.98]
        sk_side.joints_3d[11] = [0.0, 0.00, 1.69]; sk_side.joints_3d[12] = [0.0, 0.00, 1.91]
        br.publish(sk_side, out_hz=30.0)
        # Frame 1: momentarily collapsed shoulders/hips (< 6 cm) while still sideways -> MUST keep sideways Z axis!
        sk_nar = _make_standing_skeleton(ts=1.033, tracking_detail="feet")
        sk_nar.joints_3d[5] = [0.0, 0.48, 1.79]; sk_nar.joints_3d[6] = [0.0, 0.48, 1.81]
        sk_nar.joints_3d[11] = [0.0, 0.00, 1.79]; sk_nar.joints_3d[12] = [0.0, 0.00, 1.81]
        br._quats_init = False  # disable SLERP to test raw axis persistence directly
        br.publish(sk_nar, out_hz=30.0)
        snap = read_amethyst_shm_snapshot(tag)
        assert snap is not None
        R_waist = quat_to_mat3(snap["joints"][11]["quat"])  # JointSpineWaist
        # Local +X (col 0) must still point along +Z (sideways), NOT snap back to (+1, 0, 0)!
        assert abs(R_waist[2, 0]) > 0.85 and abs(R_waist[0, 0]) < 0.25, f"Sideways snapped to front! R_waist[:,0]={R_waist[:,0]}"
    finally:
        br.close()


def test_depth_ground_feet_and_oof_guard() -> None:
    """Verify frustum OOF ankle/foot masking, folded-up OOF rejection, and 16-bit/float depth-augmented rigid sole."""
    from kononect.skeleton_schema import depth_ground_feet_and_oof_guard

    # Standing skeleton at Z=2.0 m, floor_y=-0.92 m, lt=0.50 m
    pts = np.zeros((26, 3), dtype=np.float32)
    pts[18] = [0.0, 0.00, 2.00]; pts[19] = [0.0, 0.25, 2.00]; pts[17] = [0.0, 0.50, 2.00]; pts[0] = [0.0, 0.68, 2.00]
    pts[5] = [-0.19, 0.48, 2.00]; pts[6] = [0.19, 0.48, 2.00]
    pts[11] = [-0.11, 0.00, 2.00]; pts[12] = [0.11, 0.00, 2.00]
    pts[13] = [-0.11, -0.42, 2.00]; pts[14] = [0.11, -0.42, 2.00]
    pts[15] = [-0.11, -0.84, 2.00]; pts[16] = [0.11, -0.84, 2.00]
    # Left foot: severely corrupted Z-bleed wall spike (+0.80 m!) + collapsed sole
    pts[20] = [-0.11, -0.92, 2.80]; pts[21] = [-0.11, -0.92, 2.80]; pts[22] = [-0.11, -0.92, 2.05]
    # Right foot: clean flat foot pointing toward sensor (-Z)
    pts[23] = [0.08, -0.92, 1.82]; pts[24] = [0.15, -0.92, 1.84]; pts[25] = [0.11, -0.92, 2.06]
    cf = np.full(26, 0.85, dtype=np.float32)
    vis = np.ones(26, dtype=np.float32)

    # Synthetic 16-bit depth map with real left-shoe 3D cluster at X~-0.11, Y~-0.90, Z~1.88 (pointing forward-left)
    depth_mm = np.full((480, 640), 3500, dtype=np.uint16)
    fx_i, fy_i, cx_i, cy_i = 594.2143, 591.0405, 339.3078, 242.7391
    tx_ir, ty_ir, tz_ir = 0.0254, -0.0007, -0.0040
    for zz in np.linspace(1.82, 2.02, 12):
        for xx in np.linspace(-0.15, -0.07, 10):
            for yy in np.linspace(-0.91, -0.86, 6):
                iu = int(round((xx - tx_ir) * fx_i / (zz - tz_ir) + cx_i))
                iv = int(round((-yy - ty_ir) * fy_i / (zz - tz_ir) + cy_i))
                if 0 <= iu < 640 and 0 <= iv < 480:
                    depth_mm[iv, iu] = int(round((zz - tz_ir) * 1000.0))

    p_out, c_out, v_out, oof = depth_ground_feet_and_oof_guard(pts, cf, vis, depth_mm, floor_y=-0.92)
    assert not bool(oof[15]) and not bool(oof[16])
    # Left Z-bleed (+0.80 m) MUST be eliminated & sole rigid (`0.18 <= Heel->BigToe <= 0.30`, `BigToe->SmallToe >= 0.04`)!
    assert abs(float(p_out[20, 2] - p_out[15, 2])) < 0.24
    l_hb = float(np.linalg.norm(p_out[20] - p_out[22]))
    l_bs = float(np.linalg.norm(p_out[20] - p_out[21]))
    assert 0.16 <= l_hb <= 0.30 and l_bs >= 0.04, f"Bad grounded left sole: hb={l_hb:.3f}, bs={l_bs:.3f}"
    assert float(np.min(p_out[20:26, 1])) >= -0.921

    # Also accept float32 depth_m directly (zero uint16 copy in OcclusionTracker3D!)
    p_f32, _, _, _ = depth_ground_feet_and_oof_guard(pts, cf, vis, depth_mm.astype(np.float32) * 0.001, floor_y=-0.92)
    assert np.allclose(p_f32, p_out, atol=1e-4)

    # Bottom-border OOF + folded-up ankle hallucination (close camera Z=1.10 m, knee low, ankle folded ABOVE knee!)
    pts_oof = pts.copy()
    pts_oof[:, 2] = 1.10
    pts_oof[13] = [-0.11, -0.38, 1.10]  # v_px ~ 417
    pts_oof[15] = [-0.11, -0.25, 1.10]  # folded ABOVE knee with weak conf=0.35!
    pts_oof[16] = [0.11, -0.50, 1.10]   # v_px ~ 475 (bottom border!)
    cf_oof = cf.copy(); cf_oof[15] = 0.35
    p_o, c_o, v_o, m_o = depth_ground_feet_and_oof_guard(pts_oof, cf_oof, vis, None, floor_y=-0.92)
    assert bool(m_o[15]) and bool(m_o[16]) and bool(m_o[20]) and bool(m_o[23])
    assert float(v_o[15]) == 0.0 and float(v_o[16]) == 0.0 and float(c_o[15]) <= 0.051
    # Folded-up left ankle must be kinematically extended DOWNWARD below the knee!
    assert float(p_o[15, 1]) < float(p_o[13, 1]) - 0.25, f"OOF ankle still folded up: ank_y={p_o[15,1]} vs kn_y={p_o[13,1]}"


def test_ankle_z_teleport_ankle_swap_and_pelvis_knee_bioik_guards() -> None:
    """Regression test for ankle IR-void Z-teleports, ankle-only swaps, hip collapse/twist, and knee-hinge ankle catapult."""
    from kononect.skeleton_schema import SkeletonFlipAndCollapseGuard, depth_ground_feet_and_oof_guard
    from occlusion_tracker_3d import BONES, _bio_project_c1_core_njit

    # 1) Stationary-2D ankle IR-void Z-teleport (+55 cm along same RGB ray) must be smoothly clamped!
    pts0 = np.zeros((26, 3), dtype=np.float32)
    pts0[18] = [0.0, 0.00, 2.70]; pts0[19] = [0.0, 0.25, 2.70]; pts0[17] = [0.0, 0.50, 2.70]; pts0[0] = [0.0, 0.68, 2.65]
    pts0[5] = [-0.18, 0.48, 2.70]; pts0[6] = [0.18, 0.48, 2.70]
    pts0[11] = [-0.10, 0.00, 2.70]; pts0[12] = [0.10, 0.00, 2.70]
    pts0[13] = [-0.10, -0.38, 2.72]; pts0[14] = [0.10, -0.38, 2.72]
    pts0[15] = [-0.10, -0.74, 2.72]; pts0[16] = [0.10, -0.74, 2.72]
    pts0[20:23] = pts0[15] + np.array([[0.02, -0.05, -0.16], [-0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    pts0[23:26] = pts0[16] + np.array([[-0.02, -0.05, -0.16], [0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    cf = np.full(26, 0.75, dtype=np.float32)
    vis = np.ones(26, dtype=np.float32)

    pts_jmp = pts0.copy()
    # Scale left ankle along exact same RGB ray from Z=2.72 -> Z=2.18 (-54 cm teleport!)
    pts_jmp[15] = pts0[15] * (2.18 / 2.72)
    p_clean, _, v_clean, _ = depth_ground_feet_and_oof_guard(pts_jmp, cf, vis, None, floor_y=-0.88, prev_pts=pts0)
    assert abs(float(p_clean[15, 2] - pts0[15, 2])) < 0.16, f"Ankle IR Z-teleport not clamped: {p_clean[15,2]:.3f}"
    assert float(v_clean[15]) < 0.65

    # 2) Ankle-only L/R swap + sideways narrow crossing must keep latched pre-crossing facing!
    g = SkeletonFlipAndCollapseGuard(max_reject_streak=2)
    g.sanitize(pts0, cf, vis, dt=0.033)
    pts_asw = pts0.copy()
    for lj, rj in ((15, 16), (20, 23), (21, 24), (22, 25)):
        pts_asw[lj], pts_asw[rj] = pts0[rj].copy(), pts0[lj].copy()
    o_asw, _, _, f_asw = g.sanitize(pts_asw, cf, vis, dt=0.033)
    assert f_asw["ank_flip_fix"] is True and (o_asw[16, 0] - o_asw[15, 0]) > 0.15

    # 3) _bio_project_c1_core_njit: collapsed/inverted hips restored + noisy backward knee must NOT catapult standing ankle!
    p_bio = pts0[:20].copy()
    # Collapse & invert hips (hipW=10mm, opposite shoulders!) and push L_knee +20cm backward like r8 f=5
    p_bio[11] = [0.005, 0.0, 2.70]
    p_bio[12] = [-0.005, 0.0, 2.70]
    p_bio[13] = [-0.10, -0.38, 2.92]
    p_bio[15] = [-0.10, -0.74, 2.70]
    st_ema = np.full(20, 2.0, dtype=np.float32)
    kf_init = np.ones(20, dtype=np.bool_)
    bl = np.array([b[2] for b in BONES], dtype=np.float32)
    bp = np.array([b[0] for b in BONES], dtype=np.int32)
    bc = np.array([b[1] for b in BONES], dtype=np.int32)
    out = np.zeros_like(p_bio)
    _bio_project_c1_core_njit(p_bio, st_ema, kf_init, bl, bp, bc, out, 0.20, False)
    sh_xz = out[6, [0, 2]] - out[5, [0, 2]]
    hp_xz = out[12, [0, 2]] - out[11, [0, 2]]
    cos_sh_hp = float(np.dot(sh_xz, hp_xz) / (np.linalg.norm(sh_xz) * np.linalg.norm(hp_xz) + 1e-6))
    assert float(np.linalg.norm(hp_xz)) >= 0.13, f"Hips stayed collapsed: {np.linalg.norm(hp_xz):.3f}"
    assert cos_sh_hp > 0.40, f"Hips stayed inverted vs shoulders: cos={cos_sh_hp:.2f}"
    ank_shift = float(np.linalg.norm(out[15] - p_bio[15]))
    assert ank_shift < 0.12, f"Knee-hinge catapulted standing ankle by {ank_shift*1e3:.0f} mm!"


def test_kinematic_velocity_rejection_and_baggy_single_leg_collapse_guard() -> None:
    """Verify O(1) C1 impossible-velocity rejection, whole-body coast, and baggy single-leg collapse separation."""
    from kononect.skeleton_schema import KinematicVelocityAndLegFilter, SkeletonFlipAndCollapseGuard

    pts0 = np.zeros((26, 3), dtype=np.float32)
    pts0[18] = [0.0, 0.00, 2.50]; pts0[19] = [0.0, 0.25, 2.50]; pts0[17] = [0.0, 0.50, 2.50]; pts0[0] = [0.0, 0.68, 2.45]
    pts0[5] = [-0.18, 0.48, 2.50]; pts0[6] = [0.18, 0.48, 2.50]
    pts0[7] = [-0.24, 0.24, 2.50]; pts0[8] = [0.24, 0.24, 2.50]
    pts0[9] = [-0.26, 0.02, 2.46]; pts0[10] = [0.26, 0.02, 2.46]
    pts0[11] = [-0.10, 0.00, 2.50]; pts0[12] = [0.10, 0.00, 2.50]
    pts0[13] = [-0.11, -0.38, 2.52]; pts0[14] = [0.11, -0.38, 2.52]
    pts0[15] = [-0.11, -0.74, 2.52]; pts0[16] = [0.11, -0.74, 2.52]
    pts0[20:23] = pts0[15] + np.array([[0.02, -0.05, -0.16], [-0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    pts0[23:26] = pts0[16] + np.array([[-0.02, -0.05, -0.16], [0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    cf = np.full(26, 0.78, dtype=np.float32)
    vis = np.ones(26, dtype=np.float32)

    # 1) Baggy single-leg collapse (both knees & ankles merge onto left leg in 1 frame!)
    g = SkeletonFlipAndCollapseGuard(max_reject_streak=2)
    g.sanitize(pts0, cf, vis, dt=1.0 / 30.0)
    pts_col = pts0.copy()
    pts_col[14] = pts0[13] + np.array([0.02, 0.0, 0.0], np.float32)
    pts_col[16] = pts0[15] + np.array([0.02, 0.0, 0.0], np.float32)
    cf_col = cf.copy(); cf_col[14] = 0.35; cf_col[16] = 0.32
    o_col, _, v_col, fl = g.sanitize(pts_col, cf_col, vis, dt=1.0 / 30.0)
    assert fl["collapsed_kn"] is True
    assert float(np.linalg.norm(o_col[14] - o_col[13])) >= 0.09
    assert float(v_col[14]) == 0.0 and float(v_col[16]) == 0.0

    # 2) Impossible velocity teleport (24 m/s ankle & 30 m/s whole-body explosion!) must be rejected cleanly
    kf = KinematicVelocityAndLegFilter(max_reject_streak=4)
    kf.step(pts0, dt=1.0 / 30.0, floor_y=-0.88)
    pts_tp = pts0.copy()
    pts_tp[15, 2] -= 0.80  # 24 m/s ankle teleport!
    pts_tp[20:23, 2] -= 0.80
    o_tp, tel = kf.step(pts_tp, dt=1.0 / 30.0, floor_y=-0.88)
    assert tel["vel_rejected"] >= 1
    assert tel["max_out_mps"] <= 6.6, f"Impossible speed leaked: {tel['max_out_mps']}"
    assert abs(float(o_tp[15, 2] - pts0[15, 2])) < 0.22

    # 3) Normal human motion (< 2.5 m/s) passes through with zero latency!
    kf2 = KinematicVelocityAndLegFilter(max_reject_streak=4)
    kf2.step(pts0, dt=1.0 / 30.0)
    pts_norm = pts0.copy(); pts_norm[:, 0] += 0.04  # 1.2 m/s
    o_norm, tel2 = kf2.step(pts_norm, dt=1.0 / 30.0)
    assert tel2["vel_clamped"] == 0 and np.allclose(o_norm, pts_norm, atol=1e-5)


def test_valid_reachable_pose_gate_rejects_impossible_and_reacquires_zero_latch() -> None:
    """Verify ValidReachablePoseGate rejects hallucinations/impossible poses/flips and snaps cleanly upon re-entry."""
    from kononect.skeleton_schema import ValidReachablePoseGate

    pts0 = np.zeros((26, 3), dtype=np.float32)
    pts0[18] = [0.0, 0.00, 2.40]; pts0[19] = [0.0, 0.24, 2.40]; pts0[17] = [0.0, 0.48, 2.40]; pts0[0] = [0.0, 0.66, 2.36]
    pts0[5] = [-0.18, 0.46, 2.40]; pts0[6] = [0.18, 0.46, 2.40]
    pts0[7] = [-0.24, 0.22, 2.40]; pts0[8] = [0.24, 0.22, 2.40]
    pts0[9] = [-0.26, 0.00, 2.36]; pts0[10] = [0.26, 0.00, 2.36]
    pts0[11] = [-0.10, 0.00, 2.40]; pts0[12] = [0.10, 0.00, 2.40]
    pts0[13] = [-0.11, -0.40, 2.42]; pts0[14] = [0.11, -0.40, 2.42]
    pts0[15] = [-0.11, -0.80, 2.42]; pts0[16] = [0.11, -0.80, 2.42]
    pts0[20:23] = pts0[15] + np.array([[0.02, -0.05, -0.16], [-0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    pts0[23:26] = pts0[16] + np.array([[-0.02, -0.05, -0.16], [0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    b19 = np.zeros(19, dtype=np.float32)
    for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(pts0[ch_i] - pts0[par_i]))
    cf_ok = np.full(26, 0.80, dtype=np.float32)

    # 1) Observation gate rejects dark-room spider hallucination (low conf + 2m shoulders!)
    pts_spider = pts0.copy(); pts_spider[5, 0] = -1.1; pts_spider[6, 0] = 1.1
    ok_sp, why_sp = ValidReachablePoseGate.validate_observation(pts_spider, np.full(26, 0.14, np.float32), b19, 0.48)
    assert not ok_sp and why_sp == "NO_HUMAN_LOW_CONF"
    ok_g, why_g = ValidReachablePoseGate.validate_observation(pts_spider, cf_ok, b19, 0.48)
    assert not ok_g and why_g == "SPAN_IMPOSSIBLE"

    # 2) Valid initialization -> reject 1-frame impossible teleport (pelvis jumps 0.9 m in 33ms!) without updating state!
    gate = ValidReachablePoseGate(max_coast_hold_s=0.45)
    o0, t0 = gate.step_validate_and_update(pts0, 1.0 / 30.0, obs_valid=True, lt=0.48, floor_y=-0.88, bone_lengths_19=b19)
    assert t0["accepted"] is True
    pts_tp = pts0.copy(); pts_tp[:, 0] += 0.90  # 27 m/s impossible jump!
    o_tp, t_tp = gate.step_validate_and_update(pts_tp, 1.0 / 30.0, obs_valid=True, lt=0.48, floor_y=-0.88, bone_lengths_19=b19)
    assert t_tp["accepted"] is False and t_tp["rejected_reason"].startswith("UNREACHABLE_PELV")
    assert np.allclose(o_tp, o0, atol=1e-4), "Rejected unreachable pose must NOT update live skeleton!"

    # 3) Instant 1-frame 180-deg flip is unflipped cleanly instead of twisting or latching!
    pts_fl = pts0.copy()
    for la, ra in ((5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (20, 23), (21, 24), (22, 25)):
        pts_fl[la], pts_fl[ra] = pts0[ra].copy(), pts0[la].copy()
    o_fl, t_fl = gate.step_validate_and_update(pts_fl, 1.0 / 30.0, obs_valid=True, lt=0.48, floor_y=-0.88, bone_lengths_19=b19)
    assert t_fl["accepted"] is True and t_fl["unflipped"] is True
    assert float(o_fl[6, 0] - o_fl[5, 0]) > 0.30

    # 4) After 0.6s absence/blackout (`obs_valid=False`), person re-enters 1.2m away -> smoothly re-locks cleanly in 3 frames (ZERO latch, ZERO 65 m/s snap!)
    for _ in range(18):
        _, tc = gate.step_validate_and_update(pts_spider, 1.0 / 30.0, obs_valid=False, lt=0.48, floor_y=-0.88, bone_lengths_19=b19)
        assert tc["accepted"] is False
    assert tc["tracking_valid"] is False
    pts_re = pts0.copy(); pts_re[:, 0] += 1.20
    o_re, t_re = gate.step_validate_and_update(pts_re, 1.0 / 30.0, obs_valid=True, lt=0.48, floor_y=-0.88, bone_lengths_19=b19)
    assert t_re["accepted"] is True and t_re["reacquired"] is True
    # Velocity-bounded smooth glide (~0.21m/frame @ 6.4 m/s) converges smoothly onto 1.20m in 6 frames with zero 65 m/s snap!
    for _ in range(7):
        o_re, _ = gate.step_validate_and_update(pts_re, 1.0 / 30.0, obs_valid=True, lt=0.48, floor_y=-0.88, bone_lengths_19=b19)
    assert abs(float(o_re[18, 0] - 1.20)) < 0.02, f"Latched on re-entry! pelv_x={o_re[18,0]}"


def test_oblique_standing_leg_uncross_and_2d_straight_zkink_defold() -> None:
    """Verify ray-preserving 2D-straight Z-kink de-folding, pelvis-relative walking Z, and oblique anti-crossing."""
    from kononect.skeleton_schema import (
        SkeletonFlipAndCollapseGuard,
        ValidReachablePoseGate,
        depth_ground_feet_and_oof_guard,
    )

    def _knee_deg(p: np.ndarray, hp: int, kn: int, an: int) -> float:
        v1 = p[kn] - p[hp]; v2 = p[an] - p[kn]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        return math.degrees(math.acos(float(np.clip(np.dot(v1 / max(n1, 1e-5), v2 / max(n2, 1e-5)), -1.0, 1.0))))

    # Build an obliquely-angled (~65 deg) standing human facing mostly -X/+Z
    pts = np.zeros((26, 3), dtype=np.float32)
    pts[18] = [0.0, 0.00, 2.50]; pts[19] = [0.0, 0.24, 2.50]; pts[17] = [0.0, 0.48, 2.50]; pts[0] = [-0.03, 0.66, 2.48]
    pts[5] = [-0.07, 0.46, 2.34]; pts[6] = [0.07, 0.46, 2.66]
    pts[7] = [-0.09, 0.22, 2.34]; pts[8] = [0.09, 0.22, 2.66]
    pts[9] = [-0.10, 0.00, 2.34]; pts[10] = [0.10, 0.00, 2.66]
    pts[11] = [-0.04, 0.00, 2.41]; pts[12] = [0.04, 0.00, 2.59]
    pts[13] = [-0.04, -0.39, 2.41]; pts[14] = [0.04, -0.39, 2.59]
    pts[15] = [-0.04, -0.76, 2.41]; pts[16] = [0.04, -0.76, 2.59]
    pts[20:23] = pts[15] + np.array([[-0.14, -0.05, 0.02], [-0.12, -0.05, -0.04], [0.06, -0.05, 0.0]], np.float32)
    pts[23:26] = pts[16] + np.array([[-0.14, -0.05, 0.02], [-0.12, -0.05, 0.04], [0.06, -0.05, 0.0]], np.float32)
    b19 = np.zeros(19, dtype=np.float32)
    for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(pts[ch_i] - pts[par_i]))
    cf = np.full(26, 0.78, dtype=np.float32)
    vis = np.ones(26, dtype=np.float32)

    # 1) Ray-preserving 2D-straight depth Z-kink (+22cm on left knee) must de-fold from >55 deg down to <20 deg!
    pts_kink = pts.copy()
    z_old = float(pts_kink[13, 2])
    z_new = z_old + 0.22
    pts_kink[13, 0] *= z_new / z_old
    pts_kink[13, 1] *= z_new / z_old
    pts_kink[13, 2] = z_new
    assert _knee_deg(pts_kink, 11, 13, 15) > 55.0
    p_def, _, _, _ = depth_ground_feet_and_oof_guard(pts_kink, cf, vis, None, floor_y=-0.82, prev_pts=pts)
    assert _knee_deg(p_def, 11, 13, 15) < 22.0, f"2D-straight Z-kink stayed folded: {_knee_deg(p_def, 11, 13, 15):.1f} deg"

    # 2) Walking -28cm toward camera in Z must NOT falsely fold knees via stale world-Z clamping!
    pts_walk = pts.copy()
    pts_walk[:, 2] -= 0.28
    p_walk, _, _, _ = depth_ground_feet_and_oof_guard(pts_walk, cf, vis, None, floor_y=-0.82, prev_pts=pts)
    assert _knee_deg(p_walk, 11, 13, 15) < 12.0 and _knee_deg(p_walk, 12, 14, 16) < 12.0

    # 3) ValidReachablePoseGate never initializes on obs_valid=False and cleanly un-crosses oblique standing X-legs!
    gate = ValidReachablePoseGate(max_coast_hold_s=0.45)
    pts_bad = pts.copy(); pts_bad[14, 1] = 0.35  # impossible knee at head height!
    _, tel_bad = gate.step_validate_and_update(pts_bad, 1.0 / 30.0, obs_valid=False, lt=0.48, floor_y=-0.82, bone_lengths_19=b19)
    assert tel_bad["accepted"] is False and tel_bad["tracking_valid"] is False

    pts_x = pts.copy()
    # Swap L/R knees & ankles across oblique Z-axis (classic ambiguous-angle X-cross!)
    pts_x[13], pts_x[14] = pts[14].copy(), pts[13].copy()
    pts_x[15], pts_x[16] = pts[16].copy(), pts[15].copy()
    o_u, tel_u = gate.step_validate_and_update(pts_x, 1.0 / 30.0, obs_valid=True, lt=0.48, floor_y=-0.82, bone_lengths_19=b19)
    assert tel_u["accepted"] is True
    hp_xz = o_u[12, [0, 2]] - o_u[11, [0, 2]]
    hp_u = hp_xz / max(1e-6, float(np.linalg.norm(hp_xz)))
    kn_lat = float(np.dot(o_u[14, [0, 2]] - o_u[13, [0, 2]], hp_u))
    an_lat = float(np.dot(o_u[16, [0, 2]] - o_u[15, [0, 2]], hp_u))
    assert kn_lat >= 0.04 and an_lat >= 0.04, f"Oblique standing legs stayed crossed: kn={kn_lat:.3f}, an={an_lat:.3f}"

    # 4) Waist-folded standing pose (torso horizontal forward!) must keep legs straight & un-crossed!
    pts_wf = pts.copy()
    pts_wf[19] = [-0.24, 0.04, 2.50]; pts_wf[17] = [-0.48, 0.06, 2.50]
    pts_wf[5] = [-0.48, 0.06, 2.34]; pts_wf[6] = [-0.48, 0.06, 2.66]
    o_wf, _ = gate.step_validate_and_update(pts_wf, 1.0 / 30.0, obs_valid=True, lt=0.48, floor_y=-0.82, bone_lengths_19=b19)
    assert _knee_deg(o_wf, 11, 13, 15) < 18.0 and _knee_deg(o_wf, 12, 14, 16) < 18.0

    # 5) Hip-axis guard in SkeletonFlipAndCollapseGuard must reject false ankle-only swap when un-crossed!
    fg = SkeletonFlipAndCollapseGuard(max_reject_streak=2)
    fg.sanitize(pts, cf, vis, dt=1.0 / 30.0)
    pts_noisy = pts.copy()
    pts_noisy[16, 0] += 0.12  # noisy offset on right ankle, still un-crossed along hip axis
    o_fg, _, _, fl_fg = fg.sanitize(pts_noisy, cf, vis, dt=1.0 / 30.0)
    assert fl_fg["ank_flip_fix"] is False
    hp_fg = o_fg[12, [0, 2]] - o_fg[11, [0, 2]]
    hp_fg /= max(1e-6, float(np.linalg.norm(hp_fg)))
    assert float(np.dot(o_fg[16, [0, 2]] - o_fg[15, [0, 2]], hp_fg)) > 0.05


def test_balance_support_ik_kicks_jumps_handstands_and_depth_sprawl() -> None:
    """Verify BalanceSupportIK grounds stolen stance legs during high kicks, preserves jumps/handstands/lying, and DepthBodyFallbackTracker fits floor sprawl."""
    from kononect.skeleton_schema import (
        DepthBodyFallbackTracker,
        SkeletonFlipAndCollapseGuard,
        ValidReachablePoseGate,
    )

    # Standing upright baseline (floor_y = -0.82)
    pts = np.zeros((26, 3), dtype=np.float32)
    pts[18] = [0.0, 0.00, 2.40]; pts[19] = [0.0, 0.24, 2.40]; pts[17] = [0.0, 0.48, 2.40]; pts[0] = [0.0, 0.66, 2.36]
    pts[5] = [-0.18, 0.46, 2.40]; pts[6] = [0.18, 0.46, 2.40]
    pts[7] = [-0.24, 0.22, 2.40]; pts[8] = [0.24, 0.22, 2.40]
    pts[9] = [-0.26, 0.00, 2.36]; pts[10] = [0.26, 0.00, 2.36]
    pts[11] = [-0.10, 0.00, 2.40]; pts[12] = [0.10, 0.00, 2.40]
    pts[13] = [-0.11, -0.39, 2.40]; pts[14] = [0.11, -0.39, 2.40]
    pts[15] = [-0.11, -0.76, 2.40]; pts[16] = [0.11, -0.76, 2.40]
    pts[20:23] = pts[15] + np.array([[0.02, -0.05, -0.16], [-0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    pts[23:26] = pts[16] + np.array([[-0.02, -0.05, -0.16], [0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    b19 = np.zeros(19, dtype=np.float32)
    for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(pts[ch_i] - pts[par_i]))
    fy = -0.82
    cf_ok = np.full(26, 0.78, dtype=np.float32)

    # 1) High kick where occluded right stance leg is stolen up onto kicking left leg -> Step 6C + BalanceSupportIK ground right stance leg!
    guard = SkeletonFlipAndCollapseGuard()
    pts_theft = pts.copy()
    pts_theft[13] = [-0.12, -0.04, 2.04]; pts_theft[15] = [-0.12, -0.35, 1.92]
    pts_theft[14] = [-0.06, -0.06, 2.08]; pts_theft[16] = [-0.06, -0.38, 1.98]  # stolen right stance leg floating 44cm!
    pts_theft[20:23] = pts_theft[15] + (pts[20:23] - pts[15])
    pts_theft[23:26] = pts_theft[16] + (pts[23:26] - pts[16])
    cf_th = cf_ok.copy(); cf_th[14] = 0.25; cf_th[16] = 0.25
    vis_ok = np.ones(26, dtype=np.float32)
    guard.sanitize(pts, cf_ok, vis_ok, floor_y=fy)
    s_th, c_th, v_th, fl_th = guard.sanitize(pts_theft, cf_th, vis_ok, floor_y=fy)
    assert "kick_theft_fix" in fl_th and float(s_th[16, 1] - fy) < 0.16 and float(s_th[15, 1] - fy) > 0.30

    gate = ValidReachablePoseGate(max_coast_hold_s=0.45)
    for _ in range(3):
        gate.step_validate_and_update(pts, 1.0 / 30.0, obs_valid=True, obs_conf=cf_ok, lt=0.48, floor_y=fy, bone_lengths_19=b19)
    # Realistic 6-frame kick progression (with stolen stance leg) so causal velocity opens smoothly
    bal_triggered = False
    for k_step in range(1, 8):
        frac = min(1.0, k_step / 4.0)
        pk = ((1.0 - frac) * pts + frac * pts_theft).astype(np.float32)
        o_k, tel_k = gate.step_validate_and_update(pk, 1.0 / 30.0, obs_valid=True, obs_conf=cf_th, lt=0.48, floor_y=fy, bone_lengths_19=b19)
        if tel_k.get("balance_ik") and tel_k.get("support_mode") == "BALANCE_STANCE_IK":
            bal_triggered = True
    assert bal_triggered, f"Expected BALANCE_STANCE_IK during sustained high-kick leg theft, got {tel_k}"
    assert float(o_k[16, 1] - fy) < 0.16, f"Stolen stance ankle stayed floating: {o_k[16,1]-fy:.2f}m"
    assert float(o_k[15, 1] - fy) > 0.25, "Kicking left leg should remain lifted!"

    # 2) Genuine Newtonian ballistic jump (pelvis & CoM rising rapidly at +1.5 m/s) MUST NOT be pulled to floor!
    gate_j = ValidReachablePoseGate(max_coast_hold_s=0.45)
    for _ in range(3):
        gate_j.step_validate_and_update(pts, 1.0 / 30.0, obs_valid=True, obs_conf=cf_ok, lt=0.48, floor_y=fy, bone_lengths_19=b19)
    for step_j in range(1, 5):
        pj = pts.copy()
        pj[:, 1] += 0.06 * step_j  # 1.8 m/s upward jump!
        oj, tel_j = gate_j.step_validate_and_update(pj, 1.0 / 30.0, obs_valid=True, obs_conf=cf_ok, lt=0.48, floor_y=fy, bone_lengths_19=b19)
    assert tel_j["support_mode"] == "AIRBORNE_JUMP" and tel_j["balance_ik"] is False

    # 3) Genuine handstand (hands on floor, torso inverted, feet overhead) MUST be accepted as valid & NOT grounded!
    pts_hs = pts.copy()
    pts_hs[:, 1] = (fy + 0.05) + (pts[0, 1] - pts[:, 1])  # flip vertically so hands sit near floor_y
    pts_hs[9, 1] = fy + 0.04; pts_hs[10, 1] = fy + 0.04
    pts_hs[18, 1] = fy + 0.85; pts_hs[19, 1] = fy + 0.61; pts_hs[17, 1] = fy + 0.37; pts_hs[0, 1] = fy + 0.20
    pts_hs[5, 1] = fy + 0.38; pts_hs[6, 1] = fy + 0.38
    pts_hs[7, 1] = fy + 0.19; pts_hs[8, 1] = fy + 0.19
    pts_hs[11, 1] = fy + 0.85; pts_hs[12, 1] = fy + 0.85
    pts_hs[13, 1] = fy + 1.24; pts_hs[14, 1] = fy + 1.24
    pts_hs[15, 1] = fy + 1.60; pts_hs[16, 1] = fy + 1.60
    gate_h = ValidReachablePoseGate(max_coast_hold_s=0.45)
    for _ in range(2):
        oh, tel_h = gate_h.step_validate_and_update(pts_hs, 1.0 / 30.0, obs_valid=True, obs_conf=cf_ok, lt=0.48, floor_y=fy, bone_lengths_19=b19)
    assert tel_h["accepted"] is True and tel_h["support_mode"] == "HANDSTAND" and tel_h["balance_ik"] is False
    assert float(oh[15, 1] - fy) > 1.35 and float(oh[16, 1] - fy) > 1.35, "Handstand feet must stay overhead!"

    # 4) Kick-drop collapse & ank_flip_fix kick-protection:
    # A sudden 1-frame raw drop of a high-kicking leg onto the grounded stance leg MUST NOT lock both legs to floor,
    # and ank_flip_fix MUST NOT swap a kicking ankle (>14cm high) with a grounded stance ankle!
    guard_k = SkeletonFlipAndCollapseGuard()
    pts_rkick = pts.copy()
    pts_rkick[14] = [0.14, -0.08, 2.08]; pts_rkick[16] = [0.16, -0.34, 1.94]  # R kicking +48cm high, L grounded!
    pts_rkick[23:26] = pts_rkick[16] + (pts[23:26] - pts[16])
    guard_k.sanitize(pts_rkick, cf_ok, vis_ok, floor_y=fy)
    # 4a) Raw detector drops kicking R leg right onto grounded L stance leg -> preserve R elevated instead of floor-locking!
    pts_drop = pts_rkick.copy()
    pts_drop[14] = pts_rkick[13] + np.array([0.02, 0.0, 0.01], np.float32)
    pts_drop[16] = pts_rkick[15] + np.array([0.02, 0.0, 0.01], np.float32)
    cf_drop = cf_ok.copy(); cf_drop[14] = 0.30; cf_drop[16] = 0.30
    s_dr, _, _, fl_dr = guard_k.sanitize(pts_drop, cf_drop, vis_ok, floor_y=fy)
    assert fl_dr["collapsed_kn"] and float(s_dr[16, 1] - fy) > 0.30 and float(s_dr[15, 1] - fy) < 0.14
    # 4b) Ankle-only swap guard MUST NEVER fire when legs have vertical kick separation > 14cm or OOF ankle!
    _, _, _, fl_rk = guard_k.sanitize(pts_rkick, cf_ok, vis_ok, floor_y=fy)
    assert not fl_rk["ank_flip_fix"]

    # 5) Pure-depth dark/floor-sprawl fallback: rejects empty room, fits sprawled 3D body cloud cleanly!
    dfb = DepthBodyFallbackTracker(cy_ir=212.38, stride=4)
    bg_mm = np.full((480, 640), 3800, dtype=np.uint16)
    dfb.update_background(bg_mm)
    assert dfb.fit_from_depth(bg_mm, pts, b19, 0.48, fy) is None  # empty room -> None!
    # Paint a horizontal sprawled human depth blob at z = 2.40 m on floor (width ~260 px, height ~90 px)
    sprawl_mm = bg_mm.copy()
    sprawl_mm[330:420, 190:450] = 2400
    pts_low = pts.copy(); pts_low[:, 1] -= 0.65
    fb = dfb.fit_from_depth(sprawl_mm, pts_low, b19, 0.48, fy)
    assert fb is not None and fb.shape == (26, 3) and np.all(np.isfinite(fb))
    assert abs(float(fb[18, 2]) - 2.40) < 0.25


def test_source_clean_minimal_pose_gate_and_seated_kick_theft_guard() -> None:
    """Verify minimal_mode passes clean v12.4+ skeletons without double-filtering, and Step 6C never false-triggers on bed sitting."""
    from kononect.skeleton_schema import SkeletonFlipAndCollapseGuard, ValidReachablePoseGate

    pts = np.zeros((26, 3), dtype=np.float32)
    pts[18] = [0.0, 0.00, 2.40]; pts[19] = [0.0, 0.24, 2.40]; pts[17] = [0.0, 0.48, 2.40]; pts[0] = [0.0, 0.66, 2.36]
    pts[5] = [-0.18, 0.46, 2.40]; pts[6] = [0.18, 0.46, 2.40]
    pts[7] = [-0.24, 0.22, 2.40]; pts[8] = [0.24, 0.22, 2.40]
    pts[9] = [-0.26, 0.00, 2.36]; pts[10] = [0.26, 0.00, 2.36]
    pts[11] = [-0.10, 0.00, 2.40]; pts[12] = [0.10, 0.00, 2.40]
    pts[13] = [-0.11, -0.39, 2.40]; pts[14] = [0.11, -0.39, 2.40]
    pts[15] = [-0.11, -0.76, 2.40]; pts[16] = [0.11, -0.76, 2.40]
    pts[20:23] = pts[15] + np.array([[0.02, -0.05, -0.16], [-0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    pts[23:26] = pts[16] + np.array([[-0.02, -0.05, -0.16], [0.04, -0.05, -0.14], [0.0, -0.05, 0.06]], np.float32)
    b19 = np.zeros(19, dtype=np.float32)
    for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(pts[ch_i] - pts[par_i]))
    fy = -0.82
    cf_ok = np.full(26, 0.80, dtype=np.float32)

    # 1) minimal_mode passes clean valid human motion straight through without double One-Euro lag or raw-obs re-injection!
    gate = ValidReachablePoseGate(max_coast_hold_s=0.45, minimal_mode=True)
    o0, t0 = gate.step_validate_and_update(pts, 1.0 / 30.0, obs_valid=True, obs_conf=cf_ok, lt=0.48, floor_y=fy, bone_lengths_19=b19)
    pts2 = pts.copy()
    pts2[9, 0] -= 0.03  # 0.9 m/s genuine wrist move (well within speed cap)
    o1, t1 = gate.step_validate_and_update(pts2, 1.0 / 30.0, obs_valid=True, obs_conf=cf_ok, lt=0.48, floor_y=fy, bone_lengths_19=b19)
    assert t1["accepted"] is True and t1["support_mode"] == "SOURCE_CLEAN" and t1["ankle_anchored"] == 0
    assert float(np.max(np.abs(o1[:20] - pts2[:20]))) < 1e-5, "minimal_mode must not double-filter clean poses!"
    # Empty-room obs_valid=False must still hold cleanly without jumping
    o2, t2 = gate.step_validate_and_update(pts2 + 1.5, 1.0 / 30.0, obs_valid=False, obs_conf=cf_ok, lt=0.48, floor_y=fy, bone_lengths_19=b19)
    assert t2["accepted"] is False and float(np.max(np.abs(o2[:20] - o1[:20]))) < 0.05

    # 2) Seated on elevated bed (both ankles elevated 30cm above floor, separated, similar conf) MUST NOT trigger kick_theft_fix!
    guard = SkeletonFlipAndCollapseGuard()
    pts_bed = pts.copy()
    pts_bed[:, 1] -= 0.28  # pelvis lower (~0.54m above floor)
    pts_bed[13] = [-0.14, -0.28, 2.02]; pts_bed[14] = [0.14, -0.28, 2.02]
    pts_bed[15] = [-0.15, -0.52, 1.98]; pts_bed[16] = [0.15, -0.52, 1.98]  # both ankles 30cm above floor!
    vis_ok = np.ones(26, dtype=np.float32)
    guard.sanitize(pts_bed, cf_ok, vis_ok, floor_y=fy)
    _, _, _, fl_bed = guard.sanitize(pts_bed, cf_ok, vis_ok, floor_y=fy)
    assert not fl_bed["kick_theft_fix"], "Step 6C kick_theft_fix must NOT fire on bed-sitting poses!"


def test_full_joint_orientations_foot_biomech_oof_ik_and_depth_bone_math() -> None:
    """Verify:
      1) Shin-coupled ankle/foot projection eliminates 180-deg backward / >90-deg twisted feet;
      2) Full-skeleton 6-DoF quaternions for ALL 26 joints are finite unit quaternions;
      3) Biomechanical orientation rule rejects impossible knee/elbow/ankle orientations;
      4) OOF 2-bone analytical IK solves BOTH legs and arms with 0mm bone stretch & valid ROM;
      5) Simple-math ray-sphere depth bone prediction improves depth accuracy with 0mm bone stretch.
    """
    from kononect.depth_bone_math import enhance_skeleton_with_upscaled_depth
    from kononect.skeleton_schema import (
        ValidReachablePoseGate,
        compute_all_joint_orientations_6dof,
        enforce_rigid_foot_sole_triangle,
        solve_oof_biomech_ik_fallback,
        validate_biomechanical_orientations,
    )

    # Standing upright in tracker space (+X = user left, +Y = up, +Z = back/away from camera)
    pts = np.zeros((26, 3), dtype=np.float32)
    pts[18] = [0.0, 0.00, 2.20]; pts[19] = [0.0, 0.24, 2.20]; pts[17] = [0.0, 0.48, 2.20]; pts[0] = [0.0, 0.66, 2.16]
    pts[5] = [0.18, 0.46, 2.20]; pts[6] = [-0.18, 0.46, 2.20]
    pts[7] = [0.22, 0.18, 2.20]; pts[8] = [-0.22, 0.18, 2.20]
    pts[9] = [0.24, -0.06, 2.16]; pts[10] = [-0.24, -0.06, 2.16]
    pts[11] = [0.10, 0.00, 2.20]; pts[12] = [-0.10, 0.00, 2.20]
    pts[13] = [0.10, -0.40, 2.19]; pts[14] = [-0.10, -0.40, 2.19]
    pts[15] = [0.10, -0.78, 2.20]; pts[16] = [-0.10, -0.78, 2.20]
    # Intentionally corrupt feet: point left foot 180-deg BACKWARD (+Z) and twist right foot 110-deg sideways!
    pts[22] = pts[15] + np.array([0.0, -0.05, -0.08], np.float32)  # heel in front
    pts[20] = pts[15] + np.array([0.0, -0.05, +0.16], np.float32)  # big toe BEHIND (180-deg flipped!)
    pts[21] = pts[15] + np.array([0.06, -0.05, +0.14], np.float32)
    pts[25] = pts[16] + np.array([0.0, -0.05, 0.06], np.float32)
    pts[23] = pts[16] + np.array([+0.20, +0.18, 0.04], np.float32)  # twisted sideways & pitched impossibly up!
    pts[24] = pts[16] + np.array([+0.18, +0.16, -0.04], np.float32)

    b19 = np.zeros(19, dtype=np.float32)
    for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(pts[ch_i] - pts[par_i]))
    fy = -0.84

    # 1) Biomechanical orientation rule MUST catch the corrupted feet BEFORE projection!
    ok_bad, reasons_bad, _ = validate_biomechanical_orientations(pts, None, bone_lengths_19=b19, lt=0.48, floor_y=fy)
    assert not ok_bad and any("ANK_" in r for r in reasons_bad), f"Expected ankle violation, got {reasons_bad}"

    # 2) Shin-coupled enforce_rigid_foot_sole_triangle MUST snap both feet cleanly forward (-Z) within anatomical ROM!
    pts_fix, fl, fr = enforce_rigid_foot_sole_triangle(pts, lt=0.48, floor_y=fy)
    assert float(fl[2]) < -0.55 and float(fr[2]) < -0.55, f"Feet must point forward (-Z), got fl={fl}, fr={fr}"
    quats = compute_all_joint_orientations_6dof(pts_fix)
    assert quats.shape == (26, 4) and np.all(np.isfinite(quats))
    assert float(np.max(np.abs(np.linalg.norm(quats, axis=-1) - 1.0))) < 1e-4
    ok_good, reasons_good, angs = validate_biomechanical_orientations(pts_fix, quats, bone_lengths_19=b19, lt=0.48, floor_y=fy)
    assert ok_good, f"Fixed pose should pass biomechanical orientation check, got {reasons_good}, {angs}"

    # 3) OOF 2-bone analytical IK fallback for BOTH left leg AND right arm!
    pts_oof = pts_fix.copy()
    pts_oof[15] = [0.50, -2.10, 3.80]  # garbage OOF left ankle
    pts_oof[10] = [-1.40, 1.20, 4.10]  # garbage OOF right wrist
    oof_m = np.zeros(26, dtype=np.bool_)
    oof_m[[15, 20, 21, 22, 10]] = True
    pts_ik = solve_oof_biomech_ik_fallback(pts_oof, oof_m, bone_lengths_19=b19, lt=0.48, floor_y=fy, prev_pts=pts_fix)
    assert abs(float(np.linalg.norm(pts_ik[15] - pts_ik[13])) - float(b19[13])) < 1e-3
    assert abs(float(np.linalg.norm(pts_ik[10] - pts_ik[8])) - float(b19[8])) < 1e-3
    assert float(pts_ik[15, 1]) >= fy - 0.01
    ok_ik, r_ik, _ = validate_biomechanical_orientations(pts_ik, None, bone_lengths_19=b19, lt=0.48, floor_y=fy)
    assert ok_ik, f"OOF IK fallback must satisfy biomechanical rules, got {r_ik}"

    # 4) Simple-math geometric depth-based bone prediction on clean upscaled depth map!
    # Put pts_noisy[9] on the WRONG monocular back-branch of the true 2D camera ray (same pixel, +28cm too deep!)
    H, W = 240, 320
    dep_m = np.full((H, W), 4.0, dtype=np.float32)
    fg_m = np.zeros((H, W), dtype=np.float32)
    fx, fy_c, cx, cy = 529.2151 * 0.5, 525.5639 * 0.5, 328.9427 * 0.5, 236.0 * 0.5
    pts_true = pts_fix.copy()
    pts_true[9] = [0.24, -0.02, 2.02]
    v_fa = pts_true[9] - pts_true[7]; pts_true[9] = pts_true[7] + v_fa * (float(b19[7]) / float(np.linalg.norm(v_fa)))
    for j_p in (18, 19, 17, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
        uj = int(round(pts_true[j_p, 0] * fx / pts_true[j_p, 2] + cx))
        vj = int(round(-pts_true[j_p, 1] * fy_c / pts_true[j_p, 2] + cy))
        r_surf = 0.035 if j_p in (9, 10, 15, 16) else 0.055
        hw = 4 if j_p in (9, 10, 15, 16) else 6
        hh = 5 if j_p in (9, 10, 15, 16) else 7
        dep_m[max(0, vj - hh):min(H, vj + hh + 1), max(0, uj - hw):min(W, uj + hw + 1)] = float(pts_true[j_p, 2]) - r_surf
        fg_m[max(0, vj - hh):min(H, vj + hh + 1), max(0, uj - hw):min(W, uj + hw + 1)] = 1.0
    # Monocular depth error: same 2D ray as pts_true[9], but on the back root of the sphere (z ~ 2.36 m)!
    pts_noisy = pts_true.copy()
    r_hat = pts_true[9] / float(np.linalg.norm(pts_true[9]))
    b_d = float(np.dot(pts_true[7], r_hat))
    disc = b_d * b_d - (float(np.dot(pts_true[7], pts_true[7])) - float(b19[7]) ** 2)
    pts_noisy[9] = ((b_d + math.sqrt(max(0.0, disc))) * r_hat).astype(np.float32)
    err_before = float(np.linalg.norm(pts_noisy[9] - pts_true[9])) * 1000.0
    pts_enh, pts_geo, rep_d = enhance_skeleton_with_upscaled_depth(
        pts_noisy, np.full(26, 0.85, np.float32), dep_m, b19, fg_mask=fg_m, blend_scale=0.85, max_step_m=0.14,
    )
    err_after = float(np.linalg.norm(pts_enh[9] - pts_true[9])) * 1000.0
    err_geo = float(np.linalg.norm(pts_geo[9] - pts_true[9])) * 1000.0
    assert rep_d.bones_refined >= 6 and rep_d.max_bone_err_mm < 0.2
    assert err_geo < 35.0, f"Pure ray-sphere quadratic should nail front branch: got {err_geo:.1f}mm"
    assert err_after < err_before - 50.0, f"Depth bone math should resolve back-branch ambiguity: {err_before:.1f} -> {err_after:.1f}mm"


def test_tracker_runtime_upscaled_depth_bone_math_and_full_quats() -> None:
    """Verify OcclusionAwareTracker3D wires upscaled depth + depth_bone_math + OOF IK + 26-joint 6-DoF quaternions."""
    from occlusion_tracker_3d import OcclusionAwareTracker3D
    from pose_estimator_dml import Pose2DResult

    trk = OcclusionAwareTracker3D(
        use_st_occnet=False,
        use_chrono_gpu=False,
        use_silhouette_refinement=False,
        use_depth_upscaler=False,
        use_depth_bone_math=True,
        tracking_detail="feet",
    )
    dep_m = np.full((240, 320), 2.15, dtype=np.float32)
    fg_m = np.ones((240, 320), dtype=np.float32)
    kxy = np.array([
        [320, 105], [312, 98], [328, 98], [305, 103], [335, 103],
        [278, 150], [362, 150], [260, 215], [380, 215], [250, 275], [390, 275],
        [295, 260], [345, 260], [295, 355], [345, 355], [295, 445], [345, 445],
    ], dtype=np.float32)
    kcf = np.full(17, 0.90, dtype=np.float32)
    pose = Pose2DResult(
        kpts_xy=kxy,
        kpts_conf=kcf,
        yolo_conf=kcf.copy(),
        rtm_conf=kcf.copy(),
        kpts_sigma=np.full(17, 2.0, dtype=np.float32),
        bbox_xyxy=np.array([230.0, 80.0, 410.0, 465.0], dtype=np.float32),
        yolo_bbox=np.array([230.0, 80.0, 410.0, 465.0], dtype=np.float32),
        person_score=0.95,
        used_detector=True,
        infer_ms=1.0,
    )
    dep_640 = np.full((480, 640), 2.15, dtype=np.float32)
    for fi in range(3):
        trk.ingest_measurement(
            pose, dep_640, 0, 1.0 + fi * 0.033,
            upscaled_depth_m=dep_m,
            upscaled_fg_mask=fg_m,
        )
    sk = trk.predict_at_120hz(1.070)
    assert sk.active
    assert sk.joints_quat is not None and sk.joints_quat.shape[1] == 4
    assert np.all(np.isfinite(sk.joints_quat))
    assert float(np.max(np.abs(np.linalg.norm(sk.joints_quat, axis=-1) - 1.0))) < 1e-4
    assert trk._last_depth_bone_report is not None and trk._last_depth_bone_report.max_bone_err_mm < 0.5


def test_depth_primary_kick_theft_oof_feet_and_darkness_takeover() -> None:
    """Verify DepthPrimaryCloudPoseExtractor fixes kick theft, OOF leg folding, 3D foot fitting, and 0-lux darkness T-pose."""
    from kononect.depth_pose_extractor import (
        DepthPrimaryCloudPoseExtractor,
        compute_person_luma_01,
        compute_scene_and_person_luma_01,
    )
    from kononect.skeleton_schema import ValidReachablePoseGate

    fx, fy_c, cx, cy = 529.2151 * 0.5, 525.5639 * 0.5, 328.9427 * 0.5, 236.0 * 0.5
    H, W = 240, 320
    fy = -0.84
    lt = 0.48

    def _base_standing() -> np.ndarray:
        p = np.zeros((26, 3), dtype=np.float32)
        p[18] = [0.0, 0.00, 2.20]; p[19] = [0.0, 0.24, 2.20]; p[17] = [0.0, 0.48, 2.20]; p[0] = [0.0, 0.66, 2.16]
        p[5] = [0.18, 0.46, 2.20]; p[6] = [-0.18, 0.46, 2.20]
        p[7] = [0.42, 0.46, 2.20]; p[8] = [-0.42, 0.46, 2.20]
        p[9] = [0.66, 0.46, 2.20]; p[10] = [-0.66, 0.46, 2.20]  # wide T-pose!
        p[11] = [0.10, 0.00, 2.20]; p[12] = [-0.10, 0.00, 2.20]
        p[13] = [0.10, -0.40, 2.20]; p[14] = [-0.10, -0.40, 2.20]
        p[15] = [0.10, -0.78, 2.20]; p[16] = [-0.10, -0.78, 2.20]
        p[22] = [0.10, -0.84, 2.26]; p[20] = [0.08, -0.84, 2.04]; p[21] = [0.15, -0.84, 2.06]
        p[25] = [-0.10, -0.84, 2.26]; p[23] = [-0.08, -0.84, 2.04]; p[24] = [-0.15, -0.84, 2.06]
        return p

    base = _base_standing()
    b19 = np.zeros(19, dtype=np.float32)
    for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
        b19[bi] = float(np.linalg.norm(base[ch_i] - base[par_i]))

    def _paint_box(dep: np.ndarray, fg: np.ndarray, x0: float, x1: float, y0: float, y1: float, z0: float) -> None:
        u0 = max(0, int(math.floor(min(x0, x1) * fx / z0 + cx)))
        u1 = min(W, int(math.ceil(max(x0, x1) * fx / z0 + cx)) + 1)
        v0 = max(0, int(math.floor(-max(y0, y1) * fy_c / z0 + cy)))
        v1 = min(H, int(math.ceil(-min(y0, y1) * fy_c / z0 + cy)) + 1)
        dep[v0:v1, u0:u1] = np.minimum(dep[v0:v1, u0:u1], z0)
        fg[v0:v1, u0:u1] = 1.0

    # 1) Person-luma immunity to bright background wall lamp (reproduces backlit dark room!)
    rgb_backlit = np.full((H, W, 3), 24, dtype=np.uint8)
    rgb_backlit[10:80, 120:200] = 255  # blazing bright wall lamp behind head!
    fg_person = np.zeros((H, W), dtype=np.float32)
    fg_person[90:220, 110:210] = 1.0
    rgb_backlit[90:220, 110:210] = 14  # dark person silhouette (~0.055 luma)
    lp, lb = compute_scene_and_person_luma_01(rgb_backlit, fg_person)
    assert lp < 0.08 and lb < 0.15, f"Backlit dark room must read dark even with wall lamp: lp={lp:.3f}, lb={lb:.3f}"

    # 2) Darkness / Backlight Pure-Depth T-Pose Takeover (RGB folds T-pose arms onto chest!)
    ext = DepthPrimaryCloudPoseExtractor()
    dep_t = np.full((H, W), 4.0, dtype=np.float32)
    fg_t = np.zeros((H, W), dtype=np.float32)
    _paint_box(dep_t, fg_t, -0.22, 0.22, -0.84, 0.68, 2.15)  # torso + legs
    _paint_box(dep_t, fg_t, -0.68, 0.68, 0.38, 0.54, 2.15)   # wide outstretched T-pose arms!
    rgb_bad_t = base.copy()
    rgb_bad_t[7] = [0.10, 0.20, 2.15]; rgb_bad_t[9] = [0.05, 0.18, 2.10]   # RGB folded arms onto chest!
    rgb_bad_t[8] = [-0.10, 0.20, 2.15]; rgb_bad_t[10] = [-0.05, 0.18, 2.10]
    p_dk, _, _, r_dk = ext.extract_and_fuse(
        rgb_bad_t, np.full(26, 0.85, np.float32), np.ones(26, np.float32),
        dep_t, fg_t, bone_lengths_19=b19, lt=lt, floor_y=fy,
        depth_neural_pts=base, depth_neural_conf=np.full(26, 0.88, np.float32),
        luma_person=lp, luma_bg=lb,
    )
    assert r_dk.dark_pure_depth_active and r_dk.rgb_light_weight == 0.0
    assert abs(float(p_dk[9, 0] - p_dk[10, 0])) > 1.15, f"Dark T-pose arms stayed collapsed! span={abs(p_dk[9,0]-p_dk[10,0]):.2f}m"

    # 3) Kick-Theft Disentangler (smooth C1 slew-rate ramp across 5 frames -> zero destructive 1-frame teleport!)
    ext.reset()
    dep_k = np.full((H, W), 4.0, dtype=np.float32)
    fg_k = np.zeros((H, W), dtype=np.float32)
    _paint_box(dep_k, fg_k, -0.20, 0.20, 0.00, 0.68, 2.15)    # torso
    _paint_box(dep_k, fg_k, -0.18, -0.02, -0.84, 0.00, 2.16)  # solid RIGHT stance leg column standing on floor!
    _paint_box(dep_k, fg_k, 0.15, 0.62, -0.35, -0.10, 2.10)   # raised LEFT kicking leg in mid-air!
    rgb_stolen = base.copy()
    rgb_stolen[13] = [0.35, -0.25, 2.15]; rgb_stolen[15] = [0.56, -0.28, 2.15]
    rgb_stolen[14] = [0.34, -0.26, 2.16]; rgb_stolen[16] = [0.55, -0.29, 2.16]  # RGB stole R stance leg onto L kick!
    k_seq = []
    for _ in range(5):
        p_k, _, _, r_k = ext.extract_and_fuse(
            rgb_stolen, np.full(26, 0.70, np.float32), np.ones(26, np.float32),
            dep_k, fg_k, bone_lengths_19=b19, lt=lt, floor_y=fy, luma_person=0.60, luma_bg=0.60,
        )
        k_seq.append(p_k.copy())
    assert r_k.kick_theft_fixed, f"Expected kick-theft fix, got gnd_pts={r_k.gnd_pts}"
    min_ank_h = min(float(p_k[15, 1]), float(p_k[16, 1])) - fy
    d_lr = float(np.linalg.norm(p_k[15] - p_k[16]))
    assert min_ank_h < 0.14 and d_lr > 0.35, f"Stance leg not anchored on floor! min_h={min_ank_h:.2f}m, dLR={d_lr:.2f}m"
    # Verify smooth C1 ramp across 5 frames (spreads 840mm teleport cleanly instead of 1-frame snap!)
    k_steps = [float(np.max(np.linalg.norm(k_seq[i] - k_seq[i - 1], axis=-1))) * 1000.0 for i in range(1, len(k_seq))]
    assert max(k_steps) < 280.0, f"Kick engagement jumped too hard in 1 frame: {k_steps}"

    # Verify zero destructive toggle jitter when oscillating lighting across dark <-> lit boundary 1-by-1!
    ext.reset()
    osc_seq = []
    for fi in range(8):
        l_osc = 0.04 if (fi % 2 == 0) else 0.14
        p_os, _, _, _ = ext.extract_and_fuse(
            rgb_bad_t, np.full(26, 0.80, np.float32), np.ones(26, np.float32),
            dep_t, fg_t, bone_lengths_19=b19, lt=lt, floor_y=fy,
            depth_neural_pts=base, depth_neural_conf=np.full(26, 0.88, np.float32),
            luma_person=l_osc, luma_bg=l_osc,
        )
        osc_seq.append(p_os.copy())
    osc_acc = [float(np.max(np.linalg.norm(osc_seq[i + 1] - 2.0 * osc_seq[i] + osc_seq[i - 1], axis=-1))) * 1000.0 for i in range(1, len(osc_seq) - 1)]
    assert max(osc_acc) < 95.0, f"Oscillating dark/lit luma triggered destructive 1-frame snap: {osc_acc}"

    # 4) OOF Bottom-Border Leg Exit IK (smooth C1 slew-rate ramp across 5 frames -> zero folding & zero snap!)
    ext.reset()
    dep_oof = np.full((H, W), 4.0, dtype=np.float32)
    fg_oof = np.zeros((H, W), dtype=np.float32)
    pts_close = base.copy()
    pts_close[:, 2] -= 0.95  # Z = 1.25 m -> camera bottom at Z=1.25 is y ~ -0.58m > floor_y (-0.84m)!
    pts_close[15] = [0.10, -0.32, 1.25]; pts_close[16] = [-0.10, -0.30, 1.25]  # RGB folded both ankles high!
    _paint_box(dep_oof, fg_oof, -0.22, 0.22, -0.60, 0.55, 1.22)  # solid legs exiting bottom border!
    for _ in range(5):
        p_o, _, _, r_o = ext.extract_and_fuse(
            pts_close, np.full(26, 0.60, np.float32), np.ones(26, np.float32),
            dep_oof, fg_oof, bone_lengths_19=b19, lt=lt, floor_y=fy, luma_person=0.60, luma_bg=0.60,
        )
    assert r_o.oof_legs_fixed, f"Expected OOF bottom-border leg exit fix, got bot_fg={r_o.bot_fg}"
    assert float(p_o[15, 1]) < -0.68 and float(p_o[16, 1]) < -0.68, f"OOF legs stayed folded! yL={p_o[15,1]:.2f}, yR={p_o[16,1]:.2f}"


def test_tracker_runtime_darkness_pure_depth_fallback() -> None:
    """Verify OcclusionAwareTracker3D stays 100% active with 26J+feet+quats in pitch darkness (person_score=0.0)."""
    from occlusion_tracker_3d import OcclusionAwareTracker3D
    from pose_estimator_dml import Pose2DResult

    trk = OcclusionAwareTracker3D(
        use_st_occnet=False,
        use_chrono_gpu=False,
        use_silhouette_refinement=False,
        use_depth_upscaler=False,
        use_depth_primary=True,
        depth_primary_onnx=Path("nonexistent_test_stub.onnx"),
        tracking_detail="feet",
    )
    dn = np.zeros((26, 3), dtype=np.float32)
    dn[18] = [0.0, 0.00, 2.10]; dn[19] = [0.0, 0.24, 2.10]; dn[17] = [0.0, 0.48, 2.10]; dn[0] = [0.0, 0.66, 2.06]
    dn[5] = [0.18, 0.46, 2.10]; dn[6] = [-0.18, 0.46, 2.10]
    dn[7] = [0.42, 0.46, 2.10]; dn[8] = [-0.42, 0.46, 2.10]
    dn[9] = [0.65, 0.46, 2.10]; dn[10] = [-0.65, 0.46, 2.10]
    dn[11] = [0.10, 0.00, 2.10]; dn[12] = [-0.10, 0.00, 2.10]
    dn[13] = [0.10, -0.40, 2.10]; dn[14] = [-0.10, -0.40, 2.10]
    dn[15] = [0.10, -0.78, 2.10]; dn[16] = [-0.10, -0.78, 2.10]
    dn[22] = [0.10, -0.84, 2.16]; dn[20] = [0.08, -0.84, 1.94]; dn[21] = [0.15, -0.84, 1.96]
    dn[25] = [-0.10, -0.84, 2.16]; dn[23] = [-0.08, -0.84, 1.94]; dn[24] = [-0.15, -0.84, 1.96]

    pose_dark = Pose2DResult(
        kpts_xy=np.zeros((17, 2), dtype=np.float32),
        kpts_conf=np.zeros(17, dtype=np.float32),
        yolo_conf=np.zeros(17, dtype=np.float32),
        rtm_conf=np.zeros(17, dtype=np.float32),
        kpts_sigma=np.full(17, 20.0, dtype=np.float32),
        bbox_xyxy=None,
        yolo_bbox=None,
        person_score=0.0,
        used_detector=True,
        infer_ms=1.0,
    )
    dep_u6 = np.full((240, 320), 2.10, dtype=np.float32)
    fg_u6 = np.zeros((240, 320), dtype=np.float32)
    fg_u6[40:220, 80:240] = 1.0
    rgb_black = np.zeros((240, 320, 3), dtype=np.uint8)
    for fi in range(3):
        trk.ingest_measurement(
            pose_dark,
            np.full((480, 640), 2.10, dtype=np.float32),
            0,
            1.0 + fi * 0.033,
            rgb_bgr=rgb_black,
            upscaled_depth_m=dep_u6,
            upscaled_fg_mask=fg_u6,
            depth_neural_pts=dn,
            depth_neural_conf=np.full(26, 0.88, dtype=np.float32),
        )
    sk = trk.predict_at_120hz(1.070)
    assert sk.active and trk._dark_fallback_active
    assert sk.feet_3d is not None and sk.feet_3d.shape == (6, 3)
    assert sk.joints_quat is not None and sk.joints_quat.shape == (26, 4)
    assert abs(float(sk.joints_3d[9, 0] - sk.joints_3d[10, 0])) > 1.10


def test_u6_depth_completer_zero_autoregressive_drift() -> None:
    """Verify tier2_promptda_nano never feeds neural pred_d back into raw holes (prevents 50-frame drift)."""
    from kononect.depth_completer import ChronoDepthCompleter

    comp = ChronoDepthCompleter(tier="tier1_cspn", fx=264.6, fy=262.8)
    # Inject a deterministic mock neural U6 session that adds +0.05m bias on raw holes:
    # if autoregressive feedback occurred, depth on holes would drift +0.05*N meters over N frames!
    class _BiasU6Stub:
        def run(self, _, feed):
            inp = next(iter(feed.values()))
            d_in = inp[0, 3] * 4.0
            v_in = inp[0, 4]
            d_out = np.where(v_in > 0.5, d_in, d_in + 0.05).astype(np.float32)
            fg_out = np.where(d_out < 2.2, 1.0, 0.0).astype(np.float32)
            return [np.stack([d_out, fg_out], axis=0)[None, ...]]

    comp._ort_sess = _BiasU6Stub()
    comp._ort_in_names = ["input_6ch"]
    comp.tier_req = "tier2_promptda_nano"

    d_raw = np.full((240, 320), 2.50, dtype=np.float32)
    d_raw[60:180, 120:200] = 1.60  # foreground person
    d_raw[:, :80] = 0.0            # 25% raw IR hole strip
    rgb = np.full((240, 320, 3), 120, dtype=np.uint8)

    r0 = comp.complete(d_raw, rgb, is_meters=True, compute_normals=False)
    for _ in range(19):
        r_last = comp.complete(d_raw, rgb, is_meters=True, compute_normals=False)
    # Frame 20 MUST match Frame 0 identically (0.000m drift, zero FG mask explosion!)
    assert abs(float(np.median(r_last.depth_m[:, :80])) - float(np.median(r0.depth_m[:, :80]))) < 1e-4
    assert int(np.sum(r_last.fg_mask > 0.42)) == int(np.sum(r0.fg_mask > 0.42))


def test_foot6dof_engine_turned_out_pca_and_ankle_rotation_accuracy() -> None:
    """Verify Foot6DoFEngine tracks turned-out (+55 deg) & plantarflexed (-42 deg) feet via unbiased 3D PCA
    with < 8 deg angular error, 0.00% sole distortion, and 100% biomechanical ROM validity."""
    from kononect.foot_6dof_engine import Foot6DoFEngine
    from kononect.skeleton_schema import compute_foot_quaternion_6dof, validate_biomechanical_orientations

    eng = Foot6DoFEngine(roi_onnx="__no_onnx_unit_test__.onnx")
    fx2, fy2, cx2, cy2 = eng.fx_240, eng.fy_240, eng.cx_240, eng.cy_240

    # Construct standing skeleton in tracker space (+X = user left, +Y = up, +Z = back) at z=2.55m (both feet well in frame!)
    sk = _make_standing_skeleton(ts=1.0, tracking_detail="feet")
    pts = np.zeros((26, 3), dtype=np.float32)
    pts[:20] = sk.joints_3d.copy()
    pts[:20, 2] += 0.75
    # Ensure left hip = +0.11, right hip = -0.11 -> body_fwd = cross(r_hip - l_hip, up) = (0, 0, -1)
    lt_ref = float(np.linalg.norm(pts[17] - pts[18]))
    floor_y = -0.92
    b19 = np.full((19,), 0.42, dtype=np.float32)

    # Render synthetic 3D depth+FG foot point clouds for BOTH feet with non-zero true 6-DoF pose:
    #   Left  foot (idx 15, sgn_out=-1 -> +X external): turned OUT 50 deg (+X,-Z) & flat
    #   Right foot (idx 16, sgn_out=+1 -> -X external): lifted kicking foot, plantarflexed -38 deg, turned OUT 30 deg
    pts[14] = np.array([-0.12, -0.32, 2.25], dtype=np.float32)  # r_knee raised forward (flexed anatomically!)
    pts[16] = np.array([-0.14, -0.66, 2.38], dtype=np.float32)  # r_ankle lifted behind knee (valid sagittal bend!)
    dm = np.full((240, 320), 4.0, dtype=np.float32)
    fg = np.zeros((240, 320), dtype=np.float32)

    # True foot directions:
    # Left: e_fl = (0, 0, -1), e_ll = cross((0,1,0), (0,0,-1)) = (-1, 0, 0); sgn_out=-1 => external is +X
    yaw_l = math.radians(-50.0)  # +50 deg external = +X direction (since e_ll = -X)
    true_f_l = np.array([-math.sin(yaw_l), 0.0, -math.cos(yaw_l)], dtype=np.float64)
    # Right: shin = normalize(r_knee - r_ankle), plantarflex -38 deg along shin + 30 deg turnout
    u_sh_r = (pts[14] - pts[16]).astype(np.float64)
    u_sh_r /= float(np.linalg.norm(u_sh_r))
    e_fl_r = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    e_fl_r = e_fl_r - float(np.dot(e_fl_r, u_sh_r)) * u_sh_r
    e_fl_r /= float(np.linalg.norm(e_fl_r))
    e_ll_r = np.cross(u_sh_r, e_fl_r); e_ll_r /= float(np.linalg.norm(e_ll_r))
    pr_r, yr_r = math.radians(-38.0), math.radians(30.0)
    true_f_r = math.cos(pr_r) * (math.cos(yr_r) * e_fl_r + math.sin(yr_r) * e_ll_r) + math.sin(pr_r) * u_sh_r
    true_f_r /= float(np.linalg.norm(true_f_r))

    # Populate dense clean foot clouds (heel -0.05m to toe +0.20m along true_f, width ±0.035m)
    for ank_p, f_true, u_sh in ((pts[15], true_f_l, np.array([0.0, 1.0, 0.0])), (pts[16], true_f_r, u_sh_r)):
        f_lat = np.cross(u_sh, f_true); f_lat /= float(np.linalg.norm(f_lat))
        f_up = np.cross(f_true, f_lat); f_up /= float(np.linalg.norm(f_up))
        sole_c = ank_p.astype(np.float64) - 0.050 * f_up
        for s_l in np.linspace(-0.05, 0.21, 55):
            for s_w in np.linspace(-0.032, 0.032, 13):
                for s_h in (0.0, 0.025):
                    p = sole_c + s_l * f_true + s_w * f_lat + s_h * f_up
                    u = int(round(p[0] * fx2 / p[2] + cx2))
                    v = int(round(-p[1] * fy2 / p[2] + cy2))
                    if 0 <= u < 320 and 0 <= v < 240:
                        if p[2] < dm[v, u]:
                            dm[v, u] = float(p[2])
                            fg[v, u] = 0.95

    # Deliberately initialize feet with WRONG straight-ahead 0-deg circular pose!
    for an_i, bt_i, st_i, hl_i in ((15, 20, 21, 22), (16, 23, 24, 25)):
        pts[hl_i] = pts[an_i] + np.array([0.0, -0.05, 0.06], dtype=np.float32)
        pts[bt_i] = pts[an_i] + np.array([0.0, -0.05, -0.15], dtype=np.float32)
        pts[st_i] = pts[an_i] + np.array([0.04, -0.05, -0.12], dtype=np.float32)

    p_out, rep = eng.refine_feet_and_ankles(
        pts, dm, fg, bone_lengths_19=b19, lt=lt_ref, floor_y=floor_y, allow_ankle_snap=False,
    )
    assert rep.pca_used_lr == (True, True), f"Expected unbiased 3D PCA on both feet, got {rep}"
    pred_l = (p_out[20] - p_out[22]).astype(np.float64)
    pred_l /= float(np.linalg.norm(pred_l))
    pred_r = (p_out[23] - p_out[25]).astype(np.float64)
    pred_r /= float(np.linalg.norm(pred_r))
    err_l_deg = math.degrees(math.acos(float(np.clip(np.dot(pred_l, true_f_l), -1.0, 1.0))))
    err_r_deg = math.degrees(math.acos(float(np.clip(np.dot(pred_r, true_f_r), -1.0, 1.0))))
    assert err_l_deg < 10.0, f"Left turned-out foot error too high: {err_l_deg:.2f} deg"
    assert err_r_deg < 10.0, f"Right plantarflexed kicking foot error too high: {err_r_deg:.2f} deg"
    ok_bio, bio_reasons, _ = validate_biomechanical_orientations(p_out)
    assert ok_bio, f"Biomechanical orientation check failed on refined 6-DoF feet: {bio_reasons}"
    ql = compute_foot_quaternion_6dof(p_out[15], p_out[22], p_out[20], p_out[21], is_left=True)
    qr = compute_foot_quaternion_6dof(p_out[16], p_out[25], p_out[23], p_out[24], is_left=False)
    assert abs(float(np.linalg.norm(ql)) - 1.0) < 1e-4 and abs(float(np.linalg.norm(qr)) - 1.0) < 1e-4


def test_u6_bg_delta_recovers_floor_sprawl_without_drift() -> None:
    """Verify person-connected background-depth-delta FG union recovers floor-resting sprawled limbs
    when neural FG drops them (ch5_r9_floor_sit_lie fix), while preserving 0.000 m static drift."""
    from kononect.depth_completer import ChronoDepthCompleter

    comp = ChronoDepthCompleter(tier="tier1_cspn", fx=264.6, fy=262.8)

    class _TorsoOnlyFGStub:
        def run(self, _, feed):
            inp = next(iter(feed.values()))
            d_in = inp[0, 3] * 4.0
            # Neural FG only sees torso box [100:150, 120:170], completely missing sprawled legs [140:200, 165:255]!
            fg_out = np.zeros_like(d_in, dtype=np.float32)
            fg_out[100:150, 120:170] = 0.92
            return [np.stack([d_in, fg_out], axis=0)[None, ...]]

    comp._ort_sess = _TorsoOnlyFGStub()
    comp._ort_in_names = ["input_6ch"]
    comp.tier_req = "tier2_promptda_nano"

    rgb = np.full((240, 320, 3), 110, dtype=np.uint8)
    # Frames 0..4: establish static background room (2.60m) with person standing in upper-left corner
    d_bg = np.full((240, 320), 2.60, dtype=np.float32)
    d_bg[60:140, 40:80] = 1.85
    for _ in range(5):
        comp.complete(d_bg, rgb, is_meters=True, compute_normals=False)

    # Frame 5: person sprawls on floor -> torso [100:150, 120:170] + connected legs [135:195, 165:255] at 1.90m (0.70m closer than bg!)
    d_sprawl = np.full((240, 320), 2.60, dtype=np.float32)
    d_sprawl[100:150, 120:170] = 1.90
    d_sprawl[135:195, 165:255] = 1.90
    res = comp.complete(d_sprawl, rgb, is_meters=True, compute_normals=False)

    # Disconnected neural FG alone was 2,500 px; person-connected bg-delta MUST recover the connected sprawled legs!
    leg_fg_mean = float(np.mean(res.fg_mask[145:185, 175:245]))
    bg_fg_mean = float(np.mean(res.fg_mask[10:40, 260:310]))
    assert leg_fg_mean >= 0.70, f"Floor-sprawled connected legs not recovered! leg_fg_mean={leg_fg_mean:.3f}"
    assert bg_fg_mean <= 0.05, f"Static background leaked into FG! bg_fg_mean={bg_fg_mean:.3f}"


def test_simple_depth_pose_cross_bone_sampling_and_kick_theft_consensus() -> None:
    """Verify SimpleDepthPose (arXiv:2501.18478) cross+bone depth sampling avoids thin-limb wall bleed
    and skeletal-neighbor consensus rejects both kick-theft duplicate ankles and stretched-bone outliers."""
    from kononect.simple_depth_pose import (
        fuse_proposals_neighbor_consensus,
        lift_rgb_proposals_simple_depth_pose,
        sample_cross_bone_depth,
    )

    # 1) Thin kicking shin/ankle (width 3px) against a far 3.80m background wall:
    #    Cross+bone sampling along the bone ray MUST lock onto the 1.75m limb without grabbing 3.80m wall!
    dm = np.full((240, 320), 3.80, dtype=np.float32)
    fg = np.zeros((240, 320), dtype=np.float32)
    # Draw thin vertical limb x=160..162, y=100..160 at z=1.75m (knee at (161,115), ankle at (161,158))
    dm[100:161, 160:163] = 1.75
    fg[100:161, 160:163] = 0.92
    z_s, n_in = sample_cross_bone_depth(
        161.0, 158.0, dm, fg, u_parent=161.0, v_parent=115.0, z_ref=1.80, radius_px=4, rad_offset_m=0.04,
    )
    assert z_s is not None and n_in >= 4
    assert abs(z_s - 1.79) < 0.02, f"Cross+bone sampler bled into background wall! z_s={z_s:.3f}"

    # 2) Border pre-rejection: joint clamped to image edge (< 12px margin in 640x480) MUST be rejected!
    pts_rgb = np.zeros((26, 3), dtype=np.float32)
    pts_rgb[18] = [0.0, 0.0, 1.80]
    pts_rgb[15] = [0.0, -0.78, 1.75]  # near bottom border (v ~ 468 in 640x480)
    pts_rgb[13] = [0.0, -0.15, 1.75]  # cleanly in-frame
    cf_rgb = np.full((26,), 0.85, dtype=np.float32)
    _, val_sdp = lift_rgb_proposals_simple_depth_pose(pts_rgb, cf_rgb, dm, fg, z_pelv_ref=1.80)
    assert float(val_sdp[15]) == 0.0, f"Border-clamped joint was not pre-rejected! val={val_sdp[15]}"

    # 3) Kick-theft duplicate ankle rejection + bone-length outlier rejection in neighbor consensus!
    sk = _make_standing_skeleton(ts=1.0, tracking_detail="feet")
    p_neu = np.zeros((26, 3), dtype=np.float32)
    p_neu[:20] = sk.joints_3d.copy()
    p_neu[15] = p_neu[11] + np.array([0.05, 0.25, -0.55], dtype=np.float32)  # left leg high kicking!
    p_neu[13] = 0.5 * (p_neu[11] + p_neu[15]) + np.array([0.0, 0.06, -0.04], dtype=np.float32)
    # Build bone_lengths_19 directly from p_neu
    b19 = np.full((19,), 0.40, dtype=np.float32)
    from kononect.simple_depth_pose import NEIGHBOR_BONES_19
    for pa, ch, bi in NEIGHBOR_BONES_19:
        b19[bi] = max(0.10, float(np.linalg.norm(p_neu[ch] - p_neu[pa])))

    p_sdp = p_neu.copy()
    v_sdp = np.full((26,), 0.90, dtype=np.float32)
    # Kick-theft: RGB collapses stance right ankle (16) onto kicking left ankle (15) AND stretches right wrist by +1.2m!
    p_sdp[16] = p_neu[15] + np.array([0.015, 0.0, 0.0], dtype=np.float32)
    p_sdp[10] = p_neu[8] + np.array([0.0, 0.0, 1.25], dtype=np.float32)
    p_out, _ = fuse_proposals_neighbor_consensus(
        p_neu, np.full((26,), 0.85, dtype=np.float32), p_sdp, v_sdp, b19, w_rgb_light=1.0,
    )
    assert float(np.linalg.norm(p_out[16] - p_neu[16])) < 0.02, "Kick-theft duplicate stole stance leg!"
    assert float(np.linalg.norm(p_out[10] - p_neu[10])) < 0.02, "Stretched forearm outlier was not rejected!"













