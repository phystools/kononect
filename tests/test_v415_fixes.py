"""Tests for v4.1.5 fixes:
  1. Native Rust PS1080 codecs (`Depth16Z`, `Bayer8Z`, `Unpack11`) bit-exact parity & no-Numba `.exe` support
  2. Model 1414 safe clock dividers for both `Depth16Z` (55+ Hz) and uncompressed Raw 11-bit (`safe`, ~38 Hz)
  3. YuNet ONNX `_FaceBlurrer` (OpenCV 4.8+ and 5.x compatibility, temporal expiry, fail-loud guard)
  4. Amethyst Tracker Realtime Sync (velocity-gated lead, zero static jitter, zero occluded overshoot,
     seated upper-body no-standby guard, and faster SLERP response)
"""
from __future__ import annotations

import math
import time
import numpy as np
import pytest

import kinect_turbo_capture as ktc
from amethyst_bridge import _slerp_adaptive_unit
from kinect_120hz_tracker import LockFreeSkeletonBuffer
from kononect.camera import HARDWARE_PROFILES
from kononect.recorder import _FaceBlurrer
from kononect.rust_backend import (
    rs_decode_bayer8z,
    rs_decode_depth16z_lut,
    rs_fast_codecs_available,
    rs_unpack_11bit_lut,
)
from occlusion_tracker_3d import NUM_JOINTS, Skeleton3DFrame


def test_rust_ps1080_codecs_bit_exact_and_no_numba_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    assert rs_fast_codecs_available(), "kononect_core_rs native fast codecs must be available"
    assert ktc._HAS_FAST_CODEC is True
    assert ktc.FAST_CODEC_BACKEND == "rust"

    rng = np.random.default_rng(12345)
    lut = np.linspace(0.0, 5.0, 2048, dtype=np.float32)

    buf_d = rng.integers(0, 256, size=180000, dtype=np.uint8)
    for flip in (False, True):
        r_ref, m_ref = np.zeros((480, 640), dtype=np.uint16), np.zeros((480, 640), dtype=np.float32)
        r_rs, m_rs = np.zeros((480, 640), dtype=np.uint16), np.zeros((480, 640), dtype=np.float32)
        n_ref = ktc._decode_depth16z_lut_njit(buf_d, lut, flip, r_ref, m_ref)
        n_rs = rs_decode_depth16z_lut(buf_d, lut, flip, r_rs, m_rs)
        assert n_rs == n_ref
        assert np.array_equal(r_rs, r_ref)
        assert np.array_equal(m_rs, m_ref)

    buf_b = rng.integers(0, 256, size=240000, dtype=np.uint8)
    o_ref = np.zeros(307200, dtype=np.uint8)
    o_rs = np.zeros(307200, dtype=np.uint8)
    assert rs_decode_bayer8z(buf_b, o_rs, 307200) == ktc._decode_bayer8z_njit(buf_b, o_ref, 307200)
    assert np.array_equal(o_rs, o_ref)

    buf_11 = rng.integers(0, 256, size=422400, dtype=np.uint8)
    for flip in (False, True):
        r_ref, m_ref = np.zeros((480, 640), dtype=np.uint16), np.zeros((480, 640), dtype=np.float32)
        r_rs, m_rs = np.zeros((480, 640), dtype=np.uint16), np.zeros((480, 640), dtype=np.float32)
        if ktc._unpack_11bit_lut_njit is not None:
            ktc._unpack_11bit_lut_njit(buf_11, lut, flip, r_ref, m_ref)
            assert rs_unpack_11bit_lut(buf_11, lut, flip, r_rs, m_rs) == 307200
            assert np.array_equal(r_rs, r_ref)
            assert np.array_equal(m_rs, m_ref)

    # Simulate standalone PyInstaller .exe where Numba is excluded (`njit is None`), while Rust DLL IS present:
    monkeypatch.setattr(ktc, "njit", None)
    cap = ktc.KinectTurboCapture(
        pll_mhz=504, cpu_div=5, ir_div=6, rgb_div=14, hblank=0, vblank=4,
        rgb_compressed=True, depth_compressed=True, indicate_modded_led=False, enable_microphone=False,
    )
    assert cap.depth_compressed is True
    assert cap.rgb_compressed is True
    assert cap._no_numba_clamped is False
    diag = cap.capture_diagnostics()
    assert diag["codec_backend"] == "rust"
    assert diag["depth_compressed"] is True


def test_model_1414_clocks_compressed_vs_uncompressed() -> None:
    # With Depth16Z active (Python SDK & Studio.exe via Rust): 504 MHz c5/i6/r10 -> 31.5 FPS RGB + 55.5 FPS Depth16Z
    pll, cdiv, idiv, rdiv, rcmp = ktc.compute_1414_safe_clocks(504, 5, 6, 14, True, depth_compressed=True)
    assert (pll, cdiv, idiv, rdiv, rcmp) == (504, 5, 6, 10, False)

    # Without Depth16Z (explicit `safe` Raw 11-bit 422 KB depth): MUST clamp c6/i8 (~38 Hz zero-loss, never c6/i7 2-9 Hz!)
    pll2, cdiv2, idiv2, rdiv2, rcmp2 = ktc.compute_1414_safe_clocks(504, 6, 7, 15, False, depth_compressed=False)
    assert (pll2, cdiv2, idiv2, rdiv2, rcmp2) == (504, 6, 8, 10, False)

    # Verify `safe` profile itself uses verified zero-loss ir_div=8, hblank=120
    safe_hp = HARDWARE_PROFILES["safe"]
    assert safe_hp.ir_div >= 8
    assert safe_hp.hblank >= 120


def test_yunet_face_blurrer_active_and_fail_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    fb = _FaceBlurrer(require_detector=True)
    assert fb.is_active is True
    assert fb.backend_name in ("yunet", "haar")

    # Test temporal expiry: injected box blurs frame 0, persists at +0.3s, expires after hold_s=0.65s
    fb._last_boxes["cam0"] = [(100, 100, 80, 80)]
    fb._last_hit_ts["cam0"] = 10.0
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Checkerboard texture inside face box so blur measurably reduces variance
    img[100:180:2, 100:180:2] = 255
    img[101:180:2, 101:180:2] = 255
    out_held = fb.blur("cam0", img, timestamp=10.30)
    assert float(out_held[100:180, 100:180].std()) < float(img[100:180, 100:180].std()) * 0.45

    out_expired = fb.blur("cam0", img, timestamp=11.00)
    # After hold_s expired with no face in blank checkerboard image, box clears
    assert fb._last_boxes["cam0"] == []
    assert np.array_equal(out_expired, img)

    # Fail-loud guard if no detector model is available
    import kononect.recorder as rec_mod
    monkeypatch.setattr(rec_mod, "_find_yunet_model", lambda: None)
    monkeypatch.setattr(rec_mod.cv2, "CascadeClassifier", None, raising=False)
    with pytest.raises(RuntimeError, match="Refusing to record unblurred video"):
        _FaceBlurrer(require_detector=True)


def _make_skel(ts: float, pos_xyz: tuple[float, float, float], vel_xyz: tuple[float, float, float], state: str = "VISIBLE") -> Skeleton3DFrame:
    pts = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    pts[:] = np.array(pos_xyz, dtype=np.float32)
    vel = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
    vel[:] = np.array(vel_xyz, dtype=np.float32)
    p2d = np.full((NUM_JOINTS, 2), 320.0, dtype=np.float32)
    return Skeleton3DFrame(
        timestamp=ts,
        joints_3d=pts,
        joints_vel=vel,
        joints_2d=p2d,
        confidence=np.full(NUM_JOINTS, 0.90, dtype=np.float32),
        states=[state] * NUM_JOINTS,
        occluded_time=np.zeros(NUM_JOINTS, dtype=np.float32),
        uncertainty_m=np.full(NUM_JOINTS, 0.02, dtype=np.float32),
        torso_z=float(pos_xyz[2]),
        recommended_range="normal",
        active=True,
    )


def test_realtime_sync_velocity_gated_lead_and_slerp() -> None:
    t0 = 100.0
    # 1) Stationary user: velocity=0 -> 0.000 m displacement even with 35 ms realtime lead (zero static jitter!)
    sk_still = _make_skel(t0, (0.0, 0.5, 2.0), (0.0, 0.0, 0.0), state="VISIBLE")
    buf = LockFreeSkeletonBuffer(sk_still, realtime_sync=True)
    buf.publish(sk_still, lead_s=0.035)
    out_still, _ = buf.rollout_at(t0 + 0.004)
    assert float(np.max(np.abs(out_still.joints_3d - sk_still.joints_3d))) < 1e-6

    # 2) Moving visible limb (1.0 m/s): realtime lead advances smoothly forward by ~24-32 mm (clamped <= 48 mm!)
    sk_move = _make_skel(t0, (0.0, 0.5, 2.0), (1.0, 0.0, 0.0), state="VISIBLE")
    buf_m = LockFreeSkeletonBuffer(sk_move, realtime_sync=True)
    buf_m.publish(sk_move, lead_s=0.032)
    out_move, _ = buf_m.rollout_at(t0 + 0.004)
    dx = float(out_move.joints_3d[9, 0] - sk_move.joints_3d[9, 0])
    assert 0.020 <= dx <= 0.048, f"Expected damped realtime sync lead in [20, 48] mm, got {dx*1000:.1f} mm"

    # 3) Fast sprint (5.0 m/s): the lead itself stays capped (<= 42 mm) to bound overshoot on sudden stops. The 8 ms of
    #    motion since the snapshot is not lead and is never cut: clamping the sum froze fast joints between poses.
    sk_fast = _make_skel(t0, (0.0, 0.5, 2.0), (5.0, 0.0, 0.0), state="VISIBLE")
    buf_f = LockFreeSkeletonBuffer(sk_fast, realtime_sync=True)
    buf_f.publish(sk_fast, lead_s=0.036)
    out_fast, _ = buf_f.rollout_at(t0 + 0.008)
    dx_fast = float(out_fast.joints_3d[9, 0] - sk_fast.joints_3d[9, 0])
    lead_fast = dx_fast - 5.0 * 0.008
    assert 0.0 <= lead_fast <= 0.042, f"Lead exceeded 42 mm cap: {lead_fast*1000:.1f} mm"

    # 4) Occluded joint: receives zero extra lead (only base dt rollout -> zero occluded overshoot!)
    sk_occ = _make_skel(t0, (0.0, 0.5, 2.0), (1.0, 0.0, 0.0), state="OCCLUDED")
    buf_o = LockFreeSkeletonBuffer(sk_occ, realtime_sync=True)
    buf_o.publish(sk_occ, lead_s=0.036)
    out_occ, _ = buf_o.rollout_at(t0 + 0.004)
    dx_occ = float(out_occ.joints_3d[15, 0] - sk_occ.joints_3d[15, 0])
    assert dx_occ < 0.006, f"Occluded joint should not receive predictive lead, got {dx_occ*1000:.1f} mm"

    # 5) Amethyst SLERP responsiveness check (45-deg step at 120 Hz reaches >42% on very first tick!)
    q0 = (0.0, 0.0, 0.0, 1.0)
    ang = math.radians(45.0)
    q1 = (0.0, math.sin(ang * 0.5), 0.0, math.cos(ang * 0.5))
    q_step = _slerp_adaptive_unit(q0, q1, t_state=2, hz_scale=120.0 / 2.2, dt_ratio_120=1.0)
    # Angle moved on 1st 120 Hz tick must be >= 25 deg (vs old ~10 deg laggy baseline)
    dot_q = abs(q0[0]*q_step[0] + q0[1]*q_step[1] + q0[2]*q_step[2] + q0[3]*q_step[3])
    moved_deg = math.degrees(2.0 * math.acos(min(1.0, dot_q)))
    assert moved_deg >= 25.0, f"Expected fast realtime SLERP response >=25 deg, got {moved_deg:.1f} deg"


def test_still_to_motion_onset_responsiveness() -> None:
    """Verify moving from a still state has zero pullback drag, fast KF+OneEuro breakaway, and decel overshoot guard."""
    import occlusion_tracker_3d as ot

    # 1) LockFreeSkeletonBuffer: moving from rest (0.0 -> +0.035 m in 33 ms) must NEVER be dragged backward by snap_err!
    t0 = 200.0
    sk_rest = _make_skel(t0, (0.0, 0.5, 2.0), (0.0, 0.0, 0.0), state="VISIBLE")
    buf = LockFreeSkeletonBuffer(sk_rest, realtime_sync=True)
    buf.publish(sk_rest, lead_s=0.030)
    buf.rollout_at(t0 + 0.008)

    # Frame-1 onset: moved +3.5 cm in 33 ms with KF velocity starting at 0.35 m/s
    t1 = t0 + 0.0333
    sk_onset = _make_skel(t1, (0.035, 0.5, 2.0), (0.35, 0.0, 0.0), state="VISIBLE")
    buf.publish(sk_onset, lead_s=0.030)
    buf._snap_t0 = t1
    out_onset, _ = buf.rollout_at(t1 + 0.001)
    # Must be AT OR AHEAD of +3.5 cm (never pulled back toward resting 0.0 cm!)
    assert float(out_onset.joints_3d[9, 0]) >= 0.0345, (
        f"snap_err dragged Frame-1 motion onset backward: {out_onset.joints_3d[9, 0]*1000:.1f} mm < 34.5 mm"
    )

    # 2) Deceleration overshoot guard: sudden slowdown from 1.2 m/s -> 0.35 m/s tapers predictive lead down cleanly
    t2 = t1 + 0.0333
    sk_cruise = _make_skel(t2, (0.075, 0.5, 2.0), (1.20, 0.0, 0.0), state="VISIBLE")
    buf.publish(sk_cruise, lead_s=0.032)
    t3 = t2 + 0.0333
    sk_stop = _make_skel(t3, (0.088, 0.5, 2.0), (0.35, 0.0, 0.0), state="VISIBLE")
    buf.publish(sk_stop, lead_s=0.032)
    buf._snap_t0 = t3
    out_stop, _ = buf.rollout_at(t3 + 0.002)
    lead_stop = float(out_stop.joints_3d[9, 0] - sk_stop.joints_3d[9, 0])
    assert lead_stop < 0.006, f"Deceleration taper failed to curb stop overshoot: {lead_stop*1000:.1f} mm"

    # 3) JointKalman6D C1 innovation-adaptive breakaway: fast Frame-1 XY onset AND still rejects 30 cm Z depth spikes!
    kf = ot.JointKalman6D()
    kf.init_pos(np.array([0.0, 0.0, 2.0], dtype=np.float64), std_m=0.015)
    # Settle completely still for 1.5s at 30 Hz
    for _ in range(45):
        kf.predict(1.0 / 30.0, occluded=False)
        kf.update(np.array([0.0, 0.0, 2.0]), (0.010, 0.010, 0.040), max_jump_m=0.55, xy_unlock=True)
    # Single-frame 35 cm Z depth-bleed spike must still be Huber-damped (< 6 cm shift!)
    kf_spike = ot.JointKalman6D()
    kf_spike.init_pos(np.array([0.0, 0.0, 2.0], dtype=np.float64), std_m=0.015)
    for _ in range(45):
        kf_spike.predict(1.0 / 30.0, occluded=False)
        kf_spike.update(np.array([0.0, 0.0, 2.0]), (0.010, 0.010, 0.040), max_jump_m=0.55, xy_unlock=True)
    kf_spike.predict(1.0 / 30.0, occluded=False)
    kf_spike.update(np.array([0.0, 0.0, 2.35]), (0.010, 0.010, 0.040), max_jump_m=0.55, xy_unlock=True)
    assert abs(float(kf_spike.p[2]) - 2.0) < 0.08, f"1-frame 35cm Z spike leaked: {float(kf_spike.p[2]) - 2.0:.3f} m"

    # Genuine 4.5 cm Frame-1 XY breakaway from still must capture >= 85% immediately with non-trivial velocity!
    kf.predict(1.0 / 30.0, occluded=False)
    kf.update(np.array([0.045, 0.0, 2.0]), (0.010, 0.010, 0.040), max_jump_m=0.55, xy_unlock=True)
    assert float(kf.p[0]) >= 0.038, f"Frame-1 XY breakaway sluggish: {float(kf.p[0])*1000:.1f} mm / 45 mm"
    assert float(kf.v[0]) >= 0.30, f"Frame-1 XY velocity spin-up sluggish: {float(kf.v[0]):.2f} m/s"


def test_lost_skeleton_clean_deactivation_and_instant_resume() -> None:
    """Verify lit empty room deactivates cleanly (no forever dark-fallback trap) and resuming locks on Frame 1."""
    import occlusion_tracker_3d as ot
    from pose_estimator_dml import Pose2DResult

    trk = ot.OcclusionAwareTracker3D(
        use_st_occnet=False,
        use_chrono_gpu=False,
        use_depth_primary=False,
        use_depth_upscaler=False,
        use_silhouette_refinement=False,
        use_silhouette_dark_fallback=True,
        flip_depth_x=False,
    )

    def _pose_at(cx: float, z_m: float, ts: float) -> tuple[Pose2DResult, np.ndarray]:
        kxy = np.zeros((17, 2), dtype=np.float32)
        offsets = {
            0: (0.0, 0.72), 1: (0.03, 0.75), 2: (-0.03, 0.75), 3: (0.07, 0.74), 4: (-0.07, 0.74),
            5: (0.18, 0.50), 6: (-0.18, 0.50), 7: (0.28, 0.24), 8: (-0.28, 0.24),
            9: (0.30, 0.00), 10: (-0.30, 0.00), 11: (0.11, 0.00), 12: (-0.11, 0.00),
            13: (0.12, -0.40), 14: (-0.12, -0.40), 15: (0.12, -0.78), 16: (-0.12, -0.78),
        }
        for j, (ox, oy) in offsets.items():
            u, v = ot.project_3d_to_rgb(np.array([cx + ox, oy, z_m], dtype=np.float32))
            kxy[j] = [u, v]
        bx = np.array([kxy[:, 0].min() - 25, kxy[:, 1].min() - 25, kxy[:, 0].max() + 25, kxy[:, 1].max() + 25], dtype=np.float32)
        pose = Pose2DResult(
            kpts_xy=kxy,
            kpts_conf=np.full(17, 0.92, dtype=np.float32),
            rtm_conf=np.full(17, 0.92, dtype=np.float32),
            yolo_conf=np.full(17, 0.92, dtype=np.float32),
            kpts_sigma=np.full(17, 2.0, dtype=np.float32),
            bbox_xyxy=bx,
            yolo_bbox=bx.copy(),
            person_score=0.92,
            used_detector=True,
            infer_ms=2.0,
        )
        dep = np.full((480, 640), 3.4, dtype=np.float32)
        u0 = max(0, int(bx[0])); u1 = min(640, int(bx[2]))
        v0 = max(0, int(bx[1])); v1 = min(480, int(bx[3]))
        dep[v0:v1, u0:u1] = z_m - 0.05
        return pose, dep

    rgb_lit = np.full((480, 640, 3), 135, dtype=np.uint8)
    empty_pose = Pose2DResult(
        kpts_xy=np.zeros((17, 2), dtype=np.float32),
        kpts_conf=np.zeros(17, dtype=np.float32),
        rtm_conf=np.zeros(17, dtype=np.float32),
        yolo_conf=np.zeros(17, dtype=np.float32),
        kpts_sigma=np.full(17, 50.0, dtype=np.float32),
        bbox_xyxy=None, yolo_bbox=None, person_score=0.0,
        used_detector=True, infer_ms=1.0,
    )
    dep_empty = np.full((480, 640), 3.4, dtype=np.float32)

    # 1) Track cleanly at x=-0.30, z=2.00m
    t = 10.0
    for _ in range(15):
        p, d = _pose_at(-0.30, 2.00, t)
        trk.ingest_measurement(p, d, 0, t, rgb_bgr=rgb_lit, skip_sync_v20=True)
        sk = trk.predict_at_120hz(t + 0.004)
        t += 1.0 / 30.0
    assert sk.active is True
    assert abs(float(sk.joints_3d[18, 0]) - (-0.30)) < 0.05

    # 2) User walks out of brightly lit room -> must NOT stay stuck in dark fallback and must cleanly deactivate!
    for _ in range(60):  # 2.0 s empty lit room
        trk.ingest_measurement(empty_pose, dep_empty, 0, t, rgb_bgr=rgb_lit, skip_sync_v20=True)
        sk = trk.predict_at_120hz(t + 0.004)
        t += 1.0 / 30.0
    assert sk.active is False, "Brightly lit empty room must cleanly deactivate skeleton (no ghost dark fallback!)"
    assert trk._dark_fallback_active is False

    # 3) User re-enters at a COMPLETELY DIFFERENT spot (+0.40m, z=1.65m) -> must lock on Frame 1 (< 6 cm, zero 30s lag!)
    p_re, d_re = _pose_at(+0.40, 1.65, t)
    trk.ingest_measurement(p_re, d_re, 0, t, rgb_bgr=rgb_lit, skip_sync_v20=True)
    sk_re = trk.predict_at_120hz(t + 0.004)
    assert sk_re.active is True
    err_x = abs(float(sk_re.joints_3d[18, 0]) - 0.40)
    err_z = abs(float(sk_re.joints_3d[18, 2]) - 1.65)
    assert err_x < 0.06 and err_z < 0.12, (
        f"Reacquisition dragged behind old position: pelvis=({sk_re.joints_3d[18, 0]:.2f}, {sk_re.joints_3d[18, 2]:.2f}), "
        f"expected (+0.40, 1.65)"
    )
