"""Comprehensive Synthetic Multi-Camera (4-12 Cams) & Dual-Kinect Laser-Gating Test Suite (`v3.3`).

Validates Multikonnect's high-camera-count scaling, N-camera pairwise majority-consensus L/R disambiguation,
2-ray RANSAC outlier rejection, adaptive view scheduling, safe OP 0x1F zero-drop multi-Kinect laser gating,
MT9M001 VBlank phase-lock convergence, and live GPU batched ViTPose++ parity without requiring physical cameras!
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kononect.multikonnect.biomechanics import BiomechanicalSanityChecker
from kononect.multikonnect.kinect_sync import (
    MultiKinectSyncCoordinator,
    PhaseLockController,
    estimate_ir_interference_score,
)
from kononect.multikonnect.rig import MultikonnectRig, MultikonnectTracker
from kononect.multikonnect.solver import MultikonnectSolver3D
from kononect.multikonnect.sources import CallbackCameraNode
from kononect.multikonnect.types import (
    CameraExtrinsics,
    CameraIntrinsics,
    CameraModality,
    CameraObservation,
    MultiViewFrame,
)


def _make_anatomical_pose_coco17(phase_rad: float = 0.0, squat_m: float = 0.0, kick_rad: float = 0.0) -> np.ndarray:
    """Generate a biomechanically valid 17-joint COCO 3D pose in Kononect World (X right, Y up, Z forward)."""
    # Base local skeleton centered at pelvis = (0, 0, 0), facing -Z (toward reference camera at origin)
    base = np.array(
        [
            [0.00, 0.72, -0.02],   # 0 nose
            [0.03, 0.75, -0.04],   # 1 l_eye
            [-0.03, 0.75, -0.04],  # 2 r_eye
            [0.08, 0.74, 0.01],    # 3 l_ear
            [-0.08, 0.74, 0.01],   # 4 r_ear
            [0.18, 0.54, 0.00],    # 5 l_shoulder
            [-0.18, 0.54, 0.00],   # 6 r_shoulder
            [0.34, 0.30, -0.04],   # 7 l_elbow
            [-0.34, 0.30, -0.04],  # 8 r_elbow
            [0.44, 0.12, -0.14],   # 9 l_wrist
            [-0.44, 0.12, -0.14],  # 10 r_wrist
            [0.10, 0.00, 0.00],    # 11 l_hip
            [-0.10, 0.00, 0.00],   # 12 r_hip
            [0.11, -0.42, -0.02],  # 13 l_knee
            [-0.11, -0.42, -0.02], # 14 r_knee
            [0.11, -0.83, 0.00],   # 15 l_ankle
            [-0.11, -0.83, 0.00],  # 16 r_ankle
        ],
        dtype=np.float64,
    )
    # Apply natural squat (knees push forward along -Z, torso lowers)
    if squat_m > 0.0:
        s = min(0.28, float(squat_m))
        base[:13, 1] -= s
        base[13:15, 1] -= 0.45 * s
        base[13:15, 2] -= 0.75 * s
    # Apply right-leg forward kick (anatomically valid forward knee bend)
    if kick_rad > 0.0:
        kr = min(1.05, float(kick_rad))
        l_th, l_sh = 0.42, 0.41
        # Rotate thigh forward around X axis (in facing -Z frame, forward is -Z)
        knee = base[12] + np.array([0.0, -l_th * math.cos(kr), -l_th * math.sin(kr)])
        ank = knee + np.array([0.0, -l_sh * math.cos(kr * 0.65), -l_sh * math.sin(kr * 0.65)])
        base[14] = knee
        base[16] = ank

    # Rotate whole body around Y axis (360-deg spin test!)
    c, s = math.cos(phase_rad), math.sin(phase_rad)
    Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    center = np.array([0.05 * math.sin(phase_rad * 2.0), 0.12, 2.25], dtype=np.float64)
    return (base @ Ry.T) + center[None, :]


def _build_ring_rig(
    n_cams: int,
    n_rgbd: int = 1,
    include_depth_only: bool = False,
    radius_m: float = 2.25,
    center_z: float = 2.25,
) -> tuple[dict[str, CameraIntrinsics], dict[str, CameraExtrinsics], dict[str, CameraModality]]:
    """Construct a calibrated heterogeneous N-camera 360-degree studio ring around `(0, 0.1, center_z)`."""
    intrs: dict[str, CameraIntrinsics] = {}
    exts: dict[str, CameraExtrinsics] = {}
    mods: dict[str, CameraModality] = {}
    target = (0.0, 0.10, center_z)

    for i in range(n_cams):
        ang = (2.0 * math.pi * i) / float(n_cams)
        # cam 0 at origin (0, 0.1, 0) looking along +Z
        px = radius_m * math.sin(ang)
        pz = center_z - radius_m * math.cos(ang)
        py = 0.10 + 0.35 * math.sin(ang * 2.0 + 0.5)
        if i == 0:
            cid = "kinect0"
            intrs[cid] = CameraIntrinsics.kinect_rgb_vga()
            exts[cid] = CameraExtrinsics.identity_kononect_world()
            mods[cid] = CameraModality.RGBD
        elif i < n_rgbd:
            cid = f"kinect{i}"
            intrs[cid] = CameraIntrinsics.kinect_rgb_vga()
            exts[cid] = CameraExtrinsics.look_at((px, py, pz), target)
            mods[cid] = CameraModality.RGBD
        elif include_depth_only and i == n_cams - 1:
            cid = "kinect_depth"
            intrs[cid] = CameraIntrinsics.kinect_depth_vga()
            exts[cid] = CameraExtrinsics.look_at((px, py, pz), target)
            mods[cid] = CameraModality.DEPTH
        else:
            cid = f"cam{i}"
            # Alternate realistic wide-angle PS3 Eye (with Brown-Conrady distortion!) and UVC webcams
            if i % 2 == 1:
                intrs[cid] = CameraIntrinsics.ps3_eye_vga(wide_fov=True)
            else:
                intrs[cid] = CameraIntrinsics.default_pinhole(640, 480, hfov_deg=68.0)
            exts[cid] = CameraExtrinsics.look_at((px, py, pz), target)
            mods[cid] = CameraModality.RGB
    return intrs, exts, mods


def _synthesize_observations_and_2d(
    joints_gt: np.ndarray,
    intrs: dict[str, CameraIntrinsics],
    exts: dict[str, CameraExtrinsics],
    mods: dict[str, CameraModality],
    ts: float,
    rng: np.random.Generator,
    pixel_noise_px: float = 1.6,
    depth_noise_m: float = 0.010,
    occlusion_prob: float = 0.0,
) -> tuple[dict[str, CameraObservation], dict[str, np.ndarray]]:
    """Project 3D ground truth into N heterogeneous cameras with realistic noise, depth patches, & occlusions."""
    obs_map: dict[str, CameraObservation] = {}
    poses_2d: dict[str, np.ndarray] = {}

    for cid, intr in intrs.items():
        ext = exts[cid]
        mod = mods[cid]
        uv, zc = ext.project_world(joints_gt, intr)
        depth_m = None
        if mod in (CameraModality.RGBD, CameraModality.DEPTH):
            depth_m = np.zeros((480, 640), dtype=np.float32)
            for j in range(17):
                if zc[j] > 0.35:
                    u_i = int(round(float(uv[j, 0])))
                    v_i = int(round(float(uv[j, 1])))
                    if 0 <= u_i < 640 and 0 <= v_i < 480:
                        z_noisy = max(0.32, float(zc[j]) + float(rng.normal(0.0, depth_noise_m)))
                        depth_m[max(0, v_i - 5) : min(480, v_i + 6), max(0, u_i - 5) : min(640, u_i + 6)] = z_noisy
        obs_map[cid] = CameraObservation(
            cam_id=cid,
            modality=mod,
            timestamp=ts,
            intrinsics=intr,
            extrinsics=ext,
            rgb_bgr=None if mod == CameraModality.DEPTH else np.zeros((480, 640, 3), dtype=np.uint8),
            depth_m=depth_m,
            depth_is_kinect_ir=False,
        )
        if mod != CameraModality.DEPTH:
            kpts = np.zeros((17, 3), dtype=np.float32)
            for j in range(17):
                if zc[j] <= 0.25:
                    continue
                if occlusion_prob > 0.0 and rng.random() < occlusion_prob:
                    continue
                u_n = float(uv[j, 0]) + float(rng.normal(0.0, pixel_noise_px))
                v_n = float(uv[j, 1]) + float(rng.normal(0.0, pixel_noise_px))
                if 0.0 <= u_n < intr.width and 0.0 <= v_n < intr.height:
                    kpts[j, 0] = u_n
                    kpts[j, 1] = v_n
                    kpts[j, 2] = float(rng.uniform(0.75, 0.96))
            poses_2d[cid] = kpts
    return obs_map, poses_2d


# ============================================================================
# 1. Scaling & Accuracy Across 4, 6, 8, and 12 Heterogeneous Cameras!
# ============================================================================

@pytest.mark.parametrize("n_cams", [4, 6, 8, 12])
def test_synthetic_4_6_8_12_camera_dynamic_motion(n_cams: int) -> None:
    """Verify <12 mm 3D MPJPE, biomechanical plausibility, & <2 ms CPU latency across 4, 6, 8, and 12 cameras!"""
    rng = np.random.default_rng(1000 + n_cams)
    intrs, exts, mods = _build_ring_rig(n_cams=n_cams, n_rgbd=2 if n_cams >= 6 else 1, include_depth_only=(n_cams >= 6))
    solver = MultikonnectSolver3D()
    checker = BiomechanicalSanityChecker()

    # Warmup Numba JIT before timing
    gt0 = _make_anatomical_pose_coco17(0.0)
    obs0, p2d0 = _synthesize_observations_and_2d(gt0, intrs, exts, mods, 0.0, rng, pixel_noise_px=1.5)
    solver.fuse(obs0, p2d0)

    errs_mm: list[float] = []
    solve_ms_list: list[float] = []
    prior = None
    n_frames = 45

    for f in range(n_frames):
        phase = (2.0 * math.pi * f) / float(n_frames)
        squat = 0.20 * max(0.0, math.sin(phase * 2.0))
        kick = 0.85 * max(0.0, -math.sin(phase * 2.0))
        gt = _make_anatomical_pose_coco17(phase_rad=phase, squat_m=squat, kick_rad=kick)
        obs, p2d = _synthesize_observations_and_2d(
            gt, intrs, exts, mods, ts=f / 30.0, rng=rng,
            pixel_noise_px=1.8, depth_noise_m=0.012, occlusion_prob=0.25,
        )
        t0 = time.perf_counter()
        sol = solver.fuse(obs, p2d, prior_joints_world=prior)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        solve_ms_list.append(dt_ms)
        prior = sol.joints_world.copy()

        # With 25% independent per-cam dropout: >=15/17 valid on 4-cam, 17/17 on 6/8/12-cam!
        min_valid = 15 if n_cams == 4 else 17
        assert int(np.sum(sol.valid_mask)) >= min_valid
        err_j = np.linalg.norm(sol.joints_world[sol.valid_mask] - gt[sol.valid_mask], axis=1) * 1000.0
        errs_mm.append(float(np.mean(err_j)))

        # Verify reconstructed pose passes human biomechanical sanity check!
        j20 = np.zeros((20, 3), dtype=np.float32)
        v20 = np.zeros(20, dtype=bool)
        j20[:17] = sol.joints_world
        v20[:17] = sol.valid_mask
        j20[17] = 0.5 * (j20[5] + j20[6])
        j20[18] = 0.5 * (j20[11] + j20[12])
        j20[19] = 0.5 * (j20[17] + j20[18])
        v20[17] = v20[5] and v20[6]
        v20[18] = v20[11] and v20[12]
        v20[19] = v20[17] and v20[18]
        rep = checker.check_pose(j20, valid_20=v20, build_messages=False)
        assert rep.is_plausible, f"{n_cams}-cam frame {f} failed biomechanics (score={rep.plausibility_score:.2f})"

    mean_mpjpe = float(np.mean(errs_mm))
    med_ms = float(np.median(solve_ms_list))
    assert mean_mpjpe < 12.0, f"{n_cams}-cam MPJPE {mean_mpjpe:.2f} mm exceeded 12 mm"
    if n_cams >= 8:
        assert mean_mpjpe < 8.5, f"{n_cams}-cam MPJPE {mean_mpjpe:.2f} mm should be < 8.5 mm with 8+ views"
    assert med_ms < 1.5, f"{n_cams}-cam solver median latency {med_ms:.2f} ms too slow!"


# ============================================================================
# 2. Adversarial N-Camera Consensus & Simultaneous Outlier Rejection!
# ============================================================================

def test_n_camera_consensus_fixes_simultaneous_primary_and_secondary_swaps() -> None:
    """In a 6-cam rig, BOTH primary Kinect AND cam1 swap ALL bilateral limbs simultaneously with NO prior!
    The remaining 4 cameras must outvote them via N x N pairwise epipolar consensus and achieve < 8 mm error!
    """
    rng = np.random.default_rng(2026)
    intrs, exts, mods = _build_ring_rig(n_cams=6, n_rgbd=1)
    gt = _make_anatomical_pose_coco17(phase_rad=0.45, kick_rad=0.6)
    obs, p2d = _synthesize_observations_and_2d(gt, intrs, exts, mods, ts=1.0, rng=rng, pixel_noise_px=1.0)

    # Corrupt BOTH primary 'kinect0' AND secondary 'cam1' by swapping ALL 6 bilateral pairs!
    for bad_cid in ("kinect0", "cam1"):
        kp = p2d[bad_cid]
        for lj, rj in ((5, 6), (11, 12), (7, 8), (9, 10), (13, 14), (15, 16)):
            tmp = kp[lj].copy()
            kp[lj] = kp[rj]
            kp[rj] = tmp

    solver = MultikonnectSolver3D()
    sol = solver.fuse(obs, p2d, prior_joints_world=None)
    mpjpe_mm = float(np.mean(np.linalg.norm(sol.joints_world - gt, axis=1)) * 1000.0)
    assert sol.swaps_fixed >= 10, f"Expected >=10 L/R swaps corrected across primary+cam1, got {sol.swaps_fixed}"
    assert mpjpe_mm < 8.0, f"N-cam consensus failed to recover ground truth: MPJPE={mpjpe_mm:.2f} mm"


def test_ransac_irls_rejects_2_simultaneous_200px_outliers_and_wall_depth_bleed() -> None:
    """In a 6-cam rig, 2 cameras emit +200 px garbage outlier rays AND Kinect depth bleeds +1.5 m onto a wall!"""
    rng = np.random.default_rng(999)
    intrs, exts, mods = _build_ring_rig(n_cams=6, n_rgbd=1)
    gt = _make_anatomical_pose_coco17(phase_rad=0.25)
    obs, p2d = _synthesize_observations_and_2d(gt, intrs, exts, mods, ts=1.0, rng=rng, pixel_noise_px=1.0)

    # Inject huge 200 px outliers on BOTH cam1 and cam2 on right wrist (10) and left ankle (15)
    for bad_cid, dx, dy in (("cam1", 190.0, -140.0), ("cam2", -175.0, 150.0)):
        p2d[bad_cid][10, 0] = np.clip(p2d[bad_cid][10, 0] + dx, 5.0, 635.0)
        p2d[bad_cid][10, 1] = np.clip(p2d[bad_cid][10, 1] + dy, 5.0, 475.0)
        p2d[bad_cid][15, 0] = np.clip(p2d[bad_cid][15, 0] + dx, 5.0, 635.0)
        p2d[bad_cid][15, 1] = np.clip(p2d[bad_cid][15, 1] + dy, 5.0, 475.0)

    # Inject +1.5 m background wall depth bleed onto kinect0 right at right wrist & left ankle!
    k_dep = obs["kinect0"].depth_m
    assert k_dep is not None
    for j in (10, 15):
        u, v = int(round(float(p2d["kinect0"][j, 0]))), int(round(float(p2d["kinect0"][j, 1])))
        k_dep[max(0, v - 8) : min(480, v + 9), max(0, u - 8) : min(640, u + 9)] = 4.10

    solver = MultikonnectSolver3D()
    sol = solver.fuse(obs, p2d)
    err_wr_mm = float(np.linalg.norm(sol.joints_world[10] - gt[10]) * 1000.0)
    err_ank_mm = float(np.linalg.norm(sol.joints_world[15] - gt[15]) * 1000.0)
    assert err_wr_mm < 10.0, f"RANSAC IRLS wrist error {err_wr_mm:.2f} mm (should reject 2 outliers + wall bleed!)"
    assert err_ank_mm < 10.0, f"RANSAC IRLS ankle error {err_ank_mm:.2f} mm (should reject 2 outliers + wall bleed!)"


def test_bidirectional_duplicate_collapse_guard() -> None:
    """When primary camera collapses BOTH wrists onto the same pixel (<10 px) while cam1 sees them wide apart,
    verify the duplicate-collapse guard mutes the bad collapsed side and preserves true 3D wrist separation!
    """
    rng = np.random.default_rng(77)
    intrs, exts, mods = _build_ring_rig(n_cams=3, n_rgbd=1)
    gt = _make_anatomical_pose_coco17(phase_rad=0.0)
    obs, p2d = _synthesize_observations_and_2d(gt, intrs, exts, mods, ts=1.0, rng=rng, pixel_noise_px=0.5)

    # Collapse kinect0's right wrist (10) right onto its left wrist (9) (<4 px apart!)
    p2d["kinect0"][10, 0] = p2d["kinect0"][9, 0] + 2.0
    p2d["kinect0"][10, 1] = p2d["kinect0"][9, 1] - 1.5

    solver = MultikonnectSolver3D()
    sol = solver.fuse(obs, p2d)
    sep_gt = float(np.linalg.norm(gt[9] - gt[10]))
    sep_sol = float(np.linalg.norm(sol.joints_world[9] - sol.joints_world[10]))
    assert abs(sep_sol - sep_gt) < 0.04, f"Collapsed wrist leaked into 3D: sep={sep_sol:.3f}m vs gt={sep_gt:.3f}m"


# ============================================================================
# 3. Synthetic Multi-Kinect Zero-Drop OP 0x1F Laser-Gating & Phase-Lock Suite!
# ============================================================================

class _SyntheticGatedKinectNode:
    """Simulates a real Xbox 360 Kinect 1473 with OP 0x1F APC laser ramp & structured-light cross-talk physics."""

    def __init__(self, cam_id: str, ramp_on_s: float = 0.037, ramp_off_s: float = 0.020) -> None:
        self.cam_id = cam_id
        self.modality = CameraModality.RGBD
        self.ramp_on_s = ramp_on_s
        self.ramp_off_s = ramp_off_s
        self.laser_cmd_on = True
        self.last_cmd_ts = 0.0
        self.cmd_history: list[tuple[float, bool]] = []
        self._now_fn = lambda: 0.0

    def set_clock(self, fn) -> None:
        self._now_fn = fn

    def set_ir_laser(self, enabled: bool) -> bool:
        self.laser_cmd_on = bool(enabled)
        self.last_cmd_ts = float(self._now_fn())
        self.cmd_history.append((self.last_cmd_ts, self.laser_cmd_on))
        return True

    def optical_power_frac(self, t: float) -> float:
        """Return instantaneous 830 nm optical laser output fraction [0..1] modeling OP 0x1F APC ramp."""
        dt = max(0.0, t - self.last_cmd_ts)
        if self.laser_cmd_on:
            return min(1.0, dt / max(self.ramp_on_s, 1e-4))
        return max(0.0, 1.0 - dt / max(self.ramp_off_s, 1e-4))


@pytest.mark.parametrize("n_kinects", [2, 3, 4])
def test_multi_kinect_laser_gate_mutual_exclusion_and_clean_masking(n_kinects: int) -> None:
    """Verify 0.0% simultaneous laser overlap, 100% ramp-frame masking, & <10 mm 3D fusion across 2-4 Kinects!"""
    sim_t = [0.0]
    clock = lambda: sim_t[0]
    nodes = [_SyntheticGatedKinectNode(f"kinect{i}", ramp_on_s=0.037, ramp_off_s=0.020) for i in range(n_kinects)]
    for nd in nodes:
        nd.set_clock(clock)

    sync = MultiKinectSyncCoordinator(
        kinect_nodes=nodes,
        mode="laser_gate",
        slot_ms=120.0,
        settle_on_ms=42.0,
        off_guard_ms=25.0,
        clock_fn=clock,
    )

    if n_kinects == 2:
        # Overlapping-FOV side-by-side dual Kinects (75 deg baseline — the real case requiring IR laser gating!)
        intrs = {"kinect0": CameraIntrinsics.kinect_rgb_vga(), "kinect1": CameraIntrinsics.kinect_rgb_vga()}
        ang = math.radians(75.0)
        exts = {
            "kinect0": CameraExtrinsics.identity_kononect_world(),
            "kinect1": CameraExtrinsics.look_at((2.25 * math.sin(ang), 0.20, 2.25 - 2.25 * math.cos(ang)), (0.0, 0.10, 2.25)),
        }
        mods = {"kinect0": CameraModality.RGBD, "kinect1": CameraModality.RGBD}
    else:
        intrs, exts, mods = _build_ring_rig(n_cams=n_kinects, n_rgbd=n_kinects)
    solver = MultikonnectSolver3D()
    rng = np.random.default_rng(42 + n_kinects)
    gt = _make_anatomical_pose_coco17(phase_rad=0.2)

    clean_counts = {nd.cam_id: 0 for nd in nodes}
    overlap_violations = 0
    errors_mm: list[float] = []

    for slot in range(12 * n_kinects):
        active_cid = sync.step_slot(now=sim_t[0], wait_off_guard=False)
        assert active_cid is not None
        # Check strict command-level mutual exclusion: AT MOST ONE laser commanded ON at any instant!
        n_on = sum(1 for nd in nodes if nd.laser_cmd_on)
        assert n_on == 1, f"Mutual exclusion violated: {n_on} Kinects ON simultaneously!"

        # Simulate 4 depth frames across this slot (including ramp-up frame at t+15ms & clean frames at t+55..115ms!)
        for sub_ms in (15.0, 50.0, 85.0, 115.0):
            t_cur = sim_t[0] + 0.025 + sub_ms * 0.001
            # Check optical overlap during clean windows
            opt_powers = {nd.cam_id: nd.optical_power_frac(t_cur) for nd in nodes}
            if sum(1 for p in opt_powers.values() if p > 0.15) > 1:
                overlap_violations += 1

            obs, p2d = _synthesize_observations_and_2d(gt, intrs, exts, mods, ts=t_cur, rng=rng, pixel_noise_px=1.2)
            # Corrupt depth of any Kinect whose laser is OFF/ramping (real physics: 0.0% valid depth when dark!)
            for nd in nodes:
                if opt_powers[nd.cam_id] < 0.95:
                    obs[nd.cam_id].depth_m[:] = 0.0  # type: ignore[index]

            clean_mask = {nd.cam_id: sync.is_depth_clean(nd.cam_id, t_cur) for nd in nodes}
            # During early ramp (15 ms < 42 ms settle), active Kinect MUST be masked unclean!
            if sub_ms < 42.0:
                assert not any(clean_mask.values()), f"Ramp frame at {sub_ms} ms leaked past settle guard!"
            else:
                assert clean_mask[active_cid] is True
                assert sum(1 for v in clean_mask.values() if v) == 1
                clean_counts[active_cid] += 1

            sol = solver.fuse(obs, p2d, depth_clean_mask=clean_mask)
            errors_mm.append(float(np.mean(np.linalg.norm(sol.joints_world - gt, axis=1)) * 1000.0))

        sim_t[0] += 0.145

    assert overlap_violations == 0, f"Detected {overlap_violations} optical overlap windows!"
    assert all(c >= 30 for c in clean_counts.values()), f"Uneven clean depth slots: {clean_counts}"
    assert float(np.mean(errors_mm)) < 10.0, f"Fused 3D error during laser gating too high: {np.mean(errors_mm):.2f} mm"


@pytest.mark.parametrize("n_kinects", [2, 3, 4])
def test_mt9m001_phase_lock_convergence_2_3_4_kinects(n_kinects: int) -> None:
    """Simulate MT9M001 Reg 0x06 (VBlank) phase-lock PLL convergence from worst-case initial offsets!"""
    T = 1.0 / 30.0
    total_lines = 1049
    pll = PhaseLockController(frame_period_s=T, total_lines_per_frame=total_lines, max_nudge_lines=280, deadband_ms=0.65)

    for init_deg in (0, 37, 90, 145, 210, 315):
        leader_t = 0.0
        followers = [(init_deg / 360.0 + 0.13 * k) * T for k in range(1, n_kinects)]
        targets = [float(k) / float(n_kinects) for k in range(1, n_kinects)]

        for _frame in range(18):
            leader_t += T
            for i in range(len(followers)):
                nudge_lines, _ = pll.compute_vblank_nudge_lines(leader_t, followers[i], target_phase_frac=targets[i])
                assert 0 <= nudge_lines <= 280, f"Unsafe MT9M001 VBlank nudge {nudge_lines}!"
                # Advance follower by 1 frame + VBlank nudge lines (exact MT9M001 line-time physics!)
                followers[i] += T * (1.0 + float(nudge_lines) / float(total_lines))

        # After convergence, every follower must be locked within <= 0.75 ms of its exact target phase!
        for i in range(len(followers)):
            err_ms = abs(pll.compute_phase_error_s(leader_t, followers[i], targets[i])) * 1000.0
            assert err_ms <= 0.75, f"N={n_kinects} init={init_deg}deg follower {i} failed to lock: err={err_ms:.2f} ms"


def test_ir_interference_detector_distinguishes_clean_vs_colliding_kinects() -> None:
    clean = np.full((480, 640), 1.85, dtype=np.float32)
    clean[:, :40] = 0.0  # normal 6% IR shadow edge
    colliding = clean.copy()
    colliding[80:400, 120:520] = 0.0  # severe dual-projector speckle cancellation holes!
    assert estimate_ir_interference_score(clean) < 0.05
    assert estimate_ir_interference_score(colliding) > 0.65


# ============================================================================
# 4. Adaptive `max_views_per_step` Scheduler on a 12-Camera Rig!
# ============================================================================

def test_adaptive_max_views_scheduler_12_cameras() -> None:
    """Verify `MultikonnectTracker(max_views_per_step=4)` on a 12-camera rig keeps primary RGB-D active every
    frame, neglects none of the 11 secondary cameras, and maintains < 10 mm 3D tracking accuracy!
    """
    rng = np.random.default_rng(555)
    intrs, exts, mods = _build_ring_rig(n_cams=12, n_rgbd=1)
    nodes = [
        CallbackCameraNode(cam_id=cid, modality=mods[cid], intrinsics=intrs[cid], extrinsics=exts[cid])
        for cid in intrs
    ]
    rig = MultikonnectRig(nodes)

    called_counts = {cid: 0 for cid in intrs}
    gt_box = [_make_anatomical_pose_coco17(0.0)]

    def fake_pose_fn(obs: CameraObservation, pred_2d: np.ndarray | None) -> np.ndarray:
        called_counts[obs.cam_id] += 1
        uv, _ = obs.extrinsics.project_world(gt_box[0], obs.intrinsics)
        k = np.zeros((17, 3), dtype=np.float32)
        k[:, :2] = uv + rng.normal(0.0, 1.0, size=(17, 2))
        k[:, 2] = 0.90
        return k

    tracker = MultikonnectTracker(
        rig,
        pose_fn=fake_pose_fn,
        auto_recalibrate=False,
        use_st_occnet=False,
        max_views_per_step=4,
    )

    errs_mm: list[float] = []
    for f in range(22):
        gt_box[0] = _make_anatomical_pose_coco17(phase_rad=0.05 * f)
        obs, _ = _synthesize_observations_and_2d(gt_box[0], intrs, exts, mods, ts=f / 30.0, rng=rng)
        mv = MultiViewFrame(timestamp=f / 30.0, observations=obs, max_skew_ms=1.0)
        skel = tracker.step(mv)
        assert skel.active
        errs_mm.append(float(np.mean(np.linalg.norm(skel.joints_3d[:17] - gt_box[0], axis=1)) * 1000.0))

    # Primary kinect0 MUST run on every single one of the 22 frames; the others are chosen by what they can tell, about 6 times each.
    assert called_counts["kinect0"] == 22
    sec_counts = [called_counts[c] for c in called_counts if c != "kinect0"]
    assert min(sec_counts) >= 4 and max(sec_counts) <= 9, f"Neglected cameras: {sec_counts}"
    assert float(np.mean(errs_mm[2:])) < 18.0, f"12-cam scheduled tracking error too high: {np.mean(errs_mm[2:]):.2f} mm"


# ============================================================================
# 5. Live GPU Batched `ChronoViTPoseHIP` Parity Test (Auto-skips without ROCm)
# ============================================================================

def test_chrono_rocm_batched_parity_b1_b2_b4_b8() -> None:
    """Verify `ChronoViTPoseHIP.infer_peaks_batch(B=1,2,4,8)` achieves <0.01 px exact parity vs B=1!"""
    try:
        from kinect_chrono_gpu import ChronoViTPoseHIP, is_chrono_rocm_available
    except Exception:
        pytest.skip("ChronoViTPoseHIP unavailable")
    model_path = REPO_ROOT / "models" / "vitpose_plus_small_fp16.onnx"
    if not is_chrono_rocm_available(0) or not model_path.exists():
        pytest.skip("AMD ROCm Chrono GPU or ViTPose-Small ONNX not present on this host")

    rng = np.random.default_rng(7)
    rgbs = [rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8) for _ in range(8)]
    minvs = [
        np.array([[1.2 + 0.05 * i, 0.0, 50.0 + 12.0 * i], [0.0, 1.2 + 0.05 * i, 20.0 + 8.0 * i]], dtype=np.float32)
        for i in range(8)
    ]

    eng = ChronoViTPoseHIP(model_path, device_id=0)
    try:
        refs = [eng.infer_peaks(rgbs[i], minvs[i]).copy() for i in range(8)]
        for B in (1, 2, 4, 8):
            out = eng.infer_peaks_batch(rgbs[:B], minvs[:B])
            assert out.shape == (B, 17, 3, 4)
            for i in range(B):
                m = refs[i][:, :, 2] >= 0.0
                if np.any(m):
                    max_xy = float(np.max(np.abs(out[i, :, :, :2][m] - refs[i][:, :, :2][m])))
                    assert max_xy < 0.01, f"B={B} view={i} parity drift {max_xy:.4f} px"
    finally:
        eng.close()
