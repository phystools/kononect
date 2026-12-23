"""Offline CPU unit tests & parity verification for `kononect.multikonnect.rig` 32-ch v11 ST-OccNet ring & 5-output contact_out."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kononect.multikonnect import rig as mk_rig
from kononect.multikonnect.rig import (
    MultikonnectRig,
    MultikonnectTracker,
    _BODY_ST_ARR,
    _BONE_IDX_BY_JOINT,
    _BONE_NORM_MAX,
    _BONE_NORM_MIN,
    _HAS_REST_ARR,
    _PARENT_ARR,
    _REST_OFF_ARR,
    _V11_INV_U_FOV,
    _V11_INV_V_FOV,
    _V11_U_FOV,
    _V11_V_FOV,
    _mk_sample_v11_depth_cues_njit,
    _mk_sample_v11_depth_cues_numpy,
    _mk_st_ring_push_and_pack_njit,
    _mk_st_ring_push_and_pack_numpy,
)
from kononect.multikonnect.types import (
    CameraExtrinsics,
    CameraIntrinsics,
    CameraModality,
    CameraObservation,
)
from occlusion_tracker_3d import BONES, NUM_JOINTS


class _DummyV11Session:
    def __init__(self, n_outs: int = 5, contact_vals: tuple[float, float, float] = (0.91, 0.12, 0.04)) -> None:
        self.n_outs = n_outs
        self.contact_vals = contact_vals
        self.calls = 0
        self.last_feat: np.ndarray | None = None

    def infer(self, feat: np.ndarray) -> tuple[np.ndarray, ...]:
        self.calls += 1
        self.last_feat = feat.copy()
        p = np.zeros((1, NUM_JOINTS, 3), dtype=np.float32)
        v = np.zeros((1, NUM_JOINTS, 3), dtype=np.float32)
        s = np.full((1, NUM_JOINTS, 3), 0.02, dtype=np.float32)
        c = np.full((1, NUM_JOINTS, 1), 0.85, dtype=np.float32)
        if self.n_outs >= 5:
            ct = np.array([list(self.contact_vals)], dtype=np.float32)
            return p, v, s, c, ct
        if self.n_outs == 4:
            return p, v, s, c
        return p, v, c


def _make_pose_seq(n_frames: int = 64, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    seq = []
    for t in range(n_frames):
        j20 = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        # Base standing human at Z ~ 1.7m, moving smoothly with deliberate OOF/near edges!
        cx = 0.25 * math.sin(0.15 * t)
        cz = 1.65 + 0.15 * math.cos(0.11 * t)
        j20[18] = [cx, 0.0, cz]           # pelvis
        j20[19] = [cx, 0.25, cz]          # spine
        j20[17] = [cx, 0.50, cz]          # neck
        j20[0] = [cx, 0.68, cz]           # nose
        j20[5] = [cx - 0.18, 0.48, cz]
        j20[6] = [cx + 0.18, 0.48, cz]
        j20[7] = [cx - 0.30, 0.25, cz - 0.05]
        j20[8] = [cx + 0.30, 0.25, cz - 0.05]
        # Push wrist 9 past top/left frustum edge & wrist 10 near deadzone < 0.55m on select frames
        j20[9] = [cx - 1.35, 0.95, cz] if (t % 7 == 0) else [cx - 0.36, 0.05, cz - 0.10]
        j20[10] = [cx + 1.25, -0.10, 0.40] if (t % 9 == 0) else [cx + 0.36, 0.05, cz - 0.10]
        j20[11] = [cx - 0.10, -0.02, cz]
        j20[12] = [cx + 0.10, -0.02, cz]
        j20[13] = [cx - 0.11, -0.45, cz]
        j20[14] = [cx + 0.11, -0.45, cz]
        # Bottom-edge OOF ankle (rv < -V_FOV => sign_v == +1)
        j20[15] = [cx - 0.11, -0.95, cz]
        j20[16] = [cx + 0.11, -0.88, cz]
        for j in (1, 2, 3, 4):
            j20[j] = j20[0] + np.array([(j - 2.5) * 0.03, 0.04, -0.02], dtype=np.float32)

        c20 = rng.uniform(0.65, 0.96, size=NUM_JOINTS).astype(np.float32)
        v20 = np.ones(NUM_JOINTS, dtype=np.bool_)
        sbad = np.zeros(NUM_JOINTS, dtype=np.bool_)
        vis_st = np.ones(NUM_JOINTS, dtype=np.bool_)
        if 12 <= t <= 34:
            v20[15] = False
            v20[9] = False
            c20[15] = 0.0
            c20[9] = 0.0
            vis_st[15] = False
            vis_st[9] = False
        if t % 11 == 0:
            sbad[10] = True
        seq.append((j20, c20, v20, sbad, vis_st))
    return seq


def test_ring_njit_vs_numpy_parity_all_in_dims_12_16_22_25_32() -> None:
    """Verify 0.000e+00 / <1e-6 parity between @njit and pure-NumPy packers across 12, 16, 22, 25, and 32 channels (64f wraparound)."""
    seq_len = 48
    bone_lengths = np.array([b[2] for b in BONES], dtype=np.float32)
    frames = _make_pose_seq(64, seed=7)
    rng = np.random.default_rng(123)

    for in_dim in (12, 16, 22, 25, 32):
        # State A: compiled njit path
        bp_a = np.zeros((seq_len, NUM_JOINTS, 3), dtype=np.float32)
        bv_a = np.zeros((seq_len, NUM_JOINTS), dtype=np.float32)
        bc_a = np.zeros((seq_len, NUM_JOINTS), dtype=np.float32)
        bd_a = np.full(seq_len, 0.033, dtype=np.float32)
        bo_a = np.zeros((seq_len, NUM_JOINTS), dtype=np.float32)
        bve_a = np.zeros((seq_len, NUM_JOINTS, 3), dtype=np.float32)
        vel_a = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        bv11_a = np.zeros((seq_len, NUM_JOINTS, 7), dtype=np.float32)
        cp_a = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        cv_a = np.zeros(NUM_JOINTS, dtype=np.float32)
        sf_a = np.zeros((1, seq_len, NUM_JOINTS, in_dim), dtype=np.float32)
        hd_a, ln_a, cd_a = seq_len - 1, 0, 0

        # State B: pure-NumPy path
        bp_b = bp_a.copy(); bv_b = bv_a.copy(); bc_b = bc_a.copy(); bd_b = bd_a.copy()
        bo_b = bo_a.copy(); bve_b = bve_a.copy(); vel_b = vel_a.copy(); bv11_b = bv11_a.copy()
        cp_b = cp_a.copy(); cv_b = cv_a.copy(); sf_b = sf_a.copy()
        hd_b, ln_b, cd_b = seq_len - 1, 0, 0

        prev_pos = frames[0][0].copy()
        max_diff = 0.0
        n_ran = 0

        for t_i, (j20, c20, v20, sbad, vis_st) in enumerate(frames):
            dt_c = 0.033 if (t_i % 3 != 0) else 0.025
            ddz = rng.uniform(-1.5, 1.5, size=NUM_JOINTS).astype(np.float32)
            dbm = rng.uniform(0.0, 1.8, size=NUM_JOINTS).astype(np.float32)

            ra = _mk_st_ring_push_and_pack_njit(
                j20, c20, v20, sbad, vis_st, prev_pos, dt_c, bone_lengths, True, -0.92,
                _PARENT_ARR, _REST_OFF_ARR, _HAS_REST_ARR, _BODY_ST_ARR,
                _BONE_IDX_BY_JOINT, _BONE_NORM_MIN, _BONE_NORM_MAX,
                bp_a, bv_a, bc_a, bd_a, bo_a, bve_a, vel_a, ddz, dbm, bv11_a,
                cp_a, cv_a, sf_a, hd_a, ln_a, seq_len, in_dim, cd_a,
            )
            rb = _mk_st_ring_push_and_pack_numpy(
                j20, c20, v20, sbad, vis_st, prev_pos, dt_c, bone_lengths, True, -0.92,
                bp_b, bv_b, bc_b, bd_b, bo_b, bve_b, vel_b,
                cp_b, cv_b, sf_b, hd_b, ln_b, seq_len, in_dim, cd_b,
                cur_depth_dz=ddz, cur_depth_bimod=dbm, buf_v11=bv11_b,
            )
            run_a, hd_a, ln_a, cd_a = ra[0], ra[1], ra[2], ra[3]
            run_b, hd_b, ln_b, cd_b = rb[0], rb[1], rb[2], rb[3]
            assert (run_a, hd_a, ln_a, cd_a) == (run_b, hd_b, ln_b, cd_b)
            if run_a:
                n_ran += 1
                diff = float(np.max(np.abs(sf_a - sf_b)))
                if diff > max_diff:
                    max_diff = diff
            prev_pos = j20.copy()

        assert n_ran > 20, f"Expected ST-OccNet to fire for in_dim={in_dim}"
        tol = 1e-6 if in_dim <= 25 else 1e-6
        assert max_diff <= tol, f"in_dim={in_dim} parity diff {max_diff:.3e} > {tol}"


def test_v11_32ch_exact_formulas_and_bit_exact_prefix_vs_25ch() -> None:
    """Verify Ch 0..24 of 32-ch are 0.000e+00 bit-exact vs 25-ch, and Ch 25..31 match locked bio_v11_oof.py formulas."""
    seq_len = 48
    bone_lengths = np.array([b[2] for b in BONES], dtype=np.float32)
    frames = _make_pose_seq(20, seed=99)

    def _run(in_dim: int, ddz_seq: list[np.ndarray], dbm_seq: list[np.ndarray]) -> np.ndarray:
        bp = np.zeros((seq_len, NUM_JOINTS, 3), dtype=np.float32)
        bv = np.zeros((seq_len, NUM_JOINTS), dtype=np.float32)
        bc = np.zeros((seq_len, NUM_JOINTS), dtype=np.float32)
        bd = np.full(seq_len, 0.033, dtype=np.float32)
        bo = np.zeros((seq_len, NUM_JOINTS), dtype=np.float32)
        bve = np.zeros((seq_len, NUM_JOINTS, 3), dtype=np.float32)
        vel = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        bv11 = np.zeros((seq_len, NUM_JOINTS, 7), dtype=np.float32)
        cp = np.zeros((NUM_JOINTS, 3), dtype=np.float32)
        cv = np.zeros(NUM_JOINTS, dtype=np.float32)
        sf = np.zeros((1, seq_len, NUM_JOINTS, in_dim), dtype=np.float32)
        hd, ln, cd = seq_len - 1, 0, 0
        prev_pos = frames[0][0].copy()
        for t_i, (j20, c20, v20, sbad, vis_st) in enumerate(frames):
            _, hd, ln, cd, *_ = _mk_st_ring_push_and_pack_njit(
                j20, c20, v20, sbad, vis_st, prev_pos, 0.033, bone_lengths, True, -0.90,
                _PARENT_ARR, _REST_OFF_ARR, _HAS_REST_ARR, _BODY_ST_ARR,
                _BONE_IDX_BY_JOINT, _BONE_NORM_MIN, _BONE_NORM_MAX,
                bp, bv, bc, bd, bo, bve, vel, ddz_seq[t_i], dbm_seq[t_i], bv11,
                cp, cv, sf, hd, ln, seq_len, in_dim, cd,
            )
            prev_pos = j20.copy()
        return sf

    ddz_seq = [np.full(NUM_JOINTS, 0.35, dtype=np.float32) for _ in frames]
    dbm_seq = [np.full(NUM_JOINTS, 0.62, dtype=np.float32) for _ in frames]
    sf25 = _run(25, ddz_seq, dbm_seq)
    sf32 = _run(32, ddz_seq, dbm_seq)

    # Bit-exact 0.000e+00 parity on Ch 0..24!
    assert float(np.max(np.abs(sf32[:, :, :, :25] - sf25))) == 0.0

    # Verify locked Ch 25..31 formulas on last frame (t = -1)
    j20_last, _, v20_last, sbad_last, _ = frames[-1]
    prev_last = frames[-2][0]
    for j in range(NUM_JOINTS):
        vis = bool(v20_last[j]) and (not bool(sbad_last[j]))
        p = j20_last[j] if vis else prev_last[j]
        z_cl = max(float(p[2]), 0.45)
        ru = float(p[0]) / z_cl
        rv = float(p[1]) / z_cl
        want_um = float(np.clip((abs(ru) - _V11_U_FOV) * _V11_INV_U_FOV, -1.0, 2.0))
        want_vm = float(np.clip((abs(rv) - _V11_V_FOV) * _V11_INV_V_FOV, -1.0, 2.0))
        want_su = 1.0 if ru > _V11_U_FOV else (-1.0 if ru < -_V11_U_FOV else 0.0)
        want_sv = 1.0 if rv < -_V11_V_FOV else (-1.0 if rv > _V11_V_FOV else 0.0)
        want_nm = float(np.clip((0.55 - float(p[2])) / 0.30, 0.0, 1.0))

        assert abs(float(sf32[0, -1, j, 25]) - want_um) < 1e-6
        assert abs(float(sf32[0, -1, j, 26]) - want_vm) < 1e-6
        assert float(sf32[0, -1, j, 27]) == want_su
        assert float(sf32[0, -1, j, 28]) == want_sv
        assert abs(float(sf32[0, -1, j, 29]) - want_nm) < 1e-6
        if vis:
            assert abs(float(sf32[0, -1, j, 30]) - 0.35) < 1e-6
            assert abs(float(sf32[0, -1, j, 31]) - 0.62) < 1e-6
        else:
            assert float(sf32[0, -1, j, 30]) == 0.0
            assert float(sf32[0, -1, j, 31]) == 0.0

    # Check bottom-edge ankle (j=15, y=-0.95 at z~1.65 => rv < -V_FOV => sign_v == +1.0)
    assert float(sf32[0, -1, 15, 28]) == 1.0


def test_v11_depth_cues_sampler_njit_vs_numpy_and_bimodality() -> None:
    """Verify Ch 30 (depth_obs_vs_torso_dz) & Ch 31 (depth_patch_bimodality) match <1e-6 between @njit and pure-NumPy."""
    h, w = 480, 640
    depth_m = np.full((h, w), 1.80, dtype=np.float32)
    # Create a bimodal foreground crossed-limb step at right wrist (u~240, v~230)
    depth_m[225:236, 235:241] = 1.30
    depth_m[225:236, 241:246] = 2.15
    # Create a near-range left wrist patch at (u~420, v~230)
    depth_m[225:236, 415:426] = 1.45

    j20, _, v20, sbad, _ = _make_pose_seq(1, seed=5)[0]
    sbad[:] = False
    v20[15] = False  # occluded joint must output 0.0!
    sbad[14] = True  # sanity-bad joint must also output 0.0!
    kpts_2d = np.zeros((17, 3), dtype=np.float32)
    kpts_2d[:, 0] = 320.0
    kpts_2d[:, 1] = 240.0
    kpts_2d[:, 2] = 0.90
    kpts_2d[9, :2] = [420.0, 230.0]
    kpts_2d[10, :2] = [240.0, 230.0]

    intr = CameraIntrinsics.kinect_rgb_vga()
    ext = CameraExtrinsics.identity_kononect_world()
    dz_a, bm_a = np.zeros(NUM_JOINTS, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float32)
    dz_b, bm_b = np.zeros(NUM_JOINTS, dtype=np.float32), np.zeros(NUM_JOINTS, dtype=np.float32)

    for is_ir in (False, True):
        _mk_sample_v11_depth_cues_njit(
            depth_m, j20, v20, sbad, kpts_2d, True,
            ext.R_world_to_cam, ext.t_world_to_cam,
            intr.fx, intr.fy, intr.cx, intr.cy,
            0, True, is_ir, dz_a, bm_a,
        )
        _mk_sample_v11_depth_cues_numpy(
            depth_m, j20, v20, sbad, kpts_2d,
            ext.R_world_to_cam, ext.t_world_to_cam,
            intr.fx, intr.fy, intr.cx, intr.cy,
            0, True, is_ir, dz_b, bm_b,
        )
        assert float(np.max(np.abs(dz_a - dz_b))) < 1e-6
        assert float(np.max(np.abs(bm_a - bm_b))) < 1e-6
        assert float(dz_a[15]) == 0.0 and float(bm_a[15]) == 0.0
        assert float(dz_a[14]) == 0.0 and float(bm_a[14]) == 0.0
        if not is_ir:
            # Crossed-limb patch at j=10 has 0.85m step => bimodality = 0.85 / 0.50 = 1.70
            assert float(bm_a[10]) > 1.50
            # Left wrist at 1.45m vs torso 1.80m => negative dz ~ -0.35 / 0.50 = -0.70
            assert float(dz_a[9]) < -0.55


def test_multikonnect_tracker_v11_32ch_and_5th_contact_out() -> None:
    """End-to-end MultikonnectTracker._run_st_occnet with 32-ch v11 mock session + 5th output contact_out & 4-out fallback."""
    rig = MultikonnectRig([])
    trk = MultikonnectTracker(rig, pose_fn=lambda o, p: None, use_st_occnet=False)

    # 1) Wire 32-ch 5-output v11 mock session
    sess5 = _DummyV11Session(n_outs=5, contact_vals=(0.93, 0.14, 0.05))
    trk._st_sess_info = (sess5, "__chrono_hip__", 48, 5, 32)
    trk._st_seq_len = 48
    trk._st_in_dim = 32

    intr = CameraIntrinsics.kinect_rgb_vga()
    ext = CameraExtrinsics.identity_kononect_world()
    depth_m = np.full((480, 640), 1.65, dtype=np.float32)
    depth_m[200:260, 220:260] = 1.25
    obs = CameraObservation(
        cam_id="kinect0",
        modality=CameraModality.RGBD,
        timestamp=1.0,
        rgb_bgr=None,
        depth_m=depth_m,
        intrinsics=intr,
        extrinsics=ext,
        depth_is_kinect_ir=True,
        flip_depth_x=True,
    )
    kpts_2d = np.full((17, 3), 0.9, dtype=np.float32)
    kpts_2d[:, 0] = 320.0
    kpts_2d[:, 1] = 240.0

    frames = _make_pose_seq(18, seed=11)
    for t_i, (j20, c20, v20, sbad, vis_st) in enumerate(frames):
        trk._states = ["VISIBLE" if bool(vis_st[j]) else "OCCLUDED" for j in range(NUM_JOINTS)]
        trk._pos[:] = j20
        trk._run_st_occnet(j20, c20, v20, 0.033, sbad, observations={"kinect0": obs}, poses_2d={"kinect0": kpts_2d})

    assert sess5.calls > 0
    assert sess5.last_feat is not None and sess5.last_feat.shape == (1, 48, 20, 32)
    assert trk._st_valid is True
    assert trk._st_contact_valid is True
    assert np.allclose(trk.last_contact_probs, [0.93, 0.14, 0.05], atol=1e-6)

    # 2) Verify 4-output v8/v10 session clears contact_out cleanly without error
    sess4 = _DummyV11Session(n_outs=4)
    trk._st_sess_info = (sess4, "__chrono_hip__", 48, 4, 25)
    trk._st_in_dim = 25
    j20, c20, v20, sbad, vis_st = frames[-1]
    trk._run_st_occnet(j20, c20, v20, 0.033, sbad)
    assert trk._st_valid is True
    assert trk._st_contact_valid is False
    assert np.allclose(trk.last_contact_probs, [0.0, 0.0, 0.0])

    # 3) Verify NaN contact_out is safely rejected while keeping _st_valid True
    sess_nan = _DummyV11Session(n_outs=5, contact_vals=(float("nan"), 0.5, 0.2))
    trk._st_sess_info = (sess_nan, "__chrono_hip__", 48, 5, 32)
    trk._st_in_dim = 32
    trk._run_st_occnet(j20, c20, v20, 0.033, sbad)
    assert trk._st_valid is True
    assert trk._st_contact_valid is False
    assert np.allclose(trk.last_contact_probs, [0.0, 0.0, 0.0])
