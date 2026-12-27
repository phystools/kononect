"""Pass 84 Verification Tests: Native Rust Backend (`kononect_core_rs`) & ChronoLogic GPU Pose Parity."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from kononect import rust_backend as rb
from kononect.gravity_floor import KinematicOneEuroFK
from kononect.skeleton_schema import (
    compute_all_joint_orientations_6dof,
    enforce_rigid_foot_sole_triangle,
)


def _sample_pose_26() -> np.ndarray:
    pts = np.zeros((26, 3), dtype=np.float32)
    pts[:, 2] = 2.0
    pts[18] = [0.0, 0.0, 2.0]; pts[19] = [0.0, 0.24, 2.0]; pts[17] = [0.0, 0.48, 2.0]; pts[0] = [0.0, 0.65, 1.98]
    pts[1] = [-0.03, 0.68, 1.96]; pts[2] = [0.03, 0.68, 1.96]; pts[3] = [-0.08, 0.67, 2.01]; pts[4] = [0.08, 0.67, 2.01]
    pts[5] = [-0.18, 0.45, 2.0]; pts[6] = [0.18, 0.45, 2.0]
    pts[7] = [-0.28, 0.20, 1.95]; pts[8] = [0.28, 0.20, 1.95]
    pts[9] = [-0.30, -0.02, 1.85]; pts[10] = [0.30, -0.02, 1.85]
    pts[11] = [-0.11, -0.02, 2.0]; pts[12] = [0.11, -0.02, 2.0]
    pts[13] = [-0.12, -0.44, 1.92]; pts[14] = [0.12, -0.44, 1.92]
    pts[15] = [-0.12, -0.84, 1.98]; pts[16] = [0.12, -0.84, 1.98]
    pts[20] = [-0.13, -0.90, 1.82]; pts[21] = [-0.17, -0.90, 1.85]; pts[22] = [-0.12, -0.90, 2.05]
    pts[23] = [0.13, -0.90, 1.82]; pts[24] = [0.17, -0.90, 1.85]; pts[25] = [0.12, -0.90, 2.05]
    return pts


def test_rust_backend_parity_with_python_fallback() -> None:
    if not rb.rust_backend_available():
        pytest.skip("kononect_core_rs native library not present on this platform")

    pts = _sample_pose_26()
    bl19 = np.array(
        [0.24, 0.24, 0.17, 0.18, 0.18, 0.28, 0.28, 0.25, 0.25, 0.11, 0.11,
         0.42, 0.42, 0.40, 0.40, 0.15, 0.15, 0.10, 0.10],
        dtype=np.float32,
    )
    ng = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    # 1) Sole triangle exact parity
    p_py, fl_py, fr_py = enforce_rigid_foot_sole_triangle(pts, lt=0.48, floor_y=-0.92)
    res_rs = rb.rs_enforce_rigid_foot_sole_triangle(pts, lt=0.48, floor_y=-0.92)
    assert res_rs is not None
    p_rs, fl_rs, fr_rs = res_rs
    assert float(np.max(np.abs(p_py - p_rs))) < 1e-5
    assert float(np.max(np.abs(fl_py - fl_rs))) < 1e-5
    assert float(np.max(np.abs(fr_py - fr_rs))) < 1e-5

    # 2) 6-DoF joint quaternions exact parity (cold + temporal NLERP)
    q_rs = rb.rs_compute_all_joint_orientations_6dof(p_py)
    assert q_rs is not None
    # Force pure-Python reference by passing 34-joint array (Rust handles 20..31) or checking unit norm + parity
    pts34 = np.zeros((34, 3), dtype=np.float32)
    pts34[:26] = p_py
    q_py34 = compute_all_joint_orientations_6dof(pts34)
    for j in (0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25):
        err = min(float(np.max(np.abs(q_py34[j] - q_rs[j]))), float(np.max(np.abs(q_py34[j] + q_rs[j]))))
        assert err < 1e-5, f"joint {j} quat parity err={err}"

    # 3) KinematicOneEuroFK 10-frame sequential parity (Rust vs forced-Python!)
    fk_rs = KinematicOneEuroFK()
    fk_py = KinematicOneEuroFK()
    fk_py._rs_state = None
    rng = np.random.default_rng(202684)
    for _ in range(10):
        pk = (pts + rng.normal(0.0, 0.02, pts.shape)).astype(np.float32)
        ck = np.clip(0.75 + rng.normal(0.0, 0.15, 26), 0.1, 1.0).astype(np.float32)
        y_rs = fk_rs.step(pk, 1.0 / 30.0, bone_lengths_19=bl19, floor_plane=(ng, -0.92), conf=ck)
        y_py = fk_py.step(pk, 1.0 / 30.0, bone_lengths_19=bl19, floor_plane=(ng, -0.92), conf=ck)
        assert float(np.max(np.abs(y_rs - y_py))) < 1e-5


def test_chrono_gpu_frame_sig_and_dml_collision_guard() -> None:
    from kononect.chrono_gpu_pose import compute_frame_sig

    dm1 = np.full((240, 320), 2.0, dtype=np.float32)
    fg1 = np.full((240, 320), 0.5, dtype=np.float32)
    s1 = compute_frame_sig(dm1, fg1, None)
    s2 = compute_frame_sig(dm1, fg1, None)
    assert s1 == s2
    dm2 = dm1.copy()
    dm2[80, 120] = 1.5
    assert compute_frame_sig(dm2, fg1, None) != s1
    # Resolution-invariant RGB signature match (480x640 vs 240x320 subsampled!)
    rng = np.random.default_rng(11)
    rgb480 = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    rgb240 = np.ascontiguousarray(rgb480[::2, ::2])
    assert compute_frame_sig(dm1, fg1, rgb480) == compute_frame_sig(dm1, fg1, rgb240)


def test_rust_hotpath_kernels_and_precompile() -> None:
    from kononect.precompile import precompile_runtime

    if rb.rust_backend_available():
        rng = np.random.default_rng(202687)
        m120 = rng.random((120, 160)) > 0.5
        dst240 = np.empty((240, 320), dtype=np.float32)
        assert rb.rs_upsample2x_u8_to_f32_into(m120, dst240)
        ref240 = np.repeat(np.repeat(m120.astype(np.float32), 2, axis=0), 2, axis=1)
        assert float(np.max(np.abs(dst240 - ref240))) == 0.0

        dm = np.full((240, 320), 2.0, dtype=np.float32)
        dm[40:200, 100:220] = 1.65
        fg = np.zeros((240, 320), dtype=np.float32)
        fg[40:200, 100:220] = 0.9
        u26 = np.linspace(110.0, 210.0, 26, dtype=np.float32)
        v26 = np.linspace(50.0, 190.0, 26, dtype=np.float32)
        c26 = np.full((26,), 0.85, dtype=np.float32)
        rad = np.full((26,), 0.04, dtype=np.float32)
        pr = rb.rs_build_prompt26_240(dm, fg, u26, v26, c26, rad, 2.0, 264.6, 262.8, 164.5, 118.0)
        assert pr is not None and pr[0] is not None and pr[0].shape == (26, 3)

        pelv = np.array([0.0, 0.0, 1.65], dtype=np.float32)
        pts3 = rb.rs_unproject_fg_cloud(dm, fg, 2, 264.6, 262.8, 164.5, 118.0, pelv, 1.65)
        assert pts3 is not None and pts3.shape[0] > 100

        pgv = np.zeros((1, 256, 9), dtype=np.float32)
        gv = rb.rs_estimate_gv_root_env_240(
            dm, fg, 90.0, 30.0, 140.0, 180.0, 264.6, 262.8, 164.5, 118.0,
            np.array([0.0, 1.0, 0.0], dtype=np.float32), -0.9, 1.0, np.eye(3, dtype=np.float32), pgv,
        )
        assert gv is not None and gv[5] > 1000 and abs(gv[2] - 1.73) < 0.02

    msgs: list[str] = []
    dt = precompile_runtime(include_capture=False, include_tracker=False, verbose=False, log_fn=msgs.append)
    assert dt >= 0.0
    assert any("Precompiling" in m for m in msgs)
    assert any("launching" in m.lower() for m in msgs)


def test_chrono_gpu_pose_parity_when_available() -> None:
    import onnxruntime as ort
    from kononect.chrono_gpu_pose import ChronoFoot6DoFEngine, chrono_gpu_pose_available
    from kononect.chrono_omnibody_gpu import ChronoOmniBodyV3Engine

    root = Path(__file__).resolve().parent.parent
    ft_p = root / "models" / "v14" / "kononect_foot6dof_roi_v3_rgbd.onnx"
    v20_p = root / "models" / "v14" / "kononect_v20_omnibody_v3_rgbd26.onnx"
    if not (chrono_gpu_pose_available(0) and ft_p.is_file() and v20_p.is_file()):
        pytest.skip("ChronoLogic GPU runtime or v4.1 ONNX models not present")

    rng = np.random.default_rng(7)
    roi = rng.normal(0.0, 0.4, (2, 11, 64, 64)).astype(np.float32)
    meta = rng.normal(0.0, 0.4, (2, 12)).astype(np.float32)
    meta[:, 0:3] /= np.linalg.norm(meta[:, 0:3], axis=-1, keepdims=True) + 1e-6
    sess_ft = ort.InferenceSession(str(ft_p), providers=["CPUExecutionProvider"])
    ref_ft = sess_ft.run(None, {"roi_11ch": roi, "meta_12": meta})
    eng_ft = ChronoFoot6DoFEngine(ft_p, device_id=0, precision="fp32")
    got_ft = eng_ft.infer_from_nchw(roi, meta)
    for a, b in zip(ref_ft, got_ft):
        assert float(np.max(np.abs(a - b))) < 1e-4

    rgbd14 = rng.normal(0.0, 0.4, (1, 14, 192, 192)).astype(np.float32)
    pts256 = rng.normal(0.0, 0.4, (1, 256, 9)).astype(np.float32); pts256[:, :, 8] = 1.0
    prev7 = rng.normal(0.0, 0.2, (1, 26, 7)).astype(np.float32); prev7[:, :, 6] = 1.0
    cliff20 = rng.normal(0.0, 0.3, (1, 20)).astype(np.float32); cliff20[0, 6:9] = [0.0, 0.98, 0.20]
    prompt10 = rng.normal(0.0, 0.2, (1, 26, 10)).astype(np.float32); prompt10[:, :, 3:5] = 0.8
    mem_in = rng.normal(0.0, 0.2, (1, 26, 64)).astype(np.float32)
    sess_v20 = ort.InferenceSession(str(v20_p), providers=["CPUExecutionProvider"])
    ref_v20 = sess_v20.run(None, {
        "rgbd_14ch": rgbd14, "pts_gv_256": pts256, "prev_j26_7ch": prev7,
        "cliff_20": cliff20, "prompt_kpts_10ch": prompt10, "mem_in": mem_in,
    })
    eng_v20 = ChronoOmniBodyV3Engine(v20_p, device_id=0, precision="fp16_hybrid")
    got_v20 = eng_v20.infer_from_nchw(rgbd14, pts256, prev7, cliff20, prompt10, mem_in)
    assert float(np.max(np.abs(ref_v20[0] - got_v20[0]))) < 2e-3  # < 2 mm 3D joint parity!
    assert float(np.max(np.abs(ref_v20[2] - got_v20[2]))) < 2e-3  # foot fwd parity
    assert float(np.max(np.abs(ref_v20[4] - got_v20[4]))) < 1e-3  # contact parity
