"""End-to-end pose-driven synthetic Kinect stress-test suite (pytest gatekeeper)."""
from __future__ import annotations

import pytest

from kononect.depth_pose_extractor import DEFAULT_V16_CLIFF144_ONNX, DEFAULT_V20_OMNIBODY_V3_ONNX
from kononect.foot_6dof_engine import DEFAULT_FOOT6DOF_ROI_V3_ONNX
from scripts.bench_synthetic_mocap_e2e import run_synthetic_mocap_suite


def test_synthetic_mocap_e2e_extreme_poses_and_oof() -> None:
    if not DEFAULT_V16_CLIFF144_ONNX.is_file() or not DEFAULT_FOOT6DOF_ROI_V3_ONNX.is_file():
        pytest.skip("Kononect v16 / Foot6DoF ONNX models not present")

    res = run_synthetic_mocap_suite(DEFAULT_V16_CLIFF144_ONNX, DEFAULT_FOOT6DOF_ROI_V3_ONNX, n_frames=12)

    # 1. Impossible airborne freefall MUST be eliminated on OOF high kick (`0` frames!)
    assert res["oof_high_kick_stolen"]["airborne_impossible_f"] == 0, f"Stolen OOF leg flew into mid-air: {res}"
    # 2. Crane kick + trench coat must preserve crisp leg accuracy & separation
    assert res["crane_kick_trench_coat"]["leg_mm"] < 90.0, f"Crane kick leg accuracy regressed: {res}"
    assert res["crane_kick_trench_coat"]["dlr_err_mm"] < 120.0, f"Crane kick L/R separation collapsed: {res}"
    # 3. OOF deep bend must preserve grounded OOF legs (not folded up!)
    assert res["oof_deep_bend"]["leg_mm"] < 210.0, f"OOF deep bend legs folded up: {res}"
    # 4. Biomechanical orientation validity >= 80% across extreme scenarios
    for sc, r in res.items():
        assert r["bio_valid_pct"] >= 80.0, f"Biomechanical validity failed on {sc}: {r}"


def test_synthetic_mocap_e2e_v20_omnibody_v3() -> None:
    """Gatekeeper regression test for production Kononect-v20 OmniBody-V3 across sprawl, crane kick, and height-floor OOF."""
    if not DEFAULT_V20_OMNIBODY_V3_ONNX.is_file() or not DEFAULT_FOOT6DOF_ROI_V3_ONNX.is_file():
        pytest.skip("Kononect v20 / Foot6DoF ONNX models not present")

    res = run_synthetic_mocap_suite(DEFAULT_V20_OMNIBODY_V3_ONNX, DEFAULT_FOOT6DOF_ROI_V3_ONNX, n_frames=12)
    assert res["floor_sprawl_endon_0lux"]["mpjpe_mm"] < 85.0
    assert res["floor_sprawl_prone_arms_up_0lux"]["mpjpe_mm"] < 95.0
    assert res["floor_sprawl_side_0lux"]["mpjpe_mm"] < 110.0
    assert res["crane_kick_tucked_side90_oof"]["leg_mm"] < 45.0
    assert res["crane_kick_prompt_attack"]["mpjpe_mm"] < 45.0
    assert res["oof_high_kick_stolen"]["airborne_impossible_f"] == 0
    assert res["oof_deep_bend_90deg"]["leg_mm"] < 55.0
    assert res["oof_height_floor_closeup"]["mpjpe_mm"] < 50.0
    assert res["crouch_side90_trench"]["mpjpe_mm"] < 75.0
    assert res["crouch_side90_trench"]["leg_acc_p50"] < 12.0
    assert res["crouch_side90_trench"]["airborne_impossible_f"] == 0
    for sc, r in res.items():
        assert r["bio_valid_pct"] == 100.0, f"v20 Bio validity failed on {sc}: {r}"
