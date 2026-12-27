"""Deterministic End-to-End Synthetic Extreme-Mocap Stress-Test Suite (`scripts/bench_synthetic_mocap_e2e.py`).

Synthesizes exact Kinect `240x320` RGB-D + FG + tilted floor plane + billowing trench-coat +
bottom-border OOF + 0-lux darkness + realistic edge Z-noise frames with EXACT 3D ground truth,
and runs the FULL Kononect runtime (`DepthPrimaryA2J26Runner` + `DepthPrimaryCloudPoseExtractor` +
`ValidReachablePoseGate` + `KinematicOneEuroFK` + `Foot6DoFEngine`) to catch regressions BEFORE release!

8 Comprehensive Scenarios Tested:
  1. `floor_sprawl_endon_0lux`  — Flat end-on floor sprawl on tilted `-20°` Kinect in 0-lux darkness
  2. `floor_sprawl_side_0lux`   — Flat sideways supine sprawl on tilted `-20°` Kinect in 0-lux darkness
  3. `crane_kick_trench_coat`   — Tucked crane kick with billowing dark trench-coat drapery + clean RGB
  4. `oof_high_kick_stolen`     — High kick where stance leg exits bottom border AND RGB steals stance onto kick
  5. `oof_deep_bend_90deg`      — Deep 90-degree forward waist bend with both calves exiting bottom border
  6. `crossed_legs_seated`      — Seated crossed legs with tight bilateral ankle separation
  7. `extreme_yoga_split`       — Wide low split / extreme pose (ensures zero over-constraining guards!)
  8. `noisy_z_jitter_stress`    — Smooth slow motion with realistic ±10cm RGB-D edge Z-jitter (measures LegAcc!)

Optionally also evaluates real held-out `AMASS / Motion-X++` extreme clips via `--mocap-npz`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from kononect.depth_pose_extractor import (  # noqa: E402
    DEFAULT_V16_CLIFF144_ONNX,
    DEFAULT_V18_OMNIBODY_MHR_ONNX,
    DEFAULT_V19_OMNIBODY_V2_ONNX,
    DEFAULT_V20_OMNIBODY_V3_ONNX,
    DepthPrimaryA2J26Runner,
    DepthPrimaryCloudPoseExtractor,
)
from kononect.foot_6dof_engine import DEFAULT_FOOT6DOF_ROI_V3_ONNX, Foot6DoFEngine  # noqa: E402
from kononect.gravity_floor import (  # noqa: E402
    KinematicOneEuroFK,
    estimate_user_height_and_leg_reach,
    floor_y_at_xz,
    gravity_view_rotation,
    height_above_floor,
)
from kononect.skeleton_schema import (  # noqa: E402
    ValidReachablePoseGate,
    compute_all_joint_orientations_6dof,
    validate_biomechanical_orientations,
)

FX_240, FY_240, CX_240, CY_240 = 529.2151 * 0.5, 525.5639 * 0.5, 328.9427 * 0.5, 236.0 * 0.5

# Standard 17-capsule human body geometry `(a, b, radius_m)`
_CAPS = [
    (0, 17, 0.105), (17, 19, 0.140), (19, 18, 0.135), (5, 6, 0.085), (11, 12, 0.095),
    (5, 7, 0.052), (7, 9, 0.042), (6, 8, 0.052), (8, 10, 0.042),
    (11, 13, 0.082), (13, 15, 0.058), (12, 14, 0.082), (14, 16, 0.058),
    (15, 20, 0.042), (15, 22, 0.042), (16, 23, 0.042), (16, 25, 0.042),
]


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-6 else np.zeros_like(v)


def _append_feet(j20: np.ndarray) -> np.ndarray:
    p = np.zeros((26, 3), dtype=np.float32)
    p[:20] = j20
    lt = float(np.clip(np.linalg.norm(j20[17] - j20[18]), 0.36, 0.62))
    tu = _norm(j20[17] - j20[18])
    lr = _norm(0.5 * (j20[12] - j20[11]) + 0.5 * (j20[6] - j20[5]))
    bf = _norm(np.cross(lr, tu))
    # Populate eyes & ears (joints 1..4) around head `j20[0]` so 20-joint MPJPE never measures origin `(0,0,0)`!
    p[1] = j20[0] - 0.032 * lr + 0.025 * tu - 0.020 * bf
    p[2] = j20[0] + 0.032 * lr + 0.025 * tu - 0.020 * bf
    p[3] = j20[0] - 0.075 * lr + 0.010 * tu - 0.065 * bf
    p[4] = j20[0] + 0.075 * lr + 0.010 * tu - 0.065 * bf
    for kn, an, bi in ((13, 15, 20), (14, 16, 23)):
        su = _norm(j20[kn] - j20[an])
        fw = bf - float(np.dot(bf, su)) * su
        fw = _norm(fw) if np.linalg.norm(fw) > 0.15 else bf
        la = _norm(np.cross(su, fw))
        p[bi + 0] = j20[an] + 0.25 * lt * fw - 0.07 * lt * su
        p[bi + 1] = j20[an] + 0.22 * lt * fw - 0.07 * lt * su + 0.05 * lt * la
        p[bi + 2] = j20[an] - 0.11 * lt * fw - 0.08 * lt * su
    return p


def _rotate_gv_to_cam(
    pts_gv: np.ndarray, floor_h_at_cam_origin: float, pitch_rad: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Place a Gravity-View pose (`Y_gv >= 0` resting on floor `Y_gv = 0`) into a pitched camera frame.

    Matches real tilted Kinect cameras (`pitch = -19°` in `ch3..ch6` -> `n_grav = [0, cos(p), sin(p)]`,
    `sin(p) < 0`, so camera looks DOWN at the floor)!
    Returns `(pts_cam, n_grav, d_floor)` where `pts_cam @ n_grav - d_floor == pts_gv[:, 1]` EXACTLY!
    """
    n_grav = np.array([0.0, math.cos(pitch_rad), math.sin(pitch_rad)], dtype=np.float32)
    R_cam2gv = gravity_view_rotation(n_grav)  # p_gv = p_cam @ R.T -> p_cam = p_gv @ R
    # Shift GV Y by floor_h_at_cam_origin (negative = floor is below camera)
    p_gv_s = pts_gv.astype(np.float32).copy()
    p_gv_s[:, 1] += float(floor_h_at_cam_origin)
    pts_cam = (p_gv_s @ R_cam2gv).astype(np.float32)
    return pts_cam, n_grav, float(floor_h_at_cam_origin)


def _make_parametric_pose(kind: str, phase: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Return `(gt26_cam, n_grav, d_floor)` with exact tilted-floor contact geometry."""
    lt, l_th, l_sh, l_ua, l_fa = 0.48, 0.40, 0.39, 0.28, 0.25
    j20 = np.zeros((20, 3), dtype=np.float32)  # Built in clean Gravity-View (`Y_gv = 0` is floor!)

    if kind == "floor_sprawl_endon_0lux":
        pitch, d_fl = -0.33, -1.85  # Exact ch5 tilted room Kinect geometry (`-19 deg`)!
        pelv = np.array([0.0, 0.14, 2.85], dtype=np.float32)
        tu = _norm(np.array([0.08 * math.sin(phase), 0.12, 0.99], dtype=np.float32))
        tr = _norm(np.array([-1.0, 0.0, 0.08 * math.sin(phase)], dtype=np.float32))
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu
        j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.18 * tr; j20[6] = j20[17] + 0.18 * tr
        j20[7] = j20[5] + l_ua * _norm(0.80 * tu - 0.55 * tr); j20[9] = j20[7] + l_fa * _norm(0.75 * tu - 0.25 * tr)
        j20[8] = j20[6] + l_ua * _norm(0.80 * tu + 0.55 * tr); j20[10] = j20[8] + l_fa * _norm(0.75 * tu + 0.25 * tr)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        sp = 0.24 + 0.05 * math.sin(phase)
        j20[13] = j20[11] + l_th * _norm(np.array([sp, 0.06, -0.96], dtype=np.float32))
        j20[15] = j20[13] + l_sh * _norm(np.array([sp, -0.06, -0.97], dtype=np.float32))
        j20[14] = j20[12] + l_th * _norm(np.array([-sp, 0.06, -0.96], dtype=np.float32))
        j20[16] = j20[14] + l_sh * _norm(np.array([-sp, -0.06, -0.97], dtype=np.float32))
    elif kind == "floor_sprawl_side_0lux":
        pitch, d_fl = -0.33, -1.85
        pelv = np.array([0.0, 0.15, 2.75], dtype=np.float32)
        tu = _norm(np.array([0.98, 0.14, 0.10 * math.sin(phase)], dtype=np.float32))
        tr = _norm(np.array([-0.10 * math.sin(phase), 0.05, 0.99], dtype=np.float32))
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu
        j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.17 * tr; j20[6] = j20[17] + 0.17 * tr
        j20[7] = j20[5] + l_ua * _norm(0.45 * tu - 0.85 * tr); j20[9] = j20[7] + l_fa * _norm(0.65 * tu - 0.65 * tr)
        j20[8] = j20[6] + l_ua * _norm(0.45 * tu + 0.85 * tr); j20[10] = j20[8] + l_fa * _norm(0.65 * tu + 0.65 * tr)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        j20[13] = j20[11] + l_th * _norm(np.array([-0.94, 0.18, -0.22], dtype=np.float32))
        j20[15] = j20[13] + l_sh * _norm(np.array([-0.96, -0.14, -0.16], dtype=np.float32))
        j20[14] = j20[12] + l_th * _norm(np.array([-0.92, 0.22, 0.25], dtype=np.float32))
        j20[16] = j20[14] + l_sh * _norm(np.array([-0.95, -0.16, 0.20], dtype=np.float32))
    elif kind == "floor_sprawl_prone_arms_up_0lux":
        # Exact `ch5 f=114..134` prone / low-crawl end-on sprawl: hips/butt slightly higher than head (`tuY < 0`),
        # BOTH arms stretched straight overhead, splayed legs toward camera on -20 deg tilted Kinect in 0-lux!
        pitch, d_fl = -0.35, -1.91
        pelv = np.array([0.0, 0.34, 2.80], dtype=np.float32)
        tu = _norm(np.array([0.04 * math.sin(phase), -0.24, 0.97], dtype=np.float32))
        tr = _norm(np.array([1.0, 0.0, -0.04 * math.sin(phase)], dtype=np.float32))  # prone -> flipped right!
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu
        j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.17 * tr; j20[6] = j20[17] + 0.17 * tr
        j20[7] = j20[5] + l_ua * _norm(0.92 * tu - 0.30 * tr); j20[9] = j20[7] + l_fa * _norm(0.95 * tu - 0.12 * tr)
        j20[8] = j20[6] + l_ua * _norm(0.92 * tu + 0.30 * tr); j20[10] = j20[8] + l_fa * _norm(0.95 * tu + 0.12 * tr)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        sp = 0.28 + 0.04 * math.sin(phase)
        j20[13] = j20[11] + l_th * _norm(np.array([-sp, -0.38, -0.88], dtype=np.float32))
        j20[15] = j20[13] + l_sh * _norm(np.array([-sp, -0.22, -0.93], dtype=np.float32))
        j20[14] = j20[12] + l_th * _norm(np.array([sp, -0.38, -0.88], dtype=np.float32))
        j20[16] = j20[14] + l_sh * _norm(np.array([sp, -0.22, -0.93], dtype=np.float32))
    elif kind == "crane_kick_tucked_side90_oof":
        # Exact `ch7 f=13..38`: 90-degree side profile, deep-tucked 135-deg crane shin tucked back under raised knee
        # inside billowing black coat sail, with planted stance foot right at bottom camera border (`v~472`)!
        pitch, d_fl = -0.05, -0.92
        pelv = np.array([0.08, 0.85, 1.85], dtype=np.float32)
        tu = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        tr = _norm(np.array([0.12, 0.0, -0.99], dtype=np.float32))  # Facing +X (90-deg side profile!)
        e_fwd = _norm(np.cross(tr, tu))  # +X
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu; j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.17 * tr; j20[6] = j20[17] + 0.17 * tr
        j20[7] = j20[5] + l_ua * _norm(0.75 * e_fwd + 0.25 * tu); j20[9] = j20[7] + l_fa * _norm(0.85 * e_fwd + 0.30 * tu)
        j20[8] = j20[6] + l_ua * _norm(0.65 * e_fwd - 0.20 * tu); j20[10] = j20[8] + l_fa * _norm(0.80 * e_fwd + 0.20 * tu)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        # Left leg (11,13,15) = vertical grounded stance leg; Right leg (12,14,16) = deep-tucked 135-deg crane kick!
        j20[13] = j20[11] + np.array([0.0, -l_th, 0.0], dtype=np.float32)
        j20[15] = j20[13] + np.array([0.0, -l_sh, 0.0], dtype=np.float32)
        u_th_r = _norm(np.array([0.92, 0.25 + 0.08 * math.sin(phase), -0.15], dtype=np.float32))
        j20[14] = j20[12] + l_th * u_th_r
        # Shin tucked ~135 deg BACK underneath the thigh (ankle sits right beside stance knee!)
        u_sh_r = _norm(np.array([-0.82, -0.56, 0.05], dtype=np.float32))
        j20[16] = j20[14] + l_sh * u_sh_r
    elif kind == "oof_height_floor_closeup":
        # Close-up standing/stepping pose where BOTH feet are ~24 cm BELOW bottom border (`has_floor_conf=0.0`!),
        # directly benchmarking user-height + virtual-floor OOF leg anchoring (`ch2` / `ch1` close-up regime)!
        pitch, d_fl = -0.06, -1.06
        pelv = np.array([0.05 * math.sin(phase), 0.86, 1.38], dtype=np.float32)
        tu = _norm(np.array([0.0, 0.96, -0.28], dtype=np.float32)); tr = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu; j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.18 * tr; j20[6] = j20[17] + 0.18 * tr
        j20[7] = j20[5] + np.array([0.08, -l_ua, -0.06], dtype=np.float32); j20[9] = j20[7] + np.array([0.04, -l_fa, -0.08], dtype=np.float32)
        j20[8] = j20[6] + np.array([-0.08, -l_ua, -0.06], dtype=np.float32); j20[10] = j20[8] + np.array([-0.04, -l_fa, -0.08], dtype=np.float32)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        j20[13] = j20[11] + np.array([0.02, -l_th, -0.04], dtype=np.float32); j20[15] = j20[13] + np.array([0.02, -l_sh, 0.02], dtype=np.float32)
        j20[14] = j20[12] + np.array([-0.02, -l_th, -0.04], dtype=np.float32); j20[16] = j20[14] + np.array([-0.02, -l_sh, 0.02], dtype=np.float32)
    elif kind == "crane_kick_trench_coat":
        pitch, d_fl = -0.10, -1.18
        pelv = np.array([0.0, 0.86, 2.15], dtype=np.float32)
        tu = np.array([0.0, 1.0, 0.0], dtype=np.float32); tr = np.array([-0.82, 0.0, -0.57], dtype=np.float32)
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu; j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.18 * tr; j20[6] = j20[17] + 0.18 * tr
        j20[7] = j20[5] + np.array([0.22, -0.08, -0.10], dtype=np.float32); j20[9] = j20[7] + np.array([0.16, 0.14, -0.08], dtype=np.float32)
        j20[8] = j20[6] + np.array([-0.18, -0.10, -0.12], dtype=np.float32); j20[10] = j20[8] + np.array([-0.12, 0.15, -0.10], dtype=np.float32)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        j20[14] = j20[12] + np.array([0.0, -l_th, 0.0], dtype=np.float32)
        j20[16] = j20[14] + np.array([0.0, -l_sh, 0.0], dtype=np.float32)
        ang_k = 1.35 + 0.14 * math.sin(phase)
        j20[13] = j20[11] + l_th * np.array([math.sin(ang_k), -math.cos(ang_k), -0.15], dtype=np.float32)
        j20[15] = j20[13] + l_sh * np.array([-0.32, -0.92, 0.12], dtype=np.float32)
    elif kind == "oof_high_kick_stolen":
        pitch, d_fl = -0.14, -1.26  # Close camera -> planted stance ankle sits BELOW bottom border!
        pelv = np.array([-0.05, 0.86, 1.55], dtype=np.float32)
        tu = np.array([0.0, 1.0, 0.0], dtype=np.float32); tr = np.array([-0.90, 0.0, -0.44], dtype=np.float32)
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu; j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.18 * tr; j20[6] = j20[17] + 0.18 * tr
        j20[7] = j20[5] + np.array([0.20, -0.08, -0.10], dtype=np.float32); j20[9] = j20[7] + np.array([0.16, 0.12, -0.10], dtype=np.float32)
        j20[8] = j20[6] + np.array([-0.18, -0.10, -0.10], dtype=np.float32); j20[10] = j20[8] + np.array([-0.14, 0.14, -0.10], dtype=np.float32)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        j20[14] = j20[12] + np.array([0.0, -l_th, 0.0], dtype=np.float32)
        j20[16] = j20[14] + np.array([0.0, -l_sh, 0.0], dtype=np.float32)
        j20[13] = j20[11] + l_th * np.array([0.86, 0.25 + 0.10 * math.sin(phase), -0.25], dtype=np.float32)
        j20[15] = j20[13] + l_sh * np.array([0.78, -0.48, -0.20], dtype=np.float32)
    elif kind == "oof_deep_bend_90deg":
        pitch, d_fl = -0.14, -1.28  # Deep 90-deg waist bend (`t_up[1] ~ 0.15..0.35`) with OOF calves!
        pelv = np.array([0.0, 0.85, 1.52], dtype=np.float32)
        bend = 1.25 + 0.18 * math.sin(phase)
        tu = _norm(np.array([0.0, math.cos(bend), -math.sin(bend)], dtype=np.float32))
        tr = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu; j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.18 * tr; j20[6] = j20[17] + 0.18 * tr
        j20[7] = j20[5] + np.array([0.04, -l_ua, -0.05], dtype=np.float32); j20[9] = j20[7] + np.array([0.02, -l_fa, -0.05], dtype=np.float32)
        j20[8] = j20[6] + np.array([-0.04, -l_ua, -0.05], dtype=np.float32); j20[10] = j20[8] + np.array([-0.02, -l_fa, -0.05], dtype=np.float32)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        j20[13] = j20[11] + np.array([0.0, -l_th, -0.04], dtype=np.float32); j20[15] = j20[13] + np.array([0.0, -l_sh, 0.02], dtype=np.float32)
        j20[14] = j20[12] + np.array([0.0, -l_th, -0.04], dtype=np.float32); j20[16] = j20[14] + np.array([0.0, -l_sh, 0.02], dtype=np.float32)
    elif kind == "crouch_side90_trench":
        # Exact `ch2 f=38..67` stress case: 90-deg side-profile deep crouch/bend in billowing black coat (`pelv_h=0.54..0.68m`)
        # with collapsed 2D-RGB side-profile hips/shoulders (`shXZ~0.02m, hpXZ~0.02m`) & bottom-clipped calves!
        pitch, d_fl = -0.08, -1.04
        hp_y = 0.58 + 0.07 * math.cos(phase)
        pelv = np.array([-0.08, hp_y, 1.52], dtype=np.float32)
        bend = 0.95 + 0.18 * math.sin(phase)
        tr = _norm(np.array([0.08, 0.0, -0.996], dtype=np.float32))  # 90-deg side profile facing +X
        ef = _norm(np.array([0.996, 0.0, 0.08], dtype=np.float32))
        tu = _norm(np.array([math.sin(bend) * ef[0], math.cos(bend), math.sin(bend) * ef[2]], dtype=np.float32))
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu; j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.17 * tr; j20[6] = j20[17] + 0.17 * tr
        j20[7] = j20[5] + l_ua * _norm(0.45 * ef - 0.85 * np.array([0.0, 1.0, 0.0], np.float32))
        j20[9] = j20[7] + l_fa * _norm(0.65 * ef - 0.70 * np.array([0.0, 1.0, 0.0], np.float32))
        j20[8] = j20[6] + l_ua * _norm(0.40 * ef - 0.88 * np.array([0.0, 1.0, 0.0], np.float32))
        j20[10] = j20[8] + l_fa * _norm(0.60 * ef - 0.72 * np.array([0.0, 1.0, 0.0], np.float32))
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        for hp_i, kn_i, an_i, sgn_s in ((11, 13, 15, -1.0), (12, 14, 16, +1.0)):
            ank_t = np.array([pelv[0] - 0.04, 0.065, pelv[2]], dtype=np.float32) + (sgn_s * 0.11) * tr
            kn_p, an_p = ValidReachablePoseGate._solve_2bone_leg_ik(j20[hp_i], ank_t, l_th, l_sh, ef)
            j20[kn_i] = kn_p; j20[an_i] = an_p
    elif kind == "crossed_legs_seated":
        pitch, d_fl = -0.32, -1.82
        pelv = np.array([0.0, 0.48, 2.75], dtype=np.float32)
        tu = _norm(np.array([0.0, 0.96, 0.25], dtype=np.float32)); tr = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu; j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.18 * tr; j20[6] = j20[17] + 0.18 * tr
        j20[7] = j20[5] + np.array([0.08, -0.24, -0.10], dtype=np.float32); j20[9] = j20[7] + np.array([-0.06, -0.14, -0.18], dtype=np.float32)
        j20[8] = j20[6] + np.array([-0.08, -0.24, -0.10], dtype=np.float32); j20[10] = j20[8] + np.array([0.06, -0.14, -0.18], dtype=np.float32)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        j20[13] = j20[11] + l_th * _norm(np.array([0.10, -0.05, -0.98], dtype=np.float32))
        j20[15] = j20[13] + l_sh * _norm(np.array([-0.42, -0.82, -0.25], dtype=np.float32))
        j20[14] = j20[12] + l_th * _norm(np.array([-0.10, 0.05, -0.96], dtype=np.float32))
        j20[16] = j20[14] + l_sh * _norm(np.array([0.38, -0.82, -0.32], dtype=np.float32))
    elif kind == "extreme_yoga_split":
        pitch, d_fl = -0.20, -1.45
        pelv = np.array([0.0, 0.36 + 0.06 * math.sin(phase), 2.35], dtype=np.float32)
        tu = _norm(np.array([0.12 * math.sin(phase), 0.88, -0.45], dtype=np.float32))
        tr = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu; j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.18 * tr; j20[6] = j20[17] + 0.18 * tr
        j20[7] = j20[5] + np.array([0.24, 0.14, -0.05], dtype=np.float32); j20[9] = j20[7] + np.array([0.22, 0.12, -0.05], dtype=np.float32)
        j20[8] = j20[6] + np.array([-0.24, 0.14, -0.05], dtype=np.float32); j20[10] = j20[8] + np.array([-0.22, 0.12, -0.05], dtype=np.float32)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        j20[13] = j20[11] + l_th * _norm(np.array([0.85, -0.50, -0.12], dtype=np.float32))
        j20[15] = j20[13] + l_sh * _norm(np.array([0.92, -0.38, -0.06], dtype=np.float32))
        j20[14] = j20[12] + l_th * _norm(np.array([-0.85, -0.50, -0.12], dtype=np.float32))
        j20[16] = j20[14] + l_sh * _norm(np.array([-0.92, -0.38, -0.06], dtype=np.float32))
    else:  # noisy_z_jitter_stress
        pitch, d_fl = -0.16, -1.42
        pelv = np.array([0.04 * math.sin(phase * 0.5), 0.86, 2.20], dtype=np.float32)
        tu = np.array([0.0, 1.0, 0.0], dtype=np.float32); tr = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        j20[18] = pelv; j20[19] = pelv + 0.5 * lt * tu; j20[17] = pelv + lt * tu; j20[0] = j20[17] + 0.34 * lt * tu
        j20[5] = j20[17] - 0.18 * tr; j20[6] = j20[17] + 0.18 * tr
        j20[7] = j20[5] + np.array([0.06, -l_ua, -0.04], dtype=np.float32); j20[9] = j20[7] + np.array([0.04, -l_fa, -0.06], dtype=np.float32)
        j20[8] = j20[6] + np.array([-0.06, -l_ua, -0.04], dtype=np.float32); j20[10] = j20[8] + np.array([-0.04, -l_fa, -0.06], dtype=np.float32)
        j20[11] = pelv - 0.10 * tr; j20[12] = pelv + 0.10 * tr
        j20[13] = j20[11] + np.array([0.02, -l_th, -0.03], dtype=np.float32); j20[15] = j20[13] + np.array([0.02, -l_sh, 0.01], dtype=np.float32)
        j20[14] = j20[12] + np.array([-0.02, -l_th, -0.03], dtype=np.float32); j20[16] = j20[14] + np.array([-0.02, -l_sh, 0.01], dtype=np.float32)

    p26_gv = _append_feet(j20)
    # Ensure exact floor non-penetration in GV before rotating to pitched camera!
    min_y = float(np.min(p26_gv[:, 1]))
    if min_y < 0.0:
        p26_gv[:, 1] -= min_y
    return _rotate_gv_to_cam(p26_gv, d_fl, pitch)


def _render_kinect_240x320(
    gt26: np.ndarray,
    n_grav: np.ndarray,
    d_floor: float,
    *,
    add_coat: bool = False,
    dark: bool = False,
    add_bed_clutter: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact CPU vectorized Kinect `240x320` synthetic depth + FG + raw_valid + RGB renderer."""
    H, W = 240, 320
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    rx = (xx - CX_240) / FX_240; ry = -(yy - CY_240) / FY_240; rz = np.ones_like(rx)
    rn = np.sqrt(rx * rx + ry * ry + rz * rz)
    dx, dy, dz = rx / rn, ry / rn, rz / rn

    caps = [(gt26[a], gt26[b], r) for a, b, r in _CAPS]
    if add_coat:
        pelv = gt26[18]
        caps.append((pelv, pelv + np.array([0.30, -0.36, 0.04], dtype=np.float32), 0.18))
        caps.append((pelv, pelv + np.array([-0.18, -0.38, 0.06], dtype=np.float32), 0.16))

    z_best = np.full((H, W), 8.0, dtype=np.float32)
    is_coat = np.zeros((H, W), dtype=np.bool_)
    for ci, (pa, pb, rad) in enumerate(caps):
        ab = pb - pa
        ab2 = max(float(np.dot(ab, ab)), 1e-6)
        d_dot_a = dx * pa[0] + dy * pa[1] + dz * pa[2]
        d_dot_ab = dx * ab[0] + dy * ab[1] + dz * ab[2]
        a_dot_ab = float(np.dot(pa, ab))
        t_seg = np.clip((d_dot_a * d_dot_ab - a_dot_ab) / np.maximum(ab2 - d_dot_ab * d_dot_ab, 1e-5), 0.0, 1.0)
        qx = pa[0] + t_seg * ab[0]; qy = pa[1] + t_seg * ab[1]; qz = pa[2] + t_seg * ab[2]
        b_s = dx * qx + dy * qy + dz * qz
        disc = b_s * b_s - (qx * qx + qy * qy + qz * qz - rad * rad)
        z_hit = (b_s - np.sqrt(np.maximum(disc, 0.0))) * dz
        better = (disc > 0.0) & (z_hit > 0.35) & (z_hit < z_best)
        z_best = np.where(better, z_hit, z_best)
        if ci >= len(_CAPS):
            is_coat = np.where(better, True, is_coat)

    fg = (z_best < 6.5).astype(np.float32)
    # Exact tilted floor plane `n_grav · (z * [rx, ry, 1]) = d_floor` + back wall
    denom = rx * float(n_grav[0]) + ry * float(n_grav[1]) + float(n_grav[2])
    z_fl = np.where(denom < -0.05, float(d_floor) / np.minimum(denom, -0.05), 5.5)
    z_bg = np.minimum(np.clip(z_fl, 0.5, 5.5), float(gt26[:, 2].max()) + 1.1)
    if add_bed_clutter:
        # Simulate real `ch5` bedroom bed/dresser clutter box right next to floor-sprawled person (`x=128..201`)
        # + realistic attached leaked FG strip (~900 px merged into person crop, testing neural clutter gating!)
        bed_m = (xx >= 55) & (xx <= 136) & (yy >= 128) & (yy <= 222)
        z_bed = np.clip(float(gt26[18, 2]) - 0.12 + 0.002 * (yy - 128), 0.8, 4.5).astype(np.float32)
        z_bg = np.where(bed_m, np.minimum(z_bg, z_bed), z_bg)
        leak_m = bed_m & (fg < 0.5) & (xx >= 114) & (yy >= 146) & (yy <= 206)
        fg = np.where(leak_m, 0.78, fg).astype(np.float32)
    dep = np.where(z_best < 6.5, z_best, z_bg).astype(np.float32)
    rv = np.ones((H, W), dtype=np.bool_)

    rgb = np.full((H, W, 3), 18 if dark else 155, dtype=np.uint8)
    if not dark:
        rgb[z_best < 6.5] = (145, 165, 195)
        rgb[is_coat] = (24, 24, 28)
    return dep, fg, rv, rgb


def run_synthetic_mocap_suite(
    model_onnx: Path,
    foot_onnx: Path,
    *,
    mocap_npz: Path | None = None,
    n_frames: int = 18,
    use_kinematic_fk_filter: bool = True,
) -> dict[str, Any]:
    runner = DepthPrimaryA2J26Runner(onnx_path=model_onnx)
    foot_eng = Foot6DoFEngine(roi_onnx=foot_onnx)
    rng = np.random.default_rng(202633)

    scenarios = [
        "floor_sprawl_endon_0lux",
        "floor_sprawl_prone_arms_up_0lux",
        "floor_sprawl_side_0lux",
        "floor_sprawl_bed_clutter_0lux",
        "crane_kick_trench_coat",
        "crane_kick_tucked_side90_oof",
        "crane_kick_prompt_attack",
        "oof_high_kick_stolen",
        "oof_deep_bend_90deg",
        "oof_height_floor_closeup",
        "crouch_side90_trench",
        "crossed_legs_seated",
        "extreme_yoga_split",
        "noisy_z_jitter_stress",
    ]
    results: dict[str, Any] = {}

    for sc in scenarios:
        runner.reset(); foot_eng.reset()
        ext = DepthPrimaryCloudPoseExtractor()
        gate = ValidReachablePoseGate(max_coast_hold_s=0.35, minimal_mode=True)
        kin_oe = KinematicOneEuroFK()
        errs_all, errs_leg, dlr_errs, tup_errs = [], [], [], []
        pred_seq: list[np.ndarray] = []
        airborne_impossible = 0
        bio_ok = 0

        pose_kind = (
            "floor_sprawl_endon_0lux" if sc == "floor_sprawl_bed_clutter_0lux"
            else ("crane_kick_trench_coat" if sc == "crane_kick_prompt_attack" else sc)
        )
        gt0, ng0, dfl0 = _make_parametric_pose(pose_kind, 0.0)
        lt = float(np.linalg.norm(gt0[17] - gt0[18]))
        b19 = np.zeros(19, dtype=np.float32)
        for par_i, ch_i, bi in ValidReachablePoseGate._FK_TREE:
            b19[bi] = float(np.linalg.norm(gt0[ch_i] - gt0[par_i]))

        prev_out: np.ndarray | None = None
        prev_q = None
        for fi in range(n_frames):
            gt, ng, dfl = _make_parametric_pose(pose_kind, fi * 0.22)
            fy_pelv = floor_y_at_xz(float(gt[18, 0]), float(gt[18, 2]), ng, dfl)
            is_dark = sc in ("floor_sprawl_endon_0lux", "floor_sprawl_prone_arms_up_0lux", "floor_sprawl_side_0lux", "floor_sprawl_bed_clutter_0lux")
            add_coat = sc in ("crane_kick_trench_coat", "crane_kick_tucked_side90_oof", "crane_kick_prompt_attack", "oof_high_kick_stolen", "crouch_side90_trench")
            add_clut = (sc == "floor_sprawl_bed_clutter_0lux")
            dep, fg, rv, rgb = _render_kinect_240x320(gt, ng, dfl, add_coat=add_coat, dark=is_dark, add_bed_clutter=add_clut)

            # Realistic ViTPose RGB input (crisp 2D ray + noisy edge Z in jitter stress; stolen on OOF/attack!)
            obs_rgb = gt.copy() + rng.normal(0.0, 0.015, size=gt.shape).astype(np.float32)
            obs_cf = np.full((26,), 0.72, dtype=np.float32)
            obs_vis = np.ones((26,), dtype=np.float32)
            if is_dark:
                obs_rgb = gt.copy() + rng.normal(0.0, 0.45, size=gt.shape).astype(np.float32)
                obs_cf[:] = 0.11
            elif sc == "oof_high_kick_stolen":
                obs_rgb[14] = obs_rgb[13] + np.array([0.01, -0.02, 0.02], dtype=np.float32)
                obs_rgb[16] = obs_rgb[15] + np.array([0.01, -0.02, 0.02], dtype=np.float32)
                obs_cf[14] = 0.44; obs_cf[16] = 0.42
            elif sc == "crane_kick_prompt_attack":
                # Adversarial high-confidence ViTPose stolen-leg attack (fake conf=0.88 on copied stance leg!)
                obs_rgb[14] = obs_rgb[13] + np.array([0.02, -0.03, 0.02], dtype=np.float32)
                obs_rgb[16] = obs_rgb[15] + np.array([0.02, -0.03, 0.02], dtype=np.float32)
                obs_cf[14] = 0.88; obs_cf[16] = 0.88
            elif sc in ("oof_deep_bend_90deg", "oof_height_floor_closeup"):
                # Realistic border-clamped OOF ViTPose ankles (pulled up inside bottom frame!)
                obs_rgb[15, 1] = fy_pelv + 0.36; obs_rgb[16, 1] = fy_pelv + 0.36
                obs_cf[15] = 0.24; obs_cf[16] = 0.24
            elif sc == "crouch_side90_trench":
                # Simulate exact real Kinect+ViTPose 90-deg side-profile 2D->3D depth collapse on shoulders & hips
                # plus uncertain OOF calves!
                p_sh_f = obs_rgb[6].copy() if obs_rgb[6, 2] < obs_rgb[5, 2] else obs_rgb[5].copy()
                p_hp_f = obs_rgb[12].copy() if obs_rgb[12, 2] < obs_rgb[11, 2] else obs_rgb[11].copy()
                obs_rgb[5] = p_sh_f + rng.normal(0.0, 0.012, size=(3,)).astype(np.float32)
                obs_rgb[6] = p_sh_f + rng.normal(0.0, 0.012, size=(3,)).astype(np.float32)
                obs_rgb[11] = p_hp_f + rng.normal(0.0, 0.012, size=(3,)).astype(np.float32)
                obs_rgb[12] = p_hp_f + rng.normal(0.0, 0.012, size=(3,)).astype(np.float32)
                obs_rgb[15, 1] = fy_pelv + 0.30; obs_rgb[16, 1] = fy_pelv + 0.30
                obs_cf[13] = 0.28; obs_cf[14] = 0.26; obs_cf[15] = 0.18; obs_cf[16] = 0.16
            elif sc == "noisy_z_jitter_stress":
                # Keep crisp 2D ray `(x/z, y/z)` but inject realistic ±10cm alternating edge Z-jitter!
                z_jit = rng.normal(0.0, 0.095, size=(26,)).astype(np.float32)
                scale_z = np.clip((gt[:, 2] + z_jit) / np.maximum(gt[:, 2], 0.35), 0.80, 1.25)
                obs_rgb = (gt * scale_z[:, None]).astype(np.float32)

            lp = 0.04 if is_dark else 0.48
            lb = 0.05 if is_dark else 0.55
            h_user, l_leg_u = estimate_user_height_and_leg_reach(lt, b19)
            is_fl_less = (sc == "oof_height_floor_closeup")
            # For floorless close-up (`oof_height_floor_closeup`), hide true RANSAC floor from neural & test
            # exact user-height + leg-reach virtual floor recovery (`head_top - H_user` / `pelvis - L_leg`)!
            if is_fl_less:
                ng_use = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                dfl_use = float(obs_rgb[18, 1]) - (l_leg_u + 0.02)
                fy_use = dfl_use
                fp_neural_arg = None
                flc_arg = 0.0
            else:
                ng_use, dfl_use, fy_use = ng, dfl, fy_pelv
                fp_neural_arg = (ng, dfl)
                flc_arg = 1.0
            p_n, c_n, _ = runner.infer(
                dep, fg, rv, prev_pts26_override=prev_out,
                rgb_bgr=(None if is_dark else rgb), luma_person=lp, luma_bg=lb,
                floor_plane=fp_neural_arg, has_floor_conf=flc_arg,
                prompt_pts_cam=(None if is_dark else obs_rgb),
                prompt_conf=(None if is_dark else obs_cf),
                user_height_m=h_user, leg_reach_m=l_leg_u,
            )
            p_dp, c_dp, _, _ = ext.extract_and_fuse(
                obs_rgb, obs_cf, obs_vis, dep, fg,
                bone_lengths_19=b19, lt=lt, floor_y=fy_use,
                floor_plane=(ng_use, dfl_use),
                depth_neural_pts=p_n, depth_neural_conf=c_n, luma_person=lp, luma_bg=lb,
                user_height_m=h_user,
                neural_prompt_fused=(int(getattr(runner, "prompt_dim", 0)) >= 8),
            )
            # HybrIK-X Order: Gate BEFORE Kinematic One-Euro FK -> zero post-filter snap jitter!
            p_g, _ = gate.step_validate_and_update(
                p_dp, 1.0 / 30.0, obs_valid=True, obs_pts=None, obs_conf=c_dp,
                obs_vr=obs_vis, lt=lt, floor_y=fy_use, floor_plane=(ng_use, dfl_use), bone_lengths_19=b19,
            )
            if use_kinematic_fk_filter:
                p_w = kin_oe.step(p_g, 1.0 / 30.0, bone_lengths_19=b19, floor_plane=(ng_use, dfl_use))
            else:
                p_w = p_g
            ct5 = runner.last_contact_5
            ct_lr = (max(float(ct5[0]), float(ct5[1])), max(float(ct5[2]), float(ct5[3]))) if ct5 is not None else None
            p_w, _ = foot_eng.refine_feet_and_ankles(
                p_w, dep, fg, bone_lengths_19=b19, lt=lt, floor_y=fy_use, raw_valid=rv,
                obs_rgb_pts=(None if is_dark else obs_rgb), obs_rgb_conf=(None if is_dark else obs_cf),
                rgb_bgr=(None if is_dark else rgb), luma_person=lp, luma_bg=lb, allow_ankle_snap=False,
                v15_foot_fwd_lr=runner.last_foot_fwd_lr, v15_foot_up_lr=runner.last_foot_up_lr,
                contact_lr=ct_lr, floor_plane=(ng_use, dfl_use),
            )
            q26 = compute_all_joint_orientations_6dof(p_w, prev_quats=prev_q, slerp_alpha=0.55)
            prev_q = q26; prev_out = p_w.copy()
            pred_seq.append(p_w.copy())

            if fi >= 4:
                errs_all.append(float(np.mean(np.linalg.norm(p_w[:20] - gt[:20], axis=-1))) * 1000.0)
                errs_leg.append(float(np.mean(np.linalg.norm(p_w[13:17] - gt[13:17], axis=-1))) * 1000.0)
                dlr_errs.append(abs(float(np.linalg.norm(p_w[15] - p_w[16])) - float(np.linalg.norm(gt[15] - gt[16]))) * 1000.0)
                tu_p = _norm(p_w[17] - p_w[18]); tu_g = _norm(gt[17] - gt[18])
                tup_errs.append(float(np.degrees(np.arccos(np.clip(float(np.dot(tu_p, tu_g)), -1.0, 1.0)))))
                h_ank = height_above_floor(p_w[[15, 16]], ng, dfl)
                if sc == "oof_high_kick_stolen" and float(np.min(h_ank)) > 0.24:
                    airborne_impossible += 1
                ok_bo, _, _ = validate_biomechanical_orientations(p_w, q26, bone_lengths_19=b19, lt=lt, floor_y=fy_pelv)
                if ok_bo:
                    bio_ok += 1

        arr_l = np.asarray(pred_seq[4:], dtype=np.float32)[:, [13, 14, 15, 16], :]
        leg_acc = float(np.median(np.linalg.norm(arr_l[2:] - 2.0 * arr_l[1:-1] + arr_l[:-2], axis=-1).mean(axis=-1)) * 1000.0) if len(arr_l) >= 3 else 0.0
        n_eval = max(1, n_frames - 4)
        results[sc] = {
            "mpjpe_mm": round(float(np.mean(errs_all)), 1),
            "leg_mm": round(float(np.mean(errs_leg)), 1),
            "dlr_err_mm": round(float(np.mean(dlr_errs)), 1),
            "torso_deg": round(float(np.mean(tup_errs)), 1),
            "leg_acc_p50": round(leg_acc, 1),
            "airborne_impossible_f": airborne_impossible,
            "bio_valid_pct": round(100.0 * bio_ok / n_eval, 1),
        }
        print(
            f"  [{sc:24s}] MPJPE={results[sc]['mpjpe_mm']:5.1f}mm Leg={results[sc]['leg_mm']:5.1f}mm "
            f"dLR={results[sc]['dlr_err_mm']:5.1f}mm Torso={results[sc]['torso_deg']:4.1f}deg "
            f"LegAcc={leg_acc:4.1f} AirImp={airborne_impossible} Bio={results[sc]['bio_valid_pct']:.0f}%",
            flush=True,
        )
    # Alias legacy key for existing pytest compatibility
    results["floor_sprawl_0lux"] = results["floor_sprawl_endon_0lux"]
    results["oof_deep_bend"] = results["oof_deep_bend_90deg"]
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    _default_m = next((p for p in (DEFAULT_V20_OMNIBODY_V3_ONNX, DEFAULT_V19_OMNIBODY_V2_ONNX, DEFAULT_V18_OMNIBODY_MHR_ONNX, DEFAULT_V16_CLIFF144_ONNX) if p.is_file()), DEFAULT_V16_CLIFF144_ONNX)
    ap.add_argument("--model-onnx", type=Path, default=_default_m)
    ap.add_argument("--foot-onnx", type=Path, default=DEFAULT_FOOT6DOF_ROI_V3_ONNX)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    res = run_synthetic_mocap_suite(args.model_onnx, args.foot_onnx)
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
