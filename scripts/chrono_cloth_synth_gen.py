"""Chrono Soft-Body / Fabric Cloth & Diverse Body-Type Synthetic Kinect RGB-D Data Generator.

Uses `phystools/Chrono` V3 GPU XPBD Cloth (`ChronoClothGPU` + `gpu_soft_cloth.gpu`) and
V4 Render2Sim2Real (`ChronoRendererGPU` + zero-copy `crender_sync_mesh_from_soft`) to
generate physically accurate synthetic Xbox 360 Kinect (1414/1473) RGB-D + 26-joint
ground-truth skeleton sequences across:
  - 6 diverse human body morphologies (petite ectomorph -> tall -> broad athletic -> heavy endomorph -> youth)
  - 6 physical Chrono XPBD cloth garments (black IR-absorbing trenchcoat, baggy hoodie, white gi robe,
    draped cloak/blanket, long skirt/dress, tight athletic baseline)
  - 10 ultra-hard motion regimes (deep waist fold, crossed-leg sit, high kick, 360d spin, crouch,
    floor sit/lean-back, close-range bottom-frustum OOF walk, sideways profile, crossed arms, 6-DoF foot dance)
  - Calibrated Kinect v1 structured-light depth physics (black cloth IR-absorption voids, 7.5 cm baseline
    shadow fringes, z^2 disparity quantization, and cloth-over-limb bimodal depth bleed!)

Outputs `v12`-ready `.npz` sequences (`gt_j3`, `obs_j3`, `obs_conf`, `obs_luma`, `obs_vr`,
`obs_depth_dz`, `obs_depth_bimod`, `gt_contacts`) + visual QA contact sheet + throughput JSON.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 1. Diverse Human Body Morphologies & Garment Physics Presets
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BodyMorphology:
    """Parameterized human body proportions & collision-capsule radii."""

    name: str
    height_m: float
    shoulder_half_w: float
    hip_half_w: float
    torso_len: float
    upper_arm_len: float
    forearm_len: float
    thigh_len: float
    shin_len: float
    torso_radius: float
    belly_radius: float
    thigh_radius: float
    shin_radius: float
    arm_radius: float
    head_radius: float
    foot_len: float
    skin_rgb: tuple[float, float, float]


BODY_ARCHETYPES: tuple[str, ...] = (
    "petite_ectomorph",
    "tall_ectomorph",
    "average_mesomorph",
    "broad_athletic",
    "heavy_endomorph",
    "youth_small",
)


def sample_body_morphology(rng: np.random.Generator, archetype: str | None = None) -> BodyMorphology:
    arch = archetype if archetype is not None else str(rng.choice(BODY_ARCHETYPES))
    if arch == "petite_ectomorph":
        h = float(rng.uniform(1.48, 1.62))
        r_sc = float(rng.uniform(0.76, 0.88))
        sh_sc = float(rng.uniform(0.86, 0.96))
        belly_sc = float(rng.uniform(0.82, 0.95))
    elif arch == "tall_ectomorph":
        h = float(rng.uniform(1.86, 2.04))
        r_sc = float(rng.uniform(0.82, 0.95))
        sh_sc = float(rng.uniform(0.95, 1.06))
        belly_sc = float(rng.uniform(0.85, 0.98))
    elif arch == "broad_athletic":
        h = float(rng.uniform(1.74, 1.92))
        r_sc = float(rng.uniform(1.08, 1.24))
        sh_sc = float(rng.uniform(1.14, 1.28))
        belly_sc = float(rng.uniform(0.96, 1.10))
    elif arch == "heavy_endomorph":
        h = float(rng.uniform(1.60, 1.86))
        r_sc = float(rng.uniform(1.24, 1.48))
        sh_sc = float(rng.uniform(1.06, 1.22))
        belly_sc = float(rng.uniform(1.32, 1.62))
    elif arch == "youth_small":
        h = float(rng.uniform(1.32, 1.50))
        r_sc = float(rng.uniform(0.72, 0.86))
        sh_sc = float(rng.uniform(0.82, 0.94))
        belly_sc = float(rng.uniform(0.84, 0.96))
    else:  # average_mesomorph
        h = float(rng.uniform(1.65, 1.82))
        r_sc = float(rng.uniform(0.94, 1.08))
        sh_sc = float(rng.uniform(0.96, 1.06))
        belly_sc = float(rng.uniform(0.95, 1.10))

    s = h / 1.74
    skin_palette = (
        (0.82, 0.66, 0.56),
        (0.74, 0.56, 0.44),
        (0.58, 0.42, 0.32),
        (0.38, 0.26, 0.19),
        (0.88, 0.75, 0.66),
    )
    skin = skin_palette[int(rng.integers(0, len(skin_palette)))]
    return BodyMorphology(
        name=arch,
        height_m=h,
        shoulder_half_w=0.195 * s * sh_sc,
        hip_half_w=0.112 * s * (0.55 + 0.45 * r_sc),
        torso_len=0.50 * s * float(rng.uniform(0.95, 1.05)),
        upper_arm_len=0.30 * s * float(rng.uniform(0.95, 1.05)),
        forearm_len=0.26 * s * float(rng.uniform(0.95, 1.05)),
        thigh_len=0.42 * s * float(rng.uniform(0.95, 1.05)),
        shin_len=0.41 * s * float(rng.uniform(0.95, 1.05)),
        torso_radius=0.125 * s * r_sc,
        belly_radius=0.118 * s * belly_sc,
        thigh_radius=0.078 * s * r_sc,
        shin_radius=0.052 * s * (0.65 + 0.35 * r_sc),
        arm_radius=0.046 * s * (0.65 + 0.35 * r_sc),
        head_radius=0.102 * (0.75 + 0.25 * s),
        foot_len=0.225 * s,
        skin_rgb=skin,
    )


@dataclass(frozen=True)
class GarmentPreset:
    """Physical fabric & Kinect IR-absorption properties for Chrono XPBD cloth."""

    name: str
    kind: str                  # "coat" | "hoodie" | "robe" | "cloak" | "skirt" | "tight"
    stretch_stiffness: float
    bend_stiffness: float
    area_density: float
    thickness: float
    drag_coeff: float
    radial_slack_m: float      # Extra baggy looseness over torso/hips
    hem_flare: float           # Skirt/coat outward flare multiplier at bottom hem
    length_frac: float         # Vertical span relative to torso+leg length
    albedo: tuple[float, float, float]
    ir_reflectance: float      # 0.08 (black wool trenchcoat = heavy IR void) .. 0.92 (white cotton gi)
    open_front: bool = False


GARMENT_PRESETS: tuple[GarmentPreset, ...] = (
    GarmentPreset(
        name="black_trenchcoat",
        kind="coat",
        stretch_stiffness=2.6e4,
        bend_stiffness=1.4e-2,
        area_density=0.42,
        thickness=0.010,
        drag_coeff=1.45,
        radial_slack_m=0.075,
        hem_flare=1.45,
        length_frac=0.88,
        albedo=(0.06, 0.06, 0.07),
        ir_reflectance=0.11,
        open_front=True,
    ),
    GarmentPreset(
        name="baggy_hoodie",
        kind="hoodie",
        stretch_stiffness=1.8e4,
        bend_stiffness=7.5e-3,
        area_density=0.34,
        thickness=0.011,
        drag_coeff=1.25,
        radial_slack_m=0.085,
        hem_flare=1.12,
        length_frac=0.58,
        albedo=(0.14, 0.16, 0.20),
        ir_reflectance=0.30,
        open_front=False,
    ),
    GarmentPreset(
        name="white_gi_robe",
        kind="robe",
        stretch_stiffness=2.2e4,
        bend_stiffness=9.0e-3,
        area_density=0.36,
        thickness=0.010,
        drag_coeff=1.35,
        radial_slack_m=0.095,
        hem_flare=1.38,
        length_frac=0.72,
        albedo=(0.90, 0.89, 0.86),
        ir_reflectance=0.90,
        open_front=True,
    ),
    GarmentPreset(
        name="draped_cloak",
        kind="cloak",
        stretch_stiffness=1.6e4,
        bend_stiffness=4.5e-3,
        area_density=0.28,
        thickness=0.009,
        drag_coeff=1.75,
        radial_slack_m=0.115,
        hem_flare=1.85,
        length_frac=0.84,
        albedo=(0.09, 0.08, 0.11),
        ir_reflectance=0.16,
        open_front=True,
    ),
    GarmentPreset(
        name="long_skirt_dress",
        kind="skirt",
        stretch_stiffness=1.5e4,
        bend_stiffness=3.2e-3,
        area_density=0.20,
        thickness=0.008,
        drag_coeff=1.60,
        radial_slack_m=0.060,
        hem_flare=1.95,
        length_frac=0.92,
        albedo=(0.24, 0.14, 0.28),
        ir_reflectance=0.45,
        open_front=False,
    ),
    GarmentPreset(
        name="tight_athletic",
        kind="tight",
        stretch_stiffness=3.2e4,
        bend_stiffness=5.0e-3,
        area_density=0.18,
        thickness=0.006,
        drag_coeff=0.90,
        radial_slack_m=0.018,
        hem_flare=1.02,
        length_frac=0.48,
        albedo=(0.22, 0.46, 0.72),
        ir_reflectance=0.72,
        open_front=False,
    ),
)

MOTION_REGIMES: tuple[str, ...] = (
    "trenchcoat_deep_bend",
    "crossed_legs_sit",
    "high_side_kick",
    "rapid_360_spin",
    "deep_crouch_squat",
    "floor_sit_lean_back",
    "walk_close_oof",
    "side_profile_stride",
    "arm_cross_self_occ",
    "tiptoe_heel_dance",
)


# ---------------------------------------------------------------------------
# 2. Procedural 26-Joint Human Pose Generator (Chrono Z-Up World Frame!)
# ---------------------------------------------------------------------------
# Exact Kononect Feet-26 joint indexing:
#   0:Nose/Head, 1:LEye, 2:REye, 3:LEar, 4:REar,
#   5:LSh, 6:RSh, 7:LElb, 8:RElb, 9:LWri, 10:RWri,
#   11:LHip, 12:RHip, 13:LKnee, 14:RKnee, 15:LAnk, 16:RAnk,
#   17:Neck, 18:Pelvis, 19:SpineMid,
#   20:LBigToe, 21:LSmallToe, 22:LHeel, 23:RBigToe, 24:RSmallToe, 25:RHeel

def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _quat_from_z_axis(z_dir: np.ndarray) -> np.ndarray:
    """Return unit wxyz quaternion aligning local +Z with unit vector `z_dir`."""
    zn = float(np.linalg.norm(z_dir))
    if zn < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    z = z_dir / zn
    dot = float(z[2])
    if dot > 0.99999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if dot < -0.99999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    ax = np.array([-z[1], z[0], 0.0], dtype=np.float64)
    ax /= max(1e-8, float(np.linalg.norm(ax)))
    ang = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(0.5 * ang)
    return np.array([math.cos(0.5 * ang), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float32)


def generate_motion_sequence_zup(
    morph: BodyMorphology,
    regime: str,
    T: int = 48,
    fps: float = 30.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate physically valid 26-joint 3D pose trajectory `[T, 26, 3]` (Z-up, floor=0) + 5-bit contacts `[T, 5]`."""
    g = rng if rng is not None else np.random.default_rng(0)
    j3 = np.zeros((T, 26, 3), dtype=np.float32)
    contacts = np.zeros((T, 5), dtype=np.float32)  # [L_heel, L_toe, R_heel, R_toe, Seat]

    phase0 = float(g.uniform(0.0, 2.0 * math.pi))
    yaw0 = float(g.uniform(-0.35, 0.35))
    if regime == "side_profile_stride":
        yaw0 = float(g.choice([-1.0, 1.0]) * g.uniform(1.15, 1.65))
    root_x0 = float(g.uniform(-0.22, 0.22))
    root_y0 = float(g.uniform(-0.15, 0.15))

    stand_pelv_z = morph.thigh_len + morph.shin_len + 0.07

    for t in range(T):
        u = t / max(1.0, T - 1.0)
        tau = 2.0 * math.pi * u + phase0

        # Default standing posture (Chrono Z-up: +X right, -Y front toward camera, +Z up)
        pelv = np.array([root_x0, root_y0, stand_pelv_z], dtype=np.float64)
        yaw = yaw0
        torso_pitch = 0.06 * math.sin(tau)   # >0 leans forward (-Y)
        torso_roll = 0.04 * math.cos(tau)

        l_hip_pitch, r_hip_pitch = 0.0, 0.0  # >0 raises thigh forward (-Y)
        l_hip_abd, r_hip_abd = 0.03, 0.03    # >0 abducts outward
        l_knee_flex, r_knee_flex = 0.08, 0.08
        l_foot_pitch, r_foot_pitch = 0.0, 0.0
        l_foot_yaw, r_foot_yaw = -0.10, 0.10

        l_sh_pitch, r_sh_pitch = 0.15, 0.15
        l_sh_abd, r_sh_abd = 0.16, 0.16
        l_elb_flex, r_elb_flex = 0.35, 0.35
        seat_c = 0.0

        if regime == "trenchcoat_deep_bend":
            w = 0.5 - 0.5 * math.cos(2.0 * math.pi * u)
            torso_pitch = 1.35 * w
            pelv[2] = stand_pelv_z - 0.10 * w
            l_knee_flex = r_knee_flex = 0.28 * w
            l_hip_pitch = r_hip_pitch = 0.22 * w
            l_sh_pitch = r_sh_pitch = 0.95 * w
            yaw = yaw0 + 0.65 * math.sin(math.pi * u)
        elif regime == "crossed_legs_sit":
            pelv[2] = 0.44 * (morph.height_m / 1.74)
            torso_pitch = 0.12 + 0.14 * math.sin(tau)
            l_hip_pitch = 1.48; r_hip_pitch = 1.56
            l_hip_abd = -0.24; r_hip_abd = -0.22  # crossed inward!
            l_knee_flex = 1.55; r_knee_flex = 1.65
            l_sh_pitch = 0.55; r_sh_pitch = 0.55
            l_elb_flex = 0.95; r_elb_flex = 0.95
            seat_c = 1.0
        elif regime == "high_side_kick":
            w = math.sin(math.pi * u) ** 2
            r_hip_pitch = 1.35 * w
            r_hip_abd = 0.65 * w
            r_knee_flex = 0.18 + 0.30 * (1.0 - w)
            l_knee_flex = 0.12
            torso_roll = -0.35 * w
            l_sh_abd = 0.85 * w; r_sh_abd = 0.95 * w
            yaw = yaw0 + 0.45 * math.sin(2.0 * math.pi * u)
        elif regime == "rapid_360_spin":
            yaw = yaw0 + 2.35 * math.pi * u
            l_sh_abd = 0.65 + 0.35 * math.sin(tau)
            r_sh_abd = 0.65 + 0.35 * math.cos(tau)
            l_knee_flex = 0.16 + 0.14 * max(0.0, math.sin(2.0 * tau))
            r_knee_flex = 0.16 + 0.14 * max(0.0, -math.sin(2.0 * tau))
            pelv[0] = root_x0 + 0.12 * math.sin(2.0 * math.pi * u)
        elif regime == "deep_crouch_squat":
            w = 0.5 - 0.5 * math.cos(2.0 * math.pi * u)
            pelv[2] = stand_pelv_z - (0.44 * morph.height_m / 1.74) * w
            l_hip_pitch = r_hip_pitch = 1.42 * w
            l_knee_flex = r_knee_flex = 2.05 * w
            l_hip_abd = r_hip_abd = 0.22 * w
            torso_pitch = 0.45 * w
            l_sh_pitch = r_sh_pitch = 0.85 * w
        elif regime == "floor_sit_lean_back":
            pelv[2] = 0.14
            torso_pitch = -0.35 - 0.25 * math.sin(math.pi * u)
            l_hip_pitch = 1.48; r_hip_pitch = 1.35
            l_knee_flex = 0.65 + 0.35 * math.sin(tau)
            r_knee_flex = 0.85 + 0.35 * math.cos(tau)
            l_hip_abd = 0.26; r_hip_abd = 0.22
            l_sh_pitch = -0.45; r_sh_pitch = -0.45
            seat_c = 1.0
        elif regime == "walk_close_oof":
            # Walks toward camera (-Y), pushing knees/ankles/feet below bottom frustum edge!
            pelv[1] = root_y0 + 0.45 - 1.15 * u
            stride = math.sin(4.0 * math.pi * u)
            l_hip_pitch = 0.38 * stride; r_hip_pitch = -0.38 * stride
            l_knee_flex = 0.12 + 0.55 * max(0.0, -stride)
            r_knee_flex = 0.12 + 0.55 * max(0.0, stride)
            l_sh_pitch = -0.35 * stride; r_sh_pitch = 0.35 * stride
        elif regime == "side_profile_stride":
            pelv[0] = root_x0 - 0.35 + 0.70 * u
            stride = math.sin(3.5 * math.pi * u)
            l_hip_pitch = 0.45 * stride; r_hip_pitch = -0.45 * stride
            l_knee_flex = 0.12 + 0.60 * max(0.0, -stride)
            r_knee_flex = 0.12 + 0.60 * max(0.0, stride)
            l_sh_pitch = -0.42 * stride; r_sh_pitch = 0.42 * stride
        elif regime == "arm_cross_self_occ":
            w = 0.5 - 0.5 * math.cos(2.0 * math.pi * u)
            l_sh_pitch = 0.85 * w; r_sh_pitch = 0.90 * w
            l_sh_abd = -0.42 * w; r_sh_abd = -0.42 * w
            l_elb_flex = 1.55 * w; r_elb_flex = 1.55 * w
            yaw = yaw0 + 0.55 * math.sin(2.0 * math.pi * u)
        elif regime == "tiptoe_heel_dance":
            s_w = math.sin(3.0 * math.pi * u)
            l_foot_pitch = 0.48 * max(0.0, s_w) - 0.35 * max(0.0, -s_w)
            r_foot_pitch = 0.48 * max(0.0, -s_w) - 0.35 * max(0.0, s_w)
            l_foot_yaw = -0.45 * math.sin(2.0 * math.pi * u)
            r_foot_yaw = 0.45 * math.cos(2.0 * math.pi * u)
            pelv[2] = stand_pelv_z + 0.045 * abs(s_w)
            l_sh_abd = 0.55 + 0.35 * s_w; r_sh_abd = 0.55 - 0.35 * s_w

        R_root = _rot_z(yaw)
        R_torso = R_root @ _rot_x(torso_pitch) @ _rot_y(torso_roll)

        p_pelv = pelv
        p_spine = p_pelv + R_torso @ np.array([0.0, 0.0, 0.48 * morph.torso_len])
        p_neck = p_pelv + R_torso @ np.array([0.0, 0.0, morph.torso_len])
        p_head = p_neck + R_torso @ np.array([0.0, -0.02, 0.18 * (morph.height_m / 1.74)])

        p_lsh = p_neck + R_torso @ np.array([-morph.shoulder_half_w, 0.0, -0.03])
        p_rsh = p_neck + R_torso @ np.array([+morph.shoulder_half_w, 0.0, -0.03])
        p_lhip = p_pelv + R_root @ np.array([-morph.hip_half_w, 0.0, 0.0])
        p_rhip = p_pelv + R_root @ np.array([+morph.hip_half_w, 0.0, 0.0])

        # Arms
        R_la = R_torso @ _rot_x(l_sh_pitch) @ _rot_y(l_sh_abd)
        R_ra = R_torso @ _rot_x(r_sh_pitch) @ _rot_y(-r_sh_abd)
        p_lelb = p_lsh + R_la @ np.array([0.0, 0.0, -morph.upper_arm_len])
        p_relb = p_rsh + R_ra @ np.array([0.0, 0.0, -morph.upper_arm_len])
        p_lwri = p_lelb + (R_la @ _rot_x(l_elb_flex)) @ np.array([0.0, 0.0, -morph.forearm_len])
        p_rwri = p_relb + (R_ra @ _rot_x(r_elb_flex)) @ np.array([0.0, 0.0, -morph.forearm_len])

        # Legs
        R_lt = R_root @ _rot_x(l_hip_pitch) @ _rot_y(l_hip_abd)
        R_rt = R_root @ _rot_x(r_hip_pitch) @ _rot_y(-r_hip_abd)
        p_lknee = p_lhip + R_lt @ np.array([0.0, 0.0, -morph.thigh_len])
        p_rknee = p_rhip + R_rt @ np.array([0.0, 0.0, -morph.thigh_len])
        R_ls = R_lt @ _rot_x(-l_knee_flex)
        R_rs = R_rt @ _rot_x(-r_knee_flex)
        p_lank = p_lknee + R_ls @ np.array([0.0, 0.0, -morph.shin_len])
        p_rank = p_rknee + R_rs @ np.array([0.0, 0.0, -morph.shin_len])

        # Feet (6-DoF rigid sole triangles: Heel, BigToe, SmallToe)
        def _build_foot(ank: np.ndarray, f_yaw: float, f_pitch: float, sign_out: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            Rf = R_root @ _rot_z(f_yaw) @ _rot_x(f_pitch)
            sole_c = ank + np.array([0.0, 0.0, -0.055])
            hl = sole_c + Rf @ np.array([0.0, +0.32 * morph.foot_len, 0.0])
            bt = sole_c + Rf @ np.array([-sign_out * 0.018, -0.68 * morph.foot_len, 0.0])
            st = sole_c + Rf @ np.array([+sign_out * 0.052, -0.58 * morph.foot_len, 0.0])
            return bt, st, hl

        p_lbt, p_lst, p_lhl = _build_foot(p_lank, l_foot_yaw, l_foot_pitch, -1.0)
        p_rbt, p_rst, p_rhl = _build_foot(p_rank, r_foot_yaw, r_foot_pitch, +1.0)

        # Face landmarks (0..4)
        p_leye = p_head + R_torso @ np.array([-0.032, -0.075, 0.025])
        p_reye = p_head + R_torso @ np.array([+0.032, -0.075, 0.025])
        p_lear = p_head + R_torso @ np.array([-0.078, -0.010, 0.015])
        p_rear = p_head + R_torso @ np.array([+0.078, -0.010, 0.015])

        pts = np.stack([
            p_head, p_leye, p_reye, p_lear, p_rear,
            p_lsh, p_rsh, p_lelb, p_relb, p_lwri, p_rwri,
            p_lhip, p_rhip, p_lknee, p_rknee, p_lank, p_rank,
            p_neck, p_pelv, p_spine,
            p_lbt, p_lst, p_lhl, p_rbt, p_rst, p_rhl,
        ], axis=0)

        # Ground lowest contact point cleanly onto floor z=0.0!
        min_z = float(np.min(pts[:, 2]))
        if min_z < 0.0:
            pts[:, 2] -= min_z
        elif seat_c < 0.5 and regime != "high_side_kick":
            foot_min_z = float(np.min(pts[20:26, 2]))
            if 0.0 < foot_min_z < 0.25:
                pts[:, 2] -= foot_min_z

        j3[t] = pts.astype(np.float32)
        contacts[t, 0] = 1.0 if float(pts[22, 2]) < 0.035 else 0.0  # L heel
        contacts[t, 1] = 1.0 if float(pts[20, 2]) < 0.035 else 0.0  # L toe
        contacts[t, 2] = 1.0 if float(pts[25, 2]) < 0.035 else 0.0  # R heel
        contacts[t, 3] = 1.0 if float(pts[23, 2]) < 0.035 else 0.0  # R toe
        contacts[t, 4] = seat_c

    return j3, contacts


# ---------------------------------------------------------------------------
# 3. Articulated Human Body -> Chrono RigidPrimitive / Render Geom Packer
# ---------------------------------------------------------------------------
# 17 kinematic body parts colliding with ChronoClothGPU & rendered by ChronoRendererGPU!
_CAPSULE_SEGMENTS: tuple[tuple[int, int, str, int], ...] = (
    (18, 19, "belly", 2),     # lower torso / belly
    (19, 17, "torso", 2),     # upper chest
    (5, 7, "arm", 3),         # L upper arm
    (7, 9, "arm", 3),         # L forearm
    (6, 8, "arm", 4),         # R upper arm
    (8, 10, "arm", 4),        # R forearm
    (11, 13, "thigh", 5),     # L thigh
    (13, 15, "shin", 5),      # L shin
    (12, 14, "thigh", 6),     # R thigh
    (14, 16, "shin", 6),      # R shin
    (22, 20, "foot", 7),      # L foot
    (25, 23, "foot", 8),      # R foot
)
NUM_BODY_GEOMS = 1 + 2 + len(_CAPSULE_SEGMENTS)  # Head sphere + L/R hip/shoulder pads + 12 capsules = 15


def pack_body_rigids_and_render_geoms(
    j3_batch: np.ndarray,         # [B, 26, 3] Z-up
    morphs: list[BodyMorphology],
    pants_rgbs: list[tuple[float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack `B` articulated human bodies into Chrono `rb_arr [B, R, 24]` & `render_geoms [B, R, 20]`."""
    B = int(j3_batch.shape[0])
    R = NUM_BODY_GEOMS
    rb = np.zeros((B, R, 24), dtype=np.float32)
    rg = np.zeros((B, R, 20), dtype=np.float32)

    for b in range(B):
        pts = j3_batch[b].astype(np.float64)
        m = morphs[b]
        p_col = pants_rgbs[b]
        s_col = m.skin_rgb

        def _set_geom(
            idx: int,
            kind_id: float,
            pos: np.ndarray,
            quat: np.ndarray,
            size3: tuple[float, float, float],
            rgb: tuple[float, float, float],
            seg_id: int,
        ) -> None:
            # RigidPrimitive layout [24]: kind, pos[3], quat[4], size[3], vel[3], angvel[3], inv_mass=0, inv_I[3], mu_k, mu_s, vs
            rb[b, idx, 0] = kind_id
            rb[b, idx, 1:4] = pos.astype(np.float32)
            rb[b, idx, 4:8] = quat
            rb[b, idx, 8:11] = size3
            rb[b, idx, 17] = 0.0  # kinematic human body
            rb[b, idx, 21] = 0.45
            rb[b, idx, 22] = 0.58
            rb[b, idx, 23] = 0.08
            # ChronoRendererGPU layout [20]: kind, pos[3], quat[4], size[3], albedo[3], rough, metal, seg_id, mat_mode
            rg[b, idx, 0] = kind_id
            rg[b, idx, 1:4] = pos.astype(np.float32)
            rg[b, idx, 4:8] = quat
            rg[b, idx, 8:11] = size3
            rg[b, idx, 11:14] = rgb
            rg[b, idx, 14] = 0.72
            rg[b, idx, 15] = 0.02
            rg[b, idx, 16] = float(seg_id)
            rg[b, idx, 17] = 4.0 if seg_id in (2, 5, 6) else 0.0  # woven fabric on torso/pants

        # 0: Head sphere
        _set_geom(0, 0.0, pts[0], np.array([1, 0, 0, 0], dtype=np.float32), (m.head_radius, 0.0, 0.0), s_col, 1)
        # 1..2: Shoulder spheres (support cloth shoulders naturally!)
        _set_geom(1, 0.0, pts[5], np.array([1, 0, 0, 0], dtype=np.float32), (m.arm_radius * 1.45, 0.0, 0.0), p_col, 2)
        _set_geom(2, 0.0, pts[6], np.array([1, 0, 0, 0], dtype=np.float32), (m.arm_radius * 1.45, 0.0, 0.0), p_col, 2)

        rad_map = {
            "belly": m.belly_radius,
            "torso": m.torso_radius,
            "arm": m.arm_radius,
            "thigh": m.thigh_radius,
            "shin": m.shin_radius,
            "foot": 0.042 * (m.height_m / 1.74),
        }
        for ci, (a_i, b_i, r_key, seg) in enumerate(_CAPSULE_SEGMENTS):
            p0, p1 = pts[a_i], pts[b_i]
            mid = 0.5 * (p0 + p1)
            d = p1 - p0
            L = float(np.linalg.norm(d))
            q = _quat_from_z_axis(d)
            rad = rad_map[r_key]
            hl = max(0.01, 0.5 * L - 0.15 * rad)
            col = p_col if r_key in ("belly", "torso", "thigh", "shin") else ((0.18, 0.18, 0.20) if r_key == "foot" else s_col)
            _set_geom(3 + ci, 2.0, mid, q, (rad, hl, 0.0), col, seg)

    return rb, rg


# ---------------------------------------------------------------------------
# 4. Garment Cloth Mesh Builder (Conical/Tubular Chrono XPBD Garments!)
# ---------------------------------------------------------------------------

def build_garment_cloth_model(
    preset: GarmentPreset,
    ref_morph: BodyMorphology,
    ref_j3_t0: np.ndarray,
    *,
    n_circ: int = 16,
    n_rows: int = 10,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a GPU-ready `chrono.cloth.ClothModelData` draped garment around the human torso/hips.

    Returns `(cloth_model, pin_indices, pin_local_offsets)` where `pin_local_offsets` are
    expressed in the torso/pelvis frame so pinned collar/waist vertices smoothly track any motion!
    """
    from chrono.cloth import ClothMaterial, build_cloth_model

    pts = ref_j3_t0.astype(np.float64)
    p_pelv = pts[18]
    p_neck = pts[17]
    anchor_top = p_pelv + np.array([0.0, 0.0, 0.05]) if preset.kind == "skirt" else (p_neck + np.array([0.0, 0.0, -0.02]))
    span_z = preset.length_frac * (ref_morph.torso_len + ref_morph.thigh_len + 0.55 * ref_morph.shin_len)
    if preset.kind == "skirt":
        span_z = preset.length_frac * (ref_morph.thigh_len + ref_morph.shin_len)

    r_top_x = (ref_morph.hip_half_w + ref_morph.thigh_radius if preset.kind == "skirt" else ref_morph.shoulder_half_w + ref_morph.arm_radius) + preset.radial_slack_m
    r_top_y = (ref_morph.belly_radius if preset.kind == "skirt" else ref_morph.torso_radius) + preset.radial_slack_m

    # Open-front garments (trenchcoat, robe, cloak) span [-145 deg, +145 deg] around back/sides; closed span 360 deg
    n_u = n_circ + 1 if preset.open_front else n_circ
    verts: list[list[float]] = []
    pin_mask = np.zeros(((n_rows + 1) * n_u,), dtype=bool)
    pin_indices: list[int] = []
    pin_local_offsets: list[list[float]] = []

    for ir in range(n_rows + 1):
        frac_v = ir / float(n_rows)
        flare = 1.0 + (preset.hem_flare - 1.0) * (frac_v ** 1.2)
        z_v = float(anchor_top[2]) - frac_v * span_z
        for ic in range(n_u):
            if preset.open_front:
                # Angle 0 = +Y (back), +/- 140 deg = open front edges!
                ang = math.radians(-142.0 + 284.0 * (ic / float(max(1, n_u - 1))))
                x_loc = r_top_x * flare * math.sin(ang)
                y_loc = r_top_y * flare * math.cos(ang)
            else:
                ang = 2.0 * math.pi * (ic / float(n_u))
                x_loc = r_top_x * flare * math.cos(ang)
                y_loc = r_top_y * flare * math.sin(ang)
            vid = ir * n_u + ic
            verts.append([float(anchor_top[0]) + x_loc, float(anchor_top[1]) + y_loc, max(0.03, z_v)])
            if ir == 0:
                pin_mask[vid] = True
                pin_indices.append(vid)
                pin_local_offsets.append([x_loc, y_loc, z_v - float(anchor_top[2])])

    tris: list[tuple[int, int, int]] = []
    for ir in range(n_rows):
        for ic in range(n_u - 1 if preset.open_front else n_u):
            ic_next = ic + 1 if preset.open_front else ((ic + 1) % n_u)
            v00 = ir * n_u + ic
            v10 = ir * n_u + ic_next
            v01 = (ir + 1) * n_u + ic
            v11 = (ir + 1) * n_u + ic_next
            if ((ir + ic) & 1) == 0:
                tris.append((v00, v10, v11))
                tris.append((v00, v11, v01))
            else:
                tris.append((v00, v10, v01))
                tris.append((v10, v11, v01))

    mat = ClothMaterial(
        stretch_stiffness=preset.stretch_stiffness,
        bend_stiffness=preset.bend_stiffness,
        area_density=preset.area_density,
        thickness=preset.thickness,
        drag_coeff=preset.drag_coeff,
        lift_coeff=0.28,
        rayleigh_damping=0.004,
        mu_k=0.45,
        mu_s=0.60,
    )
    model = build_cloth_model(
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        material=mat,
        pinned_mask=pin_mask,
        name=preset.name,
    )
    return model, np.asarray(pin_indices, dtype=np.int32), np.asarray(pin_local_offsets, dtype=np.float32)


def compute_garment_pins_for_frame(
    j3_batch: np.ndarray,          # [B, 26, 3]
    preset: GarmentPreset,
    pin_local_offsets: np.ndarray, # [P, 3]
    morph_scales: np.ndarray,      # [B]
) -> np.ndarray:
    """Transform garment collar/waist pins cleanly into each environment's current torso/pelvis frame."""
    B = int(j3_batch.shape[0])
    P = int(pin_local_offsets.shape[0])
    out = np.empty((B, P, 3), dtype=np.float32)
    for b in range(B):
        pts = j3_batch[b].astype(np.float64)
        anchor = pts[18] + np.array([0.0, 0.0, 0.05]) if preset.kind == "skirt" else (pts[17] + np.array([0.0, 0.0, -0.02]))
        sh_r = pts[6] - pts[5]
        sh_r /= max(1e-6, float(np.linalg.norm(sh_r)))
        sp_u = pts[17] - pts[18]
        sp_u /= max(1e-6, float(np.linalg.norm(sp_u)))
        back_y = np.cross(sp_u, sh_r)
        bn = float(np.linalg.norm(back_y))
        back_y = back_y / bn if bn > 1e-6 else np.array([0.0, 1.0, 0.0])
        sh_r = np.cross(back_y, sp_u)
        R = np.stack([sh_r, back_y, sp_u], axis=1)  # [3, 3]
        sc = float(morph_scales[b])
        p_world = anchor[None, :] + (pin_local_offsets.astype(np.float64) * sc) @ R.T
        p_world[:, 2] = np.maximum(p_world[:, 2], 0.03)
        out[b] = p_world.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 5. Calibrated Kinect v1 Structured-Light Depth Sensor + Feature Extraction
# ---------------------------------------------------------------------------

def apply_kinect_v1_depth_physics(
    depth_m: np.ndarray,          # [B, H, W] float32 clean metric ray-hit depth
    seg_i32: np.ndarray,          # [B, H, W] int32 (100 = cloth mesh, 1..8 = body, 0 = floor/bg)
    ir_reflectance: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Simulate real Xbox 360 Kinect 1414/1473 structured-light depth corruption on `depth_m`.

    Models:
      1. Black / dark fabric IR absorption voids (`depth = 0`) concentrated on cloth (`seg == 100`) & dark pants.
      2. 7.5 cm IR projector-camera horizontal baseline shadow fringes next to steep depth discontinuities.
      3. Kinect v1 disparity quantization noise (`sigma_z = 0.0014 * z^2`).
    """
    B, H, W = depth_m.shape
    d = depth_m.copy()
    valid = (d > 0.42) & (d < 4.50)

    # 1) Disparity quantization noise (z^2)
    noise = rng.normal(0.0, 1.0, size=d.shape).astype(np.float32) * (0.0014 * d * d)
    d = np.where(valid, d + noise, 0.0)

    # 2) 7.5 cm baseline shadow fringe (pixels immediately left of large foreground->background jump lose IR dots)
    dz_x = np.zeros_like(d)
    dz_x[:, :, 1:] = d[:, :, 1:] - d[:, :, :-1]
    shadow_edge = (dz_x > 0.22) & valid
    # Dilate shadow 2 px horizontally
    sh_mask = shadow_edge.copy()
    sh_mask[:, :, 1:] |= shadow_edge[:, :, :-1]
    sh_mask[:, :, 2:] |= shadow_edge[:, :, :-2]
    d[sh_mask] = 0.0

    # 3) Cloth & dark-clothing IR absorption voids (clustered spatial blobs matching real black trenchcoat!)
    cloth_mask = (seg_i32 == 100) & (d > 0.0)
    void_prob = float(np.clip(0.72 * (1.0 - ir_reflectance) ** 2, 0.01, 0.68))
    if void_prob > 0.03 and np.any(cloth_mask):
        # Smooth low-res random absorption field -> coherent IR-void patches (not salt-and-pepper!)
        gh, gw = max(4, H // 8), max(4, W // 8)
        coarse = rng.random((B, gh, gw), dtype=np.float32)
        field = np.repeat(np.repeat(coarse, (H + gh - 1) // gh, axis=1), (W + gw - 1) // gw, axis=2)[:, :H, :W]
        void_hits = cloth_mask & (field < void_prob)
        d[void_hits] = 0.0
        ir_void_pct = 100.0 * float(np.count_nonzero(void_hits)) / max(1, int(np.count_nonzero(cloth_mask)))
    else:
        ir_void_pct = 0.0

    return d.astype(np.float32), ir_void_pct


def extract_kinect_obs_features(
    j3_world: np.ndarray,         # [B, 26, 3] Chrono Z-up GT
    cam_specs: list[Any],         # list[CameraSpec] length B
    rgb_u8: np.ndarray,           # [B, H, W, 3]
    depth_kinect: np.ndarray,     # [B, H, W] corrupted Kinect depth (m, 0=invalid)
    seg_i32: np.ndarray,          # [B, H, W]
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project Chrono Z-up GT into exact Kinect camera frame & extract cloth-occluded RGB-D observations!

    Returns `(gt_cam, obs_cam, conf, luma, valid_ratio, depth_dz, depth_bimod)` all `[B, 26, ...]`.
    """
    B = int(j3_world.shape[0])
    H, W = depth_kinect.shape[1], depth_kinect.shape[2]
    gt_cam = np.zeros((B, 26, 3), dtype=np.float32)
    obs_cam = np.zeros((B, 26, 3), dtype=np.float32)
    conf = np.zeros((B, 26), dtype=np.float32)
    luma = np.zeros((B, 26), dtype=np.float32)
    vr = np.zeros((B, 26), dtype=np.float32)
    ddz = np.zeros((B, 26), dtype=np.float32)
    dbm = np.zeros((B, 26), dtype=np.float32)

    for b in range(B):
        cam = cam_specs[b]
        pos_c = cam.pos.astype(np.float64)
        R_cam = np.stack([cam.right, cam.up, cam.fwd], axis=0).astype(np.float64)  # [3, 3]
        p_cam = (j3_world[b].astype(np.float64) - pos_c[None, :]) @ R_cam.T       # Kinect (+X right, +Y up, +Z fwd)
        gt_cam[b] = p_cam.astype(np.float32)

        fx, fy, cx, cy = float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy)
        rgb_f = rgb_u8[b].astype(np.float32) / 255.0
        gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
        dep = depth_kinect[b]
        seg = seg_i32[b]

        for j in range(26):
            xj, yj, zj = float(p_cam[j, 0]), float(p_cam[j, 1]), float(p_cam[j, 2])
            if zj <= 0.35:
                obs_cam[b, j] = p_cam[j].astype(np.float32)
                continue
            u = xj * fx / zj + cx
            v = -yj * fy / zj + cy
            in_frame = (3.0 <= u < W - 3.0) and (3.0 <= v < H - 3.0)
            if not in_frame:
                # Out-of-frame joint: border-clamped low-conf observation (matches real 2D detector behavior!)
                uc = float(np.clip(u, 1.0, W - 2.0))
                vc = float(np.clip(v, 1.0, H - 2.0))
                obs_cam[b, j] = np.array([(uc - cx) * zj / fx, -(vc - cy) * zj / fy, zj], dtype=np.float32)
                conf[b, j] = float(rng.uniform(0.02, 0.14))
                continue

            iu, iv = int(round(u)), int(round(v))
            r_p = 4
            y0, y1 = max(0, iv - r_p), min(H, iv + r_p + 1)
            x0, x1 = max(0, iu - r_p), min(W, iu + r_p + 1)
            d_patch = dep[y0:y1, x0:x1]
            s_patch = seg[y0:y1, x0:x1]
            g_patch = gray[y0:y1, x0:x1]

            luma[b, j] = float(np.mean(g_patch)) if g_patch.size > 0 else 0.0
            valid_d = d_patch[d_patch > 0.35]
            vr_j = float(valid_d.size) / float(max(1, d_patch.size))
            vr[b, j] = vr_j

            cloth_occ_frac = float(np.count_nonzero(s_patch == 100)) / float(max(1, s_patch.size))
            if valid_d.size >= 3:
                z_meas = float(np.median(valid_d))
                z_p10 = float(np.percentile(valid_d, 10))
                z_p90 = float(np.percentile(valid_d, 90))
                ddz[b, j] = float(np.clip(z_meas - zj, -1.0, 1.0))
                dbm[b, j] = float(np.clip(z_p90 - z_p10, 0.0, 1.2))
                # If loose cloth drapes > 8 cm in front of the true joint, the observed 3D joint lifts onto the cloth!
                z_obs = z_meas if abs(z_meas - zj) < 0.45 else (zj + float(rng.normal(0.0, 0.03)))
            else:
                z_obs = zj + float(rng.normal(0.0, 0.045))

            # Realistic 2D detector noise increases under cloth occlusion & dark IR absorption!
            px_noise = (0.8 + 3.2 * cloth_occ_frac + 1.8 * (1.0 - vr_j)) * (W / 160.0)
            u_obs = u + float(rng.normal(0.0, px_noise))
            v_obs = v + float(rng.normal(0.0, px_noise))
            obs_cam[b, j] = np.array([(u_obs - cx) * z_obs / fx, -(v_obs - cy) * z_obs / fy, z_obs], dtype=np.float32)
            base_cf = 0.90 - 0.38 * cloth_occ_frac - 0.25 * (1.0 - vr_j) - 0.15 * max(0.0, 0.25 - luma[b, j])
            conf[b, j] = float(np.clip(base_cf + rng.normal(0.0, 0.04), 0.08, 0.98))

    return gt_cam, obs_cam, conf, luma, vr, ddz, dbm


# ---------------------------------------------------------------------------
# 6. Batched GPU / CPU Simulation & Synthetic Dataset Generator Driver
# ---------------------------------------------------------------------------

def run_chrono_cloth_synthesis(
    *,
    chrono_root: Path,
    out_dir: Path,
    backend: str = "auto",
    batch_per_garment: int = 8,
    seq_len: int = 48,
    width: int = 160,
    height: int = 120,
    seed: int = 2026,
    garment_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run batched `phystools/Chrono` XPBD cloth + Render2Sim2Real Kinect RGB-D synthesis."""
    if str(chrono_root) not in sys.path:
        sys.path.insert(0, str(chrono_root))

    from chrono.cloth import ClothReferenceSolver
    from chrono.physics_config import AtmosphereConfig
    from chrono.render import CameraSpec, ChronoRendererGPU, MeshMaterialSpec, VisualDRConfig, render_cpu_reference
    from chrono.soft_gpu import ChronoClothGPU

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    use_gpu = backend.lower() in ("cuda", "rocm", "auto")
    eff_backend = backend.lower()
    if eff_backend == "auto":
        try:
            from chrono.render import is_gpu_render_available
            use_gpu = is_gpu_render_available("auto")
        except Exception:
            use_gpu = False

    presets = [g for g in GARMENT_PRESETS if (not garment_names or g.name in garment_names)]
    if not presets:
        raise ValueError(f"No matching garments in {garment_names}")

    all_gt_j3, all_obs_j3, all_conf, all_luma, all_vr, all_ddz, all_dbm, all_ct = [], [], [], [], [], [], [], []
    all_garment_ids, all_body_ids, all_heights, all_ir_refl, all_regimes = [], [], [], [], []
    qa_tiles: list[np.ndarray] = []

    t0_all = time.perf_counter()
    tot_tri_steps = 0
    tot_render_frames = 0
    tot_cloth_sec = 0.0
    tot_render_sec = 0.0
    ir_void_stats: dict[str, float] = {}
    gpu_device_name = "CPU-Reference"

    B = int(batch_per_garment)
    T = int(seq_len)

    for g_idx, preset in enumerate(presets):
        morphs = [sample_body_morphology(rng, BODY_ARCHETYPES[(g_idx * B + b) % len(BODY_ARCHETYPES)]) for b in range(B)]
        regimes = [MOTION_REGIMES[(g_idx * B + b) % len(MOTION_REGIMES)] for b in range(B)]
        pants_rgbs = [
            (
                float(rng.uniform(0.06, 0.25)),
                float(rng.uniform(0.06, 0.25)),
                float(rng.uniform(0.08, 0.30)),
            )
            for _ in range(B)
        ]

        # Generate T-frame Z-up GT human pose trajectories for all B parallel envs!
        j3_seq = np.zeros((B, T, 26, 3), dtype=np.float32)
        ct_seq = np.zeros((B, T, 5), dtype=np.float32)
        for b in range(B):
            j3_seq[b], ct_seq[b] = generate_motion_sequence_zup(morphs[b], regimes[b], T=T, rng=rng)

        # Build template Chrono XPBD garment around env-0 t=0 pose & scale pins per env morphology
        ref_h = morphs[0].height_m
        morph_scales = np.array([m.height_m / ref_h for m in morphs], dtype=np.float32)
        cloth_model, pin_ids, pin_offs = build_garment_cloth_model(preset, morphs[0], j3_seq[0, 0])

        # Build calibrated Kinect v1 (43 deg vFOV, 4:3) virtual cameras (including tilted overhead & close OOF!)
        cams: list[CameraSpec] = []
        for b in range(B):
            dist = float(rng.uniform(1.35, 2.35)) if regimes[b] == "walk_close_oof" else float(rng.uniform(1.85, 3.10))
            cam_z = float(rng.uniform(0.85, 1.75))
            tgt_z = float(rng.uniform(0.75, 1.05)) * (morphs[b].height_m / 1.74)
            cams.append(
                CameraSpec.look_at(
                    eye=(float(rng.uniform(-0.18, 0.18)), -dist, cam_z),
                    target=(0.0, 0.0, tgt_z),
                    up=(0.0, 0.0, 1.0),
                    fov_y_deg=43.0,
                    width=width,
                    height=height,
                )
            )

        cloth_mat_spec = MeshMaterialSpec(
            albedo=preset.albedo,
            roughness=0.88,
            metallic=0.0,
            seg_id=100,
            double_sided=True,
        )

        # Initialize GPU (or CPU reference) Chrono XPBD Cloth + Render2Sim2Real engines
        cloth_gpu = None
        renderer = None
        cpu_solvers: list[ClothReferenceSolver] = []
        if use_gpu:
            atmo = AtmosphereConfig(enabled=True, elevation_m=0.0, wind_vel=(0.15, 0.10, 0.0))
            cloth_gpu = ChronoClothGPU(
                cloth_model,
                B=B,
                backend=eff_backend,
                gravity=(0.0, 0.0, -9.81),
                floor_z=0.0,
                atmosphere=atmo,
                enable_self_collision=True,
                max_rigids=NUM_BODY_GEOMS,
            )
            gpu_device_name = f"{cloth_gpu.backend_name}:{cloth_gpu.device_name}"
            renderer = ChronoRendererGPU(
                B=B,
                n_cams=1,
                width=width,
                height=height,
                max_geoms=NUM_BODY_GEOMS,
                max_verts=cloth_model.n_verts,
                max_tris=cloth_model.n_tris,
                backend=eff_backend,
            )
            renderer.set_cameras([[c] for c in cams])
            dr = VisualDRConfig.sim2real_default().nominal_batch(B)
            dr[:, 13] = 0.012  # mild RGB noise
            dr[:, 14] = 0.002  # mild base depth noise (Kinect model adds structured-light voids)
            renderer.set_visual_dr(dr)
        else:
            for _ in range(B):
                cpu_solvers.append(
                    ClothReferenceSolver(
                        cloth_model,
                        gravity=(0.0, 0.0, -9.81),
                        floor_z=0.0,
                        enable_self_collision=False,
                    )
                )

        # Initialize cloth positions aligned to each env's frame-0 pose + 8-step drape settle
        init_pos = np.broadcast_to(cloth_model.rest_pos[None, :, :], (B, cloth_model.n_verts, 3)).copy()
        pins0 = compute_garment_pins_for_frame(j3_seq[:, 0], preset, pin_offs, morph_scales)
        for b in range(B):
            delta0 = pins0[b, 0] - cloth_model.rest_pos[pin_ids[0]]
            init_pos[b] = cloth_model.rest_pos * morph_scales[b] + (pins0[b, 0] - cloth_model.rest_pos[pin_ids[0]] * morph_scales[b])
            init_pos[b, pin_ids] = pins0[b]
            init_pos[b, :, 2] = np.maximum(init_pos[b, :, 2], 0.03)

        rb0, _ = pack_body_rigids_and_render_geoms(j3_seq[:, 0], morphs, pants_rgbs)
        if use_gpu and cloth_gpu is not None:
            cloth_gpu.reset(init_pos, np.zeros_like(init_pos))
            cloth_gpu.set_rigids(rb0)
            cloth_gpu.step(6, dt=1.0 / 60.0, substeps=4, iters=5, update_dynamic_primitives=False)
        else:
            for b in range(B):
                cpu_solvers[b].pos = init_pos[b].astype(np.float64).copy()
                cpu_solvers[b].vel.fill(0.0)

        seq_gt_c = np.zeros((B, T, 26, 3), dtype=np.float32)
        seq_obs_c = np.zeros((B, T, 26, 3), dtype=np.float32)
        seq_cf = np.zeros((B, T, 26), dtype=np.float32)
        seq_lu = np.zeros((B, T, 26), dtype=np.float32)
        seq_vr = np.zeros((B, T, 26), dtype=np.float32)
        seq_ddz = np.zeros((B, T, 26), dtype=np.float32)
        seq_dbm = np.zeros((B, T, 26), dtype=np.float32)
        void_pcts: list[float] = []

        for t in range(T):
            rb_t, rg_t = pack_body_rigids_and_render_geoms(j3_seq[:, t], morphs, pants_rgbs)
            pins_t = compute_garment_pins_for_frame(j3_seq[:, t], preset, pin_offs, morph_scales)

            ts_c = time.perf_counter()
            if use_gpu and cloth_gpu is not None:
                st = cloth_gpu.get_state()
                p_cur, v_cur = st["pos"], st["vel"]
                p_cur[:, pin_ids, :] = pins_t
                v_cur[:, pin_ids, :] = 0.0
                cloth_gpu.reset(p_cur, v_cur)
                cloth_gpu.set_rigids(rb_t)
                cloth_gpu.step(1, dt=1.0 / 30.0, substeps=4, iters=5, update_dynamic_primitives=False)
                tot_tri_steps += B * cloth_model.n_tris * 4
            else:
                for b in range(B):
                    cpu_solvers[b].pos[pin_ids] = pins_t[b].astype(np.float64)
                    cpu_solvers[b].vel[pin_ids] = 0.0
                    cpu_solvers[b].step(dt=1.0 / 30.0, substeps=2, iters=3, update_dynamic_primitives=False)
                tot_tri_steps += B * cloth_model.n_tris * 2
            tot_cloth_sec += time.perf_counter() - ts_c

            ts_r = time.perf_counter()
            if use_gpu and renderer is not None and cloth_gpu is not None:
                renderer.set_geoms(rg_t)
                renderer.sync_mesh_from_soft(cloth_gpu, is_cloth=True, mesh_mat=cloth_mat_spec)
                renderer.render(frame_seed=g_idx * 10000 + t, enable_mesh=True, enable_post=True)
                rgb_b = renderer.read_rgb_u8()[:, 0]       # [B, H, W, 3]
                dep_b = renderer.read_depth_f32()[:, 0]    # [B, H, W]
                seg_b = renderer.read_seg_i32()[:, 0]      # [B, H, W]
            else:
                mesh_v = np.stack([s.pos.astype(np.float32) for s in cpu_solvers], axis=0)
                dr_cpu = VisualDRConfig.sim2real_default().nominal_batch(B)
                dr_cpu[:, 13] = 0.012
                dr_cpu[:, 14] = 0.002
                out_cpu = render_cpu_reference(
                    [[c] for c in cams],
                    dr_cpu,
                    width,
                    height,
                    geom_data=rg_t,
                    mesh_verts=mesh_v,
                    mesh_tris=cloth_model.tris,
                    mesh_mat=cloth_mat_spec,
                    frame_seed=g_idx * 10000 + t,
                    enable_mesh=True,
                )
                rgb_b = out_cpu["rgb_u8"][:, 0]
                dep_b = out_cpu["depth_f32"][:, 0]
                seg_b = out_cpu["seg_i32"][:, 0]
            tot_render_sec += time.perf_counter() - ts_r
            tot_render_frames += B

            dep_k, vp = apply_kinect_v1_depth_physics(dep_b, seg_b, preset.ir_reflectance, rng)
            void_pcts.append(vp)

            gt_c, ob_c, cf_c, lu_c, vr_c, ddz_c, dbm_c = extract_kinect_obs_features(
                j3_seq[:, t], cams, rgb_b, dep_k, seg_b, rng
            )
            seq_gt_c[:, t] = gt_c
            seq_obs_c[:, t] = ob_c
            seq_cf[:, t] = cf_c
            seq_lu[:, t] = lu_c
            seq_vr[:, t] = vr_c
            seq_ddz[:, t] = ddz_c
            seq_dbm[:, t] = dbm_c

            # Save mid-sequence RGB + Kinect Depth QA tile for visual verification!
            if t == T // 2:
                qa_tiles.append(_build_qa_tile(rgb_b[0], dep_k[0], gt_c[0], cams[0], f"{preset.name} | {morphs[0].name} ({morphs[0].height_m:.2f}m) | {regimes[0]}"))

        if cloth_gpu is not None:
            cloth_gpu.close()
        if renderer is not None:
            renderer.close()

        ir_void_stats[preset.name] = round(float(np.mean(void_pcts)), 1)
        all_gt_j3.append(seq_gt_c)
        all_obs_j3.append(seq_obs_c)
        all_conf.append(seq_cf)
        all_luma.append(seq_lu)
        all_vr.append(seq_vr)
        all_ddz.append(seq_ddz)
        all_dbm.append(seq_dbm)
        all_ct.append(ct_seq)
        all_garment_ids.extend([g_idx] * B)
        all_body_ids.extend([BODY_ARCHETYPES.index(m.name) for m in morphs])
        all_heights.extend([m.height_m for m in morphs])
        all_ir_refl.extend([preset.ir_reflectance] * B)
        all_regimes.extend(regimes)

        print(
            f"[GARMENT {g_idx+1}/{len(presets)}] {preset.name:18s} | B={B}x{T}f | "
            f"verts={cloth_model.n_verts} tris={cloth_model.n_tris} | IR_void={ir_void_stats[preset.name]:4.1f}% | "
            f"mean_obs_err={float(np.mean(np.linalg.norm(seq_obs_c - seq_gt_c, axis=-1))*1000):.1f}mm",
            flush=True,
        )

    gt_all = np.concatenate(all_gt_j3, axis=0).astype(np.float32)
    obs_all = np.concatenate(all_obs_j3, axis=0).astype(np.float32)
    cf_all = np.concatenate(all_conf, axis=0).astype(np.float32)
    lu_all = np.concatenate(all_luma, axis=0).astype(np.float32)
    vr_all = np.concatenate(all_vr, axis=0).astype(np.float32)
    ddz_all = np.concatenate(all_ddz, axis=0).astype(np.float32)
    dbm_all = np.concatenate(all_dbm, axis=0).astype(np.float32)
    ct_all = np.concatenate(all_ct, axis=0).astype(np.float32)

    npz_path = out_dir / "chrono_cloth_synth_v12.npz"
    np.savez_compressed(
        npz_path,
        gt_j3=gt_all,
        obs_j3=obs_all,
        obs_conf=cf_all,
        obs_luma=lu_all,
        obs_vr=vr_all,
        obs_depth_dz=ddz_all,
        obs_depth_bimod=dbm_all,
        gt_contacts=ct_all,
        garment_ids=np.asarray(all_garment_ids, dtype=np.int32),
        body_ids=np.asarray(all_body_ids, dtype=np.int32),
        heights_m=np.asarray(all_heights, dtype=np.float32),
        ir_reflectance=np.asarray(all_ir_refl, dtype=np.float32),
        garment_names=np.asarray([p.name for p in presets]),
        body_names=np.asarray(BODY_ARCHETYPES),
    )

    qa_path = out_dir / "chrono_cloth_synth_qa.png"
    _save_qa_sheet(qa_tiles, qa_path)

    wall_s = time.perf_counter() - t0_all
    metrics = {
        "device": gpu_device_name,
        "use_gpu": bool(use_gpu),
        "n_sequences": int(gt_all.shape[0]),
        "seq_len": T,
        "total_frames": int(tot_render_frames),
        "resolution": f"{width}x{height}",
        "wall_sec": round(wall_s, 2),
        "cloth_sec": round(tot_cloth_sec, 2),
        "render_sec": round(tot_render_sec, 2),
        "cloth_tri_steps_per_sec": round(tot_tri_steps / max(1e-6, tot_cloth_sec), 1),
        "render_fps": round(tot_render_frames / max(1e-6, tot_render_sec), 1),
        "e2e_frames_per_sec": round(tot_render_frames / max(1e-6, wall_s), 1),
        "mean_cloth_obs_delta_mm": round(float(np.mean(np.linalg.norm(obs_all - gt_all, axis=-1)) * 1000.0), 1),
        "ir_void_pct_by_garment": ir_void_stats,
        "npz_path": str(npz_path),
        "npz_bytes": int(npz_path.stat().st_size),
        "qa_path": str(qa_path),
    }
    json_path = out_dir / "chrono_cloth_synth_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[DONE CHRONO CLOTH SYNTH] {json.dumps(metrics)}", flush=True)
    return metrics


def _build_qa_tile(rgb: np.ndarray, dep: np.ndarray, gt_cam: np.ndarray, cam: Any, label: str) -> np.ndarray:
    """Create side-by-side `[RGB+GT Skeleton | Kinect Depth+IR Voids]` QA panel (pure NumPy/PIL)."""
    H, W = rgb.shape[:2]
    left = rgb.copy()
    # Depth colorization: invalid/IR-void=pure black, near=bright cyan-yellow, far=deep blue
    dn = np.clip((dep - 0.5) / 3.5, 0.0, 1.0)
    right = np.zeros((H, W, 3), dtype=np.uint8)
    valid = dep > 0.35
    right[valid, 0] = (255.0 * (1.0 - dn[valid])).astype(np.uint8)
    right[valid, 1] = (220.0 * np.sin(math.pi * dn[valid])).astype(np.uint8)
    right[valid, 2] = (255.0 * dn[valid]).astype(np.uint8)

    # Project GT 26 joints onto left RGB panel
    edges = ((18, 19), (19, 17), (17, 0), (17, 5), (5, 7), (7, 9), (17, 6), (6, 8), (8, 10),
             (18, 11), (11, 13), (13, 15), (18, 12), (12, 14), (14, 16), (15, 20), (15, 22), (16, 23), (16, 25))
    uv = np.zeros((26, 2), dtype=np.float32)
    ok = np.zeros(26, dtype=bool)
    for j in range(26):
        z = float(gt_cam[j, 2])
        if z > 0.30:
            uv[j, 0] = float(gt_cam[j, 0]) * float(cam.fx) / z + float(cam.cx)
            uv[j, 1] = -float(gt_cam[j, 1]) * float(cam.fy) / z + float(cam.cy)
            ok[j] = True

    def _draw_line(img: np.ndarray, p0: np.ndarray, p1: np.ndarray, col: tuple[int, int, int]) -> None:
        steps = max(2, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 1.5))
        xs = np.round(np.linspace(p0[0], p1[0], steps)).astype(int)
        ys = np.round(np.linspace(p0[1], p1[1], steps)).astype(int)
        m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        img[ys[m], xs[m]] = col

    for a, b in edges:
        if ok[a] and ok[b]:
            _draw_line(left, uv[a], uv[b], (80, 255, 110))
    for j in range(26):
        if ok[j]:
            ix, iy = int(round(uv[j, 0])), int(round(uv[j, 1]))
            if 1 <= ix < W - 1 and 1 <= iy < H - 1:
                left[iy - 1 : iy + 2, ix - 1 : ix + 2] = (255, 240, 80) if j >= 20 else (255, 255, 255)

    tile = np.concatenate([left, right], axis=1)
    # Add 18px header bar using PIL if available
    try:
        from PIL import Image, ImageDraw
        hdr = Image.new("RGB", (tile.shape[1], 20), (22, 26, 36))
        draw = ImageDraw.Draw(hdr)
        draw.text((4, 4), label[:52], fill=(235, 242, 252))
        tile = np.concatenate([np.asarray(hdr, dtype=np.uint8), tile], axis=0)
    except Exception:
        pass
    return tile


def _save_qa_sheet(tiles: list[np.ndarray], out_path: Path) -> None:
    if not tiles:
        return
    cols = 2
    rows_n = (len(tiles) + cols - 1) // cols
    h, w, c = tiles[0].shape
    grid = np.zeros((rows_n * h, cols * w, c), dtype=np.uint8)
    for idx, t in enumerate(tiles):
        r, col = divmod(idx, cols)
        grid[r * h : (r + 1) * h, col * w : (col + 1) * w] = t
    try:
        from PIL import Image
        Image.fromarray(grid).save(out_path)
    except Exception:
        import cv2
        cv2.imwrite(str(out_path), grid[:, :, ::-1])


def run_open_source_chrono_synthesis(
    *,
    chrono_root: Path,
    out_dir: Path,
    mocap_dir: Path,
    clothes_dir: Path,
    human_model: str = "gnm",
    backend: str = "auto",
    seqs_per_outfit: int = 4,
    seq_len: int = 48,
    width: int = 320,
    height: int = 240,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate realistic synthetic Kinect RGB-D + 26-joint datasets using ONLY open-source assets:
      - Human body: **Google GNM Body v4** (`google/GNM`, Apache-2.0, default) or `naver/anny` (`--human-model anny`)
      - Garments: MakeHuman Community CC0 `.mhclo`/`.obj` simulated via `ChronoClothGPU`
      - Motion: Real CMU Graphics Lab optical mocap `.bvh` clips (`120 Hz -> 30 Hz`)
      - Depth optics: 6-stage PrimeSense PS1080 dual-camera (`+7.5 cm` baseline, `0.00 mm` 11-bit parity)
    """
    if str(chrono_root) not in sys.path:
        sys.path.insert(0, str(chrono_root))
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from chrono.cloth import ClothMaterial, build_cloth_model
    from chrono.physics_config import AtmosphereConfig
    from chrono.render import ChronoRendererGPU, MeshMaterialSpec, VisualDRConfig
    from chrono.soft_gpu import ChronoClothGPU
    from open_source_human_mocap import (
        ANNY_PHENOTYPE_PROFILES,
        GNM_IDENTITY_ARCHETYPES,
        OPEN_SOURCE_OUTFITS,
        AnnyBVHRetargeter,
        GNMBodyBVHRetargeter,
        apply_primesense_ps1080_depth_optics,
        build_body_capsules_from_j26,
        build_indoor_room_geoms,
        eval_gnm_garment_binding,
        fit_mhclo_to_base_verts,
        load_mhclo_garment,
        make_kinect_dual_cam_pair,
        parse_bvh_file,
        sample_bvh_window,
    )

    bvh_files = sorted(mocap_dir.glob("*.bvh"))
    if not bvh_files:
        raise FileNotFoundError(f"No .bvh mocap files found in {mocap_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    t0_all = time.perf_counter()

    use_gnm = human_model.lower() == "gnm"
    retargeter: Any = GNMBodyBVHRetargeter(lod_voxel_m=0.026, use_pytorch=True) if use_gnm else AnnyBVHRetargeter(lod_voxel_m=0.025)
    bvh_clips = [parse_bvh_file(p) for p in bvh_files]
    phen_names = list(GNM_IDENTITY_ARCHETYPES.keys()) if use_gnm else list(ANNY_PHENOTYPE_PROFILES.keys())

    eff_backend = "rocm" if backend.lower() == "auto" else backend.lower()
    body_tris_render = retargeter.skin_tris_morton if use_gnm else retargeter.full_tris
    max_v_render = retargeter.n_skin_verts if use_gnm else int(retargeter.model.template_vertices.shape[0])
    renderer = ChronoRendererGPU(
        B=1,
        n_cams=2,
        width=width,
        height=height,
        max_geoms=8,
        max_verts=max(max_v_render, 4500),
        max_tris=max(len(body_tris_render), 7500),
        backend=eff_backend,
    )
    has_gpu_ps1080 = hasattr(renderer._dll, "crender_apply_ps1080_depth")

    T = int(seq_len)
    all_gt, all_obs, all_cf, all_lu, all_vr, all_ddz, all_dbm, all_ct = [], [], [], [], [], [], [], []
    all_gids, all_bids, all_h, all_irr, all_clips = [], [], [], [], []
    qa_tiles: list[np.ndarray] = []

    tot_cloth_s = 0.0
    tot_render_s = 0.0
    tot_optics_s = 0.0
    tot_feat_s = 0.0
    tot_body_s = 0.0
    tot_tri_steps = 0
    tot_frames = 0
    ir_void_stats: dict[str, float] = {}

    for g_idx, outfit in enumerate(OPEN_SOURCE_OUTFITS):
        g_outer = load_mhclo_garment(clothes_dir / outfit.outer_mhclo_rel)
        g_pants = load_mhclo_garment(clothes_dir / outfit.pants_mhclo_rel) if outfit.pants_mhclo_rel else None
        void_pcts: list[float] = []

        for s_i in range(int(seqs_per_outfit)):
            phen_nm = phen_names[(g_idx * seqs_per_outfit + s_i) % len(phen_names)]
            clip = bvh_clips[(g_idx * seqs_per_outfit + s_i) % len(bvh_clips)]
            f_idx = sample_bvh_window(clip, T=T, target_fps=30.0, rng=rng)
            yaw_deg = float(rng.uniform(-45.0, 45.0))

            ta = time.perf_counter()
            if use_gnm:
                ident, expr, skin_rgb = retargeter.sample_identity_vector(phen_nm, rng=rng, jitter_std=0.30)
                seq = retargeter.retarget_bvh_sequence(clip, f_idx, ident, expr, target_yaw_deg=yaw_deg)
            else:
                phen_spec = ANNY_PHENOTYPE_PROFILES[phen_nm]
                skin_rgb = phen_spec["skin_rgb"]
                phen_kw = {
                    k: float(np.clip(v + rng.uniform(-0.08, 0.08), 0.05, 0.95))
                    for k, v in phen_spec["phenotype"].items()
                }
                seq = retargeter.retarget_bvh_sequence(clip, f_idx, phen_kw, target_yaw_deg=yaw_deg)
            tot_body_s += time.perf_counter() - ta

            body_full = seq["verts"]
            body_render = seq["verts_skin"] if use_gnm else seq["verts"]
            j26 = seq["gt_j26"]
            ct = seq["gt_contacts"]
            h_m = float(seq["height_m"])

            if use_gnm:
                b_outer = retargeter.get_garment_binding(g_outer, extra_inflate_m=outfit.extra_inflate_m)
                outer_rest = b_outer.rest_verts_zup
                outer_posed = eval_gnm_garment_binding(b_outer, body_full)
                outer_tris = b_outer.tris
                if g_pants is not None:
                    b_pants = retargeter.get_garment_binding(g_pants, extra_inflate_m=0.010)
                    pants_posed = eval_gnm_garment_binding(b_pants, body_full)
                    pants_tris = b_pants.tris
                else:
                    pants_posed, pants_tris = None, None
            else:
                rest_v = seq["rest_verts"]
                outer_rest = fit_mhclo_to_base_verts(
                    g_outer, rest_v, hm08_to_model=retargeter.hm08_to_anny, extra_inflate_m=outfit.extra_inflate_m
                )
                outer_posed = fit_mhclo_to_base_verts(
                    g_outer, body_full, base_rest_m=rest_v, hm08_to_model=retargeter.hm08_to_anny, extra_inflate_m=outfit.extra_inflate_m
                )
                outer_tris = g_outer.tris.astype(np.int32)
                if g_pants is not None:
                    pants_posed = fit_mhclo_to_base_verts(
                        g_pants, body_full, base_rest_m=rest_v, hm08_to_model=retargeter.hm08_to_anny, extra_inflate_m=0.008
                    )
                    pants_tris = g_pants.tris.astype(np.int32)
                else:
                    pants_posed, pants_tris = None, None

            z_min_g, z_max_g = float(outer_rest[:, 2].min()), float(outer_rest[:, 2].max())
            z_pin_cut = z_min_g + outfit.pin_z_frac * (z_max_g - z_min_g)
            pin_mask = (outer_rest[:, 2] >= z_pin_cut) | (np.abs(outer_rest[:, 0]) > 0.22 * (h_m / 1.72))
            pin_ids = np.nonzero(pin_mask)[0].astype(np.int32)
            free_mask = ~pin_mask

            cmat = ClothMaterial(
                stretch_stiffness=outfit.stretch_stiffness,
                bend_stiffness=outfit.bend_stiffness,
                area_density=outfit.area_density,
                thickness=0.009,
                drag_coeff=outfit.drag_coeff,
                lift_coeff=0.25,
                rayleigh_damping=0.006,
                mu_k=0.45,
                mu_s=0.60,
            )
            cloth_model = build_cloth_model(
                outer_posed[0].astype(np.float32),
                outer_tris,
                material=cmat,
                pinned_mask=pin_mask,
                name=outfit.name,
            )
            cloth_gpu = ChronoClothGPU(
                cloth_model,
                B=1,
                backend=eff_backend,
                gravity=(0.0, 0.0, -9.81),
                floor_z=0.01,
                atmosphere=AtmosphereConfig(enabled=True, elevation_m=0.0, wind_vel=(0.08, 0.05, 0.0)),
                enable_self_collision=False,
                max_rigids=16,
            )

            room_geoms = build_indoor_room_geoms(1, rng)
            mid_xy = np.median(j26[:, 18, :2], axis=0)
            cam_dist = float(rng.uniform(2.25, 3.05))
            cams = make_kinect_dual_cam_pair(
                eye=(float(mid_xy[0] + rng.uniform(-0.18, 0.18)), float(mid_xy[1] - cam_dist), float(rng.uniform(0.92, 1.48))),
                target=(float(mid_xy[0]), float(mid_xy[1]), float(rng.uniform(0.46, 0.56)) * h_m),
                width=width,
                height=height,
            )
            renderer.set_cameras([cams])
            dr = VisualDRConfig.sim2real_default().nominal_batch(1)
            dr[:, 12] = float(rng.uniform(0.88, 1.18))
            dr[:, 13] = 0.010
            dr[:, 14] = 0.0
            dr[:, 15] = 0.05
            dr[:, 16] = 10.0
            renderer.set_visual_dr(dr)
            renderer.set_geoms(room_geoms)

            body_mat = MeshMaterialSpec(albedo=skin_rgb, roughness=0.58, metallic=0.0, seg_id=50, double_sided=True, smooth_normals=True)
            pants_mat = MeshMaterialSpec(albedo=outfit.pants_albedo, roughness=0.86, metallic=0.0, seg_id=101, double_sided=True, smooth_normals=True)
            cloth_mat = MeshMaterialSpec(albedo=outfit.outer_albedo, roughness=0.88, metallic=0.0, seg_id=100, double_sided=True, smooth_normals=True)

            rb0 = build_body_capsules_from_j26(j26[0:1], np.array([h_m], dtype=np.float32))
            cloth_gpu.reset(outer_posed[0:1].copy(), np.zeros_like(outer_posed[0:1]))
            cloth_gpu.set_rigids(rb0)
            cloth_gpu.step(4, dt=1.0 / 60.0, substeps=4, iters=5, update_dynamic_primitives=False)

            seq_gt_c = np.zeros((1, T, 26, 3), dtype=np.float32)
            seq_obs_c = np.zeros((1, T, 26, 3), dtype=np.float32)
            seq_cf = np.zeros((1, T, 26), dtype=np.float32)
            seq_lu = np.zeros((1, T, 26), dtype=np.float32)
            seq_vr = np.zeros((1, T, 26), dtype=np.float32)
            seq_ddz = np.zeros((1, T, 26), dtype=np.float32)
            seq_dbm = np.zeros((1, T, 26), dtype=np.float32)

            for t in range(T):
                rb_t = build_body_capsules_from_j26(j26[t : t + 1], np.array([h_m], dtype=np.float32))
                tc = time.perf_counter()
                st = cloth_gpu.get_state()
                p_cur, v_cur = st["pos"], st["vel"]
                p_ref = outer_posed[t : t + 1]
                p_cur[:, pin_ids, :] = p_ref[:, pin_ids, :]
                v_cur[:, pin_ids, :] = 0.0
                diff_free = p_cur[0, free_mask] - p_ref[0, free_mask]
                dist_free = np.linalg.norm(diff_free, axis=-1, keepdims=True)
                over = dist_free > 0.24
                if np.any(over):
                    p_cur[0, free_mask] = np.where(
                        over, p_ref[0, free_mask] + diff_free * (0.24 / np.maximum(dist_free, 1e-6)), p_cur[0, free_mask]
                    )
                cloth_gpu.reset(p_cur, v_cur)
                cloth_gpu.set_rigids(rb_t)
                cloth_gpu.step(1, dt=1.0 / 30.0, substeps=4, iters=5, update_dynamic_primitives=False)
                tot_cloth_s += time.perf_counter() - tc
                tot_tri_steps += len(outer_tris) * 4

                # Zero-copy GPU 3-layer Z-composite (Chrono V4.2 2-level Morton chunk-AABB + Smooth Phong + enable_mesh=2 overlay!)
                tr = time.perf_counter()
                seed_f = g_idx * 10000 + s_i * 100 + t
                renderer.set_mesh(body_render[t : t + 1], body_tris_render, body_mat)
                renderer.render(frame_seed=seed_f, enable_mesh=1, enable_post=0)

                if pants_posed is not None and pants_tris is not None:
                    renderer.set_mesh(pants_posed[t : t + 1], pants_tris, pants_mat)
                    renderer.render(frame_seed=seed_f, enable_mesh=2, enable_post=0)

                renderer.sync_mesh_from_soft(cloth_gpu, is_cloth=True, mesh_mat=cloth_mat)
                renderer.render(frame_seed=seed_f, enable_mesh=2, enable_post=2)
                rgb0 = renderer.read_rgb_u8()[0, 0]
                seg0 = renderer.read_seg_i32()[0, 0]
                tot_render_s += time.perf_counter() - tr
                tot_frames += 1

                to = time.perf_counter()
                if has_gpu_ps1080:
                    d_mm = renderer.apply_ps1080_depth(
                        ir_reflectance_cloth=outfit.outer_ir_reflectance,
                        ir_reflectance_pants=outfit.pants_ir_reflectance,
                        baseline_m=0.075,
                        near_mode=False,
                        frame_seed=seed_f + 1337,
                    )[0]
                    d_m = d_mm.astype(np.float32) * 0.001
                    m_cl = seg0 == 100
                    vp = 100.0 * float(np.mean(d_mm[m_cl] == 0)) if np.any(m_cl) else 0.0
                else:
                    dep_comp = renderer.read_depth_f32()[0]
                    _, d_m, diag = apply_primesense_ps1080_depth_optics(
                        dep_comp[0],
                        dep_comp[1],
                        seg0,
                        cams[0].fx,
                        cams[0].fy,
                        cams[0].cx,
                        cams[0].cy,
                        ir_reflectance_cloth=outfit.outer_ir_reflectance,
                        ir_reflectance_pants=outfit.pants_ir_reflectance,
                        rng=rng,
                    )
                    vp = diag["cloth_ir_void_pct"]
                tot_optics_s += time.perf_counter() - to
                void_pcts.append(vp)

                tf = time.perf_counter()
                gt_c, ob_c, cf_c, lu_c, vr_c, ddz_c, dbm_c = extract_kinect_obs_features(
                    j26[t : t + 1], [cams[0]], rgb0[None, :, :, :], d_m[None, :, :], seg0[None, :, :], rng
                )
                tot_feat_s += time.perf_counter() - tf
                seq_gt_c[:, t] = gt_c
                seq_obs_c[:, t] = ob_c
                seq_cf[:, t] = cf_c
                seq_lu[:, t] = lu_c
                seq_vr[:, t] = vr_c
                seq_ddz[:, t] = ddz_c
                seq_dbm[:, t] = dbm_c

                if s_i == 0 and t == T // 2:
                    qa_tiles.append(_build_qa_tile(rgb0, d_m, gt_c[0], cams[0], f"{outfit.name} | {phen_nm} ({h_m:.2f}m) | {clip.name[:14]}"))

            cloth_gpu.close()
            all_gt.append(seq_gt_c)
            all_obs.append(seq_obs_c)
            all_cf.append(seq_cf)
            all_lu.append(seq_lu)
            all_vr.append(seq_vr)
            all_ddz.append(seq_ddz)
            all_dbm.append(seq_dbm)
            all_ct.append(ct[None, :, :])
            all_gids.append(g_idx)
            all_bids.append(phen_names.index(phen_nm))
            all_h.append(h_m)
            all_irr.append(outfit.outer_ir_reflectance)
            all_clips.append(clip.name)

        ir_void_stats[outfit.name] = round(float(np.mean(void_pcts)), 1)
        print(
            f"[OPEN-SOURCE ({human_model.upper()}) OUTFIT {g_idx+1}/{len(OPEN_SOURCE_OUTFITS)}] {outfit.name:28s} | "
            f"{seqs_per_outfit}x{T}f | IR_void={ir_void_stats[outfit.name]:4.1f}%",
            flush=True,
        )

    renderer.close()

    gt_all = np.concatenate(all_gt, axis=0).astype(np.float32)
    obs_all = np.concatenate(all_obs, axis=0).astype(np.float32)
    npz_name = "chrono_gnm_synth_v12.npz" if use_gnm else "chrono_open_source_synth_v12.npz"
    npz_path = out_dir / npz_name
    np.savez_compressed(
        npz_path,
        gt_j3=gt_all,
        obs_j3=obs_all,
        obs_conf=np.concatenate(all_cf, axis=0).astype(np.float32),
        obs_luma=np.concatenate(all_lu, axis=0).astype(np.float32),
        obs_vr=np.concatenate(all_vr, axis=0).astype(np.float32),
        obs_depth_dz=np.concatenate(all_ddz, axis=0).astype(np.float32),
        obs_depth_bimod=np.concatenate(all_dbm, axis=0).astype(np.float32),
        gt_contacts=np.concatenate(all_ct, axis=0).astype(np.float32),
        garment_ids=np.asarray(all_gids, dtype=np.int32),
        body_ids=np.asarray(all_bids, dtype=np.int32),
        heights_m=np.asarray(all_h, dtype=np.float32),
        ir_reflectance=np.asarray(all_irr, dtype=np.float32),
        garment_names=np.asarray([o.name for o in OPEN_SOURCE_OUTFITS]),
        body_names=np.asarray(phen_names),
        mocap_clips=np.asarray(all_clips),
    )

    qa_path = out_dir / ("chrono_gnm_synth_qa.png" if use_gnm else "chrono_open_source_synth_qa.png")
    _save_qa_sheet(qa_tiles, qa_path)
    wall_s = time.perf_counter() - t0_all
    metrics = {
        "mode": "open_source",
        "human_model": "Google GNM Body v4 (google/GNM, Apache-2.0, 37105 verts, 88-joint swing-twist rig)" if use_gnm else "naver/anny (Apache-2.0, MakeHuman hm08 CC0)",
        "garments": "MakeHuman-2/MH2_Asset_Repository_CCO (CC0-1.0) + ChronoClothGPU",
        "mocap": "CMU Graphics Lab Mocap Database BVH (una-dinosauria/cmu-mocap)",
        "depth_optics": "PrimeSense PS1080 6-stage dual-cam +7.5cm & 0.00mm 11-bit parity",
        "n_sequences": int(gt_all.shape[0]),
        "seq_len": T,
        "total_frames": int(tot_frames),
        "resolution": f"{width}x{height}",
        "wall_sec": round(wall_s, 2),
        "body_retarget_sec": round(tot_body_s, 2),
        "cloth_gpu_sec": round(tot_cloth_s, 2),
        "render_3layer_2cam_sec": round(tot_render_s, 2),
        "primesense_optics_sec": round(tot_optics_s, 2),
        "feature_extract_sec": round(tot_feat_s, 2),
        "cloth_tri_steps_per_sec": round(tot_tri_steps / max(1e-6, tot_cloth_s), 1),
        "render_fps": round(tot_frames / max(1e-6, tot_render_s), 1),
        "e2e_fps": round(tot_frames / max(1e-6, wall_s), 1),
        "mean_cloth_obs_delta_mm": round(float(np.mean(np.linalg.norm(obs_all - gt_all, axis=-1)) * 1000.0), 1),
        "ir_void_pct_by_garment": ir_void_stats,
        "npz_path": str(npz_path),
        "npz_bytes": int(npz_path.stat().st_size),
        "qa_path": str(qa_path),
    }
    (out_dir / ("chrono_gnm_synth_metrics.json" if use_gnm else "chrono_open_source_synth_metrics.json")).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[DONE OPEN-SOURCE ({human_model.upper()}) CHRONO SYNTH] {json.dumps(metrics)}", flush=True)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Chrono Soft-Body Cloth & Diverse Body-Type Synthetic Kinect RGB-D Generator")
    ap.add_argument("--mode", type=str, default="open_source", choices=["open_source", "procedural"])
    ap.add_argument("--human-model", type=str, default="gnm", choices=["gnm", "anny"])
    ap.add_argument("--chrono-root", type=Path, default=Path(r"c:\Users\Allen\Documents\Random\Chrono"))
    ap.add_argument("--mocap-dir", type=Path, default=Path(r"c:\Users\Allen\Documents\Random\kinect_re\assets\open_source_mocap"))
    ap.add_argument("--clothes-dir", type=Path, default=Path(r"c:\Users\Allen\Documents\Random\kinect_re\assets\open_source_clothes"))
    ap.add_argument("--out-dir", type=Path, default=Path("chrono_cloth_synth_out"))
    ap.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "rocm", "cpu"])
    ap.add_argument("--batch-per-garment", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.mode == "open_source":
        run_open_source_chrono_synthesis(
            chrono_root=args.chrono_root,
            out_dir=args.out_dir,
            mocap_dir=args.mocap_dir,
            clothes_dir=args.clothes_dir,
            human_model=args.human_model,
            backend=args.backend,
            seqs_per_outfit=args.batch_per_garment,
            seq_len=args.seq_len,
            width=args.width,
            height=args.height,
            seed=args.seed,
        )
    else:
        run_chrono_cloth_synthesis(
            chrono_root=args.chrono_root,
            out_dir=args.out_dir,
            backend=args.backend,
            batch_per_garment=args.batch_per_garment,
            seq_len=args.seq_len,
            width=args.width,
            height=args.height,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
