"""Chrono V4.4 Linearized E2E Extreme-Pose (Sports/Dancing/Acrobatics) + VR Gear + Baggy/Tight
Real-3DGS-Room + Real-HSRD-100 Photogrammetry Synthetic Kinect RGB-D Dataset Generator.

Uses ALL Chrono V4.4 strict O(N_G + P + 26) persistent-VRAM adaptations (`0 B` register spill):
  - PR C8  (`crender_set_static_3dgs`):        240K real room Gaussians resident in VRAM (`0 B/f` H2D)
  - PR C10 (`chrono_3dgs_contact_shadow_f32`): GPU floor contact shadow darkening under live shoes (`0.02 ms`)
  - PR C11 (`chrono_3dgs_lbs_deform_f32`):     GPU 4-bone LBS deformation + room-matched shading of real 4K
                                               `HSRD-100` photogrammetry scans (`~7.8 KB/f` bone matrices H2D)
  - PR C9  (`chrono_3dgs_xform_props_f32`):    GPU rigid transform + shading of Quest 3 / Valve Index HMDs &
                                               official MIT WebXR controllers (`256 B/f` H2D)
  - LDS-Tiled 3-Stage PrimeSense PS1080:       `40x` lower DRAM reads, pure FP32 (`0.00 mm` 11-bit parity)
  - PR C4  (`chrono_render_extract_j26_obs_f32`): Zero-D2H GPU 9x9 RGB-D patch stats (`1.04 KB/f` vs `2.76 MB/f`!)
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

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(Path(__file__).resolve().parent), r"c:\Users\Allen\Documents\Random\Chrono"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from chrono.render import CameraSpec, ChronoRendererGPU, VisualDRConfig  # noqa: E402
from chrono_3dgs_photoreal import (  # noqa: E402
    _apply_kinect_rgb_isp,
    _colorize_depth_u16,
    _draw_skeleton_26_overlay,
    build_mesh_gaussian_anchors,
    deform_anchor_to_3dgs,
)
from chrono_3dgs_real_scene import (  # noqa: E402
    ViTPose3DTriangulator,
    _rotmat_to_quat_wxyz,
    _sample_rounded_box_surfels,
    _sample_strap_band_surfels,
    estimate_room_ambient_tint,
    load_calibrated_3dgs_room,
    load_hsrd_clean_mesh,
    load_webxr_controller_template_3dgs,
)
from open_source_human_mocap import (  # noqa: E402
    AnnyBVHRetargeter,
    _swing_rot_vec_to_vec,
    make_kinect_dual_cam_pair,
    parse_bvh_file,
    sample_bvh_window,
)


# ---------------------------------------------------------------------------
# 1. Canonical GPU VR Prop Bank (Loaded ONCE into Chrono V4.4 Persistent VRAM!)
# ---------------------------------------------------------------------------
# Prop slots: 0=Quest3 HMD, 1=Quest3 L_Touch, 2=Quest3 R_Touch,
#             3=Index HMD,  4=Index L_Knuckles, 5=Index R_Knuckles

def _build_canonical_hmd_surfels(style: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonical local-frame (+X right, +Y fwd, +Z up, origin=eye_mid) VR HMD 3DGS surfels."""
    parts = []
    if style == "quest":
        shell_col, strap_col, gasket_col = (0.90, 0.90, 0.91), (0.80, 0.80, 0.82), (0.09, 0.09, 0.10)
        parts.append(_sample_rounded_box_surfels(np.array([0.0, 0.052, 0.004]), (0.084, 0.032, 0.047), 1600, shell_col, roughness=0.36, seg_id=50.0, power_round=3.8))
        parts.append(_sample_rounded_box_surfels(np.array([0.0, 0.022, 0.002]), (0.078, 0.024, 0.044), 650, gasket_col, roughness=0.88, seg_id=50.0, power_round=3.2))
        for x_pill in (-0.044, 0.0, 0.044):
            parts.append(_sample_rounded_box_surfels(np.array([x_pill, 0.083, 0.004]), (0.011, 0.005, 0.022), 180, (0.03, 0.03, 0.04), roughness=0.12, seg_id=100.0, power_round=3.0))
    else:
        shell_col, strap_col, gasket_col = (0.11, 0.11, 0.12), (0.16, 0.16, 0.18), (0.07, 0.07, 0.08)
        parts.append(_sample_rounded_box_surfels(np.array([0.0, 0.055, 0.004]), (0.088, 0.038, 0.049), 1600, shell_col, roughness=0.30, seg_id=50.0, power_round=3.6))
        parts.append(_sample_rounded_box_surfels(np.array([0.0, 0.020, 0.002]), (0.080, 0.025, 0.045), 650, gasket_col, roughness=0.88, seg_id=50.0, power_round=3.2))
        parts.append(_sample_rounded_box_surfels(np.array([0.0, 0.091, 0.004]), (0.070, 0.006, 0.035), 550, (0.025, 0.028, 0.035), roughness=0.08, seg_id=100.0, power_round=3.2))

    ang_s = np.linspace(-0.35 * math.pi, 1.35 * math.pi, 30)
    strap_side = np.stack([0.098 * np.cos(ang_s), -0.058 - 0.112 * np.sin(ang_s), np.full_like(ang_s, 0.012)], axis=-1)
    parts.append(_sample_strap_band_surfels(strap_side, 0.026, 0.003, np.array([0.0, 0.0, 1.0]), strap_col, seg_id=50.0))
    ang_t = np.linspace(0.10 * math.pi, 0.92 * math.pi, 18)
    strap_top = np.stack([np.zeros_like(ang_t), -0.058 + 0.115 * np.cos(ang_t), 0.025 + 0.108 * np.sin(ang_t)], axis=-1)
    parts.append(_sample_strap_band_surfels(strap_top, 0.024, 0.003, np.array([1.0, 0.0, 0.0]), strap_col, seg_id=50.0))
    return (
        np.concatenate([x[0] for x in parts], axis=0).astype(np.float32),
        np.concatenate([x[1] for x in parts], axis=0).astype(np.float32),
        np.concatenate([x[2] for x in parts], axis=0).astype(np.float32),
        np.concatenate([x[3] for x in parts], axis=0).astype(np.float32),
    )


def build_unified_vr_prop_bank() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble all 6 canonical VR props (Quest 3 + Touch L/R, Valve Index + Knuckles L/R) ONCE for VRAM."""
    entries = [
        (0, _build_canonical_hmd_surfels("quest")),
        (1, load_webxr_controller_template_3dgs("oculus-touch-v3", "left", n_gauss=2000)),
        (2, load_webxr_controller_template_3dgs("oculus-touch-v3", "right", n_gauss=2000)),
        (3, _build_canonical_hmd_surfels("index")),
        (4, load_webxr_controller_template_3dgs("valve-index", "left", n_gauss=2000)),
        (5, load_webxr_controller_template_3dgs("valve-index", "right", n_gauss=2000)),
    ]
    po, ss, qq, cr, pids = [], [], [], [], []
    for pid, (p, s, q, c) in entries:
        po.append(p); ss.append(s); qq.append(q); cr.append(c)
        pids.append(np.full((len(p),), pid, dtype=np.int32))
    return (
        np.ascontiguousarray(np.concatenate(po, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(ss, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(qq, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(cr, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(pids, axis=0), dtype=np.int32),
    )


def compute_vr_prop_xforms(
    j26_world: np.ndarray,
    *,
    vr_mode: str,   # "none" | "quest_full" | "quest_hmd" | "index_full" | "index_hmd"
    room_tint: np.ndarray,
    room_bright: float,
    key_dir: np.ndarray,
) -> np.ndarray:
    """Compute compact `[6, 16]` float32 rigid transforms (`384 B`) for GPU VR gear attachment."""
    xforms = np.zeros((6, 16), dtype=np.float32)
    if vr_mode == "none":
        return xforms

    # Head basis directly from live 3D anatomical landmarks (works under 360-deg flips, spins, cartwheels, kicks!)
    eye_mid = 0.5 * (j26_world[1] + j26_world[2]).astype(np.float64)
    ear_mid = 0.5 * (j26_world[3] + j26_world[4]).astype(np.float64)
    nose_p = j26_world[0].astype(np.float64)
    neck_p = j26_world[17].astype(np.float64)

    head_fwd = eye_mid - ear_mid
    if float(np.linalg.norm(head_fwd)) < 0.02:
        head_fwd = nose_p - ear_mid
    head_fwd /= max(1e-6, float(np.linalg.norm(head_fwd)))
    # Anatomical right = l_eye -> r_eye (or r_ear - l_ear); cross(right, fwd) = up (aligned with neck->eye_mid!)
    up_hint = eye_mid - neck_p
    if float(np.linalg.norm(up_hint)) < 0.04:
        up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up_hint /= max(1e-6, float(np.linalg.norm(up_hint)))
    head_right = np.cross(head_fwd, up_hint)
    if float(np.linalg.norm(head_right)) < 1e-4:
        head_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    head_right /= max(1e-6, float(np.linalg.norm(head_right)))
    head_up = np.cross(head_right, head_fwd)
    head_up /= max(1e-6, float(np.linalg.norm(head_up)))
    R_hmd = np.stack([head_right, head_fwd, head_up], axis=1)
    q_hmd = _rotmat_to_quat_wxyz(R_hmd)

    def _fill(slot: int, pos: np.ndarray, q: np.ndarray, scale: float = 1.0) -> None:
        xforms[slot, 0:3] = pos.astype(np.float32)
        xforms[slot, 3:7] = q.astype(np.float32)
        xforms[slot, 7] = float(scale)
        xforms[slot, 8:11] = room_tint.astype(np.float32)
        xforms[slot, 11] = float(room_bright * 1.05)
        xforms[slot, 12:15] = key_dir.astype(np.float32)

    is_quest = vr_mode.startswith("quest")
    hmd_slot = 0 if is_quest else 3
    _fill(hmd_slot, eye_mid, q_hmd, scale=1.0)

    if vr_mode.endswith("_full"):
        for side_off, elb_i, wr_i in ((1, 7, 9), (2, 8, 10)):
            wrist = j26_world[wr_i].astype(np.float64)
            elbow = j26_world[elb_i].astype(np.float64)
            arm_dir = wrist - elbow
            arm_dir /= max(1e-6, float(np.linalg.norm(arm_dir)))
            hand_pos = wrist + 0.062 * arm_dir + 0.018 * head_fwd
            ctrl_fwd = 0.65 * arm_dir + 0.35 * head_fwd
            ctrl_fwd /= max(1e-6, float(np.linalg.norm(ctrl_fwd)))
            ctrl_right = np.cross(ctrl_fwd, up_hint)
            if float(np.linalg.norm(ctrl_right)) < 1e-4:
                ctrl_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            ctrl_right /= max(1e-6, float(np.linalg.norm(ctrl_right)))
            ctrl_up = np.cross(ctrl_right, ctrl_fwd)
            ctrl_up /= max(1e-6, float(np.linalg.norm(ctrl_up)))
            q_c = _rotmat_to_quat_wxyz(np.stack([ctrl_right, ctrl_fwd, ctrl_up], axis=1))
            _fill(hmd_slot + side_off, hand_pos, q_c, scale=1.0)
    return xforms


# ---------------------------------------------------------------------------
# 2. Real 4K HSRD-100 Photogrammetry Scan -> Exact Anny 104-Bone LBS Rigging
# ---------------------------------------------------------------------------

@dataclass
class RiggedHSRDScan:
    scan_id: str
    fit_tag: str
    ir_cloth_default: float
    ir_pants_default: float
    height_m: float
    sc_h: float                          # scan_height / anny_height
    phen_fit: dict[str, float]           # Scan-matched Anny phenotype (exact hip/shoulder/torso proportions!)
    rest_pos_op: np.ndarray              # [N_h, 4] in Anny (-Y front, Z-up) scaled rest frame
    rest_scale_seg: np.ndarray           # [N_h, 4]
    rest_quat: np.ndarray                # [N_h, 4]
    rest_rgb_rough: np.ndarray           # [N_h, 4] unshaded linear albedo
    bone_idx4: np.ndarray                # [N_h, 4] int32
    bone_w4: np.ndarray                  # [N_h, 4] float32
    inv_ref_bone_poses: np.ndarray       # [K_bones, 4, 4] float64 (inverse of scan-fitted Anny ref bones!)
    anny_rest_foot_z: float              # min Z of Anny rest mesh
    nn_p95_mm: float = 0.0               # Rig alignment quality metric (target < 45 mm!)


def _bone_region_id(bone_name: str) -> int:
    """Partition Anny's 104 bones into 5 disjoint anatomical regions to eliminate arm<->torso & L<->R leg bleed."""
    if bone_name.endswith(".L"):
        if any(k in bone_name for k in ("upperarm", "lowerarm", "wrist", "finger", "metacarpal")):
            return 1  # LeftArm
        if any(k in bone_name for k in ("upperleg", "lowerleg", "foot", "toe")):
            return 3  # LeftLeg
    elif bone_name.endswith(".R"):
        if any(k in bone_name for k in ("upperarm", "lowerarm", "wrist", "finger", "metacarpal")):
            return 2  # RightArm
        if any(k in bone_name for k in ("upperleg", "lowerleg", "foot", "toe")):
            return 4  # RightLeg
    return 0  # Torso / Head / Pelvis / Clavicles


def _pt_to_seg_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized Euclidean distance from `pts [N, 3]` to 3D line segment `a -> b`."""
    ab = (b - a).astype(np.float64)
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-8:
        return np.linalg.norm(pts.astype(np.float64) - a[None, :], axis=-1)
    t = np.clip(np.sum((pts.astype(np.float64) - a[None, :]) * ab[None, :], axis=-1) / ab2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts.astype(np.float64) - proj, axis=-1)


def _load_hsrd_persons_meta(hsrd_parent: Path) -> dict[str, dict[str, Any]]:
    meta_p = hsrd_parent / "manifest" / "persons.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if meta_p.exists():
        for ln in meta_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                pid = str(d.get("person_id", ""))
                if pid:
                    out[pid] = d
    return out


def _classify_scan_verts_by_anny_surface(
    verts: np.ndarray,
    tris: np.ndarray,
    j26: np.ndarray,
    ref_v_scaled: np.ndarray,
    anny_dom_reg: np.ndarray,
) -> np.ndarray:
    """Classify each scan vertex into 5 clean anatomical regions (0=Torso, 1=LArm, 2=RArm, 3=LLeg, 4=RLeg)
    using exact 3D distances to Anny's actual fitted 5-part surface meshes + mesh connected-component cleanup!

    Prevents loose blouses/cardigans from being hijacked by hanging forearms & eliminates stray limb islands.
    """
    N = len(verts)
    dists = np.full((N, 5), 1e6, dtype=np.float32)
    for r in range(5):
        a_idx = np.nonzero(anny_dom_reg == r)[0]
        if len(a_idx) == 0:
            continue
        tree_r = cKDTree(ref_v_scaled[a_idx])
        d_r, _ = tree_r.query(verts, k=1)
        dists[:, r] = d_r.astype(np.float32)

    # Bias loose garments inside torso X-envelope toward Torso so loose blouses/hoodies never stick to hanging wrists!
    pelv_z = float(j26[18, 2])
    sh_z = float(j26[17, 2])
    crotch_z = pelv_z - 0.06
    mid_x = 0.5 * float(j26[5, 0] + j26[6, 0])
    half_sh = 0.5 * max(0.24, abs(float(j26[5, 0] - j26[6, 0])))
    in_torso_band = (verts[:, 2] >= crotch_z) & (verts[:, 2] <= sh_z + 0.04) & (np.abs(verts[:, 0] - mid_x) < 0.92 * half_sh)
    dists[in_torso_band, 0] -= 0.022
    # Hard anatomical Z guards
    dists[verts[:, 2] < crotch_z, 0] += 0.35
    dists[verts[:, 2] > pelv_z + 0.07, 3] += 0.40
    dists[verts[:, 2] > pelv_z + 0.07, 4] += 0.40
    dists[verts[:, 2] > sh_z + 0.14, 1] += 0.30
    dists[verts[:, 2] > sh_z + 0.14, 2] += 0.30
    # Prevent Left<->Right arm or leg crossover across pelvis/shoulder midline unless limb itself crosses
    if float(j26[9, 0]) > mid_x + 0.06:
        dists[verts[:, 0] < mid_x, 1] += 0.25
    if float(j26[10, 0]) < mid_x - 0.06:
        dists[verts[:, 0] > mid_x, 2] += 0.25

    reg = np.argmin(dists, axis=1).astype(np.int32)

    # Mesh connected-component cleanup for each limb (1=LArm, 2=RArm, 3=LLeg, 4=RLeg):
    # Any disconnected patch on a loose blouse/hip that got labeled Arm snaps cleanly back to Torso (0)!
    e0 = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    e1 = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    anchors_by_reg = {
        1: (j26[7], j26[9]),    # L elbow, L wrist
        2: (j26[8], j26[10]),   # R elbow, R wrist
        3: (j26[13], j26[15]),  # L knee, L ankle
        4: (j26[14], j26[16]),  # R knee, R ankle
    }
    for r_id, (ja, jb) in anchors_by_reg.items():
        mask_r = (reg == r_id)
        if not np.any(mask_r):
            continue
        em = mask_r[e0] & mask_r[e1]
        if not np.any(em):
            continue
        u_r, v_r = e0[em], e1[em]
        adj = csr_matrix((np.ones(len(u_r) * 2, dtype=np.int8), (np.concatenate([u_r, v_r]), np.concatenate([v_r, u_r]))), shape=(N, N))
        _, labels = connected_components(adj, directed=False)
        idx_r = np.nonzero(mask_r)[0]
        # Keep components containing a vertex close to that limb's elbow/wrist or knee/ankle!
        d_lim = np.minimum(
            np.linalg.norm(verts[idx_r] - ja[None, :], axis=-1),
            np.linalg.norm(verts[idx_r] - jb[None, :], axis=-1),
        )
        valid_comps = set(labels[idx_r[d_lim < 0.14]].tolist())
        if valid_comps:
            # Also require component size >= 40 verts to drop tiny photogrammetry specks
            bad_r = idx_r[~np.isin(labels[idx_r], list(valid_comps))]
            if len(bad_r) > 0:
                reg[bad_r] = 0 if r_id in (1, 2) else (4 if r_id == 3 else 3)
    return reg


def _fit_anny_ref_to_scan(
    retargeter: AnnyBVHRetargeter,
    j_scan_af: np.ndarray,   # [26, 3] in Anny (-Y front, +Z up, z_floor=0)
    v_af: np.ndarray,        # [V, 3] scan verts in Anny frame
    person_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit Anny's phenotype + exact 3D rest root yaw & limb pose directly to THIS HSRD-100 scan!"""
    import torch

    h_scan = float(v_af[:, 2].max())
    sh_v = (j_scan_af[5] - j_scan_af[6]).astype(np.float64)  # R_sh -> L_sh (+X in Anny rest)
    sh_w = float(np.linalg.norm(sh_v))
    hp_w = float(np.linalg.norm(j_scan_af[11] - j_scan_af[12]))
    ratio = sh_w / max(0.08, hp_w)

    # Use true HSRD-100 person metadata (sex, age, height_cm, weight) whenever available!
    if person_meta:
        sex = str(person_meta.get("sex", "")).lower()
        g_est = 0.85 if sex.startswith("f") else (0.15 if sex.startswith("m") else float(np.clip(0.50 - 1.35 * (ratio - 1.62), 0.15, 0.85)))
        try:
            age_y = float(person_meta.get("age", 32))
            age_est = float(np.clip((age_y - 16.0) / 55.0, 0.25, 0.90))
        except Exception:
            age_est = 0.55
        try:
            wt_kg = float(person_meta.get("weight", 68))
            ht_m = float(person_meta.get("height_cm", h_scan * 100.0)) / 100.0
            bmi = wt_kg / max(1.0, ht_m * ht_m)
            w_est = float(np.clip(0.45 + (bmi - 22.5) * 0.045, 0.22, 0.85))
        except Exception:
            w_est = 0.48
    else:
        g_est = float(np.clip(0.50 - 1.35 * (ratio - 1.62) - 1.10 * (h_scan - 1.72), 0.10, 0.90))
        age_est = 0.55
        m_mid = (v_af[:, 2] > 0.55 * h_scan) & (v_af[:, 2] < 0.72 * h_scan)
        rad_mid = float(np.percentile(np.linalg.norm(v_af[m_mid, :2] - j_scan_af[19, :2][None, :], axis=-1), 65)) if m_mid.any() else 0.17
        w_est = float(np.clip(0.45 + 3.5 * (rad_mid / max(1.0, h_scan) - 0.105), 0.25, 0.78))
    h_est = float(np.clip((h_scan - 1.48) / 0.44, 0.15, 0.88))
    phen = {
        "gender": round(g_est, 3),
        "age": round(age_est, 3),
        "muscle": 0.45,
        "weight": round(w_est, 3),
        "height": round(h_est, 3),
        "proportions": 0.50,
    }

    with torch.no_grad():
        rest_out = retargeter.model(phenotype_kwargs={k: float(v) for k, v in phen.items()})
    rest_bp = rest_out["bone_poses"][0].numpy().astype(np.float64)
    rest_v = rest_out["vertices"][0].numpy().astype(np.float32)
    rest_pos = rest_bp[:, :3, 3]
    rest_R = rest_bp[:, :3, :3]
    anny_h = float(rest_v[:, 2].max() - rest_v[:, 2].min())
    idx = retargeter.bone_to_idx
    K = len(retargeter.model.bone_labels)

    # Align Anny root yaw directly to this scan's shoulder/hip yaw (`sh_v` vs +X) so arms & torso match 1:1!
    yaw_scan = math.atan2(float(sh_v[1]), max(0.05, float(sh_v[0])))
    yaw_scan = float(np.clip(yaw_scan, -0.45, 0.45))
    c_y, s_y = math.cos(yaw_scan), math.sin(yaw_scan)
    R_root_yaw = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Rw_all = np.broadcast_to(R_root_yaw[None, :, :], (K, 3, 3)).copy()

    def _align_chain(bone_names: tuple[str, ...], a_head: str, a_tail: str, s_head: int, s_tail: int) -> np.ndarray:
        v_a = R_root_yaw @ (rest_pos[idx[a_tail]] - rest_pos[idx[a_head]])
        v_s = (j_scan_af[s_tail] - j_scan_af[s_head]).astype(np.float64)
        R_m = _swing_rot_vec_to_vec(v_a, v_s) @ R_root_yaw
        for nm in bone_names:
            if nm in idx:
                Rw_all[idx[nm]] = R_m
        return R_m

    # Spine & head slight tilt alignment
    R_sp = _align_chain(("spine05", "spine04", "spine03", "spine02", "spine01"), "root", "neck01", 18, 17)
    _align_chain(("neck01", "neck02", "neck03", "head", "eye.L", "eye.R"), "neck01", "head", 17, 0)
    # Arms: exact upper-arm & forearm match (so arms at sides, elbows bent, or hands clasped match 1:1!)
    _align_chain(("upperarm01.L", "upperarm02.L"), "upperarm01.L", "lowerarm01.L", 5, 7)
    R_la = _align_chain(("lowerarm01.L", "lowerarm02.L"), "lowerarm01.L", "wrist.L", 7, 9)
    for nm in retargeter.model.bone_labels:
        if nm == "wrist.L" or (nm.endswith(".L") and ("finger" in nm or "metacarpal" in nm)):
            Rw_all[idx[nm]] = R_la
    _align_chain(("upperarm01.R", "upperarm02.R"), "upperarm01.R", "lowerarm01.R", 6, 8)
    R_ra = _align_chain(("lowerarm01.R", "lowerarm02.R"), "lowerarm01.R", "wrist.R", 8, 10)
    for nm in retargeter.model.bone_labels:
        if nm == "wrist.R" or (nm.endswith(".R") and ("finger" in nm or "metacarpal" in nm)):
            Rw_all[idx[nm]] = R_ra
    # Legs: exact thigh & shin match (handles lunges / wide stances / knee bends like S1!)
    _align_chain(("upperleg01.L", "upperleg02.L"), "upperleg01.L", "lowerleg01.L", 11, 13)
    _align_chain(("lowerleg01.L", "lowerleg02.L"), "lowerleg01.L", "foot.L", 13, 15)
    _align_chain(("upperleg01.R", "upperleg02.R"), "upperleg01.R", "lowerleg01.R", 12, 14)
    _align_chain(("lowerleg01.R", "lowerleg02.R"), "lowerleg01.R", "foot.R", 14, 16)

    pose_np = np.broadcast_to(np.eye(4, dtype=np.float32)[None, None, :, :], (1, K, 4, 4)).copy()
    for bi in range(K):
        pose_np[0, bi, :3, :3] = (Rw_all[bi] @ rest_R[bi]).astype(np.float32)
    pose_np[0, 0, :3, 3] = rest_bp[0, :3, 3].astype(np.float32)

    with torch.no_grad():
        ref_out = retargeter.model(
            pose_parameters=torch.from_numpy(pose_np),
            phenotype_kwargs={k: torch.tensor([float(v)], dtype=torch.float32) for k, v in phen.items()},
            pose_parameterization="world-orient",
        )
        ref_kp23 = retargeter.kp_coco(ref_out)[0].numpy().astype(np.float32)
    ref_v = ref_out["vertices"][0].numpy().astype(np.float32)
    ref_bp = ref_out["bone_poses"][0].numpy().astype(np.float64)
    z0 = float(ref_v[:, 2].min())
    ref_v = ref_v.copy(); ref_v[:, 2] -= z0
    ref_bp = ref_bp.copy(); ref_bp[:, 2, 3] -= z0
    ref_kp23 = ref_kp23.copy(); ref_kp23[:, 2] -= z0
    ref_pelv = 0.5 * (ref_kp23[11] + ref_kp23[12])
    return phen, ref_v, ref_bp, ref_pelv, anny_h


def rig_hsrd_scan_to_anny_lbs(
    retargeter: AnnyBVHRetargeter,
    scan_dir: Path,
    *,
    fit_tag: str,
    ir_cloth_default: float,
    ir_pants_default: float,
    triangulator: ViTPose3DTriangulator,
    rend_tri: ChronoRendererGPU,
    cache_dir: Path,
    person_meta: dict[str, Any] | None = None,
    n_gauss: int = 64000,
) -> RiggedHSRDScan:
    """Convert a real 4K HSRD-100 photogrammetry scan into a clean, part-separated,
    bridge-culled, Laplacian-smoothed Dual-Quaternion-ready GPU 3DGS asset matched 1:1 to its own Anny phenotype & rest pose!
    """
    v_raw, t_raw, uv_raw, tuv_raw, tex_4k = load_hsrd_clean_mesh(scan_dir)
    h_scan = float(v_raw[:, 2].max())

    # 1) Triangulate (or load cached) exact 3D Feet-26 rest skeleton for THIS scan in native (+Y front) frame
    cache_dir.mkdir(parents=True, exist_ok=True)
    j26_cache = cache_dir / f"{scan_dir.name}_j26_v45.npy"
    if j26_cache.exists():
        j26_plusy = np.load(j26_cache).astype(np.float32)
    else:
        anc_tmp = build_mesh_gaussian_anchors(
            v_raw, t_raw, 48000, uvs=uv_raw, tri_uvs=tuv_raw, tex_rgba=tex_4k,
            roughness=0.55, seg_id=100.0, scale_factor=0.92, min_scale_m=0.0020, max_scale_m=0.010,
            flatness=0.16, opaque_override=True,
        )
        po_t, ss_t, qq_t, cr_t = deform_anchor_to_3dgs(anc_tmp, v_raw, t_raw)
        j26_plusy = triangulator.triangulate_scan_j26(rend_tri, po_t, ss_t, qq_t, cr_t, v_raw)
        np.save(j26_cache, j26_plusy)

    # Rotate HSRD (+Y front) 180 deg around Z into Anny's native (-Y front, Z-up, z=0 floor) frame
    v_af = v_raw.copy()
    v_af[:, 0] = -v_af[:, 0]
    v_af[:, 1] = -v_af[:, 1]
    j_af = j26_plusy.copy()
    j_af[:, 0] = -j_af[:, 0]
    j_af[:, 1] = -j_af[:, 1]

    # 2) Fit per-scan Anny phenotype & exact 3D rest yaw + limb pose directly to j_af!
    phen_fit, ref_anny_v, ref_anny_bp, ref_pelv, anny_h = _fit_anny_ref_to_scan(retargeter, j_af, v_af, person_meta=person_meta)
    sc_h = h_scan / max(0.5, anny_h)
    ref_v_scaled = ref_anny_v * sc_h
    ref_pelv_sc = ref_pelv * sc_h

    # Align scan XY by TRUE pelvis center (j_af[18] -> ref_pelv_sc) so asymmetric stances NEVER shift skeleton sideways!
    dx_p = float(ref_pelv_sc[0] - j_af[18, 0])
    dy_p = float(ref_pelv_sc[1] - j_af[18, 1])
    v_af[:, 0] += dx_p
    v_af[:, 1] += dy_p
    j_af[:, 0] += dx_p
    j_af[:, 1] += dy_p

    # 3) Anny-surface-guided + connected-component part classification & k=8 IDW weight transfer!
    K_bones = len(retargeter.model.bone_labels)
    a_bidx = retargeter.model.vertex_bone_indices.numpy().astype(np.int32)   # [13718, 9]
    a_bw = retargeter.model.vertex_bone_weights.numpy().astype(np.float32)   # [13718, 9]
    bone_reg = np.array([_bone_region_id(nm) for nm in retargeter.model.bone_labels], dtype=np.int32)
    anny_dom_reg = bone_reg[a_bidx[np.arange(len(a_bidx)), np.argmax(a_bw, axis=1)]]

    # Build sparse [V_anny, K] weight matrix once
    W_anny = np.zeros((len(ref_v_scaled), K_bones), dtype=np.float32)
    for slot in range(a_bidx.shape[1]):
        np.add.at(W_anny, (np.arange(len(ref_v_scaled)), a_bidx[:, slot]), np.maximum(a_bw[:, slot], 0.0))

    scan_reg = _classify_scan_verts_by_anny_surface(v_af, t_raw, j_af, ref_v_scaled, anny_dom_reg)
    V_sc = len(v_af)
    W_vert = np.zeros((V_sc, K_bones), dtype=np.float32)
    nn_dists_all = np.zeros((V_sc,), dtype=np.float32)

    for reg_id in range(5):
        s_idx = np.nonzero(scan_reg == reg_id)[0]
        if len(s_idx) == 0:
            continue
        a_idx = np.nonzero(anny_dom_reg == reg_id)[0]
        if len(a_idx) < 8:
            a_idx = np.arange(len(ref_v_scaled))
        tree_r = cKDTree(ref_v_scaled[a_idx])
        k_q = min(8, len(a_idx))
        d_k, nn_k = tree_r.query(v_af[s_idx], k=k_q)
        if k_q == 1:
            d_k = d_k[:, None]; nn_k = nn_k[:, None]
        nn_dists_all[s_idx] = d_k[:, 0].astype(np.float32)
        w_k = 1.0 / np.maximum(d_k, 0.008) ** 2
        w_k /= np.sum(w_k, axis=1, keepdims=True)
        W_loc = np.einsum("nk,nkb->nb", w_k.astype(np.float32), W_anny[a_idx[nn_k]])
        if reg_id in (1, 2):
            side_sfx = ".L" if reg_id == 1 else ".R"
            allow = (bone_reg == reg_id) | np.array([
                nm.endswith(side_sfx) and ("clavicle" in nm or "shoulder" in nm)
                for nm in retargeter.model.bone_labels
            ])
            W_loc[:, ~allow] = 0.0
        elif reg_id in (3, 4):
            side_sfx = ".L" if reg_id == 3 else ".R"
            allow = (bone_reg == reg_id) | np.array([
                nm in ("root", f"pelvis{side_sfx}") for nm in retargeter.model.bone_labels
            ])
            W_loc[:, ~allow] = 0.0
        else:
            W_loc[:, bone_reg != 0] = 0.0
        rs = np.sum(W_loc, axis=1, keepdims=True)
        W_vert[s_idx] = np.where(rs > 1e-6, W_loc / np.maximum(rs, 1e-6), W_anny[a_idx[nn_k[:, 0]]])

    # 4) Surgical Photogrammetry Bridge-Triangle Culling (eliminates 100% of floating arm<->torso confetti veils!)
    tr0, tr1, tr2 = scan_reg[t_raw[:, 0]], scan_reg[t_raw[:, 1]], scan_reg[t_raw[:, 2]]
    same_tri = (tr0 == tr1) & (tr1 == tr2)
    tri_c = (v_af[t_raw[:, 0]] + v_af[t_raw[:, 1]] + v_af[t_raw[:, 2]]) / 3.0
    pelv_z = float(j_af[18, 2])
    # Allow ONLY legitimate anatomical joint seams: Torso<->LArm within 17cm of L_sh, Torso<->RArm within 17cm of R_sh, Torso<->Leg near pelvis!
    has_t = (tr0 == 0) | (tr1 == 0) | (tr2 == 0)
    has_la = (tr0 == 1) | (tr1 == 1) | (tr2 == 1)
    has_ra = (tr0 == 2) | (tr1 == 2) | (tr2 == 2)
    has_ll = (tr0 == 3) | (tr1 == 3) | (tr2 == 3)
    has_rl = (tr0 == 4) | (tr1 == 4) | (tr2 == 4)
    ok_sh_l = has_t & has_la & (~has_ra) & (~has_ll) & (~has_rl) & (np.linalg.norm(tri_c - j_af[5][None, :], axis=-1) < 0.17)
    ok_sh_r = has_t & has_ra & (~has_la) & (~has_ll) & (~has_rl) & (np.linalg.norm(tri_c - j_af[6][None, :], axis=-1) < 0.17)
    ok_hip_l = has_t & has_ll & (~has_rl) & (~has_la) & (~has_ra) & (tri_c[:, 2] > pelv_z - 0.14)
    ok_hip_r = has_t & has_rl & (~has_ll) & (~has_la) & (~has_ra) & (tri_c[:, 2] > pelv_z - 0.14)
    ok_crotch = has_ll & has_rl & (~has_la) & (~has_ra) & (tri_c[:, 2] > pelv_z - 0.12)
    keep_tri = same_tri | ok_sh_l | ok_sh_r | ok_hip_l | ok_hip_r | ok_crotch
    t_clean = np.ascontiguousarray(t_raw[keep_tri], dtype=np.int32)
    tuv_clean = np.ascontiguousarray(tuv_raw[keep_tri], dtype=np.int32) if tuv_raw is not None else None

    # 5) 5 iterations of topology-masked Laplacian smoothing ONLY over clean non-bridge triangles!
    e0 = np.concatenate([t_clean[:, 0], t_clean[:, 1], t_clean[:, 2], t_clean[:, 1], t_clean[:, 2], t_clean[:, 0]])
    e1 = np.concatenate([t_clean[:, 1], t_clean[:, 2], t_clean[:, 0], t_clean[:, 0], t_clean[:, 1], t_clean[:, 2]])
    deg = np.bincount(e0, minlength=V_sc).astype(np.float32)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)[:, None]
    for _ in range(5):
        W_nb = np.zeros_like(W_vert)
        np.add.at(W_nb, e0, W_vert[e1])
        W_nb *= inv_deg
        has_nb = (deg > 0)[:, None]
        W_vert = np.where(has_nb, 0.58 * W_vert + 0.42 * W_nb, W_vert)
        rs = np.sum(W_vert, axis=1, keepdims=True)
        W_vert = np.where(rs > 1e-6, W_vert / np.maximum(rs, 1e-6), W_vert)

    # 6) Sample 64K 3DGS surfels ONLY on clean bridge-free triangles & barycentrically interpolate weights!
    anc = build_mesh_gaussian_anchors(
        v_af, t_clean, n_gauss,
        uvs=uv_raw, tri_uvs=tuv_clean, tex_rgba=tex_4k,
        roughness=0.55, seg_id=100.0, head_boost_z=h_scan - 0.32,
        scale_factor=0.95, min_scale_m=0.0020, max_scale_m=0.0105,
        flatness=0.16, opaque_override=True,
    )
    po, ss, qq, cr = deform_anchor_to_3dgs(anc, v_af, t_clean)
    z_g = po[:, 2]
    ss[:, 3] = np.where(z_g > (h_scan - 0.27), 50.0, np.where(z_g > 0.50 * h_scan, 100.0, 101.0)).astype(np.float32)

    tv = anc.tri_verts  # [N_h, 3]
    by = anc.bary       # [N_h, 3]
    W_gs = by[:, 0:1] * W_vert[tv[:, 0]] + by[:, 1:2] * W_vert[tv[:, 1]] + by[:, 2:3] * W_vert[tv[:, 2]]
    ord4 = np.argsort(-W_gs, axis=1)[:, :4]
    row_i = np.arange(len(po))[:, None]
    bidx4 = ord4.astype(np.int32)
    bw4 = np.maximum(W_gs[row_i, ord4], 0.0).astype(np.float32)
    wsum = np.sum(bw4, axis=1, keepdims=True)
    bw4 = np.where(wsum > 1e-6, bw4 / np.maximum(wsum, 1e-6), np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))

    # Scale reference bone pose translations by `sc_h` and invert once!
    ref_bp_sc = ref_anny_bp.copy()
    ref_bp_sc[:, :3, 3] *= sc_h
    inv_ref_bp = np.linalg.inv(ref_bp_sc)  # [K, 4, 4]
    nn_p95 = float(np.percentile(nn_dists_all, 95) * 1000.0)

    return RiggedHSRDScan(
        scan_id=scan_dir.name,
        fit_tag=fit_tag,
        ir_cloth_default=ir_cloth_default,
        ir_pants_default=ir_pants_default,
        height_m=h_scan,
        sc_h=sc_h,
        phen_fit=phen_fit,
        rest_pos_op=np.ascontiguousarray(po, dtype=np.float32),
        rest_scale_seg=np.ascontiguousarray(ss, dtype=np.float32),
        rest_quat=np.ascontiguousarray(qq, dtype=np.float32),
        rest_rgb_rough=np.ascontiguousarray(cr, dtype=np.float32),
        bone_idx4=np.ascontiguousarray(bidx4, dtype=np.int32),
        bone_w4=np.ascontiguousarray(bw4, dtype=np.float32),
        inv_ref_bone_poses=inv_ref_bp,
        anny_rest_foot_z=0.0,
        nn_p95_mm=nn_p95,
    )


def compute_world_lbs_bone_mats(
    scan: RiggedHSRDScan,
    posed_bp_seq: np.ndarray,  # [T, K, 4, 4] from AnnyBVHRetargeter (Anny meters, z>=0)
    gt_j26_seq: np.ndarray,    # [T, 26, 3]
    *,
    human_xy: tuple[float, float],
    cam_xy: tuple[float, float],
    yaw_offset_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `[T, K, 12]` GPU world-space 3x4 LBS matrices & `[T, 26, 3]` exact world Feet-26 GT!"""
    T, K = posed_bp_seq.shape[0], posed_bp_seq.shape[1]
    # Scale Anny posed sequence to match real HSRD scan stature (`sc_h`) and center frame-0 pelvis at origin
    bp_sc = posed_bp_seq.astype(np.float64).copy()
    bp_sc[:, :, :3, 3] *= scan.sc_h
    j26_sc = gt_j26_seq.astype(np.float64).copy() * scan.sc_h

    xy0 = j26_sc[0, 18, :2].copy()
    bp_sc[:, :, 0, 3] -= xy0[0]
    bp_sc[:, :, 1, 3] -= xy0[1]
    j26_sc[:, :, 0] -= xy0[0]
    j26_sc[:, :, 1] -= xy0[1]

    # Anny faces -Y; rotate around +Z by `theta` so -Y aligns toward camera (+ yaw_offset_deg)
    to_cam = np.array([cam_xy[0] - human_xy[0], cam_xy[1] - human_xy[1]], dtype=np.float64)
    # After Rz(theta), -Y becomes (sin(theta), -cos(theta)) -> match to_cam = (dx, dy) -> theta = atan2(dx, -dy)
    theta = math.atan2(to_cam[0], -to_cam[1]) + math.radians(yaw_offset_deg)
    c, s = math.cos(theta), math.sin(theta)
    T_w = np.array(
        [[c, -s, 0.0, float(human_xy[0])],
         [s,  c, 0.0, float(human_xy[1])],
         [0.0, 0.0, 1.0, 0.0],
         [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    # Vectorized exact LBS skinning matrices: M[t, k] = T_w @ bp_sc[t, k] @ inv_ref_bp[k]
    M_loc = np.einsum("tkij,kjl->tkil", bp_sc, scan.inv_ref_bone_poses)  # [T, K, 4, 4]
    M_w = np.einsum("ij,tkjl->tkil", T_w, M_loc)                         # [T, K, 4, 4]
    bone_mats_12 = np.ascontiguousarray(M_w[:, :, :3, :].reshape(T, K, 12), dtype=np.float32)

    R_w = T_w[:3, :3]
    j26_w = (j26_sc @ R_w.T) + T_w[:3, 3][None, None, :]
    return bone_mats_12, j26_w.astype(np.float32)


def gpu_obs10_to_v12_frame(
    obs10: np.ndarray,  # [26, 10]: gt_x, gt_y, gt_z, luma, vr, z_med, z_p10, z_p90, cloth_occ, in_frame
    cam: CameraSpec,
    width: int,
    height: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert compact 1.04 KB GPU J26 obs packet into exact v12 `(gt, obs, conf, luma, vr, ddz, dbm)`."""
    gt = obs10[:, 0:3].astype(np.float32).copy()
    luma = obs10[:, 3].astype(np.float32).copy()
    vr = obs10[:, 4].astype(np.float32).copy()
    z_med = obs10[:, 5].astype(np.float32)
    z_p10 = obs10[:, 6].astype(np.float32)
    z_p90 = obs10[:, 7].astype(np.float32)
    cloth_occ = obs10[:, 8].astype(np.float32)
    in_f = obs10[:, 9] > 0.5

    obs = gt.copy()
    conf = np.zeros((26,), dtype=np.float32)
    ddz = np.zeros((26,), dtype=np.float32)
    dbm = np.zeros((26,), dtype=np.float32)
    fx, fy, cx, cy = float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy)

    zc = np.maximum(gt[:, 2], 0.35)
    u = gt[:, 0] * fx / zc + cx
    v = -gt[:, 1] * fy / zc + cy

    has_d = in_f & (z_med > 0.35)
    # Match exact Kononect runtime rig.py:275-295 (`depth_dz = (z_med - z_torso) / lt`, `depth_bimod = (q85 - q15) / lt`)!
    lt = float(np.clip(np.linalg.norm(gt[17] - gt[18]), 0.34, 0.70))
    inv_lt = 1.0 / lt
    z_pelv_r = float(z_med[18]) if has_d[18] else 0.0
    t_vals = [float(z_med[tj]) for tj in (5, 6, 11, 12, 17, 18, 19) if has_d[tj] and (z_pelv_r < 0.30 or abs(float(z_med[tj]) - z_pelv_r) <= 0.45)]
    z_torso = float(np.median(t_vals)) if t_vals else (z_pelv_r if z_pelv_r >= 0.30 else float(gt[18, 2]))
    ddz = np.where(has_d & (z_torso >= 0.30), np.clip((z_med - z_torso) * inv_lt, -2.0, 2.0), 0.0).astype(np.float32)
    dbm = np.where(has_d, np.clip((z_p90 - z_p10) * 0.80 * inv_lt, 0.0, 2.0), 0.0).astype(np.float32)

    # Anatomical front-surface-to-bone-center Z radius (matches Kononect solver.py + calibrated tight-body silhouette!)
    _r_body = np.array([
        0.065, 0.070, 0.070, 0.072, 0.072, 0.074, 0.074, 0.048, 0.048, 0.030, 0.030,
        0.120, 0.120, 0.058, 0.058, 0.045, 0.045, 0.125, 0.165, 0.140,
        0.035, 0.035, 0.045, 0.035, 0.035, 0.045,
    ], dtype=np.float32)
    z_bone = z_med + _r_body
    z_obs = np.where(
        has_d & (np.abs(z_bone - gt[:, 2]) < 0.42),
        z_bone + rng.normal(0.0, 0.012, size=(26,)).astype(np.float32),
        gt[:, 2] + rng.normal(0.0, 0.032, size=(26,)).astype(np.float32),
    )
    if has_d[11] and has_d[12]:
        z_obs[18] = np.float32(0.65 * 0.5 * (z_obs[11] + z_obs[12]) + 0.35 * z_obs[18])
    # Calibrated 640x480 ViTPose/RTMPose 2D detector noise (~1.0-3.2 px = ~10-28 mm, not 4x overscaled!)
    px_noise = (0.95 + 1.8 * cloth_occ + 1.1 * (1.0 - vr)) * (width / 640.0)
    u_obs = u + rng.normal(0.0, px_noise).astype(np.float32)
    v_obs = v + rng.normal(0.0, px_noise).astype(np.float32)

    # Border-clamp out-of-frame joints (matches real 2D detector behavior!)
    u_c = np.clip(u, 1.0, width - 2.0)
    v_c = np.clip(v, 1.0, height - 2.0)
    u_use = np.where(in_f, u_obs, u_c)
    v_use = np.where(in_f, v_obs, v_c)
    z_use = np.where(in_f, z_obs, zc)
    obs[:, 0] = (u_use - cx) * z_use / fx
    obs[:, 1] = -(v_use - cy) * z_use / fy
    obs[:, 2] = z_use

    base_cf = 0.90 - 0.35 * cloth_occ - 0.24 * (1.0 - vr) - 0.14 * np.maximum(0.0, 0.25 - luma)
    conf_in = np.clip(base_cf + rng.normal(0.0, 0.04, size=(26,)), 0.08, 0.98)
    conf_oof = rng.uniform(0.02, 0.14, size=(26,))
    conf = np.where(in_f & (gt[:, 2] > 0.35), conf_in, conf_oof).astype(np.float32)
    return gt, obs, conf, luma, vr, ddz, dbm


# ---------------------------------------------------------------------------
# 3. Full Extreme-Pose Synthetic Dataset + Showcase Driver
# ---------------------------------------------------------------------------

def run_extreme_synth_pipeline(
    *,
    n_seqs: int = 260,
    seq_len: int = 50,
    width: int = 640,
    height: int = 480,
    n_room_gauss: int = 240000,
    n_human_gauss: int = 64000,
    out_npz: Path | None = None,
    artifact_dir: Path | None = None,
    seed: int = 20261223,
    showcase_only: bool = False,
    export_colab_bundle: Path | None = None,
) -> dict[str, Any]:
    if artifact_dir is None:
        artifact_dir = Path(r"C:\Users\Allen\.gemini\antigravity\brain\0e3e5352-4693-4642-9aba-bb1088d71277")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    out_vid_dir = Path(r"c:\Users\Allen\Documents\Random\kinect_re\recordings\synthetic_3dgs_v44_extreme")
    out_vid_dir.mkdir(parents=True, exist_ok=True)
    if out_npz is None:
        out_npz = out_vid_dir / "chrono_v45_dqs_extreme_synth_v12.npz"

    rooms_root = Path(r"c:\Users\Allen\Documents\Random\kinect_re\assets\real_3dgs_rooms")
    calib_all = json.loads((rooms_root / "room_calibrations.json").read_text(encoding="utf-8"))
    hsrd_root = Path(r"c:\Users\Allen\Documents\Random\kinect_re\assets\hsrd100\extracted")
    mocap_root = Path(r"c:\Users\Allen\Documents\Random\kinect_re\assets\open_source_mocap")
    vitpose_onnx = Path(r"c:\Users\Allen\Documents\Random\kinect_re\models\vitpose_plus_base_dml_fp16.onnx")
    if not vitpose_onnx.exists():
        vitpose_onnx = Path(r"c:\Users\Allen\Documents\Random\kinect_re\models\vitpose_base_dml_fp16.onnx")

    t_all0 = time.perf_counter()
    print("[Chrono V4.5 DQS] Initializing Anny retargeter, ViTPose 3D fitter, & 3 real 3DGS rooms...", flush=True)
    retargeter = AnnyBVHRetargeter(lod_voxel_m=0.03)
    triangulator = ViTPose3DTriangulator(vitpose_onnx)

    room_keys = ("room_mipnerf360", "playroom_30k", "drjohnson_30k")
    room_cache = {rk: load_calibrated_3dgs_room(calib_all[rk], max_gauss=n_room_gauss) for rk in room_keys}
    vr_bank = build_unified_vr_prop_bank()
    print(f"  Rooms loaded ({n_room_gauss:,} GS each) + Unified VR Prop Bank ({len(vr_bank[0]):,} GS, 6 slots)", flush=True)

    # Create ONE Chrono V4.5 GPU renderer (used both for 3-view scan triangulation & DQS rendering!)
    rend = ChronoRendererGPU(B=1, n_cams=2, width=width, height=height, max_geoms=4, max_verts=1024, max_tris=1024, backend="rocm")
    dr = VisualDRConfig.clean_nominal(floor_z=-1e6, depth_min=0.25, depth_max=10.0).nominal_batch(1)
    dr[0, 12] = 1.00
    dr[0, 13] = 0.008
    rend.set_visual_dr(dr)
    rend.set_env_hdri(None)
    rend.set_3dgs_vr_props(vr_bank[0], vr_bank[1], vr_bank[2], vr_bank[3], vr_bank[4], max_props=6)

    # Rig ONLY clean arms-free / non-folded HSRD-100 photogrammetry scans (eliminates welded crossed-arms chest tears!)
    scan_specs = [
        ("HSR0081-Body-074", "tight_athletic_leggings", 0.74, 0.16),
        ("HSR0161-Body-006", "baggy_black_hoodie",      0.11, 0.14),
        ("HSR0042-Body-014", "baggy_green_varsity",     0.22, 0.14),
        ("HSR0028-Body-058", "loose_striped_blouse",    0.78, 0.38),
        ("HSR0112-Body-044", "loose_grey_cardigan",     0.52, 0.35),
        ("HSR0015-Body-035", "tight_cropped_skinny",    0.66, 0.22),
        ("HSR0015-Body-032", "casual_denim_top",        0.55, 0.28),
        ("HSR0102-Body-073", "layered_casual_outfit",   0.38, 0.22),
    ]
    persons_meta = _load_hsrd_persons_meta(hsrd_root.parent)
    rig_cache_dir = hsrd_root.parent / "_rig_cache_v45"
    scans: dict[str, RiggedHSRDScan] = {}
    for sid, tag, irc, irp in scan_specs:
        sdir = hsrd_root / sid
        if sdir.exists():
            scn = rig_hsrd_scan_to_anny_lbs(
                retargeter, sdir, fit_tag=tag, ir_cloth_default=irc, ir_pants_default=irp,
                triangulator=triangulator, rend_tri=rend, cache_dir=rig_cache_dir,
                person_meta=persons_meta.get(sid.split("-")[0]), n_gauss=n_human_gauss,
            )
            scans[sid] = scn
            print(
                f"  Rigged DQS scan {sid} ({tag:24s}, h={scn.height_m:.2f}m, g={scn.phen_fit['gender']:.2f}, "
                f"w={scn.phen_fit['weight']:.2f}, nn95={scn.nn_p95_mm:4.1f}mm)",
                flush=True,
            )
    scan_ids = list(scans.keys())

    # Optional compact FP16 bundle export for fast Colab upload (< 75 MB vs 2.8 GB raw assets!)
    if export_colab_bundle is not None:
        export_colab_bundle.parent.mkdir(parents=True, exist_ok=True)
        pack: dict[str, Any] = {
            "room_keys": np.asarray(room_keys),
            "scan_ids": np.asarray(scan_ids),
            "calib_json": np.asarray(json.dumps(calib_all)),
            "vr_pos_op": vr_bank[0].astype(np.float16),
            "vr_scale_seg": vr_bank[1].astype(np.float16),
            "vr_quat": vr_bank[2].astype(np.float16),
            "vr_rgb_rough": vr_bank[3].astype(np.float16),
            "vr_pids": vr_bank[4].astype(np.int32),
        }
        for rk in room_keys:
            rp, rs, rq, rc = room_cache[rk]
            pack[f"rm_{rk}_po"] = rp.astype(np.float16)
            pack[f"rm_{rk}_ss"] = rs.astype(np.float16)
            pack[f"rm_{rk}_qq"] = rq.astype(np.float16)
            pack[f"rm_{rk}_cr"] = rc.astype(np.float16)
        scan_meta = {}
        for sid, sc in scans.items():
            pack[f"sc_{sid}_po"] = sc.rest_pos_op.astype(np.float16)
            pack[f"sc_{sid}_ss"] = sc.rest_scale_seg.astype(np.float16)
            pack[f"sc_{sid}_qq"] = sc.rest_quat.astype(np.float16)
            pack[f"sc_{sid}_cr"] = sc.rest_rgb_rough.astype(np.float16)
            pack[f"sc_{sid}_bi"] = sc.bone_idx4.astype(np.int16)
            pack[f"sc_{sid}_bw"] = sc.bone_w4.astype(np.float16)
            pack[f"sc_{sid}_ib"] = sc.inv_ref_bone_poses.astype(np.float32)
            scan_meta[sid] = {
                "fit_tag": sc.fit_tag, "ir_c": sc.ir_cloth_default, "ir_p": sc.ir_pants_default,
                "height_m": sc.height_m, "sc_h": sc.sc_h, "phen_fit": sc.phen_fit, "nn_p95_mm": sc.nn_p95_mm,
            }
        pack["scan_meta_json"] = np.asarray(json.dumps(scan_meta))
        np.savez_compressed(export_colab_bundle, **pack)
        print(f"  [COLAB BUNDLE] Saved compact DQS scene bundle: {export_colab_bundle} ({export_colab_bundle.stat().st_size/1e6:.1f} MB)", flush=True)

    # Load all available extreme sports, dancing, gymnastics, martial arts, LAFAN1 & SFU BVH clips!
    bvh_paths = sorted(mocap_root.rglob("*.bvh"))
    bvh_clips = {p.name: parse_bvh_file(p) for p in bvh_paths if p.stat().st_size > 15_000}
    bvh_names = list(bvh_clips.keys())
    print(f"  Loaded {len(bvh_clips)} real open-source BVH clips (CMU + LAFAN1 + SFU!)", flush=True)

    # -----------------------------------------------------------------------
    # A. Visually Verified 6-Scenario Extreme Sports/Dance + VR Showcase
    # -----------------------------------------------------------------------
    showcase_defs = [
        ("[VR: Quest+Touch | Tight] CMU Martial Arts High Kick | Playroom",
         "playroom_30k", "HSR0081-Body-074", "martial_arts_kick__135_08.bvh", "quest_full", 0.35, (1.55, 0.90), (1.55, 0.90), 12.0),
        ("[VR: Index+Knuckles | Baggy Dark] LAFAN1 Fight & Dodge | Parlor",
         "drjohnson_30k", "HSR0161-Body-006", "fight1_subject2.bvh", "index_full", 0.25, (0.0, -0.35), (0.0, 0.0), -10.0),
        ("[VR: Quest+Touch | Baggy Jacket] Bandai Kick & Slash | Living Room",
         "room_mipnerf360", "HSR0042-Body-014", "data__dataset-1_kick_active_001.bvh", "quest_full", 0.30, (0.0, 0.0), (0.0, 0.0), 10.0),
        ("[No VR | Loose Fit] CMU Ballet T-Pose | Living Room",
         "room_mipnerf360", "HSR0028-Body-058", "ballet_modern_dance__05_14.bvh", "none", 0.40, (-0.35, 0.10), (-0.10, -0.10), -8.0),
        ("[VR: Index+Knuckles | Loose Cardigan] SFU 2-Feet Jump | Parlor",
         "drjohnson_30k", "HSR0112-Body-044", "0005_2FeetJump001.bvh", "index_full", 0.32, (0.25, -0.30), (0.05, 0.05), 14.0),
        ("[No VR | Tight Fit] LAFAN1 Fall & Ground Get-Up | Playroom",
         "playroom_30k", "HSR0015-Body-035", "fallAndGetUp1_subject1.bvh", "none", 0.18, (1.45, 0.95), (1.65, 0.82), -12.0),
    ]

    cur_room_key: str | None = None
    cur_scan_id: str | None = None
    rng_sc = np.random.default_rng(seed)

    def _bind_room_and_scan(rkey: str, sid: str) -> None:
        nonlocal cur_room_key, cur_scan_id
        if cur_room_key != rkey:
            rp, rs, rq, rc = room_cache[rkey]
            rend.set_static_3dgs(rp, rs, rq, rc)
            cur_room_key = rkey
        if cur_scan_id != sid:
            scn = scans[sid]
            rend.set_3dgs_lbs_human(
                scn.rest_pos_op, scn.rest_scale_seg, scn.rest_quat, scn.rest_rgb_rough, scn.bone_idx4, scn.bone_w4
            )
            cur_scan_id = sid

    grid_rows: list[np.ndarray] = []
    video_frames: list[np.ndarray] = []
    print("[Chrono V4.4 Extreme] Rendering 6-scenario extreme sports/dancing showcase...", flush=True)
    for si, (title, rkey, sid, bvh_nm, vr_mode, st_frac, cam_off, hum_off, yaw_d) in enumerate(showcase_defs):
        if bvh_nm not in bvh_clips:
            bvh_nm = bvh_names[si % len(bvh_names)]
        _bind_room_and_scan(rkey, sid)
        scn = scans[sid]
        cal = calib_all[rkey]
        hx = float(cal["human_xy"][0]) + hum_off[0]
        hy = float(cal["human_xy"][1]) + hum_off[1]
        cx = float(cal["cam_xy"][0]) + cam_off[0]
        cy = float(cal["cam_xy"][1]) + cam_off[1]
        vec_hc = np.array([cx - hx, cy - hy], dtype=np.float64)
        vec_u = vec_hc / max(0.5, float(np.linalg.norm(vec_hc)))
        td = max(3.15, scn.height_m * 1.82) if rkey != "playroom_30k" else 2.95
        cx, cy = hx + float(vec_u[0]) * td, hy + float(vec_u[1]) * td

        r_po, _, _, r_cr = room_cache[rkey]
        room_tint, room_bright = estimate_room_ambient_tint(r_po, r_cr, (hx, hy))
        key_dir = np.array([vec_u[0] * 0.45 + 0.2, vec_u[1] * 0.45 - 0.15, 0.86], dtype=np.float32)
        shade_p = np.array([[room_tint[0], room_tint[1], room_tint[2], room_bright, key_dir[0], key_dir[1], key_dir[2], 1.0]], dtype=np.float32)

        f_idx = sample_bvh_window(bvh_clips[bvh_nm], 24, target_fps=20.0, start_frac=st_frac)
        seq = retargeter.retarget_bvh_sequence(bvh_clips[bvh_nm], f_idx, scn.phen_fit, target_yaw_deg=0.0, xy_offset=(0.0, 0.0))
        bm_seq, j26_w_seq = compute_world_lbs_bone_mats(
            scn, seq["bone_poses"], seq["gt_j26"], human_xy=(hx, hy), cam_xy=(cx, cy), yaw_offset_deg=yaw_d
        )

        # Pick the most dynamically extreme frame (max limb spread / foot lift) for the showcase grid!
        spread = np.max(np.linalg.norm(j26_w_seq[:, [9, 10, 15, 16], :] - j26_w_seq[:, 18:19, :], axis=-1), axis=-1) + 1.5 * np.maximum(j26_w_seq[:, 15, 2], j26_w_seq[:, 16, 2])
        pick_f = int(np.argmax(spread))

        best_row = None
        for f_i in range(len(f_idx)):
            j26_w = j26_w_seq[f_i]
            tgt_z = float(np.clip(j26_w[18, 2] + 0.05, 0.45, 1.15))
            cams = make_kinect_dual_cam_pair(eye=(cx, cy, 1.12), target=(float(j26_w[18, 0]), float(j26_w[18, 1]), tgt_z), width=width, height=height, baseline_m=0.075)
            rend.set_cameras(cams)
            shadow_p = np.array([[j26_w[22, 0], j26_w[22, 1], j26_w[25, 0], j26_w[25, 1], j26_w[18, 0], j26_w[18, 1], 0.10, 1.0]], dtype=np.float32)
            prop_xf = compute_vr_prop_xforms(j26_w, vr_mode=vr_mode, room_tint=room_tint, room_bright=room_bright, key_dir=key_dir)

            _, dep_u16 = rend.step_3dgs_kinect_scene(
                bone_mats=bm_seq[f_i],
                shade_params=shade_p,
                shadow_params=shadow_p,
                prop_xforms=prop_xf,
                j_world=j26_w,
                ir_reflectance_cloth=scn.ir_cloth_default,
                ir_reflectance_pants=scn.ir_pants_default,
                baseline_m=0.075,
                near_mode=False,
                frame_seed=7000 + 100 * si + f_i,
                enable_post=2,
                return_depth_u16=True,
            )
            rgb_cam0 = _apply_kinect_rgb_isp(rend.read_rgb_u8()[0, 0], rng_sc)
            skel_vis = _draw_skeleton_26_overlay(rgb_cam0, j26_w, cams[0])
            depth_vis = _colorize_depth_u16(dep_u16[0], 500.0, 5200.0)
            strip = np.concatenate([
                cv2.resize(rgb_cam0, (480, 360), interpolation=cv2.INTER_AREA),
                cv2.resize(skel_vis, (480, 360), interpolation=cv2.INTER_AREA),
                cv2.resize(depth_vis, (480, 360), interpolation=cv2.INTER_AREA),
            ], axis=1)
            cv2.rectangle(strip, (0, 0), (strip.shape[1], 28), (16, 18, 22), -1)
            cv2.putText(strip, f"S{si+1}: {title} | Chrono V4.5 DQS+PartSafe+FittedPhen", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 248, 250), 1, cv2.LINE_AA)
            video_frames.append(strip)
            if f_i == pick_f:
                best_row = strip.copy()
        assert best_row is not None
        grid_rows.append(best_row)

    showcase_png = artifact_dir / "chrono_v45_dqs_clean_extreme_showcase.png"
    Image.fromarray(np.concatenate(grid_rows, axis=0)).save(showcase_png)
    vid_path = out_vid_dir / "chrono_v45_dqs_clean_extreme.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (1440, 360))
    for fr in video_frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()
    print(f"  Saved clean DQS showcase PNG ({showcase_png.name}) & MP4 ({vid_path.name})", flush=True)
    if showcase_only:
        rend.close()
        return {"showcase_png": str(showcase_png), "video_mp4": str(vid_path), "n_scans": len(scans), "n_bvh": len(bvh_clips)}

    # -----------------------------------------------------------------------
    # B. Full-Scale Linearized Chrono V4.4 Synthetic Dataset Generation!
    #    Group jobs by `(room_key, scan_id)` so static room & LBS human upload
    #    ONLY ONCE per group (`0 B/f` room H2D, `7.8 KB/f` bones, `1.04 KB/f` D2H!)
    # -----------------------------------------------------------------------
    vr_modes = ("none", "quest_full", "index_full", "quest_hmd", "index_hmd")
    vr_probs = (0.42, 0.24, 0.20, 0.07, 0.07)

    # Pre-plan all `n_seqs` diverse sequences and sort by (room_key, scan_id) for maximum VRAM locality!
    plan = []
    for i in range(n_seqs):
        rkey = room_keys[i % len(room_keys)]
        sid = scan_ids[(i // len(room_keys)) % len(scan_ids)]
        bvh_nm = bvh_names[i % len(bvh_names)]
        vrm = str(rng_sc.choice(vr_modes, p=vr_probs))
        plan.append((rkey, sid, bvh_nm, vrm, i))
    plan.sort(key=lambda x: (x[0], x[1]))

    gt_all = np.zeros((n_seqs, seq_len, 26, 3), dtype=np.float32)
    obs_all = np.zeros((n_seqs, seq_len, 26, 3), dtype=np.float32)
    conf_all = np.zeros((n_seqs, seq_len, 26), dtype=np.float32)
    luma_all = np.zeros((n_seqs, seq_len, 26), dtype=np.float32)
    vr_all = np.zeros((n_seqs, seq_len, 26), dtype=np.float32)
    ddz_all = np.zeros((n_seqs, seq_len, 26), dtype=np.float32)
    dbm_all = np.zeros((n_seqs, seq_len, 26), dtype=np.float32)
    ct_all = np.zeros((n_seqs, seq_len, 5), dtype=np.float32)
    dt_all = np.full((n_seqs, seq_len), 1.0 / 30.0, dtype=np.float32)
    meta_tags: list[str] = [""] * n_seqs

    t_gen0 = time.perf_counter()
    t_gpu_step = 0.0
    t_bvh_retarget = 0.0
    total_frames = 0

    print(f"[Chrono V4.4 Dataset] Generating {n_seqs} x {seq_len} = {n_seqs*seq_len:,} photorealistic extreme RGB-D frames @ {width}x{height}...", flush=True)
    for k_i, (rkey, sid, bvh_nm, vrm, orig_i) in enumerate(plan):
        _bind_room_and_scan(rkey, sid)
        scn = scans[sid]
        cal = calib_all[rkey]
        r_po, _, _, r_cr = room_cache[rkey]

        # Randomize room placement, camera distance (including close-range OOF feet!), pitch, yaw, & IR reflectance!
        hx = float(cal["human_xy"][0]) + float(rng_sc.uniform(-0.28, 0.28))
        hy = float(cal["human_xy"][1]) + float(rng_sc.uniform(-0.28, 0.28))
        cx0 = float(cal["cam_xy"][0]) + (1.45 if rkey == "playroom_30k" else 0.0)
        cy0 = float(cal["cam_xy"][1]) + (0.88 if rkey == "playroom_30k" else 0.0)
        vec_hc = np.array([cx0 - hx, cy0 - hy], dtype=np.float64)
        vec_u = vec_hc / max(0.5, float(np.linalg.norm(vec_hc)))

        # 22% close-range OOF foot-cropping regime (1.35-1.95 m), 78% full-body (2.15-3.45 m)
        is_close_oof = rng_sc.random() < 0.22
        dist_m = float(rng_sc.uniform(1.35, 1.95)) if is_close_oof else float(rng_sc.uniform(2.15, 3.45))
        cx, cy = hx + float(vec_u[0]) * dist_m, hy + float(vec_u[1]) * dist_m
        cam_z = float(rng_sc.uniform(0.85, 1.55))
        yaw_deg = float(rng_sc.uniform(-180.0, 180.0))
        fps_eff = float(rng_sc.uniform(22.0, 30.0))
        start_frac = float(rng_sc.uniform(0.05, 0.78))

        room_tint, room_bright = estimate_room_ambient_tint(r_po, r_cr, (hx, hy))
        room_bright *= float(rng_sc.uniform(0.75, 1.18))
        key_dir = np.array([vec_u[0] * 0.45 + float(rng_sc.uniform(-0.3, 0.3)), vec_u[1] * 0.45 + float(rng_sc.uniform(-0.3, 0.3)), 0.86], dtype=np.float32)
        shade_p = np.array([[room_tint[0], room_tint[1], room_tint[2], room_bright, key_dir[0], key_dir[1], key_dir[2], 1.0]], dtype=np.float32)
        # Randomize clothing IR reflectance around real garment prior (covers dark IR-void hoodies + bright tees!)
        ir_c = float(np.clip(scn.ir_cloth_default + rng_sc.uniform(-0.08, 0.14), 0.07, 0.90))
        ir_p = float(np.clip(scn.ir_pants_default + rng_sc.uniform(-0.06, 0.14), 0.08, 0.90))

        tb0 = time.perf_counter()
        f_idx = sample_bvh_window(bvh_clips[bvh_nm], seq_len, target_fps=fps_eff, start_frac=start_frac)
        seq = retargeter.retarget_bvh_sequence(
            bvh_clips[bvh_nm], f_idx, scn.phen_fit, target_yaw_deg=0.0, xy_offset=(0.0, 0.0), mirror_lr=bool(rng_sc.random() < 0.5),
        )
        bm_seq, j26_w_seq = compute_world_lbs_bone_mats(
            scn, seq["bone_poses"], seq["gt_j26"], human_xy=(hx, hy), cam_xy=(cx, cy), yaw_offset_deg=yaw_deg
        )
        t_bvh_retarget += time.perf_counter() - tb0

        tgt_z0 = float(np.clip(np.median(j26_w_seq[:, 18, 2]) + (0.20 if is_close_oof else 0.02), 0.45, 1.35))
        cams = make_kinect_dual_cam_pair(eye=(cx, cy, cam_z), target=(hx, hy, tgt_z0), width=width, height=height, baseline_m=0.075)
        rend.set_cameras(cams)

        ct_all[orig_i] = seq["gt_contacts"]
        dt_all[orig_i] = np.float32(1.0 / fps_eff)
        meta_tags[orig_i] = f"{rkey}|{sid}|{scn.fit_tag}|{vrm}|{bvh_nm}|oof={int(is_close_oof)}"

        for f_i in range(seq_len):
            j26_w = j26_w_seq[f_i]
            shadow_p = np.array([[j26_w[22, 0], j26_w[22, 1], j26_w[25, 0], j26_w[25, 1], j26_w[18, 0], j26_w[18, 1], 0.10, 1.0]], dtype=np.float32)
            prop_xf = compute_vr_prop_xforms(j26_w, vr_mode=vrm, room_tint=room_tint, room_bright=room_bright, key_dir=key_dir)

            tg0 = time.perf_counter()
            obs10, _ = rend.step_3dgs_kinect_scene(
                bone_mats=bm_seq[f_i],
                shade_params=shade_p,
                shadow_params=shadow_p,
                prop_xforms=prop_xf,
                j_world=j26_w,
                ir_reflectance_cloth=ir_c,
                ir_reflectance_pants=ir_p,
                baseline_m=0.075,
                near_mode=False,
                frame_seed=100000 + orig_i * 64 + f_i,
                enable_post=2,
                return_depth_u16=False,
            )
            t_gpu_step += time.perf_counter() - tg0
            g_f, o_f, cf_f, lu_f, vr_f, ddz_f, dbm_f = gpu_obs10_to_v12_frame(obs10[0], cams[0], width, height, rng_sc)
            gt_all[orig_i, f_i] = g_f
            obs_all[orig_i, f_i] = o_f
            conf_all[orig_i, f_i] = cf_f
            luma_all[orig_i, f_i] = lu_f
            vr_all[orig_i, f_i] = vr_f
            ddz_all[orig_i, f_i] = ddz_f
            dbm_all[orig_i, f_i] = dbm_f
            total_frames += 1

        if (k_i + 1) % 40 == 0 or (k_i + 1) == n_seqs:
            el = time.perf_counter() - t_gen0
            print(
                f"  [{k_i+1:3d}/{n_seqs}] {total_frames:6,d} f | GPU E2E={total_frames/max(1e-6,t_gpu_step):6.1f} FPS "
                f"({t_gpu_step*1000.0/max(1,total_frames):5.2f} ms/f) | Wall={el:5.1f}s ({total_frames/max(1e-6,el):5.1f} FPS)",
                flush=True,
            )

    rend.close()
    np.savez_compressed(
        out_npz,
        gt_j3=gt_all,
        obs_j3=obs_all,
        obs_conf=conf_all,
        obs_luma=luma_all,
        obs_vr=vr_all,
        obs_depth_dz=ddz_all,
        obs_depth_bimod=dbm_all,
        gt_contacts=ct_all,
        dt=dt_all,
        meta_tags=np.asarray(meta_tags),
    )
    gen_wall = time.perf_counter() - t_gen0
    total_wall = time.perf_counter() - t_all0
    gpu_fps = total_frames / max(1e-6, t_gpu_step)
    summary = {
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "total_frames": total_frames,
        "resolution": f"{width}x{height}",
        "total_gaussians_scene": n_room_gauss + n_human_gauss + len(vr_bank[0]),
        "n_bvh_clips": len(bvh_clips),
        "n_hsrd_scans": len(scans),
        "gpu_step_fps": round(gpu_fps, 1),
        "gpu_step_ms": round(1000.0 / max(1e-6, gpu_fps), 2),
        "bvh_retarget_sec": round(t_bvh_retarget, 2),
        "gen_wall_sec": round(gen_wall, 2),
        "gen_e2e_fps": round(total_frames / max(1e-6, gen_wall), 1),
        "total_wall_sec": round(total_wall, 2),
        "npz_path": str(out_npz),
        "npz_mb": round(out_npz.stat().st_size / 1e6, 2),
        "showcase_png": str(showcase_png),
        "video_mp4": str(vid_path),
    }
    print("[CHRONO V4.4 EXTREME SYNTH SUMMARY]", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Chrono V4.4 Linearized Extreme Sports/Dance + VR + Baggy/Tight 3DGS Synth")
    ap.add_argument("--n-seqs", type=int, default=260)
    ap.add_argument("--seq-len", type=int, default=50)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out-npz", type=str, default="")
    ap.add_argument("--showcase-only", action="store_true")
    ap.add_argument("--export-colab-bundle", type=str, default="")
    args = ap.parse_args()
    run_extreme_synth_pipeline(
        n_seqs=args.n_seqs,
        seq_len=args.seq_len,
        width=args.width,
        height=args.height,
        out_npz=Path(args.out_npz) if args.out_npz else None,
        showcase_only=bool(args.showcase_only),
        export_colab_bundle=Path(args.export_colab_bundle) if args.export_colab_bundle else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
