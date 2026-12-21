"""Biomechanical Human Pose Sanity Checker & Anatomical Repair Engine (`kononect.multikonnect.biomechanics`).

Evaluates whether a 3D 20-joint human skeleton pose is anatomically achievable by a real human body,
rejecting impossible reconstructions (backward-bending knees, hyperextended elbows, impossible torso twists,
bone-length explosions, bilateral L/R collapses, floor penetrations, and unphysical single-frame teleports)
and repairing flagged joints smoothly with C1 bone projection + analytical 2-bone forward-hinge knee IK!

Designed to run in <0.15 ms/frame on CPU so it gates every multi-view triangulation hypothesis in real time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from occlusion_tracker_3d import BONES, NUM_JOINTS, _solve_2bone_knee_ik

# Absolute physiological human bone length envelopes (meters) covering children -> tall adults (1.2m - 2.15m):
# Indexed matching `occlusion_tracker_3d.BONES` (19 bones)
_BONE_ABS_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.14, 0.42),  # 0: pelvis -> spine
    (0.14, 0.42),  # 1: spine -> neck
    (0.08, 0.34),  # 2: neck -> nose
    (0.10, 0.30),  # 3: neck -> l_shoulder
    (0.10, 0.30),  # 4: neck -> r_shoulder
    (0.16, 0.44),  # 5: l_shoulder -> l_elbow
    (0.16, 0.44),  # 6: r_shoulder -> r_elbow
    (0.14, 0.39),  # 7: l_elbow -> l_wrist
    (0.14, 0.39),  # 8: r_elbow -> r_wrist
    (0.05, 0.22),  # 9: pelvis -> l_hip
    (0.05, 0.22),  # 10: pelvis -> r_hip
    (0.24, 0.58),  # 11: l_hip -> l_knee
    (0.24, 0.58),  # 12: r_hip -> r_knee
    (0.22, 0.56),  # 13: l_knee -> l_ankle
    (0.22, 0.56),  # 14: r_knee -> r_ankle
    (0.01, 0.14),  # 15: nose -> l_eye
    (0.01, 0.14),  # 16: nose -> r_eye
    (0.02, 0.18),  # 17: l_eye -> l_ear
    (0.02, 0.18),  # 18: r_eye -> r_ear
)

# Physiological joint velocity ceilings (m/s) used to flag single-frame depth-bleed / swap teleports:
# Generous enough for real fast human kicks/arm swings while blocking 15-45 m/s single-frame teleports!
_MAX_JOINT_SPEED_MS: tuple[float, ...] = (
    7.0, 7.0, 7.0, 7.0, 7.0,       # 0..4 head
    6.5, 6.5,                       # 5..6 shoulders
    9.0, 9.0,                       # 7..8 elbows
    12.5, 12.5,                     # 9..10 wrists (fast swings/waves!)
    6.0, 6.0,                       # 11..12 hips
    9.0, 9.0,                       # 13..14 knees
    11.5, 11.5,                     # 15..16 ankles/feet (fast kicks!)
    6.2, 6.0, 6.2,                  # 17..19 neck, pelvis, spine
)

# Structural body bones checked for anatomical plausibility (exclude tiny 5cm eye/ear face landmarks 15..18)
_STRUCTURAL_BONE_COUNT = 15


def _norm3(v: np.ndarray) -> float:
    return math.sqrt(float(v[0]) * float(v[0]) + float(v[1]) * float(v[1]) + float(v[2]) * float(v[2]))


def _unit3(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = _norm3(v)
    if n < 1e-6:
        return fallback.copy()
    return (v / n).astype(np.float64)


def estimate_body_forward(joints_20: np.ndarray, valid_20: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute right-handed torso frame `(right_u, up_u, fwd_u)` in Kononect World (X right, Y up, Z forward).

    In unmirrored Kononect World when facing the reference camera (-Z):
      l_hip (11) is on +X, r_hip (12) is on -X, up is +Y => cross(up, l_hip - r_hip) = (0,0,-1) = user forward!
    """
    up_def = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    fwd_def = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    right_def = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    v = np.ones(NUM_JOINTS, dtype=bool) if valid_20 is None else valid_20
    up_u = up_def
    if v[17] and v[18]:
        up_u = _unit3(joints_20[17].astype(np.float64) - joints_20[18].astype(np.float64), up_def)

    lr_vecs: list[np.ndarray] = []
    if v[11] and v[12]:
        d_hip = joints_20[11].astype(np.float64) - joints_20[12].astype(np.float64)
        if _norm3(d_hip) > 0.08:
            lr_vecs.append(d_hip / _norm3(d_hip))
    if v[5] and v[6]:
        d_sh = joints_20[5].astype(np.float64) - joints_20[6].astype(np.float64)
        if _norm3(d_sh) > 0.12:
            lr_vecs.append(d_sh / _norm3(d_sh))

    if lr_vecs:
        lr_sum = np.sum(lr_vecs, axis=0)
        right_u = _unit3(lr_sum, right_def)
    else:
        right_u = right_def

    fwd_u = _unit3(np.cross(up_u, right_u), fwd_def)
    right_u = _unit3(np.cross(fwd_u, up_u), right_def)
    return right_u, up_u, fwd_u


@dataclass
class PoseSanityReport:
    """Biomechanical feasibility diagnostic for one 20-joint 3D human skeleton."""

    is_plausible: bool
    plausibility_score: float             # [0..1], 1.0 = fully anatomical human pose
    joint_ok: np.ndarray                  # (20,) bool: True if joint passes all anatomical checks
    joint_penalties: np.ndarray           # (20,) float32: continuous biomechanical penalty (>=0)
    violations: list[str] = field(default_factory=list)


class BiomechanicalSanityChecker:
    """Fast (<0.15 ms) human biomechanical plausibility verifier & anatomical pose repairer."""

    def __init__(
        self,
        bone_rel_tol: float = 0.24,
        max_knee_hyperext_deg: float = 14.0,
        max_knee_flex_deg: float = 160.0,
        max_elbow_flex_deg: float = 165.0,
        max_torso_twist_deg: float = 115.0,
        max_head_fold_deg: float = 105.0,
        min_shoulder_width_m: float = 0.17,
        min_hip_width_m: float = 0.10,
        floor_penetration_tol_m: float = 0.06,
    ) -> None:
        self.bone_rel_tol = float(bone_rel_tol)
        self.max_knee_hyperext_deg = float(max_knee_hyperext_deg)
        self.max_knee_flex_deg = float(max_knee_flex_deg)
        self.max_elbow_flex_deg = float(max_elbow_flex_deg)
        self.max_torso_twist_deg = float(max_torso_twist_deg)
        self.max_head_fold_deg = float(max_head_fold_deg)
        self.min_shoulder_width_m = float(min_shoulder_width_m)
        self.min_hip_width_m = float(min_hip_width_m)
        self.floor_penetration_tol_m = float(floor_penetration_tol_m)

    def check_pose(
        self,
        joints_20: np.ndarray,
        conf_20: np.ndarray | None = None,
        valid_20: np.ndarray | None = None,
        prev_joints_20: np.ndarray | None = None,
        dt: float = 0.033,
        learned_bones: np.ndarray | None = None,
        floor_y: float | None = None,
    ) -> PoseSanityReport:
        """Evaluate whether `joints_20` represents an anatomically achievable human pose."""
        pos = np.asarray(joints_20, dtype=np.float64)
        valid = np.ones(NUM_JOINTS, dtype=bool) if valid_20 is None else np.asarray(valid_20, dtype=bool)
        if conf_20 is not None:
            valid = valid & (np.asarray(conf_20) > 0.08)

        penalties = np.zeros(NUM_JOINTS, dtype=np.float32)
        violations: list[str] = []

        # 1) Structural body bone lengths (exclude tiny 5cm face eye/ear bones 15..18 from false triggers)
        for bi in range(_STRUCTURAL_BONE_COUNT):
            pa, ch, def_len = BONES[bi]
            if not (valid[pa] and valid[ch]):
                continue
            d = _norm3(pos[ch] - pos[pa])
            lo_abs, hi_abs = _BONE_ABS_BOUNDS[bi]
            ref_len = float(learned_bones[bi]) if learned_bones is not None else float(def_len)
            lo_rel = ref_len * (1.0 - self.bone_rel_tol)
            hi_rel = ref_len * (1.0 + self.bone_rel_tol)
            if d < lo_abs or d > hi_abs:
                pen = min(4.0, abs(d - ref_len) / max(ref_len, 0.08) * 2.5)
                penalties[ch] += pen
                violations.append(f"bone_abs[{pa}->{ch}]: {d:.2f}m outside [{lo_abs:.2f},{hi_abs:.2f}]")
            elif d < lo_rel or d > hi_rel:
                pen = min(2.0, (abs(d - ref_len) / max(ref_len, 0.08) - self.bone_rel_tol) * 3.0)
                penalties[ch] += pen
                if pen > 0.55:
                    violations.append(f"bone_rel[{pa}->{ch}]: {d:.2f}m vs ref {ref_len:.2f}m")

        # 2) Torso structural checks (shoulder/hip collapse & impossible >115 deg spine twist)
        right_u, up_u, fwd_u = estimate_body_forward(pos, valid)
        if valid[5] and valid[6]:
            sw = _norm3(pos[5] - pos[6])
            if sw < self.min_shoulder_width_m:
                pen = (self.min_shoulder_width_m - sw) * 12.0
                penalties[5] += pen
                penalties[6] += pen
                violations.append(f"shoulder_collapse: {sw:.2f}m")
        if valid[11] and valid[12]:
            hw = _norm3(pos[11] - pos[12])
            if hw < self.min_hip_width_m:
                pen = (self.min_hip_width_m - hw) * 14.0
                penalties[11] += pen
                penalties[12] += pen
                violations.append(f"hip_collapse: {hw:.2f}m")
        if valid[5] and valid[6] and valid[11] and valid[12]:
            sh_u = _unit3(pos[5] - pos[6], right_u)
            hp_u = _unit3(pos[11] - pos[12], right_u)
            cos_tw = max(-1.0, min(1.0, float(np.dot(sh_u, hp_u))))
            twist_deg = math.degrees(math.acos(cos_tw))
            if twist_deg > self.max_torso_twist_deg:
                pen = (twist_deg - self.max_torso_twist_deg) / 25.0
                penalties[5] += pen
                penalties[6] += pen
                violations.append(f"impossible_torso_twist: {twist_deg:.0f}deg")

        # 3) Head-neck fold check (head cannot fold backward/downward >105 deg past torso axis)
        if valid[0] and valid[17] and valid[18]:
            neck_to_nose = pos[0] - pos[17]
            if _norm3(neck_to_nose) > 0.04:
                head_u = neck_to_nose / _norm3(neck_to_nose)
                cos_h = max(-1.0, min(1.0, float(np.dot(head_u, up_u))))
                fold_deg = math.degrees(math.acos(cos_h))
                if fold_deg > self.max_head_fold_deg:
                    penalties[0] += (fold_deg - self.max_head_fold_deg) / 25.0
                    violations.append(f"head_fold: {fold_deg:.0f}deg")

        # 4) Anatomical Knee Hinge Limits (NO backward knee bending / hyperextension!)
        # For a real human knee, bending pulls the knee FORWARD along `fwd_u` relative to the hip->ankle chord
        # (equivalently, the bend vector `u_thigh - u_shin` points along `+fwd_u`, NEVER `-fwd_u`!).
        for side, hip_j, knee_j, ank_j in (("L", 11, 13, 15), ("R", 12, 14, 16)):
            if not (valid[hip_j] and valid[knee_j] and valid[ank_j]):
                continue
            v_th = pos[knee_j] - pos[hip_j]
            v_sh = pos[ank_j] - pos[knee_j]
            nt, ns = _norm3(v_th), _norm3(v_sh)
            if nt < 0.08 or ns < 0.08:
                continue
            u_th = v_th / nt
            u_sh = v_sh / ns
            # Flexion angle: 0 deg = straight leg (u_th == u_sh), 90 deg = right angle, 150 deg = deep squat
            cos_fl = max(-1.0, min(1.0, float(np.dot(u_th, u_sh))))
            flex_deg = math.degrees(math.acos(cos_fl))
            if flex_deg > self.max_knee_flex_deg:
                penalties[knee_j] += (flex_deg - self.max_knee_flex_deg) / 15.0
                penalties[ank_j] += (flex_deg - self.max_knee_flex_deg) / 20.0
                violations.append(f"knee_overflex_{side}: {flex_deg:.0f}deg")
            elif flex_deg > self.max_knee_hyperext_deg:
                # Check knee bend direction against body forward vector!
                bend_dir = u_th - u_sh
                bn = _norm3(bend_dir)
                if bn > 1e-4:
                    fwd_align = float(np.dot(bend_dir / bn, fwd_u))
                    # Allow side-outward turnout (frog squat/kick) up to ~95 deg from fwd_u,
                    # but REJECT clearly backward knee bending (fwd_align < -0.30)!
                    if fwd_align < -0.30:
                        sev = (-fwd_align - 0.30) * (flex_deg / 30.0) * 2.2
                        penalties[knee_j] += sev
                        penalties[ank_j] += 0.6 * sev
                        violations.append(f"knee_backward_{side}: flex={flex_deg:.0f}deg align={fwd_align:+.2f}")

        # 5) Anatomical Elbow Hinge Limits (reject impossible >165 deg fold / collapse onto shoulder)
        for side, sh_j, el_j, wr_j in (("L", 5, 7, 9), ("R", 6, 8, 10)):
            if not (valid[sh_j] and valid[el_j] and valid[wr_j]):
                continue
            v_ua = pos[el_j] - pos[sh_j]
            v_fa = pos[wr_j] - pos[el_j]
            nu, nf = _norm3(v_ua), _norm3(v_fa)
            if nu < 0.06 or nf < 0.06:
                continue
            cos_el = max(-1.0, min(1.0, float(np.dot(v_ua / nu, v_fa / nf))))
            flex_deg = math.degrees(math.acos(cos_el))
            if flex_deg > self.max_elbow_flex_deg:
                penalties[wr_j] += (flex_deg - self.max_elbow_flex_deg) / 15.0
                violations.append(f"elbow_overflex_{side}: {flex_deg:.0f}deg")

        # 6) Floor penetration check (ankles/knees/hips cannot sink deep below calibrated floor plane!)
        if floor_y is not None:
            min_y = float(floor_y) - self.floor_penetration_tol_m
            for j in (13, 14, 15, 16):
                if valid[j] and pos[j, 1] < min_y:
                    pen = (min_y - float(pos[j, 1])) * 10.0
                    penalties[j] += pen
                    violations.append(f"floor_penetration[j{j}]: y={pos[j,1]:.2f}m < {min_y:.2f}m")

        # 7) Physiological Velocity / Single-Frame Teleport Check
        if prev_joints_20 is not None and dt > 1e-4:
            prev = np.asarray(prev_joints_20, dtype=np.float64)
            dt_eff = max(float(dt), 0.012)
            for j in range(NUM_JOINTS):
                if not valid[j]:
                    continue
                if _norm3(prev[j]) < 0.05:
                    continue
                spd = _norm3(pos[j] - prev[j]) / dt_eff
                lim = _MAX_JOINT_SPEED_MS[j]
                if spd > lim:
                    pen = min(4.0, (spd - lim) / max(lim * 0.4, 1.0))
                    penalties[j] += pen
                    if spd > lim * 1.45:
                        violations.append(f"teleport[j{j}]: {spd:.1f}m/s > {lim:.1f}m/s")

        joint_ok = penalties < 1.25
        # Only structural body joints (not eyes/ears 1..4) gate pose plausibility
        body_ok = joint_ok[[0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]]
        total_pen = float(np.sum(penalties[[0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]]))
        score = float(math.exp(-0.22 * total_pen))
        is_plausible = bool(np.all(body_ok)) and (score >= 0.45)
        return PoseSanityReport(
            is_plausible=is_plausible,
            plausibility_score=score,
            joint_ok=joint_ok,
            joint_penalties=penalties,
            violations=violations,
        )

    def repair_pose(
        self,
        joints_20: np.ndarray,
        conf_20: np.ndarray,
        valid_20: np.ndarray,
        learned_bones: np.ndarray,
        prev_joints_20: np.ndarray | None = None,
        dt: float = 0.033,
        floor_y: float | None = None,
    ) -> tuple[np.ndarray, PoseSanityReport]:
        """Verify biomechanical plausibility and smoothly project impossible joints back to achievable human anatomy."""
        out = np.asarray(joints_20, dtype=np.float32).copy()
        report = self.check_pose(
            out, conf_20=conf_20, valid_20=valid_20, prev_joints_20=prev_joints_20,
            dt=dt, learned_bones=learned_bones, floor_y=floor_y,
        )

        # 1) Smooth physiological velocity clamp BEFORE bone projection (kills single-frame teleport spikes!)
        if prev_joints_20 is not None and dt > 1e-4:
            prev = np.asarray(prev_joints_20, dtype=np.float32)
            dt_eff = min(max(float(dt), 0.012), 0.08)
            for j in range(NUM_JOINTS):
                if not valid_20[j] or _norm3(prev[j]) < 0.05:
                    continue
                diff = out[j] - prev[j]
                step = _norm3(diff)
                max_step = _MAX_JOINT_SPEED_MS[j] * dt_eff
                if step > max_step:
                    # Smooth C1 soft-clamp: cap sudden jump tightly on low-conf/flagged joints, gently on high-conf
                    cap = max_step * (1.0 if not report.joint_ok[j] else 1.25)
                    if step > cap:
                        out[j] = prev[j] + diff * (cap / step)

        # 2) Repair backward-bending knees via exact analytical 2-bone forward-hinge knee IK!
        _, _, fwd_u = estimate_body_forward(out, valid_20)
        for hip_j, knee_j, ank_j, bi_th, bi_sh in ((11, 13, 15, 11, 13), (12, 14, 16, 12, 14)):
            if not (valid_20[hip_j] and valid_20[knee_j] and valid_20[ank_j]):
                continue
            v_th = out[knee_j] - out[hip_j]
            v_sh = out[ank_j] - out[knee_j]
            nt, ns = _norm3(v_th), _norm3(v_sh)
            if nt < 0.06 or ns < 0.06:
                continue
            u_th = v_th / nt
            u_sh = v_sh / ns
            flex_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u_th, u_sh))))))
            bend = u_th - u_sh
            bn = _norm3(bend)
            is_backward = (flex_deg > self.max_knee_hyperext_deg and bn > 1e-4 and float(np.dot(bend / bn, fwd_u)) < -0.25)
            if is_backward:
                ik_knee = _solve_2bone_knee_ik(
                    out[hip_j], out[ank_j], float(learned_bones[bi_th]), float(learned_bones[bi_sh]), fwd_u
                )
                # Blend strongly onto physically valid forward-hinge knee!
                out[knee_j] = 0.20 * out[knee_j] + 0.80 * ik_knee

        # 3) Hierarchical C1 anatomical bone-length projection (eliminates bone stretches without hard threshold pops!)
        for bi, (pa, ch, _) in enumerate(BONES):
            if conf_20[pa] < 0.20:
                continue
            target = float(learned_bones[bi])
            diff = out[ch] - out[pa]
            d = _norm3(diff)
            if d < 1e-5:
                continue
            rel_err = abs(d - target) / max(target, 0.06)
            if conf_20[ch] < 0.45 or not report.joint_ok[ch]:
                blend = 0.90
            elif rel_err > 0.06:
                # Smooth C1 ramp from 0.0 at 6% stretch -> 0.82 at 25% stretch (zero step discontinuity!)
                t = min(1.0, (rel_err - 0.06) / 0.19)
                blend = 0.82 * (t * t * (3.0 - 2.0 * t))
            else:
                blend = 0.0
            if blend > 0.0:
                proj = out[pa] + diff * (target / d)
                out[ch] = (1.0 - blend) * out[ch] + blend * proj

        # 4) Prevent bilateral L/R shoulder & hip collapse (< min width)
        for lj, rj, min_w in ((5, 6, self.min_shoulder_width_m), (11, 12, self.min_hip_width_m)):
            if valid_20[lj] and valid_20[rj]:
                dv = out[lj] - out[rj]
                w_cur = _norm3(dv)
                if 1e-4 < w_cur < min_w:
                    mid = 0.5 * (out[lj] + out[rj])
                    u = dv / w_cur
                    half = 0.5 * min_w
                    out[lj] = mid + u * half
                    out[rj] = mid - u * half

        # 5) Smooth floor plane non-penetration clamp
        if floor_y is not None:
            min_ank_y = float(floor_y) + 0.02
            for aj in (15, 16):
                if out[aj, 1] < min_ank_y:
                    out[aj, 1] = 0.25 * out[aj, 1] + 0.75 * min_ank_y

        # Keep derived torso spine/neck/pelvis strictly consistent after repair
        if valid_20[5] and valid_20[6]:
            out[17] = 0.5 * (out[5] + out[6])
        if valid_20[11] and valid_20[12]:
            out[18] = 0.5 * (out[11] + out[12])
        if valid_20[17] and valid_20[18]:
            out[19] = 0.5 * (out[17] + out[18])

        return out, report
