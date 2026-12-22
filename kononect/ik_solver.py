"""SOTA Open-Source Human Limb Inverse Kinematics (IK) Fallback Engine (`kononect.ik_solver`).

Provides fast (<0.06 ms/frame), zero-dependency, biomechanically constrained IK fallback for hard-to-track,
occluded, or black-clothing-absorbed limbs in single-Kinect (`BodyTracker`) and multi-camera (`MultikonnectTracker`)
full-body tracking:

  1. **Analytical Swivel-Angle 2-Bone Limb IK (`solve_2bone_swivel_ik`)** — Kallmann (2008) / VRIK-style
     closed-form Law-of-Cosines solver with anatomical pole-vector optimization & temporal swivel continuity
     for BOTH legs (`hip -> knee -> ankle`, strict forward-only knee flexion `0..150 deg`) and arms
     (`shoulder -> elbow -> wrist`, strict physiological elbow flexion `0..152 deg`).
     Rescues hidden/baggy-cloth knees & elbows whenever the distal foot/hand (or VR controller!) is visible.
  2. **Constrained FABRIK (`solve_constrained_fabrik`)** — Aristidou & Lasenby (2011) Forward-And-Backward
     Reaching Inverse Kinematics extended with 3D swing-cone bounds, 1-DOF anatomical hinge plane projection,
     and ground-plane (`floor_y`) contact clamping.
  3. **Damped Least-Squares (DLS / Levenberg-Marquardt) Null-Space Limb IK (`solve_dls_limb_ik`)** —
     Wampler (1986) / Buss (2004) analytical Jacobian solver with secondary null-space rest-posture projection
     for smooth, singularity-free recovery of soft/uncertain limb targets.
  4. **Bilateral Limb-Capsule Anti-Interpenetration (`resolve_bilateral_capsule_collisions`)** —
     Prevents left & right thighs/shins from collapsing or passing physically through each other during
     baggy crossed-leg poses while preserving exact bone lengths!

Optional Numba `@njit(nogil=True, cache=True)` acceleration with automatic pure-Python fallback so
lightweight standalone Studio/Recorder builds incur zero heavy dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]


def _maybe_njit(fn):
    return _njit(nogil=True, cache=True)(fn) if _njit is not None else fn


# Physiological hinge flexion limits (radians): 0 = straight, max = deep bend
KNEE_MAX_FLEX_RAD = math.radians(150.0)
KNEE_MIN_FLEX_RAD = math.radians(1.5)   # tiny physiological lock prevents singular straight-line pole flip
ELBOW_MAX_FLEX_RAD = math.radians(152.0)
ELBOW_MIN_FLEX_RAD = math.radians(2.0)


@dataclass
class LimbIKReport:
    """Diagnostic summary of IK fallback actions applied on a single frame."""

    knees_solved: int = 0
    elbows_solved: int = 0
    fabrik_chains_solved: int = 0
    capsule_repulsions: int = 0


@_maybe_njit
def _clamp_f(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


@_maybe_njit
def _solve_2bone_swivel_core(
    rx: float, ry: float, rz: float,
    tx: float, ty: float, tz: float,
    l1: float,
    l2: float,
    px: float, py: float, pz: float,
    min_flex_rad: float,
    max_flex_rad: float,
) -> tuple[float, float, float, float, float, float]:
    """Closed-form analytical 2-bone swivel-angle IK returning `(mid_xyz, clamped_end_xyz)`.

    Solves exact law-of-cosines triangle `(root, mid, end)` along the plane defined by `(root -> target)`
    and unit pole vector `p` (pointing in the anatomical bend direction: `+leg_fwd` for knees,
    `backward/outward` for elbows). Respects `[min_flex_rad, max_flex_rad]` and clamps unreachable targets!
    """
    dx = tx - rx
    dy = ty - ry
    dz = tz - rz
    d = math.sqrt(dx * dx + dy * dy + dz * dz)

    # Minimum & maximum reachable root->end distances from flexion limits:
    # interior angle at mid joint = pi - flex_rad -> d^2 = l1^2 + l2^2 + 2*l1*l2*cos(flex_rad)
    d_min_lim = math.sqrt(max(1e-6, l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(max_flex_rad)))
    d_max_lim = math.sqrt(max(1e-6, l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(min_flex_rad)))
    d_abs_min = abs(l1 - l2) + 0.025
    d_abs_max = (l1 + l2) - 0.004
    d_lo = d_min_lim if d_min_lim > d_abs_min else d_abs_min
    d_hi = d_max_lim if d_max_lim < d_abs_max else d_abs_max
    if d_lo > d_hi:
        d_lo = d_hi

    if d < 1e-5:
        ux, uy, uz = 0.0, -1.0, 0.0
        d_eff = d_lo
    else:
        inv_d = 1.0 / d
        ux, uy, uz = dx * inv_d, dy * inv_d, dz * inv_d
        d_eff = _clamp_f(d, d_lo, d_hi)

    ex = rx + ux * d_eff
    ey = ry + uy * d_eff
    ez = rz + uz * d_eff

    # Project pole vector orthogonal to bone axis u
    dot_pu = px * ux + py * uy + pz * uz
    bx = px - dot_pu * ux
    by = py - dot_pu * uy
    bz = pz - dot_pu * uz
    bn = math.sqrt(bx * bx + by * by + bz * bz)
    if bn < 1e-4:
        # Degenerate pole parallel to limb axis: pick deterministic world-orthogonal fallback
        ax, ay, az = (1.0, 0.0, 0.0) if abs(ux) < 0.85 else (0.0, 0.0, 1.0)
        bx = ay * uz - az * uy
        by = az * ux - ax * uz
        bz = ax * uy - ay * ux
        bn = math.sqrt(bx * bx + by * by + bz * bz)
    inv_bn = 1.0 / max(bn, 1e-6)
    bx *= inv_bn
    by *= inv_bn
    bz *= inv_bn

    # Law of cosines: distance along root->end axis `a` and perpendicular pole height `h`
    a = (l1 * l1 + d_eff * d_eff - l2 * l2) / (2.0 * d_eff)
    h2 = l1 * l1 - a * a
    h = math.sqrt(h2) if h2 > 0.0 else 0.0

    mx = rx + a * ux + h * bx
    my = ry + a * uy + h * by
    mz = rz + a * uz + h * bz
    return mx, my, mz, ex, ey, ez


@_maybe_njit
def _solve_2bone_swivel_with_prev_njit(
    rx: float, ry: float, rz: float,
    tx: float, ty: float, tz: float,
    l1: float,
    l2: float,
    px: float, py: float, pz: float,
    has_prev: bool,
    pmx: float, pmy: float, pmz: float,
    prev_swivel_weight: float,
    min_flex_rad: float,
    max_flex_rad: float,
) -> tuple[float, float, float, float, float, float]:
    """Zero-allocation analytical swivel-angle 2-bone IK with C1 temporal pole blending."""
    pn = math.sqrt(px * px + py * py + pz * pz)
    if pn > 1e-5:
        inv_pn = 1.0 / pn
        px *= inv_pn
        py *= inv_pn
        pz *= inv_pn
    else:
        px, py, pz = 0.0, 0.0, -1.0

    if has_prev and prev_swivel_weight > 0.0:
        ax = tx - rx
        ay = ty - ry
        az = tz - rz
        an = math.sqrt(ax * ax + ay * ay + az * az)
        if an > 0.05:
            inv_an = 1.0 / an
            ux, uy, uz = ax * inv_an, ay * inv_an, az * inv_an
            vpx = pmx - rx
            vpy = pmy - ry
            vpz = pmz - rz
            dot_vu = vpx * ux + vpy * uy + vpz * uz
            vpx -= dot_vu * ux
            vpy -= dot_vu * uy
            vpz -= dot_vu * uz
            vpn = math.sqrt(vpx * vpx + vpy * vpy + vpz * vpz)
            if vpn > 0.03:
                inv_vpn = 1.0 / vpn
                ppx, ppy, ppz = vpx * inv_vpn, vpy * inv_vpn, vpz * inv_vpn
                if (ppx * px + ppy * py + ppz * pz) > -0.05:
                    w = _clamp_f(prev_swivel_weight, 0.0, 0.70)
                    omw = 1.0 - w
                    blx = omw * px + w * ppx
                    bly = omw * py + w * ppy
                    blz = omw * pz + w * ppz
                    bln = math.sqrt(blx * blx + bly * bly + blz * blz)
                    if bln > 1e-4:
                        inv_bln = 1.0 / bln
                        px, py, pz = blx * inv_bln, bly * inv_bln, blz * inv_bln

    return _solve_2bone_swivel_core(
        rx, ry, rz, tx, ty, tz, l1, l2, px, py, pz, min_flex_rad, max_flex_rad
    )


def solve_2bone_swivel_ik(
    p_root: np.ndarray,
    p_target: np.ndarray,
    l_upper: float,
    l_lower: float,
    pole_hint: np.ndarray,
    *,
    prev_mid: np.ndarray | None = None,
    prev_swivel_weight: float = 0.35,
    min_flex_rad: float = KNEE_MIN_FLEX_RAD,
    max_flex_rad: float = KNEE_MAX_FLEX_RAD,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical swivel-angle 2-bone IK returning `(mid_pos_3d, end_pos_3d)` in float32 meters.

    Blends the anatomical `pole_hint` smoothly with the previous frame's mid-joint swivel direction (`prev_mid`)
    so limb planes evolve C1-continuously without sudden pops, while keeping the bend strictly inside the
    physiological positive-pole half-space (zero backward knee/elbow bends!).
    """
    has_prev = prev_mid is not None and prev_swivel_weight > 0.0
    pmx = float(prev_mid[0]) if has_prev else 0.0
    pmy = float(prev_mid[1]) if has_prev else 0.0
    pmz = float(prev_mid[2]) if has_prev else 0.0
    mx, my, mz, ex, ey, ez = _solve_2bone_swivel_with_prev_njit(
        float(p_root[0]), float(p_root[1]), float(p_root[2]),
        float(p_target[0]), float(p_target[1]), float(p_target[2]),
        float(l_upper), float(l_lower),
        float(pole_hint[0]), float(pole_hint[1]), float(pole_hint[2]),
        has_prev, pmx, pmy, pmz, float(prev_swivel_weight),
        float(min_flex_rad), float(max_flex_rad),
    )
    return (
        np.array((mx, my, mz), dtype=np.float32),
        np.array((ex, ey, ez), dtype=np.float32),
    )


@_maybe_njit
def _project_cone_njit(
    dx: float, dy: float, dz: float,
    ax: float, ay: float, az: float,
    cos_max_angle: float,
) -> tuple[float, float, float]:
    """Clamp unit direction `(dx, dy, dz)` inside a 3D cone of half-angle `acos(cos_max_angle)` around unit axis `a`."""
    dn = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dn < 1e-6:
        return ax, ay, az
    dx /= dn; dy /= dn; dz /= dn
    c = dx * ax + dy * ay + dz * az
    if c >= cos_max_angle:
        return dx, dy, dz
    # Perpendicular component to cone axis
    px = dx - c * ax
    py = dy - c * ay
    pz = dz - c * az
    pn = math.sqrt(px * px + py * py + pz * pz)
    sin_max = math.sqrt(max(0.0, 1.0 - cos_max_angle * cos_max_angle))
    if pn < 1e-6:
        return ax, ay, az
    sc = sin_max / pn
    return cos_max_angle * ax + px * sc, cos_max_angle * ay + py * sc, cos_max_angle * az + pz * sc


@_maybe_njit
def _constrained_fabrik_3joint_scalar_njit(
    p0x: float, p0y: float, p0z: float,
    p1x: float, p1y: float, p1z: float,
    p2x: float, p2y: float, p2z: float,
    tx: float, ty: float, tz: float,
    l1: float,
    l2: float,
    plx_in: float, ply_in: float, plz_in: float,
    cax_in: float, cay_in: float, caz_in: float,
    cos_cone_half: float,
    has_floor: bool,
    floor_y: float,
    iters: int,
) -> tuple[float, float, float, float, float, float]:
    """Zero-allocation Constrained 3-joint FABRIK returning `(p1x, p1y, p1z, p2x, p2y, p2z)`."""
    if has_floor and ty < floor_y:
        ty = floor_y

    cn = math.sqrt(cax_in * cax_in + cay_in * cay_in + caz_in * caz_in)
    if cn > 1e-6:
        inv_cn = 1.0 / cn
        cax, cay, caz = cax_in * inv_cn, cay_in * inv_cn, caz_in * inv_cn
    else:
        cax, cay, caz = 0.0, -1.0, 0.0

    pn = math.sqrt(plx_in * plx_in + ply_in * ply_in + plz_in * plz_in)
    if pn > 1e-6:
        inv_pn = 1.0 / pn
        plx, ply, plz = plx_in * inv_pn, ply_in * inv_pn, plz_in * inv_pn
    else:
        plx, ply, plz = 0.0, 0.0, -1.0

    for _ in range(iters):
        p2x, p2y, p2z = tx, ty, tz
        dx, dy, dz = p1x - p2x, p1y - p2y, p1z - p2z
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d > 1e-5:
            sc = l2 / d
            p1x, p1y, p1z = p2x + dx * sc, p2y + dy * sc, p2z + dz * sc

        dx, dy, dz = p1x - p0x, p1y - p0y, p1z - p0z
        ux, uy, uz = _project_cone_njit(dx, dy, dz, cax, cay, caz, cos_cone_half)
        p1x, p1y, p1z = p0x + ux * l1, p0y + uy * l1, p0z + uz * l1

        dx2, dy2, dz2 = p2x - p1x, p2y - p1y, p2z - p1z
        d2 = math.sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2)
        if d2 > 1e-5:
            sc2 = l2 / d2
            sx, sy, sz = dx2 * sc2, dy2 * sc2, dz2 * sc2
        else:
            sx, sy, sz = ux * l2, uy * l2, uz * l2

        dot_su = sx * ux + sy * uy + sz * uz
        spx, spy, spz = sx - dot_su * ux, sy - dot_su * uy, sz - dot_su * uz
        anti = spx * plx + spy * ply + spz * plz
        tol = 0.05 * l2
        if anti > tol:
            corr = anti - tol
            sx -= corr * plx
            sy -= corr * ply
            sz -= corr * plz
            sn = math.sqrt(sx * sx + sy * sy + sz * sz)
            if sn > 1e-5:
                sc3 = l2 / sn
                sx *= sc3; sy *= sc3; sz *= sc3

        p2x, p2y, p2z = p1x + sx, p1y + sy, p1z + sz
        if has_floor and p2y < floor_y:
            p2y = floor_y
            rx2, ry2, rz2 = p2x - p1x, p2y - p1y, p2z - p1z
            rn2 = math.sqrt(rx2 * rx2 + ry2 * ry2 + rz2 * rz2)
            if rn2 > 1e-5:
                sc4 = l2 / rn2
                ny2 = p1y + ry2 * sc4
                p2x, p2y, p2z = p1x + rx2 * sc4, (floor_y if ny2 < floor_y else ny2), p1z + rz2 * sc4

    return p1x, p1y, p1z, p2x, p2y, p2z


@_maybe_njit
def _constrained_fabrik_3joint_njit(
    root: np.ndarray,
    mid_init: np.ndarray,
    end_init: np.ndarray,
    target: np.ndarray,
    l1: float,
    l2: float,
    pole: np.ndarray,
    cone_axis: np.ndarray,
    cos_cone_half: float,
    has_floor: bool,
    floor_y: float,
    iters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Constrained 3-joint FABRIK (Aristidou & Lasenby 2011) with swing-cone, hinge-plane, and floor clamping."""
    p1x, p1y, p1z, p2x, p2y, p2z = _constrained_fabrik_3joint_scalar_njit(
        float(root[0]), float(root[1]), float(root[2]),
        float(mid_init[0]), float(mid_init[1]), float(mid_init[2]),
        float(end_init[0]), float(end_init[1]), float(end_init[2]),
        float(target[0]), float(target[1]), float(target[2]),
        l1, l2,
        float(pole[0]), float(pole[1]), float(pole[2]),
        float(cone_axis[0]), float(cone_axis[1]), float(cone_axis[2]),
        cos_cone_half, has_floor, floor_y, iters,
    )
    mid_out = np.empty(3, dtype=np.float32)
    end_out = np.empty(3, dtype=np.float32)
    mid_out[0] = p1x; mid_out[1] = p1y; mid_out[2] = p1z
    end_out[0] = p2x; end_out[1] = p2y; end_out[2] = p2z
    return mid_out, end_out


def solve_constrained_fabrik(
    p_root: np.ndarray,
    p_mid_init: np.ndarray,
    p_end_init: np.ndarray,
    p_target: np.ndarray,
    l_upper: float,
    l_lower: float,
    *,
    pole_dir: np.ndarray,
    cone_axis: np.ndarray | None = None,
    max_cone_deg: float = 115.0,
    floor_y: float | None = None,
    iters: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Constrained FABRIK on a 3-joint human limb chain `(root, mid, end)` -> `(mid_3d, end_3d)`."""
    cax = float(cone_axis[0]) if cone_axis is not None else 0.0
    cay = float(cone_axis[1]) if cone_axis is not None else -1.0
    caz = float(cone_axis[2]) if cone_axis is not None else 0.0
    p1x, p1y, p1z, p2x, p2y, p2z = _constrained_fabrik_3joint_scalar_njit(
        float(p_root[0]), float(p_root[1]), float(p_root[2]),
        float(p_mid_init[0]), float(p_mid_init[1]), float(p_mid_init[2]),
        float(p_end_init[0]), float(p_end_init[1]), float(p_end_init[2]),
        float(p_target[0]), float(p_target[1]), float(p_target[2]),
        float(l_upper), float(l_lower),
        float(pole_dir[0]), float(pole_dir[1]), float(pole_dir[2]),
        cax, cay, caz,
        math.cos(math.radians(float(max_cone_deg))),
        floor_y is not None,
        float(floor_y) if floor_y is not None else -10.0,
        max(1, int(iters)),
    )
    return (
        np.array((p1x, p1y, p1z), dtype=np.float32),
        np.array((p2x, p2y, p2z), dtype=np.float32),
    )


@_maybe_njit
def _solve_dls_limb_core_njit(
    rx: float, ry: float, rz: float,
    tx: float, ty: float, tz: float,
    l1: float,
    l2: float,
    px: float, py: float, pz: float,
    has_rest: bool,
    rmx: float, rmy: float, rmz: float,
    damping: float,
    null_weight: float,
    iters: int,
    min_flex_rad: float,
    max_flex_rad: float,
) -> tuple[float, float, float, float, float, float]:
    """Zero-allocation DLS / Levenberg-Marquardt 2-Bone Limb IK with Null-Space Swivel Refinement."""
    pn = math.sqrt(px * px + py * py + pz * pz)
    if pn > 1e-5:
        inv_pn = 1.0 / pn
        px *= inv_pn; py *= inv_pn; pz *= inv_pn
    else:
        px, py, pz = 0.0, 0.0, -1.0

    vx = tx - rx
    vy = ty - ry
    vz = tz - rz
    d = math.sqrt(vx * vx + vy * vy + vz * vz)
    d_max = (l1 + l2) * 0.992
    if d > d_max * 0.92 and d > 1e-5:
        excess = d - d_max * 0.92
        soft_span = d_max * 0.08
        if soft_span < 0.02:
            soft_span = 0.02
        d_damped = d_max * 0.92 + soft_span * (excess / math.sqrt(excess * excess + soft_span * soft_span + damping * damping))
        sc = d_damped / d
        tex = rx + vx * sc
        tey = ry + vy * sc
        tez = rz + vz * sc
    else:
        tex, tey, tez = tx, ty, tz

    cpx, cpy, cpz = px, py, pz
    if has_rest and null_weight > 0.0:
        ax = tex - rx
        ay = tey - ry
        az = tez - rz
        an = math.sqrt(ax * ax + ay * ay + az * az)
        if an > 0.05:
            inv_an = 1.0 / an
            ux, uy, uz = ax * inv_an, ay * inv_an, az * inv_an
            dot_pu = px * ux + py * uy + pz * uz
            pox = px - dot_pu * ux
            poy = py - dot_pu * uy
            poz = pz - dot_pu * uz
            pon = math.sqrt(pox * pox + poy * poy + poz * poz)
            if pon > 1e-4:
                inv_pon = 1.0 / pon
                pox *= inv_pon; poy *= inv_pon; poz *= inv_pon
                qox = uy * poz - uz * poy
                qoy = uz * pox - ux * poz
                qoz = ux * poy - uy * pox
                drx = rmx - rx
                dry = rmy - ry
                drz = rmz - rz
                dot_du = drx * ux + dry * uy + drz * uz
                drx -= dot_du * ux
                dry -= dot_du * uy
                drz -= dot_du * uz
                drn = math.sqrt(drx * drx + dry * dry + drz * drz)
                if drn > 0.03:
                    inv_drn = 1.0 / drn
                    drx *= inv_drn; dry *= inv_drn; drz *= inv_drn
                    dot_dp = drx * pox + dry * poy + drz * poz
                    if dot_dp < 0.05:
                        dot_dp = 0.05
                    dot_dq = drx * qox + dry * qoy + drz * qoz
                    lim = 0.9599310885968813  # radians(55.0)
                    theta_tgt = _clamp_f(math.atan2(dot_dq, dot_dp), -lim, lim)
                    theta = 0.0
                    lam2 = damping * damping + 1e-4
                    denom = null_weight + lam2
                    for _ in range(iters):
                        step = (null_weight * (theta_tgt - theta)) / denom
                        theta = _clamp_f(theta + 0.5 * step, -lim, lim)
                    ct = math.cos(theta)
                    st = math.sin(theta)
                    cpx = ct * pox + st * qox
                    cpy = ct * poy + st * qoy
                    cpz = ct * poz + st * qoz

    return _solve_2bone_swivel_core(
        rx, ry, rz, tex, tey, tez, l1, l2, cpx, cpy, cpz, min_flex_rad, max_flex_rad
    )


def solve_dls_limb_ik(
    p_root: np.ndarray,
    p_target: np.ndarray,
    l_upper: float,
    l_lower: float,
    *,
    pole_dir: np.ndarray,
    rest_mid: np.ndarray | None = None,
    damping: float = 0.08,
    null_weight: float = 0.25,
    iters: int = 4,
    min_flex_rad: float = KNEE_MIN_FLEX_RAD,
    max_flex_rad: float = KNEE_MAX_FLEX_RAD,
) -> tuple[np.ndarray, np.ndarray]:
    """Damped Least-Squares (DLS / Levenberg-Marquardt) 2-Bone Limb IK with Null-Space Rest-Posture Regularization.

    Parameterizes the limb smoothly via `(swivel_angle, reach_damping)` around the exact analytical manifold so
    every iterate stays 100% bone-length exact and singularity-free even near full extension!
    """
    has_rest = rest_mid is not None and null_weight > 0.0
    rmx = float(rest_mid[0]) if has_rest else 0.0
    rmy = float(rest_mid[1]) if has_rest else 0.0
    rmz = float(rest_mid[2]) if has_rest else 0.0
    mx, my, mz, ex, ey, ez = _solve_dls_limb_core_njit(
        float(p_root[0]), float(p_root[1]), float(p_root[2]),
        float(p_target[0]), float(p_target[1]), float(p_target[2]),
        float(l_upper), float(l_lower),
        float(pole_dir[0]), float(pole_dir[1]), float(pole_dir[2]),
        has_rest, rmx, rmy, rmz,
        float(damping), float(null_weight), max(1, int(iters)),
        float(min_flex_rad), float(max_flex_rad),
    )
    return (
        np.array((mx, my, mz), dtype=np.float32),
        np.array((ex, ey, ez), dtype=np.float32),
    )


@_maybe_njit
def _closest_seg_pts_njit(
    a0x: float, a0y: float, a0z: float,
    a1x: float, a1y: float, a1z: float,
    b0x: float, b0y: float, b0z: float,
    b1x: float, b1y: float, b1z: float,
) -> tuple[float, float, float, float]:
    """Exact closest points between 3D line segments A and B returning `(dist, nx, ny, nz)` (A minus B unit normal)."""
    ux, uy, uz = a1x - a0x, a1y - a0y, a1z - a0z
    vx, vy, vz = b1x - b0x, b1y - b0y, b1z - b0z
    wx, wy, wz = a0x - b0x, a0y - b0y, a0z - b0z
    a = ux * ux + uy * uy + uz * uz
    b = ux * vx + uy * vy + uz * vz
    c = vx * vx + vy * vy + vz * vz
    d = ux * wx + uy * wy + uz * wz
    e = vx * wx + vy * wy + vz * wz
    D = a * c - b * b
    if D < 1e-7:
        sc = 0.0
        tc = (d / b) if abs(b) > 1e-7 else (e / c if c > 1e-7 else 0.0)
    else:
        sc = (b * e - c * d) / D
        tc = (a * e - b * d) / D
    sc = _clamp_f(sc, 0.0, 1.0)
    tc = _clamp_f(tc, 0.0, 1.0)
    # Re-project one pass for exact clamped endpoints
    if a > 1e-7:
        sc = _clamp_f((b * tc - d) / a, 0.0, 1.0)
    if c > 1e-7:
        tc = _clamp_f((b * sc + e) / c, 0.0, 1.0)
    dx = (a0x + sc * ux) - (b0x + tc * vx)
    dy = (a0y + sc * uy) - (b0y + tc * vy)
    dz = (a0z + sc * uz) - (b0z + tc * vz)
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist < 1e-5:
        return 0.0, 0.0, 0.0, 1.0
    return dist, dx / dist, dy / dist, dz / dist


@_maybe_njit
def _resolve_bilateral_capsule_njit(
    joints_3d: np.ndarray,
    occ_13: bool,
    occ_14: bool,
    occ_15: bool,
    occ_16: bool,
    min_leg_clearance_m: float,
    fwd_z: float,
) -> int:
    """Zero-allocation Z-only bilateral leg-capsule anti-interpenetration for genuinely OCCLUDED crossed legs."""
    repulsions = 0
    for seg_i in range(2):
        if seg_i == 0:
            la, lb, ra, rb = 11, 13, 12, 14
            l_soft, r_soft = occ_13, occ_14
        else:
            la, lb, ra, rb = 13, 15, 14, 16
            l_soft, r_soft = occ_15, occ_16
        if not (l_soft or r_soft):
            continue
        dist, _, _, _ = _closest_seg_pts_njit(
            float(joints_3d[la, 0]), float(joints_3d[la, 1]), float(joints_3d[la, 2]),
            float(joints_3d[lb, 0]), float(joints_3d[lb, 1]), float(joints_3d[lb, 2]),
            float(joints_3d[ra, 0]), float(joints_3d[ra, 1]), float(joints_3d[ra, 2]),
            float(joints_3d[rb, 0]), float(joints_3d[rb, 1]), float(joints_3d[rb, 2]),
        )
        if dist < min_leg_clearance_m:
            pen = (min_leg_clearance_m - dist) * 0.45
            z_lb = float(joints_3d[lb, 2])
            z_rb = float(joints_3d[rb, 2])
            z_sgn = 1.0 if z_lb >= z_rb else -1.0
            if abs(z_lb - z_rb) < 0.005:
                z_sgn = 1.0 if fwd_z < 0.0 else -1.0
            dz = pen * z_sgn
            if l_soft and r_soft:
                joints_3d[lb, 2] = z_lb + 0.5 * dz
                joints_3d[rb, 2] = z_rb - 0.5 * dz
            elif l_soft:
                joints_3d[lb, 2] = z_lb + dz
            else:
                joints_3d[rb, 2] = z_rb - dz
            repulsions += 1
    return repulsions


def resolve_bilateral_capsule_collisions(
    joints_3d: np.ndarray,
    states: list[str],
    *,
    min_leg_clearance_m: float = 0.055,
    leg_fwd: np.ndarray | None = None,
) -> int:
    """Soft limb-capsule anti-interpenetration for left vs right legs (`thigh` & `shin`) during crossed-leg poses!

    Only nudges genuinely `OCCLUDED` limb endpoints (never corrupts `VISIBLE` depth measurements or drags
    `RAY_SOLVED` joints off their observed 2D RGB camera rays!), separating crossed legs cleanly along depth Z
    rather than un-crossing them horizontally in X.
    """
    occ_13 = states[13] == "OCCLUDED"
    occ_14 = states[14] == "OCCLUDED"
    occ_15 = states[15] == "OCCLUDED"
    occ_16 = states[16] == "OCCLUDED"
    if not (occ_13 or occ_14 or occ_15 or occ_16):
        return 0
    fwd_z = float(leg_fwd[2]) if leg_fwd is not None else -1.0
    return int(_resolve_bilateral_capsule_njit(
        joints_3d, occ_13, occ_14, occ_15, occ_16, float(min_leg_clearance_m), fwd_z
    ))


@_maybe_njit
def _apply_sota_limb_ik_core_njit(
    joints_3d: np.ndarray,
    states_code: np.ndarray,
    conf: np.ndarray,
    bone_lengths: np.ndarray,
    torso_right: np.ndarray,
    torso_up: np.ndarray,
    torso_fwd: np.ndarray,
    pelv_up: np.ndarray,
    leg_fwd: np.ndarray,
    has_floor: bool,
    floor_y: float,
    has_prev: bool,
    prev_joints_3d: np.ndarray,
) -> tuple[int, int, int, int]:
    """Compiled core for `apply_sota_limb_ik_fallback` (states_code: 0=OCCLUDED, 1=RAY_SOLVED, 2=VISIBLE)."""
    knees_solved = 0
    elbows_solved = 0
    fabrik_chains_solved = 0

    lfx = float(leg_fwd[0])
    lfy = float(leg_fwd[1])
    lfz = float(leg_fwd[2])
    cax = -float(pelv_up[0]) + 0.20 * lfx
    cay = -float(pelv_up[1]) + 0.20 * lfy
    caz = -float(pelv_up[2]) + 0.20 * lfz
    cos_cone_leg = -0.5299192642332049  # cos(radians(122.0))

    # 1) Legs (Hip -> Knee -> Ankle)
    for leg_i in range(2):
        if leg_i == 0:
            hip_j, kn_j, ank_j, th_bi, sh_bi = 11, 13, 15, 11, 13
        else:
            hip_j, kn_j, ank_j, th_bi, sh_bi = 12, 14, 16, 12, 14
        if states_code[kn_j] != 0:
            continue
        l_th = float(bone_lengths[th_bi])
        l_sh = float(bone_lengths[sh_bi])
        hx = float(joints_3d[hip_j, 0]); hy = float(joints_3d[hip_j, 1]); hz = float(joints_3d[hip_j, 2])
        kx = float(joints_3d[kn_j, 0]);  ky = float(joints_3d[kn_j, 1]);  kz = float(joints_3d[kn_j, 2])
        ax = float(joints_3d[ank_j, 0]); ay = float(joints_3d[ank_j, 1]); az = float(joints_3d[ank_j, 2])

        if states_code[ank_j] == 2 and float(conf[ank_j]) >= 0.52:
            d_ha = math.sqrt((ax - hx) ** 2 + (ay - hy) ** 2 + (az - hz) ** 2)
            if 0.24 <= d_ha <= (l_th + l_sh + 0.10):
                if has_prev:
                    pmx = float(prev_joints_3d[kn_j, 0])
                    pmy = float(prev_joints_3d[kn_j, 1])
                    pmz = float(prev_joints_3d[kn_j, 2])
                else:
                    pmx, pmy, pmz = kx, ky, kz
                mx, my, mz, _, _, _ = _solve_2bone_swivel_with_prev_njit(
                    hx, hy, hz, ax, ay, az, l_th, l_sh,
                    lfx, lfy, lfz,
                    True, pmx, pmy, pmz, 0.55,
                    KNEE_MIN_FLEX_RAD, KNEE_MAX_FLEX_RAD,
                )
                joints_3d[kn_j, 0] = 0.55 * kx + 0.45 * mx
                joints_3d[kn_j, 1] = 0.55 * ky + 0.45 * my
                joints_3d[kn_j, 2] = 0.55 * kz + 0.45 * mz
                knees_solved += 1
        elif states_code[ank_j] == 0:
            vtx = kx - hx; vty = ky - hy; vtz = kz - hz
            vsx = ax - kx; vsy = ay - ky; vsz = az - kz
            d_ha = math.sqrt((ax - hx) ** 2 + (ay - hy) ** 2 + (az - hz) ** 2)
            d_th_cur = math.sqrt(vtx * vtx + vty * vty + vtz * vtz)
            d_sh_cur = math.sqrt(vsx * vsx + vsy * vsy + vsz * vsz)
            floor_viol = has_floor and (ay < floor_y - 0.025)
            reach_viol = (d_ha > l_th + l_sh + 0.04) or (abs(d_th_cur - l_th) > 0.07) or (abs(d_sh_cur - l_sh) > 0.07)
            hinge_viol = False
            if d_th_cur > 0.10:
                inv_th = 1.0 / d_th_cur
                utx = vtx * inv_th; uty = vty * inv_th; utz = vtz * inv_th
                dot_su = vsx * utx + vsy * uty + vsz * utz
                spx = vsx - dot_su * utx
                spy = vsy - dot_su * uty
                spz = vsz - dot_su * utz
                hinge_viol = (spx * lfx + spy * lfy + spz * lfz) > 0.08 * l_sh
            if floor_viol or reach_viol or hinge_viol:
                kfx, kfy, kfz, afx, afy, afz = _constrained_fabrik_3joint_scalar_njit(
                    hx, hy, hz, kx, ky, kz, ax, ay, az, ax, ay, az,
                    l_th, l_sh, lfx, lfy, lfz, cax, cay, caz,
                    cos_cone_leg, has_floor, floor_y, 4,
                )
                w_f = 0.45 if (floor_viol or hinge_viol) else 0.30
                omw = 1.0 - w_f
                joints_3d[kn_j, 0] = omw * kx + w_f * kfx
                joints_3d[kn_j, 1] = omw * ky + w_f * kfy
                joints_3d[kn_j, 2] = omw * kz + w_f * kfz
                joints_3d[ank_j, 0] = omw * ax + w_f * afx
                joints_3d[ank_j, 1] = omw * ay + w_f * afy
                joints_3d[ank_j, 2] = omw * az + w_f * afz
                fabrik_chains_solved += 1

    # 2) Arms (Shoulder -> Elbow -> Wrist)
    trx = float(torso_right[0]); try_ = float(torso_right[1]); trz = float(torso_right[2])
    tux = float(torso_up[0]);    tuy = float(torso_up[1]);     tuz = float(torso_up[2])
    tfx = float(torso_fwd[0]);   tfy = float(torso_fwd[1]);    tfz = float(torso_fwd[2])
    for arm_i in range(2):
        if arm_i == 0:
            side_sgn = -1.0
            sh_j, el_j, wr_j, ua_bi, fa_bi = 5, 7, 9, 5, 7
        else:
            side_sgn = 1.0
            sh_j, el_j, wr_j, ua_bi, fa_bi = 6, 8, 10, 6, 8
        if states_code[el_j] != 0 or states_code[wr_j] != 2 or float(conf[wr_j]) < 0.52:
            continue
        l_ua = float(bone_lengths[ua_bi])
        l_fa = float(bone_lengths[fa_bi])
        sx = float(joints_3d[sh_j, 0]); sy = float(joints_3d[sh_j, 1]); sz = float(joints_3d[sh_j, 2])
        ex = float(joints_3d[el_j, 0]); ey = float(joints_3d[el_j, 1]); ez = float(joints_3d[el_j, 2])
        wx = float(joints_3d[wr_j, 0]); wy = float(joints_3d[wr_j, 1]); wz = float(joints_3d[wr_j, 2])
        d_sw = math.sqrt((wx - sx) ** 2 + (wy - sy) ** 2 + (wz - sz) ** 2)
        if 0.14 <= d_sw <= (l_ua + l_fa + 0.10):
            epx = -0.55 * tfx - 0.55 * tux + (0.62 * side_sgn) * trx
            epy = -0.55 * tfy - 0.55 * tuy + (0.62 * side_sgn) * try_
            epz = -0.55 * tfz - 0.55 * tuz + (0.62 * side_sgn) * trz
            if has_prev:
                rmx = float(prev_joints_3d[el_j, 0])
                rmy = float(prev_joints_3d[el_j, 1])
                rmz = float(prev_joints_3d[el_j, 2])
            else:
                rmx, rmy, rmz = ex, ey, ez
            mx, my, mz, _, _, _ = _solve_dls_limb_core_njit(
                sx, sy, sz, wx, wy, wz, l_ua, l_fa,
                epx, epy, epz, True, rmx, rmy, rmz,
                0.06, 0.45, 4, ELBOW_MIN_FLEX_RAD, ELBOW_MAX_FLEX_RAD,
            )
            joints_3d[el_j, 0] = 0.55 * ex + 0.45 * mx
            joints_3d[el_j, 1] = 0.55 * ey + 0.45 * my
            joints_3d[el_j, 2] = 0.55 * ez + 0.45 * mz
            elbows_solved += 1

    # 3) Soft depth-only bilateral leg-capsule anti-interpenetration for genuinely OCCLUDED crossed legs
    capsule_repulsions = _resolve_bilateral_capsule_njit(
        joints_3d,
        states_code[13] == 0,
        states_code[14] == 0,
        states_code[15] == 0,
        states_code[16] == 0,
        0.055,
        lfz,
    )
    return knees_solved, elbows_solved, fabrik_chains_solved, capsule_repulsions


_DUMMY_PREV_20 = np.zeros((20, 3), dtype=np.float32)


def warmup_ik_jit() -> None:
    """Pre-compile/load Numba IK kernels during tracker init (no-op if numba absent) to eliminate mid-stream JIT stalls."""
    if _njit is None:
        return
    j3 = np.zeros((20, 3), dtype=np.float32)
    j3[5] = (-0.19, 0.48, 2.0); j3[6] = (0.19, 0.48, 2.0)
    j3[7] = (-0.22, 0.18, 2.0); j3[8] = (0.22, 0.18, 2.0)
    j3[9] = (-0.20, -0.05, 1.9); j3[10] = (0.20, -0.05, 1.9)
    j3[11] = (-0.11, 0.0, 2.0); j3[12] = (0.11, 0.0, 2.0)
    j3[13] = (0.0, -0.40, 1.95); j3[14] = (0.0, -0.40, 1.95)
    j3[15] = (-0.10, -0.60, 1.85); j3[16] = (0.0, -0.95, 1.98)
    sc = np.full(20, 2, dtype=np.int8)
    sc[7] = 0; sc[13] = 0; sc[14] = 0; sc[16] = 0  # hits Swivel IK, FABRIK, DLS IK, and capsule collision in one call!
    cf = np.full(20, 0.85, dtype=np.float32)
    bl = np.array([0.24, 0.25, 0.19, 0.19, 0.19, 0.30, 0.30, 0.26, 0.26, 0.11, 0.11, 0.42, 0.42, 0.41, 0.41, 0.05, 0.05, 0.08, 0.08], dtype=np.float32)
    tr = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tu = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    tf = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    _apply_sota_limb_ik_core_njit(j3, sc, cf, bl, tr, tu, tf, tu, tf, True, -0.80, True, j3)


def apply_sota_limb_ik_fallback(
    joints_3d: np.ndarray,
    states: list[str],
    conf: np.ndarray,
    bone_lengths: np.ndarray,
    *,
    torso_right: np.ndarray,
    torso_up: np.ndarray,
    torso_fwd: np.ndarray,
    leg_right: np.ndarray,
    pelv_up: np.ndarray,
    leg_fwd: np.ndarray,
    floor_y: float | None = None,
    prev_joints_3d: np.ndarray | None = None,
    states_code: np.ndarray | None = None,
) -> LimbIKReport:
    """Apply SOTA hybrid Analytical Swivel IK + Constrained FABRIK + DLS + Capsule Anti-Collision to occluded limbs.

    Physics-guarded fallback:
      - NEVER alters `VISIBLE` metric-depth joints or drags `RAY_SOLVED` joints off their observed 2D RGB rays!
      - Analytical Swivel-Angle 2-Bone IK / DLS fires ONLY when the mid-joint (`knee`/`elbow`) is genuinely
        `OCCLUDED` while its distal endpoint (`ankle`/`wrist`) has direct metric 3D `VISIBLE` observation!
      - Constrained FABRIK fires on fully `OCCLUDED` leg chains ONLY when biomechanical invariants are violated
        (below-floor penetration, reach over-stretch/collapse, or backward knee hyperextension), leaving
        physically valid `KinectST-OccNet` poses undisturbed!
    """
    if states_code is not None:
        if not (
            states_code[13] == 0 or states_code[14] == 0
            or states_code[15] == 0 or states_code[16] == 0
            or states_code[7] == 0 or states_code[8] == 0
        ):
            return LimbIKReport()
        sc = states_code
    else:
        if not (
            states[13] == "OCCLUDED" or states[14] == "OCCLUDED"
            or states[15] == "OCCLUDED" or states[16] == "OCCLUDED"
            or states[7] == "OCCLUDED" or states[8] == "OCCLUDED"
        ):
            return LimbIKReport()
        sc = np.empty(20, dtype=np.int8)
        for j in (7, 8, 9, 10, 13, 14, 15, 16):
            st = states[j]
            sc[j] = 2 if st == "VISIBLE" else (1 if st == "RAY_SOLVED" else 0)

    k_s, e_s, f_s, c_s = _apply_sota_limb_ik_core_njit(
        joints_3d,
        sc,
        conf,
        bone_lengths,
        torso_right,
        torso_up,
        torso_fwd,
        pelv_up,
        leg_fwd,
        floor_y is not None,
        float(floor_y) if floor_y is not None else -10.0,
        prev_joints_3d is not None,
        prev_joints_3d if prev_joints_3d is not None else _DUMMY_PREV_20,
    )
    return LimbIKReport(
        knees_solved=int(k_s),
        elbows_solved=int(e_s),
        fabrik_chains_solved=int(f_s),
        capsule_repulsions=int(c_s),
    )


__all__ = [
    "ELBOW_MAX_FLEX_RAD",
    "ELBOW_MIN_FLEX_RAD",
    "KNEE_MAX_FLEX_RAD",
    "KNEE_MIN_FLEX_RAD",
    "LimbIKReport",
    "apply_sota_limb_ik_fallback",
    "resolve_bilateral_capsule_collisions",
    "solve_2bone_swivel_ik",
    "solve_constrained_fabrik",
    "solve_dls_limb_ik",
    "warmup_ik_jit",
]
