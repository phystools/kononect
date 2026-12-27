"""SimpleDepthPose-Inspired Geometric Depth Sampling & Skeletal-Neighbor Consensus Filter (`arXiv:2501.18478`).

Implements the fast, training-free geometric principles of Bermuth, Poeppel & Reif ("SimpleDepthPose: Fast and
Reliable Human Pose Estimation with RGBD-Images", 2025) adapted for single-camera Kinect + U6 upscaled depth:

  1. **Occluded & Border-Clamped 2D Pre-Rejection:**
     Discards low-confidence (`cf < 0.42`) or border-clamped (`margin_px < 14`) 2D RGB joint proposals BEFORE
     depth extraction so invisible limbs never grab background wall/floor depth!
  2. **Cross-Shaped + Bone-Axis Metric Depth Sampling (`sample_cross_bone_depth`):**
     Instead of a bloated square patch (which catches background walls around thin kicking ankles or wooden floor
     around bare toes!), extracts metric U6 depth along an orthogonal cross + parent->joint bone-axis stencil,
     rejects depth-jump outliers (`> 0.14 m` from foreground core), and applies anatomical joint-radius offset.
  3. **Direct Skeletal-Neighbor Geometric Consensus (`fuse_proposals_neighbor_consensus`):**
     Arbitrates between Dual-Stream Neural (`v15`) proposals and Cross-Sampled RGB-D (`SimpleDepthPose`) proposals
     strictly by **exact Euclidean bone-length plausibility** against calibrated `bone_lengths_19` + **kick-theft
     duplication rejection** (rejects an RGB stance-leg proposal when both RGB ankles collapse onto the same
     kicking leg!), eliminating standing-biased SSM lag and sprawl/kick collapse!
"""
from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit as _njit
except Exception:
    _njit = None  # type: ignore[assignment]

from kononect.depth_pose_extractor import _LIMB_RAD_26, smoothstep01

# Parent-child skeletal pairs `(parent, child, bone_lengths_19_idx)` for direct neighbor consensus
NEIGHBOR_BONES_19: tuple[tuple[int, int, int], ...] = (
    (18, 19, 0), (19, 17, 1), (17, 0, 2),
    (17, 5, 3), (17, 6, 4),
    (5, 7, 5), (6, 8, 6), (7, 9, 7), (8, 10, 8),
    (18, 11, 9), (18, 12, 10),
    (11, 13, 11), (12, 14, 12), (13, 15, 13), (14, 16, 14),
)

_PARENT_MAP: dict[int, tuple[int, int]] = {ch: (pa, bi) for pa, ch, bi in NEIGHBOR_BONES_19}
_PARENT_ARR_26 = np.full((26,), -1, dtype=np.int32)
for _pa_i, _ch_i, _ in NEIGHBOR_BONES_19:
    if 0 <= _ch_i < 26:
        _PARENT_ARR_26[_ch_i] = _pa_i


if _njit is not None:
    @_njit(cache=True, fastmath=True)
    def _isort_f32(arr: np.ndarray, n: int) -> None:
        for i in range(1, n):
            key = arr[i]
            j = i - 1
            while j >= 0 and arr[j] > key:
                arr[j + 1] = arr[j]
                j -= 1
            arr[j + 1] = key

    @_njit(cache=True, fastmath=True)
    def _sample_cross_bone_depth_njit(
        u_240: float,
        v_240: float,
        depth_u6_m: np.ndarray,
        fg_u6: np.ndarray,
        has_parent: bool,
        u_parent: float,
        v_parent: float,
        has_z_ref: bool,
        z_ref: float,
        radius_px: int,
        rad_offset_m: float,
    ) -> tuple[float, int]:
        H = depth_u6_m.shape[0]
        W = depth_u6_m.shape[1]
        iu = int(math.floor(u_240 + 0.5))
        iv = int(math.floor(v_240 + 0.5))
        if iu < 2 or iu >= W - 2 or iv < 2 or iv >= H - 2:
            return -1.0, 0

        r = radius_px if radius_px > 2 else 2
        if r > 12:
            r = 12
        # Fixed stack buffers (max 1 + 4*12 + 4 = 53 samples; zero heap/Python-list overhead!)
        fg_buf = np.empty(64, dtype=np.float32)
        all_buf = np.empty(64, dtype=np.float32)
        n_fg = 0
        n_all = 0

        # Center pixel
        zv = float(depth_u6_m[iv, iu])
        if 0.38 <= zv <= 4.90 and ((not has_z_ref) or abs(zv - z_ref) <= 0.72):
            all_buf[n_all] = zv; n_all += 1
            if float(fg_u6[iv, iu]) >= 0.42:
                fg_buf[n_fg] = zv; n_fg += 1

        # Cross stencil
        for d in range(1, r + 1):
            x = iu - d
            if x >= 0:
                zv = float(depth_u6_m[iv, x])
                if 0.38 <= zv <= 4.90 and ((not has_z_ref) or abs(zv - z_ref) <= 0.72):
                    all_buf[n_all] = zv; n_all += 1
                    if float(fg_u6[iv, x]) >= 0.42:
                        fg_buf[n_fg] = zv; n_fg += 1
            x = iu + d
            if x < W:
                zv = float(depth_u6_m[iv, x])
                if 0.38 <= zv <= 4.90 and ((not has_z_ref) or abs(zv - z_ref) <= 0.72):
                    all_buf[n_all] = zv; n_all += 1
                    if float(fg_u6[iv, x]) >= 0.42:
                        fg_buf[n_fg] = zv; n_fg += 1
            y = iv - d
            if y >= 0:
                zv = float(depth_u6_m[y, iu])
                if 0.38 <= zv <= 4.90 and ((not has_z_ref) or abs(zv - z_ref) <= 0.72):
                    all_buf[n_all] = zv; n_all += 1
                    if float(fg_u6[y, iu]) >= 0.42:
                        fg_buf[n_fg] = zv; n_fg += 1
            y = iv + d
            if y < H:
                zv = float(depth_u6_m[y, iu])
                if 0.38 <= zv <= 4.90 and ((not has_z_ref) or abs(zv - z_ref) <= 0.72):
                    all_buf[n_all] = zv; n_all += 1
                    if float(fg_u6[y, iu]) >= 0.42:
                        fg_buf[n_fg] = zv; n_fg += 1

        # Bone-axis ray toward parent joint
        if has_parent:
            du = u_parent - u_240
            dv = v_parent - v_240
            dn = math.sqrt(du * du + dv * dv)
            if dn > 2.0:
                ux = du / dn
                uy = dv / dn
                for si in range(4):
                    s = 1.5 + 1.5 * float(si)
                    su = int(math.floor(u_240 + s * ux + 0.5))
                    sv = int(math.floor(v_240 + s * uy + 0.5))
                    if 0 <= su < W and 0 <= sv < H and n_all < 64:
                        zv = float(depth_u6_m[sv, su])
                        if 0.38 <= zv <= 4.90 and ((not has_z_ref) or abs(zv - z_ref) <= 0.72):
                            all_buf[n_all] = zv; n_all += 1
                            if float(fg_u6[sv, su]) >= 0.42 and n_fg < 64:
                                fg_buf[n_fg] = zv; n_fg += 1

        if n_fg >= 3:
            use_buf = fg_buf
            n_use = n_fg
        else:
            use_buf = all_buf
            n_use = n_all
        if n_use < 2:
            return -1.0, 0

        _isort_f32(use_buf, n_use)
        # Exact linear-interpolated 30th percentile matching np.percentile(arr, 30)
        pos_q = 0.30 * float(n_use - 1)
        idx_lo = int(math.floor(pos_q))
        frac = pos_q - float(idx_lo)
        idx_hi = idx_lo + 1 if idx_lo + 1 < n_use else idx_lo
        z_q = float(use_buf[idx_lo]) * (1.0 - frac) + float(use_buf[idx_hi]) * frac

        # Double-cut +/- 14 cm inlier window on sorted array (already sorted -> median is O(1)!)
        i0 = 0
        while i0 < n_use and float(use_buf[i0]) < z_q - 0.14:
            i0 += 1
        i1 = n_use - 1
        while i1 >= i0 and float(use_buf[i1]) > z_q + 0.14:
            i1 -= 1
        n_in = i1 - i0 + 1
        if n_in < 2:
            i0 = 0
            i1 = n_use - 1
            n_in = n_use
        mid = i0 + (n_in // 2)
        if (n_in & 1) == 1:
            z_med = float(use_buf[mid])
        else:
            z_med = 0.5 * (float(use_buf[mid - 1]) + float(use_buf[mid]))
        return z_med + rad_offset_m, n_in

    @_njit(cache=True, fastmath=True)
    def _lift_rgb_proposals_njit(
        pts_rgb: np.ndarray,
        conf_rgb: np.ndarray,
        depth_u6_m: np.ndarray,
        fg_u6: np.ndarray,
        parent_arr: np.ndarray,
        limb_rad: np.ndarray,
        z_pelv_ref: float,
        fx_640: float,
        fy_640: float,
        cx_640: float,
        cy_640: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        H = depth_u6_m.shape[0]
        W = depth_u6_m.shape[1]
        sx = float(W) / 640.0
        sy = float(H) / 480.0
        inv_sx = 1.0 / sx
        inv_sy = 1.0 / sy
        fx = fx_640 * sx
        fy = fy_640 * sy
        cx = cx_640 * sx
        cy = cy_640 * sy
        inv_fx = 1.0 / fx
        inv_fy = 1.0 / fy
        J = 26 if pts_rgb.shape[0] >= 26 else pts_rgb.shape[0]
        lifted = np.empty((J, 3), dtype=np.float32)
        valid = np.zeros((J,), dtype=np.float32)
        uv = np.zeros((J, 2), dtype=np.float32)
        for j in range(J):
            lifted[j, 0] = pts_rgb[j, 0]
            lifted[j, 1] = pts_rgb[j, 1]
            lifted[j, 2] = pts_rgb[j, 2]
            zj = float(pts_rgb[j, 2])
            if 0.35 <= zj <= 5.0:
                uv[j, 0] = float(pts_rgb[j, 0]) * fx / zj + cx
                uv[j, 1] = -float(pts_rgb[j, 1]) * fy / zj + cy

        for j in range(J):
            cj = float(conf_rgb[j])
            if cj < 0.42 or float(pts_rgb[j, 2]) < 0.35:
                continue
            u = float(uv[j, 0])
            v = float(uv[j, 1])
            u6 = u * inv_sx
            v6 = v * inv_sy
            m1 = u6 if u6 < (640.0 - u6) else (640.0 - u6)
            m2 = v6 if v6 < (480.0 - v6) else (480.0 - v6)
            margin_640 = m1 if m1 < m2 else m2
            if margin_640 < 12.0:
                continue
            pa = int(parent_arr[j])
            has_pa = (pa >= 0) and (pa < J) and (float(conf_rgb[pa]) >= 0.35)
            up = float(uv[pa, 0]) if has_pa else 0.0
            vp = float(uv[pa, 1]) if has_pa else 0.0
            r_px = 4 if (j == 9 or j == 10 or j == 15 or j == 16 or j >= 20) else 6
            has_zref = not (j == 13 or j == 14 or j == 15 or j == 16)
            z_new, n_in = _sample_cross_bone_depth_njit(
                u, v, depth_u6_m, fg_u6,
                has_pa, up, vp, has_zref, z_pelv_ref,
                r_px, float(limb_rad[j]),
            )
            if z_new > 0.0 and n_in >= 2:
                lifted[j, 0] = np.float32((u - cx) * z_new * inv_fx)
                lifted[j, 1] = np.float32(-(v - cy) * z_new * inv_fy)
                lifted[j, 2] = np.float32(z_new)
                tm = (margin_640 - 12.0) / 18.0
                tm = 0.0 if tm < 0.0 else (1.0 if tm > 1.0 else tm)
                s_m = tm * tm * (3.0 - 2.0 * tm)
                tc = (cj - 0.40) / 0.25
                tc = 0.0 if tc < 0.0 else (1.0 if tc > 1.0 else tc)
                s_c = tc * tc * (3.0 - 2.0 * tc)
                valid[j] = np.float32(s_m * s_c)
        return lifted, valid
else:
    _sample_cross_bone_depth_njit = None  # type: ignore[assignment]
    _lift_rgb_proposals_njit = None  # type: ignore[assignment]


def sample_cross_bone_depth(
    u_240: float,
    v_240: float,
    depth_u6_m: np.ndarray,
    fg_u6: np.ndarray,
    *,
    u_parent: float | None = None,
    v_parent: float | None = None,
    z_ref: float | None = None,
    radius_px: int = 5,
    rad_offset_m: float = 0.040,
) -> tuple[float | None, int]:
    """SimpleDepthPose cross-shaped + bone-axis metric depth sampler (avoids square-box floor/wall bleed!)."""
    if _sample_cross_bone_depth_njit is not None:
        z_out, n_in = _sample_cross_bone_depth_njit(
            float(u_240), float(v_240), depth_u6_m, fg_u6,
            (u_parent is not None and v_parent is not None),
            float(u_parent) if u_parent is not None else 0.0,
            float(v_parent) if v_parent is not None else 0.0,
            (z_ref is not None),
            float(z_ref) if z_ref is not None else 0.0,
            int(radius_px), float(rad_offset_m),
        )
        return (z_out, int(n_in)) if z_out > 0.0 else (None, 0)
    H, W = int(depth_u6_m.shape[0]), int(depth_u6_m.shape[1])
    iu, iv = int(round(u_240)), int(round(v_240))
    if iu < 2 or iu >= W - 2 or iv < 2 or iv >= H - 2:
        return None, 0

    coords: list[tuple[int, int]] = [(iv, iu)]
    r = max(2, int(radius_px))
    for d in range(1, r + 1):
        if iu - d >= 0: coords.append((iv, iu - d))
        if iu + d < W:  coords.append((iv, iu + d))
        if iv - d >= 0: coords.append((iv - d, iu))
        if iv + d < H:  coords.append((iv + d, iu))
    if u_parent is not None and v_parent is not None:
        du, dv = float(u_parent) - float(u_240), float(v_parent) - float(v_240)
        dn = math.hypot(du, dv)
        if dn > 2.0:
            ux, uy = du / dn, dv / dn
            for s in (1.5, 3.0, 4.5, 6.0):
                su = int(round(u_240 + s * ux))
                sv = int(round(v_240 + s * uy))
                if 0 <= su < W and 0 <= sv < H:
                    coords.append((sv, su))

    ds_fg: list[float] = []
    ds_all: list[float] = []
    for y, x in coords:
        zv = float(depth_u6_m[y, x])
        if 0.38 <= zv <= 4.90:
            if z_ref is not None and abs(zv - z_ref) > 0.72:
                continue
            ds_all.append(zv)
            if float(fg_u6[y, x]) >= 0.42:
                ds_fg.append(zv)

    pts_use = ds_fg if len(ds_fg) >= 3 else ds_all
    if len(pts_use) < 2:
        return None, 0
    arr = np.asarray(pts_use, dtype=np.float32)
    z_q = float(np.percentile(arr, 30))
    inliers = arr[np.abs(arr - z_q) <= 0.14]
    if len(inliers) < 2:
        inliers = arr
    return float(np.median(inliers)) + float(rad_offset_m), int(len(inliers))


def lift_rgb_proposals_simple_depth_pose(
    pts_rgb: np.ndarray,
    conf_rgb: np.ndarray,
    depth_u6_m: np.ndarray,
    fg_u6: np.ndarray,
    *,
    z_pelv_ref: float,
    fx_640: float = 529.2151,
    fy_640: float = 525.5639,
    cx_640: float = 328.9427,
    cy_640: float = 236.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-lift visible, non-border 2D RGB keypoints onto U6 depth using SimpleDepthPose cross+bone sampling."""
    if _lift_rgb_proposals_njit is not None:
        return _lift_rgb_proposals_njit(
            np.asarray(pts_rgb, dtype=np.float32),
            np.asarray(conf_rgb, dtype=np.float32),
            depth_u6_m,
            fg_u6,
            _PARENT_ARR_26,
            _LIMB_RAD_26,
            float(z_pelv_ref),
            float(fx_640),
            float(fy_640),
            float(cx_640),
            float(cy_640),
        )
    H, W = int(depth_u6_m.shape[0]), int(depth_u6_m.shape[1])
    sx, sy = float(W) / 640.0, float(H) / 480.0
    fx, fy, cx, cy = fx_640 * sx, fy_640 * sy, cx_640 * sx, cy_640 * sy
    J = min(26, int(pts_rgb.shape[0]))
    lifted = np.asarray(pts_rgb[:J], dtype=np.float32).copy()
    valid = np.zeros((J,), dtype=np.float32)

    uv = np.zeros((J, 2), dtype=np.float32)
    for j in range(J):
        zj = float(pts_rgb[j, 2])
        if 0.35 <= zj <= 5.0:
            uv[j, 0] = float(pts_rgb[j, 0]) * fx / zj + cx
            uv[j, 1] = -float(pts_rgb[j, 1]) * fy / zj + cy

    for j in range(J):
        cj = float(conf_rgb[j])
        if cj < 0.42 or float(pts_rgb[j, 2]) < 0.35:
            continue
        u, v = float(uv[j, 0]), float(uv[j, 1])
        margin_640 = min(u / sx, 640.0 - u / sx, v / sy, 480.0 - v / sy)
        if margin_640 < 12.0:
            continue
        pa_info = _PARENT_MAP.get(j)
        up = float(uv[pa_info[0], 0]) if (pa_info is not None and float(conf_rgb[pa_info[0]]) >= 0.35) else None
        vp = float(uv[pa_info[0], 1]) if (pa_info is not None and float(conf_rgb[pa_info[0]]) >= 0.35) else None
        r_px = 4 if j in (9, 10, 15, 16, 20, 21, 22, 23, 24, 25) else 6
        z_ref_j = (z_pelv_ref if j not in (13, 14, 15, 16) else None)
        z_new, n_in = sample_cross_bone_depth(
            u, v, depth_u6_m, fg_u6,
            u_parent=up, v_parent=vp, z_ref=z_ref_j,
            radius_px=r_px, rad_offset_m=float(_LIMB_RAD_26[j]),
        )
        if z_new is not None and n_in >= 2:
            lifted[j, 0] = np.float32((u - cx) * z_new / fx)
            lifted[j, 1] = np.float32(-(v - cy) * z_new / fy)
            lifted[j, 2] = np.float32(z_new)
            s_m = smoothstep01((margin_640 - 12.0) / 18.0)
            s_c = smoothstep01((cj - 0.40) / 0.25)
            valid[j] = np.float32(s_m * s_c)
    return lifted, valid


def fuse_proposals_neighbor_consensus(
    pts_neural: np.ndarray,
    conf_neural: np.ndarray,
    pts_sdp: np.ndarray | None,
    val_sdp: np.ndarray | None,
    bone_lengths_19: np.ndarray,
    *,
    w_rgb_light: float,
    max_bone_rel_err: float = 0.36,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct skeletal-neighbor geometric consensus fusion (SimpleDepthPose §3.3).

    For each bone `(parent -> child)`, scores BOTH `pts_neural` (v15 Progressive RGB-D) and `pts_sdp`
    (cross-sampled U6 RGB-D) against calibrated `bone_lengths_19[bi]` AND rejects kick-theft L/R ankle duplication!
    """
    J = min(26, int(pts_neural.shape[0]))
    out = np.asarray(pts_neural[:J], dtype=np.float32).copy()
    cf_out = np.asarray(conf_neural[:J], dtype=np.float32).copy()
    if pts_sdp is None or val_sdp is None or w_rgb_light <= 0.12:
        return out, cf_out

    # Detect RGB kick-theft duplication (both RGB ankles collapse onto the exact same kicking leg!)
    dup_ank = (
        float(val_sdp[15]) > 0.25 and float(val_sdp[16]) > 0.25
        and float(np.linalg.norm(pts_sdp[15] - pts_sdp[16])) < 0.09
        and float(np.linalg.norm(pts_neural[15] - pts_neural[16])) > 0.18
    )
    stolen_side = -1
    if dup_ank:
        # Whichever RGB ankle is farther from v15's own ankle is the stolen stance leg!
        d15 = float(np.linalg.norm(pts_sdp[15] - pts_neural[15]))
        d16 = float(np.linalg.norm(pts_sdp[16] - pts_neural[16]))
        stolen_side = 15 if d15 > d16 else 16

    # Kinematic topological order: pelvis -> spine -> neck/hips -> elbows/knees -> wrists/ankles
    for pa, ch, bi in NEIGHBOR_BONES_19:
        vs = float(val_sdp[ch]) * float(w_rgb_light)
        if vs < 0.10:
            continue
        if stolen_side == 15 and ch in (13, 15):
            continue
        if stolen_side == 16 and ch in (14, 16):
            continue
        bl = float(bone_lengths_19[bi]) if bi < len(bone_lengths_19) else 0.0
        if bl < 0.08:
            continue
        d_sdp = float(np.linalg.norm(pts_sdp[ch] - out[pa]))
        d_neu = float(np.linalg.norm(pts_neural[ch] - out[pa]))
        rel_sdp = abs(d_sdp - bl) / bl
        rel_neu = abs(d_neu - bl) / bl
        # Reject impossible bone-length outliers strictly (SimpleDepthPose neighbor consensus!)
        if rel_sdp > max_bone_rel_err and rel_neu <= max_bone_rel_err:
            continue
        # Smooth quality-weighted blend favoring whichever proposal obeys skeletal geometry cleanly!
        q_sdp = vs * smoothstep01((max_bone_rel_err * 1.25 - rel_sdp) / (0.6 * max_bone_rel_err))
        q_neu = max(0.25, float(conf_neural[ch])) * smoothstep01((max_bone_rel_err * 1.25 - rel_neu) / (0.6 * max_bone_rel_err))
        # Give higher weight to cross-sampled SDP on fine lit wrists/elbows and distinct ankles
        gain_s = 1.45 if ch in (7, 8, 9, 10) else 1.15
        w_s = (gain_s * q_sdp) / max(1e-4, gain_s * q_sdp + q_neu)
        w_s = min(0.75, max(0.0, w_s))
        out[ch] = ((1.0 - w_s) * out[ch] + w_s * pts_sdp[ch]).astype(np.float32)
        cf_out[ch] = max(float(cf_out[ch]), float(vs))

    return out, cf_out


__all__ = [
    "NEIGHBOR_BONES_19",
    "fuse_proposals_neighbor_consensus",
    "lift_rgb_proposals_simple_depth_pose",
    "sample_cross_bone_depth",
]
