"""Optional Zero-Dependency Native Rust Backend (`kononect_core_rs`) Loader & Parity Wrapper.

Loads `kononect_core_rs.dll` (Windows) / `libkononect_core_rs.so` (Linux) / `libkononect_core_rs.dylib` (macOS)
via zero-copy `ctypes` pointers when built/bundled, transparently falling back to pure Python/Numba otherwise.
"""
from __future__ import annotations

import ctypes
from ctypes import POINTER, Structure, byref, c_double, c_float, c_int, c_uint8, c_uint16
from pathlib import Path
import sys
import numpy as np


class KinOneEuroStateC(Structure):
    _fields_ = [
        ("initialized", c_int),
        ("has_prev_er", c_int),
        ("pelv", c_float * 3),
        ("dpelv", c_float * 3),
        ("dirs", (c_float * 3) * 15),
        ("ddirs", (c_float * 3) * 15),
        ("aux", (c_float * 3) * 4),
        ("feet", (c_float * 3) * 6),
        ("prev_er", c_float * 3),
    ]


def _find_rust_lib() -> Path | None:
    root = Path(__file__).resolve().parent.parent
    lib_name = (
        "kononect_core_rs.dll" if sys.platform == "win32"
        else ("libkononect_core_rs.dylib" if sys.platform == "darwin" else "libkononect_core_rs.so")
    )
    cands: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        cands.extend((mp / "kononect" / "native" / lib_name, mp / lib_name))
    cands.extend((
        Path(__file__).resolve().parent / "native" / lib_name,
        root / "rust_core" / "target" / "release" / lib_name,
        root / lib_name,
    ))
    for cand in cands:
        if cand.is_file():
            return cand
    return None


_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None


def _init_lib() -> ctypes.CDLL | None:
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB
    p = _find_rust_lib()
    if p is None:
        return None
    try:
        lib = ctypes.CDLL(str(p))
        pf32 = POINTER(c_float)
        pf64 = POINTER(c_double)
        pi32 = POINTER(c_int)

        lib.rs_enforce_rigid_foot_sole_triangle.argtypes = [
            pf32, c_int, c_int, c_float, c_int, c_float, c_int, pf32, c_int, pf32,
        ]
        lib.rs_enforce_rigid_foot_sole_triangle.restype = None

        lib.rs_compute_all_joint_orientations_6dof.argtypes = [
            pf32, c_int, pf32, c_float, pf32,
        ]
        lib.rs_compute_all_joint_orientations_6dof.restype = None

        lib.rs_kinematic_one_euro_fk_step.argtypes = [
            POINTER(KinOneEuroStateC),
            pf32, c_int, c_float,
            pf32, c_int,
            pf32, c_int,
            c_int, pf32, c_float,
            c_float, c_float, c_float, c_float, c_float, c_float,
            pf32,
        ]
        lib.rs_kinematic_one_euro_fk_step.restype = None

        lib.rs_foot_cloud_pca_240.argtypes = [
            pf32, pf32, pf64, pf64, pf64, pf64,
            c_double, c_double, c_double, c_double, c_double,
            pf64, pf64, pi32, pf64,
        ]
        lib.rs_foot_cloud_pca_240.restype = c_int

        pu8 = POINTER(c_uint8)
        if hasattr(lib, "rs_subsample2x_f32"):
            lib.rs_subsample2x_f32.argtypes = [pf32, pf32, c_int, c_int]
            lib.rs_subsample2x_f32.restype = None
        if hasattr(lib, "rs_subsample2x_bgr"):
            lib.rs_subsample2x_bgr.argtypes = [pu8, pu8, c_int, c_int]
            lib.rs_subsample2x_bgr.restype = None
        if hasattr(lib, "rs_patch_p35_depth"):
            lib.rs_patch_p35_depth.argtypes = [pf32, pf32, c_int, c_int, c_int, c_int, c_int, c_float, pf32]
            lib.rs_patch_p35_depth.restype = c_int
        if hasattr(lib, "rs_count_cloud_support_pair"):
            lib.rs_count_cloud_support_pair.argtypes = [pf32, c_int, pf32, pf32, c_float, pi32, pi32]
            lib.rs_count_cloud_support_pair.restype = None
        if hasattr(lib, "rs_validate_biomechanical_orientations"):
            lib.rs_validate_biomechanical_orientations.argtypes = [
                pf32, c_int, pf32, c_int, pf32, c_int, c_int, c_float, pf64, pi32,
            ]
            lib.rs_validate_biomechanical_orientations.restype = c_int
        if hasattr(lib, "rs_upsample2x_u8_to_f32"):
            lib.rs_upsample2x_u8_to_f32.argtypes = [pu8, pf32, c_int, c_int]
            lib.rs_upsample2x_u8_to_f32.restype = None
        if hasattr(lib, "rs_build_prompt26_240"):
            lib.rs_build_prompt26_240.argtypes = [
                pf32, pf32, c_int, c_int, c_int,
                pf32, pf32, pf32, pf32, c_int,
                c_float, c_float, c_float, c_float, c_float,
                pf32, pf32,
            ]
            lib.rs_build_prompt26_240.restype = c_int
        if hasattr(lib, "rs_unproject_fg_cloud"):
            lib.rs_unproject_fg_cloud.argtypes = [
                pf32, pf32, c_int, c_int, c_int,
                c_float, c_float, c_float, c_float,
                pf32, c_float, pf32, c_int,
            ]
            lib.rs_unproject_fg_cloud.restype = c_int
        if hasattr(lib, "rs_estimate_gv_root_env_240"):
            lib.rs_estimate_gv_root_env_240.argtypes = [
                pf32, pf32,
                c_float, c_float, c_float, c_float,
                c_float, c_float, c_float, c_float,
                pf32, c_float, c_float, pf32,
                pf32, pf32,
            ]
            lib.rs_estimate_gv_root_env_240.restype = c_int
        pu16 = POINTER(c_uint16)
        if hasattr(lib, "rs_decode_depth16z_lut"):
            lib.rs_decode_depth16z_lut.argtypes = [pu8, c_int, pf32, c_int, pu16, pf32]
            lib.rs_decode_depth16z_lut.restype = c_int
        if hasattr(lib, "rs_decode_bayer8z"):
            lib.rs_decode_bayer8z.argtypes = [pu8, c_int, pu8, c_int]
            lib.rs_decode_bayer8z.restype = c_int
        if hasattr(lib, "rs_decode_bayer8z_s2"):
            lib.rs_decode_bayer8z_s2.argtypes = [pu8, c_int, pu8, c_int, c_int]
            lib.rs_decode_bayer8z_s2.restype = c_int
        if hasattr(lib, "rs_unpack_11bit_lut"):
            lib.rs_unpack_11bit_lut.argtypes = [pu8, c_int, pf32, c_int, pu16, pf32]
            lib.rs_unpack_11bit_lut.restype = c_int

        _LIB = lib
        _LIB_PATH = p
        return _LIB
    except Exception:
        return None


def rust_backend_available() -> bool:
    return _init_lib() is not None


def rust_lib_path() -> Path | None:
    _init_lib()
    return _LIB_PATH


def rs_enforce_rigid_foot_sole_triangle(
    pts_in: np.ndarray,
    *,
    lt: float | None = None,
    floor_y: float | None = None,
    prev_fwd_l: np.ndarray | None = None,
    prev_fwd_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    lib = _init_lib()
    if lib is None or pts_in.shape[0] < 26:
        return None
    pts = np.ascontiguousarray(pts_in, dtype=np.float32).copy()
    fl = np.ascontiguousarray(prev_fwd_l, dtype=np.float32).copy() if prev_fwd_l is not None else np.zeros((3,), dtype=np.float32)
    fr = np.ascontiguousarray(prev_fwd_r, dtype=np.float32).copy() if prev_fwd_r is not None else np.zeros((3,), dtype=np.float32)
    lib.rs_enforce_rigid_foot_sole_triangle(
        pts.ctypes.data_as(POINTER(c_float)),
        int(pts.shape[0]),
        1 if lt is not None else 0,
        float(lt) if lt is not None else 0.0,
        1 if floor_y is not None else 0,
        float(floor_y) if floor_y is not None else 0.0,
        1 if prev_fwd_l is not None else 0,
        fl.ctypes.data_as(POINTER(c_float)),
        1 if prev_fwd_r is not None else 0,
        fr.ctypes.data_as(POINTER(c_float)),
    )
    return pts, fl, fr


def rs_compute_all_joint_orientations_6dof(
    pts_in: np.ndarray,
    *,
    prev_quats: np.ndarray | None = None,
    slerp_alpha: float = 1.0,
) -> np.ndarray | None:
    lib = _init_lib()
    if lib is None or pts_in.shape[0] < 20 or pts_in.shape[0] >= 32:
        return None
    pts = pts_in if (pts_in.dtype == np.float32 and pts_in.flags.c_contiguous) else np.ascontiguousarray(pts_in, dtype=np.float32)
    J = int(pts.shape[0])
    out = np.empty((J, 4), dtype=np.float32)
    pq_ptr = None
    if prev_quats is not None and prev_quats.shape == (J, 4):
        pq = prev_quats if (prev_quats.dtype == np.float32 and prev_quats.flags.c_contiguous) else np.ascontiguousarray(prev_quats, dtype=np.float32)
        pq_ptr = pq.ctypes.data_as(POINTER(c_float))
    lib.rs_compute_all_joint_orientations_6dof(
        pts.ctypes.data_as(POINTER(c_float)),
        J,
        pq_ptr,
        float(slerp_alpha),
        out.ctypes.data_as(POINTER(c_float)),
    )
    return out


_BIO_REASON_NAMES = (
    "NON_FINITE", "TORSO_LEN", "TORSO_TWIST",
    "L_ELBOW_HYP", "R_ELBOW_HYP", "L_LEG_KNEE_HYP", "R_LEG_KNEE_HYP",
    "L_LEG_ANK_PITCH", "L_LEG_ANK_YAW", "R_LEG_ANK_PITCH", "R_LEG_ANK_YAW",
    "QUAT_NON_UNIT", "BONE_STRETCH",
)
_BIO_ANGLE_KEYS = (
    "torso_twist_deg", "l_elbow_deg", "r_elbow_deg",
    "l_leg_knee_deg", "l_leg_ank_pitch_deg", "l_leg_ank_yaw_ext_deg",
    "r_leg_knee_deg", "r_leg_ank_pitch_deg", "r_leg_ank_yaw_ext_deg",
)


def rs_subsample2x_f32_into(src_480: np.ndarray, dst_240: np.ndarray) -> bool:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_subsample2x_f32"):
        return False
    if not (src_480.dtype == np.float32 and src_480.flags.c_contiguous and dst_240.dtype == np.float32 and dst_240.flags.c_contiguous):
        return False
    lib.rs_subsample2x_f32(
        src_480.ctypes.data_as(POINTER(c_float)),
        dst_240.ctypes.data_as(POINTER(c_float)),
        int(dst_240.shape[0]),
        int(dst_240.shape[1]),
    )
    return True


def rs_subsample2x_bgr_into(src_480: np.ndarray, dst_240: np.ndarray) -> bool:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_subsample2x_bgr"):
        return False
    if not (src_480.dtype == np.uint8 and src_480.flags.c_contiguous and dst_240.dtype == np.uint8 and dst_240.flags.c_contiguous):
        return False
    lib.rs_subsample2x_bgr(
        src_480.ctypes.data_as(POINTER(c_uint8)),
        dst_240.ctypes.data_as(POINTER(c_uint8)),
        int(dst_240.shape[0]),
        int(dst_240.shape[1]),
    )
    return True


def rs_patch_p35_depth(dm: np.ndarray, fg: np.ndarray, iu: int, iv: int, r_px: int, z_pelv: float) -> tuple[float | None, int] | None:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_patch_p35_depth"):
        return None
    dm_c = dm if (dm.dtype == np.float32 and dm.flags.c_contiguous) else np.ascontiguousarray(dm, dtype=np.float32)
    fg_c = fg if (fg.dtype == np.float32 and fg.flags.c_contiguous) else np.ascontiguousarray(fg, dtype=np.float32)
    out_z = c_float(0.0)
    n = int(lib.rs_patch_p35_depth(
        dm_c.ctypes.data_as(POINTER(c_float)),
        fg_c.ctypes.data_as(POINTER(c_float)),
        int(dm_c.shape[0]), int(dm_c.shape[1]), int(iu), int(iv), int(r_px), float(z_pelv), byref(out_z),
    ))
    return (float(out_z.value) if n >= 5 else None), n


def rs_count_cloud_support_pair(pts3: np.ndarray, p_rgb: np.ndarray, p_dn: np.ndarray, rad2: float) -> tuple[int, int] | None:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_count_cloud_support_pair"):
        return None
    p3 = pts3 if (pts3.dtype == np.float32 and pts3.flags.c_contiguous) else np.ascontiguousarray(pts3, dtype=np.float32)
    pr = p_rgb if (p_rgb.dtype == np.float32 and p_rgb.flags.c_contiguous) else np.ascontiguousarray(p_rgb, dtype=np.float32)
    pd = p_dn if (p_dn.dtype == np.float32 and p_dn.flags.c_contiguous) else np.ascontiguousarray(p_dn, dtype=np.float32)
    cr = c_int(0)
    cd = c_int(0)
    lib.rs_count_cloud_support_pair(
        p3.ctypes.data_as(POINTER(c_float)), int(p3.shape[0]),
        pr.ctypes.data_as(POINTER(c_float)), pd.ctypes.data_as(POINTER(c_float)),
        float(rad2), byref(cr), byref(cd),
    )
    return int(cr.value), int(cd.value)


def rs_validate_biomechanical_orientations(
    pts_in: np.ndarray,
    quats_in: np.ndarray | None = None,
    *,
    bone_lengths_19: np.ndarray | None = None,
    lt: float | None = None,
) -> tuple[bool, list[str], dict[str, float]] | None:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_validate_biomechanical_orientations"):
        return None
    pts = pts_in if (pts_in.dtype == np.float32 and pts_in.flags.c_contiguous) else np.ascontiguousarray(pts_in, dtype=np.float32)
    q_ptr = None
    nq = 0
    if quats_in is not None:
        qa = quats_in if (quats_in.dtype == np.float32 and quats_in.flags.c_contiguous) else np.ascontiguousarray(quats_in, dtype=np.float32)
        q_ptr = qa.ctypes.data_as(POINTER(c_float))
        nq = int(qa.shape[0])
    bl_ptr = None
    nbl = 0
    if bone_lengths_19 is not None:
        ba = bone_lengths_19 if (bone_lengths_19.dtype == np.float32 and bone_lengths_19.flags.c_contiguous) else np.ascontiguousarray(bone_lengths_19, dtype=np.float32)
        bl_ptr = ba.ctypes.data_as(POINTER(c_float))
        nbl = int(ba.shape[0])
    angs = (c_double * 9)()
    amask = c_int(0)
    flags = int(lib.rs_validate_biomechanical_orientations(
        pts.ctypes.data_as(POINTER(c_float)), int(pts.shape[0]),
        q_ptr, nq, bl_ptr, nbl,
        1 if lt is not None else 0, float(lt) if lt is not None else 0.0,
        angs, byref(amask),
    ))
    reasons = [_BIO_REASON_NAMES[b] for b in range(len(_BIO_REASON_NAMES)) if (flags & (1 << b))]
    m = int(amask.value)
    angles = {_BIO_ANGLE_KEYS[i]: float(angs[i]) for i in range(9) if (m & (1 << i))}
    return (flags == 0), reasons, angles


def rs_foot_cloud_pca_240(
    dm: np.ndarray,
    fg: np.ndarray,
    ank: np.ndarray,
    other_ank: np.ndarray,
    u_shin: np.ndarray,
    e_fl: np.ndarray,
    fy_floor: float,
    fx_240: float,
    fy_240: float,
    cx_240: float,
    cy_240: float,
) -> tuple[np.ndarray | None, np.ndarray | None, float] | None:
    lib = _init_lib()
    if lib is None or dm.shape != (240, 320) or fg.shape != (240, 320):
        return None
    dm_c = dm if (dm.dtype == np.float32 and dm.flags.c_contiguous) else np.ascontiguousarray(dm, dtype=np.float32)
    fg_c = fg if (fg.dtype == np.float32 and fg.flags.c_contiguous) else np.ascontiguousarray(fg, dtype=np.float32)
    a_c = np.ascontiguousarray(ank, dtype=np.float64)
    oa_c = np.ascontiguousarray(other_ank, dtype=np.float64)
    us_c = np.ascontiguousarray(u_shin, dtype=np.float64)
    ef_c = np.ascontiguousarray(e_fl, dtype=np.float64)
    fwd = np.zeros((3,), dtype=np.float64)
    up = np.zeros((3,), dtype=np.float64)
    has_up = c_int(0)
    conf = c_double(0.0)
    ok = lib.rs_foot_cloud_pca_240(
        dm_c.ctypes.data_as(POINTER(c_float)),
        fg_c.ctypes.data_as(POINTER(c_float)),
        a_c.ctypes.data_as(POINTER(c_double)),
        oa_c.ctypes.data_as(POINTER(c_double)),
        us_c.ctypes.data_as(POINTER(c_double)),
        ef_c.ctypes.data_as(POINTER(c_double)),
        float(fy_floor), float(fx_240), float(fy_240), float(cx_240), float(cy_240),
        fwd.ctypes.data_as(POINTER(c_double)),
        up.ctypes.data_as(POINTER(c_double)),
        byref(has_up),
        byref(conf),
    )
    if ok == 0:
        return None, None, 0.0
    return fwd, (up if has_up.value != 0 else None), float(conf.value)


def rs_kinematic_one_euro_fk_step(
    state: KinOneEuroStateC,
    pts_in: np.ndarray,
    dt: float,
    bone_lengths_19: np.ndarray,
    conf: np.ndarray | None,
    floor_plane: tuple[np.ndarray, float] | None,
    root_min_cutoff: float,
    dir_min_cutoff_upper: float,
    dir_min_cutoff_lower: float,
    beta_root: float,
    beta_dir: float,
    d_cutoff: float,
    out_buf: np.ndarray | None = None,
) -> np.ndarray | None:
    lib = _init_lib()
    if lib is None or pts_in.shape[0] < 20:
        return None
    pts = pts_in if (pts_in.dtype == np.float32 and pts_in.flags.c_contiguous) else np.ascontiguousarray(pts_in, dtype=np.float32)
    bl = bone_lengths_19 if (bone_lengths_19.dtype == np.float32 and bone_lengths_19.flags.c_contiguous) else np.ascontiguousarray(bone_lengths_19, dtype=np.float32)
    J = int(pts.shape[0])
    out = out_buf if (out_buf is not None and out_buf.shape == pts.shape and out_buf.dtype == np.float32 and out_buf.flags.c_contiguous) else np.empty_like(pts)
    cf_ptr = None
    n_cf = 0
    if conf is not None:
        cf = conf if (conf.dtype == np.float32 and conf.flags.c_contiguous) else np.ascontiguousarray(conf, dtype=np.float32)
        cf_ptr = cf.ctypes.data_as(POINTER(c_float))
        n_cf = int(cf.shape[0])
    has_fp = 0
    ng_ptr = None
    df_val = 0.0
    if floor_plane is not None:
        ng = np.ascontiguousarray(floor_plane[0], dtype=np.float32)
        ng_ptr = ng.ctypes.data_as(POINTER(c_float))
        df_val = float(floor_plane[1])
        has_fp = 1
    lib.rs_kinematic_one_euro_fk_step(
        byref(state),
        pts.ctypes.data_as(POINTER(c_float)),
        J,
        float(dt),
        bl.ctypes.data_as(POINTER(c_float)),
        int(bl.shape[0]),
        cf_ptr,
        n_cf,
        has_fp,
        ng_ptr,
        df_val,
        float(root_min_cutoff),
        float(dir_min_cutoff_upper),
        float(dir_min_cutoff_lower),
        float(beta_root),
        float(beta_dir),
        float(d_cutoff),
        out.ctypes.data_as(POINTER(c_float)),
    )
    return out


def rs_upsample2x_u8_to_f32_into(src_mask: np.ndarray, dst_f32: np.ndarray) -> bool:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_upsample2x_u8_to_f32"):
        return False
    if src_mask.dtype not in (np.uint8, np.bool_) or dst_f32.dtype != np.float32:
        return False
    if dst_f32.shape != (src_mask.shape[0] * 2, src_mask.shape[1] * 2) or not dst_f32.flags.c_contiguous:
        return False
    s_u8 = np.ascontiguousarray(src_mask).view(np.uint8)
    lib.rs_upsample2x_u8_to_f32(
        s_u8.ctypes.data_as(POINTER(c_uint8)),
        dst_f32.ctypes.data_as(POINTER(c_float)),
        int(src_mask.shape[0]),
        int(src_mask.shape[1]),
    )
    return True


def rs_build_prompt26_240(
    dm: np.ndarray,
    fg: np.ndarray | None,
    u26: np.ndarray,
    v26: np.ndarray,
    c26: np.ndarray,
    surf_rad: np.ndarray,
    z_ref_init: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray | None, np.ndarray | None] | None:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_build_prompt26_240"):
        return None
    dm_c = dm if (dm.dtype == np.float32 and dm.flags.c_contiguous) else np.ascontiguousarray(dm, dtype=np.float32)
    fg_ptr = None
    has_fg = 0
    if fg is not None and fg.shape[:2] == dm_c.shape[:2]:
        fg_c = fg if (fg.dtype == np.float32 and fg.flags.c_contiguous) else np.ascontiguousarray(fg, dtype=np.float32)
        fg_ptr = fg_c.ctypes.data_as(POINTER(c_float))
        has_fg = 1
    u_c = np.ascontiguousarray(u26, dtype=np.float32)
    v_c = np.ascontiguousarray(v26, dtype=np.float32)
    c_c = np.ascontiguousarray(c26, dtype=np.float32)
    r_c = np.ascontiguousarray(surf_rad, dtype=np.float32)
    pts_out = np.empty((26, 3), dtype=np.float32)
    cf_out = np.empty((26,), dtype=np.float32)
    n_ok = int(lib.rs_build_prompt26_240(
        dm_c.ctypes.data_as(POINTER(c_float)), fg_ptr, has_fg,
        int(dm_c.shape[0]), int(dm_c.shape[1]),
        u_c.ctypes.data_as(POINTER(c_float)), v_c.ctypes.data_as(POINTER(c_float)),
        c_c.ctypes.data_as(POINTER(c_float)), r_c.ctypes.data_as(POINTER(c_float)), int(r_c.size),
        float(z_ref_init), float(fx), float(fy), float(cx), float(cy),
        pts_out.ctypes.data_as(POINTER(c_float)), cf_out.ctypes.data_as(POINTER(c_float)),
    ))
    if n_ok < 4:
        return None, None
    return pts_out, cf_out


def rs_unproject_fg_cloud(
    dm: np.ndarray,
    fg: np.ndarray,
    stride: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    pelv_ref: np.ndarray,
    z_pelv: float,
    out_buf: np.ndarray | None = None,
) -> np.ndarray | None:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_unproject_fg_cloud"):
        return None
    dm_c = dm if (dm.dtype == np.float32 and dm.flags.c_contiguous) else np.ascontiguousarray(dm, dtype=np.float32)
    fg_c = fg if (fg.dtype == np.float32 and fg.flags.c_contiguous) else np.ascontiguousarray(fg, dtype=np.float32)
    pv_c = np.ascontiguousarray(pelv_ref[:3], dtype=np.float32)
    max_pts = ((dm_c.shape[0] + stride - 1) // stride) * ((dm_c.shape[1] + stride - 1) // stride)
    buf = out_buf if (out_buf is not None and out_buf.shape[0] >= max_pts and out_buf.shape[1] == 3 and out_buf.dtype == np.float32 and out_buf.flags.c_contiguous) else np.empty((max_pts, 3), dtype=np.float32)
    n = int(lib.rs_unproject_fg_cloud(
        dm_c.ctypes.data_as(POINTER(c_float)), fg_c.ctypes.data_as(POINTER(c_float)),
        int(dm_c.shape[0]), int(dm_c.shape[1]), int(stride),
        float(fx), float(fy), float(cx), float(cy),
        pv_c.ctypes.data_as(POINTER(c_float)), float(z_pelv),
        buf.ctypes.data_as(POINTER(c_float)), int(buf.shape[0]),
    ))
    return buf[:n]


def rs_estimate_gv_root_env_240(
    dm: np.ndarray,
    fg: np.ndarray,
    bx0: float,
    by0: float,
    bw: float,
    bh: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    ng: np.ndarray,
    dfl: float,
    fl_conf: float,
    R_gv: np.ndarray,
    pts_gv_buf: np.ndarray,
) -> tuple[float, float, float, float, float, int, float] | None:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_estimate_gv_root_env_240") or dm.shape != (240, 320):
        return None
    dm_c = dm if (dm.dtype == np.float32 and dm.flags.c_contiguous) else np.ascontiguousarray(dm, dtype=np.float32)
    fg_c = fg if (fg.dtype == np.float32 and fg.flags.c_contiguous) else np.ascontiguousarray(fg, dtype=np.float32)
    ng_c = np.ascontiguousarray(ng, dtype=np.float32)
    rg_c = np.ascontiguousarray(R_gv, dtype=np.float32)
    stats = np.zeros((6,), dtype=np.float32)
    cnt = int(lib.rs_estimate_gv_root_env_240(
        dm_c.ctypes.data_as(POINTER(c_float)), fg_c.ctypes.data_as(POINTER(c_float)),
        float(bx0), float(by0), float(bw), float(bh),
        float(fx), float(fy), float(cx), float(cy),
        ng_c.ctypes.data_as(POINTER(c_float)), float(dfl), float(fl_conf),
        rg_c.ctypes.data_as(POINTER(c_float)),
        pts_gv_buf.ctypes.data_as(POINTER(c_float)),
        stats.ctypes.data_as(POINTER(c_float)),
    ))
    return float(stats[0]), float(stats[1]), float(stats[2]), float(stats[3]), float(stats[4]), cnt, float(stats[5])


def rs_fast_codecs_available() -> bool:
    lib = _init_lib()
    return bool(
        lib is not None
        and hasattr(lib, "rs_decode_depth16z_lut")
        and hasattr(lib, "rs_decode_bayer8z")
        and hasattr(lib, "rs_unpack_11bit_lut")
    )


def rs_decode_depth16z_lut(
    buf: np.ndarray, lut: np.ndarray, flip_x: bool, out_raw: np.ndarray, out_m: np.ndarray
) -> int:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_decode_depth16z_lut"):
        return -1
    b_c = buf if (buf.dtype == np.uint8 and buf.flags.c_contiguous) else np.ascontiguousarray(buf, dtype=np.uint8)
    l_c = lut if (lut.dtype == np.float32 and lut.flags.c_contiguous) else np.ascontiguousarray(lut, dtype=np.float32)
    return int(lib.rs_decode_depth16z_lut(
        b_c.ctypes.data_as(POINTER(c_uint8)),
        int(b_c.size),
        l_c.ctypes.data_as(POINTER(c_float)),
        1 if flip_x else 0,
        out_raw.ctypes.data_as(POINTER(c_uint16)),
        out_m.ctypes.data_as(POINTER(c_float)),
    ))


def rs_decode_bayer8z(buf: np.ndarray, out_flat: np.ndarray, max_px: int) -> int:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_decode_bayer8z"):
        return -1
    b_c = buf if (buf.dtype == np.uint8 and buf.flags.c_contiguous) else np.ascontiguousarray(buf, dtype=np.uint8)
    return int(lib.rs_decode_bayer8z(
        b_c.ctypes.data_as(POINTER(c_uint8)),
        int(b_c.size),
        out_flat.ctypes.data_as(POINTER(c_uint8)),
        int(max_px),
    ))


def rs_decode_bayer8z_s2(buf: np.ndarray, out_flat: np.ndarray, max_px: int, expand_7bit: bool = False) -> int:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_decode_bayer8z_s2"):
        return -1
    b_c = buf if (buf.dtype == np.uint8 and buf.flags.c_contiguous) else np.ascontiguousarray(buf, dtype=np.uint8)
    return int(lib.rs_decode_bayer8z_s2(
        b_c.ctypes.data_as(POINTER(c_uint8)),
        int(b_c.size),
        out_flat.ctypes.data_as(POINTER(c_uint8)),
        int(max_px),
        1 if expand_7bit else 0,
    ))


def rs_unpack_11bit_lut(
    buf_u8: np.ndarray, lut: np.ndarray, flip_x: bool, out_raw: np.ndarray, out_m: np.ndarray
) -> int:
    lib = _init_lib()
    if lib is None or not hasattr(lib, "rs_unpack_11bit_lut"):
        return -1
    b_c = buf_u8 if (buf_u8.dtype == np.uint8 and buf_u8.flags.c_contiguous) else np.ascontiguousarray(buf_u8, dtype=np.uint8)
    l_c = lut if (lut.dtype == np.float32 and lut.flags.c_contiguous) else np.ascontiguousarray(lut, dtype=np.float32)
    return int(lib.rs_unpack_11bit_lut(
        b_c.ctypes.data_as(POINTER(c_uint8)),
        int(b_c.size),
        l_c.ctypes.data_as(POINTER(c_float)),
        1 if flip_x else 0,
        out_raw.ctypes.data_as(POINTER(c_uint16)),
        out_m.ctypes.data_as(POINTER(c_float)),
    ))
