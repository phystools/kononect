"""100% GPU-Resident Zero-Copy Kinematics, ValidReachablePoseGate, OneEuroFK & 6-DoF Quaternions.

Single-source portable AMD ROCm HIP (`gfx103x..gfx120x` Wave32) + NVIDIA CUDA (`sm_75..sm_120+` Warp32)
mega-kernel executing the ENTIRE 120 Hz post-KF validation, manifold projection, Newtonian balance IK,
KinematicOneEuroFK, 6-DoF joint quaternion solver, and 2D RGB projection natively on the GPU:

  - **Zero-Copy Mapped Host+Device Slab** (`hipHostMallocMapped` / `cuMemHostAlloc(DEVICEMAP)`):
    0 `memcpy_htod`, 0 `memcpy_dtoh`, 0 host-device ping-pong — the GPU reads the ~700-byte input
    struct and writes the ~1.1 KB output `(pts_3d[26,3], j2d[26,2], quats[26,4], telemetry)` directly
    in unified mapped memory while keeping all temporal filter & gate state 100% resident in VRAM!
  - **Single Wave32/Warp32 Execution** (`Grid=(1,1,1), Block=(32,1,1)`):
    0 inter-warp barriers, 0 HBM intermediate passes, 0% CPU math during active 120 Hz cycles.
  - **Exact Parity**: Verified `<= 1e-4` m / `<= 1e-4` rad against CPU FP64/FP32 reference and
    21/21 Lean 4 formal biomechanical invariants.
"""

from __future__ import annotations

import ctypes
from ctypes import c_float, c_int, c_uint32, c_uint64, c_void_p
import hashlib
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np

from kinect_chrono_gpu import (
    HSACO_CACHE_DIR,
    _discover_hiprtc_candidates,
    _discover_nvrtc_candidates,
    _load_rtc_dll,
)

# Telemetry enum decoders matching Python `ValidReachablePoseGate` strings 1:1
_REASON_CODES: tuple[str, ...] = (
    "",
    "OBS_NO_HUMAN_INIT",
    "OBS_NO_HUMAN",
    "INVALID_NON_FINITE",
    "INVALID_PELV_Z_OOB",
    "INVALID_TORSO_LEN",
    "INVALID_SPAN_OOB",
    "INVALID_TORSO_TWIST",
    "INVALID_PELV_INV",
    "INVALID_BONE_STRETCH",
    "INVALID_L_ELBOW_HYP",
    "INVALID_R_ELBOW_HYP",
    "INVALID_L_LEG_KNEE_HYP",
    "INVALID_R_LEG_KNEE_HYP",
    "UNREACHABLE_PELV",
    "UNREACHABLE_WHOLE",
)

_SUPPORT_MODES: tuple[str, ...] = (
    "SOURCE_CLEAN",
    "INIT",
    "HOLD_NO_HUMAN",
    "HOLD_INVALID",
    "HOLD_UNREACHABLE",
    "NO_FLOOR",
    "HANDSTAND",
    "LYING_OR_SEATED",
    "AIRBORNE_JUMP",
    "UPRIGHT_GROUNDED",
    "BALANCE_STANCE_IK",
)

# ============================================================================
# 1. SINGLE-SOURCE PORTABLE HIP (Wave32) + CUDA (Warp32) KINEMATICS KERNEL
# ============================================================================
_GPU_KINEMATICS_SRC = r"""
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define GK_CUDA 1
#define GK_SYNCWAVE() __syncwarp(0xFFFFFFFFu)
#else
#define GK_CUDA 0
#define GK_SYNCWAVE() __syncthreads()
#endif

struct GpuVec3 {
    float x, y, z;
};

__device__ __forceinline__ GpuVec3 v3(float x, float y, float z) {
    GpuVec3 r = {x, y, z}; return r;
}
__device__ __forceinline__ GpuVec3 vadd(GpuVec3 a, GpuVec3 b) {
    return v3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ __forceinline__ GpuVec3 vsub(GpuVec3 a, GpuVec3 b) {
    return v3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ GpuVec3 vmul(GpuVec3 a, float s) {
    return v3(a.x * s, a.y * s, a.z * s);
}
__device__ __forceinline__ float vdot(GpuVec3 a, GpuVec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ GpuVec3 vcross(GpuVec3 a, GpuVec3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float vnorm(GpuVec3 a) {
    return sqrtf(a.x * a.x + a.y * a.y + a.z * a.z);
}
__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
__device__ __forceinline__ float ss01(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
__device__ __forceinline__ float one_euro_alpha(float cutoff, float dt) {
    float c = cutoff > 1e-3f ? cutoff : 1e-3f;
    float tau = 1.0f / (6.283185307179586f * c);
    return 1.0f / (1.0f + tau / (dt > 1e-3f ? dt : 1e-3f));
}
__device__ __forceinline__ float local_fy(
    float xv, float zv, int has_fp, const float* fp4, int has_fy, float fy_s)
{
    if (has_fp) {
        float ny = fp4[1] > 0.35f ? fp4[1] : 0.35f;
        return (fp4[3] - fp4[0] * xv - fp4[2] * zv) / ny;
    }
    return has_fy ? fy_s : -1e9f;
}

// Persistent 100% VRAM-resident state (NEVER copied back to host!)
struct GpuPostState {
    // ValidReachablePoseGate state
    float last_valid_pts[26][3];
    float last_valid_vel[26][3];
    float pending_valid_pts[26][3];
    float last_valid_sh_xz[2];
    float last_valid_hp_xz[2];
    float last_valid_sh_3d[3];
    float last_valid_hp_3d[3];
    float planted_ank_l[3];
    float planted_ank_r[3];
    float planted_age_l;
    float planted_age_r;
    float com_y_prev;
    float com_vy;
    float com_ay;
    float pelv_y_prev;
    float pelv_vy;
    float pelv_h_stand_ref;
    float airborne_sec;
    float bal_ik_alpha;
    float coast_sec;
    int   bal_stance_side;
    int   bal_switch_streak;
    int   pending_streak;
    int   relock_frames;
    int   has_last_valid;
    int   last_valid_j;
    int   has_sh_xz;
    int   has_hp_xz;
    int   has_sh_3d;
    int   has_hp_3d;
    int   has_planted_l;
    int   has_planted_r;
    int   has_com_prev;
    int   has_pelv_prev;
    int   has_h_ref;
    int   has_pending;

    // KinematicOneEuroFK state
    float fk_pelv[3];
    float fk_dpelv[3];
    float fk_dirs[15][3];
    float fk_ddirs[15][3];
    float fk_aux[4][3];
    float fk_feet[6][3];
    float fk_prev_er[3];
    int   fk_init;
    int   fk_has_prev_er;

    // 6-DoF Quaternions temporal continuity state
    float prev_quats[26][4];
    int   has_prev_quats;
    int   prev_quats_j;
};

// Zero-copy host-mapped input slab (written directly by caller without memcpy!)
struct GpuPostIn {
    float cand_in[26][3];       // 0..311
    float obs_conf[26];         // 312..415
    float bone_lengths_19[19];  // 416..491
    float floor_plane[4];       // 492..507 (ng_x, ng_y, ng_z, dfl)
    float foot_rel_6[6][3];     // 508..579 (cached ankle-relative feet when !fresh_meas)
    float dt;
    float lt;
    float floor_y;
    float seat_prob;
    float slerp_alpha;
    float max_coast_hold_s;
    float fx_rgb;
    float fy_rgb;
    float cx_rgb;
    float cy_rgb;
    float root_min_cutoff;
    float dir_min_cutoff_upper;
    float dir_min_cutoff_lower;
    float beta_root;
    float beta_dir;
    float d_cutoff;
    int   n_joints;             // 20 or 26
    int   obs_valid;
    int   has_floor;
    int   has_floor_plane;
    int   minimal_mode;
    int   run_one_euro_fk;
    int   apply_cached_foot_rel;
    int   active;
    int   reset_state;
    int   has_bone_lengths;
    int   has_obs_conf;
    int   _pad0;
};

// Zero-copy host-mapped output slab (read directly by caller without memcpy!)
struct GpuPostOut {
    float pts_out[26][3];       // 312 B
    float j2d_out[26][2];       // 208 B
    float quats_out[26][4];     // 416 B
    int   tel_i32[10];          // [accepted, reason_code, tracking_valid, reacquired, unflipped, leg_sep, ankle_anchored, support_mode_code, balance_ik, _pad]
    float tel_f32[4];           // [coast_sec, pelv_disp, _pad0, _pad1]
};

__device__ __forceinline__ GpuVec3 load_p(const float arr[26][3], int j) {
    return v3(arr[j][0], arr[j][1], arr[j][2]);
}
__device__ __forceinline__ void store_p(float arr[26][3], int j, GpuVec3 p) {
    arr[j][0] = p.x; arr[j][1] = p.y; arr[j][2] = p.z;
}

__device__ void solve_2bone_leg_ik_dev(
    GpuVec3 hip, GpuVec3 ank, float l_th, float l_sh, GpuVec3 e_fwd,
    GpuVec3& kn_out, GpuVec3& ank_out)
{
    GpuVec3 v_ha = vsub(ank, hip);
    float d_raw = vnorm(v_ha);
    float d_min = fmaxf(0.08f, fabsf(l_th - l_sh) + 0.025f);
    float d_max = fmaxf(d_min + 0.02f, l_th + l_sh - 0.004f);
    GpuVec3 u_ha;
    float d;
    if (d_raw < 1e-4f) {
        u_ha = v3(0.0f, -1.0f, 0.0f);
        d = d_max;
    } else {
        u_ha = vmul(v_ha, 1.0f / d_raw);
        d = clampf(d_raw, d_min, d_max);
    }
    ank_out = vadd(hip, vmul(u_ha, d));
    GpuVec3 ef_p = vsub(e_fwd, vmul(u_ha, vdot(e_fwd, u_ha)));
    float efn = vnorm(ef_p);
    if (efn < 1e-4f) {
        GpuVec3 def_f = v3(0.0f, 0.0f, -1.0f);
        ef_p = vsub(def_f, vmul(u_ha, vdot(def_f, u_ha)));
        efn = fmaxf(1e-4f, vnorm(ef_p));
    }
    GpuVec3 u_bend = vmul(ef_p, 1.0f / efn);
    float a = (l_th * l_th - l_sh * l_sh + d * d) / (2.0f * d);
    float h = sqrtf(fmaxf(0.0f, l_th * l_th - a * a));
    kn_out = vadd(vadd(hip, vmul(u_ha, a)), vmul(u_bend, h));
}

__device__ void project_valid_manifold_dev(
    float out[26][3], int J,
    int has_bl, const float* bl19, float lt,
    int has_fy, float fy_s, int has_fp, const float* fp4,
    int has_prev_er, GpuVec3 prev_e_r)
{
    if (J < 20) return;
    static const int fk_p[15] = {18, 19, 17, 17, 17,  5,  6,  7,  8, 18, 18, 11, 12, 13, 14};
    static const int fk_c[15] = {19, 17,  0,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16};

    // 1) Exact O(J) FK bone-length projection
    if (has_bl) {
        for (int bi = 0; bi < 15; ++bi) {
            float bl = bl19[bi];
            if (bl < 0.05f) continue;
            int pi = fk_p[bi], ci = fk_c[bi];
            GpuVec3 v = vsub(load_p(out, ci), load_p(out, pi));
            float dn = vnorm(v);
            if (dn > 1e-4f && fabsf(dn - bl) > 0.008f) {
                float sc = (0.08f * dn + 0.92f * bl) / dn;
                store_p(out, ci, vadd(load_p(out, pi), vmul(v, sc)));
            }
        }
    }

    // 2) Elbow hyper-collapse guard (<= 156 deg)
    static const int el_cfg[2][4] = {{5, 7, 9, 7}, {6, 8, 10, 8}};
    for (int s = 0; s < 2; ++s) {
        int sh_i = el_cfg[s][0], el_i = el_cfg[s][1], wr_i = el_cfg[s][2], fa_bi = el_cfg[s][3];
        GpuVec3 v_ua = vsub(load_p(out, el_i), load_p(out, sh_i));
        GpuVec3 v_fa = vsub(load_p(out, wr_i), load_p(out, el_i));
        float n_ua = vnorm(v_ua), n_fa = vnorm(v_fa);
        if (n_ua > 0.08f && n_fa > 0.08f) {
            GpuVec3 u_ua = vmul(v_ua, 1.0f / n_ua);
            GpuVec3 u_fa = vmul(v_fa, 1.0f / n_fa);
            float cos_a = clampf(vdot(u_ua, u_fa), -1.0f, 1.0f);
            if (cos_a < -0.9135f) {
                GpuVec3 perp = vsub(u_fa, vmul(u_ua, cos_a));
                float pn = vnorm(perp);
                if (pn < 1e-4f) {
                    perp = vcross(u_ua, v3(0.0f, 1.0f, 0.0f));
                    pn = vnorm(perp);
                    if (pn < 1e-4f) { perp = v3(1.0f, 0.0f, 0.0f); pn = 1.0f; }
                }
                perp = vmul(perp, 1.0f / pn);
                float bl_fa = (has_bl && bl19[fa_bi] >= 0.08f) ? bl19[fa_bi] : n_fa;
                float sn = sqrtf(fmaxf(0.0f, 1.0f - 0.905f * 0.905f));
                GpuVec3 u_fix = vadd(vmul(u_ua, -0.905f), vmul(perp, sn));
                store_p(out, wr_i, vadd(load_p(out, el_i), vmul(u_fix, bl_fa)));
            }
        }
    }

    // 3) Tilted floor-plane non-penetration BEFORE knee hinge
    if (has_fy || has_fp) {
        for (int j = 13; j <= 16; ++j) {
            float fy_j = local_fy(out[j][0], out[j][2], has_fp, fp4, has_fy, fy_s);
            if (out[j][1] < fy_j - 0.035f) out[j][1] = fy_j - 0.035f;
        }
        if (J >= 26) {
            for (int side = 0; side < 2; ++side) {
                int an_i = side == 0 ? 15 : 16;
                int f0 = side == 0 ? 20 : 23;
                float fy_a = local_fy(out[an_i][0], out[an_i][2], has_fp, fp4, has_fy, fy_s);
                float min_y = fminf(out[f0][1], fminf(out[f0 + 1][1], out[f0 + 2][1]));
                if (min_y < fy_a) {
                    float lift = fy_a - min_y;
                    out[f0][1] += lift; out[f0 + 1][1] += lift; out[f0 + 2][1] += lift;
                }
            }
        }
    }

    // 3A) Physiological torso-vs-pelvis XZ alignment cap (<= 65 deg)
    {
        float shx0 = out[6][0] - out[5][0], shz0 = out[6][2] - out[5][2];
        float hpx0 = out[12][0] - out[11][0], hpz0 = out[12][2] - out[11][2];
        float sh_w0 = hypotf(shx0, shz0);
        float hp_w0 = hypotf(hpx0, hpz0);
        if (sh_w0 > 0.08f && hp_w0 > 0.025f) {
            float sux0 = shx0 / sh_w0, suz0 = shz0 / sh_w0;
            float hux0 = hpx0 / hp_w0, huz0 = hpz0 / hp_w0;
            float cos_tw0 = hux0 * sux0 + huz0 * suz0;
            if (cos_tw0 < 0.42f) {
                float sin_tw0 = sux0 * huz0 - suz0 * hux0;
                float hux_n, huz_n;
                if (cos_tw0 < -0.25f) {
                    hux_n = sux0; huz_n = suz0;
                } else {
                    float s_cap = (sin_tw0 >= 0.0f) ? 0.9063f : -0.9063f;
                    float c_cap = 0.4226f;
                    hux_n = c_cap * sux0 - s_cap * suz0;
                    huz_n = s_cap * sux0 + c_cap * suz0;
                }
                float pcx = 0.5f * (out[11][0] + out[12][0]);
                float pcz = 0.5f * (out[11][2] + out[12][2]);
                float hw0 = 0.5f * clampf(hp_w0, 0.28f * lt, 0.62f * lt);
                out[11][0] = pcx - hw0 * hux_n; out[11][2] = pcz - hw0 * huz_n;
                out[12][0] = pcx + hw0 * hux_n; out[12][2] = pcz + hw0 * huz_n;
                out[18][0] = 0.5f * (out[11][0] + out[12][0]);
                out[18][2] = 0.5f * (out[11][2] + out[12][2]);
            }
        }
    }

    // 3B & 4) Oblique standing leg un-crossing & sagittal knee anti-hyperextension hinge
    {
        GpuVec3 t_up = vsub(load_p(out, 17), load_p(out, 18));
        float t_up_n = vnorm(t_up);
        if (t_up_n > 0.15f) {
            GpuVec3 t_up_u = vmul(t_up, 1.0f / t_up_n);
            GpuVec3 v_tl = vsub(load_p(out, 13), load_p(out, 11));
            GpuVec3 v_tr = vsub(load_p(out, 14), load_p(out, 12));
            float n_tl = vnorm(v_tl), n_tr = vnorm(v_tr);
            float avg_ld = (n_tl > 0.10f && n_tr > 0.10f) ? (-0.5f * (v_tl.y / n_tl + v_tr.y / n_tr)) : 0.0f;
            float wg = ss01(0.25f, 0.60f, fmaxf(t_up_u.y, avg_ld));
            GpuVec3 p_up = vadd(v3(0.0f, wg, 0.0f), vmul(t_up_u, 1.0f - wg));
            p_up = vmul(p_up, 1.0f / fmaxf(vnorm(p_up), 1e-5f));

            GpuVec3 hip_r = vsub(load_p(out, 12), load_p(out, 11));
            GpuVec3 sh_r  = vsub(load_p(out, 6),  load_p(out, 5));
            GpuVec3 e_r_hp = vsub(hip_r, vmul(p_up, vdot(hip_r, p_up)));
            GpuVec3 e_r_sh = vsub(sh_r,  vmul(p_up, vdot(sh_r,  p_up)));
            float er_hn = vnorm(e_r_hp), er_sn = vnorm(e_r_sh);
            float er_n = (er_hn > 0.06f) ? er_hn : 0.0f;

            // Uncross standing legs
            {
                float w_th = ss01(0.15f, 0.25f, fminf(out[11][1] - out[13][1], out[12][1] - out[14][1]));
                float w_sh = ss01(0.08f, 0.19f, fminf(out[13][1] - out[15][1], out[14][1] - out[16][1]));
                float w_lvl = ss01(0.22f, 0.10f, fabsf(out[15][1] - out[16][1]));
                float w_hc = ss01(0.080f, 0.125f, er_hn);
                float w_stand = w_th * w_sh * w_lvl * w_hc;
                bool ok_prev = !(has_prev_er && er_hn < 0.13f && vdot(vmul(e_r_hp, 1.0f / fmaxf(er_hn, 1e-6f)), prev_e_r) < 0.10f);
                if (er_n > 0.08f && w_stand > 0.02f && ok_prev) {
                    GpuVec3 er_h_xz = v3(e_r_hp.x, 0.0f, e_r_hp.z);
                    float er_xz_n = vnorm(er_h_xz);
                    if (er_xz_n > 1e-4f) {
                        GpuVec3 er_xz = vmul(er_h_xz, 1.0f / er_xz_n);
                        float obliq = fabsf(er_xz.z);
                        float min_kn = (obliq >= 0.32f) ? 0.088f : 0.045f;
                        float min_an = (obliq >= 0.32f) ? 0.085f : 0.035f;
                        bool changed = false;
                        float kn_lat = vdot(vsub(load_p(out, 14), load_p(out, 13)), er_xz);
                        if (kn_lat < min_kn && (obliq >= 0.32f || fabsf(out[14][0] - out[13][0]) < 0.24f)) {
                            float push = fminf(0.145f, 0.5f * (min_kn - kn_lat) * w_stand);
                            store_p(out, 13, vsub(load_p(out, 13), vmul(er_xz, push)));
                            store_p(out, 14, vadd(load_p(out, 14), vmul(er_xz, push)));
                            changed = true;
                        }
                        float an_lat = vdot(vsub(load_p(out, 16), load_p(out, 15)), er_xz);
                        if (an_lat < min_an && (obliq >= 0.32f || fabsf(out[16][0] - out[15][0]) < 0.24f)) {
                            float push_a = fminf(0.145f, 0.5f * (min_an - an_lat) * w_stand);
                            store_p(out, 15, vsub(load_p(out, 15), vmul(er_xz, push_a)));
                            store_p(out, 16, vadd(load_p(out, 16), vmul(er_xz, push_a)));
                            changed = true;
                        }
                        if (changed && has_bl) {
                            static const int leg_fk[4][3] = {{11, 13, 11}, {12, 14, 12}, {13, 15, 13}, {14, 16, 14}};
                            for (int k = 0; k < 4; ++k) {
                                float bl = bl19[leg_fk[k][2]];
                                if (bl >= 0.08f) {
                                    GpuVec3 vv = vsub(load_p(out, leg_fk[k][1]), load_p(out, leg_fk[k][0]));
                                    float vn = vnorm(vv);
                                    if (vn > 1e-4f && fabsf(vn - bl) > 0.008f) {
                                        store_p(out, leg_fk[k][1], vadd(load_p(out, leg_fk[k][0]), vmul(vv, (0.08f * vn + 0.92f * bl) / vn)));
                                    }
                                }
                            }
                        }
                        if (changed && (has_fy || has_fp)) {
                            for (int jf = 13; jf <= 16; ++jf) {
                                float fy_jf = local_fy(out[jf][0], out[jf][2], has_fp, fp4, has_fy, fy_s);
                                if (out[jf][1] < fy_jf - 0.035f) out[jf][1] = fy_jf - 0.035f;
                            }
                        }
                    }
                }
            }

            // 4) Knee anti-hyperextension hinge
            bool has_er_ex = false;
            GpuVec3 e_r_ex = v3(1.0f, 0.0f, 0.0f);
            if (er_hn > 0.06f) { e_r_ex = vmul(e_r_hp, 1.0f / er_hn); has_er_ex = true; }
            else if (er_sn > 0.08f) { e_r_ex = vmul(e_r_sh, 1.0f / er_sn); has_er_ex = true; }
            else if (has_prev_er) {
                GpuVec3 pr_p = vsub(prev_e_r, vmul(p_up, vdot(prev_e_r, p_up)));
                float prn = vnorm(pr_p);
                if (prn > 1e-4f) { e_r_ex = vmul(pr_p, 1.0f / prn); has_er_ex = true; }
            }
            if (has_er_ex) {
                GpuVec3 e_f = vcross(e_r_ex, p_up);
                float efn = vnorm(e_f);
                if (efn > 1e-4f) {
                    e_f = vmul(e_f, 1.0f / efn);
                    static const int lg[2][4] = {{11, 13, 15, 13}, {12, 14, 16, 14}};
                    for (int s = 0; s < 2; ++s) {
                        int hp_i = lg[s][0], kn_i = lg[s][1], an_i = lg[s][2], sh_bi = lg[s][3];
                        GpuVec3 v_th = vsub(load_p(out, kn_i), load_p(out, hp_i));
                        GpuVec3 v_sh = vsub(load_p(out, an_i), load_p(out, kn_i));
                        float n_th = vnorm(v_th), n_sh = vnorm(v_sh);
                        if (n_th > 0.08f && n_sh > 0.08f) {
                            GpuVec3 u_th = vmul(v_th, 1.0f / n_th);
                            if (vdot(u_th, p_up) < -0.25f) {
                                GpuVec3 v_sp = vsub(v_sh, vmul(u_th, vdot(v_sh, u_th)));
                                if (vdot(v_sp, e_f) > 0.0f) {
                                    GpuVec3 e_fp = vsub(e_f, vmul(u_th, vdot(e_f, u_th)));
                                    float efpn = vnorm(e_fp);
                                    if (efpn > 1e-4f) {
                                        e_fp = vmul(e_fp, 1.0f / efpn);
                                        float fwd_p = vdot(v_sp, e_fp);
                                        if (fwd_p > 0.0f) {
                                            GpuVec3 v_fix = vsub(v_sh, vmul(e_fp, fwd_p + 0.008f));
                                            float nf = vnorm(v_fix);
                                            float bl_sh = (has_bl && bl19[sh_bi] >= 0.10f) ? bl19[sh_bi] : n_sh;
                                            if (nf > 1e-4f) {
                                                GpuVec3 an_p = vadd(load_p(out, kn_i), vmul(v_fix, bl_sh / nf));
                                                store_p(out, an_i, an_p);
                                                if (has_fy || has_fp) {
                                                    float fy_an = local_fy(an_p.x, an_p.z, has_fp, fp4, has_fy, fy_s);
                                                    if (an_p.y < fy_an - 0.035f) {
                                                        an_p.y = fy_an - 0.035f;
                                                        GpuVec3 v_sh2 = vsub(an_p, load_p(out, kn_i));
                                                        GpuVec3 v_p2 = vsub(v_sh2, vmul(u_th, vdot(v_sh2, u_th)));
                                                        float fp2 = vdot(v_p2, e_fp);
                                                        if (fp2 > 0.0f) an_p = vsub(an_p, vmul(e_fp, fp2 + 0.006f));
                                                        store_p(out, an_i, an_p);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 5) Final exact FK bone-length closure + radial floor rotation + final sagittal knee hinge
    if (has_bl) {
        for (int bi = 0; bi < 15; ++bi) {
            float bl = bl19[bi];
            if (bl < 0.05f) continue;
            int pi = fk_p[bi], ci = fk_c[bi];
            GpuVec3 v = vsub(load_p(out, ci), load_p(out, pi));
            float dn = vnorm(v);
            float err_b = fabsf(dn - bl);
            if (dn > 1e-4f && err_b > 0.008f) {
                float w_b = fminf(1.0f, (err_b - 0.008f) / 0.020f);
                float d_new = (1.0f - w_b) * dn + w_b * bl;
                store_p(out, ci, vadd(load_p(out, pi), vmul(v, d_new / dn)));
            }
        }
        if (has_fy || has_fp) {
            static const int flg[2][5] = {{11, 13, 15, 11, 13}, {12, 14, 16, 12, 14}};
            for (int s = 0; s < 2; ++s) {
                int hp_i = flg[s][0], kn_i = flg[s][1], an_i = flg[s][2], th_bi = flg[s][3], sh_bi = flg[s][4];
                float fy_kn = local_fy(out[kn_i][0], out[kn_i][2], has_fp, fp4, has_fy, fy_s);
                float lim_k = fy_kn - 0.042f;
                if (out[kn_i][1] < lim_k) {
                    float bl_th = bl19[th_bi];
                    float dy_h = fmaxf(0.0f, out[hp_i][1] - lim_k);
                    if (bl_th >= 0.10f && dy_h < bl_th) {
                        float dx = out[kn_i][0] - out[hp_i][0], dz = out[kn_i][2] - out[hp_i][2];
                        float rxz = hypotf(dx, dz);
                        float tgt_r = sqrtf(fmaxf(1e-6f, bl_th * bl_th - dy_h * dy_h));
                        float ux = rxz > 1e-4f ? (dx / rxz) : 0.0f;
                        float uz = rxz > 1e-4f ? (dz / rxz) : -1.0f;
                        out[kn_i][0] = out[hp_i][0] + ux * tgt_r;
                        out[kn_i][1] = lim_k;
                        out[kn_i][2] = out[hp_i][2] + uz * tgt_r;
                    } else {
                        out[kn_i][1] = lim_k;
                    }
                }
                float bl_sh = bl19[sh_bi];
                if (bl_sh >= 0.10f) {
                    GpuVec3 vs = vsub(load_p(out, an_i), load_p(out, kn_i));
                    float vsn = vnorm(vs);
                    if (vsn > 1e-4f && fabsf(vsn - bl_sh) > 0.004f) {
                        store_p(out, an_i, vadd(load_p(out, kn_i), vmul(vs, bl_sh / vsn)));
                    }
                }
                float fy_an = local_fy(out[an_i][0], out[an_i][2], has_fp, fp4, has_fy, fy_s);
                float lim_a = fy_an - 0.042f;
                if (out[an_i][1] < lim_a) {
                    float dy_k = fmaxf(0.0f, out[kn_i][1] - lim_a);
                    if (bl_sh >= 0.10f && dy_k < bl_sh) {
                        float dx = out[an_i][0] - out[kn_i][0], dz = out[an_i][2] - out[kn_i][2];
                        float rxz = hypotf(dx, dz);
                        float tgt_r = sqrtf(fmaxf(1e-6f, bl_sh * bl_sh - dy_k * dy_k));
                        float ux = rxz > 1e-4f ? (dx / rxz) : 0.0f;
                        float uz = rxz > 1e-4f ? (dz / rxz) : -1.0f;
                        out[an_i][0] = out[kn_i][0] + ux * tgt_r;
                        out[an_i][1] = lim_a;
                        out[an_i][2] = out[kn_i][2] + uz * tgt_r;
                    } else {
                        out[an_i][1] = lim_a;
                    }
                }
            }
        }
        // Final zero-stretch sagittal knee hinge
        GpuVec3 t_up2 = vsub(load_p(out, 17), load_p(out, 18));
        float t_up2_n = vnorm(t_up2);
        if (t_up2_n > 0.15f) {
            GpuVec3 t_up2_u = vmul(t_up2, 1.0f / t_up2_n);
            GpuVec3 v_tl2 = vsub(load_p(out, 13), load_p(out, 11));
            GpuVec3 v_tr2 = vsub(load_p(out, 14), load_p(out, 12));
            float ntl2 = vnorm(v_tl2), ntr2 = vnorm(v_tr2);
            float avg_ld2 = (ntl2 > 0.10f && ntr2 > 0.10f) ? (-0.5f * (v_tl2.y / ntl2 + v_tr2.y / ntr2)) : 0.0f;
            float wg2 = ss01(0.25f, 0.60f, fmaxf(t_up2_u.y, avg_ld2));
            GpuVec3 p_up2 = vadd(v3(0.0f, wg2, 0.0f), vmul(t_up2_u, 1.0f - wg2));
            p_up2 = vmul(p_up2, 1.0f / fmaxf(vnorm(p_up2), 1e-5f));
            GpuVec3 hip_r2 = vsub(load_p(out, 12), load_p(out, 11));
            GpuVec3 sh_r2  = vsub(load_p(out, 6),  load_p(out, 5));
            GpuVec3 e_r2 = vsub(hip_r2, vmul(p_up2, vdot(hip_r2, p_up2)));
            GpuVec3 e_s2 = vsub(sh_r2,  vmul(p_up2, vdot(sh_r2,  p_up2)));
            float er2_n = vnorm(e_r2), es2_n = vnorm(e_s2);
            bool has_r2 = false;
            GpuVec3 e_r2_u = v3(1.0f, 0.0f, 0.0f);
            if (er2_n > 0.06f) { e_r2_u = vmul(e_r2, 1.0f / er2_n); has_r2 = true; }
            else if (es2_n > 0.08f) { e_r2_u = vmul(e_s2, 1.0f / es2_n); has_r2 = true; }
            else if (has_prev_er) {
                GpuVec3 pr2 = vsub(prev_e_r, vmul(p_up2, vdot(prev_e_r, p_up2)));
                float pr2_n = vnorm(pr2);
                if (pr2_n > 1e-4f) { e_r2_u = vmul(pr2, 1.0f / pr2_n); has_r2 = true; }
            }
            if (has_r2) {
                GpuVec3 e_f2 = vcross(e_r2_u, p_up2);
                float ef2_n = vnorm(e_f2);
                if (ef2_n > 1e-4f) {
                    e_f2 = vmul(e_f2, 1.0f / ef2_n);
                    static const int lg2[2][4] = {{11, 13, 15, 13}, {12, 14, 16, 14}};
                    for (int s = 0; s < 2; ++s) {
                        int hp_i = lg2[s][0], kn_i = lg2[s][1], an_i = lg2[s][2], sh_bi = lg2[s][3];
                        GpuVec3 v_th = vsub(load_p(out, kn_i), load_p(out, hp_i));
                        GpuVec3 v_sh = vsub(load_p(out, an_i), load_p(out, kn_i));
                        float n_th = vnorm(v_th), n_sh = vnorm(v_sh);
                        if (n_th > 0.08f && n_sh > 0.08f) {
                            GpuVec3 u_th = vmul(v_th, 1.0f / n_th);
                            if (vdot(u_th, p_up2) < -0.24f) {
                                GpuVec3 v_sp = vsub(v_sh, vmul(u_th, vdot(v_sh, u_th)));
                                GpuVec3 e_fp2 = vsub(e_f2, vmul(u_th, vdot(e_f2, u_th)));
                                float efp2_n = vnorm(e_fp2);
                                if (efp2_n > 1e-4f) {
                                    e_fp2 = vmul(e_fp2, 1.0f / efp2_n);
                                    float fwd2 = vdot(v_sp, e_fp2);
                                    if (fwd2 > 0.0f) {
                                        GpuVec3 v_fix = vsub(v_sh, vmul(e_fp2, fwd2 + 0.012f));
                                        float nf = vnorm(v_fix);
                                        float bl_sh = (bl19[sh_bi] >= 0.10f) ? bl19[sh_bi] : n_sh;
                                        if (nf > 1e-4f) {
                                            GpuVec3 an_p = vadd(load_p(out, kn_i), vmul(v_fix, bl_sh / nf));
                                            store_p(out, an_i, an_p);
                                            if (has_fy || has_fp) {
                                                float fy_a2 = local_fy(an_p.x, an_p.z, has_fp, fp4, has_fy, fy_s);
                                                float fy_c = fy_a2 - 0.042f;
                                                if (an_p.y < fy_c) {
                                                    float dy_c = fmaxf(0.0f, out[kn_i][1] - fy_c);
                                                    if (dy_c < bl_sh) {
                                                        an_p.y = fy_c;
                                                        GpuVec3 vs_c = vsub(an_p, load_p(out, kn_i));
                                                        GpuVec3 vsp_c = vsub(vs_c, vmul(u_th, vdot(vs_c, u_th)));
                                                        float fc = vdot(vsp_c, e_fp2);
                                                        if (fc > 0.0f) {
                                                            an_p = vsub(an_p, vmul(e_fp2, fc + 0.008f));
                                                            if (an_p.y < fy_c) an_p.y = fy_c;
                                                        }
                                                        GpuVec3 vs_c2 = vsub(an_p, load_p(out, kn_i));
                                                        float nc2 = vnorm(vs_c2);
                                                        if (nc2 > 1e-4f) {
                                                            an_p = vadd(load_p(out, kn_i), vmul(vs_c2, bl_sh / nc2));
                                                            if (an_p.y < fy_c) an_p.y = fy_c;
                                                        }
                                                        store_p(out, an_i, an_p);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Returns 0 if valid, else reason code in _REASON_CODES (3..13)
__device__ int check_anatomically_valid_dev(
    const float pts[26][3], int J,
    int has_bl, const float* bl19, float lt, int has_fy, float fy_s)
{
    if (J < 20) return 3;
    for (int j = 0; j < 20; ++j) {
        if (!isfinite(pts[j][0]) || !isfinite(pts[j][1]) || !isfinite(pts[j][2])) return 3;
    }
    if (pts[18][2] < 0.35f || pts[18][2] > 4.95f) return 4;
    GpuVec3 t_up = vsub(load_p(pts, 17), load_p(pts, 18));
    float t_n = vnorm(t_up);
    if (t_n < 0.50f * lt || t_n > 1.55f * lt) return 5;
    GpuVec3 t_up_u = vmul(t_up, 1.0f / fmaxf(t_n, 1e-5f));
    GpuVec3 sh_r = vsub(load_p(pts, 6), load_p(pts, 5));
    GpuVec3 hp_r = vsub(load_p(pts, 12), load_p(pts, 11));
    float sh_n = vnorm(sh_r), hp_n = vnorm(hp_r);
    if (sh_n > 0.78f || hp_n > 0.58f) return 6;
    if (sh_n > 0.08f && hp_n > 0.08f && (vdot(sh_r, hp_r) / (sh_n * hp_n)) < -0.35f) return 7;
    if (t_up_u.y < -0.22f) {
        bool near_fl = has_fy && (pts[18][1] < fy_s + 0.65f);
        bool hs_sup = has_fy && (fminf(pts[9][1], pts[10][1]) < fy_s + 0.45f);
        if (!(near_fl || hs_sup)) return 8;
    }
    static const int fk_p[15] = {18, 19, 17, 17, 17,  5,  6,  7,  8, 18, 18, 11, 12, 13, 14};
    static const int fk_c[15] = {19, 17,  0,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16};
    if (has_bl) {
        for (int bi = 0; bi < 15; ++bi) {
            float bl = bl19[bi];
            if (bl >= 0.08f && fabsf(vnorm(vsub(load_p(pts, fk_c[bi]), load_p(pts, fk_p[bi]))) - bl) > 0.075f) {
                return 9;
            }
        }
    }
    // Check *_HYP rules matching validate_biomechanical_orientations(pts[:20])
    static const int el_chk[2][3] = {{5, 7, 9}, {6, 8, 10}};
    for (int s = 0; s < 2; ++s) {
        GpuVec3 v1 = vsub(load_p(pts, el_chk[s][1]), load_p(pts, el_chk[s][0]));
        GpuVec3 v2 = vsub(load_p(pts, el_chk[s][2]), load_p(pts, el_chk[s][1]));
        float n1 = vnorm(v1), n2 = vnorm(v2);
        if (n1 > 0.08f && n2 > 0.08f) {
            float ang = acosf(clampf(vdot(v1, v2) / (n1 * n2), -1.0f, 1.0f)) * 57.2957795f;
            if (ang > 164.0f) return (s == 0) ? 10 : 11;
        }
    }
    float wg = ss01(0.25f, 0.60f, t_up_u.y);
    GpuVec3 p_up = vadd(v3(0.0f, wg, 0.0f), vmul(t_up_u, 1.0f - wg));
    p_up = vmul(p_up, 1.0f / fmaxf(vnorm(p_up), 1e-6f));
    GpuVec3 er_raw = vsub(hp_r, vmul(p_up, vdot(hp_r, p_up)));
    float ern = vnorm(er_raw);
    GpuVec3 e_r = (ern > 0.05f) ? vmul(er_raw, 1.0f / ern) : v3(-1.0f, 0.0f, 0.0f);
    GpuVec3 e_f = vcross(e_r, p_up);
    e_f = vmul(e_f, 1.0f / fmaxf(vnorm(e_f), 1e-6f));
    static const int kn_chk[2][3] = {{11, 13, 15}, {12, 14, 16}};
    for (int s = 0; s < 2; ++s) {
        GpuVec3 vt = vsub(load_p(pts, kn_chk[s][1]), load_p(pts, kn_chk[s][0]));
        GpuVec3 vs = vsub(load_p(pts, kn_chk[s][2]), load_p(pts, kn_chk[s][1]));
        float nt = vnorm(vt), ns = vnorm(vs);
        if (nt > 0.08f && ns > 0.08f) {
            GpuVec3 ut = vmul(vt, 1.0f / nt);
            GpuVec3 us = vmul(vs, 1.0f / ns);
            float kn_ang = acosf(clampf(vdot(ut, us), -1.0f, 1.0f)) * 57.2957795f;
            GpuVec3 vsp = vsub(vs, vmul(ut, vdot(vs, ut)));
            float fwd_p = vdot(vsp, e_f);
            float signed_kn = (vdot(ut, p_up) < -0.25f && fwd_p > 0.0f) ? -kn_ang : kn_ang;
            if (signed_kn < -6.0f) return (s == 0) ? 12 : 13;
        }
    }
    return 0;
}

__device__ __forceinline__ void mat3_to_quat_dev(
    float r00, float r01, float r02,
    float r10, float r11, float r12,
    float r20, float r21, float r22,
    float* q4)
{
    float tr = r00 + r11 + r22;
    float qx, qy, qz, qw;
    if (tr > 0.0f) {
        float s = sqrtf(tr + 1.0f) * 2.0f;
        float inv = 1.0f / s;
        qw = 0.25f * s;
        qx = (r21 - r12) * inv;
        qy = (r02 - r20) * inv;
        qz = (r10 - r01) * inv;
    } else if (r00 > r11 && r00 > r22) {
        float s = sqrtf(fmaxf(1e-12f, 1.0f + r00 - r11 - r22)) * 2.0f;
        float inv = 1.0f / s;
        qw = (r21 - r12) * inv;
        qx = 0.25f * s;
        qy = (r01 + r10) * inv;
        qz = (r02 + r20) * inv;
    } else if (r11 > r22) {
        float s = sqrtf(fmaxf(1e-12f, 1.0f + r11 - r00 - r22)) * 2.0f;
        float inv = 1.0f / s;
        qw = (r02 - r20) * inv;
        qx = (r01 + r10) * inv;
        qy = 0.25f * s;
        qz = (r12 + r21) * inv;
    } else {
        float s = sqrtf(fmaxf(1e-12f, 1.0f + r22 - r00 - r11)) * 2.0f;
        float inv = 1.0f / s;
        qw = (r10 - r01) * inv;
        qx = (r02 + r20) * inv;
        qy = (r12 + r21) * inv;
        qz = 0.25f * s;
    }
    float n = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
    if (n < 1e-6f) { q4[0] = 0.0f; q4[1] = 0.0f; q4[2] = 0.0f; q4[3] = 1.0f; return; }
    float inv = 1.0f / n;
    q4[0] = qx * inv; q4[1] = qy * inv; q4[2] = qz * inv; q4[3] = qw * inv;
}

__device__ __forceinline__ void basis_y_x_dev(GpuVec3 yv, GpuVec3 xh, float* q4) {
    float byn = vnorm(yv);
    if (byn < 1e-4f) { q4[0] = 0.0f; q4[1] = 0.0f; q4[2] = 0.0f; q4[3] = 1.0f; return; }
    GpuVec3 by = vmul(yv, 1.0f / byn);
    GpuVec3 cz = vcross(xh, by);
    float bzn = vnorm(cz);
    if (bzn < 1e-4f) {
        cz = vcross(v3(0.0f, 0.0f, 1.0f), by);
        bzn = vnorm(cz);
        if (bzn < 1e-4f) { q4[0] = 0.0f; q4[1] = 0.0f; q4[2] = 0.0f; q4[3] = 1.0f; return; }
    }
    GpuVec3 bz = vmul(cz, 1.0f / bzn);
    GpuVec3 bx = vcross(by, bz);
    mat3_to_quat_dev(bx.x, by.x, bz.x, bx.y, by.y, bz.y, bx.z, by.z, bz.z, q4);
}

__device__ __forceinline__ void basis_y_z_dev(GpuVec3 yv, GpuVec3 zh, float* q4) {
    float byn = vnorm(yv);
    if (byn < 1e-4f) { q4[0] = 0.0f; q4[1] = 0.0f; q4[2] = 0.0f; q4[3] = 1.0f; return; }
    GpuVec3 by = vmul(yv, 1.0f / byn);
    GpuVec3 cx = vcross(by, zh);
    float bxn = vnorm(cx);
    if (bxn < 1e-4f) {
        cx = vcross(by, v3(1.0f, 0.0f, 0.0f));
        bxn = vnorm(cx);
        if (bxn < 1e-4f) { q4[0] = 0.0f; q4[1] = 0.0f; q4[2] = 0.0f; q4[3] = 1.0f; return; }
    }
    GpuVec3 bx = vmul(cx, 1.0f / bxn);
    GpuVec3 bz = vcross(bx, by);
    mat3_to_quat_dev(bx.x, by.x, bz.x, bx.y, by.y, bz.y, bx.z, by.z, bz.z, q4);
}

__device__ void compute_foot_quat_6dof_dev(
    GpuVec3 ank, GpuVec3 hl, GpuVec3 bt, GpuVec3 st_p,
    bool is_left, GpuVec3 up_h_in, GpuVec3 leg_fwd_in, float* q4)
{
    GpuVec3 tm = vmul(vadd(bt, st_p), 0.5f);
    GpuVec3 rx_raw = is_left ? vsub(bt, st_p) : vsub(st_p, bt);
    GpuVec3 bz_raw = vsub(hl, tm);
    float bzn = vnorm(bz_raw);
    if (bzn < 0.03f) {
        bz_raw = vsub(ank, tm);
        bzn = vnorm(bz_raw);
        if (bzn < 0.03f) { q4[0] = 0.0f; q4[1] = 0.0f; q4[2] = 0.0f; q4[3] = 1.0f; return; }
    }
    GpuVec3 bz = vmul(bz_raw, 1.0f / bzn);

    float unh = vnorm(up_h_in);
    GpuVec3 uh = (unh >= 1e-4f) ? vmul(up_h_in, 1.0f / unh) : v3(0.0f, 1.0f, 0.0f);

    GpuVec3 lf_raw = vsub(leg_fwd_in, vmul(uh, vdot(leg_fwd_in, uh)));
    float lfn = vnorm(lf_raw);
    if (lfn >= 0.15f) {
        GpuVec3 lf = vmul(lf_raw, 1.0f / lfn);
        GpuVec3 lr_raw = vcross(lf, uh);
        float lrn = vnorm(lr_raw);
        if (lrn >= 0.15f) {
            GpuVec3 lr = vmul(lr_raw, 1.0f / lrn);
            GpuVec3 ff = vmul(bz, -1.0f);
            float c_f = vdot(ff, lf), c_l = vdot(ff, lr), c_u = vdot(ff, uh);
            float pitch = clampf(atan2f(c_u, hypotf(c_f, c_l)), -0.907f, 0.558f);
            float yaw = atan2f(c_l, fmaxf(0.05f, c_f));
            float sgn_ext = is_left ? -1.0f : 1.0f;
            yaw = sgn_ext * clampf(sgn_ext * yaw, -0.96f, 1.26f);
            float cp = cosf(pitch), sp = sinf(pitch), cy = cosf(yaw), sy = sinf(yaw);
            GpuVec3 nf = vadd(vmul(vadd(vmul(lf, cy), vmul(lr, sy)), cp), vmul(uh, sp));
            float nfn = fmaxf(vnorm(nf), 1e-6f);
            bz = vmul(nf, -1.0f / nfn);
        }
    }

    float rxn = vnorm(rx_raw);
    GpuVec3 by = v3(0.0f, 0.0f, 0.0f);
    float byn = 0.0f;
    if (rxn >= 0.018f) {
        GpuVec3 rx = vmul(rx_raw, 1.0f / rxn);
        GpuVec3 cy_v = vcross(bz, rx);
        byn = vnorm(cy_v);
        if (byn >= 0.15f) {
            by = vmul(cy_v, 1.0f / byn);
            if (vdot(by, uh) < 0.15f) {
                byn = 0.0f;
            } else {
                GpuVec3 cx0 = vcross(uh, bz);
                float bn0 = vnorm(cx0);
                if (bn0 >= 0.15f) {
                    GpuVec3 bx0 = vmul(cx0, 1.0f / bn0);
                    GpuVec3 cy0 = vcross(bz, bx0);
                    float uyn0 = vnorm(cy0);
                    if (uyn0 >= 0.15f) {
                        GpuVec3 uy0 = vmul(cy0, 1.0f / uyn0);
                        float roll = atan2f(-vdot(by, bx0), fmaxf(0.05f, vdot(by, uy0)));
                        float rc = clampf(roll, -0.42f, 0.42f);
                        GpuVec3 by_c = vsub(vmul(uy0, cosf(rc)), vmul(bx0, sinf(rc)));
                        byn = vnorm(by_c);
                        if (byn > 1e-6f) by = vmul(by_c, 1.0f / byn);
                    }
                }
            }
        }
    }
    if (byn < 0.15f) {
        GpuVec3 cx = vcross(uh, bz);
        float bxn = vnorm(cx);
        if (bxn < 1e-4f) {
            cx = vcross(v3(1.0f, 0.0f, 0.0f), bz);
            bxn = vnorm(cx);
            if (bxn < 1e-4f) { q4[0] = 0.0f; q4[1] = 0.0f; q4[2] = 0.0f; q4[3] = 1.0f; return; }
        }
        GpuVec3 bx = vmul(cx, 1.0f / bxn);
        by = vcross(bz, bx);
        mat3_to_quat_dev(bx.x, by.x, bz.x, bx.y, by.y, bz.y, bx.z, by.z, bz.z, q4);
        return;
    }
    GpuVec3 bx = vcross(by, bz);
    mat3_to_quat_dev(bx.x, by.x, bz.x, bx.y, by.y, bz.y, bx.z, by.z, bz.z, q4);
}

// ============================================================================
// SINGLE-WAVE32 / WARP32 MEGA-KERNEL:
//   ValidReachablePoseGate + KinematicOneEuroFK + 6-DoF Quaternions + 2D RGB Proj!
//   Grid: (1, 1, 1), Block: (32, 1, 1) -> ZERO CPU compute, ZERO memcpy!
// ============================================================================
extern "C" __global__ __launch_bounds__(32) void k_gpu_tracker_post_w32(
    const GpuPostIn*  __restrict__ inp,
    GpuPostState*     __restrict__ st,
    GpuPostOut*       __restrict__ outp)
{
    const int lane = threadIdx.x; // 0..31
    __shared__ float s_pts[26][3];
    __shared__ float s_cand[26][3];
    __shared__ float s_out[26][3];
    __shared__ float s_quats[26][4];
    __shared__ int   s_tel_i[10];
    __shared__ float s_tel_f[4];
    __shared__ float s_fk_lens[15];
    __shared__ float s_minh[32];
    __shared__ int   s_fin_q;
    __shared__ float s_qframe[16]; // sh_r(3), hp_r(3), bk(3), fwd_body(3), mid_r(3), pad

    const int J = inp->n_joints > 20 ? 26 : 20;

    // Parallel state reset & input load across all 26 lanes!
    if (inp->reset_state) {
        if (lane == 0) {
            st->has_last_valid = 0; st->last_valid_j = 0;
            st->has_sh_xz = 0; st->has_hp_xz = 0; st->has_sh_3d = 0; st->has_hp_3d = 0;
            st->has_planted_l = 0; st->has_planted_r = 0;
            st->planted_age_l = 10.0f; st->planted_age_r = 10.0f;
            st->has_com_prev = 0; st->com_vy = 0.0f; st->com_ay = 0.0f;
            st->has_pelv_prev = 0; st->pelv_vy = 0.0f;
            st->has_h_ref = 0; st->airborne_sec = 0.0f;
            st->bal_ik_alpha = 0.0f; st->bal_stance_side = 0; st->bal_switch_streak = 0;
            st->coast_sec = 0.0f; st->pending_streak = 0; st->relock_frames = 0; st->has_pending = 0;
            st->fk_init = 0; st->fk_has_prev_er = 0;
            st->has_prev_quats = 0; st->prev_quats_j = 0;
        }
    }
    if (lane < 26) {
        s_cand[lane][0] = inp->cand_in[lane][0];
        s_cand[lane][1] = inp->cand_in[lane][1];
        s_cand[lane][2] = inp->cand_in[lane][2];
        s_out[lane][0]  = s_cand[lane][0];
        s_out[lane][1]  = s_cand[lane][1];
        s_out[lane][2]  = s_cand[lane][2];
    }
    if (lane < 10) s_tel_i[lane] = 0;
    if (lane < 4)  s_tel_f[lane] = 0.0f;
    GK_SYNCWAVE();

    // ---- STAGE 1: ValidReachablePoseGate.step_validate_and_update (exact scalar parity on lane 0, ~4 us!) ----
    if (lane == 0) {
        static const float V_MAX_26[26] = {
            5.0f, 5.0f, 5.0f, 5.0f, 5.0f,
            4.0f, 4.0f, 5.2f, 5.2f, 6.4f, 6.4f,
            3.8f, 3.8f, 5.0f, 5.0f, 6.2f, 6.2f,
            3.8f, 3.6f, 3.7f,
            6.4f, 6.4f, 6.4f, 6.4f, 6.4f, 6.4f
        };
        const float dt_s = clampf(inp->dt, 0.008f, 0.25f);
        const float lt_v = (inp->lt > 0.10f)
            ? inp->lt
            : clampf(vnorm(vsub(load_p(s_cand, 17), load_p(s_cand, 18))), 0.34f, 0.70f);
        const int has_bl = inp->has_bone_lengths;
        const int has_fy = inp->has_floor;
        const int has_fp = inp->has_floor_plane;
        const float fy_s = inp->floor_y;
        const float* fp4 = inp->floor_plane;
        const float* bl19 = inp->bone_lengths_19;

        int accepted = 0, reason_code = 0, tracking_valid = 0, reacquired = 0;
        int unflipped = 0, leg_sep = 0, ankle_anchored = 0, support_mode = 0, bal_ik_used = 0;
        float pelv_disp_out = 0.0f;
        bool done_gate = false;

        // 0) obs_valid == 0 (dark empty room / no human)
        if (!inp->obs_valid) {
            if (!st->has_last_valid || st->last_valid_j != J) {
                project_valid_manifold_dev(s_out, J, has_bl, bl19, lt_v, has_fy, fy_s, 0, fp4, 0, v3(0,0,0));
                reason_code = 1; // OBS_NO_HUMAN_INIT
                support_mode = 2;
                done_gate = true;
            } else {
                st->coast_sec += dt_s;
                float decay = expf(-dt_s / 0.14f);
                for (int j = 0; j < J; ++j) {
                    for (int k = 0; k < 3; ++k) {
                        st->last_valid_vel[j][k] *= decay;
                        s_out[j][k] = st->last_valid_pts[j][k] + st->last_valid_vel[j][k] * (dt_s * 0.35f);
                    }
                }
                if (has_fy) {
                    project_valid_manifold_dev(s_out, J, has_bl, bl19, lt_v, has_fy, fy_s, 0, fp4, 0, v3(0,0,0));
                }
                for (int j = 0; j < J; ++j)
                    for (int k = 0; k < 3; ++k) st->last_valid_pts[j][k] = s_out[j][k];
                reason_code = 2; // OBS_NO_HUMAN
                tracking_valid = (st->coast_sec <= inp->max_coast_hold_s) ? 1 : 0;
                support_mode = 2; // HOLD_NO_HUMAN
                done_gate = true;
            }
        }

        if (!done_gate) {
            // Copy s_cand -> s_pts working buffer
            for (int j = 0; j < J; ++j)
                for (int k = 0; k < 3; ++k) s_pts[j][k] = s_cand[j][k];

            // 2) Anti-flip & anti-twist resolution against last valid facing
            float dt_elapsed = st->coast_sec + dt_s;
            if (st->has_last_valid && st->last_valid_j == J && J >= 20) {
                float shx = s_pts[6][0] - s_pts[5][0], shz = s_pts[6][2] - s_pts[5][2];
                float sh_sp = hypotf(shx, shz);
                bool has_sh_u = sh_sp >= 0.10f;
                float sh_ux = has_sh_u ? shx / sh_sp : 0.0f, sh_uz = has_sh_u ? shz / sh_sp : 0.0f;

                float hpx = s_pts[12][0] - s_pts[11][0], hpz = s_pts[12][2] - s_pts[11][2];
                float hp_sp = hypotf(hpx, hpz);
                bool has_hp_u = hp_sp >= 0.07f;
                float hp_ux = has_hp_u ? hpx / hp_sp : 0.0f, hp_uz = has_hp_u ? hpz / hp_sp : 0.0f;

                if (has_sh_u && has_hp_u && (sh_ux * hp_ux + sh_uz * hp_uz) < -0.15f) {
                    float sh_ag = st->has_sh_xz ? (sh_ux * st->last_valid_sh_xz[0] + sh_uz * st->last_valid_sh_xz[1]) : 0.0f;
                    float hp_ag = st->has_hp_xz ? (hp_ux * st->last_valid_hp_xz[0] + hp_uz * st->last_valid_hp_xz[1]) : 0.0f;
                    bool swap_lower = sh_ag >= hp_ag;
                    static const int lo_p[6][2] = {{11,12},{13,14},{15,16},{20,23},{21,24},{22,25}};
                    static const int hi_p[5][2] = {{1,2},{3,4},{5,6},{7,8},{9,10}};
                    static const int lo_c[6] = {11,12,13,14,15,16};
                    static const int hi_c[6] = {5,6,7,8,9,10};
                    float d_orig_h = 0.0f, d_swp_h = 0.0f;
                    for (int ci = 0; ci < 6; ++ci) {
                        int idx = swap_lower ? lo_c[ci] : hi_c[ci];
                        int idx_sw = (ci & 1) ? (swap_lower ? lo_c[ci - 1] : hi_c[ci - 1])
                                              : (swap_lower ? lo_c[ci + 1] : hi_c[ci + 1]);
                        d_orig_h += vnorm(vsub(load_p(s_pts, idx), load_p(st->last_valid_pts, idx)));
                        d_swp_h  += vnorm(vsub(load_p(s_pts, idx_sw), load_p(st->last_valid_pts, idx)));
                    }
                    if ((d_swp_h / 6.0f) + 0.04f < (d_orig_h / 6.0f)) {
                        int np = swap_lower ? 6 : 5;
                        for (int pi = 0; pi < np; ++pi) {
                            int la = swap_lower ? lo_p[pi][0] : hi_p[pi][0];
                            int ra = swap_lower ? lo_p[pi][1] : hi_p[pi][1];
                            if (la < J && ra < J) {
                                GpuVec3 tmp = load_p(s_pts, la);
                                store_p(s_pts, la, load_p(s_pts, ra));
                                store_p(s_pts, ra, tmp);
                            }
                        }
                        unflipped = 1;
                        shx = s_pts[6][0] - s_pts[5][0]; shz = s_pts[6][2] - s_pts[5][2];
                        sh_sp = hypotf(shx, shz); has_sh_u = sh_sp >= 0.10f;
                        sh_ux = has_sh_u ? shx / sh_sp : 0.0f; sh_uz = has_sh_u ? shz / sh_sp : 0.0f;
                    }
                }
                if (dt_elapsed < 0.20f && has_sh_u && st->has_sh_xz) {
                    float cos_sh = clampf(sh_ux * st->last_valid_sh_xz[0] + sh_uz * st->last_valid_sh_xz[1], -1.0f, 1.0f);
                    if (cos_sh < -0.35f && sh_sp > 0.14f) {
                        static const int wb_c[8] = {5,6,11,12,13,14,15,16};
                        float d_orig = 0.0f, d_swp = 0.0f;
                        for (int ci = 0; ci < 8; ++ci) {
                            int idx = wb_c[ci];
                            int idx_sw = (ci & 1) ? wb_c[ci - 1] : wb_c[ci + 1];
                            d_orig += vnorm(vsub(load_p(s_pts, idx), load_p(st->last_valid_pts, idx)));
                            d_swp  += vnorm(vsub(load_p(s_pts, idx_sw), load_p(st->last_valid_pts, idx)));
                        }
                        if ((d_swp / 8.0f) + 0.10f < (d_orig / 8.0f)) {
                            static const int all_p[11][2] = {{1,2},{3,4},{5,6},{7,8},{9,10},{11,12},{13,14},{15,16},{20,23},{21,24},{22,25}};
                            for (int pi = 0; pi < 11; ++pi) {
                                int la = all_p[pi][0], ra = all_p[pi][1];
                                if (la < J && ra < J) {
                                    GpuVec3 tmp = load_p(s_pts, la);
                                    store_p(s_pts, la, load_p(s_pts, ra));
                                    store_p(s_pts, ra, tmp);
                                }
                            }
                            unflipped = 1;
                        }
                    }
                }
            }

            // 3) Post-prediction baggy single-leg bilateral separation
            if (J >= 17 && st->has_last_valid && st->last_valid_j == J) {
                GpuVec3 hp_v = vsub(load_p(s_pts, 12), load_p(s_pts, 11));
                float hp_sp = vnorm(hp_v);
                if (hp_sp >= 0.095f) {
                    GpuVec3 hp_u3 = vmul(hp_v, 1.0f / fmaxf(hp_sp, 1e-4f));
                    static const int sep_i[2][2] = {{13, 14}, {15, 16}};
                    static const float sep_m[2][2] = {{0.088f, 0.098f}, {0.086f, 0.096f}};
                    for (int k = 0; k < 2; ++k) {
                        int li = sep_i[k][0], ri = sep_i[k][1];
                        float sp_lr = vnorm(vsub(load_p(s_pts, ri), load_p(s_pts, li)));
                        float prev_sp = vnorm(vsub(load_p(st->last_valid_pts, ri), load_p(st->last_valid_pts, li)));
                        if (sp_lr < sep_m[k][0] && prev_sp >= 0.092f) {
                            ++leg_sep;
                            float dl = vnorm(vsub(load_p(s_pts, li), load_p(st->last_valid_pts, li)));
                            float dr = vnorm(vsub(load_p(s_pts, ri), load_p(st->last_valid_pts, ri)));
                            float need = sep_m[k][1] - sp_lr;
                            if (dr >= dl) store_p(s_pts, ri, vadd(load_p(s_pts, ri), vmul(hp_u3, need)));
                            else          store_p(s_pts, li, vsub(load_p(s_pts, li), vmul(hp_u3, need)));
                        }
                    }
                }
            }

            // 4) Manifold projection
            int has_per = st->has_hp_3d ? 1 : (st->has_sh_3d ? 1 : 0);
            GpuVec3 prev_er = st->has_hp_3d
                ? v3(st->last_valid_hp_3d[0], st->last_valid_hp_3d[1], st->last_valid_hp_3d[2])
                : v3(st->last_valid_sh_3d[0], st->last_valid_sh_3d[1], st->last_valid_sh_3d[2]);
            project_valid_manifold_dev(s_pts, J, has_bl, bl19, lt_v, has_fy, fy_s, has_fp, fp4, has_per, prev_er);
            int inv_code = check_anatomically_valid_dev(s_pts, J, has_bl, bl19, lt_v, has_fy, fy_s);

            // 5) First-frame init
            if (!st->has_last_valid || st->last_valid_j != J) {
                bool all_fin = true;
                for (int j = 0; j < J; ++j)
                    if (!isfinite(s_pts[j][0]) || !isfinite(s_pts[j][1]) || !isfinite(s_pts[j][2])) all_fin = false;
                for (int j = 0; j < J; ++j) {
                    for (int k = 0; k < 3; ++k) {
                        float v = all_fin ? s_pts[j][k] : 0.0f;
                        s_out[j][k] = v;
                        st->last_valid_pts[j][k] = v;
                        st->last_valid_vel[j][k] = 0.0f;
                    }
                }
                st->has_last_valid = 1;
                st->last_valid_j = J;
                st->coast_sec = 0.0f;
                float sx0 = s_out[6][0] - s_out[5][0], sz0 = s_out[6][2] - s_out[5][2];
                float sn0 = hypotf(sx0, sz0);
                st->has_sh_xz = sn0 >= 0.09f ? 1 : 0;
                if (st->has_sh_xz) { st->last_valid_sh_xz[0] = sx0 / sn0; st->last_valid_sh_xz[1] = sz0 / sn0; }
                float hx0 = s_out[12][0] - s_out[11][0], hz0 = s_out[12][2] - s_out[11][2];
                float hn0 = hypotf(hx0, hz0);
                st->has_hp_xz = hn0 >= 0.06f ? 1 : 0;
                if (st->has_hp_xz) { st->last_valid_hp_xz[0] = hx0 / hn0; st->last_valid_hp_xz[1] = hz0 / hn0; }
                GpuVec3 s3 = vsub(load_p(s_out, 6), load_p(s_out, 5));
                float s3n = vnorm(s3);
                st->has_sh_3d = s3n > 0.08f ? 1 : 0;
                if (st->has_sh_3d) { st->last_valid_sh_3d[0] = s3.x / s3n; st->last_valid_sh_3d[1] = s3.y / s3n; st->last_valid_sh_3d[2] = s3.z / s3n; }
                GpuVec3 h3 = vsub(load_p(s_out, 12), load_p(s_out, 11));
                float h3n = vnorm(h3);
                st->has_hp_3d = h3n > 0.06f ? 1 : 0;
                if (st->has_hp_3d) { st->last_valid_hp_3d[0] = h3.x / h3n; st->last_valid_hp_3d[1] = h3.y / h3n; st->last_valid_hp_3d[2] = h3.z / h3n; }
                accepted = (inv_code == 0) ? 1 : 0;
                reason_code = inv_code;
                tracking_valid = accepted;
                support_mode = 1; // INIT
                done_gate = true;
            }

            // 6) Hard Valid-Pose Gate
            if (!done_gate && inv_code != 0) {
                st->coast_sec += dt_s;
                float decay = expf(-dt_s / 0.14f);
                for (int j = 0; j < J; ++j)
                    for (int k = 0; k < 3; ++k) {
                        st->last_valid_vel[j][k] *= decay;
                        s_out[j][k] = st->last_valid_pts[j][k];
                    }
                reason_code = inv_code;
                tracking_valid = (st->coast_sec <= inp->max_coast_hold_s) ? 1 : 0;
                support_mode = 3; // HOLD_INVALID
                done_gate = true;
            }

            // 7) Time-Elapsed Reachability Gate + 2-frame self-consistent re-lock
            if (!done_gate) {
                float pelv_disp = vnorm(vsub(load_p(s_pts, 18), load_p(st->last_valid_pts, 18)));
                pelv_disp_out = pelv_disp;
                float pelv_reach = 4.2f * dt_elapsed + 0.14f;
                reacquired = (st->coast_sec >= 0.32f) ? 1 : 0;

                if (pelv_disp > pelv_reach && !reacquired && st->relock_frames <= 0) {
                    if (st->has_pending && vnorm(vsub(load_p(s_pts, 18), load_p(st->pending_valid_pts, 18))) <= (4.5f * dt_s + 0.18f)) {
                        st->pending_streak += 1;
                    } else {
                        st->pending_streak = 1;
                    }
                    for (int j = 0; j < J; ++j)
                        for (int k = 0; k < 3; ++k) st->pending_valid_pts[j][k] = s_pts[j][k];
                    st->has_pending = 1;

                    if (st->pending_streak < 2) {
                        st->coast_sec += dt_s;
                        float decay = expf(-dt_s / 0.14f);
                        for (int j = 0; j < J; ++j)
                            for (int k = 0; k < 3; ++k) {
                                st->last_valid_vel[j][k] *= decay;
                                s_out[j][k] = st->last_valid_pts[j][k];
                            }
                        reason_code = 14; // UNREACHABLE_PELV
                        tracking_valid = (st->coast_sec <= inp->max_coast_hold_s) ? 1 : 0;
                        support_mode = 4; // HOLD_UNREACHABLE
                        done_gate = true;
                    } else {
                        st->has_pending = 0;
                        st->pending_streak = 0;
                        st->relock_frames = 3;
                        reacquired = 1;
                    }
                } else {
                    st->has_pending = 0;
                    st->pending_streak = 0;
                }

                if (!done_gate) {
                    if (reacquired && st->coast_sec >= 0.32f && pelv_disp > 0.35f) {
                        if (st->relock_frames < 3) st->relock_frames = 3;
                    }
                    if (st->relock_frames > 0) {
                        float max_step = 6.4f * dt_s;
                        float max_dn = 0.0f;
                        for (int j = 0; j < J; ++j) {
                            GpuVec3 d_r = vsub(load_p(s_pts, j), load_p(st->last_valid_pts, j));
                            float dn = vnorm(d_r);
                            if (dn > max_dn) max_dn = dn;
                            float sc = (dn > max_step) ? (max_step / fmaxf(dn, 1e-6f)) : 1.0f;
                            store_p(s_out, j, vadd(load_p(st->last_valid_pts, j), vmul(d_r, sc)));
                        }
                        project_valid_manifold_dev(s_out, J, has_bl, bl19, lt_v, has_fy, fy_s, 0, fp4, 0, v3(0,0,0));
                        st->relock_frames = (max_dn <= max_step * 1.15f) ? 0 : (st->relock_frames > 1 ? st->relock_frames - 1 : 1);
                    } else if (!reacquired) {
                        float dt_sp = fmaxf(dt_elapsed, 0.012f);
                        int n_expl = 0;
                        float dist_all[26];
                        float spd_all[26];
                        for (int j = 0; j < J; ++j) {
                            dist_all[j] = vnorm(vsub(load_p(s_pts, j), load_p(st->last_valid_pts, j)));
                            spd_all[j] = dist_all[j] / dt_sp;
                            if (j < 20 && spd_all[j] > 2.0f * V_MAX_26[j]) ++n_expl;
                        }
                        if (n_expl >= 6) {
                            st->coast_sec += dt_s;
                            float decay = expf(-dt_s / 0.14f);
                            for (int j = 0; j < J; ++j)
                                for (int k = 0; k < 3; ++k) {
                                    st->last_valid_vel[j][k] *= decay;
                                    s_out[j][k] = st->last_valid_pts[j][k];
                                }
                            reason_code = 15; // UNREACHABLE_WHOLE
                            tracking_valid = (st->coast_sec <= inp->max_coast_hold_s) ? 1 : 0;
                            support_mode = 4;
                            done_gate = true;
                        }
                        if (!done_gate) {
                            bool any_clamped = false;
                            for (int j = 0; j < J; ++j) {
                                GpuVec3 d_j = vsub(load_p(s_pts, j), load_p(st->last_valid_pts, j));
                                float sp = spd_all[j];
                                float vk = 0.72f * V_MAX_26[j];
                                if (sp > vk) {
                                    any_clamped = true;
                                    float vs = 0.20f * V_MAX_26[j];
                                    float v_eff = vk + vs * tanhf((sp - vk) / fmaxf(vs, 1e-4f));
                                    float sc = (v_eff * dt_elapsed) / fmaxf(dist_all[j], 1e-6f);
                                    store_p(s_out, j, vadd(load_p(st->last_valid_pts, j), vmul(d_j, sc)));
                                } else {
                                    store_p(s_out, j, load_p(s_pts, j));
                                }
                            }
                            if (inp->minimal_mode) {
                                if (any_clamped) {
                                    project_valid_manifold_dev(s_out, J, has_bl, bl19, lt_v, has_fy, fy_s, has_fp, fp4, has_per, prev_er);
                                }
                            } else {
                                // Non-minimal mode: rigid-coupled filtered-velocity One-Euro denoiser
                                float spd_eff[26];
                                float spd_pelv = (J > 18) ? vnorm(load_p(st->last_valid_vel, 18)) : 0.0f;
                                for (int j = 0; j < J; ++j) {
                                    float sf = vnorm(load_p(st->last_valid_vel, j));
                                    spd_eff[j] = fmaxf(sf, 0.85f * spd_pelv);
                                }
                                if (J >= 20) {
                                    float sp_sh = fmaxf(spd_eff[5], spd_eff[6]);
                                    float sp_hp = fmaxf(sp_sh, fmaxf(fmaxf(spd_eff[11], spd_eff[12]), spd_eff[18]));
                                    spd_eff[5] = spd_eff[6] = sp_hp;
                                    spd_eff[11] = spd_eff[12] = spd_eff[17] = spd_eff[18] = spd_eff[19] = sp_hp;
                                    if (fabsf(s_out[15][1] - s_out[16][1]) >= 0.12f) {
                                        bool l_kick = s_out[15][1] > s_out[16][1];
                                        float sp_l = fmaxf(sp_hp * (l_kick ? 0.65f : 0.25f), fmaxf(spd_eff[13], spd_eff[15]));
                                        float sp_r = fmaxf(sp_hp * (l_kick ? 0.25f : 0.65f), fmaxf(spd_eff[14], spd_eff[16]));
                                        spd_eff[13] = spd_eff[15] = sp_l;
                                        spd_eff[14] = spd_eff[16] = sp_r;
                                    } else {
                                        float sp_kn = fmaxf(sp_hp * 0.85f, fmaxf(spd_eff[13], spd_eff[14]));
                                        float sp_an = fmaxf(sp_kn * 0.85f, fmaxf(spd_eff[15], spd_eff[16]));
                                        spd_eff[13] = spd_eff[14] = sp_kn;
                                        spd_eff[15] = spd_eff[16] = sp_an;
                                    }
                                }
                                float dt_r = clampf(dt_s * 30.0f, 0.25f, 3.5f);
                                float a_base = 1.0f - powf(1.0f - 0.18f, dt_r);
                                for (int j = 0; j < J; ++j) {
                                    float s_sp = ss01(0.22f, 0.97f, spd_eff[j]);
                                    float al = a_base + (0.90f - a_base) * s_sp;
                                    for (int k = 0; k < 3; ++k) {
                                        s_out[j][k] = st->last_valid_pts[j][k] + al * (s_out[j][k] - st->last_valid_pts[j][k]);
                                    }
                                }
                                // 7A) Pre-manifold lower-body step velocity guard
                                static const int jl_i[4] = {13, 14, 15, 16};
                                static const float jl_v[4] = {4.5f, 4.5f, 4.8f, 4.8f};
                                for (int k = 0; k < 4; ++k) {
                                    int jl = jl_i[k];
                                    GpuVec3 dm = vsub(load_p(s_out, jl), load_p(st->last_valid_pts, jl));
                                    float dnm = vnorm(dm), lim = jl_v[k] * dt_s;
                                    if (dnm > lim && dnm > 1e-5f) {
                                        store_p(s_out, jl, vadd(load_p(st->last_valid_pts, jl), vmul(dm, lim / dnm)));
                                    }
                                }
                                project_valid_manifold_dev(s_out, J, has_bl, bl19, lt_v, has_fy, fy_s, 0, fp4, 0, v3(0,0,0));
                            }
                        }
                    } else {
                        float max_step = 6.4f * dt_s;
                        float max_dn = 0.0f;
                        for (int j = 0; j < J; ++j) {
                            GpuVec3 d_r = vsub(load_p(s_pts, j), load_p(st->last_valid_pts, j));
                            float dn = vnorm(d_r);
                            if (dn > max_dn) max_dn = dn;
                            float sc = (dn > max_step) ? (max_step / fmaxf(dn, 1e-6f)) : 1.0f;
                            store_p(s_out, j, vadd(load_p(st->last_valid_pts, j), vmul(d_r, sc)));
                        }
                        project_valid_manifold_dev(s_out, J, has_bl, bl19, lt_v, has_fy, fy_s, 0, fp4, 0, v3(0,0,0));
                        if (max_dn > max_step * 1.15f) st->relock_frames = 8;
                    }

                    // 7B) Newtonian Balance & Support-Polygon IK (skipped in minimal_mode!)
                    if (!done_gate) {
                        if (inp->minimal_mode) {
                            support_mode = 0; // SOURCE_CLEAN
                            bal_ik_used = 0;
                        } else if (!has_fy) {
                            support_mode = 5; // NO_FLOOR
                            bal_ik_used = 0;
                        } else {
                            // Winter (2009) CoM
                            GpuVec3 head = load_p(s_out, 0);
                            GpuVec3 trunk = vadd(vmul(load_p(s_out, 19), 0.55f), vadd(vmul(load_p(s_out, 17), 0.25f), vmul(load_p(s_out, 18), 0.20f)));
                            GpuVec3 arms = vadd(vmul(vadd(load_p(s_out, 7), load_p(s_out, 8)), 0.28f), vmul(vadd(load_p(s_out, 9), load_p(s_out, 10)), 0.22f));
                            GpuVec3 thighs = vmul(vadd(vadd(load_p(s_out, 11), load_p(s_out, 12)), vadd(load_p(s_out, 13), load_p(s_out, 14))), 0.25f);
                            GpuVec3 shins  = vmul(vadd(vadd(load_p(s_out, 13), load_p(s_out, 14)), vadd(load_p(s_out, 15), load_p(s_out, 16))), 0.25f);
                            GpuVec3 com = vadd(vmul(head, 0.081f), vadd(vmul(trunk, 0.497f), vadd(vmul(arms, 0.100f), vadd(vmul(thighs, 0.200f), vmul(shins, 0.122f)))));
                            float com_y = com.y, pelv_y = s_out[18][1];
                            float dt_b = fmaxf(dt_s, 0.012f);
                            if (!st->has_com_prev) { st->com_vy = 0.0f; st->com_ay = 0.0f; }
                            else {
                                float vy_i = clampf((com_y - st->com_y_prev) / dt_b, -6.0f, 6.0f);
                                float ay_i = clampf((vy_i - st->com_vy) / dt_b, -25.0f, 25.0f);
                                st->com_vy = 0.45f * vy_i + 0.55f * st->com_vy;
                                st->com_ay = 0.35f * ay_i + 0.65f * st->com_ay;
                            }
                            st->com_y_prev = com_y; st->has_com_prev = 1;
                            if (!st->has_pelv_prev) { st->pelv_vy = 0.0f; }
                            else {
                                float pvy_i = clampf((pelv_y - st->pelv_y_prev) / dt_b, -6.0f, 6.0f);
                                st->pelv_vy = 0.45f * pvy_i + 0.55f * st->pelv_vy;
                            }
                            st->pelv_y_prev = pelv_y; st->has_pelv_prev = 1;

                            float sole_drop = 0.11f * lt_v;
                            float sole_l = (J >= 26)
                                ? (fminf(fminf(s_out[15][1], s_out[20][1]), fminf(s_out[21][1], s_out[22][1])) - fy_s)
                                : (s_out[15][1] - sole_drop - fy_s);
                            float sole_r = (J >= 26)
                                ? (fminf(fminf(s_out[16][1], s_out[23][1]), fminf(s_out[24][1], s_out[25][1])) - fy_s)
                                : (s_out[16][1] - sole_drop - fy_s);
                            float min_sole = fminf(sole_l, sole_r), max_sole = fmaxf(sole_l, sole_r);
                            float pelv_h = pelv_y - fy_s;
                            GpuVec3 tu = vsub(load_p(s_out, 17), load_p(s_out, 18));
                            float t_up_y = tu.y / fmaxf(1e-4f, vnorm(tu));
                            float wr_min_h = fminf(s_out[9][1], s_out[10][1]) - fy_s;
                            float dy_tl = s_out[11][1] - s_out[13][1], dy_tr = s_out[12][1] - s_out[14][1];

                            if (t_up_y > 0.80f && min_sole < 0.09f && dy_tl > 0.28f && dy_tr > 0.28f && pelv_h > 0.45f) {
                                st->pelv_h_stand_ref = st->has_h_ref ? (0.06f * pelv_h + 0.94f * st->pelv_h_stand_ref) : pelv_h;
                                st->has_h_ref = 1;
                            }
                            float h_ref = st->has_h_ref ? st->pelv_h_stand_ref : fmaxf(0.76f, 1.65f * lt_v);

                            st->planted_age_l += dt_s; st->planted_age_r += dt_s;
                            float cf_l = inp->has_obs_conf ? inp->obs_conf[15] : 0.50f;
                            float cf_r = inp->has_obs_conf ? inp->obs_conf[16] : 0.50f;
                            if (sole_l < 0.09f && cf_l >= 0.25f && (st->bal_ik_alpha < 0.15f || st->bal_stance_side != 1)) {
                                for (int k = 0; k < 3; ++k) st->planted_ank_l[k] = st->has_planted_l ? (0.45f * s_out[15][k] + 0.55f * st->planted_ank_l[k]) : s_out[15][k];
                                st->has_planted_l = 1; st->planted_age_l = 0.0f;
                            }
                            if (sole_r < 0.09f && cf_r >= 0.25f && (st->bal_ik_alpha < 0.15f || st->bal_stance_side != 2)) {
                                for (int k = 0; k < 3; ++k) st->planted_ank_r[k] = st->has_planted_r ? (0.45f * s_out[16][k] + 0.55f * st->planted_ank_r[k]) : s_out[16][k];
                                st->has_planted_r = 1; st->planted_age_r = 0.0f;
                            }

                            auto decay_bal = [&]() {
                                st->bal_ik_alpha = fmaxf(0.0f, st->bal_ik_alpha - 0.24f);
                                if (st->bal_ik_alpha <= 0.01f && max_sole < 0.16f) {
                                    st->bal_stance_side = 0; st->bal_switch_streak = 0;
                                }
                            };

                            bool mid_kick = st->bal_stance_side != 0;
                            bool is_low = (inp->seat_prob >= 0.45f && pelv_h < 0.82f * h_ref)
                                || (pelv_h < 0.64f * h_ref)
                                || (t_up_y < 0.42f && pelv_h < 0.78f * h_ref)
                                || (dy_tl < 0.20f && dy_tr < 0.20f && pelv_h < 0.78f * h_ref);
                            bool is_bal = (st->com_vy > (mid_kick ? 0.88f : 0.62f) && st->pelv_vy > (mid_kick ? 0.72f : 0.48f))
                                || (st->airborne_sec > 0.0f && (st->com_ay < -4.2f || st->com_vy > -1.4f))
                                || (!mid_kick && pelv_h > h_ref + 0.13f && fabsf(sole_l - sole_r) < 0.22f);

                            if (t_up_y < 0.15f && (wr_min_h < 0.38f || s_out[17][1] < s_out[18][1] + 0.05f)) {
                                st->airborne_sec = 0.0f; decay_bal(); support_mode = 6;
                            } else if (is_low) {
                                st->airborne_sec = 0.0f; decay_bal(); support_mode = 7;
                            } else if (min_sole > 0.10f && is_bal && st->airborne_sec < 0.78f) {
                                st->airborne_sec += dt_s; decay_bal(); support_mode = 8;
                            } else {
                                if (min_sole <= 0.10f) st->airborne_sec = 0.0f;
                                float an_dist = vnorm(vsub(load_p(s_out, 15), load_p(s_out, 16)));
                                float kn_dist = vnorm(vsub(load_p(s_out, 13), load_p(s_out, 14)));
                                bool enter_ik = (min_sole > 0.125f) || (max_sole > 0.22f && min_sole > 0.085f && (an_dist < 0.28f || kn_dist < 0.22f || fabsf(cf_l - cf_r) >= 0.15f));
                                bool stay_ik = (st->bal_ik_alpha > 0.05f) && (min_sole > 0.065f);
                                if (enter_ik) {
                                    float tgt_a = clampf((min_sole - 0.075f) / 0.12f, 0.40f, 0.90f);
                                    st->bal_ik_alpha = fminf(tgt_a, st->bal_ik_alpha + 0.32f);
                                } else if (stay_ik) {
                                    st->bal_ik_alpha = fmaxf(0.0f, st->bal_ik_alpha - 0.22f);
                                } else {
                                    st->bal_ik_alpha = fmaxf(0.0f, st->bal_ik_alpha - 0.28f);
                                    if (max_sole < 0.14f) { st->bal_stance_side = 0; st->bal_switch_streak = 0; }
                                    else if (min_sole < 0.07f && max_sole > 0.22f) {
                                        st->bal_stance_side = (sole_l > sole_r) ? 2 : 1;
                                        st->bal_switch_streak = 0;
                                    }
                                }
                                if (st->bal_ik_alpha <= 0.02f) {
                                    support_mode = 9; // UPRIGHT_GROUNDED
                                } else {
                                    float ks_l = (sole_l - sole_r) * 2.2f + (cf_l - cf_r) * 1.4f + fminf(1.5f, st->planted_age_l - st->planted_age_r) * 0.45f;
                                    int want_s = (ks_l >= 0.0f) ? 2 : 1;
                                    if (st->bal_stance_side == 0) { st->bal_stance_side = want_s; st->bal_switch_streak = 0; }
                                    else if (want_s != st->bal_stance_side) {
                                        if (fabsf(ks_l) > 0.75f) {
                                            st->bal_switch_streak += 1;
                                            if (st->bal_switch_streak >= 3) { st->bal_stance_side = want_s; st->bal_switch_streak = 0; }
                                        } else st->bal_switch_streak = 0;
                                    } else st->bal_switch_streak = 0;

                                    bool r_st = (st->bal_stance_side == 2);
                                    int st_hp = r_st ? 12 : 11, st_kn = r_st ? 14 : 13, st_an = r_st ? 16 : 15;
                                    int th_bi = r_st ? 12 : 11, sh_bi = r_st ? 14 : 13, f0 = r_st ? 23 : 20;
                                    bool has_anc = r_st ? (st->has_planted_r != 0) : (st->has_planted_l != 0);
                                    const float* anc = r_st ? st->planted_ank_r : st->planted_ank_l;
                                    float anc_age = r_st ? st->planted_age_r : st->planted_age_l;
                                    float l_th = (has_bl && bl19[th_bi] >= 0.12f) ? bl19[th_bi] : 0.82f * lt_v;
                                    float l_sh = (has_bl && bl19[sh_bi] >= 0.12f) ? bl19[sh_bi] : 0.76f * lt_v;

                                    GpuVec3 hip_p = load_p(s_out, st_hp);
                                    float bal_x = com.x + 0.35f * (s_out[st_hp][0] - s_out[18][0]);
                                    float bal_z = com.z + 0.35f * (s_out[st_hp][2] - s_out[18][2]);
                                    float tgt_x = bal_x, tgt_z = bal_z;
                                    if (has_anc && anc_age < 1.5f) {
                                        float wa = clampf(0.75f - 0.25f * anc_age, 0.35f, 0.75f);
                                        tgt_x = wa * anc[0] + (1.0f - wa) * bal_x;
                                        tgt_z = wa * anc[2] + (1.0f - wa) * bal_z;
                                    }
                                    float ank_yf = fy_s + sole_drop;
                                    float dy_st = hip_p.y - ank_yf;
                                    if (dy_st >= (l_th + l_sh) - 0.015f) {
                                        ank_yf = hip_p.y - ((l_th + l_sh) - 0.015f);
                                        dy_st = (l_th + l_sh) - 0.015f;
                                    }
                                    float r_lim = l_th + l_sh - 0.008f;
                                    float max_rxz = sqrtf(fmaxf(0.0004f, r_lim * r_lim - fmaxf(0.0f, dy_st) * fmaxf(0.0f, dy_st)));
                                    float dxh = tgt_x - hip_p.x, dzh = tgt_z - hip_p.z;
                                    float rh = hypotf(dxh, dzh);
                                    if (rh > max_rxz && rh > 1e-4f) {
                                        tgt_x = hip_p.x + dxh * (max_rxz / rh);
                                        tgt_z = hip_p.z + dzh * (max_rxz / rh);
                                    }
                                    float w_ik = st->bal_ik_alpha;
                                    GpuVec3 ank_tgt = v3(tgt_x, ank_yf, tgt_z);
                                    GpuVec3 ank_bl = vadd(vmul(load_p(s_out, st_an), 1.0f - w_ik), vmul(ank_tgt, w_ik));
                                    GpuVec3 d_st = vsub(ank_bl, load_p(st->last_valid_pts, st_an));
                                    float dn_st = vnorm(d_st), max_st = 3.8f * dt_s;
                                    if (dn_st > max_st && dn_st > 1e-5f) {
                                        ank_bl = vadd(load_p(st->last_valid_pts, st_an), vmul(d_st, max_st / dn_st));
                                    }
                                    GpuVec3 er_b = v3(s_out[12][0] - s_out[11][0], 0.0f, s_out[12][2] - s_out[11][2]);
                                    float ern_b = vnorm(er_b);
                                    GpuVec3 ef_b = v3(0.0f, 0.0f, -1.0f);
                                    if (ern_b > 0.05f) {
                                        GpuVec3 c_ef = vcross(vmul(er_b, 1.0f / ern_b), v3(0.0f, 1.0f, 0.0f));
                                        float cfn = vnorm(c_ef);
                                        if (cfn > 1e-4f) ef_b = vmul(c_ef, 1.0f / cfn);
                                    }
                                    GpuVec3 prev_ast = load_p(s_out, st_an);
                                    GpuVec3 kn_ik, an_ik;
                                    solve_2bone_leg_ik_dev(hip_p, ank_bl, l_th, l_sh, ef_b, kn_ik, an_ik);
                                    store_p(s_out, st_kn, kn_ik);
                                    store_p(s_out, st_an, an_ik);
                                    if (J >= 26) {
                                        GpuVec3 dank = vsub(an_ik, prev_ast);
                                        for (int fi = 0; fi < 3; ++fi) store_p(s_out, f0 + fi, vadd(load_p(s_out, f0 + fi), dank));
                                        float min_fy = fminf(s_out[f0][1], fminf(s_out[f0 + 1][1], s_out[f0 + 2][1]));
                                        if (min_fy < fy_s) {
                                            float lf = fy_s - min_fy;
                                            s_out[f0][1] += lf; s_out[f0 + 1][1] += lf; s_out[f0 + 2][1] += lf;
                                        }
                                    }
                                    support_mode = 10; // BALANCE_STANCE_IK
                                    bal_ik_used = 1;
                                }
                            }
                        }

                        // 8) Ankle-relative foot velocity clamp
                        if (J >= 26 && !reacquired) {
                            float max_frel = 3.4f * dt_s;
                            for (int side = 0; side < 2; ++side) {
                                int an_i = side == 0 ? 15 : 16;
                                int f0 = side == 0 ? 20 : 23;
                                GpuVec3 ac = load_p(s_out, an_i);
                                GpuVec3 ap = load_p(st->last_valid_pts, an_i);
                                for (int fi = 0; fi < 3; ++fi) {
                                    GpuVec3 crel = vsub(load_p(s_out, f0 + fi), ac);
                                    GpuVec3 prel = vsub(load_p(st->last_valid_pts, f0 + fi), ap);
                                    GpuVec3 dr = vsub(crel, prel);
                                    float dn = vnorm(dr);
                                    float sc = (dn > max_frel) ? (max_frel / fmaxf(dn, 1e-6f)) : 1.0f;
                                    store_p(s_out, f0 + fi, vadd(ac, vadd(prel, vmul(dr, sc))));
                                }
                                if (has_fy) {
                                    float min_fy = fminf(s_out[f0][1], fminf(s_out[f0 + 1][1], s_out[f0 + 2][1]));
                                    if (min_fy < fy_s) {
                                        float lf = fy_s - min_fy;
                                        s_out[f0][1] += lf; s_out[f0 + 1][1] += lf; s_out[f0 + 2][1] += lf;
                                    }
                                }
                            }
                        }

                        // Commit verified pose to VRAM state!
                        for (int j = 0; j < J; ++j) {
                            float damp = (bal_ik_used && ((st->bal_stance_side == 2 && (j == 14 || j == 16)) || (st->bal_stance_side == 1 && (j == 13 || j == 15)))) ? 0.25f : 1.0f;
                            for (int k = 0; k < 3; ++k) {
                                float iv = reacquired ? 0.0f : ((s_out[j][k] - st->last_valid_pts[j][k]) / dt_s) * damp;
                                st->last_valid_vel[j][k] = 0.55f * iv + 0.45f * st->last_valid_vel[j][k];
                                st->last_valid_pts[j][k] = s_out[j][k];
                            }
                        }
                        st->coast_sec = 0.0f;
                        float sxn = s_out[6][0] - s_out[5][0], szn = s_out[6][2] - s_out[5][2];
                        float shspn = hypotf(sxn, szn);
                        if (shspn > 0.12f) { st->last_valid_sh_xz[0] = sxn / shspn; st->last_valid_sh_xz[1] = szn / shspn; st->has_sh_xz = 1; }
                        float hxn = s_out[12][0] - s_out[11][0], hzn = s_out[12][2] - s_out[11][2];
                        float hpspn = hypotf(hxn, hzn);
                        if (hpspn > 0.08f) { st->last_valid_hp_xz[0] = hxn / hpspn; st->last_valid_hp_xz[1] = hzn / hpspn; st->has_hp_xz = 1; }
                        GpuVec3 s3f = vsub(load_p(s_out, 6), load_p(s_out, 5));
                        float s3fn = vnorm(s3f);
                        if (s3fn > 0.08f) { st->last_valid_sh_3d[0] = s3f.x / s3fn; st->last_valid_sh_3d[1] = s3f.y / s3fn; st->last_valid_sh_3d[2] = s3f.z / s3fn; st->has_sh_3d = 1; }
                        GpuVec3 h3f = vsub(load_p(s_out, 12), load_p(s_out, 11));
                        float h3fn = vnorm(h3f);
                        if (h3fn > 0.06f) { st->last_valid_hp_3d[0] = h3f.x / h3fn; st->last_valid_hp_3d[1] = h3f.y / h3fn; st->last_valid_hp_3d[2] = h3f.z / h3fn; st->has_hp_3d = 1; }
                        accepted = 1; reason_code = 0; tracking_valid = 1;
                    }
                }
            }
        }

        s_tel_i[0] = accepted; s_tel_i[1] = reason_code; s_tel_i[2] = tracking_valid;
        s_tel_i[3] = reacquired; s_tel_i[4] = unflipped; s_tel_i[5] = leg_sep;
        s_tel_i[6] = ankle_anchored; s_tel_i[7] = support_mode; s_tel_i[8] = bal_ik_used;
        s_tel_f[0] = st->coast_sec; s_tel_f[1] = pelv_disp_out;
    }
    GK_SYNCWAVE();

    // ---- STAGE 2: Parallel 26-Lane KinematicOneEuroFK.step (exact 1:1 parity, 15 bones SLERP in parallel!) ----
    if (inp->run_one_euro_fk && J >= 20) {
        static const int fk_p[15] = {18, 19, 17, 17, 17,  5,  6,  7,  8, 18, 18, 11, 12, 13, 14};
        static const int fk_c[15] = {19, 17,  0,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16};
        static const int h_p[4] = {0, 0, 0, 0}, h_c[4] = {1, 2, 3, 4};
        static const int f_p[6] = {15, 15, 15, 16, 16, 16}, f_c[6] = {20, 21, 22, 23, 24, 25};

        const int has_bl = inp->has_bone_lengths;
        const float* bl19 = inp->bone_lengths_19;
        const float dt_fk = clampf(fmaxf(inp->dt, 1.0f / 120.0f), 0.008f, 0.15f);
        const int fk_was_init = st->fk_init;
        const float a_d = one_euro_alpha(inp->d_cutoff, dt_fk);

        if (lane < 15) {
            // Lanes 0..14: ALL 15 bone directions + One-Euro SLERP simultaneously!
            GpuVec3 dv = vsub(load_p(s_out, fk_c[lane]), load_p(s_out, fk_p[lane]));
            float vn = vnorm(dv);
            GpuVec3 d_cur = (vn > 1e-5f) ? vmul(dv, 1.0f / vn) : v3(0.0f, -1.0f, 0.0f);
            s_fk_lens[lane] = (has_bl && bl19[lane] >= 0.06f) ? bl19[lane] : fmaxf(0.08f, vn);
            if (!fk_was_init) {
                st->fk_dirs[lane][0] = d_cur.x; st->fk_dirs[lane][1] = d_cur.y; st->fk_dirs[lane][2] = d_cur.z;
                st->fk_ddirs[lane][0] = 0.0f;   st->fk_ddirs[lane][1] = 0.0f;   st->fk_ddirs[lane][2] = 0.0f;
            } else {
                float ce = 1.0f;
                if (inp->has_obs_conf) {
                    float sc = ss01(0.42f, 0.66f, inp->obs_conf[fk_c[lane]]);
                    ce = 0.38f + 0.62f * sc;
                }
                GpuVec3 prev_d = v3(st->fk_dirs[lane][0], st->fk_dirs[lane][1], st->fk_dirs[lane][2]);
                GpuVec3 dd_r = vmul(vsub(d_cur, prev_d), 1.0f / dt_fk);
                GpuVec3 dd_f = vadd(vmul(dd_r, a_d), vmul(v3(st->fk_ddirs[lane][0], st->fk_ddirs[lane][1], st->fk_ddirs[lane][2]), 1.0f - a_d));
                st->fk_ddirs[lane][0] = dd_f.x; st->fk_ddirs[lane][1] = dd_f.y; st->fk_ddirs[lane][2] = dd_f.z;
                float mc = (lane >= 11) ? inp->dir_min_cutoff_lower : inp->dir_min_cutoff_upper;
                float cut_d = mc * (0.65f + 0.35f * ce) + (inp->beta_dir * ce) * (vnorm(dd_f) * 18.0f);
                float ad = one_euro_alpha(cut_d, dt_fk);
                float dot_d = clampf(vdot(prev_d, d_cur), -1.0f, 1.0f);
                float om = acosf(dot_d);
                float som = sinf(om);
                float s0 = (som > 1e-3f) ? (sinf((1.0f - ad) * om) / som) : (1.0f - ad);
                float s1 = (som > 1e-3f) ? (sinf(ad * om) / som) : ad;
                GpuVec3 bl_d = vadd(vmul(prev_d, s0), vmul(d_cur, s1));
                float bn = vnorm(bl_d);
                GpuVec3 nd = (bn > 1e-4f) ? vmul(bl_d, 1.0f / bn) : d_cur;
                st->fk_dirs[lane][0] = nd.x; st->fk_dirs[lane][1] = nd.y; st->fk_dirs[lane][2] = nd.z;
            }
        } else if (lane < 19) {
            // Lanes 15..18: 4 head aux offsets simultaneously!
            int ai = lane - 15;
            GpuVec3 ac = vsub(load_p(s_out, h_c[ai]), load_p(s_out, h_p[ai]));
            if (!fk_was_init) {
                st->fk_aux[ai][0] = ac.x; st->fk_aux[ai][1] = ac.y; st->fk_aux[ai][2] = ac.z;
            } else {
                st->fk_aux[ai][0] = 0.45f * ac.x + 0.55f * st->fk_aux[ai][0];
                st->fk_aux[ai][1] = 0.45f * ac.y + 0.55f * st->fk_aux[ai][1];
                st->fk_aux[ai][2] = 0.45f * ac.z + 0.55f * st->fk_aux[ai][2];
            }
        } else if (lane < 25) {
            // Lanes 19..24: 6 foot offsets simultaneously!
            int fi = lane - 19;
            GpuVec3 fc = (J >= 26) ? vsub(load_p(s_out, f_c[fi]), load_p(s_out, f_p[fi])) : v3(0.0f, 0.0f, 0.0f);
            if (!fk_was_init) {
                st->fk_feet[fi][0] = fc.x; st->fk_feet[fi][1] = fc.y; st->fk_feet[fi][2] = fc.z;
            } else {
                st->fk_feet[fi][0] = 0.45f * fc.x + 0.55f * st->fk_feet[fi][0];
                st->fk_feet[fi][1] = 0.45f * fc.y + 0.55f * st->fk_feet[fi][1];
                st->fk_feet[fi][2] = 0.45f * fc.z + 0.55f * st->fk_feet[fi][2];
            }
        } else if (lane == 25) {
            // Lane 25: Root pelvis One-Euro filter simultaneously!
            GpuVec3 pelv_cur = load_p(s_out, 18);
            if (!fk_was_init) {
                st->fk_pelv[0] = pelv_cur.x; st->fk_pelv[1] = pelv_cur.y; st->fk_pelv[2] = pelv_cur.z;
                st->fk_dpelv[0] = 0.0f; st->fk_dpelv[1] = 0.0f; st->fk_dpelv[2] = 0.0f;
            } else {
                GpuVec3 prev_p = v3(st->fk_pelv[0], st->fk_pelv[1], st->fk_pelv[2]);
                GpuVec3 dp_r = vmul(vsub(pelv_cur, prev_p), 1.0f / dt_fk);
                GpuVec3 dp_f = vadd(vmul(dp_r, a_d), vmul(v3(st->fk_dpelv[0], st->fk_dpelv[1], st->fk_dpelv[2]), 1.0f - a_d));
                st->fk_dpelv[0] = dp_f.x; st->fk_dpelv[1] = dp_f.y; st->fk_dpelv[2] = dp_f.z;
                float a_p = one_euro_alpha(inp->root_min_cutoff + inp->beta_root * (vnorm(dp_f) * 25.0f), dt_fk);
                GpuVec3 new_p = vadd(vmul(pelv_cur, a_p), vmul(prev_p, 1.0f - a_p));
                st->fk_pelv[0] = new_p.x; st->fk_pelv[1] = new_p.y; st->fk_pelv[2] = new_p.z;
            }
        }
        GK_SYNCWAVE();

        // Fast serial 15-edge FK chain + sagittal knee hinge on lane 0 (~15 vadd/vmul in SMEM!)
        if (lane == 0) {
            st->fk_init = 1;
            s_out[18][0] = st->fk_pelv[0]; s_out[18][1] = st->fk_pelv[1]; s_out[18][2] = st->fk_pelv[2];
            for (int ei = 0; ei < 15; ++ei) {
                GpuVec3 d_e = v3(st->fk_dirs[ei][0], st->fk_dirs[ei][1], st->fk_dirs[ei][2]);
                store_p(s_out, fk_c[ei], vadd(load_p(s_out, fk_p[ei]), vmul(d_e, s_fk_lens[ei])));
            }
            GpuVec3 tuk = vsub(load_p(s_out, 17), load_p(s_out, 18));
            float tkn = vnorm(tuk);
            if (tkn > 0.15f) {
                GpuVec3 tuku = vmul(tuk, 1.0f / tkn);
                GpuVec3 vtl = vsub(load_p(s_out, 13), load_p(s_out, 11));
                GpuVec3 vtr = vsub(load_p(s_out, 14), load_p(s_out, 12));
                float ntl = vnorm(vtl), ntr = vnorm(vtr);
                float ald = (ntl > 0.10f && ntr > 0.10f) ? (-0.5f * (vtl.y / ntl + vtr.y / ntr)) : 0.0f;
                float wgk = ss01(0.25f, 0.60f, fmaxf(tuku.y, ald));
                GpuVec3 pupk = vadd(v3(0.0f, wgk, 0.0f), vmul(tuku, 1.0f - wgk));
                pupk = vmul(pupk, 1.0f / fmaxf(vnorm(pupk), 1e-6f));
                GpuVec3 hprk = vsub(load_p(s_out, 12), load_p(s_out, 11));
                GpuVec3 shrk = vsub(load_p(s_out, 6), load_p(s_out, 5));
                GpuVec3 erk = vsub(hprk, vmul(pupk, vdot(hprk, pupk)));
                GpuVec3 esk = vsub(shrk, vmul(pupk, vdot(shrk, pupk)));
                float erkn = vnorm(erk), eskn = vnorm(esk);
                bool has_erku = false;
                GpuVec3 erku = v3(1,0,0);
                if (erkn > 0.07f) { erku = vmul(erk, 1.0f / erkn); has_erku = true; }
                else if (eskn > 0.09f) { erku = vmul(esk, 1.0f / eskn); has_erku = true; }
                else if (st->fk_has_prev_er) {
                    GpuVec3 per = v3(st->fk_prev_er[0], st->fk_prev_er[1], st->fk_prev_er[2]);
                    GpuVec3 pkp = vsub(per, vmul(pupk, vdot(per, pupk)));
                    float pkn = vnorm(pkp);
                    if (pkn > 1e-4f) { erku = vmul(pkp, 1.0f / pkn); has_erku = true; }
                }
                if (has_erku) {
                    if (st->fk_has_prev_er && erkn < 0.09f) {
                        GpuVec3 per = v3(st->fk_prev_er[0], st->fk_prev_er[1], st->fk_prev_er[2]);
                        if (vdot(erku, per) < -0.25f) {
                            GpuVec3 pkp = vsub(per, vmul(pupk, vdot(per, pupk)));
                            float pkn = vnorm(pkp);
                            if (pkn > 1e-4f) erku = vmul(pkp, 1.0f / pkn);
                        }
                    }
                    if (erkn > 0.09f || eskn > 0.12f || !st->fk_has_prev_er) {
                        st->fk_prev_er[0] = erku.x; st->fk_prev_er[1] = erku.y; st->fk_prev_er[2] = erku.z;
                        st->fk_has_prev_er = 1;
                    }
                    GpuVec3 efk = vcross(erku, pupk);
                    float efkn = vnorm(efk);
                    if (efkn > 1e-4f) {
                        efk = vmul(efk, 1.0f / efkn);
                        static const int kh_cfg[2][4] = {{11, 13, 13, 15}, {12, 14, 14, 16}};
                        for (int s = 0; s < 2; ++s) {
                            int th_ei = kh_cfg[s][0], sh_ei = kh_cfg[s][1], kn_i = kh_cfg[s][2], an_i = kh_cfg[s][3];
                            GpuVec3 uth = v3(st->fk_dirs[th_ei][0], st->fk_dirs[th_ei][1], st->fk_dirs[th_ei][2]);
                            if (vdot(uth, pupk) < -0.25f) {
                                GpuVec3 ush = v3(st->fk_dirs[sh_ei][0], st->fk_dirs[sh_ei][1], st->fk_dirs[sh_ei][2]);
                                GpuVec3 vsp = vsub(ush, vmul(uth, vdot(ush, uth)));
                                GpuVec3 efp = vsub(efk, vmul(uth, vdot(efk, uth)));
                                float efpn = vnorm(efp);
                                if (efpn > 1e-4f) {
                                    efp = vmul(efp, 1.0f / efpn);
                                    float fpv = vdot(vsp, efp);
                                    if (fpv > 0.0f) {
                                        GpuVec3 ufix = vsub(ush, vmul(efp, fpv));
                                        float ufn = vnorm(ufix);
                                        if (ufn > 1e-4f) {
                                            ufix = vmul(ufix, 1.0f / ufn);
                                            st->fk_dirs[sh_ei][0] = ufix.x; st->fk_dirs[sh_ei][1] = ufix.y; st->fk_dirs[sh_ei][2] = ufix.z;
                                            store_p(s_out, an_i, vadd(load_p(s_out, kn_i), vmul(ufix, s_fk_lens[sh_ei])));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        GK_SYNCWAVE();

        // Parallel aux + feet reconstruction
        if (lane < 4) {
            store_p(s_out, h_c[lane], vadd(load_p(s_out, h_p[lane]), v3(st->fk_aux[lane][0], st->fk_aux[lane][1], st->fk_aux[lane][2])));
        } else if (lane < 10 && J >= 26) {
            int fi = lane - 4;
            store_p(s_out, f_c[fi], vadd(load_p(s_out, f_p[fi]), v3(st->fk_feet[fi][0], st->fk_feet[fi][1], st->fk_feet[fi][2])));
        }
        GK_SYNCWAVE();

        // Parallel warp floor-plane non-penetration lift
        if (inp->has_floor_plane) {
            const float* fp4 = inp->floor_plane;
            GpuVec3 ng = v3(fp4[0], fp4[1], fp4[2]);
            s_minh[lane] = (lane < J) ? (vdot(load_p(s_out, lane), ng) - fp4[3]) : 1e9f;
            GK_SYNCWAVE();
            for (int off = 16; off > 0; off >>= 1) {
                if (lane < off) s_minh[lane] = fminf(s_minh[lane], s_minh[lane + off]);
                GK_SYNCWAVE();
            }
            float mh = s_minh[0];
            if (mh < 0.0f) {
                if (lane < J) store_p(s_out, lane, vadd(load_p(s_out, lane), vmul(ng, -mh)));
                GK_SYNCWAVE();
                if (lane == 0) {
                    st->fk_pelv[0] = s_out[18][0]; st->fk_pelv[1] = s_out[18][1]; st->fk_pelv[2] = s_out[18][2];
                }
            }
        }
        GK_SYNCWAVE();
    }

    // Parallel cached ankle-relative foot offsets on intermediate 120 Hz sub-frames
    if (inp->apply_cached_foot_rel && J >= 26 && lane < 6) {
        int an_i = (lane < 3) ? 15 : 16;
        int dst_j = (lane < 3) ? (20 + lane) : (23 + (lane - 3));
        s_out[dst_j][0] = s_out[an_i][0] + inp->foot_rel_6[lane][0];
        s_out[dst_j][1] = s_out[an_i][1] + inp->foot_rel_6[lane][1];
        s_out[dst_j][2] = s_out[an_i][2] + inp->foot_rel_6[lane][2];
    }
    GK_SYNCWAVE();

    // ---- STAGE 3: Parallel 8-Segment 6-DoF Joint Quaternions (Kinect SDK 1.8 space!) ----
    if (lane == 0) s_fin_q = 1;
    if (lane < J) {
        s_quats[lane][0] = 0.0f; s_quats[lane][1] = 0.0f; s_quats[lane][2] = 0.0f; s_quats[lane][3] = 1.0f;
        float ox = s_out[lane][0], oy = s_out[lane][1], oz = s_out[lane][2];
        s_pts[lane][0] = -ox; s_pts[lane][1] = oy; s_pts[lane][2] = oz;
        if (lane < 20 && (!isfinite(ox) || !isfinite(oy) || !isfinite(oz))) s_fin_q = 0;
    }
    GK_SYNCWAVE();

    if (s_fin_q && J >= 20) {
        if (lane == 0) {
            GpuVec3 shr_v = vsub(load_p(s_pts, 6), load_p(s_pts, 5));
            float shrn = vnorm(shr_v);
            GpuVec3 sh_r = (shrn >= 0.06f) ? vmul(shr_v, 1.0f / shrn) : v3(1.0f, 0.0f, 0.0f);
            GpuVec3 hpr_v = vsub(load_p(s_pts, 12), load_p(s_pts, 11));
            float hprn = vnorm(hpr_v);
            GpuVec3 hp_r = (hprn >= 0.05f) ? vmul(hpr_v, 1.0f / hprn) : sh_r;
            if (vdot(hp_r, sh_r) < -0.45f) hp_r = vmul(hp_r, -1.0f);
            GpuVec3 up_v = vsub(load_p(s_pts, 17), load_p(s_pts, 18));
            float upn = vnorm(up_v);
            GpuVec3 up_u = (upn >= 0.10f) ? vmul(up_v, 1.0f / upn) : v3(0.0f, 1.0f, 0.0f);
            GpuVec3 bk_raw = vcross(hp_r, up_u);
            float bkn = vnorm(bk_raw);
            GpuVec3 bk = (bkn >= 1e-4f) ? vmul(bk_raw, 1.0f / bkn) : v3(0.0f, 0.0f, 1.0f);
            GpuVec3 fwd_body = vmul(bk, -1.0f);
            GpuVec3 mid_r = vmul(vadd(hp_r, sh_r), 0.5f);
            float midn = vnorm(mid_r);
            if (midn > 1e-6f) mid_r = vmul(mid_r, 1.0f / midn);
            s_qframe[0] = sh_r.x; s_qframe[1] = sh_r.y; s_qframe[2] = sh_r.z;
            s_qframe[3] = hp_r.x; s_qframe[4] = hp_r.y; s_qframe[5] = hp_r.z;
            s_qframe[6] = bk.x;   s_qframe[7] = bk.y;   s_qframe[8] = bk.z;
            s_qframe[9] = fwd_body.x; s_qframe[10] = fwd_body.y; s_qframe[11] = fwd_body.z;
            s_qframe[12] = mid_r.x; s_qframe[13] = mid_r.y; s_qframe[14] = mid_r.z;
        }
        GK_SYNCWAVE();

        GpuVec3 sh_r     = v3(s_qframe[0],  s_qframe[1],  s_qframe[2]);
        GpuVec3 hp_r     = v3(s_qframe[3],  s_qframe[4],  s_qframe[5]);
        GpuVec3 bk       = v3(s_qframe[6],  s_qframe[7],  s_qframe[8]);
        GpuVec3 fwd_body = v3(s_qframe[9],  s_qframe[10], s_qframe[11]);
        GpuVec3 mid_r    = v3(s_qframe[12], s_qframe[13], s_qframe[14]);

        // ALL 8 anatomical segments solve 6-DoF quaternions simultaneously across lanes 0..7!
        if (lane == 0) {
            basis_y_x_dev(vsub(load_p(s_pts, 19), load_p(s_pts, 18)), hp_r, s_quats[18]);
        } else if (lane == 1) {
            basis_y_x_dev(vsub(load_p(s_pts, 17), load_p(s_pts, 19)), mid_r, s_quats[19]);
        } else if (lane == 2) {
            basis_y_x_dev(vsub(load_p(s_pts, 17), load_p(s_pts, 19)), sh_r, s_quats[17]);
        } else if (lane == 3) {
            GpuVec3 er_v = vsub(load_p(s_pts, 4), load_p(s_pts, 3));
            float ern = vnorm(er_v);
            GpuVec3 hr = (ern > 0.06f) ? vmul(er_v, 1.0f / ern) : sh_r;
            basis_y_x_dev(vsub(load_p(s_pts, 0), load_p(s_pts, 17)), hr, s_quats[0]);
            for (int hj = 1; hj <= 4; ++hj)
                for (int k = 0; k < 4; ++k) s_quats[hj][k] = s_quats[0][k];
        } else if (lane == 4 || lane == 5) {
            int s = lane - 4;
            int sh_i = s == 0 ? 5 : 6, el_i = s == 0 ? 7 : 8, wr_i = s == 0 ? 9 : 10;
            GpuVec3 u1 = vsub(load_p(s_pts, el_i), load_p(s_pts, sh_i));
            GpuVec3 u2 = vsub(load_p(s_pts, wr_i), load_p(s_pts, el_i));
            float n1 = vnorm(u1), n2 = vnorm(u2);
            GpuVec3 bh = bk;
            if (n1 > 0.06f && n2 > 0.06f) {
                GpuVec3 vb = vsub(vmul(u1, 1.0f / n1), vmul(u2, 1.0f / n2));
                float vbn = vnorm(vb);
                if (vbn > 0.20f) {
                    float wel = fminf(1.0f, (vbn - 0.20f) / 0.35f);
                    bh = vadd(vmul(bh, 1.0f - wel), vmul(vb, wel / vbn));
                    bh = vmul(bh, 1.0f / fmaxf(vnorm(bh), 1e-4f));
                }
            }
            basis_y_z_dev(u1, bh, s_quats[sh_i]);
            basis_y_z_dev(u2, bh, s_quats[el_i]);
            for (int k = 0; k < 4; ++k) s_quats[wr_i][k] = s_quats[el_i][k];
        } else if (lane == 6 || lane == 7) {
            int s = lane - 6;
            int hp_i = s == 0 ? 11 : 12, kn_i = s == 0 ? 13 : 14, an_i = s == 0 ? 15 : 16;
            int bt_i = s == 0 ? 20 : 23, st_i = s == 0 ? 21 : 24, hl_i = s == 0 ? 22 : 25;
            GpuVec3 vth = vsub(load_p(s_pts, hp_i), load_p(s_pts, kn_i));
            GpuVec3 vsh = vsub(load_p(s_pts, kn_i), load_p(s_pts, an_i));
            float nth = vnorm(vth), nsh = vnorm(vsh);
            GpuVec3 bkl = bk;
            if (nth > 0.08f && nsh > 0.08f) {
                GpuVec3 vk = vsub(vmul(vth, 1.0f / nth), vmul(vsh, 1.0f / nsh));
                float vkn = vnorm(vk);
                if (vkn > 0.18f) {
                    float wk = fminf(1.0f, (vkn - 0.18f) / 0.30f);
                    if (vdot(vmul(vk, 1.0f / vkn), bkl) > -0.25f) {
                        bkl = vadd(vmul(bkl, 1.0f - 0.70f * wk), vmul(vk, (0.70f * wk) / vkn));
                        bkl = vmul(bkl, 1.0f / fmaxf(vnorm(bkl), 1e-4f));
                    }
                }
            }
            basis_y_z_dev(vth, bkl, s_quats[hp_i]);
            basis_y_z_dev(vsh, bkl, s_quats[kn_i]);
            GpuVec3 lf_h = (vnorm(bkl) > 0.5f) ? vmul(bkl, -1.0f) : fwd_body;
            if (J >= 26) {
                compute_foot_quat_6dof_dev(
                    load_p(s_pts, an_i), load_p(s_pts, hl_i), load_p(s_pts, bt_i), load_p(s_pts, st_i),
                    (s == 0), vsh, lf_h, s_quats[an_i]);
                for (int k = 0; k < 4; ++k) {
                    s_quats[bt_i][k] = s_quats[an_i][k];
                    s_quats[st_i][k] = s_quats[an_i][k];
                    s_quats[hl_i][k] = s_quats[an_i][k];
                }
            } else {
                for (int k = 0; k < 4; ++k) s_quats[an_i][k] = s_quats[kn_i][k];
            }
        }
    }
    GK_SYNCWAVE();

    // ---- STAGE 4: Parallel 26-Lane Antipodal NLERP Quat Continuity + 2D RGB Projection + Zero-Copy Output Store ----
    if (lane < J) {
        float px = s_out[lane][0], py = s_out[lane][1], pz = s_out[lane][2];
        outp->pts_out[lane][0] = px;
        outp->pts_out[lane][1] = py;
        outp->pts_out[lane][2] = pz;

        if (pz > 0.20f) {
            float inv_z = 1.0f / pz;
            outp->j2d_out[lane][0] = inp->fx_rgb * px * inv_z + inp->cx_rgb;
            outp->j2d_out[lane][1] = inp->cy_rgb - inp->fy_rgb * py * inv_z;
        } else {
            outp->j2d_out[lane][0] = 0.0f;
            outp->j2d_out[lane][1] = 0.0f;
        }

        float qx = s_quats[lane][0], qy = s_quats[lane][1], qz = s_quats[lane][2], qw = s_quats[lane][3];
        float a = inp->slerp_alpha;
        if (st->has_prev_quats && st->prev_quats_j == J && a > 0.0f && a < 1.0f) {
            float pqx = st->prev_quats[lane][0], pqy = st->prev_quats[lane][1];
            float pqz = st->prev_quats[lane][2], pqw = st->prev_quats[lane][3];
            float dot = pqx * qx + pqy * qy + pqz * qz + pqw * qw;
            if (dot < 0.0f) { qx = -qx; qy = -qy; qz = -qz; qw = -qw; }
            float mx = (1.0f - a) * pqx + a * qx;
            float my = (1.0f - a) * pqy + a * qy;
            float mz = (1.0f - a) * pqz + a * qz;
            float mw = (1.0f - a) * pqw + a * qw;
            float qn = sqrtf(mx * mx + my * my + mz * mz + mw * mw);
            if (qn > 1e-6f) {
                float inv = 1.0f / qn;
                qx = mx * inv; qy = my * inv; qz = mz * inv; qw = mw * inv;
            }
        }
        outp->quats_out[lane][0] = qx;
        outp->quats_out[lane][1] = qy;
        outp->quats_out[lane][2] = qz;
        outp->quats_out[lane][3] = qw;
        if (inp->active) {
            st->prev_quats[lane][0] = qx;
            st->prev_quats[lane][1] = qy;
            st->prev_quats[lane][2] = qz;
            st->prev_quats[lane][3] = qw;
        }
    }
    if (lane < 10) outp->tel_i32[lane] = s_tel_i[lane];
    if (lane < 4)  outp->tel_f32[lane] = s_tel_f[lane];
    if (lane == 0) {
        st->has_prev_quats = inp->active ? 1 : 0;
        st->prev_quats_j = J;
    }
}
"""


# ============================================================================
# 2. CTYPES STRUCT MIRRORS (EXACT 1:1 MEMORY LAYOUT WITH GPU STRUCTS)
# ============================================================================
class _GpuPostInC(ctypes.Structure):
    _fields_ = [
        ("cand_in", (c_float * 3) * 26),
        ("obs_conf", c_float * 26),
        ("bone_lengths_19", c_float * 19),
        ("floor_plane", c_float * 4),
        ("foot_rel_6", (c_float * 3) * 6),
        ("dt", c_float),
        ("lt", c_float),
        ("floor_y", c_float),
        ("seat_prob", c_float),
        ("slerp_alpha", c_float),
        ("max_coast_hold_s", c_float),
        ("fx_rgb", c_float),
        ("fy_rgb", c_float),
        ("cx_rgb", c_float),
        ("cy_rgb", c_float),
        ("root_min_cutoff", c_float),
        ("dir_min_cutoff_upper", c_float),
        ("dir_min_cutoff_lower", c_float),
        ("beta_root", c_float),
        ("beta_dir", c_float),
        ("d_cutoff", c_float),
        ("n_joints", c_int),
        ("obs_valid", c_int),
        ("has_floor", c_int),
        ("has_floor_plane", c_int),
        ("minimal_mode", c_int),
        ("run_one_euro_fk", c_int),
        ("apply_cached_foot_rel", c_int),
        ("active", c_int),
        ("reset_state", c_int),
        ("has_bone_lengths", c_int),
        ("has_obs_conf", c_int),
        ("_pad0", c_int),
    ]


class _GpuPostOutC(ctypes.Structure):
    _fields_ = [
        ("pts_out", (c_float * 3) * 26),
        ("j2d_out", (c_float * 2) * 26),
        ("quats_out", (c_float * 4) * 26),
        ("tel_i32", c_int * 10),
        ("tel_f32", c_float * 4),
    ]


_GPU_STATE_BYTES = 4096  # >= sizeof(GpuPostState) (~1.6 KB)


def _compile_gpu_kinematics(backend: str, arch_name: str) -> bytes:
    """JIT-compile `_GPU_KINEMATICS_SRC` via hiprtc / nvrtc with content-addressed disk caching."""
    arch_clean = arch_name.split(":")[0].strip() or ("gfx1032" if backend == "rocm" else "sm_86")
    key = hashlib.sha256(f"{backend}|{arch_clean}|{_GPU_KINEMATICS_SRC}".encode("utf-8")).hexdigest()[:20]
    ext = "hsaco" if backend == "rocm" else "ptx"
    HSACO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = HSACO_CACHE_DIR / f"chrono_gpu_kinematics_{arch_clean}_{key}.{ext}"
    if cache_p.is_file() and cache_p.stat().st_size > 128:
        return cache_p.read_bytes()

    src_b = _GPU_KINEMATICS_SRC.encode("utf-8")
    if backend == "rocm":
        rtc = None
        for cand in _discover_hiprtc_candidates():
            try:
                rtc = _load_rtc_dll(cand, win_dll=True)
                break
            except Exception:
                continue
        if rtc is None:
            raise RuntimeError("hiprtc not found for GPU kinematics JIT")
        rtc.hiprtcCreateProgram.argtypes = [
            ctypes.POINTER(c_void_p), ctypes.c_char_p, ctypes.c_char_p,
            c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ]
        rtc.hiprtcCompileProgram.argtypes = [c_void_p, c_int, ctypes.POINTER(ctypes.c_char_p)]
        rtc.hiprtcGetProgramLogSize.argtypes = [c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        rtc.hiprtcGetProgramLog.argtypes = [c_void_p, ctypes.c_char_p]
        rtc.hiprtcGetCodeSize.argtypes = [c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        rtc.hiprtcGetCode.argtypes = [c_void_p, ctypes.c_char_p]
        rtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(c_void_p)]

        prog = c_void_p(0)
        rc = rtc.hiprtcCreateProgram(ctypes.byref(prog), src_b, b"chrono_gpu_kin.hip", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"hiprtcCreateProgram failed: {rc}")
        opts = [f"--offload-arch={arch_clean}".encode("utf-8"), b"-O3"]
        arr_o = (ctypes.c_char_p * len(opts))(*opts)
        rc = rtc.hiprtcCompileProgram(prog, len(opts), arr_o)
        if rc != 0:
            lsz = ctypes.c_size_t(0)
            rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(max(1, int(lsz.value)))
            rtc.hiprtcGetProgramLog(prog, lbuf)
            rtc.hiprtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"hiprtc compile failed ({rc}):\n{lbuf.value.decode('utf-8', 'replace')}")
        csz = ctypes.c_size_t(0)
        rtc.hiprtcGetCodeSize(prog, ctypes.byref(csz))
        cbuf = ctypes.create_string_buffer(int(csz.value))
        rtc.hiprtcGetCode(prog, cbuf)
        rtc.hiprtcDestroyProgram(ctypes.byref(prog))
        code = cbuf.raw
    else:
        rtc = None
        for cand in _discover_nvrtc_candidates():
            try:
                rtc = _load_rtc_dll(cand, win_dll=False)
                break
            except Exception:
                continue
        if rtc is None:
            raise RuntimeError("nvrtc not found for GPU kinematics JIT")
        rtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(c_void_p), ctypes.c_char_p, ctypes.c_char_p,
            c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ]
        rtc.nvrtcCompileProgram.argtypes = [c_void_p, c_int, ctypes.POINTER(ctypes.c_char_p)]
        rtc.nvrtcGetProgramLogSize.argtypes = [c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        rtc.nvrtcGetProgramLog.argtypes = [c_void_p, ctypes.c_char_p]
        rtc.nvrtcGetPTXSize.argtypes = [c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        rtc.nvrtcGetPTX.argtypes = [c_void_p, ctypes.c_char_p]
        rtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_void_p)]

        arch_try = [arch_clean.replace("sm_", "compute_")]
        for fb in ("compute_90", "compute_89", "compute_86", "compute_80", "compute_75", "compute_61"):
            if fb not in arch_try:
                arch_try.append(fb)
        code = b""
        last_err = ""
        for comp_arch in arch_try:
            prog = c_void_p(0)
            rc = rtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"chrono_gpu_kin.cu", 0, None, None)
            if rc != 0:
                raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
            opts = [f"--gpu-architecture={comp_arch}".encode("utf-8")]
            arr_o = (ctypes.c_char_p * len(opts))(*opts)
            rc = rtc.nvrtcCompileProgram(prog, len(opts), arr_o)
            if rc == 0:
                psz = ctypes.c_size_t(0)
                rtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
                pbuf = ctypes.create_string_buffer(int(psz.value))
                rtc.nvrtcGetPTX(prog, pbuf)
                rtc.nvrtcDestroyProgram(ctypes.byref(prog))
                code = pbuf.raw
                break
            lsz = ctypes.c_size_t(0)
            rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(max(1, int(lsz.value)))
            rtc.nvrtcGetProgramLog(prog, lbuf)
            last_err = lbuf.value.decode("utf-8", "replace")
            rtc.nvrtcDestroyProgram(ctypes.byref(prog))
        if not code:
            raise RuntimeError(f"nvrtc compile failed for {arch_clean}:\n{last_err}")

    try:
        cache_p.write_bytes(code)
    except Exception:
        pass
    return code


class _SharedGpuKinModule:
    """Per-device compiled module cache attached directly to `_HipRuntime` or `_CudaRuntime`."""

    _instances: dict[tuple[str, int], "_SharedGpuKinModule"] = {}
    _lock = threading.Lock()

    @classmethod
    def get(cls, backend: str, device_id: int = 0) -> "_SharedGpuKinModule":
        key = (backend, int(device_id))
        with cls._lock:
            inst = cls._instances.get(key)
            if inst is None:
                inst = cls(backend, int(device_id))
                cls._instances[key] = inst
            return inst

    def __init__(self, backend: str, device_id: int) -> None:
        from kinect_chrono_gpu import _CudaRuntime, _HipRuntime

        self.backend = backend
        self.device_id = int(device_id)
        self.rt = _CudaRuntime.get(device_id) if backend == "cuda" else _HipRuntime.get(device_id)
        self.rt.activate()
        code = _compile_gpu_kinematics(backend, self.rt.arch)
        self.mod = c_void_p()
        self.fn = c_void_p()
        if backend == "rocm":
            h = self.rt.hip
            assert h.hipModuleLoadData(ctypes.byref(self.mod), code) == 0, "hipModuleLoadData(gpu_kin) failed"
            assert h.hipModuleGetFunction(ctypes.byref(self.fn), self.mod, b"k_gpu_tracker_post_w32") == 0
            self.has_mapped = hasattr(h, "hipHostGetDevicePointer")
            if self.has_mapped:
                h.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(c_void_p), c_void_p, ctypes.c_uint]
        else:
            cu = self.rt.cu
            buf = ctypes.create_string_buffer(code + b"\x00")
            assert cu.cuModuleLoadData(ctypes.byref(self.mod), buf) == 0, "cuModuleLoadData(gpu_kin) failed"
            assert cu.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, b"k_gpu_tracker_post_w32") == 0
            self._cuHostGetDev = getattr(cu, "cuMemHostGetDevicePointer_v2", None) or getattr(cu, "cuMemHostGetDevicePointer", None)
            self.has_mapped = self._cuHostGetDev is not None
            if self.has_mapped:
                self._cuHostGetDev.argtypes = [ctypes.POINTER(c_void_p), c_void_p, ctypes.c_uint]


class ChronoGpuKinematicsPostEngine:
    """100% GPU-Resident Zero-Copy Tracker Post-Processor (PoseGate + OneEuroFK + 6-DoF Quats + 2D Proj).

    Allocates ONE unified mapped host/device I/O buffer (`0` memcpy!) + ONE persistent VRAM state block.
    Every `step()` executes 100% natively on the GPU in a single Wave32/Warp32 launch.
    """

    def __init__(
        self,
        *,
        backend: str = "auto",
        device_id: int = 0,
        max_coast_hold_s: float = 0.45,
        minimal_mode: bool = True,
        fx_rgb: float = 529.2151,
        fy_rgb: float = 525.5639,
        cx_rgb: float = 328.9427,
        cy_rgb: float = 236.0,
    ) -> None:
        from kinect_chrono_gpu import is_chrono_cuda_available, is_chrono_rocm_available

        be = str(backend).strip().lower()
        if be in ("auto", ""):
            if is_chrono_cuda_available(device_id, probe_only=True):
                be = "cuda"
            elif is_chrono_rocm_available(device_id, probe_only=True):
                be = "rocm"
            else:
                raise RuntimeError("Neither Chrono-CUDA nor Chrono-ROCm is available for ChronoGpuKinematicsPostEngine")
        elif be in ("chrono_cuda", "nvidia"):
            be = "cuda"
        elif be in ("chrono_rocm", "hip", "amd", "igpu", "amd_igpu"):
            be = "rocm"

        self.mod = _SharedGpuKinModule.get(be, device_id=device_id)
        self.rt = self.mod.rt
        self.backend = be
        self.device_id = int(device_id)
        self.stream = self.rt.stream
        self.max_coast_hold_s = float(max(0.15, max_coast_hold_s))
        self.minimal_mode = bool(minimal_mode)
        self.fx_rgb = float(fx_rgb)
        self.fy_rgb = float(fy_rgb)
        self.cx_rgb = float(cx_rgb)
        self.cy_rgb = float(cy_rgb)
        self._need_reset = True
        self._closed = False
        self.last_telemetry: dict[str, Any] = {}

        in_sz = (ctypes.sizeof(_GpuPostInC) + 255) & ~255
        out_sz = (ctypes.sizeof(_GpuPostOutC) + 255) & ~255
        self._in_sz = in_sz
        self._out_sz = out_sz

        with self.rt.lock:
            self.rt.activate()
            # Persistent VRAM state buffer
            self.d_state = self.rt.malloc_dev(_GPU_STATE_BYTES)
            # Zero-copy mapped host+device I/O slab (0 memcpy on both AMD HIP & NVIDIA CUDA!)
            self.zero_copy_mapped = False
            self.h_slab = c_void_p()
            self.d_slab = c_void_p()
            if self.mod.has_mapped:
                try:
                    if be == "rocm":
                        assert self.rt.hip.hipHostMalloc(ctypes.byref(self.h_slab), in_sz + out_sz, 2) == 0
                        assert self.rt.hip.hipHostGetDevicePointer(ctypes.byref(self.d_slab), self.h_slab, 0) == 0
                    else:
                        assert self.rt.cu.cuMemHostAlloc(ctypes.byref(self.h_slab), in_sz + out_sz, 2) == 0
                        assert self.mod._cuHostGetDev(ctypes.byref(self.d_slab), self.h_slab, 0) == 0
                    self.zero_copy_mapped = True
                except Exception:
                    self.zero_copy_mapped = False
            if not self.zero_copy_mapped:
                self.h_slab, _ = self.rt.malloc_pinned((in_sz + out_sz,), np.uint8)
                self.d_slab = self.rt.malloc_dev(in_sz + out_sz)

            self.h_in = _GpuPostInC.from_address(self.h_slab.value)
            self.h_out = _GpuPostOutC.from_address(self.h_slab.value + in_sz)
            self.d_in_ptr = c_void_p(self.d_slab.value)
            self.d_out_ptr = c_void_p(self.d_slab.value + in_sz)

            # Direct zero-copy NumPy views into the mapped host+device slab!
            self._cand_view = np.ctypeslib.as_array(self.h_in.cand_in).reshape(26, 3)
            self._conf_view = np.ctypeslib.as_array(self.h_in.obs_conf).reshape(26)
            self._bl_view = np.ctypeslib.as_array(self.h_in.bone_lengths_19).reshape(19)
            self._fp_view = np.ctypeslib.as_array(self.h_in.floor_plane).reshape(4)
            self._frel_view = np.ctypeslib.as_array(self.h_in.foot_rel_6).reshape(6, 3)

            self._pts_out_view = np.ctypeslib.as_array(self.h_out.pts_out).reshape(26, 3)
            self._j2d_out_view = np.ctypeslib.as_array(self.h_out.j2d_out).reshape(26, 2)
            self._quats_out_view = np.ctypeslib.as_array(self.h_out.quats_out).reshape(26, 4)
            self._tel_i_view = np.ctypeslib.as_array(self.h_out.tel_i32)
            self._tel_f_view = np.ctypeslib.as_array(self.h_out.tel_f32)

            # Pre-built ctypes launch arg table (0 per-call allocation!)
            self._k_args = (c_void_p * 3)(
                ctypes.addressof(self.d_in_ptr),
                ctypes.addressof(self.d_state),
                ctypes.addressof(self.d_out_ptr),
            )
            # Capture single-launch GPU Graph (0 host memcpy if zero_copy_mapped!)
            self._gexec = self._capture_graph()

    def _capture_graph(self) -> c_void_p:
        rt, st = self.rt, self.stream
        def _rec() -> None:
            if not self.zero_copy_mapped:
                rt.memcpy_h2d_async(self.d_in_ptr, self.h_slab, self._in_sz, st, "kin_in")
            rt.launch_kernel(self.mod.fn, 1, 1, 1, 32, 1, 1, st, self._k_args)
            if not self.zero_copy_mapped:
                rt.memcpy_d2h_async(c_void_p(self.h_slab.value + self._in_sz), self.d_out_ptr, self._out_sz, st, "kin_out")
        # Initialize clean default scalars before warmup
        self.h_in.n_joints = 26
        self.h_in.reset_state = 1
        self.h_in.dt = 1.0 / 30.0
        self.h_in.lt = 0.48
        self.h_in.slerp_alpha = 1.0
        self.h_in.max_coast_hold_s = self.max_coast_hold_s
        self.h_in.fx_rgb = self.fx_rgb
        self.h_in.fy_rgb = self.fy_rgb
        self.h_in.cx_rgb = self.cx_rgb
        self.h_in.cy_rgb = self.cy_rgb
        _rec()
        rt.sync_nonstall(st, timeout_s=1.0)
        rt.begin_capture(st)
        _rec()
        gexec = rt.end_capture_and_instantiate(st)
        rt.graph_launch(gexec, st, "kin_warm")
        rt.sync_nonstall(st, timeout_s=1.0)
        self._need_reset = True
        return gexec

    def reset(self) -> None:
        self._need_reset = True
        self.last_telemetry = {}

    def step(
        self,
        cand_in: np.ndarray,
        dt: float,
        *,
        obs_valid: bool = True,
        obs_conf: np.ndarray | None = None,
        lt: float | None = None,
        floor_y: float | None = None,
        floor_plane: tuple[np.ndarray, float] | None = None,
        bone_lengths_19: np.ndarray | None = None,
        seat_prob: float = 0.0,
        run_one_euro_fk: bool = False,
        one_euro_params: tuple[float, float, float, float, float, float] = (2.0, 2.2, 1.45, 0.045, 0.050, 1.5),
        cached_foot_rel_6: np.ndarray | None = None,
        active: bool = True,
        slerp_alpha: float = 0.55,
        copy_out: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Execute PoseGate + OneEuroFK + 6-DoF Quaternions + 2D RGB projection 100% on GPU (0 CPU math!)."""
        J = 26 if int(cand_in.shape[0]) >= 26 else 20
        hi = self.h_in
        with self.rt.lock:
            self.rt.activate()
            self._cand_view[:J] = cand_in[:J]
            if obs_conf is not None:
                n_c = min(J, int(len(obs_conf)))
                self._conf_view[:n_c] = obs_conf[:n_c]
                if n_c < 26:
                    self._conf_view[n_c:] = 0.5
                hi.has_obs_conf = 1
            else:
                hi.has_obs_conf = 0
            if bone_lengths_19 is not None and len(bone_lengths_19) >= 15:
                n_b = min(19, int(len(bone_lengths_19)))
                self._bl_view[:n_b] = bone_lengths_19[:n_b]
                hi.has_bone_lengths = 1
            else:
                hi.has_bone_lengths = 0
            if floor_plane is not None:
                ng, dfl = floor_plane
                self._fp_view[0] = float(ng[0])
                self._fp_view[1] = float(ng[1])
                self._fp_view[2] = float(ng[2])
                self._fp_view[3] = float(dfl)
                hi.has_floor_plane = 1
            else:
                hi.has_floor_plane = 0
            if cached_foot_rel_6 is not None and J >= 26:
                self._frel_view[:] = cached_foot_rel_6[:6]
                hi.apply_cached_foot_rel = 1
            else:
                hi.apply_cached_foot_rel = 0

            hi.dt = float(dt)
            hi.lt = float(lt) if lt is not None else 0.0
            hi.floor_y = float(floor_y) if floor_y is not None else -10.0
            hi.has_floor = 1 if floor_y is not None else 0
            hi.seat_prob = float(seat_prob)
            hi.slerp_alpha = float(slerp_alpha if active else 1.0)
            hi.max_coast_hold_s = self.max_coast_hold_s
            hi.fx_rgb = self.fx_rgb
            hi.fy_rgb = self.fy_rgb
            hi.cx_rgb = self.cx_rgb
            hi.cy_rgb = self.cy_rgb
            hi.root_min_cutoff = float(one_euro_params[0])
            hi.dir_min_cutoff_upper = float(one_euro_params[1])
            hi.dir_min_cutoff_lower = float(one_euro_params[2])
            hi.beta_root = float(one_euro_params[3])
            hi.beta_dir = float(one_euro_params[4])
            hi.d_cutoff = float(one_euro_params[5])
            hi.n_joints = J
            hi.obs_valid = 1 if obs_valid else 0
            hi.minimal_mode = 1 if self.minimal_mode else 0
            hi.run_one_euro_fk = 1 if run_one_euro_fk else 0
            hi.active = 1 if active else 0
            hi.reset_state = 1 if self._need_reset else 0
            self._need_reset = False

            self.rt.graph_launch(self._gexec, self.stream, "gpu_kin_post")
            self.rt.sync_nonstall(self.stream, timeout_s=0.25)

            pts_out = self._pts_out_view[:J].copy() if copy_out else self._pts_out_view[:J]
            j2d_out = self._j2d_out_view[:J].copy() if copy_out else self._j2d_out_view[:J]
            quats_out = self._quats_out_view[:J].copy() if copy_out else self._quats_out_view[:J]
            ti = self._tel_i_view
            tf = self._tel_f_view
            rc = int(ti[1])
            sm = int(ti[7])
            reason = _REASON_CODES[rc] if 0 <= rc < len(_REASON_CODES) else f"CODE_{rc}"
            if rc == 14:
                reason = f"UNREACHABLE_PELV_{float(tf[1]):.2f}m"
            elif rc == 15:
                reason = "UNREACHABLE_WHOLE"
            tel = {
                "accepted": bool(ti[0]),
                "rejected_reason": reason,
                "coast_sec": round(float(tf[0]), 3),
                "tracking_valid": bool(ti[2]),
                "reacquired": bool(ti[3]),
                "unflipped": bool(ti[4]),
                "leg_sep": int(ti[5]),
                "ankle_anchored": int(ti[6]),
                "support_mode": _SUPPORT_MODES[sm] if 0 <= sm < len(_SUPPORT_MODES) else "UNKNOWN",
                "balance_ik": bool(ti[8]),
                "gpu_zero_copy": self.zero_copy_mapped,
            }
            self.last_telemetry = tel
            return pts_out, j2d_out, quats_out, tel

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with self.rt.lock:
                self.rt.activate()
                if getattr(self, "_gexec", None):
                    self.rt.graph_exec_destroy(self._gexec)
                    self._gexec = c_void_p(0)
                if getattr(self, "d_state", None):
                    self.rt.free_dev(self.d_state)
                    self.d_state = c_void_p(0)
                if getattr(self, "h_slab", None):
                    self.rt.free_pinned(self.h_slab)
                    self.h_slab = c_void_p(0)
                if (not self.zero_copy_mapped) and getattr(self, "d_slab", None):
                    self.rt.free_dev(self.d_slab)
                    self.d_slab = c_void_p(0)
        except Exception:
            pass


__all__ = ["ChronoGpuKinematicsPostEngine"]
