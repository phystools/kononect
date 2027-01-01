"""100% GPU-Resident, Zero-DirectML, Chrono HIP/CUDA Live 3D Gaussian Splatting & Multi-View RGB-D Fusion Engine.

Converts calibrated multi-Kinect metric depth + RGB streams AND calibrated auxiliary RGB cameras
(PlayStation 3 Eyes / external USB Webcams) into a unified, real-time oriented anisotropic 3D Surfel
Gaussian Splat cloud directly in GPU VRAM (`~1.0-2.2 ms`, `450-1000 Hz` on RX 6800S / RTX GPUs):

  1. `k_depth_to_surfel_gaussians` : Extracts oriented anisotropic 3D Surfel Gaussians `(mu, u_vec, v_vec, rgb, alpha)`
                                     from every Kinect metric depth map with depth-cliff guards (zero edge webbing!).
  2. `k_multiview_rgb_contribute`  : Projects 3D Gaussians into all calibrated auxiliary RGB views (PS3 Eyes / Webcams /
                                     other Kinects) to fuse multi-view albedo & suppress floating depth outliers.
  3. `k_plane_sweep_stereo_spawn`  : Fast GPU 32-plane inverse-depth ZNCC stereo across calibrated RGB pairs
                                     (e.g. PS3 Eye + PS3 Eye or PS3 Eye + Kinect RGB) that SPAWNS brand-new metric
                                     3D Gaussians directly into the shared cloud in Kinect blind spots & black voids!
  4. `k_splat_ewa_depth` / `_accum` / `_resolve` :
                                     Order-independent Anisotropic Elliptical Weighted Average (EWA) 3D Gaussian
                                     splatting rasterizer (Botsch/Zwicker + 3DGS hybrid) producing continuous,
                                     watertight, anti-aliased 3D surfaces AND dense metric depth maps (`render_depth`)
                                     with zero radix-sort overhead and zero multi-Kinect Z-fighting!
  5. `export_fused_point_cloud()`  : Exports the combined Kinect + Multi-View RGB Gaussian cloud directly back as
                                     `(pts_world, colors_bgr, source_kind)` for `.ply` export & 3D pose fusion!
"""
from __future__ import annotations

import ctypes
from ctypes import c_float, c_int, c_uint32, c_uint64, c_void_p
import hashlib
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from kinect_chrono_gpu import HSACO_CACHE_DIR
from kinect_turbo_capture import (
    CX_IR,
    CX_RGB,
    CY_IR,
    CY_RGB,
    FX_IR,
    FX_RGB,
    FY_IR,
    FY_RGB,
    T_IR_TO_RGB,
)
from .multikonnect.cloud_fusion import backproject_depth_to_world
from .multikonnect.types import CameraExtrinsics, CameraIntrinsics


_GPU_GAUSSIAN_SPLAT_SRC = r"""
#define GS_INLINE __device__ __forceinline__

struct DepthViewParams {
    int W;
    int H;
    int rgb_W;
    int rgb_H;
    int stride;
    int dcol;
    int flip_depth_x;
    int depth_is_kinect_ir;
    int has_rgb;
    int color_mode;       // 0 = RGB, 1 = Per-Camera accent, 2 = Metric depth
    int cam_idx;
    int mirror_world_x;
    float fx_d;
    float fy_d;
    float cx_d;
    float cy_d;
    float fx_r;
    float fy_r;
    float cx_r;
    float cy_r;
    float tx_ir;
    float ty_ir;
    float tz_ir;
    float z_min;
    float z_max;
    float splat_scale;
    float accent_b;
    float accent_g;
    float accent_r;
    // Camera-OpenCV -> Kononect World rigid transform: p_w = C2W_R * p_cv + C2W_t
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float tx, ty, tz;
};

struct AuxCamParams {
    int W;
    int H;
    int cam_idx;
    int mirror_world_x;
    float fx;
    float fy;
    float cx;
    float cy;
    // Kononect World -> OpenCV Camera transform: p_cv = W2C_R * p_w + W2C_t
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float tx, ty, tz;
    // Camera-OpenCV -> Kononect World (for ray backprojection in plane sweep)
    float ir00, ir01, ir02;
    float ir10, ir11, ir12;
    float ir20, ir21, ir22;
    float cw_x, cw_y, cw_z;
    float accent_b;
    float accent_g;
    float accent_r;
    float k1, k2;                     // radial lens distortion
    float gain_b, gain_g, gain_r;     // color match to the Kinect RGB cameras
};

// One depth camera, used to test world points against what that camera measured
struct DepthCheckCam {
    int W;
    int H;
    int flip_x;
    int view_idx;
    float fx, fy, cx, cy;             // in depth-map pixels
    float r00, r01, r02;              // Kononect World -> depth camera
    float r10, r11, r12;
    float r20, r21, r22;
    float tx, ty, tz;
};

struct RenderCamParams {
    int out_W;
    int out_H;
    int has_floor_xf;
    int blend_over_bg;
    int backface_cull;
    int write_depth;
    int fg_only;
    int has_crop_box;
    float cam_x, cam_y, cam_z;
    float rx, ry, rz;
    float ux, uy, uz;
    float fx_v, fy_v, fz_v;
    float f_px;
    float cx_o;
    float cy_o;
    float tau_z;
    float max_splat_px;
    float alpha_gain;
    float bg_b, bg_g, bg_r;
    float crop_min_x, crop_min_y, crop_min_z;
    float crop_max_x, crop_max_y, crop_max_z;
    // Optional floor-leveling transform applied to world points before projection
    float fl00, fl01, fl02, flt0;
    float fl10, fl11, fl12, flt1;
    float fl20, fl21, fl22, flt2;
};

struct BgPersistParams {
    int hash_cap;         // Power of 2 (e.g. 524288)
    int max_bg_surfels;   // e.g. 131072
    int frame_id;
    int mature_hits;      // Frames before candidate graduates to locked persistent BG (e.g. 5)
    int has_person_box;
    int bg_ready;         // 1 once >= mature_hits frames accumulated
    float inv_voxel_m;    // 1 / 0.04 = 25.0
    float match_dist2;    // 0.085^2 = 0.007225
    float ema_alpha;      // 0.08
    float pmin_x, pmin_y, pmin_z;
    float pmax_x, pmax_y, pmax_z;
};

GS_INLINE float gs_clamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

GS_INLINE unsigned int pack_bgra(float b, float g, float r, float a) {
    unsigned int ub = (unsigned int)gs_clamp(b + 0.5f, 0.0f, 255.0f);
    unsigned int ug = (unsigned int)gs_clamp(g + 0.5f, 0.0f, 255.0f);
    unsigned int ur = (unsigned int)gs_clamp(r + 0.5f, 0.0f, 255.0f);
    unsigned int ua = (unsigned int)gs_clamp(a * 255.0f + 0.5f, 0.0f, 255.0f);
    return ub | (ug << 8) | (ur << 16) | (ua << 24);
}

#define GS_DEPTH_SLOT 307200   // 640 * 480 floats per depth camera
#define GS_SEEN_THROUGH 1      // a camera measured a surface clearly behind the point: that space is empty
#define GS_ON_SURFACE 2        // a camera measured a surface at the point

GS_INLINE int depth_sight(
    const float* __restrict__ deps,
    const DepthCheckCam* __restrict__ C,
    float wx, float wy, float wz,
    float tol_abs, float tol_rel
) {
    float z = C->r20 * wx + C->r21 * wy + C->r22 * wz + C->tz;
    if (z < 0.30f) return 0;
    float iz = 1.0f / z;
    float u = (C->r00 * wx + C->r01 * wy + C->r02 * wz + C->tx) * C->fx * iz + C->cx;
    float v = (C->r10 * wx + C->r11 * wy + C->r12 * wz + C->ty) * C->fy * iz + C->cy;
    if (C->flip_x) u = (float)(C->W - 1) - u;
    int x = (int)(u + 0.5f), y = (int)(v + 0.5f);
    if (u < 3.0f || v < 3.0f || x >= C->W - 3 || y >= C->H - 3) return 0;
    float tol = fmaxf(tol_abs, tol_rel * z);
    const int ox[5] = {0, -3, 3, 0, 0};
    const int oy[5] = {0, 0, 0, -3, 3};
    int n = 0, on = 0;
    float dmin = 1e9f;
    for (int i = 0; i < 5; ++i) {
        float d = deps[(y + oy[i]) * C->W + x + ox[i]];
        if (!(d > 0.30f)) continue;
        ++n;
        if (d < dmin) dmin = d;
        if (fabsf(d - z) <= tol) ++on;
    }
    if (on > 0) return GS_ON_SURFACE;
    // Every sample must lie behind the point, so that silhouettes next to it do not count as empty space
    if (n >= 4 && z < dmin - tol) return GS_SEEN_THROUGH;
    return 0;
}

GS_INLINE int depth_sight_any(
    const float* __restrict__ deps,
    const DepthCheckCam* __restrict__ cams,
    int n_cams, int skip_view,
    float wx, float wy, float wz,
    float tol_abs, float tol_rel
) {
    int out = 0;
    for (int c = 0; c < n_cams; ++c) {
        if (cams[c].view_idx == skip_view) continue;
        out |= depth_sight(deps + c * GS_DEPTH_SLOT, cams + c, wx, wy, wz, tol_abs, tol_rel);
    }
    return out;
}

GS_INLINE void aux_project(const AuxCamParams* __restrict__ A, float xc, float yc, float inv_z, float& u, float& v) {
    float x = xc * inv_z, y = yc * inv_z;
    float r2 = x * x + y * y;
    if (r2 > 1.0f) r2 = 1.0f;         // the polynomial is only valid inside the picture
    float d = 1.0f + r2 * (A->k1 + r2 * A->k2);
    u = x * d * A->fx + A->cx;
    v = y * d * A->fy + A->cy;
}

GS_INLINE void depth_colormap_turbo_approx(float t, float& ob, float& og, float& or_c) {
    // Smooth perceptual Turbo-like depth ramp for color_mode == 2
    t = gs_clamp(t, 0.0f, 1.0f);
    float r = gs_clamp(1.5f - fabsf(4.0f * t - 3.0f), 0.0f, 1.0f);
    float g = gs_clamp(1.5f - fabsf(4.0f * t - 2.0f), 0.0f, 1.0f);
    float b = gs_clamp(1.5f - fabsf(4.0f * t - 1.0f), 0.0f, 1.0f);
    ob = 255.0f * b;
    og = 255.0f * g;
    or_c = 255.0f * r;
}

GS_INLINE void sample_rgb_bilinear(
    const unsigned char* __restrict__ rgb,
    int W,
    int H,
    float u,
    float v,
    float& ob,
    float& og,
    float& or_c
) {
    u = gs_clamp(u, 0.0f, (float)(W - 1) - 1e-4f);
    v = gs_clamp(v, 0.0f, (float)(H - 1) - 1e-4f);
    int u0 = (int)u;
    int v0 = (int)v;
    int u1 = u0 + 1 < W ? u0 + 1 : W - 1;
    int v1 = v0 + 1 < H ? v0 + 1 : H - 1;
    float au = u - (float)u0;
    float av = v - (float)v0;
    int i00 = (v0 * W + u0) * 3;
    int i01 = (v0 * W + u1) * 3;
    int i10 = (v1 * W + u0) * 3;
    int i11 = (v1 * W + u1) * 3;
    float w00 = (1.0f - au) * (1.0f - av);
    float w01 = au * (1.0f - av);
    float w10 = (1.0f - au) * av;
    float w11 = au * av;
    ob   = w00 * (float)rgb[i00]     + w01 * (float)rgb[i01]     + w10 * (float)rgb[i10]     + w11 * (float)rgb[i11];
    og   = w00 * (float)rgb[i00 + 1] + w01 * (float)rgb[i01 + 1] + w10 * (float)rgb[i10 + 1] + w11 * (float)rgb[i11 + 1];
    or_c = w00 * (float)rgb[i00 + 2] + w01 * (float)rgb[i01 + 2] + w10 * (float)rgb[i10 + 2] + w11 * (float)rgb[i11 + 2];
}

// Kernel 0: Reset Gaussian & foreground counters cleanly BEFORE any threadblocks launch!
extern "C" __global__ void k_gs_reset_count(
    unsigned int* __restrict__ g_count,
    unsigned int* __restrict__ fg_count
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *g_count = 0u;
        *fg_count = 0u;
    }
}

// Kernel 1: Extract oriented anisotropic 3D Surfel Gaussians from a calibrated metric Depth (+ optional RGB) map
extern "C" __global__ void k_depth_to_surfel_gaussians(
    const float* __restrict__ d_dep,
    const unsigned char* __restrict__ d_rgb,
    const DepthViewParams* __restrict__ P,
    float* __restrict__ g_px, float* __restrict__ g_py, float* __restrict__ g_pz,
    float* __restrict__ g_ux, float* __restrict__ g_uy, float* __restrict__ g_uz,
    float* __restrict__ g_vx, float* __restrict__ g_vy, float* __restrict__ g_vz,
    unsigned int* __restrict__ g_bgr_op,
    unsigned int* __restrict__ g_meta,
    unsigned int* __restrict__ g_count,
    int max_gaussians,
    const float* __restrict__ all_deps,
    const DepthCheckCam* __restrict__ chk,
    int n_chk
) {
    int st = P->stride;
    int sw = (P->W + st - 1) / st;
    int sh = (P->H + st - 1) / st;
    int gx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int gy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (gx >= sw || gy >= sh) return;

    int x = gx * st;
    int y = gy * st;
    if (x >= P->W || y >= P->H) return;
    float z = d_dep[y * P->W + x];
    if (!(z >= P->z_min && z <= P->z_max)) return;

    float sx_d = 640.0f / (float)(P->W > 0 ? P->W : 1);
    float sy_d = 480.0f / (float)(P->H > 0 ? P->H : 1);
    float u_px = (float)x * sx_d + (P->depth_is_kinect_ir ? 0.5f * (float)P->dcol : 0.0f);
    if (P->flip_depth_x) u_px = (640.0f - 1.0f) - u_px;
    float v_px = (float)y * sy_d;

    float inv_fx = 1.0f / (P->fx_d > 1.0f ? P->fx_d : 1.0f);
    float inv_fy = 1.0f / (P->fy_d > 1.0f ? P->fy_d : 1.0f);
    float x_cv = (u_px - P->cx_d) * z * inv_fx;
    float y_cv = (v_px - P->cy_d) * z * inv_fy;

    // Pixel footprint in camera-plane meters for one stride cell
    float cell_x = (float)st * sx_d * z * inv_fx;
    float cell_y = (float)st * sy_d * z * inv_fy;
    float dz_lim = 0.065f * z;
    if (dz_lim < 0.035f) dz_lim = 0.035f;

    // Estimate smooth local surface tangents over a wider 3*st baseline (averages across PS1080 11-bit
    // 15-19mm depth quantization steps so floors & walls lie glass-flat with ZERO staircase leaf artifacts!)
    int d_span = st * 3;
    int xl = (x - d_span >= 0) ? (x - d_span) : x;
    int xr = (x + d_span < P->W) ? (x + d_span) : x;
    int yu = (y - d_span >= 0) ? (y - d_span) : y;
    int yd = (y + d_span < P->H) ? (y + d_span) : y;
    float zl = d_dep[y * P->W + xl];
    float zr = d_dep[y * P->W + xr];
    float zu = d_dep[yu * P->W + x];
    float zd = d_dep[yd * P->W + x];

    float dz_span_lim = dz_lim * 2.5f;
    int ok_l = (xl != x && zl >= P->z_min && zl <= P->z_max && fabsf(zl - z) <= dz_span_lim);
    int ok_r = (xr != x && zr >= P->z_min && zr <= P->z_max && fabsf(zr - z) <= dz_span_lim);
    int ok_u = (yu != y && zu >= P->z_min && zu <= P->z_max && fabsf(zu - z) <= dz_span_lim);
    int ok_d = (yd != y && zd >= P->z_min && zd <= P->z_max && fabsf(zd - z) <= dz_span_lim);

    // Also verify immediate +-st neighbors for crisp silhouette discontinuity detection
    int x1l = (x - st >= 0) ? (x - st) : x;
    int x1r = (x + st < P->W) ? (x + st) : x;
    int y1u = (y - st >= 0) ? (y - st) : y;
    int y1d = (y + st < P->H) ? (y + st) : y;
    int adj_ok = (
        (x1l != x && fabsf(d_dep[y * P->W + x1l] - z) <= dz_lim) +
        (x1r != x && fabsf(d_dep[y * P->W + x1r] - z) <= dz_lim) +
        (y1u != y && fabsf(d_dep[y1u * P->W + x] - z) <= dz_lim) +
        (y1d != y && fabsf(d_dep[y1d * P->W + x] - z) <= dz_lim)
    );

    // A reading that none, or only one, of its neighbours supports is sensor noise
    if (adj_ok < 2) return;

    float dz_dx = 0.0f;
    if (ok_l && ok_r) dz_dx = (zr - zl) * (1.0f / 6.0f);
    else if (ok_r)    dz_dx = (zr - z) * (1.0f / 3.0f);
    else if (ok_l)    dz_dx = (z - zl) * (1.0f / 3.0f);
    float dz_dy = 0.0f;
    if (ok_u && ok_d) dz_dy = (zd - zu) * (1.0f / 6.0f);
    else if (ok_d)    dz_dy = (zd - z) * (1.0f / 3.0f);
    else if (ok_u)    dz_dy = (z - zu) * (1.0f / 3.0f);

    // Clamp grazing-angle stretch cleanly so oblique walls & floors stay smooth and crisp
    float max_dz = 0.85f * cell_x;
    dz_dx = gs_clamp(dz_dx, -max_dz, max_dz);
    dz_dy = gs_clamp(dz_dy, -max_dz, max_dz);

    float sc = P->splat_scale;
    float u_cv_x = (P->flip_depth_x ? -cell_x : cell_x) * sc;
    float u_cv_y = 0.0f;
    float u_cv_z = dz_dx * sc;

    float v_cv_x = 0.0f;
    float v_cv_y = cell_y * sc;
    float v_cv_z = dz_dy * sc;

    // Transform center and tangent semi-axes into Kononect World (X right, Y up, Z forward)
    // (extrinsics belong to the RGB lens; a Kinect's depth lens sits beside it)
    float xo = x_cv + (P->depth_is_kinect_ir ? P->tx_ir : 0.0f);
    float yo = y_cv + (P->depth_is_kinect_ir ? P->ty_ir : 0.0f);
    float zo = z + (P->depth_is_kinect_ir ? P->tz_ir : 0.0f);
    float wx = P->r00 * xo + P->r01 * yo + P->r02 * zo + P->tx;
    float wy = P->r10 * xo + P->r11 * yo + P->r12 * zo + P->ty;
    float wz = P->r20 * xo + P->r21 * yo + P->r22 * zo + P->tz;

    // Edge readings that another depth camera sees straight through are smeared between near and far surfaces.
    // The tolerance is wide so that a small alignment error between the cameras removes nothing real.
    if (adj_ok < 4 && (depth_sight_any(all_deps, chk, n_chk, P->cam_idx, wx, wy, wz, 0.20f, 0.07f) & GS_SEEN_THROUGH)) return;

    float ux = P->r00 * u_cv_x + P->r01 * u_cv_y + P->r02 * u_cv_z;
    float uy = P->r10 * u_cv_x + P->r11 * u_cv_y + P->r12 * u_cv_z;
    float uz = P->r20 * u_cv_x + P->r21 * u_cv_y + P->r22 * u_cv_z;

    float vx = P->r00 * v_cv_x + P->r01 * v_cv_y + P->r02 * v_cv_z;
    float vy = P->r10 * v_cv_x + P->r11 * v_cv_y + P->r12 * v_cv_z;
    float vz = P->r20 * v_cv_x + P->r21 * v_cv_y + P->r22 * v_cv_z;

    if (P->mirror_world_x) {
        wx = -wx; ux = -ux; vx = -vx;
    }

    // Guarantee consistent outward normal orientation: (u x v) MUST point toward the observing Kinect!
    float cam_ox = P->mirror_world_x ? -P->tx : P->tx;
    float cam_oy = P->ty;
    float cam_oz = P->tz;
    float nrm_x = uy * vz - uz * vy;
    float nrm_y = uz * vx - ux * vz;
    float nrm_z = ux * vy - uy * vx;
    if (nrm_x * (cam_ox - wx) + nrm_y * (cam_oy - wy) + nrm_z * (cam_oz - wz) < 0.0f) {
        vx = -vx; vy = -vy; vz = -vz;
    }

    // Determine splat color (0 = True RGB, 1 = Per-Camera accent shaded by depth, 2 = Metric Depth colormap)
    float cb = 160.0f, cg = 200.0f, cr = 180.0f;
    if (P->color_mode == 1) {
        float sh_d = gs_clamp(1.16f - 0.16f * z, 0.48f, 1.06f);
        cb = P->accent_b * sh_d;
        cg = P->accent_g * sh_d;
        cr = P->accent_r * sh_d;
    } else if (P->color_mode == 0 && P->has_rgb && d_rgb != nullptr) {
        float ur, vr;
        if (P->depth_is_kinect_ir) {
            float zr_c = z + P->tz_ir;
            if (zr_c < 0.25f) zr_c = 0.25f;
            float inv_zr = 1.0f / zr_c;
            float sx_r = (float)P->rgb_W / 640.0f;
            float sy_r = (float)P->rgb_H / 480.0f;
            ur = ((x_cv + P->tx_ir) * (P->fx_r * sx_r)) * inv_zr + (P->cx_r * sx_r);
            vr = ((y_cv + P->ty_ir) * (P->fy_r * sy_r)) * inv_zr + (P->cy_r * sy_r);
        } else {
            ur = ((float)x * (float)P->rgb_W) / (float)(P->W > 0 ? P->W : 1);
            vr = ((float)y * (float)P->rgb_H) / (float)(P->H > 0 ? P->H : 1);
        }
        sample_rgb_bilinear(d_rgb, P->rgb_W, P->rgb_H, ur, vr, cb, cg, cr);
    } else {
        float t = (P->z_max - z) / fmaxf(P->z_max - P->z_min, 0.1f);
        depth_colormap_turbo_approx(t, cb, cg, cr);
    }

    // Slightly higher opacity on interior solid surfels, gentler on isolated edge pixels
    int n_ok = adj_ok;
    float op = (n_ok >= 3) ? 0.94f : ((n_ok >= 1) ? 0.72f : 0.35f);

    unsigned int slot = atomicAdd(g_count, 1u);
    if ((int)slot >= max_gaussians) return;
    g_px[slot] = wx; g_py[slot] = wy; g_pz[slot] = wz;
    g_ux[slot] = ux; g_uy[slot] = uy; g_uz[slot] = uz;
    g_vx[slot] = vx; g_vy[slot] = vy; g_vz[slot] = vz;
    g_bgr_op[slot] = pack_bgra(cb, cg, cr, op);
    g_meta[slot] = ((unsigned int)(P->cam_idx & 0xFF)) | (0u << 8) | ((unsigned int)(n_ok * 60) << 16);
}

// Kernel 2: Multi-View RGB Photometric Contribution from calibrated PS3 Eyes / Webcams / other Kinects!
// Refines Gaussian albedo in shadowed/multi-angle regions & attenuates isolated inconsistent outliers.
extern "C" __global__ void k_multiview_rgb_contribute(
    const float* __restrict__ g_px, const float* __restrict__ g_py, const float* __restrict__ g_pz,
    unsigned int* __restrict__ g_bgr_op,
    unsigned int* __restrict__ g_meta,
    const unsigned char* __restrict__ aux_rgb,
    const AuxCamParams* __restrict__ A,
    int n_gaussians,
    int color_mode
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_gaussians) return;
    float wx = g_px[idx];
    float wy = g_py[idx];
    float wz = g_pz[idx];
    if (A->mirror_world_x) wx = -wx;

    float xc = A->r00 * wx + A->r01 * wy + A->r02 * wz + A->tx;
    float yc = A->r10 * wx + A->r11 * wy + A->r12 * wz + A->ty;
    float zc = A->r20 * wx + A->r21 * wy + A->r22 * wz + A->tz;
    if (zc <= 0.30f || zc >= 6.50f) return;

    float inv_z = 1.0f / zc;
    float u, v;
    aux_project(A, xc, yc, inv_z, u, v);
    if (u < 2.0f || u >= (float)(A->W - 3) || v < 2.0f || v >= (float)(A->H - 3)) return;

    float ab, ag, ar;
    sample_rgb_bilinear(aux_rgb, A->W, A->H, u, v, ab, ag, ar);
    ab *= A->gain_b; ag *= A->gain_g; ar *= A->gain_r;

    unsigned int pk = g_bgr_op[idx];
    float cb = (float)(pk & 0xFFu);
    float cg = (float)((pk >> 8) & 0xFFu);
    float cr = (float)((pk >> 16) & 0xFFu);
    float op = (float)((pk >> 24) & 0xFFu) * (1.0f / 255.0f);

    // Chromatic agreement between Kinect RGB and Auxiliary PS3 Eye / Webcam RGB (normalized against exposure shift!)
    float l_k = 0.114f * cb + 0.587f * cg + 0.299f * cr + 1.0f;
    float l_a = 0.114f * ab + 0.587f * ag + 0.299f * ar + 1.0f;
    float d_ch = fabsf(cb / l_k - ab / l_a) + fabsf(cg / l_k - ag / l_a) + fabsf(cr / l_k - ar / l_a);

    // The Kinect's own color is registered to its depth. Borrow from another camera only where the Kinect is too dark.
    if (color_mode == 0 && d_ch < 0.42f && l_k < 28.0f && l_a > 36.0f) {
        float w_aux = 0.38f;
        cb = (1.0f - w_aux) * cb + w_aux * ab;
        cg = (1.0f - w_aux) * cg + w_aux * ag;
        cr = (1.0f - w_aux) * cr + w_aux * ar;
        op = fminf(0.98f, op + 0.04f);
    } else if (d_ch > 1.05f && op < 0.65f) {
        // Isolated edge Gaussian disagrees strongly with auxiliary camera -> gently suppress floating outlier!
        op *= 0.72f;
    }
    g_bgr_op[idx] = pack_bgra(cb, cg, cr, op);
}

// Kernel 3: Live GPU Multi-View Plane-Sweep Photometric ZNCC Stereo Gaussian Spawner!
// Sweeps D=32 inverse-depth planes from calibrated reference RGB camera (e.g. PS3 Eye 0) into partner RGB camera
// (e.g. PS3 Eye 1 or Kinect RGB), spawning brand-new metric 3D Surfel Gaussians directly into the unified cloud!
extern "C" __global__ void k_plane_sweep_stereo_spawn(
    const unsigned char* __restrict__ ref_rgb,
    const AuxCamParams* __restrict__ A_ref,
    const unsigned char* __restrict__ nbr_rgb,
    const AuxCamParams* __restrict__ A_nbr,
    int grid_W,
    int grid_H,
    int num_planes,
    float z_min,
    float z_max,
    int color_mode,
    float zncc_thresh,
    float* __restrict__ g_px, float* __restrict__ g_py, float* __restrict__ g_pz,
    float* __restrict__ g_ux, float* __restrict__ g_uy, float* __restrict__ g_uz,
    float* __restrict__ g_vx, float* __restrict__ g_vy, float* __restrict__ g_vz,
    unsigned int* __restrict__ g_bgr_op,
    unsigned int* __restrict__ g_meta,
    unsigned int* __restrict__ g_count,
    int max_gaussians,
    const float* __restrict__ all_deps,
    const DepthCheckCam* __restrict__ chk,
    int n_chk,
    unsigned int* __restrict__ verdict   // [0] confirmed by a depth camera, [1] contradicted
) {
    int gx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int gy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (gx >= grid_W || gy >= grid_H) return;

    float u0 = ((float)gx + 0.5f) * ((float)A_ref->W / (float)grid_W);
    float v0 = ((float)gy + 0.5f) * ((float)A_ref->H / (float)grid_H);
    if (u0 < 4.0f || u0 >= (float)(A_ref->W - 4) || v0 < 4.0f || v0 >= (float)(A_ref->H - 4)) return;

    // Sample 3x3 RGB (27-channel!) patch around (u0, v0) in ref camera (2 px step on QVGA, 3 px on VGA for wide baseline discrimination)
    float p_step = (A_ref->W <= 360) ? 2.0f : 3.0f;
    float p_ref[27];
    float mean_r = 0.0f;
    float mb_r = 0.0f, mg_r = 0.0f, mr_r = 0.0f;
    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float b, g, r;
            sample_rgb_bilinear(ref_rgb, A_ref->W, A_ref->H, u0 + (float)dx * p_step, v0 + (float)dy * p_step, b, g, r);
            p_ref[k++] = b; p_ref[k++] = g; p_ref[k++] = r;
            mean_r += (b + g + r);
            mb_r += b; mg_r += g; mr_r += r;
        }
    }
    mb_r *= (1.0f / 9.0f); mg_r *= (1.0f / 9.0f); mr_r *= (1.0f / 9.0f);
    mean_r *= (1.0f / 27.0f);
    float var_r = 0.0f;
    for (int i = 0; i < 27; ++i) {
        p_ref[i] -= mean_r;
        var_r += p_ref[i] * p_ref[i];
    }
    // Skip completely flat/untextured pixels in 2 cycles (prevents bogus matches on blank walls!)
    if (var_r < 450.0f) return;
    float inv_std_r = rsqrtf(var_r + 1e-4f);

    // Precompute camera-local unit-Z ray + 3x3 tangent basis in World coordinates
    float inv_fx = 1.0f / fmaxf(A_ref->fx, 1.0f);
    float inv_fy = 1.0f / fmaxf(A_ref->fy, 1.0f);
    float dx_d = (u0 - A_ref->cx) * inv_fx;
    float dy_d = (v0 - A_ref->cy) * inv_fy;
    float dx_r = dx_d, dy_r = dy_d;
    for (int it = 0; it < 4; ++it) {   // undo the lens distortion
        float r2 = dx_r * dx_r + dy_r * dy_r;
        if (r2 > 1.0f) r2 = 1.0f;
        float idd = 1.0f / fmaxf(1.0f + r2 * (A_ref->k1 + r2 * A_ref->k2), 0.4f);
        dx_r = dx_d * idd; dy_r = dy_d * idd;
    }
    float rwx = A_ref->ir00 * dx_r + A_ref->ir01 * dy_r + A_ref->ir02;
    float rwy = A_ref->ir10 * dx_r + A_ref->ir11 * dy_r + A_ref->ir12;
    float rwz = A_ref->ir20 * dx_r + A_ref->ir21 * dy_r + A_ref->ir22;

    float du_wx = (p_step * inv_fx) * A_ref->ir00;
    float du_wy = (p_step * inv_fx) * A_ref->ir10;
    float du_wz = (p_step * inv_fx) * A_ref->ir20;
    float dv_wx = (p_step * inv_fy) * A_ref->ir01;
    float dv_wy = (p_step * inv_fy) * A_ref->ir11;
    float dv_wz = (p_step * inv_fy) * A_ref->ir21;

    float inv_zmin = 1.0f / fmaxf(z_min, 0.35f);
    float inv_zmax = 1.0f / fmaxf(z_max, z_min + 0.5f);
    float scores[64];
    int n_pl = num_planes > 64 ? 64 : num_planes;
    float best_sc = -1.0f;
    int best_d = -1;

    for (int d = 0; d < n_pl; ++d) {
        float frac = (float)d / (float)(n_pl > 1 ? (n_pl - 1) : 1);
        float z = 1.0f / (inv_zmin + frac * (inv_zmax - inv_zmin));

        float sum_n = 0.0f;
        float sum_n2 = 0.0f;
        float sum_rn = 0.0f;
        float mb_n = 0.0f, mg_n = 0.0f, mr_n = 0.0f;
        int valid_p = 1;
        int idx_p = 0;
        for (int py = -1; py <= 1 && valid_p; ++py) {
            for (int px = -1; px <= 1; ++px) {
                float wx = A_ref->cw_x + z * (rwx + (float)px * du_wx + (float)py * dv_wx);
                float wy = A_ref->cw_y + z * (rwy + (float)px * du_wy + (float)py * dv_wy);
                float wz = A_ref->cw_z + z * (rwz + (float)px * du_wz + (float)py * dv_wz);
                float xc = A_nbr->r00 * wx + A_nbr->r01 * wy + A_nbr->r02 * wz + A_nbr->tx;
                float yc = A_nbr->r10 * wx + A_nbr->r11 * wy + A_nbr->r12 * wz + A_nbr->ty;
                float zc = A_nbr->r20 * wx + A_nbr->r21 * wy + A_nbr->r22 * wz + A_nbr->tz;
                if (zc <= 0.30f) { valid_p = 0; break; }
                float un, vn;
                aux_project(A_nbr, xc, yc, 1.0f / zc, un, vn);
                if (un < 1.0f || un >= (float)(A_nbr->W - 2) || vn < 1.0f || vn >= (float)(A_nbr->H - 2)) {
                    valid_p = 0; break;
                }
                float b, g, r;
                sample_rgb_bilinear(nbr_rgb, A_nbr->W, A_nbr->H, un, vn, b, g, r);
                sum_n += (b + g + r);
                sum_n2 += (b * b + g * g + r * r);
                sum_rn += p_ref[idx_p] * b + p_ref[idx_p + 1] * g + p_ref[idx_p + 2] * r;
                idx_p += 3;
                mb_n += b; mg_n += g; mr_n += r;
            }
        }
        float sc = -1.0f;
        if (valid_p) {
            mb_n *= (1.0f / 9.0f); mg_n *= (1.0f / 9.0f); mr_n *= (1.0f / 9.0f);
            float col_diff = fabsf(mb_r - mb_n) + fabsf(mg_r - mg_n) + fabsf(mr_r - mr_n);
            // Since p_ref is already zero-mean, dot(p_ref, n - mean_n) == dot(p_ref, n) = sum_rn!
            float var_n = sum_n2 - (sum_n * sum_n) * (1.0f / 27.0f);
            if (var_n >= 300.0f && col_diff < 115.0f) {
                float zn = sum_rn * inv_std_r * rsqrtf(var_n + 1e-4f);
                sc = zn - 0.0018f * col_diff;
            }
        }
        scores[d] = sc;
        if (sc > best_sc) {
            best_sc = sc;
            best_d = d;
        }
    }

    // Strict uniqueness against non-adjacent depth hypotheses (|d - best_d| >= 4) -> ZERO false floaters!
    if (best_d <= 0 || best_d >= n_pl - 1) return;
    if (best_sc < zncc_thresh) return;
    float second_sc = -1.0f;
    for (int d = 0; d < n_pl; ++d) {
        if (abs(d - best_d) >= 4 && scores[d] > second_sc) second_sc = scores[d];
    }
    if ((best_sc - second_sc) < 0.08f) return;

    // Parabolic sub-plane inverse-depth refinement
    float best_prev_sc = scores[best_d - 1];
    float best_next_sc = scores[best_d + 1];
    float delta_d = 0.0f;
    if (best_prev_sc > -0.5f && best_next_sc > -0.5f) {
        float denom = best_prev_sc - 2.0f * best_sc + best_next_sc;
        if (fabsf(denom) > 1e-4f) {
            delta_d = gs_clamp(0.5f * (best_prev_sc - best_next_sc) / denom, -0.5f, 0.5f);
        }
    }
    float frac_ref = ((float)best_d + delta_d) / (float)(n_pl > 1 ? (n_pl - 1) : 1);
    float z_best = 1.0f / (inv_zmin + frac_ref * (inv_zmax - inv_zmin));
    if (!(z_best >= z_min && z_best <= z_max)) return;

    float wx = A_ref->cw_x + z_best * rwx;
    float wy = A_ref->cw_y + z_best * rwy;
    float wz = A_ref->cw_z + z_best * rwz;

    // Where a depth camera measured this spot, its reading wins; the match only tells how good this pair is
    int sight = depth_sight_any(all_deps, chk, n_chk, -1, wx, wy, wz, 0.08f, 0.04f);
    if (sight & GS_ON_SURFACE) { atomicAdd(verdict, 1u); return; }
    if (sight & GS_SEEN_THROUGH) { atomicAdd(verdict + 1, 1u); return; }

    // Spawned surfel footprint matches stereo grid cell size
    float step_u = ((float)A_ref->W / (float)grid_W) * 0.72f * z_best * inv_fx;
    float step_v = ((float)A_ref->H / (float)grid_H) * 0.72f * z_best * inv_fy;
    float ux = step_u * A_ref->ir00;
    float uy = step_u * A_ref->ir10;
    float uz = step_u * A_ref->ir20;
    float vx = step_v * A_ref->ir01;
    float vy = step_v * A_ref->ir11;
    float vz = step_v * A_ref->ir21;

    if (A_ref->mirror_world_x) {
        wx = -wx; ux = -ux; vx = -vx;
    }
    float cam_ox = A_ref->mirror_world_x ? -A_ref->cw_x : A_ref->cw_x;
    float cam_oy = A_ref->cw_y;
    float cam_oz = A_ref->cw_z;
    float nrm_x = uy * vz - uz * vy;
    float nrm_y = uz * vx - ux * vz;
    float nrm_z = ux * vy - uy * vx;
    if (nrm_x * (cam_ox - wx) + nrm_y * (cam_oy - wy) + nrm_z * (cam_oz - wz) < 0.0f) {
        vx = -vx; vy = -vy; vz = -vz;
    }

    float cb, cg, cr;
    if (color_mode == 1) {
        float sh_d = gs_clamp(1.16f - 0.16f * z_best, 0.48f, 1.06f);
        cb = A_ref->accent_b * sh_d;
        cg = A_ref->accent_g * sh_d;
        cr = A_ref->accent_r * sh_d;
    } else if (color_mode == 2) {
        float t = (z_max - z_best) / fmaxf(z_max - z_min, 0.1f);
        depth_colormap_turbo_approx(t, cb, cg, cr);
    } else {
        sample_rgb_bilinear(ref_rgb, A_ref->W, A_ref->H, u0, v0, cb, cg, cr);
        cb *= A_ref->gain_b; cg *= A_ref->gain_g; cr *= A_ref->gain_r;
    }

    float op = gs_clamp((best_sc - (zncc_thresh - 0.12f)) * 3.2f, 0.42f, 0.90f);
    unsigned int slot = atomicAdd(g_count, 1u);
    if ((int)slot >= max_gaussians) return;
    g_px[slot] = wx; g_py[slot] = wy; g_pz[slot] = wz;
    g_ux[slot] = ux; g_uy[slot] = uy; g_uz[slot] = uz;
    g_vx[slot] = vx; g_vy[slot] = vy; g_vz[slot] = vz;
    g_bgr_op[slot] = pack_bgra(cb, cg, cr, op);
    unsigned int conf_u8 = (unsigned int)gs_clamp(best_sc * 255.0f, 0.0f, 255.0f);
    g_meta[slot] = ((unsigned int)(A_ref->cam_idx & 0xFF)) | (1u << 8) | (conf_u8 << 16);
}

// ---------------------------------------------------------------------------
// Persistent 3D Spatial-Hashed Background Surfel Bank + Instant GPU Foreground Separation!
// ---------------------------------------------------------------------------
GS_INLINE unsigned int bg_pack_voxel_key(int vx, int vy, int vz) {
    // 10-bit signed coordinate per axis (+-511 voxels -> +-20.4 m at 4 cm voxels), non-zero key!
    unsigned int kx = (unsigned int)((vx + 512) & 0x3FF);
    unsigned int ky = (unsigned int)((vy + 512) & 0x3FF);
    unsigned int kz = (unsigned int)((vz + 512) & 0x3FF);
    return (kx | (ky << 10) | (kz << 20)) + 1u;  // 0u = EMPTY sentinel
}

GS_INLINE unsigned int bg_hash_u32(unsigned int k, int mask) {
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    k *= 0x846ca68bu;
    k ^= k >> 16;
    return k & (unsigned int)mask;
}

GS_INLINE int bg_hash_lookup(
    const unsigned int* __restrict__ hash_keys,
    const int* __restrict__ hash_vals,
    unsigned int key,
    int mask
) {
    unsigned int slot = bg_hash_u32(key, mask);
    for (int step = 0; step < 12; ++step) {
        unsigned int cur = hash_keys[(slot + (unsigned int)step) & (unsigned int)mask];
        if (cur == key) return hash_vals[(slot + (unsigned int)step) & (unsigned int)mask];
        if (cur == 0u) return -1;
    }
    return -1;
}

// Kernel B0: Clear persistent background hash table & counters
extern "C" __global__ void k_bg_hash_clear(
    unsigned int* __restrict__ hash_keys,
    int* __restrict__ hash_vals,
    unsigned int* __restrict__ bg_count,
    int hash_cap
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx == 0) *bg_count = 0u;
    if (idx >= hash_cap) return;
    hash_keys[idx] = 0u;
    hash_vals[idx] = -1;
}

// Kernel B1: Update persistent static-background 3D Gaussian map & classify live Gaussians (FG vs BG!)
extern "C" __global__ void k_bg_update_and_classify(
    float* __restrict__ g_px, float* __restrict__ g_py, float* __restrict__ g_pz,
    const float* __restrict__ g_ux, const float* __restrict__ g_uy, const float* __restrict__ g_uz,
    const float* __restrict__ g_vx, const float* __restrict__ g_vy, const float* __restrict__ g_vz,
    const unsigned int* __restrict__ g_bgr_op,
    unsigned int* __restrict__ g_meta,
    int n_live,
    unsigned int* __restrict__ hash_keys,
    int* __restrict__ hash_vals,
    unsigned int* __restrict__ bg_count,
    float* __restrict__ bg_px, float* __restrict__ bg_py, float* __restrict__ bg_pz,
    float* __restrict__ bg_ux, float* __restrict__ bg_uy, float* __restrict__ bg_uz,
    float* __restrict__ bg_vx, float* __restrict__ bg_vy, float* __restrict__ bg_vz,
    unsigned int* __restrict__ bg_bgr_op,
    unsigned int* __restrict__ bg_hits,
    int* __restrict__ bg_last_frame,
    int* __restrict__ bg_cam,
    unsigned int* __restrict__ fg_indices_out,
    unsigned int* __restrict__ fg_count_out,
    int max_fg_indices,
    const BgPersistParams* __restrict__ B
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_live) return;

    float wx = g_px[idx];
    float wy = g_py[idx];
    float wz = g_pz[idx];
    int vx = (int)floorf(wx * B->inv_voxel_m);
    int vy = (int)floorf(wy * B->inv_voxel_m);
    int vz = (int)floorf(wz * B->inv_voxel_m);
    if (vx < -500 || vx > 500 || vy < -500 || vy > 500 || vz < -500 || vz > 500) return;

    int mask = B->hash_cap - 1;
    // Check center voxel + 6-connected immediate neighbors for robust background match
    int matched_bg = -1;
    int mature_match = 0;
    const int dxs[7] = {0, -1, 1, 0, 0, 0, 0};
    const int dys[7] = {0, 0, 0, -1, 1, 0, 0};
    const int dzs[7] = {0, 0, 0, 0, 0, -1, 1};
    for (int nb = 0; nb < 7; ++nb) {
        unsigned int k_nb = bg_pack_voxel_key(vx + dxs[nb], vy + dys[nb], vz + dzs[nb]);
        int bid = bg_hash_lookup(hash_keys, hash_vals, k_nb, mask);
        if (bid >= 0 && bid < B->max_bg_surfels) {
            float dx = wx - bg_px[bid];
            float dy = wy - bg_py[bid];
            float dz = wz - bg_pz[bid];
            if (dx * dx + dy * dy + dz * dz <= B->match_dist2) {
                if ((int)bg_hits[bid] >= B->mature_hits) {
                    matched_bg = bid;
                    mature_match = 1;
                    break;
                } else if (nb == 0 && matched_bg < 0) {
                    matched_bg = bid;
                }
            }
        }
    }

    int in_person = 0;
    if (B->has_person_box) {
        in_person = (
            wx >= B->pmin_x && wx <= B->pmax_x &&
            wy >= B->pmin_y && wy <= B->pmax_y &&
            wz >= B->pmin_z && wz <= B->pmax_z
        );
    }

    int from_depth = (((g_meta[idx] >> 8) & 0xFFu) == 0u);
    if (mature_match && matched_bg >= 0) {
        // STATIC BACKGROUND MATCH -> tag live Gaussian as BG (fg=0), EMA-denoise persistent surfel!
        g_meta[idx] &= ~(1u << 24);
        // Slide the live reading onto the remembered surface, so walls and floors stop shimmering with sensor noise
        float nx = bg_uy[matched_bg] * bg_vz[matched_bg] - bg_uz[matched_bg] * bg_vy[matched_bg];
        float ny = bg_uz[matched_bg] * bg_vx[matched_bg] - bg_ux[matched_bg] * bg_vz[matched_bg];
        float nz = bg_ux[matched_bg] * bg_vy[matched_bg] - bg_uy[matched_bg] * bg_vx[matched_bg];
        float nn = nx * nx + ny * ny + nz * nz;
        if (nn > 1e-16f) {
            float off = 0.85f * ((bg_px[matched_bg] - wx) * nx + (bg_py[matched_bg] - wy) * ny + (bg_pz[matched_bg] - wz) * nz) / nn;
            g_px[idx] = wx + off * nx; g_py[idx] = wy + off * ny; g_pz[idx] = wz + off * nz;
        }
        if (!from_depth) return;
        int prev_f = atomicExch(&bg_last_frame[matched_bg], B->frame_id);
        if (prev_f != B->frame_id) {
            float a = B->ema_alpha;
            float ia = 1.0f - a;
            bg_px[matched_bg] = ia * bg_px[matched_bg] + a * wx;
            bg_py[matched_bg] = ia * bg_py[matched_bg] + a * wy;
            bg_pz[matched_bg] = ia * bg_pz[matched_bg] + a * wz;
            unsigned int pk_o = bg_bgr_op[matched_bg];
            unsigned int pk_n = g_bgr_op[idx];
            float ob = ia * (float)(pk_o & 0xFFu) + a * (float)(pk_n & 0xFFu);
            float og = ia * (float)((pk_o >> 8) & 0xFFu) + a * (float)((pk_n >> 8) & 0xFFu);
            float or_c = ia * (float)((pk_o >> 16) & 0xFFu) + a * (float)((pk_n >> 16) & 0xFFu);
            bg_bgr_op[matched_bg] = pack_bgra(ob, og, or_c, 0.92f);
            if (bg_cam[matched_bg] == (int)(g_meta[idx] & 0xFFu)) {   // smooth the orientation too
                bg_ux[matched_bg] = ia * bg_ux[matched_bg] + a * g_ux[idx];
                bg_uy[matched_bg] = ia * bg_uy[matched_bg] + a * g_uy[idx];
                bg_uz[matched_bg] = ia * bg_uz[matched_bg] + a * g_uz[idx];
                bg_vx[matched_bg] = ia * bg_vx[matched_bg] + a * g_vx[idx];
                bg_vy[matched_bg] = ia * bg_vy[matched_bg] + a * g_vy[idx];
                bg_vz[matched_bg] = ia * bg_vz[matched_bg] + a * g_vz[idx];
            }
            unsigned int h_cur = bg_hits[matched_bg];
            if (h_cur < 60u) bg_hits[matched_bg] = h_cur + 1u;
        }
        return;
    }

    // No mature BG match -> if BG map is ready, this Gaussian is DYNAMIC FOREGROUND HUMAN!
    if (B->bg_ready) {
        g_meta[idx] |= (1u << 24);
        unsigned int fslot = atomicAdd(fg_count_out, 1u);
        if (fg_indices_out != nullptr && (int)fslot < max_fg_indices) {
            fg_indices_out[fslot] = (unsigned int)idx;
        }
    }

    // Only learn/promote new background voxels OUTSIDE the actively tracked person's 3D bounding box!
    if (in_person) return;
    // The room is learned from measured depth only, never from stereo guesses
    if (!from_depth) return;

    if (matched_bg >= 0) {
        // Existing immature candidate voxel: bump hit count once per frame
        int prev_f = atomicExch(&bg_last_frame[matched_bg], B->frame_id);
        if (prev_f != B->frame_id) {
            float a = 0.25f;
            float ia = 0.75f;
            bg_px[matched_bg] = ia * bg_px[matched_bg] + a * wx;
            bg_py[matched_bg] = ia * bg_py[matched_bg] + a * wy;
            bg_pz[matched_bg] = ia * bg_pz[matched_bg] + a * wz;
            unsigned int h_cur = bg_hits[matched_bg];
            if (h_cur < 60u) bg_hits[matched_bg] = h_cur + 1u;
        }
        return;
    }

    // Insert brand-new candidate voxel into open-addressing spatial hash table (100% race-safe atomicCAS!)
    unsigned int key = bg_pack_voxel_key(vx, vy, vz);
    unsigned int slot = bg_hash_u32(key, mask);
    for (int step = 0; step < 12; ++step) {
        unsigned int hidx = (slot + (unsigned int)step) & (unsigned int)mask;
        unsigned int prev_k = atomicCAS(&hash_keys[hidx], 0u, key);
        if (prev_k == 0u) {
            unsigned int bid = atomicAdd(bg_count, 1u);
            if ((int)bid < B->max_bg_surfels) {
                bg_px[bid] = wx; bg_py[bid] = wy; bg_pz[bid] = wz;
                bg_ux[bid] = g_ux[idx]; bg_uy[bid] = g_uy[idx]; bg_uz[bid] = g_uz[idx];
                bg_vx[bid] = g_vx[idx]; bg_vy[bid] = g_vy[idx]; bg_vz[bid] = g_vz[idx];
                bg_bgr_op[bid] = g_bgr_op[idx];
                bg_hits[bid] = 1u;
                bg_last_frame[bid] = B->frame_id;
                bg_cam[bid] = (int)(g_meta[idx] & 0xFFu);
                __threadfence();
                hash_vals[hidx] = (int)bid;
            }
            return;
        }
        if (prev_k == key) return;
    }
}

// Kernel B3: Forget background that is no longer there. A surfel loses its hits when a depth camera looks straight
// through it (someone moved, a door opened, or it was noise), and unconfirmed surfels fade unless seen repeatedly.
extern "C" __global__ void k_bg_carve(
    const float* __restrict__ bg_px, const float* __restrict__ bg_py, const float* __restrict__ bg_pz,
    unsigned int* __restrict__ bg_hits,
    const int* __restrict__ bg_last_frame,
    const int* __restrict__ bg_cam,
    const unsigned int* __restrict__ bg_count,
    int max_bg_surfels,
    int frame_id,
    int mature_hits,
    const float* __restrict__ all_deps,
    const DepthCheckCam* __restrict__ chk,
    int n_chk
) {
    int bid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n_bg = (int)(*bg_count);
    if (n_bg > max_bg_surfels) n_bg = max_bg_surfels;
    if (bid >= n_bg) return;
    int h = (int)bg_hits[bid];
    if (h <= 0) return;
    int loss = 0;
    for (int c = 0; c < n_chk; ++c) {
        // The camera that measured the surfel judges it strictly; others get room for alignment error
        int own = (chk[c].view_idx == bg_cam[bid]);
        int s = depth_sight(all_deps + c * GS_DEPTH_SLOT, chk + c, bg_px[bid], bg_py[bid], bg_pz[bid],
                            own ? 0.07f : 0.20f, own ? 0.04f : 0.07f);
        if (s & GS_SEEN_THROUGH) loss += own ? 4 : 2;
    }
    if (loss == 0 && h < mature_hits && bg_last_frame[bid] != frame_id && ((frame_id + bid) & 1)) loss = 1;
    if (loss > 0) bg_hits[bid] = (unsigned int)(h > loss ? h - loss : 0);
}

// Kernel B4: Copy the surviving surfels into the spare bank and hash table, so forgotten ones free their slots
extern "C" __global__ void k_bg_compact(
    const float* const* __restrict__ src,     // 9 float arrays: position, u, v
    float* const* __restrict__ dst,
    const unsigned int* __restrict__ s_bgr, const unsigned int* __restrict__ s_hits,
    const int* __restrict__ s_last, const int* __restrict__ s_cam,
    unsigned int* __restrict__ t_bgr, unsigned int* __restrict__ t_hits,
    int* __restrict__ t_last, int* __restrict__ t_cam,
    const unsigned int* __restrict__ s_count, unsigned int* __restrict__ t_count,
    unsigned int* __restrict__ t_keys, int* __restrict__ t_vals,
    int max_bg_surfels, int hash_cap, float inv_voxel_m
) {
    int bid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n_bg = (int)(*s_count);
    if (n_bg > max_bg_surfels) n_bg = max_bg_surfels;
    if (bid >= n_bg || s_hits[bid] == 0u) return;
    int mask = hash_cap - 1;
    unsigned int key = bg_pack_voxel_key(
        (int)floorf(src[0][bid] * inv_voxel_m), (int)floorf(src[1][bid] * inv_voxel_m), (int)floorf(src[2][bid] * inv_voxel_m));
    unsigned int slot = bg_hash_u32(key, mask);
    for (int step = 0; step < 12; ++step) {
        unsigned int hidx = (slot + (unsigned int)step) & (unsigned int)mask;
        unsigned int prev_k = atomicCAS(&t_keys[hidx], 0u, key);
        if (prev_k == key) return;            // two surfels drifted into one voxel: keep the first
        if (prev_k != 0u) continue;
        unsigned int nid = atomicAdd(t_count, 1u);
        for (int a = 0; a < 9; ++a) dst[a][nid] = src[a][bid];
        t_bgr[nid] = s_bgr[bid]; t_hits[nid] = s_hits[bid];
        t_last[nid] = s_last[bid]; t_cam[nid] = s_cam[bid];
        t_vals[hidx] = (int)nid;
        return;
    }
}

// Kernel B2: Emit persistent background Gaussians to fill occlusion voids & blind-spot gaps behind moving users!
extern "C" __global__ void k_bg_emit_persistent_fill(
    const float* __restrict__ bg_px, const float* __restrict__ bg_py, const float* __restrict__ bg_pz,
    const float* __restrict__ bg_ux, const float* __restrict__ bg_uy, const float* __restrict__ bg_uz,
    const float* __restrict__ bg_vx, const float* __restrict__ bg_vy, const float* __restrict__ bg_vz,
    const unsigned int* __restrict__ bg_bgr_op,
    const unsigned int* __restrict__ bg_hits,
    const int* __restrict__ bg_last_frame,
    const unsigned int* __restrict__ bg_count,
    int max_bg_surfels,
    int frame_id,
    int mature_hits,
    float* __restrict__ g_px, float* __restrict__ g_py, float* __restrict__ g_pz,
    float* __restrict__ g_ux, float* __restrict__ g_uy, float* __restrict__ g_uz,
    float* __restrict__ g_vx, float* __restrict__ g_vy, float* __restrict__ g_vz,
    unsigned int* __restrict__ g_bgr_op,
    unsigned int* __restrict__ g_meta,
    unsigned int* __restrict__ g_count,
    int max_gaussians
) {
    int bid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n_bg = (int)(*bg_count);
    if (n_bg > max_bg_surfels) n_bg = max_bg_surfels;
    if (bid >= n_bg) return;
    if ((int)bg_hits[bid] < mature_hits) return;
    // Skip surfels already freshly observed on this exact frame (avoids redundant double splatting!)
    if (bg_last_frame[bid] == frame_id) return;

    unsigned int slot = atomicAdd(g_count, 1u);
    if ((int)slot >= max_gaussians) return;
    g_px[slot] = bg_px[bid]; g_py[slot] = bg_py[bid]; g_pz[slot] = bg_pz[bid];
    // Expand sparse voxel-hashed BG surfel tangent semi-axes to >= 0.024 m so persisted walls/floors
    // render as 100% solid watertight surfaces behind moving users with ZERO voxel-grid stippling!
    float ux = bg_ux[bid], uy = bg_uy[bid], uz = bg_uz[bid];
    float vx = bg_vx[bid], vy = bg_vy[bid], vz = bg_vz[bid];
    float lu2 = ux * ux + uy * uy + uz * uz;
    float lv2 = vx * vx + vy * vy + vz * vz;
    float su = (lu2 > 1e-10f) ? fmaxf(1.0f, 0.024f * rsqrtf(lu2)) : 1.0f;
    float sv = (lv2 > 1e-10f) ? fmaxf(1.0f, 0.024f * rsqrtf(lv2)) : 1.0f;
    su = fminf(su, 4.5f);
    sv = fminf(sv, 4.5f);
    g_ux[slot] = ux * su; g_uy[slot] = uy * su; g_uz[slot] = uz * su;
    g_vx[slot] = vx * sv; g_vy[slot] = vy * sv; g_vz[slot] = vz * sv;
    g_bgr_op[slot] = bg_bgr_op[bid];
    // source_kind = 2 (Persistent Background Fill), fg_flag = 0
    g_meta[slot] = (2u << 8) | (240u << 16);
}

// Helper: Project 3D Gaussian (mu, u_vec, v_vec) into 2D screen ellipse conic (inv_a, inv_b, inv_c, rad_x, rad_y)
GS_INLINE int project_gaussian_2d(
    float wx, float wy, float wz,
    float ux, float uy, float uz,
    float vx, float vy, float vz,
    const RenderCamParams* __restrict__ R,
    float& su, float& sv, float& sz,
    float& inv_a, float& inv_b, float& inv_c,
    float& rad_x, float& rad_y
) {
    if (R->has_crop_box) {
        if (wx < R->crop_min_x || wx > R->crop_max_x ||
            wy < R->crop_min_y || wy > R->crop_max_y ||
            wz < R->crop_min_z || wz > R->crop_max_z) {
            return 0;
        }
    }
    if (R->has_floor_xf) {
        float x0 = wx, y0 = wy, z0 = wz;
        wx = R->fl00 * x0 + R->fl01 * y0 + R->fl02 * z0 + R->flt0;
        wy = R->fl10 * x0 + R->fl11 * y0 + R->fl12 * z0 + R->flt1;
        wz = R->fl20 * x0 + R->fl21 * y0 + R->fl22 * z0 + R->flt2;

        float ux0 = ux, uy0 = uy, uz0 = uz;
        ux = R->fl00 * ux0 + R->fl01 * uy0 + R->fl02 * uz0;
        uy = R->fl10 * ux0 + R->fl11 * uy0 + R->fl12 * uz0;
        uz = R->fl20 * ux0 + R->fl21 * uy0 + R->fl22 * uz0;

        float vx0 = vx, vy0 = vy, vz0 = vz;
        vx = R->fl00 * vx0 + R->fl01 * vy0 + R->fl02 * vz0;
        vy = R->fl10 * vx0 + R->fl11 * vy0 + R->fl12 * vz0;
        vz = R->fl20 * vx0 + R->fl21 * vy0 + R->fl22 * vz0;
    }

    float dx = wx - R->cam_x;
    float dy = wy - R->cam_y;
    float dz = wz - R->cam_z;
    sz = dx * R->fx_v + dy * R->fy_v + dz * R->fz_v;
    if (sz <= 0.16f || sz >= 22.0f) return 0;

    // Dollhouse Back-Face Culling: when orbiting outside a closed multi-Kinect room, outer walls facing
    // AWAY from the virtual camera automatically cull cleanly so you see straight inside the solid 3D room!
    if (R->backface_cull) {
        float nx = uy * vz - uz * vy;
        float ny = uz * vx - ux * vz;
        float nz = ux * vy - uy * vx;
        float n2 = nx * nx + ny * ny + nz * nz;
        if (n2 > 1e-12f) {
            // Vector from surface toward virtual camera is (-dx, -dy, -dz)
            float dot_nv = -(nx * dx + ny * dy + nz * dz);
            float d2 = dx * dx + dy * dy + dz * dz;
            if (dot_nv < 0.08f * sqrtf(n2 * d2)) return 0;
        }
    }

    float xc = dx * R->rx + dy * R->ry + dz * R->rz;
    float yc = dx * R->ux + dy * R->uy + dz * R->uz;
    float inv_z = 1.0f / sz;
    float f_inv_z = R->f_px * inv_z;
    su = xc * f_inv_z + R->cx_o;
    sv = -yc * f_inv_z + R->cy_o;

    if (su < -14.0f || su > (float)(R->out_W + 14) || sv < -14.0f || sv > (float)(R->out_H + 14)) return 0;

    // Exact perspective Jacobian of 3D tangent semi-axes -> 2D screen covariance Sigma_2D = Ju*Ju^T + Jv*Jv^T + eps*I
    float u_r = ux * R->rx + uy * R->ry + uz * R->rz;
    float u_u = ux * R->ux + uy * R->uy + uz * R->uz;
    float u_f = ux * R->fx_v + uy * R->fy_v + uz * R->fz_v;

    float v_r = vx * R->rx + vy * R->ry + vz * R->rz;
    float v_u = vx * R->ux + vy * R->uy + vz * R->uz;
    float v_f = vx * R->fx_v + vy * R->fy_v + vz * R->fz_v;

    float xc_invz = xc * inv_z;
    float yc_invz = yc * inv_z;
    float jux = f_inv_z * (u_r - xc_invz * u_f);
    float juy = -f_inv_z * (u_u - yc_invz * u_f);
    float jvx = f_inv_z * (v_r - xc_invz * v_f);
    float jvy = -f_inv_z * (v_u - yc_invz * v_f);

    // Anti-aliasing low-pass floor (0.55 px^2) guarantees zero pixel dropouts on sub-pixel splats
    float a = jux * jux + jvx * jvx + 0.55f;
    float b = jux * juy + jvx * jvy;
    float c = juy * juy + jvy * jvy + 0.55f;

    // Clamp max semi-axis radius cleanly for bounded warp work
    float max_r = R->max_splat_px;
    float max_var = (max_r * 0.45f) * (max_r * 0.45f);
    if (a > max_var || c > max_var) {
        float sc_v = max_var / fmaxf(a, c);
        a *= sc_v; b *= sc_v; c *= sc_v;
    }

    float det = a * c - b * b;
    if (det < 1e-4f) return 0;
    float inv_det = 1.0f / det;
    inv_a = c * inv_det;
    inv_b = -b * inv_det;
    inv_c = a * inv_det;

    rad_x = fminf(max_r, 2.25f * sqrtf(a));
    rad_y = fminf(max_r, 2.25f * sqrtf(c));
    return 1;
}

// Kernel 4: Clear EWA splat framebuffer accumulators
extern "C" __global__ void k_splat_clear(
    unsigned int* __restrict__ zmin_u32,
    float* __restrict__ acc_b,
    float* __restrict__ acc_g,
    float* __restrict__ acc_r,
    float* __restrict__ acc_w,
    float* __restrict__ acc_z,
    int N_px
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N_px) return;
    zmin_u32[idx] = 0x7F7FFFFFu;  // FLT_MAX as sortable positive IEEE-754 uint32
    acc_b[idx] = 0.0f;
    acc_g[idx] = 0.0f;
    acc_r[idx] = 0.0f;
    acc_w[idx] = 0.0f;
    acc_z[idx] = 0.0f;
}

// Kernel 5: EWA Splat Pass 1 — Visibility Depth Core Pre-Pass (supports compact GPU FG index list = 18x fewer threads!)
extern "C" __global__ void k_splat_ewa_depth(
    const float* __restrict__ g_px, const float* __restrict__ g_py, const float* __restrict__ g_pz,
    const float* __restrict__ g_ux, const float* __restrict__ g_uy, const float* __restrict__ g_uz,
    const float* __restrict__ g_vx, const float* __restrict__ g_vy, const float* __restrict__ g_vz,
    const unsigned int* __restrict__ g_meta,
    const unsigned int* __restrict__ g_count,
    int max_gaussians,
    const unsigned int* __restrict__ fg_indices,
    const unsigned int* __restrict__ fg_count,
    const RenderCamParams* __restrict__ R,
    unsigned int* __restrict__ zmin_u32
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int idx = tid;
    if (R->fg_only && fg_indices != nullptr && fg_count != nullptr) {
        int n_fg = (int)(*fg_count);
        if (n_fg > max_gaussians) n_fg = max_gaussians;
        if (tid >= n_fg) return;
        idx = (int)fg_indices[tid];
    } else {
        int n_g = (int)(*g_count);
        if (n_g > max_gaussians) n_g = max_gaussians;
        if (idx >= n_g) return;
        if (R->fg_only && ((g_meta[idx] & (1u << 24)) == 0u)) return;
    }

    float su, sv, sz, inv_a, inv_b, inv_c, rad_x, rad_y;
    if (!project_gaussian_2d(
            g_px[idx], g_py[idx], g_pz[idx],
            g_ux[idx], g_uy[idx], g_uz[idx],
            g_vx[idx], g_vy[idx], g_vz[idx],
            R, su, sv, sz, inv_a, inv_b, inv_c, rad_x, rad_y)) {
        return;
    }

    // Tight 1.45-sigma core sets visibility horizon without eroding translucent Gaussian outer halos
    float rx_c = rad_x * 0.68f;
    float ry_c = rad_y * 0.68f;
    int x0 = max(0, (int)floorf(su - rx_c));
    int x1 = min(R->out_W - 1, (int)ceilf(su + rx_c));
    int y0 = max(0, (int)floorf(sv - ry_c));
    int y1 = min(R->out_H - 1, (int)ceilf(sv + ry_c));
    unsigned int z_bits = __float_as_uint(sz);

    for (int py = y0; py <= y1; ++py) {
        float dy = (float)py - sv;
        int row = py * R->out_W;
        for (int px = x0; px <= x1; ++px) {
            float dx = (float)px - su;
            float m2 = inv_a * dx * dx + 2.0f * inv_b * dx * dy + inv_c * dy * dy;
            if (m2 <= 2.25f) {
                atomicMin(&zmin_u32[row + px], z_bits);
            }
        }
    }
}

// Kernel 6: EWA Splat Pass 2 — Anisotropic Gaussian + Soft-Z Depth-Peel Blending Accumulation!
// Overlapping co-planar Gaussians from multiple Kinects & PS3 Eyes blend smoothly into ONE watertight surface!
extern "C" __global__ void k_splat_ewa_accum(
    const float* __restrict__ g_px, const float* __restrict__ g_py, const float* __restrict__ g_pz,
    const float* __restrict__ g_ux, const float* __restrict__ g_uy, const float* __restrict__ g_uz,
    const float* __restrict__ g_vx, const float* __restrict__ g_vy, const float* __restrict__ g_vz,
    const unsigned int* __restrict__ g_bgr_op,
    const unsigned int* __restrict__ g_meta,
    const unsigned int* __restrict__ g_count,
    int max_gaussians,
    const unsigned int* __restrict__ fg_indices,
    const unsigned int* __restrict__ fg_count,
    const RenderCamParams* __restrict__ R,
    const unsigned int* __restrict__ zmin_u32,
    float* __restrict__ acc_b,
    float* __restrict__ acc_g,
    float* __restrict__ acc_r,
    float* __restrict__ acc_w,
    float* __restrict__ acc_z
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int idx = tid;
    if (R->fg_only && fg_indices != nullptr && fg_count != nullptr) {
        int n_fg = (int)(*fg_count);
        if (n_fg > max_gaussians) n_fg = max_gaussians;
        if (tid >= n_fg) return;
        idx = (int)fg_indices[tid];
    } else {
        int n_g = (int)(*g_count);
        if (n_g > max_gaussians) n_g = max_gaussians;
        if (idx >= n_g) return;
        if (R->fg_only && ((g_meta[idx] & (1u << 24)) == 0u)) return;
    }

    float su, sv, sz, inv_a, inv_b, inv_c, rad_x, rad_y;
    if (!project_gaussian_2d(
            g_px[idx], g_py[idx], g_pz[idx],
            g_ux[idx], g_uy[idx], g_uz[idx],
            g_vx[idx], g_vy[idx], g_vz[idx],
            R, su, sv, sz, inv_a, inv_b, inv_c, rad_x, rad_y)) {
        return;
    }

    unsigned int pk = g_bgr_op[idx];
    float cb = (float)(pk & 0xFFu);
    float cg = (float)((pk >> 8) & 0xFFu);
    float cr = (float)((pk >> 16) & 0xFFu);
    float op = (float)((pk >> 24) & 0xFFu) * (1.0f / 255.0f);

    int x0 = max(0, (int)floorf(su - rad_x));
    int x1 = min(R->out_W - 1, (int)ceilf(su + rad_x));
    int y0 = max(0, (int)floorf(sv - rad_y));
    int y1 = min(R->out_H - 1, (int)ceilf(sv + rad_y));
    float inv_tau = 1.0f / fmaxf(R->tau_z, 0.008f);
    float z_cutoff = R->tau_z * 4.0f;

    for (int py = y0; py <= y1; ++py) {
        float dy = (float)py - sv;
        int row = py * R->out_W;
        for (int px = x0; px <= x1; ++px) {
            float dx = (float)px - su;
            float m2 = inv_a * dx * dx + 2.0f * inv_b * dx * dy + inv_c * dy * dy;
            if (m2 > 5.0625f) continue;  // 2.25-sigma ellipse cutoff
            int p_off = row + px;
            float z_front = __uint_as_float(zmin_u32[p_off]);
            // Readings of one surface differ by about 1% of the distance: within that, no splat hides another
            float dz = sz - z_front - 0.010f * z_front;
            if (dz > z_cutoff) continue;
            float wz = (dz > 0.0f) ? __expf(-dz * inv_tau) : 1.0f;
            float w = op * __expf(-0.5f * m2) * wz;
            if (w < 1e-4f) continue;
            atomicAdd(&acc_b[p_off], w * cb);
            atomicAdd(&acc_g[p_off], w * cg);
            atomicAdd(&acc_r[p_off], w * cr);
            atomicAdd(&acc_w[p_off], w);
            if (R->write_depth) atomicAdd(&acc_z[p_off], w * sz);
        }
    }
}

// Kernel 7: Resolve EWA splat accumulators -> anti-aliased BGRA canvas + optional dense metric depth map!
// blend_over_bg: 0 = overwrite splat pixels, 1 = blend over existing fb_bgra, 2 = ZERO-H2D constant (bg_b,bg_g,bg_r) fill+blend!
extern "C" __global__ void k_splat_ewa_resolve(
    const float* __restrict__ acc_b,
    const float* __restrict__ acc_g,
    const float* __restrict__ acc_r,
    const float* __restrict__ acc_w,
    const float* __restrict__ acc_z,
    unsigned char* __restrict__ fb_bgra,
    float* __restrict__ out_depth,
    int N_px,
    int blend_over_bg,
    float alpha_gain,
    float bg_b,
    float bg_g,
    float bg_r
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N_px) return;
    float w = acc_w[idx];
    int p4 = idx * 4;
    if (w <= 1e-4f) {
        if (out_depth != nullptr) out_depth[idx] = 0.0f;
        if (blend_over_bg == 2) {
            fb_bgra[p4]     = (unsigned char)bg_b;
            fb_bgra[p4 + 1] = (unsigned char)bg_g;
            fb_bgra[p4 + 2] = (unsigned char)bg_r;
            fb_bgra[p4 + 3] = 255u;
        }
        return;
    }
    float inv_w = 1.0f / w;
    float sb = acc_b[idx] * inv_w;
    float sg = acc_g[idx] * inv_w;
    float sr = acc_r[idx] * inv_w;
    if (out_depth != nullptr) {
        out_depth[idx] = (w >= 0.12f) ? (acc_z[idx] * inv_w) : 0.0f;
    }
    if (blend_over_bg == 1) {
        float alpha = 1.0f - __expf(-w * alpha_gain);
        float inv_a = 1.0f - alpha;
        fb_bgra[p4]     = (unsigned char)gs_clamp(sb * alpha + (float)fb_bgra[p4]     * inv_a + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 1] = (unsigned char)gs_clamp(sg * alpha + (float)fb_bgra[p4 + 1] * inv_a + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 2] = (unsigned char)gs_clamp(sr * alpha + (float)fb_bgra[p4 + 2] * inv_a + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 3] = 255u;
    } else if (blend_over_bg == 2) {
        float alpha = 1.0f - __expf(-w * alpha_gain);
        float inv_a = 1.0f - alpha;
        fb_bgra[p4]     = (unsigned char)gs_clamp(sb * alpha + bg_b * inv_a + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 1] = (unsigned char)gs_clamp(sg * alpha + bg_g * inv_a + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 2] = (unsigned char)gs_clamp(sr * alpha + bg_r * inv_a + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 3] = 255u;
    } else {
        fb_bgra[p4]     = (unsigned char)gs_clamp(sb + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 1] = (unsigned char)gs_clamp(sg + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 2] = (unsigned char)gs_clamp(sr + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 3] = 255u;
    }
}

// Kernel 8: Quadrant-Gated Joint-Bilateral Interior Micro-Crack Closure (`~0.07 ms`)!
// Closes 1-3 px pinholes/cracks strictly BETWEEN opposing concordant-depth splats (`z_span <= 0.14 m`) —
// NEVER dilates outer silhouettes and NEVER bridges foreground limbs onto background walls!
extern "C" __global__ void k_splat_ewa_gap_fill(
    const float* __restrict__ acc_b,
    const float* __restrict__ acc_g,
    const float* __restrict__ acc_r,
    const float* __restrict__ acc_w,
    const float* __restrict__ acc_z,
    const unsigned int* __restrict__ zmin_u32,
    unsigned char* __restrict__ fb_bgra,
    float* __restrict__ out_depth,
    int W,
    int H,
    int blend_over_bg,
    float alpha_gain
) {
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x < 2 || x >= W - 2 || y < 2 || y >= H - 2) return;
    int idx = y * W + x;
    if (acc_w[idx] >= 0.10f) return;

    float z_lo = 1e9f, z_hi = -1e9f;
    float sb = 0.0f, sg = 0.0f, sr = 0.0f, sz = 0.0f, sw = 0.0f;
    int has_l = 0, has_r = 0, has_u = 0, has_d = 0;
    int q_mask = 0;
    int n_nb = 0;

    for (int dy = -2; dy <= 2; ++dy) {
        int row = (y + dy) * W;
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int ni = row + x + dx;
            float wn = acc_w[ni];
            if (wn < 0.14f) continue;
            float zn = __uint_as_float(zmin_u32[ni]);
            if (!(zn > 0.16f && zn < 20.0f)) continue;
            if (zn < z_lo) z_lo = zn;
            if (zn > z_hi) z_hi = zn;
            float inv_wn = 1.0f / wn;
            float wt = 1.0f / (float)(dx * dx + dy * dy);
            sb += wt * (acc_b[ni] * inv_wn);
            sg += wt * (acc_g[ni] * inv_wn);
            sr += wt * (acc_r[ni] * inv_wn);
            sz += wt * zn;
            sw += wt;
            n_nb++;
            if (dx < 0) has_l = 1; else if (dx > 0) has_r = 1;
            if (dy < 0) has_u = 1; else if (dy > 0) has_d = 1;
            int qb = ((dx >= 0) ? 1 : 0) | ((dy >= 0) ? 2 : 0);
            q_mask |= (1 << qb);
        }
    }

    int n_q = ((q_mask & 1) != 0) + ((q_mask & 2) != 0) + ((q_mask & 4) != 0) + ((q_mask & 8) != 0);
    int enclosed = (n_q >= 3) || (has_l && has_r) || (has_u && has_d);
    if (!enclosed || n_nb < 3 || sw <= 1e-5f || (z_hi - z_lo) > 0.14f) return;

    float inv_sw = 1.0f / sw;
    float fb = sb * inv_sw;
    float fg = sg * inv_sw;
    float fr = sr * inv_sw;
    float fz = sz * inv_sw;

    if (out_depth != nullptr) {
        out_depth[idx] = fz;
    }
    int p4 = idx * 4;
    if (blend_over_bg) {
        float alpha = gs_clamp(0.82f * (1.0f - __expf(-sw * 0.5f * alpha_gain)), 0.35f, 0.96f);
        float inv_a = 1.0f - alpha;
        fb_bgra[p4]     = (unsigned char)gs_clamp(fb * alpha + (float)fb_bgra[p4]     * inv_a + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 1] = (unsigned char)gs_clamp(fg * alpha + (float)fb_bgra[p4 + 1] * inv_a + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 2] = (unsigned char)gs_clamp(fr * alpha + (float)fb_bgra[p4 + 2] * inv_a + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 3] = 255u;
    } else {
        fb_bgra[p4]     = (unsigned char)gs_clamp(fb + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 1] = (unsigned char)gs_clamp(fg + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 2] = (unsigned char)gs_clamp(fr + 0.5f, 0.0f, 255.0f);
        fb_bgra[p4 + 3] = 255u;
    }
}
"""


class _DepthViewParamsC(ctypes.Structure):
    _fields_ = [
        ("W", c_int), ("H", c_int), ("rgb_W", c_int), ("rgb_H", c_int),
        ("stride", c_int), ("dcol", c_int), ("flip_depth_x", c_int), ("depth_is_kinect_ir", c_int),
        ("has_rgb", c_int), ("color_mode", c_int), ("cam_idx", c_int), ("mirror_world_x", c_int),
        ("fx_d", c_float), ("fy_d", c_float), ("cx_d", c_float), ("cy_d", c_float),
        ("fx_r", c_float), ("fy_r", c_float), ("cx_r", c_float), ("cy_r", c_float),
        ("tx_ir", c_float), ("ty_ir", c_float), ("tz_ir", c_float),
        ("z_min", c_float), ("z_max", c_float), ("splat_scale", c_float),
        ("accent_b", c_float), ("accent_g", c_float), ("accent_r", c_float),
        ("r00", c_float), ("r01", c_float), ("r02", c_float),
        ("r10", c_float), ("r11", c_float), ("r12", c_float),
        ("r20", c_float), ("r21", c_float), ("r22", c_float),
        ("tx", c_float), ("ty", c_float), ("tz", c_float),
    ]


class _AuxCamParamsC(ctypes.Structure):
    _fields_ = [
        ("W", c_int), ("H", c_int), ("cam_idx", c_int), ("mirror_world_x", c_int),
        ("fx", c_float), ("fy", c_float), ("cx", c_float), ("cy", c_float),
        ("r00", c_float), ("r01", c_float), ("r02", c_float),
        ("r10", c_float), ("r11", c_float), ("r12", c_float),
        ("r20", c_float), ("r21", c_float), ("r22", c_float),
        ("tx", c_float), ("ty", c_float), ("tz", c_float),
        ("ir00", c_float), ("ir01", c_float), ("ir02", c_float),
        ("ir10", c_float), ("ir11", c_float), ("ir12", c_float),
        ("ir20", c_float), ("ir21", c_float), ("ir22", c_float),
        ("cw_x", c_float), ("cw_y", c_float), ("cw_z", c_float),
        ("accent_b", c_float), ("accent_g", c_float), ("accent_r", c_float),
        ("k1", c_float), ("k2", c_float),
        ("gain_b", c_float), ("gain_g", c_float), ("gain_r", c_float),
    ]


class _DepthCheckCamC(ctypes.Structure):
    _fields_ = [
        ("W", c_int), ("H", c_int), ("flip_x", c_int), ("view_idx", c_int),
        ("fx", c_float), ("fy", c_float), ("cx", c_float), ("cy", c_float),
        ("r00", c_float), ("r01", c_float), ("r02", c_float),
        ("r10", c_float), ("r11", c_float), ("r12", c_float),
        ("r20", c_float), ("r21", c_float), ("r22", c_float),
        ("tx", c_float), ("ty", c_float), ("tz", c_float),
    ]


class _RenderCamParamsC(ctypes.Structure):
    _fields_ = [
        ("out_W", c_int), ("out_H", c_int), ("has_floor_xf", c_int), ("blend_over_bg", c_int),
        ("backface_cull", c_int), ("write_depth", c_int), ("fg_only", c_int), ("has_crop_box", c_int),
        ("cam_x", c_float), ("cam_y", c_float), ("cam_z", c_float),
        ("rx", c_float), ("ry", c_float), ("rz", c_float),
        ("ux", c_float), ("uy", c_float), ("uz", c_float),
        ("fx_v", c_float), ("fy_v", c_float), ("fz_v", c_float),
        ("f_px", c_float), ("cx_o", c_float), ("cy_o", c_float),
        ("tau_z", c_float), ("max_splat_px", c_float), ("alpha_gain", c_float),
        ("bg_b", c_float), ("bg_g", c_float), ("bg_r", c_float),
        ("crop_min_x", c_float), ("crop_min_y", c_float), ("crop_min_z", c_float),
        ("crop_max_x", c_float), ("crop_max_y", c_float), ("crop_max_z", c_float),
        ("fl00", c_float), ("fl01", c_float), ("fl02", c_float), ("flt0", c_float),
        ("fl10", c_float), ("fl11", c_float), ("fl12", c_float), ("flt1", c_float),
        ("fl20", c_float), ("fl21", c_float), ("fl22", c_float), ("flt2", c_float),
    ]


class _BgPersistParamsC(ctypes.Structure):
    _fields_ = [
        ("hash_cap", c_int), ("max_bg_surfels", c_int), ("frame_id", c_int), ("mature_hits", c_int),
        ("has_person_box", c_int), ("bg_ready", c_int),
        ("inv_voxel_m", c_float), ("match_dist2", c_float), ("ema_alpha", c_float),
        ("pmin_x", c_float), ("pmin_y", c_float), ("pmin_z", c_float),
        ("pmax_x", c_float), ("pmax_y", c_float), ("pmax_z", c_float),
    ]


@dataclass
class GaussianSplatStats:
    """Per-frame live telemetry for Chrono GPU 3D Gaussian Splatting."""

    total_gaussians: int = 0
    kinect_gaussians: int = 0
    multiview_rgb_gaussians: int = 0
    persistent_bg_gaussians: int = 0
    foreground_gaussians: int = 0
    bg_map_size: int = 0
    bg_mature: bool = False
    aux_views_fused: int = 0
    stereo_pairs_swept: int = 0
    stereo_pairs_trusted: int = 0
    build_ms: float = 0.0
    render_ms: float = 0.0
    total_ms: float = 0.0
    backend_label: str = ""


def _compile_gaussian_splat_kernels(backend: str, arch_name: str) -> bytes:
    """Compile HIP/CUDA 3D Gaussian Splatting kernels once and cache to `HSACO_CACHE_DIR`."""
    from kononect.gpu_depth_fusion import _discover_hiprtc_candidates, _discover_nvrtc_candidates, _load_rtc_dll

    arch_clean = arch_name.split(":")[0]
    key = hashlib.sha256(f"{backend}|{arch_clean}|{_GPU_GAUSSIAN_SPLAT_SRC}".encode("utf-8")).hexdigest()[:20]
    ext = "hsaco" if backend == "rocm" else "ptx"
    HSACO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = HSACO_CACHE_DIR / f"chrono_gpu_gaussian_splat_{arch_clean}_{key}.{ext}"
    if cache_p.is_file() and cache_p.stat().st_size > 128:
        return cache_p.read_bytes()

    src_b = _GPU_GAUSSIAN_SPLAT_SRC.encode("utf-8")
    if backend == "rocm":
        rtc = None
        for cand in _discover_hiprtc_candidates():
            try:
                rtc = _load_rtc_dll(cand, win_dll=True)
                break
            except Exception:
                continue
        if rtc is None:
            raise RuntimeError("hiprtc not found for ChronoGpuGaussianSplatEngine JIT")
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
        assert rtc.hiprtcCreateProgram(ctypes.byref(prog), src_b, b"chrono_gaussian_splat.hip", 0, None, None) == 0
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
            raise RuntimeError("nvrtc not found for ChronoGpuGaussianSplatEngine JIT")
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
        for fb in ("compute_90", "compute_89", "compute_86", "compute_80", "compute_75"):
            if fb not in arch_try:
                arch_try.append(fb)
        code = b""
        last_err = ""
        for comp_arch in arch_try:
            prog = c_void_p(0)
            assert rtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"chrono_gaussian_splat.cu", 0, None, None) == 0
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


def _extrinsics_c2w_w2c(ext: CameraExtrinsics | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(C2W_R, C2W_t, W2C_R, W2C_t)` in float32 mapping between OpenCV camera & Kononect World (Y-up)."""
    if ext is None:
        c2w_r = np.diag([1.0, -1.0, 1.0]).astype(np.float32)
        c2w_t = np.zeros(3, dtype=np.float32)
        w2c_r = np.diag([1.0, -1.0, 1.0]).astype(np.float32)
        w2c_t = np.zeros(3, dtype=np.float32)
        return c2w_r, c2w_t, w2c_r, w2c_t
    sy = np.diag([1.0, -1.0, 1.0])
    R = np.asarray(ext.R_world_to_cam, dtype=np.float64)
    t = np.asarray(ext.t_world_to_cam, dtype=np.float64).reshape(3)
    w2c_r = (R @ sy).astype(np.float32)
    w2c_t = t.astype(np.float32)
    c2w_r = (sy @ R.T).astype(np.float32)
    c2w_t = np.asarray(ext.camera_center_world(), dtype=np.float32).reshape(3)
    return c2w_r, c2w_t, w2c_r, w2c_t


class ChronoGpuGaussianSplatEngine:
    """100% GPU-Resident Live 3D Gaussian Splatting + Multi-View RGB-to-3D Depth Fusion Engine (Zero DirectML!)."""

    def __init__(
        self,
        *,
        max_gaussians: int = 262_144,
        max_fb_w: int = 1280,
        max_fb_h: int = 800,
        device_id: int = 0,
    ) -> None:
        from kononect.chrono_gpu_pose import ChronoGpuPoseContext, PinnedHostBuffer

        self.max_gaussians = int(max_gaussians)
        self.max_fb_w = int(max_fb_w)
        self.max_fb_h = int(max_fb_h)
        self.max_fb_px = self.max_fb_w * self.max_fb_h
        self.device_id = int(device_id)
        self.ctx = ChronoGpuPoseContext.get(self.device_id)
        self.backend_label = f"Chrono-{self.ctx.backend.upper()}-3DGS ({self.ctx.arch_name})"
        self._lock = threading.Lock()
        self._vram_ptrs: list[int] = []
        self._last_stats = GaussianSplatStats(backend_label=self.backend_label)
        self._current_count = 0
        self._current_fg_count = 0
        self._bg_hash_cap = 524_288  # Power of 2 (512K buckets @ 2.5 cm voxels)
        self._max_bg_surfels = 196_608
        self._bg_mature_hits = 5
        self._bg_inv_voxel_m = 40.0  # 2.5 cm voxels -> silky watertight room background fill!
        self._bg_compact_frame = 0
        self._bg_frame_id = 0
        self._bg_last_mode_key: tuple[int, bool] | None = None
        self._stereo_votes: dict[tuple[str, str], list[float]] = {}   # camera pair -> decayed [confirmed, contradicted]
        self._color_gain: dict[str, np.ndarray] = {}                  # RGB camera -> BGR gain that matches the Kinects
        self._color_tick = 0
        self._bg_cam_pose: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        with self.ctx.lock:
            self.ctx.ensure_device_current()
            code = _compile_gaussian_splat_kernels(self.ctx.backend, self.ctx.arch_name)
            self.mod = int(self.ctx.shim.cu_module_load_data(code))
            self.fn_reset = int(self.ctx.shim.cu_module_get_function(self.mod, "k_gs_reset_count"))
            self.fn_extract = int(self.ctx.shim.cu_module_get_function(self.mod, "k_depth_to_surfel_gaussians"))
            self.fn_mv_rgb = int(self.ctx.shim.cu_module_get_function(self.mod, "k_multiview_rgb_contribute"))
            self.fn_sweep = int(self.ctx.shim.cu_module_get_function(self.mod, "k_plane_sweep_stereo_spawn"))
            self.fn_bg_clear = int(self.ctx.shim.cu_module_get_function(self.mod, "k_bg_hash_clear"))
            self.fn_bg_upd = int(self.ctx.shim.cu_module_get_function(self.mod, "k_bg_update_and_classify"))
            self.fn_bg_emit = int(self.ctx.shim.cu_module_get_function(self.mod, "k_bg_emit_persistent_fill"))
            self.fn_bg_carve = int(self.ctx.shim.cu_module_get_function(self.mod, "k_bg_carve"))
            self.fn_bg_compact = int(self.ctx.shim.cu_module_get_function(self.mod, "k_bg_compact"))
            self.fn_clear = int(self.ctx.shim.cu_module_get_function(self.mod, "k_splat_clear"))
            self.fn_ewa_dep = int(self.ctx.shim.cu_module_get_function(self.mod, "k_splat_ewa_depth"))
            self.fn_ewa_acc = int(self.ctx.shim.cu_module_get_function(self.mod, "k_splat_ewa_accum"))
            self.fn_ewa_res = int(self.ctx.shim.cu_module_get_function(self.mod, "k_splat_ewa_resolve"))
            self.fn_gap_fill = int(self.ctx.shim.cu_module_get_function(self.mod, "k_splat_ewa_gap_fill"))

            def _alloc(nbytes: int) -> int:
                ptr = int(self.ctx.shim.cu_mem_alloc(max(256, (nbytes + 255) & ~255)))
                self._vram_ptrs.append(ptr)
                return ptr

            M = self.max_gaussians
            # Resident SoA 3D Gaussian Pool (~11.5 MB for 262K Gaussians)
            self.d_px = _alloc(M * 4); self.d_py = _alloc(M * 4); self.d_pz = _alloc(M * 4)
            self.d_ux = _alloc(M * 4); self.d_uy = _alloc(M * 4); self.d_uz = _alloc(M * 4)
            self.d_vx = _alloc(M * 4); self.d_vy = _alloc(M * 4); self.d_vz = _alloc(M * 4)
            self.d_bgr_op = _alloc(M * 4)
            self.d_meta = _alloc(M * 4)
            self.d_fg_indices = _alloc(M * 4)
            self.d_count = _alloc(256)
            self.d_fg_count = _alloc(256)

            # Resident Persistent Background 3D Spatial Hash + Surfel Bank (~10.5 MB VRAM), plus a spare of each that
            # `_compact_background` copies the surviving surfels into
            B = self._max_bg_surfels
            banks = [
                {
                    **{k: _alloc(self._bg_hash_cap * 4) for k in ("hkeys", "hvals")},
                    "count": _alloc(256),
                    **{k: _alloc(B * 4) for k in ("px", "py", "pz", "ux", "uy", "uz", "vx", "vy", "vz", "bgr_op", "hits", "last_f", "cam")},
                }
                for _ in range(2)
            ]
            self._bg_spare = banks[1]
            self._use_bg_bank(banks[0])
            self.d_bg_ptrs = _alloc(256)
            self.d_bg_params = _alloc(ctypes.sizeof(_BgPersistParamsC))

            # Resident sensor upload staging (up to 1280x720 RGB + 640x480 depth + 2nd RGB for plane-sweep)
            self._max_dep_bytes = 640 * 480 * 4
            self._max_check_cams = 8  # depth maps kept on the GPU to test splats against; more cameras still add splats
            self._max_rgb_bytes = 1280 * 720 * 3
            self.d_dep_in = _alloc(self._max_dep_bytes * (self._max_check_cams + 1))
            self.d_check_cams = _alloc(ctypes.sizeof(_DepthCheckCamC) * self._max_check_cams)
            self.d_verdict = _alloc(256)
            self.d_rgb_a = _alloc(self._max_rgb_bytes)
            self.d_rgb_b = _alloc(self._max_rgb_bytes)
            self.d_dp_params = _alloc(ctypes.sizeof(_DepthViewParamsC))
            self.d_aux_a = _alloc(ctypes.sizeof(_AuxCamParamsC))
            self.d_aux_b = _alloc(ctypes.sizeof(_AuxCamParamsC))
            self._max_batch_views = 4
            self._rc_stride = (ctypes.sizeof(_RenderCamParamsC) + 63) & ~63
            self.d_rc_params = _alloc(self._rc_stride * self._max_batch_views)

            # Resident EWA Splat Framebuffer (~24 MB for up to 1280x800)
            P = self.max_fb_px
            self.d_zmin = _alloc(P * 4)
            self.d_acc_b = _alloc(P * 4)
            self.d_acc_g = _alloc(P * 4)
            self.d_acc_r = _alloc(P * 4)
            self.d_acc_w = _alloc(P * 4)
            self.d_acc_z = _alloc(P * 4)
            self.d_fb_bgra = _alloc(P * 4)
            self.d_out_depth = _alloc(P * 4)

            # Pinned host staging buffers for fast async PCIe transfers
            self.h_count = PinnedHostBuffer(self.ctx.shim, (4,), np.uint32)
            self.h_fb_bgra = PinnedHostBuffer(self.ctx.shim, (self.max_fb_px * 4,), np.uint8)
            self.h_dep_in = PinnedHostBuffer(self.ctx.shim, (640 * 480,), np.float32)
            self.h_rgb_a = PinnedHostBuffer(self.ctx.shim, (self._max_rgb_bytes,), np.uint8)
            self.h_rgb_b = PinnedHostBuffer(self.ctx.shim, (self._max_rgb_bytes,), np.uint8)
            self.h_out_depth = PinnedHostBuffer(self.ctx.shim, (self.max_fb_px,), np.float32)
            self._h_dp_buf = PinnedHostBuffer(self.ctx.shim, ((ctypes.sizeof(_DepthViewParamsC) + 15) & ~15,), np.uint8)
            self._h_aux_a_buf = PinnedHostBuffer(self.ctx.shim, ((ctypes.sizeof(_AuxCamParamsC) + 15) & ~15,), np.uint8)
            self._h_aux_b_buf = PinnedHostBuffer(self.ctx.shim, ((ctypes.sizeof(_AuxCamParamsC) + 15) & ~15,), np.uint8)
            self._h_rc_buf = PinnedHostBuffer(self.ctx.shim, (self._rc_stride * self._max_batch_views,), np.uint8)
            self._h_check_buf = PinnedHostBuffer(self.ctx.shim, (ctypes.sizeof(_DepthCheckCamC) * self._max_check_cams,), np.uint8)
            self._h_verdict = PinnedHostBuffer(self.ctx.shim, (4,), np.uint32)
            self._h_bg_ptrs = PinnedHostBuffer(self.ctx.shim, (18,), np.uint64)
            self._h_bg_buf = PinnedHostBuffer(self.ctx.shim, ((ctypes.sizeof(_BgPersistParamsC) + 15) & ~15,), np.uint8)

            # Initialize clean empty persistent background voxel hash table on GPU
            self.ctx.shim.cu_launch_kernel(
                self.fn_bg_clear,
                ((self._bg_hash_cap + 255) // 256, 1, 1),
                (256, 1, 1),
                [c_uint64(self.d_bg_hkeys), c_uint64(self.d_bg_hvals), c_uint64(self.d_bg_count), c_int(self._bg_hash_cap)],
                0,
                self.ctx.stream,
            )
            self.ctx.shim.cu_stream_synchronize(self.ctx.stream)

    def _use_bg_bank(self, bank: dict[str, int]) -> None:
        self._bg_bank = bank
        for k, ptr in bank.items():
            setattr(self, f"d_bg_{k}", ptr)

    def _compact_background(self) -> None:
        """Drop forgotten background surfels, so that the map never fills up with old noise. Caller holds the locks."""
        sh, st = self.ctx.shim, self.ctx.stream
        old, new = self._bg_bank, self._bg_spare
        cols = ("px", "py", "pz", "ux", "uy", "uz", "vx", "vy", "vz")
        self._h_bg_ptrs.arr[:9] = [old[c] for c in cols]
        self._h_bg_ptrs.arr[9:18] = [new[c] for c in cols]
        sh.cu_memcpy_htod_async(self.d_bg_ptrs, self._h_bg_ptrs.ptr, 18 * 8, st)
        sh.cu_launch_kernel(
            self.fn_bg_clear, ((self._bg_hash_cap + 255) // 256, 1, 1), (256, 1, 1),
            [c_uint64(new["hkeys"]), c_uint64(new["hvals"]), c_uint64(new["count"]), c_int(self._bg_hash_cap)],
            0, st,
        )
        sh.cu_launch_kernel(
            self.fn_bg_compact, ((self._max_bg_surfels + 255) // 256, 1, 1), (256, 1, 1),
            [
                c_uint64(self.d_bg_ptrs), c_uint64(self.d_bg_ptrs + 9 * 8),
                *(c_uint64(b[k]) for b in (old, new) for k in ("bgr_op", "hits", "last_f", "cam")),
                c_uint64(old["count"]), c_uint64(new["count"]), c_uint64(new["hkeys"]), c_uint64(new["hvals"]),
                c_int(self._max_bg_surfels), c_int(self._bg_hash_cap), c_float(self._bg_inv_voxel_m),
            ],
            0, st,
        )
        sh.cu_stream_synchronize(st)
        self._bg_spare = old
        self._use_bg_bank(new)

    def _update_color_gain(self, cam: str, vw: Any, depth_views: Sequence[Any]) -> None:
        """Learn the per-channel gain that makes a webcam's picture match the Kinects' colors (webcams differ in white balance)."""
        intr, ext = getattr(vw, "intrinsics", None), getattr(vw, "extrinsics", None)
        if intr is None or ext is None:
            return
        rgb = vw.rgb_bgr
        h, w = rgb.shape[:2]
        ours, theirs = [], []
        for dv in depth_views:
            if getattr(dv, "rgb_bgr", None) is None or dv.rgb_bgr.size == 0:
                continue
            pts, cols = backproject_depth_to_world(
                dv.depth_m, getattr(dv, "extrinsics", None), rgb_bgr=dv.rgb_bgr,
                depth_intrinsics=getattr(dv, "depth_intrinsics", None), dcol=int(getattr(dv, "dcol", 0)),
                flip_depth_x=bool(getattr(dv, "flip_depth_x", False)),
                depth_is_kinect_ir=bool(getattr(dv, "depth_is_kinect_ir", True)), stride=16,
            )
            if pts.shape[0] == 0:
                continue
            uv, z = ext.project_world(pts, intr)
            uv = uv * (w / float(max(intr.width, 1)), h / float(max(intr.height, 1)))
            ok = (z > 0.3) & np.all(uv >= 2, axis=1) & (uv[:, 0] < w - 3) & (uv[:, 1] < h - 3)
            ui = uv[ok].astype(np.int32)
            ours.append(rgb[ui[:, 1], ui[:, 0]].astype(np.float32))
            theirs.append(cols[ok].astype(np.float32))
        if not ours:
            return
        a, k = np.concatenate(ours), np.concatenate(theirs)
        lit = (a.max(axis=1) > 40) & (a.max(axis=1) < 250) & (k.max(axis=1) > 40) & (k.max(axis=1) < 250)
        if int(np.count_nonzero(lit)) < 60:
            return
        g = np.clip(np.median((k[lit] + 4.0) / (a[lit] + 4.0), axis=0), 0.35, 4.0)
        old = self._color_gain.get(cam)
        self._color_gain[cam] = g if old is None else 0.85 * old + 0.15 * g

    def reset_background(self) -> None:
        """Clear the persistent 3D static-background Gaussian map so the engine re-learns the current room."""
        with self._lock:
            self._bg_frame_id = 0
            self._bg_compact_frame = 0
            with self.ctx.lock:
                self.ctx.ensure_device_current()
                sh = self.ctx.shim
                st = self.ctx.stream
                sh.cu_launch_kernel(
                    self.fn_bg_clear,
                    ((self._bg_hash_cap + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [c_uint64(self.d_bg_hkeys), c_uint64(self.d_bg_hvals), c_uint64(self.d_bg_count), c_int(self._bg_hash_cap)],
                    0,
                    st,
                )
                sh.cu_stream_synchronize(st)

    @property
    def last_stats(self) -> GaussianSplatStats:
        return self._last_stats

    def _read_count(self) -> int:
        sh, st = self.ctx.shim, self.ctx.stream
        sh.cu_memcpy_dtoh_async(self.h_count.ptr, self.d_count, 4, st)
        sh.cu_stream_synchronize(st)
        return min(int(self.h_count.arr[0]), self.max_gaussians)

    def _upload_rgb(self, rgb_bgr: np.ndarray, slot_b: bool = False) -> tuple[int, int, int]:
        """Copy contiguous `(H, W, 3)` uint8 BGR into pinned staging + async H2D -> `(dev_ptr, W, H)`."""
        arr = rgb_bgr
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) BGR image, got {arr.shape}")
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if h * w * 3 > self._max_rgb_bytes:
            arr = cv2.resize(arr, (640, 480), interpolation=cv2.INTER_LINEAR)
            h, w = 480, 640
        if arr.dtype != np.uint8 or not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.uint8)
        nbytes = h * w * 3
        hbuf = self.h_rgb_b if slot_b else self.h_rgb_a
        dptr = self.d_rgb_b if slot_b else self.d_rgb_a
        np.copyto(hbuf.arr[:nbytes], arr.ravel(), casting="unsafe")
        self.ctx.shim.cu_memcpy_htod_async(dptr, hbuf.ptr, nbytes, self.ctx.stream)
        return dptr, w, h

    @staticmethod
    def _fill_aux_params(
        dst_struct: _AuxCamParamsC,
        w: int,
        h: int,
        cam_idx: int,
        intr: CameraIntrinsics | None,
        ext: CameraExtrinsics | None,
        accent_bgr: tuple[int, int, int],
        mirror_world_x: bool,
        gain_bgr: np.ndarray | None = None,
    ) -> None:
        if intr is None:
            intr_u = CameraIntrinsics.default_pinhole(w, h, hfov_deg=60.0)
        elif intr.width != w or intr.height != h:
            intr_u = intr.scaled(w, h)
        else:
            intr_u = intr
        c2w_r, c2w_t, w2c_r, w2c_t = _extrinsics_c2w_w2c(ext)
        dst_struct.W = int(w)
        dst_struct.H = int(h)
        dst_struct.cam_idx = int(cam_idx)
        dst_struct.mirror_world_x = 1 if mirror_world_x else 0
        dst_struct.fx = float(intr_u.fx)
        dst_struct.fy = float(intr_u.fy)
        dst_struct.cx = float(intr_u.cx)
        dst_struct.cy = float(intr_u.cy)
        dst_struct.r00, dst_struct.r01, dst_struct.r02 = float(w2c_r[0, 0]), float(w2c_r[0, 1]), float(w2c_r[0, 2])
        dst_struct.r10, dst_struct.r11, dst_struct.r12 = float(w2c_r[1, 0]), float(w2c_r[1, 1]), float(w2c_r[1, 2])
        dst_struct.r20, dst_struct.r21, dst_struct.r22 = float(w2c_r[2, 0]), float(w2c_r[2, 1]), float(w2c_r[2, 2])
        dst_struct.tx, dst_struct.ty, dst_struct.tz = float(w2c_t[0]), float(w2c_t[1]), float(w2c_t[2])
        dst_struct.ir00, dst_struct.ir01, dst_struct.ir02 = float(c2w_r[0, 0]), float(c2w_r[0, 1]), float(c2w_r[0, 2])
        dst_struct.ir10, dst_struct.ir11, dst_struct.ir12 = float(c2w_r[1, 0]), float(c2w_r[1, 1]), float(c2w_r[1, 2])
        dst_struct.ir20, dst_struct.ir21, dst_struct.ir22 = float(c2w_r[2, 0]), float(c2w_r[2, 1]), float(c2w_r[2, 2])
        dst_struct.cw_x, dst_struct.cw_y, dst_struct.cw_z = float(c2w_t[0]), float(c2w_t[1]), float(c2w_t[2])
        dst_struct.accent_b = float(accent_bgr[0])
        dst_struct.accent_g = float(accent_bgr[1])
        dst_struct.accent_r = float(accent_bgr[2])
        dc = getattr(intr_u, "dist_coeffs", None)
        dst_struct.k1 = float(dc[0]) if dc is not None and len(dc) > 0 else 0.0
        dst_struct.k2 = float(dc[1]) if dc is not None and len(dc) > 1 else 0.0
        g = (1.0, 1.0, 1.0) if gain_bgr is None else gain_bgr
        dst_struct.gain_b, dst_struct.gain_g, dst_struct.gain_r = float(g[0]), float(g[1]), float(g[2])

    def _upload_depth_views(self, views: Sequence[Any], mirror_world_x: bool) -> tuple[dict[int, tuple[int, int, int, tuple[float, ...]]], int]:
        """Put every depth map on the GPU. Returns `({view index: (pointer, w, h, (fx, fy, cx, cy))}, cameras to check against)`."""
        sh, st = self.ctx.shim, self.ctx.stream
        out: dict[int, tuple[int, int, int, tuple[float, ...]]] = {}
        n_chk = 0
        for vi, vw in enumerate(views):
            dep = getattr(vw, "depth_m", None)
            if dep is None or dep.size == 0 or n_chk >= self._max_check_cams:
                continue
            ptr = self.d_dep_in + n_chk * self._max_dep_bytes
            w, h = self._upload_depth(dep, ptr)
            is_kir = bool(getattr(vw, "depth_is_kinect_ir", True))
            flip = bool(getattr(vw, "flip_depth_x", False))
            fx, fy, cx, cy = k = self._depth_k(vw)
            _, _, w2c_r, w2c_t = _extrinsics_c2w_w2c(getattr(vw, "extrinsics", None))
            if is_kir:
                w2c_t = w2c_t - np.asarray(T_IR_TO_RGB, dtype=np.float32)
            sx, sy = w / 640.0, h / 480.0
            half = 0.5 * float(getattr(vw, "dcol", 0)) if is_kir else 0.0
            c = _DepthCheckCamC.from_address(self._h_check_buf.ptr + n_chk * ctypes.sizeof(_DepthCheckCamC))
            c.W, c.H, c.flip_x, c.view_idx = w, h, int(flip), vi & 0xFF
            c.fx, c.fy, c.cx, c.cy = fx * sx, fy * sy, (cx + (half if flip else -half)) * sx, cy * sy
            mx = -1.0 if mirror_world_x else 1.0
            c.r00, c.r01, c.r02 = mx * float(w2c_r[0, 0]), float(w2c_r[0, 1]), float(w2c_r[0, 2])
            c.r10, c.r11, c.r12 = mx * float(w2c_r[1, 0]), float(w2c_r[1, 1]), float(w2c_r[1, 2])
            c.r20, c.r21, c.r22 = mx * float(w2c_r[2, 0]), float(w2c_r[2, 1]), float(w2c_r[2, 2])
            c.tx, c.ty, c.tz = float(w2c_t[0]), float(w2c_t[1]), float(w2c_t[2])
            out[vi] = (ptr, w, h, k)
            n_chk += 1
        if n_chk:
            sh.cu_memcpy_htod_async(self.d_check_cams, self._h_check_buf.ptr, n_chk * ctypes.sizeof(_DepthCheckCamC), st)
        return out, n_chk

    def _upload_depth(self, dep: np.ndarray, ptr: int) -> tuple[int, int]:
        h, w = int(dep.shape[0]), int(dep.shape[1])
        if h * w * 4 > self._max_dep_bytes:
            dep = cv2.resize(dep.astype(np.float32, copy=False), (640, 480), interpolation=cv2.INTER_NEAREST)
            h, w = 480, 640
        n = h * w
        np.copyto(self.h_dep_in.arr[:n], np.ascontiguousarray(dep, dtype=np.float32).ravel(), casting="unsafe")
        self.ctx.shim.cu_memcpy_htod_async(ptr, self.h_dep_in.ptr, n * 4, self.ctx.stream)
        self.ctx.shim.cu_stream_synchronize(self.ctx.stream)  # the pinned staging buffer is reused for the next camera
        return w, h

    @staticmethod
    def _depth_k(vw: Any) -> tuple[float, float, float, float]:
        """Depth lens `(fx, fy, cx, cy)` at 640x480."""
        d_intr = getattr(vw, "depth_intrinsics", None)
        if d_intr is not None:
            sx, sy = 640.0 / float(max(d_intr.width, 1)), 480.0 / float(max(d_intr.height, 1))
            return float(d_intr.fx) * sx, float(d_intr.fy) * sy, float(d_intr.cx) * sx, float(d_intr.cy) * sy
        if bool(getattr(vw, "depth_is_kinect_ir", True)):
            return float(FX_IR), float(FY_IR), float(CX_IR), float(CY_IR)
        return float(FX_RGB), float(FY_RGB), float(CX_RGB), float(CY_RGB)

    def build_scene(
        self,
        views: Sequence[Any],
        *,
        z_min: float = 0.35,
        z_max: float = 4.50,
        stride: int = 2,
        color_mode: str = "rgb",
        mirror_world_x: bool = False,
        rig_calibrated: bool = True,
        enable_multiview_rgb: bool = True,
        enable_plane_sweep_stereo: bool = True,
        persist_background: bool = True,
        person_box: tuple[np.ndarray, np.ndarray] | None = None,
        splat_scale: float = 0.64,
        zncc_thresh: float = 0.93,
    ) -> GaussianSplatStats:
        """Build the live VRAM 3D Gaussian Splat cloud from ALL Kinect RGB-D + calibrated PS3 Eye / Webcam RGB views."""
        t0 = time.perf_counter()
        cmode_s = str(color_mode or "rgb").lower()
        cmode_i = 1 if cmode_s == "camera" else (2 if cmode_s == "depth" else 0)
        st_i = max(1, int(stride))

        with self._lock:
            with self.ctx.lock:
                self.ctx.ensure_device_current()
                sh = self.ctx.shim
                st = self.ctx.stream

                sh.cu_launch_kernel(
                    self.fn_reset, (1, 1, 1), (1, 1, 1),
                    [c_uint64(self.d_count), c_uint64(self.d_fg_count)],
                    0, st,
                )
                mode_key_now = (cmode_i, bool(mirror_world_x))
                if persist_background and self._bg_last_mode_key is not None and self._bg_last_mode_key != mode_key_now:
                    self._bg_frame_id = 0
                    self._bg_compact_frame = 0
                    sh.cu_launch_kernel(
                        self.fn_bg_clear,
                        ((self._bg_hash_cap + 255) // 256, 1, 1),
                        (256, 1, 1),
                        [c_uint64(self.d_bg_hkeys), c_uint64(self.d_bg_hvals), c_uint64(self.d_bg_count), c_int(self._bg_hash_cap)],
                        0, st,
                    )
                if persist_background:
                    self._bg_last_mode_key = mode_key_now
                    # A camera that was realigned makes the remembered room stand beside the new one: start over
                    moved = False
                    for vi, vw in enumerate(views):
                        e = getattr(vw, "extrinsics", None)
                        if e is None or getattr(vw, "depth_m", None) is None:
                            continue
                        name = str(getattr(vw, "cam_id", vi))
                        pose = (np.asarray(e.R_world_to_cam, dtype=np.float64).copy(), np.asarray(e.t_world_to_cam, dtype=np.float64).copy())
                        old = self._bg_cam_pose.get(name)
                        if old is not None and (np.abs(old[0] - pose[0]).max() > 0.004 or np.abs(old[1] - pose[1]).max() > 0.01):
                            moved = True
                            self._bg_cam_pose[name] = pose
                        elif old is None:
                            self._bg_cam_pose[name] = pose
                    if moved:
                        self._bg_frame_id = 0
                        self._bg_compact_frame = 0
                        sh.cu_launch_kernel(
                            self.fn_bg_clear,
                            ((self._bg_hash_cap + 255) // 256, 1, 1),
                            (256, 1, 1),
                            [c_uint64(self.d_bg_hkeys), c_uint64(self.d_bg_hvals), c_uint64(self.d_bg_count), c_int(self._bg_hash_cap)],
                            0, st,
                        )

                # Stage 1: Extract oriented anisotropic 3D Surfel Gaussians from EVERY depth-bearing view (Kinects!)
                dp_struct = _DepthViewParamsC.from_address(self._h_dp_buf.ptr)
                rgb_views_cal: list[tuple[int, Any]] = []
                dep_slots, n_chk = self._upload_depth_views(views, bool(mirror_world_x))
                sight_args = [c_uint64(self.d_dep_in), c_uint64(self.d_check_cams), c_int(n_chk)]
                for vi, vw in enumerate(views):
                    rgb_arr = getattr(vw, "rgb_bgr", None)
                    dep_arr = getattr(vw, "depth_m", None)
                    if rgb_arr is not None and rgb_arr.size > 0:
                        rgb_views_cal.append((vi, vw))
                    if dep_arr is None or dep_arr.size == 0:
                        continue
                    if vi in dep_slots:
                        d_dep_p, dw, dh, dep_k = dep_slots[vi]
                    else:  # more depth cameras than check slots
                        d_dep_p = self.d_dep_in + self._max_check_cams * self._max_dep_bytes
                        dw, dh = self._upload_depth(dep_arr, d_dep_p)
                        dep_k = self._depth_k(vw)

                    has_rgb = (rgb_arr is not None and rgb_arr.size > 0 and cmode_i == 0)
                    if has_rgb:
                        assert rgb_arr is not None
                        d_rgb_p, rw, rh = self._upload_rgb(rgb_arr, slot_b=False)
                    else:
                        d_rgb_p, rw, rh = self.d_rgb_a, 640, 480

                    is_kir = bool(getattr(vw, "depth_is_kinect_ir", True))
                    fx_d, fy_d, cx_d, cy_d = dep_k

                    ext = getattr(vw, "extrinsics", None)
                    c2w_r, c2w_t, _, _ = _extrinsics_c2w_w2c(ext)
                    col_b = getattr(vw, "color_bgr", (168, 220, 92)) or (168, 220, 92)

                    dp_struct.W = dw; dp_struct.H = dh; dp_struct.rgb_W = rw; dp_struct.rgb_H = rh
                    dp_struct.stride = st_i
                    dp_struct.dcol = int(getattr(vw, "dcol", 0))
                    dp_struct.flip_depth_x = 1 if bool(getattr(vw, "flip_depth_x", False)) else 0
                    dp_struct.depth_is_kinect_ir = 1 if is_kir else 0
                    dp_struct.has_rgb = 1 if has_rgb else 0
                    dp_struct.color_mode = cmode_i
                    dp_struct.cam_idx = vi
                    dp_struct.mirror_world_x = 1 if mirror_world_x else 0
                    dp_struct.fx_d = fx_d; dp_struct.fy_d = fy_d; dp_struct.cx_d = cx_d; dp_struct.cy_d = cy_d
                    dp_struct.fx_r = float(FX_RGB); dp_struct.fy_r = float(FY_RGB); dp_struct.cx_r = float(CX_RGB); dp_struct.cy_r = float(CY_RGB)
                    dp_struct.tx_ir = float(T_IR_TO_RGB[0]); dp_struct.ty_ir = float(T_IR_TO_RGB[1]); dp_struct.tz_ir = float(T_IR_TO_RGB[2])
                    dp_struct.z_min = float(z_min); dp_struct.z_max = float(z_max)
                    dp_struct.splat_scale = float(splat_scale)
                    dp_struct.accent_b = float(col_b[0]); dp_struct.accent_g = float(col_b[1]); dp_struct.accent_r = float(col_b[2])
                    dp_struct.r00, dp_struct.r01, dp_struct.r02 = float(c2w_r[0, 0]), float(c2w_r[0, 1]), float(c2w_r[0, 2])
                    dp_struct.r10, dp_struct.r11, dp_struct.r12 = float(c2w_r[1, 0]), float(c2w_r[1, 1]), float(c2w_r[1, 2])
                    dp_struct.r20, dp_struct.r21, dp_struct.r22 = float(c2w_r[2, 0]), float(c2w_r[2, 1]), float(c2w_r[2, 2])
                    dp_struct.tx, dp_struct.ty, dp_struct.tz = float(c2w_t[0]), float(c2w_t[1]), float(c2w_t[2])
                    sh.cu_memcpy_htod_async(self.d_dp_params, self._h_dp_buf.ptr, ctypes.sizeof(_DepthViewParamsC), st)

                    sw = (dw + st_i - 1) // st_i
                    sh_g = (dh + st_i - 1) // st_i
                    sh.cu_launch_kernel(
                        self.fn_extract,
                        ((sw + 15) // 16, (sh_g + 15) // 16, 1),
                        (16, 16, 1),
                        [
                            c_uint64(d_dep_p), c_uint64(d_rgb_p), c_uint64(self.d_dp_params),
                            c_uint64(self.d_px), c_uint64(self.d_py), c_uint64(self.d_pz),
                            c_uint64(self.d_ux), c_uint64(self.d_uy), c_uint64(self.d_uz),
                            c_uint64(self.d_vx), c_uint64(self.d_vy), c_uint64(self.d_vz),
                            c_uint64(self.d_bgr_op), c_uint64(self.d_meta), c_uint64(self.d_count),
                            c_int(self.max_gaussians), *sight_args,
                        ],
                        0, st,
                    )
                    # Synchronize before reusing single pinned upload staging buffers for next camera view!
                    sh.cu_stream_synchronize(st)

                sh.cu_memcpy_dtoh_async(self.h_count.ptr, self.d_count, 4, st)
                sh.cu_stream_synchronize(st)
                n_kinect_g = min(int(self.h_count.arr[0]), self.max_gaussians)

                # Stage 2 & 3: Multi-View RGB Contribution from calibrated PS3 Eyes / Webcams / Secondary Kinects!
                aux_fused = 0
                pairs_swept = 0
                pairs_trusted = 0
                if cmode_i == 0 and rig_calibrated and dep_slots and (enable_multiview_rgb or enable_plane_sweep_stereo):
                    self._color_tick += 1
                    aux_rgb = [(vi, vw) for vi, vw in rgb_views_cal if vi not in dep_slots]
                    for n_a, (vi, vw) in enumerate(aux_rgb):
                        name = str(getattr(vw, "cam_id", vi))
                        # One camera per build at most, once a second or so: white balance changes slowly
                        if name not in self._color_gain or self._color_tick % 40 == (n_a * 7) % 40:
                            self._update_color_gain(name, vw, [views[d] for d in dep_slots])
                if rig_calibrated and len(rgb_views_cal) >= 2:
                    aux_a = _AuxCamParamsC.from_address(self._h_aux_a_buf.ptr)
                    aux_b = _AuxCamParamsC.from_address(self._h_aux_b_buf.ptr)

                    # 2A. Photometric albedo fusion & outlier pruning from every calibrated auxiliary RGB-only view!
                    if enable_multiview_rgb and n_kinect_g > 0:
                        for vi, vw in rgb_views_cal:
                            is_rgb_only = (getattr(vw, "depth_m", None) is None or getattr(vw, "depth_m").size == 0)
                            if not is_rgb_only:
                                continue
                            d_ra, rw, rh = self._upload_rgb(vw.rgb_bgr, slot_b=False)
                            col_b = getattr(vw, "color_bgr", (255, 190, 90)) or (255, 190, 90)
                            self._fill_aux_params(aux_a, rw, rh, vi, getattr(vw, "intrinsics", None), getattr(vw, "extrinsics", None), col_b, mirror_world_x,
                                                  self._color_gain.get(str(getattr(vw, "cam_id", vi))))
                            sh.cu_memcpy_htod_async(self.d_aux_a, self._h_aux_a_buf.ptr, ctypes.sizeof(_AuxCamParamsC), st)
                            sh.cu_launch_kernel(
                                self.fn_mv_rgb,
                                ((n_kinect_g + 255) // 256, 1, 1),
                                (256, 1, 1),
                                [
                                    c_uint64(self.d_px), c_uint64(self.d_py), c_uint64(self.d_pz),
                                    c_uint64(self.d_bgr_op), c_uint64(self.d_meta),
                                    c_uint64(d_ra), c_uint64(self.d_aux_a),
                                    c_int(n_kinect_g), c_int(cmode_i),
                                ],
                                0, st,
                            )
                            sh.cu_stream_synchronize(st)
                            aux_fused += 1

                    # 2B. GPU Plane-Sweep Stereo Gaussian Spawning from calibrated RGB camera pairs!
                    # Pairs every auxiliary RGB camera (PS3 Eye / Webcam) with its best calibrated stereo partner
                    # (baseline >= 0.12 m, viewing directions within 32 deg: a patch looks alike in both pictures only then).
                    # Every pair has to prove itself: matches that land where a depth camera measured something are
                    # compared with that reading, and a pair that is mostly wrong adds nothing.
                    if enable_plane_sweep_stereo:
                        aux_only_list = [
                            (vi, vw) for vi, vw in rgb_views_cal
                            if (getattr(vw, "depth_m", None) is None or getattr(vw, "depth_m").size == 0)
                        ]
                        # If >= 1 aux RGB camera exists, pair each aux cam with its best stereo partner;
                        # even with 0 aux cams, if 2+ Kinects have overlapping front/corner RGB views (< 75 deg),
                        # their stereo RGB pair can also spawn Gaussians inside matte-black voids!
                        refs_to_sweep = aux_only_list if aux_only_list else rgb_views_cal[:1]
                        for vi_a, vw_a in refs_to_sweep:
                            ext_a = getattr(vw_a, "extrinsics", None)
                            if ext_a is None:
                                continue
                            c_a = ext_a.camera_center_world()
                            fwd_a = _extrinsics_c2w_w2c(ext_a)[0][:, 2]
                            best_partner = None
                            best_score = -1.0
                            for vi_b, vw_b in rgb_views_cal:
                                if vi_b == vi_a:
                                    continue
                                ext_b = getattr(vw_b, "extrinsics", None)
                                if ext_b is None:
                                    continue
                                c_b = ext_b.camera_center_world()
                                base = float(np.linalg.norm(c_a - c_b))
                                if base < 0.12 or base > 3.20:
                                    continue
                                fwd_b = _extrinsics_c2w_w2c(ext_b)[0][:, 2]
                                cos_ang = float(np.dot(fwd_a, fwd_b))
                                if cos_ang < 0.848:
                                    continue
                                # Prefer moderate stereo baseline (~0.3-1.4 m) and good angular overlap
                                sc_pair = cos_ang * min(base, 1.2)
                                if sc_pair > best_score:
                                    best_score = sc_pair
                                    best_partner = (vi_b, vw_b)
                            if best_partner is None:
                                continue
                            vi_b, vw_b = best_partner
                            d_ra, rwa, rha = self._upload_rgb(vw_a.rgb_bgr, slot_b=False)
                            d_rb, rwb, rhb = self._upload_rgb(vw_b.rgb_bgr, slot_b=True)
                            col_a = getattr(vw_a, "color_bgr", (255, 190, 90)) or (255, 190, 90)
                            col_b = getattr(vw_b, "color_bgr", (168, 220, 92)) or (168, 220, 92)
                            self._fill_aux_params(aux_a, rwa, rha, vi_a, getattr(vw_a, "intrinsics", None), ext_a, col_a, mirror_world_x,
                                                  self._color_gain.get(str(getattr(vw_a, "cam_id", vi_a))))
                            self._fill_aux_params(aux_b, rwb, rhb, vi_b, getattr(vw_b, "intrinsics", None), getattr(vw_b, "extrinsics", None), col_b, mirror_world_x)
                            sh.cu_memcpy_htod_async(self.d_aux_a, self._h_aux_a_buf.ptr, ctypes.sizeof(_AuxCamParamsC), st)
                            sh.cu_memcpy_htod_async(self.d_aux_b, self._h_aux_b_buf.ptr, ctypes.sizeof(_AuxCamParamsC), st)

                            n_before = self._read_count()
                            self._h_verdict.arr[:] = 0
                            sh.cu_memcpy_htod_async(self.d_verdict, self._h_verdict.ptr, 8, st)
                            gw, gh = 160, 120
                            sh.cu_launch_kernel(
                                self.fn_sweep,
                                ((gw + 15) // 16, (gh + 15) // 16, 1),
                                (16, 16, 1),
                                [
                                    c_uint64(d_ra), c_uint64(self.d_aux_a),
                                    c_uint64(d_rb), c_uint64(self.d_aux_b),
                                    c_int(gw), c_int(gh), c_int(56),
                                    c_float(max(0.55, float(z_min))), c_float(min(4.80, float(z_max))),
                                    c_int(cmode_i), c_float(float(zncc_thresh)),
                                    c_uint64(self.d_px), c_uint64(self.d_py), c_uint64(self.d_pz),
                                    c_uint64(self.d_ux), c_uint64(self.d_uy), c_uint64(self.d_uz),
                                    c_uint64(self.d_vx), c_uint64(self.d_vy), c_uint64(self.d_vz),
                                    c_uint64(self.d_bgr_op), c_uint64(self.d_meta), c_uint64(self.d_count),
                                    c_int(self.max_gaussians), *sight_args, c_uint64(self.d_verdict),
                                ],
                                0, st,
                            )
                            sh.cu_memcpy_dtoh_async(self._h_verdict.ptr, self.d_verdict, 8, st)
                            sh.cu_stream_synchronize(st)
                            pairs_swept += 1
                            pair_key = (str(getattr(vw_a, "cam_id", vi_a)), str(getattr(vw_b, "cam_id", vi_b)))
                            votes = self._stereo_votes.setdefault(pair_key, [0.0, 0.0])
                            votes[0] = 0.9 * votes[0] + float(self._h_verdict.arr[0])
                            votes[1] = 0.9 * votes[1] + float(self._h_verdict.arr[1])
                            if sum(votes) >= 40.0 and votes[0] >= 0.5 * sum(votes):
                                pairs_trusted += 1
                            else:  # take this pair's splats back out
                                self._h_verdict.arr[2] = n_before
                                sh.cu_memcpy_htod_async(self.d_count, self._h_verdict.ptr + 8, 4, st)
                                sh.cu_stream_synchronize(st)

                    if aux_fused > 0 or pairs_swept > 0:
                        sh.cu_memcpy_dtoh_async(self.h_count.ptr, self.d_count, 4, st)
                        sh.cu_stream_synchronize(st)

                n_live_tot = min(int(self.h_count.arr[0]), self.max_gaussians)
                n_mv_rgb = max(0, n_live_tot - n_kinect_g)

                # Stage 4: Persistent 3D Spatial-Hashed Background Map Update, Foreground Classification & Hole Fill!
                n_bg_emitted = 0
                n_fg_live = 0
                bg_map_sz = 0
                bg_is_mature = False
                if persist_background and n_live_tot > 0:
                    self._bg_frame_id += 1
                    bg_is_mature = (self._bg_frame_id > self._bg_mature_hits)
                    bp = _BgPersistParamsC.from_address(self._h_bg_buf.ptr)
                    bp.hash_cap = self._bg_hash_cap
                    bp.max_bg_surfels = self._max_bg_surfels
                    bp.frame_id = self._bg_frame_id
                    bp.mature_hits = self._bg_mature_hits
                    bp.has_person_box = 1 if person_box is not None else 0
                    bp.bg_ready = 1 if bg_is_mature else 0
                    bp.inv_voxel_m = self._bg_inv_voxel_m
                    bp.match_dist2 = 0.068 * 0.068
                    bp.ema_alpha = 0.08
                    if person_box is not None:
                        p0, p1 = person_box
                        bp.pmin_x, bp.pmin_y, bp.pmin_z = float(p0[0]), float(p0[1]), float(p0[2])
                        bp.pmax_x, bp.pmax_y, bp.pmax_z = float(p1[0]), float(p1[1]), float(p1[2])
                    sh.cu_memcpy_htod_async(self.d_bg_params, self._h_bg_buf.ptr, ctypes.sizeof(_BgPersistParamsC), st)
                    sh.cu_launch_kernel(
                        self.fn_bg_upd,
                        ((n_live_tot + 255) // 256, 1, 1),
                        (256, 1, 1),
                        [
                            c_uint64(self.d_px), c_uint64(self.d_py), c_uint64(self.d_pz),
                            c_uint64(self.d_ux), c_uint64(self.d_uy), c_uint64(self.d_uz),
                            c_uint64(self.d_vx), c_uint64(self.d_vy), c_uint64(self.d_vz),
                            c_uint64(self.d_bgr_op), c_uint64(self.d_meta), c_int(n_live_tot),
                            c_uint64(self.d_bg_hkeys), c_uint64(self.d_bg_hvals), c_uint64(self.d_bg_count),
                            c_uint64(self.d_bg_px), c_uint64(self.d_bg_py), c_uint64(self.d_bg_pz),
                            c_uint64(self.d_bg_ux), c_uint64(self.d_bg_uy), c_uint64(self.d_bg_uz),
                            c_uint64(self.d_bg_vx), c_uint64(self.d_bg_vy), c_uint64(self.d_bg_vz),
                            c_uint64(self.d_bg_bgr_op), c_uint64(self.d_bg_hits), c_uint64(self.d_bg_last_f), c_uint64(self.d_bg_cam),
                            c_uint64(self.d_fg_indices), c_uint64(self.d_fg_count), c_int(self.max_gaussians),
                            c_uint64(self.d_bg_params),
                        ],
                        0, st,
                    )
                    if n_chk:
                        sh.cu_launch_kernel(
                            self.fn_bg_carve,
                            ((self._max_bg_surfels + 255) // 256, 1, 1),
                            (256, 1, 1),
                            [
                                c_uint64(self.d_bg_px), c_uint64(self.d_bg_py), c_uint64(self.d_bg_pz),
                                c_uint64(self.d_bg_hits), c_uint64(self.d_bg_last_f), c_uint64(self.d_bg_cam),
                                c_uint64(self.d_bg_count), c_int(self._max_bg_surfels),
                                c_int(self._bg_frame_id), c_int(self._bg_mature_hits), *sight_args,
                            ],
                            0, st,
                        )
                    if bg_is_mature:
                        sh.cu_launch_kernel(
                            self.fn_bg_emit,
                            ((self._max_bg_surfels + 255) // 256, 1, 1),
                            (256, 1, 1),
                            [
                                c_uint64(self.d_bg_px), c_uint64(self.d_bg_py), c_uint64(self.d_bg_pz),
                                c_uint64(self.d_bg_ux), c_uint64(self.d_bg_uy), c_uint64(self.d_bg_uz),
                                c_uint64(self.d_bg_vx), c_uint64(self.d_bg_vy), c_uint64(self.d_bg_vz),
                                c_uint64(self.d_bg_bgr_op), c_uint64(self.d_bg_hits), c_uint64(self.d_bg_last_f),
                                c_uint64(self.d_bg_count), c_int(self._max_bg_surfels),
                                c_int(self._bg_frame_id), c_int(self._bg_mature_hits),
                                c_uint64(self.d_px), c_uint64(self.d_py), c_uint64(self.d_pz),
                                c_uint64(self.d_ux), c_uint64(self.d_uy), c_uint64(self.d_uz),
                                c_uint64(self.d_vx), c_uint64(self.d_vy), c_uint64(self.d_vz),
                                c_uint64(self.d_bgr_op), c_uint64(self.d_meta), c_uint64(self.d_count),
                                c_int(self.max_gaussians),
                            ],
                            0, st,
                        )
                    sh.cu_memcpy_dtoh_async(self.h_count.ptr, self.d_count, 4, st)
                    sh.cu_memcpy_dtoh_async(self.h_count.ptr + 4, self.d_fg_count, 4, st)
                    sh.cu_memcpy_dtoh_async(self.h_count.ptr + 8, self.d_bg_count, 4, st)
                    sh.cu_stream_synchronize(st)
                    n_tot = min(int(self.h_count.arr[0]), self.max_gaussians)
                    n_fg_live = int(self.h_count.arr[1])
                    bg_map_sz = min(int(self.h_count.arr[2]), self._max_bg_surfels)
                    n_bg_emitted = max(0, n_tot - n_live_tot)
                    if bg_map_sz > 0.6 * self._max_bg_surfels and self._bg_frame_id - self._bg_compact_frame >= 120:
                        self._bg_compact_frame = self._bg_frame_id
                        self._compact_background()
                else:
                    n_tot = n_live_tot

                self._current_count = n_tot
                self._current_fg_count = min(n_fg_live, self.max_gaussians)

        build_ms = (time.perf_counter() - t0) * 1000.0
        self._last_stats = GaussianSplatStats(
            total_gaussians=n_tot,
            kinect_gaussians=n_kinect_g,
            multiview_rgb_gaussians=n_mv_rgb,
            persistent_bg_gaussians=n_bg_emitted,
            foreground_gaussians=n_fg_live,
            bg_map_size=bg_map_sz,
            bg_mature=bg_is_mature,
            aux_views_fused=aux_fused,
            stereo_pairs_swept=pairs_swept,
            stereo_pairs_trusted=pairs_trusted,
            build_ms=build_ms,
            render_ms=0.0,
            total_ms=build_ms,
            backend_label=self.backend_label,
        )
        return self._last_stats

    def render_splats_into_bgra(
        self,
        canvas_bgra: np.ndarray,
        *,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        f_px: float,
        cx_o: float,
        cy_o: float,
        floor_level: tuple[np.ndarray, np.ndarray] | None = None,
        tau_z: float = 0.026,
        max_splat_px: float = 5.5,
        alpha_gain: float = 8.0,
        blend_over_bg: bool = True,
        backface_cull: bool = True,
        fg_only: bool = False,
        crop_box: tuple[np.ndarray, np.ndarray] | None = None,
        enable_gap_fill: bool = True,
        return_depth: bool = False,
    ) -> np.ndarray | None:
        """Render the resident GPU 3D Gaussian cloud directly onto `canvas_bgra` `(H, W, 4)` uint8 using EWA splatting."""
        t0 = time.perf_counter()
        out_h, out_w = int(canvas_bgra.shape[0]), int(canvas_bgra.shape[1])
        n_px = out_h * out_w
        if self._current_count <= 0 or n_px <= 0:
            return np.zeros((out_h, out_w), dtype=np.float32) if return_depth else None
        if n_px > self.max_fb_px:
            # Clamp cleanly by rendering at half-res and upscaling if viewport exceeds 1280x800
            sc = math.sqrt(float(self.max_fb_px) / float(n_px)) * 0.98
            rw = max(64, int(out_w * sc))
            rh = max(64, int(out_h * sc))
            sub = cv2.resize(canvas_bgra, (rw, rh), interpolation=cv2.INTER_LINEAR)
            dep_sub = self.render_splats_into_bgra(
                sub,
                cam_pos=cam_pos, right=right, up=up, fwd=fwd,
                f_px=f_px * (float(rw) / float(out_w)),
                cx_o=cx_o * (float(rw) / float(out_w)),
                cy_o=cy_o * (float(rh) / float(out_h)),
                floor_level=floor_level,
                tau_z=tau_z, max_splat_px=max_splat_px, alpha_gain=alpha_gain,
                blend_over_bg=blend_over_bg, backface_cull=backface_cull,
                fg_only=fg_only, crop_box=crop_box, enable_gap_fill=enable_gap_fill,
                return_depth=return_depth,
            )
            cv2.resize(sub, (out_w, out_h), dst=canvas_bgra, interpolation=cv2.INTER_LINEAR)
            return cv2.resize(dep_sub, (out_w, out_h), interpolation=cv2.INTER_LINEAR) if (return_depth and dep_sub is not None) else None

        with self._lock:
            n_g = self._current_count
            if n_g <= 0:
                return np.zeros((out_h, out_w), dtype=np.float32) if return_depth else None
            rc = _RenderCamParamsC.from_address(self._h_rc_buf.ptr)
            rc.out_W = out_w; rc.out_H = out_h
            rc.has_floor_xf = 1 if floor_level is not None else 0
            rc.blend_over_bg = 1 if blend_over_bg else 0
            rc.backface_cull = 1 if backface_cull else 0
            rc.write_depth = 1 if return_depth else 0
            rc.fg_only = 1 if fg_only else 0
            rc.has_crop_box = 1 if crop_box is not None else 0
            if crop_box is not None:
                c0, c1 = crop_box
                rc.crop_min_x, rc.crop_min_y, rc.crop_min_z = float(c0[0]), float(c0[1]), float(c0[2])
                rc.crop_max_x, rc.crop_max_y, rc.crop_max_z = float(c1[0]), float(c1[1]), float(c1[2])
            rc.cam_x, rc.cam_y, rc.cam_z = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
            rc.rx, rc.ry, rc.rz = float(right[0]), float(right[1]), float(right[2])
            rc.ux, rc.uy, rc.uz = float(up[0]), float(up[1]), float(up[2])
            rc.fx_v, rc.fy_v, rc.fz_v = float(fwd[0]), float(fwd[1]), float(fwd[2])
            rc.f_px = float(f_px); rc.cx_o = float(cx_o); rc.cy_o = float(cy_o)
            rc.tau_z = float(tau_z); rc.max_splat_px = float(max_splat_px); rc.alpha_gain = float(alpha_gain)
            rc.bg_b = 0.0; rc.bg_g = 0.0; rc.bg_r = 0.0
            if floor_level is not None:
                fl_R = np.asarray(floor_level[0], dtype=np.float32)
                fl_t = np.asarray(floor_level[1], dtype=np.float32)
                rc.fl00, rc.fl01, rc.fl02, rc.flt0 = float(fl_R[0, 0]), float(fl_R[0, 1]), float(fl_R[0, 2]), float(fl_t[0])
                rc.fl10, rc.fl11, rc.fl12, rc.flt1 = float(fl_R[1, 0]), float(fl_R[1, 1]), float(fl_R[1, 2]), float(fl_t[1])
                rc.fl20, rc.fl21, rc.fl22, rc.flt2 = float(fl_R[2, 0]), float(fl_R[2, 1]), float(fl_R[2, 2]), float(fl_t[2])

            with self.ctx.lock:
                self.ctx.ensure_device_current()
                sh = self.ctx.shim
                st = self.ctx.stream
                n_bytes = n_px * 4
                sh.cu_memcpy_htod_async(self.d_rc_params, self._h_rc_buf.ptr, ctypes.sizeof(_RenderCamParamsC), st)
                if blend_over_bg:
                    arr_c = canvas_bgra if canvas_bgra.flags.c_contiguous else np.ascontiguousarray(canvas_bgra)
                    np.copyto(self.h_fb_bgra.arr[:n_bytes], arr_c.ravel(), casting="unsafe")
                    sh.cu_memcpy_htod_async(self.d_fb_bgra, self.h_fb_bgra.ptr, n_bytes, st)

                sh.cu_launch_kernel(
                    self.fn_clear, ((n_px + 255) // 256, 1, 1), (256, 1, 1),
                    [
                        c_uint64(self.d_zmin), c_uint64(self.d_acc_b), c_uint64(self.d_acc_g),
                        c_uint64(self.d_acc_r), c_uint64(self.d_acc_w), c_uint64(self.d_acc_z),
                        c_int(n_px),
                    ],
                    0, st,
                )
                use_fg_compact = bool(fg_only and self._current_fg_count > 0)
                n_launch = self._current_fg_count if use_fg_compact else n_g
                g_grid = ((max(1, n_launch) + 255) // 256, 1, 1)
                fg_idx_ptr = self.d_fg_indices if use_fg_compact else 0
                fg_cnt_ptr = self.d_fg_count if use_fg_compact else 0
                sh.cu_launch_kernel(
                    self.fn_ewa_dep, g_grid, (256, 1, 1),
                    [
                        c_uint64(self.d_px), c_uint64(self.d_py), c_uint64(self.d_pz),
                        c_uint64(self.d_ux), c_uint64(self.d_uy), c_uint64(self.d_uz),
                        c_uint64(self.d_vx), c_uint64(self.d_vy), c_uint64(self.d_vz),
                        c_uint64(self.d_meta),
                        c_uint64(self.d_count), c_int(self.max_gaussians),
                        c_uint64(fg_idx_ptr), c_uint64(fg_cnt_ptr),
                        c_uint64(self.d_rc_params), c_uint64(self.d_zmin),
                    ],
                    0, st,
                )
                sh.cu_launch_kernel(
                    self.fn_ewa_acc, g_grid, (256, 1, 1),
                    [
                        c_uint64(self.d_px), c_uint64(self.d_py), c_uint64(self.d_pz),
                        c_uint64(self.d_ux), c_uint64(self.d_uy), c_uint64(self.d_uz),
                        c_uint64(self.d_vx), c_uint64(self.d_vy), c_uint64(self.d_vz),
                        c_uint64(self.d_bgr_op), c_uint64(self.d_meta),
                        c_uint64(self.d_count), c_int(self.max_gaussians),
                        c_uint64(fg_idx_ptr), c_uint64(fg_cnt_ptr),
                        c_uint64(self.d_rc_params), c_uint64(self.d_zmin),
                        c_uint64(self.d_acc_b), c_uint64(self.d_acc_g), c_uint64(self.d_acc_r),
                        c_uint64(self.d_acc_w), c_uint64(self.d_acc_z),
                    ],
                    0, st,
                )
                out_dep_ptr = self.d_out_depth if return_depth else 0
                sh.cu_launch_kernel(
                    self.fn_ewa_res, ((n_px + 255) // 256, 1, 1), (256, 1, 1),
                    [
                        c_uint64(self.d_acc_b), c_uint64(self.d_acc_g), c_uint64(self.d_acc_r),
                        c_uint64(self.d_acc_w), c_uint64(self.d_acc_z),
                        c_uint64(self.d_fb_bgra), c_uint64(out_dep_ptr),
                        c_int(n_px), c_int(1 if blend_over_bg else 0), c_float(float(alpha_gain)),
                        c_float(0.0), c_float(0.0), c_float(0.0),
                    ],
                    0, st,
                )
                if enable_gap_fill:
                    sh.cu_launch_kernel(
                        self.fn_gap_fill,
                        ((out_w + 15) // 16, (out_h + 15) // 16, 1),
                        (16, 16, 1),
                        [
                            c_uint64(self.d_acc_b), c_uint64(self.d_acc_g), c_uint64(self.d_acc_r),
                            c_uint64(self.d_acc_w), c_uint64(self.d_acc_z), c_uint64(self.d_zmin),
                            c_uint64(self.d_fb_bgra), c_uint64(out_dep_ptr),
                            c_int(out_w), c_int(out_h), c_int(1 if blend_over_bg else 0), c_float(float(alpha_gain)),
                        ],
                        0, st,
                    )
                sh.cu_memcpy_dtoh_async(self.h_fb_bgra.ptr, self.d_fb_bgra, n_bytes, st)
                if return_depth:
                    sh.cu_memcpy_dtoh_async(self.h_out_depth.ptr, self.d_out_depth, n_px * 4, st)
                sh.cu_stream_synchronize(st)

                np.copyto(canvas_bgra.ravel(), self.h_fb_bgra.arr[:n_bytes], casting="unsafe")
                depth_ret = self.h_out_depth.arr[:n_px].reshape(out_h, out_w).copy() if return_depth else None

        ren_ms = (time.perf_counter() - t0) * 1000.0
        self._last_stats.render_ms = ren_ms
        self._last_stats.total_ms = self._last_stats.build_ms + ren_ms
        return depth_ret

    def export_fused_point_cloud(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Download the fused GPU 3D Gaussian cloud `(pts_world (M,3) f32, colors_bgr (M,3) u8, source_kind (M,) u8)`.

        `source_kind == 0`: Kinect metric RGB-D Surfel Gaussian.
        `source_kind == 1`: Multi-View RGB Stereo-Spawned Gaussian (contributed by calibrated PS3 Eyes / Webcams!).
        """
        with self._lock:
            n = int(self._current_count)
            if n <= 0:
                return (
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0, 3), dtype=np.uint8),
                    np.empty((0,), dtype=np.uint8),
                )
            px = np.empty(n, dtype=np.float32)
            py = np.empty(n, dtype=np.float32)
            pz = np.empty(n, dtype=np.float32)
            bgr_op = np.empty(n, dtype=np.uint32)
            meta = np.empty(n, dtype=np.uint32)
            with self.ctx.lock:
                self.ctx.ensure_device_current()
                sh = self.ctx.shim
                st = self.ctx.stream
                sh.cu_memcpy_dtoh_async(px.ctypes.data, self.d_px, n * 4, st)
                sh.cu_memcpy_dtoh_async(py.ctypes.data, self.d_py, n * 4, st)
                sh.cu_memcpy_dtoh_async(pz.ctypes.data, self.d_pz, n * 4, st)
                sh.cu_memcpy_dtoh_async(bgr_op.ctypes.data, self.d_bgr_op, n * 4, st)
                sh.cu_memcpy_dtoh_async(meta.ctypes.data, self.d_meta, n * 4, st)
                sh.cu_stream_synchronize(st)
            pts = np.column_stack([px, py, pz]).astype(np.float32, copy=False)
            cols = np.empty((n, 3), dtype=np.uint8)
            cols[:, 0] = (bgr_op & 0xFF).astype(np.uint8)
            cols[:, 1] = ((bgr_op >> 8) & 0xFF).astype(np.uint8)
            cols[:, 2] = ((bgr_op >> 16) & 0xFF).astype(np.uint8)
            src_kind = ((meta >> 8) & 0xFF).astype(np.uint8)
            return pts, cols, src_kind

    def export_foreground_gaussians(self, *, max_pts: int = 4096) -> np.ndarray:
        """Download dynamic foreground 3D Gaussian centers `(M, 3) float32` separated from persistent background."""
        with self._lock:
            n = int(self._current_count)
            if n <= 0:
                return np.empty((0, 3), dtype=np.float32)
            meta = np.empty(n, dtype=np.uint32)
            px = np.empty(n, dtype=np.float32)
            py = np.empty(n, dtype=np.float32)
            pz = np.empty(n, dtype=np.float32)
            with self.ctx.lock:
                self.ctx.ensure_device_current()
                sh = self.ctx.shim
                st = self.ctx.stream
                sh.cu_memcpy_dtoh_async(meta.ctypes.data, self.d_meta, n * 4, st)
                sh.cu_memcpy_dtoh_async(px.ctypes.data, self.d_px, n * 4, st)
                sh.cu_memcpy_dtoh_async(py.ctypes.data, self.d_py, n * 4, st)
                sh.cu_memcpy_dtoh_async(pz.ctypes.data, self.d_pz, n * 4, st)
                sh.cu_stream_synchronize(st)
            fg_idx = np.flatnonzero((meta & (1 << 24)) != 0)
            if fg_idx.size == 0:
                return np.empty((0, 3), dtype=np.float32)
            if fg_idx.size > max_pts:
                fg_idx = fg_idx[:: max(1, fg_idx.size // int(max_pts))]
            return np.column_stack([px[fg_idx], py[fg_idx], pz[fg_idx]]).astype(np.float32, copy=False)

    def render_canonical_virtual_views_batch(
        self,
        cam_specs: Sequence[tuple[CameraExtrinsics, CameraIntrinsics]],
        *,
        out_w: int = 320,
        out_h: int = 384,
        fg_only: bool = True,
        crop_box: tuple[np.ndarray, np.ndarray] | None = None,
        enable_gap_fill: bool = True,
        backface_cull: bool = False,
        bg_bgr: tuple[int, int, int] = (28, 30, 36),
        tau_z: float = 0.026,
        max_splat_px: float = 5.5,
        alpha_gain: float = 8.0,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Render up to 4 canonical virtual RGB-D views in ONE single GPU stream + ONE WDDM sync + ZERO H2D BG upload!

        Combines:
          - Compact GPU foreground index list (`d_fg_indices`) -> 18x fewer threads when `fg_only=True`!
          - Zero-H2D constant BG fill (`blend_over_bg == 2`) -> saves 1.47 MB PCIe H2D per 3-view frame!
          - Packed VRAM/pinned D2H readout -> 1 WDDM sync instead of 3!
        """
        n_v = len(cam_specs)
        w = int(out_w)
        h = int(out_h)
        n_px = w * h
        if n_v == 0:
            return []
        if n_v > self._max_batch_views or (n_v * n_px) > self.max_fb_px or self._current_count <= 0:
            return [
                self.render_canonical_virtual_view(
                    ex, intr, out_w=w, out_h=h, fg_only=fg_only, crop_box=crop_box,
                    enable_gap_fill=enable_gap_fill, backface_cull=backface_cull, bg_bgr=bg_bgr,
                )
                for ex, intr in cam_specs
            ]

        bg_b, bg_g, bg_r = float(bg_bgr[0]), float(bg_bgr[1]), float(bg_bgr[2])
        with self._lock:
            n_g = self._current_count
            if n_g <= 0:
                return [
                    (np.full((h, w, 3), bg_bgr, dtype=np.uint8), np.zeros((h, w), dtype=np.float32))
                    for _ in cam_specs
                ]
            use_fg_compact = bool(fg_only and self._current_fg_count > 0)
            n_launch = self._current_fg_count if use_fg_compact else n_g
            g_grid = ((max(1, n_launch) + 255) // 256, 1, 1)
            fg_idx_ptr = self.d_fg_indices if use_fg_compact else 0
            fg_cnt_ptr = self.d_fg_count if use_fg_compact else 0

            # Pack all V RenderCamParams structs into contiguous pinned staging buffer
            for vi, (ext, intr_in) in enumerate(cam_specs):
                intr = intr_in.scaled(w, h) if (w != intr_in.width or h != intr_in.height) else intr_in
                c2w_r, c2w_t, _, _ = _extrinsics_c2w_w2c(ext)
                right = c2w_r[:, 0]
                up = -c2w_r[:, 1]
                fwd = c2w_r[:, 2]
                rc = _RenderCamParamsC.from_address(self._h_rc_buf.ptr + vi * self._rc_stride)
                rc.out_W = w; rc.out_H = h
                rc.has_floor_xf = 0
                rc.blend_over_bg = 2  # Zero-H2D constant BG mode!
                rc.backface_cull = 1 if backface_cull else 0
                rc.write_depth = 1
                rc.fg_only = 1 if fg_only else 0
                rc.has_crop_box = 1 if crop_box is not None else 0
                if crop_box is not None:
                    c0, c1 = crop_box
                    rc.crop_min_x, rc.crop_min_y, rc.crop_min_z = float(c0[0]), float(c0[1]), float(c0[2])
                    rc.crop_max_x, rc.crop_max_y, rc.crop_max_z = float(c1[0]), float(c1[1]), float(c1[2])
                rc.cam_x, rc.cam_y, rc.cam_z = float(c2w_t[0]), float(c2w_t[1]), float(c2w_t[2])
                rc.rx, rc.ry, rc.rz = float(right[0]), float(right[1]), float(right[2])
                rc.ux, rc.uy, rc.uz = float(up[0]), float(up[1]), float(up[2])
                rc.fx_v, rc.fy_v, rc.fz_v = float(fwd[0]), float(fwd[1]), float(fwd[2])
                rc.f_px = 0.5 * (float(intr.fx) + float(intr.fy))
                rc.cx_o = float(intr.cx); rc.cy_o = float(intr.cy)
                rc.tau_z = float(tau_z); rc.max_splat_px = float(max_splat_px); rc.alpha_gain = float(alpha_gain)
                rc.bg_b = bg_b; rc.bg_g = bg_g; rc.bg_r = bg_r

            with self.ctx.lock:
                self.ctx.ensure_device_current()
                sh = self.ctx.shim
                st = self.ctx.stream
                sh.cu_memcpy_htod_async(self.d_rc_params, self._h_rc_buf.ptr, self._rc_stride * n_v, st)

                # Enqueue all V views back-to-back into packed VRAM slots -> ONE single D2H + ONE sync!
                for vi in range(n_v):
                    rc_ptr = self.d_rc_params + vi * self._rc_stride
                    fb_ptr = self.d_fb_bgra + vi * n_px * 4
                    dep_ptr = self.d_out_depth + vi * n_px * 4
                    sh.cu_launch_kernel(
                        self.fn_clear, ((n_px + 255) // 256, 1, 1), (256, 1, 1),
                        [
                            c_uint64(self.d_zmin), c_uint64(self.d_acc_b), c_uint64(self.d_acc_g),
                            c_uint64(self.d_acc_r), c_uint64(self.d_acc_w), c_uint64(self.d_acc_z),
                            c_int(n_px),
                        ],
                        0, st,
                    )
                    sh.cu_launch_kernel(
                        self.fn_ewa_dep, g_grid, (256, 1, 1),
                        [
                            c_uint64(self.d_px), c_uint64(self.d_py), c_uint64(self.d_pz),
                            c_uint64(self.d_ux), c_uint64(self.d_uy), c_uint64(self.d_uz),
                            c_uint64(self.d_vx), c_uint64(self.d_vy), c_uint64(self.d_vz),
                            c_uint64(self.d_meta),
                            c_uint64(self.d_count), c_int(self.max_gaussians),
                            c_uint64(fg_idx_ptr), c_uint64(fg_cnt_ptr),
                            c_uint64(rc_ptr), c_uint64(self.d_zmin),
                        ],
                        0, st,
                    )
                    sh.cu_launch_kernel(
                        self.fn_ewa_acc, g_grid, (256, 1, 1),
                        [
                            c_uint64(self.d_px), c_uint64(self.d_py), c_uint64(self.d_pz),
                            c_uint64(self.d_ux), c_uint64(self.d_uy), c_uint64(self.d_uz),
                            c_uint64(self.d_vx), c_uint64(self.d_vy), c_uint64(self.d_vz),
                            c_uint64(self.d_bgr_op), c_uint64(self.d_meta),
                            c_uint64(self.d_count), c_int(self.max_gaussians),
                            c_uint64(fg_idx_ptr), c_uint64(fg_cnt_ptr),
                            c_uint64(rc_ptr), c_uint64(self.d_zmin),
                            c_uint64(self.d_acc_b), c_uint64(self.d_acc_g), c_uint64(self.d_acc_r),
                            c_uint64(self.d_acc_w), c_uint64(self.d_acc_z),
                        ],
                        0, st,
                    )
                    sh.cu_launch_kernel(
                        self.fn_ewa_res, ((n_px + 255) // 256, 1, 1), (256, 1, 1),
                        [
                            c_uint64(self.d_acc_b), c_uint64(self.d_acc_g), c_uint64(self.d_acc_r),
                            c_uint64(self.d_acc_w), c_uint64(self.d_acc_z),
                            c_uint64(fb_ptr), c_uint64(dep_ptr),
                            c_int(n_px), c_int(2), c_float(float(alpha_gain)),
                            c_float(bg_b), c_float(bg_g), c_float(bg_r),
                        ],
                        0, st,
                    )
                    if enable_gap_fill:
                        sh.cu_launch_kernel(
                            self.fn_gap_fill,
                            ((w + 15) // 16, (h + 15) // 16, 1),
                            (16, 16, 1),
                            [
                                c_uint64(self.d_acc_b), c_uint64(self.d_acc_g), c_uint64(self.d_acc_r),
                                c_uint64(self.d_acc_w), c_uint64(self.d_acc_z), c_uint64(self.d_zmin),
                                c_uint64(fb_ptr), c_uint64(dep_ptr),
                                c_int(w), c_int(h), c_int(1), c_float(float(alpha_gain)),
                            ],
                            0, st,
                        )

                tot_px = n_v * n_px
                sh.cu_memcpy_dtoh_async(self.h_fb_bgra.ptr, self.d_fb_bgra, tot_px * 4, st)
                sh.cu_memcpy_dtoh_async(self.h_out_depth.ptr, self.d_out_depth, tot_px * 4, st)
                sh.cu_stream_synchronize(st)

                out_list: list[tuple[np.ndarray, np.ndarray]] = []
                fb_all = self.h_fb_bgra.arr[: tot_px * 4].reshape(n_v, h, w, 4)
                dep_all = self.h_out_depth.arr[:tot_px].reshape(n_v, h, w)
                for vi in range(n_v):
                    out_list.append((cv2.cvtColor(fb_all[vi], cv2.COLOR_BGRA2BGR), dep_all[vi].copy()))
                return out_list

    def render_canonical_virtual_view(
        self,
        extrinsics: CameraExtrinsics,
        intrinsics: CameraIntrinsics,
        *,
        out_w: int = 320,
        out_h: int = 384,
        fg_only: bool = True,
        crop_box: tuple[np.ndarray, np.ndarray] | None = None,
        enable_gap_fill: bool = True,
        backface_cull: bool = False,
        bg_bgr: tuple[int, int, int] = (28, 30, 36),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render a clean canonical virtual RGB-D view `(rgb_bgr, depth_m)` directly from the unified 3D Gaussian Splat!"""
        w = int(out_w)
        h = int(out_h)
        intr = intrinsics.scaled(w, h) if (w != intrinsics.width or h != intrinsics.height) else intrinsics
        c2w_r, c2w_t, _, _ = _extrinsics_c2w_w2c(extrinsics)
        right = c2w_r[:, 0]
        up = -c2w_r[:, 1]
        fwd = c2w_r[:, 2]
        bgra = np.empty((h, w, 4), dtype=np.uint8)
        bgra[:, :, 0] = int(bg_bgr[0])
        bgra[:, :, 1] = int(bg_bgr[1])
        bgra[:, :, 2] = int(bg_bgr[2])
        bgra[:, :, 3] = 255
        dep = self.render_splats_into_bgra(
            bgra,
            cam_pos=c2w_t,
            right=right,
            up=up,
            fwd=fwd,
            f_px=0.5 * (float(intr.fx) + float(intr.fy)),
            cx_o=float(intr.cx),
            cy_o=float(intr.cy),
            floor_level=None,
            blend_over_bg=True,
            backface_cull=backface_cull,
            fg_only=fg_only,
            crop_box=crop_box,
            enable_gap_fill=enable_gap_fill,
            return_depth=True,
        )
        rgb_bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        return rgb_bgr, (dep if dep is not None else np.zeros((h, w), dtype=np.float32))

    def render_camera_depth(
        self,
        extrinsics: CameraExtrinsics,
        intrinsics: CameraIntrinsics,
        *,
        out_w: int | None = None,
        out_h: int | None = None,
    ) -> np.ndarray:
        """Render the fused 3D Gaussian Splat cloud back into a physical camera's metric `(H, W) float32` depth map."""
        w = int(out_w or intrinsics.width)
        h = int(out_h or intrinsics.height)
        intr = intrinsics.scaled(w, h) if (w != intrinsics.width or h != intrinsics.height) else intrinsics
        c2w_r, c2w_t, _, _ = _extrinsics_c2w_w2c(extrinsics)
        # Virtual camera axes in Kononect World: right = +X_cam, up = -Y_cam_cv, fwd = +Z_cam
        right = c2w_r[:, 0]
        up = -c2w_r[:, 1]
        fwd = c2w_r[:, 2]
        dummy_bgra = np.zeros((h, w, 4), dtype=np.uint8)
        dep = self.render_splats_into_bgra(
            dummy_bgra,
            cam_pos=c2w_t,
            right=right,
            up=up,
            fwd=fwd,
            f_px=0.5 * (float(intr.fx) + float(intr.fy)),
            cx_o=float(intr.cx),
            cy_o=float(intr.cy),
            floor_level=None,
            blend_over_bg=False,
            return_depth=True,
        )
        return dep if dep is not None else np.zeros((h, w), dtype=np.float32)

    def close(self) -> None:
        with self._lock:
            self._current_count = 0
            try:
                with self.ctx.lock:
                    self.ctx.ensure_device_current()
                    for ptr in self._vram_ptrs:
                        try:
                            self.ctx.shim.cu_mem_free(ptr)
                        except Exception:
                            pass
                    self._vram_ptrs.clear()
            except Exception:
                pass


__all__ = ["ChronoGpuGaussianSplatEngine", "GaussianSplatStats"]
