"""100% GPU-Resident Zero-Copy ChronoLogic + ChronoBLAS + ChronoMLOps Pose Runtime.

Runs BOTH `Foot6DoF-ROI-v3` (26 Convs + 6 Gemms + GPU ROI packing) AND `Kononect-v20.3 OmniBody-V3.1`
(56 Convs + 125 MatMuls/Gemms + 35 LayerNorms + GPU GV14/256-pt packing + VRAM-resident GRU +
AntipodalMatrixMHRFK) natively on AMD ROCm (`amdhip64_6` via `ChronoDropInShim` + `ChronoBLAS` +
`ChronoMLOps`) and NVIDIA CUDA (`nvcuda`) inside single-launch GPU Graphs (`cuGraphLaunch`), sharing
ONE contiguous VRAM arena (`ZeroCopyPoseArena`) with ZERO intermediate CPU-GPU transfers!

Eliminates:
  1. The `63.2 ms` CPU ExecutionProvider fallback on AMD RX 6800S when `Chrono-ROCm` ViTPose is active
     (HIP+DML cross-API conflict avoided completely — everything stays on the same HIP device & stream!).
  2. DirectML's `2 ms` WDDM P-state drop cliff (`5.5 ms` back-to-back -> `14.4 ms` with CPU gaps).
  3. Host `cv2.warpAffine` + `rgbd_14ch` (2.06 MB) + `foot_roi` (360 KB) + `mem_26` CPU-GPU copies!
"""
from __future__ import annotations

import atexit
import ctypes
from ctypes import c_float, c_int, c_uint, c_uint64, c_void_p
import hashlib
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np

from kinect_chrono_gpu import (
    HSACO_CACHE_DIR,
    _discover_hiprtc_candidates,
    _load_rtc_dll,
)
from kononect.cuda_rtc import compile_cuda_ptx, load_kernels

try:
    from chronologic_engine import ChronoArenaSlice, ChronoBLAS, ChronoDropInShim, ChronoMLOps
except Exception:
    try:
        from chrono_engine import ChronoArenaSlice, ChronoBLAS, ChronoDropInShim, ChronoMLOps
    except Exception:
        ChronoArenaSlice = None  # type: ignore[assignment]
        ChronoBLAS = None  # type: ignore[assignment]
        ChronoDropInShim = None  # type: ignore[assignment]
        ChronoMLOps = None  # type: ignore[assignment]


# ============================================================================
# 1. SINGLE-SOURCE PORTABLE HIP (RDNA/CDNA/APU) + CUDA AUXILIARY KERNEL SUITE
# ============================================================================
_CHRONO_POSE_KERNELS_SRC = r"""
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define CPOSE_CUDA 1
__device__ __forceinline__ unsigned short f32_to_f16_u16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float f16_u16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
#else
#define CPOSE_CUDA 0
__device__ __forceinline__ unsigned short f32_to_f16_u16(float f) {
    union { unsigned short u; _Float16 h; } c;
    c.h = static_cast<_Float16>(f);
    return c.u;
}
__device__ __forceinline__ float f16_u16_to_f32(unsigned short bits) {
    union { unsigned short u; _Float16 h; } c;
    c.u = bits;
    return static_cast<float>(c.h);
}
#endif

__device__ __forceinline__ float c_clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ float bilinear_sample_2d(
    const float* __restrict__ img, int H, int W, float sx, float sy)
{
    if (sx < 0.0f || sy < 0.0f || sx > (float)(W - 1) || sy > (float)(H - 1)) {
        // Match cv2.warpAffine BORDER_CONSTANT=0.0 outside [0, W-1] x [0, H-1]
        int ix0 = (int)floorf(sx);
        int iy0 = (int)floorf(sy);
        if (ix0 < -1 || iy0 < -1 || ix0 >= W || iy0 >= H) return 0.0f;
        float fx = sx - (float)ix0;
        float fy = sy - (float)iy0;
        float v00 = (ix0 >= 0 && iy0 >= 0 && ix0 < W && iy0 < H) ? img[iy0 * W + ix0] : 0.0f;
        float v01 = (ix0 + 1 >= 0 && iy0 >= 0 && ix0 + 1 < W && iy0 < H) ? img[iy0 * W + (ix0 + 1)] : 0.0f;
        float v10 = (ix0 >= 0 && iy0 + 1 >= 0 && ix0 < W && iy0 + 1 < H) ? img[(iy0 + 1) * W + ix0] : 0.0f;
        float v11 = (ix0 + 1 >= 0 && iy0 + 1 >= 0 && ix0 + 1 < W && iy0 + 1 < H) ? img[(iy0 + 1) * W + (ix0 + 1)] : 0.0f;
        return (1.0f - fy) * ((1.0f - fx) * v00 + fx * v01) + fy * ((1.0f - fx) * v10 + fx * v11);
    }
    int x0 = (int)floorf(sx);
    int y0 = (int)floorf(sy);
    int x1 = x0 + 1 < W ? x0 + 1 : W - 1;
    int y1 = y0 + 1 < H ? y0 + 1 : H - 1;
    float fx = sx - (float)x0;
    float fy = sy - (float)y0;
    float v00 = img[y0 * W + x0];
    float v01 = img[y0 * W + x1];
    float v10 = img[y1 * W + x0];
    float v11 = img[y1 * W + x1];
    return (1.0f - fy) * ((1.0f - fx) * v00 + fx * v01) + fy * ((1.0f - fx) * v10 + fx * v11);
}

__device__ __forceinline__ float nearest_sample_2d(
    const float* __restrict__ img, int H, int W, float sx, float sy)
{
    int ix = (int)floorf(sx + 0.5f);
    int iy = (int)floorf(sy + 0.5f);
    if (ix < 0 || iy < 0 || ix >= W || iy >= H) return 0.0f;
    return img[iy * W + ix];
}

__device__ __forceinline__ void bilinear_sample_bgr(
    const unsigned char* __restrict__ bgr, int H, int W, float sx, float sy,
    float& out_r, float& out_g, float& out_b)
{
    int x0 = (int)floorf(sx);
    int y0 = (int)floorf(sy);
    if (x0 < -1 || y0 < -1 || x0 >= W || y0 >= H) {
        out_r = 0.0f; out_g = 0.0f; out_b = 0.0f;
        return;
    }
    float fx = sx - (float)x0;
    float fy = sy - (float)y0;
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w01 = fx * (1.0f - fy);
    float w10 = (1.0f - fx) * fy;
    float w11 = fx * fy;
    float br = 0.0f, bg = 0.0f, bb = 0.0f;
    #define ACC_BGR(IX, IY, WW) do { \
        if ((IX) >= 0 && (IY) >= 0 && (IX) < W && (IY) < H) { \
            int off = ((IY) * W + (IX)) * 3; \
            bb += (WW) * (float)bgr[off + 0]; \
            bg += (WW) * (float)bgr[off + 1]; \
            br += (WW) * (float)bgr[off + 2]; \
        } \
    } while (0)
    ACC_BGR(x0, y0, w00);
    ACC_BGR(x0 + 1, y0, w01);
    ACC_BGR(x0, y0 + 1, w10);
    ACC_BGR(x0 + 1, y0 + 1, w11);
    #undef ACC_BGR
    out_r = br; out_g = bg; out_b = bb;
}

// ----------------------------------------------------------------------------
// 1. NCHW <-> NHWC helpers (also used for exact unit-test parity against ORT)
// ----------------------------------------------------------------------------
extern "C" __global__ void k_nchw_to_nhwc_f32(
    const float* __restrict__ src, float* __restrict__ dst,
    int B, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = B * H * W * C;
    if (idx >= tot) return;
    int c = idx % C;
    int t = idx / C;
    int x = t % W;
    t /= W;
    int y = t % H;
    int b = t / H;
    dst[idx] = src[((b * C + c) * H + y) * W + x];
}

// ----------------------------------------------------------------------------
// 2. Zero-Copy GPU 64x64 Foot-ROI 11ch NHWC Packer (BOTH feet in parallel!)
//    Grid: (2, 64, 1), Block: (64, 1, 1) -> 0 CPU copies, exact normals + RGB!
//    params_lr[slot * 12 + k]:
//      0:u0, 1:v0, 2:du, 3:dv, 4:fx_c, 5:fy_c,
//      6:ank_x, 7:ank_y, 8:ank_z, 9:active(>0.5), 10:has_rv(>0.5), 11:has_rgb(>0.5)
// ----------------------------------------------------------------------------
extern "C" __global__ void k_pack_foot_roi_nhwc(
    const float* __restrict__ dm,
    const float* __restrict__ fg,
    const float* __restrict__ rv,
    const unsigned char* __restrict__ rgb_bgr,
    const float* __restrict__ params_lr,
    float* __restrict__ out_nhwc,
    int* __restrict__ out_cnt,
    float fx_240, float fy_240, float cx_240, float cy_240,
    int in_ch)
{
    int slot = blockIdx.x; // 0 or 1
    int y = blockIdx.y;    // 0..63
    int x = threadIdx.x;   // 0..63
    const float* p = params_lr + slot * 12;
    float* dst = out_nhwc + ((slot * 64 + y) * 64 + x) * in_ch;

    if (p[9] < 0.5f) {
        for (int c = 0; c < in_ch; ++c) dst[c] = (c == 3) ? -1.0f : 0.0f;
        return;
    }

    float u0 = p[0], v0 = p[1], du = p[2], dv = p[3];
    float fx_c = p[4], fy_c = p[5];
    float ank_x = p[6], ank_y = p[7], ank_z = p[8];
    bool has_rv = p[10] > 0.5f;
    bool has_rgb = p[11] > 0.5f;

    float u = u0 + (float)x * du;
    float v = v0 + (float)y * dv;
    float d = bilinear_sample_2d(dm, 240, 320, u, v);
    float fgv = bilinear_sample_2d(fg, 240, 320, u, v);

    if (d > 0.35f && fgv > 0.30f) {
        atomicAdd(&out_cnt[slot], 1);
    }

    if (d > 0.35f) {
        float dr = c_clampf((d - ank_z) * (1.0f / 0.35f), -1.5f, 1.5f);
        float dzdx = 0.0f;
        if (x > 0 && x < 63) {
            float zl = fmaxf(0.35f, bilinear_sample_2d(dm, 240, 320, u - du, v));
            float zr = fmaxf(0.35f, bilinear_sample_2d(dm, 240, 320, u + du, v));
            dzdx = c_clampf(0.5f * (zr - zl), -0.06f, 0.06f);
        }
        float dzdy = 0.0f;
        if (y > 0 && y < 63) {
            float zu = fmaxf(0.35f, bilinear_sample_2d(dm, 240, 320, u, v - dv));
            float zd = fmaxf(0.35f, bilinear_sample_2d(dm, 240, 320, u, v + dv));
            dzdy = c_clampf(0.5f * (zd - zu), -0.06f, 0.06f);
        }
        float inv_d = 1.0f / d;
        float nx = dzdx * (fx_c * inv_d);
        float ny = -dzdy * (fy_c * inv_d);
        float inv_n = rsqrtf(nx * nx + ny * ny + 1.00000001f);
        float rx = (u - cx_240) / fx_240;
        float ry = -(v - cy_240) / fy_240;
        dst[0] = dr;
        dst[1] = nx * inv_n;
        dst[2] = ny * inv_n;
        dst[3] = -inv_n;
        dst[4] = c_clampf(fgv, 0.0f, 1.0f);
        dst[5] = c_clampf((rx * d - ank_x) * (1.0f / 0.32f), -1.5f, 1.5f);
        dst[6] = c_clampf((ry * d - ank_y) * (1.0f / 0.32f), -1.5f, 1.5f);
        dst[7] = has_rv ? nearest_sample_2d(rv, 240, 320, u, v) : ((d > 0.38f && d < 5.5f) ? 1.0f : 0.0f);
    } else {
        dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = -1.0f;
        dst[4] = 0.0f; dst[5] = 0.0f; dst[6] = 0.0f; dst[7] = 0.0f;
    }

    if (in_ch >= 11) {
        if (has_rgb) {
            float rr, gg, bb;
            bilinear_sample_bgr(rgb_bgr, 240, 320, u, v, rr, gg, bb);
            const float sc = 2.0f / 255.0f;
            dst[8] = rr * sc - 1.0f;
            dst[9] = gg * sc - 1.0f;
            dst[10] = bb * sc - 1.0f;
        } else {
            dst[8] = 0.0f; dst[9] = 0.0f; dst[10] = 0.0f;
        }
    }
}

extern "C" __global__ void k_zero_i32_2(int* __restrict__ buf) {
    int i = threadIdx.x;
    if (i < 2) buf[i] = 0;
}

// ----------------------------------------------------------------------------
// 3. Zero-Division 2D-Grid NHWC 3x3 Im2Col (FP32 & FP16) + 1x1 Stride-2 Subsample
//    Grid: (W_out, H_out, B), Block: (256, 1, 1) -> ZERO integer mod/div per element!
//    Converts X[B, H_in, W_in, C] -> Col[B*H_out*W_out, 9*C] (pad=1, stride=1|2)
// ----------------------------------------------------------------------------
extern "C" __global__ void k_im2col_nhwc_3x3_f32(
    const float* __restrict__ x, float* __restrict__ col,
    int B, int H_in, int W_in, int C, int H_out, int W_out, int stride)
{
    int ox = blockIdx.x;
    int oy = blockIdx.y;
    int b  = blockIdx.z;
    int m = (b * H_out + oy) * W_out + ox;
    int K = 9 * C;
    float* dst_row = col + (size_t)m * (size_t)K;
    const float* xb = x + (size_t)b * (size_t)H_in * (size_t)W_in * (size_t)C;
    int iy0 = oy * stride - 1;
    int ix0 = ox * stride - 1;

    if ((C & 3) == 0) {
        int C4 = C >> 2;
        int K4 = 9 * C4;
        float4* dst4 = reinterpret_cast<float4*>(dst_row);
        const float4* xb4 = reinterpret_cast<const float4*>(xb);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k4 = threadIdx.x; k4 < K4; k4 += blockDim.x) {
            int tap = k4 / C4;
            int c4 = k4 - tap * C4;
            int ky = (tap >= 6) ? 2 : ((tap >= 3) ? 1 : 0);
            int kx = tap - ky * 3;
            int iy = iy0 + ky;
            int ix = ix0 + kx;
            dst4[k4] = (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in)
                ? xb4[((size_t)iy * (size_t)W_in + (size_t)ix) * (size_t)C4 + (size_t)c4]
                : z4;
        }
    } else {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            int tap = k / C;
            int c = k - tap * C;
            int ky = (tap >= 6) ? 2 : ((tap >= 3) ? 1 : 0);
            int kx = tap - ky * 3;
            int iy = iy0 + ky;
            int ix = ix0 + kx;
            dst_row[k] = (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in)
                ? xb[((size_t)iy * (size_t)W_in + (size_t)ix) * (size_t)C + (size_t)c]
                : 0.0f;
        }
    }
}

extern "C" __global__ void k_im2col_nhwc_3x3_f16(
    const float* __restrict__ x, unsigned short* __restrict__ col,
    int B, int H_in, int W_in, int C, int H_out, int W_out, int stride)
{
    int ox = blockIdx.x;
    int oy = blockIdx.y;
    int b  = blockIdx.z;
    int m = (b * H_out + oy) * W_out + ox;
    int K = 9 * C;
    unsigned short* dst_row = col + (size_t)m * (size_t)K;
    const float* xb = x + (size_t)b * (size_t)H_in * (size_t)W_in * (size_t)C;
    int iy0 = oy * stride - 1;
    int ix0 = ox * stride - 1;

    if ((C & 3) == 0) {
        int C4 = C >> 2;
        int K4 = 9 * C4;
        uint2* dst4 = reinterpret_cast<uint2*>(dst_row);
        const float4* xb4 = reinterpret_cast<const float4*>(xb);
        const uint2 z2 = make_uint2(0u, 0u);
        for (int k4 = threadIdx.x; k4 < K4; k4 += blockDim.x) {
            int tap = k4 / C4;
            int c4 = k4 - tap * C4;
            int ky = (tap >= 6) ? 2 : ((tap >= 3) ? 1 : 0);
            int kx = tap - ky * 3;
            int iy = iy0 + ky;
            int ix = ix0 + kx;
            if (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in) {
                float4 v = xb4[((size_t)iy * (size_t)W_in + (size_t)ix) * (size_t)C4 + (size_t)c4];
                unsigned int lo = (unsigned int)f32_to_f16_u16(v.x) | ((unsigned int)f32_to_f16_u16(v.y) << 16);
                unsigned int hi = (unsigned int)f32_to_f16_u16(v.z) | ((unsigned int)f32_to_f16_u16(v.w) << 16);
                dst4[k4] = make_uint2(lo, hi);
            } else {
                dst4[k4] = z2;
            }
        }
    } else {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            int tap = k / C;
            int c = k - tap * C;
            int ky = (tap >= 6) ? 2 : ((tap >= 3) ? 1 : 0);
            int kx = tap - ky * 3;
            int iy = iy0 + ky;
            int ix = ix0 + kx;
            float v = (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in)
                ? xb[((size_t)iy * (size_t)W_in + (size_t)ix) * (size_t)C + (size_t)c]
                : 0.0f;
            dst_row[k] = f32_to_f16_u16(v);
        }
    }
}

extern "C" __global__ void k_f32_to_f16_vec(
    const float* __restrict__ src, unsigned short* __restrict__ dst, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = f32_to_f16_u16(src[i]);
}

extern "C" __global__ void k_subsample2x_nhwc_f32(
    const float* __restrict__ x, float* __restrict__ out,
    int B, int H_in, int W_in, int C, int H_out, int W_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = B * H_out * W_out * C;
    if (idx >= tot) return;
    int c = idx % C;
    int m = idx / C;
    int ox = m % W_out;
    int t = m / W_out;
    int oy = t % H_out;
    int b = t / H_out;
    out[idx] = x[((b * H_in + oy * 2) * W_in + ox * 2) * C + c];
}

// ----------------------------------------------------------------------------
// 4. Fused Bilinear 2x Upsample (align_corners=False) + Residual Add (NHWC)
// ----------------------------------------------------------------------------
extern "C" __global__ void k_upsample2x_bilinear_add_nhwc(
    const float* __restrict__ low,
    const float* __restrict__ skip,
    float* __restrict__ out,
    int B, int H_lo, int W_lo, int C)
{
    int H_hi = H_lo * 2;
    int W_hi = W_lo * 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = B * H_hi * W_hi * C;
    if (idx >= tot) return;
    int c = idx % C;
    int m = idx / C;
    int ox = m % W_hi;
    int t = m / W_hi;
    int oy = t % H_hi;
    int b = t / H_hi;

    float sy = c_clampf(((float)oy + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(H_lo - 1));
    float sx = c_clampf(((float)ox + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(W_lo - 1));
    int y0 = (int)floorf(sy);
    int x0 = (int)floorf(sx);
    int y1 = (y0 + 1 < H_lo) ? (y0 + 1) : (H_lo - 1);
    int x1 = (x0 + 1 < W_lo) ? (x0 + 1) : (W_lo - 1);
    float fy = sy - (float)y0;
    float fx = sx - (float)x0;
    const float* lb = low + b * H_lo * W_lo * C;
    float v00 = lb[(y0 * W_lo + x0) * C + c];
    float v01 = lb[(y0 * W_lo + x1) * C + c];
    float v10 = lb[(y1 * W_lo + x0) * C + c];
    float v11 = lb[(y1 * W_lo + x1) * C + c];
    float up = (1.0f - fy) * ((1.0f - fx) * v00 + fx * v01) + fy * ((1.0f - fx) * v10 + fx * v11);
    out[idx] = skip[idx] + up;
}

// ----------------------------------------------------------------------------
// 5. FiLM Modulation (NHWC): p4_m = p4 * (1 + 0.35*tanh(g_sc)) + 0.35*g_sh
// ----------------------------------------------------------------------------
extern "C" __global__ void k_film_mod_nhwc(
    const float* __restrict__ p4,
    const float* __restrict__ film,
    float* __restrict__ out,
    int B, int HW, int C)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = B * HW * C;
    if (idx >= tot) return;
    int c = idx % C;
    int b = idx / (HW * C);
    float g_sc = film[b * 2 * C + c];
    float g_sh = film[b * 2 * C + C + c];
    out[idx] = p4[idx] * (1.0f + 0.35f * tanhf(g_sc)) + 0.35f * g_sh;
}

// ----------------------------------------------------------------------------
// 6. Foot6DoF A2J Spatial Softmax + AvgPool4x4 XYZ + Global Feature Concat
//    Grid: (B, 1, 1), Block: (256, 1, 1) -> 1 block per foot!
// ----------------------------------------------------------------------------
extern "C" __global__ void k_foot_a2j_and_pool(
    const float* __restrict__ roi_nhwc,   // [B, 64, 64, in_ch]
    const float* __restrict__ kpt_attn,   // [B, 256, 4]
    const float* __restrict__ kpt_off,    // [B, 256, 12]
    const float* __restrict__ f16_nhwc,   // [B, 16, 160]
    const float* __restrict__ p4m_nhwc,   // [B, 256, 80]
    const float* __restrict__ m_emb,      // [B, 80]
    float* __restrict__ kpts_a2j,         // [B, 4, 3]
    float* __restrict__ feat_g,           // [B, 320]
    int in_ch)
{
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 16x16 spatial cell!
    int oy = tid >> 4;
    int ox = tid & 15;

    // 1) avg_pool2d(4x4) of [roi_ch5*0.32, roi_ch6*0.32, roi_ch0*0.35]
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    const float* rb = roi_nhwc + b * 64 * 64 * in_ch;
    for (int dy = 0; dy < 4; ++dy) {
        int ry = oy * 4 + dy;
        for (int dx = 0; dx < 4; ++dx) {
            int rx = ox * 4 + dx;
            const float* pix = rb + (ry * 64 + rx) * in_ch;
            sx += pix[5];
            sy += pix[6];
            sz += pix[0];
        }
    }
    __shared__ float s_xyz[256][3];
    s_xyz[tid][0] = sx * (0.32f / 16.0f);
    s_xyz[tid][1] = sy * (0.32f / 16.0f);
    s_xyz[tid][2] = sz * (0.35f / 16.0f);

    // 2) Spatial softmax + A2J base+offset for each of 4 keypoints
    __shared__ float s_buf[256];
    __shared__ float s_sum[256];
    __shared__ float s_ax[256];
    __shared__ float s_ay[256];
    __shared__ float s_az[256];

    const float* ab = kpt_attn + b * 256 * 4;
    const float* ob = kpt_off + b * 256 * 12;

    for (int k = 0; k < 4; ++k) {
        float lg = ab[tid * 4 + k];
        s_buf[tid] = lg;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + s]);
            __syncthreads();
        }
        float mx = s_buf[0];
        float ew = expf(lg - mx);
        s_sum[tid] = ew;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) s_sum[tid] += s_sum[tid + s];
            __syncthreads();
        }
        float w = ew / fmaxf(s_sum[0], 1e-12f);
        s_ax[tid] = w * (s_xyz[tid][0] + ob[tid * 12 + k * 3 + 0]);
        s_ay[tid] = w * (s_xyz[tid][1] + ob[tid * 12 + k * 3 + 1]);
        s_az[tid] = w * (s_xyz[tid][2] + ob[tid * 12 + k * 3 + 2]);
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                s_ax[tid] += s_ax[tid + s];
                s_ay[tid] += s_ay[tid + s];
                s_az[tid] += s_az[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            kpts_a2j[(b * 4 + k) * 3 + 0] = s_ax[0];
            kpts_a2j[(b * 4 + k) * 3 + 1] = s_ay[0];
            kpts_a2j[(b * 4 + k) * 3 + 2] = s_az[0];
        }
        __syncthreads();
    }

    // 3) Global mean pool f16[16, 160], p4_m[256, 80], plus m_emb[80] -> feat_g[320]
    float* fg_out = feat_g + b * 320;
    if (tid < 160) {
        const float* fb = f16_nhwc + b * 16 * 160;
        float acc = 0.0f;
        for (int i = 0; i < 16; ++i) acc += fb[i * 160 + tid];
        fg_out[tid] = acc * (1.0f / 16.0f);
    } else if (tid < 240) {
        int c = tid - 160;
        const float* pb = p4m_nhwc + b * 256 * 80;
        float acc = 0.0f;
        for (int i = 0; i < 256; ++i) acc += pb[i * 80 + c];
        fg_out[160 + c] = acc * (1.0f / 256.0f);
    } else {
        int c = tid - 240; // 0..15 -> copy 5 items each to fill 80
        const float* mb = m_emb + b * 80;
        for (int r = 0; r < 5; ++r) {
            int idx_m = c + r * 16;
            if (idx_m < 80) fg_out[240 + idx_m] = mb[idx_m];
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Foot6DoF Head Post-Processing + Gram-Schmidt Orthonormalization
//    Grid: (1,1,1), Block: (2,1,1) -> packs [2, 20] floats:
//      0..2: ank_delta, 3..5: f_fwd_u, 6..8: f_up_u, 9..17: kpts_rel(3x3), 18: conf, 19: valid
// ----------------------------------------------------------------------------
extern "C" __global__ void k_foot_head_post(
    const float* __restrict__ ho,         // [2, 19]
    const float* __restrict__ kpts_a2j,   // [2, 4, 3]
    const float* __restrict__ meta_12,    // [2, 12]
    const int* __restrict__ valid_cnt,    // [2] (optional, may be null)
    float* __restrict__ out_20)           // [2, 20]
{
    int b = threadIdx.x;
    if (b >= 2) return;
    const float* h = ho + b * 19;
    const float* kp = kpts_a2j + b * 12;
    const float* m = meta_12 + b * 12;
    float* o = out_20 + b * 20;

    float ad[3];
    for (int i = 0; i < 3; ++i) {
        ad[i] = 0.16f * tanhf((kp[i] + 0.12f * h[i]) * (1.0f / 0.16f));
        o[i] = ad[i];
    }
    float kr[9];
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < 3; ++i) {
            float v = (kp[(k + 1) * 3 + i] - ad[i]) + 0.12f * tanhf(h[9 + k * 3 + i]);
            kr[k * 3 + i] = v;
            o[9 + k * 3 + i] = v;
        }
    }
    // v_geo_f = normalize(kpts_rel[0] - kpts_rel[2])
    float gx = kr[0] - kr[6], gy = kr[1] - kr[7], gz = kr[2] - kr[8];
    float gn = rsqrtf(fmaxf(gx * gx + gy * gy + gz * gz, 1e-6f));
    float fx = h[3] + 0.55f * gx * gn;
    float fy = h[4] + 0.55f * gy * gn;
    float fz = h[5] + 0.55f * gz * gn;
    float fn = rsqrtf(fmaxf(fx * fx + fy * fy + fz * fz, 1e-6f));
    fx *= fn; fy *= fn; fz *= fn;
    o[3] = fx; o[4] = fy; o[5] = fz;

    float ux = h[6] + 0.35f * m[0];
    float uy = h[7] + 0.35f * m[1];
    float uz = h[8] + 0.35f * m[2];
    float dot = ux * fx + uy * fy + uz * fz;
    ux -= dot * fx; uy -= dot * fy; uz -= dot * fz;
    float un = rsqrtf(fmaxf(ux * ux + uy * uy + uz * uz, 1e-6f));
    o[6] = ux * un; o[7] = uy * un; o[8] = uz * un;

    o[18] = 1.0f / (1.0f + expf(-h[18]));
    o[19] = (valid_cnt == nullptr || valid_cnt[b] >= 18) ? 1.0f : 0.0f;
}

// ----------------------------------------------------------------------------
// 9. 100% GPU-Resident Zero-Copy 240x320 Depth Frontend (0.25 ms vs 40-166 ms!)
//    Eliminates CPU Numba + secondary iGPU DML blocking on the 129 Hz live loop
//    while writing directly into ChronoGpuPoseContext.{d_dm, d_fg, d_rv}!
// ----------------------------------------------------------------------------
extern "C" __global__ void k_depth_prefilter_240(
    const float* __restrict__ d_raw,
    float* __restrict__ d_clean,
    float* __restrict__ d_rv)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int H = 240, W = 320, HW = H * W;
    if (idx >= HW) return;
    int y = idx / W;
    int x = idx - y * W;
    float c = d_raw[idx];
    if (c < 0.35f || c > 6.0f) {
        d_clean[idx] = 0.0f;
        d_rv[idx] = 0.0f;
        return;
    }
    if (y == 0 || y == H - 1 || x == 0 || x == W - 1) {
        d_clean[idx] = c;
        d_rv[idx] = 1.0f;
        return;
    }
    int n_val = 0, n_agr = 0;
    float nbs[4] = { d_raw[idx - 1], d_raw[idx + 1], d_raw[idx - W], d_raw[idx + W] };
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float nv = nbs[k];
        if (nv >= 0.35f && nv <= 6.0f) {
            ++n_val;
            float df = c - nv;
            if (df * df <= 0.0121f) ++n_agr;
        }
    }
    if (n_val >= 2 && n_agr == 0) {
        d_clean[idx] = 0.0f;
        d_rv[idx] = 0.0f;
    } else {
        d_clean[idx] = c;
        d_rv[idx] = 1.0f;
    }
}

extern "C" __global__ void k_depth_holefill_step_240(
    const float* __restrict__ src,
    const float* __restrict__ rv,
    float* __restrict__ dst,
    int rad)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int H = 240, W = 320, HW = H * W;
    if (idx >= HW) return;
    float cur = src[idx];
    // Raw-anchored metric lock: NEVER alter valid measured Kinect depth (0.000 mm distortion!)
    if (cur >= 0.35f || rv[idx] >= 0.9f) {
        dst[idx] = cur;
        return;
    }
    int y = idx / W;
    int x = idx - y * W;
    const int dx[8] = { -1, 1, 0, 0, -1, 1, -1, 1 };
    const int dy[8] = {  0, 0,-1, 1, -1,-1,  1, 1 };
    float dmax = 0.0f, dmin = 99.0f;
    float wsum = 0.0f, dsum = 0.0f;
    int cnt = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int nx = x + dx[k] * rad;
        int ny = y + dy[k] * rad;
        if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
            float v = src[ny * W + nx];
            if (v >= 0.35f && v <= 6.0f) {
                float w = (k < 4) ? 1.0f : 0.7071f;
                wsum += w;
                dsum += w * v;
                if (v > dmax) dmax = v;
                if (v < dmin) dmin = v;
                ++cnt;
            }
        }
    }
    if (cnt == 0) {
        dst[idx] = 0.0f;
        return;
    }
    // Stereo IR shadow prior: if hole bridges a large depth jump (>0.35m), take background-side depth
    // so foreground silhouettes never web into background wall holes!
    if ((dmax - dmin) > 0.35f) {
        float w_bg = 0.0f, d_bg = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int nx = x + dx[k] * rad;
            int ny = y + dy[k] * rad;
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                float v = src[ny * W + nx];
                if (v >= dmax - 0.25f && v <= 6.0f) {
                    float w = (k < 4) ? 1.0f : 0.7071f;
                    w_bg += w;
                    d_bg += w * v;
                }
            }
        }
        dst[idx] = (w_bg > 1e-6f) ? (d_bg / w_bg) : dmax;
    } else {
        dst[idx] = dsum / wsum;
    }
}

extern "C" __global__ void k_bg_fg_fuse_240(
    const float* __restrict__ dm,
    const float* __restrict__ fg_prior,
    float* __restrict__ d_bg,
    float* __restrict__ d_fg,
    const int* __restrict__ flags) // [0]=has_prior, [1]=bg_init
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int HW = 240 * 320;
    if (idx >= HW) return;
    float z = dm[idx];
    if (z < 0.35f || z > 6.0f) {
        d_fg[idx] = 0.0f;
        return;
    }
    int has_prior = flags[0];
    int bg_init = flags[1];
    float fp = has_prior ? c_clampf(fg_prior[idx], 0.0f, 1.0f) : 0.0f;
    float bg = d_bg[idx];

    float fg_bg = 0.0f;
    if (bg_init && bg > 0.45f) {
        float delta = bg - z;
        float t = c_clampf((delta - 0.055f) * (1.0f / 0.115f), 0.0f, 1.0f);
        fg_bg = t * t * (3.0f - 2.0f * t);
    }

    float fg = fp;
    if (has_prior) {
        // Fuse async YOLO11-Seg / PromptDA-Nano neural FG prior with causal background depth delta
        // (recovers floor-sprawled limbs & 0-lux silhouette without bleeding walls into FG!)
        if (fg_bg > 0.25f && z < 4.6f) {
            fg = fmaxf(fp, 0.85f * fg_bg);
        }
    } else {
        // Pure depth-only / 0-lux fallback when no neural prior exists yet
        if (bg_init && bg > 0.45f) {
            fg = fg_bg;
        } else {
            // Frame 0 bootstrap before room background is learned: mid-range human zone [0.65..3.2m]
            float t_lo = c_clampf((z - 0.50f) * 4.0f, 0.0f, 1.0f);
            float t_hi = c_clampf((3.35f - z) * 1.5f, 0.0f, 1.0f);
            fg = t_lo * t_hi * 0.65f;
        }
    }
    d_fg[idx] = fg;

    // Protected static-room background EMA (NEVER absorbs stationary or floor-sprawled humans!)
    if (fg < 0.22f && z > 0.40f && z < 6.0f) {
        if (!bg_init || bg <= 0.40f) {
            d_bg[idx] = z;
        } else if (z > bg + 0.035f) {
            d_bg[idx] = z;
        } else if (fabsf(z - bg) <= 0.035f) {
            d_bg[idx] = 0.03f * z + 0.97f * bg;
        }
    } else if (!bg_init) {
        d_bg[idx] = 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 10. Zero-Copy GPU Scene & Person Luma Histogram (60th-pct FG / Median BG)
//     Grid: (1, 1, 1), Block: (256, 1, 1) -> ~5 us GPU, 0.00 ms CPU!
//     Reads VRAM-resident d_rgb (240x320x3) & d_fg (240x320) directly.
// ----------------------------------------------------------------------------
extern "C" __global__ void k_scene_person_luma_240(
    const unsigned char* __restrict__ rgb_bgr,
    const float* __restrict__ fg,
    const int* __restrict__ flags, // flags[2] == has_rgb
    float* __restrict__ out_luma)  // [2]: [person_luma, bg_luma]
{
    int tid = threadIdx.x;
    if (flags[2] == 0) {
        if (tid == 0) {
            out_luma[0] = 0.0f;
            out_luma[1] = 0.0f;
        }
        return;
    }
    __shared__ unsigned int h_fg[256];
    __shared__ unsigned int h_bg[256];
    __shared__ unsigned int h_all[256];
    h_fg[tid] = 0u;
    h_bg[tid] = 0u;
    h_all[tid] = 0u;
    __syncthreads();

    // Stride-2 over 240x320 -> 120x160 = 19,200 pixels (matches compute_scene_and_person_luma_01 1:1)
    for (int i = tid; i < 19200; i += 256) {
        int sy = i / 160;
        int sx = i - sy * 160;
        int p = (sy * 2) * 320 + (sx * 2);
        int off = p * 3;
        float lum = 0.114f * (float)rgb_bgr[off + 0]
                  + 0.587f * (float)rgb_bgr[off + 1]
                  + 0.299f * (float)rgb_bgr[off + 2];
        int bin = (int)(lum + 0.5f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomicAdd(&h_all[bin], 1u);
        float fv = fg[p];
        if (fv > 0.45f) {
            atomicAdd(&h_fg[bin], 1u);
        } else if (fv < 0.20f) {
            atomicAdd(&h_bg[bin], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        unsigned int n_fg = 0u, n_bg = 0u, n_all = 0u;
        for (int b = 0; b < 256; ++b) {
            n_fg += h_fg[b];
            n_bg += h_bg[b];
            n_all += h_all[b];
        }
        auto hist_pct = [](const unsigned int* hist, unsigned int total, float pct) -> float {
            if (total == 0u) return 0.0f;
            unsigned int tgt = (unsigned int)(pct * (float)(total - 1u) + 0.5f);
            unsigned int acc = 0u;
            for (int b = 0; b < 256; ++b) {
                acc += hist[b];
                if (acc > tgt) return (float)b * (1.0f / 255.0f);
            }
            return 1.0f;
        };
        float med_all = hist_pct(h_all, n_all, 0.50f);
        out_luma[0] = (n_fg >= 15u) ? hist_pct(h_fg, n_fg, 0.60f) : med_all;
        out_luma[1] = (n_bg >= 50u) ? hist_pct(h_bg, n_bg, 0.50f) : med_all;
    }
}

// ----------------------------------------------------------------------------
// 11. Zero-Copy GPU Person BBox + 30x40 Tile CCL + 3D Root + GV Envelope (~35 us!)
//     Eliminates CPU `_select_person_bbox_fast` (1.75 ms) + `rs_estimate_gv_root_env_240` (0.30 ms)!
// ----------------------------------------------------------------------------
struct BboxTileData {
    unsigned int hi_cnt[1200];
    unsigned int lo_cnt[1200];
    float        hi_zsum[1200];
    float        lo_zsum[1200];
    float        hi_hsum[1200];
    float        lo_hsum[1200];
    unsigned char keep_tile[1200];
    int          use_lo_thr;
    int          ccl_ok;
};

extern "C" __global__ void k_bbox_tile_stats_240(
    const float* __restrict__ dm,
    const float* __restrict__ fg,
    const float* __restrict__ bbox_in, // [24]
    BboxTileData* __restrict__ wk)
{
    int tx = blockIdx.x; // 0..39 (each = 4 stride-2 cols = 8 cols in 240x320)
    int ty = blockIdx.y; // 0..29 (each = 4 stride-2 rows = 8 rows in 240x320)
    int t_idx = ty * 40 + tx;
    int lx = threadIdx.x & 3;
    int ly = threadIdx.x >> 2;
    int sx = tx * 4 + lx; // 0..159
    int sy = ty * 4 + ly; // 0..119
    int p = (sy * 2) * 320 + (sx * 2);

    float d = dm[p];
    float f = fg[p];
    float ng0 = bbox_in[3], ng1 = bbox_in[4], ng2 = bbox_in[5], dfl = bbox_in[6];
    float fx = bbox_in[9], fy = bbox_in[10], cx = bbox_in[11], cy = bbox_in[12];

    unsigned int hc = 0u, lc = 0u;
    float hz = 0.0f, lz = 0.0f, hh = 0.0f, lh = 0.0f;
    if (d > 0.40f && d < 4.80f && f > 0.25f) {
        float x3 = ((float)(sx * 2) - cx) * d / fx;
        float y3 = -((float)(sy * 2) - cy) * d / fy;
        float hfl = x3 * ng0 + y3 * ng1 + d * ng2 - dfl;
        lc = 1u; lz = d; lh = hfl;
        if (f > 0.42f) {
            hc = 1u; hz = d; hh = hfl;
        }
    }

    __shared__ unsigned int s_hc[16], s_lc[16];
    __shared__ float s_hz[16], s_lz[16], s_hh[16], s_lh[16];
    int tid = threadIdx.x;
    s_hc[tid] = hc; s_lc[tid] = lc;
    s_hz[tid] = hz; s_lz[tid] = lz;
    s_hh[tid] = hh; s_lh[tid] = lh;
    __syncthreads();
    if (tid < 8) {
        s_hc[tid] += s_hc[tid + 8]; s_lc[tid] += s_lc[tid + 8];
        s_hz[tid] += s_hz[tid + 8]; s_lz[tid] += s_lz[tid + 8];
        s_hh[tid] += s_hh[tid + 8]; s_lh[tid] += s_lh[tid + 8];
    }
    __syncthreads();
    if (tid < 4) {
        s_hc[tid] += s_hc[tid + 4]; s_lc[tid] += s_lc[tid + 4];
        s_hz[tid] += s_hz[tid + 4]; s_lz[tid] += s_lz[tid + 4];
        s_hh[tid] += s_hh[tid + 4]; s_lh[tid] += s_lh[tid + 4];
    }
    __syncthreads();
    if (tid == 0) {
        wk->hi_cnt[t_idx] = s_hc[0] + s_hc[1] + s_hc[2] + s_hc[3];
        wk->lo_cnt[t_idx] = s_lc[0] + s_lc[1] + s_lc[2] + s_lc[3];
        wk->hi_zsum[t_idx] = s_hz[0] + s_hz[1] + s_hz[2] + s_hz[3];
        wk->lo_zsum[t_idx] = s_lz[0] + s_lz[1] + s_lz[2] + s_lz[3];
        wk->hi_hsum[t_idx] = s_hh[0] + s_hh[1] + s_hh[2] + s_hh[3];
        wk->lo_hsum[t_idx] = s_lh[0] + s_lh[1] + s_lh[2] + s_lh[3];
    }
}

// 256-Thread Parallel On-Chip LDS Shiloach-Vishkin 30x40 Tile CCL -> ~25 us (50x faster than scalar tid==0!)
extern "C" __global__ __launch_bounds__(256) void k_bbox_ccl_30x40_w32(
    const float* __restrict__ bbox_in,
    BboxTileData* __restrict__ wk)
{
    const int tid = threadIdx.x;
    __shared__ int   s_lbl[1200];
    __shared__ int   s_cnt[1200];
    __shared__ int   s_mny[1200];
    __shared__ float s_cz[1200];
    __shared__ float s_ch[1200];
    __shared__ float s_cx[1200];
    __shared__ float s_cy[1200];
    __shared__ unsigned int s_tot_hi[256];
    __shared__ unsigned int s_tot_lo[256];
    __shared__ int s_changed;

    unsigned int lhi = 0u, llo = 0u;
    for (int i = tid; i < 1200; i += 256) {
        lhi += wk->hi_cnt[i];
        llo += wk->lo_cnt[i];
    }
    s_tot_hi[tid] = lhi;
    s_tot_lo[tid] = llo;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { s_tot_hi[tid] += s_tot_hi[tid + s]; s_tot_lo[tid] += s_tot_lo[tid + s]; }
        __syncthreads();
    }
    if (s_tot_hi[0] < 20u && s_tot_lo[0] < 20u) {
        if (tid == 0) { wk->ccl_ok = 0; wk->use_lo_thr = 0; }
        return;
    }
    const int use_lo = (s_tot_hi[0] < 20u) ? 1 : 0;
    if (tid == 0) wk->use_lo_thr = use_lo;
    const unsigned int* cnts = use_lo ? wk->lo_cnt : wk->hi_cnt;
    const float* zsums = use_lo ? wk->lo_zsum : wk->hi_zsum;
    const float* hsums = use_lo ? wk->lo_hsum : wk->hi_hsum;

    for (int i = tid; i < 1200; i += 256) {
        unsigned int c = cnts[i];
        s_lbl[i] = (c > 0u) ? i : -1;
        s_cnt[i] = 0;
        s_mny[i] = 255;
        s_cz[i] = 0.0f; s_ch[i] = 0.0f; s_cx[i] = 0.0f; s_cy[i] = 0.0f;
    }
    __syncthreads();

    // 1) Parallel 8-connected Shiloach-Vishkin Hook + Pointer-Jumping (exact min-index canonical roots!)
    for (int it = 0; it < 24; ++it) {
        if (tid == 0) s_changed = 0;
        __syncthreads();
        int lchg = 0;
        for (int i = tid; i < 1200; i += 256) {
            int cur = s_lbl[i];
            if (cur < 0) continue;
            int ty = i / 40;
            int tx = i - ty * 40;
            int mn = cur;
            int y0 = (ty > 0) ? (ty - 1) : 0;
            int y1 = (ty < 29) ? (ty + 1) : 29;
            int x0 = (tx > 0) ? (tx - 1) : 0;
            int x1 = (tx < 39) ? (tx + 1) : 39;
            for (int ny = y0; ny <= y1; ++ny) {
                int ro = ny * 40;
                for (int nx = x0; nx <= x1; ++nx) {
                    int nl = s_lbl[ro + nx];
                    if (nl >= 0 && nl < mn) mn = nl;
                }
            }
            if (mn < cur) {
                atomicMin(&s_lbl[cur], mn);
                atomicMin(&s_lbl[i], mn);
                lchg = 1;
            }
        }
        __syncthreads();
        for (int i = tid; i < 1200; i += 256) {
            int p = s_lbl[i];
            if (p >= 0) {
                int gp = s_lbl[p];
                if (gp != p) {
                    s_lbl[i] = gp;
                    lchg = 1;
                }
            }
        }
        if (lchg) s_changed = 1;
        __syncthreads();
        if (s_changed == 0) break;
    }

    // 2) Parallel component property accumulation across all 256 threads
    for (int i = tid; i < 1200; i += 256) {
        int r = s_lbl[i];
        if (r < 0) continue;
        int c = (int)cnts[i];
        int ty = i / 40;
        int tx = i - ty * 40;
        atomicAdd(&s_cnt[r], c);
        atomicMin(&s_mny[r], ty);
        atomicAdd(&s_cz[r], zsums[i]);
        atomicAdd(&s_ch[r], hsums[i]);
        atomicAdd(&s_cx[r], (float)c * ((float)tx * 4.0f + 1.5f));
        atomicAdd(&s_cy[r], (float)c * ((float)ty * 4.0f + 1.5f));
    }
    __syncthreads();

    // 3) Parallel best_r selection across all 256 threads
    int has_prev = (bbox_in[2] > 0.5f) ? 1 : 0;
    float px = bbox_in[0] * 0.5f, py = bbox_in[1] * 0.5f;
    int prev_on_floor = (bbox_in[8] > 0.5f && bbox_in[7] >= 0.5f) ? 1 : 0;

    int l_max_a = -1, l_max_r = -1;
    float l_best_sc = -1e18f;
    int l_best_r = -1;
    for (int r = tid; r < 1200; r += 256) {
        int ar = s_cnt[r];
        if (ar <= 0) continue;
        if (ar > l_max_a || (ar == l_max_a && (l_max_r < 0 || r < l_max_r))) {
            l_max_a = ar;
            l_max_r = r;
        }
        if (has_prev && ar >= 20) {
            float inv_a = 1.0f / (float)ar;
            float cx_r = s_cx[r] * inv_a, cy_r = s_cy[r] * inv_a;
            float dist = hypotf(cx_r - px, cy_r - py);
            float sc = (float)ar * 4.0f - 36.0f * dist;
            if (prev_on_floor && (s_ch[r] * inv_a) > 0.95f) sc -= 6000.0f;
            if (sc > l_best_sc || (sc == l_best_sc && (l_best_r < 0 || r < l_best_r))) {
                l_best_sc = sc;
                l_best_r = r;
            }
        }
    }

    __shared__ int   r_max_a[256], r_max_r[256], r_best_r[256];
    __shared__ float r_best_sc[256];
    r_max_a[tid] = l_max_a; r_max_r[tid] = l_max_r;
    r_best_sc[tid] = l_best_sc; r_best_r[tid] = l_best_r;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            int oa = r_max_a[tid + s], orr = r_max_r[tid + s];
            if (oa > r_max_a[tid] || (oa == r_max_a[tid] && orr >= 0 && (r_max_r[tid] < 0 || orr < r_max_r[tid]))) {
                r_max_a[tid] = oa; r_max_r[tid] = orr;
            }
            float osc = r_best_sc[tid + s]; int obr = r_best_r[tid + s];
            if (obr >= 0 && (r_best_r[tid] < 0 || osc > r_best_sc[tid] || (osc == r_best_sc[tid] && obr < r_best_r[tid]))) {
                r_best_sc[tid] = osc; r_best_r[tid] = obr;
            }
        }
        __syncthreads();
    }

    int best_r = has_prev ? ((r_best_r[0] >= 0) ? r_best_r[0] : r_max_r[0]) : r_max_r[0];
    if (best_r < 0) {
        if (tid == 0) wk->ccl_ok = 0;
        return;
    }

    // 4) Parallel bounding box of best_r across all 256 threads
    __shared__ int s_bb[4]; // mn_x, mx_x, mn_y, mx_y
    if (tid == 0) { s_bb[0] = 255; s_bb[1] = 0; s_bb[2] = 255; s_bb[3] = 0; }
    __syncthreads();
    for (int i = tid; i < 1200; i += 256) {
        if (s_lbl[i] == best_r) {
            int ty = i / 40;
            int tx = i - ty * 40;
            atomicMin(&s_bb[0], tx); atomicMax(&s_bb[1], tx);
            atomicMin(&s_bb[2], ty); atomicMax(&s_bb[3], ty);
        }
    }
    __syncthreads();

    float zmain = s_cz[best_r] / (float)s_cnt[best_r];
    float x0c = (float)(s_bb[0] * 4) - 24.0f;
    float y0c = fmaxf(0.0f, (float)(s_bb[2] * 4) - 21.0f);
    float x1c = (float)((s_bb[1] + 1) * 4) + 24.0f;
    float y1c = (float)((s_bb[3] + 1) * 4) + 24.0f;
    int btop = s_bb[2] * 4;
    if (tid == 0) wk->ccl_ok = 1;

    // 5) Parallel keep_tile write across all 256 threads (O(1) lookup — zero pointer chasing!)
    for (int i = tid; i < 1200; i += 256) {
        unsigned char k = 0u;
        int r = s_lbl[i];
        if (r >= 0) {
            if (r == best_r) {
                k = 1u;
            } else if (s_cnt[r] >= 5) {
                int r_top = s_mny[r] * 4;
                if (!(btop >= 42 && r_top < 12)) {
                    float inv_c = 1.0f / (float)s_cnt[r];
                    float cx_r = s_cx[r] * inv_c, cy_r = s_cy[r] * inv_c;
                    if (cx_r >= x0c && cx_r <= x1c && cy_r >= y0c && cy_r <= y1c) {
                        if (fabsf(s_cz[r] * inv_c - zmain) <= 0.85f) k = 1u;
                    }
                }
            }
        }
        wk->keep_tile[i] = k;
    }
}

extern "C" __global__ void k_bbox_cdf_and_root_240(
    const float* __restrict__ dm,
    const float* __restrict__ fg,
    const float* __restrict__ bbox_in,
    const BboxTileData* __restrict__ wk,
    float* __restrict__ bbox_out) // [24]
{
    int tid = threadIdx.x;
    if (wk->ccl_ok == 0) {
        if (tid == 0) bbox_out[0] = 0.0f;
        return;
    }
    __shared__ unsigned int col_h[160];
    __shared__ unsigned int row_h[120];
    __shared__ float s_box[10]; // valid, x0, x1, y0, y1, bx0, by0, bw, bh, tot
    if (tid < 160) col_h[tid] = 0u;
    if (tid < 120) row_h[tid] = 0u;
    __syncthreads();

    float thr = wk->use_lo_thr ? 0.25f : 0.42f;
    for (int i = tid; i < 19200; i += 256) {
        int sy = i / 160;
        int sx = i - sy * 160;
        int t_idx = (sy >> 2) * 40 + (sx >> 2);
        if (wk->keep_tile[t_idx] == 0u) continue;
        int p = (sy * 2) * 320 + (sx * 2);
        float d = dm[p];
        if (d > 0.40f && d < 4.80f && fg[p] > thr) {
            atomicAdd(&col_h[sx], 1u);
            atomicAdd(&row_h[sy], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        unsigned int tot = 0u;
        for (int c = 0; c < 160; ++c) tot += col_h[c];
        if (tot < 20u) {
            s_box[0] = 0.0f;
        } else {
            auto find_q = [](const unsigned int* h, int n, unsigned int tgt) -> float {
                unsigned int acc = 0u;
                for (int k = 0; k < n; ++k) {
                    acc += h[k];
                    if (acc >= tgt) return (float)k * 2.0f;
                }
                return (float)(n - 1) * 2.0f;
            };
            unsigned int q015 = (unsigned int)(0.015f * (float)tot + 0.5f); if (q015 < 1u) q015 = 1u;
            unsigned int q985 = (unsigned int)(0.985f * (float)tot + 0.5f); if (q985 < 1u) q985 = 1u;
            unsigned int q010 = (unsigned int)(0.010f * (float)tot + 0.5f); if (q010 < 1u) q010 = 1u;
            unsigned int q990 = (unsigned int)(0.990f * (float)tot + 0.5f); if (q990 < 1u) q990 = 1u;
            float x0 = find_q(col_h, 160, q015);
            float x1 = find_q(col_h, 160, q985);
            float y0 = find_q(row_h, 120, q010);
            float y1 = find_q(row_h, 120, q990);
            float cx_n = 0.5f * (x0 + x1), cy_n = 0.5f * (y0 + y1);
            bool reject = false;
            if (bbox_in[2] > 0.5f) {
                float jmp = hypotf(cx_n - bbox_in[0], cy_n - bbox_in[1]);
                if (tot < 45u || (tot < 130u && jmp > 48.0f)) reject = true;
            }
            if (reject) {
                s_box[0] = 0.0f;
            } else {
                float bw, bh;
                if (bbox_in[22] > 0.5f) {
                    float side = fmaxf(fmaxf(x1 - x0, y1 - y0), 62.0f) * 1.24f;
                    bw = side; bh = side;
                } else {
                    float aspect = bbox_in[23];
                    bw = fmaxf(x1 - x0, 58.0f) * 1.24f;
                    bh = fmaxf(y1 - y0, 76.0f) * 1.24f;
                    if (bw > bh * aspect) bh = bw / aspect;
                    else bw = bh * aspect;
                }
                s_box[0] = 1.0f;
                s_box[1] = x0; s_box[2] = x1; s_box[3] = y0; s_box[4] = y1;
                s_box[5] = cx_n - 0.5f * bw;
                s_box[6] = cy_n - 0.5f * bh;
                s_box[7] = bw; s_box[8] = bh;
                s_box[9] = (float)tot;
            }
        }
    }
    __syncthreads();
    if (s_box[0] < 0.5f) {
        if (tid == 0) bbox_out[0] = 0.0f;
        return;
    }

    // Pass 3B: Exact full-res 240x320 root_3 + z_top/z_bot + GV spans & h10/h90 inside [bx0..bx1, by0..by1]!
    float bx0 = s_box[5], by0 = s_box[6], bw = s_box[7], bh = s_box[8];
    int ix0 = (int)floorf(bx0); if (ix0 < 0) ix0 = 0;
    int iy0 = (int)floorf(by0); if (iy0 < 0) iy0 = 0;
    int ix1 = (int)ceilf(bx0 + bw); if (ix1 > 320) ix1 = 320;
    int iy1 = (int)ceilf(by0 + bh); if (iy1 > 240) iy1 = 240;
    int rw = ix1 - ix0, rh = iy1 - iy0;
    int npix = (rw > 0 && rh > 0) ? (rw * rh) : 0;
    float y_mid = by0 + 0.5f * bh;
    float fx = bbox_in[9], fy = bbox_in[10], cx = bbox_in[11], cy = bbox_in[12];

    __shared__ float s_acc[256];
    __shared__ unsigned int h_hist[256];
    float ng0 = bbox_in[3], ng1 = bbox_in[4], ng2 = bbox_in[5], dfl = bbox_in[6], flc = bbox_in[7];
    const bool use_fl_hist = (flc > 1e-4f);
    if (use_fl_hist) h_hist[tid] = 0u;
    __syncthreads();

    // Single-pass dual-threshold (hi>0.45, lo>0.25) accumulation -> HALF VRAM traffic + ZERO bank-conflict atomics when flc==0!
    const float* R = bbox_in + 13;
    int lc_hi = 0, lc_lo = 0, ct_hi = 0, cb_hi = 0, ct_lo = 0, cb_lo = 0;
    float sx_hi = 0.0f, sy_hi = 0.0f, sz_hi = 0.0f, szt_hi = 0.0f, szb_hi = 0.0f;
    float sx_lo = 0.0f, sy_lo = 0.0f, sz_lo = 0.0f, szt_lo = 0.0f, szb_lo = 0.0f;
    float gx_min_h = 1e9f, gx_max_h = -1e9f, gy_min_h = 1e9f, gy_max_h = -1e9f, gz_min_h = 1e9f, gz_max_h = -1e9f;
    float gx_min_l = 1e9f, gx_max_l = -1e9f, gy_min_l = 1e9f, gy_max_l = -1e9f, gz_min_l = 1e9f, gz_max_l = -1e9f;
    float inv_fx = 1.0f / fx, inv_fy = 1.0f / fy;

    for (int k = tid; k < npix; k += 256) {
        int dy = k / rw;
        int dx = k - dy * rw;
        int py = iy0 + dy, px = ix0 + dx;
        int p = py * 320 + px;
        float d = dm[p];
        if (d > 0.35f) {
            float f = fg[p];
            if (f > 0.25f) {
                float x3 = ((float)px - cx) * inv_fx * d;
                float y3 = -((float)py - cy) * inv_fy * d;
                float gx = R[0] * x3 + R[1] * y3 + R[2] * d;
                float gy = R[3] * x3 + R[4] * y3 + R[5] * d;
                float gz = R[6] * x3 + R[7] * y3 + R[8] * d;
                bool is_top = ((float)py < y_mid);
                ++lc_lo; sx_lo += x3; sy_lo += y3; sz_lo += d;
                if (is_top) { szt_lo += d; ++ct_lo; } else { szb_lo += d; ++cb_lo; }
                if (gx < gx_min_l) gx_min_l = gx; if (gx > gx_max_l) gx_max_l = gx;
                if (gy < gy_min_l) gy_min_l = gy; if (gy > gy_max_l) gy_max_l = gy;
                if (gz < gz_min_l) gz_min_l = gz; if (gz > gz_max_l) gz_max_l = gz;
                if (f > 0.45f) {
                    ++lc_hi; sx_hi += x3; sy_hi += y3; sz_hi += d;
                    if (is_top) { szt_hi += d; ++ct_hi; } else { szb_hi += d; ++cb_hi; }
                    if (gx < gx_min_h) gx_min_h = gx; if (gx > gx_max_h) gx_max_h = gx;
                    if (gy < gy_min_h) gy_min_h = gy; if (gy > gy_max_h) gy_max_h = gy;
                    if (gz < gz_min_h) gz_min_h = gz; if (gz > gz_max_h) gz_max_h = gz;
                    if (use_fl_hist) {
                        float hfl = (x3 * ng0 + y3 * ng1 + d * ng2 - dfl) * flc;
                        int hb = (int)((c_clampf(hfl, -0.375f, 2.70f) + 0.375f) * (255.0f / 3.075f) + 0.5f);
                        if (hb < 0) hb = 0; if (hb > 255) hb = 255;
                        atomicAdd(&h_hist[hb], 1u);
                    }
                }
            }
        }
    }

    auto red_sum = [&](float v) -> float {
        s_acc[tid] = v; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_acc[tid] += s_acc[tid + s]; __syncthreads(); }
        float res = s_acc[0];
        __syncthreads();
        return res;
    };
    auto red_min = [&](float v) -> float {
        s_acc[tid] = v; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_acc[tid] = fminf(s_acc[tid], s_acc[tid + s]); __syncthreads(); }
        float res = s_acc[0];
        __syncthreads();
        return res;
    };
    auto red_max = [&](float v) -> float {
        s_acc[tid] = v; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_acc[tid] = fmaxf(s_acc[tid], s_acc[tid + s]); __syncthreads(); }
        float res = s_acc[0];
        __syncthreads();
        return res;
    };

    int tot_hi = (int)(red_sum((float)lc_hi) + 0.5f);
    int tot_lo = (int)(red_sum((float)lc_lo) + 0.5f);
    const bool use_hi = (tot_hi >= 36);
    float fg_thr = use_hi ? 0.45f : 0.25f;
    int cnt_use = use_hi ? tot_hi : tot_lo;
    if (cnt_use < 18) {
        if (tid == 0) bbox_out[0] = 0.0f;
        return;
    }

    // Rare (<1%) low-threshold fallback histogram when floor plane is active and tot_hi < 36
    if (use_fl_hist && !use_hi) {
        h_hist[tid] = 0u;
        __syncthreads();
        for (int k = tid; k < npix; k += 256) {
            int dy = k / rw;
            int dx = k - dy * rw;
            int py = iy0 + dy, px = ix0 + dx;
            int p = py * 320 + px;
            float d = dm[p];
            if (d > 0.35f && fg[p] > 0.25f) {
                float x3 = ((float)px - cx) * inv_fx * d;
                float y3 = -((float)py - cy) * inv_fy * d;
                float hfl = (x3 * ng0 + y3 * ng1 + d * ng2 - dfl) * flc;
                int hb = (int)((c_clampf(hfl, -0.375f, 2.70f) + 0.375f) * (255.0f / 3.075f) + 0.5f);
                if (hb < 0) hb = 0; if (hb > 255) hb = 255;
                atomicAdd(&h_hist[hb], 1u);
            }
        }
        __syncthreads();
    }

    float rx = red_sum(use_hi ? sx_hi : sx_lo) / (float)cnt_use;
    float ry = red_sum(use_hi ? sy_hi : sy_lo) / (float)cnt_use;
    float rz = red_sum(use_hi ? sz_hi : sz_lo) / (float)cnt_use + 0.08f;
    float zts = red_sum(use_hi ? szt_hi : szt_lo);
    float ctf = red_sum((float)(use_hi ? ct_hi : ct_lo));
    float zbs = red_sum(use_hi ? szb_hi : szb_lo);
    float cbf = red_sum((float)(use_hi ? cb_hi : cb_lo));
    float gxmax = red_max(use_hi ? gx_max_h : gx_max_l);
    float gxmin = red_min(use_hi ? gx_min_h : gx_min_l);
    float gymax = red_max(use_hi ? gy_max_h : gy_max_l);
    float gymin = red_min(use_hi ? gy_min_h : gy_min_l);
    float gzmax = red_max(use_hi ? gz_max_h : gz_max_l);
    float gzmin = red_min(use_hi ? gz_min_h : gz_min_l);
    float spx = c_clampf(gxmax - gxmin, 0.0f, 2.5f);
    float spy = c_clampf(gymax - gymin, 0.0f, 2.5f);
    float spz = c_clampf(gzmax - gzmin, 0.0f, 2.5f);

    if (tid == 0) {
        auto h_pct = [&](float p) -> float {
            if (!use_fl_hist) return 0.0f;
            unsigned int tgt = (unsigned int)(p * (float)(cnt_use - 1) + 0.5f);
            unsigned int acc = 0u;
            for (int b = 0; b < 256; ++b) {
                acc += h_hist[b];
                if (acc > tgt) return -0.375f + (float)b * (3.075f / 255.0f);
            }
            return 2.70f;
        };
        bbox_out[0] = 1.0f;
        bbox_out[1] = s_box[1]; bbox_out[2] = s_box[2]; bbox_out[3] = s_box[3]; bbox_out[4] = s_box[4];
        bbox_out[5] = bx0; bbox_out[6] = by0; bbox_out[7] = bw; bbox_out[8] = bh;
        bbox_out[9] = rx; bbox_out[10] = ry; bbox_out[11] = rz;
        bbox_out[12] = (ctf > 0.5f) ? (zts / ctf) : rz;
        bbox_out[13] = (cbf > 0.5f) ? (zbs / cbf) : rz;
        bbox_out[14] = (float)cnt_use;
        bbox_out[15] = fg_thr;
        bbox_out[16] = spx; bbox_out[17] = spy; bbox_out[18] = spz;
        bbox_out[19] = h_pct(0.10f);
        bbox_out[20] = h_pct(0.90f);
        bbox_out[21] = s_box[9];
    }
}

// ----------------------------------------------------------------------------
// 12. Zero-Copy GPU Unbiased 3D Foot Cloud PCA (BOTH Feet in Parallel, ~18 us!)
//     Grid: (2, 1, 1), Block: (256, 1, 1) -> EXACT parity with `_unbiased_pca_foot_axis`!
// ----------------------------------------------------------------------------
extern "C" __global__ void k_foot_cloud_pca_240(
    const float* __restrict__ dm,
    const float* __restrict__ fg,
    const float* __restrict__ pca_in,  // [2, 20]: ank(3), oth(3), ush(3), efl(3), fy, fx240, fy240, cx240, cy240, act
    float* __restrict__ pca_out)       // [2, 12]: valid, fwd(3), has_up, up(3), conf, cnt
{
    int side = blockIdx.x; // 0=L, 1=R
    int tid = threadIdx.x;
    const float* inp = pca_in + side * 20;
    float* out = pca_out + side * 12;

    if (inp[17] < 0.5f) {
        if (tid == 0) { out[0] = 0.0f; out[4] = 0.0f; out[8] = 0.0f; out[9] = 0.0f; }
        return;
    }
    float ax = inp[0], ay = inp[1], az = inp[2];
    float ox = inp[3], oy = inp[4], oz = inp[5];
    float ux = inp[6], uy = inp[7], uz = inp[8];
    float ex = inp[9], ey = inp[10], ez = inp[11];
    float fy_fl = inp[12], fx = inp[13], fy = inp[14], cx = inp[15], cy = inp[16];

    float u_a = ax * fx / az + cx;
    float v_a = -ay * fy / az + cy;
    if (az < 0.45f || az > 4.30f || u_a < 8.0f || u_a > 312.0f || v_a < 8.0f || v_a > 232.0f) {
        if (tid == 0) { out[0] = 0.0f; out[4] = 0.0f; out[8] = 0.0f; out[9] = 0.0f; }
        return;
    }
    int r_px = (int)c_clampf(0.30f * fx / az, 14.0f, 64.0f);
    int x0 = (int)u_a - r_px; if (x0 < 0) x0 = 0;
    int x1 = (int)u_a + r_px + 1; if (x1 > 320) x1 = 320;
    int y0 = (int)v_a - r_px; if (y0 < 0) y0 = 0;
    int y1 = (int)v_a + r_px + 1; if (y1 > 240) y1 = 240;
    int rw = x1 - x0, rh = y1 - y0, npix = rw * rh;

    double lc = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
    double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
    for (int k = tid; k < npix; k += 256) {
        int dy = k / rw;
        int dx = k - dy * rw;
        int py = y0 + dy, px = x0 + dx;
        int p = py * 320 + px;
        float d = dm[p], f = fg[p];
        if (f > 0.42f && d > 0.38f && fabsf(d - az) <= 0.32f) {
            float x3 = ((float)px - cx) * d / fx;
            float y3 = -((float)py - cy) * d / fy;
            float rx = x3 - ax, ry = y3 - ay, rz = d - az;
            float d2s = rx * rx + ry * ry + rz * rz;
            float qx = x3 - ox, qy = y3 - oy, qz = d - oz;
            float d2o = qx * qx + qy * qy + qz * qz;
            float psh = rx * ux + ry * uy + rz * uz;
            if (d2s <= 0.0729f && d2s <= d2o + 0.015f && psh <= 0.025f && psh >= -0.15f && (y3 > fy_fl + 0.012f || f > 0.62f)) {
                double dx64 = (double)x3, dy64 = (double)y3, dz64 = (double)d;
                lc += 1.0; sx += dx64; sy += dy64; sz += dz64;
                sxx += dx64 * dx64; sxy += dx64 * dy64; sxz += dx64 * dz64;
                syy += dy64 * dy64; syz += dy64 * dz64; szz += dz64 * dz64;
            }
        }
    }

    __shared__ double s_red[256];
    auto red_d = [&](double v) -> double {
        s_red[tid] = v; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
        double res = s_red[0];
        __syncthreads();
        return res;
    };
    double cnt = red_d(lc);
    double tsx = red_d(sx), tsy = red_d(sy), tsz = red_d(sz);
    double tsxx = red_d(sxx), tsxy = red_d(sxy), tsxz = red_d(sxz);
    double tsyy = red_d(syy), tsyz = red_d(syz), tszz = red_d(szz);

    if (tid == 0) {
        out[0] = 0.0f; out[4] = 0.0f; out[8] = 0.0f; out[9] = (float)cnt;
        if (cnt < 27.5) return;
        double inv_n = 1.0 / cnt;
        double mx = tsx * inv_n, my = tsy * inv_n, mz = tsz * inv_n;
        double A[3][3] = {
            {tsxx * inv_n - mx * mx, tsxy * inv_n - mx * my, tsxz * inv_n - mx * mz},
            {tsxy * inv_n - mx * my, tsyy * inv_n - my * my, tsyz * inv_n - my * mz},
            {tsxz * inv_n - mx * mz, tsyz * inv_n - my * mz, tszz * inv_n - mz * mz}
        };
        double V[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}};
        // 3x3 symmetric Jacobi eigendecomposition (exact to 1e-14!)
        for (int sw = 0; sw < 8; ++sw) {
            const int pairs[3][2] = {{0,1}, {0,2}, {1,2}};
            for (int pr = 0; pr < 3; ++pr) {
                int p = pairs[pr][0], q = pairs[pr][1];
                double apq = A[p][q];
                if (fabs(apq) < 1e-15) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                double app = A[p][p], aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;
                int r = 3 - p - q;
                double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq;
                A[r][q] = A[q][r] = s * arp + c * arq;
                for (int k = 0; k < 3; ++k) {
                    double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
        }
        int ord[3] = {0, 1, 2};
        double ev[3] = {A[0][0], A[1][1], A[2][2]};
        if (ev[ord[0]] < ev[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
        if (ev[ord[1]] < ev[ord[2]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
        if (ev[ord[0]] < ev[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
        double l1 = ev[ord[0]], l2 = ev[ord[1]], l3 = ev[ord[2]];
        if (l1 < 0.042 * 0.042 || l1 < 2.35 * fmax(l2, 1e-6)) return;
        double vx = V[0][ord[0]], vy = V[1][ord[0]], vz = V[2][ord[0]];
        double asym = (mx - (double)ax) * vx + (my - (double)ay) * vy + (mz - (double)az) * vz;
        double hemi = vx * (double)ex + vy * (double)ey + vz * (double)ez;
        if (3.5 * asym + 0.65 * hemi < 0.0) { vx = -vx; vy = -vy; vz = -vz; }
        if (vx * (double)ex + vy * (double)ey + vz * (double)ez < -0.22) return;
        float t1 = c_clampf(((float)(l1 / fmax(l2, 1e-6)) - 2.35f) * (1.0f / 3.0f), 0.0f, 1.0f);
        float t2 = c_clampf(((float)cnt - 25.0f) * (1.0f / 55.0f), 0.0f, 1.0f);
        float conf = (t1 * t1 * (3.0f - 2.0f * t1)) * (t2 * t2 * (3.0f - 2.0f * t2));
        out[0] = 1.0f;
        out[1] = (float)vx; out[2] = (float)vy; out[3] = (float)vz;
        out[8] = conf;
        if (l2 >= 2.0 * fmax(l3, 1e-6)) {
            double ux_v = V[0][ord[2]], uy_v = V[1][ord[2]], uz_v = V[2][ord[2]];
            if (uy_v < 0.0) { ux_v = -ux_v; uy_v = -uy_v; uz_v = -uz_v; }
            out[4] = 1.0f;
            out[5] = (float)ux_v; out[6] = (float)uy_v; out[7] = (float)uz_v;
        }
    }
}
"""


def _compile_pose_kernels(backend: str, arch_name: str) -> bytes:
    return compile_chrono_kernels(_CHRONO_POSE_KERNELS_SRC, "chrono_pose_aux", backend, arch_name)


def compile_chrono_kernels(source: str, name: str, backend: str, arch_name: str) -> bytes:
    """Compile single-source kernels to RDNA machine code or PTX (hiprtc / nvrtc), with a disk cache keyed by the source."""
    if backend == "cuda":
        return compile_cuda_ptx(source, name, arch_name.split(":")[0], flags=(b"--use_fast_math",), cache_dir=HSACO_CACHE_DIR)
    arch_clean = arch_name.split(":")[0].strip() or ("gfx1032" if backend == "rocm" else "sm_86")
    key = hashlib.sha256(f"{backend}|{arch_clean}|{source}".encode("utf-8")).hexdigest()[:20]
    ext = "hsaco" if backend == "rocm" else "ptx"
    HSACO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = HSACO_CACHE_DIR / f"{name}_{arch_clean}_{key}.{ext}"
    if cache_p.is_file() and cache_p.stat().st_size > 128:
        return cache_p.read_bytes()

    src_b = source.encode("utf-8")
    if backend == "rocm":
        rtc = None
        for cand in _discover_hiprtc_candidates():
            try:
                rtc = _load_rtc_dll(cand, win_dll=True)
                break
            except Exception:
                continue
        if rtc is None:
            raise RuntimeError(f"hiprtc not found for {name}")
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
        rc = rtc.hiprtcCreateProgram(ctypes.byref(prog), src_b, f"{name}.hip".encode(), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"hiprtcCreateProgram failed: {rc}")
        opts = [f"--offload-arch={arch_clean}".encode("utf-8"), b"-O3", b"-ffast-math"]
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
        raise ValueError(f"Unknown GPU backend: {backend!r}")

    try:
        cache_p.write_bytes(code)
    except Exception:
        pass
    return code


class ZeroCopyGpuArena:
    """Simple 256-byte-aligned bump allocator over a single `cuMemAlloc` VRAM slab."""

    def __init__(self, shim: Any, capacity_bytes: int) -> None:
        self.shim = shim
        self.capacity = int(capacity_bytes)
        self.base_ptr = int(shim.cu_mem_alloc(self.capacity))
        self.offset = 0

    def alloc(self, shape: tuple[int, ...], dtype: Any = np.float32) -> Any:
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        off = (self.offset + 255) & ~255
        if off + nbytes > self.capacity:
            raise MemoryError(f"ZeroCopyGpuArena overflow: need {off + nbytes} > {self.capacity}")
        self.offset = off + nbytes
        return ChronoArenaSlice(ptr=self.base_ptr + off, shape=tuple(shape), dtype=dt, nbytes=nbytes)

    def upload_array(self, arr: np.ndarray, dtype: Any = np.float32, stream: int = 0) -> Any:
        c = np.ascontiguousarray(arr, dtype=dtype)
        sl = self.alloc(c.shape, c.dtype)
        self.shim.cu_memcpy_htod(sl.ptr, int(c.ctypes.data), int(c.nbytes))
        return sl

    def free(self) -> None:
        if self.base_ptr:
            try:
                self.shim.cu_mem_free(self.base_ptr)
            except Exception:
                pass
            self.base_ptr = 0


class PinnedHostBuffer:
    """Zero-copy page-locked pinned host memory exposed directly as a NumPy view."""

    def __init__(self, shim: Any, shape: tuple[int, ...], dtype: Any = np.float32) -> None:
        self.shim = shim
        dt = np.dtype(dtype)
        self.nbytes = int(np.prod(shape)) * dt.itemsize
        self.ptr = int(shim.cu_mem_alloc_host(max(64, self.nbytes)))
        buf = (ctypes.c_ubyte * self.nbytes).from_address(self.ptr)
        self.arr = np.frombuffer(buf, dtype=dt).reshape(shape)

    def free(self) -> None:
        if self.ptr:
            try:
                self.shim.cu_mem_free_host(self.ptr)
            except Exception:
                pass
            self.ptr = 0


class MappedHostBuffer:
    """True zero-copy device-mapped host+GPU slab (`hipHostMallocMapped` / `CU_MEMHOSTALLOC_DEVICEMAP`).

    GPU kernels read & write `self.dev_ptr` directly with **0 H2D / 0 D2H memcpy**!
    Falls back transparently to `PinnedHostBuffer` if mapped host allocation is unavailable.
    """

    def __init__(
        self,
        shim: Any,
        shape: tuple[int, ...],
        dtype: Any = np.float32,
        *,
        backend: str = "rocm",
        device_id: int = 0,
    ) -> None:
        self.shim = shim
        dt = np.dtype(dtype)
        self.nbytes = int(np.prod(shape)) * dt.itemsize
        self.mapped = False
        self._rt: Any = None
        self._hp_c = c_void_p()
        self.ptr = 0
        self.dev_ptr = 0
        try:
            # On ROCm HIP, `_HipRuntime` shares the single process HIP runtime context so zero-copy mapped host
            # buffers work directly with `ChronoDropInShim`. On NVIDIA CUDA, `ChronoDropInShim` owns its own
            # CUDA context — creating a second `_CudaRuntime` context would hijack the thread's current context!
            if backend != "cuda":
                from kinect_chrono_gpu import _HipRuntime

                rt = _HipRuntime.get(device_id)
                hp, dp, arr, ok = rt.malloc_mapped(shape, dt)
                if ok and dp.value:
                    self._rt = rt
                    self._hp_c = hp
                    self.ptr = int(hp.value)
                    self.dev_ptr = int(dp.value)
                    self.arr = arr
                    self.mapped = True
                    return
                rt.free_pinned(hp)
        except Exception:
            pass
        self.ptr = int(shim.cu_mem_alloc_host(max(64, self.nbytes)))
        buf = (ctypes.c_ubyte * self.nbytes).from_address(self.ptr)
        self.arr = np.frombuffer(buf, dtype=dt).reshape(shape)

    def free(self) -> None:
        if self.ptr:
            try:
                if self._rt is not None and self._hp_c.value:
                    self._rt.free_pinned(self._hp_c)
                else:
                    self.shim.cu_mem_free_host(self.ptr)
            except Exception:
                pass
            self.ptr = 0
            self.dev_ptr = 0
            self._hp_c = c_void_p()


def compute_frame_sig(dm: np.ndarray, fg: np.ndarray, rgb_bgr: np.ndarray | None = None) -> tuple[int, int, int, int]:
    """Ultra-fast (< 2 us) resolution-invariant signature so GPU DepthFrontend, v20.3 & Foot6DoF share ONE VRAM upload."""
    d_sum = int(round(float(dm[::40, ::40].sum()) * 1000.0))
    f_sum = int(round(float(fg[::40, ::40].sum()) * 1000.0))
    if rgb_bgr is not None and rgb_bgr.size > 0:
        rs = 120 if rgb_bgr.shape[0] == 480 else 60
        cs = 120 if rgb_bgr.shape[1] == 640 else 60
        r_sum = int(rgb_bgr[::rs, ::cs, 1].sum())
    else:
        r_sum = -1
    return (d_sum, f_sum, r_sum, int(dm.shape[0] * 1000 + dm.shape[1]))


def chrono_gpu_pose_available(device_id: int = 0) -> bool:
    """Return True when ChronoLogic GPU pose runtime can safely run on `device_id` without HIP+DML collision."""
    if os.environ.get("KONONECT_DISABLE_CHRONO_POSE", "0").strip() in ("1", "true", "yes"):
        return False
    if ChronoDropInShim is None or ChronoBLAS is None or ChronoMLOps is None:
        return False
    try:
        from gpu_autotune import get_active_dml_devices
        if int(device_id) in get_active_dml_devices():
            return False
    except Exception:
        pass
    return True


class ChronoGpuPoseContext:
    """Singleton shared GPU context (`ChronoDropInShim` + `ChronoBLAS` + `ChronoMLOps` + shared frame VRAM).

    Both `ChronoOmniBodyV3Engine` (`v20.3`) and `ChronoFoot6DoFEngine` (`Foot6DoF-ROI-v3`) share ONE
    HIP/CUDA stream and ONE resident `(dm, fg, rv, rgb)` VRAM frame slot so uploading the sensor frame
    ONCE feeds BOTH neural models with ZERO intermediate CPU-GPU copy latency!
    """

    _instances: dict[int, "ChronoGpuPoseContext"] = {}
    _lock = threading.Lock()

    @classmethod
    def get(cls, device_id: int = 0) -> "ChronoGpuPoseContext":
        with cls._lock:
            ctx = cls._instances.get(int(device_id))
            if ctx is None:
                ctx = cls.__new__(cls)
                try:
                    ctx.__init__(device_id=int(device_id))
                except Exception:
                    ctx._release_partial()
                    raise
                cls._instances[int(device_id)] = ctx
            return ctx

    def __init__(self, device_id: int = 0) -> None:
        if ChronoDropInShim is None or ChronoBLAS is None or ChronoMLOps is None:
            raise RuntimeError("ChronoLogic Engine (chrono_engine) is not installed")
        self.device_id = int(device_id)
        self.lock = threading.RLock()
        self.shim = ChronoDropInShim()
        self.shim.cu_init(0)
        self._cu_ctx = int(self.shim.cu_ctx_create(0, self.device_id))
        self.info = self.shim.backend_info()
        self.backend = self.info.backend
        self.arch_name = self.info.arch_name
        self.device_name = self.info.device_name
        # ChronoDropInShim.backend_info() reports device 0; resolve exact arch/name for multi-GPU device_id > 0!
        if self.device_id != 0:
            try:
                from kinect_chrono_gpu import _CudaRuntime, _HipRuntime

                _rt_info = _CudaRuntime.get(self.device_id) if self.backend == "cuda" else _HipRuntime.get(self.device_id)
                if getattr(_rt_info, "arch", ""):
                    self.arch_name = str(_rt_info.arch)
                if getattr(_rt_info, "device_name", ""):
                    self.device_name = str(_rt_info.device_name)
            except Exception:
                pass
        self.ensure_device_current()
        # Use non-blocking stream (flag=1) so async v20.3/Foot6DoF never implicitly serializes with ViTPose on WDDM!
        try:
            self.stream = int(self.shim.cu_stream_create(1))
        except Exception:
            self.stream = int(self.shim.cu_stream_create(0))

        # Bind ChronoBLAS & ChronoMLOps to the EXACT SAME HIP/CUDA stream!
        # A library that cannot load stays None: only the neural engines need them, the kernels below do not.
        self.chrono_lib_errors: dict[str, str] = {}
        self.blas = self._load_chrono_lib("blas", ChronoBLAS, arena_bytes=1024 * 1024)
        if self.blas is not None:
            self.blas.reserve_scratch(16 * 1024 * 1024)
        self.mlops = self._load_chrono_lib("mlops", ChronoMLOps)
        self.ensure_device_current()

        # Compile & load shared single-source auxiliary kernel module
        code = _compile_pose_kernels(self.backend, self.arch_name)
        self.mod = int(load_kernels(code, self.shim.cu_module_load_data))
        self.fns: dict[str, int] = {}
        for name in (
            "k_nchw_to_nhwc_f32",
            "k_pack_foot_roi_nhwc",
            "k_zero_i32_2",
            "k_im2col_nhwc_3x3_f32",
            "k_im2col_nhwc_3x3_f16",
            "k_f32_to_f16_vec",
            "k_subsample2x_nhwc_f32",
            "k_upsample2x_bilinear_add_nhwc",
            "k_film_mod_nhwc",
            "k_foot_a2j_and_pool",
            "k_foot_head_post",
            "k_depth_prefilter_240",
            "k_depth_holefill_step_240",
            "k_bg_fg_fuse_240",
            "k_scene_person_luma_240",
            "k_bbox_tile_stats_240",
            "k_bbox_ccl_30x40_w32",
            "k_bbox_cdf_and_root_240",
            "k_foot_cloud_pca_240",
        ):
            self.fns[name] = int(self.shim.cu_module_get_function(self.mod, name))

        # Shared 240x320 VRAM frame slab + GPU Depth Frontend + BBox/PCA buffers (5 MB arena):
        self.frame_arena = ZeroCopyGpuArena(self.shim, 5 * 1024 * 1024)
        self._frame_slab_bytes = 307200 * 3 + 230400
        self.d_frame_slab = self.frame_arena.alloc((self._frame_slab_bytes,), np.uint8)
        self.h_frame_slab = PinnedHostBuffer(self.shim, (self._frame_slab_bytes,), np.uint8)
        base_d = self.d_frame_slab.ptr
        buf_h = self.h_frame_slab.arr
        self.d_dm = ChronoArenaSlice(ptr=base_d + 0, shape=(240, 320), dtype=np.dtype(np.float32), nbytes=307200)
        self.d_fg = ChronoArenaSlice(ptr=base_d + 307200, shape=(240, 320), dtype=np.dtype(np.float32), nbytes=307200)
        self.d_rv = ChronoArenaSlice(ptr=base_d + 614400, shape=(240, 320), dtype=np.dtype(np.float32), nbytes=307200)
        self.d_rgb = ChronoArenaSlice(ptr=base_d + 921600, shape=(240, 320, 3), dtype=np.dtype(np.uint8), nbytes=230400)
        self.h_dm_arr = buf_h[0:307200].view(np.float32).reshape(240, 320)
        self.h_fg_arr = buf_h[307200:614400].view(np.float32).reshape(240, 320)
        self.h_rv_arr = buf_h[614400:921600].view(np.float32).reshape(240, 320)
        self.h_rgb_arr = buf_h[921600:1152000].reshape(240, 320, 3)

        # GPU Depth Frontend zero-copy mapped buffers (0 H2D for raw/fg_prior/flags, 0 D2H for luma!)
        self.h_df_in_slab = MappedHostBuffer(
            self.shim, (307200 * 2 + 256,), np.uint8, backend=self.backend, device_id=self.device_id,
        )
        self.d_df_in_slab = None if self.h_df_in_slab.mapped else self.frame_arena.alloc((307200 * 2 + 256,), np.uint8)
        df_d = self.h_df_in_slab.dev_ptr if self.h_df_in_slab.mapped else self.d_df_in_slab.ptr
        df_h = self.h_df_in_slab.arr
        # Place flags right after raw depth so fallback H2D skips 307 KB fg_prior when has_prior=0!
        self.d_df_raw = ChronoArenaSlice(ptr=df_d + 0, shape=(240, 320), dtype=np.dtype(np.float32), nbytes=307200)
        self.d_df_flags = ChronoArenaSlice(ptr=df_d + 307200, shape=(4,), dtype=np.dtype(np.int32), nbytes=16)
        self.d_df_fg_prior = ChronoArenaSlice(ptr=df_d + 307264, shape=(240, 320), dtype=np.dtype(np.float32), nbytes=307200)
        self.h_df_raw_arr = df_h[0:307200].view(np.float32).reshape(240, 320)
        self.h_df_flags_arr = df_h[307200:307216].view(np.int32)
        self.h_df_fg_prior_arr = df_h[307264:614464].view(np.float32).reshape(240, 320)
        self.d_df_tmp = self.frame_arena.alloc((240, 320), np.float32)
        self.d_df_bg = self.frame_arena.alloc((240, 320), np.float32)
        self.h_df_luma = MappedHostBuffer(self.shim, (4,), np.float32, backend=self.backend, device_id=self.device_id)
        self.d_df_luma = (
            ChronoArenaSlice(ptr=self.h_df_luma.dev_ptr, shape=(4,), dtype=np.dtype(np.float32), nbytes=16)
            if self.h_df_luma.mapped
            else self.frame_arena.alloc((4,), np.float32)
        )

        # GPU Person BBox + Root + GV Envelope & GPU Foot PCA zero-copy mapped slabs (~35 us & ~18 us!)
        self.d_bbox_work = self.frame_arena.alloc((96 * 1024,), np.uint8)
        self.h_bbox_in = MappedHostBuffer(self.shim, (24,), np.float32, backend=self.backend, device_id=self.device_id)
        self.h_bbox_out = MappedHostBuffer(self.shim, (24,), np.float32, backend=self.backend, device_id=self.device_id)
        self.d_bbox_in_ptr = self.h_bbox_in.dev_ptr if self.h_bbox_in.mapped else self.frame_arena.alloc((24,), np.float32).ptr
        self.d_bbox_out_ptr = self.h_bbox_out.dev_ptr if self.h_bbox_out.mapped else self.frame_arena.alloc((24,), np.float32).ptr
        self.h_pca_in = MappedHostBuffer(self.shim, (2, 20), np.float32, backend=self.backend, device_id=self.device_id)
        self.h_pca_out = MappedHostBuffer(self.shim, (2, 12), np.float32, backend=self.backend, device_id=self.device_id)
        self.d_pca_in_ptr = self.h_pca_in.dev_ptr if self.h_pca_in.mapped else self.frame_arena.alloc((2, 20), np.float32).ptr
        self.d_pca_out_ptr = self.h_pca_out.dev_ptr if self.h_pca_out.mapped else self.frame_arena.alloc((2, 12), np.float32).ptr
        self._graph_bbox_root: int = 0
        self._graph_foot_pca: int = 0

        self.last_person_luma: float = 0.50
        self.last_bg_luma: float = 0.50
        self._df_bg_init: bool = False
        self._graph_depth_frontend: int = 0
        self._graph_depth_frontend_vram: int = 0
        self._init_depth_frontend_graph()
        self._init_bbox_and_pca_graphs()

        self._last_frame_sig: tuple[int, int, int, int] | None = None
        self._last_frame_sig_240: tuple[int, int, int, int] | None = None
        self._last_has_rv: bool = False
        self._last_has_rgb: bool = False
        self._last_rgb_obj_id: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

        # Mark Chrono HIP active on this device so DirectML never collides on the same GPU!
        try:
            from gpu_autotune import mark_chrono_hip_active
            if self.backend == "rocm":
                mark_chrono_hip_active(self.device_id)
        except Exception:
            pass

    def _load_chrono_lib(self, name: str, factory: Any, **kwargs: Any) -> Any:
        """Create a ChronoLogic library on the shared stream; on failure record the reason and return None."""
        lib = None
        try:
            lib = factory(device_id=self.device_id, **kwargs)
            lib.set_stream(self.stream)
            return lib
        except Exception as exc:
            if lib is not None:
                lib.close()
            self.chrono_lib_errors[name] = str(exc)
            print(
                f"[!] [Kononect] {factory.__name__} did not load on {self.device_name} ({self.arch_name}); "
                f"its engines fall back to ONNX Runtime: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return None

    def require_chrono_libs(self, *names: str) -> None:
        """Raise with the recorded reason if an engine needs a library that did not load."""
        for name in names:
            if name in self.chrono_lib_errors:
                raise RuntimeError(f"ChronoLogic {name} is not available: {self.chrono_lib_errors[name]}")

    def _release_partial(self) -> None:
        """Free what a failed `__init__` created, so that retries do not pile up contexts and streams."""
        have = self.__dict__
        self.ensure_device_current()
        steps = [lib.close for lib in (have.get("blas"), have.get("mlops")) if lib is not None]
        steps += [v.free for v in have.values() if isinstance(v, (ZeroCopyGpuArena, PinnedHostBuffer, MappedHostBuffer))]
        if have.get("mod"):
            steps.append(lambda: self.shim.cu_module_unload(self.mod))
        if have.get("stream"):
            steps.append(lambda: self.shim.cu_stream_destroy(self.stream))
        if have.get("_cu_ctx") and have.get("backend") == "cuda":
            steps.append(lambda: self.shim.cu_ctx_destroy(self._cu_ctx))
        for step in steps:
            try:
                step()
            except Exception:
                pass

    def ensure_device_current(self) -> None:
        """Bind calling thread to this context's exact HIP device / CUDA context (safe across dGPU + iGPU!)."""
        try:
            if self.backend == "cuda":
                # `self._cu_ctx` is a ChronoDropInShim opaque handle (NOT a raw nvcuda CUcontext pointer!).
                # Never pass it to raw `nvcuda.cuCtxSetCurrent` (causes CUDA_ERROR_UNKNOWN=999).
                if hasattr(self.shim, "cu_ctx_set_current") and self._cu_ctx:
                    self.shim.cu_ctx_set_current(self._cu_ctx)
            else:
                from kinect_chrono_gpu import _HipRuntime

                _HipRuntime.get(self.device_id).activate()
        except Exception:
            pass

    def _init_depth_frontend_graph(self) -> None:
        """Capture 7-kernel GPU Depth Frontend + Scene/Person Luma graph (~0.19 ms GPU, 0 B copy into v20.3 & Foot6DoF!)."""
        grid = ((240 * 320 + 255) // 256, 1, 1)
        blk = (256, 1, 1)
        def _record(readback_dm_fg: bool) -> None:
            self.launch("k_depth_prefilter_240", grid, blk,
                        [c_uint64(self.d_df_raw.ptr), c_uint64(self.d_dm.ptr), c_uint64(self.d_rv.ptr)])
            self.launch("k_depth_holefill_step_240", grid, blk,
                        [c_uint64(self.d_dm.ptr), c_uint64(self.d_rv.ptr), c_uint64(self.d_df_tmp.ptr), c_int(1)])
            self.launch("k_depth_holefill_step_240", grid, blk,
                        [c_uint64(self.d_df_tmp.ptr), c_uint64(self.d_rv.ptr), c_uint64(self.d_dm.ptr), c_int(2)])
            self.launch("k_depth_holefill_step_240", grid, blk,
                        [c_uint64(self.d_dm.ptr), c_uint64(self.d_rv.ptr), c_uint64(self.d_df_tmp.ptr), c_int(4)])
            self.launch("k_depth_holefill_step_240", grid, blk,
                        [c_uint64(self.d_df_tmp.ptr), c_uint64(self.d_rv.ptr), c_uint64(self.d_dm.ptr), c_int(8)])
            self.launch("k_bg_fg_fuse_240", grid, blk,
                        [c_uint64(self.d_dm.ptr), c_uint64(self.d_df_fg_prior.ptr),
                         c_uint64(self.d_df_bg.ptr), c_uint64(self.d_fg.ptr), c_uint64(self.d_df_flags.ptr)])
            self.launch("k_scene_person_luma_240", (1, 1, 1), (256, 1, 1),
                        [c_uint64(self.d_rgb.ptr), c_uint64(self.d_fg.ptr),
                         c_uint64(self.d_df_flags.ptr), c_uint64(self.d_df_luma.ptr)])
            if readback_dm_fg:
                self.shim.cu_memcpy_dtoh_async(self.h_frame_slab.ptr, self.d_frame_slab.ptr, 614400, self.stream)
            if not self.h_df_luma.mapped:
                self.shim.cu_memcpy_dtoh_async(self.h_df_luma.ptr, self.d_df_luma.ptr, 8, self.stream)
        self.reset_gpu_depth_bg()
        _record(True)
        self.shim.cu_stream_synchronize(self.stream)
        self.reset_gpu_depth_bg()
        self.shim.cu_stream_begin_capture(self.stream, 0)
        _record(True)
        g = self.shim.cu_stream_end_capture(self.stream)
        self._graph_depth_frontend = self.shim.cu_graph_instantiate(g)
        self.shim.cu_graph_destroy(g)

        self.shim.cu_stream_begin_capture(self.stream, 0)
        _record(False)
        gv = self.shim.cu_stream_end_capture(self.stream)
        self._graph_depth_frontend_vram = self.shim.cu_graph_instantiate(gv)
        self.shim.cu_graph_destroy(gv)

    def _init_bbox_and_pca_graphs(self) -> None:
        def _rec_bbox() -> None:
            if not self.h_bbox_in.mapped:
                self.shim.cu_memcpy_htod_async(self.d_bbox_in_ptr, self.h_bbox_in.ptr, 96, self.stream)
            self.launch("k_bbox_tile_stats_240", (40, 30, 1), (16, 1, 1),
                        [c_uint64(self.d_dm.ptr), c_uint64(self.d_fg.ptr),
                         c_uint64(self.d_bbox_in_ptr), c_uint64(self.d_bbox_work.ptr)])
            self.launch("k_bbox_ccl_30x40_w32", (1, 1, 1), (256, 1, 1),
                        [c_uint64(self.d_bbox_in_ptr), c_uint64(self.d_bbox_work.ptr)])
            self.launch("k_bbox_cdf_and_root_240", (1, 1, 1), (256, 1, 1),
                        [c_uint64(self.d_dm.ptr), c_uint64(self.d_fg.ptr),
                         c_uint64(self.d_bbox_in_ptr), c_uint64(self.d_bbox_work.ptr), c_uint64(self.d_bbox_out_ptr)])
            if not self.h_bbox_out.mapped:
                self.shim.cu_memcpy_dtoh_async(self.h_bbox_out.ptr, self.d_bbox_out_ptr, 96, self.stream)

        def _rec_pca() -> None:
            if not self.h_pca_in.mapped:
                self.shim.cu_memcpy_htod_async(self.d_pca_in_ptr, self.h_pca_in.ptr, 160, self.stream)
            self.launch("k_foot_cloud_pca_240", (2, 1, 1), (256, 1, 1),
                        [c_uint64(self.d_dm.ptr), c_uint64(self.d_fg.ptr),
                         c_uint64(self.d_pca_in_ptr), c_uint64(self.d_pca_out_ptr)])
            if not self.h_pca_out.mapped:
                self.shim.cu_memcpy_dtoh_async(self.h_pca_out.ptr, self.d_pca_out_ptr, 96, self.stream)

        self.h_bbox_in.arr.fill(0.0)
        self.h_bbox_in.arr[9] = 264.6; self.h_bbox_in.arr[10] = 262.8
        self.h_bbox_in.arr[11] = 164.5; self.h_bbox_in.arr[12] = 118.0
        self.h_pca_in.arr.fill(0.0)
        _rec_bbox(); _rec_pca()
        self.shim.cu_stream_synchronize(self.stream)

        self.shim.cu_stream_begin_capture(self.stream, 0)
        _rec_bbox()
        gb = self.shim.cu_stream_end_capture(self.stream)
        self._graph_bbox_root = self.shim.cu_graph_instantiate(gb)
        self.shim.cu_graph_destroy(gb)

        self.shim.cu_stream_begin_capture(self.stream, 0)
        _rec_pca()
        gp = self.shim.cu_stream_end_capture(self.stream)
        self._graph_foot_pca = self.shim.cu_graph_instantiate(gp)
        self.shim.cu_graph_destroy(gp)

    def run_gpu_bbox_and_root(
        self,
        dm: np.ndarray,
        fg: np.ndarray,
        *,
        prev_cxcy: tuple[float, float] | None,
        ng: np.ndarray,
        dfl: float,
        fl_conf: float,
        prev_on_floor: bool,
        fx_240: float,
        fy_240: float,
        cx_240: float,
        cy_240: float,
        R_gv: np.ndarray,
        is_prog_square: bool = True,
        aspect: float = 1.0,
        frame_sig: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray | None:
        """100% GPU-resident person bbox + CCL + 3D root + GV envelope (~35 us vs 2.05 ms CPU!)."""
        with self.lock:
            self.upload_frame_if_needed(dm, fg, None, None, frame_sig=frame_sig)
            bi = self.h_bbox_in.arr
            if prev_cxcy is not None:
                bi[0] = float(prev_cxcy[0]); bi[1] = float(prev_cxcy[1]); bi[2] = 1.0
            else:
                bi[0] = 0.0; bi[1] = 0.0; bi[2] = 0.0
            bi[3] = float(ng[0]); bi[4] = float(ng[1]); bi[5] = float(ng[2])
            bi[6] = float(dfl); bi[7] = float(fl_conf)
            bi[8] = 1.0 if prev_on_floor else 0.0
            bi[9] = float(fx_240); bi[10] = float(fy_240); bi[11] = float(cx_240); bi[12] = float(cy_240)
            bi[13:22] = R_gv.reshape(9)
            bi[22] = 1.0 if is_prog_square else 0.0
            bi[23] = float(aspect)
            self.shim.cu_graph_launch(self._graph_bbox_root, self.stream)
            self.shim.cu_stream_synchronize(self.stream)
            bo = self.h_bbox_out.arr
            if float(bo[0]) < 0.5:
                return None
            return bo.copy()

    def run_gpu_foot_cloud_pca_pair(
        self,
        dm: np.ndarray,
        fg: np.ndarray,
        ankles_lr: tuple[np.ndarray, np.ndarray],
        u_shin_lr: tuple[np.ndarray, np.ndarray],
        e_fl_lr: tuple[np.ndarray, np.ndarray],
        fy_fl: float,
        fx_240: float,
        fy_240: float,
        cx_240: float,
        cy_240: float,
        *,
        frame_sig: tuple[int, int, int, int] | None = None,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None, float]]:
        """100% GPU-resident unbiased 3D covariance PCA for BOTH feet in parallel (~18 us vs 0.25-0.85 ms CPU!)."""
        with self.lock:
            self.upload_frame_if_needed(dm, fg, None, None, frame_sig=frame_sig)
            pi = self.h_pca_in.arr
            for si in range(2):
                a = ankles_lr[si]; o = ankles_lr[1 - si]; u = u_shin_lr[si]; e = e_fl_lr[si]
                pi[si, 0] = float(a[0]); pi[si, 1] = float(a[1]); pi[si, 2] = float(a[2])
                pi[si, 3] = float(o[0]); pi[si, 4] = float(o[1]); pi[si, 5] = float(o[2])
                pi[si, 6] = float(u[0]); pi[si, 7] = float(u[1]); pi[si, 8] = float(u[2])
                pi[si, 9] = float(e[0]); pi[si, 10] = float(e[1]); pi[si, 11] = float(e[2])
                pi[si, 12] = float(fy_fl); pi[si, 13] = float(fx_240); pi[si, 14] = float(fy_240)
                pi[si, 15] = float(cx_240); pi[si, 16] = float(cy_240)
                pi[si, 17] = 1.0 if (0.45 <= float(a[2]) <= 4.30) else 0.0
            self.shim.cu_graph_launch(self._graph_foot_pca, self.stream)
            self.shim.cu_stream_synchronize(self.stream)
            po = self.h_pca_out.arr
            out: list[tuple[np.ndarray | None, np.ndarray | None, float]] = []
            for si in range(2):
                if float(po[si, 0]) > 0.5:
                    fwd = po[si, 1:4].astype(np.float64).copy()
                    up = po[si, 5:8].astype(np.float64).copy() if float(po[si, 4]) > 0.5 else None
                    out.append((fwd, up, float(po[si, 8])))
                else:
                    out.append((None, None, 0.0))
            return out

    def reset_gpu_depth_bg(self) -> None:
        with self.lock:
            self.h_df_raw_arr.fill(0.0)
            self.shim.cu_memcpy_htod_async(self.d_df_bg.ptr, self.h_df_raw_arr.ctypes.data, 307200, self.stream)
            self.shim.cu_stream_synchronize(self.stream)
            self._df_bg_init = False

    def run_gpu_depth_frontend(
        self,
        depth_m: np.ndarray,
        rgb_bgr: np.ndarray | None = None,
        fg_prior: np.ndarray | None = None,
        *,
        copy_out: bool = True,
        vram_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run 100% GPU-resident 240x320 prefilter + hole-fill + BG/FG fusion (~0.30 ms!) and leave VRAM hot for v20.3 & Foot6DoF."""
        with self.lock:
            H, W = int(depth_m.shape[0]), int(depth_m.shape[1])
            if (H, W) == (240, 320):
                np.copyto(self.h_df_raw_arr, depth_m)
            elif (H, W) == (480, 640):
                _did_rs = False
                try:
                    from kononect.rust_backend import rs_subsample2x_f32_into
                    _did_rs = rs_subsample2x_f32_into(depth_m, self.h_df_raw_arr)
                except Exception:
                    pass
                if not _did_rs:
                    np.copyto(self.h_df_raw_arr, depth_m[::2, ::2])
            else:
                import cv2
                np.copyto(self.h_df_raw_arr, cv2.resize(depth_m.astype(np.float32, copy=False), (320, 240), interpolation=cv2.INTER_NEAREST))

            has_prior = fg_prior is not None and fg_prior.ndim == 2 and fg_prior.size > 0
            if has_prior:
                fh, fw = int(fg_prior.shape[0]), int(fg_prior.shape[1])
                if (fh, fw) == (120, 160) and fg_prior.dtype in (np.bool_, np.uint8):
                    _did_rs_up = False
                    try:
                        from kononect.rust_backend import rs_upsample2x_u8_to_f32_into
                        _did_rs_up = rs_upsample2x_u8_to_f32_into(fg_prior, self.h_df_fg_prior_arr)
                    except Exception:
                        pass
                    if not _did_rs_up:
                        import cv2
                        np.copyto(self.h_df_fg_prior_arr, cv2.resize(fg_prior.astype(np.float32), (320, 240), interpolation=cv2.INTER_NEAREST))
                elif (fh, fw) == (240, 320):
                    np.copyto(self.h_df_fg_prior_arr, fg_prior)
                elif (fh, fw) == (480, 640):
                    _did_rs = False
                    try:
                        from kononect.rust_backend import rs_subsample2x_f32_into
                        _did_rs = rs_subsample2x_f32_into(fg_prior, self.h_df_fg_prior_arr)
                    except Exception:
                        pass
                    if not _did_rs:
                        np.copyto(self.h_df_fg_prior_arr, fg_prior[::2, ::2])
                else:
                    import cv2
                    np.copyto(self.h_df_fg_prior_arr, cv2.resize(fg_prior.astype(np.float32, copy=False), (320, 240), interpolation=cv2.INTER_LINEAR))

            has_rgb = rgb_bgr is not None and rgb_bgr.ndim == 3 and rgb_bgr.shape[2] == 3 and rgb_bgr.size > 0
            self.h_df_flags_arr[0] = 1 if has_prior else 0
            self.h_df_flags_arr[1] = 1 if self._df_bg_init else 0
            self.h_df_flags_arr[2] = 1 if has_rgb else 0
            if not self.h_df_in_slab.mapped:
                up_bytes = 614464 if has_prior else 307216
                self.shim.cu_memcpy_htod_async(self.d_df_in_slab.ptr, self.h_df_in_slab.ptr, up_bytes, self.stream)

            if has_rgb:
                if rgb_bgr.shape[:2] == (240, 320):
                    np.copyto(self.h_rgb_arr, rgb_bgr)
                elif rgb_bgr.shape[:2] == (480, 640):
                    _did_rs = False
                    try:
                        from kononect.rust_backend import rs_subsample2x_bgr_into
                        _did_rs = rs_subsample2x_bgr_into(rgb_bgr, self.h_rgb_arr)
                    except Exception:
                        pass
                    if not _did_rs:
                        np.copyto(self.h_rgb_arr, rgb_bgr[::2, ::2])
                else:
                    import cv2
                    np.copyto(self.h_rgb_arr, cv2.resize(rgb_bgr, (320, 240), interpolation=cv2.INTER_AREA))
                self.shim.cu_memcpy_htod_async(self.d_rgb.ptr, self.h_frame_slab.ptr + 921600, 230400, self.stream)

            self.shim.cu_graph_launch(
                self._graph_depth_frontend_vram if (vram_only and not copy_out) else self._graph_depth_frontend,
                self.stream,
            )
            self.shim.cu_stream_synchronize(self.stream)
            self._df_bg_init = True
            if has_rgb:
                self.last_person_luma = float(self.h_df_luma.arr[0])
                self.last_bg_luma = float(self.h_df_luma.arr[1])
            else:
                self.last_person_luma = 0.0
                self.last_bg_luma = 0.0

            dm_out = self.h_dm_arr.copy() if copy_out else self.h_dm_arr
            fg_out = self.h_fg_arr.copy() if copy_out else self.h_fg_arr
            # Stamp BOTH original-res (480x640) AND 240x320 signatures so v20.3 and Foot6DoF achieve
            # 100.0% VRAM cache hit (0 B host copy, 0 B PCIe re-upload!) even when 2x2 box-subsampled!
            if not (vram_only and not copy_out):
                self._last_frame_sig = compute_frame_sig(dm_out, fg_out, rgb_bgr if has_rgb else None)
                self._last_frame_sig_240 = compute_frame_sig(dm_out, fg_out, self.h_rgb_arr if has_rgb else None)
            else:
                self._last_frame_sig = None
                self._last_frame_sig_240 = None
            self._last_has_rv = True
            self._last_has_rgb = has_rgb
            self._last_rgb_obj_id = id(rgb_bgr) if has_rgb else 0
            return dm_out, fg_out

    def upload_frame_if_needed(
        self,
        dm: np.ndarray,
        fg: np.ndarray,
        rv: np.ndarray | None,
        rgb_bgr: np.ndarray | None,
        *,
        frame_sig: tuple[int, int, int, int] | None = None,
    ) -> tuple[bool, bool]:
        """Upload 240x320 frame in ONE single pinned H2D DMA; skip entirely (0 B!) if already resident in VRAM!"""
        has_rv = rv is not None and rv.shape == (240, 320)
        has_rgb = rgb_bgr is not None and rgb_bgr.ndim == 3 and rgb_bgr.shape[2] == 3 and rgb_bgr.size > 0
        # Fast O(1) zero-copy residency check: matches either exact pinned buffer view OR either stamped signature!
        _sig_hit = (
            frame_sig is not None
            and (frame_sig == self._last_frame_sig or frame_sig == self._last_frame_sig_240)
        )
        _ptr_hit = (
            (dm is self.h_dm_arr and fg is self.h_fg_arr)
            and ((not has_rgb) or (self._last_has_rgb and (id(rgb_bgr) == self._last_rgb_obj_id or _sig_hit)))
        )
        if _sig_hit or _ptr_hit:
            # If RGB/RV wasn't uploaded on the prior call (e.g. 0-lux -> lit), upload only if needed
            if (not has_rgb or self._last_has_rgb) and (not has_rv or self._last_has_rv):
                self._cache_hits += 1
                return (self._last_has_rv if rv is None else has_rv), has_rgb
        self._cache_misses += 1
        np.copyto(self.h_dm_arr, dm)
        np.copyto(self.h_fg_arr, fg)
        upload_end = 614400
        if has_rv:
            np.copyto(self.h_rv_arr, rv)
            upload_end = 921600
        if has_rgb:
            if rgb_bgr.shape[:2] == (240, 320):
                np.copyto(self.h_rgb_arr, rgb_bgr)
            elif rgb_bgr.shape[:2] == (480, 640):
                np.copyto(self.h_rgb_arr, rgb_bgr[::2, ::2])
            else:
                import cv2
                np.copyto(self.h_rgb_arr, cv2.resize(rgb_bgr, (320, 240), interpolation=cv2.INTER_AREA))
            upload_end = 1152000
        self.shim.cu_memcpy_htod_async(self.d_frame_slab.ptr, self.h_frame_slab.ptr, upload_end, self.stream)
        self._last_frame_sig = frame_sig
        self._last_frame_sig_240 = None
        self._last_has_rv = has_rv
        self._last_has_rgb = has_rgb
        self._last_rgb_obj_id = id(rgb_bgr) if has_rgb else 0
        return has_rv, has_rgb

    def launch(self, fn_name: str, grid: tuple[int, int, int], block: tuple[int, int, int], params: list[Any]) -> None:
        self.shim.cu_launch_kernel(self.fns[fn_name], grid, block, params, 0, self.stream)


# ============================================================================
# 2. CHRONO-BLAS + CUGRAPH 100% GPU-RESIDENT `Foot6DoF-ROI-v3` ENGINE
# ============================================================================

class ChronoFoot6DoFEngine:
    """100% GPU-Resident `Foot6DoF-ROI-v3` (`26 Convs + 6 Gemms + GPU ROI packing`) via ChronoBLAS + cuGraphLaunch!

    Every single Conv+Bias+SiLU and Conv+Bias+Residual+SiLU fuses into ONE `ChronoBLAS` kernel in NHWC layout,
    captured into a single-launch GPU Graph (`cuGraphLaunch`) reading directly from shared VRAM `(dm, fg, rv, rgb)`!
    """

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        device_id: int = 0,
        precision: str = "fp16_hybrid",
        fx_640: float = 529.2151,
        fy_640: float = 525.5639,
        cx_640: float = 328.9427,
        cy_640: float = 236.0,
    ) -> None:
        import onnx
        from onnx import numpy_helper

        self.onnx_path = Path(onnx_path)
        self.precision = str(precision).lower()
        self.ctx = ChronoGpuPoseContext.get(device_id)
        self.ctx.require_chrono_libs("blas")
        self.ctx.ensure_device_current()
        self.fx_240 = float(fx_640) * 0.5
        self.fy_240 = float(fy_640) * 0.5
        self.cx_240 = float(cx_640) * 0.5
        self.cy_240 = float(cy_640) * 0.5

        m = onnx.load(str(self.onnx_path))
        inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in m.graph.initializer}
        in_shape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
        self.in_channels = int(in_shape[1]) if len(in_shape) >= 2 and in_shape[1] > 0 else 11

        # Map ONNX node name -> (W, b)
        raw_w: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        for n in m.graph.node:
            if n.op_type in ("Conv", "Gemm"):
                w = inits[n.input[1]]
                b = inits[n.input[2]] if len(n.input) > 2 and n.input[2] in inits else None
                raw_w[n.name] = (w, b)

        # Allocate one contiguous VRAM arena for ALL weights + activations (~16 MB total!)
        self.arena = ZeroCopyGpuArena(self.ctx.shim, 24 * 1024 * 1024)
        self.weights: dict[str, tuple[Any, Any | None, bool]] = {}  # name -> (W_sl, b_sl, is_fp16)

        for name, (w, b) in raw_w.items():
            if w.ndim == 4:
                # [Cout, Cin, kh, kw] -> [Cout, kh*kw*Cin] (NHWC im2col order!)
                co, ci, kh, kw = w.shape
                w2d = np.ascontiguousarray(w.transpose(0, 2, 3, 1).reshape(co, kh * kw * ci), dtype=np.float32)
            else:
                co, kh, kw = w.shape[0], 1, 1
                w2d = np.ascontiguousarray(w, dtype=np.float32)
            # Hybrid FP16 v_dot2c_f32_f16 on large 3x3 Convs (K >= 360, Cout % 8 == 0) -> 1.4-1.75x faster, <0.3mm err!
            use_f16 = (
                (
                    self.precision == "fp16"
                    or (self.precision == "fp16_hybrid" and kh == 3 and kw == 3 and w2d.shape[1] >= 360 and (co % 8 == 0))
                )
                and (w2d.shape[1] % 2 == 0)
                and (w2d.shape[0] % 2 == 0)
                and (not name.startswith("/meta_enc"))
                and (not name.startswith("/film"))
                and (not name.startswith("/head"))
            )
            if use_f16:
                w_u16 = np.ascontiguousarray(np.clip(w2d, -65504.0, 65504.0).astype(np.float16)).view(np.uint16)
                w_sl = self.arena.upload_array(w_u16, np.uint16)
            else:
                w_sl = self.arena.upload_array(w2d, np.float32)
            b_sl = self.arena.upload_array(b, np.float32) if b is not None else None
            self.weights[name] = (w_sl, b_sl, use_f16)

        # Pre-allocate ALL intermediate activation buffers in the SAME VRAM arena!
        self.d_roi_nchw = self.arena.alloc((2, self.in_channels, 64, 64), np.float32)
        self.d_roi_nhwc = self.arena.alloc((2, 64, 64, self.in_channels), np.float32)
        # ONE contiguous 192-byte slab for (params[24], meta[24]) -> 1 H2D DMA instead of 2!
        self.d_pm_slab = self.arena.alloc((48,), np.float32)
        self.d_params = ChronoArenaSlice(ptr=self.d_pm_slab.ptr, shape=(2, 12), dtype=np.dtype(np.float32), nbytes=96)
        self.d_meta = ChronoArenaSlice(ptr=self.d_pm_slab.ptr + 96, shape=(2, 12), dtype=np.dtype(np.float32), nbytes=96)
        self.d_valid_cnt = self.arena.alloc((2,), np.int32)

        # Max im2col scratch: 2 * 32 * 32 * (9 * 40) = 737,280 floats (2.95 MB)
        self.d_col_f32 = self.arena.alloc((2 * 32 * 32 * 360,), np.float32)
        self.d_col_f16 = self.arena.alloc((2 * 32 * 32 * 360,), np.uint16)
        self.d_sub2 = self.arena.alloc((2 * 16 * 16 * 120,), np.float32)

        self.d_f2_a = self.arena.alloc((2 * 32 * 32, 40), np.float32)
        self.d_f2_b = self.arena.alloc((2 * 32 * 32, 40), np.float32)
        self.d_f2 = self.arena.alloc((2 * 32 * 32, 40), np.float32)

        self.d_f4_skip = self.arena.alloc((2 * 16 * 16, 80), np.float32)
        self.d_f4_a = self.arena.alloc((2 * 16 * 16, 80), np.float32)
        self.d_f4_b = self.arena.alloc((2 * 16 * 16, 80), np.float32)
        self.d_f4 = self.arena.alloc((2 * 16 * 16, 80), np.float32)

        self.d_f8_skip = self.arena.alloc((2 * 8 * 8, 120), np.float32)
        self.d_f8_a = self.arena.alloc((2 * 8 * 8, 120), np.float32)
        self.d_f8_b = self.arena.alloc((2 * 8 * 8, 120), np.float32)
        self.d_f8 = self.arena.alloc((2 * 8 * 8, 120), np.float32)

        self.d_f16_skip = self.arena.alloc((2 * 4 * 4, 160), np.float32)
        self.d_f16_a = self.arena.alloc((2 * 4 * 4, 160), np.float32)
        self.d_f16_b = self.arena.alloc((2 * 4 * 4, 160), np.float32)
        self.d_f16 = self.arena.alloc((2 * 4 * 4, 160), np.float32)

        self.d_lat16 = self.arena.alloc((2 * 4 * 4, 80), np.float32)
        self.d_lat8 = self.arena.alloc((2 * 8 * 8, 80), np.float32)
        self.d_p8_in = self.arena.alloc((2 * 8 * 8, 80), np.float32)
        self.d_p8_a = self.arena.alloc((2 * 8 * 8, 80), np.float32)
        self.d_p8 = self.arena.alloc((2 * 8 * 8, 80), np.float32)

        self.d_p4_in = self.arena.alloc((2 * 16 * 16, 80), np.float32)
        self.d_p4_a = self.arena.alloc((2 * 16 * 16, 80), np.float32)
        self.d_p4 = self.arena.alloc((2 * 16 * 16, 80), np.float32)
        self.d_p4_m = self.arena.alloc((2 * 16 * 16, 80), np.float32)

        self.d_m0 = self.arena.alloc((2, 80), np.float32)
        self.d_memb = self.arena.alloc((2, 80), np.float32)
        self.d_film = self.arena.alloc((2, 160), np.float32)

        self.d_kpt_attn = self.arena.alloc((2 * 16 * 16, 4), np.float32)
        self.d_kpt_off = self.arena.alloc((2 * 16 * 16, 12), np.float32)
        self.d_kpts_a2j = self.arena.alloc((2, 4, 3), np.float32)
        self.d_feat_g = self.arena.alloc((2, 320), np.float32)
        self.d_h0 = self.arena.alloc((2, 160), np.float32)
        self.d_h1 = self.arena.alloc((2, 80), np.float32)
        self.d_ho = self.arena.alloc((2, 19), np.float32)
        self.d_out20 = self.arena.alloc((2, 20), np.float32)

        # Tiny zero-copy mapped host+device staging buffers (0 H2D / 0 D2H memcpy for 192 B params+meta & 160 B out!)
        self.h_pm_slab = MappedHostBuffer(
            self.ctx.shim, (48,), np.float32, backend=self.ctx.backend, device_id=self.ctx.device_id,
        )
        self.h_params_arr = self.h_pm_slab.arr[0:24].reshape(2, 12)
        self.h_meta_arr = self.h_pm_slab.arr[24:48].reshape(2, 12)
        if self.h_pm_slab.mapped:
            self.d_params = ChronoArenaSlice(ptr=self.h_pm_slab.dev_ptr, shape=(2, 12), dtype=np.dtype(np.float32), nbytes=96)
            self.d_meta = ChronoArenaSlice(ptr=self.h_pm_slab.dev_ptr + 96, shape=(2, 12), dtype=np.dtype(np.float32), nbytes=96)
        self.h_out20 = MappedHostBuffer(
            self.ctx.shim, (2, 20), np.float32, backend=self.ctx.backend, device_id=self.ctx.device_id,
        )
        if self.h_out20.mapped:
            self.d_out20 = ChronoArenaSlice(ptr=self.h_out20.dev_ptr, shape=(2, 20), dtype=np.dtype(np.float32), nbytes=160)
        self.h_roi_nchw = PinnedHostBuffer(self.ctx.shim, (2, self.in_channels, 64, 64), np.float32)

        self._graph_exec_vram: int = 0
        self._graph_exec_nchw: int = 0
        self._capture_graphs()

    def close(self) -> None:
        c = getattr(self, "ctx", None)
        if c is not None:
            for attr in ("_graph_exec_vram", "_graph_exec_nchw"):
                g = getattr(self, attr, 0)
                if g:
                    try:
                        c.shim.cu_graph_exec_destroy(g)
                    except Exception:
                        pass
                    setattr(self, attr, 0)
        for attr in ("h_pm_slab", "h_out20", "h_roi_nchw"):
            buf = getattr(self, attr, None)
            if buf is not None:
                buf.free()
        ar = getattr(self, "arena", None)
        if ar is not None:
            ar.free()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _conv3x3(
        self,
        node_name: str,
        x_sl: Any,
        H_in: int, W_in: int, C_in: int,
        H_out: int, W_out: int, stride: int,
        out_sl: Any,
        *,
        act: str = "silu",
        residual: Any = None,
    ) -> None:
        w_sl, b_sl, use_f16 = self.weights[node_name]
        M = 2 * H_out * W_out
        K = 9 * C_in
        grid = (W_out, H_out, 2)
        blk = (128, 1, 1) if (C_in % 4 == 0 and (9 * (C_in // 4)) <= 128) else (256, 1, 1)
        if use_f16:
            self.ctx.launch(
                "k_im2col_nhwc_3x3_f16", grid, blk,
                [c_uint64(x_sl.ptr), c_uint64(self.d_col_f16.ptr),
                 c_int(2), c_int(H_in), c_int(W_in), c_int(C_in), c_int(H_out), c_int(W_out), c_int(stride)],
            )
            col_view = ChronoArenaSlice(ptr=self.d_col_f16.ptr, shape=(M, K), dtype=np.dtype(np.uint16), nbytes=M * K * 2)
            sk = 4 if K >= 360 else 0
            self.ctx.blas.gemm_tc(
                col_view, w_sl, bias=b_sl, residual=residual, out=out_sl,
                dtype="fp16", out_dtype="f32", beta=(1.0 if residual is not None else 0.0),
                act=act, trans_b=True, split_k=sk, sync=False,
            )
        else:
            self.ctx.launch(
                "k_im2col_nhwc_3x3_f32", grid, blk,
                [c_uint64(x_sl.ptr), c_uint64(self.d_col_f32.ptr),
                 c_int(2), c_int(H_in), c_int(W_in), c_int(C_in), c_int(H_out), c_int(W_out), c_int(stride)],
            )
            col_view = ChronoArenaSlice(ptr=self.d_col_f32.ptr, shape=(M, K), dtype=np.dtype(np.float32), nbytes=M * K * 4)
            self.ctx.blas.gemm_f32(
                col_view, w_sl, bias=b_sl, residual=residual, out=out_sl,
                beta=(1.0 if residual is not None else 0.0),
                act=act, trans_b=True, sync=False,
            )

    def _conv1x1(
        self,
        node_name: str,
        x_sl: Any,
        H_in: int, W_in: int, C_in: int,
        stride: int,
        out_sl: Any,
        *,
        act: str = "linear",
    ) -> None:
        w_sl, b_sl, use_f16 = self.weights[node_name]
        if stride == 2:
            H_out, W_out = H_in // 2, W_in // 2
            tot = 2 * H_out * W_out * C_in
            self.ctx.launch(
                "k_subsample2x_nhwc_f32", ((tot + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(x_sl.ptr), c_uint64(self.d_sub2.ptr),
                 c_int(2), c_int(H_in), c_int(W_in), c_int(C_in), c_int(H_out), c_int(W_out)],
            )
            in_ptr = self.d_sub2.ptr
            M = 2 * H_out * W_out
        else:
            in_ptr = x_sl.ptr
            M = 2 * H_in * W_in
        if use_f16:
            tot = M * C_in
            self.ctx.launch(
                "k_f32_to_f16_vec", ((tot + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(in_ptr), c_uint64(self.d_col_f16.ptr), c_int(tot)],
            )
            in_view = ChronoArenaSlice(ptr=self.d_col_f16.ptr, shape=(M, C_in), dtype=np.dtype(np.uint16), nbytes=M * C_in * 2)
            self.ctx.blas.gemm_tc(in_view, w_sl, bias=b_sl, out=out_sl, dtype="fp16", out_dtype="f32", act=act, trans_b=True, sync=False)
        else:
            in_view = ChronoArenaSlice(ptr=in_ptr, shape=(M, C_in), dtype=np.dtype(np.float32), nbytes=M * C_in * 4)
            self.ctx.blas.gemm_f32(in_view, w_sl, bias=b_sl, out=out_sl, act=act, trans_b=True, sync=False)

    def _gemm(self, node_name: str, x_sl: Any, out_sl: Any, *, act: str = "linear") -> None:
        w_sl, b_sl, _ = self.weights[node_name]
        self.ctx.blas.gemm_f32(x_sl, w_sl, bias=b_sl, out=out_sl, act=act, trans_b=True, sync=False)

    def _record_body(self, from_vram: bool) -> None:
        c = self.ctx
        if from_vram:
            c.launch("k_zero_i32_2", (1, 1, 1), (32, 1, 1), [c_uint64(self.d_valid_cnt.ptr)])
            c.launch(
                "k_pack_foot_roi_nhwc", (2, 64, 1), (64, 1, 1),
                [c_uint64(c.d_dm.ptr), c_uint64(c.d_fg.ptr), c_uint64(c.d_rv.ptr), c_uint64(c.d_rgb.ptr),
                 c_uint64(self.d_params.ptr), c_uint64(self.d_roi_nhwc.ptr), c_uint64(self.d_valid_cnt.ptr),
                 c_float(self.fx_240), c_float(self.fy_240), c_float(self.cx_240), c_float(self.cy_240),
                 c_int(self.in_channels)],
            )
            valid_cnt_ptr = self.d_valid_cnt.ptr
        else:
            tot = 2 * self.in_channels * 64 * 64
            c.launch(
                "k_nchw_to_nhwc_f32", ((tot + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_roi_nchw.ptr), c_uint64(self.d_roi_nhwc.ptr),
                 c_int(2), c_int(self.in_channels), c_int(64), c_int(64)],
            )
            valid_cnt_ptr = 0

        # Stem (64x64 -> 32x32, C=40)
        self._conv3x3("/stem/stem.0/Conv", self.d_roi_nhwc, 64, 64, self.in_channels, 32, 32, 2, self.d_f2_a, act="silu")
        self._conv3x3("/stem/stem.3/c1/Conv", self.d_f2_a, 32, 32, 40, 32, 32, 1, self.d_f2_b, act="silu")
        self._conv3x3("/stem/stem.3/c2/Conv", self.d_f2_b, 32, 32, 40, 32, 32, 1, self.d_f2, act="silu", residual=self.d_f2_a)

        # s4 (32x32 -> 16x16, C=80)
        self._conv1x1("/s4/s4.0/skip/skip.0/Conv", self.d_f2, 32, 32, 40, 2, self.d_f4_skip)
        self._conv3x3("/s4/s4.0/c1/Conv", self.d_f2, 32, 32, 40, 16, 16, 2, self.d_f4_a, act="silu")
        self._conv3x3("/s4/s4.0/c2/Conv", self.d_f4_a, 16, 16, 80, 16, 16, 1, self.d_f4_b, act="silu", residual=self.d_f4_skip)
        self._conv3x3("/s4/s4.1/c1/Conv", self.d_f4_b, 16, 16, 80, 16, 16, 1, self.d_f4_a, act="silu")
        self._conv3x3("/s4/s4.1/c2/Conv", self.d_f4_a, 16, 16, 80, 16, 16, 1, self.d_f4, act="silu", residual=self.d_f4_b)

        # s8 (16x16 -> 8x8, C=120)
        self._conv1x1("/s8/s8.0/skip/skip.0/Conv", self.d_f4, 16, 16, 80, 2, self.d_f8_skip)
        self._conv3x3("/s8/s8.0/c1/Conv", self.d_f4, 16, 16, 80, 8, 8, 2, self.d_f8_a, act="silu")
        self._conv3x3("/s8/s8.0/c2/Conv", self.d_f8_a, 8, 8, 120, 8, 8, 1, self.d_f8_b, act="silu", residual=self.d_f8_skip)
        self._conv3x3("/s8/s8.1/c1/Conv", self.d_f8_b, 8, 8, 120, 8, 8, 1, self.d_f8_a, act="silu")
        self._conv3x3("/s8/s8.1/c2/Conv", self.d_f8_a, 8, 8, 120, 8, 8, 1, self.d_f8, act="silu", residual=self.d_f8_b)

        # s16 (8x8 -> 4x4, C=160)
        self._conv1x1("/s16/s16.0/skip/skip.0/Conv", self.d_f8, 8, 8, 120, 2, self.d_f16_skip)
        self._conv3x3("/s16/s16.0/c1/Conv", self.d_f8, 8, 8, 120, 4, 4, 2, self.d_f16_a, act="silu")
        self._conv3x3("/s16/s16.0/c2/Conv", self.d_f16_a, 4, 4, 160, 4, 4, 1, self.d_f16_b, act="silu", residual=self.d_f16_skip)
        self._conv3x3("/s16/s16.1/c1/Conv", self.d_f16_b, 4, 4, 160, 4, 4, 1, self.d_f16_a, act="silu")
        self._conv3x3("/s16/s16.1/c2/Conv", self.d_f16_a, 4, 4, 160, 4, 4, 1, self.d_f16, act="silu", residual=self.d_f16_b)

        # Meta MLP + FiLM
        self._gemm("/meta_enc/meta_enc.0/Gemm", self.d_meta, self.d_m0, act="silu")
        self._gemm("/meta_enc/meta_enc.2/Gemm", self.d_m0, self.d_memb, act="silu")
        self._gemm("/film/Gemm", self.d_memb, self.d_film, act="linear")

        # FPN: lat16 + lat8 -> upsample2x -> fpn8 -> upsample2x + f4 -> fpn4
        self._conv1x1("/lat16/Conv", self.d_f16, 4, 4, 160, 1, self.d_lat16)
        self._conv1x1("/lat8/Conv", self.d_f8, 8, 8, 120, 1, self.d_lat8)
        tot_p8 = 2 * 8 * 8 * 80
        c.launch(
            "k_upsample2x_bilinear_add_nhwc", ((tot_p8 + 255) // 256, 1, 1), (256, 1, 1),
            [c_uint64(self.d_lat16.ptr), c_uint64(self.d_lat8.ptr), c_uint64(self.d_p8_in.ptr),
             c_int(2), c_int(4), c_int(4), c_int(80)],
        )
        self._conv3x3("/fpn8/c1/Conv", self.d_p8_in, 8, 8, 80, 8, 8, 1, self.d_p8_a, act="silu")
        self._conv3x3("/fpn8/c2/Conv", self.d_p8_a, 8, 8, 80, 8, 8, 1, self.d_p8, act="silu", residual=self.d_p8_in)

        tot_p4 = 2 * 16 * 16 * 80
        c.launch(
            "k_upsample2x_bilinear_add_nhwc", ((tot_p4 + 255) // 256, 1, 1), (256, 1, 1),
            [c_uint64(self.d_p8.ptr), c_uint64(self.d_f4.ptr), c_uint64(self.d_p4_in.ptr),
             c_int(2), c_int(8), c_int(8), c_int(80)],
        )
        self._conv3x3("/fpn4/c1/Conv", self.d_p4_in, 16, 16, 80, 16, 16, 1, self.d_p4_a, act="silu")
        self._conv3x3("/fpn4/c2/Conv", self.d_p4_a, 16, 16, 80, 16, 16, 1, self.d_p4, act="silu", residual=self.d_p4_in)

        # FiLM modulation
        c.launch(
            "k_film_mod_nhwc", ((tot_p4 + 255) // 256, 1, 1), (256, 1, 1),
            [c_uint64(self.d_p4.ptr), c_uint64(self.d_film.ptr), c_uint64(self.d_p4_m.ptr),
             c_int(2), c_int(256), c_int(80)],
        )

        # A2J spatial attention + offset heads
        self._conv1x1("/kpt_attn/Conv", self.d_p4_m, 16, 16, 80, 1, self.d_kpt_attn)
        self._conv1x1("/kpt_off/Conv", self.d_p4_m, 16, 16, 80, 1, self.d_kpt_off)
        c.launch(
            "k_foot_a2j_and_pool", (2, 1, 1), (256, 1, 1),
            [c_uint64(self.d_roi_nhwc.ptr), c_uint64(self.d_kpt_attn.ptr), c_uint64(self.d_kpt_off.ptr),
             c_uint64(self.d_f16.ptr), c_uint64(self.d_p4_m.ptr), c_uint64(self.d_memb.ptr),
             c_uint64(self.d_kpts_a2j.ptr), c_uint64(self.d_feat_g.ptr), c_int(self.in_channels)],
        )

        # 3-layer Head MLP + Gram-Schmidt post-processing -> 160-byte out_20!
        self._gemm("/head/head.0/Gemm", self.d_feat_g, self.d_h0, act="silu")
        self._gemm("/head/head.3/Gemm", self.d_h0, self.d_h1, act="silu")
        self._gemm("/head/head.5/Gemm", self.d_h1, self.d_ho, act="linear")
        c.launch(
            "k_foot_head_post", (1, 1, 1), (32, 1, 1),
            [c_uint64(self.d_ho.ptr), c_uint64(self.d_kpts_a2j.ptr), c_uint64(self.d_meta.ptr),
             c_uint64(valid_cnt_ptr), c_uint64(self.d_out20.ptr)],
        )
        if from_vram:
            # Fuse 3D Foot Cloud PCA directly inside Foot6DoF's SINGLE GPU Graph (0 extra WDDM sync!)
            c.launch(
                "k_foot_cloud_pca_240", (2, 1, 1), (256, 1, 1),
                [c_uint64(c.d_dm.ptr), c_uint64(c.d_fg.ptr),
                 c_uint64(c.d_pca_in_ptr), c_uint64(c.d_pca_out_ptr)],
            )
            if not c.h_pca_out.mapped:
                c.shim.cu_memcpy_dtoh_async(c.h_pca_out.ptr, c.d_pca_out_ptr, 96, c.stream)
        if not self.h_out20.mapped:
            c.shim.cu_memcpy_dtoh_async(self.h_out20.ptr, self.d_out20.ptr, self.h_out20.nbytes, c.stream)

    def _capture_graphs(self) -> None:
        c = self.ctx
        with c.lock:
            # Warmup once eagerly so ChronoBLAS populates its internal dispatch cache before graph capture!
            self._record_body(from_vram=True)
            c.shim.cu_stream_synchronize(c.stream)

            # Capture zero-copy VRAM-resident graph
            c.shim.cu_stream_begin_capture(c.stream, 0)
            self._record_body(from_vram=True)
            g_vram = c.shim.cu_stream_end_capture(c.stream)
            self._graph_exec_vram = c.shim.cu_graph_instantiate(g_vram)
            c.shim.cu_graph_destroy(g_vram)

            # Capture NCHW parity graph (for direct tensor verification vs ORT)
            c.shim.cu_stream_begin_capture(c.stream, 0)
            self._record_body(from_vram=False)
            g_nchw = c.shim.cu_stream_end_capture(c.stream)
            self._graph_exec_nchw = c.shim.cu_graph_instantiate(g_nchw)
            c.shim.cu_graph_destroy(g_nchw)

    def infer_from_nchw(
        self, roi_nchw: np.ndarray, meta_12: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Direct `[2, 11, 64, 64]` + `[2, 12]` inference (exact ORT parity verification entry point)."""
        c = self.ctx
        with c.lock:
            np.copyto(self.h_roi_nchw.arr, roi_nchw)
            np.copyto(self.h_meta_arr, meta_12)
            c.shim.cu_memcpy_htod_async(self.d_roi_nchw.ptr, self.h_roi_nchw.ptr, self.h_roi_nchw.nbytes, c.stream)
            c.shim.cu_memcpy_htod_async(self.d_pm_slab.ptr, self.h_pm_slab.ptr, self.h_pm_slab.nbytes, c.stream)
            c.shim.cu_graph_launch(self._graph_exec_nchw, c.stream)
            c.shim.cu_stream_synchronize(c.stream)
            o = self.h_out20.arr.copy()
        return o[:, 0:3], o[:, 3:6], o[:, 6:9], o[:, 9:18].reshape(2, 3, 3), o[:, 18]

    def infer_pair_gpu(
        self,
        dm: np.ndarray,
        fg: np.ndarray,
        raw_valid: np.ndarray | None,
        ankles_lr: tuple[np.ndarray, np.ndarray],
        meta_lr: np.ndarray,
        rgb_bgr: np.ndarray | None = None,
        *,
        frame_sig: tuple[int, int, int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[bool, bool]] | None:
        """100% GPU-resident Foot6DoF-ROI-v3 inference directly from 240x320 VRAM frame (0 host crop/warp!)."""
        params = self.h_params_arr
        params.fill(0.0)
        any_act = False
        act_flags = [False, False]
        for si in range(2):
            ank = ankles_lr[si]
            z_a = float(ank[2])
            if not (0.45 <= z_a <= 4.40):
                continue
            u_c = float(ank[0]) * self.fx_240 / z_a + self.cx_240
            v_c = -float(ank[1]) * self.fy_240 / z_a + self.cy_240
            hw = float(min(96.0, max(14.0, 0.32 * self.fx_240 / z_a)))
            hh = float(min(96.0, max(14.0, 0.32 * self.fy_240 / z_a)))
            if u_c < -0.5 * hw or u_c > 320.0 + 0.5 * hw or v_c < -0.5 * hh or v_c > 240.0 + 0.5 * hh:
                continue
            params[si, 0] = u_c - hw
            params[si, 1] = v_c - hh
            params[si, 2] = (2.0 * hw) / 64.0
            params[si, 3] = (2.0 * hh) / 64.0
            params[si, 4] = self.fx_240 * (64.0 / (2.0 * hw))
            params[si, 5] = self.fy_240 * (64.0 / (2.0 * hh))
            params[si, 6] = float(ank[0])
            params[si, 7] = float(ank[1])
            params[si, 8] = z_a
            params[si, 9] = 1.0
            any_act = True
            act_flags[si] = True
        if not any_act:
            return None

        c = self.ctx
        with c.lock:
            has_rv, has_rgb = c.upload_frame_if_needed(dm, fg, raw_valid, rgb_bgr, frame_sig=frame_sig)
            for si in range(2):
                params[si, 10] = 1.0 if has_rv else 0.0
                params[si, 11] = 1.0 if (has_rgb and self.in_channels >= 11) else 0.0
            np.copyto(self.h_meta_arr, meta_lr)
            # Populate fused GPU Foot Cloud PCA inputs from meta_lr (0 extra GPU launch/sync!)
            pi = c.h_pca_in.arr
            for si in range(2):
                a = ankles_lr[si]; o = ankles_lr[1 - si]; m = meta_lr[si]
                pi[si, 0] = float(a[0]); pi[si, 1] = float(a[1]); pi[si, 2] = float(a[2])
                pi[si, 3] = float(o[0]); pi[si, 4] = float(o[1]); pi[si, 5] = float(o[2])
                pi[si, 6] = float(m[0]); pi[si, 7] = float(m[1]); pi[si, 8] = float(m[2])
                pi[si, 9] = float(m[3]); pi[si, 10] = float(m[4]); pi[si, 11] = float(m[5])
                pi[si, 12] = float(a[1]) - float(m[6]) * 0.50
                pi[si, 13] = self.fx_240; pi[si, 14] = self.fy_240
                pi[si, 15] = self.cx_240; pi[si, 16] = self.cy_240
                pi[si, 17] = 1.0 if (0.45 <= float(a[2]) <= 4.30) else 0.0
            if not c.h_pca_in.mapped:
                c.shim.cu_memcpy_htod_async(c.d_pca_in_ptr, c.h_pca_in.ptr, 160, c.stream)
            if not self.h_pm_slab.mapped:
                c.shim.cu_memcpy_htod_async(self.d_pm_slab.ptr, self.h_pm_slab.ptr, self.h_pm_slab.nbytes, c.stream)
            c.shim.cu_graph_launch(self._graph_exec_vram, c.stream)
            c.shim.cu_stream_synchronize(c.stream)
            o = self.h_out20.arr.copy()
            self.last_gpu_pca_out = c.h_pca_out.arr.copy()

        valid_lr = (bool(act_flags[0] and o[0, 19] > 0.5), bool(act_flags[1] and o[1, 19] > 0.5))
        if not (valid_lr[0] or valid_lr[1]):
            return None
        return o[:, 0:3], o[:, 3:6], o[:, 6:9], o[:, 9:18].reshape(2, 3, 3), o[:, 18], valid_lr


__all__ = [
    "ChronoGpuPoseContext",
    "ChronoFoot6DoFEngine",
    "ZeroCopyGpuArena",
    "PinnedHostBuffer",
    "MappedHostBuffer",
    "chrono_gpu_pose_available",
    "compute_frame_sig",
]
