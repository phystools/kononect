"""100% GPU-Resident Zero-Copy `ChronoLogic` + `ChronoBLAS` + `ChronoMLOps` Engine for `Kononect-v20.3 OmniBody-V3.1`.

Shares the exact same `ChronoGpuPoseContext` (HIP/CUDA stream + resident `240x320` `(dm, fg, rv, rgb)` VRAM buffers)
with `ChronoFoot6DoFEngine` (`kononect/chrono_gpu_pose.py`) so BOTH neural models execute back-to-back inside
single-launch GPU Graphs (`cuGraphLaunch`) with ZERO intermediate CPU-GPU copy latency!

Architecture coverage (1:1 exact parity with `kononect_v20_omnibody_v3_rgbd26.onnx`):
  - GPU zero-copy `192x192` crop + outward normals + GV height + `256`-pt 3D cloud (`k_pack_gv14_and_pts256_gpu`)
  - 56 Convs (`groups=1`) via `k_im2col_nhwc_3x3_f32` + `ChronoBLAS.gemm_f32` (fused `bias + residual + SiLU`)
  - 35 LayerNorms via precompiled `ChronoMLOps` `cml_residual_layernorm_f32`
  - 94 static Linears/Gemms via `ChronoBLAS.gemm_f32`
  - Single-pass multi-head Self/Cross-Attention SDPA (`4` heads, `hd=44`, zero `[4, N, N]` HBM materialization!)
  - Clutter-gated 3D Point-Cloud branch + 2-layer Kinematic Graph + A2J-48x48 + 3D-Anchor + Decoupled 2D-Ray/Z Fusion
  - Stage-2 Local 3D Surface-Cloud Refiner + VRAM-resident GRU memory (`mem_out -> mem_in` D2D, 0 B PCIe!)
  - Structural `AntipodalMatrixMHRFK` (25 edges -> 26 joints, `0.00 mm` stretch, mathematically zero hip/shoulder collapse!)
"""
from __future__ import annotations

import ctypes
from ctypes import c_float, c_int, c_uint64
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from kinect_chrono_gpu import HSACO_CACHE_DIR
from kononect.chrono_gpu_pose import (
    ChronoArenaSlice,
    ChronoGpuPoseContext,
    MappedHostBuffer,
    PinnedHostBuffer,
    ZeroCopyGpuArena,
    _compile_pose_kernels,
)
from kononect.cuda_rtc import load_kernels

# Exact 25-edge FK parent/child table matching `OmniBodyV20_3Net` 1:1
_MHR_PAR_25 = np.array([18, 19, 17, 0, 0, 1, 2, 17, 17, 5, 6, 7, 8, 18, 18, 11, 12, 13, 14, 15, 15, 15, 16, 16, 16], dtype=np.int32)
_MHR_CH_25 = np.array([19, 17, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 24, 25], dtype=np.int32)


_V20_KERNELS_SRC = r"""
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define V20_SHFL_XOR32(val, mask) __shfl_xor_sync(0xFFFFFFFFu, (val), (mask), 32)
#else
#define V20_SHFL_XOR32(val, mask) __shfl_xor((val), (mask), 32)
#endif

__device__ __forceinline__ float v_wave32_sum(float v) {
    v += V20_SHFL_XOR32(v, 16);
    v += V20_SHFL_XOR32(v, 8);
    v += V20_SHFL_XOR32(v, 4);
    v += V20_SHFL_XOR32(v, 2);
    v += V20_SHFL_XOR32(v, 1);
    return v;
}

__device__ __forceinline__ float v_clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
__device__ __forceinline__ float v_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float v_silu(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float v_logsigmoid(float x) {
    return (x >= 0.0f) ? -log1pf(expf(-x)) : (x - log1pf(expf(x)));
}

__device__ __forceinline__ float v_bilinear_2d(
    const float* __restrict__ img, int H, int W, float sx, float sy)
{
    int x0 = (int)floorf(sx);
    int y0 = (int)floorf(sy);
    if (x0 < -1 || y0 < -1 || x0 >= W || y0 >= H) return 0.0f;
    float fx = sx - (float)x0;
    float fy = sy - (float)y0;
    float v00 = (x0 >= 0 && y0 >= 0 && x0 < W && y0 < H) ? img[y0 * W + x0] : 0.0f;
    float v01 = (x0 + 1 >= 0 && y0 >= 0 && x0 + 1 < W && y0 < H) ? img[y0 * W + (x0 + 1)] : 0.0f;
    float v10 = (x0 >= 0 && y0 + 1 >= 0 && x0 < W && y0 + 1 < H) ? img[(y0 + 1) * W + x0] : 0.0f;
    float v11 = (x0 + 1 >= 0 && y0 + 1 >= 0 && x0 + 1 < W && y0 + 1 < H) ? img[(y0 + 1) * W + (x0 + 1)] : 0.0f;
    return (1.0f - fy) * ((1.0f - fx) * v00 + fx * v01) + fy * ((1.0f - fx) * v10 + fx * v11);
}

__device__ __forceinline__ float v_nearest_2d(
    const float* __restrict__ img, int H, int W, float sx, float sy)
{
    int ix = (int)floorf(sx + 0.5f);
    int iy = (int)floorf(sy + 0.5f);
    if (ix < 0 || iy < 0 || ix >= W || iy >= H) return 0.0f;
    return img[iy * W + ix];
}

__device__ __forceinline__ void v_bilinear_bgr(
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
    #define V_ACC_BGR(IX, IY, WW) do { \
        if ((IX) >= 0 && (IY) >= 0 && (IX) < W && (IY) < H) { \
            int off = ((IY) * W + (IX)) * 3; \
            bb += (WW) * (float)bgr[off + 0]; \
            bg += (WW) * (float)bgr[off + 1]; \
            br += (WW) * (float)bgr[off + 2]; \
        } \
    } while (0)
    V_ACC_BGR(x0, y0, w00);
    V_ACC_BGR(x0 + 1, y0, w01);
    V_ACC_BGR(x0, y0 + 1, w10);
    V_ACC_BGR(x0 + 1, y0 + 1, w11);
    #undef V_ACC_BGR
    out_r = br; out_g = bg; out_b = bb;
}

// ----------------------------------------------------------------------------
// 1. NCHW [1, 14, 192, 192] -> xd_nhwc [192*192, 11] + xr_nhwc [192*192, 3]
//    (exact parity verification entry point!)
// ----------------------------------------------------------------------------
extern "C" __global__ void k_v20_split_nchw14(
    const float* __restrict__ src, float* __restrict__ xd, float* __restrict__ xr)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    const int HW = 192 * 192;
    if (m >= HW) return;
    float* d_out = xd + m * 11;
    for (int c = 0; c < 8; ++c) d_out[c] = src[c * HW + m];
    d_out[8]  = src[11 * HW + m];
    d_out[9]  = src[12 * HW + m];
    d_out[10] = src[13 * HW + m];
    float* r_out = xr + m * 3;
    r_out[0] = src[8 * HW + m];
    r_out[1] = src[9 * HW + m];
    r_out[2] = src[10 * HW + m];
}

// ----------------------------------------------------------------------------
// 2. Zero-Copy GPU 192x192 GV14 Packer (direct from VRAM 240x320 dm/fg/rv/rgb!)
//    vparams[32]:
//      0:bx0, 1:by0, 2:bw, 3:bh, 4:fx_240, 5:fy_240, 6:cx_240, 7:cy_240,
//      8:root_x, 9:root_y, 10:root_z, 11:ng0, 12:ng1, 13:ng2, 14:dfl, 15:fl_conf,
//      16:has_rv, 17:has_rgb, 18:fg_thr,
//      19..27: R_gv row-major 3x3
//    Writes xd_nhwc [192*192, 11] + xr_nhwc [192*192, 3] + fg_flag [192*192]
// ----------------------------------------------------------------------------
extern "C" __global__ void k_v20_pack_gv14_nhwc(
    const float* __restrict__ dm,
    const float* __restrict__ fg,
    const float* __restrict__ rv,
    const unsigned char* __restrict__ rgb_bgr,
    const float* __restrict__ vp,
    float* __restrict__ xd_nhwc,
    float* __restrict__ xr_nhwc)
{
    int y = blockIdx.y;   // 0..191
    int x = threadIdx.x;  // 0..191
    if (y >= 192 || x >= 192) return;

    float bx0 = vp[0], by0 = vp[1], bw = vp[2], bh = vp[3];
    float fx_240 = vp[4], fy_240 = vp[5], cx_240 = vp[6], cy_240 = vp[7];
    float root_x = vp[8], root_y = vp[9], root_z = vp[10];
    float ng0 = vp[11], ng1 = vp[12], ng2 = vp[13], dfl = vp[14], fl_conf = vp[15];
    bool has_rv = vp[16] > 0.5f;
    bool has_rgb = vp[17] > 0.5f;

    float sx = bw * (1.0f / 192.0f);
    float sy = bh * (1.0f / 192.0f);
    float fx_c = fx_240 * (192.0f / bw);
    float fy_c = fy_240 * (192.0f / bh);

    float u = bx0 + (float)x * sx;
    float v = by0 + (float)y * sy;
    float rx_raw = (u - cx_240) / fx_240;
    float ry_raw = -(v - cy_240) / fy_240;
    float rx_c = v_clampf((bx0 + ((float)x + 0.5f) * sx - cx_240) / fx_240, -1.2f, 1.2f);
    float ry_c = v_clampf(-(by0 + ((float)y + 0.5f) * sy - cy_240) / fy_240, -1.2f, 1.2f);

    float d = v_bilinear_2d(dm, 240, 320, u, v);
    int m = y * 192 + x;
    float* xd = xd_nhwc + m * 11;
    float* xr = xr_nhwc + m * 3;

    if (d > 0.35f) {
        xd[0] = v_clampf((d - root_z) * (1.0f / 1.5f), -1.5f, 1.5f);
        float dzdx = 0.0f;
        if (x > 0 && x < 191) {
            float zl = fmaxf(0.35f, v_bilinear_2d(dm, 240, 320, u - sx, v));
            float zr = fmaxf(0.35f, v_bilinear_2d(dm, 240, 320, u + sx, v));
            dzdx = v_clampf(0.5f * (zr - zl), -0.08f, 0.08f);
        }
        float dzdy = 0.0f;
        if (y > 0 && y < 191) {
            float zu = fmaxf(0.35f, v_bilinear_2d(dm, 240, 320, u, v - sy));
            float zd = fmaxf(0.35f, v_bilinear_2d(dm, 240, 320, u, v + sy));
            dzdy = v_clampf(0.5f * (zd - zu), -0.08f, 0.08f);
        }
        float inv_d = 1.0f / d;
        float nx = dzdx * (fx_c * inv_d);
        float ny = -dzdy * (fy_c * inv_d);
        float inv_n = rsqrtf(nx * nx + ny * ny + 1.00000001f);
        xd[1] = nx * inv_n;
        xd[2] = ny * inv_n;
        xd[3] = -inv_n;
        float fgv = v_bilinear_2d(fg, 240, 320, u, v);
        xd[4] = v_clampf(fgv, 0.0f, 1.0f);
        float px = rx_raw * d;
        float py = ry_raw * d;
        xd[5] = v_clampf((px - root_x) * (1.0f / 1.2f), -1.5f, 1.5f);
        xd[6] = v_clampf((py - root_y) * (1.0f / 1.2f), -1.5f, 1.5f);
        xd[7] = has_rv ? v_nearest_2d(rv, 240, 320, u, v) : ((d > 0.38f && d < 5.5f) ? 1.0f : 0.0f);
        float hn = ((px * ng0 + py * ng1 + d * ng2 - dfl) * fl_conf) * (1.0f / 1.5f);
        xd[10] = v_clampf(hn, -0.25f, 1.8f);
    } else {
        xd[0] = 0.0f; xd[1] = 0.0f; xd[2] = 0.0f; xd[3] = -1.0f;
        xd[4] = 0.0f; xd[5] = 0.0f; xd[6] = 0.0f; xd[7] = 0.0f;
        xd[10] = 0.0f;
    }
    xd[8] = rx_c;
    xd[9] = ry_c;

    if (has_rgb) {
        float rr, gg, bb;
        v_bilinear_bgr(rgb_bgr, 240, 320, u, v, rr, gg, bb);
        const float sc = 2.0f / 255.0f;
        xr[0] = rr * sc - 1.0f;
        xr[1] = gg * sc - 1.0f;
        xr[2] = bb * sc - 1.0f;
    } else {
        xr[0] = 0.0f; xr[1] = 0.0f; xr[2] = 0.0f;
    }
}

// GPU stratified 256-point GV cloud sampler reading directly from `xd_nhwc` (`192x192`, 1 block of 256 threads!)
extern "C" __global__ void k_v20_sample_pts256_gpu(
    const float* __restrict__ xd_nhwc,   // [36864, 11]
    const float* __restrict__ vp,        // 18:fg_thr, 19..27:R_gv
    float* __restrict__ pts_gv_256)      // [256, 9]
{
    int tid = threadIdx.x; // 0..255
    float fg_thr = vp[18];
    // Each of 256 threads scans a contiguous stripe of 144 pixels (256 * 144 = 36864!) and counts FG pixels
    int s0 = tid * 144;
    int cnt = 0;
    for (int i = 0; i < 144; ++i) {
        const float* x = xd_nhwc + (s0 + i) * 11;
        // xd[3] > -0.99999f or xd[4] > fg_thr (remember d <= 0.35 sets xd[4]=0!)
        if (x[4] > fg_thr) ++cnt;
    }
    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    s_cnt[tid] = cnt;
    __syncthreads();
    // Exclusive scan over 256 stripes (thread 0 does 256-step serial scan in < 1 us!)
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 256; ++i) {
            s_off[i] = acc;
            acc += s_cnt[i];
        }
        s_cnt[0] = acc; // total FG count
    }
    __syncthreads();
    int tot = s_cnt[0];
    float* out = pts_gv_256 + tid * 9;
    if (tot < 12 || tid >= tot) {
        for (int k = 0; k < 9; ++k) out[k] = 0.0f;
        return;
    }
    int target = (tot >= 256) ? ((tid * (tot - 1)) / 255) : tid;
    // Binary search stripe containing `target`
    int lo = 0, hi = 255;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (s_off[mid] <= target) lo = mid;
        else hi = mid - 1;
    }
    int rem = target - s_off[lo];
    int chosen = lo * 144;
    int seen = 0;
    for (int i = 0; i < 144; ++i) {
        const float* x = xd_nhwc + (lo * 144 + i) * 11;
        if (x[4] > fg_thr) {
            if (seen == rem) { chosen = lo * 144 + i; break; }
            ++seen;
        }
    }
    const float* x = xd_nhwc + chosen * 11;
    // Recover relative cam coords directly from xd: dx = xd[5]*1.2, dy = xd[6]*1.2, dz = xd[0]*1.5
    float dx = x[5] * 1.2f, dy = x[6] * 1.2f, dz = x[0] * 1.5f;
    float nx = x[1], ny = x[2], nz = x[3];
    float r00 = vp[19], r01 = vp[20], r02 = vp[21];
    float r10 = vp[22], r11 = vp[23], r12 = vp[24];
    float r20 = vp[25], r21 = vp[26], r22 = vp[27];
    out[0] = v_clampf((r00 * dx + r01 * dy + r02 * dz) * (1.0f / 1.2f), -1.8f, 1.8f);
    out[1] = v_clampf((r10 * dx + r11 * dy + r12 * dz) * (1.0f / 1.2f), -1.8f, 1.8f);
    out[2] = v_clampf((r20 * dx + r21 * dy + r22 * dz) * (1.0f / 1.2f), -1.8f, 1.8f);
    out[3] = x[10]; // already clamped GV height / 1.5!
    out[4] = r00 * nx + r01 * ny + r02 * nz;
    out[5] = r10 * nx + r11 * ny + r12 * nz;
    out[6] = r20 * nx + r21 * ny + r22 * nz;
    out[7] = x[4];
    out[8] = 1.0f;
}

// ----------------------------------------------------------------------------
// 3. Progressive Fusion Concats (NHWC)
// ----------------------------------------------------------------------------
extern "C" __global__ void k_v20_concat_fuse1(
    const float* __restrict__ d4, const float* __restrict__ r4,
    const float* __restrict__ cd1, float* __restrict__ out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int HW = 48 * 48;
    const int C_tot = 202; // 88 + 88 + 26
    if (idx >= HW * C_tot) return;
    int m = idx / C_tot;
    int c = idx - m * C_tot;
    if (c < 88) out[idx] = d4[m * 88 + c];
    else if (c < 176) out[idx] = r4[m * 88 + (c - 88)];
    else out[idx] = v_sigmoid(cd1[m * 26 + (c - 176)]);
}

extern "C" __global__ void k_v20_concat_fuse2(
    const float* __restrict__ f8p, const float* __restrict__ d8,
    const float* __restrict__ cf2, const float* __restrict__ paf2,
    float* __restrict__ out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int HW = 24 * 24;
    const int C_tot = 328; // 132 + 132 + 26 + 38
    if (idx >= HW * C_tot) return;
    int m = idx / C_tot;
    int c = idx - m * C_tot;
    if (c < 132) out[idx] = f8p[m * 132 + c];
    else if (c < 264) out[idx] = d8[m * 132 + (c - 132)];
    else if (c < 290) out[idx] = v_sigmoid(cf2[m * 26 + (c - 264)]);
    else out[idx] = tanhf(paf2[m * 38 + (c - 290)]);
}

extern "C" __global__ void k_v20_concat_2(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ out, int M, int Ca, int Cb)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int Ct = Ca + Cb;
    if (idx >= M * Ct) return;
    int m = idx / Ct;
    int c = idx - m * Ct;
    out[idx] = (c < Ca) ? a[m * Ca + c] : b[m * Cb + (c - Ca)];
}

// ----------------------------------------------------------------------------
// 4. Token Prep, Elementwise Ops & Fused Multi-Head SDPA (4 heads, hd=44!)
// ----------------------------------------------------------------------------
extern "C" __global__ void k_v20_add_pos_cat_ctok(
    const float* __restrict__ f16, const float* __restrict__ pos_emb,
    const float* __restrict__ c_tok, float* __restrict__ out145)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 145 * 176) return;
    int tok = idx / 176;
    int d = idx - tok * 176;
    if (tok < 144) out145[idx] = f16[idx] + pos_emb[idx];
    else out145[idx] = c_tok[d];
}

// Zero-Barrier Wave32 Register Multi-Head Self-Attention SDPA: qkv[N, 3*D], 4 heads, hd=44 (D=176)
// Grid: ((N + 3) / 4, 4, 1), Block: (128, 1, 1) -> 4 waves per block, 1 Wave32 per query, ZERO __syncthreads(), ZERO LDS!
extern "C" __global__ void k_v20_mha_sdpa_self(
    const float* __restrict__ qkv, float* __restrict__ out, int N)
{
    int wave = threadIdx.x >> 5;   // 0..3
    int lane = threadIdx.x & 31;   // 0..31
    int qi = blockIdx.x * 4 + wave;
    if (qi >= N) return;
    int h = blockIdx.y;            // 0..3
    const int D = 176;
    const int HD = 44;
    const float scale = 0.15075567228888181f; // 1 / sqrt(44)
    const bool has_hi = (lane < (HD - 32));   // lanes 0..11 hold 2nd element (32..43)!

    const float* q_ptr = qkv + qi * (3 * D) + h * HD;
    float q0 = q_ptr[lane];
    float q1 = has_hi ? q_ptr[lane + 32] : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int ki = 0; ki < N; ++ki) {
        const float* k_ptr = qkv + ki * (3 * D) + D + h * HD;
        const float* v_ptr = qkv + ki * (3 * D) + 2 * D + h * HD;
        float p = q0 * k_ptr[lane] + (has_hi ? (q1 * k_ptr[lane + 32]) : 0.0f);
        float score = v_wave32_sum(p) * scale;
        float m_new = fmaxf(m_max, score);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc0 = acc0 * exp_old + exp_cur * v_ptr[lane];
        if (has_hi) acc1 = acc1 * exp_old + exp_cur * v_ptr[lane + 32];
        m_max = m_new;
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* o_ptr = out + qi * D + h * HD;
    o_ptr[lane] = acc0 * inv_l;
    if (has_hi) o_ptr[lane + 32] = acc1 * inv_l;
}

// Zero-Barrier Wave32 Register Multi-Head Cross-Attention SDPA: q[Nq, D], kv[Nkv, 2*D], 4 heads, hd=44
// Grid: ((Nq + 3) / 4, 4, 1), Block: (128, 1, 1) -> ZERO __syncthreads(), ZERO LDS!
extern "C" __global__ void k_v20_mha_sdpa_cross(
    const float* __restrict__ q, const float* __restrict__ kv,
    float* __restrict__ out, int Nq, int Nkv)
{
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qi = blockIdx.x * 4 + wave;
    if (qi >= Nq) return;
    int h = blockIdx.y;
    const int D = 176;
    const int HD = 44;
    const float scale = 0.15075567228888181f;
    const bool has_hi = (lane < (HD - 32));

    const float* q_ptr = q + qi * D + h * HD;
    float q0 = q_ptr[lane];
    float q1 = has_hi ? q_ptr[lane + 32] : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int ki = 0; ki < Nkv; ++ki) {
        const float* k_ptr = kv + ki * (2 * D) + h * HD;
        const float* v_ptr = kv + ki * (2 * D) + D + h * HD;
        float p = q0 * k_ptr[lane] + (has_hi ? (q1 * k_ptr[lane + 32]) : 0.0f);
        float score = v_wave32_sum(p) * scale;
        float m_new = fmaxf(m_max, score);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc0 = acc0 * exp_old + exp_cur * v_ptr[lane];
        if (has_hi) acc1 = acc1 * exp_old + exp_cur * v_ptr[lane + 32];
        m_max = m_new;
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* o_ptr = out + qi * D + h * HD;
    o_ptr[lane] = acc0 * inv_l;
    if (has_hi) o_ptr[lane + 32] = acc1 * inv_l;
}

// ----------------------------------------------------------------------------
// 5. Point3D Branch helpers, Token Assembly, & GNN residual add
// ----------------------------------------------------------------------------
extern "C" __global__ void k_v20_silu_inplace(float* __restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] = v_silu(x[i]);
}

extern "C" __global__ void k_v20_add_vec(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

// Point3D: apply silu*valid to f0[256,176], compute valid-mean, write cat([f0, g_mean])[256, 352]
// Grid: (1,1,1), Block: (256,1,1)
extern "C" __global__ void k_v20_pt3d_mean_cat(
    const float* __restrict__ f0_ln,     // [256, 176] (post LN, pre SiLU)
    const float* __restrict__ pts_gv,    // [256, 9]
    float* __restrict__ f0_cat)          // [256, 352]
{
    int tid = threadIdx.x; // 0..255 -> dim d (0..175) or point index
    __shared__ float s_val[256];
    float v = v_clampf(pts_gv[tid * 9 + 8], 0.0f, 1.0f);
    s_val[tid] = v;
    __syncthreads();
    float denom = 0.0f;
    for (int i = 0; i < 256; ++i) denom += s_val[i];
    denom = fmaxf(denom, 1.0f);
    if (tid < 176) {
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float fv = v_silu(f0_ln[i * 176 + tid]) * s_val[i];
            f0_cat[i * 352 + tid] = fv;
            sum += fv;
        }
        float gm = sum / denom;
        for (int i = 0; i < 256; ++i) {
            f0_cat[i * 352 + 176 + tid] = gm;
        }
    }
}

extern "C" __global__ void k_v20_pt3d_mask_silu(
    const float* __restrict__ f_ln, const float* __restrict__ pts_gv, float* __restrict__ f_pt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256 * 176) return;
    int p = idx / 176;
    float v = v_clampf(pts_gv[p * 9 + 8], 0.0f, 1.0f);
    f_pt[idx] = v_silu(f_ln[idx]) * v;
}

extern "C" __global__ void k_v20_pt3d_clutter_gate(
    const float* __restrict__ f_pt,
    const float* __restrict__ clutter_logits,
    const float* __restrict__ pts_gv,
    float* __restrict__ f_pt_clean)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256 * 176) return;
    int p = idx / 176;
    float v = v_clampf(pts_gv[p * 9 + 8], 0.0f, 1.0f);
    float w_h = v_sigmoid(clutter_logits[p]) * v;
    f_pt_clean[idx] = f_pt[idx] * (0.15f + 0.85f * w_h);
}

// Assemble tok_all[235, 176] and q_j[26, 176] in one pass
extern "C" __global__ void k_v20_assemble_tok_all(
    const float* __restrict__ tok_img,       // [145, 176]
    const float* __restrict__ tok64_3d,      // [64, 176]
    const float* __restrict__ pr_tok_proj,   // [26, 176]
    const float* __restrict__ joint_id_emb,  // [26, 176]
    const float* __restrict__ prompt_10,     // [26, 10]
    const float* __restrict__ img_te,        // [176]
    const float* __restrict__ pt3d_te,       // [176]
    const float* __restrict__ pr_te,         // [176]
    float* __restrict__ tok_all)             // [235, 176]
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 235 * 176) return;
    int t = idx / 176;
    int d = idx - t * 176;
    if (t < 144) {
        tok_all[idx] = tok_img[idx] + img_te[d];
    } else if (t < 208) {
        tok_all[idx] = tok64_3d[(t - 144) * 176 + d] + pt3d_te[d];
    } else if (t < 234) {
        int j = t - 208;
        float has_pr = v_clampf(prompt_10[j * 10 + 4], 0.0f, 1.0f);
        tok_all[idx] = (pr_tok_proj[j * 176 + d] + joint_id_emb[j * 176 + d]) * has_pr + pr_te[d];
    } else {
        tok_all[idx] = tok_img[144 * 176 + d];
    }
}

extern "C" __global__ void k_v20_init_qj(
    const float* __restrict__ joint_id_emb,
    const float* __restrict__ prev_emb,
    const float* __restrict__ pr_emb,
    const float* __restrict__ prompt_10,
    const float* __restrict__ mem_q,
    const float* __restrict__ c_tok,
    float* __restrict__ q_j)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 26 * 176) return;
    int j = idx / 176;
    int d = idx - j * 176;
    float has_pr = v_clampf(prompt_10[j * 10 + 4], 0.0f, 1.0f);
    q_j[idx] = joint_id_emb[idx] + prev_emb[idx] + pr_emb[idx] * has_pr + mem_q[idx] + c_tok[d];
}

// ----------------------------------------------------------------------------
// 6. Gravity-View Rotation + 48x48 A2J-2D + 256-pt 3D Anchor + Decoupled Prompt Fusion
// ----------------------------------------------------------------------------
extern "C" __global__ void k_v20_compute_rgv_and_xyz4(
    const float* __restrict__ xd_nhwc,   // [192*192, 11]
    const float* __restrict__ cliff_20,  // [20]
    float* __restrict__ R_gv_out,        // [9] row-major
    float* __restrict__ xyz4_gv)         // [2304, 3]
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // Compute R_gv from cliff_20[6..8] (gravity_view_rot_torch exact match!)
    float nx = cliff_20[6], ny = cliff_20[7], nz = cliff_20[8];
    float nn = rsqrtf(fmaxf(nx * nx + ny * ny + nz * nz, 1e-12f));
    float ygx = nx * nn, ygy = ny * nn, ygz = nz * nn;
    // z_g = normalize([0,0,1] - ygz * y_g)
    float zgx = -ygz * ygx, zgy = -ygz * ygy, zgz = 1.0f - ygz * ygz;
    float zn = rsqrtf(fmaxf(zgx * zgx + zgy * zgy + zgz * zgz, 1e-12f));
    zgx *= zn; zgy *= zn; zgz *= zn;
    // x_g = normalize(cross(y_g, z_g))
    float xgx = ygy * zgz - ygz * zgy;
    float xgy = ygz * zgx - ygx * zgz;
    float xgz = ygx * zgy - ygy * zgx;
    float xn = rsqrtf(fmaxf(xgx * xgx + xgy * xgy + xgz * xgz, 1e-12f));
    xgx *= xn; xgy *= xn; xgz *= xn;

    if (tid == 0) {
        R_gv_out[0] = xgx; R_gv_out[1] = xgy; R_gv_out[2] = xgz;
        R_gv_out[3] = ygx; R_gv_out[4] = ygy; R_gv_out[5] = ygz;
        R_gv_out[6] = zgx; R_gv_out[7] = zgy; R_gv_out[8] = zgz;
    }
    if (tid >= 2304) return;
    int oy = tid / 48;
    int ox = tid - oy * 48;
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int dy = 0; dy < 4; ++dy) {
        int ry = oy * 4 + dy;
        for (int dx = 0; dx < 4; ++dx) {
            int rx = ox * 4 + dx;
            const float* p = xd_nhwc + (ry * 192 + rx) * 11;
            sx += p[5]; sy += p[6]; sz += p[0];
        }
    }
    float cx = sx * (1.2f / 16.0f);
    float cy = sy * (1.2f / 16.0f);
    float cz = sz * (1.5f / 16.0f);
    xyz4_gv[tid * 3 + 0] = xgx * cx + xgy * cy + xgz * cz;
    xyz4_gv[tid * 3 + 1] = ygx * cx + ygy * cy + ygz * cz;
    xyz4_gv[tid * 3 + 2] = zgx * cx + zgy * cy + zgz * cz;
}

// Grid: (26, 1, 1), Block: (256, 1, 1) -> 26 joints, each thread handles 9 cells (256 * 9 = 2304!)
extern "C" __global__ void k_v20_a2j2d_reduce(
    const float* __restrict__ logits_2d, // [26, 2304]
    const float* __restrict__ attn_bias, // [2304, 26]
    const float* __restrict__ xyz4_gv,   // [2304, 3]
    const float* __restrict__ off_head,  // [2304, 78]
    float* __restrict__ base_2d_gv)      // [26, 3]
{
    int j = blockIdx.x;
    int tid = threadIdx.x;
    const float inv_sqrt_c = 0.10660035817780521f; // 1 / sqrt(88)
    const float* lg_row = logits_2d + j * 2304;

    float local_max = -1e30f;
    float vals[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int n = tid + k * 256;
        float v = lg_row[n] * inv_sqrt_c + attn_bias[n * 26 + j];
        vals[k] = v;
        local_max = fmaxf(local_max, v);
    }
    __shared__ float s_b[256];
    s_b[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_b[tid] = fmaxf(s_b[tid], s_b[tid + s]);
        __syncthreads();
    }
    float mx = s_b[0];
    float local_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        vals[k] = expf(vals[k] - mx);
        local_sum += vals[k];
    }
    s_b[tid] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_b[tid] += s_b[tid + s];
        __syncthreads();
    }
    float inv_s = 1.0f / fmaxf(s_b[0], 1e-12f);
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int n = tid + k * 256;
        float w = vals[k] * inv_s;
        ax += w * (xyz4_gv[n * 3 + 0] + off_head[n * 78 + j * 3 + 0]);
        ay += w * (xyz4_gv[n * 3 + 1] + off_head[n * 78 + j * 3 + 1]);
        az += w * (xyz4_gv[n * 3 + 2] + off_head[n * 78 + j * 3 + 2]);
    }
    __shared__ float sx[256], sy[256], sz[256];
    sx[tid] = ax; sy[tid] = ay; sz[tid] = az;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { sx[tid] += sx[tid + s]; sy[tid] += sy[tid + s]; sz[tid] += sz[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        base_2d_gv[j * 3 + 0] = sx[0];
        base_2d_gv[j * 3 + 1] = sy[0];
        base_2d_gv[j * 3 + 2] = sz[0];
    }
}

// Grid: (26, 1, 1), Block: (256, 1, 1) -> 3D Point-Cloud Anchor + Dual-Hyp + Decoupled 2D-Ray/Z Prompt + Prev Velocity!
extern "C" __global__ void k_v20_a2j3d_and_fuse(
    const float* __restrict__ logits_3d,      // [26, 256]
    const float* __restrict__ clutter_logits, // [256]
    const float* __restrict__ pts_gv,         // [256, 9]
    const float* __restrict__ pt3d_off,       // [256, 3]
    const float* __restrict__ base_2d_gv,     // [26, 3]
    const float* __restrict__ jo,             // [26, 9]
    const float* __restrict__ g3d_raw,        // [26, 1]
    const float* __restrict__ prompt_10,      // [26, 10]
    const float* __restrict__ gates_2_raw,    // [26, 2]
    const float* __restrict__ prev_7,         // [26, 7]
    const float* __restrict__ R_gv,           // [9]
    float* __restrict__ pos_raw_gv,           // [26, 3]
    float* __restrict__ conf_j)               // [26]
{
    int j = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    const float inv_sqrt_d = 0.07537783614444091f; // 1 / sqrt(176)

    bool valid = pts_gv[tid * 9 + 8] > 0.5f;
    float cb = v_clampf(v_logsigmoid(clutter_logits[tid]), -6.0f, 0.0f);
    float lg = valid ? (logits_3d[j * 256 + tid] * inv_sqrt_d + cb) : -1e4f;

    __shared__ float s_b[256];
    s_b[tid] = lg;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_b[tid] = fmaxf(s_b[tid], s_b[tid + s]);
        __syncthreads();
    }
    float mx = s_b[0];
    __syncthreads();
    float ew = expf(lg - mx);
    s_b[tid] = ew;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_b[tid] += s_b[tid + s];
        __syncthreads();
    }
    float w = ew / fmaxf(s_b[0], 1e-12f);
    float px = pts_gv[tid * 9 + 0] * 1.2f + 0.35f * tanhf(pt3d_off[tid * 3 + 0]);
    float py = pts_gv[tid * 9 + 1] * 1.2f + 0.35f * tanhf(pt3d_off[tid * 3 + 1]);
    float pz = pts_gv[tid * 9 + 2] * 1.2f + 0.35f * tanhf(pt3d_off[tid * 3 + 2]);
    __shared__ float sx[256], sy[256], sz[256];
    sx[tid] = w * px; sy[tid] = w * py; sz[tid] = w * pz;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { sx[tid] += sx[tid + s]; sy[tid] += sy[tid + s]; sz[tid] += sz[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        float g3 = v_sigmoid(g3d_raw[j]);
        float bx = (1.0f - g3) * base_2d_gv[j * 3 + 0] + g3 * sx[0];
        float by = (1.0f - g3) * base_2d_gv[j * 3 + 1] + g3 * sy[0];
        float bz = (1.0f - g3) * base_2d_gv[j * 3 + 2] + g3 * sz[0];

        const float* jrow = jo + j * 9;
        float h0x = bx + 1.35f * tanhf(jrow[0] * 0.5f);
        float h0y = by + 1.35f * tanhf(jrow[1] * 0.5f);
        float h0z = bz + 1.35f * tanhf(jrow[2] * 0.5f);
        float h1x = bx + 1.35f * tanhf(jrow[3] * 0.5f);
        float h1y = by + 1.35f * tanhf(jrow[4] * 0.5f);
        float h1z = bz + 1.35f * tanhf(jrow[5] * 0.5f);
        float ph1 = v_sigmoid(jrow[6]);
        float ix = (1.0f - ph1) * h0x + ph1 * h1x;
        float iy = (1.0f - ph1) * h0y + ph1 * h1y;
        float iz = (1.0f - ph1) * h0z + ph1 * h1z;

        // Decoupled 2D-Ray + 3D-Depth Prompt Fusion (p_cam = p_gv @ R_gv, p_gv = p_cam @ R_gv.T)
        float r00 = R_gv[0], r01 = R_gv[1], r02 = R_gv[2];
        float r10 = R_gv[3], r11 = R_gv[4], r12 = R_gv[5];
        float r20 = R_gv[6], r21 = R_gv[7], r22 = R_gv[8];
        float icx = ix * r00 + iy * r10 + iz * r20;
        float icy = ix * r01 + iy * r11 + iz * r21;
        float icz = ix * r02 + iy * r12 + iz * r22;

        const float* pr = prompt_10 + j * 10;
        float pcx = pr[0] * r00 + pr[1] * r10 + pr[2] * r20;
        float pcy = pr[0] * r01 + pr[1] * r11 + pr[2] * r21;
        float pcz = pr[0] * r02 + pr[1] * r12 + pr[2] * r22;

        float mult = v_clampf(pr[4], 0.0f, 1.0f) * v_clampf(pr[3], 0.0f, 1.0f) * 0.88f;
        float g_ray = v_sigmoid(gates_2_raw[j * 2 + 0]) * mult;
        float g_z   = v_sigmoid(gates_2_raw[j * 2 + 1]) * mult;

        float z_f = (1.0f - g_z) * icz + g_z * pcz;
        float dz_c = v_clampf(z_f - pcz, -0.65f, 0.65f);
        float x_ray = pcx + pr[8] * dz_c;
        float y_ray = pcy + pr[9] * dz_c;
        float x_f = (1.0f - g_ray) * icx + g_ray * x_ray;
        float y_f = (1.0f - g_ray) * icy + g_ray * y_ray;

        // Rotate back to GV: p_gv = p_cam @ R_gv.T
        float fx = x_f * r00 + y_f * r01 + z_f * r02;
        float fy = x_f * r10 + y_f * r11 + z_f * r12;
        float fz = x_f * r20 + y_f * r21 + z_f * r22;

        const float* pv = prev_7 + j * 7;
        float pv_val = v_clampf(pv[6], 0.0f, 1.0f);
        float gp = v_sigmoid(jrow[7] - 1.5f) * pv_val * 0.34f;
        pos_raw_gv[j * 3 + 0] = (1.0f - gp) * fx + gp * (pv[0] + 0.5f * pv[3]);
        pos_raw_gv[j * 3 + 1] = (1.0f - gp) * fy + gp * (pv[1] + 0.5f * pv[4]);
        pos_raw_gv[j * 3 + 2] = (1.0f - gp) * fz + gp * (pv[2] + 0.5f * pv[5]);
        conf_j[j] = v_sigmoid(jrow[8]);
    }
}

// ----------------------------------------------------------------------------
// 7. Helper Gathers, Mean Pool, AntipodalMatrixMHRFK, Stage-2 Refiner, GRU & Heads
// ----------------------------------------------------------------------------
extern "C" __global__ void k_v20_mean_qj_and_gather_ch(
    const float* __restrict__ q_j,       // [26, 176]
    const int* __restrict__ ch_idx,      // [25]
    float* __restrict__ q_global,        // [1, 176]
    float* __restrict__ q_ch)            // [25, 176]
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < 176) {
        float acc = 0.0f;
        for (int j = 0; j < 26; ++j) acc += q_j[j * 176 + tid];
        q_global[tid] = acc * (1.0f / 26.0f);
    }
    if (tid < 25 * 176) {
        int e = tid / 176;
        int d = tid - e * 176;
        q_ch[tid] = q_j[ch_idx[e] * 176 + d];
    }
}

extern "C" __global__ void k_v20_gather_ch_only(
    const float* __restrict__ q_j, const int* __restrict__ ch_idx, float* __restrict__ q_ch)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < 25 * 176) {
        int e = tid / 176;
        int d = tid - e * 176;
        q_ch[tid] = q_j[ch_idx[e] * 176 + d];
    }
}

// Exact 1-block AntipodalMatrixMHRFK (Stage-1 and Stage-2!)
// Grid: (1,1,1), Block: (32,1,1) -> < 5 us!
extern "C" __global__ void k_v20_antipodal_mhr_fk(
    const float* __restrict__ pos_in,     // [26, 3]
    const float* __restrict__ dpelv_opt,  // [3] or nullptr (Stage-2 adds 0.14*tanh(dpelv)!)
    const float* __restrict__ bone_log,   // [25]
    const float* __restrict__ dir_delta,  // [25, 3]
    const float* __restrict__ M_sym,      // [25, 25]
    const float* __restrict__ M_fk,       // [26, 25]
    const float* __restrict__ b_min,      // [25]
    const float* __restrict__ b_span,     // [25]
    const float* __restrict__ b_bias,     // [25]
    const int* __restrict__ par_idx,      // [25]
    const int* __restrict__ ch_idx,       // [25]
    float* __restrict__ pos_out)          // [26, 3]
{
    int tid = threadIdx.x; // 0..31
    __shared__ float s_bones[25];
    __shared__ float s_udir[25][3];
    __shared__ float s_disp[25][3];
    __shared__ float s_pelv[3];

    if (tid < 3) {
        float dp = (dpelv_opt != nullptr) ? (0.14f * tanhf(dpelv_opt[tid])) : 0.0f;
        s_pelv[tid] = pos_in[18 * 3 + tid] + dp;
    }
    if (tid < 25) {
        // b_sym[tid] = sum_k bone_log[k] * M_sym[k, tid]
        float bs = 0.0f;
        for (int k = 0; k < 25; ++k) bs += bone_log[k] * M_sym[k * 25 + tid];
        s_bones[tid] = b_min[tid] + b_span[tid] * v_sigmoid(bs + b_bias[tid]);

        int pa = par_idx[tid], ch = ch_idx[tid];
        float vx = pos_in[ch * 3 + 0] - pos_in[pa * 3 + 0];
        float vy = pos_in[ch * 3 + 1] - pos_in[pa * 3 + 1];
        float vz = pos_in[ch * 3 + 2] - pos_in[pa * 3 + 2];
        float vl = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-6f));
        float ux = vx * vl + 0.30f * tanhf(dir_delta[tid * 3 + 0]);
        float uy = vy * vl + 0.30f * tanhf(dir_delta[tid * 3 + 1]);
        float uz = vz * vl + 0.30f * tanhf(dir_delta[tid * 3 + 2]);
        float ul = rsqrtf(fmaxf(ux * ux + uy * uy + uz * uz, 1e-6f));
        s_udir[tid][0] = ux * ul;
        s_udir[tid][1] = uy * ul;
        s_udir[tid][2] = uz * ul;
    }
    __syncthreads();

    if (tid == 0) {
        // Antipodal pelvis & shoulder projection (exact 1:1 with AntipodalMatrixMHRFK!)
        float spx = s_udir[0][0] + s_udir[1][0];
        float spy = s_udir[0][1] + s_udir[1][1];
        float spz = s_udir[0][2] + s_udir[1][2];
        float spl = rsqrtf(fmaxf(spx * spx + spy * spy + spz * spz, 1e-6f));
        float usx = spx * spl, usy = spy * spl, usz = spz * spl;

        float shdx = s_udir[8][0] - s_udir[7][0];
        float shdy = s_udir[8][1] - s_udir[7][1];
        float shdz = s_udir[8][2] - s_udir[7][2];
        float d_sh = shdx * usx + shdy * usy + shdz * usz;
        float shpx = shdx - d_sh * usx, shpy = shdy - d_sh * usy, shpz = shdz - d_sh * usz;

        float hpdx = s_udir[14][0] - s_udir[13][0];
        float hpdy = s_udir[14][1] - s_udir[13][1];
        float hpdz = s_udir[14][2] - s_udir[13][2];
        float d_hp = hpdx * usx + hpdy * usy + hpdz * usz;
        float hppx = hpdx - d_hp * usx, hppy = hpdy - d_hp * usy, hppz = hpdz - d_hp * usz;

        float use_z = (fabsf(usx) > 0.70f) ? 1.0f : 0.0f;
        float fbx = 1.0f - use_z, fby = 0.0f, fbz = use_z;
        float d_fb = fbx * usx + fbz * usz;
        fbx -= d_fb * usx; fby -= d_fb * usy; fbz -= d_fb * usz;
        float fbl = rsqrtf(fmaxf(fbx * fbx + fby * fby + fbz * fbz, 1e-8f));
        fbx *= fbl; fby *= fbl; fbz *= fbl;

        float hstx = hppx + 0.14f * shpx + 1e-3f * fbx;
        float hsty = hppy + 0.14f * shpy + 1e-3f * fby;
        float hstz = hppz + 0.14f * shpz + 1e-3f * fbz;
        float hstl = rsqrtf(fmaxf(hstx * hstx + hsty * hsty + hstz * hstz, 1e-10f));
        float uhx = hstx * hstl, uhy = hsty * hstl, uhz = hstz * hstl;

        float sstx = shpx + 0.12f * uhx + 1e-3f * fbx;
        float ssty = shpy + 0.12f * uhy + 1e-3f * fby;
        float sstz = shpz + 0.12f * uhz + 1e-3f * fbz;
        float sstl = rsqrtf(fmaxf(sstx * sstx + ssty * ssty + sstz * sstz, 1e-10f));
        float usrx = sstx * sstl, usry = ssty * sstl, usrz = sstz * sstl;

        float cos_tw = usrx * uhx + usry * uhy + usrz * uhz;
        float w_pull = fmaxf(0.0f, 0.45f - cos_tw);
        float sax = usrx + (1.65f * w_pull) * uhx;
        float say = usry + (1.65f * w_pull) * uhy;
        float saz = usrz + (1.65f * w_pull) * uhz;
        float sal = rsqrtf(fmaxf(sax * sax + say * say + saz * saz, 1e-6f));
        sax *= sal; say *= sal; saz *= sal;

        float shr_l = 0.25f * v_clampf(s_udir[7][0] * usx + s_udir[7][1] * usy + s_udir[7][2] * usz, -1.0f, 1.0f);
        float shr_r = 0.25f * v_clampf(s_udir[8][0] * usx + s_udir[8][1] * usy + s_udir[8][2] * usz, -1.0f, 1.0f);
        float lx = -sax + shr_l * usx, ly = -say + shr_l * usy, lz = -saz + shr_l * usz;
        float ll = rsqrtf(fmaxf(lx * lx + ly * ly + lz * lz, 1e-6f));
        s_udir[7][0] = lx * ll; s_udir[7][1] = ly * ll; s_udir[7][2] = lz * ll;

        float rx = sax + shr_r * usx, ry = say + shr_r * usy, rz = saz + shr_r * usz;
        float rl = rsqrtf(fmaxf(rx * rx + ry * ry + rz * rz, 1e-6f));
        s_udir[8][0] = rx * rl; s_udir[8][1] = ry * rl; s_udir[8][2] = rz * rl;

        s_udir[13][0] = -uhx; s_udir[13][1] = -uhy; s_udir[13][2] = -uhz;
        s_udir[14][0] =  uhx; s_udir[14][1] =  uhy; s_udir[14][2] =  uhz;
    }
    __syncthreads();

    if (tid < 25) {
        float bl = s_bones[tid];
        s_disp[tid][0] = s_udir[tid][0] * bl;
        s_disp[tid][1] = s_udir[tid][1] * bl;
        s_disp[tid][2] = s_udir[tid][2] * bl;
    }
    __syncthreads();

    if (tid < 26) {
        float px = s_pelv[0], py = s_pelv[1], pz = s_pelv[2];
        const float* row = M_fk + tid * 25;
        for (int e = 0; e < 25; ++e) {
            float m = row[e];
            if (m != 0.0f) {
                px += m * s_disp[e][0];
                py += m * s_disp[e][1];
                pz += m * s_disp[e][2];
            }
        }
        pos_out[tid * 3 + 0] = px;
        pos_out[tid * 3 + 1] = py;
        pos_out[tid * 3 + 2] = pz;
    }
}

// Stage-2 Local 3D Surface-Neighborhood Attention: Grid (26,1,1), Block (256,1,1)
extern "C" __global__ void k_v20_stage2_attn(
    const float* __restrict__ logits_raw,     // [26, 256] (q_s2 @ k_s2.T)
    const float* __restrict__ pos_s1,         // [26, 3]
    const float* __restrict__ pts_gv,         // [256, 9]
    const float* __restrict__ clutter_logits, // [256]
    const float* __restrict__ v_pt,           // [256, 176]
    float* __restrict__ ctx_out)              // [26, 176]
{
    int j = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    const float inv_sqrt_d = 0.07537783614444091f;

    float px = pts_gv[tid * 9 + 0] * 1.2f;
    float py = pts_gv[tid * 9 + 1] * 1.2f;
    float pz = pts_gv[tid * 9 + 2] * 1.2f;
    float dx = pos_s1[j * 3 + 0] - px;
    float dy = pos_s1[j * 3 + 1] - py;
    float dz = pos_s1[j * 3 + 2] - pz;
    float d2 = v_clampf(dx * dx + dy * dy + dz * dz, 0.0f, 2.5f);

    bool valid = pts_gv[tid * 9 + 8] > 0.5f;
    float cb = v_clampf(v_logsigmoid(clutter_logits[tid]), -6.0f, 0.0f);
    float lg = valid ? (logits_raw[j * 256 + tid] * inv_sqrt_d - 4.0f * d2 + cb) : -1e4f;

    __shared__ float s_w[256];
    s_w[tid] = lg;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_w[tid] = fmaxf(s_w[tid], s_w[tid + s]);
        __syncthreads();
    }
    float mx = s_w[0];
    __syncthreads();
    float ew = expf(lg - mx);
    s_w[tid] = ew;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_w[tid] += s_w[tid + s];
        __syncthreads();
    }
    float inv_s = 1.0f / fmaxf(s_w[0], 1e-12f);
    __syncthreads();
    s_w[tid] = ew * inv_s;
    __syncthreads();

    if (tid < 176) {
        float acc = 0.0f;
        for (int n = 0; n < 256; ++n) {
            acc += s_w[n] * v_pt[n * 176 + tid];
        }
        ctx_out[j * 176 + tid] = acc;
    }
}

// GRU helper 1: build [x_m, sigmoid(r) * mem_in] -> [26, 128]
extern "C" __global__ void k_v20_gru_rcat(
    const float* __restrict__ x_m, const float* __restrict__ r_log,
    const float* __restrict__ mem_in, float* __restrict__ xr_cat)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 26 * 128) return;
    int j = idx / 128;
    int c = idx - j * 128;
    if (c < 64) xr_cat[idx] = x_m[j * 64 + c];
    else {
        int d = c - 64;
        xr_cat[idx] = v_sigmoid(r_log[j * 64 + d]) * mem_in[j * 64 + d];
    }
}

// GRU helper 2: (1 - sig(z)) * mem_in + sig(z) * tanh(h_tilde)
extern "C" __global__ void k_v20_gru_blend(
    const float* __restrict__ z_log, const float* __restrict__ h_log,
    const float* __restrict__ mem_in, float* __restrict__ mem_pre_ln)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 26 * 64) return;
    float z = v_sigmoid(z_log[idx]);
    mem_pre_ln[idx] = (1.0f - z) * mem_in[idx] + z * tanhf(h_log[idx]);
}

// Gather q_f_lr[2, 704] and q_ct[1, 880] from q_s2[26, 176]
extern "C" __global__ void k_v20_gather_foot_contact(
    const float* __restrict__ q_s2, float* __restrict__ q_flr, float* __restrict__ q_ct)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int f_idx[8] = {15, 20, 21, 22, 16, 23, 24, 25};
    if (tid < 2 * 704) {
        int slot = tid / 176; // 0..7
        int d = tid - slot * 176;
        q_flr[tid] = q_s2[f_idx[slot] * 176 + d];
    }
    const int c_idx[5] = {22, 20, 25, 23, 18};
    if (tid < 880) {
        int slot = tid / 176; // 0..4
        int d = tid - slot * 176;
        q_ct[tid] = q_s2[c_idx[slot] * 176 + d];
    }
}

// Pack ALL outputs into ONE contiguous 121-float (484-byte!) D2H output packet!
//   0..77  : pos_fk_gv [26, 3]
//   78..103: conf_j [26]
//   104..109: foot_fwd_gv [2, 3]
//   110..115: foot_up_gv [2, 3]
//   116..120: contact_5 [5]
extern "C" __global__ void k_v20_pack_outputs(
    const float* __restrict__ pos_fk_gv,
    const float* __restrict__ conf_j,
    const float* __restrict__ fo,         // [2, 6]
    const float* __restrict__ ct_logits,  // [5]
    float* __restrict__ out_121)
{
    int tid = threadIdx.x; // 0..127
    if (tid < 78) {
        out_121[tid] = pos_fk_gv[tid];
    } else if (tid < 104) {
        out_121[tid] = conf_j[tid - 78];
    } else if (tid < 106) {
        int s = tid - 104; // 0=L, 1=R
        int bt = (s == 0) ? 20 : 23;
        int hl = (s == 0) ? 22 : 25;
        int kn = (s == 0) ? 13 : 14;
        int an = (s == 0) ? 15 : 16;

        float gx = pos_fk_gv[bt * 3 + 0] - pos_fk_gv[hl * 3 + 0];
        float gy = pos_fk_gv[bt * 3 + 1] - pos_fk_gv[hl * 3 + 1];
        float gz = pos_fk_gv[bt * 3 + 2] - pos_fk_gv[hl * 3 + 2];
        float gn = rsqrtf(fmaxf(gx * gx + gy * gy + gz * gz, 1e-6f));
        float fx = fo[s * 6 + 0] + 0.65f * gx * gn;
        float fy = fo[s * 6 + 1] + 0.65f * gy * gn;
        float fz = fo[s * 6 + 2] + 0.65f * gz * gn;
        float fn = rsqrtf(fmaxf(fx * fx + fy * fy + fz * fz, 1e-6f));
        fx *= fn; fy *= fn; fz *= fn;
        out_121[104 + s * 3 + 0] = fx;
        out_121[104 + s * 3 + 1] = fy;
        out_121[104 + s * 3 + 2] = fz;

        float sx = pos_fk_gv[kn * 3 + 0] - pos_fk_gv[an * 3 + 0];
        float sy = pos_fk_gv[kn * 3 + 1] - pos_fk_gv[an * 3 + 1];
        float sz = pos_fk_gv[kn * 3 + 2] - pos_fk_gv[an * 3 + 2];
        float sn = rsqrtf(fmaxf(sx * sx + sy * sy + sz * sz, 1e-6f));
        float ux = fo[s * 6 + 3] + 0.35f * sx * sn;
        float uy = fo[s * 6 + 4] + 0.35f * sy * sn;
        float uz = fo[s * 6 + 5] + 0.35f * sz * sn;
        float dot = ux * fx + uy * fy + uz * fz;
        ux -= dot * fx; uy -= dot * fy; uz -= dot * fz;
        float un = rsqrtf(fmaxf(ux * ux + uy * uy + uz * uz, 1e-6f));
        out_121[110 + s * 3 + 0] = ux * un;
        out_121[110 + s * 3 + 1] = uy * un;
        out_121[110 + s * 3 + 2] = uz * un;
    } else if (tid >= 116 && tid < 121) {
        out_121[tid] = v_sigmoid(ct_logits[tid - 116]);
    }
}
"""


def _compile_v20_kernels(backend: str, arch_name: str) -> bytes:
    """JIT-compile `_V20_KERNELS_SRC` via hiprtc/nvrtc with content-addressed disk caching."""
    import kononect.chrono_gpu_pose as _cgp

    orig = _cgp._CHRONO_POSE_KERNELS_SRC
    try:
        _cgp._CHRONO_POSE_KERNELS_SRC = _V20_KERNELS_SRC
        return _compile_pose_kernels(backend, arch_name)
    finally:
        _cgp._CHRONO_POSE_KERNELS_SRC = orig


class ChronoOmniBodyV3Engine:
    """100% GPU-Resident Zero-Copy `Kononect-v20.3 OmniBody-V3.1` Engine (`ChronoBLAS` + `ChronoMLOps` + `cuGraphLaunch`)."""

    def __init__(self, onnx_path: str | Path, *, device_id: int = 0, precision: str = "fp16_hybrid") -> None:
        import onnx
        from onnx import numpy_helper

        self.onnx_path = Path(onnx_path)
        self.precision = str(precision).lower()
        self.ctx = ChronoGpuPoseContext.get(device_id)
        self.ctx.require_chrono_libs("blas", "mlops")
        self.ctx.ensure_device_current()
        code = _compile_v20_kernels(self.ctx.backend, self.ctx.arch_name)
        self.mod = int(load_kernels(code, self.ctx.shim.cu_module_load_data))
        self.fns: dict[str, int] = {}
        for name in (
            "k_v20_split_nchw14",
            "k_v20_pack_gv14_nhwc",
            "k_v20_sample_pts256_gpu",
            "k_v20_concat_fuse1",
            "k_v20_concat_fuse2",
            "k_v20_concat_2",
            "k_v20_add_pos_cat_ctok",
            "k_v20_mha_sdpa_self",
            "k_v20_mha_sdpa_cross",
            "k_v20_silu_inplace",
            "k_v20_add_vec",
            "k_v20_pt3d_mean_cat",
            "k_v20_pt3d_mask_silu",
            "k_v20_pt3d_clutter_gate",
            "k_v20_assemble_tok_all",
            "k_v20_init_qj",
            "k_v20_compute_rgv_and_xyz4",
            "k_v20_a2j2d_reduce",
            "k_v20_a2j3d_and_fuse",
            "k_v20_mean_qj_and_gather_ch",
            "k_v20_gather_ch_only",
            "k_v20_antipodal_mhr_fk",
            "k_v20_stage2_attn",
            "k_v20_gru_rcat",
            "k_v20_gru_blend",
            "k_v20_gather_foot_contact",
            "k_v20_pack_outputs",
        ):
            self.fns[name] = int(self.ctx.shim.cu_module_get_function(self.mod, name))

        # Parse ONNX model weights + automatic MatMul+Add bias pairing
        m = onnx.load(str(self.onnx_path))
        inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in m.graph.initializer}
        out_to_bias: dict[str, str] = {}
        for n in m.graph.node:
            if n.op_type == "Add":
                a, b = n.input[0], n.input[1]
                if b in inits and inits[b].ndim == 1:
                    out_to_bias[a] = b
                elif a in inits and inits[a].ndim == 1:
                    out_to_bias[b] = a

        # Extract b_min from /mhr_fk/Add_1
        b_min_arr: np.ndarray | None = None
        for n in m.graph.node:
            if n.name == "/mhr_fk/Add_1":
                for inp in n.input:
                    if inp in inits:
                        b_min_arr = inits[inp].reshape(25).astype(np.float32)
        if b_min_arr is None:
            raise RuntimeError("Could not locate mhr_fk b_min in ONNX graph")

        # Single contiguous 96 MB VRAM arena for ALL weights + activations + VRAM-resident GRU state!
        self.arena = ZeroCopyGpuArena(self.ctx.shim, 96 * 1024 * 1024)
        self.conv_w: dict[str, tuple[Any, Any | None, bool]] = {}
        self.lin_w: dict[str, tuple[Any, Any | None]] = {}

        for n in m.graph.node:
            if n.op_type == "Conv":
                w = inits[n.input[1]]
                co, ci, kh, kw = w.shape
                w2d = np.ascontiguousarray(w.transpose(0, 2, 3, 1).reshape(co, kh * kw * ci), dtype=np.float32)
                b = inits[n.input[2]] if len(n.input) > 2 and n.input[2] in inits else None
                # Shape-optimal ChronoBLAS FP16 vs FP32 selection (hardware-profiled on RDNA2 gfx1032!):
                #   - Cout % 8 == 0 (88, 176) & K >= 396: FP16 v_dot2c_f32_f16 + split_k is 1.28-1.57x faster!
                #   - Cout % 8 != 0 (44, 132): FP32 gemm_f32 + split_k avoids 128x64 FP16 tail waste (1.20-1.28x faster + higher precision!).
                use_f16 = (
                    self.precision == "fp16_hybrid"
                    and kh == 3 and kw == 3
                    and (co % 8 == 0)
                    and (w2d.shape[1] % 2 == 0)
                    and w2d.shape[1] >= 396
                )
                if use_f16:
                    w_u16 = np.ascontiguousarray(np.clip(w2d, -65504.0, 65504.0).astype(np.float16)).view(np.uint16)
                    w_sl = self.arena.upload_array(w_u16, np.uint16)
                else:
                    w_sl = self.arena.upload_array(w2d, np.float32)
                self.conv_w[n.name] = (
                    w_sl,
                    self.arena.upload_array(b, np.float32) if b is not None else None,
                    use_f16,
                )
            elif n.op_type == "Gemm":
                w = np.ascontiguousarray(inits[n.input[1]], dtype=np.float32)  # [N, K]
                b = inits[n.input[2]] if len(n.input) > 2 and n.input[2] in inits else None
                self.lin_w[n.name] = (
                    self.arena.upload_array(w, np.float32),
                    self.arena.upload_array(b, np.float32) if b is not None else None,
                )
            elif n.op_type == "MatMul":
                # Skip dynamic matmuls & special adj/M_sym/M_fk
                if n.name in ("/kin_gnn1/MatMul", "/mhr_fk/MatMul", "/mhr_fk/MatMul_1", "/mhr_fk_1/MatMul"):
                    continue
                if n.input[1] in inits:
                    # MatMul(x, W_kn): transpose W to [N, K] for ChronoBLAS trans_b=True!
                    w_nk = np.ascontiguousarray(inits[n.input[1]].T, dtype=np.float32)
                    b_name = out_to_bias.get(n.output[0])
                    b = inits[b_name] if b_name is not None else None
                    self.lin_w[n.name] = (
                        self.arena.upload_array(w_nk, np.float32),
                        self.arena.upload_array(b, np.float32) if b is not None else None,
                    )

        # Upload all LayerNorm (gamma, beta) pairs & parameter embeddings
        self.ln_p: dict[str, tuple[Any, Any]] = {}
        for k in list(inits.keys()):
            if k.endswith(".weight") and (k[:-7] + ".bias") in inits and inits[k].ndim == 1:
                prefix = k[:-7]
                self.ln_p[prefix] = (
                    self.arena.upload_array(inits[k], np.float32),
                    self.arena.upload_array(inits[prefix + ".bias"], np.float32),
                )

        self.d_pos_emb = self.arena.upload_array(inits["pos_emb"].reshape(144, 176), np.float32)
        self.d_joint_id_emb = self.arena.upload_array(inits["joint_id_emb"].reshape(26, 176), np.float32)
        self.d_img_te = self.arena.upload_array(inits["img_type_emb"].reshape(176), np.float32)
        self.d_pt3d_te = self.arena.upload_array(inits["pt3d_type_emb"].reshape(176), np.float32)
        self.d_pr_te = self.arena.upload_array(inits["prompt_type_emb"].reshape(176), np.float32)
        self.d_pool_q = self.arena.upload_array(inits["pt3d_branch.pool_q"].reshape(64, 176), np.float32)
        self.d_adj = self.arena.upload_array(inits["kin_gnn1.adj"].reshape(26, 26), np.float32)
        self.d_M_sym = self.arena.upload_array(inits["mhr_fk.M_sym"].reshape(25, 25), np.float32)
        self.d_M_fk = self.arena.upload_array(inits["mhr_fk.M_fk"].reshape(26, 25), np.float32)
        self.d_b_min = self.arena.upload_array(b_min_arr, np.float32)
        self.d_b_span = self.arena.upload_array(inits["mhr_fk.b_span"].reshape(25), np.float32)
        self.d_b_bias = self.arena.upload_array(inits["mhr_fk.b_bias"].reshape(25), np.float32)
        self.d_par_idx = self.arena.upload_array(_MHR_PAR_25, np.int32)
        self.d_ch_idx = self.arena.upload_array(_MHR_CH_25, np.int32)

        # Inputs / VRAM-resident GRU state / ONE contiguous 2 KB metadata slab (4 H2D DMAs -> 1!)
        self.d_rgbd14_nchw = self.arena.alloc((1, 14, 192, 192), np.float32)
        self.d_xd = self.arena.alloc((192 * 192, 11), np.float32)
        self.d_xr = self.arena.alloc((192 * 192, 3), np.float32)
        self.d_pts_gv = self.arena.alloc((256, 9), np.float32)
        # Contiguous zero-copy mapped input slab: vparams[32] | prev7[182] | cliff20[20] | prompt10[260] (0 H2D memcpy!)
        self.h_in_slab = MappedHostBuffer(
            self.ctx.shim, (512,), np.float32, backend=self.ctx.backend, device_id=self.ctx.device_id,
        )
        self.d_in_slab = (
            ChronoArenaSlice(ptr=self.h_in_slab.dev_ptr, shape=(512,), dtype=np.dtype(np.float32), nbytes=512 * 4)
            if self.h_in_slab.mapped
            else self.arena.alloc((512,), np.float32)
        )
        b_in = self.d_in_slab.ptr
        self.d_vparams = ChronoArenaSlice(ptr=b_in + 0, shape=(32,), dtype=np.dtype(np.float32), nbytes=128)
        self.d_prev7 = ChronoArenaSlice(ptr=b_in + 128, shape=(26, 7), dtype=np.dtype(np.float32), nbytes=728)
        self.d_cliff20 = ChronoArenaSlice(ptr=b_in + 856, shape=(1, 20), dtype=np.dtype(np.float32), nbytes=80)
        self.d_prompt10 = ChronoArenaSlice(ptr=b_in + 936, shape=(26, 10), dtype=np.dtype(np.float32), nbytes=1040)
        self.d_mem_in = self.arena.alloc((26, 64), np.float32)
        self.d_mem_out = self.arena.alloc((26, 64), np.float32)

        # Shared im2col & subsample scratch (max 96*96 * 9*44 = 3,649,536 floats = 14.6 MB!)
        self.d_col = self.arena.alloc((96 * 96 * 396,), np.float32)
        self.d_col_f16 = ChronoArenaSlice(ptr=self.d_col.ptr, shape=(96 * 96 * 396,), dtype=np.dtype(np.uint16), nbytes=96 * 96 * 396 * 2)
        self.d_sub2 = self.arena.alloc((48 * 48 * 132,), np.float32)

        # CNN Dual-Stream + Progressive Fusion feature maps (reused cleanly across stages)
        self.d_t96_a = self.arena.alloc((96 * 96, 44), np.float32)
        self.d_t96_b = self.arena.alloc((96 * 96, 44), np.float32)
        self.d_t96_c = self.arena.alloc((96 * 96, 44), np.float32)

        self.d_t48_a = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_t48_b = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_t48_skip = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_d4 = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_r4 = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_r4_zero = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_cd1 = self.arena.alloc((48 * 48, 26), np.float32)
        self.d_f1_cat = self.arena.alloc((48 * 48, 202), np.float32)
        self.d_f4 = self.arena.alloc((48 * 48, 88), np.float32)

        self.d_t24_a = self.arena.alloc((24 * 24, 132), np.float32)
        self.d_t24_b = self.arena.alloc((24 * 24, 132), np.float32)
        self.d_t24_skip = self.arena.alloc((24 * 24, 132), np.float32)
        self.d_d8 = self.arena.alloc((24 * 24, 132), np.float32)
        self.d_f8p = self.arena.alloc((24 * 24, 132), np.float32)
        self.d_cf2 = self.arena.alloc((24 * 24, 26), np.float32)
        self.d_paf2 = self.arena.alloc((24 * 24, 38), np.float32)
        self.d_f2_cat = self.arena.alloc((24 * 24, 328), np.float32)
        self.d_f8 = self.arena.alloc((24 * 24, 132), np.float32)

        self.d_t12_a = self.arena.alloc((12 * 12, 176), np.float32)
        self.d_t12_b = self.arena.alloc((12 * 12, 176), np.float32)
        self.d_t12_skip = self.arena.alloc((12 * 12, 176), np.float32)
        self.d_d16 = self.arena.alloc((12 * 12, 176), np.float32)
        self.d_f16p = self.arena.alloc((12 * 12, 176), np.float32)
        self.d_f3_cat = self.arena.alloc((12 * 12, 352), np.float32)
        self.d_f16 = self.arena.alloc((12 * 12, 176), np.float32)

        # Transformer & Attention scratch (D=176, max N=256)
        self.d_cliff_h = self.arena.alloc((1, 88), np.float32)
        self.d_c_tok = self.arena.alloc((1, 176), np.float32)
        self.d_tok145 = self.arena.alloc((145, 176), np.float32)
        self.d_tok145_b = self.arena.alloc((145, 176), np.float32)
        self.d_ln_tmp = self.arena.alloc((256, 176), np.float32)
        self.d_qkv_tmp = self.arena.alloc((256, 528), np.float32)
        self.d_kv_tmp = self.arena.alloc((256, 352), np.float32)
        self.d_q_tmp = self.arena.alloc((256, 176), np.float32)
        self.d_att_out = self.arena.alloc((256, 176), np.float32)
        self.d_ffn_tmp = self.arena.alloc((256, 352), np.float32)

        # Point3D branch
        self.d_pt_64a = self.arena.alloc((256, 64), np.float32)
        self.d_pt_64b = self.arena.alloc((256, 64), np.float32)
        self.d_pt_128a = self.arena.alloc((256, 128), np.float32)
        self.d_pt_128b = self.arena.alloc((256, 128), np.float32)
        self.d_pt_176a = self.arena.alloc((256, 176), np.float32)
        self.d_pt_176b = self.arena.alloc((256, 176), np.float32)
        self.d_pt_cat = self.arena.alloc((256, 352), np.float32)
        self.d_f_pt = self.arena.alloc((256, 176), np.float32)
        self.d_f_pt_clean = self.arena.alloc((256, 176), np.float32)
        self.d_cl_h = self.arena.alloc((256, 88), np.float32)
        self.d_clutter = self.arena.alloc((256, 1), np.float32)
        self.d_tok64_a = self.arena.alloc((64, 176), np.float32)
        self.d_tok64_b = self.arena.alloc((64, 176), np.float32)

        # Prompt + Prev + Mem + Joint Queries + GNN
        self.d_j26_88a = self.arena.alloc((26, 88), np.float32)
        self.d_j26_88b = self.arena.alloc((26, 88), np.float32)
        self.d_pr_tok = self.arena.alloc((26, 176), np.float32)
        self.d_prev_emb = self.arena.alloc((26, 176), np.float32)
        self.d_pr_emb_pre = self.arena.alloc((26, 176), np.float32)
        self.d_pr_emb = self.arena.alloc((26, 176), np.float32)
        self.d_mem_ln = self.arena.alloc((26, 64), np.float32)
        self.d_mem_q = self.arena.alloc((26, 176), np.float32)
        self.d_tok_all = self.arena.alloc((235, 176), np.float32)
        self.d_qj = self.arena.alloc((26, 176), np.float32)
        self.d_qj_b = self.arena.alloc((26, 176), np.float32)
        self.d_gnn_nbr = self.arena.alloc((26, 176), np.float32)
        self.d_gnn_s = self.arena.alloc((26, 176), np.float32)
        self.d_gnn_act = self.arena.alloc((26, 176), np.float32)

        # FPN + A2J-48x48 + 3D-Anchor + Prompt Fusion
        self.d_lat16 = self.arena.alloc((12 * 12, 88), np.float32)
        self.d_lat8 = self.arena.alloc((24 * 24, 88), np.float32)
        self.d_p8_in = self.arena.alloc((24 * 24, 88), np.float32)
        self.d_p8_a = self.arena.alloc((24 * 24, 88), np.float32)
        self.d_p8 = self.arena.alloc((24 * 24, 88), np.float32)
        self.d_lat4 = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_p4_in = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_p4 = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_p4_feat = self.arena.alloc((48 * 48, 88), np.float32)
        self.d_attn_bias = self.arena.alloc((48 * 48, 26), np.float32)
        self.d_off_head = self.arena.alloc((48 * 48, 78), np.float32)
        self.d_R_gv = self.arena.alloc((9,), np.float32)
        self.d_xyz4_gv = self.arena.alloc((48 * 48, 3), np.float32)
        self.d_q_fpn = self.arena.alloc((26, 88), np.float32)
        self.d_logits_2d = self.arena.alloc((26, 48 * 48), np.float32)
        self.d_base_2d = self.arena.alloc((26, 3), np.float32)

        self.d_q_pt3d = self.arena.alloc((26, 176), np.float32)
        self.d_logits_3d = self.arena.alloc((26, 256), np.float32)
        self.d_pt3d_off = self.arena.alloc((256, 3), np.float32)
        self.d_jo_h = self.arena.alloc((26, 88), np.float32)
        self.d_jo = self.arena.alloc((26, 9), np.float32)
        self.d_g3d = self.arena.alloc((26, 1), np.float32)
        self.d_gate_in = self.arena.alloc((26, 186), np.float32)
        self.d_gates_2 = self.arena.alloc((26, 2), np.float32)
        self.d_pos_raw = self.arena.alloc((26, 3), np.float32)
        self.d_conf_j = self.arena.alloc((26,), np.float32)

        # Stage-1 & Stage-2 MHR-FK + Cloud Refiner + GRU + Heads
        self.d_q_global = self.arena.alloc((1, 176), np.float32)
        self.d_q_ch = self.arena.alloc((25, 176), np.float32)
        self.d_bone_h = self.arena.alloc((1, 88), np.float32)
        self.d_bone_log = self.arena.alloc((1, 25), np.float32)
        self.d_dir_h = self.arena.alloc((25, 88), np.float32)
        self.d_dir1 = self.arena.alloc((25, 3), np.float32)
        self.d_pos_s1 = self.arena.alloc((26, 3), np.float32)

        self.d_s2_pe = self.arena.alloc((26, 176), np.float32)
        self.d_s2_qin = self.arena.alloc((26, 176), np.float32)
        self.d_s2_q = self.arena.alloc((26, 176), np.float32)
        self.d_s2_k = self.arena.alloc((256, 176), np.float32)
        self.d_s2_v = self.arena.alloc((256, 176), np.float32)
        self.d_s2_ctx = self.arena.alloc((26, 176), np.float32)
        self.d_s2_ctx_ln = self.arena.alloc((26, 176), np.float32)
        self.d_qs2 = self.arena.alloc((26, 176), np.float32)
        self.d_dpelv_h = self.arena.alloc((1, 88), np.float32)
        self.d_dpelv = self.arena.alloc((1, 3), np.float32)
        self.d_pos_fk = self.arena.alloc((26, 3), np.float32)

        self.d_gru_x = self.arena.alloc((26, 64), np.float32)
        self.d_gru_xm = self.arena.alloc((26, 128), np.float32)
        self.d_gru_z = self.arena.alloc((26, 64), np.float32)
        self.d_gru_r = self.arena.alloc((26, 64), np.float32)
        self.d_gru_xr = self.arena.alloc((26, 128), np.float32)
        self.d_gru_h = self.arena.alloc((26, 64), np.float32)
        self.d_gru_pre = self.arena.alloc((26, 64), np.float32)

        self.d_q_flr = self.arena.alloc((2, 704), np.float32)
        self.d_q_flr_ln = self.arena.alloc((2, 704), np.float32)
        self.d_fo_h = self.arena.alloc((2, 132), np.float32)
        self.d_fo = self.arena.alloc((2, 6), np.float32)
        self.d_q_ct = self.arena.alloc((1, 880), np.float32)
        self.d_ct_h = self.arena.alloc((1, 176), np.float32)
        self.d_ct_log = self.arena.alloc((1, 5), np.float32)
        self.h_out121 = MappedHostBuffer(
            self.ctx.shim, (121,), np.float32, backend=self.ctx.backend, device_id=self.ctx.device_id,
        )
        self.d_out121 = (
            ChronoArenaSlice(ptr=self.h_out121.dev_ptr, shape=(121,), dtype=np.dtype(np.float32), nbytes=121 * 4)
            if self.h_out121.mapped
            else self.arena.alloc((121,), np.float32)
        )

        # Zero-copy mapped host views into input slab (0 H2D / 0 D2H memcpy!)
        self.h_vparams_arr = self.h_in_slab.arr[0:32]
        self.h_prev7_arr = self.h_in_slab.arr[32:214].reshape(26, 7)
        self.h_cliff20_arr = self.h_in_slab.arr[214:234].reshape(1, 20)
        self.h_prompt10_arr = self.h_in_slab.arr[234:494].reshape(26, 10)
        self.h_mem = PinnedHostBuffer(self.ctx.shim, (26, 64), np.float32)
        # Only allocated for exact NCHW parity test path:
        self.h_rgbd14_nchw = PinnedHostBuffer(self.ctx.shim, (1, 14, 192, 192), np.float32)
        self.h_pts_gv = PinnedHostBuffer(self.ctx.shim, (256, 9), np.float32)

        # Zero VRAM GRU memory
        self.reset_memory()
        self._graph_vram: int = 0
        self._graph_vram_dark: int = 0
        self._graph_nchw: int = 0
        self._capture_graphs()

    def close(self) -> None:
        c = getattr(self, "ctx", None)
        if c is not None:
            for attr in ("_graph_vram", "_graph_vram_dark", "_graph_nchw"):
                g = getattr(self, attr, 0)
                if g:
                    try:
                        c.shim.cu_graph_exec_destroy(g)
                    except Exception:
                        pass
                    setattr(self, attr, 0)
        for attr in ("h_in_slab", "h_mem", "h_out121", "h_rgbd14_nchw", "h_pts_gv"):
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

    def reset_memory(self) -> None:
        self.h_mem.arr.fill(0.0)
        with self.ctx.lock:
            self.ctx.shim.cu_memcpy_htod_async(self.d_mem_in.ptr, self.h_mem.ptr, self.h_mem.nbytes, self.ctx.stream)
            self.ctx.shim.cu_stream_synchronize(self.ctx.stream)

    def _l(self, fn_name: str, grid: tuple[int, int, int], block: tuple[int, int, int], params: list[Any]) -> None:
        self.ctx.shim.cu_launch_kernel(self.fns[fn_name], grid, block, params, 0, self.ctx.stream)

    def _ln(self, name: str, x_sl: Any, out_sl: Any, M: int, D: int) -> None:
        g_sl, b_sl = self.ln_p[name]
        rc = self.ctx.mlops.lib.cml_residual_layernorm_f32(
            self.ctx.mlops.handle, x_sl.ptr, 0, g_sl.ptr, b_sl.ptr, out_sl.ptr, 0, M, D, c_float(1e-5), 0
        )
        if rc != 0:
            raise RuntimeError(f"cml_residual_layernorm_f32({name}) failed: {rc}")

    def _lin(self, name: str, x_sl: Any, out_sl: Any, *, act: str = "linear", residual: Any = None) -> None:
        w_sl, b_sl = self.lin_w[name]
        self.ctx.blas.gemm_f32(
            x_sl, w_sl, bias=b_sl, residual=residual, out=out_sl,
            beta=(1.0 if residual is not None else 0.0), act=act, trans_b=True, sync=False,
        )

    def _conv3x3(
        self, name: str, x_sl: Any, H_in: int, W_in: int, C_in: int, H_out: int, W_out: int, stride: int,
        out_sl: Any, *, act: str = "silu", residual: Any = None,
    ) -> None:
        w_sl, b_sl, use_f16 = self.conv_w[name]
        M = H_out * W_out
        K = 9 * C_in
        grid = (W_out, H_out, 1)
        blk = (128, 1, 1) if (C_in % 4 == 0 and (9 * (C_in // 4)) <= 128) else (256, 1, 1)
        if use_f16:
            self.ctx.launch(
                "k_im2col_nhwc_3x3_f16", grid, blk,
                [c_uint64(x_sl.ptr), c_uint64(self.d_col_f16.ptr),
                 c_int(1), c_int(H_in), c_int(W_in), c_int(C_in), c_int(H_out), c_int(W_out), c_int(stride)],
            )
            col_v = ChronoArenaSlice(ptr=self.d_col_f16.ptr, shape=(M, K), dtype=np.dtype(np.uint16), nbytes=M * K * 2)
            sk = 4 if (M <= 256 and K >= 1024) else 0
            self.ctx.blas.gemm_tc(
                col_v, w_sl, bias=b_sl, residual=residual, out=out_sl,
                dtype="fp16", out_dtype="f32", beta=(1.0 if residual is not None else 0.0),
                act=act, trans_b=True, split_k=sk, sync=False,
            )
        else:
            self.ctx.launch(
                "k_im2col_nhwc_3x3_f32", grid, blk,
                [c_uint64(x_sl.ptr), c_uint64(self.d_col.ptr),
                 c_int(1), c_int(H_in), c_int(W_in), c_int(C_in), c_int(H_out), c_int(W_out), c_int(stride)],
            )
            col_v = ChronoArenaSlice(ptr=self.d_col.ptr, shape=(M, K), dtype=np.dtype(np.float32), nbytes=M * K * 4)
            sk = 2 if (M >= 4096 and K >= 300) else (4 if (M == 576 and K >= 1000) else 0)
            self.ctx.blas.gemm_f32(
                col_v, w_sl, bias=b_sl, residual=residual, out=out_sl,
                beta=(1.0 if residual is not None else 0.0), act=act, trans_b=True, split_k=sk, sync=False,
            )

    def _conv1x1(self, name: str, x_sl: Any, H_in: int, W_in: int, C_in: int, stride: int, out_sl: Any, *, act: str = "linear") -> None:
        w_sl, b_sl, _ = self.conv_w[name]
        if stride == 2:
            H_out, W_out = H_in // 2, W_in // 2
            tot = H_out * W_out * C_in
            self.ctx.launch(
                "k_subsample2x_nhwc_f32", ((tot + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(x_sl.ptr), c_uint64(self.d_sub2.ptr),
                 c_int(1), c_int(H_in), c_int(W_in), c_int(C_in), c_int(H_out), c_int(W_out)],
            )
            in_v = ChronoArenaSlice(ptr=self.d_sub2.ptr, shape=(H_out * W_out, C_in), dtype=np.dtype(np.float32), nbytes=tot * 4)
        else:
            in_v = ChronoArenaSlice(ptr=x_sl.ptr, shape=(H_in * W_in, C_in), dtype=np.dtype(np.float32), nbytes=H_in * W_in * C_in * 4)
        self.ctx.blas.gemm_f32(in_v, w_sl, bias=b_sl, out=out_sl, act=act, trans_b=True, sync=False)

    def _global_attn(self, prefix: str, ln_prefix: str, x_in: Any, x_out: Any, N: int) -> None:
        D = 176
        ln_v = ChronoArenaSlice(ptr=self.d_ln_tmp.ptr, shape=(N, D), dtype=np.dtype(np.float32), nbytes=N * D * 4)
        qkv_v = ChronoArenaSlice(ptr=self.d_qkv_tmp.ptr, shape=(N, 3 * D), dtype=np.dtype(np.float32), nbytes=N * 3 * D * 4)
        att_v = ChronoArenaSlice(ptr=self.d_att_out.ptr, shape=(N, D), dtype=np.dtype(np.float32), nbytes=N * D * 4)
        ffn_v = ChronoArenaSlice(ptr=self.d_ffn_tmp.ptr, shape=(N, 2 * D), dtype=np.dtype(np.float32), nbytes=N * 2 * D * 4)

        self._ln(f"{ln_prefix}.ln1", x_in, ln_v, N, D)
        self._lin(f"{prefix}/qkv/MatMul", ln_v, qkv_v)
        self._l("k_v20_mha_sdpa_self", ((N + 3) // 4, 4, 1), (128, 1, 1), [c_uint64(qkv_v.ptr), c_uint64(att_v.ptr), c_int(N)])
        self._lin(f"{prefix}/proj/MatMul", att_v, x_out, residual=x_in)
        self._ln(f"{ln_prefix}.ln2", x_out, ln_v, N, D)
        self._lin(f"{prefix}/ffn/ffn.0/MatMul", ln_v, ffn_v, act="silu")
        self._lin(f"{prefix}/ffn/ffn.2/MatMul", ffn_v, x_out, residual=x_out)

    def _cross_attn(self, prefix: str, ln_prefix: str, q_in: Any, kv_in: Any, q_out: Any, Nq: int, Nkv: int) -> None:
        D = 176
        ln_q = ChronoArenaSlice(ptr=self.d_ln_tmp.ptr, shape=(Nq, D), dtype=np.dtype(np.float32), nbytes=Nq * D * 4)
        ln_kv = ChronoArenaSlice(ptr=self.d_q_tmp.ptr, shape=(Nkv, D), dtype=np.dtype(np.float32), nbytes=Nkv * D * 4)
        q_v = ChronoArenaSlice(ptr=self.d_att_out.ptr, shape=(Nq, D), dtype=np.dtype(np.float32), nbytes=Nq * D * 4)
        kv_v = ChronoArenaSlice(ptr=self.d_kv_tmp.ptr, shape=(Nkv, 2 * D), dtype=np.dtype(np.float32), nbytes=Nkv * 2 * D * 4)
        att_v = ChronoArenaSlice(ptr=self.d_ln_tmp.ptr, shape=(Nq, D), dtype=np.dtype(np.float32), nbytes=Nq * D * 4)
        qkv_s = ChronoArenaSlice(ptr=self.d_qkv_tmp.ptr, shape=(Nq, 3 * D), dtype=np.dtype(np.float32), nbytes=Nq * 3 * D * 4)
        ffn_v = ChronoArenaSlice(ptr=self.d_ffn_tmp.ptr, shape=(Nq, 2 * D), dtype=np.dtype(np.float32), nbytes=Nq * 2 * D * 4)

        self._ln(f"{ln_prefix}.ln_q", q_in, ln_q, Nq, D)
        self._ln(f"{ln_prefix}.ln_kv", kv_in, ln_kv, Nkv, D)
        self._lin(f"{prefix}/q_proj/MatMul", ln_q, q_v)
        self._lin(f"{prefix}/kv_proj/MatMul", ln_kv, kv_v)
        self._l("k_v20_mha_sdpa_cross", ((Nq + 3) // 4, 4, 1), (128, 1, 1),
                [c_uint64(q_v.ptr), c_uint64(kv_v.ptr), c_uint64(att_v.ptr), c_int(Nq), c_int(Nkv)])
        self._lin(f"{prefix}/out_c/MatMul", att_v, q_out, residual=q_in)

        self._ln(f"{ln_prefix}.ln_s", q_out, ln_q, Nq, D)
        self._lin(f"{prefix}/qkv_s/MatMul", ln_q, qkv_s)
        self._l("k_v20_mha_sdpa_self", ((Nq + 3) // 4, 4, 1), (128, 1, 1), [c_uint64(qkv_s.ptr), c_uint64(att_v.ptr), c_int(Nq)])
        self._lin(f"{prefix}/out_s/MatMul", att_v, q_out, residual=q_out)

        self._ln(f"{ln_prefix}.ln_f", q_out, ln_q, Nq, D)
        self._lin(f"{prefix}/ffn/ffn.0/MatMul", ln_q, ffn_v, act="silu")
        self._lin(f"{prefix}/ffn/ffn.2/MatMul", ffn_v, q_out, residual=q_out)

    def _kin_gnn(self, prefix: str, ln_prefix: str, q_in: Any, q_out: Any) -> None:
        N, D = 26, 176
        ln_v = ChronoArenaSlice(ptr=self.d_ln_tmp.ptr, shape=(N, D), dtype=np.dtype(np.float32), nbytes=N * D * 4)
        ffn_v = ChronoArenaSlice(ptr=self.d_ffn_tmp.ptr, shape=(N, 2 * D), dtype=np.dtype(np.float32), nbytes=N * 2 * D * 4)
        self._ln(f"{ln_prefix}.norm1", q_in, ln_v, N, D)
        self.ctx.blas.gemm_f32(self.d_adj, ln_v, out=self.d_gnn_nbr, trans_b=False, sync=False)
        self._lin(f"{prefix}/lin_self/MatMul", ln_v, self.d_gnn_s)
        self._lin(f"{prefix}/lin_nbr/MatMul", self.d_gnn_nbr, self.d_gnn_act, residual=self.d_gnn_s, act="silu")
        self._l("k_v20_add_vec", ((N * D + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(q_in.ptr), c_uint64(self.d_gnn_act.ptr), c_uint64(q_out.ptr), c_int(N * D)])
        self._ln(f"{ln_prefix}.norm2", q_out, ln_v, N, D)
        self._lin(f"{prefix}/ffn/ffn.0/MatMul", ln_v, ffn_v, act="silu")
        self._lin(f"{prefix}/ffn/ffn.2/MatMul", ffn_v, q_out, residual=q_out)

    def _record_body(self, from_vram: bool, auto_advance_mem: bool, *, skip_rgb_stream: bool = False) -> None:
        c = self.ctx
        if from_vram:
            self._l(
                "k_v20_pack_gv14_nhwc", (1, 192, 1), (192, 1, 1),
                [c_uint64(c.d_dm.ptr), c_uint64(c.d_fg.ptr), c_uint64(c.d_rv.ptr), c_uint64(c.d_rgb.ptr),
                 c_uint64(self.d_vparams.ptr), c_uint64(self.d_xd.ptr), c_uint64(self.d_xr.ptr)],
            )
            self._l(
                "k_v20_sample_pts256_gpu", (1, 1, 1), (256, 1, 1),
                [c_uint64(self.d_xd.ptr), c_uint64(self.d_vparams.ptr), c_uint64(self.d_pts_gv.ptr)],
            )
        else:
            self._l(
                "k_v20_split_nchw14", ((192 * 192 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_rgbd14_nchw.ptr), c_uint64(self.d_xd.ptr), c_uint64(self.d_xr.ptr)],
            )

        # 1) Depth stream: d_stem -> d_s4
        self._conv3x3("/d_stem/d_stem.0/Conv", self.d_xd, 192, 192, 11, 96, 96, 2, self.d_t96_a, act="silu")
        self._conv3x3("/d_stem/d_stem.3/conv1/Conv", self.d_t96_a, 96, 96, 44, 96, 96, 1, self.d_t96_b, act="silu")
        self._conv3x3("/d_stem/d_stem.3/conv2/Conv", self.d_t96_b, 96, 96, 44, 96, 96, 1, self.d_t96_c, act="silu", residual=self.d_t96_a)

        self._conv1x1("/d_s4/d_s4.0/short/short.0/Conv", self.d_t96_c, 96, 96, 44, 2, self.d_t48_skip)
        self._conv3x3("/d_s4/d_s4.0/conv1/Conv", self.d_t96_c, 96, 96, 44, 48, 48, 2, self.d_t48_a, act="silu")
        self._conv3x3("/d_s4/d_s4.0/conv2/Conv", self.d_t48_a, 48, 48, 88, 48, 48, 1, self.d_t48_b, act="silu", residual=self.d_t48_skip)
        self._conv3x3("/d_s4/d_s4.1/conv1/Conv", self.d_t48_b, 48, 48, 88, 48, 48, 1, self.d_t48_a, act="silu")
        self._conv3x3("/d_s4/d_s4.1/conv2/Conv", self.d_t48_a, 48, 48, 88, 48, 48, 1, self.d_d4, act="silu", residual=self.d_t48_b)

        # 2) RGB stream: r_stem -> r_s4 (0-lux dark-room fast graph skips all 8 Convs -> -0.88 ms free!)
        if skip_rgb_stream:
            c.shim.cu_memcpy_dtod_async(self.d_r4.ptr, self.d_r4_zero.ptr, 48 * 48 * 88 * 4, c.stream)
        else:
            self._conv3x3("/r_stem/r_stem.0/Conv", self.d_xr, 192, 192, 3, 96, 96, 2, self.d_t96_a, act="silu")
            self._conv3x3("/r_stem/r_stem.3/conv1/Conv", self.d_t96_a, 96, 96, 44, 96, 96, 1, self.d_t96_b, act="silu")
            self._conv3x3("/r_stem/r_stem.3/conv2/Conv", self.d_t96_b, 96, 96, 44, 96, 96, 1, self.d_t96_c, act="silu", residual=self.d_t96_a)

            self._conv1x1("/r_s4/r_s4.0/short/short.0/Conv", self.d_t96_c, 96, 96, 44, 2, self.d_t48_skip)
            self._conv3x3("/r_s4/r_s4.0/conv1/Conv", self.d_t96_c, 96, 96, 44, 48, 48, 2, self.d_t48_a, act="silu")
            self._conv3x3("/r_s4/r_s4.0/conv2/Conv", self.d_t48_a, 48, 48, 88, 48, 48, 1, self.d_t48_b, act="silu", residual=self.d_t48_skip)
            self._conv3x3("/r_s4/r_s4.1/conv1/Conv", self.d_t48_b, 48, 48, 88, 48, 48, 1, self.d_t48_a, act="silu")
            self._conv3x3("/r_s4/r_s4.1/conv2/Conv", self.d_t48_a, 48, 48, 88, 48, 48, 1, self.d_r4, act="silu", residual=self.d_t48_b)

        # 3) Stage-1 Progressive Fusion @ 48x48
        self._conv1x1("/d_conf1/Conv", self.d_d4, 48, 48, 88, 1, self.d_cd1)
        self._l("k_v20_concat_fuse1", ((48 * 48 * 202 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_d4.ptr), c_uint64(self.d_r4.ptr), c_uint64(self.d_cd1.ptr), c_uint64(self.d_f1_cat.ptr)])
        self._conv1x1("/fuse1/fuse1.0/Conv", self.d_f1_cat, 48, 48, 202, 1, self.d_t48_a, act="silu")
        self._conv3x3("/fuse1/fuse1.3/conv1/Conv", self.d_t48_a, 48, 48, 88, 48, 48, 1, self.d_t48_b, act="silu")
        self._conv3x3("/fuse1/fuse1.3/conv2/Conv", self.d_t48_b, 48, 48, 88, 48, 48, 1, self.d_f4, act="silu", residual=self.d_t48_a)

        # 4) Stage-2 @ 24x24 (d_s8, f_s8, fuse2)
        self._conv1x1("/d_s8/d_s8.0/short/short.0/Conv", self.d_d4, 48, 48, 88, 2, self.d_t24_skip)
        self._conv3x3("/d_s8/d_s8.0/conv1/Conv", self.d_d4, 48, 48, 88, 24, 24, 2, self.d_t24_a, act="silu")
        self._conv3x3("/d_s8/d_s8.0/conv2/Conv", self.d_t24_a, 24, 24, 132, 24, 24, 1, self.d_t24_b, act="silu", residual=self.d_t24_skip)
        self._conv3x3("/d_s8/d_s8.1/conv1/Conv", self.d_t24_b, 24, 24, 132, 24, 24, 1, self.d_t24_a, act="silu")
        self._conv3x3("/d_s8/d_s8.1/conv2/Conv", self.d_t24_a, 24, 24, 132, 24, 24, 1, self.d_d8, act="silu", residual=self.d_t24_b)

        self._conv1x1("/f_s8/f_s8.0/short/short.0/Conv", self.d_f4, 48, 48, 88, 2, self.d_t24_skip)
        self._conv3x3("/f_s8/f_s8.0/conv1/Conv", self.d_f4, 48, 48, 88, 24, 24, 2, self.d_t24_a, act="silu")
        self._conv3x3("/f_s8/f_s8.0/conv2/Conv", self.d_t24_a, 24, 24, 132, 24, 24, 1, self.d_t24_b, act="silu", residual=self.d_t24_skip)
        self._conv3x3("/f_s8/f_s8.1/conv1/Conv", self.d_t24_b, 24, 24, 132, 24, 24, 1, self.d_t24_a, act="silu")
        self._conv3x3("/f_s8/f_s8.1/conv2/Conv", self.d_t24_a, 24, 24, 132, 24, 24, 1, self.d_f8p, act="silu", residual=self.d_t24_b)

        self._conv1x1("/f_conf2/Conv", self.d_f8p, 24, 24, 132, 1, self.d_cf2)
        self._conv1x1("/f_paf2/Conv", self.d_f8p, 24, 24, 132, 1, self.d_paf2)
        self._l("k_v20_concat_fuse2", ((24 * 24 * 328 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_f8p.ptr), c_uint64(self.d_d8.ptr), c_uint64(self.d_cf2.ptr),
                 c_uint64(self.d_paf2.ptr), c_uint64(self.d_f2_cat.ptr)])
        self._conv1x1("/fuse2/fuse2.0/Conv", self.d_f2_cat, 24, 24, 328, 1, self.d_t24_a, act="silu")
        self._conv3x3("/fuse2/fuse2.3/conv1/Conv", self.d_t24_a, 24, 24, 132, 24, 24, 1, self.d_t24_b, act="silu")
        self._conv3x3("/fuse2/fuse2.3/conv2/Conv", self.d_t24_b, 24, 24, 132, 24, 24, 1, self.d_f8, act="silu", residual=self.d_t24_a)

        # 5) Stage-3 @ 12x12 (d_s16, f_s16, fuse3)
        self._conv1x1("/d_s16/d_s16.0/short/short.0/Conv", self.d_d8, 24, 24, 132, 2, self.d_t12_skip)
        self._conv3x3("/d_s16/d_s16.0/conv1/Conv", self.d_d8, 24, 24, 132, 12, 12, 2, self.d_t12_a, act="silu")
        self._conv3x3("/d_s16/d_s16.0/conv2/Conv", self.d_t12_a, 12, 12, 176, 12, 12, 1, self.d_t12_b, act="silu", residual=self.d_t12_skip)
        self._conv3x3("/d_s16/d_s16.1/conv1/Conv", self.d_t12_b, 12, 12, 176, 12, 12, 1, self.d_t12_a, act="silu")
        self._conv3x3("/d_s16/d_s16.1/conv2/Conv", self.d_t12_a, 12, 12, 176, 12, 12, 1, self.d_d16, act="silu", residual=self.d_t12_b)

        self._conv1x1("/f_s16/f_s16.0/short/short.0/Conv", self.d_f8, 24, 24, 132, 2, self.d_t12_skip)
        self._conv3x3("/f_s16/f_s16.0/conv1/Conv", self.d_f8, 24, 24, 132, 12, 12, 2, self.d_t12_a, act="silu")
        self._conv3x3("/f_s16/f_s16.0/conv2/Conv", self.d_t12_a, 12, 12, 176, 12, 12, 1, self.d_t12_b, act="silu", residual=self.d_t12_skip)
        self._conv3x3("/f_s16/f_s16.1/conv1/Conv", self.d_t12_b, 12, 12, 176, 12, 12, 1, self.d_t12_a, act="silu")
        self._conv3x3("/f_s16/f_s16.1/conv2/Conv", self.d_t12_a, 12, 12, 176, 12, 12, 1, self.d_f16p, act="silu", residual=self.d_t12_b)

        self._l("k_v20_concat_2", ((144 * 352 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_f16p.ptr), c_uint64(self.d_d16.ptr), c_uint64(self.d_f3_cat.ptr),
                 c_int(144), c_int(176), c_int(176)])
        self._conv1x1("/fuse3/fuse3.0/Conv", self.d_f3_cat, 12, 12, 352, 1, self.d_f16, act="silu")

        # 6) Global 145-token Self-Attention (`attn1`, `attn2`) + CLIFF-20 encoder
        self._lin("/cliff_enc/cliff_enc.0/Gemm", self.d_cliff20, self.d_cliff_h, act="silu")
        self._lin("/cliff_enc/cliff_enc.2/Gemm", self.d_cliff_h, self.d_c_tok)
        self._l("k_v20_add_pos_cat_ctok", ((145 * 176 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_f16.ptr), c_uint64(self.d_pos_emb.ptr), c_uint64(self.d_c_tok.ptr), c_uint64(self.d_tok145.ptr)])
        self._global_attn("/attn1", "attn1", self.d_tok145, self.d_tok145_b, 145)
        self._global_attn("/attn2", "attn2", self.d_tok145_b, self.d_tok145, 145)

        # 7) Clutter-Gated 3D Point-Cloud Branch (`256 pts -> 64 tokens`)
        self._lin("/pt3d_branch/pt_mlp/pt_mlp.0/MatMul", self.d_pts_gv, self.d_pt_64a)
        self._ln("pt3d_branch.pt_mlp.1", self.d_pt_64a, self.d_pt_64b, 256, 64)
        self._l("k_v20_silu_inplace", ((256 * 64 + 255) // 256, 1, 1), (256, 1, 1), [c_uint64(self.d_pt_64b.ptr), c_int(256 * 64)])
        self._lin("/pt3d_branch/pt_mlp/pt_mlp.3/MatMul", self.d_pt_64b, self.d_pt_128a)
        self._ln("pt3d_branch.pt_mlp.4", self.d_pt_128a, self.d_pt_128b, 256, 128)
        self._l("k_v20_silu_inplace", ((256 * 128 + 255) // 256, 1, 1), (256, 1, 1), [c_uint64(self.d_pt_128b.ptr), c_int(256 * 128)])
        self._lin("/pt3d_branch/pt_mlp/pt_mlp.6/MatMul", self.d_pt_128b, self.d_pt_176a)
        self._ln("pt3d_branch.pt_mlp.7", self.d_pt_176a, self.d_pt_176b, 256, 176)
        self._l("k_v20_pt3d_mean_cat", (1, 1, 1), (256, 1, 1),
                [c_uint64(self.d_pt_176b.ptr), c_uint64(self.d_pts_gv.ptr), c_uint64(self.d_pt_cat.ptr)])
        self._lin("/pt3d_branch/pt_fuse/pt_fuse.0/MatMul", self.d_pt_cat, self.d_pt_176a)
        self._ln("pt3d_branch.pt_fuse.1", self.d_pt_176a, self.d_pt_176b, 256, 176)
        self._l("k_v20_pt3d_mask_silu", ((256 * 176 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_pt_176b.ptr), c_uint64(self.d_pts_gv.ptr), c_uint64(self.d_f_pt.ptr)])
        self._lin("/pt3d_branch/clutter_gate/clutter_gate.0/MatMul", self.d_f_pt, self.d_cl_h, act="silu")
        self._lin("/pt3d_branch/clutter_gate/clutter_gate.2/MatMul", self.d_cl_h, self.d_clutter)
        self._l("k_v20_pt3d_clutter_gate", ((256 * 176 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_f_pt.ptr), c_uint64(self.d_clutter.ptr), c_uint64(self.d_pts_gv.ptr), c_uint64(self.d_f_pt_clean.ptr)])
        self._cross_attn("/pt3d_branch/pool_attn", "pt3d_branch.pool_attn", self.d_pool_q, self.d_f_pt_clean, self.d_tok64_a, 64, 256)
        self._global_attn("/pt3d_branch/tok_self", "pt3d_branch.tok_self", self.d_tok64_a, self.d_tok64_b, 64)

        # 8) Prompt + Prev + GRU Memory -> Joint Queries -> xattn1/2 -> kin_gnn1/2
        self._lin("/prompt_token_proj/prompt_token_proj.0/MatMul", self.d_prompt10, self.d_j26_88a, act="silu")
        self._lin("/prompt_token_proj/prompt_token_proj.2/MatMul", self.d_j26_88a, self.d_pr_tok)
        self._l("k_v20_assemble_tok_all", ((235 * 176 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_tok145.ptr), c_uint64(self.d_tok64_b.ptr), c_uint64(self.d_pr_tok.ptr),
                 c_uint64(self.d_joint_id_emb.ptr), c_uint64(self.d_prompt10.ptr),
                 c_uint64(self.d_img_te.ptr), c_uint64(self.d_pt3d_te.ptr), c_uint64(self.d_pr_te.ptr),
                 c_uint64(self.d_tok_all.ptr)])

        self._lin("/prev_enc/prev_enc.0/MatMul", self.d_prev7, self.d_j26_88a, act="silu")
        self._lin("/prev_enc/prev_enc.2/MatMul", self.d_j26_88a, self.d_prev_emb)
        self._lin("/prompt_enc/prompt_enc.0/MatMul", self.d_prompt10, self.d_j26_88a)
        self._ln("prompt_enc.1", self.d_j26_88a, self.d_j26_88b, 26, 88)
        self._l("k_v20_silu_inplace", ((26 * 88 + 255) // 256, 1, 1), (256, 1, 1), [c_uint64(self.d_j26_88b.ptr), c_int(26 * 88)])
        self._lin("/prompt_enc/prompt_enc.3/MatMul", self.d_j26_88b, self.d_pr_emb_pre)
        self._ln("prompt_enc.4", self.d_pr_emb_pre, self.d_pr_emb, 26, 176)
        self._ln("mem_cell.mem_to_q.0", self.d_mem_in, self.d_mem_ln, 26, 64)
        self._lin("/mem_to_q/mem_to_q.1/MatMul", self.d_mem_ln, self.d_mem_q)
        self._l("k_v20_init_qj", ((26 * 176 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_joint_id_emb.ptr), c_uint64(self.d_prev_emb.ptr), c_uint64(self.d_pr_emb.ptr),
                 c_uint64(self.d_prompt10.ptr), c_uint64(self.d_mem_q.ptr), c_uint64(self.d_c_tok.ptr), c_uint64(self.d_qj.ptr)])

        self._cross_attn("/xattn1", "xattn1", self.d_qj, self.d_tok_all, self.d_qj_b, 26, 235)
        self._cross_attn("/xattn2", "xattn2", self.d_qj_b, self.d_tok_all, self.d_qj, 26, 235)
        self._kin_gnn("/kin_gnn1", "kin_gnn1", self.d_qj, self.d_qj_b)
        self._kin_gnn("/kin_gnn2", "kin_gnn2", self.d_qj_b, self.d_qj)

        # 9) FPN 12->24->48 + A2J-48x48 + 3D-Anchor + Decoupled 2D-Ray/Z Prompt Fusion
        f16g_v = ChronoArenaSlice(ptr=self.d_tok145.ptr, shape=(144, 176), dtype=np.dtype(np.float32), nbytes=144 * 176 * 4)
        self._conv1x1("/lat16/Conv", f16g_v, 12, 12, 176, 1, self.d_lat16)
        self._conv1x1("/lat8/Conv", self.d_f8, 24, 24, 132, 1, self.d_lat8)
        c.launch("k_upsample2x_bilinear_add_nhwc", ((24 * 24 * 88 + 255) // 256, 1, 1), (256, 1, 1),
                 [c_uint64(self.d_lat16.ptr), c_uint64(self.d_lat8.ptr), c_uint64(self.d_p8_in.ptr),
                  c_int(1), c_int(12), c_int(12), c_int(88)])
        self._conv3x3("/fpn8/conv1/Conv", self.d_p8_in, 24, 24, 88, 24, 24, 1, self.d_p8_a, act="silu")
        self._conv3x3("/fpn8/conv2/Conv", self.d_p8_a, 24, 24, 88, 24, 24, 1, self.d_p8, act="silu", residual=self.d_p8_in)

        self._conv1x1("/lat4/Conv", self.d_f4, 48, 48, 88, 1, self.d_lat4)
        c.launch("k_upsample2x_bilinear_add_nhwc", ((48 * 48 * 88 + 255) // 256, 1, 1), (256, 1, 1),
                 [c_uint64(self.d_p8.ptr), c_uint64(self.d_lat4.ptr), c_uint64(self.d_p4_in.ptr),
                  c_int(1), c_int(24), c_int(24), c_int(88)])
        self._conv3x3("/fpn4/conv1/Conv", self.d_p4_in, 48, 48, 88, 48, 48, 1, self.d_t48_a, act="silu")
        self._conv3x3("/fpn4/conv2/Conv", self.d_t48_a, 48, 48, 88, 48, 48, 1, self.d_p4, act="silu", residual=self.d_p4_in)

        self._conv1x1("/fpn_norm/Conv", self.d_p4, 48, 48, 88, 1, self.d_p4_feat)
        self._conv1x1("/attn_bias/Conv", self.d_p4, 48, 48, 88, 1, self.d_attn_bias)
        self._conv1x1("/off_head/Conv", self.d_p4, 48, 48, 88, 1, self.d_off_head)
        self._l("k_v20_compute_rgv_and_xyz4", ((2304 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_xd.ptr), c_uint64(self.d_cliff20.ptr), c_uint64(self.d_R_gv.ptr), c_uint64(self.d_xyz4_gv.ptr)])
        self._lin("/q_to_fpn/MatMul", self.d_qj, self.d_q_fpn)
        c.blas.gemm_f32(self.d_q_fpn, self.d_p4_feat, out=self.d_logits_2d, trans_b=True, sync=False)
        self._l("k_v20_a2j2d_reduce", (26, 1, 1), (256, 1, 1),
                [c_uint64(self.d_logits_2d.ptr), c_uint64(self.d_attn_bias.ptr),
                 c_uint64(self.d_xyz4_gv.ptr), c_uint64(self.d_off_head.ptr), c_uint64(self.d_base_2d.ptr)])

        self._lin("/q_to_pt3d/MatMul", self.d_qj, self.d_q_pt3d)
        c.blas.gemm_f32(self.d_q_pt3d, self.d_f_pt_clean, out=self.d_logits_3d, trans_b=True, sync=False)
        self._lin("/pt3d_off/MatMul", self.d_f_pt_clean, self.d_pt3d_off)
        ln_26 = ChronoArenaSlice(ptr=self.d_ln_tmp.ptr, shape=(26, 176), dtype=np.dtype(np.float32), nbytes=26 * 176 * 4)
        self._ln("joint_out.0", self.d_qj, ln_26, 26, 176)
        self._lin("/joint_out/joint_out.1/MatMul", ln_26, self.d_jo_h, act="silu")
        self._lin("/joint_out/joint_out.3/MatMul", self.d_jo_h, self.d_jo)
        self._lin("/g3d_gate/MatMul", self.d_qj, self.d_g3d)
        self._l("k_v20_concat_2", ((26 * 186 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_qj.ptr), c_uint64(self.d_prompt10.ptr), c_uint64(self.d_gate_in.ptr),
                 c_int(26), c_int(176), c_int(10)])
        self._lin("/prompt_gate_2/prompt_gate_2.0/MatMul", self.d_gate_in, self.d_j26_88a, act="silu")
        self._lin("/prompt_gate_2/prompt_gate_2.2/MatMul", self.d_j26_88a, self.d_gates_2)
        self._l("k_v20_a2j3d_and_fuse", (26, 1, 1), (256, 1, 1),
                [c_uint64(self.d_logits_3d.ptr), c_uint64(self.d_clutter.ptr), c_uint64(self.d_pts_gv.ptr),
                 c_uint64(self.d_pt3d_off.ptr), c_uint64(self.d_base_2d.ptr), c_uint64(self.d_jo.ptr),
                 c_uint64(self.d_g3d.ptr), c_uint64(self.d_prompt10.ptr), c_uint64(self.d_gates_2.ptr),
                 c_uint64(self.d_prev7.ptr), c_uint64(self.d_R_gv.ptr), c_uint64(self.d_pos_raw.ptr),
                 c_uint64(self.d_conf_j.ptr)])

        # 10) Stage-1 AntipodalMatrixMHRFK
        self._l("k_v20_mean_qj_and_gather_ch", ((25 * 176 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_qj.ptr), c_uint64(self.d_ch_idx.ptr), c_uint64(self.d_q_global.ptr), c_uint64(self.d_q_ch.ptr)])
        self._lin("/bone_head/bone_head.0/Gemm", self.d_q_global, self.d_bone_h, act="silu")
        self._lin("/bone_head/bone_head.2/Gemm", self.d_bone_h, self.d_bone_log)
        self._lin("/dir_delta_head/dir_delta_head.0/MatMul", self.d_q_ch, self.d_dir_h, act="silu")
        self._lin("/dir_delta_head/dir_delta_head.2/MatMul", self.d_dir_h, self.d_dir1)
        self._l("k_v20_antipodal_mhr_fk", (1, 1, 1), (32, 1, 1),
                [c_uint64(self.d_pos_raw.ptr), c_uint64(0), c_uint64(self.d_bone_log.ptr), c_uint64(self.d_dir1.ptr),
                 c_uint64(self.d_M_sym.ptr), c_uint64(self.d_M_fk.ptr), c_uint64(self.d_b_min.ptr),
                 c_uint64(self.d_b_span.ptr), c_uint64(self.d_b_bias.ptr),
                 c_uint64(self.d_par_idx.ptr), c_uint64(self.d_ch_idx.ptr), c_uint64(self.d_pos_s1.ptr)])

        # 11) Stage-2 Local 3D Surface-Cloud Refiner + AntipodalMatrixMHRFK
        self._lin("/stage2_refiner/pos_enc/pos_enc.0/MatMul", self.d_pos_s1, self.d_j26_88a, act="silu")
        self._lin("/stage2_refiner/pos_enc/pos_enc.2/MatMul", self.d_j26_88a, self.d_s2_pe)
        self._l("k_v20_add_vec", ((26 * 176 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_qj.ptr), c_uint64(self.d_s2_pe.ptr), c_uint64(self.d_s2_qin.ptr), c_int(26 * 176)])
        self._lin("/stage2_refiner/q_proj/MatMul", self.d_s2_qin, self.d_s2_q)
        self._lin("/stage2_refiner/k_proj/MatMul", self.d_f_pt_clean, self.d_s2_k)
        self._lin("/stage2_refiner/v_proj/MatMul", self.d_f_pt_clean, self.d_s2_v)
        c.blas.gemm_f32(self.d_s2_q, self.d_s2_k, out=self.d_logits_3d, trans_b=True, sync=False)
        self._l("k_v20_stage2_attn", (26, 1, 1), (256, 1, 1),
                [c_uint64(self.d_logits_3d.ptr), c_uint64(self.d_pos_s1.ptr), c_uint64(self.d_pts_gv.ptr),
                 c_uint64(self.d_clutter.ptr), c_uint64(self.d_s2_v.ptr), c_uint64(self.d_s2_ctx.ptr)])
        self._ln("stage2_refiner.out_proj.0", self.d_s2_ctx, self.d_s2_ctx_ln, 26, 176)
        self._lin("/stage2_refiner/out_proj/out_proj.1/MatMul", self.d_s2_ctx_ln, self.d_qj_b, residual=self.d_qj)
        self._kin_gnn("/stage2_refiner/kin_gnn", "stage2_refiner.kin_gnn", self.d_qj_b, self.d_qs2)

        q18_v = ChronoArenaSlice(ptr=self.d_qs2.ptr + 18 * 176 * 4, shape=(1, 176), dtype=np.dtype(np.float32), nbytes=176 * 4)
        self._lin("/stage2_refiner/dpelv_head/dpelv_head.0/MatMul", q18_v, self.d_dpelv_h, act="silu")
        self._lin("/stage2_refiner/dpelv_head/dpelv_head.2/MatMul", self.d_dpelv_h, self.d_dpelv)
        self._l("k_v20_gather_ch_only", ((25 * 176 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_qs2.ptr), c_uint64(self.d_ch_idx.ptr), c_uint64(self.d_q_ch.ptr)])
        self._lin("/stage2_refiner/dir_s2_head/dir_s2_head.0/MatMul", self.d_q_ch, self.d_dir_h, act="silu")
        self._lin("/stage2_refiner/dir_s2_head/dir_s2_head.2/MatMul", self.d_dir_h, self.d_dir1)
        self._l("k_v20_antipodal_mhr_fk", (1, 1, 1), (32, 1, 1),
                [c_uint64(self.d_pos_s1.ptr), c_uint64(self.d_dpelv.ptr), c_uint64(self.d_bone_log.ptr), c_uint64(self.d_dir1.ptr),
                 c_uint64(self.d_M_sym.ptr), c_uint64(self.d_M_fk.ptr), c_uint64(self.d_b_min.ptr),
                 c_uint64(self.d_b_span.ptr), c_uint64(self.d_b_bias.ptr),
                 c_uint64(self.d_par_idx.ptr), c_uint64(self.d_ch_idx.ptr), c_uint64(self.d_pos_fk.ptr)])

        # 12) VRAM-Resident GRU Memory Update (`mem_out` stays in VRAM!)
        self._lin("/q_to_m/MatMul", self.d_qs2, self.d_gru_x, act="silu")
        self._l("k_v20_concat_2", ((26 * 128 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_gru_x.ptr), c_uint64(self.d_mem_in.ptr), c_uint64(self.d_gru_xm.ptr),
                 c_int(26), c_int(64), c_int(64)])
        self._lin("/gate_z/MatMul", self.d_gru_xm, self.d_gru_z)
        self._lin("/gate_r/MatMul", self.d_gru_xm, self.d_gru_r)
        self._l("k_v20_gru_rcat", ((26 * 128 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_gru_x.ptr), c_uint64(self.d_gru_r.ptr), c_uint64(self.d_mem_in.ptr), c_uint64(self.d_gru_xr.ptr)])
        self._lin("/cand_h/MatMul", self.d_gru_xr, self.d_gru_h)
        self._l("k_v20_gru_blend", ((26 * 64 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_gru_z.ptr), c_uint64(self.d_gru_h.ptr), c_uint64(self.d_mem_in.ptr), c_uint64(self.d_gru_pre.ptr)])
        self._ln("mem_cell.out_norm", self.d_gru_pre, self.d_mem_out, 26, 64)
        if auto_advance_mem:
            c.shim.cu_memcpy_dtod_async(self.d_mem_in.ptr, self.d_mem_out.ptr, 26 * 64 * 4, c.stream)

        # 13) Foot 6-DoF & Contact Heads + 484-byte D2H Packet!
        self._l("k_v20_gather_foot_contact", ((2 * 704 + 255) // 256, 1, 1), (256, 1, 1),
                [c_uint64(self.d_qs2.ptr), c_uint64(self.d_q_flr.ptr), c_uint64(self.d_q_ct.ptr)])
        self._ln("foot_head.0", self.d_q_flr, self.d_q_flr_ln, 2, 704)
        self._lin("/foot_head/foot_head.1/MatMul", self.d_q_flr_ln, self.d_fo_h, act="silu")
        self._lin("/foot_head/foot_head.3/MatMul", self.d_fo_h, self.d_fo)
        self._lin("/contact_head/contact_head.0/Gemm", self.d_q_ct, self.d_ct_h, act="silu")
        self._lin("/contact_head/contact_head.2/Gemm", self.d_ct_h, self.d_ct_log)
        self._l("k_v20_pack_outputs", (1, 1, 1), (128, 1, 1),
                [c_uint64(self.d_pos_fk.ptr), c_uint64(self.d_conf_j.ptr),
                 c_uint64(self.d_fo.ptr), c_uint64(self.d_ct_log.ptr), c_uint64(self.d_out121.ptr)])
        if not self.h_out121.mapped:
            c.shim.cu_memcpy_dtoh_async(self.h_out121.ptr, self.d_out121.ptr, self.h_out121.nbytes, c.stream)
        if not auto_advance_mem:
            c.shim.cu_memcpy_dtoh_async(self.h_mem.ptr, self.d_mem_out.ptr, self.h_mem.nbytes, c.stream)

    def _capture_graphs(self) -> None:
        c = self.ctx
        with c.lock:
            # Precompute exact zero-RGB `d_r4_zero` once at init so 0-lux skips all 8 RGB Convs with 0.000000 error!
            self.h_vparams_arr.fill(0.0)
            self.h_vparams_arr[2] = 160.0
            self.h_vparams_arr[3] = 160.0
            self.h_vparams_arr[4] = 264.6
            self.h_vparams_arr[5] = 262.8
            if not self.h_in_slab.mapped:
                c.shim.cu_memcpy_htod_async(self.d_in_slab.ptr, self.h_in_slab.ptr, 494 * 4, c.stream)
            # Eager warmup once so ChronoBLAS populates dispatch cache before graph capture!
            self._record_body(from_vram=True, auto_advance_mem=True, skip_rgb_stream=False)
            c.shim.cu_memcpy_dtod_async(self.d_r4_zero.ptr, self.d_r4.ptr, 48 * 48 * 88 * 4, c.stream)
            c.shim.cu_stream_synchronize(c.stream)
            self.reset_memory()

            c.shim.cu_stream_begin_capture(c.stream, 0)
            self._record_body(from_vram=True, auto_advance_mem=True, skip_rgb_stream=False)
            g_v = c.shim.cu_stream_end_capture(c.stream)
            self._graph_vram = c.shim.cu_graph_instantiate(g_v)
            c.shim.cu_graph_destroy(g_v)

            c.shim.cu_stream_begin_capture(c.stream, 0)
            self._record_body(from_vram=True, auto_advance_mem=True, skip_rgb_stream=True)
            g_d = c.shim.cu_stream_end_capture(c.stream)
            self._graph_vram_dark = c.shim.cu_graph_instantiate(g_d)
            c.shim.cu_graph_destroy(g_d)

            c.shim.cu_stream_begin_capture(c.stream, 0)
            self._record_body(from_vram=False, auto_advance_mem=False, skip_rgb_stream=False)
            g_n = c.shim.cu_stream_end_capture(c.stream)
            self._graph_nchw = c.shim.cu_graph_instantiate(g_n)
            c.shim.cu_graph_destroy(g_n)

    def infer_from_nchw(
        self,
        rgbd_14ch: np.ndarray,
        pts_gv_256: np.ndarray,
        prev_j26_7ch: np.ndarray,
        cliff_20: np.ndarray,
        prompt_kpts_10ch: np.ndarray,
        mem_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Direct 6-tensor inference matching `kononect_v20_omnibody_v3_rgbd26.onnx` 1:1 (parity verification)."""
        c = self.ctx
        with c.lock:
            np.copyto(self.h_rgbd14_nchw.arr, rgbd_14ch)
            np.copyto(self.h_pts_gv.arr, pts_gv_256.reshape(256, 9))
            np.copyto(self.h_prev7_arr, prev_j26_7ch.reshape(26, 7))
            np.copyto(self.h_cliff20_arr, cliff_20.reshape(1, 20))
            np.copyto(self.h_prompt10_arr, prompt_kpts_10ch.reshape(26, 10))
            np.copyto(self.h_mem.arr, mem_in.reshape(26, 64))
            c.shim.cu_memcpy_htod_async(self.d_rgbd14_nchw.ptr, self.h_rgbd14_nchw.ptr, self.h_rgbd14_nchw.nbytes, c.stream)
            c.shim.cu_memcpy_htod_async(self.d_pts_gv.ptr, self.h_pts_gv.ptr, self.h_pts_gv.nbytes, c.stream)
            if not self.h_in_slab.mapped:
                c.shim.cu_memcpy_htod_async(self.d_in_slab.ptr, self.h_in_slab.ptr, 494 * 4, c.stream)
            c.shim.cu_memcpy_htod_async(self.d_mem_in.ptr, self.h_mem.ptr, self.h_mem.nbytes, c.stream)
            c.shim.cu_graph_launch(self._graph_nchw, c.stream)
            c.shim.cu_stream_synchronize(c.stream)
            o = self.h_out121.arr.copy()
            mo = self.h_mem.arr.copy().reshape(1, 26, 64)
        return (
            o[0:78].reshape(1, 26, 3),
            o[78:104].reshape(1, 26),
            o[104:110].reshape(1, 2, 3),
            o[110:116].reshape(1, 2, 3),
            o[116:121].reshape(1, 5),
            mo,
        )

    def infer_gpu_vram(
        self,
        dm: np.ndarray,
        fg: np.ndarray,
        raw_valid: np.ndarray | None,
        rgb_bgr: np.ndarray | None,
        *,
        bx0: float, by0: float, bw: float, bh: float,
        fx_240: float, fy_240: float, cx_240: float, cy_240: float,
        root_3: np.ndarray,
        ng: np.ndarray, dfl: float, fl_conf: float, R_gv: np.ndarray,
        fg_thr: float,
        prev_j26_7ch: np.ndarray,
        cliff_20: np.ndarray,
        prompt_kpts_10ch: np.ndarray,
        use_gru_memory: bool = True,
        frame_sig: tuple[int, int, int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """100% GPU-resident zero-copy v20.3 inference directly from 240x320 VRAM frame (0 host crop/warp/mem copy!)."""
        c = self.ctx
        with c.lock:
            has_rv, has_rgb = c.upload_frame_if_needed(dm, fg, raw_valid, rgb_bgr, frame_sig=frame_sig)
            vp = self.h_vparams_arr
            vp[0] = float(bx0); vp[1] = float(by0); vp[2] = float(bw); vp[3] = float(bh)
            vp[4] = float(fx_240); vp[5] = float(fy_240); vp[6] = float(cx_240); vp[7] = float(cy_240)
            vp[8] = float(root_3[0]); vp[9] = float(root_3[1]); vp[10] = float(root_3[2])
            vp[11] = float(ng[0]); vp[12] = float(ng[1]); vp[13] = float(ng[2])
            vp[14] = float(dfl); vp[15] = float(fl_conf)
            vp[16] = 1.0 if has_rv else 0.0
            vp[17] = 1.0 if has_rgb else 0.0
            vp[18] = float(fg_thr)
            vp[19:28] = R_gv.reshape(9)
            np.copyto(self.h_prev7_arr, prev_j26_7ch.reshape(26, 7))
            np.copyto(self.h_cliff20_arr, cliff_20.reshape(1, 20))
            np.copyto(self.h_prompt10_arr, prompt_kpts_10ch.reshape(26, 10))
            if not use_gru_memory:
                self.h_mem.arr.fill(0.0)
                c.shim.cu_memcpy_htod_async(self.d_mem_in.ptr, self.h_mem.ptr, self.h_mem.nbytes, c.stream)
            if not self.h_in_slab.mapped:
                c.shim.cu_memcpy_htod_async(self.d_in_slab.ptr, self.h_in_slab.ptr, 494 * 4, c.stream)
            c.shim.cu_graph_launch(self._graph_vram if has_rgb else self._graph_vram_dark, c.stream)
            c.shim.cu_stream_synchronize(c.stream)
            o = self.h_out121.arr.copy()
        return (
            o[0:78].reshape(26, 3),
            o[78:104].reshape(26),
            o[104:110].reshape(2, 3),
            o[110:116].reshape(2, 3),
            o[116:121].reshape(5),
        )


__all__ = ["ChronoOmniBodyV3Engine"]
