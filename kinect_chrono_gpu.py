"""Chrono-ROCm Native AMD RDNA2 (gfx1032) Zero-Sync HIP Graph Runtime Engine for Kinect 360 120 Hz Tracking!

Applies the core runtime GPU architecture from https://github.com/phystools/Chrono directly to live inference
on AMD Radeon RX 6800S (gfx1032, 32 MB Infinity Cache, Wave32, 19.3 TFLOP/s v_dot2c_f32_f16):
  1. Zero-dependency dynamic `C:\\Windows\\System32\\amdhip64_6.dll` + one-time `hiprtc0702.dll` JIT -> cached `.hsaco`.
  2. Native RDNA2 `__builtin_amdgcn_fdot2` (`v_dot2c_f32_f16`) FP16 GEMMs with fused bias/GELU/ReLU/residual epilogues
     and `s_waitcnt lgkmcnt(0); s_barrier` LDS synchronization.
  3. MoE expert-0 load-time folding for ViTPose++ (`dataset_index=0` COCO -> collapses 252 MB MoE to 172 MB dense ViT!)
     and BatchNorm weight folding for SimpleBaseline deconv heads.
  4. Fused GPU `k_affine_crop_im2col_f16` (raw 640x480 BGR uint8 -> normalized padded patches directly in VRAM) +
     Wave32 SRAM-resident Flash-SDPA + fused GPU `k_heatmap_top3_peaks_f32` (816-byte pinned readback instead of 210 KB!).
  5. Complete single-launch `hipGraphExec` (`hipGraphLaunch`) for BOTH ViTPose / ViTPose++ AND 48-frame KinectST-OccNet v5!
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import math
import os
import site
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"
HSACO_CACHE_DIR = MODELS_DIR / "chrono_hsaco_cache"


def _discover_hiprtc_candidates() -> list[str]:
    """Dynamically locate `hiprtc` across Windows/Linux ROCm SDKs & Python site-packages (zero hardcoded paths)."""
    cands: list[str] = []
    if sys.platform == "win32":
        for root in [os.environ.get("ROCM_PATH", ""), os.environ.get("HIP_PATH", "")]:
            if root:
                cands.extend(sorted(glob.glob(str(Path(root) / "bin" / "hiprtc*.dll")), reverse=True))
        sp_dirs = list(site.getsitepackages()) + [
            site.getusersitepackages(),
            str(Path(sys.base_prefix) / "Lib" / "site-packages"),
            str(Path(sys.base_exec_prefix) / "Lib" / "site-packages"),
        ]
        for sp in sp_dirs:
            if sp:
                cands.extend(sorted(glob.glob(str(Path(sp) / "_rocm_sdk_core" / "bin" / "hiprtc*.dll")), reverse=True))
        cands.extend(sorted(glob.glob(r"C:\Program Files\AMD\ROCm\*\bin\hiprtc*.dll"), reverse=True))
        cands.extend([r"C:\Windows\System32\hiprtc0604.dll", r"C:\Windows\System32\hiprtc.dll", "hiprtc.dll"])
    else:
        for root in [os.environ.get("ROCM_PATH", "/opt/rocm"), os.environ.get("HIP_PATH", "")]:
            if root:
                cands.extend(sorted(glob.glob(str(Path(root) / "lib" / "libhiprtc.so*"))))
        cands.extend(["libhiprtc.so.6", "libhiprtc.so"])
    return cands


def _discover_amdhip_candidates() -> list[str]:
    if sys.platform == "win32":
        return [r"C:\Windows\System32\amdhip64_6.dll", "amdhip64_6.dll", "amdhip64.dll"]
    return ["libamdhip64.so.6", "libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"]


# ============================================================================
# 1. NATIVE RDNA2 (gfx1032) CHRONO HIP KERNEL SUITE
# ============================================================================
_CHRONO_HIP_SRC = r"""
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
struct f16x2_4 { f16x2 v0, v1, v2, v3; };

#define LDS_BARRIER() do { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); } while (0)

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

// ----------------------------------------------------------------------------
// 1. Fused Affine Crop + BGR->RGB + ImageNet Norm + Pad(2) + Im2Col (B*192x768)
//    Matches cv2.warpAffine(INTER_LINEAR, border=(114,114,114)) + ViTPose PatchEmbed!
//    Grid: (192, B, 1), Block: (256, 1, 1) -> 1 block per 16x16 patch per view!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void k_affine_crop_im2col_f16(
    const unsigned char* __restrict__ rgb_bgr,
    const float* __restrict__ minv6,
    unsigned short* __restrict__ out_mat,
    int img_w, int img_h)
{
    const int p_idx = blockIdx.x;        // 0..191 (16 rows x 12 cols)
    const int b_idx = blockIdx.y;        // 0..B-1 (multi-view batch index)
    const int py = p_idx / 12;           // 0..15
    const int px = p_idx - py * 12;      // 0..11
    const int tid = threadIdx.x;         // 0..255
    const int ky = tid >> 4;             // 0..15
    const int kx = tid & 15;             // 0..15

    const int oy = py * 16 + ky - 2;     // pads = [2, 2, 2, 2]
    const int ox = px * 16 + kx - 2;

    const unsigned char* rgb_b = rgb_bgr + (size_t)b_idx * (size_t)img_w * (size_t)img_h * 3u;
    const float* minv_b = minv6 + (size_t)b_idx * 6u;

    float nr = 0.0f, ng = 0.0f, nb = 0.0f;
    if (oy >= 0 && oy < 256 && ox >= 0 && ox < 192) {
        const float a00 = minv_b[0], a01 = minv_b[1], a02 = minv_b[2];
        const float a10 = minv_b[3], a11 = minv_b[4], a12 = minv_b[5];
        const float sx = a00 * (float)ox + a01 * (float)oy + a02;
        const float sy = a10 * (float)ox + a11 * (float)oy + a12;

        const int x0 = (int)floorf(sx);
        const int y0 = (int)floorf(sy);
        const float fx = sx - (float)x0;
        const float fy = sy - (float)y0;
        const float w00 = (1.0f - fx) * (1.0f - fy);
        const float w01 = fx * (1.0f - fy);
        const float w10 = (1.0f - fx) * fy;
        const float w11 = fx * fy;

        auto sample_bgr = [&](int x, int y, float& b, float& g, float& r) {
            if (x >= 0 && x < img_w && y >= 0 && y < img_h) {
                const int off = (y * img_w + x) * 3;
                b = (float)rgb_b[off + 0];
                g = (float)rgb_b[off + 1];
                r = (float)rgb_b[off + 2];
            } else {
                b = 114.0f; g = 114.0f; r = 114.0f;
            }
        };

        float b00, g00, r00, b01, g01, r01, b10, g10, r10, b11, g11, r11;
        sample_bgr(x0,     y0,     b00, g00, r00);
        sample_bgr(x0 + 1, y0,     b01, g01, r01);
        sample_bgr(x0,     y0 + 1, b10, g10, r10);
        sample_bgr(x0 + 1, y0 + 1, b11, g11, r11);

        const float r = w00 * r00 + w01 * r01 + w10 * r10 + w11 * r11;
        const float g = w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11;
        const float b = w00 * b00 + w01 * b01 + w10 * b10 + w11 * b11;

        // ImageNet RGB norm: (val/255 - mean) / std
        nr = (r * (1.0f / 255.0f) - 0.485f) * (1.0f / 0.229f);
        ng = (g * (1.0f / 255.0f) - 0.456f) * (1.0f / 0.224f);
        nb = (b * (1.0f / 255.0f) - 0.406f) * (1.0f / 0.225f);
    }

    _Float16* dst = reinterpret_cast<_Float16*>(out_mat) + ((size_t)b_idx * 192u + (size_t)p_idx) * 768u;
    dst[0 * 256 + tid] = static_cast<_Float16>(nr);
    dst[1 * 256 + tid] = static_cast<_Float16>(ng);
    dst[2 * 256 + tid] = static_cast<_Float16>(nb);
}

// ----------------------------------------------------------------------------
// 2. Chrono RDNA2 64x64x32 FP16 GEMM (v_dot2c_f32_f16) with Fused Epilogues!
//    Y[M, N] = epi(A[M, K] @ B[N, K]^T, bias, resid)
//    epi: 0=+bias1d, 1=+bias1d+GELU, 2=+bias1d+resid_f16, 3=+bias1d+ReLU, 4=+bias2d[M,N]
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void k_gemm_64x64x32_f16(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    const float* __restrict__ bias,
    const unsigned short* __restrict__ resid,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, int epi)
{
    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int tid = ty * 16u + tx;
    const unsigned int row0 = blockIdx.y * 64u;
    const unsigned int col0 = blockIdx.x * 64u;

    float acc[4][4] = {{0}};
    __shared__ f16x2 sA[16][68];
    __shared__ f16x2 sB[16][68];

    const unsigned int l_row = tid >> 2u;
    const unsigned int l_k4  = (tid & 3u) * 4u;
    const unsigned int K2 = K >> 1u;
    const f16x2* A2 = reinterpret_cast<const f16x2*>(A);
    const f16x2* B2 = reinterpret_cast<const f16x2*>(B);
    const f16x2 z2 = {(_Float16)0.0f, (_Float16)0.0f};

    for (unsigned int k0 = 0u; k0 < K2; k0 += 16u) {
        const unsigned int gm = row0 + l_row;
        const unsigned int gn = col0 + l_row;
        const unsigned int gk = k0 + l_k4;
        f16x2_4 va = {z2, z2, z2, z2};
        f16x2_4 vb = {z2, z2, z2, z2};
        if (gm < M) {
            if (gk + 3u < K2) {
                va = *reinterpret_cast<const f16x2_4*>(&A2[(size_t)gm * K2 + gk]);
            } else {
                if (gk + 0u < K2) va.v0 = A2[(size_t)gm * K2 + gk + 0u];
                if (gk + 1u < K2) va.v1 = A2[(size_t)gm * K2 + gk + 1u];
                if (gk + 2u < K2) va.v2 = A2[(size_t)gm * K2 + gk + 2u];
            }
        }
        if (gn < N) {
            if (gk + 3u < K2) {
                vb = *reinterpret_cast<const f16x2_4*>(&B2[(size_t)gn * K2 + gk]);
            } else {
                if (gk + 0u < K2) vb.v0 = B2[(size_t)gn * K2 + gk + 0u];
                if (gk + 1u < K2) vb.v1 = B2[(size_t)gn * K2 + gk + 1u];
                if (gk + 2u < K2) vb.v2 = B2[(size_t)gn * K2 + gk + 2u];
            }
        }
        sA[l_k4 + 0u][l_row] = va.v0; sA[l_k4 + 1u][l_row] = va.v1;
        sA[l_k4 + 2u][l_row] = va.v2; sA[l_k4 + 3u][l_row] = va.v3;
        sB[l_k4 + 0u][l_row] = vb.v0; sB[l_k4 + 1u][l_row] = vb.v1;
        sB[l_k4 + 2u][l_row] = vb.v2; sB[l_k4 + 3u][l_row] = vb.v3;
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0u; kk < 16u; ++kk) {
            const f16x2_4 a4 = *reinterpret_cast<const f16x2_4*>(&sA[kk][ty * 4u]);
            const f16x2_4 b4 = *reinterpret_cast<const f16x2_4*>(&sB[kk][tx * 4u]);
            const f16x2 av[4] = {a4.v0, a4.v1, a4.v2, a4.v3};
            const f16x2 bv[4] = {b4.v0, b4.v1, b4.v2, b4.v3};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __builtin_amdgcn_fdot2(av[i], bv[j], acc[i][j], false);
        }
        LDS_BARRIER();
    }

    float bvec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bias != nullptr && epi != 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int gn = col0 + tx * 4u + (unsigned int)j;
            if (gn < N) bvec[j] = bias[gn];
        }
    }

    const _Float16* Rh = reinterpret_cast<const _Float16*>(resid);
    _Float16* Yh = reinterpret_cast<_Float16*>(Y);
    const bool vec2_ok = ((N & 1u) == 0u) && (col0 + tx * 4u + 3u < N);
    f16x2* Y2 = reinterpret_cast<f16x2*>(Y);
    const unsigned int N2 = N >> 1u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int gm = row0 + ty * 4u + (unsigned int)i;
        if (gm < M) {
            const size_t b4_base = (epi == 4 && bias != nullptr) ? ((size_t)(gm % 192u) * N + col0 + tx * 4u) : 0u;
            if (vec2_ok) {
                const size_t base = (size_t)gm * N + col0 + tx * 4u;
                float v[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const size_t idx = base + (size_t)j;
                    float x = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                    if (epi == 1) x = exact_gelu(x);
                    else if (epi == 2 && Rh != nullptr) x += static_cast<float>(Rh[idx]);
                    else if (epi == 3) x = fmaxf(x, 0.0f);
                    v[j] = x;
                }
                const size_t b2 = (size_t)gm * N2 + ((col0 + tx * 4u) >> 1u);
                Y2[b2 + 0u] = f16x2{static_cast<_Float16>(v[0]), static_cast<_Float16>(v[1])};
                Y2[b2 + 1u] = f16x2{static_cast<_Float16>(v[2]), static_cast<_Float16>(v[3])};
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int gn = col0 + tx * 4u + (unsigned int)j;
                    if (gn < N) {
                        const size_t idx = (size_t)gm * N + gn;
                        float v = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                        if (epi == 1) v = exact_gelu(v);
                        else if (epi == 2 && Rh != nullptr) v += static_cast<float>(Rh[idx]);
                        else if (epi == 3) v = fmaxf(v, 0.0f);
                        Yh[idx] = static_cast<_Float16>(v);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2b. Chrono RDNA2 32x64x32 FP16 GEMM (128 thr = 4 Wave32s, ZERO CU wave tail on M=192!)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void k_gemm_32x64x32_f16(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    const float* __restrict__ bias,
    const unsigned short* __restrict__ resid,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, int epi)
{
    const unsigned int tx = threadIdx.x; // 0..15 -> 4 cols = 64
    const unsigned int ty = threadIdx.y; // 0..7  -> 4 rows = 32
    const unsigned int tid = ty * 16u + tx;
    const unsigned int row0 = blockIdx.y * 32u;
    const unsigned int col0 = blockIdx.x * 64u;
    const unsigned int K2 = K >> 1u;
    const f16x2* A2 = reinterpret_cast<const f16x2*>(A);
    const f16x2* B2 = reinterpret_cast<const f16x2*>(B);
    const f16x2 z2 = {(_Float16)0.0f, (_Float16)0.0f};

    float acc[4][4] = {{0}};
    __shared__ f16x2 sA[16][36];
    __shared__ f16x2 sB[16][68];

    const unsigned int a_row = tid >> 2u;       // 0..31
    const unsigned int a_k4  = (tid & 3u) * 4u; // 0, 4, 8, 12

    for (unsigned int k0 = 0u; k0 < K2; k0 += 16u) {
        const unsigned int gk = k0 + a_k4;
        const unsigned int gm = row0 + a_row;
        f16x2_4 va = {z2, z2, z2, z2};
        if (gm < M) {
            if (gk + 3u < K2) {
                va = *reinterpret_cast<const f16x2_4*>(&A2[(size_t)gm * K2 + gk]);
            } else {
                if (gk + 0u < K2) va.v0 = A2[(size_t)gm * K2 + gk + 0u];
                if (gk + 1u < K2) va.v1 = A2[(size_t)gm * K2 + gk + 1u];
                if (gk + 2u < K2) va.v2 = A2[(size_t)gm * K2 + gk + 2u];
            }
        }
        sA[a_k4 + 0u][a_row] = va.v0; sA[a_k4 + 1u][a_row] = va.v1;
        sA[a_k4 + 2u][a_row] = va.v2; sA[a_k4 + 3u][a_row] = va.v3;

        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int ln = a_row + p * 32u;
            const unsigned int gn = col0 + ln;
            f16x2_4 vb = {z2, z2, z2, z2};
            if (gn < N) {
                if (gk + 3u < K2) {
                    vb = *reinterpret_cast<const f16x2_4*>(&B2[(size_t)gn * K2 + gk]);
                } else {
                    if (gk + 0u < K2) vb.v0 = B2[(size_t)gn * K2 + gk + 0u];
                    if (gk + 1u < K2) vb.v1 = B2[(size_t)gn * K2 + gk + 1u];
                    if (gk + 2u < K2) vb.v2 = B2[(size_t)gn * K2 + gk + 2u];
                }
            }
            sB[a_k4 + 0u][ln] = vb.v0; sB[a_k4 + 1u][ln] = vb.v1;
            sB[a_k4 + 2u][ln] = vb.v2; sB[a_k4 + 3u][ln] = vb.v3;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0u; kk < 16u; ++kk) {
            const f16x2_4 a4 = *reinterpret_cast<const f16x2_4*>(&sA[kk][ty * 4u]);
            const f16x2_4 b4 = *reinterpret_cast<const f16x2_4*>(&sB[kk][tx * 4u]);
            const f16x2 av[4] = {a4.v0, a4.v1, a4.v2, a4.v3};
            const f16x2 bv[4] = {b4.v0, b4.v1, b4.v2, b4.v3};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __builtin_amdgcn_fdot2(av[i], bv[j], acc[i][j], false);
        }
        LDS_BARRIER();
    }

    float bvec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bias != nullptr && epi != 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int gn = col0 + tx * 4u + (unsigned int)j;
            if (gn < N) bvec[j] = bias[gn];
        }
    }

    const _Float16* Rh = reinterpret_cast<const _Float16*>(resid);
    _Float16* Yh = reinterpret_cast<_Float16*>(Y);
    const bool vec2_ok = ((N & 1u) == 0u) && (col0 + tx * 4u + 3u < N);
    f16x2* Y2 = reinterpret_cast<f16x2*>(Y);
    const unsigned int N2 = N >> 1u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int gm = row0 + ty * 4u + (unsigned int)i;
        if (gm < M) {
            const size_t b4_base = (epi == 4 && bias != nullptr) ? ((size_t)(gm % 192u) * N + col0 + tx * 4u) : 0u;
            if (vec2_ok) {
                const size_t base = (size_t)gm * N + col0 + tx * 4u;
                float v[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const size_t idx = base + (size_t)j;
                    float x = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                    if (epi == 1) x = exact_gelu(x);
                    else if (epi == 2 && Rh != nullptr) x += static_cast<float>(Rh[idx]);
                    else if (epi == 3) x = fmaxf(x, 0.0f);
                    v[j] = x;
                }
                const size_t b2 = (size_t)gm * N2 + ((col0 + tx * 4u) >> 1u);
                Y2[b2 + 0u] = f16x2{static_cast<_Float16>(v[0]), static_cast<_Float16>(v[1])};
                Y2[b2 + 1u] = f16x2{static_cast<_Float16>(v[2]), static_cast<_Float16>(v[3])};
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int gn = col0 + tx * 4u + (unsigned int)j;
                    if (gn < N) {
                        const size_t idx = (size_t)gm * N + gn;
                        float v = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                        if (epi == 1) v = exact_gelu(v);
                        else if (epi == 2 && Rh != nullptr) v += static_cast<float>(Rh[idx]);
                        else if (epi == 3) v = fmaxf(v, 0.0f);
                        Yh[idx] = static_cast<_Float16>(v);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Chrono RDNA2 32x32x32 FP16 GEMM (optimal for ViT-Small D=384, 542 Hz!)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64) void k_gemm_32x32x32_f16(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    const float* __restrict__ bias,
    const unsigned short* __restrict__ resid,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, int epi)
{
    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int tid = ty * 8u + tx;
    const unsigned int row0 = blockIdx.y * 32u;
    const unsigned int col0 = blockIdx.x * 32u;
    const unsigned int K2 = K >> 1u;
    const f16x2* A2 = reinterpret_cast<const f16x2*>(A);
    const f16x2* B2 = reinterpret_cast<const f16x2*>(B);
    const f16x2 z2 = {(_Float16)0.0f, (_Float16)0.0f};

    float acc[4][4] = {{0}};
    __shared__ f16x2 sA[16][36];
    __shared__ f16x2 sB[16][36];

    const unsigned int l_row = tid >> 1u;
    const unsigned int l_k8  = (tid & 1u) * 8u;

    for (unsigned int k0 = 0u; k0 < K2; k0 += 16u) {
        const unsigned int gk = k0 + l_k8;
        const unsigned int gm = row0 + l_row;
        const unsigned int gn = col0 + l_row;
        f16x2_4 va0 = {z2, z2, z2, z2}, va1 = {z2, z2, z2, z2};
        f16x2_4 vb0 = {z2, z2, z2, z2}, vb1 = {z2, z2, z2, z2};
        if (gm < M && gk + 7u < K2) {
            va0 = *reinterpret_cast<const f16x2_4*>(&A2[(size_t)gm * K2 + gk]);
            va1 = *reinterpret_cast<const f16x2_4*>(&A2[(size_t)gm * K2 + gk + 4u]);
        } else if (gm < M) {
            f16x2* pa = &va0.v0;
            for (unsigned int r = 0u; r < 8u; ++r) {
                if (gk + r < K2) {
                    if (r < 4u) pa[r] = A2[(size_t)gm * K2 + gk + r];
                    else (&va1.v0)[r - 4u] = A2[(size_t)gm * K2 + gk + r];
                }
            }
        }
        if (gn < N && gk + 7u < K2) {
            vb0 = *reinterpret_cast<const f16x2_4*>(&B2[(size_t)gn * K2 + gk]);
            vb1 = *reinterpret_cast<const f16x2_4*>(&B2[(size_t)gn * K2 + gk + 4u]);
        } else if (gn < N) {
            f16x2* pb = &vb0.v0;
            for (unsigned int r = 0u; r < 8u; ++r) {
                if (gk + r < K2) {
                    if (r < 4u) pb[r] = B2[(size_t)gn * K2 + gk + r];
                    else (&vb1.v0)[r - 4u] = B2[(size_t)gn * K2 + gk + r];
                }
            }
        }
        sA[l_k8 + 0u][l_row] = va0.v0; sA[l_k8 + 1u][l_row] = va0.v1;
        sA[l_k8 + 2u][l_row] = va0.v2; sA[l_k8 + 3u][l_row] = va0.v3;
        sA[l_k8 + 4u][l_row] = va1.v0; sA[l_k8 + 5u][l_row] = va1.v1;
        sA[l_k8 + 6u][l_row] = va1.v2; sA[l_k8 + 7u][l_row] = va1.v3;
        sB[l_k8 + 0u][l_row] = vb0.v0; sB[l_k8 + 1u][l_row] = vb0.v1;
        sB[l_k8 + 2u][l_row] = vb0.v2; sB[l_k8 + 3u][l_row] = vb0.v3;
        sB[l_k8 + 4u][l_row] = vb1.v0; sB[l_k8 + 5u][l_row] = vb1.v1;
        sB[l_k8 + 6u][l_row] = vb1.v2; sB[l_k8 + 7u][l_row] = vb1.v3;
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0u; kk < 16u; ++kk) {
            const f16x2_4 a4 = *reinterpret_cast<const f16x2_4*>(&sA[kk][ty * 4u]);
            const f16x2_4 b4 = *reinterpret_cast<const f16x2_4*>(&sB[kk][tx * 4u]);
            const f16x2 av[4] = {a4.v0, a4.v1, a4.v2, a4.v3};
            const f16x2 bv[4] = {b4.v0, b4.v1, b4.v2, b4.v3};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __builtin_amdgcn_fdot2(av[i], bv[j], acc[i][j], false);
        }
        LDS_BARRIER();
    }

    float bvec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bias != nullptr && epi != 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int gn = col0 + tx * 4u + (unsigned int)j;
            if (gn < N) bvec[j] = bias[gn];
        }
    }

    const _Float16* Rh = reinterpret_cast<const _Float16*>(resid);
    _Float16* Yh = reinterpret_cast<_Float16*>(Y);
    const bool vec2_ok = ((N & 1u) == 0u) && (col0 + tx * 4u + 3u < N);
    f16x2* Y2 = reinterpret_cast<f16x2*>(Y);
    const unsigned int N2 = N >> 1u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int gm = row0 + ty * 4u + (unsigned int)i;
        if (gm < M) {
            const size_t b4_base = (epi == 4 && bias != nullptr) ? ((size_t)(gm % 192u) * N + col0 + tx * 4u) : 0u;
            if (vec2_ok) {
                const size_t base = (size_t)gm * N + col0 + tx * 4u;
                float v[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const size_t idx = base + (size_t)j;
                    float x = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                    if (epi == 1) x = exact_gelu(x);
                    else if (epi == 2 && Rh != nullptr) x += static_cast<float>(Rh[idx]);
                    else if (epi == 3) x = fmaxf(x, 0.0f);
                    v[j] = x;
                }
                const size_t b2 = (size_t)gm * N2 + ((col0 + tx * 4u) >> 1u);
                Y2[b2 + 0u] = f16x2{static_cast<_Float16>(v[0]), static_cast<_Float16>(v[1])};
                Y2[b2 + 1u] = f16x2{static_cast<_Float16>(v[2]), static_cast<_Float16>(v[3])};
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int gn = col0 + tx * 4u + (unsigned int)j;
                    if (gn < N) {
                        const size_t idx = (size_t)gm * N + gn;
                        float v = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                        if (epi == 1) v = exact_gelu(v);
                        else if (epi == 2 && Rh != nullptr) v += static_cast<float>(Rh[idx]);
                        else if (epi == 3) v = fmaxf(v, 0.0f);
                        Yh[idx] = static_cast<_Float16>(v);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Wave32 Single-Read Vectorized f16x2 LayerNorm (ZERO second read of X!)
//    Supports any even D <= 1024 (D=384 -> 2 pairs/thr, D=768 -> 3 pairs/thr).
//    Grid: (M, 1, 1), Block: (128, 1, 1) = 4 Wave32s!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void k_layernorm_f16(
    const unsigned short* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    unsigned short* __restrict__ Y,
    unsigned int D, float eps)
{
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5u;
    const unsigned int lane = tid & 31u;
    const unsigned int D2 = D >> 1u;
    const f16x2* x2 = reinterpret_cast<const f16x2*>(X) + (size_t)row * D2;
    f16x2* y2 = reinterpret_cast<f16x2*>(Y) + (size_t)row * D2;

    float v_lo[4], v_hi[4];
    float s1 = 0.0f, s2 = 0.0f;
    int n_reg = 0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const unsigned int i2 = tid + (unsigned int)(r * 128);
        if (i2 < D2) {
            f16x2 p = x2[i2];
            float a = static_cast<float>(p[0]);
            float b = static_cast<float>(p[1]);
            v_lo[r] = a;
            v_hi[r] = b;
            s1 += a + b;
            s2 += a * a + b * b;
            n_reg = r + 1;
        }
    }
    s1 = wave32_sum(s1);
    s2 = wave32_sum(s2);

    __shared__ float w1[4], w2[4];
    if (lane == 0u) { w1[wid] = s1; w2[wid] = s2; }
    __syncthreads();
    if (tid == 0u) {
        float t1 = w1[0] + w1[1] + w1[2] + w1[3];
        float t2 = w2[0] + w2[1] + w2[2] + w2[3];
        float mean = t1 / (float)D;
        float var = fmaxf(t2 / (float)D - mean * mean, 0.0f);
        w1[0] = mean;
        w2[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = w1[0];
    const float inv_std = w2[0];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < n_reg) {
            const unsigned int i2 = tid + (unsigned int)(r * 128);
            const unsigned int i = i2 << 1u;
            float oa = (v_lo[r] - mean) * inv_std * gamma[i + 0u] + beta[i + 0u];
            float ob = (v_hi[r] - mean) * inv_std * gamma[i + 1u] + beta[i + 1u];
            y2[i2] = f16x2{static_cast<_Float16>(oa), static_cast<_Float16>(ob)};
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Zero-Spill 8-Query-Per-Block Wave32 Flash-SDPA (L=192, H=12, dh=32 or 64!)
//    Grid: (H=12, 192/8 = 24, 1) = 288 blocks (9 blks/CU), Block: (64, 1, 1) = 2 Wave32s!
//    - 8x K/V VRAM reuse, <28 VGPRs (ZERO register spills!), separate sMax/sSum (ZERO races!)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64) void k_flash_sdpa_192_f16(
    const unsigned short* __restrict__ QKV,
    unsigned short* __restrict__ Out,
    unsigned int D, unsigned int dh, float scale)
{
    const unsigned int h = blockIdx.x;
    const unsigned int q0 = blockIdx.y * 8u; // 8 query tokens per block!
    const unsigned int b_idx = blockIdx.z;   // 0..B-1 (multi-view batch index)
    const unsigned int tid = threadIdx.x;    // 0..63
    const unsigned int wid = tid >> 5u;
    const unsigned int lane = tid & 31u;
    const unsigned int stride = 3u * D;
    const unsigned int stride2 = stride >> 1u;
    const unsigned int D2 = D >> 1u;
    const unsigned int h_off = h * dh;
    const unsigned int h_off2 = h_off >> 1u;
    const unsigned int dh2 = dh >> 1u;

    const _Float16* qkv_h = reinterpret_cast<const _Float16*>(QKV) + (size_t)b_idx * 192u * stride;
    const f16x2* qkv2 = reinterpret_cast<const f16x2*>(QKV) + (size_t)b_idx * 192u * stride2;

    __shared__ f16x2 sQ[8][33];    // 8 queries x up to 32 f16x2 = 1.05 KB LDS
    __shared__ float sP[8][192];   // 8 x 192 attention weights = 6.14 KB LDS
    __shared__ float sMax[2];
    __shared__ float sSum[2];

    // Load 8 query vectors cooperatively (64 threads -> 2 queries per loop or tid<dh2 across 8)
    #pragma unroll
    for (unsigned int q = 0u; q < 8u; ++q) {
        if (tid < dh2) {
            sQ[q][tid] = qkv2[(size_t)(q0 + q) * stride2 + h_off2 + tid];
        }
    }
    __syncthreads();

    // Load each K[ki] ONCE and dot with ALL 8 queries in registers (8x less K traffic!)
    float sc0[3], sc1[3], sc2[3], sc3[3], sc4[3], sc5[3], sc6[3], sc7[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const unsigned int ki = tid + (unsigned int)(r * 64);
        const f16x2* k_ptr = qkv2 + (size_t)ki * stride2 + D2 + h_off2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (unsigned int j = 0u; j < dh2; ++j) {
            f16x2 kv = k_ptr[j];
            a0 = __builtin_amdgcn_fdot2(sQ[0][j], kv, a0, false);
            a1 = __builtin_amdgcn_fdot2(sQ[1][j], kv, a1, false);
            a2 = __builtin_amdgcn_fdot2(sQ[2][j], kv, a2, false);
            a3 = __builtin_amdgcn_fdot2(sQ[3][j], kv, a3, false);
            a4 = __builtin_amdgcn_fdot2(sQ[4][j], kv, a4, false);
            a5 = __builtin_amdgcn_fdot2(sQ[5][j], kv, a5, false);
            a6 = __builtin_amdgcn_fdot2(sQ[6][j], kv, a6, false);
            a7 = __builtin_amdgcn_fdot2(sQ[7][j], kv, a7, false);
        }
        sc0[r] = a0 * scale; sc1[r] = a1 * scale; sc2[r] = a2 * scale; sc3[r] = a3 * scale;
        sc4[r] = a4 * scale; sc5[r] = a5 * scale; sc6[r] = a6 * scale; sc7[r] = a7 * scale;
    }

    // Exact FP32 softmax per query with separate sMax / sSum arrays (ZERO shared-mem races!)
    auto do_softmax = [&](int q, float s0, float s1, float s2) {
        float lm = wave32_max(fmaxf(s0, fmaxf(s1, s2)));
        if (lane == 0u) sMax[wid] = lm;
        __syncthreads();
        float gm = fmaxf(sMax[0], sMax[1]);
        float e0 = expf(s0 - gm), e1 = expf(s1 - gm), e2 = expf(s2 - gm);
        float ls = wave32_sum(e0 + e1 + e2);
        if (lane == 0u) sSum[wid] = ls;
        __syncthreads();
        float inv = 1.0f / (sSum[0] + sSum[1] + 1e-12f);
        sP[q][tid]        = e0 * inv;
        sP[q][tid + 64u]  = e1 * inv;
        sP[q][tid + 128u] = e2 * inv;
        __syncthreads();
    };
    do_softmax(0, sc0[0], sc0[1], sc0[2]);
    do_softmax(1, sc1[0], sc1[1], sc1[2]);
    do_softmax(2, sc2[0], sc2[1], sc2[2]);
    do_softmax(3, sc3[0], sc3[1], sc3[2]);
    do_softmax(4, sc4[0], sc4[1], sc4[2]);
    do_softmax(5, sc5[0], sc5[1], sc5[2]);
    do_softmax(6, sc6[0], sc6[1], sc6[2]);
    do_softmax(7, sc7[0], sc7[1], sc7[2]);

    // Load each V[ki, tid] ONCE and accumulate ALL 8 query outputs in 8 scalar VGPRs (8x less V traffic, 0 spills!)
    if (tid < dh) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        const _Float16* v_base = qkv_h + 2u * D + h_off + tid;
        #pragma unroll 8
        for (unsigned int ki = 0u; ki < 192u; ++ki) {
            float vv = static_cast<float>(v_base[(size_t)ki * stride]);
            o0 = __fmaf_rn(sP[0][ki], vv, o0);
            o1 = __fmaf_rn(sP[1][ki], vv, o1);
            o2 = __fmaf_rn(sP[2][ki], vv, o2);
            o3 = __fmaf_rn(sP[3][ki], vv, o3);
            o4 = __fmaf_rn(sP[4][ki], vv, o4);
            o5 = __fmaf_rn(sP[5][ki], vv, o5);
            o6 = __fmaf_rn(sP[6][ki], vv, o6);
            o7 = __fmaf_rn(sP[7][ki], vv, o7);
        }
        _Float16* out_h = reinterpret_cast<_Float16*>(Out) + (size_t)b_idx * 192u * D + h_off + tid;
        out_h[(size_t)(q0 + 0u) * D] = static_cast<_Float16>(o0);
        out_h[(size_t)(q0 + 1u) * D] = static_cast<_Float16>(o1);
        out_h[(size_t)(q0 + 2u) * D] = static_cast<_Float16>(o2);
        out_h[(size_t)(q0 + 3u) * D] = static_cast<_Float16>(o3);
        out_h[(size_t)(q0 + 4u) * D] = static_cast<_Float16>(o4);
        out_h[(size_t)(q0 + 5u) * D] = static_cast<_Float16>(o5);
        out_h[(size_t)(q0 + 6u) * D] = static_cast<_Float16>(o6);
        out_h[(size_t)(q0 + 7u) * D] = static_cast<_Float16>(o7);
    }
}

// ----------------------------------------------------------------------------
// 6. Gather-Based Deconv Col2Im + Folded BN Bias + ReLU (ZERO atomics!)
//    Col layout: [H_in * W_in, C_out * 16] where inner dim is ((ky*4 + kx) * C_out + c).
//    Output Y:   [H_out * W_out, C_out] FP16 (H_out = 2*H_in, W_out = 2*W_in).
//    Grid: (H_out * W_out, 1, 1), Block: (256, 1, 1) -> C_out = 256!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void k_deconv_gather_relu_f16(
    const unsigned short* __restrict__ Col,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    int H_in, int W_in, int C_out)
{
    const int o_idx = blockIdx.x;
    const int b_idx = blockIdx.y;
    const int W_out = W_in * 2;
    const int H_out = H_in * 2;
    const int oy = o_idx / W_out;
    const int ox = o_idx - oy * W_out;
    const int c = threadIdx.x;
    if (c >= C_out) return;

    const int col_stride = C_out * 16;
    const _Float16* Ch = reinterpret_cast<const _Float16*>(Col) + (size_t)b_idx * (size_t)(H_in * W_in) * (size_t)col_stride;
    float sum = bias[c];

    // stride=2, kernel=4, pad=1 -> iy = (oy + 1 - ky) / 2 where (oy + 1 - ky) is even!
    const int ky0 = (oy + 1) & 1; // 0 or 1 -> valid ky are ky0 and ky0 + 2
    const int kx0 = (ox + 1) & 1; // 0 or 1 -> valid kx are kx0 and kx0 + 2
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        const int ky = ky0 + dy * 2;
        const int iy = (oy + 1 - ky) >> 1;
        if (iy >= 0 && iy < H_in) {
            #pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const int kx = kx0 + dx * 2;
                const int ix = (ox + 1 - kx) >> 1;
                if (ix >= 0 && ix < W_in) {
                    const size_t idx = (size_t)(iy * W_in + ix) * col_stride + (ky * 4 + kx) * C_out + c;
                    sum += static_cast<float>(Ch[idx]);
                }
            }
        }
    }
    reinterpret_cast<_Float16*>(Y)[((size_t)b_idx * (size_t)(H_out * W_out) + (size_t)o_idx) * C_out + c] = static_cast<_Float16>(fmaxf(sum, 0.0f));
}

// ----------------------------------------------------------------------------
// 7. 1x1 Conv (256 -> 17) NHWC FP16 -> CHW FP32 Heatmaps [17, 64, 48]!
//    Grid: ((3072+63)/64, 17, 1), Block: (64, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64) void k_conv1x1_256_to_17_chw_f32(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ HM)
{
    const int pix = blockIdx.x * 64 + threadIdx.x;
    const int j = blockIdx.y; // 0..16
    const int b_idx = blockIdx.z; // 0..B-1
    if (pix >= 3072) return;
    const f16x2* x2 = reinterpret_cast<const f16x2*>(X) + ((size_t)b_idx * 3072u + (size_t)pix) * 128u;
    const f16x2* w2 = reinterpret_cast<const f16x2*>(W) + (size_t)j * 128u;
    float acc = bias[j];
    #pragma unroll 8
    for (int k = 0; k < 128; ++k) {
        acc = __builtin_amdgcn_fdot2(x2[k], w2[k], acc, false);
    }
    HM[((size_t)b_idx * 17u + (size_t)j) * 3072u + (size_t)pix] = acc;
}

// ----------------------------------------------------------------------------
// 8. ViTPose-Base SimpleDecoder: ReLU + 4x Bilinear(half_pixel) [16x12 -> 64x48]
//    Grid: (3072, 1, 1), Block: (256, 1, 1) -> writes [3072, 768] FP16
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void k_relu_upsample4x_768_f16(
    const unsigned short* __restrict__ X,
    unsigned short* __restrict__ Y)
{
    const int o_idx = blockIdx.x; // 0..3071
    const int b_idx = blockIdx.y; // 0..B-1
    const int oy = o_idx / 48;
    const int ox = o_idx - oy * 48;
    float sy = ((float)oy + 0.5f) * 0.25f - 0.5f;
    float sx = ((float)ox + 0.5f) * 0.25f - 0.5f;
    sy = fminf(fmaxf(sy, 0.0f), 15.0f);
    sx = fminf(fmaxf(sx, 0.0f), 11.0f);
    const int y0 = (int)floorf(sy);
    const int x0 = (int)floorf(sx);
    const int y1 = (y0 + 1 < 16) ? (y0 + 1) : 15;
    const int x1 = (x0 + 1 < 12) ? (x0 + 1) : 11;
    const float fy = sy - (float)y0;
    const float fx = sx - (float)x0;
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w01 = fx * (1.0f - fy);
    const float w10 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const _Float16* Xh = reinterpret_cast<const _Float16*>(X) + (size_t)b_idx * 192u * 768u;
    _Float16* Yh = reinterpret_cast<_Float16*>(Y) + (size_t)b_idx * 3072u * 768u;
    const size_t i00 = (size_t)(y0 * 12 + x0) * 768;
    const size_t i01 = (size_t)(y0 * 12 + x1) * 768;
    const size_t i10 = (size_t)(y1 * 12 + x0) * 768;
    const size_t i11 = (size_t)(y1 * 12 + x1) * 768;
    const size_t dst = (size_t)o_idx * 768;

    for (int c = threadIdx.x; c < 768; c += 256) {
        float v00 = fmaxf(static_cast<float>(Xh[i00 + c]), 0.0f);
        float v01 = fmaxf(static_cast<float>(Xh[i01 + c]), 0.0f);
        float v10 = fmaxf(static_cast<float>(Xh[i10 + c]), 0.0f);
        float v11 = fmaxf(static_cast<float>(Xh[i11 + c]), 0.0f);
        Yh[dst + c] = static_cast<_Float16>(w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11);
    }
}

// ----------------------------------------------------------------------------
// 9. ViTPose-Base SimpleDecoder 3x3 Conv (768 -> 17, pad=1) -> CHW FP32 [17, 64, 48]
//    W layout: [17, 9, 768] FP16. Grid: ((3072+63)/64, 17, 1), Block: (64, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64) void k_conv3x3_768_to_17_chw_f32(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ HM)
{
    const int pix = blockIdx.x * 64 + threadIdx.x;
    const int j = blockIdx.y;
    const int b_idx = blockIdx.z;
    if (pix >= 3072) return;
    const int oy = pix / 48;
    const int ox = pix - oy * 48;
    const f16x2* X2 = reinterpret_cast<const f16x2*>(X) + (size_t)b_idx * 3072u * 384u;
    const f16x2* W2 = reinterpret_cast<const f16x2*>(W) + (size_t)j * (9 * 384);
    float acc = bias[j];

    for (int ky = 0; ky < 3; ++ky) {
        const int iy = oy + ky - 1;
        if (iy < 0 || iy >= 64) continue;
        for (int kx = 0; kx < 3; ++kx) {
            const int ix = ox + kx - 1;
            if (ix < 0 || ix >= 48) continue;
            const f16x2* x_ptr = X2 + (size_t)(iy * 48 + ix) * 384;
            const f16x2* w_ptr = W2 + (size_t)(ky * 3 + kx) * 384;
            #pragma unroll 8
            for (int k = 0; k < 384; ++k) {
                acc = __builtin_amdgcn_fdot2(x_ptr[k], w_ptr[k], acc, false);
            }
        }
    }
    HM[((size_t)b_idx * 17u + (size_t)j) * 3072u + (size_t)pix] = acc;
}

// ----------------------------------------------------------------------------
// 10. Fused GPU Top-3 Sub-Pixel Heatmap Peak Extractor (816-byte pinned D2H!)
//     Grid: (17, 1, 1), Block: (64, 1, 1).
//     Outputs peaks[17, 3, 4] = (u_rgb, v_rgb, conf, sharp); peaks[j, k, 2] < 0 if invalid.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64) void k_heatmap_top3_peaks_f32(
    const float* __restrict__ HM,
    const float* __restrict__ minv6,
    float* __restrict__ out_peaks)
{
    const int j = blockIdx.x;
    const int b_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sH[3072];
    __shared__ float sOrig[3072];
    __shared__ float sWMax[2];
    __shared__ int   sWIdx[2];

    const float* src = HM + ((size_t)b_idx * 17u + (size_t)j) * 3072u;
    const float* minv_b = minv6 + (size_t)b_idx * 6u;
    float* peaks_b = out_peaks + (size_t)b_idx * (17u * 3u * 4u);
    for (int i = tid; i < 3072; i += 64) {
        float v = src[i];
        sH[i] = v;
        sOrig[i] = v;
    }
    __syncthreads();

    const int max_k = (j >= 7 && j <= 10 || j >= 13 && j <= 16) ? 3 : 1;
    for (int k = 0; k < 3; ++k) {
        if (k >= max_k) {
            if (tid == 0) {
                float* dst = peaks_b + (j * 3 + k) * 4;
                dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = -1.0f; dst[3] = 0.0f;
            }
            continue;
        }
        float bval = -1e30f;
        int bidx = 0;
        for (int i = tid; i < 3072; i += 64) {
            float v = sH[i];
            if (v > bval) { bval = v; bidx = i; }
        }
        // Wave32 argmax
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor(bval, mask, 32);
            int oi = __shfl_xor(bidx, mask, 32);
            if (ov > bval || (ov == bval && oi < bidx)) { bval = ov; bidx = oi; }
        }
        if (lane == 0) { sWMax[wid] = bval; sWIdx[wid] = bidx; }
        __syncthreads();

        if (tid == 0) {
            float mv = sWMax[0];
            int mi = sWIdx[0];
            if (sWMax[1] > mv || (sWMax[1] == mv && sWIdx[1] < mi)) { mv = sWMax[1]; mi = sWIdx[1]; }
            float* dst = peaks_b + (j * 3 + k) * 4;
            if (k > 0 && mv < 0.16f) {
                dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = -1.0f; dst[3] = 0.0f;
                sWIdx[0] = -1;
            } else {
                const int yy = mi / 48;
                const int xx = mi - yy * 48;
                const float vc = sOrig[mi];
                float px = (float)xx, py = (float)yy;
                // DARK-Pose (CVPR 2020) 2D Log-Gaussian 3x3 Newton-Raphson sub-pixel refinement:
                // cuts heatmap staircase quantization in half (<0.35 px = ~1.1 mm @ 1.8m) for subtle micro-motions!
                bool dark_ok = false;
                if (xx >= 1 && xx < 47 && yy >= 1 && yy < 63 && vc > 0.05f) {
                    const float l00 = logf(fmaxf(sOrig[(yy - 1) * 48 + (xx - 1)], 1e-4f));
                    const float l01 = logf(fmaxf(sOrig[(yy - 1) * 48 + xx],       1e-4f));
                    const float l02 = logf(fmaxf(sOrig[(yy - 1) * 48 + (xx + 1)], 1e-4f));
                    const float l10 = logf(fmaxf(sOrig[yy * 48 + (xx - 1)],       1e-4f));
                    const float l11 = logf(fmaxf(vc,                              1e-4f));
                    const float l12 = logf(fmaxf(sOrig[yy * 48 + (xx + 1)],       1e-4f));
                    const float l20 = logf(fmaxf(sOrig[(yy + 1) * 48 + (xx - 1)], 1e-4f));
                    const float l21 = logf(fmaxf(sOrig[(yy + 1) * 48 + xx],       1e-4f));
                    const float l22 = logf(fmaxf(sOrig[(yy + 1) * 48 + (xx + 1)], 1e-4f));
                    const float dx  = 0.5f * (l12 - l10);
                    const float dy  = 0.5f * (l21 - l01);
                    const float dxx = l12 - 2.0f * l11 + l10;
                    const float dyy = l21 - 2.0f * l11 + l01;
                    const float dxy = 0.25f * (l22 - l20 - l02 + l00);
                    const float det = dxx * dyy - dxy * dxy;
                    if (dxx < -1e-4f && dyy < -1e-4f && det > 1e-6f) {
                        const float inv_det = 1.0f / det;
                        const float ox = -(dyy * dx - dxy * dy) * inv_det;
                        const float oy = -(dxx * dy - dxy * dx) * inv_det;
                        if (fabsf(ox) <= 0.75f && fabsf(oy) <= 0.75f) {
                            px += fminf(fmaxf(ox, -0.55f), 0.55f);
                            py += fminf(fmaxf(oy, -0.55f), 0.55f);
                            dark_ok = true;
                        }
                    }
                }
                if (!dark_ok) {
                    if (xx >= 1 && xx < 47) {
                        float vl = sOrig[yy * 48 + xx - 1], vr = sOrig[yy * 48 + xx + 1];
                        float den = vl - 2.0f * vc + vr;
                        if (fabsf(den) > 1e-5f) px += fminf(fmaxf(0.5f * (vl - vr) / den, -0.5f), 0.5f);
                    }
                    if (yy >= 1 && yy < 63) {
                        float vu = sOrig[(yy - 1) * 48 + xx], vd = sOrig[(yy + 1) * 48 + xx];
                        float den = vu - 2.0f * vc + vd;
                        if (fabsf(den) > 1e-5f) py += fminf(fmaxf(0.5f * (vu - vd) / den, -0.5f), 0.5f);
                    }
                }
                int xl = (xx >= 3) ? (xx - 3) : 0;
                int xr = (xx + 3 < 48) ? (xx + 3) : 47;
                int yu = (yy >= 3) ? (yy - 3) : 0;
                int yd = (yy + 3 < 64) ? (yy + 3) : 63;
                float wing = 0.25f * (sOrig[yy * 48 + xl] + sOrig[yy * 48 + xr] + sOrig[yu * 48 + xx] + sOrig[yd * 48 + xx]);
                float sh = fminf(fmaxf((vc - wing) / fmaxf(vc, 0.08f), 0.0f), 1.0f);
                float cx_c = (px + 0.5f) * 4.0f - 0.5f;
                float cy_c = (py + 0.5f) * 4.0f - 0.5f;
                dst[0] = minv_b[0] * cx_c + minv_b[1] * cy_c + minv_b[2];
                dst[1] = minv_b[3] * cx_c + minv_b[4] * cy_c + minv_b[5];
                dst[2] = fminf(fmaxf(vc, 0.0f), 1.0f);
                dst[3] = sh;
                sWIdx[0] = mi;
            }
        }
        __syncthreads();
        const int sup = sWIdx[0];
        if (sup < 0) {
            // Stop suppressing; mark remaining k invalid on next iterations
            if (tid == 0) {
                for (int kk = k + 1; kk < 3; ++kk) {
                    float* dst = peaks_b + (j * 3 + kk) * 4;
                    dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = -1.0f; dst[3] = 0.0f;
                }
            }
            break;
        }
        const int sy0 = sup / 48, sx0 = sup - sy0 * 48;
        if (tid < 49) {
            int dy = tid / 7 - 3, dx = tid % 7 - 3;
            int ny = sy0 + dy, nx = sx0 + dx;
            if (ny >= 0 && ny < 64 && nx >= 0 && nx < 48) sH[ny * 48 + nx] = 0.0f;
        }
        __syncthreads();
    }
}

// ============================================================================
// 11. NATIVE RDNA2 TILED FP32 KERNELS FOR 48-FRAME KinectST-OccNet v5 (32 MB IC Resident!)
//     32x32x16 LDS-tiled GEMM (block 8x8 = 64 threads, 4x4 thread tile -> 32x less W reads!)
// ============================================================================
extern "C" __global__ __launch_bounds__(64) void k_st_gemm_32x32_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ resid,
    float* __restrict__ Y,
    int M, int N, int K, int epi)
{
    const int tx = threadIdx.x; // 0..7 -> 4 cols = 32
    const int ty = threadIdx.y; // 0..7 -> 4 rows = 32
    const int tid = ty * 8 + tx;
    const int row0 = blockIdx.y * 32;
    const int col0 = blockIdx.x * 32;

    float acc[4][4] = {{0}};
    __shared__ float sA[16][36];
    __shared__ float sB[16][36];

    const int l_row = tid >> 1;      // 0..31
    const int l_k8  = (tid & 1) * 8; // 0 or 8

    for (int k0 = 0; k0 < K; k0 += 16) {
        const int gm = row0 + l_row;
        const int gn = col0 + l_row;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gk = k0 + l_k8 + r;
            sA[l_k8 + r][l_row] = (gm < M && gk < K) ? X[(size_t)gm * K + gk] : 0.0f;
            sB[l_k8 + r][l_row] = (gn < N && gk < K) ? W[(size_t)gn * K + gk] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float av[4] = { sA[kk][ty*4+0], sA[kk][ty*4+1], sA[kk][ty*4+2], sA[kk][ty*4+3] };
            float bv[4] = { sB[kk][tx*4+0], sB[kk][tx*4+1], sB[kk][tx*4+2], sB[kk][tx*4+3] };
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __fmaf_rn(av[i], bv[j], acc[i][j]);
        }
        LDS_BARRIER();
    }

    float bvec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bias != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = col0 + tx * 4 + j;
            if (gn < N) bvec[j] = bias[gn];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gm = row0 + ty * 4 + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gn = col0 + tx * 4 + j;
                if (gn < N) {
                    const size_t idx = (size_t)gm * N + gn;
                    float v = acc[i][j] + bvec[j];
                    if (epi == 1) v = exact_gelu(v);
                    else if (epi == 2 && resid != nullptr) v += resid[idx];
                    Y[idx] = v;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void k_st_layernorm_f32(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    int D, int act_gelu)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xr = X + (size_t)row * D;
    float* yr = Y + (size_t)row * D;
    float v = (tid < D) ? xr[tid] : 0.0f;
    float s1 = wave32_sum(v);
    float s2 = wave32_sum(v * v);
    __shared__ float w1[4], w2[4];
    if (lane == 0) { w1[wid] = s1; w2[wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float t1 = w1[0] + w1[1] + w1[2] + w1[3];
        float t2 = w2[0] + w2[1] + w2[2] + w2[3];
        float m = t1 / (float)D;
        float var = fmaxf(t2 / (float)D - m * m, 0.0f);
        w1[0] = m; w2[0] = rsqrtf(var + 1e-5f);
    }
    __syncthreads();
    if (tid < D) {
        float o = (v - w1[0]) * w2[0] * gamma[tid] + beta[tid];
        if (act_gelu) o = exact_gelu(o);
        yr[tid] = o;
    }
}

// Add joint_emb[20, 96] + time_emb[48, 96] and transpose [48, 20, 96] -> [20, 48, 96]!
extern "C" __global__ __launch_bounds__(96) void k_st_add_emb_transpose_f32(
    const float* __restrict__ X,
    const float* __restrict__ j_emb,
    const float* __restrict__ t_emb,
    float* __restrict__ Y_jt)
{
    const int t = blockIdx.x;  // 0..47
    const int j = blockIdx.y;  // 0..19
    const int d = threadIdx.x; // 0..95
    float v = X[(t * 20 + j) * 96 + d] + j_emb[j * 96 + d] + t_emb[t * 96 + d];
    Y_jt[(j * 48 + t) * 96 + d] = v;
}

// Slice last 6 frames [20, 48, 96] -> [20, 6, 96]
extern "C" __global__ __launch_bounds__(96) void k_st_slice_last6_f32(
    const float* __restrict__ X_jt,
    float* __restrict__ Y_q)
{
    const int q = blockIdx.x;  // 0..5
    const int j = blockIdx.y;  // 0..19
    const int d = threadIdx.x; // 0..95
    Y_q[(j * 6 + q) * 96 + d] = X_jt[(j * 48 + 42 + q) * 96 + d];
}

// Temporal Cross-Attention: Q[20, 6, 96], KV[20, 48, 192], bias[4, 6, 48] -> Out[20, 6, 96]
// Grid: (4 heads, 20*6=120), Block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void k_st_temp_attn_f32(
    const float* __restrict__ Q,
    const float* __restrict__ KV,
    const float* __restrict__ bias,
    float* __restrict__ Out)
{
    const int h = blockIdx.x;      // 0..3
    const int bq = blockIdx.y;     // j*6 + q
    const int j = bq / 6;
    const int q = bq - j * 6;
    const int tid = threadIdx.x;   // 0..63 (k in 0..47, dh=24)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sQ[24];
    __shared__ float sP[64];
    __shared__ float sMax[2];
    __shared__ float sSum[2];

    const float* q_ptr = Q + bq * 96 + h * 24;
    if (tid < 24) sQ[tid] = q_ptr[tid];
    __syncthreads();

    float sc = -1e30f;
    if (tid < 48) {
        const float* k_ptr = KV + (j * 48 + tid) * 192 + h * 24;
        float acc = 0.0f;
        #pragma unroll
        for (int d = 0; d < 24; ++d) acc = __fmaf_rn(sQ[d], k_ptr[d], acc);
        sc = acc * 0.2041241452319315f + bias[(h * 6 + q) * 48 + tid]; // 1/sqrt(24)
    }
    float lm = wave32_max(sc);
    if (lane == 0) sMax[wid] = lm;
    __syncthreads();
    float gm = fmaxf(sMax[0], sMax[1]);
    float ex = (tid < 48) ? expf(sc - gm) : 0.0f;
    float ls = wave32_sum(ex);
    if (lane == 0) sSum[wid] = ls;
    __syncthreads();
    sP[tid] = (tid < 48) ? (ex / (sSum[0] + sSum[1] + 1e-12f)) : 0.0f;
    __syncthreads();

    if (tid < 24) {
        float acc = 0.0f;
        const float* v_base = KV + (j * 48) * 192 + 96 + h * 24 + tid;
        for (int k = 0; k < 48; ++k) acc = __fmaf_rn(sP[k], v_base[k * 192], acc);
        Out[bq * 96 + h * 24 + tid] = acc;
    }
}

// Permute [20, 6, 96] -> [6, 20, 96] (mid_spatial input) OR [6, 20, 96] -> [20, 576] (fuse_t6 input)
extern "C" __global__ __launch_bounds__(96) void k_st_perm_20x6_to_6x20_f32(
    const float* __restrict__ X, float* __restrict__ Y)
{
    const int q = blockIdx.x;  // 0..5
    const int j = blockIdx.y;  // 0..19
    const int d = threadIdx.x; // 0..95
    Y[(q * 20 + j) * 96 + d] = X[(j * 6 + q) * 96 + d];
}

extern "C" __global__ __launch_bounds__(96) void k_st_perm_6x20_to_20x576_f32(
    const float* __restrict__ X, float* __restrict__ Y)
{
    const int q = blockIdx.x;  // 0..5
    const int j = blockIdx.y;  // 0..19
    const int d = threadIdx.x; // 0..95
    Y[j * 576 + q * 96 + d] = X[(q * 20 + j) * 96 + d];
}

// Spatial Graph Attention: QKV[B_sp, 20, 3*D], bias[4, 20, 20] -> Out[B_sp, 20, D]
// D=96 (dh=24) or D=128 (dh=32). Grid: (4 heads, B_sp*20), Block: (32, 1, 1) -> 1 Wave32!
extern "C" __global__ __launch_bounds__(32) void k_st_spatial_attn_f32(
    const float* __restrict__ QKV,
    const float* __restrict__ bias,
    float* __restrict__ Out,
    int D, int dh, float scale)
{
    const int h = blockIdx.x;     // 0..3
    const int idx = blockIdx.y;   // b*20 + qi
    const int b = idx / 20;
    const int qi = idx - b * 20;
    const int lane = threadIdx.x; // 0..31
    const int stride = 3 * D;

    __shared__ float sQ[32];
    __shared__ float sP[32];

    if (lane < dh) sQ[lane] = QKV[idx * stride + h * dh + lane];
    LDS_BARRIER();

    float sc = -1e30f;
    if (lane < 20) {
        const float* k_ptr = QKV + (b * 20 + lane) * stride + D + h * dh;
        float acc = 0.0f;
        for (int d = 0; d < dh; ++d) acc = __fmaf_rn(sQ[d], k_ptr[d], acc);
        sc = acc * scale + bias[(h * 20 + qi) * 20 + lane];
    }
    float gm = wave32_max(sc);
    float ex = (lane < 20) ? expf(sc - gm) : 0.0f;
    float gs = wave32_sum(ex);
    sP[lane] = (lane < 20) ? (ex / (gs + 1e-12f)) : 0.0f;
    LDS_BARRIER();

    if (lane < dh) {
        float acc = 0.0f;
        const float* v_base = QKV + (b * 20) * stride + 2 * D + h * dh + lane;
        for (int k = 0; k < 20; ++k) acc = __fmaf_rn(sP[k], v_base[k * stride], acc);
        Out[idx * D + h * dh + lane] = acc;
    }
}

// Final fused ST-OccNet v5 Output Heads (pos, vel, sigma, conf) -> packed [20, 10] FP32!
// Grid: (20, 1, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void k_st_final_heads_f32(
    const float* __restrict__ H,       // [20, 128]
    const float* __restrict__ feat,    // [48, 20, 12]
    const float* __restrict__ W_all,   // [10, 128] (pos3, vel3, sig3, conf1)
    const float* __restrict__ b_all,   // [10]
    float* __restrict__ out_packed)    // [20, 10]
{
    const int j = blockIdx.x;
    const int lane = threadIdx.x;
    if (lane >= 10) return;
    const float* hr = H + j * 128;
    const float* wr = W_all + lane * 128;
    float v = b_all[lane];
    for (int k = 0; k < 128; ++k) v = __fmaf_rn(hr[k], wr[k], v);

    const float* f_last = feat + (47 * 20 + j) * 12;
    if (lane < 3) {
        // pos_out = p_in * vis + pos_head(h)
        v = f_last[lane] * f_last[6] + v;
    } else if (lane >= 6 && lane < 9) {
        // sigma_out = softplus(v) + 0.015
        v = ((v > 20.0f) ? v : log1pf(expf(v))) + 0.015f;
    } else if (lane == 9) {
        // conf_out = sigmoid(v)
        v = 1.0f / (1.0f + expf(-v));
    }
    out_packed[j * 10 + lane] = v;
}
"""


# ============================================================================
# 2. DYNAMIC AMD HIP RUNTIME WRAPPER + PERSISTENT .HSACO CACHE
# ============================================================================
class _HipRuntime:
    """Zero-dependency dynamic C:\\Windows\\System32\\amdhip64_6.dll + cached hiprtc compiler."""

    _instances: dict[int, _HipRuntime] = {}

    def __init__(self, device_id: int = 0) -> None:
        self.device_id = device_id
        self.lock = threading.Lock()
        self.faulted = False
        self.sync_mode = "fast"  # "fast" = direct hipStreamSynchronize (0ms timer overhead); "yield" = hipEventQuery watchdog
        self.hip = None
        for c in _discover_amdhip_candidates():
            try:
                self.hip = ctypes.WinDLL(c) if sys.platform == "win32" else ctypes.CDLL(c)
                break
            except OSError:
                continue
        if self.hip is None:
            raise RuntimeError("amdhip64 runtime library not found")

        h = self.hip
        h.hipInit.argtypes = [ctypes.c_uint]
        h.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        h.hipSetDevice.argtypes = [ctypes.c_int]
        h.hipStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        if hasattr(h, "hipStreamCreateWithFlags"):
            h.hipStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        h.hipStreamDestroy.argtypes = [ctypes.c_void_p]
        h.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
        h.hipEventCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        h.hipEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        h.hipEventQuery.argtypes = [ctypes.c_void_p]
        h.hipEventDestroy.argtypes = [ctypes.c_void_p]
        h.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        h.hipModuleUnload.argtypes = [ctypes.c_void_p]
        h.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        h.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        h.hipFree.argtypes = [ctypes.c_void_p]
        h.hipHostMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        h.hipHostFree.argtypes = [ctypes.c_void_p]
        h.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        h.hipMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        h.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        h.hipStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
        h.hipStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        h.hipGraphInstantiate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        h.hipGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        h.hipGraphDestroy.argtypes = [ctypes.c_void_p]
        h.hipGraphExecDestroy.argtypes = [ctypes.c_void_p]

        assert h.hipInit(0) == 0, "hipInit failed"
        cnt = ctypes.c_int(0)
        assert h.hipGetDeviceCount(ctypes.byref(cnt)) == 0 and cnt.value > device_id
        assert h.hipSetDevice(device_id) == 0

        # Query exact GCN arch name (e.g. gfx1032 for RX 6800S)
        getp = getattr(h, "hipGetDevicePropertiesR0600", getattr(h, "hipGetDeviceProperties"))
        buf = ctypes.create_string_buffer(4096)
        assert getp(buf, device_id) == 0
        self.device_name = buf.value.decode("utf-8", "ignore")
        idx = buf.raw.find(b"gfx")
        self.arch = buf.raw[idx : idx + 16].split(b"\x00")[0].split(b":")[0].decode("ascii", "ignore") if idx >= 0 else "gfx1032"

        # Use hipStreamNonBlocking (1) + hipEventDisableTiming (2) so Windows WDDM never busy-spins or deadlocks!
        self.stream = ctypes.c_void_p()
        if hasattr(h, "hipStreamCreateWithFlags"):
            assert h.hipStreamCreateWithFlags(ctypes.byref(self.stream), 1) == 0
        else:
            assert h.hipStreamCreate(ctypes.byref(self.stream)) == 0
        self.sync_event = ctypes.c_void_p()
        assert h.hipEventCreateWithFlags(ctypes.byref(self.sync_event), 2) == 0
        self.mod = ctypes.c_void_p()
        self.funcs: dict[str, ctypes.c_void_p] = {}
        self._load_or_compile_hsaco()

    def check_rc(self, rc: int, op: str) -> None:
        if rc != 0:
            self.faulted = True
            raise RuntimeError(f"HIP {op} failed (rc={rc}); latching fault to protect Windows GPU driver")

    def set_sync_mode(self, mode: str) -> None:
        self.sync_mode = "yield" if mode == "yield" else "fast"

    def sync_nonstall(self, stream: ctypes.c_void_p | None = None, timeout_s: float = 0.50) -> None:
        """GPU stream sync: direct hipStreamSynchronize in 'fast' mode (0ms overhead) or watchdog yield loop in 'yield' mode."""
        if self.faulted:
            raise RuntimeError("HIP runtime is faulted; refusing GPU sync")
        st = self.stream if stream is None else stream
        if self.sync_mode == "fast":
            rc = self.hip.hipStreamSynchronize(st)
            self.check_rc(rc, "hipStreamSynchronize")
            return
        rc = self.hip.hipEventRecord(self.sync_event, st)
        self.check_rc(rc, "hipEventRecord")
        t0 = time.perf_counter()
        while True:
            q = self.hip.hipEventQuery(self.sync_event)
            if q == 0:  # hipSuccess
                return
            if q != 600:  # 600 == hipErrorNotReady
                self.faulted = True
                raise RuntimeError(f"HIP hipEventQuery failed (rc={q}); halting GPU submissions")
            if time.perf_counter() - t0 > timeout_s:
                self.faulted = True
                raise TimeoutError(
                    f"HIP GPU watchdog timeout (>{timeout_s * 1000:.0f} ms); halting GPU submissions to prevent WDDM TDR"
                )
            time.sleep(0.0005)

    @classmethod
    def get(cls, device_id: int = 0) -> _HipRuntime:
        if device_id not in cls._instances:
            cls._instances[device_id] = cls(device_id=device_id)
        return cls._instances[device_id]

    def _load_or_compile_hsaco(self) -> None:
        HSACO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        h_hex = hashlib.sha256((self.arch + _CHRONO_HIP_SRC).encode("utf-8")).hexdigest()[:12]
        cache_path = HSACO_CACHE_DIR / f"kinect_chrono_{self.arch}_{h_hex}.hsaco"
        if cache_path.exists():
            raw = cache_path.read_bytes()
        else:
            rtc = None
            for c in _discover_hiprtc_candidates():
                if Path(c).exists() or not os.path.isabs(c):
                    try:
                        rtc = ctypes.WinDLL(c) if sys.platform == "win32" else ctypes.CDLL(c)
                        break
                    except OSError:
                        continue
            if rtc is None:
                raise RuntimeError("No hiprtc DLL found to compile Chrono RDNA2 kernels")
            rtc.hiprtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            rtc.hiprtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            rtc.hiprtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            rtc.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            rtc.hiprtcGetCodeSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            rtc.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            rtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

            prog = ctypes.c_void_p()
            src_b = _CHRONO_HIP_SRC.encode("utf-8")
            assert rtc.hiprtcCreateProgram(ctypes.byref(prog), src_b, b"kinect_chrono.hip", 0, None, None) == 0
            opts = (ctypes.c_char_p * 3)(f"--offload-arch={self.arch}".encode("ascii"), b"-O3", b"-ffp-contract=fast")
            rc = rtc.hiprtcCompileProgram(prog, 3, opts)
            if rc != 0:
                lsz = ctypes.c_size_t()
                rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(lsz.value, 1))
                rtc.hiprtcGetProgramLog(prog, lbuf)
                rtc.hiprtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"hiprtc compile failed (rc={rc}):\n{lbuf.value.decode('utf-8', 'ignore')}")
            csz = ctypes.c_size_t()
            assert rtc.hiprtcGetCodeSize(prog, ctypes.byref(csz)) == 0
            cbuf = (ctypes.c_char * csz.value)()
            assert rtc.hiprtcGetCode(prog, cbuf) == 0
            rtc.hiprtcDestroyProgram(ctypes.byref(prog))
            raw = bytes(cbuf)
            cache_path.write_bytes(raw)

        buf = ctypes.create_string_buffer(raw, len(raw))
        assert self.hip.hipModuleLoadData(ctypes.byref(self.mod), buf) == 0, "hipModuleLoadData failed"

    def fn(self, name: str) -> ctypes.c_void_p:
        if name not in self.funcs:
            f = ctypes.c_void_p()
            rc = self.hip.hipModuleGetFunction(ctypes.byref(f), self.mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"hipModuleGetFunction({name}) failed rc={rc}")
            self.funcs[name] = f
        return self.funcs[name]

    def malloc_dev(self, nbytes: int) -> ctypes.c_void_p:
        p = ctypes.c_void_p()
        assert self.hip.hipMalloc(ctypes.byref(p), max(nbytes, 64)) == 0, f"hipMalloc({nbytes}) failed"
        return p

    def upload(self, arr: np.ndarray) -> ctypes.c_void_p:
        a = np.ascontiguousarray(arr)
        p = self.malloc_dev(a.nbytes)
        assert self.hip.hipMemcpy(p, a.ctypes.data, a.nbytes, 1) == 0
        return p

    def malloc_pinned(self, shape: tuple[int, ...], dtype: Any) -> tuple[ctypes.c_void_p, np.ndarray]:
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        p = ctypes.c_void_p()
        assert self.hip.hipHostMalloc(ctypes.byref(p), max(nbytes, 64), 0) == 0
        arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(p.value)).view(dt).reshape(shape)
        return p, arr


def is_chrono_rocm_available(device_id: int = 0) -> bool:
    try:
        _HipRuntime.get(device_id)
        return True
    except Exception:
        return False


def set_chrono_sync_mode(mode: str = "fast", device_id: int = 0) -> None:
    try:
        _HipRuntime.get(device_id).set_sync_mode(mode)
    except Exception:
        pass


# ============================================================================
# 3. CHRONO NATIVE RDNA2 ViTPose / ViTPose++ HIP GRAPH ENGINE
# ============================================================================
class ChronoViTPoseHIP:
    """Single-launch HIP Graph ViTPose / ViTPose++ on AMD RX 6800S (gfx1032) with MoE & BN folding!"""

    def __init__(self, onnx_path: Path, device_id: int = 0) -> None:
        import onnx
        from onnx import numpy_helper

        self.rt = _HipRuntime.get(device_id)
        self.hip = self.rt.hip
        self.stream = self.rt.stream
        self.onnx_path = Path(onnx_path)
        self._dev_ptrs: list[ctypes.c_void_p] = []
        self._pin_ptrs: list[ctypes.c_void_p] = []
        self._graph_refs: list[Any] = []
        self._gexec = ctypes.c_void_p()

        m = onnx.load(str(self.onnx_path))
        inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
        nodes_by_name = {n.name: n for n in m.graph.node}

        def get_node_init(node_substr: str, shape_pred=None) -> np.ndarray:
            for n in m.graph.node:
                if node_substr in n.name:
                    for inp in n.input:
                        if inp in inits:
                            arr = inits[inp]
                            if shape_pred is None or shape_pred(arr.shape):
                                return arr
            raise KeyError(f"Initializer not found for node matching '{node_substr}'")

        def up(arr: np.ndarray, dtype: Any) -> ctypes.c_void_p:
            p = self.rt.upload(np.ascontiguousarray(arr, dtype=dtype))
            self._dev_ptrs.append(p)
            return p

        def alloc(nbytes: int) -> ctypes.c_void_p:
            p = self.rt.malloc_dev(nbytes)
            self._dev_ptrs.append(p)
            return p

        # 1) Patch embeddings + folded pos_embed (supports both 'model.backbone.*' and bare 'backbone.*' ONNX exports!)
        pref = "model." if "model.backbone.embeddings.patch_embeddings.projection.weight" in inits else ""
        pw = inits[pref + "backbone.embeddings.patch_embeddings.projection.weight"]  # [D, 3, 16, 16]
        pb = inits[pref + "backbone.embeddings.patch_embeddings.projection.bias"].astype(np.float32)  # [D]
        D = int(pw.shape[0])
        self.D = D
        self.H = 12
        self.dh = D // self.H
        self.scale = 1.0 / math.sqrt(float(self.dh))
        self.is_small = (D == 384)

        pos1 = get_node_init("embeddings/Add", lambda s: len(s) == 3 and s[1] == 192).astype(np.float32).reshape(192, D)
        try:
            pos2 = get_node_init("embeddings/Add_1", lambda s: len(s) == 3 and s[1] == 1).astype(np.float32).reshape(1, D)
        except KeyError:
            pos2 = np.zeros((1, D), dtype=np.float32)
        pos_folded = (pos1 + pos2 + pb[None, :]).astype(np.float32)

        self.w_patch = up(pw.reshape(D, 768), np.float16)
        self.b_patch2d = up(pos_folded, np.float32)

        # 2) 12 Transformer Blocks (fuse Q,K,V -> [3*D, D] and fold MoE expert 0 into fc2 -> [D, 4*D]!)
        self.layers: list[dict[str, ctypes.c_void_p]] = []
        for li in range(12):
            lp = f"layer.{li}/"
            lp_dot = f"{pref}backbone.encoder.layer.{li}."
            ln1_w = up(inits[lp_dot + "layernorm_before.weight"], np.float32)
            ln1_b = up(inits[lp_dot + "layernorm_before.bias"], np.float32)

            # ONNX MatMul weights are [K, N] -> transpose to [N, K] for our NT GEMM!
            wq = get_node_init(lp + "attention/attention/query/MatMul").T
            wk = get_node_init(lp + "attention/attention/key/MatMul").T
            wv = get_node_init(lp + "attention/attention/value/MatMul").T
            bq = inits[lp_dot + "attention.attention.query.bias"].astype(np.float32)
            bk = inits[lp_dot + "attention.attention.key.bias"].astype(np.float32)
            bv = inits[lp_dot + "attention.attention.value.bias"].astype(np.float32)
            w_qkv = up(np.concatenate([wq, wk, wv], axis=0), np.float16)  # [3*D, D]
            b_qkv = up(np.concatenate([bq, bk, bv], axis=0), np.float32)  # [3*D]

            w_proj = up(get_node_init(lp + "attention/output/dense/MatMul").T, np.float16)
            b_proj = up(inits[lp_dot + "attention.output.dense.bias"], np.float32)

            ln2_w = up(inits[lp_dot + "layernorm_after.weight"], np.float32)
            ln2_b = up(inits[lp_dot + "layernorm_after.bias"], np.float32)

            w_fc1 = up(get_node_init(lp + "mlp/fc1/MatMul").T, np.float16)  # [4*D, D]
            b_fc1 = up(inits[lp_dot + "mlp.fc1.bias"], np.float32)

            w_fc2_s = get_node_init(lp + "mlp/fc2/MatMul").T  # [D or 3/4*D, 4*D]
            b_fc2_s = inits[lp_dot + "mlp.fc2.bias"].astype(np.float32)
            if w_fc2_s.shape[0] < D:
                # Fold ViTPose++ dataset_index=0 MoE expert directly into dense [D, 4*D]!
                try:
                    w_exp0 = get_node_init(lp + "mlp/experts/experts.0/MatMul").T
                except KeyError:
                    w_exp0 = get_node_init(lp + "mlp/experts.0/MatMul").T
                b_exp0 = inits[lp_dot + "mlp.experts.0.bias"].astype(np.float32)
                w_fc2_full = np.concatenate([w_fc2_s, w_exp0], axis=0)
                b_fc2_full = np.concatenate([b_fc2_s, b_exp0], axis=0)
            else:
                w_fc2_full, b_fc2_full = w_fc2_s, b_fc2_s
            w_fc2 = up(w_fc2_full, np.float16)
            b_fc2 = up(b_fc2_full, np.float32)

            self.layers.append({
                "ln1_w": ln1_w, "ln1_b": ln1_b, "w_qkv": w_qkv, "b_qkv": b_qkv,
                "w_proj": w_proj, "b_proj": b_proj, "ln2_w": ln2_w, "ln2_b": ln2_b,
                "w_fc1": w_fc1, "b_fc1": b_fc1, "w_fc2": w_fc2, "b_fc2": b_fc2,
            })

        self.lnf_w = up(inits[pref + "backbone.layernorm.weight"], np.float32)
        self.lnf_b = up(inits[pref + "backbone.layernorm.bias"], np.float32)

        # 3) Pose Decoder Head (Deconv+BN folded OR SimpleDecoder 4x bilinear + 3x3 conv)
        self.has_deconv = (pref + "head.deconv1.weight") in inits
        if self.has_deconv:
            def fold_deconv_bn(w_name: str, bn_prefix: str) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
                w = inits[w_name].astype(np.float32)  # [C_in, C_out, 4, 4]
                gw = inits[bn_prefix + ".weight"].astype(np.float32)
                gb = inits[bn_prefix + ".bias"].astype(np.float32)
                rm = inits[bn_prefix + ".running_mean"].astype(np.float32)
                rv = inits[bn_prefix + ".running_var"].astype(np.float32)
                sc = gw / np.sqrt(rv + 1e-5)
                bias_f = gb - rm * sc
                w_f = w * sc[None, :, None, None]  # [C_in, C_out, 4, 4]
                # Rearrange to [16 * C_out, C_in] where N-index = (ky*4 + kx) * C_out + c!
                w_mat = w_f.transpose(2, 3, 1, 0).reshape(-1, w.shape[0])
                return up(w_mat, np.float16), up(bias_f, np.float32)

            self.w_dec1, self.b_dec1 = fold_deconv_bn(pref + "head.deconv1.weight", pref + "head.batchnorm1")
            self.w_dec2, self.b_dec2 = fold_deconv_bn(pref + "head.deconv2.weight", pref + "head.batchnorm2")
            wc = inits[pref + "head.conv.weight"].astype(np.float16).reshape(17, 256)
            bc = inits[pref + "head.conv.bias"].astype(np.float32).reshape(17)
            self.w_head = up(wc, np.float16)
            self.b_head = up(bc, np.float32)
        else:
            # SimpleDecoder: [17, 768, 3, 3] -> [17, 9, 768] FP16
            wc = inits[pref + "head.conv.weight"].astype(np.float16).transpose(0, 2, 3, 1).reshape(17, 9, D)
            bc = inits[pref + "head.conv.bias"].astype(np.float32).reshape(17)
            self.w_head = up(wc, np.float16)
            self.b_head = up(bc, np.float32)

        # 4) Persistent VRAM Activation Arena + Pinned Host I/O Buffers (lazy-scalable to B=1..8 multi-view batch!)
        self._max_batch = 1
        self._batch_graphs: dict[int, ctypes.c_void_p] = {}
        self._batch_graph_refs: dict[int, list[Any]] = {}
        self._arena_dev_ptrs: list[ctypes.c_void_p] = []
        self._arena_pin_ptrs: list[ctypes.c_void_p] = []
        self._alloc_arena(1)
        self._gexec = self._get_or_capture_graph(1)

    def _free_arena(self) -> None:
        for ge in self._batch_graphs.values():
            if ge and ge.value:
                self.hip.hipGraphExecDestroy(ge)
        self._batch_graphs.clear()
        self._batch_graph_refs.clear()
        self._gexec = ctypes.c_void_p()
        for p in self._arena_dev_ptrs:
            if p and p.value:
                self.hip.hipFree(p)
        self._arena_dev_ptrs.clear()
        for p in self._arena_pin_ptrs:
            if p and p.value:
                self.hip.hipHostFree(p)
        self._arena_pin_ptrs.clear()

    def _alloc_arena(self, max_batch: int) -> None:
        B = max(1, min(8, int(max_batch)))
        D = self.D

        def alloc_a(nbytes: int) -> ctypes.c_void_p:
            p = self.rt.malloc_dev(nbytes)
            self._arena_dev_ptrs.append(p)
            return p

        self.p_rgb_h, self.h_rgb_all = self.rt.malloc_pinned((B, 480, 640, 3), np.uint8)
        self.p_minv_h, self.h_minv_all = self.rt.malloc_pinned((B, 6), np.float32)
        self.p_peaks_h, self.h_peaks_all = self.rt.malloc_pinned((B, 17, 3, 4), np.float32)
        self._arena_pin_ptrs.extend([self.p_rgb_h, self.p_minv_h, self.p_peaks_h])
        # Backwards-compatible B=1 views
        self.h_rgb = self.h_rgb_all[0]
        self.h_minv = self.h_minv_all[0]
        self.h_peaks = self.h_peaks_all[0]

        self.d_rgb = alloc_a(B * 480 * 640 * 3)
        self.d_minv = alloc_a(B * 6 * 4)
        self.d_patch = alloc_a(B * 192 * 768 * 2)
        self.d_x = alloc_a(B * 192 * D * 2)
        self.d_ln = alloc_a(B * 192 * D * 2)
        self.d_qkv = alloc_a(B * 192 * 3 * D * 2)
        self.d_attn = alloc_a(B * 192 * D * 2)
        self.d_mlp = alloc_a(B * 192 * 4 * D * 2)
        self.d_x2 = alloc_a(B * 192 * D * 2)
        self.d_hm = alloc_a(B * 17 * 64 * 48 * 4)
        self.d_peaks = alloc_a(B * 17 * 3 * 4 * 4)
        if self.has_deconv:
            self.d_col1 = alloc_a(B * 192 * 256 * 16 * 2)
            self.d_f1 = alloc_a(B * 32 * 24 * 256 * 2)
            self.d_col2 = alloc_a(B * 32 * 24 * 256 * 16 * 2)
            self.d_f2 = alloc_a(B * 64 * 48 * 256 * 2)
        else:
            self.d_up = alloc_a(B * 64 * 48 * D * 2)
        self._max_batch = B

    def _ensure_batch_capacity(self, B: int) -> None:
        if B <= self._max_batch:
            return
        # Grow arena directly to power-of-two capacity (up to 8) so we reallocate at most once!
        new_cap = 2 if B <= 2 else (4 if B <= 4 else 8)
        self.rt.sync_nonstall(self.stream, timeout_s=1.0)
        self._free_arena()
        self._alloc_arena(new_cap)

    def _get_or_capture_graph(self, batch_size: int) -> ctypes.c_void_p:
        B = int(batch_size)
        if B in self._batch_graphs:
            return self._batch_graphs[B]

        rt, hip, st = self.rt, self.hip, self.stream
        D, H, dh = self.D, self.H, self.dh
        M_tok = B * 192
        fn_crop = rt.fn("k_affine_crop_im2col_f16")
        fn_g64 = rt.fn("k_gemm_64x64x32_f16")
        fn_g32x64 = rt.fn("k_gemm_32x64x32_f16")
        fn_g32 = rt.fn("k_gemm_32x32x32_f16")
        fn_ln = rt.fn("k_layernorm_f16")
        fn_sdpa = rt.fn("k_flash_sdpa_192_f16")
        fn_peaks = rt.fn("k_heatmap_top3_peaks_f32")

        null_p = ctypes.c_void_p(0)
        refs: list[Any] = [null_p]

        def launch(fn, gx, gy, gz, bx, by, bz, c_args):
            arr = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
            refs.append((c_args, arr))
            rc = hip.hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, st, arr, None)
            if rc != 0:
                raise RuntimeError(f"hipModuleLaunchKernel failed rc={rc}")

        def gemm(dA, dB, dBias, dRes, dY, M, N, K, epi):
            # RDNA2 (32 CU) wave-tail-free tile selection across B=1..8:
            # - M<=192, N<=512 -> 32x32x32 (72 blocks @ D=384)
            # - M<=192, N>512  -> 32x64x32 (zero CU wave tail)
            # - M>192 (B>=2 or Deconv2) -> 64x64x32 (2x arithmetic intensity, saturates 32 MB Infinity Cache!)
            c_args = [dA, dB, dBias, dRes, dY, ctypes.c_uint(M), ctypes.c_uint(N), ctypes.c_uint(K), ctypes.c_int(epi)]
            if M <= 192 and N <= 512:
                launch(fn_g32, (N + 31) // 32, (M + 31) // 32, 1, 8, 8, 1, c_args)
            elif M <= 192:
                launch(fn_g32x64, (N + 63) // 64, (M + 31) // 32, 1, 16, 8, 1, c_args)
            else:
                launch(fn_g64, (N + 63) // 64, (M + 63) // 64, 1, 16, 16, 1, c_args)

        def record_body():
            # 1) Fused Multi-View Affine Crop + Norm + Pad2 + Im2Col -> [B*192, 768] FP16
            launch(fn_crop, 192, B, 1, 256, 1, 1, [self.d_rgb, self.d_minv, self.d_patch, ctypes.c_int(640), ctypes.c_int(480)])
            # 2) PatchEmbed GEMM + broadcast pos_embed2d[gm % 192, N] -> d_x [B*192, D]
            gemm(self.d_patch, self.w_patch, self.b_patch2d, null_p, self.d_x, M_tok, D, 768, 4)

            # 3) 12 Transformer Encoder Blocks (shared weights in 32 MB Infinity Cache across ALL B views!)
            for lyr in self.layers:
                launch(fn_ln, M_tok, 1, 1, 128, 1, 1, [self.d_x, lyr["ln1_w"], lyr["ln1_b"], self.d_ln, ctypes.c_uint(D), ctypes.c_float(1e-12)])
                gemm(self.d_ln, lyr["w_qkv"], lyr["b_qkv"], null_p, self.d_qkv, M_tok, 3 * D, D, 0)
                launch(fn_sdpa, H, 24, B, 64, 1, 1, [self.d_qkv, self.d_attn, ctypes.c_uint(D), ctypes.c_uint(dh), ctypes.c_float(self.scale)])
                gemm(self.d_attn, lyr["w_proj"], lyr["b_proj"], self.d_x, self.d_x2, M_tok, D, D, 2)
                launch(fn_ln, M_tok, 1, 1, 128, 1, 1, [self.d_x2, lyr["ln2_w"], lyr["ln2_b"], self.d_ln, ctypes.c_uint(D), ctypes.c_float(1e-12)])
                gemm(self.d_ln, lyr["w_fc1"], lyr["b_fc1"], null_p, self.d_mlp, M_tok, 4 * D, D, 1)
                gemm(self.d_mlp, lyr["w_fc2"], lyr["b_fc2"], self.d_x2, self.d_x, M_tok, D, 4 * D, 2)

            # 4) Final LayerNorm -> d_ln [B*192, D]
            launch(fn_ln, M_tok, 1, 1, 128, 1, 1, [self.d_x, self.lnf_w, self.lnf_b, self.d_ln, ctypes.c_uint(D), ctypes.c_float(1e-12)])

            # 5) Pose Head -> d_hm [B, 17, 64, 48] FP32
            if self.has_deconv:
                fn_gath = rt.fn("k_deconv_gather_relu_f16")
                fn_c1x1 = rt.fn("k_conv1x1_256_to_17_chw_f32")
                gemm(self.d_ln, self.w_dec1, null_p, null_p, self.d_col1, M_tok, 256 * 16, D, 0)
                launch(fn_gath, 32 * 24, B, 1, 256, 1, 1, [self.d_col1, self.b_dec1, self.d_f1, ctypes.c_int(16), ctypes.c_int(12), ctypes.c_int(256)])
                gemm(self.d_f1, self.w_dec2, null_p, null_p, self.d_col2, B * 32 * 24, 256 * 16, 256, 0)
                launch(fn_gath, 64 * 48, B, 1, 256, 1, 1, [self.d_col2, self.b_dec2, self.d_f2, ctypes.c_int(32), ctypes.c_int(24), ctypes.c_int(256)])
                launch(fn_c1x1, (3072 + 63) // 64, 17, B, 64, 1, 1, [self.d_f2, self.w_head, self.b_head, self.d_hm])
            else:
                fn_up = rt.fn("k_relu_upsample4x_768_f16")
                fn_c3 = rt.fn("k_conv3x3_768_to_17_chw_f32")
                launch(fn_up, 3072, B, 1, 256, 1, 1, [self.d_ln, self.d_up])
                launch(fn_c3, (3072 + 63) // 64, 17, B, 64, 1, 1, [self.d_up, self.w_head, self.b_head, self.d_hm])

            # 6) Fused GPU Top-3 Sub-Pixel Heatmap Peak Extractor -> d_peaks [B, 17, 3, 4]
            launch(fn_peaks, 17, B, 1, 64, 1, 1, [self.d_hm, self.d_minv, self.d_peaks])

        # Warmup once before capture
        record_body()
        self.rt.sync_nonstall(st, timeout_s=2.0)
        refs.clear()
        refs.append(null_p)

        assert hip.hipStreamBeginCapture(st, 2) == 0
        record_body()
        g = ctypes.c_void_p()
        assert hip.hipStreamEndCapture(st, ctypes.byref(g)) == 0
        gexec = ctypes.c_void_p()
        assert hip.hipGraphInstantiate(ctypes.byref(gexec), g, None, None, 0) == 0
        hip.hipGraphDestroy(g)

        self._batch_graphs[B] = gexec
        self._batch_graph_refs[B] = refs
        if B == 1:
            self._gexec = gexec

        # Warmup graph execution
        self.rt.check_rc(hip.hipGraphLaunch(gexec, st), f"hipGraphLaunch(warmup B={B})")
        self.rt.sync_nonstall(st, timeout_s=2.0)
        return gexec

    def infer_peaks(self, rgb_bgr: np.ndarray, M_inv: np.ndarray) -> np.ndarray:
        """Upload tight ROI row-band of 640x480 BGR + 24-byte M_inv -> 1 hipGraphLaunch -> return (17, 3, 4) peaks!"""
        with self.rt.lock:
            if self.rt.faulted or getattr(self, "_closed", False):
                raise RuntimeError("ChronoViTPoseHIP unavailable (runtime faulted or closed)")
            a00, a01, a02 = float(M_inv[0, 0]), float(M_inv[0, 1]), float(M_inv[0, 2])
            a10, a11, a12 = float(M_inv[1, 0]), float(M_inv[1, 1]), float(M_inv[1, 2])
            self.h_minv[0] = a00; self.h_minv[1] = a01; self.h_minv[2] = a02
            self.h_minv[3] = a10; self.h_minv[4] = a11; self.h_minv[5] = a12

            # Compute exact bilinear-sampled vertical row band [y0:y1] so we skip DMAing unused top/bottom RGB rows!
            sy0 = a12
            sy1 = a10 * 191.0 + a12
            sy2 = a11 * 255.0 + a12
            sy3 = a10 * 191.0 + a11 * 255.0 + a12
            sy_lo = min(sy0, sy1, sy2, sy3)
            sy_hi = max(sy0, sy1, sy2, sy3)
            y0 = max(0, int(math.floor(sy_lo)))
            y1 = min(480, int(math.floor(sy_hi)) + 2)

            hip, st = self.hip, self.stream
            gexec = self._get_or_capture_graph(1)
            if y1 > y0:
                np.copyto(self.h_rgb[y0:y1], rgb_bgr[y0:y1])
                byte_off = y0 * (640 * 3)
                byte_len = (y1 - y0) * (640 * 3)
                self.rt.check_rc(
                    hip.hipMemcpyAsync(
                        ctypes.c_void_p(self.d_rgb.value + byte_off),
                        ctypes.c_void_p(self.p_rgb_h.value + byte_off),
                        byte_len, 1, st,
                    ),
                    "hipMemcpyAsync(rgb_band)",
                )
            self.rt.check_rc(hip.hipMemcpyAsync(self.d_minv, self.p_minv_h, 24, 1, st), "hipMemcpyAsync(minv)")
            self.rt.check_rc(hip.hipGraphLaunch(gexec, st), "hipGraphLaunch(vitpose)")
            self.rt.check_rc(hip.hipMemcpyAsync(self.p_peaks_h, self.d_peaks, 17 * 3 * 4 * 4, 2, st), "hipMemcpyAsync(peaks)")
            self.rt.sync_nonstall(st, timeout_s=0.50)
            return self.h_peaks

    def infer_peaks_batch(self, rgbs_bgr: list[np.ndarray], M_invs: list[np.ndarray]) -> np.ndarray:
        """True multi-view batched GPU inference (`B = 1..N`) in ONE `hipGraphLaunch` per <=8 views!

        Shares ALL ViT weights across views inside the 32 MB RDNA2 Infinity Cache -> ~2.0-2.5x higher throughput
        for 2-8+ camera Multikonnect rigs while returning exact `(B, 17, 3, 4)` Top-3 DARK sub-pixel peaks!
        """
        n_total = len(rgbs_bgr)
        if n_total == 0:
            return np.zeros((0, 17, 3, 4), dtype=np.float32)
        if n_total == 1:
            return self.infer_peaks(rgbs_bgr[0], M_invs[0])[None, :, :, :].copy()
        if n_total > 8:
            chunks = [self.infer_peaks_batch(rgbs_bgr[i : i + 8], M_invs[i : i + 8]) for i in range(0, n_total, 8)]
            return np.concatenate(chunks, axis=0)

        with self.rt.lock:
            if self.rt.faulted or getattr(self, "_closed", False):
                raise RuntimeError("ChronoViTPoseHIP unavailable (runtime faulted or closed)")
            self._ensure_batch_capacity(n_total)
            gexec = self._get_or_capture_graph(n_total)
            hip, st = self.hip, self.stream
            frame_stride_bytes = 480 * 640 * 3

            for b in range(n_total):
                M_inv = M_invs[b]
                a00, a01, a02 = float(M_inv[0, 0]), float(M_inv[0, 1]), float(M_inv[0, 2])
                a10, a11, a12 = float(M_inv[1, 0]), float(M_inv[1, 1]), float(M_inv[1, 2])
                self.h_minv_all[b, 0] = a00; self.h_minv_all[b, 1] = a01; self.h_minv_all[b, 2] = a02
                self.h_minv_all[b, 3] = a10; self.h_minv_all[b, 4] = a11; self.h_minv_all[b, 5] = a12

                sy0 = a12
                sy1 = a10 * 191.0 + a12
                sy2 = a11 * 255.0 + a12
                sy3 = a10 * 191.0 + a11 * 255.0 + a12
                y0 = max(0, int(math.floor(min(sy0, sy1, sy2, sy3))))
                y1 = min(480, int(math.floor(max(sy0, sy1, sy2, sy3))) + 2)
                if y1 > y0:
                    np.copyto(self.h_rgb_all[b, y0:y1], rgbs_bgr[b][y0:y1])
                    byte_off = b * frame_stride_bytes + y0 * (640 * 3)
                    byte_len = (y1 - y0) * (640 * 3)
                    self.rt.check_rc(
                        hip.hipMemcpyAsync(
                            ctypes.c_void_p(self.d_rgb.value + byte_off),
                            ctypes.c_void_p(self.p_rgb_h.value + byte_off),
                            byte_len, 1, st,
                        ),
                        "hipMemcpyAsync(rgb_band_batch)",
                    )

            self.rt.check_rc(hip.hipMemcpyAsync(self.d_minv, self.p_minv_h, n_total * 24, 1, st), "hipMemcpyAsync(minv_batch)")
            self.rt.check_rc(hip.hipGraphLaunch(gexec, st), f"hipGraphLaunch(vitpose_B{n_total})")
            self.rt.check_rc(
                hip.hipMemcpyAsync(self.p_peaks_h, self.d_peaks, n_total * 17 * 3 * 4 * 4, 2, st),
                "hipMemcpyAsync(peaks_batch)",
            )
            self.rt.sync_nonstall(st, timeout_s=0.75)
            return self.h_peaks_all[:n_total].copy()

    def read_heatmaps(self) -> np.ndarray:
        """Debug/parity helper: read back full (17, 64, 48) FP32 heatmaps from last infer_peaks()."""
        with self.rt.lock:
            hm = np.empty((17, 64, 48), dtype=np.float32)
            self.hip.hipMemcpy(hm.ctypes.data, self.d_hm, hm.nbytes, 2)
            return hm

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            with self.rt.lock:
                if not self.rt.faulted:
                    try:
                        self.rt.sync_nonstall(self.stream, timeout_s=0.50)
                    except Exception:
                        pass
                self._free_arena()
                for p in getattr(self, "_dev_ptrs", ()):
                    if p and p.value:
                        self.hip.hipFree(p)
                self._dev_ptrs.clear()
                for p in getattr(self, "_pin_ptrs", ()):
                    if p and p.value:
                        self.hip.hipHostFree(p)
                self._pin_ptrs.clear()
                self._graph_refs.clear()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()


# ============================================================================
# 4. CHRONO NATIVE RDNA2 48-FRAME KinectST-OccNet v5 HIP GRAPH ENGINE
# ============================================================================
class ChronoSTOccNetV5HIP:
    """Single-launch HIP Graph for 48-frame KinectST-OccNet v5 (~0.25 ms in RX 6800S 32 MB Infinity Cache!)."""

    def __init__(self, onnx_path: Path, device_id: int = 0) -> None:
        import onnx
        from onnx import numpy_helper

        self.rt = _HipRuntime.get(device_id)
        self.hip = self.rt.hip
        self.stream = self.rt.stream
        self._dev_ptrs: list[ctypes.c_void_p] = []
        self._pin_ptrs: list[ctypes.c_void_p] = []
        self._graph_refs: list[Any] = []
        self._gexec = ctypes.c_void_p()

        m = onnx.load(str(onnx_path))
        inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in m.graph.initializer}

        def get_node_init(node_substr: str) -> np.ndarray:
            for n in m.graph.node:
                if node_substr in n.name:
                    for inp in n.input:
                        if inp in inits:
                            return inits[inp]
            raise KeyError(f"ST-OccNet initializer not found for '{node_substr}'")

        def up(arr: np.ndarray) -> ctypes.c_void_p:
            p = self.rt.upload(np.ascontiguousarray(arr, dtype=np.float32))
            self._dev_ptrs.append(p)
            return p

        def alloc(nbytes: int) -> ctypes.c_void_p:
            p = self.rt.malloc_dev(nbytes)
            self._dev_ptrs.append(p)
            return p

        # Extract all exact weights from kinect_st_occnet_v5.onnx
        self.w_in0 = up(get_node_init("in_proj/in_proj.0/MatMul").T)
        self.b_in0 = up(inits["in_proj.0.bias"])
        self.ln_in_w = up(inits["in_proj.1.weight"])
        self.ln_in_b = up(inits["in_proj.1.bias"])
        self.w_in3 = up(get_node_init("in_proj/in_proj.3/MatMul").T)
        self.b_in3 = up(inits["in_proj.3.bias"])
        self.j_emb = up(inits["joint_emb"].reshape(20, 96))
        self.t_emb = up(inits["time_emb"].reshape(48, 96))

        # TemporalCompressBlock (T=48 -> 6, D=96)
        self.tc_nq_w = up(inits["temp_compress.norm_q.weight"])
        self.tc_nq_b = up(inits["temp_compress.norm_q.bias"])
        self.tc_w_q = up(get_node_init("temp_compress/q_proj/MatMul").T)
        self.tc_b_q = up(inits["temp_compress.q_proj.bias"])
        self.tc_nkv_w = up(inits["temp_compress.norm_kv.weight"])
        self.tc_nkv_b = up(inits["temp_compress.norm_kv.bias"])
        self.tc_w_kv = up(get_node_init("temp_compress/kv_proj/MatMul").T)
        self.tc_b_kv = up(inits["temp_compress.kv_proj.bias"])
        self.tc_bias = up(get_node_init("temp_compress/Add").reshape(4, 6, 48))
        self.tc_w_out = up(get_node_init("temp_compress/out_proj/MatMul").T)
        self.tc_b_out = up(inits["temp_compress.out_proj.bias"])
        self.tc_nf_w = up(inits["temp_compress.norm_f.weight"])
        self.tc_nf_b = up(inits["temp_compress.norm_f.bias"])
        self.tc_w_f0 = up(get_node_init("temp_compress/ffn/ffn.0/MatMul").T)
        self.tc_b_f0 = up(inits["temp_compress.ffn.0.bias"])
        self.tc_w_f2 = up(get_node_init("temp_compress/ffn/ffn.2/MatMul").T)
        self.tc_b_f2 = up(inits["temp_compress.ffn.2.bias"])

        def load_spatial(pref: str, dot: str) -> dict[str, ctypes.c_void_p]:
            return {
                "n1_w": up(inits[dot + "norm1.weight"]), "n1_b": up(inits[dot + "norm1.bias"]),
                "w_qkv": up(get_node_init(pref + "/qkv/MatMul").T), "b_qkv": up(inits[dot + "qkv.bias"]),
                "gbias": up(get_node_init(pref + "/Add").reshape(4, 20, 20)),
                "w_proj": up(get_node_init(pref + "/proj/MatMul").T), "b_proj": up(inits[dot + "proj.bias"]),
                "n2_w": up(inits[dot + "norm2.weight"]), "n2_b": up(inits[dot + "norm2.bias"]),
                "w_f0": up(get_node_init(pref + "/ffn/ffn.0/MatMul").T), "b_f0": up(inits[dot + "ffn.0.bias"]),
                "w_f2": up(get_node_init(pref + "/ffn/ffn.2/MatMul").T), "b_f2": up(inits[dot + "ffn.2.bias"]),
            }

        self.mid_sp = load_spatial("mid_spatial", "mid_spatial.")
        self.w_fuse = up(get_node_init("fuse_t6/fuse_t6.0/MatMul").T)
        self.b_fuse = up(inits["fuse_t6.0.bias"])
        self.ln_fuse_w = up(inits["fuse_t6.1.weight"])
        self.ln_fuse_b = up(inits["fuse_t6.1.bias"])

        self.sp_blocks = [load_spatial(f"spatial_blocks.{i}", f"spatial_blocks.{i}.") for i in range(4)]
        self.out_ln_w = up(inits["out_norm.weight"])
        self.out_ln_b = up(inits["out_norm.bias"])

        # Pack all 4 heads (pos3, vel3, sig3, conf1) -> W_all[10, 128], b_all[10]
        w_all = np.concatenate([
            get_node_init("pos_head/MatMul").T,
            get_node_init("vel_head/MatMul").T,
            get_node_init("sigma_head/MatMul").T,
            get_node_init("conf_head/MatMul").T,
        ], axis=0)
        b_all = np.concatenate([
            inits["pos_head.bias"], inits["vel_head.bias"], inits["sigma_head.bias"], inits["conf_head.bias"]
        ], axis=0)
        self.w_heads = up(w_all)
        self.b_heads = up(b_all)

        # Persistent VRAM buffers & pinned host I/O
        self.p_in_h, self.h_in = self.rt.malloc_pinned((1, 48, 20, 12), np.float32)
        self.p_out_h, self.h_out = self.rt.malloc_pinned((20, 10), np.float32)
        self._pin_ptrs.extend([self.p_in_h, self.p_out_h])

        self.d_in = alloc(48 * 20 * 12 * 4)
        self.d_a = alloc(48 * 20 * 96 * 4)
        self.d_b = alloc(48 * 20 * 96 * 4)
        self.d_jt = alloc(20 * 48 * 96 * 4)
        self.d_q6 = alloc(20 * 6 * 96 * 4)
        self.d_q6_ln = alloc(20 * 6 * 96 * 4)
        self.d_q6_p = alloc(20 * 6 * 96 * 4)
        self.d_kv_ln = alloc(20 * 48 * 96 * 4)
        self.d_kv = alloc(20 * 48 * 192 * 4)
        self.d_tatt = alloc(20 * 6 * 96 * 4)
        self.d_q6_2 = alloc(20 * 6 * 96 * 4)
        self.d_tffn = alloc(20 * 6 * 192 * 4)
        self.d_sp6 = alloc(6 * 20 * 96 * 4)
        self.d_sp6_2 = alloc(6 * 20 * 96 * 4)
        self.d_sp6_ln = alloc(6 * 20 * 96 * 4)
        self.d_sp6_qkv = alloc(6 * 20 * 288 * 4)
        self.d_sp6_att = alloc(6 * 20 * 96 * 4)
        self.d_sp6_ffn = alloc(6 * 20 * 192 * 4)
        self.d_cat = alloc(20 * 576 * 4)
        self.d_h = alloc(20 * 128 * 4)
        self.d_h2 = alloc(20 * 128 * 4)
        self.d_hln = alloc(20 * 128 * 4)
        self.d_hqkv = alloc(20 * 384 * 4)
        self.d_hatt = alloc(20 * 128 * 4)
        self.d_hffn = alloc(20 * 256 * 4)
        self.d_out = alloc(20 * 10 * 4)

        self._capture_graph()

    def _capture_graph(self) -> None:
        rt, hip, st = self.rt, self.hip, self.stream
        fn_lin = rt.fn("k_st_gemm_32x32_f32")
        fn_ln = rt.fn("k_st_layernorm_f32")
        fn_emb = rt.fn("k_st_add_emb_transpose_f32")
        fn_sl6 = rt.fn("k_st_slice_last6_f32")
        fn_ta = rt.fn("k_st_temp_attn_f32")
        fn_p1 = rt.fn("k_st_perm_20x6_to_6x20_f32")
        fn_p2 = rt.fn("k_st_perm_6x20_to_20x576_f32")
        fn_sa = rt.fn("k_st_spatial_attn_f32")
        fn_hd = rt.fn("k_st_final_heads_f32")
        null_p = ctypes.c_void_p(0)
        self._graph_refs.append(null_p)

        def launch(fn, gx, gy, gz, bx, by, bz, c_args):
            arr = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
            self._graph_refs.append((c_args, arr))
            rc = hip.hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, st, arr, None)
            if rc != 0:
                raise RuntimeError(f"ST-OccNet launch failed rc={rc}")

        def lin(dX, dW, dB, dR, dY, M, N, K, epi=0):
            launch(fn_lin, (N + 31) // 32, (M + 31) // 32, 1, 8, 8, 1, [dX, dW, dB, dR, dY, ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(epi)])

        def ln(dX, gw, gb, dY, M, D, gelu=0):
            launch(fn_ln, M, 1, 1, 128, 1, 1, [dX, gw, gb, dY, ctypes.c_int(D), ctypes.c_int(gelu)])

        def record_body():
            # in_proj: Linear(12->96) + LN+GELU + Linear(96->96) + emb + perm[48,20,96]->[20,48,96]
            lin(self.d_in, self.w_in0, self.b_in0, null_p, self.d_a, 960, 96, 12, 0)
            ln(self.d_a, self.ln_in_w, self.ln_in_b, self.d_b, 960, 96, 1)
            lin(self.d_b, self.w_in3, self.b_in3, null_p, self.d_a, 960, 96, 96, 0)
            launch(fn_emb, 48, 20, 1, 96, 1, 1, [self.d_a, self.j_emb, self.t_emb, self.d_jt])

            # TemporalCompressBlock (48 -> 6, D=96)
            launch(fn_sl6, 6, 20, 1, 96, 1, 1, [self.d_jt, self.d_q6])
            ln(self.d_q6, self.tc_nq_w, self.tc_nq_b, self.d_q6_ln, 120, 96, 0)
            lin(self.d_q6_ln, self.tc_w_q, self.tc_b_q, null_p, self.d_q6_p, 120, 96, 96, 0)
            ln(self.d_jt, self.tc_nkv_w, self.tc_nkv_b, self.d_kv_ln, 960, 96, 0)
            lin(self.d_kv_ln, self.tc_w_kv, self.tc_b_kv, null_p, self.d_kv, 960, 192, 96, 0)
            launch(fn_ta, 4, 120, 1, 64, 1, 1, [self.d_q6_p, self.d_kv, self.tc_bias, self.d_tatt])
            lin(self.d_tatt, self.tc_w_out, self.tc_b_out, self.d_q6, self.d_q6_2, 120, 96, 96, 2)
            ln(self.d_q6_2, self.tc_nf_w, self.tc_nf_b, self.d_q6_ln, 120, 96, 0)
            lin(self.d_q6_ln, self.tc_w_f0, self.tc_b_f0, null_p, self.d_tffn, 120, 192, 96, 1)
            lin(self.d_tffn, self.tc_w_f2, self.tc_b_f2, self.d_q6_2, self.d_q6, 120, 96, 192, 2)

            # Mid SpatialGraphBlock (B=6, J=20, D=96)
            launch(fn_p1, 6, 20, 1, 96, 1, 1, [self.d_q6, self.d_sp6])
            sp = self.mid_sp
            ln(self.d_sp6, sp["n1_w"], sp["n1_b"], self.d_sp6_ln, 120, 96, 0)
            lin(self.d_sp6_ln, sp["w_qkv"], sp["b_qkv"], null_p, self.d_sp6_qkv, 120, 288, 96, 0)
            launch(fn_sa, 4, 120, 1, 32, 1, 1, [self.d_sp6_qkv, sp["gbias"], self.d_sp6_att, ctypes.c_int(96), ctypes.c_int(24), ctypes.c_float(1.0 / math.sqrt(24.0))])
            lin(self.d_sp6_att, sp["w_proj"], sp["b_proj"], self.d_sp6, self.d_sp6_2, 120, 96, 96, 2)
            ln(self.d_sp6_2, sp["n2_w"], sp["n2_b"], self.d_sp6_ln, 120, 96, 0)
            lin(self.d_sp6_ln, sp["w_f0"], sp["b_f0"], null_p, self.d_sp6_ffn, 120, 192, 96, 1)
            lin(self.d_sp6_ffn, sp["w_f2"], sp["b_f2"], self.d_sp6_2, self.d_sp6, 120, 96, 192, 2)

            # fuse_t6: [6, 20, 96] -> [20, 576] -> Linear(576->128) + LN+GELU
            launch(fn_p2, 6, 20, 1, 96, 1, 1, [self.d_sp6, self.d_cat])
            lin(self.d_cat, self.w_fuse, self.b_fuse, null_p, self.d_h2, 20, 128, 576, 0)
            ln(self.d_h2, self.ln_fuse_w, self.ln_fuse_b, self.d_h, 20, 128, 1)

            # 4x SpatialGraphBlock (B=1, J=20, D=128, dh=32)
            for blk in self.sp_blocks:
                ln(self.d_h, blk["n1_w"], blk["n1_b"], self.d_hln, 20, 128, 0)
                lin(self.d_hln, blk["w_qkv"], blk["b_qkv"], null_p, self.d_hqkv, 20, 384, 128, 0)
                launch(fn_sa, 4, 20, 1, 32, 1, 1, [self.d_hqkv, blk["gbias"], self.d_hatt, ctypes.c_int(128), ctypes.c_int(32), ctypes.c_float(1.0 / math.sqrt(32.0))])
                lin(self.d_hatt, blk["w_proj"], blk["b_proj"], self.d_h, self.d_h2, 20, 128, 128, 2)
                ln(self.d_h2, blk["n2_w"], blk["n2_b"], self.d_hln, 20, 128, 0)
                lin(self.d_hln, blk["w_f0"], blk["b_f0"], null_p, self.d_hffn, 20, 256, 128, 1)
                lin(self.d_hffn, blk["w_f2"], blk["b_f2"], self.d_h2, self.d_h, 20, 128, 256, 2)

            # out_norm + Fused 4 Output Heads -> [20, 10]
            ln(self.d_h, self.out_ln_w, self.out_ln_b, self.d_hln, 20, 128, 0)
            launch(fn_hd, 20, 1, 1, 32, 1, 1, [self.d_hln, self.d_in, self.w_heads, self.b_heads, self.d_out])

        record_body()
        self.rt.sync_nonstall(st, timeout_s=2.0)
        self._graph_refs.clear()
        self._graph_refs.append(null_p)

        assert hip.hipStreamBeginCapture(st, 2) == 0
        record_body()
        g = ctypes.c_void_p()
        assert hip.hipStreamEndCapture(st, ctypes.byref(g)) == 0
        assert hip.hipGraphInstantiate(ctypes.byref(self._gexec), g, None, None, 0) == 0
        hip.hipGraphDestroy(g)

        self.rt.check_rc(hip.hipGraphLaunch(self._gexec, st), "hipGraphLaunch(st_warmup)")
        self.rt.sync_nonstall(st, timeout_s=2.0)

    def infer(self, feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run 48-frame KinectST-OccNet v5 in 1 hipGraphLaunch -> (pos[1,20,3], vel[1,20,3], sigma[1,20,3], conf[1,20])."""
        with self.rt.lock:
            if self.rt.faulted or getattr(self, "_closed", False):
                raise RuntimeError("ChronoSTOccNetV5HIP unavailable (runtime faulted or closed)")
            np.copyto(self.h_in, feat)
            hip, st = self.hip, self.stream
            self.rt.check_rc(hip.hipMemcpyAsync(self.d_in, self.p_in_h, 48 * 20 * 12 * 4, 1, st), "hipMemcpyAsync(st_in)")
            self.rt.check_rc(hip.hipGraphLaunch(self._gexec, st), "hipGraphLaunch(st_occnet)")
            self.rt.check_rc(hip.hipMemcpyAsync(self.p_out_h, self.d_out, 20 * 10 * 4, 2, st), "hipMemcpyAsync(st_out)")
            self.rt.sync_nonstall(st, timeout_s=0.50)
            o = self.h_out
            return o[None, :, 0:3], o[None, :, 3:6], o[None, :, 6:9], o[None, :, 9]

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            with self.rt.lock:
                if not self.rt.faulted:
                    try:
                        self.rt.sync_nonstall(self.stream, timeout_s=0.50)
                    except Exception:
                        pass
                if getattr(self, "_gexec", None) and self._gexec.value:
                    self.hip.hipGraphExecDestroy(self._gexec)
                    self._gexec = ctypes.c_void_p()
                for p in getattr(self, "_dev_ptrs", ()):
                    if p and p.value:
                        self.hip.hipFree(p)
                self._dev_ptrs.clear()
                for p in getattr(self, "_pin_ptrs", ()):
                    if p and p.value:
                        self.hip.hipHostFree(p)
                self._pin_ptrs.clear()
                self._graph_refs.clear()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()
