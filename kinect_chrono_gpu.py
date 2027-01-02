"""Chrono Single-Source Portable AMD ROCm/HIP (dGPU + Ryzen iGPU) & NVIDIA CUDA Zero-Sync Graph Engine!

Applies the core GPU architecture from https://github.com/phystools/Chrono directly to live Kinect 3D tracking:
  - AMD ROCm/HIP dGPUs & Ryzen APU iGPUs (`gfx1032` RX 6800S, `gfx1035` 680M, `gfx1103` 780M, `gfx1150`/`gfx1151`
    890M/Strix Halo, `gfx11xx` RDNA3, `gfx120x` RDNA4, `gfx90a`/`gfx942`/`gfx950` CDNA2/3/4, `gfx90c`):
      Zero-dependency dynamic `amdhip64_6` (NEVER `amdhip64_7.dll` on Windows) + `hiprtc` JIT -> cached `.hsaco`.
  - NVIDIA CUDA (`sm_75..sm_120+`: Turing, Ampere, Ada, Hopper, Blackwell):
      Zero-dependency dynamic `nvcuda`/`libcuda.so.1` + `nvrtc` JIT -> cached `.ptx` + `cuGraphLaunch`.
  - Chrono `gpu_compat` single-source kernel suite:
      1. Native `fdot2` (`v_dot2c_f32_f16` / RDNA3/4 dual-issue / CUDA PTX FP16-FMA) GEMMs: `32x32`, `32x64`, `64x64`,
         Chrono `128x64x32` (1.2x on B>=2 & deconv2), and wave-tail-free Split-K `FC2` (0.0000 px batch parity!).
      2. Native RDNA4 `s_wait_dscnt 0; s_barrier_signal -1; s_barrier_wait -1` & RDNA2/3/CDNA `s_waitcnt lgkmcnt(0)`.
      3. Fused GPU `k_affine_crop_im2col_f16`, zero-barrier Wave32 LayerNorm, batched-barrier Flash-SDPA,
         coalesced 17-joint tiled head convs, and halved-LDS DARK-Pose `k_heatmap_top3_peaks_f32`.
      4. Single-launch Graph (`hipGraphLaunch` / `cuGraphLaunch`) with graph-captured H2D/D2H DMA for BOTH
         batched `B=1..8` ViTPose / ViTPose++ AND 12-ch/16-ch 48-frame KinectST-OccNet v5–v8!
"""

from __future__ import annotations

import atexit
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

from kononect.gpu_nap import GpuNap

MODELS_DIR = Path(__file__).resolve().parent / "models"
HSACO_CACHE_DIR = MODELS_DIR / "chrono_hsaco_cache"

_AMD_APU_PREFIXES = ("gfx1035", "gfx1036", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx90c")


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
    # Exclude hiprtc-builtins companion DLL/SO so we never attempt to load it as the compiler library
    seen: set[str] = set()
    out: list[str] = []
    for c in cands:
        if "builtins" in Path(c).name.lower():
            continue
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _discover_amdhip_candidates() -> list[str]:
    if sys.platform == "win32":
        # Strictly load amdhip64_6.dll on Windows (NEVER amdhip64_7.dll — Chrono ABI rule!)
        return [r"C:\Windows\System32\amdhip64_6.dll", "amdhip64_6.dll", "amdhip64.dll"]
    return ["libamdhip64.so.6", "libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"]


_DLL_DIR_HANDLES: list[Any] = []
_PRELOADED_RTC_BUILTINS: list[Any] = []


def _load_rtc_dll(path: str, *, win_dll: bool = False) -> ctypes.CDLL:
    """Load an NVRTC/HIPRTC compiler library cleanly, ensuring sibling builtins DLLs resolve on Windows."""
    p = Path(path)
    if sys.platform == "win32" and p.is_file():
        parent_s = str(p.parent)
        cur_path = os.environ.get("PATH", "")
        if parent_s.lower() not in cur_path.lower():
            os.environ["PATH"] = parent_s + os.pathsep + cur_path
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(parent_s))
            except Exception:
                pass
        # Pre-load sibling nvrtc-builtins / hiprtc-builtins so Win32 LoadLibraryA inside nvrtc/hiprtc always resolves!
        for pat in ("nvrtc-builtins*.dll", "hiprtc-builtins*.dll"):
            for bp in sorted(p.parent.glob(pat)):
                try:
                    _PRELOADED_RTC_BUILTINS.append(ctypes.CDLL(str(bp)))
                except OSError:
                    pass
    if win_dll and sys.platform == "win32":
        return ctypes.WinDLL(path)
    return ctypes.CDLL(path)


def _discover_nvrtc_candidates() -> list[str]:
    """Dynamically locate `nvrtc` across Windows/Linux CUDA toolkits & Python site-packages."""
    cands: list[str] = []
    if sys.platform == "win32":
        for root in [os.environ.get("CUDA_PATH", ""), os.environ.get("CUDA_HOME", "")]:
            if root:
                cands.extend(sorted(glob.glob(str(Path(root) / "bin" / "nvrtc64_*.dll")), reverse=True))
        sp_dirs = list(site.getsitepackages()) + [
            site.getusersitepackages(),
            str(Path(sys.base_prefix) / "Lib" / "site-packages"),
            str(Path(sys.base_exec_prefix) / "Lib" / "site-packages"),
        ]
        for sp in sp_dirs:
            if sp:
                cands.extend(sorted(glob.glob(str(Path(sp) / "nvidia" / "cuda_nvrtc" / "bin" / "nvrtc64_*.dll")), reverse=True))
                cands.extend(sorted(glob.glob(str(Path(sp) / "torch" / "lib" / "nvrtc64_*.dll")), reverse=True))
        cands.extend(sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\nvrtc64_*.dll"), reverse=True))
        cands.extend(["nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc.dll"])
    else:
        for root in [os.environ.get("CUDA_HOME", ""), os.environ.get("CUDA_PATH", ""), "/usr/local/cuda"]:
            if root:
                cands.extend(sorted(glob.glob(str(Path(root) / "lib64" / "libnvrtc.so*"))))
        sp_dirs = list(site.getsitepackages()) + [
            site.getusersitepackages(),
            str(Path(sys.base_prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"),
        ]
        for sp in sp_dirs:
            if sp:
                cands.extend(sorted(glob.glob(str(Path(sp) / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so*"))))
                cands.extend(sorted(glob.glob(str(Path(sp) / "torch" / "lib" / "libnvrtc.so*"))))
        cands.extend(["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"])
    seen: set[str] = set()
    out: list[str] = []
    for c in cands:
        nm = Path(c).name.lower()
        if "builtins" in nm or ".alt." in nm:
            continue
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


# ============================================================================
# 1. CHRONO SINGLE-SOURCE PORTABLE HIP (RDNA1-4/CDNA/APU) + CUDA KERNEL SUITE
# ============================================================================
_CHRONO_HIP_SRC = r"""
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define CHRONO_CUDA 1
struct __align__(4) f16x2 { unsigned short lo, hi; };
struct __align__(16) f16x2_4 { f16x2 v0, v1, v2, v3; };

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float f16x2_lo(f16x2 v) { return f16_to_f32(v.lo); }
__device__ __forceinline__ float f16x2_hi(f16x2 v) { return f16_to_f32(v.hi); }
__device__ __forceinline__ f16x2 make_f16x2(float a, float b) {
    f16x2 r; r.lo = f32_to_f16(a); r.hi = f32_to_f16(b); return r;
}
__device__ __forceinline__ f16x2 f16x2_zero() { f16x2 r; r.lo = 0u; r.hi = 0u; return r; }
__device__ __forceinline__ float fdot2_f16(f16x2 a, f16x2 b, float acc) {
    return __fmaf_rn(f16_to_f32(a.hi), f16_to_f32(b.hi),
           __fmaf_rn(f16_to_f32(a.lo), f16_to_f32(b.lo), acc));
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ unsigned int chrono_smem_u32(const void* p) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void chrono_cp_async_cg_16(unsigned int smem_addr, const void* gmem_ptr, unsigned int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void chrono_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void chrono_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void chrono_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3, unsigned int smem_addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}
__device__ __forceinline__ void chrono_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
__device__ __forceinline__ void chrono_mma_m16n8k8_f16_sm75(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int b0)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}
#endif
#define LDS_BARRIER() __syncthreads()
#define WAVE_SYNC32() __syncwarp(0xFFFFFFFFu)
#define GPU_SHFL_XOR32(val, mask) __shfl_xor_sync(0xFFFFFFFFu, (val), (mask), 32)
#else
#define CHRONO_CUDA 0
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
struct f16x2_4 { f16x2 v0, v1, v2, v3; };

__device__ __forceinline__ float f16_to_f32(unsigned short bits) {
    union { unsigned short u; _Float16 f; } c; c.u = bits;
    return static_cast<float>(c.f);
}
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    union { unsigned short u; _Float16 h; } c; c.h = static_cast<_Float16>(f);
    return c.u;
}
__device__ __forceinline__ float f16x2_lo(f16x2 v) { return static_cast<float>(v[0]); }
__device__ __forceinline__ float f16x2_hi(f16x2 v) { return static_cast<float>(v[1]); }
__device__ __forceinline__ f16x2 make_f16x2(float a, float b) {
    return f16x2{static_cast<_Float16>(a), static_cast<_Float16>(b)};
}
__device__ __forceinline__ f16x2 f16x2_zero() {
    return f16x2{static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
}
__device__ __forceinline__ float fdot2_f16(f16x2 a, f16x2 b, float acc) {
#if defined(CHRONO_NO_FDOT2)
    return __fmaf_rn(static_cast<float>(a[1]), static_cast<float>(b[1]),
           __fmaf_rn(static_cast<float>(a[0]), static_cast<float>(b[0]), acc));
#else
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#endif
}
// Chrono gpu_compat.h native LDS barriers (RDNA4 s_wait_dscnt + RDNA2/3/CDNA s_waitcnt lgkmcnt(0)!)
#if defined(CHRONO_GFX12) || defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
#define LDS_BARRIER() do { asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory"); } while (0)
#elif defined(__GFX10__) || defined(__GFX11__) || defined(__GFX9__)
#define LDS_BARRIER() do { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); } while (0)
#else
#define LDS_BARRIER() __syncthreads()
#endif
#define GPU_SHFL_XOR32(val, mask) __shfl_xor((val), (mask), 32)
#define WAVE_SYNC32() do {} while (0)
#endif

__device__ __forceinline__ float wave32_sum(float v) {
    v += GPU_SHFL_XOR32(v, 16);
    v += GPU_SHFL_XOR32(v, 8);
    v += GPU_SHFL_XOR32(v, 4);
    v += GPU_SHFL_XOR32(v, 2);
    v += GPU_SHFL_XOR32(v, 1);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, GPU_SHFL_XOR32(v, 16));
    v = fmaxf(v, GPU_SHFL_XOR32(v, 8));
    v = fmaxf(v, GPU_SHFL_XOR32(v, 4));
    v = fmaxf(v, GPU_SHFL_XOR32(v, 2));
    v = fmaxf(v, GPU_SHFL_XOR32(v, 1));
    return v;
}

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

__device__ __forceinline__ void chrono_sample_bgr(
    const unsigned char* __restrict__ rgb_b, int img_w, int img_h,
    int x, int y, float& b, float& g, float& r)
{
    if (x >= 0 && x < img_w && y >= 0 && y < img_h) {
        const int off = (y * img_w + x) * 3;
        b = (float)rgb_b[off + 0];
        g = (float)rgb_b[off + 1];
        r = (float)rgb_b[off + 2];
    } else {
        b = 114.0f; g = 114.0f; r = 114.0f;
    }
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

        float b00, g00, r00, b01, g01, r01, b10, g10, r10, b11, g11, r11;
        chrono_sample_bgr(rgb_b, img_w, img_h, x0,     y0,     b00, g00, r00);
        chrono_sample_bgr(rgb_b, img_w, img_h, x0 + 1, y0,     b01, g01, r01);
        chrono_sample_bgr(rgb_b, img_w, img_h, x0,     y0 + 1, b10, g10, r10);
        chrono_sample_bgr(rgb_b, img_w, img_h, x0 + 1, y0 + 1, b11, g11, r11);

        const float r = w00 * r00 + w01 * r01 + w10 * r10 + w11 * r11;
        const float g = w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11;
        const float b = w00 * b00 + w01 * b01 + w10 * b10 + w11 * b11;

        // ImageNet RGB norm fused into single FMA: (val/255 - mean) / std
        nr = __fmaf_rn(r, (1.0f / (255.0f * 0.229f)), -(0.485f / 0.229f));
        ng = __fmaf_rn(g, (1.0f / (255.0f * 0.224f)), -(0.456f / 0.224f));
        nb = __fmaf_rn(b, (1.0f / (255.0f * 0.225f)), -(0.406f / 0.225f));
    }

    unsigned short* dst = out_mat + ((size_t)b_idx * 192u + (size_t)p_idx) * 768u;
    dst[0 * 256 + tid] = f32_to_f16(nr);
    dst[1 * 256 + tid] = f32_to_f16(ng);
    dst[2 * 256 + tid] = f32_to_f16(nb);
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
    const unsigned int row0 = blockIdx.x * 64u;
    const unsigned int col0 = blockIdx.y * 64u;

    float acc[4][4] = {{0}};
    __shared__ f16x2 sA[16][68];
    __shared__ f16x2 sB[16][68];

    const unsigned int l_row = tid >> 2u;
    const unsigned int l_k4  = (tid & 3u) * 4u;
    const unsigned int K2 = K >> 1u;
    const f16x2* A2 = reinterpret_cast<const f16x2*>(A);
    const f16x2* B2 = reinterpret_cast<const f16x2*>(B);
    const f16x2 z2 = f16x2_zero();

    auto load_ab64 = [&](unsigned int k0, f16x2_4& va, f16x2_4& vb) {
        const unsigned int gm = row0 + l_row;
        const unsigned int gn = col0 + l_row;
        const unsigned int gk = k0 + l_k4;
        va = {z2, z2, z2, z2};
        vb = {z2, z2, z2, z2};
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
    };

    f16x2_4 va_cur, vb_cur;
    load_ab64(0u, va_cur, vb_cur);
    for (unsigned int k0 = 0u; k0 < K2; k0 += 16u) {
        sA[l_k4 + 0u][l_row] = va_cur.v0; sA[l_k4 + 1u][l_row] = va_cur.v1;
        sA[l_k4 + 2u][l_row] = va_cur.v2; sA[l_k4 + 3u][l_row] = va_cur.v3;
        sB[l_k4 + 0u][l_row] = vb_cur.v0; sB[l_k4 + 1u][l_row] = vb_cur.v1;
        sB[l_k4 + 2u][l_row] = vb_cur.v2; sB[l_k4 + 3u][l_row] = vb_cur.v3;
        __syncthreads();

        f16x2_4 va_nxt, vb_nxt;
        if (k0 + 16u < K2) load_ab64(k0 + 16u, va_nxt, vb_nxt);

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
                    acc[i][j] = fdot2_f16(av[i], bv[j], acc[i][j]);
        }
        va_cur = va_nxt;
        vb_cur = vb_nxt;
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

    const unsigned short* Rh = resid;
    unsigned short* Yh = Y;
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
                    else if (epi == 2 && Rh != nullptr) x += f16_to_f32(Rh[idx]);
                    else if (epi == 3) x = fmaxf(x, 0.0f);
                    v[j] = x;
                }
                const size_t b2 = (size_t)gm * N2 + ((col0 + tx * 4u) >> 1u);
                Y2[b2 + 0u] = make_f16x2(v[0], v[1]);
                Y2[b2 + 1u] = make_f16x2(v[2], v[3]);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int gn = col0 + tx * 4u + (unsigned int)j;
                    if (gn < N) {
                        const size_t idx = (size_t)gm * N + gn;
                        float v = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                        if (epi == 1) v = exact_gelu(v);
                        else if (epi == 2 && Rh != nullptr) v += f16_to_f32(Rh[idx]);
                        else if (epi == 3) v = fmaxf(v, 0.0f);
                        Yh[idx] = f32_to_f16(v);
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
    const unsigned int row0 = blockIdx.x * 32u;
    const unsigned int col0 = blockIdx.y * 64u;
    const unsigned int K2 = K >> 1u;
    const f16x2* A2 = reinterpret_cast<const f16x2*>(A);
    const f16x2* B2 = reinterpret_cast<const f16x2*>(B);
    const f16x2 z2 = f16x2_zero();

    float acc[4][4] = {{0}};
    __shared__ f16x2 sA[16][36];
    __shared__ f16x2 sB[16][68];

    const unsigned int a_row = tid >> 2u;       // 0..31
    const unsigned int a_k4  = (tid & 3u) * 4u; // 0, 4, 8, 12

    auto load_ab32x64 = [&](unsigned int k0, f16x2_4& va, f16x2_4& vb0, f16x2_4& vb1) {
        const unsigned int gk = k0 + a_k4;
        const unsigned int gm = row0 + a_row;
        va = {z2, z2, z2, z2};
        if (gm < M) {
            if (gk + 3u < K2) {
                va = *reinterpret_cast<const f16x2_4*>(&A2[(size_t)gm * K2 + gk]);
            } else {
                if (gk + 0u < K2) va.v0 = A2[(size_t)gm * K2 + gk + 0u];
                if (gk + 1u < K2) va.v1 = A2[(size_t)gm * K2 + gk + 1u];
                if (gk + 2u < K2) va.v2 = A2[(size_t)gm * K2 + gk + 2u];
            }
        }
        const unsigned int gn0 = col0 + a_row;
        vb0 = {z2, z2, z2, z2};
        if (gn0 < N) {
            if (gk + 3u < K2) {
                vb0 = *reinterpret_cast<const f16x2_4*>(&B2[(size_t)gn0 * K2 + gk]);
            } else {
                if (gk + 0u < K2) vb0.v0 = B2[(size_t)gn0 * K2 + gk + 0u];
                if (gk + 1u < K2) vb0.v1 = B2[(size_t)gn0 * K2 + gk + 1u];
                if (gk + 2u < K2) vb0.v2 = B2[(size_t)gn0 * K2 + gk + 2u];
            }
        }
        const unsigned int gn1 = col0 + a_row + 32u;
        vb1 = {z2, z2, z2, z2};
        if (gn1 < N) {
            if (gk + 3u < K2) {
                vb1 = *reinterpret_cast<const f16x2_4*>(&B2[(size_t)gn1 * K2 + gk]);
            } else {
                if (gk + 0u < K2) vb1.v0 = B2[(size_t)gn1 * K2 + gk + 0u];
                if (gk + 1u < K2) vb1.v1 = B2[(size_t)gn1 * K2 + gk + 1u];
                if (gk + 2u < K2) vb1.v2 = B2[(size_t)gn1 * K2 + gk + 2u];
            }
        }
    };

    f16x2_4 va_cur, vb0_cur, vb1_cur;
    load_ab32x64(0u, va_cur, vb0_cur, vb1_cur);
    for (unsigned int k0 = 0u; k0 < K2; k0 += 16u) {
        sA[a_k4 + 0u][a_row] = va_cur.v0; sA[a_k4 + 1u][a_row] = va_cur.v1;
        sA[a_k4 + 2u][a_row] = va_cur.v2; sA[a_k4 + 3u][a_row] = va_cur.v3;
        sB[a_k4 + 0u][a_row] = vb0_cur.v0; sB[a_k4 + 1u][a_row] = vb0_cur.v1;
        sB[a_k4 + 2u][a_row] = vb0_cur.v2; sB[a_k4 + 3u][a_row] = vb0_cur.v3;
        sB[a_k4 + 0u][a_row + 32u] = vb1_cur.v0; sB[a_k4 + 1u][a_row + 32u] = vb1_cur.v1;
        sB[a_k4 + 2u][a_row + 32u] = vb1_cur.v2; sB[a_k4 + 3u][a_row + 32u] = vb1_cur.v3;
        __syncthreads();

        f16x2_4 va_nxt, vb0_nxt, vb1_nxt;
        if (k0 + 16u < K2) load_ab32x64(k0 + 16u, va_nxt, vb0_nxt, vb1_nxt);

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
                    acc[i][j] = fdot2_f16(av[i], bv[j], acc[i][j]);
        }
        va_cur = va_nxt; vb0_cur = vb0_nxt; vb1_cur = vb1_nxt;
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

    const unsigned short* Rh = resid;
    unsigned short* Yh = Y;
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
                    else if (epi == 2 && Rh != nullptr) x += f16_to_f32(Rh[idx]);
                    else if (epi == 3) x = fmaxf(x, 0.0f);
                    v[j] = x;
                }
                const size_t b2 = (size_t)gm * N2 + ((col0 + tx * 4u) >> 1u);
                Y2[b2 + 0u] = make_f16x2(v[0], v[1]);
                Y2[b2 + 1u] = make_f16x2(v[2], v[3]);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int gn = col0 + tx * 4u + (unsigned int)j;
                    if (gn < N) {
                        const size_t idx = (size_t)gm * N + gn;
                        float v = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                        if (epi == 1) v = exact_gelu(v);
                        else if (epi == 2 && Rh != nullptr) v += f16_to_f32(Rh[idx]);
                        else if (epi == 3) v = fmaxf(v, 0.0f);
                        Yh[idx] = f32_to_f16(v);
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
    const unsigned int row0 = blockIdx.x * 32u;
    const unsigned int col0 = blockIdx.y * 32u;
    const unsigned int K2 = K >> 1u;
    const f16x2* A2 = reinterpret_cast<const f16x2*>(A);
    const f16x2* B2 = reinterpret_cast<const f16x2*>(B);
    const f16x2 z2 = f16x2_zero();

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
                    acc[i][j] = fdot2_f16(av[i], bv[j], acc[i][j]);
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

    const unsigned short* Rh = resid;
    unsigned short* Yh = Y;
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
                    else if (epi == 2 && Rh != nullptr) x += f16_to_f32(Rh[idx]);
                    else if (epi == 3) x = fmaxf(x, 0.0f);
                    v[j] = x;
                }
                const size_t b2 = (size_t)gm * N2 + ((col0 + tx * 4u) >> 1u);
                Y2[b2 + 0u] = make_f16x2(v[0], v[1]);
                Y2[b2 + 1u] = make_f16x2(v[2], v[3]);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int gn = col0 + tx * 4u + (unsigned int)j;
                    if (gn < N) {
                        const size_t idx = (size_t)gm * N + gn;
                        float v = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                        if (epi == 1) v = exact_gelu(v);
                        else if (epi == 2 && Rh != nullptr) v += f16_to_f32(Rh[idx]);
                        else if (epi == 3) v = fmaxf(v, 0.0f);
                        Yh[idx] = f32_to_f16(v);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3a. Chrono 96x64x32 FP16 GEMM (exact divisor of M=192/384/768/1536, 0% wasted rows!)
//     Column-major L2-persistent block order -> 1.14x-1.40x faster on 12-CU iGPU B=1 QKV/FC1/Dec1, 0.00000 bit-exact!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(192) void k_gemm_96x64x32_f16(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    const float* __restrict__ bias,
    const unsigned short* __restrict__ resid,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, int epi)
{
    const unsigned int tx = threadIdx.x; // 0..15 -> 4 cols = 64
    const unsigned int ty = threadIdx.y; // 0..11 -> 8 rows = 96
    const unsigned int tid = ty * 16u + tx;
    const unsigned int row0 = blockIdx.x * 96u;
    const unsigned int col0 = blockIdx.y * 64u;
    const unsigned int K2 = K >> 1u;
    const f16x2* A2 = reinterpret_cast<const f16x2*>(A);
    const f16x2* B2 = reinterpret_cast<const f16x2*>(B);
    const f16x2 z2 = f16x2_zero();

    float acc[8][4] = {{0}};
    __shared__ f16x2 sA[16][100];
    __shared__ f16x2 sB[16][68];

    const unsigned int l_row = tid >> 2u;       // 0..47
    const unsigned int l_k4  = (tid & 3u) * 4u; // 0, 4, 8, 12

    for (unsigned int k0 = 0u; k0 < K2; k0 += 16u) {
        const unsigned int gk = k0 + l_k4;
        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int lm = l_row + p * 48u;
            const unsigned int gm = row0 + lm;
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
            sA[l_k4 + 0u][lm] = va.v0; sA[l_k4 + 1u][lm] = va.v1;
            sA[l_k4 + 2u][lm] = va.v2; sA[l_k4 + 3u][lm] = va.v3;
        }
        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int ln = l_row + p * 48u;
            if (ln < 64u) {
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
                sB[l_k4 + 0u][ln] = vb.v0; sB[l_k4 + 1u][ln] = vb.v1;
                sB[l_k4 + 2u][ln] = vb.v2; sB[l_k4 + 3u][ln] = vb.v3;
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0u; kk < 16u; ++kk) {
            const f16x2_4 a0 = *reinterpret_cast<const f16x2_4*>(&sA[kk][ty * 8u]);
            const f16x2_4 a1 = *reinterpret_cast<const f16x2_4*>(&sA[kk][ty * 8u + 4u]);
            const f16x2_4 b0 = *reinterpret_cast<const f16x2_4*>(&sB[kk][tx * 4u]);
            const f16x2 av[8] = {a0.v0, a0.v1, a0.v2, a0.v3, a1.v0, a1.v1, a1.v2, a1.v3};
            const f16x2 bv[4] = {b0.v0, b0.v1, b0.v2, b0.v3};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fdot2_f16(av[i], bv[j], acc[i][j]);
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
    const unsigned short* Rh = resid;
    unsigned short* Yh = Y;
    const bool vec2_ok = ((N & 1u) == 0u) && (col0 + tx * 4u + 3u < N);
    f16x2* Y2 = reinterpret_cast<f16x2*>(Y);
    const unsigned int N2 = N >> 1u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int gm = row0 + ty * 8u + (unsigned int)i;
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
                    else if (epi == 2 && Rh != nullptr) x += f16_to_f32(Rh[idx]);
                    else if (epi == 3) x = fmaxf(x, 0.0f);
                    v[j] = x;
                }
                const size_t b2 = (size_t)gm * N2 + ((col0 + tx * 4u) >> 1u);
                Y2[b2 + 0u] = make_f16x2(v[0], v[1]);
                Y2[b2 + 1u] = make_f16x2(v[2], v[3]);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int gn = col0 + tx * 4u + (unsigned int)j;
                    if (gn < N) {
                        const size_t idx = (size_t)gm * N + gn;
                        float v = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                        if (epi == 1) v = exact_gelu(v);
                        else if (epi == 2 && Rh != nullptr) v += f16_to_f32(Rh[idx]);
                        else if (epi == 3) v = fmaxf(v, 0.0f);
                        Yh[idx] = f32_to_f16(v);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3b. Chrono 128x64x32 FP16 GEMM (ported from phystools/Chrono ppo_kernels.gpu!)
//     2x sB reuse + column-major L2-persistent block order -> 1.16x-1.60x faster on B>=2 & dec2, 0.00000 bit-exact!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void k_gemm_128x64x32_f16(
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
    const unsigned int row0 = blockIdx.x * 128u;
    const unsigned int col0 = blockIdx.y * 64u;
    const unsigned int K2 = K >> 1u;
    const f16x2* A2 = reinterpret_cast<const f16x2*>(A);
    const f16x2* B2 = reinterpret_cast<const f16x2*>(B);
    const f16x2 z2 = f16x2_zero();

    float acc[8][4] = {{0}};
    __shared__ f16x2 sA[16][132];
    __shared__ f16x2 sB[16][68];

    const unsigned int l_row = tid >> 2u;       // 0..63
    const unsigned int l_k4  = (tid & 3u) * 4u; // 0, 4, 8, 12

    for (unsigned int k0 = 0u; k0 < K2; k0 += 16u) {
        const unsigned int gk = k0 + l_k4;
        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int lm = l_row + p * 64u;
            const unsigned int gm = row0 + lm;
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
            sA[l_k4 + 0u][lm] = va.v0; sA[l_k4 + 1u][lm] = va.v1;
            sA[l_k4 + 2u][lm] = va.v2; sA[l_k4 + 3u][lm] = va.v3;
        }
        const unsigned int gn = col0 + l_row;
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
        sB[l_k4 + 0u][l_row] = vb.v0; sB[l_k4 + 1u][l_row] = vb.v1;
        sB[l_k4 + 2u][l_row] = vb.v2; sB[l_k4 + 3u][l_row] = vb.v3;
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0u; kk < 16u; ++kk) {
            const f16x2_4 a0 = *reinterpret_cast<const f16x2_4*>(&sA[kk][ty * 8u]);
            const f16x2_4 a1 = *reinterpret_cast<const f16x2_4*>(&sA[kk][ty * 8u + 4u]);
            const f16x2_4 b0 = *reinterpret_cast<const f16x2_4*>(&sB[kk][tx * 4u]);
            const f16x2 av[8] = {a0.v0, a0.v1, a0.v2, a0.v3, a1.v0, a1.v1, a1.v2, a1.v3};
            const f16x2 bv[4] = {b0.v0, b0.v1, b0.v2, b0.v3};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fdot2_f16(av[i], bv[j], acc[i][j]);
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
    const unsigned short* Rh = resid;
    unsigned short* Yh = Y;
    const bool vec2_ok = ((N & 1u) == 0u) && (col0 + tx * 4u + 3u < N);
    f16x2* Y2 = reinterpret_cast<f16x2*>(Y);
    const unsigned int N2 = N >> 1u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int gm = row0 + ty * 8u + (unsigned int)i;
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
                    else if (epi == 2 && Rh != nullptr) x += f16_to_f32(Rh[idx]);
                    else if (epi == 3) x = fmaxf(x, 0.0f);
                    v[j] = x;
                }
                const size_t b2 = (size_t)gm * N2 + ((col0 + tx * 4u) >> 1u);
                Y2[b2 + 0u] = make_f16x2(v[0], v[1]);
                Y2[b2 + 1u] = make_f16x2(v[2], v[3]);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int gn = col0 + tx * 4u + (unsigned int)j;
                    if (gn < N) {
                        const size_t idx = (size_t)gm * N + gn;
                        float v = acc[i][j] + ((epi == 4 && bias != nullptr) ? bias[b4_base + (size_t)j] : bvec[j]);
                        if (epi == 1) v = exact_gelu(v);
                        else if (epi == 2 && Rh != nullptr) v += f16_to_f32(Rh[idx]);
                        else if (epi == 3) v = fmaxf(v, 0.0f);
                        Yh[idx] = f32_to_f16(v);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3b. Wave-Tail-Free Split-K 32x64x32 FP16 GEMM + Fused Reduce/Bias/Residual Epilogue
//     Eliminates 33% CU wave-tail on FC2 (K=1536/3072) uniformly across B=1..8 (0.0000 px batch parity!)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void k_gemm_32x64x32_splitk_f16(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    float* __restrict__ partial,
    unsigned int M, unsigned int N, unsigned int K, unsigned int split_k)
{
    const unsigned int tx = threadIdx.x; // 0..15
    const unsigned int ty = threadIdx.y; // 0..7
    const unsigned int tid = ty * 16u + tx;
    const unsigned int row0 = blockIdx.x * 32u;
    const unsigned int col0 = blockIdx.y * 64u;
    const unsigned int sk = blockIdx.z;
    const unsigned int K2 = K >> 1u;
    const unsigned int chunk2 = ((K2 / split_k) + 15u) & ~15u;
    const unsigned int k_start = sk * chunk2;
    const unsigned int k_end = (k_start + chunk2 < K2) ? (k_start + chunk2) : K2;

    const f16x2* A2 = reinterpret_cast<const f16x2*>(A);
    const f16x2* B2 = reinterpret_cast<const f16x2*>(B);
    const f16x2 z2 = f16x2_zero();

    float acc[4][4] = {{0}};
    __shared__ f16x2 sA[16][36];
    __shared__ f16x2 sB[16][68];

    const unsigned int a_row = tid >> 2u;
    const unsigned int a_k4  = (tid & 3u) * 4u;

    for (unsigned int k0 = k_start; k0 < k_end; k0 += 16u) {
        const unsigned int gk = k0 + a_k4;
        const unsigned int gm = row0 + a_row;
        f16x2_4 va = {z2, z2, z2, z2};
        if (gm < M) {
            if (gk + 3u < k_end) {
                va = *reinterpret_cast<const f16x2_4*>(&A2[(size_t)gm * K2 + gk]);
            } else {
                if (gk + 0u < k_end) va.v0 = A2[(size_t)gm * K2 + gk + 0u];
                if (gk + 1u < k_end) va.v1 = A2[(size_t)gm * K2 + gk + 1u];
                if (gk + 2u < k_end) va.v2 = A2[(size_t)gm * K2 + gk + 2u];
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
                if (gk + 3u < k_end) {
                    vb = *reinterpret_cast<const f16x2_4*>(&B2[(size_t)gn * K2 + gk]);
                } else {
                    if (gk + 0u < k_end) vb.v0 = B2[(size_t)gn * K2 + gk + 0u];
                    if (gk + 1u < k_end) vb.v1 = B2[(size_t)gn * K2 + gk + 1u];
                    if (gk + 2u < k_end) vb.v2 = B2[(size_t)gn * K2 + gk + 2u];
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
                    acc[i][j] = fdot2_f16(av[i], bv[j], acc[i][j]);
        }
        LDS_BARRIER();
    }

    float* out_p = partial + (size_t)sk * (size_t)M * (size_t)N;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int gm = row0 + ty * 4u + (unsigned int)i;
        if (gm < M) {
            unsigned int gn0 = col0 + tx * 4u;
            if (gn0 + 3u < N) {
                *reinterpret_cast<float4*>(&out_p[(size_t)gm * N + gn0]) =
                    make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            } else {
                for (int j = 0; j < 4; ++j) {
                    if (gn0 + (unsigned int)j < N) out_p[(size_t)gm * N + gn0 + (unsigned int)j] = acc[i][j];
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_splitk_reduce_epi_f16(
    const float* __restrict__ partial,
    const float* __restrict__ bias,
    const unsigned short* __restrict__ resid,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int split_k, int epi)
{
    const unsigned int idx2 = blockIdx.x * 256u + threadIdx.x;
    const unsigned int total2 = (M * N) >> 1u;
    if (idx2 >= total2) return;
    const unsigned int idx = idx2 << 1u;
    const unsigned int col = idx % N;
    const size_t stride = (size_t)M * (size_t)N;

    float s0 = (bias != nullptr) ? bias[col + 0u] : 0.0f;
    float s1 = (bias != nullptr) ? bias[col + 1u] : 0.0f;
    for (unsigned int sk = 0u; sk < split_k; ++sk) {
        const float2 p = *reinterpret_cast<const float2*>(&partial[(size_t)sk * stride + idx]);
        s0 += p.x;
        s1 += p.y;
    }
    if (epi == 2 && resid != nullptr) {
        f16x2 r = reinterpret_cast<const f16x2*>(resid)[idx2];
        s0 += f16x2_lo(r);
        s1 += f16x2_hi(r);
    } else if (epi == 1) {
        s0 = exact_gelu(s0);
        s1 = exact_gelu(s1);
    } else if (epi == 3) {
        s0 = fmaxf(s0, 0.0f);
        s1 = fmaxf(s1, 0.0f);
    }
    reinterpret_cast<f16x2*>(Y)[idx2] = make_f16x2(s0, s1);
}

// ----------------------------------------------------------------------------
// 3b. Native-ISA Hardware Tensor Core FP16 GEMM (CUDA sm_80+ mma.sync.m16n8k16
//     + cp.async.cg + ldmatrix.x4; Turing sm_75 mma.sync.m16n8k8; RDNA2 fallback)
//     Grid: (ceil(M/64), ceil(N/64), 1), Block: (128, 1, 1) = 4 warps!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void k_gemm_tc_64x64x32_f16(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    const float* __restrict__ bias,
    const unsigned short* __restrict__ resid,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, int epi)
{
    const unsigned int row0 = blockIdx.x * 64u;
    const unsigned int col0 = blockIdx.y * 64u;
    const unsigned int tid = threadIdx.x; // 0..127

#if CHRONO_CUDA && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ unsigned short sA[2][64][32];
    __shared__ unsigned short sB[2][64][32];

    const unsigned int warp_id = tid >> 5u;
    const unsigned int lane    = tid & 31u;
    const unsigned int wm      = (warp_id >> 1u) * 32u; // 2 M-warps
    const unsigned int wn      = (warp_id & 1u) * 32u;  // 2 N-warps
    const unsigned int grp     = lane >> 2u;
    const unsigned int t_in_g  = lane & 3u;

    float d[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int c = 0; c < 4; ++c) d[mi][ni][c] = 0.0f;

    const unsigned int l_c   = tid & 3u;  // 0..3 (8 FP16 = 16 B)
    const unsigned int l_r32 = tid >> 2u; // 0..31

    auto stage_tile = [&](unsigned int buf, unsigned int k0) {
        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int lm = l_r32 + p * 32u;
            const unsigned int gm = row0 + lm;
            const unsigned int gk = k0 + (l_c << 3u);
            const unsigned int sc = l_c ^ ((lm >> 1u) & 3u);
            const unsigned int nb_a = (gm < M && gk < K) ? ((gk + 8u <= K) ? 16u : ((K - gk) * 2u)) : 0u;
            const unsigned short* src_a = (nb_a > 0u) ? (A + (size_t)gm * K + gk) : A;
            chrono_cp_async_cg_16(chrono_smem_u32(&sA[buf][lm][sc << 3u]), src_a, nb_a);

            const unsigned int gn = col0 + lm;
            const unsigned int nb_b = (gn < N && gk < K) ? ((gk + 8u <= K) ? 16u : ((K - gk) * 2u)) : 0u;
            const unsigned short* src_b = (nb_b > 0u) ? (B + (size_t)gn * K + gk) : B;
            chrono_cp_async_cg_16(chrono_smem_u32(&sB[buf][lm][sc << 3u]), src_b, nb_b);
        }
        chrono_cp_async_commit();
    };

    const unsigned int num_k = (K + 31u) >> 5u;
    stage_tile(0u, 0u);
    chrono_cp_async_wait0();
    __syncthreads();

    for (unsigned int kt = 0u; kt < num_k; ++kt) {
        const unsigned int cur = kt & 1u;
        const unsigned int nxt = cur ^ 1u;
        if (kt + 1u < num_k) stage_tile(nxt, (kt + 1u) << 5u);

        #pragma unroll
        for (unsigned int kh = 0u; kh < 2u; ++kh) {
            const unsigned int c_base = kh << 1u;
            unsigned int a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const unsigned int lr = wm + (unsigned int)mi * 16u + (lane & 15u);
                const unsigned int lc = c_base + (lane >> 4u);
                const unsigned int sc = lc ^ ((lr >> 1u) & 3u);
                chrono_ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                   chrono_smem_u32(&sA[cur][lr][sc << 3u]));
            }
            unsigned int b_reg[4][2];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const unsigned int ln = wn + (unsigned int)np * 16u + ((lane >> 4u) << 3u) + (lane & 7u);
                const unsigned int lc = c_base + ((lane >> 3u) & 1u);
                const unsigned int sc = lc ^ ((ln >> 1u) & 3u);
                chrono_ldmatrix_x4(b_reg[np * 2 + 0][0], b_reg[np * 2 + 0][1],
                                   b_reg[np * 2 + 1][0], b_reg[np * 2 + 1][1],
                                   chrono_smem_u32(&sB[cur][ln][sc << 3u]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    chrono_mma_m16n8k16_f16(
                        d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b_reg[ni][0], b_reg[ni][1]);
        }
        if (kt + 1u < num_k) {
            chrono_cp_async_wait0();
            __syncthreads();
        }
    }

    auto write_pair = [&](unsigned int gm, unsigned int gn0, float v0, float v1) {
        if (gm < M && gn0 + 1u < N) {
            const size_t idx0 = (size_t)gm * N + gn0;
            if (bias != nullptr) {
                if (epi == 4) {
                    const size_t b4 = (size_t)(gm % 192u) * N + gn0;
                    v0 += bias[b4]; v1 += bias[b4 + 1u];
                } else {
                    v0 += bias[gn0]; v1 += bias[gn0 + 1u];
                }
            }
            if (epi == 1) { v0 = exact_gelu(v0); v1 = exact_gelu(v1); }
            else if (epi == 2 && resid != nullptr) {
                f16x2 r = reinterpret_cast<const f16x2*>(resid)[idx0 >> 1u];
                v0 += f16x2_lo(r); v1 += f16x2_hi(r);
            } else if (epi == 3) { v0 = fmaxf(v0, 0.0f); v1 = fmaxf(v1, 0.0f); }
            reinterpret_cast<f16x2*>(Y)[idx0 >> 1u] = make_f16x2(v0, v1);
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const unsigned int gm0 = row0 + wm + (unsigned int)mi * 16u + grp;
        const unsigned int gm1 = gm0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const unsigned int gn0 = col0 + wn + (unsigned int)ni * 8u + t_in_g * 2u;
            write_pair(gm0, gn0, d[mi][ni][0], d[mi][ni][1]);
            write_pair(gm1, gn0, d[mi][ni][2], d[mi][ni][3]);
        }
    }
#elif CHRONO_CUDA && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
    __shared__ unsigned short sA[64][16];
    __shared__ unsigned short sB[64][16];
    const unsigned int warp_id = tid >> 5u;
    const unsigned int lane    = tid & 31u;
    const unsigned int wm      = (warp_id >> 1u) * 32u;
    const unsigned int wn      = (warp_id & 1u) * 32u;
    const unsigned int grp     = lane >> 2u;
    const unsigned int t_in_g  = lane & 3u;
    float d[2][4][4] = {{{0}}};
    const unsigned int l_k4  = (tid & 3u) << 2u;
    const unsigned int l_r32 = tid >> 2u;
    for (unsigned int k0 = 0u; k0 < K; k0 += 16u) {
        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int lm = l_r32 + p * 32u;
            const unsigned int gm = row0 + lm, gn = col0 + lm;
            #pragma unroll
            for (unsigned int t = 0u; t < 4u; ++t) {
                sA[lm][l_k4 + t] = (gm < M && k0 + l_k4 + t < K) ? A[(size_t)gm * K + k0 + l_k4 + t] : 0u;
                sB[lm][l_k4 + t] = (gn < N && k0 + l_k4 + t < K) ? B[(size_t)gn * K + k0 + l_k4 + t] : 0u;
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int ks = 0u; ks < 16u; ks += 8u) {
            const unsigned int kk = ks + t_in_g * 2u;
            unsigned int a_reg[2][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const unsigned int r0 = wm + (unsigned int)mi * 16u + grp;
                a_reg[mi][0] = *reinterpret_cast<const unsigned int*>(&sA[r0][kk]);
                a_reg[mi][1] = *reinterpret_cast<const unsigned int*>(&sA[r0 + 8u][kk]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sB[wn + (unsigned int)ni * 8u + grp][kk]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    chrono_mma_m16n8k8_f16_sm75(d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3], a_reg[mi][0], a_reg[mi][1], b0);
            }
        }
        __syncthreads();
    }
    for (int mi = 0; mi < 2; ++mi) {
        const unsigned int gm0 = row0 + wm + (unsigned int)mi * 16u + grp;
        const unsigned int gm1 = gm0 + 8u;
        for (int ni = 0; ni < 4; ++ni) {
            const unsigned int gn0 = col0 + wn + (unsigned int)ni * 8u + t_in_g * 2u;
            const unsigned int gms[2] = {gm0, gm1};
            for (int rr = 0; rr < 2; ++rr) {
                unsigned int gm = gms[rr];
                if (gm < M && gn0 + 1u < N) {
                    const size_t idx0 = (size_t)gm * N + gn0;
                    float v0 = d[mi][ni][rr * 2 + 0], v1 = d[mi][ni][rr * 2 + 1];
                    if (bias != nullptr) {
                        if (epi == 4) { const size_t b4 = (size_t)(gm % 192u) * N + gn0; v0 += bias[b4]; v1 += bias[b4 + 1u]; }
                        else { v0 += bias[gn0]; v1 += bias[gn0 + 1u]; }
                    }
                    if (epi == 1) { v0 = exact_gelu(v0); v1 = exact_gelu(v1); }
                    else if (epi == 2 && resid != nullptr) { f16x2 r = reinterpret_cast<const f16x2*>(resid)[idx0 >> 1u]; v0 += f16x2_lo(r); v1 += f16x2_hi(r); }
                    else if (epi == 3) { v0 = fmaxf(v0, 0.0f); v1 = fmaxf(v1, 0.0f); }
                    reinterpret_cast<f16x2*>(Y)[idx0 >> 1u] = make_f16x2(v0, v1);
                }
            }
        }
    }
#else
    // Generic / HIP fallback (unused on RDNA2; dispatches k_gemm_32x64x32_f16 / k_gemm_64x64x32_f16)
    (void)A; (void)B; (void)bias; (void)resid; (void)Y; (void)M; (void)N; (void)K; (void)epi; (void)row0; (void)col0; (void)tid;
#endif
}

extern "C" __global__ __launch_bounds__(128) void k_gemm_tc_64x64x32_splitk_f16(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    float* __restrict__ partial,
    unsigned int M, unsigned int N, unsigned int K, unsigned int split_k)
{
#if CHRONO_CUDA && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const unsigned int row0 = blockIdx.x * 64u;
    const unsigned int col0 = blockIdx.y * 64u;
    const unsigned int sk   = blockIdx.z;
    const unsigned int tid  = threadIdx.x;
    const unsigned int chunk = ((K / split_k) + 31u) & ~31u;
    const unsigned int k_start = sk * chunk;
    const unsigned int k_end = (k_start + chunk < K) ? (k_start + chunk) : K;

    __shared__ unsigned short sA[2][64][32];
    __shared__ unsigned short sB[2][64][32];

    const unsigned int warp_id = tid >> 5u;
    const unsigned int lane    = tid & 31u;
    const unsigned int wm      = (warp_id >> 1u) * 32u;
    const unsigned int wn      = (warp_id & 1u) * 32u;
    const unsigned int grp     = lane >> 2u;
    const unsigned int t_in_g  = lane & 3u;

    float d[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int c = 0; c < 4; ++c) d[mi][ni][c] = 0.0f;

    const unsigned int l_c   = tid & 3u;
    const unsigned int l_r32 = tid >> 2u;

    auto stage_tile = [&](unsigned int buf, unsigned int k0) {
        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int lm = l_r32 + p * 32u;
            const unsigned int gm = row0 + lm;
            const unsigned int gk = k0 + (l_c << 3u);
            const unsigned int sc = l_c ^ ((lm >> 1u) & 3u);
            const unsigned int nb_a = (gm < M && gk < k_end) ? ((gk + 8u <= k_end) ? 16u : ((k_end - gk) * 2u)) : 0u;
            const unsigned short* src_a = (nb_a > 0u) ? (A + (size_t)gm * K + gk) : A;
            chrono_cp_async_cg_16(chrono_smem_u32(&sA[buf][lm][sc << 3u]), src_a, nb_a);

            const unsigned int gn = col0 + lm;
            const unsigned int nb_b = (gn < N && gk < k_end) ? ((gk + 8u <= k_end) ? 16u : ((k_end - gk) * 2u)) : 0u;
            const unsigned short* src_b = (nb_b > 0u) ? (B + (size_t)gn * K + gk) : B;
            chrono_cp_async_cg_16(chrono_smem_u32(&sB[buf][lm][sc << 3u]), src_b, nb_b);
        }
        chrono_cp_async_commit();
    };

    const unsigned int num_k = (k_end > k_start) ? ((k_end - k_start + 31u) >> 5u) : 0u;
    if (num_k > 0u) {
        stage_tile(0u, k_start);
        chrono_cp_async_wait0();
        __syncthreads();
        for (unsigned int kt = 0u; kt < num_k; ++kt) {
            const unsigned int cur = kt & 1u;
            const unsigned int nxt = cur ^ 1u;
            if (kt + 1u < num_k) stage_tile(nxt, k_start + ((kt + 1u) << 5u));
            #pragma unroll
            for (unsigned int kh = 0u; kh < 2u; ++kh) {
                const unsigned int c_base = kh << 1u;
                unsigned int a_reg[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const unsigned int lr = wm + (unsigned int)mi * 16u + (lane & 15u);
                    const unsigned int lc = c_base + (lane >> 4u);
                    const unsigned int sc = lc ^ ((lr >> 1u) & 3u);
                    chrono_ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                       chrono_smem_u32(&sA[cur][lr][sc << 3u]));
                }
                unsigned int b_reg[4][2];
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const unsigned int ln = wn + (unsigned int)np * 16u + ((lane >> 4u) << 3u) + (lane & 7u);
                    const unsigned int lc = c_base + ((lane >> 3u) & 1u);
                    const unsigned int sc = lc ^ ((ln >> 1u) & 3u);
                    chrono_ldmatrix_x4(b_reg[np * 2 + 0][0], b_reg[np * 2 + 0][1],
                                       b_reg[np * 2 + 1][0], b_reg[np * 2 + 1][1],
                                       chrono_smem_u32(&sB[cur][ln][sc << 3u]));
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                        chrono_mma_m16n8k16_f16(
                            d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3],
                            a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                            b_reg[ni][0], b_reg[ni][1]);
            }
            if (kt + 1u < num_k) {
                chrono_cp_async_wait0();
                __syncthreads();
            }
        }
    }
    float* out_p = partial + (size_t)sk * (size_t)M * (size_t)N;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const unsigned int gm0 = row0 + wm + (unsigned int)mi * 16u + grp;
        const unsigned int gm1 = gm0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const unsigned int gn0 = col0 + wn + (unsigned int)ni * 8u + t_in_g * 2u;
            if (gm0 < M && gn0 + 1u < N)
                *reinterpret_cast<float2*>(&out_p[(size_t)gm0 * N + gn0]) = make_float2(d[mi][ni][0], d[mi][ni][1]);
            if (gm1 < M && gn0 + 1u < N)
                *reinterpret_cast<float2*>(&out_p[(size_t)gm1 * N + gn0]) = make_float2(d[mi][ni][2], d[mi][ni][3]);
        }
    }
#else
    (void)A; (void)B; (void)partial; (void)M; (void)N; (void)K; (void)split_k;
#endif
}

// ----------------------------------------------------------------------------
// 3c. Fused Split-K Reduce + Bias + Residual + Wave32 LayerNorm (0 extra HBM read!)
//     Replaces k_splitk_reduce_epi_f16 + next k_layernorm_f16_w32 -> saves 12 launches + 12 HBM passes!
//     Grid: (M, 1, 1), Block: (32, 1, 1) -> D <= 768, D % 64 == 0!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void k_splitk_reduce_res_ln_w32_f16(
    const float* __restrict__ partial,
    const float* __restrict__ bias,
    const unsigned short* __restrict__ resid,
    const float* __restrict__ ln_gamma,
    const float* __restrict__ ln_beta,
    unsigned short* __restrict__ Y_res,
    unsigned short* __restrict__ Y_ln,
    unsigned int M, unsigned int D, unsigned int split_k, float eps)
{
    const unsigned int row = blockIdx.x;
    const unsigned int lane = threadIdx.x; // 0..31
    const unsigned int D2 = D >> 1u;
    const size_t stride = (size_t)M * (size_t)D;
    const size_t row_off = (size_t)row * (size_t)D;
    const f16x2* res2 = reinterpret_cast<const f16x2*>(resid) + (size_t)row * D2;
    f16x2* yres2 = reinterpret_cast<f16x2*>(Y_res) + (size_t)row * D2;
    f16x2* yln2  = reinterpret_cast<f16x2*>(Y_ln)  + (size_t)row * D2;

    float v_lo[12], v_hi[12];
    float s1 = 0.0f, s2 = 0.0f;
    const int n_iter = (int)(D2 >> 5u); // 6 for D=384, 12 for D=768
    #pragma unroll
    for (int r = 0; r < 12; ++r) {
        if (r < n_iter) {
            const unsigned int i2 = lane + (unsigned int)(r * 32);
            const unsigned int col = i2 << 1u;
            float a = (bias != nullptr) ? bias[col + 0u] : 0.0f;
            float b = (bias != nullptr) ? bias[col + 1u] : 0.0f;
            for (unsigned int sk = 0u; sk < split_k; ++sk) {
                const float2 p = *reinterpret_cast<const float2*>(&partial[(size_t)sk * stride + row_off + col]);
                a += p.x;
                b += p.y;
            }
            if (resid != nullptr) {
                const f16x2 rv = res2[i2];
                a += f16x2_lo(rv);
                b += f16x2_hi(rv);
            }
            // Write FP16 residual output & keep exact FP16-rounded values for bit-exact LayerNorm parity!
            const f16x2 y_f16 = make_f16x2(a, b);
            yres2[i2] = y_f16;
            const float ha = f16x2_lo(y_f16);
            const float hb = f16x2_hi(y_f16);
            v_lo[r] = ha;
            v_hi[r] = hb;
            s1 += ha + hb;
            s2 += ha * ha + hb * hb;
        }
    }
    const float mean = wave32_sum(s1) / (float)D;
    const float var = fmaxf(wave32_sum(s2) / (float)D - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + eps);
    #pragma unroll
    for (int r = 0; r < 12; ++r) {
        if (r < n_iter) {
            const unsigned int i2 = lane + (unsigned int)(r * 32);
            const unsigned int i = i2 << 1u;
            float oa = (v_lo[r] - mean) * inv_std * ln_gamma[i + 0u] + ln_beta[i + 0u];
            float ob = (v_hi[r] - mean) * inv_std * ln_gamma[i + 1u] + ln_beta[i + 1u];
            yln2[i2] = make_f16x2(oa, ob);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Wave32 Single-Read Vectorized f16x2 LayerNorm (ZERO second read of X!)
//    k_layernorm_f16_w32: 1 Wave32 (32 thr, ZERO __syncthreads(), ZERO LDS) for D=384/768!
//    k_layernorm_f16:     4 Wave32s (128 thr) fallback for any even D <= 1024.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void k_layernorm_f16_w32(
    const unsigned short* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    unsigned short* __restrict__ Y,
    unsigned int D, float eps)
{
    const unsigned int row = blockIdx.x;
    const unsigned int lane = threadIdx.x; // 0..31
    const unsigned int D2 = D >> 1u;
    const f16x2* x2 = reinterpret_cast<const f16x2*>(X) + (size_t)row * D2;
    f16x2* y2 = reinterpret_cast<f16x2*>(Y) + (size_t)row * D2;

    float v_lo[12], v_hi[12];
    float s1 = 0.0f, s2 = 0.0f;
    const int n_iter = (int)(D2 >> 5u); // 6 for D=384, 12 for D=768
    #pragma unroll
    for (int r = 0; r < 12; ++r) {
        if (r < n_iter) {
            const unsigned int i2 = lane + (unsigned int)(r * 32);
            f16x2 p = x2[i2];
            float a = f16x2_lo(p);
            float b = f16x2_hi(p);
            v_lo[r] = a;
            v_hi[r] = b;
            s1 += a + b;
            s2 += a * a + b * b;
        }
    }
    const float mean = wave32_sum(s1) / (float)D;
    const float var = fmaxf(wave32_sum(s2) / (float)D - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + eps);
    #pragma unroll
    for (int r = 0; r < 12; ++r) {
        if (r < n_iter) {
            const unsigned int i2 = lane + (unsigned int)(r * 32);
            const unsigned int i = i2 << 1u;
            float oa = (v_lo[r] - mean) * inv_std * gamma[i + 0u] + beta[i + 0u];
            float ob = (v_hi[r] - mean) * inv_std * gamma[i + 1u] + beta[i + 1u];
            y2[i2] = make_f16x2(oa, ob);
        }
    }
}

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
            float a = f16x2_lo(p);
            float b = f16x2_hi(p);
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
            y2[i2] = make_f16x2(oa, ob);
        }
    }
}

// ----------------------------------------------------------------------------
// 5a. Zero-Barrier Single-Wave32 Flash-SDPA for dh=32 (ViTPose-Small D=384!)
//     Grid: (H=12, 192/4 = 48, B) = 576 blocks, Block: (32, 1, 1) = 1 Wave32!
//     - 0 __syncthreads(), 0 LDS softmax reductions, 128-bit f16x2_4 K-loads!
//     - ~56 VGPRs vs 111 VGPRs -> 2x occupancy & ~2.5x lower latency on RX 6800S & RTX 4090!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void k_flash_sdpa_192_dh32_w32(
    const unsigned short* __restrict__ QKV,
    unsigned short* __restrict__ Out,
    unsigned int D, float scale)
{
    const unsigned int h = blockIdx.x;
    const unsigned int q0 = blockIdx.y * 4u;
    const unsigned int b_idx = blockIdx.z;
    const unsigned int lane = threadIdx.x; // 0..31
    const unsigned int stride2 = (3u * D) >> 1u;
    const unsigned int D2 = D >> 1u;
    const unsigned int h_off2 = h * 16u; // dh=32 -> dh2=16

    const f16x2* qkv2 = reinterpret_cast<const f16x2*>(QKV) + (size_t)b_idx * 192u * stride2;

    __shared__ f16x2 sQ[4][17];
    __shared__ float sP[4][192];

    // Coalesced Q load across all 32 lanes (2 rows per half-wave)
    const unsigned int qg = lane >> 4u; // 0 or 1
    const unsigned int d2 = lane & 15u; // 0..15
    sQ[qg + 0u][d2] = qkv2[(size_t)(q0 + qg + 0u) * stride2 + h_off2 + d2];
    sQ[qg + 2u][d2] = qkv2[(size_t)(q0 + qg + 2u) * stride2 + h_off2 + d2];
    WAVE_SYNC32();

    // Q @ K^T: 6 keys per lane (32 * 6 = 192), 128-bit f16x2_4 K loads!
    float sc[4][6];
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        const unsigned int ki = lane + (unsigned int)(r * 32);
        const f16x2* k_ptr = qkv2 + (size_t)ki * stride2 + D2 + h_off2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (unsigned int g4 = 0u; g4 < 4u; ++g4) {
            const f16x2_4 kv4 = *reinterpret_cast<const f16x2_4*>(k_ptr + g4 * 4u);
            const unsigned int j0 = g4 * 4u;
            a0 = fdot2_f16(sQ[0][j0 + 0u], kv4.v0, a0); a1 = fdot2_f16(sQ[1][j0 + 0u], kv4.v0, a1);
            a2 = fdot2_f16(sQ[2][j0 + 0u], kv4.v0, a2); a3 = fdot2_f16(sQ[3][j0 + 0u], kv4.v0, a3);
            a0 = fdot2_f16(sQ[0][j0 + 1u], kv4.v1, a0); a1 = fdot2_f16(sQ[1][j0 + 1u], kv4.v1, a1);
            a2 = fdot2_f16(sQ[2][j0 + 1u], kv4.v1, a2); a3 = fdot2_f16(sQ[3][j0 + 1u], kv4.v1, a3);
            a0 = fdot2_f16(sQ[0][j0 + 2u], kv4.v2, a0); a1 = fdot2_f16(sQ[1][j0 + 2u], kv4.v2, a1);
            a2 = fdot2_f16(sQ[2][j0 + 2u], kv4.v2, a2); a3 = fdot2_f16(sQ[3][j0 + 2u], kv4.v2, a3);
            a0 = fdot2_f16(sQ[0][j0 + 3u], kv4.v3, a0); a1 = fdot2_f16(sQ[1][j0 + 3u], kv4.v3, a1);
            a2 = fdot2_f16(sQ[2][j0 + 3u], kv4.v3, a2); a3 = fdot2_f16(sQ[3][j0 + 3u], kv4.v3, a3);
        }
        sc[0][r] = a0 * scale; sc[1][r] = a1 * scale; sc[2][r] = a2 * scale; sc[3][r] = a3 * scale;
    }

    // Pure warp-shuffle FP32 Softmax (ZERO LDS reductions, ZERO __syncthreads()!)
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float lm = fmaxf(fmaxf(sc[q][0], sc[q][1]), fmaxf(fmaxf(sc[q][2], sc[q][3]), fmaxf(sc[q][4], sc[q][5])));
        float gm = wave32_max(lm);
        float p0 = expf(sc[q][0] - gm), p1 = expf(sc[q][1] - gm);
        float p2 = expf(sc[q][2] - gm), p3 = expf(sc[q][3] - gm);
        float p4 = expf(sc[q][4] - gm), p5 = expf(sc[q][5] - gm);
        float inv = 1.0f / (wave32_sum(p0 + p1 + p2 + p3 + p4 + p5) + 1e-12f);
        sP[q][lane +   0u] = p0 * inv; sP[q][lane +  32u] = p1 * inv;
        sP[q][lane +  64u] = p2 * inv; sP[q][lane +  96u] = p3 * inv;
        sP[q][lane + 128u] = p4 * inv; sP[q][lane + 160u] = p5 * inv;
    }
    WAVE_SYNC32();

    // P @ V: all 32 lanes active (half-wave 0 -> q0,q1; half-wave 1 -> q2,q3)
    const unsigned int qa = qg * 2u, qb = qa + 1u;
    float oa0 = 0.0f, oa1 = 0.0f, ob0 = 0.0f, ob1 = 0.0f;
    const f16x2* v_base = qkv2 + 2u * D2 + h_off2 + d2;
    #pragma unroll 8
    for (unsigned int ki = 0u; ki < 192u; ++ki) {
        const f16x2 vv = v_base[(size_t)ki * stride2];
        const float v0 = f16x2_lo(vv), v1 = f16x2_hi(vv);
        const float pa = sP[qa][ki], pb = sP[qb][ki];
        oa0 = __fmaf_rn(pa, v0, oa0); oa1 = __fmaf_rn(pa, v1, oa1);
        ob0 = __fmaf_rn(pb, v0, ob0); ob1 = __fmaf_rn(pb, v1, ob1);
    }
    f16x2* out2 = reinterpret_cast<f16x2*>(Out) + (size_t)b_idx * 192u * D2 + h_off2;
    out2[(size_t)(q0 + qa) * D2 + d2] = make_f16x2(oa0, oa1);
    out2[(size_t)(q0 + qb) * D2 + d2] = make_f16x2(ob0, ob1);
}

// ----------------------------------------------------------------------------
// 5. Batched-Barrier Coalesced 8-Query-Per-Block Wave32 Flash-SDPA (L=192, H=12, dh=32 or 64!)
//    Grid: (H=12, 192/8 = 24, B), Block: (64, 1, 1) = 2 Wave32s!
//    - Hybrid K path: direct L1 K load on dh=32 (Small) & coalesced LDS sK staging on dh=64 (Base, 1.45x!)
//    - Batched FP32 softmax across all 8 queries: ONLY 3 __syncthreads() total (vs 24!)
//    - Full-64-thread vectorized f16x2 P @ V (ZERO idle threads on dh=32 or dh=64!)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64) void k_flash_sdpa_192_f16(
    const unsigned short* __restrict__ QKV,
    unsigned short* __restrict__ Out,
    unsigned int D, unsigned int dh, float scale)
{
    const unsigned int h = blockIdx.x;
    const unsigned int q0 = blockIdx.y * 8u;
    const unsigned int b_idx = blockIdx.z;
    const unsigned int tid = threadIdx.x;    // 0..63
    const unsigned int wid = tid >> 5u;
    const unsigned int lane = tid & 31u;
    const unsigned int stride2 = (3u * D) >> 1u;
    const unsigned int D2 = D >> 1u;
    const unsigned int h_off2 = (h * dh) >> 1u;
    const unsigned int dh2 = dh >> 1u;       // 16 (Small) or 32 (Base)

    const f16x2* qkv2 = reinterpret_cast<const f16x2*>(QKV) + (size_t)b_idx * 192u * stride2;

    __shared__ f16x2 sQ[8][33];
    __shared__ union {
        f16x2 sK[64][33];
        float sP[8][192];
    } smem;
    __shared__ float sMax[8][2];
    __shared__ float sSum[8][2];

    // Coalesced Q load across all 64 threads
    if (dh2 == 16u) {
        const unsigned int qg = tid >> 4u; // 0..3
        const unsigned int d2 = tid & 15u;
        sQ[qg + 0u][d2] = qkv2[(size_t)(q0 + qg + 0u) * stride2 + h_off2 + d2];
        sQ[qg + 4u][d2] = qkv2[(size_t)(q0 + qg + 4u) * stride2 + h_off2 + d2];
    } else {
        const unsigned int qg = tid >> 5u; // 0..1
        const unsigned int d2 = tid & 31u;
        #pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
            sQ[r * 2u + qg][d2] = qkv2[(size_t)(q0 + r * 2u + qg) * stride2 + h_off2 + d2];
        }
    }
    __syncthreads();

    // Q @ K^T: direct 128-bit f16x2_4 L1 K load for dh2==16 (Small), coalesced LDS sK staging for dh2==32 (Base)
    float sc[8][3];
    if (dh2 == 16u) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const unsigned int ki = tid + (unsigned int)(r * 64);
            const f16x2* k_ptr = qkv2 + (size_t)ki * stride2 + D2 + h_off2;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            #pragma unroll 4
            for (unsigned int g4 = 0u; g4 < 4u; ++g4) {
                const f16x2_4 kv4 = *reinterpret_cast<const f16x2_4*>(k_ptr + g4 * 4u);
                const unsigned int j0 = g4 * 4u;
                const f16x2 kvs[4] = {kv4.v0, kv4.v1, kv4.v2, kv4.v3};
                #pragma unroll
                for (unsigned int u = 0u; u < 4u; ++u) {
                    const f16x2 kv = kvs[u];
                    const unsigned int j = j0 + u;
                    a0 = fdot2_f16(sQ[0][j], kv, a0); a1 = fdot2_f16(sQ[1][j], kv, a1);
                    a2 = fdot2_f16(sQ[2][j], kv, a2); a3 = fdot2_f16(sQ[3][j], kv, a3);
                    a4 = fdot2_f16(sQ[4][j], kv, a4); a5 = fdot2_f16(sQ[5][j], kv, a5);
                    a6 = fdot2_f16(sQ[6][j], kv, a6); a7 = fdot2_f16(sQ[7][j], kv, a7);
                }
            }
            sc[0][r] = a0 * scale; sc[1][r] = a1 * scale; sc[2][r] = a2 * scale; sc[3][r] = a3 * scale;
            sc[4][r] = a4 * scale; sc[5][r] = a5 * scale; sc[6][r] = a6 * scale; sc[7][r] = a7 * scale;
        }
    } else {
        const unsigned int kg = tid >> 5u; // 0..1
        const unsigned int d2 = tid & 31u;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const unsigned int kbase = (unsigned int)(r * 64);
            #pragma unroll 8
            for (unsigned int s = 0u; s < 32u; ++s) {
                const unsigned int kl = s * 2u + kg;
                smem.sK[kl][d2] = qkv2[(size_t)(kbase + kl) * stride2 + D2 + h_off2 + d2];
            }
            __syncthreads();

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            #pragma unroll 4
            for (unsigned int j = 0u; j < dh2; ++j) {
                const f16x2 kv = smem.sK[tid][j];
                a0 = fdot2_f16(sQ[0][j], kv, a0); a1 = fdot2_f16(sQ[1][j], kv, a1);
                a2 = fdot2_f16(sQ[2][j], kv, a2); a3 = fdot2_f16(sQ[3][j], kv, a3);
                a4 = fdot2_f16(sQ[4][j], kv, a4); a5 = fdot2_f16(sQ[5][j], kv, a5);
                a6 = fdot2_f16(sQ[6][j], kv, a6); a7 = fdot2_f16(sQ[7][j], kv, a7);
            }
            sc[0][r] = a0 * scale; sc[1][r] = a1 * scale; sc[2][r] = a2 * scale; sc[3][r] = a3 * scale;
            sc[4][r] = a4 * scale; sc[5][r] = a5 * scale; sc[6][r] = a6 * scale; sc[7][r] = a7 * scale;
            LDS_BARRIER();
        }
    }

    // Batched exact FP32 Softmax in-place on sc[8][3]: ONLY 3 __syncthreads() total (eliminates 24 VGPR e0/e1/e2!)
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        float lm = wave32_max(fmaxf(sc[q][0], fmaxf(sc[q][1], sc[q][2])));
        if (lane == 0u) sMax[q][wid] = lm;
    }
    __syncthreads();

    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        float gm = fmaxf(sMax[q][0], sMax[q][1]);
        float p0 = expf(sc[q][0] - gm);
        float p1 = expf(sc[q][1] - gm);
        float p2 = expf(sc[q][2] - gm);
        sc[q][0] = p0;
        sc[q][1] = p1;
        sc[q][2] = p2;
        float ls = wave32_sum(p0 + p1 + p2);
        if (lane == 0u) sSum[q][wid] = ls;
    }
    __syncthreads();

    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        float inv = 1.0f / (sSum[q][0] + sSum[q][1] + 1e-12f);
        smem.sP[q][tid]        = sc[q][0] * inv;
        smem.sP[q][tid + 64u]  = sc[q][1] * inv;
        smem.sP[q][tid + 128u] = sc[q][2] * inv;
    }
    __syncthreads();

    // Full-64-thread vectorized f16x2 P @ V (ZERO idle threads on dh=32 or dh=64!)
    f16x2* out2 = reinterpret_cast<f16x2*>(Out) + (size_t)b_idx * 192u * D2 + h_off2;
    if (dh2 == 16u) {
        const unsigned int g = tid >> 4u;  // 0..3 -> 2 queries per group
        const unsigned int d2 = tid & 15u;
        const unsigned int qa = g * 2u, qb = qa + 1u;
        float oa0 = 0.0f, oa1 = 0.0f, ob0 = 0.0f, ob1 = 0.0f;
        const f16x2* v_base = qkv2 + 2u * D2 + h_off2 + d2;
        #pragma unroll 8
        for (unsigned int ki = 0u; ki < 192u; ++ki) {
            const f16x2 vv = v_base[(size_t)ki * stride2];
            const float v0 = f16x2_lo(vv), v1 = f16x2_hi(vv);
            const float pa = smem.sP[qa][ki], pb = smem.sP[qb][ki];
            oa0 = __fmaf_rn(pa, v0, oa0); oa1 = __fmaf_rn(pa, v1, oa1);
            ob0 = __fmaf_rn(pb, v0, ob0); ob1 = __fmaf_rn(pb, v1, ob1);
        }
        out2[(size_t)(q0 + qa) * D2 + d2] = make_f16x2(oa0, oa1);
        out2[(size_t)(q0 + qb) * D2 + d2] = make_f16x2(ob0, ob1);
    } else {
        const unsigned int g = tid >> 5u;  // 0..1 -> 4 queries per group
        const unsigned int d2 = tid & 31u;
        const unsigned int qb0 = g * 4u;
        float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
        float o20 = 0.0f, o21 = 0.0f, o30 = 0.0f, o31 = 0.0f;
        const f16x2* v_base = qkv2 + 2u * D2 + h_off2 + d2;
        #pragma unroll 8
        for (unsigned int ki = 0u; ki < 192u; ++ki) {
            const f16x2 vv = v_base[(size_t)ki * stride2];
            const float v0 = f16x2_lo(vv), v1 = f16x2_hi(vv);
            const float p0 = smem.sP[qb0 + 0u][ki], p1 = smem.sP[qb0 + 1u][ki];
            const float p2 = smem.sP[qb0 + 2u][ki], p3 = smem.sP[qb0 + 3u][ki];
            o00 = __fmaf_rn(p0, v0, o00); o01 = __fmaf_rn(p0, v1, o01);
            o10 = __fmaf_rn(p1, v0, o10); o11 = __fmaf_rn(p1, v1, o11);
            o20 = __fmaf_rn(p2, v0, o20); o21 = __fmaf_rn(p2, v1, o21);
            o30 = __fmaf_rn(p3, v0, o30); o31 = __fmaf_rn(p3, v1, o31);
        }
        out2[(size_t)(q0 + qb0 + 0u) * D2 + d2] = make_f16x2(o00, o01);
        out2[(size_t)(q0 + qb0 + 1u) * D2 + d2] = make_f16x2(o10, o11);
        out2[(size_t)(q0 + qb0 + 2u) * D2 + d2] = make_f16x2(o20, o21);
        out2[(size_t)(q0 + qb0 + 3u) * D2 + d2] = make_f16x2(o30, o31);
    }
}

// ----------------------------------------------------------------------------
// 6a. Phase-Direct Zero-Buffer Fused Deconv4x4(stride=2, pad=1) + BN Bias + ReLU!
//     Eliminates d_col1 (3.15 MB), d_col2 (6.29 MB), 16 MB/frame VRAM traffic,
//     and both k_deconv_gather_relu_f16 launches! Uses Tensor Core mma.sync on CUDA sm_80+
//     and v_dot2c_f32_f16 on AMD RDNA2/3/4!
//     W_ph: [4, C_out=256, 4*C_in] FP16 (C_in must be multiple of 32: 384 or 256!)
//     Grid: (ceil(B*H_in*W_in / 64), C_out / 64, 4), Block: (128, 1, 1) [CUDA] or (16, 16, 1) [RDNA2]!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void k_deconv4x4_s2_direct_f16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W_ph,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int B, unsigned int H_in, unsigned int W_in, unsigned int C_in, unsigned int C_out)
{
    const unsigned int ph = blockIdx.z; // 0..3 -> py = ph>>1, px = ph&1
    const unsigned int py = ph >> 1u;
    const unsigned int px = ph & 1u;
    const int dy0 = py ? 0 : -1;
    const int dy1 = py ? 1 : 0;
    const int dx0 = px ? 0 : -1;
    const int dx1 = px ? 1 : 0;
    const unsigned int HW_in = H_in * W_in;
    const unsigned int M = B * HW_in;
    const unsigned int K = 4u * C_in;
    const unsigned int row0 = blockIdx.x * 64u;
    const unsigned int col0 = blockIdx.y * 64u;
    const unsigned short* Wp = W_ph + (size_t)ph * (size_t)C_out * (size_t)K;

#if CHRONO_CUDA && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 256 threads = 8 warps (4 M-warps x 2 N-warps -> 16x32 per warp, 2-stage XOR-swizzled SMEM + mma.sync!)
    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x; // 0..255
    __shared__ unsigned short sA[2][64][32];
    __shared__ unsigned short sB[2][64][32];

    const unsigned int warp_id = tid >> 5u;
    const unsigned int lane    = tid & 31u;
    const unsigned int wm      = (warp_id >> 1u) * 16u; // 4 M-warps (0, 16, 32, 48)
    const unsigned int wn      = (warp_id & 1u) * 32u;  // 2 N-warps (0, 32)
    const unsigned int grp     = lane >> 2u;
    const unsigned int t_in_g  = lane & 3u;

    float d[4][4] = {{0}};
    const unsigned int l_c   = tid & 3u;  // 0..3 (8 FP16 = 16 B)
    const unsigned int l_r64 = tid >> 2u; // 0..63
    const unsigned int gm_ld = row0 + l_r64;
    const unsigned int b_ld  = gm_ld / HW_in;
    const unsigned int rem_l = gm_ld - b_ld * HW_in;
    const unsigned int by_ld = rem_l / W_in;
    const unsigned int bx_ld = rem_l - by_ld * W_in;
    const unsigned int sc_ld = l_c ^ ((l_r64 >> 1u) & 3u);

    auto stage_tile = [&](unsigned int buf, unsigned int k0) {
        const unsigned int tap = k0 / C_in; // uniform across CTA because C_in % 32 == 0!
        const unsigned int c_off = (k0 - tap * C_in) + (l_c << 3u);
        const int iy = (int)by_ld + ((tap >= 2u) ? dy1 : dy0);
        const int ix = (int)bx_ld + ((tap & 1u) ? dx1 : dx0);
        const unsigned int nb_a = (gm_ld < M && iy >= 0 && iy < (int)H_in && ix >= 0 && ix < (int)W_in) ? 16u : 0u;
        const unsigned short* src_a = (nb_a > 0u)
            ? (X + ((size_t)b_ld * HW_in + (size_t)iy * W_in + (size_t)ix) * C_in + c_off)
            : X;
        chrono_cp_async_cg_16(chrono_smem_u32(&sA[buf][l_r64][sc_ld << 3u]), src_a, nb_a);

        const unsigned int gn = col0 + l_r64;
        const unsigned int gk = k0 + (l_c << 3u);
        const unsigned int nb_b = (gn < C_out && gk < K) ? 16u : 0u;
        const unsigned short* src_b = (nb_b > 0u) ? (Wp + (size_t)gn * K + gk) : Wp;
        chrono_cp_async_cg_16(chrono_smem_u32(&sB[buf][l_r64][sc_ld << 3u]), src_b, nb_b);
        chrono_cp_async_commit();
    };

    const unsigned int num_k = K >> 5u;
    stage_tile(0u, 0u);
    chrono_cp_async_wait0();
    __syncthreads();

    for (unsigned int kt = 0u; kt < num_k; ++kt) {
        const unsigned int cur = kt & 1u;
        const unsigned int nxt = cur ^ 1u;
        if (kt + 1u < num_k) stage_tile(nxt, (kt + 1u) << 5u);
        #pragma unroll
        for (unsigned int kh = 0u; kh < 2u; ++kh) {
            const unsigned int c_base = kh << 1u;
            unsigned int a0, a1, a2, a3;
            const unsigned int lr = wm + (lane & 15u);
            const unsigned int lc = c_base + (lane >> 4u);
            const unsigned int sc = lc ^ ((lr >> 1u) & 3u);
            chrono_ldmatrix_x4(a0, a1, a2, a3, chrono_smem_u32(&sA[cur][lr][sc << 3u]));

            unsigned int b_reg[4][2];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const unsigned int ln = wn + (unsigned int)np * 16u + ((lane >> 4u) << 3u) + (lane & 7u);
                const unsigned int lcb = c_base + ((lane >> 3u) & 1u);
                const unsigned int scb = lcb ^ ((ln >> 1u) & 3u);
                chrono_ldmatrix_x4(b_reg[np * 2 + 0][0], b_reg[np * 2 + 0][1],
                                   b_reg[np * 2 + 1][0], b_reg[np * 2 + 1][1],
                                   chrono_smem_u32(&sB[cur][ln][scb << 3u]));
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                chrono_mma_m16n8k16_f16(d[ni][0], d[ni][1], d[ni][2], d[ni][3], a0, a1, a2, a3, b_reg[ni][0], b_reg[ni][1]);
        }
        if (kt + 1u < num_k) {
            chrono_cp_async_wait0();
            __syncthreads();
        }
    }

    const unsigned int H_out = H_in * 2u, W_out = W_in * 2u;
    const unsigned int gms[2] = {row0 + wm + grp, row0 + wm + grp + 8u};
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const unsigned int gm = gms[rr];
        if (gm < M) {
            const unsigned int b = gm / HW_in;
            const unsigned int rem = gm - b * HW_in;
            const unsigned int by = rem / W_in;
            const unsigned int bx = rem - by * W_in;
            const size_t y_row = ((size_t)b * (size_t)(H_out * W_out) + (size_t)(by * 2u + py) * W_out + (size_t)(bx * 2u + px)) * (C_out >> 1u);
            f16x2* Y2 = reinterpret_cast<f16x2*>(Y) + y_row;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const unsigned int gn0 = col0 + wn + (unsigned int)ni * 8u + t_in_g * 2u;
                if (gn0 + 1u < C_out) {
                    float v0 = fmaxf(d[ni][rr * 2 + 0] + bias[gn0 + 0u], 0.0f);
                    float v1 = fmaxf(d[ni][rr * 2 + 1] + bias[gn0 + 1u], 0.0f);
                    Y2[gn0 >> 1u] = make_f16x2(v0, v1);
                }
            }
        }
    }
#else
    // AMD RDNA2/3/4 + Generic CUDA (<sm_80): zero-div 64x64x32 v_dot2c_f32_f16 (low VGPR -> max occupancy!)
    const unsigned int tx = threadIdx.x; // 0..15
    const unsigned int ty = threadIdx.y; // 0..15
    const unsigned int tid = ty * 16u + tx;

    float acc[4][4] = {{0}};
    __shared__ f16x2 sA[16][68];
    __shared__ f16x2 sB[16][68];

    const unsigned int l_row = tid >> 2u;       // 0..63
    const unsigned int l_k4  = (tid & 3u) * 4u; // 0, 4, 8, 12 (in f16x2 units)
    const unsigned int C_in2 = C_in >> 1u;
    const unsigned int K2    = K >> 1u;
    const f16x2* X2  = reinterpret_cast<const f16x2*>(X);
    const f16x2* Wp2 = reinterpret_cast<const f16x2*>(Wp);
    const f16x2 z2 = f16x2_zero();

    const unsigned int gm_ld = row0 + l_row;
    const unsigned int b_ld  = gm_ld / HW_in;
    const unsigned int rem_l = gm_ld - b_ld * HW_in;
    const unsigned int by_ld = rem_l / W_in;
    const unsigned int bx_ld = rem_l - by_ld * W_in;
    const unsigned int gn_ld = col0 + l_row;

    // Precompute the 4 input pixel row pointers ONCE outside the K-loop (0 integer divisions in K-loop!)
    const f16x2* x_taps[4];
    #pragma unroll
    for (unsigned int tap = 0u; tap < 4u; ++tap) {
        const int iy = (int)by_ld + ((tap >= 2u) ? dy1 : dy0);
        const int ix = (int)bx_ld + ((tap & 1u) ? dx1 : dx0);
        if (gm_ld < M && iy >= 0 && iy < (int)H_in && ix >= 0 && ix < (int)W_in) {
            x_taps[tap] = &X2[((size_t)b_ld * HW_in + (size_t)iy * W_in + (size_t)ix) * C_in2 + l_k4];
        } else {
            x_taps[tap] = nullptr;
        }
    }
    const f16x2* wp_row = (gn_ld < C_out) ? (&Wp2[(size_t)gn_ld * K2 + l_k4]) : nullptr;

    for (unsigned int tap = 0u; tap < 4u; ++tap) {
        const f16x2* xp_t = x_taps[tap];
        const unsigned int k_tap_base = tap * C_in2;
        for (unsigned int c0 = 0u; c0 < C_in2; c0 += 16u) {
            const f16x2_4 va = (xp_t != nullptr) ? *reinterpret_cast<const f16x2_4*>(xp_t + c0) : f16x2_4{z2, z2, z2, z2};
            const f16x2_4 vb = (wp_row != nullptr) ? *reinterpret_cast<const f16x2_4*>(wp_row + k_tap_base + c0) : f16x2_4{z2, z2, z2, z2};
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
                        acc[i][j] = fdot2_f16(av[i], bv[j], acc[i][j]);
            }
            LDS_BARRIER();
        }
    }

    float bvec[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) bvec[j] = bias[col0 + tx * 4u + (unsigned int)j];
    const unsigned int H_out = H_in * 2u, W_out = W_in * 2u;
    const unsigned int C_out2 = C_out >> 1u;
    f16x2* Y2 = reinterpret_cast<f16x2*>(Y);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int gm = row0 + ty * 4u + (unsigned int)i;
        if (gm < M) {
            const unsigned int b = gm / HW_in;
            const unsigned int rem = gm - b * HW_in;
            const unsigned int by = rem / W_in;
            const unsigned int bx = rem - by * W_in;
            const size_t y_base = ((size_t)b * (size_t)(H_out * W_out) + (size_t)(by * 2u + py) * W_out + (size_t)(bx * 2u + px)) * C_out2 + ((col0 + tx * 4u) >> 1u);
            Y2[y_base + 0u] = make_f16x2(fmaxf(acc[i][0] + bvec[0], 0.0f), fmaxf(acc[i][1] + bvec[1], 0.0f));
            Y2[y_base + 1u] = make_f16x2(fmaxf(acc[i][2] + bvec[2], 0.0f), fmaxf(acc[i][3] + bvec[3], 0.0f));
        }
    }
#endif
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
    const unsigned short* Ch = Col + (size_t)b_idx * (size_t)(H_in * W_in) * (size_t)col_stride;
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
                    sum += f16_to_f32(Ch[idx]);
                }
            }
        }
    }
    Y[((size_t)b_idx * (size_t)(H_out * W_out) + (size_t)o_idx) * C_out + c] = f32_to_f16(fmaxf(sum, 0.0f));
}

// ----------------------------------------------------------------------------
// 7. Coalesced 17-Joint Tiled 1x1 Conv (256 -> 17) NHWC FP16 -> CHW FP32 Heatmaps [B, 17, 64, 48]!
//    Reads X ONCE with 16-byte coalesced f16x2_4 loads instead of 17x strided passes (4.6x-10.4x faster!)
//    Grid: (96, B, 1), Block: (64, 1, 1) -> 32 pixels x all 17 joints per block!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64) void k_conv1x1_256_to_17_chw_f32(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ HM)
{
    const unsigned int pix0 = blockIdx.x * 32u;
    const unsigned int b_idx = blockIdx.y;
    const unsigned int tid = threadIdx.x;   // 0..63
    const unsigned int wid = tid >> 5u;     // 0 or 1
    const unsigned int lane = tid & 31u;    // 0..31 (pixel within tile)

    __shared__ f16x2 sX[16][36];
    __shared__ f16x2 sW[16][20];

    const f16x2* X2 = reinterpret_cast<const f16x2*>(X) + ((size_t)b_idx * 3072u + (size_t)pix0) * 128u;
    const f16x2* W2 = reinterpret_cast<const f16x2*>(W);

    const unsigned int j_base = (wid == 0u) ? 0u : 9u;
    const unsigned int j_cnt  = (wid == 0u) ? 9u : 8u;
    float acc[9];
    #pragma unroll
    for (unsigned int jj = 0u; jj < 9u; ++jj) {
        acc[jj] = (jj < j_cnt) ? bias[j_base + jj] : 0.0f;
    }

    const unsigned int l_row = tid >> 1u;       // 0..31
    const unsigned int l_k8  = (tid & 1u) * 8u; // 0 or 8

    for (unsigned int k0 = 0u; k0 < 128u; k0 += 16u) {
        const unsigned int gk = k0 + l_k8;
        const f16x2_4 vx0 = *reinterpret_cast<const f16x2_4*>(&X2[(size_t)l_row * 128u + gk]);
        const f16x2_4 vx1 = *reinterpret_cast<const f16x2_4*>(&X2[(size_t)l_row * 128u + gk + 4u]);
        sX[l_k8 + 0u][l_row] = vx0.v0; sX[l_k8 + 1u][l_row] = vx0.v1;
        sX[l_k8 + 2u][l_row] = vx0.v2; sX[l_k8 + 3u][l_row] = vx0.v3;
        sX[l_k8 + 4u][l_row] = vx1.v0; sX[l_k8 + 5u][l_row] = vx1.v1;
        sX[l_k8 + 6u][l_row] = vx1.v2; sX[l_k8 + 7u][l_row] = vx1.v3;

        if (l_row < 17u) {
            const f16x2_4 vw0 = *reinterpret_cast<const f16x2_4*>(&W2[(size_t)l_row * 128u + gk]);
            const f16x2_4 vw1 = *reinterpret_cast<const f16x2_4*>(&W2[(size_t)l_row * 128u + gk + 4u]);
            sW[l_k8 + 0u][l_row] = vw0.v0; sW[l_k8 + 1u][l_row] = vw0.v1;
            sW[l_k8 + 2u][l_row] = vw0.v2; sW[l_k8 + 3u][l_row] = vw0.v3;
            sW[l_k8 + 4u][l_row] = vw1.v0; sW[l_k8 + 5u][l_row] = vw1.v1;
            sW[l_k8 + 6u][l_row] = vw1.v2; sW[l_k8 + 7u][l_row] = vw1.v3;
        }
        __syncthreads();

        #pragma unroll 8
        for (unsigned int kk = 0u; kk < 16u; ++kk) {
            const f16x2 xv = sX[kk][lane];
            if (wid == 0u) {
                #pragma unroll
                for (unsigned int jj = 0u; jj < 9u; ++jj) {
                    acc[jj] = fdot2_f16(xv, sW[kk][jj], acc[jj]);
                }
            } else {
                #pragma unroll
                for (unsigned int jj = 0u; jj < 8u; ++jj) {
                    acc[jj] = fdot2_f16(xv, sW[kk][9u + jj], acc[jj]);
                }
            }
        }
        LDS_BARRIER();
    }

    float* hm_b = HM + (size_t)b_idx * (17u * 3072u) + (size_t)pix0 + (size_t)lane;
    if (wid == 0u) {
        #pragma unroll
        for (unsigned int jj = 0u; jj < 9u; ++jj) {
            hm_b[(size_t)jj * 3072u] = acc[jj];
        }
    } else {
        #pragma unroll
        for (unsigned int jj = 0u; jj < 8u; ++jj) {
            hm_b[(size_t)(9u + jj) * 3072u] = acc[jj];
        }
    }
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

    const unsigned short* Xh = X + (size_t)b_idx * 192u * 768u;
    unsigned short* Yh = Y + (size_t)b_idx * 3072u * 768u;
    const size_t i00 = (size_t)(y0 * 12 + x0) * 768;
    const size_t i01 = (size_t)(y0 * 12 + x1) * 768;
    const size_t i10 = (size_t)(y1 * 12 + x0) * 768;
    const size_t i11 = (size_t)(y1 * 12 + x1) * 768;
    const size_t dst = (size_t)o_idx * 768;

    for (int c = threadIdx.x; c < 768; c += 256) {
        float v00 = fmaxf(f16_to_f32(Xh[i00 + c]), 0.0f);
        float v01 = fmaxf(f16_to_f32(Xh[i01 + c]), 0.0f);
        float v10 = fmaxf(f16_to_f32(Xh[i10 + c]), 0.0f);
        float v11 = fmaxf(f16_to_f32(Xh[i11 + c]), 0.0f);
        Yh[dst + c] = f32_to_f16(w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11);
    }
}

// ----------------------------------------------------------------------------
// 9. Coalesced 17-Joint Tiled SimpleDecoder 3x3 Conv (768 -> 17, pad=1) -> CHW FP32 [B, 17, 64, 48]
//    W layout: [17, 9, 768] FP16. Grid: (96, B, 1), Block: (64, 1, 1) -> 17x less X VRAM traffic!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64) void k_conv3x3_768_to_17_chw_f32(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ HM)
{
    const unsigned int pix0 = blockIdx.x * 32u;
    const unsigned int b_idx = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5u;
    const unsigned int lane = tid & 31u;

    __shared__ f16x2 sX[16][36];
    __shared__ f16x2 sW[16][20];

    const f16x2* X2 = reinterpret_cast<const f16x2*>(X) + (size_t)b_idx * 3072u * 384u;
    const f16x2* W2 = reinterpret_cast<const f16x2*>(W);
    const f16x2 z2 = f16x2_zero();

    const unsigned int j_base = (wid == 0u) ? 0u : 9u;
    const unsigned int j_cnt  = (wid == 0u) ? 9u : 8u;
    float acc[9];
    #pragma unroll
    for (unsigned int jj = 0u; jj < 9u; ++jj) {
        acc[jj] = (jj < j_cnt) ? bias[j_base + jj] : 0.0f;
    }

    const unsigned int l_row = tid >> 1u;       // 0..31
    const unsigned int l_k8  = (tid & 1u) * 8u; // 0 or 8
    const int l_pix = (int)(pix0 + l_row);
    const int l_oy = l_pix / 48;
    const int l_ox = l_pix - l_oy * 48;

    for (int ky = 0; ky < 3; ++ky) {
        const int iy = l_oy + ky - 1;
        for (int kx = 0; kx < 3; ++kx) {
            const int ix = l_ox + kx - 1;
            const bool valid_x = (iy >= 0 && iy < 64 && ix >= 0 && ix < 48);
            const size_t x_row_off = valid_x ? ((size_t)(iy * 48 + ix) * 384u) : 0u;
            const size_t tap_off = (size_t)(ky * 3 + kx) * 384u;

            for (unsigned int k0 = 0u; k0 < 384u; k0 += 16u) {
                const unsigned int gk = k0 + l_k8;
                f16x2_4 vx0 = {z2, z2, z2, z2}, vx1 = {z2, z2, z2, z2};
                if (valid_x) {
                    vx0 = *reinterpret_cast<const f16x2_4*>(&X2[x_row_off + gk]);
                    vx1 = *reinterpret_cast<const f16x2_4*>(&X2[x_row_off + gk + 4u]);
                }
                sX[l_k8 + 0u][l_row] = vx0.v0; sX[l_k8 + 1u][l_row] = vx0.v1;
                sX[l_k8 + 2u][l_row] = vx0.v2; sX[l_k8 + 3u][l_row] = vx0.v3;
                sX[l_k8 + 4u][l_row] = vx1.v0; sX[l_k8 + 5u][l_row] = vx1.v1;
                sX[l_k8 + 6u][l_row] = vx1.v2; sX[l_k8 + 7u][l_row] = vx1.v3;

                if (l_row < 17u) {
                    const size_t w_off = (size_t)l_row * (9u * 384u) + tap_off + gk;
                    const f16x2_4 vw0 = *reinterpret_cast<const f16x2_4*>(&W2[w_off]);
                    const f16x2_4 vw1 = *reinterpret_cast<const f16x2_4*>(&W2[w_off + 4u]);
                    sW[l_k8 + 0u][l_row] = vw0.v0; sW[l_k8 + 1u][l_row] = vw0.v1;
                    sW[l_k8 + 2u][l_row] = vw0.v2; sW[l_k8 + 3u][l_row] = vw0.v3;
                    sW[l_k8 + 4u][l_row] = vw1.v0; sW[l_k8 + 5u][l_row] = vw1.v1;
                    sW[l_k8 + 6u][l_row] = vw1.v2; sW[l_k8 + 7u][l_row] = vw1.v3;
                }
                __syncthreads();

                #pragma unroll 8
                for (unsigned int kk = 0u; kk < 16u; ++kk) {
                    const f16x2 xv = sX[kk][lane];
                    if (wid == 0u) {
                        #pragma unroll
                        for (unsigned int jj = 0u; jj < 9u; ++jj)
                            acc[jj] = fdot2_f16(xv, sW[kk][jj], acc[jj]);
                    } else {
                        #pragma unroll
                        for (unsigned int jj = 0u; jj < 8u; ++jj)
                            acc[jj] = fdot2_f16(xv, sW[kk][9u + jj], acc[jj]);
                    }
                }
                LDS_BARRIER();
            }
        }
    }

    float* hm_b = HM + (size_t)b_idx * (17u * 3072u) + (size_t)pix0 + (size_t)lane;
    if (wid == 0u) {
        #pragma unroll
        for (unsigned int jj = 0u; jj < 9u; ++jj) hm_b[(size_t)jj * 3072u] = acc[jj];
    } else {
        #pragma unroll
        for (unsigned int jj = 0u; jj < 8u; ++jj) hm_b[(size_t)(9u + jj) * 3072u] = acc[jj];
    }
}

// ----------------------------------------------------------------------------
// 10. Fused GPU Top-3 Sub-Pixel Heatmap Peak Extractor (816-byte pinned D2H, halved 12 KB LDS!)
//     Grid: (17, B, 1), Block: (64, 1, 1).
//     Outputs peaks[B, 17, 3, 4] = (u_rgb, v_rgb, conf, sharp); peaks[b, j, k, 2] < 0 if invalid.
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
    __shared__ float sWMax[2];
    __shared__ int   sWIdx[2];

    const float* src = HM + ((size_t)b_idx * 17u + (size_t)j) * 3072u;
    const float* minv_b = minv6 + (size_t)b_idx * 6u;
    float* peaks_b = out_peaks + (size_t)b_idx * (17u * 3u * 4u);
    for (int i = tid; i < 3072; i += 64) {
        sH[i] = src[i];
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
            float ov = GPU_SHFL_XOR32(bval, mask);
            int oi = GPU_SHFL_XOR32(bidx, mask);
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
                const float vc = src[mi];
                float px = (float)xx, py = (float)yy;
                // DARK-Pose (CVPR 2020) 2D Log-Gaussian 3x3 Newton-Raphson sub-pixel refinement:
                // reads unsuppressed neighborhood directly from L1/L2-cached `src` (halves LDS to 12 KB!)
                bool dark_ok = false;
                if (xx >= 1 && xx < 47 && yy >= 1 && yy < 63 && vc > 0.05f) {
                    const float l00 = logf(fmaxf(src[(yy - 1) * 48 + (xx - 1)], 1e-4f));
                    const float l01 = logf(fmaxf(src[(yy - 1) * 48 + xx],       1e-4f));
                    const float l02 = logf(fmaxf(src[(yy - 1) * 48 + (xx + 1)], 1e-4f));
                    const float l10 = logf(fmaxf(src[yy * 48 + (xx - 1)],       1e-4f));
                    const float l11 = logf(fmaxf(vc,                            1e-4f));
                    const float l12 = logf(fmaxf(src[yy * 48 + (xx + 1)],       1e-4f));
                    const float l20 = logf(fmaxf(src[(yy + 1) * 48 + (xx - 1)], 1e-4f));
                    const float l21 = logf(fmaxf(src[(yy + 1) * 48 + xx],       1e-4f));
                    const float l22 = logf(fmaxf(src[(yy + 1) * 48 + (xx + 1)], 1e-4f));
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
                        float vl = src[yy * 48 + xx - 1], vr = src[yy * 48 + xx + 1];
                        float den = vl - 2.0f * vc + vr;
                        if (fabsf(den) > 1e-5f) px += fminf(fmaxf(0.5f * (vl - vr) / den, -0.5f), 0.5f);
                    }
                    if (yy >= 1 && yy < 63) {
                        float vu = src[(yy - 1) * 48 + xx], vd = src[(yy + 1) * 48 + xx];
                        float den = vu - 2.0f * vc + vd;
                        if (fabsf(den) > 1e-5f) py += fminf(fmaxf(0.5f * (vu - vd) / den, -0.5f), 0.5f);
                    }
                }
                int xl = (xx >= 3) ? (xx - 3) : 0;
                int xr = (xx + 3 < 48) ? (xx + 3) : 47;
                int yu = (yy >= 3) ? (yy - 3) : 0;
                int yd = (yy + 3 < 64) ? (yy + 3) : 63;
                float wing = 0.25f * (src[yy * 48 + xl] + src[yy * 48 + xr] + src[yu * 48 + xx] + src[yd * 48 + xx]);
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
// 11. VECTORIZED FLOAT4 + WAVE32 KERNELS FOR 48-FRAME KinectST-OccNet v5..v8 (12-ch & 16-ch!)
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
    const bool k_vec4 = ((K & 3) == 0);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 16) {
        const int gm = row0 + l_row;
        const int gn = col0 + l_row;
        const int gk = k0 + l_k8;
        if (k_vec4 && gk + 7 < K) {
            const float4 a0 = (gm < M) ? *reinterpret_cast<const float4*>(&X[(size_t)gm * K + gk + 0]) : z4;
            const float4 a1 = (gm < M) ? *reinterpret_cast<const float4*>(&X[(size_t)gm * K + gk + 4]) : z4;
            const float4 b0 = (gn < N) ? *reinterpret_cast<const float4*>(&W[(size_t)gn * K + gk + 0]) : z4;
            const float4 b1 = (gn < N) ? *reinterpret_cast<const float4*>(&W[(size_t)gn * K + gk + 4]) : z4;
            sA[l_k8 + 0][l_row] = a0.x; sA[l_k8 + 1][l_row] = a0.y; sA[l_k8 + 2][l_row] = a0.z; sA[l_k8 + 3][l_row] = a0.w;
            sA[l_k8 + 4][l_row] = a1.x; sA[l_k8 + 5][l_row] = a1.y; sA[l_k8 + 6][l_row] = a1.z; sA[l_k8 + 7][l_row] = a1.w;
            sB[l_k8 + 0][l_row] = b0.x; sB[l_k8 + 1][l_row] = b0.y; sB[l_k8 + 2][l_row] = b0.z; sB[l_k8 + 3][l_row] = b0.w;
            sB[l_k8 + 4][l_row] = b1.x; sB[l_k8 + 5][l_row] = b1.y; sB[l_k8 + 6][l_row] = b1.z; sB[l_k8 + 7][l_row] = b1.w;
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gkr = gk + r;
                sA[l_k8 + r][l_row] = (gm < M && gkr < K) ? X[(size_t)gm * K + gkr] : 0.0f;
                sB[l_k8 + r][l_row] = (gn < N && gkr < K) ? W[(size_t)gn * K + gkr] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float4 av = *reinterpret_cast<const float4*>(&sA[kk][ty * 4]);
            const float4 bv = *reinterpret_cast<const float4*>(&sB[kk][tx * 4]);
            acc[0][0] = __fmaf_rn(av.x, bv.x, acc[0][0]); acc[0][1] = __fmaf_rn(av.x, bv.y, acc[0][1]);
            acc[0][2] = __fmaf_rn(av.x, bv.z, acc[0][2]); acc[0][3] = __fmaf_rn(av.x, bv.w, acc[0][3]);
            acc[1][0] = __fmaf_rn(av.y, bv.x, acc[1][0]); acc[1][1] = __fmaf_rn(av.y, bv.y, acc[1][1]);
            acc[1][2] = __fmaf_rn(av.y, bv.z, acc[1][2]); acc[1][3] = __fmaf_rn(av.y, bv.w, acc[1][3]);
            acc[2][0] = __fmaf_rn(av.z, bv.x, acc[2][0]); acc[2][1] = __fmaf_rn(av.z, bv.y, acc[2][1]);
            acc[2][2] = __fmaf_rn(av.z, bv.z, acc[2][2]); acc[2][3] = __fmaf_rn(av.z, bv.w, acc[2][3]);
            acc[3][0] = __fmaf_rn(av.w, bv.x, acc[3][0]); acc[3][1] = __fmaf_rn(av.w, bv.y, acc[3][1]);
            acc[3][2] = __fmaf_rn(av.w, bv.z, acc[3][2]); acc[3][3] = __fmaf_rn(av.w, bv.w, acc[3][3]);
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
    const bool vec4_out = ((N & 3) == 0) && (col0 + tx * 4 + 3 < N);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gm = row0 + ty * 4 + i;
        if (gm < M) {
            if (vec4_out) {
                const size_t base = (size_t)gm * N + col0 + tx * 4;
                const float4 r4 = ((epi == 2 || epi == 4) && resid != nullptr) ? *reinterpret_cast<const float4*>(&resid[base]) : z4;
                float v0 = acc[i][0] + bvec[0], v1 = acc[i][1] + bvec[1], v2 = acc[i][2] + bvec[2], v3 = acc[i][3] + bvec[3];
                if (epi == 1) { v0 = exact_gelu(v0); v1 = exact_gelu(v1); v2 = exact_gelu(v2); v3 = exact_gelu(v3); }
                else if (epi == 2 && resid != nullptr) { v0 += r4.x; v1 += r4.y; v2 += r4.z; v3 += r4.w; }
                else if (epi == 4 && resid != nullptr) {
                    v0 = exact_gelu(v0) + r4.x; v1 = exact_gelu(v1) + r4.y;
                    v2 = exact_gelu(v2) + r4.z; v3 = exact_gelu(v3) + r4.w;
                }
                *reinterpret_cast<float4*>(&Y[base]) = make_float4(v0, v1, v2, v3);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int gn = col0 + tx * 4 + j;
                    if (gn < N) {
                        const size_t idx = (size_t)gm * N + gn;
                        float v = acc[i][j] + bvec[j];
                        if (epi == 1) v = exact_gelu(v);
                        else if (epi == 2 && resid != nullptr) v += resid[idx];
                        else if (epi == 4 && resid != nullptr) v = exact_gelu(v) + resid[idx];
                        Y[idx] = v;
                    }
                }
            }
        }
    }
}

// High-parallelism zero-barrier Wave32 float4 GEMM for small-M (M <= 32, e.g. M=20 SpatialGraphBlocks: 1.7x-4.4x faster!)
// Grid: ((N+7)/8, M, 1), Block: (32, 1, 1) -> 320-960 blocks saturating all CUs with ZERO LDS / ZERO barriers!
extern "C" __global__ __launch_bounds__(32) void k_st_gemm_smallM_w32_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ resid,
    float* __restrict__ Y,
    int M, int N, int K, int epi)
{
    const int n0 = blockIdx.x * 8;
    const int m = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (m >= M) return;

    const int K4 = K >> 2;
    const float4* X4 = reinterpret_cast<const float4*>(X + (size_t)m * K);
    const float4* W4 = reinterpret_cast<const float4*>(W);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = lane; k < K4; k += 32) {
        const float4 xv = X4[k];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gn = n0 + j;
            if (gn < N) {
                const float4 wv = W4[(size_t)gn * K4 + k];
                acc[j] = __fmaf_rn(xv.x, wv.x, acc[j]);
                acc[j] = __fmaf_rn(xv.y, wv.y, acc[j]);
                acc[j] = __fmaf_rn(xv.z, wv.z, acc[j]);
                acc[j] = __fmaf_rn(xv.w, wv.w, acc[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] = wave32_sum(acc[j]);
    }
    if (lane < 8) {
        const int gn = n0 + lane;
        if (gn < N) {
            float v = acc[lane] + ((bias != nullptr) ? bias[gn] : 0.0f);
            const size_t idx = (size_t)m * N + gn;
            if (epi == 1) v = exact_gelu(v);
            else if (epi == 2 && resid != nullptr) v += resid[idx];
            else if (epi == 4 && resid != nullptr) v = exact_gelu(v) + resid[idx];
            Y[idx] = v;
        }
    }
}

// Zero-barrier 1-Wave32 FP32 LayerNorm for D=96 / D=128 (1.2x-1.5x faster on M=20/120!)
extern "C" __global__ __launch_bounds__(32) void k_st_layernorm_w32_f32(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    int D, int act_gelu)
{
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const float* xr = X + (size_t)row * D;
    float* yr = Y + (size_t)row * D;
    float v[4];
    float s1 = 0.0f, s2 = 0.0f;
    const int n_it = D >> 5; // 3 for 96, 4 for 128
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < n_it) {
            float x = xr[lane + r * 32];
            v[r] = x;
            s1 += x;
            s2 += x * x;
        }
    }
    const float m = wave32_sum(s1) / (float)D;
    const float var = fmaxf(wave32_sum(s2) / (float)D - m * m, 0.0f);
    const float inv = rsqrtf(var + 1e-5f);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < n_it) {
            const int c = lane + r * 32;
            float o = (v[r] - m) * inv * gamma[c] + beta[c];
            if (act_gelu) o = exact_gelu(o);
            yr[c] = o;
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
    const float* __restrict__ feat,    // [48, 20, in_dim]
    const float* __restrict__ W_all,   // [10, 128] (pos3, vel3, sig3, conf1)
    const float* __restrict__ b_all,   // [10]
    float* __restrict__ out_packed,    // [20, 10]
    int in_dim)
{
    const int j = blockIdx.x;
    const int lane = threadIdx.x;
    if (lane >= 10) return;
    const float* hr = H + j * 128;
    const float* wr = W_all + lane * 128;
    float v = b_all[lane];
    for (int k = 0; k < 128; ++k) v = __fmaf_rn(hr[k], wr[k], v);

    const float* f_last = feat + (47 * 20 + j) * in_dim;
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

// ============================================================================
// 12. NATIVE SINGLE-GRAPH KERNELS FOR 48-FRAME KinectST-OccNet v10.x (BioHybrid Swivel-IK!)
// ============================================================================
struct v10_v3 { float x, y, z; };
__device__ __forceinline__ v10_v3 v3_mk(float x, float y, float z) { v10_v3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ v10_v3 v3_add(v10_v3 a, v10_v3 b) { return v3_mk(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ v10_v3 v3_sub(v10_v3 a, v10_v3 b) { return v3_mk(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ v10_v3 v3_scl(v10_v3 a, float s) { return v3_mk(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float  v3_dot(v10_v3 a, v10_v3 b) { return __fmaf_rn(a.x, b.x, __fmaf_rn(a.y, b.y, a.z * b.z)); }
__device__ __forceinline__ v10_v3 v3_cross(v10_v3 a, v10_v3 b) {
    return v3_mk(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ v10_v3 v3_norm3(v10_v3 v) {
    float inv = rsqrtf(v3_dot(v, v) + 1e-12f);
    return v3_scl(v, inv);
}
__device__ __forceinline__ float v10_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}
__device__ __forceinline__ float v10_clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}
__device__ __forceinline__ float v10_smoothstep(float t) {
    float c = v10_clamp01(t);
    return c * c * (3.0f - 2.0f * c);
}
__device__ __forceinline__ float v10_smooth_clamp(float x, float lo, float hi) {
    float x_lo = lo + v10_softplus((x - lo) * 18.0f) * (1.0f / 18.0f);
    return hi - v10_softplus((hi - x_lo) * 18.0f) * (1.0f / 18.0f);
}

// Kernel 1: Fused FastCausalMomentum dw1(k=3,d=1) + dw4(k=3,d=4) + (c1+c4) + LayerNorm(96)!
// Eliminates transpose + 28 ONNX Pad/Conv nodes + standalone 960-row LayerNorm launch.
// Grid: (20, 1, 1), Block: (96, 1, 1)
extern "C" __global__ __launch_bounds__(96) void k_st_v10_dw14_f32(
    const float* __restrict__ X_jt,  // [20, 48, 96]
    const float* __restrict__ w1,    // [96, 3]
    const float* __restrict__ b1,    // [96]
    const float* __restrict__ w4,    // [96, 3]
    const float* __restrict__ b4,    // [96]
    const float* __restrict__ ln_w,  // [96]
    const float* __restrict__ ln_b,  // [96]
    float* __restrict__ Y_ln)        // [20, 48, 96]
{
    const int j = blockIdx.x;        // 0..19
    const int d = threadIdx.x;       // 0..95
    const int wid = d >> 5;
    const int lane = d & 31;

    const float w1_0 = w1[d * 3 + 0], w1_1 = w1[d * 3 + 1], w1_2 = w1[d * 3 + 2], b1_v = b1[d];
    const float w4_0 = w4[d * 3 + 0], w4_1 = w4[d * 3 + 1], w4_2 = w4[d * 3 + 2], b4_v = b4[d];
    const float lw = ln_w[d], lb = ln_b[d];

    float x_m2 = 0.0f, x_m1 = 0.0f;
    float c1_ring[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    __shared__ float s1[3], s2[3];

    const int base_j = j * 48 * 96 + d;
    for (int t = 0; t < 48; ++t) {
        const float x0 = X_jt[base_j + t * 96];
        const float c1 = __fmaf_rn(w1_2, x0, __fmaf_rn(w1_1, x_m1, __fmaf_rn(w1_0, x_m2, b1_v)));
        x_m2 = x_m1;
        x_m1 = x0;

        const int slot = t & 7;
        const float c1_m8 = c1_ring[slot];
        const float c1_m4 = c1_ring[(t + 4) & 7];
        c1_ring[slot] = c1;
        const float c4 = __fmaf_rn(w4_2, c1, __fmaf_rn(w4_1, c1_m4, __fmaf_rn(w4_0, c1_m8, b4_v)));
        const float v = c1 + c4;

        const float ws1 = wave32_sum(v);
        const float ws2 = wave32_sum(v * v);
        if (lane == 0) { s1[wid] = ws1; s2[wid] = ws2; }
        __syncthreads();
        const float m = (s1[0] + s1[1] + s1[2]) * (1.0f / 96.0f);
        const float var = fmaxf((s2[0] + s2[1] + s2[2]) * (1.0f / 96.0f) - m * m, 0.0f);
        const float inv = rsqrtf(var + 1e-5f);
        Y_ln[base_j + t * 96] = (v - m) * inv * lw + lb;
        __syncthreads();
    }
}

// Kernel 2: Fused Exponential Momentum Pool + Pre-Wall Visibility Readout + out_ln + Pack [20, 768]!
// Grid: (20, 1, 1), Block: (96, 1, 1)
extern "C" __global__ __launch_bounds__(96) void k_st_v10_mom_prewall_pack_f32(
    const float* __restrict__ xt_m,     // [20, 48, 96]
    const float* __restrict__ sp6,      // [6, 20, 96]
    const float* __restrict__ feat,     // [48, 20, in_dim]
    const float* __restrict__ w_mom,    // [48, 96] CPU constant-folded softmax(-softplus(log_decay)*age)
    const float* __restrict__ out_ln_w, // [96]
    const float* __restrict__ out_ln_b, // [96]
    float* __restrict__ cat8,           // [20, 768]
    int in_dim)
{
    const int j = blockIdx.x;           // 0..19
    const int d = threadIdx.x;          // 0..95
    const int wid = d >> 5;
    const int lane = d & 31;

    __shared__ float sWpre[48];
    __shared__ float sBuf1[3];
    __shared__ float sBuf2[3];

    // 1) Compute w_pre[48] = softmax(0.12 * t + 10.0 * vis_seq[t, j]) across lanes 0..47
    float sc = (d < 48) ? (0.12f * (float)d + 10.0f * feat[(d * 20 + j) * in_dim + 6]) : -1e30f;
    float lm = wave32_max(sc);
    if (lane == 0) sBuf1[wid] = lm;
    __syncthreads();
    const float gm = fmaxf(sBuf1[0], sBuf1[1]);
    float ex = (d < 48) ? expf(sc - gm) : 0.0f;
    float ls = wave32_sum(ex);
    if (lane == 0) sBuf2[wid] = ls;
    __syncthreads();
    if (d < 48) sWpre[d] = ex / (sBuf2[0] + sBuf2[1] + 1e-12f);
    __syncthreads();

    // 2) Single-pass reduction over T=48 for both xm_acc (momentum) and xp_acc (pre-wall)
    float xm_acc = 0.0f;
    float xp_acc = 0.0f;
    const int base_j = j * 48 * 96 + d;
    for (int t = 0; t < 48; ++t) {
        const float v = xt_m[base_j + t * 96];
        xm_acc = __fmaf_rn(v, w_mom[t * 96 + d], xm_acc);
        xp_acc = __fmaf_rn(v, sWpre[t], xp_acc);
    }

    // 3) fast_momentum.out_ln on xm_acc across D=96
    const float ms1 = wave32_sum(xm_acc);
    const float ms2 = wave32_sum(xm_acc * xm_acc);
    if (lane == 0) { sBuf1[wid] = ms1; sBuf2[wid] = ms2; }
    __syncthreads();
    const float mean = (sBuf1[0] + sBuf1[1] + sBuf1[2]) * (1.0f / 96.0f);
    const float var = fmaxf((sBuf2[0] + sBuf2[1] + sBuf2[2]) * (1.0f / 96.0f) - mean * mean, 0.0f);
    const float xm = (xm_acc - mean) * rsqrtf(var + 1e-5f) * out_ln_w[d] + out_ln_b[d];

    // 4) Pack (x6[0..5], xm, xp) directly into cat8[j, 768]
    float* dst = cat8 + j * 768 + d;
    #pragma unroll
    for (int q = 0; q < 6; ++q) {
        dst[q * 96] = sp6[(q * 20 + j) * 96 + d];
    }
    dst[6 * 96] = xm;
    dst[7 * 96] = xp_acc;
}

// Kernel 3: Single-launch fused Head MLPs (root_mlp + 4x limb_mlps + 20x W_j12)!
// Grid: (25, 1, 1), Block: (128, 1, 1):
//   block 0     -> root_mlp: concat(h[18], h[19], h[17], mean(h)) -> 512->128+GELU->23
//   blocks 1..4 -> limb_mlps[0..3]: concat(h[r], h[m], h[e]) -> 384->64+GELU->4
//   blocks 5..24 -> per-joint W_j12[12, 128] @ h[j] + b_j12 -> [20, 12]
extern "C" __global__ __launch_bounds__(128) void k_st_v10_head_mlps_f32(
    const float* __restrict__ H,       // [20, 128]
    const float* __restrict__ W_r0,    // [128, 512]
    const float* __restrict__ b_r0,    // [128]
    const float* __restrict__ W_r2,    // [23, 128]
    const float* __restrict__ b_r2,    // [23]
    const float* __restrict__ W_l0,    // [4, 64, 384]
    const float* __restrict__ b_l0,    // [4, 64]
    const float* __restrict__ W_l2,    // [4, 4, 64]
    const float* __restrict__ b_l2,    // [4, 4]
    const float* __restrict__ W_j12,   // [12, 128]
    const float* __restrict__ b_j12,   // [12]
    float* __restrict__ out_cp,        // [23]
    float* __restrict__ out_lp,        // [4, 4]
    float* __restrict__ out_j12)       // [20, 12]
{
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;       // 0..127
    __shared__ float sIn[512];
    __shared__ float sHid[128];

    if (bid == 0) {
        sIn[0   + tid] = H[18 * 128 + tid];
        sIn[128 + tid] = H[19 * 128 + tid];
        sIn[256 + tid] = H[17 * 128 + tid];
        float m = 0.0f;
        for (int j = 0; j < 20; ++j) m += H[j * 128 + tid];
        sIn[384 + tid] = m * 0.05f;
        __syncthreads();

        const float4* in4 = reinterpret_cast<const float4*>(sIn);
        const float4* w4 = reinterpret_cast<const float4*>(W_r0 + (size_t)tid * 512);
        float acc = b_r0[tid];
        for (int k = 0; k < 128; ++k) {
            const float4 iv = in4[k];
            const float4 wv = w4[k];
            acc = __fmaf_rn(iv.x, wv.x, acc);
            acc = __fmaf_rn(iv.y, wv.y, acc);
            acc = __fmaf_rn(iv.z, wv.z, acc);
            acc = __fmaf_rn(iv.w, wv.w, acc);
        }
        sHid[tid] = exact_gelu(acc);
        __syncthreads();

        if (tid < 23) {
            const float4* h4 = reinterpret_cast<const float4*>(sHid);
            const float4* w24 = reinterpret_cast<const float4*>(W_r2 + (size_t)tid * 128);
            float o = b_r2[tid];
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float4 hv = h4[k];
                const float4 wv = w24[k];
                o = __fmaf_rn(hv.x, wv.x, o);
                o = __fmaf_rn(hv.y, wv.y, o);
                o = __fmaf_rn(hv.z, wv.z, o);
                o = __fmaf_rn(hv.w, wv.w, o);
            }
            out_cp[tid] = o;
        }
    } else if (bid <= 4) {
        const int l = bid - 1;
        const int j0 = (l == 0) ? 5 : (l == 1 ? 6 : (l == 2 ? 11 : 12));
        const int j1 = (l == 0) ? 7 : (l == 1 ? 8 : (l == 2 ? 13 : 14));
        const int j2 = (l == 0) ? 9 : (l == 1 ? 10 : (l == 2 ? 15 : 16));
        sIn[0   + tid] = H[j0 * 128 + tid];
        sIn[128 + tid] = H[j1 * 128 + tid];
        sIn[256 + tid] = H[j2 * 128 + tid];
        __syncthreads();

        if (tid < 64) {
            const float4* in4 = reinterpret_cast<const float4*>(sIn);
            const float4* w4 = reinterpret_cast<const float4*>(W_l0 + ((size_t)l * 64 + tid) * 384);
            float acc = b_l0[l * 64 + tid];
            for (int k = 0; k < 96; ++k) {
                const float4 iv = in4[k];
                const float4 wv = w4[k];
                acc = __fmaf_rn(iv.x, wv.x, acc);
                acc = __fmaf_rn(iv.y, wv.y, acc);
                acc = __fmaf_rn(iv.z, wv.z, acc);
                acc = __fmaf_rn(iv.w, wv.w, acc);
            }
            sHid[tid] = exact_gelu(acc);
        }
        __syncthreads();

        if (tid < 4) {
            const float4* h4 = reinterpret_cast<const float4*>(sHid);
            const float4* w24 = reinterpret_cast<const float4*>(W_l2 + ((size_t)l * 4 + tid) * 64);
            float o = b_l2[l * 4 + tid];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float4 hv = h4[k];
                const float4 wv = w24[k];
                o = __fmaf_rn(hv.x, wv.x, o);
                o = __fmaf_rn(hv.y, wv.y, o);
                o = __fmaf_rn(hv.z, wv.z, o);
                o = __fmaf_rn(hv.w, wv.w, o);
            }
            out_lp[l * 4 + tid] = o;
        }
    } else {
        const int j = bid - 5; // 0..19
        sHid[tid] = H[j * 128 + tid];
        __syncthreads();
        const int wid = tid >> 5;   // 0..3
        const int lane = tid & 31;  // 0..31
        const float4 hv = reinterpret_cast<const float4*>(sHid)[lane];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int oc = wid * 3 + r; // 0..11
            const float4 wv = reinterpret_cast<const float4*>(W_j12 + (size_t)oc * 128)[lane];
            float acc = __fmaf_rn(hv.x, wv.x, __fmaf_rn(hv.y, wv.y, __fmaf_rn(hv.z, wv.z, hv.w * wv.w)));
            acc = wave32_sum(acc);
            if (lane == 0) out_j12[j * 12 + oc] = acc + b_j12[oc];
        }
    }
}

// Kernel 4: Exact FP32 BioHybrid Gravity-Bounded Core FK + Analytical 2-Bone Swivel-IK + Fusion!
// Matches `bio_v10_hybrid.py` (`v10.2`/`v10.3`) verbatim in 1 Wave32 (`Grid=(1,1,1), Block=(32,1,1)`).
// Flat const table `C[162]`:
//   [0..19]   bone_min[20]       [20..39]  bone_max[20]       [40..59]  non_root_mask[20]
//   [60..77]  fk_ang_scale[18]   [78..95]  fk_ang_bias[18]    [96..113] fk_in_shift[18]
//   [114..117] cos_min_flex4[4]  [118..121] cos_max_flex4[4]  [122..125] swivel_max4[4]
//   [126..129] ws_x_lo4[4]       [130..133] ws_x_hi4[4]       [134..137] ws_y_lo4[4]
//   [138..141] ws_y_hi4[4]       [142..145] ws_z_lo4[4]       [146..149] ws_z_hi4[4]
//   [150..153] ws_r_cap4[4]      [154..157] rest_u4[4]        [158..161] rest_r4[4]
extern "C" __global__ __launch_bounds__(32) void k_st_v10_bio_swivel_ik_f32(
    const float* __restrict__ feat,     // [48, 20, in_dim]
    const float* __restrict__ cp,       // [23]
    const float* __restrict__ lp,       // [4, 4]
    const float* __restrict__ j12,      // [20, 12]
    const float* __restrict__ C,        // [162]
    const int*   __restrict__ par_idx,  // [20]
    float* __restrict__ out_packed,     // [20, 10]
    int in_dim)
{
    const int lane = threadIdx.x; // 0..31

    __shared__ v10_v3 sPin[20];
    __shared__ v10_v3 sPvis[20];
    __shared__ v10_v3 sSlot[20];
    __shared__ float  sBl[20];
    __shared__ float  sVbase[20];
    __shared__ float  sVelig[20];
    __shared__ float  sGvis[20];
    __shared__ v10_v3 sProot[4];
    __shared__ v10_v3 sPtgt[4];
    __shared__ v10_v3 sAxR[4];
    __shared__ v10_v3 sAxU[4];
    __shared__ v10_v3 sAxF[4];
    __shared__ v10_v3 sFrame[6]; // 0:t_r, 1:t_u, 2:t_f, 3:leg_r, 4:leg_u, 5:leg_f
    __shared__ float  sFloorY;

    // 1) Per-joint input prep + vis_base
    if (lane < 20) {
        const float* fl = feat + (47 * 20 + lane) * in_dim;
        sPin[lane] = v3_mk(fl[0], fl[1], fl[2]);
        sBl[lane] = fminf(fmaxf(fl[20], C[lane]), C[20 + lane]);
        const float vis_now = fl[6];
        const float fg_now = fl[8];
        const float so_now = fl[9];
        sVbase[lane] = v10_clamp01((vis_now - 0.75f) * 4.0f) * v10_clamp01(1.0f - fg_now) * v10_clamp01(1.0f - so_now);
    }
    LDS_BARRIER();

    // 2) C1 Kinematic Plausibility Gate (bone-length + frame-jump) & visible branch
    if (lane < 20) {
        const float* fl = feat + (47 * 20 + lane) * in_dim;
        const float* fp = feat + (46 * 20 + lane) * in_dim;
        const int par = par_idx[lane];
        const v10_v3 dp = v3_sub(sPin[lane], sPin[par]);
        const float b_obs = sqrtf(v3_dot(dp, dp) + 1e-6f);
        const float bl_j = sBl[lane];
        const float b_hi_lo = 1.45f * bl_j + 0.16f;
        const float b_lo_hi = fmaxf(0.45f * bl_j - 0.12f, 0.0f);
        const float s_hi = 1.0f - v10_smoothstep((b_obs - b_hi_lo) * (1.0f / 0.25f));
        const float s_lo = v10_smoothstep((b_obs - (b_lo_hi - 0.12f)) * (1.0f / 0.12f));
        const float s_bone = 1.0f - C[40 + lane] * sVbase[par] * (1.0f - s_hi * s_lo);

        const v10_v3 ds = v3_sub(sPin[lane], v3_mk(fp[0], fp[1], fp[2]));
        const float step_d = sqrtf(v3_dot(ds, ds) + 1e-6f);
        const float dt_scale = fminf(fmaxf(fl[11], 1.0f), 3.0f);
        const float step_lim = 0.55f + 0.25f * (dt_scale - 1.0f);
        const float v_prev_clean = v10_clamp01((fp[6] - 0.75f) * 4.0f);
        const float s_jump = 1.0f - v_prev_clean * v10_smoothstep((step_d - step_lim) * (1.0f / 0.25f));

        const float ve = sVbase[lane] * s_bone * s_jump;
        sVelig[lane] = ve;
        const float g_clean = 1.0f / (1.0f + expf(-j12[lane * 12 + 3]));
        sGvis[lane] = ve * g_clean;
        sPvis[lane] = v3_add(sPin[lane], v3_mk(j12[lane * 12 + 0], j12[lane * 12 + 1], j12[lane * 12 + 2]));
    }
    LDS_BARRIER();

    // 3) Lane 0: Pelvis-Z wall barrier + floor_y_est + Gravity-Bounded Upright Core FK + Leg Frame
    if (lane == 0) {
        const float* f11 = feat + (47 * 20 + 11) * in_dim;
        const float* f12 = feat + (47 * 20 + 12) * in_dim;
        const float* f17 = feat + (47 * 20 + 17) * in_dim;
        const float* f18 = feat + (47 * 20 + 18) * in_dim;
        const float floor_y_raw = ((sPin[11].y - f11[21]) + (sPin[12].y - f12[21]) + (sPin[18].y - f18[21])) * (1.0f / 3.0f);
        const float z_occ_p = f18[17];
        const float z_occ_n = f17[17];
        const float occ_dur_p = f18[16];
        const float w_wall = f18[8] * f17[8]
            * ((z_occ_p < -0.08f) ? 1.0f : 0.0f)
            * ((z_occ_n < -0.05f) ? 1.0f : 0.0f)
            * ((occ_dur_p > 0.02f) ? 1.0f : 0.0f);
        const float z_floor = z_occ_p + 0.12f;

        const v10_v3 p_pelv_raw = v3_add(v3_scl(sPin[18], sVelig[18]), v3_mk(cp[0], cp[1], cp[2]));
        const float pz_safe = p_pelv_raw.z + w_wall * (v10_softplus((z_floor - p_pelv_raw.z) * 12.0f) * (1.0f / 12.0f));
        const v10_v3 p_pelv = v3_mk(p_pelv_raw.x, p_pelv_raw.y, pz_safe);
        sFloorY = fminf(floor_y_raw, p_pelv_raw.y - 0.25f);

        const float dx = cp[3];
        const float dz = cp[4] - 1.0f;
        const float inv_fn = rsqrtf(dx * dx + dz * dz + 1e-6f);
        const float fx = dx * inv_fn;
        const float fz = dz * inv_fn;
        const v10_v3 f0 = v3_mk(fx, 0.0f, fz);
        const v10_v3 r0 = v3_mk(fz, 0.0f, -fx);
        const v10_v3 u0 = v3_mk(0.0f, 1.0f, 0.0f);

        float ca[18], sa[18];
        #pragma unroll
        for (int k = 0; k < 18; ++k) {
            float a = C[78 + k] + C[60 + k] * tanhf(cp[5 + k] + C[96 + k]);
            ca[k] = cosf(a);
            sa[k] = sinf(a);
        }

        const v10_v3 u1 = v3_add(v3_scl(u0, ca[0]), v3_scl(f0, sa[0]));
        const v10_v3 f1 = v3_add(v3_scl(u0, -sa[0]), v3_scl(f0, ca[0]));
        const v10_v3 e_u = v3_add(v3_scl(u1, ca[1]), v3_scl(r0, sa[1]));
        const v10_v3 e_r = v3_add(v3_scl(u1, -sa[1]), v3_scl(r0, ca[1]));
        const v10_v3 e_f = f1;

        const v10_v3 u_sp1 = v3_norm3(v3_add(v3_add(v3_scl(e_u, ca[2] * ca[3]), v3_scl(e_f, sa[2])), v3_scl(e_r, sa[3])));
        const v10_v3 p_19 = v3_add(p_pelv, v3_scl(u_sp1, sBl[19]));

        const v10_v3 r1 = v3_add(v3_scl(e_r, ca[4]), v3_scl(e_f, sa[4]));
        const v10_v3 f1_t = v3_add(v3_scl(e_r, -sa[4]), v3_scl(e_f, ca[4]));
        const v10_v3 u2 = v3_add(v3_scl(e_u, ca[5]), v3_scl(f1_t, sa[5]));
        const v10_v3 t_u = v3_add(v3_scl(u2, ca[6]), v3_scl(r1, sa[6]));
        const v10_v3 t_r = v3_add(v3_scl(u2, -sa[6]), v3_scl(r1, ca[6]));
        const v10_v3 t_f = v3_norm3(v3_cross(t_r, t_u));
        const v10_v3 p_17 = v3_add(p_19, v3_scl(t_u, sBl[17]));

        const v10_v3 hr1 = v3_add(v3_scl(t_r, ca[7]), v3_scl(t_f, sa[7]));
        const v10_v3 hf1 = v3_add(v3_scl(t_r, -sa[7]), v3_scl(t_f, ca[7]));
        const v10_v3 hu2 = v3_add(v3_scl(t_u, ca[8]), v3_scl(hf1, sa[8]));
        const v10_v3 h_u = v3_add(v3_scl(hu2, ca[9]), v3_scl(hr1, sa[9]));
        const v10_v3 h_r = v3_add(v3_scl(hu2, -sa[9]), v3_scl(hr1, ca[9]));
        const v10_v3 h_f = v3_norm3(v3_cross(h_r, h_u));

        const v10_v3 d0 = v3_norm3(v3_add(v3_scl(h_u, 0.953f), v3_scl(h_f, 0.303f)));
        const v10_v3 d1 = v3_norm3(v3_add(v3_scl(h_r, -0.832f), v3_scl(h_u, 0.555f)));
        const v10_v3 d2 = v3_norm3(v3_add(v3_scl(h_r, 0.832f), v3_scl(h_u, 0.555f)));
        const v10_v3 d3 = v3_norm3(v3_add(v3_scl(h_r, -0.832f), v3_scl(h_f, -0.555f)));
        const v10_v3 d4 = v3_norm3(v3_add(v3_scl(h_r, 0.832f), v3_scl(h_f, -0.555f)));

        const v10_v3 p_0 = v3_add(p_17, v3_scl(d0, sBl[0]));
        const v10_v3 p_1 = v3_add(p_0, v3_scl(d1, sBl[1]));
        const v10_v3 p_2 = v3_add(p_0, v3_scl(d2, sBl[2]));
        const v10_v3 p_3 = v3_add(p_1, v3_scl(d3, sBl[3]));
        const v10_v3 p_4 = v3_add(p_2, v3_scl(d4, sBl[4]));

        const v10_v3 lr0 = v3_norm3(v3_add(v3_add(v3_scl(t_r, -(ca[10] * ca[11])), v3_scl(t_u, sa[10])), v3_scl(t_f, sa[11])));
        const v10_v3 lr1 = v3_norm3(v3_add(v3_add(v3_scl(t_r,  (ca[12] * ca[13])), v3_scl(t_u, sa[12])), v3_scl(t_f, sa[13])));
        const v10_v3 lr2 = v3_norm3(v3_add(v3_add(v3_scl(e_r, -(ca[14] * ca[15])), v3_scl(e_u, sa[14])), v3_scl(e_f, sa[15])));
        const v10_v3 lr3 = v3_norm3(v3_add(v3_add(v3_scl(e_r,  (ca[16] * ca[17])), v3_scl(e_u, sa[16])), v3_scl(e_f, sa[17])));

        sSlot[0] = p_0; sSlot[1] = p_1; sSlot[2] = p_2; sSlot[3] = p_3; sSlot[4] = p_4;
        sSlot[5] = v3_add(p_17, v3_scl(lr0, sBl[5]));
        sSlot[6] = v3_add(p_17, v3_scl(lr1, sBl[6]));
        sSlot[11] = v3_add(p_pelv, v3_scl(lr2, sBl[11]));
        sSlot[12] = v3_add(p_pelv, v3_scl(lr3, sBl[12]));
        sSlot[17] = p_17; sSlot[18] = p_pelv; sSlot[19] = p_19;

        // Gravity-blended leg frame
        float wg = v10_clamp01((e_u.y - 0.25f) * (1.0f / 0.35f));
        wg = wg * wg * (3.0f - 2.0f * wg);
        const v10_v3 leg_u = v3_norm3(v3_add(v3_scl(u0, wg), v3_scl(e_u, 1.0f - wg)));
        const v10_v3 leg_r = v3_norm3(v3_sub(e_r, v3_scl(leg_u, v3_dot(e_r, leg_u))));
        const v10_v3 leg_f = v3_norm3(v3_cross(leg_r, leg_u));

        sFrame[0] = t_r;   sFrame[1] = t_u;   sFrame[2] = t_f;
        sFrame[3] = leg_r; sFrame[4] = leg_u; sFrame[5] = leg_f;
    }
    LDS_BARRIER();

    // 4) Lanes 0..3: 4-Limb Anchor + Rest + Workspace Bounding + Floor Clearance on Ankles
    if (lane < 4) {
        const int rj = (lane == 0) ? 5 : (lane == 1 ? 6 : (lane == 2 ? 11 : 12));
        const int mj = (lane == 0) ? 7 : (lane == 1 ? 8 : (lane == 2 ? 13 : 14));
        const int ej = (lane == 0) ? 9 : (lane == 1 ? 10 : (lane == 2 ? 15 : 16));
        const float gvr = sGvis[rj];
        const v10_v3 p_root = v3_add(v3_scl(sPvis[rj], gvr), v3_scl(sSlot[rj], 1.0f - gvr));
        sProot[lane] = p_root;

        const v10_v3 ax_r = (lane == 0) ? v3_scl(sFrame[0], -1.0f) : (lane == 1 ? sFrame[0] : (lane == 2 ? v3_scl(sFrame[3], -1.0f) : sFrame[3]));
        const v10_v3 ax_u = (lane < 2) ? sFrame[1] : sFrame[4];
        const v10_v3 ax_f = (lane < 2) ? sFrame[2] : sFrame[5];
        sAxR[lane] = ax_r; sAxU[lane] = ax_u; sAxF[lane] = ax_f;

        const float r_max = sBl[mj] + sBl[ej];
        const v10_v3 rest = v3_add(v3_sub(p_root, v3_scl(ax_u, r_max * C[154 + lane])), v3_scl(ax_r, C[158 + lane]));
        const float gve = sGvis[ej];
        const v10_v3 p_raw = v3_add(
            v3_add(v3_scl(sPvis[ej], gve), v3_scl(rest, 1.0f - gve)),
            v3_mk(lp[lane * 4 + 0], lp[lane * 4 + 1], lp[lane * 4 + 2]));
        const v10_v3 d4 = v3_sub(p_raw, p_root);
        const float xl = v10_smooth_clamp(v3_dot(d4, ax_r), C[126 + lane] * r_max, C[130 + lane] * r_max);
        const float yu = v10_smooth_clamp(v3_dot(d4, ax_u), C[134 + lane] * r_max, C[138 + lane] * r_max);
        const float zf = v10_smooth_clamp(v3_dot(d4, ax_f), C[142 + lane] * r_max, C[146 + lane] * r_max);
        const v10_v3 dc = v3_add(v3_add(v3_scl(ax_r, xl), v3_scl(ax_u, yu)), v3_scl(ax_f, zf));
        const float rn = sqrtf(v3_dot(dc, dc) + 1e-6f);
        const float rm = C[150 + lane] * r_max;
        const float rc = rm - v10_softplus((rm - rn) * 18.0f) * (1.0f / 18.0f);
        v10_v3 p_tgt = v3_add(p_root, v3_scl(dc, rc / rn));
        if (lane >= 2) {
            p_tgt.y = p_tgt.y + v10_softplus((sFloorY - p_tgt.y) * 40.0f) * (1.0f / 40.0f);
        }
        sPtgt[lane] = p_tgt;
    }
    LDS_BARRIER();

    // 5) Lane 0: C1 Bilateral Ankle Separation BEFORE Swivel-IK
    if (lane == 0) {
        const v10_v3 dan = v3_sub(sPtgt[3], sPtgt[2]);
        const float d_an = sqrtf(v3_dot(dan, dan) + 1e-6f);
        const float push_an = v10_softplus((0.14f - d_an) * 40.0f) * (0.5f / 40.0f);
        const v10_v3 leg_r = sFrame[3];
        sPtgt[2] = v3_sub(sPtgt[2], v3_scl(leg_r, push_an));
        sPtgt[3] = v3_add(sPtgt[3], v3_scl(leg_r, push_an));
    }
    LDS_BARRIER();

    // 6) Lanes 0..3: Analytical 2-Bone Law-of-Cosines Swivel-IK (`_solve_2bone_swivel_batched`)
    if (lane < 4) {
        const int mj = (lane == 0) ? 7 : (lane == 1 ? 8 : (lane == 2 ? 13 : 14));
        const int ej = (lane == 0) ? 9 : (lane == 1 ? 10 : (lane == 2 ? 15 : 16));
        const float l1 = sBl[mj];
        const float l2 = sBl[ej];
        const v10_v3 p_root = sProot[lane];
        const v10_v3 p_tgt = sPtgt[lane];
        const v10_v3 v = v3_sub(p_tgt, p_root);
        const float d = sqrtf(v3_dot(v, v) + 1e-8f);

        const float d_min_lim = sqrtf(fmaxf(l1 * l1 + l2 * l2 + 2.0f * l1 * l2 * C[118 + lane], 1e-6f));
        const float d_max_lim = sqrtf(fmaxf(l1 * l1 + l2 * l2 + 2.0f * l1 * l2 * C[114 + lane], 1e-6f));
        const float d_abs_min = fabsf(l1 - l2) + 0.008f;
        const float d_abs_max = (l1 + l2) * 0.9996f;
        const float d_lo = fmaxf(d_min_lim, d_abs_min);
        const float d_hi = fmaxf(d_lo + 1e-4f, fminf(d_max_lim, d_abs_max));
        const float d_eff = fminf(fmaxf(d, d_lo), d_hi);

        const v10_v3 down_b = v3_mk(0.0f, -1.0f, 0.0f);
        const v10_v3 x_vec = v3_mk(1.0f, 0.0f, 0.0f);
        const float w_d = v10_smoothstep((d - 1e-4f) * (1.0f / 0.015f));
        const float inv_dc = 1.0f / fmaxf(d, 1e-4f);
        const v10_v3 u = v3_norm3(v3_add(v3_scl(v, w_d * inv_dc), v3_scl(down_b, 1.0f - w_d)));
        const v10_v3 p_end = v3_add(p_root, v3_scl(u, d_eff));

        v10_v3 pole_ref;
        if (lane == 0) {
            pole_ref = v3_norm3(v3_add(v3_add(v3_scl(sFrame[2], -0.55f), v3_scl(sFrame[1], -0.55f)), v3_scl(sFrame[0], -0.62f)));
        } else if (lane == 1) {
            pole_ref = v3_norm3(v3_add(v3_add(v3_scl(sFrame[2], -0.55f), v3_scl(sFrame[1], -0.55f)), v3_scl(sFrame[0],  0.62f)));
        } else {
            pole_ref = sFrame[5];
        }
        const v10_v3 fb_orth = sAxR[lane];
        const v10_v3 p_orth = v3_sub(pole_ref, v3_scl(u, v3_dot(pole_ref, u)));
        const float p_n2 = v3_dot(p_orth, p_orth);
        const v10_v3 fb = v3_sub(fb_orth, v3_scl(u, v3_dot(fb_orth, u)));
        const float fb_n2 = v3_dot(fb, fb);
        const v10_v3 fb_alt1 = v3_cross(u, down_b);
        const float fa1_n2 = v3_dot(fb_alt1, fb_alt1);
        const v10_v3 fb_alt2 = v3_cross(u, x_vec);
        const float w_fa = v10_smoothstep((fa1_n2 - 1e-4f) * (1.0f / 0.02f));
        const v10_v3 fb_alt = v3_norm3(v3_add(fb_alt1, v3_scl(v3_norm3(fb_alt2), (1.0f - w_fa) * 0.25f)));
        const float w_fb0 = v10_smoothstep((fb_n2 - 1e-4f) * (1.0f / 0.02f));
        const v10_v3 fb_u = v3_norm3(v3_add(fb, v3_scl(fb_alt, (1.0f - w_fb0) * 0.25f)));
        const float w_po = v10_smoothstep((p_n2 - 1e-4f) * (1.0f / (0.04f - 1e-4f)));
        const v10_v3 p_orth_safe = v3_add(p_orth, v3_scl(fb_u, (1.0f - w_po) * 0.25f));

        const v10_v3 b0 = v3_norm3(p_orth_safe);
        const v10_v3 b1 = v3_norm3(v3_cross(u, b0));
        const float phi = C[122 + lane] * tanhf(lp[lane * 4 + 3]);
        const v10_v3 b_phi = v3_add(v3_scl(b0, cosf(phi)), v3_scl(b1, sinf(phi)));

        const float a = (l1 * l1 + d_eff * d_eff - l2 * l2) / (2.0f * d_eff);
        const float h = sqrtf(fmaxf(l1 * l1 - a * a, 1e-5f));
        sSlot[mj] = v3_add(v3_add(p_root, v3_scl(u, a)), v3_scl(b_phi, h));
        sSlot[ej] = p_end;
    }
    LDS_BARRIER();

    // 7) Lane 0: C1 Bilateral Knee Separation
    if (lane == 0) {
        const v10_v3 dkn = v3_sub(sSlot[14], sSlot[13]);
        const float d_kn = sqrtf(v3_dot(dkn, dkn) + 1e-6f);
        const float push_kn = v10_softplus((0.13f - d_kn) * 40.0f) * (0.5f / 40.0f);
        const v10_v3 leg_r = sFrame[3];
        sSlot[13] = v3_sub(sSlot[13], v3_scl(leg_r, push_kn));
        sSlot[14] = v3_add(sSlot[14], v3_scl(leg_r, push_kn));
    }
    LDS_BARRIER();

    // 8) Lanes 0..19: Hybrid Visible-Skip Fusion + Floor Clearance Guard + Vel/Sigma/Conf -> out_packed[20, 10]
    if (lane < 20) {
        const float gv = sGvis[lane];
        v10_v3 pos = v3_add(v3_scl(sPvis[lane], gv), v3_scl(sSlot[lane], 1.0f - gv));
        if (lane >= 13 && lane <= 16) {
            pos.y = pos.y + v10_softplus((sFloorY - pos.y) * 40.0f) * (1.0f / 40.0f);
        }
        const float* fl = feat + (47 * 20 + lane) * in_dim;
        const float* jr = j12 + lane * 12;
        const float v_carry = (1.0f / (1.0f + expf(-jr[7]))) * (1.0f - sVelig[lane]);
        float* o = out_packed + lane * 10;
        o[0] = pos.x;
        o[1] = pos.y;
        o[2] = pos.z;
        o[3] = __fmaf_rn(v_carry, fl[22], jr[4]);
        o[4] = __fmaf_rn(v_carry, fl[23], jr[5]);
        o[5] = __fmaf_rn(v_carry, fl[24], jr[6]);
        o[6] = v10_softplus(jr[8])  + 0.015f;
        o[7] = v10_softplus(jr[9])  + 0.015f;
        o[8] = v10_softplus(jr[10]) + 0.015f;
        o[9] = 1.0f / (1.0f + expf(-jr[11]));
    }
}

// ============================================================================
// 13. NATIVE SINGLE-GRAPH KERNELS FOR 48-FRAME KinectST-OccNet v11 (32-ch OOF + Capsule + Contact!)
// ============================================================================
__device__ __forceinline__ v10_v3 v11_capsule_push_torso(
    v10_v3 p, v10_v3 p_pelv, v10_v3 ab, float inv_ab2, float r_torso)
{
    const v10_v3 ap = v3_sub(p, p_pelv);
    const float t = fminf(fmaxf(v3_dot(ap, ab) * inv_ab2, 0.10f), 0.92f);
    const v10_v3 c = v3_add(p_pelv, v3_scl(ab, t));
    const v10_v3 d = v3_sub(p, c);
    const float r = sqrtf(v3_dot(d, d) + 1e-4f);
    const float push = v10_softplus((r_torso - r) * 40.0f) * (1.0f / 40.0f);
    return v3_add(p, v3_scl(d, push / r));
}

// Kernel v11-1: Single-launch fused Head MLPs (root_mlp + 4x limb_mlps + 3-bit contact_head + 20x W_j12)!
// Grid: (26, 1, 1), Block: (128, 1, 1):
//   block 0      -> root_mlp: concat(h[18], h[19], h[17], mean(h)) -> 512->128+GELU->23
//   blocks 1..4  -> limb_mlps[0..3]: concat(h[r], h[m], h[e]) -> 384->64+GELU->4
//   block 5      -> contact_head: concat(h[15], h[16], h[18], mean(h)) -> 512->3 + sigmoid
//   blocks 6..25 -> per-joint W_j12[12, 128] @ h[j] + b_j12 -> [20, 12]
extern "C" __global__ __launch_bounds__(128) void k_st_v11_head_mlps_f32(
    const float* __restrict__ H,           // [20, 128]
    const float* __restrict__ W_r0,        // [128, 512]
    const float* __restrict__ b_r0,        // [128]
    const float* __restrict__ W_r2,        // [23, 128]
    const float* __restrict__ b_r2,        // [23]
    const float* __restrict__ W_l0,        // [4, 64, 384]
    const float* __restrict__ b_l0,        // [4, 64]
    const float* __restrict__ W_l2,        // [4, 4, 64]
    const float* __restrict__ b_l2,        // [4, 4]
    const float* __restrict__ W_cnt,       // [3, 512]
    const float* __restrict__ b_cnt,       // [3]
    const float* __restrict__ W_j12,       // [12, 128]
    const float* __restrict__ b_j12,       // [12]
    float* __restrict__ out_cp,            // [23]
    float* __restrict__ out_lp,            // [4, 4]
    float* __restrict__ out_contact,       // [3]
    float* __restrict__ out_j12)           // [20, 12]
{
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;           // 0..127
    const int wid = tid >> 5;              // 0..3
    const int lane = tid & 31;             // 0..31
    __shared__ float sIn[512];
    __shared__ float sHid[128];

    if (bid == 0) {
        sIn[0   + tid] = H[18 * 128 + tid];
        sIn[128 + tid] = H[19 * 128 + tid];
        sIn[256 + tid] = H[17 * 128 + tid];
        float m = 0.0f;
        for (int j = 0; j < 20; ++j) m += H[j * 128 + tid];
        sIn[384 + tid] = m * 0.05f;
        __syncthreads();

        // Coalesced Wave32 GEMV: hold sIn[512] across 32 lanes (4 float4/lane) -> 100% contiguous W_r0 bursts!
        const float4* in4 = reinterpret_cast<const float4*>(sIn);
        const float4 iv0 = in4[0 * 32 + lane];
        const float4 iv1 = in4[1 * 32 + lane];
        const float4 iv2 = in4[2 * 32 + lane];
        const float4 iv3 = in4[3 * 32 + lane];
        for (int r = 0; r < 32; ++r) {
            const int oc = wid + r * 4;
            const float4* w4 = reinterpret_cast<const float4*>(W_r0 + (size_t)oc * 512);
            const float4 w0 = w4[0 * 32 + lane];
            const float4 w1 = w4[1 * 32 + lane];
            const float4 w2 = w4[2 * 32 + lane];
            const float4 w3 = w4[3 * 32 + lane];
            float acc = __fmaf_rn(iv0.x, w0.x, __fmaf_rn(iv0.y, w0.y, __fmaf_rn(iv0.z, w0.z, iv0.w * w0.w)));
            acc = __fmaf_rn(iv1.x, w1.x, __fmaf_rn(iv1.y, w1.y, __fmaf_rn(iv1.z, w1.z, __fmaf_rn(iv1.w, w1.w, acc))));
            acc = __fmaf_rn(iv2.x, w2.x, __fmaf_rn(iv2.y, w2.y, __fmaf_rn(iv2.z, w2.z, __fmaf_rn(iv2.w, w2.w, acc))));
            acc = __fmaf_rn(iv3.x, w3.x, __fmaf_rn(iv3.y, w3.y, __fmaf_rn(iv3.z, w3.z, __fmaf_rn(iv3.w, w3.w, acc))));
            acc = wave32_sum(acc);
            if (lane == 0) sHid[oc] = exact_gelu(acc + b_r0[oc]);
        }
        __syncthreads();

        const float4 hv = reinterpret_cast<const float4*>(sHid)[lane];
        for (int r = 0; r < 6; ++r) {
            const int oc = wid + r * 4;
            if (oc < 23) {
                const float4 wv = reinterpret_cast<const float4*>(W_r2 + (size_t)oc * 128)[lane];
                float o = __fmaf_rn(hv.x, wv.x, __fmaf_rn(hv.y, wv.y, __fmaf_rn(hv.z, wv.z, hv.w * wv.w)));
                o = wave32_sum(o);
                if (lane == 0) out_cp[oc] = o + b_r2[oc];
            }
        }
    } else if (bid <= 4) {
        const int l = bid - 1;
        const int j0 = (l == 0) ? 5 : (l == 1 ? 6 : (l == 2 ? 11 : 12));
        const int j1 = (l == 0) ? 7 : (l == 1 ? 8 : (l == 2 ? 13 : 14));
        const int j2 = (l == 0) ? 9 : (l == 1 ? 10 : (l == 2 ? 15 : 16));
        sIn[0   + tid] = H[j0 * 128 + tid];
        sIn[128 + tid] = H[j1 * 128 + tid];
        sIn[256 + tid] = H[j2 * 128 + tid];
        __syncthreads();

        // Coalesced Wave32 GEMV: all 4 warps active, 3 float4/lane = exact 384 inputs -> 100% contiguous W_l0 bursts!
        const float4* in4 = reinterpret_cast<const float4*>(sIn);
        const float4 iv0 = in4[0 * 32 + lane];
        const float4 iv1 = in4[1 * 32 + lane];
        const float4 iv2 = in4[2 * 32 + lane];
        for (int r = 0; r < 16; ++r) {
            const int oc = wid + r * 4;
            const float4* w4 = reinterpret_cast<const float4*>(W_l0 + ((size_t)l * 64 + oc) * 384);
            const float4 w0 = w4[0 * 32 + lane];
            const float4 w1 = w4[1 * 32 + lane];
            const float4 w2 = w4[2 * 32 + lane];
            float acc = __fmaf_rn(iv0.x, w0.x, __fmaf_rn(iv0.y, w0.y, __fmaf_rn(iv0.z, w0.z, iv0.w * w0.w)));
            acc = __fmaf_rn(iv1.x, w1.x, __fmaf_rn(iv1.y, w1.y, __fmaf_rn(iv1.z, w1.z, __fmaf_rn(iv1.w, w1.w, acc))));
            acc = __fmaf_rn(iv2.x, w2.x, __fmaf_rn(iv2.y, w2.y, __fmaf_rn(iv2.z, w2.z, __fmaf_rn(iv2.w, w2.w, acc))));
            acc = wave32_sum(acc);
            if (lane == 0) sHid[oc] = exact_gelu(acc + b_l0[l * 64 + oc]);
        }
        __syncthreads();

        const float2 hv = reinterpret_cast<const float2*>(sHid)[lane];
        const float2 wv = reinterpret_cast<const float2*>(W_l2 + ((size_t)l * 4 + wid) * 64)[lane];
        const float o = wave32_sum(__fmaf_rn(hv.x, wv.x, hv.y * wv.y));
        if (lane == 0) out_lp[l * 4 + wid] = o + b_l2[l * 4 + wid];
    } else if (bid == 5) {
        sIn[0   + tid] = H[15 * 128 + tid];
        sIn[128 + tid] = H[16 * 128 + tid];
        sIn[256 + tid] = H[18 * 128 + tid];
        float m = 0.0f;
        for (int j = 0; j < 20; ++j) m += H[j * 128 + tid];
        sIn[384 + tid] = m * 0.05f;
        __syncthreads();

        const float4 iv = reinterpret_cast<const float4*>(sIn)[tid];
        #pragma unroll
        for (int oc = 0; oc < 3; ++oc) {
            const float4 wv = reinterpret_cast<const float4*>(W_cnt + (size_t)oc * 512)[tid];
            float p = __fmaf_rn(iv.x, wv.x, __fmaf_rn(iv.y, wv.y, __fmaf_rn(iv.z, wv.z, iv.w * wv.w)));
            p = wave32_sum(p);
            if (lane == 0) sHid[oc * 4 + wid] = p;
        }
        __syncthreads();
        if (tid < 3) {
            const float s = sHid[tid * 4 + 0] + sHid[tid * 4 + 1] + sHid[tid * 4 + 2] + sHid[tid * 4 + 3] + b_cnt[tid];
            out_contact[tid] = 1.0f / (1.0f + expf(-s));
        }
    } else {
        const int j = bid - 6; // 0..19
        sHid[tid] = H[j * 128 + tid];
        __syncthreads();
        const float4 hv = reinterpret_cast<const float4*>(sHid)[lane];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int oc = wid * 3 + r; // 0..11
            const float4 wv = reinterpret_cast<const float4*>(W_j12 + (size_t)oc * 128)[lane];
            float acc = __fmaf_rn(hv.x, wv.x, __fmaf_rn(hv.y, wv.y, __fmaf_rn(hv.z, wv.z, hv.w * wv.w)));
            acc = wave32_sum(acc);
            if (lane == 0) out_j12[j * 12 + oc] = acc + b_j12[oc];
        }
    }
}

// Kernel v11-2: Exact FP32 BioHybrid-OOF v11 Geometric FK + Pelvis-Reach Guard + Torso Camera Recovery +
//               Projected-Ray C1 OOF Frustum Barrier + Torso Ribcage Capsule (Wrists 0.24 / Elbows 0.22) +
//               Analytical 2-Bone Swivel-IK + Stance Foot-Skate Velocity Damping -> out_packed[203]!
// Matches `bio_v11_oof.py` verbatim in 1 Wave32 (`Grid=(1,1,1), Block=(32,1,1)`), 0 B spills across 14 AMD targets!
// Flat const table `C[182]`:
//   [0..161]  exact v10 const table (`bone_min..rest_r4`)
//   [162..181] pelv_reach_lim[20]
extern "C" __global__ __launch_bounds__(32) void k_st_v11_bio_swivel_ik_f32(
    const float* __restrict__ feat,     // [48, 20, in_dim] (in_dim == 32)
    const float* __restrict__ cp,       // [23]
    const float* __restrict__ lp,       // [4, 4]
    const float* __restrict__ j12,      // [20, 12]
    const float* __restrict__ contact,  // [3] = [c_lfoot, c_rfoot, c_seat]
    const float* __restrict__ C,        // [182]
    const int*   __restrict__ par_idx,  // [20]
    float* __restrict__ out_packed,     // [203] = [20, 10] + [3] contact
    int in_dim)
{
    const int lane = threadIdx.x; // 0..31

    __shared__ v10_v3 sPin[20];
    __shared__ v10_v3 sPvis[20];
    __shared__ v10_v3 sSlot[20];
    __shared__ float  sBl[20];
    __shared__ float  sVbase[20];
    __shared__ float  sVelig[20];
    __shared__ float  sGvis[20];
    __shared__ v10_v3 sProot[4];
    __shared__ v10_v3 sPtgt[4];
    __shared__ v10_v3 sAxR[4];
    __shared__ v10_v3 sAxU[4];
    __shared__ v10_v3 sAxF[4];
    __shared__ v10_v3 sFrame[6];   // 0:t_r, 1:t_u, 2:t_f, 3:leg_r, 4:leg_u, 5:leg_f
    __shared__ float  sCA[18];
    __shared__ float  sSA[18];
    __shared__ float  sCam[4];     // 0:cam_x0, 1:cam_y0, 2:cam_z0, 3:cam_valid
    __shared__ v10_v3 sTorsoAB;
    __shared__ float  sInvAB2;
    __shared__ float  sFloorY;

    // 1) Per-joint input prep + vis_base
    if (lane < 20) {
        const float* fl = feat + (47 * 20 + lane) * in_dim;
        sPin[lane] = v3_mk(fl[0], fl[1], fl[2]);
        sBl[lane] = fminf(fmaxf(fl[20], C[lane]), C[20 + lane]);
        const float vis_now = fl[6];
        const float fg_now = fl[8];
        const float so_now = fl[9];
        sVbase[lane] = v10_clamp01((vis_now - 0.75f) * 4.0f) * v10_clamp01(1.0f - fg_now) * v10_clamp01(1.0f - so_now);
    }
    LDS_BARRIER();

    // 2) C1 Kinematic Plausibility Gate (bone-length + frame-jump + v11 pelvis-reach) & visible branch
    if (lane < 20) {
        const float* fl = feat + (47 * 20 + lane) * in_dim;
        const float* fp = feat + (46 * 20 + lane) * in_dim;
        const int par = par_idx[lane];
        const v10_v3 dp = v3_sub(sPin[lane], sPin[par]);
        const float b_obs = sqrtf(v3_dot(dp, dp) + 1e-6f);
        const float bl_j = sBl[lane];
        const float b_hi_lo = 1.45f * bl_j + 0.16f;
        const float b_lo_hi = fmaxf(0.45f * bl_j - 0.12f, 0.0f);
        const float s_hi = 1.0f - v10_smoothstep((b_obs - b_hi_lo) * (1.0f / 0.25f));
        const float s_lo = v10_smoothstep((b_obs - (b_lo_hi - 0.12f)) * (1.0f / 0.12f));
        const float nr_m = C[40 + lane];
        const float s_bone = 1.0f - nr_m * sVbase[par] * (1.0f - s_hi * s_lo);

        const v10_v3 ds = v3_sub(sPin[lane], v3_mk(fp[0], fp[1], fp[2]));
        const float step_d = sqrtf(v3_dot(ds, ds) + 1e-6f);
        const float dt_scale = fminf(fmaxf(fl[11], 1.0f), 3.0f);
        const float step_lim = 0.55f + 0.25f * (dt_scale - 1.0f);
        const float v_prev_clean = v10_clamp01((fp[6] - 0.75f) * 4.0f);
        const float s_jump = 1.0f - v_prev_clean * v10_smoothstep((step_d - step_lim) * (1.0f / 0.25f));

        // v11 NEW: Pelvis-Reach `vis_elig` Sanity Guard
        const v10_v3 dr_p = v3_sub(sPin[lane], sPin[18]);
        const float r_pelv = sqrtf(v3_dot(dr_p, dr_p) + 1e-6f);
        const float s_reach = 1.0f - nr_m * v10_smoothstep((r_pelv - C[162 + lane]) * (1.0f / 0.35f));

        const float ve = sVbase[lane] * s_bone * s_jump * s_reach;
        sVelig[lane] = ve;
        const float g_clean = 1.0f / (1.0f + expf(-j12[lane * 12 + 3]));
        sGvis[lane] = ve * g_clean;
        sPvis[lane] = v3_add(sPin[lane], v3_mk(j12[lane * 12 + 0], j12[lane * 12 + 1], j12[lane * 12 + 2]));
    }
    LDS_BARRIER();

    // 2b) Parallel Wave32 Closed-Form Rigid-Torso Camera Recovery (`torso_cam_mask = {5, 6, 11, 12, 17}`)
    float num_t = 0.0f, den_t = 0.0f;
    if (lane == 5 || lane == 6 || lane == 11 || lane == 12 || lane == 17) {
        const float* fl = feat + (47 * 20 + lane) * in_dim;
        const float* f18 = feat + (47 * 20 + 18) * in_dim;
        const float ru18 = f18[12], rv18 = f18[13];
        const float ru = fl[12], rv = fl[13];
        const v10_v3 dp = v3_sub(sPin[lane], sPin[18]);
        const float au = ru - ru18;
        const float av = rv - rv18;
        const float bu = dp.x - ru * dp.z;
        const float bv = dp.y - rv * dp.z;
        const float wa = sVelig[lane];
        num_t = wa * (au * bu + av * bv);
        den_t = wa * (au * au + av * av);
    }
    const float num_z = wave32_sum(num_t);
    const float den_z = wave32_sum(den_t);
    if (lane == 0) {
        const float* f18 = feat + (47 * 20 + 18) * in_dim;
        const float z_18 = fminf(fmaxf(num_z / (den_z + 1e-4f), 1.0f), 10.0f);
        sCam[0] = f18[12] * z_18 - sPin[18].x;
        sCam[1] = f18[13] * z_18 - sPin[18].y;
        sCam[2] = z_18 - sPin[18].z;
        sCam[3] = ((sVelig[18] > 0.5f) ? 1.0f : 0.0f) * ((den_z > 0.04f) ? 1.0f : 0.0f);
    }
    // 2c) Parallel Core FK trig evaluation across lanes 0..17 (saves 36 VGPRs & speeds up Core FK!)
    if (lane < 18) {
        const float a = C[78 + lane] + C[60 + lane] * tanhf(cp[5 + lane] + C[96 + lane]);
        sCA[lane] = cosf(a);
        sSA[lane] = sinf(a);
    }
    LDS_BARRIER();

    // 3) Lane 0: Pelvis-Z wall barrier + floor_y_est + Gravity-Bounded Upright Core FK + Leg Frame + Torso Capsule Axis
    if (lane == 0) {
        const float* f11 = feat + (47 * 20 + 11) * in_dim;
        const float* f12 = feat + (47 * 20 + 12) * in_dim;
        const float* f17 = feat + (47 * 20 + 17) * in_dim;
        const float* f18 = feat + (47 * 20 + 18) * in_dim;
        const float floor_y_raw = ((sPin[11].y - f11[21]) + (sPin[12].y - f12[21]) + (sPin[18].y - f18[21])) * (1.0f / 3.0f);
        const float z_occ_p = f18[17];
        const float z_occ_n = f17[17];
        const float occ_dur_p = f18[16];
        const float w_wall = f18[8] * f17[8]
            * ((z_occ_p < -0.08f) ? 1.0f : 0.0f)
            * ((z_occ_n < -0.05f) ? 1.0f : 0.0f)
            * ((occ_dur_p > 0.02f) ? 1.0f : 0.0f);
        const float z_floor = z_occ_p + 0.12f;

        const v10_v3 p_pelv_raw = v3_add(v3_scl(sPin[18], sVelig[18]), v3_mk(cp[0], cp[1], cp[2]));
        const float pz_safe = p_pelv_raw.z + w_wall * (v10_softplus((z_floor - p_pelv_raw.z) * 12.0f) * (1.0f / 12.0f));
        const v10_v3 p_pelv = v3_mk(p_pelv_raw.x, p_pelv_raw.y, pz_safe);
        sFloorY = fminf(floor_y_raw, p_pelv_raw.y - 0.25f);

        const float dx = cp[3];
        const float dz = cp[4] - 1.0f;
        const float inv_fn = rsqrtf(dx * dx + dz * dz + 1e-6f);
        const float fx = dx * inv_fn;
        const float fz = dz * inv_fn;
        const v10_v3 f0 = v3_mk(fx, 0.0f, fz);
        const v10_v3 r0 = v3_mk(fz, 0.0f, -fx);
        const v10_v3 u0 = v3_mk(0.0f, 1.0f, 0.0f);

        const v10_v3 u1 = v3_add(v3_scl(u0, sCA[0]), v3_scl(f0, sSA[0]));
        const v10_v3 f1 = v3_add(v3_scl(u0, -sSA[0]), v3_scl(f0, sCA[0]));
        const v10_v3 e_u = v3_add(v3_scl(u1, sCA[1]), v3_scl(r0, sSA[1]));
        const v10_v3 e_r = v3_add(v3_scl(u1, -sSA[1]), v3_scl(r0, sCA[1]));
        const v10_v3 e_f = f1;

        const v10_v3 u_sp1 = v3_norm3(v3_add(v3_add(v3_scl(e_u, sCA[2] * sCA[3]), v3_scl(e_f, sSA[2])), v3_scl(e_r, sSA[3])));
        const v10_v3 p_19 = v3_add(p_pelv, v3_scl(u_sp1, sBl[19]));

        const v10_v3 r1 = v3_add(v3_scl(e_r, sCA[4]), v3_scl(e_f, sSA[4]));
        const v10_v3 f1_t = v3_add(v3_scl(e_r, -sSA[4]), v3_scl(e_f, sCA[4]));
        const v10_v3 u2 = v3_add(v3_scl(e_u, sCA[5]), v3_scl(f1_t, sSA[5]));
        const v10_v3 t_u = v3_add(v3_scl(u2, sCA[6]), v3_scl(r1, sSA[6]));
        const v10_v3 t_r = v3_add(v3_scl(u2, -sSA[6]), v3_scl(r1, sCA[6]));
        const v10_v3 t_f = v3_norm3(v3_cross(t_r, t_u));
        const v10_v3 p_17 = v3_add(p_19, v3_scl(t_u, sBl[17]));

        const v10_v3 hr1 = v3_add(v3_scl(t_r, sCA[7]), v3_scl(t_f, sSA[7]));
        const v10_v3 hf1 = v3_add(v3_scl(t_r, -sSA[7]), v3_scl(t_f, sCA[7]));
        const v10_v3 hu2 = v3_add(v3_scl(t_u, sCA[8]), v3_scl(hf1, sSA[8]));
        const v10_v3 h_u = v3_add(v3_scl(hu2, sCA[9]), v3_scl(hr1, sSA[9]));
        const v10_v3 h_r = v3_add(v3_scl(hu2, -sSA[9]), v3_scl(hr1, sCA[9]));
        const v10_v3 h_f = v3_norm3(v3_cross(h_r, h_u));

        const v10_v3 d0 = v3_norm3(v3_add(v3_scl(h_u, 0.953f), v3_scl(h_f, 0.303f)));
        const v10_v3 d1 = v3_norm3(v3_add(v3_scl(h_r, -0.832f), v3_scl(h_u, 0.555f)));
        const v10_v3 d2 = v3_norm3(v3_add(v3_scl(h_r, 0.832f), v3_scl(h_u, 0.555f)));
        const v10_v3 d3 = v3_norm3(v3_add(v3_scl(h_r, -0.832f), v3_scl(h_f, -0.555f)));
        const v10_v3 d4 = v3_norm3(v3_add(v3_scl(h_r, 0.832f), v3_scl(h_f, -0.555f)));

        const v10_v3 p_0 = v3_add(p_17, v3_scl(d0, sBl[0]));
        const v10_v3 p_1 = v3_add(p_0, v3_scl(d1, sBl[1]));
        const v10_v3 p_2 = v3_add(p_0, v3_scl(d2, sBl[2]));
        const v10_v3 p_3 = v3_add(p_1, v3_scl(d3, sBl[3]));
        const v10_v3 p_4 = v3_add(p_2, v3_scl(d4, sBl[4]));

        const v10_v3 lr0 = v3_norm3(v3_add(v3_add(v3_scl(t_r, -(sCA[10] * sCA[11])), v3_scl(t_u, sSA[10])), v3_scl(t_f, sSA[11])));
        const v10_v3 lr1 = v3_norm3(v3_add(v3_add(v3_scl(t_r,  (sCA[12] * sCA[13])), v3_scl(t_u, sSA[12])), v3_scl(t_f, sSA[13])));
        const v10_v3 lr2 = v3_norm3(v3_add(v3_add(v3_scl(e_r, -(sCA[14] * sCA[15])), v3_scl(e_u, sSA[14])), v3_scl(e_f, sSA[15])));
        const v10_v3 lr3 = v3_norm3(v3_add(v3_add(v3_scl(e_r,  (sCA[16] * sCA[17])), v3_scl(e_u, sSA[16])), v3_scl(e_f, sSA[17])));

        sSlot[0] = p_0; sSlot[1] = p_1; sSlot[2] = p_2; sSlot[3] = p_3; sSlot[4] = p_4;
        sSlot[5] = v3_add(p_17, v3_scl(lr0, sBl[5]));
        sSlot[6] = v3_add(p_17, v3_scl(lr1, sBl[6]));
        sSlot[11] = v3_add(p_pelv, v3_scl(lr2, sBl[11]));
        sSlot[12] = v3_add(p_pelv, v3_scl(lr3, sBl[12]));
        sSlot[17] = p_17; sSlot[18] = p_pelv; sSlot[19] = p_19;

        const v10_v3 ab_torso = v3_sub(p_17, p_pelv);
        sTorsoAB = ab_torso;
        sInvAB2 = 1.0f / fmaxf(v3_dot(ab_torso, ab_torso), 1e-4f);

        float wg = v10_clamp01((e_u.y - 0.25f) * (1.0f / 0.35f));
        wg = wg * wg * (3.0f - 2.0f * wg);
        const v10_v3 leg_u = v3_norm3(v3_add(v3_scl(u0, wg), v3_scl(e_u, 1.0f - wg)));
        const v10_v3 leg_r = v3_norm3(v3_sub(e_r, v3_scl(leg_u, v3_dot(e_r, leg_u))));
        const v10_v3 leg_f = v3_norm3(v3_cross(leg_r, leg_u));

        sFrame[0] = t_r;   sFrame[1] = t_u;   sFrame[2] = t_f;
        sFrame[3] = leg_r; sFrame[4] = leg_u; sFrame[5] = leg_f;
    }
    LDS_BARRIER();

    // 4) Lanes 0..3: 4-Limb Anchor + Rest + Workspace Bounding + OOF Barrier + Wrist Capsule(0.24) + Ankle Floor
    if (lane < 4) {
        const int rj = (lane == 0) ? 5 : (lane == 1 ? 6 : (lane == 2 ? 11 : 12));
        const int mj = (lane == 0) ? 7 : (lane == 1 ? 8 : (lane == 2 ? 13 : 14));
        const int ej = (lane == 0) ? 9 : (lane == 1 ? 10 : (lane == 2 ? 15 : 16));
        const float gvr = sGvis[rj];
        const v10_v3 p_root = v3_add(v3_scl(sPvis[rj], gvr), v3_scl(sSlot[rj], 1.0f - gvr));
        sProot[lane] = p_root;

        const v10_v3 ax_r = (lane == 0) ? v3_scl(sFrame[0], -1.0f) : (lane == 1 ? sFrame[0] : (lane == 2 ? v3_scl(sFrame[3], -1.0f) : sFrame[3]));
        const v10_v3 ax_u = (lane < 2) ? sFrame[1] : sFrame[4];
        const v10_v3 ax_f = (lane < 2) ? sFrame[2] : sFrame[5];
        sAxR[lane] = ax_r; sAxU[lane] = ax_u; sAxF[lane] = ax_f;

        const float r_max = sBl[mj] + sBl[ej];
        const v10_v3 rest = v3_add(v3_sub(p_root, v3_scl(ax_u, r_max * C[154 + lane])), v3_scl(ax_r, C[158 + lane]));
        const float gve = sGvis[ej];
        const v10_v3 p_raw = v3_add(
            v3_add(v3_scl(sPvis[ej], gve), v3_scl(rest, 1.0f - gve)),
            v3_mk(lp[lane * 4 + 0], lp[lane * 4 + 1], lp[lane * 4 + 2]));
        const v10_v3 d4 = v3_sub(p_raw, p_root);
        const float xl = v10_smooth_clamp(v3_dot(d4, ax_r), C[126 + lane] * r_max, C[130 + lane] * r_max);
        const float yu = v10_smooth_clamp(v3_dot(d4, ax_u), C[134 + lane] * r_max, C[138 + lane] * r_max);
        const float zf = v10_smooth_clamp(v3_dot(d4, ax_f), C[142 + lane] * r_max, C[146 + lane] * r_max);
        const v10_v3 dc = v3_add(v3_add(v3_scl(ax_r, xl), v3_scl(ax_u, yu)), v3_scl(ax_f, zf));
        const float rn = sqrtf(v3_dot(dc, dc) + 1e-6f);
        const float rm = C[150 + lane] * r_max;
        const float rc = rm - v10_softplus((rm - rn) * 18.0f) * (1.0f / 18.0f);
        v10_v3 p_tgt = v3_add(p_root, v3_scl(dc, rc / rn));

        // 4b) v11 NEW: Projected-Ray C1 Inverse-Visibility OOF Frustum Barrier BEFORE Capsule/Floor/Swivel-IK
        const float* fe = feat + (47 * 20 + ej) * in_dim;
        const float is_occ_e = (fe[6] < 0.1f) ? 1.0f : 0.0f;
        const float u_s = fe[27];
        const float v_s = fe[28];
        const float w_oof_u = is_occ_e * ((fe[25] > 0.0f) ? 1.0f : 0.0f) * fabsf(u_s) * sCam[3];
        const float w_oof_v = is_occ_e * ((fe[26] > 0.0f) ? 1.0f : 0.0f) * fabsf(v_s) * sCam[3];
        const float z_e = fmaxf(sCam[2] + p_tgt.z, 0.75f);
        const float u_proj = (sCam[0] + p_tgt.x) / z_e;
        const float v_proj = (sCam[1] + p_tgt.y) / z_e;
        p_tgt.x = p_tgt.x + w_oof_u * u_s * z_e * (v10_softplus(((320.0f / 525.0f) - u_s * u_proj) * 24.0f) * (1.0f / 24.0f));
        p_tgt.y = p_tgt.y - w_oof_v * v_s * z_e * (v10_softplus(((240.0f / 525.0f) + v_s * v_proj) * 24.0f) * (1.0f / 24.0f));

        // 4c) v11 NEW: Torso Ribcage Capsule Clearance on Wrists (R=0.24) + Floor Clearance on Ankles
        if (lane < 2) {
            p_tgt = v11_capsule_push_torso(p_tgt, sSlot[18], sTorsoAB, sInvAB2, 0.24f);
        } else {
            p_tgt.y = p_tgt.y + v10_softplus((sFloorY - p_tgt.y) * 40.0f) * (1.0f / 40.0f);
        }
        sPtgt[lane] = p_tgt;
    }
    LDS_BARRIER();

    // 5) Lane 0: C1 Bilateral Ankle Separation BEFORE Swivel-IK
    if (lane == 0) {
        const v10_v3 dan = v3_sub(sPtgt[3], sPtgt[2]);
        const float d_an = sqrtf(v3_dot(dan, dan) + 1e-6f);
        const float push_an = v10_softplus((0.14f - d_an) * 40.0f) * (0.5f / 40.0f);
        const v10_v3 leg_r = sFrame[3];
        sPtgt[2] = v3_sub(sPtgt[2], v3_scl(leg_r, push_an));
        sPtgt[3] = v3_add(sPtgt[3], v3_scl(leg_r, push_an));
    }
    LDS_BARRIER();

    // 6) Lanes 0..3: Analytical 2-Bone Law-of-Cosines Swivel-IK + v11 Elbow Torso Capsule (R=0.22)
    if (lane < 4) {
        const int mj = (lane == 0) ? 7 : (lane == 1 ? 8 : (lane == 2 ? 13 : 14));
        const int ej = (lane == 0) ? 9 : (lane == 1 ? 10 : (lane == 2 ? 15 : 16));
        const float l1 = sBl[mj];
        const float l2 = sBl[ej];
        const v10_v3 p_root = sProot[lane];
        const v10_v3 p_tgt = sPtgt[lane];
        const v10_v3 v = v3_sub(p_tgt, p_root);
        const float d = sqrtf(v3_dot(v, v) + 1e-8f);

        const float d_min_lim = sqrtf(fmaxf(l1 * l1 + l2 * l2 + 2.0f * l1 * l2 * C[118 + lane], 1e-6f));
        const float d_max_lim = sqrtf(fmaxf(l1 * l1 + l2 * l2 + 2.0f * l1 * l2 * C[114 + lane], 1e-6f));
        const float d_abs_min = fabsf(l1 - l2) + 0.008f;
        const float d_abs_max = (l1 + l2) * 0.9996f;
        const float d_lo = fmaxf(d_min_lim, d_abs_min);
        const float d_hi = fmaxf(d_lo + 1e-4f, fminf(d_max_lim, d_abs_max));
        const float d_eff = fminf(fmaxf(d, d_lo), d_hi);

        const v10_v3 down_b = v3_mk(0.0f, -1.0f, 0.0f);
        const v10_v3 x_vec = v3_mk(1.0f, 0.0f, 0.0f);
        const float w_d = v10_smoothstep((d - 1e-4f) * (1.0f / 0.015f));
        const float inv_dc = 1.0f / fmaxf(d, 1e-4f);
        const v10_v3 u = v3_norm3(v3_add(v3_scl(v, w_d * inv_dc), v3_scl(down_b, 1.0f - w_d)));
        const v10_v3 p_end = v3_add(p_root, v3_scl(u, d_eff));

        v10_v3 pole_ref;
        if (lane == 0) {
            pole_ref = v3_norm3(v3_add(v3_add(v3_scl(sFrame[2], -0.55f), v3_scl(sFrame[1], -0.55f)), v3_scl(sFrame[0], -0.62f)));
        } else if (lane == 1) {
            pole_ref = v3_norm3(v3_add(v3_add(v3_scl(sFrame[2], -0.55f), v3_scl(sFrame[1], -0.55f)), v3_scl(sFrame[0],  0.62f)));
        } else {
            pole_ref = sFrame[5];
        }
        const v10_v3 fb_orth = sAxR[lane];
        const v10_v3 p_orth = v3_sub(pole_ref, v3_scl(u, v3_dot(pole_ref, u)));
        const float p_n2 = v3_dot(p_orth, p_orth);
        const v10_v3 fb = v3_sub(fb_orth, v3_scl(u, v3_dot(fb_orth, u)));
        const float fb_n2 = v3_dot(fb, fb);
        const v10_v3 fb_alt1 = v3_cross(u, down_b);
        const float fa1_n2 = v3_dot(fb_alt1, fb_alt1);
        const v10_v3 fb_alt2 = v3_cross(u, x_vec);
        const float w_fa = v10_smoothstep((fa1_n2 - 1e-4f) * (1.0f / 0.02f));
        const v10_v3 fb_alt = v3_norm3(v3_add(fb_alt1, v3_scl(v3_norm3(fb_alt2), (1.0f - w_fa) * 0.25f)));
        const float w_fb0 = v10_smoothstep((fb_n2 - 1e-4f) * (1.0f / 0.02f));
        const v10_v3 fb_u = v3_norm3(v3_add(fb, v3_scl(fb_alt, (1.0f - w_fb0) * 0.25f)));
        const float w_po = v10_smoothstep((p_n2 - 1e-4f) * (1.0f / (0.04f - 1e-4f)));
        const v10_v3 p_orth_safe = v3_add(p_orth, v3_scl(fb_u, (1.0f - w_po) * 0.25f));

        const v10_v3 b0 = v3_norm3(p_orth_safe);
        const v10_v3 b1 = v3_norm3(v3_cross(u, b0));
        const float phi = C[122 + lane] * tanhf(lp[lane * 4 + 3]);
        const v10_v3 b_phi = v3_add(v3_scl(b0, cosf(phi)), v3_scl(b1, sinf(phi)));

        const float a = (l1 * l1 + d_eff * d_eff - l2 * l2) / (2.0f * d_eff);
        const float h = sqrtf(fmaxf(l1 * l1 - a * a, 1e-5f));
        v10_v3 p_mid = v3_add(v3_add(p_root, v3_scl(u, a)), v3_scl(b_phi, h));
        if (lane < 2) {
            p_mid = v11_capsule_push_torso(p_mid, sSlot[18], sTorsoAB, sInvAB2, 0.22f);
        }
        sSlot[mj] = p_mid;
        sSlot[ej] = p_end;
    }
    LDS_BARRIER();

    // 7) Lane 0: C1 Bilateral Knee Separation
    if (lane == 0) {
        const v10_v3 dkn = v3_sub(sSlot[14], sSlot[13]);
        const float d_kn = sqrtf(v3_dot(dkn, dkn) + 1e-6f);
        const float push_kn = v10_softplus((0.13f - d_kn) * 40.0f) * (0.5f / 40.0f);
        const v10_v3 leg_r = sFrame[3];
        sSlot[13] = v3_sub(sSlot[13], v3_scl(leg_r, push_kn));
        sSlot[14] = v3_add(sSlot[14], v3_scl(leg_r, push_kn));
    }
    LDS_BARRIER();

    // 8) Lanes 0..19: Hybrid Visible-Skip Fusion + Floor Guard + Foot-Skate Vel Damping + Sigma/Conf -> out_packed[203]
    if (lane < 20) {
        const float gv = sGvis[lane];
        v10_v3 pos = v3_add(v3_scl(sPvis[lane], gv), v3_scl(sSlot[lane], 1.0f - gv));
        if (lane >= 13 && lane <= 16) {
            pos.y = pos.y + v10_softplus((sFloorY - pos.y) * 40.0f) * (1.0f / 40.0f);
        }
        const float* fl = feat + (47 * 20 + lane) * in_dim;
        const float* jr = j12 + lane * 12;
        const float v_carry = (1.0f / (1.0f + expf(-jr[7]))) * (1.0f - sVelig[lane]);
        float damp = 1.0f;
        if (lane == 15) damp = 1.0f - 0.75f * contact[0];
        else if (lane == 16) damp = 1.0f - 0.75f * contact[1];
        float* o = out_packed + lane * 10;
        o[0] = pos.x;
        o[1] = pos.y;
        o[2] = pos.z;
        o[3] = __fmaf_rn(v_carry, fl[22], jr[4]) * damp;
        o[4] = __fmaf_rn(v_carry, fl[23], jr[5]) * damp;
        o[5] = __fmaf_rn(v_carry, fl[24], jr[6]) * damp;
        o[6] = v10_softplus(jr[8])  + 0.015f;
        o[7] = v10_softplus(jr[9])  + 0.015f;
        o[8] = v10_softplus(jr[10]) + 0.015f;
        o[9] = 1.0f / (1.0f + expf(-jr[11]));
    }
    if (lane < 3) {
        out_packed[200 + lane] = contact[lane];
    }
}
"""


# ============================================================================
# 2. DYNAMIC AMD HIP & NVIDIA CUDA RUNTIME WRAPPERS + PERSISTENT BINARY CACHE
# ============================================================================
# ============================================================================
# 2a. ChronoEngine v0.1.0 Runtime Primitives (100% Standalone Fallback Safe)
# ============================================================================
class _ScopedWinHighResTimer:
    """Sanctioned Windows `winmm.dll` `timeBeginPeriod(1)` / `timeEndPeriod(1)` RAII guard.

    Mirrors `ChronoEngine`'s `chrono_win_queue.hpp` `ScopedWinHighResTimer` so `sync_mode="yield"`
    wakeups never quantize to Windows' default 15.625 ms (64 Hz) scheduler timer tick.
    """

    def __init__(self, period_ms: int = 1) -> None:
        self._period_ms = max(1, int(period_ms))
        self._lock = threading.Lock()
        self._refcount = 0
        self._winmm: Any = None
        self._begin: Any = None
        self._end: Any = None
        self._active = False
        atexit.register(self.release_all)

    @property
    def active(self) -> bool:
        return self._active

    def acquire(self) -> bool:
        if sys.platform != "win32":
            return False
        with self._lock:
            if self._active:
                self._refcount += 1
                return True
            try:
                if self._winmm is None:
                    winmm = ctypes.WinDLL("winmm.dll")
                    winmm.timeBeginPeriod.argtypes = [ctypes.c_uint]
                    winmm.timeBeginPeriod.restype = ctypes.c_uint
                    winmm.timeEndPeriod.argtypes = [ctypes.c_uint]
                    winmm.timeEndPeriod.restype = ctypes.c_uint
                    self._winmm = winmm
                    self._begin = winmm.timeBeginPeriod
                    self._end = winmm.timeEndPeriod
                if int(self._begin(self._period_ms)) == 0:
                    self._active = True
                    self._refcount = 1
                    return True
            except Exception:
                pass
            return False

    def release(self) -> None:
        if sys.platform != "win32":
            return
        with self._lock:
            if not self._active:
                return
            self._refcount = max(0, self._refcount - 1)
            if self._refcount == 0:
                try:
                    if self._end is not None:
                        self._end(self._period_ms)
                except Exception:
                    pass
                self._active = False

    def release_all(self) -> None:
        if sys.platform != "win32":
            return
        with self._lock:
            if self._active:
                try:
                    if self._end is not None:
                        self._end(self._period_ms)
                except Exception:
                    pass
                self._active = False
                self._refcount = 0


_WIN_HIRES_TIMER = _ScopedWinHighResTimer(period_ms=1)


def _check_wddm_rocm_safety(device_id: int) -> dict[str, Any]:
    """Check Windows DirectML + ROCm-HIP collision safety via `gpu_autotune` (100% standalone fallback)."""
    dev_i = int(device_id)
    try:
        from gpu_autotune import check_wddm_directml_safety

        return dict(check_wddm_directml_safety(device_id=dev_i))
    except Exception:
        pass
    if sys.platform != "win32":
        return {"platform": sys.platform, "device_id": dev_i, "directml_loaded": False, "safe_for_rocm_dgpu": True, "recommendation": "Safe"}
    dml_loaded = False
    try:
        k32 = ctypes.windll.kernel32
        k32.GetModuleHandleA.argtypes = [ctypes.c_char_p]
        k32.GetModuleHandleA.restype = ctypes.c_void_p
        dml_loaded = bool(
            k32.GetModuleHandleA(b"DirectML.dll")
            or k32.GetModuleHandleA(b"onnxruntime_providers_dml.dll")
        )
    except Exception:
        dml_loaded = False
    safe = not (dml_loaded and dev_i == 0)
    return {
        "platform": "win32",
        "device_id": dev_i,
        "directml_loaded": dml_loaded,
        "safe_for_rocm_dgpu": safe,
        "recommendation": (
            "DirectML is loaded in this process; avoid initializing ROCm HIP on device_id=0 simultaneously."
            if not safe
            else "Safe to run ROCm HIP."
        ),
    }


def _audit_hsaco_optional(path: Path) -> dict[str, Any] | None:
    """Optional zero-GPU static HSACO register/spill audit via `gpu_autotune.audit_hsaco_file`."""
    try:
        from gpu_autotune import audit_hsaco_file

        return dict(audit_hsaco_file(path))
    except Exception:
        return None


def _lookup_gemm_tile_override(arch_name: str, m: int, n: int, k: int) -> tuple[int, int] | None:
    """Read optional persisted `(bm, bn)` GEMM tile override from `~/.cache/chrono/gemm_autotune.json`."""
    try:
        from gpu_autotune import load_gemm_autotune_cache

        cache = load_gemm_autotune_cache()
        entry = cache.get(f"{arch_name.lower()}|{int(m)}x{int(n)}x{int(k)}")
        if isinstance(entry, dict) and "bm" in entry and "bn" in entry:
            pair = (int(entry["bm"]), int(entry["bn"]))
            if pair in ((32, 32), (32, 64), (64, 64), (96, 64), (128, 64)):
                return pair
    except Exception:
        pass
    return None


def save_vitpose_gemm_autotune(
    arch_name: str,
    m: int,
    n: int,
    k: int,
    bm: int,
    bn: int,
    bk: int = 32,
    tflops_measured: float = 0.0,
    path: Path | None = None,
) -> Path | None:
    """Persist a measured ViTPose GEMM tile into `~/.cache/chrono/gemm_autotune.json` (no-op if unavailable)."""
    try:
        from gpu_autotune import GemmTileConfig, save_gemm_autotune_cache

        a = arch_name.lower()
        isa_path = (
            "v_dot2c_f32_f16"
            if a.startswith("gfx103")
            else ("wmma_f16" if a.startswith(("gfx11", "gfx12")) else ("mfma_f16" if a.startswith("gfx9") else "mma_sync_tc"))
        )
        cfg = GemmTileConfig(
            bm=int(bm),
            bn=int(bn),
            bk=int(bk),
            lds_pad=4,
            vec_width=4,
            isa_path=isa_path,
            tflops_measured=float(tflops_measured),
        )
        return save_gemm_autotune_cache(arch_name, int(m), int(n), int(k), cfg, path=path)
    except Exception:
        return None


def audit_compiled_hsaco(device_id: int = 0) -> dict[str, Any] | None:
    """Return static register/spill audit of the active `_HipRuntime(device_id)` HSACO (0% GPU compute)."""
    rt = _HipRuntime._instances.get(int(device_id))
    if rt is None:
        return None
    if rt.last_hsaco_audit is None and rt.last_hsaco_path is not None and rt.last_hsaco_path.exists():
        rt.last_hsaco_audit = _audit_hsaco_optional(rt.last_hsaco_path)
    return rt.last_hsaco_audit


def get_chrono_dropin_shim(lib_path: str | Path | None = None) -> Any | None:
    """Optional `ChronoEngine v0.1.1+` `ChronoDropInShim` runtime bridge (cuGraph*, flush_stream, PTX->RDNA2).

    Returns a live `ChronoDropInShim` instance when `phystools-chrono-engine` and its native
    `chrono_dropin_shim` library are available, or `None` cleanly when absent (zero hard dep).
    """
    try:
        try:
            from chronologic_engine import ChronoDropInShim
        except Exception:
            from chrono_engine import ChronoDropInShim

        return ChronoDropInShim(lib_path=lib_path)
    except Exception:
        return None


def inspect_hsaco_elf_via_shim(path: str | Path) -> dict[str, Any] | None:
    """Inspect a compiled ELF64 `.hsaco` via `ChronoDropInShim.parse_hsaco_elf` (0% GPU touch)."""
    shim = get_chrono_dropin_shim()
    if shim is None or not hasattr(shim, "parse_hsaco_elf"):
        return None
    try:
        info = shim.parse_hsaco_elf(Path(path).read_bytes())
        return info.to_dict() if hasattr(info, "to_dict") else dict(info.__dict__)
    except Exception:
        return None


def translate_ptx_to_rdna2_hsaco(
    ptx_source: str,
    *,
    arch: str = "gfx1032",
    block_size: int = 256,
) -> bytes | None:
    """Optional zero-SDK NVIDIA PTX -> AMD RDNA2 binary `.hsaco` compiler via `ChronoEngine v0.1.1+`."""
    try:
        try:
            from chronologic_engine.isa.ptx_to_rdna2 import translate_ptx_to_rdna2_hsaco as _ce_ptx2rdna2
        except Exception:
            from chrono_engine.isa.ptx_to_rdna2 import translate_ptx_to_rdna2_hsaco as _ce_ptx2rdna2

        return bytes(_ce_ptx2rdna2(ptx_source, arch=arch, block_size=int(block_size)))
    except Exception:
        return None


class _HipRuntime:
    """Zero-dependency dynamic `amdhip64_6` + cached `hiprtc` compiler (dGPU + Ryzen APU iGPU safe!)."""

    _instances: dict[int, _HipRuntime] = {}

    def __init__(self, device_id: int = 0) -> None:
        self.backend = "rocm"
        self.device_id = int(device_id)
        self.lock = threading.Lock()
        self.faulted = False
        self._timer_acquired = False
        self.last_hsaco_path: Path | None = None
        self.last_hsaco_audit: dict[str, Any] | None = None
        self.wddm_safety = _check_wddm_rocm_safety(self.device_id)
        if not self.wddm_safety.get("safe_for_rocm_dgpu", True) and os.environ.get("CHRONO_ALLOW_MIXED_DML") != "1":
            msg = (
                f"[Chrono WDDM Guard] WARNING: {self.wddm_safety.get('recommendation', '')} "
                f"(device_id={self.device_id})"
            )
            if os.environ.get("CHRONO_STRICT_WDDM_GUARD") == "1":
                raise RuntimeError(msg)
            sys.stderr.write(msg + "\n")
        self.hip = None
        self._chrono_shim = None
        self.using_chrono_dropin_shim = False
        # Prefer ChronoEngine v0.1.3+ lock-free CUDA/ROCm drop-in shim when available (4.25 us/launch, WDDM-safe!)
        if os.environ.get("KONONECT_DISABLE_CHRONO_SHIM") != "1":
            try:
                try:
                    from chronologic_engine.dropin import ChronoDropInShim, default_shim_lib_path
                except Exception:
                    from chrono_engine.dropin import ChronoDropInShim, default_shim_lib_path

                if default_shim_lib_path().exists():
                    shim = ChronoDropInShim()
                    if hasattr(shim.cdll, "hipInit") and hasattr(shim.cdll, "hipModuleLaunchKernel"):
                        # Keep direct amdhip64_6 for device properties/events if shim lacks hipEventQuery
                        self._chrono_shim = shim
                        self.using_chrono_dropin_shim = True
            except Exception:
                self._chrono_shim = None
                self.using_chrono_dropin_shim = False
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
        assert h.hipGetDeviceCount(ctypes.byref(cnt)) == 0 and cnt.value > self.device_id
        assert h.hipSetDevice(self.device_id) == 0

        # Query exact GCN/RDNA/CDNA/APU arch & live silicon metrics (with Chrono ROCm 7 ABI safety guard!)
        getp = getattr(h, "hipGetDevicePropertiesR0600", None) or getattr(h, "hipGetDeviceProperties")
        buf = ctypes.create_string_buffer(4096)
        assert getp(buf, self.device_id) == 0
        self.device_name = buf.value.decode("utf-8", "ignore").strip()
        idx = buf.raw.find(b"gfx")
        self.arch = buf.raw[idx : idx + 16].split(b"\x00")[0].split(b":")[0].decode("ascii", "ignore") if idx >= 0 else "gfx1032"
        self.cu_count = 32
        self.warp_size = 64 if self.arch.startswith(("gfx90", "gfx94", "gfx95")) else 32
        self.clock_mhz = 0
        self.is_igpu = self.arch.startswith(_AMD_APU_PREFIXES) or any(
            t in self.device_name.lower() for t in ("680m", "780m", "890m", "8060s", "radeon(tm) graphics")
        )
        safe_rocm6 = hasattr(h, "hipDeviceGetAttribute")
        if hasattr(h, "hipRuntimeGetVersion"):
            h.hipRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
            rv = ctypes.c_int(0)
            if h.hipRuntimeGetVersion(ctypes.byref(rv)) == 0 and rv.value > 0:
                safe_rocm6 = safe_rocm6 and ((rv.value // 10000000) < 7)
        if safe_rocm6:
            h.hipDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            v = ctypes.c_int(0)
            if h.hipDeviceGetAttribute(ctypes.byref(v), 63, self.device_id) == 0 and v.value > 0:
                self.cu_count = v.value * 2 if self.arch.startswith(("gfx10", "gfx11", "gfx12")) else v.value
            if h.hipDeviceGetAttribute(ctypes.byref(v), 87, self.device_id) == 0 and v.value in (32, 64):
                self.warp_size = v.value
            if h.hipDeviceGetAttribute(ctypes.byref(v), 5, self.device_id) == 0 and v.value > 0:
                self.clock_mhz = v.value // 1000
            if h.hipDeviceGetAttribute(ctypes.byref(v), 16, self.device_id) == 0 and v.value == 1:
                self.is_igpu = True

        # On Windows integrated APUs, default to WDDM-safe 'yield' with 40 ms SwitchToThread window
        # and ChronoEngine-style 1 ms winmm high-resolution timer guard so sleeps never quantize to 15.625 ms!
        self.sync_mode = "yield" if (self.is_igpu and sys.platform == "win32") else "fast"
        self._yield_spin_limit_s = 0.040 if self.is_igpu else 0.025
        if self.sync_mode == "yield":
            self._timer_acquired = _WIN_HIRES_TIMER.acquire()

        # Use hipStreamNonBlocking (1) + hipEventDisableTiming (2) so Windows WDDM never busy-spins or deadlocks!
        self.stream = ctypes.c_void_p()
        if hasattr(h, "hipStreamCreateWithFlags"):
            assert h.hipStreamCreateWithFlags(ctypes.byref(self.stream), 1) == 0
        else:
            assert h.hipStreamCreate(ctypes.byref(self.stream)) == 0
        self.sync_event = ctypes.c_void_p()
        assert h.hipEventCreateWithFlags(ctypes.byref(self.sync_event), 2) == 0
        self._switch_to_thread = (
            getattr(ctypes.windll.kernel32, "SwitchToThread", None) if sys.platform == "win32" else None
        )
        self.mod = ctypes.c_void_p()
        self.funcs: dict[str, ctypes.c_void_p] = {}
        self._load_or_compile_hsaco()

    def activate(self) -> None:
        """Bind calling thread to this HIP device (immune to external hipSetDevice changes across dGPU + iGPU!)."""
        rc = self.hip.hipSetDevice(self.device_id)
        if rc != 0:
            self.check_rc(rc, f"hipSetDevice({self.device_id})")

    def check_rc(self, rc: int, op: str) -> None:
        if rc != 0:
            self.faulted = True
            raise RuntimeError(f"HIP {op} failed (rc={rc}); latching fault to protect GPU driver")

    def set_sync_mode(self, mode: str) -> None:
        new_mode = "yield" if mode == "yield" else "fast"
        if new_mode == "yield" and not self._timer_acquired:
            self._timer_acquired = _WIN_HIRES_TIMER.acquire()
        elif new_mode == "fast" and self._timer_acquired:
            _WIN_HIRES_TIMER.release()
            self._timer_acquired = False
        self.sync_mode = new_mode

    def sync_nonstall(self, stream: ctypes.c_void_p | None = None, timeout_s: float = 0.50) -> None:
        """GPU stream sync: direct hipStreamSynchronize in 'fast' mode or SwitchToThread watchdog in 'yield' mode."""
        if self.faulted:
            raise RuntimeError("HIP runtime is faulted; refusing GPU sync")
        self.activate()
        st = self.stream if stream is None else stream
        if self.sync_mode == "fast":
            rc = self.hip.hipStreamSynchronize(st)
            self.check_rc(rc, "hipStreamSynchronize")
            return
        rc = self.hip.hipEventRecord(self.sync_event, st)
        self.check_rc(rc, "hipEventRecord")
        t0 = time.perf_counter()
        sw = self._switch_to_thread
        sched_yield = getattr(os, "sched_yield", None)
        spin_lim = self._yield_spin_limit_s
        # On discrete GPUs, avoid Windows SwitchToThread() 0.3-1.0ms oversleep during fast <6ms graphs while
        # preserving the full non-blocking hipEventQuery + watchdog WDDM TDR guard (keep immediate yield on iGPUs!).
        tight_lim = 0.0 if self.is_igpu else 0.006
        while True:
            q = self.hip.hipEventQuery(self.sync_event)
            if q == 0:  # hipSuccess
                return
            if q != 600:  # 600 == hipErrorNotReady
                self.faulted = True
                raise RuntimeError(f"HIP hipEventQuery failed (rc={q}); halting GPU submissions")
            elapsed = time.perf_counter() - t0
            if elapsed > timeout_s:
                self.faulted = True
                raise TimeoutError(
                    f"HIP GPU watchdog timeout (>{timeout_s * 1000:.0f} ms); halting GPU submissions to prevent WDDM TDR"
                )
            if elapsed < tight_lim:
                continue
            if elapsed < spin_lim:
                if sw is not None:
                    sw()
                elif sched_yield is not None:
                    sched_yield()
            else:
                time.sleep(0.0005)

    @classmethod
    def get(cls, device_id: int = 0) -> _HipRuntime:
        if device_id not in cls._instances:
            cls._instances[device_id] = cls(device_id=device_id)
        return cls._instances[device_id]

    def _compile_flags(self) -> list[bytes]:
        flags = [f"--offload-arch={self.arch}".encode("ascii"), b"-O3", b"-ffp-contract=fast"]
        if self.arch.startswith("gfx12"):
            flags.append(b"-DCHRONO_GFX12=1")
        if self.arch.startswith(("gfx101", "gfx900", "gfx90c", "gfx8")):
            flags.append(b"-DCHRONO_NO_FDOT2=1")
        return flags

    def _load_or_compile_hsaco(self) -> None:
        self.activate()
        HSACO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        flags = self._compile_flags()
        flag_str = " ".join(f.decode("ascii") for f in flags)
        h_hex = hashlib.sha256((self.arch + "|" + flag_str + "|" + _CHRONO_HIP_SRC).encode("utf-8")).hexdigest()[:12]
        cache_path = HSACO_CACHE_DIR / f"kinect_chrono_{self.arch}_{h_hex}.hsaco"
        compiled_fresh = False
        if cache_path.exists():
            raw = cache_path.read_bytes()
        else:
            compiled_fresh = True
            rtc = None
            for c in _discover_hiprtc_candidates():
                if Path(c).exists() or not os.path.isabs(c):
                    try:
                        rtc = _load_rtc_dll(c, win_dll=True)
                        break
                    except OSError:
                        continue
            if rtc is None:
                raise RuntimeError(f"No hiprtc library found to compile Chrono HIP kernels for {self.arch}")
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
            opts = (ctypes.c_char_p * len(flags))(*flags)
            rc = rtc.hiprtcCompileProgram(prog, len(flags), opts)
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

        self.last_hsaco_path = cache_path
        if compiled_fresh:
            rep = _audit_hsaco_optional(cache_path)
            self.last_hsaco_audit = rep
            if rep is not None and not rep.get("spill_free", True):
                spilling = [k["name"] for k in rep.get("kernels", []) if not k.get("spill_free", True)]
                sys.stderr.write(
                    f"[Chrono HSACO Audit] WARNING: {cache_path.name} has {rep['spill_count']} spilling "
                    f"kernel(s) ({rep['total_spill_bytes']}B): {spilling}\n"
                )

        buf = ctypes.create_string_buffer(raw, len(raw))
        assert self.hip.hipModuleLoadData(ctypes.byref(self.mod), buf) == 0, "hipModuleLoadData failed"

    def fn(self, name: str) -> ctypes.c_void_p:
        if name not in self.funcs:
            self.activate()
            f = ctypes.c_void_p()
            rc = self.hip.hipModuleGetFunction(ctypes.byref(f), self.mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"hipModuleGetFunction({name}) failed rc={rc}")
            self.funcs[name] = f
        return self.funcs[name]

    def malloc_dev(self, nbytes: int) -> ctypes.c_void_p:
        self.activate()
        p = ctypes.c_void_p()
        assert self.hip.hipMalloc(ctypes.byref(p), max(nbytes, 64)) == 0, f"hipMalloc({nbytes}) failed"
        return p

    def free_dev(self, ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            self.activate()
            self.hip.hipFree(ptr)

    def upload(self, arr: np.ndarray) -> ctypes.c_void_p:
        self.activate()
        a = np.ascontiguousarray(arr)
        p = self.malloc_dev(a.nbytes)
        assert self.hip.hipMemcpy(p, a.ctypes.data, a.nbytes, 1) == 0
        return p

    def memcpy_d2h(self, dst_arr: np.ndarray, src_dev: ctypes.c_void_p) -> None:
        self.activate()
        self.check_rc(self.hip.hipMemcpy(dst_arr.ctypes.data, src_dev, dst_arr.nbytes, 2), "hipMemcpy(D2H)")

    def memcpy_h2d_async(self, dst_dev: ctypes.c_void_p, src_host: ctypes.c_void_p, nbytes: int, stream: ctypes.c_void_p, op: str = "H2D") -> None:
        self.check_rc(self.hip.hipMemcpyAsync(dst_dev, src_host, nbytes, 1, stream), f"hipMemcpyAsync({op})")

    def memcpy_d2h_async(self, dst_host: ctypes.c_void_p, src_dev: ctypes.c_void_p, nbytes: int, stream: ctypes.c_void_p, op: str = "D2H") -> None:
        self.check_rc(self.hip.hipMemcpyAsync(dst_host, src_dev, nbytes, 2, stream), f"hipMemcpyAsync({op})")

    def malloc_pinned(self, shape: tuple[int, ...], dtype: Any) -> tuple[ctypes.c_void_p, np.ndarray]:
        self.activate()
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        p = ctypes.c_void_p()
        assert self.hip.hipHostMalloc(ctypes.byref(p), max(nbytes, 64), 0) == 0
        arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(p.value)).view(dt).reshape(shape)
        return p, arr

    def malloc_mapped(self, shape: tuple[int, ...], dtype: Any) -> tuple[ctypes.c_void_p, ctypes.c_void_p, np.ndarray, bool]:
        """Allocate zero-copy device-mapped host memory (`hipHostMallocMapped`) -> 0 SDMA H2D/D2H memcpy!"""
        self.activate()
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        if hasattr(self.hip, "hipHostGetDevicePointer"):
            self.hip.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
            hp = ctypes.c_void_p()
            dp = ctypes.c_void_p()
            if self.hip.hipHostMalloc(ctypes.byref(hp), max(nbytes, 64), 2) == 0:
                if self.hip.hipHostGetDevicePointer(ctypes.byref(dp), hp, 0) == 0:
                    arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(hp.value)).view(dt).reshape(shape)
                    return hp, dp, arr, True
                self.hip.hipHostFree(hp)
        hp, arr = self.malloc_pinned(shape, dtype)
        dp = self.malloc_dev(nbytes)
        return hp, dp, arr, False

    def free_pinned(self, ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            self.activate()
            self.hip.hipHostFree(ptr)

    def launch_kernel(self, fn: ctypes.c_void_p, gx: int, gy: int, gz: int, bx: int, by: int, bz: int, stream: ctypes.c_void_p, arr: Any) -> None:
        rc = self.hip.hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, stream, arr, None)
        if rc != 0:
            self.check_rc(rc, "hipModuleLaunchKernel")

    def begin_capture(self, stream: ctypes.c_void_p) -> None:
        self.activate()
        self.check_rc(self.hip.hipStreamBeginCapture(stream, 2), "hipStreamBeginCapture")

    def end_capture_and_instantiate(self, stream: ctypes.c_void_p) -> ctypes.c_void_p:
        g = ctypes.c_void_p()
        self.check_rc(self.hip.hipStreamEndCapture(stream, ctypes.byref(g)), "hipStreamEndCapture")
        gexec = ctypes.c_void_p()
        self.check_rc(self.hip.hipGraphInstantiate(ctypes.byref(gexec), g, None, None, 0), "hipGraphInstantiate")
        self.hip.hipGraphDestroy(g)
        return gexec

    def graph_launch(self, gexec: ctypes.c_void_p, stream: ctypes.c_void_p, label: str = "graph") -> None:
        self.check_rc(self.hip.hipGraphLaunch(gexec, stream), f"hipGraphLaunch({label})")

    def graph_exec_destroy(self, gexec: ctypes.c_void_p) -> None:
        if gexec and gexec.value:
            self.activate()
            self.hip.hipGraphExecDestroy(gexec)


class _CudaRuntime:
    """Zero-dependency Chrono-CUDA Driver API (`nvcuda`/`libcuda.so.1`) + cached `nvrtc` PTX + CUDA Graph runtime."""

    _instances: dict[int, _CudaRuntime] = {}

    def __init__(self, device_id: int = 0) -> None:
        self.backend = "cuda"
        self.device_id = int(device_id)
        self.lock = threading.Lock()
        self.faulted = False
        self._timer_acquired = False
        self.sync_mode = "fast"
        self.cu = None
        self._chrono_shim = None
        self.using_chrono_dropin_shim = False
        # Prefer ChronoEngine v0.1.3+ lock-free CUDA/ROCm drop-in shim when available (cu* C-ABI, 4.25 us/launch!)
        if os.environ.get("KONONECT_DISABLE_CHRONO_SHIM") != "1":
            try:
                try:
                    from chronologic_engine.dropin import ChronoDropInShim, default_shim_lib_path
                except Exception:
                    from chrono_engine.dropin import ChronoDropInShim, default_shim_lib_path

                if default_shim_lib_path().exists():
                    shim = ChronoDropInShim()
                    if hasattr(shim.cdll, "cuInit") and hasattr(shim.cdll, "cuLaunchKernel"):
                        self._chrono_shim = shim
                        self.using_chrono_dropin_shim = True
            except Exception:
                self._chrono_shim = None
                self.using_chrono_dropin_shim = False
        cands = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
        for c in cands:
            try:
                self.cu = ctypes.CDLL(c)
                break
            except OSError:
                continue
        if self.cu is None:
            raise RuntimeError("NVIDIA CUDA Driver library not found")

        cu = self.cu
        self._cuMemAlloc = getattr(cu, "cuMemAlloc_v2", None) or getattr(cu, "cuMemAlloc")
        self._cuMemFree = getattr(cu, "cuMemFree_v2", None) or getattr(cu, "cuMemFree")
        self._cuMemcpyHtoD = getattr(cu, "cuMemcpyHtoD_v2", None) or getattr(cu, "cuMemcpyHtoD")
        self._cuMemcpyDtoH = getattr(cu, "cuMemcpyDtoH_v2", None) or getattr(cu, "cuMemcpyDtoH")
        self._cuMemcpyHtoDAsync = getattr(cu, "cuMemcpyHtoDAsync_v2", None) or getattr(cu, "cuMemcpyHtoDAsync")
        self._cuMemcpyDtoHAsync = getattr(cu, "cuMemcpyDtoHAsync_v2", None) or getattr(cu, "cuMemcpyDtoHAsync")
        self._cuStreamBeginCapture = getattr(cu, "cuStreamBeginCapture_v2", None) or getattr(cu, "cuStreamBeginCapture")
        self._cuGraphInstantiateWithFlags = getattr(cu, "cuGraphInstantiateWithFlags", None)
        self._cuGraphInstantiateLegacy = getattr(cu, "cuGraphInstantiate_v2", None) or getattr(cu, "cuGraphInstantiate", None)

        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        cu.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        cu.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        cu.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        cu.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cu.cuEventQuery.argtypes = [ctypes.c_void_p]
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self._cuMemAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self._cuMemFree.argtypes = [ctypes.c_void_p]
        cu.cuMemHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        cu.cuMemFreeHost.argtypes = [ctypes.c_void_p]
        self._cuMemcpyHtoD.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self._cuMemcpyDtoH.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self._cuMemcpyHtoDAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self._cuMemcpyDtoHAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self._cuStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
        cu.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        if self._cuGraphInstantiateWithFlags is not None:
            self._cuGraphInstantiateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64]
        if self._cuGraphInstantiateLegacy is not None:
            self._cuGraphInstantiateLegacy.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        cu.cuGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cu.cuGraphDestroy.argtypes = [ctypes.c_void_p]
        cu.cuGraphExecDestroy.argtypes = [ctypes.c_void_p]

        assert cu.cuInit(0) == 0, "cuInit failed"
        cnt = ctypes.c_int(0)
        assert cu.cuDeviceGetCount(ctypes.byref(cnt)) == 0 and cnt.value > self.device_id
        dev = ctypes.c_int(0)
        assert cu.cuDeviceGet(ctypes.byref(dev), self.device_id) == 0
        self.cu_dev = int(dev.value)
        nbuf = ctypes.create_string_buffer(256)
        cu.cuDeviceGetName(nbuf, 256, dev)
        self.device_name = nbuf.value.decode("utf-8", "ignore").strip()

        def attr(code: int) -> int:
            v = ctypes.c_int(0)
            return v.value if cu.cuDeviceGetAttribute(ctypes.byref(v), code, dev) == 0 else 0

        self.cc_major = attr(75)
        self.cc_minor = attr(76)
        self.arch = f"sm_{self.cc_major}{self.cc_minor}"
        self.cu_count = max(1, attr(16))
        self.warp_size = 32
        self.clock_mhz = max(0, attr(13) // 1000)
        self.is_igpu = bool(attr(18))
        self._yield_spin_limit_s = 0.025

        self.ctx = ctypes.c_void_p()
        assert cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), dev) == 0
        assert cu.cuCtxSetCurrent(self.ctx) == 0

        self.stream = ctypes.c_void_p()
        assert cu.cuStreamCreate(ctypes.byref(self.stream), 1) == 0  # CU_STREAM_NON_BLOCKING
        self.sync_event = ctypes.c_void_p()
        assert cu.cuEventCreate(ctypes.byref(self.sync_event), 2) == 0  # CU_EVENT_DISABLE_TIMING
        self._switch_to_thread = (
            getattr(ctypes.windll.kernel32, "SwitchToThread", None) if sys.platform == "win32" else None
        )
        self.mod = ctypes.c_void_p()
        self.funcs: dict[str, ctypes.c_void_p] = {}
        self.hip = None  # compatibility attribute
        self._load_or_compile_ptx()

    def activate(self) -> None:
        """Bind calling thread to this CUDA context (immune to external ORT/PyTorch context switches!)."""
        rc = self.cu.cuCtxSetCurrent(self.ctx)
        if rc != 0:
            self.check_rc(rc, "cuCtxSetCurrent")

    def check_rc(self, rc: int, op: str) -> None:
        if rc != 0:
            self.faulted = True
            raise RuntimeError(f"CUDA {op} failed (rc={rc}); latching fault")

    def set_sync_mode(self, mode: str) -> None:
        new_mode = "yield" if mode == "yield" else "fast"
        if new_mode == "yield" and not self._timer_acquired:
            self._timer_acquired = _WIN_HIRES_TIMER.acquire()
        elif new_mode == "fast" and self._timer_acquired:
            _WIN_HIRES_TIMER.release()
            self._timer_acquired = False
        self.sync_mode = new_mode

    def sync_nonstall(self, stream: ctypes.c_void_p | None = None, timeout_s: float = 0.50) -> None:
        if self.faulted:
            raise RuntimeError("CUDA runtime is faulted; refusing GPU sync")
        self.activate()
        st = self.stream if stream is None else stream
        if self.sync_mode == "fast":
            self.check_rc(self.cu.cuStreamSynchronize(st), "cuStreamSynchronize")
            return
        self.check_rc(self.cu.cuEventRecord(self.sync_event, st), "cuEventRecord")
        t0 = time.perf_counter()
        sw = self._switch_to_thread
        sched_yield = getattr(os, "sched_yield", None)
        tight_lim = 0.0 if self.is_igpu else 0.006
        while True:
            q = self.cu.cuEventQuery(self.sync_event)
            if q == 0:
                return
            if q != 600:
                self.faulted = True
                raise RuntimeError(f"CUDA cuEventQuery failed (rc={q})")
            elapsed = time.perf_counter() - t0
            if elapsed > timeout_s:
                self.faulted = True
                raise TimeoutError(f"CUDA GPU watchdog timeout (>{timeout_s * 1000:.0f} ms)")
            if elapsed < tight_lim:
                continue
            if elapsed < self._yield_spin_limit_s:
                if sw is not None:
                    sw()
                elif sched_yield is not None:
                    sched_yield()
            else:
                time.sleep(0.0005)

    @classmethod
    def get(cls, device_id: int = 0) -> _CudaRuntime:
        if device_id not in cls._instances:
            cls._instances[device_id] = cls(device_id=device_id)
        return cls._instances[device_id]

    def _load_or_compile_ptx(self) -> None:
        self.activate()
        HSACO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        h_hex = hashlib.sha256((self.arch + "|nvrtc|" + _CHRONO_HIP_SRC).encode("utf-8")).hexdigest()[:12]
        cache_path = HSACO_CACHE_DIR / f"kinect_chrono_{self.arch}_{h_hex}.ptx"
        if cache_path.exists():
            raw = cache_path.read_bytes()
        else:
            rtc = None
            for c in _discover_nvrtc_candidates():
                if Path(c).exists() or not os.path.isabs(c):
                    try:
                        rtc = _load_rtc_dll(c, win_dll=False)
                        break
                    except OSError:
                        continue
            if rtc is None:
                raise RuntimeError(f"No nvrtc library found to compile Chrono CUDA kernels for {self.arch}")
            rtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            rtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            rtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            rtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            rtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            rtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            rtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

            # Try native compute_XX first; gracefully fall back to compute_90..compute_61 PTX if NVRTC is older than GPU (e.g. Blackwell)!
            arch_try = [f"compute_{self.cc_major}{self.cc_minor}"]
            for fb in ("compute_90", "compute_89", "compute_80", "compute_75", "compute_61"):
                if fb not in arch_try:
                    arch_try.append(fb)
            raw = b""
            last_log = ""
            src_b = _CHRONO_HIP_SRC.encode("utf-8")
            for comp_arch in arch_try:
                prog = ctypes.c_void_p()
                assert rtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"kinect_chrono.cu", 0, None, None) == 0
                flags = [f"--gpu-architecture={comp_arch}".encode("ascii"), b"--fmad=true", b"--std=c++17"]
                opts = (ctypes.c_char_p * len(flags))(*flags)
                rc = rtc.nvrtcCompileProgram(prog, len(flags), opts)
                if rc == 0:
                    psz = ctypes.c_size_t()
                    assert rtc.nvrtcGetPTXSize(prog, ctypes.byref(psz)) == 0
                    pbuf = (ctypes.c_char * psz.value)()
                    assert rtc.nvrtcGetPTX(prog, pbuf) == 0
                    raw = bytes(pbuf)
                    rtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    break
                lsz = ctypes.c_size_t()
                rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(lsz.value, 1))
                rtc.nvrtcGetProgramLog(prog, lbuf)
                last_log = lbuf.value.decode("utf-8", "ignore")
                rtc.nvrtcDestroyProgram(ctypes.byref(prog))
            if not raw:
                raise RuntimeError(f"nvrtc compile failed for {self.arch}:\n{last_log}")
            cache_path.write_bytes(raw)

        # cuModuleLoadData requires NUL-terminated PTX string
        ptx_z = raw if raw.endswith(b"\x00") else (raw + b"\x00")
        buf = ctypes.create_string_buffer(ptx_z, len(ptx_z))
        assert self.cu.cuModuleLoadData(ctypes.byref(self.mod), buf) == 0, "cuModuleLoadData failed"

    def fn(self, name: str) -> ctypes.c_void_p:
        if name not in self.funcs:
            self.activate()
            f = ctypes.c_void_p()
            rc = self.cu.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc}")
            self.funcs[name] = f
        return self.funcs[name]

    def malloc_dev(self, nbytes: int) -> ctypes.c_void_p:
        self.activate()
        p = ctypes.c_void_p()
        assert self._cuMemAlloc(ctypes.byref(p), max(nbytes, 64)) == 0, f"cuMemAlloc({nbytes}) failed"
        return p

    def free_dev(self, ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            self.activate()
            self._cuMemFree(ptr)

    def upload(self, arr: np.ndarray) -> ctypes.c_void_p:
        self.activate()
        a = np.ascontiguousarray(arr)
        p = self.malloc_dev(a.nbytes)
        assert self._cuMemcpyHtoD(p, ctypes.c_void_p(a.ctypes.data), a.nbytes) == 0
        return p

    def memcpy_d2h(self, dst_arr: np.ndarray, src_dev: ctypes.c_void_p) -> None:
        self.activate()
        self.check_rc(self._cuMemcpyDtoH(ctypes.c_void_p(dst_arr.ctypes.data), src_dev, dst_arr.nbytes), "cuMemcpyDtoH")

    def memcpy_h2d_async(self, dst_dev: ctypes.c_void_p, src_host: ctypes.c_void_p, nbytes: int, stream: ctypes.c_void_p, op: str = "H2D") -> None:
        self.check_rc(self._cuMemcpyHtoDAsync(dst_dev, src_host, nbytes, stream), f"cuMemcpyHtoDAsync({op})")

    def memcpy_d2h_async(self, dst_host: ctypes.c_void_p, src_dev: ctypes.c_void_p, nbytes: int, stream: ctypes.c_void_p, op: str = "D2H") -> None:
        self.check_rc(self._cuMemcpyDtoHAsync(dst_host, src_dev, nbytes, stream), f"cuMemcpyDtoHAsync({op})")

    def malloc_pinned(self, shape: tuple[int, ...], dtype: Any) -> tuple[ctypes.c_void_p, np.ndarray]:
        self.activate()
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        p = ctypes.c_void_p()
        assert self.cu.cuMemHostAlloc(ctypes.byref(p), max(nbytes, 64), 0) == 0
        arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(p.value)).view(dt).reshape(shape)
        return p, arr

    def malloc_mapped(self, shape: tuple[int, ...], dtype: Any) -> tuple[ctypes.c_void_p, ctypes.c_void_p, np.ndarray, bool]:
        """Allocate zero-copy device-mapped host memory (`CU_MEMHOSTALLOC_DEVICEMAP`) -> 0 H2D/D2H memcpy!"""
        self.activate()
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        get_dev = getattr(self.cu, "cuMemHostGetDevicePointer_v2", None) or getattr(self.cu, "cuMemHostGetDevicePointer", None)
        if get_dev is not None:
            get_dev.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
            hp = ctypes.c_void_p()
            dp = ctypes.c_void_p()
            if self.cu.cuMemHostAlloc(ctypes.byref(hp), max(nbytes, 64), 2) == 0:
                if get_dev(ctypes.byref(dp), hp, 0) == 0:
                    arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(hp.value)).view(dt).reshape(shape)
                    return hp, dp, arr, True
                self.cu.cuMemFreeHost(hp)
        hp, arr = self.malloc_pinned(shape, dtype)
        dp = self.malloc_dev(nbytes)
        return hp, dp, arr, False

    def free_pinned(self, ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            self.activate()
            self.cu.cuMemFreeHost(ptr)

    def launch_kernel(self, fn: ctypes.c_void_p, gx: int, gy: int, gz: int, bx: int, by: int, bz: int, stream: ctypes.c_void_p, arr: Any) -> None:
        rc = self.cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, stream, arr, None)
        if rc != 0:
            self.check_rc(rc, "cuLaunchKernel")

    def begin_capture(self, stream: ctypes.c_void_p) -> None:
        self.activate()
        self.check_rc(self._cuStreamBeginCapture(stream, 2), "cuStreamBeginCapture")

    def end_capture_and_instantiate(self, stream: ctypes.c_void_p) -> ctypes.c_void_p:
        g = ctypes.c_void_p()
        self.check_rc(self.cu.cuStreamEndCapture(stream, ctypes.byref(g)), "cuStreamEndCapture")
        gexec = ctypes.c_void_p()
        if self._cuGraphInstantiateWithFlags is not None:
            self.check_rc(self._cuGraphInstantiateWithFlags(ctypes.byref(gexec), g, 0), "cuGraphInstantiateWithFlags")
        else:
            self.check_rc(self._cuGraphInstantiateLegacy(ctypes.byref(gexec), g, None, None, 0), "cuGraphInstantiate")
        self.cu.cuGraphDestroy(g)
        return gexec

    def graph_launch(self, gexec: ctypes.c_void_p, stream: ctypes.c_void_p, label: str = "graph") -> None:
        self.check_rc(self.cu.cuGraphLaunch(gexec, stream), f"cuGraphLaunch({label})")

    def graph_exec_destroy(self, gexec: ctypes.c_void_p) -> None:
        if gexec and gexec.value:
            self.activate()
            self.cu.cuGraphExecDestroy(gexec)


def _get_chrono_runtime(device_id: int = 0, backend: str = "rocm") -> _HipRuntime | _CudaRuntime:
    b = backend.lower()
    if b == "cuda":
        return _CudaRuntime.get(device_id)
    if b == "auto":
        try:
            return _HipRuntime.get(device_id)
        except Exception:
            return _CudaRuntime.get(device_id)
    return _HipRuntime.get(device_id)


def probe_chrono_rocm_ready(device_id: int = 0) -> bool:
    """Side-effect-free readiness probe for AMD Chrono-ROCm HIP (never initializes `_HipRuntime` or locks out DirectML!)."""
    if int(device_id) in _HipRuntime._instances:
        return True
    try:
        cands = (
            [r"C:\Windows\System32\amdhip64_6.dll", "amdhip64_6.dll", "amdhip64.dll"]
            if sys.platform == "win32"
            else ["libamdhip64.so.6", "libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"]
        )
        hip = None
        for c in cands:
            try:
                hip = ctypes.WinDLL(c) if sys.platform == "win32" else ctypes.CDLL(c)
                break
            except OSError:
                continue
        if hip is None:
            return False
        hip.hipInit.argtypes = [ctypes.c_uint]
        hip.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        if hip.hipInit(0) != 0:
            return False
        cnt = ctypes.c_int(0)
        if hip.hipGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value <= int(device_id):
            return False
        # Verify either a precompiled HSACO cache or loadable hiprtc compiler library exists
        if HSACO_CACHE_DIR.is_dir() and any(HSACO_CACHE_DIR.glob("*.hsaco")):
            return True
        for c_rtc in _discover_hiprtc_candidates():
            if Path(c_rtc).exists() or not os.path.isabs(c_rtc):
                try:
                    _load_rtc_dll(c_rtc, win_dll=True)
                    return True
                except OSError:
                    continue
        return False
    except Exception:
        return False


def probe_chrono_cuda_ready(device_id: int = 0) -> bool:
    """Side-effect-free readiness probe for NVIDIA Chrono-CUDA (never retains a CUDA context or compiles PTX!)."""
    if int(device_id) in _CudaRuntime._instances:
        return True
    try:
        cands = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
        cu = None
        for c in cands:
            try:
                cu = ctypes.CDLL(c)
                break
            except OSError:
                continue
        if cu is None:
            return False
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        if cu.cuInit(0) != 0:
            return False
        cnt = ctypes.c_int(0)
        if cu.cuDeviceGetCount(ctypes.byref(cnt)) != 0 or cnt.value <= int(device_id):
            return False
        if HSACO_CACHE_DIR.is_dir() and any(HSACO_CACHE_DIR.glob("kinect_chrono_sm_*.ptx")):
            return True
        for c_rtc in _discover_nvrtc_candidates():
            if Path(c_rtc).exists() or not os.path.isabs(c_rtc):
                try:
                    _load_rtc_dll(c_rtc, win_dll=False)
                    return True
                except OSError:
                    continue
        return False
    except Exception:
        return False


def is_chrono_rocm_available(device_id: int = 0, *, probe_only: bool = False) -> bool:
    if probe_only:
        return probe_chrono_rocm_ready(device_id)
    try:
        _HipRuntime.get(device_id)
        return True
    except Exception:
        return False


def is_chrono_cuda_available(device_id: int = 0, *, probe_only: bool = False) -> bool:
    if probe_only:
        return probe_chrono_cuda_ready(device_id)
    try:
        _CudaRuntime.get(device_id)
        return True
    except Exception:
        return False


def is_chrono_gpu_available(device_id: int = 0, *, probe_only: bool = False) -> bool:
    return is_chrono_rocm_available(device_id, probe_only=probe_only) or is_chrono_cuda_available(
        device_id, probe_only=probe_only
    )


def set_chrono_sync_mode(mode: str = "fast", device_id: int = 0) -> None:
    for cls in (_HipRuntime, _CudaRuntime):
        if device_id in cls._instances:
            cls._instances[device_id].set_sync_mode(mode)
    if device_id not in _HipRuntime._instances and device_id not in _CudaRuntime._instances:
        try:
            _HipRuntime.get(device_id).set_sync_mode(mode)
        except Exception:
            try:
                _CudaRuntime.get(device_id).set_sync_mode(mode)
            except Exception:
                pass


# ============================================================================
# 3. CHRONO NATIVE ViTPose / ViTPose++ GRAPH ENGINE (AMD ROCm dGPU/iGPU + NVIDIA CUDA)
# ============================================================================
class ChronoViTPoseHIP:
    """Single-launch HIP/CUDA Graph ViTPose / ViTPose++ with MoE & BN folding (dGPU + Ryzen APU iGPU + CUDA!)."""

    def __init__(self, onnx_path: Path, device_id: int = 0, backend: str = "rocm") -> None:
        import onnx
        from onnx import numpy_helper

        self.rt = _get_chrono_runtime(device_id, backend=backend)
        self.rt.activate()
        self.hip = getattr(self.rt, "hip", None)
        self.stream = self.rt.stream
        self.onnx_path = Path(onnx_path)
        self._dev_ptrs: list[ctypes.c_void_p] = []
        self._pin_ptrs: list[ctypes.c_void_p] = []
        self._graph_refs: list[Any] = []
        self._gexec = ctypes.c_void_p()
        self._async_pending: bool = False
        self._nap = GpuNap()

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

        # 3) Pose Decoder Head (Deconv+BN folded -> Phase-Direct [4, 256, 4*C_in] OR SimpleDecoder)
        self.has_deconv = (pref + "head.deconv1.weight") in inits
        self.use_direct_deconv = bool(self.has_deconv and ((D & 31) == 0))
        if self.has_deconv:
            def fold_deconv_bn(w_name: str, bn_prefix: str) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
                w = inits[w_name].astype(np.float32)  # [C_in, C_out, 4, 4]
                gw = inits[bn_prefix + ".weight"].astype(np.float32)
                gb = inits[bn_prefix + ".bias"].astype(np.float32)
                rm = inits[bn_prefix + ".running_mean"].astype(np.float32)
                rv = inits[bn_prefix + ".running_var"].astype(np.float32)
                sc = gw / np.sqrt(rv + 1e-5)
                bias_f = gb - rm * sc
                w_f = w * sc[None, :, None, None]  # [C_in, C_out, 4, 4]
                if self.use_direct_deconv:
                    # Pre-pack 4 output-parity phase matrices [4, C_out, 4*C_in] -> 0 intermediate d_col buffer!
                    ph_list = []
                    for py in (0, 1):
                        ky0, ky1 = (2, 0) if py == 1 else (3, 1)
                        for px in (0, 1):
                            kx0, kx1 = (2, 0) if px == 1 else (3, 1)
                            w_ph = np.concatenate(
                                [w_f[:, :, ky0, kx0].T, w_f[:, :, ky0, kx1].T,
                                 w_f[:, :, ky1, kx0].T, w_f[:, :, ky1, kx1].T],
                                axis=1,
                            )  # [C_out, 4*C_in]
                            ph_list.append(w_ph)
                    w_ph_all = np.stack(ph_list, axis=0)  # [4, C_out, 4*C_in]
                    return up(w_ph_all, np.float16), up(bias_f, np.float32), ctypes.c_void_p(0)
                w_mat = w_f.transpose(2, 3, 1, 0).reshape(-1, w.shape[0])
                return ctypes.c_void_p(0), up(bias_f, np.float32), up(w_mat, np.float16)

            self.w_dec1_ph, self.b_dec1, self.w_dec1 = fold_deconv_bn(pref + "head.deconv1.weight", pref + "head.batchnorm1")
            self.w_dec2_ph, self.b_dec2, self.w_dec2 = fold_deconv_bn(pref + "head.deconv2.weight", pref + "head.batchnorm2")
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
        self.rt.activate()
        for ge in self._batch_graphs.values():
            self.rt.graph_exec_destroy(ge)
        self._batch_graphs.clear()
        self._batch_graph_refs.clear()
        self._gexec = ctypes.c_void_p()
        for p in self._arena_dev_ptrs:
            self.rt.free_dev(p)
        self._arena_dev_ptrs.clear()
        for p in self._arena_pin_ptrs:
            self.rt.free_pinned(p)
        self._arena_pin_ptrs.clear()

    def _alloc_arena(self, max_batch: int) -> None:
        B = max(1, min(8, int(max_batch)))
        D = self.D

        def alloc_a(nbytes: int) -> ctypes.c_void_p:
            p = self.rt.malloc_dev(nbytes)
            self._arena_dev_ptrs.append(p)
            return p

        self.p_rgb_h, self.d_rgb, self.h_rgb_all, self._rgb_mapped = self.rt.malloc_mapped((B, 480, 640, 3), np.uint8)
        self.p_minv_h, self.d_minv, self.h_minv_all, self._minv_mapped = self.rt.malloc_mapped((B, 6), np.float32)
        self.p_peaks_h, self.d_peaks, self.h_peaks_all, self._peaks_mapped = self.rt.malloc_mapped((B, 17, 3, 4), np.float32)
        self._arena_pin_ptrs.extend([self.p_rgb_h, self.p_minv_h, self.p_peaks_h])
        if not self._rgb_mapped:
            self._arena_dev_ptrs.append(self.d_rgb)
        if not self._minv_mapped:
            self._arena_dev_ptrs.append(self.d_minv)
        if not self._peaks_mapped:
            self._arena_dev_ptrs.append(self.d_peaks)
        # Backwards-compatible B=1 views
        self.h_rgb = self.h_rgb_all[0]
        self.h_minv = self.h_minv_all[0]
        self.h_peaks = self.h_peaks_all[0]

        self.d_patch = alloc_a(B * 192 * 768 * 2)
        self.d_x = alloc_a(B * 192 * D * 2)
        self.d_ln = alloc_a(B * 192 * D * 2)
        self.d_qkv = alloc_a(B * 192 * 3 * D * 2)
        self.d_attn = alloc_a(B * 192 * D * 2)
        self.d_mlp = alloc_a(B * 192 * 4 * D * 2)
        self.d_x2 = alloc_a(B * 192 * D * 2)
        self.d_splitk = alloc_a(4 * B * 192 * D * 4)
        self.d_hm = alloc_a(B * 17 * 64 * 48 * 4)
        if self.has_deconv:
            if not self.use_direct_deconv:
                self.d_col1 = alloc_a(B * 192 * 256 * 16 * 2)
                self.d_col2 = alloc_a(B * 32 * 24 * 256 * 16 * 2)
            self.d_f1 = alloc_a(B * 32 * 24 * 256 * 2)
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

        rt, st = self.rt, self.stream
        rt.activate()
        D, H, dh = self.D, self.H, self.dh
        M_tok = B * 192
        fn_crop = rt.fn("k_affine_crop_im2col_f16")
        fn_g128 = rt.fn("k_gemm_128x64x32_f16")
        fn_g96 = rt.fn("k_gemm_96x64x32_f16")
        fn_g64 = rt.fn("k_gemm_64x64x32_f16")
        fn_g32x64 = rt.fn("k_gemm_32x64x32_f16")
        fn_g32 = rt.fn("k_gemm_32x32x32_f16")
        fn_sk = rt.fn("k_gemm_32x64x32_splitk_f16")
        fn_sk_red = rt.fn("k_splitk_reduce_epi_f16")
        fn_sk_red_ln = rt.fn("k_splitk_reduce_res_ln_w32_f16")
        fn_tc64 = rt.fn("k_gemm_tc_64x64x32_f16")
        fn_tc64_sk = rt.fn("k_gemm_tc_64x64x32_splitk_f16")
        fn_ln_w32 = rt.fn("k_layernorm_f16_w32")
        fn_ln = rt.fn("k_layernorm_f16")
        fn_sdpa = rt.fn("k_flash_sdpa_192_f16")
        fn_sdpa32 = rt.fn("k_flash_sdpa_192_dh32_w32")
        fn_dec_dir = rt.fn("k_deconv4x4_s2_direct_f16")
        fn_peaks = rt.fn("k_heatmap_top3_peaks_f32")
        use_ln_w32 = (D <= 768) and ((D & 63) == 0)
        is_low_cu_igpu = bool(rt.is_igpu or rt.cu_count < 24)
        use_cuda_tc = bool(
            rt.backend == "cuda"
            and (int(getattr(rt, "cc_major", 0)) >= 8 or (int(getattr(rt, "cc_major", 0)) == 7 and int(getattr(rt, "cc_minor", 0)) >= 5))
        )
        use_cuda_tc_sk = bool(rt.backend == "cuda" and int(getattr(rt, "cc_major", 0)) >= 8)

        null_p = ctypes.c_void_p(0)
        refs: list[Any] = [null_p]

        def launch(fn, gx, gy, gz, bx, by, bz, c_args):
            arr = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
            refs.append((c_args, arr))
            rt.launch_kernel(fn, gx, gy, gz, bx, by, bz, st, arr)

        def layernorm(dX, gw, gb, dY):
            c_args = [dX, gw, gb, dY, ctypes.c_uint(D), ctypes.c_float(1e-12)]
            if use_ln_w32:
                launch(fn_ln_w32, M_tok, 1, 1, 32, 1, 1, c_args)
            else:
                launch(fn_ln, M_tok, 1, 1, 128, 1, 1, c_args)

        def gemm(dA, dB, dBias, dRes, dY, M, N, K, epi, *, fuse_ln_w=None, fuse_ln_b=None, fuse_ln_out=None):
            c_args = [dA, dB, dBias, dRes, dY, ctypes.c_uint(M), ctypes.c_uint(N), ctypes.c_uint(K), ctypes.c_int(epi)]

            # NVIDIA CUDA Hardware Tensor Core path (sm_80+ mma.sync.m16n8k16 + cp.async + ldmatrix.x4 / sm_75 m16n8k8)!
            if use_cuda_tc and ((N & 1) == 0) and ((K & 15) == 0):
                if use_cuda_tc_sk and ((K >= 1024 and N == D) or (K == D and N == D and fuse_ln_out is not None)) and epi == 2 and ((K & 31) == 0):
                    sk = 4 if K >= 1024 else 2
                    launch(fn_tc64_sk, (M + 63) // 64, (N + 63) // 64, sk, 128, 1, 1,
                           [dA, dB, self.d_splitk, ctypes.c_uint(M), ctypes.c_uint(N), ctypes.c_uint(K), ctypes.c_uint(sk)])
                    if use_ln_w32 and fuse_ln_w is not None and fuse_ln_b is not None and fuse_ln_out is not None:
                        launch(fn_sk_red_ln, M, 1, 1, 32, 1, 1,
                               [self.d_splitk, dBias, dRes, fuse_ln_w, fuse_ln_b, dY, fuse_ln_out,
                                ctypes.c_uint(M), ctypes.c_uint(N), ctypes.c_uint(sk), ctypes.c_float(1e-12)])
                    else:
                        launch(fn_sk_red, ((M * N // 2) + 255) // 256, 1, 1, 256, 1, 1,
                               [self.d_splitk, dBias, dRes, dY, ctypes.c_uint(M), ctypes.c_uint(N), ctypes.c_uint(sk), ctypes.c_int(epi)])
                    return
                launch(fn_tc64, (M + 63) // 64, (N + 63) // 64, 1, 128, 1, 1, c_args)
                if fuse_ln_w is not None and fuse_ln_b is not None and fuse_ln_out is not None:
                    layernorm(dY, fuse_ln_w, fuse_ln_b, fuse_ln_out)
                return

            # Optional persistent GEMM autotune override (~/.cache/chrono/gemm_autotune.json)
            cached_tile = _lookup_gemm_tile_override(rt.arch, M, N, K)
            if cached_tile is not None and fuse_ln_out is None:
                if cached_tile == (128, 64):
                    launch(fn_g128, (M + 127) // 128, (N + 63) // 64, 1, 16, 16, 1, c_args); return
                if cached_tile == (96, 64):
                    launch(fn_g96, (M + 95) // 96, (N + 63) // 64, 1, 16, 12, 1, c_args); return
                if cached_tile == (64, 64):
                    launch(fn_g64, (M + 63) // 64, (N + 63) // 64, 1, 16, 16, 1, c_args); return
                if cached_tile == (32, 64):
                    launch(fn_g32x64, (M + 31) // 32, (N + 63) // 64, 1, 16, 8, 1, c_args); return
                if cached_tile == (32, 32):
                    launch(fn_g32, (M + 31) // 32, (N + 31) // 32, 1, 8, 8, 1, c_args); return

            # Low-CU LPDDR5 iGPU-Turbo dispatch (680M/780M/890M): direct column-major 64x64/96x64/128x64 tiles
            if is_low_cu_igpu:
                if M >= 384 and N >= 384:
                    launch(fn_g128, (M + 127) // 128, (N + 63) // 64, 1, 16, 16, 1, c_args)
                elif M <= 192 and (N <= 512 or (N <= 768 and K < 1024)):
                    launch(fn_g64, (M + 63) // 64, (N + 63) // 64, 1, 16, 16, 1, c_args)
                elif M <= 192 and N >= 768:
                    launch(fn_g96, (M + 95) // 96, (N + 63) // 64, 1, 16, 12, 1, c_args)
                else:
                    launch(fn_g64, (M + 63) // 64, (N + 63) // 64, 1, 16, 16, 1, c_args)
                if fuse_ln_w is not None and fuse_ln_b is not None and fuse_ln_out is not None:
                    layernorm(dY, fuse_ln_w, fuse_ln_b, fuse_ln_out)
                return

            # Discrete GPU wave-tail-free tile selection + Fused Split-K Reduce+Res+LayerNorm (saves 12 launches + 12 HBM passes!)
            if K >= 1024 and N == D and epi in (0, 1, 2, 3) and ((M * N) & 1) == 0:
                sk = 4
                launch(fn_sk, (M + 31) // 32, (N + 63) // 64, sk, 16, 8, 1, [dA, dB, self.d_splitk, ctypes.c_uint(M), ctypes.c_uint(N), ctypes.c_uint(K), ctypes.c_uint(sk)])
                if use_ln_w32 and epi == 2 and fuse_ln_w is not None and fuse_ln_b is not None and fuse_ln_out is not None:
                    launch(fn_sk_red_ln, M, 1, 1, 32, 1, 1,
                           [self.d_splitk, dBias, dRes, fuse_ln_w, fuse_ln_b, dY, fuse_ln_out,
                            ctypes.c_uint(M), ctypes.c_uint(N), ctypes.c_uint(sk), ctypes.c_float(1e-12)])
                else:
                    launch(fn_sk_red, ((M * N // 2) + 255) // 256, 1, 1, 256, 1, 1, [self.d_splitk, dBias, dRes, dY, ctypes.c_uint(M), ctypes.c_uint(N), ctypes.c_uint(sk), ctypes.c_int(epi)])
                    if fuse_ln_w is not None and fuse_ln_b is not None and fuse_ln_out is not None:
                        layernorm(dY, fuse_ln_w, fuse_ln_b, fuse_ln_out)
                return
            if M <= 192 and N <= 512:
                launch(fn_g32, (M + 31) // 32, (N + 31) // 32, 1, 8, 8, 1, c_args)
            elif M <= 192:
                launch(fn_g32x64, (M + 31) // 32, (N + 63) // 64, 1, 16, 8, 1, c_args)
            elif M >= 384 and N >= 512:
                launch(fn_g64, (M + 63) // 64, (N + 63) // 64, 1, 16, 16, 1, c_args)
            else:
                launch(fn_g64, (M + 63) // 64, (N + 63) // 64, 1, 16, 16, 1, c_args)
            if fuse_ln_w is not None and fuse_ln_b is not None and fuse_ln_out is not None:
                layernorm(dY, fuse_ln_w, fuse_ln_b, fuse_ln_out)

        def record_body():
            # 0) Zero-SDMA mapped M_inv (only copy when device lacks zero-copy mapped host memory!)
            if not self._minv_mapped:
                rt.memcpy_h2d_async(self.d_minv, self.p_minv_h, B * 24, st, "graph_minv")
            # 1) Fused Multi-View Affine Crop + Norm + Pad2 + Im2Col -> [B*192, 768] FP16 (reads mapped RGB directly!)
            launch(fn_crop, 192, B, 1, 256, 1, 1, [self.d_rgb, self.d_minv, self.d_patch, ctypes.c_int(640), ctypes.c_int(480)])
            # 2) PatchEmbed GEMM + broadcast pos_embed2d[gm % 192, N] -> d_x [B*192, D]
            gemm(self.d_patch, self.w_patch, self.b_patch2d, null_p, self.d_x, M_tok, D, 768, 4)

            # 3) 12 Transformer Encoder Blocks with fused SplitK-Reduce+Residual+Next-LayerNorm (0 extra HBM read!)
            layernorm(self.d_x, self.layers[0]["ln1_w"], self.layers[0]["ln1_b"], self.d_ln)
            for li, lyr in enumerate(self.layers):
                gemm(self.d_ln, lyr["w_qkv"], lyr["b_qkv"], null_p, self.d_qkv, M_tok, 3 * D, D, 0)
                if dh == 32 and rt.backend == "cuda":
                    launch(fn_sdpa32, H, 48, B, 32, 1, 1, [self.d_qkv, self.d_attn, ctypes.c_uint(D), ctypes.c_float(self.scale)])
                else:
                    launch(fn_sdpa, H, 24, B, 64, 1, 1, [self.d_qkv, self.d_attn, ctypes.c_uint(D), ctypes.c_uint(dh), ctypes.c_float(self.scale)])
                gemm(self.d_attn, lyr["w_proj"], lyr["b_proj"], self.d_x, self.d_x2, M_tok, D, D, 2,
                     fuse_ln_w=lyr["ln2_w"], fuse_ln_b=lyr["ln2_b"], fuse_ln_out=self.d_ln)
                gemm(self.d_ln, lyr["w_fc1"], lyr["b_fc1"], null_p, self.d_mlp, M_tok, 4 * D, D, 1)
                nxt_ln_w = self.layers[li + 1]["ln1_w"] if (li + 1 < len(self.layers)) else self.lnf_w
                nxt_ln_b = self.layers[li + 1]["ln1_b"] if (li + 1 < len(self.layers)) else self.lnf_b
                gemm(self.d_mlp, lyr["w_fc2"], lyr["b_fc2"], self.d_x2, self.d_x, M_tok, D, 4 * D, 2,
                     fuse_ln_w=nxt_ln_w, fuse_ln_b=nxt_ln_b, fuse_ln_out=self.d_ln)

            # 4) Pose Head -> d_hm [B, 17, 64, 48] FP32 (Phase-Direct Zero-Buffer Deconv1 & Deconv2!)
            if self.has_deconv:
                fn_c1x1 = rt.fn("k_conv1x1_256_to_17_chw_f32")
                if self.use_direct_deconv:
                    launch(fn_dec_dir, (B * 192 + 63) // 64, 4, 4, 16, 16, 1,
                           [self.d_ln, self.w_dec1_ph, self.b_dec1, self.d_f1,
                            ctypes.c_uint(B), ctypes.c_uint(16), ctypes.c_uint(12), ctypes.c_uint(D), ctypes.c_uint(256)])
                    launch(fn_dec_dir, (B * 768 + 63) // 64, 4, 4, 16, 16, 1,
                           [self.d_f1, self.w_dec2_ph, self.b_dec2, self.d_f2,
                            ctypes.c_uint(B), ctypes.c_uint(32), ctypes.c_uint(24), ctypes.c_uint(256), ctypes.c_uint(256)])
                else:
                    fn_gath = rt.fn("k_deconv_gather_relu_f16")
                    gemm(self.d_ln, self.w_dec1, null_p, null_p, self.d_col1, M_tok, 256 * 16, D, 0)
                    launch(fn_gath, 32 * 24, B, 1, 256, 1, 1, [self.d_col1, self.b_dec1, self.d_f1, ctypes.c_int(16), ctypes.c_int(12), ctypes.c_int(256)])
                    gemm(self.d_f1, self.w_dec2, null_p, null_p, self.d_col2, B * 32 * 24, 256 * 16, 256, 0)
                    launch(fn_gath, 64 * 48, B, 1, 256, 1, 1, [self.d_col2, self.b_dec2, self.d_f2, ctypes.c_int(32), ctypes.c_int(24), ctypes.c_int(256)])
                launch(fn_c1x1, 96, B, 1, 64, 1, 1, [self.d_f2, self.w_head, self.b_head, self.d_hm])
            else:
                fn_up = rt.fn("k_relu_upsample4x_768_f16")
                fn_c3 = rt.fn("k_conv3x3_768_to_17_chw_f32")
                launch(fn_up, 3072, B, 1, 256, 1, 1, [self.d_ln, self.d_up])
                launch(fn_c3, 96, B, 1, 64, 1, 1, [self.d_up, self.w_head, self.b_head, self.d_hm])

            # 5) Fused GPU Top-3 Sub-Pixel Heatmap Peak Extractor (writes straight into zero-copy mapped host memory!)
            launch(fn_peaks, 17, B, 1, 64, 1, 1, [self.d_hm, self.d_minv, self.d_peaks])
            if not self._peaks_mapped:
                rt.memcpy_d2h_async(self.p_peaks_h, self.d_peaks, B * 17 * 3 * 4 * 4, st, "graph_peaks")

        # Warmup once before capture
        record_body()
        rt.sync_nonstall(st, timeout_s=2.0)
        refs.clear()
        refs.append(null_p)

        rt.begin_capture(st)
        record_body()
        gexec = rt.end_capture_and_instantiate(st)

        self._batch_graphs[B] = gexec
        self._batch_graph_refs[B] = refs
        if B == 1:
            self._gexec = gexec

        # Warmup graph execution
        rt.graph_launch(gexec, st, f"warmup_B{B}")
        rt.sync_nonstall(st, timeout_s=2.0)
        return gexec

    def submit_peaks_async(self, rgb_bgr: np.ndarray, M_inv: np.ndarray, *, _flush: bool = True) -> None:
        """Non-blocking B=1 ViTPose Graph submission (upload tight ROI + graph_launch; pair with `await_peaks()`)."""
        with self.rt.lock:
            if self.rt.faulted or getattr(self, "_closed", False):
                raise RuntimeError("ChronoViTPoseHIP unavailable (runtime faulted or closed)")
            self.rt.activate()
            st = self.stream
            if self._async_pending:
                self.rt.sync_nonstall(st, timeout_s=0.50)
                self._async_pending = False
            a00, a01, a02 = float(M_inv[0, 0]), float(M_inv[0, 1]), float(M_inv[0, 2])
            a10, a11, a12 = float(M_inv[1, 0]), float(M_inv[1, 1]), float(M_inv[1, 2])
            self.h_minv[0] = a00; self.h_minv[1] = a01; self.h_minv[2] = a02
            self.h_minv[3] = a10; self.h_minv[4] = a11; self.h_minv[5] = a12

            sy0 = a12
            sy1 = a10 * 191.0 + a12
            sy2 = a11 * 255.0 + a12
            sy3 = a10 * 191.0 + a11 * 255.0 + a12
            y0 = max(0, int(math.floor(min(sy0, sy1, sy2, sy3))))
            y1 = min(480, int(math.floor(max(sy0, sy1, sy2, sy3))) + 2)

            gexec = self._get_or_capture_graph(1)
            if y1 > y0:
                np.copyto(self.h_rgb[y0:y1], rgb_bgr[y0:y1])
                if not self._rgb_mapped:
                    byte_off = y0 * (640 * 3)
                    byte_len = (y1 - y0) * (640 * 3)
                    self.rt.memcpy_h2d_async(
                        ctypes.c_void_p(self.d_rgb.value + byte_off),
                        ctypes.c_void_p(self.p_rgb_h.value + byte_off),
                        byte_len, st, "rgb_band",
                    )
            self.rt.graph_launch(gexec, st, "vitpose")
            if _flush:
                # Non-blocking WDDM/CUDA command-buffer doorbell flush so GPU starts immediately while CPU overlaps!
                if self.rt.backend == "rocm" and self.hip is not None:
                    self.hip.hipEventRecord(self.rt.sync_event, st)
                    self.hip.hipEventQuery(self.rt.sync_event)
                elif self.rt.backend == "cuda" and getattr(self.rt, "cu", None) is not None:
                    self.rt.cu.cuEventRecord(self.rt.sync_event, st)
                    self.rt.cu.cuEventQuery(self.rt.sync_event)
            self._async_pending = True

    def await_peaks(self, timeout_s: float = 0.50) -> np.ndarray:
        """Synchronize the in-flight `submit_peaks_async()` ViTPose Graph and return `(17, 3, 4)` peaks."""
        with self.rt.lock:
            if self.rt.faulted or getattr(self, "_closed", False):
                raise RuntimeError("ChronoViTPoseHIP unavailable (runtime faulted or closed)")
            self.rt.activate()
            if self._async_pending:
                try:
                    self.rt.sync_nonstall(self.stream, timeout_s=timeout_s)
                finally:
                    self._async_pending = False
            return self.h_peaks

    def infer_peaks(self, rgb_bgr: np.ndarray, M_inv: np.ndarray) -> np.ndarray:
        """Upload tight ROI row-band of 640x480 BGR -> 1 Graph launch (minv+ViT+peaks) -> return (17, 3, 4) peaks!"""
        self.submit_peaks_async(rgb_bgr, M_inv, _flush=False)
        return self.await_peaks(timeout_s=0.50)

    def infer_peaks_batch(self, rgbs_bgr: list[np.ndarray], M_invs: list[np.ndarray], meanwhile: Any = None) -> np.ndarray:
        """True multi-view batched GPU inference (`B = 1..N`) in ONE Graph launch per <=8 views!

        Shares ALL ViT weights across views inside L2 / Infinity Cache -> ~2.0-2.5x higher throughput
        for 2-8+ camera Multikonnect rigs while returning exact `(B, 17, 3, 4)` Top-3 DARK sub-pixel peaks!

        `meanwhile()` is called on this thread while the GPU computes, for CPU work that does not need the result.
        """
        n_total = len(rgbs_bgr)
        if n_total == 0:
            return np.zeros((0, 17, 3, 4), dtype=np.float32)
        if n_total == 1:
            self.submit_peaks_async(rgbs_bgr[0], M_invs[0], _flush=meanwhile is not None)
            if meanwhile is not None:
                meanwhile()
            return self.await_peaks(timeout_s=0.50)[None, :, :, :].copy()
        if n_total > 8:
            chunks = [self.infer_peaks_batch(rgbs_bgr[i : i + 8], M_invs[i : i + 8], meanwhile if i == 0 else None) for i in range(0, n_total, 8)]
            return np.concatenate(chunks, axis=0)

        # Precompute affine params & tight row-band extents outside rt.lock so multi-view prep never blocks GPU lock
        prep: list[tuple[float, float, float, float, float, float, int, int]] = []
        for b in range(n_total):
            M_inv = M_invs[b]
            a00, a01, a02 = float(M_inv[0, 0]), float(M_inv[0, 1]), float(M_inv[0, 2])
            a10, a11, a12 = float(M_inv[1, 0]), float(M_inv[1, 1]), float(M_inv[1, 2])
            sy0 = a12
            sy1 = a10 * 191.0 + a12
            sy2 = a11 * 255.0 + a12
            sy3 = a10 * 191.0 + a11 * 255.0 + a12
            y0 = max(0, int(math.floor(min(sy0, sy1, sy2, sy3))))
            y1 = min(480, int(math.floor(max(sy0, sy1, sy2, sy3))) + 2)
            prep.append((a00, a01, a02, a10, a11, a12, y0, y1))

        with self.rt.lock:
            if self.rt.faulted or getattr(self, "_closed", False):
                raise RuntimeError("ChronoViTPoseHIP unavailable (runtime faulted or closed)")
            self.rt.activate()
            st = self.stream
            if self._async_pending:
                self.rt.sync_nonstall(st, timeout_s=0.50)
                self._async_pending = False
            self._ensure_batch_capacity(n_total)
            gexec = self._get_or_capture_graph(n_total)
            frame_stride_bytes = 480 * 640 * 3

            for b, (a00, a01, a02, a10, a11, a12, y0, y1) in enumerate(prep):
                self.h_minv_all[b, 0] = a00; self.h_minv_all[b, 1] = a01; self.h_minv_all[b, 2] = a02
                self.h_minv_all[b, 3] = a10; self.h_minv_all[b, 4] = a11; self.h_minv_all[b, 5] = a12
                if y1 > y0:
                    np.copyto(self.h_rgb_all[b, y0:y1], rgbs_bgr[b][y0:y1])
                    if not self._rgb_mapped:
                        byte_off = b * frame_stride_bytes + y0 * (640 * 3)
                        byte_len = (y1 - y0) * (640 * 3)
                        self.rt.memcpy_h2d_async(
                            ctypes.c_void_p(self.d_rgb.value + byte_off),
                            ctypes.c_void_p(self.p_rgb_h.value + byte_off),
                            byte_len, st, "rgb_band_batch",
                        )

            self.rt.graph_launch(gexec, st, f"vitpose_B{n_total}")
            if meanwhile is None:
                self.rt.sync_nonstall(st, timeout_s=0.75)
                return self.h_peaks_all[:n_total].copy()
            self._flush_stream(st)
            self._async_pending = True
            launched, before = time.perf_counter(), 0.0
        try:
            meanwhile()                                            # without the lock: other networks may use the GPU as well
            before = self._nap.sleep(n_total, launched)
        finally:
            with self.rt.lock:
                self.rt.activate()
                if self._async_pending:
                    try:
                        self.rt.sync_nonstall(st, timeout_s=0.75)
                    finally:
                        self._async_pending = False
                    if before:
                        self._nap.woke_up(n_total, launched, before)
                out = self.h_peaks_all[:n_total].copy()
        return out

    def _flush_stream(self, st: Any) -> None:
        """Make the driver send queued work to the GPU now instead of at the next wait."""
        if self.rt.backend == "rocm" and self.hip is not None:
            self.hip.hipEventRecord(self.rt.sync_event, st)
            self.hip.hipEventQuery(self.rt.sync_event)
        elif self.rt.backend == "cuda" and getattr(self.rt, "cu", None) is not None:
            self.rt.cu.cuEventRecord(self.rt.sync_event, st)
            self.rt.cu.cuEventQuery(self.rt.sync_event)

    def read_heatmaps(self) -> np.ndarray:
        """Debug/parity helper: read back full (17, 64, 48) FP32 heatmaps from last infer_peaks()."""
        with self.rt.lock:
            hm = np.empty((17, 64, 48), dtype=np.float32)
            self.rt.memcpy_d2h(hm, self.d_hm)
            return hm

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            with self.rt.lock:
                self.rt.activate()
                if not self.rt.faulted:
                    try:
                        self.rt.sync_nonstall(self.stream, timeout_s=0.50)
                    except Exception:
                        pass
                self._free_arena()
                for p in getattr(self, "_dev_ptrs", ()):
                    self.rt.free_dev(p)
                self._dev_ptrs.clear()
                for p in getattr(self, "_pin_ptrs", ()):
                    self.rt.free_pinned(p)
                self._pin_ptrs.clear()
                self._graph_refs.clear()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()


class ChronoViTPoseCUDA(ChronoViTPoseHIP):
    """Single-launch Chrono-CUDA Graph ViTPose / ViTPose++ engine for NVIDIA `sm_75..sm_120+` (zero PyTorch/TRT dep)."""

    def __init__(self, onnx_path: Path, device_id: int = 0) -> None:
        super().__init__(onnx_path=onnx_path, device_id=device_id, backend="cuda")


# ============================================================================
# 4. CHRONO NATIVE 48-FRAME KinectST-OccNet v5..v8 GRAPH ENGINE (12-ch & 16-ch!)
# ============================================================================
class ChronoSTOccNetV5HIP:
    """Single-launch HIP/CUDA Graph for 48-frame KinectST-OccNet v5..v8 (12-ch & 16-ch, ~0.69 ms on RX 6800S!)."""

    def __init__(self, onnx_path: Path, device_id: int = 0, backend: str = "rocm") -> None:
        import onnx
        from onnx import numpy_helper

        self.rt = _get_chrono_runtime(device_id, backend=backend)
        self.rt.activate()
        self.hip = getattr(self.rt, "hip", None)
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

        # Extract all exact weights from kinect_st_occnet_v5/v6/v7/v8.onnx (auto-detects 12-ch vs 16-ch multi-modal!)
        w_in0_np = get_node_init("in_proj/in_proj.0/MatMul").T  # (96, in_dim)
        self.in_dim = int(w_in0_np.shape[1])
        self.w_in0 = up(w_in0_np)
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

        # Persistent VRAM buffers & Zero-Copy Mapped Host+Device I/O (auto-sized to 12-ch or 16-ch multi-modal!)
        self.p_in_h, d_in_map, self.h_in, self._in_mapped = self.rt.malloc_mapped((1, 48, 20, self.in_dim), np.float32)
        self.p_out_h, d_out_map, self.h_out, self._out_mapped = self.rt.malloc_mapped((20, 10), np.float32)
        self._pin_ptrs.extend([self.p_in_h, self.p_out_h])

        self.d_in = d_in_map if self._in_mapped else alloc(48 * 20 * self.in_dim * 4)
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
        self.d_out = d_out_map if self._out_mapped else alloc(20 * 10 * 4)

        self._capture_graph()

    def _capture_graph(self) -> None:
        rt, st = self.rt, self.stream
        rt.activate()
        fn_lin = rt.fn("k_st_gemm_32x32_f32")
        fn_lin_sm = rt.fn("k_st_gemm_smallM_w32_f32")
        fn_ln = rt.fn("k_st_layernorm_f32")
        fn_ln_w32 = rt.fn("k_st_layernorm_w32_f32")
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
            rt.launch_kernel(fn, gx, gy, gz, bx, by, bz, st, arr)

        def lin(dX, dW, dB, dR, dY, M, N, K, epi=0):
            c_args = [dX, dW, dB, dR, dY, ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(epi)]
            if M <= 32 and (K & 3) == 0:
                launch(fn_lin_sm, (N + 7) // 8, M, 1, 32, 1, 1, c_args)
            else:
                launch(fn_lin, (N + 31) // 32, (M + 31) // 32, 1, 8, 8, 1, c_args)

        def ln(dX, gw, gb, dY, M, D, gelu=0):
            c_args = [dX, gw, gb, dY, ctypes.c_int(D), ctypes.c_int(gelu)]
            if M <= 256 and D in (96, 128):
                launch(fn_ln_w32, M, 1, 1, 32, 1, 1, c_args)
            else:
                launch(fn_ln, M, 1, 1, 128, 1, 1, c_args)

        def record_body():
            if not self._in_mapped:
                rt.memcpy_h2d_async(self.d_in, self.p_in_h, 48 * 20 * self.in_dim * 4, st, "graph_st_in")
            # in_proj: Linear(in_dim->96) + LN+GELU + Linear(96->96) + emb + perm[48,20,96]->[20,48,96]
            lin(self.d_in, self.w_in0, self.b_in0, null_p, self.d_a, 960, 96, self.in_dim, 0)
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

            # out_norm + Fused 4 Output Heads -> [20, 10] + graph-captured D2H readback!
            ln(self.d_h, self.out_ln_w, self.out_ln_b, self.d_hln, 20, 128, 0)
            launch(fn_hd, 20, 1, 1, 32, 1, 1, [self.d_hln, self.d_in, self.w_heads, self.b_heads, self.d_out, ctypes.c_int(self.in_dim)])
            if not self._out_mapped:
                rt.memcpy_d2h_async(self.p_out_h, self.d_out, 20 * 10 * 4, st, "graph_st_out")

        record_body()
        rt.sync_nonstall(st, timeout_s=2.0)
        self._graph_refs.clear()
        self._graph_refs.append(null_p)

        rt.begin_capture(st)
        record_body()
        self._gexec = rt.end_capture_and_instantiate(st)

        rt.graph_launch(self._gexec, st, "st_warmup")
        rt.sync_nonstall(st, timeout_s=2.0)

    def infer(self, feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run 48-frame KinectST-OccNet v5..v8 in 1 Graph launch -> (pos[1,20,3], vel[1,20,3], sigma[1,20,3], conf[1,20])."""
        with self.rt.lock:
            if self.rt.faulted or getattr(self, "_closed", False):
                raise RuntimeError("ChronoSTOccNetV5HIP unavailable (runtime faulted or closed)")
            self.rt.activate()
            if feat is not self.h_in:
                np.copyto(self.h_in, feat)
            st = self.stream
            self.rt.graph_launch(self._gexec, st, "st_occnet")
            self.rt.sync_nonstall(st, timeout_s=0.50)
            o = self.h_out
            return o[None, :, 0:3], o[None, :, 3:6], o[None, :, 6:9], o[None, :, 9]

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            with self.rt.lock:
                self.rt.activate()
                if not self.rt.faulted:
                    try:
                        self.rt.sync_nonstall(self.stream, timeout_s=0.50)
                    except Exception:
                        pass
                if getattr(self, "_gexec", None) and self._gexec.value:
                    self.rt.graph_exec_destroy(self._gexec)
                    self._gexec = ctypes.c_void_p()
                for p in getattr(self, "_dev_ptrs", ()):
                    self.rt.free_dev(p)
                self._dev_ptrs.clear()
                for p in getattr(self, "_pin_ptrs", ()):
                    self.rt.free_pinned(p)
                self._pin_ptrs.clear()
                self._graph_refs.clear()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()


class ChronoSTOccNetV5CUDA(ChronoSTOccNetV5HIP):
    """Single-launch Chrono-CUDA Graph 48-frame KinectST-OccNet v5..v8 (12-ch & 16-ch) for NVIDIA `sm_75..sm_120+`."""

    def __init__(self, onnx_path: Path, device_id: int = 0) -> None:
        super().__init__(onnx_path=onnx_path, device_id=device_id, backend="cuda")


# ============================================================================
# 5. CHRONO NATIVE 48-FRAME KinectST-OccNet v10.x BIOHYBRID SWIVEL-IK ENGINE (25-ch!)
# ============================================================================
class ChronoSTOccNetV10HIP:
    """Single-launch HIP/CUDA Graph for 48-frame KinectST-OccNet v10.x BioHybrid Swivel-IK (`2,034` ONNX -> `60` GPU nodes!)."""

    def __init__(self, onnx_path: Path, device_id: int = 0, backend: str = "rocm") -> None:
        import onnx
        from onnx import numpy_helper

        self.rt = _get_chrono_runtime(device_id, backend=backend)
        self.rt.activate()
        self.hip = getattr(self.rt, "hip", None)
        self.stream = self.rt.stream
        self._dev_ptrs: list[ctypes.c_void_p] = []
        self._pin_ptrs: list[ctypes.c_void_p] = []
        self._graph_refs: list[Any] = []
        self._gexec = ctypes.c_void_p()

        m = onnx.load(str(onnx_path))
        raw_inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
        inits = {k: v.astype(np.float32) for k, v in raw_inits.items()}

        def get_node_init(node_substr: str) -> np.ndarray:
            for n in m.graph.node:
                if node_substr in n.name:
                    for inp in n.input:
                        if inp in inits:
                            return inits[inp]
            raise KeyError(f"ST-OccNet v10 initializer not found for '{node_substr}'")

        def up(arr: np.ndarray, dtype: Any = np.float32) -> ctypes.c_void_p:
            p = self.rt.upload(np.ascontiguousarray(arr, dtype=dtype))
            self._dev_ptrs.append(p)
            return p

        def alloc(nbytes: int) -> ctypes.c_void_p:
            p = self.rt.malloc_dev(nbytes)
            self._dev_ptrs.append(p)
            return p

        # 1) Input projection + positional embeddings (auto-detects 25-ch!)
        w_in0_np = get_node_init("in_proj/in_proj.0/MatMul").T  # (96, in_dim)
        self.in_dim = int(w_in0_np.shape[1])
        self.w_in0 = up(w_in0_np)
        self.b_in0 = up(inits["in_proj.0.bias"])
        self.ln_in_w = up(inits["in_proj.1.weight"])
        self.ln_in_b = up(inits["in_proj.1.bias"])
        self.w_in3 = up(get_node_init("in_proj/in_proj.3/MatMul").T)
        self.b_in3 = up(inits["in_proj.3.bias"])
        self.j_emb = up(inits["joint_emb"].reshape(20, 96))
        self.t_emb = up(inits["time_emb"].reshape(48, 96))

        # 2) TemporalCompressBlock (T=48 -> 6, D=96)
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

        # 3) FastCausalMomentum (dw1, dw4, ln, pw, CPU constant-folded w_mom[48, 96], out_ln)
        self.fm_dw1_w = up(inits["fast_momentum.dw1.weight"].reshape(96, 3))
        self.fm_dw1_b = up(inits["fast_momentum.dw1.bias"].reshape(96))
        self.fm_dw4_w = up(inits["fast_momentum.dw4.weight"].reshape(96, 3))
        self.fm_dw4_b = up(inits["fast_momentum.dw4.bias"].reshape(96))
        self.fm_ln_w = up(inits["fast_momentum.ln.weight"].reshape(96))
        self.fm_ln_b = up(inits["fast_momentum.ln.bias"].reshape(96))
        self.fm_w_pw = up(get_node_init("fast_momentum/pw/MatMul").T)
        self.fm_b_pw = up(inits["fast_momentum.pw.bias"].reshape(96))
        log_decay = get_node_init("fast_momentum/Softplus").astype(np.float64).reshape(1, 96)
        lam = np.where(log_decay > 20.0, log_decay, np.log1p(np.exp(log_decay)))
        age_grid = np.arange(47, -1, -1, dtype=np.float64).reshape(48, 1)
        logits = -lam * age_grid
        logits -= logits.max(axis=0, keepdims=True)
        ex = np.exp(logits)
        w_mom = (ex / ex.sum(axis=0, keepdims=True)).astype(np.float32)  # (48, 96)
        self.fm_w_mom = up(w_mom)
        self.fm_out_ln_w = up(inits["fast_momentum.out_ln.weight"].reshape(96))
        self.fm_out_ln_b = up(inits["fast_momentum.out_ln.bias"].reshape(96))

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
        self.w_fuse = up(get_node_init("fuse_t8/fuse_t8.0/MatMul").T)  # (128, 768)
        self.b_fuse = up(inits["fuse_t8.0.bias"])
        self.ln_fuse_w = up(inits["fuse_t8.1.weight"])
        self.ln_fuse_b = up(inits["fuse_t8.1.bias"])

        self.sp_blocks = [load_spatial(f"spatial_blocks.{i}", f"spatial_blocks.{i}.") for i in range(4)]
        self.out_ln_w = up(inits["out_norm.weight"])
        self.out_ln_b = up(inits["out_norm.bias"])

        # 4) Head MLPs (root_mlp + 4x limb_mlps) + Packed 6 Per-Joint Heads -> W_j12[12, 128]
        def _gemm_out_in(w_key: str, out_dim: int, in_dim: int) -> np.ndarray:
            w = inits[w_key]
            if w.shape == (out_dim, in_dim):
                return w
            if w.shape == (in_dim, out_dim):
                return w.T
            raise ValueError(f"Unexpected shape {w.shape} for {w_key}, expected ({out_dim}, {in_dim})")

        self.w_r0 = up(_gemm_out_in("root_mlp.0.weight", 128, 512))
        self.b_r0 = up(inits["root_mlp.0.bias"].reshape(128))
        self.w_r2 = up(_gemm_out_in("root_mlp.2.weight", 23, 128))
        self.b_r2 = up(inits["root_mlp.2.bias"].reshape(23))

        w_l0 = np.stack([_gemm_out_in(f"limb_mlps.{l}.0.weight", 64, 384) for l in range(4)], axis=0)
        b_l0 = np.stack([inits[f"limb_mlps.{l}.0.bias"].reshape(64) for l in range(4)], axis=0)
        w_l2 = np.stack([_gemm_out_in(f"limb_mlps.{l}.2.weight", 4, 64) for l in range(4)], axis=0)
        b_l2 = np.stack([inits[f"limb_mlps.{l}.2.bias"].reshape(4) for l in range(4)], axis=0)
        self.w_l0 = up(w_l0)
        self.b_l0 = up(b_l0)
        self.w_l2 = up(w_l2)
        self.b_l2 = up(b_l2)

        w_j12 = np.concatenate([
            get_node_init("vis_denoise_head/MatMul").T,
            get_node_init("clean_gate_head/MatMul").T,
            get_node_init("vel_head/MatMul").T,
            get_node_init("vel_carry_gate/MatMul").T,
            get_node_init("sigma_head/MatMul").T,
            get_node_init("conf_head/MatMul").T,
        ], axis=0)  # (12, 128)
        b_j12 = np.concatenate([
            inits["vis_denoise_head.bias"].reshape(3),
            inits["clean_gate_head.bias"].reshape(1),
            inits["vel_head.bias"].reshape(3),
            inits["vel_carry_gate.bias"].reshape(1),
            inits["sigma_head.bias"].reshape(3),
            inits["conf_head.bias"].reshape(1),
        ], axis=0)  # (12,)
        self.w_j12 = up(w_j12)
        self.b_j12 = up(b_j12)

        # 5) Biomechanical FK + Swivel-IK constant table (read verbatim from ONNX initializers for v10.0..v10.3+ parity!)
        def _c(name: str, default: list[float], n: int) -> np.ndarray:
            arr = inits[name].reshape(-1) if name in inits else np.asarray(default, dtype=np.float32)
            assert arr.size == n, f"Const '{name}' size {arr.size} != {n}"
            return arr.astype(np.float32)

        fk_deg_scale = [75.0, 45.0, 40.0, 30.0, 55.0, 42.5, 30.0, 75.0, 55.0, 40.0, 30.0, 25.0, 30.0, 25.0, 15.0, 15.0, 15.0, 15.0]
        fk_deg_bias = [10.0, 0.0, 5.0, 0.0, 0.0, 7.5, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        consts = np.concatenate([
            _c("bone_min", [0.1745, 0.0459, 0.0459, 0.0735, 0.0735, 0.1745, 0.1745, 0.2755, 0.2755, 0.2388, 0.2388, 0.1010, 0.1010, 0.3857, 0.3857, 0.3765, 0.3765, 0.2296, 0.4500, 0.2204], 20),
            _c("bone_max", [0.7173, 0.1888, 0.1888, 0.3020, 0.3020, 0.7173, 0.7173, 1.1327, 1.1327, 0.9816, 0.9816, 0.4153, 0.4153, 1.5500, 1.5500, 1.5480, 1.5480, 0.9439, 1.5500, 0.9061], 20),
            _c("non_root_mask", [1.0] * 18 + [0.0, 1.0], 20),
            _c("fk_ang_scale", [math.radians(x) for x in fk_deg_scale], 18),
            _c("fk_ang_bias", [math.radians(x) for x in fk_deg_bias], 18),
            _c("fk_in_shift", [-0.1341] + [0.0] * 17, 18),
            _c("cos_min_flex4", [math.cos(math.radians(2.0)), math.cos(math.radians(2.0)), math.cos(math.radians(1.5)), math.cos(math.radians(1.5))], 4),
            _c("cos_max_flex4", [math.cos(math.radians(152.0)), math.cos(math.radians(152.0)), math.cos(math.radians(150.0)), math.cos(math.radians(150.0))], 4),
            _c("swivel_max4", [math.radians(65.0), math.radians(65.0), math.radians(45.0), math.radians(45.0)], 4),
            _c("ws_x_lo4", [-0.78, -0.78, -0.62, -0.62], 4),
            _c("ws_x_hi4", [0.98, 0.98, 0.62, 0.62], 4),
            _c("ws_y_lo4", [-0.98, -0.98, -1.02, -1.02], 4),
            _c("ws_y_hi4", [0.98, 0.98, 0.55, 0.55], 4),
            _c("ws_z_lo4", [-0.42, -0.42, -0.68, -0.68], 4),
            _c("ws_z_hi4", [0.98, 0.98, 0.98, 0.98], 4),
            _c("ws_r_cap4", [0.98, 0.98, 0.99, 0.99], 4),
            _c("rest_u4", [0.85, 0.85, 0.94, 0.94], 4),
            _c("rest_r4", [0.12, 0.12, 0.0, 0.0], 4),
        ], axis=0)  # (162,)
        assert consts.size == 162
        self.d_consts = up(consts, np.float32)

        par_def = [17, 0, 0, 1, 2, 17, 17, 5, 6, 7, 8, 18, 18, 11, 12, 13, 14, 19, 18, 18]
        par_arr = raw_inits["bone_parent_idx"].reshape(20).astype(np.int32) if "bone_parent_idx" in raw_inits else np.asarray(par_def, dtype=np.int32)
        self.d_par_idx = up(par_arr, np.int32)

        # 6) Persistent VRAM Buffers & Zero-Copy Mapped Host+Device I/O
        self.p_in_h, d_in_map, self.h_in, self._in_mapped = self.rt.malloc_mapped((1, 48, 20, self.in_dim), np.float32)
        self.p_out_h, d_out_map, self.h_out, self._out_mapped = self.rt.malloc_mapped((20, 10), np.float32)
        self._pin_ptrs.extend([self.p_in_h, self.p_out_h])

        self.d_in = d_in_map if self._in_mapped else alloc(48 * 20 * self.in_dim * 4)
        self.d_a = alloc(48 * 20 * 96 * 4)
        self.d_b = alloc(48 * 20 * 96 * 4)
        self.d_jt = alloc(20 * 48 * 96 * 4)
        self.d_fm_ln = alloc(20 * 48 * 96 * 4)
        self.d_xt_m = alloc(20 * 48 * 96 * 4)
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
        self.d_cat8 = alloc(20 * 768 * 4)
        self.d_h = alloc(20 * 128 * 4)
        self.d_h2 = alloc(20 * 128 * 4)
        self.d_hln = alloc(20 * 128 * 4)
        self.d_hqkv = alloc(20 * 384 * 4)
        self.d_hatt = alloc(20 * 128 * 4)
        self.d_hffn = alloc(20 * 256 * 4)
        self.d_cp = alloc(23 * 4)
        self.d_lp = alloc(16 * 4)
        self.d_j12 = alloc(20 * 12 * 4)
        self.d_out = d_out_map if self._out_mapped else alloc(20 * 10 * 4)

        self._capture_graph()

    def _capture_graph(self) -> None:
        rt, st = self.rt, self.stream
        rt.activate()
        fn_lin = rt.fn("k_st_gemm_32x32_f32")
        fn_lin_sm = rt.fn("k_st_gemm_smallM_w32_f32")
        fn_ln = rt.fn("k_st_layernorm_f32")
        fn_ln_w32 = rt.fn("k_st_layernorm_w32_f32")
        fn_emb = rt.fn("k_st_add_emb_transpose_f32")
        fn_sl6 = rt.fn("k_st_slice_last6_f32")
        fn_ta = rt.fn("k_st_temp_attn_f32")
        fn_p1 = rt.fn("k_st_perm_20x6_to_6x20_f32")
        fn_sa = rt.fn("k_st_spatial_attn_f32")
        fn_dw14 = rt.fn("k_st_v10_dw14_f32")
        fn_mom = rt.fn("k_st_v10_mom_prewall_pack_f32")
        fn_mlps = rt.fn("k_st_v10_head_mlps_f32")
        fn_ik = rt.fn("k_st_v10_bio_swivel_ik_f32")
        null_p = ctypes.c_void_p(0)
        self._graph_refs.append(null_p)

        def launch(fn, gx, gy, gz, bx, by, bz, c_args):
            arr = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
            self._graph_refs.append((c_args, arr))
            rt.launch_kernel(fn, gx, gy, gz, bx, by, bz, st, arr)

        def lin(dX, dW, dB, dR, dY, M, N, K, epi=0):
            c_args = [dX, dW, dB, dR, dY, ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(epi)]
            if M <= 32 and (K & 3) == 0:
                launch(fn_lin_sm, (N + 7) // 8, M, 1, 32, 1, 1, c_args)
            else:
                launch(fn_lin, (N + 31) // 32, (M + 31) // 32, 1, 8, 8, 1, c_args)

        def ln(dX, gw, gb, dY, M, D, gelu=0):
            c_args = [dX, gw, gb, dY, ctypes.c_int(D), ctypes.c_int(gelu)]
            if M <= 256 and D in (96, 128):
                launch(fn_ln_w32, M, 1, 1, 32, 1, 1, c_args)
            else:
                launch(fn_ln, M, 1, 1, 128, 1, 1, c_args)

        def record_body():
            if not self._in_mapped:
                rt.memcpy_h2d_async(self.d_in, self.p_in_h, 48 * 20 * self.in_dim * 4, st, "graph_v10_in")
            # 1) in_proj + emb + perm[48,20,96]->[20,48,96]
            lin(self.d_in, self.w_in0, self.b_in0, null_p, self.d_a, 960, 96, self.in_dim, 0)
            ln(self.d_a, self.ln_in_w, self.ln_in_b, self.d_b, 960, 96, 1)
            lin(self.d_b, self.w_in3, self.b_in3, null_p, self.d_a, 960, 96, 96, 0)
            launch(fn_emb, 48, 20, 1, 96, 1, 1, [self.d_a, self.j_emb, self.t_emb, self.d_jt])

            # 2) TemporalCompressBlock (48 -> 6, D=96)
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

            # 3) Mid SpatialGraphBlock (B=6, J=20, D=96)
            launch(fn_p1, 6, 20, 1, 96, 1, 1, [self.d_q6, self.d_sp6])
            sp = self.mid_sp
            ln(self.d_sp6, sp["n1_w"], sp["n1_b"], self.d_sp6_ln, 120, 96, 0)
            lin(self.d_sp6_ln, sp["w_qkv"], sp["b_qkv"], null_p, self.d_sp6_qkv, 120, 288, 96, 0)
            launch(fn_sa, 4, 120, 1, 32, 1, 1, [self.d_sp6_qkv, sp["gbias"], self.d_sp6_att, ctypes.c_int(96), ctypes.c_int(24), ctypes.c_float(1.0 / math.sqrt(24.0))])
            lin(self.d_sp6_att, sp["w_proj"], sp["b_proj"], self.d_sp6, self.d_sp6_2, 120, 96, 96, 2)
            ln(self.d_sp6_2, sp["n2_w"], sp["n2_b"], self.d_sp6_ln, 120, 96, 0)
            lin(self.d_sp6_ln, sp["w_f0"], sp["b_f0"], null_p, self.d_sp6_ffn, 120, 192, 96, 1)
            lin(self.d_sp6_ffn, sp["w_f2"], sp["b_f2"], self.d_sp6_2, self.d_sp6, 120, 96, 192, 2)

            # 4) FastCausalMomentum + Pre-Wall Visibility Readout + Pack -> d_cat8[20, 768]
            launch(fn_dw14, 20, 1, 1, 96, 1, 1, [
                self.d_jt, self.fm_dw1_w, self.fm_dw1_b, self.fm_dw4_w, self.fm_dw4_b,
                self.fm_ln_w, self.fm_ln_b, self.d_fm_ln,
            ])
            lin(self.d_fm_ln, self.fm_w_pw, self.fm_b_pw, self.d_jt, self.d_xt_m, 960, 96, 96, 4)
            launch(fn_mom, 20, 1, 1, 96, 1, 1, [
                self.d_xt_m, self.d_sp6, self.d_in, self.fm_w_mom,
                self.fm_out_ln_w, self.fm_out_ln_b, self.d_cat8, ctypes.c_int(self.in_dim),
            ])

            # 5) fuse_t8: [20, 768] -> Linear(768->128) + LN+GELU
            lin(self.d_cat8, self.w_fuse, self.b_fuse, null_p, self.d_h2, 20, 128, 768, 0)
            ln(self.d_h2, self.ln_fuse_w, self.ln_fuse_b, self.d_h, 20, 128, 1)

            # 6) 4x SpatialGraphBlock (B=1, J=20, D=128, dh=32)
            for blk in self.sp_blocks:
                ln(self.d_h, blk["n1_w"], blk["n1_b"], self.d_hln, 20, 128, 0)
                lin(self.d_hln, blk["w_qkv"], blk["b_qkv"], null_p, self.d_hqkv, 20, 384, 128, 0)
                launch(fn_sa, 4, 20, 1, 32, 1, 1, [self.d_hqkv, blk["gbias"], self.d_hatt, ctypes.c_int(128), ctypes.c_int(32), ctypes.c_float(1.0 / math.sqrt(32.0))])
                lin(self.d_hatt, blk["w_proj"], blk["b_proj"], self.d_h, self.d_h2, 20, 128, 128, 2)
                ln(self.d_h2, blk["n2_w"], blk["n2_b"], self.d_hln, 20, 128, 0)
                lin(self.d_hln, blk["w_f0"], blk["b_f0"], null_p, self.d_hffn, 20, 256, 128, 1)
                lin(self.d_hffn, blk["w_f2"], blk["b_f2"], self.d_h2, self.d_h, 20, 128, 256, 2)

            # 7) out_norm + Fused Head MLPs + Exact BioHybrid Swivel-IK -> [20, 10] + D2H!
            ln(self.d_h, self.out_ln_w, self.out_ln_b, self.d_hln, 20, 128, 0)
            launch(fn_mlps, 25, 1, 1, 128, 1, 1, [
                self.d_hln, self.w_r0, self.b_r0, self.w_r2, self.b_r2,
                self.w_l0, self.b_l0, self.w_l2, self.b_l2, self.w_j12, self.b_j12,
                self.d_cp, self.d_lp, self.d_j12,
            ])
            launch(fn_ik, 1, 1, 1, 32, 1, 1, [
                self.d_in, self.d_cp, self.d_lp, self.d_j12, self.d_consts, self.d_par_idx,
                self.d_out, ctypes.c_int(self.in_dim),
            ])
            if not self._out_mapped:
                rt.memcpy_d2h_async(self.p_out_h, self.d_out, 20 * 10 * 4, st, "graph_v10_out")

        record_body()
        rt.sync_nonstall(st, timeout_s=2.0)
        self._graph_refs.clear()
        self._graph_refs.append(null_p)

        rt.begin_capture(st)
        record_body()
        self._gexec = rt.end_capture_and_instantiate(st)

        rt.graph_launch(self._gexec, st, "st_v10_warmup")
        rt.sync_nonstall(st, timeout_s=2.0)

    def infer(self, feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run 48-frame KinectST-OccNet v10.x in 1 Graph launch -> (pos[1,20,3], vel[1,20,3], sigma[1,20,3], conf[1,20])."""
        with self.rt.lock:
            if self.rt.faulted or getattr(self, "_closed", False):
                raise RuntimeError("ChronoSTOccNetV10HIP unavailable (runtime faulted or closed)")
            self.rt.activate()
            if feat is not self.h_in:
                np.copyto(self.h_in, feat)
            st = self.stream
            self.rt.graph_launch(self._gexec, st, "st_occnet_v10")
            self.rt.sync_nonstall(st, timeout_s=0.50)
            o = self.h_out
            return o[None, :, 0:3], o[None, :, 3:6], o[None, :, 6:9], o[None, :, 9]

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            with self.rt.lock:
                self.rt.activate()
                if not self.rt.faulted:
                    try:
                        self.rt.sync_nonstall(self.stream, timeout_s=0.50)
                    except Exception:
                        pass
                if getattr(self, "_gexec", None) and self._gexec.value:
                    self.rt.graph_exec_destroy(self._gexec)
                    self._gexec = ctypes.c_void_p()
                for p in getattr(self, "_dev_ptrs", ()):
                    self.rt.free_dev(p)
                self._dev_ptrs.clear()
                for p in getattr(self, "_pin_ptrs", ()):
                    self.rt.free_pinned(p)
                self._pin_ptrs.clear()
                self._graph_refs.clear()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()


class ChronoSTOccNetV10CUDA(ChronoSTOccNetV10HIP):
    """Single-launch Chrono-CUDA Graph 48-frame KinectST-OccNet v10.x BioHybrid Swivel-IK for NVIDIA `sm_75..sm_120+`."""

    def __init__(self, onnx_path: Path, device_id: int = 0) -> None:
        super().__init__(onnx_path=onnx_path, device_id=device_id, backend="cuda")


# ============================================================================
# 6. CHRONO NATIVE 48-FRAME KinectST-OccNet v11 BIOHYBRID-OOF ENGINE (32-ch, 5 Outputs!)
# ============================================================================
class ChronoSTOccNetV11HIP:
    """Single-launch HIP/CUDA Graph for 48-frame KinectST-OccNet v11 BioHybrid-OOF (`32-ch` -> 5 outputs, `<0.75 ms` dGPU / `<0.95 ms` 680M!)."""

    def __init__(self, onnx_path: Path, device_id: int = 0, backend: str = "rocm") -> None:
        import onnx
        from onnx import numpy_helper

        self.rt = _get_chrono_runtime(device_id, backend=backend)
        self.rt.activate()
        self.hip = getattr(self.rt, "hip", None)
        self.stream = self.rt.stream
        self.num_outputs: int = 5
        self._dev_ptrs: list[ctypes.c_void_p] = []
        self._pin_ptrs: list[ctypes.c_void_p] = []
        self._graph_refs: list[Any] = []
        self._gexec = ctypes.c_void_p()

        m = onnx.load(str(onnx_path))
        raw_inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
        for n in m.graph.node:
            if n.op_type == "Constant" and n.output:
                for attr in n.attribute:
                    if attr.name == "value":
                        raw_inits[n.output[0]] = numpy_helper.to_array(attr.t)
        changed = True
        while changed:
            changed = False
            for n in m.graph.node:
                if n.op_type == "Identity" and n.input and n.output:
                    src, dst = n.input[0], n.output[0]
                    if src in raw_inits and dst not in raw_inits:
                        raw_inits[dst] = raw_inits[src]
                        changed = True
        inits = {k: v.astype(np.float32) for k, v in raw_inits.items()}

        def get_node_init(node_substr: str) -> np.ndarray:
            for n in m.graph.node:
                if node_substr in n.name:
                    for inp in n.input:
                        if inp in inits:
                            return inits[inp]
            raise KeyError(f"ST-OccNet v11 initializer not found for '{node_substr}'")

        def up(arr: np.ndarray, dtype: Any = np.float32) -> ctypes.c_void_p:
            p = self.rt.upload(np.ascontiguousarray(arr, dtype=dtype))
            self._dev_ptrs.append(p)
            return p

        def alloc(nbytes: int) -> ctypes.c_void_p:
            p = self.rt.malloc_dev(nbytes)
            self._dev_ptrs.append(p)
            return p

        # 1) Input projection + positional embeddings (auto-detects 32-ch!)
        w_in0_np = get_node_init("in_proj/in_proj.0/MatMul").T  # (96, in_dim=32)
        self.in_dim = int(w_in0_np.shape[1])
        self.w_in0 = up(w_in0_np)
        self.b_in0 = up(inits["in_proj.0.bias"])
        self.ln_in_w = up(inits["in_proj.1.weight"])
        self.ln_in_b = up(inits["in_proj.1.bias"])
        self.w_in3 = up(get_node_init("in_proj/in_proj.3/MatMul").T)
        self.b_in3 = up(inits["in_proj.3.bias"])
        self.j_emb = up(inits["joint_emb"].reshape(20, 96))
        self.t_emb = up(inits["time_emb"].reshape(48, 96))

        # 2) TemporalCompressBlock (T=48 -> 6, D=96)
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

        # 3) FastCausalMomentum (dw1, dw4, ln, pw, CPU constant-folded w_mom[48, 96], out_ln)
        self.fm_dw1_w = up(inits["fast_momentum.dw1.weight"].reshape(96, 3))
        self.fm_dw1_b = up(inits["fast_momentum.dw1.bias"].reshape(96))
        self.fm_dw4_w = up(inits["fast_momentum.dw4.weight"].reshape(96, 3))
        self.fm_dw4_b = up(inits["fast_momentum.dw4.bias"].reshape(96))
        self.fm_ln_w = up(inits["fast_momentum.ln.weight"].reshape(96))
        self.fm_ln_b = up(inits["fast_momentum.ln.bias"].reshape(96))
        self.fm_w_pw = up(get_node_init("fast_momentum/pw/MatMul").T)
        self.fm_b_pw = up(inits["fast_momentum.pw.bias"].reshape(96))
        log_decay = get_node_init("fast_momentum/Softplus").astype(np.float64).reshape(1, 96)
        lam = np.where(log_decay > 20.0, log_decay, np.log1p(np.exp(log_decay)))
        age_grid = np.arange(47, -1, -1, dtype=np.float64).reshape(48, 1)
        logits = -lam * age_grid
        logits -= logits.max(axis=0, keepdims=True)
        ex = np.exp(logits)
        w_mom = (ex / ex.sum(axis=0, keepdims=True)).astype(np.float32)  # (48, 96)
        self.fm_w_mom = up(w_mom)
        self.fm_out_ln_w = up(inits["fast_momentum.out_ln.weight"].reshape(96))
        self.fm_out_ln_b = up(inits["fast_momentum.out_ln.bias"].reshape(96))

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
        self.w_fuse = up(get_node_init("fuse_t8/fuse_t8.0/MatMul").T)  # (128, 768)
        self.b_fuse = up(inits["fuse_t8.0.bias"])
        self.ln_fuse_w = up(inits["fuse_t8.1.weight"])
        self.ln_fuse_b = up(inits["fuse_t8.1.bias"])

        self.sp_blocks = [load_spatial(f"spatial_blocks.{i}", f"spatial_blocks.{i}.") for i in range(4)]
        self.out_ln_w = up(inits["out_norm.weight"])
        self.out_ln_b = up(inits["out_norm.bias"])

        # 4) Head MLPs (root_mlp + 4x limb_mlps + v11 3-bit contact_head) + Packed 6 Per-Joint Heads -> W_j12[12, 128]
        def _gemm_out_in(w_key: str, out_dim: int, in_dim: int) -> np.ndarray:
            w = inits[w_key]
            if w.shape == (out_dim, in_dim):
                return w
            if w.shape == (in_dim, out_dim):
                return w.T
            raise ValueError(f"Unexpected shape {w.shape} for {w_key}, expected ({out_dim}, {in_dim})")

        self.w_r0 = up(_gemm_out_in("root_mlp.0.weight", 128, 512))
        self.b_r0 = up(inits["root_mlp.0.bias"].reshape(128))
        self.w_r2 = up(_gemm_out_in("root_mlp.2.weight", 23, 128))
        self.b_r2 = up(inits["root_mlp.2.bias"].reshape(23))

        w_l0 = np.stack([_gemm_out_in(f"limb_mlps.{l}.0.weight", 64, 384) for l in range(4)], axis=0)
        b_l0 = np.stack([inits[f"limb_mlps.{l}.0.bias"].reshape(64) for l in range(4)], axis=0)
        w_l2 = np.stack([_gemm_out_in(f"limb_mlps.{l}.2.weight", 4, 64) for l in range(4)], axis=0)
        b_l2 = np.stack([inits[f"limb_mlps.{l}.2.bias"].reshape(4) for l in range(4)], axis=0)
        self.w_l0 = up(w_l0)
        self.b_l0 = up(b_l0)
        self.w_l2 = up(w_l2)
        self.b_l2 = up(b_l2)

        if "contact_head.weight" in inits:
            w_cnt = _gemm_out_in("contact_head.weight", 3, 512)
        else:
            w_raw = get_node_init("contact_head")
            w_cnt = w_raw if w_raw.shape == (3, 512) else w_raw.T
        self.w_cnt = up(w_cnt)
        self.b_cnt = up(inits["contact_head.bias"].reshape(3))

        w_j12 = np.concatenate([
            get_node_init("vis_denoise_head/MatMul").T,
            get_node_init("clean_gate_head/MatMul").T,
            get_node_init("vel_head/MatMul").T,
            get_node_init("vel_carry_gate/MatMul").T,
            get_node_init("sigma_head/MatMul").T,
            get_node_init("conf_head/MatMul").T,
        ], axis=0)  # (12, 128)
        b_j12 = np.concatenate([
            inits["vis_denoise_head.bias"].reshape(3),
            inits["clean_gate_head.bias"].reshape(1),
            inits["vel_head.bias"].reshape(3),
            inits["vel_carry_gate.bias"].reshape(1),
            inits["sigma_head.bias"].reshape(3),
            inits["conf_head.bias"].reshape(1),
        ], axis=0)  # (12,)
        self.w_j12 = up(w_j12)
        self.b_j12 = up(b_j12)

        # 5) Biomechanical FK + Swivel-IK + v11 Pelvis-Reach constant table (182 floats)
        def _c(name: str, default: list[float], n: int) -> np.ndarray:
            arr = inits[name].reshape(-1) if name in inits else np.asarray(default, dtype=np.float32)
            assert arr.size == n, f"Const '{name}' size {arr.size} != {n}"
            return arr.astype(np.float32)

        fk_deg_scale = [75.0, 45.0, 40.0, 30.0, 55.0, 42.5, 30.0, 75.0, 55.0, 40.0, 30.0, 25.0, 30.0, 25.0, 15.0, 15.0, 15.0, 15.0]
        fk_deg_bias = [10.0, 0.0, 5.0, 0.0, 0.0, 7.5, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        pelv_reach_def = [
            2.20, 2.20, 2.20, 2.20, 2.20,
            2.00, 2.00, 2.60, 2.60, 3.20, 3.20,
            2.00, 2.00, 2.60, 2.60, 3.20, 3.20,
            2.20, 1.60, 1.60,
        ]
        consts = np.concatenate([
            _c("bone_min", [0.1745, 0.0459, 0.0459, 0.0735, 0.0735, 0.1745, 0.1745, 0.2755, 0.2755, 0.2388, 0.2388, 0.1010, 0.1010, 0.3857, 0.3857, 0.3765, 0.3765, 0.2296, 0.4500, 0.2204], 20),
            _c("bone_max", [0.7173, 0.1888, 0.1888, 0.3020, 0.3020, 0.7173, 0.7173, 1.1327, 1.1327, 0.9816, 0.9816, 0.4153, 0.4153, 1.5500, 1.5500, 1.5480, 1.5480, 0.9439, 1.5500, 0.9061], 20),
            _c("non_root_mask", [1.0] * 18 + [0.0, 1.0], 20),
            _c("fk_ang_scale", [math.radians(x) for x in fk_deg_scale], 18),
            _c("fk_ang_bias", [math.radians(x) for x in fk_deg_bias], 18),
            _c("fk_in_shift", [-0.1341] + [0.0] * 17, 18),
            _c("cos_min_flex4", [math.cos(math.radians(2.0)), math.cos(math.radians(2.0)), math.cos(math.radians(1.5)), math.cos(math.radians(1.5))], 4),
            _c("cos_max_flex4", [math.cos(math.radians(152.0)), math.cos(math.radians(152.0)), math.cos(math.radians(150.0)), math.cos(math.radians(150.0))], 4),
            _c("swivel_max4", [math.radians(65.0), math.radians(65.0), math.radians(45.0), math.radians(45.0)], 4),
            _c("ws_x_lo4", [-0.78, -0.78, -0.62, -0.62], 4),
            _c("ws_x_hi4", [0.98, 0.98, 0.62, 0.62], 4),
            _c("ws_y_lo4", [-0.98, -0.98, -1.02, -1.02], 4),
            _c("ws_y_hi4", [0.98, 0.98, 0.55, 0.55], 4),
            _c("ws_z_lo4", [-0.42, -0.42, -0.68, -0.68], 4),
            _c("ws_z_hi4", [0.98, 0.98, 0.98, 0.98], 4),
            _c("ws_r_cap4", [0.98, 0.98, 0.99, 0.99], 4),
            _c("rest_u4", [0.85, 0.85, 0.94, 0.94], 4),
            _c("rest_r4", [0.12, 0.12, 0.0, 0.0], 4),
            _c("pelv_reach_lim", pelv_reach_def, 20),
        ], axis=0)  # (182,)
        assert consts.size == 182
        self.d_consts = up(consts, np.float32)

        par_def = [17, 0, 0, 1, 2, 17, 17, 5, 6, 7, 8, 18, 18, 11, 12, 13, 14, 19, 18, 18]
        par_arr = raw_inits["bone_parent_idx"].reshape(20).astype(np.int32) if "bone_parent_idx" in raw_inits else np.asarray(par_def, dtype=np.int32)
        self.d_par_idx = up(par_arr, np.int32)

        # 6) Persistent VRAM Buffers & Zero-Copy Mapped Host+Device I/O (0 memcpy_h2d, 0 memcpy_d2h on HIP & CUDA!)
        self.p_in_h, d_in_map, self.h_in, self._in_mapped = self.rt.malloc_mapped((1, 48, 20, self.in_dim), np.float32)
        self.p_out_h, d_out_map, self.h_out_flat, self._out_mapped = self.rt.malloc_mapped((203,), np.float32)
        self.h_out = self.h_out_flat[:200].reshape(20, 10)
        self.h_contact = self.h_out_flat[200:203].reshape(1, 3)
        self._pin_ptrs.extend([self.p_in_h, self.p_out_h])

        self.d_in = d_in_map if self._in_mapped else alloc(48 * 20 * self.in_dim * 4)
        self.d_a = alloc(48 * 20 * 96 * 4)
        self.d_b = alloc(48 * 20 * 96 * 4)
        self.d_jt = alloc(20 * 48 * 96 * 4)
        self.d_fm_ln = alloc(20 * 48 * 96 * 4)
        self.d_xt_m = alloc(20 * 48 * 96 * 4)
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
        self.d_cat8 = alloc(20 * 768 * 4)
        self.d_h = alloc(20 * 128 * 4)
        self.d_h2 = alloc(20 * 128 * 4)
        self.d_hln = alloc(20 * 128 * 4)
        self.d_hqkv = alloc(20 * 384 * 4)
        self.d_hatt = alloc(20 * 128 * 4)
        self.d_hffn = alloc(20 * 256 * 4)
        self.d_cp = alloc(23 * 4)
        self.d_lp = alloc(16 * 4)
        self.d_contact = alloc(16)
        self.d_j12 = alloc(20 * 12 * 4)
        self.d_out = d_out_map if self._out_mapped else alloc(203 * 4)

        self._capture_graph()

    def _capture_graph(self) -> None:
        rt, st = self.rt, self.stream
        rt.activate()
        fn_lin = rt.fn("k_st_gemm_32x32_f32")
        fn_lin_sm = rt.fn("k_st_gemm_smallM_w32_f32")
        fn_ln = rt.fn("k_st_layernorm_f32")
        fn_ln_w32 = rt.fn("k_st_layernorm_w32_f32")
        fn_emb = rt.fn("k_st_add_emb_transpose_f32")
        fn_sl6 = rt.fn("k_st_slice_last6_f32")
        fn_ta = rt.fn("k_st_temp_attn_f32")
        fn_p1 = rt.fn("k_st_perm_20x6_to_6x20_f32")
        fn_sa = rt.fn("k_st_spatial_attn_f32")
        fn_dw14 = rt.fn("k_st_v10_dw14_f32")
        fn_mom = rt.fn("k_st_v10_mom_prewall_pack_f32")
        fn_mlps = rt.fn("k_st_v11_head_mlps_f32")
        fn_ik = rt.fn("k_st_v11_bio_swivel_ik_f32")
        null_p = ctypes.c_void_p(0)
        self._graph_refs.append(null_p)

        def launch(fn, gx, gy, gz, bx, by, bz, c_args):
            arr = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
            self._graph_refs.append((c_args, arr))
            rt.launch_kernel(fn, gx, gy, gz, bx, by, bz, st, arr)

        def lin(dX, dW, dB, dR, dY, M, N, K, epi=0):
            c_args = [dX, dW, dB, dR, dY, ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(epi)]
            if M <= 32 and (K & 3) == 0:
                launch(fn_lin_sm, (N + 7) // 8, M, 1, 32, 1, 1, c_args)
            else:
                launch(fn_lin, (N + 31) // 32, (M + 31) // 32, 1, 8, 8, 1, c_args)

        def ln(dX, gw, gb, dY, M, D, gelu=0):
            c_args = [dX, gw, gb, dY, ctypes.c_int(D), ctypes.c_int(gelu)]
            if M <= 256 and D in (96, 128):
                launch(fn_ln_w32, M, 1, 1, 32, 1, 1, c_args)
            else:
                launch(fn_ln, M, 1, 1, 128, 1, 1, c_args)

        def record_body():
            # Zero-SDMA mapped input (falls back to graph-captured H2D only if mapped unavailable)
            if not self._in_mapped:
                rt.memcpy_h2d_async(self.d_in, self.p_in_h, 48 * 20 * self.in_dim * 4, st, "graph_v11_in")
            # 1) in_proj + emb + perm[48,20,96]->[20,48,96]
            lin(self.d_in, self.w_in0, self.b_in0, null_p, self.d_a, 960, 96, self.in_dim, 0)
            ln(self.d_a, self.ln_in_w, self.ln_in_b, self.d_b, 960, 96, 1)
            lin(self.d_b, self.w_in3, self.b_in3, null_p, self.d_a, 960, 96, 96, 0)
            launch(fn_emb, 48, 20, 1, 96, 1, 1, [self.d_a, self.j_emb, self.t_emb, self.d_jt])

            # 2) TemporalCompressBlock (48 -> 6, D=96)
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

            # 3) Mid SpatialGraphBlock (B=6, J=20, D=96)
            launch(fn_p1, 6, 20, 1, 96, 1, 1, [self.d_q6, self.d_sp6])
            sp = self.mid_sp
            ln(self.d_sp6, sp["n1_w"], sp["n1_b"], self.d_sp6_ln, 120, 96, 0)
            lin(self.d_sp6_ln, sp["w_qkv"], sp["b_qkv"], null_p, self.d_sp6_qkv, 120, 288, 96, 0)
            launch(fn_sa, 4, 120, 1, 32, 1, 1, [self.d_sp6_qkv, sp["gbias"], self.d_sp6_att, ctypes.c_int(96), ctypes.c_int(24), ctypes.c_float(1.0 / math.sqrt(24.0))])
            lin(self.d_sp6_att, sp["w_proj"], sp["b_proj"], self.d_sp6, self.d_sp6_2, 120, 96, 96, 2)
            ln(self.d_sp6_2, sp["n2_w"], sp["n2_b"], self.d_sp6_ln, 120, 96, 0)
            lin(self.d_sp6_ln, sp["w_f0"], sp["b_f0"], null_p, self.d_sp6_ffn, 120, 192, 96, 1)
            lin(self.d_sp6_ffn, sp["w_f2"], sp["b_f2"], self.d_sp6_2, self.d_sp6, 120, 96, 192, 2)

            # 4) FastCausalMomentum + Pre-Wall Visibility Readout + Pack -> d_cat8[20, 768]
            launch(fn_dw14, 20, 1, 1, 96, 1, 1, [
                self.d_jt, self.fm_dw1_w, self.fm_dw1_b, self.fm_dw4_w, self.fm_dw4_b,
                self.fm_ln_w, self.fm_ln_b, self.d_fm_ln,
            ])
            lin(self.d_fm_ln, self.fm_w_pw, self.fm_b_pw, self.d_jt, self.d_xt_m, 960, 96, 96, 4)
            launch(fn_mom, 20, 1, 1, 96, 1, 1, [
                self.d_xt_m, self.d_sp6, self.d_in, self.fm_w_mom,
                self.fm_out_ln_w, self.fm_out_ln_b, self.d_cat8, ctypes.c_int(self.in_dim),
            ])

            # 5) fuse_t8: [20, 768] -> Linear(768->128) + LN+GELU
            lin(self.d_cat8, self.w_fuse, self.b_fuse, null_p, self.d_h2, 20, 128, 768, 0)
            ln(self.d_h2, self.ln_fuse_w, self.ln_fuse_b, self.d_h, 20, 128, 1)

            # 6) 4x SpatialGraphBlock (B=1, J=20, D=128, dh=32)
            for blk in self.sp_blocks:
                ln(self.d_h, blk["n1_w"], blk["n1_b"], self.d_hln, 20, 128, 0)
                lin(self.d_hln, blk["w_qkv"], blk["b_qkv"], null_p, self.d_hqkv, 20, 384, 128, 0)
                launch(fn_sa, 4, 20, 1, 32, 1, 1, [self.d_hqkv, blk["gbias"], self.d_hatt, ctypes.c_int(128), ctypes.c_int(32), ctypes.c_float(1.0 / math.sqrt(32.0))])
                lin(self.d_hatt, blk["w_proj"], blk["b_proj"], self.d_h, self.d_h2, 20, 128, 128, 2)
                ln(self.d_h2, blk["n2_w"], blk["n2_b"], self.d_hln, 20, 128, 0)
                lin(self.d_hln, blk["w_f0"], blk["b_f0"], null_p, self.d_hffn, 20, 256, 128, 1)
                lin(self.d_hffn, blk["w_f2"], blk["b_f2"], self.d_h2, self.d_h, 20, 128, 256, 2)

            # 7) out_norm + Fused v11 Head MLPs (incl. contact_head) + BioHybrid-OOF Swivel-IK -> [203] + D2H!
            ln(self.d_h, self.out_ln_w, self.out_ln_b, self.d_hln, 20, 128, 0)
            launch(fn_mlps, 26, 1, 1, 128, 1, 1, [
                self.d_hln, self.w_r0, self.b_r0, self.w_r2, self.b_r2,
                self.w_l0, self.b_l0, self.w_l2, self.b_l2,
                self.w_cnt, self.b_cnt, self.w_j12, self.b_j12,
                self.d_cp, self.d_lp, self.d_contact, self.d_j12,
            ])
            launch(fn_ik, 1, 1, 1, 32, 1, 1, [
                self.d_in, self.d_cp, self.d_lp, self.d_j12, self.d_contact,
                self.d_consts, self.d_par_idx, self.d_out, ctypes.c_int(self.in_dim),
            ])
            if not self._out_mapped:
                rt.memcpy_d2h_async(self.p_out_h, self.d_out, 203 * 4, st, "graph_v11_out")

        record_body()
        rt.sync_nonstall(st, timeout_s=2.0)
        self._graph_refs.clear()
        self._graph_refs.append(null_p)

        rt.begin_capture(st)
        record_body()
        self._gexec = rt.end_capture_and_instantiate(st)

        rt.graph_launch(self._gexec, st, "st_v11_warmup")
        rt.sync_nonstall(st, timeout_s=2.0)

    def infer(self, feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run 48-frame KinectST-OccNet v11 in 1 Graph launch -> (pos[1,20,3], vel[1,20,3], sigma[1,20,3], conf[1,20], contact[1,3])."""
        with self.rt.lock:
            if self.rt.faulted or getattr(self, "_closed", False):
                raise RuntimeError("ChronoSTOccNetV11HIP unavailable (runtime faulted or closed)")
            self.rt.activate()
            if feat is not self.h_in:
                np.copyto(self.h_in, feat)
            st = self.stream
            self.rt.graph_launch(self._gexec, st, "st_occnet_v11")
            self.rt.sync_nonstall(st, timeout_s=0.50)
            o = self.h_out
            return o[None, :, 0:3], o[None, :, 3:6], o[None, :, 6:9], o[None, :, 9], self.h_contact

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            with self.rt.lock:
                self.rt.activate()
                if not self.rt.faulted:
                    try:
                        self.rt.sync_nonstall(self.stream, timeout_s=0.50)
                    except Exception:
                        pass
                if getattr(self, "_gexec", None) and self._gexec.value:
                    self.rt.graph_exec_destroy(self._gexec)
                    self._gexec = ctypes.c_void_p()
                for p in getattr(self, "_dev_ptrs", ()):
                    self.rt.free_dev(p)
                self._dev_ptrs.clear()
                for p in getattr(self, "_pin_ptrs", ()):
                    self.rt.free_pinned(p)
                self._pin_ptrs.clear()
                self._graph_refs.clear()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()


class ChronoSTOccNetV11CUDA(ChronoSTOccNetV11HIP):
    """Single-launch Chrono-CUDA Graph 48-frame KinectST-OccNet v11 BioHybrid-OOF for NVIDIA `sm_75..sm_120+`."""

    def __init__(self, onnx_path: Path, device_id: int = 0) -> None:
        super().__init__(onnx_path=onnx_path, device_id=device_id, backend="cuda")
