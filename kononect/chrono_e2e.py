"""Kononect Zero-SDK End-to-End GPU Compute Runtime (`kononect/chrono_e2e.py`).

100% CUDA-Toolkit-less & ROCm-SDK-less end-to-end GPU compute engine built purely
on top of `phystools/ChronoLogic Engine v0.2.0+` (`chronologic >= 4.3.0`,
backwards-compatible with `chrono_engine >= 0.1.3`):
  - ZERO `nvrtc`, ZERO `hiprtc`, ZERO `clang++`, ZERO `nvcc`, ZERO `torch`,
    ZERO `onnxruntime`, ZERO `DirectML`!
  - Executes through `ChronoLogic Engine v0.2.0`'s lock-free `ChronoDropInShim` (`cu*`/`hip*`
    C-ABI, `4.25 us/launch`, UAF-safe `fast_backend`, `ScopedWinHighResTimer`, WDDM
    250 ms non-stall sync, first-class `cu_event_*` / `cu_mem_alloc_host` / async DMA):
      * AMD RDNA2 (`gfx1030/1032/1035/1036`) via ChronoLogic Engine's clean-room O(N)
        loop-liveness `translate_ptx_to_rdna2_hsaco()` binary ELF64 `.hsaco` compiler (`0 B` spills!)
      * NVIDIA CUDA (`sm_75..sm_120+`) via direct `nvcuda.dll` / `libcuda.so.1` PTX JIT
  - Integrates first-class **`ChronoBLAS`** (`chronologic_engine.blas.ChronoBLAS` — 9 zero-spill
    multi-vendor GPU kernels: Skinny Split-K, `64x64`/`128x64` FP32/TF32 SGEMM, Tensor-Core /
    WMMA / RDNA2 `v_dot2c_f32_f16` FP16/BF16 GEMM, single-X-load `fused_swiglu`, and zero-HBM
    LDS-resident `persistent_mlp2`), plus portable PTX kernels, precompiled 24-kernel zero-spill
    `ChronoMLOps` fast paths, AND `ChronoVM v2` inside ONE SINGLE `cuGraphLaunch` on ONE
    contiguous 256B-aligned VRAM arena!
"""

from __future__ import annotations

import ctypes
from ctypes import (
    byref,
    c_float,
    c_int,
    c_size_t,
    c_uint,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct
from typing import Any, Sequence

import numpy as np

from kononect.cuda_rtc import ptx80_target


# ============================================================================
# 1. PORTABLE PURE-PTX 8.0 KONONECT KERNEL EMITTERS (0 COMPILERS REQUIRED!)
# ============================================================================

def _f32_hex(val: float) -> str:
    """Format a Python float as an exact PTX 8.0 IEEE-754 hex float literal (`0fXXXXXXXX`)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08x}"


_SYM_REG_RE = re.compile(r"%(p|rd|r|s|f)_[A-Za-z0-9_]+")


def _canonicalize_ptx_regs(ptx_template: str) -> str:
    """Map readable symbolic regs (`%r_tid`, `%f_acc`, ...) to strict PTX 8.0 `%r0..%rN` + exact `.reg` decls."""
    maps: dict[str, dict[str, str]] = {"p": {}, "r": {}, "s": {}, "rd": {}, "f": {}}

    def _repl(m: re.Match[str]) -> str:
        prefix = m.group(1)
        tok = m.group(0)
        mp = maps[prefix]
        if tok not in mp:
            mp[tok] = f"%{prefix}{len(mp)}"
        return mp[tok]

    body = _SYM_REG_RE.sub(_repl, ptx_template)
    decls: list[str] = []
    for prefix, ptx_ty in (("p", ".pred"), ("r", ".u32"), ("s", ".s32"), ("rd", ".u64"), ("f", ".f32")):
        cnt = len(maps[prefix])
        if cnt > 0:
            decls.append(f"    .reg {ptx_ty} %{prefix}<{cnt}>;")
    return body.replace("    // __REG_DECLS__", "\n".join(decls))


def emit_ptx_gemm16_lds_f32(target: str = "sm_80") -> str:
    """Emit high-occupancy portable 16x16x16 LDS-tiled GEMM + bias (`C[M,N] = A[M,K] @ W[N,K]^T + bias[N]`).

    - Tuned to <= 32 VGPRs (8 waves/SIMD max occupancy on RDNA2 Wave32!) via manual PTX reg reuse.
    - Bank-conflict-free `.shared` LDS (`sA[256]` stride-16 + `sB[272]` stride-17 = `2,112 B`) + `bar.sync 0`.
    - L2-persistent column-major tile order (`tm = bid % grid_m`, `tn = bid / grid_m`).
    - Ideal for narrow projections (`N < 192`, e.g., ST-OccNet `D=96`) where occupancy hides `lgkmcnt` latency.
    """
    unrolled_fma: list[str] = []
    for kk in range(16):
        off_b = kk * 4
        unrolled_fma.append(
            f"        ld.shared.f32 %f_a, [%r_sa_row + {off_b}];\n"
            f"        ld.shared.f32 %f_b, [%r_sb_row + {off_b}];\n"
            f"        fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;"
        )
    fma_body = "\n".join(unrolled_fma)

    return _canonicalize_ptx_regs(f"""\
.version 8.0
.target {target}
.address_size 64

.visible .entry kononect_ptx_gemm16_lds_f32(
    .param .u64 p_A,
    .param .u64 p_W,
    .param .u64 p_bias,
    .param .u64 p_C,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .u32 p_grid_m
) {{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[272];
    // __REG_DECLS__

    ld.param.u64 %rd_A,      [p_A];
    ld.param.u64 %rd_W,      [p_W];
    ld.param.u64 %rd_bias,   [p_bias];
    ld.param.u64 %rd_C,      [p_C];
    ld.param.u32 %r_M,       [p_M];
    ld.param.u32 %r_N,       [p_N];
    ld.param.u32 %r_K,       [p_K];
    ld.param.u32 %r_gm,      [p_grid_m];

    // 1D block -> (ty=%r_tmp0, tx=%r_tx) in 16x16; L2-persistent column-major grid -> (tm, tn)
    mov.u32 %r_tmp1, %tid.x;
    shr.u32 %r_tmp0, %r_tmp1, 4;
    and.b32 %r_tx,   %r_tmp1, 15;

    // Precompute LDS byte addresses while tid(%r_tmp1) and ty(%r_tmp0) are live
    mov.u32 %r_sa_st, sA;
    shl.b32 %r_tmp1, %r_tmp1, 2;
    add.u32 %r_sa_st, %r_sa_st, %r_tmp1;

    mul.lo.u32 %r_tmp1, %r_tmp0, 17;
    add.u32 %r_tmp1, %r_tmp1, %r_tx;
    shl.b32 %r_tmp1, %r_tmp1, 2;
    mov.u32 %r_sb_st, sB;
    add.u32 %r_sb_st, %r_sb_st, %r_tmp1;

    shl.b32 %r_tmp1, %r_tmp0, 6;
    mov.u32 %r_sa_row, sA;
    add.u32 %r_sa_row, %r_sa_row, %r_tmp1;

    mul.lo.u32 %r_tmp1, %r_tx, 17;
    shl.b32 %r_tmp1, %r_tmp1, 2;
    mov.u32 %r_sb_row, sB;
    add.u32 %r_sb_row, %r_sb_row, %r_tmp1;

    // Decompose block id (reusing %r_tmp1 for bid, %r_k_ok for tm/colbase)
    mov.u32 %r_tmp1, %ctaid.x;
    rem.u32 %r_k_ok, %r_tmp1, %r_gm;
    div.u32 %r_tmp1, %r_tmp1, %r_gm;

    shl.b32 %r_row,  %r_k_ok, 4;
    add.u32 %r_row,  %r_row,  %r_tmp0;
    shl.b32 %r_k_ok, %r_tmp1, 4;
    add.u32 %r_col,  %r_k_ok, %r_tx;
    add.u32 %r_wrow, %r_k_ok, %r_tmp0;

    setp.lt.u32 %p_ok, %r_row,  %r_M;
    selp.u32 %r_row_ok,  1, 0, %p_ok;
    setp.lt.u32 %p_ok, %r_wrow, %r_N;
    selp.u32 %r_wrow_ok, 1, 0, %p_ok;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_k0, 0;

L_KTILE:
    setp.ge.u32 %p_kdone, %r_k0, %r_K;
    @%p_kdone bra L_KEND;

    add.u32 %r_tmp0, %r_k0, %r_tx;
    setp.lt.u32 %p_ok, %r_tmp0, %r_K;
    selp.u32 %r_k_ok, 1, 0, %p_ok;

    // Coalesced load sA[ty, tx]
    and.b32 %r_tmp1, %r_row_ok, %r_k_ok;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_row, %r_K, %r_tmp0;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_A, %rd_off;
    mov.f32 %f_a, 0f00000000;
    @%p_in ld.global.f32 %f_a, [%rd_ptr];
    st.shared.f32 [%r_sa_st], %f_a;

    // Coalesced load sB[ty, tx]
    and.b32 %r_tmp1, %r_wrow_ok, %r_k_ok;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_wrow, %r_K, %r_tmp0;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_W, %rd_off;
    mov.f32 %f_b, 0f00000000;
    @%p_in ld.global.f32 %f_b, [%rd_ptr];
    st.shared.f32 [%r_sb_st], %f_b;

    bar.sync 0;

{fma_body}

    bar.sync 0;
    add.u32 %r_k0, %r_k0, 16;
    bra L_KTILE;

L_KEND:
    // Reuse dead LDS addr regs (%r_sa_st=col_ok, %r_sb_st=hasb) to keep VGPR <= 32!
    setp.lt.u32 %p_ok, %r_col, %r_N;
    selp.u32 %r_sa_st, 1, 0, %p_ok;
    setp.ne.u64 %p_hasb, %rd_bias, 0;
    selp.u32 %r_sb_st, 1, 0, %p_hasb;

    and.b32 %r_tmp1, %r_sb_st, %r_sa_st;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mov.f32 %f_b, 0f00000000;
    mul.wide.u32 %rd_off, %r_col, 4;
    add.u64 %rd_ptr, %rd_bias, %rd_off;
    @%p_in ld.global.f32 %f_b, [%rd_ptr];
    add.f32 %f_acc, %f_acc, %f_b;

    and.b32 %r_tmp1, %r_row_ok, %r_sa_st;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_row, %r_N, %r_col;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_C, %rd_off;
    @%p_in st.global.f32 [%rd_ptr], %f_acc;

    ret;
}}
""")


def emit_ptx_gemm_lds_f32(target: str = "sm_80") -> str:
    """Emit portable 32x32x16 2x2 register-tiled LDS GEMM + bias (`C[M,N] = A[M,K] @ W[N,K]^T + bias[N]`).

    - Tuned to <= 40 VGPRs (+50% occupancy vs naive 56 VGPR: 6 waves/SIMD on RDNA2 Wave32!).
    - 2x2 register blocking per thread (`c00, c01, c10, c11`) -> 2x fewer global reloads on wide `N >= 192`!
    - Bank-conflict-free `.shared` LDS (`sA[512]` stride-16 + `sB[544]` stride-17 = `4,224 B`) + `bar.sync 0`.
    - L2-persistent column-major tile order (`tile_m = bid % grid_m`, `tile_n = bid / grid_m`).
    - Strictly uniform forward-exit + unconditional backedge loop (`ptx_to_rdna2` EXEC-safe!).
    """
    unrolled_fma: list[str] = []
    for kk in range(16):
        off_b = kk * 4
        unrolled_fma.append(
            f"        ld.shared.f32 %f_a0, [%r_sa_row + {off_b}];\n"
            f"        ld.shared.f32 %f_a1, [%r_sa_row + {1024 + off_b}];\n"
            f"        ld.shared.f32 %f_b0, [%r_sb_row + {off_b}];\n"
            f"        ld.shared.f32 %f_b1, [%r_sb_row + {1088 + off_b}];\n"
            f"        fma.rn.f32 %f_c00, %f_a0, %f_b0, %f_c00;\n"
            f"        fma.rn.f32 %f_c01, %f_a0, %f_b1, %f_c01;\n"
            f"        fma.rn.f32 %f_c10, %f_a1, %f_b0, %f_c10;\n"
            f"        fma.rn.f32 %f_c11, %f_a1, %f_b1, %f_c11;"
        )
    fma_body = "\n".join(unrolled_fma)

    return _canonicalize_ptx_regs(f"""\
.version 8.0
.target {target}
.address_size 64

.visible .entry kononect_ptx_gemm_lds_f32(
    .param .u64 p_A,
    .param .u64 p_W,
    .param .u64 p_bias,
    .param .u64 p_C,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .u32 p_grid_m
) {{
    .shared .align 4 .f32 sA[512];
    .shared .align 4 .f32 sB[544];
    // __REG_DECLS__

    ld.param.u64 %rd_A,      [p_A];
    ld.param.u64 %rd_W,      [p_W];
    ld.param.u64 %rd_bias,   [p_bias];
    ld.param.u64 %rd_C,      [p_C];
    ld.param.u32 %r_M,       [p_M];
    ld.param.u32 %r_N,       [p_N];
    ld.param.u32 %r_K,       [p_K];
    ld.param.u32 %r_gm,      [p_grid_m];

    // 1D block -> (ty=%r_tmp0, tx=%r_tx) in 16x16; reuse dead prologue temps to stay <= 40 VGPR!
    mov.u32 %r_tmp1, %tid.x;
    shr.u32 %r_tmp0, %r_tmp1, 4;
    and.b32 %r_tx,   %r_tmp1, 15;

    // Precompute LDS base byte addresses (+1024/+1088 reaches second 16-row half with 0 extra regs!)
    mov.u32 %r_sa_st, sA;
    shl.b32 %r_tmp1, %r_tmp1, 2;
    add.u32 %r_sa_st, %r_sa_st, %r_tmp1;

    mul.lo.u32 %r_tmp1, %r_tmp0, 17;
    add.u32 %r_tmp1, %r_tmp1, %r_tx;
    shl.b32 %r_tmp1, %r_tmp1, 2;
    mov.u32 %r_sb_st, sB;
    add.u32 %r_sb_st, %r_sb_st, %r_tmp1;

    shl.b32 %r_tmp1, %r_tmp0, 6;
    mov.u32 %r_sa_row, sA;
    add.u32 %r_sa_row, %r_sa_row, %r_tmp1;

    mul.lo.u32 %r_tmp1, %r_tx, 17;
    shl.b32 %r_tmp1, %r_tmp1, 2;
    mov.u32 %r_sb_row, sB;
    add.u32 %r_sb_row, %r_sb_row, %r_tmp1;

    // L2-persistent column-major grid -> (tm=%r_k_ok, tn=%r_tmp1)
    mov.u32 %r_tmp1, %ctaid.x;
    rem.u32 %r_k_ok, %r_tmp1, %r_gm;
    div.u32 %r_tmp1, %r_tmp1, %r_gm;

    shl.b32 %r_row0, %r_k_ok, 5;
    add.u32 %r_row0, %r_row0, %r_tmp0;
    add.u32 %r_row1, %r_row0, 16;

    shl.b32 %r_k_ok, %r_tmp1, 5;
    add.u32 %r_col0,  %r_k_ok, %r_tx;
    add.u32 %r_col1,  %r_col0, 16;
    add.u32 %r_wrow0, %r_k_ok, %r_tmp0;
    add.u32 %r_wrow1, %r_wrow0, 16;

    // Precompute row & wrow bounds flags
    setp.lt.u32 %p_ok, %r_row0,  %r_M;
    selp.u32 %r_row0_ok,  1, 0, %p_ok;
    setp.lt.u32 %p_ok, %r_row1,  %r_M;
    selp.u32 %r_row1_ok,  1, 0, %p_ok;
    setp.lt.u32 %p_ok, %r_wrow0, %r_N;
    selp.u32 %r_wrow0_ok, 1, 0, %p_ok;
    setp.lt.u32 %p_ok, %r_wrow1, %r_N;
    selp.u32 %r_wrow1_ok, 1, 0, %p_ok;

    mov.f32 %f_c00, 0f00000000;
    mov.f32 %f_c01, 0f00000000;
    mov.f32 %f_c10, 0f00000000;
    mov.f32 %f_c11, 0f00000000;
    mov.u32 %r_k0, 0;

L_KTILE:
    setp.ge.u32 %p_kdone, %r_k0, %r_K;
    @%p_kdone bra L_KEND;

    add.u32 %r_tmp0, %r_k0, %r_tx;
    setp.lt.u32 %p_ok, %r_tmp0, %r_K;
    selp.u32 %r_k_ok, 1, 0, %p_ok;

    // Coalesced load sA[ty, tx] and sA[ty+16, tx]
    and.b32 %r_tmp1, %r_row0_ok, %r_k_ok;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_row0, %r_K, %r_tmp0;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_A, %rd_off;
    mov.f32 %f_a0, 0f00000000;
    @%p_in ld.global.f32 %f_a0, [%rd_ptr];
    st.shared.f32 [%r_sa_st], %f_a0;

    and.b32 %r_tmp1, %r_row1_ok, %r_k_ok;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_row1, %r_K, %r_tmp0;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_A, %rd_off;
    mov.f32 %f_a1, 0f00000000;
    @%p_in ld.global.f32 %f_a1, [%rd_ptr];
    st.shared.f32 [%r_sa_st + 1024], %f_a1;

    // Coalesced load sB[ty, tx] and sB[ty+16, tx]
    and.b32 %r_tmp1, %r_wrow0_ok, %r_k_ok;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_wrow0, %r_K, %r_tmp0;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_W, %rd_off;
    mov.f32 %f_b0, 0f00000000;
    @%p_in ld.global.f32 %f_b0, [%rd_ptr];
    st.shared.f32 [%r_sb_st], %f_b0;

    and.b32 %r_tmp1, %r_wrow1_ok, %r_k_ok;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_wrow1, %r_K, %r_tmp0;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_W, %rd_off;
    mov.f32 %f_b1, 0f00000000;
    @%p_in ld.global.f32 %f_b1, [%rd_ptr];
    st.shared.f32 [%r_sb_st + 1088], %f_b1;

    bar.sync 0;

{fma_body}

    bar.sync 0;
    add.u32 %r_k0, %r_k0, 16;
    bra L_KTILE;

L_KEND:
    // Reuse dead LDS address regs (%r_sa_st=col0_ok, %r_sb_st=col1_ok, %r_sa_row=hasb) -> <= 40 VGPR!
    setp.lt.u32 %p_ok, %r_col0, %r_N;
    selp.u32 %r_sa_st, 1, 0, %p_ok;
    setp.lt.u32 %p_ok, %r_col1, %r_N;
    selp.u32 %r_sb_st, 1, 0, %p_ok;

    setp.ne.u64 %p_hasb, %rd_bias, 0;
    selp.u32 %r_sa_row, 1, 0, %p_hasb;

    // Optional bias load for col0 & col1
    and.b32 %r_tmp1, %r_sa_row, %r_sa_st;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mov.f32 %f_b0, 0f00000000;
    mul.wide.u32 %rd_off, %r_col0, 4;
    add.u64 %rd_ptr, %rd_bias, %rd_off;
    @%p_in ld.global.f32 %f_b0, [%rd_ptr];

    and.b32 %r_tmp1, %r_sa_row, %r_sb_st;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mov.f32 %f_b1, 0f00000000;
    mul.wide.u32 %rd_off, %r_col1, 4;
    add.u64 %rd_ptr, %rd_bias, %rd_off;
    @%p_in ld.global.f32 %f_b1, [%rd_ptr];

    add.f32 %f_c00, %f_c00, %f_b0;
    add.f32 %f_c10, %f_c10, %f_b0;
    add.f32 %f_c01, %f_c01, %f_b1;
    add.f32 %f_c11, %f_c11, %f_b1;

    // 4 branch-free predicated stores for 2x2 output sub-tile
    and.b32 %r_tmp1, %r_row0_ok, %r_sa_st;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_row0, %r_N, %r_col0;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_C, %rd_off;
    @%p_in st.global.f32 [%rd_ptr], %f_c00;

    and.b32 %r_tmp1, %r_row0_ok, %r_sb_st;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_row0, %r_N, %r_col1;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_C, %rd_off;
    @%p_in st.global.f32 [%rd_ptr], %f_c01;

    and.b32 %r_tmp1, %r_row1_ok, %r_sa_st;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_row1, %r_N, %r_col0;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_C, %rd_off;
    @%p_in st.global.f32 [%rd_ptr], %f_c10;

    and.b32 %r_tmp1, %r_row1_ok, %r_sb_st;
    setp.ne.u32 %p_in, %r_tmp1, 0;
    mad.lo.u32 %r_tmp1, %r_row1, %r_N, %r_col1;
    mul.wide.u32 %rd_off, %r_tmp1, 4;
    add.u64 %rd_ptr, %rd_C, %rd_off;
    @%p_in st.global.f32 [%rd_ptr], %f_c11;

    ret;
}}
""")


def emit_ptx_rgb_affine_norm_chw_f32(target: str = "sm_80") -> str:
    """Emit portable PTX 8.0 bilinear RGB `uint8` affine crop + BGR->RGB + ImageNet norm -> CHW FP32.

    Matches `cv2.warpAffine(INTER_LINEAR, borderValue=(114,114,114))` + ViTPose ImageNet
    normalization (`mean=[123.675, 116.28, 103.53]`, `std=[58.395, 57.12, 57.375]`).
    Uses 4-byte-aligned `ld.global.u32` + byte shift extraction so ZERO `ld.global.u8` is required!
    """
    c_114 = _f32_hex(114.0)
    c_m_r = _f32_hex(123.675)
    c_m_g = _f32_hex(116.28)
    c_m_b = _f32_hex(103.53)
    c_is_r = _f32_hex(1.0 / 58.395)
    c_is_g = _f32_hex(1.0 / 57.12)
    c_is_b = _f32_hex(1.0 / 57.375)

    def _sample_corner(tag: str, fx_reg: str, fy_reg: str, ix_reg: str, iy_reg: str, wt_reg: str) -> str:
        """Emit branch-free in-bounds bilinear tap (border=114.0) using 4B-aligned u32 byte loads."""
        return f"""\
    // Corner {tag}: float bounds check (0 <= px < img_w && 0 <= py < img_h) -> 0 unsigned-setp bug!
    setp.ge.f32 %p_x0, {fx_reg}, 0f00000000;
    setp.lt.f32 %p_x1, {fx_reg}, %f_iw;
    setp.ge.f32 %p_y0, {fy_reg}, 0f00000000;
    setp.lt.f32 %p_y1, {fy_reg}, %f_ih;
    selp.u32 %r_ok0, 1, 0, %p_x0;
    selp.u32 %r_ok1, 1, 0, %p_x1;
    and.b32  %r_ok0, %r_ok0, %r_ok1;
    selp.u32 %r_ok1, 1, 0, %p_y0;
    and.b32  %r_ok0, %r_ok0, %r_ok1;
    selp.u32 %r_ok1, 1, 0, %p_y1;
    and.b32  %r_ok0, %r_ok0, %r_ok1;
    setp.ne.u32 %p_ib, %r_ok0, 0;

    // Safe clamped indices when OOB so address calc is harmless and predicated loads never fire OOB
    selp.u32 %r_cx, {ix_reg}, 0, %p_ib;
    selp.u32 %r_cy, {iy_reg}, 0, %p_ib;
    mad.lo.u32 %r_pix, %r_cy, %r_iw, %r_cx;
    mul.lo.u32 %r_boff, %r_pix, 3;

    // Load 2 consecutive 4B-aligned u32 words containing bytes [boff, boff+1, boff+2]
    and.b32 %r_woff, %r_boff, 0xfffffffc;
    and.b32 %r_rem,  %r_boff, 3;
    cvt.u64.u32 %rd_off, %r_woff;
    add.u64 %rd_ptr, %rd_bgr, %rd_off;
    mov.u32 %r_w0, 0;
    mov.u32 %r_w1, 0;
    @%p_ib ld.global.u32 %r_w0, [%rd_ptr];
    // Load second u32 word ONLY when boff crosses a 4-byte boundary (rem >= 2, i.e., byte_off+2 in next word!)
    setp.ge.u32 %p_cross, %r_rem, 2;
    selp.u32 %r_ok1, 1, 0, %p_cross;
    and.b32  %r_ok1, %r_ok0, %r_ok1;
    setp.ne.u32 %p_ldw1, %r_ok1, 0;
    @%p_ldw1 ld.global.u32 %r_w1, [%rd_ptr + 4];

    // Extract B (byte +0)
    shl.b32 %r_sh, %r_rem, 3;
    shr.u32 %r_val, %r_w0, %r_sh;
    and.b32 %r_val, %r_val, 255;
    cvt.rn.f32.u32 %f_cb, %r_val;
    selp.f32 %f_cb, %f_cb, {c_114}, %p_ib;

    // Extract G (byte +1: in w0 if rem<=2 else byte 0 of w1)
    add.u32 %r_b1, %r_rem, 1;
    setp.ge.u32 %p_hi, %r_b1, 4;
    selp.u32 %r_wsrc, %r_w1, %r_w0, %p_hi;
    and.b32 %r_b1, %r_b1, 3;
    shl.b32 %r_sh, %r_b1, 3;
    shr.u32 %r_val, %r_wsrc, %r_sh;
    and.b32 %r_val, %r_val, 255;
    cvt.rn.f32.u32 %f_cg, %r_val;
    selp.f32 %f_cg, %f_cg, {c_114}, %p_ib;

    // Extract R (byte +2: in w0 if rem<=1 else byte (rem-2) of w1)
    add.u32 %r_b2, %r_rem, 2;
    setp.ge.u32 %p_hi, %r_b2, 4;
    selp.u32 %r_wsrc, %r_w1, %r_w0, %p_hi;
    and.b32 %r_b2, %r_b2, 3;
    shl.b32 %r_sh, %r_b2, 3;
    shr.u32 %r_val, %r_wsrc, %r_sh;
    and.b32 %r_val, %r_val, 255;
    cvt.rn.f32.u32 %f_cr, %r_val;
    selp.f32 %f_cr, %f_cr, {c_114}, %p_ib;

    fma.rn.f32 %f_acc_b, {wt_reg}, %f_cb, %f_acc_b;
    fma.rn.f32 %f_acc_g, {wt_reg}, %f_cg, %f_acc_g;
    fma.rn.f32 %f_acc_r, {wt_reg}, %f_cr, %f_acc_r;"""

    c00 = _sample_corner("00", "%f_x0", "%f_y0", "%r_x0", "%r_y0", "%f_w00")
    c01 = _sample_corner("01", "%f_x1", "%f_y0", "%r_x1", "%r_y0", "%f_w01")
    c10 = _sample_corner("10", "%f_x0", "%f_y1", "%r_x0", "%r_y1", "%f_w10")
    c11 = _sample_corner("11", "%f_x1", "%f_y1", "%r_x1", "%r_y1", "%f_w11")

    return _canonicalize_ptx_regs(f"""\
.version 8.0
.target {target}
.address_size 64

.visible .entry kononect_ptx_rgb_affine_norm_chw_f32(
    .param .u64 p_bgr,
    .param .u64 p_minv,
    .param .u64 p_out,
    .param .u32 p_img_w,
    .param .u32 p_img_h,
    .param .u32 p_out_w,
    .param .u32 p_out_h
) {{
    // __REG_DECLS__

    ld.param.u64 %rd_bgr,  [p_bgr];
    ld.param.u64 %rd_minv, [p_minv];
    ld.param.u64 %rd_out,  [p_out];
    ld.param.u32 %r_iw,    [p_img_w];
    ld.param.u32 %r_ih,    [p_img_h];
    ld.param.u32 %r_ow,    [p_out_w];
    ld.param.u32 %r_oh,    [p_out_h];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_nt,  %ntid.x;
    mad.lo.u32 %r_idx, %r_bid, %r_nt, %r_tid;
    mul.lo.u32 %r_hw,  %r_ow,  %r_oh;
    setp.ge.u32 %p_oob, %r_idx, %r_hw;
    @%p_oob bra L_EXIT;

    div.u32 %r_oy, %r_idx, %r_ow;
    rem.u32 %r_ox, %r_idx, %r_ow;
    cvt.rn.f32.u32 %f_ox, %r_ox;
    cvt.rn.f32.u32 %f_oy, %r_oy;
    cvt.rn.f32.u32 %f_iw, %r_iw;
    cvt.rn.f32.u32 %f_ih, %r_ih;

    // Load 2x3 inverse affine transform M_inv
    ld.global.f32 %f_a00, [%rd_minv];
    ld.global.f32 %f_a01, [%rd_minv + 4];
    ld.global.f32 %f_a02, [%rd_minv + 8];
    ld.global.f32 %f_a10, [%rd_minv + 12];
    ld.global.f32 %f_a11, [%rd_minv + 16];
    ld.global.f32 %f_a12, [%rd_minv + 20];

    fma.rn.f32 %f_sx, %f_a00, %f_ox, %f_a02;
    fma.rn.f32 %f_sx, %f_a01, %f_oy, %f_sx;
    fma.rn.f32 %f_sy, %f_a10, %f_ox, %f_a12;
    fma.rn.f32 %f_sy, %f_a11, %f_oy, %f_sy;

    // Exact IEEE floor(sx), floor(sy) via trunc + negative fractional adjustment
    cvt.rzi.s32.f32 %s_x0, %f_sx;
    cvt.rn.f32.s32  %f_x0, %s_x0;
    setp.lt.f32 %p_neg, %f_sx, %f_x0;
    mov.b32 %r_x0, %s_x0;
    sub.u32 %r_xm1, %r_x0, 1;
    sub.f32 %f_xm1, %f_x0, 0f3f800000;
    selp.u32 %r_x0, %r_xm1, %r_x0, %p_neg;
    selp.f32 %f_x0, %f_xm1, %f_x0, %p_neg;

    cvt.rzi.s32.f32 %s_y0, %f_sy;
    cvt.rn.f32.s32  %f_y0, %s_y0;
    setp.lt.f32 %p_neg, %f_sy, %f_y0;
    mov.b32 %r_y0, %s_y0;
    sub.u32 %r_ym1, %r_y0, 1;
    sub.f32 %f_ym1, %f_y0, 0f3f800000;
    selp.u32 %r_y0, %r_ym1, %r_y0, %p_neg;
    selp.f32 %f_y0, %f_ym1, %f_y0, %p_neg;

    add.u32 %r_x1, %r_x0, 1;
    add.u32 %r_y1, %r_y0, 1;
    add.f32 %f_x1, %f_x0, 0f3f800000;
    add.f32 %f_y1, %f_y0, 0f3f800000;

    sub.f32 %f_fx, %f_sx, %f_x0;
    sub.f32 %f_fy, %f_sy, %f_y0;
    sub.f32 %f_omx, 0f3f800000, %f_fx;
    sub.f32 %f_omy, 0f3f800000, %f_fy;
    mul.f32 %f_w00, %f_omx, %f_omy;
    mul.f32 %f_w01, %f_fx,  %f_omy;
    mul.f32 %f_w10, %f_omx, %f_fy;
    mul.f32 %f_w11, %f_fx,  %f_fy;

    mov.f32 %f_acc_b, 0f00000000;
    mov.f32 %f_acc_g, 0f00000000;
    mov.f32 %f_acc_r, 0f00000000;

{c00}
{c01}
{c10}
{c11}

    // BGR -> RGB ImageNet normalization -> CHW FP32 [3, out_h, out_w]
    sub.f32 %f_nr, %f_acc_r, {c_m_r};
    mul.f32 %f_nr, %f_nr,    {c_is_r};
    sub.f32 %f_ng, %f_acc_g, {c_m_g};
    mul.f32 %f_ng, %f_ng,    {c_is_g};
    sub.f32 %f_nb, %f_acc_b, {c_m_b};
    mul.f32 %f_nb, %f_nb,    {c_is_b};

    mul.wide.u32 %rd_off, %r_idx, 4;
    mul.wide.u32 %rd_hw,  %r_hw,  4;
    add.u64 %rd_p0, %rd_out, %rd_off;
    st.global.f32 [%rd_p0], %f_nr;
    add.u64 %rd_p1, %rd_p0, %rd_hw;
    st.global.f32 [%rd_p1], %f_ng;
    add.u64 %rd_p2, %rd_p1, %rd_hw;
    st.global.f32 [%rd_p2], %f_nb;

L_EXIT:
    ret;
}}
""")


def emit_ptx_heatmap_dark_peak_f32(target: str = "sm_80") -> str:
    """Emit portable PTX 8.0 Heatmap Argmax + DARK Quadratic Sub-Pixel Peak Extractor (`[K,H,W] -> [K,3]`).

    Uses Wave32 `shfl.sync.bfly.b32` + `.shared` LDS (`64 B`) + `bar.sync 0`.
    1 block (`256` threads = 8 Wave32 warps) per keypoint `k = %ctaid.x`.
    Outputs `(x_sub, y_sub, max_val)` per keypoint with exact 3x3 parabolic/DARK sub-pixel offset!
    """
    c_neg_inf = _f32_hex(-1e30)
    c_half = _f32_hex(0.5)
    c_nhalf = _f32_hex(-0.5)
    c_two = _f32_hex(2.0)
    c_eps = _f32_hex(1e-4)

    def _bfly_argmax(deltas: tuple[int, ...]) -> str:
        lines: list[str] = []
        for d in deltas:
            lines.append(
                f"    shfl.sync.bfly.b32 %f_ov, %f_bv, {d}, 31, 0xffffffff;\n"
                f"    shfl.sync.bfly.b32 %r_oi, %r_bi, {d}, 31, 0xffffffff;\n"
                f"    setp.gt.f32 %p_gt, %f_ov, %f_bv;\n"
                f"    setp.eq.f32 %p_eq, %f_ov, %f_bv;\n"
                f"    setp.lt.u32 %p_il, %r_oi, %r_bi;\n"
                f"    selp.u32 %r_t0, 1, 0, %p_eq;\n"
                f"    selp.u32 %r_t1, 1, 0, %p_il;\n"
                f"    and.b32  %r_t0, %r_t0, %r_t1;\n"
                f"    selp.u32 %r_t1, 1, 0, %p_gt;\n"
                f"    or.b32   %r_t0, %r_t0, %r_t1;\n"
                f"    setp.ne.u32 %p_take, %r_t0, 0;\n"
                f"    selp.f32 %f_bv, %f_ov, %f_bv, %p_take;\n"
                f"    selp.u32 %r_bi, %r_oi, %r_bi, %p_take;"
            )
        return "\n".join(lines)

    w32_red = _bfly_argmax((16, 8, 4, 2, 1))
    w8_red = _bfly_argmax((4, 2, 1))

    return _canonicalize_ptx_regs(f"""\
.version 8.0
.target {target}
.address_size 64

.visible .entry kononect_ptx_heatmap_dark_peak_f32(
    .param .u64 p_hm,
    .param .u64 p_out,
    .param .u32 p_H,
    .param .u32 p_W
) {{
    .shared .align 4 .f32 sMaxV[8];
    .shared .align 4 .u32 sMaxI[8];
    // __REG_DECLS__

    ld.param.u64 %rd_hm,  [p_hm];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_H,    [p_H];
    ld.param.u32 %r_W,    [p_W];

    mov.u32 %r_k,   %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mul.lo.u32 %r_hw, %r_H, %r_W;

    // Base pointer for heatmap k: hm + k * HW * 4
    mul.lo.u32 %r_koff, %r_k, %r_hw;
    mul.wide.u32 %rd_koff, %r_koff, 4;
    add.u64 %rd_hmk, %rd_hm, %rd_koff;

    mov.f32 %f_bv, {c_neg_inf};
    mov.u32 %r_bi, 0;
    mov.u32 %r_base, 0;

L_SCAN:
    // Strictly uniform loop bound so EXEC stays 0xFFFFFFFF for arbitrary non-256-multiple H*W!
    setp.ge.u32 %p_done, %r_base, %r_hw;
    @%p_done bra L_SCAN_END;

    add.u32 %r_i, %r_base, %r_tid;
    setp.lt.u32 %p_in, %r_i, %r_hw;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ptr, %rd_hmk, %rd_off;
    mov.f32 %f_v, {c_neg_inf};
    @%p_in ld.global.f32 %f_v, [%rd_ptr];
    setp.gt.f32 %p_gt, %f_v, %f_bv;
    selp.f32 %f_bv, %f_v, %f_bv, %p_gt;
    selp.u32 %r_bi, %r_i, %r_bi, %p_gt;

    add.u32 %r_base, %r_base, 256;
    bra L_SCAN;

L_SCAN_END:
    // Stage 1: Wave32 butterfly argmax reduction (5 stages)
{w32_red}

    // Store 8 warp winners into LDS
    shr.u32 %r_wid,  %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    setp.eq.u32 %p_l0, %r_lane, 0;
    shl.b32 %r_woff, %r_wid, 2;
    mov.u32 %r_sv, sMaxV;
    add.u32 %r_sv, %r_sv, %r_woff;
    mov.u32 %r_si, sMaxI;
    add.u32 %r_si, %r_si, %r_woff;
    @%p_l0 st.shared.f32 [%r_sv], %f_bv;
    @%p_l0 st.shared.u32 [%r_si], %r_bi;
    bar.sync 0;

    // Stage 2: Warp 0 reduces the 8 warp winners via shfl.sync.bfly (lanes 0..7)
    setp.ge.u32 %p_notw0, %r_tid, 32;
    @%p_notw0 bra L_EXIT;

    and.b32 %r_widx, %r_tid, 7;
    shl.b32 %r_woff, %r_widx, 2;
    mov.u32 %r_sv, sMaxV;
    add.u32 %r_sv, %r_sv, %r_woff;
    mov.u32 %r_si, sMaxI;
    add.u32 %r_si, %r_si, %r_woff;
    ld.shared.f32 %f_bv, [%r_sv];
    ld.shared.u32 %r_bi, [%r_si];

{w8_red}

    setp.ne.u32 %p_not0, %r_tid, 0;
    @%p_not0 bra L_EXIT;

    // Lane 0: 3x3 Quadratic/DARK sub-pixel peak refinement when interior (1 <= x < W-1 && 1 <= y < H-1)
    div.u32 %r_py, %r_bi, %r_W;
    rem.u32 %r_px, %r_bi, %r_W;
    cvt.rn.f32.u32 %f_px, %r_px;
    cvt.rn.f32.u32 %f_py, %r_py;
    mov.f32 %f_dx, 0f00000000;
    mov.f32 %f_dy, 0f00000000;

    sub.u32 %r_wm1, %r_W, 1;
    sub.u32 %r_hm1, %r_H, 1;
    setp.ge.u32 %p_ix0, %r_px, 1;
    setp.lt.u32 %p_ix1, %r_px, %r_wm1;
    setp.ge.u32 %p_iy0, %r_py, 1;
    setp.lt.u32 %p_iy1, %r_py, %r_hm1;
    selp.u32 %r_t0, 1, 0, %p_ix0;
    selp.u32 %r_t1, 1, 0, %p_ix1;
    and.b32  %r_t0, %r_t0, %r_t1;
    selp.u32 %r_t1, 1, 0, %p_iy0;
    and.b32  %r_t0, %r_t0, %r_t1;
    selp.u32 %r_t1, 1, 0, %p_iy1;
    and.b32  %r_t0, %r_t0, %r_t1;
    setp.eq.u32 %p_edge, %r_t0, 0;
    @%p_edge bra L_STORE;

    // Load 4 neighbors (L, R, U, D)
    sub.u32 %r_nl, %r_bi, 1;
    add.u32 %r_nr, %r_bi, 1;
    sub.u32 %r_nu, %r_bi, %r_W;
    add.u32 %r_nd, %r_bi, %r_W;

    mul.wide.u32 %rd_off, %r_nl, 4;
    add.u64 %rd_ptr, %rd_hmk, %rd_off;
    ld.global.f32 %f_vl, [%rd_ptr];

    mul.wide.u32 %rd_off, %r_nr, 4;
    add.u64 %rd_ptr, %rd_hmk, %rd_off;
    ld.global.f32 %f_vr, [%rd_ptr];

    mul.wide.u32 %rd_off, %r_nu, 4;
    add.u64 %rd_ptr, %rd_hmk, %rd_off;
    ld.global.f32 %f_vu, [%rd_ptr];

    mul.wide.u32 %rd_off, %r_nd, 4;
    add.u64 %rd_ptr, %rd_hmk, %rd_off;
    ld.global.f32 %f_vd, [%rd_ptr];

    // Parabolic sub-pixel offset: dx = clamp(0.5 * (vr - vl) / max(2*c - vl - vr, 1e-4), -0.5, 0.5)
    mul.f32 %f_2c,  %f_bv, {c_two};
    sub.f32 %f_num, %f_vr, %f_vl;
    mul.f32 %f_num, %f_num, {c_half};
    add.f32 %f_den, %f_vl, %f_vr;
    sub.f32 %f_den, %f_2c, %f_den;
    max.f32 %f_den, %f_den, {c_eps};
    rcp.approx.f32 %f_inv, %f_den;
    mul.f32 %f_dx, %f_num, %f_inv;
    max.f32 %f_dx, %f_dx, {c_nhalf};
    min.f32 %f_dx, %f_dx, {c_half};

    sub.f32 %f_num, %f_vd, %f_vu;
    mul.f32 %f_num, %f_num, {c_half};
    add.f32 %f_den, %f_vu, %f_vd;
    sub.f32 %f_den, %f_2c, %f_den;
    max.f32 %f_den, %f_den, {c_eps};
    rcp.approx.f32 %f_inv, %f_den;
    mul.f32 %f_dy, %f_num, %f_inv;
    max.f32 %f_dy, %f_dy, {c_nhalf};
    min.f32 %f_dy, %f_dy, {c_half};

L_STORE:
    add.f32 %f_px, %f_px, %f_dx;
    add.f32 %f_py, %f_py, %f_dy;
    mul.lo.u32 %r_ooff, %r_k, 3;
    mul.wide.u32 %rd_off, %r_ooff, 4;
    add.u64 %rd_ptr, %rd_out, %rd_off;
    st.global.f32 [%rd_ptr],     %f_px;
    st.global.f32 [%rd_ptr + 4], %f_py;
    st.global.f32 [%rd_ptr + 8], %f_bv;

L_EXIT:
    ret;
}}
""")


# ============================================================================
# 2. EXACT PURE-NUMPY REFERENCE IMPLEMENTATIONS (PARITY GROUND TRUTH!)
# ============================================================================

def ref_gemm_f32(a: np.ndarray, w: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """Exact CPU reference for `kononect_ptx_gemm_lds_f32`: `A[M,K] @ W[N,K]^T + bias[N]`."""
    out = np.asarray(a, dtype=np.float32) @ np.asarray(w, dtype=np.float32).T
    if bias is not None:
        out = out + np.asarray(bias, dtype=np.float32)[None, :]
    return out.astype(np.float32)


def ref_rgb_affine_norm_chw_f32(
    bgr: np.ndarray,
    m_inv: np.ndarray,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Exact CPU reference for `kononect_ptx_rgb_affine_norm_chw_f32` (bilinear, border=114)."""
    img = np.asarray(bgr, dtype=np.uint8)
    ih, iw, _ = img.shape
    a00, a01, a02, a10, a11, a12 = [float(x) for x in np.asarray(m_inv, dtype=np.float32).ravel()[:6]]
    ox = np.arange(out_w, dtype=np.float32)[None, :]
    oy = np.arange(out_h, dtype=np.float32)[:, None]
    sx = a00 * ox + a01 * oy + a02
    sy = a10 * ox + a11 * oy + a12
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    fx = sx - x0.astype(np.float32)
    fy = sy - y0.astype(np.float32)

    def _tap(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        ib = (px >= 0) & (px < iw) & (py >= 0) & (py < ih)
        cx = np.where(ib, px, 0)
        cy = np.where(ib, py, 0)
        vals = img[cy, cx].astype(np.float32)
        return np.where(ib[:, :, None], vals, np.float32(114.0))

    w00 = ((1.0 - fx) * (1.0 - fy))[:, :, None]
    w01 = (fx * (1.0 - fy))[:, :, None]
    w10 = ((1.0 - fx) * fy)[:, :, None]
    w11 = (fx * fy)[:, :, None]
    bgr_f = w00 * _tap(x0, y0) + w01 * _tap(x0 + 1, y0) + w10 * _tap(x0, y0 + 1) + w11 * _tap(x0 + 1, y0 + 1)
    rgb = bgr_f[:, :, ::-1]
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)[None, None, :]
    inv_std = np.array([1.0 / 58.395, 1.0 / 57.12, 1.0 / 57.375], dtype=np.float32)[None, None, :]
    norm = (rgb - mean) * inv_std
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def ref_heatmap_dark_peak_f32(hm: np.ndarray) -> np.ndarray:
    """Exact CPU reference for `kononect_ptx_heatmap_dark_peak_f32`: `(K, H, W) -> (K, 3)`."""
    arr = np.asarray(hm, dtype=np.float32)
    K, H, W = arr.shape
    out = np.zeros((K, 3), dtype=np.float32)
    for k in range(K):
        flat = arr[k].reshape(-1)
        idx = int(np.argmax(flat))
        bv = float(flat[idx])
        py, px = divmod(idx, W)
        dx = dy = 0.0
        if 1 <= px < W - 1 and 1 <= py < H - 1:
            vl = float(arr[k, py, px - 1])
            vr = float(arr[k, py, px + 1])
            vu = float(arr[k, py - 1, px])
            vd = float(arr[k, py + 1, px])
            dx = float(np.clip(0.5 * (vr - vl) / max(2.0 * bv - vl - vr, 1e-4), -0.5, 0.5))
            dy = float(np.clip(0.5 * (vd - vu) / max(2.0 * bv - vu - vd, 1e-4), -0.5, 0.5))
        out[k] = (px + dx, py + dy, bv)
    return out


def ref_st_temporal_o_t_pipeline(
    feat_jtc: np.ndarray,
    weights: dict[str, np.ndarray],
) -> np.ndarray:
    """Exact pure-NumPy reference for the Zero-SDK E2E O(T) ST-OccNet temporal block."""
    try:
        from chronologic_engine.ml_ops import (
            ref_attention_pool,
            ref_bias_act,
            ref_dwconv1d_ln,
            ref_linear_scan,
            ref_residual_layernorm,
        )
    except Exception:
        from chrono_engine.ml_ops import (
            ref_attention_pool,
            ref_bias_act,
            ref_dwconv1d_ln,
            ref_linear_scan,
            ref_residual_layernorm,
        )

    J, T, C = feat_jtc.shape
    D = int(weights["w_in"].shape[0])
    # 1) PTX LDS-tiled GEMM: [J*T, C] -> [J, T, D]
    h0 = ref_gemm_f32(feat_jtc.reshape(J * T, C), weights["w_in"], weights["b_in"]).reshape(J, T, D)
    # 2) ChronoMLOps fused causal dwConv1D + residual + LayerNorm
    h1 = ref_dwconv1d_ln(
        h0,
        weights["dw_w"],
        weights["dw_b"],
        weights["dw_g"],
        weights["dw_bt"],
        causal=True,
        add_residual=True,
        eps=1e-5,
    )
    # 3) ChronoMLOps bias + GELU
    h2 = ref_bias_act(h1.reshape(J * T, D), weights["act_b"], act="gelu").reshape(J, T, D)
    # 4) PTX LDS-tiled GEMM: value projection for O(T) scan
    b_scan = ref_gemm_f32(h2.reshape(J * T, D), weights["w_scan"], weights["b_scan"]).reshape(J, T, D)
    # 5) ChronoMLOps O(T) parallel associative linear scan (layout=1: [J, T, D])
    h_scan = ref_linear_scan(weights["a_decay"], b_scan, channel_first=False)
    # 6) ChronoMLOps single-pass residual + LayerNorm
    h3 = ref_residual_layernorm(
        h_scan.reshape(J * T, D),
        h1.reshape(J * T, D),
        weights["ln_g"],
        weights["ln_b"],
        eps=1e-5,
    )[0].reshape(J, T, D)
    # 7) ChronoMLOps Flash online-softmax temporal attention pool -> [J, D]
    pooled = ref_attention_pool(h3, weights["pool_q"], scale=1.0 / math.sqrt(float(D)))
    # 8) ChronoVM single-launch bytecode post-block: RESIDUAL_ADD -> LAYERNORM -> BIAS_ACT(silu) -> AXPBY
    v0 = pooled + weights["vm_res"]
    v1 = ref_residual_layernorm(v0, None, weights["vm_ln_g"], weights["vm_ln_b"], eps=1e-5)[0]
    v2 = ref_bias_act(v1, weights["vm_act_b"], act="silu")
    out = (np.float32(0.85) * v2 + np.float32(0.15) * pooled).astype(np.float32)
    return out


# ============================================================================
# 3. ZERO-SDK STATIC PTX->RDNA2 COMPILATION & ELF64 SPILL AUDIT (100% CPU!)
# ============================================================================

@dataclass(frozen=True)
class CompiledPtxArtifact:
    name: str
    arch: str
    block_size: int
    ptx_source: str
    hsaco_bytes: bytes
    vgpr_count: int
    sgpr_count: int
    lds_bytes: int
    scratch_bytes: int
    wave32: bool
    elf_ok: bool


def compile_and_audit_kononect_ptx_suite(
    arch: str = "gfx1032",
    target_sm: str = "sm_80",
    verify_with_shim_elf: bool = True,
) -> dict[str, CompiledPtxArtifact]:
    """Compile all 3 Kononect portable PTX kernels -> RDNA2 `.hsaco` (0% GPU touch, 0 compilers!).

    Statically audits every kernel via AMDGPU MsgPack metadata (`0 B` spills required!) AND
    optionally via `ChronoDropInShim.parse_hsaco_elf()` (pure-CPU C++ ELF64 KFD parser).
    """
    try:
        from chronologic_engine.isa.ptx_to_rdna2 import translate_ptx_to_rdna2_hsaco
        from chronologic_engine.dropin import ChronoDropInShim
    except Exception:
        from chrono_engine.isa.ptx_to_rdna2 import translate_ptx_to_rdna2_hsaco
        from chrono_engine.dropin import ChronoDropInShim

    specs = (
        ("kononect_ptx_gemm16_lds_f32", emit_ptx_gemm16_lds_f32(target_sm), 256),
        ("kononect_ptx_gemm_lds_f32", emit_ptx_gemm_lds_f32(target_sm), 256),
        ("kononect_ptx_rgb_affine_norm_chw_f32", emit_ptx_rgb_affine_norm_chw_f32(target_sm), 256),
        ("kononect_ptx_heatmap_dark_peak_f32", emit_ptx_heatmap_dark_peak_f32(target_sm), 256),
    )

    shim = ChronoDropInShim() if verify_with_shim_elf else None
    results: dict[str, CompiledPtxArtifact] = {}
    for kname, ptx, bs in specs:
        hsaco = translate_ptx_to_rdna2_hsaco(ptx, arch=arch, block_size=bs)
        # Pure-Python MsgPack metadata inspection (identical decoder to ChronoEngine/tests/audit_hsaco_spills.py)
        vgpr, sgpr, lds, scratch, wave32 = _decode_first_kernel_meta(hsaco)
        elf_ok = True
        if shim is not None:
            einfo = shim.parse_hsaco_elf(hsaco)
            elf_ok = bool(einfo.ok and einfo.first_scratch_bytes == 0 and einfo.first_wave32)
            if not einfo.ok:
                raise RuntimeError(f"ELF64 KFD parser rejected {kname}: {einfo.error}")
            if einfo.first_scratch_bytes != 0:
                raise RuntimeError(f"Non-zero scratch spill ({einfo.first_scratch_bytes} B) in {kname}")
        if scratch != 0:
            raise RuntimeError(f"MsgPack spill audit failed: {kname} has {scratch} B register spill!")
        results[kname] = CompiledPtxArtifact(
            name=kname,
            arch=arch,
            block_size=bs,
            ptx_source=ptx,
            hsaco_bytes=hsaco,
            vgpr_count=vgpr,
            sgpr_count=sgpr,
            lds_bytes=lds,
            scratch_bytes=scratch,
            wave32=wave32,
            elf_ok=elf_ok,
        )
    return results


def _decode_first_kernel_meta(hsaco_bytes: bytes) -> tuple[int, int, int, int, bool]:
    """Decode AMDGPU `.note` MsgPack metadata for the first kernel in an `.hsaco` image."""
    needle = b"AMDGPU\x00"
    idx = 0
    while True:
        p = hsaco_bytes.find(needle, idx)
        if p < 0:
            break
        if p >= 12:
            namesz, descsz, ntype = struct.unpack_from("<III", hsaco_bytes, p - 12)
            if namesz == 7 and ntype == 32 and descsz > 0 and p + 8 + descsz <= len(hsaco_bytes):
                val, _ = _mp_dec(hsaco_bytes[p + 8 : p + 8 + descsz], 0)
                if isinstance(val, dict) and "amdhsa.kernels" in val and val["amdhsa.kernels"]:
                    k = val["amdhsa.kernels"][0]
                    return (
                        int(k.get(".vgpr_count", 0)),
                        int(k.get(".sgpr_count", 0)),
                        int(k.get(".group_segment_fixed_size", 0)),
                        int(k.get(".private_segment_fixed_size", 0)),
                        int(k.get(".wavefront_size", 32)) == 32,
                    )
        idx = p + 1
    raise RuntimeError("No AMDGPU MsgPack metadata found in HSACO")


def _mp_dec(buf: bytes, pos: int) -> tuple[Any, int]:
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if 0x90 <= b <= 0x9F:
        out = []
        for _ in range(b & 0x0F):
            v, pos = _mp_dec(buf, pos)
            out.append(v)
        return out, pos
    if 0x80 <= b <= 0x8F:
        out_d = {}
        for _ in range(b & 0x0F):
            k, pos = _mp_dec(buf, pos)
            v, pos = _mp_dec(buf, pos)
            out_d[k] = v
        return out_d, pos
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xD9):
        n = buf[pos]
        raw = buf[pos + 1 : pos + 1 + n]
        return (raw.decode("utf-8", errors="replace") if b == 0xD9 else raw), pos + 1 + n
    if b in (0xC5, 0xDA):
        n = struct.unpack_from(">H", buf, pos)[0]
        raw = buf[pos + 2 : pos + 2 + n]
        return (raw.decode("utf-8", errors="replace") if b == 0xDA else raw), pos + 2 + n
    if b in (0xC6, 0xDB):
        n = struct.unpack_from(">I", buf, pos)[0]
        raw = buf[pos + 4 : pos + 4 + n]
        return (raw.decode("utf-8", errors="replace") if b == 0xDB else raw), pos + 4 + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        return struct.unpack_from(">H", buf, pos)[0], pos + 2
    if b == 0xCE:
        return struct.unpack_from(">I", buf, pos)[0], pos + 4
    if b == 0xCF:
        return struct.unpack_from(">Q", buf, pos)[0], pos + 8
    if b == 0xD0:
        return struct.unpack_from(">b", buf, pos)[0], pos + 1
    if b == 0xD1:
        return struct.unpack_from(">h", buf, pos)[0], pos + 2
    if b == 0xD2:
        return struct.unpack_from(">i", buf, pos)[0], pos + 4
    if b == 0xD3:
        return struct.unpack_from(">q", buf, pos)[0], pos + 8
    if b == 0xDC:
        n = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out = []
        for _ in range(n):
            v, pos = _mp_dec(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDD:
        n = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out = []
        for _ in range(n):
            v, pos = _mp_dec(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDE:
        n = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out_d = {}
        for _ in range(n):
            k, pos = _mp_dec(buf, pos)
            v, pos = _mp_dec(buf, pos)
            out_d[k] = v
        return out_d, pos
    if b == 0xDF:
        n = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out_d = {}
        for _ in range(n):
            k, pos = _mp_dec(buf, pos)
            v, pos = _mp_dec(buf, pos)
            out_d[k] = v
        return out_d, pos
    raise ValueError(f"Unsupported msgpack tag 0x{b:02x}")


# ============================================================================
# 4. ZERO-SDK UNIFIED RUNTIME (`ChronoZeroSdkRuntime` + `ZeroSdkArena`)
# ============================================================================

@dataclass(frozen=True)
class ArenaTensor:
    """256-byte-aligned tensor slice shared across PTX kernels, ChronoMLOps, and ChronoVM!"""

    ptr: int
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: np.dtype


class ZeroSdkArena:
    """Contiguous 256B-aligned VRAM flat arena allocated once via `ChronoDropInShim`."""

    ALIGN = 256

    def __init__(self, rt: "ChronoZeroSdkRuntime", nbytes: int) -> None:
        self._rt = rt
        self.capacity = ((int(nbytes) + self.ALIGN - 1) // self.ALIGN) * self.ALIGN
        self.base = rt.mem_alloc(self.capacity)
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0

    @property
    def used(self) -> int:
        return self._cursor

    def alloc(self, shape: tuple[int, ...], dtype: Any = np.float32) -> ArenaTensor:
        dt = np.dtype(dtype)
        shp = tuple(int(s) for s in shape)
        nbytes = int(np.prod(shp)) * dt.itemsize if shp else dt.itemsize
        off = ((self._cursor + self.ALIGN - 1) // self.ALIGN) * self.ALIGN
        alloc_sz = max(nbytes, 16)
        if off + alloc_sz > self.capacity:
            raise MemoryError(f"ZeroSdkArena exhausted (need {alloc_sz} B at off={off}, cap={self.capacity})")
        self._cursor = off + alloc_sz
        return ArenaTensor(ptr=self.base + off, offset=off, nbytes=nbytes, shape=shp, dtype=dt)

    def close(self) -> None:
        if self.base:
            self._rt.mem_free(self.base)
            self.base = 0


class ChronoZeroSdkRuntime:
    """CUDA-Toolkit-less & ROCm-SDK-less E2E Compute Runtime powered purely by `ChronoEngine v0.1.3`.

    Unifies:
      1. Lock-free `ChronoDropInShim` (`cuGraph*`, first-class `cu_event_*`, `cu_mem_alloc_host`,
         `cu_memcpy_*_async`, `flush_stream`)
      2. Clean-room `ptx_to_rdna2` (AMD RDNA2) / direct PTX (NVIDIA) Kononect kernels
      3. Precompiled 24-kernel `chrono_engine_all_<arch>.hsaco` (`ChronoMLOps v0.1.3` 8-row Wave32
         norms/dwconv, `O(1)` `linear_scan_stateful`, `wave32_gemv`, `O(N+K)` radix bucket +
         `ChronoVM v2` LDS-hoisted mega-kernel) on ONE stream!
    """

    def __init__(self, device_id: int = 0, arena_mb: float = 32.0) -> None:
        try:
            from chronologic_engine.autotune import resolve_gpu_module
            from chronologic_engine.dropin import ChronoDropInShim
        except Exception:
            from chrono_engine.autotune import resolve_gpu_module
            from chrono_engine.dropin import ChronoDropInShim

        self.device_id = int(device_id)
        self.shim = ChronoDropInShim()
        self.cdll = self.shim.cdll
        self._closed = False
        self._modules: list[int] = []
        self._dev_allocs: list[int] = []
        self._host_allocs: list[int] = []
        self._events: list[int] = []
        self._graphs: list[tuple[int, int]] = []  # (graph, gexec)
        self._funcs: dict[str, int] = {}

        # Initialize ChronoDropInShim on requested device (uses amdhip64_6.dll on AMD / nvcuda on NVIDIA)
        rc = int(self.cdll.hipSetDevice(c_int(self.device_id)))
        if rc != 0:
            self.shim.cu_init(0)
        self.info = self.shim.backend_info()
        if not self.info.initialized:
            raise RuntimeError(f"ChronoZeroSdkRuntime failed to initialize GPU {device_id}: {self.info.last_error}")
        self.arch = self.info.arch_name.split(":")[0] if self.info.arch_name else "gfx1032"
        self.stream = self.shim.cu_stream_create(0)
        self.ev_start = self.event_create()
        self.ev_end = self.event_create()

        # Load precompiled ChronoEngine v0.1.3 ML+VM binary module (`chrono_engine_all_<arch>.hsaco` / `.ptx`)
        mod_p, _, _ = resolve_gpu_module(kind="all", backend=self.info.backend or "auto", device_id=self.device_id)
        self.chrono_all_path = Path(mod_p)
        self._mod_chrono_all = self.shim.cu_module_load(self.chrono_all_path)
        self._modules.append(self._mod_chrono_all)
        for kname in (
            "chrono_ml_residual_rmsnorm_f32",
            "chrono_ml_residual_layernorm_f32",
            "chrono_ml_bias_act_f32",
            "chrono_ml_fused_dwconv1d_ln_f32",
            "chrono_ml_attention_pool_f32",
            "chrono_ml_linear_scan_f32",
            "chrono_vm_execute_f32",
        ):
            self._funcs[kname] = self.shim.cu_module_get_function(self._mod_chrono_all, kname)

        # Optional ChronoEngine v0.1.3 24-kernel fast paths (8-row Wave32 norms/dwconv, O(1) scan, Wave32 GEMV, radix)
        for opt_k in (
            "chrono_ml_linear_scan_stateful_f32",
            "chrono_ml_linear_scan_bwd_f32",
            "chrono_ml_radix_hist_u32",
            "chrono_ml_prefix_scan_u32",
            "chrono_ml_radix_scatter_u32",
            "chrono_ml_wave32_gemv_f32",
        ):
            try:
                self._funcs[opt_k] = self.shim.cu_module_get_function(self._mod_chrono_all, opt_k)
            except Exception:
                pass
        # v0.1.3 compiled HSACO packs 8 rows/CTA (Wave32/row) in norms & dwconv1d_ln when D <= 128!
        self.has_v013_wave32_8row: bool = "chrono_ml_wave32_gemv_f32" in self._funcs

        # Compile & load all 4 portable PTX 8.0 Kononect kernels (ZERO hiprtc/nvrtc!)
        self.ptx_artifacts: dict[str, CompiledPtxArtifact] = {}
        self._load_kononect_ptx_kernels()

        # Allocate unified 256B-aligned VRAM arena (shared across PTX, ChronoMLOps, ChronoBLAS, and ChronoVM v2!)
        self.arena = ZeroSdkArena(self, int(arena_mb * 1024 * 1024))
        self.d_vm_sync_scratch = self.mem_alloc(256)
        self.cdll.cudaMemset(c_void_p(self.d_vm_sync_scratch), c_int(0), c_size_t(256))
        self._blas: Any | None = None
        self.has_chronoblas: bool = False
        try:
            try:
                from chronologic_engine.blas import ChronoBLAS as _ChronoBLAS
            except Exception:
                from chronologic.blas import ChronoBLAS as _ChronoBLAS
            self._blas = _ChronoBLAS(backend=self.info.backend or "auto", device_id=self.device_id, arena_mb=8.0)
            try:
                self._blas.set_stream(self.stream)
            except Exception:
                pass
            self.has_chronoblas = True
        except Exception:
            self._blas = None
            self.has_chronoblas = False
        self.sync()

    def _load_kononect_ptx_kernels(self) -> None:
        if self.info.backend == "rocm":
            self.ptx_artifacts = compile_and_audit_kononect_ptx_suite(
                arch=self.arch, target_sm="sm_80", verify_with_shim_elf=True
            )
            for kname, art in self.ptx_artifacts.items():
                mod = self.shim.cu_module_load_data(art.hsaco_bytes)
                self._modules.append(mod)
                self._funcs[kname] = self.shim.cu_module_get_function(mod, kname)
        else:
            target = ptx80_target(self.arch)
            for kname, ptx, bs in (
                ("kononect_ptx_gemm16_lds_f32", emit_ptx_gemm16_lds_f32(target), 256),
                ("kononect_ptx_gemm_lds_f32", emit_ptx_gemm_lds_f32(target), 256),
                ("kononect_ptx_rgb_affine_norm_chw_f32", emit_ptx_rgb_affine_norm_chw_f32(target), 256),
                ("kononect_ptx_heatmap_dark_peak_f32", emit_ptx_heatmap_dark_peak_f32(target), 256),
            ):
                mod = self.shim.cu_module_load_ptx(ptx, block_size=bs)
                self._modules.append(mod)
                self._funcs[kname] = self.shim.cu_module_get_function(mod, kname)

    def fn(self, name: str) -> int:
        return self._funcs[name]

    # --- Memory & Pinned Host DMA (via ChronoDropInShim C-ABI) ---

    def mem_alloc(self, nbytes: int) -> int:
        p = self.shim.cu_mem_alloc(max(int(nbytes), 16))
        self._dev_allocs.append(p)
        return p

    def mem_free(self, dptr: int) -> None:
        if dptr:
            if dptr in self._dev_allocs:
                self._dev_allocs.remove(dptr)
            self.shim.cu_mem_free(dptr)

    def alloc_pinned(self, shape: tuple[int, ...], dtype: Any = np.float32) -> tuple[int, np.ndarray]:
        dt = np.dtype(dtype)
        nbytes = max(int(np.prod(shape)) * dt.itemsize, 16)
        addr = self.shim.cu_mem_alloc_host(nbytes)
        if not addr:
            raise RuntimeError("ChronoDropInShim.cu_mem_alloc_host returned null")
        self._host_allocs.append(addr)
        buf = (ctypes.c_ubyte * nbytes).from_address(addr)
        arr = np.frombuffer(buf, dtype=dt, count=int(np.prod(shape))).reshape(shape)
        return addr, arr

    def upload_sync(self, arr: np.ndarray, dst_ptr: int) -> None:
        a = np.ascontiguousarray(arr)
        self.shim.cu_memcpy_htod(dst_ptr, a.ctypes.data, a.nbytes)

    def download_sync(self, src_ptr: int, shape: tuple[int, ...], dtype: Any = np.float32) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        self.shim.cu_memcpy_dtoh(out.ctypes.data, src_ptr, out.nbytes)
        return out

    def memcpy_h2d_async(self, dst_dev: int, src_host_ptr: int, nbytes: int) -> None:
        self.shim.cu_memcpy_htod_async(dst_dev, src_host_ptr, nbytes, self.stream)

    def memcpy_d2h_async(self, dst_host_ptr: int, src_dev: int, nbytes: int) -> None:
        self.shim.cu_memcpy_dtoh_async(dst_host_ptr, src_dev, nbytes, self.stream)

    def memcpy_d2d_async(self, dst_dev: int, src_dev: int, nbytes: int) -> None:
        self.shim.cu_memcpy_dtod_async(dst_dev, src_dev, nbytes, self.stream)

    # --- Events, Flush & Sync (First-Class ChronoEngine v0.1.3 Shim API) ---

    def event_create(self) -> int:
        val = self.shim.cu_event_create(0)
        self._events.append(val)
        return val

    def event_record(self, ev: int) -> None:
        self.shim.cu_event_record(ev, self.stream)

    def event_synchronize(self, ev: int) -> None:
        self.shim.cu_event_synchronize(ev)

    def event_elapsed_ms(self, ev0: int, ev1: int) -> float:
        return self.shim.cu_event_elapsed_time(ev0, ev1)

    def flush(self) -> None:
        self.shim.flush_stream(self.stream)

    def sync(self) -> None:
        self.shim.cu_stream_synchronize(self.stream)

    # --- Direct Unified Kernel Launch Helpers (Graph-Capture Safe!) ---

    def launch_chronoblas_gemm(
        self,
        a: Any,
        b: Any,
        *,
        bias: Any = None,
        residual: Any = None,
        out: Any = None,
        alpha: float = 1.0,
        beta: float = 0.0,
        act: str = "linear",
        trans_a: bool = False,
        trans_b: bool = True,
        dtype: str = "fp32",
        allow_tf32: bool = True,
        sync: bool = False,
    ) -> Any:
        """Dispatch through `ChronoLogic Engine v0.2.0` `ChronoBLAS` (9 zero-spill GPU GEMM kernels)."""
        if self._blas is None:
            raise RuntimeError("ChronoBLAS requires phystools-chronologic-engine >= 0.2.0")
        if dtype.lower() in ("fp16", "f16", "bf16", "bfloat16"):
            return self._blas.gemm_tc(
                a, b, bias=bias, residual=residual, out=out, dtype=dtype,
                alpha=alpha, beta=beta, act=act, trans_a=trans_a, trans_b=trans_b, sync=sync,
            )
        return self._blas.gemm_f32(
            a, b, bias=bias, residual=residual, out=out, alpha=alpha, beta=beta,
            act=act, trans_a=trans_a, trans_b=trans_b, allow_tf32=allow_tf32, sync=sync,
        )

    def launch_chronoblas_persistent_mlp2(
        self,
        x: Any,
        w1: Any,
        b1: Any,
        w2: Any,
        b2: Any,
        *,
        residual: Any = None,
        out: Any = None,
        beta: float = 0.0,
        act: str = "silu",
        act2: str = "linear",
        sync: bool = False,
    ) -> Any:
        """Zero-HBM LDS-resident 2-layer MLP via `ChronoBLAS.persistent_mlp2`."""
        if self._blas is None:
            raise RuntimeError("ChronoBLAS requires phystools-chronologic-engine >= 0.2.0")
        return self._blas.persistent_mlp2(
            x, w1, b1, w2, b2, residual=residual, out=out, beta=beta, act=act, act2=act2, sync=sync,
        )

    def launch_chronoblas_swiglu(
        self,
        x: Any,
        w_gate: Any,
        w_up: Any,
        b_gate: Any = None,
        b_up: Any = None,
        *,
        dtype: str = "fp32",
        sync: bool = False,
    ) -> Any:
        """Single-X-load fused dual-projection SwiGLU via `ChronoBLAS.fused_swiglu`."""
        if self._blas is None:
            raise RuntimeError("ChronoBLAS requires phystools-chronologic-engine >= 0.2.0")
        return self._blas.fused_swiglu(x, w_gate, w_up, b_gate, b_up, dtype=dtype, sync=sync)

    def launch_gemm_lds(
        self,
        d_a: int,
        d_w: int,
        d_bias: int,
        d_c: int,
        M: int,
        N: int,
        K: int,
        *,
        tile: str = "auto",
    ) -> list[Any]:
        """Adaptive LDS-tiled PTX GEMM dispatch (`32x32` 40-VGPR 2x2 reg-tiled for M,N>=32; `16x16` 32-VGPR for skinny)."""
        use_32 = (tile == "32x32") or (tile == "auto" and M >= 32 and N >= 32)
        if use_32:
            grid_m = (M + 31) // 32
            grid_n = (N + 31) // 32
            kname = "kononect_ptx_gemm_lds_f32"
        else:
            grid_m = (M + 15) // 16
            grid_n = (N + 15) // 16
            kname = "kononect_ptx_gemm16_lds_f32"
        params = [
            c_uint64(d_a), c_uint64(d_w), c_uint64(d_bias), c_uint64(d_c),
            c_uint32(M), c_uint32(N), c_uint32(K), c_uint32(grid_m),
        ]
        self.shim.cu_launch_kernel(
            self.fn(kname),
            grid=(grid_m * grid_n, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_rgb_affine_norm_chw(
        self,
        d_bgr: int,
        d_minv: int,
        d_out: int,
        img_w: int,
        img_h: int,
        out_w: int,
        out_h: int,
    ) -> list[Any]:
        gx = (out_w * out_h + 255) // 256
        params = [
            c_uint64(d_bgr), c_uint64(d_minv), c_uint64(d_out),
            c_uint32(img_w), c_uint32(img_h), c_uint32(out_w), c_uint32(out_h),
        ]
        self.shim.cu_launch_kernel(
            self.fn("kononect_ptx_rgb_affine_norm_chw_f32"),
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_heatmap_dark_peak(
        self,
        d_hm: int,
        d_out: int,
        K: int,
        H: int,
        W: int,
    ) -> list[Any]:
        params = [c_uint64(d_hm), c_uint64(d_out), c_uint32(H), c_uint32(W)]
        self.shim.cu_launch_kernel(
            self.fn("kononect_ptx_heatmap_dark_peak_f32"),
            grid=(K, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_dwconv1d_ln(
        self,
        d_x: int,
        d_w: int,
        d_cb: int,
        d_g: int,
        d_b: int,
        d_y: int,
        B: int,
        T: int,
        C: int,
        K: int,
        *,
        causal: bool = True,
        add_residual: bool = True,
        eps: float = 1e-5,
    ) -> list[Any]:
        flags = (1 if causal else 0) | (2 if add_residual else 0)
        params = [
            c_uint64(d_x), c_uint64(d_w), c_uint64(d_cb), c_uint64(d_g), c_uint64(d_b), c_uint64(d_y),
            c_uint32(B), c_uint32(T), c_uint32(C), c_uint32(K), c_uint32(flags), c_float(eps),
        ]
        total_bt = B * T
        gx = ((total_bt + 7) // 8) if (self.has_v013_wave32_8row and C <= 128) else total_bt
        self.shim.cu_launch_kernel(
            self.fn("chrono_ml_fused_dwconv1d_ln_f32"),
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_bias_act(self, d_x: int, d_bias: int, d_y: int, M: int, D: int, act_mode: int = 0) -> list[Any]:
        gx = (M * D + 255) // 256
        params = [c_uint64(d_x), c_uint64(d_bias), c_uint64(d_y), c_uint32(M), c_uint32(D), c_uint32(act_mode)]
        self.shim.cu_launch_kernel(
            self.fn("chrono_ml_bias_act_f32"),
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_linear_scan(self, d_a: int, d_b: int, d_out: int, B: int, D: int, T: int, layout: int = 1) -> list[Any]:
        total_ch = B * D
        gx = (total_ch + 7) // 8 if layout == 0 else (total_ch + 255) // 256
        params = [c_uint64(d_a), c_uint64(d_b), c_uint64(d_out), c_uint32(B), c_uint32(D), c_uint32(T), c_uint32(layout)]
        self.shim.cu_launch_kernel(
            self.fn("chrono_ml_linear_scan_f32"),
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_residual_layernorm(
        self,
        d_x: int,
        d_res: int,
        d_g: int,
        d_b: int,
        d_y: int,
        d_out_res: int,
        M: int,
        D: int,
        eps: float = 1e-5,
    ) -> list[Any]:
        params = [
            c_uint64(d_x), c_uint64(d_res), c_uint64(d_g), c_uint64(d_b), c_uint64(d_y), c_uint64(d_out_res),
            c_uint32(M), c_uint32(D), c_float(eps),
        ]
        gx = ((M + 7) // 8) if (self.has_v013_wave32_8row and D <= 128) else M
        self.shim.cu_launch_kernel(
            self.fn("chrono_ml_residual_layernorm_f32"),
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_linear_scan_stateful(
        self,
        d_a: int,
        d_b: int,
        d_h_init: int,
        d_out: int,
        d_h_final: int,
        B: int,
        D: int,
        T: int = 1,
        layout: int = 1,
    ) -> list[Any]:
        """Launch ChronoEngine v0.1.3 O(1) stateful linear scan (`h_t = a_t * h_{t-1} + b_t`)."""
        total_ch = B * D
        gx = (total_ch + 7) // 8 if (layout == 0 and T > 1) else (total_ch + 255) // 256
        params = [
            c_uint64(d_a), c_uint64(d_b), c_uint64(d_h_init), c_uint64(d_out), c_uint64(d_h_final),
            c_uint32(B), c_uint32(D), c_uint32(T), c_uint32(layout),
        ]
        self.shim.cu_launch_kernel(
            self.fn("chrono_ml_linear_scan_stateful_f32"),
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_wave32_gemv(
        self,
        d_x: int,
        d_w: int,
        d_bias: int,
        d_y: int,
        M: int,
        N: int,
        K: int,
        act_mode: int = 0xFFFFFFFF,
    ) -> list[Any]:
        """Launch ChronoEngine v0.1.3 Zero-BLAS Wave32 coalesced float4 GEMV (+ bias + fused act)."""
        gx = (N + 7) // 8
        gy = min(int(M), 65535)
        params = [
            c_uint64(d_x), c_uint64(d_w), c_uint64(d_bias), c_uint64(d_y),
            c_uint32(M), c_uint32(N), c_uint32(K), c_uint32(act_mode),
        ]
        self.shim.cu_launch_kernel(
            self.fn("chrono_ml_wave32_gemv_f32"),
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_attention_pool(
        self,
        d_x: int,
        d_q: int,
        d_y: int,
        B: int,
        T: int,
        C: int,
        scale: float | None = None,
    ) -> list[Any]:
        sc = float(scale) if scale is not None else (1.0 / math.sqrt(float(C)))
        params = [c_uint64(d_x), c_uint64(d_q), c_uint64(d_y), c_uint32(B), c_uint32(T), c_uint32(C), c_float(sc)]
        self.shim.cu_launch_kernel(
            self.fn("chrono_ml_attention_pool_f32"),
            grid=(B, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    def launch_chrono_vm(self, d_prog: int, num_ops: int, M: int, max_blocks: int = 64) -> list[Any]:
        gx = min(int(M), int(max_blocks))
        params = [c_uint64(self.arena.base), c_uint64(d_prog), c_uint32(num_ops), c_uint64(self.d_vm_sync_scratch)]
        self.shim.cu_launch_kernel(
            self.fn("chrono_vm_execute_f32"),
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            kernel_params=params,
            stream=self.stream,
        )
        return params

    # --- Graph Capture Helper ---

    def capture_graph(self, record_fn: Any) -> tuple[int, int]:
        """Warmup once, capture `record_fn()` into a `cuGraph`, instantiate, and track lifetime."""
        record_fn()
        self.sync()
        self.shim.cu_stream_begin_capture(self.stream, 0)
        record_fn()
        graph = self.shim.cu_stream_end_capture(self.stream)
        gexec = self.shim.cu_graph_instantiate(graph)
        self._graphs.append((graph, gexec))
        return graph, gexec

    def launch_graph_timed(self, gexec: int) -> float:
        """Launch instantiated `cuGraph` with hardware GPU event timing & non-blocking WDDM flush."""
        self.event_record(self.ev_start)
        self.shim.cu_graph_launch(gexec, self.stream)
        self.event_record(self.ev_end)
        self.flush()
        self.event_synchronize(self.ev_end)
        return self.event_elapsed_ms(self.ev_start, self.ev_end)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.sync()
        except Exception:
            pass
        if getattr(self, "_blas", None) is not None:
            try:
                self._blas.close()
            except Exception:
                pass
            self._blas = None
        for graph, gexec in reversed(self._graphs):
            try:
                if gexec:
                    self.shim.cu_graph_exec_destroy(gexec)
                if graph:
                    self.shim.cu_graph_destroy(graph)
            except Exception:
                pass
        self._graphs.clear()
        try:
            self.arena.close()
        except Exception:
            pass
        for p in list(self._dev_allocs):
            try:
                self.shim.cu_mem_free(p)
            except Exception:
                pass
        self._dev_allocs.clear()
        for hp in list(self._host_allocs):
            try:
                self.shim.cu_mem_free_host(hp)
            except Exception:
                pass
        self._host_allocs.clear()
        for ev in list(self._events):
            try:
                self.shim.cu_event_destroy(ev)
            except Exception:
                pass
        self._events.clear()
        for mod in reversed(self._modules):
            try:
                self.shim.cu_module_unload(mod)
            except Exception:
                pass
        self._modules.clear()
        try:
            if self.stream:
                self.shim.cu_stream_destroy(self.stream)
                self.stream = 0
        except Exception:
            pass

    def __enter__(self) -> "ChronoZeroSdkRuntime":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ============================================================================
# 5. SINGLE-GRAPH E2E ZERO-SDK ST-OCCNET O(T) TEMPORAL BLOCK ENGINE
# ============================================================================

class ChronoZeroSdkTemporalBlock:
    """Single-`cuGraphLaunch` Zero-SDK E2E O(T) ST-OccNet Temporal Block (J=20, T=48, C=32 -> D=96).

    Chains in ONE captured graph (zero `hiprtc`, zero `nvrtc`, zero `torch`, zero `ORT`):
      H2D -> PTX LDS-GEMM(in_proj) -> ChronoMLOps dwconv1d_ln -> bias_act(gelu)
          -> PTX LDS-GEMM(scan_proj) -> ChronoMLOps O(T) linear_scan
          -> residual_layernorm -> Flash attention_pool
          -> ChronoVM 4-op bytecode mega-kernel (RESIDUAL_ADD -> LAYERNORM -> BIAS_ACT(silu) -> AXPBY) -> D2H!
    """

    def __init__(
        self,
        rt: ChronoZeroSdkRuntime,
        weights: dict[str, np.ndarray],
        *,
        J: int = 20,
        T: int = 48,
        C: int = 32,
        D: int = 96,
    ) -> None:
        try:
            from chronologic_engine.vm import VmProgram
        except Exception:
            from chrono_engine.vm import VmProgram

        self.rt = rt
        self.J, self.T, self.C, self.D = int(J), int(T), int(C), int(D)
        M = self.J * self.T

        # Pinned Host I/O (zero-initialized before warmup/capture so no stale NaN enters first graph pass!)
        self.p_in_h, self.h_in = rt.alloc_pinned((self.J, self.T, self.C), np.float32)
        self.p_out_h, self.h_out = rt.alloc_pinned((self.J, self.D), np.float32)
        self.h_in.fill(0.0)
        self.h_out.fill(0.0)
        self._dw_k = int(weights["dw_w"].shape[1])

        # Allocate ALL tensors inside ONE unified 256B-aligned VRAM arena (shared with ChronoVM!)
        ar = rt.arena
        self.s_in = ar.alloc((self.J, self.T, self.C), np.float32)
        self.s_h0 = ar.alloc((self.J, self.T, self.D), np.float32)
        self.s_h1 = ar.alloc((self.J, self.T, self.D), np.float32)
        self.s_h2 = ar.alloc((self.J, self.T, self.D), np.float32)
        self.s_bscan = ar.alloc((self.J, self.T, self.D), np.float32)
        self.s_scan = ar.alloc((self.J, self.T, self.D), np.float32)
        self.s_h3 = ar.alloc((self.J, self.T, self.D), np.float32)
        self.s_pool = ar.alloc((self.J, self.D), np.float32)
        self.s_vm0 = ar.alloc((self.J, self.D), np.float32)
        self.s_vm1 = ar.alloc((self.J, self.D), np.float32)
        self.s_vm2 = ar.alloc((self.J, self.D), np.float32)
        self.s_out = ar.alloc((self.J, self.D), np.float32)

        # Upload constant weights into the same arena
        self._w_slices: dict[str, ArenaTensor] = {}
        for k, arr in weights.items():
            a = np.ascontiguousarray(arr, dtype=np.float32)
            sl = ar.alloc(a.shape, np.float32)
            rt.upload_sync(a, sl.ptr)
            self._w_slices[k] = sl

        # Build & upload 4-op ChronoVM bytecode program operating on arena offsets directly!
        prog = (
            VmProgram()
            .residual_add(self.s_pool.offset, self._w_slices["vm_res"].offset, self.s_vm0.offset, M=self.J, D=self.D)
            .layernorm(
                self.s_vm0.offset,
                self.s_vm1.offset,
                gamma=self._w_slices["vm_ln_g"].offset,
                beta=self._w_slices["vm_ln_b"].offset,
                eps=1e-5,
                M=self.J,
                D=self.D,
            )
            .bias_act(
                self.s_vm1.offset,
                self.s_vm2.offset,
                bias=self._w_slices["vm_act_b"].offset,
                act="silu",
                M=self.J,
                D=self.D,
            )
            .axpby(
                self.s_vm2.offset,
                self.s_pool.offset,
                self.s_out.offset,
                alpha=0.85,
                beta=0.15,
                M=self.J,
                D=self.D,
            )
        )
        prog_u32 = prog.to_u32_array(append_halt=True)
        self._vm_num_ops = int(prog_u32.shape[0])
        self._d_vm_prog = rt.mem_alloc(prog_u32.nbytes)
        rt.upload_sync(prog_u32, self._d_vm_prog)

        w = self._w_slices
        self._keep_refs: list[Any] = []

        def _record() -> None:
            self._keep_refs.clear()
            rt.memcpy_h2d_async(self.s_in.ptr, self.p_in_h, self.s_in.nbytes)
            self._keep_refs.append(rt.launch_gemm_lds(self.s_in.ptr, w["w_in"].ptr, w["b_in"].ptr, self.s_h0.ptr, M, self.D, self.C))
            self._keep_refs.append(
                rt.launch_dwconv1d_ln(
                    self.s_h0.ptr, w["dw_w"].ptr, w["dw_b"].ptr, w["dw_g"].ptr, w["dw_bt"].ptr, self.s_h1.ptr,
                    self.J, self.T, self.D, int(weights["dw_w"].shape[1]), causal=True, add_residual=True, eps=1e-5,
                )
            )
            self._keep_refs.append(rt.launch_bias_act(self.s_h1.ptr, w["act_b"].ptr, self.s_h2.ptr, M, self.D, act_mode=0))
            self._keep_refs.append(rt.launch_gemm_lds(self.s_h2.ptr, w["w_scan"].ptr, w["b_scan"].ptr, self.s_bscan.ptr, M, self.D, self.D))
            self._keep_refs.append(rt.launch_linear_scan(w["a_decay"].ptr, self.s_bscan.ptr, self.s_scan.ptr, self.J, self.D, self.T, layout=1))
            self._keep_refs.append(
                rt.launch_residual_layernorm(self.s_scan.ptr, self.s_h1.ptr, w["ln_g"].ptr, w["ln_b"].ptr, self.s_h3.ptr, 0, M, self.D, eps=1e-5)
            )
            self._keep_refs.append(rt.launch_attention_pool(self.s_h3.ptr, w["pool_q"].ptr, self.s_pool.ptr, self.J, self.T, self.D))
            self._keep_refs.append(rt.launch_chrono_vm(self._d_vm_prog, self._vm_num_ops, self.J))
            rt.memcpy_d2h_async(self.p_out_h, self.s_out.ptr, self.s_out.nbytes)

        self._graph, self._gexec = rt.capture_graph(_record)
        self.last_gpu_ms: float = 0.0

    def infer(self, feat_jtc: np.ndarray) -> np.ndarray:
        """Execute all 10 stages (H2D + 2x PTX GEMM + 5x ChronoMLOps + 4-op ChronoVM + D2H) in 1 Graph launch!"""
        np.copyto(self.h_in, feat_jtc)
        self.last_gpu_ms = self.rt.launch_graph_timed(self._gexec)
        return self.h_out.copy()

    def profile_stages(self, feat_jtc: np.ndarray, iters: int = 30, tile: str = "auto") -> dict[str, float]:
        """Measure true isolated per-stage GPU event latency (ms, median) + eager 10-stage total."""
        rt = self.rt
        w = self._w_slices
        M = self.J * self.T
        np.copyto(self.h_in, feat_jtc)
        stages = (
            ("01_h2d_pinned", lambda: rt.memcpy_h2d_async(self.s_in.ptr, self.p_in_h, self.s_in.nbytes)),
            ("02_ptx_gemm_in", lambda: rt.launch_gemm_lds(self.s_in.ptr, w["w_in"].ptr, w["b_in"].ptr, self.s_h0.ptr, M, self.D, self.C, tile=tile)),
            ("03_ml_dwconv1d_ln", lambda: rt.launch_dwconv1d_ln(self.s_h0.ptr, w["dw_w"].ptr, w["dw_b"].ptr, w["dw_g"].ptr, w["dw_bt"].ptr, self.s_h1.ptr, self.J, self.T, self.D, self._dw_k, causal=True, add_residual=True, eps=1e-5)),
            ("04_ml_bias_gelu", lambda: rt.launch_bias_act(self.s_h1.ptr, w["act_b"].ptr, self.s_h2.ptr, M, self.D, act_mode=0)),
            ("05_ptx_gemm_scan", lambda: rt.launch_gemm_lds(self.s_h2.ptr, w["w_scan"].ptr, w["b_scan"].ptr, self.s_bscan.ptr, M, self.D, self.D, tile=tile)),
            ("06_ml_linear_scan", lambda: rt.launch_linear_scan(w["a_decay"].ptr, self.s_bscan.ptr, self.s_scan.ptr, self.J, self.D, self.T, layout=1)),
            ("07_ml_res_ln", lambda: rt.launch_residual_layernorm(self.s_scan.ptr, self.s_h1.ptr, w["ln_g"].ptr, w["ln_b"].ptr, self.s_h3.ptr, 0, M, self.D, eps=1e-5)),
            ("08_ml_attn_pool", lambda: rt.launch_attention_pool(self.s_h3.ptr, w["pool_q"].ptr, self.s_pool.ptr, self.J, self.T, self.D)),
            ("09_vm_4op_post", lambda: rt.launch_chrono_vm(self._d_vm_prog, self._vm_num_ops, self.J)),
            ("10_d2h_pinned", lambda: rt.memcpy_d2h_async(self.p_out_h, self.s_out.ptr, self.s_out.nbytes)),
        )
        # Prime pipeline once so every stage reads valid upstream data
        for _, fn in stages:
            fn()
        rt.sync()

        out: dict[str, float] = {}
        # Time each stage isolated (avoids Windows HIP WDDM multi-event coalescing within one flush!)
        for nm, fn in stages:
            ts: list[float] = []
            for it in range(iters + 5):
                rt.event_record(rt.ev_start)
                fn()
                rt.event_record(rt.ev_end)
                rt.flush()
                rt.event_synchronize(rt.ev_end)
                if it >= 5:
                    ts.append(rt.event_elapsed_ms(rt.ev_start, rt.ev_end))
            out[nm] = float(np.percentile(ts, 50))

        # Full eager 10-stage chain (single flush at end) vs captured 1-launch cuGraph
        ts_all: list[float] = []
        for it in range(iters + 5):
            rt.event_record(rt.ev_start)
            for _, fn in stages:
                fn()
            rt.event_record(rt.ev_end)
            rt.flush()
            rt.event_synchronize(rt.ev_end)
            if it >= 5:
                ts_all.append(rt.event_elapsed_ms(rt.ev_start, rt.ev_end))
        out["total_eager_10stage"] = float(np.percentile(ts_all, 50))
        return out


# ============================================================================
# 5B. SINGLE-GRAPH O(1) STREAMING STEP (`ChronoEngine v0.1.3` Fast Path!)
# ============================================================================

class ChronoZeroSdkStreamingStep:
    """Single-`cuGraphLaunch` O(1) `T=1` Streaming Step powered by `ChronoEngine v0.1.3`.

    Chains purely through lock-free `ChronoDropInShim` (0 `torch`, 0 `ORT`, 0 `hiprtc`/`nvrtc`):
      H2D -> `chrono_ml_wave32_gemv_f32` (in_proj + GELU, 128-bit float4)
          -> `chrono_ml_wave32_gemv_f32` (scan_proj)
          -> `chrono_ml_linear_scan_stateful_f32` (`T=1`, carries hidden state `h` in VRAM!)
          -> `chrono_ml_residual_layernorm_f32` (8-row Wave32 fast path for `D<=128`)
          -> `ChronoVM v2` (4,096 B LDS-hoisted persistent mega-kernel) -> D2H!
    """

    def __init__(
        self,
        rt: ChronoZeroSdkRuntime,
        weights: dict[str, np.ndarray],
        *,
        J: int = 26,
        C: int = 32,
        D: int = 96,
    ) -> None:
        try:
            from chronologic_engine.vm import VmProgram
        except Exception:
            from chrono_engine.vm import VmProgram

        if not rt.has_v013_wave32_8row or "chrono_ml_linear_scan_stateful_f32" not in rt._funcs:
            raise RuntimeError("ChronoZeroSdkStreamingStep requires ChronoEngine >= v0.1.3 24-kernel module")
        self.rt = rt
        self.J, self.C, self.D = int(J), int(C), int(D)
        ar = rt.arena

        self.p_in_h, self.h_in = rt.alloc_pinned((self.J, self.C), np.float32)
        self.p_out_h, self.h_out = rt.alloc_pinned((self.J, self.D), np.float32)
        self.h_in.fill(0.0)
        self.h_out.fill(0.0)

        self.s_in = ar.alloc((self.J, self.C), np.float32)
        self.s_h0 = ar.alloc((self.J, self.D), np.float32)
        self.s_bscan = ar.alloc((self.J, self.D), np.float32)
        self.s_state = ar.alloc((self.J, self.D), np.float32)
        self.s_scan = ar.alloc((self.J, self.D), np.float32)
        self.s_ln = ar.alloc((self.J, self.D), np.float32)
        self.s_vm0 = ar.alloc((self.J, self.D), np.float32)
        self.s_out = ar.alloc((self.J, self.D), np.float32)
        rt.upload_sync(np.zeros((self.J, self.D), dtype=np.float32), self.s_state.ptr)

        self._w_slices: dict[str, ArenaTensor] = {}
        for k, arr in weights.items():
            a = np.ascontiguousarray(arr, dtype=np.float32)
            sl = ar.alloc(a.shape, np.float32)
            rt.upload_sync(a, sl.ptr)
            self._w_slices[k] = sl

        prog = (
            VmProgram()
            .bias_act(
                self.s_ln.offset,
                self.s_vm0.offset,
                bias=self._w_slices["vm_act_b"].offset,
                act="silu",
                M=self.J,
                D=self.D,
            )
            .axpby(
                self.s_vm0.offset,
                self.s_ln.offset,
                self.s_out.offset,
                alpha=0.85,
                beta=0.15,
                M=self.J,
                D=self.D,
            )
        )
        prog_u32 = prog.to_u32_array(append_halt=True)
        self._vm_num_ops = int(prog_u32.shape[0])
        self._d_vm_prog = rt.mem_alloc(prog_u32.nbytes)
        rt.upload_sync(prog_u32, self._d_vm_prog)

        w = self._w_slices
        self._keep_refs: list[Any] = []

        def _record() -> None:
            self._keep_refs.clear()
            rt.memcpy_h2d_async(self.s_in.ptr, self.p_in_h, self.s_in.nbytes)
            self._keep_refs.append(rt.launch_wave32_gemv(self.s_in.ptr, w["w_in"].ptr, w["b_in"].ptr, self.s_h0.ptr, self.J, self.D, self.C, act_mode=0))
            self._keep_refs.append(rt.launch_wave32_gemv(self.s_h0.ptr, w["w_scan"].ptr, w["b_scan"].ptr, self.s_bscan.ptr, self.J, self.D, self.D, act_mode=0xFFFFFFFF))
            self._keep_refs.append(rt.launch_linear_scan_stateful(w["a_decay"].ptr, self.s_bscan.ptr, self.s_state.ptr, self.s_scan.ptr, self.s_state.ptr, self.J, self.D, T=1, layout=1))
            self._keep_refs.append(rt.launch_residual_layernorm(self.s_scan.ptr, self.s_h0.ptr, w["ln_g"].ptr, w["ln_b"].ptr, self.s_ln.ptr, 0, self.J, self.D, eps=1e-5))
            self._keep_refs.append(rt.launch_chrono_vm(self._d_vm_prog, self._vm_num_ops, self.J))
            rt.memcpy_d2h_async(self.p_out_h, self.s_out.ptr, self.s_out.nbytes)

        self._graph, self._gexec = rt.capture_graph(_record)
        self.reset_state()
        self.last_gpu_ms: float = 0.0

    def reset_state(self) -> None:
        self.rt.upload_sync(np.zeros((self.J, self.D), dtype=np.float32), self.s_state.ptr)

    def step(self, feat_jc: np.ndarray) -> np.ndarray:
        """Execute O(1) `T=1` streaming step (H2D + 2x Wave32 GEMV + Stateful Scan + 8-row LN + VM v2 + D2H) in 1 Graph!"""
        np.copyto(self.h_in, feat_jc)
        self.last_gpu_ms = self.rt.launch_graph_timed(self._gexec)
        return self.h_out.copy()


# ============================================================================
# 6. FORENSIC UPSTREAM GAP AUDIT FOR `phystools/ChronoEngine` (v0.1.3 -> v0.1.4)
# ============================================================================

CHRONO_ENGINE_V013_GAP_AUDIT: tuple[dict[str, str], ...] = (
    {
        "id": "G1",
        "priority": "RESOLVED (v0.1.3)",
        "module": "chrono_engine/isa/ptx_to_rdna2.py",
        "gap": "Conditional backward loop branches (`@%p bra LOOP_HEAD`).",
        "workaround_used": "Now natively supported in ChronoEngine v0.1.3.",
        "v013_fix": "Shipped in v0.1.3 (65cd524): backward conditional loop lowering.",
    },
    {
        "id": "G2",
        "priority": "P1 (v0.1.4)",
        "module": "chrono_engine/isa/ptx_to_rdna2.py",
        "gap": "Signed integer comparisons (`setp.{lt,le,gt,ge}.s32`) — verify signed i32 lowering for negative pixel bounds.",
        "workaround_used": "Used IEEE `setp.*.f32` for signed image coordinates and unsigned `setp.*.u32` for loop/tile indices.",
        "v013_fix": "Verify/complete `v_cmp_{lt,le,gt,ge}_i32_e64` opcodes in `rdna2_encoder.py`.",
    },
    {
        "id": "G3",
        "priority": "RESOLVED (v0.1.3)",
        "module": "chrono_engine/isa/ptx_to_rdna2.py",
        "gap": "Packed `dot2.f32.f16` (`v_dot2c_f32_f16` VOP3P) lowering for 2x FP16 throughput.",
        "workaround_used": "Now natively supported in ChronoEngine v0.1.3.",
        "v013_fix": "Shipped in v0.1.3 (65cd524): `dot2.f32.f16` + `ld/st.global.v4`.",
    },
    {
        "id": "G4",
        "priority": "RESOLVED (v0.1.3)",
        "module": "chrono_engine/isa/ptx_to_rdna2.py & rdna2_encoder.py",
        "gap": "2D/3D grids (`%tid.y/z`, `%ctaid.y/z`, `block_size=(16,16,1)`/`(4,4,4)`).",
        "workaround_used": "Now natively supported in ChronoEngine v0.1.3.",
        "v013_fix": "Shipped in v0.1.3 (65cd524): full 2D/3D AMDHSA kernel descriptors.",
    },
    {
        "id": "G5",
        "priority": "RESOLVED (v0.1.3)",
        "module": "chrono_engine/isa/ptx_to_rdna2.py",
        "gap": "`ld/st.global.u8`/`v4`, `ds_read/write_b64`, and lazy `lgkmcnt` batching.",
        "workaround_used": "Now natively supported in ChronoEngine v0.1.3 (`35 -> 18` waits).",
        "v013_fix": "Shipped in v0.1.3 (65cd524).",
    },
    {
        "id": "G6",
        "priority": "RESOLVED (v0.1.3)",
        "module": "chrono_engine/isa/ptx_to_rdna2.py",
        "gap": "Per-loop-interval O(N) VGPR liveness for multi-stage tiled kernels.",
        "workaround_used": "Now natively supported in ChronoEngine v0.1.3 (`80 -> 32` VGPRs, `797.25 GFLOPS`).",
        "v013_fix": "Shipped in v0.1.3 (65cd524).",
    },
    {
        "id": "G7",
        "priority": "RESOLVED (v0.1.3)",
        "module": "chrono_engine/isa/ptx_to_rdna2.py",
        "gap": "`sin`/`cos` & predicate ops lowering.",
        "workaround_used": "Now natively supported in ChronoEngine v0.1.3.",
        "v013_fix": "Shipped in v0.1.3 (65cd524).",
    },
    {
        "id": "G8",
        "priority": "RESOLVED (v0.1.3)",
        "module": "chrono_engine/dropin.py & chrono_vm_host.hpp",
        "gap": "First-class Python `cu_event_*`, `cu_mem_alloc_host`, `cu_memcpy_*_async` on `ChronoDropInShim` + `cvm_set_stream()`.",
        "workaround_used": "Migrated `ChronoZeroSdkRuntime` directly onto first-class v0.1.3 `ChronoDropInShim` methods!",
        "v013_fix": "Shipped in v0.1.3 (65cd524) + lock-free `fast_backend` (`4.25 us/launch`) + ChronoVM v2 LDS hoisting.",
    },
    {
        "id": "G9",
        "priority": "RESOLVED (v0.2.0)",
        "module": "chronologic_engine/blas.py & chrono_blas_*.hsaco",
        "gap": "`ChronoMLOps` v0.1.3 lacked batched FP16/BF16 Tensor-Core / `v_dot2c` GEMM & fused SwiGLU / persistent MLP2.",
        "workaround_used": "Now wired directly to `ChronoLogic Engine v0.2.0` `ChronoBLAS` (`launch_chronoblas_gemm`, `launch_chronoblas_persistent_mlp2`, `launch_chronoblas_swiglu`).",
        "v013_fix": "Shipped in ChronoLogic Engine v0.2.0 (e337957): 9 zero-spill ChronoBLAS kernels across CUDA/ROCm/Metal.",
    },
    {
        "id": "G10",
        "priority": "P2 (v0.1.4)",
        "module": "chrono_engine/isa/rdna2_encoder.py:EF_AMDGPU_MACH_MAP",
        "gap": "Clean-room PTX binary compiler targets RDNA2 (`gfx1030/1032/1035/1036`) only; RDNA3 (`gfx11xx`) and RDNA4 (`gfx12xx`) binary encoders not yet present.",
        "workaround_used": "Targets RX 6800S (`gfx1032`) & Radeon 680M (`gfx1035`) natively today.",
        "v013_fix": "Add RDNA3 (`gfx11xx` VOPD/dual-issue) and RDNA4 (`gfx12xx` `s_wait_dscnt` / `s_barrier_signal+wait`) ISA encoder tables.",
    },
    {
        "id": "G11",
        "priority": "RESOLVED (v0.1.3)",
        "module": "chrono_engine/isa/ptx_to_rdna2.py",
        "gap": "`div.u32`/`rem.u32` overshoot correction encoding.",
        "workaround_used": "Verified fixed in v0.1.3.",
        "v013_fix": "Shipped in v0.1.3.",
    },
    {
        "id": "G12",
        "priority": "RESOLVED (v0.2.0)",
        "module": "chronologic_engine/native/build_rocm.ps1 & build_cli.py",
        "gap": "Windows ROCm build failed when `clang++.exe` was ACL-blocked despite loadable `hiprtc`.",
        "workaround_used": "Resolved upstream in ChronoLogic Engine v0.1.4/v0.2.0 via automatic in-process `hiprtc` fallback.",
        "v013_fix": "Shipped in ChronoLogic Engine v0.1.4 (b193011) & v0.2.0.",
    },
)


__all__ = [
    "ArenaTensor",
    "CHRONO_ENGINE_V013_GAP_AUDIT",
    "ChronoZeroSdkRuntime",
    "ChronoZeroSdkStreamingStep",
    "ChronoZeroSdkTemporalBlock",
    "CompiledPtxArtifact",
    "ZeroSdkArena",
    "compile_and_audit_kononect_ptx_suite",
    "emit_ptx_gemm16_lds_f32",
    "emit_ptx_gemm_lds_f32",
    "emit_ptx_heatmap_dark_peak_f32",
    "emit_ptx_rgb_affine_norm_chw_f32",
    "ref_gemm_f32",
    "ref_heatmap_dark_peak_f32",
    "ref_rgb_affine_norm_chw_f32",
    "ref_st_temporal_o_t_pipeline",
]
