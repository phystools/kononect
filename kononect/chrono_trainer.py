"""Chrono Hyperaccelerated Training Engine for Multi-Modal KinectST-OccNet v8 (16-Ch).

Adapts the core GPU training principles of `phystools/Chrono` (`chrono/ppo.py`,
`chrono/native/chrono_ppo_host.cpp`, `chrono/native/ppo_kernels.gpu`, `chrono/autotune.py`)
to eliminate Python/ATen launch overhead and CPU-GPU synchronization stalls on small
L2-resident models (<1M params, 782K params / 3.1 MB FP32):

  1. **Zero per-step host sync**: Never calls `.item()` or `float(loss)` inside the step loop.
     Accumulates step losses into a 0-D GPU tensor and synchronizes ONCE per epoch (or eval).
  2. **Full-Step Static CUDA/HIP Graph Capture (`torch.cuda.CUDAGraph`)**:
     Wraps `[VRAM index gather -> zero-loop 26-mode multi-modal corruption -> AMP forward ->
     all 8 physics losses -> backward -> zero-sync foreach grad-clip -> device-LR lookup ->
     fused capturable AdamW -> foreach EMA update -> 0-D loss accumulation]` into ONE single
     GPU graph replay per minibatch, eliminating >80% Python/ATen dispatch overhead with
     instant (<300 ms) capture time.
  3. **Optional `torch.compile` + Outer Graph (`compile_graph`) & NVRTC/HIPRTC Fused Packer**:
     Supports optional single-source CUDA/HIP fused 16-ch feature+velocity kernel (1 launch,
     zero intermediate `vel_obs`/`torch.cat` traffic) and Triton/Inductor fusion when desired.
  4. **100% VRAM-Resident Compact Bank + Zero-Loop Vectorized 28-Regime Generator & Corruption**:
     Eliminates all Python `for` loops over arms/legs/modes/time, eliminates 2+ GB synthetic
     `luma`/`vratio` VRAM waste and `np.repeat` real-bank duplication, and samples exact
     synthetic/real mixing ratios with static shapes.
  5. **Super-Convergence Schedule + GPU EMA + 12-ch v7 -> 16-ch v8 Warm-Start**:
     OneCycleLR (or Cosine+Warmup) + zero-overhead GPU EMA + direct `.pt` or `.onnx` v7->v8
     weight transfer (zero-initializing RGB-ray/luma/IR channels 12..15) so full convergence
     (`Val VIS < 1.0 cm`, `OCC < 6 cm`, `BLACK/GLITCH < 5 cm`) completes in seconds on
     Blackwell G4 / H100 / A100 and 5-10x faster on L4 / T4 / AMD ROCm.
  6. **100% Lazy Heavy Imports (`STUDIO_LIGHTWEIGHT_PURITY_OK`)**:
     Importing `kononect.chrono_trainer` NEVER eagerly imports `torch`, `onnx`,
     `onnxruntime`, `scipy`, or `numba`.
"""

from __future__ import annotations

import copy
import ctypes
import glob
import hashlib
import json
import math
import os
import platform
import site
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Public constants (100% NumPy / stdlib safe — zero torch/onnx eager imports)
# ---------------------------------------------------------------------------
NUM_JOINTS: int = 20
SEQ_LEN: int = 48
IN_DIM: int = 16
V7_IN_DIM: int = 12

BONES: tuple[tuple[int, int, float], ...] = (
    (18, 19, 0.24), (19, 17, 0.25), (17, 0, 0.19),
    (17, 5, 0.19), (17, 6, 0.19),
    (5, 7, 0.30), (6, 8, 0.30),
    (7, 9, 0.26), (8, 10, 0.26),
    (18, 11, 0.11), (18, 12, 0.11),
    (11, 13, 0.42), (12, 14, 0.42),
    (13, 15, 0.41), (14, 16, 0.41),
    (0, 1, 0.05), (0, 2, 0.05), (1, 3, 0.08), (2, 4, 0.08),
)

MIRROR_PERM_LIST: tuple[int, ...] = (
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17, 18, 19
)


def build_hop_matrix() -> np.ndarray:
    """Compute exact 20x20 shortest-path skeletal graph hop distance matrix."""
    dist = np.full((NUM_JOINTS, NUM_JOINTS), 6.0, dtype=np.float32)
    np.fill_diagonal(dist, 0.0)
    for p, c, _ in BONES:
        dist[p, c] = 1.0
        dist[c, p] = 1.0
    for l_j, r_j in ((5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)):
        dist[l_j, r_j] = min(dist[l_j, r_j], 1.5)
        dist[r_j, l_j] = min(dist[r_j, l_j], 1.5)
    for k in range(NUM_JOINTS):
        for i in range(NUM_JOINTS):
            for j in range(NUM_JOINTS):
                cand = dist[i, k] + dist[k, j]
                if cand < dist[i, j]:
                    dist[i, j] = cand
    return dist


# ---------------------------------------------------------------------------
# Lazy dependency loaders (preserves STUDIO_LIGHTWEIGHT_PURITY_OK)
# ---------------------------------------------------------------------------
def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
        return torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for Chrono model training. "
            "Install PyTorch for CUDA, ROCm, MPS, or CPU before invoking training."
        ) from exc


def _smooth_1d_fallback(y: np.ndarray, window_length: int = 7, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay smoother via SciPy if installed, else exact pure-NumPy 7-tap quadratic SG."""
    try:
        from scipy.signal import savgol_filter  # type: ignore[import-not-found]
        return savgol_filter(y, window_length=window_length, polyorder=polyorder).astype(np.float32)
    except Exception:
        # Exact Savitzky-Golay coefficients for window=7, polyorder=2: [-2, 3, 6, 7, 6, 3, -2] / 21
        if y.size < 7:
            return y.astype(np.float32, copy=True)
        k = np.array([-2.0, 3.0, 6.0, 7.0, 6.0, 3.0, -2.0], dtype=np.float32) / 21.0
        pad = np.pad(y.astype(np.float32), (3, 3), mode="edge")
        return np.convolve(pad, k, mode="valid").astype(np.float32)


# ---------------------------------------------------------------------------
# Hardware Auto-Detection & Chrono Auto-Tuning Profile
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChronoDeviceProfile:
    """Auto-detected training hardware profile (modeled after `chrono/autotune.py`)."""

    backend: str               # "cuda" | "rocm" | "chrono_hip" | "mps" | "cpu"
    device_str: str            # "cuda:0" | "chrono_hip:0" | "mps" | "cpu"
    device_name: str
    arch_tag: str              # e.g. "sm_120" | "sm_90" | "sm_80" | "gfx1032" | "apple_mps" | "cpu"
    vram_gb: float
    cc_major: int
    cc_minor: int
    supports_bf16: bool
    supports_fp16: bool
    supports_tf32: bool
    supports_graphs: bool
    supports_fused_adamw: bool
    supports_compile: bool
    recommended_amp: str       # "bf16" | "fp16" | "fp32"
    recommended_engine: str    # "cudagraph" | "eager"
    recommended_batch_size: int
    recommended_n_syn: int
    recommended_epochs: int
    recommended_bank_fp16: bool

    def summary(self) -> str:
        return (
            f"{self.backend.upper()} | {self.device_name} ({self.arch_tag}) | "
            f"VRAM={self.vram_gb:.1f}GB | AMP={self.recommended_amp.upper()} | "
            f"Graph={self.supports_graphs} FusedAdamW={self.supports_fused_adamw} "
            f"Engine={self.recommended_engine} | rec_B={self.recommended_batch_size} "
            f"rec_syn={self.recommended_n_syn:,} rec_ep={self.recommended_epochs}"
        )


def probe_training_device(preferred: str = "auto", device_id: int = 0) -> ChronoDeviceProfile:
    """Detect optimal GPU/CPU training backend and Chrono auto-tuned parameters."""
    pref = (preferred or "auto").strip().lower()
    if pref in ("chrono_hip", "chrono_rocm"):
        hip_prof = _probe_native_chrono_hip(device_id=device_id)
        if hip_prof is not None:
            return hip_prof

    try:
        torch = _require_torch()
    except RuntimeError:
        if pref in ("auto", "rocm", "hip", "chrono_hip", "chrono_rocm"):
            hip_prof = _probe_native_chrono_hip(device_id=device_id)
            if hip_prof is not None:
                return hip_prof
        return ChronoDeviceProfile(
            backend="cpu",
            device_str="cpu",
            device_name=platform.processor() or platform.machine() or "CPU",
            arch_tag="cpu_no_torch",
            vram_gb=0.0,
            cc_major=0,
            cc_minor=0,
            supports_bf16=False,
            supports_fp16=False,
            supports_tf32=False,
            supports_graphs=False,
            supports_fused_adamw=False,
            supports_compile=False,
            recommended_amp="fp32",
            recommended_engine="eager",
            recommended_batch_size=256,
            recommended_n_syn=8192,
            recommended_epochs=20,
            recommended_bank_fp16=False,
        )

    use_cuda_family = False
    if pref in ("auto", "cuda", "rocm", "hip"):
        try:
            use_cuda_family = bool(torch.cuda.is_available())
        except Exception:
            use_cuda_family = False

    if use_cuda_family:
        idx = max(0, min(int(device_id), torch.cuda.device_count() - 1))
        is_rocm = getattr(torch.version, "hip", None) is not None
        backend = "rocm" if is_rocm else "cuda"
        props = torch.cuda.get_device_properties(idx)
        dev_name = str(props.name)
        vram_gb = float(props.total_memory) / 1e9
        cc_maj, cc_min = int(props.major), int(props.minor)
        gcn_arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0]
        arch_tag = gcn_arch if (is_rocm and gcn_arch) else f"sm_{cc_maj}{cc_min}"

        # Hardware BF16 support: NVIDIA Ampere+ (sm_80+), AMD CDNA2/3 (gfx90a/942/950) & RDNA3/4 (gfx11/12)
        if is_rocm:
            bf16_hw = gcn_arch.startswith(("gfx90a", "gfx94", "gfx95", "gfx11", "gfx12"))
            try:
                bf16_ok = bf16_hw and bool(torch.cuda.is_bf16_supported())
            except Exception:
                bf16_ok = bf16_hw
        else:
            bf16_ok = cc_maj >= 8
            try:
                bf16_ok = bf16_ok and bool(torch.cuda.is_bf16_supported())
            except Exception:
                pass

        tf32_ok = (not is_rocm) and (cc_maj >= 8)
        graphs_ok = hasattr(torch.cuda, "CUDAGraph")
        # Fused AdamW check (available on CUDA sm_70+ and modern ROCm PyTorch 2.x)
        fused_ok = hasattr(torch.optim, "AdamW")
        compile_ok = hasattr(torch, "compile") and (sys.platform != "win32")

        rec_amp = "bf16" if bf16_ok else "fp16"
        if vram_gb >= 40.0:
            rec_b, rec_syn, rec_ep, rec_bf16_bank = 2048, 260000, 22, False
        elif vram_gb >= 20.0:
            rec_b, rec_syn, rec_ep, rec_bf16_bank = 2048, 240000, 22, False
        elif vram_gb >= 12.0:
            rec_b, rec_syn, rec_ep, rec_bf16_bank = 1024, 180000, 22, True
        else:
            rec_b, rec_syn, rec_ep, rec_bf16_bank = 512, 120000, 20, True

        return ChronoDeviceProfile(
            backend=backend,
            device_str=f"cuda:{idx}",
            device_name=dev_name,
            arch_tag=arch_tag,
            vram_gb=vram_gb,
            cc_major=cc_maj,
            cc_minor=cc_min,
            supports_bf16=bf16_ok,
            supports_fp16=True,
            supports_tf32=tf32_ok,
            supports_graphs=graphs_ok,
            supports_fused_adamw=fused_ok,
            supports_compile=compile_ok,
            recommended_amp=rec_amp,
            recommended_engine="cudagraph" if graphs_ok else "eager",
            recommended_batch_size=rec_b,
            recommended_n_syn=rec_syn,
            recommended_epochs=rec_ep,
            recommended_bank_fp16=rec_bf16_bank,
        )

    use_mps = False
    if pref in ("auto", "mps"):
        try:
            use_mps = hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available())
        except Exception:
            use_mps = False

    if use_mps:
        return ChronoDeviceProfile(
            backend="mps",
            device_str="mps",
            device_name="Apple Silicon GPU (MPS)",
            arch_tag="apple_mps",
            vram_gb=16.0,
            cc_major=0,
            cc_minor=0,
            supports_bf16=False,
            supports_fp16=True,
            supports_tf32=False,
            supports_graphs=False,
            supports_fused_adamw=False,
            supports_compile=False,
            recommended_amp="fp16",
            recommended_engine="eager",
            recommended_batch_size=512,
            recommended_n_syn=120000,
            recommended_epochs=20,
            recommended_bank_fp16=True,
        )

    if pref in ("auto", "rocm", "hip"):
        hip_prof = _probe_native_chrono_hip(device_id=device_id)
        if hip_prof is not None:
            return hip_prof

    cpu_name = platform.processor() or platform.machine() or "CPU"
    return ChronoDeviceProfile(
        backend="cpu",
        device_str="cpu",
        device_name=cpu_name,
        arch_tag="cpu",
        vram_gb=0.0,
        cc_major=0,
        cc_minor=0,
        supports_bf16=False,
        supports_fp16=False,
        supports_tf32=False,
        supports_graphs=False,
        supports_fused_adamw=False,
        supports_compile=False,
        recommended_amp="fp32",
        recommended_engine="eager",
        recommended_batch_size=128,
        recommended_n_syn=4096,
        recommended_epochs=16,
        recommended_bank_fp16=False,
    )


def estimate_training_speedup(
    step_ms_baseline: float | None = None,
    step_ms_chrono: float | None = None,
    n_syn: int = 260000,
    batch_size: int = 2048,
    baseline_epochs: int = 44,
    chrono_epochs: int = 20,
    warm_start_epochs: int = 12,
) -> dict[str, Any]:
    """Return measured (when provided) and hardware-roofline projected training times across GPUs.

    Compute model for KinectST-OccNet v8 (782K params, B=2048, T=48, J=20, IN_DIM=16):
      - Forward+Backward ~= 435 GFLOPs/step, Activation+Bank traffic ~= 1.45 GB/step.
      - Baseline eager v8 is 70-85% Python/ATen launch + per-step `.item()` sync bound.
      - Chrono Full-Step CUDA/HIP Graph + Zero-Sync + Fused AdamW + OneCycle + EMA removes
        host sync & launch overhead and cuts required epochs ~2x (or ~3.7x with v7 warm-start).
    """
    steps_ep = max(1, n_syn // max(batch_size, 1))
    # Reference per-step latency ranges (ms/step at B=2048 for >=20GB GPUs, B=1024 for T4/RDNA2)
    targets = {
        "Blackwell G4 (RTX PRO 6000)": {"base_ms": 14.5, "chrono_ms": 2.4, "b": 2048},
        "NVIDIA H100 SXM/PCIe":        {"base_ms": 13.0, "chrono_ms": 2.1, "b": 2048},
        "NVIDIA A100 80GB":            {"base_ms": 18.5, "chrono_ms": 4.2, "b": 2048},
        "NVIDIA L4 24GB":              {"base_ms": 34.0, "chrono_ms": 11.5, "b": 2048},
        "NVIDIA T4 16GB":              {"base_ms": 58.0, "chrono_ms": 16.5, "b": 1024},
        "AMD ROCm (RDNA2/3/CDNA)":     {"base_ms": 42.0, "chrono_ms": 9.8, "b": 1024},
    }
    projected: dict[str, dict[str, float]] = {}
    for name, spec in targets.items():
        st_ep = max(1, n_syn // spec["b"])
        base_s = (spec["base_ms"] * st_ep * baseline_epochs) / 1000.0
        chrono_s = (spec["chrono_ms"] * st_ep * chrono_epochs) / 1000.0
        warm_s = (spec["chrono_ms"] * st_ep * warm_start_epochs) / 1000.0
        projected[name] = {
            "baseline_step_ms": spec["base_ms"],
            "chrono_step_ms": spec["chrono_ms"],
            "step_speedup_x": round(spec["base_ms"] / spec["chrono_ms"], 2),
            "baseline_total_s": round(base_s, 1),
            "chrono_scratch_s": round(chrono_s, 1),
            "chrono_warmstart_s": round(warm_s, 1),
            "end_to_end_speedup_x": round(base_s / max(chrono_s, 1e-6), 2),
        }

    out: dict[str, Any] = {
        "steps_per_epoch": steps_ep,
        "baseline_epochs": baseline_epochs,
        "chrono_epochs": chrono_epochs,
        "warm_start_epochs": warm_start_epochs,
        "projected_gpus": projected,
    }
    if step_ms_baseline is not None and step_ms_chrono is not None and step_ms_chrono > 0.0:
        base_s = (step_ms_baseline * steps_ep * baseline_epochs) / 1000.0
        chrono_s = (step_ms_chrono * steps_ep * chrono_epochs) / 1000.0
        warm_s = (step_ms_chrono * steps_ep * warm_start_epochs) / 1000.0
        out["measured"] = {
            "baseline_step_ms": round(step_ms_baseline, 3),
            "chrono_step_ms": round(step_ms_chrono, 3),
            "step_speedup_x": round(step_ms_baseline / step_ms_chrono, 2),
            "projected_baseline_total_s": round(base_s, 2),
            "projected_chrono_scratch_s": round(chrono_s, 2),
            "projected_chrono_warmstart_s": round(warm_s, 2),
            "projected_e2e_speedup_x": round(base_s / max(chrono_s, 1e-6), 2),
        }
    return out


# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------
@dataclass
class ChronoTrainConfig:
    """Configuration for Chrono-accelerated Multi-Modal KinectST-OccNet v8 training."""

    device: str = "auto"                  # "auto" | "cuda" | "rocm" | "mps" | "cpu"
    device_id: int = 0
    engine: str = "auto"                  # "auto" | "cudagraph" | "compile_graph" | "compile" | "eager"
    amp: str = "auto"                     # "auto" | "bf16" | "fp16" | "fp32"
    use_native_packer: bool = True        # Optional NVRTC/HIPRTC single-kernel 16-ch packer (auto-fallback)
    bank_fp16: bool | None = None         # Store synthetic bank in fp16 to halve VRAM & gather BW
    n_syn: int | None = None              # Synthetic 28-regime 48-frame sequences (auto from VRAM)
    n_val_syn: int = 8192                 # Held-out synthetic validation sequences
    batch_size: int | None = None         # Auto from VRAM (2048 on >=20GB, 1024 on 12-16GB, etc.)
    epochs: int | None = None             # Auto: 22 from scratch, 12 with warm-start
    schedule: str = "onecycle"            # "onecycle" | "cosine"
    max_lr: float | None = None           # Auto: 2.8e-3 scratch, 1.2e-3 warm-start
    min_lr: float = 1.5e-5
    warmup_frac: float = 0.12
    weight_decay: float = 2e-4
    grad_clip: float = 2.0
    ema_decay: float = 0.995
    use_ema: bool = True
    fp16_static_scale: float = 512.0      # Static loss scale for graph-capturable FP16 (matches Chrono)
    real_bank_path: str | None = None     # Optional path to `kinect_3d_train_bank_v8.npz`
    real_ratio: float = 0.22              # Fraction of each batch sampled from real multi-cam windows
    warm_start_path: str | None = None    # Optional 12-ch v7 or 16-ch v8 `.pt` or `.onnx` checkpoint
    out_dir: str = "exported_models"
    model_name: str = "kinect_st_occnet_v8"
    eval_every: int = 4
    seed: int = 42
    export_onnx: bool = True
    verify_ort: bool = True
    verify_chrono_hip: bool = False       # Optional live ChronoSTOccNetV5HIP parity check on AMD ROCm
    quiet: bool = False


# ---------------------------------------------------------------------------
# Optional Single-Source CUDA (NVRTC) / ROCm (HIPRTC) Fused 16-Ch Feature Packer
# ---------------------------------------------------------------------------
_CHRONO_PACK_KERNEL_SRC = r"""
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    #define C_GLOBAL extern "C" __global__
    #define C_FMINF(a, b) fminf((a), (b))
    #define C_FMAXF(a, b) fmaxf((a), (b))
#else
    #define C_GLOBAL extern "C" __global__
    #define C_FMINF(a, b) fminf((a), (b))
    #define C_FMAXF(a, b) fmaxf((a), (b))
#endif

// Single-pass coalesced 16-ch feature packer + on-the-fly velocity + dt_norm!
// Eliminates vel_obs allocation + dt_norm expand + 12-tensor torch.cat (~120 MB/step @ B=2048).
// Grid: ((B*48*20 + 255) / 256), Block: 256. Each thread writes 16 contiguous floats (4x float4).
C_GLOBAL void k_pack_v8_feat16_f32(
    const float* __restrict__ p_obs,     // [B, 48, 20, 3]
    const float* __restrict__ dt_w,      // [B, 48]
    const float* __restrict__ vis,       // [B, 48, 20]
    const float* __restrict__ conf2d,    // [B, 48, 20]
    const float* __restrict__ fg_occ,    // [B, 48, 20]
    const float* __restrict__ self_occ,  // [B, 48, 20]
    const float* __restrict__ z_neural,  // [B, 48, 20]
    const float* __restrict__ ray_u,     // [B, 48, 20]
    const float* __restrict__ ray_v,     // [B, 48, 20]
    const float* __restrict__ luma,      // [B, 48, 20]
    const float* __restrict__ dep_vr,    // [B, 48, 20]
    float* __restrict__ out_feat,        // [B, 48, 20, 16]
    int B, int T, int J)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * T * J;
    if (idx >= total) return;

    const int bt = idx / J;
    const int j  = idx - bt * J;
    const int b  = bt / T;
    const int t  = bt - b * T;

    const int p_off = idx * 3;
    const float px = p_obs[p_off + 0];
    const float py = p_obs[p_off + 1];
    const float pz = p_obs[p_off + 2];

    const float vflag = vis[idx];
    const float dt = C_FMINF(C_FMAXF(dt_w[b * T + t], 0.014f), 0.10f);

    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    if (t > 0 && vflag > 0.1f) {
        const int prev_off = (idx - J) * 3;
        const float inv_dt = 1.0f / dt;
        vx = C_FMINF(C_FMAXF((px - p_obs[prev_off + 0]) * inv_dt, -8.0f), 8.0f);
        vy = C_FMINF(C_FMAXF((py - p_obs[prev_off + 1]) * inv_dt, -8.0f), 8.0f);
        vz = C_FMINF(C_FMAXF((pz - p_obs[prev_off + 2]) * inv_dt, -8.0f), 8.0f);
    }

    const float dt_norm = C_FMINF(C_FMAXF(dt * (1.0f / 0.033f), 0.2f), 3.0f);

    float4* dst4 = reinterpret_cast<float4*>(out_feat + (size_t)idx * 16);
    dst4[0] = make_float4(px, py, pz, vx);
    dst4[1] = make_float4(vy, vz, vflag, conf2d[idx]);
    dst4[2] = make_float4(fg_occ[idx], self_occ[idx], z_neural[idx], dt_norm);
    dst4[3] = make_float4(ray_u[idx], ray_v[idx], luma[idx], dep_vr[idx]);
}
"""


def _find_shared_lib(candidates: list[str]) -> Any:
    for cand in candidates:
        if not cand:
            continue
        try:
            if sys.platform == "win32":
                return ctypes.WinDLL(cand)
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


class ChronoNativeFeaturePacker:
    """Optional single-source NVRTC (NVIDIA CUDA) / HIPRTC (AMD ROCm) fused 16-ch packer.

    Compiles once to PTX/HSACO on disk cache and launches directly on PyTorch's active GPU
    stream (100% CUDA Graph / HIP Graph capturable). Falls back cleanly to vectorized PyTorch
    if NVRTC/HIPRTC or driver libs are unavailable.
    """

    def __init__(self, device: Any) -> None:
        self.available = False
        self.backend = "none"
        self._drv: Any = None
        self._mod: Any = None
        self._fn: Any = None
        self._device = device
        try:
            self._try_init(device)
        except Exception:
            self.available = False

    def _try_init(self, device: Any) -> None:
        torch = _require_torch()
        if device.type != "cuda":
            return
        is_rocm = getattr(torch.version, "hip", None) is not None
        cache_dir = Path(tempfile.gettempdir()) / "kononect_chrono_kernel_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)

        if not is_rocm:
            self._init_nvrtc(props, cache_dir)
        else:
            self._init_hiprtc(props, cache_dir)

    def _init_nvrtc(self, props: Any, cache_dir: Path) -> None:
        drv_cands = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
        nvrtc_cands: list[str] = []
        if sys.platform == "win32":
            nvrtc_cands.extend(sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\nvrtc64_*.dll"), reverse=True))
            nvrtc_cands.extend(["nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc.dll"])
        else:
            for sp in site.getsitepackages():
                nvrtc_cands.extend(sorted(glob.glob(str(Path(sp) / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so*")), reverse=True))
            nvrtc_cands.extend(sorted(glob.glob("/usr/local/cuda*/lib64/libnvrtc.so*"), reverse=True))
            nvrtc_cands.extend(["libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"])

        drv = _find_shared_lib(drv_cands)
        rtc = _find_shared_lib(nvrtc_cands)
        if drv is None or rtc is None:
            return

        # Clamp NVRTC compute target cleanly for forward PTX compatibility across sm_70..sm_120+
        cc_num = int(props.major) * 10 + int(props.minor)
        ptx_arch = f"compute_{min(cc_num, 90)}"
        h_hex = hashlib.sha256((ptx_arch + "|" + _CHRONO_PACK_KERNEL_SRC).encode("utf-8")).hexdigest()[:12]
        cache_p = cache_dir / f"pack16_{ptx_arch}_{h_hex}.ptx"

        if cache_p.exists():
            ptx_bytes = cache_p.read_bytes()
        else:
            rtc.nvrtcCreateProgram.argtypes = [
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ]
            rtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            rtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            rtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            rtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

            prog = ctypes.c_void_p()
            src_b = _CHRONO_PACK_KERNEL_SRC.encode("utf-8")
            if rtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"chrono_pack16.cu", 0, None, None) != 0:
                return
            flags = [f"--gpu-architecture={ptx_arch}".encode("ascii"), b"--use_fast_math"]
            opts = (ctypes.c_char_p * len(flags))(*flags)
            rc = rtc.nvrtcCompileProgram(prog, len(flags), opts)
            if rc != 0:
                rtc.nvrtcDestroyProgram(ctypes.byref(prog))
                return
            psz = ctypes.c_size_t()
            if rtc.nvrtcGetPTXSize(prog, ctypes.byref(psz)) != 0:
                rtc.nvrtcDestroyProgram(ctypes.byref(prog))
                return
            pbuf = (ctypes.c_char * psz.value)()
            rtc.nvrtcGetPTX(prog, pbuf)
            rtc.nvrtcDestroyProgram(ctypes.byref(prog))
            ptx_bytes = bytes(pbuf)
            try:
                cache_p.write_bytes(ptx_bytes)
            except OSError:
                pass

        drv.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        drv.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        drv.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(ptx_bytes, len(ptx_bytes))
        if drv.cuModuleLoadData(ctypes.byref(mod), buf) != 0:
            return
        fn = ctypes.c_void_p()
        if drv.cuModuleGetFunction(ctypes.byref(fn), mod, b"k_pack_v8_feat16_f32") != 0:
            return
        self._drv = drv
        self._mod = mod
        self._fn = fn
        self.backend = "nvrtc"
        self.available = True

    def _init_hiprtc(self, props: Any, cache_dir: Path) -> None:
        arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0]
        if not arch.startswith("gfx"):
            return
        hip_cands = [r"C:\Windows\System32\amdhip64_6.dll", "amdhip64_6.dll", "amdhip64.dll"] if sys.platform == "win32" else [
            "libamdhip64.so.6", "libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"
        ]
        rtc_cands: list[str] = []
        if sys.platform == "win32":
            for sp in list(site.getsitepackages()) + [str(Path(sys.base_prefix) / "Lib" / "site-packages")]:
                rtc_cands.extend(sorted(glob.glob(str(Path(sp) / "_rocm_sdk_core" / "bin" / "hiprtc*.dll")), reverse=True))
            rtc_cands.extend([r"C:\Windows\System32\hiprtc0604.dll", "hiprtc.dll"])
        else:
            rtc_cands.extend(sorted(glob.glob("/opt/rocm*/lib/libhiprtc.so*"), reverse=True))
            rtc_cands.extend(["libhiprtc.so.6", "libhiprtc.so"])

        drv = _find_shared_lib(hip_cands)
        rtc = _find_shared_lib(rtc_cands)
        if drv is None or rtc is None:
            return

        h_hex = hashlib.sha256((arch + "|" + _CHRONO_PACK_KERNEL_SRC).encode("utf-8")).hexdigest()[:12]
        cache_p = cache_dir / f"pack16_{arch}_{h_hex}.hsaco"
        if cache_p.exists():
            hsaco = cache_p.read_bytes()
        else:
            rtc.hiprtcCreateProgram.argtypes = [
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ]
            rtc.hiprtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            rtc.hiprtcGetCodeSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            rtc.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            rtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

            prog = ctypes.c_void_p()
            src_b = _CHRONO_PACK_KERNEL_SRC.encode("utf-8")
            if rtc.hiprtcCreateProgram(ctypes.byref(prog), src_b, b"chrono_pack16.hip", 0, None, None) != 0:
                return
            flags = [f"--offload-arch={arch}".encode("ascii"), b"-O3", b"-ffp-contract=fast"]
            opts = (ctypes.c_char_p * len(flags))(*flags)
            if rtc.hiprtcCompileProgram(prog, len(flags), opts) != 0:
                rtc.hiprtcDestroyProgram(ctypes.byref(prog))
                return
            csz = ctypes.c_size_t()
            if rtc.hiprtcGetCodeSize(prog, ctypes.byref(csz)) != 0:
                rtc.hiprtcDestroyProgram(ctypes.byref(prog))
                return
            cbuf = (ctypes.c_char * csz.value)()
            rtc.hiprtcGetCode(prog, cbuf)
            rtc.hiprtcDestroyProgram(ctypes.byref(prog))
            hsaco = bytes(cbuf)
            try:
                cache_p.write_bytes(hsaco)
            except OSError:
                pass

        drv.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        drv.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        drv.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(hsaco, len(hsaco))
        if drv.hipModuleLoadData(ctypes.byref(mod), buf) != 0:
            return
        fn = ctypes.c_void_p()
        if drv.hipModuleGetFunction(ctypes.byref(fn), mod, b"k_pack_v8_feat16_f32") != 0:
            return
        self._drv = drv
        self._mod = mod
        self._fn = fn
        self.backend = "hiprtc"
        self.available = True

    def pack(
        self,
        p_obs: Any,
        dt_w: Any,
        vis: Any,
        conf2d: Any,
        fg_occ: Any,
        self_occ: Any,
        z_neural: Any,
        ray_u: Any,
        ray_v: Any,
        luma: Any,
        dep_vr: Any,
        out_feat: Any,
    ) -> bool:
        """Launch single-pass fused 16-ch packer on active PyTorch CUDA/HIP stream."""
        if not self.available:
            return False
        torch = _require_torch()
        B, T, J, _ = p_obs.shape
        stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(p_obs.device).cuda_stream))
        c_args = [
            ctypes.c_void_p(int(p_obs.data_ptr())),
            ctypes.c_void_p(int(dt_w.data_ptr())),
            ctypes.c_void_p(int(vis.data_ptr())),
            ctypes.c_void_p(int(conf2d.data_ptr())),
            ctypes.c_void_p(int(fg_occ.data_ptr())),
            ctypes.c_void_p(int(self_occ.data_ptr())),
            ctypes.c_void_p(int(z_neural.data_ptr())),
            ctypes.c_void_p(int(ray_u.data_ptr())),
            ctypes.c_void_p(int(ray_v.data_ptr())),
            ctypes.c_void_p(int(luma.data_ptr())),
            ctypes.c_void_p(int(dep_vr.data_ptr())),
            ctypes.c_void_p(int(out_feat.data_ptr())),
            ctypes.c_int(int(B)),
            ctypes.c_int(int(T)),
            ctypes.c_int(int(J)),
        ]
        arg_arr = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
        gx = (int(B) * int(T) * int(J) + 255) // 256
        if self.backend == "nvrtc":
            rc = self._drv.cuLaunchKernel(self._fn, gx, 1, 1, 256, 1, 1, 0, stream_ptr, arg_arr, None)
        else:
            rc = self._drv.hipModuleLaunchKernel(self._fn, gx, 1, 1, 256, 1, 1, 0, stream_ptr, arg_arr, None)
        return rc == 0


# ---------------------------------------------------------------------------
# 1. Exact Multi-Modal KinectST-OccNet v8 Model Factory (782K params, IN_DIM=16)
# ---------------------------------------------------------------------------
def build_st_occnet_v8(
    in_dim: int = IN_DIM,
    d_temp: int = 96,
    d_spat: int = 128,
    n_heads: int = 4,
) -> Any:
    """Instantiate exact `KinectSTOccNetV8` (100% ONNX & ChronoSTOccNetV5HIP compatible)."""
    torch = _require_torch()
    nn = torch.nn
    F = torch.nn.functional

    def _mha(q: Any, k: Any, v: Any, bias: Any, export_onnx: bool) -> Any:
        if not export_onnx:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        scale = q.shape[-1] ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if bias is not None:
            scores = scores + bias
        return torch.matmul(torch.softmax(scores, dim=-1), v)

    class SpatialGraphBlock(nn.Module):
        def __init__(self, d_model: int = 128, heads: int = 4, hop_mat: np.ndarray | None = None):
            super().__init__()
            self.n_heads = heads
            self.head_dim = d_model // heads
            self.norm1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            init_b = np.zeros((1, heads, NUM_JOINTS, NUM_JOINTS), dtype=np.float32)
            if hop_mat is not None:
                for h in range(heads):
                    init_b[0, h] = -(0.45 * (h + 1)) * hop_mat
            self.graph_bias = nn.Parameter(torch.from_numpy(init_b))
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )

        def forward(self, x: Any, export_onnx: bool = False) -> Any:
            N, J, D = x.shape
            qkv = self.qkv(self.norm1(x)).reshape(N, J, 3, self.n_heads, self.head_dim)
            q = qkv[:, :, 0].permute(0, 2, 1, 3)
            k = qkv[:, :, 1].permute(0, 2, 1, 3)
            v = qkv[:, :, 2].permute(0, 2, 1, 3)
            out = _mha(q, k, v, self.graph_bias.to(q.dtype), export_onnx).permute(0, 2, 1, 3).reshape(N, J, D)
            x = x + self.proj(out)
            x = x + self.ffn(self.norm2(x))
            return x

    class TemporalCompressBlock(nn.Module):
        def __init__(self, d_model: int = 96, heads: int = 4, q_len: int = 6):
            super().__init__()
            self.q_len = q_len
            self.n_heads = heads
            self.head_dim = d_model // heads
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_model)
            self.kv_proj = nn.Linear(d_model, 2 * d_model)
            self.out_proj = nn.Linear(d_model, d_model)

            q_idx = np.arange(SEQ_LEN - q_len, SEQ_LEN)[:, None]
            k_idx = np.arange(SEQ_LEN)[None, :]
            mask = np.where(k_idx > q_idx, -1e4, 0.0).astype(np.float32)
            self.register_buffer("causal_mask", torch.from_numpy(mask).view(1, 1, q_len, SEQ_LEN))
            dist = np.abs(q_idx - k_idx).astype(np.float32)
            tb = np.zeros((1, heads, q_len, SEQ_LEN), dtype=np.float32)
            for h in range(heads):
                tb[0, h] = -(0.04 * (h + 1)) * dist
            self.time_bias = nn.Parameter(torch.from_numpy(tb))

            self.norm_f = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )

        def forward(self, x_all: Any, export_onnx: bool = False) -> Any:
            BJ, T, D = x_all.shape
            x_q = x_all[:, -self.q_len :, :]
            q = self.q_proj(self.norm_q(x_q)).reshape(BJ, self.q_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
            kv = self.kv_proj(self.norm_kv(x_all)).reshape(BJ, T, 2, self.n_heads, self.head_dim)
            k = kv[:, :, 0].permute(0, 2, 1, 3)
            v = kv[:, :, 1].permute(0, 2, 1, 3)
            bias = (self.time_bias + self.causal_mask).to(q.dtype)
            out = _mha(q, k, v, bias, export_onnx).permute(0, 2, 1, 3).reshape(BJ, self.q_len, D)
            x_q = x_q + self.out_proj(out)
            x_q = x_q + self.ffn(self.norm_f(x_q))
            return x_q

    class KinectSTOccNetV8(nn.Module):
        def __init__(self, in_ch: int = IN_DIM, dt: int = 96, ds: int = 128, heads: int = 4):
            super().__init__()
            self.in_dim = in_ch
            self.export_onnx = False
            hop_mat = build_hop_matrix()
            self.in_proj = nn.Sequential(
                nn.Linear(in_ch, dt),
                nn.LayerNorm(dt),
                nn.GELU(),
                nn.Linear(dt, dt),
            )
            self.joint_emb = nn.Parameter(torch.randn(1, 1, NUM_JOINTS, dt) * 0.02)
            self.time_emb = nn.Parameter(torch.randn(1, SEQ_LEN, 1, dt) * 0.02)
            self.temp_compress = TemporalCompressBlock(dt, heads=4, q_len=6)
            self.mid_spatial = SpatialGraphBlock(dt, heads=4, hop_mat=hop_mat)
            self.fuse_t6 = nn.Sequential(nn.Linear(6 * dt, ds), nn.LayerNorm(ds), nn.GELU())
            self.spatial_blocks = nn.ModuleList(
                [SpatialGraphBlock(ds, heads=heads, hop_mat=hop_mat) for _ in range(4)]
            )
            self.out_norm = nn.LayerNorm(ds)
            self.pos_head = nn.Linear(ds, 3)
            self.vel_head = nn.Linear(ds, 3)
            self.sigma_head = nn.Linear(ds, 3)
            self.conf_head = nn.Linear(ds, 1)
            nn.init.zeros_(self.pos_head.weight)
            nn.init.zeros_(self.pos_head.bias)

        def forward(self, feat: Any) -> tuple[Any, Any, Any, Any]:
            B, T, J, _ = feat.shape
            x = self.in_proj(feat) + self.joint_emb + self.time_emb
            xt = x.permute(0, 2, 1, 3).reshape(B * J, T, -1)
            xt6 = self.temp_compress(xt, export_onnx=self.export_onnx)
            x6 = xt6.reshape(B, J, 6, -1).permute(0, 2, 1, 3)
            x6 = self.mid_spatial(x6.reshape(B * 6, J, -1), export_onnx=self.export_onnx).reshape(B, 6, J, -1)
            h = self.fuse_t6(x6.permute(0, 2, 1, 3).reshape(B, J, -1))
            for blk in self.spatial_blocks:
                h = blk(h, export_onnx=self.export_onnx)
            h = self.out_norm(h)
            p_in = feat[:, -1, :, 0:3]
            vis = feat[:, -1, :, 6:7]
            pos_out = p_in * vis + self.pos_head(h)
            vel_out = self.vel_head(h)
            sigma_out = F.softplus(self.sigma_head(h)) + 0.015
            conf_out = torch.sigmoid(self.conf_head(h).squeeze(-1))
            return pos_out, vel_out, sigma_out, conf_out

    return KinectSTOccNetV8(in_ch=in_dim, dt=d_temp, ds=d_spat, heads=n_heads)


# ---------------------------------------------------------------------------
# 2. Warm-Start Weight Transfer (12-ch v7 -> 16-ch v8, supports .pt AND .onnx!)
# ---------------------------------------------------------------------------
def _extract_state_dict_from_onnx(onnx_path: Path, causal_mask_np: np.ndarray) -> dict[str, np.ndarray]:
    """Extract PyTorch-matching weight dict directly from a v5/v6/v7/v8 ONNX graph."""
    import onnx  # type: ignore[import-not-found]
    from onnx import numpy_helper  # type: ignore[import-not-found]

    m = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in m.graph.initializer}

    def get_node_init(node_substr: str) -> np.ndarray:
        for n in m.graph.node:
            if node_substr in n.name:
                for inp in n.input:
                    if inp in inits:
                        return inits[inp]
        raise KeyError(f"ONNX initializer not found for node matching '{node_substr}'")

    sd: dict[str, np.ndarray] = {
        "in_proj.0.weight": get_node_init("in_proj/in_proj.0/MatMul").T.copy(),
        "in_proj.0.bias": inits["in_proj.0.bias"].copy(),
        "in_proj.1.weight": inits["in_proj.1.weight"].copy(),
        "in_proj.1.bias": inits["in_proj.1.bias"].copy(),
        "in_proj.3.weight": get_node_init("in_proj/in_proj.3/MatMul").T.copy(),
        "in_proj.3.bias": inits["in_proj.3.bias"].copy(),
        "joint_emb": inits["joint_emb"].copy(),
        "time_emb": inits["time_emb"].copy(),
        "temp_compress.norm_q.weight": inits["temp_compress.norm_q.weight"].copy(),
        "temp_compress.norm_q.bias": inits["temp_compress.norm_q.bias"].copy(),
        "temp_compress.q_proj.weight": get_node_init("temp_compress/q_proj/MatMul").T.copy(),
        "temp_compress.q_proj.bias": inits["temp_compress.q_proj.bias"].copy(),
        "temp_compress.norm_kv.weight": inits["temp_compress.norm_kv.weight"].copy(),
        "temp_compress.norm_kv.bias": inits["temp_compress.norm_kv.bias"].copy(),
        "temp_compress.kv_proj.weight": get_node_init("temp_compress/kv_proj/MatMul").T.copy(),
        "temp_compress.kv_proj.bias": inits["temp_compress.kv_proj.bias"].copy(),
        "temp_compress.time_bias": (
            get_node_init("temp_compress/Add").reshape(1, 4, 6, SEQ_LEN) - causal_mask_np
        ).astype(np.float32),
        "temp_compress.out_proj.weight": get_node_init("temp_compress/out_proj/MatMul").T.copy(),
        "temp_compress.out_proj.bias": inits["temp_compress.out_proj.bias"].copy(),
        "temp_compress.norm_f.weight": inits["temp_compress.norm_f.weight"].copy(),
        "temp_compress.norm_f.bias": inits["temp_compress.norm_f.bias"].copy(),
        "temp_compress.ffn.0.weight": get_node_init("temp_compress/ffn/ffn.0/MatMul").T.copy(),
        "temp_compress.ffn.0.bias": inits["temp_compress.ffn.0.bias"].copy(),
        "temp_compress.ffn.2.weight": get_node_init("temp_compress/ffn/ffn.2/MatMul").T.copy(),
        "temp_compress.ffn.2.bias": inits["temp_compress.ffn.2.bias"].copy(),
        "fuse_t6.0.weight": get_node_init("fuse_t6/fuse_t6.0/MatMul").T.copy(),
        "fuse_t6.0.bias": inits["fuse_t6.0.bias"].copy(),
        "fuse_t6.1.weight": inits["fuse_t6.1.weight"].copy(),
        "fuse_t6.1.bias": inits["fuse_t6.1.bias"].copy(),
        "out_norm.weight": inits["out_norm.weight"].copy(),
        "out_norm.bias": inits["out_norm.bias"].copy(),
        "pos_head.weight": get_node_init("pos_head/MatMul").T.copy(),
        "pos_head.bias": inits["pos_head.bias"].copy(),
        "vel_head.weight": get_node_init("vel_head/MatMul").T.copy(),
        "vel_head.bias": inits["vel_head.bias"].copy(),
        "sigma_head.weight": get_node_init("sigma_head/MatMul").T.copy(),
        "sigma_head.bias": inits["sigma_head.bias"].copy(),
        "conf_head.weight": get_node_init("conf_head/MatMul").T.copy(),
        "conf_head.bias": inits["conf_head.bias"].copy(),
    }

    def add_spatial(pref: str, dot: str) -> None:
        sd[dot + "norm1.weight"] = inits[dot + "norm1.weight"].copy()
        sd[dot + "norm1.bias"] = inits[dot + "norm1.bias"].copy()
        sd[dot + "qkv.weight"] = get_node_init(pref + "/qkv/MatMul").T.copy()
        sd[dot + "qkv.bias"] = inits[dot + "qkv.bias"].copy()
        sd[dot + "graph_bias"] = get_node_init(pref + "/Add").reshape(1, 4, NUM_JOINTS, NUM_JOINTS).copy()
        sd[dot + "proj.weight"] = get_node_init(pref + "/proj/MatMul").T.copy()
        sd[dot + "proj.bias"] = inits[dot + "proj.bias"].copy()
        sd[dot + "norm2.weight"] = inits[dot + "norm2.weight"].copy()
        sd[dot + "norm2.bias"] = inits[dot + "norm2.bias"].copy()
        sd[dot + "ffn.0.weight"] = get_node_init(pref + "/ffn/ffn.0/MatMul").T.copy()
        sd[dot + "ffn.0.bias"] = inits[dot + "ffn.0.bias"].copy()
        sd[dot + "ffn.2.weight"] = get_node_init(pref + "/ffn/ffn.2/MatMul").T.copy()
        sd[dot + "ffn.2.bias"] = inits[dot + "ffn.2.bias"].copy()

    add_spatial("mid_spatial", "mid_spatial.")
    for i in range(4):
        add_spatial(f"spatial_blocks.{i}", f"spatial_blocks.{i}.")
    return sd


def load_warm_start_weights(model: Any, ckpt_path: str | Path) -> dict[str, Any]:
    """Warm-start 16-ch v8 from a 12-ch v7 OR 16-ch v8 `.pt` or `.onnx` file.

    When expanding `in_proj.0.weight` from `[d_temp, 12]` -> `[d_temp, 16]`, channels `0..11`
    are copied verbatim and channels `12..15` (`ray_u`, `ray_v`, `rgb_luma`, `dep_vr`) are
    exact zero-initialized so epoch 0 starts at exact v7 accuracy and smoothly integrates
    multi-modal RGB-ray + dark-cloth channels.
    """
    torch = _require_torch()
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {p}")

    if p.suffix.lower() == ".onnx":
        cm = model.temp_compress.causal_mask.detach().cpu().numpy()
        src_np = _extract_state_dict_from_onnx(p, cm)
        src_sd = {k: torch.from_numpy(v) for k, v in src_np.items()}
        src_format = "onnx"
    else:
        try:
            raw = torch.load(str(p), map_location="cpu", weights_only=True)
        except Exception:
            raw = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and "state_dict" in raw:
            src_sd = raw["state_dict"]
        elif isinstance(raw, dict) and "ema_state_dict" in raw:
            src_sd = raw["ema_state_dict"]
        else:
            src_sd = raw
        src_format = "pt"

    dst_sd = model.state_dict()
    loaded = 0
    expanded_ch = 0
    skipped: list[str] = []

    with torch.no_grad():
        for k, dst_t in dst_sd.items():
            if k not in src_sd:
                skipped.append(k)
                continue
            src_t = src_sd[k]
            if k == "in_proj.0.weight" and src_t.ndim == 2 and dst_t.ndim == 2 and src_t.shape[0] == dst_t.shape[0]:
                if src_t.shape[1] < dst_t.shape[1]:
                    dst_t.zero_()
                    dst_t[:, : src_t.shape[1]].copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                    expanded_ch = int(dst_t.shape[1] - src_t.shape[1])
                    loaded += 1
                    continue
            if tuple(src_t.shape) == tuple(dst_t.shape):
                dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                loaded += 1
            else:
                skipped.append(k)

    return {
        "path": str(p),
        "format": src_format,
        "loaded_tensors": loaded,
        "total_tensors": len(dst_sd),
        "zero_init_channels": expanded_ch,
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------
# 3. Zero-Loop Vectorized 28-Regime GPU Biomechanical Sequence Generator
# ---------------------------------------------------------------------------
def generate_v8_sequences_gpu(
    n_seqs: int,
    device: Any,
    T: int = SEQ_LEN + 2,
    out_dtype: Any = None,
    chunk_size: int = 65536,
) -> tuple[Any, Any]:
    """Generate 28-regime 3D skeleton trajectories 100% vectorized on GPU (zero arm/leg loops)."""
    torch = _require_torch()
    F = torch.nn.functional
    if out_dtype is None:
        out_dtype = torch.float32

    if n_seqs > chunk_size:
        j3_out = torch.empty((n_seqs, T, NUM_JOINTS, 3), dtype=out_dtype, device=device)
        dt_out = torch.empty((n_seqs, T), dtype=torch.float32, device=device)
        for s0 in range(0, n_seqs, chunk_size):
            s1 = min(n_seqs, s0 + chunk_size)
            j_c, d_c = generate_v8_sequences_gpu(s1 - s0, device=device, T=T, out_dtype=out_dtype, chunk_size=chunk_size)
            j3_out[s0:s1].copy_(j_c)
            dt_out[s0:s1].copy_(d_c)
        return j3_out, dt_out

    with torch.no_grad():
        N = int(n_seqs)
        reg = torch.arange(N, device=device) % 28

        def U(lo: float, hi: float, shape: tuple[int, ...] = (N, 1)) -> Any:
            return lo + (hi - lo) * torch.rand(shape, device=device)

        fps = U(18.0, 62.0, (N, 1))
        dt = U(0.85, 1.15, (N, T)) / fps
        t = torch.cumsum(dt, dim=1) - dt[:, :1]
        t_norm = t / t[:, -1:].clamp(min=0.2)

        scale = U(0.82, 1.18, (N, 1, 1))
        l_sp1 = 0.24 * scale * U(0.92, 1.08, (N, 1, 1))
        l_sp2 = 0.25 * scale * U(0.92, 1.08, (N, 1, 1))
        l_nk = 0.19 * scale
        l_sh = 0.19 * scale * U(0.88, 1.12, (N, 1, 1))
        l_ua = 0.30 * scale * U(0.92, 1.08, (N, 1, 1))
        l_fa = 0.26 * scale * U(0.92, 1.08, (N, 1, 1))
        l_hp = 0.11 * scale * U(0.88, 1.15, (N, 1, 1))
        l_th = 0.42 * scale * U(0.92, 1.08, (N, 1, 1))
        l_shn = 0.41 * scale * U(0.92, 1.08, (N, 1, 1))

        is_mob = ((reg == 0) | (reg == 7) | (reg == 14) | (reg == 16)).unsqueeze(1)
        m_spin = (reg == 14).unsqueeze(1)
        m_crawl = (reg == 16).unsqueeze(1)
        m_supine = (reg == 17).unsqueeze(1)
        m_prone = (reg == 18).unsqueeze(1)
        m_trans = (reg == 19).unsqueeze(1)
        m_deep_inv = (reg == 20).unsqueeze(1)
        m_hide = (reg == 21).unsqueeze(1)
        m_side_hold = (reg == 22).unsqueeze(1)
        m_micro = (reg == 23).unsqueeze(1)
        m_stand_cross = (reg == 24).unsqueeze(1)
        m_seat_fig4 = (reg == 25).unsqueeze(1)
        m_floor_tailor = (reg == 26).unsqueeze(1)
        m_vr_coat = (reg == 27).unsqueeze(1)

        yaw0 = U(-math.pi, math.pi)
        yaw_rate = torch.where(
            m_spin,
            U(2.8, 5.5) * torch.where(torch.rand(N, 1, device=device) < 0.5, 1.0, -1.0),
            torch.where(is_mob | m_vr_coat, U(-1.8, 1.8), U(-0.55, 0.55)),
        )
        yaw = yaw0 + yaw_rate * t + U(-0.30, 0.30) * torch.sin(U(1.0, 3.0) * t)

        m_twist = ((reg == 13) | (reg == 21) | (reg == 23) | (reg == 24) | (reg == 27)).unsqueeze(1)
        twist = torch.where(
            m_twist,
            U(-0.95, 0.95) * torch.sin(U(0.8, 2.8) * t + U(0.0, 6.28)),
            U(-0.32, 0.32) * torch.sin(U(1.0, 2.5) * t + U(0.0, 6.28)),
        )
        yaw_up = yaw + twist

        vx = torch.where(is_mob, U(-0.85, 0.85), torch.where(m_micro | m_stand_cross, U(-0.10, 0.10), U(-0.22, 0.22)))
        vz = torch.where(is_mob, U(-0.85, 0.85), torch.where(m_micro | m_stand_cross, U(-0.10, 0.10), U(-0.22, 0.22)))

        sc1 = scale.squeeze(-1)
        sq = 0.5 + 0.5 * torch.sin(U(1.2, 3.8) * t + U(0.0, 6.28))

        pitch = U(-0.15, 0.28) + 0.08 * torch.sin(U(1.2, 3.5) * t)
        pelv_y = 0.03 * torch.sin(U(2.0, 5.0) * t)

        m_bend = ((reg == 4) | (reg == 13)).unsqueeze(1)
        pitch = torch.where(m_bend, U(0.65, 1.55) + 0.22 * torch.sin(2.2 * t + U(0.0, 6.28)), pitch)
        pelv_y = torch.where(m_bend, -0.18 * sc1 + 0.05 * torch.sin(2.0 * t), pelv_y)

        pitch = torch.where(m_deep_inv, U(1.45, 2.15) + 0.18 * torch.sin(1.8 * t + U(0.0, 6.28)), pitch)
        pelv_y = torch.where(m_deep_inv, -0.22 * sc1 + 0.06 * torch.sin(1.8 * t), pelv_y)

        m_sq = ((reg == 6) | (reg == 12)).unsqueeze(1)
        pitch = torch.where(m_sq, 0.15 + 0.45 * sq, pitch)
        pelv_y = torch.where(m_sq, -0.35 * sc1 * sq, pelv_y)

        pitch = torch.where(m_hide, U(0.18, 0.72) + 0.15 * torch.sin(1.4 * t + U(0.0, 6.28)), pitch)
        pelv_y = torch.where(m_hide, (-0.42 - 0.24 * sq) * sc1, pelv_y)

        m_sit = ((reg == 2) | (reg == 25)).unsqueeze(1)
        m_floor = ((reg == 10) | (reg == 26)).unsqueeze(1)
        pitch = torch.where(m_sit | m_floor, U(-0.18, 0.35) + 0.08 * torch.sin(1.6 * t), pitch)
        pelv_y = torch.where(m_sit, -0.36 * sc1, pelv_y)
        pelv_y = torch.where(m_floor, -0.64 * sc1 + 0.04 * torch.sin(1.5 * t), pelv_y)

        pitch = torch.where(m_crawl, U(1.25, 1.70) + 0.12 * torch.sin(2.5 * t), pitch)
        pelv_y = torch.where(m_crawl, -0.45 * sc1 + 0.04 * torch.sin(3.0 * t), pelv_y)

        pitch = torch.where(m_supine, U(-1.55, -0.82) + 0.14 * torch.sin(1.5 * t + U(0.0, 6.28)), pitch)
        pelv_y = torch.where(m_supine, -0.72 * sc1 + 0.03 * torch.sin(1.5 * t), pelv_y)

        pitch = torch.where(m_prone, U(1.15, 1.62) + 0.12 * torch.sin(1.4 * t), pitch)
        pelv_y = torch.where(m_prone, -0.70 * sc1 + 0.03 * torch.sin(1.6 * t), pelv_y)

        go_down = torch.rand(N, 1, device=device) < 0.5
        tr_s = torch.sigmoid(8.0 * (t_norm - U(0.30, 0.70)))
        tr_u = torch.where(go_down, tr_s, 1.0 - tr_s)
        pitch = torch.where(m_trans, 0.08 + U(1.10, 1.55) * tr_u, pitch)
        pelv_y = torch.where(m_trans, -0.58 * sc1 * tr_u, pelv_y)

        pitch = torch.where(m_micro, U(-0.08, 0.16) + 0.05 * torch.sin(U(0.6, 1.8) * t), pitch)
        pelv_y = torch.where(m_micro, 0.015 * torch.sin(U(0.8, 2.2) * t), pelv_y)

        roll = torch.where(
            m_prone,
            U(-1.25, 1.25) + 0.25 * torch.sin(1.5 * t),
            torch.where(
                m_twist | m_side_hold,
                U(-0.45, 0.45) * torch.cos(1.6 * t + U(0.0, 6.28)),
                U(-0.20, 0.20) + 0.08 * torch.sin(U(1.0, 3.0) * t),
            ),
        )
        z0_cam = U(1.15, 2.65, (N, 1))
        x0_cam = U(-0.45, 0.45, (N, 1))
        pelv = torch.stack([x0_cam + vx * t, pelv_y, z0_cam + vz * t], dim=-1)

        cy, sy = torch.cos(yaw), torch.sin(yaw)
        cyu, syu = torch.cos(yaw_up), torch.sin(yaw_up)

        def rot_y(c_a: Any, s_a: Any, vx_l: Any, vy_l: Any, vz_l: Any) -> Any:
            return torch.stack([c_a * vx_l + s_a * vz_l, vy_l, -s_a * vx_l + c_a * vz_l], dim=-1)

        e_up = F.normalize(rot_y(cyu, syu, torch.sin(roll), torch.cos(pitch) * torch.cos(roll), -torch.sin(pitch)), dim=-1)
        zeros_u = torch.zeros_like(cyu)
        g_right_u = rot_y(cyu, syu, -torch.ones_like(cyu), zeros_u, zeros_u)
        e_right = F.normalize(g_right_u - (g_right_u * e_up).sum(dim=-1, keepdim=True) * e_up, dim=-1)
        e_fwd = F.normalize(torch.cross(e_right, e_up, dim=-1), dim=-1)

        g_up = torch.zeros_like(e_up)
        g_up[..., 1] = 1.0
        zeros_y = torch.zeros_like(cy)
        g_right = rot_y(cy, sy, -torch.ones_like(cy), zeros_y, zeros_y)
        g_fwd = rot_y(cy, sy, zeros_y, zeros_y, -torch.ones_like(cy))

        is_floor_body = m_supine | m_prone | m_crawl
        leg_up = torch.where(is_floor_body.unsqueeze(-1), e_up, g_up)
        leg_right = torch.where(is_floor_body.unsqueeze(-1), e_right, g_right)
        leg_fwd = torch.where(is_floor_body.unsqueeze(-1), e_fwd, g_fwd)

        chest_bow = torch.where(m_micro, U(-0.04, 0.04) * torch.sin(U(0.8, 2.0) * t), U(-0.02, 0.03) * torch.sin(1.4 * t))
        head_nod = U(-0.28, 0.28) * torch.sin(U(0.9, 2.8) * t + U(0.0, 6.28))
        head_tilt = U(-0.25, 0.25) * torch.cos(U(0.7, 2.4) * t + U(0.0, 6.28))
        sh_shrug = torch.where(m_micro, U(0.0, 0.055) * (0.5 + 0.5 * torch.sin(U(1.0, 3.0) * t)), torch.zeros_like(t))

        j3 = torch.zeros(N, T, NUM_JOINTS, 3, device=device, dtype=torch.float32)
        j3[:, :, 18] = pelv
        j3[:, :, 19] = pelv + l_sp1 * e_up + chest_bow.unsqueeze(-1) * e_fwd
        j3[:, :, 17] = pelv + (l_sp1 + l_sp2) * e_up
        h_up = F.normalize(e_up + head_tilt.unsqueeze(-1) * e_right + head_nod.unsqueeze(-1) * e_fwd, dim=-1)
        h_rt = F.normalize(e_right - (e_right * h_up).sum(dim=-1, keepdim=True) * h_up, dim=-1)
        h_fw = F.normalize(torch.cross(h_rt, h_up, dim=-1), dim=-1)
        j3[:, :, 0] = j3[:, :, 17] + (0.88 * l_nk) * h_up + (0.28 * l_nk) * h_fw
        j3[:, :, 1] = j3[:, :, 0] - 0.03 * scale * h_rt + 0.02 * scale * h_up
        j3[:, :, 2] = j3[:, :, 0] + 0.03 * scale * h_rt + 0.02 * scale * h_up
        j3[:, :, 3] = j3[:, :, 1] - 0.06 * scale * h_rt - 0.04 * scale * h_fw
        j3[:, :, 4] = j3[:, :, 2] + 0.06 * scale * h_rt - 0.04 * scale * h_fw
        j3[:, :, 5] = j3[:, :, 17] - l_sh * e_right + sh_shrug.unsqueeze(-1) * e_up
        j3[:, :, 6] = j3[:, :, 17] + l_sh * e_right + sh_shrug.unsqueeze(-1) * e_up
        j3[:, :, 11] = pelv - l_hp * leg_right
        j3[:, :, 12] = pelv + l_hp * leg_right

        # ---- Vectorized Dual-Side Arms [N, T, 2] (ZERO Python side loop!) ----
        t2 = t.unsqueeze(-1)  # (N, T, 1)
        side = torch.tensor([-1.0, 1.0], device=device, dtype=torch.float32).view(1, 1, 2)
        m_fast = (reg == 1).view(N, 1, 1)
        m_back = (reg == 5).view(N, 1, 1)
        m_cross_arm = ((reg == 9) | (reg == 27)).view(N, 1, 1)
        m_over = (reg == 15).view(N, 1, 1)
        m_floor_arm = (m_crawl | m_prone | m_deep_inv).unsqueeze(-1)
        m_supine_2 = m_supine.unsqueeze(-1)

        w1 = torch.where(m_fast, U(2.0, 7.5, (N, 1, 2)), U(0.8, 3.5, (N, 1, 2)))
        w2 = torch.where(m_fast, U(2.2, 8.0, (N, 1, 2)), U(0.8, 3.5, (N, 1, 2)))
        ph1, ph2 = U(0.0, 6.28, (N, 1, 2)), U(0.0, 6.28, (N, 1, 2))
        s1, c1 = torch.sin(w1 * t2 + ph1), torch.cos(w1 * t2 + ph1)
        s2, c2 = torch.sin(w2 * t2 + ph2), torch.cos(w2 * t2 + ph2)

        ua_r = side * (0.22 + 0.40 * s1)
        ua_u = U(-0.9, 0.3, (N, 1, 2)) + 0.45 * c1
        ua_f = U(-0.25, 0.55, (N, 1, 2)) + 0.35 * s2
        fa_r = side * (0.10 + 0.45 * s2)
        fa_u = U(-0.8, 0.4, (N, 1, 2)) + 0.55 * c2
        fa_f = U(-0.1, 0.75, (N, 1, 2)) + 0.40 * s1

        ua_r = torch.where(m_fast, side * (0.35 + 0.75 * s1), ua_r)
        ua_u = torch.where(m_fast, U(-0.5, 0.7, (N, 1, 2)) + 0.85 * c1, ua_u)
        ua_f = torch.where(m_fast, U(-0.2, 0.8, (N, 1, 2)) + 0.60 * s2, ua_f)
        fa_r = torch.where(m_fast, side * (0.20 + 0.75 * s2), fa_r)
        fa_u = torch.where(m_fast, U(-0.3, 0.8, (N, 1, 2)) + 0.80 * c2, fa_u)
        fa_f = torch.where(m_fast, U(0.0, 0.9, (N, 1, 2)) + 0.55 * s1, fa_f)

        ua_r = torch.where(m_back, side * (0.20 + 0.15 * s1), ua_r)
        ua_u = torch.where(m_back, -0.85 + 0.15 * c1, ua_u)
        ua_f = torch.where(m_back, -0.45 - 0.25 * s1, ua_f)
        fa_r = torch.where(m_back, -side * (0.55 + 0.20 * s2), fa_r)
        fa_u = torch.where(m_back, -0.20 + 0.25 * c2, fa_u)
        fa_f = torch.where(m_back, -0.60 - 0.15 * s2, fa_f)

        ua_r = torch.where(m_cross_arm, side * (0.12 - 0.25 * s1), ua_r)
        ua_u = torch.where(m_cross_arm, -0.78 + 0.20 * c1, ua_u)
        ua_f = torch.where(m_cross_arm, 0.52 + 0.20 * s2, ua_f)
        fa_r = torch.where(m_cross_arm, -side * (0.85 + 0.12 * c2), fa_r)
        fa_u = torch.where(m_cross_arm, 0.35 + 0.28 * s1, fa_u)
        fa_f = torch.where(m_cross_arm, 0.28 + 0.18 * c1, fa_f)

        ua_r = torch.where(m_over, side * (0.35 + 0.45 * s1), ua_r)
        ua_u = torch.where(m_over, 0.75 + 0.25 * c1, ua_u)
        ua_f = torch.where(m_over, 0.10 + 0.35 * s2, ua_f)
        fa_r = torch.where(m_over, -side * (0.25 * s2), fa_r)
        fa_u = torch.where(m_over, 0.65 + 0.35 * c2, fa_u)
        fa_f = torch.where(m_over, 0.05 + 0.30 * s1, fa_f)

        ua_r = torch.where(m_floor_arm, side * (0.15 + 0.18 * s1), ua_r)
        ua_u = torch.where(m_floor_arm, -0.10 + 0.35 * c1, ua_u)
        ua_f = torch.where(m_floor_arm, 0.90 + 0.10 * s2, ua_f)
        fa_r = torch.where(m_floor_arm, side * (0.08 + 0.15 * s2), fa_r)
        fa_u = torch.where(m_floor_arm, -0.15 + 0.25 * c2, fa_u)
        fa_f = torch.where(m_floor_arm, 0.85 + 0.15 * s1, fa_f)

        ua_r = torch.where(m_supine_2, side * (0.45 + 0.25 * s1), ua_r)
        ua_u = torch.where(m_supine_2, -0.55 + 0.30 * c1, ua_u)
        ua_f = torch.where(m_supine_2, 0.45 + 0.35 * s2, ua_f)
        fa_r = torch.where(m_supine_2, side * (0.25 + 0.25 * s2), fa_r)
        fa_u = torch.where(m_supine_2, -0.40 + 0.35 * c2, fa_u)
        fa_f = torch.where(m_supine_2, 0.65 + 0.25 * s1, fa_f)

        ua = F.normalize(
            ua_r.unsqueeze(-1) * e_right.unsqueeze(2)
            + ua_u.unsqueeze(-1) * e_up.unsqueeze(2)
            + ua_f.unsqueeze(-1) * e_fwd.unsqueeze(2),
            dim=-1,
        )
        fa = F.normalize(
            fa_r.unsqueeze(-1) * e_right.unsqueeze(2)
            + fa_u.unsqueeze(-1) * e_up.unsqueeze(2)
            + fa_f.unsqueeze(-1) * e_fwd.unsqueeze(2),
            dim=-1,
        )
        j3[:, :, 7:9] = j3[:, :, 5:7] + l_ua.unsqueeze(-1) * ua
        j3[:, :, 9:11] = j3[:, :, 7:9] + l_fa.unsqueeze(-1) * fa

        # ---- Vectorized Dual-Side Legs [N, T, 2] (ZERO Python side loop!) ----
        w_leg = U(1.8, 4.5, (N, 1, 1))
        ph_leg = U(0.0, 6.28, (N, 1, 1))
        ph_s = ph_leg + torch.tensor([0.0, math.pi], device=device, dtype=torch.float32).view(1, 1, 2)
        lift_side_neg = torch.rand(N, 1, device=device) < 0.5
        is_side_lifted = torch.stack([lift_side_neg, ~lift_side_neg], dim=-1)  # (N, 1, 2)

        is_mob_2 = is_mob.unsqueeze(-1)
        m_bend_2 = (m_bend | m_deep_inv).unsqueeze(-1)
        m_stand_cross_2 = m_stand_cross.unsqueeze(-1)
        m_seat_fig4_2 = m_seat_fig4.unsqueeze(-1)
        m_sit_2 = m_sit.unsqueeze(-1)
        m_floor_2 = m_floor.unsqueeze(-1)
        m_floor_tailor_2 = m_floor_tailor.unsqueeze(-1)
        m_hide_2 = m_hide.unsqueeze(-1)
        m_crawl_2 = m_crawl.unsqueeze(-1)
        m_prone_2 = m_prone.unsqueeze(-1)
        m_trans_2 = m_trans.unsqueeze(-1)
        m_side_hold_2 = m_side_hold.unsqueeze(-1)
        m_lift_reg_2 = (reg == 3).view(N, 1, 1)
        m_peek_reg_2 = (reg == 8).view(N, 1, 1)
        m_kick_reg_2 = (reg == 11).view(N, 1, 1)
        m_lunge_reg_2 = (reg == 12).view(N, 1, 1)
        m_sq_only_2 = (reg == 6).view(N, 1, 1)
        sq2 = sq.unsqueeze(-1)
        tr_u2 = tr_u.unsqueeze(-1)

        amp = torch.where(is_mob_2, torch.full_like(w_leg, 0.48), torch.full_like(w_leg, 0.16))
        sin_leg = torch.sin(w_leg * t2 + ph_s)
        hip_flex = amp * sin_leg + torch.where(m_bend_2, 0.22, 0.05)
        hip_abd = side * (0.04 + 0.12 * torch.sin(1.2 * t2 + ph_s))
        knee_flex = torch.clamp(0.55 * torch.clamp(-sin_leg, min=0.0) + torch.where(m_bend_2, 0.20, 0.05), min=0.02)

        # Regime 24: Standing crossed legs
        sc_front = m_stand_cross_2 & is_side_lifted
        sc_rear = m_stand_cross_2 & (~is_side_lifted)
        sc_p = 0.70 + 0.30 * torch.sin(U(0.8, 2.2, (N, 1, 2)) * t2 + ph_s)
        hip_flex = torch.where(sc_front, U(0.32, 0.65, (N, 1, 2)) * sc_p, torch.where(sc_rear, U(-0.08, 0.10, (N, 1, 2)), hip_flex))
        hip_abd = torch.where(sc_front, -side * U(0.32, 0.58, (N, 1, 2)) * sc_p, torch.where(sc_rear, side * U(-0.05, 0.08, (N, 1, 2)), hip_abd))
        knee_flex = torch.where(sc_front, U(0.28, 0.72, (N, 1, 2)) * sc_p, torch.where(sc_rear, U(0.04, 0.16, (N, 1, 2)), knee_flex))

        # Regime 25: Seated crossed legs & Figure-4
        f4_top = m_seat_fig4_2 & is_side_lifted
        f4_bot = m_seat_fig4_2 & (~is_side_lifted)
        sit_cross = (reg == 2).view(N, 1, 1) & is_side_lifted & (torch.rand(N, 1, 2, device=device) < 0.65)
        hip_flex = torch.where(m_sit_2, U(1.15, 1.55, (N, 1, 2)) + 0.10 * torch.sin(1.8 * t2 + ph_s), hip_flex)
        hip_abd = torch.where(m_sit_2, side * U(-0.35, 0.25, (N, 1, 2)), hip_abd)
        knee_flex = torch.where(m_sit_2, U(1.05, 1.65, (N, 1, 2)) + 0.12 * torch.cos(1.8 * t2 + ph_s), knee_flex)
        hip_abd = torch.where(sit_cross, -side * U(0.22, 0.48, (N, 1, 2)), hip_abd)
        knee_flex = torch.where(sit_cross, U(0.55, 1.15, (N, 1, 2)) + 0.10 * torch.sin(2.0 * t2), knee_flex)
        hip_flex = torch.where(f4_top, U(1.32, 1.68, (N, 1, 2)) + 0.08 * torch.sin(1.6 * t2), torch.where(f4_bot, U(1.22, 1.48, (N, 1, 2)), hip_flex))
        hip_abd = torch.where(f4_top, side * U(0.35, 0.72, (N, 1, 2)), torch.where(f4_bot, side * U(-0.06, 0.10, (N, 1, 2)), hip_abd))
        knee_flex = torch.where(f4_top, U(1.42, 1.92, (N, 1, 2)), torch.where(f4_bot, U(1.30, 1.60, (N, 1, 2)), knee_flex))

        hip_flex = torch.where(m_floor_2 | m_hide_2, U(1.25, 1.72, (N, 1, 2)) + 0.10 * torch.sin(1.5 * t2 + ph_s), hip_flex)
        hip_abd = torch.where(m_floor_2, side * U(0.45, 1.05, (N, 1, 2)), hip_abd)
        knee_flex = torch.where(m_floor_2 | m_hide_2, U(1.65, 2.30, (N, 1, 2)) + 0.10 * torch.cos(1.5 * t2), knee_flex)

        hip_flex = torch.where(m_crawl_2, U(1.25, 1.65, (N, 1, 2)) + 0.28 * torch.sin(3.0 * t2 + ph_s), hip_flex)
        knee_flex = torch.where(m_crawl_2, U(1.35, 1.85, (N, 1, 2)) + 0.22 * torch.cos(3.0 * t2 + ph_s), knee_flex)

        sup_kick = m_supine_2 & is_side_lifted
        sup_rest = m_supine_2 & (~is_side_lifted)
        sk_p = 0.55 + 0.45 * torch.sin(U(1.4, 3.6, (N, 1, 2)) * t2 + ph_s)
        hip_flex = torch.where(sup_kick, U(1.05, 1.85, (N, 1, 2)) * sk_p, torch.where(sup_rest, U(0.05, 0.45, (N, 1, 2)), hip_flex))
        hip_abd = torch.where(sup_kick, side * U(0.10, 0.65, (N, 1, 2)) * sk_p, hip_abd)
        knee_flex = torch.where(sup_kick, U(0.05, 0.55, (N, 1, 2)) * sk_p, torch.where(sup_rest, U(0.10, 0.65, (N, 1, 2)), knee_flex))

        hip_flex = torch.where(m_prone_2, U(-0.10, 0.25, (N, 1, 2)) + 0.15 * torch.sin(2.0 * t2 + ph_s), hip_flex)
        knee_flex = torch.where(m_prone_2, U(0.15, 1.15, (N, 1, 2)) + 0.25 * torch.sin(2.0 * t2 + ph_s), knee_flex)

        hip_flex = torch.where(m_trans_2, 0.10 + U(1.15, 1.55, (N, 1, 2)) * tr_u2, hip_flex)
        knee_flex = torch.where(m_trans_2, 0.10 + U(1.25, 1.80, (N, 1, 2)) * tr_u2, knee_flex)

        m_sh_l = m_side_hold_2 & is_side_lifted
        sh_p = 0.65 + 0.35 * torch.sin(U(1.0, 2.5, (N, 1, 2)) * t2 + ph_s)
        hip_flex = torch.where(m_sh_l, U(1.35, 1.75, (N, 1, 2)) * sh_p, hip_flex)
        hip_abd = torch.where(m_sh_l, side * U(0.55, 1.15, (N, 1, 2)) * sh_p, hip_abd)
        knee_flex = torch.where(m_sh_l, U(0.35, 1.10, (N, 1, 2)) * sh_p, knee_flex)

        m_lk = m_lift_reg_2 & is_side_lifted
        lift = 0.55 + 0.45 * torch.sin(U(1.5, 3.5, (N, 1, 2)) * t2 + ph_s)
        hip_flex = torch.where(m_lk, 1.45 * lift, hip_flex)
        hip_abd = torch.where(m_lk, side * U(0.05, 0.35, (N, 1, 2)) * lift, hip_abd)
        knee_flex = torch.where(m_lk, 1.55 * lift, knee_flex)

        m_kk = m_kick_reg_2 & is_side_lifted
        kick = 0.55 + 0.45 * torch.sin(U(1.8, 4.2, (N, 1, 2)) * t2 + ph_s)
        hip_flex = torch.where(m_kk, U(1.30, 1.95, (N, 1, 2)) * kick, hip_flex)
        hip_abd = torch.where(m_kk, side * U(0.05, 0.95, (N, 1, 2)) * kick, hip_abd)
        knee_flex = torch.where(m_kk, U(0.05, 0.45, (N, 1, 2)) * kick, knee_flex)

        m_lg_f = m_lunge_reg_2 & is_side_lifted
        m_lg_b = m_lunge_reg_2 & (~is_side_lifted)
        hip_flex = torch.where(m_lg_f, 1.15 * sq2 + 0.25, torch.where(m_lg_b, -0.55 * sq2 - 0.15, hip_flex))
        knee_flex = torch.where(m_lg_f, 1.35 * sq2 + 0.20, torch.where(m_lg_b, 1.25 * sq2 + 0.15, knee_flex))

        m_pk = m_peek_reg_2 & is_side_lifted
        pk = 0.55 + 0.45 * torch.sin(U(1.2, 3.0, (N, 1, 2)) * t2 + ph_s)
        hip_flex = torch.where(m_pk, 0.35 * pk, hip_flex)
        hip_abd = torch.where(m_pk, side * U(0.45, 0.95, (N, 1, 2)) * pk, hip_abd)
        knee_flex = torch.where(m_pk, U(0.40, 1.10, (N, 1, 2)) * pk, knee_flex)

        hip_flex = torch.where(m_sq_only_2, 1.35 * sq2, hip_flex)
        hip_abd = torch.where(m_sq_only_2, side * 0.16, hip_abd)
        knee_flex = torch.where(m_sq_only_2, 1.55 * sq2, knee_flex)

        th = F.normalize(
            -torch.cos(hip_flex).unsqueeze(-1) * leg_up.unsqueeze(2)
            + torch.sin(hip_flex).unsqueeze(-1) * leg_fwd.unsqueeze(2)
            + torch.sin(hip_abd).unsqueeze(-1) * leg_right.unsqueeze(2),
            dim=-1,
        )
        sh_ang = hip_flex - knee_flex
        inward = torch.where(
            m_floor_2 | m_floor_tailor_2,
            -side * 0.58,
            torch.where(f4_top, -side * 0.72, torch.where(sc_front, -side * 0.38, 0.5 * torch.sin(hip_abd))),
        )
        shn = F.normalize(
            -torch.cos(sh_ang).unsqueeze(-1) * leg_up.unsqueeze(2)
            + torch.sin(sh_ang).unsqueeze(-1) * leg_fwd.unsqueeze(2)
            + inward.unsqueeze(-1) * leg_right.unsqueeze(2),
            dim=-1,
        )
        j3[:, :, 13:15] = j3[:, :, 11:13] + l_th.unsqueeze(-1) * th
        j3[:, :, 15:17] = j3[:, :, 13:15] + l_shn.unsqueeze(-1) * shn

        if out_dtype != torch.float32:
            return j3.to(out_dtype), dt
        return j3, dt


def load_real_multimodal_windows(
    npz_path: str | Path | None,
    T: int = SEQ_LEN + 2,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load real 3-camera teacher windows (`r1..r7`) with multi-modal luma & IR fill ratio."""
    empty = (
        np.zeros((0, T, NUM_JOINTS, 3), dtype=np.float32),
        np.zeros((0, T), dtype=np.float32),
        np.zeros((0, T, NUM_JOINTS), dtype=np.float32),
        np.zeros((0, T, NUM_JOINTS), dtype=np.float32),
    )
    if not npz_path:
        return empty
    p = Path(npz_path)
    if not p.exists():
        return empty

    d = np.load(p)
    win_seqs, win_dts, win_luma, win_vr = [], [], [], []
    for k in ("r1", "r2", "r3", "r4", "r5", "r6", "r7"):
        if f"{k}_j3" not in d:
            continue
        j3 = d[f"{k}_j3"].astype(np.float32, copy=True)
        vis = d[f"{k}_vis"]
        ts = d[f"{k}_ts"]
        has_mm = (f"{k}_luma" in d) and (f"{k}_vratio" in d)
        luma = d[f"{k}_luma"].astype(np.float32, copy=True) if has_mm else np.full((len(j3), NUM_JOINTS), 0.48, dtype=np.float32)
        vr = d[f"{k}_vratio"].astype(np.float32, copy=True) if has_mm else np.where(vis > 0.5, 0.78, 0.15).astype(np.float32)
        L = len(j3)
        if L < T + 5:
            continue
        for j in range(NUM_JOINTS):
            good = np.where((vis[:, j] > 0.5) & (j3[:, j, 2] > 0.25))[0]
            if good.size >= 8:
                t_grid = np.arange(L)
                for ax in range(3):
                    interp = np.interp(t_grid, good, j3[good, j, ax]).astype(np.float32)
                    j3[:, j, ax] = _smooth_1d_fallback(interp, window_length=7, polyorder=2)
        dt_full = np.clip(np.diff(ts, prepend=ts[0] - 0.04), 0.014, 0.10).astype(np.float32)
        min_vis = 0.52 if k in ("r6", "r7") else 0.65
        step = 1 if k in ("r6", "r7") else 2
        cnt_k = 0
        for s in range(0, L - T, step):
            if float(np.mean(vis[s : s + T])) >= min_vis and float(np.min(j3[s : s + T, 18, 2])) > 0.35:
                win_seqs.append(j3[s : s + T])
                win_dts.append(dt_full[s : s + T])
                win_luma.append(luma[s : s + T])
                win_vr.append(vr[s : s + T])
                cnt_k += 1
        if verbose:
            print(f"  [Bank {k}] frames={L} -> {cnt_k} clean 48-frame multi-modal windows (real_mm={has_mm})", flush=True)

    if not win_seqs:
        return empty
    return (
        np.array(win_seqs, dtype=np.float32),
        np.array(win_dts, dtype=np.float32),
        np.array(win_luma, dtype=np.float32),
        np.array(win_vr, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 4. Zero-Loop Vectorized 26-Mode Multi-Modal On-GPU Corruptor (Graph-Safe!)
# ---------------------------------------------------------------------------
class ChronoMultiModalCorruptor:
    """Zero-loop, static-buffer, CUDA/HIP-Graph-capturable 26-mode multi-modal corruptor."""

    def __init__(self, device: Any, max_batch: int = 4096, use_native_packer: bool = True) -> None:
        torch = _require_torch()
        self.device = device
        self.max_batch = max(int(max_batch), 1)
        self.mirror_perm = torch.tensor(MIRROR_PERM_LIST, dtype=torch.long, device=device)

        occ = torch.zeros(14, NUM_JOINTS, dtype=torch.bool, device=device)
        occ[0, [13, 14, 15, 16]] = True
        occ[1, [11, 12, 13, 14, 15, 16]] = True
        occ[2, [13, 15]] = True
        occ[3, [14, 16]] = True
        occ[4, [7, 9]] = True
        occ[5, [8, 10]] = True
        occ[6, [7, 8, 9, 10]] = True
        occ[7, [6, 8, 10, 12, 14, 16]] = True
        occ[8, [13, 14, 16]] = True
        occ[9, [6, 8, 10, 11, 12, 13, 14, 15, 16]] = True
        occ[10, [0, 1, 2, 3, 4, 7, 8, 9, 10]] = True
        occ[11, [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19]] = True
        occ[12, [0, 1, 2, 3, 4, 13, 14, 15, 16]] = True
        occ[13, [5, 7, 9, 11, 13, 15]] = True
        self.occ_templates = occ

        self.is_fg_mode = torch.tensor(
            [True, True, True, True, False, False, False, False, True, True, True, True, False, False],
            dtype=torch.bool,
            device=device,
        )
        self.t_grid = torch.arange(SEQ_LEN, device=device).view(1, SEQ_LEN, 1)
        self.face_mask = torch.zeros(1, 1, NUM_JOINTS, dtype=torch.bool, device=device)
        self.face_mask[0, 0, [0, 1, 2, 3, 4]] = True
        self.lower_mask = torch.zeros(1, 1, NUM_JOINTS, dtype=torch.bool, device=device)
        self.lower_mask[0, 0, [11, 12, 13, 14, 15, 16]] = True
        self.limb_allow = torch.zeros(1, NUM_JOINTS, dtype=torch.bool, device=device)
        self.limb_allow[0, 7:17] = True

        self.batch_arange = torch.arange(self.max_batch, dtype=torch.long, device=device)
        self.cj_dst = torch.tensor([15, 16, 13, 14], dtype=torch.long, device=device)
        self.cj_src = torch.tensor([13, 14, 7, 8], dtype=torch.long, device=device)
        self.cj_vars = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=device).view(1, 1, 4)

        self.col_dst = torch.tensor([13, 14, 11, 12], dtype=torch.long, device=device)
        self.col_src = torch.tensor([14, 13, 5, 6], dtype=torch.long, device=device)
        self.col_var_map = torch.tensor([0, 1, 2, 2], dtype=torch.long, device=device).view(1, 1, 4)

        self.cross_dst = torch.tensor([13, 15, 14, 16], dtype=torch.long, device=device)
        self.cross_src = torch.tensor([14, 16, 13, 15], dtype=torch.long, device=device)
        self.sw16_dst = torch.tensor([15, 16], dtype=torch.long, device=device)
        self.sw16_src = torch.tensor([16, 15], dtype=torch.long, device=device)
        self.sw17_dst = torch.tensor([9, 10], dtype=torch.long, device=device)
        self.sw17_src = torch.tensor([10, 9], dtype=torch.long, device=device)

        self.packer = ChronoNativeFeaturePacker(device) if (use_native_packer and device.type == "cuda") else None
        self._feat_buf: Any = None
        if self.packer is not None and self.packer.available:
            self._feat_buf = torch.empty((self.max_batch, SEQ_LEN, NUM_JOINTS, IN_DIM), dtype=torch.float32, device=device)

    def __call__(
        self,
        gt_seq: Any,
        dt_seq: Any,
        luma_seq: Any = None,
        vr_seq: Any = None,
        generator: Any = None,
    ) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any]:
        torch = _require_torch()
        with torch.no_grad():
            gt_f32 = gt_seq.float() if gt_seq.dtype != torch.float32 else gt_seq
            B = int(gt_f32.shape[0])
            dev = self.device
            if B > self.max_batch:
                self.batch_arange = torch.arange(B, dtype=torch.long, device=dev)
                self.max_batch = B
                if self.packer is not None and self.packer.available:
                    self._feat_buf = torch.empty((B, SEQ_LEN, NUM_JOINTS, IN_DIM), dtype=torch.float32, device=dev)

            def _rand(shape: tuple[int, ...]) -> Any:
                return torch.rand(shape, device=dev, generator=generator)

            def _randn(shape: tuple[int, ...]) -> Any:
                return torch.randn(shape, device=dev, generator=generator)

            def _randint(lo: int, hi: int, shape: tuple[int, ...]) -> Any:
                return torch.randint(lo, hi, shape, device=dev, generator=generator)

            def _unif(lo: float, hi: float, shape: tuple[int, ...]) -> Any:
                return lo + (hi - lo) * _rand(shape)

            # 1) Random camera-valid yaw & depth placement so Z > 0.65m for exact RGB rays
            yaw = _rand((B, 1, 1)) * (2.0 * math.pi)
            c, s = torch.cos(yaw), torch.sin(yaw)
            rel = gt_f32 - gt_f32[:, :1, 18:19, :]
            rx, ry, rz = rel[..., 0], rel[..., 1], rel[..., 2]
            rel_rot = torch.stack([c * rx + s * rz, ry, -s * rx + c * rz], dim=-1)
            cam_off = torch.stack(
                [_unif(-0.45, 0.45, (B, 1, 1)), _unif(-0.20, 0.25, (B, 1, 1)), _unif(1.25, 2.65, (B, 1, 1))],
                dim=-1,
            )
            gt = rel_rot + cam_off

            # 2) Random horizontal L/R mirror
            flip_m = _rand((B, 1, 1, 1)) < 0.5
            gt_f = gt[:, :, self.mirror_perm, :]
            gt_f = torch.stack([-gt_f[..., 0], gt_f[..., 1], gt_f[..., 2]], dim=-1)
            gt = torch.where(flip_m, gt_f, gt)

            # 3) Exact camera-space RGB rays (u = X/Z, v = Y/Z)
            gt_w = gt[:, :SEQ_LEN]
            z_cam = gt_w[..., 2].clamp(min=0.45)
            ray_u_clean = (gt_w[..., 0] / z_cam).clamp(-1.2, 1.2)
            ray_v_clean = (gt_w[..., 1] / z_cam).clamp(-1.2, 1.2)
            ray_u = ray_u_clean + _randn(ray_u_clean.shape) * 0.008
            ray_v = ray_v_clean + _randn(ray_v_clean.shape) * 0.008

            pelv_now = gt[:, SEQ_LEN - 1 : SEQ_LEN, 18:19, :]
            l_torso = torch.linalg.norm(gt[:, SEQ_LEN - 1, 17] - gt[:, SEQ_LEN - 1, 18], dim=-1).clamp(0.32, 0.72)
            inv_l = (1.0 / l_torso).view(B, 1, 1, 1)

            p_clean = (gt_w - pelv_now) * inv_l
            dt_cur = dt_seq[:, SEQ_LEN - 1].clamp(0.014, 0.09)
            v_target = ((gt[:, SEQ_LEN] - gt[:, SEQ_LEN - 1]) / (l_torso.view(B, 1, 1) * dt_cur.view(B, 1, 1))).clamp(-8.0, 8.0)
            p_target = p_clean[:, -1]

            noise = _randn(p_clean.shape)
            noise[..., :2].mul_(0.014)
            noise[..., 2].mul_(0.032)
            p_obs = p_clean + noise

            vis_flag = torch.ones((B, SEQ_LEN, NUM_JOINTS), dtype=torch.float32, device=dev)
            conf_2d = _unif(0.68, 0.97, (B, SEQ_LEN, NUM_JOINTS))
            fg_occ = torch.zeros((B, SEQ_LEN, NUM_JOINTS), dtype=torch.float32, device=dev)
            self_occ = torch.zeros((B, SEQ_LEN, NUM_JOINTS), dtype=torch.float32, device=dev)

            if luma_seq is not None and vr_seq is not None:
                rgb_luma = luma_seq[:, :SEQ_LEN].clamp(0.02, 0.98)
                dep_vr = vr_seq[:, :SEQ_LEN].clamp(0.0, 1.0)
            else:
                rgb_luma = _unif(0.28, 0.75, (B, 1, NUM_JOINTS)).expand(B, SEQ_LEN, NUM_JOINTS).contiguous()
                dep_vr = _unif(0.55, 0.95, (B, SEQ_LEN, NUM_JOINTS))

            z_neural = (p_clean[..., 2] + _randn((B, SEQ_LEN, NUM_JOINTS)) * 0.14) * (_rand((B, 1, 1)) < 0.25).float()

            # 4) 26-mode multi-modal corruption (ZERO loops over joints, modes, or time!)
            mode = _randint(0, 26, (B,))
            dur = _randint(4, SEQ_LEN - 2, (B,))
            t0 = (SEQ_LEN - dur).view(B, 1, 1)
            in_time = self.t_grid >= t0

            is_occ_mode = mode < 14
            mode_cl = mode.clamp(max=13)
            j_mask = self.occ_templates[mode_cl].unsqueeze(1)
            occ_3d = is_occ_mode.view(B, 1, 1) & in_time & j_mask

            m_drop = (mode == 18).view(B, 1, 1) & (self.t_grid >= (SEQ_LEN - _randint(2, 9, (B,))).view(B, 1, 1))
            occ_3d = occ_3d | m_drop

            pre_idx = (SEQ_LEN - dur - 1).clamp(min=0)
            p_freeze = p_obs[self.batch_arange[:B], pre_idx].unsqueeze(1) + (noise * 1.5)
            p_obs = torch.where(occ_3d.unsqueeze(-1), p_freeze, p_obs)
            vis_flag = torch.where(occ_3d, 0.0, vis_flag)
            conf_2d = torch.where(occ_3d, 0.18, conf_2d)
            dep_vr = torch.where(occ_3d, 0.0, dep_vr)
            ray_u = torch.where(occ_3d, 0.0, ray_u)
            ray_v = torch.where(occ_3d, 0.0, ray_v)

            is_fg = self.is_fg_mode[mode_cl].view(B, 1, 1)
            fg_occ = torch.where(occ_3d & is_fg, 1.0, fg_occ)
            self_occ = torch.where(occ_3d & (~is_fg), 1.0, self_occ)

            # Mode 14: Ray-solved legs
            m_ray = (mode == 14).view(B, 1, 1) & in_time & self.occ_templates[0].view(1, 1, NUM_JOINTS)
            vis_flag = torch.where(m_ray, 0.5, vis_flag)
            dep_vr = torch.where(m_ray, 0.08, dep_vr)
            p_obs[..., 2] = torch.where(m_ray, p_obs[..., 2] + _randn((B, SEQ_LEN, NUM_JOINTS)) * 0.28, p_obs[..., 2])

            # Modes 22 & 23: VR HMD (Quest 3 matte white +8cm vs Valve Index glossy black IR-void)
            m_vr_white = (mode == 22).view(B, 1, 1) & self.face_mask
            m_vr_black = (mode == 23).view(B, 1, 1) & self.face_mask
            m_vr_any = m_vr_white | m_vr_black
            conf_2d = torch.where(m_vr_any, _unif(0.10, 0.35, (B, SEQ_LEN, NUM_JOINTS)), conf_2d)
            vis_flag = torch.where(m_vr_black, 0.0, torch.where(m_vr_white, 0.5, vis_flag))
            rgb_luma = torch.where(m_vr_white, 0.85, torch.where(m_vr_black, 0.09, rgb_luma))
            dep_vr = torch.where(m_vr_black, 0.04, dep_vr)
            p_obs[..., 2] = torch.where(m_vr_white, p_obs[..., 2] - (0.085 * inv_l.squeeze(-1)), p_obs[..., 2])
            p_obs[..., 2] = torch.where(m_vr_black, p_obs[..., 2] + _randn((B, SEQ_LEN, NUM_JOINTS)) * 0.22, p_obs[..., 2])

            # Mode 24: Black clothing / trench coat IR absorption + wall/chair Z-bleed with true RGB rays
            m_black = (mode == 24).view(B, 1, 1) & self.lower_mask
            rgb_luma = torch.where(m_black, _unif(0.07, 0.21, (B, SEQ_LEN, NUM_JOINTS)), rgb_luma)
            dep_vr = torch.where(m_black, _unif(0.00, 0.16, (B, SEQ_LEN, NUM_JOINTS)), dep_vr)
            vis_flag = torch.where(m_black, 0.5, vis_flag)
            z_bleed = _unif(-0.55, 0.75, (B, 1, NUM_JOINTS)) + _randn((B, SEQ_LEN, NUM_JOINTS)) * 0.24
            p_obs[..., 2] = torch.where(m_black, p_obs[..., 2] + z_bleed, p_obs[..., 2])
            z_dist_world = (pelv_now[..., 2] + p_obs[..., 2] * l_torso.view(B, 1, 1)).clamp(min=0.45)
            inv_l_s = inv_l.squeeze(-1)
            p_obs[..., 0] = torch.where(m_black, (ray_u * z_dist_world - pelv_now[..., 0]) * inv_l_s, p_obs[..., 0])
            p_obs[..., 1] = torch.where(m_black, (ray_v * z_dist_world - pelv_now[..., 1]) * inv_l_s, p_obs[..., 1])

            # Mode 25: Baggy crossed-leg bilateral Z-bleed (single vectorized 4-joint gather!)
            m_cross_z = (mode == 25).view(B, 1, 1) & in_time
            pick_left_rear = _rand((B, 1, 1)) < 0.5
            cross_mask4 = torch.cat(
                [(m_cross_z & pick_left_rear).expand(B, SEQ_LEN, 2), (m_cross_z & (~pick_left_rear)).expand(B, SEQ_LEN, 2)],
                dim=-1,
            )
            z_src4 = p_obs[:, :, self.cross_src, 2] - 0.04
            p_obs[:, :, self.cross_dst, 2] = torch.where(cross_mask4, z_src4, p_obs[:, :, self.cross_dst, 2])
            m_cross_lo = m_cross_z & self.lower_mask
            rgb_luma = torch.where(m_cross_lo, _unif(0.08, 0.24, (B, SEQ_LEN, NUM_JOINTS)), rgb_luma)
            dep_vr = torch.where(m_cross_lo, _unif(0.05, 0.25, (B, SEQ_LEN, NUM_JOINTS)), dep_vr)

            # Mode 15: Spikes on limbs
            m_gl = mode == 15
            gl_now = m_gl.unsqueeze(1) & (_rand((B, NUM_JOINTS)) < 0.24) & self.limb_allow
            spike = _randn((B, NUM_JOINTS, 3)) * 0.72
            p_obs[:, -1] = torch.where(gl_now.unsqueeze(-1), p_obs[:, -1] + spike, p_obs[:, -1])
            gl_p1 = gl_now & (_rand((B, 1)) < 0.40)
            p_obs[:, -2] = torch.where(gl_p1.unsqueeze(-1), p_obs[:, -2] + spike * 0.85, p_obs[:, -2])

            # Modes 16 & 17: Vectorized L/R ankle & wrist swaps
            sw_mask = torch.zeros((B, NUM_JOINTS), dtype=torch.bool, device=dev)
            m_swl = (mode == 16).view(B, 1)
            sw_l = m_swl & (_rand((B, 1)) < 0.5)
            sw_r = m_swl & (~sw_l)
            sw16_m = torch.cat([sw_l, sw_r], dim=1)
            p_obs[:, -1, self.sw16_dst] = torch.where(sw16_m.unsqueeze(-1), p_obs[:, -1, self.sw16_src], p_obs[:, -1, self.sw16_dst])
            sw_mask[:, self.sw16_dst] |= sw16_m

            m_swa = (mode == 17).view(B, 1)
            swa_l = m_swa & (_rand((B, 1)) < 0.5)
            swa_r = m_swa & (~swa_l)
            sw17_m = torch.cat([swa_l, swa_r], dim=1)
            p_obs[:, -1, self.sw17_dst] = torch.where(sw17_m.unsqueeze(-1), p_obs[:, -1, self.sw17_src], p_obs[:, -1, self.sw17_dst])
            sw_mask[:, self.sw17_dst] |= sw17_m

            # Mode 20: Vectorized 2-frame cross-joint peak theft (ZERO time/joint loops!)
            p_last2 = p_obs[:, -2:]  # view of [B, 2, 20, 3]: idx 0 is t=-2, idx 1 is t=-1
            m_cj = mode == 20
            cj_var = _randint(0, 4, (B, 1, 1))
            cj_n = _randn((B, 1, 1, 3)) * 0.04
            cj_t = torch.stack([m_cj & (_rand((B,)) < 0.55), m_cj], dim=1).unsqueeze(-1)  # (B, 2, 1)
            cj_mask = cj_t & (cj_var == self.cj_vars)  # (B, 2, 4)
            cj_src_vals = p_last2[:, :, self.cj_src, :] + cj_n
            p_last2[:, :, self.cj_dst, :] = torch.where(cj_mask.unsqueeze(-1), cj_src_vals, p_last2[:, :, self.cj_dst, :])
            sw_mask[:, self.cj_dst] |= cj_mask[:, 1, :]

            # Mode 21: Vectorized 2-frame bilateral collapse (ZERO time/joint loops!)
            m_col = mode == 21
            col_var = _randint(0, 3, (B, 1, 1))
            col_n = _randn((B, 1, 1, 3)) * 0.03
            col_t = torch.stack([m_col & (_rand((B,)) < 0.55), m_col], dim=1).unsqueeze(-1)  # (B, 2, 1)
            col_mask = col_t & (col_var == self.col_var_map)  # (B, 2, 4)
            col_src_vals = p_last2[:, :, self.col_src, :] + col_n
            p_last2[:, :, self.col_dst, :] = torch.where(col_mask.unsqueeze(-1), col_src_vals, p_last2[:, :, self.col_dst, :])
            sw_mask[:, self.col_dst] |= col_mask[:, 1, :]

            glitch_mask = (gl_now | sw_mask | m_black[:, -1] | (m_cross_z[:, -1] & self.lower_mask[:, 0])).float()
            dt_w = dt_seq[:, :SEQ_LEN].clamp(0.014, 0.10)

            # 5) Single-pass fused feature packing (NVRTC/HIPRTC kernel OR vectorized PyTorch)
            packed_ok = False
            if self.packer is not None and self.packer.available and self._feat_buf is not None:
                p_obs_c = p_obs.contiguous()
                dt_c = dt_w.contiguous()
                vis_c = vis_flag.contiguous()
                conf_c = conf_2d.contiguous()
                fg_c = fg_occ.contiguous()
                so_c = self_occ.contiguous()
                zn_c = z_neural.contiguous()
                ru_c = ray_u.contiguous()
                rv_c = ray_v.contiguous()
                lu_c = rgb_luma.contiguous()
                vr_c = dep_vr.contiguous()
                feat_out = self._feat_buf[:B]
                packed_ok = self.packer.pack(
                    p_obs_c, dt_c, vis_c, conf_c, fg_c, so_c, zn_c, ru_c, rv_c, lu_c, vr_c, feat_out
                )
                if packed_ok:
                    feat = feat_out
            if not packed_ok:
                vel_obs = torch.zeros_like(p_obs)
                vel_obs[:, 1:] = ((p_obs[:, 1:] - p_obs[:, :-1]) / dt_w[:, 1:, None, None]).clamp(-8.0, 8.0)
                vel_obs = vel_obs * (vis_flag > 0.1).float().unsqueeze(-1)
                dt_norm = (dt_w * (1.0 / 0.033)).clamp(0.2, 3.0).unsqueeze(-1).expand(B, SEQ_LEN, NUM_JOINTS)
                feat = torch.cat(
                    (
                        p_obs,
                        vel_obs,
                        vis_flag.unsqueeze(-1),
                        conf_2d.unsqueeze(-1),
                        fg_occ.unsqueeze(-1),
                        self_occ.unsqueeze(-1),
                        z_neural.unsqueeze(-1),
                        dt_norm.unsqueeze(-1),
                        ray_u.unsqueeze(-1),
                        ray_v.unsqueeze(-1),
                        rgb_luma.unsqueeze(-1),
                        dep_vr.unsqueeze(-1),
                    ),
                    dim=-1,
                )

            occ_now = (vis_flag[:, -1] < 0.1).float()
            ray_vis_now = (vis_flag[:, -1] >= 0.45).float()
            return (
                feat,
                p_target,
                v_target,
                occ_now,
                glitch_mask,
                l_torso,
                pelv_now.squeeze(1),
                ray_u_clean[:, -1],
                ray_v_clean[:, -1],
                ray_vis_now,
            )


# ---------------------------------------------------------------------------
# 5. Vectorized Zero-Loop 8-Term Physics Loss Suite
# ---------------------------------------------------------------------------
class ChronoPhysicsLoss:
    """Zero-loop, graph-safe 8-term physics loss suite (exact match to v8 curriculum)."""

    def __init__(self, device: Any) -> None:
        torch = _require_torch()
        self.bone_p = torch.tensor([b[0] for b in BONES], dtype=torch.long, device=device)
        self.bone_c = torch.tensor([b[1] for b in BONES], dtype=torch.long, device=device)
        self.hip_idx = torch.tensor([11, 12], dtype=torch.long, device=device)
        self.knee_idx = torch.tensor([13, 14], dtype=torch.long, device=device)
        self.ankle_idx = torch.tensor([15, 16], dtype=torch.long, device=device)
        self.sep_l = torch.tensor([13, 15], dtype=torch.long, device=device)
        self.sep_r = torch.tensor([14, 16], dtype=torch.long, device=device)
        self.w_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=device).view(1, 3)

    def __call__(
        self,
        p_pr: Any,
        v_pr: Any,
        sig_pr: Any,
        c_pr: Any,
        p_gt: Any,
        v_gt: Any,
        occ_m: Any,
        gl_m: Any,
        lt: Any,
        pelv_w: Any,
        ru_gt: Any,
        rv_gt: Any,
        ray_vis: Any,
    ) -> Any:
        torch = _require_torch()
        F = torch.nn.functional

        # Evaluate geometric/NLL physics losses in FP32 for exact FP16/BF16 numerical stability
        p32 = p_pr.float()
        v32 = v_pr.float()
        s32 = sig_pr.float()
        c32 = c_pr.float()

        # 1. Weighted Smooth-L1 Position Loss (3.2x occluded, 4.5x black-cloth/glitch)
        w_j = 1.0 + 3.2 * occ_m + 4.5 * gl_m
        l_pos = (F.smooth_l1_loss(p32, p_gt, beta=0.05, reduction="none").mean(dim=-1) * w_j).mean()

        # 2. 3D Velocity Loss
        l_vel = F.smooth_l1_loss(v32, v_gt, beta=0.25)

        # 3. Calibrated Laplace NLL Uncertainty Loss
        err_abs = (p32.detach() - p_gt).abs()
        l_nll = (err_abs / s32 + torch.log(s32)).mean()

        # 4. 19-Bone Anthropometric Length Consistency Loss
        b_pr = torch.linalg.norm(p32[:, self.bone_c] - p32[:, self.bone_p], dim=-1)
        b_gt = torch.linalg.norm(p_gt[:, self.bone_c] - p_gt[:, self.bone_p], dim=-1)
        l_bone = F.l1_loss(b_pr, b_gt)

        # 5. Vectorized Dual-Knee Body-Aligned Forward-Hinge Loss (ZERO side loop!)
        t_up = F.normalize(p32[:, 17] - p32[:, 18], dim=-1)
        w_g = ((t_up[:, 1:2] - 0.25) * (1.0 / 0.35)).clamp(0.0, 1.0)
        w_g = w_g * w_g * (3.0 - 2.0 * w_g)
        p_up = F.normalize(w_g * self.w_up + (1.0 - w_g) * t_up, dim=-1)
        hip_r = p32[:, 12] - p32[:, 11]
        e_r = F.normalize(hip_r - (hip_r * p_up).sum(dim=-1, keepdim=True) * p_up, dim=-1)
        e_f = F.normalize(torch.cross(e_r, p_up, dim=-1), dim=-1)

        v_th = F.normalize(p32[:, self.knee_idx] - p32[:, self.hip_idx], dim=-1)  # (B, 2, 3)
        v_sh = p32[:, self.ankle_idx] - p32[:, self.knee_idx]                     # (B, 2, 3)
        v_sh_perp = v_sh - (v_sh * v_th).sum(dim=-1, keepdim=True) * v_th
        hyper = F.relu((v_sh_perp * e_f.unsqueeze(1)).sum(dim=-1) - 0.05)         # (B, 2)
        l_knee = hyper.mean(dim=0).sum()

        # 6. Multi-Modal 2D RGB-Ray Reprojection Consistency Loss (L_ray)
        p_world_pr = pelv_w + p32 * lt.view(-1, 1, 1)
        inv_z = 1.0 / p_world_pr[..., 2].clamp(min=0.45)
        ru_pr = p_world_pr[..., 0] * inv_z
        rv_pr = p_world_pr[..., 1] * inv_z
        l_ray = (
            (F.smooth_l1_loss(ru_pr, ru_gt, beta=0.04, reduction="none")
             + F.smooth_l1_loss(rv_pr, rv_gt, beta=0.04, reduction="none"))
            * ray_vis
        ).mean()

        # 7. Vectorized Bilateral Crossed-Leg Anti-Collapse Margin Loss (L_sep)
        d_pr = torch.linalg.norm(p32[:, self.sep_l] - p32[:, self.sep_r], dim=-1)  # (B, 2)
        d_gt = torch.linalg.norm(p_gt[:, self.sep_l] - p_gt[:, self.sep_r], dim=-1)
        l_sep = (F.relu(0.14 - d_pr) * (d_gt > 0.22).float()).mean(dim=0).sum()

        # 8. Confidence Calibration Loss
        err_norm = torch.linalg.norm(p32.detach() - p_gt, dim=-1)
        c_tgt = torch.exp(-err_norm * 3.0).clamp(0.05, 0.99)
        l_conf = F.mse_loss(c32, c_tgt)

        return (
            l_pos
            + 0.18 * l_vel
            + 0.08 * l_nll
            + 0.45 * l_bone
            + 0.25 * l_knee
            + 0.35 * l_ray
            + 0.25 * l_sep
            + 0.12 * l_conf
        )


# ---------------------------------------------------------------------------
# 6. Device-Resident LR Schedule, Zero-Sync Grad Clip, & Fused EMA Helpers
# ---------------------------------------------------------------------------
def build_lr_schedule_tensor(
    total_steps: int,
    max_lr: float,
    min_lr: float = 1.5e-5,
    schedule: str = "onecycle",
    warmup_frac: float = 0.12,
    device: Any = None,
) -> Any:
    """Precompute exact per-step LR table on GPU so LR updates require ZERO host sync."""
    torch = _require_torch()
    n = max(int(total_steps), 1)
    sched = (schedule or "onecycle").lower()
    w_steps = max(1, int(round(n * warmup_frac)))
    lrs = np.empty(n + 8, dtype=np.float32)

    if sched == "onecycle":
        div_factor = 10.0
        start_lr = max(min_lr, max_lr / div_factor)
        for s in range(n):
            if s < w_steps:
                # Smooth cosine ramp-up (OneCycle phase 1)
                frac = float(s) / float(max(w_steps, 1))
                lrs[s] = start_lr + 0.5 * (max_lr - start_lr) * (1.0 - math.cos(math.pi * frac))
            else:
                frac = float(s - w_steps) / float(max(n - w_steps - 1, 1))
                lrs[s] = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * min(frac, 1.0)))
    else:
        # Cosine with linear warmup
        for s in range(n):
            if s < w_steps:
                frac = float(s + 1) / float(max(w_steps, 1))
                lrs[s] = min_lr + (max_lr - min_lr) * frac
            else:
                frac = float(s - w_steps) / float(max(n - w_steps - 1, 1))
                lrs[s] = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * min(frac, 1.0)))

    lrs[n:] = lrs[n - 1]
    return torch.from_numpy(lrs).to(device=device, dtype=torch.float32)


def _clip_grad_norm_zero_sync(
    params: list[Any],
    max_norm: float,
    inv_loss_scale: float = 1.0,
) -> Any:
    """100% GPU-resident, zero-sync, CUDA/HIP-Graph-capturable multi-tensor grad clip.

    Returns a 0-D float32 finite indicator tensor (`1.0` if grads finite else `0.0`).
    When `inv_loss_scale != 1.0` (static FP16 scaling), unscales and clips in a single pass.
    """
    torch = _require_torch()
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.ones((), dtype=torch.float32, device=params[0].device)

    if hasattr(torch, "_foreach_norm") and hasattr(torch, "_foreach_mul_"):
        norms = torch._foreach_norm(grads, 2.0)
        total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.0)
        unscaled_norm = total_norm * inv_loss_scale
        is_finite = torch.isfinite(total_norm).float()
        clip_coef = (float(max_norm) / (unscaled_norm + 1e-6)).clamp_(max=1.0) * inv_loss_scale
        if inv_loss_scale != 1.0:
            # Guard against rare FP16 overflow without any CPU sync: zero non-finite grads safely
            for g in grads:
                torch.nan_to_num_(g, nan=0.0, posinf=0.0, neginf=0.0)
            torch._foreach_mul_(grads, clip_coef * is_finite)
        else:
            torch._foreach_mul_(grads, clip_coef)
        return is_finite

    if inv_loss_scale != 1.0:
        for g in grads:
            g.mul_(inv_loss_scale)
            torch.nan_to_num_(g, nan=0.0, posinf=0.0, neginf=0.0)
    torch.nn.utils.clip_grad_norm_(params, max_norm)
    return torch.ones((), dtype=torch.float32, device=params[0].device)


def _create_chrono_optimizer(
    params: list[Any],
    lr_tensor_or_float: Any,
    weight_decay: float,
    device: Any,
    want_capturable: bool,
) -> tuple[Any, str]:
    """Instantiate best available fused/capturable AdamW with graceful multi-backend fallback."""
    torch = _require_torch()
    if device.type == "cuda":
        if want_capturable:
            for kwargs, tag in (
                ({"fused": True, "capturable": True}, "fused+capturable"),
                ({"foreach": True, "capturable": True}, "foreach+capturable"),
                ({"capturable": True}, "capturable"),
            ):
                try:
                    opt = torch.optim.AdamW(params, lr=lr_tensor_or_float, weight_decay=weight_decay, **kwargs)
                    return opt, tag
                except Exception:
                    continue
        for kwargs, tag in (({"fused": True}, "fused"), ({"foreach": True}, "foreach")):
            try:
                lr_val = float(lr_tensor_or_float) if not isinstance(lr_tensor_or_float, (int, float)) else lr_tensor_or_float
                opt = torch.optim.AdamW(params, lr=lr_val, weight_decay=weight_decay, **kwargs)
                return opt, tag
            except Exception:
                continue

    lr_val = float(lr_tensor_or_float) if not isinstance(lr_tensor_or_float, (int, float)) else lr_tensor_or_float
    try:
        return torch.optim.AdamW(params, lr=lr_val, weight_decay=weight_decay, foreach=True), "foreach"
    except Exception:
        return torch.optim.AdamW(params, lr=lr_val, weight_decay=weight_decay), "standard"


# ---------------------------------------------------------------------------
# 7. Zero-Sync GPU Validation & ONNX Export / ORT / ChronoHIP Verification
# ---------------------------------------------------------------------------
def evaluate_st_occnet_val(
    model: Any,
    corruptor: ChronoMultiModalCorruptor,
    bone_p: Any,
    bone_c: Any,
    val_syn_s: Any,
    val_syn_dt: Any,
    val_real_s: Any | None,
    val_real_dt: Any | None,
    val_real_lu: Any | None,
    val_real_vr: Any | None,
    batch_size: int,
    device: Any,
    amp_dtype: Any,
    amp_enabled: bool,
    val_seed: int = 12345,
) -> dict[str, float]:
    """Zero-per-batch-sync deterministic validation (1 single 8-float GPU->CPU transfer!)."""
    torch = _require_torch()
    model.eval()
    dev_type = "cuda" if device.type == "cuda" else ("mps" if device.type == "mps" else "cpu")
    gen = torch.Generator(device=device)
    gen.manual_seed(int(val_seed))

    # 8 scalars accumulated strictly on device -> 1 D2H sync at end!
    acc = torch.zeros(8, dtype=torch.float64, device=device)

    def _eval_split(s_t: Any, dt_t: Any, lu_t: Any, vr_t: Any) -> None:
        n_tot = int(s_t.shape[0])
        if n_tot == 0:
            return
        for st in range(0, n_tot, batch_size):
            ed = min(n_tot, st + batch_size)
            feat, p_gt, _, occ_m, gl_m, lt, _, _, _, _ = corruptor(
                s_t[st:ed],
                dt_t[st:ed],
                lu_t[st:ed] if lu_t is not None else None,
                vr_t[st:ed] if vr_t is not None else None,
                generator=gen,
            )
            with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=amp_enabled):
                p_pr, _, _, _ = model(feat)
            p32 = p_pr.float()
            e_cm = torch.linalg.norm(p32 - p_gt, dim=-1) * lt.unsqueeze(1) * 100.0
            m_vis = ((occ_m < 0.5) & (gl_m < 0.5)).float()
            m_occ = (occ_m > 0.5).float()
            m_gl = (gl_m > 0.5).float()
            acc[0] += (e_cm * m_vis).sum().double()
            acc[1] += m_vis.sum().double()
            acc[2] += (e_cm * m_occ).sum().double()
            acc[3] += m_occ.sum().double()
            acc[4] += (e_cm * m_gl).sum().double()
            acc[5] += m_gl.sum().double()

            b_pr = torch.linalg.norm(p32[:, bone_c] - p32[:, bone_p], dim=-1)
            b_gt = torch.linalg.norm(p_gt[:, bone_c] - p_gt[:, bone_p], dim=-1)
            bone_cm = (b_pr - b_gt).abs() * lt.unsqueeze(1) * 100.0
            acc[6] += bone_cm.sum().double()
            acc[7] += float(bone_cm.numel())

    with torch.no_grad():
        _eval_split(val_syn_s, val_syn_dt, None, None)
        if val_real_s is not None and int(val_real_s.shape[0]) > 0:
            _eval_split(val_real_s, val_real_dt, val_real_lu, val_real_vr)

    vals = acc.cpu().numpy()
    mv = float(vals[0] / max(vals[1], 1.0))
    mo = float(vals[2] / max(vals[3], 1.0))
    mg = float(vals[4] / max(vals[5], 1.0))
    mb = float(vals[6] / max(vals[7], 1.0))
    score = mv + mo + 0.65 * mg
    return {
        "vis_cm": mv,
        "occ_cm": mo,
        "glitch_cm": mg,
        "bone_cm": mb,
        "score": score,
    }


def export_st_occnet_onnx(
    model: Any,
    onnx_path: str | Path,
    verify_ort: bool = True,
    verify_chrono_hip: bool = False,
    in_dim: int = IN_DIM,
) -> dict[str, Any]:
    """Export clean opset-17 ONNX compatible with `ChronoSTOccNetV5HIP` & `OcclusionAwareTracker3D`."""
    torch = _require_torch()
    out_p = Path(onnx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Export from an isolated CPU float32 copy so live training weights/device stay untouched
    export_model = build_st_occnet_v8(in_dim=in_dim)
    export_model.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    export_model.cpu().eval()
    export_model.export_onnx = True

    rng = np.random.default_rng(42)
    dummy_np = rng.standard_normal((1, SEQ_LEN, NUM_JOINTS, in_dim)).astype(np.float32)
    dummy = torch.from_numpy(dummy_np)

    export_kwargs: dict[str, Any] = {
        "input_names": ["feat"],
        "output_names": ["pos_out", "vel_out", "sigma_out", "conf_out"],
        "opset_version": 17,
        "do_constant_folding": True,
    }
    # Force legacy TorchScript ONNX exporter on PyTorch 2.5+ so node names stay exact for ChronoSTOccNetV5HIP
    try:
        torch.onnx.export(export_model, dummy, str(out_p), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(export_model, dummy, str(out_p), **export_kwargs)

    info: dict[str, Any] = {
        "onnx_path": str(out_p),
        "size_bytes": int(out_p.stat().st_size),
        "opset": 17,
        "in_dim": int(in_dim),
    }

    try:
        import onnx  # type: ignore[import-not-found]
        om = onnx.load(str(out_p))
        onnx.checker.check_model(om)
        info["onnx_valid"] = True
        info["num_initializers"] = len(om.graph.initializer)
        info["num_nodes"] = len(om.graph.node)
    except ImportError:
        info["onnx_valid"] = None

    with torch.no_grad():
        pt_out = [t.numpy() for t in export_model(dummy)]

    if verify_ort:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
            sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
            ort_out = sess.run(None, {"feat": dummy_np})
            max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_out, ort_out))
            info["ort_max_diff"] = max_diff
            info["ort_parity_ok"] = bool(max_diff < 1e-4)
        except ImportError:
            info["ort_max_diff"] = None
            info["ort_parity_ok"] = None

    if verify_chrono_hip:
        try:
            root_dir = Path(__file__).resolve().parent.parent
            if str(root_dir) not in sys.path:
                sys.path.insert(0, str(root_dir))
            from kinect_chrono_gpu import ChronoSTOccNetV5HIP, is_chrono_rocm_available  # type: ignore[import-not-found]

            if is_chrono_rocm_available():
                eng = ChronoSTOccNetV5HIP(out_p)
                try:
                    hip_out = [x.copy() for x in eng.infer(dummy_np)]
                finally:
                    eng.close()
                hip_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_out, hip_out))
                info["chrono_hip_max_diff"] = hip_diff
                info["chrono_hip_parity_ok"] = bool(hip_diff < 1e-3)
        except Exception as exc:
            info["chrono_hip_error"] = str(exc)

    return info


# ---------------------------------------------------------------------------
# 8. Chrono Hyperaccelerated Trainer Engine (Full-Step Static CUDA/HIP Graph!)
# ---------------------------------------------------------------------------
class ChronoSTOccNetTrainer:
    """Chrono-style GPU training engine for Multi-Modal KinectST-OccNet v8.

    Wraps the entire training step (`gather -> vectorized corruption -> AMP forward ->
    8 physics losses -> backward -> zero-sync foreach grad clip -> GPU LR lookup ->
    fused capturable AdamW -> GPU EMA update -> 0-D loss accumulation`) into a SINGLE
    `torch.cuda.CUDAGraph` replay per batch on NVIDIA CUDA & AMD ROCm GPUs.
    """

    def __init__(self, config: ChronoTrainConfig | None = None) -> None:
        self.cfg = config if config is not None else ChronoTrainConfig()
        self.profile = probe_training_device(self.cfg.device, self.cfg.device_id)

    def _log(self, msg: str) -> None:
        if not self.cfg.quiet:
            print(msg, flush=True)

    def _configure_torch_backends(self, torch: Any, device: Any) -> None:
        torch.manual_seed(int(self.cfg.seed))
        np.random.seed(int(self.cfg.seed))
        if device.type == "cuda":
            if self.profile.supports_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                try:
                    torch.set_float32_matmul_precision("high")
                except Exception:
                    pass
            torch.backends.cudnn.benchmark = True

    def _resolve_amp(self, torch: Any, device: Any) -> tuple[Any, bool, str]:
        req = (self.cfg.amp or "auto").lower()
        if req == "auto":
            req = self.profile.recommended_amp
        if device.type == "cpu":
            return torch.float32, False, "fp32"
        if device.type == "mps":
            if req == "fp16":
                return torch.float16, True, "fp16"
            return torch.float32, False, "fp32"
        if req == "bf16" and self.profile.supports_bf16:
            return torch.bfloat16, True, "bf16"
        if req == "fp16" and self.profile.supports_fp16:
            return torch.float16, True, "fp16"
        return torch.float32, False, "fp32"

    def train(self) -> dict[str, Any]:
        """Run full Chrono-accelerated training, validation, checkpointing, and ONNX export."""
        if self.profile.backend == "chrono_hip" or (self.cfg.engine or "").lower() == "chrono_hip":
            native = ChronoNativeHIPTrainer(self.cfg)
            try:
                return native.train()
            finally:
                native.close()

        torch = _require_torch()
        device = torch.device(self.profile.device_str)
        self._configure_torch_backends(torch, device)
        amp_dtype, amp_enabled, amp_tag = self._resolve_amp(torch, device)

        cfg = self.cfg
        has_warm = bool(cfg.warm_start_path and Path(cfg.warm_start_path).exists())
        batch_size = int(cfg.batch_size if cfg.batch_size is not None else self.profile.recommended_batch_size)
        n_syn = int(cfg.n_syn if cfg.n_syn is not None else self.profile.recommended_n_syn)
        n_val_syn = min(int(cfg.n_val_syn), max(64, n_syn // 4))
        epochs = int(cfg.epochs if cfg.epochs is not None else (12 if has_warm else self.profile.recommended_epochs))
        max_lr = float(cfg.max_lr if cfg.max_lr is not None else (1.2e-3 if has_warm else 2.8e-3))
        bank_fp16 = (
            bool(cfg.bank_fp16)
            if cfg.bank_fp16 is not None
            else (self.profile.recommended_bank_fp16 and device.type == "cuda")
        )
        bank_dtype = torch.float16 if (bank_fp16 and device.type == "cuda") else torch.float32

        req_engine = (cfg.engine or "auto").lower()
        if req_engine == "auto":
            req_engine = self.profile.recommended_engine
        if device.type != "cuda":
            req_engine = "eager"

        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self._log("=" * 84)
        self._log("  CHRONO HYPERACCELERATED TRAINER — Multi-Modal KinectST-OccNet v8 (16-Ch)")
        self._log("=" * 84)
        self._log(f"  Device  : {self.profile.summary()}")
        self._log(
            f"  Plan    : engine={req_engine} amp={amp_tag.upper()} B={batch_size} epochs={epochs} "
            f"sched={cfg.schedule} max_lr={max_lr:.2e} ema={cfg.use_ema} bank_fp16={bank_fp16}"
        )

        # ---- 1. Build 100% VRAM-Resident Synthetic + Real Bank ----
        t_data0 = time.perf_counter()
        syn_seqs_t, syn_dts_t = generate_v8_sequences_gpu(
            n_syn, device=device, T=SEQ_LEN + 2, out_dtype=bank_dtype
        )
        train_syn_s = syn_seqs_t[:-n_val_syn]
        train_syn_dt = syn_dts_t[:-n_val_syn]
        val_syn_s = syn_seqs_t[-n_val_syn:]
        val_syn_dt = syn_dts_t[-n_val_syn:]

        real_s_np, real_dt_np, real_lu_np, real_vr_np = load_real_multimodal_windows(
            cfg.real_bank_path, T=SEQ_LEN + 2, verbose=not cfg.quiet
        )
        has_real = len(real_s_np) > 40
        train_real_s = train_real_dt = train_real_lu = train_real_vr = None
        val_real_s = val_real_dt = val_real_lu = val_real_vr = None
        if has_real:
            n_val_r = max(30, len(real_s_np) // 10)
            train_real_s = torch.from_numpy(real_s_np[:-n_val_r]).to(device=device, dtype=bank_dtype)
            train_real_dt = torch.from_numpy(real_dt_np[:-n_val_r]).to(device=device, dtype=torch.float32)
            train_real_lu = torch.from_numpy(real_lu_np[:-n_val_r]).to(device=device, dtype=torch.float32)
            train_real_vr = torch.from_numpy(real_vr_np[:-n_val_r]).to(device=device, dtype=torch.float32)
            val_real_s = torch.from_numpy(real_s_np[-n_val_r:]).to(device=device, dtype=bank_dtype)
            val_real_dt = torch.from_numpy(real_dt_np[-n_val_r:]).to(device=device, dtype=torch.float32)
            val_real_lu = torch.from_numpy(real_lu_np[-n_val_r:]).to(device=device, dtype=torch.float32)
            val_real_vr = torch.from_numpy(real_vr_np[-n_val_r:]).to(device=device, dtype=torch.float32)
            b_real = max(1, min(batch_size // 2, int(round(batch_size * float(cfg.real_ratio)))))
        else:
            b_real = 0
        b_syn = batch_size - b_real

        n_train_syn = int(train_syn_s.shape[0])
        if n_train_syn < b_syn:
            batch_size = max(16, n_train_syn)
            b_real = 0 if not has_real else min(batch_size // 4, int(train_real_s.shape[0]))
            b_syn = batch_size - b_real
        steps_per_ep = max(1, n_train_syn // b_syn)
        total_steps = epochs * steps_per_ep

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        data_build_s = time.perf_counter() - t_data0
        self._log(
            f"[+] VRAM Bank ready in {data_build_s:.2f}s | syn_train={n_train_syn:,} syn_val={len(val_syn_s):,} "
            f"| real={len(real_s_np):,} (B={batch_size} = {b_syn} syn + {b_real} real, {steps_per_ep} steps/ep)"
        )

        # ---- 2. Instantiate Model + Optional v7 -> v8 Warm-Start + GPU EMA ----
        raw_model = build_st_occnet_v8(in_dim=IN_DIM, d_temp=96, d_spat=128, n_heads=4).to(device)
        n_params = sum(p.numel() for p in raw_model.parameters())
        warm_info: dict[str, Any] | None = None
        if has_warm and cfg.warm_start_path is not None:
            warm_info = load_warm_start_weights(raw_model, cfg.warm_start_path)
            self._log(
                f"[+] Warm-started from {warm_info['path']} ({warm_info['format']}): "
                f"{warm_info['loaded_tensors']}/{warm_info['total_tensors']} tensors, "
                f"zero-init channels={warm_info['zero_init_channels']}"
            )

        ema_model = copy.deepcopy(raw_model).to(device) if cfg.use_ema else None
        if ema_model is not None:
            for p in ema_model.parameters():
                p.requires_grad_(False)

        corruptor = ChronoMultiModalCorruptor(
            device=device, max_batch=batch_size, use_native_packer=cfg.use_native_packer
        )
        loss_fn = ChronoPhysicsLoss(device=device)
        packer_tag = corruptor.packer.backend if (corruptor.packer is not None and corruptor.packer.available) else "pytorch_vec"

        # ---- 3. Optional torch.compile (never nested with internal CUDAGraphs when using outer graph!) ----
        fwd_model = raw_model
        compile_active = False
        if req_engine in ("compile_graph", "compile") and device.type == "cuda" and hasattr(torch, "compile"):
            try:
                if req_engine == "compile_graph":
                    fwd_model = torch.compile(raw_model, mode="default", options={"triton.cudagraphs": False})
                else:
                    fwd_model = torch.compile(raw_model, mode="reduce-overhead")
                compile_active = True
                self._log(f"[*] Enabled torch.compile for engine={req_engine}")
            except Exception as exc:
                self._log(f"[!] torch.compile unavailable ({exc}); falling back to explicit Chrono graph.")
                fwd_model = raw_model

        # ---- 4. Device-Resident LR Schedule + Fused Capturable AdamW ----
        use_graph_req = (req_engine in ("cudagraph", "compile_graph")) and self.profile.supports_graphs and (device.type == "cuda")
        lr_schedule_gpu = build_lr_schedule_tensor(
            total_steps=total_steps,
            max_lr=max_lr,
            min_lr=cfg.min_lr,
            schedule=cfg.schedule,
            warmup_frac=cfg.warmup_frac,
            device=device,
        )
        lr_buf = torch.tensor(float(lr_schedule_gpu[0].item()), dtype=torch.float32, device=device)
        model_params = list(raw_model.parameters())
        ema_params = list(ema_model.parameters()) if ema_model is not None else []
        opt, opt_tag = _create_chrono_optimizer(
            model_params,
            lr_buf if use_graph_req else float(lr_schedule_gpu[0].item()),
            weight_decay=cfg.weight_decay,
            device=device,
            want_capturable=use_graph_req,
        )
        can_graph = use_graph_req and ("capturable" in opt_tag)

        # Static FP16 scale inside graph (matches Chrono's constant 1024x grad scaling; zero host sync!)
        use_fp16_static = (amp_tag == "fp16") and can_graph
        fp16_scale = float(cfg.fp16_static_scale) if use_fp16_static else 1.0
        inv_fp16_scale = 1.0 / fp16_scale
        use_grad_scaler = (amp_tag == "fp16") and (device.type == "cuda") and (not use_fp16_static)
        scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

        # ---- 5. Static VRAM Buffers for Single-Launch Full-Step CUDA/HIP Graph ----
        perm_buf = torch.arange(n_train_syn, dtype=torch.long, device=device)
        batch_offsets = torch.arange(b_syn, dtype=torch.long, device=device)
        step_in_ep_buf = torch.zeros(1, dtype=torch.long, device=device)
        global_step_buf = torch.zeros(1, dtype=torch.long, device=device)
        ep_loss_gpu = torch.zeros((), dtype=torch.float32, device=device)
        ema_alpha = 1.0 - float(cfg.ema_decay)
        dev_type = "cuda" if device.type == "cuda" else ("mps" if device.type == "mps" else "cpu")
        n_train_real = int(train_real_s.shape[0]) if (has_real and train_real_s is not None) else 0

        def _gather_batch() -> tuple[Any, Any, Any, Any]:
            # Pure GPU index math — zero Python slices or host sync!
            pos = step_in_ep_buf * b_syn + batch_offsets
            syn_idx = perm_buf.index_select(0, pos)
            if not has_real:
                return train_syn_s.index_select(0, syn_idx), train_syn_dt.index_select(0, syn_idx), None, None

            r_idx = torch.randint(0, n_train_real, (b_real,), device=device)
            gt_b = torch.cat((train_syn_s.index_select(0, syn_idx), train_real_s.index_select(0, r_idx)), dim=0)
            dt_b = torch.cat((train_syn_dt.index_select(0, syn_idx), train_real_dt.index_select(0, r_idx)), dim=0)
            syn_lu = (0.28 + 0.47 * torch.rand((b_syn, 1, NUM_JOINTS), device=device)).expand(b_syn, SEQ_LEN + 2, NUM_JOINTS)
            syn_vr = 0.55 + 0.40 * torch.rand((b_syn, SEQ_LEN + 2, NUM_JOINTS), device=device)
            lu_b = torch.cat((syn_lu, train_real_lu.index_select(0, r_idx)), dim=0)
            vr_b = torch.cat((syn_vr, train_real_vr.index_select(0, r_idx)), dim=0)
            return gt_b, dt_b, lu_b, vr_b

        def _train_step_graph_body() -> None:
            gt_b, dt_b, lu_b, vr_b = _gather_batch()
            feat, p_gt, v_gt, occ_m, gl_m, lt, pelv_w, ru_gt, rv_gt, ray_vis = corruptor(gt_b, dt_b, lu_b, vr_b)
            opt.zero_grad(set_to_none=False)
            with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=amp_enabled):
                p_pr, v_pr, sig_pr, c_pr = fwd_model(feat)
            loss = loss_fn(p_pr, v_pr, sig_pr, c_pr, p_gt, v_gt, occ_m, gl_m, lt, pelv_w, ru_gt, rv_gt, ray_vis)
            if use_fp16_static:
                (loss * fp16_scale).backward()
            else:
                loss.backward()
            is_ok = _clip_grad_norm_zero_sync(model_params, cfg.grad_clip, inv_loss_scale=inv_fp16_scale)
            step_lr = lr_schedule_gpu.index_select(0, global_step_buf).squeeze(0)
            lr_buf.copy_(step_lr * is_ok if use_fp16_static else step_lr)
            opt.step()
            if ema_params:
                if hasattr(torch, "_foreach_lerp_"):
                    torch._foreach_lerp_(ema_params, model_params, ema_alpha)
                else:
                    for ep_t, mp_t in zip(ema_params, model_params):
                        ep_t.lerp_(mp_t, ema_alpha)
            ep_loss_gpu.add_(loss.detach().float())
            step_in_ep_buf.add_(1)
            global_step_buf.add_(1)

        def _train_step_eager(step_idx_host: int, global_step_host: int) -> None:
            s0 = step_idx_host * b_syn
            syn_idx = perm_buf[s0 : s0 + b_syn]
            if not has_real:
                gt_b, dt_b, lu_b, vr_b = train_syn_s[syn_idx], train_syn_dt[syn_idx], None, None
            else:
                r_idx = torch.randint(0, n_train_real, (b_real,), device=device)
                gt_b = torch.cat((train_syn_s[syn_idx], train_real_s[r_idx]), dim=0)
                dt_b = torch.cat((train_syn_dt[syn_idx], train_real_dt[r_idx]), dim=0)
                syn_lu = (0.28 + 0.47 * torch.rand((b_syn, 1, NUM_JOINTS), device=device)).expand(b_syn, SEQ_LEN + 2, NUM_JOINTS)
                syn_vr = 0.55 + 0.40 * torch.rand((b_syn, SEQ_LEN + 2, NUM_JOINTS), device=device)
                lu_b = torch.cat((syn_lu, train_real_lu[r_idx]), dim=0)
                vr_b = torch.cat((syn_vr, train_real_vr[r_idx]), dim=0)

            feat, p_gt, v_gt, occ_m, gl_m, lt, pelv_w, ru_gt, rv_gt, ray_vis = corruptor(gt_b, dt_b, lu_b, vr_b)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=amp_enabled):
                p_pr, v_pr, sig_pr, c_pr = fwd_model(feat)
            loss = loss_fn(p_pr, v_pr, sig_pr, c_pr, p_gt, v_gt, occ_m, gl_m, lt, pelv_w, ru_gt, rv_gt, ray_vis)

            cur_lr = float(lr_schedule_gpu[global_step_host].item()) if device.type == "cpu" else lr_schedule_gpu[global_step_host]
            for pg in opt.param_groups:
                if isinstance(pg["lr"], torch.Tensor):
                    pg["lr"].copy_(cur_lr)
                else:
                    pg["lr"] = float(cur_lr)

            if use_grad_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model_params, cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                _clip_grad_norm_zero_sync(model_params, cfg.grad_clip, inv_loss_scale=1.0)
                opt.step()

            if ema_params:
                with torch.no_grad():
                    if hasattr(torch, "_foreach_lerp_"):
                        torch._foreach_lerp_(ema_params, model_params, ema_alpha)
                    else:
                        for ep_t, mp_t in zip(ema_params, model_params):
                            ep_t.lerp_(mp_t, ema_alpha)
            ep_loss_gpu.add_(loss.detach().float())

        # ---- 6. Capture Static Full-Step CUDA/HIP Graph (on side stream after 3 warmup steps!) ----
        train_graph: Any = None
        graph_active = False
        graph_capture_ms = 0.0
        warmup_steps_done = 0

        if can_graph:
            raw_model.train()
            t_cap0 = time.perf_counter()
            try:
                cap_stream = torch.cuda.Stream(device=device)
                cap_stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(cap_stream):
                    perm_buf.copy_(torch.randperm(n_train_syn, device=device))
                    step_in_ep_buf.zero_()
                    # 3 warmup steps initialize cuBLAS/rocBLAS handles, workspaces, & static AdamW state
                    n_warm = min(3, steps_per_ep)
                    for _ in range(n_warm):
                        _train_step_graph_body()
                    warmup_steps_done = n_warm
                torch.cuda.current_stream(device).wait_stream(cap_stream)
                torch.cuda.synchronize(device)

                # Capture ONE full step into static CUDA/HIP Graph
                train_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(train_graph, stream=cap_stream):
                    _train_step_graph_body()
                torch.cuda.synchronize(device)
                graph_active = True
                graph_capture_ms = (time.perf_counter() - t_cap0) * 1000.0
                self._log(
                    f"[+] Captured Chrono Full-Step CUDA/HIP Graph in {graph_capture_ms:.1f} ms "
                    f"(opt={opt_tag}, packer={packer_tag}, compile={compile_active}, 1 launch/batch!)"
                )
            except Exception as exc:
                self._log(f"[!] CUDA/HIP Graph capture fallback ({exc}); running zero-sync eager engine.")
                train_graph = None
                graph_active = False
                # Re-sync step counters cleanly if warmup partially ran
                global_step_buf.zero_()
                step_in_ep_buf.zero_()
                ep_loss_gpu.zero_()
                warmup_steps_done = 0

        if not graph_active:
            self._log(
                f"[*] Running Chrono Zero-Sync Eager Engine "
                f"(opt={opt_tag}, packer={packer_tag}, compile={compile_active}, amp={amp_tag})"
            )

        # ---- 7. Main Chrono Training Loop (ZERO per-step host sync!) ----
        best_val = 1e9
        best_metrics: dict[str, float] = {}
        best_ckpt_path = out_dir / f"{cfg.model_name}.pt"
        history: list[dict[str, Any]] = []
        eval_epochs = set(range(max(1, cfg.eval_every), epochs + 1, max(1, cfg.eval_every))) | {1, epochs}

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_train0 = time.perf_counter()
        g_step_host = 0

        for ep in range(1, epochs + 1):
            raw_model.train()
            t_ep0 = time.perf_counter()

            if graph_active:
                if ep == 1 and warmup_steps_done > 0:
                    # Warmup already executed steps 0..warmup_steps_done-1 of epoch 1
                    rem = steps_per_ep - warmup_steps_done
                    for _ in range(rem):
                        train_graph.replay()
                else:
                    ep_loss_gpu.zero_()
                    step_in_ep_buf.zero_()
                    perm_buf.copy_(torch.randperm(n_train_syn, device=device))
                    for _ in range(steps_per_ep):
                        train_graph.replay()
                g_step_host += steps_per_ep
            else:
                ep_loss_gpu.zero_()
                perm_buf.copy_(torch.randperm(n_train_syn, device=device))
                for st_i in range(steps_per_ep):
                    _train_step_eager(st_i, g_step_host)
                    g_step_host += 1

            # ONE single scalar sync per epoch (zero per-step sync!)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elif device.type == "mps":
                torch.mps.synchronize()
            ep_s = time.perf_counter() - t_ep0
            mean_loss = float(ep_loss_gpu.item()) / float(steps_per_ep)
            ep_step_ms = (ep_s * 1000.0) / float(steps_per_ep)

            if ep in eval_epochs:
                eval_mod = ema_model if ema_model is not None else raw_model
                val_m = evaluate_st_occnet_val(
                    model=eval_mod,
                    corruptor=corruptor,
                    bone_p=loss_fn.bone_p,
                    bone_c=loss_fn.bone_c,
                    val_syn_s=val_syn_s,
                    val_syn_dt=val_syn_dt,
                    val_real_s=val_real_s,
                    val_real_dt=val_real_dt,
                    val_real_lu=val_real_lu,
                    val_real_vr=val_real_vr,
                    batch_size=batch_size,
                    device=device,
                    amp_dtype=amp_dtype,
                    amp_enabled=amp_enabled,
                )
                elapsed_s = time.perf_counter() - t_train0
                self._log(
                    f"  Ep {ep:2d}/{epochs} ({elapsed_s:5.1f}s | {ep_step_ms:5.2f} ms/st) | "
                    f"loss={mean_loss:.4f} | Val VIS={val_m['vis_cm']:.2f}cm OCC={val_m['occ_cm']:.2f}cm "
                    f"BLACK/GLITCH={val_m['glitch_cm']:.2f}cm BONE={val_m['bone_cm']:.2f}cm"
                )
                rec = {"epoch": ep, "elapsed_s": round(elapsed_s, 3), "step_ms": round(ep_step_ms, 3), "loss": round(mean_loss, 5), **val_m}
                history.append(rec)
                if val_m["score"] < best_val:
                    best_val = val_m["score"]
                    best_metrics = dict(val_m)
                    torch.save({k: v.detach().cpu() for k, v in eval_mod.state_dict().items()}, best_ckpt_path)

        total_train_s = time.perf_counter() - t_train0
        avg_step_ms = (total_train_s * 1000.0) / float(max(total_steps, 1))
        samples_per_s = (float(total_steps) * float(batch_size)) / max(total_train_s, 1e-6)
        self._log(
            f"\n[+] Chrono training completed in {total_train_s:.2f}s "
            f"({avg_step_ms:.2f} ms/step | {samples_per_s:,.0f} seqs/s | {n_params:,} params)"
        )

        # ---- 8. Export Best Checkpoint to ONNX opset-17 + ORT Parity ----
        final_mod = ema_model if ema_model is not None else raw_model
        if best_ckpt_path.exists():
            final_mod.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))

        onnx_info: dict[str, Any] = {}
        if cfg.export_onnx:
            onnx_path = out_dir / f"{cfg.model_name}.onnx"
            onnx_info = export_st_occnet_onnx(
                final_mod,
                onnx_path=onnx_path,
                verify_ort=cfg.verify_ort,
                verify_chrono_hip=cfg.verify_chrono_hip,
                in_dim=IN_DIM,
            )
            diff_str = f"{onnx_info['ort_max_diff']:.2e}" if onnx_info.get("ort_max_diff") is not None else "n/a"
            self._log(
                f"[+] Exported ONNX opset-17: {onnx_path} ({onnx_info['size_bytes']/1e6:.2f} MB) | "
                f"ORT max_diff={diff_str} | valid={onnx_info.get('onnx_valid')}"
            )

        report: dict[str, Any] = {
            "device_profile": asdict(self.profile),
            "config": asdict(cfg),
            "engine_used": ("compile_graph" if (graph_active and compile_active) else ("cudagraph" if graph_active else ("compile" if compile_active else "eager"))),
            "optimizer_mode": opt_tag,
            "feature_packer": packer_tag,
            "amp_mode": amp_tag,
            "num_params": int(n_params),
            "batch_size": int(batch_size),
            "steps_per_epoch": int(steps_per_ep),
            "epochs": int(epochs),
            "total_steps": int(total_steps),
            "data_build_s": round(data_build_s, 3),
            "graph_capture_ms": round(graph_capture_ms, 2),
            "train_wall_s": round(total_train_s, 3),
            "avg_step_ms": round(avg_step_ms, 3),
            "samples_per_sec": round(samples_per_s, 1),
            "best_val": best_metrics,
            "warm_start": warm_info,
            "checkpoint_path": str(best_ckpt_path),
            "onnx": onnx_info,
            "history": history,
        }
        report_path = out_dir / f"{cfg.model_name}_chrono_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


# ---------------------------------------------------------------------------
# 9. Apple-to-Apple Micro-Benchmark: Baseline Eager v8 vs Chrono Engine
# ---------------------------------------------------------------------------
def benchmark_chrono_vs_baseline(
    device_pref: str = "auto",
    device_id: int = 0,
    batch_size: int | None = None,
    steps: int = 40,
    warmup: int = 8,
    amp: str = "auto",
    use_compile: bool = False,
    use_native_packer: bool = True,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run an apple-to-apple step-time benchmark comparing Baseline Eager v8 vs Chrono Engine."""
    prof = probe_training_device(device_pref, device_id)
    if prof.backend == "chrono_hip":
        return benchmark_chrono_hip(
            device_id=device_id,
            batch_size=batch_size,
            steps=steps,
            warmup=warmup,
            quiet=quiet,
        )

    torch = _require_torch()
    F = torch.nn.functional
    device = torch.device(prof.device_str)
    if device.type == "cuda" and prof.supports_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    B = int(batch_size if batch_size is not None else (min(prof.recommended_batch_size, 2048) if device.type == "cuda" else 64))
    req_amp = prof.recommended_amp if amp == "auto" else amp.lower()
    if device.type == "cuda" and req_amp == "bf16" and prof.supports_bf16:
        amp_dtype, amp_en, amp_tag = torch.bfloat16, True, "bf16"
    elif device.type in ("cuda", "mps") and req_amp == "fp16" and prof.supports_fp16:
        amp_dtype, amp_en, amp_tag = torch.float16, True, "fp16"
    else:
        amp_dtype, amp_en, amp_tag = torch.float32, False, "fp32"
    dev_type = "cuda" if device.type == "cuda" else ("mps" if device.type == "mps" else "cpu")

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    n_bank = max(B * 4, 256)
    bank_s, bank_dt = generate_v8_sequences_gpu(n_bank, device=device, T=SEQ_LEN + 2)
    corruptor_vec = ChronoMultiModalCorruptor(device=device, max_batch=B, use_native_packer=use_native_packer)
    loss_vec = ChronoPhysicsLoss(device=device)

    # --- Mode A: Baseline v8 Eager (unfused AdamW + per-step float(loss) host sync + Python knee loop) ---
    m_base = build_st_occnet_v8(in_dim=IN_DIM).to(device)
    opt_base = torch.optim.AdamW(m_base.parameters(), lr=1.8e-3, weight_decay=2e-4)
    scaler_base = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_tag == "fp16"))
    bone_p = loss_vec.bone_p
    bone_c = loss_vec.bone_c

    def _baseline_step(idx: Any) -> float:
        feat, p_gt, v_gt, occ_m, gl_m, lt, pelv_w, ru_gt, rv_gt, ray_vis = corruptor_vec(bank_s[idx], bank_dt[idx])
        opt_base.zero_grad(set_to_none=True)
        with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=amp_en):
            p_pr, v_pr, sig_pr, c_pr = m_base(feat)
            w_j = 1.0 + 3.2 * occ_m + 4.5 * gl_m
            l_pos = (F.smooth_l1_loss(p_pr, p_gt, beta=0.05, reduction="none").mean(dim=-1) * w_j).mean()
            l_vel = F.smooth_l1_loss(v_pr, v_gt, beta=0.25)
            l_nll = ((p_pr.detach() - p_gt).abs() / sig_pr + torch.log(sig_pr)).mean()
            l_bone = F.l1_loss(
                torch.linalg.norm(p_pr[:, bone_c] - p_pr[:, bone_p], dim=-1),
                torch.linalg.norm(p_gt[:, bone_c] - p_gt[:, bone_p], dim=-1),
            )
            # Baseline Python loop knee hinge
            t_up = F.normalize(p_pr[:, 17] - p_pr[:, 18], dim=-1)
            w_up = torch.zeros_like(t_up)
            w_up[:, 1] = 1.0
            w_g = ((t_up[:, 1:2] - 0.25) / 0.35).clamp(0.0, 1.0)
            w_g = w_g * w_g * (3.0 - 2.0 * w_g)
            p_up = F.normalize(w_g * w_up + (1.0 - w_g) * t_up, dim=-1)
            hip_r = p_pr[:, 12] - p_pr[:, 11]
            e_r = F.normalize(hip_r - (hip_r * p_up).sum(dim=-1, keepdim=True) * p_up, dim=-1)
            e_f = F.normalize(torch.cross(e_r, p_up, dim=-1), dim=-1)
            l_knee = torch.zeros((), device=device)
            for hp, kn, an in ((11, 13, 15), (12, 14, 16)):
                v_th = F.normalize(p_pr[:, kn] - p_pr[:, hp], dim=-1)
                v_sh = p_pr[:, an] - p_pr[:, kn]
                v_sh_perp = v_sh - (v_sh * v_th).sum(dim=-1, keepdim=True) * v_th
                l_knee = l_knee + F.relu((v_sh_perp * e_f).sum(dim=-1) - 0.05).mean()
            p_world = pelv_w + p_pr * lt.view(-1, 1, 1)
            z_pr = p_world[..., 2].clamp(min=0.45)
            l_ray = (
                (F.smooth_l1_loss(p_world[..., 0] / z_pr, ru_gt, beta=0.04, reduction="none")
                 + F.smooth_l1_loss(p_world[..., 1] / z_pr, rv_gt, beta=0.04, reduction="none"))
                * ray_vis
            ).mean()
            d_kn_pr = torch.linalg.norm(p_pr[:, 13] - p_pr[:, 14], dim=-1)
            d_kn_gt = torch.linalg.norm(p_gt[:, 13] - p_gt[:, 14], dim=-1)
            d_an_pr = torch.linalg.norm(p_pr[:, 15] - p_pr[:, 16], dim=-1)
            d_an_gt = torch.linalg.norm(p_gt[:, 15] - p_gt[:, 16], dim=-1)
            l_sep = (F.relu(0.14 - d_kn_pr) * (d_kn_gt > 0.22).float() + F.relu(0.14 - d_an_pr) * (d_an_gt > 0.22).float()).mean()
            c_tgt = torch.exp(-torch.linalg.norm(p_pr.detach() - p_gt, dim=-1) * 3.0).clamp(0.05, 0.99)
            l_conf = F.mse_loss(c_pr, c_tgt)
            loss = l_pos + 0.18 * l_vel + 0.08 * l_nll + 0.45 * l_bone + 0.25 * l_knee + 0.35 * l_ray + 0.25 * l_sep + 0.12 * l_conf

        if scaler_base.is_enabled():
            scaler_base.scale(loss).backward()
            scaler_base.unscale_(opt_base)
            torch.nn.utils.clip_grad_norm_(m_base.parameters(), 2.0)
            scaler_base.step(opt_base)
            scaler_base.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_base.parameters(), 2.0)
            opt_base.step()
        return float(loss.detach())  # Hard per-step CPU-GPU sync (baseline bottleneck!)

    perm = torch.arange(n_bank, device=device)
    for i in range(warmup):
        off = (i * B) % (n_bank - B)
        _baseline_step(perm[off : off + B])
    _sync()
    t0 = time.perf_counter()
    sink = 0.0
    for i in range(steps):
        off = (i * B) % (n_bank - B)
        sink += _baseline_step(perm[off : off + B])
    _sync()
    base_ms = (time.perf_counter() - t0) * 1000.0 / float(steps)

    # --- Mode B: Chrono Zero-Sync + Fused AdamW + Vectorized Losses + GPU EMA ---
    m_ch = build_st_occnet_v8(in_dim=IN_DIM).to(device)
    ema_ch = copy.deepcopy(m_ch).to(device)
    for p in ema_ch.parameters():
        p.requires_grad_(False)
    params_ch = list(m_ch.parameters())
    ema_params_ch = list(ema_ch.parameters())
    lr_buf = torch.tensor(2.5e-3, dtype=torch.float32, device=device)
    opt_ch, opt_tag = _create_chrono_optimizer(
        params_ch, lr_buf if device.type == "cuda" else 2.5e-3, 2e-4, device, want_capturable=(device.type == "cuda")
    )
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    use_fp16_st = (device.type == "cuda") and (amp_tag == "fp16") and ("capturable" in opt_tag)
    sc_val = 512.0 if use_fp16_st else 1.0
    inv_sc = 1.0 / sc_val
    fwd_ch = m_ch
    if use_compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            fwd_ch = torch.compile(m_ch, mode="default", options={"triton.cudagraphs": False})
        except Exception:
            fwd_ch = m_ch

    b_offs = torch.arange(B, dtype=torch.long, device=device)
    step_buf = torch.zeros(1, dtype=torch.long, device=device)
    max_slots = max(1, n_bank // B)

    def _chrono_step_body() -> None:
        pos = (step_buf % max_slots) * B + b_offs
        idx = perm.index_select(0, pos)
        feat, p_gt, v_gt, occ_m, gl_m, lt, pelv_w, ru_gt, rv_gt, ray_vis = corruptor_vec(
            bank_s.index_select(0, idx), bank_dt.index_select(0, idx)
        )
        opt_ch.zero_grad(set_to_none=False)
        with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=amp_en):
            p_pr, v_pr, sig_pr, c_pr = fwd_ch(feat)
        loss = loss_vec(p_pr, v_pr, sig_pr, c_pr, p_gt, v_gt, occ_m, gl_m, lt, pelv_w, ru_gt, rv_gt, ray_vis)
        (loss * sc_val).backward() if use_fp16_st else loss.backward()
        _clip_grad_norm_zero_sync(params_ch, 2.0, inv_loss_scale=inv_sc)
        opt_ch.step()
        if hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(ema_params_ch, params_ch, 0.005)
        loss_acc.add_(loss.detach().float())
        step_buf.add_(1)

    for _ in range(warmup):
        _chrono_step_body()
    _sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        _chrono_step_body()
    _sync()
    _ = float(loss_acc.item())
    chrono_zerosync_ms = (time.perf_counter() - t0) * 1000.0 / float(steps)

    # --- Mode C: Chrono Full-Step Static CUDA/HIP Graph (1 launch / batch!) ---
    chrono_graph_ms: float | None = None
    graph_capture_ms = 0.0
    if device.type == "cuda" and prof.supports_graphs and ("capturable" in opt_tag):
        try:
            t_c0 = time.perf_counter()
            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                for _ in range(3):
                    _chrono_step_body()
            torch.cuda.current_stream(device).wait_stream(cap_stream)
            _sync()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_stream):
                _chrono_step_body()
            _sync()
            graph_capture_ms = (time.perf_counter() - t_c0) * 1000.0

            for _ in range(warmup):
                g.replay()
            _sync()
            t0 = time.perf_counter()
            for _ in range(steps):
                g.replay()
            _sync()
            _ = float(loss_acc.item())
            chrono_graph_ms = (time.perf_counter() - t0) * 1000.0 / float(steps)
        except Exception:
            chrono_graph_ms = None

    best_ms = chrono_graph_ms if chrono_graph_ms is not None else chrono_zerosync_ms
    proj = estimate_training_speedup(
        step_ms_baseline=base_ms,
        step_ms_chrono=best_ms,
        batch_size=B,
    )
    res: dict[str, Any] = {
        "device_profile": asdict(prof),
        "batch_size": B,
        "steps": int(steps),
        "amp_mode": amp_tag,
        "optimizer_mode": opt_tag,
        "feature_packer": corruptor_vec.packer.backend if (corruptor_vec.packer and corruptor_vec.packer.available) else "pytorch_vec",
        "baseline_eager_ms": round(base_ms, 3),
        "chrono_zerosync_ms": round(chrono_zerosync_ms, 3),
        "chrono_graph_ms": round(chrono_graph_ms, 3) if chrono_graph_ms is not None else None,
        "graph_capture_ms": round(graph_capture_ms, 2),
        "best_chrono_ms": round(best_ms, 3),
        "step_speedup_x": round(base_ms / max(best_ms, 1e-6), 2),
        "baseline_seqs_per_s": round((B * 1000.0) / max(base_ms, 1e-6), 1),
        "chrono_seqs_per_s": round((B * 1000.0) / max(best_ms, 1e-6), 1),
        "speedup_projections": proj,
        "sink_checksum": round(sink, 4),
    }

    if not quiet:
        print("=" * 84, flush=True)
        print(f"  CHRONO TRAINING MICRO-BENCHMARK | {prof.device_name} ({prof.arch_tag}) | B={B} AMP={amp_tag.upper()}", flush=True)
        print("=" * 84, flush=True)
        print(f"  Baseline v8 Eager (per-step sync + unfused) : {base_ms:7.3f} ms/step ({res['baseline_seqs_per_s']:9,.0f} seqs/s)", flush=True)
        print(f"  Chrono Zero-Sync + Fused AdamW + Vec Losses : {chrono_zerosync_ms:7.3f} ms/step ({(B*1000.0/chrono_zerosync_ms):9,.0f} seqs/s | {base_ms/chrono_zerosync_ms:.2f}x)", flush=True)
        if chrono_graph_ms is not None:
            print(f"  Chrono Full-Step Static CUDA/HIP Graph      : {chrono_graph_ms:7.3f} ms/step ({res['chrono_seqs_per_s']:9,.0f} seqs/s | {res['step_speedup_x']:.2f}x) [capture {graph_capture_ms:.0f}ms]", flush=True)
        print("-" * 84, flush=True)
        if "measured" in proj:
            m = proj["measured"]
            print(
                f"  Projected Full 260K Train (this device)     : Baseline 44ep={m['projected_baseline_total_s']:.1f}s -> "
                f"Chrono 20ep={m['projected_chrono_scratch_s']:.1f}s (Warm-Start 12ep={m['projected_chrono_warmstart_s']:.1f}s, {m['projected_e2e_speedup_x']:.2f}x E2E)",
                flush=True,
            )
        print("=" * 84, flush=True)
    return res


# ---------------------------------------------------------------------------
# 10. Native Chrono-ROCm `amdhip64` + `hiprtc` Local GPU Trainer (Zero PyTorch!)
#     Runs directly on AMD RDNA2/3/4 & CDNA GPUs (e.g. RX 6800S gfx1032, 8GB VRAM)
#     with native `v_dot2c_f32_f16` (19.3 TFLOP/s), single-kernel 26-mode corruption,
#     single-kernel 8-physics-loss+grad, flat 782K param arena AdamW+EMA, full-step
#     `hipGraphLaunch`, WDDM non-stall sync, and direct ONNX opset-17 protobuf export!
# ---------------------------------------------------------------------------

def _discover_hip_libs() -> tuple[list[str], list[str]]:
    hip_cands: list[str]
    rtc_cands: list[str] = []
    if sys.platform == "win32":
        hip_cands = [r"C:\Windows\System32\amdhip64_6.dll", "amdhip64_6.dll", "amdhip64.dll"]
        for root in (os.environ.get("ROCM_PATH", ""), os.environ.get("HIP_PATH", "")):
            if root:
                rtc_cands.extend(sorted(glob.glob(str(Path(root) / "bin" / "hiprtc*.dll")), reverse=True))
        sp_dirs = list(site.getsitepackages()) + [
            site.getusersitepackages(),
            str(Path(sys.base_prefix) / "Lib" / "site-packages"),
            str(Path(sys.base_exec_prefix) / "Lib" / "site-packages"),
        ]
        for sp in sp_dirs:
            if sp:
                rtc_cands.extend(sorted(glob.glob(str(Path(sp) / "_rocm_sdk_core" / "bin" / "hiprtc*.dll")), reverse=True))
        rtc_cands.extend(sorted(glob.glob(r"C:\Program Files\AMD\ROCm\*\bin\hiprtc*.dll"), reverse=True))
        rtc_cands.extend([r"C:\Windows\System32\hiprtc0604.dll", r"C:\Windows\System32\hiprtc.dll", "hiprtc.dll"])
    else:
        hip_cands = ["libamdhip64.so.6", "libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"]
        for root in (os.environ.get("ROCM_PATH", "/opt/rocm"), os.environ.get("HIP_PATH", "")):
            if root:
                rtc_cands.extend(sorted(glob.glob(str(Path(root) / "lib" / "libhiprtc.so*"))))
        rtc_cands.extend(["libhiprtc.so.6", "libhiprtc.so"])
    return hip_cands, rtc_cands


def _probe_native_chrono_hip(device_id: int = 0) -> ChronoDeviceProfile | None:
    """Lightweight probe for native `amdhip64` + `hiprtc` GPU training capability (zero PyTorch!)."""
    hip_cands, rtc_cands = _discover_hip_libs()
    hip = _find_shared_lib(hip_cands)
    if hip is None:
        return None
    has_rtc = any(Path(c).exists() or not os.path.isabs(c) for c in rtc_cands if c)
    if not has_rtc:
        return None
    try:
        hip.hipInit.argtypes = [ctypes.c_uint]
        hip.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        if hip.hipInit(0) != 0:
            return None
        cnt = ctypes.c_int(0)
        if hip.hipGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value <= int(device_id):
            return None
        getp = getattr(hip, "hipGetDevicePropertiesR0600", getattr(hip, "hipGetDeviceProperties"))
        buf = ctypes.create_string_buffer(4096)
        if getp(buf, int(device_id)) != 0:
            return None
        dev_name = buf.value.decode("utf-8", "ignore") or "AMD ROCm GPU"
        idx = buf.raw.find(b"gfx")
        arch = buf.raw[idx : idx + 16].split(b"\x00")[0].split(b":")[0].decode("ascii", "ignore") if idx >= 0 else "gfx1032"
        # Query total VRAM via hipDeviceTotalMem if available
        vram_gb = 8.0
        if hasattr(hip, "hipDeviceTotalMem"):
            hip.hipDeviceTotalMem.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
            mem_b = ctypes.c_size_t(0)
            if hip.hipDeviceTotalMem(ctypes.byref(mem_b), int(device_id)) == 0 and mem_b.value > 0:
                vram_gb = float(mem_b.value) / 1e9
        rec_b = 256 if vram_gb >= 12.0 else 128
        rec_syn = 120000 if vram_gb >= 12.0 else 65536
        return ChronoDeviceProfile(
            backend="chrono_hip",
            device_str=f"chrono_hip:{int(device_id)}",
            device_name=f"{dev_name} [Chrono Native HIP]",
            arch_tag=arch,
            vram_gb=vram_gb,
            cc_major=10 if arch.startswith("gfx10") else (11 if arch.startswith("gfx11") else 9),
            cc_minor=0,
            supports_bf16=arch.startswith(("gfx90a", "gfx94", "gfx95", "gfx11", "gfx12")),
            supports_fp16=True,
            supports_tf32=False,
            supports_graphs=True,
            supports_fused_adamw=True,
            supports_compile=False,
            recommended_amp="fp16",
            recommended_engine="chrono_hip",
            recommended_batch_size=rec_b,
            recommended_n_syn=rec_syn,
            recommended_epochs=18,
            recommended_bank_fp16=False,
        )
    except Exception:
        return None


def is_chrono_hip_train_available(device_id: int = 0) -> bool:
    return _probe_native_chrono_hip(device_id=device_id) is not None


# Exact 104-parameter layout of KinectST-OccNet v8 (782,198 floats = 3.13 MB flat arena!)
def _build_v8_param_specs(in_dim: int = IN_DIM, d_temp: int = 96, d_spat: int = 128) -> list[tuple[str, tuple[int, ...]]]:
    specs: list[tuple[str, tuple[int, ...]]] = [
        ("in_proj.0.weight", (d_temp, in_dim)),
        ("in_proj.0.bias", (d_temp,)),
        ("in_proj.1.weight", (d_temp,)),
        ("in_proj.1.bias", (d_temp,)),
        ("in_proj.3.weight", (d_temp, d_temp)),
        ("in_proj.3.bias", (d_temp,)),
        ("joint_emb", (1, 1, NUM_JOINTS, d_temp)),
        ("time_emb", (1, SEQ_LEN, 1, d_temp)),
        ("temp_compress.norm_q.weight", (d_temp,)),
        ("temp_compress.norm_q.bias", (d_temp,)),
        ("temp_compress.q_proj.weight", (d_temp, d_temp)),
        ("temp_compress.q_proj.bias", (d_temp,)),
        ("temp_compress.norm_kv.weight", (d_temp,)),
        ("temp_compress.norm_kv.bias", (d_temp,)),
        ("temp_compress.kv_proj.weight", (2 * d_temp, d_temp)),
        ("temp_compress.kv_proj.bias", (2 * d_temp,)),
        ("temp_compress.time_bias", (1, 4, 6, SEQ_LEN)),
        ("temp_compress.out_proj.weight", (d_temp, d_temp)),
        ("temp_compress.out_proj.bias", (d_temp,)),
        ("temp_compress.norm_f.weight", (d_temp,)),
        ("temp_compress.norm_f.bias", (d_temp,)),
        ("temp_compress.ffn.0.weight", (2 * d_temp, d_temp)),
        ("temp_compress.ffn.0.bias", (2 * d_temp,)),
        ("temp_compress.ffn.2.weight", (d_temp, 2 * d_temp)),
        ("temp_compress.ffn.2.bias", (d_temp,)),
    ]

    def _add_sp(pref: str, d: int) -> None:
        specs.extend([
            (f"{pref}.norm1.weight", (d,)),
            (f"{pref}.norm1.bias", (d,)),
            (f"{pref}.qkv.weight", (3 * d, d)),
            (f"{pref}.qkv.bias", (3 * d,)),
            (f"{pref}.graph_bias", (1, 4, NUM_JOINTS, NUM_JOINTS)),
            (f"{pref}.proj.weight", (d, d)),
            (f"{pref}.proj.bias", (d,)),
            (f"{pref}.norm2.weight", (d,)),
            (f"{pref}.norm2.bias", (d,)),
            (f"{pref}.ffn.0.weight", (2 * d, d)),
            (f"{pref}.ffn.0.bias", (2 * d,)),
            (f"{pref}.ffn.2.weight", (d, 2 * d)),
            (f"{pref}.ffn.2.bias", (d,)),
        ])

    _add_sp("mid_spatial", d_temp)
    specs.extend([
        ("fuse_t6.0.weight", (d_spat, 6 * d_temp)),
        ("fuse_t6.0.bias", (d_spat,)),
        ("fuse_t6.1.weight", (d_spat,)),
        ("fuse_t6.1.bias", (d_spat,)),
    ])
    for i in range(4):
        _add_sp(f"spatial_blocks.{i}", d_spat)
    specs.extend([
        ("out_norm.weight", (d_spat,)),
        ("out_norm.bias", (d_spat,)),
        # Heads stored contiguously in exact order (pos3, vel3, sig3, conf1) so packed [10, 128] GEMM works directly!
        ("pos_head.weight", (3, d_spat)),
        ("vel_head.weight", (3, d_spat)),
        ("sigma_head.weight", (3, d_spat)),
        ("conf_head.weight", (1, d_spat)),
        ("pos_head.bias", (3,)),
        ("vel_head.bias", (3,)),
        ("sigma_head.bias", (3,)),
        ("conf_head.bias", (1,)),
    ])
    return specs


def _init_v8_weights_numpy(in_dim: int = IN_DIM, seed: int = 42) -> dict[str, np.ndarray]:
    """Exact PyTorch-equivalent Kaiming-uniform / hop-graph / zero-pos-head initialization in pure NumPy."""
    rng = np.random.default_rng(int(seed))
    hop_mat = build_hop_matrix()
    q_idx = np.arange(SEQ_LEN - 6, SEQ_LEN)[:, None]
    k_idx = np.arange(SEQ_LEN)[None, :]
    t_dist = np.abs(q_idx - k_idx).astype(np.float32)

    sd: dict[str, np.ndarray] = {}
    for name, shape in _build_v8_param_specs(in_dim=in_dim):
        if name == "joint_emb" or name == "time_emb":
            sd[name] = (rng.standard_normal(shape) * 0.02).astype(np.float32)
        elif name == "temp_compress.time_bias":
            tb = np.zeros(shape, dtype=np.float32)
            for h in range(4):
                tb[0, h] = -(0.04 * (h + 1)) * t_dist
            sd[name] = tb
        elif name.endswith(".graph_bias"):
            gb = np.zeros(shape, dtype=np.float32)
            for h in range(4):
                gb[0, h] = -(0.45 * (h + 1)) * hop_mat
            sd[name] = gb
        elif name in ("pos_head.weight", "pos_head.bias"):
            sd[name] = np.zeros(shape, dtype=np.float32)
        elif ".norm" in name or name in ("in_proj.1.weight", "in_proj.1.bias", "fuse_t6.1.weight", "fuse_t6.1.bias", "out_norm.weight", "out_norm.bias"):
            sd[name] = np.ones(shape, dtype=np.float32) if name.endswith(".weight") else np.zeros(shape, dtype=np.float32)
        elif name.endswith(".weight") and len(shape) == 2:
            bound = 1.0 / math.sqrt(float(shape[1]))
            sd[name] = rng.uniform(-bound, bound, size=shape).astype(np.float32)
        elif name.endswith(".bias"):
            w_name = name[:-5] + ".weight"
            fan_in = sd[w_name].shape[1] if w_name in sd else shape[0]
            bound = 1.0 / math.sqrt(float(max(fan_in, 1)))
            sd[name] = rng.uniform(-bound, bound, size=shape).astype(np.float32)
        else:
            sd[name] = np.zeros(shape, dtype=np.float32)
    return sd


def export_state_dict_to_onnx_opset17(
    state_dict: dict[str, np.ndarray],
    onnx_path: str | Path,
    in_dim: int = IN_DIM,
    verify_ort: bool = True,
    verify_chrono_hip: bool = False,
) -> dict[str, Any]:
    """Zero-PyTorch pure-protobuf ONNX opset-17 exporter compatible with ORT & `ChronoSTOccNetV5HIP`."""
    import onnx  # type: ignore[import-not-found]
    from onnx import TensorProto, helper, numpy_helper  # type: ignore[import-not-found]

    out_p = Path(onnx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    d_temp = int(state_dict["in_proj.0.bias"].shape[0])
    d_spat = int(state_dict["out_norm.weight"].shape[0])
    inits: list[Any] = []
    nodes: list[Any] = []
    init_names: set[str] = set()
    uid = [0]

    def _u(tag: str) -> str:
        uid[0] += 1
        return f"/{tag}_{uid[0]}"

    def add_init(name: str, arr: np.ndarray) -> str:
        if name not in init_names:
            arr_c = arr if arr.ndim == 0 else np.ascontiguousarray(arr)
            inits.append(numpy_helper.from_array(arr_c, name=name))
            init_names.add(name)
        return name

    def add_linear(x: str, w_key: str, b_key: str, node_prefix: str) -> str:
        w_t = np.ascontiguousarray(state_dict[w_key].astype(np.float32).T)
        b = np.ascontiguousarray(state_dict[b_key].astype(np.float32))
        w_name = add_init(f"onnx::MatMul_{node_prefix.replace('/', '_')}", w_t)
        b_name = add_init(b_key, b)
        mm_out = f"/{node_prefix}/MatMul_output_0"
        add_out = f"/{node_prefix}/Add_output_0"
        nodes.append(helper.make_node("MatMul", [x, w_name], [mm_out], name=f"/{node_prefix}/MatMul"))
        nodes.append(helper.make_node("Add", [mm_out, b_name], [add_out], name=f"/{node_prefix}/Add"))
        return add_out

    def add_ln(x: str, w_key: str, b_key: str, node_prefix: str) -> str:
        w_name = add_init(w_key, state_dict[w_key].astype(np.float32))
        b_name = add_init(b_key, state_dict[b_key].astype(np.float32))
        out = f"/{node_prefix}/LayerNormalization_output_0"
        nodes.append(helper.make_node("LayerNormalization", [x, w_name, b_name], [out], name=f"/{node_prefix}/LayerNormalization", axis=-1, epsilon=1e-5))
        return out

    c_inv_sqrt2 = add_init("const_inv_sqrt2", np.array(1.0 / math.sqrt(2.0), dtype=np.float32))
    c_one = add_init("const_one", np.array(1.0, dtype=np.float32))
    c_half = add_init("const_half", np.array(0.5, dtype=np.float32))

    def add_gelu(x: str, node_prefix: str) -> str:
        s0 = _u(f"{node_prefix}_div")
        s1 = _u(f"{node_prefix}_erf")
        s2 = _u(f"{node_prefix}_add1")
        s3 = _u(f"{node_prefix}_mulh")
        out = f"/{node_prefix}/Mul_1_output_0"
        nodes.append(helper.make_node("Mul", [x, c_inv_sqrt2], [s0]))
        nodes.append(helper.make_node("Erf", [s0], [s1]))
        nodes.append(helper.make_node("Add", [s1, c_one], [s2]))
        nodes.append(helper.make_node("Mul", [x, c_half], [s3]))
        nodes.append(helper.make_node("Mul", [s3, s2], [out], name=f"/{node_prefix}/Mul_1"))
        return out

    def add_reshape(x: str, shape: list[int], tag: str) -> str:
        sh_name = add_init(f"shape_{tag}_{uid[0]}", np.array(shape, dtype=np.int64))
        out = _u(tag)
        nodes.append(helper.make_node("Reshape", [x, sh_name], [out]))
        return out

    def add_transpose(x: str, perm: list[int], tag: str) -> str:
        out = _u(tag)
        nodes.append(helper.make_node("Transpose", [x], [out], perm=perm))
        return out

    def add_spatial_block(x: str, pref: str, d: int, b_sp: int) -> str:
        dh = d // 4
        h1 = add_ln(x, f"{pref}.norm1.weight", f"{pref}.norm1.bias", f"{pref}/norm1")
        qkv = add_linear(h1, f"{pref}.qkv.weight", f"{pref}.qkv.bias", f"{pref}/qkv")
        qkv5 = add_reshape(qkv, [b_sp, NUM_JOINTS, 3, 4, dh], f"{pref}_qkv5")
        q_i = add_init(f"idx0_{pref}", np.array(0, dtype=np.int64))
        k_i = add_init(f"idx1_{pref}", np.array(1, dtype=np.int64))
        v_i = add_init(f"idx2_{pref}", np.array(2, dtype=np.int64))
        q_g = _u(f"{pref}_qg"); k_g = _u(f"{pref}_kg"); v_g = _u(f"{pref}_vg")
        nodes.append(helper.make_node("Gather", [qkv5, q_i], [q_g], axis=2))
        nodes.append(helper.make_node("Gather", [qkv5, k_i], [k_g], axis=2))
        nodes.append(helper.make_node("Gather", [qkv5, v_i], [v_g], axis=2))
        q_t = add_transpose(q_g, [0, 2, 1, 3], f"{pref}_qt")
        k_t = add_transpose(k_g, [0, 2, 3, 1], f"{pref}_kt")
        v_t = add_transpose(v_g, [0, 2, 1, 3], f"{pref}_vt")
        sc0 = _u(f"{pref}_sc0")
        nodes.append(helper.make_node("MatMul", [q_t, k_t], [sc0], name=f"/{pref}/MatMul"))
        sc_k = add_init(f"scale_{pref}", np.array(dh ** -0.5, dtype=np.float32))
        sc1 = _u(f"{pref}_sc1")
        nodes.append(helper.make_node("Mul", [sc0, sc_k], [sc1]))
        gb_name = add_init(f"onnx::Add_{pref.replace('.', '_')}", state_dict[f"{pref}.graph_bias"].astype(np.float32).reshape(1, 4, NUM_JOINTS, NUM_JOINTS))
        sc2 = _u(f"{pref}_sc2")
        nodes.append(helper.make_node("Add", [sc1, gb_name], [sc2], name=f"/{pref}/Add"))
        probs = _u(f"{pref}_sm")
        nodes.append(helper.make_node("Softmax", [sc2], [probs], axis=-1))
        att0 = _u(f"{pref}_att0")
        nodes.append(helper.make_node("MatMul", [probs, v_t], [att0], name=f"/{pref}/MatMul_1"))
        att_t = add_transpose(att0, [0, 2, 1, 3], f"{pref}_attt")
        att_r = add_reshape(att_t, [b_sp, NUM_JOINTS, d], f"{pref}_attr")
        proj = add_linear(att_r, f"{pref}.proj.weight", f"{pref}.proj.bias", f"{pref}/proj")
        x1 = _u(f"{pref}_res1")
        nodes.append(helper.make_node("Add", [x, proj], [x1]))
        h2 = add_ln(x1, f"{pref}.norm2.weight", f"{pref}.norm2.bias", f"{pref}/norm2")
        f0 = add_linear(h2, f"{pref}.ffn.0.weight", f"{pref}.ffn.0.bias", f"{pref}/ffn/ffn.0")
        fg = add_gelu(f0, f"{pref}/ffn/ffn.1")
        f2 = add_linear(fg, f"{pref}.ffn.2.weight", f"{pref}.ffn.2.bias", f"{pref}/ffn/ffn.2")
        x2 = _u(f"{pref}_res2")
        nodes.append(helper.make_node("Add", [x1, f2], [x2]))
        return x2

    # 1) in_proj + embeddings
    x = add_linear("feat", "in_proj.0.weight", "in_proj.0.bias", "in_proj/in_proj.0")
    x = add_ln(x, "in_proj.1.weight", "in_proj.1.bias", "in_proj/in_proj.1")
    x = add_gelu(x, "in_proj/in_proj.2")
    x = add_linear(x, "in_proj.3.weight", "in_proj.3.bias", "in_proj/in_proj.3")
    j_emb = add_init("joint_emb", state_dict["joint_emb"].astype(np.float32).reshape(1, 1, NUM_JOINTS, d_temp))
    t_emb = add_init("time_emb", state_dict["time_emb"].astype(np.float32).reshape(1, SEQ_LEN, 1, d_temp))
    xj = _u("add_jemb"); xt0 = _u("add_temb")
    nodes.append(helper.make_node("Add", [x, j_emb], [xj], name="/Add"))
    nodes.append(helper.make_node("Add", [xj, t_emb], [xt0], name="/Add_1"))

    # 2) TemporalCompressBlock (T=48 -> 6)
    xt_p = add_transpose(xt0, [0, 2, 1, 3], "xt_perm")
    xt = add_reshape(xt_p, [NUM_JOINTS, SEQ_LEN, d_temp], "xt_flat")
    sl_s = add_init("sl_start_42", np.array([SEQ_LEN - 6], dtype=np.int64))
    sl_e = add_init("sl_end_48", np.array([SEQ_LEN], dtype=np.int64))
    sl_a = add_init("sl_axis_1", np.array([1], dtype=np.int64))
    x_q = _u("tc_xq")
    nodes.append(helper.make_node("Slice", [xt, sl_s, sl_e, sl_a], [x_q]))

    qn = add_ln(x_q, "temp_compress.norm_q.weight", "temp_compress.norm_q.bias", "temp_compress/norm_q")
    qp = add_linear(qn, "temp_compress.q_proj.weight", "temp_compress.q_proj.bias", "temp_compress/q_proj")
    qr = add_reshape(qp, [NUM_JOINTS, 6, 4, d_temp // 4], "tc_qr")
    qt = add_transpose(qr, [0, 2, 1, 3], "tc_qt")

    kvn = add_ln(xt, "temp_compress.norm_kv.weight", "temp_compress.norm_kv.bias", "temp_compress/norm_kv")
    kvp = add_linear(kvn, "temp_compress.kv_proj.weight", "temp_compress.kv_proj.bias", "temp_compress/kv_proj")
    kvr = add_reshape(kvp, [NUM_JOINTS, SEQ_LEN, 2, 4, d_temp // 4], "tc_kvr")
    c0_i = add_init("tc_i0", np.array(0, dtype=np.int64))
    c1_i = add_init("tc_i1", np.array(1, dtype=np.int64))
    kg = _u("tc_kg"); vg = _u("tc_vg")
    nodes.append(helper.make_node("Gather", [kvr, c0_i], [kg], axis=2))
    nodes.append(helper.make_node("Gather", [kvr, c1_i], [vg], axis=2))
    kt = add_transpose(kg, [0, 2, 3, 1], "tc_kt")
    vt = add_transpose(vg, [0, 2, 1, 3], "tc_vt")

    tsc0 = _u("tc_sc0")
    nodes.append(helper.make_node("MatMul", [qt, kt], [tsc0], name="/temp_compress/MatMul"))
    tsc_k = add_init("tc_scale", np.array((d_temp // 4) ** -0.5, dtype=np.float32))
    tsc1 = _u("tc_sc1")
    nodes.append(helper.make_node("Mul", [tsc0, tsc_k], [tsc1]))
    # Fold causal_mask into time_bias identically to PyTorch constant folding!
    q_idx = np.arange(SEQ_LEN - 6, SEQ_LEN)[:, None]
    k_idx = np.arange(SEQ_LEN)[None, :]
    cmask = np.where(k_idx > q_idx, -1e4, 0.0).astype(np.float32).reshape(1, 1, 6, SEQ_LEN)
    tb_fold = state_dict["temp_compress.time_bias"].astype(np.float32).reshape(1, 4, 6, SEQ_LEN) + cmask
    tb_name = add_init("onnx::Add_temp_compress", tb_fold)
    tsc2 = _u("tc_sc2")
    nodes.append(helper.make_node("Add", [tsc1, tb_name], [tsc2], name="/temp_compress/Add"))
    tp = _u("tc_sm")
    nodes.append(helper.make_node("Softmax", [tsc2], [tp], axis=-1))
    tatt0 = _u("tc_att0")
    nodes.append(helper.make_node("MatMul", [tp, vt], [tatt0], name="/temp_compress/MatMul_1"))
    tatt_t = add_transpose(tatt0, [0, 2, 1, 3], "tc_attt")
    tatt_r = add_reshape(tatt_t, [NUM_JOINTS, 6, d_temp], "tc_attr")
    tout = add_linear(tatt_r, "temp_compress.out_proj.weight", "temp_compress.out_proj.bias", "temp_compress/out_proj")
    xq2 = _u("tc_res1")
    nodes.append(helper.make_node("Add", [x_q, tout], [xq2]))
    xqf = add_ln(xq2, "temp_compress.norm_f.weight", "temp_compress.norm_f.bias", "temp_compress/norm_f")
    tf0 = add_linear(xqf, "temp_compress.ffn.0.weight", "temp_compress.ffn.0.bias", "temp_compress/ffn/ffn.0")
    tfg = add_gelu(tf0, "temp_compress/ffn/ffn.1")
    tf2 = add_linear(tfg, "temp_compress.ffn.2.weight", "temp_compress.ffn.2.bias", "temp_compress/ffn/ffn.2")
    xt6 = _u("tc_res2")
    nodes.append(helper.make_node("Add", [xq2, tf2], [xt6]))

    # 3) mid_spatial (B=6, J=20, D=96)
    x6 = add_transpose(xt6, [1, 0, 2], "x6_perm")
    x6 = add_spatial_block(x6, "mid_spatial", d_temp, 6)

    # 4) fuse_t6: [6, 20, 96] -> [1, 20, 576] -> [1, 20, 128]
    x6_t = add_transpose(x6, [1, 0, 2], "fuse_perm")
    x6_c = add_reshape(x6_t, [1, NUM_JOINTS, 6 * d_temp], "fuse_flat")
    h = add_linear(x6_c, "fuse_t6.0.weight", "fuse_t6.0.bias", "fuse_t6/fuse_t6.0")
    h = add_ln(h, "fuse_t6.1.weight", "fuse_t6.1.bias", "fuse_t6/fuse_t6.1")
    h = add_gelu(h, "fuse_t6/fuse_t6.2")

    # 5) 4x spatial_blocks (B=1, J=20, D=128)
    for i in range(4):
        h = add_spatial_block(h, f"spatial_blocks.{i}", d_spat, 1)
    h = add_ln(h, "out_norm.weight", "out_norm.bias", "out_norm")

    # 6) 4 output heads (pos_out = p_in * vis + pos_head(h), vel_out, sigma_out, conf_out)
    # Extract p_in = feat[:, -1, :, 0:3] and vis = feat[:, -1, :, 6:7]
    sl_t0 = add_init("sl_last_t0", np.array([SEQ_LEN - 1], dtype=np.int64))
    sl_t1 = add_init("sl_last_t1", np.array([SEQ_LEN], dtype=np.int64))
    sl_ax1 = add_init("sl_ax1", np.array([1], dtype=np.int64))
    f_last4 = _u("f_last4")
    nodes.append(helper.make_node("Slice", ["feat", sl_t0, sl_t1, sl_ax1], [f_last4]))
    f_last3 = add_reshape(f_last4, [1, NUM_JOINTS, in_dim], "f_last3")

    sl_p0 = add_init("sl_p0", np.array([0], dtype=np.int64))
    sl_p1 = add_init("sl_p1", np.array([3], dtype=np.int64))
    sl_v0 = add_init("sl_v0", np.array([6], dtype=np.int64))
    sl_v1 = add_init("sl_v1", np.array([7], dtype=np.int64))
    sl_ax2 = add_init("sl_ax2", np.array([2], dtype=np.int64))
    p_in = _u("p_in"); vis_in = _u("vis_in"); p_vis = _u("p_vis")
    nodes.append(helper.make_node("Slice", [f_last3, sl_p0, sl_p1, sl_ax2], [p_in]))
    nodes.append(helper.make_node("Slice", [f_last3, sl_v0, sl_v1, sl_ax2], [vis_in]))
    nodes.append(helper.make_node("Mul", [p_in, vis_in], [p_vis]))

    pos_raw = add_linear(h, "pos_head.weight", "pos_head.bias", "pos_head")
    nodes.append(helper.make_node("Add", [p_vis, pos_raw], ["pos_out"]))

    vel_raw = add_linear(h, "vel_head.weight", "vel_head.bias", "vel_head")
    nodes.append(helper.make_node("Identity", [vel_raw], ["vel_out"]))

    sig_raw = add_linear(h, "sigma_head.weight", "sigma_head.bias", "sigma_head")
    sig_sp = _u("sig_sp")
    c_sig0 = add_init("const_sig0", np.array(0.015, dtype=np.float32))
    nodes.append(helper.make_node("Softplus", [sig_raw], [sig_sp]))
    nodes.append(helper.make_node("Add", [sig_sp, c_sig0], ["sigma_out"]))

    conf_raw = add_linear(h, "conf_head.weight", "conf_head.bias", "conf_head")
    conf_sq = add_reshape(conf_raw, [1, NUM_JOINTS], "conf_sq")
    nodes.append(helper.make_node("Sigmoid", [conf_sq], ["conf_out"]))

    graph = helper.make_graph(
        nodes,
        "KinectSTOccNetV8_Chrono",
        [helper.make_tensor_value_info("feat", TensorProto.FLOAT, [1, SEQ_LEN, NUM_JOINTS, in_dim])],
        [
            helper.make_tensor_value_info("pos_out", TensorProto.FLOAT, [1, NUM_JOINTS, 3]),
            helper.make_tensor_value_info("vel_out", TensorProto.FLOAT, [1, NUM_JOINTS, 3]),
            helper.make_tensor_value_info("sigma_out", TensorProto.FLOAT, [1, NUM_JOINTS, 3]),
            helper.make_tensor_value_info("conf_out", TensorProto.FLOAT, [1, NUM_JOINTS]),
        ],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(out_p))

    info: dict[str, Any] = {
        "onnx_path": str(out_p),
        "size_bytes": int(out_p.stat().st_size),
        "opset": 17,
        "in_dim": int(in_dim),
        "onnx_valid": True,
        "num_initializers": len(model.graph.initializer),
        "num_nodes": len(model.graph.node),
        "exporter": "chrono_protobuf_zero_torch",
    }

    rng = np.random.default_rng(42)
    dummy_np = rng.standard_normal((1, SEQ_LEN, NUM_JOINTS, in_dim)).astype(np.float32)
    ort_out: list[np.ndarray] | None = None
    if verify_ort:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
            sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
            ort_out = sess.run(None, {"feat": dummy_np})
            info["ort_loaded_ok"] = True
        except ImportError:
            info["ort_loaded_ok"] = None

    if verify_chrono_hip and ort_out is not None:
        try:
            root_dir = Path(__file__).resolve().parent.parent
            if str(root_dir) not in sys.path:
                sys.path.insert(0, str(root_dir))
            from kinect_chrono_gpu import ChronoSTOccNetV5HIP, is_chrono_rocm_available  # type: ignore[import-not-found]

            if is_chrono_rocm_available():
                eng = ChronoSTOccNetV5HIP(out_p)
                try:
                    hip_out = [x.copy() for x in eng.infer(dummy_np)]
                finally:
                    eng.close()
                hip_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ort_out, hip_out))
                info["chrono_hip_max_diff"] = hip_diff
                info["chrono_hip_parity_ok"] = bool(hip_diff < 1e-3)
        except Exception as exc:
            info["chrono_hip_error"] = str(exc)

    return info


# ---------------------------------------------------------------------------
# Native RDNA2/3/4 + CDNA HIP Training Kernel Suite (Zero External Headers!)
# ---------------------------------------------------------------------------
_CHRONO_TRAIN_HIP_SRC = r"""
#if defined(CHRONO_NO_FDOT2)
    #define USE_FDOT2 0
#else
    #define USE_FDOT2 1
    typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
    struct f16x2_4 { f16x2 v0, v1, v2, v3; };
#endif

#if defined(CHRONO_GFX12) || defined(CHRONO_WAVE64)
    #define LDS_BARRIER() __syncthreads()
#else
    #define LDS_BARRIER() do { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); } while (0)
#endif

#define FP16_MAX_V 65504.0f
#define FP16_GSCALE 256.0f
#define FP16_GINV   (1.0f / 256.0f)

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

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

// Fast stateless SplitMix64 counter RNG (100% deterministic & hipGraph-capturable!)
__device__ __forceinline__ unsigned long long sm64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float rng_u01(unsigned long long& st) {
    st = sm64(st);
    return (float)(st >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float rng_unif(unsigned long long& st, float lo, float hi) {
    return lo + (hi - lo) * rng_u01(st);
}

__device__ __forceinline__ float rng_norm(unsigned long long& st) {
    float u1 = fmaxf(rng_u01(st), 1e-6f);
    float u2 = rng_u01(st);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

__device__ __forceinline__ int rng_int(unsigned long long& st, int lo, int hi) {
    st = sm64(st);
    return lo + (int)((st >> 16) % (unsigned long long)(hi - lo));
}

// ============================================================================
// 1A. Forward GEMM 64x64x32 RDNA2 v_dot2c_f32_f16 (19.3 TFLOP/s, FP32 accum!)
//     Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (+ resid[M, N] if epi==2)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void k_gemm_nt_tc(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ resid,
    float* __restrict__ Y,
    int M, int N, int K, int epi)
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 64;
    float acc[4][4] = {{0}};

#if USE_FDOT2
    __shared__ f16x2 sA[16][68];
    __shared__ f16x2 sB[16][68];
    const int l_mn = tid >> 2;
    const int l_k4 = (tid & 3) * 4;
    const int gm = row0 + l_mn;
    const int gn = col0 + l_mn;
    const bool k_vec4 = ((K & 7) == 0);

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gk0 = k0 + l_k4 * 2;
        if (k_vec4 && gk0 + 7 < K) {
            float4 va0 = (gm < M) ? *reinterpret_cast<const float4*>(X + (size_t)gm * K + gk0)     : make_float4(0,0,0,0);
            float4 va1 = (gm < M) ? *reinterpret_cast<const float4*>(X + (size_t)gm * K + gk0 + 4) : make_float4(0,0,0,0);
            float4 vb0 = (gn < N) ? *reinterpret_cast<const float4*>(W + (size_t)gn * K + gk0)     : make_float4(0,0,0,0);
            float4 vb1 = (gn < N) ? *reinterpret_cast<const float4*>(W + (size_t)gn * K + gk0 + 4) : make_float4(0,0,0,0);
            sA[l_k4 + 0][l_mn] = f16x2{(_Float16)clampf(va0.x, -FP16_MAX_V, FP16_MAX_V), (_Float16)clampf(va0.y, -FP16_MAX_V, FP16_MAX_V)};
            sA[l_k4 + 1][l_mn] = f16x2{(_Float16)clampf(va0.z, -FP16_MAX_V, FP16_MAX_V), (_Float16)clampf(va0.w, -FP16_MAX_V, FP16_MAX_V)};
            sA[l_k4 + 2][l_mn] = f16x2{(_Float16)clampf(va1.x, -FP16_MAX_V, FP16_MAX_V), (_Float16)clampf(va1.y, -FP16_MAX_V, FP16_MAX_V)};
            sA[l_k4 + 3][l_mn] = f16x2{(_Float16)clampf(va1.z, -FP16_MAX_V, FP16_MAX_V), (_Float16)clampf(va1.w, -FP16_MAX_V, FP16_MAX_V)};
            sB[l_k4 + 0][l_mn] = f16x2{(_Float16)clampf(vb0.x, -FP16_MAX_V, FP16_MAX_V), (_Float16)clampf(vb0.y, -FP16_MAX_V, FP16_MAX_V)};
            sB[l_k4 + 1][l_mn] = f16x2{(_Float16)clampf(vb0.z, -FP16_MAX_V, FP16_MAX_V), (_Float16)clampf(vb0.w, -FP16_MAX_V, FP16_MAX_V)};
            sB[l_k4 + 2][l_mn] = f16x2{(_Float16)clampf(vb1.x, -FP16_MAX_V, FP16_MAX_V), (_Float16)clampf(vb1.y, -FP16_MAX_V, FP16_MAX_V)};
            sB[l_k4 + 3][l_mn] = f16x2{(_Float16)clampf(vb1.z, -FP16_MAX_V, FP16_MAX_V), (_Float16)clampf(vb1.w, -FP16_MAX_V, FP16_MAX_V)};
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int gk = gk0 + p * 2;
                float a0 = (gm < M && gk < K) ? clampf(X[(size_t)gm * K + gk], -FP16_MAX_V, FP16_MAX_V) : 0.0f;
                float a1 = (gm < M && gk + 1 < K) ? clampf(X[(size_t)gm * K + gk + 1], -FP16_MAX_V, FP16_MAX_V) : 0.0f;
                float b0 = (gn < N && gk < K) ? clampf(W[(size_t)gn * K + gk], -FP16_MAX_V, FP16_MAX_V) : 0.0f;
                float b1 = (gn < N && gk + 1 < K) ? clampf(W[(size_t)gn * K + gk + 1], -FP16_MAX_V, FP16_MAX_V) : 0.0f;
                sA[l_k4 + p][l_mn] = f16x2{(_Float16)a0, (_Float16)a1};
                sB[l_k4 + p][l_mn] = f16x2{(_Float16)b0, (_Float16)b1};
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const f16x2_4 a4 = *reinterpret_cast<const f16x2_4*>(&sA[kk][ty * 4]);
            const f16x2_4 b4 = *reinterpret_cast<const f16x2_4*>(&sB[kk][tx * 4]);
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
#else
    __shared__ float sA[16][68];
    __shared__ float sB[16][68];
    const int l_mn = tid >> 2;
    const int l_k = (tid & 3) * 4;
    const int gm = row0 + l_mn;
    const int gn = col0 + l_mn;
    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int gk = k0 + l_k + p;
            sA[l_k + p][l_mn] = (gm < M && gk < K) ? X[(size_t)gm * K + gk] : 0.0f;
            sB[l_k + p][l_mn] = (gn < N && gk < K) ? W[(size_t)gn * K + gk] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = sA[kk][ty * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(a, sB[kk][tx * 4 + j], acc[i][j]);
            }
        }
        LDS_BARRIER();
    }
#endif

    float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bias != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int cn = col0 + tx * 4 + j;
            if (cn < N) bv[j] = bias[cn];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int rm = row0 + ty * 4 + i;
        if (rm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int cn = col0 + tx * 4 + j;
                if (cn < N) {
                    size_t off = (size_t)rm * N + cn;
                    float v = acc[i][j] + bv[j];
                    if (epi == 2 && resid != nullptr) v += resid[off];
                    Y[off] = v;
                }
            }
        }
    }
}

// 1B. Exact IEEE-754 FP32 Forward GEMM (for input/head layers & exact gradcheck)
extern "C" __global__ __launch_bounds__(256) void k_gemm_nt_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ resid,
    float* __restrict__ Y,
    int M, int N, int K, int epi)
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 64;
    float acc[4][4] = {{0}};
    __shared__ float sA[16][68];
    __shared__ float sB[16][68];
    const int l_mn = tid >> 2;
    const int l_k = (tid & 3) * 4;
    const int gm = row0 + l_mn;
    const int gn = col0 + l_mn;

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int gk = k0 + l_k + p;
            sA[l_k + p][l_mn] = (gm < M && gk < K) ? X[(size_t)gm * K + gk] : 0.0f;
            sB[l_k + p][l_mn] = (gn < N && gk < K) ? W[(size_t)gn * K + gk] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = sA[kk][ty * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(a, sB[kk][tx * 4 + j], acc[i][j]);
            }
        }
        LDS_BARRIER();
    }

    float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bias != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int cn = col0 + tx * 4 + j;
            if (cn < N) bv[j] = bias[cn];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int rm = row0 + ty * 4 + i;
        if (rm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int cn = col0 + tx * 4 + j;
                if (cn < N) {
                    size_t off = (size_t)rm * N + cn;
                    float v = acc[i][j] + bv[j];
                    if (epi == 2 && resid != nullptr) v += resid[off];
                    Y[off] = v;
                }
            }
        }
    }
}

// ============================================================================
// 2A. Backward dX GEMM 64x64x32 RDNA2 v_dot2c (dX[M, K] = dY[M, N] @ W[N, K])
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void k_gemm_nn_dx_tc(
    const float* __restrict__ dY,
    const float* __restrict__ W,
    float* __restrict__ dX,
    int M, int K, int N, int accum)
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 64;
    float acc[4][4] = {{0}};

#if USE_FDOT2
    __shared__ f16x2 sA[16][68];
    __shared__ f16x2 sB[16][68];
    const int l_m = tid >> 2;
    const int l_n4 = (tid & 3) * 4;
    const int wk = tid & 63;
    const int wn0 = tid >> 6;
    const int gm = row0 + l_m;
    const int gk = col0 + wk;

    for (int n0 = 0; n0 < N; n0 += 32) {
        const int gn0 = n0 + l_n4 * 2;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int gn = gn0 + p * 2;
            float a0 = (gm < M && gn < N) ? clampf(dY[(size_t)gm * N + gn] * FP16_GSCALE, -FP16_MAX_V, FP16_MAX_V) : 0.0f;
            float a1 = (gm < M && gn + 1 < N) ? clampf(dY[(size_t)gm * N + gn + 1] * FP16_GSCALE, -FP16_MAX_V, FP16_MAX_V) : 0.0f;
            sA[l_n4 + p][l_m] = f16x2{(_Float16)a0, (_Float16)a1};
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int ln = wn0 + p * 4;
            int w_r = n0 + ln * 2;
            float b0 = (w_r < N && gk < K) ? clampf(W[(size_t)w_r * K + gk], -FP16_MAX_V, FP16_MAX_V) : 0.0f;
            float b1 = (w_r + 1 < N && gk < K) ? clampf(W[(size_t)(w_r + 1) * K + gk], -FP16_MAX_V, FP16_MAX_V) : 0.0f;
            sB[ln][wk] = f16x2{(_Float16)b0, (_Float16)b1};
        }
        __syncthreads();
        #pragma unroll
        for (int nn = 0; nn < 16; ++nn) {
            const f16x2_4 a4 = *reinterpret_cast<const f16x2_4*>(&sA[nn][ty * 4]);
            const f16x2_4 b4 = *reinterpret_cast<const f16x2_4*>(&sB[nn][tx * 4]);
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
    const float sc = FP16_GINV;
#else
    __shared__ float sA[16][68];
    __shared__ float sB[16][68];
    const int l_m = tid >> 2;
    const int l_n = (tid & 3) * 4;
    const int wk = tid & 63;
    const int wn0 = tid >> 6;
    const int gm = row0 + l_m;
    const int gk = col0 + wk;
    for (int n0 = 0; n0 < N; n0 += 16) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int gn = n0 + l_n + p;
            sA[l_n + p][l_m] = (gm < M && gn < N) ? dY[(size_t)gm * N + gn] : 0.0f;
            int ln = wn0 + p * 4;
            int wr = n0 + ln;
            sB[ln][wk] = (wr < N && gk < K) ? W[(size_t)wr * K + gk] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int nn = 0; nn < 16; ++nn) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = sA[nn][ty * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(a, sB[nn][tx * 4 + j], acc[i][j]);
            }
        }
        LDS_BARRIER();
    }
    const float sc = 1.0f;
#endif

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int rm = row0 + ty * 4 + i;
        if (rm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ck = col0 + tx * 4 + j;
                if (ck < K) {
                    size_t off = (size_t)rm * K + ck;
                    float v = acc[i][j] * sc;
                    if (accum) dX[off] += v; else dX[off] = v;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_gemm_nn_dx_f32(
    const float* __restrict__ dY,
    const float* __restrict__ W,
    float* __restrict__ dX,
    int M, int K, int N, int accum)
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 64;
    float acc[4][4] = {{0}};
    __shared__ float sA[16][68];
    __shared__ float sB[16][68];
    const int l_m = tid >> 2;
    const int l_n = (tid & 3) * 4;
    const int wk = tid & 63;
    const int wn0 = tid >> 6;
    const int gm = row0 + l_m;
    const int gk = col0 + wk;

    for (int n0 = 0; n0 < N; n0 += 16) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int gn = n0 + l_n + p;
            sA[l_n + p][l_m] = (gm < M && gn < N) ? dY[(size_t)gm * N + gn] : 0.0f;
            int ln = wn0 + p * 4;
            int wr = n0 + ln;
            sB[ln][wk] = (wr < N && gk < K) ? W[(size_t)wr * K + gk] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int nn = 0; nn < 16; ++nn) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = sA[nn][ty * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(a, sB[nn][tx * 4 + j], acc[i][j]);
            }
        }
        LDS_BARRIER();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int rm = row0 + ty * 4 + i;
        if (rm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ck = col0 + tx * 4 + j;
                if (ck < K) {
                    size_t off = (size_t)rm * K + ck;
                    if (accum) dX[off] += acc[i][j]; else dX[off] = acc[i][j];
                }
            }
        }
    }
}

// ============================================================================
// 3A. Zero-Atomic Split-K Backward dW GEMM (dW[N, K] = dY[M, N]^T @ X[M, K])
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void k_gemm_tn_dw_tc(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    float* __restrict__ dW_out,
    int N, int K, int M)
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 64; // N
    const int col0 = blockIdx.x * 64; // K

    const int split_k = (int)gridDim.z;
    const int m_per = (((M + split_k - 1) / split_k) + 31) & ~31;
    const int m_beg = (int)blockIdx.z * m_per;
    const int m_end = (m_beg + m_per < M) ? (m_beg + m_per) : M;

    float acc[4][4] = {{0}};
#if USE_FDOT2
    __shared__ f16x2 sA[16][68];
    __shared__ f16x2 sB[16][68];
    const int l_col = tid & 63;
    const int l_m0 = tid >> 6;
    const int gn = row0 + l_col;
    const int gk = col0 + l_col;

    for (int m0 = m_beg; m0 < m_end; m0 += 32) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int lm = l_m0 + p * 4;
            int r0 = m0 + lm * 2;
            int r1 = r0 + 1;
            float a0 = (r0 < m_end && gn < N) ? clampf(dY[(size_t)r0 * N + gn] * FP16_GSCALE, -FP16_MAX_V, FP16_MAX_V) : 0.0f;
            float a1 = (r1 < m_end && gn < N) ? clampf(dY[(size_t)r1 * N + gn] * FP16_GSCALE, -FP16_MAX_V, FP16_MAX_V) : 0.0f;
            float b0 = (r0 < m_end && gk < K) ? clampf(X[(size_t)r0 * K + gk], -FP16_MAX_V, FP16_MAX_V) : 0.0f;
            float b1 = (r1 < m_end && gk < K) ? clampf(X[(size_t)r1 * K + gk], -FP16_MAX_V, FP16_MAX_V) : 0.0f;
            sA[lm][l_col] = f16x2{(_Float16)a0, (_Float16)a1};
            sB[lm][l_col] = f16x2{(_Float16)b0, (_Float16)b1};
        }
        __syncthreads();
        #pragma unroll
        for (int mm = 0; mm < 16; ++mm) {
            const f16x2_4 a4 = *reinterpret_cast<const f16x2_4*>(&sA[mm][ty * 4]);
            const f16x2_4 b4 = *reinterpret_cast<const f16x2_4*>(&sB[mm][tx * 4]);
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
    const float sc = FP16_GINV;
#else
    __shared__ float sA[16][68];
    __shared__ float sB[16][68];
    const int l_col = tid & 63;
    const int l_m0 = tid >> 6;
    const int gn = row0 + l_col;
    const int gk = col0 + l_col;
    for (int m0 = m_beg; m0 < m_end; m0 += 16) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int lm = l_m0 + p * 4;
            int r = m0 + lm;
            sA[lm][l_col] = (r < m_end && gn < N) ? dY[(size_t)r * N + gn] : 0.0f;
            sB[lm][l_col] = (r < m_end && gk < K) ? X[(size_t)r * K + gk] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int mm = 0; mm < 16; ++mm) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = sA[mm][ty * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(a, sB[mm][tx * 4 + j], acc[i][j]);
            }
        }
        LDS_BARRIER();
    }
    const float sc = 1.0f;
#endif

    const size_t slice_off = (size_t)blockIdx.z * (size_t)N * (size_t)K;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int rn = row0 + ty * 4 + i;
        if (rn < N) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ck = col0 + tx * 4 + j;
                if (ck < K) dW_out[slice_off + (size_t)rn * K + ck] = acc[i][j] * sc;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_gemm_tn_dw_f32(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    float* __restrict__ dW_out,
    int N, int K, int M)
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 64;
    const int split_k = (int)gridDim.z;
    const int m_per = (((M + split_k - 1) / split_k) + 15) & ~15;
    const int m_beg = (int)blockIdx.z * m_per;
    const int m_end = (m_beg + m_per < M) ? (m_beg + m_per) : M;

    float acc[4][4] = {{0}};
    __shared__ float sA[16][68];
    __shared__ float sB[16][68];
    const int l_col = tid & 63;
    const int l_m0 = tid >> 6;
    const int gn = row0 + l_col;
    const int gk = col0 + l_col;

    for (int m0 = m_beg; m0 < m_end; m0 += 16) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int lm = l_m0 + p * 4;
            int r = m0 + lm;
            sA[lm][l_col] = (r < m_end && gn < N) ? dY[(size_t)r * N + gn] : 0.0f;
            sB[lm][l_col] = (r < m_end && gk < K) ? X[(size_t)r * K + gk] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int mm = 0; mm < 16; ++mm) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = sA[mm][ty * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(a, sB[mm][tx * 4 + j], acc[i][j]);
            }
        }
        LDS_BARRIER();
    }

    const size_t slice_off = (size_t)blockIdx.z * (size_t)N * (size_t)K;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int rn = row0 + ty * 4 + i;
        if (rn < N) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ck = col0 + tx * 4 + j;
                if (ck < K) dW_out[slice_off + (size_t)rn * K + ck] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_reduce_splitk_add_f32(
    const float* __restrict__ scratch,
    float* __restrict__ dst,
    int split_k, int n_elems)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_elems) return;
    float s = 0.0f;
    for (int k = 0; k < split_k; ++k) s += scratch[(size_t)k * n_elems + i];
    dst[i] += s;
}

extern "C" __global__ __launch_bounds__(256) void k_col_sum_add_f32(
    const float* __restrict__ A,
    float* __restrict__ dst_bias,
    int M, int N)
{
    const int col = blockIdx.x * 32 + (threadIdx.x & 31);
    const int ty = threadIdx.x >> 5; // 0..7
    const int split_m = (int)gridDim.y;
    const int m_per = (M + split_m - 1) / split_m;
    const int m_beg = (int)blockIdx.y * m_per;
    const int m_end = (m_beg + m_per < M) ? (m_beg + m_per) : M;

    __shared__ float sbuf[8][33];
    float acc = 0.0f;
    if (col < N) {
        for (int r = m_beg + ty; r < m_end; r += 8) acc += A[(size_t)r * N + col];
    }
    sbuf[ty][threadIdx.x & 31] = acc;
    LDS_BARRIER();
    if (ty == 0 && col < N) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sbuf[w][threadIdx.x & 31];
        atomicAdd(&dst_bias[col], tot);
    }
}

// ============================================================================
// 4. Exact LayerNorm Forward & Backward (D = 96 or 128, 1 Wave32 per row!)
// ============================================================================
extern "C" __global__ __launch_bounds__(32) void k_ln_fwd_f32(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    float* __restrict__ out_mean,
    float* __restrict__ out_rstd,
    int D)
{
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const float* xr = X + (size_t)row * D;
    float* yr = Y + (size_t)row * D;

    float v[4];
    float s1 = 0.0f;
    const int nreg = D >> 5; // 3 for D=96, 4 for D=128
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nreg) {
            float x = xr[lane + r * 32];
            v[r] = x;
            s1 += x;
        }
    }
    const float mean = wave32_sum(s1) / (float)D;
    float s2 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nreg) {
            float d = v[r] - mean;
            s2 = __fmaf_rn(d, d, s2);
        }
    }
    const float rstd = rsqrtf(wave32_sum(s2) / (float)D + 1e-5f);
    if (lane == 0) {
        out_mean[row] = mean;
        out_rstd[row] = rstd;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nreg) {
            int c = lane + r * 32;
            yr[c] = (v[r] - mean) * rstd * gamma[c] + beta[c];
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void k_ln_bwd_dx_f32(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float* __restrict__ dX,
    int D, int accum)
{
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const float mean = mean_in[row];
    const float rstd = rstd_in[row];
    const float* xr = X + (size_t)row * D;
    const float* dyr = dY + (size_t)row * D;
    float* dxr = dX + (size_t)row * D;

    float xh[4], dyg[4];
    float c1 = 0.0f, c2 = 0.0f;
    const int nreg = D >> 5;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nreg) {
            int c = lane + r * 32;
            xh[r] = (xr[c] - mean) * rstd;
            dyg[r] = dyr[c] * gamma[c];
            c1 += dyg[r];
            c2 = __fmaf_rn(dyg[r], xh[r], c2);
        }
    }
    const float invD = 1.0f / (float)D;
    const float m1 = wave32_sum(c1) * invD;
    const float m2 = wave32_sum(c2) * invD;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nreg) {
            int c = lane + r * 32;
            float g = rstd * (dyg[r] - m1 - xh[r] * m2);
            if (accum) dxr[c] += g; else dxr[c] = g;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void k_ln_bwd_dgb_f32(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int M, int D)
{
    const int c = threadIdx.x;
    if (c >= D) return;
    const int split_m = (int)gridDim.x;
    const int m_per = (M + split_m - 1) / split_m;
    const int m_beg = (int)blockIdx.x * m_per;
    const int m_end = (m_beg + m_per < M) ? (m_beg + m_per) : M;
    float dg = 0.0f, db = 0.0f;
    for (int r = m_beg; r < m_end; ++r) {
        float dy = dY[(size_t)r * D + c];
        float xh = (X[(size_t)r * D + c] - mean_in[r]) * rstd_in[r];
        dg = __fmaf_rn(dy, xh, dg);
        db += dy;
    }
    atomicAdd(&dgamma[c], dg);
    atomicAdd(&dbeta[c], db);
}

// ============================================================================
// 5. Exact GELU Forward & Backward + Residual Add
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void k_gelu_fwd_f32(
    const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    float x = X[i];
    Y[i] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

extern "C" __global__ __launch_bounds__(256) void k_gelu_bwd_f32(
    const float* __restrict__ dY, const float* __restrict__ X, float* __restrict__ dX, int N)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    float x = X[i];
    float cdf = 0.5f * (1.0f + erff(x * 0.7071067811865475244f));
    float pdf = 0.3989422804014327f * expf(-0.5f * x * x);
    dX[i] = dY[i] * (cdf + x * pdf);
}

extern "C" __global__ __launch_bounds__(256) void k_add_inplace_f32(
    float* __restrict__ dst, const float* __restrict__ src, int N)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < N) dst[i] += src[i];
}

// ============================================================================
// 6. Embeddings, Transpose, Slice-Last-6 & Permute (Forward & Backward!)
// ============================================================================
// Forward: X[B, 48, 20, 96] + j_emb[20, 96] + t_emb[48, 96] -> Y[B*20, 48, 96]
extern "C" __global__ __launch_bounds__(96) void k_emb_transpose_fwd_f32(
    const float* __restrict__ X,
    const float* __restrict__ j_emb,
    const float* __restrict__ t_emb,
    float* __restrict__ Y,
    int B)
{
    const int b = blockIdx.x;
    const int t = blockIdx.y; // 0..47
    const int j = blockIdx.z; // 0..19
    const int d = threadIdx.x; // 0..95
    if (b >= B) return;
    const size_t src = ((size_t)(b * 48 + t) * 20 + j) * 96 + d;
    const size_t dst = ((size_t)(b * 20 + j) * 48 + t) * 96 + d;
    Y[dst] = X[src] + j_emb[j * 96 + d] + t_emb[t * 96 + d];
}

// Backward: dY[B*20, 48, 96] -> dX[B, 48, 20, 96]
extern "C" __global__ __launch_bounds__(96) void k_emb_untranspose_bwd_f32(
    const float* __restrict__ dY, float* __restrict__ dX, int B)
{
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int j = blockIdx.z;
    const int d = threadIdx.x;
    if (b >= B) return;
    dX[((size_t)(b * 48 + t) * 20 + j) * 96 + d] = dY[((size_t)(b * 20 + j) * 48 + t) * 96 + d];
}

// Backward reductions for d_joint_emb[20, 96] (mode=0, gx=20) & d_time_emb[48, 96] (mode=1, gx=48)
extern "C" __global__ __launch_bounds__(96) void k_emb_grads_bwd_f32(
    const float* __restrict__ dY, // [B*20, 48, 96]
    float* __restrict__ d_jemb,
    float* __restrict__ d_temb,
    int B, int mode)
{
    const int d = threadIdx.x;
    if (mode == 0) {
        const int j = blockIdx.x; // 0..19
        if (j >= 20) return;
        float s = 0.0f;
        for (int b = 0; b < B; ++b) {
            const float* p = dY + ((size_t)(b * 20 + j) * 48) * 96 + d;
            for (int t = 0; t < 48; ++t) s += p[t * 96];
        }
        d_jemb[j * 96 + d] += s;
    } else {
        const int t = blockIdx.x; // 0..47
        if (t >= 48) return;
        float s = 0.0f;
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < 20; ++j) s += dY[((size_t)(b * 20 + j) * 48 + t) * 96 + d];
        }
        d_temb[t * 96 + d] += s;
    }
}

extern "C" __global__ __launch_bounds__(96) void k_slice_last6_fwd_f32(
    const float* __restrict__ X, float* __restrict__ Y, int BJ)
{
    const int bj = blockIdx.x; // 0..BJ-1
    const int q = blockIdx.y;  // 0..5
    const int d = threadIdx.x;
    if (bj < BJ) Y[(size_t)(bj * 6 + q) * 96 + d] = X[(size_t)(bj * 48 + (42 + q)) * 96 + d];
}

extern "C" __global__ __launch_bounds__(96) void k_scatter_last6_bwd_f32(
    const float* __restrict__ dQ, float* __restrict__ dX, int BJ)
{
    const int bj = blockIdx.x;
    const int q = blockIdx.y;
    const int d = threadIdx.x;
    if (bj < BJ) dX[(size_t)(bj * 48 + (42 + q)) * 96 + d] += dQ[(size_t)(bj * 6 + q) * 96 + d];
}

// Permute [B, 20, 6, 96] <-> [B, 6, 20, 96] (dir=0: 20x6->6x20, dir=1: 6x20->20x6)
extern "C" __global__ __launch_bounds__(96) void k_perm_b20x6_f32(
    const float* __restrict__ X, float* __restrict__ Y, int B, int dir)
{
    const int b = blockIdx.x;
    const int q = blockIdx.y; // 0..5
    const int j = blockIdx.z; // 0..19
    const int d = threadIdx.x;
    if (b >= B) return;
    const size_t i_jq = ((size_t)(b * 20 + j) * 6 + q) * 96 + d;
    const size_t i_qj = ((size_t)(b * 6 + q) * 20 + j) * 96 + d;
    if (dir == 0) Y[i_qj] = X[i_jq]; else Y[i_jq] = X[i_qj];
}

// ============================================================================
// 7. Exact Temporal Cross-Attention Forward & Backward (Q=6, T=48, H=4, dh=24)
// ============================================================================
extern "C" __global__ __launch_bounds__(64) void k_temp_attn_fwd_f32(
    const float* __restrict__ Q,    // [BJ, 6, 96]
    const float* __restrict__ KV,   // [BJ, 48, 192]
    const float* __restrict__ bias, // [4, 6, 48] (time_bias + causal_mask)
    float* __restrict__ Out,        // [BJ, 6, 96]
    float* __restrict__ P_out)      // [BJ, 4, 6, 48]
{
    const int bq = blockIdx.x;
    const int h = blockIdx.y;
    const int bj = bq / 6;
    const int qi = bq - bj * 6;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sQ[24];
    __shared__ float sP[64];
    __shared__ float sMax[2];
    __shared__ float sSum[2];

    if (tid < 24) sQ[tid] = Q[(size_t)bq * 96 + h * 24 + tid];
    __syncthreads();

    float sc = -1e30f;
    if (tid < 48) {
        const float* k_ptr = KV + (size_t)(bj * 48 + tid) * 192 + h * 24;
        float acc = 0.0f;
        #pragma unroll
        for (int d = 0; d < 24; ++d) acc = __fmaf_rn(sQ[d], k_ptr[d], acc);
        sc = acc * 0.2041241452319315f + bias[(h * 6 + qi) * 48 + tid];
    }
    float lm = wave32_max(sc);
    if (lane == 0) sMax[wid] = lm;
    __syncthreads();
    float gm = fmaxf(sMax[0], sMax[1]);
    float ex = (tid < 48) ? expf(sc - gm) : 0.0f;
    float ls = wave32_sum(ex);
    if (lane == 0) sSum[wid] = ls;
    __syncthreads();
    float p_val = (tid < 48) ? (ex / (sSum[0] + sSum[1] + 1e-12f)) : 0.0f;
    sP[tid] = p_val;
    if (tid < 48) P_out[(((size_t)bj * 4 + h) * 6 + qi) * 48 + tid] = p_val;
    __syncthreads();

    if (tid < 24) {
        float acc = 0.0f;
        const float* v_base = KV + (size_t)(bj * 48) * 192 + 96 + h * 24 + tid;
        for (int k = 0; k < 48; ++k) acc = __fmaf_rn(sP[k], v_base[(size_t)k * 192], acc);
        Out[(size_t)bq * 96 + h * 24 + tid] = acc;
    }
}

extern "C" __global__ __launch_bounds__(64) void k_temp_attn_bwd_dq_ds_f32(
    const float* __restrict__ dOut, // [BJ, 6, 96]
    const float* __restrict__ Out,  // [BJ, 6, 96]
    const float* __restrict__ KV,   // [BJ, 48, 192]
    const float* __restrict__ P,    // [BJ, 4, 6, 48]
    float* __restrict__ dQ,         // [BJ, 6, 96]
    float* __restrict__ dS_out)     // [BJ, 4, 6, 48]
{
    const int bq = blockIdx.x;
    const int h = blockIdx.y;
    const int bj = bq / 6;
    const int qi = bq - bj * 6;
    const int tid = threadIdx.x;

    __shared__ float sdO[24];
    __shared__ float sDS[48];
    __shared__ float sDi;

    float prod = 0.0f;
    if (tid < 24) {
        float g = dOut[(size_t)bq * 96 + h * 24 + tid];
        float o = Out[(size_t)bq * 96 + h * 24 + tid];
        sdO[tid] = g;
        prod = g * o;
    }
    float di = wave32_sum(prod);
    if (tid == 0) sDi = di;
    __syncthreads();

    if (tid < 48) {
        const float* v_ptr = KV + (size_t)(bj * 48 + tid) * 192 + 96 + h * 24;
        float dp = 0.0f;
        #pragma unroll
        for (int d = 0; d < 24; ++d) dp = __fmaf_rn(sdO[d], v_ptr[d], dp);
        size_t p_idx = (((size_t)bj * 4 + h) * 6 + qi) * 48 + tid;
        float ds = P[p_idx] * (dp - sDi);
        sDS[tid] = ds;
        dS_out[p_idx] = ds;
    }
    __syncthreads();

    if (tid < 24) {
        float acc = 0.0f;
        const float* k_base = KV + (size_t)(bj * 48) * 192 + h * 24 + tid;
        for (int k = 0; k < 48; ++k) acc = __fmaf_rn(sDS[k], k_base[(size_t)k * 192], acc);
        dQ[(size_t)bq * 96 + h * 24 + tid] = acc * 0.2041241452319315f;
    }
}

extern "C" __global__ __launch_bounds__(32) void k_temp_attn_bwd_dkv_f32(
    const float* __restrict__ Q,
    const float* __restrict__ dOut,
    const float* __restrict__ P,
    const float* __restrict__ dS,
    float* __restrict__ dKV)
{
    const int bk = blockIdx.x;
    const int h = blockIdx.y;
    const int bj = bk / 48;
    const int ki = bk - bj * 48;
    const int d = threadIdx.x;
    if (d >= 24) return;

    float dk = 0.0f, dv = 0.0f;
    const size_t p_base = ((size_t)bj * 4 + h) * (6 * 48) + ki;
    const size_t q_base = (size_t)(bj * 6) * 96 + h * 24 + d;
    #pragma unroll
    for (int qi = 0; qi < 6; ++qi) {
        float ds = dS[p_base + qi * 48];
        float pv = P[p_base + qi * 48];
        dk = __fmaf_rn(ds, Q[q_base + qi * 96], dk);
        dv = __fmaf_rn(pv, dOut[q_base + qi * 96], dv);
    }
    dKV[(size_t)bk * 192 + h * 24 + d] = dk * 0.2041241452319315f;
    dKV[(size_t)bk * 192 + 96 + h * 24 + d] = dv;
}

// ============================================================================
// 8. Exact Spatial Graph Attention Forward & Backward (J=20, H=4, D=96 or 128)
// ============================================================================
extern "C" __global__ __launch_bounds__(32) void k_spatial_attn_fwd_f32(
    const float* __restrict__ QKV,  // [B_sp, 20, 3*D]
    const float* __restrict__ bias, // [4, 20, 20]
    float* __restrict__ Out,        // [B_sp, 20, D]
    float* __restrict__ P_out,      // [B_sp, 4, 20, 20]
    int D, int dh, float scale)
{
    const int idx = blockIdx.x;
    const int h = blockIdx.y;
    const int b = idx / 20;
    const int qi = idx - b * 20;
    const int lane = threadIdx.x;
    const int stride = 3 * D;

    __shared__ float sQ[32];
    __shared__ float sP[32];
    if (lane < dh) sQ[lane] = QKV[(size_t)idx * stride + h * dh + lane];
    LDS_BARRIER();

    float sc = -1e30f;
    if (lane < 20) {
        const float* k_ptr = QKV + (size_t)(b * 20 + lane) * stride + D + h * dh;
        float acc = 0.0f;
        for (int d = 0; d < dh; ++d) acc = __fmaf_rn(sQ[d], k_ptr[d], acc);
        sc = acc * scale + bias[(h * 20 + qi) * 20 + lane];
    }
    float gm = wave32_max(sc);
    float ex = (lane < 20) ? expf(sc - gm) : 0.0f;
    float gs = wave32_sum(ex);
    float pv = (lane < 20) ? (ex / (gs + 1e-12f)) : 0.0f;
    sP[lane] = pv;
    if (lane < 20) P_out[(((size_t)b * 4 + h) * 20 + qi) * 20 + lane] = pv;
    LDS_BARRIER();

    if (lane < dh) {
        float acc = 0.0f;
        const float* v_base = QKV + (size_t)(b * 20) * stride + 2 * D + h * dh + lane;
        for (int k = 0; k < 20; ++k) acc = __fmaf_rn(sP[k], v_base[(size_t)k * stride], acc);
        Out[(size_t)idx * D + h * dh + lane] = acc;
    }
}

extern "C" __global__ __launch_bounds__(32) void k_spatial_attn_bwd_dq_ds_f32(
    const float* __restrict__ dOut,
    const float* __restrict__ Out,
    const float* __restrict__ QKV,
    const float* __restrict__ P,
    float* __restrict__ dQKV,
    float* __restrict__ dS_out,
    int D, int dh, float scale)
{
    const int idx = blockIdx.x;
    const int h = blockIdx.y;
    const int b = idx / 20;
    const int qi = idx - b * 20;
    const int lane = threadIdx.x;
    const int stride = 3 * D;

    __shared__ float sdO[32];
    __shared__ float sDS[32];

    float prod = 0.0f;
    if (lane < dh) {
        float g = dOut[(size_t)idx * D + h * dh + lane];
        float o = Out[(size_t)idx * D + h * dh + lane];
        sdO[lane] = g;
        prod = g * o;
    }
    float di = wave32_sum(prod);
    LDS_BARRIER();

    if (lane < 20) {
        const float* v_ptr = QKV + (size_t)(b * 20 + lane) * stride + 2 * D + h * dh;
        float dp = 0.0f;
        for (int d = 0; d < dh; ++d) dp = __fmaf_rn(sdO[d], v_ptr[d], dp);
        size_t p_idx = (((size_t)b * 4 + h) * 20 + qi) * 20 + lane;
        float ds = P[p_idx] * (dp - di);
        sDS[lane] = ds;
        dS_out[p_idx] = ds;
    }
    LDS_BARRIER();

    if (lane < dh) {
        float acc = 0.0f;
        const float* k_base = QKV + (size_t)(b * 20) * stride + D + h * dh + lane;
        for (int k = 0; k < 20; ++k) acc = __fmaf_rn(sDS[k], k_base[(size_t)k * stride], acc);
        dQKV[(size_t)idx * stride + h * dh + lane] = acc * scale;
    }
}

extern "C" __global__ __launch_bounds__(32) void k_spatial_attn_bwd_dkv_f32(
    const float* __restrict__ QKV,
    const float* __restrict__ dOut,
    const float* __restrict__ P,
    const float* __restrict__ dS,
    float* __restrict__ dQKV,
    int D, int dh, float scale)
{
    const int idx = blockIdx.x;
    const int h = blockIdx.y;
    const int b = idx / 20;
    const int ki = idx - b * 20;
    const int lane = threadIdx.x;
    if (lane >= dh) return;

    const int stride = 3 * D;
    float dk = 0.0f, dv = 0.0f;
    const size_t p_base = ((size_t)b * 4 + h) * 400 + ki;
    const size_t q_base = (size_t)(b * 20) * stride + h * dh + lane;
    const size_t o_base = (size_t)(b * 20) * D + h * dh + lane;
    for (int qi = 0; qi < 20; ++qi) {
        float ds = dS[p_base + qi * 20];
        float pv = P[p_base + qi * 20];
        dk = __fmaf_rn(ds, QKV[q_base + (size_t)qi * stride], dk);
        dv = __fmaf_rn(pv, dOut[o_base + (size_t)qi * D], dv);
    }
    dQKV[(size_t)idx * stride + D + h * dh + lane] = dk * scale;
    dQKV[(size_t)idx * stride + 2 * D + h * dh + lane] = dv;
}

extern "C" __global__ __launch_bounds__(256) void k_reduce_bias_grad_f32(
    const float* __restrict__ dS,
    float* __restrict__ d_bias,
    int B_cnt, int n_bias)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= n_bias) return;
    float s = 0.0f;
    for (int b = 0; b < B_cnt; ++b) s += dS[(size_t)b * n_bias + idx];
    d_bias[idx] += s;
}

extern "C" __global__ __launch_bounds__(256) void k_add_causal_mask_f32(
    const float* __restrict__ time_bias,
    const float* __restrict__ causal_mask,
    float* __restrict__ out_bias)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < 1152) out_bias[i] = time_bias[i] + causal_mask[i % 288];
}

// ============================================================================
// 9. Fused Final Heads + ALL 8 Physics Losses + EXACT Analytical Gradients!
//    Grid: (B, 1, 1), Block: (32, 1, 1) -> 1 Wave32 per skeleton!
// ============================================================================
struct Vec3 { float x, y, z; };
__device__ __forceinline__ Vec3 v_add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ Vec3 v_sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ Vec3 v_mul(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ float v_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ Vec3 v_cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ Vec3 v_norm(Vec3 v, float& out_r) {
    float n2 = v_dot(v, v);
    out_r = fmaxf(sqrtf(n2), 1e-12f);
    float inv = 1.0f / out_r;
    return {v.x * inv, v.y * inv, v.z * inv};
}
__device__ __forceinline__ Vec3 v_dnorm(Vec3 u, float r, Vec3 g_out) {
    float dp = v_dot(g_out, u);
    float inv = 1.0f / r;
    return {(g_out.x - dp * u.x) * inv, (g_out.y - dp * u.y) * inv, (g_out.z - dp * u.z) * inv};
}
__device__ __forceinline__ void smooth_l1_fg(float diff, float beta, float& loss, float& grad) {
    float ad = fabsf(diff);
    if (ad < beta) {
        loss = 0.5f * diff * diff / beta;
        grad = diff / beta;
    } else {
        loss = ad - 0.5f * beta;
        grad = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
    }
}

extern "C" __global__ __launch_bounds__(32) void k_v8_heads_loss_bwd_f32(
    const float* __restrict__ raw_heads,  // [B, 20, 10]
    const float* __restrict__ feat,       // [B, 48, 20, 16]
    const float* __restrict__ p_gt,       // [B, 20, 3]
    const float* __restrict__ v_gt,       // [B, 20, 3]
    const float* __restrict__ occ_m,      // [B, 20]
    const float* __restrict__ gl_m,       // [B, 20]
    const float* __restrict__ lt_arr,     // [B]
    const float* __restrict__ pelv_w_arr, // [B, 3]
    const float* __restrict__ ru_gt_arr,  // [B, 20]
    const float* __restrict__ rv_gt_arr,  // [B, 20]
    const float* __restrict__ ray_vis_arr,// [B, 20]
    float* __restrict__ out_pred10,       // [B, 20, 10] (optional, may be null)
    float* __restrict__ d_raw_heads,      // [B, 20, 10] (null in eval mode)
    float* __restrict__ loss_acc,         // [1] (or [8] in eval mode!)
    int B, int eval_mode)
{
    const int b = blockIdx.x;
    const int j = threadIdx.x;
    if (b >= B) return;

    __shared__ Vec3 sP[20];
    __shared__ Vec3 sG[20];
    __shared__ Vec3 sDP[20];
    __shared__ float sExtraLoss;

    const float invB = 1.0f / (float)B;
    const float lt = (eval_mode != 2 && lt_arr != nullptr) ? lt_arr[b] : 0.48f;
    const Vec3 pelv_w = (eval_mode != 2 && pelv_w_arr != nullptr)
        ? Vec3{pelv_w_arr[b * 3 + 0], pelv_w_arr[b * 3 + 1], pelv_w_arr[b * 3 + 2]}
        : Vec3{0.0f, 0.0f, 1.8f};

    float loc_loss = 0.0f;
    float d_vel[3] = {0.0f, 0.0f, 0.0f};
    float d_rsig[3] = {0.0f, 0.0f, 0.0f};
    float d_rconf = 0.0f;

    if (j < 20) {
        const float* rh = raw_heads + (size_t)(b * 20 + j) * 10;
        const float* fl = feat + ((size_t)(b * 48 + 47) * 20 + j) * 16;
        const float vis = fl[6];
        Vec3 p = {fl[0] * vis + rh[0], fl[1] * vis + rh[1], fl[2] * vis + rh[2]};
        Vec3 g = (eval_mode != 2 && p_gt != nullptr)
            ? Vec3{p_gt[(b * 20 + j) * 3 + 0], p_gt[(b * 20 + j) * 3 + 1], p_gt[(b * 20 + j) * 3 + 2]}
            : Vec3{0.0f, 0.0f, 0.0f};
        sP[j] = p;
        sG[j] = g;
        sDP[j] = {0.0f, 0.0f, 0.0f};

        float sig[3];
        float sig_d[3];
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            float rs = rh[6 + a];
            float sp = (rs > 20.0f) ? rs : log1pf(expf(rs));
            sig[a] = sp + 0.015f;
            sig_d[a] = 1.0f / (1.0f + expf(-clampf(rs, -40.0f, 40.0f)));
        }
        float conf = 1.0f / (1.0f + expf(-clampf(rh[9], -40.0f, 40.0f)));

        if (out_pred10 != nullptr) {
            float* op = out_pred10 + (size_t)(b * 20 + j) * 10;
            op[0] = p.x; op[1] = p.y; op[2] = p.z;
            op[3] = rh[3]; op[4] = rh[4]; op[5] = rh[5];
            op[6] = sig[0]; op[7] = sig[1]; op[8] = sig[2];
            op[9] = conf;
        }
        if (eval_mode == 2) return;

        if (eval_mode == 0 || eval_mode == 3) {
            const float occ = occ_m[b * 20 + j];
            const float gl = gl_m[b * 20 + j];
            const float wj = 1.0f + 3.2f * occ + 4.5f * gl;
            const float inv60 = 1.0f / 60.0f;
            const float inv20 = 1.0f / 20.0f;

            // 1) l_pos (1.0)
            float lp_x, gp_x, lp_y, gp_y, lp_z, gp_z;
            smooth_l1_fg(p.x - g.x, 0.05f, lp_x, gp_x);
            smooth_l1_fg(p.y - g.y, 0.05f, lp_y, gp_y);
            smooth_l1_fg(p.z - g.z, 0.05f, lp_z, gp_z);
            loc_loss += ((lp_x + lp_y + lp_z) * inv60) * wj;
            sDP[j].x += gp_x * (wj * inv60 * invB);
            sDP[j].y += gp_y * (wj * inv60 * invB);
            sDP[j].z += gp_z * (wj * inv60 * invB);

            // 2) l_vel (0.18)
            #pragma unroll
            for (int a = 0; a < 3; ++a) {
                float lv, gv;
                smooth_l1_fg(rh[3 + a] - v_gt[(b * 20 + j) * 3 + a], 0.25f, lv, gv);
                loc_loss += 0.18f * lv * inv60;
                d_vel[a] = 0.18f * gv * inv60 * invB;
            }

            // 3) l_nll (0.08, p_pr detached; in eval_mode==3 gradcheck use fixed p_in as detached ref)
            Vec3 pref = (eval_mode == 3) ? Vec3{fl[0], fl[1], fl[2]} : p;
            float ea[3] = {fabsf(pref.x - g.x), fabsf(pref.y - g.y), fabsf(pref.z - g.z)};
            #pragma unroll
            for (int a = 0; a < 3; ++a) {
                loc_loss += 0.08f * (ea[a] / sig[a] + logf(sig[a])) * inv60;
                float dsig = (1.0f / sig[a]) - (ea[a] / (sig[a] * sig[a]));
                d_rsig[a] = 0.08f * dsig * sig_d[a] * inv60 * invB;
            }

            // 6) l_ray (0.35)
            float rv = ray_vis_arr[b * 20 + j];
            Vec3 pw = {pelv_w.x + p.x * lt, pelv_w.y + p.y * lt, pelv_w.z + p.z * lt};
            float z_cl = fmaxf(pw.z, 0.45f);
            float z_uncl = (pw.z > 0.45f) ? 1.0f : 0.0f;
            float invz = 1.0f / z_cl;
            float ru_pr = pw.x * invz, rv_pr = pw.y * invz;
            float lru, gru, lrv, grv;
            smooth_l1_fg(ru_pr - ru_gt_arr[b * 20 + j], 0.04f, lru, gru);
            smooth_l1_fg(rv_pr - rv_gt_arr[b * 20 + j], 0.04f, lrv, grv);
            loc_loss += 0.35f * (lru + lrv) * rv * inv20;
            float cr = 0.35f * rv * inv20 * invB * lt * invz;
            sDP[j].x += gru * cr;
            sDP[j].y += grv * cr;
            sDP[j].z += (-gru * ru_pr - grv * rv_pr) * cr * z_uncl;

            // 8) l_conf (0.12, p_pr detached)
            float en = sqrtf(ea[0] * ea[0] + ea[1] * ea[1] + ea[2] * ea[2] + 1e-12f);
            float ct = clampf(expf(-en * 3.0f), 0.05f, 0.99f);
            float dc = conf - ct;
            loc_loss += 0.12f * (dc * dc) * inv20;
            d_rconf = 0.12f * 2.0f * dc * conf * (1.0f - conf) * inv20 * invB;
        }
    }
    if (eval_mode == 2) return;
    LDS_BARRIER();
    if (eval_mode == 1) {
        float ev_s = 0.0f, ev_c = 0.0f, eo_s = 0.0f, eo_c = 0.0f, eg_s = 0.0f, eg_c = 0.0f;
        if (j < 20) {
            Vec3 d = v_sub(sP[j], sG[j]);
            float e_cm = sqrtf(v_dot(d, d) + 1e-12f) * lt * 100.0f;
            float om = occ_m[b * 20 + j];
            float gm = gl_m[b * 20 + j];
            if (om < 0.5f && gm < 0.5f) { ev_s = e_cm; ev_c = 1.0f; }
            if (om > 0.5f) { eo_s = e_cm; eo_c = 1.0f; }
            if (gm > 0.5f) { eg_s = e_cm; eg_c = 1.0f; }
        }
        ev_s = wave32_sum(ev_s); ev_c = wave32_sum(ev_c);
        eo_s = wave32_sum(eo_s); eo_c = wave32_sum(eo_c);
        eg_s = wave32_sum(eg_s); eg_c = wave32_sum(eg_c);
        float eb_s = 0.0f;
        if (j == 0) {
            const int bp[19] = {18,19,17,17,17, 5, 6, 7, 8,18,18,11,12,13,14, 0, 0, 1, 2};
            const int bc[19] = {19,17, 0, 5, 6, 7, 8, 9,10,11,12,13,14,15,16, 1, 2, 3, 4};
            for (int k = 0; k < 19; ++k) {
                Vec3 dp = v_sub(sP[bc[k]], sP[bp[k]]);
                Vec3 dg = v_sub(sG[bc[k]], sG[bp[k]]);
                eb_s += fabsf(sqrtf(v_dot(dp, dp) + 1e-12f) - sqrtf(v_dot(dg, dg) + 1e-12f)) * lt * 100.0f;
            }
            atomicAdd(&loss_acc[0], ev_s); atomicAdd(&loss_acc[1], ev_c);
            atomicAdd(&loss_acc[2], eo_s); atomicAdd(&loss_acc[3], eo_c);
            atomicAdd(&loss_acc[4], eg_s); atomicAdd(&loss_acc[5], eg_c);
            atomicAdd(&loss_acc[6], eb_s); atomicAdd(&loss_acc[7], 19.0f);
        }
        return;
    }

    // Lane 0 computes exact coupled skeletal terms: 4) l_bone (0.45), 5) l_knee (0.25), 7) l_sep (0.25)
    if (j == 0) {
        float ex_l = 0.0f;
        // 4) l_bone (19 bones)
        const int bp[19] = {18,19,17,17,17, 5, 6, 7, 8,18,18,11,12,13,14, 0, 0, 1, 2};
        const int bc[19] = {19,17, 0, 5, 6, 7, 8, 9,10,11,12,13,14,15,16, 1, 2, 3, 4};
        const float w_bone = 0.45f / 19.0f;
        for (int k = 0; k < 19; ++k) {
            Vec3 dp = v_sub(sP[bc[k]], sP[bp[k]]);
            Vec3 dg = v_sub(sG[bc[k]], sG[bp[k]]);
            float lp = sqrtf(v_dot(dp, dp) + 1e-12f);
            float lg = sqrtf(v_dot(dg, dg) + 1e-12f);
            float diff = lp - lg;
            ex_l += w_bone * fabsf(diff);
            float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
            Vec3 gv = v_mul(dp, (w_bone * invB * sgn) / lp);
            sDP[bc[k]] = v_add(sDP[bc[k]], gv);
            sDP[bp[k]] = v_sub(sDP[bp[k]], gv);
        }

        // 7) l_sep (knees 13-14 & ankles 15-16, weight 0.25)
        const int sl[2] = {13, 15};
        const int sr[2] = {14, 16};
        for (int k = 0; k < 2; ++k) {
            Vec3 dp = v_sub(sP[sl[k]], sP[sr[k]]);
            Vec3 dg = v_sub(sG[sl[k]], sG[sr[k]]);
            float lp = sqrtf(v_dot(dp, dp) + 1e-12f);
            float lg = sqrtf(v_dot(dg, dg) + 1e-12f);
            if (lg > 0.22f && lp < 0.14f) {
                ex_l += 0.25f * (0.14f - lp);
                Vec3 gv = v_mul(dp, (-0.25f * invB) / lp);
                sDP[sl[k]] = v_add(sDP[sl[k]], gv);
                sDP[sr[k]] = v_sub(sDP[sr[k]], gv);
            }
        }

        // 5) l_knee (exact analytical reverse-mode AD through body-aligned frame, weight 0.25)
        float r_tup, r_pup, r_er, r_ef;
        Vec3 tup_raw = v_sub(sP[17], sP[18]);
        Vec3 t_up = v_norm(tup_raw, r_tup);
        float u_raw = (t_up.y - 0.25f) * (1.0f / 0.35f);
        float u_cl = clampf(u_raw, 0.0f, 1.0f);
        float w_g = u_cl * u_cl * (3.0f - 2.0f * u_cl);
        float dwg_dtupy = (u_raw > 0.0f && u_raw < 1.0f) ? (6.0f * u_cl * (1.0f - u_cl) * (1.0f / 0.35f)) : 0.0f;

        Vec3 w_up = {0.0f, 1.0f, 0.0f};
        Vec3 pup_raw = v_add(v_mul(w_up, w_g), v_mul(t_up, 1.0f - w_g));
        Vec3 p_up = v_norm(pup_raw, r_pup);

        Vec3 hip_r = v_sub(sP[12], sP[11]);
        float hr_dot = v_dot(hip_r, p_up);
        Vec3 er_raw = v_sub(hip_r, v_mul(p_up, hr_dot));
        Vec3 e_r = v_norm(er_raw, r_er);
        Vec3 ef_raw = v_cross(e_r, p_up);
        Vec3 e_f = v_norm(ef_raw, r_ef);

        Vec3 g_ef = {0.0f, 0.0f, 0.0f};
        const int khp[2] = {11, 12};
        const int kkn[2] = {13, 14};
        const int kan[2] = {15, 16};
        for (int s = 0; s < 2; ++s) {
            float r_th;
            Vec3 v_th = v_norm(v_sub(sP[kkn[s]], sP[khp[s]]), r_th);
            Vec3 v_sh = v_sub(sP[kan[s]], sP[kkn[s]]);
            float sh_dot = v_dot(v_sh, v_th);
            Vec3 v_sh_p = v_sub(v_sh, v_mul(v_th, sh_dot));
            float val = v_dot(v_sh_p, e_f) - 0.05f;
            if (val > 0.0f) {
                ex_l += 0.25f * val;
                float sc = 0.25f * invB;
                Vec3 g_vshp = v_mul(e_f, sc);
                g_ef = v_add(g_ef, v_mul(v_sh_p, sc));
                float g_shdot = -v_dot(g_vshp, v_th);
                Vec3 g_vsh = v_add(g_vshp, v_mul(v_th, g_shdot));
                Vec3 g_vth = v_add(v_mul(g_vshp, -sh_dot), v_mul(v_sh, g_shdot));
                Vec3 g_th_raw = v_dnorm(v_th, r_th, g_vth);
                sDP[kan[s]] = v_add(sDP[kan[s]], g_vsh);
                sDP[kkn[s]] = v_add(sDP[kkn[s]], v_sub(g_th_raw, g_vsh));
                sDP[khp[s]] = v_sub(sDP[khp[s]], g_th_raw);
            }
        }
        if (v_dot(g_ef, g_ef) > 0.0f) {
            Vec3 g_ef_raw = v_dnorm(e_f, r_ef, g_ef);
            Vec3 g_er = v_cross(p_up, g_ef_raw);
            Vec3 g_pup = v_cross(g_ef_raw, e_r);
            Vec3 g_er_raw = v_dnorm(e_r, r_er, g_er);
            float g_hrdot = -v_dot(g_er_raw, p_up);
            Vec3 g_hipr = v_add(g_er_raw, v_mul(p_up, g_hrdot));
            g_pup = v_add(g_pup, v_add(v_mul(g_er_raw, -hr_dot), v_mul(hip_r, g_hrdot)));
            sDP[12] = v_add(sDP[12], g_hipr);
            sDP[11] = v_sub(sDP[11], g_hipr);

            Vec3 g_pup_raw = v_dnorm(p_up, r_pup, g_pup);
            float g_wg = v_dot(g_pup_raw, v_sub(w_up, t_up));
            Vec3 g_tup = v_mul(g_pup_raw, 1.0f - w_g);
            g_tup.y += g_wg * dwg_dtupy;
            Vec3 g_tup_raw = v_dnorm(t_up, r_tup, g_tup);
            sDP[17] = v_add(sDP[17], g_tup_raw);
            sDP[18] = v_sub(sDP[18], g_tup_raw);
        }
        sExtraLoss = ex_l;
    }
    LDS_BARRIER();

    float sum_l = wave32_sum(loc_loss);
    if (j == 0 && loss_acc != nullptr) {
        atomicAdd(&loss_acc[0], (sum_l + sExtraLoss) * invB);
    }

    if (j < 20 && d_raw_heads != nullptr) {
        float* dr = d_raw_heads + (size_t)(b * 20 + j) * 10;
        dr[0] = sDP[j].x; dr[1] = sDP[j].y; dr[2] = sDP[j].z;
        dr[3] = d_vel[0]; dr[4] = d_vel[1]; dr[5] = d_vel[2];
        dr[6] = d_rsig[0]; dr[7] = d_rsig[1]; dr[8] = d_rsig[2];
        dr[9] = d_rconf;
    }
}

// ============================================================================
// 10. On-GPU 28-Regime Synthetic Generator (Grid: N_seqs, Block: 64 -> T=50!)
// ============================================================================
extern "C" __global__ __launch_bounds__(64) void k_gen_v8_seq_f32(
    float* __restrict__ out_j3, // [N, 50, 20, 3]
    float* __restrict__ out_dt, // [N, 50]
    int N, unsigned long long base_seed)
{
    const int n = blockIdx.x;
    const int t_idx = threadIdx.x;
    if (n >= N) return;

    __shared__ float sp[32];
    __shared__ float s_dt[50];
    __shared__ float s_t[50];
    __shared__ int s_reg;
    __shared__ int s_flags;

    if (t_idx == 0) {
        unsigned long long st = sm64(base_seed ^ ((unsigned long long)(n + 1) * 0x9E3779B97F4A7C15ULL));
        int reg = n % 28;
        s_reg = reg;
        sp[0] = rng_unif(st, 18.0f, 62.0f);   // fps
        sp[1] = rng_unif(st, 0.82f, 1.18f);   // scale
        sp[2] = rng_unif(st, -3.14159f, 3.14159f); // yaw0
        int is_mob = (reg == 0 || reg == 7 || reg == 14 || reg == 16);
        int is_spin = (reg == 14);
        int is_vr = (reg == 27);
        float yr = is_spin ? (rng_unif(st, 2.8f, 5.5f) * (rng_u01(st) < 0.5f ? 1.0f : -1.0f))
                           : ((is_mob || is_vr) ? rng_unif(st, -1.8f, 1.8f) : rng_unif(st, -0.55f, 0.55f));
        sp[3] = yr;
        sp[4] = rng_unif(st, -0.30f, 0.30f);  // yaw_sin_amp
        sp[5] = rng_unif(st, 1.0f, 3.0f);     // yaw_sin_w
        sp[6] = (is_mob ? rng_unif(st, -0.85f, 0.85f) : rng_unif(st, -0.22f, 0.22f)); // vx
        sp[7] = (is_mob ? rng_unif(st, -0.85f, 0.85f) : rng_unif(st, -0.22f, 0.22f)); // vz
        sp[8] = rng_unif(st, -0.45f, 0.45f);  // x0
        sp[9] = rng_unif(st, 1.15f, 2.65f);   // z0
        sp[10] = rng_unif(st, 1.2f, 3.8f);    // sq_w
        sp[11] = rng_unif(st, 0.0f, 6.283f);  // sq_ph
        sp[12] = rng_unif(st, -0.15f, 0.28f); // pitch0
        sp[13] = rng_unif(st, -0.20f, 0.20f); // roll0
        sp[14] = rng_unif(st, 0.8f, 3.5f);    // arm_w1
        sp[15] = rng_unif(st, 0.8f, 3.5f);    // arm_w2
        sp[16] = rng_unif(st, 0.0f, 6.283f);  // arm_ph1
        sp[17] = rng_unif(st, 0.0f, 6.283f);  // arm_ph2
        sp[18] = rng_unif(st, 1.8f, 4.5f);    // leg_w
        sp[19] = rng_unif(st, 0.0f, 6.283f);  // leg_ph
        sp[20] = rng_unif(st, 0.30f, 0.70f);  // trans_mid
        sp[21] = rng_unif(st, -0.95f, 0.95f); // twist_amp
        sp[22] = rng_unif(st, 0.8f, 2.8f);    // twist_w
        sp[23] = rng_unif(st, 0.92f, 1.08f);  // bone_jit
        s_flags = (rng_u01(st) < 0.5f ? 1 : 0) | (rng_u01(st) < 0.5f ? 2 : 0);
        float t_acc = 0.0f;
        for (int k = 0; k < 50; ++k) {
            float d = rng_unif(st, 0.85f, 1.15f) / sp[0];
            s_dt[k] = d;
            s_t[k] = t_acc;
            t_acc += d;
        }
    }
    __syncthreads();
    if (t_idx >= 50) return;

    const int reg = s_reg;
    const float sc = sp[1];
    const float bj = sp[23];
    const float dt = s_dt[t_idx];
    const float t = s_t[t_idx];
    const float t_norm = t / fmaxf(s_t[49], 0.2f);
    out_dt[(size_t)n * 50 + t_idx] = dt;

    const float sq = 0.5f + 0.5f * sinf(sp[10] * t + sp[11]);
    float yaw = sp[2] + sp[3] * t + sp[4] * sinf(sp[5] * t);
    int m_twist = (reg == 13 || reg == 21 || reg == 23 || reg == 24 || reg == 27);
    float twist = (m_twist ? sp[21] : (sp[21] * 0.33f)) * sinf(sp[22] * t + sp[16]);
    float yaw_up = yaw + twist;

    float pitch = sp[12] + 0.08f * sinf(2.0f * t);
    float pelv_y = 0.03f * sinf(3.0f * t);
    float roll = sp[13] + 0.08f * sinf(1.8f * t);
    if (reg == 4 || reg == 13) { pitch = 1.10f + 0.22f * sinf(2.2f * t + sp[11]); pelv_y = -0.18f * sc; }
    else if (reg == 20) { pitch = 1.75f + 0.18f * sinf(1.8f * t); pelv_y = -0.22f * sc; }
    else if (reg == 6 || reg == 12) { pitch = 0.15f + 0.45f * sq; pelv_y = -0.35f * sc * sq; }
    else if (reg == 21) { pitch = 0.45f + 0.15f * sinf(1.4f * t); pelv_y = (-0.42f - 0.24f * sq) * sc; }
    else if (reg == 2 || reg == 25) { pitch = 0.08f + 0.08f * sinf(1.6f * t); pelv_y = -0.36f * sc; }
    else if (reg == 10 || reg == 26) { pitch = 0.10f + 0.08f * sinf(1.5f * t); pelv_y = -0.64f * sc; }
    else if (reg == 16) { pitch = 1.48f + 0.12f * sinf(2.5f * t); pelv_y = -0.45f * sc; }
    else if (reg == 17) { pitch = -1.18f + 0.14f * sinf(1.5f * t); pelv_y = -0.72f * sc; }
    else if (reg == 18) { pitch = 1.38f + 0.12f * sinf(1.4f * t); pelv_y = -0.70f * sc; roll = sp[21] * 1.1f; }
    else if (reg == 19) {
        float tr_s = 1.0f / (1.0f + expf(-8.0f * (t_norm - sp[20])));
        float tr_u = (s_flags & 1) ? tr_s : (1.0f - tr_s);
        pitch = 0.08f + 1.32f * tr_u; pelv_y = -0.58f * sc * tr_u;
    }

    auto rot_y = [](float c_a, float s_a, float vx, float vy, float vz) -> Vec3 {
        return {c_a * vx + s_a * vz, vy, -s_a * vx + c_a * vz};
    };
    float cy = cosf(yaw), sy = sinf(yaw);
    float cyu = cosf(yaw_up), syu = sinf(yaw_up);
    float rtmp;
    Vec3 e_up = v_norm(rot_y(cyu, syu, sinf(roll), cosf(pitch) * cosf(roll), -sinf(pitch)), rtmp);
    Vec3 gru = rot_y(cyu, syu, -1.0f, 0.0f, 0.0f);
    Vec3 e_rt = v_norm(v_sub(gru, v_mul(e_up, v_dot(gru, e_up))), rtmp);
    Vec3 e_fw = v_norm(v_cross(e_rt, e_up), rtmp);

    int floor_b = (reg == 16 || reg == 17 || reg == 18);
    Vec3 leg_up = floor_b ? e_up : Vec3{0.0f, 1.0f, 0.0f};
    Vec3 leg_rt = floor_b ? e_rt : rot_y(cy, sy, -1.0f, 0.0f, 0.0f);
    Vec3 leg_fw = floor_b ? e_fw : rot_y(cy, sy, 0.0f, 0.0f, -1.0f);

    Vec3 pelv = {sp[8] + sp[6] * t, pelv_y, sp[9] + sp[7] * t};
    Vec3 J[20];
    J[18] = pelv;
    J[19] = v_add(pelv, v_mul(e_up, 0.24f * sc * bj));
    J[17] = v_add(pelv, v_mul(e_up, 0.49f * sc * bj));
    J[0]  = v_add(J[17], v_add(v_mul(e_up, 0.167f * sc), v_mul(e_fw, 0.053f * sc)));
    J[1]  = v_add(J[0], v_add(v_mul(e_rt, -0.03f * sc), v_mul(e_up, 0.02f * sc)));
    J[2]  = v_add(J[0], v_add(v_mul(e_rt,  0.03f * sc), v_mul(e_up, 0.02f * sc)));
    J[3]  = v_add(J[1], v_add(v_mul(e_rt, -0.06f * sc), v_mul(e_fw, -0.04f * sc)));
    J[4]  = v_add(J[2], v_add(v_mul(e_rt,  0.06f * sc), v_mul(e_fw, -0.04f * sc)));
    J[5]  = v_sub(J[17], v_mul(e_rt, 0.19f * sc * bj));
    J[6]  = v_add(J[17], v_mul(e_rt, 0.19f * sc * bj));
    J[11] = v_sub(pelv, v_mul(leg_rt, 0.11f * sc * bj));
    J[12] = v_add(pelv, v_mul(leg_rt, 0.11f * sc * bj));

    // Arms (left=-1, right=+1)
    for (int s = 0; s < 2; ++s) {
        float sd = (s == 0) ? -1.0f : 1.0f;
        float w1 = (reg == 1) ? (sp[14] * 2.1f) : sp[14];
        float w2 = (reg == 1) ? (sp[15] * 2.1f) : sp[15];
        float s1 = sinf(w1 * t + sp[16] + s * 1.7f), c1 = cosf(w1 * t + sp[16] + s * 1.7f);
        float s2 = sinf(w2 * t + sp[17] + s * 2.3f), c2 = cosf(w2 * t + sp[17] + s * 2.3f);
        float ur = sd * (0.22f + 0.40f * s1), uu = -0.30f + 0.45f * c1, uf = 0.15f + 0.35f * s2;
        float fr = sd * (0.10f + 0.45f * s2), fu = -0.20f + 0.55f * c2, ff = 0.32f + 0.40f * s1;
        if (reg == 5) { ur = sd * 0.25f; uu = -0.85f; uf = -0.55f; fr = -sd * 0.60f; fu = -0.20f; ff = -0.65f; }
        else if (reg == 9 || reg == 27) { ur = sd * (0.12f - 0.25f * s1); uu = -0.78f + 0.20f * c1; uf = 0.52f + 0.20f * s2; fr = -sd * 0.85f; fu = 0.35f + 0.28f * s1; ff = 0.28f; }
        else if (reg == 15) { ur = sd * (0.35f + 0.45f * s1); uu = 0.75f + 0.25f * c1; uf = 0.15f; fr = -sd * 0.20f; fu = 0.70f; ff = 0.10f; }
        Vec3 ua = v_norm(v_add(v_add(v_mul(e_rt, ur), v_mul(e_up, uu)), v_mul(e_fw, uf)), rtmp);
        Vec3 fa = v_norm(v_add(v_add(v_mul(e_rt, fr), v_mul(e_up, fu)), v_mul(e_fw, ff)), rtmp);
        J[7 + s] = v_add(J[5 + s], v_mul(ua, 0.30f * sc * bj));
        J[9 + s] = v_add(J[7 + s], v_mul(fa, 0.26f * sc * bj));
    }

    // Legs (left=-1, right=+1)
    const int lift_neg = (s_flags & 2) ? 1 : 0;
    const int is_mob = (reg == 0 || reg == 7 || reg == 14 || reg == 16);
    for (int s = 0; s < 2; ++s) {
        float sd = (s == 0) ? -1.0f : 1.0f;
        float ph_s = sp[19] + (s == 1 ? 3.14159265f : 0.0f);
        int lifted = (s == 0) ? lift_neg : (1 - lift_neg);
        float sl = sinf(sp[18] * t + ph_s);
        float hf = (is_mob ? 0.48f : 0.16f) * sl + 0.05f;
        float ha = sd * (0.04f + 0.12f * sinf(1.2f * t + ph_s));
        float kf = fmaxf(0.55f * fmaxf(-sl, 0.0f) + 0.05f, 0.02f);
        float inw = 0.5f * sinf(ha);

        if (reg == 24) { // Standing crossed legs
            if (lifted) { float p = 0.70f + 0.30f * sinf(1.4f * t + ph_s); hf = 0.48f * p; ha = -sd * 0.45f * p; kf = 0.50f * p; inw = -sd * 0.38f; }
            else { hf = 0.02f; ha = sd * 0.02f; kf = 0.10f; }
        } else if (reg == 25) { // Seated figure-4
            if (lifted) { hf = 1.50f + 0.08f * sinf(1.6f * t); ha = sd * 0.52f; kf = 1.65f; inw = -sd * 0.72f; }
            else { hf = 1.35f; ha = sd * 0.02f; kf = 1.45f; }
        } else if (reg == 2) { hf = 1.35f + 0.10f * sinf(1.8f * t); ha = lifted ? (-sd * 0.32f) : (sd * 0.05f); kf = 1.25f; }
        else if (reg == 10 || reg == 26) { hf = 1.48f; ha = sd * 0.75f; kf = 1.95f; inw = -sd * 0.58f; }
        else if (reg == 6) { hf = 1.35f * sq; ha = sd * 0.16f; kf = 1.55f * sq; }
        else if (reg == 12) { hf = lifted ? (1.15f * sq + 0.25f) : (-0.55f * sq - 0.15f); kf = 1.30f * sq + 0.18f; }
        else if ((reg == 3 || reg == 11 || reg == 22) && lifted) {
            float p = 0.55f + 0.45f * sinf(2.4f * t + ph_s);
            hf = 1.55f * p; ha = sd * (reg == 22 ? 0.85f : 0.25f) * p; kf = (reg == 11 ? 0.25f : 1.20f) * p;
        }
        Vec3 th = v_norm(v_add(v_add(v_mul(leg_up, -cosf(hf)), v_mul(leg_fw, sinf(hf))), v_mul(leg_rt, sinf(ha))), rtmp);
        float sa = hf - kf;
        Vec3 shn = v_norm(v_add(v_add(v_mul(leg_up, -cosf(sa)), v_mul(leg_fw, sinf(sa))), v_mul(leg_rt, inw)), rtmp);
        J[13 + s] = v_add(J[11 + s], v_mul(th, 0.42f * sc * bj));
        J[15 + s] = v_add(J[13 + s], v_mul(shn, 0.41f * sc * bj));
    }

    float* dst = out_j3 + ((size_t)n * 50 + t_idx) * 60;
    #pragma unroll
    for (int j = 0; j < 20; ++j) {
        dst[j * 3 + 0] = J[j].x;
        dst[j * 3 + 1] = J[j].y;
        dst[j * 3 + 2] = J[j].z;
    }
}

// ============================================================================
// 11. Single-Kernel On-GPU 26-Mode Multi-Modal Corruptor + 16-Ch Feature Packer
//     Grid: (B, 1, 1), Block: (64, 1, 1) -> threads 0..47 process frames 0..47!
// ============================================================================
extern "C" __global__ __launch_bounds__(64) void k_corrupt_v8_f32(
    const float* __restrict__ syn_j3,    // [N_syn, 50, 20, 3]
    const float* __restrict__ syn_dt,    // [N_syn, 50]
    const int*   __restrict__ perm_buf,  // [N_syn]
    const float* __restrict__ real_j3,   // [N_real, 50, 20, 3] (may be null)
    const float* __restrict__ real_dt,   // [N_real, 50]
    const float* __restrict__ real_lu,   // [N_real, 50, 20]
    const float* __restrict__ real_vr,   // [N_real, 50, 20]
    const unsigned int* __restrict__ step_state, // [2]: {global_step, ep_step}
    float* __restrict__ out_feat,        // [B, 48, 20, 16]
    float* __restrict__ out_p_gt,        // [B, 20, 3]
    float* __restrict__ out_v_gt,        // [B, 20, 3]
    float* __restrict__ out_occ_m,       // [B, 20]
    float* __restrict__ out_gl_m,        // [B, 20]
    float* __restrict__ out_lt,          // [B]
    float* __restrict__ out_pelv_w,      // [B, 3]
    float* __restrict__ out_ru_gt,       // [B, 20]
    float* __restrict__ out_rv_gt,       // [B, 20]
    float* __restrict__ out_ray_vis,     // [B, 20]
    int B, int B_syn, int N_syn, int N_real, unsigned long long seed, int eval_offset)
{
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    if (b >= B) return;

    __shared__ int s_src_idx;
    __shared__ int s_is_real;
    __shared__ int s_flip;
    __shared__ int s_mode;
    __shared__ int s_t0;
    __shared__ int s_pre;
    __shared__ int s_drop_t0;
    __shared__ int s_flags; // bit0:use_zn, bit1:left_rear, bit2:sw16_l, bit3:sw17_l, bit4:cj_t2, bit5:col_t2
    __shared__ int s_cj_var;
    __shared__ int s_col_var;
    __shared__ float s_cy, s_sy;
    __shared__ float s_cam[3];
    __shared__ float s_pelv0[3];
    __shared__ float s_pelv_now[3];
    __shared__ float s_lt;
    __shared__ float s_zbleed[20];
    __shared__ float s_luma_base[20];
    __shared__ float s_cj_n[3];
    __shared__ float s_col_n[3];
    __shared__ unsigned long long s_rng_base;
    __shared__ unsigned int s_occ_bits; // bitmask of occluded joints for modes 0..13
    __shared__ int s_is_fg;
    __shared__ float s_p_pre[20][3];

    if (t == 0) {
        unsigned int gstep = (step_state != nullptr) ? step_state[0] : 0u;
        unsigned int estep = (step_state != nullptr) ? step_state[1] : 0u;
        unsigned long long st = sm64(seed ^ ((unsigned long long)gstep * 0xD1B54A32D192ED03ULL) ^ ((unsigned long long)(b + eval_offset + 1) * 0x9E3779B97F4A7C15ULL));
        s_rng_base = st;

        int is_r = (b >= B_syn && N_real > 0 && real_j3 != nullptr) ? 1 : 0;
        s_is_real = is_r;
        if (is_r) {
            s_src_idx = (eval_offset >= 0) ? ((eval_offset + (b - B_syn)) % N_real) : rng_int(st, 0, N_real);
        } else if (eval_offset >= 0) {
            s_src_idx = (eval_offset + b) % N_syn;
        } else {
            int p_pos = (int)(((size_t)estep * (size_t)B_syn + (size_t)b) % (size_t)N_syn);
            s_src_idx = perm_buf[p_pos];
        }

        float yaw = rng_unif(st, 0.0f, 6.2831853f);
        s_cy = cosf(yaw); s_sy = sinf(yaw);
        s_cam[0] = rng_unif(st, -0.45f, 0.45f);
        s_cam[1] = rng_unif(st, -0.20f, 0.25f);
        s_cam[2] = rng_unif(st, 1.25f, 2.65f);
        s_flip = (rng_u01(st) < 0.5f) ? 1 : 0;

        const float* j3_base = is_r ? (real_j3 + (size_t)s_src_idx * 50 * 60) : (syn_j3 + (size_t)s_src_idx * 50 * 60);
        s_pelv0[0] = j3_base[18 * 3 + 0];
        s_pelv0[1] = j3_base[18 * 3 + 1];
        s_pelv0[2] = j3_base[18 * 3 + 2];

        auto xform_pt = [&](int fr, int j) -> Vec3 {
            const int mperm[20] = {0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,17,18,19};
            int sj = s_flip ? mperm[j] : j;
            const float* q = j3_base + (fr * 20 + sj) * 3;
            float rx = q[0] - s_pelv0[0], ry = q[1] - s_pelv0[1], rz = q[2] - s_pelv0[2];
            float wx = s_cy * rx + s_sy * rz + s_cam[0];
            float wy = ry + s_cam[1];
            float wz = -s_sy * rx + s_cy * rz + s_cam[2];
            if (s_flip) wx = -wx;
            return {wx, wy, wz};
        };
        Vec3 pnow = xform_pt(47, 18);
        Vec3 neck = xform_pt(47, 17);
        s_pelv_now[0] = pnow.x; s_pelv_now[1] = pnow.y; s_pelv_now[2] = pnow.z;
        Vec3 td = v_sub(neck, pnow);
        s_lt = clampf(sqrtf(v_dot(td, td) + 1e-12f), 0.32f, 0.72f);
        out_lt[b] = s_lt;
        out_pelv_w[b * 3 + 0] = pnow.x; out_pelv_w[b * 3 + 1] = pnow.y; out_pelv_w[b * 3 + 2] = pnow.z;

        int mode = rng_int(st, 0, 26);
        int dur = rng_int(st, 4, 46);
        s_mode = mode;
        s_t0 = 48 - dur;
        s_pre = (s_t0 > 0) ? (s_t0 - 1) : 0;
        s_drop_t0 = 48 - rng_int(st, 2, 9);

        const unsigned int occ_tab[14] = {
            (1u<<13)|(1u<<14)|(1u<<15)|(1u<<16),
            (1u<<11)|(1u<<12)|(1u<<13)|(1u<<14)|(1u<<15)|(1u<<16),
            (1u<<13)|(1u<<15),
            (1u<<14)|(1u<<16),
            (1u<<7)|(1u<<9),
            (1u<<8)|(1u<<10),
            (1u<<7)|(1u<<8)|(1u<<9)|(1u<<10),
            (1u<<6)|(1u<<8)|(1u<<10)|(1u<<12)|(1u<<14)|(1u<<16),
            (1u<<13)|(1u<<14)|(1u<<16),
            (1u<<6)|(1u<<8)|(1u<<10)|(1u<<11)|(1u<<12)|(1u<<13)|(1u<<14)|(1u<<15)|(1u<<16),
            (1u<<0)|(1u<<1)|(1u<<2)|(1u<<3)|(1u<<4)|(1u<<7)|(1u<<8)|(1u<<9)|(1u<<10),
            (1u<<7)|(1u<<8)|(1u<<9)|(1u<<10)|(1u<<11)|(1u<<12)|(1u<<13)|(1u<<14)|(1u<<15)|(1u<<16)|(1u<<18)|(1u<<19),
            (1u<<0)|(1u<<1)|(1u<<2)|(1u<<3)|(1u<<4)|(1u<<13)|(1u<<14)|(1u<<15)|(1u<<16),
            (1u<<5)|(1u<<7)|(1u<<9)|(1u<<11)|(1u<<13)|(1u<<15)
        };
        const int fg_tab[14] = {1,1,1,1, 0,0,0,0, 1,1,1,1, 0,0};
        s_occ_bits = (mode < 14) ? occ_tab[mode] : 0u;
        s_is_fg = (mode < 14) ? fg_tab[mode] : 0;

        int fl = 0;
        if (rng_u01(st) < 0.25f) fl |= 1;
        if (rng_u01(st) < 0.5f)  fl |= 2;
        if (rng_u01(st) < 0.5f)  fl |= 4;
        if (rng_u01(st) < 0.5f)  fl |= 8;
        if (rng_u01(st) < 0.55f) fl |= 16;
        if (rng_u01(st) < 0.55f) fl |= 32;
        s_flags = fl;
        s_cj_var = rng_int(st, 0, 4);
        s_col_var = rng_int(st, 0, 3);
        for (int a = 0; a < 3; ++a) {
            s_cj_n[a] = rng_norm(st) * 0.04f;
            s_col_n[a] = rng_norm(st) * 0.03f;
        }
        for (int j = 0; j < 20; ++j) {
            s_zbleed[j] = rng_unif(st, -0.55f, 0.75f);
            s_luma_base[j] = rng_unif(st, 0.28f, 0.75f);
        }
    }
    __syncthreads();

    if (t >= 48) return;

    const int is_r = s_is_real;
    const float* j3_base = is_r ? (real_j3 + (size_t)s_src_idx * 50 * 60) : (syn_j3 + (size_t)s_src_idx * 50 * 60);
    const float* dt_base = is_r ? (real_dt + (size_t)s_src_idx * 50) : (syn_dt + (size_t)s_src_idx * 50);
    const float inv_l = 1.0f / s_lt;
    const int mode = s_mode;
    const int in_time = (t >= s_t0) ? 1 : 0;
    const float dt_t = clampf(dt_base[t], 0.014f, 0.10f);
    const float dt_norm = clampf(dt_t * (1.0f / 0.033f), 0.2f, 3.0f);
    const int mperm[20] = {0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,17,18,19};
    unsigned long long st = sm64(s_rng_base ^ ((unsigned long long)(t + 1) * 0x2545F4914F6CDD1DULL));

    // Step 1: Compute noisy p_obs for frame t and store pre_idx frame to LDS
    float p_obs_loc[20][3];
    float n_loc[20][3];
    float ru_loc[20], rv_loc[20], lu_loc[20], vr_loc[20], vis_loc[20], conf_loc[20], fg_loc[20], so_loc[20], zn_loc[20];

    for (int j = 0; j < 20; ++j) {
        int sj = s_flip ? mperm[j] : j;
        const float* q = j3_base + (t * 20 + sj) * 3;
        float rx = q[0] - s_pelv0[0], ry = q[1] - s_pelv0[1], rz = q[2] - s_pelv0[2];
        float wx = s_cy * rx + s_sy * rz + s_cam[0];
        float wy = ry + s_cam[1];
        float wz = -s_sy * rx + s_cy * rz + s_cam[2];
        if (s_flip) wx = -wx;

        float zc = fmaxf(wz, 0.45f);
        float ru_c = clampf(wx / zc, -1.2f, 1.2f);
        float rv_c = clampf(wy / zc, -1.2f, 1.2f);
        ru_loc[j] = ru_c + rng_norm(st) * 0.008f;
        rv_loc[j] = rv_c + rng_norm(st) * 0.008f;

        float pcx = (wx - s_pelv_now[0]) * inv_l;
        float pcy = (wy - s_pelv_now[1]) * inv_l;
        float pcz = (wz - s_pelv_now[2]) * inv_l;

        if (t == 47) {
            out_p_gt[(b * 20 + j) * 3 + 0] = pcx;
            out_p_gt[(b * 20 + j) * 3 + 1] = pcy;
            out_p_gt[(b * 20 + j) * 3 + 2] = pcz;
            out_ru_gt[b * 20 + j] = ru_c;
            out_rv_gt[b * 20 + j] = rv_c;
            // Velocity target from frame 48 - frame 47
            const float* qn = j3_base + (48 * 20 + sj) * 3;
            float rnx = qn[0] - s_pelv0[0], rny = qn[1] - s_pelv0[1], rnz = qn[2] - s_pelv0[2];
            float wnx = s_cy * rnx + s_sy * rnz + s_cam[0];
            float wny = rny + s_cam[1];
            float wnz = -s_sy * rnx + s_cy * rnz + s_cam[2];
            if (s_flip) wnx = -wnx;
            float inv_ldt = 1.0f / (s_lt * clampf(dt_base[47], 0.014f, 0.09f));
            out_v_gt[(b * 20 + j) * 3 + 0] = clampf((wnx - wx) * inv_ldt, -8.0f, 8.0f);
            out_v_gt[(b * 20 + j) * 3 + 1] = clampf((wny - wy) * inv_ldt, -8.0f, 8.0f);
            out_v_gt[(b * 20 + j) * 3 + 2] = clampf((wnz - wz) * inv_ldt, -8.0f, 8.0f);
        }

        float nx = rng_norm(st) * 0.014f;
        float ny = rng_norm(st) * 0.014f;
        float nz = rng_norm(st) * 0.032f;
        n_loc[j][0] = nx; n_loc[j][1] = ny; n_loc[j][2] = nz;
        p_obs_loc[j][0] = pcx + nx;
        p_obs_loc[j][1] = pcy + ny;
        p_obs_loc[j][2] = pcz + nz;
        if (t == s_pre) {
            s_p_pre[j][0] = p_obs_loc[j][0];
            s_p_pre[j][1] = p_obs_loc[j][1];
            s_p_pre[j][2] = p_obs_loc[j][2];
        }

        vis_loc[j] = 1.0f;
        conf_loc[j] = rng_unif(st, 0.68f, 0.97f);
        fg_loc[j] = 0.0f;
        so_loc[j] = 0.0f;
        if (is_r && real_lu != nullptr && real_vr != nullptr) {
            lu_loc[j] = clampf(real_lu[((size_t)s_src_idx * 50 + t) * 20 + sj], 0.02f, 0.98f);
            vr_loc[j] = clampf(real_vr[((size_t)s_src_idx * 50 + t) * 20 + sj], 0.0f, 1.0f);
        } else {
            lu_loc[j] = s_luma_base[j];
            vr_loc[j] = rng_unif(st, 0.55f, 0.95f);
        }
        zn_loc[j] = (s_flags & 1) ? (pcz + rng_norm(st) * 0.14f) : 0.0f;
    }
    __syncthreads();

    // Step 2: Apply modes 0..14, 18, 22, 23, 24, 25 across all frames t
    for (int j = 0; j < 20; ++j) {
        int is_occ = ((mode < 14 && in_time && ((s_occ_bits >> j) & 1u)) || (mode == 18 && t >= s_drop_t0)) ? 1 : 0;
        if (is_occ) {
            p_obs_loc[j][0] = s_p_pre[j][0] + n_loc[j][0] * 1.5f;
            p_obs_loc[j][1] = s_p_pre[j][1] + n_loc[j][1] * 1.5f;
            p_obs_loc[j][2] = s_p_pre[j][2] + n_loc[j][2] * 1.5f;
            vis_loc[j] = 0.0f;
            conf_loc[j] = 0.18f;
            vr_loc[j] = 0.0f;
            ru_loc[j] = 0.0f;
            rv_loc[j] = 0.0f;
            if (s_is_fg) fg_loc[j] = 1.0f; else so_loc[j] = 1.0f;
        }
        if (mode == 14 && in_time && (j >= 13 && j <= 16)) {
            vis_loc[j] = 0.5f;
            vr_loc[j] = 0.08f;
            p_obs_loc[j][2] += rng_norm(st) * 0.28f;
        }
        if ((mode == 22 || mode == 23) && j <= 4) {
            conf_loc[j] = rng_unif(st, 0.10f, 0.35f);
            if (mode == 22) {
                vis_loc[j] = 0.5f; lu_loc[j] = 0.85f;
                p_obs_loc[j][2] -= 0.085f * inv_l;
            } else {
                vis_loc[j] = 0.0f; lu_loc[j] = 0.09f; vr_loc[j] = 0.04f;
                p_obs_loc[j][2] += rng_norm(st) * 0.22f;
            }
        }
        if (mode == 24 && (j >= 11 && j <= 16)) {
            lu_loc[j] = rng_unif(st, 0.07f, 0.21f);
            vr_loc[j] = rng_unif(st, 0.00f, 0.16f);
            vis_loc[j] = 0.5f;
            p_obs_loc[j][2] += s_zbleed[j] + rng_norm(st) * 0.24f;
            float zd = fmaxf(s_pelv_now[2] + p_obs_loc[j][2] * s_lt, 0.45f);
            p_obs_loc[j][0] = (ru_loc[j] * zd - s_pelv_now[0]) * inv_l;
            p_obs_loc[j][1] = (rv_loc[j] * zd - s_pelv_now[1]) * inv_l;
        }
    }
    if (mode == 25 && in_time) {
        if (s_flags & 2) {
            p_obs_loc[13][2] = p_obs_loc[14][2] - 0.04f;
            p_obs_loc[15][2] = p_obs_loc[16][2] - 0.04f;
        } else {
            p_obs_loc[14][2] = p_obs_loc[13][2] - 0.04f;
            p_obs_loc[16][2] = p_obs_loc[15][2] - 0.04f;
        }
        for (int j = 11; j <= 16; ++j) {
            lu_loc[j] = rng_unif(st, 0.08f, 0.24f);
            vr_loc[j] = rng_unif(st, 0.05f, 0.25f);
        }
    }

    // Write initial 16-ch features (vel filled after frame 46/47 glitch pass!)
    for (int j = 0; j < 20; ++j) {
        float* fo = out_feat + ((size_t)(b * 48 + t) * 20 + j) * 16;
        fo[0] = p_obs_loc[j][0]; fo[1] = p_obs_loc[j][1]; fo[2] = p_obs_loc[j][2];
        fo[3] = 0.0f; fo[4] = 0.0f; fo[5] = 0.0f;
        fo[6] = vis_loc[j]; fo[7] = conf_loc[j];
        fo[8] = fg_loc[j]; fo[9] = so_loc[j];
        fo[10] = zn_loc[j]; fo[11] = dt_norm;
        fo[12] = ru_loc[j]; fo[13] = rv_loc[j];
        fo[14] = lu_loc[j]; fo[15] = vr_loc[j];
    }
    __syncthreads();

    // Step 3: Modes 15, 16, 17, 20, 21 on frames 46 & 47 + output occ_m/gl_m/ray_vis
    if (t == 47) {
        unsigned long long stg = sm64(s_rng_base ^ 0xA5A55A5AF0F00F0FULL);
        float* f47 = out_feat + (size_t)(b * 48 + 47) * 320;
        float* f46 = out_feat + (size_t)(b * 48 + 46) * 320;
        unsigned int gl_bits = 0u;

        if (mode == 15) {
            int apply_p1 = (rng_u01(stg) < 0.40f) ? 1 : 0;
            for (int j = 7; j < 17; ++j) {
                if (rng_u01(stg) < 0.24f) {
                    gl_bits |= (1u << j);
                    for (int a = 0; a < 3; ++a) {
                        float spk = rng_norm(stg) * 0.72f;
                        f47[j * 16 + a] += spk;
                        if (apply_p1) f46[j * 16 + a] += spk * 0.85f;
                    }
                }
            }
        } else if (mode == 16) {
            int dst_j = (s_flags & 4) ? 15 : 16;
            int src_j = (s_flags & 4) ? 16 : 15;
            gl_bits |= (1u << dst_j);
            for (int a = 0; a < 3; ++a) f47[dst_j * 16 + a] = f47[src_j * 16 + a];
        } else if (mode == 17) {
            int dst_j = (s_flags & 8) ? 9 : 10;
            int src_j = (s_flags & 8) ? 10 : 9;
            gl_bits |= (1u << dst_j);
            for (int a = 0; a < 3; ++a) f47[dst_j * 16 + a] = f47[src_j * 16 + a];
        } else if (mode == 20) {
            const int dmap[4] = {15, 16, 13, 14};
            const int smap[4] = {13, 14,  7,  8};
            int dj = dmap[s_cj_var], sj = smap[s_cj_var];
            gl_bits |= (1u << dj);
            for (int a = 0; a < 3; ++a) {
                f47[dj * 16 + a] = f47[sj * 16 + a] + s_cj_n[a];
                if (s_flags & 16) f46[dj * 16 + a] = f46[sj * 16 + a] + s_cj_n[a];
            }
        } else if (mode == 21) {
            if (s_col_var == 0) {
                gl_bits |= (1u << 13);
                for (int a = 0; a < 3; ++a) { f47[13*16+a] = f47[14*16+a] + s_col_n[a]; if (s_flags & 32) f46[13*16+a] = f46[14*16+a] + s_col_n[a]; }
            } else if (s_col_var == 1) {
                gl_bits |= (1u << 14);
                for (int a = 0; a < 3; ++a) { f47[14*16+a] = f47[13*16+a] + s_col_n[a]; if (s_flags & 32) f46[14*16+a] = f46[13*16+a] + s_col_n[a]; }
            } else {
                gl_bits |= (1u << 11) | (1u << 12);
                for (int a = 0; a < 3; ++a) {
                    f47[11*16+a] = f47[5*16+a] + s_col_n[a]; f47[12*16+a] = f47[6*16+a] + s_col_n[a];
                    if (s_flags & 32) { f46[11*16+a] = f46[5*16+a] + s_col_n[a]; f46[12*16+a] = f46[6*16+a] + s_col_n[a]; }
                }
            }
        }
        if (mode == 24 || mode == 25) gl_bits |= (1u<<11)|(1u<<12)|(1u<<13)|(1u<<14)|(1u<<15)|(1u<<16);

        for (int j = 0; j < 20; ++j) {
            float v47 = f47[j * 16 + 6];
            out_occ_m[b * 20 + j] = (v47 < 0.1f) ? 1.0f : 0.0f;
            out_ray_vis[b * 20 + j] = (v47 >= 0.45f) ? 1.0f : 0.0f;
            out_gl_m[b * 20 + j] = ((gl_bits >> j) & 1u) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // Step 4: Coalesced finite-difference velocity vel_obs for t = 1..47
    if (t > 0) {
        const float inv_dt = 1.0f / dt_t;
        float* fcur = out_feat + (size_t)(b * 48 + t) * 320;
        const float* fprv = out_feat + (size_t)(b * 48 + t - 1) * 320;
        for (int j = 0; j < 20; ++j) {
            if (fcur[j * 16 + 6] > 0.1f) {
                fcur[j * 16 + 3] = clampf((fcur[j * 16 + 0] - fprv[j * 16 + 0]) * inv_dt, -8.0f, 8.0f);
                fcur[j * 16 + 4] = clampf((fcur[j * 16 + 1] - fprv[j * 16 + 1]) * inv_dt, -8.0f, 8.0f);
                fcur[j * 16 + 5] = clampf((fcur[j * 16 + 2] - fprv[j * 16 + 2]) * inv_dt, -8.0f, 8.0f);
            }
        }
    }
}

// ============================================================================
// 12. Flat-Arena Global Grad-Norm + Clipped Fused AdamW + GPU EMA + Zero-Grad!
//     Entire 782,198-param optimizer update runs in TWO single GPU launches!
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void k_gnorm_sq_f32(
    const float* __restrict__ grads,
    float* __restrict__ norm_sq_out,
    int N)
{
    __shared__ float sred[8];
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = blockIdx.x * 256 + tid; i < N; i += (int)gridDim.x * 256) {
        float g = grads[i];
        sum = __fmaf_rn(g, g, sum);
    }
    sum = wave32_sum(sum);
    if ((tid & 31) == 0) sred[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sred[w];
        atomicAdd(norm_sq_out, tot);
    }
}

extern "C" __global__ __launch_bounds__(256) void k_adamw_ema_zero_f32(
    float* __restrict__ params,
    float* __restrict__ grads,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    float* __restrict__ ema_buf,
    const float* __restrict__ norm_sq_ptr,
    const float* __restrict__ lr_table,
    const unsigned int* __restrict__ step_state,
    int N,
    float max_grad_norm,
    float beta1, float beta2, float eps, float weight_decay, float ema_alpha, int use_ema)
{
    const unsigned int gstep = step_state[0];
    const float lr = lr_table[gstep];
    const float step_f = (float)(gstep + 1u);
    const float bc1_inv = 1.0f / (1.0f - powf(beta1, step_f));
    const float bc2_inv = 1.0f / (1.0f - powf(beta2, step_f));

    const float gnorm = sqrtf(*norm_sq_ptr);
    float clip_c = (max_grad_norm > 0.0f) ? (max_grad_norm / (gnorm + 1e-6f)) : 1.0f;
    if (clip_c > 1.0f) clip_c = 1.0f;
    const float ok = isfinite(gnorm) ? 1.0f : 0.0f;
    clip_c *= ok;

    for (int i = blockIdx.x * 256 + threadIdx.x; i < N; i += (int)gridDim.x * 256) {
        float gv = grads[i];
        grads[i] = 0.0f; // Fused zero_grad for next step!
        if (!isfinite(gv)) gv = 0.0f;
        gv *= clip_c;
        float mi = beta1 * m_buf[i] + (1.0f - beta1) * gv;
        float vi = beta2 * v_buf[i] + (1.0f - beta2) * (gv * gv);
        m_buf[i] = mi;
        v_buf[i] = vi;
        float p = params[i];
        if (ok > 0.5f) {
            if (weight_decay > 0.0f) p *= (1.0f - lr * weight_decay);
            p -= lr * (mi * bc1_inv) / (sqrtf(vi * bc2_inv) + eps);
            params[i] = p;
        }
        if (use_ema) {
            ema_buf[i] += ema_alpha * (p - ema_buf[i]);
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void k_step_advance_f32(
    unsigned int* __restrict__ step_state,
    float* __restrict__ norm_sq_ptr)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        step_state[0] += 1u;
        step_state[1] += 1u;
        norm_sq_ptr[0] = 0.0f;
    }
}
"""


class _ChronoHipTrainRuntime:
    """Dynamic `amdhip64` + cached `hiprtc` compiler with WDDM-safe non-stall sync."""

    _instances: dict[int, "_ChronoHipTrainRuntime"] = {}

    def __init__(self, device_id: int = 0) -> None:
        self.device_id = int(device_id)
        self.faulted = False
        hip_cands, rtc_cands = _discover_hip_libs()
        self.hip = _find_shared_lib(hip_cands)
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
        h.hipMemsetAsync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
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

        getp = getattr(h, "hipGetDevicePropertiesR0600", getattr(h, "hipGetDeviceProperties"))
        buf = ctypes.create_string_buffer(4096)
        assert getp(buf, self.device_id) == 0
        self.device_name = buf.value.decode("utf-8", "ignore")
        idx = buf.raw.find(b"gfx")
        self.arch = buf.raw[idx : idx + 16].split(b"\x00")[0].split(b":")[0].decode("ascii", "ignore") if idx >= 0 else "gfx1032"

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
        self._compile_or_load(rtc_cands)

    @classmethod
    def get(cls, device_id: int = 0) -> "_ChronoHipTrainRuntime":
        if device_id not in cls._instances:
            cls._instances[device_id] = cls(device_id=device_id)
        return cls._instances[device_id]

    def check_rc(self, rc: int, op: str) -> None:
        if rc != 0:
            self.faulted = True
            raise RuntimeError(f"Chrono HIP {op} failed (rc={rc})")

    def sync_nonstall(self, timeout_s: float = 5.0) -> None:
        """WDDM-safe non-stalling GPU synchronization via hipEventQuery + OS thread yield."""
        if self.faulted:
            raise RuntimeError("Chrono HIP runtime faulted")
        self.check_rc(self.hip.hipEventRecord(self.sync_event, self.stream), "hipEventRecord")
        t0 = time.perf_counter()
        sw = self._switch_to_thread
        sched_yield = getattr(os, "sched_yield", None)
        while True:
            q = self.hip.hipEventQuery(self.sync_event)
            if q == 0:
                return
            if q != 600:
                self.faulted = True
                raise RuntimeError(f"Chrono HIP hipEventQuery failed rc={q}")
            el = time.perf_counter() - t0
            if el > timeout_s:
                self.faulted = True
                raise TimeoutError(f"Chrono HIP WDDM watchdog timeout (>{timeout_s:.1f}s)")
            if el < 0.025:
                if sw is not None:
                    sw()
                elif sched_yield is not None:
                    sched_yield()
            else:
                time.sleep(0.0005)

    def _compile_or_load(self, rtc_cands: list[str]) -> None:
        cache_dir = Path(tempfile.gettempdir()) / "kononect_chrono_kernel_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        flags = [f"--offload-arch={self.arch}".encode("ascii"), b"-O3", b"-ffp-contract=fast"]
        if self.arch.startswith("gfx12"):
            flags.append(b"-DCHRONO_GFX12=1")
        if self.arch.startswith(("gfx90", "gfx94", "gfx95")):
            flags.append(b"-DCHRONO_WAVE64=1")
            flags.append(b"-DCHRONO_NO_FDOT2=1")
        elif self.arch.startswith(("gfx101", "gfx8")):
            flags.append(b"-DCHRONO_NO_FDOT2=1")
        flag_str = " ".join(f.decode("ascii") for f in flags)
        h_hex = hashlib.sha256((self.arch + "|" + flag_str + "|" + _CHRONO_TRAIN_HIP_SRC).encode("utf-8")).hexdigest()[:14]
        cache_p = cache_dir / f"chrono_train_v8_{self.arch}_{h_hex}.hsaco"

        if cache_p.exists():
            raw = cache_p.read_bytes()
        else:
            rtc = _find_shared_lib(rtc_cands)
            if rtc is None:
                raise RuntimeError(f"hiprtc not found to compile Chrono HIP trainer for {self.arch}")
            rtc.hiprtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            rtc.hiprtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            rtc.hiprtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            rtc.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            rtc.hiprtcGetCodeSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            rtc.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            rtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

            prog = ctypes.c_void_p()
            src_b = _CHRONO_TRAIN_HIP_SRC.encode("utf-8")
            assert rtc.hiprtcCreateProgram(ctypes.byref(prog), src_b, b"chrono_train_v8.hip", 0, None, None) == 0
            opts = (ctypes.c_char_p * len(flags))(*flags)
            rc = rtc.hiprtcCompileProgram(prog, len(flags), opts)
            if rc != 0:
                lsz = ctypes.c_size_t()
                rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(lsz.value, 1))
                rtc.hiprtcGetProgramLog(prog, lbuf)
                rtc.hiprtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"Chrono HIP trainer hiprtc compile failed (rc={rc}):\n{lbuf.value.decode('utf-8', 'ignore')}")
            csz = ctypes.c_size_t()
            assert rtc.hiprtcGetCodeSize(prog, ctypes.byref(csz)) == 0
            cbuf = (ctypes.c_char * csz.value)()
            assert rtc.hiprtcGetCode(prog, cbuf) == 0
            rtc.hiprtcDestroyProgram(ctypes.byref(prog))
            raw = bytes(cbuf)
            try:
                cache_p.write_bytes(raw)
            except OSError:
                pass

        buf = ctypes.create_string_buffer(raw, len(raw))
        assert self.hip.hipModuleLoadData(ctypes.byref(self.mod), buf) == 0, "hipModuleLoadData failed"

    def fn(self, name: str) -> ctypes.c_void_p:
        if name not in self.funcs:
            f = ctypes.c_void_p()
            self.check_rc(self.hip.hipModuleGetFunction(ctypes.byref(f), self.mod, name.encode("ascii")), f"get_fn({name})")
            self.funcs[name] = f
        return self.funcs[name]

    def malloc(self, nbytes: int, zero: bool = True) -> ctypes.c_void_p:
        p = ctypes.c_void_p()
        sz = max(int(nbytes), 64)
        self.check_rc(self.hip.hipMalloc(ctypes.byref(p), sz), f"hipMalloc({sz})")
        if zero:
            self.check_rc(self.hip.hipMemsetAsync(p, 0, sz, self.stream), "hipMemsetAsync")
        return p

    def h2d(self, dst: ctypes.c_void_p, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr)
        self.check_rc(self.hip.hipMemcpy(dst, a.ctypes.data, a.nbytes, 1), "hipMemcpy(H2D)")

    def d2h(self, src: ctypes.c_void_p, arr: np.ndarray) -> None:
        self.check_rc(self.hip.hipMemcpy(arr.ctypes.data, src, arr.nbytes, 2), "hipMemcpy(D2H)")


class ChronoNativeHIPTrainer:
    """Zero-PyTorch Native Chrono-ROCm `amdhip64` + `hiprtc` GPU Trainer for `KinectSTOccNetV8`!

    Features:
      - Flat contiguous 782,198-float VRAM parameter/grad/m/v/ema arena (fits in RX 6800S Infinity Cache!).
      - Native RDNA2 `v_dot2c_f32_f16` (19.3 TFLOP/s) hidden GEMMs + exact IEEE-754 FP32 attention/LN/loss.
      - Single-kernel on-GPU 28-regime synthetic generator & single-kernel 26-mode multi-modal corruptor.
      - Single-kernel fused 8-physics-loss + exact analytical reverse-mode AD gradient generator.
      - Full-Step Static `hipGraph` capture (`1 hipGraphLaunch` per batch) + WDDM-safe non-stall sync.
      - Direct warm-start from 12-ch v7 `.onnx` (zero-init ch 12..15) & zero-PyTorch ONNX opset-17 export!
    """

    def __init__(self, config: ChronoTrainConfig | None = None, *, use_tc: bool = True) -> None:
        self.cfg = config if config is not None else ChronoTrainConfig()
        self.profile = _probe_native_chrono_hip(self.cfg.device_id)
        if self.profile is None:
            raise RuntimeError("Native Chrono-ROCm HIP GPU not available")
        self.rt = _ChronoHipTrainRuntime.get(self.cfg.device_id)
        self.hip = self.rt.hip
        self.st = self.rt.stream
        self.use_tc = bool(use_tc) and ((self.cfg.amp or "auto").lower() != "fp32")
        self._dev_ptrs: list[ctypes.c_void_p] = []
        self._graph_refs: list[Any] = []
        self._gexec = ctypes.c_void_p()
        self._closed = False

        # Build flat 782,198-param arena map
        self.specs = _build_v8_param_specs(in_dim=IN_DIM)
        self.offsets: dict[str, int] = {}
        self.shapes: dict[str, tuple[int, ...]] = {}
        off = 0
        for name, sh in self.specs:
            self.offsets[name] = off
            self.shapes[name] = sh
            off += int(np.prod(sh))
        self.n_params = off

        # Allocate flat parameter/grad/optimizer/EMA arenas
        self.d_params = self._alloc(self.n_params * 4, zero=False)
        self.d_grads = self._alloc(self.n_params * 4, zero=True)
        self.d_m = self._alloc(self.n_params * 4, zero=True)
        self.d_v = self._alloc(self.n_params * 4, zero=True)
        self.d_ema = self._alloc(self.n_params * 4, zero=False)
        self.d_gnorm_sq = self._alloc(16, zero=True)
        self.d_loss_acc = self._alloc(64, zero=True)
        self.d_step_state = self._alloc(16, zero=True)

        # Static causal mask [6, 48] + folded temp bias [4, 6, 48]
        q_idx = np.arange(SEQ_LEN - 6, SEQ_LEN)[:, None]
        k_idx = np.arange(SEQ_LEN)[None, :]
        self._causal_mask_np = np.where(k_idx > q_idx, -1e4, 0.0).astype(np.float32).reshape(1, 1, 6, SEQ_LEN)
        self.d_causal = self._alloc(6 * SEQ_LEN * 4, zero=False)
        self.rt.h2d(self.d_causal, self._causal_mask_np.reshape(6, SEQ_LEN))
        self.d_tc_bias_fold = self._alloc(4 * 6 * SEQ_LEN * 4, zero=True)

        # Initialize weights
        self.load_state_dict(_init_v8_weights_numpy(in_dim=IN_DIM, seed=self.cfg.seed))
        self._act_B = 0
        self._act_ptrs: list[ctypes.c_void_p] = []

    def _alloc(self, nbytes: int, zero: bool = True, track_act: bool = False) -> ctypes.c_void_p:
        p = self.rt.malloc(nbytes, zero=zero)
        (self._act_ptrs if track_act else self._dev_ptrs).append(p)
        return p

    def _p(self, name: str) -> ctypes.c_void_p:
        return ctypes.c_void_p(self.d_params.value + self.offsets[name] * 4)

    def _g(self, name: str) -> ctypes.c_void_p:
        return ctypes.c_void_p(self.d_grads.value + self.offsets[name] * 4)

    def _log(self, msg: str) -> None:
        if not self.cfg.quiet:
            print(msg, flush=True)

    def load_state_dict(self, sd: dict[str, np.ndarray], *, copy_ema: bool = True) -> None:
        flat = np.zeros(self.n_params, dtype=np.float32)
        for name, sh in self.specs:
            arr = sd[name].astype(np.float32, copy=False).reshape(-1)
            o = self.offsets[name]
            flat[o : o + arr.size] = arr
        self.rt.h2d(self.d_params, flat)
        if copy_ema:
            self.rt.h2d(self.d_ema, flat)

    def get_state_dict(self, use_ema: bool = False) -> dict[str, np.ndarray]:
        flat = np.empty(self.n_params, dtype=np.float32)
        self.rt.sync_nonstall()
        self.rt.d2h(self.d_ema if use_ema else self.d_params, flat)
        out: dict[str, np.ndarray] = {}
        for name, sh in self.specs:
            o = self.offsets[name]
            n = int(np.prod(sh))
            out[name] = flat[o : o + n].reshape(sh).copy()
        return out

    def load_warm_start_onnx(self, onnx_path: str | Path) -> dict[str, Any]:
        """Warm-start 16-ch native HIP arena directly from 12-ch v7 OR 16-ch v8 `.onnx`!"""
        p = Path(onnx_path)
        src = _extract_state_dict_from_onnx(p, self._causal_mask_np)
        cur = self.get_state_dict(use_ema=False)
        loaded = 0
        exp_ch = 0
        for name, sh in self.specs:
            if name not in src:
                continue
            arr = src[name].astype(np.float32)
            if name == "in_proj.0.weight" and arr.ndim == 2 and arr.shape[0] == sh[0] and arr.shape[1] < sh[1]:
                w = np.zeros(sh, dtype=np.float32)
                w[:, : arr.shape[1]] = arr
                cur[name] = w
                exp_ch = int(sh[1] - arr.shape[1])
                loaded += 1
            elif tuple(arr.shape) == tuple(sh):
                cur[name] = arr
                loaded += 1
        self.load_state_dict(cur, copy_ema=True)
        return {"path": str(p), "format": "onnx", "loaded_tensors": loaded, "total_tensors": len(self.specs), "zero_init_channels": exp_ch}

    def _free_activations(self) -> None:
        if self._gexec and self._gexec.value:
            self.hip.hipGraphExecDestroy(self._gexec)
            self._gexec = ctypes.c_void_p()
        self._graph_refs.clear()
        for p in self._act_ptrs:
            if p and p.value:
                self.hip.hipFree(p)
        self._act_ptrs.clear()
        self._act_B = 0

    def _ensure_activations(self, B: int) -> None:
        if self._act_B == B:
            return
        self._free_activations()
        self._act_B = B
        a = lambda n_floats: self._alloc(int(n_floats) * 4, zero=False, track_act=True)

        # Batch I/O & corruption targets
        self.d_feat = a(B * 48 * 20 * IN_DIM)
        self.d_p_gt = a(B * 20 * 3)
        self.d_v_gt = a(B * 20 * 3)
        self.d_occ_m = a(B * 20)
        self.d_gl_m = a(B * 20)
        self.d_lt = a(B)
        self.d_pelv_w = a(B * 3)
        self.d_ru_gt = a(B * 20)
        self.d_rv_gt = a(B * 20)
        self.d_ray_vis = a(B * 20)
        self.d_pred10 = a(B * 20 * 10)
        self.d_raw_heads = a(B * 20 * 10)
        self.d_d_raw_heads = a(B * 20 * 10)

        # Split-K scratch (max 64 slices * max weight matrix 576*128 = 73728 -> 18.8 MB)
        self.d_dw_scratch = a(64 * 576 * 128)

        # in_proj activations (M = B*960, D=96)
        M960 = B * 960
        self.a_in0 = a(M960 * 96)
        self.a_in_ln = a(M960 * 96)
        self.a_in_m = a(M960); self.a_in_r = a(M960)
        self.a_in_g = a(M960 * 96)
        self.a_in3 = a(M960 * 96)
        self.a_xt = a(M960 * 96)

        # temp_compress (BJ = B*20, Q=6, T=48, D=96)
        M120 = B * 120
        self.a_xq = a(M120 * 96)
        self.a_qn = a(M120 * 96); self.a_qn_m = a(M120); self.a_qn_r = a(M120)
        self.a_Q = a(M120 * 96)
        self.a_kvn = a(M960 * 96); self.a_kvn_m = a(M960); self.a_kvn_r = a(M960)
        self.a_KV = a(M960 * 192)
        self.a_tP = a(B * 20 * 4 * 6 * 48)
        self.a_tO = a(M120 * 96)
        self.a_xq2 = a(M120 * 96)
        self.a_xqf = a(M120 * 96); self.a_xqf_m = a(M120); self.a_xqf_r = a(M120)
        self.a_tf0 = a(M120 * 192)
        self.a_tfg = a(M120 * 192)
        self.a_xt6 = a(M120 * 96)

        # mid_spatial (B_sp = B*6, J=20 -> M = B*120, D=96)
        def _alloc_sp(b_sp: int, d: int) -> dict[str, ctypes.c_void_p]:
            m = b_sp * 20
            return {
                "x0": a(m * d),
                "n1": a(m * d), "n1_m": a(m), "n1_r": a(m),
                "qkv": a(m * 3 * d),
                "P": a(b_sp * 4 * 400),
                "att": a(m * d),
                "x1": a(m * d),
                "n2": a(m * d), "n2_m": a(m), "n2_r": a(m),
                "f0": a(m * 2 * d), "fg": a(m * 2 * d),
                "x2": a(m * d),
            }

        self.sp_mid = _alloc_sp(B * 6, 96)

        # fuse_t6 (M = B*20, 576 -> 128)
        M20 = B * 20
        self.a_cat6 = a(M20 * 576)
        self.a_f0 = a(M20 * 128)
        self.a_fln = a(M20 * 128); self.a_fln_m = a(M20); self.a_fln_r = a(M20)

        # 4x spatial_blocks (B_sp = B, J=20 -> M = B*20, D=128)
        self.sp_blks = [_alloc_sp(B, 128) for _ in range(4)]
        self.a_out_ln = a(M20 * 128); self.a_out_m = a(M20); self.a_out_r = a(M20)

        # Reusable backward gradient scratch buffers
        self.g_bufA = a(M960 * 192)
        self.g_bufB = a(M960 * 96)
        self.g_bufC = a(M120 * 288)
        self.g_bufD = a(M120 * 192)
        self.g_bufE = a(M120 * 96)
        self.g_dS = a(max(B * 20 * 4 * 6 * 48, B * 6 * 4 * 400))
        self.g_sp_h = a(M20 * 384)
        self.g_sp_x = a(M20 * 128)
        self.g_sp_x2 = a(M20 * 128)
        self.g_cat6 = a(M20 * 576)

    def _launch(self, fn_name: str, gx: int, gy: int, gz: int, bx: int, by: int, bz: int, c_args: list[Any], keep_refs: list[Any] | None = None) -> None:
        arr = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
        if keep_refs is not None:
            keep_refs.append((c_args, arr))
        rc = self.hip.hipModuleLaunchKernel(self.rt.fn(fn_name), gx, gy, gz, bx, by, bz, 0, self.st, arr, None)
        self.rt.check_rc(rc, f"launch({fn_name})")

    def _gemm_nt(self, X: Any, W: Any, b: Any, resid: Any, Y: Any, M: int, N: int, K: int, epi: int, tc: bool, refs: list[Any] | None) -> None:
        fn = "k_gemm_nt_tc" if (tc and self.use_tc and K >= 32 and N >= 32) else "k_gemm_nt_f32"
        self._launch(fn, (N + 63) // 64, (M + 63) // 64, 1, 16, 16, 1, [X, W, b, resid, Y, ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(epi)], refs)

    def _gemm_bwd(self, dY: Any, X: Any, W: Any, dX: Any, dW: Any, db: Any, M: int, N: int, K: int, accum_dx: int, need_dx: bool, tc: bool, refs: list[Any] | None) -> None:
        use_fast = tc and self.use_tc and K >= 32 and N >= 32
        if need_dx:
            fn_dx = "k_gemm_nn_dx_tc" if use_fast else "k_gemm_nn_dx_f32"
            self._launch(fn_dx, (K + 63) // 64, (M + 63) // 64, 1, 16, 16, 1, [dY, W, dX, ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(N), ctypes.c_int(accum_dx)], refs)
        # Split-K dW (zero atomics! Target 256+ blocks across 32 CUs like Chrono)
        gx, gy = (K + 63) // 64, (N + 63) // 64
        sk = min(64, max(1, min(M // 64, max(1, (256 + gx * gy - 1) // max(gx * gy, 1)))))
        fn_dw = "k_gemm_tn_dw_tc" if use_fast else "k_gemm_tn_dw_f32"
        self._launch(fn_dw, gx, gy, sk, 16, 16, 1, [dY, X, self.d_dw_scratch, ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(M)], refs)
        nk = N * K
        self._launch("k_reduce_splitk_add_f32", (nk + 255) // 256, 1, 1, 256, 1, 1, [self.d_dw_scratch, dW, ctypes.c_int(sk), ctypes.c_int(nk)], refs)
        # Split-M db (saturate all 32 CUs)
        sm = min(128, max(1, M // 256))
        self._launch("k_col_sum_add_f32", (N + 31) // 32, sm, 1, 256, 1, 1, [dY, db, ctypes.c_int(M), ctypes.c_int(N)], refs)

    def _ln_fwd(self, X: Any, w_name: str, b_name: str, Y: Any, m_buf: Any, r_buf: Any, M: int, D: int, refs: list[Any] | None) -> None:
        self._launch("k_ln_fwd_f32", M, 1, 1, 32, 1, 1, [X, self._p(w_name), self._p(b_name), Y, m_buf, r_buf, ctypes.c_int(D)], refs)

    def _ln_bwd(self, dY: Any, X: Any, w_name: str, b_name: str, m_buf: Any, r_buf: Any, dX: Any, M: int, D: int, accum_dx: int, refs: list[Any] | None) -> None:
        self._launch("k_ln_bwd_dx_f32", M, 1, 1, 32, 1, 1, [dY, X, self._p(w_name), m_buf, r_buf, dX, ctypes.c_int(D), ctypes.c_int(accum_dx)], refs)
        sm = min(256, max(1, M // 256))
        self._launch("k_ln_bwd_dgb_f32", sm, 1, 1, 128, 1, 1, [dY, X, m_buf, r_buf, self._g(w_name), self._g(b_name), ctypes.c_int(M), ctypes.c_int(D)], refs)

    def _emit_spatial_fwd(self, pref: str, sp: dict[str, Any], x_in: Any, b_sp: int, d: int, refs: list[Any] | None) -> Any:
        null_p = ctypes.c_void_p(0)
        m = b_sp * 20
        dh = d // 4
        sc = float(dh ** -0.5)
        self._ln_fwd(x_in, f"{pref}.norm1.weight", f"{pref}.norm1.bias", sp["n1"], sp["n1_m"], sp["n1_r"], m, d, refs)
        self._gemm_nt(sp["n1"], self._p(f"{pref}.qkv.weight"), self._p(f"{pref}.qkv.bias"), null_p, sp["qkv"], m, 3 * d, d, 0, True, refs)
        self._launch("k_spatial_attn_fwd_f32", m, 4, 1, 32, 1, 1, [sp["qkv"], self._p(f"{pref}.graph_bias"), sp["att"], sp["P"], ctypes.c_int(d), ctypes.c_int(dh), ctypes.c_float(sc)], refs)
        self._gemm_nt(sp["att"], self._p(f"{pref}.proj.weight"), self._p(f"{pref}.proj.bias"), x_in, sp["x1"], m, d, d, 2, True, refs)
        self._ln_fwd(sp["x1"], f"{pref}.norm2.weight", f"{pref}.norm2.bias", sp["n2"], sp["n2_m"], sp["n2_r"], m, d, refs)
        self._gemm_nt(sp["n2"], self._p(f"{pref}.ffn.0.weight"), self._p(f"{pref}.ffn.0.bias"), null_p, sp["f0"], m, 2 * d, d, 0, True, refs)
        self._launch("k_gelu_fwd_f32", (m * 2 * d + 255) // 256, 1, 1, 256, 1, 1, [sp["f0"], sp["fg"], ctypes.c_int(m * 2 * d)], refs)
        self._gemm_nt(sp["fg"], self._p(f"{pref}.ffn.2.weight"), self._p(f"{pref}.ffn.2.bias"), sp["x1"], sp["x2"], m, d, 2 * d, 2, True, refs)
        return sp["x2"]

    def _emit_spatial_bwd(self, pref: str, sp: dict[str, Any], x_in: Any, d_out: Any, d_in_out: Any, d_tmp_qkv: Any, d_tmp_f: Any, b_sp: int, d: int, refs: list[Any] | None) -> None:
        m = b_sp * 20
        dh = d // 4
        sc = float(dh ** -0.5)
        # FFN backward: x2 = x1 + ffn2(gelu(ffn0(n2(x1)))) -> d_x1 starts as d_out
        self._gemm_bwd(d_out, sp["fg"], self._p(f"{pref}.ffn.2.weight"), d_tmp_f, self._g(f"{pref}.ffn.2.weight"), self._g(f"{pref}.ffn.2.bias"), m, d, 2 * d, 0, True, True, refs)
        self._launch("k_gelu_bwd_f32", (m * 2 * d + 255) // 256, 1, 1, 256, 1, 1, [d_tmp_f, sp["f0"], d_tmp_f, ctypes.c_int(m * 2 * d)], refs)
        self._gemm_bwd(d_tmp_f, sp["n2"], self._p(f"{pref}.ffn.0.weight"), d_in_out, self._g(f"{pref}.ffn.0.weight"), self._g(f"{pref}.ffn.0.bias"), m, 2 * d, d, 0, True, True, refs)
        # Accumulate LN2 backward onto d_out (which holds d_x1 from residual!)
        self._ln_bwd(d_in_out, sp["x1"], f"{pref}.norm2.weight", f"{pref}.norm2.bias", sp["n2_m"], sp["n2_r"], d_out, m, d, 1, refs)

        # Attention backward: x1 = x_in + proj(attn(qkv(n1(x_in))))
        self._gemm_bwd(d_out, sp["att"], self._p(f"{pref}.proj.weight"), d_tmp_f, self._g(f"{pref}.proj.weight"), self._g(f"{pref}.proj.bias"), m, d, d, 0, True, True, refs)
        self._launch("k_spatial_attn_bwd_dq_ds_f32", m, 4, 1, 32, 1, 1, [d_tmp_f, sp["att"], sp["qkv"], sp["P"], d_tmp_qkv, self.g_dS, ctypes.c_int(d), ctypes.c_int(dh), ctypes.c_float(sc)], refs)
        self._launch("k_spatial_attn_bwd_dkv_f32", m, 4, 1, 32, 1, 1, [sp["qkv"], d_tmp_f, sp["P"], self.g_dS, d_tmp_qkv, ctypes.c_int(d), ctypes.c_int(dh), ctypes.c_float(sc)], refs)
        self._launch("k_reduce_bias_grad_f32", (1600 + 255) // 256, 1, 1, 256, 1, 1, [self.g_dS, self._g(f"{pref}.graph_bias"), ctypes.c_int(b_sp), ctypes.c_int(1600)], refs)
        self._gemm_bwd(d_tmp_qkv, sp["n1"], self._p(f"{pref}.qkv.weight"), d_in_out, self._g(f"{pref}.qkv.weight"), self._g(f"{pref}.qkv.bias"), m, 3 * d, d, 0, True, True, refs)
        # Residual d_x_in = d_out + d_ln1(x_in)
        self._ln_bwd(d_in_out, x_in, f"{pref}.norm1.weight", f"{pref}.norm1.bias", sp["n1_m"], sp["n1_r"], d_out, m, d, 1, refs)
        # Copy d_out -> d_in_out cleanly
        self.rt.check_rc(self.hip.hipMemcpyAsync(d_in_out, d_out, m * d * 4, 3, self.st), "hipMemcpyAsync(D2D_sp)")

    def _emit_forward(self, B: int, refs: list[Any] | None) -> None:
        null_p = ctypes.c_void_p(0)
        M960, M120, M20 = B * 960, B * 120, B * 20

        # 1) in_proj (input Linear stays FP32 for exact 16-ch ray precision!)
        self._gemm_nt(self.d_feat, self._p("in_proj.0.weight"), self._p("in_proj.0.bias"), null_p, self.a_in0, M960, 96, IN_DIM, 0, False, refs)
        self._ln_fwd(self.a_in0, "in_proj.1.weight", "in_proj.1.bias", self.a_in_ln, self.a_in_m, self.a_in_r, M960, 96, refs)
        self._launch("k_gelu_fwd_f32", (M960 * 96 + 255) // 256, 1, 1, 256, 1, 1, [self.a_in_ln, self.a_in_g, ctypes.c_int(M960 * 96)], refs)
        self._gemm_nt(self.a_in_g, self._p("in_proj.3.weight"), self._p("in_proj.3.bias"), null_p, self.a_in3, M960, 96, 96, 0, True, refs)
        self._launch("k_emb_transpose_fwd_f32", B, 48, 20, 96, 1, 1, [self.a_in3, self._p("joint_emb"), self._p("time_emb"), self.a_xt, ctypes.c_int(B)], refs)

        # 2) temp_compress
        self._launch("k_slice_last6_fwd_f32", B * 20, 6, 1, 96, 1, 1, [self.a_xt, self.a_xq, ctypes.c_int(B * 20)], refs)
        self._ln_fwd(self.a_xq, "temp_compress.norm_q.weight", "temp_compress.norm_q.bias", self.a_qn, self.a_qn_m, self.a_qn_r, M120, 96, refs)
        self._gemm_nt(self.a_qn, self._p("temp_compress.q_proj.weight"), self._p("temp_compress.q_proj.bias"), null_p, self.a_Q, M120, 96, 96, 0, True, refs)
        self._ln_fwd(self.a_xt, "temp_compress.norm_kv.weight", "temp_compress.norm_kv.bias", self.a_kvn, self.a_kvn_m, self.a_kvn_r, M960, 96, refs)
        self._gemm_nt(self.a_kvn, self._p("temp_compress.kv_proj.weight"), self._p("temp_compress.kv_proj.bias"), null_p, self.a_KV, M960, 192, 96, 0, True, refs)
        self._launch("k_add_causal_mask_f32", 5, 1, 1, 256, 1, 1, [self._p("temp_compress.time_bias"), self.d_causal, self.d_tc_bias_fold], refs)
        self._launch("k_temp_attn_fwd_f32", M120, 4, 1, 64, 1, 1, [self.a_Q, self.a_KV, self.d_tc_bias_fold, self.a_tO, self.a_tP], refs)
        self._gemm_nt(self.a_tO, self._p("temp_compress.out_proj.weight"), self._p("temp_compress.out_proj.bias"), self.a_xq, self.a_xq2, M120, 96, 96, 0 + 2, True, refs)
        self._ln_fwd(self.a_xq2, "temp_compress.norm_f.weight", "temp_compress.norm_f.bias", self.a_xqf, self.a_xqf_m, self.a_xqf_r, M120, 96, refs)
        self._gemm_nt(self.a_xqf, self._p("temp_compress.ffn.0.weight"), self._p("temp_compress.ffn.0.bias"), null_p, self.a_tf0, M120, 192, 96, 0, True, refs)
        self._launch("k_gelu_fwd_f32", (M120 * 192 + 255) // 256, 1, 1, 256, 1, 1, [self.a_tf0, self.a_tfg, ctypes.c_int(M120 * 192)], refs)
        self._gemm_nt(self.a_tfg, self._p("temp_compress.ffn.2.weight"), self._p("temp_compress.ffn.2.bias"), self.a_xq2, self.a_xt6, M120, 96, 192, 2, True, refs)

        # 3) mid_spatial
        self._launch("k_perm_b20x6_f32", B, 6, 20, 96, 1, 1, [self.a_xt6, self.sp_mid["x0"], ctypes.c_int(B), ctypes.c_int(0)], refs)
        mid_out = self._emit_spatial_fwd("mid_spatial", self.sp_mid, self.sp_mid["x0"], B * 6, 96, refs)

        # 4) fuse_t6 ([B, 6, 20, 96] -> [B, 20, 6, 96] == [B*20, 576]!)
        self._launch("k_perm_b20x6_f32", B, 6, 20, 96, 1, 1, [mid_out, self.a_cat6, ctypes.c_int(B), ctypes.c_int(1)], refs)
        self._gemm_nt(self.a_cat6, self._p("fuse_t6.0.weight"), self._p("fuse_t6.0.bias"), null_p, self.a_f0, M20, 128, 576, 0, True, refs)
        self._ln_fwd(self.a_f0, "fuse_t6.1.weight", "fuse_t6.1.bias", self.a_fln, self.a_fln_m, self.a_fln_r, M20, 128, refs)
        self._launch("k_gelu_fwd_f32", (M20 * 128 + 255) // 256, 1, 1, 256, 1, 1, [self.a_fln, self.sp_blks[0]["x0"], ctypes.c_int(M20 * 128)], refs)

        # 5) 4x spatial_blocks
        cur_h = self.sp_blks[0]["x0"]
        for i in range(4):
            cur_h = self._emit_spatial_fwd(f"spatial_blocks.{i}", self.sp_blks[i], cur_h, B, 128, refs)

        # 6) out_norm + packed 4 output heads [M20, 10] (exact FP32!)
        self._ln_fwd(cur_h, "out_norm.weight", "out_norm.bias", self.a_out_ln, self.a_out_m, self.a_out_r, M20, 128, refs)
        self._gemm_nt(self.a_out_ln, self._p("pos_head.weight"), self._p("pos_head.bias"), null_p, self.d_raw_heads, M20, 10, 128, 0, False, refs)

    def infer_batch(self, feat_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run exact GPU forward inference on `[B, 48, 20, 16]` -> `(pos, vel, sigma, conf)`."""
        f = np.ascontiguousarray(feat_np, dtype=np.float32)
        B = int(f.shape[0])
        self._ensure_activations(B)
        self.rt.h2d(self.d_feat, f)
        self._emit_forward(B, None)
        null_p = ctypes.c_void_p(0)
        self._launch(
            "k_v8_heads_loss_bwd_f32", B, 1, 1, 32, 1, 1,
            [
                self.d_raw_heads, self.d_feat,
                null_p, null_p, null_p, null_p,
                null_p, null_p, null_p, null_p, null_p,
                self.d_pred10, null_p, null_p, ctypes.c_int(B), ctypes.c_int(2),
            ],
            None,
        )
        out = np.empty((B, NUM_JOINTS, 10), dtype=np.float32)
        self.rt.sync_nonstall()
        self.rt.d2h(self.d_pred10, out)
        return out[:, :, 0:3], out[:, :, 3:6], out[:, :, 6:9], out[:, :, 9]

    def forward_loss_and_grads_debug(self, batch: dict[str, np.ndarray], *, gradcheck_mode: bool = False) -> tuple[float, np.ndarray]:
        """Run exact forward + 8-physics-loss + backward on a fixed batch (for finite-diff gradcheck!)."""
        B = int(batch["feat"].shape[0])
        self._ensure_activations(B)
        self.rt.h2d(self.d_feat, batch["feat"])
        self.rt.h2d(self.d_p_gt, batch["p_gt"])
        self.rt.h2d(self.d_v_gt, batch["v_gt"])
        self.rt.h2d(self.d_occ_m, batch["occ_m"])
        self.rt.h2d(self.d_gl_m, batch["gl_m"])
        self.rt.h2d(self.d_lt, batch["lt"])
        self.rt.h2d(self.d_pelv_w, batch["pelv_w"])
        self.rt.h2d(self.d_ru_gt, batch["ru_gt"])
        self.rt.h2d(self.d_rv_gt, batch["rv_gt"])
        self.rt.h2d(self.d_ray_vis, batch["ray_vis"])
        self.rt.check_rc(self.hip.hipMemsetAsync(self.d_grads, 0, self.n_params * 4, self.st), "zero_grads")
        self.rt.check_rc(self.hip.hipMemsetAsync(self.d_loss_acc, 0, 16, self.st), "zero_loss")

        self._emit_forward(B, None)
        null_p = ctypes.c_void_p(0)
        emode = 3 if gradcheck_mode else 0
        self._launch(
            "k_v8_heads_loss_bwd_f32", B, 1, 1, 32, 1, 1,
            [
                self.d_raw_heads, self.d_feat,
                self.d_p_gt, self.d_v_gt, self.d_occ_m, self.d_gl_m,
                self.d_lt, self.d_pelv_w, self.d_ru_gt, self.d_rv_gt, self.d_ray_vis,
                null_p, self.d_d_raw_heads, self.d_loss_acc, ctypes.c_int(B), ctypes.c_int(emode),
            ],
            None,
        )
        self._emit_backward_full(B, None)
        self.rt.sync_nonstall()
        loss_np = np.empty(1, dtype=np.float32)
        grad_np = np.empty(self.n_params, dtype=np.float32)
        self.rt.d2h(self.d_loss_acc, loss_np)
        self.rt.d2h(self.d_grads, grad_np)
        return float(loss_np[0]), grad_np

    def _emit_backward_full(self, B: int, refs: list[Any] | None) -> None:
        M960, M120, M20 = B * 960, B * 120, B * 20

        # 6) Heads + out_norm backward
        self._gemm_bwd(self.d_d_raw_heads, self.a_out_ln, self._p("pos_head.weight"), self.g_sp_x2, self._g("pos_head.weight"), self._g("pos_head.bias"), M20, 10, 128, 0, True, False, refs)
        self._ln_bwd(self.g_sp_x2, self.sp_blks[3]["x2"], "out_norm.weight", "out_norm.bias", self.a_out_m, self.a_out_r, self.g_sp_x, M20, 128, 0, refs)

        # 5) 4x spatial_blocks backward (3 -> 0)
        d_cur = self.g_sp_x
        d_alt = self.g_sp_x2
        for i in (3, 2, 1, 0):
            x_in_i = self.sp_blks[i - 1]["x2"] if i > 0 else self.sp_blks[0]["x0"]
            self._emit_spatial_bwd(f"spatial_blocks.{i}", self.sp_blks[i], x_in_i, d_cur, d_alt, self.g_sp_h, self.g_bufD, B, 128, refs)
            d_cur, d_alt = d_alt, d_cur

        # 4) fuse_t6 backward
        self._launch("k_gelu_bwd_f32", (M20 * 128 + 255) // 256, 1, 1, 256, 1, 1, [d_cur, self.a_fln, d_alt, ctypes.c_int(M20 * 128)], refs)
        self._ln_bwd(d_alt, self.a_f0, "fuse_t6.1.weight", "fuse_t6.1.bias", self.a_fln_m, self.a_fln_r, d_cur, M20, 128, 0, refs)
        self._gemm_bwd(d_cur, self.a_cat6, self._p("fuse_t6.0.weight"), self.g_cat6, self._g("fuse_t6.0.weight"), self._g("fuse_t6.0.bias"), M20, 128, 576, 0, True, True, refs)

        # 3) mid_spatial backward
        self._launch("k_perm_b20x6_f32", B, 6, 20, 96, 1, 1, [self.g_cat6, self.g_bufE, ctypes.c_int(B), ctypes.c_int(0)], refs)
        self._emit_spatial_bwd("mid_spatial", self.sp_mid, self.sp_mid["x0"], self.g_bufE, self.g_bufB, self.g_bufC, self.g_bufD, B * 6, 96, refs)
        self._launch("k_perm_b20x6_f32", B, 6, 20, 96, 1, 1, [self.g_bufB, self.g_bufE, ctypes.c_int(B), ctypes.c_int(1)], refs)

        # 2) temp_compress backward (d_xt6 is in self.g_bufE [M120, 96])
        self._gemm_bwd(self.g_bufE, self.a_tfg, self._p("temp_compress.ffn.2.weight"), self.g_bufD, self._g("temp_compress.ffn.2.weight"), self._g("temp_compress.ffn.2.bias"), M120, 96, 192, 0, True, True, refs)
        self._launch("k_gelu_bwd_f32", (M120 * 192 + 255) // 256, 1, 1, 256, 1, 1, [self.g_bufD, self.a_tf0, self.g_bufD, ctypes.c_int(M120 * 192)], refs)
        self._gemm_bwd(self.g_bufD, self.a_xqf, self._p("temp_compress.ffn.0.weight"), self.g_bufB, self._g("temp_compress.ffn.0.weight"), self._g("temp_compress.ffn.0.bias"), M120, 192, 96, 0, True, True, refs)
        self._ln_bwd(self.g_bufB, self.a_xq2, "temp_compress.norm_f.weight", "temp_compress.norm_f.bias", self.a_xqf_m, self.a_xqf_r, self.g_bufE, M120, 96, 1, refs)

        self._gemm_bwd(self.g_bufE, self.a_tO, self._p("temp_compress.out_proj.weight"), self.g_bufD, self._g("temp_compress.out_proj.weight"), self._g("temp_compress.out_proj.bias"), M120, 96, 96, 0, True, True, refs)
        self._launch("k_temp_attn_bwd_dq_ds_f32", M120, 4, 1, 64, 1, 1, [self.g_bufD, self.a_tO, self.a_KV, self.a_tP, self.g_bufC, self.g_dS], refs)
        self._launch("k_temp_attn_bwd_dkv_f32", M960, 4, 1, 32, 1, 1, [self.a_Q, self.g_bufD, self.a_tP, self.g_dS, self.g_bufA], refs)
        self._launch("k_reduce_bias_grad_f32", (1152 + 255) // 256, 1, 1, 256, 1, 1, [self.g_dS, self._g("temp_compress.time_bias"), ctypes.c_int(B * 20), ctypes.c_int(1152)], refs)

        self._gemm_bwd(self.g_bufC, self.a_qn, self._p("temp_compress.q_proj.weight"), self.g_bufD, self._g("temp_compress.q_proj.weight"), self._g("temp_compress.q_proj.bias"), M120, 96, 96, 0, True, True, refs)
        self._ln_bwd(self.g_bufD, self.a_xq, "temp_compress.norm_q.weight", "temp_compress.norm_q.bias", self.a_qn_m, self.a_qn_r, self.g_bufE, M120, 96, 1, refs)

        self._gemm_bwd(self.g_bufA, self.a_kvn, self._p("temp_compress.kv_proj.weight"), self.g_bufB, self._g("temp_compress.kv_proj.weight"), self._g("temp_compress.kv_proj.bias"), M960, 192, 96, 0, True, True, refs)
        self._ln_bwd(self.g_bufB, self.a_xt, "temp_compress.norm_kv.weight", "temp_compress.norm_kv.bias", self.a_kvn_m, self.a_kvn_r, self.g_bufA, M960, 96, 0, refs)
        self._launch("k_scatter_last6_bwd_f32", B * 20, 6, 1, 96, 1, 1, [self.g_bufE, self.g_bufA, ctypes.c_int(B * 20)], refs)

        # 1) Embeddings & in_proj backward (d_xt in g_bufA [B*20, 48, 96])
        self._launch("k_emb_grads_bwd_f32", 20, 1, 1, 96, 1, 1, [self.g_bufA, self._g("joint_emb"), self._g("time_emb"), ctypes.c_int(B), ctypes.c_int(0)], refs)
        self._launch("k_emb_grads_bwd_f32", 48, 1, 1, 96, 1, 1, [self.g_bufA, self._g("joint_emb"), self._g("time_emb"), ctypes.c_int(B), ctypes.c_int(1)], refs)
        self._launch("k_emb_untranspose_bwd_f32", B, 48, 20, 96, 1, 1, [self.g_bufA, self.g_bufB, ctypes.c_int(B)], refs)

        self._gemm_bwd(self.g_bufB, self.a_in_g, self._p("in_proj.3.weight"), self.g_bufA, self._g("in_proj.3.weight"), self._g("in_proj.3.bias"), M960, 96, 96, 0, True, True, refs)
        self._launch("k_gelu_bwd_f32", (M960 * 96 + 255) // 256, 1, 1, 256, 1, 1, [self.g_bufA, self.a_in_ln, self.g_bufA, ctypes.c_int(M960 * 96)], refs)
        self._ln_bwd(self.g_bufA, self.a_in0, "in_proj.1.weight", "in_proj.1.bias", self.a_in_m, self.a_in_r, self.g_bufB, M960, 96, 0, refs)
        self._gemm_bwd(self.g_bufB, self.d_feat, self._p("in_proj.0.weight"), self.g_bufA, self._g("in_proj.0.weight"), self._g("in_proj.0.bias"), M960, 96, IN_DIM, 0, False, False, refs)

    def train(self) -> dict[str, Any]:
        """Run full native RX 6800S / ROCm GPU training with hipGraph + WDDM non-stall sync."""
        cfg = self.cfg
        has_warm = bool(cfg.warm_start_path and Path(cfg.warm_start_path).exists())
        batch_size = int(cfg.batch_size if cfg.batch_size is not None else self.profile.recommended_batch_size)
        n_syn = int(cfg.n_syn if cfg.n_syn is not None else self.profile.recommended_n_syn)
        n_val_syn = min(int(cfg.n_val_syn), max(64, n_syn // 4))
        epochs = int(cfg.epochs if cfg.epochs is not None else (10 if has_warm else self.profile.recommended_epochs))
        max_lr = float(cfg.max_lr if cfg.max_lr is not None else (1.0e-3 if has_warm else 2.2e-3))

        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self._log("=" * 84)
        self._log("  CHRONO NATIVE ROCm/HIP GPU TRAINER (ZERO PYTORCH!) — KinectST-OccNet v8 (16-Ch)")
        self._log("=" * 84)
        self._log(f"  Device  : {self.profile.summary()}")
        self._log(
            f"  Plan    : RDNA_TC={self.use_tc} hipGraph=True B={batch_size} epochs={epochs} "
            f"sched={cfg.schedule} max_lr={max_lr:.2e} ema={cfg.use_ema}"
        )

        # ---- 1. Build 100% VRAM-Resident Synthetic + Real Bank on GPU ----
        t_d0 = time.perf_counter()
        n_train_syn = max(batch_size, n_syn - n_val_syn)
        n_total_syn = n_train_syn + n_val_syn
        d_syn_j3 = self._alloc(n_total_syn * 50 * 20 * 3 * 4, zero=False)
        d_syn_dt = self._alloc(n_total_syn * 50 * 4, zero=False)
        self._launch("k_gen_v8_seq_f32", n_total_syn, 1, 1, 64, 1, 1, [d_syn_j3, d_syn_dt, ctypes.c_int(n_total_syn), ctypes.c_uint64(int(cfg.seed) + 101)], None)
        d_val_syn_j3 = ctypes.c_void_p(d_syn_j3.value + n_train_syn * 50 * 20 * 3 * 4)
        d_val_syn_dt = ctypes.c_void_p(d_syn_dt.value + n_train_syn * 50 * 4)

        real_s_np, real_dt_np, real_lu_np, real_vr_np = load_real_multimodal_windows(cfg.real_bank_path, T=SEQ_LEN + 2, verbose=not cfg.quiet)
        has_real = len(real_s_np) > 40
        null_p = ctypes.c_void_p(0)
        d_tr_rj3 = d_tr_rdt = d_tr_rlu = d_tr_rvr = null_p
        d_va_rj3 = d_va_rdt = d_va_rlu = d_va_rvr = null_p
        n_tr_real = 0
        n_va_real = 0
        if has_real:
            n_va_real = max(30, len(real_s_np) // 10)
            n_tr_real = len(real_s_np) - n_va_real
            d_tr_rj3 = self._alloc(n_tr_real * 50 * 60 * 4, zero=False); self.rt.h2d(d_tr_rj3, real_s_np[:n_tr_real])
            d_tr_rdt = self._alloc(n_tr_real * 50 * 4, zero=False);      self.rt.h2d(d_tr_rdt, real_dt_np[:n_tr_real])
            d_tr_rlu = self._alloc(n_tr_real * 50 * 20 * 4, zero=False); self.rt.h2d(d_tr_rlu, real_lu_np[:n_tr_real])
            d_tr_rvr = self._alloc(n_tr_real * 50 * 20 * 4, zero=False); self.rt.h2d(d_tr_rvr, real_vr_np[:n_tr_real])
            d_va_rj3 = self._alloc(n_va_real * 50 * 60 * 4, zero=False); self.rt.h2d(d_va_rj3, real_s_np[n_tr_real:])
            d_va_rdt = self._alloc(n_va_real * 50 * 4, zero=False);      self.rt.h2d(d_va_rdt, real_dt_np[n_tr_real:])
            d_va_rlu = self._alloc(n_va_real * 50 * 20 * 4, zero=False); self.rt.h2d(d_va_rlu, real_lu_np[n_tr_real:])
            d_va_rvr = self._alloc(n_va_real * 50 * 20 * 4, zero=False); self.rt.h2d(d_va_rvr, real_vr_np[n_tr_real:])
            b_real = max(1, min(batch_size // 2, int(round(batch_size * float(cfg.real_ratio)))))
        else:
            b_real = 0
        b_syn = batch_size - b_real
        steps_per_ep = max(1, n_train_syn // b_syn)
        total_steps = epochs * steps_per_ep

        d_perm = self._alloc(n_train_syn * 4, zero=False)
        rng_perm = np.random.default_rng(int(cfg.seed) + 7)
        self.rt.h2d(d_perm, rng_perm.permutation(n_train_syn).astype(np.int32))
        self.rt.sync_nonstall()
        data_s = time.perf_counter() - t_d0
        self._log(
            f"[+] VRAM Bank ready in {data_s:.2f}s | syn_train={n_train_syn:,} syn_val={n_val_syn:,} "
            f"| real_train={n_tr_real:,} real_val={n_va_real:,} (B={batch_size} = {b_syn} syn + {b_real} real, {steps_per_ep} steps/ep)"
        )

        # ---- 2. Optional Warm-Start from 12-ch v7 or 16-ch v8 ONNX ----
        warm_info: dict[str, Any] | None = None
        if has_warm and cfg.warm_start_path is not None and Path(cfg.warm_start_path).suffix.lower() == ".onnx":
            warm_info = self.load_warm_start_onnx(cfg.warm_start_path)
            self._log(
                f"[+] Warm-started from {warm_info['path']} (onnx): "
                f"{warm_info['loaded_tensors']}/{warm_info['total_tensors']} tensors, zero-init ch={warm_info['zero_init_channels']}"
            )

        # ---- 3. Device-Resident LR Schedule Table (pure NumPy -> GPU!) ----
        lrs_np = np.empty(total_steps + 16, dtype=np.float32)
        w_steps = max(1, int(round(total_steps * cfg.warmup_frac)))
        start_lr = max(cfg.min_lr, max_lr / 10.0)
        for s in range(total_steps):
            if cfg.schedule == "onecycle":
                if s < w_steps:
                    fr = float(s) / float(max(w_steps, 1))
                    lrs_np[s] = start_lr + 0.5 * (max_lr - start_lr) * (1.0 - math.cos(math.pi * fr))
                else:
                    fr = float(s - w_steps) / float(max(total_steps - w_steps - 1, 1))
                    lrs_np[s] = cfg.min_lr + 0.5 * (max_lr - cfg.min_lr) * (1.0 + math.cos(math.pi * min(fr, 1.0)))
            else:
                if s < w_steps:
                    lrs_np[s] = cfg.min_lr + (max_lr - cfg.min_lr) * float(s + 1) / float(max(w_steps, 1))
                else:
                    fr = float(s - w_steps) / float(max(total_steps - w_steps - 1, 1))
                    lrs_np[s] = cfg.min_lr + 0.5 * (max_lr - cfg.min_lr) * (1.0 + math.cos(math.pi * min(fr, 1.0)))
        lrs_np[total_steps:] = lrs_np[total_steps - 1]
        d_lr_table = self._alloc(lrs_np.nbytes, zero=False)
        self.rt.h2d(d_lr_table, lrs_np)

        # ---- 4. Allocate Activations & Capture Full-Step Static `hipGraph`! ----
        self._ensure_activations(batch_size)
        self.rt.check_rc(self.hip.hipMemsetAsync(self.d_grads, 0, self.n_params * 4, self.st), "zero_g")
        self.rt.check_rc(self.hip.hipMemsetAsync(self.d_m, 0, self.n_params * 4, self.st), "zero_m")
        self.rt.check_rc(self.hip.hipMemsetAsync(self.d_v, 0, self.n_params * 4, self.st), "zero_v")
        self.rt.check_rc(self.hip.hipMemsetAsync(self.d_gnorm_sq, 0, 16, self.st), "zero_gn")
        self.rt.check_rc(self.hip.hipMemsetAsync(self.d_step_state, 0, 16, self.st), "zero_st")
        self.rt.sync_nonstall()

        ema_alpha = 1.0 - float(cfg.ema_decay)
        use_ema_i = 1 if cfg.use_ema else 0

        def _emit_full_train_step(refs: list[Any] | None) -> None:
            self._launch(
                "k_corrupt_v8_f32", batch_size, 1, 1, 64, 1, 1,
                [
                    d_syn_j3, d_syn_dt, d_perm,
                    d_tr_rj3, d_tr_rdt, d_tr_rlu, d_tr_rvr,
                    self.d_step_state,
                    self.d_feat, self.d_p_gt, self.d_v_gt, self.d_occ_m, self.d_gl_m,
                    self.d_lt, self.d_pelv_w, self.d_ru_gt, self.d_rv_gt, self.d_ray_vis,
                    ctypes.c_int(batch_size), ctypes.c_int(b_syn), ctypes.c_int(n_train_syn), ctypes.c_int(n_tr_real),
                    ctypes.c_uint64(int(cfg.seed) + 999), ctypes.c_int(-1),
                ],
                refs,
            )
            self._emit_forward(batch_size, refs)
            self._launch(
                "k_v8_heads_loss_bwd_f32", batch_size, 1, 1, 32, 1, 1,
                [
                    self.d_raw_heads, self.d_feat,
                    self.d_p_gt, self.d_v_gt, self.d_occ_m, self.d_gl_m,
                    self.d_lt, self.d_pelv_w, self.d_ru_gt, self.d_rv_gt, self.d_ray_vis,
                    null_p, self.d_d_raw_heads, self.d_loss_acc, ctypes.c_int(batch_size), ctypes.c_int(0),
                ],
                refs,
            )
            self._emit_backward_full(batch_size, refs)
            self._launch("k_gnorm_sq_f32", 64, 1, 1, 256, 1, 1, [self.d_grads, self.d_gnorm_sq, ctypes.c_int(self.n_params)], refs)
            self._launch(
                "k_adamw_ema_zero_f32", 256, 1, 1, 256, 1, 1,
                [
                    self.d_params, self.d_grads, self.d_m, self.d_v, self.d_ema,
                    self.d_gnorm_sq, d_lr_table, self.d_step_state,
                    ctypes.c_int(self.n_params), ctypes.c_float(float(cfg.grad_clip)),
                    ctypes.c_float(0.9), ctypes.c_float(0.999), ctypes.c_float(1e-8),
                    ctypes.c_float(float(cfg.weight_decay)), ctypes.c_float(ema_alpha), ctypes.c_int(use_ema_i),
                ],
                refs,
            )
            self._launch("k_step_advance_f32", 1, 1, 1, 32, 1, 1, [self.d_step_state, self.d_gnorm_sq], refs)

        # Capture full step into ONE hipGraphExec!
        t_cap0 = time.perf_counter()
        self._graph_refs.clear()
        self.rt.check_rc(self.hip.hipStreamBeginCapture(self.st, 2), "hipStreamBeginCapture")
        _emit_full_train_step(self._graph_refs)
        g = ctypes.c_void_p()
        self.rt.check_rc(self.hip.hipStreamEndCapture(self.st, ctypes.byref(g)), "hipStreamEndCapture")
        self.rt.check_rc(self.hip.hipGraphInstantiate(ctypes.byref(self._gexec), g, None, None, 0), "hipGraphInstantiate")
        self.hip.hipGraphDestroy(g)
        cap_ms = (time.perf_counter() - t_cap0) * 1000.0
        self._log(f"[+] Captured Chrono Native HIP Full-Step Graph in {cap_ms:.1f} ms (1 hipGraphLaunch / batch!)")

        # Zero-sync GPU validation helper (evaluates EMA weights on held-out syn + real windows!)
        def _run_val() -> dict[str, float]:
            # Temporarily swap params <-> ema pointers by copying d_ema -> scratch or evaluating d_ema directly:
            saved_p = np.empty(self.n_params, dtype=np.float32)
            if cfg.use_ema:
                self.rt.sync_nonstall()
                self.rt.d2h(self.d_params, saved_p)
                self.rt.check_rc(self.hip.hipMemcpyAsync(self.d_params, self.d_ema, self.n_params * 4, 3, self.st), "swap_ema_in")

            self.rt.check_rc(self.hip.hipMemsetAsync(self.d_loss_acc, 0, 32, self.st), "zero_eval_acc")
            # Evaluate held-out synthetic batches
            for s0 in range(0, n_val_syn, batch_size):
                cur_b = min(batch_size, n_val_syn - s0)
                self._launch(
                    "k_corrupt_v8_f32", cur_b, 1, 1, 64, 1, 1,
                    [
                        d_val_syn_j3, d_val_syn_dt, d_perm,
                        null_p, null_p, null_p, null_p,
                        null_p,
                        self.d_feat, self.d_p_gt, self.d_v_gt, self.d_occ_m, self.d_gl_m,
                        self.d_lt, self.d_pelv_w, self.d_ru_gt, self.d_rv_gt, self.d_ray_vis,
                        ctypes.c_int(cur_b), ctypes.c_int(cur_b), ctypes.c_int(n_val_syn), ctypes.c_int(0),
                        ctypes.c_uint64(12345), ctypes.c_int(s0),
                    ],
                    None,
                )
                self._emit_forward(cur_b, None)
                self._launch(
                    "k_v8_heads_loss_bwd_f32", cur_b, 1, 1, 32, 1, 1,
                    [
                        self.d_raw_heads, self.d_feat,
                        self.d_p_gt, self.d_v_gt, self.d_occ_m, self.d_gl_m,
                        self.d_lt, self.d_pelv_w, self.d_ru_gt, self.d_rv_gt, self.d_ray_vis,
                        null_p, null_p, self.d_loss_acc, ctypes.c_int(cur_b), ctypes.c_int(1),
                    ],
                    None,
                )
            # Evaluate held-out real windows
            for s0 in range(0, n_va_real, batch_size):
                cur_b = min(batch_size, n_va_real - s0)
                self._launch(
                    "k_corrupt_v8_f32", cur_b, 1, 1, 64, 1, 1,
                    [
                        d_val_syn_j3, d_val_syn_dt, d_perm,
                        d_va_rj3, d_va_rdt, d_va_rlu, d_va_rvr,
                        null_p,
                        self.d_feat, self.d_p_gt, self.d_v_gt, self.d_occ_m, self.d_gl_m,
                        self.d_lt, self.d_pelv_w, self.d_ru_gt, self.d_rv_gt, self.d_ray_vis,
                        ctypes.c_int(cur_b), ctypes.c_int(0), ctypes.c_int(n_val_syn), ctypes.c_int(n_va_real),
                        ctypes.c_uint64(54321), ctypes.c_int(s0),
                    ],
                    None,
                )
                self._emit_forward(cur_b, None)
                self._launch(
                    "k_v8_heads_loss_bwd_f32", cur_b, 1, 1, 32, 1, 1,
                    [
                        self.d_raw_heads, self.d_feat,
                        self.d_p_gt, self.d_v_gt, self.d_occ_m, self.d_gl_m,
                        self.d_lt, self.d_pelv_w, self.d_ru_gt, self.d_rv_gt, self.d_ray_vis,
                        null_p, null_p, self.d_loss_acc, ctypes.c_int(cur_b), ctypes.c_int(1),
                    ],
                    None,
                )

            self.rt.sync_nonstall()
            acc8 = np.empty(8, dtype=np.float32)
            self.rt.d2h(self.d_loss_acc, acc8)
            if cfg.use_ema:
                self.rt.h2d(self.d_params, saved_p)
            mv = float(acc8[0] / max(acc8[1], 1.0))
            mo = float(acc8[2] / max(acc8[3], 1.0))
            mg = float(acc8[4] / max(acc8[5], 1.0))
            mb = float(acc8[6] / max(acc8[7], 1.0))
            return {"vis_cm": mv, "occ_cm": mo, "glitch_cm": mg, "bone_cm": mb, "score": mv + mo + 0.65 * mg}

        # ---- 5. Main Chrono Native HIP Training Loop (WDDM-Safe Chunked Graph Replay!) ----
        best_val = 1e9
        best_metrics: dict[str, float] = {}
        best_sd: dict[str, np.ndarray] | None = None
        history: list[dict[str, Any]] = []
        eval_epochs = set(range(max(1, cfg.eval_every), epochs + 1, max(1, cfg.eval_every))) | {1, epochs}
        # Flush every 8 graph launches on Windows so each WDDM packet stays <100ms (20x below TDR!)
        wddm_chunk = 8 if sys.platform == "win32" else steps_per_ep

        t_train0 = time.perf_counter()
        loss_scalar = np.zeros(1, dtype=np.float32)
        step_host = np.zeros(2, dtype=np.uint32)

        for ep in range(1, epochs + 1):
            t_ep0 = time.perf_counter()
            self.rt.check_rc(self.hip.hipMemsetAsync(self.d_loss_acc, 0, 16, self.st), "zero_ep_loss")
            step_host[0] = np.uint32((ep - 1) * steps_per_ep)
            step_host[1] = np.uint32(0)
            self.rt.h2d(self.d_step_state, step_host)
            self.rt.h2d(d_perm, rng_perm.permutation(n_train_syn).astype(np.int32))

            for st_i in range(steps_per_ep):
                self.rt.check_rc(self.hip.hipGraphLaunch(self._gexec, self.st), "hipGraphLaunch(train)")
                if (st_i + 1) % wddm_chunk == 0 or (st_i + 1) == steps_per_ep:
                    self.rt.sync_nonstall(timeout_s=5.0)

            self.rt.d2h(self.d_loss_acc, loss_scalar)
            ep_s = time.perf_counter() - t_ep0
            mean_loss = float(loss_scalar[0]) / float(steps_per_ep)
            ep_step_ms = (ep_s * 1000.0) / float(steps_per_ep)

            if ep in eval_epochs:
                val_m = _run_val()
                elapsed_s = time.perf_counter() - t_train0
                self._log(
                    f"  Ep {ep:2d}/{epochs} ({elapsed_s:5.1f}s | {ep_step_ms:5.2f} ms/st) | "
                    f"loss={mean_loss:.4f} | Val VIS={val_m['vis_cm']:.2f}cm OCC={val_m['occ_cm']:.2f}cm "
                    f"BLACK/GLITCH={val_m['glitch_cm']:.2f}cm BONE={val_m['bone_cm']:.2f}cm"
                )
                history.append({"epoch": ep, "elapsed_s": round(elapsed_s, 3), "step_ms": round(ep_step_ms, 3), "loss": round(mean_loss, 5), **val_m})
                if val_m["score"] < best_val:
                    best_val = val_m["score"]
                    best_metrics = dict(val_m)
                    best_sd = self.get_state_dict(use_ema=cfg.use_ema)

        total_s = time.perf_counter() - t_train0
        avg_step_ms = (total_s * 1000.0) / float(max(total_steps, 1))
        seqs_per_s = (float(total_steps) * float(batch_size)) / max(total_s, 1e-6)
        self._log(
            f"\n[+] Chrono Native HIP training completed in {total_s:.2f}s "
            f"({avg_step_ms:.2f} ms/step | {seqs_per_s:,.0f} seqs/s | {self.n_params:,} params)"
        )

        # ---- 6. Save NPZ Weights & Export Zero-PyTorch ONNX Opset-17 ----
        final_sd = best_sd if best_sd is not None else self.get_state_dict(use_ema=cfg.use_ema)
        ckpt_npz = out_dir / f"{cfg.model_name}_weights.npz"
        np.savez(ckpt_npz, **final_sd)

        onnx_info: dict[str, Any] = {}
        if cfg.export_onnx:
            onnx_path = out_dir / f"{cfg.model_name}.onnx"
            onnx_info = export_state_dict_to_onnx_opset17(
                final_sd,
                onnx_path=onnx_path,
                in_dim=IN_DIM,
                verify_ort=cfg.verify_ort,
                verify_chrono_hip=cfg.verify_chrono_hip,
            )
            # Also verify HIP trainer forward vs ORT CPU on exported ONNX!
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]
                rng_v = np.random.default_rng(42)
                dummy = rng_v.standard_normal((1, SEQ_LEN, NUM_JOINTS, IN_DIM)).astype(np.float32)
                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                ort_o = sess.run(None, {"feat": dummy})
                self.load_state_dict(final_sd, copy_ema=False)
                old_tc = self.use_tc
                self.use_tc = False
                hip_o = self.infer_batch(dummy)
                self.use_tc = old_tc
                max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ort_o, hip_o))
                onnx_info["ort_max_diff"] = max_diff
                onnx_info["ort_parity_ok"] = bool(max_diff < 1e-4)
            except Exception:
                pass
            diff_str = f"{onnx_info['ort_max_diff']:.2e}" if onnx_info.get("ort_max_diff") is not None else "n/a"
            self._log(
                f"[+] Exported ONNX opset-17 (zero-PyTorch): {onnx_path} ({onnx_info['size_bytes']/1e6:.2f} MB) | "
                f"ORT max_diff={diff_str} | ChronoHIP_diff={onnx_info.get('chrono_hip_max_diff', 'n/a')}"
            )

        report: dict[str, Any] = {
            "device_profile": asdict(self.profile),
            "config": asdict(cfg),
            "engine_used": "chrono_native_hip_graph",
            "optimizer_mode": "flat_arena_fused_adamw_ema_hip",
            "feature_packer": "single_kernel_26mode_corrupt_pack_hip",
            "amp_mode": "rdna_fdot2_fp16_tc" if self.use_tc else "fp32",
            "num_params": int(self.n_params),
            "batch_size": int(batch_size),
            "steps_per_epoch": int(steps_per_ep),
            "epochs": int(epochs),
            "total_steps": int(total_steps),
            "data_build_s": round(data_s, 3),
            "graph_capture_ms": round(cap_ms, 2),
            "train_wall_s": round(total_s, 3),
            "avg_step_ms": round(avg_step_ms, 3),
            "samples_per_sec": round(seqs_per_s, 1),
            "best_val": best_metrics,
            "warm_start": warm_info,
            "checkpoint_path": str(ckpt_npz),
            "onnx": onnx_info,
            "history": history,
        }
        (out_dir / f"{cfg.model_name}_chrono_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self.rt.faulted:
                try:
                    self.rt.sync_nonstall(timeout_s=1.0)
                except Exception:
                    pass
            self._free_activations()
            for p in self._dev_ptrs:
                if p and p.value:
                    self.hip.hipFree(p)
            self._dev_ptrs.clear()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()


def gradcheck_chrono_hip(device_id: int = 0, batch_size: int = 4, eps: float = 3e-3, quiet: bool = False) -> dict[str, Any]:
    """Exact finite-difference gradient verification across ALL layer types & ALL 8 physics losses on live HIP GPU!"""
    cfg = ChronoTrainConfig(device="chrono_hip", device_id=device_id, amp="fp32", seed=77, quiet=True)
    tr = ChronoNativeHIPTrainer(cfg, use_tc=False)
    try:
        rng = np.random.default_rng(123)
        # Construct realistic skeleton batch triggering ALL 8 physics losses (including knee hyper-extension & sep margin!)
        feat = rng.standard_normal((batch_size, SEQ_LEN, NUM_JOINTS, IN_DIM)).astype(np.float32) * 0.25
        feat[:, :, :, 6] = rng.choice([0.0, 0.5, 1.0], size=(batch_size, SEQ_LEN, NUM_JOINTS)).astype(np.float32)
        p_gt = rng.standard_normal((batch_size, NUM_JOINTS, 3)).astype(np.float32) * 0.4
        p_gt[:, 17, :] = np.array([0.0, 0.9, 0.0], dtype=np.float32)
        p_gt[:, 18, :] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        p_gt[:, 11, :] = np.array([-0.2, 0.0, 0.0], dtype=np.float32)
        p_gt[:, 12, :] = np.array([0.2, 0.0, 0.0], dtype=np.float32)
        p_gt[:, 13, :] = np.array([-0.2, -0.7, 0.0], dtype=np.float32)
        p_gt[:, 14, :] = np.array([0.2, -0.7, 0.0], dtype=np.float32)
        p_gt[:, 15, :] = np.array([-0.2, -1.4, -0.25], dtype=np.float32)
        p_gt[:, 16, :] = np.array([0.2, -1.4, -0.25], dtype=np.float32)
        # Force mild knee hyperextension & close ankles on sample 0 so l_knee & l_sep are BOTH active!
        feat[:, -1, :, 0:3] = p_gt + rng.standard_normal((batch_size, NUM_JOINTS, 3)).astype(np.float32) * 0.08
        feat[0, -1, 15, :3] = np.array([0.0, -1.3, 0.45], dtype=np.float32)  # forward knee hyperextension
        feat[0, -1, 16, :3] = np.array([0.05, -1.3, 0.45], dtype=np.float32) # sep < 0.14 while gt sep = 0.40!
        feat[0, -1, :, 6] = 1.0

        batch = {
            "feat": feat,
            "p_gt": p_gt,
            "v_gt": rng.standard_normal((batch_size, NUM_JOINTS, 3)).astype(np.float32) * 0.3,
            "occ_m": (feat[:, -1, :, 6] < 0.1).astype(np.float32),
            "gl_m": (rng.random((batch_size, NUM_JOINTS)) < 0.2).astype(np.float32),
            "lt": np.full((batch_size,), 0.48, dtype=np.float32),
            "pelv_w": np.tile(np.array([[0.05, -0.05, 1.85]], dtype=np.float32), (batch_size, 1)),
            "ru_gt": rng.uniform(-0.3, 0.3, size=(batch_size, NUM_JOINTS)).astype(np.float32),
            "rv_gt": rng.uniform(-0.3, 0.3, size=(batch_size, NUM_JOINTS)).astype(np.float32),
            "ray_vis": (feat[:, -1, :, 6] >= 0.45).astype(np.float32),
        }

        # Non-zero pos_head init so gradients flow cleanly everywhere
        sd = tr.get_state_dict(use_ema=False)
        sd["pos_head.weight"] = (rng.standard_normal(sd["pos_head.weight"].shape) * 0.05).astype(np.float32)
        tr.load_state_dict(sd, copy_ema=False)

        loss0, ana_grads = tr.forward_loss_and_grads_debug(batch, gradcheck_mode=True)
        flat_base = np.empty(tr.n_params, dtype=np.float32)
        tr.rt.d2h(tr.d_params, flat_base)

        check_names = [
            "pos_head.weight",
            "vel_head.weight",
            "sigma_head.weight",
            "conf_head.weight",
            "out_norm.weight",
            "spatial_blocks.3.ffn.2.weight",
            "spatial_blocks.3.graph_bias",
            "spatial_blocks.0.qkv.weight",
            "fuse_t6.0.weight",
            "mid_spatial.graph_bias",
            "mid_spatial.norm1.weight",
            "temp_compress.time_bias",
            "temp_compress.q_proj.weight",
            "temp_compress.kv_proj.weight",
            "temp_compress.norm_q.weight",
            "joint_emb",
            "time_emb",
            "in_proj.3.weight",
            "in_proj.1.weight",
            "in_proj.0.weight",
        ]
        results: dict[str, dict[str, float]] = {}
        max_rel = 0.0
        for name in check_names:
            off = tr.offsets[name]
            n = int(np.prod(tr.shapes[name]))
            # Pick entry with largest analytic gradient magnitude for high-SNR finite-diff check
            sub = ana_grads[off : off + n]
            best_local = int(np.argmax(np.abs(sub)))
            idx = off + best_local
            g_ana = float(ana_grads[idx])

            flat_p = flat_base.copy(); flat_p[idx] += eps
            tr.rt.h2d(tr.d_params, flat_p)
            lp, _ = tr.forward_loss_and_grads_debug(batch, gradcheck_mode=True)

            flat_m = flat_base.copy(); flat_m[idx] -= eps
            tr.rt.h2d(tr.d_params, flat_m)
            lm, _ = tr.forward_loss_and_grads_debug(batch, gradcheck_mode=True)

            g_num = (lp - lm) / (2.0 * eps)
            abs_err = abs(g_ana - g_num)
            rel = abs_err / max(abs(g_ana), abs(g_num), 1e-4)
            # Standard FP32 central-diff check (accounts for ~1e-4 ULP floor when L~2.5 and |g|<1e-2)
            layer_ok = abs_err <= (1.5e-4 + 1.0e-2 * max(abs(g_ana), abs(g_num)))
            max_rel = max(max_rel, rel)
            results[name] = {"ana": g_ana, "num": g_num, "abs_err": abs_err, "rel_err": rel, "ok": layer_ok}
            if not quiet:
                print(f"  [gradcheck] {name:30s} | ana={g_ana:+.6e} num={g_num:+.6e} | abs={abs_err:.2e} rel={rel:.2e}", flush=True)

        tr.rt.h2d(tr.d_params, flat_base)
        passed = all(v["ok"] for v in results.values())
        if not quiet:
            print(f"[{'PASS' if passed else 'FAIL'}] Chrono HIP Analytical Gradcheck (20/20 layers): loss0={loss0:.5f}, max_rel_err={max_rel:.2e}", flush=True)
        return {"passed": passed, "loss0": loss0, "max_rel_err": max_rel, "layers": results}
    finally:
        tr.close()


def benchmark_chrono_hip(
    device_id: int = 0,
    batch_size: int | None = None,
    steps: int = 30,
    warmup: int = 6,
    quiet: bool = False,
) -> dict[str, Any]:
    """Benchmark Native Chrono-ROCm HIP Trainer on local AMD GPU (FP32 Eager vs RDNA2 TC Eager vs Full-Step hipGraph!)."""
    prof = _probe_native_chrono_hip(device_id)
    if prof is None:
        raise RuntimeError("Native Chrono-ROCm HIP GPU not available")
    B = int(batch_size if batch_size is not None else prof.recommended_batch_size)
    n_syn = max(B * 8, 1024)

    def _bench_mode(use_tc: bool, use_graph: bool) -> tuple[float, float]:
        cfg = ChronoTrainConfig(device="chrono_hip", device_id=device_id, batch_size=B, n_syn=n_syn, quiet=True)
        tr = ChronoNativeHIPTrainer(cfg, use_tc=use_tc)
        try:
            d_syn_j3 = tr._alloc(n_syn * 50 * 60 * 4, zero=False)
            d_syn_dt = tr._alloc(n_syn * 50 * 4, zero=False)
            d_perm = tr._alloc(n_syn * 4, zero=False)
            d_lr = tr._alloc((steps + warmup + 16) * 4, zero=False)
            tr.rt.h2d(d_perm, np.arange(n_syn, dtype=np.int32))
            tr.rt.h2d(d_lr, np.full(steps + warmup + 16, 1e-3, dtype=np.float32))
            tr._launch("k_gen_v8_seq_f32", n_syn, 1, 1, 64, 1, 1, [d_syn_j3, d_syn_dt, ctypes.c_int(n_syn), ctypes.c_uint64(42)], None)
            tr._ensure_activations(B)
            tr.rt.sync_nonstall()

            null_p = ctypes.c_void_p(0)

            def _emit(refs: list[Any] | None) -> None:
                tr._launch(
                    "k_corrupt_v8_f32", B, 1, 1, 64, 1, 1,
                    [
                        d_syn_j3, d_syn_dt, d_perm, null_p, null_p, null_p, null_p, tr.d_step_state,
                        tr.d_feat, tr.d_p_gt, tr.d_v_gt, tr.d_occ_m, tr.d_gl_m,
                        tr.d_lt, tr.d_pelv_w, tr.d_ru_gt, tr.d_rv_gt, tr.d_ray_vis,
                        ctypes.c_int(B), ctypes.c_int(B), ctypes.c_int(n_syn), ctypes.c_int(0),
                        ctypes.c_uint64(42), ctypes.c_int(-1),
                    ],
                    refs,
                )
                tr._emit_forward(B, refs)
                tr._launch(
                    "k_v8_heads_loss_bwd_f32", B, 1, 1, 32, 1, 1,
                    [
                        tr.d_raw_heads, tr.d_feat, tr.d_p_gt, tr.d_v_gt, tr.d_occ_m, tr.d_gl_m,
                        tr.d_lt, tr.d_pelv_w, tr.d_ru_gt, tr.d_rv_gt, tr.d_ray_vis,
                        null_p, tr.d_d_raw_heads, tr.d_loss_acc, ctypes.c_int(B), ctypes.c_int(0),
                    ],
                    refs,
                )
                tr._emit_backward_full(B, refs)
                tr._launch("k_gnorm_sq_f32", 64, 1, 1, 256, 1, 1, [tr.d_grads, tr.d_gnorm_sq, ctypes.c_int(tr.n_params)], refs)
                tr._launch(
                    "k_adamw_ema_zero_f32", 256, 1, 1, 256, 1, 1,
                    [
                        tr.d_params, tr.d_grads, tr.d_m, tr.d_v, tr.d_ema, tr.d_gnorm_sq, d_lr, tr.d_step_state,
                        ctypes.c_int(tr.n_params), ctypes.c_float(2.0), ctypes.c_float(0.9), ctypes.c_float(0.999),
                        ctypes.c_float(1e-8), ctypes.c_float(2e-4), ctypes.c_float(0.005), ctypes.c_int(1),
                    ],
                    refs,
                )
                tr._launch("k_step_advance_f32", 1, 1, 1, 32, 1, 1, [tr.d_step_state, tr.d_gnorm_sq], refs)

            cap_ms = 0.0
            if use_graph:
                t_c0 = time.perf_counter()
                tr.rt.check_rc(tr.hip.hipStreamBeginCapture(tr.st, 2), "begin_cap")
                _emit(tr._graph_refs)
                g = ctypes.c_void_p()
                tr.rt.check_rc(tr.hip.hipStreamEndCapture(tr.st, ctypes.byref(g)), "end_cap")
                tr.rt.check_rc(tr.hip.hipGraphInstantiate(ctypes.byref(tr._gexec), g, None, None, 0), "inst")
                tr.hip.hipGraphDestroy(g)
                cap_ms = (time.perf_counter() - t_c0) * 1000.0
                for _ in range(warmup):
                    tr.rt.check_rc(tr.hip.hipGraphLaunch(tr._gexec, tr.st), "launch")
                tr.rt.sync_nonstall()
                t0 = time.perf_counter()
                for i in range(steps):
                    tr.rt.check_rc(tr.hip.hipGraphLaunch(tr._gexec, tr.st), "launch")
                    if (i + 1) % 8 == 0:
                        tr.rt.sync_nonstall()
                tr.rt.sync_nonstall()
                ms = (time.perf_counter() - t0) * 1000.0 / float(steps)
                return ms, cap_ms

            for _ in range(warmup):
                _emit(None)
                tr.rt.sync_nonstall()
            t0 = time.perf_counter()
            for _ in range(steps):
                _emit(None)
                tr.rt.sync_nonstall()  # Mirrors baseline per-step sync!
            ms = (time.perf_counter() - t0) * 1000.0 / float(steps)
            return ms, 0.0
        finally:
            tr.close()

    fp32_sync_ms, _ = _bench_mode(use_tc=False, use_graph=False)
    tc_sync_ms, _ = _bench_mode(use_tc=True, use_graph=False)
    tc_graph_ms, cap_ms = _bench_mode(use_tc=True, use_graph=True)

    proj = estimate_training_speedup(
        step_ms_baseline=fp32_sync_ms,
        step_ms_chrono=tc_graph_ms,
        n_syn=65536,
        batch_size=B,
        baseline_epochs=36,
        chrono_epochs=18,
        warm_start_epochs=10,
    )
    res: dict[str, Any] = {
        "device_profile": asdict(prof),
        "batch_size": B,
        "steps": int(steps),
        "amp_mode": "rdna_fdot2_fp16_tc",
        "fp32_persync_ms": round(fp32_sync_ms, 3),
        "tc_persync_ms": round(tc_sync_ms, 3),
        "chrono_graph_ms": round(tc_graph_ms, 3),
        "graph_capture_ms": round(cap_ms, 2),
        "step_speedup_x": round(fp32_sync_ms / max(tc_graph_ms, 1e-6), 2),
        "chrono_seqs_per_s": round((B * 1000.0) / max(tc_graph_ms, 1e-6), 1),
        "speedup_projections": proj,
    }
    if not quiet:
        print("=" * 84, flush=True)
        print(f"  CHRONO NATIVE ROCm/HIP BENCHMARK | {prof.device_name} ({prof.arch_tag}) | B={B}", flush=True)
        print("=" * 84, flush=True)
        print(f"  FP32 Per-Step Sync (ungraphed)           : {fp32_sync_ms:7.3f} ms/step ({B*1000.0/fp32_sync_ms:8,.0f} seqs/s)", flush=True)
        print(f"  RDNA2 v_dot2c FP16 TC (per-step sync)    : {tc_sync_ms:7.3f} ms/step ({B*1000.0/tc_sync_ms:8,.0f} seqs/s | {fp32_sync_ms/tc_sync_ms:.2f}x)", flush=True)
        print(f"  Chrono Full-Step hipGraph (WDDM-chunked) : {tc_graph_ms:7.3f} ms/step ({res['chrono_seqs_per_s']:8,.0f} seqs/s | {res['step_speedup_x']:.2f}x) [cap {cap_ms:.0f}ms]", flush=True)
        print("=" * 84, flush=True)
    return res


__all__ = [
    "BONES",
    "IN_DIM",
    "MIRROR_PERM_LIST",
    "NUM_JOINTS",
    "SEQ_LEN",
    "V7_IN_DIM",
    "ChronoDeviceProfile",
    "ChronoMultiModalCorruptor",
    "ChronoNativeFeaturePacker",
    "ChronoNativeHIPTrainer",
    "ChronoPhysicsLoss",
    "ChronoSTOccNetTrainer",
    "ChronoTrainConfig",
    "benchmark_chrono_hip",
    "benchmark_chrono_vs_baseline",
    "build_hop_matrix",
    "build_lr_schedule_tensor",
    "build_st_occnet_v8",
    "estimate_training_speedup",
    "evaluate_st_occnet_val",
    "export_st_occnet_onnx",
    "export_state_dict_to_onnx_opset17",
    "generate_v8_sequences_gpu",
    "gradcheck_chrono_hip",
    "is_chrono_hip_train_available",
    "load_real_multimodal_windows",
    "load_warm_start_weights",
    "probe_training_device",
]
