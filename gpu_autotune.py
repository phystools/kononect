"""Chrono-Style Multi-Vendor Modern GPU & iGPU Architecture Auto-Detection & Runtime Optimizer for Kononect.

Automatically probes live GPU & iGPU silicon across every modern vendor (mirroring `phystools/Chrono`'s
microarchitectural silicon registry in `chrono/native/gpu_runtime.hpp` & `chrono/autotune.py`):
  - NVIDIA CUDA / TensorRT (`sm_75..sm_120+`: Turing T4, Ampere A100/RTX 30, Ada L4/RTX 40, Hopper H100,
    Blackwell B100/B200/RTX 5090/RTX PRO 6000, and CUDA UMA Jetson/Orin/GB10):
      Live `nvcuda.dll` / `libcuda.so` Driver API probing + live TensorRT (`nvinfer`) verification ->
      FP16/BF16/FP8 Tensor Cores + `TensorrtExecutionProvider` (per-arch cached FP16 engine + timing cache +
      VRAM-aware workspace) -> `CUDAExecutionProvider` (persistent GPU IO-Binding + smart cuDNN algo search)
      + optional standalone Chrono-CUDA (`nvrtc` + `cuGraphLaunch`) path.
  - AMD ROCm / HIP dGPU & Ryzen APU iGPU (`gfx103x..gfx120x` RDNA2/3/3.5/4, `gfx90a`/`gfx942`/`gfx950` CDNA2/3/4,
    and first-class Ryzen iGPUs: `gfx1035` 680M, `gfx1036`, `gfx1103` 780M, `gfx1150` 890M, `gfx1151` 8060S Strix Halo, `gfx90c`):
      Live `amdhip64_6` (NEVER `amdhip64_7.dll` on Windows) + ROCm-ABI-safe `hipDeviceGetAttribute` + dynamic `hiprtc`
      -> Chrono-ROCm Native Zero-Sync HIP Graph Engine (`v_dot2c_f32_f16` / Wave32 Flash-SDPA / 128x64 & Split-K GEMM /
      fused affine crop & DARK-Pose) -> `MIGraphXExecutionProvider` / `ROCMExecutionProvider` -> `DmlExecutionProvider`.
  - Intel Arc (`Xe-HPG` Alchemist / `Xe2` Battlemage) & Core Ultra iGPU/NPU (Windows & Linux):
      `OpenVINOExecutionProvider` (`GPU_FP16` + `PERFORMANCE_HINT=LATENCY` + persistent `cache_dir`) ->
      `DmlExecutionProvider` -> `CPUExecutionProvider`.
  - Apple Silicon (`M1..M6+` Apple7..Apple10+ Unified Memory + ANE):
      `CoreMLExecutionProvider` (`MLProgram` + `MLComputeUnits=ALL` + `SpecializationStrategy=FastPrediction` +
      `ModelCacheDirectory`, Apple Neural Engine + Metal GPU).
  - Heterogeneous Dual-GPU Offload (Windows DXGI `dxgi.dll`):
      Automatically discovers discrete primary GPU (`device_id`) + secondary integrated GPU (`secondary_igpu_id`)
      using true DXGI adapter indices to offload async `YOLO11-Seg` onto the idle iGPU with 0% dGPU contention!
  - Universal CPU SIMD (`AVX-512` / `AVX2` / `NEON`):
      True physical-core thread capping + `allow_spinning=0` + ORT 1.24 `SimplifiedLayerNormFusion` crash guard.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import importlib.util
import json
import os
import platform
import re
import struct
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None  # type: ignore[assignment]

try:
    import chronologic_engine as _ce  # optional: pip install chronologic-engine
except Exception:
    try:
        import chrono_engine as _ce  # backwards-compat shim
    except Exception:
        _ce = None  # type: ignore[assignment]


def _get_chrono_engine() -> Any | None:
    """Return optional `chronologic_engine` (or compat `chrono_engine`) module when installed."""
    for mod_name in ("chronologic_engine", "chrono_engine"):
        if mod_name in sys.modules:
            mod = sys.modules[mod_name]
            return mod if mod is not None else None
    return _ce


def is_chrono_engine_available() -> bool:
    """Return True when optional `phystools-chrono-engine` is importable."""
    return _get_chrono_engine() is not None


# Per-process registry of Windows DirectML adapter indices initialized via Kononect.
# Lets `check_wddm_directml_safety(device_id=0)` distinguish safe secondary-iGPU DML (`device_id=1`)
# from an actual `device_id=0` DirectML + ROCm-HIP WDDM collision!
_DML_ACTIVE_DEVICE_IDS: set[int] = set()


def register_active_dml_device(device_id: int) -> None:
    """Record a DirectML adapter index initialized in this process for per-device WDDM safety."""
    try:
        _DML_ACTIVE_DEVICE_IDS.add(int(device_id))
    except Exception:
        pass


def get_active_dml_devices() -> frozenset[int]:
    """Return all DirectML adapter indices registered in this process."""
    return frozenset(_DML_ACTIVE_DEVICE_IDS)


def _is_chrono_hip_active_on(device_id: int) -> bool:
    """Return True if `kinect_chrono_gpu._HipRuntime` or `ChronoGpuPoseContext` already holds `device_id`."""
    did = int(device_id)
    mod = sys.modules.get("kinect_chrono_gpu")
    if mod is not None:
        hip_cls = getattr(mod, "_HipRuntime", None)
        insts = getattr(hip_cls, "_instances", None)
        if isinstance(insts, dict) and did in insts:
            return True
    pmod = sys.modules.get("kononect.chrono_gpu_pose")
    if pmod is not None:
        pcls = getattr(pmod, "ChronoGpuPoseContext", None)
        pinsts = getattr(pcls, "_instances", None)
        if isinstance(pinsts, dict) and did in pinsts:
            ctx = pinsts[did]
            if getattr(ctx, "backend", "") == "rocm":
                return True
    return False


def _is_chrono_cuda_active_on(device_id: int) -> bool:
    """Return True if `kinect_chrono_gpu._CudaRuntime` or `ChronoGpuPoseContext(cuda)` already holds `device_id`."""
    did = int(device_id)
    mod = sys.modules.get("kinect_chrono_gpu")
    if mod is not None:
        cu_cls = getattr(mod, "_CudaRuntime", None)
        insts = getattr(cu_cls, "_instances", None)
        if isinstance(insts, dict) and did in insts:
            return True
    pmod = sys.modules.get("kononect.chrono_gpu_pose")
    if pmod is not None:
        pcls = getattr(pmod, "ChronoGpuPoseContext", None)
        pinsts = getattr(pcls, "_instances", None)
        if isinstance(pinsts, dict) and did in pinsts:
            ctx = pinsts[did]
            if getattr(ctx, "backend", "") == "cuda":
                return True
    return False


def is_chrono_gpu_active_on(device_id: int) -> bool:
    """Return True if native Chrono-ROCm OR Chrono-CUDA kernels already own `device_id`."""
    return _is_chrono_hip_active_on(device_id) or _is_chrono_cuda_active_on(device_id)


is_chrono_hip_active_on = _is_chrono_hip_active_on
is_chrono_cuda_active_on = _is_chrono_cuda_active_on


VENDOR_IDS = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x8086: "intel",
    0x5143: "qualcomm",
    0x1414: "microsoft",
}

# Verified ROCm 6.x AMD HIP hipDeviceAttribute_t enum values (from hip_runtime_api.h)
_HIP_ATTR_CLOCK_RATE = 5
_HIP_ATTR_INTEGRATED = 16
_HIP_ATTR_L2_CACHE_SIZE = 19
_HIP_ATTR_MULTIPROCESSOR_COUNT = 63
_HIP_ATTR_WARP_SIZE = 87

# AMD Ryzen APU integrated GPU GFX targets (first-class Chrono iGPU-Turbo support!)
AMD_APU_ARCH_PREFIXES = ("gfx1035", "gfx1036", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx90c")


@dataclass(frozen=True)
class AdapterInfo:
    """Enumerated hardware graphics adapter (DXGI / CUDA / HIP / Metal / DRM)."""

    index: int
    vendor: str
    vendor_id: int
    device_id_pci: int
    name: str
    dedicated_vram_bytes: int
    shared_mem_bytes: int
    is_integrated: bool
    is_software: bool = False

    @property
    def vram_gb(self) -> float:
        mem = self.shared_mem_bytes if self.is_integrated and self.dedicated_vram_bytes < (1 << 30) else self.dedicated_vram_bytes
        return float(mem) / float(1024 ** 3)


@dataclass(frozen=True)
class GpuArchTuning:
    """Chrono-style microarchitectural silicon tuning matrix (mirror of `chrono/native/gpu_runtime.hpp`)."""

    arch_tag: str
    is_igpu: bool
    recommended_max_batch: int
    prefer_graph: bool
    recommended_fp8: bool
    sync_yield_ms: float
    l2_cache_bytes: int = 0


class GpuInitializationError(RuntimeError):
    """Raised loudly when GPU initialization fails and silent CPU execution is refused."""

    def __init__(
        self,
        message: str,
        *,
        component: str = "gpu",
        reasons: Sequence[str] = (),
        detected_gpus: Sequence[str] = (),
        attempted_providers: Sequence[str] = (),
    ) -> None:
        self.component = str(component)
        self.reasons = tuple(str(r) for r in reasons if str(r).strip())
        self.detected_gpus = tuple(str(g) for g in detected_gpus if str(g).strip())
        self.attempted_providers = tuple(str(p) for p in attempted_providers if str(p).strip())
        super().__init__(message)


_LAST_ORT_GPU_FALLBACK = threading.local()


def get_last_ort_gpu_fallback_reason() -> str:
    """Return the last GPU->CPU fallback diagnostic recorded on the current thread (or '')."""
    return str(getattr(_LAST_ORT_GPU_FALLBACK, "reason", ""))



@dataclass(frozen=True)
class GpuProfile:
    """Chrono-style live hardware profile & auto-tuned runtime configuration."""

    vendor: str                          # "nvidia" | "amd" | "intel" | "apple" | "qualcomm" | "cpu"
    backend: str                         # "chrono_rocm" | "chrono_cuda" | "tensorrt" | "cuda" | "migraphx" | "rocm" | "directml" | "openvino" | "coreml" | "cpu"
    device_name: str
    arch_name: str                       # e.g. "gfx1032", "gfx1035", "sm_89", "sm_120", "Xe2-Battlemage", "Apple-M4-Max", "x86_64-AVX2"
    device_id: int                       # Primary inference device index
    secondary_igpu_id: int | None        # Secondary idle iGPU DXGI index for 0%-dGPU-contention async segmentation
    secondary_igpu_name: str
    num_multiprocessors: int
    wave_size: int                       # 32 (NVIDIA Warp / AMD RDNA Wave32 / Apple SIMD32), 64 (CDNA), 16 (Intel Xe / AVX-512), 8 (AVX2), 4 (NEON)
    clock_mhz: int
    total_vram_bytes: int
    unified_memory: bool
    has_fp16_tc: bool
    has_bf16_tc: bool
    has_fp8_tc: bool
    has_graph_capture: bool              # CUDA Graphs / HIP Graphs
    recommended_quality: str             # "mocap" | "balanced" | "eco"
    recommended_pose_provider: str
    recommended_seg_provider: str
    recommended_sync_mode: str           # "yield" | "fast"
    available_ort_providers: tuple[str, ...]
    adapters: tuple[AdapterInfo, ...] = ()
    has_npu: bool = False
    l2_cache_bytes: int = 0
    arch_tag: str = ""
    apple_gpu_family: int | None = None
    has_fast_fp64: bool = False
    chrono_engine_version: str = ""
    gpu_init_errors: tuple[str, ...] = ()

    @property
    def vram_gb(self) -> float:
        return float(self.total_vram_bytes) / float(1024 ** 3)

    @property
    def is_igpu(self) -> bool:
        return bool(self.unified_memory and self.vendor in ("amd", "intel", "nvidia", "apple", "qualcomm"))

    def summary(self) -> str:
        mem_kind = "Unified" if self.unified_memory else "VRAM"
        tc_bits = "/".join(
            b for b, ok in (("FP16", self.has_fp16_tc), ("BF16", self.has_bf16_tc), ("FP8", self.has_fp8_tc)) if ok
        ) or "FP32"
        igpu_s = f" | Offload iGPU={self.secondary_igpu_name} (dev {self.secondary_igpu_id})" if self.secondary_igpu_id is not None else ""
        npu_s = " | NPU=ON" if self.has_npu else ""
        graph_s = "Graph=ON" if self.has_graph_capture else "Graph=OFF"
        mp_s = f"MP={self.num_multiprocessors} " if self.num_multiprocessors > 0 else ""
        clk_s = f"@{self.clock_mhz}MHz " if self.clock_mhz > 0 else ""
        tag_s = f" [{self.arch_tag}]" if self.arch_tag else ""
        return (
            f"{self.backend.upper()} | {self.device_name} ({self.arch_name}){tag_s} | "
            f"{mp_s}{clk_s}wave={self.wave_size} {mem_kind}={self.vram_gb:.1f}GB | "
            f"TC={tc_bits} {graph_s} | rec={self.recommended_quality}{igpu_s}{npu_s}"
        )


def query_arch_tuning(profile: GpuProfile) -> GpuArchTuning:
    """Chrono-style per-architecture silicon tuning lookup (mirrors `chrono/native/gpu_runtime.hpp`)."""
    arch = profile.arch_name.lower()
    dname = profile.device_name.lower()
    mp = profile.num_multiprocessors
    l2 = profile.l2_cache_bytes

    if profile.vendor == "nvidia":
        if profile.unified_memory:
            return GpuArchTuning("cuda_uma_igpu_turbo", True, 2, True, profile.has_fp8_tc, 25.0, l2)
        m = re.match(r"sm_(\d+)", arch)
        cc = int(m.group(1)) if m else 75
        if cc >= 120:
            tag = "nvidia_rtx_pro_6000_sm120" if (mp >= 180 or "pro" in dname) else "nvidia_rtx_5090_sm120"
            return GpuArchTuning(tag, False, 8, True, True, 20.0, l2)
        if cc >= 100:
            return GpuArchTuning("nvidia_b100_b300_sm100", False, 8, True, True, 20.0, l2)
        if cc >= 90:
            return GpuArchTuning("nvidia_h100_sm90", False, 8, True, True, 20.0, l2)
        if cc >= 89:
            tag = "nvidia_rtx_4090_sm89" if mp >= 96 else "nvidia_l4_sm89"
            return GpuArchTuning(tag, False, 8, True, True, 20.0, l2)
        if cc >= 80:
            tag = "nvidia_a100_sm80" if cc == 80 else "nvidia_ampere_sm86"
            return GpuArchTuning(tag, False, 8, True, False, 20.0, l2)
        return GpuArchTuning("nvidia_t4_sm75", False, 4, True, False, 20.0, l2)

    if profile.vendor == "amd":
        if profile.unified_memory or arch.startswith(AMD_APU_ARCH_PREFIXES):
            if arch.startswith("gfx1151") or "8060s" in dname or "8050s" in dname:
                return GpuArchTuning("amd_apu_strix_halo_igpu_turbo", True, 4, True, False, 35.0, l2)
            if arch.startswith("gfx1150") or "890m" in dname or "880m" in dname:
                return GpuArchTuning("amd_apu_890m_igpu_turbo", True, 2, True, False, 40.0, l2)
            if arch.startswith("gfx1103") or "780m" in dname or "760m" in dname:
                return GpuArchTuning("amd_apu_780m_igpu_turbo", True, 2, True, False, 40.0, l2)
            if arch.startswith("gfx1035") or "680m" in dname or "660m" in dname:
                return GpuArchTuning("amd_apu_680m_igpu_turbo", True, 2, True, False, 40.0, l2)
            if arch.startswith("gfx90c"):
                return GpuArchTuning("amd_apu_vega_igpu_turbo", True, 1, True, False, 45.0, l2)
            return GpuArchTuning("amd_apu_igpu_turbo", True, 2, True, False, 40.0, l2)
        if arch.startswith(("gfx90a", "gfx94", "gfx95")):
            return GpuArchTuning("amd_cdna_wave64", False, 8, True, profile.has_fp8_tc, 20.0, l2)
        if arch.startswith("gfx12"):
            return GpuArchTuning("amd_rdna4_wave32", False, 8, True, True, 25.0, l2)
        if arch.startswith("gfx11"):
            return GpuArchTuning("amd_rdna3_wave32", False, 8, True, False, 25.0, l2)
        if arch.startswith("gfx1032") or "6800s" in dname:
            return GpuArchTuning("amd_rx_6800s_gfx1032", False, 8, True, False, 25.0, l2)
        return GpuArchTuning("amd_rdna2_wave32", False, 4, True, False, 25.0, l2)

    if profile.vendor == "apple":
        is_base = (mp <= 20) and not any(t in dname for t in ("max", "ultra"))
        tag = "apple_silicon_uma_base" if is_base else "apple_silicon_uma_max"
        return GpuArchTuning(tag, is_base, 2 if is_base else 4, False, False, 20.0, l2)

    if profile.vendor == "intel":
        if "xe2" in arch:
            tag = "intel_xe2_lpg_igpu" if profile.unified_memory else "intel_xe2_battlemage"
            return GpuArchTuning(tag, profile.unified_memory, 2 if profile.unified_memory else 4, False, False, 30.0, l2)
        if "xe-hpg" in arch or "xe-lpg" in arch:
            tag = "intel_xe_lpg_igpu" if profile.unified_memory else "intel_xe_hpg"
            return GpuArchTuning(tag, profile.unified_memory, 2 if profile.unified_memory else 4, False, False, 30.0, l2)
        return GpuArchTuning("intel_xe_lp_igpu", True, 1, False, False, 35.0, l2)

    return GpuArchTuning("cpu_simd", False, 1, False, False, 20.0, l2)


def get_physical_cpu_count() -> int:
    """Detect physical CPU core count across Windows, macOS (P-cores/physical), and Linux (zero external deps)."""
    logical = os.cpu_count() or 4
    mach = platform.machine().lower()
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetLogicalProcessorInformationEx.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            k32.GetLogicalProcessorInformationEx.restype = ctypes.c_int
            buf_len = ctypes.c_uint32(0)
            k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(buf_len))
            if buf_len.value > 0:
                buf = (ctypes.c_ubyte * buf_len.value)()
                if k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(buf_len)):
                    cores = 0
                    off = 0
                    raw = bytes(buf)
                    while off + 8 <= buf_len.value:
                        size = int.from_bytes(raw[off + 4 : off + 8], "little")
                        if size < 8:
                            break
                        cores += 1
                        off += size
                    if cores > 0:
                        return cores
        except Exception:
            pass
        return logical if mach in ("arm64", "aarch64") else max(1, logical // 2)

    if sys.platform == "darwin":
        for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            try:
                v = int(subprocess.check_output(["sysctl", "-n", key], text=True, timeout=2).strip())
                if v > 0:
                    return v
            except Exception:
                continue
        return logical

    try:
        topo_pairs: set[tuple[str, str]] = set()
        cpu_root = Path("/sys/devices/system/cpu")
        if cpu_root.is_dir():
            for d in cpu_root.iterdir():
                name = d.name
                if name.startswith("cpu") and name[3:].isdigit():
                    cid_p = d / "topology" / "core_id"
                    pid_p = d / "topology" / "physical_package_id"
                    if cid_p.exists():
                        cid = cid_p.read_text(encoding="ascii", errors="ignore").strip()
                        pid = pid_p.read_text(encoding="ascii", errors="ignore").strip() if pid_p.exists() else "0"
                        topo_pairs.add((pid, cid))
        if topo_pairs:
            return len(topo_pairs)
    except Exception:
        pass
    return logical if mach in ("arm64", "aarch64") else max(1, logical // 2)


def _detect_cpu_simd() -> tuple[str, int]:
    """Return `(cpu_simd_arch_label, fp32_simd_lanes)` without spawning heavy tools."""
    mach = platform.machine().lower() or "x86_64"
    if mach in ("arm64", "aarch64"):
        return "ARM64-NEON", 4
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            k32.IsProcessorFeaturePresent.argtypes = [ctypes.c_uint32]
            k32.IsProcessorFeaturePresent.restype = ctypes.c_int
            if k32.IsProcessorFeaturePresent(41):
                return "x86_64-AVX512", 16
            if k32.IsProcessorFeaturePresent(40):
                return "x86_64-AVX2", 8
            if k32.IsProcessorFeaturePresent(39):
                return "x86_64-AVX", 8
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            txt = Path("/proc/cpuinfo").read_text(encoding="ascii", errors="ignore")
            for line in txt.splitlines():
                if line.startswith("flags"):
                    fl = set(line.split(":", 1)[1].split())
                    if "avx512f" in fl:
                        return "x86_64-AVX512", 16
                    if "avx2" in fl:
                        return "x86_64-AVX2", 8
                    if "avx" in fl:
                        return "x86_64-AVX", 8
                    break
        except Exception:
            pass
    return f"{mach}-SIMD", 8


def _available_ort_providers() -> tuple[str, ...]:
    if ort is None:
        return ()
    try:
        return tuple(ort.get_available_providers())
    except Exception:
        return ()


def _has_tensorrt_runtime() -> bool:
    """Verify live TensorRT (`nvinfer`) runtime presence so absent TRT never misreports backend='tensorrt'."""
    try:
        if importlib.util.find_spec("tensorrt") is not None or importlib.util.find_spec("tensorrt_libs") is not None:
            return True
    except Exception:
        pass
    cands = (
        ["nvinfer_10.dll", "nvinfer.dll", "nvinfer_8.dll"]
        if sys.platform == "win32"
        else ["libnvinfer.so.10", "libnvinfer.so.9", "libnvinfer.so.8", "libnvinfer.so"]
    )
    for c in cands:
        try:
            ctypes.CDLL(c)
            return True
        except OSError:
            continue
    return False


def _is_integrated_gpu_name(name: str, dedicated_vram_bytes: int) -> bool:
    lname = name.lower()
    if dedicated_vram_bytes < int(1.5 * (1024 ** 3)):
        return True
    igpu_tokens = (
        "radeon(tm) graphics",
        "uhd graphics",
        "iris",
        "intel(r) graphics",
        "680m",
        "780m",
        "760m",
        "740m",
        "890m",
        "880m",
        "860m",
        "840m",
        "660m",
        "vega 8",
        "vega 7",
        "8060s",
        "8050s",
    )
    return any(tok in lname for tok in igpu_tokens)


_PHYSICAL_GPU_VENDOR_IDS = frozenset((0x10DE, 0x1002, 0x8086, 0x5143))

_VIRTUAL_ADAPTER_TOKENS = (
    "parsec",
    "virtual display",
    "virtual desktop",
    "virtual monitor",
    "indirect display",
    "iddsample",
    "basic render",
    "basic display",
    "microsoft remote",
    "remote display",
    "citrix",
    "spacedesk",
    "luminon",
    "sunshine",
    "displaylink",
    "teamviewer",
    "anydesk",
    "meta virtual",
    "oculus virtual",
    "hyper-v",
    "vmware",
    "virtualbox",
    "parallels",
    "qxl",
    "rdp",
    "mirror driver",
    "dummy display",
    "headless",
)


def _is_virtual_or_software_adapter(
    name: str,
    vendor_id: int = 0,
    flags: int = 0,
    dedicated_vram_bytes: int = 0,
) -> bool:
    """Return True for software, indirect, remote, or virtual display adapters (e.g. Parsec, WARP, IDD)."""
    if bool(flags & 0x2) or vendor_id == 0x1414:
        return True
    lname = (name or "").strip().lower()
    if not lname:
        return True
    if any(tok in lname for tok in _VIRTUAL_ADAPTER_TOKENS):
        return True
    # Indirect Display Drivers (IDDs) often report VendorId=0 or a non-GPU PCI vendor with 0 dedicated VRAM
    if vendor_id != 0 and vendor_id not in _PHYSICAL_GPU_VENDOR_IDS and dedicated_vram_bytes < (128 << 20):
        return True
    if vendor_id == 0 and dedicated_vram_bytes < (128 << 20):
        return True
    return False


def enumerate_dxgi_adapters() -> list[AdapterInfo]:
    """Zero-dependency Windows DXGI 1.1 adapter enumeration via `dxgi.dll` ctypes COM vtable."""
    if sys.platform != "win32":
        return []
    try:
        dxgi = ctypes.WinDLL("dxgi.dll")

        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        iid_factory1 = GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint32),
                ("DeviceId", ctypes.c_uint32),
                ("SubSysId", ctypes.c_uint32),
                ("Revision", ctypes.c_uint32),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuidLow", ctypes.c_uint32),
                ("AdapterLuidHigh", ctypes.c_int32),
                ("Flags", ctypes.c_uint32),
            ]

        dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
        dxgi.CreateDXGIFactory1.restype = ctypes.c_long

        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory)) != 0 or not factory.value:
            return []

        vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p)).contents, ctypes.POINTER(ctypes.c_void_p))
        release_f = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])
        enum_adapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(vtbl[12])

        adapters: list[AdapterInfo] = []
        idx = 0
        try:
            while idx < 16:
                adp = ctypes.c_void_p()
                hr = enum_adapters1(factory, idx, ctypes.byref(adp))
                if hr != 0 or not adp.value:
                    break
                avtbl = ctypes.cast(ctypes.cast(adp, ctypes.POINTER(ctypes.c_void_p)).contents, ctypes.POINTER(ctypes.c_void_p))
                rel_a = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(avtbl[2])
                get_desc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))(avtbl[10])
                desc = DXGI_ADAPTER_DESC1()
                if get_desc1(adp, ctypes.byref(desc)) == 0:
                    name = desc.Description.strip()
                    is_sw = _is_virtual_or_software_adapter(
                        name,
                        vendor_id=int(desc.VendorId),
                        flags=int(desc.Flags),
                        dedicated_vram_bytes=int(desc.DedicatedVideoMemory),
                    )
                    if not is_sw:
                        vendor = VENDOR_IDS.get(desc.VendorId, f"0x{desc.VendorId:04x}")
                        is_igpu = _is_integrated_gpu_name(name, int(desc.DedicatedVideoMemory))
                        adapters.append(
                            AdapterInfo(
                                index=idx,
                                vendor=vendor,
                                vendor_id=int(desc.VendorId),
                                device_id_pci=int(desc.DeviceId),
                                name=name,
                                dedicated_vram_bytes=int(desc.DedicatedVideoMemory),
                                shared_mem_bytes=int(desc.SharedSystemMemory),
                                is_integrated=is_igpu,
                                is_software=False,
                            )
                        )
                rel_a(adp)
                idx += 1
        finally:
            release_f(factory)
        return adapters
    except Exception:
        return []


def _probe_nvidia_cuda(device_id: int = 0) -> dict[str, Any] | None:
    """Live NVIDIA CUDA Driver API probe (`nvcuda.dll` / `libcuda.so.1`) — zero PyTorch dependency."""
    cands = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
    cu = None
    for c in cands:
        try:
            cu = ctypes.CDLL(c)
            break
        except OSError:
            continue
    if cu is None:
        return None
    try:
        if cu.cuInit(0) != 0:
            return None
        cnt = ctypes.c_int(0)
        if cu.cuDeviceGetCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
            return None
        dev_idx = max(0, min(device_id, cnt.value - 1))
        dev = ctypes.c_int(0)
        if cu.cuDeviceGet(ctypes.byref(dev), dev_idx) != 0:
            return None
        name_buf = ctypes.create_string_buffer(256)
        cu.cuDeviceGetName(name_buf, 256, dev)
        name = name_buf.value.decode("utf-8", "ignore").strip()

        def attr(code: int) -> int:
            v = ctypes.c_int(0)
            return v.value if cu.cuDeviceGetAttribute(ctypes.byref(v), code, dev) == 0 else 0

        cc_maj = attr(75)   # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
        cc_min = attr(76)   # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
        sms = attr(16)      # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        clk_khz = attr(13)  # CU_DEVICE_ATTRIBUTE_CLOCK_RATE
        integrated = bool(attr(18))
        l2_bytes = max(0, attr(38))  # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE

        total_mem = ctypes.c_size_t(0)
        mem_fn = getattr(cu, "cuDeviceTotalMem_v2", getattr(cu, "cuDeviceTotalMem", None))
        if mem_fn is not None:
            mem_fn(ctypes.byref(total_mem), dev)

        cc_num = cc_maj * 10 + cc_min
        chrono_cuda_ok = False
        try:
            from kinect_chrono_gpu import is_chrono_cuda_available
            try:
                chrono_cuda_ok = bool(is_chrono_cuda_available(dev_idx, probe_only=True))
            except TypeError:
                chrono_cuda_ok = bool(is_chrono_cuda_available(dev_idx))
        except Exception:
            chrono_cuda_ok = False
        return {
            "device_id": dev_idx,
            "device_name": name,
            "arch_name": f"sm_{cc_maj}{cc_min}",
            "cc_major": cc_maj,
            "cc_minor": cc_min,
            "num_multiprocessors": sms,
            "clock_mhz": max(0, clk_khz // 1000),
            "l2_cache_bytes": l2_bytes,
            "total_vram_bytes": int(total_mem.value),
            "unified_memory": integrated,
            "has_fp16_tc": cc_num >= 70,  # Volta/Turing/Ampere/Ada/Hopper/Blackwell (sm_70..sm_120+)
            "has_bf16_tc": cc_num >= 80,  # Ampere+ (sm_80..sm_120+)
            "has_fp8_tc": cc_num >= 89,   # Ada/Hopper/Blackwell (sm_89, sm_90, sm_100, sm_120+)
            "chrono_cuda_available": chrono_cuda_ok,
        }
    except Exception:
        return None


def _probe_amd_hip(device_id: int = 0, *, prefer_igpu: bool = False) -> dict[str, Any] | None:
    """Live AMD ROCm/HIP probe (`amdhip64_6.dll` / `libamdhip64.so`) + Chrono-ROCm dGPU & Ryzen APU iGPU support."""
    # Strictly load amdhip64_6.dll on Windows (NEVER amdhip64_7.dll — Chrono ABI rule!)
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
        return None
    try:
        hip.hipInit.argtypes = [ctypes.c_uint]
        hip.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        if hip.hipInit(0) != 0:
            return None
        cnt = ctypes.c_int(0)
        if hip.hipGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
            return None

        # Chrono ROCm 7 ABI safety guard: only query ROCm 6 enum IDs if runtime major < 7
        safe_rocm6_attrs = hasattr(hip, "hipDeviceGetAttribute")
        if hasattr(hip, "hipRuntimeGetVersion"):
            hip.hipRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
            rt_ver = ctypes.c_int(0)
            if hip.hipRuntimeGetVersion(ctypes.byref(rt_ver)) == 0 and rt_ver.value > 0:
                safe_rocm6_attrs = safe_rocm6_attrs and ((rt_ver.value // 10000000) < 7)
        if safe_rocm6_attrs:
            hip.hipDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]

        getp = getattr(hip, "hipGetDevicePropertiesR0600", None) or getattr(hip, "hipGetDeviceProperties", None)
        if getp is None:
            return None

        def _peek_dev_readonly(di: int) -> dict[str, Any] | None:
            buf = ctypes.create_string_buffer(4096)
            if getp(buf, di) != 0:
                return None
            name = buf.value.decode("utf-8", "ignore").strip()
            idx = buf.raw.find(b"gfx")
            arch = buf.raw[idx : idx + 16].split(b"\x00")[0].split(b":")[0].decode("ascii", "ignore") if idx >= 0 else "gfx1032"
            mp_raw = 0
            clk_khz = 0
            warp_live = 0
            integrated_live: bool | None = None
            l2_bytes = 0
            if safe_rocm6_attrs:
                def hip_attr(code: int) -> int | None:
                    v = ctypes.c_int(0)
                    return v.value if hip.hipDeviceGetAttribute(ctypes.byref(v), code, di) == 0 else None

                mp_raw = hip_attr(_HIP_ATTR_MULTIPROCESSOR_COUNT) or 0
                clk_khz = hip_attr(_HIP_ATTR_CLOCK_RATE) or 0
                warp_live = hip_attr(_HIP_ATTR_WARP_SIZE) or 0
                l2_bytes = max(0, hip_attr(_HIP_ATTR_L2_CACHE_SIZE) or 0)
                ig = hip_attr(_HIP_ATTR_INTEGRATED)
                if ig is not None:
                    integrated_live = bool(ig)

            is_apu_arch = arch.startswith(AMD_APU_ARCH_PREFIXES) or any(
                t in name.lower() for t in ("680m", "780m", "890m", "760m", "660m", "8060s", "8050s", "radeon(tm) graphics")
            )
            is_igpu = bool(integrated_live) if integrated_live is not None else is_apu_arch
            if is_apu_arch:
                is_igpu = True

            is_cdna = arch.startswith(("gfx908", "gfx90a", "gfx94", "gfx95"))
            is_rdna = arch.startswith(("gfx10", "gfx11", "gfx12"))
            is_rdna34 = arch.startswith(("gfx11", "gfx12"))
            cu_count = (mp_raw * 2) if (is_rdna and mp_raw > 0) else mp_raw
            wave = warp_live if warp_live in (32, 64) else (64 if (is_cdna or arch.startswith("gfx9")) else 32)
            has_fp16_tc = not arch.startswith(("gfx101", "gfx900", "gfx90c", "gfx8"))
            has_bf16_tc = is_rdna34 or arch.startswith(("gfx90a", "gfx94", "gfx95"))
            has_fp8_tc = arch.startswith(("gfx12", "gfx94", "gfx95"))
            return {
                "device_id": di,
                "device_name": name or f"AMD {arch}",
                "arch_name": arch,
                "num_multiprocessors": cu_count,
                "clock_mhz": max(0, clk_khz // 1000),
                "l2_cache_bytes": l2_bytes,
                "integrated": is_igpu,
                "wave_size": wave,
                "total_vram_bytes": 0,
                "has_fp16_tc": has_fp16_tc,
                "has_bf16_tc": has_bf16_tc,
                "has_fp8_tc": has_fp8_tc,
                "chrono_hip_available": False,
            }

        def _finalize_dev(info: dict[str, Any]) -> dict[str, Any]:
            di = int(info["device_id"])
            free_b = ctypes.c_size_t(0)
            tot_b = ctypes.c_size_t(0)
            prev_dev = ctypes.c_int(-1)
            has_get_dev = hasattr(hip, "hipGetDevice")
            if has_get_dev:
                hip.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
                hip.hipGetDevice(ctypes.byref(prev_dev))
            try:
                hip.hipSetDevice(di)
                hip.hipMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
                hip.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(tot_b))
            except Exception:
                pass
            finally:
                if has_get_dev and prev_dev.value >= 0 and prev_dev.value != di:
                    try:
                        hip.hipSetDevice(prev_dev.value)
                    except Exception:
                        pass

            # WDDM DirectML + ROCm-HIP collision guard: never initialize Chrono-ROCm HIP on device_id=0
            # when DirectML is already loaded in the same Windows process (prevents amdkmdag.sys TDR!).
            # Use side-effect-free `probe_only=True` so detecting the GPU never instantiates `_HipRuntime`
            # or locks out DirectML when `--no-chrono-gpu` / `--gpu directml` is requested!
            chrono_ok = False
            wddm_safe = check_wddm_directml_safety(device_id=di)
            allow_mixed = os.environ.get("CHRONO_ALLOW_MIXED_DML") == "1"
            if wddm_safe["safe_for_rocm_dgpu"] or allow_mixed:
                try:
                    from kinect_chrono_gpu import is_chrono_rocm_available
                    try:
                        chrono_ok = bool(is_chrono_rocm_available(di, probe_only=True))
                    except TypeError:
                        chrono_ok = bool(is_chrono_rocm_available(di))
                except Exception:
                    chrono_ok = False
            out = dict(info)
            out["total_vram_bytes"] = int(tot_b.value)
            out["chrono_hip_available"] = chrono_ok
            return out

        if prefer_igpu:
            # Check requested device_id first when positive so an active device_id=0 dGPU is never touched.
            order: list[int] = []
            if 0 <= device_id < cnt.value and device_id > 0:
                order.append(device_id)
            order.extend(di for di in range(cnt.value) if di not in order)
            for di in order:
                info = _peek_dev_readonly(di)
                if info is not None and info["integrated"]:
                    return _finalize_dev(info)
            return None

        if device_id < 0:
            # Chrono best-device scoring via read-only attributes (only activates the winning device).
            best: dict[str, Any] | None = None
            best_score = -1
            for di in range(cnt.value):
                info = _peek_dev_readonly(di)
                if info is None:
                    continue
                sc = int(info["num_multiprocessors"]) * 10 + (0 if info["integrated"] else 1000)
                if sc > best_score:
                    best_score = sc
                    best = info
            return _finalize_dev(best) if best is not None else None

        dev_idx = max(0, min(device_id, cnt.value - 1))
        chosen_info = _peek_dev_readonly(dev_idx)
        return _finalize_dev(chosen_info) if chosen_info is not None else None
    except Exception:
        return None


def _probe_apple_silicon() -> dict[str, Any] | None:
    if sys.platform != "darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return None
    brand = "Apple Silicon"
    mem_bytes = 16 * (1024 ** 3)
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
    except Exception:
        pass
    try:
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip())
    except Exception:
        pass
    gpu_cores = 0
    try:
        ior = subprocess.check_output(["ioreg", "-r", "-n", "AGXAccelerator", "-l"], text=True, timeout=2)
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', ior)
        if m:
            gpu_cores = int(m.group(1))
    except Exception:
        pass
    if gpu_cores <= 0:
        gpu_cores = get_physical_cpu_count()
    arch = "Apple-Silicon"
    for tok in ("M6", "M5", "M4", "M3", "M2", "M1"):
        if tok in brand:
            tier = ""
            for t in ("Ultra", "Max", "Pro"):
                if t in brand:
                    tier = f"-{t}"
                    break
            arch = f"Apple-{tok}{tier}"
            break
    is_high_tier = any(t in brand for t in ("Pro", "Max", "Ultra")) or gpu_cores >= 24
    apple_family = detect_apple_gpu_family(arch_name=f"{arch} {brand}")
    has_bf16 = (apple_family is not None and apple_family >= 9) or any(
        t in arch for t in ("M2", "M3", "M4", "M5", "M6")
    )
    return {
        "device_name": brand,
        "arch_name": arch,
        "num_multiprocessors": gpu_cores,
        "total_vram_bytes": mem_bytes,
        "is_high_tier": is_high_tier,
        "has_bf16_tc": has_bf16,
        "apple_gpu_family": apple_family,
    }


def _classify_intel_arch(name: str, is_integrated: bool) -> tuple[str, bool, bool]:
    """Classify Intel Arc / Core Ultra silicon -> `(arch_label, has_bf16, has_npu_hint)`."""
    lname = name.lower()
    is_xe2 = any(tok in lname for tok in ("b580", "b570", "b50", "b60", "140v", "130v", "140t", "130t", "xe2", "battlemage"))
    is_arc = "arc" in lname or is_xe2
    if is_xe2:
        return "Xe2-Battlemage" if not is_integrated else "Xe2-LPG", True, is_integrated
    if is_arc:
        return "Xe-HPG" if not is_integrated else "Xe-LPG", True, is_integrated
    if "iris" in lname or "uhd" in lname:
        return "Xe-LP", False, False
    return "Intel-Xe", is_arc, False


def _probe_intel_linux_or_ov(ov_ok: bool) -> dict[str, Any] | None:
    """Linux/cross-platform Intel GPU + NPU discovery when DXGI is unavailable."""
    if not ov_ok:
        return None
    has_intel_drm = False
    has_npu = False
    if sys.platform.startswith("linux"):
        try:
            for vpath in Path("/sys/class/drm").glob("card*/device/vendor"):
                if vpath.read_text(encoding="ascii", errors="ignore").strip().lower() == "0x8086":
                    has_intel_drm = True
                    break
            has_npu = any(Path("/dev").glob("accel/accel*"))
        except Exception:
            pass
    try:
        if importlib.util.find_spec("openvino") is not None:
            import openvino as ov  # type: ignore[import-not-found]
            devs = list(ov.Core().available_devices)
            has_gpu = any(d.startswith("GPU") for d in devs)
            has_npu = has_npu or any(d.startswith("NPU") for d in devs)
            if has_gpu:
                gname = "Intel GPU (OpenVINO)"
                try:
                    gname = str(ov.Core().get_property("GPU", "FULL_DEVICE_NAME"))
                except Exception:
                    pass
                is_igpu = _is_integrated_gpu_name(gname, 0) and not any(t in gname.lower() for t in ("a770", "a750", "a580", "a380", "b580", "b570"))
                arch, bf16, npu_hint = _classify_intel_arch(gname, is_igpu)
                return {
                    "device_name": gname,
                    "arch_name": arch,
                    "is_integrated": is_igpu,
                    "has_bf16_tc": bf16,
                    "has_npu": has_npu or npu_hint,
                }
    except Exception:
        pass
    if has_intel_drm:
        return {
            "device_name": "Intel Xe GPU (DRM/OpenVINO)",
            "arch_name": "Xe-HPG/Xe2",
            "is_integrated": False,
            "has_bf16_tc": True,
            "has_npu": has_npu,
        }
    return None


def _finalize_profile(prof: GpuProfile) -> GpuProfile:
    """Attach Chrono microarchitectural `arch_tag` & optional ChronoEngine metadata cleanly to a GpuProfile."""
    tun = query_arch_tuning(prof)
    ce = _get_chrono_engine()
    ce_ver = str(getattr(ce, "__version__", "")) if ce is not None else ""
    apple_fam = prof.apple_gpu_family
    if apple_fam is None and prof.vendor == "apple":
        apple_fam = detect_apple_gpu_family(prof)
    fast_fp64 = has_fast_fp64(prof)
    return GpuProfile(
        vendor=prof.vendor,
        backend=prof.backend,
        device_name=prof.device_name,
        arch_name=prof.arch_name,
        device_id=prof.device_id,
        secondary_igpu_id=prof.secondary_igpu_id,
        secondary_igpu_name=prof.secondary_igpu_name,
        num_multiprocessors=prof.num_multiprocessors,
        wave_size=prof.wave_size,
        clock_mhz=prof.clock_mhz,
        total_vram_bytes=prof.total_vram_bytes,
        unified_memory=prof.unified_memory,
        has_fp16_tc=prof.has_fp16_tc,
        has_bf16_tc=prof.has_bf16_tc,
        has_fp8_tc=prof.has_fp8_tc,
        has_graph_capture=prof.has_graph_capture,
        recommended_quality=prof.recommended_quality,
        recommended_pose_provider=prof.recommended_pose_provider,
        recommended_seg_provider=prof.recommended_seg_provider,
        recommended_sync_mode=prof.recommended_sync_mode,
        available_ort_providers=prof.available_ort_providers,
        adapters=prof.adapters,
        has_npu=prof.has_npu,
        l2_cache_bytes=prof.l2_cache_bytes,
        arch_tag=tun.arch_tag,
        apple_gpu_family=apple_fam,
        has_fast_fp64=fast_fp64,
        chrono_engine_version=ce_ver,
        gpu_init_errors=prof.gpu_init_errors,
    )


def detect_gpu_profile(
    preferred_backend: str = "auto",
    device_id: int = 0,
    *,
    allow_chrono: bool = True,
) -> GpuProfile:
    """Auto-detect live GPU/iGPU silicon, secondary offload iGPU, and Chrono-tuned runtime parameters."""
    provs = _available_ort_providers()
    adapters = tuple(
        a for a in enumerate_dxgi_adapters()
        if not a.is_software and not _is_virtual_or_software_adapter(
            a.name,
            vendor_id=a.vendor_id,
            dedicated_vram_bytes=a.dedicated_vram_bytes,
        )
    )
    pref = preferred_backend.lower()

    primary_adp: AdapterInfo | None = None
    sec_igpu: AdapterInfo | None = None
    if adapters:
        discrete = [a for a in adapters if not a.is_integrated]
        integrated = [a for a in adapters if a.is_integrated and a.vendor in ("amd", "intel", "qualcomm")]
        if discrete:
            primary_adp = max(discrete, key=lambda a: a.dedicated_vram_bytes)
            if integrated:
                sec_igpu = integrated[0]
        else:
            primary_adp = adapters[0]

    sec_id = sec_igpu.index if sec_igpu is not None else None
    sec_name = sec_igpu.name if sec_igpu is not None else ""
    dml_ok = "DmlExecutionProvider" in provs
    trt_ok = ("TensorrtExecutionProvider" in provs) and _has_tensorrt_runtime()
    cuda_ok = "CUDAExecutionProvider" in provs
    migraphx_ok = "MIGraphXExecutionProvider" in provs
    rocm_ort_ok = "ROCMExecutionProvider" in provs
    ov_ok = "OpenVINOExecutionProvider" in provs
    coreml_ok = "CoreMLExecutionProvider" in provs

    # 0. Explicit First-Class iGPU Selection (`preferred_backend="igpu"` / `"amd_igpu"`)
    if pref in ("igpu", "amd_igpu"):
        amd_igpu = _probe_amd_hip(device_id, prefer_igpu=True)
        if amd_igpu is not None:
            vram = amd_igpu["total_vram_bytes"]
            if vram == 0 and sec_igpu is not None:
                vram = sec_igpu.shared_mem_bytes or sec_igpu.dedicated_vram_bytes
            if allow_chrono and amd_igpu["chrono_hip_available"]:
                backend, pose_prov = "chrono_rocm", "ChronoHIPGraph"
            elif dml_ok:
                backend, pose_prov = "directml", "DmlExecutionProvider"
            else:
                backend, pose_prov = "cpu", "CPUExecutionProvider"
            cu_cnt = int(amd_igpu["num_multiprocessors"])
            rec_q = "balanced" if cu_cnt >= 24 else "eco"
            return _finalize_profile(GpuProfile(
                vendor="amd",
                backend=backend,
                device_name=amd_igpu["device_name"],
                arch_name=amd_igpu["arch_name"],
                device_id=amd_igpu["device_id"],
                secondary_igpu_id=None,
                secondary_igpu_name="",
                num_multiprocessors=cu_cnt,
                wave_size=amd_igpu["wave_size"],
                clock_mhz=amd_igpu["clock_mhz"],
                total_vram_bytes=vram,
                unified_memory=True,
                has_fp16_tc=amd_igpu["has_fp16_tc"],
                has_bf16_tc=amd_igpu["has_bf16_tc"],
                has_fp8_tc=amd_igpu["has_fp8_tc"],
                has_graph_capture=(backend == "chrono_rocm"),
                recommended_quality=rec_q,
                recommended_pose_provider=pose_prov,
                recommended_seg_provider="CPUExecutionProvider",
                recommended_sync_mode="yield" if sys.platform == "win32" else "fast",
                available_ort_providers=provs,
                adapters=adapters,
                l2_cache_bytes=amd_igpu["l2_cache_bytes"],
            ))
        # Fall back to DXGI integrated GPU (Intel/AMD/Qualcomm) if HIP didn't expose iGPU
        igpu_adp = sec_igpu or (primary_adp if (primary_adp is not None and primary_adp.is_integrated) else None)
        if igpu_adp is not None and (ov_ok or dml_ok):
            is_intel = igpu_adp.vendor == "intel"
            if is_intel and ov_ok:
                backend, pose_prov = "openvino", "OpenVINOExecutionProvider"
            elif dml_ok:
                backend, pose_prov = "directml", "DmlExecutionProvider"
            else:
                backend, pose_prov = "cpu", "CPUExecutionProvider"
            arch, has_bf16, has_npu = _classify_intel_arch(igpu_adp.name, True) if is_intel else (f"{igpu_adp.vendor.upper()}-iGPU", False, False)
            return _finalize_profile(GpuProfile(
                vendor=igpu_adp.vendor,
                backend=backend,
                device_name=igpu_adp.name,
                arch_name=arch,
                device_id=igpu_adp.index,
                secondary_igpu_id=None,
                secondary_igpu_name="",
                num_multiprocessors=0,
                wave_size=16 if is_intel else 32,
                clock_mhz=0,
                total_vram_bytes=igpu_adp.shared_mem_bytes or igpu_adp.dedicated_vram_bytes,
                unified_memory=True,
                has_fp16_tc=True,
                has_bf16_tc=has_bf16,
                has_fp8_tc=False,
                has_graph_capture=False,
                recommended_quality="eco",
                recommended_pose_provider=pose_prov,
                recommended_seg_provider="CPUExecutionProvider",
                recommended_sync_mode="yield",
                available_ort_providers=provs,
                adapters=adapters,
                has_npu=has_npu,
            ))

    # 1. NVIDIA Chrono-CUDA (default #1) -> TensorRT -> CUDA -> DirectML (strictly last resort!)
    probe_errors: list[str] = []
    if pref in ("auto", "tensorrt", "cuda", "chrono_cuda", "nvidia"):
        nv = _probe_nvidia_cuda(device_id)
        if nv is not None and (trt_ok or cuda_ok or dml_ok or (allow_chrono and nv.get("chrono_cuda_available"))):
            if allow_chrono and nv.get("chrono_cuda_available") and pref in ("auto", "chrono_cuda", "nvidia"):
                backend = "chrono_cuda"
                pose_prov = "ChronoCUDAGraph"
            elif trt_ok and pref in ("auto", "tensorrt", "nvidia"):
                backend = "tensorrt"
                pose_prov = "TensorrtExecutionProvider"
            elif cuda_ok and pref in ("auto", "cuda", "tensorrt", "nvidia"):
                backend = "cuda"
                pose_prov = "CUDAExecutionProvider"
            elif dml_ok:
                backend = "directml"
                pose_prov = "DmlExecutionProvider"
            else:
                backend = "cpu"
                pose_prov = "CPUExecutionProvider"
                probe_errors.append(
                    f"NVIDIA GPU '{nv['device_name']}' ({nv['arch_name']}) detected, but requested backend '{pref}' "
                    f"had no active runtime (chrono_cuda={nv.get('chrono_cuda_available')}, ORT={list(provs)})."
                )
            vram_gb = nv["total_vram_bytes"] / float(1024 ** 3)
            rec_q = "mocap" if (nv["num_multiprocessors"] >= 36 and vram_gb >= 7.5) else "balanced"
            if sec_id is not None and dml_ok:
                seg_prov = "DmlExecutionProvider"
            elif pose_prov == "ChronoCUDAGraph":
                seg_prov = "CUDAExecutionProvider" if cuda_ok else "CPUExecutionProvider"
            else:
                seg_prov = pose_prov
            # For DirectML on Windows, `device_id` MUST be the physical DXGI adapter index (not CUDA 0!)
            # so virtual adapters like Parsec at DXGI index 0 are never targeted!
            eff_dev_id = nv["device_id"]
            if backend == "directml":
                nv_dxgi = [a for a in adapters if a.vendor == "nvidia"]
                if nv_dxgi:
                    eff_dev_id = max(nv_dxgi, key=lambda a: a.dedicated_vram_bytes).index
                elif primary_adp is not None:
                    eff_dev_id = primary_adp.index
            return _finalize_profile(GpuProfile(
                vendor="nvidia",
                backend=backend,
                device_name=nv["device_name"],
                arch_name=nv["arch_name"],
                device_id=eff_dev_id,
                secondary_igpu_id=sec_id,
                secondary_igpu_name=sec_name,
                num_multiprocessors=nv["num_multiprocessors"],
                wave_size=32,
                clock_mhz=nv["clock_mhz"],
                total_vram_bytes=nv["total_vram_bytes"],
                unified_memory=nv["unified_memory"],
                has_fp16_tc=nv["has_fp16_tc"],
                has_bf16_tc=nv["has_bf16_tc"],
                has_fp8_tc=nv["has_fp8_tc"],
                has_graph_capture=(backend in ("tensorrt", "cuda", "chrono_cuda")),
                recommended_quality=rec_q,
                recommended_pose_provider=pose_prov,
                recommended_seg_provider=seg_prov,
                recommended_sync_mode="fast",
                available_ort_providers=provs,
                adapters=adapters,
                l2_cache_bytes=nv["l2_cache_bytes"],
                gpu_init_errors=tuple(probe_errors),
            ))
        elif nv is not None:
            probe_errors.append(
                f"NVIDIA GPU '{nv['device_name']}' ({nv['arch_name']}) detected via nvcuda, but Chrono-CUDA is "
                f"unavailable (missing nvidia-cuda-nvrtc-cu12 / NVRTC DLL) AND no GPU ONNX Runtime provider is "
                f"installed (ORT providers={list(provs)})."
            )

    # 2. AMD Chrono-ROCm (default #1) -> MIGraphX -> ROCm -> DirectML (strictly last resort!)
    if pref in ("auto", "chrono_rocm", "rocm", "migraphx", "hip", "amd"):
        amd = _probe_amd_hip(device_id)
        if amd is not None:
            vram = amd["total_vram_bytes"]
            if vram == 0 and primary_adp is not None and primary_adp.vendor == "amd":
                vram = primary_adp.dedicated_vram_bytes
            if allow_chrono and amd["chrono_hip_available"] and pref in ("auto", "chrono_rocm", "hip", "amd"):
                backend = "chrono_rocm"
                pose_prov = "ChronoHIPGraph"
            elif migraphx_ok and pref in ("auto", "migraphx", "rocm", "amd"):
                backend = "migraphx"
                pose_prov = "MIGraphXExecutionProvider"
            elif rocm_ort_ok and pref in ("auto", "rocm", "amd"):
                backend = "rocm"
                pose_prov = "ROCMExecutionProvider"
            elif dml_ok and (
                sys.platform != "win32"
                or os.environ.get("CHRONO_ALLOW_MIXED_DML") == "1"
                or not _is_chrono_hip_active_on(int(amd["device_id"]))
            ):
                backend = "directml"
                pose_prov = "DmlExecutionProvider"
            else:
                backend = "cpu"
                pose_prov = "CPUExecutionProvider"
                probe_errors.append(
                    f"AMD GPU '{amd['device_name']}' ({amd['arch_name']}) detected via HIP, but Chrono-ROCm is "
                    f"unavailable and no GPU ONNX Runtime provider could bind (ORT providers={list(provs)})."
                )

            is_apu = bool(amd["integrated"])
            vram_gb = float(vram) / float(1024 ** 3)
            cu_cnt = int(amd["num_multiprocessors"])
            if cu_cnt >= 48 and vram_gb >= 11.5:
                rec_q = "mocap"
            elif is_apu and cu_cnt < 24:
                rec_q = "eco"
            else:
                rec_q = "balanced"
            # Don't advertise secondary iGPU offload if we ARE running on the iGPU itself!
            eff_sec_id = None if is_apu else sec_id
            eff_sec_name = "" if is_apu else sec_name
            seg_prov = "DmlExecutionProvider" if (eff_sec_id is not None and dml_ok) else "CPUExecutionProvider"
            eff_amd_dev_id = amd["device_id"]
            if backend == "directml":
                amd_dxgi = [a for a in adapters if a.vendor == "amd" and a.is_integrated == is_apu]
                if not amd_dxgi:
                    amd_dxgi = [a for a in adapters if a.vendor == "amd"]
                if amd_dxgi:
                    eff_amd_dev_id = max(amd_dxgi, key=lambda a: a.dedicated_vram_bytes).index
            return _finalize_profile(GpuProfile(
                vendor="amd",
                backend=backend,
                device_name=amd["device_name"],
                arch_name=amd["arch_name"],
                device_id=eff_amd_dev_id,
                secondary_igpu_id=eff_sec_id,
                secondary_igpu_name=eff_sec_name,
                num_multiprocessors=cu_cnt,
                wave_size=amd["wave_size"],
                clock_mhz=amd["clock_mhz"],
                total_vram_bytes=vram,
                unified_memory=is_apu,
                has_fp16_tc=amd["has_fp16_tc"],
                has_bf16_tc=amd["has_bf16_tc"],
                has_fp8_tc=amd["has_fp8_tc"],
                has_graph_capture=(backend in ("chrono_rocm", "rocm")),
                recommended_quality=rec_q,
                recommended_pose_provider=pose_prov,
                recommended_seg_provider=seg_prov,
                recommended_sync_mode="yield" if sys.platform == "win32" else "fast",
                available_ort_providers=provs,
                adapters=adapters,
                l2_cache_bytes=amd["l2_cache_bytes"],
                gpu_init_errors=tuple(probe_errors),
            ))

    # 3. Apple Silicon Metal / CoreML (M1..M6+)
    if pref in ("auto", "coreml", "metal", "apple", "igpu"):
        ap = _probe_apple_silicon()
        if ap is not None:
            backend = "coreml" if coreml_ok else "cpu"
            pose_prov = "CoreMLExecutionProvider" if coreml_ok else "CPUExecutionProvider"
            vram_gb = float(ap["total_vram_bytes"]) / float(1024 ** 3)
            rec_q = "mocap" if (ap["is_high_tier"] and vram_gb >= 23.0) else "balanced"
            return _finalize_profile(GpuProfile(
                vendor="apple",
                backend=backend,
                device_name=ap["device_name"],
                arch_name=ap["arch_name"],
                device_id=0,
                secondary_igpu_id=None,
                secondary_igpu_name="",
                num_multiprocessors=ap["num_multiprocessors"],
                wave_size=32,
                clock_mhz=0,
                total_vram_bytes=ap["total_vram_bytes"],
                unified_memory=True,
                has_fp16_tc=True,
                has_bf16_tc=ap["has_bf16_tc"],
                has_fp8_tc=False,
                has_graph_capture=False,
                recommended_quality=rec_q,
                recommended_pose_provider=pose_prov,
                recommended_seg_provider=pose_prov,
                recommended_sync_mode="fast",
                available_ort_providers=provs,
                adapters=adapters,
                has_npu=True,
            ))

    # 4. Intel Arc / Core Ultra OpenVINO OR Windows DirectML (any vendor!)
    if primary_adp is not None and (ov_ok or dml_ok) and pref != "cpu":
        is_intel = primary_adp.vendor == "intel"
        if is_intel and ov_ok and pref in ("auto", "openvino", "intel"):
            backend = "openvino"
            pose_prov = "OpenVINOExecutionProvider"
        elif dml_ok and pref in ("auto", "directml", "dml", "intel", "amd", "nvidia", "qualcomm"):
            backend = "directml"
            pose_prov = "DmlExecutionProvider"
        else:
            backend = "cpu"
            pose_prov = "CPUExecutionProvider"
        if is_intel:
            arch, has_bf16, has_npu = _classify_intel_arch(primary_adp.name, primary_adp.is_integrated)
        else:
            arch, has_bf16, has_npu = primary_adp.vendor.upper(), False, False
        seg_prov = "DmlExecutionProvider" if (sec_id is not None and dml_ok) else "CPUExecutionProvider"
        return _finalize_profile(GpuProfile(
            vendor=primary_adp.vendor,
            backend=backend,
            device_name=primary_adp.name,
            arch_name=arch,
            device_id=primary_adp.index,
            secondary_igpu_id=sec_id,
            secondary_igpu_name=sec_name,
            num_multiprocessors=0,
            wave_size=16 if is_intel else 32,
            clock_mhz=0,
            total_vram_bytes=primary_adp.dedicated_vram_bytes or primary_adp.shared_mem_bytes,
            unified_memory=primary_adp.is_integrated,
            has_fp16_tc=True,
            has_bf16_tc=has_bf16,
            has_fp8_tc=False,
            has_graph_capture=False,
            recommended_quality="eco" if primary_adp.is_integrated else "balanced",
            recommended_pose_provider=pose_prov,
            recommended_seg_provider=seg_prov,
            recommended_sync_mode="yield",
            available_ort_providers=provs,
            adapters=adapters,
            has_npu=has_npu,
        ))

    # 4b. Linux / Non-DXGI Intel OpenVINO GPU + NPU discovery
    if pref in ("auto", "openvino", "intel", "igpu") and ov_ok:
        intel_ov = _probe_intel_linux_or_ov(ov_ok)
        if intel_ov is not None:
            return _finalize_profile(GpuProfile(
                vendor="intel",
                backend="openvino",
                device_name=intel_ov["device_name"],
                arch_name=intel_ov["arch_name"],
                device_id=0,
                secondary_igpu_id=None,
                secondary_igpu_name="",
                num_multiprocessors=0,
                wave_size=16,
                clock_mhz=0,
                total_vram_bytes=0,
                unified_memory=intel_ov["is_integrated"],
                has_fp16_tc=True,
                has_bf16_tc=intel_ov["has_bf16_tc"],
                has_fp8_tc=False,
                has_graph_capture=False,
                recommended_quality="eco" if intel_ov["is_integrated"] else "balanced",
                recommended_pose_provider="OpenVINOExecutionProvider",
                recommended_seg_provider="OpenVINOExecutionProvider",
                recommended_sync_mode="fast",
                available_ort_providers=provs,
                adapters=adapters,
                has_npu=intel_ov["has_npu"],
            ))

    # 5. Universal Zero-Spin CPU SIMD Fallback (AVX-512 / AVX2 / NEON)
    if pref != "cpu":
        if primary_adp is not None and not probe_errors:
            probe_errors.append(
                f"Physical GPU '{primary_adp.name}' ({primary_adp.vendor.upper()}) detected, but no GPU execution "
                f"provider is available (ORT providers={list(provs)}). Re-run install.bat / install_deps.py to install "
                f"ChronoLogic Engine + GPU ONNX Runtime."
            )
        elif pref != "auto" and not probe_errors:
            probe_errors.append(
                f"Requested GPU backend '{pref}' could not be initialized (detected adapters="
                f"{[a.name for a in adapters]}, ORT providers={list(provs)})."
            )
        elif not adapters and not probe_errors:
            probe_errors.append(
                f"No supported GPU adapter detected (ORT providers={list(provs)})."
            )
    cpu_name = platform.processor() or platform.machine() or "CPU"
    simd_arch, simd_lanes = _detect_cpu_simd()
    phys_cores = get_physical_cpu_count()
    return _finalize_profile(GpuProfile(
        vendor="cpu",
        backend="cpu",
        device_name=cpu_name,
        arch_name=simd_arch,
        device_id=0,
        secondary_igpu_id=None,
        secondary_igpu_name="",
        num_multiprocessors=phys_cores,
        wave_size=simd_lanes,
        clock_mhz=0,
        total_vram_bytes=0,
        unified_memory=True,
        has_fp16_tc=False,
        has_bf16_tc=False,
        has_fp8_tc=False,
        has_graph_capture=False,
        recommended_quality="eco",
        recommended_pose_provider="CPUExecutionProvider",
        recommended_seg_provider="CPUExecutionProvider",
        recommended_sync_mode="fast",
        available_ort_providers=provs,
        adapters=adapters,
        gpu_init_errors=tuple(probe_errors),
    ))


def _resolve_dml_device_id(profile: GpuProfile, device_id_override: int | None) -> int:
    """Resolve true Windows DXGI adapter index for DirectML (never confuse HIP/CUDA indices with DXGI indices)."""
    if device_id_override is not None:
        return int(device_id_override)
    if profile.adapters:
        if profile.unified_memory:
            igpus = [a for a in profile.adapters if a.is_integrated]
            if igpus:
                return igpus[0].index
        discrete = [a for a in profile.adapters if not a.is_integrated]
        if discrete:
            return max(discrete, key=lambda a: a.dedicated_vram_bytes).index
        return profile.adapters[0].index
    return int(profile.device_id)


def dml_provider(device_id: int, adapters: Any = ()) -> tuple[str, dict[str, Any]]:
    """DirectML on one graphics adapter.

    Intel's driver-side shortcuts ("metacommands") return garbage for our person detector: on a UHD 770 it scores a clearly
    visible person 0.002 instead of 0.87, so nobody is ever found. The generic shaders are right and about as fast.
    """
    opts: dict[str, Any] = {"device_id": int(device_id)}
    if any(int(a.index) == int(device_id) and a.vendor == "intel" for a in (adapters or ())):
        opts["disable_metacommands"] = "true"
    return "DmlExecutionProvider", opts


def build_ort_providers(
    profile: GpuProfile,
    role: str = "pose",
    device_id_override: int | None = None,
    cache_dir: Path | None = None,
    *,
    enable_graph: bool = False,
) -> list[Any]:
    """Build hardware-tuned ONNX Runtime provider chain for the detected modern GPU/iGPU architecture.

    Note: `enable_graph` defaults to False so dynamic-batch multi-camera inference (`B=1..8`) and
    non-IO-bound `sess.run()` calls never fail CUDA/HIP graph shape-stability invariants; pass
    `enable_graph=True` only for static-shape persistent-IO-binding sessions!
    """
    dev_id = profile.device_id if device_id_override is None else int(device_id_override)
    provs = set(profile.available_ort_providers)
    chain: list[Any] = []

    # 0. Secondary iGPU async offload for segmentation (0% dGPU contention!)
    if role == "seg" and profile.secondary_igpu_id is not None and device_id_override is None:
        if "DmlExecutionProvider" in provs:
            return [dml_provider(profile.secondary_igpu_id, profile.adapters), "CPUExecutionProvider"]

    # WDDM & Chrono Zero-DirectML Guard: when Chrono-ROCm or Chrono-CUDA owns the primary GPU,
    # NEVER place DirectML segmentation on the primary GPU (use secondary iGPU, native CUDA EP, or async CPU-Seg!).
    if role == "seg" and profile.backend in ("chrono_rocm", "chrono_cuda"):
        if profile.secondary_igpu_id is None and device_id_override is None:
            if profile.backend == "chrono_cuda" and "CUDAExecutionProvider" in provs:
                return [("CUDAExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"]
            return ["CPUExecutionProvider"]
        if (
            sys.platform == "win32"
            and device_id_override is not None
            and int(device_id_override) == int(profile.device_id)
            and os.environ.get("CHRONO_ALLOW_MIXED_DML") != "1"
        ):
            if profile.secondary_igpu_id is not None and "DmlExecutionProvider" in provs:
                return [dml_provider(profile.secondary_igpu_id, profile.adapters), "CPUExecutionProvider"]
            if profile.backend == "chrono_cuda" and "CUDAExecutionProvider" in provs:
                return [("CUDAExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"]
            return ["CPUExecutionProvider"]

    # 1. NVIDIA TensorRT (sm_75..sm_120+ Turing/Ampere/Ada/Hopper/Blackwell)
    if profile.backend == "tensorrt" and "TensorrtExecutionProvider" in provs:
        ws_bytes = 2 * (1024 ** 3) if profile.vram_gb >= 7.5 else 1 * (1024 ** 3)
        trt_opts: dict[str, Any] = {
            "device_id": dev_id,
            "trt_fp16_enable": bool(profile.has_fp16_tc),
            "trt_builder_optimization_level": 3,
            "trt_max_workspace_size": ws_bytes,
            "trt_cuda_graph_enable": bool(enable_graph and role == "pose"),
        }
        if cache_dir is not None:
            arch_cache = Path(cache_dir) / f"trt_{profile.arch_name}"
            arch_cache.mkdir(parents=True, exist_ok=True)
            trt_opts["trt_engine_cache_enable"] = True
            trt_opts["trt_engine_cache_path"] = str(arch_cache)
            trt_opts["trt_timing_cache_enable"] = True
            trt_opts["trt_timing_cache_path"] = str(arch_cache)
        chain.append(("TensorrtExecutionProvider", trt_opts))

    # 2. NVIDIA CUDA (direct, chrono_cuda fallback, or TRT subgraph fallback)
    if profile.backend in ("tensorrt", "cuda", "chrono_cuda") and "CUDAExecutionProvider" in provs:
        chain.append(
            (
                "CUDAExecutionProvider",
                {
                    "device_id": dev_id,
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "EXHAUSTIVE" if (enable_graph and role == "pose") else "HEURISTIC",
                    "cudnn_conv_use_max_workspace": "1",
                    "do_copy_in_default_stream": True,
                    "enable_cuda_graph": bool(enable_graph and role == "pose"),
                },
            )
        )
    # 3. AMD MIGraphX / ROCm
    elif profile.backend in ("migraphx", "rocm", "chrono_rocm"):
        if "MIGraphXExecutionProvider" in provs:
            mgx_opts: dict[str, Any] = {
                "device_id": dev_id,
                "migraphx_fp16_enable": bool(profile.has_fp16_tc),
            }
            if cache_dir is not None:
                mgx_cache = Path(cache_dir) / f"migraphx_{profile.arch_name}"
                mgx_cache.mkdir(parents=True, exist_ok=True)
                mgx_opts["migraphx_save_compiled_model"] = True
                mgx_opts["migraphx_load_compiled_model"] = True
                mgx_opts["migraphx_model_cache_dir"] = str(mgx_cache)
            chain.append(("MIGraphXExecutionProvider", mgx_opts))
        if "ROCMExecutionProvider" in provs:
            chain.append(
                (
                    "ROCMExecutionProvider",
                    {
                        "device_id": dev_id,
                        "arena_extend_strategy": "kSameAsRequested",
                        "do_copy_in_default_stream": True,
                        "tunable_op_enable": 1,
                        "tunable_op_tuning_enable": 1,
                        "enable_hip_graph": int(bool(enable_graph and role == "pose")),
                    },
                )
            )
    # 4. Intel Arc / Core Ultra OpenVINO
    elif profile.backend == "openvino" and "OpenVINOExecutionProvider" in provs:
        ov_opts: dict[str, Any] = {
            "device_type": "GPU_FP16",
            "load_config": json.dumps({"GPU": {"PERFORMANCE_HINT": "LATENCY"}}),
        }
        if cache_dir is not None:
            ov_cache = Path(cache_dir) / "ov_cache"
            ov_cache.mkdir(parents=True, exist_ok=True)
            ov_opts["cache_dir"] = str(ov_cache)
        chain.append(("OpenVINOExecutionProvider", ov_opts))
    # 5. Apple Silicon CoreML (ANE + Metal GPU)
    elif profile.backend == "coreml" and "CoreMLExecutionProvider" in provs:
        mac_major = 14
        try:
            ver = platform.mac_ver()[0]
            if ver:
                mac_major = int(ver.split(".")[0])
        except Exception:
            pass
        cm_opts: dict[str, Any] = {
            "MLComputeUnits": "ALL",
            "ModelFormat": "MLProgram" if mac_major >= 12 else "NeuralNetwork",
            "SpecializationStrategy": "FastPrediction",
        }
        if cache_dir is not None:
            cm_cache = Path(cache_dir) / "coreml_cache"
            cm_cache.mkdir(parents=True, exist_ok=True)
            cm_opts["ModelCacheDirectory"] = str(cm_cache)
        chain.append(("CoreMLExecutionProvider", cm_opts))

    # 6. Windows DirectML fallback (strictly last resort — NEVER mix DirectML onto a Chrono-active GPU!)
    if "DmlExecutionProvider" in provs and profile.backend != "cpu":
        dml_dev = _resolve_dml_device_id(profile, device_id_override)
        block_mixed_dml = (
            sys.platform == "win32"
            and os.environ.get("CHRONO_ALLOW_MIXED_DML") != "1"
            and (
                (role == "seg" and profile.backend in ("chrono_rocm", "chrono_cuda") and dml_dev == int(profile.device_id))
                or is_chrono_gpu_active_on(dml_dev)
            )
        )
        if not block_mixed_dml:
            chain.append(dml_provider(dml_dev, profile.adapters))

    chain.append("CPUExecutionProvider")
    return chain


def _provider_name(item: Any) -> str:
    return item[0] if isinstance(item, (tuple, list)) else str(item)


def create_optimized_ort_session(
    model_path: str | Path,
    profile: GpuProfile | None = None,
    role: str = "pose",
    device_id_override: int | None = None,
    cpu_threads: int = 0,
    cache_dir: Path | None = None,
    *,
    enable_graph: bool = False,
    free_dim_overrides: dict[str, int] | None = None,
    require_gpu: bool = False,
) -> tuple[Any, str]:
    """Create a zero-spin, hardware-tuned `ort.InferenceSession` and return `(session, active_provider_name)`.

    Includes automatic resilience against ORT 1.24 `SimplifiedLayerNormFusion` crashes on mixed-precision
    FP16 models, static DirectML free-dimension overrides (`batch_size=1`, `B=1` -> 5.2x faster ViTPose-Small
    & 18.6x faster ST-OccNet v12 via full D3D12 metacommand fusion!), and loud GPU->CPU fallback diagnostics
    (raising `GpuInitializationError` when `require_gpu=True` so GPU failures are never silently masked!).
    """
    _LAST_ORT_GPU_FALLBACK.reason = ""
    if ort is None:
        raise RuntimeError("onnxruntime is not installed")
    prof = profile if profile is not None else detect_gpu_profile()

    if role == "cpu":
        providers: list[Any] = ["CPUExecutionProvider"]
    else:
        providers = build_ort_providers(
            prof,
            role=role,
            device_id_override=device_id_override,
            cache_dir=cache_dir,
            enable_graph=enable_graph,
        )

    primary_prov = _provider_name(providers[0]) if providers else "CPUExecutionProvider"
    requested_gpu_provs = tuple(_provider_name(p) for p in providers if _provider_name(p) != "CPUExecutionProvider")
    want_gpu = (role != "cpu") and (prof.backend != "cpu" or bool(prof.gpu_init_errors) or require_gpu)
    uses_dml = any(_provider_name(p) == "DmlExecutionProvider" for p in providers)
    is_ov_primary = primary_prov == "OpenVINOExecutionProvider"

    # DirectML disables static D3D12 metacommand fusion whenever an ONNX graph exposes a symbolic
    # batch dimension (`batch_size`, `B`, `batch`). Pinning batch=1 on DirectML unlocks 5.2x speedup
    # on `vitpose_plus_small_fp16.onnx` (29.0 -> 5.6 ms) & 18.6x on `kinect_st_occnet_v12` (26.8 -> 1.44 ms)!
    eff_free_dims: dict[str, int] = {}
    if free_dim_overrides is not None:
        eff_free_dims = {str(k): int(v) for k, v in free_dim_overrides.items()}
    elif uses_dml and primary_prov == "DmlExecutionProvider" and role in ("pose", "st", "seg"):
        eff_free_dims = {"batch_size": 1, "B": 1, "batch": 1, "N": 1}

    def _make_so(opt_level: Any, log_sev: int = 3) -> Any:
        so = ort.SessionOptions()
        so.log_severity_level = log_sev
        so.graph_optimization_level = opt_level
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.enable_mem_pattern = (not uses_dml) and (primary_prov != "DmlExecutionProvider")
        so.inter_op_num_threads = 1
        if cpu_threads > 0:
            so.intra_op_num_threads = int(cpu_threads)
        elif primary_prov == "CPUExecutionProvider" or prof.backend == "cpu":
            so.intra_op_num_threads = min(8, max(2, get_physical_cpu_count()))
        else:
            so.intra_op_num_threads = 2
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if eff_free_dims and hasattr(so, "add_free_dimension_override_by_name"):
            for dim_name, dim_val in eff_free_dims.items():
                try:
                    so.add_free_dimension_override_by_name(dim_name, int(dim_val))
                except Exception:
                    pass
        return so

    first_opt = (
        ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        if is_ov_primary
        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    mpath_s = str(model_path)
    try:
        mpath_key = str(Path(mpath_s).resolve())
    except Exception:
        mpath_key = mpath_s
    if eff_free_dims:
        dim_sig = ",".join(f"{k}={v}" for k, v in sorted(eff_free_dims.items()))
        mpath_cache_key = f"{mpath_key}|dims:{dim_sig}"
    else:
        mpath_cache_key = mpath_key

    dml_dev_req = _resolve_dml_device_id(prof, device_id_override) if uses_dml else -1
    if uses_dml and primary_prov == "DmlExecutionProvider":
        cached = _get_cached_dml_session(mpath_cache_key, dml_dev_req)
        if cached is not None:
            register_active_dml_device(dml_dev_req)
            return cached, "DmlExecutionProvider"

    # Preemptively avoid ORT 1.24 SimplifiedLayerNormFusion crash on mixed-precision FP16 AND DirectML graphs!
    # On onnxruntime-directml 1.24.x, even a failed attempt #1 InferenceSession constructor tears down the shared
    # per-device BucketizedBufferAllocator and triggers 0xC0000005 ([rcx+0x90]) on surviving DML sessions.
    is_fp16_name = ("fp16" in Path(mpath_s).name.lower()) or uses_dml
    attempts: list[tuple[Any, list[Any], list[str] | None, int]] = []
    if is_fp16_name:
        attempts.append((first_opt, providers, ["SimplifiedLayerNormFusion"], 3))
    if not uses_dml:
        attempts.append((first_opt, providers, None, 4))
    if not is_fp16_name:
        attempts.append((first_opt, providers, ["SimplifiedLayerNormFusion"], 3))
    attempts.append((ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, providers, ["SimplifiedLayerNormFusion"] if uses_dml else None, 3))

    minimal_provs: list[Any] = []
    for p in providers:
        pname = _provider_name(p)
        if pname == "DmlExecutionProvider" and isinstance(p, tuple):
            minimal_provs.append((pname, {"device_id": p[1].get("device_id", 0)}))
        elif pname in ("CUDAExecutionProvider", "ROCMExecutionProvider") and isinstance(p, tuple):
            minimal_provs.append((pname, {"device_id": p[1].get("device_id", 0)}))
        elif pname == "OpenVINOExecutionProvider":
            minimal_provs.append((pname, {"device_type": "GPU_FP16"}))
        elif pname != "TensorrtExecutionProvider":
            minimal_provs.append(pname)
    if minimal_provs and minimal_provs != providers:
        attempts.append((ort.GraphOptimizationLevel.ORT_ENABLE_ALL, minimal_provs, ["SimplifiedLayerNormFusion"], 3))
        attempts.append((ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, minimal_provs, None, 3))
    if not (require_gpu and role != "cpu"):
        attempts.append((ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, ["CPUExecutionProvider"], None, 3))

    last_err: Exception | None = None
    attempt_errors: list[str] = []
    sess = None
    used_provs: list[Any] = []
    for opt_lvl, prov_list, dis_opt, log_sev in attempts:
        if require_gpu and role != "cpu" and all(_provider_name(p) == "CPUExecutionProvider" for p in prov_list):
            continue
        try:
            so = _make_so(opt_lvl, log_sev=log_sev)
            if dis_opt is not None:
                sess = ort.InferenceSession(mpath_s, sess_options=so, providers=prov_list, disabled_optimizers=dis_opt)
            else:
                sess = ort.InferenceSession(mpath_s, sess_options=so, providers=prov_list)
            used_provs = prov_list
            break
        except Exception as e:
            last_err = e
            p_tags = ",".join(_provider_name(p) for p in prov_list)
            attempt_errors.append(f"[{p_tags}]: {e}")
            continue

    if sess is None:
        if require_gpu and role != "cpu":
            reasons = list(prof.gpu_init_errors) + attempt_errors
            if not reasons:
                reasons.append(
                    f"No GPU ONNX Runtime provider succeeded for {Path(mpath_s).name} "
                    f"(attempted={list(requested_gpu_provs)}, available={list(prof.available_ort_providers)})."
                )
            msg = f"GPU initialization failed for {role} ({Path(mpath_s).name}) — refusing silent CPU fallback: {' | '.join(reasons[-3:])}"
            _LAST_ORT_GPU_FALLBACK.reason = msg
            print(f"[ERROR] [Kononect GPU] {msg}", file=sys.stderr, flush=True)
            raise GpuInitializationError(
                msg,
                component=role,
                reasons=reasons,
                detected_gpus=tuple(a.name for a in prof.adapters) or ((prof.device_name,) if prof.vendor != "cpu" else ()),
                attempted_providers=requested_gpu_provs,
            )
        raise last_err if last_err is not None else RuntimeError(f"Failed to initialize ORT session for {model_path}")

    active_list = sess.get_providers()
    active = active_list[0] if active_list else "CPUExecutionProvider"
    if want_gpu and active == "CPUExecutionProvider":
        reasons = list(prof.gpu_init_errors) + attempt_errors
        if requested_gpu_provs and not attempt_errors:
            reasons.append(
                f"ONNX Runtime silently dropped GPU provider(s) {list(requested_gpu_provs)} to CPUExecutionProvider "
                f"for {Path(mpath_s).name}."
            )
        elif not reasons:
            reasons.append(
                f"No GPU execution provider available for {Path(mpath_s).name} (ORT providers={list(prof.available_ort_providers)})."
            )
        fb_msg = f"{role} ({Path(mpath_s).name}) fell back to CPUExecutionProvider: {' | '.join(reasons[-3:])}"
        _LAST_ORT_GPU_FALLBACK.reason = fb_msg
        print(f"[ERROR] [Kononect GPU] WARNING — CPU FALLBACK: {fb_msg}", file=sys.stderr, flush=True)
        if require_gpu:
            raise GpuInitializationError(
                f"GPU initialization failed for {role} ({Path(mpath_s).name}) — CPU ONLY fallback blocked: {' | '.join(reasons[-3:])}",
                component=role,
                reasons=reasons,
                detected_gpus=tuple(a.name for a in prof.adapters) or ((prof.device_name,) if prof.vendor != "cpu" else ()),
                attempted_providers=requested_gpu_provs,
            )
    if active == "DmlExecutionProvider":
        dml_dev_used = 0 if device_id_override is None else int(device_id_override)
        for p in used_provs:
            if _provider_name(p) == "DmlExecutionProvider":
                if isinstance(p, (tuple, list)) and len(p) >= 2 and isinstance(p[1], dict) and "device_id" in p[1]:
                    dml_dev_used = int(p[1]["device_id"])
                break
        register_active_dml_device(dml_dev_used)
        retain_dml_session(sess, dml_dev_used, cache_key=(mpath_cache_key, dml_dev_used))
    return sess, active


_DML_LOCKS_GUARD = threading.Lock()
_DML_DEVICE_LOCKS: dict[int, threading.RLock] = {}
_DML_RETAINED_SESSIONS: list[Any] = []
_DML_SESSION_CACHE: dict[tuple[str, int], Any] = {}


def _release_retained_dml_sessions_at_exit() -> None:
    """Release process-lifetime DirectML session anchors only at interpreter shutdown."""
    with _DML_LOCKS_GUARD:
        _DML_SESSION_CACHE.clear()
        _DML_RETAINED_SESSIONS.clear()


atexit.register(_release_retained_dml_sessions_at_exit)


def _get_cached_dml_session(model_key: str, device_id: int) -> Any | None:
    with _DML_LOCKS_GUARD:
        return _DML_SESSION_CACHE.get((model_key, int(device_id)))


def retain_dml_session(
    sess: Any,
    device_id: int = 0,
    *,
    cache_key: tuple[str, int] | None = None,
) -> None:
    """Pin a live `DmlExecutionProvider` `ort.InferenceSession` for the process lifetime.

    Workaround for an upstream `onnxruntime-directml 1.24.x` bug in `BucketizedBufferAllocator.cpp`:
    destroying ANY `DmlExecutionProvider` session on `device_id=D` while another `DmlExecutionProvider`
    session on `device_id=D` remains alive nulls out the shared per-device allocator pointer, causing
    an immediate native `0xC0000005` Access Violation (read at `0x0000000000000090`) on the next `.run()`.
    Real `ort.InferenceSession` instances are retained (and optionally reused via `cache_key`); unit-test
    mocks and non-DirectML sessions are ignored.
    """
    if sess is None or ort is None:
        return
    if not isinstance(sess, ort.InferenceSession):
        return
    try:
        provs = sess.get_providers()
    except Exception:
        return
    if not provs or provs[0] != "DmlExecutionProvider":
        return
    dev = int(device_id)
    register_active_dml_device(dev)
    with _DML_LOCKS_GUARD:
        if not any(s is sess for s in _DML_RETAINED_SESSIONS):
            _DML_RETAINED_SESSIONS.append(sess)
        if cache_key is not None:
            _DML_SESSION_CACHE[(str(cache_key[0]), int(cache_key[1]))] = sess


def get_dml_device_lock(device_id: int = 0) -> threading.RLock:
    """Return a process-wide re-entrant mutex serializing concurrent DirectML `session.run()` calls on the same GPU adapter.

    Prevents native `0xC0000005` Access Violations inside `DirectML.dll` / `nvwgf2umx.dll` when multiple
    sessions (e.g. ViTPose + YOLO11n-Seg on `DML0`) execute from different Python threads on NVIDIA/AMD GPUs.
    """
    dev = int(device_id)
    with _DML_LOCKS_GUARD:
        lk = _DML_DEVICE_LOCKS.get(dev)
        if lk is None:
            lk = threading.RLock()
            _DML_DEVICE_LOCKS[dev] = lk
        return lk


class AcceleratedORTSession:
    """Zero-reallocation persistent GPU IO-Binding wrapper over `ort.InferenceSession` (CUDA/TRT/ROCm/DML/OpenVINO/CoreML/CPU)."""

    def __init__(self, sess: Any, active_provider: str, device_id: int = 0) -> None:
        self.sess = sess
        self.active_provider = active_provider
        self.device_id = int(device_id)
        self._dml_lock: threading.RLock | None = (
            get_dml_device_lock(self.device_id) if active_provider == "DmlExecutionProvider" else None
        )
        inputs = sess.get_inputs()
        self.in_name = inputs[0].name
        self.in_names = [i.name for i in inputs]
        self.out_names = [o.name for o in sess.get_outputs()]
        self._use_iob = active_provider in (
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
            "ROCMExecutionProvider",
        )
        self._dev_type = "cuda" if self._use_iob else "cpu"
        self._iob = sess.io_binding() if self._use_iob else None
        self._dev_in_val: Any = None
        self._dev_in_sig: tuple[tuple[int, ...], Any] | None = None
        self._outputs_bound = False

    def _bind_outputs_once(self) -> None:
        if self._iob is None or self._outputs_bound:
            return
        for oname in self.out_names:
            self._iob.bind_output(oname, "cpu")
        self._outputs_bound = True

    def run_single(self, x: np.ndarray) -> list[np.ndarray]:
        """Run single-input inference using persistent in-place GPU IO-Binding when on CUDA/TRT/ROCm."""
        if self._iob is not None and ort is not None:
            try:
                xc = np.ascontiguousarray(x)
                sig = (xc.shape, xc.dtype)
                if self._dev_in_val is None or self._dev_in_sig != sig:
                    self._iob.clear_binding_inputs()
                    self._dev_in_val = ort.OrtValue.ortvalue_from_numpy(xc, self._dev_type, self.device_id)
                    self._iob.bind_ortvalue_input(self.in_name, self._dev_in_val)
                    self._dev_in_sig = sig
                    self._bind_outputs_once()
                else:
                    self._dev_in_val.update_inplace(xc)
                self.sess.run_with_iobinding(self._iob)
                return [o.numpy() for o in self._iob.get_outputs()]
            except Exception:
                self._iob = None
                self._dev_in_val = None
                self._dev_in_sig = None
                self._outputs_bound = False
        if self._dml_lock is not None:
            with self._dml_lock:
                return self.sess.run(None, {self.in_name: x})
        return self.sess.run(None, {self.in_name: x})

    def run(self, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        """General multi-input inference helper (uses persistent GPU IO-Binding when single-input)."""
        if len(feed) == 1 and self.in_name in feed:
            return self.run_single(feed[self.in_name])
        if self._dml_lock is not None:
            with self._dml_lock:
                return self.sess.run(None, feed)
        return self.sess.run(None, feed)


# ---------------------------------------------------------------------------
# Optional phystools/ChronoEngine Integration (100% Standalone Fallback Safe)
# ---------------------------------------------------------------------------

def check_wddm_directml_safety(device_id: int = 0) -> dict[str, Any]:
    """Detect Windows DirectML + AMD ROCm-HIP mixed-backend collisions (`amdkmdag.sys` TDR guard).

    Per-adapter aware: when DirectML is ONLY registered on a secondary iGPU (e.g. `device_id=1`)
    or `kinect_chrono_gpu._HipRuntime._instances` ALREADY holds `device_id=0`, re-initializing
    Chrono-ROCm HIP on `device_id=0` is safe (and avoids falling back onto `DML[0]` over active HIP!).
    Delegates DLL probing to `chrono_engine.check_wddm_directml_safety` when installed, with an
    identical zero-dependency `kernel32.GetModuleHandleA` fallback when `chrono_engine` is absent.
    """
    dev_i = int(device_id)
    dml_active_devs = get_active_dml_devices()
    hip_active_on_dev = _is_chrono_hip_active_on(dev_i)
    rocm_loaded = False
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetModuleHandleA.argtypes = [ctypes.c_char_p]
            k32.GetModuleHandleA.restype = ctypes.c_void_p
            rocm_loaded = bool(
                k32.GetModuleHandleA(b"amdhip64_6.dll")
                or k32.GetModuleHandleA(b"amdhip64.dll")
            )
        except Exception:
            rocm_loaded = False

    def _eval_per_device_safety(dml_loaded_flag: bool, raw_rec: str, source: str, plat: str) -> dict[str, Any]:
        if plat != "win32":
            return {
                "platform": plat,
                "device_id": dev_i,
                "directml_loaded": False,
                "rocm_hip_loaded": False,
                "active_dml_devices": sorted(dml_active_devs),
                "hip_active_on_device": hip_active_on_dev,
                "safe_for_rocm_dgpu": True,
                "safe_for_directml_dgpu": True,
                "recommendation": "Non-Windows platform; no WDDM DirectML conflict.",
                "source": source,
            }
        # Only collide on device_id=0 when DirectML is active on device 0 (or loaded externally with no registry)
        # AND Chrono-HIP does NOT already own device 0!
        dml_only_other_adapters = bool(dml_active_devs) and (dev_i not in dml_active_devs)
        if dev_i != 0:
            safe_rocm = True
            safe_dml = True
        else:
            safe_rocm = (not dml_loaded_flag) or hip_active_on_dev or dml_only_other_adapters
            safe_dml = not (rocm_loaded or hip_active_on_dev)
        if not safe_rocm:
            rec = raw_rec or (
                "DirectML is loaded on device_id=0 in this process. Do NOT initialize ROCm HIP on device_id=0 "
                "simultaneously; route auxiliary work to device_id=1 (iGPU) or isolate in a subprocess."
            )
        elif dml_loaded_flag and dev_i == 0 and (hip_active_on_dev or dml_only_other_adapters):
            rec = (
                f"Safe to reuse ROCm HIP on device_id=0 (DirectML active only on adapters {sorted(dml_active_devs)}; "
                f"hip_active={hip_active_on_dev}). Never bind DirectML onto device_id=0."
            )
        elif not safe_dml:
            rec = (
                "ROCm HIP is loaded in this process. Avoid binding DirectML onto device_id=0 "
                "simultaneously; route auxiliary DirectML workloads to device_id=1 (iGPU) or CPU."
            )
        else:
            rec = raw_rec or "Safe to run ROCm HIP."
        return {
            "platform": plat,
            "device_id": dev_i,
            "directml_loaded": dml_loaded_flag,
            "rocm_hip_loaded": rocm_loaded,
            "active_dml_devices": sorted(dml_active_devs),
            "hip_active_on_device": hip_active_on_dev,
            "safe_for_rocm_dgpu": safe_rocm,
            "safe_for_directml_dgpu": safe_dml,
            "recommendation": rec,
            "source": source,
        }

    ce = _get_chrono_engine()
    if ce is not None and hasattr(ce, "check_wddm_directml_safety"):
        try:
            rep = ce.check_wddm_directml_safety(device_id=dev_i)
            return _eval_per_device_safety(
                bool(rep.directml_loaded),
                str(rep.recommendation),
                "chrono_engine",
                str(rep.platform),
            )
        except Exception:
            pass

    if sys.platform != "win32":
        return _eval_per_device_safety(False, "", "builtin", sys.platform)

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

    return _eval_per_device_safety(dml_loaded, "", "builtin", "win32")


def detect_apple_gpu_family(
    profile: GpuProfile | None = None,
    arch_name: str = "",
) -> int | None:
    """Return Apple GPU family generation (`7`=M1, `8`=M2, `9`=M3/M4, `10`=M5/M6+) if identifiable."""
    def _gen_to_family(gen: int) -> int | None:
        if gen == 1:
            return 7
        if gen == 2:
            return 8
        if gen in (3, 4):
            return 9
        if gen >= 5:
            return 10
        return None

    probe_text = " ".join(
        s for s in (
            profile.arch_name if profile is not None else "",
            profile.device_name if profile is not None else "",
            arch_name,
        )
        if s
    )

    ce = _get_chrono_engine()
    if ce is not None and hasattr(ce, "detect_apple_gpu_family"):
        try:
            ce_prof = profile if (profile is not None and hasattr(profile, "cc_major")) else None
            fam = ce.detect_apple_gpu_family(profile=ce_prof, arch_name=arch_name)
            if fam is not None:
                return int(fam)
        except Exception:
            pass

    if probe_text:
        m_ap = re.search(r"apple(\d+)", probe_text, flags=re.IGNORECASE)
        if m_ap:
            return int(m_ap.group(1))
        m_chip = re.search(r"\bM(\d+)\b", probe_text, flags=re.IGNORECASE)
        if m_chip:
            return _gen_to_family(int(m_chip.group(1)))

    if profile is not None and profile.vendor == "apple" and profile.has_bf16_tc:
        return 9

    if sys.platform == "darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            ).strip()
            m_chip = re.search(r"\bM(\d+)\b", brand, flags=re.IGNORECASE)
            if m_chip:
                return _gen_to_family(int(m_chip.group(1)))
        except Exception:
            pass
    return None


def has_fast_fp64(profile: GpuProfile | None) -> bool:
    """Return True ONLY on 1/2-rate FP64 datacenter silicon (A100/H100/B100-B300, CDNA2/3/4)."""
    if profile is None:
        return False
    ce = _get_chrono_engine()
    if ce is not None and hasattr(ce, "has_fast_fp64") and hasattr(profile, "cc_major"):
        try:
            return bool(ce.has_fast_fp64(profile))
        except Exception:
            pass
    arch = profile.arch_name.lower()
    if profile.vendor == "nvidia" or profile.backend in ("cuda", "tensorrt", "chrono_cuda"):
        m = re.match(r"^(?:sm|compute)_(\d+)$", arch)
        if m:
            return int(m.group(1)) in (80, 90, 100, 103)
        return False
    if profile.vendor == "amd" or profile.backend in ("rocm", "chrono_rocm", "migraphx"):
        return arch.startswith(("gfx908", "gfx90a", "gfx94", "gfx95"))
    return False


def resolve_cuda_ptx_fallback_arch(
    arch_name: str,
    supported_archs: Sequence[str] | None = None,
) -> str:
    """Select native SM target if supported, else forward-JIT PTX fallback (e.g. `sm_120 -> compute_90`)."""
    sup_seq: Sequence[str] = (
        ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")
        if supported_archs is None
        else supported_archs
    )
    ce = _get_chrono_engine()
    if ce is not None and hasattr(ce, "resolve_cuda_ptx_fallback_arch"):
        try:
            return str(ce.resolve_cuda_ptx_fallback_arch(arch_name, sup_seq))
        except Exception:
            pass

    clean = arch_name.strip().lower()
    if clean.startswith("compute_"):
        sm = "sm_" + clean[len("compute_"):]
    elif clean.startswith("sm_"):
        sm = clean
    else:
        sm = f"sm_{clean}"
    sup = {s.strip().lower() for s in sup_seq}
    if sm in sup:
        return sm
    try:
        target_num = int(sm.split("_")[1])
    except (IndexError, ValueError):
        target_num = 90
    best = 80
    for s in sup:
        m = re.match(r"^(?:sm|compute)_(\d+)$", s)
        if m:
            v = int(m.group(1))
            if v <= target_num and v > best:
                best = v
    return f"compute_{best}"


def probe_chrono_engine_profile(
    backend: str = "auto",
    device_id: int = -1,
) -> dict[str, Any] | None:
    """Query live hardware profile via optional `chrono_engine.detect_gpu_profile` (WDDM-safe)."""
    ce = _get_chrono_engine()
    if ce is None or not hasattr(ce, "detect_gpu_profile"):
        return None
    be = backend.strip().lower() if backend else "auto"
    dev_i = int(device_id)
    # Guard against mixed DirectML + ROCm-HIP on Windows device_id=0
    if sys.platform == "win32" and be in ("auto", "rocm", "hip") and dev_i <= 0:
        if os.environ.get("CHRONO_ALLOW_MIXED_DML") != "1":
            safety = check_wddm_directml_safety(device_id=0)
            if not safety["safe_for_rocm_dgpu"]:
                return None
    try:
        prof = ce.detect_gpu_profile(backend=be, device_id=dev_i)
        if prof is None:
            return None
        d = asdict(prof)
        d["vram_gb"] = float(prof.vram_gb)
        d["has_fast_fp64"] = bool(ce.has_fast_fp64(prof)) if hasattr(ce, "has_fast_fp64") else False
        d["summary"] = str(prof.summary())
        return d
    except Exception:
        return None


def probe_vulkan_compute() -> dict[str, Any]:
    """Read-only Vulkan 1.x hardware compute queue enumeration (zero-ROCm / zero-CUDA / zero-DirectML)."""
    ce = _get_chrono_engine()
    if ce is not None and hasattr(ce, "probe_vulkan_compute"):
        try:
            rep = ce.probe_vulkan_compute()
            out = rep.to_dict() if hasattr(rep, "to_dict") else asdict(rep)
            out["source"] = "chrono_engine"
            return out
        except Exception as exc:
            err_msg = str(exc)
    else:
        err_msg = "Optional phystools-chrono-engine not installed; install via `pip install phystools-kononect[chrono]`."

    loader_present = False
    if sys.platform == "win32":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        loader_present = (sys_root / "System32" / "vulkan-1.dll").is_file()
    elif sys.platform == "darwin":
        loader_present = any(
            Path(p).exists()
            for p in ("/usr/local/lib/libMoltenVK.dylib", "/opt/homebrew/lib/libMoltenVK.dylib")
        )
    else:
        loader_present = any(
            Path(p).exists()
            for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib64/libvulkan.so.1", "/usr/lib/libvulkan.so.1")
        )
    return {
        "available": False,
        "loader_loaded": loader_present,
        "devices": [],
        "error": err_msg,
        "source": "builtin",
    }


@dataclass(frozen=True)
class GemmTileConfig:
    """Per-architecture GEMM tile parameters persisted in `~/.cache/chrono/gemm_autotune.json`."""

    bm: int
    bn: int
    bk: int
    lds_pad: int
    vec_width: int
    isa_path: str
    tflops_measured: float = 0.0


def gemm_autotune_cache_path() -> Path:
    """Return persistent GEMM autotune JSON cache path (`~/.cache/chrono/gemm_autotune.json`)."""
    ce = _get_chrono_engine()
    if ce is not None and hasattr(ce, "gemm_autotune_cache_path"):
        try:
            return Path(ce.gemm_autotune_cache_path())
        except Exception:
            pass
    base = Path(os.environ.get("CHRONO_CACHE_DIR", Path.home() / ".cache" / "chrono"))
    return base / "gemm_autotune.json"


def load_gemm_autotune_cache(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load persisted per-architecture GEMM tile autotune entries from JSON cache."""
    p = Path(path) if path is not None else None
    ce = _get_chrono_engine()
    if ce is not None and hasattr(ce, "load_gemm_autotune_cache"):
        try:
            data = ce.load_gemm_autotune_cache(p)
            return data if isinstance(data, dict) else {}
        except Exception:
            pass
    target = p or gemm_autotune_cache_path()
    if not target.exists():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_gemm_autotune_cache(
    arch_name: str,
    m: int,
    n: int,
    k: int,
    cfg: GemmTileConfig | dict[str, Any],
    path: str | Path | None = None,
) -> Path:
    """Atomically persist a tuned GEMM tile config into `~/.cache/chrono/gemm_autotune.json`."""
    if isinstance(cfg, dict):
        norm_cfg = GemmTileConfig(
            bm=int(cfg["bm"]),
            bn=int(cfg["bn"]),
            bk=int(cfg["bk"]),
            lds_pad=int(cfg["lds_pad"]),
            vec_width=int(cfg["vec_width"]),
            isa_path=str(cfg["isa_path"]),
            tflops_measured=float(cfg.get("tflops_measured", 0.0)),
        )
    else:
        norm_cfg = GemmTileConfig(
            bm=int(cfg.bm),
            bn=int(cfg.bn),
            bk=int(cfg.bk),
            lds_pad=int(cfg.lds_pad),
            vec_width=int(cfg.vec_width),
            isa_path=str(cfg.isa_path),
            tflops_measured=float(getattr(cfg, "tflops_measured", 0.0)),
        )
    p = Path(path) if path is not None else None
    ce = _get_chrono_engine()
    if ce is not None and hasattr(ce, "save_gemm_autotune_cache") and hasattr(ce, "GemmTileConfig"):
        try:
            ce_cfg = ce.GemmTileConfig(
                bm=norm_cfg.bm,
                bn=norm_cfg.bn,
                bk=norm_cfg.bk,
                lds_pad=norm_cfg.lds_pad,
                vec_width=norm_cfg.vec_width,
                isa_path=norm_cfg.isa_path,
                tflops_measured=norm_cfg.tflops_measured,
            )
            return Path(ce.save_gemm_autotune_cache(arch_name, int(m), int(n), int(k), ce_cfg, p))
        except Exception:
            pass

    target = p or gemm_autotune_cache_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    cache = load_gemm_autotune_cache(target)
    key = f"{arch_name.lower()}|{int(m)}x{int(n)}x{int(k)}"
    cache[key] = asdict(norm_cfg)
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, target)
    return target


def get_recommended_gemm_tile(
    arch_name: str,
    m: int,
    n: int,
    k: int,
    *,
    cache_path: str | Path | None = None,
) -> GemmTileConfig:
    """Look up persisted autotuned GEMM tile for `(arch, M, N, K)` or return silicon-tuned default."""
    p = Path(cache_path) if cache_path is not None else None
    ce = _get_chrono_engine()
    if ce is not None and hasattr(ce, "get_recommended_gemm_tile"):
        try:
            c = ce.get_recommended_gemm_tile(arch_name, int(m), int(n), int(k), cache_path=p)
            return GemmTileConfig(
                bm=int(c.bm),
                bn=int(c.bn),
                bk=int(c.bk),
                lds_pad=int(c.lds_pad),
                vec_width=int(c.vec_width),
                isa_path=str(c.isa_path),
                tflops_measured=float(getattr(c, "tflops_measured", 0.0)),
            )
        except Exception:
            pass

    a = arch_name.lower()
    cache = load_gemm_autotune_cache(p)
    key = f"{a}|{int(m)}x{int(n)}x{int(k)}"
    if key in cache:
        c = cache[key]
        return GemmTileConfig(
            bm=int(c["bm"]),
            bn=int(c["bn"]),
            bk=int(c["bk"]),
            lds_pad=int(c["lds_pad"]),
            vec_width=int(c["vec_width"]),
            isa_path=str(c["isa_path"]),
            tflops_measured=float(c.get("tflops_measured", 0.0)),
        )
    if a.startswith("gfx103"):
        return GemmTileConfig(bm=64, bn=64, bk=32, lds_pad=8, vec_width=4, isa_path="v_dot2c_f32_f16")
    if a.startswith(("gfx11", "gfx12")):
        return GemmTileConfig(bm=128, bn=64, bk=32, lds_pad=8, vec_width=4, isa_path="wmma_f16")
    if a.startswith("gfx9"):
        return GemmTileConfig(bm=128, bn=128, bk=32, lds_pad=8, vec_width=4, isa_path="mfma_f16")
    if a.startswith("apple"):
        return GemmTileConfig(bm=64, bn=64, bk=32, lds_pad=4, vec_width=4, isa_path="simdgroup_f16")
    if a.startswith(("sm_90", "sm_100", "sm_103", "sm_120")):
        return GemmTileConfig(bm=128, bn=128, bk=64, lds_pad=8, vec_width=4, isa_path="mma_sync_tc")
    return GemmTileConfig(bm=128, bn=64, bk=32, lds_pad=8, vec_width=4, isa_path="mma_sync_tc")


def inspect_windows_gpu_env(device_id: int = 0) -> dict[str, Any]:
    """Strictly READ-ONLY inspection of Windows WDDM/HAGS/TDR, power scheme, and GPU runtime DLLs.

    Never modifies the Windows Registry, power plans, drivers, or environment variables.
    """
    dev_i = int(device_id)
    ce = _get_chrono_engine()
    if ce is not None:
        try:
            try:
                from chronologic_engine import win_env_tune as _wet
                src_name = "chronologic_engine"
            except Exception:
                from chrono_engine import win_env_tune as _wet
                src_name = "chrono_engine"

            insp = _wet.inspect_windows_gpu_env()
            out = insp.to_dict()
            out["directml_safety"] = check_wddm_directml_safety(device_id=dev_i)
            out["source"] = src_name
            return out
        except Exception:
            pass

    fields = ("HwSchMode", "TdrDelay", "TdrDdiDelay", "TdrLevel")
    gd: dict[str, int | None] = {k: None for k in fields}
    pwr: dict[str, str | None] = {"guid": None, "name": None, "raw": None}
    dll_names = (
        "amdhip64_6.dll",
        "amdhip64_7.dll",
        "vulkan-1.dll",
        "d3d12.dll",
        "nvcuda.dll",
        "DirectML.dll",
    )
    dlls: dict[str, bool] = {name: False for name in dll_names}
    gpu_prefs_cnt = 0
    dml = check_wddm_directml_safety(device_id=dev_i)
    warnings: list[str] = []

    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers",
                0,
                winreg.KEY_READ,
            ) as key:
                for name in fields:
                    try:
                        val, _ = winreg.QueryValueEx(key, name)
                        gd[name] = int(val)
                    except FileNotFoundError:
                        gd[name] = None
        except OSError:
            pass

        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\DirectX\UserGpuPreferences",
                0,
                winreg.KEY_READ,
            ) as key:
                _, num_values, _ = winreg.QueryInfoKey(key)
                gpu_prefs_cnt = int(num_values)
        except OSError:
            gpu_prefs_cnt = 0

        try:
            proc = subprocess.run(
                ["powercfg", "/getactivescheme"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            raw = (proc.stdout or "").strip()
            m = re.search(r"([0-9a-fA-F-]{36})\s*\(([^)]+)\)", raw)
            if m:
                pwr = {"guid": m.group(1), "name": m.group(2).strip(), "raw": raw}
            else:
                pwr = {"guid": None, "name": None, "raw": raw}
        except OSError as exc:
            pwr = {"guid": None, "name": None, "raw": str(exc)}

        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        sys32 = sys_root / "System32"
        dlls = {name: (sys32 / name).is_file() for name in dll_names}

        if gd.get("TdrLevel") == 0:
            warnings.append(
                "TdrLevel=0 disables WDDM TDR recovery completely; restore TdrLevel=3 (Recover) to avoid hard freezes."
            )
        if dlls.get("amdhip64_7.dll"):
            warnings.append(
                "amdhip64_7.dll detected in System32; Chrono strictly binds amdhip64_6.dll only (NEVER load amdhip64_7.dll)."
            )
        if not dlls.get("amdhip64_6.dll") and not dlls.get("nvcuda.dll") and dlls.get("vulkan-1.dll"):
            warnings.append(
                "Neither amdhip64_6.dll nor nvcuda.dll found; Vulkan hardware compute queue (vulkan-1.dll) is available."
            )
        if not dml.get("safe_for_rocm_dgpu", True):
            warnings.append(str(dml.get("recommendation", "")))
        scheme_name = (pwr.get("name") or "").lower()
        if "balanced" in scheme_name or "power saver" in scheme_name:
            warnings.append(
                f"Active power scheme is '{pwr.get('name')}'; High Performance reduces PCIe/GPU clock ramp latency."
            )

    return {
        "platform": sys.platform,
        "dry_run": True,
        "read_only_verified": True,
        "graphics_drivers": gd,
        "power_scheme": pwr,
        "runtime_dlls": dlls,
        "directml_safety": dml,
        "user_gpu_preferences_count": gpu_prefs_cnt,
        "warnings": warnings,
        "source": "builtin",
    }


def _decode_msgpack(buf: bytes, pos: int = 0) -> tuple[Any, int]:
    """Minimal zero-dependency MsgPack decoder for AMDGPU Code Object V3/V5 `.note` metadata."""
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
        n = b & 0x0F
        out: list[Any] = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            out.append(v)
        return out, pos
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        out_d: dict[Any, Any] = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out_d[k] = v
        return out_d, pos
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:
        n = buf[pos]
        return buf[pos + 1 : pos + 1 + n], pos + 1 + n
    if b == 0xC5:
        n = struct.unpack_from(">H", buf, pos)[0]
        return buf[pos + 2 : pos + 2 + n], pos + 2 + n
    if b == 0xC6:
        n = struct.unpack_from(">I", buf, pos)[0]
        return buf[pos + 4 : pos + 4 + n], pos + 4 + n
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
    if b == 0xD9:
        n = buf[pos]
        return buf[pos + 1 : pos + 1 + n].decode("utf-8", errors="replace"), pos + 1 + n
    if b == 0xDA:
        n = struct.unpack_from(">H", buf, pos)[0]
        return buf[pos + 2 : pos + 2 + n].decode("utf-8", errors="replace"), pos + 2 + n
    if b == 0xDB:
        n = struct.unpack_from(">I", buf, pos)[0]
        return buf[pos + 4 : pos + 4 + n].decode("utf-8", errors="replace"), pos + 4 + n
    if b == 0xDC:
        n = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDD:
        n = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDE:
        n = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out_d = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out_d[k] = v
        return out_d, pos
    if b == 0xDF:
        n = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out_d = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out_d[k] = v
        return out_d, pos
    raise ValueError(f"Unsupported msgpack tag 0x{b:02x} at {pos - 1}")


def _extract_amdgpu_metadata_notes(hsaco_bytes: bytes) -> list[dict[str, Any]]:
    """Extract all `NT_AMDGPU_METADATA` (type=32) MsgPack maps from a raw ELF or Clang Offload Bundle."""
    needle = b"AMDGPU\x00"
    notes: list[dict[str, Any]] = []
    idx = 0
    while True:
        p = hsaco_bytes.find(needle, idx)
        if p < 0:
            break
        if p >= 12:
            namesz, descsz, ntype = struct.unpack_from("<III", hsaco_bytes, p - 12)
            if namesz == 7 and ntype == 32 and descsz > 0 and p + 8 + descsz <= len(hsaco_bytes):
                desc = hsaco_bytes[p + 8 : p + 8 + descsz]
                try:
                    val, _ = _decode_msgpack(desc, 0)
                    if isinstance(val, dict) and "amdhsa.kernels" in val:
                        notes.append(val)
                except Exception:
                    pass
        idx = p + 1
    return notes


def audit_hsaco_file(path: str | Path) -> dict[str, Any]:
    """Static zero-GPU AMDGPU `.hsaco` register & scratch-spill auditor (pure Python MsgPack parser).

    Reads `NT_AMDGPU_METADATA` directly from raw AMDGPU ELFs or Clang Offload Bundles without
    touching any GPU or requiring `llvm-readobj`.
    """
    p = Path(path)
    raw = p.read_bytes()
    notes = _extract_amdgpu_metadata_notes(raw)
    if not notes:
        raise RuntimeError(f"No AMDGPU MsgPack metadata note found in HSACO: {p}")

    kernels: list[dict[str, Any]] = []
    for meta in notes:
        for k in meta.get("amdhsa.kernels", []):
            scratch = int(k.get(".private_segment_fixed_size", 0))
            vgpr = int(k.get(".vgpr_count", 0))
            sgpr = int(k.get(".sgpr_count", 0))
            lds = int(k.get(".group_segment_fixed_size", 0))
            kernels.append(
                {
                    "name": str(k.get(".name", "?")),
                    "vgpr": vgpr,
                    "sgpr": sgpr,
                    "lds_bytes": lds,
                    "scratch_bytes": scratch,
                    "spill_free": scratch == 0,
                }
            )
    spills = [k for k in kernels if not k["spill_free"]]
    return {
        "path": str(p),
        "filename": p.name,
        "size_bytes": len(raw),
        "kernel_count": len(kernels),
        "spill_count": len(spills),
        "total_spill_bytes": sum(int(k["scratch_bytes"]) for k in kernels),
        "max_vgpr": max((int(k["vgpr"]) for k in kernels), default=0),
        "max_sgpr": max((int(k["sgpr"]) for k in kernels), default=0),
        "max_lds_bytes": max((int(k["lds_bytes"]) for k in kernels), default=0),
        "spill_free": len(spills) == 0,
        "kernels": kernels,
    }


def diagnose_gpu_environment(
    preferred_backend: str = "auto",
    device_id: int = 0,
    *,
    hsaco_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run a comprehensive, strictly READ-ONLY multi-vendor GPU, WDDM, Vulkan & HSACO diagnostic."""
    prof = detect_gpu_profile(preferred_backend=preferred_backend, device_id=device_id)
    tun = query_arch_tuning(prof)
    pref = preferred_backend.strip().lower() if preferred_backend else "auto"
    ce_backend = "igpu" if pref in ("igpu", "amd_igpu") else pref
    ce_prof = probe_chrono_engine_profile(backend=ce_backend, device_id=device_id)
    wddm_safety = check_wddm_directml_safety(device_id=device_id)
    win_env = inspect_windows_gpu_env(device_id=device_id)
    vk = probe_vulkan_compute()
    gemm_path = gemm_autotune_cache_path()
    gemm_entries = load_gemm_autotune_cache(gemm_path)
    rec_tile = get_recommended_gemm_tile(prof.arch_name, 192, 384, 384, cache_path=gemm_path)
    cuda_ptx_target = prof.arch_name if prof.arch_name.lower().startswith("sm_") else "sm_120"
    cuda_ptx_fb = resolve_cuda_ptx_fallback_arch(cuda_ptx_target)

    target_hsaco_dir = (
        Path(hsaco_dir)
        if hsaco_dir is not None
        else Path(__file__).resolve().parent / "models" / "chrono_hsaco_cache"
    )
    hsaco_reports: list[dict[str, Any]] = []
    if target_hsaco_dir.is_dir():
        for hp in sorted(target_hsaco_dir.glob("*.hsaco")):
            try:
                rep = audit_hsaco_file(hp)
                hsaco_reports.append(
                    {
                        "filename": rep["filename"],
                        "kernel_count": rep["kernel_count"],
                        "spill_count": rep["spill_count"],
                        "total_spill_bytes": rep["total_spill_bytes"],
                        "max_vgpr": rep["max_vgpr"],
                        "max_sgpr": rep["max_sgpr"],
                        "max_lds_bytes": rep["max_lds_bytes"],
                        "spill_free": rep["spill_free"],
                    }
                )
            except Exception as exc:
                hsaco_reports.append({"filename": hp.name, "error": str(exc), "spill_free": False})

    return {
        "profile_summary": prof.summary(),
        "profile": {
            "vendor": prof.vendor,
            "backend": prof.backend,
            "device_name": prof.device_name,
            "arch_name": prof.arch_name,
            "arch_tag": prof.arch_tag,
            "device_id": prof.device_id,
            "secondary_igpu_id": prof.secondary_igpu_id,
            "secondary_igpu_name": prof.secondary_igpu_name,
            "num_multiprocessors": prof.num_multiprocessors,
            "wave_size": prof.wave_size,
            "clock_mhz": prof.clock_mhz,
            "vram_gb": round(prof.vram_gb, 2),
            "unified_memory": prof.unified_memory,
            "has_fp16_tc": prof.has_fp16_tc,
            "has_bf16_tc": prof.has_bf16_tc,
            "has_fp8_tc": prof.has_fp8_tc,
            "has_fast_fp64": prof.has_fast_fp64,
            "apple_gpu_family": prof.apple_gpu_family,
            "recommended_quality": prof.recommended_quality,
            "recommended_pose_provider": prof.recommended_pose_provider,
            "recommended_seg_provider": prof.recommended_seg_provider,
            "available_ort_providers": list(prof.available_ort_providers),
        },
        "arch_tuning": asdict(tun),
        "cpu": {
            "physical_cores": get_physical_cpu_count(),
            "simd": _detect_cpu_simd()[0],
        },
        "chrono_engine": {
            "available": is_chrono_engine_available(),
            "version": prof.chrono_engine_version,
            "dropin_shim_available": bool(
                is_chrono_engine_available()
                and hasattr(_get_chrono_engine(), "ChronoDropInShim")
                and getattr(_get_chrono_engine(), "default_shim_lib_path", lambda: Path(""))().exists()
            ),
            "native_profile": ce_prof,
        },
        "wddm_directml_safety": wddm_safety,
        "windows_env": win_env,
        "vulkan_compute": vk,
        "gemm_autotune": {
            "cache_path": str(gemm_path),
            "cached_entries": len(gemm_entries),
            "recommended_tile_192x384x384": asdict(rec_tile),
        },
        "cuda_ptx_fallback": {
            "query_arch": cuda_ptx_target,
            "resolved_arch": cuda_ptx_fb,
        },
        "hsaco_audit": {
            "cache_dir": str(target_hsaco_dir),
            "files_audited": len(hsaco_reports),
            "all_spill_free": all(bool(r.get("spill_free", False)) for r in hsaco_reports) if hsaco_reports else True,
            "files": hsaco_reports,
        },
    }


def _main_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kononect Multi-Vendor GPU Auto-Detection & Read-Only ChronoEngine Diagnostics"
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        default=False,
        help="Run strictly read-only WDDM/HAGS/TDR, Vulkan compute, ChronoEngine, GEMM cache & HSACO spill diagnostics.",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        help="Preferred backend ('auto', 'igpu', 'chrono_rocm', 'cuda', 'directml', 'cpu', etc.).",
    )
    parser.add_argument(
        "--device-id",
        type=int,
        default=0,
        help="Target GPU device index (default: 0; pass --backend igpu --device-id 1 for secondary APU iGPU).",
    )
    parser.add_argument(
        "--audit-hsaco",
        type=Path,
        default=None,
        help="Statically audit a specific AMDGPU .hsaco file for VGPR/SGPR/LDS and scratch register spills (0%% GPU).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    if args.audit_hsaco is not None:
        rep = audit_hsaco_file(args.audit_hsaco)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(
                f"[HSACO AUDIT] {rep['filename']}: {rep['kernel_count']} kernels, "
                f"{rep['spill_count']} spills ({rep['total_spill_bytes']} B), "
                f"max_vgpr={rep['max_vgpr']}, max_sgpr={rep['max_sgpr']}, max_lds={rep['max_lds_bytes']} B"
            )
            for k in rep["kernels"]:
                tag = "OK" if k["spill_free"] else "SPILL!"
                print(
                    f"  [{tag:6s}] {k['name']:36s} spill={k['scratch_bytes']:4d}B  "
                    f"vgpr={k['vgpr']:3d}  sgpr={k['sgpr']:3d}  lds={k['lds_bytes']:5d}B"
                )
        return 0 if rep["spill_free"] else 1

    if args.diagnose:
        diag = diagnose_gpu_environment(preferred_backend=args.backend, device_id=args.device_id)
        if args.json:
            print(json.dumps(diag, indent=2))
            return 0
        print(f"[Kononect GPU Diagnose] {diag['profile_summary']}")
        ce_info = diag["chrono_engine"]
        print(f"  ChronoEngine            : available={ce_info['available']} version={ce_info['version'] or 'none'}")
        if ce_info["native_profile"]:
            print(f"  ChronoEngine Native     : {ce_info['native_profile']['summary']}")
        wddm = diag["wddm_directml_safety"]
        print(
            f"  WDDM DirectML Guard     : dml_loaded={wddm['directml_loaded']} "
            f"safe_rocm={wddm['safe_for_rocm_dgpu']} ({wddm['source']})"
        )
        wenv = diag["windows_env"]
        print(
            f"  Windows WDDM Env        : read_only={wenv['read_only_verified']} "
            f"GraphicsDrivers={wenv['graphics_drivers']} Power={wenv['power_scheme'].get('name')}"
        )
        vk = diag["vulkan_compute"]
        print(
            f"  Vulkan Compute          : available={vk['available']} loader={vk['loader_loaded']} "
            f"devices={len(vk['devices'])} ({vk['source']})"
        )
        for d in vk["devices"]:
            print(
                f"    Vulkan [{d['device_index']}] {d['device_name']} ({d['device_type_name']}) "
                f"API={d['api_version_str']} qf={d['compute_queue_family']}x{d['compute_queue_count']} "
                f"ded_compute={d['has_dedicated_compute_queue']}"
            )
        ga = diag["gemm_autotune"]
        print(f"  GEMM Autotune Cache     : {ga['cache_path']} ({ga['cached_entries']} entries)")
        ha = diag["hsaco_audit"]
        print(
            f"  HSACO Spill Audit       : {ha['files_audited']} files, all_spill_free={ha['all_spill_free']}"
        )
        for w in wenv.get("warnings", []):
            print(f"  [WARN] {w}")
        return 0

    p = detect_gpu_profile(preferred_backend=args.backend, device_id=args.device_id)
    t = query_arch_tuning(p)
    if args.json:
        print(json.dumps({"summary": p.summary(), "arch_tuning": asdict(t)}, indent=2))
        return 0
    print(f"[Kononect GPU Auto-Detect] {p.summary()}")
    print(f"  Chrono Arch Tuning      : tag={t.arch_tag} is_igpu={t.is_igpu} max_batch={t.recommended_max_batch} yield={t.sync_yield_ms:.0f}ms")
    print(f"  Available ORT providers : {list(p.available_ort_providers)}")
    print(f"  Physical CPU cores      : {get_physical_cpu_count()} (SIMD={_detect_cpu_simd()[0]})")
    for a in p.adapters:
        kind = "iGPU" if a.is_integrated else "dGPU"
        print(f"  Adapter [{a.index}] ({kind:4s}, {a.vendor:6s}): {a.name} ({a.vram_gb:.1f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main_cli())
