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

import ctypes
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None  # type: ignore[assignment]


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
                    is_sw = bool(desc.Flags & 0x2) or (desc.VendorId == 0x1414)
                    if not is_sw:
                        vendor = VENDOR_IDS.get(desc.VendorId, f"0x{desc.VendorId:04x}")
                        name = desc.Description.strip()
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

        def _inspect_dev(di: int) -> dict[str, Any] | None:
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

            is_cdna = arch.startswith(("gfx908", "gfx90a", "gfx94", "gfx95"))
            is_rdna = arch.startswith(("gfx10", "gfx11", "gfx12"))
            is_rdna34 = arch.startswith(("gfx11", "gfx12"))
            cu_count = (mp_raw * 2) if (is_rdna and mp_raw > 0) else mp_raw
            wave = warp_live if warp_live in (32, 64) else (64 if (is_cdna or arch.startswith("gfx9")) else 32)
            has_fp16_tc = not arch.startswith(("gfx101", "gfx900", "gfx90c", "gfx8"))
            has_bf16_tc = is_rdna34 or arch.startswith(("gfx90a", "gfx94", "gfx95"))
            has_fp8_tc = arch.startswith(("gfx12", "gfx94", "gfx95"))
            chrono_ok = False
            try:
                from kinect_chrono_gpu import is_chrono_rocm_available
                chrono_ok = bool(is_chrono_rocm_available(di))
            except Exception:
                chrono_ok = False
            return {
                "device_id": di,
                "device_name": name or f"AMD {arch}",
                "arch_name": arch,
                "num_multiprocessors": cu_count,
                "clock_mhz": max(0, clk_khz // 1000),
                "l2_cache_bytes": l2_bytes,
                "integrated": is_igpu,
                "wave_size": wave,
                "total_vram_bytes": int(tot_b.value),
                "has_fp16_tc": has_fp16_tc,
                "has_bf16_tc": has_bf16_tc,
                "has_fp8_tc": has_fp8_tc,
                "chrono_hip_available": chrono_ok,
            }

        if prefer_igpu:
            for di in range(cnt.value):
                info = _inspect_dev(di)
                if info is not None and info["integrated"]:
                    return info
            return None

        if device_id < 0:
            # Chrono best-device scoring: prefer discrete / highest CU count
            best: dict[str, Any] | None = None
            best_score = -1
            for di in range(cnt.value):
                info = _inspect_dev(di)
                if info is None:
                    continue
                sc = int(info["num_multiprocessors"]) * 10 + (0 if info["integrated"] else 1000)
                if sc > best_score:
                    best_score = sc
                    best = info
            return best

        dev_idx = max(0, min(device_id, cnt.value - 1))
        return _inspect_dev(dev_idx)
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
    return {
        "device_name": brand,
        "arch_name": arch,
        "num_multiprocessors": gpu_cores,
        "total_vram_bytes": mem_bytes,
        "is_high_tier": is_high_tier,
        "has_bf16_tc": any(t in arch for t in ("M2", "M3", "M4", "M5", "M6")),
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
    """Attach Chrono microarchitectural `arch_tag` cleanly to a GpuProfile."""
    tun = query_arch_tuning(prof)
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
    )


def detect_gpu_profile(preferred_backend: str = "auto", device_id: int = 0) -> GpuProfile:
    """Auto-detect live GPU/iGPU silicon, secondary offload iGPU, and Chrono-tuned runtime parameters."""
    provs = _available_ort_providers()
    adapters = tuple(enumerate_dxgi_adapters())
    pref = preferred_backend.lower()

    primary_adp: AdapterInfo | None = None
    sec_igpu: AdapterInfo | None = None
    if adapters:
        discrete = [a for a in adapters if not a.is_integrated]
        integrated = [a for a in adapters if a.is_integrated]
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
            if amd_igpu["chrono_hip_available"]:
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

    # 1. NVIDIA CUDA / TensorRT / Chrono-CUDA (sm_75..sm_120+ Turing/Ampere/Ada/Hopper/Blackwell)
    if pref in ("auto", "tensorrt", "cuda", "chrono_cuda", "nvidia"):
        nv = _probe_nvidia_cuda(device_id)
        if nv is not None and (trt_ok or cuda_ok or dml_ok or nv.get("chrono_cuda_available")):
            if pref == "chrono_cuda" and nv.get("chrono_cuda_available"):
                backend = "chrono_cuda"
                pose_prov = "ChronoCUDAGraph"
            elif trt_ok and pref in ("auto", "tensorrt"):
                backend = "tensorrt"
                pose_prov = "TensorrtExecutionProvider"
            elif cuda_ok and pref in ("auto", "cuda", "tensorrt", "nvidia"):
                backend = "cuda"
                pose_prov = "CUDAExecutionProvider"
            elif nv.get("chrono_cuda_available") and pref in ("auto", "nvidia", "chrono_cuda"):
                backend = "chrono_cuda"
                pose_prov = "ChronoCUDAGraph"
            else:
                backend = "directml"
                pose_prov = "DmlExecutionProvider"
            vram_gb = nv["total_vram_bytes"] / float(1024 ** 3)
            rec_q = "mocap" if (nv["num_multiprocessors"] >= 36 and vram_gb >= 7.5) else "balanced"
            seg_prov = "DmlExecutionProvider" if (sec_id is not None and dml_ok) else (pose_prov if pose_prov != "ChronoCUDAGraph" else "CUDAExecutionProvider")
            return _finalize_profile(GpuProfile(
                vendor="nvidia",
                backend=backend,
                device_name=nv["device_name"],
                arch_name=nv["arch_name"],
                device_id=nv["device_id"],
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
            ))

    # 2. AMD ROCm / Chrono-HIP Graph / MIGraphX / DirectML (RDNA2/3/3.5/4, CDNA2/3/4, Ryzen APUs)
    if pref in ("auto", "chrono_rocm", "rocm", "migraphx", "hip", "amd"):
        amd = _probe_amd_hip(device_id)
        if amd is not None:
            vram = amd["total_vram_bytes"]
            if vram == 0 and primary_adp is not None and primary_adp.vendor == "amd":
                vram = primary_adp.dedicated_vram_bytes
            if amd["chrono_hip_available"] and pref in ("auto", "chrono_rocm", "hip", "amd"):
                backend = "chrono_rocm"
                pose_prov = "ChronoHIPGraph"
            elif migraphx_ok and pref in ("auto", "migraphx", "rocm", "amd"):
                backend = "migraphx"
                pose_prov = "MIGraphXExecutionProvider"
            elif rocm_ort_ok and pref in ("auto", "rocm", "amd"):
                backend = "rocm"
                pose_prov = "ROCMExecutionProvider"
            elif dml_ok:
                backend = "directml"
                pose_prov = "DmlExecutionProvider"
            else:
                backend = "cpu"
                pose_prov = "CPUExecutionProvider"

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
            return _finalize_profile(GpuProfile(
                vendor="amd",
                backend=backend,
                device_name=amd["device_name"],
                arch_name=amd["arch_name"],
                device_id=amd["device_id"],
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
            return [("DmlExecutionProvider", {"device_id": profile.secondary_igpu_id}), "CPUExecutionProvider"]

    # WDDM Safety Guard: when Chrono-HIP owns the primary AMD GPU and there is NO secondary iGPU,
    # NEVER place DirectML segmentation on the same GPU (prevents amdkmdag.sys WDDM contention/TDR!).
    if role == "seg" and profile.backend == "chrono_rocm" and profile.secondary_igpu_id is None and device_id_override is None:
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

    # 6. Windows DirectML fallback
    if "DmlExecutionProvider" in provs and profile.backend != "cpu":
        dml_dev = _resolve_dml_device_id(profile, device_id_override)
        chain.append(("DmlExecutionProvider", {"device_id": dml_dev}))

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
) -> tuple[Any, str]:
    """Create a zero-spin, hardware-tuned `ort.InferenceSession` and return `(session, active_provider_name)`.

    Includes automatic resilience against ORT 1.24 `SimplifiedLayerNormFusion` crashes on mixed-precision
    FP16 models and graceful fallback if a provider option key is unsupported on older ORT builds.
    """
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
    uses_dml = any(_provider_name(p) == "DmlExecutionProvider" for p in providers)
    is_ov_primary = primary_prov == "OpenVINOExecutionProvider"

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
        return so

    first_opt = (
        ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        if is_ov_primary
        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    mpath_s = str(model_path)
    # Preemptively avoid ORT 1.24 SimplifiedLayerNormFusion crash on mixed-precision FP16 graphs (keeps all other fusions!)
    is_fp16_name = "fp16" in Path(mpath_s).name.lower()
    attempts: list[tuple[Any, list[Any], list[str] | None, int]] = []
    if is_fp16_name:
        attempts.append((first_opt, providers, ["SimplifiedLayerNormFusion"], 3))
    attempts.append((first_opt, providers, None, 4))
    if not is_fp16_name:
        attempts.append((first_opt, providers, ["SimplifiedLayerNormFusion"], 3))
    attempts.append((ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, providers, None, 3))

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
    attempts.append((ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, ["CPUExecutionProvider"], None, 3))

    last_err: Exception | None = None
    sess = None
    for opt_lvl, prov_list, dis_opt, log_sev in attempts:
        try:
            so = _make_so(opt_lvl, log_sev=log_sev)
            if dis_opt is not None:
                sess = ort.InferenceSession(mpath_s, sess_options=so, providers=prov_list, disabled_optimizers=dis_opt)
            else:
                sess = ort.InferenceSession(mpath_s, sess_options=so, providers=prov_list)
            break
        except Exception as e:
            last_err = e
            continue

    if sess is None:
        raise last_err if last_err is not None else RuntimeError(f"Failed to initialize ORT session for {model_path}")

    active_list = sess.get_providers()
    active = active_list[0] if active_list else "CPUExecutionProvider"
    return sess, active


class AcceleratedORTSession:
    """Zero-reallocation persistent GPU IO-Binding wrapper over `ort.InferenceSession` (CUDA/TRT/ROCm/DML/OpenVINO/CoreML/CPU)."""

    def __init__(self, sess: Any, active_provider: str, device_id: int = 0) -> None:
        self.sess = sess
        self.active_provider = active_provider
        self.device_id = int(device_id)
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
        return self.sess.run(None, {self.in_name: x})

    def run(self, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        """General multi-input inference helper (uses persistent GPU IO-Binding when single-input)."""
        if len(feed) == 1 and self.in_name in feed:
            return self.run_single(feed[self.in_name])
        return self.sess.run(None, feed)


if __name__ == "__main__":
    p = detect_gpu_profile()
    t = query_arch_tuning(p)
    print(f"[Kononect GPU Auto-Detect] {p.summary()}")
    print(f"  Chrono Arch Tuning      : tag={t.arch_tag} is_igpu={t.is_igpu} max_batch={t.recommended_max_batch} yield={t.sync_yield_ms:.0f}ms")
    print(f"  Available ORT providers : {list(p.available_ort_providers)}")
    print(f"  Physical CPU cores      : {get_physical_cpu_count()} (SIMD={_detect_cpu_simd()[0]})")
    for a in p.adapters:
        kind = "iGPU" if a.is_integrated else "dGPU"
        print(f"  Adapter [{a.index}] ({kind:4s}, {a.vendor:6s}): {a.name} ({a.vram_gb:.1f} GB)")
