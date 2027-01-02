"""Kononect Cross-Platform Dependency Auto-Installer (100% Python stdlib, zero prerequisites).

Detects the host OS and physical PCI GPU silicon (filtering virtual/remote display adapters
such as Parsec, Virtual Desktop, and IddSampleDriver), resolves and installs all required
Kononect runtime dependencies, prevents conflicting `onnxruntime*` wheel collisions, installs
Fluent UI Studio/Recorder packages, optionally installs `phystools-chronologic-engine` and
verified v4.0 ONNX tracking models, and verifies every critical import & execution provider.

CLI usage:
    python install_deps.py                    # Auto-detect GPU, install core + ORT + Studio + ChronoLogic
    python install_deps.py --models balanced  # Also download SHA-256 verified v4.0 ONNX models
    python install_deps.py --headless         # Skip PySide6 / Fluent UI packages (CLI/headless servers)
    python install_deps.py --gpu cuda         # Force NVIDIA CUDA onnxruntime-gpu (falls back if DLLs missing)
    python install_deps.py --dev              # Include pytest & matplotlib
    python install_deps.py --dry-run          # Print resolved install plan without modifying environment
    python install_deps.py --check            # Verify environment health only (exit 0 if healthy)
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Dependency Definitions (import_name -> pip_spec)
# ---------------------------------------------------------------------------

CORE_DEPS: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy>=1.26.0"),
    ("cv2", "opencv-python>=4.9.0"),
    ("numba", "numba>=0.59.0"),
    ("onnx", "onnx>=1.16.0"),
    ("PIL", "Pillow>=10.0.0"),
    ("usb", "pyusb>=1.2.1"),
    ("libusb_package", "libusb-package>=1.0.26.1"),
    ("scipy", "scipy>=1.12.0"),
    ("tqdm", "tqdm>=4.66.0"),
)

STUDIO_DEPS: tuple[tuple[str, str], ...] = (
    ("PySide6", "PySide6>=6.6.0"),
    ("qfluentwidgets", "PySide6-Fluent-Widgets>=1.6.0"),
)

DEV_DEPS: tuple[tuple[str, str], ...] = (
    ("pytest", "pytest>=7.0"),
    ("matplotlib", "matplotlib>=3.8"),
)

CHRONO_WIN_WHEEL_URL = (
    "https://github.com/phystools/ChronoLogicEngine/releases/download/v0.2.1/"
    "chronologic_engine-0.2.1-py3-none-win_amd64.whl"
)
CHRONO_SRC_URL = "https://github.com/phystools/ChronoLogicEngine/archive/refs/heads/main.zip"

CHRONO_REQUIRED_DEPS: tuple[tuple[str, str], ...] = (
    ("chronologic_engine", f"chronologic-engine @ {CHRONO_SRC_URL}"),
)
CHRONO_OPTIONAL_DEPS = CHRONO_REQUIRED_DEPS  # Backwards-compat alias; Chrono deps are ALWAYS required on GPU hosts!

NVIDIA_CHRONO_NVRTC_DEP: tuple[str, str] = ("nvidia.cuda_nvrtc", "nvidia-cuda-nvrtc-cu12>=12.0")


def _chrono_engine_pip_spec(hw: HostHardwareProfile) -> str:
    """Return the precompiled native-binary wheel spec on Windows x64, or source archive on Linux/macOS."""
    if hw.os_name == "windows" and hw.arch in ("amd64", "x86_64"):
        return f"chronologic-engine @ {CHRONO_WIN_WHEEL_URL}"
    return f"chronologic-engine @ {CHRONO_SRC_URL}"


def _has_chrono_native_binaries() -> bool:
    """Return True if `chronologic_engine` is installed AND ships compiled native GPU libraries."""
    try:
        spec = importlib.util.find_spec("chrono_engine")
        if spec is None or not spec.submodule_search_locations:
            return False
        native_dir = Path(list(spec.submodule_search_locations)[0]) / "native"
        if not native_dir.is_dir():
            return False
        if os.name == "nt":
            return (native_dir / "chrono_dropin_shim.dll").is_file() and (native_dir / "chrono_engine_host.dll").is_file()
        if sys.platform == "darwin":
            return (native_dir / "libchrono_dropin_shim.dylib").is_file() and (native_dir / "libchrono_engine_host.dylib").is_file()
        return (native_dir / "libchrono_dropin_shim.so").is_file() and (native_dir / "libchrono_engine_host.so").is_file()
    except Exception:
        return False


def _version_tuple(text: str) -> tuple[int, ...]:
    """Return the leading numeric parts of a version (`0.2.0.post1` -> (0, 2, 0))."""
    m = re.match(r"\d+(?:\.\d+)*", text)
    return tuple(int(p) for p in m.group(0).split(".")) if m else ()


def _chrono_engine_is_outdated() -> bool:
    """Return True if the installed engine is older than the wheel in `CHRONO_WIN_WHEEL_URL`.

    Editable installs are a developer's own checkout and are never replaced. An engine without
    package metadata has no known version and is left alone.
    """
    wanted = re.search(r"chronologic_engine-(\d+(?:\.\d+)*)", CHRONO_WIN_WHEEL_URL)
    try:
        dist = importlib.metadata.distribution("chronologic-engine")
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return False
    have = _version_tuple(dist.version)
    if wanted is None or not have or origin.get("dir_info", {}).get("editable"):
        return False
    return have < _version_tuple(wanted.group(1))


def _oldest_cuda_arch() -> str | None:
    """Return the lowest architecture among the NVIDIA cards (`sm_61`), or None if the driver gives no answer."""
    try:
        cu = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        count, dev, major, minor = (ctypes.c_int(0) for _ in range(4))
        if cu.cuInit(0) != 0 or cu.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return None
        found: list[int] = []
        for i in range(count.value):
            if (
                cu.cuDeviceGet(ctypes.byref(dev), i) == 0
                and cu.cuDeviceGetAttribute(ctypes.byref(major), 75, dev) == 0
                and cu.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev) == 0
            ):
                found.append(major.value * 10 + minor.value)
        return f"sm_{min(found)}" if found else None
    except OSError:
        return None


ALL_ORT_DISTS: tuple[str, ...] = (
    "onnxruntime",
    "onnxruntime-directml",
    "onnxruntime-gpu",
    "onnxruntime-openvino",
    "onnxruntime-rocm",
)

_VIRTUAL_GPU_RE = re.compile(
    r"(parsec|virtual|indirect|basic display|basic render|iddsample|spacedesk|citrix|"
    r"luminon|sunshine|displaylink|teamviewer|anydesk|meta virtual|oculus|hyper-v|"
    r"vmware|qxl|rdp|mirror|remote display)",
    re.IGNORECASE,
)
_PCI_GPU_RE = re.compile(r"^PCI\\VEN_(10DE|1002|8086|5143)", re.IGNORECASE)
_SW_PNP_RE = re.compile(r"^(ROOT|SWD)\\", re.IGNORECASE)


@dataclass(frozen=True)
class HostHardwareProfile:
    """Detected OS, CPU arch, physical GPU vendor, and runtime hints (stdlib-only probe)."""

    os_name: str  # "windows" | "linux" | "darwin"
    arch: str
    gpu_vendor: str  # "nvidia" | "amd" | "intel" | "apple" | "cpu"
    gpu_names: tuple[str, ...] = ()
    has_cuda12_runtime: bool = False
    has_rocm_runtime: bool = False
    has_vcredist: bool = True
    ignored_virtual_gpus: int = 0


@dataclass(frozen=True)
class InstallPlan:
    """Concrete, deterministic dependency installation plan produced by `plan_dependencies`."""

    hardware: HostHardwareProfile
    ort_package: str
    ort_fallback: str | None
    conflicting_ort_packages: tuple[str, ...]
    required_packages: tuple[str, ...]
    optional_packages: tuple[str, ...]
    editable_install: bool
    models_preset: str | None
    install_vcredist: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _run_quick_capture(cmd: Sequence[str], timeout: float = 8.0) -> str:
    try:
        res = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode == 0:
            return (res.stdout or "").strip()
    except Exception:
        pass
    return ""


def _check_windows_vcredist() -> bool:
    if os.name != "nt":
        return True
    for dll_name in ("vcruntime140_1.dll", "vcruntime140.dll"):
        try:
            ctypes.WinDLL(dll_name)
            return True
        except OSError:
            continue
    return False


def _has_windows_cuda12_dlls() -> bool:
    """Check whether CUDA 12 runtime + cuDNN 9 DLLs are already loadable for `onnxruntime-gpu`."""
    if os.name != "nt":
        return False
    needed = ("nvcuda.dll", "cudart64_12.dll", "cublas64_12.dll", "cudnn64_9.dll")
    for dll in needed:
        try:
            ctypes.WinDLL(dll)
        except OSError:
            return False
    return True


def _probe_windows_gpus() -> tuple[tuple[str, ...], str, int]:
    """Enumerate physical PCI GPUs on Windows via CIM, strictly filtering virtual display adapters."""
    ps_script = (
        "Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | "
        "ForEach-Object { ($_.Name -replace '\\|',' ') + '|' + ($_.PNPDeviceID -replace '\\|',' ') + '|' + ($_.AdapterCompatibility -replace '\\|',' ') }"
    )
    raw = _run_quick_capture(["powershell.exe", "-NoProfile", "-Command", ps_script], timeout=10.0)
    if not raw:
        return (), "cpu", 0

    real: list[tuple[str, str]] = []
    total = 0
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2 or not parts[0]:
            continue
        total += 1
        name, pnp = parts[0], parts[1]
        compat = parts[2] if len(parts) >= 3 else ""
        if _SW_PNP_RE.match(pnp):
            continue
        if _VIRTUAL_GPU_RE.search(name):
            continue
        if compat and _VIRTUAL_GPU_RE.search(compat) and not _PCI_GPU_RE.match(pnp):
            continue
        real.append((name, pnp))

    pci = [item for item in real if _PCI_GPU_RE.match(item[1])]
    picked = pci if pci else real
    ignored = max(0, total - len(real))

    has_nv = any("VEN_10DE" in pnp.upper() or "NVIDIA" in n.upper() for n, pnp in picked)
    has_amd = any("VEN_1002" in pnp.upper() or "AMD" in n.upper() or "RADEON" in n.upper() for n, pnp in picked)
    has_intel = any("VEN_8086" in pnp.upper() or "INTEL" in n.upper() for n, pnp in picked)

    if has_nv:
        vendor = "nvidia"
    elif has_amd:
        vendor = "amd"
    elif has_intel:
        vendor = "intel"
    else:
        vendor = "cpu"

    names = tuple(dict.fromkeys(n for n, _ in picked))
    return names, vendor, ignored


def detect_host_hardware(
    *,
    os_override: str | None = None,
    gpu_vendor_override: str | None = None,
    has_cuda12_override: bool | None = None,
    has_rocm_override: bool | None = None,
    has_vcredist_override: bool | None = None,
) -> HostHardwareProfile:
    """Probe OS, architecture, physical GPU vendor, and runtime prerequisites without 3rd-party packages."""
    sys_name = (os_override or platform.system()).strip().lower()
    if sys_name.startswith("win"):
        os_name = "windows"
    elif sys_name.startswith("darwin") or sys_name == "macos":
        os_name = "darwin"
    else:
        os_name = "linux"

    arch = platform.machine().lower() or "x86_64"
    gpu_names: tuple[str, ...] = ()
    vendor = "cpu"
    ignored = 0
    has_cuda12 = False
    has_rocm = False
    has_vcredist = True

    if os_name == "windows":
        has_vcredist = _check_windows_vcredist() if has_vcredist_override is None else bool(has_vcredist_override)
        if gpu_vendor_override is None:
            gpu_names, vendor, ignored = _probe_windows_gpus()
        else:
            vendor = gpu_vendor_override.strip().lower()
        if has_cuda12_override is not None:
            has_cuda12 = bool(has_cuda12_override)
        elif vendor == "nvidia":
            has_cuda12 = _has_windows_cuda12_dlls()
        if has_rocm_override is not None:
            has_rocm = bool(has_rocm_override)
        elif vendor == "amd":
            for hip_dll in ("amdhip64_6.dll", "amdhip64.dll"):
                try:
                    ctypes.WinDLL(hip_dll)
                    has_rocm = True
                    break
                except OSError:
                    continue
    elif os_name == "darwin":
        vendor = gpu_vendor_override.strip().lower() if gpu_vendor_override else ("apple" if "arm" in arch or "aarch64" in arch else "cpu")
        gpu_names = ("Apple Silicon (CoreML)",) if vendor == "apple" else ("macOS CPU",)
    else:
        if gpu_vendor_override is not None:
            vendor = gpu_vendor_override.strip().lower()
        else:
            nv_out = _run_quick_capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], timeout=4.0)
            if nv_out:
                vendor = "nvidia"
                gpu_names = tuple(ln.strip() for ln in nv_out.splitlines() if ln.strip())
            elif Path("/dev/kfd").exists():
                vendor = "amd"
                gpu_names = ("AMD ROCm GPU",)
                has_rocm = True
            elif Path("/dev/dri/renderD128").exists():
                lspci = _run_quick_capture(["lspci"], timeout=4.0)
                if re.search(r"Intel.*(Arc|Graphics|UHD|Iris)", lspci, re.IGNORECASE):
                    vendor = "intel"
                    gpu_names = ("Intel GPU",)
        if has_cuda12_override is not None:
            has_cuda12 = bool(has_cuda12_override)
        elif vendor == "nvidia":
            has_cuda12 = bool(shutil.which("nvidia-smi") or Path("/dev/nvidia0").exists())
        if has_rocm_override is not None:
            has_rocm = bool(has_rocm_override)
        elif vendor == "amd":
            has_rocm = Path("/dev/kfd").exists()

    return HostHardwareProfile(
        os_name=os_name,
        arch=arch,
        gpu_vendor=vendor,
        gpu_names=gpu_names,
        has_cuda12_runtime=has_cuda12,
        has_rocm_runtime=has_rocm,
        has_vcredist=has_vcredist,
        ignored_virtual_gpus=ignored,
    )


def get_installed_ort_distributions() -> tuple[str, ...]:
    """Return currently installed `onnxruntime*` distribution names in this Python environment."""
    found: list[str] = []
    for dist in ALL_ORT_DISTS:
        try:
            importlib.metadata.distribution(dist)
            found.append(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return tuple(found)


def select_ort_package(
    hw: HostHardwareProfile,
    gpu_preference: str = "auto",
) -> tuple[str, str | None, tuple[str, ...]]:
    """Select the optimal ONNX Runtime wheel + safe fallback + human-readable notes."""
    pref = gpu_preference.strip().lower()
    notes: list[str] = []

    if pref == "cpu":
        return "onnxruntime>=1.19.0", None, ("Forced CPU ONNX Runtime.",)
    if pref == "directml":
        if hw.os_name == "windows":
            return "onnxruntime-directml>=1.19.0", "onnxruntime>=1.19.0", ("Selected Windows DirectML ONNX Runtime.",)
        return "onnxruntime>=1.19.0", None, ("DirectML is Windows-only; falling back to onnxruntime.",)
    if pref == "cuda":
        fb = "onnxruntime-directml>=1.19.0" if hw.os_name == "windows" else "onnxruntime>=1.19.0"
        return "onnxruntime-gpu>=1.19.0", fb, ("Selected NVIDIA CUDA/TensorRT onnxruntime-gpu.",)
    if pref == "openvino":
        fb = "onnxruntime-directml>=1.19.0" if hw.os_name == "windows" else "onnxruntime>=1.19.0"
        return "onnxruntime-openvino>=1.19.0", fb, ("Selected Intel OpenVINO ONNX Runtime.",)
    if pref == "coreml":
        return "onnxruntime>=1.19.0", None, ("Selected macOS CoreML ONNX Runtime.",)

    # Auto-selection by OS + physical GPU vendor
    if hw.os_name == "windows":
        if hw.gpu_vendor == "nvidia":
            if hw.has_cuda12_runtime:
                notes.append(
                    "NVIDIA GPU + CUDA 12/cuDNN 9 detected -> defaults to native Chrono-CUDA kernels + onnxruntime-gpu "
                    "(DirectML strictly last-resort fallback)."
                )
                return "onnxruntime-gpu>=1.19.0", "onnxruntime-directml>=1.19.0", tuple(notes)
            notes.append(
                "NVIDIA GPU detected -> auto-installing nvidia-cuda-nvrtc-cu12 for default zero-overhead Chrono-CUDA "
                "kernels (DirectML wheel installed strictly for secondary-iGPU offload / last-resort fallback)."
            )
            return "onnxruntime-directml>=1.19.0", "onnxruntime>=1.19.0", tuple(notes)
        if hw.gpu_vendor == "amd":
            notes.append(
                "AMD GPU detected on Windows -> defaults to native Chrono-ROCm HIP kernels "
                "(DirectML wheel installed strictly for secondary-iGPU offload / last-resort fallback)."
            )
            return "onnxruntime-directml>=1.19.0", "onnxruntime>=1.19.0", tuple(notes)
        if hw.gpu_vendor == "intel":
            notes.append("Intel GPU detected on Windows -> selecting onnxruntime-directml (pass `--gpu openvino` for OpenVINO).")
            return "onnxruntime-directml>=1.19.0", "onnxruntime>=1.19.0", tuple(notes)
        notes.append("No discrete/integrated GPU detected -> selecting CPU onnxruntime.")
        return "onnxruntime>=1.19.0", None, tuple(notes)

    if hw.os_name == "darwin":
        notes.append("macOS detected -> selecting onnxruntime with built-in CoreML Execution Provider.")
        return "onnxruntime>=1.19.0", None, tuple(notes)

    # Linux
    if hw.gpu_vendor == "nvidia":
        notes.append("NVIDIA GPU detected on Linux -> selecting onnxruntime-gpu (CPU fallback).")
        return "onnxruntime-gpu>=1.19.0", "onnxruntime>=1.19.0", tuple(notes)
    if hw.gpu_vendor == "intel":
        notes.append("Intel GPU detected on Linux -> selecting onnxruntime-openvino (CPU fallback).")
        return "onnxruntime-openvino>=1.19.0", "onnxruntime>=1.19.0", tuple(notes)
    notes.append("Linux host -> selecting onnxruntime.")
    return "onnxruntime>=1.19.0", None, tuple(notes)


def _dist_name_from_spec(spec: str) -> str:
    return re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0].strip().lower()


def find_missing_modules(groups: Iterable[str] = ("core", "ort")) -> tuple[str, ...]:
    """Fast O(1) `find_spec` scan returning missing top-level module names for requested groups."""
    missing: list[str] = []
    grp_set = {g.strip().lower() for g in groups}
    checks: list[str] = []
    if "core" in grp_set:
        checks.extend(mod for mod, _ in CORE_DEPS)
    if "ort" in grp_set:
        checks.append("onnxruntime")
    if "studio" in grp_set:
        checks.extend(mod for mod, _ in STUDIO_DEPS)
    if "dev" in grp_set:
        checks.extend(mod for mod, _ in DEV_DEPS)

    for mod in dict.fromkeys(checks):
        try:
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        except Exception:
            missing.append(mod)
    return tuple(missing)


def plan_dependencies(
    *,
    hw: HostHardwareProfile | None = None,
    gpu: str = "auto",
    include_studio: bool = True,
    include_chrono: bool = True,
    include_dev: bool = False,
    include_train: bool = False,
    editable: bool = True,
    models_preset: str | None = None,
    installed_ort_dists: Sequence[str] | None = None,
) -> InstallPlan:
    """Build a complete, conflict-free dependency installation plan."""
    profile = hw if hw is not None else detect_host_hardware()
    ort_pkg, ort_fb, notes_list = select_ort_package(profile, gpu_preference=gpu)
    notes = list(notes_list)

    target_ort_dist = _dist_name_from_spec(ort_pkg)
    cur_orts = tuple(installed_ort_dists) if installed_ort_dists is not None else get_installed_ort_distributions()
    conflicts = tuple(d for d in cur_orts if d.lower() != target_ort_dist)
    if conflicts:
        notes.append(f"Will uninstall conflicting ONNX Runtime package(s) first: {', '.join(conflicts)}.")

    req: list[str] = [spec for _, spec in CORE_DEPS]
    req.append(ort_pkg)
    if include_studio:
        req.extend(spec for _, spec in STUDIO_DEPS)
    if include_dev:
        req.extend(spec for _, spec in DEV_DEPS)
    if include_train:
        req.append("torch>=2.3.0")

    # Ultrafast native GPU acceleration dependencies are REQUIRED (NEVER optional!) on NVIDIA & AMD hosts:
    if include_chrono and gpu.strip().lower() != "cpu":
        if profile.gpu_vendor == "nvidia" and profile.os_name in ("windows", "linux"):
            req.append(NVIDIA_CHRONO_NVRTC_DEP[1])
            notes.append(
                "Required ultrafast accelerator: nvidia-cuda-nvrtc-cu12 (native Chrono-CUDA kernel JIT)."
            )
        if profile.gpu_vendor in ("amd", "nvidia"):
            ce_spec = _chrono_engine_pip_spec(profile)
            req.append(ce_spec)
            notes.append(
                "Required ultrafast accelerator: chronologic-engine (precompiled ChronoBLAS/ChronoMLOps native GPU binaries)."
            )

    opt: list[str] = []

    need_vcredist = (profile.os_name == "windows") and (not profile.has_vcredist)
    if need_vcredist:
        notes.append("Windows VC++ 2015-2022 Redistributable (vcruntime140_1.dll) missing -> will auto-install via winget.")

    return InstallPlan(
        hardware=profile,
        ort_package=ort_pkg,
        ort_fallback=ort_fb,
        conflicting_ort_packages=conflicts,
        required_packages=tuple(req),
        optional_packages=tuple(opt),
        editable_install=bool(editable),
        models_preset=models_preset,
        install_vcredist=need_vcredist,
        notes=tuple(notes),
    )


def _run_pip(python_exe: str, pip_args: Sequence[str], *, check: bool = True) -> int:
    cmd = [python_exe, "-m", "pip", *pip_args]
    res = subprocess.run(cmd, check=False)
    if check and res.returncode != 0:
        raise RuntimeError(f"pip command failed (exit {res.returncode}): {' '.join(cmd)}")
    return int(res.returncode)


def _verify_ort_in_subprocess(python_exe: str) -> tuple[bool, list[str]]:
    """Verify `onnxruntime` loads cleanly in a fresh subprocess and list active execution providers."""
    code = "import json, onnxruntime as ort; print(json.dumps(list(ort.get_available_providers())))"
    try:
        res = subprocess.run([python_exe, "-c", code], capture_output=True, text=True, timeout=20, check=False)
        if res.returncode != 0:
            return False, []
        import json

        provs = json.loads((res.stdout or "[]").strip().splitlines()[-1])
        return True, [str(p) for p in provs]
    except Exception:
        return False, []


def _try_install_windows_vcredist() -> bool:
    if os.name != "nt" or not shutil.which("winget"):
        return False
    print("[*] Installing Microsoft Visual C++ 2015-2022 Redistributable (x64) via winget...", flush=True)
    res = subprocess.run(
        [
            "winget",
            "install",
            "-e",
            "--id",
            "Microsoft.VCRedist.2015+.x64",
            "--accept-source-agreements",
            "--accept-package-agreements",
            "--silent",
        ],
        check=False,
    )
    return res.returncode == 0


def execute_install_plan(
    plan: InstallPlan,
    *,
    python_exe: str | None = None,
    repo_root: Path | None = None,
    install_system_prereqs: bool = True,
    upgrade: bool = False,
    quiet: bool = False,
) -> int:
    """Execute an `InstallPlan` end-to-end with automatic ORT self-healing & post-install verification."""
    py = python_exe or sys.executable
    root = repo_root or _repo_root()
    q_flags = ["--quiet"] if quiet else []
    up_flags = ["--upgrade"] if upgrade else []

    print("========================================================================", flush=True)
    print("  KONONECT AUTO-INSTALLER — Hardware-Aware Dependency Setup", flush=True)
    print(f"  OS: {plan.hardware.os_name} ({plan.hardware.arch}) | GPU: {plan.hardware.gpu_vendor.upper()} "
          f"({', '.join(plan.hardware.gpu_names) or 'CPU'})", flush=True)
    print(f"  ONNX Runtime: {plan.ort_package}", flush=True)
    print("========================================================================", flush=True)
    for note in plan.notes:
        print(f"  [*] {note}", flush=True)

    # 1. Optional Windows VC++ Redistributable check
    if install_system_prereqs and plan.install_vcredist:
        if not _try_install_windows_vcredist():
            print("  [!] Could not auto-install VC++ Redistributable via winget; install from https://aka.ms/vs/17/release/vc_redist.x64.exe if DLL errors occur.", flush=True)

    # 2. Upgrade pip/wheel cleanly (best-effort)
    _run_pip(py, ["install", "--upgrade", "pip", *q_flags], check=False)

    # 3. Uninstall conflicting ONNX Runtime wheels so site-packages/onnxruntime is never corrupted
    if plan.conflicting_ort_packages:
        print(f"[*] Removing conflicting ONNX Runtime package(s): {', '.join(plan.conflicting_ort_packages)}", flush=True)
        _run_pip(py, ["uninstall", "-y", *plan.conflicting_ort_packages], check=False)

    # 4. Install core + required ultrafast GPU accelerators + Studio + dev packages
    #    (excluding ORT so ORT can self-heal independently; precompiled chronologic-engine wheel installs with --force-reinstall if native DLLs are missing!)
    non_ort_pkgs = [p for p in plan.required_packages if p != plan.ort_package]
    chrono_pkgs = [p for p in non_ort_pkgs if p.startswith("chronologic-engine")]
    std_pkgs = [p for p in non_ort_pkgs if not p.startswith("chronologic-engine")]
    if std_pkgs:
        print(f"[*] Installing {len(std_pkgs)} required core/accelerator/UI packages...", flush=True)
        _run_pip(py, ["install", *up_flags, *q_flags, *std_pkgs], check=True)
    for cp in chrono_pkgs:
        print(f"[*] Installing REQUIRED ultrafast GPU accelerator: {cp}", flush=True)
        extra_force = ["--force-reinstall", "--no-deps"] if cp.endswith(".whl") else []
        rc_ce = _run_pip(py, ["install", *extra_force, *up_flags, *q_flags, cp], check=False)
        if rc_ce != 0 and cp.endswith(".whl"):
            # Fallback to source archive + build ONLY if prebuilt release wheel URL is unreachable
            print(f"  [!] Prebuilt ChronoLogicEngine wheel failed (exit {rc_ce}); falling back to source install...", flush=True)
            _run_pip(py, ["install", *up_flags, *q_flags, f"chronologic-engine @ {CHRONO_SRC_URL}"], check=True)
        elif rc_ce != 0:
            raise RuntimeError(f"Required ultrafast accelerator failed to install (exit {rc_ce}): {cp}")
        print(f"  [+] Installed required accelerator: chronologic-engine", flush=True)

    # 5. Install chosen ONNX Runtime package + live provider self-test + automatic fallback
    print(f"[*] Installing GPU/CPU inference runtime: {plan.ort_package}", flush=True)
    rc_ort = _run_pip(py, ["install", *up_flags, *q_flags, plan.ort_package], check=False)
    ort_ok, provs = (_verify_ort_in_subprocess(py) if rc_ort == 0 else (False, []))
    want_cuda = _dist_name_from_spec(plan.ort_package) == "onnxruntime-gpu"
    cuda_missing_ep = want_cuda and ("CUDAExecutionProvider" not in provs)

    if (not ort_ok or cuda_missing_ep) and plan.ort_fallback:
        reason = "install/load failed" if not ort_ok else "CUDAExecutionProvider unavailable (missing CUDA/cuDNN DLLs)"
        print(f"  [!] {plan.ort_package} {reason} -> auto-falling back to {plan.ort_fallback}...", flush=True)
        _run_pip(py, ["uninstall", "-y", _dist_name_from_spec(plan.ort_package)], check=False)
        _run_pip(py, ["install", *up_flags, *q_flags, plan.ort_fallback], check=True)
        ort_ok, provs = _verify_ort_in_subprocess(py)

    if not ort_ok:
        raise RuntimeError("ONNX Runtime failed to load after installation.")
    print(f"  [+] ONNX Runtime verified — providers: {', '.join(provs)}", flush=True)

    # 6. Any extra optional packages (if configured)
    for opt_pkg in plan.optional_packages:
        print(f"[*] Checking optional package: {opt_pkg}", flush=True)
        res_opt = subprocess.run(
            [py, "-m", "pip", "install", *up_flags, "--quiet", opt_pkg],
            capture_output=True,
            text=True,
            check=False,
        )
        if res_opt.returncode == 0:
            print(f"  [+] Installed optional package: {opt_pkg}", flush=True)
        else:
            err_tail = (res_opt.stderr or res_opt.stdout or "").strip().splitlines()[-1:] or ["unknown error"]
            print(f"  [!] Optional package {opt_pkg} skipped: {err_tail[0]}", flush=True)

    # 7. Editable install of Kononect package + CLI entrypoints
    if plan.editable_install and (root / "pyproject.toml").is_file():
        print("[*] Registering Kononect package & CLI commands (pip install -e . --no-deps)...", flush=True)
        _run_pip(py, ["install", "-e", str(root), "--no-deps", "--quiet"], check=True)

    # 8. Optional verified v4.0 ONNX model download
    if plan.models_preset and plan.models_preset.lower() != "none":
        dl_script = root / "download_models.py"
        if dl_script.is_file():
            print(f"[*] Downloading verified v4.0 ONNX tracking models (preset: {plan.models_preset})...", flush=True)
            rc_dl = subprocess.run(
                [py, str(dl_script), "--preset", plan.models_preset, "--models-dir", str(root / "models")],
                check=False,
            ).returncode
            if rc_dl != 0:
                print(
                    f"  [!] Model download exited with code {rc_dl}. Re-run later: "
                    f"{py} download_models.py --preset {plan.models_preset}",
                    flush=True,
                )

    importlib.invalidate_caches()
    print("[+] Kononect dependency installation complete!", flush=True)
    return 0


def _ensure_nvidia_chrono_nvrtc() -> None:
    """Fast (<1 ms) check on NVIDIA hosts: ensure `nvrtc` is available so default Chrono-CUDA kernels run without DirectML."""
    if os.environ.get("KONONECT_NO_AUTOINSTALL", "").strip() in ("1", "true", "yes"):
        return
    has_nv = False
    if os.name == "nt":
        try:
            ctypes.CDLL("nvcuda.dll")
            has_nv = True
        except OSError:
            has_nv = False
    elif sys.platform.startswith("linux"):
        has_nv = Path("/dev/nvidia0").exists()
    if not has_nv:
        return
    needs_nvrtc12 = False
    try:
        from kinect_chrono_gpu import _discover_nvrtc_candidates
        from kononect.cuda_rtc import cuda_cc, has_nvrtc_for
        found = [c for c in _discover_nvrtc_candidates() if Path(c).is_file()]
        if has_nvrtc_for(found, "sm_61"):
            return  # a 12.x serves every card
        # CUDA 13 dropped Maxwell, Pascal and Volta, so for those cards an NVRTC 13 alone does not count.
        arch = _oldest_cuda_arch()
        needs_nvrtc12 = arch is not None and cuda_cc(arch) < 75
        if found and not needs_nvrtc12:
            return
    except Exception:
        pass
    try:
        if not needs_nvrtc12 and importlib.util.find_spec("nvidia.cuda_nvrtc") is not None:
            return
    except Exception:
        pass
    # Already have a system CUDA toolkit NVRTC?
    if os.name == "nt":
        for dll in (() if needs_nvrtc12 else ("nvrtc64_130_0.dll",)) + ("nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc.dll"):
            try:
                ctypes.CDLL(dll)
                return
            except OSError:
                continue
    else:
        for so in (("libnvrtc.so.12",) if needs_nvrtc12 else ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so")):
            try:
                ctypes.CDLL(so)
                return
            except OSError:
                continue
    print("[*] NVIDIA GPU detected without a matching NVRTC -> auto-installing nvidia-cuda-nvrtc-cu12 for default Chrono-CUDA kernels...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", NVIDIA_CHRONO_NVRTC_DEP[1]],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


def _ensure_chrono_accelerators_ready() -> None:
    """Fast (<2 ms) check on NVIDIA/AMD hosts: ensure required Chrono-CUDA NVRTC & precompiled ChronoLogicEngine DLLs exist."""
    if os.environ.get("KONONECT_NO_AUTOINSTALL", "").strip() in ("1", "true", "yes"):
        return
    _ensure_nvidia_chrono_nvrtc()
    # Ensure chronologic-engine with compiled native GPU binaries is present on Windows AMD/NVIDIA hosts!
    has_gpu_driver = False
    if os.name == "nt":
        for drv in ("nvcuda.dll", "amdhip64_6.dll", "amdhip64.dll"):
            try:
                ctypes.CDLL(drv)
                has_gpu_driver = True
                break
            except OSError:
                continue
    elif sys.platform.startswith("linux"):
        has_gpu_driver = Path("/dev/nvidia0").exists() or Path("/dev/kfd").exists()
    if not has_gpu_driver:
        return
    installed = _has_chrono_native_binaries()
    if installed and not _chrono_engine_is_outdated():
        return
    hw = detect_host_hardware()
    ce_spec = _chrono_engine_pip_spec(hw)
    if installed and not ce_spec.endswith(".whl"):
        return  # the version above is that of the Windows wheel; source installs have no such target
    reason = "an outdated ChronoLogicEngine" if installed else "no precompiled ChronoLogicEngine binaries"
    print(f"[*] GPU detected with {reason} -> installing {ce_spec}...", flush=True)
    extra = ["--force-reinstall", "--no-deps"] if ce_spec.endswith(".whl") else []
    if installed:
        extra += ["--retries", "1", "--timeout", "10"]  # the old version still works, so do not hold up an offline start
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", *extra, "--quiet", ce_spec],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if res.returncode != 0:
        err_msg = (res.stderr or res.stdout or "").strip()
        print(f"[!] [Kononect] Failed to auto-install required ChronoLogicEngine binaries: {err_msg[:300]}", file=sys.stderr, flush=True)


def ensure_dependencies(
    groups: Sequence[str] = ("core", "ort"),
    *,
    auto_install: bool = True,
    gpu: str = "auto",
    models_preset: str | None = None,
) -> bool:
    """Fast O(1) runtime guard: if any required dependency is missing, auto-installs it cleanly.

    Returns True when all required modules are available. No-op inside frozen PyInstaller `.exe`
    binaries or when `KONONECT_NO_AUTOINSTALL=1` is set.
    """
    if getattr(sys, "frozen", False):
        return True
    grp_set = {g.strip().lower() for g in groups}
    missing = find_missing_modules(groups)
    if not missing:
        if auto_install and ("ort" in grp_set):
            try:
                _ensure_chrono_accelerators_ready()
            except Exception:
                pass
        return True
    if (not auto_install) or os.environ.get("KONONECT_NO_AUTOINSTALL", "").strip() in ("1", "true", "yes"):
        return False

    print(f"[*] Kononect detected missing dependencies ({', '.join(missing)}) -> auto-installing...", flush=True)
    plan = plan_dependencies(
        gpu=gpu,
        include_studio=("studio" in grp_set),
        include_chrono=("ort" in grp_set),
        include_dev=("dev" in grp_set),
        editable=False,
        models_preset=models_preset,
    )
    execute_install_plan(plan, install_system_prereqs=False, quiet=False)
    return len(find_missing_modules(groups)) == 0


def verify_environment(groups: Sequence[str] = ("core", "ort")) -> int:
    """Verify required imports and print detected GPU + ONNX Runtime providers."""
    missing = find_missing_modules(groups)
    if missing:
        print(f"[!] Missing dependencies: {', '.join(missing)}", flush=True)
        print("    Run: python install_deps.py", flush=True)
        return 1
    ok_ort, provs = _verify_ort_in_subprocess(sys.executable)
    if not ok_ort:
        print("[!] onnxruntime is installed but failed to load (check VC++ Redistributable or CUDA DLLs).", flush=True)
        return 1
    hw = detect_host_hardware()
    print(f"[OK] OS={hw.os_name} ({hw.arch}) | GPU={hw.gpu_vendor.upper()} ({', '.join(hw.gpu_names) or 'CPU'})", flush=True)
    print(f"[OK] ONNX Runtime providers: {', '.join(provs)}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kononect-install",
        description="Kononect cross-platform GPU-aware dependency auto-installer",
    )
    ap.add_argument(
        "--gpu",
        choices=("auto", "cuda", "directml", "openvino", "coreml", "cpu"),
        default="auto",
        help="Target ONNX Runtime GPU backend (default: auto-detect physical PCI GPU)",
    )
    ap.add_argument(
        "--headless",
        action="store_true",
        help="Skip PySide6 / Fluent UI Studio & Recorder dependencies",
    )
    ap.add_argument(
        "--no-chrono",
        action="store_true",
        help="Skip optional phystools-chronologic-engine install attempt",
    )
    ap.add_argument(
        "--dev",
        action="store_true",
        help="Also install development/test dependencies (pytest, matplotlib)",
    )
    ap.add_argument(
        "--train",
        action="store_true",
        help="Also install PyTorch for local/remote model training",
    )
    ap.add_argument(
        "--models",
        choices=("none", "balanced", "mocap", "v4_core", "v17", "all"),
        default="none",
        help="Also download verified ONNX tracking models (default: none; pass balanced/mocap/all)",
    )
    ap.add_argument(
        "--no-editable",
        action="store_true",
        help="Skip `pip install -e . --no-deps` package registration",
    )
    ap.add_argument(
        "--no-system",
        action="store_true",
        help="Skip Windows VC++ Redistributable auto-install check",
    )
    ap.add_argument("--upgrade", action="store_true", help="Pass --upgrade to pip install")
    ap.add_argument("--quiet", action="store_true", help="Minimize pip output")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved install plan without installing anything")
    ap.add_argument("--check", action="store_true", help="Check whether dependencies are installed and healthy")
    ap.add_argument(
        "--ensure",
        action="store_true",
        help="Fast no-op if core + ORT (+ Studio unless --headless) are already installed; otherwise auto-install",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    check_groups = ("core", "ort") if args.headless else ("core", "ort", "studio")
    if args.check:
        return verify_environment(check_groups)

    if args.ensure:
        ok = ensure_dependencies(
            check_groups,
            auto_install=True,
            gpu=args.gpu,
            models_preset=(None if args.models == "none" else args.models),
        )
        return 0 if ok else 1

    plan = plan_dependencies(
        gpu=args.gpu,
        include_studio=not args.headless,
        include_chrono=not args.no_chrono,
        include_dev=args.dev,
        include_train=args.train,
        editable=not args.no_editable,
        models_preset=(None if args.models == "none" else args.models),
    )

    if args.dry_run:
        print("=== Kononect Auto-Installer Dry-Run Plan ===")
        print(f"OS / Arch        : {plan.hardware.os_name} / {plan.hardware.arch}")
        print(f"Physical GPU     : {plan.hardware.gpu_vendor} ({', '.join(plan.hardware.gpu_names) or 'none'})")
        print(f"ONNX Runtime     : {plan.ort_package} (fallback: {plan.ort_fallback})")
        if plan.conflicting_ort_packages:
            print(f"Uninstall ORT    : {', '.join(plan.conflicting_ort_packages)}")
        print(f"Required Packages: {', '.join(plan.required_packages)}")
        if plan.optional_packages:
            print(f"Optional Packages: {', '.join(plan.optional_packages)}")
        print(f"Editable Install : {plan.editable_install}")
        print(f"Models Preset    : {plan.models_preset or 'none'}")
        print(f"VC++ Redist      : {'install' if plan.install_vcredist else 'ok/skip'}")
        for note in plan.notes:
            print(f"Note             : {note}")
        return 0

    return execute_install_plan(
        plan,
        install_system_prereqs=not args.no_system,
        upgrade=args.upgrade,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    raise SystemExit(main())
