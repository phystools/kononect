"""Run-time CUDA kernel compilation: target choice, NVRTC choice, PTX cache and module loading.

PTX for `sm_N` only loads on devices with a compute capability of N or higher, so every
compile target offered here is at or below the device. A Pascal card (`sm_61`) gets
`compute_61`, never `compute_80`.

Only the standard library is imported, so this module is cheap and testable without a GPU.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Sequence

# Tried in this order after the device's own target, for an NVRTC that is older than the GPU.
_FALLBACK_CC: tuple[int, ...] = (90, 89, 86, 80, 75, 70, 61, 60, 52)

# CUDA 13 dropped Maxwell, Pascal and Volta; its NVRTC starts at compute_75.
_NVRTC13_MIN_CC = 75

# Part of every cache key. Files written before the module had loaded (v1) are never read again.
_CACHE_VERSION = "v2"

_LOAD_ERRORS: dict[int, str] = {
    200: "invalid image",
    209: "no code for this GPU",
    218: "invalid PTX",
    222: "PTX version newer than the driver supports; update the NVIDIA driver",
}


def cuda_cc(arch: str) -> int:
    """Return the compute capability of `sm_61` / `compute_61` as an integer (61; `sm_120` is 120)."""
    m = re.match(r"^\s*(?:sm_|compute_)?(\d{2,3})[a-z]?\s*$", str(arch), flags=re.IGNORECASE)
    if m is None:
        raise ValueError(f"Not a CUDA architecture: {arch!r}")
    return int(m.group(1))


def compile_targets(arch: str) -> tuple[str, ...]:
    """Return the `compute_XX` targets to try for a device: its own first, then only lower ones."""
    cc = cuda_cc(arch)
    return tuple(f"compute_{c}" for c in (cc, *(f for f in _FALLBACK_CC if f < cc)))


def ptx80_target(arch: str) -> str:
    """Return the `.target` for hand-written PTX 8.0, which knows no architecture above sm_90."""
    cc = cuda_cc(arch)
    return f"sm_{next((f for f in _FALLBACK_CC if f <= cc), cc)}"


def ptx_header(image: bytes) -> tuple[int, tuple[int, int]]:
    """Return `(target compute capability, PTX version)` of a PTX text; raise ValueError if it has none."""
    head = bytes(image[:65536])
    tgt = re.search(rb"^\s*\.target\s+sm_(\d+)", head, flags=re.MULTILINE)
    ver = re.search(rb"^\s*\.version\s+(\d+)\.(\d+)", head, flags=re.MULTILINE)
    if tgt is None or ver is None:
        raise ValueError("PTX has no .target or .version line")
    return int(tgt.group(1)), (int(ver.group(1)), int(ver.group(2)))


def _nvrtc_major(path: str) -> int | None:
    """Read the CUDA major version from an NVRTC file name, following Linux symlinks."""
    names = [Path(path).name]
    try:
        names.append(Path(path).resolve().name)
    except OSError:
        pass
    for name in names:
        m = re.search(r"nvrtc64_(\d+)\d_\d", name) or re.search(r"libnvrtc\.so\.(\d+)", name)
        if m:
            return int(m.group(1))
    return None


def order_nvrtc_candidates(candidates: Iterable[str], arch: str) -> list[str]:
    """Put 12.x first and 13+ last for cards that CUDA 13 dropped; keep the order for all others."""
    cands = list(candidates)
    if cuda_cc(arch) >= _NVRTC13_MIN_CC:
        return cands

    def rank(path: str) -> int:
        major = _nvrtc_major(path)
        if major == 12:
            return 0
        return 2 if major is not None and major >= 13 else 1

    return sorted(cands, key=rank)


def has_nvrtc_for(candidates: Iterable[str], arch: str) -> bool:
    """Return True if an NVRTC file among `candidates` still supports this architecture."""
    old_card = cuda_cc(arch) < _NVRTC13_MIN_CC
    return any(Path(c).is_file() and not (old_card and (_nvrtc_major(c) or 0) >= 13) for c in candidates)


class CudaPtx(bytes):
    """Compiled PTX that `load_kernels` writes to the cache once the driver has accepted it."""

    path: Path
    cached: bool
    recompile: Callable[[], "CudaPtx"]


def ptx_cache_path(source: str, name: str, arch: str, flags: Sequence[bytes], cache_dir: Path) -> Path:
    """Return the cache file for these kernels on this device architecture."""
    cc = cuda_cc(arch)
    key_src = "|".join((_CACHE_VERSION, f"sm_{cc}", " ".join(f.decode("ascii") for f in flags), source))
    key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"{name}_{_CACHE_VERSION}_sm_{cc}_{key}.ptx"


def compile_cuda_ptx(
    source: str,
    name: str,
    arch: str,
    *,
    flags: Sequence[bytes] = (),
    cache_dir: Path,
) -> CudaPtx:
    """Return PTX for `source` that `arch` can load, from the cache or from NVRTC.

    Load the result with `load_kernels`, which is what fills the cache.
    """
    path = ptx_cache_path(source, name, arch, flags, cache_dir)

    def wrap(image: bytes, cached: bool) -> CudaPtx:
        ptx = CudaPtx(image)
        ptx.path = path
        ptx.cached = cached
        ptx.recompile = lambda: wrap(_nvrtc_compile(source, name, arch, flags), False)
        return ptx

    try:
        image = path.read_bytes()
        if ptx_header(image)[0] <= cuda_cc(arch):
            return wrap(image, True)
    except (OSError, ValueError):
        pass
    return wrap(_nvrtc_compile(source, name, arch, flags), False)


def load_kernels(image: bytes, loader: Callable[[bytes], Any]) -> Any:
    """Load a module with `loader` and return its result; cache `CudaPtx` only after that worked.

    A cached file that no longer loads is deleted and compiled again once. Plain bytes
    (AMD code objects) go straight to `loader`.
    """
    if not isinstance(image, CudaPtx):
        return loader(image)
    try:
        module = loader(image)
    except Exception:
        if not image.cached:
            raise
        try:
            image.path.unlink()
        except OSError:
            pass
        image = image.recompile()
        module = loader(image)
    if not image.cached:
        tmp = image.path.with_name(f"{image.path.name}.{os.getpid()}.tmp")
        try:
            image.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(image)
            os.replace(tmp, image.path)
        except OSError:
            pass
    return module


def cu_load_module(cu: Any, image: bytes) -> ctypes.c_void_p:
    """Load PTX through the raw CUDA driver API; on failure raise with the CUresult and the JIT log."""
    data = bytes(image)
    if not data.endswith(b"\x00"):
        data += b"\x00"
    buf = ctypes.create_string_buffer(data, len(data))
    log = ctypes.create_string_buffer(8192)
    # CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6 (the size is passed by value)
    options = (ctypes.c_int * 2)(5, 6)
    values = (ctypes.c_void_p * 2)(ctypes.addressof(log), len(log))
    module = ctypes.c_void_p()
    cu.cuModuleLoadDataEx.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
    ]
    rc = int(cu.cuModuleLoadDataEx(ctypes.byref(module), buf, 2, options, values))
    if rc != 0:
        try:
            cc, ver = ptx_header(data)
            what = f"PTX {ver[0]}.{ver[1]} for sm_{cc}"
        except ValueError:
            what = "CUDA module"
        detail = log.value.decode("utf-8", "replace").strip()
        raise RuntimeError(
            f"The driver rejected {what}: CUresult {rc} ({_LOAD_ERRORS.get(rc, 'unknown error')})"
            + (f"\n{detail}" if detail else "")
        )
    return module


def _nvrtc_compile(source: str, name: str, arch: str, flags: Sequence[bytes]) -> bytes:
    """Compile with the first NVRTC that accepts one of `compile_targets(arch)`."""
    from kinect_chrono_gpu import _discover_nvrtc_candidates, _load_rtc_dll

    first_log = ""
    found = False
    for cand in order_nvrtc_candidates(_discover_nvrtc_candidates(), arch):
        try:
            rtc = _load_rtc_dll(cand, win_dll=False)
        except OSError:
            continue
        found = True
        for target in compile_targets(arch):
            image, log = _nvrtc_compile_one(rtc, source, name, [f"--gpu-architecture={target}".encode("ascii"), *flags])
            if image:
                return image
            first_log = first_log or f"{cand}, {target}:\n{log}"
    if not found:
        raise RuntimeError(f"No NVRTC library found to compile {name} for {arch}")
    raise RuntimeError(f"NVRTC could not compile {name} for {arch}. First error from {first_log}")


def _nvrtc_compile_one(rtc: Any, source: str, name: str, options: Sequence[bytes]) -> tuple[bytes, str]:
    """Run one NVRTC compile; return `(ptx, "")` or `(b"", log)`."""
    vp, size_p = ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)
    rtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(vp), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    rtc.nvrtcCompileProgram.argtypes = [vp, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    rtc.nvrtcGetProgramLogSize.argtypes = [vp, size_p]
    rtc.nvrtcGetProgramLog.argtypes = [vp, ctypes.c_char_p]
    rtc.nvrtcGetPTXSize.argtypes = [vp, size_p]
    rtc.nvrtcGetPTX.argtypes = [vp, ctypes.c_char_p]
    rtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(vp)]

    prog = vp()
    rc = rtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode("utf-8"), f"{name}.cu".encode("ascii"), 0, None, None)
    if rc != 0:
        return b"", f"nvrtcCreateProgram failed ({rc})"
    try:
        size = ctypes.c_size_t()
        opts = (ctypes.c_char_p * len(options))(*options)
        if rtc.nvrtcCompileProgram(prog, len(options), opts) == 0:
            if rtc.nvrtcGetPTXSize(prog, ctypes.byref(size)) != 0:
                return b"", "nvrtcGetPTXSize failed"
            out = ctypes.create_string_buffer(size.value)
            if rtc.nvrtcGetPTX(prog, out) != 0:
                return b"", "nvrtcGetPTX failed"
            return out.raw, ""
        rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(max(1, size.value))
        rtc.nvrtcGetProgramLog(prog, log)
        return b"", log.value.decode("utf-8", "replace")
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(prog))
