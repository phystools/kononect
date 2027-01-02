"""CUDA target choice, NVRTC choice, PTX cache and ChronoBLAS isolation. Runs without a GPU."""

from __future__ import annotations

import ctypes
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gpu_autotune
import kinect_chrono_gpu as kcg
from kononect import autoinstall, chrono_gpu_pose, cuda_rtc


def _ptx(cc: int = 61, version: str = "8.8") -> bytes:
    return f"//\n.version {version}\n.target sm_{cc}\n.address_size 64\n".encode() + b"\x00"


# --- Target choice ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("sm_61", ("compute_61", "compute_60", "compute_52")),
        ("sm_70", ("compute_70", "compute_61", "compute_60", "compute_52")),
        ("sm_75", ("compute_75", "compute_70", "compute_61", "compute_60", "compute_52")),
        ("sm_86", ("compute_86", "compute_80", "compute_75", "compute_70", "compute_61", "compute_60", "compute_52")),
        (
            "sm_120",
            ("compute_120", "compute_90", "compute_89", "compute_86", "compute_80", "compute_75", "compute_70",
             "compute_61", "compute_60", "compute_52"),
        ),
    ],
)
def test_compile_targets_never_exceed_the_device(arch: str, expected: tuple[str, ...]) -> None:
    assert cuda_rtc.compile_targets(arch) == expected


@pytest.mark.parametrize("arch", ["", "gfx1032", "sm_"])
def test_unknown_architecture_is_an_error(arch: str) -> None:
    with pytest.raises(ValueError):
        cuda_rtc.compile_targets(arch)


@pytest.mark.parametrize(
    ("arch", "target"),
    [("sm_61", "sm_61"), ("sm_70", "sm_70"), ("sm_75", "sm_75"), ("sm_86", "sm_86"), ("sm_120", "sm_90")],
)
def test_handwritten_ptx80_target(arch: str, target: str) -> None:
    from kononect import chrono_e2e

    assert cuda_rtc.ptx80_target(arch) == target
    loaded: list[str] = []
    rt = chrono_e2e.ChronoZeroSdkRuntime.__new__(chrono_e2e.ChronoZeroSdkRuntime)
    rt.info, rt.arch, rt._modules, rt._funcs = SimpleNamespace(backend="cuda"), arch, [], {}
    rt.shim = SimpleNamespace(
        cu_module_load_ptx=lambda ptx, block_size: loaded.append(ptx) or 1,
        cu_module_get_function=lambda mod, name: 1,
    )
    rt._load_kononect_ptx_kernels()
    assert [cuda_rtc.ptx_header(p.encode()) for p in loaded] == [(cuda_rtc.cuda_cc(target), (8, 0))] * 4


@pytest.mark.parametrize(
    ("arch", "expected"),
    [("sm_61", "sm_61"), ("sm_70", "sm_70"), ("sm_75", "sm_75"), ("sm_86", "sm_86"), ("sm_120", "compute_90"),
     ("sm_60", "compute_60")],
)
def test_ptx_fallback_arch_is_loadable(arch: str, expected: str) -> None:
    assert gpu_autotune.resolve_cuda_ptx_fallback_arch(arch) == expected


def test_ptx_fallback_arch_with_only_newer_targets_supported() -> None:
    assert gpu_autotune.resolve_cuda_ptx_fallback_arch("sm_61", ("sm_75", "sm_80")) == "compute_61"


# --- NVRTC choice ----------------------------------------------------------------------------


def test_nvrtc_order_prefers_12_only_for_cards_cuda_13_dropped() -> None:
    cands = ["nvrtc64_130_0.dll", "nvrtc64_112_0.dll", "nvrtc64_120_0.dll", "nvrtc.dll"]
    assert cuda_rtc.order_nvrtc_candidates(cands, "sm_86") == cands
    assert cuda_rtc.order_nvrtc_candidates(cands, "sm_61") == [
        "nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc.dll", "nvrtc64_130_0.dll",
    ]
    assert cuda_rtc.order_nvrtc_candidates(["libnvrtc.so.13", "libnvrtc.so.12"], "sm_70")[0] == "libnvrtc.so.12"


class _FakeNvrtc:
    """NVRTC stand-in that accepts targets from `min_cc` to `max_cc`."""

    def __init__(self, min_cc: int, max_cc: int) -> None:
        self.tried: list[str] = []
        ok, image = False, b""

        def compile_(_prog: Any, _n: int, opts: Any) -> int:
            nonlocal ok, image
            target = opts[0].decode().partition("=")[2]
            self.tried.append(target)
            cc = cuda_rtc.cuda_cc(target)
            ok, image = min_cc <= cc <= max_cc, _ptx(cc)
            return 0 if ok else 3

        def size(_prog: Any, ref: Any) -> int:
            ref._obj.value = len(image) if ok else 16
            return 0

        def get_ptx(_prog: Any, buf: Any) -> int:
            buf.raw = image
            return 0

        def get_log(_prog: Any, buf: Any) -> int:
            buf.value = b"unsupported"
            return 0

        # Functions, not methods: the caller sets `argtypes` on them, as on a ctypes library.
        self.nvrtcCreateProgram = lambda *_a: 0
        self.nvrtcDestroyProgram = lambda *_a: 0
        self.nvrtcCompileProgram = compile_
        self.nvrtcGetPTXSize = size
        self.nvrtcGetProgramLogSize = lambda prog, ref: size(prog, ref)
        self.nvrtcGetPTX = get_ptx
        self.nvrtcGetProgramLog = get_log


def _use_nvrtc(monkeypatch: pytest.MonkeyPatch, libs: dict[str, _FakeNvrtc]) -> None:
    monkeypatch.setattr(kcg, "_discover_nvrtc_candidates", lambda: list(libs))
    monkeypatch.setattr(kcg, "_load_rtc_dll", lambda path, win_dll=False: libs[path])


def test_pascal_compiles_with_nvrtc_12_when_13_is_found_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    libs = {"nvrtc64_130_0.dll": _FakeNvrtc(75, 120), "nvrtc64_120_0.dll": _FakeNvrtc(50, 120)}
    _use_nvrtc(monkeypatch, libs)
    ptx = cuda_rtc.compile_cuda_ptx("src", "k", "sm_61", cache_dir=tmp_path)
    assert cuda_rtc.ptx_header(ptx)[0] == 61
    assert libs["nvrtc64_130_0.dll"].tried == []


def test_second_nvrtc_is_used_when_the_first_supports_no_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    libs = {"nvrtc.dll": _FakeNvrtc(75, 120), "other.dll": _FakeNvrtc(50, 120)}  # versions unknown
    _use_nvrtc(monkeypatch, libs)
    assert cuda_rtc.ptx_header(cuda_rtc.compile_cuda_ptx("src", "k", "sm_61", cache_dir=tmp_path))[0] == 61
    assert libs["nvrtc.dll"].tried == ["compute_61", "compute_60", "compute_52"]


def test_blackwell_falls_back_to_compute_90_on_an_old_nvrtc(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _use_nvrtc(monkeypatch, {"nvrtc64_120_0.dll": _FakeNvrtc(50, 90)})
    assert cuda_rtc.ptx_header(cuda_rtc.compile_cuda_ptx("src", "k", "sm_120", cache_dir=tmp_path))[0] == 90


def test_compile_error_names_the_card_and_shows_the_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _use_nvrtc(monkeypatch, {"nvrtc64_130_0.dll": _FakeNvrtc(75, 120)})
    with pytest.raises(RuntimeError, match=r"(?s)k for sm_61.*compute_61.*unsupported"):
        cuda_rtc.compile_cuda_ptx("src", "k", "sm_61", cache_dir=tmp_path)


# --- Cache -----------------------------------------------------------------------------------


@pytest.fixture
def compiles(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Replace NVRTC; the list records `(kernel name, architecture)` of every compile."""
    calls: list[tuple[str, str]] = []

    def fake(source: str, name: str, arch: str, flags: Any) -> bytes:
        calls.append((name, arch))
        return _ptx(cuda_rtc.cuda_cc(arch)) + source.encode()

    monkeypatch.setattr(cuda_rtc, "_nvrtc_compile", fake)
    return calls


def _reject(_image: bytes) -> int:
    raise RuntimeError("cuModuleLoadData failed")


def test_failed_load_writes_no_cache(compiles: list, tmp_path: Path) -> None:
    ptx = cuda_rtc.compile_cuda_ptx("src", "k", "sm_61", cache_dir=tmp_path)
    with pytest.raises(RuntimeError):
        cuda_rtc.load_kernels(ptx, _reject)
    assert list(tmp_path.iterdir()) == []
    assert len(compiles) == 1  # a fresh image is not compiled a second time


def test_successful_load_fills_the_cache_once(compiles: list, tmp_path: Path) -> None:
    for _ in range(2):
        ptx = cuda_rtc.compile_cuda_ptx("src", "k", "sm_61", cache_dir=tmp_path)
        assert cuda_rtc.load_kernels(ptx, lambda image: 7) == 7
    assert len(compiles) == 1
    assert [p.read_bytes() for p in tmp_path.iterdir()] == [bytes(ptx)]


def test_cached_file_that_no_longer_loads_is_replaced(compiles: list, tmp_path: Path) -> None:
    path = cuda_rtc.ptx_cache_path("src", "k", "sm_61", (), tmp_path)
    path.write_bytes(_ptx(61) + b"damaged")

    def loader(image: bytes) -> int:
        return _reject(image) if image.endswith(b"damaged") else 7

    assert cuda_rtc.load_kernels(cuda_rtc.compile_cuda_ptx("src", "k", "sm_61", cache_dir=tmp_path), loader) == 7
    assert path.read_bytes().endswith(b"src")


@pytest.mark.parametrize("content", [_ptx(80), b"not ptx"])
def test_cached_file_for_a_newer_target_is_ignored(compiles: list, tmp_path: Path, content: bytes) -> None:
    cuda_rtc.ptx_cache_path("src", "k", "sm_61", (), tmp_path).write_bytes(content)
    assert cuda_rtc.ptx_header(cuda_rtc.compile_cuda_ptx("src", "k", "sm_61", cache_dir=tmp_path))[0] == 61
    assert len(compiles) == 1


def test_amd_code_objects_pass_straight_through(tmp_path: Path) -> None:
    assert cuda_rtc.load_kernels(b"hsaco", lambda image: image) == b"hsaco"


def test_every_kernel_suite_uses_the_shared_helper(
    compiles: list, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from kononect import chrono_gpu_depth_engine, chrono_gpu_gaussian_splat, chrono_omnibody_gpu
    from kononect import gpu_depth_fusion, gpu_kinematics

    suites = [
        (chrono_gpu_pose, "_compile_pose_kernels"),
        (gpu_kinematics, "_compile_gpu_kinematics"),
        (gpu_depth_fusion, "_compile_dfuse_kernels"),
        (chrono_gpu_depth_engine, "_compile_depth_engine_kernels"),
        (chrono_gpu_gaussian_splat, "_compile_gaussian_splat_kernels"),
    ]
    for module, fn in suites:
        monkeypatch.setattr(module, "HSACO_CACHE_DIR", tmp_path)
        assert isinstance(getattr(module, fn)("cuda", "sm_61"), cuda_rtc.CudaPtx)
    pose = chrono_gpu_pose._compile_pose_kernels("cuda", "sm_61")
    omnibody = chrono_omnibody_gpu._compile_v20_kernels("cuda", "sm_61")
    assert omnibody.path != pose.path
    assert {arch for _, arch in compiles} == {"sm_61"}
    with pytest.raises(ValueError):
        chrono_gpu_pose._compile_pose_kernels("cuda", "")


def test_driver_error_is_reported() -> None:
    def load_ex(_mod: Any, _img: Any, _n: int, _opts: Any, vals: Any) -> int:
        ctypes.memmove(vals[0], b"Unsupported .version 8.8\x00", 25)
        return 222

    with pytest.raises(RuntimeError, match=r"(?s)PTX 8\.8 for sm_61.*222.*update the NVIDIA driver.*Unsupported"):
        cuda_rtc.cu_load_module(SimpleNamespace(cuModuleLoadDataEx=load_ex), _ptx(61))


# --- Installed ChronoLogic Engine ------------------------------------------------------------


def test_installed_engine_ptx_headers() -> None:
    spec = importlib.util.find_spec("chrono_engine")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("ChronoLogic Engine is not installed")
    files = sorted((Path(list(spec.submodule_search_locations)[0]) / "native").glob("*.ptx"))
    if not files:
        pytest.skip("this engine build ships no PTX")
    lowest: dict[str, int] = {}
    for f in files:
        cc, version = cuda_rtc.ptx_header(f.read_bytes())
        assert version <= (8, 7), f"{f.name} needs a newer driver than r570"
        stem, _, suffix = f.stem.rpartition("_sm_")
        if stem:
            assert cc == int(suffix), f"{f.name} is built for sm_{cc}"
        family = "blas" if "blas" in f.name else "all"
        lowest[family] = min(cc, lowest.get(family, cc))
    assert set(lowest) == {"blas", "all"}
    # The README promises Pascal (sm_61) or newer.
    assert max(lowest.values()) <= 61


# --- One failed library must not disable the shared context ------------------------------------


class _FakeShim:
    """ChronoDropInShim stand-in that counts live contexts and streams."""

    contexts: set[int] = set()
    streams: set[int] = set()

    def __init__(self) -> None:
        self._host: dict[int, Any] = {}
        self._next = 0x1000

    def _new(self, *_a: Any) -> int:
        self._next += 0x1000000
        return self._next

    def backend_info(self) -> SimpleNamespace:
        return SimpleNamespace(backend="cuda", arch_name="sm_61", device_name="GTX 1080 Ti")

    def cu_ctx_create(self, _flags: int, _dev: int) -> int:
        self.contexts.add(1)
        return 1

    def cu_ctx_destroy(self, ctx: int) -> None:
        self.contexts.remove(ctx)

    def cu_stream_create(self, _flags: int) -> int:
        self.streams.add(2)
        return 2

    def cu_stream_destroy(self, stream: int) -> None:
        self.streams.remove(stream)

    def cu_mem_alloc_host(self, nbytes: int) -> int:
        buf = ctypes.create_string_buffer(nbytes)
        self._host[ctypes.addressof(buf)] = buf
        return ctypes.addressof(buf)

    cu_mem_alloc = cu_module_load_data = cu_module_get_function = _new
    cu_stream_end_capture = cu_graph_instantiate = _new

    def __getattr__(self, name: str) -> Any:
        if name.startswith("cu_"):
            return lambda *_a, **_k: 0
        raise AttributeError(name)


@pytest.fixture
def fake_context(compiles: list, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Run ChronoGpuPoseContext on a fake Pascal card whose ChronoBLAS fails; the list records the attempts."""
    attempts: list[str] = []

    class FailingBlas:
        def __init__(self, **_k: Any) -> None:
            attempts.append("blas")
            raise RuntimeError("cblas_create failed")

    class WorkingMlops:
        def __init__(self, **_k: Any) -> None:
            attempts.append("mlops")

        def set_stream(self, _stream: int) -> None: ...

        def close(self) -> None: ...

    monkeypatch.setattr(chrono_gpu_pose, "HSACO_CACHE_DIR", tmp_path)
    monkeypatch.setattr(chrono_gpu_pose, "ChronoDropInShim", _FakeShim)
    monkeypatch.setattr(chrono_gpu_pose, "ChronoArenaSlice", lambda **k: SimpleNamespace(**k))
    monkeypatch.setattr(chrono_gpu_pose, "ChronoBLAS", FailingBlas)
    monkeypatch.setattr(chrono_gpu_pose, "ChronoMLOps", WorkingMlops)
    monkeypatch.setattr(chrono_gpu_pose.ChronoGpuPoseContext, "_instances", {})
    monkeypatch.setattr(_FakeShim, "contexts", set())
    monkeypatch.setattr(_FakeShim, "streams", set())
    return attempts


def test_failed_chronoblas_keeps_the_context_usable(fake_context: list[str]) -> None:
    ctx = chrono_gpu_pose.ChronoGpuPoseContext.get(0)
    assert ctx.blas is None and ctx.mlops is not None
    assert ctx.mod and ctx._graph_depth_frontend  # the kernels that need no BLAS are ready
    ctx.require_chrono_libs("mlops")
    for _ in range(3):
        with pytest.raises(RuntimeError, match="cblas_create failed"):
            chrono_gpu_pose.ChronoGpuPoseContext.get(0).require_chrono_libs("blas", "mlops")
    assert fake_context == ["blas", "mlops"]  # not tried again
    assert (len(_FakeShim.contexts), len(_FakeShim.streams)) == (1, 1)


def test_failed_context_leaks_nothing_on_retry(fake_context: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_FakeShim, "cu_module_load_data", lambda self, image: _reject(image))
    for _ in range(3):
        with pytest.raises(RuntimeError):
            chrono_gpu_pose.ChronoGpuPoseContext.get(0)
        assert not _FakeShim.contexts and not _FakeShim.streams
    assert chrono_gpu_pose.ChronoGpuPoseContext._instances == {}


# --- Engine wheel version ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("installed", "wanted", "editable", "outdated"),
    [
        ("0.2.0", "0.2.1", False, True),
        ("0.2.0", "0.2.0", False, False),
        ("0.10.0", "0.9.0", False, False),
        ("0.2.0", "0.2.1", True, False),
        (None, "0.2.1", False, False),
    ],
)
def test_outdated_engine_is_detected(
    monkeypatch: pytest.MonkeyPatch, installed: str | None, wanted: str, editable: bool, outdated: bool
) -> None:
    def distribution(name: str) -> SimpleNamespace:
        if installed is None:
            raise autoinstall.importlib.metadata.PackageNotFoundError(name)
        origin = json.dumps({"url": "x", "dir_info": {"editable": True}}) if editable else None
        return SimpleNamespace(version=installed, read_text=lambda _f: origin)

    monkeypatch.setattr(autoinstall.importlib.metadata, "distribution", distribution)
    monkeypatch.setattr(
        autoinstall, "CHRONO_WIN_WHEEL_URL", f"https://x/v{wanted}/chronologic_engine-{wanted}-py3-none-win_amd64.whl"
    )
    assert autoinstall._chrono_engine_is_outdated() is outdated
