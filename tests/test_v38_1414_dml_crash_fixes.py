"""Regression tests for v3.8 Model 1414 Stock ISO BufferError & single-GPU DML0 0xC0000005 crash fixes."""
from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_model1414_uncompressed_rgb_decode_loop_no_buffer_error() -> None:
    """Reproduces the Model 1414 Stock ISO `BufferError: Existing exports of data` on `nxt.clear()`.

    In uncompressed RGB mode (`rgb_compressed=False`), `_decode_loop` creates a zero-copy
    `np.frombuffer(buf, ...)` view. It MUST release that export BEFORE returning `buf` to
    `_free_rgb_bufs`, so the USB thread calling `_submit_frame_buf -> nxt.clear()` never fails.
    """
    import kinect_turbo_capture as ktc

    cap = ktc.KinectTurboCapture.__new__(ktc.KinectTurboCapture)
    cap._stop_evt = threading.Event()
    cap._lock = threading.Lock()
    cap._frame_cond = threading.Condition(cap._lock)
    cap._decode_cond = threading.Condition(threading.Lock())
    cap._pending_rgb = None
    cap._pending_depth = None
    cap._free_rgb_bufs = []
    cap._free_dep_bufs = []
    cap._came_at = {}
    cap._led_ctrl = None
    cap._led_last_hb_ts = 0.0
    cap._led_frame_seq = 0
    cap._led_api_connected = False
    cap.rgb_width = 640
    cap.rgb_height = 480
    cap.rgb_compressed = False
    cap.depth_compressed = False
    cap.depth_height = 480
    cap.flip_depth_x = False
    cap.bayer_code = 46  # cv2.COLOR_BayerGR2BGR
    cap._ring_n = 3
    cap._rgb_ring_idx = 0
    cap._rgb_ring = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
    cap._rgb_bgr = None
    cap._rgb_ts = 0.0
    cap._rgb_seq = 0
    cap._rgb_fps = 0.0
    cap._rgb_lost = 0

    t_dec = threading.Thread(target=cap._decode_loop, daemon=True)
    t_dec.start()
    try:
        st = {"cur": bytearray(307200), "ts_win": deque(maxlen=30), "lost": 0}
        payload = bytes(307200)
        for i in range(60):
            if len(st["cur"]) < 307200:
                st["cur"].extend(payload)
            cap._submit_frame_buf(0x81, st, float(i) * 0.033)
            # Yield briefly so decode thread actively races to recycle `buf` into `_free_rgb_bufs`
            time.sleep(0.001)
        assert cap._rgb_seq > 0
    finally:
        cap._stop_evt.set()
        with cap._decode_cond:
            cap._decode_cond.notify_all()
        t_dec.join(timeout=2.0)


def test_submit_frame_buf_defensive_buffer_error_guard() -> None:
    """Even if an external export pins a recycled bytearray, `_submit_frame_buf` must never raise BufferError."""
    import kinect_turbo_capture as ktc

    cap = ktc.KinectTurboCapture.__new__(ktc.KinectTurboCapture)
    cap._decode_cond = threading.Condition(threading.Lock())
    cap._pending_rgb = None
    cap._pending_depth = None
    pinned = bytearray(b"abcd")
    mv = memoryview(pinned)  # Holds live PEP-3118 export -> pinned.clear() raises BufferError!
    cap._free_rgb_bufs = [pinned]
    cap._free_dep_bufs = []
    cap._led_ctrl = None
    cap._led_last_hb_ts = 0.0
    cap._led_frame_seq = 0
    cap._led_api_connected = False
    cap._came_at = {}

    try:
        st = {"cur": bytearray(b"1234"), "ts_win": deque(maxlen=30), "lost": 0}
        cap._submit_frame_buf(0x81, st, 1.0)
        assert isinstance(st["cur"], bytearray)
        assert len(st["cur"]) == 0
        assert st["cur"] is not pinned
    finally:
        mv.release()


def test_accelerated_ort_session_serializes_directml_per_device() -> None:
    """Two `AcceleratedORTSession` instances on `DmlExecutionProvider` device 0 must NEVER overlap `sess.run()`."""
    from gpu_autotune import AcceleratedORTSession

    in_flight = 0
    max_overlap = 0
    guard = threading.Lock()

    class _FakeSess:
        def get_inputs(self):
            m = MagicMock(); m.name = "x"; return [m]
        def get_outputs(self):
            m = MagicMock(); m.name = "y"; return [m]
        def run(self, _out, _feed):
            nonlocal in_flight, max_overlap
            with guard:
                in_flight += 1
                max_overlap = max(max_overlap, in_flight)
            time.sleep(0.015)
            with guard:
                in_flight -= 1
            return [np.zeros((1,), dtype=np.float32)]

    s1 = AcceleratedORTSession(_FakeSess(), "DmlExecutionProvider", device_id=0)
    s2 = AcceleratedORTSession(_FakeSess(), "DmlExecutionProvider", device_id=0)
    x = np.zeros((1,), dtype=np.float32)

    t1 = threading.Thread(target=lambda: [s1.run_single(x) for _ in range(4)])
    t2 = threading.Thread(target=lambda: [s2.run_single(x) for _ in range(4)])
    t1.start(); t2.start()
    t1.join(); t2.join()
    assert max_overlap == 1, f"DirectML sessions overlapped ({max_overlap} concurrent runs on DML0)!"


def test_studio_log_path_and_worker_error_formatting() -> None:
    import subprocess
    import kononect
    from kononect.studio import _get_studio_log_path

    p = _get_studio_log_path()
    assert p.name == "studio_worker.log"
    assert p.parent.is_dir()

    # Backwards-compatible lazy PEP 562 exports from top-level `kononect`
    assert hasattr(kononect, "STUDIO_SKELETON_EDGES")
    assert hasattr(kononect, "StudioSkeletonOverlay")

    # Running `python -m kononect.studio --help` must emit ZERO `found in sys.modules` RuntimeWarning
    res = subprocess.run(
        [sys.executable, "-m", "kononect.studio", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0
    assert "found in sys.modules" not in (res.stderr or "")
    assert "RuntimeWarning" not in (res.stderr or "")


def test_st_occnet_skips_incompatible_26j_v12_model_before_dml_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test for v4.0.2 DirectML 0xC0000005 ([rcx+0x90] BucketizedBufferAllocator UAF).

    When `tracking_detail='feet'` and `st_model='auto'`, `kinect_st_occnet_v12_feet26.onnx` has 26 joints
    whereas `OcclusionAwareTracker3D._st_feat` has 20 joints. `_get_st_occnet_session` MUST detect the
    26 != 20 shape mismatch BEFORE instantiating a DirectML session and fall back cleanly to Core-20
    (e.g. `kinect_st_occnet_v8.onnx` / `v11.onnx`), never creating & tearing down a doomed DML session.
    """
    import occlusion_tracker_3d as ot

    v12_fake = tmp_path / "kinect_st_occnet_v12_feet26.onnx"
    v8_fake = tmp_path / "kinect_st_occnet_v8.onnx"
    v12_fake.write_bytes(b"fake-v12-26j")
    v8_fake.write_bytes(b"fake-v8-20j")

    monkeypatch.setattr(ot, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(ot, "_ST_OCCNET_CACHE", {})
    seen_paths: list[str] = []

    class _FakeIn:
        name = "feat"
        shape = [1, 48, 20, 16]

    class _FakeSess:
        def get_inputs(self):
            return [_FakeIn()]
        def get_outputs(self):
            return [object(), object(), object(), object()]
        def get_providers(self):
            return ["CPUExecutionProvider"]
        def run(self, _outs, feed):
            arr = feed["feat"]
            assert arr.shape == (1, 48, 20, 16)
            return [np.zeros((1, 20, 3), dtype=np.float32)] * 4

    def _fake_create(path, **_kw):
        seen_paths.append(Path(path).name)
        return _FakeSess(), "CPUExecutionProvider"

    monkeypatch.setattr(ot, "create_optimized_ort_session", _fake_create)
    monkeypatch.setattr(ot, "detect_gpu_profile", lambda **_kw: MagicMock(backend="directml"))

    info = ot._get_st_occnet_session(
        device_id=0, use_chrono_gpu=False, gpu_backend="directml", st_model="auto", tracking_detail="feet"
    )
    assert info is not None
    assert seen_paths == ["kinect_st_occnet_v8.onnx"], f"Must never attempt to load 26-joint v12 into 20-joint session: {seen_paths}"
    assert info[2] == 48 and info[4] == 16


def test_retain_dml_session_ignores_non_ort_mocks_and_cpu() -> None:
    """`retain_dml_session` pins only real `ort.InferenceSession` DML objects (never mocks/CPU)."""
    import gpu_autotune as ga
    from gpu_autotune import get_dml_device_lock, is_chrono_hip_active_on, retain_dml_session

    assert callable(get_dml_device_lock)
    assert callable(is_chrono_hip_active_on)
    assert callable(retain_dml_session)
    before = len(ga._DML_RETAINED_SESSIONS)
    retain_dml_session(None, 0)
    retain_dml_session(MagicMock(), 0)
    assert len(ga._DML_RETAINED_SESSIONS) == before

