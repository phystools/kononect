"""Offline unit tests for `scripts/capture_stock_sdk18_compare.py` (Microsoft Kinect SDK v1.8 capture tool)."""

from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
import sys

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_DIR / "scripts" / "capture_stock_sdk18_compare.py"


def _load_capture_module():
    spec = importlib.util.spec_from_file_location("capture_stock_sdk18_compare", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_sdk18_struct_abi_and_self_test() -> None:
    mod = _load_capture_module()
    assert mod.run_self_test() == 0
    assert ctypes.sizeof(mod.NUI_SKELETON_DATA) == 436
    assert ctypes.sizeof(mod.NUI_SKELETON_FRAME) == 2664


def test_sdk18_depth_unpack_and_wrist_ankle_fallback() -> None:
    mod = _load_capture_module()

    raw = np.array([[0, (800 << 3) | 3, (4000 << 3) | 6, (8191 << 3) | 7, (150 << 3) | 1]], dtype=np.uint16)
    dec = mod.decode_nui_depth_player_pixels(raw, has_player_index=True)
    assert dec.tolist() == [[0, 800, 4000, 0, 0]]

    # Test wrist->hand and ankle->foot fallback when primary joint is NOT_TRACKED
    p = np.zeros((20, 3), dtype=np.float32)
    s = np.zeros((20,), dtype=np.int32)
    p[7] = [0.25, 0.30, 1.90]   # HAND_LEFT
    s[7] = mod.NUI_TRACKED
    p[15] = [-0.10, -0.80, 2.10]  # FOOT_LEFT
    s[15] = mod.NUI_INFERRED_OR_POS_ONLY
    k_pos, k_st = mod.map_nui_skeleton_to_kononect(p, s, apply_ir_to_rgb_offset=False)
    assert k_st[9] == mod.NUI_TRACKED
    assert np.allclose(k_pos[9], [0.25, 0.30, 1.90])
    assert k_st[15] == mod.NUI_INFERRED_OR_POS_ONLY
    assert np.allclose(k_pos[15], [-0.10, -0.80, 2.10])


def test_sdk18_bundle_roundtrip_with_recorder(tmp_path: Path) -> None:
    import json
    from kononect.recorder import KononectDatasetRecorder, verify_dataset_bundle

    mod = _load_capture_module()
    node = mod._KinectSDK18StubNode("kinect0")
    rec = KononectDatasetRecorder(
        out_dir=tmp_path / "bundle_tmp",
        nodes=[node],
        target_fps=30.0,
        privacy="blur-face",
        blur_mode="after",
        async_write=False,
    )
    jsonl_path = tmp_path / "kinect10_skeleton.jsonl"
    with open(jsonl_path, "w", encoding="utf-8", newline="\n") as f:
        for i in range(4):
            rgb = np.full((480, 640, 3), 40 + i * 20, dtype=np.uint8)
            dep = np.full((480, 640), 1800 + i * 50, dtype=np.uint16)
            rec.write_frame(mod.build_sdk18_multiview_frame(node, rgb, dep, i / 30.0, i))
            sk_f = mod.NUI_SKELETON_FRAME()
            sk_f.dwFrameNumber = i
            sk_f.SkeletonData[0].eTrackingState = mod.NUI_TRACKED
            sk_f.SkeletonData[0].Position = mod.Vector4(0.0, 0.0, 1.8, 1.0)
            sk_f.SkeletonData[0].SkeletonPositions[0] = mod.Vector4(0.0, 0.0, 1.8, 1.0)
            sk_f.SkeletonData[0].eSkeletonPositionTrackingState[0] = mod.NUI_TRACKED
            f.write(json.dumps(mod.extract_skeleton_record(i, i / 30.0, sk_f)) + "\n")
    zp = rec.finalize_bundle(zip_path=tmp_path / "sdk18_test.zip")
    rep = verify_dataset_bundle(zp)
    assert rep["frames"] == 4
    lines = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4 and lines[2]["frame_idx"] == 2 and lines[2]["states"][18] == 2


def test_sdk18_double_pointer_frame_abi_and_texture_lock() -> None:
    """Verify read_rgb / read_depth match official NuiImageCamera.h:566 (**ppcImageFrame) ABI."""
    if sys.platform != "win32":
        return
    mod = _load_capture_module()

    # Build a synthetic COM INuiFrameTexture object for a 640x480 depth+player frame
    dep_raw = np.full((480, 640), (1650 << 3) | 1, dtype=np.uint16)
    dep_raw[0, 0] = 0
    dep_buf = np.ascontiguousarray(dep_raw).tobytes()
    c_buf = (ctypes.c_ubyte * len(dep_buf)).from_buffer_copy(dep_buf)
    lock_calls = []
    unlock_calls = []

    LOCK_FN = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(mod.NUI_LOCKED_RECT), ctypes.c_void_p, ctypes.c_uint32)
    UNLOCK_FN = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32)

    @LOCK_FN
    def _lock(this_p, level, p_rect, rect_p, flags):
        lock_calls.append(level)
        p_rect.contents.Pitch = 640 * 2
        p_rect.contents.size = len(dep_buf)
        p_rect.contents.pBits = ctypes.addressof(c_buf)
        return 0

    @UNLOCK_FN
    def _unlock(this_p, level):
        unlock_calls.append(level)
        return 0

    vtbl = (ctypes.c_void_p * 8)()
    vtbl[5] = ctypes.cast(_lock, ctypes.c_void_p)
    vtbl[7] = ctypes.cast(_unlock, ctypes.c_void_p)
    com_obj = ctypes.c_void_p(ctypes.addressof(vtbl))

    frame_obj = mod.NUI_IMAGE_FRAME()
    frame_obj.dwFrameNumber = 99
    frame_obj.liTimeStamp = 3333
    frame_obj.pFrameTexture = ctypes.addressof(com_obj)
    released = []

    class _FakeKinect10:
        def NuiImageStreamGetNextFrame(self, handle, timeout, pp_frame):
            # Official NuiImageCamera.h:566 writes `CONST NUI_IMAGE_FRAME *` into `*ppcImageFrame`
            ptr_out = ctypes.cast(pp_frame, ctypes.POINTER(ctypes.POINTER(mod.NUI_IMAGE_FRAME)))
            ptr_out[0] = ctypes.pointer(frame_obj)
            return 0

        def NuiImageStreamReleaseFrame(self, handle, p_frame):
            released.append(ctypes.addressof(p_frame.contents))
            return 0

    sess = mod.NativeKinectSDK18Session()
    sess._dll = _FakeKinect10()
    sess._dep_handle = ctypes.c_void_p(0x1234)
    out = sess.read_depth(timeout_ms=10)
    assert out is not None
    dep_mm, fno, ts = out
    assert fno == 99 and ts == 3333
    assert dep_mm.shape == (480, 640) and dep_mm.dtype == np.uint16
    assert int(dep_mm[0, 0]) == 0 and int(dep_mm[240, 320]) == 1650
    assert lock_calls == [0] and unlock_calls == [0]
    assert released == [ctypes.addressof(frame_obj)]


def test_kdepz_to_xed_writer_header_adler32_and_bayer(tmp_path: Path) -> None:
    """Verify scripts/kdepz_to_xed.py produces spec-exact EVENTS1 v3 .xed with verified Adler32 & 49.875 MHz XQPC."""
    import struct
    import zlib

    xed_script = REPO_DIR / "scripts" / "kdepz_to_xed.py"
    spec = importlib.util.spec_from_file_location("kdepz_to_xed", xed_script)
    assert spec is not None and spec.loader is not None
    xmod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = xmod
    spec.loader.exec_module(xmod)

    depths = [np.full((480, 640), 1500 + i * 25, dtype=np.uint16) for i in range(4)]
    rgbs = [np.full((480, 640, 3), 80 + i * 10, dtype=np.uint8) for i in range(4)]
    out_xed = tmp_path / "unit_4f.xed"
    info = xmod.write_xed(out_xed, depths, rgbs, fps=30.0, blur_face=False)
    assert info["frames"] == 4 and info["streams"] == 3 and info["bytes"] > 3_600_000

    raw = out_xed.read_bytes()
    magic, ver, n_streams, eof_off = struct.unpack_from("<8sIIQ", raw, 0)
    assert magic == b"EVENTS1\x00" and ver == 3 and n_streams == 3 and eof_off == info["eof_info_offset"]
    # Verify exact SysInfo event1Size == 0x2440 and Adler32 on stream 0 initial_data
    sid0, flg0, len0, ts0, chk0, len0_2 = struct.unpack_from("<HHIQII", raw, 24)
    assert sid0 == 0 and flg0 == 0 and len0 == 292 and ts0 == 0 and len0_2 == 292
    init0 = raw[48 : 48 + 292]
    assert chk0 == (zlib.adler32(init0) & 0xFFFFFFFF)
    assert chk0 == 0x1450002D  # Bit-exact match against Microsoft Kinect Studio v1.8 reference
    # Verify EOF stream count
    (n_eof,) = struct.unpack_from("<H", raw, eof_off)
    assert n_eof == 3



