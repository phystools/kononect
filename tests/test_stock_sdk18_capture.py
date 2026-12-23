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

