"""Unit & Regression Tests for Kononect SDK, Hardware Codecs (Bayer8Z / Depth16Z), and GPU Auto-Detection."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import kononect


def test_gpu_profile_autodetect() -> None:
    prof = kononect.detect_gpu_profile()
    assert prof.vendor in ("nvidia", "amd", "intel", "apple", "qualcomm", "cpu")
    assert prof.backend in ("chrono_rocm", "chrono_cuda", "tensorrt", "cuda", "rocm", "directml", "openvino", "coreml", "cpu")
    assert prof.recommended_quality in ("mocap", "balanced", "eco")
    s = prof.summary()
    assert len(s) > 20
    print(f"[PASS] test_gpu_profile_autodetect: {s}")


def test_bayer8z_exact_uyvy3ch_roundtrip() -> None:
    """Verify bit-exact decoding of PS1080 3-channel UYVY-stride Bayer8Z (0->ch0, 1->ch1, 2->ch2, 3->ch1)."""
    # Encode 12 known bytes using exact UYVY-3ch predictor (F raw init + deltas + E RLE!)
    # Pixel stream: [100, 120, 140, 122, 103, 121, 138, 121, 103, 121, 138, 121]
    # Nibbles:
    #   px0 (ch0=100=0x64): F 6 4
    #   px1 (ch1=120=0x78): F 7 8
    #   px2 (ch2=140=0x8C): F 8 C
    #   px3 (ch1=122, d=+2 -> 8): 8
    #   px4 (ch0=103, d=+3 -> 9): 9
    #   px5 (ch1=121, d=-1 -> 5): 5
    #   px6 (ch2=138, d=-2 -> 4): 4
    #   px7 (ch1=121, d=0  -> 6): 6
    #   px8..11 (RLE 4 pixels -> E 3): repeats ch0=103, ch1=121, ch2=138, ch1=121!
    nibs = [0xF, 0x6, 0x4, 0xF, 0x7, 0x8, 0xF, 0x8, 0xC, 8, 9, 5, 4, 6, 0xE, 3]
    buf = np.array([(nibs[i] << 4) | nibs[i + 1] for i in range(0, len(nibs), 2)], dtype=np.uint8)
    out = np.zeros(12, dtype=np.uint8)
    npx = kononect.decode_bayer8z(buf, out, 12)
    expected = np.array([100, 120, 140, 122, 103, 121, 138, 121, 103, 121, 138, 121], dtype=np.uint8)
    assert npx == 12, f"Expected 12 px, got {npx}"
    assert np.array_equal(out, expected), f"Mismatch: {out.tolist()} vs {expected.tolist()}"
    print("[PASS] test_bayer8z_exact_uyvy3ch_roundtrip")


def test_depth16z_exact_decode() -> None:
    lut = np.arange(2048, dtype=np.float32) * 0.001
    # Encode 6 pixels: raw 0x0200 (512), +2 (514), -1 (513), RLE 3x (513, 513, 513)
    # 0xF 0 2 0 0 | 8 | 5 | E 2 | D (pad)
    nibs = [0xF, 0x0, 0x2, 0x0, 0x0, 8, 5, 0xE, 2, 0xD]
    buf = np.array([(nibs[i] << 4) | nibs[i + 1] for i in range(0, len(nibs), 2)], dtype=np.uint8)
    out_r = np.zeros((480, 640), dtype=np.uint16)
    out_m = np.zeros((480, 640), dtype=np.float32)
    npx = kononect.decode_depth16z_lut(buf, lut, False, out_r, out_m)
    assert npx == 6, f"Expected 6 px, got {npx}"
    assert out_r[0, :6].tolist() == [512, 514, 513, 513, 513, 513]
    print("[PASS] test_depth16z_exact_decode")


def test_hardware_profiles_safety_invariants() -> None:
    """Verify all published hardware profiles respect verified silicon safety invariants."""
    for name, hp in kononect.HARDWARE_PROFILES.items():
        assert 240 <= hp.pll_mhz <= 600, f"{name}: PLL {hp.pll_mhz} out of verified range"
        assert hp.pll_mhz / hp.cpu_div <= 120.1, f"{name}: CPU clock exceeds 120 MHz ceiling"
        assert hp.pll_mhz / hp.ir_div <= 86.0, f"{name}: IR clock exceeds 86 MHz ceiling"
        if hp.rgb_height == 480:
            assert hp.rgb_frame_lines >= 500, f"{name}: full-VGA FLL < 500 halves FPS"
    print(f"[PASS] test_hardware_profiles_safety_invariants ({len(kononect.HARDWARE_PROFILES)} profiles)")


def test_osc_encoding() -> None:
    from kononect.sinks import _encode_osc_fff

    pkt = _encode_osc_fff("/tracking/trackers/1/position", 0.5, 1.25, -1.75)
    assert len(pkt) % 4 == 0
    assert pkt.startswith(b"/tracking/trackers/1/position\x00")
    x, y, z = struct.unpack(">fff", pkt[-12:])
    assert abs(x - 0.5) < 1e-6 and abs(y - 1.25) < 1e-6 and abs(z + 1.75) < 1e-6
    print("[PASS] test_osc_encoding")


def test_stock_sdk_compat_nui_mapping() -> None:
    from kononect.compat import NuiSkeletonPosition, NuiTrackingState, to_nui_skeleton_frame

    pts = np.arange(60, dtype=np.float32).reshape(20, 3) * 0.01
    skel = kononect.Skeleton3DFrame(
        timestamp=12.345,
        active=True,
        joints_3d=pts,
        joints_vel=np.zeros((20, 3), dtype=np.float32),
        joints_2d=np.zeros((20, 2), dtype=np.float32),
        confidence=np.ones(20, dtype=np.float32),
        states=["OCCLUDED" if j == 15 else "VISIBLE" for j in range(20)],
        occluded_time=np.zeros(20, dtype=np.float32),
        uncertainty_m=np.full(20, 0.02, dtype=np.float32),
        torso_z=1.8,
        recommended_range="near",
    )
    nui = to_nui_skeleton_frame(skel)
    assert nui.tracked is True
    assert nui.positions_xyz.shape == (20, 3)
    assert np.allclose(nui.positions_xyz[NuiSkeletonPosition.HIP_CENTER], pts[18])
    assert np.allclose(nui.positions_xyz[NuiSkeletonPosition.HEAD], pts[0])
    assert nui.tracking_states[NuiSkeletonPosition.ANKLE_LEFT] == NuiTrackingState.INFERRED
    assert nui.tracking_states[NuiSkeletonPosition.HIP_CENTER] == NuiTrackingState.TRACKED
    print("[PASS] test_stock_sdk_compat_nui_mapping")


if __name__ == "__main__":
    test_gpu_profile_autodetect()
    test_bayer8z_exact_uyvy3ch_roundtrip()
    test_depth16z_exact_decode()
    test_hardware_profiles_safety_invariants()
    test_osc_encoding()
    test_stock_sdk_compat_nui_mapping()
    print("\nALL 6 KONONECT SDK & CODEC TESTS PASSED!")
