"""Synthetic offline unit tests for Kinect Model 1414 & 1473 Optical Range Mode (`normal`/`near`/`ultra_near`).

Zero live USB hardware and zero GPU touch: mocks PS1080 (1414, 0x00202020 + MT9M112 0x148C + RGB_DIV=5)
and PS1080A6 (1473, 0x00212020 + MT9M114 0x2481 + RGB_DIV=10) command/AHB/I2C behavior directly from
verified FW 5.1.4 dumps and MT9M001 datasheet invariants.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import kinect_turbo_capture as ktc
from kinect_turbo_capture import (
    RANGE_PRESETS,
    KinectTurboCapture,
    build_disparity_to_meters_lut,
    detect_rgb_cmos_sensor,
    read_mt9m112,
)
from kononect.camera import KinectCamera
from overclock_ir_bench import read_ahb, read_mt9m001


class FakePS1080Device:
    """Offline mock of KinectIsoBench emulating Model 1414 (PS1080 + MT9M112) & Model 1473 (PS1080A6 + MT9M114)."""

    def __init__(
        self,
        *,
        model: str = "1414",
        transport: str = "bulk",
        debug_unlocked: bool = True,
        i2c_nack_at_fast_cpu: bool = False,
        i2c_always_fail: bool = False,
        col_start_hw_max: int | None = None,
        initial_pll_n: int = 0x13,
    ) -> None:
        self.model = model
        self.transport = transport
        self.debug_unlocked = debug_unlocked
        self.i2c_nack_at_fast_cpu = i2c_nack_at_fast_cpu
        self.i2c_always_fail = i2c_always_fail
        self.col_start_hw_max = col_start_hw_max

        self.chip_id = 0x00202020 if model == "1414" else 0x00212020
        self.fw_regs: dict[int, int] = {}
        self.ahb: dict[int, int] = {
            0x2A001400: 4,
            0x2A001404: 5 if model == "1414" else 10,  # 1414 FIXED_PARAMS[29]=5 (48 MHz) vs 1473=10 (24 MHz)
            0x2A001408: 5,
            0x2A00141C: 0x00040000 | int(initial_pll_n),
        }
        self.mt9m001: dict[int, int] = {
            0x00: 0x8431,
            0x01: 36,
            0x02: 20,
            0x03: 975,
            0x04: 1279,
            0x05: 19,
            0x06: 74,
            0x07: 2,
            0x09: 0x03E8,
            0x20: 0x1104,
            0x35: 0x0054,
        }
        self.ahb_history: list[tuple[int, int]] = []
        self.i2c_writes: list[tuple[int, int, int, int]] = []
        self.closed = False

    def get_version(self) -> dict[str, int | str]:
        return {
            "err": 0,
            "fw": "5.1.4",
            "chip_id": self.chip_id,
            "chip_id_hex": f"0x{self.chip_id:08x}",
            "fpga": 0x010B if self.model == "1414" else 0x0205,
            "model": self.model,
        }

    def get_endpoint_transports(self) -> dict[int, tuple[str, int]]:
        mps = 1920 if self.transport == "iso" else 512
        return {0x81: (self.transport, mps), 0x82: (self.transport, mps)}

    def write_reg(self, reg: int, val: int) -> int:
        self.fw_regs[reg] = val
        return 0

    def read_reg(self, reg: int) -> tuple[int, int]:
        return 0, self.fw_regs.get(reg, 0)

    def _cpu_mhz(self) -> float:
        n = self.ahb[0x2A00141C] & 0xFFFF
        cdiv = max(1, self.ahb[0x2A001400])
        return 12.0 * (n + 1) / cdiv

    def _ir_mhz(self) -> float:
        n = self.ahb[0x2A00141C] & 0xFFFF
        idiv = max(1, self.ahb[0x2A001408])
        return 12.0 * (n + 1) / idiv

    def send_cmd(self, opcode: int, payload: bytes = b"") -> tuple[int, bytes]:
        if opcode == 0x14:  # READ_AHB (debug-gated)
            if not self.debug_unlocked:
                return 2, b""  # NACK_INVALID_COMMAND
            (addr,) = struct.unpack("<I", payload[:4])
            return 0, struct.pack("<I", self.ahb.get(addr, 0))

        if opcode == 0x15:  # WRITE_AHB (debug-gated)
            if not self.debug_unlocked:
                return 2, b""
            addr, val, mask = struct.unpack("<III", payload[:12])
            assert addr != 0x2A001414, "SAFETY VIOLATION: must never write USB divider 0x2A001414!"
            assert not (0x2A004400 <= addr <= 0x2A004424), "SAFETY VIOLATION: must never write PWM AHB!"
            old = self.ahb.get(addr, 0)
            new_v = (old & ~mask) | (val & mask)
            self.ahb[addr] = new_v
            self.ahb_history.append((addr, new_v))
            # Enforce hardware invariant: whenever PLL > 240 MHz, IR_CLK must NEVER exceed CPU_CLK!
            if (self.ahb[0x2A00141C] & 0xFFFF) > 0x13 and addr in (0x2A001400, 0x2A001408):
                assert self._ir_mhz() <= self._cpu_mhz() + 1e-6, (
                    f"IR_CLK ({self._ir_mhz():.1f} MHz) exceeded CPU_CLK ({self._cpu_mhz():.1f} MHz)!"
                )
            return 0, b""

        if opcode == 0x0A:  # I2C_WRITE (debug-gated)
            if not self.debug_unlocked:
                return 2, b""
            bus, slave = struct.unpack_from("<HH", payload, 0)
            if bus == 0 and slave == 0x5D:
                if self.i2c_always_fail:
                    return 0x0403, b""  # DW_apb_i2c TX_ABRT
                if self.i2c_nack_at_fast_cpu and self._cpu_mhz() > 80.0:
                    return 0x0403, b""  # Simulated high-APB-clock I2C NACK
                reg, hi_b, lo_b = struct.unpack_from("<HHH", payload, 4)
                val16 = ((hi_b & 0xFF) << 8) | (lo_b & 0xFF)
                self.i2c_writes.append((bus, slave, reg, val16))
                if reg == 0x02 and self.col_start_hw_max is not None:
                    val16 = min(val16, self.col_start_hw_max)
                self.mt9m001[reg] = val16
                return 0, b""
            return 0, b""

        if opcode == 0x0B:  # I2C_READ (debug-gated)
            if not self.debug_unlocked:
                return 2, b""
            bus, slave, n_read = struct.unpack_from("<HHH", payload, 0)
            if bus == 0 and slave == 0x5D:
                if self.i2c_always_fail:
                    return 0x0403, b""
                if self.i2c_nack_at_fast_cpu and self._cpu_mhz() > 80.0:
                    return 0x0403, b""
                (reg,) = struct.unpack_from("<H", payload, 6)
                val = self.mt9m001.get(reg, 0)
                words = [(val >> 8) & 0xFF, val & 0xFF][:n_read]
                return 0, struct.pack(f"<{len(words)}H", *words)
            if bus == 1 and slave == 0x48:
                if self.model == "1414" and len(payload) == 8:
                    (reg8,) = struct.unpack_from("<H", payload, 6)
                    val = 0x148C if reg8 == 0x00 else 0
                    words = [(val >> 8) & 0xFF, val & 0xFF][:n_read]
                    return 0, struct.pack(f"<{len(words)}H", *words)
                if self.model == "1473" and len(payload) == 10:
                    r_hi, r_lo = struct.unpack_from("<HH", payload, 6)
                    reg16 = ((r_hi & 0xFF) << 8) | (r_lo & 0xFF)
                    val = 0x2481 if reg16 == 0x0000 else 0
                    words = [(val >> 8) & 0xFF, val & 0xFF][:n_read]
                    return 0, struct.pack(f"<{len(words)}H", *words)
                return 0x0403, b""
            return 0, b""

        if opcode == 0x06:  # SET_MODE
            return 0, b""
        return 0, b""

    def close(self) -> None:
        self.closed = True


def _start_cap_no_threads(cap: KinectTurboCapture, fake_dev: FakePS1080Device) -> None:
    """Run `_start_opened_device` deterministically without spawning libusb/decode threads."""
    cap._b = fake_dev  # type: ignore[assignment]
    with patch("kinect_turbo_capture.time.sleep", return_value=None), patch(
        "kinect_turbo_capture.threading.Thread.start", return_value=None
    ):
        cap._start_opened_device(fake_dev)  # type: ignore[arg-type]


def _stop_cap_no_sleep(cap: KinectTurboCapture) -> None:
    cap._thread = None
    cap._decode_thread = None
    with patch("kinect_turbo_capture.time.sleep", return_value=None):
        cap.stop()


def test_ultra_near_mt9m001_gain_is_datasheet_legal() -> None:
    """Verify ultra_near MT9M001 Reg 0x35 gain is inside the legal datasheet / DEPTH_CMOS LUT range (never 0x40..0x50!)."""
    for mode, cfg in RANGE_PRESETS.items():
        g = int(cfg["gain"])
        is_legal = (0x08 <= g <= 0x20) or (0x51 <= g <= 0x60) or (0x61 <= g <= 0x67)
        assert is_legal, f"{mode}: MT9M001 Reg 0x35 gain 0x{g:04x} falls in invalid gap!"
    u = RANGE_PRESETS["ultra_near"]
    assert u["col_start"] == 68 and u["dcol"] == 48 and u["d_shift"] == 192
    assert int(u["gain"]) == 0x0052 and int(u["exp"]) == 0x01C0


def test_read_mt9m112_and_detect_rgb_sensor_1414_vs_1473() -> None:
    """Verify fixed read_mt9m112 (n_read_bytes=2) returns 0x148C on Model 1414 and 0x2481 on Model 1473."""
    dev14 = FakePS1080Device(model="1414", debug_unlocked=True)
    assert read_mt9m112(dev14, 0x00) == 0x148C  # type: ignore[arg-type]
    assert detect_rgb_cmos_sensor(dev14, kinect_model="1414") == ("MT9M112", 0x148C)  # type: ignore[arg-type]

    dev17 = FakePS1080Device(model="1473", debug_unlocked=True)
    assert detect_rgb_cmos_sensor(dev17, kinect_model="1473") == ("MT9M114", 0x2481)  # type: ignore[arg-type]


def test_locked_stock_1414_no_false_unlock_no_hang() -> None:
    """Locked stock 1414 (READ_AHB -> err=2, read_ahb()==-1) must NOT set debug_unlocked=True or hang in 65516-step ramp!"""
    dev = FakePS1080Device(model="1414", transport="iso", debug_unlocked=False)
    assert read_ahb(dev, 0x2A00141C) == -1  # type: ignore[arg-type]

    cap = KinectTurboCapture(pll_mhz=504, range_mode="ultra_near", depth_compressed=False, rgb_compressed=False)
    _start_cap_no_threads(cap, dev)

    assert cap.kinect_model == "1414"
    assert cap.rgb_sensor == "MT9M112"
    assert cap.debug_unlocked is False
    assert cap._cur_n == 0x13
    assert cap.stock_mode is True
    assert cap.near_mode_supported is False
    assert cap.range_mode == "normal"
    assert cap.active_dcol == 0
    assert dev.ahb_history == [], "Locked stock Kinect must receive ZERO AHB writes!"
    assert cap.set_range_mode("ultra_near") is False
    assert cap.range_mode == "normal"
    _stop_cap_no_sleep(cap)


def test_modded_1414_bulk_ultra_near_startup_hotswitch_and_rdiv5_restore() -> None:
    """Modded 1414 BULK + DEBUG_PARAMS: ultra_near startup, live hot-switch, and exact RGB_DIV=5 + HBlank=19 exit restore."""
    dev = FakePS1080Device(model="1414", transport="bulk", debug_unlocked=True)
    cap = KinectTurboCapture(pll_mhz=504, cpu_div=5, ir_div=6, rgb_div=14, range_mode="ultra_near", depth_compressed=False, rgb_compressed=False)
    _start_cap_no_threads(cap, dev)

    assert cap.kinect_model == "1414"
    assert cap.rgb_sensor == "MT9M112"
    assert cap.debug_unlocked is True
    assert cap.stock_mode is False
    assert cap.near_mode_supported is True
    assert cap.range_mode == "ultra_near"
    assert cap.active_dcol == 48
    assert dev.mt9m001[0x02] == 68
    assert dev.mt9m001[0x09] == 0x01C0
    assert dev.mt9m001[0x35] == 0x0052
    assert cap._orig_rdiv == 5

    # Hot-switch live across normal <-> near <-> ultra_near
    for mode, want_col, want_dcol in [("normal", 20, 0), ("near", 52, 32), ("ultra_near", 68, 48)]:
        assert cap._apply_range_mode_hw(mode) is True  # type: ignore[arg-type]
        assert cap.range_mode == mode
        assert cap.active_dcol == want_dcol
        assert dev.mt9m001[0x02] == want_col
        assert cap.get_latest().dcol == want_dcol

    _stop_cap_no_sleep(cap)
    # Critical 1414 invariant: RGB_DIV must restore to 5 (48 MHz), NOT 1473's 10 (24 MHz)!
    assert dev.ahb[0x2A00141C] == 0x00040013
    assert dev.ahb[0x2A001404] == 5
    assert dev.ahb[0x2A001408] == 5
    assert dev.ahb[0x2A001400] == 4
    assert dev.mt9m001[0x02] == 20
    assert dev.mt9m001[0x05] == 19
    assert dev.mt9m001[0x35] == 0x0054


def test_modded_1473_preserves_rdiv10_restore() -> None:
    """Model 1473 keeps exact RGB_DIV=10 (24 MHz) restore and MT9M114 behavior."""
    dev = FakePS1080Device(model="1473", transport="bulk", debug_unlocked=True)
    cap = KinectTurboCapture(pll_mhz=504, cpu_div=5, ir_div=6, rgb_div=14, range_mode="ultra_near", depth_compressed=False, rgb_compressed=False)
    _start_cap_no_threads(cap, dev)
    assert cap.kinect_model == "1473"
    assert cap.rgb_sensor == "MT9M114"
    assert cap._orig_rdiv == 10
    assert cap.range_mode == "ultra_near"
    assert dev.mt9m001[0x02] == 68
    _stop_cap_no_sleep(cap)
    assert dev.ahb[0x2A001404] == 10
    assert dev.ahb[0x2A001400] == 4


def test_debug_unlocked_1414_at_240mhz_stock_profile_supports_ultra_near() -> None:
    """Unlocked 1414 running 'stock' 240 MHz profile or ISO+DEBUG_PARAMS must support Optical Near / Ultra Near Mode!"""
    for transport in ("bulk", "iso"):
        dev = FakePS1080Device(model="1414", transport=transport, debug_unlocked=True)
        cam = KinectCamera(profile="stock", range_mode="ultra_near")
        _start_cap_no_threads(cam._cap, dev)

        assert cam.stock_mode is True
        assert cam.near_mode_supported is True
        assert cam._cap.range_mode == "ultra_near"
        assert cam.active_dcol == 48
        assert dev.mt9m001[0x02] == 68
        assert dev.ahb[0x2A00141C] == 0x00040013  # Zero PLL overclocking!

        assert cam.set_range_mode("near") is True
        assert cam._cap._pending_mode == "near"
        assert cam._cap._apply_range_mode_hw("near") is True
        assert dev.mt9m001[0x02] == 52
        assert cam.active_dcol == 32

        _stop_cap_no_sleep(cam._cap)
        assert dev.mt9m001[0x02] == 20  # Restored cleanly on stop!


def test_high_pll_i2c_nack_triggers_safe_apb_slowdown_and_succeeds() -> None:
    """If 1414 DW_apb_i2c NACKs at overclocked CPU_CLK (>80 MHz), retry slows IR_DIV->CPU_DIV safely and verifies ColStart=68."""
    dev = FakePS1080Device(model="1414", transport="bulk", debug_unlocked=True, i2c_nack_at_fast_cpu=True)
    cap = KinectTurboCapture(pll_mhz=504, cpu_div=5, ir_div=6, rgb_div=14, range_mode="normal", depth_compressed=False, rgb_compressed=False)
    _start_cap_no_threads(cap, dev)
    assert cap.range_mode == "normal"
    want_cdiv = cap.cpu_div  # 5 with numba, 6 when _no_numba_clamped
    want_idiv = cap.ir_div   # 6 with numba, 7 when _no_numba_clamped
    assert dev.ahb[0x2A001400] == want_cdiv
    assert dev.ahb[0x2A001408] == want_idiv

    with patch("kinect_turbo_capture.time.sleep", return_value=None):
        ok = cap._apply_range_mode_hw("ultra_near")
    assert ok is True
    assert cap.range_mode == "ultra_near"
    assert cap.active_dcol == 48
    assert dev.mt9m001[0x02] == 68
    assert read_mt9m001(dev, 0x02) == -1  # Back at overclocked CPU_CLK (NACKs fast probe as expected)
    assert dev.ahb[0x2A001400] == want_cdiv  # Restored!
    assert dev.ahb[0x2A001408] == want_idiv  # Restored!
    _stop_cap_no_sleep(cap)


def test_1414_ungraceful_overclock_recovery_restores_rdiv5_and_laser_toggle_reapplies_ultra_near() -> None:
    """Recovering a 1414 left at 504 MHz restores RGB_DIV=5 (not 10!), and set_ir_laser(True) re-applies ultra_near."""
    dev = FakePS1080Device(model="1414", transport="bulk", debug_unlocked=True, initial_pll_n=0x29)
    dev.ahb[0x2A001404] = 14
    dev.ahb[0x2A001408] = 6
    dev.ahb[0x2A001400] = 5
    cap = KinectTurboCapture(pll_mhz=240, range_mode="ultra_near", depth_compressed=False, rgb_compressed=False)
    _start_cap_no_threads(cap, dev)

    assert dev.ahb[0x2A00141C] == 0x00040013  # Ramped safely down to 240 MHz!
    assert dev.ahb[0x2A001404] == 5           # Restored to 1414 stock 48 MHz (RGB_DIV=5), NOT 1473's 10!
    assert cap.near_mode_supported is True
    assert cap.range_mode == "ultra_near"
    assert dev.mt9m001[0x02] == 68

    # Laser OFF -> simulated reset of MT9M001 ColStart -> Laser ON must re-apply ultra_near even in 240 MHz stock_mode!
    with patch("kinect_turbo_capture.time.sleep", return_value=None):
        assert cap.set_ir_laser(False, fast_gate=False) is True
        dev.mt9m001[0x02] = 20
        assert cap.set_ir_laser(True, fast_gate=False) is True
    assert dev.mt9m001[0x02] == 68
    assert cap.active_dcol == 48
    _stop_cap_no_sleep(cap)
    assert dev.mt9m001[0x02] == 20


def test_persistent_i2c_failure_never_corrupts_range_mode_or_lut() -> None:
    """If MT9M001 I2C persistently fails, range_mode & LUT stay unchanged (no silent d_shift=192 corruption!)."""
    dev = FakePS1080Device(model="1414", transport="bulk", debug_unlocked=True)
    cap = KinectTurboCapture(pll_mhz=504, range_mode="near", depth_compressed=False, rgb_compressed=False)
    _start_cap_no_threads(cap, dev)
    assert cap.range_mode == "near"
    assert cap.active_dcol == 32
    lut_before = cap._active_lut

    dev.i2c_always_fail = True
    with patch("kinect_turbo_capture.time.sleep", return_value=None):
        ok = cap._apply_range_mode_hw("ultra_near")
    assert ok is False
    assert cap.range_mode == "near"
    assert cap.active_dcol == 32
    assert cap._active_lut is lut_before
    assert dev.mt9m001[0x02] == 52
    _stop_cap_no_sleep(cap)


def test_hardware_col_start_clamp_recalibrates_lut_and_dcol() -> None:
    """If an MT9M001 silicon rev clamps Reg 0x02 (e.g., max 56 -> dcol=36), LUT and FramePacket.dcol auto-calibrate accurately."""
    dev = FakePS1080Device(model="1414", transport="bulk", debug_unlocked=True, col_start_hw_max=56)
    cap = KinectTurboCapture(pll_mhz=504, range_mode="ultra_near", depth_compressed=False, rgb_compressed=False)
    _start_cap_no_threads(cap, dev)

    assert cap.range_mode == "ultra_near"
    assert dev.mt9m001[0x02] == 56
    assert cap.active_dcol == 36  # 56 - 20
    assert cap.get_latest().dcol == 36
    expected_lut = build_disparity_to_meters_lut(4 * 36)
    assert np.array_equal(cap._active_lut, expected_lut)
    _stop_cap_no_sleep(cap)


def test_disparity_lut_ultra_near_metric_accuracy() -> None:
    """Verify build_disparity_to_meters_lut(192) recovers accurate metric Z across 0.28 m .. 2.0 m."""
    lut_norm = build_disparity_to_meters_lut(0)
    lut_near = build_disparity_to_meters_lut(128)
    lut_ultra = build_disparity_to_meters_lut(192)

    # At z = 1.0 m: d_true ~= 759 -> d_hw = 759 (normal), 887 (near), 951 (ultra_near)
    assert abs(float(lut_norm[759]) - 1.0) < 0.005
    assert abs(float(lut_near[759 + 128]) - 1.0) < 0.005
    assert abs(float(lut_ultra[759 + 192]) - 1.0) < 0.005

    # Ultra-near unlocks close-range z ~= 0.28 m (d_true ~= -78 -> d_hw = 114) where normal mode is impossible!
    assert abs(float(lut_ultra[114]) - 0.28) < 0.005
    assert float(lut_ultra[2047]) == 0.0
    assert float(lut_ultra[0]) == 0.0


def test_depth_enable_0x000d_transient_retry_recovers_without_soft_reboot() -> None:
    """Transient PS1080 0x000D (NACK_NOT_READY) on 0x0006=2 retries twice (0.15s, 0.35s) and recovers cleanly."""
    dev = FakePS1080Device(model="1414", transport="bulk", debug_unlocked=True)
    enable_calls = [0]
    orig_write_reg = dev.write_reg

    def flaky_write_reg(reg: int, val: int) -> int:
        if reg == 0x0006 and val == 0x0002:
            enable_calls[0] += 1
            if enable_calls[0] <= 2:
                return 0x000D
        return orig_write_reg(reg, val)

    dev.write_reg = flaky_write_reg  # type: ignore[method-assign]
    sleeps: list[float] = []
    cap = KinectTurboCapture(pll_mhz=504, range_mode="ultra_near", depth_compressed=False, rgb_compressed=False)
    cap._b = dev  # type: ignore[assignment]
    with patch("kinect_turbo_capture.time.sleep", side_effect=lambda s: sleeps.append(float(s))), patch(
        "kinect_turbo_capture.threading.Thread.start", return_value=None
    ):
        cap._start_opened_device(dev)  # type: ignore[arg-type]

    assert enable_calls[0] == 3  # 1 initial + 2 retries succeeded on attempt 3
    assert 0.15 in sleeps and 0.35 in sleeps
    assert cap.range_mode == "ultra_near"
    assert dev.mt9m001[0x02] == 68
    _stop_cap_no_sleep(cap)


def test_depth_enable_0x000d_persistent_raises_emitter_latch_after_retries() -> None:
    """Persistent 0x000D across initial + 2 retries raises KINECT_EMITTER_LATCH with 12V power brick diagnostics."""
    from kononect.kinect_errors import KinectIOError

    dev = FakePS1080Device(model="1414", transport="bulk", debug_unlocked=True)
    enable_calls = [0]
    orig_write_reg = dev.write_reg

    def stuck_write_reg(reg: int, val: int) -> int:
        if reg == 0x0006 and val == 0x0002:
            enable_calls[0] += 1
            return 0x000D
        return orig_write_reg(reg, val)

    dev.write_reg = stuck_write_reg  # type: ignore[method-assign]
    sleeps: list[float] = []
    cap = KinectTurboCapture(pll_mhz=504, range_mode="normal", depth_compressed=False, rgb_compressed=False)
    cap._b = dev  # type: ignore[assignment]
    raised: KinectIOError | None = None
    try:
        with patch("kinect_turbo_capture.time.sleep", side_effect=lambda s: sleeps.append(float(s))), patch(
            "kinect_turbo_capture.threading.Thread.start", return_value=None
        ):
            cap._start_opened_device(dev)  # type: ignore[arg-type]
    except KinectIOError as exc:
        raised = exc

    assert raised is not None
    assert raised.code == "KINECT_EMITTER_LATCH"
    assert enable_calls[0] == 3
    assert sleeps[:2] == [0.15, 0.35]


def test_start_0x000d_soft_reboot_uses_adaptive_reenum_polling() -> None:
    """After OP 0x06(4) soft-reboot, start() settles 2.5s then polls list_kinect_devices() up to 7.0s instead of fixed 3.8s."""
    dev_stuck = FakePS1080Device(model="1414", transport="bulk", debug_unlocked=True)
    soft_reboots = [0]
    orig_wr = dev_stuck.write_reg
    orig_sc = dev_stuck.send_cmd

    def stuck_wr(reg: int, val: int) -> int:
        if reg == 0x0006 and val == 0x0002:
            return 0x000D
        return orig_wr(reg, val)

    def track_sc(opcode: int, payload: bytes = b"") -> tuple[int, bytes]:
        if opcode == 0x06 and payload == struct.pack("<H", 4):
            soft_reboots[0] += 1
        return orig_sc(opcode, payload)

    dev_stuck.write_reg = stuck_wr  # type: ignore[method-assign]
    dev_stuck.send_cmd = track_sc  # type: ignore[method-assign]
    dev_fresh = FakePS1080Device(model="1414", transport="bulk", debug_unlocked=True)
    created = [dev_stuck, dev_fresh]

    fake_clock = [100.0]
    sleeps: list[float] = []
    poll_responses = [
        [],                                                            # Still rebooting at 2.50s
        [{"bus": 1, "address": 35, "status": "busy", "open_rc": -6}],  # Still initializing at 2.75s
        [{"bus": 1, "address": 36, "status": "ok", "open_rc": 0}],     # Ready at 3.00s!
    ]
    poll_idx = [0]

    def fake_sleep(s: float) -> None:
        sleeps.append(float(s))
        fake_clock[0] += float(s)

    def fake_list_kinects() -> list[dict[str, Any]]:
        i = min(poll_idx[0], len(poll_responses) - 1)
        poll_idx[0] += 1
        return poll_responses[i]

    cap = KinectTurboCapture(pll_mhz=504, range_mode="ultra_near", depth_compressed=False, rgb_compressed=False)
    with patch("kinect_turbo_capture.KinectIsoBench", side_effect=lambda **kw: created.pop(0)), patch(
        "kinect_turbo_capture.list_kinect_devices", side_effect=fake_list_kinects
    ), patch("kinect_turbo_capture.time.sleep", side_effect=fake_sleep), patch(
        "kinect_turbo_capture.time.perf_counter", side_effect=lambda: fake_clock[0]
    ), patch("kinect_turbo_capture.threading.Thread.start", return_value=None):
        cap.start()

    assert soft_reboots[0] == 1
    assert dev_stuck.closed is True
    assert poll_idx[0] == 3
    assert 2.5 in sleeps  # Initial 2.5s settle before polling
    assert 3.8 not in sleeps  # Old fixed 3.8s sleep replaced!
    assert cap.range_mode == "ultra_near"
    assert dev_fresh.mt9m001[0x02] == 68
    _stop_cap_no_sleep(cap)

    # Also verify _wait_for_reenum cleanly respects the 7.0s timeout ceiling when device never returns!
    fake_clock2 = [200.0]
    sleeps2: list[float] = []
    with patch("kinect_turbo_capture.list_kinect_devices", return_value=[]), patch(
        "kinect_turbo_capture.time.sleep",
        side_effect=lambda s: (sleeps2.append(float(s)), fake_clock2.__setitem__(0, fake_clock2[0] + float(s))),
    ), patch("kinect_turbo_capture.time.perf_counter", side_effect=lambda: fake_clock2[0]):
        ok_re = cap._wait_for_reenum(initial_settle_s=2.5, max_total_s=7.0, poll_s=0.5)
    assert ok_re is False
    assert abs((fake_clock2[0] - 200.0) - 7.0) < 1e-6


def test_0x000d_error_diagnostics_mention_latch_not_ready_and_12v_green_led() -> None:
    """KINECT_EMITTER_LATCH (0x000D) message covers both safety latch / NACK_NOT_READY and 12V solid green LED check."""
    from kononect.kinect_errors import KinectIOError, diagnose_ps1080_protocol_error

    err = diagnose_ps1080_protocol_error(0x03, err_code=0x000D, reason="failed to enable Depth stream (0x0006=2)")
    msg = str(err)
    assert isinstance(err, KinectIOError)
    assert err.code == "KINECT_EMITTER_LATCH"
    assert "0x000D" in msg
    assert "EMITTER_SAFETY_LATCH" in msg
    assert "NACK_NOT_READY" in msg
    assert "12V" in msg
    assert "solid green" in msg.lower()
    assert "5V" in msg
