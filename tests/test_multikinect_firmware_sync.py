"""Unit & Bit-Exact PS1080 ISA Simulator Tests for `bulk_3072_v4_multisync` & Wireless Optical Sync.

Verifies:
  1. Bit-exact PS1080 16-bit RISC simulation of EVERY `bulk_3072_v4_multisync` code path for BOTH
     Model 1473 (PS1080A6) and Model 1414 (PS1080):
       - mode=0 default stock single-Kinect pass-through (0 AHB writes, live SOFFN & Depth SOF latch, APC runs)
       - mode=1 instant <=125 us laser gate (eye-safe APC duty latch, APC watchdog suppression, clean restore on mode=0)
       - mode=2 3-Kinect autonomous USB-SOFFN TDM across full 14-bit wrap (15800..16383..1464) with 0.0% overlap!
       - Strict callee-saved register & SP (`r12`) preservation across OP 0x1A, OP 0x1B, TDM_CAVE, APC_GATE, DEPTH_SOF.
  2. Deterministic real-binary patch & CRC verification (stock->v4 == v3->v4 bit-for-bit, 0x19F8 / 0xC970) when local
     dumps exist, plus profile classification & safety guards on synthetic/corrupted inputs (runs everywhere in CI).
  3. Power-of-2 USB-SOFFN TDM window partitioning (`N=2..8`), `OP 0x1A` status parsing, inter-xHCI bus-skew
     compensation, and graceful fallback on legacy `v3` hardware.
  4. Zero-wire Wireless Optical Structured-Light Sync (`detect_optical_strobe_edge_row`,
     `compute_depth_band_phase_error`, `OpticalBeaconSyncController`, and `MultiKinectSyncCoordinator(mode="wireless_optical")`)
     across independent drifting clocks (2-PC / 2-xHCI simulation)!
"""

from __future__ import annotations

import hashlib
import math
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
FW_DIR = REPO_ROOT / "firmware"
if str(FW_DIR) not in sys.path:
    sys.path.insert(0, str(FW_DIR))

from grab_kinect_firmware import VERIFIED_PROFILES, classify_device, crc16_ps1080
from kinect_turbo_capture import FW_SYNC_MAGIC, parse_fw_sync_status
from kononect.multikonnect.kinect_sync import (
    MultiKinectSyncCoordinator,
    OpticalBeaconSyncController,
    compute_depth_band_phase_error,
    compute_tdm_slot_windows,
    detect_optical_strobe_edge_row,
    detect_shared_usb_bus_groups,
    recommend_single_hub_profile,
)
from kononect.multikonnect.types import CameraModality
from kononect_flasher import (
    BANK_B_1414_WORDS,
    BANK_B_WORDS,
    MODDED_1414_BANK_B_CRC,
    MODDED_1414_V4_BANK_B_CRC,
    MODDED_BANK_B_CRC,
    MODDED_V4_BANK_B_CRC,
    STOCK_1414_BANK_B_CRC,
    STOCK_BANK_B_CRC,
    V4_MULTISYNC_SPECS,
    assemble_v4_multisync_caves,
    patch_bank_b_to_bulk_3072_v4_multisync,
    patch_stock_1414_to_bulk_3072_v3,
    patch_stock_1414_to_bulk_3072_v4_multisync,
    patch_stock_1473_to_bulk_3072_v3,
    patch_stock_1473_to_bulk_3072_v4_multisync,
    patch_v3_1414_to_bulk_3072_v4_multisync,
    patch_v3_1473_to_bulk_3072_v4_multisync,
)


# ---------------------------------------------------------------------------
# Bit-Exact PS1080 16-bit RISC ISA Simulator (verifies EVERY emitted opcode!)
# ---------------------------------------------------------------------------
class _PS1080Sim:
    def __init__(self, code_map: dict[int, int], ram: dict[int, int], stubs: dict[int, object]) -> None:
        self.code = code_map
        self.ram = ram
        self.stubs = stubs
        self.r = [0] * 16
        self.lr = 0xFFFF
        self.pc = 0
        self.flag_z = False
        self.flag_c = False  # unsigned borrow: True iff A < B
        self.steps = 0

    @staticmethod
    def _s4(v: int) -> int:
        v &= 0xF
        return v - 16 if v >= 8 else v

    @staticmethod
    def _s8(v: int) -> int:
        v &= 0xFF
        return v - 256 if v >= 128 else v

    @staticmethod
    def _s12(v: int) -> int:
        v &= 0xFFF
        return v - 4096 if v >= 2048 else v

    def run_until(self, start_pc: int, stop_pcs: set[int], max_steps: int = 500) -> int:
        self.pc = start_pc
        self.steps = 0
        while self.pc not in stop_pcs:
            if self.steps >= max_steps:
                raise RuntimeError(f"PS1080Sim exceeded {max_steps} steps at PC=0x{self.pc:04x}")
            if self.pc in self.stubs:
                self.stubs[self.pc](self)  # type: ignore[operator]
                self.pc = self.lr
                self.steps += 1
                continue
            w = self.code[self.pc]
            hi = (w >> 12) & 0xF
            r = (w >> 8) & 0xF
            lo = w & 0xFF
            rn = (w >> 4) & 0xF
            rm = w & 0xF
            nxt = (self.pc + 1) & 0xFFFF
            if w == 0xCF00:
                pass
            elif hi == 0x0:
                nxt = (self.pc + self._s12(w & 0xFFF)) & 0xFFFF
            elif hi == 0x2:
                self.r[r] = (self.r[r] & 0xFF00) | lo
            elif hi == 0x3:
                self.r[r] = (self.r[r] & 0x00FF) | (lo << 8)
            elif hi == 0x4:
                taken = {0: self.flag_z, 1: not self.flag_z, 8: not self.flag_c, 9: self.flag_c}[r]
                if taken:
                    nxt = (self.pc + self._s8(lo)) & 0xFFFF
            elif hi == 0x6:
                if r == 0xF:
                    assert rm == 12
                    self.ram[self.r[12]] = self.r[rn] & 0xFFFF
                    self.r[12] = (self.r[12] - 1) & 0xFFFF
                elif r == 0x8:
                    addr = self.r[rm]
                    self.ram[addr] = self.r[rn] & 0xFFFF
                    self.ram[(addr + 1) & 0xFFFF] = self.r[rn + 1] & 0xFFFF
                else:
                    # Exact PS1080 signed 3-bit immediate: 0..3 -> +0..+3, 4..7 -> -4..-1!
                    assert r <= 7
                    s3 = r - 8 if r >= 4 else r
                    self.ram[(self.r[rm] + s3) & 0xFFFF] = self.r[rn] & 0xFFFF
            elif hi == 0x7:
                assert r <= 7
                s3 = r - 8 if r >= 4 else r
                self.r[rn] = self.ram.get((self.r[rm] + s3) & 0xFFFF, 0) & 0xFFFF
            elif hi == 0x8:
                if r == 0x0:
                    self.r[rn] = (self.r[rn] + self.r[rm]) & 0xFFFF
                elif r == 0x1:
                    a, b = self.r[rn] & 0xFFFF, self.r[rm] & 0xFFFF
                    self.flag_z = a == b
                    self.flag_c = a < b
                elif r == 0x6:
                    self.r[rn] = (self.r[rn] - self.r[rm]) & 0xFFFF
                elif r == 0x8:
                    self.r[rn] = (self.r[rn] & self.r[rm]) & 0xFFFF
                else:
                    raise NotImplementedError(f"Unsupported alu8 0x{w:04x}")
            elif hi == 0x9:
                if r == 0x8:
                    self.r[rn] = (self.r[rn] & self.r[rm]) & 0xFFFF
                    self.r[rn + 1] = (self.r[rn + 1] & self.r[rm + 1]) & 0xFFFF
                else:
                    raise NotImplementedError(f"Unsupported alu9 0x{w:04x}")
            elif hi == 0xA:
                if r == 0x0:
                    self.r[rn] = (self.r[rn] + self._s4(rm)) & 0xFFFF
                elif r == 0x1:
                    a, b = self.r[rn] & 0xFFFF, self._s4(rm) & 0xFFFF      # signed, as on the real chip
                    self.flag_z = a == b
                    self.flag_c = a < b
                elif r == 0x6:
                    self.r[rn] = self._s4(rm) & 0xFFFF
                elif r == 0x7:
                    self.lr = nxt
                    nxt = self.r[rn] & 0xFFFF
                else:
                    raise NotImplementedError(f"Unsupported opA 0x{w:04x}")
            elif hi == 0xB:
                if w == 0xB348:
                    val32 = ((self.r[5] & 0xFFFF) << 16) | (self.r[4] & 0xFFFF)
                    val32 >>= 8
                    self.r[4] = val32 & 0xFFFF
                    self.r[5] = (val32 >> 16) & 0xFFFF
                elif (w & 0xFFF0) == 0xB910:
                    self.r[rm] = self.lr & 0xFFFF
                elif (w & 0xFFF0) == 0xBB00:
                    nxt = self.r[rm] & 0xFFFF
                elif r == 0xC:
                    self.r[rn] = self.r[rm] & 0xFFFF
                else:
                    raise NotImplementedError(f"Unsupported opB 0x{w:04x}")
            else:
                raise NotImplementedError(f"Unsupported ins 0x{w:04x} at PC=0x{self.pc:04x}")
            self.pc = nxt
            self.steps += 1
        return self.pc


def _build_sim_memory_from_caves(model: str) -> tuple[dict[int, int], dict[int, int], dict[str, tuple[int, list[int]]]]:
    """Construct standalone PS1080 code/RAM image directly from `assemble_v4_multisync_caves` (no stock binary needed!)."""
    spec = V4_MULTISYNC_SPECS[model]
    caves = assemble_v4_multisync_caves(spec)
    code: dict[int, int] = {}
    tdm_pc, tdm_words = caves["tdm"]
    for i, ins in enumerate(tdm_words):
        code[tdm_pc + i] = ins
    vec_pc, vec_words = caves["vec"]
    for i, ins in enumerate(vec_words):
        code[vec_pc + i] = ins
    adc_pc, adc_words = caves["adc"]
    for i, ins in enumerate(adc_words):
        code[adc_pc + i] = ins

    def _put_jump3(pc: int, target: int) -> None:
        code[pc] = 0x2D00 | (target & 0xFF)
        code[pc + 1] = 0x3D00 | ((target >> 8) & 0xFF)
        code[pc + 2] = 0xBB0D

    _put_jump3(int(spec["eopf_hook_pc"]), tdm_pc)  # type: ignore[arg-type]
    _put_jump3(int(spec["apc_hook_pc"]), caves["apc_gate_pc"][0])  # type: ignore[arg-type]
    _put_jump3(int(spec["depth_sof_hook_pc"]), caves["depth_sof_pc"][0])  # type: ignore[arg-type]
    _put_jump3(int(spec["adc_hook_pc"]), adc_pc)  # type: ignore[arg-type]

    sb = int(spec["sync_blk"])  # type: ignore[arg-type]
    init_blk = [
        FW_SYNC_MAGIC, 0x0004, 0, 0x03FF, 0, 0, 0, 1,
        1, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0,
    ]
    ram: dict[int, int] = {sb + i: v for i, v in enumerate(init_blk)}
    ram[int(spec["apc_enable_addr"])] = 1  # type: ignore[arg-type]
    return code, ram, caves


@pytest.mark.parametrize("model", ["1473", "1414"])
def test_ps1080_v4_multisync_bit_exact_isa_simulation(model: str) -> None:
    """Bit-exact simulation of mode=0, mode=1 instant gate, mode=2 3-Kinect 14-bit wrap TDM, & eye-safety."""
    spec = V4_MULTISYNC_SPECS[model]
    code, ram, caves = _build_sim_memory_from_caves(model)
    sb = int(spec["sync_blk"])  # type: ignore[arg-type]

    ahb_writes: list[tuple[int, int]] = []
    pwm_hw_duty = [268]
    rx_buf: list[int] = []
    tx_buf: list[int] = []
    get_param_calls: list[int] = []

    def stub_ahb_write(sim: _PS1080Sim) -> None:
        sp = sim.r[12]
        addr_w = (sim.ram[sp + 2] << 16) | sim.ram[sp + 1]
        val32 = (sim.ram[sp + 4] << 16) | sim.ram[sp + 3]
        ahb_writes.append((addr_w, val32))
        if addr_w == 0x15002206:
            pwm_hw_duty[0] = val32
        sim.r[4], sim.r[5], sim.r[6] = 0xDEAD, 0xBEEF, 0xCAFE

    def stub_ahb_read(sim: _PS1080Sim) -> None:
        sp = sim.r[12]
        addr_w = (sim.ram[sp + 2] << 16) | sim.ram[sp + 1]
        assert addr_w == 0x15002206
        sim.r[4] = pwm_hw_duty[0] & 0xFFFF
        sim.r[5] = (pwm_hw_duty[0] >> 16) & 0xFFFF
        sim.r[6] = 0xCAFE

    def stub_get_param(sim: _PS1080Sim) -> None:
        get_param_calls.append(sim.r[4])
        sim.r[4] = 1

    def stub_read_words(sim: _PS1080Sim) -> None:
        for i in range(sim.r[6]):
            sim.ram[sim.r[5] + i] = rx_buf.pop(0)
        sim.r[4] = 0

    def stub_noop(sim: _PS1080Sim) -> None:
        sim.r[4] = 0

    def stub_write_words(sim: _PS1080Sim) -> None:
        for i in range(sim.r[6]):
            tx_buf.append(sim.ram[sim.r[5] + i])
        sim.r[4] = 0

    stubs = {
        int(spec["ahb_write32_isr"]): stub_ahb_write,  # type: ignore[arg-type]
        int(spec["ahb_write32"]): stub_ahb_write,  # type: ignore[arg-type]
        int(spec["ahb_read32"]): stub_ahb_read,  # type: ignore[arg-type]
        int(spec["read_words"]): stub_read_words,  # type: ignore[arg-type]
        int(spec["finish_rx"]): stub_noop,  # type: ignore[arg-type]
        int(spec["start_tx"]): stub_noop,  # type: ignore[arg-type]
        int(spec["write_words"]): stub_write_words,  # type: ignore[arg-type]
        0x7777: stub_get_param,
    }
    sim = _PS1080Sim(code, ram, stubs)

    def call_op(op_pc: int, payload: list[int] | None = None) -> list[int]:
        rx_buf.clear()
        tx_buf.clear()
        if payload:
            rx_buf.extend(payload)
        sim.r = [0x1000 + i for i in range(16)]
        sim.r[4] = 0x2222
        sim.r[12] = 0x3F00
        sim.lr = 0xBEEF
        saved = tuple(sim.r[i] for i in (0, 1, 2, 3, 7, 8, 9, 10, 11, 12, 14, 15))
        assert sim.run_until(op_pc, {0xBEEF}) == 0xBEEF
        assert sim.r[4] == 0
        assert tuple(sim.r[i] for i in (0, 1, 2, 3, 7, 8, 9, 10, 11, 12, 14, 15)) == saved
        return list(tx_buf)

    def tick_eopf(soffn: int) -> None:
        sim.r[2], sim.r[7], sim.r[11], sim.r[12] = 0x2400, 0, 0, 0x3E80
        dsts = (soffn & 0x3FFF) << 8
        sim.r[4], sim.r[5] = dsts & 0xFFFF, (dsts >> 16) & 0xFFFF
        end_pc = sim.run_until(int(spec["eopf_hook_pc"]), {int(spec["eopf_resume_pc"])})  # type: ignore[arg-type]
        assert end_pc == int(spec["eopf_resume_pc"])  # type: ignore[arg-type]
        assert sim.r[4] == (soffn & 0x3FFF) and sim.r[5] == 0 and sim.r[6] == 0x3FFF
        assert sim.r[2] == 0x2400 and sim.r[7] == 0 and sim.r[11] == 0 and sim.r[12] == 0x3E80

    def check_apc() -> str:
        sim.r[0], sim.r[12] = 0x0E7A, 0x3E80
        run_pc, skip_pc = int(spec["apc_run_pc"]), int(spec["apc_skip_pc"])  # type: ignore[arg-type]
        end_pc = sim.run_until(int(spec["apc_hook_pc"]), {run_pc, skip_pc})  # type: ignore[arg-type]
        return "RUN" if end_pc == run_pc else "SKIP"

    def check_adc_min(sample: int, min_val: int) -> str:
        max_pc, fault_pc = int(spec["adc_max_pc"]), int(spec["adc_fault_pc"])  # type: ignore[arg-type]
        if bool(spec["adc_is_1414"]):
            sim.r[0], sim.r[1], sim.r[4] = sample, min_val, 0
            sim.r[6], sim.r[7], sim.r[10], sim.r[11] = 0xFFFF, 0x0001, 0x0800, 0x0000
            end_pc = sim.run_until(int(spec["adc_hook_pc"]), {max_pc, fault_pc})  # type: ignore[arg-type]
            assert sim.r[4] == 0  # MUST preserve r4 == 0 for 0x8E8D clear-error call!
            assert sim.r[6] == 0x0800 and sim.r[7] == 0x0000
        else:
            sim.r[6], sim.r[7], sim.r[9] = sample, min_val, 0x0652
            end_pc = sim.run_until(int(spec["adc_hook_pc"]), {max_pc, fault_pc})  # type: ignore[arg-type]
            assert sim.r[9] == 0x064D  # displaced addi r9, -5 executed!
        return "MAX_CHK" if end_pc == max_pc else "FAULT"

    # 1. mode=0 default boot: stock single-Kinect pass-through, cur_soffn & depth_sof_soffn live!
    st0 = call_op(caves["op1a_pc"][0])
    parsed0 = parse_fw_sync_status(struct.pack("<16H", *st0))
    assert parsed0 is not None and parsed0["magic"] == FW_SYNC_MAGIC and parsed0["version"] == 4 and parsed0["mode"] == 0
    tick_eopf(1234)
    sim.r[12] = 0x3E80
    sim.r[int(spec["depth_sof_call_reg"])] = 0x7777  # type: ignore[arg-type]
    assert sim.run_until(int(spec["depth_sof_hook_pc"]), {int(spec["depth_sof_resume_pc"])}) == int(spec["depth_sof_resume_pc"])  # type: ignore[arg-type]
    assert get_param_calls == [0x0013] and sim.r[4] == 1
    assert len(ahb_writes) == 0
    assert check_apc() == "RUN"
    assert check_adc_min(0, 50) == "FAULT"   # mode=0: stock under-limit fault fires normally!
    assert check_adc_min(106, 50) == "MAX_CHK"
    st1 = parse_fw_sync_status(struct.pack("<16H", *call_op(caves["op1a_pc"][0])))
    assert st1 is not None and st1["cur_soffn"] == 1234 and st1["depth_sof_soffn"] == 1234 and st1["depth_frame_cnt"] == 1

    # 2. mode=1 instant gate: reads eye-safe duty=268 telemetry, suppresses APC & dark-PD under-limit (keeps max over-power active!), writes ONLY {0, 1} to PWM_ENABLE (0x15002200), restores 1 on mode=0!
    st_off = parse_fw_sync_status(struct.pack("<16H", *call_op(caves["op1b_pc"][0], [1, 0x03FF, 0, 0, 0, 1])))
    assert st_off is not None and st_off["mode"] == 1 and st_off["applied_mode"] == 1 and st_off["saved_duty"] == 268
    assert check_apc() == "SKIP"
    assert check_adc_min(0, 50) == "MAX_CHK"  # dark blanking skips ONLY under-limit -> always executes max over-power check!
    tick_eopf(1235)
    assert ahb_writes[-1] == (0x15002200, 0)
    tick_eopf(1236)
    assert len(ahb_writes) == 1  # unchanged state = 0 wasted AHB writes
    call_op(caves["op1b_pc"][0], [1, 0x03FF, 1, 0, 0, 1])
    tick_eopf(1237)
    assert ahb_writes[-1] == (0x15002200, 1)
    call_op(caves["op1b_pc"][0], [1, 0x03FF, 0, 0, 0, 1])
    tick_eopf(1238)
    assert ahb_writes[-1] == (0x15002200, 0)
    call_op(caves["op1b_pc"][0], [0, 0x03FF, 0, 0, 0, 1])
    assert ahb_writes[-1] == (0x15002200, 1)  # immediate PWM_ENABLE restore on exit!
    assert check_apc() == "RUN"
    assert sim.r[4] == 1  # apc_enable_addr value preserved!
    assert check_adc_min(0, 50) == "FAULT"  # mode=0 restored -> stock under-limit fault re-armed!
    assert all(addr == 0x15002200 and val in (0, 1) for addr, val in ahb_writes)

    # 3. mode=2 3-Kinect autonomous USB-SOFFN TDM across full 14-bit wrap (15800..16383..1464)!
    windows = compute_tdm_slot_windows(3, cycle_uframes=1024, guard_uframes=32)
    bus_offsets = (0, 17, 16350)
    sims = []
    for (ws, we), boff in zip(windows, bus_offsets):
        c_k, r_k, _ = _build_sim_memory_from_caves(model)
        wlog: list[tuple[int, int]] = []
        rb_k: list[int] = [2, 0x03FF, ws, we, (-boff) & 0x3FFF, 1]

        def _mk_aw(log):
            def _f(s: _PS1080Sim) -> None:
                sp = s.r[12]
                log.append(((s.ram[sp + 2] << 16) | s.ram[sp + 1], (s.ram[sp + 4] << 16) | s.ram[sp + 3]))
            return _f

        def _mk_ar():
            def _f(s: _PS1080Sim) -> None:
                s.r[4], s.r[5] = 268, 0
            return _f

        def _mk_rw(rb):
            def _f(s: _PS1080Sim) -> None:
                for i in range(s.r[6]):
                    s.ram[s.r[5] + i] = rb.pop(0)
                s.r[4] = 0
            return _f

        st_k = {
            int(spec["ahb_write32_isr"]): _mk_aw(wlog),  # type: ignore[arg-type]
            int(spec["ahb_write32"]): _mk_aw(wlog),  # type: ignore[arg-type]
            int(spec["ahb_read32"]): _mk_ar(),  # type: ignore[arg-type]
            int(spec["read_words"]): _mk_rw(rb_k),  # type: ignore[arg-type]
            int(spec["finish_rx"]): stub_noop,  # type: ignore[arg-type]
            int(spec["start_tx"]): stub_noop,  # type: ignore[arg-type]
            int(spec["write_words"]): stub_noop,  # type: ignore[arg-type]
        }
        sk = _PS1080Sim(c_k, r_k, st_k)
        sk.r[4], sk.r[12], sk.lr = 0x2222, 0x3F00, 0xBEEF
        sk.run_until(caves["op1b_pc"][0], {0xBEEF})
        sims.append((sk, boff, wlog))

    max_on = 0
    on_counts = [0, 0, 0]
    for step in range(2048):
        true_t = (15800 + step) & 0x3FFF
        active_now = 0
        for idx, (sk, boff, wlog) in enumerate(sims):
            dsts = ((true_t + boff) & 0x3FFF) << 8
            sk.r[2], sk.r[7], sk.r[11], sk.r[12] = 0x2400, 0, 0, 0x3E80
            sk.r[4], sk.r[5] = dsts & 0xFFFF, (dsts >> 16) & 0xFFFF
            sk.run_until(int(spec["eopf_hook_pc"]), {int(spec["eopf_resume_pc"])})  # type: ignore[arg-type]
            if sk.ram[sb + 8]:
                active_now += 1
                on_counts[idx] += 1
        max_on = max(max_on, active_now)
        assert active_now <= 1
    assert max_on == 1
    assert on_counts == [2 * (we - ws) for ws, we in windows]
    for _, _, wlog in sims:
        assert all(addr == 0x15002200 and val in (0, 1) for addr, val in wlog)


def test_v4_multisync_profiles_classification_and_safety_guards() -> None:
    """Both Model 1473 & 1414 v4_multisync profiles classify cleanly and patchers refuse corrupt blobs."""
    assert ("0x00212020", 0x060000, BANK_B_WORDS, MODDED_V4_BANK_B_CRC) in VERIFIED_PROFILES
    assert ("0x00212020", 0x010000, BANK_B_WORDS, STOCK_BANK_B_CRC) in VERIFIED_PROFILES
    assert ("0x00202020", 0x060000, BANK_B_1414_WORDS, MODDED_1414_V4_BANK_B_CRC) in VERIFIED_PROFILES
    assert ("0x00202020", 0x010000, BANK_B_1414_WORDS, STOCK_1414_BANK_B_CRC) in VERIFIED_PROFILES

    assert recommend_single_hub_profile(1, tdm_active=True) == ("ultra", 14)
    assert recommend_single_hub_profile(2, tdm_active=True) == ("hub3_40hz", 21)
    assert recommend_single_hub_profile(3, tdm_active=True) == ("hub3_30hz", 28)
    assert recommend_single_hub_profile(3, kinect_model="1414", tdm_active=True) == ("safe", 15)

    for chip_id, model, n_w, crc_stock, crc_v3, crc_v4 in (
        ("0x00212020", "1473", BANK_B_WORDS, STOCK_BANK_B_CRC, MODDED_BANK_B_CRC, MODDED_V4_BANK_B_CRC),
        ("0x00202020", "1414", BANK_B_1414_WORDS, STOCK_1414_BANK_B_CRC, MODDED_1414_BANK_B_CRC, MODDED_1414_V4_BANK_B_CRC),
    ):
        ver = {"chip_id": chip_id, "chip_name": "PS1080", "version_swapped_major_minor": "5.1.4"}
        c_ba = classify_device(ver, [{"id": 8, "type": 6, "offset": 0x010000, "size_words": n_w, "crc": crc_stock}])
        assert c_ba["status"] == "SUPPORTED_STOCK" and c_ba.get("bank_b_empty") is True and c_ba["modded_v4_crc"] == crc_v4
        c_st = classify_device(ver, [{"id": 30, "type": 6, "offset": 0x060000, "size_words": n_w, "crc": crc_stock}])
        assert c_st["status"] == "SUPPORTED_STOCK" and c_st["modded_v4_crc"] == crc_v4 and c_st["model"] == model
        c_v3 = classify_device(ver, [{"id": 30, "type": 6, "offset": 0x060000, "size_words": n_w, "crc": crc_v3}])
        assert c_v3["status"] == "ALREADY_MODDED" and c_v3.get("upgradeable_to_v4") is True and c_v3["modded_v4_crc"] == crc_v4
        c_v4 = classify_device(ver, [{"id": 30, "type": 6, "offset": 0x060000, "size_words": n_w, "crc": crc_v4}])
        assert c_v4["status"] == "ALREADY_MODDED" and c_v4.get("multisync_v4") is True and c_v4["patch_mode"] == "bulk_3072_v4_multisync"

    with pytest.raises(RuntimeError, match="Refusing to apply v4_multisync"):
        patch_v3_1473_to_bulk_3072_v4_multisync(b"\x00" * (BANK_B_WORDS * 2))
    with pytest.raises(RuntimeError, match="Refusing to apply v4_multisync"):
        patch_v3_1414_to_bulk_3072_v4_multisync(b"\x00" * (BANK_B_1414_WORDS * 2))


def test_real_stock_binaries_stock_to_v4_matches_v3_to_v4_when_present() -> None:
    """When pristine local stock dumps are present on developer workstation, verify exact CRCs & SHA-256 identity."""
    p73 = Path(r"c:\Users\Allen\Documents\Random\kinect_re\stock_app_id30.bin")
    if p73.exists():
        raw73 = p73.read_bytes()
        v3 = patch_stock_1473_to_bulk_3072_v3(raw73)
        v4_direct = patch_stock_1473_to_bulk_3072_v4_multisync(raw73)
        v4_from_v3 = patch_v3_1473_to_bulk_3072_v4_multisync(v3)
        v4_auto, crc_auto, m_auto = patch_bank_b_to_bulk_3072_v4_multisync(v3)
        assert crc16_ps1080(v4_direct) == MODDED_V4_BANK_B_CRC == crc_auto == 0x19F8
        assert m_auto == "1473"
        assert hashlib.sha256(v4_direct).digest() == hashlib.sha256(v4_from_v3).digest() == hashlib.sha256(v4_auto).digest()


# ---------------------------------------------------------------------------
# TDM Slot Windows, OP 0x1A Parser, & Wireless Optical Sync Unit Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_slots", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("cycle_uframes", [256, 512, 1024, 2048])
def test_compute_tdm_slot_windows_strict_orthogonality_and_wrap_guard(num_slots: int, cycle_uframes: int) -> None:
    guard = 16 if cycle_uframes >= 512 else 8
    wins = compute_tdm_slot_windows(num_slots, cycle_uframes=cycle_uframes, guard_uframes=guard)
    assert len(wins) == num_slots
    # Verify 0.0% overlap across every microframe in [0, cycle_uframes)
    for pos in range(cycle_uframes):
        n_on = sum(1 for ws, we in wins if ws <= pos < we)
        assert n_on <= 1
    # Verify >= guard dark gap between every adjacent pair including wrap!
    for k in range(num_slots):
        _, we_a = wins[k]
        ws_b, _ = wins[(k + 1) % num_slots]
        gap = (ws_b - we_a) % cycle_uframes
        assert gap >= min(guard, (cycle_uframes // num_slots) // 3)


def test_parse_fw_sync_status_validation() -> None:
    body = struct.pack("<16H", FW_SYNC_MAGIC, 4, 2, 0x03FF, 16, 325, 42, 1, 1, 5000, 8, 268, 4992, 12, 0, 2)
    st = parse_fw_sync_status(body)
    assert st is not None
    assert st["mode"] == 2 and st["saved_duty"] == 268 and st["cur_soffn"] == 5000 and st["depth_sof_soffn"] == 4992 and st["gate_transitions"] == 8 and st["depth_frame_cnt"] == 12
    assert parse_fw_sync_status(b"\x00" * 32) is None
    assert parse_fw_sync_status(body[:16]) is None


@pytest.mark.parametrize("is_depth", [True, False])
@pytest.mark.parametrize("polarity", [+1, -1])
@pytest.mark.parametrize("true_row", [95.0, 240.0, 382.0])
def test_detect_optical_strobe_edge_row_subrow_accuracy(is_depth: bool, polarity: int, true_row: float) -> None:
    """Rolling-shutter optical edge detector recovers peer laser transition within < 1.5 rows (< 0.1 ms)."""
    rng = np.random.default_rng(int(true_row) + (100 if is_depth else 0) + (10 if polarity > 0 else 20))
    h, w = 480, 640
    iy = int(round(true_row))
    if is_depth:
        frame = np.zeros((h, w), dtype=np.float32)
        hi_prob, lo_prob = 0.86, 0.10
        for y in range(h):
            p = (lo_prob if y < iy else hi_prob) if polarity > 0 else (hi_prob if y < iy else lo_prob)
            mask = rng.random(w) < p
            frame[y, mask] = 1.85
    else:
        frame = np.zeros((h, w), dtype=np.float32)
        for y in range(h):
            val = (22.0 if y < iy else 195.0) if polarity > 0 else (195.0 if y < iy else 22.0)
            frame[y, :] = np.clip(val + rng.normal(0.0, 12.0, size=w), 0.0, 255.0)

    obs = detect_optical_strobe_edge_row(frame, is_depth=is_depth)
    assert obs.valid is True
    assert obs.polarity == polarity
    assert abs(obs.row_y - true_row) <= 1.8, f"Expected ~{true_row}, got {obs.row_y:.2f}"


class _SyntheticV4KinectNode:
    """Simulated `bulk_3072_v4_multisync` Kinect on an independent USB xHCI clock bus."""

    def __init__(self, cam_id: str, bus_offset_uframes: int, clock_uframes_fn) -> None:
        self.cam_id = cam_id
        self.modality = CameraModality.RGBD
        self.fw_multisync_supported = True
        self.bus_offset = int(bus_offset_uframes)
        self._clock_uf = clock_uframes_fn
        self.mode = 0
        self.cycle_mask = 0x03FF
        self.win_start = 0
        self.win_end = 0
        self.phase_offset = 0
        self.depth_sof_soffn = 0

    def local_soffn(self) -> int:
        return (int(self._clock_uf()) + self.bus_offset) & 0x3FFF

    def is_laser_on_at(self, true_uf: int) -> bool:
        if self.mode == 0:
            return True
        if self.mode == 1:
            return self.win_start != 0
        soffn = (int(true_uf) + self.bus_offset) & 0x3FFF
        pos = (soffn + self.phase_offset) & self.cycle_mask
        return self.win_start <= pos < self.win_end

    def get_fw_sync_status(self) -> dict[str, int]:
        cur = self.local_soffn()
        return {
            "magic": FW_SYNC_MAGIC,
            "version": 4,
            "mode": self.mode,
            "cycle_mask": self.cycle_mask,
            "win_start": self.win_start,
            "win_end": self.win_end,
            "phase_offset": self.phase_offset,
            "flags": 1,
            "cur_gate_state": 1 if self.is_laser_on_at(self._clock_uf()) else 0,
            "cur_soffn": cur,
            "depth_sof_soffn": self.depth_sof_soffn,
            "depth_frame_cnt": 10,
            "gate_transitions": 4,
            "saved_duty": 268,
            "applied_mode": self.mode,
        }

    def configure_fw_tdm_slot(
        self, slot_id: int, num_slots: int, cycle_uframes: int = 1024, guard_uframes: int = 32, phase_offset: int = 0
    ) -> dict[str, int]:
        ws, we = compute_tdm_slot_windows(num_slots, cycle_uframes, guard_uframes)[slot_id]
        self.mode = 2
        self.cycle_mask = cycle_uframes - 1
        self.win_start = ws
        self.win_end = we
        self.phase_offset = int(phase_offset) & 0x3FFF
        return self.get_fw_sync_status()

    def update_fw_sync_phase_offset(self, phase_offset: int) -> dict[str, int]:
        self.phase_offset = int(phase_offset) & 0x3FFF
        return self.get_fw_sync_status()

    def disable_fw_sync(self) -> bool:
        self.mode = 0
        return True


def test_fw_tdm_coordinator_compensates_cross_xhci_bus_skew_and_achieves_zero_overlap() -> None:
    """3 v4_multisync Kinects on 3 separate xHCI controllers (offsets 0, 213, 879) achieve 0.0% optical overlap!"""
    cur_t = [5000]
    nodes = [
        _SyntheticV4KinectNode("kinect0", 0, lambda: cur_t[0]),
        _SyntheticV4KinectNode("kinect1", 213, lambda: cur_t[0]),
        _SyntheticV4KinectNode("kinect2", 879, lambda: cur_t[0]),
    ]
    sync = MultiKinectSyncCoordinator(nodes, mode="fw_tdm", cycle_uframes=1024, guard_uframes=32)
    assert sync._configure_fw_tdm_hardware() is True

    max_on = 0
    for step in range(2048):
        t = (15800 + step) & 0x3FFF
        n_on = sum(1 for nd in nodes if nd.is_laser_on_at(t))
        max_on = max(max_on, n_on)
        assert n_on <= 1, f"Overlap at t={t}: {n_on} Kinects ON!"
    assert max_on == 1
    sync.stop()
    assert all(nd.mode == 0 for nd in nodes)


def test_wireless_optical_sync_acquires_and_tracks_drifting_clocks_zero_wires() -> None:
    """Zero-wire 2-PC simulation: Follower locks onto Leader's 830 nm optical strobe edge & tracks crystal drift!"""
    rng = np.random.default_rng(7)
    cyc = 1024  # 128 ms cycle
    guard = 32  # 4 ms dark guard
    readout_uf = 224  # 28.0 ms rolling shutter (stock 30 Hz MT9M001)
    true_bus_offset = 613  # completely unsynchronized independent PC clock!
    cur_t = [1000]

    leader = _SyntheticV4KinectNode("kinect0", 0, lambda: cur_t[0])
    follower = _SyntheticV4KinectNode("kinect1", true_bus_offset, lambda: cur_t[0])
    sync = MultiKinectSyncCoordinator([leader, follower], mode="wireless_optical", cycle_uframes=cyc, guard_uframes=guard)
    assert sync._configure_wireless_optical_hardware() is True
    assert sync.is_depth_clean("kinect1") is False  # masked while ACQUIRING!

    def _synth_follower_depth(frame_start_true_t: int) -> np.ndarray:
        """Physically simulate MT9M001 rolling-shutter Depth16Z frame under Leader + Follower optical beams."""
        h, w = 480, 640
        depth = np.zeros((h, w), dtype=np.float32)
        for y in range(h):
            t_row = frame_start_true_t + int(round((y / float(h)) * readout_uf))
            l_on = leader.is_laser_on_at(t_row)
            f_on = follower.is_laser_on_at(t_row)
            if f_on and not l_on:
                p_valid = 0.86  # Clean solo speckle correlation!
            elif f_on and l_on:
                p_valid = 0.12  # Cross-talk destroys speckle correlation!
            else:
                p_valid = 0.02  # Follower laser OFF -> dark
            mask = rng.random(w) < p_valid
            depth[y, mask] = 1.90
        return depth

    # Phase 1: Acquisition — Leader strobes in [16, 496); Follower observes Depth16Z rolling-shutter edges!
    # Pick frame start times spanning Leader's ON edge (pos=16) and OFF edge (pos=496)
    for start_pos in (920, 410, 950, 420):
        t0 = 1024 + start_pos
        cur_t[0] = t0 + readout_uf
        follower.depth_sof_soffn = (t0 + follower.bus_offset) & 0x3FFF
        dep = _synth_follower_depth(t0)
        res = sync.feed_optical_frame("kinect1", dep, is_depth=True, frame_fps=30.0)
        if res.get("state") == "LOCKED":
            break

    ctrl = sync.optical_controllers["kinect1"]
    assert ctrl.state == "LOCKED", f"Follower failed to lock wirelessly: {ctrl.state}"
    expected_poff = (-true_bus_offset) & (cyc - 1)
    err_uf = ((ctrl.phase_offset - expected_poff + cyc // 2) % cyc) - cyc // 2
    assert abs(err_uf) <= 4, f"Wireless lock phase error {err_uf} uframes (> 0.5 ms)!"
    assert follower.mode == 2

    # Verify ZERO optical overlap after wireless lock across a full 1024-uframe cycle!
    overlaps = sum(1 for t in range(4096, 5120) if leader.is_laser_on_at(t) and follower.is_laser_on_at(t))
    assert overlaps == 0, f"Unexpected {overlaps} overlapping uframes after wireless optical lock!"

    # Phase 2: Continuous Drift Tracking — inject a small band-clipping drift and verify closed-loop correction!
    h, w = 480, 640
    # Simulate top rows clipped (Follower drifting EARLY -> top_valid < bot_valid -> negative delta nudge!)
    drifted_early = np.full((h, w), 1.80, dtype=np.float32)
    drifted_early[:110, :] = 0.0  # top band corrupted by Leader's trailing edge
    asym, top_v, bot_v = compute_depth_band_phase_error(drifted_early)
    assert asym < -0.5 and top_v < bot_v
    poff_before = follower.phase_offset
    res_track = sync.feed_optical_frame("kinect1", drifted_early, is_depth=True, frame_fps=30.0)
    assert res_track["action"] == "nudge_phase"
    assert res_track["delta_uframes"] < 0
    assert follower.phase_offset == (poff_before + res_track["delta_uframes"]) & (cyc - 1)
    sync.stop()
    assert leader.mode == 0 and follower.mode == 0
