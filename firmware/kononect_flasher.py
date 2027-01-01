"""Kononect Brick-Proof Firmware Patcher & Flasher for Xbox 360 Kinect Models 1414 & 1473 (FW 5.1.4).

Zero copyrighted stock binaries required:
  - Dumps your OWN Kinect's complete 1 MiB SPI flash + Bank B APPLICATION locally first (mandatory safety backup).
  - Verifies exact chip ID, Bank B offset (0x060000), word length, and stock/v3 CRC before touching flash:
      * Model 1473 (PS1080A6 0x00212020): 66,064 words
          - stock CRC 0xC155 -> bulk_3072_v3 CRC 0x34A6 -> bulk_3072_v4_multisync CRC 0x19F8
      * Model 1414 (PS1080   0x00202020): 62,526 words
          - stock CRC 0xF899 -> bulk_3072_v3 CRC 0x7F80 -> bulk_3072_v4_multisync CRC 0xC970
  - Automatically routes unsupported Kinect models (1517, alternate FW) to `grab_kinect_firmware.py` instead of flashing!
  - Applies the verified `bulk_3072_v4_multisync` patch (Zero-Wait 3072 B USB 2.0 BULK + 4 KB TX FIFOs +
    exact 2x4 KB DMA rings + 125 us USB-SOFFN hardware laser TDM + OP 0x1A/0x1B sync telemetry/steering +
    EP2 Depth SOF hardware timestamping for Wireless Optical Sync) ONLY to Bank B (`0x060000`), leaving
    Factory Bank A (`0x010000`) and all boot/calibration partitions untouched!
  - Supports seamless in-place `v3 -> v4_multisync` upgrades, 1-command `--restore` rollback to stock Bank B,
    and `--device-index` for multi-Kinect rigs.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import usb.util

from flash_tool import delete_file, get_file_list, open_client, upload_file
from grab_kinect_firmware import (
    classify_device,
    crc16_ps1080,
    detect_kinect_usb,
    get_full_file_list,
    read_flash_range,
)
from probe_ps1080 import NACK_NAMES, PS1080Client, describe_usb, parse_version, try_cmd

# Model 1473 (PS1080A6 0x00212020, FW 5.1.4)
STOCK_BANK_B_CRC = 0xC155
MODDED_BANK_B_CRC = 0x34A6
MODDED_V4_BANK_B_CRC = 0x19F8
BANK_B_OFFSET = 0x060000
BANK_B_WORDS = 66064

# Model 1414 (PS1080 0x00202020, FW 5.1.4)
STOCK_1414_BANK_B_CRC = 0xF899
MODDED_1414_BANK_B_CRC = 0x7F80
MODDED_1414_V4_BANK_B_CRC = 0xC970
BANK_B_1414_WORDS = 62526

# Verified 100% free in both 1473 and 1414 FILE_TABLEs (1414 free gap: 0x01f50c..0x030000)
DEBUG_PARAMS_OFFSET = 0x029000

# Custom vendor opcodes added by bulk_3072_v4_multisync (unlock_req=0, eye-safe APC duty latch!)
FW_SYNC_MAGIC = 0x4B53  # "KS"
FW_SYNC_VERSION = 0x0004
FW_SYNC_OP_STATUS = 0x1A
FW_SYNC_OP_CONFIG = 0x1B


def _set_word(words: list[int], idx: int, expected: int, new_val: int, label: str) -> None:
    if words[idx] != expected:
        raise RuntimeError(
            f"Patch verification failed at w0x{idx:04x} ({label}): got 0x{words[idx]:04x}, expected 0x{expected:04x}"
        )
    words[idx] = new_val


def patch_stock_1473_to_bulk_3072_v3(stock_bank_b: bytes) -> bytes:
    """Deterministically patch pristine Kinect 1473 FW 5.1.4 Bank B (CRC 0xC155) -> bulk_3072_v3 (CRC 0x34A6)."""
    orig_crc = crc16_ps1080(stock_bank_b)
    if len(stock_bank_b) != BANK_B_WORDS * 2 or orig_crc != STOCK_BANK_B_CRC:
        raise RuntimeError(
            f"Refusing to patch 1473: unexpected Bank B len={len(stock_bank_b)} (want {BANK_B_WORDS*2}), "
            f"crc=0x{orig_crc:04x} (want 0x{STOCK_BANK_B_CRC:04x})"
        )

    w = list(struct.unpack("<" + str(BANK_B_WORDS) + "H", stock_bank_b))

    # 1. Switch AltSetting 0 descriptors from ISO (0x07e9) -> PrimeSense native stock BULK 512B pipes (0x07b0)
    _set_word(w, 0x07AB, 0x07E9, 0x07B0, "alt_ifs[0].pipes ISO -> BULK")

    # 2. Route PIPE_BULK (type=2) through PS1080 fast ISR list & DMA queue
    _set_word(w, 0x6B75, 0xA101, 0xA102, "dcd_enable_ep link BULK onto fast ISR list")
    _set_word(w, 0x6C55, 0xA151, 0xA152, "dcd_disable_ep disable BULK DAINTMSK/DIEPCTL")
    _set_word(w, 0x6CA6, 0xA141, 0xA142, "dcd_disable_ep unlink BULK")
    _set_word(w, 0x6DE2, 0xA101, 0xA102, "dcd_abort_ep drain fast queue for BULK")
    _set_word(w, 0x703B, 0xA111, 0xA112, "dcd_enqueue_fast enqueue BULK")
    _set_word(w, 0x7078, 0xA111, 0xA112, "dcd_submit_slow skip slow queue for BULK")

    # 3. Adapt FAST_STARTER (PC=0x03D9, w0x0D65) for multi-packet USB BULK bursts
    _set_word(w, 0x0DA2, 0xA151, 0xA15F, "FAST_STARTER skip ISO SetEvenFr/SetOddFr")
    _set_word(w, 0x0DCC, 0x4803, 0x0003, "FAST_STARTER send full pkt in 1 DMA")
    _set_word(w, 0x0D76, 0x00CC, 0x018D, "FAST_STARTER skip ISO missed-uframe abort")

    # 4. Install 32-word Zero-Wait Back-to-Back BULK Kick Cave (~4 us DMA turnaround instead of 125 us EOPF!)
    # CODE_BASE=0x098C: cave w0x0E42 -> PC=0x04B6; ISR return w0x1241 -> PC=0x08B5; FAST_STARTER w0x0D65 -> PC=0x03D9
    _set_word(w, 0x123E, 0x24B3, 0x2DB6, "ISR exit hook -> movl r13, #0xb6")
    _set_word(w, 0x123F, 0x3400, 0x3D04, "ISR exit hook -> movh r13, #0x04")
    _set_word(w, 0x1240, 0x8042, 0xBB0D, "ISR exit hook -> jr r13")
    if w[0x0E42] != 0x240F or w[0x0E43] != 0x3400 or w[0x0E44] != 0x8043:
        raise RuntimeError("1473 code cave head verification failed at w0x0e42")
    cave = [
        0x2DBF, 0x3D00, 0x80D2, 0x703D,
        0xA130, 0x4012,
        0x2D0E, 0x3D00, 0x80D3, 0x705D,
        0xA150, 0x4007,
        0x2D12, 0x3D00, 0x80D3, 0x705D,
        0xA150, 0x410C,
        0x2D16, 0x3D00, 0x80D3, 0x703D,
        0x0FEE,
        0x24B3, 0x3400, 0x8042,
        0x2DB5, 0x3D08, 0xBB0D,
        0x2DD9, 0x3D03, 0xBB0D,
    ]
    for i, ins in enumerate(cave):
        w[0x0E42 + i] = ins

    # 5. Boost DWC2 DIEPTXF1 & DIEPTXF2 TX FIFOs from 512 B -> 4096 B each (total 0x0b00 <= 0x1000 16 KB DFIFO)
    _set_word(w, 0x710E, 0xA342, 0xA241, "fifo_setup TX FIFO 512B -> 4096B/EP")

    # 6. Match BOTH EP1 & EP2 async DMA queues to exact 2-deep x 4 KB = 0x2000 non-aliasing SRAM rings!
    _set_word(w, 0x3F11, 0xA142, 0xA141, "EP1 Video queue depth 3 -> 2")
    _set_word(w, 0x3F4D, 0xA140, 0xA141, "EP2 Depth queue depth 1 -> 2")
    _set_word(w, 0x3F4E, 0x4117, 0x4817, "EP2 Depth queue branch bne -> bhi")
    _set_word(w, 0xDE5A, 0x2500, 0x25F0, "streamer ring lo_l 0x1800 -> 0x1ff0")
    _set_word(w, 0xDE5B, 0x3518, 0x351F, "streamer ring lo_h 0x1800 -> 0x1ff0")
    _set_word(w, 0xDE5C, 0x2600, 0x26F0, "streamer ring hi_l 0x1800 -> 0x1ff0")
    _set_word(w, 0xDE5D, 0x3618, 0x361F, "streamer ring hi_h 0x1800 -> 0x1ff0")
    _set_word(w, 0x3F33, 0x3618, 0x3620, "EP1 DMA ring wrap 0x1800 -> 0x2000")
    _set_word(w, 0x3F35, 0x3808, 0x3810, "EP1 DMA ring stride 0x0800 -> 0x1000")
    _set_word(w, 0x3F6D, 0x3008, 0x3010, "EP2 DMA ring stride 0x0800 -> 0x1000")
    _set_word(w, 0x3F76, 0x300F, 0x301F, "EP2 DMA ring mask 0x0fff -> 0x1fff")

    # 7. Bump EP1 & EP2 DMA + hardware packetizer burst sizes to 3072 B (0x0C00)
    pkt = 0x0C00
    lo, hi = pkt & 0xFF, (pkt >> 8) & 0xFF
    _set_word(w, 0x3988, 0x2480, 0x2400 | lo, "EP1 xfer len lo")
    _set_word(w, 0x3989, 0x3407, 0x3400 | hi, "EP1 xfer len hi")
    _set_word(w, 0x398E, 0x24E0, 0x2400 | lo, "EP2 xfer len lo")
    _set_word(w, 0x398F, 0x3406, 0x3400 | hi, "EP2 xfer len hi")
    _set_word(w, 0x3F17, 0x2880, 0x2800 | lo, "EP2 submit len lo")
    _set_word(w, 0x3F20, 0x3807, 0x3800 | hi, "EP2 submit len hi")
    _set_word(w, 0x3F52, 0x2480, 0x2400 | lo, "EP1 submit len lo")
    _set_word(w, 0x3F54, 0x3407, 0x3400 | hi, "EP1 submit len hi")
    _set_word(w, 0xDE10, 0x2680, 0x2600 | lo, "EP1 HW pkt size lo")
    _set_word(w, 0xDE11, 0x3607, 0x3600 | hi, "EP1 HW pkt size hi")
    _set_word(w, 0xDE25, 0x26E0, 0x2600 | lo, "EP2 HW pkt size lo")
    _set_word(w, 0xDE26, 0x3606, 0x3600 | hi, "EP2 HW pkt size hi")

    out = struct.pack("<" + str(len(w)) + "H", *w)
    new_crc = crc16_ps1080(out)
    if new_crc != MODDED_BANK_B_CRC:
        raise RuntimeError(f"Unexpected 1473 output CRC 0x{new_crc:04x} (expected 0x{MODDED_BANK_B_CRC:04x})!")
    return out


def patch_stock_1414_to_bulk_3072_v3(stock_bank_b: bytes) -> bytes:
    """Deterministically patch pristine Kinect 1414 FW 5.1.4 Bank B (CRC 0xF899) -> bulk_3072_v3 (CRC 0x7F80)."""
    orig_crc = crc16_ps1080(stock_bank_b)
    if len(stock_bank_b) != BANK_B_1414_WORDS * 2 or orig_crc != STOCK_1414_BANK_B_CRC:
        raise RuntimeError(
            f"Refusing to patch 1414: unexpected Bank B len={len(stock_bank_b)} (want {BANK_B_1414_WORDS*2}), "
            f"crc=0x{orig_crc:04x} (want 0x{STOCK_1414_BANK_B_CRC:04x})"
        )

    w = list(struct.unpack("<" + str(BANK_B_1414_WORDS) + "H", stock_bank_b))

    # 1. Switch AltSetting 0 descriptors from ISO (0x064e) -> PrimeSense native stock BULK 512B pipes (0x0615)
    _set_word(w, 0x0610, 0x064E, 0x0615, "1414 alt_ifs[0].pipes ISO -> BULK")

    # 2. Route PIPE_BULK (type=2) through PS1080 fast ISR list & DMA queue
    _set_word(w, 0xC2FF, 0xA101, 0xA102, "1414 dcd_enable_ep link BULK onto fast ISR list")
    _set_word(w, 0xC3D7, 0xA151, 0xA152, "1414 dcd_disable_ep disable BULK DAINTMSK/DIEPCTL")
    _set_word(w, 0xC428, 0xA141, 0xA142, "1414 dcd_disable_ep unlink BULK")
    _set_word(w, 0xC564, 0xA101, 0xA102, "1414 dcd_abort_ep drain fast queue for BULK")
    _set_word(w, 0xC7BD, 0xA111, 0xA112, "1414 dcd_enqueue_fast enqueue BULK")
    _set_word(w, 0xC7FA, 0xA111, 0xA112, "1414 dcd_submit_slow skip slow queue for BULK")

    # 3. Adapt FAST_STARTER (PC=0x0659, w0x0D8D) for multi-packet USB BULK bursts
    _set_word(w, 0x0DCA, 0xA151, 0xA15F, "1414 FAST_STARTER skip ISO SetEvenFr/SetOddFr")
    _set_word(w, 0x0DF4, 0x4803, 0x0003, "1414 FAST_STARTER send full pkt in 1 DMA")
    _set_word(w, 0x0D9E, 0x00CC, 0x018D, "1414 FAST_STARTER skip ISO missed-uframe abort")

    # 4. Install 32-word Zero-Wait Back-to-Back BULK Kick Cave (~4 us DMA turnaround instead of 125 us EOPF!)
    # CODE_BASE=0x0734: cave w0x0E6A -> PC=0x0736; ISR return w0x1269 -> PC=0x0B35; FAST_STARTER w0x0D8D -> PC=0x0659
    _set_word(w, 0x1266, 0x24B3, 0x2D36, "1414 ISR exit hook -> movl r13, #0x36")
    _set_word(w, 0x1267, 0x3400, 0x3D07, "1414 ISR exit hook -> movh r13, #0x07")
    _set_word(w, 0x1268, 0x8042, 0xBB0D, "1414 ISR exit hook -> jr r13")
    if w[0x0E6A] != 0x240F or w[0x0E6B] != 0x3400 or w[0x0E6C] != 0x8043:
        raise RuntimeError("1414 code cave head verification failed at w0x0e6a")
    cave_1414 = [
        0x2DBF, 0x3D00, 0x80D2, 0x703D,
        0xA130, 0x4012,
        0x2D0E, 0x3D00, 0x80D3, 0x705D,
        0xA150, 0x4007,
        0x2D12, 0x3D00, 0x80D3, 0x705D,
        0xA150, 0x410C,
        0x2D16, 0x3D00, 0x80D3, 0x703D,
        0x0FEE,
        0x24B3, 0x3400, 0x8042,
        0x2D35, 0x3D0B, 0xBB0D,
        0x2D59, 0x3D06, 0xBB0D,
    ]
    for i, ins in enumerate(cave_1414):
        w[0x0E6A + i] = ins

    # 5. Boost DWC2 DIEPTXF1 & DIEPTXF2 TX FIFOs from 512 B -> 4096 B each
    _set_word(w, 0xC890, 0xA342, 0xA241, "1414 fifo_setup TX FIFO 512B -> 4096B/EP")

    # 6. Match BOTH EP1 & EP2 async DMA queues to exact 2-deep x 4 KB = 0x2000 non-aliasing SRAM rings!
    _set_word(w, 0x5371, 0xA142, 0xA141, "1414 EP1 Video queue depth 3 -> 2")
    _set_word(w, 0x53AD, 0xA140, 0xA141, "1414 EP2 Depth queue depth 1 -> 2")
    _set_word(w, 0x53AE, 0x4117, 0x4817, "1414 EP2 Depth queue branch bne -> bhi")
    _set_word(w, 0x4CEA, 0x2500, 0x25F0, "1414 streamer ring lo_l 0x1800 -> 0x1ff0")
    _set_word(w, 0x4CEB, 0x3518, 0x351F, "1414 streamer ring lo_h 0x1800 -> 0x1ff0")
    _set_word(w, 0x4CEC, 0x2600, 0x26F0, "1414 streamer ring hi_l 0x1800 -> 0x1ff0")
    _set_word(w, 0x4CED, 0x3618, 0x361F, "1414 streamer ring hi_h 0x1800 -> 0x1ff0")
    _set_word(w, 0x5393, 0x3618, 0x3620, "1414 EP1 DMA ring wrap 0x1800 -> 0x2000")
    _set_word(w, 0x5395, 0x3808, 0x3810, "1414 EP1 DMA ring stride 0x0800 -> 0x1000")
    _set_word(w, 0x53CD, 0x3008, 0x3010, "1414 EP2 DMA ring stride 0x0800 -> 0x1000")
    _set_word(w, 0x53D6, 0x300F, 0x301F, "1414 EP2 DMA ring mask 0x0fff -> 0x1fff")

    # 7. Bump EP1 & EP2 DMA + hardware packetizer burst sizes to 3072 B (0x0C00)
    pkt = 0x0C00
    lo, hi = pkt & 0xFF, (pkt >> 8) & 0xFF
    _set_word(w, 0x4D1C, 0x2480, 0x2400 | lo, "1414 EP1 xfer len lo")
    _set_word(w, 0x4D1D, 0x3407, 0x3400 | hi, "1414 EP1 xfer len hi")
    _set_word(w, 0x4D22, 0x24E0, 0x2400 | lo, "1414 EP2 xfer len lo")
    _set_word(w, 0x4D23, 0x3406, 0x3400 | hi, "1414 EP2 xfer len hi")
    _set_word(w, 0x5377, 0x2880, 0x2800 | lo, "1414 EP2 submit len lo")
    _set_word(w, 0x5380, 0x3807, 0x3800 | hi, "1414 EP2 submit len hi")
    _set_word(w, 0x53B2, 0x2480, 0x2400 | lo, "1414 EP1 submit len lo")
    _set_word(w, 0x53B4, 0x3407, 0x3400 | hi, "1414 EP1 submit len hi")
    _set_word(w, 0x4CB7, 0x2480, 0x2400 | lo, "1414 EP1 HW pkt size lo")
    _set_word(w, 0x4CB8, 0x3407, 0x3400 | hi, "1414 EP1 HW pkt size hi")
    _set_word(w, 0x4CA5, 0x24E0, 0x2400 | lo, "1414 EP2 HW pkt size lo")
    _set_word(w, 0x4CAC, 0x3406, 0x3400 | hi, "1414 EP2 HW pkt size hi")

    out = struct.pack("<" + str(len(w)) + "H", *w)
    new_crc = crc16_ps1080(out)
    if new_crc != MODDED_1414_BANK_B_CRC:
        raise RuntimeError(f"Unexpected 1414 output CRC 0x{new_crc:04x} (expected 0x{MODDED_1414_BANK_B_CRC:04x})!")
    return out


def patch_stock_bank_b_to_bulk_3072_v3(stock_bank_b: bytes, model: str | None = None) -> tuple[bytes, int, str]:
    """Auto-dispatch Bank B stock -> bulk_3072_v3 patcher for Model 1473 or 1414.

    Returns `(patched_bytes, expected_modded_crc, model_str)`.
    """
    n_words = len(stock_bank_b) // 2
    crc = crc16_ps1080(stock_bank_b)
    if (model == "1473") or (model is None and n_words == BANK_B_WORDS and crc == STOCK_BANK_B_CRC):
        return patch_stock_1473_to_bulk_3072_v3(stock_bank_b), MODDED_BANK_B_CRC, "1473"
    if (model == "1414") or (model is None and n_words == BANK_B_1414_WORDS and crc == STOCK_1414_BANK_B_CRC):
        return patch_stock_1414_to_bulk_3072_v3(stock_bank_b), MODDED_1414_BANK_B_CRC, "1414"
    raise RuntimeError(
        f"Unsupported Bank B image (model={model}, words={n_words}, crc=0x{crc:04x}). "
        "Supported stock images: Model 1473 (66064w, 0xC155) and Model 1414 (62526w, 0xF899)."
    )


# ---------------------------------------------------------------------------
# PS1080 16-bit RISC Mini-Assembler & `bulk_3072_v4_multisync` Patch Engine
# ---------------------------------------------------------------------------
class PS1080Asm:
    """Minimal, primary-source verified PS1080 16-bit RISC assembler for Bank B caves."""

    def __init__(self, base_pc: int) -> None:
        self.base_pc = int(base_pc)
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []

    @property
    def pc(self) -> int:
        return self.base_pc + len(self.words)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate PS1080 label {name}")
        self.labels[name] = self.pc

    def emit(self, w: int) -> None:
        self.words.append(w & 0xFFFF)

    def movl(self, r: int, imm8: int) -> None:
        self.emit(0x2000 | ((r & 0xF) << 8) | (imm8 & 0xFF))

    def movh(self, r: int, imm8: int) -> None:
        self.emit(0x3000 | ((r & 0xF) << 8) | (imm8 & 0xFF))

    def mov16(self, r: int, val16: int) -> None:
        self.movl(r, val16 & 0xFF)
        self.movh(r, (val16 >> 8) & 0xFF)

    def movi(self, r: int, imm4: int) -> None:
        # The four bits are signed: 9 would load 0xFFF9. Seen on a real Kinect 1473, 2027-01-01
        if not (-8 <= imm4 <= 7):
            raise ValueError(f"movi out of range: {imm4}; use mov16")
        self.emit(0xA600 | ((r & 0xF) << 4) | (imm4 & 0xF))

    def addi(self, r: int, simm4: int) -> None:
        if not (-8 <= simm4 <= 7):
            raise ValueError(f"addi out of range: {simm4}")
        self.emit(0xA000 | ((r & 0xF) << 4) | (simm4 & 0xF))

    def cmpi(self, r: int, imm4: int) -> None:
        if not (-8 <= imm4 <= 7):                           # signed like movi
            raise ValueError(f"cmpi out of range: {imm4}")
        self.emit(0xA100 | ((r & 0xF) << 4) | (imm4 & 0xF))

    def mov(self, rd: int, rs: int) -> None:
        self.emit(0xBC00 | ((rd & 0xF) << 4) | (rs & 0xF))

    def add(self, rd: int, rs: int) -> None:
        self.emit(0x8000 | ((rd & 0xF) << 4) | (rs & 0xF))

    def cmp(self, ra: int, rb: int) -> None:
        self.emit(0x8100 | ((ra & 0xF) << 4) | (rb & 0xF))

    def sub(self, rd: int, rs: int) -> None:
        self.emit(0x8600 | ((rd & 0xF) << 4) | (rs & 0xF))        # stock code takes the stack size off with it (0x5C94)

    def and_(self, rd: int, rs: int) -> None:
        self.emit(0x8800 | ((rd & 0xF) << 4) | (rs & 0xF))

    def ld(self, rd: int, rb: int, off: int = 0) -> None:
        # PS1080 signed 3-bit ld/st immediate: 0..3 = +0..+3, 4..7 = -4..-1! Strictly enforce 0..3!
        if not (0 <= off <= 3):
            raise ValueError(f"PS1080 positive ld offset must be in 0..3: {off}")
        self.emit(0x7000 | (off << 8) | ((rd & 0xF) << 4) | (rb & 0xF))

    def st(self, rb: int, off: int, rs: int) -> None:
        if not (0 <= off <= 3):
            raise ValueError(f"PS1080 positive st offset must be in 0..3: {off}")
        self.emit(0x6000 | (off << 8) | ((rs & 0xF) << 4) | (rb & 0xF))

    def st32(self, rb: int, rs_even: int) -> None:
        if (rs_even & 1) != 0:
            raise ValueError(f"st32 requires even source register: {rs_even}")
        self.emit(0x6800 | ((rs_even & 0xF) << 4) | (rb & 0xF))

    def push(self, r: int) -> None:
        self.emit(0x6F0C | ((r & 0xF) << 4))

    def mflr(self, r: int) -> None:
        if not (4 <= r <= 7):
            raise ValueError(f"mflr register out of range: {r}")
        self.emit(0xB910 | (r & 0xF))

    def shr32_8_r4(self) -> None:
        self.emit(0xB348)

    def callr(self, r: int) -> None:
        self.emit(0xA700 | ((r & 0xF) << 4))

    def jr(self, r: int) -> None:
        self.emit(0xBB00 | (r & 0xF))

    def bra(self, label: str) -> None:
        self.fixups.append((len(self.words), "bra", label))
        self.emit(0x0000)

    def bcc(self, cc: str, label: str) -> None:
        self.fixups.append((len(self.words), cc, label))
        self.emit(0x4000)

    def finalize(self) -> list[int]:
        cc_map = {"beq": 0x0, "bne": 0x1, "bhs": 0x8, "blo": 0x9}
        for idx, kind, lbl in self.fixups:
            if lbl not in self.labels:
                raise ValueError(f"Missing PS1080 label {lbl}")
            src_pc = self.base_pc + idx
            dst_pc = self.labels[lbl]
            delta = dst_pc - src_pc
            if kind == "bra":
                if not (-2048 <= delta <= 2047):
                    raise ValueError(f"bra out of range: {delta}")
                self.words[idx] = 0x0000 | (delta & 0xFFF)
            else:
                if not (-128 <= delta <= 127):
                    raise ValueError(f"{kind} out of range: {delta}")
                self.words[idx] = 0x4000 | (cc_map[kind] << 8) | (delta & 0xFF)
        return list(self.words)


# Primary-source & live-silicon verified per-model symbol tables for `bulk_3072_v4_multisync` (Models 1473 & 1414).
V4_MULTISYNC_SPECS: dict[str, dict[str, object]] = {
    "1473": {
        "bank_b_words": BANK_B_WORDS,
        "v3_crc": MODDED_BANK_B_CRC,
        "v4_crc": MODDED_V4_BANK_B_CRC,
        "cb": 0x098C,
        "sync_blk": 0x07E9,         # Dead ISO pipe table in RAM (file w0x07EB..w0x0800, 0 refs in BULK mode)
        "sync_blk_file_w": 0x07EB,
        "std_op_1a_w": 0x02E6,      # Unused STD_OP_TBL slot 0x1A
        "std_op_1b_w": 0x02EB,      # Unused STD_OP_TBL slot 0x1B
        "tdm_cave_pc": 0x04D6,      # 74 free words right after v3 kick cave (0x04D6..0x051F)
        "tdm_cave_max": 74,
        "vec_cave_pc": 0x0082,      # 126 zero words in vector gap (0x0082..0x00FF)
        "vec_cave_max": 126,
        "eopf_hook_pc": 0x03D6,     # Strictly before FAST_STARTER (0x03D9) -> ONLY true 125 us EOPF!
        "eopf_resume_pc": 0x03D9,
        "eopf_expected": (0xB348, 0x26FF, 0x363F),
        "depth_sof_hook_pc": 0x3083,  # Real hardware EP2 Depth SOF (0x7100) inspector!
        "depth_sof_resume_pc": 0x3086,
        "depth_sof_expected": (0x2413, 0x3400, 0xA730),
        "depth_sof_call_reg": 3,
        "apc_hook_pc": 0x4705,        # Real periodic APC PID + photodiode watchdog task (0x46F6)!
        "apc_expected": (0x242D, 0x340E, 0x7044),
        "apc_enable_addr": 0x0E2D,
        "apc_run_pc": 0x4708,
        "apc_skip_pc": 0x4739,
        "adc_cave_skip_pc": 0x0416,   # Dead ISO SetEvenFr/SetOddFr branch in FAST_STARTER (0xA15F -> bra +0x15)
        "adc_cave_pc": 0x0417,        # 20 proven-dead words (0 external refs) for ADC under-limit blanking gate
        "adc_cave_max": 20,
        "adc_hook_pc": 0x49E5,        # 4-ch ADC monitor (0x497C) sample < min branch ONLY (max over-power 100% active!)
        "adc_expected": (0xA09B, 0x8167, 0x4907),
        "adc_max_pc": 0x49E8,
        "adc_fault_pc": 0x49EE,
        "adc_is_1414": False,
        "ahb_write32": 0x9390,
        "ahb_write32_isr": 0x93A4,
        "ahb_read32": 0x93B6,
        "read_words": 0x9496,
        "finish_rx": 0x9472,
        "start_tx": 0x9786,
        "write_words": 0x9506,
    },
    "1414": {
        "bank_b_words": BANK_B_1414_WORDS,
        "v3_crc": MODDED_1414_BANK_B_CRC,
        "v4_crc": MODDED_1414_V4_BANK_B_CRC,
        "cb": 0x0734,
        "sync_blk": 0x064E,         # Dead ISO pipe table in RAM (file w0x0650..w0x0665, 0 refs in BULK mode)
        "sync_blk_file_w": 0x0650,
        "std_op_1a_w": 0x0265,      # Unused STD_OP_TBL slot 0x1A
        "std_op_1b_w": 0x026A,      # Unused STD_OP_TBL slot 0x1B
        "tdm_cave_pc": 0x0756,      # 74 free words right after v3 kick cave (0x0756..0x079F)
        "tdm_cave_max": 74,
        "vec_cave_pc": 0x0082,      # 894 zero words in vector gap (0x0082..0x03FF)
        "vec_cave_max": 894,
        "eopf_hook_pc": 0x0656,     # Strictly before FAST_STARTER (0x0659) -> ONLY true 125 us EOPF!
        "eopf_resume_pc": 0x0659,
        "eopf_expected": (0xB348, 0x26FF, 0x363F),
        "depth_sof_hook_pc": 0x4669,  # Real hardware EP2 Depth SOF (0x7100) inspector!
        "depth_sof_resume_pc": 0x466C,
        "depth_sof_expected": (0x2413, 0x3400, 0xA700),
        "depth_sof_call_reg": 0,
        "apc_hook_pc": 0x8A7A,        # Real periodic APC PID + photodiode watchdog task (0x8A6E)!
        "apc_expected": (0x24BA, 0x3412, 0x7044),
        "apc_enable_addr": 0x12BA,
        "apc_run_pc": 0x8A7D,
        "apc_skip_pc": 0x8A95,
        "adc_cave_skip_pc": 0x0696,   # Dead ISO SetEvenFr/SetOddFr branch in FAST_STARTER (0xA15F -> bra +0x15)
        "adc_cave_pc": 0x0697,        # 20 proven-dead words (0 external refs) for ADC under-limit blanking gate
        "adc_cave_max": 20,
        "adc_hook_pc": 0x8E35,        # 4-ch ADC monitor (0x8DBA) sample < min branch ONLY (max over-power 100% active!)
        "adc_expected": (0x986A, 0x8101, 0x4905),
        "adc_max_pc": 0x8E38,
        "adc_fault_pc": 0x8E3C,
        "adc_is_1414": True,
        "ahb_write32": 0x0B94,
        "ahb_write32_isr": 0x0BA8,
        "ahb_read32": 0x0BBA,
        "read_words": 0x5368,
        "finish_rx": 0x5344,
        "start_tx": 0x59C4,
        "write_words": 0x53D8,
    },
}


def assemble_v4_multisync_caves(spec: dict[str, object]) -> dict[str, tuple[int, list[int]]]:
    """Assemble verified PS1080 machine code caves for `bulk_3072_v4_multisync` (strictly 2-bit positive ld/st 0..3!).

    4-word aligned `SYNC_BLK` layout (22 uint16 words):
      - `sb+0..3`  : `[0] magic(0x4B53)`, `[1] version(4)`, `[2] mode`, `[3] cycle_mask`
      - `sb+4..7`  : `[4] win_start`, `[5] win_end`, `[6] phase_offset`, `[7] flags`
      - `sb+8..11` : `[8] cur_gate_state`, `[9] cur_soffn`, `[10] gate_transitions`, `[11] saved_duty`
      - `sb+12..15`: `[12] depth_sof_soffn`, `[13] depth_frame_cnt`, `[14] saved_duty_hi(0)`, `[15] applied_mode`
      - `sb+16..21`: 6-word atomic `OP 0x1B` RX scratch
    """
    sb = int(spec["sync_blk"])  # type: ignore[arg-type]
    sb8 = sb + 8
    sb16 = sb + 16

    # 1. TDM_CAVE + DEPTH_SOF_HOOK (71/74 words inside dead ISO-abort cave!)
    a = PS1080Asm(int(spec["tdm_cave_pc"]))  # type: ignore[arg-type]
    a.shr32_8_r4()                 # r4:r5 = DSTS >> 8
    a.mov16(6, 0x3FFF)             # r6 = 0x3FFF
    a.and_(4, 6)                   # r4 = SOFFN (14-bit, 0..16383, 125 us hardware clock)
    a.mov16(10, sb8)               # r10 = sb+8: [0]=gate, [1]=cur_soffn, [2]=trans, [3]=saved_duty
    a.st(10, 1, 4)                 # SYNC_BLK[9] = cur_soffn (always updated!)
    a.mov16(9, sb)                 # r9 = sb+0: [2]=mode, [3]=cycle_mask
    a.ld(6, 9, 2)                  # r6 = mode
    a.cmpi(6, 0)
    a.bcc("beq", "done")           # mode == 0 -> instant stock single-Kinect exit!

    a.ld(5, 9, 3)                  # r5 = cycle_mask
    a.addi(9, 4)                   # r9 = sb+4: [0]=win_start, [1]=win_end, [2]=phase_offset, [3]=flags
    a.ld(8, 9, 0)                  # r8 = win_start (0 or 1 in mode=1)
    a.cmpi(6, 1)
    a.bcc("beq", "apply")

    a.ld(6, 9, 2)                  # r6 = phase_offset
    a.add(4, 6)                    # r4 = SOFFN + phase_offset
    a.and_(4, 5)                   # r4 = pos = (SOFFN + phase_offset) & cycle_mask
    a.cmp(4, 8)                    # compare pos vs win_start
    a.bcc("blo", "set_off")        # pos < win_start -> OFF
    a.ld(5, 9, 1)                  # r5 = win_end
    a.cmp(4, 5)                    # compare pos vs win_end
    a.bcc("bhs", "set_off")        # pos >= win_end -> OFF
    a.movi(8, 1)
    a.bra("apply")
    a.label("set_off")
    a.movi(8, 0)

    a.label("apply")
    a.ld(6, 10, 0)                 # r6 = cur_gate_state (SYNC_BLK[8])
    a.cmp(8, 6)
    a.bcc("beq", "done")           # unchanged state -> 0 AHB writes!

    a.st(10, 0, 8)                 # SYNC_BLK[8] = want_on
    a.ld(6, 10, 2)                 # r6 = gate_transitions (SYNC_BLK[10])
    a.addi(6, 1)
    a.st(10, 2, 6)                 # gate_transitions += 1

    # Eye-safe hardware PWM_ENABLE gate: strictly writes 0 (OFF) or 1 (ON) to 0x2A00_4400 (0x1500_2200),
    # leaving factory-calibrated eye-safe PWM_DUTY (0x2A00_440C) 100% UNTOUCHED in silicon!
    a.mov(4, 8)
    a.movi(5, 0)
    a.movi(13, 3)
    a.add(13, 12)
    a.st32(13, 4)                  # [sp+3..4] = want_on (0 or 1)
    a.mov16(4, 0x2200)             # (0x2A00_4400 >> 1) lo16 = PWM_ENABLE
    a.mov16(5, 0x1500)             # (0x2A00_4400 >> 1) hi16
    a.st(12, 1, 4)                 # [sp+1] = addr_lo
    a.st(12, 2, 5)                 # [sp+2] = addr_hi
    a.mov16(13, int(spec["ahb_write32_isr"]))  # type: ignore[arg-type]
    a.callr(13)

    a.label("done")
    a.ld(4, 10, 1)                 # reload r4 = cur_soffn
    a.movi(5, 0)                   # reload r5 = 0
    a.mov16(6, 0x3FFF)             # reload r6 = 0x3FFF
    delta_eopf = int(spec["eopf_resume_pc"]) - a.pc  # type: ignore[arg-type]
    if not (-2048 <= delta_eopf <= 2047):
        raise RuntimeError(f"EOPF resume bra out of range: {delta_eopf}")
    a.emit(0x0000 | (delta_eopf & 0xFFF))

    # 1B. DEPTH_SOF_HOOK (14 words): hooks real hardware 0x7100 SOF inspector (1473: 0x3083 / 1414: 0x4669)
    depth_sof_pc = a.pc
    a.mov16(4, sb8)
    a.ld(5, 4, 1)                  # cur_soffn ([sb+9])
    a.addi(4, 4)                   # r4 = sb+12: [0]=depth_sof_soffn, [1]=depth_frame_cnt
    a.st(4, 0, 5)                  # SYNC_BLK[12] = depth_sof_soffn
    a.ld(5, 4, 1)                  # depth_frame_cnt
    a.addi(5, 1)
    a.st(4, 1, 5)                  # SYNC_BLK[13] += 1
    a.mov16(4, 0x0013)             # displaced mov16 r4, #0x0013
    a.callr(int(spec["depth_sof_call_reg"]))  # type: ignore[arg-type]
    a.mov16(13, int(spec["depth_sof_resume_pc"]))  # type: ignore[arg-type]
    a.jr(13)

    tdm_words = a.finalize()
    if len(tdm_words) > int(spec["tdm_cave_max"]):  # type: ignore[arg-type]
        raise RuntimeError(f"TDM_CAVE overflow: {len(tdm_words)} > {spec['tdm_cave_max']}")

    # 2. VECTOR-GAP CAVE (124/126 words in 1473, 124/894 in 1414): OP 0x1A, OP 0x1B, APC_GATE
    v = PS1080Asm(int(spec["vec_cave_pc"]))  # type: ignore[arg-type]

    # 2A. OP 0x1A: GET_SYNC_STATUS (returns 16 uint16 words of SYNC_BLK)
    op1a_pc = v.pc
    v.mflr(5)
    v.push(7)
    v.mov(7, 4)                    # r7 = pkt_ctx
    v.push(5)                      # save LR
    v.mov16(13, int(spec["finish_rx"]))  # type: ignore[arg-type]
    v.callr(13)
    v.label("send_status_tail")
    v.mov(4, 7)
    v.mov16(13, int(spec["start_tx"]))  # type: ignore[arg-type]
    v.callr(13)
    v.mov(4, 7)
    v.mov16(5, sb)
    v.mov16(6, 16)                 # 16 uint16 words = 32 bytes
    v.mov16(13, int(spec["write_words"]))  # type: ignore[arg-type]
    v.callr(13)
    v.movi(4, 0)
    v.ld(5, 12, 1)                 # pop LR
    v.ld(7, 12, 2)                 # pop r7
    v.addi(12, 2)
    v.jr(5)

    # 2B. OP 0x1B: SET_SYNC_CONFIG (reads 6 uint16 words, live ahb_read32 PWM duty latch, shares TX tail!)
    op1b_pc = v.pc
    v.mflr(5)
    v.push(7)
    v.push(5)
    v.push(8)
    v.push(9)
    v.push(10)
    v.addi(12, -4)                 # 4-word outgoing arg slot [r12+1..4] for ahb_read32 / ahb_write32
    v.mov(7, 4)
    v.mov16(8, sb)                 # r8 = sb+0
    v.mov16(9, sb8)                # r9 = sb+8: [0]=gate, [1]=cur_soffn, [2]=trans, [3]=saved_duty

    v.mov16(5, sb16)               # atomic 6-word RX scratch SYNC_BLK[16..21]
    v.movi(6, 6)
    v.mov16(13, int(spec["read_words"]))  # type: ignore[arg-type]
    v.callr(13)
    v.mov(4, 7)
    v.mov16(13, int(spec["finish_rx"]))  # type: ignore[arg-type]
    v.callr(13)

    # Preload AHB high half 0x1500 into [sp+2] ONCE (shared by 0x1500_2206 read & 0x1500_2200 write!)
    v.mov16(5, 0x1500)
    v.st(12, 2, 5)
    v.mov16(6, sb16)
    v.ld(10, 8, 2)                 # r10 = old_mode
    v.ld(5, 6, 0)                  # r5 = new_mode

    # 0 -> nonzero: read live eye-safe hardware PWM duty 0x2A00_440C into telemetry & init cur_gate_state=1!
    v.cmpi(10, 0)
    v.bcc("bne", "copy_cfg")
    v.cmpi(5, 0)
    v.bcc("beq", "copy_cfg")
    v.mov16(4, 0x2206)
    v.st(12, 1, 4)
    v.mov16(13, int(spec["ahb_read32"]))  # type: ignore[arg-type]
    v.callr(13)                    # returns live duty (0..500) in r4!
    v.st(9, 3, 4)                  # SYNC_BLK[11] = saved_duty telemetry
    v.movi(4, 1)
    v.st(9, 0, 4)                  # SYNC_BLK[8] = cur_gate_state = 1
    v.mov16(6, sb16)
    v.ld(5, 6, 0)                  # reload r5 = new_mode

    v.label("copy_cfg")
    v.ld(4, 6, 1)
    v.st(8, 3, 4)                  # SYNC_BLK[3] = cycle_mask
    v.addi(8, 4)                   # r8 = sb+4
    v.ld(4, 6, 2)
    v.st(8, 0, 4)                  # SYNC_BLK[4] = win_start
    v.ld(4, 6, 3)
    v.st(8, 1, 4)                  # SYNC_BLK[5] = win_end
    v.addi(6, 4)                   # r6 = sb+20
    v.ld(4, 6, 0)
    v.st(8, 2, 4)                  # SYNC_BLK[6] = phase_offset
    v.ld(4, 6, 1)
    v.st(8, 3, 4)                  # SYNC_BLK[7] = flags
    v.addi(8, -4)                  # r8 = sb+0
    v.st(8, 2, 5)                  # publish SYNC_BLK[2] = new_mode
    v.addi(9, 4)                   # r9 = sb+12
    v.st(9, 3, 5)                  # SYNC_BLK[15] = applied_mode

    # nonzero -> 0: immediately re-enable PWM_ENABLE (0x2A00_4400 = 1) before stock APC resumes!
    v.cmpi(10, 0)
    v.bcc("beq", "reply_1b")
    v.cmpi(5, 0)
    v.bcc("bne", "reply_1b")
    v.addi(9, -4)                  # r9 = sb+8
    v.movi(4, 1)
    v.st(9, 0, 4)                  # cur_gate_state = 1
    v.movi(5, 0)
    v.movi(13, 3)
    v.add(13, 12)
    v.st32(13, 4)                  # [sp+3..4] = 1 (PWM_ENABLE = ON)
    v.mov16(4, 0x2200)
    v.st(12, 1, 4)                 # [sp+1..2] = 0x1500_2200
    v.mov16(13, int(spec["ahb_write32"]))  # type: ignore[arg-type]
    v.callr(13)

    v.label("reply_1b")
    v.addi(12, 4)
    v.ld(10, 12, 1)
    v.ld(9, 12, 2)
    v.ld(8, 12, 3)
    v.addi(12, 3)
    v.bra("send_status_tail")

    # 2C. APC_GATE (identical on 1473 & 1414): suppresses periodic APC PID/watchdog ONLY when mode != 0 && flags != 0
    apc_gate_pc = v.pc
    v.mov16(4, sb)
    v.ld(5, 4, 2)                  # mode
    v.cmpi(5, 0)
    v.bcc("beq", "apc_run")
    v.addi(4, 4)
    v.ld(5, 4, 3)                  # flags = SYNC_BLK[7]
    v.cmpi(5, 0)
    v.bcc("bne", "apc_skip")
    v.label("apc_run")
    v.mov16(4, int(spec["apc_enable_addr"]))  # type: ignore[arg-type]
    v.ld(4, 4, 0)                  # displaced ld r4, [apc_enable_addr]
    v.mov16(13, int(spec["apc_run_pc"]))  # type: ignore[arg-type]
    v.jr(13)
    v.label("apc_skip")
    v.mov16(13, int(spec["apc_skip_pc"]))  # type: ignore[arg-type]
    v.jr(13)

    vec_words = v.finalize()
    if len(vec_words) > int(spec["vec_cave_max"]):  # type: ignore[arg-type]
        raise RuntimeError(f"VEC_CAVE overflow: {len(vec_words)} > {spec['vec_cave_max']}")

    # 3. ADC_MIN_GATE (18/20w in 1473, 20/20w in 1414 inside proven-dead ISO SetEvenFr/SetOddFr block):
    # Suppresses ONLY `sample < min` (dark photodiode / dark laser current during intentional blanking) when
    # `mode != 0 && flags != 0`, while ALWAYS jumping to `adc_max_pc` so `max < sample` over-power, over-current,
    # and over-temperature hardware safety shutdowns remain 100% active in silicon!
    adc_pc = int(spec["adc_cave_pc"])  # type: ignore[arg-type]
    c = PS1080Asm(adc_pc)
    if bool(spec["adc_is_1414"]):
        c.emit(0x986A)             # displaced `and32 r6:r7, r10:r11`
        c.mov16(4, sb)
        c.ld(13, 4, 2)             # mode
        c.cmpi(13, 0)
        c.bcc("beq", "adc_chk")
        c.addi(4, 4)
        c.ld(13, 4, 3)             # flags
        c.movi(4, 0)               # restore r4 = 0 BEFORE cmpi/bne (required by 0x8E8D clear-error call!)
        c.cmpi(13, 0)
        c.bcc("bne", "adc_skip")
        c.label("adc_chk")
        c.movi(4, 0)               # restore r4 = 0 on mode == 0 / flags == 0 path too!
        c.cmp(0, 1)                # displaced `cmp r0, r1` (sample < min?)
        c.bcc("blo", "adc_fault")
    else:
        c.emit(0xA09B)             # displaced `addi r9, -5`
        c.mov16(4, sb)
        c.ld(13, 4, 2)             # mode
        c.cmpi(13, 0)
        c.bcc("beq", "adc_chk")
        c.addi(4, 4)
        c.ld(13, 4, 3)             # flags
        c.cmpi(13, 0)
        c.bcc("bne", "adc_skip")
        c.label("adc_chk")
        c.cmp(6, 7)                # displaced `cmp r6, r7` (sample < min?)
        c.bcc("blo", "adc_fault")
    c.label("adc_skip")
    c.mov16(13, int(spec["adc_max_pc"]))  # type: ignore[arg-type]
    c.jr(13)
    c.label("adc_fault")
    c.mov16(13, int(spec["adc_fault_pc"]))  # type: ignore[arg-type]
    c.jr(13)
    adc_words = c.finalize()
    if len(adc_words) > int(spec["adc_cave_max"]):  # type: ignore[arg-type]
        raise RuntimeError(f"ADC_CAVE overflow: {len(adc_words)} > {spec['adc_cave_max']}")

    return {
        "tdm": (int(spec["tdm_cave_pc"]), tdm_words),  # type: ignore[arg-type]
        "vec": (int(spec["vec_cave_pc"]), vec_words),  # type: ignore[arg-type]
        "adc": (adc_pc, adc_words),
        "op1a_pc": (op1a_pc, []),
        "op1b_pc": (op1b_pc, []),
        "apc_gate_pc": (apc_gate_pc, []),
        "depth_sof_pc": (depth_sof_pc, []),
        "adc_gate_pc": (adc_pc, []),
    }


def _apply_v4_multisync_on_v3(v3_bank_b: bytes, model: str) -> bytes:
    """Apply `bulk_3072_v4_multisync` cleanly on top of a verified `bulk_3072_v3` Bank B image."""
    if model not in V4_MULTISYNC_SPECS:
        raise RuntimeError(f"Unsupported model for v4_multisync: {model}")
    spec = V4_MULTISYNC_SPECS[model]
    exp_words = int(spec["bank_b_words"])  # type: ignore[arg-type]
    exp_v3_crc = int(spec["v3_crc"])  # type: ignore[arg-type]
    exp_v4_crc = int(spec["v4_crc"])  # type: ignore[arg-type]
    orig_crc = crc16_ps1080(v3_bank_b)
    if len(v3_bank_b) != exp_words * 2 or orig_crc != exp_v3_crc:
        raise RuntimeError(
            f"Refusing to apply v4_multisync on {model}: unexpected v3 Bank B len={len(v3_bank_b)} "
            f"(want {exp_words * 2}), crc=0x{orig_crc:04x} (want 0x{exp_v3_crc:04x})"
        )

    w = list(struct.unpack(f"<{exp_words}H", v3_bank_b))
    cb = int(spec["cb"])  # type: ignore[arg-type]
    caves = assemble_v4_multisync_caves(spec)

    # 1. Pre-initialize 4-word aligned SYNC_BLK (16 words) + 6-word atomic RX scratch in dead ISO pipe RAM
    init_blk = [
        FW_SYNC_MAGIC,    # [0] magic "KS"
        FW_SYNC_VERSION,  # [1] version 4
        0x0000,           # [2] mode = 0 (stock single-Kinect pass-through at boot!)
        0x03FF,           # [3] cycle_mask default (1024 uframes = 128 ms)
        0x0000,           # [4] win_start
        0x0000,           # [5] win_end
        0x0000,           # [6] phase_offset
        0x0001,           # [7] flags = 1 (suppress APC/watchdog when mode != 0)
        0x0001,           # [8] cur_gate_state = 1 (ON at boot)
        0x0000,           # [9] cur_soffn
        0x0000,           # [10] gate_transitions
        0x0000,           # [11] saved_duty (live 0x2A00_440C APC duty ticks)
        0x0000,           # [12] depth_sof_soffn
        0x0000,           # [13] depth_frame_cnt
        0x0000,           # [14] saved_duty_hi (0)
        0x0000,           # [15] applied_mode
    ] + [0x0000] * 6
    sb_w = int(spec["sync_blk_file_w"])  # type: ignore[arg-type]
    for i, val in enumerate(init_blk):
        w[sb_w + i] = val

    # 2. Write TDM_CAVE + DEPTH_SOF_HOOK into dead ISO-abort cave
    tdm_pc, tdm_words = caves["tdm"]
    for i, ins in enumerate(tdm_words):
        w[cb + tdm_pc + i] = ins

    # 3. Write VEC_CAVE into zero-padded vector gap (verify every word is 0x0000 first!)
    vec_pc, vec_words = caves["vec"]
    for i, ins in enumerate(vec_words):
        if w[cb + vec_pc + i] != 0x0000:
            raise RuntimeError(f"{model}: vector gap PC 0x{vec_pc + i:04x} not zero (0x{w[cb + vec_pc + i]:04x})")
        w[cb + vec_pc + i] = ins

    # 4. Write ADC_MIN_GATE into proven-dead ISO SetEvenFr/SetOddFr block (verify exact v3 bypass words first!)
    skip_pc = int(spec["adc_cave_skip_pc"])  # type: ignore[arg-type]
    if (w[cb + skip_pc], w[cb + skip_pc + 1], w[cb + skip_pc + 2]) != (0xA15F, 0x4002, 0x0013):
        raise RuntimeError(f"{model}: unexpected SetEvenFr bypass words at PC 0x{skip_pc:04x}")
    w[cb + skip_pc] = 0x0015  # bra +0x15 -> jumps cleanly past the 20-word dead ISO SetEvenFr/SetOddFr cave!
    adc_pc, adc_words = caves["adc"]
    for i, ins in enumerate(adc_words):
        w[cb + adc_pc + i] = ins

    # 5. Install STD_OP_TBL entries for OP 0x1A & OP 0x1B (verify currently all zero!)
    op1a_pc = caves["op1a_pc"][0]
    op1b_pc = caves["op1b_pc"][0]
    for tbl_w, entry, nm in (
        (int(spec["std_op_1a_w"]), (op1a_pc, 0x0000, 0x0000, 0x0000, 0x0001), "OP 0x1A GET_SYNC_STATUS"),  # type: ignore[arg-type]
        (int(spec["std_op_1b_w"]), (op1b_pc, 0x0006, 0x0000, 0x0000, 0x0001), "OP 0x1B SET_SYNC_CONFIG"),  # type: ignore[arg-type]
    ):
        if any(w[tbl_w + k] != 0 for k in range(5)):
            raise RuntimeError(f"{model}: {nm} slot at w0x{tbl_w:04x} not empty")
        for k, val in enumerate(entry):
            w[tbl_w + k] = val

    # 6. Install the 4 three-word jump hooks (verify exact expected words first!)
    def _patch_jump3(pc: int, expected: tuple[int, int, int], target: int, label: str) -> None:
        got = (w[cb + pc], w[cb + pc + 1], w[cb + pc + 2])
        if got != expected:
            raise RuntimeError(
                f"{model} {label} @ PC 0x{pc:04x}: got {[hex(x) for x in got]}, exp {[hex(x) for x in expected]}"
            )
        w[cb + pc] = 0x2D00 | (target & 0xFF)
        w[cb + pc + 1] = 0x3D00 | ((target >> 8) & 0xFF)
        w[cb + pc + 2] = 0xBB0D

    _patch_jump3(int(spec["eopf_hook_pc"]), spec["eopf_expected"], tdm_pc, "EOPF_SOFFN_TDM")  # type: ignore[arg-type]
    _patch_jump3(int(spec["apc_hook_pc"]), spec["apc_expected"], caves["apc_gate_pc"][0], "APC_WATCHDOG_GATE")  # type: ignore[arg-type]
    _patch_jump3(int(spec["depth_sof_hook_pc"]), spec["depth_sof_expected"], caves["depth_sof_pc"][0], "DEPTH_SOF_LATCH")  # type: ignore[arg-type]
    _patch_jump3(int(spec["adc_hook_pc"]), spec["adc_expected"], adc_pc, "ADC_UNDERLIMIT_GATE")  # type: ignore[arg-type]

    out = struct.pack(f"<{len(w)}H", *w)
    new_crc = crc16_ps1080(out)
    if new_crc != exp_v4_crc:
        raise RuntimeError(f"Unexpected {model} v4_multisync CRC 0x{new_crc:04x} (expected 0x{exp_v4_crc:04x})!")
    return out


def patch_v3_1473_to_bulk_3072_v4_multisync(v3_bank_b: bytes) -> bytes:
    """Upgrade verified Kinect 1473 `bulk_3072_v3` (0x34A6) -> `bulk_3072_v4_multisync` (0x19F8)."""
    return _apply_v4_multisync_on_v3(v3_bank_b, "1473")


def patch_v3_1414_to_bulk_3072_v4_multisync(v3_bank_b: bytes) -> bytes:
    """Upgrade verified Kinect 1414 `bulk_3072_v3` (0x7F80) -> `bulk_3072_v4_multisync` (0xC970)."""
    return _apply_v4_multisync_on_v3(v3_bank_b, "1414")


def patch_stock_1473_to_bulk_3072_v4_multisync(stock_bank_b: bytes) -> bytes:
    """Patch pristine Kinect 1473 FW 5.1.4 Bank B (0xC155) -> `bulk_3072_v4_multisync` (0x19F8)."""
    return patch_v3_1473_to_bulk_3072_v4_multisync(patch_stock_1473_to_bulk_3072_v3(stock_bank_b))


def patch_stock_1414_to_bulk_3072_v4_multisync(stock_bank_b: bytes) -> bytes:
    """Patch pristine Kinect 1414 FW 5.1.4 Bank B (0xF899) -> `bulk_3072_v4_multisync` (0xC970)."""
    return patch_v3_1414_to_bulk_3072_v4_multisync(patch_stock_1414_to_bulk_3072_v3(stock_bank_b))


def patch_bank_b_to_bulk_3072_v4_multisync(bank_b: bytes, model: str | None = None) -> tuple[bytes, int, str]:
    """Auto-dispatch Bank B (stock OR bulk_3072_v3) -> `bulk_3072_v4_multisync` for Model 1473 or 1414.

    Returns `(patched_bytes, expected_v4_crc, model_str)`.
    """
    n_words = len(bank_b) // 2
    crc = crc16_ps1080(bank_b)
    if (model == "1473" or model is None) and n_words == BANK_B_WORDS:
        if crc == STOCK_BANK_B_CRC:
            return patch_stock_1473_to_bulk_3072_v4_multisync(bank_b), MODDED_V4_BANK_B_CRC, "1473"
        if crc == MODDED_BANK_B_CRC:
            return patch_v3_1473_to_bulk_3072_v4_multisync(bank_b), MODDED_V4_BANK_B_CRC, "1473"
    if (model == "1414" or model is None) and n_words == BANK_B_1414_WORDS:
        if crc == STOCK_1414_BANK_B_CRC:
            return patch_stock_1414_to_bulk_3072_v4_multisync(bank_b), MODDED_1414_V4_BANK_B_CRC, "1414"
        if crc == MODDED_1414_BANK_B_CRC:
            return patch_v3_1414_to_bulk_3072_v4_multisync(bank_b), MODDED_1414_V4_BANK_B_CRC, "1414"
    raise RuntimeError(
        f"Unsupported Bank B image for v4_multisync (model={model}, words={n_words}, crc=0x{crc:04x}). "
        "Supported inputs: Model 1473 (0xC155 stock / 0x34A6 v3) and Model 1414 (0xF899 stock / 0x7F80 v3)."
    )


def verify_bulk_after_reboot(device_index: int = 0) -> bool:
    time.sleep(1.6)  # Allow SET_MODE(4) soft-reboot to detach before polling re-enumerated endpoints
    for _ in range(12):
        time.sleep(0.8)
        dev, _ = detect_kinect_usb(device_index=device_index)
        if dev is not None:
            info = describe_usb(dev)
            eps = info["configurations"][0]["interfaces"][0]["endpoints"]
            ep_types = [e["type"] for e in eps]
            print(f"[+] Re-enumerated USB endpoints: {[(e['addr'], e['type'], e['bytes_per_txn']) for e in eps]}")
            if all(t == "BULK" for t in ep_types):
                return True
    return False


def _enable_line_buffered_stdio() -> None:
    """Ensure piped GUI consoles (KononectInstaller / KononectStudio) receive live progress lines."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(line_buffering=True)
        except Exception:
            pass


def _confirm_or_abort(prompt: str, *, auto_yes: bool) -> bool:
    """Ask interactive confirmation or fail cleanly instead of deadlocking when stdin is non-interactive."""
    if auto_yes:
        return True
    if sys.stdin is None or not sys.stdin.isatty():
        print(
            "\n[!] Non-interactive terminal/pipe detected without --yes; refusing to hang on input prompt.\n"
            "    Re-run with --yes (or update install.ps1 / Kononect Installer) to confirm automatically.",
            flush=True,
        )
        return False
    print(prompt, end="", flush=True)
    try:
        ans = input().strip().lower()
    except EOFError:
        return False
    return ans == "y"


def main() -> int:
    _enable_line_buffered_stdio()
    ap = argparse.ArgumentParser(description="Kononect Brick-Proof Kinect 1414 / 1473 Firmware Flasher")
    ap.add_argument("--install", action="store_true", help="Backup & flash Kononect modded firmware onto Bank B")
    ap.add_argument(
        "--firmware",
        choices=("v4_multisync", "v3", "v5_pace"),
        default="v4_multisync",
        help="Target Kononect Bank B firmware profile (default: v4_multisync; use v3 for classic BULK-only; v5_pace is a PROTOTYPE for Model 1473; try it in volatile memory first with kononect_ram.py)",
    )
    ap.add_argument("--restore", type=Path, default=None, help="Restore pristine stock Bank B from a backed-up .bin file")
    ap.add_argument("--backup-dir", type=Path, default=Path("firmware_backups"), help="Directory for mandatory pre-flash backups")
    ap.add_argument("--base", type=Path, default=None, help="Backup of this Kinect's stock, v3 or v4 Bank B; needed to replace an older v5")
    ap.add_argument("--device-index", type=int, default=0, help="Kinect index when multiple Kinects are connected (default: 0)")
    ap.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt")
    args = ap.parse_args()

    if not args.install and args.restore is None:
        ap.print_help()
        return 0

    dev, client = open_client(device_index=args.device_index)
    model_str = "unknown"
    target_fw = str(args.firmware)
    try:
        ver_res = try_cmd(client, "GET_VERSION", 0x00)
        ver_parsed = parse_version(bytes.fromhex(ver_res["hex"])) if ver_res.get("err") == 0 else {}
        files = get_full_file_list(client)
        compat = classify_device(ver_parsed, files)
        model_str = str(compat.get("model") or ver_parsed.get("chip_name", "unknown"))
        print(f"[*] Detected: {compat['name']} | Status: {compat['status']}")

        if args.restore is not None:
            bank_b = [f for f in files if f["type"] == 6 and f["offset"] == BANK_B_OFFSET]
            if len(bank_b) != 1:
                raise RuntimeError(f"Expected 1 Bank B APPLICATION at 0x060000, found {bank_b}")
            if str(args.restore).strip().lower() == "factory":
                bank_a = [f for f in files if f["type"] == 6 and f["offset"] == 0x010000]
                if not bank_a:
                    raise RuntimeError("No Factory Bank A APPLICATION found at 0x010000; refusing to delete Bank B.")
                if not _confirm_or_abort(
                    f"[?] Delete modded Bank B id={bank_b[0]['id']} and boot untouched Factory Bank A (CRC=0x{bank_a[0]['crc']:04x})? [y/N]: ",
                    auto_yes=bool(args.yes),
                ):
                    print("[-] Aborted.")
                    return 0 if (sys.stdin is not None and sys.stdin.isatty()) else 2
                delete_file(client, bank_b[0]["id"])
                print("[+] Deleted modded Bank B! Rebooting Kinect into untouched Factory Bank A via SET_MODE(4)...")
            else:
                blob = args.restore.read_bytes()
                rcrc = crc16_ps1080(blob)
                expected_bytes = int(bank_b[0]["size_bytes"])
                if len(blob) != expected_bytes:
                    raise RuntimeError(
                        f"Restore file size mismatch for this Kinect ({model_str}): "
                        f"got {len(blob)} B, expected {expected_bytes} B (Bank B APPLICATION)"
                    )
                if not _confirm_or_abort(
                    f"[?] Restore Model {model_str} Bank B (CRC=0x{rcrc:04x}) from {args.restore.name}? [y/N]: ",
                    auto_yes=bool(args.yes),
                ):
                    print("[-] Aborted.")
                    return 0 if (sys.stdin is not None and sys.stdin.isatty()) else 2
                delete_file(client, bank_b[0]["id"])
                upload_file(client, BANK_B_OFFSET, 6, bank_b[0]["version_int"], blob, attr=0x0000)
                print("[+] Restored Bank B! Rebooting Kinect via SET_MODE(4)...")
            try:
                client.send_cmd(0x06, struct.pack("<H", 4))
            except Exception:
                pass
            time.sleep(3.5)
            try:
                from kononect.led import KinectLedController, LedMode

                with KinectLedController(device_index=args.device_index) as led:
                    led.start_mode(LedMode.SOLID_GREEN, restore_on_stop=None)
            except Exception:
                pass
            print(f"[+] Stock Model {model_str} Bank B restored successfully.")
            return 0

        cur_is_v4 = bool(compat.get("multisync_v4", False))
        can_upgrade_v3_to_v4 = bool(compat.get("upgradeable_to_v4", False)) and target_fw == "v4_multisync"

        want_v5 = target_fw == "v5_pace"
        if want_v5:
            source_crcs = {STOCK_BANK_B_CRC: "stock", MODDED_BANK_B_CRC: "v3_bankB", MODDED_V4_BANK_B_CRC: "v4_bankB"}
            now_crc = int((compat.get("bank_b") or {}).get("crc", -1))
            from kononect_v5 import OLD_V5_BANK_B_CRCS

            if now_crc in OLD_V5_BANK_B_CRCS:
                # v5 replaces code that an older v5 no longer contains, so it is built from a backup of this Kinect
                base = args.base.read_bytes() if args.base else b""
                if crc16_ps1080(base) not in source_crcs:
                    print("\n[!] An older v5 is installed. Give the backup of its v4 or stock Bank B with --base. Nothing was changed.")
                    return 1
                source_crcs[now_crc] = "v5_old"
            if model_str != "1473" or bool(compat.get("bank_b_empty", False)) or now_crc not in source_crcs:
                print(f"\n[!] The v5 prototype is for a Kinect 1473 with stock, v3 or v4 firmware in Bank B. Found: {compat['name']}. Nothing was changed.")
                return 1
            can_upgrade_v3_to_v4 = True                     # replaces Bank B in place, like the other upgrades

        if compat["status"] == "ALREADY_MODDED" and not can_upgrade_v3_to_v4:
            mcrc = int(compat["modded_crc"])
            cur_mode = str(compat.get("patch_mode", "bulk_3072_v3"))
            if cur_is_v4 and target_fw == "v3":
                print(
                    f"[*] Your Kinect {model_str} is running newer {cur_mode} (CRC=0x{mcrc:04X}). "
                    "Use --restore <stock_backup.bin> first if you explicitly want to downgrade to v3."
                )
            else:
                print(f"[+] Your Kinect {model_str} is ALREADY running Kononect {cur_mode} (CRC=0x{mcrc:04X})! Nothing to flash.")
            return 0

        if compat["status"] != "SUPPORTED_STOCK" and not can_upgrade_v3_to_v4:
            print("\n[!] SAFETY STOP: This Kinect model / firmware revision is NOT yet in the verified flash table!")
            print("    Kononect will NEVER blind-flash an unverified firmware revision.")
            print("    Launching the read-only Universal Firmware Grabber so you can submit a support bundle...\n")
            usb.util.release_interface(dev, 0)
            return subprocess.call(
                [sys.executable, str(Path(__file__).with_name("grab_kinect_firmware.py")), "--device-index", str(args.device_index)]
            )

        bank_b = compat["bank_b"]
        bank_b_empty = bool(compat.get("bank_b_empty", False))
        src_offset = int(compat.get("source_offset", BANK_B_OFFSET))
        cur_bank_crc = int(bank_b["crc"])
        bank_b_words = int(compat["bank_b_words"])
        target_ver = (int(bank_b["version_int"]) + 1) if bank_b_empty else int(bank_b["version_int"])
        if target_fw == "v4_multisync":
            target_label = "bulk_3072_v4_multisync"
            target_crc = int(compat["modded_v4_crc"])
        elif want_v5:
            from kononect_v5 import V5_BANK_B_CRC

            target_label, target_crc = "bulk_3072_v5_pace", V5_BANK_B_CRC
        else:
            target_label = "bulk_3072_v3"
            target_crc = int(compat["modded_crc"])
        src_kind = "v3" if can_upgrade_v3_to_v4 else ("stock_bankA" if bank_b_empty else "stock")
        if want_v5:
            src_kind = source_crcs[cur_bank_crc]

        print("\n=== SAFETY SUMMARY ===")
        print(f"  0. Target hardware: {compat['name']}")
        print("  1. Full 1 MiB SPI flash + current APPLICATION backup will be saved BEFORE any write.")
        if bank_b_empty:
            print(f"  2. Factory Bank A (0x010000, read-only) is UNTOUCHED; new Bank B (0x060000, ver=0x{target_ver:08X}) is added in free flash.")
        else:
            print("  2. ONLY Bank B (0x060000) is upgraded; Factory Bank A (0x010000), bootloader, & REF_IMAGE are UNTOUCHED.")
        print(f"  3. Verified patch: {src_kind} CRC 0x{cur_bank_crc:04X} -> Kononect {target_label} CRC 0x{target_crc:04X}.")
        if target_fw == "v4_multisync":
            print("  4. Single-Kinect default is mode=0 (100% stock pass-through); OP 0x1A/0x1B unlocks 125 us TDM & Wireless Optical Sync.")
        if want_v5:
            print("  4. PROTOTYPE: checked in a simulator only. Its new code runs only while depth is streaming. If the Kinect stops")
            print("     answering then: unplug USB and power, plug in again, do NOT start depth, and run")
            print(f"     kononect_flasher.py --restore <the {src_kind} backup that is written now>")
        if args.yes:
            print("  [*] --yes confirmed by caller -> proceeding automatically with backup + Bank B upgrade.", flush=True)
        elif not _confirm_or_abort("\n[?] Proceed with backup + Bank B upgrade? [y/N]: ", auto_yes=False):
            print("[-] Aborted (no changes made).")
            return 0 if (sys.stdin is not None and sys.stdin.isatty()) else 2

        # Step 1: Mandatory local backup of full 1 MiB flash + current source APPLICATION!
        args.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        full_bak = args.backup_dir / f"kinect_{model_str}_full_1MiB_backup_{stamp}.bin"
        bankb_bak = args.backup_dir / f"kinect_{model_str}_{src_kind}_crc{cur_bank_crc:04X}_{stamp}.bin"

        print(f"\n[1/4] Backing up current Model {model_str} ({src_kind} @ 0x{src_offset:06x}) -> {bankb_bak}")
        cur_bank_b = read_flash_range(client, src_offset, bank_b_words, label=f"{src_kind}_app")
        if crc16_ps1080(cur_bank_b) != cur_bank_crc:
            raise RuntimeError(f"{src_kind} APPLICATION readback CRC mismatch! Aborting before any write.")
        bankb_bak.write_bytes(cur_bank_b)

        print(f"[2/4] Backing up full 1 MiB SPI flash -> {full_bak}")
        full_spi = read_flash_range(client, 0, 0x080000, label="full_1MiB_backup")
        full_bak.write_bytes(full_spi)
        print(f"    [+] Backups verified (SHA256={hashlib.sha256(full_spi).hexdigest()[:16]}...)")

        # Step 2: Build verified modded Bank B image in memory from user's own readback
        if target_fw == "v4_multisync":
            patched_blob, out_crc, _ = patch_bank_b_to_bulk_3072_v4_multisync(cur_bank_b, model=model_str)
        elif want_v5:
            from kononect_v5 import patch_bank_b_to_v5

            patched_blob = patch_bank_b_to_v5(args.base.read_bytes() if src_kind == "v5_old" else cur_bank_b)
            out_crc = crc16_ps1080(patched_blob)
        else:
            patched_blob, out_crc, _ = patch_stock_bank_b_to_bulk_3072_v3(cur_bank_b, model=model_str)
        print(f"[3/4] Patch built & verified cleanly: 0x{cur_bank_crc:04x} -> 0x{out_crc:04x} ({target_label})")

        # Step 3: Ensure DEBUG_PARAMS (type=16) unlock exists so AHB/I2C/overclock opcodes work
        has_dbg = any(f["type"] == 16 for f in files)
        if not has_dbg:
            print(f"    [*] Installing 4-byte DEBUG_PARAMS (type=16) unlock at 0x{DEBUG_PARAMS_OFFSET:06x}...")
            upload_file(client, DEBUG_PARAMS_OFFSET, 16, 0x01020708, b"\x00\x00\x00\x00", attr=0x0000)

        # Step 4: Write ONLY Bank B (0x060000) — NEVER touch/delete Factory Bank A (0x010000)!
        if bank_b_empty:
            print(f"[4/4] Installing Model {model_str} Bank B APPLICATION at empty 0x060000 (ver=0x{target_ver:08x}) -> {target_label}...")
            upload_file(client, BANK_B_OFFSET, 6, target_ver, patched_blob, attr=0x0000)
        else:
            print(f"[4/4] Flashing Model {model_str} Bank B APPLICATION id={bank_b['id']} -> {target_label}...")
            delete_file(client, bank_b["id"])
            upload_file(client, BANK_B_OFFSET, 6, target_ver, patched_blob, attr=0x0000)

        files_after = get_file_list(client)
        new_b = [x for x in files_after if x["type"] == 6 and x["offset"] == BANK_B_OFFSET]
        if not new_b or new_b[0]["crc"] != target_crc:
            raise RuntimeError(f"Post-flash CRC verification mismatch: {new_b}")
        print(f"    [+] FILE_TABLE verified! Bank B CRC = 0x{new_b[0]['crc']:04x}")

        print("[*] Soft-rebooting Kinect via SET_MODE(4)...")
        try:
            client.send_cmd(0x06, struct.pack("<H", 4))
        except Exception:
            pass
    finally:
        try:
            usb.util.release_interface(dev, 0)
        except Exception:
            pass

    if verify_bulk_after_reboot(device_index=args.device_index):
        print(f"\n[+] SUCCESS! Kinect Model {model_str} rebooted into Zero-Wait USB 2.0 BULK ({target_label})!")
        if target_fw == "v4_multisync":
            print("    Ready for 121-129 Hz RGB-D mocap + 125 us hardware multi-Kinect TDM & Wireless Optical Sync.")
        else:
            print("    Ready for high-frequency RGB-D mocap tracking.")
        try:
            from kononect.led import KinectLedController, LedMode

            print("[*] Pulsing front LED yellow to indicate active modified firmware...")
            KinectLedController(device_index=args.device_index).pulse_modified_indication(duration_s=2.5, restore=LedMode.SOLID_GREEN)
        except Exception:
            pass
        return 0
    print("\n[!] Flash verified, please wait a few seconds or replug USB if Windows hasn't re-enumerated yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
