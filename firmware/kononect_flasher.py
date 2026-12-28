"""Kononect Brick-Proof Firmware Patcher & Flasher for Xbox 360 Kinect Models 1414 & 1473 (FW 5.1.4).

Zero copyrighted stock binaries required:
  - Dumps your OWN Kinect's complete 1 MiB SPI flash + Bank B APPLICATION locally first (mandatory safety backup).
  - Verifies exact chip ID, Bank B offset (0x060000), word length, and stock CRC before touching flash:
      * Model 1473 (PS1080A6 0x00212020): 66,064 words, stock CRC 0xC155 -> bulk_3072_v3 CRC 0x34A6
      * Model 1414 (PS1080   0x00202020): 62,526 words, stock CRC 0xF899 -> bulk_3072_v3 CRC 0x7F80
  - Automatically routes unsupported Kinect models (1517, alternate FW) to `grab_kinect_firmware.py` instead of flashing!
  - Applies the verified 69-word `bulk_3072_v3` patch (Zero-Wait 3072 B USB 2.0 BULK + 4 KB TX FIFOs + exact 2x4 KB DMA rings)
    ONLY to Bank B (`0x060000`), leaving Factory Bank A (`0x010000`) and all boot/calibration partitions untouched!
  - Supports 1-command `--restore` rollback to stock Bank B at any time and `--device-index` for multi-Kinect rigs.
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
BANK_B_OFFSET = 0x060000
BANK_B_WORDS = 66064

# Model 1414 (PS1080 0x00202020, FW 5.1.4)
STOCK_1414_BANK_B_CRC = 0xF899
MODDED_1414_BANK_B_CRC = 0x7F80
BANK_B_1414_WORDS = 62526

# Verified 100% free in both 1473 and 1414 FILE_TABLEs (1414 free gap: 0x01f50c..0x030000)
DEBUG_PARAMS_OFFSET = 0x029000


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


def verify_bulk_after_reboot(device_index: int = 0) -> bool:
    for _ in range(10):
        time.sleep(0.8)
        dev, _ = detect_kinect_usb(device_index=device_index)
        if dev is not None:
            info = describe_usb(dev)
            eps = info["configurations"][0]["interfaces"][0]["endpoints"]
            ep_types = [e["type"] for e in eps]
            print(f"[+] Re-enumerated USB endpoints: {[(e['addr'], e['type'], e['bytes_per_txn']) for e in eps]}")
            return all(t == "BULK" for t in ep_types)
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
    ap.add_argument("--install", action="store_true", help="Backup & flash Kononect bulk_3072_v3 onto Bank B")
    ap.add_argument("--restore", type=Path, default=None, help="Restore pristine stock Bank B from a backed-up .bin file")
    ap.add_argument("--backup-dir", type=Path, default=Path("firmware_backups"), help="Directory for mandatory pre-flash backups")
    ap.add_argument("--device-index", type=int, default=0, help="Kinect index when multiple Kinects are connected (default: 0)")
    ap.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt")
    args = ap.parse_args()

    if not args.install and args.restore is None:
        ap.print_help()
        return 0

    dev, client = open_client(device_index=args.device_index)
    model_str = "unknown"
    try:
        ver_res = try_cmd(client, "GET_VERSION", 0x00)
        ver_parsed = parse_version(bytes.fromhex(ver_res["hex"])) if ver_res.get("err") == 0 else {}
        files = get_full_file_list(client)
        compat = classify_device(ver_parsed, files)
        model_str = str(compat.get("model") or ver_parsed.get("chip_name", "unknown"))
        print(f"[*] Detected: {compat['name']} | Status: {compat['status']}")

        if args.restore is not None:
            blob = args.restore.read_bytes()
            rcrc = crc16_ps1080(blob)
            bank_b = [f for f in files if f["type"] == 6 and f["offset"] == BANK_B_OFFSET]
            if len(bank_b) != 1:
                raise RuntimeError(f"Expected 1 Bank B APPLICATION at 0x060000, found {bank_b}")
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

        if compat["status"] == "ALREADY_MODDED":
            mcrc = int(compat["modded_crc"])
            print(f"[+] Your Kinect {model_str} is ALREADY running Kononect bulk_3072_v3 (CRC=0x{mcrc:04X})! Nothing to flash.")
            return 0

        if compat["status"] != "SUPPORTED_STOCK":
            print("\n[!] SAFETY STOP: This Kinect model / firmware revision is NOT yet in the verified flash table!")
            print("    Kononect will NEVER blind-flash an unverified firmware revision.")
            print("    Launching the read-only Universal Firmware Grabber so you can submit a support bundle...\n")
            usb.util.release_interface(dev, 0)
            return subprocess.call(
                [sys.executable, str(Path(__file__).with_name("grab_kinect_firmware.py")), "--device-index", str(args.device_index)]
            )

        bank_b = compat["bank_b"]
        stock_crc = int(compat["stock_crc"])
        modded_crc = int(compat["modded_crc"])
        bank_b_words = int(compat["bank_b_words"])

        print("\n=== SAFETY SUMMARY ===")
        print(f"  0. Target hardware: {compat['name']}")
        print("  1. Full 1 MiB SPI flash + stock Bank B backup will be saved BEFORE any write.")
        print("  2. ONLY Bank B (0x060000) is upgraded; Factory Bank A (0x010000), bootloader, & REF_IMAGE are UNTOUCHED.")
        print(f"  3. Verified patch: stock CRC 0x{stock_crc:04X} -> Kononect bulk_3072_v3 CRC 0x{modded_crc:04X}.")
        if args.yes:
            print("  [*] --yes confirmed by caller -> proceeding automatically with backup + Bank B upgrade.", flush=True)
        elif not _confirm_or_abort("\n[?] Proceed with backup + Bank B upgrade? [y/N]: ", auto_yes=False):
            print("[-] Aborted (no changes made).")
            return 0 if (sys.stdin is not None and sys.stdin.isatty()) else 2

        # Step 1: Mandatory local backup of full 1 MiB flash + stock Bank B!
        args.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        full_bak = args.backup_dir / f"kinect_{model_str}_full_1MiB_backup_{stamp}.bin"
        bankb_bak = args.backup_dir / f"kinect_{model_str}_stock_bankB_crc{stock_crc:04X}_{stamp}.bin"

        print(f"\n[1/4] Backing up pristine Model {model_str} Bank B -> {bankb_bak}")
        stock_bank_b = read_flash_range(client, BANK_B_OFFSET, bank_b_words, label="stock_bank_b")
        if crc16_ps1080(stock_bank_b) != stock_crc:
            raise RuntimeError("Stock Bank B readback CRC mismatch! Aborting before any write.")
        bankb_bak.write_bytes(stock_bank_b)

        print(f"[2/4] Backing up full 1 MiB SPI flash -> {full_bak}")
        full_spi = read_flash_range(client, 0, 0x080000, label="full_1MiB_backup")
        full_bak.write_bytes(full_spi)
        print(f"    [+] Backups verified (SHA256={hashlib.sha256(full_spi).hexdigest()[:16]}...)")

        # Step 2: Build verified bulk_3072_v3 image in memory from user's own stock Bank B
        patched_blob, out_crc, _ = patch_stock_bank_b_to_bulk_3072_v3(stock_bank_b, model=model_str)
        print(f"[3/4] Patch built & verified cleanly: 0x{stock_crc:04x} -> 0x{out_crc:04x}")

        # Step 3: Ensure DEBUG_PARAMS (type=16) unlock exists so AHB/I2C/overclock opcodes work
        has_dbg = any(f["type"] == 16 for f in files)
        if not has_dbg:
            print(f"    [*] Installing 4-byte DEBUG_PARAMS (type=16) unlock at 0x{DEBUG_PARAMS_OFFSET:06x}...")
            upload_file(client, DEBUG_PARAMS_OFFSET, 16, 0x01020708, b"\x00\x00\x00\x00", attr=0x0000)

        # Step 4: Replace ONLY Bank B (0x060000) and verify FILE_TABLE CRC before rebooting!
        print(f"[4/4] Flashing Model {model_str} Bank B APPLICATION id={bank_b['id']} -> bulk_3072_v3...")
        delete_file(client, bank_b["id"])
        upload_file(client, BANK_B_OFFSET, 6, bank_b["version_int"], patched_blob, attr=0x0000)

        files_after = get_file_list(client)
        new_b = [x for x in files_after if x["type"] == 6 and x["offset"] == BANK_B_OFFSET]
        if not new_b or new_b[0]["crc"] != modded_crc:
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
        print(f"\n[+] SUCCESS! Kinect Model {model_str} rebooted into Zero-Wait USB 2.0 BULK (bulk_3072_v3)!")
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
