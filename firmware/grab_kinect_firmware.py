"""Kononect Universal Kinect Firmware Grabber & Compatibility Checker (Strictly Read-Only).

Supports ALL Xbox 360 Kinect / Kinect for Windows / PrimeSense PS1080 devices:
  - Xbox 360 Kinect Model 1414 (PS1080 0x00202020, FW 5.1.4 -> supported out of the box!)
  - Xbox 360 Kinect Model 1473 (PS1080A6 0x00212020, FW 5.1.4 -> supported out of the box!)
  - Kinect for Windows Model 1517 (PID 0x02BF)
  - Any alternate firmware revision or PrimeSense PS1000/PS1080 derivative

What this tool does (100% READ-ONLY — never writes to flash or modifies registers):
  1. Detects connected Kinect camera USB devices (VID 0x045E / 0x1D27) and inspects descriptors.
  2. Queries PS1080 hardware/firmware version, chip ID, FPGA revision, CMOS presets, and FILE_TABLE.
  3. Checks whether the device matches a verified Kononect `bulk_3072_v3` or `bulk_3072_v4_multisync` patch profile.
  4. Safely dumps onboard SPI flash via OPCODE 0x19 (READ_FLASH):
     - Saves a COMPLETE local backup (`<out>/local_backup_<id>.bin`) for your own brick-proof recovery.
     - Packages a compact, privacy-safe Support Bundle (`.zip`, ~150-300 KB) containing `hardware_report.json`
       and the `APPLICATION` firmware partitions (redacting serial numbers and excluding unit-specific
       `REF_IMAGE` calibration maps) ready to attach to a GitHub Issue on `phystools/kononect`!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import libusb_package
    import usb.core
    import usb.util
except ImportError as exc:
    print(f"[!] Missing USB dependency ({exc}). Run `install.ps1` or `pip install pyusb libusb-package` first.")
    raise SystemExit(1)

from probe_ps1080 import NACK_NAMES, PS1080Client, describe_usb, parse_version, try_cmd

SUPPORTED_VIDS_PIDS: list[tuple[int, int, str]] = [
    (0x045E, 0x02AE, "Xbox 360 Kinect Camera (1414 / 1473)"),
    (0x045E, 0x02BF, "Kinect for Windows v1 Camera (1517)"),
    (0x1D27, 0x0600, "PrimeSense PS1080 / Carmine 1.08"),
    (0x1D27, 0x0601, "PrimeSense PS1080 / Carmine 1.09"),
]

# Known verified patch profiles (chip_id, bank_b_offset, bank_b_size_words, crc -> profile)
VERIFIED_PROFILES: dict[tuple[str, int, int, int], dict[str, Any]] = {
    ("0x00212020", 0x060000, 66064, 0xC155): {
        "name": "Xbox 360 Kinect Model 1473 (PS1080A6, FW 5.1.4 Stock)",
        "model": "1473",
        "status": "SUPPORTED_STOCK",
        "patch_mode": "bulk_3072_v4_multisync",
        "stock_crc": 0xC155,
        "modded_crc": 0x34A6,
        "modded_v4_crc": 0x19F8,
        "multisync_v4": False,
        "bank_b_words": 66064,
        "notes": "100% supported! Run `kononect_flasher.py --install` to safely upgrade Bank B to bulk_3072_v4_multisync (CRC 0x19F8).",
    },
    ("0x00212020", 0x060000, 66064, 0x34A6): {
        "name": "Xbox 360 Kinect Model 1473 (Kononect bulk_3072_v3 Modded)",
        "model": "1473",
        "status": "ALREADY_MODDED",
        "patch_mode": "bulk_3072_v3",
        "stock_crc": 0xC155,
        "modded_crc": 0x34A6,
        "modded_v4_crc": 0x19F8,
        "multisync_v4": False,
        "upgradeable_to_v4": True,
        "bank_b_words": 66064,
        "notes": "Running Kononect bulk_3072_v3 (121-129 Hz BULK). Run `kononect_flasher.py --install` to upgrade in-place to bulk_3072_v4_multisync (CRC 0x19F8) for hardware multi-Kinect sync!",
    },
    ("0x00212020", 0x060000, 66064, 0x19F8): {
        "name": "Xbox 360 Kinect Model 1473 (Kononect bulk_3072_v4_multisync Modded)",
        "model": "1473",
        "status": "ALREADY_MODDED",
        "patch_mode": "bulk_3072_v4_multisync",
        "stock_crc": 0xC155,
        "modded_crc": 0x19F8,
        "modded_v3_crc": 0x34A6,
        "modded_v4_crc": 0x19F8,
        "multisync_v4": True,
        "bank_b_words": 66064,
        "notes": "Already running Kononect bulk_3072_v4_multisync (121-129 Hz BULK + 125 us USB-SOFFN TDM & Wireless Optical Multi-Kinect Sync)!",
    },
    ("0x00212020", 0x060000, 66064, 0x0C4B): {
        "name": "Xbox 360 Kinect Model 1473 (Kononect bulk_3072_v5_pace PROTOTYPE)",
        "model": "1473",
        "status": "ALREADY_MODDED",
        "patch_mode": "bulk_3072_v5_pace",
        "stock_crc": 0xC155,
        "modded_crc": 0x0C4B,
        "modded_v3_crc": 0x34A6,
        "modded_v4_crc": 0x19F8,
        "multisync_v4": True,
        "bank_b_words": 66064,
        "notes": "Running the v5 prototype (v4 plus depth time stamps and exact depth pacing). Go back with `kononect_flasher.py --restore BACKUP.bin`.",
    },
    ("0x00212020", 0x060000, 66064, 0xD1E9): {
        "name": "Xbox 360 Kinect Model 1473 (Kononect bulk_3072_v5_pace PROTOTYPE, first revision)",
        "model": "1473",
        "status": "ALREADY_MODDED",
        "patch_mode": "bulk_3072_v5_pace",
        "stock_crc": 0xC155,
        "modded_crc": 0xD1E9,
        "modded_v3_crc": 0x34A6,
        "modded_v4_crc": 0x19F8,
        "multisync_v4": True,
        "bank_b_words": 66064,
        "notes": "Running the first v5 prototype. A newer one: `--install --firmware v5_pace --base YOUR_V4_BACKUP.bin`. Go back with `kononect_flasher.py --restore BACKUP.bin`.",
    },
    ("0x00202020", 0x060000, 62526, 0xF899): {
        "name": "Xbox 360 Kinect Model 1414 (PS1080, FW 5.1.4 Stock)",
        "model": "1414",
        "status": "SUPPORTED_STOCK",
        "patch_mode": "bulk_3072_v4_multisync",
        "stock_crc": 0xF899,
        "modded_crc": 0x7F80,
        "modded_v4_crc": 0xC970,
        "multisync_v4": False,
        "bank_b_words": 62526,
        "notes": "100% supported! Run `kononect_flasher.py --install` to safely upgrade Bank B to bulk_3072_v4_multisync (CRC 0xC970).",
    },
    ("0x00202020", 0x060000, 62526, 0x7F80): {
        "name": "Xbox 360 Kinect Model 1414 (Kononect bulk_3072_v3 Modded)",
        "model": "1414",
        "status": "ALREADY_MODDED",
        "patch_mode": "bulk_3072_v3",
        "stock_crc": 0xF899,
        "modded_crc": 0x7F80,
        "modded_v4_crc": 0xC970,
        "multisync_v4": False,
        "upgradeable_to_v4": True,
        "bank_b_words": 62526,
        "notes": "Running Kononect bulk_3072_v3 (MT9M112 + MT9M001 BULK). Run `kononect_flasher.py --install` to upgrade in-place to bulk_3072_v4_multisync (CRC 0xC970) for hardware multi-Kinect sync!",
    },
    ("0x00212020", 0x010000, 66064, 0xC155): {
        "name": "Xbox 360 Kinect Model 1473 (PS1080A6, Factory FW 5.1.4 Bank A Only)",
        "model": "1473",
        "status": "SUPPORTED_STOCK",
        "patch_mode": "bulk_3072_v4_multisync",
        "stock_crc": 0xC155,
        "modded_crc": 0x34A6,
        "modded_v4_crc": 0x19F8,
        "multisync_v4": False,
        "bank_b_empty": True,
        "source_offset": 0x010000,
        "bank_b_words": 66064,
        "notes": "100% supported! Factory Bank A (0x010000) is untouched; `kononect_flasher.py --install` installs bulk_3072_v4_multisync (CRC 0x19F8) into empty Bank B (0x060000).",
    },
    ("0x00202020", 0x010000, 62526, 0xF899): {
        "name": "Xbox 360 Kinect Model 1414 (PS1080, Factory FW 5.1.4 Bank A Only)",
        "model": "1414",
        "status": "SUPPORTED_STOCK",
        "patch_mode": "bulk_3072_v4_multisync",
        "stock_crc": 0xF899,
        "modded_crc": 0x7F80,
        "modded_v4_crc": 0xC970,
        "multisync_v4": False,
        "bank_b_empty": True,
        "source_offset": 0x010000,
        "bank_b_words": 62526,
        "notes": "100% supported! Factory Bank A (0x010000) is untouched; `kononect_flasher.py --install` installs bulk_3072_v4_multisync (CRC 0xC970) into empty Bank B (0x060000).",
    },
    ("0x00202020", 0x060000, 62526, 0xC970): {
        "name": "Xbox 360 Kinect Model 1414 (Kononect bulk_3072_v4_multisync Modded)",
        "model": "1414",
        "status": "ALREADY_MODDED",
        "patch_mode": "bulk_3072_v4_multisync",
        "stock_crc": 0xF899,
        "modded_crc": 0xC970,
        "modded_v3_crc": 0x7F80,
        "modded_v4_crc": 0xC970,
        "multisync_v4": True,
        "bank_b_words": 62526,
        "notes": "Already running Kononect bulk_3072_v4_multisync (Zero-Wait 3072B USB BULK + 125 us USB-SOFFN TDM & Wireless Optical Multi-Kinect Sync)!",
    },
}

FILE_TYPE_NAMES: dict[int, str] = {
    0: "FILE_TABLE",
    1: "SCRATCH",
    2: "BOOT_SECTOR",
    3: "BOOT_MANAGER",
    4: "CODE_DOWNLOADER",
    5: "MONITOR",
    6: "APPLICATION",
    7: "FIXED_PARAMS",
    8: "DESCRIPTORS",
    9: "DEFAULT_PARAMS",
    10: "REF_IMAGE",
    11: "CMOS_CONFIG",
    12: "CUSTOM_DATA",
    16: "DEBUG_PARAMS",
    18: "LOG",
}


def crc16_ps1080(buf: bytes) -> int:
    """Exact PrimeSense PS1080 word-swapped CRC-16/CCITT-FALSE."""
    if len(buf) % 2 != 0:
        buf = buf + b"\x00"
    crc = 0xFFFF
    for i in range(0, len(buf), 2):
        for b in (buf[i + 1], buf[i]):
            crc ^= b << 8
            for _ in range(8):
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def get_full_file_list(client: PS1080Client) -> list[dict[str, Any]]:
    """Paginate OPCODE 0x13 (GET_FILE_LIST) until all FILE_TABLE entries are retrieved."""
    files: list[dict[str, Any]] = []
    first_id = 0
    seen_ids: set[int] = set()
    while True:
        err, raw = client.send_cmd(0x13, struct.pack("<H", first_id))
        if err != 0:
            raise RuntimeError(f"GET_FILE_LIST({first_id}) failed: {err} ({NACK_NAMES.get(err, err)})")
        if not raw:
            break
        n = len(raw) // 22
        if n == 0:
            break
        added = 0
        for off in range(0, n * 22, 22):
            fid, ftype, fver, foff, fsz, fcrc, fattr, fres = struct.unpack_from("<HHIIIHHH", raw, off)
            if fid in seen_ids:
                continue
            seen_ids.add(fid)
            added += 1
            files.append(
                {
                    "id": fid,
                    "type": ftype,
                    "type_name": FILE_TYPE_NAMES.get(ftype, f"TYPE_{ftype}"),
                    "version": f"0x{fver:08x}",
                    "version_int": fver,
                    "offset": foff,
                    "offset_hex": f"0x{foff:06x}",
                    "size_words": fsz,
                    "size_bytes": fsz * 2,
                    "crc": fcrc,
                    "crc_hex": f"0x{fcrc:04x}",
                    "attr": fattr,
                    "attr_hex": f"0x{fattr:04x}",
                    "reserved": fres,
                }
            )
        if n < 22 or added == 0:
            break
        first_id = max(seen_ids) + 1
    return sorted(files, key=lambda x: x["offset"])


def read_flash_range(
    client: PS1080Client,
    start_word: int,
    num_words: int,
    chunk_words: int = 240,
    label: str = "flash",
) -> bytes:
    """Safely read [start_word, start_word + num_words) via OPCODE 0x19 (READ_FLASH)."""
    buf = bytearray()
    cur = start_word
    end = start_word + num_words
    last_pct = -1
    while cur < end:
        rem = min(chunk_words, end - cur)
        err, body = client.send_cmd(0x19, struct.pack("<IH", cur, rem), timeout_ms=5000)
        if err != 0:
            raise RuntimeError(f"READ_FLASH({label}) at 0x{cur:06x} failed: {err} ({NACK_NAMES.get(err, err)})")
        if not body:
            break
        buf.extend(body)
        cur += len(body) // 2
        pct = int((cur - start_word) * 100 / max(num_words, 1))
        if pct >= last_pct + 10 or cur >= end:
            last_pct = pct
            print(f"    [{label}] {pct:3d}% ({len(buf):,} / {num_words * 2:,} B)", flush=True)
    return bytes(buf)


def probe_windows_pnp_kinect() -> list[str]:
    """On Windows, detect Kinect devices visible in Device Manager even if WinUSB isn't bound yet."""
    if platform.system() != "Windows":
        return []
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-PnpDevice | Where-Object { $_.InstanceId -match 'VID_045E&PID_02(AE|AF|B0|BB|BC|BD|BE|BF|C2)' } "
                "| ForEach-Object { \"$($_.Status) | $($_.FriendlyName) | $($_.InstanceId)\" }",
            ],
            text=True,
            timeout=6,
            stderr=subprocess.DEVNULL,
        )
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except Exception:
        return []


def detect_all_kinect_usb() -> list[tuple[usb.core.Device, str]]:
    found: list[tuple[usb.core.Device, str]] = []
    for vid, pid, desc in SUPPORTED_VIDS_PIDS:
        devs = libusb_package.find(find_all=True, idVendor=vid, idProduct=pid)
        if devs is not None:
            for d in devs:
                found.append((d, desc))
    found.sort(key=lambda item: (getattr(item[0], "bus", 0) or 0, getattr(item[0], "address", 0) or 0))
    return found


def detect_kinect_usb(device_index: int = 0) -> tuple[usb.core.Device | None, str]:
    found = detect_all_kinect_usb()
    if 0 <= device_index < len(found):
        return found[device_index]
    return None, ""


def redact_usb_info(usb_info: dict[str, Any], include_serial: bool) -> dict[str, Any]:
    out = dict(usb_info)
    if not include_serial and "serial" in out and isinstance(out["serial"], str):
        s = out["serial"]
        out["serial"] = f"<redacted len={len(s)} sha8={hashlib.sha256(s.encode('utf-8', 'ignore')).hexdigest()[:8]}>"
    return out


def classify_device(ver_parsed: dict[str, Any], files: list[dict[str, Any]]) -> dict[str, Any]:
    chip_id = str(ver_parsed.get("chip_id", "unknown")).lower()
    apps = [f for f in files if f["type"] == 6]
    bank_b = max(apps, key=lambda x: x["offset"]) if apps else None
    if bank_b is not None:
        key = (chip_id, int(bank_b["offset"]), int(bank_b["size_words"]), int(bank_b["crc"]))
        if key in VERIFIED_PROFILES:
            res = dict(VERIFIED_PROFILES[key])
            res["bank_b"] = bank_b
            return res
    return {
        "name": f"Unsupported Kinect / PS1080 Variant (chip={ver_parsed.get('chip_name', chip_id)}, fw={ver_parsed.get('version_swapped_major_minor', '?')})",
        "status": "UNSUPPORTED_MODEL",
        "patch_mode": None,
        "bank_b": bank_b,
        "notes": (
            "This model/firmware revision does not have a verified Kononect patch profile yet! "
            "Attach the generated support bundle .zip to a new issue at https://github.com/phystools/kononect/issues "
            "so we can add native support for your Kinect model."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Kononect Universal Kinect Firmware Grabber (Read-Only)")
    ap.add_argument("--out-dir", type=Path, default=Path("firmware_dumps"), help="Output folder for backup & support zip")
    ap.add_argument("--model-label", type=str, default="", help="Optional sticker model number printed on bottom of Kinect (e.g. 1414, 1473, 1517)")
    ap.add_argument("--skip-full-backup", action="store_true", help="Skip full 1 MiB SPI flash dump (only dump APPLICATION & metadata partitions)")
    ap.add_argument("--include-serial", action="store_true", help="Include raw USB/PS1080 serial string in support bundle (redacted by default)")
    ap.add_argument("--check-only", action="store_true", help="Only check hardware compatibility without dumping flash")
    ap.add_argument("--device-index", type=int, default=0, help="Kinect index when multiple Kinects are connected (default: 0)")
    args = ap.parse_args()

    print("=" * 72)
    print("  KONONECT UNIVERSAL KINECT FIRMWARE GRABBER (100% READ-ONLY)")
    print("=" * 72)

    dev, dev_desc = detect_kinect_usb(device_index=args.device_index)
    if dev is None:
        print("\n[!] No libusb-accessible Kinect camera found (VID 0x045E PID 0x02AE/02BF).")
        pnp = probe_windows_pnp_kinect()
        if pnp:
            print("\n[*] Windows Device Manager DOES see Kinect hardware:")
            for ln in pnp:
                print(f"    - {ln}")
            print("\n[ACTION REQUIRED] Install WinUSB (or libusbK) on 'Xbox NUI Camera' (PID 02AE or 02BF) using Zadig:")
            print("    1. Download/open Zadig (https://zadig.akeo.ie/)")
            print("    2. Options -> List All Devices")
            print("    3. Select 'Xbox NUI Camera' (or 'Kinect for Windows Camera') -> Driver: WinUSB -> Replace Driver")
            print("    4. Re-run this firmware grabber!")
        else:
            print("    Make sure the Kinect's external 12V power adapter is plugged in and USB is connected.")
        return 1

    print(f"[+] Found: {dev_desc} | VID=0x{dev.idVendor:04x} PID=0x{dev.idProduct:04x} bcdDevice=0x{dev.bcdDevice:04x}")
    usb_raw = describe_usb(dev)
    usb_safe = redact_usb_info(usb_raw, include_serial=args.include_serial)

    try:
        dev.set_configuration()
    except Exception:
        pass
    try:
        usb.util.claim_interface(dev, 0)
    except Exception as exc:
        print(f"[!] Could not claim USB interface 0 ({exc}). Close Amethyst / Kinect tracker / SDK apps first!")
        return 1

    client = PS1080Client(dev)
    report: dict[str, Any] = {
        "schema": "kononect-fw-bundle-v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "host_os": platform.platform(),
        "user_model_label": args.model_label.strip() or None,
        "usb": usb_safe,
        "opcodes": {},
        "cmos_probe": {},
        "files": [],
    }

    try:
        # 1. Core read-only version & device identity queries
        ver_res = try_cmd(client, "GET_VERSION", 0x00)
        ver_parsed = parse_version(bytes.fromhex(ver_res["hex"])) if ver_res.get("err") == 0 else {}
        ver_res["parsed"] = ver_parsed
        report["opcodes"]["GET_VERSION"] = ver_res
        print(
            f"[*] PS1080 Version: {ver_parsed.get('version_swapped_major_minor', '?')} "
            f"(raw {ver_parsed.get('version_raw_major_minor', '?')}) | "
            f"Chip={ver_parsed.get('chip_name', '?')} ({ver_parsed.get('chip_id', '?')}) | "
            f"FPGA={ver_parsed.get('fpga', '?')}"
        )

        for name, op, payload in [
            ("GET_MODE", 0x05, b""),
            ("GET_FLASH_MAP", 0x12, b""),
            ("GET_FIXED_PARAMS_0", 0x04, struct.pack("<H", 0)),
            ("GET_CMOS_PRESETS_DEPTH", 0x24, struct.pack("<H", 0)),
            ("GET_CMOS_PRESETS_IMAGE", 0x24, struct.pack("<H", 1)),
            ("GET_CMOS_PRESETS_IR", 0x24, struct.pack("<H", 2)),
            ("GET_PLATFORM_STRING", 0x27, b""),
            ("GET_USB_CORE_TYPE", 0x28, b""),
            ("READ_AHB_TEST_0x2A00141C", 0x14, struct.pack("<I", 0x2A00141C)),
        ]:
            res = try_cmd(client, name, op, payload)
            report["opcodes"][name] = res

        # 2. Optional read-only CMOS sensor ID probe (succeeds if DEBUG_PARAMS unlock is present)
        for cname, bus, slave, reg, rsz in [
            ("IR_MT9M001_ID", 0, 0x5D, 0x00, 1),
            ("RGB_MT9M114_ID_0x48", 1, 0x48, 0x0000, 2),
            ("RGB_MT9M112_ID_0x48", 1, 0x48, 0x00, 1),
            ("RGB_MT9M112_ID_0x5D", 1, 0x5D, 0x00, 1),
        ]:
            # PS1080 OPCODE 0x0B = I2C_READ: bus(u16), slave(u16), reg_size(u16), reg_addr(u16), val_size(u16)
            res = try_cmd(client, cname, 0x0B, struct.pack("<HHHHH", bus, slave, rsz, reg, 2))
            report["cmos_probe"][cname] = res
            if res.get("err") == 0 and res.get("hex"):
                print(f"[*] CMOS Probe {cname}: OK -> 0x{res['hex']}")

        # 3. Complete FILE_TABLE listing
        files: list[dict[str, Any]] = []
        try:
            files = get_full_file_list(client)
            report["files"] = files
            print(f"[*] FILE_TABLE: {len(files)} entries")
            for f in files:
                if f["type"] in (0, 2, 3, 6, 7, 8, 9, 16):
                    print(
                        f"    id={f['id']:2d} {f['type_name']:16s} off={f['offset_hex']} "
                        f"size={f['size_bytes']:7d} B crc={f['crc_hex']} attr={f['attr_hex']} ver={f['version']}"
                    )
        except Exception as exc:
            print(f"[!] GET_FILE_LIST failed ({exc}) — will still attempt raw flash read if allowed.")
            report["file_list_error"] = str(exc)

        # 4. Compatibility classification
        compat = classify_device(ver_parsed, files)
        report["compatibility"] = compat
        print("\n" + "-" * 72)
        print(f"  COMPATIBILITY STATUS : {compat['status']}")
        print(f"  IDENTIFIED PROFILE   : {compat['name']}")
        print(f"  NEXT STEP            : {compat['notes']}")
        print("-" * 72)

        if args.check_only:
            return 0 if compat["status"] in ("SUPPORTED_STOCK", "ALREADY_MODDED") else 2

        args.out_dir.mkdir(parents=True, exist_ok=True)
        fw_tag = str(ver_parsed.get("version_swapped_major_minor", "unknown")).replace(".", "_")
        chip_tag = str(ver_parsed.get("chip_name", "ps")).lower()
        model_tag = args.model_label.strip() or f"pid{dev.idProduct:04x}"
        bank_b = compat.get("bank_b")
        crc_tag = bank_b["crc_hex"][2:] if bank_b else "nocrc"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"kinect_{model_tag}_{chip_tag}_fw{fw_tag}_crc{crc_tag}"

        # 5. Dump privacy-safe shareable partitions (APPLICATION + DESCRIPTORS + DEFAULT_PARAMS + FILE_TABLE)
        shareable_types = {0, 6, 7, 8, 9, 16}  # Explicitly EXCLUDES type=10 (REF_IMAGE unique factory speckle cal!)
        part_blobs: dict[str, bytes] = {}
        part_hashes: dict[str, dict[str, Any]] = {}

        if files:
            print("\n[*] Dumping firmware partitions for compatibility bundle (excluding unit-specific REF_IMAGE)...")
            for f in files:
                if f["type"] not in shareable_types or f["size_words"] == 0:
                    continue
                pname = f"id{f['id']:02d}_{f['type_name'].lower()}_off{f['offset']:06x}.bin"
                try:
                    blob = read_flash_range(client, f["offset"], f["size_words"], label=pname)
                    calc_crc = crc16_ps1080(blob)
                    sha = hashlib.sha256(blob).hexdigest()
                    part_blobs[pname] = blob
                    part_hashes[pname] = {
                        "id": f["id"],
                        "type": f["type"],
                        "type_name": f["type_name"],
                        "offset": f["offset_hex"],
                        "bytes": len(blob),
                        "expected_crc": f["crc_hex"],
                        "computed_crc": f"0x{calc_crc:04x}",
                        "crc_match": (calc_crc == f["crc"]),
                        "sha256": sha,
                    }
                    if calc_crc != f["crc"]:
                        print(f"    [!] Note: {pname} CRC computed=0x{calc_crc:04x} vs table={f['crc_hex']}")
                except Exception as exc:
                    print(f"    [!] Could not read {pname}: {exc}")
                    part_hashes[pname] = {"error": str(exc)}
        report["dumped_partitions"] = part_hashes

        # 6. Full local recovery SPI flash backup (kept locally, NEVER bundled into public zip!)
        local_backup_path: Path | None = None
        if not args.skip_full_backup:
            max_word = max((f["offset"] + f["size_words"] for f in files), default=0x080000)
            # Round up to standard SPI flash size: 512 KiB (0x40000w), 1 MiB (0x80000w), or 2 MiB (0x100000w)
            if max_word <= 0x040000:
                total_words = 0x040000
            elif max_word <= 0x080000:
                total_words = 0x080000
            else:
                total_words = 0x100000
            local_backup_path = args.out_dir / f"LOCAL_PRIVATE_BACKUP_{base_name}_{stamp}.bin"
            print(f"\n[*] Saving complete {total_words * 2 // 1024} KiB local recovery backup -> {local_backup_path}")
            try:
                full_raw = read_flash_range(client, 0, total_words, label="full_spi_backup")
                local_backup_path.write_bytes(full_raw)
                print(
                    f"[+] Local backup saved ({len(full_raw):,} B, SHA256={hashlib.sha256(full_raw).hexdigest()[:16]}...)"
                )
            except Exception as exc:
                print(f"[!] Full SPI backup stopped early ({exc}); partial/partition dumps are still saved.")
                local_backup_path = None

        # 7. Write compact shareable support bundle ZIP
        zip_path = args.out_dir / f"kononect_fw_bundle_{base_name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.writestr("hardware_report.json", json.dumps(report, indent=2))
            for pname, blob in part_blobs.items():
                zf.writestr(f"partitions/{pname}", blob)

        print("\n" + "=" * 72)
        print(f"  [+] SUPPORT BUNDLE CREATED: {zip_path.resolve()} ({zip_path.stat().st_size / 1024:.1f} KB)")
        if local_backup_path is not None and local_backup_path.exists():
            print(f"  [+] PRIVATE LOCAL BACKUP  : {local_backup_path.resolve()} (keep safe, do NOT upload)")
        print("=" * 72)

        if compat["status"] == "UNSUPPORTED_MODEL":
            print("\n  How to add support for your Kinect model on GitHub:")
            print("  1. Open: https://github.com/phystools/kononect/issues/new")
            print(f"  2. Title: [Firmware Support] Kinect {model_tag} ({ver_parsed.get('chip_name', '?')} FW {ver_parsed.get('version_swapped_major_minor', '?')})")
            print(f"  3. Drag & drop `{zip_path.name}` into the issue description (serial & calibration are already redacted!)")
            print("  4. Mention the 4-digit Model Number printed on the bottom sticker of your Kinect (e.g. 1414 / 1473 / 1517).")
        return 0
    finally:
        try:
            usb.util.release_interface(dev, 0)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
