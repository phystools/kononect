"""Read-only PS1080 firmware & opcode probe for Xbox 360 Kinect (VID 0x045E, PID 0x02AE/0x02BF).

Strictly read-only by default: queries USB descriptors, firmware version, CMOS presets,
PS1080 parameters, flash map/file list, AHB/I2C/0x95 read availability, and optionally
dumps onboard flash via --dump-flash. Never sends destructive or write commands.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import libusb_package
import usb.core
import usb.util

VID_MICROSOFT = 0x045E
CAMERA_PIDS = (0x02AE, 0x02BF)

HOST_MAGIC = b"GM"
FW_MAGIC = b"RB"

NACK_NAMES = {
    0: "OK",
    1: "NACK_UNKNOWN_ERROR",
    2: "NACK_INVALID_COMMAND",
    3: "NACK_BAD_PACKET_CRC",
    4: "NACK_BAD_PACKET_SIZE",
    5: "NACK_BAD_PARAMS",
    6: "NACK_I2C_TRANSACTION_FAILED",
    7: "NACK_FILE_NOT_FOUND",
    8: "NACK_FILE_CREATE_FAILURE",
    9: "NACK_FILE_WRITE_FAILURE",
    10: "NACK_FILE_DELETE_FAILURE",
    11: "NACK_FILE_READ_FAILURE",
    12: "NACK_BAD_COMMAND_SIZE",
    13: "NACK_NOT_READY",
    14: "NACK_OVERFLOW",
    15: "NACK_OVERLAY_NOT_LOADED",
    16: "NACK_FILE_SYSTEM_LOCKED",
}

PARAM_NAMES = {
    0: "PARAM_GENERAL_CURRENT_MODE",
    1: "PARAM_GENERAL_FRAME_SYNC",
    2: "PARAM_GENERAL_REGISTRATION_ENABLE",
    3: "PARAM_GENERAL_STREAM_PRIORITY",
    4: "PARAM_GENERAL_TRIGGER_ACTION",
    5: "PARAM_GENERAL_STREAM0_MODE",
    6: "PARAM_GENERAL_STREAM1_MODE",
    7: "PARAM_GENERAL_STREAM2_MODE",
    8: "PARAM_AUDIO_STEREO_MODE",
    9: "PARAM_AUDIO_SAMPLE_RATE",
    12: "PARAM_IMAGE_FORMAT",
    13: "PARAM_IMAGE_RESOLUTION",
    14: "PARAM_IMAGE_FPS",
    15: "PARAM_IMAGE_AGC",
    16: "PARAM_IMAGE_QUALITY",
    17: "PARAM_IMAGE_FLICKER_DETECTION",
    18: "PARAM_DEPTH_FORMAT",
    19: "PARAM_DEPTH_RESOLUTION",
    20: "PARAM_DEPTH_FPS",
    21: "PARAM_DEPTH_AGC_OR_IR_BRIGHTNESS",
    22: "PARAM_DEPTH_HOLE_FILTER",
    23: "PARAM_DEPTH_MIRROR",
    24: "PARAM_DEPTH_DECIMATION",
    25: "PARAM_IR_FORMAT",
    26: "PARAM_IR_RESOLUTION",
    27: "PARAM_IR_FPS",
    28: "PARAM_IR_AGC",
    29: "PARAM_IR_QUALITY",
    30: "PARAM_MISC_LOG_FILTER",
    31: "PARAM_MISC_PACKET_TIMEOUT",
    32: "PARAM_MISC_PS_SESSION_TIMEOUT",
    36: "PARAM_DEPTH_GMC_MODE",
    45: "PARAM_DEPTH_WHITE_BALANCE_ENABLE",
    46: "PARAM_IMAGE_CROP_SIZE_X",
    47: "PARAM_IMAGE_CROP_SIZE_Y",
    48: "PARAM_IMAGE_CROP_OFFSET_X",
    49: "PARAM_IMAGE_CROP_OFFSET_Y",
    50: "PARAM_IMAGE_CROP_MODE",
    51: "PARAM_DEPTH_CROP_SIZE_X",
    52: "PARAM_DEPTH_CROP_SIZE_Y",
    53: "PARAM_DEPTH_CROP_OFFSET_X",
    54: "PARAM_DEPTH_CROP_OFFSET_Y",
    55: "PARAM_DEPTH_CROP_MODE",
    56: "PARAM_IR_CROP_SIZE_X",
    57: "PARAM_IR_CROP_SIZE_Y",
    58: "PARAM_IR_CROP_OFFSET_X",
    59: "PARAM_IR_CROP_OFFSET_Y",
    60: "PARAM_IR_CROP_MODE",
    62: "PARAM_APC_ENABLE",
    71: "PARAM_IMAGE_MIRROR",
    72: "PARAM_IR_MIRROR",
    73: "PARAM_WAVELENGTH_CORRECTION_ENABLED",
    75: "PARAM_GMC_CORRECTION_MODE",
    84: "PARAM_DEPTH_CLOSE_RANGE",
    85: "PARAM_FILE_SYSTEM_LOCK",
    0x02EF: "K4W_NEAR_MODE_REG_02EF",
}


def claim_camera(dev: Any) -> None:
    """Claim the camera, also while the webcam driver of Linux (`gspca_kinect`) holds it."""
    if sys.platform.startswith("linux") and dev.is_kernel_driver_active(0):
        dev.detach_kernel_driver(0)
    usb.util.claim_interface(dev, 0)


class PS1080Client:
    def __init__(self, dev: usb.core.Device) -> None:
        self.dev = dev
        self.tag = 0

    def send_cmd(
        self,
        opcode: int,
        payload: bytes = b"",
        timeout_ms: int = 2000,
        poll_attempts: int = 2000,
    ) -> tuple[int, bytes]:
        if len(payload) % 2 != 0:
            raise ValueError(f"Payload length must be even, got {len(payload)}")

        seq = self.tag & 0xFFFF
        self.tag = (self.tag + 1) & 0xFFFF
        pkt = struct.pack("<2sHHH", HOST_MAGIC, len(payload) // 2, opcode, seq) + payload

        sent = self.dev.ctrl_transfer(0x40, 0x00, 0x0000, 0x0000, pkt, timeout=timeout_ms)
        if sent != len(pkt):
            raise IOError(f"Short control OUT write: {sent}/{len(pkt)}")

        raw = b""
        for _ in range(poll_attempts):
            res = bytes(self.dev.ctrl_transfer(0xC0, 0x00, 0x0000, 0x0000, 0x200, timeout=timeout_ms))
            if len(res) not in (0, 0x200):
                if len(res) >= 10:
                    m, wl, ro, rt, _ = struct.unpack_from("<2sHHHH", res, 0)
                    if m == FW_MAGIC and (ro != opcode or rt != seq):
                        time.sleep(0.002)
                        continue
                raw = res
                break
            time.sleep(0.002)

        if len(raw) < 10:
            raise IOError(f"Short/empty reply for opcode 0x{opcode:02x}: len={len(raw)} hex={raw.hex()}")

        magic, word_len, r_opcode, r_tag, err_code = struct.unpack_from("<2sHHHH", raw, 0)
        if magic != FW_MAGIC:
            raise IOError(f"Bad reply magic {magic!r} for opcode 0x{opcode:02x}")
        if r_opcode != opcode or r_tag != seq:
            raise IOError(
                f"Mismatched reply header: got cmd=0x{r_opcode:02x} tag={r_tag}, "
                f"expected cmd=0x{opcode:02x} tag={seq}"
            )
        # word_len counts 16-bit words after the 8-byte header (including err_code word)
        body = raw[10 : 8 + word_len * 2]
        return err_code, body


def describe_usb(dev: usb.core.Device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "vid": f"0x{dev.idVendor:04x}",
        "pid": f"0x{dev.idProduct:04x}",
        "bcdDevice": f"0x{dev.bcdDevice:04x}",
        "bcdUSB": f"0x{dev.bcdUSB:04x}",
        "bus": dev.bus,
        "address": dev.address,
        "speed": getattr(dev, "speed", None),
        "configurations": [],
    }
    for attr, idx in (
        ("manufacturer", dev.iManufacturer),
        ("product", dev.iProduct),
        ("serial", dev.iSerialNumber),
    ):
        if idx:
            try:
                info[attr] = usb.util.get_string(dev, idx)
            except Exception as exc:
                info[attr] = f"<err: {exc}>"

    for cfg in dev:
        cfg_dict: dict[str, Any] = {
            "bConfigurationValue": cfg.bConfigurationValue,
            "bMaxPower_mA": cfg.bMaxPower * 2,
            "interfaces": [],
        }
        for intf in cfg:
            ep_list = []
            for ep in intf:
                max_pkt_raw = ep.wMaxPacketSize
                pkt_size = max_pkt_raw & 0x07FF
                mult = ((max_pkt_raw >> 11) & 0x03) + 1
                ep_type = usb.util.endpoint_type(ep.bmAttributes)
                type_name = {0: "CTRL", 1: "ISO", 2: "BULK", 3: "INTR"}.get(ep_type, str(ep_type))
                direction = "IN" if usb.util.endpoint_direction(ep.bEndpointAddress) == usb.util.ENDPOINT_IN else "OUT"
                ep_list.append(
                    {
                        "addr": f"0x{ep.bEndpointAddress:02x}",
                        "dir": direction,
                        "type": type_name,
                        "wMaxPacketSize_raw": f"0x{max_pkt_raw:04x}",
                        "bytes_per_txn": pkt_size,
                        "txns_per_uframe": mult,
                        "bytes_per_uframe": pkt_size * mult,
                        "max_MB_per_s": round(pkt_size * mult * 8000 / 1e6, 2) if ep_type == 1 else None,
                        "bInterval": ep.bInterval,
                    }
                )
            cfg_dict["interfaces"].append(
                {
                    "bInterfaceNumber": intf.bInterfaceNumber,
                    "bAlternateSetting": intf.bAlternateSetting,
                    "bInterfaceClass": f"0x{intf.bInterfaceClass:02x}",
                    "endpoints": ep_list,
                }
            )
        info["configurations"].append(cfg_dict)
    return info


def try_cmd(client: PS1080Client, name: str, opcode: int, payload: bytes = b"") -> dict[str, Any]:
    try:
        err, body = client.send_cmd(opcode, payload)
        return {
            "name": name,
            "opcode": f"0x{opcode:02x}",
            "err": err,
            "err_name": NACK_NAMES.get(err, f"ERR_{err}"),
            "len": len(body),
            "hex": body.hex(),
        }
    except Exception as exc:
        return {
            "name": name,
            "opcode": f"0x{opcode:02x}",
            "exception": str(exc),
        }


def parse_version(raw: bytes) -> dict[str, Any]:
    if len(raw) < 12:
        return {"raw_hex": raw.hex()}
    # XnVersions starts with nMajor(u8), nMinor(u8), nBuild(u16), nChip(u32), nFPGA(u16), nSystemVersion(u16)
    # Note: OpenNI2 swaps first u16 (nMajor/nMinor). Report both interpretations cleanly.
    b0, b1, build, chip, fpga, sysver = struct.unpack_from("<BBHIHH", raw, 0)
    chip_names = {
        0x00101010: "PS1000",
        0x00202020: "PS1080",
        0x00212020: "PS1080A6",
    }
    return {
        "byte0_byte1": [b0, b1],
        "version_swapped_major_minor": f"{b1}.{b0}.{build:x}",
        "version_raw_major_minor": f"{b0}.{b1}.{build}",
        "build_hex": f"0x{build:04x}",
        "chip_id": f"0x{chip:08x}",
        "chip_name": chip_names.get(chip, "UNKNOWN"),
        "fpga": f"0x{fpga:04x}",
        "system_version": f"0x{sysver:04x}",
        "extra_hex": raw[12:].hex(),
    }


def dump_flash(client: PS1080Client, out_path: Path, total_words: int = 0x080000, chunk_words: int = 240) -> None:
    print(f"[+] Dumping {total_words} words ({total_words * 2} bytes) of onboard flash to {out_path} ...")
    buf = bytearray()
    word_offset = 0
    while word_offset < total_words:
        rem_words = min(chunk_words, total_words - word_offset)
        payload = struct.pack("<IH", word_offset, rem_words)
        err, body = client.send_cmd(0x19, payload, timeout_ms=5000)
        if err != 0:
            raise RuntimeError(
                f"READ_FLASH failed at word_offset 0x{word_offset:06x}: err={err} ({NACK_NAMES.get(err, err)})"
            )
        if not body:
            print(f"[!] EOF / empty chunk at word_offset 0x{word_offset:06x}")
            break
        buf.extend(body)
        word_offset += len(body) // 2
        if word_offset % 0x8000 == 0 or word_offset >= total_words:
            print(f"    read 0x{word_offset:06x}/0x{total_words:06x} words ({len(buf)} bytes)")
    out_path.write_bytes(buf)
    print(f"[+] Wrote {len(buf)} bytes to {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Kinect 360 PS1080 firmware & opcode probe")
    parser.add_argument("--out", type=Path, default=Path("kinect_re/probe_report.json"))
    parser.add_argument("--dump-flash", type=Path, default=None, help="Optional path to dump raw flash via OPCODE 0x19")
    parser.add_argument("--flash-words", type=int, default=0x080000, help="16-bit words to dump with --dump-flash (default 0x80000 = 1 MiB)")
    parser.add_argument("--scan-opcodes", action="store_true", help="Skip-safe scan of read-only opcodes")
    args = parser.parse_args()

    dev = None
    for pid in CAMERA_PIDS:
        dev = libusb_package.find(idVendor=VID_MICROSOFT, idProduct=pid)
        if dev is not None:
            break

    if dev is None:
        all_ms = list(libusb_package.find(find_all=True, idVendor=VID_MICROSOFT))
        print("[-] Could not open Kinect camera (045e:02ae or 045e:02bf) via libusb.")
        print("    Visible Microsoft USB devices:", [(hex(d.idVendor), hex(d.idProduct)) for d in all_ms])
        print("    Bind libusbK (recommended) or WinUSB to 'Xbox NUI Camera' (VID_045E&PID_02AE) first.")
        return 1

    print(f"[+] Found Kinect camera: VID=0x{dev.idVendor:04x} PID=0x{dev.idProduct:04x} bus={dev.bus} addr={dev.address}")
    usb_info = describe_usb(dev)

    try:
        dev.set_configuration()
    except Exception as exc:
        print(f"[!] set_configuration note: {exc}")

    try:
        claim_camera(dev)
    except Exception as exc:
        print(f"[!] claim_interface(0) note: {exc}")

    client = PS1080Client(dev)
    report: dict[str, Any] = {
        "usb": usb_info,
        "opcodes": {},
        "params": {},
        "cmos_0x95": {},
    }

    # 1. Version
    ver_res = try_cmd(client, "OPCODE_GET_VERSION", 0x00)
    if ver_res.get("err") == 0:
        ver_res["parsed"] = parse_version(bytes.fromhex(ver_res["hex"]))
    report["opcodes"]["GET_VERSION"] = ver_res
    print(f"[*] GET_VERSION: {ver_res.get('err_name', ver_res.get('exception'))} -> {ver_res.get('parsed', ver_res.get('hex'))}")

    # 2. Safe read-only diagnostic opcodes
    readonly_probes = [
        ("KEEP_ALIVE", 0x01, b""),
        ("GET_FIXED_PARAMS_0", 0x04, struct.pack("<H", 0)),
        ("GET_MODE", 0x05, b""),
        ("GET_LOG", 0x07, b""),
        ("GET_CMOS_REG_V110_D0", 0x08, struct.pack("<HH", 0, 0)),
        ("GET_FLASH_MAP", 0x12, b""),
        ("GET_FILE_LIST", 0x13, struct.pack("<H", 0)),
        ("READ_AHB_0x0", 0x14, struct.pack("<I", 0x00000000)),
        ("READ_FLASH_64B", 0x19, struct.pack("<IH", 0, 32)),
        ("GET_CPU_STATS", 0x1B, b""),
        ("GET_TEC_DATA", 0x1E, b""),
        ("GET_EMITTER_DATA", 0x20, b""),
        ("GET_CMOS_BLANKING_DEPTH", 0x23, struct.pack("<H", 0)),
        ("GET_CMOS_BLANKING_IMAGE", 0x23, struct.pack("<H", 1)),
        ("GET_CMOS_PRESETS_DEPTH", 0x24, struct.pack("<H", 0)),
        ("GET_CMOS_PRESETS_IMAGE", 0x24, struct.pack("<H", 1)),
        ("GET_CMOS_PRESETS_IR", 0x24, struct.pack("<H", 2)),
        ("GET_SERIAL_NUMBER", 0x25, b""),
        ("GET_PLATFORM_STRING", 0x27, b""),
        ("GET_USB_CORE_TYPE", 0x28, b""),
    ]

    for name, op, payload in readonly_probes:
        res = try_cmd(client, name, op, payload)
        report["opcodes"][name] = res
        status = res.get("err_name", res.get("exception"))
        preview = res.get("hex", "")[:48]
        print(f"[*] {name:26s} (0x{op:02x}): {status:28s} len={res.get('len', '-')} data={preview}")

    # 3. Parse CMOS presets if returned
    for key in ("GET_CMOS_PRESETS_DEPTH", "GET_CMOS_PRESETS_IMAGE", "GET_CMOS_PRESETS_IR"):
        entry = report["opcodes"].get(key, {})
        if entry.get("err") == 0 and entry.get("len", 0) >= 6:
            raw = bytes.fromhex(entry["hex"])
            presets = []
            for off in range(0, len(raw) - 5, 6):
                fmt, res_id, fps = struct.unpack_from("<HHH", raw, off)
                if fps:
                    presets.append({"format": fmt, "resolution": res_id, "fps": fps})
            entry["parsed_presets"] = presets
            print(f"    -> {key} presets: {presets}")

    # 4. Parse Flash Map / File List if returned
    fl = report["opcodes"].get("GET_FILE_LIST", {})
    if fl.get("err") == 0 and fl.get("len", 0) >= 16:
        raw = bytes.fromhex(fl["hex"])
        # XnFlashFile: u16 nId, u16 nType, u32 nVersion, u32 nOffset, u32 nSize, u16 nCrc, u16 nAttributes, u16 nReserve
        files = []
        if len(raw) % 22 == 0:
            for off in range(0, len(raw), 22):
                fid, ftype, fver, foff, fsz, fcrc, fattr, fres = struct.unpack_from("<HHIIIHHH", raw, off)
                files.append(
                    {
                        "id": fid,
                        "type": ftype,
                        "version": f"0x{fver:08x}",
                        "offset": f"0x{foff:06x}",
                        "size": fsz,
                        "crc": f"0x{fcrc:04x}",
                        "attr": f"0x{fattr:04x}",
                    }
                )
        fl["parsed_files"] = files
        print(f"    -> Flash file entries ({len(files)}): {files[:10]}")

    # 5. Read-only parameter sweep (0x0000..0x0060 + 0x02EF)
    param_ids = list(range(0, 0x60)) + [0x02EF]
    ok_params = {}
    for pid_reg in param_ids:
        res = try_cmd(client, f"GET_PARAM_{pid_reg}", 0x02, struct.pack("<H", pid_reg))
        if res.get("err") == 0 and res.get("len", 0) >= 2:
            val = struct.unpack_from("<H", bytes.fromhex(res["hex"]), 0)[0]
            label = PARAM_NAMES.get(pid_reg, f"REG_0x{pid_reg:04x}")
            ok_params[f"0x{pid_reg:04x}"] = {"name": label, "value": val, "hex": f"0x{val:04x}"}
    report["params"] = ok_params
    print(f"[*] Readable PS1080 params: {len(ok_params)} registers")
    for k, v in ok_params.items():
        if int(k, 16) in (0, 1, 2, 5, 6, 12, 13, 14, 18, 19, 20, 21, 24, 25, 26, 27, 55, 84, 85, 0x02EF):
            print(f"    {k} ({v['name']}): {v['value']} ({v['hex']})")

    # 6. Test Kinect 0x95 direct CMOS register read (reg 0x0000 = Chip ID on Aptina MT9M001/MT9M112)
    for cmos_id in (0, 1):
        res = try_cmd(client, f"CMOS_0x95_ID{cmos_id}_REG0", 0x95, struct.pack("<HHH", cmos_id, 0x0000, 0x0000))
        report["cmos_0x95"][f"cmos_{cmos_id}_reg_0x0000"] = res
        print(f"[*] CMOS 0x95 (cmos={cmos_id}, reg=0x0000): {res.get('err_name', res.get('exception'))} data={res.get('hex', '')}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[+] Full probe report saved to {args.out}")

    if args.dump_flash is not None:
        if report["opcodes"].get("READ_FLASH_64B", {}).get("err") == 0:
            dump_flash(client, args.dump_flash, args.flash_words)
        else:
            print("[-] Skipping --dump-flash because READ_FLASH (0x19) returned error.")

    try:
        usb.util.release_interface(dev, 0)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
