"""Safe PS1080 flash management tool for Xbox 360 Kinect Model 1414 & 1473 (FW 5.1.4).

Hard safety guard: refuses to modify/delete critical bootloader/recovery partitions
(FILE_TABLE=0, SCRATCH=1, BOOT_SECTOR=2, BOOT_MANAGER=3, CODE_DOWNLOADER=4, MONITOR=5).
"""

from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import libusb_package
import usb.util

from probe_ps1080 import NACK_NAMES, PS1080Client, VID_MICROSOFT

PROTECTED_TYPES = {0, 1, 2, 3, 4, 5}
CAMERA_PIDS = (0x02AE, 0x02BF)


def list_ps1080_usb_devices() -> list[object]:
    """Return all connected Microsoft Kinect camera USB devices in deterministic (bus, address) order."""
    found: list[object] = []
    for pid in CAMERA_PIDS:
        devs = libusb_package.find(find_all=True, idVendor=VID_MICROSOFT, idProduct=pid)
        if devs is not None:
            found.extend(devs)
    found.sort(key=lambda d: (getattr(d, "bus", 0) or 0, getattr(d, "address", 0) or 0))
    return found


def open_client(device_index: int = 0) -> tuple[object, PS1080Client]:
    devs = list_ps1080_usb_devices()
    if not devs:
        raise RuntimeError("Kinect camera (045e:02ae/02bf) not found")
    if device_index < 0 or device_index >= len(devs):
        raise RuntimeError(f"Requested Kinect --device-index {device_index}, but only {len(devs)} found")
    dev = devs[device_index]
    try:
        dev.set_configuration()
    except Exception:
        pass
    usb.util.claim_interface(dev, 0)
    return dev, PS1080Client(dev)


def get_file_list(client: PS1080Client) -> list[dict]:
    files = []
    first_id = 0
    while True:
        err, raw = client.send_cmd(0x13, struct.pack("<H", first_id))
        if err != 0:
            raise RuntimeError(f"GET_FILE_LIST({first_id}) failed: {err} ({NACK_NAMES.get(err, err)})")
        if not raw:
            break
        n = len(raw) // 22
        for off in range(0, n * 22, 22):
            fid, ftype, fver, foff, fsz, fcrc, fattr, _ = struct.unpack_from("<HHIIIHHH", raw, off)
            files.append(
                {
                    "id": fid,
                    "type": ftype,
                    "version": fver,
                    "offset": foff,
                    "size": fsz,
                    "crc": fcrc,
                    "attr": fattr,
                }
            )
        if n < 22:
            break
        first_id = files[-1]["id"] + 1
    return files


def set_file_attr(client: PS1080Client, file_id: int, attr: int) -> None:
    files = {f["id"]: f for f in get_file_list(client)}
    if file_id in files and files[file_id]["type"] in PROTECTED_TYPES:
        raise RuntimeError(f"Refusing to modify protected file id={file_id} type={files[file_id]['type']}")
    err, _ = client.send_cmd(0x17, struct.pack("<HH", file_id, attr))
    if err != 0:
        raise RuntimeError(f"SET_FILE_ATTRIBUTES(id={file_id}, attr=0x{attr:04x}) failed: {err} ({NACK_NAMES.get(err, err)})")


def delete_file(client: PS1080Client, file_id: int, force_unlock: bool = True) -> None:
    files = {f["id"]: f for f in get_file_list(client)}
    if file_id not in files:
        raise RuntimeError(f"File id={file_id} not found")
    if files[file_id]["type"] in PROTECTED_TYPES:
        raise RuntimeError(f"Refusing to delete protected file id={file_id} type={files[file_id]['type']}")
    if force_unlock and (files[file_id]["attr"] & 0x8000):
        print(f"[*] Clearing read-only attr (0x8000) on file id={file_id}...")
        set_file_attr(client, file_id, files[file_id]["attr"] & ~0x8000)
    err, _ = client.send_cmd(0x11, struct.pack("<H", file_id), timeout_ms=5000)
    if err != 0:
        raise RuntimeError(f"DELETE_FILE(id={file_id}) failed: {err} ({NACK_NAMES.get(err, err)})")
    print(f"[+] Deleted file id={file_id}")


def upload_file(
    client: PS1080Client,
    word_offset: int,
    file_type: int,
    version: int,
    data: bytes,
    attr: int = 0x0000,
    max_chunk_bytes: int = 440,
) -> None:
    if file_type in PROTECTED_TYPES:
        raise RuntimeError(f"Refusing to upload protected file type={file_type}")
    if len(data) % 2 != 0:
        data = data + b"\x00"

    # Full PS1080 upload payload starts with 3-word header: type (u16) + version (u32)
    full_blob = struct.pack("<HI", file_type, version) + data
    total_words = len(full_blob) // 2

    # Verify target region does not overlap any existing file!
    files = get_file_list(client)
    data_words = len(data) // 2
    for f in files:
        s0, e0 = f["offset"], f["offset"] + f["size"]
        s1, e1 = word_offset, word_offset + data_words
        if not (e1 <= s0 or e0 <= s1):
            raise RuntimeError(
                f"Upload range [0x{s1:06x}, 0x{e1:06x}) overlaps existing file id={f['id']} "
                f"type={f['type']} [0x{s0:06x}, 0x{e0:06x})! Delete existing file first."
            )

    # 1. INIT_FILE_UPLOAD (0x0d): offset(u32), total_words(u32), attr(u16) + first chunk (starting with type+version)
    first_chunk_len = min(len(full_blob), max_chunk_bytes - 10)
    first_chunk_len &= ~1
    init_payload = struct.pack("<IIH", word_offset, total_words, attr) + full_blob[:first_chunk_len]
    print(
        f"[+] INIT_FILE_UPLOAD off=0x{word_offset:06x} type={file_type} ver=0x{version:08x} "
        f"data_words={data_words} total_words={total_words} attr=0x{attr:04x} first_bytes={first_chunk_len}"
    )
    err, reply = client.send_cmd(0x0D, init_payload, timeout_ms=5000)
    if err != 0:
        raise RuntimeError(f"INIT_FILE_UPLOAD failed: {err} ({NACK_NAMES.get(err, err)}) reply={reply.hex()}")
    next_word = struct.unpack_from("<I", reply, 0)[0] if len(reply) >= 4 else (first_chunk_len // 2)
    print(f"    INIT OK -> next_word={next_word}/{total_words}")

    # 2. WRITE_FILE_UPLOAD (0x0e): offset_words(u32) + chunk
    while next_word < total_words:
        byte_pos = next_word * 2
        chunk_len = min(len(full_blob) - byte_pos, max_chunk_bytes - 4)
        chunk_len &= ~1
        w_payload = struct.pack("<I", next_word) + full_blob[byte_pos : byte_pos + chunk_len]
        err, reply = client.send_cmd(0x0E, w_payload, timeout_ms=5000)
        if err != 0:
            raise RuntimeError(
                f"WRITE_FILE_UPLOAD at word {next_word} failed: {err} ({NACK_NAMES.get(err, err)}) reply={reply.hex()}"
            )
        new_next = struct.unpack_from("<I", reply, 0)[0] if len(reply) >= 4 else (next_word + chunk_len // 2)
        if new_next <= next_word:
            raise RuntimeError(f"WRITE_FILE_UPLOAD made no progress: {next_word} -> {new_next}")
        next_word = new_next
        if next_word % 4096 < (chunk_len // 2) or next_word >= total_words:
            print(f"    wrote {next_word}/{total_words} words")

    # 3. FINISH_FILE_UPLOAD (0x0f)
    err, reply = client.send_cmd(0x0F, b"", timeout_ms=10000)
    if err != 0:
        raise RuntimeError(f"FINISH_FILE_UPLOAD failed: {err} ({NACK_NAMES.get(err, err)}) reply={reply.hex()}")
    print(f"[+] FINISH_FILE_UPLOAD OK! reply={reply.hex()}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Safe PS1080 Flash Tool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p_del = sub.add_parser("delete")
    p_del.add_argument("file_id", type=int)
    p_up = sub.add_parser("upload")
    p_up.add_argument("--offset", type=lambda x: int(x, 0), required=True)
    p_up.add_argument("--type", type=int, required=True)
    p_up.add_argument("--version", type=lambda x: int(x, 0), default=0x01020708)
    p_up.add_argument("--attr", type=lambda x: int(x, 0), default=0x0000)
    p_up.add_argument("--file", type=Path, required=True)
    p_unlock = sub.add_parser("install-debug-unlock")
    p_unlock.add_argument("--offset", type=lambda x: int(x, 0), default=0x029000)
    p_mode = sub.add_parser("set-mode")
    p_mode.add_argument("mode", type=int)

    args = ap.parse_args()
    dev, client = open_client()
    try:
        if args.cmd == "list":
            for f in sorted(get_file_list(client), key=lambda x: x["offset"]):
                print(
                    f"  id={f['id']:2d} type={f['type']:2d} off=0x{f['offset']:06x} "
                    f"words={f['size']:6d} crc=0x{f['crc']:04x} attr=0x{f['attr']:04x} ver=0x{f['version']:08x}"
                )
        elif args.cmd == "delete":
            delete_file(client, args.file_id)
        elif args.cmd == "upload":
            upload_file(client, args.offset, args.type, args.version, args.file.read_bytes(), args.attr)
        elif args.cmd == "install-debug-unlock":
            # Upload harmless 4-byte (2-word) DEBUG_PARAMS (type=16) into empty flash!
            upload_file(client, args.offset, 16, 0x01020708, b"\x00\x00\x00\x00", attr=0x0000)
        elif args.cmd == "set-mode":
            err, rep = client.send_cmd(0x06, struct.pack("<H", args.mode))
            print(f"SET_MODE({args.mode}) -> err={err} ({NACK_NAMES.get(err, err)}) reply={rep.hex()}")
    finally:
        try:
            usb.util.release_interface(dev, 0)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
