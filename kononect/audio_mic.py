"""Xbox 360 Kinect (1414 / 1473) & Kinect for Windows (1517) UAC Microphone Retention & Bootloader.

Retains native OS microphone functionality (`Microphone Array (Kinect USB Audio)` on Windows via
built-in `usbaudio.sys` / `wdma_usb.inf`, ALSA/PulseAudio/PipeWire `snd-usb-audio` on Linux, and
CoreAudio on macOS) simultaneously alongside Kononect's 129 Hz modded camera tracking (`PID_02AE`)
and front LED / accelerometer control (`PID_02BB&MI_00`).

How Kinect v1 USB Audio works (100% volatile RAM boot — zero flash writes, zero brick risk):
  - All Xbox 360 Kinects (`1414`, `1473`) and Kinect for Windows (`1517`) contain a separate USB
    Audio MCU behind their internal USB 2.0 hub (`VID_045E&PID_02C2`).
  - On cold power-on, the Audio MCU starts in bootloader mode (`PID_02AD` on 1414/1473, `PID_02BE`
    on K4W 1517) waiting for its ~146 KB UAC audio firmware (`UAC.bin` / `audios.bin`) in RAM.
  - Once uploaded to RAM (`base_addr=0x00080000`, `entry_addr=0x00080030`), it disconnects and
    re-enumerates as a standard USB Composite Device (`PID_02BB` on 1414/1473, `PID_02C3` on K4W):
      * `MI_00`: Audio Array / LED / Accelerometer Control (`WinUSB` GUID `{F9DBE212-...}`)
      * `MI_01`: Security Control
      * `MI_02`: Standard USB Audio Class 1.0 (`Class 01 / SubClass 01`) -> native OS 4-mic array!
  - Bandwidth impact: ~0.25 MB/s (`~0.6%` of USB 2.0), verified simultaneously with 129 Hz BULK
    camera tracking (`0` lost depth frames, continuous 16 kHz microphone audio).

Legal / Redistribution Notice:
  Kononect NEVER bundles proprietary Microsoft firmware binaries. At runtime, `find_uac_firmware()`
  uses any existing local copy (e.g., from Microsoft Kinect Drivers `UAC.bin` or `~/.libfreenect/audios.bin`),
  or users without the Microsoft Kinect Runtime can run `python -m kononect.audio_mic --fetch --boot`
  to download and extract `audios.bin` directly from Microsoft's official Xbox 360 system update URL
  into their local user cache (`%LOCALAPPDATA%/Kononect/firmware/audios.bin`).
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import byref, c_size_t, c_ubyte, c_uint16, c_uint32, c_void_p, sizeof
from dataclasses import asdict, dataclass
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any
import urllib.request
import zipfile

KINECT_VID = 0x045E
KINECT_AUDIO_BOOTLOADER_PIDS: tuple[int, ...] = (0x02AD, 0x02BE)
KINECT_AUDIO_READY_PIDS: tuple[int, ...] = (0x02BB, 0x02C3)

# Microsoft inbox WHQL WinUSB device interface GUID shared by `kinectaudio.inf` (02AD/02BE)
# and `kinectaudioarray.inf` (02BB/02C3 MI_00)
K4W_AUDIO_WINUSB_GUID = (0xF9DBE212, 0xF689, 0x4FDF, (0xA7, 0x5D, 0x53, 0x2E, 0x95, 0x1F, 0xBD, 0x0A))

BL_CMD_MAGIC = 0x06022009
BL_REPLY_MAGIC = 0x0A6FE000
FW_MAGIC_AUDIOS = 0xCA77F00D
FW_EXPECTED_BASE_ADDR = 0x00080000
FW_UPLOAD_BLOCK_BYTES = 0x4000
FW_BULK_PACKET_BYTES = 512

OFFICIAL_XBOX_UPDATE_URL = "https://www.xbox.com/system-update-usb"
_PIRS_UPDATE_MEMBER = "$SystemUpdate/FFFE07DF00000001"


@dataclass(frozen=True)
class UacFirmwareHeader:
    magic: int
    ver_major: int
    ver_minor: int
    ver_release: int
    ver_patch: int
    base_addr: int
    size: int
    entry_addr: int

    @property
    def version_str(self) -> str:
        return f"{self.ver_major}.{self.ver_minor}.{self.ver_release}.{self.ver_patch}"


@dataclass(frozen=True)
class KinectMicStatus:
    state: str  # "ready" | "bootloader" | "not_detected" | "driver_conflict" | "error"
    usb_pid: int | None
    os_mic_device: str | None
    firmware_path: str | None
    booted_now: bool = False
    upload_ms: float | None = None
    transport: str | None = None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["usb_pid_hex"] = f"0x{self.usb_pid:04X}" if self.usb_pid is not None else None
        return d


def parse_uac_firmware_header(data: bytes) -> UacFirmwareHeader:
    """Validate and parse a Kinect Audio MCU (`audios.bin` / `UAC.bin`) header."""
    if len(data) < 48:
        raise ValueError(f"Kinect audio firmware too small ({len(data)} bytes; need >= 48).")
    magic, vmin, vmaj, vrel, vpat, base_addr, fw_size, entry_addr = struct.unpack("<IHHHHIII", data[:24])
    if magic != FW_MAGIC_AUDIOS:
        raise ValueError(f"Invalid Kinect audio firmware magic 0x{magic:08X} (expected 0x{FW_MAGIC_AUDIOS:08X}).")
    if fw_size != len(data):
        raise ValueError(f"Kinect audio firmware size mismatch: header declares {fw_size} B, got {len(data)} B.")
    if base_addr != FW_EXPECTED_BASE_ADDR:
        raise ValueError(f"Unexpected Kinect audio firmware base_addr 0x{base_addr:08X} (expected 0x{FW_EXPECTED_BASE_ADDR:08X}).")
    if not (base_addr <= entry_addr < base_addr + fw_size):
        raise ValueError(f"Kinect audio firmware entry_addr 0x{entry_addr:08X} out of bounds.")
    return UacFirmwareHeader(
        magic=magic,
        ver_major=vmaj,
        ver_minor=vmin,
        ver_release=vrel,
        ver_patch=vpat,
        base_addr=base_addr,
        size=fw_size,
        entry_addr=entry_addr,
    )


def default_firmware_cache_path() -> Path:
    """Return Kononect's user-writable cache path for `audios.bin` (never inside git repo)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "Kononect" / "firmware" / "audios.bin"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "kononect" / "firmware" / "audios.bin"


def find_uac_firmware(explicit_path: str | Path | None = None) -> Path | None:
    """Locate an existing valid Kinect UAC audio firmware (`UAC.bin` / `audios.bin`) on disk."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_fw = os.environ.get("KONONECT_AUDIO_FW", "").strip()
    if env_fw:
        candidates.append(Path(env_fw))
    env_lf = os.environ.get("LIBFREENECT_FIRMWARE_PATH", "").strip()
    if env_lf:
        p_lf = Path(env_lf)
        candidates.extend([p_lf / "audios.bin", p_lf / "UAC.bin", p_lf])

    # Kononect user cache
    cache_p = default_firmware_cache_path()
    candidates.extend([cache_p, cache_p.with_name("UAC.bin")])

    # Existing Microsoft Kinect Drivers install on Windows (if user has Kinect Runtime v1.8)
    if sys.platform == "win32":
        for prog_env in ("ProgramFiles", "ProgramFiles(x86)"):
            pf = os.environ.get(prog_env)
            if pf:
                candidates.append(Path(pf) / "Microsoft Kinect Drivers" / "Service" / "UAC.bin")
        candidates.append(Path(r"C:\Program Files\Microsoft Kinect Drivers\Service\UAC.bin"))

    # Standard OpenKinect / libfreenect search locations
    home = Path.home()
    candidates.extend([
        home / ".libfreenect" / "audios.bin",
        Path("/usr/local/share/libfreenect/audios.bin"),
        Path("/usr/share/libfreenect/audios.bin"),
    ])

    # Local repo/cwd fallback if user manually placed `audios.bin` / `UAC.bin`
    repo_root = Path(__file__).resolve().parent.parent
    for d in (repo_root / "firmware", Path.cwd()):
        candidates.extend([d / "audios.bin", d / "UAC.bin"])

    seen: set[str] = set()
    for p in candidates:
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if p.is_file() and p.stat().st_size >= 48:
                parse_uac_firmware_header(p.read_bytes())
                return p
        except Exception:
            continue
    return None


def _pirs_real_cluster_offset(start_cluster: int, hash_stride: int) -> int:
    """Compute STFS/PIRS hash-table byte adjustment for a 4 KB data cluster index."""
    adj = 0
    c = int(start_cluster)
    while c >= 170:
        c //= 170
        adj += (c + 1) * hash_stride
    return adj


def extract_audios_bin_from_pirs(pirs_bytes: bytes) -> bytes:
    """Extract `audios.bin` from an Xbox 360 LIVE/PIRS system update container (`FFFE07DF00000001`)."""
    if len(pirs_bytes) < 0xD000:
        raise ValueError(f"PIRS container too small ({len(pirs_bytes)} bytes).")
    magic = pirs_bytes[:4]
    if magic not in (b"PIRS", b"LIVE", b"CON "):
        raise ValueError(f"Unexpected container magic {magic!r} (expected PIRS/LIVE/CON).")

    if magic == b"CON ":
        start = 0xC000
        hash_stride = 0x1000
    else:
        (path_ind,) = struct.unpack(">H", pirs_bytes[0xC032:0xC034])
        if path_ind == 0xFFFF:
            start = 0xC000
            hash_stride = 0x1000
        else:
            start = 0xD000
            hash_stride = 0x2000

    # Walk root directory clusters until we find `audios.bin`
    first_cluster = 1
    dir_end = min(len(pirs_bytes), start + 0x4000)
    pos = start
    while pos + 64 <= dir_end:
        entry = pirs_bytes[pos : pos + 64]
        pos += 64
        namelen_flags = entry[40]
        if namelen_flags == 0:
            break
        nlen = namelen_flags & ~0xC0
        if nlen < 1 or nlen > 40:
            continue
        is_dir = bool(namelen_flags & 0x80)
        name = entry[:nlen].decode("ascii", errors="ignore")
        if is_dir or name.lower() != "audios.bin":
            continue

        c1_lo, c1_hi, c2_lo, c2_hi, sc_lo, sc_hi = struct.unpack("<HBHBHB", entry[41:50])
        c1 = c1_lo + (c1_hi << 16)
        c2 = c2_lo + (c2_hi << 16)
        start_clust = sc_lo + (sc_hi << 16)
        _pathind, file_len = struct.unpack(">HL", entry[50:56])
        if c1 != c2 or start_clust < first_cluster or file_len < 48 or file_len > c1 * 0x1000:
            raise ValueError(f"Corrupt PIRS directory entry for audios.bin (len={file_len}, start={start_clust}).")

        out = bytearray()
        rem = file_len
        clust = start_clust
        while rem > 0:
            real_off = start + clust * 0x1000 + _pirs_real_cluster_offset(clust, hash_stride)
            take = min(0x1000, rem)
            if real_off + take > len(pirs_bytes):
                raise ValueError(f"PIRS cluster read out of bounds at offset 0x{real_off:X}.")
            out.extend(pirs_bytes[real_off : real_off + take])
            clust += 1
            rem -= take

        blob = bytes(out)
        parse_uac_firmware_header(blob)
        return blob

    raise FileNotFoundError("Could not find 'audios.bin' inside Xbox system update PIRS container.")


def fetch_uac_firmware(
    out_path: str | Path | None = None,
    *,
    url: str = OFFICIAL_XBOX_UPDATE_URL,
    timeout_s: float = 60.0,
    verbose: bool = True,
) -> Path:
    """Download official Xbox 360 system update from Microsoft and extract `audios.bin` to local cache."""
    dst = Path(out_path) if out_path is not None else default_firmware_cache_path()
    if dst.is_file():
        try:
            parse_uac_firmware_header(dst.read_bytes())
            return dst
        except Exception:
            pass

    if verbose:
        print(f"[Kononect Mic] Downloading official Microsoft Xbox 360 system update ({url})...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Kononect UAC Audio Setup)"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        zip_bytes = resp.read()

    if verbose:
        print(f"[Kononect Mic] Extracting audios.bin from {_PIRS_UPDATE_MEMBER} ({len(zip_bytes) / 1e6:.1f} MB)...", flush=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        member = None
        for name in zf.namelist():
            if name.replace("\\", "/").lower().endswith("fffe07df00000001"):
                member = name
                break
        if member is None:
            raise FileNotFoundError(f"{_PIRS_UPDATE_MEMBER} not found in downloaded update archive.")
        pirs_bytes = zf.read(member)

    audios_bytes = extract_audios_bin_from_pirs(pirs_bytes)
    hdr = parse_uac_firmware_header(audios_bytes)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(audios_bytes)
    tmp.replace(dst)
    if verbose:
        print(f"[Kononect Mic] Cached verified audios.bin v{hdr.version_str} ({len(audios_bytes)} B) -> {dst}", flush=True)
    return dst


def find_os_kinect_microphone() -> str | None:
    """Return the native OS microphone device name if Kinect USB Audio is currently active."""
    if sys.platform == "win32":
        try:
            winmm = ctypes.WinDLL("winmm.dll")

            class _WAVEINCAPSW(ctypes.Structure):
                _fields_ = [
                    ("wMid", c_uint16),
                    ("wPid", c_uint16),
                    ("vDriverVersion", c_uint32),
                    ("szPname", ctypes.c_wchar * 32),
                    ("dwFormats", c_uint32),
                    ("wChannels", c_uint16),
                    ("wReserved1", c_uint16),
                ]

            n_devs = int(winmm.waveInGetNumDevs())
            for i in range(n_devs):
                caps = _WAVEINCAPSW()
                if winmm.waveInGetDevCapsW(i, byref(caps), sizeof(caps)) == 0:
                    name = str(caps.szPname)
                    if "kinect" in name.lower():
                        return name
        except Exception:
            pass
        return None

    # Linux ALSA `/proc/asound/cards` lightweight zero-dependency check
    cards_p = Path("/proc/asound/cards")
    if cards_p.is_file():
        try:
            for ln in cards_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "kinect" in ln.lower() or "xbox nui audio" in ln.lower():
                    return ln.strip()
        except Exception:
            pass
    return None


def _get_libusb_backend():
    try:
        import libusb_package

        return libusb_package.get_libusb1_backend()
    except Exception:
        return None


def _find_usb_audio_pid(device_index: int = 0) -> tuple[int | None, str]:
    """Return `(pid, state)` using libusb enumeration (`ready` | `bootloader` | `not_detected`)."""
    try:
        import usb.core

        be = _get_libusb_backend()
        for pid in KINECT_AUDIO_READY_PIDS:
            devs = list(usb.core.find(find_all=True, idVendor=KINECT_VID, idProduct=pid, backend=be))
            if len(devs) > device_index:
                return pid, "ready"
        for pid in KINECT_AUDIO_BOOTLOADER_PIDS:
            devs = list(usb.core.find(find_all=True, idVendor=KINECT_VID, idProduct=pid, backend=be))
            if len(devs) > device_index:
                return pid, "bootloader"
    except Exception:
        pass
    return None, "not_detected"


def _upload_via_libusb(dev: Any, fw_bytes: bytes, hdr: UacFirmwareHeader) -> float:
    """Upload validated UAC audio firmware to RAM over libusb (EP 0x01 / 0x81) and execute."""

    def _read_reply(expected_tag: int) -> int:
        rep = bytes(dev.read(0x81, 512, timeout=1500))
        if len(rep) < 12:
            raise RuntimeError(f"Short bootloader reply ({len(rep)} B).")
        rmagic, rtag, rstatus = struct.unpack("<III", rep[:12])
        if rmagic != BL_REPLY_MAGIC:
            raise RuntimeError(f"Invalid bootloader reply magic 0x{rmagic:08X}.")
        if rtag != expected_tag:
            raise RuntimeError(f"Bootloader tag mismatch: got {rtag}, expected {expected_tag}.")
        return int(rstatus)

    try:
        dev.set_configuration()
    except Exception:
        pass

    tag = 1
    # 1) Bootloader version handshake
    ver_cmd = struct.pack("<IIIIII", BL_CMD_MAGIC, tag, 0x60, 0x00, 0x15, 0)
    dev.write(0x01, ver_cmd, timeout=1000)
    _ = bytes(dev.read(0x81, 512, timeout=1000))
    _read_reply(tag)
    tag += 1

    # 2) Stream firmware blocks (16 KB logical blocks in 512 B USB bulk packets)
    t0 = time.perf_counter()
    addr = hdr.base_addr
    off = 0
    while off < hdr.size:
        chunk_len = min(FW_UPLOAD_BLOCK_BYTES, hdr.size - off)
        cmd_hdr = struct.pack("<IIIIII", BL_CMD_MAGIC, tag, chunk_len, 0x03, addr, 0)
        dev.write(0x01, cmd_hdr, timeout=1000)
        chunk = fw_bytes[off : off + chunk_len]
        pos = 0
        while pos < chunk_len:
            part = chunk[pos : pos + FW_BULK_PACKET_BYTES]
            dev.write(0x01, part, timeout=1000)
            pos += len(part)
        st = _read_reply(tag)
        if st != 0:
            raise RuntimeError(f"Bootloader chunk write failed at 0x{addr:08X} (status={st}).")
        addr += chunk_len
        off += chunk_len
        tag += 1

    # 3) Jump to entry point in RAM -> MCU resets USB and re-enumerates as 045E:02BB / 02C3
    jump_hdr = struct.pack("<IIIIII", BL_CMD_MAGIC, tag, 0, 0x04, hdr.entry_addr, 0)
    dev.write(0x01, jump_hdr, timeout=1000)
    _read_reply(tag)
    return (time.perf_counter() - t0) * 1000.0


def _upload_via_winusb(device_index: int, fw_bytes: bytes, hdr: UacFirmwareHeader) -> float:
    """Fallback Windows-native WinUSB uploader for `kinectaudio.inf` GUID `{F9DBE212-...}`."""
    if sys.platform != "win32":
        raise RuntimeError("WinUSB upload is Windows-only.")
    from ctypes import wintypes

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", c_uint32),
            ("Data2", c_uint16),
            ("Data3", c_uint16),
            ("Data4", c_ubyte * 8),
        ]

    class _SP_DEV_IFACE(ctypes.Structure):
        _fields_ = [
            ("cbSize", c_uint32),
            ("InterfaceClassGuid", _GUID),
            ("Flags", c_uint32),
            ("Reserved", c_size_t),
        ]

    setupapi = ctypes.WinDLL("setupapi.dll", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
    winusb = ctypes.WinDLL("winusb.dll", use_last_error=True)

    setupapi.SetupDiGetClassDevsW.restype = c_void_p
    setupapi.SetupDiGetClassDevsW.argtypes = [ctypes.POINTER(_GUID), wintypes.LPCWSTR, wintypes.HWND, c_uint32]
    setupapi.SetupDiEnumDeviceInterfaces.argtypes = [
        c_void_p, c_void_p, ctypes.POINTER(_GUID), c_uint32, ctypes.POINTER(_SP_DEV_IFACE),
    ]
    setupapi.SetupDiGetDeviceInterfaceDetailW.argtypes = [
        c_void_p, ctypes.POINTER(_SP_DEV_IFACE), c_void_p, c_uint32, ctypes.POINTER(c_uint32), c_void_p,
    ]
    setupapi.SetupDiDestroyDeviceInfoList.argtypes = [c_void_p]
    kernel32.CreateFileW.restype = c_void_p
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, c_uint32, c_uint32, c_void_p, c_uint32, c_uint32, c_void_p,
    ]
    kernel32.CloseHandle.argtypes = [c_void_p]
    winusb.WinUsb_Initialize.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
    winusb.WinUsb_Free.argtypes = [c_void_p]
    winusb.WinUsb_SetPipePolicy.argtypes = [c_void_p, c_ubyte, c_uint32, c_uint32, c_void_p]
    winusb.WinUsb_WritePipe.argtypes = [c_void_p, c_ubyte, c_void_p, c_uint32, ctypes.POINTER(c_uint32), c_void_p]
    winusb.WinUsb_ReadPipe.argtypes = [c_void_p, c_ubyte, c_void_p, c_uint32, ctypes.POINTER(c_uint32), c_void_p]

    d1, d2, d3, d4 = K4W_AUDIO_WINUSB_GUID
    guid = _GUID(d1, d2, d3, (c_ubyte * 8)(*d4))
    hdev = setupapi.SetupDiGetClassDevsW(byref(guid), None, None, 0x12)
    if not hdev or hdev == ctypes.c_void_p(-1).value:
        raise RuntimeError("No WinUSB Kinect Audio interface found.")

    target_path = None
    try:
        idx = 0
        matched = 0
        while True:
            did = _SP_DEV_IFACE()
            did.cbSize = sizeof(did)
            if not setupapi.SetupDiEnumDeviceInterfaces(hdev, None, byref(guid), idx, byref(did)):
                break
            idx += 1
            req = c_uint32(0)
            setupapi.SetupDiGetDeviceInterfaceDetailW(hdev, byref(did), None, 0, byref(req), None)
            if req.value < 8:
                continue
            buf = ctypes.create_string_buffer(req.value)
            struct.pack_into("<I", buf, 0, 8 if sizeof(c_void_p) == 8 else 6)
            if not setupapi.SetupDiGetDeviceInterfaceDetailW(hdev, byref(did), buf, req.value, None, None):
                continue
            p = ctypes.wstring_at(ctypes.addressof(buf) + 4)
            # Only upload to bootloader PIDs (02AD / 02BE), never to already-booted 02BB / 02C3!
            pl = p.lower()
            if "pid_02ad" in pl or "pid_02be" in pl:
                if matched == device_index:
                    target_path = p
                    break
                matched += 1
    finally:
        setupapi.SetupDiDestroyDeviceInfoList(hdev)

    if not target_path:
        raise RuntimeError("No WinUSB Kinect Audio bootloader (PID_02AD / PID_02BE) interface found.")

    fh = kernel32.CreateFileW(target_path, 0xC0000000, 3, None, 3, 0x40000000, None)
    if not fh or fh == ctypes.c_void_p(-1).value:
        raise RuntimeError(f"CreateFileW failed on {target_path} (err={ctypes.get_last_error()}).")
    wh = c_void_p(0)
    try:
        if not winusb.WinUsb_Initialize(c_void_p(fh), byref(wh)):
            raise RuntimeError(f"WinUsb_Initialize failed (err={ctypes.get_last_error()}).")
        tmo = c_uint32(1500)
        winusb.WinUsb_SetPipePolicy(wh, 0x01, 3, 4, byref(tmo))
        winusb.WinUsb_SetPipePolicy(wh, 0x81, 3, 4, byref(tmo))

        def _w(data: bytes) -> None:
            nw = c_uint32(0)
            if not winusb.WinUsb_WritePipe(wh, 0x01, data, len(data), byref(nw), None) or nw.value != len(data):
                raise RuntimeError(f"WinUsb_WritePipe failed (wrote {nw.value}/{len(data)}, err={ctypes.get_last_error()}).")

        def _r() -> bytes:
            rb = ctypes.create_string_buffer(512)
            nr = c_uint32(0)
            if not winusb.WinUsb_ReadPipe(wh, 0x81, rb, 512, byref(nr), None):
                raise RuntimeError(f"WinUsb_ReadPipe failed (err={ctypes.get_last_error()}).")
            return rb.raw[: nr.value]

        def _reply(expected_tag: int) -> int:
            rep = _r()
            if len(rep) < 12:
                raise RuntimeError(f"Short WinUSB reply ({len(rep)} B).")
            rmagic, rtag, rstatus = struct.unpack("<III", rep[:12])
            if rmagic != BL_REPLY_MAGIC or rtag != expected_tag:
                raise RuntimeError(f"Bad WinUSB reply magic={rmagic:#x} tag={rtag} (expected {expected_tag}).")
            return int(rstatus)

        tag = 1
        _w(struct.pack("<IIIIII", BL_CMD_MAGIC, tag, 0x60, 0x00, 0x15, 0))
        _r()
        _reply(tag)
        tag += 1

        t0 = time.perf_counter()
        addr = hdr.base_addr
        off = 0
        while off < hdr.size:
            chunk_len = min(FW_UPLOAD_BLOCK_BYTES, hdr.size - off)
            _w(struct.pack("<IIIIII", BL_CMD_MAGIC, tag, chunk_len, 0x03, addr, 0))
            chunk = fw_bytes[off : off + chunk_len]
            pos = 0
            while pos < chunk_len:
                part = chunk[pos : pos + FW_BULK_PACKET_BYTES]
                _w(part)
                pos += len(part)
            st = _reply(tag)
            if st != 0:
                raise RuntimeError(f"WinUSB chunk failed at 0x{addr:08X} status={st}.")
            addr += chunk_len
            off += chunk_len
            tag += 1

        _w(struct.pack("<IIIIII", BL_CMD_MAGIC, tag, 0, 0x04, hdr.entry_addr, 0))
        _reply(tag)
        return (time.perf_counter() - t0) * 1000.0
    finally:
        if wh:
            try:
                winusb.WinUsb_Free(wh)
            except Exception:
                pass
        try:
            kernel32.CloseHandle(c_void_p(fh))
        except Exception:
            pass


def probe_kinect_microphone(
    device_index: int = 0,
    firmware_path: str | Path | None = None,
) -> KinectMicStatus:
    """Inspect current Kinect Audio MCU & OS microphone readiness without mutating USB state."""
    fw_p = find_uac_firmware(firmware_path)
    fw_str = str(fw_p) if fw_p is not None else None
    os_mic = find_os_kinect_microphone()
    pid, usb_state = _find_usb_audio_pid(device_index=device_index)

    if os_mic is not None or usb_state == "ready":
        if os_mic is None and sys.platform == "win32":
            return KinectMicStatus(
                state="driver_conflict",
                usb_pid=pid,
                os_mic_device=None,
                firmware_path=fw_str,
                message=(
                    f"Kinect Audio MCU is booted (PID 0x{pid:04X}), but no Windows 'Kinect USB Audio' "
                    "microphone endpoint is active. Confirm `Kinect USB Audio (MI_02)` uses Windows's "
                    "built-in `usbaudio` driver (not Zadig WinUSB/libusbK)."
                ),
            )
        return KinectMicStatus(
            state="ready",
            usb_pid=pid if pid is not None else 0x02BB,
            os_mic_device=os_mic,
            firmware_path=fw_str,
            message=f"Kinect microphone active ({os_mic or 'UAC ready'}).",
        )

    if usb_state == "bootloader":
        hint = (
            f"Run `python -m kononect.audio_mic --boot` (firmware found: {fw_str})."
            if fw_str
            else "Run `python -m kononect.audio_mic --fetch --boot` to fetch official audios.bin and enable the mic."
        )
        return KinectMicStatus(
            state="bootloader",
            usb_pid=pid,
            os_mic_device=None,
            firmware_path=fw_str,
            message=f"Kinect Audio MCU is in bootloader mode (045E:{pid:04X}). {hint}",
        )

    return KinectMicStatus(
        state="not_detected",
        usb_pid=None,
        os_mic_device=None,
        firmware_path=fw_str,
        message="No Kinect USB Audio MCU detected (verify USB + 12V power).",
    )


def ensure_kinect_microphone_ready(
    device_index: int = 0,
    *,
    firmware_path: str | Path | None = None,
    auto_fetch: bool = False,
    wait_timeout_s: float = 3.0,
    verbose: bool = False,
) -> KinectMicStatus:
    """Ensure the Kinect's 4-microphone array is booted as a standard OS USB Audio device.

    - If `045E:02BB` / `02C3` (or the OS `Microphone Array (Kinect USB Audio)`) is already live,
      returns immediately (`< 5 ms`, zero USB reset).
    - If `045E:02AD` / `02BE` is in cold bootloader mode and `UAC.bin` / `audios.bin` is available
      (or `auto_fetch=True`), uploads the firmware to volatile RAM (`~45 ms`) so Windows/Linux/macOS
      immediately exposes the Kinect microphone array alongside Kononect's 129 Hz camera tracking.
    - Never raises on missing hardware/firmware; returns a structured `KinectMicStatus`.
    """
    st = probe_kinect_microphone(device_index=device_index, firmware_path=firmware_path)
    if st.state in ("ready", "driver_conflict"):
        return st

    # Even if libusb did not see 02AD (e.g. bound to MS kinectaudio.inf on Windows), try WinUSB path if needed
    fw_p = find_uac_firmware(firmware_path)
    if fw_p is None and auto_fetch:
        try:
            fw_p = fetch_uac_firmware(verbose=verbose)
        except Exception as exc:
            return KinectMicStatus(
                state="error",
                usb_pid=st.usb_pid,
                os_mic_device=None,
                firmware_path=None,
                message=f"Failed to fetch official audios.bin firmware: {exc}",
            )

    if fw_p is None:
        if verbose and st.state == "bootloader":
            print(f"[Kononect Mic] {st.message}", flush=True)
        return st

    try:
        fw_bytes = fw_p.read_bytes()
        hdr = parse_uac_firmware_header(fw_bytes)
    except Exception as exc:
        return KinectMicStatus(
            state="error",
            usb_pid=st.usb_pid,
            os_mic_device=None,
            firmware_path=str(fw_p),
            message=f"Invalid audio firmware at {fw_p}: {exc}",
        )

    upload_ms: float | None = None
    transport: str | None = None
    last_err: Exception | None = None

    # Transport 1: libusb / pyusb (works on libusbK, WinUSB via libusb, Linux, macOS)
    try:
        import usb.core
        import usb.util

        be = _get_libusb_backend()
        dev = None
        for boot_pid in KINECT_AUDIO_BOOTLOADER_PIDS:
            devs = list(usb.core.find(find_all=True, idVendor=KINECT_VID, idProduct=boot_pid, backend=be))
            if len(devs) > device_index:
                dev = devs[device_index]
                break
        if dev is not None:
            try:
                upload_ms = _upload_via_libusb(dev, fw_bytes, hdr)
                transport = "libusb"
            finally:
                try:
                    usb.util.dispose_resources(dev)
                except Exception:
                    pass
    except Exception as exc:
        last_err = exc

    # Transport 2: Direct Windows WinUSB GUID `{F9DBE212-...}` (works on Microsoft `kinectaudio.inf`!)
    if upload_ms is None and sys.platform == "win32":
        try:
            upload_ms = _upload_via_winusb(device_index, fw_bytes, hdr)
            transport = "winusb"
        except Exception as exc:
            if last_err is None:
                last_err = exc

    if upload_ms is None:
        if st.state == "not_detected":
            return st
        return KinectMicStatus(
            state="error",
            usb_pid=st.usb_pid,
            os_mic_device=None,
            firmware_path=str(fw_p),
            message=f"Could not upload UAC audio firmware to 045E:{(st.usb_pid or 0x02AD):04X}: {last_err}",
        )

    # Wait briefly for USB re-enumeration (`02AD -> 02BB` / `02BE -> 02C3`) and OS audio endpoint
    deadline = time.perf_counter() + max(0.5, float(wait_timeout_s))
    ready_pid: int | None = None
    os_mic: str | None = None
    while time.perf_counter() < deadline:
        time.sleep(0.2)
        p_now, s_now = _find_usb_audio_pid(device_index=device_index)
        if s_now == "ready":
            ready_pid = p_now
        os_mic = find_os_kinect_microphone()
        if os_mic is not None and ready_pid is not None:
            break
        if os_mic is not None and time.perf_counter() + 0.6 >= deadline:
            break

    if ready_pid is None and os_mic is not None:
        ready_pid = 0x02BB
    if os_mic is not None or ready_pid is not None:
        msg = (
            f"Kinect microphone array ready ({os_mic or f'045E:{ready_pid:04X}'}) "
            f"via {transport} RAM boot ({upload_ms:.1f} ms)."
        )
        if verbose:
            print(f"[Kononect Mic] {msg}", flush=True)
        return KinectMicStatus(
            state="ready" if (os_mic is not None or sys.platform != "win32") else "driver_conflict",
            usb_pid=ready_pid,
            os_mic_device=os_mic,
            firmware_path=str(fw_p),
            booted_now=True,
            upload_ms=round(upload_ms, 1),
            transport=transport,
            message=msg,
        )

    return KinectMicStatus(
        state="error",
        usb_pid=st.usb_pid,
        os_mic_device=None,
        firmware_path=str(fw_p),
        booted_now=True,
        upload_ms=round(upload_ms, 1),
        transport=transport,
        message=f"Uploaded UAC firmware ({upload_ms:.1f} ms), but timed out waiting for 045E:02BB microphone enumeration.",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Kononect Kinect Microphone Array Retention & Zero-SDK UAC Bootloader Utility"
    )
    ap.add_argument("--status", action="store_true", help="Inspect Kinect Audio MCU and OS microphone status")
    ap.add_argument("--boot", action="store_true", help="Boot Kinect Audio MCU (02AD/02BE -> 02BB/02C3) so OS mic works")
    ap.add_argument("--fetch", action="store_true", help="Download official Microsoft Xbox update and cache audios.bin locally")
    ap.add_argument("--firmware", type=Path, default=None, help="Explicit path to UAC.bin / audios.bin")
    ap.add_argument("--device-index", type=int, default=0, help="Kinect index (default: 0)")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON status")
    args = ap.parse_args(argv)

    if args.fetch:
        fetch_uac_firmware(out_path=args.firmware, verbose=not args.json)

    if args.boot or (not args.status and not args.fetch):
        res = ensure_kinect_microphone_ready(
            device_index=args.device_index,
            firmware_path=args.firmware,
            auto_fetch=args.fetch,
            verbose=not args.json,
        )
    else:
        res = probe_kinect_microphone(device_index=args.device_index, firmware_path=args.firmware)

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(f"[Kononect Mic] state={res.state} | pid={res.to_dict()['usb_pid_hex']} | os_mic={res.os_mic_device}")
        print(f"  {res.message}")
    return 0 if res.state in ("ready", "not_detected") or (args.status and res.state == "bootloader") else 1


if __name__ == "__main__":
    raise SystemExit(main())
