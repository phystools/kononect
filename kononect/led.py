"""Cross-model Xbox 360 Kinect (Model 1414 & Model 1473 / K4W) Front LED, Accelerometer, & Watchdog Controller.

Provides hardware status indication — including semantic Power, Firmware, API Connection, and
Anti-Zombie Keepalive Watchdog signaling — plus live 3-axis accelerometer and tilt readout
(`read_accel_and_tilt()`) without disrupting Windows 11 Memory Integrity (HVCI) or camera streaming
on `VID_045E&PID_02AE`.

Semantic LED status modes (Red is STRICTLY reserved for internal hardware or USB/12V connection faults — NEVER software errors):
  - `LedMode.SOLID_GREEN` (`green`): Stock (unmodified firmware) healthy state.
  - `LedMode.BLINK_YELLOW` (`blink-yellow`): Idle / not connected (modded firmware ready, no active API/tracking consumer).
  - `LedMode.SOLID_YELLOW` (`yellow`) / `LedMode.MODDED_API_CONNECTED` (`modded-api-connected`):
    Active tracking / connected to Amethyst SHM or SDK API (steady solid Yellow — native hardware
    Yellow on Model 1414, continuous Green-dominant ~5:1 optical G+R PWM yellow on Model 1473 / K4W).
  - `LedMode.NO_12V_POWER` (`no-12v-power`, HARDWARE/CONNECTION FAULT ONLY): Fast double-blink Red
    (`140ms Red / 140ms Off / 140ms Red / 650ms Off`) when 5V Motor/Audio MCU (`02B0`/`02BB`/`02AD`)
    is present on USB but the 12V camera (`02AE`) is absent.
  - `LedMode.FAULT_STALLED` (`fault-stalled`, HARDWARE/CONNECTION FAULT ONLY): Rapid flashing Red
    (`150ms Red / 150ms Off`) signaling a physical camera USB stall or internal hardware watchdog timeout.

Hardware protocol notes (verified on real Kinect 1414 and 1473 hardware):
  - **Front LED wiring:** Physically connected to the NUI Motor/Audio MCU, NOT the PS1080 camera
    chip. That is why host software (Kononect capture / Studio / flasher / `python -m kononect.led`)
    drives the LED while the PS1080 runs modded Bank B firmware.
  - **Model 1414 (`VID_045E&PID_02B0` NUI Motor):**
      Control transfer `bmRequestType=0x40, bRequest=0x06, wValue=<state>`:
        `0=Off`, `1=Green`, `2=Red`, `3=Yellow (Red+Green)`, `4=BlinkGreen`, `6=BlinkRedYellow`.
      `BLINK_YELLOW` toggles native hardware `3 (Yellow)` <-> `0 (Off)` at ~1.1 Hz.
  - **Model 1473 / K4W (`VID_045E&PID_02BB&MI_00` or `PID_02AD` Audio/Motor MCU):**
      Accessed directly on Windows via Microsoft's inbox WHQL `WinUSB` interface
      (`{F9DBE212-F689-4FDF-A75D-532E951FBD0A}`, zero driver swaps, HVCI 100% ON) or via `libusb`
      on Linux/macOS. Bulk OUT `0x01` / IN `0x81` command header `magic=0x06022009`, `cmd=0x10`:
        `1=Off`, `2=BlinkGreen`, `3=SolidGreen`, `4=SolidRed` (other values return `status=1`).
      Because USB bulk round-trips run at `~360 Hz` (`~2.8 ms/cmd`), `SOLID_YELLOW` and Yellow
      phases of `BLINK_YELLOW` / `MODDED_API_CONNECTED` time-division-multiplex `3 (Green)` <->
      `4 (Red)` with a Green-dominant duty cycle (default `5:1` Green:Red = `83.3% G / 16.7% R`,
      `~60 Hz` full cycle, ~3x above human red-green chromatic flicker fusion) to compensate for
      the much brighter AlGaInP Red die and produce crisp optical yellow!
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import byref, c_size_t, c_ubyte, c_uint16, c_uint32, c_void_p
from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from typing import Protocol


KINECT_VID = 0x045E
KINECT_1414_MOTOR_PID = 0x02B0
KINECT_1473_AUDIO_PIDS = (0x02BB, 0x02AD, 0x02C3)
KINECT_CAMERA_PID = 0x02AE

# Microsoft inbox WHQL WinUSB device interface GUID for Kinect 1473 / K4W Audio Array Control (MI_00)
K4W_AUDIO_WINUSB_GUID = (0xF9DBE212, 0xF689, 0x4FDF, (0xA7, 0x5D, 0x53, 0x2E, 0x95, 0x1F, 0xBD, 0x0A))

ALT_CMD_MAGIC = 0x06022009
ALT_REPLY_MAGIC = 0x0A6FE000
ALT_CMD_SET_LED = 0x10
ALT_CMD_GET_ACCEL = 0x8032

# Model 1414 native LED codes (`bRequest=0x06`)
LED_1414_OFF = 0
LED_1414_GREEN = 1
LED_1414_RED = 2
LED_1414_YELLOW = 3
LED_1414_BLINK_GREEN = 4
LED_1414_BLINK_RED_YELLOW = 6

# Model 1473 / K4W native LED codes (`cmd=0x10`)
LED_1473_OFF = 1
LED_1473_BLINK_GREEN = 2
LED_1473_SOLID_GREEN = 3
LED_1473_SOLID_RED = 4

# Default Green:Red PWM slot ratio for Model 1473 optical yellow mixing.
# The 1473 bi-color LED's AlGaInP Red die is ~4-6x stronger chromatically than its Green die;
# 1:1 reads mainly red, whereas 5:1 Green:Red (~83.3% G / 16.7% R) balances into crisp yellow.
DEFAULT_1473_YELLOW_GREEN_RED_RATIO = 5

FREENECT_COUNTS_PER_G = 819.0
GRAVITY_MPS2 = 9.80665

# Amethyst lock-free Windows Named Shared Memory contract (matches `amethyst_bridge.py`)
DEFAULT_SHM_NAME = "Local\\Kinect1473AmethystV1"
_AMETHYST_SHM_MAGIC = 0x31454D41  # "AME1" little-endian
_AMETHYST_SHM_VERSION = 1
_AMETHYST_SHM_HDR_STRUCT = struct.Struct("<IIQqII")  # magic, version, seq, tick_ms, flags, joint_count

# Windows synchronization & memory-mapping constants
_WIN_SYNCHRONIZE = 0x00100000
_WIN_INFINITE = 0xFFFFFFFF
_WIN_WAIT_OBJECT_0 = 0x00000000
_WIN_FILE_MAP_READ = 0x0004
_WIN_ERROR_INVALID_PARAMETER = 87
_WIN_CREATE_NO_WINDOW = 0x08000000
_WIN_CREATE_NEW_PROCESS_GROUP = 0x00000200


class LedMode(str, Enum):
    OFF = "off"
    SOLID_GREEN = "green"
    SOLID_RED = "red"
    SOLID_YELLOW = "yellow"
    BLINK_GREEN = "blink-green"
    BLINK_YELLOW = "blink-yellow"
    BLINK_RED_YELLOW = "blink-red-yellow"
    # Semantic status modes (12V Power / Modded+API Heartbeat / Watchdog Fault)
    NO_12V_POWER = "no-12v-power"
    MODDED_API_CONNECTED = "modded-api-connected"
    FAULT_STALLED = "fault-stalled"


_ANIMATED_MODES: frozenset[LedMode] = frozenset(
    {
        LedMode.BLINK_YELLOW,
        LedMode.NO_12V_POWER,
        LedMode.MODDED_API_CONNECTED,
        LedMode.FAULT_STALLED,
    }
)


@dataclass(frozen=True)
class KinectAccelTilt:
    ax_raw: int
    ay_raw: int
    az_raw: int
    accel_mps2: tuple[float, float, float]
    tilt_deg: float
    backend: str


@dataclass(frozen=True)
class KinectSystemHealth:
    """Snapshot of Kinect 12V camera power, modded BULK firmware, MCU presence, and Amethyst SHM liveness."""

    has_12v_camera: bool
    is_modded_bulk: bool
    has_audio_motor: bool
    shm_active: bool
    shm_age_ms: float | None
    recommended_mode: LedMode


class _LedTransport(Protocol):
    backend_name: str
    supports_native_yellow: bool

    def send_raw_led(self, code: int) -> bool: ...
    def read_accel_and_tilt(self) -> KinectAccelTilt | None: ...
    def close(self) -> None: ...


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", c_uint32),
        ("Data2", c_uint16),
        ("Data3", c_uint16),
        ("Data4", c_ubyte * 8),
    ]


class _SP_DEVICE_INTERFACE_DATA(ctypes.Structure):
    _fields_ = [
        ("cbSize", c_uint32),
        ("InterfaceClassGuid", _GUID),
        ("Flags", c_uint32),
        ("Reserved", c_size_t),
    ]


def _get_tick_count64() -> int:
    """Return monotonic millisecond tick matching Windows `GetTickCount64` / C# `Environment.TickCount64`."""
    if sys.platform == "win32":
        try:
            fn = ctypes.windll.kernel32.GetTickCount64
            fn.restype = ctypes.c_uint64
            return int(fn())
        except Exception:
            pass
    return int(time.monotonic() * 1000.0)


class _WinUsb1473Transport:
    """Direct zero-driver-change Windows WinUSB transport to Kinect 1473 / K4W `MI_00`."""

    backend_name = "winusb_1473"
    supports_native_yellow = False

    def __init__(self, device_index: int = 0) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WinUSB transport is Windows-only.")
        from ctypes import wintypes

        self._setupapi = ctypes.WinDLL("setupapi.dll", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        self._winusb = ctypes.WinDLL("winusb.dll", use_last_error=True)

        self._setupapi.SetupDiGetClassDevsW.restype = c_void_p
        self._setupapi.SetupDiGetClassDevsW.argtypes = [ctypes.POINTER(_GUID), wintypes.LPCWSTR, wintypes.HWND, c_uint32]
        self._setupapi.SetupDiEnumDeviceInterfaces.argtypes = [
            c_void_p, c_void_p, ctypes.POINTER(_GUID), c_uint32, ctypes.POINTER(_SP_DEVICE_INTERFACE_DATA),
        ]
        self._setupapi.SetupDiGetDeviceInterfaceDetailW.argtypes = [
            c_void_p, ctypes.POINTER(_SP_DEVICE_INTERFACE_DATA), c_void_p, c_uint32, ctypes.POINTER(c_uint32), c_void_p,
        ]
        self._setupapi.SetupDiDestroyDeviceInfoList.argtypes = [c_void_p]

        self._kernel32.CreateFileW.restype = c_void_p
        self._kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, c_uint32, c_uint32, c_void_p, c_uint32, c_uint32, c_void_p,
        ]
        self._kernel32.CloseHandle.argtypes = [c_void_p]

        self._winusb.WinUsb_Initialize.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
        self._winusb.WinUsb_Free.argtypes = [c_void_p]
        self._winusb.WinUsb_SetPipePolicy.argtypes = [c_void_p, c_ubyte, c_uint32, c_uint32, c_void_p]
        self._winusb.WinUsb_WritePipe.argtypes = [c_void_p, c_ubyte, c_void_p, c_uint32, ctypes.POINTER(c_uint32), c_void_p]
        self._winusb.WinUsb_ReadPipe.argtypes = [c_void_p, c_ubyte, c_void_p, c_uint32, ctypes.POINTER(c_uint32), c_void_p]

        d1, d2, d3, d4 = K4W_AUDIO_WINUSB_GUID
        guid = _GUID(d1, d2, d3, (c_ubyte * 8)(*d4))
        # DIGCF_PRESENT (0x02) | DIGCF_DEVICEINTERFACE (0x10)
        hdev = self._setupapi.SetupDiGetClassDevsW(byref(guid), None, None, 0x12)
        if not hdev or hdev == ctypes.c_void_p(-1).value:
            raise RuntimeError("No WinUSB Kinect 1473 audio/motor interface found.")

        self._fh: c_void_p | None = None
        self._wh: c_void_p | None = None
        self._tag = 1
        self._io_lock = threading.Lock()
        try:
            did = _SP_DEVICE_INTERFACE_DATA()
            did.cbSize = ctypes.sizeof(did)
            if not self._setupapi.SetupDiEnumDeviceInterfaces(hdev, None, byref(guid), int(device_index), byref(did)):
                raise RuntimeError(f"Kinect 1473 WinUSB interface index {device_index} not found.")
            req = c_uint32(0)
            self._setupapi.SetupDiGetDeviceInterfaceDetailW(hdev, byref(did), None, 0, byref(req), None)
            if req.value < 8:
                raise RuntimeError("Failed to query WinUSB device interface path.")
            buf = ctypes.create_string_buffer(req.value)
            # SP_DEVICE_INTERFACE_DETAIL_DATA_W.cbSize: 8 on 64-bit Windows, 6 on 32-bit
            cb_detail = 8 if ctypes.sizeof(c_void_p) == 8 else 6
            struct.pack_into("<I", buf, 0, cb_detail)
            if not self._setupapi.SetupDiGetDeviceInterfaceDetailW(hdev, byref(did), buf, req.value, None, None):
                raise RuntimeError("SetupDiGetDeviceInterfaceDetailW failed.")
            path = ctypes.wstring_at(ctypes.addressof(buf) + 4)
        finally:
            self._setupapi.SetupDiDestroyDeviceInfoList(hdev)

        # GENERIC_READ|GENERIC_WRITE (0xC0000000), FILE_SHARE_READ|WRITE (3), OPEN_EXISTING (3), FILE_FLAG_OVERLAPPED (0x40000000)
        fh = self._kernel32.CreateFileW(path, 0xC0000000, 3, None, 3, 0x40000000, None)
        if not fh or fh == ctypes.c_void_p(-1).value:
            raise RuntimeError(f"CreateFileW failed on Kinect 1473 WinUSB interface (err={ctypes.get_last_error()}).")
        wh = c_void_p(0)
        if not self._winusb.WinUsb_Initialize(c_void_p(fh), byref(wh)):
            err = ctypes.get_last_error()
            self._kernel32.CloseHandle(c_void_p(fh))
            raise RuntimeError(f"WinUsb_Initialize failed (err={err}).")

        tmo = c_uint32(250)
        self._winusb.WinUsb_SetPipePolicy(wh, 0x01, 3, 4, byref(tmo))
        self._winusb.WinUsb_SetPipePolicy(wh, 0x81, 3, 4, byref(tmo))
        self._fh = c_void_p(fh)
        self._wh = wh

    def send_raw_led(self, code: int) -> bool:
        if self._wh is None:
            return False
        with self._io_lock:
            tag = self._tag
            self._tag = (self._tag + 1) & 0x7FFFFFFF
            pkt = struct.pack("<IIIII", ALT_CMD_MAGIC, tag, 0, ALT_CMD_SET_LED, int(code))
            nw = c_uint32(0)
            if not self._winusb.WinUsb_WritePipe(self._wh, 0x01, pkt, len(pkt), byref(nw), None) or nw.value != len(pkt):
                return False
            rbuf = ctypes.create_string_buffer(512)
            nr = c_uint32(0)
            if not self._winusb.WinUsb_ReadPipe(self._wh, 0x81, rbuf, 512, byref(nr), None) or nr.value < 12:
                return False
            magic, _, status = struct.unpack("<III", rbuf.raw[:12])
            return magic == ALT_REPLY_MAGIC and status == 0

    def read_accel_and_tilt(self) -> KinectAccelTilt | None:
        if self._wh is None:
            return None
        with self._io_lock:
            tag = self._tag
            self._tag = (self._tag + 1) & 0x7FFFFFFF
            pkt = struct.pack("<IIII", ALT_CMD_MAGIC, tag, 0x68, ALT_CMD_GET_ACCEL)
            nw = c_uint32(0)
            if not self._winusb.WinUsb_WritePipe(self._wh, 0x01, pkt, len(pkt), byref(nw), None) or nw.value != len(pkt):
                return None
            rb1 = ctypes.create_string_buffer(256)
            nr1 = c_uint32(0)
            if not self._winusb.WinUsb_ReadPipe(self._wh, 0x81, rb1, 256, byref(nr1), None) or nr1.value < 32:
                return None
            rb2 = ctypes.create_string_buffer(256)
            nr2 = c_uint32(0)
            self._winusb.WinUsb_ReadPipe(self._wh, 0x81, rb2, 256, byref(nr2), None)
            ax, ay, az, tilt_deg = struct.unpack("<iiii", rb1.raw[16:32])
            scale = GRAVITY_MPS2 / FREENECT_COUNTS_PER_G
            return KinectAccelTilt(
                ax_raw=int(ax),
                ay_raw=int(ay),
                az_raw=int(az),
                accel_mps2=(ax * scale, ay * scale, az * scale),
                tilt_deg=float(tilt_deg),
                backend=self.backend_name,
            )

    def close(self) -> None:
        with self._io_lock:
            if self._wh is not None:
                try:
                    self._winusb.WinUsb_Free(self._wh)
                except Exception:
                    pass
                self._wh = None
            if self._fh is not None:
                try:
                    self._kernel32.CloseHandle(self._fh)
                except Exception:
                    pass
                self._fh = None


class _Libusb1414Transport:
    """PyUSB / libusb transport for Xbox 360 Kinect Model 1414 NUI Motor (`045E:02B0`)."""

    backend_name = "libusb_1414"
    supports_native_yellow = True

    def __init__(self, device_index: int = 0) -> None:
        import usb.core

        devs = list(usb.core.find(find_all=True, idVendor=KINECT_VID, idProduct=KINECT_1414_MOTOR_PID))
        if device_index >= len(devs):
            raise RuntimeError("No Kinect Model 1414 NUI Motor (045E:02B0) found.")
        self._dev = devs[device_index]
        self._io_lock = threading.Lock()

    def send_raw_led(self, code: int) -> bool:
        with self._io_lock:
            try:
                self._dev.ctrl_transfer(0x40, 0x06, int(code), 0, b"", timeout=250)
                return True
            except Exception:
                return False

    def read_accel_and_tilt(self) -> KinectAccelTilt | None:
        with self._io_lock:
            try:
                buf = bytes(self._dev.ctrl_transfer(0xC0, 0x32, 0, 0, 10, timeout=250))
            except Exception:
                return None
            if len(buf) < 10:
                return None
            ax, ay, az = struct.unpack(">hhh", buf[2:8])
            tilt_raw = struct.unpack("b", buf[8:9])[0]
            scale = GRAVITY_MPS2 / FREENECT_COUNTS_PER_G
            return KinectAccelTilt(
                ax_raw=int(ax),
                ay_raw=int(ay),
                az_raw=int(az),
                accel_mps2=(ax * scale, ay * scale, az * scale),
                tilt_deg=float(tilt_raw) * 0.5,
                backend=self.backend_name,
            )

    def close(self) -> None:
        self._dev = None


class _Libusb1473Transport:
    """PyUSB / libusb fallback transport for Kinect 1473 / K4W Audio/Motor (`045E:02BB` / `02AD`)."""

    backend_name = "libusb_1473"
    supports_native_yellow = False

    def __init__(self, device_index: int = 0) -> None:
        import usb.core

        found = []
        for pid in KINECT_1473_AUDIO_PIDS:
            found.extend(usb.core.find(find_all=True, idVendor=KINECT_VID, idProduct=pid))
        if device_index >= len(found):
            raise RuntimeError("No Kinect 1473 libusb audio/motor device found.")
        self._dev = found[device_index]
        self._tag = 1
        self._io_lock = threading.Lock()

    def send_raw_led(self, code: int) -> bool:
        if self._dev is None:
            return False
        with self._io_lock:
            tag = self._tag
            self._tag = (self._tag + 1) & 0x7FFFFFFF
            pkt = struct.pack("<IIIII", ALT_CMD_MAGIC, tag, 0, ALT_CMD_SET_LED, int(code))
            try:
                self._dev.write(0x01, pkt, timeout=250)
                rep = bytes(self._dev.read(0x81, 512, timeout=250))
                if len(rep) < 12:
                    return False
                magic, _, status = struct.unpack("<III", rep[:12])
                return magic == ALT_REPLY_MAGIC and status == 0
            except Exception:
                return False

    def read_accel_and_tilt(self) -> KinectAccelTilt | None:
        if self._dev is None:
            return None
        with self._io_lock:
            tag = self._tag
            self._tag = (self._tag + 1) & 0x7FFFFFFF
            pkt = struct.pack("<IIII", ALT_CMD_MAGIC, tag, 0x68, ALT_CMD_GET_ACCEL)
            try:
                self._dev.write(0x01, pkt, timeout=250)
                rb1 = bytes(self._dev.read(0x81, 256, timeout=250))
                self._dev.read(0x81, 256, timeout=250)
            except Exception:
                return None
            if len(rb1) < 32:
                return None
            ax, ay, az, tilt_deg = struct.unpack("<iiii", rb1[16:32])
            scale = GRAVITY_MPS2 / FREENECT_COUNTS_PER_G
            return KinectAccelTilt(
                ax_raw=int(ax),
                ay_raw=int(ay),
                az_raw=int(az),
                accel_mps2=(ax * scale, ay * scale, az * scale),
                tilt_deg=float(tilt_deg),
                backend=self.backend_name,
            )

    def close(self) -> None:
        self._dev = None


def _probe_camera_usb(device_index: int = 0) -> tuple[bool, bool]:
    """Return `(has_12v_camera, is_modded_bulk)` for Kinect Camera (`045E:02AE`)."""
    try:
        import usb.core

        devs = list(usb.core.find(find_all=True, idVendor=KINECT_VID, idProduct=KINECT_CAMERA_PID))
        if device_index < 0 or device_index >= len(devs):
            return False, False
        has_12v = True
        try:
            cfg = devs[device_index].get_active_configuration()
            for intf in cfg:
                for ep in intf:
                    if ep.bEndpointAddress in (0x81, 0x82):
                        # bmAttributes & 3 == 2 -> USB Bulk (bulk_3072_v3); 1 -> Stock Isochronous
                        if (ep.bmAttributes & 0x03) == 2 and ep.wMaxPacketSize == 512:
                            return has_12v, True
        except Exception:
            pass
        return has_12v, False
    except Exception:
        return False, False


def _probe_audio_motor_winusb(device_index: int = 0) -> bool:
    """Non-disruptive SetupAPI check for Kinect 1473 / K4W WinUSB interface (never opens device handle)."""
    if sys.platform != "win32" or device_index < 0:
        return False
    try:
        from ctypes import wintypes

        setupapi = ctypes.WinDLL("setupapi.dll", use_last_error=True)
        setupapi.SetupDiGetClassDevsW.restype = c_void_p
        setupapi.SetupDiGetClassDevsW.argtypes = [ctypes.POINTER(_GUID), wintypes.LPCWSTR, wintypes.HWND, c_uint32]
        setupapi.SetupDiEnumDeviceInterfaces.argtypes = [
            c_void_p, c_void_p, ctypes.POINTER(_GUID), c_uint32, ctypes.POINTER(_SP_DEVICE_INTERFACE_DATA),
        ]
        setupapi.SetupDiDestroyDeviceInfoList.argtypes = [c_void_p]

        d1, d2, d3, d4 = K4W_AUDIO_WINUSB_GUID
        guid = _GUID(d1, d2, d3, (c_ubyte * 8)(*d4))
        hdev = setupapi.SetupDiGetClassDevsW(byref(guid), None, None, 0x12)
        if not hdev or hdev == ctypes.c_void_p(-1).value:
            return False
        try:
            did = _SP_DEVICE_INTERFACE_DATA()
            did.cbSize = ctypes.sizeof(did)
            return bool(setupapi.SetupDiEnumDeviceInterfaces(hdev, None, byref(guid), int(device_index), byref(did)))
        finally:
            setupapi.SetupDiDestroyDeviceInfoList(hdev)
    except Exception:
        return False


def _probe_audio_motor_usb(device_index: int = 0) -> bool:
    """Return True if a Kinect 1414 Motor (`02B0`) or 1473 Audio/Motor (`02BB`/`02AD`/`02C3`) MCU is present."""
    if device_index < 0:
        return False
    if _probe_audio_motor_winusb(device_index):
        return True
    try:
        import usb.core

        found = list(usb.core.find(find_all=True, idVendor=KINECT_VID, idProduct=KINECT_1414_MOTOR_PID))
        for pid in KINECT_1473_AUDIO_PIDS:
            found.extend(usb.core.find(find_all=True, idVendor=KINECT_VID, idProduct=pid))
        return device_index < len(found)
    except Exception:
        return False


def _probe_amethyst_shm(
    shm_name: str = DEFAULT_SHM_NAME,
    *,
    stale_ms: float = 2500.0,
) -> tuple[bool, float | None, bool]:
    """Lock-free read-only probe of Amethyst Windows Named Shared Memory (`Local\\Kinect1473AmethystV1`).

    Uses `OpenFileMappingW` so querying an absent mapping never creates a stray kernel object.
    Returns `(shm_active, shm_age_ms, shm_stalled)`:
      - `shm_active=True`: valid `"AME1"` header with active publishing flags (`seq > 0, flags != 0`)
        and fresh heartbeat (`age_ms <= stale_ms`).
      - `shm_stalled=True`: valid `"AME1"` header left with active flags (or crashed mid-seqlock write)
        whose timestamp has gone stale (`age_ms > stale_ms`) without cleanly closing (`flags=0`).
    """
    if not shm_name or sys.platform != "win32":
        return False, None, False
    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        k32.OpenFileMappingW.restype = c_void_p
        k32.OpenFileMappingW.argtypes = [c_uint32, ctypes.c_int, wintypes.LPCWSTR]
        k32.MapViewOfFile.restype = c_void_p
        k32.MapViewOfFile.argtypes = [c_void_p, c_uint32, c_uint32, c_uint32, c_size_t]
        k32.UnmapViewOfFile.restype = ctypes.c_int
        k32.UnmapViewOfFile.argtypes = [c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [c_void_p]

        hmap = k32.OpenFileMappingW(_WIN_FILE_MAP_READ, 0, shm_name)
        if not hmap:
            return False, None, False
        view = None
        try:
            view = k32.MapViewOfFile(hmap, _WIN_FILE_MAP_READ, 0, 0, 64)
            if not view:
                return False, None, False

            coherent: tuple[int, int, int, int, int, int] | None = None
            for attempt in range(8):
                seq1 = ctypes.c_uint64.from_address(view + 8).value
                if seq1 & 1:
                    if attempt >= 4:
                        time.sleep(0.0005)
                    continue
                raw = ctypes.string_at(view, _AMETHYST_SHM_HDR_STRUCT.size)
                seq2 = ctypes.c_uint64.from_address(view + 8).value
                if seq1 == seq2:
                    coherent = _AMETHYST_SHM_HDR_STRUCT.unpack_from(raw, 0)
                    break

            now_ms = _get_tick_count64()
            if coherent is None:
                # Seqlock stayed odd across retries (either active write or writer crashed mid-commit!)
                raw = ctypes.string_at(view, _AMETHYST_SHM_HDR_STRUCT.size)
                magic, ver, _seq, tick_ms, _flags, _jcnt = _AMETHYST_SHM_HDR_STRUCT.unpack_from(raw, 0)
                if magic != _AMETHYST_SHM_MAGIC or ver != _AMETHYST_SHM_VERSION:
                    return False, None, False
                age_ms = max(0.0, float(now_ms - int(tick_ms)))
                if age_ms > float(stale_ms):
                    return False, age_ms, True
                return True, age_ms, False

            magic, ver, seq, tick_ms, flags, _jcnt = coherent
            if magic != _AMETHYST_SHM_MAGIC or ver != _AMETHYST_SHM_VERSION:
                return False, None, False
            age_ms = max(0.0, float(now_ms - int(tick_ms)))
            if seq == 0 or flags == 0:
                return False, age_ms, False
            if age_ms <= float(stale_ms):
                return True, age_ms, False
            return False, age_ms, True
        finally:
            if view:
                k32.UnmapViewOfFile(view)
            k32.CloseHandle(hmap)
    except Exception:
        return False, None, False


def detect_modded_kinect_camera(device_index: int = 0) -> bool:
    """Return True if the attached Kinect camera (`045E:02AE`) exposes Kononect BULK (`bulk_3072_v3`) endpoints."""
    _, is_modded = _probe_camera_usb(device_index)
    return is_modded


def check_power_and_api_status(
    device_index: int = 0,
    shm_name: str = DEFAULT_SHM_NAME,
    *,
    stale_ms: float = 2500.0,
) -> KinectSystemHealth:
    """Inspect Kinect 12V camera power, modded BULK firmware, Motor/Audio MCU, and Amethyst SHM status.

    Returns a `KinectSystemHealth` dataclass with the recommended semantic `LedMode`:
      - `NO_12V_POWER`: Motor/Audio MCU present on 5V USB, but 12V camera (`02AE`) is absent
        (hardware power / USB connection fault -> Red double-blink).
      - `OFF`: Neither 12V camera nor Motor/Audio MCU detected.
      - `MODDED_API_CONNECTED`: Modded BULK camera + live Amethyst SHM heartbeat (solid Yellow).
      - `BLINK_YELLOW`: Modded BULK camera, idle / no active Amethyst SHM connection (including
        when a host software process stops updating SHM — software errors NEVER turn the LED red).
      - `SOLID_GREEN`: Stock non-modded camera healthy.
    """
    has_12v, is_modded = _probe_camera_usb(device_index)
    has_audio_motor = _probe_audio_motor_usb(device_index)
    shm_active, shm_age_ms, _shm_stalled = _probe_amethyst_shm(shm_name, stale_ms=stale_ms)

    if not has_12v:
        rec = LedMode.NO_12V_POWER if has_audio_motor else LedMode.OFF
    elif is_modded:
        rec = LedMode.MODDED_API_CONNECTED if shm_active else LedMode.BLINK_YELLOW
    else:
        rec = LedMode.SOLID_GREEN

    return KinectSystemHealth(
        has_12v_camera=has_12v,
        is_modded_bulk=is_modded,
        has_audio_motor=has_audio_motor,
        shm_active=shm_active,
        shm_age_ms=shm_age_ms,
        recommended_mode=rec,
    )


class KinectLedController:
    """High-level Xbox 360 Kinect 1414 / 1473 front LED, accelerometer, & keepalive watchdog controller.

    Safely runs background semantic status patterns — including `BLINK_YELLOW` (idle modded firmware),
    `MODDED_API_CONNECTED` (steady solid Yellow active tracking), `NO_12V_POWER` (double-blink Red),
    and `FAULT_STALLED` (rapid flashing Red on physical camera USB stall) — using native hardware
    yellow on Model 1414 and Green-dominant (`5:1` G:R) optical PWM yellow on Model 1473 / K4W.
    Red is strictly reserved for internal hardware or USB/12V connection faults — NEVER software errors.
    """

    def __init__(
        self,
        device_index: int = 0,
        *,
        transport: _LedTransport | None = None,
        green_red_ratio: int | None = None,
        red_green_ratio: int | None = None,
    ) -> None:
        self.device_index = int(device_index)
        self._transport: _LedTransport | None = transport
        env_gr = os.environ.get("KONONECT_LED_YELLOW_GREEN_RATIO", "").strip()
        if green_red_ratio is not None:
            self._green_red_ratio: int | None = max(1, int(green_red_ratio))
            self._red_green_ratio: int = 1
        elif red_green_ratio is not None:
            self._green_red_ratio = None
            self._red_green_ratio = max(1, int(red_green_ratio))
        else:
            parsed_gr = DEFAULT_1473_YELLOW_GREEN_RED_RATIO
            if env_gr:
                try:
                    parsed_gr = max(1, int(env_gr))
                except ValueError:
                    parsed_gr = DEFAULT_1473_YELLOW_GREEN_RED_RATIO
            self._green_red_ratio = parsed_gr
            self._red_green_ratio = 1
        self._pwm_step: int = 0
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._mode: LedMode = LedMode.SOLID_GREEN
        self._active_mode: LedMode = LedMode.SOLID_GREEN
        self._restore_mode: LedMode | None = LedMode.SOLID_GREEN
        self._on_s: float = 0.45
        self._off_s: float = 0.45

        # Lock-free O(1) in-process keepalive watchdog state (zero USB I/O on caller thread!)
        self._watchdog_enabled: bool = False
        self._watchdog_timeout_s: float = 3.0
        self._watchdog_modded_mode: bool = True
        self._watchdog_stalled: bool = False
        self._last_heartbeat_ts: float = 0.0
        self._api_connected: bool = False
        self._last_frame_seq: int | None = None
        self._heartbeat_count: int = 0

    @property
    def backend_name(self) -> str:
        return self._transport.backend_name if self._transport is not None else "unavailable"

    @property
    def is_open(self) -> bool:
        return self._transport is not None

    @property
    def current_mode(self) -> LedMode:
        """Current effective LED mode (reflecting live keepalive watchdog state when enabled)."""
        return self._resolve_effective_mode() if self._watchdog_enabled else self._active_mode

    @property
    def is_stalled(self) -> bool:
        """True if the keepalive watchdog is enabled and heartbeats have timed out."""
        if not self._watchdog_enabled:
            return False
        return (time.monotonic() - self._last_heartbeat_ts) > self._watchdog_timeout_s

    @property
    def last_frame_seq(self) -> int | None:
        return self._last_frame_seq

    @property
    def heartbeat_count(self) -> int:
        return self._heartbeat_count

    def open(self) -> bool:
        if self._transport is not None:
            return True
        # Priority: 1) Windows native WinUSB for 1473/K4W (zero driver change, HVCI ON)
        #           2) Model 1414 NUI Motor (`045E:02B0`) via libusb
        #           3) Model 1473/K4W Audio/Motor (`045E:02BB`/`02AD`) via libusb fallback
        candidates = []
        if sys.platform == "win32":
            candidates.append(_WinUsb1473Transport)
        candidates.extend((_Libusb1414Transport, _Libusb1473Transport))
        for cls in candidates:
            try:
                self._transport = cls(device_index=self.device_index)
                return True
            except Exception:
                continue
        return False

    def feed_heartbeat(self, api_connected: bool = False, frame_seq: int | None = None) -> None:
        """O(1) lock-free keepalive heartbeat update (zero USB I/O or lock contention on caller thread)."""
        now = time.monotonic()
        prev_api = self._api_connected
        was_stalled = self._watchdog_stalled or (
            self._watchdog_enabled and (now - self._last_heartbeat_ts) > self._watchdog_timeout_s
        )
        self._last_heartbeat_ts = now
        self._api_connected = bool(api_connected)
        if frame_seq is not None:
            self._last_frame_seq = int(frame_seq)
        self._heartbeat_count += 1
        if was_stalled or (self._api_connected != prev_api):
            self._wake_evt.set()

    def enable_watchdog(self, timeout_s: float = 3.0, modded_mode: bool = True) -> bool:
        """Enable automatic keepalive stall detection (`FAULT_STALLED`) and instant recovery on fresh heartbeats."""
        if not self.open() or self._transport is None:
            return False
        self._watchdog_timeout_s = max(0.05, float(timeout_s))
        self._watchdog_modded_mode = bool(modded_mode)
        self._last_heartbeat_ts = time.monotonic()
        self._watchdog_stalled = False
        self._watchdog_enabled = True
        self._active_mode = self._resolve_effective_mode()

        if self._thread is None or not self._thread.is_alive():
            self._stop_evt.clear()
            self._wake_evt.clear()
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="kononect-led",
                daemon=True,
            )
            self._thread.start()
        else:
            self._wake_evt.set()
        return True

    def disable_watchdog(self) -> None:
        """Disable keepalive watchdog and return to manually configured `LedMode`."""
        self._watchdog_enabled = False
        self._watchdog_stalled = False
        self._wake_evt.set()

    def _resolve_effective_mode(self) -> LedMode:
        if not self._watchdog_enabled:
            return self._mode
        elapsed = time.monotonic() - self._last_heartbeat_ts
        if elapsed > self._watchdog_timeout_s:
            self._watchdog_stalled = True
            return LedMode.FAULT_STALLED
        self._watchdog_stalled = False
        if self._watchdog_modded_mode:
            return LedMode.MODDED_API_CONNECTED if self._api_connected else LedMode.BLINK_YELLOW
        return LedMode.SOLID_GREEN

    def _red_code(self) -> int:
        assert self._transport is not None
        return LED_1414_RED if self._transport.supports_native_yellow else LED_1473_SOLID_RED

    def _green_code(self) -> int:
        assert self._transport is not None
        return LED_1414_GREEN if self._transport.supports_native_yellow else LED_1473_SOLID_GREEN

    def _off_code(self) -> int:
        assert self._transport is not None
        return LED_1414_OFF if self._transport.supports_native_yellow else LED_1473_OFF

    def _send_static_mode(self, mode: LedMode) -> bool:
        if self._transport is None:
            return False
        if self._transport.supports_native_yellow:
            table = {
                LedMode.OFF: LED_1414_OFF,
                LedMode.SOLID_GREEN: LED_1414_GREEN,
                LedMode.SOLID_RED: LED_1414_RED,
                LedMode.SOLID_YELLOW: LED_1414_YELLOW,
                LedMode.BLINK_GREEN: LED_1414_BLINK_GREEN,
                LedMode.BLINK_RED_YELLOW: LED_1414_BLINK_RED_YELLOW,
            }
            code = table.get(mode, LED_1414_GREEN)
            return self._transport.send_raw_led(code)
        table_1473 = {
            LedMode.OFF: LED_1473_OFF,
            LedMode.SOLID_GREEN: LED_1473_SOLID_GREEN,
            LedMode.SOLID_RED: LED_1473_SOLID_RED,
            LedMode.BLINK_GREEN: LED_1473_BLINK_GREEN,
        }
        code = table_1473.get(mode, LED_1473_SOLID_GREEN)
        return self._transport.send_raw_led(code)

    def _wait_step(self, duration_s: float, expected_mode: LedMode) -> bool:
        """Wait `duration_s` while waking immediately on stop, heartbeat recovery, or watchdog timeout."""
        deadline = time.monotonic() + max(0.005, float(duration_s))
        while True:
            if self._stop_evt.is_set():
                return False
            if self._resolve_effective_mode() != expected_mode:
                return False
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return True
            chunk = min(rem, 0.03) if self._watchdog_enabled else rem
            if self._wake_evt.wait(timeout=chunk):
                self._wake_evt.clear()
                if self._stop_evt.is_set() or self._resolve_effective_mode() != expected_mode:
                    return False

    def _run_pwm_yellow_window(self, duration_s: float, expected_mode: LedMode | None = None) -> bool:
        """Optically mix Green (3) + Red (4) on Model 1473 with Green-dominant PWM duty.

        On the Xbox 360 Kinect 1473 bi-color SMD LED, the AlGaInP Red die is ~4-6x brighter/
        more chromatically dominant than the Green die (1:1 reads mainly red). Defaulting to
        5:1 Green:Red (~83.3% G / 16.7% R, ~60 Hz cycle at ~360 Hz USB rate, well above human
        ~15-25 Hz red-green chromatic flicker fusion) balances both dies into crisp yellow.
        """
        if self._transport is None:
            return False
        deadline = time.perf_counter() + max(0.01, float(duration_s))
        if self._green_red_ratio is not None:
            period = self._green_red_ratio + 1
            red_slot = self._green_red_ratio
            while (not self._stop_evt.is_set()) and (time.perf_counter() < deadline):
                if expected_mode is not None and self._resolve_effective_mode() != expected_mode:
                    return True
                code = LED_1473_SOLID_RED if (self._pwm_step % period == red_slot) else LED_1473_SOLID_GREEN
                if not self._transport.send_raw_led(code):
                    return False
                self._pwm_step += 1
        else:
            period = 1 + self._red_green_ratio
            while (not self._stop_evt.is_set()) and (time.perf_counter() < deadline):
                if expected_mode is not None and self._resolve_effective_mode() != expected_mode:
                    return True
                code = LED_1473_SOLID_GREEN if (self._pwm_step % period == 0) else LED_1473_SOLID_RED
                if not self._transport.send_raw_led(code):
                    return False
                self._pwm_step += 1
        return True

    def _drive_yellow_phase(self, duration_s: float, expected_mode: LedMode) -> bool:
        """Drive Yellow for `duration_s` (native yellow on 1414, ~360 Hz R/G PWM on 1473)."""
        assert self._transport is not None
        if self._transport.supports_native_yellow:
            if not self._transport.send_raw_led(LED_1414_YELLOW):
                return False
            self._wait_step(duration_s, expected_mode)
            return True
        return self._run_pwm_yellow_window(duration_s, expected_mode=expected_mode)

    def _worker_loop(self) -> None:
        if self._transport is None:
            return
        last_static_mode: LedMode | None = None
        while not self._stop_evt.is_set():
            mode = self._resolve_effective_mode()
            self._active_mode = mode

            if mode == LedMode.SOLID_YELLOW and (not self._transport.supports_native_yellow):
                last_static_mode = None
                if not self._run_pwm_yellow_window(0.25, expected_mode=mode):
                    self._wait_step(0.25, mode)
                continue

            if mode == LedMode.BLINK_YELLOW:
                last_static_mode = None
                if not self._drive_yellow_phase(self._on_s, mode):
                    self._wait_step(0.25, mode)
                    continue
                if self._stop_evt.is_set() or self._resolve_effective_mode() != mode:
                    continue
                self._transport.send_raw_led(self._off_code())
                self._wait_step(self._off_s, mode)
                continue

            if mode == LedMode.BLINK_RED_YELLOW and (not self._transport.supports_native_yellow):
                last_static_mode = None
                if not self._run_pwm_yellow_window(self._on_s, expected_mode=mode):
                    self._wait_step(0.25, mode)
                    continue
                if self._stop_evt.is_set() or self._resolve_effective_mode() != mode:
                    continue
                self._transport.send_raw_led(LED_1473_SOLID_RED)
                self._wait_step(self._off_s, mode)
                continue

            if mode == LedMode.NO_12V_POWER:
                # Fast double-blink Red: 140ms Red / 140ms Off / 140ms Red / 650ms Off
                last_static_mode = None
                red, off = self._red_code(), self._off_code()
                if not self._transport.send_raw_led(red):
                    self._wait_step(0.25, mode)
                    continue
                if not self._wait_step(0.14, mode):
                    continue
                self._transport.send_raw_led(off)
                if not self._wait_step(0.14, mode):
                    continue
                self._transport.send_raw_led(red)
                if not self._wait_step(0.14, mode):
                    continue
                self._transport.send_raw_led(off)
                self._wait_step(0.65, mode)
                continue

            if mode == LedMode.MODDED_API_CONNECTED:
                # Active / connected modded Kinect -> steady SOLID YELLOW (Red is strictly reserved for errors!)
                if self._transport.supports_native_yellow:
                    if last_static_mode != mode:
                        if self._transport.send_raw_led(LED_1414_YELLOW):
                            last_static_mode = mode
                        else:
                            self._wait_step(0.25, mode)
                            continue
                    self._wait_step(0.10, mode)
                else:
                    last_static_mode = None
                    if not self._run_pwm_yellow_window(0.25, expected_mode=mode):
                        self._wait_step(0.25, mode)
                continue

            if mode == LedMode.FAULT_STALLED:
                # Rapid flashing Red: 150ms Red / 150ms Off
                last_static_mode = None
                if not self._transport.send_raw_led(self._red_code()):
                    self._wait_step(0.25, mode)
                    continue
                if not self._wait_step(0.15, mode):
                    continue
                self._transport.send_raw_led(self._off_code())
                self._wait_step(0.15, mode)
                continue

            # Static hardware mode (used while watchdog is active or after live mode transitions)
            if mode != last_static_mode:
                if self._send_static_mode(mode):
                    last_static_mode = mode
                else:
                    self._wait_step(0.25, mode)
                    continue
            self._wait_step(0.10, mode)

    def _stop_worker_thread(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def start_mode(
        self,
        mode: LedMode = LedMode.BLINK_YELLOW,
        *,
        on_s: float = 0.45,
        off_s: float = 0.45,
        restore_on_stop: LedMode | None = LedMode.SOLID_GREEN,
    ) -> bool:
        """Apply an LED mode immediately (spawning a lightweight daemon thread if blinking/PWM/watchdog is needed)."""
        self._stop_worker_thread()
        if not self.open() or self._transport is None:
            return False
        self._mode = mode
        self._active_mode = mode
        self._on_s = max(0.05, float(on_s))
        self._off_s = max(0.05, float(off_s))
        self._restore_mode = restore_on_stop
        self._stop_evt.clear()
        self._wake_evt.clear()

        needs_thread = (
            mode in _ANIMATED_MODES
            or self._watchdog_enabled
            or (mode == LedMode.SOLID_YELLOW and not self._transport.supports_native_yellow)
            or (mode == LedMode.BLINK_RED_YELLOW and not self._transport.supports_native_yellow)
        )
        if not needs_thread:
            return self._send_static_mode(mode)

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="kononect-led",
            daemon=True,
        )
        self._thread.start()
        return True

    def pulse_modified_indication(self, duration_s: float = 3.0, *, restore: LedMode = LedMode.SOLID_GREEN) -> bool:
        """Flash yellow for `duration_s` seconds (e.g. immediately after flashing `bulk_3072_v3`), then restore."""
        if not self.start_mode(LedMode.BLINK_YELLOW, on_s=0.35, off_s=0.35, restore_on_stop=restore):
            return False
        try:
            time.sleep(max(0.2, float(duration_s)))
        finally:
            self.stop(close_transport=True)
        return True

    def read_accel_and_tilt(self) -> KinectAccelTilt | None:
        if not self.open() or self._transport is None:
            return None
        return self._transport.read_accel_and_tilt()

    def stop(self, *, close_transport: bool = True) -> None:
        self._stop_worker_thread()
        if close_transport:
            self._watchdog_enabled = False
            self._watchdog_stalled = False
        if self._transport is not None and self._restore_mode is not None:
            try:
                if self._restore_mode in (LedMode.OFF, LedMode.SOLID_GREEN, LedMode.SOLID_RED, LedMode.BLINK_GREEN):
                    self._send_static_mode(self._restore_mode)
            except Exception:
                pass
        if close_transport and self._transport is not None:
            self._transport.close()
            self._transport = None

    def __enter__(self) -> KinectLedController:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop(close_transport=True)


def _wait_for_pid_exit(parent_pid: int) -> bool:
    """Block at 0.00% CPU until `parent_pid` exits (Windows `OpenProcess(SYNCHRONIZE)` + `WaitForSingleObject`)."""
    pid = int(parent_pid)
    if pid <= 0:
        return False
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        k32.OpenProcess.restype = c_void_p
        k32.OpenProcess.argtypes = [c_uint32, ctypes.c_int, c_uint32]
        k32.WaitForSingleObject.restype = c_uint32
        k32.WaitForSingleObject.argtypes = [c_void_p, c_uint32]
        k32.CloseHandle.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [c_void_p]

        handle = k32.OpenProcess(_WIN_SYNCHRONIZE, 0, pid)
        if not handle:
            # ERROR_INVALID_PARAMETER (87) -> process already exited before guardian attached
            return ctypes.get_last_error() == _WIN_ERROR_INVALID_PARAMETER
        try:
            rc = k32.WaitForSingleObject(handle, _WIN_INFINITE)
            return rc == _WIN_WAIT_OBJECT_0
        finally:
            k32.CloseHandle(handle)

    # POSIX fallback
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
        time.sleep(0.1)


def run_crash_guardian(
    parent_pid: int,
    device_index: int = 0,
    *,
    flash_duration_s: float = 1.5,
    transport: _LedTransport | None = None,
) -> int:
    """Out-of-process anti-zombie cleanup guardian: wait for `parent_pid` exit and reset LED cleanly.

    Red is strictly reserved for internal hardware or USB/12V connection faults — NEVER software
    errors. Therefore, if the 12V Kinect camera is still healthy on USB when the host process exits,
    restore `SOLID_GREEN` immediately with zero Red flash; only flash Red (`NO_12V_POWER`) when
    12V camera power/connection itself was lost.
    """
    if not _wait_for_pid_exit(parent_pid):
        return 1

    ctrl = KinectLedController(device_index=device_index, transport=transport)
    opened = False
    if transport is not None:
        opened = ctrl.open()
    else:
        # Allow a brief window for OS handle teardown if parent just hard-crashed while holding WinUSB
        for _ in range(10):
            if ctrl.open():
                opened = True
                break
            time.sleep(0.05)
    if not opened:
        return 1

    has_12v, _ = _probe_camera_usb(device_index)
    try:
        if has_12v:
            # Hardware is healthy; host process exit is software-side -> restore cleanly, never Red!
            ctrl.start_mode(LedMode.SOLID_GREEN, restore_on_stop=LedMode.SOLID_GREEN)
        else:
            # 12V camera power/connection lost -> signal hardware fault before turning LED off
            if ctrl.start_mode(LedMode.NO_12V_POWER, restore_on_stop=LedMode.OFF):
                time.sleep(max(0.05, float(flash_duration_s)))
    finally:
        ctrl.stop(close_transport=True)
    return 0


def spawn_crash_guardian(
    parent_pid: int | None = None,
    device_index: int = 0,
    *,
    flash_duration_s: float = 1.5,
) -> subprocess.Popen | None:
    """Spawn a detached 0.00%-CPU crash guardian subprocess monitoring `parent_pid`.

    On a clean application shutdown, terminate the returned `Popen` handle so no crash flash occurs.
    If the parent hard-crashes (`SIGSEGV` / killed) without calling `stop()`, the guardian wakes within
    milliseconds, flashes Red (`1.5s`), and resets the Kinect LED cleanly to `SOLID_GREEN` (or `OFF`).
    """
    if getattr(sys, "frozen", False):
        return None
    pid = os.getpid() if parent_pid is None else int(parent_pid)
    if pid <= 0:
        return None

    cmd = [
        sys.executable,
        "-m",
        "kononect.led",
        "--watch-pid",
        str(pid),
        "--device-index",
        str(int(device_index)),
        "--crash-flash-s",
        f"{max(0.05, float(flash_duration_s)):.3f}",
    ]
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p]
    if repo_root not in pp_parts:
        env["PYTHONPATH"] = os.pathsep.join([repo_root, *pp_parts]) if pp_parts else repo_root

    kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = _WIN_CREATE_NO_WINDOW | _WIN_CREATE_NEW_PROCESS_GROUP
    try:
        return subprocess.Popen(cmd, **kwargs)  # type: ignore[arg-type]
    except Exception:
        return None


def run_shm_watch_loop(
    device_index: int = 0,
    shm_name: str = DEFAULT_SHM_NAME,
    *,
    poll_interval_s: float = 0.25,
    stale_ms: float = 2500.0,
    duration_s: float = 0.0,
    transport: _LedTransport | None = None,
    stop_event: threading.Event | None = None,
    verbose: bool = True,
) -> int:
    """Standalone lightweight keepalive monitor polling Amethyst SHM every 250 ms and updating the Kinect LED."""
    ctrl = KinectLedController(device_index=device_index, transport=transport)
    if not ctrl.open():
        if verbose:
            print("[!] Could not open Kinect Motor/Audio LED controller (check USB connection & WinUSB/libusb driver).")
        return 1

    poll_s = max(0.02, float(poll_interval_s))
    t_start = time.monotonic()
    last_mode: LedMode | None = None
    if verbose:
        print(
            f"[*] Watching SHM '{shm_name}' (poll={poll_s * 1000.0:.0f} ms, stale={stale_ms:.0f} ms) "
            f"via backend={ctrl.backend_name} (Press Ctrl+C to stop)"
        )
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            health = check_power_and_api_status(device_index, shm_name, stale_ms=stale_ms)
            target = health.recommended_mode
            if target == LedMode.OFF and ctrl.is_open and not health.has_12v_camera:
                # Transport is open on the 5V Motor/Audio MCU while 12V camera is absent
                target = LedMode.NO_12V_POWER
            if target != last_mode:
                restore = LedMode.SOLID_GREEN if health.has_12v_camera else LedMode.OFF
                ctrl.start_mode(target, restore_on_stop=restore)
                last_mode = target
                if verbose:
                    age_txt = f"{health.shm_age_ms:.0f}ms" if health.shm_age_ms is not None else "n/a"
                    print(
                        f"[+] LED -> {target.value} "
                        f"(12V={health.has_12v_camera} modded={health.is_modded_bulk} "
                        f"shm_active={health.shm_active} age={age_txt})"
                    )
            if duration_s > 0.0 and (time.monotonic() - t_start) >= float(duration_s):
                break
            if stop_event is not None:
                if stop_event.wait(timeout=poll_s):
                    break
            else:
                time.sleep(poll_s)
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.stop(close_transport=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kononect Xbox 360 Kinect 1414/1473 Front LED, Watchdog & Accelerometer Controller")
    ap.add_argument(
        "--mode",
        choices=[m.value for m in LedMode],
        default=LedMode.BLINK_YELLOW.value,
        help="LED mode to activate (default: blink-yellow for modified-firmware indication).",
    )
    ap.add_argument("--auto-modded", action="store_true", help="Auto-detect 12V power, modded bulk_3072_v3 camera, and Amethyst SHM -> semantic LED mode.")
    ap.add_argument("--status", action="store_true", help="Print Kinect 12V power, firmware, and Amethyst SHM health status and exit.")
    ap.add_argument("--watch-pid", type=int, default=0, help="Out-of-process anti-zombie crash guardian: wait for PID exit, flash Red, then reset LED.")
    ap.add_argument("--watch-shm", action="store_true", help="Standalone keepalive monitor polling Amethyst SHM every 250 ms and updating LED automatically.")
    ap.add_argument("--shm-name", type=str, default=DEFAULT_SHM_NAME, help=f"Windows Named Shared Memory tag (default: {DEFAULT_SHM_NAME}).")
    ap.add_argument("--poll-ms", type=float, default=250.0, help="Polling interval in ms for --watch-shm (default: 250).")
    ap.add_argument("--stale-ms", type=float, default=2500.0, help="SHM heartbeat timeout in ms before reporting idle (default: 2500).")
    ap.add_argument("--crash-flash-s", type=float, default=1.5, help="Red flash duration in seconds on --watch-pid exit (default: 1.5).")
    ap.add_argument("--duration", type=float, default=0.0, help="Seconds to run before restoring solid green (0 = run until Ctrl+C).")
    ap.add_argument("--on-s", type=float, default=0.45, help="Blink ON phase duration in seconds.")
    ap.add_argument("--off-s", type=float, default=0.45, help="Blink OFF phase duration in seconds.")
    ap.add_argument(
        "--yellow-green-ratio",
        type=int,
        default=None,
        help=f"Model 1473 optical yellow Green:Red PWM slot ratio (default: {DEFAULT_1473_YELLOW_GREEN_RED_RATIO}, i.e. 5:1 G:R).",
    )
    ap.add_argument("--device-index", type=int, default=0, help="Kinect index (default: 0).")
    ap.add_argument("--accel", action="store_true", help="Also read and print live Kinect accelerometer & tilt.")
    args = ap.parse_args(argv)

    if args.status:
        health = check_power_and_api_status(args.device_index, args.shm_name, stale_ms=args.stale_ms)
        age_txt = f"{health.shm_age_ms:.1f} ms" if health.shm_age_ms is not None else "none"
        print(
            f"[*] Kinect Health: 12V_camera={health.has_12v_camera} modded_bulk={health.is_modded_bulk} "
            f"audio_motor={health.has_audio_motor} shm_active={health.shm_active} "
            f"shm_age={age_txt} -> recommended={health.recommended_mode.value}"
        )
        return 0

    if args.watch_pid > 0:
        return run_crash_guardian(
            args.watch_pid,
            device_index=args.device_index,
            flash_duration_s=args.crash_flash_s,
        )

    if args.watch_shm:
        return run_shm_watch_loop(
            device_index=args.device_index,
            shm_name=args.shm_name,
            poll_interval_s=max(0.05, args.poll_ms / 1000.0),
            stale_ms=args.stale_ms,
            duration_s=args.duration,
        )

    mode = LedMode(args.mode)
    restore_mode = LedMode.SOLID_GREEN
    if args.auto_modded:
        health = check_power_and_api_status(args.device_index, args.shm_name, stale_ms=args.stale_ms)
        mode = health.recommended_mode
        restore_mode = LedMode.SOLID_GREEN if health.has_12v_camera else LedMode.OFF
        print(
            f"[*] Kinect health: 12V={health.has_12v_camera} modded={health.is_modded_bulk} "
            f"shm_active={health.shm_active} -> LED mode={mode.value}"
        )

    ctrl = KinectLedController(device_index=args.device_index, green_red_ratio=args.yellow_green_ratio)
    if not ctrl.open():
        print("[!] Could not open Kinect Motor/Audio LED controller (check USB connection & WinUSB/libusb driver).")
        return 1

    print(f"[*] Connected to Kinect LED controller via backend={ctrl.backend_name}")
    if args.accel:
        at = ctrl.read_accel_and_tilt()
        if at is not None:
            print(
                f"[*] Accel raw=({at.ax_raw}, {at.ay_raw}, {at.az_raw}) "
                f"m/s^2=({at.accel_mps2[0]:+.2f}, {at.accel_mps2[1]:+.2f}, {at.accel_mps2[2]:+.2f}) "
                f"tilt={at.tilt_deg:+.1f} deg"
            )

    if not ctrl.start_mode(mode, on_s=args.on_s, off_s=args.off_s, restore_on_stop=restore_mode):
        print(f"[!] Failed to set LED mode {mode.value}.")
        ctrl.stop()
        return 1

    print(f"[+] Front LED active: {mode.value} (Press Ctrl+C to stop)")
    try:
        if args.duration > 0:
            time.sleep(args.duration)
        elif mode in _ANIMATED_MODES or mode in (LedMode.SOLID_YELLOW, LedMode.BLINK_RED_YELLOW):
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.stop(close_transport=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
