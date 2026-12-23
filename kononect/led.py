"""Cross-model Xbox 360 Kinect (Model 1414 & Model 1473 / K4W) Front LED & Accelerometer Controller.

Provides hardware status indication — specifically **Flashing Yellow** (`LedMode.BLINK_YELLOW`)
to indicate Kononect's modified `bulk_3072_v3` firmware state — plus live 3-axis accelerometer
and tilt readout (`read_accel_and_tilt()`) without disrupting Windows 11 Memory Integrity (HVCI)
or camera streaming on `VID_045E&PID_02AE`.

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
      Because USB bulk round-trips run at `~360 Hz` (`~2.8 ms/cmd`), `SOLID_YELLOW` and the ON
      phase of `BLINK_YELLOW` time-division-multiplex `3 (Green)` <-> `4 (Red)` at `~180 Hz` per
      color (~3x above human critical flicker fusion), producing steady optical yellow/amber!
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import byref, c_size_t, c_ubyte, c_uint16, c_uint32, c_void_p
from dataclasses import dataclass
from enum import Enum
import struct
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

FREENECT_COUNTS_PER_G = 819.0
GRAVITY_MPS2 = 9.80665


class LedMode(str, Enum):
    OFF = "off"
    SOLID_GREEN = "green"
    SOLID_RED = "red"
    SOLID_YELLOW = "yellow"
    BLINK_GREEN = "blink-green"
    BLINK_YELLOW = "blink-yellow"
    BLINK_RED_YELLOW = "blink-red-yellow"


@dataclass(frozen=True)
class KinectAccelTilt:
    ax_raw: int
    ay_raw: int
    az_raw: int
    accel_mps2: tuple[float, float, float]
    tilt_deg: float
    backend: str


class _LedTransport(Protocol):
    backend_name: str
    supports_native_yellow: bool

    def send_raw_led(self, code: int) -> bool: ...
    def read_accel_and_tilt(self) -> KinectAccelTilt | None: ...
    def close(self) -> None: ...


class _WinUsb1473Transport:
    """Direct zero-driver-change Windows WinUSB transport to Kinect 1473 / K4W `MI_00`."""

    backend_name = "winusb_1473"
    supports_native_yellow = False

    def __init__(self, device_index: int = 0) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WinUSB transport is Windows-only.")
        from ctypes import wintypes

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


def detect_modded_kinect_camera(device_index: int = 0) -> bool:
    """Return True if the attached Kinect camera (`045E:02AE`) exposes Kononect BULK (`bulk_3072_v3`) endpoints."""
    try:
        import usb.core

        devs = list(usb.core.find(find_all=True, idVendor=KINECT_VID, idProduct=KINECT_CAMERA_PID))
        if device_index >= len(devs):
            return False
        cfg = devs[device_index].get_active_configuration()
        for intf in cfg:
            for ep in intf:
                if ep.bEndpointAddress in (0x81, 0x82):
                    # bmAttributes & 3 == 2 -> USB Bulk (bulk_3072_v3); 1 -> Stock Isochronous
                    if (ep.bmAttributes & 0x03) == 2 and ep.wMaxPacketSize == 512:
                        return True
        return False
    except Exception:
        return False


class KinectLedController:
    """High-level Xbox 360 Kinect 1414 / 1473 front LED & accelerometer controller.

    Safely runs background flashing yellow (`LedMode.BLINK_YELLOW`) to indicate modified
    `bulk_3072_v3` firmware state, using native hardware yellow on Model 1414 and high-rate
    (`~360 Hz`) optical Red+Green PWM color mixing on Model 1473 / K4W.
    """

    def __init__(
        self,
        device_index: int = 0,
        *,
        transport: _LedTransport | None = None,
        red_green_ratio: int = 1,
    ) -> None:
        self.device_index = int(device_index)
        self._transport: _LedTransport | None = transport
        self._red_green_ratio = max(1, int(red_green_ratio))
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._mode: LedMode = LedMode.SOLID_GREEN
        self._restore_mode: LedMode | None = LedMode.SOLID_GREEN

    @property
    def backend_name(self) -> str:
        return self._transport.backend_name if self._transport is not None else "unavailable"

    @property
    def is_open(self) -> bool:
        return self._transport is not None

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

    def _run_pwm_yellow_window(self, duration_s: float) -> bool:
        """Optically mix Green (3) + Red (4) at ~360 Hz (>3x human flicker fusion) on Model 1473."""
        if self._transport is None:
            return False
        deadline = time.perf_counter() + max(0.01, float(duration_s))
        step = 0
        period = 1 + self._red_green_ratio
        while (not self._stop_evt.is_set()) and (time.perf_counter() < deadline):
            code = LED_1473_SOLID_GREEN if (step % period == 0) else LED_1473_SOLID_RED
            if not self._transport.send_raw_led(code):
                return False
            step += 1
        return True

    def _worker_loop(self, mode: LedMode, on_s: float, off_s: float) -> None:
        if self._transport is None:
            return
        if mode == LedMode.SOLID_YELLOW and (not self._transport.supports_native_yellow):
            while not self._stop_evt.is_set():
                if not self._run_pwm_yellow_window(0.25):
                    self._stop_evt.wait(0.25)
            return

        if mode == LedMode.BLINK_YELLOW:
            while not self._stop_evt.is_set():
                if self._transport.supports_native_yellow:
                    ok = self._transport.send_raw_led(LED_1414_YELLOW)
                    if not ok:
                        self._stop_evt.wait(0.25)
                        continue
                    if self._stop_evt.wait(on_s):
                        break
                    self._transport.send_raw_led(LED_1414_OFF)
                    if self._stop_evt.wait(off_s):
                        break
                else:
                    ok = self._run_pwm_yellow_window(on_s)
                    if self._stop_evt.is_set():
                        break
                    if not ok:
                        self._stop_evt.wait(0.25)
                        continue
                    self._transport.send_raw_led(LED_1473_OFF)
                    if self._stop_evt.wait(off_s):
                        break
            return

        if mode == LedMode.BLINK_RED_YELLOW and (not self._transport.supports_native_yellow):
            while not self._stop_evt.is_set():
                if not self._run_pwm_yellow_window(on_s):
                    self._stop_evt.wait(0.25)
                    continue
                if self._stop_evt.is_set():
                    break
                self._transport.send_raw_led(LED_1473_SOLID_RED)
                if self._stop_evt.wait(off_s):
                    break

    def start_mode(
        self,
        mode: LedMode = LedMode.BLINK_YELLOW,
        *,
        on_s: float = 0.45,
        off_s: float = 0.45,
        restore_on_stop: LedMode | None = LedMode.SOLID_GREEN,
    ) -> bool:
        """Apply an LED mode immediately (spawning a lightweight daemon thread if blinking/PWM is needed)."""
        self.stop(close_transport=False)
        if not self.open() or self._transport is None:
            return False
        self._mode = mode
        self._restore_mode = restore_on_stop
        self._stop_evt.clear()

        needs_thread = (
            mode == LedMode.BLINK_YELLOW
            or (mode == LedMode.SOLID_YELLOW and not self._transport.supports_native_yellow)
            or (mode == LedMode.BLINK_RED_YELLOW and not self._transport.supports_native_yellow)
        )
        if not needs_thread:
            return self._send_static_mode(mode)

        self._thread = threading.Thread(
            target=self._worker_loop,
            args=(mode, max(0.05, float(on_s)), max(0.05, float(off_s))),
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
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kononect Xbox 360 Kinect 1414/1473 Front LED & Accelerometer Controller")
    ap.add_argument(
        "--mode",
        choices=[m.value for m in LedMode],
        default=LedMode.BLINK_YELLOW.value,
        help="LED mode to activate (default: blink-yellow for modified-firmware indication).",
    )
    ap.add_argument("--auto-modded", action="store_true", help="Auto-detect modded bulk_3072_v3 camera -> blink-yellow, else solid green.")
    ap.add_argument("--duration", type=float, default=0.0, help="Seconds to run before restoring solid green (0 = run until Ctrl+C).")
    ap.add_argument("--on-s", type=float, default=0.45, help="Blink ON phase duration in seconds.")
    ap.add_argument("--off-s", type=float, default=0.45, help="Blink OFF phase duration in seconds.")
    ap.add_argument("--device-index", type=int, default=0, help="Kinect index (default: 0).")
    ap.add_argument("--accel", action="store_true", help="Also read and print live Kinect accelerometer & tilt.")
    args = ap.parse_args(argv)

    mode = LedMode(args.mode)
    if args.auto_modded:
        is_mod = detect_modded_kinect_camera(args.device_index)
        mode = LedMode.BLINK_YELLOW if is_mod else LedMode.SOLID_GREEN
        print(f"[*] Kinect camera modded bulk_3072_v3 detected: {is_mod} -> LED mode={mode.value}")

    ctrl = KinectLedController(device_index=args.device_index)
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

    if not ctrl.start_mode(mode, on_s=args.on_s, off_s=args.off_s, restore_on_stop=LedMode.SOLID_GREEN):
        print(f"[!] Failed to set LED mode {mode.value}.")
        ctrl.stop()
        return 1

    print(f"[+] Front LED active: {mode.value} (Press Ctrl+C to stop)")
    try:
        if args.duration > 0:
            time.sleep(args.duration)
        elif mode in (LedMode.BLINK_YELLOW, LedMode.SOLID_YELLOW, LedMode.BLINK_RED_YELLOW):
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.stop(close_transport=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
