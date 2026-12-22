"""Heterogeneous Camera Sources for Multikonnect v3.0:
  - `KinectNode`        : Xbox 360 Kinect 1414 / 1473 (`RGBD`, `DEPTH`, or `RGB`) with multi-device selection
  - `PS3EyeNode`        : Sony PlayStation 3 Eye (`OV534` + `OV7720`, `60-75 Hz` VGA / `125-187 Hz` QVGA)
                          supporting BOTH native WinUSB/libusb-1.0 (`OV534` bulk) AND OpenCV DirectShow/CL-Eye/V4L2!
  - `UVCCameraNode`     : Any standard USB webcam / capture card (`RGB`)
  - `CallbackCameraNode`: Bring-your-own RGB-D / Depth / RGB stream (RealSense, Orbbec, Azure, video, tests)
"""

from __future__ import annotations

import ctypes
import platform
import threading
import time
from abc import ABC, abstractmethod
from ctypes import POINTER, c_int, c_ubyte, c_uint, c_uint8, c_uint16, c_void_p
from typing import Any, Callable

import cv2
import numpy as np

from bench_stream import (
    LIBUSB_TRANSFER_COMPLETED,
    TRANSFER_CB,
    LibusbDeviceDescriptor,
    LibusbTransfer,
    Timeval,
    _setup_libusb_core_sigs,
    detect_kinect_aux_without_camera,
    list_kinect_devices,
)
from ..camera import HardwareProfile, KinectCamera, RangeMode
from .types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation

PS3_EYE_VID = 0x1415
PS3_EYE_PID = 0x2000
LIBUSB_TRANSFER_TYPE_BULK = 2


class CameraNode(ABC):
    """Unified interface for any RGB-D, Depth-Only, or RGB-Only camera in a Multikonnect rig."""

    def __init__(
        self,
        cam_id: str,
        modality: CameraModality,
        intrinsics: CameraIntrinsics,
        extrinsics: CameraExtrinsics | None = None,
        label: str = "",
    ) -> None:
        self.cam_id = str(cam_id)
        self.modality = CameraModality(modality)
        self.intrinsics = intrinsics
        self.extrinsics = extrinsics if extrinsics is not None else CameraExtrinsics.identity_kononect_world()
        self.label = label or cam_id

    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    @abstractmethod
    def get_latest(self) -> CameraObservation | None:
        ...

    def __enter__(self) -> "CameraNode":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()


class KinectNode(CameraNode):
    """Xbox 360 Kinect Model 1414 or 1473 camera node (`RGBD`, `DEPTH`, or `RGB`).

    By default `unmirror_rgb=True` un-mirrors the Kinect hardware Bayer stream (`MT9M114`/`MT9M112`)
    and uses raw unmirrored depth (`flip_depth_x=False`) so Kinect coordinates share exact proper
    right-handed `SO(3)` physical chirality (`det(R) = +1`) with unmirrored secondary cameras
    (PlayStation 3 Eye, UVC webcams, RealSense) and Amethyst Kinect SDK 1.8 Skeleton Space!
    """

    def __init__(
        self,
        cam_id: str = "kinect0",
        device_index: int = 0,
        bus: int | None = None,
        address: int | None = None,
        serial: str | None = None,
        modality: CameraModality | str = CameraModality.RGBD,
        profile: str | HardwareProfile = "extreme",
        range_mode: RangeMode = "near",
        dynamic_roi: bool = False,
        unmirror_rgb: bool = True,
        intrinsics: CameraIntrinsics | None = None,
        extrinsics: CameraExtrinsics | None = None,
    ) -> None:
        mod = CameraModality(modality)
        intr = intrinsics if intrinsics is not None else (
            CameraIntrinsics.kinect_depth_vga() if mod == CameraModality.DEPTH else CameraIntrinsics.kinect_rgb_vga()
        )
        super().__init__(cam_id=cam_id, modality=mod, intrinsics=intr, extrinsics=extrinsics, label=f"Kinect({cam_id})")
        self.depth_intrinsics = CameraIntrinsics.kinect_depth_vga()
        self.unmirror_rgb = bool(unmirror_rgb)
        # Raw MT9M001 depth (flip_depth_x=False) is natively unmirrored; flip_depth_x=True only matches mirrored RGB!
        self.flip_depth_x = not self.unmirror_rgb
        self.camera = KinectCamera(
            profile=profile,
            range_mode=range_mode,
            dynamic_roi=dynamic_roi,
            flip_depth_x=self.flip_depth_x,
            device_index=device_index,
            bus=bus,
            address=address,
            serial=serial,
            stream_rgb=(mod in (CameraModality.RGBD, CameraModality.RGB)),
            stream_depth=(mod in (CameraModality.RGBD, CameraModality.DEPTH)),
        )

    def start(self) -> None:
        self.camera.start()

    def stop(self) -> None:
        self.camera.stop()

    @property
    def kinect_model(self) -> str:
        return self.camera.kinect_model

    @property
    def transport(self) -> str:
        return self.camera.transport

    @property
    def stock_mode(self) -> bool:
        return self.camera.stock_mode

    @property
    def last_error(self):
        return self.camera.last_error

    def set_range_mode(self, mode: RangeMode) -> None:
        self.camera.set_range_mode(mode)

    def set_depth_roi_height(self, dep_h: int) -> None:
        self.camera.set_depth_roi_height(dep_h)

    def get_latest(self) -> CameraObservation | None:
        pkt = self.camera.get_latest()
        if self.modality == CameraModality.RGBD:
            if pkt.rgb_bgr is None and pkt.depth_m is None:
                return None
            fps = max(pkt.rgb_fps, pkt.depth_fps, 30.0)
            ts = pkt.rgb_ts if pkt.rgb_bgr is not None else pkt.depth_ts
            seq = pkt.rgb_seq if pkt.rgb_bgr is not None else pkt.depth_seq
        elif self.modality == CameraModality.DEPTH:
            if pkt.depth_m is None:
                return None
            fps = max(pkt.depth_fps, 30.0)
            ts = pkt.depth_ts
            seq = pkt.depth_seq
        else:
            if pkt.rgb_bgr is None:
                return None
            fps = max(pkt.rgb_fps, 30.0)
            ts = pkt.rgb_ts
            seq = pkt.rgb_seq
        rgb_out = None
        if self.modality != CameraModality.DEPTH and pkt.rgb_bgr is not None:
            rgb_out = cv2.flip(pkt.rgb_bgr, 1) if self.unmirror_rgb else pkt.rgb_bgr
        return CameraObservation(
            cam_id=self.cam_id,
            modality=self.modality,
            timestamp=ts - (0.5 / fps),
            intrinsics=self.intrinsics,
            extrinsics=self.extrinsics,
            rgb_bgr=rgb_out,
            depth_m=pkt.depth_m if self.modality != CameraModality.RGB else None,
            depth_intrinsics=self.depth_intrinsics,
            dcol=pkt.dcol,
            flip_depth_x=self.flip_depth_x,
            fps=fps,
            seq=seq,
            exposure_s=0.5 / fps,
            depth_is_kinect_ir=(self.modality == CameraModality.RGBD),
        )


# ---------------------------------------------------------------------------
# Native Sony PlayStation 3 Eye (OV534 USB Bridge + OV7720 CMOS) Support
# ---------------------------------------------------------------------------

# Exact OV534 USB Bridge + OV7720 CMOS RAW8 Bayer initialization tables (60-75 Hz VGA / 125-187 Hz QVGA)
_OV534_REG_ADDR = 0xF1
_OV534_REG_SUBADDR = 0xF2
_OV534_REG_WRITE = 0xF3
_OV534_REG_READ = 0xF4
_OV534_REG_OP = 0xF5
_OV534_REG_STATUS = 0xF6
_OV534_OP_WRITE_3 = 0x37
_OV534_OP_WRITE_2 = 0x33
_OV534_OP_READ_2 = 0xF9

_OV534_INIT_REGS: tuple[tuple[int, int], ...] = (
    (0xE7, 0x3A),
    (0xF1, 0x42),
    (0x92, 0x01), (0x93, 0x18), (0x94, 0x10), (0x95, 0x10),
    (0xE2, 0x00), (0xE7, 0x3E),
    (0x96, 0x00), (0x97, 0x20), (0x97, 0x20), (0x97, 0x20),
    (0x97, 0x0A), (0x97, 0x3F), (0x97, 0x4A), (0x97, 0x20),
    (0x97, 0x15), (0x97, 0x0B),
    (0x8E, 0x40), (0x1F, 0x81), (0xC0, 0x50), (0xC1, 0x3C),
    (0xC2, 0x01), (0xC3, 0x01), (0x50, 0x89), (0x88, 0x08),
    (0x8D, 0x00), (0x8E, 0x00),
    (0x1C, 0x00),
    (0x1D, 0x00), (0x1D, 0x02), (0x1D, 0x00),
    (0x1D, 0x01), (0x1D, 0x2C), (0x1D, 0x00),
    (0x1C, 0x0A), (0x1D, 0x08), (0x1D, 0x0E),
    (0x34, 0x05), (0xE3, 0x04), (0x89, 0x00), (0x76, 0x00),
    (0xE7, 0x2E), (0x31, 0xF9), (0x25, 0x42), (0x21, 0xF0),
    (0xE5, 0x04),
)

_OV7720_BASE_REGS: tuple[tuple[int, int], ...] = (
    (0x12, 0x80),  # COM7 reset
    (0x3D, 0x00),
    (0x12, 0x01),  # Processed Bayer RAW 8-bit (GRBG, half USB bandwidth of YUYV!)
    (0x11, 0x01), (0x14, 0x40), (0x15, 0x00),
    (0x63, 0xAA), (0x64, 0x87), (0x66, 0x00), (0x67, 0x02),
    (0x17, 0x26), (0x18, 0xA0), (0x19, 0x07), (0x1A, 0xF0),
    (0x29, 0xA0), (0x2A, 0x00), (0x2C, 0xF0),
    (0x20, 0x10), (0x4E, 0x0F), (0x3E, 0xF3), (0x0D, 0x41),
    (0x32, 0x00), (0x13, 0xF0),
    (0x22, 0x7F), (0x23, 0x03), (0x24, 0x40), (0x25, 0x30), (0x26, 0xA1),
    (0x2A, 0x00), (0x2B, 0x00),
    (0x13, 0xF7), (0x0C, 0xC0),
    (0x11, 0x00), (0x0D, 0x41), (0x8E, 0x00),
)

_OV534_BRIDGE_VGA: tuple[tuple[int, int], ...] = (
    (0x1C, 0x00), (0x1D, 0x00), (0x1D, 0x02), (0x1D, 0x00),
    (0x1D, 0x01), (0x1D, 0x2C), (0x1D, 0x00),
    (0xC0, 0x50), (0xC1, 0x3C),
)
_OV7720_SENSOR_VGA: tuple[tuple[int, int], ...] = (
    (0x12, 0x01), (0x17, 0x26), (0x18, 0xA0), (0x19, 0x07),
    (0x1A, 0xF0), (0x29, 0xA0), (0x2C, 0xF0), (0x65, 0x20),
)
_OV534_BRIDGE_QVGA: tuple[tuple[int, int], ...] = (
    (0x1C, 0x00), (0x1D, 0x00), (0x1D, 0x02), (0x1D, 0x00),
    (0x1D, 0x00), (0x1D, 0x4B), (0x1D, 0x00),
    (0xC0, 0x28), (0xC1, 0x1E),
)
_OV7720_SENSOR_QVGA: tuple[tuple[int, int], ...] = (
    (0x12, 0x41), (0x17, 0x3F), (0x18, 0x50), (0x19, 0x03),
    (0x1A, 0x78), (0x29, 0x50), (0x2C, 0x78), (0x65, 0x2F),
)

# Exact OV7720 + OV534 (CLKRC 0x11, COM4 0x0D, OV534 0xE5) timing table
_PS3_EYE_FPS_TABLES: dict[tuple[int, int, int], tuple[int, int, int]] = {
    (640, 480, 15): (0x09, 0x81, 0x02),
    (640, 480, 30): (0x04, 0x81, 0x02),
    (640, 480, 40): (0x02, 0xC1, 0x04),
    (640, 480, 50): (0x01, 0x41, 0x02),
    (640, 480, 60): (0x00, 0x41, 0x04),
    (640, 480, 75): (0x01, 0x81, 0x02),
    (320, 240, 60): (0x04, 0xC1, 0x04),
    (320, 240, 75): (0x04, 0x81, 0x02),
    (320, 240, 100): (0x02, 0xC1, 0x04),
    (320, 240, 125): (0x01, 0x41, 0x02),
    (320, 240, 150): (0x00, 0x41, 0x04),
    (320, 240, 187): (0x01, 0x81, 0x02),
}


def list_ps3_eye_devices() -> list[dict[str, int | str]]:
    """Enumerate all connected Sony PlayStation 3 Eye USB cameras (`1415:2000`) via libusb-1.0."""
    try:
        import libusb_package
    except ImportError:
        return []
    dll_path = str(libusb_package.get_library_path())
    lib = ctypes.CDLL(dll_path)
    _setup_libusb_core_sigs(lib)
    ctx = c_void_p()
    if lib.libusb_init(ctypes.byref(ctx)) != 0:
        return []
    out: list[dict[str, int | str]] = []
    dev_list = POINTER(c_void_p)()
    try:
        cnt = lib.libusb_get_device_list(ctx, ctypes.byref(dev_list))
        for i in range(max(cnt, 0)):
            d = dev_list[i]
            if not d:
                continue
            desc = LibusbDeviceDescriptor()
            if lib.libusb_get_device_descriptor(d, ctypes.byref(desc)) != 0:
                continue
            if desc.idVendor != PS3_EYE_VID or desc.idProduct != PS3_EYE_PID:
                continue
            out.append(
                {
                    "vid": int(desc.idVendor),
                    "pid": int(desc.idProduct),
                    "bus": int(lib.libusb_get_bus_number(d)),
                    "address": int(lib.libusb_get_device_address(d)),
                    "name": "Sony PlayStation 3 Eye (OV534/OV7720)",
                }
            )
    finally:
        if dev_list:
            lib.libusb_free_device_list(dev_list, 1)
        lib.libusb_exit(ctx)
    out.sort(key=lambda item: (int(item["bus"]), int(item["address"])))
    for idx, item in enumerate(out):
        item["device_index"] = idx
    return out


class _OV534LibusbDriver:
    """Zero-driver libusb-1.0 / WinUSB bulk capture engine for Sony PlayStation 3 Eye (OV534 + OV7720)."""

    def __init__(
        self,
        device_index: int = 0,
        bus: int | None = None,
        address: int | None = None,
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        auto_exposure: bool = False,
        exposure: int = 40,
        gain: int = 20,
        auto_wb: bool = True,
    ) -> None:
        import libusb_package

        self.width = 320 if width <= 320 else 640
        self.height = 240 if height <= 240 else 480
        self.fps = self._nearest_fps(self.width, self.height, fps)
        self.auto_exposure = bool(auto_exposure)
        self.exposure = max(0, min(255, int(exposure)))
        self.gain = max(0, min(63, int(gain)))
        self.auto_wb = bool(auto_wb)

        self.lib = ctypes.CDLL(str(libusb_package.get_library_path()))
        _setup_libusb_core_sigs(self.lib)
        self.lib.libusb_clear_halt.argtypes = [c_void_p, c_ubyte]
        self.lib.libusb_clear_halt.restype = c_int
        self.ctx = c_void_p()
        if self.lib.libusb_init(ctypes.byref(self.ctx)) != 0:
            raise RuntimeError("libusb_init failed for PS3 Eye")
        self.handle = self._open(device_index, bus, address)
        if not self.handle:
            self.lib.libusb_exit(self.ctx)
            self.ctx = None
            raise RuntimeError(f"PS3 Eye (1415:2000) not accessible via libusb/WinUSB (index={device_index})")
        rc = self.lib.libusb_claim_interface(self.handle, 0)
        if rc != 0:
            self.lib.libusb_close(self.handle)
            self.handle = None
            self.lib.libusb_exit(self.ctx)
            self.ctx = None
            raise RuntimeError(f"PS3 Eye libusb_claim_interface(0) failed ({rc}) — use Zadig WinUSB or UVC backend")
        self.sensor_id: int = 0

    @staticmethod
    def _nearest_fps(w: int, h: int, fps: int) -> int:
        cands = [f for (cw, ch, f) in _PS3_EYE_FPS_TABLES if cw == w and ch == h]
        return min(cands, key=lambda f: abs(f - fps))

    def _open(self, device_index: int, bus: int | None, address: int | None) -> c_void_p | None:
        dev_list = POINTER(c_void_p)()
        cnt = self.lib.libusb_get_device_list(self.ctx, ctypes.byref(dev_list))
        cands: list[tuple[int, int, c_void_p]] = []
        try:
            for i in range(max(cnt, 0)):
                d = dev_list[i]
                if not d:
                    continue
                desc = LibusbDeviceDescriptor()
                if self.lib.libusb_get_device_descriptor(d, ctypes.byref(desc)) != 0:
                    continue
                if desc.idVendor != PS3_EYE_VID or desc.idProduct != PS3_EYE_PID:
                    continue
                cands.append((int(self.lib.libusb_get_bus_number(d)), int(self.lib.libusb_get_device_address(d)), d))
            cands.sort(key=lambda x: (x[0], x[1]))
            for idx, (b, a, d) in enumerate(cands):
                if bus is not None and b != bus:
                    continue
                if address is not None and a != address:
                    continue
                if bus is None and address is None and idx != device_index:
                    continue
                h = c_void_p()
                if self.lib.libusb_open(d, ctypes.byref(h)) == 0 and h:
                    return h
            return None
        finally:
            if dev_list:
                self.lib.libusb_free_device_list(dev_list, 1)

    def reg_w(self, reg: int, val: int) -> None:
        buf = (c_ubyte * 1)(val & 0xFF)
        # bmRequestType = 0x40 (OUT | VENDOR | DEVICE), bRequest = 0x01
        rc = self.lib.libusb_control_transfer(self.handle, 0x40, 0x01, 0, reg & 0xFFFF, buf, 1, 500)
        if rc < 0:
            raise IOError(f"OV534 reg_w(0x{reg:02x}, 0x{val:02x}) failed: {rc}")

    def reg_r(self, reg: int) -> int:
        buf = (c_ubyte * 1)()
        # bmRequestType = 0xC0 (IN | VENDOR | DEVICE), bRequest = 0x01
        rc = self.lib.libusb_control_transfer(self.handle, 0xC0, 0x01, 0, reg & 0xFFFF, buf, 1, 500)
        if rc < 0:
            raise IOError(f"OV534 reg_r(0x{reg:02x}) failed: {rc}")
        return int(buf[0])

    def _sccb_check(self) -> bool:
        for _ in range(5):
            st = self.reg_r(_OV534_REG_STATUS)
            if st == 0x00:
                return True
            if st == 0x04:
                return False
            time.sleep(0.001)
        return False

    def sccb_w(self, reg: int, val: int) -> None:
        self.reg_w(_OV534_REG_SUBADDR, reg & 0xFF)
        self.reg_w(_OV534_REG_WRITE, val & 0xFF)
        self.reg_w(_OV534_REG_OP, _OV534_OP_WRITE_3)
        self._sccb_check()

    def sccb_r(self, reg: int) -> int:
        self.reg_w(_OV534_REG_SUBADDR, reg & 0xFF)
        self.reg_w(_OV534_REG_OP, _OV534_OP_WRITE_2)
        self._sccb_check()
        self.reg_w(_OV534_REG_OP, _OV534_OP_READ_2)
        self._sccb_check()
        return self.reg_r(_OV534_REG_READ)

    def set_led(self, on: bool) -> None:
        d21 = self.reg_r(0x21) | 0x80
        self.reg_w(0x21, d21)
        d23 = self.reg_r(0x23)
        self.reg_w(0x23, (d23 | 0x80) if on else (d23 & ~0x80))
        if not on:
            self.reg_w(0x21, self.reg_r(0x21) & ~0x80)

    def configure_and_start_stream(self) -> None:
        # 1. Reset OV534 bridge & OV7720 CMOS
        self.reg_w(0xE7, 0x3A)
        self.reg_w(0xE0, 0x08)
        time.sleep(0.10)
        self.reg_w(_OV534_REG_ADDR, 0x42)
        self.sccb_w(0x12, 0x80)
        time.sleep(0.015)

        # Probe OV772x sensor ID (double read per OV534 quirk -> 0x7721)
        self.sccb_r(0x0A)
        pid = self.sccb_r(0x0A)
        self.sccb_r(0x0B)
        ver = self.sccb_r(0x0B)
        self.sensor_id = (pid << 8) | ver

        # 2. Initialize OV534 bridge & OV7720 RAW8 Bayer pipeline
        for r, v in _OV534_INIT_REGS:
            self.reg_w(r, v)
        self.set_led(True)
        for r, v in _OV7720_BASE_REGS:
            self.sccb_w(r, v)
            if r == 0x12 and v == 0x80:
                time.sleep(0.015)
        self.reg_w(0xE0, 0x09)
        self.set_led(False)

        # 3. Apply VGA (640x480) or QVGA (320x240) geometry + exact FPS PLL divider
        if self.width == 320:
            for r, v in _OV534_BRIDGE_QVGA:
                self.reg_w(r, v)
            for r, v in _OV7720_SENSOR_QVGA:
                self.sccb_w(r, v)
        else:
            for r, v in _OV534_BRIDGE_VGA:
                self.reg_w(r, v)
            for r, v in _OV7720_SENSOR_VGA:
                self.sccb_w(r, v)

        r11, r0d, re5 = _PS3_EYE_FPS_TABLES[(self.width, self.height, self.fps)]
        self.sccb_w(0x11, r11)
        self.sccb_w(0x0D, r0d)
        self.reg_w(0xE5, re5)

        # 4. Exposure / Gain / AWB controls
        if self.auto_exposure:
            self.sccb_w(0x13, 0xF7 if self.auto_wb else 0xF5)
            self.sccb_w(0x64, self.sccb_r(0x64) | 0x03)
        else:
            self.sccb_w(0x13, 0xF2 if self.auto_wb else 0xF0)
            self.sccb_w(0x64, self.sccb_r(0x64) & ~0x03)
            # Gain encoding per OV7720 datasheet
            g = self.gain & 0x3F
            val_g = (g & 0x0F) | (0x10 if (g & 0x10) else 0) | (0x20 if (g & 0x20) else 0)
            self.sccb_w(0x00, val_g)
            self.sccb_w(0x08, (self.exposure >> 7) & 0xFF)
            self.sccb_w(0x10, (self.exposure << 1) & 0xFF)

        # 5. Clear halt on Bulk EP 0x81, turn LED ON, and start OV534 bulk stream!
        self.lib.libusb_clear_halt(self.handle, 0x81)
        self.set_led(True)
        self.reg_w(0xE0, 0x00)

    def stop_stream(self) -> None:
        if self.handle:
            try:
                self.reg_w(0xE0, 0x09)
                self.set_led(False)
            except Exception:
                pass
            self.lib.libusb_release_interface(self.handle, 0)
            self.lib.libusb_close(self.handle)
            self.handle = None
        if self.ctx:
            self.lib.libusb_exit(self.ctx)
            self.ctx = None


class PS3EyeNode(CameraNode):
    """High-speed Sony PlayStation 3 Eye (`RGB_ONLY`, 60-75 Hz VGA / 125-187 Hz QVGA).

    Automatically selects between:
      - `backend="libusb"`: Direct WinUSB / libusb-1.0 OV534 bulk driver (supports multiple PS3 Eyes simultaneously
        with hardware manual exposure/gain lock and 75 Hz VGA / 187 Hz QVGA, zero proprietary drivers!)
      - `backend="uvc"` / `"dshow"` / `"v4l2"`: Standard OpenCV capture (works with CL-Eye Driver,
        PS3Eye DirectShow filter, or Linux kernel `gspca_ov534`).
      - `backend="auto"`: Tries native `libusb` first when a WinUSB-bound `1415:2000` is present, else falls back to OpenCV.
    """

    def __init__(
        self,
        cam_id: str = "ps3eye0",
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        wide_fov: bool = True,
        backend: str = "auto",
        bus: int | None = None,
        address: int | None = None,
        auto_exposure: bool = False,
        exposure: int = 40,
        gain: int = 20,
        intrinsics: CameraIntrinsics | None = None,
        extrinsics: CameraExtrinsics | None = None,
    ) -> None:
        w = 320 if width <= 320 else 640
        h = 240 if height <= 240 else 480
        intr = intrinsics if intrinsics is not None else (
            CameraIntrinsics.ps3_eye_qvga(wide_fov) if w == 320 else CameraIntrinsics.ps3_eye_vga(wide_fov)
        )
        super().__init__(cam_id=cam_id, modality=CameraModality.RGB, intrinsics=intr, extrinsics=extrinsics, label=f"PS3Eye({cam_id})")
        self.device_index = int(device_index)
        self.width = w
        self.height = h
        self.fps = int(fps)
        self.backend = backend.lower()
        self.bus = bus
        self.address = address
        self.auto_exposure = bool(auto_exposure)
        self.exposure = int(exposure)
        self.gain = int(gain)
        self.active_backend: str = "stopped"

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._ov534: _OV534LibusbDriver | None = None
        self._latest: CameraObservation | None = None
        self._seq = 0
        self._ts_win: list[float] = []

    def start(self) -> None:
        self._stop_evt.clear()
        if self.backend in ("auto", "libusb"):
            try:
                drv = _OV534LibusbDriver(
                    device_index=self.device_index,
                    bus=self.bus,
                    address=self.address,
                    width=self.width,
                    height=self.height,
                    fps=self.fps,
                    auto_exposure=self.auto_exposure,
                    exposure=self.exposure,
                    gain=self.gain,
                )
                drv.configure_and_start_stream()
                self._ov534 = drv
                self.active_backend = "libusb-ov534"
                self._thread = threading.Thread(target=self._libusb_loop, name=f"PS3EyeUSB-{self.cam_id}", daemon=True)
                self._thread.start()
                return
            except Exception:
                if self.backend == "libusb":
                    raise

        # Fallback / explicit OpenCV DirectShow / V4L2 / UVC path
        api = cv2.CAP_DSHOW if (platform.system() == "Windows" and self.backend in ("auto", "dshow", "uvc")) else (
            cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
        )
        cap = cv2.VideoCapture(self.device_index, api)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open PS3 Eye / camera index {self.device_index} via OpenCV ({self.backend})")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.auto_exposure:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, -6)
        self._cap = cap
        self.active_backend = "opencv-uvc"
        self._thread = threading.Thread(target=self._opencv_loop, name=f"PS3EyeCV-{self.cam_id}", daemon=True)
        self._thread.start()

    def _publish_frame(self, bgr: np.ndarray, now: float) -> None:
        self._ts_win.append(now)
        if len(self._ts_win) > 30:
            del self._ts_win[:-30]
        fps = (
            (len(self._ts_win) - 1) / (self._ts_win[-1] - self._ts_win[0])
            if len(self._ts_win) >= 2 and self._ts_win[-1] > self._ts_win[0]
            else float(self.fps)
        )
        self._seq += 1
        obs = CameraObservation(
            cam_id=self.cam_id,
            modality=CameraModality.RGB,
            timestamp=now - (0.5 / max(fps, 30.0)),
            intrinsics=self.intrinsics,
            extrinsics=self.extrinsics,
            rgb_bgr=bgr,
            depth_m=None,
            fps=fps,
            seq=self._seq,
            exposure_s=0.5 / max(fps, 30.0),
        )
        with self._lock:
            self._latest = obs

    def _opencv_loop(self) -> None:
        assert self._cap is not None
        while not self._stop_evt.is_set():
            ok, frame = self._cap.read()
            now = time.perf_counter()
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            self._publish_frame(frame, now)

    def _libusb_loop(self) -> None:
        """Async libusb-1.0 Bulk EP 0x81 frame reassembler for OV534 UVC-framed RAW8 Bayer (GRBG) packets."""
        assert self._ov534 is not None
        drv = self._ov534
        frame_bytes = self.width * self.height  # RAW8 Bayer: 307,200 B (VGA) or 76,800 B (QVGA)
        xfer_size = 65536
        num_xfers = 6
        cur = bytearray()
        in_frame = False
        last_pts = 0
        last_fid = -1
        active = [0]
        stopping = [False]

        def on_xfer(xp) -> None:
            nonlocal in_frame, last_pts, last_fid
            x = xp.contents
            now = time.perf_counter()
            raw = None
            if x.status == LIBUSB_TRANSFER_COMPLETED and x.actual_length > 0:
                raw = ctypes.string_at(ctypes.addressof(x.buffer.contents), x.actual_length)
            if not stopping[0]:
                if drv.lib.libusb_submit_transfer(xp) != 0:
                    active[0] -= 1
            else:
                active[0] -= 1
            if raw is None or len(raw) < 12:
                return
            # OV534 emits 2048 B UVC-framed payload chunks (header len == 12, PTS bit 0x04, EOF bit 0x02, FID bit 0x01)
            off = 0
            n = len(raw)
            mv = memoryview(raw)
            while off < n:
                chunk_len = min(2048, n - off)
                if chunk_len < 12 or raw[off] != 12:
                    in_frame = False
                    cur.clear()
                    off += chunk_len
                    continue
                flags = raw[off + 1]
                if (flags & 0x40) or not (flags & 0x04):  # UVC_STREAM_ERR or missing PTS
                    in_frame = False
                    cur.clear()
                    off += chunk_len
                    continue
                pts = raw[off + 2] | (raw[off + 3] << 8) | (raw[off + 4] << 16) | (raw[off + 5] << 24)
                fid = flags & 0x01
                payload = mv[off + 12 : off + chunk_len]
                if pts != last_pts or fid != last_fid:
                    last_pts = pts
                    last_fid = fid
                    cur.clear()
                    cur.extend(payload)
                    in_frame = True
                elif flags & 0x02:  # UVC_STREAM_EOF
                    last_pts = 0
                    if in_frame and (len(cur) + len(payload) == frame_bytes):
                        cur.extend(payload)
                        bayer = np.frombuffer(bytes(cur), dtype=np.uint8).reshape(self.height, self.width)
                        bgr = cv2.cvtColor(bayer, cv2.COLOR_BAYER_GR2RGB)
                        self._publish_frame(bgr, now)
                    in_frame = False
                    cur.clear()
                elif in_frame:
                    if len(cur) + len(payload) <= frame_bytes:
                        cur.extend(payload)
                    else:
                        in_frame = False
                        cur.clear()
                off += chunk_len

        cb_ref = TRANSFER_CB(on_xfer)
        xfers, bufs = [], []
        for _ in range(num_xfers):
            buf = (c_ubyte * xfer_size)()
            bufs.append(buf)
            xp = drv.lib.libusb_alloc_transfer(0)
            x = xp.contents
            x.dev_handle = drv.handle
            x.endpoint = 0x81
            x.type = LIBUSB_TRANSFER_TYPE_BULK
            x.timeout = 1000
            x.buffer = buf
            x.length = xfer_size
            x.num_iso_packets = 0
            x.callback = cb_ref
            if drv.lib.libusb_submit_transfer(xp) == 0:
                active[0] += 1
            xfers.append(xp)

        tv = Timeval(0, 10000)
        while not self._stop_evt.is_set():
            drv.lib.libusb_handle_events_timeout_completed(drv.ctx, ctypes.byref(tv), None)

        stopping[0] = True
        for xp in xfers:
            drv.lib.libusb_cancel_transfer(xp)
        t0 = time.perf_counter()
        while active[0] > 0 and time.perf_counter() - t0 < 1.0:
            drv.lib.libusb_handle_events_timeout_completed(drv.ctx, ctypes.byref(tv), None)
        for xp in xfers:
            drv.lib.libusb_free_transfer(xp)

    def get_latest(self) -> CameraObservation | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._ov534 is not None:
            self._ov534.stop_stream()
            self._ov534 = None
        self.active_backend = "stopped"


class UVCCameraNode(CameraNode):
    """Universal webcam / capture card / IP camera node (`RGB_ONLY`, ANY resolution, FPS, USB webcam, or RTSP/HTTP URL!).

    Automatically negotiates low-latency `MJPG` compression on USB webcams (unlocking full 30-60+ FPS instead of
    slow uncompressed YUY2), queries actual negotiated `(width, height)` to keep pinhole intrinsics pixel-exact,
    and falls back cleanly across DirectShow / Media Foundation (Windows), V4L2 (Linux), and AVFoundation (macOS).
    """

    def __init__(
        self,
        cam_id: str = "webcam0",
        device_index: int | str = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        hfov_deg: float = 68.0,
        fourcc: str = "MJPG",
        flip_x: bool = False,
        intrinsics: CameraIntrinsics | None = None,
        extrinsics: CameraExtrinsics | None = None,
    ) -> None:
        intr = intrinsics if intrinsics is not None else CameraIntrinsics.default_pinhole(width, height, hfov_deg=hfov_deg)
        super().__init__(cam_id=cam_id, modality=CameraModality.RGB, intrinsics=intr, extrinsics=extrinsics, label=f"Webcam({cam_id})")
        self.source: int | str = device_index
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.hfov_deg = float(hfov_deg)
        self.fourcc = str(fourcc)
        self.flip_x = bool(flip_x)
        self._explicit_intr = intrinsics is not None
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._latest: CameraObservation | None = None
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0
        self._fps_ema = float(fps)
        self._last_ts = 0.0
        self.active_backend = "none"

    def _open_capture(self) -> cv2.VideoCapture:
        if isinstance(self.source, str):
            cap = cv2.VideoCapture(self.source)
            if cap.isOpened():
                self.active_backend = "stream_url"
                return cap
            raise RuntimeError(f"Could not open network/file video stream '{self.source}'")

        idx = int(self.source)
        sys_name = platform.system()
        if sys_name == "Windows":
            apis = [(cv2.CAP_DSHOW, "dshow"), (cv2.CAP_MSMF, "msmf"), (cv2.CAP_ANY, "any")]
        elif sys_name == "Linux":
            apis = [(cv2.CAP_V4L2, "v4l2"), (cv2.CAP_ANY, "any")]
        elif sys_name == "Darwin":
            apis = [(cv2.CAP_AVFOUNDATION, "avfoundation"), (cv2.CAP_ANY, "any")]
        else:
            apis = [(cv2.CAP_ANY, "any")]

        for api_flag, name in apis:
            cap = cv2.VideoCapture(idx, api_flag)
            if cap.isOpened():
                if self.fourcc and len(self.fourcc) == 4:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    real_h, real_w = frame.shape[:2]
                    if real_w != self.width or real_h != self.height:
                        self.width, self.height = int(real_w), int(real_h)
                        if self._explicit_intr:
                            self.intrinsics = self.intrinsics.scaled(self.width, self.height)
                        else:
                            self.intrinsics = CameraIntrinsics.default_pinhole(self.width, self.height, hfov_deg=self.hfov_deg)
                    self.active_backend = f"uvc_{name}"
                    return cap
                cap.release()
        raise RuntimeError(f"Could not open webcam / UVC device index={idx} via any OpenCV backend")

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._cap = self._open_capture()
        self._thread = threading.Thread(target=self._run_loop, name=f"Webcam-{self.cam_id}", daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        assert self._cap is not None
        while not self._stop_evt.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            now = time.perf_counter()
            if self.flip_x:
                frame = cv2.flip(frame, 1)
            if self._last_ts > 0:
                dt = max(now - self._last_ts, 1e-4)
                inst_fps = min(240.0, 1.0 / dt)
                self._fps_ema = 0.85 * self._fps_ema + 0.15 * inst_fps
            self._last_ts = now
            self._seq += 1
            exp_s = 0.5 / max(self._fps_ema, 15.0)
            obs = CameraObservation(
                cam_id=self.cam_id,
                modality=CameraModality.RGB,
                timestamp=now - exp_s,
                intrinsics=self.intrinsics,
                extrinsics=self.extrinsics,
                rgb_bgr=frame,
                fps=self._fps_ema,
                seq=self._seq,
                exposure_s=exp_s,
            )
            with self._lock:
                self._latest = obs

    def get_latest(self) -> CameraObservation | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.active_backend = "stopped"


def list_uvc_cameras(max_index: int = 6) -> list[dict[str, Any]]:
    """Probe connected standard USB webcams / laptop webcams / capture cards (indices `0..max_index-1`)."""
    found: list[dict[str, Any]] = []
    sys_name = platform.system()
    api = cv2.CAP_DSHOW if sys_name == "Windows" else (cv2.CAP_V4L2 if sys_name == "Linux" else cv2.CAP_ANY)
    prev_lvl = None
    try:
        prev_lvl = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        prev_lvl = None
    try:
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, api)
            try:
                if not cap.isOpened():
                    continue
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                h, w = frame.shape[:2]
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                found.append(
                    {
                        "device_index": idx,
                        "width": int(w),
                        "height": int(h),
                        "fps": round(fps, 1) if fps > 1.0 else 30.0,
                        "backend": "dshow" if sys_name == "Windows" else ("v4l2" if sys_name == "Linux" else "opencv"),
                        "spec": f"webcam:{idx}:{w}x{h}@{int(round(fps)) if fps > 1.0 else 30}",
                    }
                )
            finally:
                cap.release()
    finally:
        if prev_lvl is not None:
            try:
                cv2.utils.logging.setLogLevel(prev_lvl)
            except Exception:
                pass
    return found


class CallbackCameraNode(CameraNode):
    """Push/pull camera node for custom RGB-D / Depth / RGB hardware, video replay, or synthetic testing."""

    def __init__(
        self,
        cam_id: str,
        modality: CameraModality | str,
        intrinsics: CameraIntrinsics,
        extrinsics: CameraExtrinsics | None = None,
        provider: Callable[[], tuple[np.ndarray | None, np.ndarray | None, float] | None] | None = None,
        label: str = "",
    ) -> None:
        super().__init__(cam_id=cam_id, modality=CameraModality(modality), intrinsics=intrinsics, extrinsics=extrinsics, label=label)
        self._provider = provider
        self._latest: CameraObservation | None = None
        self._seq = 0

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def push(
        self,
        rgb_bgr: np.ndarray | None = None,
        depth_m: np.ndarray | None = None,
        timestamp: float | None = None,
        fps: float = 60.0,
        dcol: int = 0,
        depth_is_kinect_ir: bool = False,
    ) -> CameraObservation:
        self._seq += 1
        obs = CameraObservation(
            cam_id=self.cam_id,
            modality=self.modality,
            timestamp=time.perf_counter() if timestamp is None else float(timestamp),
            intrinsics=self.intrinsics,
            extrinsics=self.extrinsics,
            rgb_bgr=rgb_bgr if self.modality != CameraModality.DEPTH else None,
            depth_m=depth_m if self.modality != CameraModality.RGB else None,
            dcol=dcol,
            fps=fps,
            seq=self._seq,
            depth_is_kinect_ir=depth_is_kinect_ir,
        )
        self._latest = obs
        return obs

    def get_latest(self) -> CameraObservation | None:
        if self._provider is not None:
            res = self._provider()
            if res is not None:
                rgb, dep, ts = res
                return self.push(rgb_bgr=rgb, depth_m=dep, timestamp=ts)
        return self._latest


def discover_all_cameras(probe_webcams: bool = True) -> dict[str, Any]:
    """Discover all connected Xbox 360 Kinects (`1414`/`1473`), PlayStation 3 Eyes (`1415:2000`), & USB webcams."""
    kinects = list_kinect_devices()
    return {
        "kinects": kinects,
        "kinect_aux_no_power": detect_kinect_aux_without_camera() if not kinects else False,
        "ps3_eyes": list_ps3_eye_devices(),
        "webcams": list_uvc_cameras() if probe_webcams else [],
    }
