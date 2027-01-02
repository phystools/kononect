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
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from ctypes import POINTER, Structure, byref, c_int, c_long, c_ubyte, c_uint, c_uint8, c_uint16, c_uint32, c_ulong, c_ushort, c_void_p, c_wchar_p
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from bench_stream import (
    LIBUSB_TRANSFER_COMPLETED,
    TRANSFER_CB,
    LibusbDeviceDescriptor,
    LibusbTransfer,
    Timeval,
    _setup_libusb_core_sigs,
    claim_interface,
    detect_kinect_aux_without_camera,
    list_kinect_devices,
)
from ..camera import HardwareProfile, KinectCamera, RangeMode
from .device_clock import DeviceClock
from .types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation

PS3_EYE_VID = 0x1415
PS3_EYE_PID = 0x2000
LIBUSB_TRANSFER_TYPE_BULK = 2


class CameraNode(ABC):
    """Unified interface for any RGB-D, Depth-Only, or RGB-Only camera in a Multikonnect rig."""

    port: str = ""                                                # USB socket, see `usb_ports`
    placed: bool = True                                           # False until it is known where the camera stands
    on_picture: Callable[[], None] | None = None                  # called from the camera's thread after every new picture; must be quick

    def _tell(self) -> None:
        tell = self.on_picture
        if tell is not None:
            tell()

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

    @property
    def fw_multisync_supported(self) -> bool:
        return self.camera.fw_multisync_supported

    def get_fw_sync_status(self) -> dict[str, int] | None:
        return self.camera.get_fw_sync_status()

    def set_fw_sync_config(
        self,
        mode: int,
        cycle_mask: int = 0x03FF,
        win_start: int = 0,
        win_end: int = 0,
        phase_offset: int = 0,
        suppress_apc: bool = True,
    ) -> dict[str, int] | None:
        return self.camera.set_fw_sync_config(
            mode=mode,
            cycle_mask=cycle_mask,
            win_start=win_start,
            win_end=win_end,
            phase_offset=phase_offset,
            suppress_apc=suppress_apc,
        )

    def configure_fw_tdm_slot(
        self,
        slot_id: int,
        num_slots: int,
        cycle_uframes: int = 1024,
        guard_uframes: int = 32,
        phase_offset: int = 0,
    ) -> dict[str, int] | None:
        return self.camera.configure_fw_tdm_slot(
            slot_id=slot_id,
            num_slots=num_slots,
            cycle_uframes=cycle_uframes,
            guard_uframes=guard_uframes,
            phase_offset=phase_offset,
        )

    def update_fw_sync_phase_offset(self, phase_offset: int) -> dict[str, int] | None:
        return self.camera.update_fw_sync_phase_offset(phase_offset)

    def disable_fw_sync(self) -> bool:
        return self.camera.disable_fw_sync()

    def set_ir_laser(self, enabled: bool, *, fast_gate: bool = True) -> bool:
        return self.camera.set_ir_laser(enabled, fast_gate=fast_gate)

    def nudge_ir_phase_lines(self, delta_lines: int) -> bool:
        return self.camera.nudge_ir_phase_lines(delta_lines)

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
            ts = pkt.rgb_ts - pkt.rgb_age_s if pkt.rgb_bgr is not None else pkt.depth_ts - pkt.depth_age_s
            seq = pkt.rgb_seq if pkt.rgb_bgr is not None else pkt.depth_seq
        elif self.modality == CameraModality.DEPTH:
            if pkt.depth_m is None:
                return None
            fps = max(pkt.depth_fps, 30.0)
            ts = pkt.depth_ts - pkt.depth_age_s
            seq = pkt.depth_seq
        else:
            if pkt.rgb_bgr is None:
                return None
            fps = max(pkt.rgb_fps, 30.0)
            ts = pkt.rgb_ts - pkt.rgb_age_s
            seq = pkt.rgb_seq
        rgb_out = None
        if self.modality != CameraModality.DEPTH and pkt.rgb_bgr is not None:
            rgb_out = cv2.flip(pkt.rgb_bgr, 1) if self.unmirror_rgb else pkt.rgb_bgr
        return CameraObservation(
            cam_id=self.cam_id,
            modality=self.modality,
            timestamp=ts,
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
            depth_timestamp=pkt.depth_ts - pkt.depth_age_s if pkt.depth_m is not None and pkt.depth_ts > 0.0 else None,
            readout_s=pkt.rgb_readout_s,
            depth_readout_s=pkt.depth_readout_s,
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


def usb_ports() -> dict[str, str]:
    """USB socket of every Kinect and PS3 Eye, such as `{"kinect0": "5-2.1.2"}`, by the names that Studio gives them. Opens no device.

    Names count the cameras in the order of their USB addresses, and those change whenever something is plugged in. Sockets do not.
    """
    try:
        import libusb_package

        lib = ctypes.CDLL(str(libusb_package.get_library_path()))
        _setup_libusb_core_sigs(lib)
        lib.libusb_get_port_numbers.argtypes = [c_void_p, POINTER(c_ubyte), c_int]
        lib.libusb_get_port_numbers.restype = c_int
    except (ImportError, OSError, AttributeError):
        return {}
    ctx = c_void_p()
    if lib.libusb_init(ctypes.byref(ctx)) != 0:
        return {}
    found: list[tuple[str, int, int, str]] = []
    dev_list = POINTER(c_void_p)()
    try:
        for i in range(max(lib.libusb_get_device_list(ctx, ctypes.byref(dev_list)), 0)):
            desc = LibusbDeviceDescriptor()
            if not dev_list[i] or lib.libusb_get_device_descriptor(dev_list[i], ctypes.byref(desc)) != 0:
                continue
            kind = "ps3eye" if (desc.idVendor, desc.idProduct) == (PS3_EYE_VID, PS3_EYE_PID) else "kinect" if desc.idVendor == 0x045E and desc.idProduct in (0x02AE, 0x02BF) else ""
            if kind:
                hops = (c_ubyte * 8)()
                n = lib.libusb_get_port_numbers(dev_list[i], hops, 8)
                bus = int(lib.libusb_get_bus_number(dev_list[i]))
                found.append((kind, bus, int(lib.libusb_get_device_address(dev_list[i])), f"{bus}-{'.'.join(str(h) for h in hops[:n])}" if n > 0 else ""))
    finally:
        if dev_list:
            lib.libusb_free_device_list(dev_list, 1)
        lib.libusb_exit(ctx)
    found.sort()
    count: dict[str, int] = {}
    out: dict[str, str] = {}
    for kind, _, _, port in found:
        out[f"{kind}{count.setdefault(kind, 0)}"] = port
        count[kind] += 1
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
        rc = claim_interface(self.lib, self.handle)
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
        self._device_clock = DeviceClock()
        self._frame_began: float | None = None

    def start(self) -> None:
        self._stop_evt.clear()
        index = self.device_index
        has_native_ps3 = bool(self.bus is not None or self.address is not None or list_ps3_eye_devices())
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
            except Exception as exc:
                # CRITICAL: When a native WinUSB/libusb PS3 Eye (1415:2000) IS connected on Windows, NEVER silently
                # fall back to cv2.VideoCapture(device_index) — DirectShow index 0/1 is typically the built-in laptop
                # webcam or a deadlocking 'PS3 Eye Universal' filter! Surface the real WinUSB error immediately.
                if self.backend == "libusb" or (platform.system() == "Windows" and has_native_ps3):
                    raise RuntimeError(
                        f"PS3 Eye #{self.device_index} WinUSB/libusb open failed: {exc}. "
                        "Close other apps using the PS3 Eye or verify WinUSB driver in Zadig."
                    ) from exc

                if platform.system() == "Linux" and has_native_ps3:
                    video = self._linux_video_index()              # `device_index` counts PS3 Eyes, not the webcams of the system
                    if video is None:
                        raise RuntimeError(f"PS3 Eye #{self.device_index} could not be opened: {exc}") from exc
                    index = video

        # Fallback / explicit OpenCV DirectShow / V4L2 / UVC path (Linux gspca_ov534 or CL-Eye when no WinUSB device)
        api = cv2.CAP_DSHOW if (platform.system() == "Windows" and self.backend in ("auto", "dshow", "uvc")) else (
            cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
        )
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            cap = cv2.VideoCapture(index)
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

    def _linux_video_index(self) -> int | None:
        """Number N of the `/dev/videoN` that belongs to this PS3 Eye."""
        bus, address = self.bus, self.address
        if bus is None or address is None:
            eyes = list_ps3_eye_devices()
            if not 0 <= self.device_index < len(eyes):
                return None
            bus, address = int(eyes[self.device_index]["bus"]), int(eyes[self.device_index]["address"])
        for node in sorted(_V4L_ROOT.glob("video*")):
            usb = _linux_usb_of(int(node.name[5:]))
            if usb is not None and usb[2:] == (bus, address):
                return int(node.name[5:])
        return None

    def _publish_frame(self, bgr: np.ndarray, now: float) -> None:
        began, self._frame_began = self._frame_began, None
        self._ts_win.append(now)
        if len(self._ts_win) > 30:
            del self._ts_win[:-30]
        fps = (
            (len(self._ts_win) - 1) / (self._ts_win[-1] - self._ts_win[0])
            if len(self._ts_win) >= 2 and self._ts_win[-1] > self._ts_win[0]
            else float(self.fps)
        )
        self._seq += 1
        # The camera stamps the start of a picture with its own clock, without the delays and jitter of USB
        if began is not None and -0.005 < now - (began + 1.0 / max(fps, 30.0)) < 0.08:
            now = began + 1.0 / max(fps, 30.0)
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
            readout_s=0.94 / max(fps, 30.0),                       # 480 of 510 rows
        )
        with self._lock:
            self._latest = obs
        self._tell()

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
                    self._frame_began = self._device_clock.observe(pts, now)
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
            self._tell()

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


_BUILTIN_CAM_NAME_TOKENS: tuple[str, ...] = (
    "integrated webcam",
    "integrated camera",
    "integrated ir",
    "built-in",
    "builtin",
    "internal camera",
    "laptop camera",
    "hd user facing",
    "hp truevision",
    "hp wide vision",
    "hp hd camera",
    "surface camera",
    "facetime hd",
    "lenovo easycamera",
    "acer crystal eye",
    "asus webcam",
    "usb2.0 hd uvc webcam",
    "usb2.0 ir uvc webcam",
    "ir uvc webcam",
    "ir camera",
    "windows hello",
    "hello ir",
    "rgb/ir",
)

_VIRTUAL_CAM_NAME_TOKENS: tuple[str, ...] = (
    "obs virtual",
    "obs-camera",
    "obs camera",
    "screen-capture-recorder",
    "screen capture",
    "snap camera",
    "virtual camera",
    "virtual cam",
    "manycam",
    "xsplit",
    "nvidia broadcast",
    "droidcam",
    "iriun",
    "epoccam",
    "ivcam",
    "camo",
    "vcam",
    "ndi video",
    "unity video",
    "logi capture",
    "streamlabs",
    "splitcam",
)

_DUPLICATE_DIRECT_CAM_TOKENS: tuple[str, ...] = (
    "ps3 eye",
    "ps3eye",
    "cl-eye",
    "cleye",
    "playstation eye",
    "kinect",
    "xbox nui",
)


class _WinGUID(Structure):
    _fields_ = [
        ("Data1", c_ulong),
        ("Data2", c_ushort),
        ("Data3", c_ushort),
        ("Data4", c_ubyte * 8),
    ]


class _WinDEVPROPKEY(Structure):
    _fields_ = [("fmtid", _WinGUID), ("pid", c_ulong)]


class _WinVARIANT(Structure):
    _fields_ = [
        ("vt", c_ushort),
        ("wReserved1", c_ushort),
        ("wReserved2", c_ushort),
        ("wReserved3", c_ushort),
        ("val", c_void_p),
        ("pad", c_void_p),
    ]


def _make_win_guid(s: str) -> _WinGUID:
    g = _WinGUID()
    ctypes.memmove(byref(g), uuid.UUID(s).bytes_le, 16)
    return g


def _inspect_win_pnp_internal(device_path: str) -> dict[str, Any]:
    """Query Win32 CfgMgr32 `DEVPKEY_Device_InLocalMachineContainer` & `Capabilities` in `< 1 ms` (no PowerShell!)."""
    info: dict[str, Any] = {
        "instance_id": "",
        "in_local_machine": None,
        "removable": None,
        "parent_in_local_machine": None,
        "parent_removable": None,
    }
    if not device_path or platform.system() != "Windows":
        return info
    m = re.match(r"^[\\?]+([a-z0-9_]+#[^#]+#[^#{]+)", device_path, flags=re.IGNORECASE)
    if not m:
        return info
    inst_id = m.group(1).replace("#", "\\").upper()
    info["instance_id"] = inst_id
    try:
        cfg = ctypes.windll.cfgmgr32  # type: ignore[attr-defined]
        devinst = c_uint32(0)
        if cfg.CM_Locate_DevNodeW(byref(devinst), c_wchar_p(inst_id), 0) != 0:
            return info
        key_local = _WinDEVPROPKEY(_make_win_guid("8C7ED206-3F8A-4827-B3AB-AE9E1FAEFC6C"), 4)
        key_caps = _WinDEVPROPKEY(_make_win_guid("A45C254E-DF1C-4EFD-8020-67D146A850E0"), 17)

        def _query_one(di: c_uint32) -> tuple[bool | None, bool | None]:
            in_loc: bool | None = None
            rem: bool | None = None
            ptype = c_ulong(0)
            buf = (c_ubyte * 16)()
            bsz = c_ulong(16)
            if cfg.CM_Get_DevNode_PropertyW(di, byref(key_local), byref(ptype), buf, byref(bsz), 0) == 0:
                in_loc = bool(buf[0])
            cap_v = c_uint32(0)
            csz = c_ulong(4)
            if cfg.CM_Get_DevNode_PropertyW(di, byref(key_caps), byref(ptype), byref(cap_v), byref(csz), 0) == 0:
                rem = bool(cap_v.value & 0x04)  # CM_DEVCAP_REMOVABLE
            return in_loc, rem

        info["in_local_machine"], info["removable"] = _query_one(devinst)
        parent = c_uint32(0)
        if cfg.CM_Get_Parent(byref(parent), devinst, 0) == 0 and parent.value:
            info["parent_in_local_machine"], info["parent_removable"] = _query_one(parent)
    except Exception:
        pass
    return info


def _enumerate_dshow_video_devices_win() -> list[dict[str, Any]] | None:
    """Fast (`~15-20 ms`) pure-ctypes DirectShow enumerator returning exact `cv2.CAP_DSHOW` indices + PnP metadata."""
    if platform.system() != "Windows":
        return None
    try:
        ole32 = ctypes.windll.ole32  # type: ignore[attr-defined]
        oleaut32 = ctypes.windll.oleaut32  # type: ignore[attr-defined]
        hr_init = ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
        need_uninit = hr_init in (0, 1)

        def _vfn(obj_ptr: c_void_p, idx: int, restype: Any, *argtypes: Any) -> Any:
            vtbl = ctypes.cast(obj_ptr, POINTER(POINTER(c_void_p)))[0]
            return ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[idx])

        clsid_sys = _make_win_guid("62BE5D10-60EB-11d0-BD3B-00A0C911CE86")
        iid_cde = _make_win_guid("29840822-5B84-11D0-BD3B-00A0C911CE86")
        clsid_vid = _make_win_guid("860BB310-5D01-11d0-BD3B-00A0C911CE86")
        iid_pbag = _make_win_guid("55272A00-42CB-11CE-8135-00AA004BB851")

        dev_enum = c_void_p()
        hr = ole32.CoCreateInstance(byref(clsid_sys), None, 1, byref(iid_cde), byref(dev_enum))
        if hr != 0 or not dev_enum:
            if need_uninit:
                ole32.CoUninitialize()
            return None

        out: list[dict[str, Any]] = []
        enum_mon = c_void_p()
        try:
            fn_create = _vfn(dev_enum, 3, c_long, POINTER(_WinGUID), POINTER(c_void_p), c_uint32)
            hr = fn_create(dev_enum, byref(clsid_vid), byref(enum_mon), 0)
            if hr != 0 or not enum_mon:
                return []
            fn_next = _vfn(enum_mon, 3, c_long, c_ulong, POINTER(c_void_p), POINTER(c_ulong))
            idx = 0
            while True:
                mon = c_void_p()
                fetched = c_ulong(0)
                hr = fn_next(enum_mon, 1, byref(mon), byref(fetched))
                if hr != 0 or fetched.value == 0 or not mon:
                    break
                try:
                    pbag = c_void_p()
                    fn_bind = _vfn(mon, 9, c_long, c_void_p, c_void_p, POINTER(_WinGUID), POINTER(c_void_p))
                    name = ""
                    dpath = ""
                    if fn_bind(mon, None, None, byref(iid_pbag), byref(pbag)) == 0 and pbag:
                        try:
                            fn_read = _vfn(pbag, 3, c_long, c_wchar_p, POINTER(_WinVARIANT), c_void_p)
                            for key in ("FriendlyName", "DevicePath"):
                                v = _WinVARIANT()
                                oleaut32.VariantInit(byref(v))
                                if fn_read(pbag, key, byref(v), None) == 0 and v.vt == 8 and v.val:
                                    s = ctypes.wstring_at(v.val)
                                    if key == "FriendlyName":
                                        name = s
                                    else:
                                        dpath = s
                                oleaut32.VariantClear(byref(v))
                        finally:
                            _vfn(pbag, 2, c_ulong)(pbag)
                    pnp = _inspect_win_pnp_internal(dpath)
                    out.append(
                        {
                            "device_index": idx,
                            "name": name,
                            "device_path": dpath,
                            "pnp": pnp,
                        }
                    )
                finally:
                    _vfn(mon, 2, c_ulong)(mon)
                idx += 1
        finally:
            if enum_mon:
                _vfn(enum_mon, 2, c_ulong)(enum_mon)
            _vfn(dev_enum, 2, c_ulong)(dev_enum)
            if need_uninit:
                ole32.CoUninitialize()
        return out
    except Exception:
        return None


def classify_uvc_camera(
    friendly_name: str,
    device_path: str = "",
    pnp_info: dict[str, Any] | None = None,
    *,
    has_native_ps3_eye: bool = False,
) -> dict[str, Any]:
    """Classify a UVC / DirectShow camera as external vs built-in laptop, virtual, or duplicate hardware filter."""
    nm = str(friendly_name or "").strip().lower()
    dp = str(device_path or "").strip().lower()
    pnp = pnp_info or {}

    is_virtual = any(tok in nm for tok in _VIRTUAL_CAM_NAME_TOKENS)
    is_dup_native = any(tok in nm for tok in _DUPLICATE_DIRECT_CAM_TOKENS)
    if "vid_1415&pid_2000" in dp or "vid_045e&pid_02ae" in dp:
        is_dup_native = True
    # Software DirectShow source filters have an empty DevicePath (no physical USB/PCI PnP node!)
    if platform.system() == "Windows" and not dp and nm:
        if is_dup_native and has_native_ps3_eye:
            is_virtual = True
        elif not any(k in nm for k in ("usb", "uvc", "capture", "cam link", "elgato", "logitech", "razer", "brio", "c920", "c922")):
            is_virtual = True

    in_loc = pnp.get("in_local_machine")
    p_in_loc = pnp.get("parent_in_local_machine")
    p_rem = pnp.get("parent_removable")
    is_builtin = False
    reason = "external"

    if in_loc is True or p_in_loc is True:
        is_builtin = True
        reason = "builtin_local_machine_container"
    elif any(tok in nm for tok in _BUILTIN_CAM_NAME_TOKENS):
        is_builtin = True
        reason = "builtin_name_match"
    elif p_rem is False and in_loc is not False and dp.startswith("\\\\?\\usb#"):
        is_builtin = True
        reason = "builtin_non_removable_usb"
    elif is_dup_native and (has_native_ps3_eye or "kinect" in nm or "xbox nui" in nm):
        reason = "duplicate_native_driver"
    elif is_virtual:
        reason = "virtual_camera"

    return {
        "is_builtin": bool(is_builtin),
        "is_virtual": bool(is_virtual),
        "is_duplicate_native": bool(is_dup_native),
        "reason": reason,
    }


_V4L_ROOT = Path("/sys/class/video4linux")


def _linux_usb_of(idx: int) -> tuple[int, int, int, int] | None:
    """Vendor, product, bus and address of the USB device behind `/dev/video{idx}`."""
    usb = (_V4L_ROOT / f"video{idx}" / "device").resolve().parent
    try:
        vid, pid = (int((usb / f).read_text(), 16) for f in ("idVendor", "idProduct"))
        bus, address = (int((usb / f).read_text()) for f in ("busnum", "devnum"))
    except (OSError, ValueError):
        return None
    return vid, pid, bus, address


def _linux_v4l2_is_builtin(idx: int) -> tuple[bool, str]:
    """Inspect Linux `/sys/class/video4linux/video{idx}` to detect built-in laptop cameras."""
    sys_node = _V4L_ROOT / f"video{idx}"
    name = ""
    try:
        if (sys_node / "name").is_file():
            name = (sys_node / "name").read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        pass
    try:
        dev_real = (sys_node / "device").resolve()
        for cand in (dev_real / "removable", dev_real.parent / "removable"):
            if cand.is_file():
                val = cand.read_text(encoding="utf-8", errors="ignore").strip().lower()
                if val == "fixed":
                    return True, name
                if val == "removable":
                    return False, name
    except Exception:
        pass
    cls = classify_uvc_camera(name)
    return bool(cls["is_builtin"] or cls["is_virtual"]), name


def list_uvc_cameras(
    max_index: int | None = None,
    *,
    max_consecutive_misses: int = 4,
    hard_cap: int = 64,
    include_builtin: bool = False,
    include_virtual: bool = False,
    _filtered_out: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Probe connected external USB webcams / capture cards (scales dynamically to 64+ devices!).

    By default (`include_builtin=False`, `include_virtual=False`), automatically ignores:
      - Built-in laptop webcams & Windows Hello IR cameras (`DEVPKEY_Device_InLocalMachineContainer`, non-removable USB,
        Linux sysfs `removable == fixed`, or built-in camera names)
      - Virtual cameras (`OBS Virtual Camera`, `screen-capture-recorder`, etc.)
      - Duplicate DirectShow filters for hardware already driven natively via WinUSB (`PS3 Eye Universal`, `CL-Eye`, `Kinect`)
    On Windows, inspects DirectShow + CfgMgr32 metadata BEFORE opening `cv2.VideoCapture` (`~20 ms`, zero built-in LED
    blink, zero DirectShow deadlock on WinUSB PS3 Eye filters!).
    """
    found: list[dict[str, Any]] = []
    sys_name = platform.system()
    api = cv2.CAP_DSHOW if sys_name == "Windows" else (cv2.CAP_V4L2 if sys_name == "Linux" else cv2.CAP_ANY)
    has_native_ps3 = bool(list_ps3_eye_devices())

    # Fast metadata-first path on Windows: skip built-in laptop, virtual, and duplicate PS3 Eye DirectShow filters
    # BEFORE cv2.VideoCapture ever touches them!
    dshow_meta = _enumerate_dshow_video_devices_win() if sys_name == "Windows" else None
    if dshow_meta is not None:
        indices_to_probe: list[tuple[int, str, str, dict[str, Any]]] = []
        limit_n = int(max_index) if max_index is not None else int(hard_cap)
        for item in dshow_meta[: max(0, limit_n)]:
            idx = int(item["device_index"])
            fname = str(item.get("name") or f"USB Webcam #{idx}")
            dpath = str(item.get("device_path") or "")
            cls = classify_uvc_camera(fname, dpath, item.get("pnp"), has_native_ps3_eye=has_native_ps3)
            skip = False
            if cls["is_duplicate_native"] and (has_native_ps3 or "kinect" in fname.lower() or "xbox nui" in fname.lower()):
                skip = True
            elif cls["is_builtin"] and not include_builtin:
                skip = True
            elif cls["is_virtual"] and not include_virtual:
                skip = True
            if skip:
                if _filtered_out is not None:
                    _filtered_out.append({"device_index": idx, "name": fname, "reason": cls["reason"]})
                continue
            indices_to_probe.append((idx, fname, dpath, cls))

        if not indices_to_probe:
            return []

        prev_lvl = None
        try:
            prev_lvl = cv2.utils.logging.getLogLevel()
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
        except Exception:
            prev_lvl = None
        try:
            for idx, fname, dpath, cls in indices_to_probe:
                cap = cv2.VideoCapture(idx, api)
                try:
                    if cap.isOpened():
                        ok, frame = cap.read()
                        if ok and frame is not None and frame.size > 0:
                            h, w = frame.shape[:2]
                            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                            found.append(
                                {
                                    "device_index": idx,
                                    "name": fname,
                                    "device_path": dpath,
                                    "is_builtin": bool(cls["is_builtin"]),
                                    "is_virtual": bool(cls["is_virtual"]),
                                    "width": int(w),
                                    "height": int(h),
                                    "fps": round(fps, 1) if fps > 1.0 else 30.0,
                                    "backend": "dshow",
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

    # Cross-platform fallback (Linux V4L2 / macOS AVFoundation / non-COM Windows)
    prev_lvl = None
    try:
        prev_lvl = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        prev_lvl = None
    limit = int(max_index) if max_index is not None else int(hard_cap)
    miss_streak = 0
    try:
        for idx in range(max(0, limit)):
            cam_name = f"USB Webcam #{idx}"
            if sys_name == "Linux":
                usb = _linux_usb_of(idx)
                if usb is not None and usb[:2] in ((0x045E, 0x02AE), (0x045E, 0x02BF), (PS3_EYE_VID, PS3_EYE_PID)):
                    # Linux also offers them as webcams. Opening one here would take it from Kononect's own driver.
                    if _filtered_out is not None:
                        _filtered_out.append({"device_index": idx, "name": cam_name, "reason": "duplicate_native_driver"})
                    continue
                is_bi, l_name = _linux_v4l2_is_builtin(idx)
                if l_name:
                    cam_name = l_name
                if is_bi and not include_builtin:
                    if _filtered_out is not None:
                        _filtered_out.append({"device_index": idx, "name": cam_name, "reason": "builtin_sysfs_fixed"})
                    continue
            cap = cv2.VideoCapture(idx, api)
            opened_ok = False
            try:
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        opened_ok = True
                        h, w = frame.shape[:2]
                        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                        found.append(
                            {
                                "device_index": idx,
                                "name": cam_name,
                                "is_builtin": False,
                                "is_virtual": False,
                                "width": int(w),
                                "height": int(h),
                                "fps": round(fps, 1) if fps > 1.0 else 30.0,
                                "backend": "dshow" if sys_name == "Windows" else ("v4l2" if sys_name == "Linux" else "opencv"),
                                "spec": f"webcam:{idx}:{w}x{h}@{int(round(fps)) if fps > 1.0 else 30}",
                            }
                        )
            finally:
                cap.release()
            if opened_ok:
                miss_streak = 0
            else:
                miss_streak += 1
                if max_index is None and idx >= 4 and miss_streak >= int(max_consecutive_misses):
                    break
    finally:
        if prev_lvl is not None:
            try:
                cv2.utils.logging.setLogLevel(prev_lvl)
            except Exception:
                pass
    return found


def recommend_ps3_eye_mode(
    ps3_eye: dict[str, Any],
    kinects: Sequence[dict[str, Any]],
    total_ps3_eyes_on_bus: int = 1,
) -> tuple[int, int, int]:
    """Select USB 2.0 bandwidth-safe `(width, height, fps)` for a PS3 Eye alongside Kinects.

    Verified live on a shared USB 2.0 bus with 2 Kinects (`hub3_40hz`):
      - `640x480@50` (~15.4 MB/s each) saturates USB 2.0 -> frame stalls / freezes.
      - `640x480@30` (~9.2 MB/s each) starves 2 PS3 Eyes down to 3-9 Hz on a shared bus.
      - `320x240@60` (~4.6 MB/s each) streams BOTH Kinects (40/55 Hz, 0 depth lost) + BOTH PS3 Eyes at locked 60.0 Hz!
    On an independent USB bus (no Kinect sharing its bus), runs full VGA `640x480@50` (or `@30` for 3+ PS3 Eyes).
    """
    p_bus = ps3_eye.get("bus")
    kinects_on_same_bus = 0
    if p_bus is not None:
        for k in kinects:
            if str(k.get("status", "ready")) == "ready" and k.get("bus") == p_bus:
                kinects_on_same_bus += 1
    if kinects_on_same_bus >= 2 or (kinects_on_same_bus >= 1 and total_ps3_eyes_on_bus >= 2):
        return (320, 240, 60)
    if kinects_on_same_bus == 1:
        return (640, 480, 30)
    if total_ps3_eyes_on_bus >= 3:
        return (320, 240, 60)
    return (640, 480, 50)


def validate_multikonnect_rig_nodes(
    nodes: Sequence[CameraNode],
    *,
    require_depth_anchor: bool = True,
) -> dict[str, Any]:
    """Validate a heterogeneous Multikonnect rig (`>= 1` Kinect / metric depth anchor + any number of webcams/PS3 Eyes!).

    Raises `ValueError` when `nodes` is empty or contains zero metric depth anchors (`KinectNode` / `RGBD` / `DEPTH`).
    Returns a summary dictionary (`num_total`, `num_kinects`, `num_depth`, `num_rgb_only`, `cam_ids`).
    """
    node_list = list(nodes)
    if not node_list:
        raise ValueError("Multikonnect rig requires at least 1 Xbox 360 Kinect (no cameras provided).")
    num_kinects = sum(1 for n in node_list if isinstance(n, KinectNode))
    num_depth = sum(
        1 for n in node_list if isinstance(n, KinectNode) or n.modality in (CameraModality.RGBD, CameraModality.DEPTH)
    )
    num_rgb_only = len(node_list) - num_depth
    if require_depth_anchor and num_depth < 1:
        raise ValueError(
            "Multikonnect requires at least 1 Xbox 360 Kinect (RGB-D / Depth anchor) for metric 3D scale and "
            "floor grounding — webcam-only rigs are not supported. Combine >= 1 Kinect with any number of "
            "USB webcams, PS3 Eyes, or additional Kinects!"
        )
    return {
        "num_total": len(node_list),
        "num_kinects": num_kinects,
        "num_depth": num_depth,
        "num_rgb_only": num_rgb_only,
        "cam_ids": [n.cam_id for n in node_list],
    }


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
        self._tell()
        return obs

    def get_latest(self) -> CameraObservation | None:
        if self._provider is not None:
            res = self._provider()
            if res is not None:
                rgb, dep, ts = res
                return self.push(rgb_bgr=rgb, depth_m=dep, timestamp=ts)
        return self._latest


def discover_all_cameras(
    probe_webcams: bool = True,
    *,
    include_builtin: bool = False,
    include_virtual: bool = False,
) -> dict[str, Any]:
    """Discover connected Xbox 360 Kinects (`1414`/`1473`), PlayStation 3 Eyes (`1415:2000`), & external USB webcams.

    Built-in laptop webcams, Windows Hello IR cameras, virtual cameras, and duplicate PS3 Eye DirectShow filters
    are automatically ignored by default (`include_builtin=False`, `include_virtual=False`).
    """
    kinects = list_kinect_devices()
    filtered_cams: list[dict[str, Any]] = []
    webcams = (
        list_uvc_cameras(
            include_builtin=include_builtin,
            include_virtual=include_virtual,
            _filtered_out=filtered_cams,
        )
        if probe_webcams
        else []
    )
    return {
        "kinects": kinects,
        "kinect_aux_no_power": detect_kinect_aux_without_camera() if not kinects else False,
        "ps3_eyes": list_ps3_eye_devices(),
        "webcams": webcams,
        "ignored_webcams": filtered_cams,
    }
