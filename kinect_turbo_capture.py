"""Threaded Zero-Wait USB 2.0 Bulk RGB-D + Optical Near Mode + Lossless Depth16Z/Bayer8Z capture driver for modded Xbox 360 Kinect 1414 & 1473.

Requires Kononect Bank B `bulk_3072_v3` firmware (1473 CRC=0x34A6 or 1414 CRC=0x7F80) + DEBUG_PARAMS (type=16).
Auto-detects connected Kinect revision (PS1080 1414 w/ Aptina MT9M112 ID=0x148C vs PS1080A6 1473 w/ MT9M114 ID=0x2481)
and supports multi-Kinect USB device selection (`device_index`, `bus`, `address`, `serial`) plus independent
`stream_rgb` / `stream_depth` switches for v3.0 heterogeneous multi-camera rigs (`RGB-D`, `Depth-Only`, `RGB-Only`).
"""

from __future__ import annotations

from collections import deque
import ctypes
import math
import os
import sys
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
try:
    from numba import njit
except Exception:
    njit = None  # type: ignore[assignment]
try:
    from kononect.rust_backend import (
        rs_decode_bayer8z as _rs_decode_bayer8z,
        rs_decode_bayer8z_s2 as _rs_decode_bayer8z_s2,
        rs_decode_depth16z_lut as _rs_decode_depth16z_lut,
        rs_fast_codecs_available as _rs_fast_codecs_available,
        rs_unpack_11bit_lut as _rs_unpack_11bit_lut,
    )
    _RS_FAST_CODEC_OK = bool(_rs_fast_codecs_available())
except Exception:
    _rs_decode_bayer8z = None  # type: ignore[assignment]
    _rs_decode_bayer8z_s2 = None  # type: ignore[assignment]
    _rs_decode_depth16z_lut = None  # type: ignore[assignment]
    _rs_unpack_11bit_lut = None  # type: ignore[assignment]
    _RS_FAST_CODEC_OK = False

_HAS_FAST_CODEC = bool(_RS_FAST_CODEC_OK or (njit is not None))
FAST_CODEC_BACKEND = "rust" if _RS_FAST_CODEC_OK else ("numba" if njit is not None else "python")

from bench_stream import (
    LIBUSB_TRANSFER_COMPLETED,
    LIBUSB_TRANSFER_TYPE_ISOCHRONOUS,
    TRANSFER_CB,
    KinectIsoBench,
    LibusbIsoPacketDesc,
    Timeval,
    list_kinect_devices,
)
from overclock_ir_bench import read_ahb, read_mt9m001, write_ahb, write_mt9m001

LIBUSB_TRANSFER_TYPE_BULK = 2

# Kononect `bulk_3072_v4_multisync` firmware custom vendor opcodes (unlock_req=0, eye-safe APC duty latch)
FW_SYNC_MAGIC = 0x4B53  # "KS"
FW_SYNC_OP_STATUS = 0x1A
FW_SYNC_OP_CONFIG = 0x1B
FW_SET_PACE = 0x18      # firmware v5 and later: depth time stamps, exposure with a fraction (`firmware/kononect_v5.py`)
FW_SYNC_MODE_OFF = 0
FW_SYNC_MODE_MANUAL_GATE = 1
FW_SYNC_MODE_SOFFN_TDM = 2


def parse_fw_sync_status(body: bytes) -> dict[str, int] | None:
    """Decode the 16-word (32-byte) 4-word-aligned `SYNC_BLK` reply from `bulk_3072_v4_multisync` OP 0x1A / 0x1B."""
    if not body or len(body) < 32:
        return None
    words = struct.unpack_from("<16H", body, 0)
    magic, version = int(words[0]), int(words[1])
    if magic != FW_SYNC_MAGIC or version < 4:
        return None
    saved_lo = int(words[11])
    saved_hi = int(words[14])
    return {
        "magic": magic,
        "version": version,
        "mode": int(words[2]),
        "cycle_mask": int(words[3]),
        "win_start": int(words[4]),
        "win_end": int(words[5]),
        "phase_offset": int(words[6]),
        "flags": int(words[7]),
        "cur_gate_state": int(words[8]),
        "cur_soffn": int(words[9]),
        "gate_transitions": int(words[10]),
        "saved_duty_lo": saved_lo,
        "saved_duty_hi": saved_hi,
        "saved_duty": saved_lo | (saved_hi << 16),
        "depth_sof_soffn": int(words[12]),
        "depth_frame_cnt": int(words[13]),
        "applied_mode": int(words[15]),
    }

RangeMode = Literal["normal", "near", "ultra_near"]
IrExposureMode = Literal["turbo", "balanced", "max_signal", "ultra_snr"]

# Empirically verified exact optical Near Mode presets (d_hw = d_true + 4 * dCol).
# MT9M001 Reg 0x35 (Global Gain) datasheet & factory DEPTH_CMOS LUT (id=25/id=9, CRC 0xD6AE):
# legal gain encodings are 0x08..0x20 (1.0..4.0x), 0x51..0x60 (4.25..8.0x), 0x61..0x67 (9..15x).
# Pass 114 live A-B-A silicon proof: raising near-mode shutter 0x0280 -> 0x03E8 keeps 55.1 Hz (0 FPS loss)
# while recovering +6,932 real physical pixels (84.3% -> 86.7%, BlackShelf +3.3%, TSTD 13.8 -> 12.1 mm, 0.0 mm bias)!
RANGE_PRESETS: dict[RangeMode, dict[str, int | float]] = {
    "normal":     {"col_start": 20, "dcol":  0, "d_shift":   0, "exp": 0x03E8, "gain": 0x0064, "z_min": 0.65, "z_max": 5.0},
    "near":       {"col_start": 52, "dcol": 32, "d_shift": 128, "exp": 0x03E8, "gain": 0x0058, "z_min": 0.36, "z_max": 3.6},
    "ultra_near": {"col_start": 68, "dcol": 48, "d_shift": 192, "exp": 0x0240, "gain": 0x0052, "z_min": 0.28, "z_max": 2.0},
}

# Onboard MT9M001 IR CMOS optical shutter-integration & gain profiles (100% passive, ZERO laser overdrive!).
# Extending optical integration collects 1.3x..2.5x MORE real 830 nm photons BEFORE ADC readout (zero extra read noise),
# pulling +3,743..+14,657 real triangulated depth pixels directly out of matte-black surfaces inside the PS1080 ASIC!
IR_EXPOSURE_PRESETS: dict[IrExposureMode, dict[RangeMode, tuple[int, int]]] = {
    "turbo": {
        "normal":     (0x03E8, 0x0064),  # ~55 Hz (high-FPS VR tracking)
        "near":       (0x03E8, 0x0058),  # ~55 Hz (+6,932 real px vs legacy 0x0280!)
        "ultra_near": (0x0240, 0x0052),
    },
    "balanced": {
        "normal":     (0x0500, 0x0064),  # ~43 Hz (+3,743 real px, TSTD -7.6%)
        "near":       (0x0500, 0x0058),  # ~41 Hz (+10,950 real px, TSTD -17.1%)
        "ultra_near": (0x0320, 0x0052),
    },
    "max_signal": {
        "normal":     (0x0780, 0x0065),  # ~30 Hz (89.5% raw valid, BlackShelf +7.6%, TSTD -14.0%, 99.6% clean!)
        "near":       (0x0680, 0x0058),  # ~34.5 Hz (89.2% raw valid, +14,657 px, TSTD -20.8%, 99.4% clean!)
        "ultra_near": (0x0480, 0x0054),
    },
    "ultra_snr": {
        "normal":     (0x0A00, 0x0064),  # ~21.5 Hz (90.4% raw valid, BlackShelf +10.0%, 99.7% clean, 0.0% outliers!)
        "near":       (0x0800, 0x0058),
        "ultra_near": (0x0580, 0x0054),
    },
}

# Empirically refined Xbox 360 Kinect (Model 1473) stereo intrinsics & extrinsics
# These hold for the unmirrored pictures (what the camera sees, right is right). For the mirrored ones that
# `flip_depth_x=True` delivers, un-mirror the pixel first (`w - 1 - u`); do not negate anything else.
# CX_IR and the sign of the baseline belong together: measured on two model 1473 units by matching depth outlines to color
# outlines at 1.0-3.6 m. Units differ by several pixels; `kononect.multikonnect.depth_registration` learns the rest.
FX_IR, FY_IR, CX_IR, CY_IR = 594.2143, 591.0405, 330.0, 242.7391
FX_RGB, FY_RGB, CX_RGB, CY_RGB = 529.2151, 525.5639, 328.9427, 236.0
# p_rgb = p_ir + T (meters). The RGB lens sits 2.5 cm to the right of the IR lens, seen from the Kinect.
T_IR_TO_RGB = np.array([-0.0254, -0.0007, -0.0040], dtype=np.float32)


def rgb_to_depth_pixel(
    u_rgb: float, v_rgb: float, z_m: float, dcol: int, flip_depth_x: bool = True, w: int = 640
) -> tuple[float, float]:
    """Project an RGB pixel (u_rgb, v_rgb) at hypothesized depth z_m onto the live depth array (u_d, v_d)."""
    z = max(float(z_m), 0.28)
    u_r_unflip = (w - 1 - u_rgb) if flip_depth_x else u_rgb
    x_rgb = (u_r_unflip - CX_RGB) * z / FX_RGB
    y_rgb = (v_rgb - CY_RGB) * z / FY_RGB
    # Transform RGB camera -> IR camera
    x_ir = x_rgb - float(T_IR_TO_RGB[0])
    y_ir = y_rgb - float(T_IR_TO_RGB[1])
    z_ir = max(z - float(T_IR_TO_RGB[2]), 0.25)
    u_ir = (x_ir * FX_IR / z_ir) + CX_IR
    v_ir = (y_ir * FY_IR / z_ir) + CY_IR
    # Account for Optical Near Mode MT9M001 column shift (+dcol raw cols = +0.5*dcol VGA px)
    u_raw = u_ir - 0.5 * float(dcol)
    u_d = (w - 1 - u_raw) if flip_depth_x else u_raw
    return u_d, v_ir


def rgb_pixel_to_3d(u_rgb: float, v_rgb: float, z_m: float) -> np.ndarray:
    """Back-project an RGB pixel (u_rgb, v_rgb) at depth z_m into right-handed metric 3D (X right, Y up, Z forward)."""
    x = (float(u_rgb) - CX_RGB) * z_m / FX_RGB
    y = -(float(v_rgb) - CY_RGB) * z_m / FY_RGB  # Y up for intuitive 3D skeleton
    return np.array([x, y, z_m], dtype=np.float32)


def project_3d_to_rgb(pt_3d: np.ndarray) -> tuple[float, float]:
    """Project a right-handed 3D point (X right, Y up, Z forward) back onto the 640x480 RGB image."""
    z = max(float(pt_3d[2]), 0.20)
    u = (float(pt_3d[0]) * FX_RGB / z) + CX_RGB
    v = (-float(pt_3d[1]) * FY_RGB / z) + CY_RGB
    return u, v


def build_disparity_to_meters_lut(d_shift: int) -> np.ndarray:
    """Build 2048-entry float32 LUT mapping raw 11-bit hardware disparity -> metric Z (meters), 0.0 if invalid."""
    lut = np.zeros(2048, dtype=np.float32)
    d_hw = np.arange(2047, dtype=np.float64)
    d_true = d_hw - float(d_shift)
    denom = -0.0030711016 * d_true + 3.3309495161
    valid = (denom > 0.122) & (denom < 4.5) & (d_hw > 0) & (d_hw < 1125)
    z = np.zeros_like(denom)
    z[valid] = 1.0 / denom[valid]
    valid &= (z >= 0.25) & (z <= 8.0)
    lut[:2047] = np.where(valid, z, 0.0).astype(np.float32)
    return lut


def unpack_11bit_fast(raw: bytes, out: np.ndarray | None = None) -> np.ndarray:
    """Fast vectorized 11-bit little-endian depth unpacker -> (480, 640) uint16 (zero slice copy!)."""
    b = np.frombuffer(raw, dtype=np.uint8, count=422400).reshape(38400, 11).astype(np.uint16)
    out_2d = np.empty((38400, 8), dtype=np.uint16) if out is None else out.reshape(38400, 8)
    out_2d[:, 0] = (b[:, 0] << 3) | (b[:, 1] >> 5)
    out_2d[:, 1] = ((b[:, 1] & 0x1F) << 6) | (b[:, 2] >> 2)
    out_2d[:, 2] = ((b[:, 2] & 0x03) << 9) | (b[:, 3] << 1) | (b[:, 4] >> 7)
    out_2d[:, 3] = ((b[:, 4] & 0x7F) << 4) | (b[:, 5] >> 4)
    out_2d[:, 4] = ((b[:, 5] & 0x0F) << 7) | (b[:, 6] >> 1)
    out_2d[:, 5] = ((b[:, 6] & 0x01) << 10) | (b[:, 7] << 2) | (b[:, 8] >> 6)
    out_2d[:, 6] = ((b[:, 8] & 0x3F) << 5) | (b[:, 9] >> 3)
    out_2d[:, 7] = ((b[:, 9] & 0x07) << 8) | b[:, 10]
    return out_2d.reshape(480, 640)


def _unpack_11bit_lut_impl(
    buf_u8: np.ndarray, lut: np.ndarray, flip_x: bool, out_raw: np.ndarray, out_m: np.ndarray
) -> None:
    """Fused zero-allocation 11-bit depth unpack + optional X-flip + meter LUT (~0.7 ms @njit!)."""
    raw_f = out_raw.reshape(-1)
    m_f = out_m.reshape(-1)
    if not flip_x:
        bi = 0
        oi = 0
        for _ in range(38400):
            b0 = np.int64(buf_u8[bi])
            b1 = np.int64(buf_u8[bi + 1])
            b2 = np.int64(buf_u8[bi + 2])
            b3 = np.int64(buf_u8[bi + 3])
            b4 = np.int64(buf_u8[bi + 4])
            b5 = np.int64(buf_u8[bi + 5])
            b6 = np.int64(buf_u8[bi + 6])
            b7 = np.int64(buf_u8[bi + 7])
            b8 = np.int64(buf_u8[bi + 8])
            b9 = np.int64(buf_u8[bi + 9])
            b10 = np.int64(buf_u8[bi + 10])
            bi += 11
            v0 = (b0 << 3) | (b1 >> 5)
            v1 = ((b1 & 0x1F) << 6) | (b2 >> 2)
            v2 = ((b2 & 0x03) << 9) | (b3 << 1) | (b4 >> 7)
            v3 = ((b4 & 0x7F) << 4) | (b5 >> 4)
            v4 = ((b5 & 0x0F) << 7) | (b6 >> 1)
            v5 = ((b6 & 0x01) << 10) | (b7 << 2) | (b8 >> 6)
            v6 = ((b8 & 0x3F) << 5) | (b9 >> 3)
            v7 = ((b9 & 0x07) << 8) | b10
            raw_f[oi] = v0
            m_f[oi] = lut[v0]
            raw_f[oi + 1] = v1
            m_f[oi + 1] = lut[v1]
            raw_f[oi + 2] = v2
            m_f[oi + 2] = lut[v2]
            raw_f[oi + 3] = v3
            m_f[oi + 3] = lut[v3]
            raw_f[oi + 4] = v4
            m_f[oi + 4] = lut[v4]
            raw_f[oi + 5] = v5
            m_f[oi + 5] = lut[v5]
            raw_f[oi + 6] = v6
            m_f[oi + 6] = lut[v6]
            raw_f[oi + 7] = v7
            m_f[oi + 7] = lut[v7]
            oi += 8
    else:
        bi = 0
        for r in range(480):
            base = r * 640 + 639
            for g in range(80):
                b0 = np.int64(buf_u8[bi])
                b1 = np.int64(buf_u8[bi + 1])
                b2 = np.int64(buf_u8[bi + 2])
                b3 = np.int64(buf_u8[bi + 3])
                b4 = np.int64(buf_u8[bi + 4])
                b5 = np.int64(buf_u8[bi + 5])
                b6 = np.int64(buf_u8[bi + 6])
                b7 = np.int64(buf_u8[bi + 7])
                b8 = np.int64(buf_u8[bi + 8])
                b9 = np.int64(buf_u8[bi + 9])
                b10 = np.int64(buf_u8[bi + 10])
                bi += 11
                p = base - (g << 3)
                v0 = (b0 << 3) | (b1 >> 5)
                v1 = ((b1 & 0x1F) << 6) | (b2 >> 2)
                v2 = ((b2 & 0x03) << 9) | (b3 << 1) | (b4 >> 7)
                v3 = ((b4 & 0x7F) << 4) | (b5 >> 4)
                v4 = ((b5 & 0x0F) << 7) | (b6 >> 1)
                v5 = ((b6 & 0x01) << 10) | (b7 << 2) | (b8 >> 6)
                v6 = ((b8 & 0x3F) << 5) | (b9 >> 3)
                v7 = ((b9 & 0x07) << 8) | b10
                raw_f[p] = v0
                m_f[p] = lut[v0]
                raw_f[p - 1] = v1
                m_f[p - 1] = lut[v1]
                raw_f[p - 2] = v2
                m_f[p - 2] = lut[v2]
                raw_f[p - 3] = v3
                m_f[p - 3] = lut[v3]
                raw_f[p - 4] = v4
                m_f[p - 4] = lut[v4]
                raw_f[p - 5] = v5
                m_f[p - 5] = lut[v5]
                raw_f[p - 6] = v6
                m_f[p - 6] = lut[v6]
                raw_f[p - 7] = v7
                m_f[p - 7] = lut[v7]


_unpack_11bit_lut_njit = njit(nogil=True, cache=True)(_unpack_11bit_lut_impl) if njit is not None else None


def _unpack_11bit_lut_fast(
    buf_u8: np.ndarray, lut: np.ndarray, flip_x: bool, out_raw: np.ndarray, out_m: np.ndarray
) -> bool:
    if _RS_FAST_CODEC_OK and _rs_unpack_11bit_lut is not None:
        return _rs_unpack_11bit_lut(buf_u8, lut, flip_x, out_raw, out_m) == 307200
    if _unpack_11bit_lut_njit is not None:
        _unpack_11bit_lut_njit(buf_u8, lut, flip_x, out_raw, out_m)
        return True
    return False


def _decode_depth16z_impl(
    buf: np.ndarray, lut: np.ndarray, flip_x: bool, out_raw: np.ndarray, out_m: np.ndarray
) -> int:
    """Bit-exact PS1080 Hardware Lossless 11-bit Depth16Z (0x0012=1) nibble decoder + fused X-flip & meter LUT!

    Exact PS1080 nibble format (verified 307,200/307,200 px against raw 11-bit):
      - 0x0..0xC : 4-bit signed delta (c - 6 in [-6..+6])
      - 0xD      : EOF byte-alignment pad nibble (ignored)
      - 0xE + n  : RLE repeat of last pixel (n + 1 times, 2..16)
      - 0xF + n1 : if n1 < 8 -> 4-nibble raw 11-bit value; else -> 2-nibble big delta ((n1<<4|n2) - 0xC0)
    """
    raw_f = out_raw.reshape(-1)
    m_f = out_m.reshape(-1)
    n_bytes = buf.shape[0]
    n_nibs = n_bytes * 2
    i = 0
    oi = 0
    last = 0
    if not flip_x:
        while i < n_nibs and oi < 307200:
            if (i & 1) == 0:
                bi = i >> 1
                while bi < n_bytes and oi + 2 <= 307200:
                    b = np.int64(buf[bi])
                    if b < 0xD0 and (b & 0x0F) <= 0x0C:
                        last = (last + (b >> 4) - 6) & 0x7FF
                        raw_f[oi] = last
                        m_f[oi] = lut[last]
                        last = (last + (b & 0x0F) - 6) & 0x7FF
                        raw_f[oi + 1] = last
                        m_f[oi + 1] = lut[last]
                        bi += 1
                        oi += 2
                    else:
                        break
                i = bi << 1
                if i >= n_nibs or oi >= 307200:
                    break
            b = np.int64(buf[i >> 1])
            c = (b >> 4) if ((i & 1) == 0) else (b & 0x0F)
            i += 1
            if c <= 0xC:
                last = (last + c - 6) & 0x7FF
                raw_f[oi] = last
                m_f[oi] = lut[last]
                oi += 1
            elif c == 0xE:
                if i >= n_nibs:
                    break
                b1 = np.int64(buf[i >> 1])
                cnt = ((b1 >> 4) if ((i & 1) == 0) else (b1 & 0x0F)) + 1
                i += 1
                z_val = lut[last]
                rem = 307200 - oi
                if cnt > rem:
                    cnt = rem
                end = oi + cnt
                while oi < end:
                    raw_f[oi] = last
                    m_f[oi] = z_val
                    oi += 1
            elif c == 0xF:
                if i >= n_nibs:
                    break
                b1 = np.int64(buf[i >> 1])
                n1 = (b1 >> 4) if ((i & 1) == 0) else (b1 & 0x0F)
                if n1 < 0x8:
                    if i + 4 > n_nibs:
                        break
                    if (i & 1) == 0:
                        b2 = np.int64(buf[(i >> 1) + 1])
                        last = ((b1 << 8) | b2) & 0x7FF
                    else:
                        b2 = np.int64(buf[(i + 1) >> 1])
                        b3 = np.int64(buf[(i + 3) >> 1])
                        last = ((n1 << 12) | (b2 << 4) | (b3 >> 4)) & 0x7FF
                    i += 4
                else:
                    if i + 2 > n_nibs:
                        break
                    if (i & 1) == 0:
                        bv = b1
                    else:
                        b2 = np.int64(buf[(i + 1) >> 1])
                        bv = (n1 << 4) | (b2 >> 4)
                    last = (last + bv - 0xC0) & 0x7FF
                    i += 2
                raw_f[oi] = last
                m_f[oi] = lut[last]
                oi += 1
    else:
        col = 639
        pos = 639
        while i < n_nibs and oi < 307200:
            if (i & 1) == 0:
                bi = i >> 1
                while bi < n_bytes and col >= 1 and oi + 2 <= 307200:
                    b = np.int64(buf[bi])
                    if b < 0xD0 and (b & 0x0F) <= 0x0C:
                        last = (last + (b >> 4) - 6) & 0x7FF
                        raw_f[pos] = last
                        m_f[pos] = lut[last]
                        last = (last + (b & 0x0F) - 6) & 0x7FF
                        raw_f[pos - 1] = last
                        m_f[pos - 1] = lut[last]
                        bi += 1
                        oi += 2
                        col -= 2
                        pos -= 2
                        if col < 0:
                            col = 639
                            pos += 1280
                    else:
                        break
                i = bi << 1
                if i >= n_nibs or oi >= 307200:
                    break
            b = np.int64(buf[i >> 1])
            c = (b >> 4) if ((i & 1) == 0) else (b & 0x0F)
            i += 1
            if c <= 0xC:
                last = (last + c - 6) & 0x7FF
                raw_f[pos] = last
                m_f[pos] = lut[last]
                oi += 1
                col -= 1
                pos -= 1
                if col < 0:
                    col = 639
                    pos += 1280
            elif c == 0xE:
                if i >= n_nibs:
                    break
                b1 = np.int64(buf[i >> 1])
                cnt = ((b1 >> 4) if ((i & 1) == 0) else (b1 & 0x0F)) + 1
                i += 1
                z_val = lut[last]
                rem = 307200 - oi
                if cnt > rem:
                    cnt = rem
                oi += cnt
                if cnt <= col:
                    for _ in range(cnt):
                        raw_f[pos] = last
                        m_f[pos] = z_val
                        pos -= 1
                    col -= cnt
                else:
                    while cnt > 0:
                        raw_f[pos] = last
                        m_f[pos] = z_val
                        col -= 1
                        pos -= 1
                        if col < 0:
                            col = 639
                            pos += 1280
                        cnt -= 1
            elif c == 0xF:
                if i >= n_nibs:
                    break
                b1 = np.int64(buf[i >> 1])
                n1 = (b1 >> 4) if ((i & 1) == 0) else (b1 & 0x0F)
                if n1 < 0x8:
                    if i + 4 > n_nibs:
                        break
                    if (i & 1) == 0:
                        b2 = np.int64(buf[(i >> 1) + 1])
                        last = ((b1 << 8) | b2) & 0x7FF
                    else:
                        b2 = np.int64(buf[(i + 1) >> 1])
                        b3 = np.int64(buf[(i + 3) >> 1])
                        last = ((n1 << 12) | (b2 << 4) | (b3 >> 4)) & 0x7FF
                    i += 4
                else:
                    if i + 2 > n_nibs:
                        break
                    if (i & 1) == 0:
                        bv = b1
                    else:
                        b2 = np.int64(buf[(i + 1) >> 1])
                        bv = (n1 << 4) | (b2 >> 4)
                    last = (last + bv - 0xC0) & 0x7FF
                    i += 2
                raw_f[pos] = last
                m_f[pos] = lut[last]
                oi += 1
                col -= 1
                pos -= 1
                if col < 0:
                    col = 639
                    pos += 1280
    return int(oi)


_decode_depth16z_lut_njit = (
    njit(nogil=True, cache=True)(_decode_depth16z_impl) if njit is not None else _decode_depth16z_impl
)


def decode_depth16z_lut(
    buf: np.ndarray, lut: np.ndarray, flip_x: bool, out_raw: np.ndarray, out_m: np.ndarray
) -> int:
    """Fast PS1080 Depth16Z decoder: prefers zero-JIT native Rust (~1.5 ms), falls back to Numba / Python."""
    if _RS_FAST_CODEC_OK and _rs_decode_depth16z_lut is not None:
        n = _rs_decode_depth16z_lut(buf, lut, flip_x, out_raw, out_m)
        if n >= 0:
            return n
    return int(_decode_depth16z_lut_njit(buf, lut, flip_x, out_raw, out_m))


def _decode_bayer8z_impl(buf: np.ndarray, out_flat: np.ndarray, max_px: int) -> int:
    """Bit-exact PS1080 Hardware Lossless Image8Z / Bayer8Z (0x000C=1) nibble decoder (~0.7–1.3 ms for 640x480!).

    PS1080's hardware 8Z compressor uses a 3-channel UYVY-stride predictor (0->ch0, 1->ch1, 2->ch2, 3->ch1):
      - 0x0..0xC      : 4-bit signed delta (c - 6 in [-6..+6], mod 256)
      - 0xD           : EOF pad nibble (ignored)
      - 0xE + n       : RLE repeat (n + 1 pixels)
      - 0xF + n1 + n2 : raw 8-bit pixel value ((n1 << 4) | n2)
    """
    n_bytes = buf.shape[0]
    n_nibs = n_bytes * 2
    i = 0
    oi = 0
    last0 = 0
    last1 = 0
    last2 = 0
    lim = np.int64(max_px)
    while i < n_nibs and oi < lim:
        if (i & 1) == 0:
            bi = i >> 1
            m4_a = oi & 3
            if m4_a == 0:
                while bi + 1 < n_bytes and oi + 4 <= lim:
                    b0 = np.int64(buf[bi])
                    b1 = np.int64(buf[bi + 1])
                    if b0 < 0xD0 and (b0 & 0x0F) <= 0x0C and b1 < 0xD0 and (b1 & 0x0F) <= 0x0C:
                        last0 = (last0 + (b0 >> 4) - 6) & 0xFF
                        out_flat[oi] = last0
                        last1 = (last1 + (b0 & 0x0F) - 6) & 0xFF
                        out_flat[oi + 1] = last1
                        last2 = (last2 + (b1 >> 4) - 6) & 0xFF
                        out_flat[oi + 2] = last2
                        last1 = (last1 + (b1 & 0x0F) - 6) & 0xFF
                        out_flat[oi + 3] = last1
                        bi += 2
                        oi += 4
                    else:
                        break
            elif m4_a == 2:
                while bi + 1 < n_bytes and oi + 4 <= lim:
                    b0 = np.int64(buf[bi])
                    b1 = np.int64(buf[bi + 1])
                    if b0 < 0xD0 and (b0 & 0x0F) <= 0x0C and b1 < 0xD0 and (b1 & 0x0F) <= 0x0C:
                        last2 = (last2 + (b0 >> 4) - 6) & 0xFF
                        out_flat[oi] = last2
                        last1 = (last1 + (b0 & 0x0F) - 6) & 0xFF
                        out_flat[oi + 1] = last1
                        last0 = (last0 + (b1 >> 4) - 6) & 0xFF
                        out_flat[oi + 2] = last0
                        last1 = (last1 + (b1 & 0x0F) - 6) & 0xFF
                        out_flat[oi + 3] = last1
                        bi += 2
                        oi += 4
                    else:
                        break
            elif m4_a == 1:
                while bi + 1 < n_bytes and oi + 4 <= lim:
                    b0 = np.int64(buf[bi])
                    b1 = np.int64(buf[bi + 1])
                    if b0 < 0xD0 and (b0 & 0x0F) <= 0x0C and b1 < 0xD0 and (b1 & 0x0F) <= 0x0C:
                        last1 = (last1 + (b0 >> 4) - 6) & 0xFF
                        out_flat[oi] = last1
                        last2 = (last2 + (b0 & 0x0F) - 6) & 0xFF
                        out_flat[oi + 1] = last2
                        last1 = (last1 + (b1 >> 4) - 6) & 0xFF
                        out_flat[oi + 2] = last1
                        last0 = (last0 + (b1 & 0x0F) - 6) & 0xFF
                        out_flat[oi + 3] = last0
                        bi += 2
                        oi += 4
                    else:
                        break
            else:
                while bi + 1 < n_bytes and oi + 4 <= lim:
                    b0 = np.int64(buf[bi])
                    b1 = np.int64(buf[bi + 1])
                    if b0 < 0xD0 and (b0 & 0x0F) <= 0x0C and b1 < 0xD0 and (b1 & 0x0F) <= 0x0C:
                        last1 = (last1 + (b0 >> 4) - 6) & 0xFF
                        out_flat[oi] = last1
                        last0 = (last0 + (b0 & 0x0F) - 6) & 0xFF
                        out_flat[oi + 1] = last0
                        last1 = (last1 + (b1 >> 4) - 6) & 0xFF
                        out_flat[oi + 2] = last1
                        last2 = (last2 + (b1 & 0x0F) - 6) & 0xFF
                        out_flat[oi + 3] = last2
                        bi += 2
                        oi += 4
                    else:
                        break
            if bi < n_bytes and oi + 2 <= lim:
                b0 = np.int64(buf[bi])
                if b0 < 0xD0 and (b0 & 0x0F) <= 0x0C:
                    hi = b0 >> 4
                    lo = b0 & 0x0F
                    if m4_a == 0:
                        last0 = (last0 + hi - 6) & 0xFF
                        out_flat[oi] = last0
                        last1 = (last1 + lo - 6) & 0xFF
                        out_flat[oi + 1] = last1
                    elif m4_a == 2:
                        last2 = (last2 + hi - 6) & 0xFF
                        out_flat[oi] = last2
                        last1 = (last1 + lo - 6) & 0xFF
                        out_flat[oi + 1] = last1
                    elif m4_a == 1:
                        last1 = (last1 + hi - 6) & 0xFF
                        out_flat[oi] = last1
                        last2 = (last2 + lo - 6) & 0xFF
                        out_flat[oi + 1] = last2
                    else:
                        last1 = (last1 + hi - 6) & 0xFF
                        out_flat[oi] = last1
                        last0 = (last0 + lo - 6) & 0xFF
                        out_flat[oi + 1] = last0
                    bi += 1
                    oi += 2
            i = bi << 1
            if i >= n_nibs or oi >= lim:
                break
        b = np.int64(buf[i >> 1])
        c = (b >> 4) if ((i & 1) == 0) else (b & 0x0F)
        i += 1
        m4 = oi & 3
        if c <= 0xC:
            d = c - 6
            if m4 == 0:
                last0 = (last0 + d) & 0xFF
                out_flat[oi] = last0
            elif m4 == 2:
                last2 = (last2 + d) & 0xFF
                out_flat[oi] = last2
            else:
                last1 = (last1 + d) & 0xFF
                out_flat[oi] = last1
            oi += 1
        elif c == 0xE:
            if i >= n_nibs:
                break
            b1 = np.int64(buf[i >> 1])
            cnt = ((b1 >> 4) if ((i & 1) == 0) else (b1 & 0x0F)) + 1
            i += 1
            rem = lim - oi
            if cnt > rem:
                cnt = rem
            end = oi + cnt
            while oi < end:
                mm = oi & 3
                out_flat[oi] = last0 if mm == 0 else (last2 if mm == 2 else last1)
                oi += 1
        elif c == 0xF:
            if i + 2 > n_nibs:
                break
            if (i & 1) == 0:
                v = np.int64(buf[i >> 1])
            else:
                b1 = np.int64(buf[i >> 1])
                b2 = np.int64(buf[(i + 1) >> 1])
                v = ((b1 & 0x0F) << 4) | (b2 >> 4)
            i += 2
            if m4 == 0:
                last0 = v
            elif m4 == 2:
                last2 = v
            else:
                last1 = v
            out_flat[oi] = v
            oi += 1
    return int(oi)


_decode_bayer8z_njit = (
    njit(nogil=True, cache=True)(_decode_bayer8z_impl) if njit is not None else _decode_bayer8z_impl
)


def decode_bayer8z(buf: np.ndarray, out_flat: np.ndarray, max_px: int) -> int:
    """Fast PS1080 Bayer8Z decoder: prefers zero-JIT native Rust (~1.7 ms), falls back to Numba / Python."""
    if _RS_FAST_CODEC_OK and _rs_decode_bayer8z is not None:
        n = _rs_decode_bayer8z(buf, out_flat, max_px)
        if n >= 0:
            return n
    return int(_decode_bayer8z_njit(buf, out_flat, max_px))


def _decode_bayer8z_s2_impl(buf: np.ndarray, out_flat: np.ndarray, max_px: int, expand_7bit: bool) -> int:
    """Bit-exact PS1080 undocumented Bayer8Z Stride-2 (`0x2A003C14 = 0x0581`, `[0,1,0,1]`) nibble decoder
    with optional fused perceptual 7-bit->8-bit full-range expansion (`(v << 1) | (v >> 6)`)."""
    n_bytes = buf.shape[0]
    n_nibs = n_bytes * 2
    i = 0
    oi = 0
    last0 = 0
    last1 = 0
    lim = np.int64(max_px)
    while i < n_nibs and oi < lim:
        if (i & 1) == 0:
            bi = i >> 1
            if (oi & 1) == 0:
                while bi < n_bytes and oi + 2 <= lim:
                    b0 = np.int64(buf[bi])
                    if b0 < 0xD0 and (b0 & 0x0F) <= 0x0C:
                        last0 = (last0 + (b0 >> 4) - 6) & 0xFF
                        last1 = (last1 + (b0 & 0x0F) - 6) & 0xFF
                        if expand_7bit:
                            c0 = 127 if last0 > 127 else last0
                            c1 = 127 if last1 > 127 else last1
                            out_flat[oi] = (c0 << 1) | (c0 >> 6)
                            out_flat[oi + 1] = (c1 << 1) | (c1 >> 6)
                        else:
                            out_flat[oi] = last0
                            out_flat[oi + 1] = last1
                        bi += 1
                        oi += 2
                    else:
                        break
            else:
                while bi < n_bytes and oi + 2 <= lim:
                    b0 = np.int64(buf[bi])
                    if b0 < 0xD0 and (b0 & 0x0F) <= 0x0C:
                        last1 = (last1 + (b0 >> 4) - 6) & 0xFF
                        last0 = (last0 + (b0 & 0x0F) - 6) & 0xFF
                        if expand_7bit:
                            c1 = 127 if last1 > 127 else last1
                            c0 = 127 if last0 > 127 else last0
                            out_flat[oi] = (c1 << 1) | (c1 >> 6)
                            out_flat[oi + 1] = (c0 << 1) | (c0 >> 6)
                        else:
                            out_flat[oi] = last1
                            out_flat[oi + 1] = last0
                        bi += 1
                        oi += 2
                    else:
                        break
            i = bi << 1
            if i >= n_nibs or oi >= lim:
                break
        b = np.int64(buf[i >> 1])
        c = (b >> 4) if ((i & 1) == 0) else (b & 0x0F)
        i += 1
        if c <= 0xC:
            d = c - 6
            if (oi & 1) == 0:
                last0 = (last0 + d) & 0xFF
                v_out = last0
            else:
                last1 = (last1 + d) & 0xFF
                v_out = last1
            if expand_7bit:
                cv = 127 if v_out > 127 else v_out
                out_flat[oi] = (cv << 1) | (cv >> 6)
            else:
                out_flat[oi] = v_out
            oi += 1
        elif c == 0xE:
            if i >= n_nibs:
                break
            b1 = np.int64(buf[i >> 1])
            cnt = ((b1 >> 4) if ((i & 1) == 0) else (b1 & 0x0F)) + 1
            i += 1
            rem = lim - oi
            if cnt > rem:
                cnt = rem
            if expand_7bit:
                c0 = 127 if last0 > 127 else last0
                c1 = 127 if last1 > 127 else last1
                o0 = (c0 << 1) | (c0 >> 6)
                o1 = (c1 << 1) | (c1 >> 6)
            else:
                o0 = last0
                o1 = last1
            end = oi + cnt
            while oi < end:
                out_flat[oi] = o0 if ((oi & 1) == 0) else o1
                oi += 1
        elif c == 0xF:
            if i + 2 > n_nibs:
                break
            if (i & 1) == 0:
                v = np.int64(buf[i >> 1])
            else:
                b1 = np.int64(buf[i >> 1])
                b2 = np.int64(buf[(i + 1) >> 1])
                v = ((b1 & 0x0F) << 4) | (b2 >> 4)
            i += 2
            if (oi & 1) == 0:
                last0 = v
            else:
                last1 = v
            if expand_7bit:
                cv = 127 if v > 127 else v
                out_flat[oi] = (cv << 1) | (cv >> 6)
            else:
                out_flat[oi] = v
            oi += 1
    return int(oi)


_decode_bayer8z_s2_njit = (
    njit(nogil=True, cache=True)(_decode_bayer8z_s2_impl) if njit is not None else _decode_bayer8z_s2_impl
)


def decode_bayer8z_s2(buf: np.ndarray, out_flat: np.ndarray, max_px: int, expand_7bit: bool = False) -> int:
    """Fast PS1080 Bayer8Z Stride-2 (`0x2A003C14 = 0x0581`) decoder: Rust (~0.38 ms) -> Numba -> Python."""
    if _RS_FAST_CODEC_OK and _rs_decode_bayer8z_s2 is not None:
        n = _rs_decode_bayer8z_s2(buf, out_flat, max_px, expand_7bit)
        if n >= 0:
            return n
    return int(_decode_bayer8z_s2_njit(buf, out_flat, max_px, bool(expand_7bit)))


# Canonical stock Aptina MT9M114 (Kinect 1473) 18-point hardware sRGB gamma curves (bright 0xBC0C..0xBC1C & LL 0xBC1E..0xBC2E)
_MT9M114_STOCK_GAMMA_BR: tuple[int, ...] = (0x2A3D, 0x5D7A, 0x91A3, 0xB3C0, 0xCBD5, 0xDEE5, 0xEDF3, 0xF7FC, 0xFF00)
_MT9M114_STOCK_GAMMA_LL: tuple[int, ...] = (0x2433, 0x4A68, 0x7E90, 0x9FAC, 0xB8C2, 0xCCD5, 0xDEE5, 0xEDF4, 0xFAFF)


def write_mt9m114(b: KinectIsoBench, reg16: int, val16: int) -> int:
    """Direct 16-bit I2C write to Aptina MT9M114 RGB CMOS sensor (bus=1, slave=0x48, ID=0x2481)."""
    err, _ = b.send_cmd(
        0x0A,
        struct.pack("<HHHHHH", 1, 0x48, (reg16 >> 8) & 0xFF, reg16 & 0xFF, (val16 >> 8) & 0xFF, val16 & 0xFF),
    )
    return err


def write_mt9m114_u8(b: KinectIsoBench, reg16: int, val8: int) -> int:
    """Direct 8-bit I2C write to Aptina MT9M114 MCU variable (bus=1, slave=0x48)."""
    err, _ = b.send_cmd(
        0x0A,
        struct.pack("<HHHHH", 1, 0x48, (reg16 >> 8) & 0xFF, reg16 & 0xFF, val8 & 0xFF),
    )
    return err


def read_mt9m114(b: KinectIsoBench, reg16: int) -> int:
    """Direct 16-bit I2C read from Aptina MT9M114 (bus=1, slave=0x48)."""
    err, rep = b.send_cmd(0x0B, struct.pack("<HHHHH", 1, 0x48, 2, (reg16 >> 8) & 0xFF, reg16 & 0xFF))
    if err != 0 or len(rep) < 4:
        return -1
    hi, lo = struct.unpack_from("<HH", rep, 0)
    return ((hi & 0xFF) << 8) | (lo & 0xFF)


def mt9m114_set_state(b: KinectIsoBench, next_state: int = 0x28, wait_s: float = 0.25) -> None:
    """Commit MT9M114 MCU variable updates cleanly at stock 24 MHz EXTCLK via CHANGE_CONFIG (0x28)."""
    write_mt9m114(b, 0x098E, 0x0000)
    write_mt9m114_u8(b, 0xDC00, next_state)
    write_mt9m114(b, 0x0080, 0x8002)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < wait_s:
        cmd = read_mt9m114(b, 0x0080)
        if cmd >= 0 and (cmd & 0x0002) == 0:
            break
        time.sleep(0.01)


def read_mt9m112(b: KinectIsoBench, reg8: int, page: int | None = None) -> int:
    """Direct 8-bit register / 16-bit value I2C read from Model 1414 Aptina MT9M112 RGB CMOS (bus=1, slave=0x48, ID=0x148C)."""
    if page is not None:
        write_mt9m112(b, 0xF0, page)
    # PS1080 OP 0x0B takes (bus, slave, n_read_bytes, reg_addr); 16-bit MT9M112 regs require n_read_bytes=2 (4B reply).
    err, rep = b.send_cmd(0x0B, struct.pack("<HHHH", 1, 0x48, 2, reg8 & 0xFF))
    if err != 0 or len(rep) < 4:
        return -1
    hi, lo = struct.unpack_from("<HH", rep, 0)
    return ((hi & 0xFF) << 8) | (lo & 0xFF)


def write_mt9m112(b: KinectIsoBench, reg8: int, val16: int, page: int | None = None) -> int:
    """Direct 8-bit register / 16-bit value I2C write to Model 1414 Aptina MT9M112 RGB CMOS (bus=1, slave=0x48)."""
    if page is not None and (reg8 & 0xFF) != 0xF0:
        b.send_cmd(0x0A, struct.pack("<HHHHH", 1, 0x48, 0xF0, (page >> 8) & 0xFF, page & 0xFF))
    err, _ = b.send_cmd(
        0x0A,
        struct.pack("<HHHHH", 1, 0x48, reg8 & 0xFF, (val16 >> 8) & 0xFF, val16 & 0xFF),
    )
    return err


def detect_rgb_cmos_sensor(b: KinectIsoBench, kinect_model: str = "unknown") -> tuple[str, int]:
    """Identify the onboard Kinect RGB CMOS sensor cleanly without corrupting MT9M112 registers.

    Returns `("MT9M114", 0x2481)` for Model 1473, `("MT9M112", 0x148C)` for Model 1414, or `("UNKNOWN", -1)`.
    """
    if kinect_model == "1414":
        try:
            cid8 = read_mt9m112(b, 0x00)
            if cid8 == 0x148C:
                return "MT9M112", cid8
        except Exception:
            pass
    try:
        # Check 16-bit addr 0x0000 read (read-only I2C transaction) -> 0x2481 on MT9M114 (1473)
        cid16 = read_mt9m114(b, 0x0000)
        if cid16 == 0x2481:
            return "MT9M114", cid16
    except Exception:
        pass
    if kinect_model != "1414":
        try:
            # Check 8-bit addr 0x00 read -> 0x148C on MT9M112 (1414)
            cid8 = read_mt9m112(b, 0x00)
            if cid8 == 0x148C:
                return "MT9M112", cid8
        except Exception:
            pass
    return "UNKNOWN", -1


# Model 1414 (PS1080 + Aptina MT9M112) safe silicon clock ceiling:
# Factory FIXED_PARAMS[29] is RGB_DIV=5 (240 / 5 = 48.0 MHz EXTCLK; datasheet max 54 MHz) vs
# Model 1473's MT9M114 factory RGB_DIV=10 (24.0 MHz). Writing 1473's RGB_DIV=14/15 or enabling
# 0x000C=1 (Bayer8Z) on Model 1414 starves MT9M112 (16 MHz during ramp / 33-39 MHz post-ramp)
# and collapses RGB to ~4.65 FPS with inverted R<->B and 4-column striping, whereas keeping
# MT9M112 within <= 51.0 MHz on uncompressed raw Bayer (0x000C=0) + Depth16Z runs ~86-88 Hz stably!
MODEL_1414_MAX_RGB_EXTCLK_MHZ = 51.0


def compute_1414_rgb_div_for_pll(pll_mhz: int, *, max_rgb_mhz: float = MODEL_1414_MAX_RGB_EXTCLK_MHZ) -> int:
    """Return the minimum safe PS1080 RGB_DIV keeping Model 1414 MT9M112 EXTCLK <= `max_rgb_mhz`."""
    return max(5, min(15, int(math.ceil(float(max(240, int(pll_mhz))) / float(max(max_rgb_mhz, 48.0))))))


def compute_1414_safe_clocks(
    pll_mhz: int,
    cpu_div: int,
    ir_div: int,
    rgb_div: int,
    rgb_compressed: bool,
    *,
    depth_compressed: bool = True,
) -> tuple[int, int, int, int, bool]:
    """Clamp overclock dividers & RGB stream format for Model 1414 (PS1080 + MT9M112) stability.

    Returns `(eff_pll_mhz, eff_cpu_div, eff_ir_div, eff_rgb_div, eff_rgb_compressed)`:
      - Keeps `MT9M112` on crisp uncompressed 8-bit Bayer (`0x000C=0`, `rgb_compressed=False`) while
        preserving `Depth16Z` (`55-56 FPS`, ~18.5 MB/s combined USB 2.0 traffic -> 0 packet loss!).
      - Computes `RGB_DIV` so `MT9M112` EXTCLK stays in `[48.0, 51.0] MHz` (e.g. `504/10 = 50.4 MHz`
        = `31.50 FPS`, `588/12 = 49.0 MHz`, `600/12 = 50.0 MHz`) instead of 1473's `RGB_DIV=14/15`.
      - Preserves `CPU_DIV < IR_DIV` (`AHB_CLK / PRIME_PROCESSOR > IR_CLK`, >= 1.15x margin!) so
        the PS1080 depth correlator & USB DMA never starve EP2 when servicing uncompressed RGB!
      - When `depth_compressed=False` (422 KB Raw 11-bit Depth, e.g. `safe` profile or no fast codec),
        clamps `cpu_div>=6, ir_div>=8` (`63 MHz` IR -> ~38 Hz zero-loss) because `c6/i7` raw 11-bit
        + 31.5 FPS Raw Bayer overruns EP2's 2x4 KB DMA ring and collapses Depth to 2-9 Hz!
    """
    eff_pll = int(pll_mhz)
    if eff_pll <= 240:
        return eff_pll, int(cpu_div), int(ir_div), 5, False
    eff_cpu_div = max(4, int(cpu_div))
    eff_ir_div = int(ir_div)
    if not depth_compressed:
        # Uncompressed 422 KB Raw 11-bit Depth + 307 KB Raw Bayer requires ir_div>=8 at 504 MHz (~38 Hz, 0 loss).
        eff_pll = min(eff_pll, 504)
        eff_cpu_div = max(6, eff_cpu_div)
        eff_ir_div = max(8, eff_ir_div)
    # Hard PS1080 silicon invariant: 0x2A001400 (CPU_DIV) clocks BOTH CPU and PRIME_PROCESSOR/AHB.
    # Running AHB_CLK <= IR_CLK (e.g. cpu_div=6 == ir_div=6 at 84 MHz) drops ~96% of Depth16Z frames (~2 Hz)!
    if eff_ir_div <= eff_cpu_div:
        eff_ir_div = eff_cpu_div + 1
    eff_rgb_div = compute_1414_rgb_div_for_pll(eff_pll)
    return eff_pll, eff_cpu_div, eff_ir_div, eff_rgb_div, False


@dataclass
class FramePacket:
    rgb_bgr: np.ndarray | None
    rgb_ts: float
    rgb_seq: int
    depth_m: np.ndarray | None       # (480, 640) float32 meters (0.0 = invalid), aligned to camera left-right
    depth_raw: np.ndarray | None     # (480, 640) uint16 raw 11-bit disparity
    depth_ts: float
    depth_seq: int
    range_mode: RangeMode
    dcol: int                        # current MT9M001 Reg 0x02 offset from 20
    rgb_fps: float
    depth_fps: float
    rgb_lost: int
    depth_lost: int
    depth_roi_h: int = 480           # active top-anchored hardware Depth ROI height (200..480)
    rgb_compressed: bool = False     # True when PS1080 Bayer8Z (0x000C=1) lossless compression is active
    # s from the middle of the picture (its middle row, half-way through the exposure) to its time stamp; s from first to last row
    rgb_age_s: float = 0.0
    rgb_readout_s: float = 0.0
    depth_age_s: float = 0.0
    depth_readout_s: float = 0.0
    error_message: str = ""          # Non-empty human-readable diagnostic if capture stalled or disconnected


_SILENCE_S = 2.0              # without a picture, after which a connection counts as dead
_STRAY: list[tuple] = []      # transfers that did not come back when they were cancelled


class KinectTurboCapture:
    """High-FPS (~61-62 Hz RGB + ~57.0 Hz Full-VGA Lossless Depth = ~118-119 Hz!) simultaneous capture over bulk_3072_v3."""

    def __init__(
        self,
        pll_mhz: int = 504,
        cpu_div: int = 5,
        ir_div: int = 6,
        rgb_div: int = 14,
        hblank: int = 0,
        vblank: int = 4,
        rgb_frame_lines: int = 500,
        rgb_width: int = 640,
        rgb_height: int = 480,
        rgb_compressed: bool = False,
        depth_compressed: bool = True,
        depth_height: int = 480,
        range_mode: RangeMode = "near",
        flip_depth_x: bool = True,
        bayer_code: int = cv2.COLOR_BAYER_GR2RGB,
        device_index: int = 0,
        bus: int | None = None,
        address: int | None = None,
        serial: str | None = None,
        stream_rgb: bool = True,
        stream_depth: bool = True,
        indicate_modded_led: bool = True,
        led_watchdog_timeout_s: float = 3.0,
        enable_microphone: bool = True,
        rgb_bayer8z_stride2: bool = True,
        rgb_precondition_7bit: bool = True,
    ) -> None:
        self.pll_mhz = pll_mhz
        self.cpu_div = cpu_div
        self.ir_div = ir_div
        self.rgb_div = rgb_div
        self.hblank = hblank
        self.vblank = vblank
        self.rgb_frame_lines = rgb_frame_lines
        self.rgb_width = 320 if int(rgb_width) <= 320 else 640
        self.rgb_height = max(160, min(480, int(rgb_height)))
        self.stream_rgb = bool(stream_rgb)
        self.stream_depth = bool(stream_depth)
        self.indicate_modded_led = bool(indicate_modded_led)
        self.led_watchdog_timeout_s = max(0.05, float(led_watchdog_timeout_s))
        self.enable_microphone = bool(enable_microphone)
        self.mic_status: Any = None
        self._led_ctrl: Any = None
        self._led_last_hb_ts: float = -1e9
        self._led_api_connected: bool = False
        self._led_frame_seq: int = 0
        self.rgb_compressed = bool(rgb_compressed) and self.stream_rgb and _HAS_FAST_CODEC and (self.rgb_width == 640 and self.rgb_height == 480)
        self.rgb_bayer8z_stride2 = bool(rgb_bayer8z_stride2)
        self.rgb_precondition_7bit = bool(rgb_precondition_7bit)
        self._bayer8z_stride2_active: bool = False
        self._bayer8z_expand_7bit_active: bool = False
        self._orig_mt9m114_gamma_br: list[int] | None = None
        self._orig_mt9m114_gamma_ll: list[int] | None = None
        self.depth_silicon_tune: bool = True
        self._depth_wide_cols_640_active: bool = False
        self._depth_silicon_tune_active: bool = False
        self.ir_exposure_mode: IrExposureMode = "turbo"
        # Keep depth pictures in step with color pictures (`kononect.multikonnect.picture_pace`) by way of the infrared
        # sensor's exposure. None: with firmware v5, which does the writing itself. KONONECT_DEPTH_IN_STEP=0 or 1 decides otherwise.
        self.depth_in_step: bool | None = {"0": False, "1": True}.get(os.environ.get("KONONECT_DEPTH_IN_STEP", ""))
        self._pace: Any = None
        self.in_step_ms: float | None = None                  # how far depth is from color now, smoothed; None: not kept in step
        self._pace_at = 0.0
        self._pace_lines: float | None = None
        self._pending_ir_exposure: IrExposureMode | None = None
        self._tdm_shutter_active: bool = False
        self._orig_ps1080_depth_regs: dict[int, int] = {}
        self.depth_compressed = bool(depth_compressed) and self.stream_depth and _HAS_FAST_CODEC
        self.depth_height = max(140, min(480, int(depth_height)))
        self._no_numba_clamped = False
        # Without a native fast codec (neither Rust `kononect_core_rs` nor Numba JIT), raw uncompressed RGB (307 KB)
        # + Raw 11-bit Depth (422 KB) overruns EP2 above ~38 FPS -> clamp to verified zero-loss raw timing!
        if (not _HAS_FAST_CODEC) and self.stream_rgb and self.stream_depth and self.pll_mhz > 240:
            if (
                rgb_compressed
                or depth_compressed
                or self.hblank < 120
                or self.rgb_frame_lines < 676
                or self.cpu_div < 6
                or self.ir_div < 8
                or self.depth_height < 480
            ):
                self.pll_mhz = 504
                self.cpu_div = 6
                self.ir_div = 8
                self.rgb_div = 15
                self.hblank = 120
                self.vblank = 8
                self.rgb_frame_lines = 676
                self.rgb_width = 640
                self.rgb_height = 480
                self.depth_height = 480
                self._no_numba_clamped = True
        self._init_depth_height = self.depth_height
        self.range_mode: RangeMode = range_mode
        self.flip_depth_x = flip_depth_x
        self.bayer_code = bayer_code
        self.device_index = int(device_index)
        self.bus = bus
        self.address = address
        self.serial = serial
        self.kinect_model: str = "unknown"
        self.rgb_sensor: str = "UNKNOWN"
        self.rgb_sensor_id: int = -1
        self.transport: str = "bulk"
        self.debug_unlocked: bool = False
        self.stock_mode: bool = False
        self.near_mode_supported: bool = False
        self.fw_multisync_supported: bool = False
        self.fw_multisync_version: int = 0
        self._fw_sync_active_mode: int = FW_SYNC_MODE_OFF
        self._fw_sync_cfg: dict[str, int] | None = None
        self.ep_max_pkt: dict[int, int] = {0x81: 1920, 0x82: 1920}
        self.last_error: KinectError | None = None
        self._stream_start_ts: float = 0.0

        self._luts: dict[RangeMode, np.ndarray] = {
            m: build_disparity_to_meters_lut(int(cfg["d_shift"])) for m, cfg in RANGE_PRESETS.items()
        }
        self._active_dcol: int = int(RANGE_PRESETS[range_mode]["dcol"])
        self._active_lut: np.ndarray = self._luts[range_mode]
        self._last_range_hw_col: int = int(RANGE_PRESETS["normal"]["col_start"])
        if self.depth_compressed:
            # Warmup cached Numba native decoder before USB streaming starts
            _d_in = np.array([0xF0, 0x42, 0x36], dtype=np.uint8)
            _r_out = np.empty((480, 640), dtype=np.uint16)
            _m_out = np.empty((480, 640), dtype=np.float32)
            decode_depth16z_lut(_d_in, self._luts[range_mode], flip_depth_x, _r_out, _m_out)
        self._bayer8z_scratch = np.empty(307200, dtype=np.uint8)
        if self.rgb_compressed:
            decode_bayer8z(np.array([0xF5, 0x0F, 0x73], dtype=np.uint8), self._bayer8z_scratch, 307200)
            decode_bayer8z_s2(np.array([0xF5, 0x0F, 0x73], dtype=np.uint8), self._bayer8z_scratch, 307200, False)
            decode_bayer8z_s2(np.array([0xF5, 0x0F, 0x73], dtype=np.uint8), self._bayer8z_scratch, 307200, True)

        self._b: KinectIsoBench | None = None
        self._orig_pll = 0x00040013
        self._orig_cdiv = 4
        self._orig_rdiv = 10
        self._orig_idiv = 5
        self._orig_hblank = 19  # Factory REG_PARAMS (id=23/id=14) Reg 0x05 = 0x0013 (19)
        self._cur_n = 0x13

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self.on_picture: Any = None                               # called after every decoded picture, with the lock held: must be quick
        self._cmd_lock = threading.Lock()
        self._decode_cond = threading.Condition()
        self._pending_rgb: tuple[bytearray | bytes, float, float, int] | None = None
        self._pending_depth: tuple[bytearray | bytes, float, float, int] | None = None
        # Zero-copy 3-buffer bytearray recycle pools (eliminates ~35-40 MB/s per-frame bytes() copies!)
        self._free_rgb_bufs: list[bytearray] = [bytearray(), bytearray()]
        self._free_dep_bufs: list[bytearray] = [bytearray(), bytearray()]
        self._stop_evt = threading.Event()
        self._guard_evt = threading.Event()
        self._guard: threading.Thread | None = None
        self._came_at: dict[int, float] = {}                     # when the last picture of each endpoint came
        self._port: tuple[int, ...] | None = None
        self.healing: str | None = None                          # why it is being connected again at the moment
        self.restarts = 0
        self._thread: threading.Thread | None = None
        self._decode_thread: threading.Thread | None = None

        self._rgb_bgr: np.ndarray | None = None
        self._rgb_ts: float = 0.0
        # The chip's own clock, the same for color and depth; see `kononect.multikonnect.device_clock`
        self._chip_clock: Any = None
        self._usb_clock: Any = None
        self._chip_tick_layout: int = 0
        self._rgb_seq: int = 0
        self._depth_m: np.ndarray | None = None
        self._depth_raw: np.ndarray | None = None
        self._depth_ts: float = 0.0
        self._depth_seq: int = 0
        self._rgb_fps: float = 0.0
        self._depth_fps: float = 0.0
        self._rgb_lost: int = 0
        self._depth_lost: int = 0
        self._pending_mode: RangeMode | None = None
        self._pending_depth_h: int | None = None
        self._orig_emitter_sp: int | None = None
        self._laser_enabled: bool = True
        self._orig_vblank_hw: int | None = None

        # Pre-allocated 6-slot ping-pong rings -> eliminates ~130 MB/s per-frame NumPy heap allocation & GC churn
        # while giving consumers (Studio, Recorder, Tracker) ~83 ms tear-free read window without needing .copy()!
        self._ring_n = 6
        self._rgb_ring = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(self._ring_n)]
        self._rgb_ring_idx = 0
        self._dep_raw_ring = [np.zeros((480, 640), dtype=np.uint16) for _ in range(self._ring_n)]
        self._dep_m_ring = [np.zeros((480, 640), dtype=np.float32) for _ in range(self._ring_n)]
        self._dep_ring_idx = 0
        self._unpack_scratch = np.empty((480, 640), dtype=np.uint16)
        if (not self.depth_compressed) and self.stream_depth and _unpack_11bit_lut_njit is not None:
            _unpack_11bit_lut_njit(
                np.zeros(422400, dtype=np.uint8),
                self._luts[range_mode],
                flip_depth_x,
                self._dep_raw_ring[0],
                self._dep_m_ring[0],
            )

    @property
    def active_dcol(self) -> int:
        """Verified hardware MT9M001 Reg 0x02 (ColStart) offset relative to factory baseline 20."""
        return self._active_dcol

    def _set_pll(self, n: int) -> None:
        assert self._b is not None
        write_ahb(self._b, 0x2A00141C, 0x00040000 | n)
        time.sleep(0.015)
        self._cur_n = n

    def _write_mt9m001_checked(self, reg: int, val: int, *, verify_readback: bool = False) -> tuple[bool, int]:
        assert self._b is not None
        err = write_mt9m001(self._b, reg, val)
        if err != 0:
            return False, -1
        if not verify_readback:
            return True, val
        rb = read_mt9m001(self._b, reg)
        if rb < 0:
            return False, -1
        return True, rb

    def _apply_range_mode_hw_locked(self, mode: RangeMode) -> bool:
        """Write & verify MT9M001 Optical Near Mode registers (`self._cmd_lock` MUST be held).

        Handles PS1080 `DW_apb_i2c` NACK/TX_ABRT retries (briefly slowing IR_DIV then CPU_DIV to stock ~60 MHz
        APB rate on retry while overclocked, strictly preserving IR_CLK <= CPU_CLK at every step!), verifies
        `Reg 0x02` readback, and auto-calibrates the depth LUT if silicon clamps `ColStart` — never updating
        `self.range_mode` or LUT if hardware rejected the write!
        """
        b = self._b
        if b is None or (not self.near_mode_supported) or (mode not in RANGE_PRESETS):
            return False
        cfg = RANGE_PRESETS[mode]
        base_col = int(RANGE_PRESETS["normal"]["col_start"])
        target_dcol = int(cfg["dcol"])
        target_col = base_col + target_dcol
        exp_val, gain_val = self._resolve_ir_exp_gain(mode)
        if self.depth_height < 480:
            ir_h = self.depth_height * 2 + 16
            exp_val = min(exp_val, max(ir_h - 8, 32))
            gain_val = max(gain_val, 0x0064)

        for attempt in range(3):
            slowed_clks = False
            if attempt >= 1 and self._cur_n > 0x13 and (not self.stock_mode):
                # DW_apb_i2c SCL scales with CPU_CLK (F_PLL / CPU_DIV). Lower IR_DIV FIRST then CPU_DIV
                # so IR_CLK <= CPU_CLK holds at every instant, bringing I2C back to stock ~60 MHz APB timing!
                safe_div = max(int(self.cpu_div), int(self.ir_div), 8)
                write_ahb(b, 0x2A001408, safe_div)
                write_ahb(b, 0x2A001400, safe_div)
                slowed_clks = True
                time.sleep(0.002)
            try:
                ok_col, rb_col = self._write_mt9m001_checked(0x02, target_col, verify_readback=True)
                if not ok_col:
                    continue
                if (target_dcol != 0 and rb_col == base_col) or (target_dcol == 0 and rb_col != base_col):
                    # Sensor ignored ColStart write -> retry (with stock-rate APB clock on next attempt)
                    continue
                ok_exp, _ = self._write_mt9m001_checked(0x09, exp_val)
                ok_gain, _ = self._write_mt9m001_checked(0x35, gain_val)
                if not (ok_exp and ok_gain):
                    continue
                actual_dcol = int(rb_col - base_col)
                if actual_dcol == target_dcol:
                    active_lut = self._luts[mode]
                else:
                    # Hardware silicon clamped ColStart -> calibrate LUT to exact hardware disparity shift!
                    active_lut = build_disparity_to_meters_lut(4 * actual_dcol)
                with self._lock:
                    self._active_dcol = actual_dcol
                    self._active_lut = active_lut
                    self._last_range_hw_col = int(rb_col)
                    self.range_mode = mode
                return True
            finally:
                if slowed_clks:
                    # Restore CPU_DIV FIRST then IR_DIV so IR_CLK <= CPU_CLK holds at every instant!
                    write_ahb(b, 0x2A001400, int(self.cpu_div))
                    write_ahb(b, 0x2A001408, int(self.ir_div))
                if attempt < 2:
                    time.sleep(0.003)
        return False

    def _apply_range_mode_hw(self, mode: RangeMode) -> bool:
        with self._cmd_lock:
            return self._apply_range_mode_hw_locked(mode)

    def _resolve_ir_exp_gain(self, mode: RangeMode | None = None) -> tuple[int, int]:
        rm: RangeMode = mode if (mode in RANGE_PRESETS) else self.range_mode
        ep = IR_EXPOSURE_PRESETS.get(self.ir_exposure_mode, IR_EXPOSURE_PRESETS["turbo"])
        if rm in ep:
            return int(ep[rm][0]), int(ep[rm][1])
        cfg = RANGE_PRESETS[rm]
        return int(cfg["exp"]), int(cfg["gain"])

    def _apply_ir_exposure_hw_locked(self, exp_mode: IrExposureMode) -> bool:
        b = self._b
        if b is None or (not self.debug_unlocked) or (exp_mode not in IR_EXPOSURE_PRESETS):
            return False
        if self._tdm_shutter_active:
            return False
        prev_mode = self.ir_exposure_mode
        self.ir_exposure_mode = exp_mode
        exp_val, gain_val = self._resolve_ir_exp_gain(self.range_mode)
        if self.depth_height < 480:
            ir_h = self.depth_height * 2 + 16
            exp_val = min(exp_val, max(ir_h - 8, 32))
            gain_val = max(gain_val, 0x0064)
        try:
            ok_e, _ = self._write_mt9m001_checked(0x09, exp_val)
            ok_g, _ = self._write_mt9m001_checked(0x35, gain_val)
            if ok_e and ok_g:
                return True
        except Exception:
            pass
        self.ir_exposure_mode = prev_mode
        return False

    def _keep_in_step(self, ep_state: dict, now: float) -> None:
        """A few times per second, on the USB thread: the exposure that brings depth pictures to the middle of color pictures."""
        if now - self._pace_at < 0.25:
            return
        since, self._pace_at = now - self._pace_at, now
        wanted = self.fw_multisync_version >= 5 if self.depth_in_step is None else self.depth_in_step
        on = wanted and self.debug_unlocked and not self.stock_mode and self.stream_rgb and self.stream_depth and self.depth_height == 480
        if not on or self._tdm_shutter_active or now - self._stream_start_ts < 3.0:
            if self._pace is not None:
                self._pace = self.in_step_ms = None
                self._send_pace(None)
            return
        from kononect.multikonnect.picture_pace import PicturePace, rhythm

        ends = {}
        for ep in (0x81, 0x82):
            t = np.array(ep_state[ep].get("at_win") or ep_state[ep]["ts_win"], dtype=np.float64)     # by the chip's clock if it has one
            if len(t) < 12 or now - t[-1] > 0.15:
                return
            end = rhythm(t, 12 if ep == 0x82 else 30)            # depth changes its pace, so only its last pictures count
            if end is None:
                return
            ends[ep] = end
        lines = self._resolve_ir_exp_gain(self.range_mode)[0]
        if self._pace is None or self._pace.wanted != lines:
            self._pace = PicturePace(lines)
        age = self._picture_timing()
        new = self._pace.update(ends[0x81][0] - age["rgb_age_s"], ends[0x81][1], ends[0x82][0] - age["depth_age_s"], ends[0x82][1], min(since, 1.0))
        if self._pace.error_s is None:
            self.in_step_ms = None
        else:
            e = 1e3 * abs(self._pace.error_s)
            self.in_step_ms = e if self.in_step_ms is None else self.in_step_ms + 0.2 * (e - self.in_step_ms)
        self._send_pace(new)

    def _send_pace(self, lines: float | None) -> None:
        b = self._b
        if b is None or (lines is None and self._pace_lines is None):
            return
        try:
            with self._cmd_lock:
                if self.fw_multisync_version >= 5:
                    if lines is None:                         # the normal exposure once more, then stop
                        b.send_cmd(FW_SET_PACE, struct.pack("<8H", 1, 2, self._resolve_ir_exp_gain(self.range_mode)[0], 0, 0, 0, 0, 0))
                    elif self._pace_lines is None or abs(lines - self._pace_lines) > 0.02:
                        b.send_cmd(FW_SET_PACE, struct.pack("<8H", 1, 1, int(lines), int((lines % 1.0) * 65536), 0, 0, 0, 0))
                if lines is None and self.fw_multisync_version < 5:
                    write_mt9m001(b, 0x09, self._resolve_ir_exp_gain(self.range_mode)[0])
                elif lines is not None and self.fw_multisync_version < 5:
                    whole = self._pace.whole(lines)
                    if whole != self._pace_lines:
                        write_mt9m001(b, 0x09, whole)
                    lines = float(whole)
            self._pace_lines = lines
        except Exception:
            self._pace = None

    def set_ir_exposure_mode(self, mode: IrExposureMode) -> bool:
        """Hot-switch onboard MT9M001 IR CMOS optical shutter integration (`turbo`/`balanced`/`max_signal`/`ultra_snr`)."""
        if mode not in IR_EXPOSURE_PRESETS:
            return False
        if self._b is None:
            self.ir_exposure_mode = mode
            return True
        if not self.debug_unlocked:
            return mode == "turbo"
        self.ir_exposure_mode = mode
        self._pending_ir_exposure = mode
        return True

    def set_range_mode(self, mode: RangeMode) -> bool:
        """Hot-switch hardware Optical Near Mode live without interrupting USB streaming."""
        if mode not in RANGE_PRESETS:
            return False
        if self._b is None:
            self.range_mode = mode
            self._active_dcol = int(RANGE_PRESETS[mode]["dcol"])
            self._active_lut = self._luts[mode]
            return True
        if not self.near_mode_supported:
            return mode == "normal"
        if mode != self.range_mode:
            self._pending_mode = mode
        return True

    def _apply_depth_roi_hw(self, dep_h: int) -> None:
        """Hot-switch top-anchored MT9M001 + PRIME_PROCESSOR vertical ROI live (~17 ms, zero USB reopen!)."""
        assert self._b is not None
        dh = max(200, min(480, int(dep_h)))
        ir_h = dh * 2 + 16
        cfg = RANGE_PRESETS[self.range_mode]
        exp_val = int(cfg["exp"])
        gain_val = int(cfg["gain"])
        if dh < 480:
            exp_val = min(exp_val, max(ir_h - 8, 32))
            gain_val = max(gain_val, 0x0074)
        with self._cmd_lock:
            write_mt9m001(self._b, 0x03, ir_h - 1)
            write_mt9m001(self._b, 0x09, exp_val)
            write_mt9m001(self._b, 0x35, gain_val)
            write_ahb(self._b, 0x2A003804, (0x05FF << 16) | (ir_h + 11))
            write_ahb(self._b, 0x2A003830, (dh << 16) | dh)
            write_ahb(self._b, 0x2A0038B4, (dh - 1) << 16)
            write_ahb(self._b, 0x2A0038B8, ((dh - 1) << 16) | 0x027F)
            write_ahb(self._b, 0x2A0038C4, (ir_h + 11) << 16)
            write_ahb(self._b, 0x2A0038E8, ((6 * dh) << 16) | 0x0032)
            c20_lo = 0x0F03 if self._depth_silicon_tune_active else 0x0303
            write_ahb(self._b, 0x2A003C20, ((8 * dh) << 16) | c20_lo)
        self.depth_height = dh

    def set_depth_roi_height(self, dep_h: int) -> None:
        """Queue a live ~17 ms hardware Depth ROI height switch (200..480 rows, top-anchored) without stopping USB."""
        dh = max(200, min(480, int(dep_h)))
        if dh != self.depth_height and self.depth_compressed:
            self._pending_depth_h = dh

    def get_ir_emitter_info(self) -> dict[str, int]:
        """Read PS1080 firmware emitter/APC telemetry via safe Opcode `0x20` (`GET_EMITTER_DATA`)."""
        b = self._b
        if b is None:
            return {}
        try:
            with self._cmd_lock:
                err, body = b.send_cmd(0x20, b"")
            if err != 0 or len(body) < 12:
                return {}
            fields = struct.unpack_from("<10H", body + b"\x00" * 20, 0)
            if self._orig_emitter_sp is None and fields[1] > 0:
                self._orig_emitter_sp = int(fields[1])
            return {
                "state": int(fields[0]),
                "setpoint": int(fields[1]),
                "pd_reading": int(fields[2]),
                "dac_duty": int(fields[4]),
                "pwm_period": int(fields[5]),
            }
        except Exception:
            return {}

    def get_fw_sync_status(self) -> dict[str, int] | None:
        """Query live 16-word `SYNC_BLK` telemetry via `bulk_3072_v4_multisync` Opcode `0x1A` (`GET_SYNC_STATUS`).

        Returns hardware `cur_soffn` (125 us USB SOF clock), `depth_sof_soffn` (hardware SOFFN latched on EP2
        Depth frame start), `depth_frame_cnt`, `cur_gate_state`, `gate_transitions`, and eye-safe `saved_duty`.
        Returns `None` on stock or `bulk_3072_v3` firmware.
        """
        b = self._b
        if b is None:
            return None
        try:
            with self._cmd_lock:
                err, body = b.send_cmd(FW_SYNC_OP_STATUS, b"")
            if err != 0:
                return None
            return parse_fw_sync_status(body)
        except Exception:
            return None

    def set_fw_sync_config(
        self,
        mode: int,
        cycle_mask: int = 0x03FF,
        win_start: int = 0,
        win_end: int = 0,
        phase_offset: int = 0,
        suppress_apc: bool = True,
    ) -> dict[str, int] | None:
        """Configure autonomous PS1080 `bulk_3072_v4_multisync` laser gating/TDM via Opcode `0x1B` (`SET_SYNC_CONFIG`).

        Eye-safe by construction: accepts NO laser power argument — firmware strictly latches stock APC's calibrated
        PWM duty from `[pwm_handle + 7..8]` on `mode 0 -> nonzero` and restores it cleanly on `mode nonzero -> 0`.
        """
        b = self._b
        if b is None or not self.fw_multisync_supported:
            return None
        m = max(0, min(2, int(mode)))
        cmask = int(cycle_mask) & 0x3FFF
        ws = (1 if win_start else 0) if m == FW_SYNC_MODE_MANUAL_GATE else (int(win_start) & 0xFFFF)
        we = int(win_end) & 0xFFFF
        poff = int(phase_offset) & 0x3FFF
        flags = 1 if suppress_apc else 0

        # Ensure APC has warmed up and settled a valid >0 PWM duty before latching on 0 -> nonzero!
        if self._fw_sync_active_mode == FW_SYNC_MODE_OFF and m != FW_SYNC_MODE_OFF and self.stream_depth:
            t_wait = time.perf_counter()
            while (time.perf_counter() - t_wait) < 0.18:
                em = self.get_ir_emitter_info()
                if em.get("dac_duty", 0) > 0:
                    break
                time.sleep(0.015)

        payload = struct.pack("<6H", m, cmask, ws, we, poff, flags)
        try:
            with self._cmd_lock:
                if m != FW_SYNC_MODE_OFF:
                    # Disarm LDP shutdown while TDM gating is active
                    b.write_reg(0x0105, 0x0000)
                err, body = b.send_cmd(FW_SYNC_OP_CONFIG, payload)
            if err != 0:
                return None
            st = parse_fw_sync_status(body)
            if st is None:
                return None
            self._fw_sync_active_mode = int(st["mode"])
            self._fw_sync_cfg = {
                "mode": int(st["mode"]),
                "cycle_mask": int(st["cycle_mask"]),
                "win_start": int(st["win_start"]),
                "win_end": int(st["win_end"]),
                "phase_offset": int(st["phase_offset"]),
                "flags": int(st["flags"]),
            }
            if m == FW_SYNC_MODE_OFF:
                self._laser_enabled = True
            elif m == FW_SYNC_MODE_MANUAL_GATE:
                self._laser_enabled = bool(ws != 0)
            return st
        except Exception:
            return None

    def configure_fw_tdm_slot(
        self,
        slot_id: int,
        num_slots: int,
        cycle_uframes: int = 1024,
        guard_uframes: int = 32,
        phase_offset: int = 0,
    ) -> dict[str, int] | None:
        """Assign this Kinect to orthogonal hardware USB-SOFFN TDM slot `slot_id` of `num_slots` (`OP 0x1B mode=2`)."""
        n = max(1, int(num_slots))
        sid = max(0, min(n - 1, int(slot_id)))
        cyc = int(cycle_uframes)
        if cyc not in (256, 512, 1024, 2048, 4096):
            raise ValueError(f"cycle_uframes must be a power of 2 in (256, 512, 1024, 2048, 4096); got {cyc}")
        slot_span = cyc // n
        guard = max(2, min(slot_span // 3, int(guard_uframes)))
        half_g = guard // 2
        ws = sid * slot_span + half_g
        we = (sid + 1) * slot_span - (guard - half_g)
        return self.set_fw_sync_config(
            mode=FW_SYNC_MODE_SOFFN_TDM,
            cycle_mask=cyc - 1,
            win_start=ws,
            win_end=we,
            phase_offset=int(phase_offset) & 0x3FFF,
            suppress_apc=True,
        )

    def update_fw_sync_phase_offset(self, phase_offset: int) -> dict[str, int] | None:
        """Live-steer `phase_offset` (`& 0x3FFF`) via single `OP 0x1B` for Wireless Optical Sync / xHCI drift lock."""
        cfg = self._fw_sync_cfg
        if cfg is None or not self.fw_multisync_supported:
            return None
        return self.set_fw_sync_config(
            mode=cfg["mode"],
            cycle_mask=cfg["cycle_mask"],
            win_start=cfg["win_start"],
            win_end=cfg["win_end"],
            phase_offset=int(phase_offset) & 0x3FFF,
            suppress_apc=bool(cfg["flags"] != 0),
        )

    def disable_fw_sync(self) -> bool:
        """Cleanly exit firmware TDM / instant gate (`OP 0x1B mode=0`), immediately restoring eye-safe APC PWM."""
        if not self.fw_multisync_supported:
            return False
        st = self.set_fw_sync_config(mode=FW_SYNC_MODE_OFF, cycle_mask=0x03FF, win_start=0, win_end=0, phase_offset=0, suppress_apc=True)
        return st is not None and st.get("mode") == FW_SYNC_MODE_OFF

    def set_rgb_div(self, rgb_div: int) -> bool:
        """Live-adjust PS1080 `RGB_DIV` (`0x2A00_1404`) for single-hub multi-Kinect bandwidth shaping (0 stream restart!).

        On modded Model 1473 (`504 MHz` PLL, `MT9M114` `Bayer8Z`):
          - `rgb_div=14` -> `60.9 Hz` (`~13.0 MB/s`, ideal for 1-2 Kinects/hub)
          - `rgb_div=21` -> `40.6 Hz` (`~9.2 MB/s`, ideal for 3 Kinects on ONE USB hub = `~36.3 MB/s` total w/ TDM!)
          - `rgb_div=28` -> `30.5 Hz` (`~7.0 MB/s`, ideal for 3-4 Kinects + audio on ONE USB hub = `~29.5 MB/s` total!)
        """
        b = self._b
        if b is None or self.stock_mode or (not self.debug_unlocked) or (not self.stream_rgb):
            return False
        if self.kinect_model == "1414":
            return False  # Model 1414 MT9M112 EXTCLK must remain locked to its verified PLL-coupled clock table
        div_i = max(12, min(48, int(rgb_div)))
        try:
            with self._cmd_lock:
                write_ahb(b, 0x2A001404, div_i)
            self.rgb_div = div_i
            return True
        except Exception:
            return False

    def set_ir_laser(self, enabled: bool, *, fast_gate: bool = False) -> bool:
        """Toggle the 830 nm IR laser ON/OFF safely without risking a USB stall or 0x000D latch.

        - `fast_gate=False` (DEFAULT — interactive UI toggle / arbitrary OFF duration on BOTH Stock & Modded):
          Uses PS1080 `0x0006=0` (Depth & IR Laser cleanly OFF; RGB keeps streaming at full FPS with zero
          photodiode watchdog trip!) and `0x0006=2` (re-ignites IR laser cleanly + re-applies modded MT9M001
          timings / range mode / ROI!). Never trips PS1080's ~1.0 s APC open-circuit `0x000D` latch!
        - `fast_gate=True`:
          * On `bulk_3072_v4_multisync`: uses firmware instant PWM gate (`OP 0x1B mode=1`, `<= 125 us`, ZERO APC ramp,
            ZERO `0x000D` photodiode watchdog trip — safe even for multi-second blanking!).
          * On `bulk_3072_v3`: uses firmware-managed PS1080 Opcode `0x1F` (`SET_EMITTER_SET_POINT`, `0 <-> factory_sp`)
            + `0x0105=0` for zero-drop rapid switching (`~36 ms` ramp-on).
        NEVER touches unsafe raw AHB `0x2A00_44xx` from host EP0!
        """
        b = self._b
        if b is None:
            return False
        want_on = bool(enabled)
        try:
            if fast_gate and self.fw_multisync_supported:
                st = self.set_fw_sync_config(
                    mode=FW_SYNC_MODE_MANUAL_GATE,
                    cycle_mask=0x03FF,
                    win_start=1 if want_on else 0,
                    win_end=0,
                    phase_offset=0,
                    suppress_apc=True,
                )
                return st is not None

            if fast_gate and self.debug_unlocked and not self.stock_mode:
                if self._orig_emitter_sp is None:
                    info = self.get_ir_emitter_info()
                    sp_read = info.get("setpoint", 0)
                    self._orig_emitter_sp = sp_read if sp_read > 0 else 107
                target_sp = int(self._orig_emitter_sp) if want_on else 0
                with self._cmd_lock:
                    b.write_reg(0x0105, 0x0000)
                    err, _ = b.send_cmd(0x1F, struct.pack("<H", target_sp))
                if err == 0:
                    self._laser_enabled = want_on
                    return True
                return False

            # Safe indefinite OFF/ON mode via PS1080 stream0 control (works on Stock ISO & Modded BULK, zero latch!)
            with self._cmd_lock:
                if want_on:
                    err = b.write_reg(0x0006, 0x0002)
                    if err == 0 and self.debug_unlocked:
                        if not self.stock_mode:
                            time.sleep(0.06)
                            write_mt9m001(b, 0x01, 36)
                            write_mt9m001(b, 0x05, self.hblank)
                            write_mt9m001(b, 0x06, self.vblank)
                            if self.depth_height < 480:
                                ir_h = self.depth_height * 2 + 16
                                write_mt9m001(b, 0x03, ir_h - 1)
                            self._apply_range_mode_hw_locked(self.range_mode)
                        elif self.near_mode_supported and self.range_mode != "normal":
                            time.sleep(0.06)
                            self._apply_range_mode_hw_locked(self.range_mode)
                else:
                    err = b.write_reg(0x0006, 0x0000)
            if err == 0:
                self._laser_enabled = want_on
                if not want_on:
                    with self._lock:
                        self._depth_m = np.zeros((480, 640), dtype=np.float32)
                        self._depth_raw = np.zeros((480, 640), dtype=np.uint16)
                        self._depth_fps = 0.0
                return True
            return False
        except Exception:
            return False

    def set_ir_shutter_duty(self, duty_frac: float = 0.43, gain_boost: bool = True) -> bool:
        """Safely configure `MT9M001` IR shutter (`Reg 0x09`) to a sub-50% exposure duty cycle for dual-Kinect sync."""
        b = self._b
        if b is None:
            return False
        frac = max(0.20, min(0.95, float(duty_frac)))
        ir_h = self.depth_height * 2 + 16
        vbl = self._orig_vblank_hw if self._orig_vblank_hw is not None else max(4, int(self.vblank))
        total_lines = ir_h + vbl
        shut_lines = max(64, min(total_lines - 12, int(round(total_lines * frac))))
        try:
            with self._cmd_lock:
                self._tdm_shutter_active = True
                write_mt9m001(b, 0x09, shut_lines)
                if gain_boost and frac < 0.55:
                    base_gain = int(RANGE_PRESETS[self.range_mode]["gain"])
                    write_mt9m001(b, 0x35, min(0x007C, int(round(base_gain * 1.18))))
            return True
        except Exception:
            return False

    def nudge_ir_phase_lines(self, delta_lines: int) -> bool:
        """Apply a single-frame `MT9M001 Reg 0x06` (VBlank) phase shift (verified live: +260 lines = +8.3 ms, 0 drops!)."""
        b = self._b
        if b is None:
            return False
        delta = max(0, min(320, int(delta_lines)))
        if delta == 0:
            return True
        base_vbl = self._orig_vblank_hw if self._orig_vblank_hw is not None else max(4, int(self.vblank))
        frame_wait_s = max(0.014, min(0.042, 1.0 / max(self._depth_fps, 25.0)))
        try:
            with self._cmd_lock:
                write_mt9m001(b, 0x06, base_vbl + delta)
            time.sleep(frame_wait_s)
            with self._cmd_lock:
                write_mt9m001(b, 0x06, base_vbl)
            return True
        except Exception:
            return False

    def _record_stream_error(self, err: KinectError) -> None:
        with self._lock:
            if self.last_error is None:
                self.last_error = err

    def _wait_for_reenum(
        self,
        initial_settle_s: float = 2.5,
        max_total_s: float = 7.0,
        poll_s: float = 0.25,
    ) -> bool:
        """Adaptive USB re-enumeration wait after `OP 0x06(4)` soft-reboot (handles slow Model 1414 / xHCI hosts)."""
        t0 = time.perf_counter()
        if initial_settle_s > 0.0:
            time.sleep(initial_settle_s)
        deadline = t0 + max(float(max_total_s), float(initial_settle_s))
        while True:
            try:
                devs = list_kinect_devices()
            except Exception:
                devs = []
            matched = False
            if devs:
                if self.serial:
                    matched = any(
                        str(d.get("serial") or "") == str(self.serial)
                        and d.get("status", "ok") == "ok"
                        for d in devs
                    )
                elif self.bus is not None:
                    matched = any(
                        int(d.get("bus", -1)) == int(self.bus)
                        and (self.address is None or int(d.get("address", -1)) == int(self.address))
                        and d.get("status", "ok") == "ok"
                        for d in devs
                    )
                    if not matched and self.address is not None:
                        # USB soft-reboot may assign a new address on the same bus
                        matched = any(
                            int(d.get("bus", -1)) == int(self.bus)
                            and d.get("status", "ok") == "ok"
                            for d in devs
                        )
                else:
                    ready = [d for d in devs if d.get("status", "ok") == "ok"]
                    matched = len(ready) > self.device_index
            if matched:
                time.sleep(0.20)
                return True
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                return False
            time.sleep(min(float(poll_s), rem))

    def start(self) -> None:
        self._open()
        self._guard_evt.clear()
        self._guard = threading.Thread(target=self._watch, name="KinectWatch", daemon=True)
        self._guard.start()

    def _where(self) -> str:
        return f"Kinect {self.kinect_model} on bus {self.bus}, address {self.address}" if self.bus is not None else f"Kinect {self.device_index}"

    def _silent(self, now: float) -> str | None:
        """Why this connection will deliver no more pictures, or None if all is well."""
        if self._thread is None or not self._thread.is_alive():
            return "the USB thread has ended"
        for on, ep, name in ((self.stream_rgb, 0x81, "color"), (self.stream_depth, 0x82, "depth")):
            at = self._came_at.get(ep)
            if on and at is not None and now - at > _SILENCE_S:
                return f"no {name} picture for {now - at:.1f} s"
        return None

    def _watch(self) -> None:
        """A connection that has delivered pictures and falls silent is opened again. Whoever uses this object only sees a pause."""
        delivered, back_at, in_a_row = False, -1e9, 0
        while not self._guard_evt.wait(0.25):
            now = time.perf_counter()
            delivered = delivered or bool(self._came_at)
            if not delivered:                                     # never any picture: `last_error` tells the user what is missing
                continue
            why = self._silent(now)
            if why is None and not self._came_at and now - self._stream_start_ts > 8.0:
                why = "no picture since it was connected again"
            if why is None:
                continue
            in_a_row = in_a_row + 1 if now - back_at < 30.0 else 0
            if in_a_row and self._guard_evt.wait(min(2.0**in_a_row, 30.0)):      # it does not hold: give it more rest every time
                return
            t0, wait, laser = time.perf_counter(), 0.5, self._laser_enabled
            print(f"[Kinect] {self._where()}: {why}, connecting again", file=sys.stderr, flush=True)
            self.healing = why
            first = True
            while not self._guard_evt.is_set():
                try:
                    if first:
                        self._halt()
                    first = False
                    self._open()
                    if not laser:
                        self.set_ir_laser(False)
                    break
                except Exception as exc:                          # unplugged, or not ready yet
                    first = False
                    print(f"[Kinect] {self._where()}: {getattr(exc, 'detail', None) or exc}; next try in {wait:.1f} s", file=sys.stderr, flush=True)
                    self._guard_evt.wait(wait)
                    wait = min(2.0 * wait, 5.0)
            self.healing = None
            if not self._guard_evt.is_set():
                self.restarts += 1
                back_at = time.perf_counter()
                print(f"[Kinect] {self._where()}: back after {time.perf_counter() - t0:.1f} s", file=sys.stderr, flush=True)

    def _open(self) -> None:
        self.last_error = None
        self._came_at = {}
        self._chip_clock = self._usb_clock = None                 # the chip may have started anew
        for attempt in range(3):
            self._b = KinectIsoBench(
                device_index=self.device_index,
                bus=self.bus,
                **({"port": self._port} if self._port is not None else {"address": self.address}),
                serial=self.serial,
            )
            b = self._b
            if getattr(b, "port", None):                          # where it is plugged in: after a reset it has a new address, and serial numbers may be all zeros
                self._port, self.bus, self.address = b.port, b.bus, b.address
            try:
                self._start_opened_device(b)
                return
            except KinectError as exc:
                if attempt < 2 and exc.code == "KINECT_PROTOCOL_DESYNC":
                    # A fresh connection is enough. Never restart the chip (command 0x06) here: restarting one while it streamed was
                    # followed by a Windows blue screen (0xB8, a driver fault).
                    try:
                        b.close()
                    except Exception:
                        pass
                    self._b = None
                    time.sleep(0.3 * (attempt + 1))
                    continue
                # Auto-recover ONCE from PS1080 0x000D emitter safety latch via safe soft-reboot OP 0x06(4)!
                if attempt == 0 and exc.code == "KINECT_EMITTER_LATCH" and self.healing is None:      # only when the user connects, never by itself
                    try:
                        b.send_cmd(0x06, struct.pack("<H", 4))
                    except Exception:
                        pass
                    try:
                        b.close()
                    except Exception:
                        pass
                    self._b = None
                    self._wait_for_reenum(initial_settle_s=2.5, max_total_s=7.0)
                    continue
                try:
                    b.close()
                except Exception:
                    pass
                self._b = None
                raise
            except Exception:
                try:
                    b.close()
                except Exception:
                    pass
                self._b = None
                raise

    def _start_opened_device(self, b: KinectIsoBench) -> None:
        ver_info = b.get_version()
        self.kinect_model = str(ver_info.get("model", "unknown"))
        self._orig_pll = 0x00040013
        self._orig_cdiv = 4
        # Model 1414 FIXED_PARAMS[29] uses RGB_DIV=5 (48 MHz for MT9M112) vs Model 1473 RGB_DIV=10 (24 MHz for MT9M114)!
        self._orig_rdiv = 5 if self.kinect_model == "1414" else 10
        self._orig_idiv = 5
        self._orig_hblank = 19

        # Auto-detect Stock Microsoft ISO firmware vs Modded Kononect `bulk_3072_v3` / `bulk_3072_v4_multisync`!
        ep_info = b.get_endpoint_transports()
        t81, m81 = ep_info.get(0x81, ("bulk", 512))
        t82, m82 = ep_info.get(0x82, (t81, m81))
        self.transport = "iso" if (t81 == "iso" or t82 == "iso") else "bulk"
        self.ep_max_pkt = {0x81: int(m81), 0x82: int(m82)}

        # Probe `bulk_3072_v4_multisync` custom Opcode 0x1A (unlock_req=0; safe read-only NACK on v3/stock)
        self.fw_multisync_supported = False
        self.fw_multisync_version = 0
        self._fw_sync_active_mode = FW_SYNC_MODE_OFF
        self._fw_sync_cfg = None
        if self.transport == "bulk":
            try:
                err_ms, body_ms = b.send_cmd(FW_SYNC_OP_STATUS, b"")
                st_ms = parse_fw_sync_status(body_ms) if err_ms == 0 else None
                if st_ms is not None:
                    self.fw_multisync_supported = True
                    self.fw_multisync_version = int(st_ms["version"])
                    if st_ms["mode"] != FW_SYNC_MODE_OFF:
                        # Cleanly restore stock pass-through (mode=0) if a previous process crashed while TDM-gated!
                        b.send_cmd(FW_SYNC_OP_CONFIG, struct.pack("<6H", 0, 0x03FF, 0, 0, 0, 1))
                    self._pace, self._pace_lines = None, None
                    if self.fw_multisync_version >= 5:        # time stamps on; no pace left over from an earlier program
                        b.send_cmd(FW_SET_PACE, struct.pack("<8H", 1, 0, 0, 0, 0, 0, 0, 0))
            except Exception:
                self.fw_multisync_supported = False

        # Probe DEBUG_PARAMS unlock safely: read_ahb() returns -1 (does NOT raise!) on NACK_INVALID_COMMAND!
        try:
            raw_pll = read_ahb(b, 0x2A00141C)
            if raw_pll >= 0 and (raw_pll & 0xFFFF) <= 0x40:
                self._cur_n = raw_pll & 0xFFFF
                self.debug_unlocked = True
            else:
                self._cur_n = 0x13
                self.debug_unlocked = False
        except Exception:
            self._cur_n = 0x13
            self.debug_unlocked = False

        # Save true factory clock dividers when starting cleanly at stock 240 MHz PLL (N=0x13)
        if self.debug_unlocked and self._cur_n == 0x13:
            cdiv_hw = read_ahb(b, 0x2A001400)
            rdiv_hw = read_ahb(b, 0x2A001404)
            idiv_hw = read_ahb(b, 0x2A001408)
            if 1 <= cdiv_hw <= 32:
                self._orig_cdiv = cdiv_hw
            if 1 <= rdiv_hw <= 32:
                self._orig_rdiv = rdiv_hw
            if 1 <= idiv_hw <= 32:
                self._orig_idiv = idiv_hw

        # Fall back cleanly to Stock 30 Hz ISO / 240 MHz clock mode whenever hardware is stock ISO, locked, or 240 MHz.
        # Optical Near / Ultra Near Mode only requires DEBUG_PARAMS (I2C unlock) + Depth stream — NOT PLL overclocking!
        self.stock_mode = (self.transport == "iso") or (not self.debug_unlocked) or (self.pll_mhz <= 240)
        self.is_modded_firmware = bool(self.transport == "bulk" or self.debug_unlocked)
        if self.enable_microphone:
            try:
                from kononect.audio_mic import ensure_kinect_microphone_ready

                self.mic_status = ensure_kinect_microphone_ready(
                    device_index=self.device_index,
                    auto_fetch=False,
                    verbose=False,
                )
            except Exception:
                self.mic_status = None
        if self.indicate_modded_led:
            try:
                from kononect.led import KinectLedController, LedMode

                if self._led_ctrl is None:
                    self._led_ctrl = KinectLedController(device_index=self.device_index)
                target_led = LedMode.BLINK_YELLOW if self.is_modded_firmware else LedMode.SOLID_GREEN
                if self._led_ctrl.start_mode(target_led, restore_on_stop=LedMode.SOLID_GREEN):
                    self._led_last_hb_ts = -1e9
                    self._led_frame_seq = 0
                    self._led_ctrl.enable_watchdog(
                        timeout_s=self.led_watchdog_timeout_s,
                        modded_mode=self.is_modded_firmware,
                    )
                else:
                    self._led_ctrl = None
            except Exception:
                self._led_ctrl = None
        self.near_mode_supported = bool(self.debug_unlocked and self.stream_depth)
        if not self.near_mode_supported:
            self.range_mode = "normal"
            self._active_dcol = 0
            self._active_lut = self._luts["normal"]
        else:
            if self.range_mode not in RANGE_PRESETS:
                self.range_mode = "normal"
            self._active_dcol = int(RANGE_PRESETS[self.range_mode]["dcol"])
            self._active_lut = self._luts[self.range_mode]
        if self.stock_mode:
            self.depth_height = 480
            self.rgb_width = 640
            self.rgb_height = 480
            if self.transport == "iso" or (not _HAS_FAST_CODEC):
                # Raw Bayer8 (9.2 MB/s) + Raw 11-bit (12.7 MB/s) fits stock ISO budget & decodes in <1 ms!
                self.rgb_compressed = False
                self.depth_compressed = False

        # If recovering from an ungraceful previous exit while still overclocked, safely ramp down to 240 MHz first
        # so RGB CMOS phase lock and IR laser ignition ALWAYS happen at stock clocks!
        if self.debug_unlocked and self._cur_n > 0x13:
            b.write_reg(0x0005, 0x0000)
            b.write_reg(0x0006, 0x0000)
            is_1414_rec = self.kinect_model == "1414"
            if not is_1414_rec:
                write_ahb(b, 0x2A001404, 15)
            write_ahb(b, 0x2A001408, 8)
            write_ahb(b, 0x2A001400, 6)
            for n in range(self._cur_n - 1, 0x12, -1):
                self._set_pll(n)
                if is_1414_rec:
                    write_ahb(b, 0x2A001404, compute_1414_rgb_div_for_pll((n + 1) * 12))
            write_ahb(b, 0x2A001404, self._orig_rdiv)
            write_ahb(b, 0x2A001408, self._orig_idiv)
            write_ahb(b, 0x2A001400, self._orig_cdiv)

        # Start requested Depth / RGB streams at stock 240 MHz FIRST so IR laser ignites cleanly and RGB CMOS locks at stock clock!
        b.write_reg(0x0005, 0x0000)
        b.write_reg(0x0006, 0x0000)
        if self.stream_depth:
            b.write_reg(0x0012, 0x0001 if self.depth_compressed else 0x0003)
            b.write_reg(0x0013, 0x0001)  # 640x480 VGA
            b.write_reg(0x0014, 0x001E)  # 30 Hz nominal
            err_d = b.write_reg(0x0006, 0x0002)  # Depth ON
            if err_d == 0x000D:
                # Transient PS1080 NACK_NOT_READY backoff retries before escalating to KINECT_EMITTER_LATCH soft-reboot
                for retry_s in (0.15, 0.35):
                    time.sleep(retry_s)
                    err_d = b.write_reg(0x0006, 0x0002)
                    if err_d != 0x000D:
                        break
            if err_d != 0:
                raise diagnose_ps1080_protocol_error(0x03, err_code=err_d, reason="failed to enable Depth stream (0x0006=2)")
        if self.stream_rgb:
            b.write_reg(0x000C, 0x0000)  # Bayer 8-bit wake FIRST (required after soft reset so RGB CMOS phase locks!)
            b.write_reg(0x000D, 0x0001)  # 640x480 VGA
            b.write_reg(0x000E, 0x001E)  # 30 Hz nominal
            err_r = b.write_reg(0x0005, 0x0001)  # RGB ON
            if err_r != 0:
                raise diagnose_ps1080_protocol_error(0x03, err_code=err_r, reason="failed to enable RGB stream (0x0005=1)")
        time.sleep(0.14)

        # Auto-detect onboard RGB CMOS sensor: MT9M114 (Model 1473, ID 0x2481) vs MT9M112 (Model 1414, ID 0x148C)!
        if self.stream_rgb:
            if self.debug_unlocked:
                self.rgb_sensor, self.rgb_sensor_id = detect_rgb_cmos_sensor(b, kinect_model=self.kinect_model)
            if self.rgb_sensor == "UNKNOWN" and self.kinect_model == "1414":
                self.rgb_sensor = "MT9M112"
            elif self.rgb_sensor == "UNKNOWN" and self.kinect_model == "1473":
                self.rgb_sensor = "MT9M114"
            if self.rgb_sensor == "MT9M112" and (self.rgb_width < 640 or self.rgb_height < 480):
                self.rgb_width = 640
                self.rgb_height = 480

        # Apply Model 1414 (PS1080 + MT9M112) safe RGB/CPU clock & uncompressed Bayer policy BEFORE 0x000C=1 / PLL ramp!
        self._is_1414_mt9m112 = (self.kinect_model == "1414") or (self.rgb_sensor == "MT9M112")
        if self._is_1414_mt9m112 and self.debug_unlocked and not self.stock_mode:
            self.pll_mhz, self.cpu_div, self.ir_div, self.rgb_div, self.rgb_compressed = compute_1414_safe_clocks(
                self.pll_mhz,
                self.cpu_div,
                self.ir_div,
                self.rgb_div,
                self.rgb_compressed,
                depth_compressed=self.depth_compressed,
            )
            # Keep MT9M001 HBlank at datasheet minimum >= 9 (Depth16Z ~55.5 FPS) or >= 120 (Raw 11-bit ~38 FPS)
            min_hb = 9 if self.depth_compressed else 120
            if self.hblank < min_hb:
                self.hblank = min_hb

        self._bayer8z_stride2_active = False
        self._bayer8z_expand_7bit_active = False
        self._depth_wide_cols_640_active = False
        self._depth_silicon_tune_active = False
        self._orig_ps1080_depth_regs = {}
        # Unlock PS1080 rightmost 8 hardware-clipped depth columns (0x2A0038B0: stock 0x02770000 [631] -> 0x027F0000 [639]).
        # Must be written AFTER 0x0006=2 (which resets 0x2A0038B0 to 631); recovers +4..+8 clean right-edge columns (0.0% outliers)!
        if self.debug_unlocked and self.stream_depth:
            try:
                reg_38b0 = read_ahb(b, 0x2A0038B0)
                if reg_38b0 == 0x02770000:
                    write_ahb(b, 0x2A0038B0, 0x027F0000)
                    if read_ahb(b, 0x2A0038B0) == 0x027F0000:
                        self._depth_wide_cols_640_active = True
            except Exception:
                self._depth_wide_cols_640_active = False

            # Onboard PS1080 PRIME_PROCESSOR silicon depth correlator & hardware hole-filter tuning (AFTER 0x0006=2!):
            # Pass 114 live A-B-A verified on PS1080A6: paired with MT9M001 optical shutter integration (`max_signal`),
            # recovers +15,080..+56,800 real physical pixels over factory stock (normal 89.5%, near 89.2%, BlackShelf +7.6%)
            # at 99.4-99.6% cleanliness (0.1% outliers, 0.0 mm bias, -14%..-21% lower temporal noise, 0 ms host latency!).
            # Guarded by exact factory register signatures & cleanly restored on stop().
            if self.depth_silicon_tune:
                try:
                    n_applied = 0
                    for addr, expected, patched in (
                        (0x2A003820, 0x00001051, 0x00001001),  # Clear overly strict correlator gate bits 4 & 6
                        (0x2A00382C, 0x01FF35FF, 0x00408040),  # Relax low-contrast black-surface speckle cost ceiling
                        (0x2A003834, 0x00FE32FE, 0x00FE80FE),  # Relax secondary correlator cost ratio (keep 0xFE bytes!)
                        (0x2A003958, 0x00050080, 0x000F00F0),  # Relax onboard post-filter dark-surface acceptance
                    ):
                        cur = read_ahb(b, addr)
                        if cur == expected:
                            self._orig_ps1080_depth_regs[addr] = cur
                            write_ahb(b, addr, patched)
                            if read_ahb(b, addr) == patched:
                                n_applied += 1
                    cur_3c20 = read_ahb(b, 0x2A003C20)
                    if cur_3c20 >= 0 and (cur_3c20 & 0x0FFF) == 0x0303:
                        self._orig_ps1080_depth_regs[0x2A003C20] = cur_3c20
                        p_3c20 = (cur_3c20 & 0xFFFF0000) | 0x0F03  # Enable hardware hole/post-filter passes bits 10 & 11
                        write_ahb(b, 0x2A003C20, p_3c20)
                        if read_ahb(b, 0x2A003C20) == p_3c20:
                            n_applied += 1
                    self._depth_silicon_tune_active = (n_applied >= 3)
                except Exception:
                    self._depth_silicon_tune_active = False
        if self.stream_rgb and self.rgb_compressed:
            b.write_reg(0x0005, 0x0000)
            b.write_reg(0x000C, 0x0001)
            # Undocumented PS1080 0x2A003C14 bits[2:0]=1 (0x0581): true 2-channel Bayer stride-2 [0,1,0,1] lossless 8Z!
            # Cuts compressed Bayer8Z frame size by -7.9% vs stock UYVY [0,1,2,1] (0x0582) with 100% lossless parity!
            # CRITICAL: ALWAYS modify 0x2A003C14 while stream 0x0005 is OFF and NEVER zero bits[11:10] (0x0C00)!
            if self.debug_unlocked and not self.stock_mode and self.rgb_bayer8z_stride2:
                try:
                    reg_3c14 = read_ahb(b, 0x2A003C14)
                    if reg_3c14 >= 0 and (reg_3c14 & 0x0007) == 2 and (reg_3c14 & 0x0C00) != 0:
                        write_ahb(b, 0x2A003C14, (reg_3c14 & ~0x0007) | 0x0001)
                        rb_3c14 = read_ahb(b, 0x2A003C14)
                        if rb_3c14 >= 0 and (rb_3c14 & 0x0007) == 1:
                            self._bayer8z_stride2_active = True
                except Exception:
                    self._bayer8z_stride2_active = False
            b.write_reg(0x0005, 0x0001)
            time.sleep(0.08)

        # Restore factory MT9M001 vertical framing & blanking on debug-unlocked stock-clock sessions (240 MHz / ISO),
        # while still honoring the requested Optical Range Mode (`normal` / `near` / `ultra_near`)!
        if self.debug_unlocked and self.stock_mode and self.stream_depth:
            try:
                write_mt9m001(b, 0x01, 36)
                write_mt9m001(b, 0x03, 975)
                write_mt9m001(b, 0x05, self._orig_hblank)
                write_mt9m001(b, 0x06, 74)
                if not self._apply_range_mode_hw(self.range_mode) and self.range_mode != "normal":
                    self.range_mode = "normal"
                    self._active_dcol = 0
                    self._active_lut = self._luts["normal"]
            except Exception:
                self.range_mode = "normal"
                self._active_dcol = 0
                self._active_lut = self._luts["normal"]

        # Overclock / MT9M114 VBlank / MT9M001 Near Mode — ONLY on debug-unlocked non-stock modded Kinects!
        if self.debug_unlocked and not self.stock_mode:
            if self.stream_rgb and self.rgb_sensor == "MT9M114" and (
                self.rgb_height < 480 or self.rgb_width < 640 or self.rgb_frame_lines < 676
            ):
                write_mt9m114(b, 0x098E, 0x0000)
                if self.rgb_height < 480 or self.rgb_width < 640:
                    write_mt9m114(b, 0xC834, 0x0331)
                    write_mt9m114(b, 0xC800, 0)
                    write_mt9m114(b, 0xC804, self.rgb_height * 2 + 13)
                    if self.rgb_width == 320:
                        write_mt9m114(b, 0xC802, 320)
                        write_mt9m114(b, 0xC806, 320 + 653)
                    else:
                        write_mt9m114(b, 0xC802, 0)
                        write_mt9m114(b, 0xC806, 0x050D)
                    write_mt9m114(b, 0xC858, self.rgb_width)
                    write_mt9m114(b, 0xC85A, self.rgb_height)
                    write_mt9m114(b, 0xC868, self.rgb_width)
                    write_mt9m114(b, 0xC86A, self.rgb_height)
                    fps_q88 = 0x7800
                else:
                    fps_24_f = 24_000_000.0 / float(max(self.rgb_frame_lines, 490) * 1182)
                    fps_q88 = max(0x1E00, min(0x7800, int(round(fps_24_f * 256.0))))
                write_mt9m114(b, 0xC814, 1182)
                write_mt9m114(b, 0xC812, self.rgb_frame_lines)
                write_mt9m114(b, 0xC886, 0x0580)
                write_mt9m114(b, 0xC88C, fps_q88)
                write_mt9m114(b, 0xC88E, fps_q88)
                mt9m114_set_state(b, 0x28)
                time.sleep(0.08)

            # MT9M114 CMOS Bayer pre-conditioning (Model 1473, AFTER SET_STATE(0x28) at stock 24 MHz EXTCLK!):
            # Halves the 18-point hardware sRGB gamma tables (0xBC0C..0xBC1C bright & 0xBC1E..0xBC2E low-light) to
            # perceptual 7-bit sRGB (0..127) before PS1080 8Z -> cuts Bayer8Z USB traffic by -21.8% (236 -> 185 KB/frame)
            # at 33.1 dB PSNR, expanded back to full 0..255 with zero extra latency inside rs_decode_bayer8z_s2!
            if self.stream_rgb and self.rgb_sensor == "MT9M114":
                try:
                    write_mt9m114(b, 0x098E, 0x0000)
                    cur_br = [read_mt9m114(b, 0xBC0C + 2 * k) for k in range(9)]
                    cur_ll = [read_mt9m114(b, 0xBC1E + 2 * k) for k in range(9)]
                    valid_tbl = all(0 <= w <= 0xFFFF for w in cur_br) and all(0 <= w <= 0xFFFF for w in cur_ll)
                    top_br_hi = (cur_br[8] >> 8) & 0xFF if valid_tbl else 0
                    already_halved = valid_tbl and (0x68 <= top_br_hi <= 0x88)
                    is_full_stock = valid_tbl and (top_br_hi >= 0xE0)
                    if self.rgb_compressed and self.rgb_precondition_7bit and self._bayer8z_stride2_active and (is_full_stock or already_halved):
                        base_br = list(_MT9M114_STOCK_GAMMA_BR) if already_halved else cur_br
                        base_ll = list(_MT9M114_STOCK_GAMMA_LL) if already_halved else cur_ll
                        self._orig_mt9m114_gamma_br = base_br
                        self._orig_mt9m114_gamma_ll = base_ll
                        for k, w in enumerate(base_br):
                            write_mt9m114(b, 0xBC0C + 2 * k, (((w >> 8) & 0xFF) >> 1) << 8 | ((w & 0xFF) >> 1))
                        for k, w in enumerate(base_ll):
                            write_mt9m114(b, 0xBC1E + 2 * k, (((w >> 8) & 0xFF) >> 1) << 8 | ((w & 0xFF) >> 1))
                        rb_chk = read_mt9m114(b, 0xBC1C)
                        if rb_chk >= 0 and (0x68 <= ((rb_chk >> 8) & 0xFF) <= 0x88):
                            self._bayer8z_expand_7bit_active = True
                    elif already_halved:
                        # Cleanly heal full 8-bit sRGB LUT if a previous run exited abruptly while 7-bit pre-conditioned!
                        for k, w in enumerate(_MT9M114_STOCK_GAMMA_BR):
                            write_mt9m114(b, 0xBC0C + 2 * k, w)
                        for k, w in enumerate(_MT9M114_STOCK_GAMMA_LL):
                            write_mt9m114(b, 0xBC1E + 2 * k, w)
                except Exception:
                    self._bayer8z_expand_7bit_active = False

            # Configure MT9M001 IR sensor I2C registers at stock 60 MHz CPU clock BEFORE PLL overclock for 100% ACK!
            if self.stream_depth:
                write_mt9m001(b, 0x01, 36)
                write_mt9m001(b, 0x05, self.hblank)
                write_mt9m001(b, 0x06, self.vblank)
                if not self._apply_range_mode_hw(self.range_mode) and self.range_mode != "normal":
                    self.range_mode = "normal"
                    self._active_dcol = 0
                    self._active_lut = self._luts["normal"]

            target_n = (self.pll_mhz // 12) - 1
            safe_ramp_cdiv = max(self.cpu_div, 6)
            write_ahb(b, 0x2A001400, safe_ramp_cdiv)
            write_ahb(b, 0x2A001408, 8)
            if not self._is_1414_mt9m112:
                # Model 1473 (MT9M114, 24 MHz stock) uses safe RGB_DIV=15 during PLL ramp
                write_ahb(b, 0x2A001404, 15)
            if target_n > self._cur_n:
                for n in range(self._cur_n + 1, target_n + 1):
                    if self._is_1414_mt9m112:
                        # Step MT9M112 RGB_DIV smoothly on each 12 MHz hop so EXTCLK stays in 44..51 MHz (never 16 MHz!)
                        write_ahb(b, 0x2A001404, compute_1414_rgb_div_for_pll((n + 1) * 12))
                    self._set_pll(n)
            elif target_n < self._cur_n:
                for n in range(self._cur_n - 1, target_n - 1, -1):
                    self._set_pll(n)
                    if self._is_1414_mt9m112:
                        write_ahb(b, 0x2A001404, compute_1414_rgb_div_for_pll((n + 1) * 12))

            write_ahb(b, 0x2A001400, self.cpu_div)
            write_ahb(b, 0x2A001404, self.rgb_div)
            write_ahb(b, 0x2A001408, self.ir_div)
            if self.stream_depth and self._init_depth_height < 480:
                # Start EP2 draining at 480 rows first, then hot-switch ROI on the live USB thread (~17 ms, 0 FIFO overrun!)
                self.depth_height = 480
                self._pending_depth_h = self._init_depth_height

        self._stop_evt.clear()
        self._stream_start_ts = time.perf_counter()
        self._decode_thread = threading.Thread(target=self._decode_loop, name="KinectTurboDecode", daemon=True)
        self._decode_thread.start()
        cap_target = self._capture_loop_iso if self.transport == "iso" else self._capture_loop
        cap_name = "KinectStockIso" if self.transport == "iso" else "KinectTurboBulk"
        self._thread = threading.Thread(target=cap_target, name=cap_name, daemon=True)
        self._thread.start()

    def capture_diagnostics(self) -> dict[str, object]:
        """Return active hardware clocks, compression flags, codec backend, and packet-loss telemetry."""
        with self._lock:
            rgb_fps = float(self._rgb_fps)
            dep_fps = float(self._depth_fps)
            rgb_lost = int(self._rgb_lost)
            dep_lost = int(self._depth_lost)
        return {
            "kinect_model": self.kinect_model,
            "rgb_sensor": self.rgb_sensor,
            "transport": self.transport,
            "stock_mode": bool(self.stock_mode),
            "fw_multisync_supported": bool(self.fw_multisync_supported),
            "fw_multisync_version": int(self.fw_multisync_version),
            "pll_mhz": int(self.pll_mhz),
            "cpu_div": int(self.cpu_div),
            "ir_div": int(self.ir_div),
            "rgb_div": int(self.rgb_div),
            "hblank": int(self.hblank),
            "vblank": int(self.vblank),
            "rgb_compressed": bool(self.rgb_compressed),
            "rgb_bayer8z_stride2": bool(self._bayer8z_stride2_active),
            "rgb_precondition_7bit": bool(self._bayer8z_expand_7bit_active),
            "depth_wide_cols_640": bool(getattr(self, "_depth_wide_cols_640_active", False)),
            "depth_silicon_tune": bool(getattr(self, "_depth_silicon_tune_active", False)),
            "depth_compressed": bool(self.depth_compressed),
            "codec_backend": FAST_CODEC_BACKEND,
            "no_numba_clamped": bool(self._no_numba_clamped),
            "rgb_fps": round(rgb_fps, 2),
            "depth_fps": round(dep_fps, 2),
            "rgb_lost": rgb_lost,
            "depth_lost": dep_lost,
        }

    def set_led_api_connected(self, connected: bool) -> None:
        """O(1) lock-free update of API / Amethyst connection status for the Kinect front LED watchdog."""
        self._led_api_connected = bool(connected)
        led = self._led_ctrl
        if led is not None:
            led.feed_heartbeat(api_connected=self._led_api_connected, frame_seq=self._led_frame_seq)

    def _stamp(self, raw: bytes, now: float, st: dict) -> float | None:
        """When the chip began this frame, in `time.perf_counter()` time. None until that is understood.

        Only steady differences matter to the caller, so it does not hurt that the first packet arrives late.

        `raw`: bytes 8-11 of the frame's first packet, the chip's clock in color frames and zero in depth frames.
        """
        from kononect.multikonnect.device_clock import DeviceClock, FrameRhythm

        if self._chip_clock is None:
            self._chip_clock = DeviceClock()
        if self.fw_multisync_version >= 5 and st["magic_hi"] == 0x70 and any(raw):
            # Firmware v5 stamps depth pictures with the USB frame clock: 14 bits, 125 us, one clock for all Kinects on a controller
            if self._usb_clock is None:
                self._usb_clock = DeviceClock(14)
            return self._usb_clock.observe(int.from_bytes(raw[:2], "little"), now)
        rhythm = st.get("rhythm")
        if rhythm is None:
            rhythm = st["rhythm"] = FrameRhythm()
        by_number = rhythm.began(now, st["lost"])
        ticks = int.from_bytes(raw, "little")
        stamped = self._chip_clock.observe(ticks, now) if ticks else None
        return by_number if stamped is None else stamped

    def _submit_frame_buf(self, ep: int, st: dict, now: float) -> None:
        """Zero-copy handoff of assembled bytearray from USB thread to `_decode_loop` + rolling 30-frame FPS."""
        self._came_at[ep] = now
        led = self._led_ctrl
        if led is not None and (now - self._led_last_hb_ts) >= 0.25:
            self._led_last_hb_ts = now
            self._led_frame_seq += 1
            led.feed_heartbeat(api_connected=self._led_api_connected, frame_seq=self._led_frame_seq)
        win = st["ts_win"]
        win.append(now)
        if not isinstance(win, deque) and len(win) > 30:
            del win[:-30]
        fps = (len(win) - 1) / (win[-1] - win[0]) if len(win) >= 2 and win[-1] > win[0] else 0.0
        ready_buf = st["cur"]
        # Consumers take a frame's time to be its usual arrival. The chip knows its start, without the jitter of USB; the
        # transfer usually takes the same time (about 21 ms for color, 9 ms for depth).
        sof = st.get("sof_at")
        st["sof_at"] = None
        if sof is not None and 0.0 <= now - sof < 0.2:
            usual = st.get("transfer_s", now - sof)
            usual += min(max(0.1 * (now - sof - usual), -2e-4), 2e-4)      # follows the median, not single late ones
            st["transfer_s"] = usual
            now = sof + usual
        st.setdefault("at_win", deque(maxlen=30)).append(now)
        with self._decode_cond:
            if ep == 0x81:
                prev = self._pending_rgb
                self._pending_rgb = (ready_buf, now, fps, st["lost"])
                if prev is not None and isinstance(prev[0], bytearray) and len(self._free_rgb_bufs) < 3:
                    self._free_rgb_bufs.append(prev[0])
                nxt = self._free_rgb_bufs.pop() if self._free_rgb_bufs else bytearray()
            else:
                prev = self._pending_depth
                self._pending_depth = (ready_buf, now, fps, st["lost"])
                if prev is not None and isinstance(prev[0], bytearray) and len(self._free_dep_bufs) < 3:
                    self._free_dep_bufs.append(prev[0])
                nxt = self._free_dep_bufs.pop() if self._free_dep_bufs else bytearray()
            self._decode_cond.notify()
        try:
            nxt.clear()
        except BufferError:
            # Defensive fallback if a consumer briefly held a memoryview/frombuffer export on a recycled buffer
            nxt = bytearray()
        st["cur"] = nxt

    def _feed_rb_bytes(
        self,
        ep: int,
        st: dict,
        raw: bytes | bytearray,
        now: float,
        is_iso_packet: bool = False,
        raw_start: int = 0,
        raw_len: int | None = None,
    ) -> None:
        """Assemble PS1080 `RB` framing (`0x81/0x82/0x85` RGB, `0x71/0x72/0x75` Depth) from BULK or ISO transfers."""
        st["xfers"] += 1
        end_in = len(raw) if raw_len is None else (raw_start + raw_len)
        carry: bytearray = st["carry"]
        using_carry = False
        if is_iso_packet:
            if carry:
                carry.clear()
            buf_in: bytes | bytearray = raw
            off = raw_start
            al = end_in
        elif carry:
            if raw_start == 0 and end_in == len(raw):
                carry.extend(raw)
            else:
                with memoryview(raw) as mv_r:
                    with mv_r[raw_start:end_in] as sl_r:
                        carry.extend(sl_r)
            buf_in = carry
            off = 0
            al = len(carry)
            using_carry = True
        else:
            buf_in = raw
            off = raw_start
            al = end_in
        mhi = st["magic_hi"]
        rem_start = al
        with memoryview(buf_in) as mv_in:
            while off + 12 <= al:
                if buf_in[off] == 0x52 and buf_in[off + 1] == 0x42:
                    fl = buf_in[off + 3]
                    sub = fl & 0x0F
                    if (fl & 0xF0) == mhi and (sub == 2 or sub == 1 or sub == 5):
                        plen = (buf_in[off + 6] << 8) | buf_in[off + 7]
                        if plen < 12 or plen > 3072:
                            off += 2
                            continue
                        if off + plen > al:
                            rem_start = off
                            break
                        seq = buf_in[off + 5]
                        if st["last_seq"] >= 0 and st["xfers"] > 4 and ((st["last_seq"] + 1) & 0xFF) != seq:
                            st["lost"] += (seq - st["last_seq"] - 1) & 0xFF
                            # On cropped ROI (<480 rows), PS1080 omits the EOF packet slot so seq jumps at the NEXT sub==1;
                            # only mid-frame (sub != 1) sequence gaps indicate actual missing payload inside the current frame!
                            if sub != 1 or self.depth_height >= 480 or ep != 0x82:
                                st["corrupt"] = True
                        st["last_seq"] = seq
                        with mv_in[off + 12 : off + plen] as payload:
                            if sub == 2:
                                if st["in_f"]:
                                    st["cur"].extend(payload)
                            elif sub == 1:
                                if (
                                    ep == 0x82
                                    and self.depth_height < 480
                                    and st["in_f"]
                                    and not st.get("corrupt", False)
                                    and len(st["cur"]) >= 1000
                                ):
                                    self._submit_frame_buf(0x82, st, now)
                                elif (
                                    ep == 0x81
                                    and (self.rgb_height < 480 or self.rgb_width < 640)
                                    and st["in_f"]
                                    and not st.get("corrupt", False)
                                    and len(st["cur"]) >= (self.rgb_width * self.rgb_height // 2)
                                ):
                                    self._submit_frame_buf(0x81, st, now)
                                cur_b = st["cur"]
                                cur_b.clear()
                                cur_b.extend(payload)
                                st["in_f"] = True
                                st["corrupt"] = False
                                st["sof_at"] = self._stamp(bytes(buf_in[off + 8 : off + 12]), now, st)
                            elif st["in_f"]:  # sub == 5
                                st["cur"].extend(payload)
                                st["in_f"] = False
                                if not st.get("corrupt", False):
                                    self._submit_frame_buf(ep, st, now)
                        off += plen
                        continue
                nxt = buf_in.find(b"RB", off + 1, al)
                if nxt < 0:
                    off = al
                    break
                off = nxt
            if rem_start == al and off < al:
                rem_start = off
        if not is_iso_packet:
            if using_carry:
                if rem_start >= al:
                    carry.clear()
                elif rem_start > 0:
                    del carry[:rem_start]
            elif rem_start < al:
                with memoryview(raw) as mv_rem:
                    with mv_rem[rem_start:al] as sl_rem:
                        carry.extend(sl_rem)

    def _capture_loop_iso(self) -> None:
        """Async USB 2.0 Isochronous capture loop for 100% untouched stock Microsoft Kinect 1414 & 1473 firmware!"""
        assert self._b is not None
        b = self._b
        pkts_per_xfer = 16  # 2 ms (exact multiple of 8 microframes required by Windows WinUSB ISO!)
        num_xfers_per_ep = 16

        ep_state = {
            0x81: {"cur": bytearray(), "carry": bytearray(), "in_f": False, "last_seq": -1, "xfers": 0, "lost": 0, "ts_win": deque(maxlen=30), "magic_hi": 0x80},
            0x82: {"cur": bytearray(), "carry": bytearray(), "in_f": False, "last_seq": -1, "xfers": 0, "lost": 0, "ts_win": deque(maxlen=30), "magic_hi": 0x70},
        }
        active = [0]
        stopping = [False]
        consec_err = [0]
        last_bad_status: list[int | None] = [None]
        buf_map: dict[int, tuple[bytearray, ctypes.Array, ctypes.POINTER(ctypes.c_ubyte)]] = {}
        ep_spare: dict[int, tuple[bytearray, ctypes.Array, ctypes.POINTER(ctypes.c_ubyte)]] = {}

        def on_transfer(xp) -> None:
            x = xp.contents
            now = time.perf_counter()
            ep = x.endpoint
            st = ep_state[ep]
            pkt_sz = self.ep_max_pkt.get(ep, 1920)
            pkt_spans: list[tuple[int, int]] = []
            done_entry = None
            if x.status == LIBUSB_TRANSFER_COMPLETED:
                consec_err[0] = 0
                descs = ctypes.cast(
                    ctypes.addressof(x.iso_packet_desc),
                    ctypes.POINTER(LibusbIsoPacketDesc * x.num_iso_packets),
                ).contents
                for i in range(x.num_iso_packets):
                    alen = descs[i].actual_length
                    if descs[i].status == 0 and alen >= 12:
                        pkt_spans.append((i * pkt_sz, alen))
                if pkt_spans:
                    ptr_val = ctypes.cast(x.buffer, ctypes.c_void_p).value
                    done_entry = buf_map.get(int(ptr_val or 0))
            elif not stopping[0] and x.status != 3:  # Ignore CANCELLED during shutdown
                consec_err[0] += 1
                last_bad_status[0] = int(x.status)
                if x.status == 5 or consec_err[0] >= 12:
                    self._record_stream_error(
                        diagnose_stream_stall(
                            transport="iso",
                            kinect_model=self.kinect_model,
                            stream_rgb=self.stream_rgb,
                            stream_depth=self.stream_depth,
                            got_rgb=(self._rgb_seq > 0),
                            got_depth=(self._depth_seq > 0),
                            elapsed_s=max(0.0, now - self._stream_start_ts),
                            last_transfer_status=int(x.status),
                        )
                    )

            # Swap x.buffer to spare bytearray & re-submit URB immediately -> ZERO ctypes.string_at copies!
            if not stopping[0]:
                if done_entry is not None:
                    spare = ep_spare[ep]
                    x.buffer = spare[2]
                    ep_spare[ep] = done_entry
                rc_re = int(b.lib.libusb_submit_transfer(xp))
                if rc_re != 0:
                    active[0] -= 1
                    if active[0] <= 0:
                        self._record_stream_error(
                            diagnose_libusb_error("libusb_submit_transfer", rc_re, context=f"EP 0x{ep:02X}", transport="iso")
                        )
            else:
                active[0] -= 1

            if done_entry is not None:
                done_ba = done_entry[0]
                for p_off, p_len in pkt_spans:
                    self._feed_rb_bytes(ep, st, done_ba, now, is_iso_packet=True, raw_start=p_off, raw_len=p_len)

        cb_ref = TRANSFER_CB(on_transfer)
        xfers, bufs = [], []
        active_eps: list[int] = []
        if self.stream_rgb:
            active_eps.append(0x81)
        if self.stream_depth:
            active_eps.append(0x82)
        first_submit_err: tuple[int, int] | None = None
        for ep in active_eps:
            pkt_sz = max(512, int(self.ep_max_pkt.get(ep, 1920)))
            tot_sz = pkt_sz * pkts_per_xfer
            # Allocate 1 extra zero-copy spare buffer per EP for lock-free buffer swap on URB completion
            s_ba = bytearray(tot_sz)
            s_arr = (ctypes.c_ubyte * tot_sz).from_buffer(s_ba)
            s_ptr = ctypes.cast(s_arr, ctypes.POINTER(ctypes.c_ubyte))
            s_entry = (s_ba, s_arr, s_ptr)
            bufs.append(s_entry)
            buf_map[ctypes.addressof(s_arr)] = s_entry
            ep_spare[ep] = s_entry
            for _ in range(num_xfers_per_ep):
                ba = bytearray(tot_sz)
                c_arr = (ctypes.c_ubyte * tot_sz).from_buffer(ba)
                c_ptr = ctypes.cast(c_arr, ctypes.POINTER(ctypes.c_ubyte))
                entry = (ba, c_arr, c_ptr)
                bufs.append(entry)
                buf_map[ctypes.addressof(c_arr)] = entry
                xp = b.lib.libusb_alloc_transfer(pkts_per_xfer)
                x = xp.contents
                x.dev_handle = b.handle
                x.endpoint = ep
                x.type = LIBUSB_TRANSFER_TYPE_ISOCHRONOUS
                x.timeout = 1000
                x.buffer = c_ptr
                x.length = tot_sz
                x.num_iso_packets = pkts_per_xfer
                x.callback = cb_ref
                descs = ctypes.cast(
                    ctypes.addressof(x.iso_packet_desc),
                    ctypes.POINTER(LibusbIsoPacketDesc * pkts_per_xfer),
                ).contents
                for i in range(pkts_per_xfer):
                    descs[i].length = pkt_sz
                rc_sub = int(b.lib.libusb_submit_transfer(xp))
                if rc_sub == 0:
                    active[0] += 1
                elif first_submit_err is None:
                    first_submit_err = (ep, rc_sub)
                xfers.append(xp)

        if active[0] == 0 and first_submit_err is not None:
            self._record_stream_error(
                diagnose_libusb_error(
                    "libusb_submit_transfer",
                    first_submit_err[1],
                    context=f"EP 0x{first_submit_err[0]:02X}",
                    transport="iso",
                )
            )

        tv = Timeval(0, 10000)
        while not self._stop_evt.is_set() and active[0] > 0:
            b.lib.libusb_handle_events_timeout_completed(b.ctx, ctypes.byref(tv), None)
            if self.last_error is None and self._rgb_seq == 0 and self._depth_seq == 0:
                el_s = time.perf_counter() - self._stream_start_ts
                if el_s >= 5.0:
                    self._record_stream_error(
                        diagnose_stream_stall(
                            transport="iso",
                            kinect_model=self.kinect_model,
                            stream_rgb=self.stream_rgb,
                            stream_depth=self.stream_depth,
                            got_rgb=False,
                            got_depth=False,
                            elapsed_s=el_s,
                            last_transfer_status=last_bad_status[0],
                        )
                    )
            # Support live Optical Near / Ultra Near & Onboard IR Exposure hot-switches on DEBUG_PARAMS-unlocked ISO Kinects!
            pm = self._pending_mode
            if pm is not None:
                self._pending_mode = None
                if self.near_mode_supported:
                    try:
                        self._apply_range_mode_hw(pm)
                    except Exception:
                        pass
            pe = self._pending_ir_exposure
            if pe is not None:
                self._pending_ir_exposure = None
                try:
                    with self._cmd_lock:
                        self._apply_ir_exposure_hw_locked(pe)
                except Exception:
                    pass

        stopping[0] = True
        for xp in xfers:
            b.lib.libusb_cancel_transfer(xp)
        td = time.perf_counter()
        while active[0] > 0 and time.perf_counter() - td < 2.0:
            b.lib.libusb_handle_events_timeout_completed(b.ctx, ctypes.byref(tv), None)
        if active[0] > 0:
            _STRAY.append((xfers, bufs, cb_ref))                  # Windows still writes into these: never give their memory away
            return
        for xp in xfers:
            b.lib.libusb_free_transfer(xp)

    def _capture_loop(self) -> None:
        assert self._b is not None
        b = self._b
        # 61440 B = 20 x 3072 B: EOF short packet (1212 B RGB) completes URB immediately with zero extra frame latency,
        # while halving WinUSB IRQ overhead and keeping 983 KB posted per EP for literal 0-loss stability!
        xfer_size = 61440
        num_xfers_per_ep = 16

        ep_state = {
            0x81: {"cur": bytearray(), "carry": bytearray(), "in_f": False, "last_seq": -1, "xfers": 0, "lost": 0, "ts_win": deque(maxlen=30), "magic_hi": 0x80},
            0x82: {"cur": bytearray(), "carry": bytearray(), "in_f": False, "last_seq": -1, "xfers": 0, "lost": 0, "ts_win": deque(maxlen=30), "magic_hi": 0x70},
        }
        active = [0]
        stopping = [False]
        consec_err = [0]
        last_bad_status: list[int | None] = [None]
        buf_map: dict[int, tuple[bytearray, ctypes.Array, ctypes.POINTER(ctypes.c_ubyte)]] = {}
        ep_spare: dict[int, tuple[bytearray, ctypes.Array, ctypes.POINTER(ctypes.c_ubyte)]] = {}

        def on_transfer(xp) -> None:
            x = xp.contents
            now = time.perf_counter()
            ep = x.endpoint
            st = ep_state[ep]
            done_entry = None
            alen = 0
            if x.status == LIBUSB_TRANSFER_COMPLETED and x.actual_length > 0:
                consec_err[0] = 0
                alen = int(x.actual_length)
                ptr_val = ctypes.cast(x.buffer, ctypes.c_void_p).value
                done_entry = buf_map.get(int(ptr_val or 0))
            elif not stopping[0] and x.status not in (LIBUSB_TRANSFER_COMPLETED, 3):
                consec_err[0] += 1
                last_bad_status[0] = int(x.status)
                if x.status == 5 or consec_err[0] >= 12:
                    self._record_stream_error(
                        diagnose_stream_stall(
                            transport="bulk",
                            kinect_model=self.kinect_model,
                            stream_rgb=self.stream_rgb,
                            stream_depth=self.stream_depth,
                            got_rgb=(self._rgb_seq > 0),
                            got_depth=(self._depth_seq > 0),
                            elapsed_s=max(0.0, now - self._stream_start_ts),
                            last_transfer_status=int(x.status),
                        )
                    )

            # Swap x.buffer with spare bytearray & re-submit URB immediately -> ZERO ~38 MB/s ctypes.string_at memcpy!
            if not stopping[0]:
                if done_entry is not None:
                    spare = ep_spare[ep]
                    x.buffer = spare[2]
                    ep_spare[ep] = done_entry
                rc_re = int(b.lib.libusb_submit_transfer(xp))
                if rc_re != 0:
                    active[0] -= 1
                    if active[0] <= 0:
                        self._record_stream_error(
                            diagnose_libusb_error("libusb_submit_transfer", rc_re, context=f"EP 0x{ep:02X}", transport="bulk")
                        )
            else:
                active[0] -= 1

            if done_entry is not None and alen > 0:
                self._feed_rb_bytes(ep, st, done_entry[0], now, is_iso_packet=False, raw_start=0, raw_len=alen)

        cb_ref = TRANSFER_CB(on_transfer)
        xfers, bufs = [], []
        active_eps: list[int] = []
        if self.stream_rgb:
            active_eps.append(0x81)
        if self.stream_depth:
            active_eps.append(0x82)
        first_submit_err: tuple[int, int] | None = None
        for ep in active_eps:
            s_ba = bytearray(xfer_size)
            s_arr = (ctypes.c_ubyte * xfer_size).from_buffer(s_ba)
            s_ptr = ctypes.cast(s_arr, ctypes.POINTER(ctypes.c_ubyte))
            s_entry = (s_ba, s_arr, s_ptr)
            bufs.append(s_entry)
            buf_map[ctypes.addressof(s_arr)] = s_entry
            ep_spare[ep] = s_entry
            for _ in range(num_xfers_per_ep):
                ba = bytearray(xfer_size)
                c_arr = (ctypes.c_ubyte * xfer_size).from_buffer(ba)
                c_ptr = ctypes.cast(c_arr, ctypes.POINTER(ctypes.c_ubyte))
                entry = (ba, c_arr, c_ptr)
                bufs.append(entry)
                buf_map[ctypes.addressof(c_arr)] = entry
                xp = b.lib.libusb_alloc_transfer(0)
                x = xp.contents
                x.dev_handle = b.handle
                x.endpoint = ep
                x.type = LIBUSB_TRANSFER_TYPE_BULK
                x.timeout = 1000
                x.buffer = c_ptr
                x.length = xfer_size
                x.num_iso_packets = 0
                x.callback = cb_ref
                rc_sub = int(b.lib.libusb_submit_transfer(xp))
                if rc_sub == 0:
                    active[0] += 1
                elif first_submit_err is None:
                    first_submit_err = (ep, rc_sub)
                xfers.append(xp)

        if active[0] == 0 and first_submit_err is not None:
            self._record_stream_error(
                diagnose_libusb_error(
                    "libusb_submit_transfer",
                    first_submit_err[1],
                    context=f"EP 0x{first_submit_err[0]:02X}",
                    transport="bulk",
                )
            )

        tv = Timeval(0, 10000)
        try:
            while not self._stop_evt.is_set() and active[0] > 0:
                b.lib.libusb_handle_events_timeout_completed(b.ctx, ctypes.byref(tv), None)
                if self.last_error is None and self._rgb_seq == 0 and self._depth_seq == 0:
                    el_s = time.perf_counter() - self._stream_start_ts
                    if el_s >= 5.0:
                        self._record_stream_error(
                            diagnose_stream_stall(
                                transport="bulk",
                                kinect_model=self.kinect_model,
                                stream_rgb=self.stream_rgb,
                                stream_depth=self.stream_depth,
                                got_rgb=False,
                                got_depth=False,
                                elapsed_s=el_s,
                                last_transfer_status=last_bad_status[0],
                            )
                        )
                # Apply queued Near Mode, Onboard IR Exposure & Dynamic Depth ROI hot-switches safely on the libusb thread
                pm = self._pending_mode
                if pm is not None:
                    self._pending_mode = None
                    try:
                        self._apply_range_mode_hw(pm)
                    except Exception:
                        pass
                pe = self._pending_ir_exposure
                if pe is not None:
                    self._pending_ir_exposure = None
                    try:
                        with self._cmd_lock:
                            self._apply_ir_exposure_hw_locked(pe)
                    except Exception:
                        pass
                self._keep_in_step(ep_state, time.perf_counter())
                pdh = self._pending_depth_h
                if pdh is not None and (self._depth_seq >= 4 or (time.perf_counter() - self._stream_start_ts) >= 0.45):
                    self._pending_depth_h = None
                    try:
                        self._apply_depth_roi_hw(pdh)
                    except Exception:
                        pass
        except Exception as exc:                                  # the watcher opens the Kinect again
            print(f"[Kinect] {self._where()}: the USB thread broke off: {exc!r}", file=sys.stderr, flush=True)

        stopping[0] = True
        for xp in xfers:
            b.lib.libusb_cancel_transfer(xp)
        td = time.perf_counter()
        while active[0] > 0 and time.perf_counter() - td < 2.0:
            b.lib.libusb_handle_events_timeout_completed(b.ctx, ctypes.byref(tv), None)
        if active[0] > 0:
            _STRAY.append((xfers, bufs, cb_ref))                  # Windows still writes into these: never give their memory away
            return
        for xp in xfers:
            b.lib.libusb_free_transfer(xp)

    def _decode_loop(self) -> None:
        """Off-USB-thread Bayer demosaic + nogil Numba Depth16Z decoder so libusb never stalls."""
        while not self._stop_evt.is_set():
            with self._decode_cond:
                while not self._stop_evt.is_set() and self._pending_rgb is None and self._pending_depth is None:
                    self._decode_cond.wait(timeout=0.02)
                rgb_job = self._pending_rgb
                dep_job = self._pending_depth
                self._pending_rgb = None
                self._pending_depth = None

            if rgb_job is not None:
                buf, ts, fps, lost = rgb_job
                bayer = None
                raw_view = None
                try:
                    rw, rh = self.rgb_width, self.rgb_height
                    if rw == 640 and rh == 480:
                        if self.rgb_compressed:
                            if len(buf) >= 50000:
                                raw_view = np.frombuffer(buf, dtype=np.uint8)
                                if self._bayer8z_stride2_active:
                                    npx_r = decode_bayer8z_s2(
                                        raw_view, self._bayer8z_scratch, 307200, self._bayer8z_expand_7bit_active
                                    )
                                else:
                                    npx_r = decode_bayer8z(raw_view, self._bayer8z_scratch, 307200)
                                raw_view = None
                                if npx_r == 307200:
                                    bayer = self._bayer8z_scratch.reshape(480, 640)
                        elif len(buf) >= 307200:
                            bayer = np.frombuffer(buf, dtype=np.uint8, count=307200).reshape(480, 640)
                        if bayer is not None:
                            ri = self._rgb_ring_idx
                            self._rgb_ring_idx = (ri + 1) % self._ring_n
                            bgr = self._rgb_ring[ri]
                            cv2.cvtColor(bayer, self.bayer_code, dst=bgr)
                            bayer = None
                            with self._lock:
                                self._rgb_bgr = bgr
                                self._rgb_ts = ts
                                self._rgb_seq += 1
                                self._rgb_fps = fps
                                self._rgb_lost = lost
                                self._frame_cond.notify_all()
                                if self.on_picture is not None:
                                    self.on_picture()
                    else:
                        got_h = min(rh, len(buf) // rw)
                        if got_h >= rh // 2:
                            bayer = np.frombuffer(buf, dtype=np.uint8, count=got_h * rw).reshape(got_h, rw)
                            ri = self._rgb_ring_idx
                            self._rgb_ring_idx = (ri + 1) % self._ring_n
                            canvas = self._rgb_ring[ri]
                            x0 = (640 - rw) // 2
                            cv2.cvtColor(bayer, self.bayer_code, dst=canvas[:got_h, x0 : x0 + rw])
                            bayer = None
                            with self._lock:
                                self._rgb_bgr = canvas
                                self._rgb_ts = ts
                                self._rgb_seq += 1
                                self._rgb_fps = fps
                                self._rgb_lost = lost
                                self._frame_cond.notify_all()
                                if self.on_picture is not None:
                                    self.on_picture()
                finally:
                    # Release ALL NumPy/PEP-3118 buffer exports BEFORE returning `buf` to `_free_rgb_bufs`!
                    # Prevents `BufferError: Existing exports of data: object cannot be re-sized` on Model 1414 uncompressed ISO!
                    bayer = None
                    raw_view = None
                    if isinstance(buf, bytearray):
                        with self._decode_cond:
                            if len(self._free_rgb_bufs) < 3:
                                self._free_rgb_bufs.append(buf)

            if dep_job is not None:
                buf, ts, fps, lost = dep_job
                dep_view = None
                try:
                    lut = self._active_lut
                    raw11 = None
                    z_m = None
                    if self.depth_compressed:
                        dh_now = self.depth_height
                        min_b = 16000 if dh_now >= 480 else 1000
                        if len(buf) >= min_b:
                            di = self._dep_ring_idx
                            raw11 = self._dep_raw_ring[di]
                            z_m = self._dep_m_ring[di]
                            dep_view = np.frombuffer(buf, dtype=np.uint8)
                            n_px = decode_depth16z_lut(dep_view, lut, self.flip_depth_x, raw11, z_m)
                            dep_view = None
                            min_px = 307200 if dh_now >= 480 else int(dh_now * 640 * 0.80)
                            if n_px < min_px:
                                raw11 = None
                                z_m = None
                            else:
                                if dh_now < 480:
                                    raw11[dh_now:, :] = 0
                                    z_m[dh_now:, :] = 0.0
                                self._dep_ring_idx = (di + 1) % self._ring_n
                    else:
                        if len(buf) >= 422400:
                            di = self._dep_ring_idx
                            raw11 = self._dep_raw_ring[di]
                            z_m = self._dep_m_ring[di]
                            if _HAS_FAST_CODEC:
                                dep_view = np.frombuffer(buf, dtype=np.uint8, count=422400)
                                _unpack_11bit_lut_fast(
                                    dep_view,
                                    lut,
                                    self.flip_depth_x,
                                    raw11,
                                    z_m,
                                )
                                dep_view = None
                            else:
                                if self.flip_depth_x:
                                    unpack_11bit_fast(buf, out=self._unpack_scratch)
                                    cv2.flip(self._unpack_scratch, 1, dst=raw11)
                                else:
                                    unpack_11bit_fast(buf, out=raw11)
                                z_m[:] = lut[raw11]
                            self._dep_ring_idx = (di + 1) % self._ring_n
                    if raw11 is not None and z_m is not None:
                        with self._lock:
                            self._depth_raw = raw11
                            self._depth_m = z_m
                            self._depth_ts = ts
                            self._depth_seq += 1
                            self._depth_fps = fps
                            self._depth_lost = lost
                            self._frame_cond.notify_all()
                            if self.on_picture is not None:
                                self.on_picture()
                finally:
                    dep_view = None
                    if isinstance(buf, bytearray):
                        with self._decode_cond:
                            if len(self._free_dep_bufs) < 3:
                                self._free_dep_bufs.append(buf)

    def _picture_timing(self) -> dict[str, float]:
        """Ages and read-out times of both pictures, from the sensors' line counts.

        A time stamp is the arrival of a picture's last packet. That is prompt: a short packet ends the USB request at once. (The
        first one is not: it waits until 60 KB have come together.) Exposure of the color sensor is not read back; 8 ms are
        assumed, and the tracker learns the rest from motion.
        """
        dep_s = 1.0 / max(self._depth_fps, 10.0)
        rows = 2 * self.depth_height + 16
        exposure: float = self._pace_lines or self._resolve_ir_exp_gain(self.range_mode)[0]
        if self.depth_height < 480:
            exposure = min(exposure, max(rows - 8, 32))
        line = dep_s / (max(rows + 15, exposure) + 1)          # measured: fits 55.1/s at 1000 lines and 34.85 ms at 1920
        rgb_s = 1.0 / max(self._rgb_fps, 10.0)
        rgb_out = rgb_s * min(1.0, self.rgb_height / max(float(self.rgb_frame_lines), 1.0))
        return {
            "rgb_age_s": 0.5 * rgb_out + 0.004, "rgb_readout_s": rgb_out,
            "depth_age_s": 0.5 * rows * line + 0.5 * exposure * line, "depth_readout_s": rows * line,
        }

    def _snapshot_locked(self) -> FramePacket:
        mode = self.range_mode
        return FramePacket(
            rgb_bgr=self._rgb_bgr,
            rgb_ts=self._rgb_ts,
            rgb_seq=self._rgb_seq,
            depth_m=self._depth_m,
            depth_raw=self._depth_raw,
            depth_ts=self._depth_ts,
            depth_seq=self._depth_seq,
            range_mode=mode,
            dcol=int(self._active_dcol),
            rgb_fps=self._rgb_fps,
            depth_fps=self._depth_fps,
            rgb_lost=self._rgb_lost,
            depth_lost=self._depth_lost,
            depth_roi_h=self.depth_height,
            rgb_compressed=self.rgb_compressed,
            error_message=self.last_error.short_banner() if self.last_error is not None else "",
            **self._picture_timing(),
        )

    def get_latest(self) -> FramePacket:
        with self._lock:
            return self._snapshot_locked()

    def wait_latest(
        self,
        wait_for: str = "rgb",
        last_rgb_seq: int = -1,
        last_depth_seq: int = -1,
        timeout: float = 0.05,
    ) -> FramePacket | None:
        """Event-driven wait for a fresh RGB / Depth / any frame (eliminates Windows 15.6 ms sleep quantization!)."""
        deadline = time.perf_counter() + max(0.001, float(timeout))
        with self._lock:
            while True:
                if wait_for == "rgb":
                    ready = (self._rgb_bgr is not None) and (self._rgb_seq != last_rgb_seq)
                elif wait_for == "depth":
                    ready = (self._depth_m is not None) and (self._depth_seq != last_depth_seq)
                else:
                    ready = (
                        ((self._rgb_bgr is not None) and (self._rgb_seq != last_rgb_seq))
                        or ((self._depth_m is not None) and (self._depth_seq != last_depth_seq))
                    )
                if ready:
                    return self._snapshot_locked()
                if self._stop_evt.is_set():
                    return None
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return None
                self._frame_cond.wait(timeout=rem)

    def stop(self) -> None:
        self._guard_evt.set()
        if self._guard is not None and self._guard.is_alive() and self._guard is not threading.current_thread():
            self._guard.join(timeout=12.0)
        self._guard = None
        self._halt()

    def _halt(self) -> None:
        if self._led_ctrl is not None:
            try:
                self._led_ctrl.stop(close_transport=True)
            except Exception:
                pass
            self._led_ctrl = None
        self._stop_evt.set()
        with self._decode_cond:
            self._decode_cond.notify_all()
        with self._lock:
            self._frame_cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=4.0)
            self._thread = None
        if self._decode_thread is not None:
            self._decode_thread.join(timeout=2.0)
            self._decode_thread = None
        if self._b is not None:
            b = self._b
            try:
                if self.fw_multisync_version >= 5:            # the Kinect would go on by itself in the next program
                    try:
                        with self._cmd_lock:
                            b.send_cmd(FW_SET_PACE, bytes(16))
                    except Exception:
                        pass
                    self._pace = self._pace_lines = None
                if self.fw_multisync_supported and self._fw_sync_active_mode != FW_SYNC_MODE_OFF:
                    try:
                        self.disable_fw_sync()
                    except Exception:
                        pass
                if self._orig_emitter_sp is not None and not self._laser_enabled:
                    try:
                        b.send_cmd(0x1F, struct.pack("<H", int(self._orig_emitter_sp)))
                    except Exception:
                        pass
                if self.depth_height < 480:
                    try:
                        self._apply_depth_roi_hw(480)
                    except Exception:
                        pass
                b.write_reg(0x0005, 0x0000)
                b.write_reg(0x0006, 0x0000)
                b.write_reg(0x000C, 0x0000)
                if self.debug_unlocked and not self.stock_mode:
                    is_1414_stop = getattr(self, "_is_1414_mt9m112", self.kinect_model == "1414")
                    if not is_1414_stop:
                        write_ahb(b, 0x2A001404, 15)
                    write_ahb(b, 0x2A001408, 8)
                    write_ahb(b, 0x2A001400, 6)
                    # Ramp PLL safely down to stock 240 MHz
                    target_n = self._orig_pll & 0xFFFF
                    if self._cur_n > target_n:
                        for n in range(self._cur_n - 1, target_n - 1, -1):
                            self._set_pll(n)
                            if is_1414_stop:
                                write_ahb(b, 0x2A001404, compute_1414_rgb_div_for_pll((n + 1) * 12))
                    write_ahb(b, 0x2A001404, self._orig_rdiv)
                    write_ahb(b, 0x2A001408, self._orig_idiv)
                    write_ahb(b, 0x2A001400, self._orig_cdiv)
                if self.debug_unlocked and self.stream_depth:
                    # Restore MT9M001 IR sensor & PS1080 PRIME_PROCESSOR depth registers back to pristine factory state!
                    try:
                        if getattr(self, "_depth_wide_cols_640_active", False):
                            write_ahb(b, 0x2A0038B0, 0x02770000)
                            self._depth_wide_cols_640_active = False
                        for r_addr, r_orig in list(getattr(self, "_orig_ps1080_depth_regs", {}).items()):
                            write_ahb(b, r_addr, r_orig)
                        self._orig_ps1080_depth_regs = {}
                        self._depth_silicon_tune_active = False
                        write_mt9m001(b, 0x01, 36)
                        write_mt9m001(b, 0x02, int(RANGE_PRESETS["normal"]["col_start"]))
                        write_mt9m001(b, 0x03, 975)
                        write_mt9m001(b, 0x05, self._orig_hblank)
                        write_mt9m001(b, 0x06, 74)
                        write_mt9m001(b, 0x09, int(RANGE_PRESETS["normal"]["exp"]))
                        write_mt9m001(b, 0x35, 0x0054)  # Factory REG_PARAMS (id=23/id=14) gain = 5.0x
                    except Exception:
                        pass
                if self.debug_unlocked and not self.stock_mode:
                    if self.stream_rgb and self.rgb_sensor == "MT9M114" and self._bayer8z_expand_7bit_active:
                        # Restore MT9M114 18-point hardware sRGB gamma curves back to pristine 8-bit factory state!
                        try:
                            write_mt9m114(b, 0x098E, 0x0000)
                            for k, w in enumerate(self._orig_mt9m114_gamma_br or _MT9M114_STOCK_GAMMA_BR):
                                write_mt9m114(b, 0xBC0C + 2 * k, w)
                            for k, w in enumerate(self._orig_mt9m114_gamma_ll or _MT9M114_STOCK_GAMMA_LL):
                                write_mt9m114(b, 0xBC1E + 2 * k, w)
                        except Exception:
                            pass
                        self._bayer8z_expand_7bit_active = False
                    if self.stream_rgb and self.rgb_sensor == "MT9M114" and (self.rgb_height < 480 or self.rgb_width < 640):
                        # Clean soft reboot so MT9M114 MCU RAM returns to pristine 640x480 factory state!
                        try:
                            b.send_cmd(0x06, struct.pack("<H", 4))
                        except Exception:
                            pass
            finally:
                b.close()
                self._b = None

    def __enter__(self) -> "KinectTurboCapture":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()


# Imported after KinectTurboCapture is defined so importing `kinect_turbo_capture` directly never circular-imports `kononect`.
from kononect.kinect_errors import (  # noqa: E402
    KinectError,
    diagnose_libusb_error,
    diagnose_ps1080_protocol_error,
    diagnose_stream_stall,
)
