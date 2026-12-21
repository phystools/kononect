"""Live volatile overclock & sensor limit benchmarker for Kinect 1473 (MT9M001 IR + PS1080A6 Depth).

Sweeps PS1080A6 IR CMOS clock divider (AHB 0x2a001408) and MT9M001 I2C timing registers
(HBlank 0x05, VBlank 0x06, Shutter 0x09, WinHeight 0x03, Row/Col skip 0x22/0x23) while
capturing actual USB isochronous frames and verifying frame integrity & pixel validity.
"""

from __future__ import annotations

import ctypes
import struct
import time
from ctypes import POINTER, c_ubyte
from pathlib import Path

import numpy as np
try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]

from bench_stream import (
    LIBUSB_TRANSFER_COMPLETED,
    LIBUSB_TRANSFER_TYPE_ISOCHRONOUS,
    TRANSFER_CB,
    KinectIsoBench,
    LibusbIsoPacketDesc,
    LibusbTransfer,
    Timeval,
)


def write_ahb(b: KinectIsoBench, addr: int, val: int, mask: int = 0xFFFFFFFF) -> int:
    err, _ = b.send_cmd(0x15, struct.pack("<III", addr, val, mask))
    return err


def read_ahb(b: KinectIsoBench, addr: int) -> int:
    err, body = b.send_cmd(0x14, struct.pack("<I", addr))
    return struct.unpack("<I", body[:4])[0] if err == 0 and len(body) >= 4 else -1


def write_mt9m001(b: KinectIsoBench, reg: int, val: int) -> int:
    # XnI2CWriteData: bus=0, slave=0x5d, write_buf = [reg, hi_byte, lo_byte] (each u16)
    hi_b = (val >> 8) & 0xFF
    lo_b = val & 0xFF
    err, _ = b.send_cmd(0x0A, struct.pack("<HHHHH", 0, 0x5D, reg, hi_b, lo_b))
    return err


def read_mt9m001(b: KinectIsoBench, reg: int) -> int:
    err, body = b.send_cmd(0x0B, struct.pack("<HHHH", 0, 0x5D, 2, reg))
    if err != 0 or len(body) < 4:
        return -1
    hi_b, lo_b = struct.unpack_from("<HH", body, 0)
    return ((hi_b & 0xFF) << 8) | (lo_b & 0xFF)


def capture_frames(
    b: KinectIsoBench,
    endpoint: int,
    duration_s: float = 1.8,
    pkt_size: int = 1920,
    pkts_per_xfer: int = 16,
    num_xfers: int = 16,
) -> tuple[dict, bytes | None]:
    sof_times: list[float] = []
    frame_lens: list[int] = []
    frame_pkts: list[int] = []
    cur_buf = bytearray()
    cur_pkts = 0
    in_frame = False
    sample_frame: list[bytes | None] = [None]
    flags_seen: dict[str, int] = {}
    lost_seq = [0]
    last_seq = [-1]
    stop_flag = [False]
    active = [0]

    def on_xfer(xfer_ptr: POINTER(LibusbTransfer)) -> None:
        nonlocal cur_buf, cur_pkts, in_frame
        xfer = xfer_ptr.contents
        now = time.perf_counter()
        if xfer.status == LIBUSB_TRANSFER_COMPLETED:
            descs = ctypes.cast(
                ctypes.addressof(xfer.iso_packet_desc),
                POINTER(LibusbIsoPacketDesc * xfer.num_iso_packets),
            ).contents
            buf_addr = ctypes.addressof(xfer.buffer.contents)
            for i in range(xfer.num_iso_packets):
                alen = descs[i].actual_length
                if alen >= 12:
                    raw = ctypes.string_at(buf_addr + i * pkt_size, alen)
                    if raw[0] == 0x52 and raw[1] == 0x42:
                        seq = raw[5]
                        flag = raw[3]
                        flags_seen[hex(flag)] = flags_seen.get(hex(flag), 0) + 1
                        if last_seq[0] >= 0 and ((last_seq[0] + 1) & 0xFF) != seq:
                            lost_seq[0] += (seq - last_seq[0] - 1) & 0xFF
                        last_seq[0] = seq
                        sub = flag & 0x0F
                        if sub == 1:  # SOF
                            sof_times.append(now)
                            cur_buf = bytearray(raw[12:])
                            cur_pkts = 1
                            in_frame = True
                        elif sub == 2 and in_frame:
                            cur_buf.extend(raw[12:])
                            cur_pkts += 1
                        elif sub == 5 and in_frame:
                            cur_buf.extend(raw[12:])
                            cur_pkts += 1
                            frame_lens.append(len(cur_buf))
                            frame_pkts.append(cur_pkts)
                            if len(frame_lens) >= 3 and sample_frame[0] is None:
                                sample_frame[0] = bytes(cur_buf)
                            in_frame = False
        if not stop_flag[0]:
            rc = b.lib.libusb_submit_transfer(xfer_ptr)
            if rc != 0:
                active[0] -= 1
        else:
            active[0] -= 1

    cb_ref = TRANSFER_CB(on_xfer)
    xfers, bufs = [], []
    for _ in range(num_xfers):
        buf = (c_ubyte * (pkt_size * pkts_per_xfer))()
        bufs.append(buf)
        xp = b.lib.libusb_alloc_transfer(pkts_per_xfer)
        x = xp.contents
        x.dev_handle = b.handle
        x.endpoint = endpoint
        x.type = LIBUSB_TRANSFER_TYPE_ISOCHRONOUS
        x.timeout = 1000
        x.buffer = ctypes.cast(buf, POINTER(c_ubyte))
        x.length = pkt_size * pkts_per_xfer
        x.num_iso_packets = pkts_per_xfer
        x.callback = cb_ref
        descs = ctypes.cast(ctypes.addressof(x.iso_packet_desc), POINTER(LibusbIsoPacketDesc * pkts_per_xfer)).contents
        for i in range(pkts_per_xfer):
            descs[i].length = pkt_size
        if b.lib.libusb_submit_transfer(xp) == 0:
            xfers.append(xp)
            active[0] += 1

    t_end = time.perf_counter() + duration_s
    tv = Timeval(0, 15000)
    while time.perf_counter() < t_end and active[0] > 0:
        b.lib.libusb_handle_events_timeout_completed(b.ctx, ctypes.byref(tv), None)

    stop_flag[0] = True
    for xp in xfers:
        b.lib.libusb_cancel_transfer(xp)
    drain_end = time.perf_counter() + 0.4
    while active[0] > 0 and time.perf_counter() < drain_end:
        b.lib.libusb_handle_events_timeout_completed(b.ctx, ctypes.byref(tv), None)
    for xp in xfers:
        b.lib.libusb_free_transfer(xp)

    fps = (len(sof_times) - 1) / (sof_times[-1] - sof_times[0]) if len(sof_times) >= 2 else 0.0
    valid_lens = frame_lens[1:] if len(frame_lens) > 1 else frame_lens
    avg_bytes = sum(valid_lens) / len(valid_lens) if valid_lens else 0.0
    min_b = min(valid_lens) if valid_lens else 0
    max_b = max(valid_lens) if valid_lens else 0
    return (
        {
            "fps": round(fps, 2),
            "frames": len(frame_lens),
            "sof": len(sof_times),
            "avg_B": round(avg_bytes, 0),
            "min_B": min_b,
            "max_B": max_b,
            "MB_s": round(avg_bytes * fps / 1e6, 2),
            "lost_pkts": lost_seq[0],
        },
        sample_frame[0],
    )


def unpack_11bit(raw: bytes, w: int = 640, h: int = 480) -> np.ndarray | None:
    expected = w * h * 11 // 8
    if len(raw) != expected:
        return None
    # Unpack 11 bytes -> 8 x 11-bit big-endian (MSB-first packed stream on Kinect!)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 11).astype(np.uint32)
    out = np.empty((arr.shape[0], 8), dtype=np.uint16)
    out[:, 0] = (arr[:, 0] << 3) | (arr[:, 1] >> 5)
    out[:, 1] = ((arr[:, 1] & 0x1F) << 6) | (arr[:, 2] >> 2)
    out[:, 2] = ((arr[:, 2] & 0x03) << 9) | (arr[:, 3] << 1) | (arr[:, 4] >> 7)
    out[:, 3] = ((arr[:, 4] & 0x7F) << 4) | (arr[:, 5] >> 4)
    out[:, 4] = ((arr[:, 5] & 0x0F) << 7) | (arr[:, 6] >> 1)
    out[:, 5] = ((arr[:, 6] & 0x01) << 10) | (arr[:, 7] << 2) | (arr[:, 8] >> 6)
    out[:, 6] = ((arr[:, 8] & 0x3F) << 5) | (arr[:, 9] >> 3)
    out[:, 7] = ((arr[:, 9] & 0x07) << 8) | arr[:, 10]
    return out.reshape(h, w)


def unpack_10bit_ir(raw: bytes, w: int, h: int) -> np.ndarray | None:
    expected = w * h * 10 // 8
    if len(raw) < expected:
        return None
    arr = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(-1, 5).astype(np.uint16)
    out = np.empty((arr.shape[0], 4), dtype=np.uint16)
    out[:, 0] = (arr[:, 0] << 2) | (arr[:, 1] >> 6)
    out[:, 1] = ((arr[:, 1] & 0x3F) << 4) | (arr[:, 2] >> 4)
    out[:, 2] = ((arr[:, 2] & 0x0F) << 6) | (arr[:, 3] >> 2)
    out[:, 3] = ((arr[:, 3] & 0x03) << 8) | arr[:, 4]
    return out.reshape(h, w)


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "captures"
    out_dir.mkdir(exist_ok=True)
    b = KinectIsoBench()
    try:
        # =====================================================================
        # SWEEP 1: 640x480 DEPTH (COMPRESSED_PS 0x12=0 & UNCOMPRESSED 0x12=3)
        # Testing AHB 0x2a001408 clock divider: 5 (stock), 4 (+25%), 3 (+67%), 2 (+150%)
        # + reduced blanking/shutter on MT9M001!
        # =====================================================================
        print("=== SWEEP 1A: 640x480 Depth UNCOMPRESSED (0x12=3) — Clock & Blanking Sweep ===")
        for r, v in ((0x05, 0), (0x06, 0), (0x12, 3), (0x13, 1), (0x14, 30), (0x06, 2)):
            b.write_reg(r, v)
        time.sleep(0.15)
        for label, div, hbl, vbl, shut in [
            ("stock_div5", 5, 0x0013, 0x004A, 0x03E8),
            ("minblank_div5", 5, 0x0009, 0x0008, 0x03D8),
            ("oc_div4_stockbl", 4, 0x0013, 0x004A, 0x03E8),
            ("oc_div4_minbl", 4, 0x0009, 0x0008, 0x03D8),
            ("oc_div3_stockbl", 3, 0x0013, 0x004A, 0x03E8),
        ]:
            write_ahb(b, 0x2A001408, div)
            write_mt9m001(b, 0x05, hbl)
            write_mt9m001(b, 0x06, vbl)
            write_mt9m001(b, 0x09, shut)
            time.sleep(0.15)
            st, frame = capture_frames(b, 0x82, duration_s=1.5)
            valid_pct = -1.0
            if frame:
                dep = unpack_11bit(frame, 640, 480)
                if dep is not None:
                    valid_pct = round(float(np.mean(dep < 2047) * 100.0), 1)
                    if label in ("stock_div5", "oc_div4_minbl"):
                        vis = np.where(dep < 2047, np.clip((dep - 400) * 255 / 700, 0, 255), 0).astype(np.uint8)
                        Image.fromarray(vis).save(out_dir / f"depth_{label}.png")
            print(f"  {label:18s} div={div}: {st} | valid_px={valid_pct}%")
        write_ahb(b, 0x2A001408, 5)

        print("\n=== SWEEP 1B: 640x480 Depth COMPRESSED_PS (0x12=0) — Clock & Blanking Sweep ===")
        for r, v in ((0x06, 0), (0x12, 0), (0x13, 1), (0x14, 30), (0x06, 2)):
            b.write_reg(r, v)
        time.sleep(0.15)
        for label, div, hbl, vbl, shut in [
            ("comp_div5", 5, 0x0013, 0x004A, 0x03E8),
            ("comp_div4_minbl", 4, 0x0009, 0x0008, 0x03D8),
            ("comp_div3_stockbl", 3, 0x0013, 0x004A, 0x03E8),
            ("comp_div3_minbl", 3, 0x0009, 0x0008, 0x03D8),
            ("comp_div2_stockbl", 2, 0x0013, 0x004A, 0x03E8),
        ]:
            write_ahb(b, 0x2A001408, div)
            write_mt9m001(b, 0x05, hbl)
            write_mt9m001(b, 0x06, vbl)
            write_mt9m001(b, 0x09, shut)
            time.sleep(0.15)
            st, _ = capture_frames(b, 0x82, duration_s=1.5)
            print(f"  {label:18s} div={div}: {st}")
        write_ahb(b, 0x2A001408, 5)
        b.write_reg(0x06, 0)

        # =====================================================================
        # SWEEP 2: RAW IR STREAM ON EP 0x81 — 640x488 AND 1280x1024!
        # =====================================================================
        print("\n=== SWEEP 2A: 640x488 10-bit IR (0x05=3, 0x1a=1, 0x1b=30) — Clock & Blanking Sweep ===")
        for r, v in ((0x19, 0), (0x1A, 1), (0x1B, 30), (0x05, 3)):
            b.write_reg(r, v)
        time.sleep(0.15)
        for label, div, hbl, vbl, shut in [
            ("ir640_div5", 5, 0x0013, 0x004A, 0x03E8),
            ("ir640_div4_minbl", 4, 0x0009, 0x0008, 0x03D8),
            ("ir640_div3_minbl", 3, 0x0009, 0x0008, 0x03D8),
            ("ir640_div2_minbl", 2, 0x0009, 0x0008, 0x03D8),
        ]:
            write_ahb(b, 0x2A001408, div)
            write_mt9m001(b, 0x05, hbl)
            write_mt9m001(b, 0x06, vbl)
            write_mt9m001(b, 0x09, shut)
            time.sleep(0.15)
            st, frame = capture_frames(b, 0x81, duration_s=1.5)
            img_info = ""
            if frame:
                ir = unpack_10bit_ir(frame, 640, 488)
                if ir is not None:
                    img_info = f"mean={ir.mean():.1f} std={ir.std():.1f} max={ir.max()}"
                    if label in ("ir640_div5", "ir640_div3_minbl"):
                        Image.fromarray((ir >> 2).astype(np.uint8)).save(out_dir / f"{label}.png")
            print(f"  {label:18s} div={div}: {st} | {img_info}")
        write_ahb(b, 0x2A001408, 5)
        b.write_reg(0x05, 0)

        print("\n=== SWEEP 2B: 1280x1024 10-bit IR (0x05=3, 0x1a=2, 0x1b=15) — Clock Sweep ===")
        for r, v in ((0x19, 0), (0x1A, 2), (0x1B, 15), (0x05, 3)):
            b.write_reg(r, v)
        time.sleep(0.15)
        for label, div, hbl, vbl, shut in [
            ("ir1280_div16_stk", 16, 0x0048, 0x0019, 0x0419),
            ("ir1280_div12", 12, 0x0013, 0x0010, 0x0400),
            ("ir1280_div10", 10, 0x0013, 0x0010, 0x0400),
            ("ir1280_div8", 8, 0x0013, 0x0010, 0x0400),
            ("ir1280_div6", 6, 0x0013, 0x0010, 0x0400),
        ]:
            write_ahb(b, 0x2A001408, div)
            write_mt9m001(b, 0x05, hbl)
            write_mt9m001(b, 0x06, vbl)
            write_mt9m001(b, 0x09, shut)
            time.sleep(0.2)
            st, frame = capture_frames(b, 0x81, duration_s=1.8)
            img_info = ""
            if frame:
                ir = unpack_10bit_ir(frame, 1280, 1024)
                if ir is not None:
                    img_info = f"mean={ir.mean():.1f} std={ir.std():.1f} max={ir.max()}"
                    if label in ("ir1280_div16_stk", "ir1280_div10"):
                        Image.fromarray((ir >> 2).astype(np.uint8)).save(out_dir / f"{label}.png")
            print(f"  {label:18s} div={div}: {st} | {img_info}")
        write_ahb(b, 0x2A001408, 5)
        b.write_reg(0x05, 0)
    finally:
        b.close()


if __name__ == "__main__":
    main()
