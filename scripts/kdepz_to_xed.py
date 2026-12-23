"""Convert Kononect `.zip` (`.kdepz` + `.avi`) or `.npz` RGB-D clips to Microsoft Kinect Studio v1.8 `.xed`.

Implements the exact binary `.xed` v3 container format verified directly against Microsoft's
unmodified `KinectStudioNative.dll` (Kinect for Windows Developer Toolkit v1.8.0):
  - `EVENTS1\0` v3 header (`numStreams`, `indexFileOffset`)
  - Exact `XSTUDIO_STREAM_ID` stream descriptors (`DEPTH=0`, `COLOR=1`, `NuiFile System Info`)
  - Exact 9280-byte (`0x2440`) `NuiFile System Info` v11 block (`event1Size=0x2440` at `+0x14`)
  - Exact `49,875,000 Hz` (`XQPC`) clock ticks matching `UINative.mstotick(1000) == 49875000`
  - Exact incremental `zlib.adler32` integrity checksums verified by `KinectStudioNative.dll` on
    every event header, every stream index block, and every end-of-file stream info block
  - Exact `640x480` 16-bit big-endian millimeter depth (`FMT=0x00010004`) and `640x480` 8-bit
    `GRBG` Raw Bayer color (`FMT=0x00020005`, face-blurred by default for privacy)

Use with official Microsoft Kinect Studio v1.8 + `scripts/capture_stock_sdk18_compare.py --studio-replay`
to run real Microsoft `Kinect10.dll` (`NuiSkeleton`) on already-recorded ultra-difficult clips
without needing to re-record live poses.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys
import tempfile
import uuid
import zipfile
import zlib

import cv2
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from kononect.recorder import KdepzReader, _FaceBlurrer  # noqa: E402

SYSINFO_GUID = uuid.UUID("a98613be-5b03-4a3b-8517-29d1c334dc04")

# Exact format codes verified in Microsoft KinectStudioNative.dll (v1.8.0)
FMT_DEPTH_640x480_U16 = 0x00010004
FMT_COLOR_640x480_BAYER = 0x00020005

# Exact Xbox 360 / Kinect Studio v1.8 XQPC timebase verified via UINative.mstotick(1000)
XQPC_TICKS_PER_SEC = 49_875_000
MAX_INDEX_ENTRIES = 1024


def _adler32(*chunks: bytes) -> int:
    val = 1
    for c in chunks:
        if c:
            val = zlib.adler32(c, val)
    return val & 0xFFFFFFFF


def _pack_index_entry(offset: int, ts_ticks: int, size1: int, size2: int) -> bytes:
    return struct.pack("<QQII", offset, ts_ticks, size1, size2)


def _pack_initial_data_typed(stream_id: int, stream_type: int, extra_len: int = 24, unk3: int = 0) -> bytes:
    buf = bytearray(292)
    struct.pack_into("<HHI", buf, 0, stream_id, 0x0010, stream_type)
    struct.pack_into("<HII", buf, 282, extra_len, MAX_INDEX_ENTRIES, unk3)
    return bytes(buf)


def _pack_initial_data_sysinfo(stream_id: int) -> bytes:
    buf = bytearray(292)
    struct.pack_into("<HH", buf, 0, stream_id, 0x0000)
    buf[4:20] = SYSINFO_GUID.bytes_le
    struct.pack_into("<I", buf, 0x14, 0x2440)
    name_b = "NuiFile System Info\0".encode("utf-16le")
    buf[0x18 : 0x18 + len(name_b)] = name_b
    struct.pack_into("<HII", buf, 282, 0, MAX_INDEX_ENTRIES, 0)
    return bytes(buf)


def _pack_sysinfo_event1_payload() -> bytes:
    buf = bytearray(0x2440)
    struct.pack_into("<IIII", buf, 0x00, 11, 0x2440, 0x51AF, 0)
    buf[0x28] = 1
    buf[0x29] = 0
    struct.pack_into("<II", buf, 0x2C, 1, 0x10A8)
    return bytes(buf)


def _pack_frame_info(
    stream_kind: int,
    fmt_code: int,
    width: int,
    height: int,
    seq: int,
    ts_ticks: int,
) -> bytes:
    return struct.pack(">HHIHHIQ", stream_kind, 0, fmt_code, width, height, seq, ts_ticks)


def bgr_to_kinect_bayer_grbg(bgr: np.ndarray) -> np.ndarray:
    """Convert 640x480 BGR image to 640x480 8-bit Raw Bayer (GRBG, Kinect PS1080/MT9M112 order)."""
    if bgr.shape[:2] != (480, 640):
        bgr = cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_AREA)
    bayer = np.empty((480, 640), dtype=np.uint8)
    bayer[0::2, 0::2] = bgr[0::2, 0::2, 1]  # G
    bayer[0::2, 1::2] = bgr[0::2, 1::2, 2]  # R
    bayer[1::2, 0::2] = bgr[1::2, 0::2, 0]  # B
    bayer[1::2, 1::2] = bgr[1::2, 1::2, 1]  # G
    return bayer


class _StreamState:
    def __init__(self, stream_id: int, extra_len: int, frame_size: int) -> None:
        self.stream_id = stream_id
        self.extra_len = extra_len
        self.frame_size = frame_size
        self.event0_entry = b"\x00" * 24
        self.event1_entry = b"\x00" * 24
        self.pending_entries: list[bytes] = []
        self.pending_infos: list[bytes] = []
        self.index_offsets: list[int] = []
        self.total_entries = 0


def write_xed(
    out_path: Path,
    depth_frames_mm: list[np.ndarray] | np.ndarray,
    rgb_frames_bgr: list[np.ndarray] | np.ndarray | None = None,
    *,
    fps: float = 30.0,
    flip_depth_x: bool = False,
    blur_face: bool = True,
) -> dict[str, int]:
    """Write a spec-exact Microsoft Kinect Studio v1.8 `.xed` v3 file."""
    n_frames = len(depth_frames_mm)
    include_color = rgb_frames_bgr is not None and len(rgb_frames_bgr) == n_frames
    streams: list[_StreamState] = []
    depth_sid = 0
    streams.append(_StreamState(depth_sid, extra_len=24, frame_size=640 * 480 * 2))
    color_sid = -1
    if include_color:
        color_sid = 1
        streams.append(_StreamState(color_sid, extra_len=24, frame_size=640 * 480))
    sysinfo_sid = len(streams)
    streams.append(_StreamState(sysinfo_sid, extra_len=0, frame_size=0))
    num_streams = len(streams)

    blurrer = _FaceBlurrer() if (include_color and blur_face) else None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb", buffering=1024 * 1024) as fp:
        fp.write(struct.pack("<8sIIQ", b"EVENTS1\x00", 3, num_streams, 0))

        def flush_index(st: _StreamState) -> None:
            if not st.pending_entries:
                return
            idx_off = fp.tell()
            n_ent = len(st.pending_entries)
            entries_blob = b"".join(st.pending_entries)
            infos_blob = b"".join(st.pending_infos) if st.extra_len > 0 else b""
            chk = _adler32(entries_blob, infos_blob)
            fp.write(struct.pack("<HHIIIII", 0xFFFF, 0, n_ent, chk, 0, 0, 0))
            fp.write(entries_blob)
            if infos_blob:
                fp.write(infos_blob)
            st.index_offsets.append(idx_off)
            st.pending_entries.clear()
            st.pending_infos.clear()

        def record_index(st: _StreamState, off: int, ts_ticks: int, sz1: int, sz2: int, info_b: bytes) -> None:
            ent = _pack_index_entry(off, ts_ticks, sz1, sz2)
            if st.total_entries == 0:
                st.event0_entry = ent
            elif st.total_entries == 1:
                st.event1_entry = ent
            st.pending_entries.append(ent)
            if st.extra_len > 0:
                st.pending_infos.append(info_b)
            st.total_entries += 1
            if len(st.pending_entries) >= MAX_INDEX_ENTRIES:
                flush_index(st)

        for st in streams:
            if st.stream_id == depth_sid:
                init_payload = _pack_initial_data_typed(st.stream_id, 0x00, extra_len=24, unk3=0)
                ev1_payload = b""
            elif st.stream_id == color_sid:
                init_payload = _pack_initial_data_typed(st.stream_id, 0x01, extra_len=24, unk3=0)
                ev1_payload = b""
            else:
                init_payload = _pack_initial_data_sysinfo(st.stream_id)
                ev1_payload = _pack_sysinfo_event1_payload()

            off0 = fp.tell()
            chk0 = _adler32(init_payload)
            fp.write(struct.pack("<HHIQII", st.stream_id, 0, len(init_payload), 0, chk0, len(init_payload)))
            fp.write(init_payload)
            record_index(st, off0, 0, len(init_payload), len(init_payload), b"\x00" * st.extra_len)

            off1 = fp.tell()
            chk1 = _adler32(ev1_payload)
            fp.write(struct.pack("<HHIQII", st.stream_id, 0, len(ev1_payload), 0, chk1, len(ev1_payload)))
            if ev1_payload:
                fp.write(ev1_payload)
            record_index(st, off1, 0, len(ev1_payload), len(ev1_payload), b"\x00" * st.extra_len)

        dt_ticks = int(round(XQPC_TICKS_PER_SEC / float(fps)))
        base_ticks = XQPC_TICKS_PER_SEC
        for i in range(n_frames):
            ts_ticks = base_ticks + i * dt_ticks

            d = np.asarray(depth_frames_mm[i], dtype=np.uint16)
            if d.shape != (480, 640):
                d = cv2.resize(d, (640, 480), interpolation=cv2.INTER_NEAREST)
            if flip_depth_x:
                d = np.ascontiguousarray(d[:, ::-1])
            d_clean = np.where((d >= 400) & (d <= 4094), d, np.uint16(0)).astype(">u2", copy=False)
            d_bytes = d_clean.tobytes()
            d_info = _pack_frame_info(1, FMT_DEPTH_640x480_U16, 640, 480, i + 1, ts_ticks)
            d_chk = _adler32(d_info, d_bytes)
            d_off = fp.tell()
            fp.write(struct.pack("<HHIQII", depth_sid, 0, len(d_bytes), ts_ticks, d_chk, len(d_bytes)))
            fp.write(d_info)
            fp.write(d_bytes)
            record_index(streams[depth_sid], d_off, ts_ticks, len(d_bytes), len(d_bytes), d_info)

            if include_color and rgb_frames_bgr is not None:
                bgr = np.asarray(rgb_frames_bgr[i], dtype=np.uint8)
                if blurrer is not None:
                    bgr = blurrer.blur("kinect0", bgr, timestamp=i / float(fps))
                c_bayer = bgr_to_kinect_bayer_grbg(bgr)
                c_bytes = np.ascontiguousarray(c_bayer).tobytes()
                c_info = _pack_frame_info(2, FMT_COLOR_640x480_BAYER, 640, 480, i + 1, ts_ticks + 1000)
                c_chk = _adler32(c_info, c_bytes)
                c_off = fp.tell()
                fp.write(struct.pack("<HHIQII", color_sid, 0, len(c_bytes), ts_ticks + 1000, c_chk, len(c_bytes)))
                fp.write(c_info)
                fp.write(c_bytes)
                record_index(streams[color_sid], c_off, ts_ticks + 1000, len(c_bytes), len(c_bytes), c_info)

        for st in streams:
            flush_index(st)

        eof_info_offset = fp.tell()
        fp.write(struct.pack("<H", num_streams))
        for st in streams:
            hdr_120 = (
                struct.pack(
                    "<HHHHIIII",
                    0xFFFF,
                    0xFFFF,
                    st.stream_id,
                    st.extra_len,
                    st.total_entries,
                    st.frame_size,
                    MAX_INDEX_ENTRIES,
                    len(st.index_offsets),
                )
                + st.event0_entry
                + st.event1_entry
                + (b"\x00" * 24)
                + (b"\x00" * 24)
            )
            fi0 = b"\x00" * st.extra_len
            fi1 = b"\x00" * st.extra_len
            offs_blob = struct.pack(f"<{len(st.index_offsets)}Q", *st.index_offsets)
            end_chk = _adler32(hdr_120, fi0, fi1, offs_blob)
            fp.write(hdr_120)
            if fi0:
                fp.write(fi0)
                fp.write(fi1)
            fp.write(offs_blob)
            fp.write(struct.pack("<I", end_chk))

        fp.seek(16)
        fp.write(struct.pack("<Q", eof_info_offset))

    return {
        "frames": n_frames,
        "streams": num_streams,
        "bytes": out_path.stat().st_size,
        "eof_info_offset": eof_info_offset,
    }


def extract_span_from_zip(
    zip_path: Path,
    start_frame: int,
    num_frames: int,
    *,
    include_color: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Read `[start_frame, start_frame + num_frames)` 16-bit depth + optional BGR frames from a Kononect `.zip`."""
    depths: list[np.ndarray] = []
    rgbs: list[np.ndarray] | None = [] if include_color else None
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("kinect0_depth.kdepz") as df:
            kr = KdepzReader(df)
            idx = 0
            end_frame = start_frame + num_frames
            while idx < end_frame:
                mm = kr.read_frame_mm()
                if mm is None:
                    break
                if idx >= start_frame:
                    depths.append(mm)
                idx += 1

        if include_color and "kinect0_rgb.avi" in zf.namelist():
            with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as tmp:
                tmp_path = Path(tmp.name)
                with zf.open("kinect0_rgb.avi") as rf:
                    while True:
                        chunk = rf.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        tmp.write(chunk)
            try:
                cap = cv2.VideoCapture(str(tmp_path))
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
                for _ in range(len(depths)):
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    assert rgbs is not None
                    rgbs.append(frame)
                cap.release()
            finally:
                tmp_path.unlink(missing_ok=True)
            if rgbs is not None and len(rgbs) != len(depths):
                rgbs = None
    return depths, rgbs


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Convert Kononect .zip/.npz RGB-D recordings to Microsoft Kinect Studio v1.8 .xed"
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", type=Path, help="Input Kononect .zip bundle")
    src.add_argument("--npz", type=Path, help="Input cached .npz with `depth_mm` and optional `rgb_bgr` arrays")
    ap.add_argument("--out", type=Path, required=True, help="Output .xed path")
    ap.add_argument("--start", type=int, default=0, help="Start frame index (default: 0)")
    ap.add_argument("--frames", type=int, default=225, help="Number of frames to export (default: 225)")
    ap.add_argument("--fps", type=float, default=30.0, help="Target frame rate (default: 30.0)")
    ap.add_argument("--depth-only", action="store_true", help="Omit color stream")
    ap.add_argument("--flip-depth-x", action="store_true", help="Mirror depth horizontally")
    ap.add_argument("--no-blur-face", action="store_true", help="Disable default face anonymization on RGB color stream")
    args = ap.parse_args()

    if args.zip is not None:
        depths, rgbs = extract_span_from_zip(args.zip, args.start, args.frames, include_color=(not args.depth_only))
    else:
        z = np.load(args.npz)
        d_all = z["depth_mm"]
        end_i = min(len(d_all), args.start + args.frames)
        depths = [d_all[i] for i in range(args.start, end_i)]
        rgbs = None
        if not args.depth_only:
            rgb_key = "rgb_bgr" if "rgb_bgr" in z.files else ("rgb" if "rgb" in z.files else None)
            if rgb_key is not None:
                r_all = z[rgb_key]
                rgbs = [r_all[i] for i in range(args.start, min(len(r_all), end_i))]
                if len(rgbs) != len(depths):
                    rgbs = None

    if not depths:
        raise SystemExit("No depth frames found in input span")
    info = write_xed(
        args.out,
        depths,
        rgbs,
        fps=args.fps,
        flip_depth_x=args.flip_depth_x,
        blur_face=(not args.no_blur_face),
    )
    print(
        f"WROTE_XED {args.out} frames={info['frames']} streams={info['streams']} "
        f"bytes={info['bytes']:,} has_color={rgbs is not None}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
