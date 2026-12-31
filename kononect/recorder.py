"""Community Training Dataset Recorder & Shareable Bundle Packager (`kononect-record`).

Lets anyone with a single Xbox 360 Kinect (`1414`/`1473`), PlayStation 3 Eye, standard USB webcam,
or full Multikonnect multi-camera rig record compact, lossless-depth, privacy-safe training clips and
package them into a single verified `.zip` bundle ready to share with the Kononect team!

Features:
  - **Lossless Compressed 16-bit Depth (`.kdepz`)**: Row-delta + zlib level-1 compression cuts raw
    `640x480` 16-bit depth size by **8-12x** (60s clip: ~1.1 GB raw -> ~100-140 MB `.zip`!) at <1.5 ms/frame.
  - **Built-in Privacy Modes (`--privacy`)**:
      - `blur-face` (DEFAULT): Blurs detected faces in RGB before writing to disk while keeping full body/feet crisp!
      - `depth-and-pose`: Stores ZERO RGB video — metric 16-bit depth + anonymized timestamps/calibration only!
      - `none`: Full raw RGB + lossless depth for contributors who opt in.
  - **Guided Choreography HUD (`--guided`)**: Walks contributors through Walk/Wave -> 360 Spin -> Occlusion ->
    Crouch/Floor -> Feet/Kicks -> Fast Motion & Micro-Emotions so every clip maximizes model accuracy gains!
  - **Verifier & Reader (`--verify <bundle.zip>` / `KononectDatasetReader`)**: Verifies SHA-256 checksums,
    frame parity, and lets trainers stream any contributor `.zip` directly into `MultikonnectTracker` / ST-OccNet!
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import hashlib
import json
import math
import os
import platform
import queue
import struct
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import cv2
import numpy as np

from .kinect_errors import KinectError
from .multikonnect.sources import (
    CameraNode,
    KinectNode,
    PS3EyeNode,
    UVCCameraNode,
    discover_all_cameras,
)
from .multikonnect.types import CameraModality, MultiViewFrame, RigCalibration

PrivacyMode = Literal["blur-face", "depth-and-pose", "none"]
BlurMode = Literal["during", "after"]

# Lossless compressed 16-bit depth container magic: "KDPZ" + version uint16 + width uint16 + height uint16
_KDEPZ_MAGIC = b"KDPZ"
_KDEPZ_VERSION = 1

# Guided 60s choreography timeline (fractional [start, end], prompt, tip)
GUIDED_SEGMENTS: tuple[tuple[float, float, str, str], ...] = (
    (0.00, 0.18, "1/6 WALK & WAVE", "Walk side-to-side, wave arms, lean & shrug naturally"),
    (0.18, 0.36, "2/6 FULL 360 SPIN", "Turn slowly 360 deg left & right (front, side, back!)"),
    (0.36, 0.56, "3/6 SEVERE OCCLUSION", "Stand/crouch behind a chair, cross arms & legs!"),
    (0.56, 0.72, "4/6 CROUCH & FLOOR", "Squat low, kneel, lean over 90 deg, sit/stand"),
    (0.72, 0.88, "5/6 FEET & KICKS", "Lift each foot, step on toes/heels, kick smoothly"),
    (0.88, 1.00, "6/6 FAST & MICRO-EMOTION", "Fast arm swings, then subtle breathing/head tilts"),
)


# Thread-local scratch storage for zero-allocation depth delta / colormap helpers
_TLS = threading.local()
_DEPTH_LUT_CACHE: dict[int, np.ndarray] = {}


class _HighResTimerScope:
    """Request 1 ms multimedia timer resolution on Windows during high-Hz (>45 Hz) capture loops."""

    def __init__(self, enable: bool = True) -> None:
        self._enable = bool(enable) and (sys.platform == "win32")
        self._active = False

    def __enter__(self) -> "_HighResTimerScope":
        if self._enable:
            try:
                if ctypes.windll.winmm.timeBeginPeriod(1) == 0:
                    self._active = True
            except Exception:
                self._active = False
        return self

    def __exit__(self, *args: Any) -> None:
        if self._active:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._active = False


def _wait_until(deadline: float, stop_event: threading.Event | None = None) -> bool:
    """Cross-platform low-jitter hybrid sleep/yield until `deadline` (immune to Windows 15.6 ms stalls)."""
    while True:
        if stop_event is not None and stop_event.is_set():
            return False
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            return True
        if rem > 0.0025:
            sleep_s = min(rem - 0.0018, 0.008)
            if stop_event is not None:
                if stop_event.wait(timeout=sleep_s):
                    return False
            else:
                time.sleep(sleep_s)
        else:
            # Final <= 2.5 ms: yield GIL & OS time slice without triggering coarse sleep quantization
            time.sleep(0)


def _depth_m_to_mm_u16(depth_m: np.ndarray, dst: np.ndarray | None = None) -> np.ndarray:
    """Fast SIMD float32-meters -> uint16-millimeters conversion (`~0.16 ms` at VGA, 100% NaN/bounds safe)."""
    if depth_m.dtype == np.uint16:
        if dst is not None and dst.shape == depth_m.shape:
            np.copyto(dst, depth_m)
            return dst
        return np.ascontiguousarray(depth_m, dtype=np.uint16)

    arr = depth_m if depth_m.dtype == np.float32 else np.asarray(depth_m, dtype=np.float32)
    out = dst if (dst is not None and dst.shape == arr.shape and dst.dtype == np.uint16) else np.empty(arr.shape, dtype=np.uint16)
    # Fast IEEE-754 NaN/Inf check via SIMD sum (zero temp allocs on finite frames; suppresses inf-inf warning)
    with np.errstate(invalid="ignore", over="ignore"):
        total = float(arr.sum())
    if not math.isfinite(total):
        clean = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32, copy=False)
        cv2.multiply(clean, 1000.0, dst=out, dtype=cv2.CV_16U)
    else:
        cv2.multiply(arr, 1000.0, dst=out, dtype=cv2.CV_16U)
    return out


def encode_depth16_kdepz_frame(depth_mm: np.ndarray) -> bytes:
    """Losslessly compress a `(H, W)` uint16 millimeter depth frame via horizontal delta + zlib level 1 (~8-12x smaller!)."""
    if depth_mm.dtype == np.uint16 and depth_mm.flags.c_contiguous:
        arr = depth_mm
    else:
        arr = np.ascontiguousarray(depth_mm, dtype=np.uint16)
    # Reuse per-thread scratch buffer + memoryview(delta) to eliminate 1.2 MB of per-frame temp copies!
    delta = getattr(_TLS, "kdepz_delta", None)
    if delta is None or delta.shape != arr.shape or delta.dtype != np.uint16:
        delta = np.empty(arr.shape, dtype=np.uint16)
        _TLS.kdepz_delta = delta
    # Horizontal uint16 wrapping delta makes smooth surfaces mostly 0 / +-1 -> huge zlib ratio!
    delta[:, 0] = arr[:, 0]
    np.subtract(arr[:, 1:], arr[:, :-1], out=delta[:, 1:])
    return zlib.compress(memoryview(delta), level=1)


def decode_depth16_kdepz_frame(payload: bytes, width: int, height: int) -> np.ndarray:
    """Bit-exact lossless decoder reversing `encode_depth16_kdepz_frame` -> `(H, W)` uint16 mm."""
    raw = zlib.decompress(payload)
    delta = np.frombuffer(raw, dtype=np.uint16).reshape(height, width)
    # Wrapping uint16 cumulative sum along columns restores exact bit-for-bit original depth_mm!
    return np.cumsum(delta, axis=1, dtype=np.uint16)


class KdepzWriter:
    """Streaming lossless compressed 16-bit metric depth writer (`.kdepz`)."""

    def __init__(self, path: str | Path, width: int = 640, height: int = 480) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.frame_count = 0
        self._fp = open(self.path, "wb", buffering=262144)
        self._fp.write(struct.pack("<4sHHH", _KDEPZ_MAGIC, _KDEPZ_VERSION, self.width, self.height))

    def write_compressed(self, comp: bytes) -> int:
        """Write an already-encoded `.kdepz` frame payload directly to the stream."""
        n_bytes = len(comp)
        self._fp.write(struct.pack("<I", n_bytes))
        self._fp.write(comp)
        self.frame_count += 1
        return n_bytes

    def write_frame(self, depth_m: np.ndarray) -> int:
        if depth_m.shape[0] != self.height or depth_m.shape[1] != self.width:
            depth_m = cv2.resize(depth_m, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        depth_mm = _depth_m_to_mm_u16(depth_m)
        comp = encode_depth16_kdepz_frame(depth_mm)
        return self.write_compressed(comp)

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None  # type: ignore[assignment]


class KdepzReader:
    """Streaming lossless `.kdepz` reader supporting both disk files and in-zip file objects."""

    def __init__(self, file_obj: Any) -> None:
        self._fp = file_obj
        hdr = self._fp.read(10)
        if len(hdr) != 10:
            raise ValueError("Truncated .kdepz header")
        magic, ver, w, h = struct.unpack("<4sHHH", hdr)
        if magic != _KDEPZ_MAGIC or ver != _KDEPZ_VERSION:
            raise ValueError(f"Unsupported .kdepz header: magic={magic!r} ver={ver}")
        self.width = int(w)
        self.height = int(h)

    def read_frame_mm(self) -> np.ndarray | None:
        sz_b = self._fp.read(4)
        if len(sz_b) < 4:
            return None
        (n_bytes,) = struct.unpack("<I", sz_b)
        payload = self._fp.read(n_bytes)
        if len(payload) < n_bytes:
            return None
        return decode_depth16_kdepz_frame(payload, self.width, self.height)

    def read_frame_m(self) -> np.ndarray | None:
        mm = self.read_frame_mm()
        return None if mm is None else (mm.astype(np.float32) * 0.001)


def _find_yunet_model() -> Path | None:
    """Locate bundled OpenCV Zoo YuNet ONNX face detector (works on OpenCV 4.8+ and 5.x!)."""
    fname = "face_detection_yunet_2023mar.onnx"
    cands: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        cands.extend((mp / "kononect" / "assets" / fname, mp / "assets" / fname, mp / fname))
    here = Path(__file__).resolve().parent
    cands.extend((here / "assets" / fname, here.parent / "kononect" / "assets" / fname))
    return next((p for p in cands if p.is_file()), None)


class _FaceBlurrer:
    """Fast privacy face anonymizer using OpenCV YuNet ONNX (OpenCV 4.8+ & 5.x) with Haar 4.x fallback.

    Includes temporal box persistence (`hold_s=0.65s`) so faces stay blurred cleanly across brief
    profile turns and dim frames, while automatically clearing once a person leaves the view.
    """

    def __init__(
        self,
        detect_interval_s: float = 0.065,
        *,
        hold_s: float = 0.65,
        require_detector: bool = False,
    ) -> None:
        self._yunet: Any = None
        self._cascade: Any = None
        self.backend_name: str = "none"

        # 1) Primary detector: OpenCV FaceDetectorYN (YuNet 227 KB ONNX — works on BOTH OpenCV 4.8+ and 5.x!)
        yunet_path = _find_yunet_model()
        create_yn = getattr(cv2, "FaceDetectorYN_create", None)
        if create_yn is None and hasattr(cv2, "FaceDetectorYN"):
            create_yn = getattr(cv2.FaceDetectorYN, "create", None)
        if yunet_path is not None and create_yn is not None:
            try:
                self._yunet = create_yn(str(yunet_path), "", (320, 240), 0.50, 0.30, 10)
                self.backend_name = "yunet"
            except Exception:
                self._yunet = None

        # 2) Legacy fallback: OpenCV 4.x Haar Cascade (removed in OpenCV 5.x!)
        if self._yunet is None and hasattr(cv2, "CascadeClassifier"):
            cands: list[Path] = []
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                cands.append(Path(meipass) / "cv2" / "data" / "haarcascade_frontalface_default.xml")
            haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
            if haar_dir:
                cands.append(Path(haar_dir) / "haarcascade_frontalface_default.xml")
            xml = next((p for p in cands if p.is_file()), None)
            if xml is not None:
                try:
                    cas = cv2.CascadeClassifier(str(xml))
                    if not cas.empty():
                        self._cascade = cas
                        self.backend_name = "haar"
                except Exception:
                    self._cascade = None

        self.is_active: bool = (self._yunet is not None) or (self._cascade is not None)
        if require_detector and not self.is_active:
            raise RuntimeError(
                "Face blurring could not initialize any face detector (neither bundled YuNet ONNX "
                "`kononect/assets/face_detection_yunet_2023mar.onnx` nor OpenCV Haar cascade is available). "
                "Refusing to record unblurred video in `blur-face` privacy mode!"
            )

        self._last_boxes: dict[str, list[tuple[int, int, int, int]]] = {}
        self._last_hit_ts: dict[str, float] = {}
        self._last_detect_ts: dict[str, float] = {}
        self._detect_interval_s = float(detect_interval_s)
        self._hold_s = float(hold_s)
        self._step = 0

    def blur(
        self,
        cam_id: str,
        bgr: np.ndarray,
        *,
        in_place: bool = False,
        timestamp: float | None = None,
    ) -> np.ndarray:
        out = bgr if in_place else bgr.copy()
        self._step += 1
        now_t = float(timestamp) if timestamp is not None else (self._step / 30.0)
        boxes = self._last_boxes.get(cam_id, [])
        should_detect = False
        if self.is_active:
            if timestamp is not None:
                last_t = self._last_detect_ts.get(cam_id)
                if last_t is None or (now_t - last_t) >= self._detect_interval_s or not boxes:
                    should_detect = True
            elif self._step % 2 == 1 or not boxes:
                should_detect = True

        if should_detect and self.is_active:
            self._last_detect_ts[cam_id] = now_t
            h, w = out.shape[:2]
            sx = w / 320.0
            sy = h / 240.0
            small_bgr = cv2.resize(out, (320, 240), interpolation=cv2.INTER_LINEAR)
            detected: list[tuple[int, int, int, int]] = []
            if self._yunet is not None:
                try:
                    self._yunet.setInputSize((320, 240))
                    _, faces = self._yunet.detect(small_bgr)
                    if faces is not None and len(faces) > 0:
                        for row in faces:
                            x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                            if bw >= 8.0 and bh >= 8.0:
                                detected.append((int(x * sx), int(y * sy), int(bw * sx), int(bh * sy)))
                except Exception:
                    detected = []
            elif self._cascade is not None:
                small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
                hits = self._cascade.detectMultiScale(small_gray, scaleFactor=1.12, minNeighbors=3, minSize=(12, 12))
                if len(hits) > 0:
                    detected = [
                        (int(x * sx), int(y * sy), int(bw * sx), int(bh * sy))
                        for (x, y, bw, bh) in hits
                    ]
            if detected:
                boxes = detected
                self._last_boxes[cam_id] = boxes
                self._last_hit_ts[cam_id] = now_t
            elif boxes:
                last_hit = self._last_hit_ts.get(cam_id, now_t)
                if (now_t - last_hit) > self._hold_s:
                    boxes = []
                    self._last_boxes[cam_id] = []

        for (x, y, bw, bh) in boxes:
            pad = int(0.32 * max(bw, bh))
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(out.shape[1], x + bw + pad)
            y1 = min(out.shape[0], y + bh + pad)
            if x1 > x0 and y1 > y0:
                roi = out[y0:y1, x0:x1]
                rh, rw = roi.shape[:2]
                if rh >= 16 and rw >= 16:
                    # 4x AREA downsample destroys high-freq facial detail irreversibly; 13x13 blur @ 1/4 scale == ~52x52 full-res!
                    sw = max(4, rw >> 2)
                    sh = max(4, rh >> 2)
                    tiny = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
                    cv2.GaussianBlur(tiny, (13, 13), 0, dst=tiny)
                    cv2.resize(tiny, (rw, rh), dst=roi, interpolation=cv2.INTER_LINEAR)
                else:
                    cv2.GaussianBlur(roi, (13, 13), 0, dst=roi)
        return out


class _SlotBufferPool:
    """Thread-safe recycled numpy array pool for single-copy, zero-allocation async frame handoff."""

    def __init__(self, max_per_key: int = 140) -> None:
        self._lock = threading.Lock()
        self._pools: dict[tuple[Any, ...], deque[np.ndarray]] = {}
        self._max_per_key = max(4, int(max_per_key))

    def acquire(self, key: tuple[Any, ...], shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        with self._lock:
            dq = self._pools.get(key)
            if dq:
                return dq.pop()
        return np.empty(shape, dtype=dtype)

    def release(self, key: tuple[Any, ...], arr: np.ndarray) -> None:
        with self._lock:
            dq = self._pools.get(key)
            if dq is None:
                dq = deque()
                self._pools[key] = dq
            if len(dq) < self._max_per_key:
                dq.append(arr)

    def clear(self) -> None:
        with self._lock:
            self._pools.clear()


def _encode_kdepz_pool_job(dep_u16: np.ndarray, expected_wh: tuple[int, int]) -> tuple[bytes, np.ndarray]:
    """Worker-thread helper: resize if needed + compress uint16 mm depth and return buffer for pool recycling."""
    ew, eh = expected_wh
    src = dep_u16
    if dep_u16.shape[0] != eh or dep_u16.shape[1] != ew:
        src = cv2.resize(dep_u16, (ew, eh), interpolation=cv2.INTER_NEAREST)
    return encode_depth16_kdepz_frame(src), dep_u16


@dataclass
class _AsyncFrameJob:
    frame_idx: int
    t_rel: float
    skew_ms: float
    cam_entries: dict[str, dict[str, Any]]
    rgb_futures: dict[str, Future[None]]
    dep_futures: dict[str, tuple[tuple[Any, ...], tuple[int, int], Future[tuple[bytes, np.ndarray]]]]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class KononectDatasetRecorder:
    """Synchronized single-camera or multi-camera dataset recorder with lossless `.kdepz` depth & `.zip` bundling.

    By default (`async_write=True`), `write_frame()` performs a single pooled buffer copy on the capture
    thread (`~0.2-0.3 ms/frame`) and offloads face blurring, MJPG video encoding, and parallel GIL-free
    `.kdepz` zlib compression to bounded background workers with drop-free backpressure and strict
    frame-order serialization — sustaining 120+ Hz full-VGA RGB-D recording cleanly!
    """

    def __init__(
        self,
        out_dir: str | Path,
        nodes: list[CameraNode],
        privacy: PrivacyMode = "blur-face",
        target_fps: float = 30.0,
        contributor: str = "",
        notes: str = "",
        calibration: RigCalibration | None = None,
        *,
        blur_mode: BlurMode = "during",
        async_write: bool = True,
        queue_size: int = 128,
        encode_workers: int | None = None,
        drop_on_full: bool = False,
    ) -> None:
        if blur_mode not in ("during", "after"):
            raise ValueError(f"Unsupported blur_mode={blur_mode!r}; expected 'during' or 'after'")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.nodes = nodes
        self.privacy: PrivacyMode = privacy
        self.blur_mode: BlurMode = blur_mode
        self._blur_during = (privacy == "blur-face") and (blur_mode == "during")
        self._blur_after = (privacy == "blur-face") and (blur_mode == "after")
        self.target_fps = float(target_fps)
        self.contributor = contributor
        self.notes = notes
        self.calibration = calibration
        self._face_blur = _FaceBlurrer(require_detector=True) if self._blur_during else None
        self._pending_post_blur: dict[str, tuple[Path, Path]] = {}

        self._async_write = bool(async_write)
        self._queue_size = max(4, int(queue_size))
        self._drop_on_full = bool(drop_on_full)
        n_cpu = os.cpu_count() or 4
        self._encode_workers = (
            max(1, int(encode_workers))
            if encode_workers is not None
            else max(2, min(6, n_cpu // 2))
        )

        self._rgb_writers: dict[str, cv2.VideoWriter] = {}
        self._dep_writers: dict[str, KdepzWriter] = {}
        self._dep_dims: dict[str, tuple[int, int]] = {}
        self._meta_lock = threading.Lock()
        self._meta_fp = open(self.out_dir / "frames.jsonl", "w", encoding="utf-8", buffering=262144)
        self.frames_written = 0
        self.frames_encoded = 0
        self.frames_dropped = 0
        self.t_start: float | None = None
        self._skews_ms: deque[float] = deque(maxlen=4096)
        self._written_files: set[str] = {"frames.jsonl"}
        self._closed = False

        # Async writer pipeline state + observable backpressure telemetry
        self._pool = _SlotBufferPool(max_per_key=self._queue_size + self._encode_workers + 4)
        self._inflight_sem = threading.Semaphore(self._queue_size)
        self._job_q: queue.Queue[_AsyncFrameJob | None] = queue.Queue()
        self._rgb_executors: dict[str, ThreadPoolExecutor] = {}
        self._rgb_face_blurrers: dict[str, _FaceBlurrer] = {}
        self._dep_executor: ThreadPoolExecutor | None = None
        self._writer_thread: threading.Thread | None = None
        self._writer_error: BaseException | None = None
        self._queue_peak = 0
        self._backpressure_waits = 0
        self._backpressure_wait_ms = 0.0
        self._write_call_count = 0
        self._write_call_total_ms = 0.0
        self._write_call_max_ms = 0.0

        if calibration is not None:
            calibration.save(self.out_dir / "multikonnect_rig.json")
            self._written_files.add("multikonnect_rig.json")

        if self._async_write:
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="KononectDatasetWriter",
                daemon=True,
            )
            self._writer_thread.start()

    @property
    def queue_depth(self) -> int:
        return max(0, int(self.frames_written) - int(self.frames_encoded))

    def write_stats(self) -> dict[str, Any]:
        """Return live async writer queue, latency, drop, and backpressure statistics."""
        mean_ms = (self._write_call_total_ms / self._write_call_count) if self._write_call_count > 0 else 0.0
        return {
            "async_write": self._async_write,
            "blur_mode": self.blur_mode if self.privacy == "blur-face" else "none",
            "encode_workers": self._encode_workers if self._async_write else 0,
            "frames_enqueued": int(self.frames_written),
            "frames_encoded": int(self.frames_encoded),
            "frames_dropped": int(self.frames_dropped),
            "queue_depth": self.queue_depth,
            "queue_capacity": self._queue_size,
            "queue_peak": int(self._queue_peak),
            "backpressure_waits": int(self._backpressure_waits),
            "backpressure_wait_ms": round(float(self._backpressure_wait_ms), 2),
            "write_call_mean_ms": round(float(mean_ms), 3),
            "write_call_max_ms": round(float(self._write_call_max_ms), 3),
        }

    def _ensure_dep_executor(self) -> ThreadPoolExecutor:
        if self._dep_executor is None:
            self._dep_executor = ThreadPoolExecutor(
                max_workers=self._encode_workers,
                thread_name_prefix="KononectKdepz",
            )
        return self._dep_executor

    def _register_written_file(self, fname: str) -> None:
        if fname in self._written_files:
            return
        with self._meta_lock:
            self._written_files.add(fname)

    def _ensure_rgb_executor(self, cid: str) -> ThreadPoolExecutor:
        ex = self._rgb_executors.get(cid)
        if ex is None:
            # 1 dedicated thread per RGB camera: preserves strict FIFO frame order + COM/FFmpeg VideoWriter affinity
            # while allowing multi-camera RGB streams (e.g. Kinect + PS3 Eye) to encode 100% in parallel!
            ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"KononectRgb-{cid}")
            self._rgb_executors[cid] = ex
            if self._blur_during:
                self._rgb_face_blurrers[cid] = _FaceBlurrer(require_detector=True)
        return ex

    def _write_rgb_frame(
        self,
        cid: str,
        rgb: np.ndarray,
        *,
        in_place: bool,
        obs_ts: float,
        face_blur: _FaceBlurrer | None = None,
    ) -> None:
        fb = face_blur if face_blur is not None else self._face_blur
        if fb is not None:
            rgb = fb.blur(cid, rgb, in_place=in_place, timestamp=obs_ts)
        with self._meta_lock:
            vw = self._rgb_writers.get(cid)
        if vw is None:
            rh, rw = rgb.shape[:2]
            final_fname = f"{cid}_rgb.avi"
            if self._blur_after:
                raw_tmp_path = self.out_dir / f"{cid}_rgb.raw_tmp.avi"
                write_path = raw_tmp_path
            else:
                raw_tmp_path = None
                write_path = self.out_dir / final_fname
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            vw = cv2.VideoWriter(str(write_path), fourcc, self.target_fps, (rw, rh))
            with self._meta_lock:
                self._rgb_writers[cid] = vw
                if raw_tmp_path is not None:
                    self._pending_post_blur[cid] = (raw_tmp_path, self.out_dir / final_fname)
                self._written_files.add(final_fname)
        vw.write(rgb)

    def _rgb_pool_job(self, cid: str, slot_key: tuple[Any, ...], rgb_slot: np.ndarray, obs_ts: float) -> None:
        try:
            self._write_rgb_frame(
                cid,
                rgb_slot,
                in_place=True,
                obs_ts=obs_ts,
                face_blur=self._rgb_face_blurrers.get(cid),
            )
        finally:
            self._pool.release(slot_key, rgb_slot)

    def _release_single_rgb_writer(self, cid: str) -> None:
        with self._meta_lock:
            vw = self._rgb_writers.pop(cid, None)
        if vw is not None:
            try:
                vw.release()
            except Exception:
                pass

    def _close_stream_handles(self) -> None:
        # Release any RGB writers owned by per-camera executors on their own threads first
        for cid, ex in list(self._rgb_executors.items()):
            try:
                ex.submit(self._release_single_rgb_writer, cid).result(timeout=10.0)
            except Exception:
                self._release_single_rgb_writer(cid)
            try:
                ex.shutdown(wait=True)
            except Exception:
                pass
        self._rgb_executors.clear()
        self._rgb_face_blurrers.clear()
        for vw in self._rgb_writers.values():
            try:
                vw.release()
            except Exception:
                pass
        self._rgb_writers.clear()
        for dw in self._dep_writers.values():
            try:
                dw.close()
            except Exception:
                pass
        self._dep_writers.clear()
        if self._meta_fp is not None:
            try:
                self._meta_fp.close()
            except Exception:
                pass
            self._meta_fp = None  # type: ignore[assignment]

    def _writer_loop(self) -> None:
        """Ordered background writer: collects parallel RGB + .kdepz futures and serializes `.kdepz` + `frames.jsonl`."""
        try:
            while True:
                job = self._job_q.get()
                if job is None:
                    self._job_q.task_done()
                    break
                try:
                    for cid, rfut in job.rgb_futures.items():
                        rfut.result()
                        job.cam_entries[cid]["has_rgb"] = True

                    for cid, (slot_key, (dw, dh), fut) in job.dep_futures.items():
                        comp_b, dep_slot = fut.result()
                        self._pool.release(slot_key, dep_slot)
                        kw = self._dep_writers.get(cid)
                        if kw is None:
                            fname = f"{cid}_depth.kdepz"
                            kw = KdepzWriter(self.out_dir / fname, width=dw, height=dh)
                            self._dep_writers[cid] = kw
                            self._register_written_file(fname)
                        n_bytes = kw.write_compressed(comp_b)
                        job.cam_entries[cid]["has_depth"] = True
                        job.cam_entries[cid]["depth_bytes"] = n_bytes

                    rec = {
                        "frame": job.frame_idx,
                        "t_rel": round(job.t_rel, 5),
                        "skew_ms": round(job.skew_ms, 2),
                        "cameras": job.cam_entries,
                    }
                    self._meta_fp.write(json.dumps(rec) + "\n")
                    self.frames_encoded += 1
                finally:
                    self._inflight_sem.release()
                    self._job_q.task_done()
        except BaseException as exc:
            self._writer_error = exc
            # Drain any pending jobs/permits so callers cannot deadlock on shutdown
            while True:
                try:
                    leftover = self._job_q.get_nowait()
                except queue.Empty:
                    break
                if leftover is not None:
                    self._inflight_sem.release()
                self._job_q.task_done()
        finally:
            self._close_stream_handles()

    def write_frame(self, mv: MultiViewFrame) -> None:
        if self._closed:
            raise RuntimeError("Cannot write_frame() after KononectDatasetRecorder was closed/finalized")
        if self._writer_error is not None:
            raise RuntimeError("Background dataset writer failed") from self._writer_error

        t_call0 = time.perf_counter()
        if self.t_start is None:
            self.t_start = mv.timestamp
        t_rel = float(mv.timestamp - self.t_start)
        skew_ms = float(mv.max_skew_ms)

        if not self._async_write:
            cam_meta: dict[str, Any] = {}
            for cid, obs in mv.observations.items():
                entry: dict[str, Any] = {
                    "ts": float(obs.timestamp),
                    "seq": int(obs.seq),
                    "fps": round(float(obs.fps), 2),
                    "modality": obs.modality.value,
                    "dcol": int(obs.dcol),
                    "flip_depth_x": bool(obs.flip_depth_x),
                    "depth_is_kinect_ir": bool(obs.depth_is_kinect_ir),
                }
                if self.privacy != "depth-and-pose" and obs.rgb_bgr is not None:
                    self._write_rgb_frame(cid, obs.rgb_bgr, in_place=False, obs_ts=float(obs.timestamp))
                    entry["has_rgb"] = True
                if obs.depth_m is not None:
                    if cid not in self._dep_writers:
                        dh, dw = obs.depth_m.shape[:2]
                        fname = f"{cid}_depth.kdepz"
                        self._dep_writers[cid] = KdepzWriter(self.out_dir / fname, width=dw, height=dh)
                        self._written_files.add(fname)
                    comp_b = self._dep_writers[cid].write_frame(obs.depth_m)
                    entry["has_depth"] = True
                    entry["depth_bytes"] = comp_b
                cam_meta[cid] = entry
            self._skews_ms.append(skew_ms)
            rec = {
                "frame": self.frames_written,
                "t_rel": round(t_rel, 5),
                "skew_ms": round(skew_ms, 2),
                "cameras": cam_meta,
            }
            self._meta_fp.write(json.dumps(rec) + "\n")
            self.frames_written += 1
            self.frames_encoded += 1
            dt_ms = (time.perf_counter() - t_call0) * 1000.0
            self._write_call_count += 1
            self._write_call_total_ms += dt_ms
            if dt_ms > self._write_call_max_ms:
                self._write_call_max_ms = dt_ms
            return

        # Bounded backpressure gate (drop-free by default; fast non-blocking path when queue has space)
        if not self._inflight_sem.acquire(blocking=False):
            if self._drop_on_full:
                self.frames_dropped += 1
                return
            t_bp0 = time.perf_counter()
            self._inflight_sem.acquire(blocking=True)
            self._backpressure_waits += 1
            self._backpressure_wait_ms += (time.perf_counter() - t_bp0) * 1000.0
            if self._writer_error is not None:
                self._inflight_sem.release()
                raise RuntimeError("Background dataset writer failed") from self._writer_error

        rgb_futures: dict[str, Future[None]] = {}
        dep_futures: dict[str, tuple[tuple[Any, ...], tuple[int, int], Future[tuple[bytes, np.ndarray]]]] = {}
        cam_meta_async: dict[str, dict[str, Any]] = {}
        try:
            for cid, obs in mv.observations.items():
                entry = {
                    "ts": float(obs.timestamp),
                    "seq": int(obs.seq),
                    "fps": round(float(obs.fps), 2),
                    "modality": obs.modality.value,
                    "dcol": int(obs.dcol),
                    "flip_depth_x": bool(obs.flip_depth_x),
                    "depth_is_kinect_ir": bool(obs.depth_is_kinect_ir),
                }
                if self.privacy != "depth-and-pose" and obs.rgb_bgr is not None:
                    rgb_src = obs.rgb_bgr
                    rkey = ("rgb", cid, rgb_src.shape, rgb_src.dtype.str)
                    rgb_slot = self._pool.acquire(rkey, rgb_src.shape, rgb_src.dtype)
                    try:
                        np.copyto(rgb_slot, rgb_src)
                        self._register_written_file(f"{cid}_rgb.avi")
                        rfut = self._ensure_rgb_executor(cid).submit(
                            self._rgb_pool_job, cid, rkey, rgb_slot, float(obs.timestamp)
                        )
                    except BaseException:
                        self._pool.release(rkey, rgb_slot)
                        raise
                    rgb_futures[cid] = rfut
                if obs.depth_m is not None:
                    dep_src = obs.depth_m
                    dh, dw = dep_src.shape[:2]
                    exp_wh = self._dep_dims.get(cid)
                    if exp_wh is None:
                        exp_wh = (int(dw), int(dh))
                        self._dep_dims[cid] = exp_wh
                    dkey = ("dep", cid, dep_src.shape)
                    dep_slot = self._pool.acquire(dkey, dep_src.shape, np.uint16)
                    try:
                        # Single fused copy + float32->uint16 mm conversion (halves queued memory vs float32!)
                        _depth_m_to_mm_u16(dep_src, dst=dep_slot)
                        fut = self._ensure_dep_executor().submit(_encode_kdepz_pool_job, dep_slot, exp_wh)
                    except BaseException:
                        self._pool.release(dkey, dep_slot)
                        raise
                    dep_futures[cid] = (dkey, exp_wh, fut)
                cam_meta_async[cid] = entry

            frame_idx = self.frames_written
            self._skews_ms.append(skew_ms)
            self.frames_written += 1
            q_now = self.frames_written - self.frames_encoded
            if q_now > self._queue_peak:
                self._queue_peak = q_now

            self._job_q.put(
                _AsyncFrameJob(
                    frame_idx=frame_idx,
                    t_rel=t_rel,
                    skew_ms=skew_ms,
                    cam_entries=cam_meta_async,
                    rgb_futures=rgb_futures,
                    dep_futures=dep_futures,
                )
            )
        except BaseException:
            self._inflight_sem.release()
            raise

        dt_ms = (time.perf_counter() - t_call0) * 1000.0
        self._write_call_count += 1
        self._write_call_total_ms += dt_ms
        if dt_ms > self._write_call_max_ms:
            self._write_call_max_ms = dt_ms

    def flush(self) -> None:
        """Wait until all enqueued frames finish encoding and reach disk."""
        if self._async_write and self._writer_thread is not None and self._writer_thread.is_alive():
            self._job_q.join()
        if self._writer_error is not None:
            raise RuntimeError("Background dataset writer failed") from self._writer_error

    def _cleanup_raw_tmp_files(self) -> None:
        """Delete any unblurred temporary `.raw_tmp.avi` files created in `blur_mode='after'`."""
        with self._meta_lock:
            pending = list(self._pending_post_blur.values())
            self._pending_post_blur.clear()
        for raw_tmp_path, _ in pending:
            try:
                if raw_tmp_path.exists():
                    raw_tmp_path.unlink()
            except Exception:
                pass

    def _post_blur_rgb_stream(self, cid: str, raw_tmp_path: Path, final_avi_path: Path) -> int:
        """Run offline face-blurring over `raw_tmp_path` -> `final_avi_path` (`blur_mode='after'`)."""
        if not raw_tmp_path.exists():
            return 0
        cap = cv2.VideoCapture(str(raw_tmp_path))
        if not cap.isOpened():
            raise RuntimeError(f"Post-recording face blur could not open temporary video: {raw_tmp_path}")
        vw: cv2.VideoWriter | None = None
        fb = _FaceBlurrer(detect_interval_s=0.05, require_detector=True)
        dt = 1.0 / max(self.target_fps, 1.0)
        count = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if vw is None:
                    fh, fw = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    vw = cv2.VideoWriter(str(final_avi_path), fourcc, self.target_fps, (fw, fh))
                    if not vw.isOpened():
                        raise RuntimeError(f"Post-recording face blur could not open output video: {final_avi_path}")
                blurred = fb.blur(cid, frame, in_place=True, timestamp=count * dt)
                vw.write(blurred)
                count += 1
        finally:
            try:
                cap.release()
            except Exception:
                pass
            if vw is not None:
                try:
                    vw.release()
                except Exception:
                    pass
        return count

    def _run_post_recording_face_blur(self) -> None:
        """Blur all queued raw temp RGB streams into final `*_rgb.avi` files, always removing unblurred temps."""
        with self._meta_lock:
            items = list(self._pending_post_blur.items())
        if not items:
            return
        try:
            print(f"[*] Post-recording face blur (fast mode): processing {len(items)} RGB stream(s)...", flush=True)
            t_b0 = time.perf_counter()
            if len(items) == 1:
                cid, (raw_tmp, final_avi) = items[0]
                n_bl = self._post_blur_rgb_stream(cid, raw_tmp, final_avi)
            else:
                with ThreadPoolExecutor(max_workers=min(len(items), 4), thread_name_prefix="KononectPostBlur") as ex:
                    futs = [ex.submit(self._post_blur_rgb_stream, cid, raw_tmp, final_avi) for cid, (raw_tmp, final_avi) in items]
                    n_bl = sum(f.result() for f in futs)
            dt_b = time.perf_counter() - t_b0
            print(f"[*] Post-recording face blur complete ({n_bl} frame(s) in {dt_b:.2f}s; raw temp deleted).", flush=True)
        finally:
            self._cleanup_raw_tmp_files()

    def close(self, *, cleanup_temp: bool = False) -> None:
        """Flush and stop background encoding/writing threads cleanly (idempotent)."""
        if self._closed:
            if cleanup_temp:
                self._cleanup_raw_tmp_files()
            return
        self._closed = True
        if self._async_write and self._writer_thread is not None:
            if self._writer_thread.is_alive():
                self._job_q.put(None)
                self._writer_thread.join()
            self._writer_thread = None
        else:
            self._close_stream_handles()
        if self._dep_executor is not None:
            self._dep_executor.shutdown(wait=True)
            self._dep_executor = None
        self._pool.clear()
        if cleanup_temp:
            self._cleanup_raw_tmp_files()
        if self._writer_error is not None:
            raise RuntimeError("Background dataset writer failed") from self._writer_error

    def __enter__(self) -> "KononectDatasetRecorder":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close(cleanup_temp=True)

    def finalize_bundle(self, zip_path: str | Path | None = None) -> Path:
        """Flush & close all streams, run post-blur if enabled, write SHA-256 `manifest.json`, and bundle `.zip`."""
        try:
            self.close(cleanup_temp=False)
            if self._blur_after:
                self._run_post_recording_face_blur()
        finally:
            # Guarantee no unblurred `.raw_tmp.avi` ever survives on disk even if an error occurred!
            self._cleanup_raw_tmp_files()

        checksums = {
            fname: _sha256_file(self.out_dir / fname)
            for fname in sorted(self._written_files)
            if (self.out_dir / fname).exists()
        }
        cameras_meta: dict[str, Any] = {}
        for n in self.nodes:
            cam_d: dict[str, Any] = {
                "modality": n.modality.value,
                "label": n.label,
                "intrinsics": n.intrinsics.to_dict(),
                "extrinsics": n.extrinsics.to_dict(),
            }
            cam_obj = getattr(n, "camera", None)
            if cam_obj is not None and hasattr(cam_obj, "capture_diagnostics"):
                try:
                    cam_d["hardware"] = cam_obj.capture_diagnostics()
                except Exception:
                    pass
            cameras_meta[n.cam_id] = cam_d
        manifest = {
            "schema": "kononect-dataset-v1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "frames": int(self.frames_encoded),
            "target_fps": float(self.target_fps),
            "privacy_mode": self.privacy,
            "blur_mode": self.blur_mode if self.privacy == "blur-face" else "none",
            "face_blur_backend": (
                self._face_blur.backend_name
                if self._face_blur is not None
                else ("yunet" if self._blur_after else "none")
            ),
            "contributor": self.contributor or "anonymous",
            "notes": self.notes,
            "training_consent": "MITNC-1.0 community training submission",
            "platform": f"{platform.system()} {platform.release()}",
            "median_skew_ms": round(float(np.median(self._skews_ms)), 2) if self._skews_ms else 0.0,
            "cameras": cameras_meta,
            "files_sha256": checksums,
        }
        manifest_path = self.out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        out_zip = Path(zip_path) if zip_path is not None else self.out_dir.with_suffix(".zip")
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(manifest_path, arcname="manifest.json")
            for fname in sorted(checksums.keys()):
                zf.write(self.out_dir / fname, arcname=fname)
        return out_zip


def verify_dataset_bundle(zip_path: str | Path) -> dict[str, Any]:
    """Verify a contributor `.zip` dataset bundle (SHA-256 checksums, frame count, and depth readability)."""
    zp = Path(zip_path)
    if not zp.exists():
        raise FileNotFoundError(f"Bundle not found: {zp}")
    with zipfile.ZipFile(zp, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("schema") != "kononect-dataset-v1":
            raise ValueError(f"Unknown dataset schema: {manifest.get('schema')}")
        checksums: dict[str, str] = manifest.get("files_sha256", {})
        for fname, expected in checksums.items():
            actual = hashlib.sha256(zf.read(fname)).hexdigest()
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected[:12]}, got {actual[:12]}")
        frame_lines = [ln for ln in zf.read("frames.jsonl").decode("utf-8").splitlines() if ln.strip()]
        if len(frame_lines) != int(manifest["frames"]):
            raise ValueError(f"frames.jsonl line count ({len(frame_lines)}) != manifest frames ({manifest['frames']})")
        # Spot-check first depth frame decodes cleanly in every .kdepz stream
        for fname in checksums:
            if fname.endswith(".kdepz"):
                with zf.open(fname) as dfp:
                    rdr = KdepzReader(dfp)
                    first = rdr.read_frame_m()
                    if manifest["frames"] > 0 and first is None:
                        raise ValueError(f"Could not decode first depth frame in {fname}")
    size_mb = zp.stat().st_size / (1024.0 * 1024.0)
    return {
        "valid": True,
        "bundle": str(zp.name),
        "size_mb": round(size_mb, 2),
        "frames": int(manifest["frames"]),
        "privacy_mode": manifest["privacy_mode"],
        "cameras": list(manifest.get("cameras", {}).keys()),
        "median_skew_ms": manifest.get("median_skew_ms", 0.0),
        "contributor": manifest.get("contributor", "anonymous"),
    }


# ---------------------------------------------------------------------------
# Colorized Metric Depth Renderer, Live Camera Previewer & Saved .zip Player
# ---------------------------------------------------------------------------

_DEPTH_CMAPS: tuple[tuple[str, int], ...] = (
    ("TURBO", cv2.COLORMAP_TURBO),
    ("INFERNO", cv2.COLORMAP_INFERNO),
    ("BONE", cv2.COLORMAP_BONE),
)
_VIEW_MODES: tuple[str, ...] = ("split", "overlay", "rgb", "depth")


def _get_depth_lut(cmap: int) -> np.ndarray:
    """Return a cached `(256, 1, 3)` uint8 BGR colormap LUT with index 0 reserved for dark invalid holes."""
    key = int(cmap)
    lut = _DEPTH_LUT_CACHE.get(key)
    if lut is None:
        ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
        lut = cv2.applyColorMap(ramp, key)
        lut[0, 0] = (20, 22, 28)
        _DEPTH_LUT_CACHE[key] = lut
    return lut


def render_depth_colormap(
    depth_m: np.ndarray,
    cmap: int = cv2.COLORMAP_TURBO,
    z_min: float = 0.40,
    z_max: float = 4.50,
    annotate: bool = True,
) -> np.ndarray:
    """Render a `(H, W)` float32 metric depth map to BGR via precomputed OpenCV SIMD LUT (`~0.6 ms` VGA)."""
    d = depth_m if (depth_m.dtype == np.float32 and depth_m.flags.c_contiguous) else np.ascontiguousarray(depth_m, dtype=np.float32)
    h, w = d.shape[:2]
    lut = _get_depth_lut(cmap)

    # Reuse per-thread scratch uint8 buffers (zero heap allocation churn during live debug preview!)
    u8 = getattr(_TLS, "cm_u8", None)
    mask = getattr(_TLS, "cm_mask", None)
    if u8 is None or u8.shape != (h, w):
        u8 = np.empty((h, w), dtype=np.uint8)
        mask = np.empty((h, w), dtype=np.uint8)
        _TLS.cm_u8 = u8
        _TLS.cm_mask = mask

    span = max(float(z_max) - float(z_min), 0.1)
    scale = -254.0 / span
    shift = 1.0 + float(z_max) * 254.0 / span
    # Single SIMD fused scale+shift+saturate -> [0..255], clamp valid far pixels >= 1, zero out invalid/NaN via inRange!
    cv2.addWeighted(d, scale, d, 0.0, shift, dst=u8, dtype=cv2.CV_8U)
    cv2.max(u8, 1, dst=u8)
    cv2.inRange(d, 0.25, 6.5, dst=mask)
    cv2.bitwise_and(u8, mask, dst=u8)
    vis = cv2.applyColorMap(u8, lut)

    if annotate:
        n_pix = h * w
        val_pct = (100.0 * float(cv2.countNonZero(mask)) / float(n_pix)) if n_pix else 0.0
        cy, cx = h // 2, w // 2
        patch = d[max(0, cy - 3) : min(h, cy + 4), max(0, cx - 3) : min(w, cx + 4)]
        p_ok = patch[(patch >= 0.25) & (patch <= 6.5)]
        zc_txt = f"{float(np.median(p_ok)):.2f}m" if p_ok.size else "---"
        cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"Depth valid={val_pct:4.1f}% | center={zc_txt}",
            (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 248, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


def bgr_to_qimage_zero_swizzle(bgr: np.ndarray) -> Any:
    """Wrap a contiguous BGR uint8 image as a zero-swizzle `QImage(Format_BGR888)` with lifetime safety."""
    from PySide6.QtGui import QImage

    buf = bgr if (bgr.dtype == np.uint8 and bgr.flags.c_contiguous) else np.ascontiguousarray(bgr, dtype=np.uint8)
    h, w = buf.shape[:2]
    fmt_bgr = getattr(QImage.Format, "Format_BGR888", None)
    if fmt_bgr is not None:
        qimg = QImage(buf.data, w, h, int(buf.strides[0]), fmt_bgr)
        qimg._buf_ref = buf  # type: ignore[attr-defined]
        return qimg
    # Fallback for older Qt builds without Format_BGR888
    rgb = np.ascontiguousarray(cv2.cvtColor(buf, cv2.COLOR_BGR2RGB))
    qimg = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888)
    qimg._buf_ref = rgb  # type: ignore[attr-defined]
    return qimg


def compose_camera_panel(
    cam_id: str,
    rgb_bgr: np.ndarray | None,
    depth_m: np.ndarray | None,
    view_mode: str = "split",
    cmap: int = cv2.COLORMAP_TURBO,
    mirror: bool = False,
    badge: str = "",
    panel_w: int = 480,
    panel_h: int = 360,
    annotate_depth: bool = True,
) -> np.ndarray:
    """Compose a labeled RGB / Depth / Split / Overlay panel for live preview, recording HUD, or clip playback."""
    has_rgb = rgb_bgr is not None and rgb_bgr.size > 0
    has_dep = depth_m is not None and depth_m.size > 0

    want_rgb = has_rgb and (view_mode != "depth" or not has_dep)
    want_dep = has_dep and (view_mode != "rgb" or not has_rgb)

    rgb_v = None
    if want_rgb:
        assert rgb_bgr is not None
        # Resize first (smaller image!) then flip if mirroring to minimize memory traffic
        if rgb_bgr.shape[1] != panel_w or rgb_bgr.shape[0] != panel_h:
            rgb_v = cv2.resize(rgb_bgr, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
        else:
            rgb_v = rgb_bgr.copy()
        if mirror:
            cv2.flip(rgb_v, 1, dst=rgb_v)

    dep_v = None
    if want_dep:
        assert depth_m is not None
        # Decimate depth BEFORE LUT colorization -> cuts colorize cost by 2-4x for thumbnails!
        if depth_m.shape[1] != panel_w or depth_m.shape[0] != panel_h:
            dm_small = cv2.resize(depth_m, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
        else:
            dm_small = depth_m
        if mirror:
            dm_small = np.ascontiguousarray(dm_small[:, ::-1])
        dep_v = render_depth_colormap(dm_small, cmap=cmap, annotate=annotate_depth)

    if want_rgb and want_dep:
        assert rgb_v is not None and dep_v is not None
        if view_mode == "overlay":
            panel = cv2.addWeighted(rgb_v, 0.55, dep_v, 0.45, 0.0)
        else:
            panel = np.hstack([rgb_v, dep_v])
    elif rgb_v is not None:
        panel = rgb_v
    elif dep_v is not None:
        panel = dep_v
    else:
        panel = np.full((panel_h, panel_w, 3), 24, dtype=np.uint8)
        cv2.putText(panel, f"{cam_id}: waiting for frames...", (20, panel_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 170, 210), 2)

    lbl = f"{cam_id} {badge}".strip()
    cv2.rectangle(panel, (0, 0), (min(panel.shape[1], max(210, len(lbl) * 9 + 18)), 28), (16, 20, 28), -1)
    cv2.putText(panel, lbl, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 245, 255), 1, cv2.LINE_AA)
    return panel


class KononectBundlePlayer:
    """Zero-extraction-footprint reader for playing & scrubbing any recorded `kononect_clip_*.zip` bundle!"""

    def __init__(self, zip_path: str | Path) -> None:
        self.zip_path = Path(zip_path)
        if not self.zip_path.exists():
            raise FileNotFoundError(f"Bundle not found: {self.zip_path}")
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="kononect_play_")
        self._tmp_path = Path(self._tmp_dir.name)
        self._caps: dict[str, cv2.VideoCapture] = {}
        self._last_read_fi: dict[str, int] = {}
        self._depth_frames: dict[str, list[bytes]] = {}
        self._depth_dims: dict[str, tuple[int, int]] = {}

        with zipfile.ZipFile(self.zip_path, "r") as zf:
            self.manifest: dict[str, Any] = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.frame_metas: list[dict[str, Any]] = [
                json.loads(ln)
                for ln in zf.read("frames.jsonl").decode("utf-8").splitlines()
                if ln.strip()
            ]
            self.cam_ids: list[str] = list(self.manifest.get("cameras", {}).keys())
            if not self.cam_ids and self.frame_metas:
                self.cam_ids = list(self.frame_metas[0].get("cameras", {}).keys())

            names = set(zf.namelist())
            for cid in self.cam_ids:
                avi_name = f"{cid}_rgb.avi"
                if avi_name in names:
                    dst_avi = self._tmp_path / avi_name
                    dst_avi.write_bytes(zf.read(avi_name))
                    cap = cv2.VideoCapture(str(dst_avi))
                    if cap.isOpened():
                        self._caps[cid] = cap
                dep_name = f"{cid}_depth.kdepz"
                if dep_name in names:
                    raw_kd = zf.read(dep_name)
                    if len(raw_kd) >= 10:
                        magic, ver, w, h = struct.unpack_from("<4sHHH", raw_kd, 0)
                        if magic == _KDEPZ_MAGIC and ver == _KDEPZ_VERSION:
                            self._depth_dims[cid] = (int(w), int(h))
                            chunks: list[bytes] = []
                            pos = 10
                            tot_len = len(raw_kd)
                            while pos + 4 <= tot_len:
                                (sz,) = struct.unpack_from("<I", raw_kd, pos)
                                pos += 4
                                if pos + sz > tot_len:
                                    break
                                chunks.append(raw_kd[pos : pos + sz])
                                pos += sz
                            self._depth_frames[cid] = chunks

        self.num_frames = len(self.frame_metas)
        self.target_fps = float(self.manifest.get("target_fps", 30.0) or 30.0)
        self.privacy_mode = str(self.manifest.get("privacy_mode", "unknown"))

    def read_frame(self, idx: int) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray | None, np.ndarray | None]]]:
        """Seek & decode `(meta, {cam_id: (rgb_bgr, depth_m)})` for frame index `idx`."""
        if self.num_frames <= 0:
            return {}, {}
        fi = max(0, min(self.num_frames - 1, int(idx)))
        meta = self.frame_metas[fi]
        out: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}
        for cid in self.cam_ids:
            rgb = None
            cap = self._caps.get(cid)
            if cap is not None:
                last_fi = self._last_read_fi.get(cid, -1)
                if fi != last_fi + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr = cap.read()
                if ok and fr is not None:
                    rgb = fr
                    self._last_read_fi[cid] = fi
                else:
                    self._last_read_fi.pop(cid, None)
            dep_m = None
            chunks = self._depth_frames.get(cid)
            if chunks is not None and fi < len(chunks):
                w, h = self._depth_dims[cid]
                mm = decode_depth16_kdepz_frame(chunks[fi], w, h)
                dep_m = mm.astype(np.float32) * 0.001
            out[cid] = (rgb, dep_m)
        return meta, out

    def close(self) -> None:
        for cap in self._caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self._caps.clear()
        self._tmp_dir.cleanup()

    def __enter__(self) -> "KononectBundlePlayer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def preview_dataset_bundle(zip_path: str | Path) -> int:
    """Interactive OpenCV player & depth inspector for any recorded `kononect_clip_*.zip` bundle!"""
    win_name = "Kononect Raw Clip Previewer"
    with KononectBundlePlayer(zip_path) as player:
        if player.num_frames == 0:
            print(f"[!] Clip {zip_path} has 0 frames.")
            return 1

        idx = 0
        paused = False
        speed = 1.0
        view_idx = 0
        cmap_idx = 0
        hover_xy = [-1, -1]
        cur_depth_map: list[np.ndarray | None] = [None]
        cur_depth_x0 = [0]
        cur_panel_wh = [480, 360]

        def on_mouse(_evt: int, x: int, y: int, _flags: int, _param: Any) -> None:
            hover_xy[0], hover_xy[1] = x, y

        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win_name, on_mouse)
        last_step_t = time.perf_counter()

        try:
            while True:
                meta, cams = player.read_frame(idx)
                vmode = _VIEW_MODES[view_idx]
                cname, cmap = _DEPTH_CMAPS[cmap_idx]
                panels: list[np.ndarray] = []
                cur_depth_map[0] = None
                cur_depth_x0[0] = 0
                pw, ph = cur_panel_wh[0], cur_panel_wh[1]
                x_cursor = 0
                for cid in player.cam_ids:
                    rgb, dep_m = cams.get(cid, (None, None))
                    p = compose_camera_panel(
                        cid, rgb, dep_m, view_mode=vmode, cmap=cmap, badge=f"[{vmode}/{cname}]", panel_w=pw, panel_h=ph
                    )
                    if cur_depth_map[0] is None and dep_m is not None:
                        cur_depth_map[0] = dep_m
                        cur_depth_x0[0] = (x_cursor + pw) if (rgb is not None and vmode == "split") else x_cursor
                    panels.append(p)
                    x_cursor += p.shape[1]

                mosaic = np.hstack(panels) if panels else np.zeros((ph, pw, 3), dtype=np.uint8)
                bar = np.full((62, mosaic.shape[1], 3), 20, dtype=np.uint8)
                t_rel = float(meta.get("t_rel", 0.0))
                state_s = "PAUSED" if paused else f"PLAY {speed:.1f}x"

                hover_txt = ""
                dm0 = cur_depth_map[0]
                hx, hy = hover_xy[0], hover_xy[1]
                if dm0 is not None and 0 <= hy < ph and cur_depth_x0[0] <= hx < cur_depth_x0[0] + pw:
                    du = int((hx - cur_depth_x0[0]) * dm0.shape[1] / pw)
                    dv = int(hy * dm0.shape[0] / ph)
                    if 0 <= dv < dm0.shape[0] and 0 <= du < dm0.shape[1]:
                        zv = float(dm0[dv, du])
                        hover_txt = f" | cursor Z={zv:.3f}m" if zv > 0.1 else " | cursor Z=---"

                cv2.putText(
                    bar,
                    f"{player.zip_path.name} | {state_s} | f {idx + 1}/{player.num_frames} ({t_rel:5.2f}s) | privacy={player.privacy_mode}{hover_txt}",
                    (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (100, 245, 180),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    bar,
                    "[SPACE] Pause  [A/D] Step  [J/L] +/-1s  [1/2/3] 0.5x/1x/2x  [V] View  [C] Colormap  [Q] Close",
                    (10, 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (175, 190, 210),
                    1,
                    cv2.LINE_AA,
                )
                frac = float(idx + 1) / float(max(player.num_frames, 1))
                cv2.rectangle(bar, (10, 52), (mosaic.shape[1] - 10, 58), (55, 62, 74), -1)
                cv2.rectangle(bar, (10, 52), (10 + int((mosaic.shape[1] - 20) * frac), 58), (80, 180, 255), -1)

                cv2.imshow(win_name, np.vstack([mosaic, bar]))
                key = cv2.waitKey(15) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                    last_step_t = time.perf_counter()
                elif key in (ord("a"), ord(",")):
                    paused = True
                    idx = (idx - 1) % player.num_frames
                elif key in (ord("d"), ord(".")):
                    paused = True
                    idx = (idx + 1) % player.num_frames
                elif key == ord("j"):
                    idx = max(0, idx - int(round(player.target_fps)))
                elif key == ord("l"):
                    idx = min(player.num_frames - 1, idx + int(round(player.target_fps)))
                elif key == ord("1"):
                    speed = 0.5
                elif key == ord("2"):
                    speed = 1.0
                elif key == ord("3"):
                    speed = 2.0
                elif key == ord("v"):
                    view_idx = (view_idx + 1) % len(_VIEW_MODES)
                elif key == ord("c"):
                    cmap_idx = (cmap_idx + 1) % len(_DEPTH_CMAPS)

                if not paused:
                    now = time.perf_counter()
                    dt_frame = 1.0 / max(player.target_fps * speed, 1.0)
                    if (now - last_step_t) >= dt_frame:
                        idx = (idx + 1) % player.num_frames
                        last_step_t = now
        finally:
            try:
                cv2.destroyWindow(win_name)
            except Exception:
                pass
    return 0


def _render_minimal_hud_banner(
    title: str,
    subtitle: str,
    progress_frac: float = -1.0,
    width: int = 760,
    height: int = 104,
) -> np.ndarray:
    """Ultra-lightweight zero-image status HUD (`<0.2 ms`) for distraction-free high-Hz recording."""
    hud = np.full((height, width, 3), (20, 22, 28), dtype=np.uint8)
    cv2.circle(hud, (22, 28), 7, (50, 65, 255), -1)
    cv2.putText(hud, title[:88], (38, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 175), 1, cv2.LINE_AA)
    cv2.putText(hud, subtitle[:102], (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (185, 200, 220), 1, cv2.LINE_AA)
    if progress_frac >= 0.0:
        frac = max(0.0, min(1.0, float(progress_frac)))
        cv2.rectangle(hud, (16, 76), (width - 16, 90), (50, 56, 68), -1)
        bw = int((width - 32) * frac)
        if bw > 0:
            cv2.rectangle(hud, (16, 76), (16 + bw, 90), (80, 165, 255), -1)
    return hud


def run_live_preview(
    cam_specs: list[str],
    calibration: Path | None = None,
    privacy: PrivacyMode = "none",
    fps: float = 30.0,
    contributor: str = "",
    notes: str = "",
    save_dir: Path | None = None,
    rec_preview_fps: float = 6.0,
    blur_mode: BlurMode = "during",
) -> Path | None:
    """Live RGB + Colorized Metric Depth camera previewer with decoupled `[R]` high-Hz raw recording & `[S]` snapshots!

    Display refresh is decoupled from capture & async disk writing: while recording, preview automatically
    throttles to a minimal `<= 6 Hz` thumbnail (press `[P]` to toggle zero-image Minimal Status HUD) so
    60–120+ Hz recording never lags!
    """
    nodes = [_parse_recorder_cam_spec(spec, i) for i, spec in enumerate(cam_specs)]
    cal = RigCalibration.load(calibration) if (calibration and calibration.exists()) else None
    if cal is not None:
        for cid, entry in cal.cameras.items():
            for n in nodes:
                if n.cam_id == cid:
                    n.intrinsics = entry.intrinsics
                    n.extrinsics = entry.extrinsics
    rig = _LightweightCaptureRig(nodes)

    out_root = save_dir if save_dir is not None else (Path.home() / "Documents" / "KononectRecordings")
    out_root.mkdir(parents=True, exist_ok=True)
    win_name = "Kononect Live Previewer & Raw Recorder"
    view_idx = 0
    cmap_idx = 0
    mirror = False
    minimal_rec_hud = False
    rec: KononectDatasetRecorder | None = None
    rec_zip_target: Path | None = None
    rec_t0 = 0.0
    last_saved_zip: Path | None = None
    toast_msg = ""
    toast_until = 0.0
    period = 1.0 / max(fps, 1.0)
    next_rec_t = 0.0
    idle_disp_period = 1.0 / 25.0
    rec_disp_period = 1.0 / max(1.0, min(float(rec_preview_fps), 15.0)) if rec_preview_fps > 0.0 else 0.25
    next_disp_t = 0.0
    last_mv: MultiViewFrame | None = None

    try:
        with _HighResTimerScope(fps > 45.0), rig:
            cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
            while True:
                now = time.perf_counter()
                if rec is not None:
                    if now >= next_rec_t:
                        mv = rig.grab_sync()
                        if mv is not None:
                            last_mv = mv
                            rec.write_frame(mv)
                        next_rec_t += period
                        if now - next_rec_t > period * 2.0:
                            next_rec_t = now + period
                elif now >= next_disp_t:
                    mv = rig.grab_sync()
                    if mv is not None:
                        last_mv = mv

                disp_period = rec_disp_period if rec is not None else idle_disp_period
                if now < next_disp_t:
                    # Wait tightly until whichever comes sooner: next recording frame or next display refresh
                    next_wake = min(next_rec_t, next_disp_t) if rec is not None else next_disp_t
                    _wait_until(next_wake)
                    continue
                next_disp_t = now + disp_period
                mv = last_mv

                active_cam_err: KinectError | None = None
                for n in nodes:
                    n_err = getattr(n, "last_error", None)
                    if n_err is not None and active_cam_err is None:
                        active_cam_err = n_err

                if rec is not None and (minimal_rec_hud or rec_preview_fps <= 0.0) and active_cam_err is None:
                    el = max(now - rec_t0, 1e-3)
                    eff_hz = rec.frames_written / el
                    disp_img = _render_minimal_hud_banner(
                        f"REC RAW ({privacy}) {el:5.1f}s | {rec.frames_written}f ({eff_hz:5.1f} Hz) | q={rec.queue_depth}/{rec._queue_size}",
                        "[R] Stop & Save .zip   [P] Toggle Thumbnail Preview   [Q] Quit",
                    )
                else:
                    vmode = _VIEW_MODES[view_idx]
                    cname, cmap = _DEPTH_CMAPS[cmap_idx]
                    pw, ph = (320, 240) if rec is not None else (480, 360)
                    panels: list[np.ndarray] = []
                    for n in nodes:
                        o = mv.observations.get(n.cam_id) if mv is not None else None
                        n_err = getattr(n, "last_error", None)
                        extra_tag = ""
                        if isinstance(n, KinectNode):
                            tr = "STOCK ISO" if n.stock_mode else "MODDED BULK"
                            extra_tag = f"Kinect {n.kinect_model} {tr} "
                        fps_s = f"{o.fps:.0f}fps" if o is not None else "0fps"
                        p = compose_camera_panel(
                            n.cam_id,
                            o.rgb_bgr if o is not None else None,
                            o.depth_m if o is not None else None,
                            view_mode=vmode,
                            cmap=cmap,
                            mirror=mirror,
                            badge=f"({extra_tag}{fps_s})",
                            panel_w=pw,
                            panel_h=ph,
                            annotate_depth=(rec is None),
                        )
                        if n_err is not None:
                            cv2.rectangle(p, (8, 36), (p.shape[1] - 8, 122), (24, 24, 150), -1)
                            cv2.putText(p, f"ERROR: {n_err.title}", (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
                            cv2.putText(p, n_err.summary[:72], (16, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 235, 255), 1, cv2.LINE_AA)
                            if n_err.fixes:
                                cv2.putText(p, f"Fix: {n_err.fixes[0][:72]}", (16, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 240, 255), 1, cv2.LINE_AA)
                        panels.append(p)

                    mosaic = np.hstack(panels) if panels else np.zeros((ph, pw, 3), dtype=np.uint8)
                    bar = np.full((62, mosaic.shape[1], 3), 20, dtype=np.uint8)
                    if active_cam_err is not None:
                        status = f"KINECT ERROR [{active_cam_err.code}]: {active_cam_err.title} — press [Q] for full fix steps"
                        col = (90, 110, 255)
                        tx_x = 12
                    elif rec is not None:
                        el = max(now - rec_t0, 1e-3)
                        eff_hz = rec.frames_written / el
                        status = f"REC RAW ({privacy}) {el:5.1f}s | {rec.frames_written}f ({eff_hz:5.1f}Hz) q={rec.queue_depth} — [R] STOP  [P] Minimal HUD"
                        col = (80, 100, 255)
                        cv2.circle(bar, (16, 20), 6, (40, 50, 255), -1)
                        tx_x = 30
                    elif now < toast_until and toast_msg:
                        status = toast_msg
                        col = (90, 250, 170)
                        tx_x = 12
                    else:
                        status = f"LIVE PREVIEW | view={vmode} cmap={cname} mirror={'ON' if mirror else 'OFF'} | target={fps:.0f}Hz privacy={privacy}"
                        col = (120, 235, 255)
                        tx_x = 12

                    cv2.putText(bar, status, (tx_x, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
                    cv2.putText(
                        bar,
                        "[R] Start/Stop Record  [P] Minimal HUD  [D] View  [C] Colormap  [M] Mirror  [S] Snapshot  [Q] Quit",
                        (12, 48),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (175, 190, 210),
                        1,
                        cv2.LINE_AA,
                    )
                    disp_img = np.vstack([mosaic, bar])

                cv2.imshow(win_name, disp_img)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("p"):
                    minimal_rec_hud = not minimal_rec_hud
                elif key == ord("d"):
                    view_idx = (view_idx + 1) % len(_VIEW_MODES)
                elif key == ord("c"):
                    cmap_idx = (cmap_idx + 1) % len(_DEPTH_CMAPS)
                elif key == ord("m"):
                    mirror = not mirror
                elif key == ord("s") and mv is not None:
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    n_snaps = 0
                    for cid, o in mv.observations.items():
                        if o.rgb_bgr is not None:
                            cv2.imwrite(str(out_root / f"snap_{stamp}_{cid}_rgb.png"), o.rgb_bgr)
                            n_snaps += 1
                        if o.depth_m is not None:
                            dmm = _depth_m_to_mm_u16(o.depth_m)
                            cv2.imwrite(str(out_root / f"snap_{stamp}_{cid}_depth_mm16.png"), dmm)
                            cv2.imwrite(str(out_root / f"snap_{stamp}_{cid}_depth_vis.png"), render_depth_colormap(o.depth_m, cmap=cmap))
                            n_snaps += 1
                    toast_msg = f"Saved {n_snaps} snapshot file(s) -> {out_root}"
                    toast_until = now + 4.0
                elif key == ord("r"):
                    if rec is None:
                        stamp = time.strftime("%Y%m%d_%H%M%S")
                        rec_zip_target = out_root / f"kononect_clip_{stamp}.zip"
                        rec = KononectDatasetRecorder(
                            out_dir=rec_zip_target.with_suffix(""),
                            nodes=nodes,
                            privacy=privacy,
                            target_fps=fps,
                            contributor=contributor,
                            notes=notes,
                            calibration=cal,
                            blur_mode=blur_mode,
                        )
                        rec_t0 = now
                        next_rec_t = now
                        next_disp_t = now
                    else:
                        zp = rec.finalize_bundle(rec_zip_target)
                        ver = verify_dataset_bundle(zp)
                        last_saved_zip = zp
                        rec = None
                        rec_zip_target = None
                        toast_msg = f"Verified {zp.name} ({ver['size_mb']:.1f} MB, {ver['frames']}f)!"
                        toast_until = now + 6.0
    finally:
        if rec is not None:
            zp = rec.finalize_bundle(rec_zip_target)
            last_saved_zip = zp
        try:
            cv2.destroyWindow(win_name)
        except Exception:
            pass
    # If the user closed live preview after a Kinect stream error and no clip was saved, surface full fix checklist!
    if last_saved_zip is None:
        for n in nodes:
            err_n = getattr(n, "last_error", None)
            if err_n is not None:
                raise err_n
    return last_saved_zip


def _auto_discover_cam_specs(target_fps: float = 30.0) -> tuple[list[str], dict[str, Any]]:
    """Auto-discover all connected Kinects, PS3 Eyes, and webcams into CLI camera specs."""
    found = discover_all_cameras(probe_webcams=True)
    specs = [f"kinect:{i}:rgbd:auto" for i in range(len(found.get("kinects", [])))]
    ps3_mode = "320x240@125" if float(target_fps) >= 90.0 else "640x480@50"
    specs += [f"ps3eye:{i}:{ps3_mode}" for i in range(len(found.get("ps3_eyes", [])))]
    specs += [w["spec"] for w in found.get("webcams", [])]
    return specs, found


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `kononect-record` community training dataset recorder."""
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(
        description=(
            "Kononect Community Dataset Recorder — record high-Hz (30–120+ Hz) lossless-depth .zip clips "
            "(CLI recording defaults to zero-preview headless for max FPS!)."
        )
    )
    ap.add_argument("--list", action="store_true", help="List connected Kinects, PS3 Eyes, and webcams")
    ap.add_argument("--smoke-test", action="store_true", help="Verify Fluent UI + OpenCV + NumPy + libusb startup and exit 0")
    ap.add_argument("--smoke-out", type=Path, default=None, help="Optional file path to write smoke-test status line")
    ap.add_argument("--verify", type=Path, default=None, help="Verify an existing recorded .zip dataset bundle and exit")
    ap.add_argument("--play", type=Path, default=None, help="Preview / play back a recorded kononect_clip_*.zip bundle")
    ap.add_argument("--preview", action="store_true", help="Open live RGB + Colorized Depth camera previewer with [R] instant raw recording")
    ap.add_argument(
        "--cam",
        action="append",
        default=[],
        help="Camera spec (repeatable), e.g. --cam kinect:0:rgbd:auto --cam ps3eye:0:640x480@50 --cam webcam:0:640x480@30 (omit to auto-detect all connected cameras)",
    )
    ap.add_argument("--calibration", type=Path, default=None, help="Optional multikonnect_rig.json to bundle alongside clip")
    ap.add_argument("--duration", type=float, default=60.0, help="Recording length in seconds (default: 60)")
    ap.add_argument("--fps", type=float, default=30.0, help="Target capture FPS (e.g. 30, 60, 120; default: 30)")
    ap.add_argument(
        "--privacy",
        choices=("blur-face", "depth-and-pose", "none"),
        default="blur-face",
        help="Privacy mode: 'blur-face' (default, blurs faces), 'depth-and-pose' (no RGB video), or 'none'",
    )
    ap.add_argument(
        "--blur-mode",
        choices=("during", "after"),
        default="during",
        help=(
            "Face-blurring timing for --privacy blur-face: "
            "'during' (default, standard live blur before disk) or "
            "'after' (fast recording, blurs temp RGB after capture before .zip bundling & deletes raw temp)"
        ),
    )
    ap.add_argument("--guided", action="store_true", help="Show guided 6-stage pose choreography prompts (throttled <=6 Hz HUD)")
    ap.add_argument("--countdown", type=int, default=4, help="Countdown seconds before recording starts (default: 4)")
    ap.add_argument("--contributor", type=str, default="", help="Optional Discord handle / contributor name")
    ap.add_argument("--notes", type=str, default="", help="Optional notes (e.g. room lighting, camera angles, poses)")
    ap.add_argument("--out", type=Path, default=None, help="Output .zip path (default: kononect_clip_<timestamp>.zip)")
    ap.add_argument("--no-gui", action="store_true", help="Force strict zero-preview headless recording (default for non-guided CLI)")
    ap.add_argument("--preview-rec", action="store_true", help="Enable minimal throttled (<=6 Hz) live preview thumbnail during CLI recording")
    ap.add_argument(
        "--preview-fps",
        type=float,
        default=None,
        help="Preview refresh rate in Hz during recording (0 = headless zero-preview [default for CLI], 6 = minimal throttled preview)",
    )
    ap.add_argument("--gui", action="store_true", help="Open friendly one-click graphical recorder launcher")
    args = ap.parse_args(raw_argv)

    if args.smoke_test:
        has_fluent = _is_fluent_recorder_available()
        found = discover_all_cameras(probe_webcams=False)
        msg = f"KONONECT_RECORDER_SMOKE_OK fluent={has_fluent} kinects={len(found.get('kinects', []))} blur_default=True"
        print(msg)
        if args.smoke_out is not None:
            args.smoke_out.write_text(msg + "\n", encoding="utf-8")
        return 0

    if args.verify is not None:
        rep = verify_dataset_bundle(args.verify)
        print(json.dumps(rep, indent=2))
        return 0

    if args.play is not None:
        return preview_dataset_bundle(args.play)

    if args.preview:
        specs = list(args.cam)
        found: dict[str, Any] = {}
        if not specs:
            specs, found = _auto_discover_cam_specs(target_fps=args.fps)
        if not specs:
            if found.get("kinect_aux_no_power"):
                print(
                    "[!] Kinect USB motor/hub detected, but Xbox NUI Camera (045E:02AE) is missing!\n"
                    "    Check that the Kinect's external 12V wall power brick is plugged in (green LED ON).",
                    file=sys.stderr,
                )
            else:
                print(
                    "[!] No cameras detected. Plug in your Xbox 360 Kinect (12V wall power + WinUSB via Zadig), "
                    "PS3 Eye, or webcam and try again.",
                    file=sys.stderr,
                )
            return 1
        try:
            saved = run_live_preview(
                cam_specs=specs,
                calibration=args.calibration,
                privacy=args.privacy,  # type: ignore[arg-type]
                fps=args.fps,
                contributor=args.contributor,
                notes=args.notes,
                rec_preview_fps=float(args.preview_fps) if args.preview_fps is not None else 6.0,
                blur_mode=args.blur_mode,  # type: ignore[arg-type]
            )
        except KinectError as exc:
            print(f"\n{exc}\n", file=sys.stderr)
            return 2
        if saved is not None:
            print(f"[+] Saved raw clip from preview -> {saved.resolve()}")
        return 0

    # Open desktop GUI launcher ONLY when explicitly requested (`--gui`) OR invoked with zero CLI args (e.g. double-clicked .exe).
    # Passing ANY CLI recording flag (--cam, --fps, --duration, --out, --no-gui, --privacy, etc.) NEVER launches the GUI!
    if args.gui or len(raw_argv) == 0:
        try:
            return launch_recorder_gui()
        except Exception as exc:
            print(f"[!] GUI launcher unavailable ({exc}); falling back to CLI help.", flush=True)
            args.list = True

    if args.list:
        found = discover_all_cameras()
        print(json.dumps(found, indent=2))
        print(
            "\nQuickstart — High-Hz Headless CLI & Live Preview (Stock or Modded Kinect 1414/1473 — no webcam needed!):\n"
            "  120 Hz Fast Blur-After: kononect-record --fps 120 --duration 30 --privacy blur-face --blur-mode after --out clip_120hz.zip\n"
            "  120 Hz Raw Headless:    kononect-record --fps 120 --duration 30 --privacy none --out clip_120hz.zip\n"
            "  Raw Kinect 120 Hz:      kononect-record --cam kinect:0:rgbd:auto --fps 120 --duration 30 --privacy none\n"
            "  Guided + 6 Hz HUD:      kononect-record --cam kinect:0:rgbd:auto --guided --preview-fps 6\n"
            "  Live Previewer:         kononect-record --preview\n"
            "  Play Clip .zip:         kononect-record --play kononect_clip_YYYYMMDD.zip\n"
            "  Desktop GUI Launcher:   kononect-record --gui\n"
        )
        return 0

    specs = list(args.cam)
    if not specs:
        specs, found = _auto_discover_cam_specs(target_fps=args.fps)
        if not specs:
            if found.get("kinect_aux_no_power"):
                print(
                    "[!] Kinect USB motor/hub detected, but Xbox NUI Camera (045E:02AE) is missing!\n"
                    "    Check that the Kinect's external 12V wall power brick is plugged in (green LED ON).",
                    file=sys.stderr,
                )
            else:
                print(
                    "[!] No cameras detected. Plug in your Xbox 360 Kinect (12V wall power + WinUSB via Zadig), "
                    "PS3 Eye, or webcam — or specify cameras explicitly with --cam (see `kononect-record --list`).",
                    file=sys.stderr,
                )
            return 1

    # CLI recording defaults to ZERO-PREVIEW HEADLESS (`preview_fps=0.0`) unless `--guided`, `--preview-rec`,
    # or `--preview-fps > 0` is explicitly requested (`--no-gui` always overrides to strict 0.0!).
    if args.no_gui:
        effective_preview_fps = 0.0
    elif args.preview_fps is not None:
        effective_preview_fps = max(0.0, float(args.preview_fps))
    elif args.guided or args.preview_rec:
        effective_preview_fps = 6.0
    else:
        effective_preview_fps = 0.0

    try:
        return _run_recording_session(
            cam_specs=specs,
            calibration=args.calibration,
            duration=args.duration,
            fps=args.fps,
            privacy=args.privacy,  # type: ignore[arg-type]
            guided=args.guided,
            countdown=args.countdown,
            contributor=args.contributor,
            notes=args.notes,
            out_zip=args.out,
            no_gui=(effective_preview_fps <= 0.0),
            preview_fps=effective_preview_fps,
            blur_mode=args.blur_mode,  # type: ignore[arg-type]
        )
    except KinectError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2


def _parse_recorder_cam_spec(spec: str, idx: int) -> CameraNode:
    """Zero-ML-dependency camera spec parser supporting kinect, ps3eye, webcam/uvc, and rtsp/http streams."""
    spec_s = spec.strip()
    low_s = spec_s.lower()
    if low_s.startswith(("rtsp://", "http://", "https://", "url:")):
        url = spec_s[4:] if low_s.startswith("url:") else spec_s
        return UVCCameraNode(cam_id=f"netcam{idx}", device_index=url, width=640, height=480, fps=30)

    parts = [p.strip() for p in spec_s.split(":")]
    kind = parts[0].lower()
    dev_idx = int(parts[1]) if len(parts) > 1 and parts[1] else idx
    if kind == "kinect":
        mod = CameraModality(parts[2].lower()) if len(parts) > 2 and parts[2] else CameraModality.RGBD
        prof = parts[3] if len(parts) > 3 and parts[3] else "auto"
        return KinectNode(cam_id=f"kinect{dev_idx}", device_index=dev_idx, modality=mod, profile=prof)
    if kind in ("ps3eye", "pseye"):
        w, h, fps = 640, 480, 50
        if len(parts) > 2 and parts[2]:
            rf = parts[2].lower()
            res_s, fps_s = rf.split("@", 1) if "@" in rf else (rf, str(fps))
            fps = int(fps_s)
            if "x" in res_s:
                w, h = (int(x) for x in res_s.split("x", 1))
        backend = parts[3].lower() if len(parts) > 3 and parts[3] else "auto"
        return PS3EyeNode(
            cam_id=f"ps3eye{dev_idx}",
            device_index=dev_idx,
            width=w,
            height=h,
            fps=fps,
            backend=backend,
            auto_exposure=True,
        )
    if kind in ("uvc", "webcam", "cam"):
        w, h, fps, hfov, flip_x = 640, 480, 30, 68.0, False
        if len(parts) > 2 and parts[2]:
            rf = parts[2].lower()
            res_s, fps_s = rf.split("@", 1) if "@" in rf else (rf, str(fps))
            fps = int(fps_s)
            if "x" in res_s:
                w, h = (int(x) for x in res_s.split("x", 1))
        for ex in parts[3:]:
            exl = ex.lower()
            if exl in ("flip", "mirror"):
                flip_x = True
            elif exl.startswith("fov"):
                hfov = float(exl[3:])
        return UVCCameraNode(
            cam_id=f"webcam{dev_idx}" if kind != "uvc" else f"uvc{dev_idx}",
            device_index=dev_idx, width=w, height=h, fps=fps, hfov_deg=hfov, flip_x=flip_x,
        )
    raise ValueError(f"Unknown camera spec '{spec}'")


class _LightweightCaptureRig:
    """Zero-ML-dependency multi-camera soft-sync rig used by standalone `KononectRecorder.exe`."""

    def __init__(self, nodes: list[CameraNode], max_skew_s: float = 0.050, *, skip_failed_aux: bool = False) -> None:
        self.nodes = {n.cam_id: n for n in nodes}
        self.max_skew_s = float(max_skew_s)
        self.skip_failed_aux = bool(skip_failed_aux)
        self.skipped_cameras: list[tuple[str, str]] = []

    def __enter__(self) -> "_LightweightCaptureRig":
        started: list[CameraNode] = []
        self.skipped_cameras.clear()
        failed_ids: list[str] = []
        try:
            for cid, n in list(self.nodes.items()):
                try:
                    n.start()
                    started.append(n)
                except Exception as exc:
                    is_depth_anchor = isinstance(n, KinectNode) or n.modality in (CameraModality.RGBD, CameraModality.DEPTH)
                    if self.skip_failed_aux and (not is_depth_anchor) and len(self.nodes) >= 2:
                        failed_ids.append(cid)
                        self.skipped_cameras.append((cid, str(exc)))
                        continue
                    raise
            for cid in failed_ids:
                self.nodes.pop(cid, None)
        except Exception:
            for n in reversed(started):
                try:
                    n.stop()
                except Exception:
                    pass
            raise
        return self

    def __exit__(self, *args: Any) -> None:
        for n in self.nodes.values():
            try:
                n.stop()
            except Exception:
                pass

    def grab_sync(self) -> MultiViewFrame | None:
        raw = {cid: obs for cid, n in self.nodes.items() if (obs := n.get_latest()) is not None}
        if not raw:
            return None
        newest = max(o.timestamp for o in raw.values())
        fresh = {cid: o for cid, o in raw.items() if (newest - o.timestamp) <= self.max_skew_s} or raw
        oldest = min(o.timestamp for o in fresh.values())
        return MultiViewFrame(timestamp=newest, observations=fresh, max_skew_ms=float((newest - oldest) * 1000.0))


def _run_recording_session(
    cam_specs: list[str],
    calibration: Path | None = None,
    duration: float = 60.0,
    fps: float = 30.0,
    privacy: PrivacyMode = "blur-face",
    guided: bool = True,
    countdown: int = 4,
    contributor: str = "",
    notes: str = "",
    out_zip: Path | None = None,
    no_gui: bool = False,
    *,
    blur_mode: BlurMode = "during",
    preview_fps: float | None = None,
    minimal_hud: bool = False,
    stop_event: threading.Event | None = None,
    status_callback: Callable[[dict[str, Any]], None] | None = None,
    preview_sink: Callable[[MultiViewFrame, dict[str, Any]], None] | None = None,
) -> int:
    nodes = [_parse_recorder_cam_spec(spec, i) for i, spec in enumerate(cam_specs)]
    cal = RigCalibration.load(calibration) if (calibration and calibration.exists()) else None
    if cal is not None:
        for cid, entry in cal.cameras.items():
            for n in nodes:
                if n.cam_id == cid:
                    n.intrinsics = entry.intrinsics
                    n.extrinsics = entry.extrinsics
    rig = _LightweightCaptureRig(nodes)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    target_zip = out_zip if out_zip is not None else Path(f"kononect_clip_{stamp}.zip")
    work_dir = target_zip.with_suffix("")

    # Resolve preview refresh rate: `no_gui=True` always enforces strict zero-preview headless (`0.0 Hz`)!
    if no_gui:
        eff_preview_fps = 0.0
    elif preview_fps is not None:
        eff_preview_fps = max(0.0, min(float(preview_fps), 30.0))
    else:
        eff_preview_fps = 6.0 if (guided or not no_gui) else 0.0
    use_cv_window = (eff_preview_fps > 0.0) and (preview_sink is None)
    cv_win_name = "Kononect Dataset Recorder"
    cv_win_opened = False
    hud_only = bool(minimal_hud)

    prev_mode_s = "headless (0 Hz)" if not use_cv_window and preview_sink is None else (
        f"embedded ({eff_preview_fps:.0f} Hz)" if preview_sink is not None else f"minimal ({eff_preview_fps:.0f} Hz)"
    )
    blur_tag = f" ({blur_mode})" if privacy == "blur-face" else ""
    print(
        f"[*] Kononect Community Recorder | cameras={[n.cam_id for n in nodes]} | "
        f"target={fps:.0f} Hz | duration={duration:.0f}s | privacy={privacy}{blur_tag} | preview={prev_mode_s}",
        flush=True,
    )
    rec = KononectDatasetRecorder(
        out_dir=work_dir,
        nodes=nodes,
        privacy=privacy,
        target_fps=fps,
        contributor=contributor,
        notes=notes,
        calibration=cal,
        blur_mode=blur_mode,
    )

    period = 1.0 / max(fps, 1.0)
    preview_period = (1.0 / eff_preview_fps) if eff_preview_fps > 0.0 else 0.0
    status_period = 0.20  # 5 Hz UI status callback / 1 Hz console progress
    last_console_t = 0.0
    last_status_t = 0.0
    last_preview_t = 0.0
    user_aborted_cd = False

    def _guided_prompt(frac: float) -> tuple[str, str]:
        if guided:
            for f0, f1, prm, tp in GUIDED_SEGMENTS:
                if f0 <= frac <= f1:
                    return prm, tp
        return ("RECORDING", "Move naturally across the capture volume")

    try:
        with _HighResTimerScope(fps > 45.0), rig:
            if float(countdown) > 0.0:
                t_cd0 = time.perf_counter()
                last_cd_sec = -1
                while (time.perf_counter() - t_cd0) < float(countdown):
                    if stop_event is not None and stop_event.is_set():
                        user_aborted_cd = True
                        return 0
                    for n in nodes:
                        err_n = getattr(n, "last_error", None)
                        if err_n is not None:
                            raise err_n
                    now = time.perf_counter()
                    rem = max(0.0, float(countdown) - (now - t_cd0))
                    rem_i = int(math.ceil(rem))
                    if rem_i != last_cd_sec:
                        last_cd_sec = rem_i
                        if not use_cv_window and preview_sink is None:
                            print(f"[*] Starting in {rem_i}s...", flush=True)
                    if status_callback is not None and (now - last_status_t) >= status_period:
                        last_status_t = now
                        status_callback({"phase": "countdown", "remaining_s": rem, "frames": 0, "hz": 0.0, "prompt": f"STARTING IN {rem:.1f}s", "tip": "Step into frame!"})

                    if (use_cv_window or preview_sink is not None) and (now - last_preview_t) >= max(preview_period, 0.125):
                        last_preview_t = now
                        mv_cd = rig.grab_sync()
                        if mv_cd is not None:
                            if preview_sink is not None:
                                preview_sink(mv_cd, {"phase": "countdown", "remaining_s": rem, "prompt": f"STARTING IN {rem:.1f}s", "tip": "Step into frame!"})
                            elif use_cv_window:
                                if hud_only:
                                    hud = _render_minimal_hud_banner(
                                        f"STARTING IN {rem:.1f}s — Step into frame!",
                                        "[P] Toggle Thumbnail Preview   [Q] Cancel",
                                    )
                                else:
                                    panels = []
                                    for n in nodes:
                                        o = mv_cd.observations.get(n.cam_id)
                                        panels.append(
                                            compose_camera_panel(
                                                n.cam_id,
                                                o.rgb_bgr if (o is not None and privacy != "depth-and-pose") else None,
                                                o.depth_m if o is not None else None,
                                                view_mode="split",
                                                badge=f"({n.modality.value})",
                                                panel_w=320,
                                                panel_h=240,
                                                annotate_depth=False,
                                            )
                                        )
                                    hud = np.hstack(panels)
                                    cv2.putText(hud, f"STARTING IN {rem:.1f}s — Step into frame!", (14, hud.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 230, 255), 2)
                                cv2.imshow(cv_win_name, hud)
                                cv_win_opened = True
                                key = cv2.waitKey(1) & 0xFF
                                if key in (ord("q"), 27):
                                    user_aborted_cd = True
                                    return 0
                                elif key == ord("p"):
                                    hud_only = not hud_only
                    else:
                        if stop_event is not None:
                            if stop_event.wait(timeout=0.02):
                                user_aborted_cd = True
                                return 0
                        else:
                            time.sleep(0.02)

            stop_hint = "press [Q] to finish early!" if use_cv_window else "press Ctrl+C to finish early!"
            print(f"[*] RECORDING STARTED — {stop_hint}", flush=True)
            t_rec0 = time.perf_counter()
            t_next = t_rec0
            last_console_t = t_rec0
            last_preview_t = 0.0
            last_status_t = 0.0
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                now = time.perf_counter()
                elapsed = now - t_rec0
                if elapsed >= float(duration):
                    break
                if now < t_next:
                    if not _wait_until(min(t_next, t_rec0 + float(duration)), stop_event):
                        break
                    now = time.perf_counter()
                    elapsed = now - t_rec0
                    if elapsed >= float(duration):
                        break
                t_next += period
                if now - t_next > period * 2.0:
                    t_next = now + period

                mv = rig.grab_sync()
                if mv is None:
                    for n in nodes:
                        err_n = getattr(n, "last_error", None)
                        if err_n is not None:
                            raise err_n
                    continue
                rec.write_frame(mv)

                # Zero-overhead console telemetry at 1 Hz when headless
                if not use_cv_window and preview_sink is None and (now - last_console_t) >= 1.0:
                    last_console_t = now
                    eff_hz = rec.frames_written / max(elapsed, 1e-3)
                    print(
                        f"  [REC] {elapsed:5.1f}/{duration:.0f}s | {rec.frames_written}f ({eff_hz:5.1f} Hz) | "
                        f"q={rec.queue_depth}/{rec._queue_size} | drops={rec.frames_dropped}",
                        flush=True,
                    )

                # Lightweight 5 Hz status callback for responsive GUI status HUD (zero image copies!)
                if status_callback is not None and (now - last_status_t) >= status_period:
                    last_status_t = now
                    frac = min(1.0, elapsed / max(float(duration), 1e-3))
                    prompt, tip = _guided_prompt(frac)
                    eff_hz = rec.frames_written / max(elapsed, 1e-3)
                    status_callback(
                        {
                            "phase": "recording",
                            "elapsed_s": elapsed,
                            "duration_s": float(duration),
                            "frac": frac,
                            "frames": rec.frames_written,
                            "hz": eff_hz,
                            "queue_depth": rec.queue_depth,
                            "queue_capacity": rec._queue_size,
                            "drops": rec.frames_dropped,
                            "prompt": prompt,
                            "tip": tip,
                        }
                    )

                # Decoupled throttled preview (ONLY when explicitly enabled; NEVER runs on every capture tick!)
                if (use_cv_window or preview_sink is not None) and preview_period > 0.0 and (now - last_preview_t) >= preview_period:
                    last_preview_t = now
                    frac = min(1.0, elapsed / max(float(duration), 1e-3))
                    prompt, tip = _guided_prompt(frac)
                    eff_hz = rec.frames_written / max(elapsed, 1e-3)
                    if preview_sink is not None:
                        preview_sink(
                            mv,
                            {
                                "phase": "recording",
                                "elapsed_s": elapsed,
                                "duration_s": float(duration),
                                "frac": frac,
                                "frames": rec.frames_written,
                                "hz": eff_hz,
                                "prompt": prompt,
                                "tip": tip,
                            },
                        )
                    elif use_cv_window:
                        if hud_only:
                            disp = _render_minimal_hud_banner(
                                f"REC {elapsed:4.1f}/{duration:.0f}s | {rec.frames_written}f ({eff_hz:5.1f}Hz) q={rec.queue_depth} | {prompt}",
                                f"{tip}   |   [P] Thumbnail  [Q] Stop",
                                progress_frac=frac,
                            )
                        else:
                            panels = []
                            for n in nodes:
                                o = mv.observations.get(n.cam_id)
                                panels.append(
                                    compose_camera_panel(
                                        n.cam_id,
                                        o.rgb_bgr if (o is not None and privacy != "depth-and-pose") else None,
                                        o.depth_m if o is not None else None,
                                        view_mode="split",
                                        badge=f"{o.fps if o else 0:.0f}fps",
                                        panel_w=320,
                                        panel_h=240,
                                        annotate_depth=False,
                                    )
                                )
                            mosaic = np.hstack(panels)
                            bar = np.full((62, mosaic.shape[1], 3), 24, dtype=np.uint8)
                            cv2.putText(
                                bar,
                                f"REC {elapsed:4.1f}/{duration:.0f}s ({rec.frames_written}f @ {eff_hz:.0f}Hz) | {prompt}: {tip}"[:96],
                                (10, 24),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.46,
                                (80, 255, 160),
                                1,
                                cv2.LINE_AA,
                            )
                            bw = int((mosaic.shape[1] - 20) * frac)
                            cv2.rectangle(bar, (10, 38), (mosaic.shape[1] - 10, 52), (60, 65, 75), -1)
                            if bw > 0:
                                cv2.rectangle(bar, (10, 38), (10 + bw, 52), (60, 120, 255), -1)
                            disp = np.vstack([mosaic, bar])
                        cv2.imshow(cv_win_name, disp)
                        cv_win_opened = True
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break
                        elif key == ord("p"):
                            hud_only = not hud_only
    except KeyboardInterrupt:
        print("\n[*] Ctrl+C received — flushing async write queue & finalizing .zip bundle...", flush=True)
    finally:
        if cv_win_opened:
            try:
                cv2.destroyWindow(cv_win_name)
            except Exception:
                pass
        if status_callback is not None and not user_aborted_cd:
            status_callback(
                {
                    "phase": "finalizing",
                    "frames": rec.frames_written,
                    "queue_depth": rec.queue_depth,
                    "blur_after": (privacy == "blur-face" and blur_mode == "after"),
                }
            )
        if rec.frames_written > 0:
            bundle_path = rec.finalize_bundle(target_zip)
        else:
            rec.close(cleanup_temp=True)
            try:
                if target_zip.exists():
                    target_zip.unlink()
            except Exception:
                pass
            bundle_path = None

    if user_aborted_cd:
        return 0

    if bundle_path is None or not bundle_path.exists():
        for n in nodes:
            err_n = getattr(n, "last_error", None)
            if err_n is not None:
                raise err_n
        raise KinectError(
            code="KINECT_EMPTY_RECORDING",
            title="No Frames Captured",
            summary="Recording finished with 0 frames captured from the selected camera(s).",
            fixes=(
                "Click 'Live Camera Previewer' first to verify your Kinect shows live RGB + Depth frames.",
                "Confirm the Kinect's 12V wall power brick is plugged in and 'Xbox NUI Camera' uses WinUSB in Zadig.",
            ),
        )

    ver = verify_dataset_bundle(bundle_path)
    st = rec.write_stats()
    print("\n" + "=" * 72)
    print(f"[+] DATASET BUNDLE READY & VERIFIED -> {bundle_path.resolve()}")
    print(
        f"    Size: {ver['size_mb']:.2f} MB | Frames: {ver['frames']} | Privacy: {ver['privacy_mode']} | "
        f"Skew: {ver['median_skew_ms']} ms | QueuePeak: {st['queue_peak']}/{st['queue_capacity']} | Drops: {st['frames_dropped']}"
    )
    print("    To help train Kononect's next skeleton model:")
    print("      1. Upload this .zip to Google Drive, MediaFire, or https://catbox.moe")
    print("      2. Send the download link to Discord user 'resonite' (@resonite)!")
    print("=" * 72)
    return 0


def _is_fluent_recorder_available() -> bool:
    """Return True if PySide6 + PySide6-Fluent-Widgets are available for the Fluent UI Data Collector."""
    try:
        import PySide6  # noqa: F401
        import qfluentwidgets  # noqa: F401
        return True
    except Exception:
        return False


def resolve_recorder_privacy(blur_faces: bool, depth_only: bool) -> PrivacyMode:
    """Resolve Data Collector checkboxes (`blur_faces` ON by default, optional `depth_only`) to a `PrivacyMode`."""
    if depth_only:
        return "depth-and-pose"
    return "blur-face" if blur_faces else "none"


def resolve_recorder_blur_mode(fast_after: bool) -> BlurMode:
    """Resolve Standard (`during`, default) vs Fast (`after`, post-recording blur) mode."""
    return "after" if fast_after else "during"


def launch_fluent_recorder_gui(*, _grab_all_tabs_dir: Path | None = None) -> int:
    """Launch the native Windows 11 Fluent UI **Kononect Data Collector & Raw Recorder**."""
    os.environ.setdefault("QFLUENTWIDGETS_DISABLE_TIPS", "1")
    import subprocess
    import webbrowser

    from PySide6.QtCore import QRect, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QListWidget,
        QListWidgetItem,
        QProgressBar,
        QVBoxLayout,
        QWidget,
    )
    from qfluentwidgets import (
        BodyLabel,
        CaptionLabel,
        CardWidget,
        CheckBox,
        ComboBox,
        FluentIcon as FIF,
        InfoBar,
        InfoBarPosition,
        LineEdit,
        MSFluentWindow,
        MessageBox,
        NavigationItemPosition,
        PrimaryPushButton,
        PushButton,
        ScrollArea,
        StrongBodyLabel,
        SubtitleLabel,
        Theme,
        TitleLabel,
        setTheme,
        setThemeColor,
    )

    class _ZeroSwizzleCanvas(QWidget):
        """Ultra-lightweight preview canvas painting `QImage.Format_BGR888` directly (zero swizzle / zero QPixmap copy)."""

        def __init__(self, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self._qimg: Any = None
            self.setMinimumHeight(140)
            self.setMaximumHeight(260)
            self.setStyleSheet("background-color: #0e1117; border-radius: 6px;")

        def set_bgr(self, bgr: np.ndarray | None) -> None:
            self._qimg = bgr_to_qimage_zero_swizzle(bgr) if (bgr is not None and bgr.size > 0) else None
            self.update()

        def paintEvent(self, _event: Any) -> None:
            p = QPainter(self)
            p.fillRect(self.rect(), QColor(14, 17, 23))
            if self._qimg is not None:
                iw, ih = self._qimg.width(), self._qimg.height()
                if iw > 0 and ih > 0:
                    ww, wh = self.width(), self.height()
                    scale = min(ww / iw, wh / ih)
                    dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
                    ox, oy = (ww - dw) // 2, (wh - dh) // 2
                    p.drawImage(QRect(ox, oy, dw, dh), self._qimg)
            p.end()

    def _make_recorder_icon() -> QIcon:
        pm = QPixmap(64, 64)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(24, 30, 38))
        p.setPen(QColor(88, 213, 168))
        p.drawRoundedRect(3, 3, 58, 58, 12, 12)
        p.setBrush(QColor(255, 92, 92))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(19, 19, 26, 26)
        p.end()
        return QIcon(pm)

    class KononectRecorderWindow(MSFluentWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("Kononect Data Collector — phystools | Raw Recorder & Previewer")
            self.setWindowIcon(_make_recorder_icon())
            self._ideal_size = (920, 780)
            self._base_min_size = (640, 480)
            self._screen_hooked = False
            self._fit_to_current_screen(center=True)
            try:
                self.setMicaEffectEnabled(False)
            except Exception:
                pass
            try:
                self.setCustomBackgroundColor(QColor(24, 27, 34), QColor(24, 27, 34))
            except Exception:
                pass
            self.setStyleSheet("MSFluentWindow { background-color: #181b22; }")

            self._save_dir = Path.home() / "Documents" / "KononectRecordings"
            self._save_dir.mkdir(parents=True, exist_ok=True)
            self._cam_checks: list[tuple[CheckBox, str]] = []

            # Decoupled background recording & zero-swizzle preview HUD state
            self._rec_lock = threading.Lock()
            self._rec_thread: threading.Thread | None = None
            self._rec_stop_evt = threading.Event()
            self._rec_latest_status: dict[str, Any] | None = None
            self._rec_latest_panel: np.ndarray | None = None
            self._rec_done = False
            self._rec_error: BaseException | None = None
            self._rec_out_zip: Path | None = None
            self._rec_timer = QTimer(self)
            self._rec_timer.setInterval(165)  # <= 6 Hz UI HUD / optional zero-swizzle thumbnail poll
            self._rec_timer.timeout.connect(self._poll_recording_hud)

            self._page_collect = self._build_collect_page()
            self._page_clips = self._build_clips_setup_page()

            self.addSubInterface(self._page_collect, FIF.VIDEO, "Collect")
            self.addSubInterface(self._page_clips, FIF.FOLDER, "Clips & Setup", position=NavigationItemPosition.BOTTOM)

            self._populate_cams()
            self._refresh_clips()
            self._update_privacy_summary()

        def _fit_to_current_screen(self, *, center: bool = False) -> None:
            from .studio import compute_dpi_safe_window_rect

            scr = self.screen() or QApplication.primaryScreen()
            if scr is None:
                self.setMinimumSize(*self._base_min_size)
                self.resize(*self._ideal_size)
                return
            avail = scr.availableGeometry()
            cur_w = self.width() if (not center and self.width() > 0) else self._ideal_size[0]
            cur_h = self.height() if (not center and self.height() > 0) else self._ideal_size[1]
            x, y, w, h, min_w, min_h = compute_dpi_safe_window_rect(
                avail.x(),
                avail.y(),
                avail.width(),
                avail.height(),
                cur_w,
                cur_h,
                self._base_min_size[0],
                self._base_min_size[1],
                margin=32,
            )
            self.setMinimumSize(min_w, min_h)
            self.resize(w, h)
            if center or (self.x() + w > avail.x() + avail.width()) or (self.y() + h > avail.y() + avail.height()):
                self.move(x, y)

        def showEvent(self, evt: Any) -> None:
            super().showEvent(evt)
            if not self._screen_hooked:
                self._screen_hooked = True
                self._fit_to_current_screen(center=True)
                wh = self.windowHandle()
                if wh is not None:
                    wh.screenChanged.connect(lambda _s: self._fit_to_current_screen(center=False))

        # ---------- Page 1: Data Collector ----------
        def _build_collect_page(self) -> QWidget:
            outer = QWidget(self)
            outer.setObjectName("CollectPage")
            outer_l = QVBoxLayout(outer)
            outer_l.setContentsMargins(16, 12, 16, 12)
            outer_l.setSpacing(10)

            # Top Header Row
            hdr = QHBoxLayout()
            hdr_txt = QVBoxLayout()
            hdr_txt.setSpacing(2)
            hdr_txt.addWidget(TitleLabel("Kononect Data Collector", outer))
            sub = CaptionLabel(
                "Record RGB-D clips from untouched Stock or Modded Xbox 360 Kinect 1414/1473, PS3 Eye, or Webcams — no firmware flash or webcam required!",
                outer,
            )
            sub.setWordWrap(True)
            hdr_txt.addWidget(sub)
            hdr.addLayout(hdr_txt, 1)

            btn_scan = PushButton(FIF.SYNC, "Rescan", outer)
            btn_scan.clicked.connect(self._populate_cams)
            hdr.addWidget(btn_scan)

            btn_help = PushButton(FIF.HELP, "Kinect Setup Help", outer)
            btn_help.clicked.connect(self._show_driver_help)
            hdr.addWidget(btn_help)
            outer_l.addLayout(hdr)

            # Scrollable Cards Body
            scroll = ScrollArea(outer)
            scroll.setWidgetResizable(True)
            scroll.enableTransparentBackground()
            body = QWidget()
            body.setStyleSheet("background: transparent;")
            body_l = QVBoxLayout(body)
            body_l.setContentsMargins(0, 0, 6, 0)
            body_l.setSpacing(10)

            # Card 1: Detected Cameras
            c_cam = CardWidget(body)
            c_cam_l = QVBoxLayout(c_cam)
            c_cam_l.setContentsMargins(14, 12, 14, 12)
            c_cam_l.setSpacing(8)
            c_cam_l.addWidget(StrongBodyLabel("1. Detected Cameras (Kinect 1414/1473 Stock or Modded, PS3 Eye, Webcams)", c_cam))

            self._cam_list_box = QVBoxLayout()
            self._cam_list_box.setSpacing(6)
            c_cam_l.addLayout(self._cam_list_box)

            row_prof = QHBoxLayout()
            row_prof.addWidget(BodyLabel("Kinect Hardware Mode:", c_cam))
            self._prof_combo = ComboBox(c_cam)
            self._prof_combo.addItems(["auto", "stock", "ultra", "max", "extreme", "roi120", "safe"])
            self._prof_combo.setFixedWidth(120)
            row_prof.addWidget(self._prof_combo)
            row_prof.addWidget(CaptionLabel("(auto = Stock 30 Hz ISO or Modded 60–120+ Hz BULK)", c_cam))
            row_prof.addStretch(1)
            c_cam_l.addLayout(row_prof)
            body_l.addWidget(c_cam)

            # Card 2: Privacy & Recording Options (Face Blurring CheckBox ON by default!)
            c_opt = CardWidget(body)
            c_opt_l = QVBoxLayout(c_opt)
            c_opt_l.setContentsMargins(14, 12, 14, 12)
            c_opt_l.setSpacing(8)
            c_opt_l.addWidget(StrongBodyLabel("2. Privacy & Recording Options", c_opt))

            self._blur_cb = CheckBox("Blur faces automatically before saving (ON by default — recommended for community uploads)", c_opt)
            self._blur_cb.setChecked(True)
            self._blur_cb.stateChanged.connect(self._update_privacy_summary)
            c_opt_l.addWidget(self._blur_cb)

            row_bm = QHBoxLayout()
            row_bm.setContentsMargins(24, 0, 0, 0)
            row_bm.addWidget(BodyLabel("Face Blur Timing:", c_opt))
            self._blur_mode_combo = ComboBox(c_opt)
            self._blur_mode_combo.addItems(["Standard (Blur During — Default)", "Fast (Blur After Recording)"])
            self._blur_mode_combo.setCurrentIndex(0)
            self._blur_mode_combo.setMinimumWidth(260)
            self._blur_mode_combo.currentIndexChanged.connect(self._update_privacy_summary)
            row_bm.addWidget(self._blur_mode_combo)
            row_bm.addStretch(1)
            c_opt_l.addLayout(row_bm)

            self._depth_only_cb = CheckBox("Depth-Only mode — save lossless 16-bit metric depth only (zero RGB video)", c_opt)
            self._depth_only_cb.setChecked(False)
            self._depth_only_cb.stateChanged.connect(self._update_privacy_summary)
            c_opt_l.addWidget(self._depth_only_cb)

            self._priv_badge = QLabel("", c_opt)
            self._priv_badge.setStyleSheet(
                "color: #8be9c8; background: rgba(88,213,168,0.12); border: 1px solid rgba(88,213,168,0.32); "
                "border-radius: 6px; padding: 6px 10px; font-size: 12px;"
            )
            self._priv_badge.setWordWrap(True)
            c_opt_l.addWidget(self._priv_badge)

            row_dur = QHBoxLayout()
            row_dur.addWidget(BodyLabel("Duration (sec):", c_opt))
            self._dur_combo = ComboBox(c_opt)
            self._dur_combo.addItems(["15", "30", "60", "90", "120", "180"])
            self._dur_combo.setCurrentText("60")
            self._dur_combo.setFixedWidth(84)
            row_dur.addWidget(self._dur_combo)
            row_dur.addSpacing(12)
            row_dur.addWidget(BodyLabel("Target FPS:", c_opt))
            self._fps_combo = ComboBox(c_opt)
            self._fps_combo.addItems(["30", "60", "90", "120"])
            self._fps_combo.setCurrentText("30")
            self._fps_combo.setFixedWidth(84)
            row_dur.addWidget(self._fps_combo)
            row_dur.addSpacing(12)
            self._guided_cb = CheckBox("Guided 6-Stage Pose Prompts", c_opt)
            self._guided_cb.setChecked(True)
            row_dur.addWidget(self._guided_cb)
            row_dur.addStretch(1)
            c_opt_l.addLayout(row_dur)

            self._rec_preview_cb = CheckBox(
                "Minimal live thumbnail while recording (<=6 Hz zero-swizzle; uncheck for max 120 Hz status-HUD only)",
                c_opt,
            )
            self._rec_preview_cb.setChecked(False)
            c_opt_l.addWidget(self._rec_preview_cb)
            body_l.addWidget(c_opt)

            # Live Minimal Recording HUD + Optional Zero-Swizzle Preview Card (shown only while recording!)
            self._rec_hud_card = CardWidget(body)
            hud_l = QVBoxLayout(self._rec_hud_card)
            hud_l.setContentsMargins(14, 12, 14, 12)
            hud_l.setSpacing(6)
            hud_top = QHBoxLayout()
            self._hud_prompt_lbl = StrongBodyLabel("RECORDING", self._rec_hud_card)
            self._hud_prompt_lbl.setStyleSheet("color: #64ffa8; font-size: 14px;")
            hud_top.addWidget(self._hud_prompt_lbl, 1)
            self._btn_stop_rec = PushButton(FIF.PAUSE, "Stop & Save .zip", self._rec_hud_card)
            self._btn_stop_rec.clicked.connect(self._on_stop_record)
            hud_top.addWidget(self._btn_stop_rec)
            hud_l.addLayout(hud_top)

            self._hud_tip_lbl = CaptionLabel("", self._rec_hud_card)
            hud_l.addWidget(self._hud_tip_lbl)

            self._hud_prog = QProgressBar(self._rec_hud_card)
            self._hud_prog.setRange(0, 1000)
            self._hud_prog.setValue(0)
            self._hud_prog.setTextVisible(False)
            self._hud_prog.setFixedHeight(8)
            self._hud_prog.setStyleSheet(
                "QProgressBar { background: rgba(255,255,255,0.08); border-radius: 4px; }"
                "QProgressBar::chunk { background: #58d5a8; border-radius: 4px; }"
            )
            hud_l.addWidget(self._hud_prog)

            self._hud_metrics_lbl = CaptionLabel("", self._rec_hud_card)
            self._hud_metrics_lbl.setFont(QFont("Consolas", 9))
            hud_l.addWidget(self._hud_metrics_lbl)

            self._hud_canvas = _ZeroSwizzleCanvas(self._rec_hud_card)
            self._hud_canvas.setVisible(False)
            hud_l.addWidget(self._hud_canvas)
            self._rec_hud_card.setVisible(False)
            body_l.addWidget(self._rec_hud_card)

            # Card 3: Optional Contributor Info & Rig Calibration
            c_meta = CardWidget(body)
            c_meta_l = QVBoxLayout(c_meta)
            c_meta_l.setContentsMargins(14, 12, 14, 12)
            c_meta_l.setSpacing(8)
            c_meta_l.addWidget(StrongBodyLabel("3. Optional Contributor Info & Calibration", c_meta))

            r1 = QHBoxLayout()
            l1 = BodyLabel("Discord Handle:", c_meta)
            l1.setFixedWidth(126)
            r1.addWidget(l1)
            self._contrib_edit = LineEdit(c_meta)
            self._contrib_edit.setPlaceholderText("Optional — e.g. yourname (helps credit contributors)")
            r1.addWidget(self._contrib_edit, 1)
            c_meta_l.addLayout(r1)

            r2 = QHBoxLayout()
            l2 = BodyLabel("Setup Notes:", c_meta)
            l2.setFixedWidth(126)
            r2.addWidget(l2)
            self._notes_edit = LineEdit(c_meta)
            self._notes_edit.setPlaceholderText("Optional — e.g. Stock Kinect 1414, standing + crouching, living room")
            r2.addWidget(self._notes_edit, 1)
            c_meta_l.addLayout(r2)

            r3 = QHBoxLayout()
            l3 = BodyLabel("Rig Cal JSON:", c_meta)
            l3.setFixedWidth(126)
            r3.addWidget(l3)
            self._cal_edit = LineEdit(c_meta)
            self._cal_edit.setPlaceholderText("Optional multikonnect_rig.json for multi-camera rigs")
            r3.addWidget(self._cal_edit, 1)
            btn_browse = PushButton(FIF.FOLDER, "Browse", c_meta)
            btn_browse.clicked.connect(self._browse_cal)
            r3.addWidget(btn_browse)
            c_meta_l.addLayout(r3)
            body_l.addWidget(c_meta)
            body_l.addStretch(1)

            scroll.setWidget(body)
            outer_l.addWidget(scroll, 1)

            # Status + Bottom Primary Action Row
            self._status_lbl = CaptionLabel(
                "Ready — click Start Guided Recording, open Live Camera Previewer (press [R] for instant recording), or inspect a saved .zip clip.",
                outer,
            )
            outer_l.addWidget(self._status_lbl)

            act = QHBoxLayout()
            act.setSpacing(10)
            self._btn_rec = PrimaryPushButton(FIF.VIDEO, "Start Recording", outer)
            self._btn_rec.setMinimumHeight(40)
            self._btn_rec.clicked.connect(self._on_record)
            act.addWidget(self._btn_rec, 1)

            self._btn_prev = PushButton(FIF.CAMERA, "Live Camera Previewer", outer)
            self._btn_prev.setMinimumHeight(40)
            self._btn_prev.clicked.connect(self._on_live_preview)
            act.addWidget(self._btn_prev, 1)

            self._btn_play = PushButton(FIF.MOVIE, "Preview Saved Clip (.zip)", outer)
            self._btn_play.setMinimumHeight(40)
            self._btn_play.clicked.connect(self._on_play_saved_zip)
            act.addWidget(self._btn_play, 1)
            outer_l.addLayout(act)
            return outer

        # ---------- Page 2: Saved Clips, Community Upload & Kinect Setup ----------
        def _build_clips_setup_page(self) -> QWidget:
            page = QWidget(self)
            page.setObjectName("ClipsSetupPage")
            lay = QVBoxLayout(page)
            lay.setContentsMargins(18, 14, 18, 14)
            lay.setSpacing(12)

            hdr = QHBoxLayout()
            hdr.addWidget(TitleLabel("Saved Clips, Upload & Kinect Diagnostics", page))
            hdr.addStretch(1)
            b_ref = PushButton(FIF.SYNC, "Refresh", page)
            b_ref.clicked.connect(self._refresh_clips)
            hdr.addWidget(b_ref)
            b_dir = PushButton(FIF.FOLDER, "Open Folder", page)
            b_dir.clicked.connect(self._open_save_dir)
            hdr.addWidget(b_dir)
            lay.addLayout(hdr)

            lbl_desc = BodyLabel(
                f"Clips save to {self._save_dir}. Upload any .zip to catbox.moe, Google Drive, or MediaFire and DM the link to 'resonite' (@resonite) on Discord!",
                page,
            )
            lbl_desc.setWordWrap(True)
            lay.addWidget(lbl_desc)

            self._clips_list = QListWidget(page)
            self._clips_list.setStyleSheet(
                "QListWidget { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.09); border-radius: 8px; padding: 6px; color: #e6edf3; font-size: 13px; }"
                "QListWidget::item { padding: 8px; border-radius: 4px; }"
                "QListWidget::item:selected { background: rgba(88, 213, 168, 0.25); }"
            )
            self._clips_list.itemDoubleClicked.connect(self._play_selected_clip)
            lay.addWidget(self._clips_list, 1)

            row_act = QHBoxLayout()
            b_play = PrimaryPushButton(FIF.PLAY, "Preview Selected Clip", page)
            b_play.clicked.connect(self._play_selected_clip)
            row_act.addWidget(b_play)
            b_ver = PushButton(FIF.ACCEPT, "Verify SHA-256", page)
            b_ver.clicked.connect(self._verify_selected_clip)
            row_act.addWidget(b_ver)
            row_act.addStretch(1)
            for name, url in (("catbox.moe", "https://catbox.moe/"), ("Google Drive", "https://drive.google.com/"), ("MediaFire", "https://www.mediafire.com/")):
                bt = PushButton(FIF.GLOBE, name, page)
                bt.clicked.connect(lambda _c=False, u=url: webbrowser.open(u))
                row_act.addWidget(bt)
            lay.addLayout(row_act)

            c_diag = CardWidget(page)
            dl = QVBoxLayout(c_diag)
            dl.setContentsMargins(14, 10, 14, 10)
            dl.setSpacing(6)
            dh = QHBoxLayout()
            dh.addWidget(SubtitleLabel("Kinect Quick Troubleshooting (Stock 1414/1473 & Modded)", c_diag))
            dh.addStretch(1)
            b_zad = PushButton(FIF.GLOBE, "Download Zadig (WinUSB)", c_diag)
            b_zad.clicked.connect(lambda: webbrowser.open("https://zadig.akeo.ie/"))
            dh.addWidget(b_zad)
            dl.addLayout(dh)
            self._diag_lbl = QLabel("", c_diag)
            self._diag_lbl.setFont(QFont("Consolas", 9))
            self._diag_lbl.setStyleSheet("color: #d2e4f8; background: rgba(12,15,22,0.8); border-radius: 6px; padding: 8px;")
            self._diag_lbl.setWordWrap(True)
            dl.addWidget(self._diag_lbl)
            lay.addWidget(c_diag)
            return page

        # ---------- Helpers & Actions ----------
        def _active_privacy(self) -> PrivacyMode:
            return resolve_recorder_privacy(
                blur_faces=bool(self._blur_cb.isChecked()),
                depth_only=bool(self._depth_only_cb.isChecked()),
            )

        def _active_blur_mode(self) -> BlurMode:
            return resolve_recorder_blur_mode(self._blur_mode_combo.currentIndex() == 1)

        def _update_privacy_summary(self) -> None:
            depth_only = bool(self._depth_only_cb.isChecked())
            self._blur_cb.setEnabled(not depth_only)
            mode = self._active_privacy()
            self._blur_mode_combo.setEnabled(mode == "blur-face")
            if mode == "depth-and-pose":
                self._priv_badge.setText("Active Mode: DEPTH ONLY — Zero RGB video saved; lossless 16-bit metric depth (.kdepz) + timestamps only.")
            elif mode == "blur-face":
                if self._active_blur_mode() == "after":
                    self._priv_badge.setText("Active Mode: BLUR FACES (Fast — Blur After Recording) — Captures at full 120 Hz speed, blurs temp RGB before .zip packaging, and deletes raw temp automatically.")
                else:
                    self._priv_badge.setText("Active Mode: BLUR FACES (Standard — Blur During, Default) — Faces blurred live before frames hit disk while keeping body, hands, feet & lossless 16-bit depth crisp.")
            else:
                self._priv_badge.setText("Active Mode: FULL RAW DATA — Unblurred RGB + lossless 16-bit metric depth (.kdepz) saved (best for local QA & micro-expressions).")

        def _clear_layout(self, layout: QVBoxLayout) -> None:
            while layout.count():
                item = layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()

        def _populate_cams(self) -> None:
            self._clear_layout(self._cam_list_box)
            self._cam_checks.clear()
            found = discover_all_cameras(probe_webcams=True)
            diag_lines: list[str] = []

            for idx, k in enumerate(found.get("kinects", [])):
                st = str(k.get("status", "ready"))
                if st == "needs_winusb":
                    tag = "NEEDS WinUSB DRIVER — open Zadig -> Xbox NUI Camera -> WinUSB!"
                elif st == "busy":
                    tag = "BUSY — close Amethyst / Kinect Studio / other recorder!"
                elif st == "access_denied":
                    tag = "ACCESS DENIED — check Zadig WinUSB / permissions!"
                elif st != "ready":
                    tag = f"USB {st} — unplug 12V wall power + USB for 5s"
                else:
                    tag = "READY (Stock ISO or Modded BULK — no webcam needed!)"
                cb = CheckBox(f"Xbox 360 Kinect #{idx} (bus {k.get('bus')}:{k.get('address')}) — {tag}", self)
                cb.setChecked(True)
                self._cam_list_box.addWidget(cb)
                self._cam_checks.append((cb, f"kinect:{idx}:rgbd:__KPROF__"))
                diag_lines.append(f"[Kinect #{idx}] PID=0x{int(k.get('pid', 0x02AE)):04X} bus={k.get('bus')} addr={k.get('address')} -> {st.upper()}")

            for idx, p in enumerate(found.get("ps3_eyes", [])):
                cb = CheckBox(f"PlayStation 3 Eye #{idx} (640x480@50 WinUSB, bus {p.get('bus')})", self)
                cb.setChecked(True)
                self._cam_list_box.addWidget(cb)
                self._cam_checks.append((cb, f"ps3eye:{idx}:640x480@50"))
                diag_lines.append(f"[PS3 Eye #{idx}] bus={p.get('bus')} addr={p.get('address')} -> READY")

            for w_cam in found.get("webcams", []):
                di = w_cam["device_index"]
                cb = CheckBox(f"USB Webcam #{di} ({w_cam['width']}x{w_cam['height']}@{w_cam['fps']:.0f} fps)", self)
                cb.setChecked(True)
                self._cam_list_box.addWidget(cb)
                self._cam_checks.append((cb, w_cam["spec"]))
                diag_lines.append(f"[Webcam #{di}] {w_cam['width']}x{w_cam['height']}@{w_cam['fps']:.0f}fps -> READY")

            if not self._cam_checks:
                if found.get("kinect_aux_no_power"):
                    warn = (
                        "KINECT_NO_12V_POWER: Xbox NUI Motor (045E:02B0) detected on 5V USB, but Camera (045E:02AE) is missing!\n"
                        "Plug in the Kinect's external 12V AC wall power brick (green LED ON), wait 3s, and click Rescan."
                    )
                else:
                    warn = (
                        "No cameras detected yet — plug in your Xbox 360 Kinect (12V wall power + WinUSB via Zadig), "
                        "PS3 Eye, or webcam and click Rescan."
                    )
                lbl = QLabel(warn, self)
                lbl.setStyleSheet(
                    "color: #ffb899; background: rgba(255,123,114,0.12); border: 1px solid rgba(255,123,114,0.35); "
                    "border-radius: 6px; padding: 8px 10px;"
                )
                lbl.setWordWrap(True)
                self._cam_list_box.addWidget(lbl)
                diag_lines.append(warn)
            self._diag_lbl.setText("\n".join(diag_lines))

        def _selected_specs(self) -> list[str]:
            kprof = self._prof_combo.currentText().strip() or "auto"
            return [spec.replace("__KPROF__", kprof) for cb, spec in self._cam_checks if cb.isChecked()]

        def _browse_cal(self) -> None:
            picked, _ = QFileDialog.getOpenFileName(self, "Select Rig Calibration JSON", str(Path.cwd()), "Rig JSON (*.json)")
            if picked:
                self._cal_edit.setText(picked)

        def _show_driver_help(self) -> None:
            txt = (
                "1. External 12V Power Required:\n"
                "   USB 5V alone cannot power the RGB/IR cameras — plug the Kinect's 12V AC wall brick in and confirm its green LED.\n\n"
                "2. Bind 'WinUSB' in Zadig (Windows, one-time setup):\n"
                "   • Open Zadig (https://zadig.akeo.ie/)\n"
                "   • Options -> List All Devices\n"
                "   • Select 'Xbox NUI Camera' (VID 045E, PID 02AE) — NOT 'Xbox NUI Motor'\n"
                "   • Choose 'WinUSB' (recommended over libusbK) -> Replace Driver\n\n"
                "3. If Kinect stalls or captures 0 frames:\n"
                "   • Close Amethyst / Kinect Studio, unplug BOTH 12V power and USB for 5s, and plug directly into a PC USB port."
            )
            mb = MessageBox("Xbox 360 Kinect Quick Setup & Fixes", txt, self)
            mb.yesButton.setText("Open Zadig Website")
            mb.cancelButton.setText("Close")
            if mb.exec():
                webbrowser.open("https://zadig.akeo.ie/")

        def _show_share_dialog(self, out_zip: Path) -> None:
            ver = verify_dataset_bundle(out_zip)
            self._refresh_clips()
            self._status_lbl.setText(f"Saved & verified: {out_zip.name} ({ver['size_mb']:.1f} MB, {ver['frames']} frames, mode={ver['privacy_mode']})")
            body = (
                f"File: {out_zip.name}\n"
                f"Size: {ver['size_mb']:.1f} MB  |  Frames: {ver['frames']}  |  Mode: {ver['privacy_mode']}\n"
                f"Saved in: {out_zip.parent}\n\n"
                "To help train Kononect's next skeleton model:\n"
                "  1. Upload this .zip to catbox.moe, Google Drive, or MediaFire (see Clips & Setup tab)\n"
                "  2. DM the download link to 'resonite' (@resonite) on Discord!"
            )
            mb = MessageBox("Recording Verified & Ready!", body, self)
            mb.yesButton.setText("Open Folder (.zip)")
            mb.cancelButton.setText("Done")
            if mb.exec():
                if platform.system() == "Windows":
                    subprocess.Popen(["explorer", "/select,", str(out_zip.resolve())])
                else:
                    webbrowser.open(str(out_zip.parent.resolve()))

        def _on_live_preview(self) -> None:
            if self._rec_thread is not None and self._rec_thread.is_alive():
                return
            selected = self._selected_specs()
            if not selected:
                InfoBar.warning("No Camera Selected", "Select at least one connected camera first!", duration=4000, position=InfoBarPosition.TOP, parent=self)
                return
            cal_p = Path(self._cal_edit.text().strip()) if self._cal_edit.text().strip() else None
            target_fps = float(self._fps_combo.currentText())
            rec_prev_fps = 6.0 if self._rec_preview_cb.isChecked() else 0.0
            self.hide()
            QApplication.processEvents()
            saved_zip: Path | None = None
            try:
                saved_zip = run_live_preview(
                    cam_specs=selected,
                    calibration=cal_p,
                    privacy=self._active_privacy(),
                    fps=target_fps,
                    contributor=self._contrib_edit.text().strip(),
                    notes=self._notes_edit.text().strip(),
                    save_dir=self._save_dir,
                    rec_preview_fps=rec_prev_fps,
                    blur_mode=self._active_blur_mode(),
                )
            except KinectError as exc:
                self.show()
                MessageBox(exc.title, str(exc), self).exec()
                return
            except Exception as exc:
                self.show()
                MessageBox("Live Preview Error", str(exc), self).exec()
                return
            self.show()
            if saved_zip is not None and saved_zip.exists():
                self._show_share_dialog(saved_zip)

        def _set_recording_ui_active(self, active: bool, show_thumb: bool = False) -> None:
            self._btn_rec.setEnabled(not active)
            self._btn_prev.setEnabled(not active)
            self._btn_play.setEnabled(not active)
            self._rec_hud_card.setVisible(active)
            self._hud_canvas.setVisible(active and show_thumb)
            if not active:
                self._hud_canvas.set_bgr(None)

        def _on_stop_record(self) -> None:
            self._rec_stop_evt.set()
            self._btn_stop_rec.setEnabled(False)
            self._hud_prompt_lbl.setText("STOPPING & FINALIZING .ZIP...")

        def _on_record(self) -> None:
            if self._rec_thread is not None and self._rec_thread.is_alive():
                return
            selected = self._selected_specs()
            if not selected:
                InfoBar.warning("No Camera Selected", "Select at least one connected camera first!", duration=4000, position=InfoBarPosition.TOP, parent=self)
                return
            out_zip = self._save_dir / f"kononect_clip_{time.strftime('%Y%m%d_%H%M%S')}.zip"
            cal_p = Path(self._cal_edit.text().strip()) if self._cal_edit.text().strip() else None
            target_fps = float(self._fps_combo.currentText())
            duration = float(self._dur_combo.currentText())
            privacy = self._active_privacy()
            blur_mode = self._active_blur_mode()
            guided = bool(self._guided_cb.isChecked())
            want_thumb = bool(self._rec_preview_cb.isChecked())
            contrib = self._contrib_edit.text().strip()
            notes = self._notes_edit.text().strip()

            self._rec_stop_evt.clear()
            with self._rec_lock:
                self._rec_latest_status = None
                self._rec_latest_panel = None
                self._rec_done = False
                self._rec_error = None
                self._rec_out_zip = out_zip

            self._btn_stop_rec.setEnabled(True)
            self._hud_prog.setValue(0)
            self._hud_prompt_lbl.setText("STARTING CAMERA RIG...")
            self._hud_tip_lbl.setText(
                f"Target {target_fps:.0f} Hz | {duration:.0f}s | {'Minimal 6 Hz thumbnail' if want_thumb else 'Zero-preview max FPS HUD'}"
            )
            self._hud_metrics_lbl.setText("")
            self._set_recording_ui_active(True, show_thumb=want_thumb)
            self._status_lbl.setText(f"Recording at {target_fps:.0f} Hz — UI stays responsive with async disk writer!")

            def on_status(st: dict[str, Any]) -> None:
                with self._rec_lock:
                    self._rec_latest_status = st

            def on_preview(mv: MultiViewFrame, _meta: dict[str, Any]) -> None:
                panels = []
                for cid, o in mv.observations.items():
                    panels.append(
                        compose_camera_panel(
                            cid,
                            o.rgb_bgr if privacy != "depth-and-pose" else None,
                            o.depth_m,
                            view_mode="split",
                            badge=f"{o.fps:.0f}fps",
                            panel_w=240,
                            panel_h=180,
                            annotate_depth=False,
                        )
                    )
                if panels:
                    mosaic = np.ascontiguousarray(np.hstack(panels))
                    with self._rec_lock:
                        self._rec_latest_panel = mosaic

            def worker() -> None:
                err: BaseException | None = None
                try:
                    _run_recording_session(
                        cam_specs=selected,
                        calibration=cal_p,
                        duration=duration,
                        fps=target_fps,
                        privacy=privacy,
                        guided=guided,
                        countdown=4,
                        contributor=contrib,
                        notes=notes,
                        out_zip=out_zip,
                        no_gui=(not want_thumb),
                        blur_mode=blur_mode,
                        preview_fps=(6.0 if want_thumb else 0.0),
                        stop_event=self._rec_stop_evt,
                        status_callback=on_status,
                        preview_sink=(on_preview if want_thumb else None),
                    )
                except BaseException as exc:
                    err = exc
                with self._rec_lock:
                    self._rec_error = err
                    self._rec_done = True

            self._rec_thread = threading.Thread(target=worker, name="KononectGuiRecorder", daemon=True)
            self._rec_thread.start()
            self._rec_timer.start()

        def _poll_recording_hud(self) -> None:
            with self._rec_lock:
                st = self._rec_latest_status
                panel = self._rec_latest_panel
                self._rec_latest_panel = None
                done = self._rec_done
                err = self._rec_error
                out_zip = self._rec_out_zip

            if st is not None:
                phase = st.get("phase", "")
                if phase == "countdown":
                    self._hud_prompt_lbl.setText(str(st.get("prompt", "STARTING...")))
                    self._hud_tip_lbl.setText(str(st.get("tip", "Step into frame!")))
                elif phase == "recording":
                    self._hud_prompt_lbl.setText(str(st.get("prompt", "RECORDING")))
                    self._hud_tip_lbl.setText(str(st.get("tip", "")))
                    self._hud_prog.setValue(int(min(1.0, float(st.get("frac", 0.0))) * 1000))
                    self._hud_metrics_lbl.setText(
                        f"REC {float(st.get('elapsed_s', 0.0)):5.1f} / {float(st.get('duration_s', 0.0)):.0f}s  |  "
                        f"{int(st.get('frames', 0))} frames ({float(st.get('hz', 0.0)):5.1f} Hz)  |  "
                        f"async queue {int(st.get('queue_depth', 0))}/{int(st.get('queue_capacity', 128))}  |  "
                        f"drops {int(st.get('drops', 0))}"
                    )
                elif phase == "finalizing":
                    if st.get("blur_after"):
                        self._hud_prompt_lbl.setText("BLURRING FACES AFTER RECORDING & VERIFYING .ZIP...")
                    else:
                        self._hud_prompt_lbl.setText("FLUSHING ASYNC QUEUE & VERIFYING .ZIP...")
                    self._hud_metrics_lbl.setText(
                        f"Finalizing {int(st.get('frames', 0))} frames (remaining queue={int(st.get('queue_depth', 0))})..."
                    )

            if panel is not None and self._hud_canvas.isVisible():
                self._hud_canvas.set_bgr(panel)

            if done:
                self._rec_timer.stop()
                if self._rec_thread is not None:
                    self._rec_thread.join(timeout=1.0)
                    self._rec_thread = None
                self._set_recording_ui_active(False)
                if err is not None:
                    if isinstance(err, KinectError):
                        MessageBox(err.title, str(err), self).exec()
                    else:
                        MessageBox("Recording Error", str(err), self).exec()
                elif out_zip is not None and out_zip.exists():
                    self._show_share_dialog(out_zip)
                else:
                    self._status_lbl.setText("Recording cancelled before capture started.")

        def closeEvent(self, event: Any) -> None:
            if self._rec_thread is not None and self._rec_thread.is_alive():
                self._rec_stop_evt.set()
                self._rec_thread.join(timeout=5.0)
            super().closeEvent(event)

        def _on_play_saved_zip(self) -> None:
            picked, _ = QFileDialog.getOpenFileName(
                self, "Open Recorded Kononect Clip (.zip)", str(self._save_dir), "Kononect Clips (*.zip);;All Files (*)"
            )
            if not picked:
                return
            self._play_clip_path(Path(picked))

        def _play_clip_path(self, zp: Path) -> None:
            self.hide()
            QApplication.processEvents()
            try:
                preview_dataset_bundle(zp)
            except Exception as exc:
                self.show()
                MessageBox("Clip Preview Error", str(exc), self).exec()
                return
            self.show()
            self._status_lbl.setText(f"Finished previewing {zp.name}.")

        def _refresh_clips(self) -> None:
            self._clips_list.clear()
            for zp in sorted(self._save_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True):
                mb = zp.stat().st_size / (1024.0 * 1024.0)
                it = QListWidgetItem(f"{zp.name}   ({mb:.1f} MB)")
                it.setData(Qt.ItemDataRole.UserRole, str(zp))
                self._clips_list.addItem(it)

        def _play_selected_clip(self) -> None:
            it = self._clips_list.currentItem()
            if it is not None:
                self._play_clip_path(Path(it.data(Qt.ItemDataRole.UserRole)))

        def _verify_selected_clip(self) -> None:
            it = self._clips_list.currentItem()
            if it is None:
                return
            zp = Path(it.data(Qt.ItemDataRole.UserRole))
            try:
                ver = verify_dataset_bundle(zp)
                InfoBar.success(
                    "SHA-256 Verified!",
                    f"{zp.name}: {ver['frames']} frames | {ver['size_mb']:.1f} MB | mode={ver['privacy_mode']}",
                    duration=5000,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
            except Exception as exc:
                MessageBox("Verification Failed", str(exc), self).exec()

        def _open_save_dir(self) -> None:
            if platform.system() == "Windows":
                subprocess.Popen(["explorer", str(self._save_dir.resolve())])
            else:
                webbrowser.open(str(self._save_dir.resolve()))

    if QApplication.instance() is None:
        try:
            QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        except Exception:
            pass
    app = QApplication.instance() or QApplication(sys.argv)
    setTheme(Theme.DARK)
    setThemeColor("#58D5A8")
    win = KononectRecorderWindow()
    win.show()

    if _grab_all_tabs_dir is not None:
        _grab_all_tabs_dir.mkdir(parents=True, exist_ok=True)
        for page_w, fname in ((win._page_collect, "rec_tab1_collect.png"), (win._page_clips, "rec_tab2_clips_setup.png")):
            win.switchTo(page_w)
            t_end = time.perf_counter() + 0.25
            while time.perf_counter() < t_end:
                app.processEvents()
                time.sleep(0.01)
            win.grab().save(str(_grab_all_tabs_dir / fname))
        win.close()
        return 0

    return int(app.exec())


def launch_recorder_gui() -> int:
    """Launch the friendly GUI Data Collector (native Windows 11 Fluent UI when PySide6 is installed, Tkinter fallback otherwise)."""
    if _is_fluent_recorder_available():
        return launch_fluent_recorder_gui()
    return _launch_tk_recorder_gui()


def _launch_tk_recorder_gui() -> int:
    """Minimal zero-Qt Tkinter fallback GUI launcher when PySide6 is not installed."""
    import subprocess
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import webbrowser

    root = tk.Tk()
    root.title("Kononect Raw Data Recorder & Previewer")
    root.geometry("660x680")
    root.configure(bg="#131720")

    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("TFrame", background="#131720")
    style.configure("TLabel", background="#131720", foreground="#e6edf3", font=("Segoe UI", 10))
    style.configure("Header.TLabel", background="#131720", foreground="#58d5a8", font=("Segoe UI", 15, "bold"))
    style.configure("Sub.TLabel", background="#131720", foreground="#9ba7b4", font=("Segoe UI", 9))
    style.configure("TCheckbutton", background="#131720", foreground="#e6edf3", font=("Segoe UI", 10))
    style.configure("TRadiobutton", background="#131720", foreground="#e6edf3", font=("Segoe UI", 10))

    frm = ttk.Frame(root, padding=18)
    frm.pack(fill="both", expand=True)

    ttk.Label(frm, text="phystools | Kononect Raw Recorder & Previewer", style="Header.TLabel").pack(anchor="w")
    ttk.Label(
        frm,
        text="Live RGB + Depth previewer, raw dataset recorder, & .zip clip player — works with Stock OR Modded Xbox 360 Kinect 1414/1473 (no webcam required!).",
        style="Sub.TLabel",
        wraplength=615,
    ).pack(anchor="w", pady=(2, 10))

    # Detected cameras panel
    cam_box = tk.LabelFrame(frm, text=" 1. Detected Cameras (Kinect 1414/1473 Stock or Modded, PS3 Eye, Webcams) ", bg="#1a202c", fg="#58d5a8", font=("Segoe UI", 10, "bold"), padx=10, pady=8)
    cam_box.pack(fill="x", pady=(0, 8))
    cam_vars: list[tuple[tk.BooleanVar, str]] = []
    kinect_prof_var = tk.StringVar(value="auto")

    def populate_cams() -> None:
        for w in cam_box.winfo_children():
            w.destroy()
        cam_vars.clear()
        found = discover_all_cameras(probe_webcams=True)
        entries: list[tuple[str, str, bool, str]] = []
        for idx, k in enumerate(found.get("kinects", [])):
            st = str(k.get("status", "ready"))
            if st == "needs_winusb":
                tag = "NEEDS WinUSB DRIVER — open Zadig -> Xbox NUI Camera -> WinUSB!"
                col = "#ff9b71"
                chk = True
            elif st == "busy":
                tag = "BUSY — close Amethyst / Kinect Studio / other recorder!"
                col = "#ff9b71"
                chk = True
            elif st == "access_denied":
                tag = "ACCESS DENIED — check Zadig WinUSB / permissions!"
                col = "#ff9b71"
                chk = True
            elif st != "ready":
                tag = f"USB {st} — power-cycle Kinect (unplug 12V + USB 5s)"
                col = "#ff9b71"
                chk = True
            else:
                tag = "READY (works standalone, no webcam needed!)"
                col = "#8be9a8"
                chk = True
            entries.append((f"kinect:{idx}:rgbd:__KPROF__", f"Xbox 360 Kinect #{idx} (bus={k.get('bus')}, addr={k.get('address')}) — {tag}", chk, col))
        for idx, p in enumerate(found.get("ps3_eyes", [])):
            entries.append((f"ps3eye:{idx}:640x480@50", f"PlayStation 3 Eye #{idx} (640x480@50 WinUSB, bus={p.get('bus')})", True, "#e6edf3"))
        for w_cam in found.get("webcams", []):
            di = w_cam["device_index"]
            entries.append((w_cam["spec"], f"USB Webcam #{di} ({w_cam['width']}x{w_cam['height']}@{w_cam['fps']:.0f}fps)", True, "#e6edf3"))
        if not entries:
            if found.get("kinect_aux_no_power"):
                msg = (
                    "Kinect USB Motor detected (045E:02B0), but Camera (045E:02AE) is missing!\n"
                    "-> Plug in the Kinect's external 12V wall power brick (green LED ON), wait 3s, and click Rescan."
                )
            else:
                msg = (
                    "No cameras detected yet — plug in your Xbox 360 Kinect (12V wall power + WinUSB via Zadig), "
                    "PS3 Eye, or webcam and click Rescan!"
                )
            tk.Label(
                cam_box,
                text=msg,
                bg="#1a202c", fg="#ff9b71", wraplength=595, justify="left", font=("Segoe UI", 9, "bold"),
            ).pack(anchor="w")
        else:
            for spec, label, default_on, fg_col in entries:
                bv = tk.BooleanVar(value=default_on)
                cam_vars.append((bv, spec))
                tk.Checkbutton(
                    cam_box, text=label, variable=bv, bg="#1a202c", fg=fg_col, selectcolor="#253042",
                    activebackground="#1a202c", activeforeground="#ffffff", font=("Segoe UI", 9),
                ).pack(anchor="w", pady=1)

    populate_cams()
    top_ctrl = tk.Frame(frm, bg="#131720")
    top_ctrl.pack(fill="x", pady=(0, 8))
    tk.Label(top_ctrl, text="Kinect Mode:", bg="#131720", fg="#9ba7b4", font=("Segoe UI", 9)).pack(side="left")
    ttk.Combobox(
        top_ctrl,
        textvariable=kinect_prof_var,
        values=("auto", "stock", "ultra", "max", "extreme", "roi120", "safe"),
        width=8,
        state="readonly",
    ).pack(side="left", padx=(6, 10))
    tk.Label(top_ctrl, text="(auto = Stock 30Hz ISO or Modded 60-120+Hz BULK)", bg="#131720", fg="#7d8a99", font=("Segoe UI", 8)).pack(side="left")

    def show_driver_help() -> None:
        help_txt = (
            "Xbox 360 Kinect Quick Setup & Troubleshooting:\n\n"
            "1. External 12V Power Required:\n"
            "   USB 5V alone cannot power the camera — plug the Kinect's 12V wall brick in and verify its green LED.\n\n"
            "2. Bind 'WinUSB' in Zadig (Windows, one-time setup):\n"
            "   - Open Zadig (https://zadig.akeo.ie/)\n"
            "   - Options -> List All Devices\n"
            "   - Select 'Xbox NUI Camera' (VID 045E, PID 02AE) — NOT 'Xbox NUI Motor'\n"
            "   - Select driver 'WinUSB' (recommended over libusbK) -> Replace Driver\n\n"
            "3. If Kinect stalls or shows 0 frames:\n"
            "   - Unplug BOTH the 12V wall power and USB cable for 5 seconds, then plug directly into a PC USB port."
        )
        if messagebox.askyesno("Kinect Driver & Power Help", help_txt + "\n\nOpen https://zadig.akeo.ie/ in your browser?"):
            webbrowser.open("https://zadig.akeo.ie/")

    tk.Button(top_ctrl, text="Rescan Cameras", command=populate_cams, bg="#263244", fg="#e6edf3", relief="flat", padx=10, pady=4).pack(side="right")
    tk.Button(top_ctrl, text="Kinect Setup Help", command=show_driver_help, bg="#263244", fg="#79c0ff", relief="flat", padx=10, pady=4).pack(side="right", padx=(0, 6))

    # Privacy & duration options
    opt_box = tk.LabelFrame(frm, text=" 2. Raw Data / Privacy & Recording Options ", bg="#1a202c", fg="#58d5a8", font=("Segoe UI", 10, "bold"), padx=10, pady=8)
    opt_box.pack(fill="x", pady=(0, 8))

    priv_var = tk.StringVar(value="blur-face")
    for val, txt in (
        ("blur-face", "Blur Faces (Default — blurs faces before saving, keeps body & lossless 16-bit depth crisp)"),
        ("none", "Full Raw Data — Unblurred RGB + Lossless 16-bit Depth (ideal for local raw inspection & micro-expressions)"),
        ("depth-and-pose", "Depth Only — Zero RGB Video (maximum privacy, 16-bit metric depth + timestamps only)"),
    ):
        tk.Radiobutton(
            opt_box, text=txt, variable=priv_var, value=val, bg="#1a202c", fg="#e6edf3",
            selectcolor="#253042", activebackground="#1a202c", activeforeground="#ffffff", font=("Segoe UI", 9),
        ).pack(anchor="w")

    row_bm_tk = tk.Frame(opt_box, bg="#1a202c")
    row_bm_tk.pack(fill="x", pady=(4, 2))
    tk.Label(row_bm_tk, text="Face Blur Timing:", bg="#1a202c", fg="#9ba7b4", font=("Segoe UI", 9)).pack(side="left", padx=(18, 6))
    blur_mode_var = tk.StringVar(value="Standard (Blur During — Default)")
    blur_mode_cb_tk = ttk.Combobox(
        row_bm_tk,
        textvariable=blur_mode_var,
        values=("Standard (Blur During — Default)", "Fast (Blur After Recording)"),
        width=32,
        state="readonly",
    )
    blur_mode_cb_tk.pack(side="left")

    def _sync_tk_blur_state(*_args: Any) -> None:
        blur_mode_cb_tk.config(state="readonly" if priv_var.get() == "blur-face" else "disabled")

    priv_var.trace_add("write", _sync_tk_blur_state)
    _sync_tk_blur_state()

    def _active_tk_blur_mode() -> BlurMode:
        return resolve_recorder_blur_mode("After" in blur_mode_var.get())

    row_d = tk.Frame(opt_box, bg="#1a202c")
    row_d.pack(fill="x", pady=(8, 2))
    tk.Label(row_d, text="Duration (sec):", bg="#1a202c", fg="#e6edf3").pack(side="left")
    dur_var = tk.StringVar(value="60")
    ttk.Combobox(row_d, textvariable=dur_var, values=("15", "30", "60", "90", "120", "180"), width=5, state="readonly").pack(side="left", padx=(6, 12))
    tk.Label(row_d, text="FPS:", bg="#1a202c", fg="#e6edf3").pack(side="left")
    fps_var = tk.StringVar(value="30")
    ttk.Combobox(row_d, textvariable=fps_var, values=("30", "60", "90", "120"), width=5, state="readonly").pack(side="left", padx=(6, 12))
    guided_var = tk.BooleanVar(value=True)
    tk.Checkbutton(
        row_d, text="Guided Pose Prompts", variable=guided_var,
        bg="#1a202c", fg="#e6edf3", selectcolor="#253042", activebackground="#1a202c", activeforeground="#ffffff",
    ).pack(side="left")

    rec_preview_var = tk.BooleanVar(value=False)
    tk.Checkbutton(
        opt_box,
        text="Minimal live preview while recording (<=6 Hz; uncheck for zero-preview max 120 Hz HUD)",
        variable=rec_preview_var,
        bg="#1a202c", fg="#9ba7b4", selectcolor="#253042", activebackground="#1a202c", activeforeground="#ffffff", font=("Segoe UI", 8),
    ).pack(anchor="w", pady=(2, 0))

    # Contributor info + optional calibration file
    meta_box = tk.LabelFrame(frm, text=" 3. Optional Contributor Info ", bg="#1a202c", fg="#58d5a8", font=("Segoe UI", 10, "bold"), padx=10, pady=8)
    meta_box.pack(fill="x", pady=(0, 10))
    r1 = tk.Frame(meta_box, bg="#1a202c")
    r1.pack(fill="x", pady=2)
    tk.Label(r1, text="Discord Handle:", width=15, anchor="w", bg="#1a202c", fg="#e6edf3").pack(side="left")
    contrib_ent = tk.Entry(r1, bg="#0f141c", fg="#e6edf3", insertbackground="#ffffff", relief="flat")
    contrib_ent.pack(side="left", fill="x", expand=True, ipady=3)

    r2 = tk.Frame(meta_box, bg="#1a202c")
    r2.pack(fill="x", pady=2)
    tk.Label(r2, text="Setup Notes:", width=15, anchor="w", bg="#1a202c", fg="#e6edf3").pack(side="left")
    notes_ent = tk.Entry(r2, bg="#0f141c", fg="#e6edf3", insertbackground="#ffffff", relief="flat")
    notes_ent.pack(side="left", fill="x", expand=True, ipady=3)

    cal_var = tk.StringVar(value="")
    r3 = tk.Frame(meta_box, bg="#1a202c")
    r3.pack(fill="x", pady=2)
    tk.Label(r3, text="Rig Cal JSON:", width=15, anchor="w", bg="#1a202c", fg="#e6edf3").pack(side="left")
    tk.Entry(r3, textvariable=cal_var, bg="#0f141c", fg="#9ba7b4", relief="flat").pack(side="left", fill="x", expand=True, ipady=3)
    tk.Button(
        r3, text="Browse", bg="#263244", fg="#e6edf3", relief="flat", padx=8,
        command=lambda: cal_var.set(filedialog.askopenfilename(filetypes=[("Rig JSON", "*.json")]) or cal_var.get()),
    ).pack(side="left", padx=(6, 0))

    status_lbl = ttk.Label(frm, text="Ready — click Live Camera Previewer (press R to record raw) or Start Guided Recording!", style="Sub.TLabel")
    status_lbl.pack(anchor="w", pady=(0, 6))

    save_dir_default = Path.home() / "Documents" / "KononectRecordings"

    def _selected_specs() -> list[str]:
        kprof = kinect_prof_var.get().strip() or "auto"
        return [spec.replace("__KPROF__", kprof) for bv, spec in cam_vars if bv.get()]

    def _show_share_dialog(out_zip: Path) -> None:
        ver = verify_dataset_bundle(out_zip)
        status_lbl.config(text=f"Saved & verified: {out_zip.name} ({ver['size_mb']:.1f} MB, {ver['frames']} frames)!")
        dlg = tk.Toplevel(root)
        dlg.title("Clip Ready — Preview or Share!")
        dlg.geometry("560x270")
        dlg.configure(bg="#131720")
        tk.Label(dlg, text="Recording Verified & Bundled!", bg="#131720", fg="#58d5a8", font=("Segoe UI", 13, "bold")).pack(pady=(14, 4))
        tk.Label(
            dlg,
            text=f"{out_zip.name}  ({ver['size_mb']:.1f} MB | {ver['frames']} frames | privacy={ver['privacy_mode']})\n\n"
                 "Preview your RGB + Depth clip below, or upload the .zip to catbox.moe,\n"
                 "Google Drive, or MediaFire and DM the link to 'resonite' (@resonite) on Discord!",
            bg="#131720", fg="#e6edf3", justify="center", font=("Segoe UI", 9),
        ).pack(pady=(2, 12))
        b_row = tk.Frame(dlg, bg="#131720")
        b_row.pack(pady=6)

        def open_folder() -> None:
            if platform.system() == "Windows":
                subprocess.Popen(["explorer", "/select,", str(out_zip.resolve())])
            else:
                webbrowser.open(str(out_zip.parent.resolve()))

        def preview_this() -> None:
            dlg.withdraw()
            root.withdraw()
            try:
                preview_dataset_bundle(out_zip)
            except Exception as exc:
                messagebox.showerror("Preview Error", str(exc))
            finally:
                root.deiconify()
                dlg.deiconify()

        tk.Button(b_row, text="Preview Clip", command=preview_this, bg="#1f6feb", fg="#ffffff", relief="flat", padx=12, pady=6, font=("Segoe UI", 9, "bold")).pack(side="left", padx=4)
        tk.Button(b_row, text="Open Folder (.zip)", command=open_folder, bg="#2ea043", fg="#ffffff", relief="flat", padx=12, pady=6, font=("Segoe UI", 9, "bold")).pack(side="left", padx=4)
        tk.Button(b_row, text="catbox.moe", command=lambda: webbrowser.open("https://catbox.moe/"), bg="#263244", fg="#e6edf3", relief="flat", padx=10, pady=6).pack(side="left", padx=4)
        tk.Button(b_row, text="Google Drive", command=lambda: webbrowser.open("https://drive.google.com/"), bg="#263244", fg="#e6edf3", relief="flat", padx=10, pady=6).pack(side="left", padx=4)
        tk.Button(b_row, text="MediaFire", command=lambda: webbrowser.open("https://www.mediafire.com/"), bg="#263244", fg="#e6edf3", relief="flat", padx=10, pady=6).pack(side="left", padx=4)

    def on_live_preview() -> None:
        selected = _selected_specs()
        if not selected:
            messagebox.showwarning("No Camera Selected", "Please select at least one connected camera first!")
            return
        cal_p = Path(cal_var.get()) if cal_var.get().strip() else None
        status_lbl.config(text="Live preview open — press [R] to start/stop raw recording, [P] minimal HUD, [D] view, [M] mirror, [S] snapshot, [Q] close.")
        root.withdraw()
        saved_zip: Path | None = None
        try:
            saved_zip = run_live_preview(
                cam_specs=selected,
                calibration=cal_p,
                privacy=priv_var.get(),  # type: ignore[arg-type]
                fps=float(fps_var.get()),
                contributor=contrib_ent.get().strip(),
                notes=notes_ent.get().strip(),
                save_dir=save_dir_default,
                rec_preview_fps=(6.0 if rec_preview_var.get() else 0.0),
                blur_mode=_active_tk_blur_mode(),
            )
        except KinectError as exc:
            root.deiconify()
            status_lbl.config(text=f"Kinect issue: {exc.title}")
            messagebox.showerror(exc.title, str(exc))
            return
        except Exception as exc:
            root.deiconify()
            messagebox.showerror("Live Preview Error", str(exc))
            return
        root.deiconify()
        if saved_zip is not None and saved_zip.exists():
            _show_share_dialog(saved_zip)
        else:
            status_lbl.config(text="Live preview closed cleanly.")

    tk_rec_state: dict[str, Any] = {
        "thread": None,
        "stop_evt": threading.Event(),
        "lock": threading.Lock(),
        "status": None,
        "done": False,
        "error": None,
        "out_zip": None,
    }

    def on_record() -> None:
        th_cur = tk_rec_state["thread"]
        if th_cur is not None and th_cur.is_alive():
            tk_rec_state["stop_evt"].set()
            status_lbl.config(text="Stopping & flushing async queue to .zip...")
            return

        selected = _selected_specs()
        if not selected:
            messagebox.showwarning("No Camera Selected", "Please select at least one connected camera first!")
            return
        save_dir_default.mkdir(parents=True, exist_ok=True)
        out_zip = save_dir_default / f"kononect_clip_{time.strftime('%Y%m%d_%H%M%S')}.zip"
        cal_p = Path(cal_var.get()) if cal_var.get().strip() else None
        target_fps = float(fps_var.get())
        want_prev = bool(rec_preview_var.get())
        tk_blur_mode = _active_tk_blur_mode()

        if want_prev:
            # OpenCV HighGUI runs on main thread for cross-platform safety (throttled <=6 Hz, [P] minimal HUD!)
            status_lbl.config(text=f"Recording at {target_fps:.0f} Hz (minimal 6 Hz preview — press [P] for HUD-only, [Q] to stop)...")
            root.withdraw()
            try:
                _run_recording_session(
                    cam_specs=selected,
                    calibration=cal_p,
                    duration=float(dur_var.get()),
                    fps=target_fps,
                    privacy=priv_var.get(),  # type: ignore[arg-type]
                    guided=bool(guided_var.get()),
                    countdown=4,
                    contributor=contrib_ent.get().strip(),
                    notes=notes_ent.get().strip(),
                    out_zip=out_zip,
                    no_gui=False,
                    blur_mode=tk_blur_mode,
                    preview_fps=6.0,
                )
            except KinectError as exc:
                root.deiconify()
                status_lbl.config(text=f"Kinect issue: {exc.title}")
                messagebox.showerror(exc.title, str(exc))
                return
            except Exception as exc:
                root.deiconify()
                messagebox.showerror("Recording Error", str(exc))
                return
            root.deiconify()
            if out_zip.exists():
                _show_share_dialog(out_zip)
            return

        # Zero-preview max-FPS headless background recording: keeps Tkinter window responsive with live HUD + Stop button!
        tk_rec_state["stop_evt"].clear()
        with tk_rec_state["lock"]:
            tk_rec_state["status"] = None
            tk_rec_state["done"] = False
            tk_rec_state["error"] = None
            tk_rec_state["out_zip"] = out_zip
        rec_btn.config(text="Stop & Save .zip", bg="#da3633", activebackground="#f85149")
        status_lbl.config(text=f"Starting zero-preview {target_fps:.0f} Hz recording...")

        def on_st(st: dict[str, Any]) -> None:
            with tk_rec_state["lock"]:
                tk_rec_state["status"] = st

        def tk_worker() -> None:
            err: BaseException | None = None
            try:
                _run_recording_session(
                    cam_specs=selected,
                    calibration=cal_p,
                    duration=float(dur_var.get()),
                    fps=target_fps,
                    privacy=priv_var.get(),  # type: ignore[arg-type]
                    guided=bool(guided_var.get()),
                    countdown=4,
                    contributor=contrib_ent.get().strip(),
                    notes=notes_ent.get().strip(),
                    out_zip=out_zip,
                    no_gui=True,
                    blur_mode=tk_blur_mode,
                    preview_fps=0.0,
                    stop_event=tk_rec_state["stop_evt"],
                    status_callback=on_st,
                )
            except BaseException as exc:
                err = exc
            with tk_rec_state["lock"]:
                tk_rec_state["error"] = err
                tk_rec_state["done"] = True

        def poll_tk() -> None:
            with tk_rec_state["lock"]:
                st = tk_rec_state["status"]
                done = tk_rec_state["done"]
                err = tk_rec_state["error"]
                zp = tk_rec_state["out_zip"]
            if st is not None:
                ph = st.get("phase", "")
                if ph == "countdown":
                    status_lbl.config(text=f"{st.get('prompt', 'STARTING')} — {st.get('tip', '')}")
                elif ph == "recording":
                    status_lbl.config(
                        text=(
                            f"REC {float(st.get('elapsed_s', 0)):4.1f}/{float(st.get('duration_s', 0)):.0f}s | "
                            f"{int(st.get('frames', 0))}f ({float(st.get('hz', 0)):5.1f} Hz) | "
                            f"q={int(st.get('queue_depth', 0))} | {st.get('prompt', '')}"
                        )
                    )
                elif ph == "finalizing":
                    if st.get("blur_after"):
                        status_lbl.config(text=f"Blurring faces after recording & verifying .zip ({int(st.get('frames', 0))} frames)...")
                    else:
                        status_lbl.config(text=f"Flushing async queue & verifying .zip ({int(st.get('frames', 0))} frames)...")
            if done:
                th = tk_rec_state["thread"]
                if th is not None:
                    th.join(timeout=1.0)
                    tk_rec_state["thread"] = None
                rec_btn.config(text="Start Recording", bg="#2ea043", activebackground="#3fb950")
                if err is not None:
                    if isinstance(err, KinectError):
                        status_lbl.config(text=f"Kinect issue: {err.title}")
                        messagebox.showerror(err.title, str(err))
                    else:
                        messagebox.showerror("Recording Error", str(err))
                elif zp is not None and zp.exists():
                    _show_share_dialog(zp)
                else:
                    status_lbl.config(text="Recording cancelled.")
                return
            root.after(180, poll_tk)

        th_new = threading.Thread(target=tk_worker, name="KononectTkRecorder", daemon=True)
        tk_rec_state["thread"] = th_new
        th_new.start()
        root.after(180, poll_tk)

    def on_tk_close() -> None:
        th = tk_rec_state["thread"]
        if th is not None and th.is_alive():
            tk_rec_state["stop_evt"].set()
            th.join(timeout=5.0)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_tk_close)

    def on_play_saved_zip() -> None:
        init_dir = str(save_dir_default) if save_dir_default.exists() else str(Path.home())
        picked = filedialog.askopenfilename(
            title="Select a Recorded Kononect Dataset Clip (.zip)",
            initialdir=init_dir,
            filetypes=[("Kononect Dataset Bundles", "*.zip"), ("All Files", "*.*")],
        )
        if not picked:
            return
        root.withdraw()
        try:
            preview_dataset_bundle(Path(picked))
        except Exception as exc:
            root.deiconify()
            messagebox.showerror("Clip Preview Error", str(exc))
            return
        root.deiconify()
        status_lbl.config(text=f"Finished previewing {Path(picked).name}.")

    btn_row = tk.Frame(frm, bg="#131720")
    btn_row.pack(fill="x", pady=(4, 6))
    tk.Button(
        btn_row,
        text="Live Camera Previewer",
        command=on_live_preview,
        bg="#1f6feb",
        fg="#ffffff",
        activebackground="#388bfd",
        relief="flat",
        font=("Segoe UI", 10, "bold"),
        padx=12,
        pady=10,
    ).pack(side="left", fill="x", expand=True, padx=(0, 6))
    rec_btn = tk.Button(
        btn_row,
        text="Start Recording",
        command=on_record,
        bg="#2ea043",
        fg="#ffffff",
        activebackground="#3fb950",
        relief="flat",
        font=("Segoe UI", 10, "bold"),
        padx=12,
        pady=10,
    )
    rec_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))
    tk.Button(
        btn_row,
        text="Preview Saved Clip (.zip)",
        command=on_play_saved_zip,
        bg="#30363d",
        fg="#e6edf3",
        activebackground="#484f58",
        relief="flat",
        font=("Segoe UI", 10, "bold"),
        padx=12,
        pady=10,
    ).pack(side="left", fill="x", expand=True)

    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
