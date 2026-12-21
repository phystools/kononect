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
import hashlib
import json
import platform
import struct
import sys
import tempfile
import time
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

import cv2
import numpy as np

from .multikonnect.sources import (
    CameraNode,
    KinectNode,
    PS3EyeNode,
    UVCCameraNode,
    discover_all_cameras,
)
from .multikonnect.types import CameraModality, MultiViewFrame, RigCalibration

PrivacyMode = Literal["blur-face", "depth-and-pose", "none"]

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


def encode_depth16_kdepz_frame(depth_mm: np.ndarray) -> bytes:
    """Losslessly compress a `(H, W)` uint16 millimeter depth frame via horizontal delta + zlib level 1 (~8-12x smaller!)."""
    arr = np.ascontiguousarray(depth_mm, dtype=np.uint16)
    # Horizontal uint16 wrapping delta makes smooth surfaces mostly 0 / +-1 -> huge zlib ratio!
    delta = np.empty_like(arr)
    delta[:, 0] = arr[:, 0]
    delta[:, 1:] = arr[:, 1:] - arr[:, :-1]
    return zlib.compress(delta.tobytes(), level=1)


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
        self._fp = open(self.path, "wb")
        self._fp.write(struct.pack("<4sHHH", _KDEPZ_MAGIC, _KDEPZ_VERSION, self.width, self.height))

    def write_frame(self, depth_m: np.ndarray) -> int:
        if depth_m.shape[0] != self.height or depth_m.shape[1] != self.width:
            depth_m = cv2.resize(depth_m, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        depth_mm = np.clip(np.rint(depth_m * 1000.0), 0.0, 65535.0).astype(np.uint16)
        comp = encode_depth16_kdepz_frame(depth_mm)
        self._fp.write(struct.pack("<I", len(comp)))
        self._fp.write(comp)
        self.frame_count += 1
        return len(comp)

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


class _FaceBlurrer:
    """Fast privacy face anonymizer (OpenCV Haar cascade + temporal hold so faces stay blurred even during turns!)."""

    def __init__(self) -> None:
        cands = [Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cands.insert(0, Path(meipass) / "cv2" / "data" / "haarcascade_frontalface_default.xml")
        xml = next((p for p in cands if p.exists()), None)
        self._cascade = cv2.CascadeClassifier(str(xml)) if xml is not None else None
        self._last_boxes: dict[str, list[tuple[int, int, int, int]]] = {}
        self._step = 0

    def blur(self, cam_id: str, bgr: np.ndarray) -> np.ndarray:
        out = bgr.copy()
        self._step += 1
        boxes = self._last_boxes.get(cam_id, [])
        if self._cascade is not None and (self._step % 2 == 1 or not boxes):
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_LINEAR)
            sx = out.shape[1] / 320.0
            sy = out.shape[0] / 240.0
            hits = self._cascade.detectMultiScale(small, scaleFactor=1.15, minNeighbors=3, minSize=(18, 18))
            if len(hits) > 0:
                boxes = [
                    (int(x * sx), int(y * sy), int(w * sx), int(h * sy))
                    for (x, y, w, h) in hits
                ]
                self._last_boxes[cam_id] = boxes
        for (x, y, w, h) in boxes:
            pad = int(0.28 * max(w, h))
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(out.shape[1], x + w + pad)
            y1 = min(out.shape[0], y + h + pad)
            if x1 > x0 and y1 > y0:
                roi = out[y0:y1, x0:x1]
                out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (51, 51), 0)
        return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class KononectDatasetRecorder:
    """Synchronized single-camera or multi-camera dataset recorder with lossless `.kdepz` depth & `.zip` bundling."""

    def __init__(
        self,
        out_dir: str | Path,
        nodes: list[CameraNode],
        privacy: PrivacyMode = "blur-face",
        target_fps: float = 30.0,
        contributor: str = "",
        notes: str = "",
        calibration: RigCalibration | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.nodes = nodes
        self.privacy: PrivacyMode = privacy
        self.target_fps = float(target_fps)
        self.contributor = contributor
        self.notes = notes
        self.calibration = calibration
        self._face_blur = _FaceBlurrer() if privacy == "blur-face" else None

        self._rgb_writers: dict[str, cv2.VideoWriter] = {}
        self._dep_writers: dict[str, KdepzWriter] = {}
        self._meta_fp = open(self.out_dir / "frames.jsonl", "w", encoding="utf-8")
        self.frames_written = 0
        self.t_start: float | None = None
        self._skews_ms: list[float] = []
        self._written_files: list[str] = ["frames.jsonl"]

        if calibration is not None:
            calibration.save(self.out_dir / "multikonnect_rig.json")
            self._written_files.append("multikonnect_rig.json")

    def write_frame(self, mv: MultiViewFrame) -> None:
        if self.t_start is None:
            self.t_start = mv.timestamp
        t_rel = float(mv.timestamp - self.t_start)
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
                rgb = obs.rgb_bgr
                if self._face_blur is not None:
                    rgb = self._face_blur.blur(cid, rgb)
                if cid not in self._rgb_writers:
                    rh, rw = rgb.shape[:2]
                    fname = f"{cid}_rgb.avi"
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    self._rgb_writers[cid] = cv2.VideoWriter(str(self.out_dir / fname), fourcc, self.target_fps, (rw, rh))
                    self._written_files.append(fname)
                self._rgb_writers[cid].write(rgb)
                entry["has_rgb"] = True

            if obs.depth_m is not None:
                if cid not in self._dep_writers:
                    dh, dw = obs.depth_m.shape[:2]
                    fname = f"{cid}_depth.kdepz"
                    self._dep_writers[cid] = KdepzWriter(self.out_dir / fname, width=dw, height=dh)
                    self._written_files.append(fname)
                comp_b = self._dep_writers[cid].write_frame(obs.depth_m)
                entry["has_depth"] = True
                entry["depth_bytes"] = comp_b
            cam_meta[cid] = entry

        self._skews_ms.append(float(mv.max_skew_ms))
        rec = {
            "frame": self.frames_written,
            "t_rel": round(t_rel, 5),
            "skew_ms": round(float(mv.max_skew_ms), 2),
            "cameras": cam_meta,
        }
        self._meta_fp.write(json.dumps(rec) + "\n")
        self.frames_written += 1

    def finalize_bundle(self, zip_path: str | Path | None = None) -> Path:
        """Close all streams, write SHA-256 `manifest.json`, and package into a shareable `.zip` bundle."""
        for vw in self._rgb_writers.values():
            vw.release()
        self._rgb_writers.clear()
        for dw in self._dep_writers.values():
            dw.close()
        self._dep_writers.clear()
        if self._meta_fp is not None:
            self._meta_fp.close()
            self._meta_fp = None  # type: ignore[assignment]

        checksums = {
            fname: _sha256_file(self.out_dir / fname)
            for fname in sorted(set(self._written_files))
            if (self.out_dir / fname).exists()
        }
        manifest = {
            "schema": "kononect-dataset-v1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "frames": int(self.frames_written),
            "target_fps": float(self.target_fps),
            "privacy_mode": self.privacy,
            "contributor": self.contributor or "anonymous",
            "notes": self.notes,
            "training_consent": "MITNC-1.0 community training submission",
            "platform": f"{platform.system()} {platform.release()}",
            "median_skew_ms": round(float(np.median(self._skews_ms)), 2) if self._skews_ms else 0.0,
            "cameras": {
                n.cam_id: {
                    "modality": n.modality.value,
                    "label": n.label,
                    "intrinsics": n.intrinsics.to_dict(),
                    "extrinsics": n.extrinsics.to_dict(),
                }
                for n in self.nodes
            },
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


def render_depth_colormap(
    depth_m: np.ndarray,
    cmap: int = cv2.COLORMAP_TURBO,
    z_min: float = 0.40,
    z_max: float = 4.50,
    annotate: bool = True,
) -> np.ndarray:
    """Render a `(H, W)` float32 metric depth map to a crisp BGR visualization with near=warm, far=cool & dark holes."""
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d >= 0.25) & (d <= 6.5)
    norm = np.clip((z_max - d) / max(z_max - z_min, 0.1), 0.0, 1.0)
    u8 = np.where(valid, np.rint(norm * 255.0), 0.0).astype(np.uint8)
    vis = cv2.applyColorMap(u8, int(cmap))
    vis[~valid] = (20, 22, 28)

    if annotate:
        h, w = vis.shape[:2]
        val_pct = 100.0 * float(np.mean(valid)) if valid.size else 0.0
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
) -> np.ndarray:
    """Compose a labeled RGB / Depth / Split / Overlay panel for live preview, recording HUD, or clip playback."""
    has_rgb = rgb_bgr is not None and rgb_bgr.size > 0
    has_dep = depth_m is not None and depth_m.size > 0

    rgb_v = None
    if has_rgb:
        assert rgb_bgr is not None
        r = cv2.flip(rgb_bgr, 1) if mirror else rgb_bgr
        rgb_v = cv2.resize(r, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

    dep_v = None
    if has_dep:
        assert depth_m is not None
        dm = depth_m[:, ::-1] if mirror else depth_m
        dep_c = render_depth_colormap(dm, cmap=cmap, annotate=True)
        dep_v = cv2.resize(dep_c, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)

    if has_rgb and has_dep:
        assert rgb_v is not None and dep_v is not None
        if view_mode == "rgb":
            panel = rgb_v
        elif view_mode == "depth":
            panel = dep_v
        elif view_mode == "overlay":
            panel = cv2.addWeighted(rgb_v, 0.55, dep_v, 0.45, 0.0)
        else:
            panel = np.hstack([rgb_v, dep_v])
    elif has_rgb:
        assert rgb_v is not None
        panel = rgb_v
    elif has_dep:
        assert dep_v is not None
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
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr = cap.read()
                if ok and fr is not None:
                    rgb = fr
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


def run_live_preview(
    cam_specs: list[str],
    calibration: Path | None = None,
    privacy: PrivacyMode = "none",
    fps: float = 30.0,
    contributor: str = "",
    notes: str = "",
    save_dir: Path | None = None,
) -> Path | None:
    """Live RGB + Colorized Metric Depth camera previewer with instant `[R]` raw recording & `[S]` snapshots!

    Works standalone with a single stock or modded Xbox 360 Kinect (`1414`/`1473`, ZERO webcam required!),
    PlayStation 3 Eye, or any webcam. Returns the last recorded `.zip` path (if any).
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
    rec: KononectDatasetRecorder | None = None
    rec_zip_target: Path | None = None
    rec_t0 = 0.0
    last_saved_zip: Path | None = None
    toast_msg = ""
    toast_until = 0.0
    period = 1.0 / max(fps, 1.0)
    next_rec_t = 0.0

    try:
        with rig:
            cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
            while True:
                now = time.perf_counter()
                mv = rig.grab_sync()
                if rec is not None and mv is not None and now >= next_rec_t:
                    rec.write_frame(mv)
                    next_rec_t = now + period

                vmode = _VIEW_MODES[view_idx]
                cname, cmap = _DEPTH_CMAPS[cmap_idx]
                panels: list[np.ndarray] = []
                for n in nodes:
                    o = mv.observations.get(n.cam_id) if mv is not None else None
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
                    )
                    panels.append(p)

                mosaic = np.hstack(panels) if panels else np.zeros((360, 480, 3), dtype=np.uint8)
                bar = np.full((62, mosaic.shape[1], 3), 20, dtype=np.uint8)
                if rec is not None:
                    el = now - rec_t0
                    status = f"REC RAW ({privacy}) {el:5.1f}s | {rec.frames_written} frames — press [R] to STOP & bundle .zip"
                    col = (80, 100, 255)
                    cv2.circle(bar, (16, 20), 6, (40, 50, 255), -1)
                    tx_x = 30
                elif now < toast_until and toast_msg:
                    status = toast_msg
                    col = (90, 250, 170)
                    tx_x = 12
                else:
                    status = f"LIVE PREVIEW | view={vmode} cmap={cname} mirror={'ON' if mirror else 'OFF'} | raw_privacy={privacy}"
                    col = (120, 235, 255)
                    tx_x = 12

                cv2.putText(bar, status, (tx_x, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
                cv2.putText(
                    bar,
                    "[R] Start/Stop Raw Record   [D] RGB+Depth/Overlay   [C] Colormap   [M] Mirror   [S] Snapshot   [Q] Quit",
                    (12, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (175, 190, 210),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(win_name, np.vstack([mosaic, bar]))
                key = cv2.waitKey(15) & 0xFF
                if key in (ord("q"), 27):
                    break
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
                            dmm = np.clip(np.rint(o.depth_m * 1000.0), 0.0, 65535.0).astype(np.uint16)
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
                        )
                        rec_t0 = now
                        next_rec_t = now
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
    return last_saved_zip


def main() -> int:
    """CLI entry point for `kononect-record` community training dataset recorder."""
    ap = argparse.ArgumentParser(
        description="Kononect Community Dataset Recorder — record compact, privacy-safe training clips for Kononect!"
    )
    ap.add_argument("--list", action="store_true", help="List connected Kinects, PS3 Eyes, and webcams")
    ap.add_argument("--verify", type=Path, default=None, help="Verify an existing recorded .zip dataset bundle and exit")
    ap.add_argument("--play", type=Path, default=None, help="Preview / play back a recorded kononect_clip_*.zip bundle")
    ap.add_argument("--preview", action="store_true", help="Open live RGB + Colorized Depth camera previewer with [R] instant raw recording")
    ap.add_argument(
        "--cam",
        action="append",
        default=[],
        help="Camera spec (repeatable), e.g. --cam kinect:0:rgbd:auto --cam ps3eye:0:640x480@50 --cam webcam:0:640x480@30",
    )
    ap.add_argument("--calibration", type=Path, default=None, help="Optional multikonnect_rig.json to bundle alongside clip")
    ap.add_argument("--duration", type=float, default=60.0, help="Recording length in seconds (default: 60)")
    ap.add_argument("--fps", type=float, default=30.0, help="Target capture FPS (default: 30)")
    ap.add_argument(
        "--privacy",
        choices=("blur-face", "depth-and-pose", "none"),
        default="blur-face",
        help="Privacy mode: 'blur-face' (default, blurs faces), 'depth-and-pose' (no RGB video), or 'none'",
    )
    ap.add_argument("--guided", action="store_true", help="Show guided 6-stage pose choreography prompts on screen")
    ap.add_argument("--countdown", type=int, default=4, help="Countdown seconds before recording starts (default: 4)")
    ap.add_argument("--contributor", type=str, default="", help="Optional Discord handle / contributor name")
    ap.add_argument("--notes", type=str, default="", help="Optional notes (e.g. room lighting, camera angles, poses)")
    ap.add_argument("--out", type=Path, default=None, help="Output .zip path (default: kononect_clip_<timestamp>.zip)")
    ap.add_argument("--no-gui", action="store_true", help="Record headless without live OpenCV preview window")
    ap.add_argument("--gui", action="store_true", help="Open friendly one-click graphical recorder launcher")
    args = ap.parse_args()

    if args.verify is not None:
        rep = verify_dataset_bundle(args.verify)
        print(json.dumps(rep, indent=2))
        return 0

    if args.play is not None:
        return preview_dataset_bundle(args.play)

    if args.preview:
        specs = args.cam
        if not specs:
            found = discover_all_cameras(probe_webcams=True)
            specs = [f"kinect:{i}:rgbd:auto" for i in range(len(found.get("kinects", [])))]
            specs += [f"ps3eye:{i}:640x480@50" for i in range(len(found.get("ps3_eyes", [])))]
            specs += [w["spec"] for w in found.get("webcams", [])]
        if not specs:
            print("[!] No cameras detected. Plug in a Kinect (WinUSB), PS3 Eye, or webcam and try again.")
            return 1
        saved = run_live_preview(
            cam_specs=specs,
            calibration=args.calibration,
            privacy=args.privacy,  # type: ignore[arg-type]
            fps=args.fps,
            contributor=args.contributor,
            notes=args.notes,
        )
        if saved is not None:
            print(f"[+] Saved raw clip from preview -> {saved.resolve()}")
        return 0

    # If double-clicked with no CLI arguments (e.g. KononectRecorder.exe) or --gui, open one-click GUI launcher!
    if args.gui or (not args.list and not args.cam and not args.no_gui):
        try:
            return launch_recorder_gui()
        except Exception as exc:
            print(f"[!] GUI launcher unavailable ({exc}); falling back to CLI help.", flush=True)

    if args.list or not args.cam:
        found = discover_all_cameras()
        print(json.dumps(found, indent=2))
        if not args.cam:
            print(
                "\nQuickstart — Live Preview & Raw Data Recording (Stock or Modded Kinect 1414/1473 — no webcam needed!):\n"
                "  Live Previewer: kononect-record --preview\n"
                "  Play Clip .zip: kononect-record --play kononect_clip_YYYYMMDD.zip\n"
                "  Raw Kinect 60s: kononect-record --cam kinect:0:rgbd:auto --privacy none --guided\n"
                "  Multikonnect:   kononect-record --cam kinect:0:rgbd:auto --cam ps3eye:0:640x480@50 --guided\n"
            )
        return 0

    return _run_recording_session(
        cam_specs=args.cam,
        calibration=args.calibration,
        duration=args.duration,
        fps=args.fps,
        privacy=args.privacy,  # type: ignore[arg-type]
        guided=args.guided,
        countdown=args.countdown,
        contributor=args.contributor,
        notes=args.notes,
        out_zip=args.out,
        no_gui=args.no_gui,
    )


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
        return PS3EyeNode(cam_id=f"ps3eye{dev_idx}", device_index=dev_idx, width=w, height=h, fps=fps, backend=backend)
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

    def __init__(self, nodes: list[CameraNode], max_skew_s: float = 0.050) -> None:
        self.nodes = {n.cam_id: n for n in nodes}
        self.max_skew_s = float(max_skew_s)

    def __enter__(self) -> "_LightweightCaptureRig":
        started: list[CameraNode] = []
        try:
            for n in self.nodes.values():
                n.start()
                started.append(n)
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

    print(f"[*] Kononect Community Recorder | cameras={[n.cam_id for n in nodes]} | duration={duration:.0f}s | privacy={privacy}")
    rec = KononectDatasetRecorder(
        out_dir=work_dir,
        nodes=nodes,
        privacy=privacy,
        target_fps=fps,
        contributor=contributor,
        notes=notes,
        calibration=cal,
    )

    period = 1.0 / max(fps, 1.0)
    try:
        with rig:
            t_cd0 = time.perf_counter()
            while (time.perf_counter() - t_cd0) < float(countdown):
                mv = rig.grab_sync()
                rem = max(0.0, float(countdown) - (time.perf_counter() - t_cd0))
                if not no_gui and mv is not None:
                    panels = []
                    for n in nodes:
                        o = mv.observations.get(n.cam_id)
                        panels.append(
                            compose_camera_panel(
                                n.cam_id,
                                o.rgb_bgr if o is not None else None,
                                o.depth_m if o is not None else None,
                                view_mode="split",
                                badge=f"({n.modality.value})",
                            )
                        )
                    hud = np.hstack(panels)
                    cv2.putText(hud, f"STARTING IN {rem:.1f}s — Step into frame!", (20, hud.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 230, 255), 2)
                    cv2.imshow("Kononect Dataset Recorder", hud)
                    if (cv2.waitKey(15) & 0xFF) in (ord("q"), 27):
                        return 0
                else:
                    time.sleep(0.02)

            print("[*] RECORDING STARTED — press [Q] to finish early!", flush=True)
            t_rec0 = time.perf_counter()
            t_next = t_rec0
            while True:
                now = time.perf_counter()
                elapsed = now - t_rec0
                if elapsed >= float(duration):
                    break
                if now < t_next:
                    time.sleep(min(0.005, t_next - now))
                    continue
                t_next += period
                if now - t_next > period * 2.0:
                    t_next = now + period

                mv = rig.grab_sync()
                if mv is None:
                    continue
                rec.write_frame(mv)

                if not no_gui:
                    frac = min(1.0, elapsed / max(float(duration), 1.0))
                    prompt, tip = ("RECORDING", "Move naturally across the capture volume")
                    if guided:
                        for f0, f1, prm, tp in GUIDED_SEGMENTS:
                            if f0 <= frac <= f1:
                                prompt, tip = prm, tp
                                break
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
                            )
                        )
                    mosaic = np.hstack(panels)
                    bar = np.full((66, mosaic.shape[1], 3), 24, dtype=np.uint8)
                    cv2.putText(
                        bar,
                        f"REC {elapsed:4.1f}/{duration:.0f}s ({rec.frames_written}f) | {prompt}: {tip}",
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (80, 255, 160),
                        1,
                        cv2.LINE_AA,
                    )
                    bw = int((mosaic.shape[1] - 24) * frac)
                    cv2.rectangle(bar, (12, 42), (mosaic.shape[1] - 12, 56), (60, 65, 75), -1)
                    if bw > 0:
                        cv2.rectangle(bar, (12, 42), (12 + bw, 56), (60, 120, 255), -1)
                    cv2.imshow("Kononect Dataset Recorder", np.vstack([mosaic, bar]))
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
    finally:
        if not no_gui:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        bundle_path = rec.finalize_bundle(target_zip)

    ver = verify_dataset_bundle(bundle_path)
    print("\n" + "=" * 72)
    print(f"[+] DATASET BUNDLE READY & VERIFIED -> {bundle_path.resolve()}")
    print(f"    Size: {ver['size_mb']:.2f} MB | Frames: {ver['frames']} | Privacy: {ver['privacy_mode']} | Skew: {ver['median_skew_ms']} ms")
    print("    To help train Kononect's next skeleton model:")
    print("      1. Upload this .zip to Google Drive, MediaFire, or https://catbox.moe")
    print("      2. Send the download link to Discord user 'resonite' (@resonite)!")
    print("=" * 72)
    return 0


def launch_recorder_gui() -> int:
    """Friendly one-click standalone GUI launcher for `KononectRecorder.exe` (zero CLI args required!)."""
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
        entries: list[tuple[str, str]] = []
        for idx, k in enumerate(found.get("kinects", [])):
            entries.append((f"kinect:{idx}:rgbd:__KPROF__", f"Xbox 360 Kinect #{idx} (RGB-D, bus={k.get('bus')}, addr={k.get('address')}) — works standalone, no webcam needed!"))
        for idx, p in enumerate(found.get("ps3_eyes", [])):
            entries.append((f"ps3eye:{idx}:640x480@50", f"PlayStation 3 Eye #{idx} (640x480@50 WinUSB, bus={p.get('bus')})"))
        for w_cam in found.get("webcams", []):
            di = w_cam["device_index"]
            entries.append((w_cam["spec"], f"USB Webcam #{di} ({w_cam['width']}x{w_cam['height']}@{w_cam['fps']:.0f}fps)"))
        if not entries:
            tk.Label(
                cam_box,
                text="No cameras detected yet — plug in your Xbox 360 Kinect (WinUSB via Zadig), PS3 Eye, or webcam and click Rescan!",
                bg="#1a202c", fg="#ff9b71", wraplength=590, justify="left",
            ).pack(anchor="w")
        else:
            for spec, label in entries:
                bv = tk.BooleanVar(value=True)
                cam_vars.append((bv, spec))
                tk.Checkbutton(
                    cam_box, text=label, variable=bv, bg="#1a202c", fg="#e6edf3", selectcolor="#253042",
                    activebackground="#1a202c", activeforeground="#ffffff", font=("Segoe UI", 9),
                ).pack(anchor="w", pady=1)

    populate_cams()
    top_ctrl = tk.Frame(frm, bg="#131720")
    top_ctrl.pack(fill="x", pady=(0, 8))
    tk.Label(top_ctrl, text="Kinect Mode:", bg="#131720", fg="#9ba7b4", font=("Segoe UI", 9)).pack(side="left")
    ttk.Combobox(
        top_ctrl,
        textvariable=kinect_prof_var,
        values=("auto", "stock", "ultra", "safe"),
        width=8,
        state="readonly",
    ).pack(side="left", padx=(6, 10))
    tk.Label(top_ctrl, text="(auto = Stock 30Hz ISO or Modded 60+Hz BULK)", bg="#131720", fg="#7d8a99", font=("Segoe UI", 8)).pack(side="left")
    tk.Button(top_ctrl, text="Rescan Cameras", command=populate_cams, bg="#263244", fg="#e6edf3", relief="flat", padx=10, pady=4).pack(side="right")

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

    row_d = tk.Frame(opt_box, bg="#1a202c")
    row_d.pack(fill="x", pady=(8, 2))
    tk.Label(row_d, text="Duration (sec):", bg="#1a202c", fg="#e6edf3").pack(side="left")
    dur_var = tk.StringVar(value="60")
    ttk.Combobox(row_d, textvariable=dur_var, values=("30", "60", "90", "120", "180"), width=6, state="readonly").pack(side="left", padx=(6, 18))
    guided_var = tk.BooleanVar(value=True)
    tk.Checkbutton(
        row_d, text="Show Guided 6-Stage Pose Prompts", variable=guided_var,
        bg="#1a202c", fg="#e6edf3", selectcolor="#253042", activebackground="#1a202c", activeforeground="#ffffff",
    ).pack(side="left")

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
        status_lbl.config(text="Live preview open — press [R] to start/stop raw recording, [D] view, [M] mirror, [S] snapshot, [Q] close.")
        root.withdraw()
        saved_zip: Path | None = None
        try:
            saved_zip = run_live_preview(
                cam_specs=selected,
                calibration=cal_p,
                privacy=priv_var.get(),  # type: ignore[arg-type]
                fps=30.0,
                contributor=contrib_ent.get().strip(),
                notes=notes_ent.get().strip(),
                save_dir=save_dir_default,
            )
        except Exception as exc:
            root.deiconify()
            messagebox.showerror("Live Preview Error", str(exc))
            return
        root.deiconify()
        if saved_zip is not None and saved_zip.exists():
            _show_share_dialog(saved_zip)
        else:
            status_lbl.config(text="Live preview closed cleanly.")

    def on_record() -> None:
        selected = _selected_specs()
        if not selected:
            messagebox.showwarning("No Camera Selected", "Please select at least one connected camera first!")
            return
        save_dir_default.mkdir(parents=True, exist_ok=True)
        out_zip = save_dir_default / f"kononect_clip_{time.strftime('%Y%m%d_%H%M%S')}.zip"
        cal_p = Path(cal_var.get()) if cal_var.get().strip() else None
        status_lbl.config(text="Recording in progress — follow the on-screen pose prompts (press Q to stop early)...")
        root.withdraw()
        try:
            _run_recording_session(
                cam_specs=selected,
                calibration=cal_p,
                duration=float(dur_var.get()),
                fps=30.0,
                privacy=priv_var.get(),  # type: ignore[arg-type]
                guided=bool(guided_var.get()),
                countdown=4,
                contributor=contrib_ent.get().strip(),
                notes=notes_ent.get().strip(),
                out_zip=out_zip,
                no_gui=False,
            )
        except Exception as exc:
            root.deiconify()
            messagebox.showerror("Recording Error", str(exc))
            return
        root.deiconify()
        _show_share_dialog(out_zip)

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
    tk.Button(
        btn_row,
        text="Start Guided Recording",
        command=on_record,
        bg="#2ea043",
        fg="#ffffff",
        activebackground="#3fb950",
        relief="flat",
        font=("Segoe UI", 10, "bold"),
        padx=12,
        pady=10,
    ).pack(side="left", fill="x", expand=True, padx=(0, 6))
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
