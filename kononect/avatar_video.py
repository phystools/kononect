"""Avatar-only scene renderer and video recorder with custom backgrounds (`kononect.avatar_video`).

Records just the 3D avatar (no camera image, no point cloud, no wireframe) over a solid color, an image, a
looping video, or a transparent background.

Recording is decoupled from rendering: the live app only pushes timestamped poses, and a worker thread renders
the constant-frame-rate video from that history, interpolating between tracker updates. A PC that can't render
in real time therefore finishes a little after Stop instead of dropping frames.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

from .blend_avatar import (
    _LR_SWAP_20,
    SkinnedBlendAvatar,
    estimate_skeleton_height_m,
    render_display_avatar,
    to_display_joints,
)

_MIRROR_X = np.array([-1.0, 1.0, 1.0], dtype=np.float32)
_MAX_POSE_GAP_S = 0.50   # hold the last pose this long after tracking drops out, then show background only


# ----------------------------------------------------------------------------
# Backgrounds
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class AvatarBackground:
    """`kind` is "color", "image", "video" or "transparent"."""

    kind: str = "color"
    color_bgr: tuple[int, int, int] = (46, 32, 24)
    path: str = ""


def _cover_resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scale to fill `(w, h)` and center-crop, keeping the aspect ratio."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    nw, nh = max(w, int(round(iw * s))), max(h, int(round(ih * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return np.ascontiguousarray(r[y0 : y0 + h, x0 : x0 + w])


class AvatarBackgroundSource:
    """Decodes one `AvatarBackground` at a fixed output size. Not thread-safe: use one per consumer."""

    def __init__(self, bg: AvatarBackground, w: int, h: int) -> None:
        self.bg = bg
        self.size = (int(w), int(h))
        self._still: np.ndarray | None = None
        self._cap: Any = None
        self._fps = 30.0
        self._n = 0
        self._idx = -1
        self._frame: np.ndarray | None = None
        if bg.kind == "image":
            # imdecode instead of imread: OpenCV cannot open non-ASCII Windows paths
            img = cv2.imdecode(np.fromfile(bg.path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Could not read background image: {bg.path}")
            self._still = _cover_resize(img, *self.size)
        elif bg.kind == "video":
            self._cap = cv2.VideoCapture(bg.path)
            ok, fr = self._cap.read() if self._cap.isOpened() else (False, None)
            if not ok or fr is None:
                self._cap.release()
                raise ValueError(f"Could not read background video: {bg.path}")
            fps = float(self._cap.get(cv2.CAP_PROP_FPS))
            self._fps = fps if 1.0 <= fps <= 240.0 else 30.0
            self._n = max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            self._idx, self._frame = 0, _cover_resize(fr, *self.size)
        elif bg.kind == "color":
            self._still = np.empty((self.size[1], self.size[0], 3), dtype=np.uint8)
            self._still[:] = bg.color_bgr
        elif bg.kind != "transparent":
            raise ValueError(f"Unknown background kind: {bg.kind!r}")

    def frame_at(self, t: float) -> np.ndarray | None:
        """BGR frame for time `t` seconds (videos loop), or None when transparent. Do not modify the result."""
        if self._cap is None:
            return self._still
        want = int(max(0.0, t) * self._fps)
        if self._n > 0:
            want %= self._n
        if want < self._idx:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._idx = -1
        fr = None
        while self._idx < want:
            if not self._cap.grab():
                # Container over-reported its length: loop from the real end
                self._n = max(1, self._idx + 1)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, fr = self._cap.read()
                self._idx = 0
                if not ok:
                    fr = None
                break
            self._idx += 1
            if self._idx == want:
                ok, fr = self._cap.retrieve()
                if not ok:
                    fr = None
        if fr is not None:
            self._frame = _cover_resize(fr, *self.size)
        return self._frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ----------------------------------------------------------------------------
# Poses, stabilization and camera
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class AvatarPose:
    """One avatar pose in display space plus the orbit camera at that moment."""

    t: float
    joints: np.ndarray            # (20, 3) float32
    states: tuple[str, ...]
    native_handed: bool = False
    height_m: float = 1.70
    yaw_deg: float = 0.0
    pitch_deg: float = 4.0
    zoom: float = 1.0
    active: bool = True


class AvatarPoseStabilizer:
    """Turns tracker skeletons into `AvatarPose`s with a steady height and no single-frame facing flips."""

    def __init__(self, flip_confirm_s: float = 0.20, dropout_hold_s: float = 0.40) -> None:
        self._flip_confirm_s = float(flip_confirm_s)
        self._dropout_hold_s = float(dropout_hold_s)
        self.reset()

    def reset(self) -> None:
        self._height: float | None = None
        self._right: np.ndarray | None = None
        self._flip_t0: float | None = None
        self._last_active: AvatarPose | None = None

    def update(
        self,
        t: float,
        joints_3d: np.ndarray,
        states: tuple[str, ...] | list[str] | None,
        *,
        lr_swapped: bool = False,
        mirror: bool = False,
        floor_level: tuple[np.ndarray, np.ndarray] | None = None,
        yaw_deg: float = 0.0,
        pitch_deg: float = 4.0,
        zoom: float = 1.0,
        active: bool = True,
    ) -> AvatarPose:
        if not active:
            self._right = self._flip_t0 = None
            la = self._last_active
            if la is not None and 0.0 <= t - la.t <= self._dropout_hold_s:
                return replace(la, t=float(t), yaw_deg=float(yaw_deg), pitch_deg=float(pitch_deg), zoom=float(zoom))
        j3, st = to_display_joints(joints_3d, states, lr_swapped=lr_swapped, mirror=mirror, floor_level=floor_level)
        ok = np.array([s != "UNSEEN" for s in st], dtype=bool)
        if active and ok[[5, 6, 11, 12]].all():
            right = (j3[6] - j3[5]) + (j3[12] - j3[11])
            rn = float(np.linalg.norm(right))
            if rn > 0.10:
                right = right / rn
                # A person can't turn 180 degrees between two frames: that is the detector swapping sides.
                if self._right is not None and float(np.dot(right, self._right)) < -0.35:
                    if self._flip_t0 is None:
                        self._flip_t0 = t
                    if t - self._flip_t0 < self._flip_confirm_s:
                        j3 = j3[_LR_SWAP_20]
                        st = tuple(st[int(k)] for k in _LR_SWAP_20)
                        ok = ok[_LR_SWAP_20]
                        right = -right
                    else:
                        self._flip_t0 = None
                else:
                    self._flip_t0 = None
                self._right = right
        if active and ok[[11, 12, 13, 14, 15, 16, 17, 18]].all():
            h = estimate_skeleton_height_m(j3, ok)
            self._height = h if self._height is None else self._height + 0.03 * (h - self._height)
        pose = AvatarPose(
            t=float(t), joints=j3, states=st, native_handed=bool(mirror),
            height_m=self._height if self._height is not None else 1.70,
            yaw_deg=float(yaw_deg), pitch_deg=float(pitch_deg), zoom=float(zoom), active=bool(active),
        )
        if active:
            self._last_active = pose
        return pose


def interpolate_pose(a: AvatarPose, b: AvatarPose, t: float) -> AvatarPose:
    """Linear blend between two poses; joints missing on either side come from the nearer pose."""
    span = b.t - a.t
    w = 0.0 if span <= 1e-6 else min(1.0, max(0.0, (t - a.t) / span))
    near = a if w < 0.5 else b
    if a.native_handed != b.native_handed or not (a.active and b.active):
        return replace(near, t=t)
    j = near.joints.copy()
    both = np.array([sa != "UNSEEN" and sb != "UNSEEN" for sa, sb in zip(a.states, b.states)], dtype=bool)
    j[both] = (1.0 - w) * a.joints[both] + w * b.joints[both]
    dyaw = (b.yaw_deg - a.yaw_deg + 180.0) % 360.0 - 180.0
    return AvatarPose(
        t=t, joints=j, states=near.states, native_handed=near.native_handed,
        height_m=(1.0 - w) * a.height_m + w * b.height_m,
        yaw_deg=a.yaw_deg + w * dyaw,
        pitch_deg=(1.0 - w) * a.pitch_deg + w * b.pitch_deg,
        zoom=(1.0 - w) * a.zoom + w * b.zoom,
    )


class AvatarSceneRenderer:
    """Renders avatar + background at one size. Keeps the camera's smoothed follow target between frames."""

    def __init__(self, avatar: SkinnedBlendAvatar, w: int, h: int, *, supersample: int = 1, follow: bool = True) -> None:
        self.avatar = avatar
        self.w, self.h = int(w), int(h)
        self.ss = max(1, int(supersample))
        self.follow = bool(follow)
        self._target: np.ndarray | None = None
        self._last_t = 0.0
        self._layer = np.zeros((self.h * self.ss, self.w * self.ss, 4), dtype=np.uint8)

    def _camera(self, pose: AvatarPose) -> tuple[np.ndarray, np.ndarray, float]:
        j = pose.joints
        ok = [s != "UNSEEN" for s in pose.states]
        want = self._target if self._target is not None else np.array([0.0, 0.05, 2.0], dtype=np.float32)
        if ok[18]:
            feet = [float(j[a, 1]) for a in (15, 16) if ok[a]]
            y_mid = (min(feet) + 0.47 * pose.height_m) if feet else float(j[18, 1])
            want = np.array([j[18, 0], y_mid, j[18, 2]], dtype=np.float32)
        dt = pose.t - self._last_t
        if self._target is None or dt < 0.0 or dt > 2.0:
            self._target = want
        elif self.follow:
            k_xz, k_y = 1.0 - math.exp(-dt / 0.45), 1.0 - math.exp(-dt / 1.5)
            self._target = self._target + (want - self._target) * np.array([k_xz, k_y, k_xz], dtype=np.float32)
        self._last_t = pose.t

        f_px = 1.40 * self.h * self.ss
        f_norm_h = 1.40
        f_norm_w = 1.40 * self.h / max(self.w, 1)
        # Fit the full body with headroom, and arm span horizontally for portrait videos
        dist = max(1.32 * pose.height_m * f_norm_h, 0.95 * pose.height_m * f_norm_w)
        dist = float(np.clip(dist / max(pose.zoom, 0.2), 0.6, 14.0))
        yr = math.radians(pose.yaw_deg)
        pr = math.radians(float(np.clip(pose.pitch_deg, -80.0, 80.0)))
        cam_pos = self._target + np.array(
            [dist * math.cos(pr) * math.sin(yr), dist * math.sin(pr), -dist * math.cos(pr) * math.cos(yr)], dtype=np.float32
        )
        fwd = self._target - cam_pos
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
        right = np.array([fwd[2], 0.0, -fwd[0]], dtype=np.float32)
        right /= max(float(np.linalg.norm(right)), 1e-6)
        up = np.cross(fwd, right)
        return cam_pos, np.stack([right, up, fwd], axis=0).astype(np.float32), f_px

    def render(self, pose: AvatarPose | None, bg_bgr: np.ndarray | None, dst: np.ndarray | None = None) -> np.ndarray:
        """`(h, w, 3)` BGR over `bg_bgr`, or `(h, w, 4)` straight-alpha BGRA when `bg_bgr` is None."""
        layer = self._layer
        layer.fill(0)
        drawn = 0
        if pose is not None and pose.active:
            cam_pos, r_cam, f_px = self._camera(pose)
            drawn = render_display_avatar(
                layer, self.avatar, pose.joints, pose.states, native_handed=pose.native_handed,
                cam_pos=cam_pos, r_cam=r_cam, f_px=f_px,
                cx_o=layer.shape[1] * 0.5, cy_o=layer.shape[0] * 0.5, height_m=pose.height_m,
            )
        # Undrawn pixels are black with alpha 0, so averaging yields premultiplied color with antialiased alpha
        small = cv2.resize(layer, (self.w, self.h), interpolation=cv2.INTER_AREA) if self.ss > 1 else layer
        if bg_bgr is None:
            out4 = small.copy()
            if self.ss > 1:
                edge = (small[:, :, 3] > 0) & (small[:, :, 3] < 255)
                a = small[edge, 3:4].astype(np.float32)
                out4[edge, :3] = np.clip(small[edge, :3].astype(np.float32) * 255.0 / a, 0, 255).astype(np.uint8)
            return out4
        if dst is None or dst.shape != (self.h, self.w, 3):
            dst = np.empty((self.h, self.w, 3), dtype=np.uint8)
        np.copyto(dst, bg_bgr)
        if drawn:
            ys = np.nonzero(small[:, :, 3].any(axis=1))[0]
            if ys.size:
                y0, y1 = int(ys[0]), int(ys[-1]) + 1
                fg, roi = small[y0:y1], dst[y0:y1]
                inv = cv2.cvtColor(255 - fg[:, :, 3], cv2.COLOR_GRAY2BGR)
                cv2.add(cv2.multiply(roi, inv, scale=1.0 / 255.0), cv2.cvtColor(fg, cv2.COLOR_BGRA2BGR), dst=roi)
        return dst


class AvatarPreview:
    """The loaded avatar plus cached live-preview state, shared by Studio's panes. Thread-safe."""

    def __init__(self, avatar: SkinnedBlendAvatar) -> None:
        self.avatar = avatar
        self._lock = threading.Lock()
        self._scene: AvatarSceneRenderer | None = None
        self._bg: AvatarBackgroundSource | None = None
        self._bg_err: tuple[AvatarBackground, tuple[int, int]] | None = None

    def draw_in_cloud(
        self, canvas_bgra: np.ndarray, pose: AvatarPose, *, cam_pos: np.ndarray, r_cam: np.ndarray,
        f_px: float, cx_o: float, cy_o: float,
    ) -> int:
        """Draw onto a 3D pane that already has its own camera."""
        return render_display_avatar(
            canvas_bgra, self.avatar, pose.joints, pose.states, native_handed=pose.native_handed,
            cam_pos=cam_pos, r_cam=r_cam, f_px=f_px, cx_o=cx_o, cy_o=cy_o, height_m=pose.height_m,
        )

    def render_scene_into(
        self, dst: np.ndarray, pose: AvatarPose | None, background: AvatarBackground, *,
        out_size: tuple[int, int] = (1920, 1080), t: float = 0.0,
    ) -> tuple[int, int, int, int]:
        """Letterboxed preview with the same framing as a recording of `out_size`. Returns the picture rect."""
        ph, pw = dst.shape[:2]
        s = min(pw / out_size[0], ph / out_size[1])
        w, h = max(16, int(out_size[0] * s)), max(16, int(out_size[1] * s))
        x0, y0 = (pw - w) // 2, (ph - h) // 2
        with self._lock:
            if self._scene is None or (self._scene.w, self._scene.h) != (w, h):
                self._scene = AvatarSceneRenderer(self.avatar, w, h)
            if self._bg is None or self._bg.bg != background or self._bg.size != (w, h):
                if self._bg is not None:
                    self._bg.close()
                    self._bg = None
                if self._bg_err != (background, (w, h)):
                    try:
                        self._bg = AvatarBackgroundSource(background, w, h)
                        self._bg_err = None
                    except (ValueError, OSError):
                        self._bg_err = (background, (w, h))
            bg = self._bg.frame_at(t) if self._bg is not None else None
            if bg is None:
                bg = _checkerboard(w, h)
            dst.fill(12)
            dst[y0 : y0 + h, x0 : x0 + w] = self._scene.render(pose, bg)
        return x0, y0, w, h

    def close(self) -> None:
        with self._lock:
            if self._bg is not None:
                self._bg.close()
                self._bg = None


@lru_cache(maxsize=2)
def _checkerboard(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w] // 14
    return np.repeat(np.where((xx + yy) % 2 == 0, 92, 128).astype(np.uint8)[:, :, None], 3, axis=2)


# ----------------------------------------------------------------------------
# Encoders
# ----------------------------------------------------------------------------

class _Cv2Mp4Writer:
    def __init__(self, path: Path, w: int, h: int, fps: float) -> None:
        self.path = path
        tries = [(cv2.CAP_FFMPEG, "mp4v", "MPEG-4")]
        if sys.platform == "win32":
            # Media Foundation gives H.264, which browsers and chat apps can play inline
            tries.insert(0, (cv2.CAP_MSMF, "H264", "H.264"))
        self._w: Any = None
        for backend, cc, label in tries:
            wr = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*cc), float(fps), (w, h))
            if wr.isOpened():
                self._w, self.codec = wr, label
                break
            wr.release()
        if self._w is None:
            raise RuntimeError(f"No video encoder could open {path.name}")

    def write(self, frame: np.ndarray) -> None:
        self._w.write(frame)

    def close(self) -> None:
        self._w.release()


class _FfmpegWriter:
    """Pipes raw frames to an `ffmpeg` found on PATH."""

    def __init__(self, ffmpeg: str, path: Path, w: int, h: int, fps: float, *, alpha: bool) -> None:
        self.path = path
        if alpha:
            self.codec = "ProRes 4444 + alpha"
            enc = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
        else:
            self.codec = "H.264"
            enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        # Tag as BT.709 so players don't shift the avatar's colors
        enc += ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
        self._p = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra" if alpha else "bgr24",
             "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-", *enc, str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def write(self, frame: np.ndarray) -> None:
        assert self._p.stdin is not None
        self._p.stdin.write(np.ascontiguousarray(frame).data)

    def close(self) -> None:
        assert self._p.stdin is not None
        try:
            self._p.stdin.close()
        except OSError:
            pass   # ffmpeg already exited; its return code below says why
        if self._p.wait(timeout=180) != 0:
            raise RuntimeError("ffmpeg failed to write the video")


@lru_cache(maxsize=2)
def _ffmpeg_with(encoder: str) -> str | None:
    """Path of an `ffmpeg` on PATH that has `encoder`, else None."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    try:
        r = subprocess.run(
            [exe, "-hide_banner", "-encoders"], capture_output=True, text=True, errors="replace", timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return exe if f" {encoder} " in r.stdout else None


class _PngSequenceWriter:
    codec = "PNG sequence + alpha"

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=False)
        self.path = folder
        self._i = 0

    def write(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError("PNG encoding failed")
        buf.tofile(str(self.path / f"frame_{self._i:06d}.png"))
        self._i += 1

    def close(self) -> None:
        pass


def _open_writer(stem: Path, w: int, h: int, fps: float, *, alpha: bool) -> Any:
    ff = _ffmpeg_with("prores_ks" if alpha else "libx264")
    if ff is not None:
        return _FfmpegWriter(ff, stem.with_suffix(".mov" if alpha else ".mp4"), w, h, fps, alpha=alpha)
    return _PngSequenceWriter(stem) if alpha else _Cv2Mp4Writer(stem.with_suffix(".mp4"), w, h, fps)


# ----------------------------------------------------------------------------
# Recorder
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class AvatarRecordingResult:
    path: Path
    frames: int
    duration_s: float
    codec: str
    error: str = ""


class AvatarVideoRecorder:
    """Constant-frame-rate avatar video. Call `push_pose()` live, then `request_stop()`; poll `result`."""

    def __init__(
        self,
        avatar: SkinnedBlendAvatar,
        out_stem: Path,
        *,
        background: AvatarBackground,
        width: int = 1920,
        height: int = 1080,
        fps: float = 30.0,
        supersample: int = 2,
        follow: bool = True,
        t0: float | None = None,
    ) -> None:
        self.w, self.h = int(width) // 2 * 2, int(height) // 2 * 2
        self.fps = float(fps)
        alpha = background.kind == "transparent"
        out_stem = Path(out_stem)
        out_stem.parent.mkdir(parents=True, exist_ok=True)
        # Fail here, on the caller's thread, for unreadable backgrounds
        self._bg = AvatarBackgroundSource(background, self.w, self.h)
        self._alpha = alpha
        self._stem = out_stem
        self._scene = AvatarSceneRenderer(avatar, self.w, self.h, supersample=supersample, follow=follow)
        self.t0 = time.perf_counter() if t0 is None else float(t0)
        self._cond = threading.Condition()
        self._poses: list[AvatarPose] = []
        self._stop_t: float | None = None
        self._abort = False
        self.frames_written = 0
        self.result: AvatarRecordingResult | None = None
        self._thread = threading.Thread(target=self._run, name="AvatarVideoRecorder", daemon=True)
        self._thread.start()

    def push_pose(self, pose: AvatarPose) -> None:
        with self._cond:
            if self._stop_t is None and (not self._poses or pose.t > self._poses[-1].t):
                self._poses.append(pose)
                self._cond.notify()

    def request_stop(self, t: float | None = None) -> None:
        """End the recording at time `t`; frames up to there are still rendered in the background."""
        with self._cond:
            if self._stop_t is None:
                self._stop_t = time.perf_counter() if t is None else float(t)
            self._cond.notify()

    @property
    def total_frames(self) -> int | None:
        st = self._stop_t
        return None if st is None else max(1, int(round((st - self.t0) * self.fps)))

    def wait(self, timeout: float | None = None) -> AvatarRecordingResult | None:
        self._thread.join(timeout)
        return self.result

    def abort(self) -> None:
        """Stop rendering right away, keeping a playable file with the frames done so far."""
        with self._cond:
            self._abort = True
            self._cond.notify()

    def _next_pose(self, i: int) -> tuple[bool, AvatarPose | None]:
        """Block until frame `i`'s pose is final. Returns `(False, None)` at the end of the recording."""
        t = self.t0 + i / self.fps
        with self._cond:
            while True:
                n_tot = self.total_frames
                if self._abort or (n_tot is not None and i >= n_tot):
                    return False, None
                ps = self._poses
                k = bisect_right(ps, t, key=lambda p: p.t)
                if k < len(ps) or self._stop_t is not None:
                    break
                # No later pose yet: once it is overdue, hold the last one so the file never stalls
                late = time.perf_counter() - (t + 0.30)
                if late >= 0.0:
                    break
                self._cond.wait(timeout=min(0.25, -late + 0.005))
            a = ps[k - 1] if k > 0 else None
            b = ps[k] if k < len(ps) else None
            if k > 64:
                del ps[: k - 1]
        if a is None:
            # The first pose lands just after Record is pressed: start on it instead of on an empty frame
            return True, (replace(b, t=t) if b is not None and b.t - t <= _MAX_POSE_GAP_S else None)
        if b is not None and b.t - a.t <= _MAX_POSE_GAP_S:
            return True, interpolate_pose(a, b, t)
        return True, (replace(a, t=t) if t - a.t <= _MAX_POSE_GAP_S else None)

    def _run(self) -> None:
        writer: Any = None
        err = ""
        try:
            writer = _open_writer(self._stem, self.w, self.h, self.fps, alpha=self._alpha)
            buf = None
            i = 0
            while True:
                more, pose = self._next_pose(i)
                if not more:
                    break
                buf = self._scene.render(pose, self._bg.frame_at(i / self.fps), dst=buf if not self._alpha else None)
                writer.write(buf)
                i += 1
                self.frames_written = i
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        finally:
            if writer is not None:
                try:
                    writer.close()
                except Exception as exc:
                    err = err or f"{type(exc).__name__}: {exc}"
            self._bg.close()
            self.result = AvatarRecordingResult(
                path=writer.path if writer is not None else self._stem,
                frames=self.frames_written,
                duration_s=self.frames_written / self.fps,
                codec=writer.codec if writer is not None else "",
                error=err,
            )


__all__ = [
    "AvatarBackground",
    "AvatarBackgroundSource",
    "AvatarPose",
    "AvatarPoseStabilizer",
    "AvatarPreview",
    "AvatarRecordingResult",
    "AvatarSceneRenderer",
    "AvatarVideoRecorder",
    "interpolate_pose",
]
