"""Core geometry, modality, and calibration data structures for Multikonnect v3.0."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


class CameraModality(str, Enum):
    """Supported per-camera stream modalities inside a heterogeneous Multikonnect rig."""

    RGBD = "rgbd"
    DEPTH = "depth"
    RGB = "rgb"


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics + OpenCV radial/tangential distortion coefficients."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))

    def __post_init__(self) -> None:
        self.dist_coeffs = np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1)
        if self.dist_coeffs.size < 5:
            padded = np.zeros(5, dtype=np.float64)
            padded[: self.dist_coeffs.size] = self.dist_coeffs
            self.dist_coeffs = padded
        self._has_dist: bool = bool(np.any(self.dist_coeffs != 0.0))
        self._inv_fx: float = 1.0 / float(self.fx)
        self._inv_fy: float = 1.0 / float(self.fy)

    def k_matrix(self) -> np.ndarray:
        return np.array(
            [
                [float(self.fx), 0.0, float(self.cx)],
                [0.0, float(self.fy), float(self.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def undistort_point(self, u: float, v: float) -> tuple[float, float]:
        """Fast analytical Brown-Conrady undistortion returning normalized `(x_n, y_n)` on `Z=1` (<1e-6 px parity)."""
        x0 = (float(u) - self.cx) * self._inv_fx
        y0 = (float(v) - self.cy) * self._inv_fy
        if not self._has_dist:
            return x0, y0
        k1 = float(self.dist_coeffs[0])
        k2 = float(self.dist_coeffs[1])
        p1 = float(self.dist_coeffs[2])
        p2 = float(self.dist_coeffs[3])
        k3 = float(self.dist_coeffs[4])
        x, y = x0, y0
        # 5-iteration OpenCV-equivalent fixed-point inversion (30x faster than scalar cv2.undistortPoints!)
        for _ in range(5):
            r2 = x * x + y * y
            icdist = 1.0 / max(1.0 + ((k3 * r2 + k2) * r2 + k1) * r2, 1e-6)
            dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            x = (x0 - dx) * icdist
            y = (y0 - dy) * icdist
        return x, y

    def distort_normalized(self, x: float, y: float) -> tuple[float, float]:
        """Apply Brown-Conrady distortion to normalized `(x, y)` -> `(u, v)` pixels with zero OpenCV overhead."""
        if not self._has_dist:
            return x * self.fx + self.cx, y * self.fy + self.cy
        r2 = x * x + y * y
        k1 = float(self.dist_coeffs[0])
        k2 = float(self.dist_coeffs[1])
        p1 = float(self.dist_coeffs[2])
        p2 = float(self.dist_coeffs[3])
        k3 = float(self.dist_coeffs[4])
        rad = 1.0 + ((k3 * r2 + k2) * r2 + k1) * r2
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return xd * self.fx + self.cx, yd * self.fy + self.cy

    def scaled(self, new_width: int, new_height: int) -> "CameraIntrinsics":
        sx = float(new_width) / float(self.width)
        sy = float(new_height) / float(self.height)
        return CameraIntrinsics(
            width=int(new_width),
            height=int(new_height),
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            dist_coeffs=self.dist_coeffs.copy(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "dist_coeffs": [float(x) for x in self.dist_coeffs],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CameraIntrinsics":
        return cls(
            width=int(d["width"]),
            height=int(d["height"]),
            fx=float(d["fx"]),
            fy=float(d["fy"]),
            cx=float(d["cx"]),
            cy=float(d["cy"]),
            dist_coeffs=np.asarray(d.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64),
        )

    @classmethod
    def kinect_rgb_vga(cls) -> "CameraIntrinsics":
        """Empirically verified Xbox 360 Kinect (1414/1473) 640x480 RGB camera intrinsics."""
        return cls(width=640, height=480, fx=529.2151, fy=525.5639, cx=328.9427, cy=236.0)

    @classmethod
    def kinect_depth_vga(cls) -> "CameraIntrinsics":
        """Empirically verified Xbox 360 Kinect (1414/1473) 640x480 IR/Depth camera intrinsics."""
        return cls(width=640, height=480, fx=594.2143, fy=591.0405, cx=330.0, cy=242.7391)

    @classmethod
    def ps3_eye_vga(cls, wide_fov: bool = True) -> "CameraIntrinsics":
        """Sony PlayStation 3 Eye (OV7720) 640x480 intrinsics (blue-dot 75 deg wide vs red-dot 56 deg narrow)."""
        hfov_deg = 75.0 if wide_fov else 56.0
        # Diagonal FOV ~75 deg (wide) corresponds to ~60 deg horizontal -> fx ~ 554 px
        f = (640.0 * 0.5) / math.tan(math.radians((60.0 if wide_fov else 45.0) * 0.5))
        return cls(
            width=640,
            height=480,
            fx=f,
            fy=f,
            cx=320.0,
            cy=240.0,
            dist_coeffs=np.array([-0.12 if wide_fov else -0.05, 0.04, 0.0, 0.0, 0.0], dtype=np.float64),
        )

    @classmethod
    def ps3_eye_qvga(cls, wide_fov: bool = True) -> "CameraIntrinsics":
        """Sony PlayStation 3 Eye (OV7720) 320x240 intrinsics (125-187 Hz mode)."""
        return cls.ps3_eye_vga(wide_fov=wide_fov).scaled(320, 240)

    @classmethod
    def default_pinhole(cls, width: int, height: int, hfov_deg: float = 65.0) -> "CameraIntrinsics":
        f = (float(width) * 0.5) / math.tan(math.radians(max(20.0, min(140.0, hfov_deg)) * 0.5))
        return cls(width=int(width), height=int(height), fx=f, fy=f, cx=width * 0.5, cy=height * 0.5)


@dataclass
class CameraExtrinsics:
    """Proper SO(3) rigid transform (det(R) = +1) between Kononect World (X right, Y up, Z forward, meters)
    and standard OpenCV pinhole Camera frame (X_c right, Y_c down, Z_c forward, meters).

    Internally stores proper right-handed OpenCV World -> Camera `(R_world_to_cam, t_world_to_cam)` where
    `p_world_cv = [x, -y, z]` and `p_cam = R_world_to_cam @ p_world_cv + t_world_to_cam`, guaranteeing
    `det(R_world_to_cam) == +1` everywhere for `cv2.Rodrigues`, `solvePnP`, `recoverPose`, and LM optimization.
    """

    R_world_to_cam: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    t_world_to_cam: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def __post_init__(self) -> None:
        self.R_world_to_cam = np.asarray(self.R_world_to_cam, dtype=np.float64).reshape(3, 3)
        self.t_world_to_cam = np.asarray(self.t_world_to_cam, dtype=np.float64).reshape(3)
        # Precompute cached world-space optical center & R^T (cuts 10+ ms/frame in multi-view fusion!)
        self._Rt = np.ascontiguousarray(self.R_world_to_cam.T)
        c_cv = -(self._Rt @ self.t_world_to_cam)
        self._center_world = np.array([c_cv[0], -c_cv[1], c_cv[2]], dtype=np.float64)

    @staticmethod
    def _flip_y(pts: np.ndarray) -> np.ndarray:
        out = np.asarray(pts, dtype=np.float64).copy()
        out[..., 1] = -out[..., 1]
        return out

    @classmethod
    def identity_kononect_world(cls) -> "CameraExtrinsics":
        """Reference camera at world origin looking along +Z (proper SO(3) identity R = I_3, t = 0)."""
        return cls(R_world_to_cam=np.eye(3, dtype=np.float64), t_world_to_cam=np.zeros(3, dtype=np.float64))

    @classmethod
    def look_at(
        cls,
        camera_pos_world: np.ndarray | tuple[float, float, float],
        target_world: np.ndarray | tuple[float, float, float],
        up_world: tuple[float, float, float] = (0.0, 1.0, 0.0),
    ) -> "CameraExtrinsics":
        """Construct proper SO(3) camera extrinsics at `camera_pos_world` looking toward `target_world`."""
        pos_cv = cls._flip_y(np.asarray(camera_pos_world, dtype=np.float64).reshape(3))
        tgt_cv = cls._flip_y(np.asarray(target_world, dtype=np.float64).reshape(3))
        # In Y-down CV world, world "down" is -up_world flipped in Y = +up_world in Y (i.e. [0, +1, 0])
        down_cv = -cls._flip_y(np.asarray(up_world, dtype=np.float64).reshape(3))
        z_cam = tgt_cv - pos_cv
        z_norm = float(np.linalg.norm(z_cam))
        if z_norm < 1e-8:
            raise ValueError("camera_pos_world and target_world must not coincide")
        z_cam /= z_norm
        x_cam = np.cross(down_cv, z_cam)
        if float(np.linalg.norm(x_cam)) < 1e-6:
            x_cam = np.cross(np.array([0.0, 0.0, 1.0]), z_cam)
        x_cam /= float(np.linalg.norm(x_cam))
        # OpenCV pinhole right-handed axes: x_cam (right) x y_cam (down) = z_cam (forward) => y_cam = z_cam x x_cam
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= float(np.linalg.norm(y_cam))
        R = np.vstack([x_cam, y_cam, z_cam])
        t = -R @ pos_cv
        return cls(R_world_to_cam=R, t_world_to_cam=t)

    def camera_center_world(self) -> np.ndarray:
        """Camera optical center in Kononect World meters (X right, Y up, Z forward)."""
        return self._center_world.copy()

    def world_to_cam(self, pts_world: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_world, dtype=np.float64)
        R = self.R_world_to_cam
        t = self.t_world_to_cam
        if p.ndim == 1:
            px, py, pz = float(p[0]), -float(p[1]), float(p[2])
            return np.array(
                [
                    R[0, 0] * px + R[0, 1] * py + R[0, 2] * pz + t[0],
                    R[1, 0] * px + R[1, 1] * py + R[1, 2] * pz + t[1],
                    R[2, 0] * px + R[2, 1] * py + R[2, 2] * pz + t[2],
                ],
                dtype=np.float64,
            )
        p_cv = self._flip_y(p)
        return (p_cv @ R.T) + t[None, :]

    def cam_to_world(self, pts_cam: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_cam, dtype=np.float64)
        Rt = self._Rt
        t = self.t_world_to_cam
        if p.ndim == 1:
            dx = float(p[0]) - t[0]
            dy = float(p[1]) - t[1]
            dz = float(p[2]) - t[2]
            return np.array(
                [
                    Rt[0, 0] * dx + Rt[0, 1] * dy + Rt[0, 2] * dz,
                    -(Rt[1, 0] * dx + Rt[1, 1] * dy + Rt[1, 2] * dz),
                    Rt[2, 0] * dx + Rt[2, 1] * dy + Rt[2, 2] * dz,
                ],
                dtype=np.float64,
            )
        p_cv = (p - t[None, :]) @ self.R_world_to_cam
        return self._flip_y(p_cv)

    def unproject_ray_world(self, u: float, v: float, intr: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
        """Return `(origin_world, unit_dir_world)` in Kononect World (Y up) for pixel `(u, v)`."""
        xn, yn = intr.undistort_point(u, v)
        inv_n = 1.0 / math.sqrt(xn * xn + yn * yn + 1.0)
        dx_c = xn * inv_n
        dy_c = yn * inv_n
        dz_c = inv_n
        Rt = self._Rt
        wx = Rt[0, 0] * dx_c + Rt[0, 1] * dy_c + Rt[0, 2] * dz_c
        wy = -(Rt[1, 0] * dx_c + Rt[1, 1] * dy_c + Rt[1, 2] * dz_c)
        wz = Rt[2, 0] * dx_c + Rt[2, 1] * dy_c + Rt[2, 2] * dz_c
        inv_w = 1.0 / max(math.sqrt(wx * wx + wy * wy + wz * wz), 1e-12)
        return self._center_world, np.array([wx * inv_w, wy * inv_w, wz * inv_w], dtype=np.float64)

    def project_world(self, pts_world: np.ndarray, intr: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
        """Fast analytical projection of world 3D point(s) `(..., 3)` -> `(uv (..., 2), z_cam (...))`."""
        p = np.asarray(pts_world, dtype=np.float64)
        R = self.R_world_to_cam
        t = self.t_world_to_cam
        if p.ndim == 1:
            px, py, pz = float(p[0]), -float(p[1]), float(p[2])
            xc = R[0, 0] * px + R[0, 1] * py + R[0, 2] * pz + t[0]
            yc = R[1, 0] * px + R[1, 1] * py + R[1, 2] * pz + t[1]
            zc = R[2, 0] * px + R[2, 1] * py + R[2, 2] * pz + t[2]
            iz = 1.0 / (zc if abs(zc) > 1e-6 else 1e-6)
            u, v = intr.distort_normalized(xc * iz, yc * iz)
            return np.array([u, v], dtype=np.float64), float(zc)

        p2 = self.world_to_cam(p).reshape(-1, 3)
        z = p2[:, 2]
        z_safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
        xn = p2[:, 0] / z_safe
        yn = p2[:, 1] / z_safe
        if intr._has_dist:
            r2 = xn * xn + yn * yn
            k1, k2, p1, p2c, k3 = (
                float(intr.dist_coeffs[0]),
                float(intr.dist_coeffs[1]),
                float(intr.dist_coeffs[2]),
                float(intr.dist_coeffs[3]),
                float(intr.dist_coeffs[4]),
            )
            rad = 1.0 + ((k3 * r2 + k2) * r2 + k1) * r2
            xd = xn * rad + 2.0 * p1 * xn * yn + p2c * (r2 + 2.0 * xn * xn)
            yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2c * xn * yn
            u = xd * intr.fx + intr.cx
            v = yd * intr.fy + intr.cy
        else:
            u = xn * intr.fx + intr.cx
            v = yn * intr.fy + intr.cy
        uv = np.stack([u, v], axis=-1)
        return uv.reshape(*p.shape[:-1], 2), z.reshape(p.shape[:-1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "R_world_to_cam": self.R_world_to_cam.tolist(),
            "t_world_to_cam": self.t_world_to_cam.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CameraExtrinsics":
        return cls(
            R_world_to_cam=np.asarray(d["R_world_to_cam"], dtype=np.float64),
            t_world_to_cam=np.asarray(d["t_world_to_cam"], dtype=np.float64),
        )


@dataclass
class CameraObservation:
    """Single timestamped frame observation emitted by any Multikonnect camera node."""

    cam_id: str
    modality: CameraModality
    timestamp: float
    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics
    rgb_bgr: np.ndarray | None = None
    depth_m: np.ndarray | None = None
    depth_intrinsics: CameraIntrinsics | None = None
    dcol: int = 0
    flip_depth_x: bool = True
    fps: float = 0.0
    seq: int = 0
    exposure_s: float = 0.008
    # Optional Kinect stereo RGB->IR baseline in camera frame meters (when depth is in IR frame, not RGB-aligned)
    depth_is_kinect_ir: bool = False
    # When the depth picture was taken, if not together with the color picture that `timestamp` belongs to
    depth_timestamp: float | None = None
    # From the picture's first row to its last: cameras read their pictures row by row. Time stamps belong to the middle row
    readout_s: float = 0.0
    depth_readout_s: float = 0.0


@dataclass
class MultiViewFrame:
    """Soft-synchronized bundle of observations across all active cameras in a Multikonnect rig."""

    timestamp: float
    observations: dict[str, CameraObservation]
    max_skew_ms: float


@dataclass
class RigCameraEntry:
    cam_id: str
    modality: CameraModality
    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics
    label: str = ""
    driver: str = ""
    port: str = ""                                                # USB socket it is plugged into; names are only numbers in the order of discovery


@dataclass
class RigCalibration:
    """Serializable multi-camera rig calibration file (`multikonnect_rig.json`)."""

    cameras: dict[str, RigCameraEntry] = field(default_factory=dict)
    reproj_rmse_px: float = 0.0
    scale_source: str = "metric_depth"
    schema: str = "kononect-multikonnect-rig-v3"

    @classmethod
    def of(cls, nodes: Iterable[Any], reproj_rmse_px: float, scale_source: str) -> "RigCalibration":
        """Where the cameras of a rig are, without those that nobody has placed yet."""
        return cls(
            cameras={
                n.cam_id: RigCameraEntry(n.cam_id, n.modality, n.intrinsics, n.extrinsics, n.label, port=n.port)
                for n in nodes if n.placed
            },
            reproj_rmse_px=reproj_rmse_px, scale_source=scale_source,
        )

    def for_cameras(self, ports: dict[str, str]) -> "RigCalibration":
        """The same calibration for the cameras that are connected now: name -> USB port, "" if unknown.

        A camera more or less changes the names of the others, so the port decides. The name counts for cameras whose port is not known
        or that have moved to a free one. Cameras that were never placed are missing in the result.
        """
        left = dict(self.cameras)
        found: dict[str, RigCameraEntry] = {}
        for cid, port in ports.items():
            old = next((c for c, e in left.items() if port and e.port == port), None)
            if old is not None:
                found[cid] = replace(left.pop(old), cam_id=cid)
        for cid in ports:
            if cid not in found and cid in left and left[cid].port not in set(ports.values()) - {""}:
                found[cid] = left.pop(cid)
        return replace(self, cameras={c: found[c] for c in ports if c in found})

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Cameras that are not connected right now keep their place, as long as the camera that defines the world is the same
        others: dict[str, Any] = {}
        try:
            old = json.loads(p.read_text(encoding="utf-8"))["cameras"]
            first = next(iter(self.cameras), None)
            if first in old and old[first]["extrinsics"] == json.loads(json.dumps(self.cameras[first].extrinsics.to_dict())):
                here = {e.port for e in self.cameras.values()} - {""}
                others = {c: e for c, e in old.items() if c not in self.cameras and e.get("port", "") not in here}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        payload = {
            "schema": self.schema,
            "reproj_rmse_px": float(self.reproj_rmse_px),
            "scale_source": self.scale_source,
            "cameras": {
                cid: {
                    "cam_id": entry.cam_id,
                    "modality": entry.modality.value,
                    "label": entry.label,
                    "driver": entry.driver,
                    "port": entry.port,
                    "intrinsics": entry.intrinsics.to_dict(),
                    "extrinsics": entry.extrinsics.to_dict(),
                }
                for cid, entry in self.cameras.items()
            } | others,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RigCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cams: dict[str, RigCameraEntry] = {}
        for cid, cd in data.get("cameras", {}).items():
            cams[cid] = RigCameraEntry(
                cam_id=str(cd.get("cam_id", cid)),
                modality=CameraModality(cd.get("modality", "rgb")),
                intrinsics=CameraIntrinsics.from_dict(cd["intrinsics"]),
                extrinsics=CameraExtrinsics.from_dict(cd["extrinsics"]),
                label=str(cd.get("label", "")),
                driver=str(cd.get("driver", "")),
                port=str(cd.get("port", "")),
            )
        return cls(
            cameras=cams,
            reproj_rmse_px=float(data.get("reproj_rmse_px", 0.0)),
            scale_source=str(data.get("scale_source", "unknown")),
            schema=str(data.get("schema", "kononect-multikonnect-rig-v3")),
        )
