"""Core geometry, modality, and calibration data structures for Multikonnect v3.0."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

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
        """Return normalized pinhole coordinates `(x_n, y_n)` on the `Z=1` camera plane."""
        if not np.any(self.dist_coeffs):
            return (float(u) - self.cx) / self.fx, (float(v) - self.cy) / self.fy
        pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
        und = cv2.undistortPoints(pt, self.k_matrix(), self.dist_coeffs)
        return float(und[0, 0, 0]), float(und[0, 0, 1])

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
        return cls(width=640, height=480, fx=594.2143, fy=591.0405, cx=339.3078, cy=242.7391)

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
        c_cv = -(self.R_world_to_cam.T @ self.t_world_to_cam)
        return self._flip_y(c_cv)

    def world_to_cam(self, pts_world: np.ndarray) -> np.ndarray:
        p_cv = self._flip_y(pts_world)
        if p_cv.ndim == 1:
            return self.R_world_to_cam @ p_cv + self.t_world_to_cam
        return (p_cv @ self.R_world_to_cam.T) + self.t_world_to_cam[None, :]

    def cam_to_world(self, pts_cam: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_cam, dtype=np.float64)
        if p.ndim == 1:
            p_cv = self.R_world_to_cam.T @ (p - self.t_world_to_cam)
        else:
            p_cv = (p - self.t_world_to_cam[None, :]) @ self.R_world_to_cam
        return self._flip_y(p_cv)

    def unproject_ray_world(self, u: float, v: float, intr: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
        """Return `(origin_world, unit_dir_world)` in Kononect World (Y up) for pixel `(u, v)`."""
        xn, yn = intr.undistort_point(u, v)
        d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
        d_cam /= float(np.linalg.norm(d_cam))
        d_cv = self.R_world_to_cam.T @ d_cam
        d_world = self._flip_y(d_cv)
        d_world /= float(np.linalg.norm(d_world))
        return self.camera_center_world(), d_world

    def project_world(self, pts_world: np.ndarray, intr: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
        """Project world 3D point(s) `(..., 3)` -> `(uv (..., 2), z_cam (...))`."""
        p_cam = self.world_to_cam(pts_world)
        single = p_cam.ndim == 1
        p2 = p_cam.reshape(-1, 3)
        z = p2[:, 2]
        if np.any(intr.dist_coeffs):
            rvec = np.zeros((3, 1), dtype=np.float64)
            tvec = np.zeros((3, 1), dtype=np.float64)
            img_pts, _ = cv2.projectPoints(p2.reshape(-1, 1, 3), rvec, tvec, intr.k_matrix(), intr.dist_coeffs)
            uv = img_pts.reshape(-1, 2)
        else:
            z_safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
            u = (p2[:, 0] / z_safe) * intr.fx + intr.cx
            v = (p2[:, 1] / z_safe) * intr.fy + intr.cy
            uv = np.stack([u, v], axis=-1)
        if single:
            return uv[0], float(z[0])
        return uv.reshape(*pts_world.shape[:-1], 2), z.reshape(pts_world.shape[:-1])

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


@dataclass
class RigCalibration:
    """Serializable multi-camera rig calibration file (`multikonnect_rig.json`)."""

    cameras: dict[str, RigCameraEntry] = field(default_factory=dict)
    reproj_rmse_px: float = 0.0
    scale_source: str = "metric_depth"
    schema: str = "kononect-multikonnect-rig-v3"

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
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
                    "intrinsics": entry.intrinsics.to_dict(),
                    "extrinsics": entry.extrinsics.to_dict(),
                }
                for cid, entry in self.cameras.items()
            },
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
            )
        return cls(
            cameras=cams,
            reproj_rmse_px=float(data.get("reproj_rmse_px", 0.0)),
            scale_source=str(data.get("scale_source", "unknown")),
            schema=str(data.get("schema", "kononect-multikonnect-rig-v3")),
        )
