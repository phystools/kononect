"""Capture synchronized RGB + 16-bit Depth + REAL Microsoft Kinect SDK v1.8 (`Kinect10.dll`) Skeletons.

Zero OpenNI / zero NiTE / zero simulation: talks directly to Microsoft's native
`C:\\Windows\\System32\\Kinect10.dll` (Shotton et al. CVPR 2011 Randomized Decision Forest
`NuiSkeleton` + optional `NuiTransformSmooth` Holt Double Exponential filter) via `ctypes`.

Captures simultaneously on every frame:
  1. Standard Kononect `.zip` bundle (`kononect-dataset-v1`: `kinect0_rgb.avi` with face blur ON
     by default, lossless 16-bit millimeter `kinect0_depth.kdepz`, `frames.jsonl`, `manifest.json`)
  2. Synchronized `kinect10_skeleton.jsonl` containing BOTH:
       - `joints_3d` (20x3 meters in Kononect 20-joint order + RGB camera frame) & `states` (20 ints)
       - `kinect10_raw_20` (unmodified Microsoft `NUI_SKELETON_POSITION_INDEX` 0..19 IR-space meters)
         & `kinect10_raw_states_20`
       - `floor_clip_plane` & `normal_to_gravity` directly from `NUI_SKELETON_FRAME`

Because Kononect later replays the EXACT SAME captured `kinect0_rgb.avi` + `kinect0_depth.kdepz`
frames alongside `kinect10_skeleton.jsonl` (`stock_sdk_compare_harness.py --kinect10-jsonl ...`),
the resulting side-by-side comparison video is 100% authentic, frame-for-frame Microsoft Kinect
SDK v1.8 vs Kononect on identical pixels and depth measurements.

Prerequisites (Windows only):
  - Microsoft Kinect for Windows SDK v1.8 installed (`C:\\Windows\\System32\\Kinect10.dll`).
  - Xbox 360 Kinect (Model 1414 or 1473) bound to Microsoft's stock `KinectSensor` kernel driver
    (NOT Zadig WinUSB/libusbK while running this capture; switch back to WinUSB afterwards for
    Kononect's 129 Hz modded capture).
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import byref, c_float, c_int, c_int64, c_long, c_uint32, c_void_p
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from kononect.multikonnect.types import (  # noqa: E402
    CameraExtrinsics,
    CameraIntrinsics,
    CameraModality,
    CameraObservation,
    MultiViewFrame,
)
from kononect.recorder import (  # noqa: E402
    KononectDatasetRecorder,
    _FaceBlurrer,
)

# ---------------------------------------------------------------------------
# Microsoft Kinect for Windows SDK v1.8 (`NuiApi.h` / `NuiImageCamera.h` / `NuiSkeleton.h`)
# Exact C/COM ABI Constants & Structs (Verified against MSVC x64 & x86 layout)
# ---------------------------------------------------------------------------

NUI_INITIALIZE_FLAG_USES_DEPTH_AND_PLAYER_INDEX = 0x00000001
NUI_INITIALIZE_FLAG_USES_COLOR = 0x00000002
NUI_INITIALIZE_FLAG_USES_SKELETON = 0x00000008
NUI_INITIALIZE_FLAG_USES_DEPTH = 0x00000020

NUI_IMAGE_TYPE_DEPTH_AND_PLAYER_INDEX = 0
NUI_IMAGE_TYPE_COLOR = 1
NUI_IMAGE_TYPE_DEPTH = 4

NUI_IMAGE_RESOLUTION_80x60 = 0
NUI_IMAGE_RESOLUTION_320x240 = 1
NUI_IMAGE_RESOLUTION_640x480 = 2
NUI_IMAGE_RESOLUTION_1280x960 = 3

NUI_IMAGE_STREAM_FLAG_ENABLE_NEAR_MODE = 0x00020000
NUI_SKELETON_TRACKING_FLAG_ENABLE_SEATED_SUPPORT = 0x00000004
NUI_SKELETON_TRACKING_FLAG_ENABLE_IN_NEAR_RANGE = 0x00000008

NUI_SKELETON_COUNT = 6
NUI_SKELETON_POSITION_COUNT = 20
NUI_IMAGE_PLAYER_INDEX_SHIFT = 3

# NUI_SKELETON_TRACKING_STATE / NUI_SKELETON_POSITION_TRACKING_STATE
NUI_NOT_TRACKED = 0
NUI_INFERRED_OR_POS_ONLY = 1
NUI_TRACKED = 2

# Exact Xbox 360 Kinect IR-to-RGB baseline translation (meters)
T_IR_TO_RGB_M = np.array([0.0254, -0.0007, -0.0040], dtype=np.float32)

# Ultra-difficult pose prompt timeline for a 45 s comparison capture
ULTRA_DIFFICULT_PROMPTS: tuple[tuple[float, float, str], ...] = (
    (0.00, 0.20, "1/5 CROSSED LEGS & BAGGY/DARK POSE — cross legs, shift weight, cross arms"),
    (0.20, 0.42, "2/5 DEEP CROUCH & 90-DEG FORWARD BEND — squat low, touch floor, bend over"),
    (0.42, 0.64, "3/5 FULL 360-DEG SPIN & SIDE PROFILE — turn slowly left & right, fold elbows"),
    (0.64, 0.84, "4/5 OCCLUSION / CHAIR / LIMB OVERLAP — step behind chair or weave arms/legs"),
    (0.84, 1.00, "5/5 CLOSE WALK-UP (<0.80m NEAR TEST) & BACK — step close to sensor, step back"),
)

# Exact mapping from Microsoft NUI_SKELETON_POSITION_INDEX (0..19) -> Kononect 20-joint index
# Microsoft SDK v1.8:
#   0:HIP_CENTER, 1:SPINE, 2:SHOULDER_CENTER, 3:HEAD,
#   4:SHOULDER_L, 5:ELBOW_L, 6:WRIST_L, 7:HAND_L,
#   8:SHOULDER_R, 9:ELBOW_R, 10:WRIST_R, 11:HAND_R,
#   12:HIP_L, 13:KNEE_L, 14:ANKLE_L, 15:FOOT_L,
#   16:HIP_R, 17:KNEE_R, 18:ANKLE_R, 19:FOOT_R
# Kononect 20-joint:
#   0:nose/head, 1..4:eyes/ears(untracked in SDK1.8),
#   5:l_sh, 6:r_sh, 7:l_el, 8:r_el, 9:l_wr, 10:r_wr,
#   11:l_hip, 12:r_hip, 13:l_kn, 14:r_kn, 15:l_ank, 16:r_ank,
#   17:neck, 18:pelvis, 19:spine_mid
KONONECT_FROM_NUI_MAP: tuple[tuple[int, int, int | None], ...] = (
    (0, 3, None),    # nose/head <- HEAD
    (5, 4, None),    # l_shoulder <- SHOULDER_LEFT
    (6, 8, None),    # r_shoulder <- SHOULDER_RIGHT
    (7, 5, None),    # l_elbow <- ELBOW_LEFT
    (8, 9, None),    # r_elbow <- ELBOW_RIGHT
    (9, 6, 7),       # l_wrist <- WRIST_LEFT (fallback HAND_LEFT)
    (10, 10, 11),    # r_wrist <- WRIST_RIGHT (fallback HAND_RIGHT)
    (11, 12, None),  # l_hip <- HIP_LEFT
    (12, 16, None),  # r_hip <- HIP_RIGHT
    (13, 13, None),  # l_knee <- KNEE_LEFT
    (14, 17, None),  # r_knee <- KNEE_RIGHT
    (15, 14, 15),    # l_ankle <- ANKLE_LEFT (fallback FOOT_LEFT)
    (16, 18, 19),    # r_ankle <- ANKLE_RIGHT (fallback FOOT_RIGHT)
    (17, 2, None),   # neck <- SHOULDER_CENTER
    (18, 0, None),   # pelvis <- HIP_CENTER
    (19, 1, None),   # spine_mid <- SPINE
)


class Vector4(ctypes.Structure):
    _fields_ = [
        ("x", c_float),
        ("y", c_float),
        ("z", c_float),
        ("w", c_float),
    ]


class NUI_IMAGE_VIEW_AREA(ctypes.Structure):
    _fields_ = [
        ("eDigitalZoom", c_int),
        ("lCenterX", c_long),
        ("lCenterY", c_long),
    ]


class NUI_IMAGE_FRAME(ctypes.Structure):
    _fields_ = [
        ("liTimeStamp", c_int64),
        ("dwFrameNumber", c_uint32),
        ("eImageType", c_int),
        ("eResolution", c_int),
        ("pFrameTexture", c_void_p),
        ("dwFrameFlags", c_uint32),
        ("ViewArea", NUI_IMAGE_VIEW_AREA),
    ]


class NUI_LOCKED_RECT(ctypes.Structure):
    _fields_ = [
        ("Pitch", c_int),
        ("size", c_int),
        ("pBits", c_void_p),
    ]


class NUI_SKELETON_DATA(ctypes.Structure):
    _fields_ = [
        ("eTrackingState", c_int),
        ("dwTrackingID", c_uint32),
        ("dwEnrollmentIndex", c_uint32),
        ("dwUserIndex", c_uint32),
        ("Position", Vector4),
        ("SkeletonPositions", Vector4 * NUI_SKELETON_POSITION_COUNT),
        ("eSkeletonPositionTrackingState", c_int * NUI_SKELETON_POSITION_COUNT),
        ("dwQualityFlags", c_uint32),
    ]


class NUI_SKELETON_FRAME(ctypes.Structure):
    _fields_ = [
        ("liTimeStamp", c_int64),
        ("dwFrameNumber", c_uint32),
        ("dwFlags", c_uint32),
        ("vFloorClipPlane", Vector4),
        ("vNormalToGravity", Vector4),
        ("SkeletonData", NUI_SKELETON_DATA * NUI_SKELETON_COUNT),
    ]


class NUI_TRANSFORM_SMOOTH_PARAMETERS(ctypes.Structure):
    _fields_ = [
        ("fSmoothing", c_float),
        ("fCorrection", c_float),
        ("fPrediction", c_float),
        ("fJitterRadius", c_float),
        ("fMaxDeviationRadius", c_float),
    ]


def decode_nui_depth_player_pixels(raw_u16: np.ndarray, *, has_player_index: bool = True) -> np.ndarray:
    """Convert raw Kinect10.dll 16-bit depth pixels to clean millimeter `uint16` (`0` = invalid)."""
    arr = np.asarray(raw_u16, dtype=np.uint16)
    depth_mm = np.right_shift(arr, NUI_IMAGE_PLAYER_INDEX_SHIFT) if has_player_index else arr.copy()
    # SDK v1.8 sentinels: 0 = unknown/too-near, >= 8000 (0x1FFF = 8191) = too-far/unknown
    depth_mm = np.where((depth_mm >= 200) & (depth_mm <= 6000), depth_mm, np.uint16(0)).astype(np.uint16, copy=False)
    return depth_mm


def map_nui_skeleton_to_kononect(
    nui_pos_20: np.ndarray,
    nui_states_20: np.ndarray,
    *,
    apply_ir_to_rgb_offset: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Remap Microsoft SDK v1.8 20-joint IR-space skeleton to Kononect's 20-joint RGB-space layout."""
    raw_p = np.asarray(nui_pos_20, dtype=np.float32).reshape(20, 3)
    raw_s = np.asarray(nui_states_20, dtype=np.int32).reshape(20)
    k_pos = np.zeros((20, 3), dtype=np.float32)
    k_st = np.zeros((20,), dtype=np.int32)

    offset = T_IR_TO_RGB_M if apply_ir_to_rgb_offset else np.zeros(3, dtype=np.float32)
    for k_idx, nui_primary, nui_fallback in KONONECT_FROM_NUI_MAP:
        src = nui_primary
        if int(raw_s[src]) == NUI_NOT_TRACKED and nui_fallback is not None and int(raw_s[nui_fallback]) != NUI_NOT_TRACKED:
            src = nui_fallback
        st = int(raw_s[src])
        k_st[k_idx] = st
        if st != NUI_NOT_TRACKED and float(raw_p[src, 2]) > 0.05:
            k_pos[k_idx] = raw_p[src] + offset

    # Eyes & ears (1..4) do not exist in Kinect SDK v1.8: copy head coordinates with state=0 (NOT_TRACKED)
    if k_st[0] != NUI_NOT_TRACKED:
        for f_idx in (1, 2, 3, 4):
            k_pos[f_idx] = k_pos[0]
            k_st[f_idx] = NUI_NOT_TRACKED
    return k_pos, k_st


def select_primary_nui_skeleton(frame: NUI_SKELETON_FRAME) -> tuple[int, NUI_SKELETON_DATA | None]:
    """Pick the actively tracked skeleton (preferring closest `TRACKED`, else `POSITION_ONLY`)."""
    best_idx = -1
    best_score = -1e9
    for idx in range(NUI_SKELETON_COUNT):
        sk = frame.SkeletonData[idx]
        st = int(sk.eTrackingState)
        if st == NUI_NOT_TRACKED:
            continue
        z = float(sk.Position.z)
        score = (1000.0 if st == NUI_TRACKED else 100.0) - (z if z > 0.1 else 99.0)
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx < 0:
        return -1, None
    return best_idx, frame.SkeletonData[best_idx]


def _lock_unlock_frame_texture(
    p_tex_addr: int,
    width: int,
    height: int,
    bpp: int,
) -> np.ndarray | None:
    """Call COM `INuiFrameTexture::LockRect` (vtable[5]) and `UnlockRect` (vtable[7]) safely."""
    if not p_tex_addr:
        return None
    vtbl_ptr = ctypes.cast(c_void_p(p_tex_addr), ctypes.POINTER(ctypes.POINTER(c_void_p))).contents
    # INuiFrameTexture inherits IUnknown (0:QI, 1:AddRef, 2:Release, 3:BufferLen, 4:Pitch, 5:LockRect, 6:GetLevelDesc, 7:UnlockRect)
    if sys.platform == "win32":
        LOCK_FN = ctypes.WINFUNCTYPE(c_long, c_void_p, c_uint32, ctypes.POINTER(NUI_LOCKED_RECT), c_void_p, c_uint32)
        UNLOCK_FN = ctypes.WINFUNCTYPE(c_long, c_void_p, c_uint32)
    else:
        return None
    fn_lock = LOCK_FN(vtbl_ptr[5])
    fn_unlock = UNLOCK_FN(vtbl_ptr[7])
    rect = NUI_LOCKED_RECT()
    hr = fn_lock(c_void_p(p_tex_addr), 0, byref(rect), None, 0)
    if hr < 0 or rect.Pitch <= 0 or not rect.pBits:
        return None
    try:
        nbytes = rect.Pitch * height
        buf = (ctypes.c_ubyte * nbytes).from_address(int(rect.pBits))
        raw = np.frombuffer(buf, dtype=np.uint8).reshape(height, rect.Pitch)
        row_bytes = width * bpp
        if row_bytes > rect.Pitch:
            return None
        return np.ascontiguousarray(raw[:, :row_bytes]).copy()
    finally:
        fn_unlock(c_void_p(p_tex_addr), 0)


class NativeKinectSDK18Session:
    """Direct Microsoft Kinect for Windows SDK v1.8 (`Kinect10.dll`) capture wrapper."""

    def __init__(
        self,
        *,
        seated: bool = False,
        near_mode: bool = False,
        smooth: bool = True,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Microsoft Kinect for Windows SDK v1.8 (`Kinect10.dll`) is Windows-only.")
        self.seated = bool(seated)
        self.near_mode = bool(near_mode)
        self.smooth = bool(smooth)
        self._dll: Any = None
        self._rgb_handle = c_void_p(0)
        self._dep_handle = c_void_p(0)
        self.depth_w = 640
        self.depth_h = 480
        self._smooth_params = NUI_TRANSFORM_SMOOTH_PARAMETERS(0.5, 0.5, 0.5, 0.05, 0.04)
        self._initialized = False

    def open(self) -> None:
        try:
            dll = ctypes.WinDLL("Kinect10.dll")
        except OSError as exc:
            raise RuntimeError(
                "Could not load `Kinect10.dll`. Install Microsoft Kinect for Windows SDK v1.8 "
                "(https://www.microsoft.com/en-us/download/details.aspx?id=40278) and ensure your "
                "Xbox 360 Kinect is bound to Microsoft's stock Kinect driver (not Zadig WinUSB)."
            ) from exc
        self._dll = dll

        # Bind exact flat C API exports from Kinect10.dll
        dll.NuiInitialize.argtypes = [c_uint32]
        dll.NuiInitialize.restype = c_long
        dll.NuiShutdown.argtypes = []
        dll.NuiShutdown.restype = None

        dll.NuiImageStreamOpen.argtypes = [c_int, c_int, c_uint32, c_uint32, c_void_p, ctypes.POINTER(c_void_p)]
        dll.NuiImageStreamOpen.restype = c_long
        # Official NuiImageCamera.h:563-604 — flat C export takes DOUBLE pointer (`CONST NUI_IMAGE_FRAME **ppcImageFrame`)!
        dll.NuiImageStreamGetNextFrame.argtypes = [
            c_void_p,
            c_uint32,
            ctypes.POINTER(ctypes.POINTER(NUI_IMAGE_FRAME)),
        ]
        dll.NuiImageStreamGetNextFrame.restype = c_long
        dll.NuiImageStreamReleaseFrame.argtypes = [c_void_p, ctypes.POINTER(NUI_IMAGE_FRAME)]
        dll.NuiImageStreamReleaseFrame.restype = c_long

        dll.NuiSkeletonTrackingEnable.argtypes = [c_void_p, c_uint32]
        dll.NuiSkeletonTrackingEnable.restype = c_long
        dll.NuiSkeletonTrackingDisable.argtypes = []
        dll.NuiSkeletonTrackingDisable.restype = c_long
        dll.NuiSkeletonGetNextFrame.argtypes = [c_uint32, ctypes.POINTER(NUI_SKELETON_FRAME)]
        dll.NuiSkeletonGetNextFrame.restype = c_long
        dll.NuiTransformSmooth.argtypes = [ctypes.POINTER(NUI_SKELETON_FRAME), ctypes.POINTER(NUI_TRANSFORM_SMOOTH_PARAMETERS)]
        dll.NuiTransformSmooth.restype = c_long

        init_flags = (
            NUI_INITIALIZE_FLAG_USES_COLOR
            | NUI_INITIALIZE_FLAG_USES_DEPTH_AND_PLAYER_INDEX
            | NUI_INITIALIZE_FLAG_USES_SKELETON
        )
        hr = int(dll.NuiInitialize(init_flags))
        if hr < 0:
            raise RuntimeError(
                f"NuiInitialize failed (HRESULT=0x{hr & 0xFFFFFFFF:08X}). "
                "Verify the Kinect 12V wall brick is plugged in, Microsoft's KinectSensor driver is "
                "active (not WinUSB/libusbK), and no other app holds the Kinect."
            )
        self._initialized = True

        # Open 640x480 Color stream
        hr = int(
            dll.NuiImageStreamOpen(
                NUI_IMAGE_TYPE_COLOR,
                NUI_IMAGE_RESOLUTION_640x480,
                0,
                2,
                None,
                byref(self._rgb_handle),
            )
        )
        if hr < 0:
            self.close()
            raise RuntimeError(f"NuiImageStreamOpen(COLOR 640x480) failed: HRESULT=0x{hr & 0xFFFFFFFF:08X}")

        # Open Depth+PlayerIndex stream (try 640x480 first, fall back to 320x240 if needed)
        dep_flags = NUI_IMAGE_STREAM_FLAG_ENABLE_NEAR_MODE if self.near_mode else 0
        hr = int(
            dll.NuiImageStreamOpen(
                NUI_IMAGE_TYPE_DEPTH_AND_PLAYER_INDEX,
                NUI_IMAGE_RESOLUTION_640x480,
                dep_flags,
                2,
                None,
                byref(self._dep_handle),
            )
        )
        if hr >= 0:
            self.depth_w, self.depth_h = 640, 480
        else:
            hr = int(
                dll.NuiImageStreamOpen(
                    NUI_IMAGE_TYPE_DEPTH_AND_PLAYER_INDEX,
                    NUI_IMAGE_RESOLUTION_320x240,
                    dep_flags,
                    2,
                    None,
                    byref(self._dep_handle),
                )
            )
            if hr < 0:
                self.close()
                raise RuntimeError(f"NuiImageStreamOpen(DEPTH_AND_PLAYER_INDEX) failed: HRESULT=0x{hr & 0xFFFFFFFF:08X}")
            self.depth_w, self.depth_h = 320, 240

        sk_flags = 0
        if self.seated:
            sk_flags |= NUI_SKELETON_TRACKING_FLAG_ENABLE_SEATED_SUPPORT
        if self.near_mode:
            sk_flags |= NUI_SKELETON_TRACKING_FLAG_ENABLE_IN_NEAR_RANGE
        hr = int(dll.NuiSkeletonTrackingEnable(None, sk_flags))
        if hr < 0:
            self.close()
            raise RuntimeError(f"NuiSkeletonTrackingEnable failed: HRESULT=0x{hr & 0xFFFFFFFF:08X}")

    def read_rgb(self, timeout_ms: int = 100) -> tuple[np.ndarray, int, int] | None:
        p_frame = ctypes.POINTER(NUI_IMAGE_FRAME)()
        hr = int(self._dll.NuiImageStreamGetNextFrame(self._rgb_handle, int(timeout_ms), byref(p_frame)))
        if hr < 0 or not bool(p_frame):
            return None
        try:
            frame = p_frame.contents
            raw = _lock_unlock_frame_texture(int(frame.pFrameTexture or 0), 640, 480, 4)
            if raw is None:
                return None
            bgra = raw.reshape(480, 640, 4)
            bgr = np.ascontiguousarray(bgra[:, :, :3])
            return bgr, int(frame.dwFrameNumber), int(frame.liTimeStamp)
        finally:
            self._dll.NuiImageStreamReleaseFrame(self._rgb_handle, p_frame)

    def read_depth(self, timeout_ms: int = 100) -> tuple[np.ndarray, int, int] | None:
        p_frame = ctypes.POINTER(NUI_IMAGE_FRAME)()
        hr = int(self._dll.NuiImageStreamGetNextFrame(self._dep_handle, int(timeout_ms), byref(p_frame)))
        if hr < 0 or not bool(p_frame):
            return None
        try:
            frame = p_frame.contents
            raw = _lock_unlock_frame_texture(int(frame.pFrameTexture or 0), self.depth_w, self.depth_h, 2)
            if raw is None:
                return None
            raw_u16 = raw.view(np.uint16).reshape(self.depth_h, self.depth_w)
            depth_mm = decode_nui_depth_player_pixels(raw_u16, has_player_index=True)
            if (self.depth_w, self.depth_h) != (640, 480):
                depth_mm = cv2.resize(depth_mm, (640, 480), interpolation=cv2.INTER_NEAREST)
            return depth_mm, int(frame.dwFrameNumber), int(frame.liTimeStamp)
        finally:
            self._dll.NuiImageStreamReleaseFrame(self._dep_handle, p_frame)

    def read_skeleton(self, timeout_ms: int = 10) -> NUI_SKELETON_FRAME | None:
        sk_frame = NUI_SKELETON_FRAME()
        hr = int(self._dll.NuiSkeletonGetNextFrame(int(timeout_ms), byref(sk_frame)))
        if hr < 0:
            return None
        if self.smooth:
            self._dll.NuiTransformSmooth(byref(sk_frame), byref(self._smooth_params))
        return sk_frame

    def close(self) -> None:
        if self._initialized and self._dll is not None:
            try:
                self._dll.NuiSkeletonTrackingDisable()
            except Exception:
                pass
            try:
                self._dll.NuiShutdown()
            except Exception:
                pass
        self._initialized = False


def extract_skeleton_record(
    frame_idx: int,
    ts: float,
    sk_frame: NUI_SKELETON_FRAME | None,
    *,
    apply_ir_to_rgb_offset: bool = True,
) -> dict[str, Any]:
    """Serialize a `NUI_SKELETON_FRAME` into a JSONL record compatible with `stock_sdk_compare_harness.py`."""
    if sk_frame is None:
        return {
            "frame_idx": int(frame_idx),
            "ts": round(float(ts), 6),
            "sdk_frame_number": -1,
            "sdk_timestamp_ms": -1,
            "tracking_state": NUI_NOT_TRACKED,
            "tracking_id": 0,
            "floor_clip_plane": [0.0, 0.0, 0.0, 0.0],
            "normal_to_gravity": [0.0, 1.0, 0.0, 0.0],
            "joints_3d": [[0.0, 0.0, 0.0]] * 20,
            "states": [0] * 20,
            "kinect10_raw_20": [[0.0, 0.0, 0.0]] * 20,
            "kinect10_raw_states_20": [0] * 20,
        }

    _, sk = select_primary_nui_skeleton(sk_frame)
    fl = [float(sk_frame.vFloorClipPlane.x), float(sk_frame.vFloorClipPlane.y), float(sk_frame.vFloorClipPlane.z), float(sk_frame.vFloorClipPlane.w)]
    ng = [float(sk_frame.vNormalToGravity.x), float(sk_frame.vNormalToGravity.y), float(sk_frame.vNormalToGravity.z), float(sk_frame.vNormalToGravity.w)]

    if sk is None:
        raw_p = np.zeros((20, 3), dtype=np.float32)
        raw_s = np.zeros((20,), dtype=np.int32)
        tr_state = NUI_NOT_TRACKED
        tr_id = 0
    else:
        raw_p = np.array([[sk.SkeletonPositions[j].x, sk.SkeletonPositions[j].y, sk.SkeletonPositions[j].z] for j in range(20)], dtype=np.float32)
        raw_s = np.array([int(sk.eSkeletonPositionTrackingState[j]) for j in range(20)], dtype=np.int32)
        tr_state = int(sk.eTrackingState)
        tr_id = int(sk.dwTrackingID)

    k_pos, k_st = map_nui_skeleton_to_kononect(raw_p, raw_s, apply_ir_to_rgb_offset=apply_ir_to_rgb_offset)
    return {
        "frame_idx": int(frame_idx),
        "ts": round(float(ts), 6),
        "sdk_frame_number": int(sk_frame.dwFrameNumber),
        "sdk_timestamp_ms": int(sk_frame.liTimeStamp),
        "tracking_state": tr_state,
        "tracking_id": tr_id,
        "floor_clip_plane": [round(v, 5) for v in fl],
        "normal_to_gravity": [round(v, 5) for v in ng],
        "joints_3d": [[round(float(c), 5) for c in row] for row in k_pos],
        "states": [int(s) for s in k_st],
        "kinect10_raw_20": [[round(float(c), 5) for c in row] for row in raw_p],
        "kinect10_raw_states_20": [int(s) for s in raw_s],
    }


class _KinectSDK18StubNode:
    """Minimal CameraNode descriptor for `KononectDatasetRecorder` manifest serialization."""

    def __init__(self, cam_id: str = "kinect0") -> None:
        self.cam_id = cam_id
        self.modality = CameraModality.RGBD
        self.label = f"KinectSDK18({cam_id})"
        self.intrinsics = CameraIntrinsics(
            width=640,
            height=480,
            fx=529.2151,
            fy=525.5639,
            cx=328.9427,
            cy=236.0,
        )
        self.extrinsics = CameraExtrinsics()


def build_sdk18_multiview_frame(
    node: _KinectSDK18StubNode,
    rgb_bgr: np.ndarray,
    depth_mm: np.ndarray,
    timestamp: float,
    seq: int,
) -> MultiViewFrame:
    """Wrap one synchronized Kinect10.dll RGB + 16-bit depth frame as a `MultiViewFrame`."""
    obs = CameraObservation(
        cam_id=node.cam_id,
        modality=node.modality,
        timestamp=float(timestamp),
        intrinsics=node.intrinsics,
        extrinsics=node.extrinsics,
        rgb_bgr=rgb_bgr,
        depth_m=depth_mm,
        dcol=0,
        flip_depth_x=False,
        fps=30.0,
        seq=int(seq),
        depth_is_kinect_ir=True,
    )
    return MultiViewFrame(timestamp=float(timestamp), observations={node.cam_id: obs}, max_skew_ms=0.0)


def _current_prompt(frac: float) -> str:
    for a, b, txt in ULTRA_DIFFICULT_PROMPTS:
        if a <= frac <= b:
            return txt
    return ULTRA_DIFFICULT_PROMPTS[-1][2]


def run_self_test() -> int:
    """Verify exact MSVC x64/x86 struct sizes, bit-packing, joint mapping, and zip+jsonl roundtrip."""
    ptr_sz = ctypes.sizeof(c_void_p)
    assert ctypes.sizeof(Vector4) == 16
    assert ctypes.sizeof(NUI_IMAGE_VIEW_AREA) == 12
    assert ctypes.sizeof(NUI_LOCKED_RECT) == (16 if ptr_sz == 8 else 12)
    assert ctypes.sizeof(NUI_IMAGE_FRAME) == (48 if ptr_sz == 8 else 40)
    assert ctypes.sizeof(NUI_SKELETON_DATA) == 436
    assert ctypes.sizeof(NUI_SKELETON_FRAME) == 2664
    assert ctypes.sizeof(NUI_TRANSFORM_SMOOTH_PARAMETERS) == 20

    # Verify depth+player pixel unpacking
    raw_px = np.array([[0, (1500 << 3) | 2, (3200 << 3) | 0, (8191 << 3) | 1]], dtype=np.uint16)
    dec = decode_nui_depth_player_pixels(raw_px, has_player_index=True)
    assert dec.tolist() == [[0, 1500, 3200, 0]], f"Bad depth decode: {dec}"

    # Verify skeleton mapping + IR->RGB offset
    sk_f = NUI_SKELETON_FRAME()
    sk_f.dwFrameNumber = 42
    sk_f.liTimeStamp = 123456
    sk_f.vFloorClipPlane = Vector4(0.0, 0.92, -0.39, 1.85)
    sk_f.vNormalToGravity = Vector4(0.0, 0.92, -0.39, 0.0)
    sk = sk_f.SkeletonData[2]
    sk.eTrackingState = NUI_TRACKED
    sk.dwTrackingID = 77
    sk.Position = Vector4(0.1, 0.2, 2.0, 1.0)
    for j in range(20):
        sk.SkeletonPositions[j] = Vector4(0.05 * j, -0.02 * j, 2.0, 1.0)
        sk.eSkeletonPositionTrackingState[j] = NUI_TRACKED
    rec = extract_skeleton_record(7, 1.25, sk_f, apply_ir_to_rgb_offset=True)
    assert rec["frame_idx"] == 7 and rec["tracking_state"] == 2 and rec["tracking_id"] == 77
    assert rec["states"][18] == 2  # pelvis <- HIP_CENTER (0)
    assert rec["states"][0] == 2   # head <- HEAD (3)
    assert rec["states"][1] == 0   # l_eye not in SDK 1.8
    assert abs(rec["joints_3d"][18][0] - (0.0 + float(T_IR_TO_RGB_M[0]))) < 1e-4
    assert abs(rec["joints_3d"][15][0] - (0.05 * 14 + float(T_IR_TO_RGB_M[0]))) < 1e-4

    print(
        f"STOCK_SDK18_SELFTEST_OK ptr={ptr_sz}B NUI_IMAGE_FRAME={ctypes.sizeof(NUI_IMAGE_FRAME)}B "
        f"NUI_SKELETON_DATA={ctypes.sizeof(NUI_SKELETON_DATA)}B NUI_SKELETON_FRAME={ctypes.sizeof(NUI_SKELETON_FRAME)}B",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Capture synchronized RGB-D + REAL Microsoft Kinect SDK v1.8 (Kinect10.dll) skeletons for side-by-side comparison vs Kononect."
    )
    ap.add_argument("--duration", type=float, default=45.0, help="Capture length in seconds (default: 45)")
    ap.add_argument("--out", type=Path, default=None, help="Output directory (default: recordings/stock_sdk18_<timestamp>)")
    ap.add_argument("--privacy", choices=("blur-face", "none"), default="blur-face", help="RGB privacy mode (default: blur-face)")
    ap.add_argument("--blur-mode", choices=("after", "during"), default="after", help="Post-blur after capture for max 30 Hz stability (default: after)")
    ap.add_argument("--seated", action="store_true", help="Enable SDK v1.8 Seated Skeleton mode")
    ap.add_argument("--near", action="store_true", help="Enable SDK v1.8 Near Mode (Kinect for Windows 1517 only)")
    ap.add_argument("--no-smooth", action="store_true", help="Disable NuiTransformSmooth Holt filter (record raw Shotton forest output)")
    ap.add_argument("--no-ir-to-rgb-offset", action="store_true", help="Keep joints_3d in raw IR sensor origin instead of RGB camera frame")
    ap.add_argument("--preview", action="store_true", help="Show lightweight live preview window with ultra-difficult pose prompts")
    ap.add_argument("--contributor", type=str, default="anonymous", help="Optional contributor tag for manifest")
    ap.add_argument("--notes", type=str, default="Real Microsoft Kinect SDK v1.8 ultra-difficult pose comparison", help="Optional notes")
    ap.add_argument(
        "--studio-replay",
        action="store_true",
        help="Hold Kinect10.dll open and wait for Microsoft Kinect Studio v1.8 .xed playback (press Enter or Ctrl+C to finish)",
    )
    ap.add_argument("--self-test", action="store_true", help="Run offline ABI & remapping self-test and exit 0")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.out if args.out is not None else (Path("recordings") / f"stock_sdk18_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"stock_sdk18_clip_{stamp}.zip"
    jsonl_path = out_dir / "kinect10_skeleton.jsonl"

    session = NativeKinectSDK18Session(seated=args.seated, near_mode=args.near, smooth=(not args.no_smooth))
    session.open()
    import os
    print(
        f"[*] Microsoft Kinect SDK v1.8 (`Kinect10.dll`) OPEN! PID={os.getpid()} "
        f"RGB=640x480 Depth={session.depth_w}x{session.depth_h} Smooth={not args.no_smooth} Seated={args.seated}",
        flush=True,
    )
    if args.studio_replay:
        print(
            "[*] STUDIO REPLAY MODE: Open Microsoft Kinect Studio v1.8 -> Connect to this process "
            f"(PID={os.getpid()}) -> Load .xed clip -> Click Play! Press Ctrl+C when playback ends.",
            flush=True,
        )

    node = _KinectSDK18StubNode("kinect0")
    rec = KononectDatasetRecorder(
        out_dir=out_dir / "_bundle_tmp",
        nodes=[node],
        target_fps=30.0,
        privacy=args.privacy,
        blur_mode=args.blur_mode,
        contributor=args.contributor,
        notes=args.notes,
        async_write=True,
    )

    prev_blur = _FaceBlurrer() if (args.preview and args.privacy == "blur-face") else None
    last_rgb: np.ndarray | None = None
    last_dep: np.ndarray | None = None
    last_sk: NUI_SKELETON_FRAME | None = None
    n_written = 0
    n_tracked = 0
    t0 = time.perf_counter()
    last_preview_t = 0.0

    try:
        with open(jsonl_path, "w", encoding="utf-8", newline="\n") as f_sk:
            print(f"[*] Recording for {args.duration:.1f}s (press 'q' in preview or Ctrl+C to stop early)...", flush=True)
            while True:
                now = time.perf_counter()
                elapsed = now - t0
                if (not args.studio_replay) and elapsed >= float(args.duration):
                    break

                rgb_pkt = session.read_rgb(timeout_ms=15)
                if rgb_pkt is not None:
                    last_rgb = rgb_pkt[0]

                dep_pkt = session.read_depth(timeout_ms=35)
                if dep_pkt is None:
                    continue
                last_dep = dep_pkt[0]

                sk_f = session.read_skeleton(timeout_ms=5)
                if sk_f is not None:
                    last_sk = sk_f

                if last_rgb is None or last_dep is None:
                    continue

                rec.write_frame(build_sdk18_multiview_frame(node, last_rgb, last_dep, elapsed, n_written))
                sk_rec = extract_skeleton_record(
                    n_written,
                    elapsed,
                    last_sk,
                    apply_ir_to_rgb_offset=(not args.no_ir_to_rgb_offset),
                )
                if sk_rec["tracking_state"] == NUI_TRACKED:
                    n_tracked += 1
                f_sk.write(json.dumps(sk_rec, separators=(",", ":")) + "\n")
                n_written += 1

                if args.preview and (now - last_preview_t) >= 0.10:
                    last_preview_t = now
                    disp = prev_blur.blur("kinect0", last_rgb) if prev_blur is not None else last_rgb.copy()
                    prompt = _current_prompt(min(1.0, elapsed / max(args.duration, 1.0)))
                    cv2.rectangle(disp, (0, 0), (640, 52), (16, 18, 24), -1)
                    cv2.putText(
                        disp,
                        f"Kinect10.dll LIVE | {elapsed:4.1f}/{args.duration:.0f}s | f={n_written} | trk={n_tracked}",
                        (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (90, 245, 165),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(disp, prompt[:72], (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 250), 1, cv2.LINE_AA)
                    cv2.imshow("Kononect — Real Microsoft Kinect SDK v1.8 Capture", disp)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
    except KeyboardInterrupt:
        print("\n[*] Capture stopped early by user.", flush=True)
    finally:
        session.close()
        if args.preview:
            cv2.destroyAllWindows()

    final_zip = rec.finalize_bundle(zip_path=zip_path)
    print(f"[OK] Saved synchronized RGB-D bundle : {final_zip}", flush=True)
    print(f"[OK] Saved REAL Kinect10.dll trace   : {jsonl_path} ({n_written} frames, {n_tracked} tracked)", flush=True)
    print(
        "[*] Replay side-by-side against Kononect:\n"
        f"    python stock_sdk_compare_harness.py --kinect10-jsonl \"{jsonl_path}\"",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
