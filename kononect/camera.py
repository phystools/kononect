"""High-Speed Modded Kinect 1414 / 1473 Camera SDK (`kononect.camera`)."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bench_stream import list_kinect_devices  # noqa: E402
from kinect_turbo_capture import (  # noqa: E402
    FramePacket,
    KinectTurboCapture,
    RangeMode,
    decode_bayer8z,
    decode_depth16z_lut,
)
from .kinect_errors import KinectError


@dataclass(frozen=True)
class HardwareProfile:
    """Verified PS1080A6 overclock + compression + sensor geometry preset."""

    name: str
    pll_mhz: int
    cpu_div: int
    ir_div: int
    rgb_div: int
    hblank: int
    vblank: int
    rgb_frame_lines: int
    rgb_width: int
    rgb_height: int
    rgb_compressed: bool
    depth_compressed: bool
    depth_height: int
    expected_hz_desc: str


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "worldrecord": HardwareProfile(
        "worldrecord", 600, 5, 7, 14, 0, 4, 500, 640, 480, True, True, 480,
        "72.5 FPS Bayer8Z + 56.7 FPS Depth16Z = 129.2 Hz Full-VGA (600 MHz PLL)",
    ),
    "extreme": HardwareProfile(
        "extreme", 588, 5, 7, 14, 0, 4, 500, 640, 480, True, True, 480,
        "71.1 FPS Bayer8Z + 55.7 FPS Depth16Z = 126.8 Hz Full-VGA (588 MHz PLL, peak 84.6% IR valid)",
    ),
    "max": HardwareProfile(
        "max", 588, 5, 7, 15, 0, 4, 500, 640, 480, True, True, 480,
        "66.3 FPS Bayer8Z + 55.1 FPS Depth16Z = 121.4 Hz Full-VGA (588 MHz PLL, literal 0-loss)",
    ),
    "ultra": HardwareProfile(
        "ultra", 504, 5, 6, 14, 0, 4, 500, 640, 480, True, True, 480,
        "60.9 FPS Bayer8Z + 56.0 FPS Depth16Z = 116.9 Hz Full-VGA (504 MHz PLL, literal 0-loss)",
    ),
    "roi120": HardwareProfile(
        "roi120", 504, 5, 6, 14, 0, 4, 500, 640, 480, True, True, 200,
        "60.9 FPS Full-VGA Bayer8Z + 115-122 FPS 640x200 Depth16Z = ~180 Hz",
    ),
    "turbo260": HardwareProfile(
        "turbo260", 504, 5, 6, 14, 0, 4, 196, 640, 180, False, True, 160,
        "137 FPS 640x180 RGB + 148 FPS 640x160 Depth16Z = 285.2 Hz full-width",
    ),
    "turbo300": HardwareProfile(
        "turbo300", 504, 5, 6, 13, 0, 4, 196, 320, 180, False, True, 160,
        "169 FPS 320x180 RGB + 156 FPS 640x160 Depth16Z = 325.5 Hz combined",
    ),
    "safe": HardwareProfile(
        "safe", 504, 6, 7, 15, 90, 8, 676, 640, 480, False, False, 480,
        "42 FPS Raw RGB + 45 FPS Raw 11-bit Depth = 87 Hz conservative",
    ),
    "stock": HardwareProfile(
        "stock", 240, 4, 5, 10, 90, 74, 676, 640, 480, False, False, 480,
        "30.0 FPS Raw RGB + 30.0 FPS Raw 11-bit Depth = 60 Hz Stock Un-Modded ISO (zero firmware mod!)",
    ),
    "auto": HardwareProfile(
        "auto", 504, 5, 6, 14, 0, 4, 500, 640, 480, True, True, 480,
        "Auto-detects Modded BULK (117 Hz ultra) vs Stock Un-Modded ISO (60 Hz stock) seamlessly!",
    ),
}


class KinectCamera:
    """Ergonomic SDK wrapper over `KinectTurboCapture` with named silicon profiles and live Dynamic ROI."""

    def __init__(
        self,
        profile: str | HardwareProfile = "extreme",
        range_mode: RangeMode = "near",
        dynamic_roi: bool = False,
        flip_depth_x: bool = True,
        device_index: int = 0,
        bus: int | None = None,
        address: int | None = None,
        serial: str | None = None,
        stream_rgb: bool = True,
        stream_depth: bool = True,
    ) -> None:
        if isinstance(profile, str):
            if profile not in HARDWARE_PROFILES:
                valid = ", ".join(HARDWARE_PROFILES.keys())
                raise KinectError(
                    code="KINECT_INVALID_PROFILE",
                    title="Unknown Kinect Hardware Profile",
                    summary=f"Unknown Kinect hardware profile '{profile}'.",
                    fixes=(
                        f"Choose one of the supported profiles: {valid}.",
                        "Use 'auto' to auto-detect Stock 30 Hz ISO vs Modded 60+ Hz BULK safely.",
                    ),
                )
            hp = HARDWARE_PROFILES[profile]
        else:
            hp = profile
        self.profile = hp
        self.dynamic_roi = bool(dynamic_roi)
        self._cap = KinectTurboCapture(
            pll_mhz=hp.pll_mhz,
            cpu_div=hp.cpu_div,
            ir_div=hp.ir_div,
            rgb_div=hp.rgb_div,
            hblank=hp.hblank,
            vblank=hp.vblank,
            rgb_frame_lines=hp.rgb_frame_lines,
            rgb_width=hp.rgb_width,
            rgb_height=hp.rgb_height,
            rgb_compressed=hp.rgb_compressed,
            depth_compressed=hp.depth_compressed,
            depth_height=hp.depth_height,
            range_mode=range_mode,
            flip_depth_x=flip_depth_x,
            device_index=device_index,
            bus=bus,
            address=address,
            serial=serial,
            stream_rgb=stream_rgb,
            stream_depth=stream_depth,
        )

    @property
    def kinect_model(self) -> str:
        """Detected Kinect model (`'1414'`, `'1473'`, or `'unknown'` before `start()`)."""
        return self._cap.kinect_model

    @property
    def rgb_sensor(self) -> str:
        """Detected RGB CMOS sensor (`'MT9M114'` on 1473, `'MT9M112'` on 1414)."""
        return self._cap.rgb_sensor

    @property
    def transport(self) -> str:
        """Detected USB transport (`'iso'` on stock firmware vs `'bulk'` on modded `bulk_3072_v3`)."""
        return self._cap.transport

    @property
    def stock_mode(self) -> bool:
        """True if running safely in 240 MHz stock-compatible mode (zero AHB/PLL writes)."""
        return self._cap.stock_mode

    @property
    def last_error(self) -> KinectError | None:
        """Most recent actionable `KinectError` if streaming stalled, failed, or disconnected."""
        return self._cap.last_error

    def start(self) -> None:
        self._cap.start()

    def stop(self) -> None:
        self._cap.stop()

    def __enter__(self) -> "KinectCamera":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()

    def get_latest(self) -> FramePacket:
        return self._cap.get_latest()

    def set_range_mode(self, mode: RangeMode) -> None:
        self._cap.set_range_mode(mode)

    def set_depth_roi_height(self, dep_h: int) -> None:
        self._cap.set_depth_roi_height(dep_h)

    def stream(self, wait_for: str = "rgb", poll_s: float = 0.001) -> Iterator[FramePacket]:
        """Yield fresh `FramePacket`s as they arrive from the USB 2.0 Bulk capture thread."""
        last_rgb = -1
        last_dep = -1
        while True:
            pkt = self._cap.get_latest()
            if wait_for == "rgb" and pkt.rgb_bgr is not None and pkt.rgb_seq != last_rgb:
                last_rgb = pkt.rgb_seq
                yield pkt
            elif wait_for == "depth" and pkt.depth_m is not None and pkt.depth_seq != last_dep:
                last_dep = pkt.depth_seq
                yield pkt
            elif wait_for == "any" and (
                (pkt.rgb_bgr is not None and pkt.rgb_seq != last_rgb)
                or (pkt.depth_m is not None and pkt.depth_seq != last_dep)
            ):
                last_rgb = pkt.rgb_seq
                last_dep = pkt.depth_seq
                yield pkt
            else:
                time.sleep(poll_s)


__all__ = [
    "HARDWARE_PROFILES",
    "FramePacket",
    "HardwareProfile",
    "KinectCamera",
    "decode_bayer8z",
    "decode_depth16z_lut",
    "list_kinect_devices",
]
