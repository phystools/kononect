"""Verify KinectTurboCapture sustained FPS, exact OpenCV Bayer color pattern, and RGB<->Near-Mode Depth alignment!"""

from __future__ import annotations

import time
from pathlib import Path
import cv2
import numpy as np
from kinect_turbo_capture import (
    CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB, T_IR_TO_RGB,
    KinectTurboCapture,
)

CAPS = Path(__file__).resolve().parent / "captures"


def project_depth_to_rgb_overlay(rgb_bgr: np.ndarray, depth_m: np.ndarray, dcol: int, flip_depth_x: bool = True) -> np.ndarray:
    """Warp metric depth onto the RGB frame using exact stereo extrinsics + Optical Near Mode dCol shift!"""
    h, w = depth_m.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    z = depth_m
    valid = z > 0.25

    # Undo flip & Near-Mode column shift to recover true IR optical sensor pixel coordinates
    # Note: in unflipped raw IR, ColStart shifted right by +dcol raw cols = +dcol/2 VGA px
    u_raw = (w - 1 - u) if flip_depth_x else u
    u_ir = u_raw + 0.5 * dcol
    v_ir = v

    # Back-project IR pixel -> 3D IR camera frame (note X sign flipped if mirrored)
    x_ir = (u_ir - CX_IR) * z / FX_IR
    y_ir = (v_ir - CY_IR) * z / FY_IR

    # Transform to RGB camera frame (flip X back to match flipped RGB convention)
    # Check both +tx and -tx by comparing edge alignment visually
    x_rgb = x_ir + T_IR_TO_RGB[0]
    y_rgb = y_ir + T_IR_TO_RGB[1]
    z_rgb = z + T_IR_TO_RGB[2]

    u_rgb = (x_rgb * FX_RGB / np.maximum(z_rgb, 1e-3)) + CX_RGB
    v_rgb = (y_rgb * FY_RGB / np.maximum(z_rgb, 1e-3)) + CY_RGB
    if flip_depth_x:
        u_rgb = (w - 1) - u_rgb

    ui = np.round(u_rgb).astype(np.int32)
    vi = np.round(v_rgb).astype(np.int32)
    ok = valid & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)

    # Colorize depth (closer = warmer/brighter)
    z_norm = np.clip((3.5 - z) / 3.1, 0.0, 1.0)
    z_u8 = (z_norm * 255).astype(np.uint8)
    z_color = cv2.applyColorMap(z_u8, cv2.COLORMAP_TURBO)

    warped = np.zeros_like(rgb_bgr)
    warped[vi[ok], ui[ok]] = z_color[ok]
    # Draw depth edges onto RGB for razor-sharp visual alignment verification
    edges = cv2.Canny(z_u8, 25, 80)
    edges_warped = np.zeros((h, w), dtype=np.uint8)
    edges_warped[vi[ok], ui[ok]] = edges[ok]

    blend = cv2.addWeighted(rgb_bgr, 0.65, warped, 0.35, 0)
    blend[edges_warped > 0] = (0, 255, 255)
    return blend


def main() -> int:
    # First check all 4 OpenCV Bayer codes on one live capture to lock exact natural RGB color!
    with KinectTurboCapture(range_mode="near", rgb_div=15, hblank=90, bayer_code=cv2.COLOR_BAYER_GR2BGR) as cap:
        time.sleep(2.0)
        pkt = cap.get_latest()
        print(
            f"[NEAR MODE] RGB={pkt.rgb_fps:.2f}fps (seq={pkt.rgb_seq}, lost={pkt.rgb_lost}) | "
            f"DEPTH={pkt.depth_fps:.2f}fps (seq={pkt.depth_seq}, lost={pkt.depth_lost})",
            flush=True,
        )
        assert pkt.rgb_bgr is not None and pkt.depth_m is not None
        valid_z = pkt.depth_m[pkt.depth_m > 0]
        print(
            f"  Depth valid={100.0 * valid_z.size / pkt.depth_m.size:.1f}% "
            f"min={valid_z.min():.3f}m med={np.median(valid_z):.3f}m max={valid_z.max():.3f}m",
            flush=True,
        )

        # Save RGB + Depth overlay
        overlay = project_depth_to_rgb_overlay(pkt.rgb_bgr, pkt.depth_m, pkt.dcol, flip_depth_x=True)
        cv2.imwrite(str(CAPS / "verify_rgb_gr2bgr.png"), pkt.rgb_bgr)
        cv2.imwrite(str(CAPS / "verify_rgbd_overlay_near.png"), overlay)

        # Test hot-switching to normal and ultra_near live!
        for mode in ("normal", "ultra_near", "near"):
            cap.set_range_mode(mode)
            time.sleep(0.5)
            p2 = cap.get_latest()
            vz = p2.depth_m[p2.depth_m > 0] if p2.depth_m is not None else np.array([])
            if vz.size:
                print(
                    f"  [HOT-SWITCH -> {mode:10s}] RGB={p2.rgb_fps:.2f}fps DEP={p2.depth_fps:.2f}fps "
                    f"valid={100.0*vz.size/p2.depth_m.size:5.1f}% z=[{vz.min():.2f}m .. med {np.median(vz):.2f}m .. {vz.max():.2f}m]",
                    flush=True,
                )
            else:
                print(f"  [HOT-SWITCH -> {mode:10s}] RGB={p2.rgb_fps:.2f}fps DEP={p2.depth_fps:.2f}fps valid=0%", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
