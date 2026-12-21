"""Kononect SDK Quickstart — Camera-Agnostic 3D Body Tracking from ANY RGB-D or Webcam Source."""

from __future__ import annotations

import time
import numpy as np
import kononect


def main() -> None:
    gpu = kononect.detect_gpu_profile()
    print(f"[GPU] {gpu.summary()}")

    # Works identically with RealSense, Orbbec, Azure Kinect, webcam frames, or video files (depth_m=None ok!)
    with kononect.BodyTracker(quality="balanced", gpu="auto") as tracker:
        rgb_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        depth_m = np.full((480, 640), 1.8, dtype=np.float32)
        t0 = time.perf_counter()
        skel = tracker.process_rgbd(rgb_bgr, depth_m=depth_m, timestamp=t0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Processed generic RGB-D frame in {dt_ms:.2f} ms | joints_3d shape={skel.joints_3d.shape} | active={skel.active}")


if __name__ == "__main__":
    main()
