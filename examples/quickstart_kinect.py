"""Kononect SDK Quickstart — Live 127-190 Hz Modded Kinect 1473 + Auto-Detected Multi-Vendor GPU."""

from __future__ import annotations

import kononect


def main() -> None:
    # 1. Auto-detect live GPU silicon (NVIDIA TensorRT/CUDA, AMD Chrono-ROCm/DML, Intel OpenVINO, Apple CoreML, CPU)
    gpu = kononect.detect_gpu_profile()
    print(f"[GPU] {gpu.summary()}")

    # 2. Stream modded Kinect 1473 at 588 MHz PLL + bit-exact Bayer8Z + Depth16Z (~126.8 Hz full-VGA)
    with kononect.KinectCamera(profile="extreme", range_mode="near", dynamic_roi=True) as cam:
        with kononect.BodyTracker(quality="auto", gpu="auto") as tracker:
            udp = kononect.UDPSkeletonSink(port=9000)
            try:
                for i, pkt in enumerate(cam.stream(wait_for="rgb")):
                    skel = tracker.step(pkt, camera=cam)
                    if skel.active:
                        udp.publish(skel, hz=pkt.rgb_fps)
                    if i % 60 == 0:
                        print(
                            f"RGB={pkt.rgb_fps:5.1f}fps (Bayer8Z={pkt.rgb_compressed}) | "
                            f"DEP={pkt.depth_fps:5.1f}fps (h={pkt.depth_roi_h}) | "
                            f"Tracked={skel.active} Z={skel.torso_z:.2f}m"
                        )
                    if i >= 240:
                        break
            finally:
                udp.close()


if __name__ == "__main__":
    main()
