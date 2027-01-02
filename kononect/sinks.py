"""Pluggable Real-Time 3D Skeleton Output Sinks (`kononect.sinks`): Amethyst SHM, JSON UDP, and VRChat OSC."""

from __future__ import annotations

import json
import socket
import struct
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from amethyst_bridge import AmethystSharedMemoryBridge as AmethystBridge  # noqa: E402
from occlusion_tracker_3d import JOINT_NAMES, NUM_JOINTS, Skeleton3DFrame  # noqa: E402


class UDPSkeletonSink:
    """Low-latency compact JSON UDP broadcaster for custom robotics, Unity/Unreal, or web consumers."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        self.addr = (host, int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def publish(self, skel: Skeleton3DFrame, hz: float = 120.0) -> None:
        if not skel.active:
            return
        skel = skel.unmirrored()
        payload = {
            "ts": round(float(skel.timestamp), 5),
            "hz": round(float(hz), 1),
            "torso_z": round(float(skel.torso_z), 3),
            "joints": {
                JOINT_NAMES[j]: [
                    round(float(skel.joints_3d[j, 0]), 4),
                    round(float(skel.joints_3d[j, 1]), 4),
                    round(float(skel.joints_3d[j, 2]), 4),
                    skel.states[j][0],
                ]
                for j in range(NUM_JOINTS)
            },
        }
        try:
            self._sock.sendto(json.dumps(payload, separators=(",", ":")).encode("ascii"), self.addr)
        except OSError:
            pass

    def close(self) -> None:
        self._sock.close()


def _osc_pad(b: bytes) -> bytes:
    rem = len(b) & 3
    return b if rem == 0 else b + (b"\x00" * (4 - rem))


def _encode_osc_fff(address: str, x: float, y: float, z: float) -> bytes:
    return _osc_pad(address.encode("ascii") + b"\x00") + b",fff\x00\x00\x00\x00" + struct.pack(">fff", x, y, z)


class OSCSkeletonSink:
    """Zero-dependency OSC 1.0 UDP transmitter for VRChat Full-Body Tracking (`/tracking/trackers/{1..8}/position`)."""

    # Default VRChat OSC tracker mapping: 1=Hip(pelvis), 2=Chest(spine), 3=L-Foot, 4=R-Foot, 5=L-Knee, 6=R-Knee, 7=L-Elbow, 8=R-Elbow
    DEFAULT_MAP: tuple[tuple[int, int], ...] = (
        (1, 18),  # pelvis -> tracker 1
        (2, 19),  # spine  -> tracker 2
        (3, 15),  # l_ankle -> tracker 3
        (4, 16),  # r_ankle -> tracker 4
        (5, 13),  # l_knee  -> tracker 5
        (6, 14),  # r_knee  -> tracker 6
        (7, 7),   # l_elbow -> tracker 7
        (8, 8),   # r_elbow -> tracker 8
    )

    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        self.addr = (host, int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def publish(self, skel: Skeleton3DFrame) -> None:
        if not skel.active:
            return
        skel = skel.unmirrored()
        for trk_id, j_idx in self.DEFAULT_MAP:
            p = skel.joints_3d[j_idx]
            # Unity axes (+X right, +Y up, +Z forward) are left-handed like the tracker's (sensor right, up, away).
            # Negating X and Z together is a half turn about Y: someone facing the Kinect faces Unity +Z, un-mirrored.
            pkt = _encode_osc_fff(f"/tracking/trackers/{trk_id}/position", float(-p[0]), float(p[1]), float(-p[2]))
            try:
                self._sock.sendto(pkt, self.addr)
            except OSError:
                pass

    def close(self) -> None:
        self._sock.close()


__all__ = ["AmethystBridge", "OSCSkeletonSink", "UDPSkeletonSink"]
