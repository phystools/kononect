"""Amethyst regressions of v4.2.0: upside-down calibration, multi-Kinect bridge start-up, and lead jitter."""
from __future__ import annotations

import dataclasses
import json
import math
import os
import struct
import types

import numpy as np
import pytest

import amethyst_bridge as ab
import kinect_120hz_tracker as k120
from kononect.amethyst_stream import AmethystStream, aimed_ahead_s
from kononect.sinks import OSCSkeletonSink, UDPSkeletonSink
from kononect.skeleton_schema import compute_all_joint_orientations_6dof
from occlusion_tracker_3d import (
    _LR_EXTRA6,
    _LR_FEET6,
    _LR_JOINTS20,
    _LR_ULTRA8,
    JOINT_NAMES,
    WHOLEBODY_EXT_NAMES,
    Skeleton3DFrame,
)

J = JOINT_NAMES.index
ROLE = {role: i for i, role in enumerate(ab.AMETHYST_JOINT_ROLES)}
HEAD, WAIST, LEFT_FOOT, RIGHT_FOOT, LEFT_HAND = 0, 16, 19, 23, 6
SENSOR_HEIGHT = 1.0

# Standing person: (own right, up, forward) in metres from the floor point below the pelvis. The raised left hand and
# the turned-out right foot make every left/right mix-up visible.
_BODY = {
    "nose": (0, 1.62, .10), "l_eye": (-.03, 1.66, .08), "r_eye": (.03, 1.66, .08), "l_ear": (-.07, 1.63, 0),
    "r_ear": (.07, 1.63, 0), "l_shoulder": (-.19, 1.42, 0), "r_shoulder": (.19, 1.42, 0), "l_elbow": (-.30, 1.55, .10),
    "r_elbow": (.25, 1.14, .02), "l_wrist": (-.32, 1.78, .15), "r_wrist": (.27, .90, .08), "l_hip": (-.11, .95, 0),
    "r_hip": (.11, .95, 0), "l_knee": (-.12, .52, .05), "r_knee": (.12, .52, .05), "l_ankle": (-.13, .09, 0),
    "r_ankle": (.13, .09, 0), "neck": (0, 1.47, 0), "pelvis": (0, .95, 0), "spine": (0, 1.20, 0),
}
_EXTRA = ((-.14, .03, .15), (-.13, .03, -.05), (.18, .03, .14), (.12, .03, -.05), (-.33, 1.86, .17), (.27, .82, .11))
_FEET = ((-.12, .02, .17), (-.18, .02, .13), (-.13, .02, -.05), (.18, .02, .15), (.23, .02, .09), (.12, .02, -.05))
_ULTRA = ((-.325, 1.82, .16), (-.33, 1.90, .18), (-.29, 1.84, .17), (.27, .86, .10), (.27, .78, .12), (.24, .85, .13),
          (0, 1.34, 0), (0, 1.55, .08))


def _room(points, x: float = 0.0, z: float = 2.2, yaw: float = 0.0) -> np.ndarray:
    """Place body points in the sensor's room frame (X = sensor right, Y up, Z away); yaw 0 faces the Kinect."""
    p = np.asarray(points, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    right, fwd = np.array([-c, 0.0, s]), np.array([-s, 0.0, -c])
    return p[:, :1] * right + p[:, 1:2] * [0, 1, 0] + p[:, 2:] * fwd + [x, -SENSOR_HEIGHT, z]


def _frame(mirrored: bool, detail: str = "ultradetailed", **place) -> Skeleton3DFrame:
    """What the tracker outputs for that person, from an un-mirrored or a left-right mirrored picture."""
    core = _room([_BODY[n] for n in JOINT_NAMES], **place)
    extra, feet, ultra = (_room(p, **place) for p in (_EXTRA, _FEET, _ULTRA))
    vel = np.zeros((20, 3))
    vel[J("l_wrist")] = (0.5, 0.2, -0.1)
    conf = np.full(20, 0.9)
    conf[J("l_knee")] = 0.55
    states = ["VISIBLE"] * 20
    states[J("r_wrist")] = "OCCLUDED"
    occ = np.zeros(20)
    occ[J("r_wrist")] = 0.7
    if mirrored:
        flip = np.array([-1.0, 1.0, 1.0])
        core, vel = core[_LR_JOINTS20] * flip, vel[_LR_JOINTS20] * flip
        extra, feet, ultra = extra[_LR_EXTRA6] * flip, feet[_LR_FEET6] * flip, ultra[_LR_ULTRA8] * flip
        conf, occ = conf[_LR_JOINTS20], occ[_LR_JOINTS20]
        states = [states[j] for j in _LR_JOINTS20]
    f32 = np.float32
    wb34 = np.concatenate([core, feet, ultra]).astype(f32)
    return Skeleton3DFrame(
        timestamp=10.0, joints_3d=core.astype(f32), joints_vel=vel.astype(f32), joints_2d=k120._project_rgb(core),
        confidence=conf.astype(f32), states=states, occluded_time=occ.astype(f32), uncertainty_m=np.zeros(20, f32),
        torso_z=2.2, recommended_range="near", active=True, tracking_detail=detail,
        extra_3d=extra.astype(f32), extra_2d=k120._project_rgb(extra), extra_conf=np.full(6, 0.8, f32),
        feet_3d=feet.astype(f32), feet_2d=k120._project_rgb(feet), feet_conf=np.full(6, 0.8, f32),
        ultra_3d=ultra.astype(f32), ultra_2d=k120._project_rgb(ultra), ultra_conf=np.full(8, 0.8, f32),
        joints_quat=compute_all_joint_orientations_6dof(wb34), source_mirrored=mirrored,
    )


def _publish(frame: Skeleton3DFrame) -> dict:
    """Send one frame through the real shared-memory bridge and read it back like the C# plugin."""
    bridge = ab.AmethystSharedMemoryBridge(f"Local\\kn_test_cal_{os.getpid()}", tracking_detail=frame.tracking_detail)
    try:
        bridge.publish(frame)
        snap = ab.read_amethyst_shm_snapshot(bridge.shm_name)
    finally:
        bridge.close()
    assert snap is not None and snap["skeleton_tracked"]
    return snap


def _amethyst_fit(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Amethyst's calibration: centroids + SVD rotation, last axis flipped when the determinant is negative."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    v = vt.T
    if np.linalg.det(v @ u.T) < 0:
        v[:, 2] *= -1
    rot = v @ u.T
    return rot, cb - rot @ ca


def _to_vr(p: np.ndarray) -> np.ndarray:
    """Room frame -> OpenVR: right-handed Skeleton Space (-X, Y, Z), turned and moved like a real play space."""
    c, s = math.cos(0.7), math.sin(0.7)
    return (p * [-1, 1, 1]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T + [1.0, SENSOR_HEIGHT, -0.5]


@pytest.mark.parametrize("detail", ["basic", "ultradetailed"])
@pytest.mark.parametrize("mirrored", [True, False], ids=["single-kinect-mirrored", "multi-kinect"])
def test_three_point_calibration_keeps_body_upright(mirrored: bool, detail: str) -> None:
    head_kinect, head_vr = [], []
    for x, z, yaw in ((-0.6, 2.0, 0.0), (0.6, 1.9, 0.3), (0.1, 3.0, -0.2)):
        place = dict(x=x, z=z, yaw=yaw)
        head_kinect.append(_publish(_frame(mirrored, detail, **place))["joints"][ROLE[HEAD]]["pos"])
        head_vr.append(_to_vr(_room([_BODY["nose"]], **place))[0])
    rot, offset = _amethyst_fit(np.array(head_kinect), np.array(head_vr))
    assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-6)

    joints = _publish(_frame(mirrored, detail))["joints"]
    vr = {r: rot @ np.array(joints[ROLE[r]]["pos"]) + offset for r in (HEAD, WAIST, LEFT_FOOT, RIGHT_FOOT, LEFT_HAND)}
    assert vr[HEAD][1] > vr[WAIST][1] + 0.4 > vr[LEFT_FOOT][1] + 0.8, "calibrated body is not upright"
    truth = _to_vr(_room([_BODY[n] for n in JOINT_NAMES]))
    for role, name in ((WAIST, "pelvis"), (LEFT_FOOT, "l_ankle"), (RIGHT_FOOT, "r_ankle")):
        assert np.linalg.norm(vr[role] - truth[J(name)]) < 0.06, name
    assert vr[LEFT_HAND][1] > vr[HEAD][1], "the raised left hand is not reported as the left hand"


def test_published_axes_are_a_rotation_of_the_room() -> None:
    """Published = A x room must have det(A) = -1: the room frame is left-handed, Amethyst's is right-handed."""
    for mirrored in (True, False):
        joints = _publish(_frame(mirrored, "basic"))["joints"]
        names = {WAIST: "pelvis", LEFT_FOOT: "l_ankle", RIGHT_FOOT: "r_ankle", 4: "l_elbow", 18: "l_knee", 11: "r_wrist"}
        src = _room([_BODY[n] for n in names.values()])
        dst = np.array([joints[ROLE[r]]["pos"] for r in names])
        lin, *_ = np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=None)
        assert np.linalg.det(lin[:3]) == pytest.approx(-1.0, abs=1e-3)


@pytest.mark.parametrize("detail", ["basic", "feet", "ultradetailed"])
def test_mirrored_and_plain_source_publish_the_same_person(detail: str) -> None:
    a, b = (_publish(_frame(m, detail)) for m in (True, False))
    assert len(a["all_joints"]) == len(b["all_joints"]) == {"basic": 20, "feet": 26, "ultradetailed": 34}[detail]
    for ja, jb in zip(a["all_joints"], b["all_joints"]):
        assert (ja["role"], ja["state"]) == (jb["role"], jb["state"])
        for key in ("pos", "vel", "conf"):
            assert ja[key] == pytest.approx(jb[key], abs=1e-5), (ja["role"], key)
        assert abs(np.dot(ja["quat"], jb["quat"])) == pytest.approx(1.0, abs=1e-5), ja["role"]


def test_unmirrored_restores_every_array_and_is_idempotent() -> None:
    plain, fixed = _frame(False), _frame(True).unmirrored()
    assert plain.unmirrored() is plain and fixed.unmirrored() is fixed
    for field in dataclasses.fields(Skeleton3DFrame):
        want, got = getattr(plain, field.name), getattr(fixed, field.name)
        if field.name == "joints_quat":
            assert np.abs(np.einsum("ij,ij->i", want, got)) == pytest.approx(np.ones(34), abs=1e-5)
        elif isinstance(want, np.ndarray):
            np.testing.assert_allclose(got, want, atol=2e-4 if field.name.endswith("_2d") else 1e-6, err_msg=field.name)
        else:
            assert got == want, field.name


def test_source_flag_reaches_every_frame_the_tracker_emits() -> None:
    import occlusion_tracker_3d as ot

    off = dict(use_st_occnet=False, use_chrono_gpu=False, use_depth_primary=False, use_depth_upscaler=False,
               use_silhouette_refinement=False)
    for flip in (True, False):
        trk = ot.OcclusionAwareTracker3D(flip_depth_x=flip, **off)
        assert trk.predict_at_120hz(1.0).source_mirrored is flip
    buf = k120.LockFreeSkeletonBuffer(_frame(True))
    for lead in (0.0, 0.03):
        buf.publish(_frame(True), lead_s=lead)
        assert buf.rollout_at(10.01)[0].source_mirrored is True


class _Wire:
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    def sendto(self, data: bytes, _addr) -> None:
        self.sent.append(data)

    def close(self) -> None:
        pass


@pytest.mark.parametrize("mirrored", [True, False])
def test_osc_and_udp_send_the_real_person(mirrored: bool) -> None:
    room = _room([_BODY[n] for n in JOINT_NAMES])
    udp = UDPSkeletonSink()
    udp.close()
    udp._sock = _Wire()
    udp.publish(_frame(mirrored))
    sent = json.loads(udp._sock.sent[0])["joints"]
    assert np.array([sent[n][:3] for n in JOINT_NAMES]) == pytest.approx(room, abs=1e-4)
    assert sent["r_wrist"][3] == "O" and sent["l_wrist"][3] == "V"

    osc = OSCSkeletonSink()
    osc.close()
    osc._sock = _Wire()
    osc.publish(_frame(mirrored))
    got = np.array([struct.unpack(">fff", p[-12:]) for p in osc._sock.sent])
    # Unity is left-handed like the room frame, so a true pose is a pure rotation of it: a half turn about Y
    want = room[[j for _, j in OSCSkeletonSink.DEFAULT_MAP]] * [-1, 1, -1]
    assert got == pytest.approx(want, abs=1e-5)


def test_multikinect_cli_opens_and_feeds_the_bridge(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Run the CLI's own multi-Kinect function with fake cameras: a wrong bridge argument used to end it at once."""
    import kononect.multikonnect.kinect_sync as mk_sync
    import kononect.multikonnect.rig as mk_rig
    import kononect.multikonnect.sources as mk_src

    frame = _frame(False, "feet")
    seen: list[dict] = []
    tag = f"Local\\kn_test_mk_{os.getpid()}"

    class Node:
        def __init__(self, **_kw) -> None:
            self.camera = types.SimpleNamespace(get_latest=lambda: types.SimpleNamespace(rgb_fps=60.0, depth_fps=55.0))

    class Rig:
        def __init__(self, nodes, calibration=None) -> None: ...
        def __enter__(self): return self
        def __exit__(self, *_a) -> None: ...
        def grab_sync(self): return None

    class Sync:
        active_mode = "none"
        def __init__(self, *_a, **_kw) -> None: ...
        def start(self) -> None: ...
        def stop(self) -> None: ...

    class Tracker:
        active_backend_display = "fake"
        last_cloud_fit_report = None
        def __init__(self, *_a, **_kw) -> None: ...
        def trigger_recalibrate(self) -> None: ...
        def close(self) -> None: ...

        def predict(self, _now):
            snap = ab.read_amethyst_shm_snapshot(tag)
            if snap is not None:
                seen.append(snap)
            return frame

    monkeypatch.setattr(mk_src, "KinectNode", Node)
    monkeypatch.setattr(mk_rig, "MultikonnectRig", Rig)
    monkeypatch.setattr(mk_rig, "MultikonnectTracker", Tracker)
    monkeypatch.setattr(mk_sync, "MultiKinectSyncCoordinator", Sync)
    monkeypatch.setattr(k120.Path, "home", classmethod(lambda _cls: tmp_path))
    args = k120.build_arg_parser().parse_args(["--amethyst", "--shm-name", tag, "--benchmark", "0.3"])
    rc = k120._run_multikinect_120hz(
        args, [{"bus": 1}, {"bus": 2}], quality="balanced", eff_gpu_arg="auto", eff_device_id=0, udp_port=0
    )
    assert rc == 0
    tracked = [s for s in seen if s["skeleton_tracked"]]
    assert tracked and tracked[-1]["tracking_detail"] == "feet"
    left, right = (tracked[-1]["joints"][ROLE[r]]["pos"][0] for r in (LEFT_FOOT, RIGHT_FOOT))
    assert left < right, "someone facing the Kinect has their left foot on Kinect -X (sensor right)"


# ----------------------------------------------------------------------------------------------- lead and jitter
_PHASE = np.linspace(0.0, 6.0, 20)[:, None]


def _still(_t: float) -> np.ndarray:
    return np.tile([0.0, 0.5, 2.0], (20, 1))


def _swing(amp: float, hz: float = 1.0):
    return lambda t: np.array([0.0, 0.5, 2.0]) + amp * np.sin(2 * np.pi * hz * t + _PHASE) * np.array([1.0, 0.3, 0.5])


def _simulate(motion, pose_hz: float, lead_s: float, noise_m: float = 0.004, seconds: float = 8.0):
    """120 Hz output of the real publisher behind a modelled tracker (alpha-beta filter, 30 ms old pictures)."""
    rng = np.random.default_rng(0)
    dt, pos, vel, due = 1.0 / pose_hz, motion(0.0).copy(), np.zeros((20, 3)), 0.0
    f32 = np.float32

    def snap(t: float) -> Skeleton3DFrame:
        return Skeleton3DFrame(
            timestamp=100.0 + t, joints_3d=pos.astype(f32), joints_vel=vel.astype(f32), joints_2d=np.zeros((20, 2), f32),
            confidence=np.ones(20, f32), states=["VISIBLE"] * 20, occluded_time=np.zeros(20, f32),
            uncertainty_m=np.zeros(20, f32), torso_z=2.0, recommended_range="near", active=True,
        )

    buf = k120.LockFreeSkeletonBuffer(snap(0.0), realtime_sync=True)
    out, true = [], []
    for i in range(int(seconds * 120)):
        t = i / 120.0
        if t >= due:
            pred = pos + vel * dt
            inn = motion(t - 0.030) + rng.normal(0.0, 1.0, (20, 3)) * noise_m - pred
            pos, vel = pred + 0.55 * inn, vel + 0.25 * inn / dt
            buf.publish(snap(t), lead_s=lead_s)
            due += dt
        out.append(buf.rollout_at(100.0 + t)[0].joints_3d.astype(np.float64))
        true.append(motion(t))
    return np.array(out)[120:], np.array(true)[120:]


def _shake_mm(y: np.ndarray) -> float:
    """RMS content above ~4 Hz: residual to a sliding 0.25 s quadratic."""
    n = 31
    u = np.arange(n) - n // 2
    w = np.linalg.pinv(np.c_[np.ones(n), u, u * u])[0]
    smooth = np.apply_along_axis(lambda c: np.convolve(c, w[::-1], "valid"), 0, y)
    return float(np.sqrt(((y[n // 2 : n // 2 + len(smooth)] - smooth) ** 2).mean()) * 1e3)


def _error_mm(out: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(((out - true) ** 2).sum(-1).mean()) * 1e3)


@pytest.mark.parametrize("pose_hz", [110.0, 55.0, 30.0])
def test_lead_does_not_amplify_noise(pose_hz: float) -> None:
    # Standing still, the lead must add nothing. v4.2.0 at 110/55 Hz: 5.3/3.3 mm with the lead, 2.6/2.3 mm without.
    still_lead, still_none = (_shake_mm(_simulate(_still, pose_hz, s)[0]) for s in (0.036, 0.0))
    assert still_lead <= 1.05 * still_none + 0.02
    # Moving at 0.5 m/s it may add at most ~1 mm (v4.2.0: +6.1 mm at 110 Hz, +2.1 mm at 55 Hz)
    move_lead, move_none = (_shake_mm(_simulate(_swing(0.08), pose_hz, s)[0]) for s in (0.036, 0.0))
    assert move_lead <= move_none + 1.2


@pytest.mark.parametrize("pose_hz", [110.0, 55.0])
def test_fast_motion_is_led_without_stepping_at_each_pose(pose_hz: float) -> None:
    """1.5 m/s: the lead must still remove latency, and noise-free input must not come out as a staircase."""
    led, true = _simulate(_swing(0.24), pose_hz, 0.036)
    bare, _ = _simulate(_swing(0.24), pose_hz, 0.0)
    assert _error_mm(led, true) < 0.75 * _error_mm(bare, true)
    clean, _ = _simulate(_swing(0.24), pose_hz, 0.036, noise_m=0.0)
    assert _shake_mm(clean) < 3.5  # v4.2.0 at 55 Hz: 6.4 mm


def test_quick_small_movements_survive() -> None:
    """A 1.5 cm tap at 4 Hz keeps its full size: only the prediction is smoothed, never the position."""
    out, true = _simulate(_swing(0.015, 4.0), 55.0, 0.036, noise_m=0.0)
    bare, _ = _simulate(_swing(0.015, 4.0), 55.0, 0.0, noise_m=0.0)
    assert out[:, :, 0].std() > 0.97 * bare[:, :, 0].std()
    assert out[:, :, 0].std() > 0.90 * true[:, :, 0].std()


def test_overdue_pose_fades_out_instead_of_freezing() -> None:
    vel = np.zeros((20, 3), np.float32)
    vel[:, 0] = 1.0
    buf = k120.LockFreeSkeletonBuffer(_frame(False))
    x0 = float(_frame(False).joints_3d[9, 0])
    for i in range(12):
        sk = dataclasses.replace(_frame(False), timestamp=20.0 + i / 55.0, joints_vel=vel)
        sk.joints_3d[:, 0] += i / 55.0
        buf.publish(sk, lead_s=0.036)
    t_last, x_last = 20.0 + 11 / 55.0, x0 + 11 / 55.0
    x = np.array([float(buf.rollout_at(t_last + a / 1000.0)[0].joints_3d[9, 0]) - x_last for a in range(20, 600, 2)])
    speed = np.diff(x) / 0.002
    assert np.abs(np.diff(speed)).max() < 0.10, "velocity jumps while coasting"
    assert abs(speed[-1]) < 1e-2 and 0.03 < x[-1] < 0.07


def test_stopped_camera_is_not_tracked_forever() -> None:
    sk = _frame(False)
    buf = k120.LockFreeSkeletonBuffer(sk)
    buf.publish(sk, lead_s=0.03)
    assert buf.rollout_at(sk.timestamp + 0.5)[0].active
    assert not buf.rollout_at(sk.timestamp + 1.5)[0].active


# ----------------------------------------------------------------------------------- Studio's skeleton for Amethyst
def _tag(name: str) -> str:
    return f"Local\\kn_test_{name}_{os.getpid()}"


def test_bridge_states_which_moment_the_joints_describe() -> None:
    bridge = ab.AmethystSharedMemoryBridge(_tag("time"))
    try:
        bridge.publish(dataclasses.replace(_frame(False), timestamp=1234.56789))
        snap = ab.read_amethyst_shm_snapshot(bridge.shm_name)
    finally:
        bridge.close()
    assert snap["pose_time"] == pytest.approx(1234.56789, abs=1e-6)
    assert snap["producer_pid"] == os.getpid()


@pytest.mark.parametrize("mirrored", [True, False])
def test_studio_skeleton_reaches_amethyst(mirrored: bool) -> None:
    stream = AmethystStream(shm_name=_tag("studio"))
    try:
        # As in Studio's worker: the frame itself does not say that its picture was mirrored
        stream.publish(dataclasses.replace(_frame(mirrored), source_mirrored=False), mirrored=mirrored)
        snap = ab.read_amethyst_shm_snapshot(_tag("studio"))
    finally:
        stream.close()
    left = snap["joints"][ROLE[LEFT_FOOT]]["pos"]
    assert left == pytest.approx(tuple(_room([_BODY["l_ankle"]])[0] * [-1, 1, 1]), abs=1e-5)


def test_a_pose_aimed_ahead_is_not_led_twice() -> None:
    """The plugin moves joints from the stated moment to now, so a tracker's own look-ahead must be part of that moment."""
    # `lead` only brings the body model up to its time stamp; `ahead_s` goes beyond it
    tracker = types.SimpleNamespace(body=types.SimpleNamespace(lead=0.005, ahead_s=0.030))
    assert aimed_ahead_s(tracker) == pytest.approx(0.030)
    assert aimed_ahead_s(types.SimpleNamespace()) == 0.0
    stream = AmethystStream(shm_name=_tag("aim"))
    try:
        stream.publish(dataclasses.replace(_frame(False), timestamp=50.0), ahead_s=aimed_ahead_s(tracker))
        assert ab.read_amethyst_shm_snapshot(_tag("aim"))["pose_time"] == pytest.approx(50.030, abs=1e-6)
    finally:
        stream.close()


def test_studio_gives_way_to_the_separate_tracker() -> None:
    log: list[str] = []
    other = ab.AmethystSharedMemoryBridge(_tag("both"))
    other._pid = 1  # as if another process
    stream = AmethystStream(log.append, shm_name=_tag("both"))
    try:
        other.publish(_frame(False))
        before = ab.read_amethyst_shm_snapshot(_tag("both"))["seq"]
        stream.publish(_frame(False))
        assert ab.read_amethyst_shm_snapshot(_tag("both"))["seq"] == before, "overwrote a running tracker"
        # The other one starts later: Studio steps back and leaves its page alone
        other.close()
        stream._retry_at = 0.0
        stream._bridge = ab.AmethystSharedMemoryBridge(_tag("both"))
        late = ab.AmethystSharedMemoryBridge(_tag("both"))
        late._pid = 1
        late.publish(_frame(False))
        stream.publish(_frame(False))
        snap = ab.read_amethyst_shm_snapshot(_tag("both"))
        assert stream._bridge is None and snap["skeleton_tracked"] and snap["producer_pid"] == 1
        late.close()
    finally:
        stream.close()


def test_output_error_does_not_reach_the_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    log: list[str] = []
    stream = AmethystStream(log.append, shm_name=_tag("err"))
    monkeypatch.setattr(ab.AmethystSharedMemoryBridge, "publish", lambda *_a, **_k: 1 / 0)
    stream.publish(_frame(False))
    stream.publish(_frame(False))
    assert len([m for m in log if "failed" in m]) == 1
    stream.close()


def test_hands_and_toes_move_with_the_led_joints() -> None:
    sk = _frame(False)
    sk.joints_vel[:] = (1.0, 0.0, 0.0)
    buf = k120.LockFreeSkeletonBuffer(sk)
    buf.publish(sk, lead_s=0.030)
    out, _ = buf.rollout_at(sk.timestamp + 0.008)
    moved = float(out.joints_3d[J("l_wrist"), 0] - sk.joints_3d[J("l_wrist"), 0])
    assert moved > 0.025
    hand = WHOLEBODY_EXT_NAMES.index("l_hand")
    assert float(out.extra_3d[hand, 0] - sk.extra_3d[hand, 0]) == pytest.approx(moved, abs=1e-5)
    assert float(out.ultra_3d[1, 0] - sk.ultra_3d[1, 0]) == pytest.approx(moved, abs=1e-5)
    assert float(out.feet_3d[0, 0] - sk.feet_3d[0, 0]) > 0.025
