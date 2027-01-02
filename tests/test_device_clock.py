"""Learning a camera's own clock from packets that arrive late by varying amounts."""
from __future__ import annotations

import numpy as np
import pytest

from kononect.multikonnect.device_clock import DeviceClock, FrameRhythm


def _play(rate: float, start: int, seconds: float = 8.0, restart_at: float | None = None, junk: bool = False) -> tuple[DeviceClock, list[float], list[float]]:
    g = np.random.default_rng(0)
    c = DeviceClock()
    err, naive = [], []
    for i in range(int(seconds * 85)):
        t = i / 85.0
        late = 0.0004 + g.exponential(0.003) + (0.02 if g.random() < 0.05 else 0.0)
        ticks = int(start + rate * (t if restart_at is None or t < restart_at else t - restart_at)) % (1 << 32)
        got = c.observe(int(g.integers(0, 1 << 32)) if junk else ticks, 500.0 + t + late)
        if got is not None and t > 4.0:
            err.append(got - (500.0 + t))
            naive.append(late)
    return c, err, naive


@pytest.mark.parametrize("rate", [60e6, 27e6, 1000.0])
def test_recovers_the_time_within_half_a_millisecond(rate):
    c, err, naive = _play(rate, 12345)
    assert c.valid and c.rate == pytest.approx(rate, rel=1e-3)
    assert np.std(err) < 5e-4 + 1.0 / rate < 0.5 * np.std(naive)
    assert abs(np.median(err)) < 1.5e-3


def test_survives_the_counter_running_over():
    c, err, _ = _play(60e6, (1 << 32) - int(60e6 * 5.0))
    assert c.valid and np.abs(err).max() < 2e-3


def test_values_that_are_no_clock_change_nothing():
    c, err, _ = _play(60e6, 0, junk=True)
    assert not c.valid or len(err) < 20


def test_starts_over_when_the_camera_does():
    c, err, _ = _play(60e6, 999, seconds=16.0, restart_at=8.0)
    assert c.valid and np.abs(err[-100:]).max() < 2e-3


def test_color_and_depth_packets_may_come_in_mixed_order():
    c = DeviceClock()
    last = None
    for i in range(700):
        t = i / 85.0
        late = 0.004 if i % 2 else 0.0005
        last = c.observe(int(60e6 * (t - (0.006 if i % 2 else 0.0))) + 10**9, 10.0 + t + late)
    assert c.valid and last is not None


def test_single_wrong_stamps_have_no_say():
    """Measured on a Kinect: about one stamp in a hundred is 8 ms ahead, and once the whole clock jumped by 3 ms."""
    c, g, err = DeviceClock(), np.random.default_rng(3), []
    for i in range(1500):
        t = i / 25.0
        wrong = g.random() < 0.012
        ticks = int(100.8e6 * (t + (0.003 if t > 3.0 else 0.0) + (0.0082 if wrong else 0.0)))
        got = c.observe(ticks % (1 << 32), 50.0 + t + 0.0002 + g.exponential(0.0005))
        if t > 20.0 and got is not None:
            err.append(got - 50.0 - t)
    assert c.valid and len(err) > 950 and np.ptp(err) < 1e-3


def _packet(kind: int, seq: int, ticks: int, payload: bytes) -> bytes:
    n = 12 + len(payload)
    return b"RB" + bytes([0, kind, 0, seq & 0xFF, n >> 8, n & 0xFF]) + (ticks % (1 << 32)).to_bytes(4, "little") + payload


@pytest.mark.parametrize("fps, stamped", [(30.0, True), (55.0, False)])
def test_kinect_frames_get_the_chips_time(fps, stamped):
    """Feed the real packet reader: USB delays must not show in the frames' times. Depth frames carry no stamp."""
    from collections import deque

    ktc = pytest.importorskip("kinect_turbo_capture")
    cap = ktc.KinectTurboCapture.__new__(ktc.KinectTurboCapture)
    got = []
    cap.depth_height, cap.rgb_height, cap.rgb_width = 480, 480, 640
    cap._chip_clock, cap.fw_multisync_version = None, 4
    cap._led_ctrl = None
    cap._submit = None
    stamps = []

    def submit(ep, st, now):                                        # the part of `_submit_frame_buf` that decides the time
        stamps.append((st.get("sof_at"), now))
        st["ts_win"].append(now)
        st["cur"] = bytearray()

    cap._submit_frame_buf = submit
    st = {"cur": bytearray(), "carry": bytearray(), "in_f": False, "last_seq": -1, "xfers": 0, "lost": 0, "ts_win": deque(maxlen=30), "magic_hi": 0x70}
    g = np.random.default_rng(1)
    seq = 0
    now = 0.0
    for i in range(1000):
        t = i / fps
        now = max(now, 100.0 + t + 0.0005 + g.exponential(0.003))
        ticks = int(100.8e6 * t) + 77 if stamped else 0
        for kind in (0x71, 0x72, 0x75):
            cap._feed_rb_bytes(0x82, st, _packet(kind, seq, ticks, b"x" * 32), now)
            seq += 1
        got.append(100.0 + t)
    stamps, got = stamps[500:], got[500:]                           # once the clock is understood
    err = [s - g_ for (s, _), g_ in zip(stamps, got) if s is not None]
    assert len(err) > 490                                           # stamped or not
    assert np.std(err) < 3e-4 and np.std([n - g_ for (_, n), g_ in zip(stamps, got)]) > 1.5e-3


def test_pictures_without_a_stamp_are_timed_by_their_number():
    g, r, err, late = np.random.default_rng(2), FrameRhythm(), [], []
    t, arrived, lost = 0.0, 0.0, 0
    for i in range(3000):
        t += 0.034852 if i < 1500 else 0.018                        # the frame rate changes on the way
        if i in (700, 701, 702):
            lost = 9
            continue
        arrived = max(arrived, t + 0.0002 + g.exponential(0.001))
        got = r.began(arrived, lost)
        if got is not None:
            err.append((i, got - t))
            late.append(arrived - t)
    before, after = ([e for i, e in err if a < i < b] for a, b in ((200, 1500), (2300, 3000)))
    assert len(before) > 1250 and len(after) > 680
    assert np.std(before) < 1.5e-4 and np.std(after) < 1.5e-4 and np.std(late) > 5e-4


def test_the_steady_time_reaches_the_consumers():
    """Through the real hand-over: what the decoder is given, not only what was calculated."""
    import threading
    from collections import deque

    ktc = pytest.importorskip("kinect_turbo_capture")
    cap = ktc.KinectTurboCapture.__new__(ktc.KinectTurboCapture)
    cap.depth_height, cap.rgb_height, cap.rgb_width = 480, 480, 640
    cap.fw_multisync_version = 4
    cap._chip_clock = cap._led_ctrl = cap._pending_rgb = cap._pending_depth = None
    cap._decode_cond = threading.Condition()
    cap._free_rgb_bufs, cap._free_dep_bufs, cap._came_at = [], [], {}
    st = {"cur": bytearray(), "carry": bytearray(), "in_f": False, "last_seq": -1, "xfers": 0, "lost": 0, "ts_win": deque(maxlen=30), "magic_hi": 0x80}
    g, given, arrived, seq = np.random.default_rng(4), [], [], 0
    for i in range(900):
        t = i * 0.032833
        for kind, after in ((0x81, 0.0), (0x82, 0.010), (0x85, 0.021)):
            now = 100.0 + t + after + 0.0002 + g.exponential(0.0012)
            cap._feed_rb_bytes(0x81, st, _packet(kind, seq, int(100.8e6 * t) + 77, b"x" * 32), now)
            seq += 1
        given.append(cap._pending_rgb[1] - t)
        arrived.append(now - t)
    assert np.std(given[400:]) < 2.5e-4 < 8e-4 < np.std(arrived[400:])
    assert abs(np.median(given[400:]) - np.median(arrived[400:])) < 1e-3   # the same meaning as before, only steady
