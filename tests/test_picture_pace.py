"""Depth pictures in step with color pictures, and the true age of a picture."""
from __future__ import annotations

from collections import deque
import struct
import threading

import numpy as np
import pytest

import kinect_turbo_capture as ktc
from kononect.multikonnect.picture_pace import LINE_S, PicturePace

COLOR_S = 0.032833


@pytest.mark.parametrize("fractions", [True, False])
@pytest.mark.parametrize("start", [0.001, 0.012, 0.0165, 0.031])
def test_depth_comes_into_step_and_stays(start, fractions):
    g, p = np.random.default_rng(2), PicturePace(1920)
    crystal = 1.0 + 40e-6                                          # both sensors share it; the PC's clock differs
    t_d, lines, since, errors, steps = start, 1920.0, 0.0, [], []
    for i in range(4000):                                          # depth pictures
        whole = int(lines) + (g.random() < lines % 1.0)            # firmware v5 mixes; without it, `lines` is whole
        period = (whole + 1) * LINE_S * crystal
        t_d += period
        since += period
        if since > 0.25:
            c = np.floor(t_d / (COLOR_S * crystal)) * COLOR_S * crystal
            new = p.update(c + g.normal(0, 3e-4), COLOR_S * (1 + g.normal(0, 2e-6)), t_d + g.normal(0, 3e-4), period, since)
            steps.append(abs(new - lines))
            lines, since = (new if fractions else float(p.whole(new))), 0.0
        if i > 1000:
            errors.append((t_d / (COLOR_S * crystal) + 0.5) % 1.0 - 0.5)
    assert p.ratio == (1, 1)
    assert np.abs(errors).max() * COLOR_S < 0.001
    assert 1784 <= lines <= 1834                                   # exposure hardly changes


def test_wrong_crystal_leaves_no_offset():
    """A line that takes 200 ppm longer than assumed: without learning, depth would stay 0.8 ms late."""
    p, true_line, t, lines, since = PicturePace(1920), LINE_S * (1 + 200e-6), 0.004, 1920.0, 0.0
    for _ in range(6000):
        period = (lines + 1) * true_line
        t += period
        since += period
        if since > 0.25:
            lines, since = p.update(np.floor(t / COLOR_S) * COLOR_S, COLOR_S, t, period, since), 0.0
    assert abs((t / COLOR_S + 0.5) % 1.0 - 0.5) * COLOR_S < 2e-5
    assert p._crystal == pytest.approx(-200e-6 * COLOR_S / LINE_S, abs=0.02)


@pytest.mark.parametrize("lines, color, ratio", [(1920, 0.0328, (1, 1)), (1000, 0.0164, None), (1280, 0.0246, (1, 1)), (1280, 0.0328, (3, 2)), (1000, 0.0328, None)])
def test_ratio_follows_the_chosen_exposure(lines, color, ratio):
    p = PicturePace(lines)
    got = p.update(0.0, color, 0.004, color, 0.25)
    assert p.ratio == ratio and (got is None) == (ratio is None)
    if got is not None:
        assert 0.75 < got / lines < 1.35 and got > 976


class _Bench:
    def __init__(self):
        self.sent = []

    def send_cmd(self, op, payload=b"", *a, **k):
        self.sent.append((op, payload))
        return 0, b""


def _capture(version: int) -> tuple[ktc.KinectTurboCapture, _Bench]:
    c = ktc.KinectTurboCapture()
    c._b, c.debug_unlocked, c.stock_mode, c.fw_multisync_version = _Bench(), True, False, version
    c.stream_rgb = c.stream_depth = True
    c.range_mode = "normal"
    c.ir_exposure_mode, c.rgb_frame_lines, c._rgb_fps, c._depth_fps = "max_signal", 500, 1 / COLOR_S, 1 / 0.034852
    return c, c._b


def _ends(now):
    return {0x81: {"ts_win": deque(now - 0.004 - COLOR_S * np.arange(29, -1, -1))}, 0x82: {"ts_win": deque(now - 0.011 - 0.034852 * np.arange(29, -1, -1))}}


def test_off_by_default_with_older_firmware():
    c, b = _capture(4)
    c._keep_in_step(_ends(100.0), 100.0)
    assert c.depth_in_step is None and not b.sent


def test_on_by_default_with_v5_and_by_the_chips_clock():
    c, b = _capture(5)
    ends = _ends(100.0)
    ends[0x82]["at_win"] = deque(np.array(ends[0x82]["ts_win"]) + 0.004)      # steadier than the arrival
    c._keep_in_step(ends, 100.0)
    later = c._pace.error_s
    c2, _ = _capture(5)
    c2._keep_in_step(_ends(100.0), 100.0)
    assert b.sent and abs((later - c2._pace.error_s + COLOR_S / 2) % COLOR_S - COLOR_S / 2 - 0.004) < 1e-6
    c3, b3 = _capture(5)
    c3.depth_in_step = False
    c3._keep_in_step(_ends(100.0), 100.0)
    assert not b3.sent


@pytest.mark.parametrize("version", [4, 5])
def test_commands_for_old_and_new_firmware(version):
    c, b = _capture(version)
    c.depth_in_step = True
    c._keep_in_step(_ends(100.0), 100.0)
    op, payload = b.sent[-1]
    if version == 5:
        stamp, pace, whole, fraction, *_ = struct.unpack("<8H", payload)
        assert op == ktc.FW_SET_PACE and stamp == pace == 1
        lines = whole + fraction / 65536
    else:
        bus, dev, reg, hi, lo = struct.unpack("<5H", payload)
        assert op == 0x0A and (bus, dev, reg) == (0, 0x5D, 0x09)
        lines = hi << 8 | lo
    assert abs(lines - (COLOR_S / LINE_S - 1)) <= 25
    c.depth_in_step = False                                        # switched off: the chosen exposure comes back
    c._keep_in_step(_ends(101.0), 101.0)
    if version == 5:
        assert b.sent[-1] == (ktc.FW_SET_PACE, struct.pack("<8H", 1, 2, 1920, 0, 0, 0, 0, 0))      # once, then no more
    else:
        assert struct.unpack("<5H", b.sent[-1][1]) == (0, 0x5D, 0x09, 1920 >> 8, 1920 & 255)
    n = len(b.sent)
    c._keep_in_step(_ends(102.0), 102.0)
    assert len(b.sent) == n


def test_age_of_a_picture():
    """Long exposure: the middle of a depth picture is 26 ms before its arrival, not half a period."""
    c, _ = _capture(4)
    t = c._picture_timing()
    assert t["depth_age_s"] == pytest.approx(0.0088 + 0.0174, abs=5e-4) and t["depth_readout_s"] == pytest.approx(0.0177, abs=5e-4)
    assert t["rgb_readout_s"] == pytest.approx(0.0315, abs=3e-4)
    c.ir_exposure_mode, c._depth_fps = "turbo", 55.1
    assert c._picture_timing()["depth_age_s"] == pytest.approx(0.0088 + 0.0091, abs=5e-4)
    pkt = c.get_latest()
    assert pkt.depth_age_s > 0 and threading.active_count() >= 1


def test_v5_stamps_are_understood():
    c, _ = _capture(5)
    st, g, got = {"magic_hi": 0x70, "lost": 0}, np.random.default_rng(1), []
    for i in range(600):
        t = 50.0 + i * 0.0329
        raw = struct.pack("<HH", int(t * 8000) & 0x3FFF, i & 0xFFFF)
        s = c._stamp(raw, t + 0.004 + g.exponential(0.002), st)
        if i > 100:
            assert s is not None
            got.append(s - t)
    assert np.std(got) < 2e-4
