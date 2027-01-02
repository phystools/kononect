"""A Kinect that stutters, answers late or falls silent comes back by itself."""
from __future__ import annotations

import struct
import threading
import time
from typing import Any

import numpy as np
import pytest

import kinect_turbo_capture as ktc
from bench_stream import KinectIsoBench
from kononect.kinect_errors import diagnose_ps1080_protocol_error
from kononect.multikonnect.picture_pace import rhythm


def test_rhythm_counts_lost_pictures() -> None:
    n = np.array([0, 1, 2, 3, 5, 6, 7, 8, 11, 12, 13, 14, 15], dtype=float)
    at, per = rhythm(100.0 + n * 0.0328, 30)
    assert per == pytest.approx(0.0328, abs=1e-9) and at == pytest.approx(100.0 + 15 * 0.0328, abs=1e-9)


@pytest.mark.parametrize("times", [
    np.r_[np.arange(20) * 0.0328, 5.0],                          # one picture after a long pause: this ended the USB thread
    np.r_[np.arange(20) * 0.0328, 5.0, 5.0328, 5.0656],
    np.full(20, 3.0),                                            # all with the same time stamp
    np.array([1.0]),
])
def test_rhythm_says_nothing_rather_than_nonsense(times: np.ndarray) -> None:
    assert rhythm(times, 12) is None


class _Lib:
    """Answers every command, first with the answers in `late`."""

    def __init__(self, late: list[int]) -> None:
        self.late, self.queue = late, []

    def libusb_control_transfer(self, _h: Any, kind: int, _r: int, _v: int, _i: int, buf: Any, n: int, _t: int) -> int:
        if kind == 0x40:
            _, _, op, tag = struct.unpack_from("<2sHHH", bytes(buf[:n]), 0)
            self.queue = [struct.pack("<2sHHHH", b"RB", 1, op, (tag - k) & 0xFFFF, 0) for k in self.late] + [struct.pack("<2sHHHHH", b"RB", 2, op, tag, 0, 77)]
            self.late = []
            return n
        if not self.queue:
            return 0
        raw = self.queue.pop(0)
        buf[: len(raw)] = list(raw)
        return len(raw)


class _Busy(_Lib):
    """Like the chip: while an answer waits to be read, it ignores commands."""

    waiting = True

    def libusb_control_transfer(self, _h: Any, kind: int, *rest: Any) -> int:
        if kind == 0x40 and self.waiting:
            self.queue = [struct.pack("<2sHHHH", b"RB", 1, 0, 999, 0)]
            self.waiting = False
            return rest[4]
        return super().libusb_control_transfer(_h, kind, *rest)


def test_command_that_the_chip_ignored_is_sent_again() -> None:
    b = object.__new__(KinectIsoBench)
    b.lib, b.handle, b.tag = _Busy([]), 1, 9
    assert b.read_reg(5) == (0, 77)


def test_late_answers_to_earlier_commands_are_skipped() -> None:
    b = object.__new__(KinectIsoBench)
    b.lib, b.handle, b.tag = _Lib([3, 2, 1]), 1, 9
    assert b.read_reg(5) == (0, 77)
    assert b.read_reg(5) == (0, 77)


class _Bench:
    """Stands for one connection. `plan` tells how each new one behaves."""

    plan: list[str] = []
    made: list["_Bench"] = []

    def __init__(self, **kw: Any) -> None:
        self.kw, self.does, self.closed = kw, _Bench.plan.pop(0) if _Bench.plan else "works", False
        self.bus, self.address, self.port, self.sent = 5, 11 + len(_Bench.made), (5, 2, 1), []
        _Bench.made.append(self)

    def send_cmd(self, op: int, payload: bytes = b"") -> tuple[int, bytes]:
        self.sent.append(op)
        return 0, b""

    def write_reg(self, *_: int) -> int:
        return 0

    def close(self) -> None:
        self.closed = True


class _Capture(ktc.KinectTurboCapture):
    def _start_opened_device(self, b: Any) -> None:
        if b.does == "desync":
            raise diagnose_ps1080_protocol_error(0, reason="test")
        if b.does == "gone":
            raise OSError("unplugged")
        self._stop_evt.clear()
        self._stream_start_ts = time.perf_counter()
        self.fw_multisync_version, self.debug_unlocked = 0, False
        self._thread = threading.Thread(target=self._pictures, args=(b,), daemon=True)
        self._thread.start()

    def _pictures(self, b: Any) -> None:
        t0 = time.perf_counter()
        while not self._stop_evt.wait(0.01):
            if b.does == "dies" and time.perf_counter() - t0 > 0.1:
                return
            if b.does == "falls silent" and time.perf_counter() - t0 > 0.1:
                continue
            self._came_at.update({0x81: time.perf_counter(), 0x82: time.perf_counter()})

    def _wait_for_reenum(self, **_: Any) -> bool:
        return True


@pytest.mark.parametrize("first", ["dies", "falls silent"])
def test_silent_connection_is_opened_again(monkeypatch, first: str) -> None:
    monkeypatch.setattr(ktc, "KinectIsoBench", _Bench)
    monkeypatch.setattr(ktc, "_SILENCE_S", 0.3)
    _Bench.plan, _Bench.made = [first, "gone", "desync", "works"], []
    c = _Capture(indicate_modded_led=False, enable_microphone=False)
    c.start()
    try:
        end = time.time() + 8.0
        while c.restarts == 0 and time.time() < end:
            time.sleep(0.02)
        assert c.restarts == 1 and c.healing is None and c.last_error is None
        assert len(_Bench.made) == 4 and all(b.closed for b in _Bench.made[:3])
        assert all(b.kw["port"] == (5, 2, 1) and "address" not in b.kw for b in _Bench.made[1:])        # the same Kinect, whatever its address is now
        time.sleep(0.6)
        assert c.restarts == 1
        assert all(0x06 not in b.sent for b in _Bench.made)       # never restarts the chip by itself: that can take Windows down
    finally:
        c.stop()
    assert _Bench.made[-1].closed and not any(t.name == "KinectWatch" for t in threading.enumerate())


def test_connection_that_does_not_hold_gets_more_and_more_rest(monkeypatch) -> None:
    monkeypatch.setattr(ktc, "KinectIsoBench", _Bench)
    _Bench.plan, _Bench.made = ["dies"] * 50, []
    c = _Capture(indicate_modded_led=False, enable_microphone=False)
    c.start()
    try:
        time.sleep(5.0)
        assert 2 <= len(_Bench.made) <= 4                         # not one after the other: at once, then after 2 s, then after 4 s
    finally:
        t0 = time.perf_counter()
        c.stop()
    assert time.perf_counter() - t0 < 3.0
