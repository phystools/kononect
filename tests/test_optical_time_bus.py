"""Messages over the projectors' on-times, with the timing errors and gaps a real camera has."""
from __future__ import annotations

import numpy as np
import pytest

from kononect.multikonnect.kinect_sync import compute_tdm_slot_windows
from kononect.multikonnect.optical_time_bus import START, STEP_UFRAMES, SYMBOLS, CycleOffset, Kind, Message, Receiver, Sender

CYCLE = 1024                # 128 ms


def _talk(jitter_ms: float, missing: float, cycles: int, shift: int = 777, seed: int = 0):
    w = compute_tdm_slot_windows(2, CYCLE, 32)[0]
    tx, rx, agree = Sender(1, w), Receiver(w, CYCLE), CycleOffset()
    g = np.random.default_rng(seed)
    got, agreed_at, wrong = [], None, 0
    for c in range(cycles):
        if c % SYMBOLS == 0:
            tx.put(Kind.TIME)
        on, off = tx.window_for(c)
        assert on == w[0] and w[0] < off <= w[1]                  # never on for longer than the slot allows
        if g.random() < missing:
            continue
        m = rx.edge(off + g.normal(0.0, jitter_ms * 8.0), c + shift)
        if m is not None:
            got.append(m)
            wrong += (m[0].counter + shift) % 16384 != m[1] % 16384
            if agree.note(*m) and agreed_at is None:
                agreed_at = c
    return got, wrong, agreed_at, agree


@pytest.mark.parametrize("m", [Message(0, Kind.TIME, 0), Message(7, Kind.ACK, 16383), Message(3, Kind.BEGIN, 4711)])
def test_every_message_comes_back(m):
    s = m.encode()
    assert len(s) == SYMBOLS and s[0] == START and Message.decode(s) == m


def test_a_damaged_message_is_noticed():
    s = Message(2, Kind.TIME, 1234).encode()
    for i in range(1, SYMBOLS):
        for other in range(4):
            if other != s[i]:
                assert Message.decode([*s[:i], other, *s[i + 1:]]) is None


@pytest.mark.parametrize("jitter_ms", [0.25, 0.5])
def test_two_kinects_agree_on_the_cycle_number(jitter_ms):
    got, wrong, at, agree = _talk(jitter_ms, 0.0, 400)
    assert wrong == 0 and len(got) >= (25 if jitter_ms < 0.3 else 5)
    assert agree.offset == (-777) % 16384
    assert at is not None and at * 0.128 < 30.0


def test_pictures_go_missing():
    got, wrong, at, _ = _talk(0.25, 0.12, 1500, seed=3)
    assert len(got) >= 15 and wrong <= len(got) // 20 and at is not None


def test_the_step_is_wide_enough_for_the_measured_precision():
    assert STEP_UFRAMES / 8.0 >= 4 * 0.5
