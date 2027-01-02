"""Sleeping instead of asking the GPU all the time must not make anything later."""
from __future__ import annotations

import time

import numpy as np

from kononect import gpu_nap
from kononect.gpu_nap import GpuNap


def test_sleeps_most_of_the_time_and_is_hardly_late() -> None:
    nap, rng, late, asked = GpuNap(), np.random.default_rng(0), [], []
    for i in range(120):
        t0 = time.perf_counter()
        end = t0 + 0.010 + float(rng.uniform(-0.0003, 0.0003)) - (0.003 if i >= 80 else 0.0)        # from then on the work is less
        before = nap.sleep("net", t0)
        a = time.perf_counter()
        while time.perf_counter() < end:
            pass
        nap.woke_up("net", t0, before)
        late.append(time.perf_counter() - end)
        asked.append(time.perf_counter() - a)
    assert np.median(asked[10:80]) < 0.005                       # of 10 ms
    assert np.median(late[10:80]) < 0.0005
    assert np.median(late[85:]) < 0.0015                         # it has noticed


def test_waking_up_late_does_not_make_it_sleep_longer(monkeypatch) -> None:
    """A busy computer: every sleep lasts 5 ms too long and every question to the driver takes 1 ms. The GPU needs 8 ms."""
    clock, slept = [0.0], []

    def sleep(s: float) -> None:
        slept.append(s)
        clock[0] += s + 0.005

    monkeypatch.setattr(gpu_nap.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(gpu_nap.time, "sleep", sleep)
    nap = GpuNap()
    for _ in range(3000):
        t0 = clock[0]
        before = nap.sleep("net", t0)
        clock[0] = max(clock[0] + 0.001, t0 + 0.008)
        nap.woke_up("net", t0, before)
        clock[0] += 0.004
    assert slept and max(slept) < 0.008


def test_one_slow_moment_is_not_held_against_the_gpu(monkeypatch) -> None:
    clock, took = [0.0], []
    monkeypatch.setattr(gpu_nap.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(gpu_nap.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    nap = GpuNap()
    for i in range(400):
        t0, gpu = clock[0], 0.200 if 100 <= i < 140 else 0.008
        before = nap.sleep("net", t0)
        clock[0] = max(clock[0] + 0.00002, t0 + gpu)
        nap.woke_up("net", t0, before)
        took.append(clock[0] - t0 - gpu)
    assert max(took) < 0.006                                     # the longest sleep, not 200 ms
