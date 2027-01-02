"""The Kinect v2 decoder on simulated raw pictures. There was no sensor: these check the mathematics, not the hardware."""
from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from kononect.kinect_v2 import (
    _EMITTER_M, _PERIOD, FOOTER_BYTES, HEIGHT, IMAGE_BYTES, LOOKUP, RAW_BYTES, UNIT_M, WIDTH, DepthDecoder, FrameAssembler, Lens, PhaseLock, phase_offsets, timing_command,
)

LENS = Lens(365.5, 365.5, 257.0, 205.0, 0.09, -0.27, 0.09)


def offsets_response() -> bytes:
    """Calibration page with the start phases, smooth over the picture like a real one."""
    u, v = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    out = [np.array([32, 0, 0, WIDTH * HEIGHT * 2, 0, 0, 0, 0], "<u4").tobytes()]
    for base in (0x2C9A, 0x08EC, 0x42E8):
        t = (base + 300 * np.sin(u / 200) + 200 * np.cos(v / 150)).astype("<u2")
        out += [b"\0\0", t.tobytes(), b"\0\0"]
    return b"".join(out)


def simulate(z: np.ndarray, light: np.ndarray, offsets: np.ndarray, noise: float = 0.0, seed: int = 0) -> bytes:
    """Raw frame of a scene with depth `z` (m) and brightness `light`."""
    g = np.random.default_rng(seed)
    x, y = LENS.rays()
    slant = np.sqrt(x**2 + y**2 + 1.0)
    # way w there and back: z = w^2 / (2 (w slant - x L))  ->  w^2 - 2 z slant w + 2 z x L = 0
    way = z * slant + np.sqrt((z * slant) ** 2 - 2.0 * z * x * _EMITTER_M)
    units = way / (2.0 * UNIT_M)
    order = np.argsort(LOOKUP[:1024])
    codes = np.zeros((10, HEIGHT, WIDTH), np.uint16)
    for f in range(3):
        for k in range(3):
            m = light * np.cos(2 * math.pi * units / _PERIOD[f] - offsets[f] + k * 2 * math.pi / 3) + g.normal(0, 1, z.shape) * noise
            c = order[np.clip(np.searchsorted(LOOKUP[:1024][order], np.abs(m)), 0, 1023)]
            codes[3 * f + k] = np.where((m < 0) & (c > 0), c + 1024, c)
    out = np.zeros((10, HEIGHT, WIDTH * 11), np.uint8)
    rows = np.where(np.arange(HEIGHT) < 212, np.arange(HEIGHT), 635 - np.arange(HEIGHT))
    place = ((np.arange(WIDTH) >> 2) + ((np.arange(WIDTH) & 3) << 7)) * 11
    for b in range(11):
        out[:, rows[:, None], place[None, :] + b] = (codes >> b) & 1
    return np.packbits(out, axis=-1, bitorder="little").tobytes()


@pytest.fixture(scope="module")
def decoder() -> DepthDecoder:
    return DepthDecoder(LENS, phase_offsets(offsets_response()))


def scene() -> tuple[np.ndarray, np.ndarray]:
    u, v = np.meshgrid(np.linspace(0, 1, WIDTH), np.linspace(0, 1, HEIGHT))
    z = 0.7 + 6.0 * u + 0.5 * v                                    # a slanted wall through the whole range
    return z, 1500.0 / (1.0 + z**2)


def test_depth_comes_back(decoder):
    z, light = scene()
    d, ir = decoder.decode(simulate(z, light, phase_offsets(offsets_response())))
    ok = d[:, 1:-1] > 0
    x, y = LENS.rays()
    assert ok[(z * np.sqrt(x**2 + y**2 + 1) < 7.8)[:, 1:-1]].mean() > 0.99       # the limit is 8 m along the ray
    assert np.abs(d - z)[:, 1:-1][ok].max() < 0.02
    assert np.corrcoef(ir[:, 1:-1].ravel(), light[:, 1:-1].ravel())[0, 1] > 0.99


def test_wrong_periods_are_rare_with_noise(decoder):
    z, light = scene()
    d, _ = decoder.decode(simulate(z, light, phase_offsets(offsets_response()), noise=8.0))
    near = (z < 4.5) & (d > 0)
    assert (d > 0)[z < 4.5].mean() > 0.9
    assert (np.abs(d - z)[near] > 0.3).mean() < 2e-3               # a wrong number of periods is off by 0.6 m or more
    assert np.median(np.abs(d - z)[near]) < 0.01


def test_nothing_is_made_up_without_light(decoder):
    z, _ = scene()
    d, _ = decoder.decode(simulate(z, np.zeros_like(z), phase_offsets(offsets_response()), noise=8.0))
    assert (d > 0).mean() < 0.02


def _transfers(raw: bytes, ticks: int, number: int):
    for i in range(10):
        data = raw[i * IMAGE_BYTES:(i + 1) * IMAGE_BYTES] + struct.pack("<6I", 0, 9, ticks, number, i, IMAGE_BYTES) + bytes(FOOTER_BYTES - 24)
        for a in range(0, len(data), 33792):
            yield data[a:a + 33792]


def test_frames_are_put_together_and_damaged_ones_dropped():
    a, g = FrameAssembler(), np.random.default_rng(0)
    raw = g.integers(0, 256, RAW_BYTES, np.uint8).tobytes()
    got = [r for t in _transfers(raw, 777, 5) if (r := a.feed(t)) is not None]
    assert got == [(raw, 777, 5)]
    parts = list(_transfers(raw, 778, 6))
    del parts[12]                                                  # lost on the way
    got = [r for t in parts for r in [a.feed(t)] if r is not None]
    a.feed(b"")
    got += [r for t in _transfers(raw, 779, 7) if (r := a.feed(t)) is not None]
    assert got == [(raw, 779, 7)] and a.incomplete == 1


def test_the_timing_command_has_the_known_layout():
    # libfreenect2's own example of this command, whose meaning it did not know
    assert timing_command(3, 0, 0x3840, 0x37) == struct.pack("<9I", 0x06022009, 3, 0, 0x46, 0, 0, 0x3840, 0x37, 0)
    with pytest.raises(ValueError):
        timing_command(0, longer=351)


@pytest.mark.parametrize("ppm, offset", [(40.0, 0.0), (-60.0, 16.0)])
def test_two_sensors_stay_together(ppm, offset):
    lock, g = PhaseLock(offset), np.random.default_rng(1)
    base = (32000 + lock.middle) / 960.0
    lead, follow, ticks, late = 0.0, 11.0, lock.middle, []
    for i in range(300):                                           # one correction per second
        lead += 30 * base
        follow += 30 * (32000 + ticks) / 960.0 * (1 + ppm * 1e-6)
        late.append((follow - lead - offset + base / 2) % base - base / 2)
        ticks = lock.update(lead + g.normal(0, 0.05), follow + g.normal(0, 0.05))
    assert np.abs(late[60:]).max() < 0.25                          # ms
