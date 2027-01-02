"""Changing a running v4 into v5 in volatile memory: every step in between must be safe. Simulator with the real image."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("firmware", "tests")]
pytest.importorskip("usb")
pytest.importorskip("libusb_package")

import kononect_ram as ram  # noqa: E402
import kononect_v5 as v5  # noqa: E402
from test_firmware_v5 import boot, command, images, lines_of, main_loop, needs_image, picture  # noqa: E402,F401


@needs_image
def test_v4_keeps_running_through_every_write(images):
    w4, w5 = (struct.unpack(f"<{len(i) // 2}H", i) for i in images)
    plan, sim = ram.plan_v4_to_v5(w4, w5), boot(images[0])
    reference = main_loop(boot(images[0]))
    for addr, old, new, what in plan:
        code = addr >= ram.CODE_BUS
        mem, a = (sim.code, (addr - ram.CODE_BUS) // 2) if code else (sim.ram, (addr - ram.DATA_BUS) // 2)
        assert a % 2 == 0 and (mem.get(a + 1, 0) << 16 | mem.get(a, 0)) == old, what
        mem[a], mem[a + 1] = new & 0xFFFF, new >> 16
        assert main_loop(sim) == reference, what                   # the main loop never stops for us
        assert not sim.sent, what
    assert all(sim.code[p] == w5[v5.CB + p] for p in range(0xCF54))
    picture(sim, 1)
    command(sim, v5.OP_SET_PACE, v5.pace_request(lines=1809.5))
    for n in range(2, 12):
        picture(sim, n)
        main_loop(sim)
    assert set(lines_of(sim)) == {1809, 1810}


@needs_image
def test_half_changed_jump_lands_on_the_detour(images):
    """When the upper half of the jump changes, the place it then leads to must already send the processor back to v4."""
    w4, w5 = (struct.unpack(f"<{len(i) // 2}H", i) for i in images)
    sim, upper = boot(images[0]), ram.CODE_BUS + 2 * (ram.LOOP_HOOK + 1)
    for addr, old, new, _ in ram.plan_v4_to_v5(w4, w5):
        if addr == upper:
            at = (new & 0xFF) << 8 | sim.code[ram.LOOP_HOOK] & 0xFF
            gate = (old & 0xFF) << 8 | sim.code[ram.LOOP_HOOK] & 0xFF
            assert [sim.code[at + k] for k in range(3)] == [0x2D00 | gate & 0xFF, 0x3D00 | gate >> 8, 0xBB0D]
            break
        mem, a = (sim.code, (addr - ram.CODE_BUS) // 2) if addr >= ram.CODE_BUS else (sim.ram, (addr - ram.DATA_BUS) // 2)
        mem[a], mem[a + 1] = new & 0xFFFF, new >> 16
    else:
        pytest.fail("the jump is never changed")


@needs_image
def test_only_program_and_data_memory_can_be_written(images):
    w4, w5 = (struct.unpack(f"<{len(i) // 2}H", i) for i in images)
    assert all(ram.DATA_BUS <= a < ram.CODE_BUS + 2 * 0xCF54 and a % 4 == 0 for a, *_ in ram.plan_v4_to_v5(w4, w5))
    unit = ram.Unit.__new__(ram.Unit)
    for bad in (0x2A001414, 0x2A004400, 0x22000000):
        with pytest.raises(ValueError):
            unit.write32(bad, 0)
