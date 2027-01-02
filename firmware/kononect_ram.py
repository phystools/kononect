"""Look at, and change, the program a Kinect v1 (1473) is running, in its volatile memory. Flash is never written.

How: the PS1080's program memory lies on its bus at 0x20020000 + 2 * code address. The firmware itself writes there when it
loads an overlay (routine at 0xA98E of 5.1.4: word from flash, address 0x20020000 + 2 * 0xCF54 upward). The ordinary host
commands READ_AHB (0x14) and WRITE_AHB (0x15) reach the same place. Unplugging USB and power brings the flash version back.

    python kononect_ram.py --check              # read only: which firmware runs, and does memory match its image
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import libusb_package  # noqa: E402
import usb.util  # noqa: E402

import kononect_flasher as fl  # noqa: E402
import kononect_v5 as v5  # noqa: E402
from probe_ps1080 import PS1080Client  # noqa: E402

CODE_BUS = 0x20020000
CB = v5.CB


class Unit:
    def __init__(self, index: int = 0) -> None:
        devs = sorted((d for p in (0x02AE, 0x02BF) for d in libusb_package.find(find_all=True, idVendor=0x045E, idProduct=p)),
                      key=lambda d: (d.bus or 0, d.address or 0))
        if index >= len(devs):
            raise SystemExit(f"Kinect {index} not found; {len(devs)} connected")
        self.dev, self.count = devs[index], len(devs)
        self.name = f"bus {self.dev.bus} port {'.'.join(map(str, self.dev.port_numbers or ()))}"
        try:
            self.dev.get_active_configuration()
        except Exception:
            self.dev.set_configuration()
        usb.util.claim_interface(self.dev, 0)
        self.c = PS1080Client(self.dev)

    def cmd(self, op: int, payload: bytes = b"") -> bytes:
        err, body = self.c.send_cmd(op, payload)
        if err:
            raise RuntimeError(f"command 0x{op:02x} refused: {err}")
        return body

    def read32(self, addr: int) -> int:
        return struct.unpack("<I", self.cmd(0x14, struct.pack("<I", addr))[:4])[0]

    def write32(self, addr: int, value: int, mask: int = 0xFFFFFFFF) -> None:
        if not 0x20000000 <= addr < 0x20040000:
            raise ValueError("only program and data memory may be written here")
        self.cmd(0x15, struct.pack("<III", addr, value, mask))

    def bank_crc(self) -> dict[int, int]:
        raw, out = self.cmd(0x13, struct.pack("<H", 0)), {}
        for off in range(0, len(raw) // 22 * 22, 22):
            fid, _, _, _, _, crc, _, _ = struct.unpack_from("<HHIIIHHH", raw, off)
            out[fid] = crc
        return out

    def close(self) -> None:
        usb.util.release_interface(self.dev, 0)
        usb.util.dispose_resources(self.dev)


def images(stock: bytes) -> dict[str, tuple[int, ...]]:
    """Word lists of the versions that can be built from a stock Bank B."""
    v3 = fl.patch_stock_1473_to_bulk_3072_v3(stock)
    v4 = fl.patch_stock_1473_to_bulk_3072_v4_multisync(stock)
    o = {"stock": stock, "v3": v3, "v4": v4, "v5": v5.patch_v4_to_v5(v4)}
    return {k: struct.unpack(f"<{len(b) // 2}H", b) for k, b in o.items()}


DATA_BUS = 0x20000000
LOOP_HOOK = 0x4705


def plan_v4_to_v5(v4w: tuple[int, ...], v5w: tuple[int, ...]) -> list[tuple[int, int, int, str]]:
    """Writes (bus address, old, new double word, what) that turn the running v4 into v5 while its main loop runs.

    Depth must be off. The jump in the main loop is two words in two writes. Between them it leads to 0x34EE, the middle of a
    v5 command that is not in use yet; for that moment a detour back to v4's routine lies there.
    """
    mem = {("code", p): v4w[CB + p] for p in range(0xCF54)} | {("data", a): v4w[a + 2] for a in range(0x1A, CB - 2)}
    goal = {("code", p): v5w[CB + p] for p in range(0xCF54)} | {("data", a): v5w[a + 2] for a in range(0x1A, CB - 2)}
    out: list[tuple[int, int, int, str]] = []

    def put(space: str, words: dict[int, int], what: str) -> None:
        for lo in sorted({a & ~1 for a in words}):
            old = mem[space, lo + 1] << 16 | mem[space, lo]
            for a in (lo, lo + 1):
                mem[space, a] = words.get(a, mem[space, a])
            new = mem[space, lo + 1] << 16 | mem[space, lo]
            if new != old:
                out.append(((CODE_BUS if space == "code" else DATA_BUS) + 2 * lo, old, new, what))

    def target(w: dict, p: int) -> int:
        return (w["code", p + 1] & 0xFF) << 8 | w["code", p] & 0xFF

    gate, pace = target(mem, LOOP_HOOK), target(goal, LOOP_HOOK)
    between = pace & 0xFF00 | gate & 0xFF
    room = range(v5.ROOM, v5.ROOM + len(v5.assemble_v5()["code"][1]))
    detour = {between: 0x2D00 | gate & 0xFF, between + 1: 0x3D00 | gate >> 8, between + 2: 0xBB0D}
    entry, _ = v5.assemble_v5()["op_set"]
    if not all(p in room and (p > entry or goal["code", p] == x) for p, x in detour.items()):
        raise RuntimeError("no safe place for the detour")
    put("code", {v5.TEST_ENTRY: goal["code", v5.TEST_ENTRY]}, "close the test picture generator")
    put("data", {a: goal["data", a] for a in range(v5.PACE_BLK, v5.PACE_BLK + 16)}, "settings, all off")
    put("code", {p: detour.get(p, goal["code", p]) for p in room}, "v5 code")
    put("code", {LOOP_HOOK + 1: goal["code", LOOP_HOOK + 1]}, "main loop, upper half: to the detour")
    put("code", {LOOP_HOOK: goal["code", LOOP_HOOK]}, "main loop, lower half: to v5")
    put("code", {p: goal["code", p] for p in detour}, "v5 code in place of the detour")
    put("code", {p: goal["code", p] for p in range(v5.STAMP_HOOK, v5.STAMP_HOOK + 4)}, "header of depth pictures")
    put("data", {a: goal["data", a] for a in range(0x1A, CB - 2)}, "commands 0x12 and 0x18, version")
    if mem != goal:
        raise RuntimeError("the plan does not end at v5")
    return out


def load_v5(u: Unit, stock: bytes, log=print) -> None:
    """Turn the running v4 into v5. Stops at the first value that is not what it should be."""
    I = images(stock)
    plan = plan_v4_to_v5(I["v4"], I["v5"])
    if any(struct.unpack("<H", u.cmd(0x02, struct.pack("<H", p))[:2])[0] for p in (5, 6)):
        raise RuntimeError("a stream is on; close Studio first")
    known = {}
    for addr, old, new, what in plan:                       # everything as expected before anything is changed
        if addr not in known and (have := u.read32(addr)) != old:
            raise RuntimeError(f"0x{addr:08x} ({what}) holds 0x{have:08x}, not 0x{old:08x}: this is not a fresh v4. Nothing was changed")
        known[addr] = new
    last = None
    for addr, old, new, what in plan:
        if what != last:
            log(f"  {what}")
            last = what
        u.write32(addr, new)
        if (have := u.read32(addr)) != new:
            raise RuntimeError(f"0x{addr:08x} reads 0x{have:08x} after writing 0x{new:08x}. Unplug USB and power to get back to flash")
    log(f"{len(plan)} double words written and read back. In volatile memory only: unplugging brings back what is in flash")


def restore_v4(u: Unit, stock: bytes, log=print) -> None:
    """Any v5 back to v4 without unplugging. First the main loop leaves v5, by way of the same detour, then all else."""
    w = images(stock)["v4"]

    def put(space: str, words: dict[int, int]) -> None:
        for lo in sorted({a & ~1 for a in words}):
            bus = (CODE_BUS if space == "code" else DATA_BUS) + 2 * lo
            old = u.read32(bus)
            new = words.get(lo + 1, old >> 16) << 16 | words.get(lo, old & 0xFFFF)
            if new != old:
                u.write32(bus, new)
                if u.read32(bus) != new:
                    raise RuntimeError(f"0x{bus:08x} could not be written. Unplug USB and power")

    code = lambda pcs: {p: w[CB + p] for p in pcs}  # noqa: E731
    gate = (w[CB + LOOP_HOOK + 1] & 0xFF) << 8 | w[CB + LOOP_HOOK] & 0xFF
    hook = u.read32(CODE_BUS + 2 * (LOOP_HOOK & ~1)) >> 16, u.read32(CODE_BUS + 2 * (LOOP_HOOK + 1)) & 0xFFFF
    page = (hook[1] & 0xFF) << 8
    if page != gate & 0xFF00:
        between = page | gate & 0xFF
        if between + 2 >= v5.TEST_EXIT or between <= v5.ROOM:
            raise RuntimeError("unknown state. Unplug USB and power")
        put("code", {between: 0x2D00 | gate & 0xFF, between + 1: 0x3D00 | gate >> 8, between + 2: 0xBB0D})
        put("code", code([LOOP_HOOK]))
        put("code", code([LOOP_HOOK + 1]))
    put("code", code(range(v5.STAMP_HOOK, v5.STAMP_HOOK + 4)))
    put("code", code(range(v5.ROOM, v5.TEST_EXIT)))
    put("data", {a: w[a + 2] for r in (range(v5.PACE_BLK, v5.PACE_BLK + 16), range(0x2BC, 0x2C1), range(0x2DA, 0x2DF), [0x7EA]) for a in r})
    put("code", code([v5.TEST_ENTRY]))
    log("back on v4, still in volatile memory")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--stock", type=Path, required=True, help="your own stock Bank B (132,128 bytes)")
    ap.add_argument("--check", action="store_true", help="read only")
    ap.add_argument("--undo", action="store_true", help="v5 -> v4 in volatile memory")
    ap.add_argument("--load-v5", action="store_true", help="v4 -> v5 in volatile memory")
    a = ap.parse_args()
    stock, u = a.stock.read_bytes(), Unit(a.device)
    try:
        if a.undo:
            restore_v4(u, stock)
        if a.load_v5:
            load_v5(u, stock)
        I, pcs = images(stock), sorted({p & ~1 for r in (range(0, 0x120), range(0x3D0, 0x520), range(0x3080, 0x3088), range(0x3460, 0x3602), range(0x4704, 0x470A)) for p in r})
        have = {p: u.read32(CODE_BUS + 2 * p) for p in pcs}
        off = {k: sum(have[p] != (w[CB + p + 1] << 16 | w[CB + p]) for p in pcs) for k, w in I.items()}
        print(f"Kinect {a.device} ({u.name}) runs {min(off, key=off.get)}; differing double words: {off}")
        if min(off, key=off.get) == "v5":
            print("  settings:", v5.parse_pace(u.cmd(v5.OP_GET_PACE)))
    finally:
        u.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
