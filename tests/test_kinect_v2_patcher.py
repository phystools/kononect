"""Kinect v2 patcher: our routines run in a small ARM interpreter, never on a device.

The synthetic tests need no Microsoft file. The real-file tests run stock against patched and are skipped when the user's own
stock file is not there (set KINECT_V2_APP to point to it).
"""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "firmware"))
import kinect_v2_patcher as kp  # noqa: E402

STOCK_FILE = Path(os.environ.get("KINECT_V2_APP", ROOT.parent / "kinect_re/v2_firmware/fw_2.2/c0_3_SELA_APP.bin"))
RET = 0xFFFF0000
M32 = 0xFFFFFFFF
LOCKED = [0x200D5118, 0x200E824C, 0x200E825C]


class Arm:
    """ARM-state interpreter for the instructions these routines use. `hooks[address](cpu)` replaces a routine."""

    def __init__(self, image: bytes):
        self.mem: dict[int, int] = {}
        self.img, self.r, self.n, self.z, self.c, self.v = image, [0] * 16, 0, 0, 0, 0
        self.hooks, self.log, self.calls = {}, [], []

    def rd(self, a, size=4):
        a &= M32
        o = a - kp.BASE if a >= 0x2180 else a + 0x40                             # fast memory holds a copy of the image's first part
        if 0 <= o <= len(self.img) - size and not any(a + i in self.mem for i in range(size)):
            return int.from_bytes(self.img[o:o + size], "little")
        return sum((self.mem.get(a + i, self.img[o + i] if 0 <= o + i < len(self.img) else 0)) << 8 * i for i in range(size))

    def wr(self, a, v, size=4):
        for i in range(size):
            self.mem[(a + i) & M32] = v >> 8 * i & 255

    def block(self, a, data):
        for i, x in enumerate(data):
            self.mem[a + i] = x

    def call(self, pc, *args, limit=3_000_000):
        sp = 0x23FF0000
        self.r = [0] * 16
        for i, x in enumerate(args[:4]):
            self.r[i] = x & M32
        for i in range(4, 12):
            self.r[i] = 0xC0DE0000 + i
        for i, x in enumerate(args[4:]):
            self.wr(sp + 4 * i, x)
        self.r[13], self.r[14], self.r[15] = sp, RET, pc
        for _ in range(limit):
            p = self.r[15]
            if p == RET:
                assert self.r[13] == sp and self.r[4:12] == [0xC0DE0000 + i for i in range(4, 12)], "registers not preserved"
                return self.r[0]
            if p in self.hooks:
                self.calls.append((p, *self.r[:4]))
                x = self.hooks[p](self)
                self.r[1] = self.r[2] = self.r[3] = self.r[12] = 0xDEADBEEF      # a real call may destroy these
                if isinstance(x, tuple):
                    self.r[0], self.r[1] = x
                else:
                    self.r[0] = (x or 0) & M32
                self.r[15] = self.r[14]
                continue
            self.step(self.rd(p), p)
        raise AssertionError(f"no return, pc {self.r[15]:#x}")

    def ok(self, c):
        return [self.z, not self.z, self.c, not self.c, self.n, not self.n, self.v, not self.v, self.c and not self.z, not self.c or self.z,
                self.n == self.v, self.n != self.v, not self.z and self.n == self.v, self.z or self.n != self.v, True][c]

    def g(self, i, p):
        return (p + 8) & M32 if i == 15 else self.r[i]

    def shift(self, v, t, n, imm):
        if imm and n == 0:
            if t == 0:
                return v, self.c
            if t == 3:
                return self.c << 31 | v >> 1, v & 1
            n = 32
        if n == 0:
            return v, self.c
        if t == 0:
            return (v << n & M32, v >> (32 - n) & 1) if n <= 32 else (0, 0)
        if t == 1:
            return (v >> n, v >> (n - 1) & 1) if n <= 32 else (0, 0)
        if t == 2:
            s = v - (1 << 32) if v >> 31 else v
            n = min(n, 32)
            return s >> n & M32, s >> (n - 1) & 1
        n &= 31
        x = (v >> n | v << (32 - n)) & M32 if n else v
        return x, x >> 31

    def add(self, a, b, c, s):
        x = a + b + c
        y = x & M32
        if s:
            self.n, self.z, self.c, self.v = y >> 31, int(y == 0), x >> 32, (~(a ^ b) & (a ^ y)) >> 31 & 1
        return y

    def step(self, w, p):
        r = self.r
        r[15] = p + 4
        cc = w >> 28
        if cc == 15:
            assert w >> 20 in (0xF10, 0xF57), f"{w:08x} at {p:#x}"               # cps, barriers
            return
        if not self.ok(cc):
            return
        k = w >> 25 & 7
        rn, rd, rs, rm, s = w >> 16 & 15, w >> 12 & 15, w >> 8 & 15, w & 15, w >> 20 & 1
        if k == 5:
            o = (w & 0xFFFFFF) - ((w & 0x800000) << 1)
            if w >> 24 & 1:
                r[14] = p + 4
            r[15] = (p + 8 + 4 * o) & M32
        elif w & 0x0FFFFFD0 == 0x012FFF10:
            t = r[rm]
            if w & 0x20:
                r[14] = p + 4
            r[15] = t
        elif w & 0x0FF00000 in (0x03000000, 0x03400000):
            i = (w >> 4 & 0xF000) | w & 0xFFF
            r[rd] = i if not w & 0x400000 else r[rd] & 0xFFFF | i << 16
        elif w & 0x0FBF0FFF == 0x010F0000:
            r[rd] = 0x13
        elif w & 0x0DB0F000 == 0x0120F000 and not (w & 0x02000090 == 0x90):
            pass                                                                 # msr
        elif w & 0x0F0000F0 == 0x00000090:
            op = w >> 21 & 7
            if op in (0, 1):
                r[rn] = (r[rm] * r[rs] + (r[rd] if op else 0)) & M32
            else:
                a, b = r[rm], r[rs]
                if op >= 6:
                    a, b = a - (a >> 31 << 32), b - (b >> 31 << 32)
                x = a * b + ((r[rn] << 32 | r[rd]) if op & 1 else 0)
                r[rd], r[rn] = x & M32, x >> 32 & M32
        elif k == 0 and w & 0x90 == 0x90:
            off = (rs << 4 | rm) if w & 0x400000 else r[rm]
            base = self.g(rn, p)
            a = base + (off if w & 0x800000 else -off)
            at = a if w & 0x1000000 else base
            t = w >> 5 & 3
            if s:
                v = self.rd(at, 1 if t == 2 else 2)
                r[rd] = v if t == 1 else (v - ((v & 0x80) << 1) if t == 2 else v - ((v & 0x8000) << 1)) & M32
            elif t == 1:
                self.wr(at, r[rd], 2)
            elif t == 2:
                r[rd], r[rd + 1] = self.rd(at), self.rd(at + 4)
            else:
                self.wr(at, r[rd]); self.wr(at + 4, r[rd + 1])
            if not w & 0x1000000 or w & 0x200000:
                r[rn] = a & M32
        elif k in (0, 1):
            op = w >> 21 & 15
            if k == 1:
                n = 2 * rs
                b = ((w & 255) >> n | (w & 255) << (32 - n)) & M32 if n else w & 255
                co = b >> 31 if n else self.c
            else:
                n = r[rs] & 255 if w & 16 else w >> 7 & 31
                b, co = self.shift(self.g(rm, p), w >> 5 & 3, n, not w & 16)
            a = self.g(rn, p)
            if op in (0, 1, 8, 9, 12, 13, 14, 15):
                x = {0: a & b, 8: a & b, 1: a ^ b, 9: a ^ b, 12: a | b, 13: b, 14: a & ~b, 15: ~b}[op] & M32
                if s:
                    self.n, self.z, self.c = x >> 31, int(x == 0), co
            else:
                inv = lambda q: ~q & M32
                x = {2: (a, inv(b), 1), 10: (a, inv(b), 1), 3: (b, inv(a), 1), 4: (a, b, 0), 11: (a, b, 0), 5: (a, b, self.c),
                     6: (a, inv(b), self.c), 7: (b, inv(a), self.c)}[op]
                x = self.add(*x, s)
            if not 8 <= op <= 11:
                r[rd] = x
        elif k == 3 and w & 16:
            lsb, wd = w >> 7 & 31, (w >> 16 & 31) + 1
            f = w >> 20 & 0xFF
            if f & 0xFE == 0x7E:
                r[rd] = r[rm] >> lsb & (1 << wd) - 1
            elif f & 0xFE == 0x7C:
                wd -= lsb
                m = (1 << wd) - 1 << lsb
                r[rd] = r[rd] & ~m & M32 | (0 if rm == 15 else r[rm] << lsb & m)
            elif f in (0x6F, 0x6E, 0x6B, 0x6A) and rn == 15:
                v = self.shift(r[rm], 3, (w >> 10 & 3) * 8, False)[0]
                bits = 16 if f & 1 else 8
                v &= (1 << bits) - 1
                if f < 0x6C:
                    v = v - ((v >> bits - 1) << bits) & M32
                r[rd] = v
            else:
                raise AssertionError(f"{w:08x} at {p:#x}")
        elif k in (2, 3):
            off = w & 0xFFF if k == 2 else self.shift(r[rm], w >> 5 & 3, w >> 7 & 31, True)[0]
            base = self.g(rn, p)
            a = base + (off if w & 0x800000 else -off)
            at, size = a if w & 0x1000000 else base, 1 if w & 0x400000 else 4
            if s:
                v = self.rd(at, size)
            else:
                self.wr(at, self.g(rd, p), size)
            if not w & 0x1000000 or w & 0x200000:
                r[rn] = a & M32
            if s:
                r[rd] = v
        elif k == 4:
            regs = [i for i in range(16) if w >> i & 1]
            a, up, pre = r[rn], w >> 23 & 1, w >> 24 & 1
            at = a + (4 if pre else 0) if up else a - 4 * len(regs) + (0 if pre else 4)
            if w & 0x200000:
                r[rn] = (a + (4 if up else -4) * len(regs)) & M32
            for i in regs:
                if s:
                    r[i] = self.rd(at)
                else:
                    self.wr(at, r[i])
                at += 4
        else:
            raise AssertionError(f"{w:08x} at {p:#x}")


class DepthChip:
    """Register interface of the depth sensor as the stock loader uses it: pointer (0), data (2), read pointer (4), read (6), run (0xC).
    The stock loader reads every block back this way and fails if a word differs, so the model has to be right for it to succeed."""

    def __init__(self):
        self.reg, self.space, self.ptr, self.log, self.broken = {0x26: 0, 0x1A6: 1}, {}, 0, [], False

    def write(self, reg, val):
        self.log.append((reg, val))
        if reg == 0:
            self.ptr = val
        elif reg == 2:
            if not (self.broken and self.ptr & 3 == 0):
                self.space[self.ptr & 3, self.ptr >> 2] = val
            self.ptr += 4
        elif reg == 0xC:
            self.reg[0xC] = val
            self.reg[0x26] = 0x800 if val & 1 else 0
        else:
            self.reg[reg] = val

    def read(self, reg):
        if reg == 6:
            a = self.reg.get(4, 0)
            self.reg[4] = a + 4
            return self.space.get((a & 3, a >> 2), 0)
        return self.reg.get(reg, 0)

    def attach(self, cpu):
        def w(c): self.write(c.r[0] & 0xFFFF, c.r[1] & 0xFFFF); return 1
        def r(c): c.wr(c.r[1], self.read(c.r[0] & 0xFFFF), 2); return 1
        cpu.hooks[kp.REG_WRITE], cpu.hooks[kp.REG_READ] = w, r


# --- synthetic image ----------------------------------------------------------------------------------------------------------
def synthetic() -> bytes:
    img = bytearray(0xC9E7C)
    for at, (old, _) in kp.patch_words().items():
        struct.pack_into("<I", img, at - kp.BASE, old)
    for at, size, src, dst, word in kp.PLANS:
        code = [0x13] * ((size - kp.PLAN_HEADER) // 4 - 3)
        three = (src, src + 8, src + 13) if word == 0x18 else (src + 3, src + 10, src + 17)
        for n, i in enumerate((src - 15, src - 10, src - 5, *three, dst + 2, dst + 7, dst + 12)):
            code[i:i + 3] = [0x18, n, 6]
        code[src] = word
        pairs = [(0, 0)] + [(2, x) for x in code] + [(0, 2), (2, 7)]
        img[at - kp.BASE + kp.PLAN_HEADER: at - kp.BASE + size] = b"".join(struct.pack("<2H", *p) for p in pairs)
    struct.pack_into("<I", img, 0x28, kp.checksums(img)[1])
    struct.pack_into("<I", img, 8, kp.checksums(img)[0])
    return bytes(img)


@pytest.fixture(scope="module")
def syn():
    import hashlib
    img = synthetic()
    known = {hashlib.sha256(img).hexdigest(): "synthetic"}
    return img, kp.build(img, known=known), known


def cpu_for(img):
    c = Arm(img)
    for a in (kp.SUBMIT, kp.VAR_SET, kp.STATUS, kp.REPLY, kp.REJECT, kp.REGISTER):
        c.hooks[a] = lambda c: 1
    return c


def command(c, words, size=None, phase=0, reply=0):
    c.block(0x22000000, struct.pack(f"<{len(words)}I", *words))
    c.calls.clear()
    return c.call(kp.CAVES["set"][0], phase, 0x22000000, 4 * len(words) if size is None else size, reply)


def config(c):
    return [c.rd(kp.CONFIG + 4 * i) for i in range(6)]


def status(c):
    return [x[1] for x in c.calls if x[0] == kp.STATUS]


def test_refuses_anything_unexpected(syn):
    img, _, known = syn
    with pytest.raises(kp.PatchError, match="known stock"):
        kp.build(img)
    bad = bytearray(img); bad[0x200120A4 - kp.BASE] ^= 1
    import hashlib
    with pytest.raises(kp.PatchError, match="checksums"):
        kp.build(bytes(bad), known={hashlib.sha256(bad).hexdigest(): "x"})
    struct.pack_into("<I", bad, 0x28, kp.checksums(bad)[1]); struct.pack_into("<I", bad, 8, kp.checksums(bad)[0])
    with pytest.raises(kp.PatchError, match="expected"):
        kp.build(bytes(bad), known={hashlib.sha256(bad).hexdigest(): "x"})


def test_only_listed_words_change_and_checksums_fit(syn):
    img, new, _ = syn
    changed = {kp.BASE + o for o in range(0, len(img), 4) if img[o:o + 4] != new[o:o + 4]}
    assert changed <= set(kp.patch_words()) | {kp.BASE + 8, kp.BASE + 0x28} and len(new) == len(img)
    assert struct.unpack_from("<I", new, 8)[0] == kp.checksums(new)[0] and struct.unpack_from("<I", new, 0x28)[0] == kp.checksums(new)[1]
    assert kp.build(b"Sign" + bytes(kp.SIGN - 4) + img, known=syn[2]) == new


def test_light_check_catches_more_light(syn):
    img, new, _ = syn
    for at in (kp.PLANS[1][0] + kp.PLAN_HEADER + 40, 0x200257EC, 0x200171F4):     # a plan value, the frame period, emitter code
        bad = bytearray(new); bad[at - kp.BASE] ^= 4
        with pytest.raises(kp.PatchError):
            kp.check_light(img, bytes(bad))
    assert set(map(tuple, kp.check_light(img, new).values())) == {(0, 1, 2, 6, 7, 8)}


def test_set_and_get_commands(syn):
    c = cpu_for(syn[1])
    assert config(c) == [0, 0, 0, 0, 0, kp.VERSION]
    for words, want in (([1, 0, 0, 0], 3), ([kp.KEY, 2, 0, 0], 3), ([kp.KEY, 0, 98, 0], 3), ([kp.KEY, 0, 7, 0], 3), ([kp.KEY, 0, 0, 0x400], 3)):
        assert command(c, words) == 1 and status(c) == [want] and config(c)[0] == 0
    assert command(c, [kp.KEY, 1, 40, 0x200], size=12) == 1 and status(c) == [0x13] and config(c)[0] == 0
    assert command(c, [kp.KEY, 1, 40, 0x200], reply=4) == 0 and c.calls[0][:2] == (kp.REJECT, 0x14)
    assert command(c, [kp.KEY, 1, 40, 0x200], phase=2) == 1 and not c.calls
    assert command(c, [kp.KEY, 1, 40, 0x200]) == 1 and status(c) == [0] and config(c)[:4] == [1, 1, 40, 0x200]
    c.calls.clear()
    assert c.call(kp.CAVES["get"][0], 0, 0, 0, 24) == 1
    assert c.calls[0][:3] == (kp.REPLY, kp.CONFIG, 24) and status(c) == [0]
    c.calls.clear(); c.call(kp.CAVES["get"][0], 0, 0, 0, 8)
    assert c.calls[0][:3] == (kp.REPLY, kp.CONFIG, 0) and status(c) == [0x12]


def test_stream_rates_shrink():
    full = kp.stream_rate()
    assert full == pytest.approx(89.4, abs=0.2)
    assert kp.stream_rate(skip16=True) == pytest.approx(0.7 * full)
    assert kp.stream_rate(crop=40, drop=0x200, skip16=True) < 0.49 * full


def test_state_reply():
    s = lambda *w: kp.describe_state(struct.pack("<6I", *w, kp.VERSION))
    a = s(1, 1, 40, 0x200, 2)
    assert a["ok"] and a["skip_16mhz"] and a["rows"] == 344 and a["dropped"] == [9] and a["image_bytes"] == 344 * 704
    b = s(1, 1, 0, 0, 15)
    assert not b["ok"] and not b["depth_running"] and "OFF" in b["text"]
    assert not s(1, 1, 0, 0, 14)["ok"] and not s(1, 1, 0, 0, 0)["ok"] and s(0, 0, 0, 0, 0)["ok"]
    with pytest.raises(ValueError):
        kp.describe_state(bytes(8))


def test_warning_cannot_be_missed():
    source = (ROOT / "firmware/kinect_v2_patcher.py").read_text(encoding="utf-8")
    assert "NOBODY in front" in kp.__doc__ and source.count("NOBODY in front of the sensor") >= 2


def test_extra_settings_fit_the_bus():
    packets = {n: b * m for n, (b, m) in kp.SETTINGS.items()}
    assert packets == {1: 33, 2: 22, 3: 15, 4: 11} and all(b <= 16 and m <= 3 for b, m in kp.SETTINGS.values())
    assert [kp.PERIODIC_PACKETS // k for k in packets.values()] == [52 // k for k in packets.values()] == [1, 2, 3, 4]
    assert all(kp.setting_fits(n) for n in (1, 2, 3)) and not kp.setting_fits(4) and kp.setting_fits(4, 46) and not kp.setting_fits(4, 44)


# --- the user's own stock file --------------------------------------------------------------------------------------------------
needs_file = pytest.mark.skipif(not STOCK_FILE.is_file(), reason="no stock Kinect v2 file")


@pytest.fixture(scope="module")
def real():
    data = STOCK_FILE.read_bytes()
    return kp.strip_signature(data), kp.build(data)


def machine(img):
    """Stock code around the patch runs for real; time, logging, delays, interrupts and events are replaced."""
    c = Arm(img)
    for a in (0x2008C4EC, 0x2001E7FC, 0x20033B9C, 0x20018FF4, 0x20032704, 0x2008C514):
        c.hooks[a] = lambda c: 0
    c.hooks[0x20021564] = lambda c: 1000
    c.hooks[0x2008C424] = lambda c: (c.r[0] // c.r[1], c.r[0] % c.r[1]) if c.r[1] else (0, 0)
    return c


_LOADED = {}


def load_plan(img, n):
    c, chip = machine(img), DepthChip()
    if (img, n) not in _LOADED:                                                  # the stock loader takes a second here; keep its result
        chip.attach(c)
        c.wr(kp.DEPTH_STATE + 0x34, 1)
        at, size = kp.PLANS[n][:2]
        assert c.call(0x200195DC, at, size) == 1
        c.wr(0x200E38B8 + 6, n, 2)                                               # the firmware's own note of the plan in use
        _LOADED[img, n] = dict(c.mem), chip
        chip = DepthChip()
    mem, kept = _LOADED[img, n]
    c.mem = dict(mem)
    chip.reg, chip.space, chip.ptr, chip.log = dict(kept.reg), dict(kept.space), kept.ptr, list(kept.log)
    chip.attach(c)
    return c, chip


@needs_file
@pytest.mark.parametrize("n", range(4))
def test_plan_loader_writes_the_same_registers(real, n):
    (_, a), (_, b) = load_plan(real[0], n), load_plan(real[1], n)
    assert len(a.log) > 1000 and a.log == b.log
    code = kp.microcode(real[0], kp.PLANS[n])
    assert [a.space[0, i] for i in range(len(code))] == code                     # our chip model keeps the program where we write


def start(c, chip):
    chip.log.clear()
    c.hooks[0x20019D04] = lambda c: 1                                            # per-unit tuning values from flash
    return c.call(0x20019E00), list(chip.log)


@needs_file
@pytest.mark.parametrize("n", range(4))
def test_depth_start(real, n):
    at, _, src, dst, word = kp.PLANS[n]
    stock = start(*load_plan(real[0], n))
    c, chip = load_plan(real[1], n)
    assert start(c, chip) == stock and stock[0] == 0                             # never told otherwise: exactly stock
    before = dict(chip.space)
    for flags, state in ((1, 2), (1, 2), (0, 1), (1, 2)):
        chip.write(0xC, 0xC4)
        c.hooks[kp.STATUS] = lambda c: 0
        command(c, [kp.KEY, flags, 0, 0])
        ok, log = start(c, chip)
        assert ok == 0 and chip.reg[0x26] == 0x800 and config(c)[4] == state
        want = {**before, (0, src): 0x8000 | dst if flags else word}
        assert chip.space == want
        assert log[-len(stock[1]):] == stock[1]                                  # after our step the stock start follows unchanged
        assert {r for r, _ in log[:-len(stock[1])]} <= {0, 2, 4, 0xC} and not any(r == 0xC and v & 1 for r, v in log[:-len(stock[1])])


@needs_file
def test_depth_start_fails_safe(real):
    c, chip = load_plan(real[1], 1)
    c.hooks[kp.STATUS] = lambda c: 0
    command(c, [kp.KEY, 1, 0, 0])
    chip.broken = True                                                           # program memory does not take the word
    _, log = start(c, chip)                                                      # the stock routine reports no error in this case
    assert not any(r == 0xC and v & 1 for r, v in log) and chip.reg[0x26] == 0 and config(c)[4] == 15
    c, chip = load_plan(real[1], 1)
    c.hooks[kp.STATUS] = lambda c: 0
    command(c, [kp.KEY, 1, 0, 0])
    chip.space[0, kp.PLANS[1][2]] = 0x1234                                       # a plan we do not know
    program = lambda: {k: v for k, v in chip.space.items() if k[0] == 0}
    before = program()
    assert start(c, chip)[0] == 0 and program() == before and config(c)[4] == 14


def pictures(img, mode=None, numbers=range(10)):
    """Run the real picture interrupt routine; returns what would be queued for USB."""
    c = machine(img)
    top, bottom, state, lists = 0x21000000, 0x21100000, kp.DEPTH_STATE, 0x200DEC70
    c.wr(state + 0x80, top); c.wr(state + 0x84, bottom); c.wr(state + 0x88, 0x21200000); c.wr(state + 0x8C, 0x21200100)
    c.wr(state + 0x1C, 0x8001)
    for a in range(0x20012088, 0x200120C8, 8):                                   # fast-memory stubs "ldr pc, [next word]"
        assert c.rd(a) == 0xE51FF004
    c.call(0x20019310)                                                           # the stock set-up of the transfer lists
    c.hooks[0x20016358] = lambda c: 77
    ticks = iter(range(5000, 9000, 27))
    c.hooks[0x200137F4] = lambda c: c.wr(c.r[1], next(ticks))
    out = []

    def submit(c):
        d = c.r[1]
        f = c.rd(d + 0x48)
        out.append(dict(ch=c.r[0], top=c.rd(d) - top, n1=c.rd(d + 8), bottom=c.rd(d + 0x24) - bottom, n2=c.rd(d + 0x2C),
                        footer=[c.rd(f + 4 * i) for i in range(6)], flen=c.rd(d + 0x50), hlen=c.rd(d + 0x74), per=c.rd(d + 0x14)))
    c.hooks[kp.SUBMIT] = submit
    if mode:
        c.hooks[kp.STATUS] = lambda c: 0
        command(c, [kp.KEY, *mode])
    for frame in (7, 8):
        for n in numbers:
            c.wr(top + 4, frame, 2); c.wr(top + 0x28, 0x0900 | n, 2)
            c.call(0x200106E0)
    return out


@needs_file
def test_streaming_modes(real):
    stock = pictures(real[0])
    assert len(stock) == 20 and pictures(real[1]) == stock == pictures(real[1], (0, 0, 0))
    assert all(p["n1"] == p["n2"] == kp.HALF and p["top"] == p["bottom"] == 0x80 and p["footer"][5] == 2 * kp.HALF for p in stock)
    dropped = pictures(real[1], (0, 0, 0x200))
    assert dropped == [p for p in stock if p["footer"][4] != 9]                  # timestamps and numbers of the rest are the same
    cropped = pictures(real[1], (0, 40, 0))
    for p, q in zip(stock, cropped):
        assert q["top"] == q["bottom"] == 0x80 + 40 * kp.ROW and q["n1"] == q["n2"] == (212 - 40) * kp.ROW
        assert q["footer"][:5] == p["footer"][:5] and q["footer"][5] == (424 - 80) * kp.ROW
        assert (q["flen"], q["hlen"], q["per"], q["ch"]) == (p["flen"], p["hlen"], p["per"], p["ch"])


@needs_file
def test_multi_sensor_commands_are_untouched(real):
    """0x46 sets depth offset, color offset and period trim; 0x47 reads them; 0x48 resets. Same results in stock and every new mode."""
    def run(img, mode=None):
        c = machine(img)
        for a in (kp.STATUS, kp.REPLY, kp.REJECT):
            c.hooks[a] = lambda c: 0
        c.hooks[0x20016E7C] = lambda c: 0x22100000
        if mode:
            command(c, [kp.KEY, *mode]); c.calls.clear()
        c.wr(0x200D6C18, 1); c.wr(0x200D6C1C, 0x21300000); c.wr(0x200D6C20, 0x21301000); c.wr(0x21300000 + 0xC, 0x7D0000)
        res = []
        for words in ([0, 14400, 55, 0], [16000, 30400, 0, 0], [33001, 0, 0, 0], [0, 0, 351, 0]):
            c.block(0x22000000, struct.pack("<4I", *words)); c.calls.clear()
            res.append((c.call(0x20025674, 0, 0x22000000, 16, 0), status(c)))
            c.call(0x20025534, 0x200E825C, 1)
            c.call(0x2002572C, 0, 0, 0, 16)
            res.append([c.rd(0x22100000 + 4 * i) for i in range(4)])
            res.append([c.rd(0x21301000 + 4 * i) for i in range(0, 72)])
            res.append(c.rd(0x21300000 + 0xC))
        c.call(0x20025898, 0, 0, 0, 0)
        res.append([c.rd(a + 4 * i) for a in LOCKED for i in range(4)])
        return res
    want = run(real[0])
    assert want[0] == (1, [0]) and want[1][:3] == [0, 14400, 55] and want[3] == 0x7D0000 + 55 * 256
    assert want[8] == (1, [3]) and want[12] == (1, [3])                          # out of range is refused, in stock too
    for mode in (None, (0, 0, 0), (1, 40, 0x200)):
        assert run(real[1], mode) == want


@needs_file
def test_commands_get_registered(real):
    c = machine(real[1])
    c.call(0x200981A8, 0x48, 0x20025898)
    table = 0x200DB108
    assert [c.rd(table + 4 * n) for n in (0x48, 0x57, 0x58)] == [0x20025898, kp.CAVES["set"][0], kp.CAVES["get"][0]]
    text = real[0]
    for n in (0x56, 0x57, 0x58):                                                 # the numbers are free in stock
        load = struct.pack("<I", 0xE3A00000 | n)
        hits = [i for i in range(0, len(text) - 4, 4) if text[i:i + 4] == load]
        assert not any(struct.unpack_from("<I", text, i + 4)[0] == 0xEB000000 | ((kp.REGISTER - (kp.BASE + i + 4) - 8) >> 2) & 0xFFFFFF for i in hits)


@needs_file
def test_real_file_changes_only_listed_words(real):
    a, b = real
    changed = {kp.BASE + o for o in range(0, len(a), 4) if a[o:o + 4] != b[o:o + 4]}
    assert changed <= set(kp.patch_words()) | {kp.BASE + 8, kp.BASE + 0x28}
    for lo, hi in ((0x200257AC, 0x20025B48), (0x200171F4, 0x20017900), (0x200448B4, 0x20044BD8)):
        assert not any(lo <= x < hi for x in changed)                            # frame generator, emitter settings


# --- variant with extra USB settings --------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def usb(real):
    return real[0], kp.build(real[0], extra=True)


def allocator(c):
    c.heap = 0x22400000

    def alloc(c):
        p, c.heap = c.heap, c.heap + (c.r[0] * c.r[1] + 7 & ~7)
        c.block(p, b"\xA5" * (c.r[0] * c.r[1]))                                  # the real one does not clear memory
        return p
    c.hooks[0x2003314C] = alloc


def configuration(img):
    """Let the firmware build its USB 3 configuration and serialize it; returns cpu and the descriptor bytes."""
    c = machine(img)
    allocator(c)
    c.hooks[0x20046F00] = lambda c: 10                                           # string lengths
    c.hooks[0x2002B0EC] = c.hooks[0x2004F7D4] = lambda c: 1                      # notes the audio interface; builds the USB 2 version
    tree, names, total = 0x22300000, 0x22301000, 0x22301100
    c.block(tree, bytes(0x40)); c.block(names, bytes(0x80))
    assert c.call(0x20045458, tree, total, 0x22301200, 0, 0x45E, 0x2C4) == 1
    usb_state = c.rd(0x2002C2D8)                                                 # pointer table of the USB stack: buffer, descriptor tree
    buf = 0x22310000
    c.wr(usb_state, buf); c.wr(usb_state + 4, tree)
    dev = 0x22320000
    c.wr(dev + 0x1A, 4, 2); c.block(buf, b"\xEE" * 1200)
    c.call(0x2002C4B8, dev, 0x22320100, 0)
    n = c.rd(0x22320100)
    data = bytes(c.rd(buf + i, 1) for i in range(1200))
    assert data[n:] == b"\xEE" * (1200 - n) and n <= c.rd(total) + 0 and struct.unpack_from("<H", data, 2)[0] == n
    return c, data[:n], c.rd(c.rd(tree + 0x18) + 4)


def descriptors(data):
    out, i = [], 0
    while i < len(data):
        assert data[i] >= 2
        out.append(data[i:i + data[i]]); i += data[i]
    assert i == len(data)
    return out


@needs_file
def test_configuration_only_gains_three_settings(usb):
    (_, a, _), (_, b, _) = configuration(usb[0]), configuration(usb[1])
    a, b = descriptors(a), descriptors(b)
    i = next(i for i, d in enumerate(a) if d[1] == 5 and d[2] == 0x84) - 1       # interface 1, setting 1
    assert a[i] == bytes([9, 4, 1, 1, 1, 255, 0, 0, 0]) and a[i + 2] == bytes([6, 0x30, 10, 2]) + struct.pack("<H", 33792)
    extra = []
    for n in (2, 3, 4):
        burst, mult = kp.SETTINGS[n]
        extra += [bytes([9, 4, 1, n, 1, 255, 0, 0, 0]), a[i + 1], bytes([6, 0x30, burst - 1, mult - 1]) + struct.pack("<H", burst * mult * 1024)]
    assert b[1:] == a[1: i + 3] + extra + a[i + 3:]                              # everything stock is still there, in order
    assert a[0][4:] == b[0][4:] and struct.unpack_from("<H", b[0], 2)[0] == struct.unpack_from("<H", a[0], 2)[0] + 66


@needs_file
def test_out_of_memory_keeps_stock_settings(usb):
    c = machine(usb[1])
    allocator(c)
    real_alloc = c.hooks[0x2003314C]
    seen = []
    for fail in range(1, 15):
        entry = 0x22330000
        c.block(entry, bytes(0x20)); c.wr(entry + 0x14, 1); c.wr(entry + 0x18, 0x22331000); c.wr(0x22332000, 500)
        calls = iter(range(1, 99))
        c.hooks[0x2003314C] = lambda c: 0 if next(calls) == fail else real_alloc(c)
        # the code runs with the builder's registers, so enter through a stub that loads them
        stub = [0xE92D47F0, 0xE8900070, 0xEB000000 | (kp.CAVES_EXTRA["settings"][0] - 0x21034008 - 8 >> 2) & 0xFFFFFF, 0xE8BD87F0]
        c.block(0x21034000, struct.pack("<4I", *stub)); c.block(0x22333000, struct.pack("<3I", 0x22332000, 0x22335000, entry))
        c.wr(0x22335002, 400, 2)
        assert c.call(0x21034000, 0x22333000) == entry
        ok = c.rd(entry + 0x14) == 4
        assert (c.rd(0x22332000), c.rd(0x22335002, 2)) == ((566, 466) if ok else (500, 400)) and (ok or c.rd(entry + 0x18) == 0x22331000)
        seen.append(ok)
    assert seen == [False] * 13 + [True]                                         # 13 pieces of memory; any one missing leaves stock


def select(c, tree_if, setting, previous=None):
    """Close the old and open the new setting of the infrared interface with the stock routines. Returns the controller commands."""
    commands = []
    c.hooks[0x2008C51C] = lambda c: commands.append((c.r[0], c.r[1], c.r[2], c.r[3]))
    if previous is not None:
        c.call(0x2002BB64, tree_if, previous)
    c.call(0x2002BA14, tree_if, setting, 0)
    return commands


@needs_file
def test_endpoint_follows_the_selected_setting(usb):
    """SET_INTERFACE -> endpoint configuration command -> per-interval blocks, all in stock code."""
    EP = 0x8B04 + 9 * 0x108                                                      # endpoint 0x84 is number 9 in the controller
    results = {}
    for img, settings in ((usb[0], (1,)), (usb[1], (1, 2, 3, 4, 1))):
        c, _, _ = configuration(img)
        c.call(0x20029AD4)                                                       # stock endpoint table
        ring = 0x22500000
        c.wr(0x9B84 + 3 * 0x48 + 0x28, ring)
        c.hooks[0x20017A24] = lambda c: 0
        tree_if = c.rd(0x22300000 + 0x18)                                        # found below: array of interfaces
        ifs = c.rd(c.rd(0x2002C2D8) + 4)
        arrays = c.rd(ifs + 0x18)
        infrared = c.rd(arrays + 4) + 0x20
        previous = None
        for setting in settings:
            c.block(ring, bytes(32 * 16)); c.wr(ring + 32 * 16 + 12, 8 << 4)      # last entry links back to the first
            commands = select(c, infrared, setting, previous)
            previous = setting
            burst, mult = kp.SETTINGS[setting]
            configure = [x for x in commands if x[1] == 0x401]
            assert len(configure) == 1 and configure[0][0] == 9
            p0 = configure[0][2]
            assert (p0 >> 22 & 15, p0 >> 3 & 0x7FF, p0 >> 1 & 3) == (burst - 1, 1024, 1)          # burst, packet size, isochronous
            assert c.rd(EP + 0x94) == mult - 1 and c.rd(EP + 0xBC) == burst * mult * 1024
            # one raw picture: two halves, footer, sensor header
            parts, at = [(0x21000080, kp.HALF), (0x21100080, kp.HALF), (0x21200000, 24), (0x21000000, 128)], 0x22510000
            for i, (addr, size) in enumerate(parts):
                c.block(at + 36 * i, struct.pack("<9I", addr, 0, size, 0, 0, 33792, 0, 0, at + 36 * (i + 1) if i < 3 else 0))
            c.wr(EP + 0xB8, 1); c.wr(EP + 0xE0, 1); c.wr(EP + 0xAC, ring); c.wr(EP + 0xB0, 0); c.wr(EP + 0xCC, 64); c.wr(EP + 0xA8, 32)
            c.wr(EP + 0x104, 0x22520000); c.wr(EP + 0x100, 32); c.block(0x22520000, bytes(256))
            for o in (0x68, 0x6C, 0x70, 0xC4):
                c.wr(EP + o, 0)
            c.block(EP + 4, bytes(96))
            started = []
            c.hooks[0x200112B8] = lambda c: started.append(c.r[1]) or 1
            assert c.call(0x2002ABC8, EP, at) == 0                               # stock: take the smaller of 33 792 and the setting
            c.call(0x200114BC, EP)                                               # stock: build the blocks
            blocks = [struct.unpack("<4I", bytes(c.rd(ring + 16 * i + k, 1) for k in range(16))) for i in range(32)]
            used = [b for b in blocks if b[0] and b[3] >> 4 & 63 != 8]           # without the block that links the ring
            intervals, run = [], 0
            for addr, _, size, ctl in used:
                run += size & 0xFFFFFF
                if not ctl & 4:                                                  # not chained: the interval ends here
                    intervals.append(run); run = 0
            assert run == 0 and sum(intervals) == 2 * kp.HALF + 152 and max(intervals) == burst * mult * 1024
            assert all(i == burst * mult * 1024 for i in intervals[:-1]) and len(intervals) * 0.125 == kp.transfer_time(setting)
            results.setdefault(setting, []).append((configure, used))
    assert all(x == results[1][0] for x in results[1])                           # setting 1 is programmed exactly like stock, also after 2..4


@needs_file
def test_first_image_is_unchanged_by_the_option(real, usb):
    extra = set(kp.patch_words(True)) - set(kp.patch_words())
    for at in extra:
        assert real[1][at - kp.BASE: at - kp.BASE + 4] == real[0][at - kp.BASE: at - kp.BASE + 4]
    changed = {kp.BASE + o for o in range(0, len(usb[0]), 4) if usb[0][o:o + 4] != usb[1][o:o + 4]}
    assert changed <= set(kp.patch_words(True)) | {kp.BASE + 8, kp.BASE + 0x28}
