"""Builds a modified main program for the Kinect v2 sensor from YOUR OWN stock file. Offline only: nothing here talks to a device.

Experimental and never run on a sensor. Read docs/KINECT_V2_FIRMWARE_RESEARCH.md first (section 9: limits, light, recovery).

    python firmware/kinect_v2_patcher.py SELA_APP.bin out.bin [--extra-settings]

!!  FIRST USE OF FLAG 1 (skip 16 MHz): ONLY with a photodiode on the emitters and NOBODY in front of the sensor.
!!  It changes the program inside the depth sensor. If our decoding of that program is wrong, the light is undefined.
!!  Crop, drop and the extra USB settings do not touch the depth sensor.

The sensor starts exactly like stock. Two new USB commands choose a mode and read it back:

    0x57  set   4 words: KEY, flags, crop, drop          no reply
    0x58  get   6 words: active, flags, crop, drop, state, VERSION

    flags bit 0   do not take the three 16 MHz pictures (applied at the next depth start, command 0x09)
    crop          even number 0..96 of outer rows to leave out at the top AND at the bottom
    drop          bit n = do not send raw picture n (0..9); it is still taken
    state         0 never applied, 1 stock plan confirmed, 2 three pictures skipped, 14 unknown plan (left alone), 15 write failed
                  (the depth sensor then stays off, although the stock start command still answers "ok")

--extra-settings adds alternate settings 2, 3 and 4 to the infrared USB interface. They reserve less bandwidth, so several sensors
fit on one controller. Setting 1 stays as it is, and both stock hosts ask for setting 1 by number, so they keep working and keep
reserving 270 MB/s. Only a host that selects 2, 3 or 4 gains anything; kononect has no such host yet.

The patch can only remove light: every capture it keeps, all exposures, emitter settings, the frame generator and the stock
commands (0x46, 0x47, 0x48, 0x39, 0x09, 0x0A) stay byte-identical. `check_light` proves this on the file and refuses otherwise.
This file holds only our own code, addresses, single words to compare against, and hashes. No Microsoft code or data.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct
import zlib

BASE = 0x20010000          # where the image runs; file offset 0 after the optional signature block
SIGN = 0x10C               # length of the signature block in Microsoft's container
KEY = 0x314D324B           # first word of command 0x57
VERSION = 0x00010000
MAX_CROP, ROW, HALF = 96, 704, 212 * 704
STOCK = {                  # image without signature block (sha256) -> firmware version
    "b594023710706fc2aa25a358f9a0cf80de2cc0a0622e9c742447bf9cb6de073a": "4.0.3916.0",
}

# Stock routines our code calls
REGISTER, SUBMIT, VAR_SET, REG_WRITE, REG_READ, PLAN_ID = 0x20016BCC, 0x200137E4, 0x20018F50, 0x20018E00, 0x20018D2C, 0x20021858
STATUS, REPLY, REJECT, DEPTH_STATE = 0x20016368, 0x20016518, 0x200160F8, 0x200D3B00

# Unused zero bytes inside the text headers of the four capture plans: (address, size)
CAVES = {"submit": (0x20094D30, 240), "set": (0x20096488, 240), "get": (0x2009815C, 256), "plan": (0x2009AD34, 256)}
# Capture plans: file address, size, word of the microcode where the 16 MHz pictures start, word to continue at, stock value
PLANS = ((0x20094CB4, 0x1758, 0x0C8, 0x0E0, 0x0114), (0x2009640C, 0x1CD4, 0x0D7, 0x0EF, 0x0114),
         (0x200980E0, 0x2BD8, 0x0AB, 0x0BD, 0x0018), (0x2009ACB8, 0x2BD8, 0x0AB, 0x0BD, 0x0018))
PLAN_HEADER = 0x2D4

# Extra alternate settings: number -> (burst, multiplier). One packet is 1024 bytes, one interval 125 us.
SETTINGS = {1: (11, 3), 2: (11, 2), 3: (15, 1), 4: (11, 1)}
PERIODIC_PACKETS = 46                   # per interval on one 5 Gbit/s controller: 80 % of 62 500 bytes, 1068 per packet (assumed; with 90 % it is 52)
PICTURE_SPACING = 1000 / 29.95 / 10     # ms between raw pictures IF they are spread evenly; not measured
NEW_INTERFACE, NEW_ENDPOINT, NEW_COMPANION, ALLOCATE = 0x2004E368, 0x2004E318, 0x2004E2D0, 0x20050660
# more unused zero bytes, only used with --extra-settings
CAVES_EXTRA = {"tables": (0x200981D8, 108), "interface": (0x20096528, 80), "endpoint": (0x2009832C, 128), "settings": (0x2009AF04, 128)}

STATES = {0: "no mode was applied yet", 1: "stock plan confirmed", 2: "16 MHz pictures are skipped",
          14: "the depth sensor runs a plan this firmware does not know; it was left alone and runs as stock",
          15: "DEPTH IS OFF: the plan could not be written. The start command still answers ok. Power-cycle the sensor"}


class PatchError(ValueError):
    pass


def describe_state(reply: bytes) -> dict:
    """Decode the answer to command 0x58. A host must check `ok` after every depth start: the start command does not report state 15."""
    if len(reply) < 24:
        raise ValueError("command 0x58 answers with 24 bytes; stock firmware does not know it")
    active, flags, crop, drop, state, version = struct.unpack_from("<6I", reply)
    if version != VERSION:
        raise ValueError(f"unknown version {version:#x}")
    applied = not active or state == (2 if flags & 1 else 1)
    return dict(active=bool(active), skip_16mhz=bool(flags & 1), crop=crop, dropped=[n for n in range(10) if drop >> n & 1],
                rows=424 - 2 * crop, image_bytes=(424 - 2 * crop) * ROW, state=state, text=STATES.get(state, f"unknown state {state}"),
                depth_running=state != 15, ok=applied)


# --- a very small ARM assembler ------------------------------------------------------------------------------------------------
CC = dict(eq=0, ne=1, cs=2, cc=3, hi=8, ls=9, al=14)


def _imm(v: int) -> int:
    for r in range(16):
        x = ((v << (2 * r)) | (v >> (32 - 2 * r))) & 0xFFFFFFFF if r else v
        if x < 256:
            return r << 8 | x
    raise PatchError(f"{v:#x} does not fit an ARM immediate")


class Asm:
    """Collects words; labels and literals are resolved in `words()`."""

    def __init__(self, at: int):
        self.at, self.code, self.labels, self.lits = at, [], {}, []

    @property
    def pc(self) -> int:
        return self.at + 4 * len(self.code)

    def label(self, n: str) -> None:
        self.labels[n] = self.pc

    def w(self, v: int) -> None:
        self.code.append(v)

    def dp(self, op: int, rd: int, rn: int, *, i: int | None = None, r: int = 0, sh: int = 0, s: int = 0, c: str = "al") -> None:
        self.w(CC[c] << 28 | (1 << 25 | _imm(i) if i is not None else sh << 4 | r) | op << 21 | s << 20 | rn << 16 | rd << 12)

    def mov(self, rd, **k): self.dp(13, rd, 0, **k)
    def add(self, rd, rn, **k): self.dp(4, rd, rn, **k)
    def sub(self, rd, rn, **k): self.dp(2, rd, rn, **k)
    def and_(self, rd, rn, **k): self.dp(0, rd, rn, **k)
    def cmp(self, rn, **k): self.dp(10, 0, rn, s=1, **k)
    def tst(self, rn, **k): self.dp(8, 0, rn, s=1, **k)
    def mul(self, rd, rm, rs): self.w(0xE0000090 | rd << 16 | rs << 8 | rm)

    def ldr(self, rt, rn, o=0, c="al"): self.w(CC[c] << 28 | 0x05900000 | rn << 16 | rt << 12 | o)
    def str_(self, rt, rn, o=0, c="al"): self.w(CC[c] << 28 | 0x05800000 | rn << 16 | rt << 12 | o)
    def ldrh(self, rt, rn, o=0): self.w(0xE1D000B0 | rn << 16 | rt << 12 | (o >> 4) << 8 | o & 15)
    def strh(self, rt, rn, o=0): self.w(0xE1C000B0 | rn << 16 | rt << 12 | (o >> 4) << 8 | o & 15)
    def ldrb(self, rt, rn, o=0): self.w(0xE5D00000 | rn << 16 | rt << 12 | o)
    def ldm(self, rn, regs): self.w(0xE8900000 | rn << 16 | sum(1 << r for r in regs))
    def stm(self, rn, regs): self.w(0xE8800000 | rn << 16 | sum(1 << r for r in regs))
    def push(self, regs): self.w(0xE92D0000 | sum(1 << r for r in regs))
    def pop(self, regs, c="al"): self.w(CC[c] << 28 | 0x08BD0000 | sum(1 << r for r in regs))

    def b(self, to, c="al", link=0): self.code.append((CC[c] << 28 | 0x0A000000 | link << 24, to))
    def bl(self, to): self.b(to, link=1)
    def lit(self, rt, v): self.code.append((0xE59F0000 | rt << 12, "lit", v))
    def adr(self, rt, name): self.code.append((0xE28F0000 | rt << 12, "adr", name))

    def words(self) -> list[int]:
        pool = self.pc
        out = []
        for i, x in enumerate(self.code):
            a = self.at + 4 * i
            if isinstance(x, int):
                out.append(x)
            elif x[1] == "lit":
                if x[2] not in self.lits:
                    self.lits.append(x[2])
                out.append(x[0] | (pool + 4 * self.lits.index(x[2]) - a - 8))
            elif x[1] == "adr":
                out.append(x[0] | _imm(self.labels[x[2]] - a - 8))
            else:
                t = self.labels[x[1]] if isinstance(x[1], str) else x[1]
                out.append(x[0] | ((t - a - 8) >> 2) & 0xFFFFFF)
        return out + self.lits


R0, R1, R2, R3, R4, R5, R6, R7, R8, R12, SP, LR, PC = 0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15
ACTIVE, FLAGS, CROP, DROP, STATE, VER = range(0, 24, 4)
CONFIG = CAVES["get"][0] + CAVES["get"][1] - 24        # our six words of memory, zero in the file except VERSION


def _submit_and_read() -> tuple[list[int], int]:
    """Runs in the interrupt that queues one raw picture: r0 = channel, r1 = transfer list."""
    a = Asm(CAVES["submit"][0])
    a.lit(R12, CONFIG); a.ldr(R2, R12, ACTIVE); a.cmp(R2, i=0); a.b(SUBMIT, "eq")
    a.push((R4, R5, R6, LR))
    a.ldr(R4, R1, 0x48)                                 # footer: ..., +0x10 picture number, +0x14 image bytes
    a.ldr(R5, R4, 0x10); a.ldr(R2, R12, DROP)
    a.mov(R3, i=1); a.tst(R2, r=R3, sh=R5 << 4 | 1)      # bit `number`
    a.mov(R0, i=0, c="ne"); a.pop((R4, R5, R6, PC), "ne")
    a.ldr(R2, R12, CROP); a.mov(R3, i=ROW); a.mul(R2, R3, R2)
    a.lit(R5, DEPTH_STATE)
    for buf, entry in ((0x80, 0x00), (0x84, 0x24)):     # each half runs from the outer edge to the centre
        a.ldr(R6, R5, buf); a.add(R6, R6, i=0x80); a.add(R6, R6, r=R2); a.str_(R6, R1, entry)
    a.lit(R3, HALF); a.sub(R3, R3, r=R2); a.str_(R3, R1, 0x08); a.str_(R3, R1, 0x2C)
    a.add(R3, R3, r=R3); a.str_(R3, R4, 0x14)
    a.pop((R4, R5, R6, LR)); a.b(SUBMIT)
    read = a.pc                                         # r0 = microcode word at [r5], or 0xFF000000 if the chip does not answer
    a.push((R3, LR)); a.ldr(R1, R5, 0); a.mov(R0, i=4); a.mov(R2, i=0); a.bl(REG_WRITE)
    a.mov(R1, r=SP); a.mov(R0, i=6); a.bl(REG_READ)
    a.cmp(R0, i=0); a.ldrh(R0, SP, 0); a.mov(R0, i=0xFF000000, c="eq"); a.pop((R3, PC))
    return a.words(), read


def _set() -> list[int]:
    a = Asm(CAVES["set"][0])
    a.push((R4, LR)); a.cmp(R0, i=0); a.b("done", "ne")
    a.cmp(R3, i=0); a.b("args", "eq")
    a.mov(R0, i=0x14); a.bl(REJECT); a.mov(R0, i=0); a.pop((R4, PC))
    a.label("args")
    a.cmp(R2, i=16); a.mov(R0, i=0x13, c="cc"); a.b("end", "cc")
    a.mov(R0, i=3)
    a.ldr(R2, R1, 0); a.lit(R3, KEY); a.cmp(R2, r=R3); a.b("end", "ne")
    a.ldr(R2, R1, 4); a.cmp(R2, i=1); a.b("end", "hi")
    a.ldr(R3, R1, 8); a.cmp(R3, i=MAX_CROP); a.b("end", "hi"); a.tst(R3, i=1); a.b("end", "ne")
    a.ldr(R4, R1, 12); a.cmp(R4, i=0x400); a.b("end", "cs")
    a.lit(R12, CONFIG)
    a.str_(R2, R12, FLAGS); a.str_(R3, R12, CROP); a.str_(R4, R12, DROP)
    a.mov(R0, i=1); a.str_(R0, R12, ACTIVE); a.mov(R0, i=0)
    a.label("end"); a.bl(STATUS)
    a.label("done"); a.mov(R0, i=1); a.pop((R4, PC))
    return a.words()


def _get_and_register() -> tuple[list[int], int]:
    a = Asm(CAVES["get"][0])
    a.push((R4, LR)); a.cmp(R0, i=0); a.b("done", "ne")
    a.cmp(R3, i=24); a.b("short", "cc")
    a.lit(R0, CONFIG); a.mov(R1, i=24); a.bl(REPLY); a.mov(R0, i=0); a.b("end")
    a.label("short")
    a.cmp(R3, i=0); a.b("nothing", "eq"); a.lit(R0, CONFIG); a.mov(R1, i=0); a.bl(REPLY)
    a.label("nothing"); a.mov(R0, i=0x12)
    a.label("end"); a.bl(STATUS)
    a.label("done"); a.mov(R0, i=1); a.pop((R4, PC))
    reg = a.pc                                          # replaces one call to REGISTER: does that one, then ours
    a.push((R4, LR)); a.bl(REGISTER)
    a.mov(R0, i=0x57); a.lit(R1, CAVES["set"][0]); a.bl(REGISTER)
    a.mov(R0, i=0x58); a.lit(R1, CAVES["get"][0]); a.bl(REGISTER)
    a.pop((R4, PC))
    return a.words(), reg


def _plan(read: int) -> list[int]:
    """Runs just before the depth sensor starts, while it is stopped. Returns 0 (start refused) if a write cannot be confirmed."""
    a = Asm(CAVES["plan"][0])
    a.lit(R12, CONFIG); a.ldr(R2, R12, ACTIVE); a.cmp(R2, i=0); a.b(VAR_SET, "eq")
    a.push((R3, R4, R5, R6, R7, LR))                    # r3's slot is scratch
    a.mov(R0, i=3); a.bl(PLAN_ID)
    a.lit(R4, CONFIG); a.mov(R7, i=14)
    a.cmp(R0, i=3); a.b("store", "hi")
    a.adr(R5, "table"); a.add(R5, R5, r=R0, sh=3 << 3)  # 8 bytes per plan
    a.ldr(R2, R4, FLAGS); a.tst(R2, i=1)
    a.ldr(R6, R5, 4); a.mov(R6, r=R6, sh=16 << 3 | 2, c="ne")  # low half = stock word, high half = jump
    a.w(0xE6FF6076)                                     # uxth r6, r6
    a.bl(read); a.cmp(R0, r=R6); a.b("good", "eq")
    a.ldrh(R1, R5, 4); a.cmp(R0, r=R1); a.ldrh(R1, R5, 6)
    a.cmp(R0, r=R1, c="ne"); a.b("store", "ne")         # neither stock nor ours: some other plan, leave it alone
    a.ldr(R1, R5, 0); a.mov(R0, i=0); a.mov(R2, i=0); a.bl(REG_WRITE)
    a.mov(R1, r=R6); a.mov(R0, i=2); a.mov(R2, i=0); a.bl(REG_WRITE)
    a.mov(R1, i=0xC4); a.mov(R0, i=0x0C); a.mov(R2, i=0); a.bl(REG_WRITE)
    a.bl(read); a.cmp(R0, r=R6); a.b("good", "eq")
    a.mov(R7, i=15); a.str_(R7, R4, STATE); a.mov(R0, i=0); a.pop((R3, R4, R5, R6, R7, PC))
    a.label("good"); a.ldr(R7, R4, FLAGS); a.add(R7, R7, i=1)
    a.label("store"); a.str_(R7, R4, STATE)
    a.mov(R0, i=4); a.mov(R1, i=1); a.pop((R3, R4, R5, R6, R7, LR)); a.b(VAR_SET)
    a.label("table")
    for _, _, at, to, stock in PLANS:
        a.w(at << 2); a.w((0x8000 | to) << 16 | stock)
    return a.words()


def _extra_settings() -> tuple[dict[str, list[int]], dict[int, tuple[int, int]]]:
    """Code that appends settings 2..4 when the firmware builds its USB configuration, and the three places that call it."""
    R9, R10 = 9, 10
    tab = Asm(CAVES_EXTRA["tables"][0])
    opened = tab.pc                                     # setting -> key of the endpoint table, which only knows settings 0 and 1
    tab.cmp(R8, i=1); tab.mov(R3, r=R8, c="ls"); tab.mov(R3, i=1, c="hi"); tab.w(0xE12FFF1E)
    closed = tab.pc
    tab.cmp(R6, i=1); tab.mov(R3, r=R6, c="ls"); tab.mov(R3, i=1, c="hi"); tab.w(0xE12FFF1E)
    table = tab.pc                                      # companion descriptor fields: burst - 1, multiplier - 1, bytes per interval
    for n in (2, 3, 4):
        burst, mult = SETTINGS[n]
        tab.w(burst - 1 | mult - 1 << 8 | burst * mult * 1024 << 16)

    ep = Asm(CAVES_EXTRA["endpoint"][0])                # r7 = entry {interface, endpoints, 0}, r8 = row of the table; returns 0 on failure
    ep.push((R3, LR))
    ep.mov(R0, i=12); ep.bl(ALLOCATE); ep.str_(R0, R7, 4); ep.cmp(R0, i=0); ep.b("out", "eq")
    ep.mov(R1, i=0); ep.str_(R1, R7, 8); ep.str_(R1, R0, 8)
    ep.mov(R0, i=0x84); ep.mov(R1, i=1); ep.mov(R2, i=0x400); ep.mov(R3, i=1); ep.bl(NEW_ENDPOINT)
    ep.ldr(R1, R7, 4); ep.str_(R0, R1, 0); ep.cmp(R0, i=0); ep.b("out", "eq")
    ep.ldrb(R0, R8, 0); ep.ldrb(R1, R8, 1); ep.ldrh(R2, R8, 2); ep.bl(NEW_COMPANION)
    ep.ldr(R1, R7, 4); ep.str_(R0, R1, 4)
    ep.label("out"); ep.pop((R3, PC))

    iface = Asm(CAVES_EXTRA["interface"][0])            # r9 = setting number
    iface.push((LR,)); iface.sub(SP, SP, i=12)
    iface.mov(R0, i=0); iface.mov(R1, i=0); iface.mov(R2, i=0); iface.stm(SP, (R0, R1, R2))
    iface.mov(R0, i=1); iface.mov(R1, r=R9); iface.mov(R2, i=1); iface.mov(R3, i=0xFF); iface.bl(NEW_INTERFACE)
    iface.str_(R0, R7, 0); iface.cmp(R0, i=0)
    iface.b("out", "eq"); iface.bl(ep.at)
    iface.label("out"); iface.add(SP, SP, i=12); iface.pop((PC,))

    # Runs at the end of the routine that built interface 1: r4 -> total length, r5 = configuration descriptor, r6 = interface entry.
    # r7..r10 are free there. If memory runs out, interface 1 keeps its stock settings.
    s = Asm(CAVES_EXTRA["settings"][0])
    s.push((R3, LR))
    s.mov(R0, i=48); s.bl(ALLOCATE); s.cmp(R0, i=0); s.b("out", "eq")
    s.mov(R10, r=R0); s.ldr(R1, R6, 0x18); s.ldm(R1, (R1, R2, R3)); s.stm(R10, (R1, R2, R3))
    s.add(R7, R10, i=12); s.lit(R8, table); s.mov(R9, i=2)
    s.label("next"); s.bl(iface.at); s.cmp(R0, i=0); s.b("out", "eq")
    s.add(R7, R7, i=12); s.add(R8, R8, i=4); s.add(R9, R9, i=1); s.cmp(R9, i=4); s.b("next", "ls")
    s.str_(R10, R6, 0x18); s.mov(R1, i=4); s.str_(R1, R6, 0x14)
    s.ldr(R1, R4, 0); s.add(R1, R1, i=66); s.str_(R1, R4, 0)
    s.ldrh(R1, R5, 2); s.add(R1, R1, i=66); s.strh(R1, R5, 2)
    s.label("out"); s.mov(R0, r=R6); s.pop((R3, PC))

    bl = lambda at, to: 0xEB000000 | ((to - at - 8) >> 2) & 0xFFFFFF
    sites = {0x2004EECC: (0xE1A00006, bl(0x2004EECC, s.at)),           # mov r0, r6
             0x2002BA88: (0xE1A03008, bl(0x2002BA88, opened)),         # mov r3, r8
             0x2002BBD0: (0xE1A03006, bl(0x2002BBD0, closed))}         # mov r3, r6
    return dict(tables=tab.words(), endpoint=ep.words(), interface=iface.words(), settings=s.words()), sites


def patch_words(extra: bool = False) -> dict[int, tuple[int, int]]:
    """address -> (stock word, new word) for everything that changes except the header checksums."""
    out: dict[int, tuple[int, int]] = {}
    (submit, read), (get, reg) = _submit_and_read(), _get_and_register()
    for name, code in (("submit", submit), ("set", _set()), ("get", get), ("plan", _plan(read))):
        at, size = CAVES[name]
        if 4 * len(code) > size - (24 if name == "get" else 0):
            raise PatchError(f"{name}: {4 * len(code)} bytes do not fit")
        out.update({at + 4 * i: (0, w) for i, w in enumerate(code)})
    out[CONFIG + VER] = (0, VERSION)
    bl = lambda at, to: 0xEB000000 | ((to - at - 8) >> 2) & 0xFFFFFF
    out[0x200120A4] = (SUBMIT, CAVES["submit"][0])                       # pointer used by the picture interrupt
    out[0x20019E4C] = (bl(0x20019E4C, VAR_SET), bl(0x20019E4C, CAVES["plan"][0]))
    out[0x20025B84] = (bl(0x20025B84, REGISTER), bl(0x20025B84, reg))
    if extra:
        codes, sites = _extra_settings()
        for name, code in codes.items():
            at, size = CAVES_EXTRA[name]
            if 4 * len(code) > size:
                raise PatchError(f"{name}: {4 * len(code)} bytes do not fit")
            new = {at + 4 * i: (0, w) for i, w in enumerate(code)}
            if new.keys() & out.keys():
                raise PatchError(f"{name} overlaps")
            out.update(new)
        out.update(sites)
    return out


# --- file handling ---------------------------------------------------------------------------------------------------------------
def strip_signature(data: bytes) -> bytes:
    return data[SIGN:] if data[:4] == b"Sign" else data


def checksums(img: bytes) -> tuple[int, int]:
    """(header, body) CRC32 as the sensor's second loader calculates them."""
    h = bytearray(img[:0x40]); h[8:12] = bytes(4)
    return zlib.crc32(h) & 0xFFFFFFFF, zlib.crc32(img[0x40:]) & 0xFFFFFFFF


def microcode(img: bytes, plan: tuple[int, ...]) -> list[int]:
    """The depth sensor's program in one capture plan: the values written to register 2 after pointer 0."""
    at, size = plan[0] - BASE, plan[1]
    out, on = [], False
    for reg, val in struct.iter_unpack("<2H", img[at + PLAN_HEADER: at + size]):
        if reg == 0:
            if out:
                break
            on = val == 0
        elif reg == 2 and on:
            out.append(val)
    return out


def captures(code: list[int], jump: tuple[int, int] | None = None) -> list[int]:
    """Picture numbers started in the straight run from picture 0 to picture 8, following `jump` (from word, to word)."""
    # "18 n 6" selects picture n. Plans C and D select picture 6 through a register ("18 6" and a later "6").
    first = next(i for i in range(8, len(code) - 2) if code[i:i + 3] == [0x18, 0, 6])
    out, i = [], first
    while i < len(code) - 1:
        if jump and i == jump[0]:
            i = jump[1]
            continue
        if code[i] == 0x18 and code[i + 1] < 10:
            out.append(code[i + 1])
            i += 2
            if out[-1] == 8:
                return out
            continue
        i += 1
    raise PatchError("capture list not understood")


def check_light(stock: bytes, new: bytes, extra: bool = False) -> dict[str, list[int]]:
    """Refuse unless the patched image can only take away light compared with stock. Numbers per plan are returned."""
    allowed = set(patch_words(extra)) | {BASE + 8, BASE + 0x28}
    for o in range(0, len(stock), 4):
        if stock[o:o + 4] != new[o:o + 4] and BASE + o not in allowed:
            raise PatchError(f"unexpected change at {BASE + o:#x}")
    report = {}
    for n, plan in enumerate(PLANS):
        at, size = plan[0] - BASE, plan[1]
        if stock[at + PLAN_HEADER: at + size] != new[at + PLAN_HEADER: at + size]:
            raise PatchError(f"plan {n}: exposures or registers changed")
        code, (_, _, src, dst, word) = microcode(new, plan), plan
        if code[src] != word:
            raise PatchError(f"plan {n}: unexpected word at {src:#x}")
        full, kept = captures(code), captures(code, (src, dst))
        if full != list(range(9)) or kept != [0, 1, 2, 6, 7, 8]:
            raise PatchError(f"plan {n}: pictures {full} -> {kept}")
        report[f"plan {'ABCD'[n]}"] = kept
    return report


def build(data: bytes, *, extra: bool = False, known: dict[str, str] | None = None) -> bytes:
    """Stock SELA_APP (with or without its signature block) -> patched image as it is stored in flash (no signature block)."""
    img = strip_signature(data)
    digest = hashlib.sha256(img).hexdigest()
    if digest not in (STOCK if known is None else known):
        raise PatchError(f"not a known stock file: sha256 {digest}")
    if struct.unpack_from("<2I", img, 8)[0] != checksums(img)[0] or struct.unpack_from("<I", img, 0x28)[0] != checksums(img)[1]:
        raise PatchError("checksums of the stock file are wrong")
    out = bytearray(img)
    for at, (old, new) in patch_words(extra).items():
        have = struct.unpack_from("<I", img, at - BASE)[0]
        if have != old:
            raise PatchError(f"{at:#x}: expected {old:08x}, found {have:08x}")
        struct.pack_into("<I", out, at - BASE, new)
    struct.pack_into("<I", out, 0x28, checksums(out)[1])
    struct.pack_into("<I", out, 8, checksums(out)[0])
    check_light(img, bytes(out), extra)
    return bytes(out)


def transfer_time(setting: int, crop: int = 0) -> float:
    """Milliseconds to send one raw picture in this USB setting: whole intervals of 125 us."""
    burst, mult = SETTINGS[setting]
    return -(-((424 - 2 * crop) * ROW + 152) // (burst * mult * 1024)) * 0.125


def setting_fits(setting: int, crop: int = 0, margin: float = 0.2) -> bool:
    """Is a picture out before the next one arrives, with `margin` to spare? Assumes evenly spread pictures (PICTURE_SPACING)."""
    return transfer_time(setting, crop) <= (1 - margin) * PICTURE_SPACING


def stream_rate(crop: int = 0, drop: int = 0, skip16: bool = False, fps: float = 29.95) -> float:
    """Depth stream in MB/s, footers included."""
    sent = sum(1 for n in range(10) if not drop >> n & 1 and not (skip16 and n in (3, 4, 5)))
    return sent * ((424 - 2 * crop) * ROW + 152) * fps / 1e6


def main() -> None:
    p = argparse.ArgumentParser(description="Patch your own stock Kinect v2 main program (SELA_APP). Writes a file, nothing else.")
    p.add_argument("stock", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--extra-settings", action="store_true", help="add USB settings 2..4 that reserve less bandwidth")
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists already")
    data = a.stock.read_bytes()
    try:
        new = build(data, extra=a.extra_settings)
    except PatchError as e:
        raise SystemExit(f"refused: {e}")
    a.out.write_bytes(new)
    print("in ", hashlib.sha256(strip_signature(data)).hexdigest())
    print("out", hashlib.sha256(new).hexdigest())
    for plan, kept in check_light(strip_signature(data), new, a.extra_settings).items():
        print(f"{plan}: 9 lit pictures in stock, {len(kept)} with flag 1 {kept}")
    if a.extra_settings:
        for n, (burst, mult) in SETTINGS.items():
            k = burst * mult
            print(f"USB setting {n}: {k} packets, {k * 1024 * 8000 / 1e6:.0f} MB/s reserved, {PERIODIC_PACKETS // k} sensor(s) per 5 Gbit/s controller, "
                  f"{'any rows' if setting_fits(n) else 'needs crop >= %d' % next(c for c in range(0, MAX_CROP + 1, 2) if setting_fits(n, c))}")
        print("Stock hosts (Microsoft's runtime, libfreenect2) ask for setting 1 and should keep working, without any saving.")
    print("Unsigned and untested on hardware.")
    print("\n*** FLAG 1 (skip 16 MHz), FIRST USE: photodiode on the emitters, NOBODY in front of the sensor. ***")
    print("*** After every depth start read command 0x58: state 15 means depth is off although the start answered ok. ***")


if __name__ == "__main__":
    main()
