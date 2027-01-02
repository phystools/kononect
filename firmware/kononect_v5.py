"""`bulk_3072_v5_pace`: prototype firmware for the Xbox 360 Kinect 1473, built on `bulk_3072_v4_multisync`.

PROTOTYPE. Can be tried in volatile memory first: `kononect_ram.py`.

Everything v4 does stays: lossless streams, 3072-byte USB packets, laser time sharing, its two sync commands. New:

1. **Depth pictures carry a time stamp.** Color pictures have the chip's clock in bytes 8-11 of their first packet, depth
   pictures carry zero. v5 puts the USB frame clock there (125 us steps) and the number of the picture. All Kinects on one
   USB controller share that clock, so their pictures are on one time axis without guessing.
2. **Depth pictures at an exact pace.** The exposure of the infrared sensor, in lines of 18.14 us, sets how long a picture
   takes. v5 sets it anew for every picture, with a fraction: 1809.73 lines means 1809 or 1810, in the right mixture. That
   keeps depth exactly in step with color, or with another Kinect.
   Every n-th picture can have another exposure, for example a long one for dark surfaces among short ones for fast movement.

Both are off after power-on. The new code runs only while the depth stream runs, so a mistake in it cannot keep the
Kinect from starting up and being flashed back.

It does not touch the laser, its current or its safety checks. It writes one register only: the infrared sensor's exposure
(0x09), limited to 64..2560 lines.

    python kononect_v5.py BANK_B.bin OUT.bin      # build from your own backup (stock, v3 or v4); sends nothing to a device
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

try:
    from grab_kinect_firmware import crc16_ps1080
    from kononect_flasher import (
        BANK_B_WORDS, MODDED_V4_BANK_B_CRC, V4_MULTISYNC_SPECS, PS1080Asm, assemble_v4_multisync_caves,
        patch_bank_b_to_bulk_3072_v4_multisync,
    )
except ImportError:  # imported as `firmware.kononect_v5`
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from grab_kinect_firmware import crc16_ps1080
    from kononect_flasher import (
        BANK_B_WORDS, MODDED_V4_BANK_B_CRC, V4_MULTISYNC_SPECS, PS1080Asm, assemble_v4_multisync_caves,
        patch_bank_b_to_bulk_3072_v4_multisync,
    )

V5_BANK_B_CRC = 0x0C4B            # Kinect 1473
OLD_V5_BANK_B_CRCS = (0xD1E9,)     # revision 0, 2027-01-01
PACE_MAGIC = 0x3550               # "P5"
OP_GET_PACE, OP_SET_PACE = 0x12, 0x18
LINES_MIN, LINES_MAX = 64, 2560
REVISION = 1                      # 0: the first flashed v5, which wrote the exposure at the very start of a picture
# The sensor takes over a new exposure when a picture starts, and that is when the firmware learns of the picture. So wait, or
# it is chance which picture gets the new value. In steps of 125 us; less than the shortest picture (132 rows, 5.4 ms).
WRITE_DELAY = 24
PACE_ONCE = 2

# Kinect 1473, firmware 5.1.4, Bank B
CB = 0x098C                       # position of code address 0 in the file
# The firmware contains a generator of test pictures for both USB pipes (parameter 0x0300). Nothing uses it. Its variables
# and its body are the room for the new code.
TEST_ENTRY, TEST_EXIT, TEST_ENTRY_WORD = 0x3464, 0x35FF, 0x2DBA
ROOM, ROOM_END = 0x3466, 0x35FE
# r2 = r12 + 7; [r2] = r0, r1; on to 0x30BB
STAMP_HOOK, STAMP_STOCK, STAMP_RESUME = 0x30AF, [0xA627, 0x802C, 0x6802, 0x0009], 0x30BB
PACE_BLK = 0x03AE                 # 16 words of data memory: 0x03AE..0x03BD
WRITE_I2C, OPEN_I2C = 0x9B62, 0x97EC
IR_SENSOR, IR_BUS, REG_EXPOSURE = 0x5D, 0, 0x09

PACE_FIELDS = ("magic", "stamp", "pace", "lines", "fraction", "slew_pictures", "slew_lines", "every", "other_lines",
               "acc", "nth", "last_picture", "written_lines", "writes", "errors", "revision")


def assemble_v5() -> dict[str, tuple[int, list[int]]]:
    """The new routines: address and words of each. All use only the registers their places leave free."""
    spec = V4_MULTISYNC_SPECS["1473"]
    sb, pb = int(spec["sync_blk"]), PACE_BLK  # type: ignore[arg-type]
    gate = assemble_v4_multisync_caves(spec)["apc_gate_pc"][0]
    a = PS1080Asm(ROOM)

    # 1. First packet of a depth picture (interrupt), where the stock code stores its own time of the picture in the header:
    #    always zero, because the register it takes it from is never filled. Bytes 8-11 are [r12+7], [r12+8]. v4 has noted the
    #    clock and counted the picture a few instructions earlier. Free here: r0-r5, r13.
    stamp = a.pc
    a.mov16(13, pb + 1)
    a.ld(13, 13, 0)
    a.movi(2, 7)
    a.add(2, 12)
    a.cmpi(13, 0)
    a.bcc("beq", "stock_time")
    a.mov16(4, sb + 12)
    a.ld(0, 4, 0)                                   # USB frame clock, 125 us
    a.ld(1, 4, 1)                                   # number of the picture
    a.label("stock_time")
    a.st32(2, 0)                                    # r0, r1
    a.mov16(13, STAMP_RESUME)
    a.jr(13)

    # 2. Once per picture, from the main loop: the exposure of the next one. Free here: r4-r9, r13 (saved by the routine
    #    that this is called from). Then on to v4's gate.
    pace = a.pc
    a.mov16(7, pb)
    a.ld(4, 7, 2)
    a.cmpi(4, 0)
    a.bcc("beq", "out")
    a.mov16(5, sb + 13)
    a.ld(5, 5, 0)                                   # number of the newest depth picture
    a.mov16(8, pb + 11)
    a.ld(4, 8, 0)
    a.cmp(4, 5)
    a.bcc("beq", "out")
    a.mov16(9, sb + 12)
    a.ld(6, 9, 0)                                   # when the picture started
    a.mov16(9, sb + 9)
    a.ld(4, 9, 0)                                   # now
    a.sub(4, 6)
    a.mov16(6, 0x3FFF)
    a.and_(4, 6)
    a.mov16(6, WRITE_DELAY)
    a.cmp(4, 6)
    a.bcc("blo", "out")                             # too early: look again in the next round of the main loop
    a.st(8, 0, 5)
    a.mov16(9, pb + 4)                              # [0] fraction, [1] slew pictures, [2] slew lines, [3] every
    a.ld(6, 7, 3)                                   # r6 = lines
    a.mov16(13, pb + 9)                             # [0] sum of fractions, [1] nth
    a.ld(4, 13, 0)
    a.ld(5, 9, 0)
    a.add(4, 5)
    a.st(13, 0, 4)
    a.cmp(4, 5)
    a.bcc("bhs", "no_carry")
    a.addi(6, 1)
    a.label("no_carry")
    a.ld(5, 9, 3)
    a.cmpi(5, 0)
    a.bcc("beq", "no_other")
    a.ld(4, 13, 1)
    a.addi(4, 1)
    a.cmp(4, 5)
    a.bcc("blo", "not_yet")
    a.mov16(4, pb + 8)
    a.ld(6, 4, 0)
    a.movi(4, 0)
    a.label("not_yet")
    a.st(13, 1, 4)
    a.label("no_other")
    a.ld(5, 9, 1)
    a.cmpi(5, 0)
    a.bcc("beq", "no_slew")
    a.addi(5, -1)
    a.st(9, 1, 5)
    a.ld(5, 9, 2)
    a.add(6, 5)
    a.label("no_slew")
    a.mov16(5, LINES_MIN)
    a.cmp(6, 5)
    a.bcc("blo", "out")                             # nonsense: leave the sensor as it is
    a.mov16(5, LINES_MAX + 1)
    a.cmp(6, 5)
    a.bcc("bhs", "out")
    a.ld(4, 8, 1)
    a.cmp(4, 6)
    a.bcc("beq", "out")                             # unchanged
    a.mov(9, 6)
    a.addi(12, -8)                                  # [1] argument, [2..7] bus handle, [8..10] register, high, low byte
    a.addi(12, -3)
    a.mov(4, 12)
    a.addi(4, 2)
    a.mov16(5, IR_SENSOR)
    a.movi(6, IR_BUS)
    a.mov16(13, OPEN_I2C)
    a.callr(13)
    a.mov(5, 12)
    a.addi(5, 7)
    a.addi(5, 1)
    a.mov16(4, REG_EXPOSURE)                        # not movi: 8 to 15 would load -8 to -1
    a.st(5, 0, 4)
    a.mov(4, 9)
    a.emit(0xA348)                                  # r4 >>= 8
    a.st(5, 1, 4)
    a.mov16(4, 0x00FF)
    a.and_(4, 9)
    a.st(5, 2, 4)
    a.movi(4, 1)
    a.st(12, 1, 4)
    a.mov(4, 12)
    a.addi(4, 2)
    a.movi(6, 3)
    a.mov16(13, WRITE_I2C)
    a.callr(13)
    a.addi(12, 7)
    a.addi(12, 4)
    a.cmpi(4, 0)
    a.bcc("bne", "failed")
    a.st(8, 1, 9)
    a.ld(4, 8, 2)
    a.addi(4, 1)
    a.st(8, 2, 4)
    a.mov16(8, pb + 2)
    a.ld(4, 8, 0)
    a.cmpi(4, PACE_ONCE)
    a.bcc("bne", "out")
    a.movi(4, 0)
    a.st(8, 0, 4)                                   # written once, as asked: done
    a.bra("out")
    a.label("failed")
    a.ld(4, 8, 3)
    a.addi(4, 1)
    a.st(8, 3, 4)
    a.label("out")
    a.mov16(13, gate)
    a.jr(13)

    # 3. Commands. 0x18 takes fields 1-8, both answer with all 16 words.
    op_set = a.pc
    a.mflr(5)
    a.push(7)
    a.push(5)
    a.mov(7, 4)
    a.mov16(5, pb + 1)
    a.mov16(6, 8)
    a.mov16(13, int(spec["read_words"]))  # type: ignore[arg-type]
    a.callr(13)
    a.mov16(4, pb + 12)
    a.movi(5, 0)
    a.st(4, 0, 5)                                   # write the exposure again even if it is the same
    a.bra("answer")
    op_get = a.pc
    a.mflr(5)
    a.push(7)
    a.push(5)
    a.mov(7, 4)
    a.label("answer")
    a.mov(4, 7)
    a.mov16(13, int(spec["finish_rx"]))  # type: ignore[arg-type]
    a.callr(13)
    a.mov(4, 7)
    a.mov16(13, int(spec["start_tx"]))  # type: ignore[arg-type]
    a.callr(13)
    a.mov(4, 7)
    a.mov16(5, pb)
    a.mov16(6, 16)
    a.mov16(13, int(spec["write_words"]))  # type: ignore[arg-type]
    a.callr(13)
    a.movi(4, 0)
    a.ld(5, 12, 1)
    a.ld(7, 12, 2)
    a.addi(12, 2)
    a.jr(5)

    words = a.finalize()
    if ROOM + len(words) > ROOM_END:
        raise RuntimeError(f"v5 code does not fit: {len(words)} words")
    return {"code": (ROOM, words), "stamp": (stamp, []), "pace": (pace, []), "op_set": (op_set, []), "op_get": (op_get, [])}


def patch_v4_to_v5(v4_bank_b: bytes, *, check_crc: bool = True) -> bytes:
    """Kinect 1473 `bulk_3072_v4_multisync` -> `bulk_3072_v5_pace`. Refuses anything else."""
    if len(v4_bank_b) != 2 * BANK_B_WORDS or crc16_ps1080(v4_bank_b) != MODDED_V4_BANK_B_CRC:
        raise RuntimeError("v5 is built from the v4 image of a Kinect 1473 only")
    w = list(struct.unpack(f"<{BANK_B_WORDS}H", v4_bank_b))
    spec = V4_MULTISYNC_SPECS["1473"]
    v4 = assemble_v4_multisync_caves(spec)
    new = assemble_v5()

    def jump(pc: int, old: int, target: int, what: str) -> None:
        """Turn v4's three-word jump to `old` into one to `target`."""
        want = [0x2D00 | (old & 0xFF), 0x3D00 | (old >> 8), 0xBB0D]
        if w[CB + pc:CB + pc + 3] != want:
            raise RuntimeError(f"unexpected code at 0x{pc:04x} ({what})")
        w[CB + pc] = 0x2D00 | (target & 0xFF)
        w[CB + pc + 1] = 0x3D00 | (target >> 8)

    if w[CB + TEST_ENTRY] != TEST_ENTRY_WORD or w[CB + TEST_EXIT] != 0xA646:
        raise RuntimeError("test picture generator not where expected")
    w[CB + TEST_ENTRY] = TEST_EXIT - TEST_ENTRY            # branch: its body is never entered again
    at, code = new["code"]
    w[CB + at:CB + at + len(code)] = code
    if w[CB + STAMP_HOOK:CB + STAMP_HOOK + 4] != STAMP_STOCK:
        raise RuntimeError("header code of depth pictures not where expected")
    at = new["stamp"][0]
    w[CB + STAMP_HOOK:CB + STAMP_HOOK + 4] = [0x2D00 | (at & 0xFF), 0x3D00 | (at >> 8), 0xBB0D, 0xCF00]
    jump(int(spec["apc_hook_pc"]), v4["apc_gate_pc"][0], new["pace"][0], "main loop")  # type: ignore[arg-type]
    w[PACE_BLK + 2:PACE_BLK + 2 + 16] = [PACE_MAGIC] + [0] * 14 + [REVISION]
    for op, pc, n in ((OP_GET_PACE, new["op_get"][0], 0), (OP_SET_PACE, new["op_set"][0], 8)):
        t = 0x0264 + 5 * op
        if any(w[t:t + 5]):
            raise RuntimeError(f"command 0x{op:02x} is taken")
        w[t:t + 5] = [pc, n, 0, 0, 1]
    w[int(spec["sync_blk_file_w"]) + 1] = 5                # type: ignore[arg-type]  # version
    out = struct.pack(f"<{len(w)}H", *w)
    if check_crc and crc16_ps1080(out) != V5_BANK_B_CRC:
        raise RuntimeError(f"unexpected checksum 0x{crc16_ps1080(out):04X} of the v5 image")
    return out


def patch_bank_b_to_v5(bank_b: bytes) -> bytes:
    """From the stock, v3 or v4 image of a Kinect 1473."""
    if crc16_ps1080(bank_b) != MODDED_V4_BANK_B_CRC:
        bank_b = patch_bank_b_to_bulk_3072_v4_multisync(bank_b, model="1473")[0]
    return patch_v4_to_v5(bank_b)


def pace_request(*, stamp: bool = True, lines: float = 0.0, every: int = 0, other_lines: int = 0,
                 slew_pictures: int = 0, slew_lines: int = 0, once: bool = False) -> bytes:
    """Payload of `OP_SET_PACE`. `lines`: exposure with its fraction; 0 leaves the exposure alone.

    For the next `slew_pictures` pictures, `slew_lines` are added: that shifts the phase. `once`: write the exposure a single
    time and leave it there, for going back to the normal one.
    """
    if lines and not LINES_MIN <= lines <= LINES_MAX - 1:
        raise ValueError(f"exposure of {lines} lines is outside {LINES_MIN}..{LINES_MAX - 1}")
    if every and not LINES_MIN <= other_lines <= LINES_MAX:
        raise ValueError("other_lines out of range")
    if slew_pictures and lines and not LINES_MIN <= lines + slew_lines <= LINES_MAX - 1:
        raise ValueError("slew_lines lead out of the range")
    whole = int(lines)
    fraction = int(round((lines - whole) * 65536))
    if fraction == 65536:
        whole, fraction = whole + 1, 0
    return struct.pack("<8H", int(stamp), (PACE_ONCE if once else 1) if lines > 0 else 0, whole, fraction, slew_pictures, slew_lines & 0xFFFF, every, other_lines)


def parse_pace(reply: bytes) -> dict[str, int] | None:
    if len(reply) < 32:
        return None
    d = dict(zip(PACE_FIELDS, struct.unpack_from("<16H", reply)))
    return d if d["magic"] == PACE_MAGIC else None


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    out = patch_bank_b_to_v5(src.read_bytes())
    dst.write_bytes(out)
    print(f"{src.name} (checksum 0x{crc16_ps1080(src.read_bytes()):04X}) -> {dst} (0x{crc16_ps1080(out):04X}, {len(out)} bytes). Nothing was sent to a device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
