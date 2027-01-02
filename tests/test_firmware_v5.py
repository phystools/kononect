"""The v5 prototype firmware in an instruction simulator. Needs the user's own firmware image; skipped without it."""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "firmware"), str(ROOT / "tests")]
pytest.importorskip("usb")

import kononect_v5 as v5  # noqa: E402
from grab_kinect_firmware import crc16_ps1080  # noqa: E402
from kononect_flasher import V4_MULTISYNC_SPECS, patch_bank_b_to_bulk_3072_v4_multisync  # noqa: E402
from test_multikinect_firmware_sync import _PS1080Sim  # noqa: E402

_IMAGE = Path(os.environ.get("KONONECT_STOCK_1473", ROOT.parent / "kinect_re" / "stock_app_id30.bin"))
needs_image = pytest.mark.skipif(not _IMAGE.is_file(), reason="needs the stock firmware of a Kinect 1473")
SB, PB = 0x07E9, v5.PACE_BLK
SPEC = V4_MULTISYNC_SPECS["1473"]


class Sim(_PS1080Sim):
    """Adds the instructions that the stock code around our routines uses."""

    def run_until(self, start_pc, stop_pcs, max_steps=900):
        self.pc, n = start_pc, 0
        while self.pc not in stop_pcs:
            n += 1
            assert n < max_steps, f"still running at 0x{self.pc:04x}"
            w = self.code[self.pc] if self.pc not in self.stubs else 0xCF00
            op, a, b = w >> 8, (w >> 4) & 15, w & 15
            r = self.r
            if w == 0xBF01 and self.pc not in self.stubs:          # return
                self.pc = self.lr
                continue
            if self.pc in self.stubs or op not in (0xA2, 0xA3, 0x89, 0x6C, 0x7C):
                super().run_until(self.pc, _Other(self.pc), 2)
                continue
            if op == 0xA2:
                r[a] = (r[a] << (b or 16)) & 0xFFFF
            elif op == 0xA3:
                r[a] = r[a] >> (b or 16)
            elif op == 0x89:
                r[a] |= r[b]
            elif op == 0x6C:                                       # indexed by r13
                self.ram[(r[b] + r[13]) & 0xFFFF] = r[a]
            else:
                r[a] = self.ram.get((r[b] + r[13]) & 0xFFFF, 0)
            if op != 0x6C and op != 0x7C:
                self.flag_z = r[a] == 0
            self.pc += 1
        return self.pc


class _Other:
    """Every address but one: makes the parent class do a single step."""

    def __init__(self, pc):
        self.pc, self.first = pc, True

    def __contains__(self, pc):
        if self.first:
            self.first = False
            return False
        return True


@pytest.fixture(scope="module")
def images():
    v4 = patch_bank_b_to_bulk_3072_v4_multisync(_IMAGE.read_bytes(), model="1473")[0]
    return v4, v5.patch_v4_to_v5(v4)


def boot(image: bytes, **stubs) -> Sim:
    w = struct.unpack(f"<{len(image) // 2}H", image)
    sim = Sim({pc: x for pc, x in enumerate(w[v5.CB:v5.CB + 0xCF54])}, {i - 2: w[i] for i in range(0x1C, v5.CB)}, {})
    sim.r[12] = 0x7000
    sim.sent, sim.replies, sim.rx, sim.fail = [], [], [], False

    def i2c(s):
        dev, n = s.r[4], s.r[6]
        s.sent.append((s.ram[dev + 1], s.ram[dev + 2], [s.ram[s.r[5] + k] for k in range(n)], s.ram[s.r[12] + 1]))
        s.r[4] = 0xB100 if s.fail else 0

    def read_words(s):
        for k in range(s.r[6]):
            s.ram[s.r[5] + k] = s.rx[k]

    sim.stubs = {
        0x9B62: i2c, int(SPEC["read_words"]): read_words, int(SPEC["finish_rx"]): lambda s: None, int(SPEC["start_tx"]): lambda s: None,
        int(SPEC["write_words"]): lambda s: s.replies.append([s.ram[s.r[5] + k] for k in range(s.r[6])]), 0x0A8E: lambda s: None,
    }
    return sim


def main_loop(sim: Sim, later: int = 40) -> int:
    """From where the stock task is interrupted to where it goes on, `later` x 125 us after the last picture began. The
    registers that the task needs later must survive."""
    sim.ram[SB + 9] = (sim.ram.get(SB + 12, 0) + later) & 0x3FFF
    sim.r[10], sim.r[11], sp = 0x0E47, 0x0E3F, sim.r[12]
    sim.ram[int(SPEC["apc_enable_addr"])] = 1
    end = sim.run_until(0x4705, {0x4708, 0x4739})
    assert (sim.r[10], sim.r[11], sim.r[12]) == (0x0E47, 0x0E3F, sp)
    return end


def picture(sim: Sim, clock: int) -> None:
    sim.ram[SB + 9], sim.r[3], sp = clock, 0x0A8E, sim.r[12]
    sim.run_until(0x3083, {0x3086})
    assert sim.r[12] == sp


def command(sim: Sim, op: int, payload: bytes = b"") -> dict[str, int]:
    w = 0x0264 - 2 + 5 * op                                        # the firmware's own command table
    entry = [sim.ram[w + k] for k in range(5)]
    sim.rx = list(struct.unpack(f"<{len(payload) // 2}H", payload))
    assert entry[1] == len(sim.rx)
    keep = sim.r[7:13]
    sim.r[4], sim.lr = 0x6000, 0xFFF0
    sim.run_until(entry[0], {0xFFF0})
    assert sim.r[7:13] == keep and sim.r[4] == 0
    return v5.parse_pace(struct.pack("<16H", *sim.replies[-1]))


def lines_of(sim: Sim) -> list[int]:
    for bus_slave in sim.sent:
        assert bus_slave[:2] == (0x5D, 0) and bus_slave[2][0] == 0x09 and bus_slave[3] == 1
    return [x[2][1] << 8 | x[2][2] for x in sim.sent]


@needs_image
def test_only_the_intended_words_change(images):
    v4, new = (struct.unpack(f"<{len(i) // 2}H", i) for i in images)
    code = v5.assemble_v5()["code"]
    allowed = {v5.CB + v5.TEST_ENTRY, SB + 2 + 1} | set(range(v5.CB + code[0], v5.CB + code[0] + len(code[1])))
    allowed |= {v5.CB + 0x4705, v5.CB + 0x4706} | {v5.CB + v5.STAMP_HOOK + k for k in range(4)} | set(range(PB + 2, PB + 18))
    allowed |= {0x264 + 5 * op + k for op in (0x12, 0x18) for k in range(5)}
    assert {i for i, (a, b) in enumerate(zip(v4, new)) if a != b} <= allowed
    assert crc16_ps1080(images[1]) == v5.V5_BANK_B_CRC and len(images[0]) == len(images[1])


@needs_image
def test_nothing_else_enters_the_reused_code(images):
    """No branch or call from outside lands in it, and its only entrance now jumps over it."""
    w = struct.unpack(f"<{len(images[1]) // 2}H", images[1])
    inside = set(range(v5.TEST_ENTRY + 1, v5.TEST_EXIT)) | set(range(v5.STAMP_HOOK + 1, v5.STAMP_HOOK + 4))
    for pc in range(0xCF54):
        if pc in inside:
            continue
        x, h = w[v5.CB + pc], w[v5.CB + pc] >> 12
        if h == 0 and x:
            to = pc + ((x & 0xFFF) ^ 0x800) - 0x800
        elif h == 1:
            to = (pc + 2 * (((x & 0xFFF) ^ 0x800) - 0x800)) & ~1
        elif h == 4:
            to = pc + ((x & 0xFF) ^ 0x80) - 0x80
        else:
            continue
        if to in inside:
            assert pc == v5.TEST_ENTRY - 2 and False, f"0x{pc:04x} -> 0x{to:04x}"
    sim = boot(images[1])
    assert sim.run_until(v5.TEST_ENTRY, {v5.TEST_EXIT}, 3) == v5.TEST_EXIT


@needs_image
def test_off_after_power_on_it_does_what_v4_does(images):
    old, new = boot(images[0]), boot(images[1])
    for i in range(6):
        for s in (old, new):
            s.ram[0x7007] = s.ram[0x7008] = 0
            picture(s, 100 + 145 * i)
        assert main_loop(old) == main_loop(new) == 0x4708
        assert [old.ram[SB + k] for k in range(2, 16)] == [new.ram[SB + k] for k in range(2, 16)]
        assert (new.ram[0x7007], new.ram[0x7008]) == (0, 0)
    assert not new.sent
    # Laser time sharing still holds the stock task back as v4 does
    for s in (old, new):
        s.ram[SB + 2] = 2
    assert main_loop(old) == main_loop(new) == 0x4739


@needs_image
def test_stamp_reaches_the_packet_header(images):
    sim = boot(images[1])
    command(sim, v5.OP_SET_PACE, v5.pace_request(stamp=True))
    copied = []

    def copy_header(s):                                            # stock routine that writes the header into the packet
        copied.append([s.ram.get(s.r[5] + k, 0) for k in range(2 * s.r[6])])

    sim.stubs |= {0xC47A: copy_header, 0x3A52: lambda s: s.r.__setitem__(4, 0), 0x3A5E: lambda s: s.r.__setitem__(4, 0)}
    for n, clock in enumerate((5, 16383, 145)):
        picture(sim, clock)
        # The stock code goes on: it stores its own time (r0, r1) in the header at 0x30AF, which hid our stamp in the first
        # version, then completes the header. r8: packet counter, r14: 3 x 32 bits
        for k in range(3, 16):
            sim.ram[0x7000 + k] = 0
        sim.r[0], sim.r[1] = 0x1111, 0x2222
        assert sim.run_until(0x30AF, {0x30BB}) == 0x30BB and sim.r[12] == 0x7000
        sim.r[8], sim.r[14], sim.r[7], sim.r[11] = 0x6800, 3, 0x01F0, 0x6900
        sim.run_until(0x30BB, {0x3105})
        assert copied[-1][4:6] == [clock, n + 1]
    command(sim, v5.OP_SET_PACE, v5.pace_request(stamp=False))
    sim.r[0], sim.r[1] = 0x1111, 0x2222
    sim.run_until(0x30AF, {0x30BB})
    assert [sim.ram[0x7007], sim.ram[0x7008]] == [0x1111, 0x2222]      # off: the stock value


@needs_image
def test_pace_keeps_the_average_with_its_fraction(images):
    sim = boot(images[1])
    state = command(sim, v5.OP_SET_PACE, v5.pace_request(lines=1809.73))
    assert state["lines"] == 1809 and state["fraction"] == round(0.73 * 65536)
    now = []
    for i in range(400):
        picture(sim, (i * 262) & 0x3FFF)
        for _ in range(3):                                         # the main loop comes by several times per picture
            main_loop(sim)
        now.append(lines_of(sim)[-1])
    assert set(now) == {1809, 1810}
    assert abs(sum(now) / len(now) - 1809.73) < 0.003
    assert len(sim.sent) <= 400                                    # at most one write per picture


@needs_image
def test_phase_shift_and_every_nth_picture(images):
    sim = boot(images[1])
    command(sim, v5.OP_SET_PACE, v5.pace_request(lines=1000, slew_pictures=3, slew_lines=-20, every=4, other_lines=1920))
    now = []
    for i in range(12):
        picture(sim, i)
        main_loop(sim)
        now.append(lines_of(sim)[-1])
    assert now == [980, 980, 980, 1920, 1000, 1000, 1000, 1920, 1000, 1000, 1000, 1920]
    assert command(sim, v5.OP_GET_PACE)["slew_pictures"] == 0


@needs_image
@pytest.mark.parametrize("clock", [100, 16380])                        # also where the 14 bit clock starts again
def test_exposure_is_not_written_when_a_picture_begins(images, clock):
    sim = boot(images[1])
    command(sim, v5.OP_SET_PACE, v5.pace_request(lines=1000))
    picture(sim, clock)
    for later in (0, 1, v5.WRITE_DELAY - 1):
        main_loop(sim, later)
        assert not sim.sent
    main_loop(sim, v5.WRITE_DELAY)
    main_loop(sim, v5.WRITE_DELAY + 5)
    assert lines_of(sim) == [1000]


@needs_image
def test_write_once_sets_the_exposure_and_stops(images):
    sim = boot(images[1])
    command(sim, v5.OP_SET_PACE, v5.pace_request(lines=1664, once=True))
    for i in range(4):
        picture(sim, 300 * i)
        main_loop(sim)
    s = command(sim, v5.OP_GET_PACE)
    assert lines_of(sim) == [1664] and s["pace"] == 0 and s["revision"] == v5.REVISION


@needs_image
def test_nonsense_and_errors_leave_the_sensor_alone(images):
    sim = boot(images[1])
    for lines in (0, 63, 2561, 65535):
        sim.rx = []
        command(sim, v5.OP_SET_PACE, struct.pack("<8H", 0, 1, lines, 0, 0, 0, 0, 0))
        picture(sim, 1)
        main_loop(sim)
    assert not sim.sent
    sim.fail = True                                                # the bus does not answer
    command(sim, v5.OP_SET_PACE, v5.pace_request(lines=1200))
    for i in range(5):
        picture(sim, i)
        main_loop(sim)
    s = command(sim, v5.OP_GET_PACE)
    assert s["errors"] == 5 and s["writes"] == 0 and s["written_lines"] == 0


def test_request_is_checked_on_the_pc_too():
    with pytest.raises(ValueError):
        v5.pace_request(lines=5000)
    with pytest.raises(ValueError):
        v5.pace_request(lines=1000, every=2, other_lines=9000)
    assert struct.unpack("<8H", v5.pace_request(lines=999.999999))[2:4] == (1000, 0)


@needs_image
def test_refuses_other_images(images):
    with pytest.raises(RuntimeError):
        v5.patch_v4_to_v5(images[1])
    with pytest.raises(RuntimeError):
        v5.patch_bank_b_to_v5(images[0][:-2] + b"\0\0")


# --- the flasher, against a Kinect made of a dictionary ------------------------------------------------------------------------
class _Device:
    def __init__(self, bank_b: bytes, monkeypatch):
        import kononect_flasher as fl

        self.bank_b, self.log = bank_b, []
        self.version = 0x01020810
        monkeypatch.setattr(fl, "open_client", lambda device_index=0: (object(), self))
        monkeypatch.setattr(fl, "try_cmd", lambda *a: {"err": 0, "hex": "00"})
        monkeypatch.setattr(fl, "parse_version", lambda b: {"chip_id": "0x00212020", "chip_name": "PS1080A6"})
        monkeypatch.setattr(fl, "get_full_file_list", lambda c: self.files())
        monkeypatch.setattr(fl, "get_file_list", lambda c: self.files())
        monkeypatch.setattr(fl, "read_flash_range", lambda c, off, n, label="": self.bank_b if off == 0x060000 else b"\xff" * (2 * n))
        monkeypatch.setattr(fl, "delete_file", lambda c, i: self.log.append(("delete", i)))
        monkeypatch.setattr(fl, "upload_file", self.upload)
        monkeypatch.setattr(fl, "verify_bulk_after_reboot", lambda device_index=0: False)
        monkeypatch.setattr(fl.usb.util, "release_interface", lambda *a: None)
        self.main = fl.main

    def files(self):
        return [{"id": 8, "type": 6, "offset": 0x010000, "size_words": 66044, "size_bytes": 132088, "crc": 0xEB35, "version_int": 0x01020708},
                {"id": 31, "type": 16, "offset": 0x029000, "size_words": 2, "size_bytes": 4, "crc": 0x84C0, "version_int": 1},
                {"id": 30, "type": 6, "offset": 0x060000, "size_words": len(self.bank_b) // 2, "size_bytes": len(self.bank_b),
                 "crc": crc16_ps1080(self.bank_b), "version_int": self.version}]

    def upload(self, c, offset, kind, version, blob, attr=0):
        self.log.append(("upload", offset, kind, version))
        self.bank_b = blob

    def send_cmd(self, *a):
        return 0, b""


def _flash(monkeypatch, tmp_path, *args):
    monkeypatch.setattr(sys, "argv", ["flasher", "--install", "--backup-dir", str(tmp_path), *args])


@needs_image
@pytest.mark.parametrize("start", ["stock", "v4"])
def test_flasher_installs_and_restores_v5(images, monkeypatch, tmp_path, start):
    before = _IMAGE.read_bytes() if start == "stock" else images[0]
    d = _Device(before, monkeypatch)
    _flash(monkeypatch, tmp_path, "--firmware", "v5_pace", "--yes")
    assert d.main() == 0 and d.bank_b == images[1]
    assert d.log == [("delete", 30), ("upload", 0x060000, 6, d.version)]                     # only Bank B
    saved = list(tmp_path.glob(f"kinect_1473_{start}*"))
    assert len(saved) == 1 and saved[0].read_bytes() == before
    monkeypatch.setattr(sys, "argv", ["flasher", "--restore", str(saved[0]), "--yes"])
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setitem(sys.modules, "kononect.led", None)                                   # no real LED commands from a test
    assert d.main() == 0 and d.bank_b == before


@needs_image
def test_flasher_replaces_an_older_v5_only_with_a_backup(images, monkeypatch, tmp_path):
    import grab_kinect_firmware as gr

    old = images[1][:-2] + b"\x12\x34"
    monkeypatch.setattr(v5, "OLD_V5_BANK_B_CRCS", (crc16_ps1080(old),))
    known = next(v for k, v in gr.VERIFIED_PROFILES.items() if k[3] == v5.V5_BANK_B_CRC)
    monkeypatch.setitem(gr.VERIFIED_PROFILES, ("0x00212020", 0x060000, 66064, crc16_ps1080(old)), known)
    d = _Device(old, monkeypatch)
    wrong, right = tmp_path / "wrong.bin", tmp_path / "v4.bin"
    wrong.write_bytes(old), right.write_bytes(images[0])
    for extra in ([], ["--base", str(wrong)]):
        _flash(monkeypatch, tmp_path, "--firmware", "v5_pace", "--yes", *extra)
        d.main()
        assert not d.log
    _flash(monkeypatch, tmp_path, "--firmware", "v5_pace", "--yes", "--base", str(right))
    assert d.main() == 0 and d.bank_b == images[1]


@needs_image
def test_flasher_needs_the_prototype_by_name_and_consent(images, monkeypatch, tmp_path):
    d = _Device(images[0], monkeypatch)
    _flash(monkeypatch, tmp_path, "--yes")                                                   # default: v4, already there
    d.main()
    assert not d.log
    _flash(monkeypatch, tmp_path, "--firmware", "v5_pace")                                   # no --yes, no terminal
    d.main()
    assert not d.log
    d = _Device(images[1], monkeypatch)                                                      # already v5
    _flash(monkeypatch, tmp_path, "--firmware", "v5_pace", "--yes")
    assert d.main() == 1 and not d.log
