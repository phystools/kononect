"""Unit tests for Kinect UAC Microphone Array retention & volatile RAM bootloader (`kononect/audio_mic.py`)."""
from __future__ import annotations

from pathlib import Path
import struct
import pytest

from kononect import audio_mic as am


def _make_fake_uac_fw(size: int = 0x5000, *, magic: int = am.FW_MAGIC_AUDIOS, base_addr: int = am.FW_EXPECTED_BASE_ADDR) -> bytes:
    """Build a syntactically valid fake Kinect UAC firmware image for offline unit tests."""
    assert size >= 48
    hdr = struct.pack(
        "<IHHHHIII",
        magic,
        1,        # ver_minor
        2,        # ver_major
        709,      # ver_release
        0,        # ver_patch
        base_addr,
        size,
        base_addr + 0x30,
    )
    body = bytes((i * 37) & 0xFF for i in range(size - len(hdr)))
    return hdr + body


def test_parse_uac_firmware_header_valid_and_rejects_corrupt() -> None:
    fw = _make_fake_uac_fw(size=0x4800)
    hdr = am.parse_uac_firmware_header(fw)
    assert hdr.magic == am.FW_MAGIC_AUDIOS
    assert hdr.version_str == "2.1.709.0"
    assert hdr.base_addr == 0x00080000
    assert hdr.size == 0x4800
    assert hdr.entry_addr == 0x00080030

    with pytest.raises(ValueError, match="magic"):
        am.parse_uac_firmware_header(_make_fake_uac_fw(magic=0xDEADBEEF))
    with pytest.raises(ValueError, match="size mismatch"):
        am.parse_uac_firmware_header(fw[:-16])
    with pytest.raises(ValueError, match="base_addr"):
        am.parse_uac_firmware_header(_make_fake_uac_fw(base_addr=0x00010000))
    with pytest.raises(ValueError, match="too small"):
        am.parse_uac_firmware_header(b"tiny")


def test_extract_audios_bin_from_synthetic_pirs_container() -> None:
    fw = _make_fake_uac_fw(size=0x2400)  # 3 clusters (0x3000)
    n_clust = (len(fw) + 0xFFF) // 0x1000
    start = 0xC000
    start_clust = 2
    total_len = start + (start_clust + n_clust + 2) * 0x1000
    pirs = bytearray(total_len)
    pirs[0:4] = b"PIRS"
    # path_ind == 0xFFFF at 0xC032 -> start=0xC000, hash_stride=0x1000
    struct.pack_into(">H", pirs, 0xC032, 0xFFFF)

    # Directory entry 0 at `start` (64 bytes): `audios.bin`
    name = b"audios.bin"
    entry = bytearray(64)
    entry[: len(name)] = name
    entry[40] = len(name)  # regular file (bit 7 = 0)
    struct.pack_into("<HBHBHB", entry, 41, n_clust, 0, n_clust, 0, start_clust, 0)
    struct.pack_into(">HL", entry, 50, 0xFFFF, len(fw))
    pirs[start : start + 64] = entry

    # Place file payload into clusters start_clust .. start_clust + n_clust - 1
    data_off = start + start_clust * 0x1000
    pirs[data_off : data_off + len(fw)] = fw

    extracted = am.extract_audios_bin_from_pirs(bytes(pirs))
    assert extracted == fw


def test_upload_via_libusb_exact_protocol_sequence() -> None:
    fw = _make_fake_uac_fw(size=0x4400)  # 1 full 16 KB block (0x4000) + 1 KB tail (0x400)
    hdr = am.parse_uac_firmware_header(fw)

    class _FakeUsbDev:
        def __init__(self) -> None:
            self.writes: list[tuple[int, bytes]] = []
            self.replies: list[bytes] = []
            self._cur_tag = 0
            self._expected_data = 0
            self._rx_buf = bytearray()

        def set_configuration(self) -> None:
            return

        def write(self, ep: int, data: bytes, timeout: int = 1000) -> int:
            raw = bytes(data)
            self.writes.append((ep, raw))
            assert ep == 0x01
            if self._expected_data > 0:
                assert len(raw) <= am.FW_BULK_PACKET_BYTES
                self._rx_buf.extend(raw)
                self._expected_data -= len(raw)
                if self._expected_data == 0:
                    self.replies.append(struct.pack("<III", am.BL_REPLY_MAGIC, self._cur_tag, 0))
            else:
                magic, tag, nbytes, cmd, addr, unk = struct.unpack("<IIIIII", raw)
                assert magic == am.BL_CMD_MAGIC
                assert unk == 0
                self._cur_tag = tag
                if cmd == 0x00:
                    assert nbytes == 0x60 and addr == 0x15
                    self.replies.append(b"\x02\x00" * 48)
                    self.replies.append(struct.pack("<III", am.BL_REPLY_MAGIC, tag, 0))
                elif cmd == 0x03:
                    self._expected_data = nbytes
                elif cmd == 0x04:
                    assert nbytes == 0 and addr == hdr.entry_addr
                    self.replies.append(struct.pack("<III", am.BL_REPLY_MAGIC, tag, 0))
                else:
                    raise AssertionError(f"Unexpected cmd {cmd:#x}")
            return len(raw)

        def read(self, ep: int, length: int, timeout: int = 1000) -> bytes:
            assert ep == 0x81
            return self.replies.pop(0)

    fake = _FakeUsbDev()
    elapsed_ms = am._upload_via_libusb(fake, fw, hdr)
    assert elapsed_ms >= 0.0
    assert bytes(fake._rx_buf) == fw
    # Expect: 1 version cmd + 1st block hdr + 32 packets + 2nd block hdr + 2 packets + 1 jump cmd = 38 writes
    assert len(fake.writes) == 1 + 1 + 32 + 1 + 2 + 1
    assert not fake.replies


def test_ensure_kinect_microphone_ready_fast_path_when_already_active(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am, "find_os_kinect_microphone", lambda: "Microphone Array (Kinect USB Audio)")
    monkeypatch.setattr(am, "_find_usb_audio_pid", lambda device_index=0: (0x02BB, "ready"))
    monkeypatch.setattr(am, "find_uac_firmware", lambda explicit_path=None: None)

    st = am.ensure_kinect_microphone_ready(auto_fetch=False, verbose=False)
    assert st.state == "ready"
    assert st.usb_pid == 0x02BB
    assert st.os_mic_device == "Microphone Array (Kinect USB Audio)"
    assert st.booted_now is False


def test_lazy_kononect_exports_for_audio_mic() -> None:
    import kononect

    assert kononect.ensure_kinect_microphone_ready is am.ensure_kinect_microphone_ready
    assert kononect.probe_kinect_microphone is am.probe_kinect_microphone
    assert kononect.KinectMicStatus is am.KinectMicStatus
