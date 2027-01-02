"""Live volatile-only USB isochronous stream benchmarker for Kinect 360 (045E:02AE) via libusb-1.0 ctypes.

Strictly volatile (RAM-only): measures exact real hardware FPS, packet loss, and compressed vs
uncompressed payload sizes over Endpoint 0x81 (Depth) and 0x82 (Video/IR). Resets stream cleanly on exit.
"""

from __future__ import annotations

import ctypes
import struct
import sys
import time
from ctypes import POINTER, Structure, c_int, c_ubyte, c_uint, c_uint8, c_uint16, c_uint32, c_void_p
from pathlib import Path

import libusb_package

VID = 0x045E
PID = 0x02AE
KINECT_AUX_PIDS = (0x02B0, 0x02AD)  # Xbox NUI Motor / Audio (visible on 5V USB even when 12V camera power is off!)
LIBUSB_TRANSFER_TYPE_ISOCHRONOUS = 1
LIBUSB_TRANSFER_COMPLETED = 0


class LibusbIsoPacketDesc(Structure):
    _fields_ = [
        ("length", c_uint),
        ("actual_length", c_uint),
        ("status", c_int),
    ]


class LibusbTransfer(Structure):
    pass


TRANSFER_CB = ctypes.CFUNCTYPE(None, POINTER(LibusbTransfer))

LibusbTransfer._fields_ = [
    ("dev_handle", c_void_p),
    ("flags", c_uint8),
    ("endpoint", c_ubyte),
    ("type", c_ubyte),
    ("timeout", c_uint),
    ("status", c_int),
    ("length", c_int),
    ("actual_length", c_int),
    ("callback", TRANSFER_CB),
    ("user_data", c_void_p),
    ("buffer", POINTER(c_ubyte)),
    ("num_iso_packets", c_int),
    ("iso_packet_desc", LibusbIsoPacketDesc * 1),
]


class Timeval(Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_long)]


class LibusbDeviceDescriptor(Structure):
    _fields_ = [
        ("bLength", c_uint8),
        ("bDescriptorType", c_uint8),
        ("bcdUSB", c_uint16),
        ("bDeviceClass", c_uint8),
        ("bDeviceSubClass", c_uint8),
        ("bDeviceProtocol", c_uint8),
        ("bMaxPacketSize0", c_uint8),
        ("idVendor", c_uint16),
        ("idProduct", c_uint16),
        ("bcdDevice", c_uint16),
        ("iManufacturer", c_uint8),
        ("iProduct", c_uint8),
        ("iSerialNumber", c_uint8),
        ("bNumConfigurations", c_uint8),
    ]


def _setup_libusb_core_sigs(L: ctypes.CDLL) -> None:
    L.libusb_init.argtypes = [POINTER(c_void_p)]
    L.libusb_init.restype = c_int
    L.libusb_exit.argtypes = [c_void_p]
    L.libusb_get_device_list.argtypes = [c_void_p, POINTER(POINTER(c_void_p))]
    L.libusb_get_device_list.restype = ctypes.c_ssize_t
    L.libusb_free_device_list.argtypes = [POINTER(c_void_p), c_int]
    L.libusb_get_device_descriptor.argtypes = [c_void_p, POINTER(LibusbDeviceDescriptor)]
    L.libusb_get_device_descriptor.restype = c_int
    L.libusb_get_bus_number.argtypes = [c_void_p]
    L.libusb_get_bus_number.restype = c_uint8
    L.libusb_get_device_address.argtypes = [c_void_p]
    L.libusb_get_device_address.restype = c_uint8
    if hasattr(L, "libusb_get_port_numbers"):
        L.libusb_get_port_numbers.argtypes = [c_void_p, POINTER(c_ubyte), c_int]
        L.libusb_get_port_numbers.restype = c_int
    L.libusb_open.argtypes = [c_void_p, POINTER(c_void_p)]
    L.libusb_open.restype = c_int
    L.libusb_get_string_descriptor_ascii.argtypes = [c_void_p, c_uint8, POINTER(c_ubyte), c_int]
    L.libusb_get_string_descriptor_ascii.restype = c_int
    L.libusb_open_device_with_vid_pid.argtypes = [c_void_p, c_uint16, c_uint16]
    L.libusb_open_device_with_vid_pid.restype = c_void_p
    L.libusb_close.argtypes = [c_void_p]
    L.libusb_set_configuration.argtypes = [c_void_p, c_int]
    L.libusb_set_configuration.restype = c_int
    L.libusb_claim_interface.argtypes = [c_void_p, c_int]
    L.libusb_claim_interface.restype = c_int
    L.libusb_set_interface_alt_setting.argtypes = [c_void_p, c_int, c_int]
    L.libusb_set_interface_alt_setting.restype = c_int
    L.libusb_release_interface.argtypes = [c_void_p, c_int]
    L.libusb_control_transfer.argtypes = [c_void_p, c_uint8, c_uint8, c_uint16, c_uint16, POINTER(c_ubyte), c_uint16, c_uint]
    L.libusb_control_transfer.restype = c_int
    L.libusb_alloc_transfer.argtypes = [c_int]
    L.libusb_alloc_transfer.restype = POINTER(LibusbTransfer)
    L.libusb_free_transfer.argtypes = [POINTER(LibusbTransfer)]
    L.libusb_submit_transfer.argtypes = [POINTER(LibusbTransfer)]
    L.libusb_submit_transfer.restype = c_int
    L.libusb_cancel_transfer.argtypes = [POINTER(LibusbTransfer)]
    L.libusb_cancel_transfer.restype = c_int
    L.libusb_handle_events_timeout_completed.argtypes = [c_void_p, POINTER(Timeval), POINTER(c_int)]
    L.libusb_handle_events_timeout_completed.restype = c_int


def claim_interface(lib: ctypes.CDLL, handle: c_void_p, number: int = 0) -> int:
    """`libusb_claim_interface`, also while a webcam driver of Linux holds the camera; libusb gives it back to that driver on release.

    Linux binds `gspca_kinect` to a Kinect and `gspca_ov534` to a PS3 Eye as soon as they are plugged in. A plain claim then fails as busy.
    """
    if sys.platform.startswith("linux") and hasattr(lib, "libusb_set_auto_detach_kernel_driver"):
        lib.libusb_set_auto_detach_kernel_driver.argtypes = [c_void_p, c_int]
        lib.libusb_set_auto_detach_kernel_driver.restype = c_int
        lib.libusb_set_auto_detach_kernel_driver(handle, 1)
    return int(lib.libusb_claim_interface(handle, number))


def parse_usb_config_ep_transport(raw_desc: bytes) -> dict[int, tuple[str, int]]:
    """Parse standard USB 2.0 Configuration Descriptor bytes -> `{ep_addr: ('iso'|'bulk', max_pkt_bytes)}` for Alt0."""
    out: dict[int, tuple[str, int]] = {}
    n = len(raw_desc)
    off = 0
    cur_alt = 0
    while off + 2 <= n:
        blen = raw_desc[off]
        btype = raw_desc[off + 1]
        if blen < 2 or off + blen > n:
            break
        if btype == 4 and blen >= 9:  # Interface Descriptor
            cur_alt = int(raw_desc[off + 3])
        elif btype == 5 and blen >= 7 and cur_alt == 0:  # Endpoint Descriptor on AltSetting 0
            ep_addr = int(raw_desc[off + 2])
            xfer_type = int(raw_desc[off + 3]) & 0x03
            raw_mps = int(raw_desc[off + 4]) | (int(raw_desc[off + 5]) << 8)
            base_mps = raw_mps & 0x07FF
            mult = ((raw_mps >> 11) & 0x03) + 1
            if xfer_type == 1:
                out[ep_addr] = ("iso", base_mps * mult)
            elif xfer_type == 2:
                out[ep_addr] = ("bulk", base_mps)
        off += blen
    return out


def list_kinect_devices(pids: tuple[int, ...] = (0x02AE, 0x02BF)) -> list[dict[str, int | str]]:
    """Enumerate all connected Kinect PS1080 USB cameras with deterministic `(bus, address, serial, status)` info."""
    dll_path = str(libusb_package.get_library_path())
    lib = ctypes.CDLL(dll_path)
    _setup_libusb_core_sigs(lib)
    ctx = c_void_p()
    if lib.libusb_init(ctypes.byref(ctx)) != 0:
        return []
    out: list[dict[str, int | str]] = []
    dev_list = POINTER(c_void_p)()
    try:
        cnt = lib.libusb_get_device_list(ctx, ctypes.byref(dev_list))
        for i in range(max(cnt, 0)):
            d = dev_list[i]
            if not d:
                continue
            desc = LibusbDeviceDescriptor()
            if lib.libusb_get_device_descriptor(d, ctypes.byref(desc)) != 0:
                continue
            if desc.idVendor != VID or desc.idProduct not in pids:
                continue
            bus = int(lib.libusb_get_bus_number(d))
            addr = int(lib.libusb_get_device_address(d))
            serial = ""
            status = "ready"
            open_rc = 0
            h = c_void_p()
            rc = int(lib.libusb_open(d, ctypes.byref(h)))
            if rc == 0 and h:
                try:
                    if desc.iSerialNumber:
                        sbuf = (c_ubyte * 128)()
                        n = lib.libusb_get_string_descriptor_ascii(h, desc.iSerialNumber, sbuf, 128)
                        if n > 0:
                            serial = bytes(sbuf[:n]).decode("ascii", errors="ignore").strip()
                finally:
                    lib.libusb_close(h)
            else:
                open_rc = rc
                if rc == -12:
                    status = "needs_winusb"
                elif rc == -6:
                    status = "busy"
                elif rc == -3:
                    status = "access_denied"
                else:
                    status = f"error_{rc}"
            out.append(
                {
                    "vid": int(desc.idVendor),
                    "pid": int(desc.idProduct),
                    "bcd_device": int(desc.bcdDevice),
                    "bus": bus,
                    "address": addr,
                    "serial": serial,
                    "status": status,
                    "open_rc": open_rc,
                }
            )
    finally:
        if dev_list:
            lib.libusb_free_device_list(dev_list, 1)
        lib.libusb_exit(ctx)
    out.sort(key=lambda item: (int(item["bus"]), int(item["address"])))
    for idx, item in enumerate(out):
        item["device_index"] = idx
    return out


def detect_kinect_aux_without_camera() -> bool:
    """Return True if a Kinect USB Motor/Audio (`045E:02B0/02AD`) is seen on USB while Camera (`045E:02AE/02BF`) is missing."""
    dll_path = str(libusb_package.get_library_path())
    lib = ctypes.CDLL(dll_path)
    _setup_libusb_core_sigs(lib)
    ctx = c_void_p()
    if lib.libusb_init(ctypes.byref(ctx)) != 0:
        return False
    dev_list = POINTER(c_void_p)()
    saw_cam = False
    saw_aux = False
    try:
        cnt = lib.libusb_get_device_list(ctx, ctypes.byref(dev_list))
        for i in range(max(cnt, 0)):
            d = dev_list[i]
            if not d:
                continue
            desc = LibusbDeviceDescriptor()
            if lib.libusb_get_device_descriptor(d, ctypes.byref(desc)) != 0:
                continue
            if desc.idVendor != VID:
                continue
            if desc.idProduct in (0x02AE, 0x02BF):
                saw_cam = True
            elif desc.idProduct in KINECT_AUX_PIDS:
                saw_aux = True
    finally:
        if dev_list:
            lib.libusb_free_device_list(dev_list, 1)
        lib.libusb_exit(ctx)
    return saw_aux and not saw_cam


class KinectIsoBench:
    def __init__(
        self,
        device_index: int = 0,
        bus: int | None = None,
        address: int | None = None,
        serial: str | None = None,
        vid: int = VID,
        pid: int | None = None,
        port: tuple[int, ...] | None = None,
    ) -> None:
        """`port`: the bus and the hub ports on the way to the device, as in `self.port`. Unlike its address, they survive a reset."""
        from kononect.kinect_errors import diagnose_kinect_open_failure, diagnose_libusb_error

        dll_path = str(libusb_package.get_library_path())
        self.lib = ctypes.CDLL(dll_path)
        self._setup_sigs()
        self.ctx = c_void_p()
        rc = self.lib.libusb_init(ctypes.byref(self.ctx))
        if rc != 0:
            raise diagnose_libusb_error("libusb_init", rc)
        self.bus = -1
        self.address = -1
        self.serial = ""
        self.port: tuple[int, ...] | None = None
        self._wanted_port = port
        self.pid = PID if pid is None else int(pid)
        self._open_candidates: list[dict[str, int]] = []
        self._open_errors: list[tuple[dict[str, int], int]] = []
        self._saw_aux_only: bool = False
        self.handle = self._open_matching_device(
            vid=vid,
            pids=(self.pid,) if pid is not None else (0x02AE, 0x02BF),
            device_index=device_index,
            bus=bus,
            address=address,
            serial=serial,
        )
        if not self.handle:
            self.lib.libusb_exit(self.ctx)
            self.ctx = None
            raise diagnose_kinect_open_failure(
                candidates=self._open_candidates,
                open_errors=self._open_errors,
                auxiliary_only=self._saw_aux_only,
                device_index=device_index,
                bus=bus,
                address=address,
                serial=serial,
            )
        self.lib.libusb_set_configuration(self.handle, 1)
        rc = claim_interface(self.lib, self.handle)
        if rc != 0:
            self.lib.libusb_close(self.handle)
            self.handle = None
            self.lib.libusb_exit(self.ctx)
            self.ctx = None
            raise diagnose_libusb_error(
                "libusb_claim_interface(0)",
                rc,
                context=f"bus={self.bus}, addr={self.address}, PID=0x{self.pid:04X}",
            )
        self.tag = 0

    def _port_of(self, dev: c_void_p, bus: int) -> tuple[int, ...] | None:
        if not hasattr(self.lib, "libusb_get_port_numbers"):
            return None
        ports = (c_ubyte * 8)()
        n = int(self.lib.libusb_get_port_numbers(dev, ports, 8))
        return (bus, *ports[:n]) if n > 0 else None

    def _open_matching_device(
        self,
        vid: int,
        pids: tuple[int, ...],
        device_index: int,
        bus: int | None,
        address: int | None,
        serial: str | None,
    ) -> c_void_p | None:
        dev_list = POINTER(c_void_p)()
        cnt = self.lib.libusb_get_device_list(self.ctx, ctypes.byref(dev_list))
        candidates: list[tuple[int, int, int, int, c_void_p]] = []
        saw_aux = False
        try:
            for i in range(max(cnt, 0)):
                d = dev_list[i]
                if not d:
                    continue
                desc = LibusbDeviceDescriptor()
                if self.lib.libusb_get_device_descriptor(d, ctypes.byref(desc)) != 0:
                    continue
                if desc.idVendor != vid:
                    continue
                if desc.idProduct in KINECT_AUX_PIDS:
                    saw_aux = True
                    continue
                if desc.idProduct not in pids:
                    continue
                b = int(self.lib.libusb_get_bus_number(d))
                a = int(self.lib.libusb_get_device_address(d))
                candidates.append((b, a, int(desc.idProduct), int(desc.iSerialNumber), d))
            candidates.sort(key=lambda x: (x[0], x[1]))
            self._open_candidates = [
                {"bus": b, "address": a, "pid": p} for b, a, p, _, _ in candidates
            ]
            self._saw_aux_only = saw_aux and (len(candidates) == 0)

            if bus is not None or address is not None or serial is not None or self._wanted_port is not None:
                for b, a, p, iser, d in candidates:
                    if self._wanted_port is not None and self._port_of(d, b) != self._wanted_port:
                        continue
                    if bus is not None and b != bus:
                        continue
                    if address is not None and a != address:
                        continue
                    h = c_void_p()
                    rc = int(self.lib.libusb_open(d, ctypes.byref(h)))
                    if rc != 0 or not h:
                        self._open_errors.append(({"bus": b, "address": a, "pid": p}, rc))
                        continue
                    s = ""
                    if iser:
                        sbuf = (c_ubyte * 128)()
                        n = self.lib.libusb_get_string_descriptor_ascii(h, iser, sbuf, 128)
                        if n > 0:
                            s = bytes(sbuf[:n]).decode("ascii", errors="ignore").strip()
                    if serial is not None and s != serial:
                        self.lib.libusb_close(h)
                        continue
                    self.bus, self.address, self.pid, self.serial = b, a, p, s
                    self.port = self._port_of(d, b)
                    return h
                return None

            if 0 <= device_index < len(candidates):
                b, a, p, iser, d = candidates[device_index]
                h = c_void_p()
                rc = int(self.lib.libusb_open(d, ctypes.byref(h)))
                if rc == 0 and h:
                    s = ""
                    if iser:
                        sbuf = (c_ubyte * 128)()
                        n = self.lib.libusb_get_string_descriptor_ascii(h, iser, sbuf, 128)
                        if n > 0:
                            s = bytes(sbuf[:n]).decode("ascii", errors="ignore").strip()
                    self.bus, self.address, self.pid, self.serial = b, a, p, s
                    self.port = self._port_of(d, b)
                    return h
                self._open_errors.append(({"bus": b, "address": a, "pid": p}, rc))
            return None
        finally:
            if dev_list:
                self.lib.libusb_free_device_list(dev_list, 1)

    def _setup_sigs(self) -> None:
        _setup_libusb_core_sigs(self.lib)

    def get_endpoint_transports(self) -> dict[int, tuple[str, int]]:
        """Read standard USB GET_DESCRIPTOR(CONFIG, 0) to auto-detect Stock ISO (`1920 B`) vs Modded BULK (`512 B`)."""
        if not getattr(self, "handle", None):
            return {}
        buf = (c_ubyte * 256)()
        rc = self.lib.libusb_control_transfer(self.handle, 0x80, 0x06, 0x0200, 0x0000, buf, 256, 1000)
        if rc < 9:
            return {}
        return parse_usb_config_ep_transport(bytes(buf[:rc]))

    def get_version(self) -> dict[str, int | str]:
        """Query PS1080 OPCODE 0x00 (GET_VERSION) to identify chip_id (0x00202020=1414 vs 0x00212020=1473)."""
        err, raw = self.send_cmd(0x00)
        if err != 0 or len(raw) < 12:
            return {"err": err, "chip_id": 0, "model": "unknown"}
        b0, b1 = raw[0], raw[1]
        build, chip_id, fpga = struct.unpack_from("<HIH", raw, 2)
        model = "1414" if chip_id == 0x00202020 else ("1473" if chip_id == 0x00212020 else "ps1080")
        return {
            "err": 0,
            "fw": f"{b1}.{b0}.{build}",
            "chip_id": chip_id,
            "chip_id_hex": f"0x{chip_id:08x}",
            "fpga": fpga,
            "model": model,
        }

    def set_alt(self, alt: int) -> None:
        from kononect.kinect_errors import diagnose_libusb_error

        rc = self.lib.libusb_set_interface_alt_setting(self.handle, 0, alt)
        if rc != 0:
            raise diagnose_libusb_error(
                f"libusb_set_interface_alt_setting(0, {alt})",
                rc,
                context=f"bus={self.bus}, addr={self.address}",
            )

    def close(self) -> None:
        if getattr(self, "handle", None):
            try:
                self.write_reg(0x0006, 0x0000)
                self.write_reg(0x0005, 0x0000)
            except Exception:
                pass
            self.lib.libusb_release_interface(self.handle, 0)
            self.lib.libusb_close(self.handle)
            self.handle = None
        if getattr(self, "ctx", None):
            self.lib.libusb_exit(self.ctx)
            self.ctx = None

    def send_cmd(self, opcode: int, payload: bytes = b"") -> tuple[int, bytes]:
        from kononect.kinect_errors import diagnose_libusb_error, diagnose_ps1080_protocol_error

        seq = self.tag & 0xFFFF
        self.tag = (self.tag + 1) & 0xFFFF
        pkt = struct.pack("<2sHHH", b"GM", len(payload) // 2, opcode, seq) + payload
        obuf = (c_ubyte * len(pkt)).from_buffer_copy(pkt)

        def send() -> None:
            rc = self.lib.libusb_control_transfer(self.handle, 0x40, 0, 0, 0, obuf, len(pkt), 2000)
            if rc < 0:
                raise diagnose_libusb_error("ctrl OUT", rc, context=f"PS1080 opcode=0x{opcode:02X}")
            if rc != len(pkt):
                raise diagnose_ps1080_protocol_error(opcode, reason=f"short ctrl OUT ({rc}/{len(pkt)} B)")

        send()
        again = -1                                             # tries left until the command is sent once more
        ibuf = (c_ubyte * 0x200)()
        raw = b""
        for _ in range(250):
            rlen = self.lib.libusb_control_transfer(self.handle, 0xC0, 0, 0, 0, ibuf, 0x200, 2000)
            if rlen < 0:
                raise diagnose_libusb_error("ctrl IN", rlen, context=f"PS1080 opcode=0x{opcode:02X}")
            if rlen not in (0, 0x200):
                raw = bytes(ibuf[:rlen])
                if len(raw) >= 10 and raw[:2] == b"RB" and struct.unpack_from("<H", raw, 6)[0] != seq:
                    # The answer to an earlier command, perhaps of a program that broke off. While it was waiting to be read, the chip
                    # took no other command, so ours is most likely lost.
                    raw, again = b"", 10
                    continue
                break
            time.sleep(0.002)
            again -= 1
            if again == 0:
                send()
        if len(raw) < 10:
            raise diagnose_ps1080_protocol_error(opcode, reason=f"short/empty reply len={len(raw)}")
        magic, wlen, rop, rtag, err = struct.unpack_from("<2sHHHH", raw, 0)
        if magic != b"RB" or rop != opcode or rtag != seq:
            raise diagnose_ps1080_protocol_error(
                opcode,
                reason=f"bad reply header magic={magic!r} op=0x{rop:02X} tag={rtag} (want {seq})",
            )
        return err, raw[10 : 8 + wlen * 2]

    def read_reg(self, reg: int) -> tuple[int, int]:
        err, body = self.send_cmd(0x02, struct.pack("<H", reg))
        return err, (struct.unpack_from("<H", body, 0)[0] if len(body) >= 2 else -1)

    def write_reg(self, reg: int, val: int) -> int:
        err, _ = self.send_cmd(0x03, struct.pack("<HH", reg, val))
        return err

    def capture_iso(
        self,
        endpoint: int = 0x81,
        duration_s: float = 2.5,
        pkt_size: int = 1920,
        pkts_per_xfer: int = 16,
        num_xfers: int = 16,
    ) -> dict:
        stats = {
            "total_pkts": 0,
            "nonempty_pkts": 0,
            "total_bytes": 0,
            "sof_count": 0,
            "eof_count": 0,
            "sof_times": [],
            "frame_bytes": [],
            "cur_frame_bytes": 0,
            "cur_frame_pkts": 0,
            "frame_pkts": [],
            "flags_seen": {},
            "errors": 0,
            "error_statuses": {},
        }
        stop_flag = [False]
        active = [0]

        def on_transfer(xfer_ptr: POINTER(LibusbTransfer)) -> None:
            xfer = xfer_ptr.contents
            now = time.perf_counter()
            if xfer.status == LIBUSB_TRANSFER_COMPLETED:
                descs = ctypes.cast(
                    ctypes.addressof(xfer.iso_packet_desc),
                    POINTER(LibusbIsoPacketDesc * xfer.num_iso_packets),
                ).contents
                buf_addr = ctypes.addressof(xfer.buffer.contents)
                for i in range(xfer.num_iso_packets):
                    alen = descs[i].actual_length
                    stats["total_pkts"] += 1
                    if alen >= 12:
                        stats["nonempty_pkts"] += 1
                        stats["total_bytes"] += alen
                        hdr = ctypes.string_at(buf_addr + i * pkt_size, 12)
                        if hdr[0] == 0x52 and hdr[1] == 0x42:  # 'RB'
                            flag = hdr[3]
                            stats["flags_seen"][hex(flag)] = stats["flags_seen"].get(hex(flag), 0) + 1
                            sub = flag & 0x0F
                            if sub == 1:  # SOF
                                stats["sof_count"] += 1
                                stats["sof_times"].append(now)
                                stats["cur_frame_bytes"] = alen - 12
                                stats["cur_frame_pkts"] = 1
                            elif sub == 2:  # middle
                                stats["cur_frame_bytes"] += alen - 12
                                stats["cur_frame_pkts"] += 1
                            elif sub == 5:  # EOF
                                stats["eof_count"] += 1
                                stats["cur_frame_bytes"] += alen - 12
                                stats["cur_frame_pkts"] += 1
                                stats["frame_bytes"].append(stats["cur_frame_bytes"])
                                stats["frame_pkts"].append(stats["cur_frame_pkts"])
            else:
                stats["errors"] += 1
                stats["error_statuses"][xfer.status] = stats["error_statuses"].get(xfer.status, 0) + 1

            if not stop_flag[0]:
                rc = self.lib.libusb_submit_transfer(xfer_ptr)
                if rc != 0:
                    active[0] -= 1
            else:
                active[0] -= 1

        cb_ref = TRANSFER_CB(on_transfer)
        xfers = []
        bufs = []
        for _ in range(num_xfers):
            buf = (c_ubyte * (pkt_size * pkts_per_xfer))()
            bufs.append(buf)
            xp = self.lib.libusb_alloc_transfer(pkts_per_xfer)
            x = xp.contents
            x.dev_handle = self.handle
            x.endpoint = endpoint
            x.type = LIBUSB_TRANSFER_TYPE_ISOCHRONOUS
            x.timeout = 1000
            x.buffer = ctypes.cast(buf, POINTER(c_ubyte))
            x.length = pkt_size * pkts_per_xfer
            x.num_iso_packets = pkts_per_xfer
            x.callback = cb_ref
            descs = ctypes.cast(ctypes.addressof(x.iso_packet_desc), POINTER(LibusbIsoPacketDesc * pkts_per_xfer)).contents
            for i in range(pkts_per_xfer):
                descs[i].length = pkt_size
            rc = self.lib.libusb_submit_transfer(xp)
            if rc != 0:
                raise RuntimeError(f"libusb_submit_transfer failed: {rc}")
            xfers.append(xp)
            active[0] += 1

        t_end = time.perf_counter() + duration_s
        tv = Timeval(0, 20000)
        while time.perf_counter() < t_end and active[0] > 0:
            self.lib.libusb_handle_events_timeout_completed(self.ctx, ctypes.byref(tv), None)

        stop_flag[0] = True
        for xp in xfers:
            self.lib.libusb_cancel_transfer(xp)
        drain_end = time.perf_counter() + 0.5
        while active[0] > 0 and time.perf_counter() < drain_end:
            self.lib.libusb_handle_events_timeout_completed(self.ctx, ctypes.byref(tv), None)
        for xp in xfers:
            self.lib.libusb_free_transfer(xp)

        times = stats["sof_times"]
        fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) >= 2 else 0.0
        avg_bytes = sum(stats["frame_bytes"][1:]) / max(1, len(stats["frame_bytes"]) - 1) if len(stats["frame_bytes"]) > 1 else 0.0
        avg_pkts = sum(stats["frame_pkts"][1:]) / max(1, len(stats["frame_pkts"]) - 1) if len(stats["frame_pkts"]) > 1 else 0.0
        return {
            "fps": round(fps, 3),
            "sof": stats["sof_count"],
            "eof": stats["eof_count"],
            "avg_frame_bytes": round(avg_bytes, 1),
            "avg_frame_pkts": round(avg_pkts, 1),
            "MB_per_s": round(avg_bytes * fps / 1e6, 3),
            "flags": stats["flags_seen"],
            "errors": stats["errors"],
            "error_statuses": stats["error_statuses"],
        }


def main() -> None:
    b = KinectIsoBench()
    try:
        # Note: On Kinect 360, EP 0x82 = Depth (flags 0x71/0x72/0x75), EP 0x81 = Video/IR (flags 0x81/0x82/0x85)!
        # 1. Baseline: VGA 640x480 11-bit Depth (fmt=3, res=1, fps=30)
        print("=== TEST 1: Baseline Depth VGA 11-bit on EP 0x82 (0x12=3, 0x13=1, 0x14=30) ===")
        for reg, val in ((0x0006, 0), (0x0012, 3), (0x0013, 1), (0x0014, 30), (0x0006, 2)):
            print(f"  write reg 0x{reg:04x}={val} -> err={b.write_reg(reg, val)}")
        res1 = b.capture_iso(0x82, duration_s=2.0)
        print("  Result:", res1)

        # 2. Test volatile SET_CMOS_BLANKING (0x22) on Depth CMOS (cmos=0) while streaming!
        err_gb, gb = b.send_cmd(0x23, struct.pack("<H", 0))
        orig_blank = struct.unpack("<H", gb[:2])[0] if err_gb == 0 else None
        print(f"\n=== TEST 2: Volatile SET_CMOS_BLANKING (orig Depth blanking = {orig_blank} / 0x{orig_blank:04x}) ===")
        for test_blank in (1007, 500, 100, 12):
            err, _ = b.send_cmd(0x22, struct.pack("<HHH", test_blank, 0, 0))
            err_g, g2 = b.send_cmd(0x23, struct.pack("<H", 0))
            cur = struct.unpack("<H", g2[:2])[0] if err_g == 0 else -1
            res = b.capture_iso(0x82, duration_s=1.5)
            print(f"  blank={test_blank:4d}: set_err={err} readback={cur} -> {res}")
        if orig_blank is not None:
            b.send_cmd(0x22, struct.pack("<HHH", orig_blank, 0, 0))

        # 3. Test PS1080 on-chip compressed depth (0x12 = 0)!
        print("\n=== TEST 3: PS1080 On-Chip Compressed Depth (0x12=0, 0x13=1, 0x14=30) ===")
        for reg, val in ((0x0006, 0), (0x0012, 0), (0x0013, 1), (0x0014, 30), (0x0006, 2)):
            print(f"  write reg 0x{reg:04x}={val} -> err={b.write_reg(reg, val)}")
        res3 = b.capture_iso(0x82, duration_s=2.0)
        print("  Result:", res3)

        # 4. Test volatile DEPTH_CROP (640x240) and QVGA/60Hz start!
        print("\n=== TEST 4: Volatile DEPTH_CROP (640x240) + QVGA/60Hz Start Test ===")
        b.write_reg(0x0006, 0)
        for reg, val in ((0x12, 3), (0x13, 1), (0x14, 30), (0x33, 640), (0x34, 240), (0x35, 0), (0x36, 120), (0x37, 1)):
            b.write_reg(reg, val)
        e_crop = b.write_reg(0x0006, 2)
        print(f"  Cropped 640x240 start err={e_crop} ->", b.capture_iso(0x82, duration_s=1.5))
        b.write_reg(0x0006, 0)
        b.write_reg(0x0037, 0)

        for label, seq in (
            ("QVGA 60Hz Depth", [(0x12, 3), (0x13, 0), (0x14, 60), (0x06, 2)]),
            ("VGA 60Hz Depth", [(0x12, 3), (0x13, 1), (0x14, 60), (0x06, 2)]),
        ):
            b.write_reg(0x0006, 0)
            errs = [(hex(r), v, b.write_reg(r, v)) for r, v in seq]
            res = b.capture_iso(0x82, duration_s=1.0)
            print(f"  {label:18s}: errs={errs} -> {res}")
        b.write_reg(0x0006, 0)
    finally:
        b.close()


if __name__ == "__main__":
    main()
