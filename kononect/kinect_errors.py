"""Actionable, plain-English error classes & USB/firmware diagnostics for Xbox 360 Kinect (`1414` / `1473` / `1517`).

Zero external dependencies (Python stdlib only) so it works identically in the full SDK, CLIs, and the
standalone PyInstaller `KononectRecorder-Windows-x64.exe` bundle.
"""

from __future__ import annotations

import platform
from typing import Any

# Standard libusb-1.0 return codes
LIBUSB_ERROR_NAMES: dict[int, str] = {
    0: "LIBUSB_SUCCESS",
    -1: "LIBUSB_ERROR_IO",
    -2: "LIBUSB_ERROR_INVALID_PARAM",
    -3: "LIBUSB_ERROR_ACCESS",
    -4: "LIBUSB_ERROR_NO_DEVICE",
    -5: "LIBUSB_ERROR_NOT_FOUND",
    -6: "LIBUSB_ERROR_BUSY",
    -7: "LIBUSB_ERROR_TIMEOUT",
    -8: "LIBUSB_ERROR_OVERFLOW",
    -9: "LIBUSB_ERROR_PIPE",
    -10: "LIBUSB_ERROR_INTERRUPTED",
    -11: "LIBUSB_ERROR_NO_MEM",
    -12: "LIBUSB_ERROR_NOT_SUPPORTED",
    -99: "LIBUSB_ERROR_OTHER",
}

# Standard libusb-1.0 async transfer completion statuses
LIBUSB_TRANSFER_STATUS_NAMES: dict[int, str] = {
    0: "COMPLETED",
    1: "ERROR",
    2: "TIMED_OUT",
    3: "CANCELLED",
    4: "STALL",
    5: "NO_DEVICE",
    6: "OVERFLOW",
}

# PrimeSense PS1080 protocol NACK / error codes
PS1080_ERROR_NAMES: dict[int, str] = {
    0x0000: "OK",
    0x0001: "INVALID_COMMAND",
    0x0002: "BAD_PACKET_CRC",
    0x0003: "BAD_PACKET_SIZE",
    0x0004: "BAD_PARAMS",
    0x0005: "I2C_TRANSACTION_FAILED",
    0x0006: "FILE_NOT_FOUND",
    0x0007: "FLASH_ERROR",
    0x0008: "BAD_CRC",
    0x0009: "INVALID_MODE",
    0x000A: "NOT_IMPLEMENTED",
    0x000B: "INVALID_OPCODE",
    0x000C: "BAD_DATA_SIZE",
    0x000D: "EMITTER_SAFETY_LATCH / NACK_NOT_READY",
}


def libusb_code_name(rc: int) -> str:
    return LIBUSB_ERROR_NAMES.get(int(rc), f"LIBUSB_ERROR_{int(rc)}")


def libusb_transfer_status_name(status: int) -> str:
    return LIBUSB_TRANSFER_STATUS_NAMES.get(int(status), f"STATUS_{int(status)}")


def ps1080_error_name(err: int) -> str:
    return PS1080_ERROR_NAMES.get(int(err), f"PS1080_ERR_0x{int(err):04X}")


class KinectError(RuntimeError):
    """Base actionable error for Xbox 360 Kinect USB, driver, firmware, and streaming issues."""

    def __init__(
        self,
        code: str,
        title: str,
        summary: str,
        fixes: tuple[str, ...] | list[str] = (),
        detail: str = "",
        libusb_rc: int | None = None,
    ) -> None:
        self.code = str(code)
        self.title = str(title)
        self.summary = str(summary)
        self.fixes = tuple(str(f) for f in fixes if str(f).strip())
        self.detail = str(detail)
        self.libusb_rc = libusb_rc
        super().__init__(self.format_message())

    def format_message(self) -> str:
        lines = [f"[{self.code}] {self.title}", self.summary]
        if self.fixes:
            lines.append("")
            lines.append("How to fix:")
            for i, step in enumerate(self.fixes, start=1):
                lines.append(f"  {i}. {step}")
        if self.detail:
            lines.append("")
            lines.append(f"Technical detail: {self.detail}")
        return "\n".join(lines)

    def short_banner(self) -> str:
        """Compact single-line message suitable for live OpenCV HUD overlays."""
        fix0 = f" — {self.fixes[0]}" if self.fixes else ""
        return f"{self.title}: {self.summary}{fix0}"


class KinectNotFoundError(KinectError):
    """Raised when no matching Xbox 360 Kinect camera is detected on USB."""


class KinectDriverError(KinectError):
    """Raised when the Kinect is blocked by a missing WinUSB driver (Windows) or udev permissions (Linux)."""


class KinectBusyError(KinectError):
    """Raised when another application or service already holds exclusive access to the Kinect."""


class KinectIOError(KinectError, IOError):
    """Raised when USB control transfers, PS1080 commands, or cable/power connections fail."""


class KinectStreamError(KinectError):
    """Raised when USB ISO/BULK frame streaming stalls, rejects transfers, or disconnects mid-stream."""


def _is_windows() -> bool:
    return platform.system() == "Windows"


def _is_linux() -> bool:
    return platform.system() == "Linux"


# Linux lets only root open a USB device unless a rule says otherwise. Kinect (camera, motor, microphones) and PS3 Eye:
LINUX_UDEV_RULES = (
    'SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02ae|02bf|02b0|02ad|02bb|02be|02c2", MODE="0666"',
    'SUBSYSTEM=="usb", ATTR{idVendor}=="1415", ATTR{idProduct}=="2000", MODE="0666"',
)
LINUX_UDEV_COMMAND = "printf '%s\\n' " + " ".join(f"'{rule}'" for rule in LINUX_UDEV_RULES) + " | sudo tee /etc/udev/rules.d/51-kononect.rules"


def _zadig_winusb_steps() -> tuple[str, ...]:
    return (
        "Download & open Zadig (https://zadig.akeo.ie/).",
        "Click Options -> List All Devices, then select ONLY 'Xbox NUI Camera' (VID 045E, PID 02AE) — leave 'Kinect USB Audio' (PID_02BB MI_02) on Windows's built-in usbaudio driver so the Kinect microphone keeps working!",
        "Choose 'WinUSB' (recommended over libusbK for Windows 11 stability) and click 'Replace Driver' / 'Install Driver'.",
        "Unplug and replug the Kinect USB cable once if Windows still holds the old driver, then retry (run `kononect-mic --fetch --boot` to also enable the microphone without the Microsoft Kinect SDK).",
    )


def diagnose_kinect_open_failure(
    *,
    candidates: list[dict[str, Any]],
    open_errors: list[tuple[dict[str, Any], int]],
    auxiliary_only: bool = False,
    device_index: int = 0,
    bus: int | None = None,
    address: int | None = None,
    serial: str | None = None,
) -> KinectError:
    """Turn raw Kinect USB enumeration & `libusb_open` failure codes into a clear, actionable `KinectError`."""
    # 1) Found Kinect camera(s) on USB, but opening failed -> inspect the exact libusb error!
    if open_errors:
        cand, rc = open_errors[0]
        loc = f"bus={cand.get('bus')}, addr={cand.get('address')}, PID=0x{int(cand.get('pid', 0x02AE)):04X}"
        rc_name = f"{libusb_code_name(rc)} ({rc})"

        if rc == -12:  # LIBUSB_ERROR_NOT_SUPPORTED — #1 Windows issue (still on stock MS driver!)
            return KinectDriverError(
                code="KINECT_DRIVER_NOT_WINUSB",
                title="Kinect Needs the WinUSB Driver",
                summary=(
                    f"Found your Xbox 360 Kinect ({loc}), but Windows is still using the default Microsoft "
                    "Kinect driver instead of WinUSB."
                ),
                fixes=_zadig_winusb_steps(),
                detail=f"libusb_open returned {rc_name} on {loc}",
                libusb_rc=rc,
            )

        if rc == -6:  # LIBUSB_ERROR_BUSY
            return KinectBusyError(
                code="KINECT_BUSY",
                title="Kinect Is Already In Use",
                summary=f"Found your Xbox 360 Kinect ({loc}), but another program is currently using it.",
                fixes=(
                    "Close any other apps using the Kinect (Amethyst / KinectToVR, Kinect Studio, another Kononect window, or OBS).",
                    "If the Microsoft Kinect Runtime service is running, stop it or bind 'Xbox NUI Camera' to WinUSB in Zadig.",
                    "Unplug and replug the Kinect USB cable if a previous app crashed while holding it.",
                ),
                detail=f"libusb_open returned {rc_name} on {loc}",
                libusb_rc=rc,
            )

        if rc == -3:  # LIBUSB_ERROR_ACCESS
            if _is_linux():
                fixes: tuple[str, ...] = (
                    f"Allow everybody on this computer to open the cameras: {LINUX_UDEV_COMMAND}",
                    "Reload udev (`sudo udevadm control --reload-rules && sudo udevadm trigger`) and replug the Kinect.",
                )
            else:
                fixes = (
                    "Close any other app that might be holding the Kinect (Amethyst, Kinect Studio, another Kononect window).",
                    "Verify 'Xbox NUI Camera' (045E:02AE) is bound to 'WinUSB' in Zadig (https://zadig.akeo.ie/).",
                    "Try unplugging the Kinect USB & 12V power for 5 seconds and reconnecting, or run as Administrator.",
                )
            return KinectDriverError(
                code="KINECT_ACCESS_DENIED",
                title="Kinect USB Access Denied",
                summary=f"Found your Xbox 360 Kinect ({loc}), but the OS denied USB access.",
                fixes=fixes,
                detail=f"libusb_open returned {rc_name} on {loc}",
                libusb_rc=rc,
            )

        if rc == -4:  # LIBUSB_ERROR_NO_DEVICE
            return KinectIOError(
                code="KINECT_DISCONNECTED",
                title="Kinect Disconnected During Startup",
                summary=f"The Xbox 360 Kinect ({loc}) disconnected while opening.",
                fixes=(
                    "Check that both the USB breakaway cable and the external 12V wall power brick are seated firmly.",
                    "Plug directly into a motherboard USB port instead of an unpowered hub.",
                ),
                detail=f"libusb_open returned {rc_name} on {loc}",
                libusb_rc=rc,
            )

        return KinectIOError(
            code="KINECT_OPEN_FAILED",
            title="Could Not Open Kinect USB Device",
            summary=f"Found Xbox 360 Kinect ({loc}), but opening it failed ({libusb_code_name(rc)}).",
            fixes=(
                "Unplug the Kinect's 12V power brick and USB cable for 5 seconds, then plug both back in.",
                "On Windows, confirm 'Xbox NUI Camera' (045E:02AE) uses the 'WinUSB' driver in Zadig.",
            ),
            detail=f"libusb_open returned {rc_name} on {loc}",
            libusb_rc=rc,
        )

    # 2) Kinects exist, but caller's device_index / bus / address / serial didn't match any!
    if candidates:
        avail = ", ".join(
            f"#{i} (bus={c.get('bus')}, addr={c.get('address')}, PID=0x{int(c.get('pid', 0x02AE)):04X})"
            for i, c in enumerate(candidates)
        )
        req_parts = [f"index={device_index}"]
        if bus is not None:
            req_parts.append(f"bus={bus}")
        if address is not None:
            req_parts.append(f"addr={address}")
        if serial is not None:
            req_parts.append(f"serial={serial!r}")
        return KinectNotFoundError(
            code="KINECT_SELECTOR_MISMATCH",
            title="Requested Kinect Not Found",
            summary=f"No connected Kinect matched ({', '.join(req_parts)}), though {len(candidates)} Kinect(s) were detected.",
            fixes=(
                f"Detected Kinect(s): {avail}.",
                "Use `--cam kinect:0:rgbd:auto` (or click 'Rescan Cameras' in the GUI) to select an available device index.",
            ),
            detail=f"Requested ({', '.join(req_parts)}); available: {avail}",
        )

    # 3) Zero Kinect camera devices (045E:02AE / 02BF) detected at all!
    if auxiliary_only:
        return KinectNotFoundError(
            code="KINECT_NO_12V_POWER",
            title="Kinect Camera Missing — Check 12V Wall Power!",
            summary=(
                "Detected the Xbox 360 Kinect USB Hub/Motor (045E:02B0), but the Camera (045E:02AE) is NOT showing up. "
                "This almost always means the external 12V wall power supply is unplugged or unpowered."
            ),
            fixes=(
                "Plug the Kinect's external 12V AC wall power brick into an outlet and check that its LED turns green.",
                "Reseat the orange/grey breakaway connector between the Kinect cable and the USB power adapter.",
                "Wait 3 seconds after powering on, then click 'Rescan Cameras' (or re-run).",
            ),
            detail="Found 045E:02B0/02AD auxiliary Kinect interface(s), but 0 camera interfaces (045E:02AE/02BF).",
        )

    fixes_none = [
        "Confirm the Xbox 360 Kinect's external 12V wall power adapter is plugged into an outlet (USB 5V alone cannot power the camera!).",
        "Check the Kinect USB cable and plug directly into a PC USB port (avoid unpowered USB hubs).",
    ]
    if _is_windows():
        fixes_none.append(
            "Open Zadig (https://zadig.akeo.ie/) -> Options -> List All Devices -> verify 'Xbox NUI Camera' (045E:02AE) appears and is bound to 'WinUSB'."
        )
    else:
        fixes_none.append("Run `lsusb | grep 045e` to verify the OS sees `045e:02ae` (Xbox NUI Camera).")
    return KinectNotFoundError(
        code="KINECT_NOT_FOUND",
        title="No Xbox 360 Kinect Detected",
        summary="Could not find any connected Xbox 360 Kinect camera (VID 045E, PID 02AE / 02BF) on USB.",
        fixes=fixes_none,
        detail=f"0 matching USB devices (requested index={device_index}, bus={bus}, addr={address}, serial={serial!r})",
    )


def diagnose_libusb_error(
    operation: str,
    rc: int,
    *,
    context: str = "",
    transport: str = "",
) -> KinectError:
    """Translate a failed `libusb` API call (`claim_interface`, `control_transfer`, `submit_transfer`, etc.)."""
    rc_name = f"{libusb_code_name(rc)} ({rc})"
    ctx = f"{operation} failed with {rc_name}" + (f" [{context}]" if context else "")

    if rc == -12:  # NOT_SUPPORTED
        return KinectDriverError(
            code="KINECT_DRIVER_NOT_WINUSB",
            title="Unsupported Windows USB Driver",
            summary="The current Windows driver does not support direct Kinect USB access.",
            fixes=_zadig_winusb_steps(),
            detail=ctx,
            libusb_rc=rc,
        )

    if rc == -6:  # BUSY
        return KinectBusyError(
            code="KINECT_BUSY",
            title="Kinect Interface Busy",
            summary="Another application is already holding the Xbox 360 Kinect USB interface.",
            fixes=(
                "Close Amethyst, Kinect Studio, OBS, or any other open Kononect window.",
                "Unplug and replug the Kinect USB cable if a previous session exited unexpectedly.",
            ),
            detail=ctx,
            libusb_rc=rc,
        )

    if rc == -3:  # ACCESS
        return KinectDriverError(
            code="KINECT_ACCESS_DENIED",
            title="Kinect USB Permission Denied",
            summary="The operating system refused permission to talk to the Kinect USB interface.",
            fixes=_zadig_winusb_steps() if _is_windows() else (
                "Add a udev rule granting read/write access to USB VID 045E PID 02AE, then replug the Kinect.",
            ),
            detail=ctx,
            libusb_rc=rc,
        )

    if rc == -4:  # NO_DEVICE
        return KinectIOError(
            code="KINECT_DISCONNECTED",
            title="Kinect Was Disconnected",
            summary="Lost USB connection to the Xbox 360 Kinect (cable bumped or 12V power dropped).",
            fixes=(
                "Check the Kinect's USB cable, breakaway connector, and 12V wall power brick.",
                "Reconnect and wait 2-3 seconds for Windows to re-enumerate the camera before restarting.",
            ),
            detail=ctx,
            libusb_rc=rc,
        )

    if rc == -9:  # PIPE
        return KinectIOError(
            code="KINECT_USB_STALL",
            title="Kinect USB Pipe Stalled",
            summary="The Kinect's USB controller stalled or stopped responding to commands.",
            fixes=(
                "Unplug BOTH the Kinect's 12V wall power brick and USB cable for 5 seconds, then plug them back in.",
                "On Windows, prefer Microsoft's 'WinUSB' driver over 'libusbK' in Zadig for maximum stability.",
            ),
            detail=ctx,
            libusb_rc=rc,
        )

    if rc == -7:  # TIMEOUT
        return KinectIOError(
            code="KINECT_TIMEOUT",
            title="Kinect Command Timed Out",
            summary="The Kinect did not answer a USB command within the timeout window.",
            fixes=(
                "Unplug the Kinect's 12V power brick and USB cable for 5 seconds and reconnect.",
                "Try a direct USB 2.0/3.0 port on the PC instead of a front-panel port or crowded USB hub.",
            ),
            detail=ctx,
            libusb_rc=rc,
        )

    if transport == "iso" and rc in (-1, -2, -11):
        return KinectStreamError(
            code="KINECT_ISO_BANDWIDTH",
            title="Stock Kinect USB Isochronous Stream Rejected",
            summary=(
                "Windows refused to start the stock Kinect Isochronous USB stream "
                "(often caused by a crowded USB hub or a non-WinUSB driver)."
            ),
            fixes=(
                "Plug the Kinect directly into its own USB port on your PC (remove hubs or other high-bandwidth USB devices on the same port group).",
                "Verify 'Xbox NUI Camera' is bound to Microsoft's 'WinUSB' driver in Zadig (https://zadig.akeo.ie/).",
                "Optionally upgrade to Kononect's USB BULK firmware (`kononect-flash --install`) which bypasses Windows ISO bandwidth limits completely.",
            ),
            detail=ctx,
            libusb_rc=rc,
        )

    return KinectIOError(
        code="KINECT_USB_IO_ERROR",
        title="Kinect USB Communication Error",
        summary=f"A USB error occurred while talking to the Xbox 360 Kinect ({libusb_code_name(rc)}).",
        fixes=(
            "Unplug the Kinect's 12V wall power and USB cable for 5 seconds, then reconnect.",
            "Try a different direct USB port on your computer.",
        ),
        detail=ctx,
        libusb_rc=rc,
    )


def diagnose_ps1080_protocol_error(
    opcode: int,
    *,
    err_code: int | None = None,
    reason: str = "",
) -> KinectIOError:
    """Explain PS1080 protocol NACKs, short replies, or corrupted headers in plain English."""
    op_hex = f"0x{opcode:02X}"
    if err_code is not None and err_code != 0:
        ename = ps1080_error_name(err_code)
        if opcode in (0x14, 0x15) and err_code in (0x0001, 0x000A, 0x000B):
            return KinectIOError(
                code="KINECT_STOCK_FW_LOCKED",
                title="Advanced Register Blocked on Stock Firmware",
                summary=(
                    f"Your Kinect rejected low-level register command {op_hex} ({ename}) because it is running "
                    "locked stock Microsoft firmware (which is normal!)."
                ),
                fixes=(
                    "Use profile 'auto' or 'stock' to stream at stock 30 Hz without modifying firmware.",
                    "If you want 60-129 Hz modded capture, run `kononect-flash --install` to unlock Bank B safely.",
                ),
                detail=f"PS1080 opcode={op_hex} returned NACK {ename} (0x{err_code:04X})",
            )
        if err_code == 0x000D:
            return KinectIOError(
                code="KINECT_EMITTER_LATCH",
                title="Kinect IR Laser Not Ready / Safety Latch (0x000D)",
                summary=(
                    f"The Kinect firmware rejected {op_hex} with 0x000D (EMITTER_SAFETY_LATCH / NACK_NOT_READY) — "
                    "its 830 nm IR laser safety controller tripped, is not ready, or is missing 12V wall power."
                ),
                fixes=(
                    "Check the Kinect's external 12V wall power brick and confirm its LED is solid green "
                    "(the Kinect enumerates on USB over 5V alone, but the IR laser & depth sensor require 12V power!).",
                    "Reseat the orange/grey breakaway connector and click 'Connect Live' again "
                    "(Kononect automatically retries and sends a safe soft-reset to clear the latch).",
                    "If 0x000D persists, unplug BOTH the 12V wall power brick and USB cable for 5 seconds, "
                    "then reconnect directly to a PC USB port.",
                ),
                detail=f"PS1080 opcode={op_hex} returned NACK EMITTER_SAFETY_LATCH / NACK_NOT_READY (0x000D)" + (f" ({reason})" if reason else ""),
            )
        return KinectIOError(
            code="KINECT_FW_NACK",
            title="Kinect Rejected Firmware Command",
            summary=f"The Kinect firmware rejected command {op_hex} with {ename}.",
            fixes=(
                "Unplug the Kinect's 12V power and USB for 5 seconds to reset the firmware state, then retry.",
                "If this happens during overclocking, switch to profile 'auto' or 'ultra'.",
            ),
            detail=f"PS1080 opcode={op_hex} returned NACK {ename} (0x{err_code:04X})" + (f" ({reason})" if reason else ""),
        )

    return KinectIOError(
        code="KINECT_PROTOCOL_DESYNC",
        title="Kinect Control Reply Out of Sync",
        summary="Received an incomplete or unexpected reply from the Kinect firmware.",
        fixes=(
            "Unplug BOTH the Kinect's 12V wall power and USB cable for 5 seconds, then plug back in.",
            "Make sure no other app is talking to the Kinect at the same time.",
        ),
        detail=f"PS1080 opcode={op_hex}: {reason or 'malformed reply'}",
    )


def diagnose_stream_stall(
    *,
    transport: str,
    kinect_model: str = "unknown",
    stream_rgb: bool = True,
    stream_depth: bool = True,
    got_rgb: bool = False,
    got_depth: bool = False,
    elapsed_s: float = 0.0,
    last_transfer_status: int | None = None,
) -> KinectStreamError:
    """Diagnose why an opened Kinect stream stopped delivering frames or delivered 0 frames after startup."""
    missing = []
    if stream_rgb and not got_rgb:
        missing.append("RGB")
    if stream_depth and not got_depth:
        missing.append("Depth")
    what = " & ".join(missing) if missing else "video/depth"

    if last_transfer_status == 5:  # NO_DEVICE
        return KinectStreamError(
            code="KINECT_DISCONNECTED",
            title="Kinect Disconnected Mid-Stream",
            summary="The Xbox 360 Kinect lost USB connection while streaming.",
            fixes=(
                "Check the Kinect USB cable, breakaway adapter, and 12V wall power brick.",
                "Reconnect and restart preview/recording.",
            ),
            detail=f"transfer status=NO_DEVICE (5), model={kinect_model}, transport={transport}",
        )

    if last_transfer_status == 4:  # STALL
        return KinectStreamError(
            code="KINECT_STREAM_STALL",
            title="Kinect Video/Depth Endpoint Stalled",
            summary=f"The Kinect's USB {transport.upper()} stream stalled while receiving {what} frames.",
            fixes=(
                "Unplug the Kinect's 12V power brick and USB cable for 5 seconds, then reconnect.",
                "Switch 'Xbox NUI Camera' from libusbK to Microsoft's 'WinUSB' driver in Zadig if not already on WinUSB.",
                "Try a direct USB port on your computer instead of a USB hub.",
            ),
            detail=f"transfer status=STALL (4), model={kinect_model}, transport={transport}",
        )

    if transport == "iso":
        return KinectStreamError(
            code="KINECT_STREAM_NO_FRAMES",
            title=f"No {what} Frames Received (Stock ISO Mode)",
            summary=(
                f"Connected to Kinect {kinect_model} (Stock ISO), but received 0 {what} frames after {elapsed_s:.1f} s."
            ),
            fixes=(
                "Plug the Kinect directly into a dedicated PC USB port (USB hubs often block Xbox 360 ISO bandwidth).",
                "Check that 'Xbox NUI Camera' (045E:02AE) is bound to 'WinUSB' in Zadig (https://zadig.akeo.ie/).",
                "Power-cycle the Kinect (unplug 12V wall power + USB for 5 seconds) and try again.",
            ),
            detail=f"model={kinect_model}, transport=iso, rgb_ok={got_rgb}, depth_ok={got_depth}, xfer_status={last_transfer_status}",
        )

    return KinectStreamError(
        code="KINECT_STREAM_NO_FRAMES",
        title=f"No {what} Frames Received",
        summary=f"Connected to Kinect {kinect_model} ({transport.upper()}), but received 0 {what} frames after {elapsed_s:.1f} s.",
        fixes=(
            "Power-cycle the Kinect (unplug BOTH 12V wall power and USB for 5 seconds), then reconnect.",
            "Try selecting Kinect Mode 'stock' or 'auto' if you were using an overclocked profile.",
            "Move the Kinect to a direct USB port on your PC and check that the 12V wall power brick LED is green.",
        ),
        detail=f"model={kinect_model}, transport={transport}, rgb_ok={got_rgb}, depth_ok={got_depth}, xfer_status={last_transfer_status}",
    )
