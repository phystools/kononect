"""Unit tests for cross-model Xbox 360 Kinect 1414/1473 front LED, watchdog, health & crash guardian."""

from __future__ import annotations

import mmap
import os
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from unittest.mock import MagicMock, patch

import pytest

import kononect
from kinect_turbo_capture import KinectTurboCapture
import kononect.led as led_mod
from kononect.led import (
    DEFAULT_1473_YELLOW_GREEN_RED_RATIO,
    DEFAULT_SHM_NAME,
    KinectAccelTilt,
    KinectLedController,
    KinectSystemHealth,
    LED_1414_GREEN,
    LED_1414_OFF,
    LED_1414_RED,
    LED_1414_YELLOW,
    LED_1473_OFF,
    LED_1473_SOLID_GREEN,
    LED_1473_SOLID_RED,
    LedMode,
    _AMETHYST_SHM_HDR_STRUCT,
    _AMETHYST_SHM_MAGIC,
    _AMETHYST_SHM_VERSION,
    _get_tick_count64,
    check_power_and_api_status,
    main as led_main,
    run_crash_guardian,
    run_shm_watch_loop,
    spawn_crash_guardian,
)


class _MockTransport:
    def __init__(self, *, native_yellow: bool, backend: str) -> None:
        self.supports_native_yellow = native_yellow
        self.backend_name = backend
        self.sent: list[int] = []
        self.sent_ts: list[tuple[float, int]] = []
        self.closed = False

    def send_raw_led(self, code: int) -> bool:
        c = int(code)
        self.sent.append(c)
        self.sent_ts.append((time.monotonic(), c))
        if not self.supports_native_yellow:
            time.sleep(0.002)
        return True

    def read_accel_and_tilt(self) -> KinectAccelTilt:
        return KinectAccelTilt(0, 819, 0, (0.0, 9.80665, 0.0), 0.0, self.backend_name)

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# Backward-compatibility tests (existing 1414/1473 LED & accel behavior)
# ---------------------------------------------------------------------------


def test_model_1414_blink_yellow_uses_native_yellow_and_restores_green() -> None:
    tr = _MockTransport(native_yellow=True, backend="mock_1414")
    ctrl = KinectLedController(transport=tr)
    assert ctrl.start_mode(LedMode.BLINK_YELLOW, on_s=0.06, off_s=0.06, restore_on_stop=LedMode.SOLID_GREEN)
    time.sleep(0.22)
    ctrl.stop(close_transport=True)

    assert tr.closed
    assert LED_1414_YELLOW in tr.sent
    assert LED_1414_OFF in tr.sent
    assert tr.sent[-1] == 1  # Restored to solid green on stop


def test_model_1473_blink_yellow_uses_high_rate_red_green_pwm_and_off_gap() -> None:
    tr = _MockTransport(native_yellow=False, backend="mock_1473")
    ctrl = KinectLedController(transport=tr)
    assert ctrl.start_mode(LedMode.BLINK_YELLOW, on_s=0.08, off_s=0.05, restore_on_stop=LedMode.SOLID_GREEN)
    time.sleep(0.24)
    ctrl.stop(close_transport=True)

    assert tr.closed
    g_cnt = tr.sent[:-1].count(LED_1473_SOLID_GREEN)
    r_cnt = tr.sent[:-1].count(LED_1473_SOLID_RED)
    assert g_cnt >= 10
    assert r_cnt >= 2
    # Default 5:1 Green:Red optical balance (compensates brighter Red die on Model 1473)
    assert DEFAULT_1473_YELLOW_GREEN_RED_RATIO == 5
    assert g_cnt >= 3 * r_cnt
    assert LED_1473_OFF in tr.sent
    assert tr.sent[-1] == LED_1473_SOLID_GREEN


def test_accel_and_tilt_passthrough() -> None:
    tr = _MockTransport(native_yellow=False, backend="mock_1473")
    ctrl = KinectLedController(transport=tr)
    at = ctrl.read_accel_and_tilt()
    assert at is not None
    assert abs(at.accel_mps2[1] - 9.80665) < 1e-4
    ctrl.stop()


# ---------------------------------------------------------------------------
# Semantic LedMode patterns & public exports
# ---------------------------------------------------------------------------


def test_semantic_modes_enum_values_and_exports() -> None:
    # Legacy modes remain 100% unchanged
    assert LedMode.OFF.value == "off"
    assert LedMode.SOLID_GREEN.value == "green"
    assert LedMode.SOLID_RED.value == "red"
    assert LedMode.SOLID_YELLOW.value == "yellow"
    assert LedMode.BLINK_GREEN.value == "blink-green"
    assert LedMode.BLINK_YELLOW.value == "blink-yellow"
    assert LedMode.BLINK_RED_YELLOW.value == "blink-red-yellow"

    # New semantic status modes
    assert LedMode.NO_12V_POWER.value == "no-12v-power"
    assert LedMode.MODDED_API_CONNECTED.value == "modded-api-connected"
    assert LedMode.FAULT_STALLED.value == "fault-stalled"

    # Package-level exports in kononect.__init__
    for name in (
        "KinectSystemHealth",
        "check_power_and_api_status",
        "spawn_crash_guardian",
        "run_crash_guardian",
        "run_shm_watch_loop",
    ):
        assert hasattr(kononect, name)
        assert name in kononect.__all__


@pytest.mark.parametrize("native_yellow", [True, False])
def test_no_12v_power_double_blink_red_pattern(native_yellow: bool) -> None:
    tr = _MockTransport(native_yellow=native_yellow, backend="mock_1414" if native_yellow else "mock_1473")
    ctrl = KinectLedController(transport=tr)
    assert ctrl.start_mode(LedMode.NO_12V_POWER, restore_on_stop=LedMode.OFF)
    time.sleep(0.55)  # Covers 140ms Red / 140ms Off / 140ms Red / Off
    ctrl.stop(close_transport=True)

    red = LED_1414_RED if native_yellow else LED_1473_SOLID_RED
    off = LED_1414_OFF if native_yellow else LED_1473_OFF
    assert tr.closed
    # Expect double-blink sequence [red, off, red, off, ...]
    assert tr.sent[:4] == [red, off, red, off]
    assert tr.sent[-1] == off


@pytest.mark.parametrize("native_yellow", [True, False])
def test_modded_api_connected_solid_yellow_active_pattern(native_yellow: bool) -> None:
    tr = _MockTransport(native_yellow=native_yellow, backend="mock_1414" if native_yellow else "mock_1473")
    ctrl = KinectLedController(transport=tr)
    assert ctrl.start_mode(LedMode.MODDED_API_CONNECTED, restore_on_stop=LedMode.SOLID_GREEN)
    time.sleep(0.30)  # Active/connected -> steady SOLID YELLOW (no red-only error blinks!)
    ctrl.stop(close_transport=True)

    assert tr.closed
    if native_yellow:
        assert tr.sent[0] == LED_1414_YELLOW
        assert LED_1414_RED not in tr.sent
        assert LED_1414_OFF not in tr.sent
        assert tr.sent[-1] == LED_1414_GREEN
    else:
        # Exclude the final restore SOLID_GREEN command when checking the PWM duty balance
        pwm_slice = tr.sent[:-1]
        g_cnt = pwm_slice.count(LED_1473_SOLID_GREEN)
        r_cnt = pwm_slice.count(LED_1473_SOLID_RED)
        assert g_cnt >= 25
        assert r_cnt >= 4
        # Green-dominant 5:1 PWM ratio (~83.3% G / 16.7% R) prevents red-dominated yellow on 1473
        assert g_cnt >= 3 * r_cnt
        assert LED_1473_OFF not in tr.sent
        assert tr.sent[-1] == LED_1473_SOLID_GREEN


@pytest.mark.parametrize("native_yellow", [True, False])
def test_fault_stalled_rapid_red_pattern(native_yellow: bool) -> None:
    tr = _MockTransport(native_yellow=native_yellow, backend="mock_1414" if native_yellow else "mock_1473")
    ctrl = KinectLedController(transport=tr)
    assert ctrl.start_mode(LedMode.FAULT_STALLED, restore_on_stop=LedMode.SOLID_GREEN)
    time.sleep(0.40)  # > 2x 150ms Red / 150ms Off half-cycles
    ctrl.stop(close_transport=True)

    red = LED_1414_RED if native_yellow else LED_1473_SOLID_RED
    off = LED_1414_OFF if native_yellow else LED_1473_OFF
    green = LED_1414_GREEN if native_yellow else LED_1473_SOLID_GREEN
    assert tr.closed
    assert tr.sent[:3] == [red, off, red]
    assert tr.sent[-1] == green


# ---------------------------------------------------------------------------
# In-process Keepalive Watchdog tests
# ---------------------------------------------------------------------------


def test_watchdog_modded_auto_stall_and_instant_recovery() -> None:
    tr = _MockTransport(native_yellow=True, backend="mock_1414")
    ctrl = KinectLedController(transport=tr)
    assert ctrl.start_mode(LedMode.BLINK_YELLOW, on_s=0.06, off_s=0.06, restore_on_stop=LedMode.SOLID_GREEN)
    assert ctrl.enable_watchdog(timeout_s=0.14, modded_mode=True)

    # Fresh non-API heartbeat -> stays BLINK_YELLOW
    ctrl.feed_heartbeat(api_connected=False, frame_seq=1)
    assert ctrl.current_mode == LedMode.BLINK_YELLOW
    assert not ctrl.is_stalled
    time.sleep(0.08)
    assert LED_1414_YELLOW in tr.sent

    # Let watchdog expire -> must automatically switch to FAULT_STALLED (rapid Red)
    time.sleep(0.26)
    assert ctrl.is_stalled
    assert ctrl.current_mode == LedMode.FAULT_STALLED
    idx_before_recovery = len(tr.sent)
    assert LED_1414_RED in tr.sent

    # Resume heartbeats with api_connected=True -> must immediately recover to MODDED_API_CONNECTED (solid Yellow!)
    for seq in range(2, 12):
        ctrl.feed_heartbeat(api_connected=True, frame_seq=seq)
        time.sleep(0.03)
    assert not ctrl.is_stalled
    assert ctrl.current_mode == LedMode.MODDED_API_CONNECTED
    recovered_slice = tr.sent[idx_before_recovery:]
    assert LED_1414_YELLOW in recovered_slice
    assert LED_1414_RED not in recovered_slice

    # Disconnect API while frames continue -> reverts to BLINK_YELLOW
    ctrl.feed_heartbeat(api_connected=False, frame_seq=13)
    assert ctrl.current_mode == LedMode.BLINK_YELLOW
    assert ctrl.last_frame_seq == 13

    ctrl.stop(close_transport=True)
    assert tr.sent[-1] == LED_1414_GREEN


def test_watchdog_stock_mode_stall_and_recovery_to_solid_green() -> None:
    tr = _MockTransport(native_yellow=True, backend="mock_1414")
    ctrl = KinectLedController(transport=tr)
    assert ctrl.start_mode(LedMode.SOLID_GREEN, restore_on_stop=LedMode.SOLID_GREEN)
    assert ctrl.enable_watchdog(timeout_s=0.12, modded_mode=False)

    ctrl.feed_heartbeat(api_connected=False, frame_seq=1)
    time.sleep(0.06)
    assert ctrl.current_mode == LedMode.SOLID_GREEN
    assert LED_1414_GREEN in tr.sent

    # Expire watchdog -> rapid flashing Red
    time.sleep(0.24)
    assert ctrl.is_stalled
    assert ctrl.current_mode == LedMode.FAULT_STALLED
    idx_stalled = len(tr.sent)
    assert LED_1414_RED in tr.sent

    # Resume heartbeat -> recovers directly to SOLID_GREEN
    ctrl.feed_heartbeat(api_connected=False, frame_seq=2)
    time.sleep(0.08)
    assert not ctrl.is_stalled
    assert ctrl.current_mode == LedMode.SOLID_GREEN
    assert LED_1414_GREEN in tr.sent[idx_stalled:]

    ctrl.stop(close_transport=True)


def test_feed_heartbeat_is_o1_lock_free_with_zero_caller_usb_io() -> None:
    tr = _MockTransport(native_yellow=True, backend="mock_1414")
    ctrl = KinectLedController(transport=tr)
    t0 = time.perf_counter()
    for i in range(2000):
        ctrl.feed_heartbeat(api_connected=False, frame_seq=i)
    dt = time.perf_counter() - t0

    assert tr.sent == []  # ZERO USB I/O on caller thread!
    assert ctrl.heartbeat_count == 2000
    assert ctrl.last_frame_seq == 1999
    assert dt < 0.25


# ---------------------------------------------------------------------------
# System health & Amethyst SHM seqlock probing tests (ZERO physical USB!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cam_probe", "has_mcu", "shm_probe", "expected_mode"),
    [
        ((False, False), True, (False, None, False), LedMode.NO_12V_POWER),
        ((False, False), False, (False, None, False), LedMode.OFF),
        ((True, False), True, (False, None, False), LedMode.SOLID_GREEN),
        ((True, True), True, (False, None, False), LedMode.BLINK_YELLOW),
        ((True, True), True, (True, 18.0, False), LedMode.MODDED_API_CONNECTED),
        # Stale software SHM with healthy 12V camera MUST NEVER turn LED red -> report idle mode!
        ((True, True), True, (False, 4200.0, True), LedMode.BLINK_YELLOW),
        ((True, False), True, (False, 5100.0, True), LedMode.SOLID_GREEN),
    ],
)
def test_check_power_and_api_status_recommendations(
    cam_probe: tuple[bool, bool],
    has_mcu: bool,
    shm_probe: tuple[bool, float | None, bool],
    expected_mode: LedMode,
) -> None:
    with (
        patch.object(led_mod, "_probe_camera_usb", return_value=cam_probe),
        patch.object(led_mod, "_probe_audio_motor_usb", return_value=has_mcu),
        patch.object(led_mod, "_probe_amethyst_shm", return_value=shm_probe),
    ):
        health = check_power_and_api_status(device_index=0, shm_name=DEFAULT_SHM_NAME)

    assert isinstance(health, KinectSystemHealth)
    assert health.has_12v_camera is cam_probe[0]
    assert health.is_modded_bulk is cam_probe[1]
    assert health.has_audio_motor is has_mcu
    assert health.shm_active is shm_probe[0]
    assert health.shm_age_ms == shm_probe[1]
    assert health.recommended_mode == expected_mode


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Named Shared Memory test")
def test_amethyst_shm_seqlock_probe_live_clean_close_and_zombie_stall() -> None:
    shm_tag = f"Local\\KononectLedTest_{os.getpid()}_{time.monotonic_ns()}"

    # 1) Absent mapping -> inactive & None age (and must NOT create a stray mapping)
    with (
        patch.object(led_mod, "_probe_camera_usb", return_value=(True, True)),
        patch.object(led_mod, "_probe_audio_motor_usb", return_value=True),
    ):
        h_absent = check_power_and_api_status(shm_name=shm_tag)
        assert h_absent.shm_active is False
        assert h_absent.shm_age_ms is None
        assert h_absent.recommended_mode == LedMode.BLINK_YELLOW

        mm = mmap.mmap(-1, 4096, tagname=shm_tag, access=mmap.ACCESS_WRITE)
        try:
            # 2) Live fresh publisher -> MODDED_API_CONNECTED
            now_ms = _get_tick_count64()
            _AMETHYST_SHM_HDR_STRUCT.pack_into(mm, 0, _AMETHYST_SHM_MAGIC, _AMETHYST_SHM_VERSION, 4, now_ms, 9, 20)
            h_live = check_power_and_api_status(shm_name=shm_tag, stale_ms=2000.0)
            assert h_live.shm_active is True
            assert h_live.shm_age_ms is not None and h_live.shm_age_ms < 500.0
            assert h_live.recommended_mode == LedMode.MODDED_API_CONNECTED

            # 3) Cleanly closed publisher (flags=0) -> BLINK_YELLOW (not stalled!)
            _AMETHYST_SHM_HDR_STRUCT.pack_into(mm, 0, _AMETHYST_SHM_MAGIC, _AMETHYST_SHM_VERSION, 6, now_ms, 0, 20)
            h_closed = check_power_and_api_status(shm_name=shm_tag, stale_ms=2000.0)
            assert h_closed.shm_active is False
            assert h_closed.recommended_mode == LedMode.BLINK_YELLOW

            # 4) Stale software SHM with healthy 12V camera -> BLINK_YELLOW (NEVER Red for software faults!)
            _AMETHYST_SHM_HDR_STRUCT.pack_into(mm, 0, _AMETHYST_SHM_MAGIC, _AMETHYST_SHM_VERSION, 8, now_ms - 5000, 8, 20)
            h_stale = check_power_and_api_status(shm_name=shm_tag, stale_ms=2000.0)
            assert h_stale.shm_active is False
            assert h_stale.shm_age_ms is not None and h_stale.shm_age_ms >= 4500.0
            assert h_stale.recommended_mode == LedMode.BLINK_YELLOW

            # 5) Writer crashed mid-seqlock write (software fault, 12V healthy) -> BLINK_YELLOW (never Red!)
            _AMETHYST_SHM_HDR_STRUCT.pack_into(mm, 0, _AMETHYST_SHM_MAGIC, _AMETHYST_SHM_VERSION, 9, now_ms - 5000, 8, 20)
            h_odd_stale = check_power_and_api_status(shm_name=shm_tag, stale_ms=2000.0)
            assert h_odd_stale.shm_active is False
            assert h_odd_stale.recommended_mode == LedMode.BLINK_YELLOW
        finally:
            mm.close()


# ---------------------------------------------------------------------------
# Out-of-Process Anti-Zombie Crash Guardian & --watch-shm CLI tests
# ---------------------------------------------------------------------------


def test_crash_guardian_waits_for_child_exit_never_flashes_red_when_12v_healthy() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.15)"])
    tr_12v = _MockTransport(native_yellow=True, backend="mock_1414")
    t0 = time.monotonic()
    with patch.object(led_mod, "_probe_camera_usb", return_value=(True, True)):
        rc = run_crash_guardian(child.pid, device_index=0, flash_duration_s=0.22, transport=tr_12v)
    dt = time.monotonic() - t0
    child.wait(timeout=2.0)

    assert rc == 0
    assert dt >= 0.12  # Waited for child process exit
    assert tr_12v.closed
    # Software crash with healthy 12V camera MUST NEVER flash Red -> cleanly restores SOLID_GREEN!
    assert LED_1414_RED not in tr_12v.sent
    assert tr_12v.sent[-1] == LED_1414_GREEN

    # When 12V camera power/connection IS lost, guardian signals hardware NO_12V_POWER Red then OFF
    tr_no12v = _MockTransport(native_yellow=False, backend="mock_1473")
    with patch.object(led_mod, "_probe_camera_usb", return_value=(False, False)):
        rc2 = run_crash_guardian(child.pid, device_index=0, flash_duration_s=0.18, transport=tr_no12v)
    assert rc2 == 0
    assert tr_no12v.closed
    assert LED_1473_SOLID_RED in tr_no12v.sent
    assert tr_no12v.sent[-1] == LED_1473_OFF


def test_spawn_crash_guardian_spawns_detached_watch_pid_command() -> None:
    fake_proc = MagicMock()
    with patch.object(led_mod.subprocess, "Popen", return_value=fake_proc) as mock_popen:
        proc = spawn_crash_guardian(42424, device_index=2, flash_duration_s=1.5)

    assert proc is fake_proc
    mock_popen.assert_called_once()
    cmd = mock_popen.call_args.args[0]
    kwargs = mock_popen.call_args.kwargs
    assert cmd[:6] == [sys.executable, "-m", "kononect.led", "--watch-pid", "42424", "--device-index"]
    assert cmd[6] == "2"
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert kwargs["stdout"] == subprocess.DEVNULL
    assert kwargs["stderr"] == subprocess.DEVNULL
    assert kwargs["close_fds"] is True


def test_watch_shm_loop_auto_transitions_across_all_semantic_modes() -> None:
    states = [
        KinectSystemHealth(False, False, True, False, None, LedMode.NO_12V_POWER),
        KinectSystemHealth(True, False, True, False, None, LedMode.SOLID_GREEN),
        KinectSystemHealth(True, True, True, False, None, LedMode.BLINK_YELLOW),
        KinectSystemHealth(True, True, True, True, 12.0, LedMode.MODDED_API_CONNECTED),
        KinectSystemHealth(True, True, True, False, 4000.0, LedMode.FAULT_STALLED),
    ]
    idx = {"n": 0}
    stop_evt = threading.Event()

    def _next_health(*_args, **_kwargs) -> KinectSystemHealth:
        i = idx["n"]
        if i < len(states):
            idx["n"] = i + 1
            return states[i]
        stop_evt.set()
        return states[-1]

    tr = _MockTransport(native_yellow=True, backend="mock_1414")
    with patch.object(led_mod, "check_power_and_api_status", side_effect=_next_health):
        rc = run_shm_watch_loop(
            device_index=0,
            shm_name=DEFAULT_SHM_NAME,
            poll_interval_s=0.05,
            transport=tr,
            stop_event=stop_evt,
            verbose=False,
        )

    assert rc == 0
    assert tr.closed
    assert LED_1414_RED in tr.sent
    assert LED_1414_GREEN in tr.sent
    assert LED_1414_YELLOW in tr.sent
    assert tr.sent[-1] == LED_1414_GREEN


def test_cli_status_prints_health_without_touching_usb(capsys: pytest.CaptureFixture[str]) -> None:
    fake_health = KinectSystemHealth(True, True, True, True, 14.5, LedMode.MODDED_API_CONNECTED)
    with patch.object(led_mod, "check_power_and_api_status", return_value=fake_health):
        rc = led_main(["--status"])

    out = capsys.readouterr().out
    assert rc == 0
    assert "modded-api-connected" in out
    assert "12V_camera=True" in out


# ---------------------------------------------------------------------------
# KinectTurboCapture rate-limited heartbeat + watchdog integration test
# ---------------------------------------------------------------------------


def test_kinect_turbo_capture_rate_limited_heartbeat_and_api_toggle() -> None:
    tr = _MockTransport(native_yellow=True, backend="mock_1414")
    ctrl = KinectLedController(transport=tr)
    assert ctrl.start_mode(LedMode.BLINK_YELLOW, on_s=0.06, off_s=0.06, restore_on_stop=LedMode.SOLID_GREEN)
    assert ctrl.enable_watchdog(timeout_s=0.5, modded_mode=True)

    cap = KinectTurboCapture(
        pll_mhz=504,
        depth_compressed=False,
        rgb_compressed=False,
        indicate_modded_led=True,
    )
    cap._led_ctrl = ctrl

    st = {"cur": bytearray(b"\x01\x02"), "ts_win": deque(maxlen=30), "lost": 0}
    # 10 rapid frames within 90 ms -> strictly rate-limited to 1 heartbeat call!
    for i in range(10):
        cap._submit_frame_buf(0x81, st, 100.0 + i * 0.01)
    assert ctrl.heartbeat_count == 1
    assert ctrl.last_frame_seq == 1

    # Frame after >= 250 ms interval triggers the next heartbeat
    cap._submit_frame_buf(0x81, st, 100.30)
    assert ctrl.heartbeat_count == 2
    assert ctrl.last_frame_seq == 2

    # Signalling API connection updates LED immediately to MODDED_API_CONNECTED
    cap.set_led_api_connected(True)
    assert ctrl.current_mode == LedMode.MODDED_API_CONNECTED

    cap.stop()
    assert cap._led_ctrl is None
    assert tr.closed
    assert tr.sent[-1] == LED_1414_GREEN
