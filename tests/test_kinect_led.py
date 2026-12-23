"""Unit tests for cross-model Xbox 360 Kinect 1414/1473 front LED & accelerometer controller."""

from __future__ import annotations

import time

from kononect.led import (
    KinectAccelTilt,
    KinectLedController,
    LED_1414_OFF,
    LED_1414_YELLOW,
    LED_1473_OFF,
    LED_1473_SOLID_GREEN,
    LED_1473_SOLID_RED,
    LedMode,
)


class _MockTransport:
    def __init__(self, *, native_yellow: bool, backend: str) -> None:
        self.supports_native_yellow = native_yellow
        self.backend_name = backend
        self.sent: list[int] = []
        self.closed = False

    def send_raw_led(self, code: int) -> bool:
        self.sent.append(int(code))
        if not self.supports_native_yellow:
            time.sleep(0.002)
        return True

    def read_accel_and_tilt(self) -> KinectAccelTilt:
        return KinectAccelTilt(0, 819, 0, (0.0, 9.80665, 0.0), 0.0, self.backend_name)

    def close(self) -> None:
        self.closed = True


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
    assert ctrl.start_mode(LedMode.BLINK_YELLOW, on_s=0.06, off_s=0.06, restore_on_stop=LedMode.SOLID_GREEN)
    time.sleep(0.20)
    ctrl.stop(close_transport=True)

    assert tr.closed
    assert tr.sent.count(LED_1473_SOLID_GREEN) >= 5
    assert tr.sent.count(LED_1473_SOLID_RED) >= 5
    assert LED_1473_OFF in tr.sent
    assert tr.sent[-1] == LED_1473_SOLID_GREEN


def test_accel_and_tilt_passthrough() -> None:
    tr = _MockTransport(native_yellow=False, backend="mock_1473")
    ctrl = KinectLedController(transport=tr)
    at = ctrl.read_accel_and_tilt()
    assert at is not None
    assert abs(at.accel_mps2[1] - 9.80665) < 1e-4
    ctrl.stop()
