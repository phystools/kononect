"""Regression tests for GUI firmware flasher non-interactive flow, Windows DPI scaling, and Model 1414 clocks."""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
FW_DIR = REPO_ROOT / "firmware"
if str(FW_DIR) not in sys.path:
    sys.path.insert(0, str(FW_DIR))

from kinect_turbo_capture import (
    MODEL_1414_MAX_RGB_EXTCLK_MHZ,
    compute_1414_rgb_div_for_pll,
    compute_1414_safe_clocks,
)
from kononect.camera import HARDWARE_PROFILES
from kononect.studio import compute_dpi_safe_window_rect


# ---------------------------------------------------------------------------
# 1. GUI Firmware Flasher Non-Interactive Flow (No stdin deadlock!)
# ---------------------------------------------------------------------------


def test_install_ps1_passes_yes_to_flasher_when_noninteractive() -> None:
    src = (REPO_ROOT / "install.ps1").read_text(encoding="utf-8")
    assert "kononect_flasher.py" in src
    assert 'if ($NonInteractive)' in src
    assert '"--yes"' in src
    assert "Kinect firmware flasher failed" in src


def test_flasher_confirm_or_abort_never_hangs_on_non_tty_stdin() -> None:
    import kononect_flasher as kf

    # With --yes -> immediately returns True without touching stdin
    assert kf._confirm_or_abort("Proceed? ", auto_yes=True) is True

    # Without --yes on non-TTY redirected pipe -> returns False immediately (zero hang!)
    fake_stdin = io.StringIO("")
    with patch.object(sys, "stdin", fake_stdin):
        assert kf._confirm_or_abort("Proceed? ", auto_yes=False) is False


def test_avalonia_installer_closes_stdin_and_sets_unbuffered() -> None:
    cs = (REPO_ROOT / "installer" / "KononectInstaller" / "MainWindow.axaml.cs").read_text(encoding="utf-8")
    assert 'RedirectStandardInput = true' in cs
    assert 'proc.StandardInput.Close()' in cs
    assert 'PYTHONUNBUFFERED' in cs
    assert 'FitWindowToWorkingArea()' in cs


# ---------------------------------------------------------------------------
# 2. Windows High-DPI Display Scaling & TV Working-Area Clamping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("avail_w", "avail_h", "ideal_w", "ideal_h", "min_w", "min_h"),
    [
        # 1080p TV @ 100% scaling
        (1920, 1040, 1320, 820, 760, 500),
        # 1080p TV @ 125% scaling
        (1536, 832, 1320, 820, 760, 500),
        # 1080p TV @ 150% scaling (exact screenshot scenario!)
        (1280, 693, 1320, 820, 760, 500),
        # 1080p TV @ 175% scaling
        (1097, 594, 1320, 820, 760, 500),
        # 1080p TV @ 200% scaling
        (960, 520, 1320, 820, 760, 500),
        # 768p laptop @ 125% scaling
        (1092, 582, 920, 780, 640, 480),
        # Secondary monitor with non-zero origin
        (1280, 693, 1320, 820, 760, 500),
    ],
)
def test_dpi_safe_window_rect_always_fits_inside_working_area(
    avail_w: int, avail_h: int, ideal_w: int, ideal_h: int, min_w: int, min_h: int
) -> None:
    ax, ay = 100, 40
    x, y, w, h, eff_min_w, eff_min_h = compute_dpi_safe_window_rect(
        ax, ay, avail_w, avail_h, ideal_w, ideal_h, min_w, min_h
    )
    assert eff_min_w <= w <= avail_w
    assert eff_min_h <= h <= avail_h
    assert x >= ax
    assert y >= ay
    assert (x + w) <= (ax + avail_w)
    assert (y + h) <= (ay + avail_h)


def test_studio_and_recorder_use_passthrough_dpi_and_flow_toolbar() -> None:
    st_src = (REPO_ROOT / "kononect" / "studio.py").read_text(encoding="utf-8")
    rec_src = (REPO_ROOT / "kononect" / "recorder.py").read_text(encoding="utf-8")
    assert "HighDpiScaleFactorRoundingPolicy.PassThrough" in st_src
    assert "FlowLayout(top_card" in st_src
    assert "closeWriteChannel()" in st_src
    assert "HighDpiScaleFactorRoundingPolicy.PassThrough" in rec_src


# ---------------------------------------------------------------------------
# 3. Model 1414 (PS1080 + MT9M112) Overclock & Raw Bayer Stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prof_name", ["stock", "safe", "auto", "ultra", "max", "extreme", "worldrecord", "roi120"])
def test_model_1414_safe_clocks_keep_mt9m112_in_spec_and_disable_bayer8z(prof_name: str) -> None:
    hp = HARDWARE_PROFILES[prof_name]
    pll, cdiv, idiv, rdiv, rgb_comp = compute_1414_safe_clocks(
        hp.pll_mhz, hp.cpu_div, hp.ir_div, hp.rgb_div, hp.rgb_compressed
    )
    # 0x000C=1 (Bayer8Z) breaks MT9M112 on Model 1414 (4.65 FPS, R<->B swap, 4-col stripes) -> MUST be False!
    assert rgb_comp is False

    rgb_mhz = pll / float(rdiv)
    cpu_mhz = pll / float(cdiv)
    ir_mhz = pll / float(idiv)
    if pll <= 240:
        assert rdiv == 5
        assert math.isclose(rgb_mhz, 48.0, abs_tol=0.1)
    else:
        # MT9M112 EXTCLK stays tightly inside [48.0, 51.0] MHz (never 16 MHz ramp drop or 33-42 MHz underclock!)
        assert 48.0 <= rgb_mhz <= MODEL_1414_MAX_RGB_EXTCLK_MHZ + 0.01, f"{prof_name}: {rgb_mhz:.2f} MHz"
        # Hard PS1080 PRIME_PROCESSOR invariant: AHB/CPU clock MUST strictly exceed IR clock (cdiv < idiv, >= 1.15x)!
        # Running cpu_div==ir_div==6 (84==84 MHz) starves EP2 Depth16Z down to ~2 Hz!
        assert cdiv < idiv, f"{prof_name}: cdiv={cdiv} must be < idiv={idiv}"
        assert (cpu_mhz / ir_mhz) >= 1.15, f"{prof_name}: AHB/IR ratio {cpu_mhz/ir_mhz:.2f}x < 1.15x"
        # Depth IR divider preserved so proven 55-56 FPS Depth16Z runs at full speed!
        assert idiv == hp.ir_div


def test_model_1414_clocks_guard_equal_cpu_ir_dividers() -> None:
    """Even if caller explicitly passes cpu_div == ir_div, guard enforces cpu_div < ir_div."""
    pll, cdiv, idiv, rdiv, rgb_comp = compute_1414_safe_clocks(504, 6, 6, 14, True)
    assert rgb_comp is False
    assert cdiv < idiv
    assert (pll / cdiv) > (pll / idiv)


def test_model_1414_pll_ramp_never_starves_or_overclocks_mt9m112() -> None:
    """Every 12 MHz PLL hop from 240 MHz -> 600 MHz must keep MT9M112 EXTCLK in [42.0, 51.0] MHz (never 16 MHz!)."""
    for n in range(0x13, (600 // 12)):
        pll_mhz = (n + 1) * 12
        rdiv = compute_1414_rgb_div_for_pll(pll_mhz)
        rgb_mhz = pll_mhz / float(rdiv)
        assert 42.0 <= rgb_mhz <= MODEL_1414_MAX_RGB_EXTCLK_MHZ + 0.01, f"n={n} ({pll_mhz}MHz)/{rdiv}={rgb_mhz:.2f}"
