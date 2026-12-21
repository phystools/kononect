"""Generate Chrono-style light & dark publication figures for Kononect v2.0 documentation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def _apply_theme(dark: bool) -> dict[str, str]:
    if dark:
        plt.rcParams.update({
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "text.color": "#e6edf3",
            "grid.color": "#262c36",
            "legend.facecolor": "#161b22",
            "legend.edgecolor": "#30363d",
        })
        return {"rgb": "#38bdf8", "dep": "#34d399", "hi": "#f472b6", "warn": "#fbbf24", "muted": "#6e7681", "accent": "#818cf8"}
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.labelcolor": "#0f172a",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0f172a",
        "grid.color": "#e2e8f0",
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
    })
    return {"rgb": "#0284c7", "dep": "#059669", "hi": "#db2777", "warn": "#d97706", "muted": "#94a3b8", "accent": "#4f46e5"}


def make_chart1(dark: bool) -> None:
    pal = _apply_theme(dark)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel A: Full 640x480 VGA Simultaneous RGB + Depth Progression
    labels = ["Stock ISO\n(240 MHz)", "safe Bulk\n(504 MHz)", "ultra 8Z\n(504 MHz)", "max 8Z\n(588/r15)", "extreme 8Z\n(588/r14)", "worldrecord\n(600/r14)"]
    rgb_fps = np.array([30.0, 42.0, 60.91, 66.33, 71.23, 72.52])
    dep_fps = np.array([30.0, 45.0, 55.97, 55.08, 55.70, 56.69])
    x = np.arange(len(labels))
    w = 0.58
    ax1.bar(x, rgb_fps, w, label="Full-VGA RGB (640x480)", color=pal["rgb"], edgecolor="none")
    ax1.bar(x, dep_fps, w, bottom=rgb_fps, label="Full-VGA Depth16Z (640x480)", color=pal["dep"], edgecolor="none")
    for i, tot in enumerate(rgb_fps + dep_fps):
        ax1.text(i, tot + 2.2, f"{tot:.1f} Hz", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 148)
    ax1.set_ylabel("Combined Full-VGA Sensor Rate (Hz)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Full-VGA (640x480) Silicon Overclock & Bayer8Z Progression", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel B: Live 17 ms Dynamic Depth ROI & Cropped High-Hz Ceiling
    r_labels = ["Dyn h=480\n(Full VGA)", "Dyn h=360\n(17ms hot)", "Dyn h=280\n(17ms hot)", "Dyn h=200\n(17ms hot)", "turbo260\n(640x180)", "turbo300\n(320x180)"]
    r_rgb = np.array([71.23, 71.10, 71.10, 71.10, 136.8, 169.3])
    r_dep = np.array([55.70, 69.80, 84.26, 112.76, 148.4, 156.2])
    x2 = np.arange(len(r_labels))
    ax2.bar(x2, r_rgb, w, label="RGB Stream (Hz)", color=pal["accent"], edgecolor="none")
    ax2.bar(x2, r_dep, w, bottom=r_rgb, label="Real 3D Depth16Z (Hz)", color=pal["hi"], edgecolor="none")
    for i, tot in enumerate(r_rgb + r_dep):
        ax2.text(i, tot + 5.5, f"{tot:.1f} Hz", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(r_labels, fontsize=8.5)
    ax2.set_ylim(0, 365)
    ax2.set_ylabel("Combined Hardware Frame Rate (Hz)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Live Dynamic Depth ROI (Full-VGA RGB) & Cropped Ceiling", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Kononect v2.0 — Xbox 360 Kinect 1473 (PS1080A6) Silicon Roofline", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    suf = "_dark" if dark else ""
    fig.savefig(OUT / f"chart1_silicon_roofline{suf}.png")
    plt.close(fig)


def make_chart2(dark: bool) -> None:
    pal = _apply_theme(dark)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7), dpi=160)

    # Panel A: DirectML vs Chrono-ROCm Native HIP Graph on AMD RX 6800S (gfx1032)
    models = ["ViTPose++-Small\n(balanced / eco)", "ViTPose++-Base\n(mocap)"]
    dml_ms = np.array([28.03, 12.82])
    hip_ms = np.array([3.50, 7.98])
    x = np.arange(len(models))
    w = 0.34
    ax1.bar(x - w / 2, dml_ms, w, label="ONNX DirectML (Baseline)", color=pal["muted"])
    ax1.bar(x + w / 2, hip_ms, w, label="Kononect Chrono-ROCm HIP Graph", color=pal["dep"])
    for i in range(len(models)):
        ax1.text(x[i] - w / 2, dml_ms[i] + 0.6, f"{dml_ms[i]:.2f} ms\n({1000/dml_ms[i]:.0f} Hz)", ha="center", va="bottom", fontsize=8.3)
        spd = dml_ms[i] / hip_ms[i]
        ax1.text(x[i] + w / 2, hip_ms[i] + 0.6, f"{hip_ms[i]:.2f} ms\n({1000/hip_ms[i]:.0f} Hz, {spd:.2f}x)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=pal["dep"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9)
    ax1.set_ylim(0, 35)
    ax1.set_ylabel("Per-Frame Inference Latency (ms, lower = better)", fontsize=9, fontweight="bold")
    ax1.set_title("Chrono-ROCm Wave32 HIP Graph vs. DirectML (RX 6800S)", fontsize=10.2, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel B: Live Host CPU% & dGPU% Overhead (120.0 Hz Amethyst VR Daemon)
    modes = ["Unoptimized\nDefault", "mocap\n(Standby)", "eco\n(<=40Hz Cap)", "balanced\n(Active VR)"]
    cpu_pct = np.array([13.42, 3.30, 5.21, 4.94])
    dgpu_pct = np.array([40.0, 0.0, 14.0, 20.0])
    x2 = np.arange(len(modes))
    ax2.bar(x2 - w / 2, cpu_pct, w, label="Host System CPU (%)", color=pal["rgb"])
    ax2.bar(x2 + w / 2, dgpu_pct, w, label="RX 6800S dGPU Duty (%)", color=pal["warn"])
    for i in range(len(modes)):
        ax2.text(x2[i] - w / 2, cpu_pct[i] + 0.8, f"{cpu_pct[i]:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax2.text(x2[i] + w / 2, dgpu_pct[i] + 0.8, f"{dgpu_pct[i]:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(modes, fontsize=8.8)
    ax2.set_ylim(0, 48)
    ax2.set_ylabel("System Utilization (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Zero-Spin Runtime + Heterogeneous iGPU Seg Offload (120 Hz SHM)", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Kononect v2.0 — Auto-Detected GPU Roofline & Live VR Gaming Overhead", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    suf = "_dark" if dark else ""
    fig.savefig(OUT / f"chart2_gpu_backends_and_overhead{suf}.png")
    plt.close(fig)


def make_chart3(dark: bool) -> None:
    pal = _apply_theme(dark)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=160)

    # Panel A: Severe Occlusion Failure Rate Reduction on 3-Min Blanket/Floor Rolls (t>=135s strict blind, 5,847 frames)
    metrics = ["Body Jumps\n(>25 cm/frame)", "L/R Limb\nCollapses (<4.5 cm)", "Background\nZ-Spikes (>20 cm)"]
    before = np.array([908, 473, 191])
    after = np.array([235, 6, 20])
    x = np.arange(len(metrics))
    w = 0.35
    ax1.bar(x - w / 2, before, w, label="Prior Baseline Tracker", color=pal["muted"])
    ax1.bar(x + w / 2, after, w, label="Kononect v2 (ST-OccNet v7 + Hungarian)", color=pal["dep"])
    for i in range(len(metrics)):
        red = 100.0 * (1.0 - after[i] / before[i])
        ax1.text(x[i] - w / 2, before[i] + 15, f"{before[i]}", ha="center", va="bottom", fontsize=8.5)
        ax1.text(x[i] + w / 2, after[i] + 15, f"{after[i]}\n(-{red:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=pal["dep"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.8)
    ax1.set_ylim(0, 1080)
    ax1.set_ylabel("Failure Event Count (lower = better)", fontsize=9.2, fontweight="bold")
    ax1.set_title("3-Min Extreme Blanket/Floor Rolls (5,847 Strict-Blind Frames)", fontsize=10.2, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.3)

    # Panel B: Strict-Blind Mean Reprojection Error (px) & Quiet 3D Jitter (mm) across all 3 real Kinect datasets
    clips = ["60s Chair Stress\n(1,104 blind fr)", "3-Min Blanket/Floor\n(5,847 blind fr)", "Extreme Crawl/Kicks\n(1,814 blind fr)"]
    reproj_px = np.array([5.48, 5.93, 7.57])
    jitter_mm = np.array([0.60, 0.37, 0.86])
    x2 = np.arange(len(clips))
    ax2.bar(x2 - w / 2, reproj_px, w, label="Strict-Blind Mean Reproj (px)", color=pal["rgb"])
    ax2.bar(x2 + w / 2, jitter_mm, w, label="Quiet 3D Jitter (mm)", color=pal["hi"])
    for i in range(len(clips)):
        ax2.text(x2[i] - w / 2, reproj_px[i] + 0.18, f"{reproj_px[i]:.2f} px", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.text(x2[i] + w / 2, jitter_mm[i] + 0.18, f"{jitter_mm[i]:.2f} mm", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=pal["hi"])
    ax2.set_xticks(x2)
    ax2.set_xticklabels(clips, fontsize=8.8)
    ax2.set_ylim(0, 9.6)
    ax2.set_ylabel("Error (px) / Quiet Micro-Movement Jitter (mm)", fontsize=9.0, fontweight="bold")
    ax2.set_title("Strict-Blind Accuracy Across 8,765 Real Kinect 1473 Frames", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.suptitle("Kononect v2.0 — Severe Occlusion Disambiguation & Sub-Millimeter Fidelity", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    suf = "_dark" if dark else ""
    fig.savefig(OUT / f"chart3_blind_occlusion_accuracy{suf}.png")
    plt.close(fig)


if __name__ == "__main__":
    for d in (False, True):
        make_chart1(d)
        make_chart2(d)
        make_chart3(d)
    print(f"Generated 6 Chrono-style light/dark figures in {OUT}")
