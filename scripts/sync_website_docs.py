"""Sync canonical docs/*.md, figures, SVG lockups, and MITNC-1.0 LICENSE into Astro Starlight `website/`."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
WEB = ROOT / "website"
CONTENT = WEB / "src" / "content" / "docs"


def _strip_h1(md: str) -> str:
    lines = md.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines = lines[1:]
    return "\n".join(lines) + "\n"


def _rewrite_figures_and_links(md: str) -> str:
    # Convert GitHub <picture> light/dark blocks into Starlight theme-synced img pairs
    pic_re = re.compile(
        r'<picture>\s*<source\s+media="\(prefers-color-scheme:\s*dark\)"\s+srcset="(?:docs/)?figures/([^"]+)">\s*'
        r'<img\s+alt="([^"]+)"\s+src="(?:docs/)?figures/([^"]+)">\s*</picture>',
        re.MULTILINE,
    )
    md = pic_re.sub(
        lambda m: (
            f'<img class="kononect-fig-light" src="/kononect/figures/{m.group(3)}" alt="{m.group(2)}" />\n'
            f'<img class="kononect-fig-dark" src="/kononect/figures/{m.group(1)}" alt="{m.group(2)}" />'
        ),
        md,
    )
    # Rewrite relative doc links to Starlight base URLs
    link_map = {
        "(ADVANCED_GUIDE.md)": "(/kononect/guides/advanced/)",
        "(BENCHMARKS.md)": "(/kononect/benchmarks/)",
        "(BEGINNER_GUIDE.md)": "(/kononect/guides/beginner/)",
        "(STOCK_SDK_MIGRATION.md)": "(/kononect/guides/stock-sdk-migration/)",
        "(HARDWARE_AND_FIRMWARE_MAP.md)": "(/kononect/hardware/firmware-map/)",
        "(ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md)": "(/kononect/guides/architecture-audit/)",
        "(MULTIKONNECT_GUIDE.md)": "(/kononect/guides/multikonnect/)",
        "(CONTRIBUTE_DATA.md)": "(/kononect/contribute/)",
        "(KONONECT_STUDIO.md)": "(/kononect/studio/)",
        "(ROADMAP_V3_MULTI_CAMERA.md)": "(/kononect/roadmap/multi-camera/)",
    }
    for k, v in link_map.items():
        md = md.replace(k, v)
    return md


def sync_page(src: Path, dst: Path, title: str, description: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    body = _rewrite_figures_and_links(_strip_h1(src.read_text(encoding="utf-8")))
    fm = f"---\ntitle: \"{title}\"\ndescription: \"{description}\"\n---\n\n"
    dst.write_text(fm + body, encoding="utf-8")


def main() -> None:
    # 1. Copy figures & SVG lockups into website/public/
    pub_figs = WEB / "public" / "figures"
    pub_figs.mkdir(parents=True, exist_ok=True)
    for png in (DOCS / "figures").glob("*.png"):
        shutil.copy2(png, pub_figs / png.name)

    pub_assets = WEB / "public" / "assets"
    pub_assets.mkdir(parents=True, exist_ok=True)
    for svg in (WEB / "src" / "assets").glob("*.svg"):
        shutil.copy2(svg, pub_assets / svg.name)

    # 2. Sync markdown guides cleanly
    sync_page(
        DOCS / "BEGINNER_GUIDE.md",
        CONTENT / "guides" / "beginner.md",
        "Beginner's Guide & Tutorial",
        "Plain-English walkthrough of the Kinect 1473 hardware mod, Bayer8Z/Depth16Z compression, Dynamic ROI, 3D pose & occlusion tracking, Amethyst VR setup, and Python SDK tutorials.",
    )
    sync_page(
        DOCS / "ADVANCED_GUIDE.md",
        CONTENT / "guides" / "advanced.md",
        "Advanced Engineering & Multi-GPU Guide",
        "PS1080A6 PLL/register clocking laws, bit-exact UYVY-stride Bayer8Z & Depth16Z codecs, live 17 ms Dynamic ROI, and multi-vendor GPU architecture tuning.",
    )
    sync_page(
        DOCS / "BENCHMARKS.md",
        CONTENT / "benchmarks.md",
        "Benchmarks & Silicon Roofline",
        "Primary-source Xbox 360 Kinect 1473 silicon roofline, Chrono-ROCm vs. DirectML latency, live VR overhead, and 8,765-frame strict-blind accuracy.",
    )
    sync_page(
        DOCS / "ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md",
        CONTENT / "guides" / "architecture-audit.md",
        "Architecture Audit & Optimization",
        "Full-system engineering audit across USB 2.0 Bulk DMA, Numba nogil codecs, multi-vendor GPU runtimes, occlusion disambiguation, and 120 Hz lock-free SHM.",
    )
    sync_page(
        DOCS / "HARDWARE_AND_FIRMWARE_MAP.md",
        CONTENT / "hardware" / "firmware-map.md",
        "Hardware & Firmware Register Map",
        "Complete PS1080A6, MT9M001, and MT9M114 register map, 69-word bulk_3072_v3 patch manifest, and verified silicon ceilings.",
    )
    sync_page(
        DOCS / "MULTIKONNECT_GUIDE.md",
        CONTENT / "guides" / "multikonnect.md",
        "Multikonnect (Multi-Kinect, PS3 Eye & Webcams)",
        "Heterogeneous multi-camera 3D tracking fusing Kinects (1414/1473 with IR anti-interference sync), 60-187 Hz PlayStation 3 Eyes, and any USB/network webcam.",
    )
    sync_page(
        DOCS / "CONTRIBUTE_DATA.md",
        CONTENT / "contribute.md",
        "Data Collector (Fluent UI) & Help Train",
        "Windows 11 Fluent UI KononectRecorder-Windows-x64.exe with Face Blurring checkbox (ON by default), Stock or Modded Kinect 1414/1473 support, live RGB+Depth previewer, saved .zip clip player, Kinect error troubleshooting, and community submission to resonite on Discord.",
    )
    sync_page(
        DOCS / "KONONECT_STUDIO.md",
        CONTENT / "studio.md",
        "Kononect Studio & Avalonia Installer",
        "Windows 11 Fluent UI Kononect Studio SDK Previewer (2x2 Quad View, interactive 3D point cloud, .ply export, One-Click Install) and standalone Avalonia 11 One-Click Installer (KononectInstaller-Windows-x64.exe).",
    )
    sync_page(
        DOCS / "ROADMAP_V3_MULTI_CAMERA.md",
        CONTENT / "roadmap" / "multi-camera.md",
        "v3.0 Multikonnect Status & Roadmap",
        "What shipped in Kononect v3.0 (Model 1414 + Multikonnect + native PS3 Eye) and upcoming v3.1+ batched multi-view GPU milestones.",
    )

    # 3. Generate exact MITNC-1.0 License page from root LICENSE
    lic_txt = (ROOT / "LICENSE").read_text(encoding="utf-8").strip()
    lic_md = (
        "---\n"
        'title: "License (MITNC-1.0)"\n'
        'description: "MIT + NO CLAUDE License (MITNC-1.0) governing Kononect and KononectPlugin."\n'
        "---\n\n"
        "`SPDX-License-Identifier: LicenseRef-MITNC-1.0`\n\n"
        "Kononect (`phystools/kononect`) and the companion Amethyst plugin (`phystools/kononectplugin`) "
        "are open-sourced by **phystools** under the **MIT + NO CLAUDE License (`MITNC-1.0`)**.\n\n"
        "```text\n"
        f"{lic_txt}\n"
        "```\n"
    )
    (CONTENT / "license.md").write_text(lic_md, encoding="utf-8")
    print("Synced all Starlight docs, figures, SVG lockups, and MITNC-1.0 license!")


if __name__ == "__main__":
    main()
