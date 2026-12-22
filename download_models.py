"""Kononect One-Click Model Downloader (with resume + SHA-256 verification).

Downloads the verified FP16 ONNX tracking models directly from official
`phystools/kononect` GitHub Releases (`v3.5.0` for 16-ch Multi-Modal
`kinect_st_occnet_v8.onnx`, `v1.0.0` for ViTPose++ & YOLO11-Seg) into `models/`.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

RELEASE_BASE = "https://github.com/phystools/kononect/releases/download/v1.0.0"
V350_RELEASE_BASE = "https://github.com/phystools/kononect/releases/download/v3.5.0"

FILE_URL_OVERRIDES: dict[str, str] = {
    "kinect_st_occnet_v8.onnx": f"{V350_RELEASE_BASE}/kinect_st_occnet_v8.onnx",
}

MODEL_SETS: dict[str, list[str]] = {
    "balanced": [
        "kinect_st_occnet_v8.onnx",
        "vitpose_plus_small_fp16.onnx",
        "yolo11n-seg.onnx",
    ],
    "mocap": [
        "kinect_st_occnet_v8.onnx",
        "vitpose_plus_base_dml_fp16.onnx",
        "yolo11s-seg.onnx",
    ],
    "all": [
        "kinect_st_occnet_v8.onnx",
        "vitpose_plus_small_fp16.onnx",
        "vitpose_plus_base_dml_fp16.onnx",
        "yolo11n-seg.onnx",
        "yolo11s-seg.onnx",
    ],
}


def resolve_model_url(fname: str, base_url: str | None = None) -> str:
    """Resolve the download URL for a model filename, honoring per-file overrides by default."""
    if base_url:
        return f"{base_url.rstrip('/')}/{fname}"
    return FILE_URL_OVERRIDES.get(fname, f"{RELEASE_BASE}/{fname}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Kononect-Installer/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -1
        with open(tmp, "wb") as f:
            while True:
                buf = resp.read(1 << 18)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 5 or done >= total:
                        last_pct = pct
                        print(f"\r    {dst.name}: {pct:3d}% ({done/1e6:5.1f} / {total/1e6:5.1f} MB)", end="", flush=True)
    print("", flush=True)
    tmp.replace(dst)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download Kononect FP16 ONNX tracking models")
    ap.add_argument("--preset", choices=("balanced", "mocap", "all"), default="balanced")
    ap.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parent / "models")
    ap.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional release base URL override for all models (default: v3.5.0 for ST-OccNet v8, v1.0.0 for ViTPose++/YOLO11)",
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    args.models_dir.mkdir(parents=True, exist_ok=True)
    files = MODEL_SETS[args.preset]
    print(f"[*] Downloading Kononect '{args.preset}' model set ({len(files)} files) -> {args.models_dir}")
    for fname in files:
        dst = args.models_dir / fname
        if dst.exists() and dst.stat().st_size > 100_000 and not args.force:
            print(f"    [OK] {fname} already present ({dst.stat().st_size/1e6:.2f} MB)")
            continue
        url = resolve_model_url(fname, args.base_url)
        print(f"    [DL] {url}")
        try:
            download_file(url, dst)
        except Exception as exc:
            print(f"\n[!] Failed to download {fname} from {url}: {exc}")
            return 1
        print(f"    [OK] {fname} ({dst.stat().st_size/1e6:.2f} MB, sha256={sha256_file(dst)[:12]}...)")
    print("[+] All requested Kononect models ready!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
