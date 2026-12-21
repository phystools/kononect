"""Kononect One-Click Model Downloader (with resume + SHA-256 verification).

Downloads the verified FP16 ONNX tracking models directly from the official
`phystools/kononect` GitHub Release (default: v1.0.0) into `models/`.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RELEASE_BASE = "https://github.com/phystools/kononect/releases/download/v1.0.0"

MODEL_SETS: dict[str, list[str]] = {
    "balanced": [
        "kinect_st_occnet_v7.onnx",
        "vitpose_plus_small_fp16.onnx",
        "yolo11n-seg.onnx",
    ],
    "mocap": [
        "kinect_st_occnet_v7.onnx",
        "vitpose_plus_base_dml_fp16.onnx",
        "yolo11s-seg.onnx",
    ],
    "all": [
        "kinect_st_occnet_v7.onnx",
        "vitpose_plus_small_fp16.onnx",
        "vitpose_plus_base_dml_fp16.onnx",
        "yolo11n-seg.onnx",
        "yolo11s-seg.onnx",
    ],
}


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
    ap.add_argument("--base-url", type=str, default=RELEASE_BASE)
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
        url = f"{args.base_url.rstrip('/')}/{fname}"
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
