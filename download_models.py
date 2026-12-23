"""Kononect One-Click Model Downloader (with resume + SHA-256 verification).

Downloads the verified FP16 ONNX tracking models directly from official
`phystools/kononect` GitHub Releases (`v3.5.0` for default 16-ch Multi-Modal
`kinect_st_occnet_v8.onnx`, `v3.7.0` for opt-in 25-ch biomechanics
`kinect_st_occnet_v10.onnx`, `v3.8.0` for opt-in 32-ch Depth+OOF+Contact
`kinect_st_occnet_v11.onnx`, `v1.0.0` for ViTPose++ & YOLO11-Seg) into `models/`.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

RELEASE_BASE = "https://github.com/phystools/kononect/releases/download/v1.0.0"
V350_RELEASE_BASE = "https://github.com/phystools/kononect/releases/download/v3.5.0"
V370_RELEASE_BASE = "https://github.com/phystools/kononect/releases/download/v3.7.0"
V380_RELEASE_BASE = "https://github.com/phystools/kononect/releases/download/v3.8.0"

FILE_URL_OVERRIDES: dict[str, str] = {
    "kinect_st_occnet_v8.onnx": f"{V350_RELEASE_BASE}/kinect_st_occnet_v8.onnx",
    "kinect_st_occnet_v10.onnx": f"{V370_RELEASE_BASE}/kinect_st_occnet_v10.onnx",
    "kinect_st_occnet_v11.onnx": f"{V380_RELEASE_BASE}/kinect_st_occnet_v11.onnx",
}

EXPECTED_SHA256: dict[str, str] = {
    "kinect_st_occnet_v10.onnx": "d4462d5863e1c92b7579d9823b05fdacb39e2f1324fe11b4a81a473a4565ed2b",
    "kinect_st_occnet_v11.onnx": "c81c78645b54464acc9c5b64211217a7f046f0675ac0e76bb6cb130cfd718fae",
}

EXPECTED_BYTES: dict[str, int] = {
    "kinect_st_occnet_v10.onnx": 4151233,
    "kinect_st_occnet_v11.onnx": 4182267,
}

OPTIONAL_MODELS: dict[str, str] = {
    "st_occnet_v10": "kinect_st_occnet_v10.onnx",
    "st_occnet_v11": "kinect_st_occnet_v11.onnx",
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
    "st_occnet_v10": [
        "kinect_st_occnet_v10.onnx",
    ],
    "st_occnet_v11": [
        "kinect_st_occnet_v11.onnx",
    ],
    "all": [
        "kinect_st_occnet_v8.onnx",
        "kinect_st_occnet_v10.onnx",
        "kinect_st_occnet_v11.onnx",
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
    ap.add_argument(
        "--preset",
        choices=("balanced", "mocap", "all", "st_occnet_v10", "st_occnet_v11"),
        default="balanced",
        help="Model set preset (default: balanced; use st_occnet_v11 / st_occnet_v10 for opt-in ST-OccNet models, or all)",
    )
    ap.add_argument(
        "--v10",
        action="store_true",
        help="Also download opt-in 25-ch KinectBioHybrid-SwivelIK v10.3 (kinect_st_occnet_v10.onnx from v3.7.0)",
    )
    ap.add_argument(
        "--v11",
        action="store_true",
        help="Also download opt-in 32-ch KinectBioHybrid-OOF v11 (kinect_st_occnet_v11.onnx from v3.8.0)",
    )
    ap.add_argument(
        "--all",
        dest="download_all",
        action="store_true",
        help="Shorthand for --preset all (includes default v8, opt-in v10.3 & v11, ViTPose++, and YOLO11-Seg)",
    )
    ap.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parent / "models")
    ap.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional release base URL override for all models (default: v3.8.0 for v11, v3.7.0 for v10, v3.5.0 for v8, v1.0.0 for ViTPose++/YOLO11)",
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    preset = "all" if args.download_all else args.preset
    files = list(MODEL_SETS[preset])
    if args.v10 and "kinect_st_occnet_v10.onnx" not in files:
        files.append("kinect_st_occnet_v10.onnx")
    if args.v11 and "kinect_st_occnet_v11.onnx" not in files:
        files.append("kinect_st_occnet_v11.onnx")

    args.models_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading Kononect '{preset}' model set ({len(files)} files) -> {args.models_dir}")
    for fname in files:
        dst = args.models_dir / fname
        exp_sha = EXPECTED_SHA256.get(fname)
        exp_bytes = EXPECTED_BYTES.get(fname)
        if dst.exists() and dst.stat().st_size > 100_000 and not args.force:
            sz = dst.stat().st_size
            if exp_sha is None or (sha256_file(dst) == exp_sha and (exp_bytes is None or sz == exp_bytes)):
                print(f"    [OK] {fname} already present ({sz/1e6:.2f} MB)")
                continue
            print(f"    [!] {fname} checksum/size mismatch on disk; re-downloading...")
        url = resolve_model_url(fname, args.base_url)
        print(f"    [DL] {url}")
        try:
            download_file(url, dst)
        except Exception as exc:
            print(f"\n[!] Failed to download {fname} from {url}: {exc}")
            return 1
        actual_sha = sha256_file(dst)
        actual_sz = dst.stat().st_size
        if exp_sha is not None and actual_sha != exp_sha:
            dst.unlink(missing_ok=True)
            print(f"\n[!] SHA-256 mismatch for {fname}: expected {exp_sha}, got {actual_sha}")
            return 1
        if exp_bytes is not None and actual_sz != exp_bytes:
            dst.unlink(missing_ok=True)
            print(f"\n[!] Byte-size mismatch for {fname}: expected {exp_bytes}, got {actual_sz}")
            return 1
        print(f"    [OK] {fname} ({actual_sz/1e6:.2f} MB, sha256={actual_sha[:12]}...)")
    print("[+] All requested Kononect models ready!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
