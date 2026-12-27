"""Kononect One-Click Model Downloader (with resume + SHA-256 verification).

Downloads the verified FP16 ONNX tracking models directly from official
`phystools/kononect` GitHub Releases (`v4.1.0` for `Kononect-v20.3` OmniBody v3
RGB-D 26-joint height/floor-aware tracker; `v4.0.0` for `Kononect-v16.2` RGB-D
26-joint depth-primary tracker, `Kononect-Foot6DoF-ROI v3`, `PromptDA-Nano` depth
completer, `ST-OccNet v12` Feet-26/Ultra-34, and opt-in `Kononect-v17 GV-Point3D`;
`v3.5.0` for `kinect_st_occnet_v8.onnx`; `v3.7.0` for `v10.3`; `v3.8.0` for `v11`;
`v1.0.0` for ViTPose++ & YOLO11-Seg) into `models/`.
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
V400_RELEASE_BASE = "https://github.com/phystools/kononect/releases/download/v4.0.0"
V410_RELEASE_BASE = "https://github.com/phystools/kononect/releases/download/v4.1.0"

FILE_URL_OVERRIDES: dict[str, str] = {
    "kinect_st_occnet_v8.onnx": f"{V350_RELEASE_BASE}/kinect_st_occnet_v8.onnx",
    "kinect_st_occnet_v10.onnx": f"{V370_RELEASE_BASE}/kinect_st_occnet_v10.onnx",
    "kinect_st_occnet_v11.onnx": f"{V380_RELEASE_BASE}/kinect_st_occnet_v11.onnx",
    "kinect_st_occnet_v12_feet26.onnx": f"{V400_RELEASE_BASE}/kinect_st_occnet_v12_feet26.onnx",
    "kinect_st_occnet_v12_ultra34.onnx": f"{V400_RELEASE_BASE}/kinect_st_occnet_v12_ultra34.onnx",
    "kinect_promptda_nano.onnx": f"{V400_RELEASE_BASE}/kinect_promptda_nano.onnx",
    "kononect_v16_cliff144_rgbd26_temp.onnx": f"{V400_RELEASE_BASE}/kononect_v16_cliff144_rgbd26_temp.onnx",
    "kononect_foot6dof_roi_v3_rgbd.onnx": f"{V400_RELEASE_BASE}/kononect_foot6dof_roi_v3_rgbd.onnx",
    "kononect_v17_gv_point3d_rgbd26_temp.onnx": f"{V400_RELEASE_BASE}/kononect_v17_gv_point3d_rgbd26_temp.onnx",
    "kononect_v20_omnibody_v3_rgbd26.onnx": f"{V410_RELEASE_BASE}/kononect_v20_omnibody_v3_rgbd26.onnx",
}

EXPECTED_SHA256: dict[str, str] = {
    "kinect_st_occnet_v10.onnx": "d4462d5863e1c92b7579d9823b05fdacb39e2f1324fe11b4a81a473a4565ed2b",
    "kinect_st_occnet_v11.onnx": "c81c78645b54464acc9c5b64211217a7f046f0675ac0e76bb6cb130cfd718fae",
    "kinect_st_occnet_v12_feet26.onnx": "fa39b78c710f0ac009ab09cd35dd82823fc4e6f1584ff68e796bd37504cd152a",
    "kinect_st_occnet_v12_ultra34.onnx": "41b0a77f6fb90f927c241e211c07622ef7e1c1dc54c28295c0aa37c7977191c6",
    "kinect_promptda_nano.onnx": "e7dbc3d2fce432303c8b0165a575fddca1a683b5cbdd565e4d66b0014a1dabd6",
    "kononect_v16_cliff144_rgbd26_temp.onnx": "faee4817cba5a76f0a26ea60bbcbc3b49569342e94ee24fd4098f93f87eed074",
    "kononect_foot6dof_roi_v3_rgbd.onnx": "7eacd0dfa0beb5e21cbacaff17590912c0cc218f321e27c2b1a1cb1069044422",
    "kononect_v17_gv_point3d_rgbd26_temp.onnx": "ad47c828e8596a1d8b1ec7cf36abe7746d803b001624ef82394e83fc473a748e",
    "kononect_v20_omnibody_v3_rgbd26.onnx": "ea9053b435c1e08857ab09582554f87cba6027bae0820a8edf1892a8f2700b3f",
}

EXPECTED_BYTES: dict[str, int] = {
    "kinect_st_occnet_v10.onnx": 4151233,
    "kinect_st_occnet_v11.onnx": 4182267,
    "kinect_st_occnet_v12_feet26.onnx": 1520879,
    "kinect_st_occnet_v12_ultra34.onnx": 1483311,
    "kinect_promptda_nano.onnx": 2058659,
    "kononect_v16_cliff144_rgbd26_temp.onnx": 25031370,
    "kononect_foot6dof_roi_v3_rgbd.onnx": 7820515,
    "kononect_v17_gv_point3d_rgbd26_temp.onnx": 28893085,
    "kononect_v20_omnibody_v3_rgbd26.onnx": 32409343,
}

OPTIONAL_MODELS: dict[str, str] = {
    "st_occnet_v10": "kinect_st_occnet_v10.onnx",
    "st_occnet_v11": "kinect_st_occnet_v11.onnx",
    "v17": "kononect_v17_gv_point3d_rgbd26_temp.onnx",
    "v20": "kononect_v20_omnibody_v3_rgbd26.onnx",
}

MODEL_SETS: dict[str, list[str]] = {
    "balanced": [
        "kinect_st_occnet_v8.onnx",
        "kinect_st_occnet_v12_feet26.onnx",
        "kinect_promptda_nano.onnx",
        "kononect_v20_omnibody_v3_rgbd26.onnx",
        "kononect_v16_cliff144_rgbd26_temp.onnx",
        "kononect_foot6dof_roi_v3_rgbd.onnx",
        "vitpose_plus_small_fp16.onnx",
        "yolo11n-seg.onnx",
    ],
    "mocap": [
        "kinect_st_occnet_v8.onnx",
        "kinect_st_occnet_v12_feet26.onnx",
        "kinect_st_occnet_v12_ultra34.onnx",
        "kinect_promptda_nano.onnx",
        "kononect_v20_omnibody_v3_rgbd26.onnx",
        "kononect_v16_cliff144_rgbd26_temp.onnx",
        "kononect_foot6dof_roi_v3_rgbd.onnx",
        "vitpose_plus_base_dml_fp16.onnx",
        "yolo11s-seg.onnx",
    ],
    "v4_core": [
        "kinect_st_occnet_v12_feet26.onnx",
        "kinect_st_occnet_v12_ultra34.onnx",
        "kinect_promptda_nano.onnx",
        "kononect_v20_omnibody_v3_rgbd26.onnx",
        "kononect_v16_cliff144_rgbd26_temp.onnx",
        "kononect_foot6dof_roi_v3_rgbd.onnx",
    ],
    "v20": [
        "kononect_v20_omnibody_v3_rgbd26.onnx",
    ],
    "v17": [
        "kononect_v17_gv_point3d_rgbd26_temp.onnx",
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
        "kinect_st_occnet_v12_feet26.onnx",
        "kinect_st_occnet_v12_ultra34.onnx",
        "kinect_promptda_nano.onnx",
        "kononect_v20_omnibody_v3_rgbd26.onnx",
        "kononect_v16_cliff144_rgbd26_temp.onnx",
        "kononect_foot6dof_roi_v3_rgbd.onnx",
        "kononect_v17_gv_point3d_rgbd26_temp.onnx",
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
        choices=("balanced", "mocap", "all", "v4_core", "v20", "v17", "st_occnet_v10", "st_occnet_v11"),
        default="balanced",
        help="Model set preset (default: balanced including v4.1 Kononect-v20.3 OmniBody v3 + Foot6DoF-v3 + PromptDA-Nano)",
    )
    ap.add_argument(
        "--v17",
        action="store_true",
        help="Also download opt-in SOTA Gravity-View 3D Point-Cloud Kononect-v17 (kononect_v17_gv_point3d_rgbd26_temp.onnx from v4.0.0)",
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
        help="Shorthand for --preset all (includes v4.0 core, opt-in v17/v11/v10.3, default v8, ViTPose++, and YOLO11-Seg)",
    )
    ap.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parent / "models")
    ap.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional release base URL override for all models (default: v4.0.0 for v12/v16.2/v17/Foot6DoF/PromptDA, v3.8.0 for v11, v3.7.0 for v10, v3.5.0 for v8, v1.0.0 for ViTPose++/YOLO11)",
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    preset = "all" if args.download_all else args.preset
    files = list(MODEL_SETS[preset])
    if args.v17 and "kononect_v17_gv_point3d_rgbd26_temp.onnx" not in files:
        files.append("kononect_v17_gv_point3d_rgbd26_temp.onnx")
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
