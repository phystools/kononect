"""Build a clean, self-contained single-file `KononectRecorder.exe` (Windows) / `KononectRecorder` (Linux/macOS).

Excludes heavy ML runtimes (`torch`, `onnxruntime`, `scipy`, `matplotlib`) so the standalone executable
stays compact (~45-70 MB) while bundling OpenCV, NumPy, Haar face-blur cascade, and `libusb-1.0` for
zero-install Kinect `1414`/`1473` + PlayStation 3 Eye + ANY USB webcam recording!
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import libusb_package

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    dist_dir = ROOT / "dist"
    build_dir = ROOT / "build_recorder"
    haar_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    libusb_dll = Path(str(libusb_package.get_library_path()))
    sep = ";" if platform.system() == "Windows" else ":"
    exe_name = "KononectRecorder-Windows-x64" if platform.system() == "Windows" else f"KononectRecorder-{platform.system()}-x64"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name",
        exe_name,
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(build_dir),
        "--specpath",
        str(build_dir),
        "--paths",
        str(ROOT),
        "--add-binary",
        f"{libusb_dll}{sep}libusb_package",
        "--hidden-import",
        "libusb_package",
        "--hidden-import",
        "tkinter",
        "--hidden-import",
        "tkinter.ttk",
        "--hidden-import",
        "tkinter.filedialog",
        "--hidden-import",
        "tkinter.messagebox",
    ]
    if haar_xml.exists():
        cmd.extend(["--add-data", f"{haar_xml}{sep}cv2/data"])

    # Exclude massive ML/GPU/scientific libraries NOT needed for capture/compression/blurring!
    excludes = [
        "torch",
        "torchvision",
        "torchaudio",
        "onnxruntime",
        "onnx",
        "scipy",
        "matplotlib",
        "pandas",
        "sklearn",
        "numba",
        "llvmlite",
        "PIL",
        "PIL.ImageTk",
        "pytest",
        "IPython",
        "jupyter",
        "pose_estimator_dml",
        "occlusion_tracker_3d",
        "kinect_chrono_gpu",
        "gpu_autotune",
    ]
    for ex in excludes:
        cmd.extend(["--exclude-module", ex])

    cmd.append(str(ROOT / "scripts" / "recorder_app.py"))
    print("[*] Building standalone recorder executable:", " ".join(cmd[:12]), "...", flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        return rc

    out_file = dist_dir / (f"{exe_name}.exe" if platform.system() == "Windows" else exe_name)
    if out_file.exists():
        mb = out_file.stat().st_size / (1024.0 * 1024.0)
        print(f"[+] SUCCESS! Built standalone executable: {out_file} ({mb:.1f} MB)", flush=True)
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
