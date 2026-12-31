"""Build a clean, self-contained single-file `KononectRecorder-Windows-x64.exe` with native Windows 11 Fluent UI (`PySide6-Fluent-Widgets`).

Excludes heavy ML runtimes (`torch`, `onnxruntime`, `numba`, `scipy`, `matplotlib`, `PIL`) and unused Qt modules while
bundling Fluent UI, OpenCV, NumPy, Haar face-blur cascade, and `libusb-1.0` for zero-install Kinect `1414`/`1473`
(Stock ISO or Modded BULK) + PlayStation 3 Eye + ANY USB webcam data collection!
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
    yunet_onnx = ROOT / "kononect" / "assets" / "face_detection_yunet_2023mar.onnx"
    rust_dll_name = (
        "kononect_core_rs.dll" if platform.system() == "Windows"
        else ("libkononect_core_rs.dylib" if platform.system() == "Darwin" else "libkononect_core_rs.so")
    )
    rust_dll = ROOT / "kononect" / "native" / rust_dll_name
    if not yunet_onnx.is_file():
        raise FileNotFoundError(f"Required YuNet face blur model missing: {yunet_onnx}")
    if not rust_dll.is_file():
        raise FileNotFoundError(f"Required native Rust fast codec DLL missing: {rust_dll}")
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
        "--windowed",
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
        "--add-binary",
        f"{rust_dll}{sep}kononect/native",
        "--add-data",
        f"{yunet_onnx}{sep}kononect/assets",
        "--collect-data",
        "qfluentwidgets",
        "--collect-data",
        "qframelesswindow",
        "--hidden-import",
        "libusb_package",
        "--hidden-import",
        "qfluentwidgets",
        "--hidden-import",
        "qframelesswindow",
        "--hidden-import",
        "PySide6.QtSvg",
        "--hidden-import",
        "PySide6.QtSvgWidgets",
        "--hidden-import",
        "PySide6.QtXml",
        "--hidden-import",
        "kononect.autoinstall",
        "--hidden-import",
        "kononect.camera",
        "--hidden-import",
        "kononect.rust_backend",
        "--hidden-import",
        "kononect.led",
        "--hidden-import",
        "kononect.kinect_errors",
        "--hidden-import",
        "kononect.ik_solver",
        "--hidden-import",
        "kononect.silhouette_skeleton",
        "--hidden-import",
        "kononect.vr_augment",
        "--hidden-import",
        "kononect.multikonnect.cloud_fusion",
        "--hidden-import",
        "kononect.multikonnect.kinect_sync",
    ]
    if haar_xml.exists():
        cmd.extend(["--add-data", f"{haar_xml}{sep}cv2/data"])

    # Exclude massive ML/GPU/scientific libraries & unused Qt modules NOT needed for Fluent UI capture/compression/blurring!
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
        "tkinter",
        "pose_estimator_dml",
        "occlusion_tracker_3d",
        "kinect_chrono_gpu",
        "gpu_autotune",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebChannel",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.Qt3DExtras",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtSql",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtPositioning",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtTest",
        "PySide6.QtWebSockets",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtDesigner",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtNetwork",
    ]
    for ex in excludes:
        cmd.extend(["--exclude-module", ex])

    cmd.append(str(ROOT / "scripts" / "recorder_app.py"))
    print("[*] Building standalone Fluent UI recorder executable...", flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        return rc

    out_file = dist_dir / (f"{exe_name}.exe" if platform.system() == "Windows" else exe_name)
    if out_file.exists():
        mb = out_file.stat().st_size / (1024.0 * 1024.0)
        print(f"[+] SUCCESS! Built standalone Fluent UI executable: {out_file} ({mb:.1f} MB)", flush=True)
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
