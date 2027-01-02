#!/usr/bin/env bash
# Kononect v4.3.1 Cross-Platform Auto-Installer (Linux & macOS)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PRESET="balanced"
GPU="auto"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset|--models)
      PRESET="${2:-balanced}"
      shift 2
      ;;
    --gpu)
      GPU="${2:-auto}"
      shift 2
      ;;
    --headless|--dev|--train|--no-chrono|--upgrade|--dry-run)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --skip-models)
      PRESET="none"
      shift
      ;;
    -h|--help)
      echo "Usage: ./install.sh [--preset balanced|mocap|v4_core|all|none] [--gpu auto|cuda|openvino|coreml|cpu] [--headless] [--dev] [--train]"
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

echo "========================================================================"
echo "  KONONECT v4.3.1 — One-Click Auto-Installer (Linux / macOS)"
echo "  https://github.com/phystools/kononect"
echo "========================================================================"

find_python() {
  for cand in python3.12 python3.11 python3.10 python3.13 python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" 2>/dev/null; then
        echo "$cand"
        return 0
      fi
    fi
  done
  return 1
}

PY_BIN="$(find_python || true)"
if [[ -z "${PY_BIN}" ]]; then
  echo "[!] Python 3.10 - 3.13 was not found on PATH."
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "    Install via Homebrew: brew install python@3.12 && ./install.sh"
  else
    echo "    Install via package manager (e.g. sudo apt install python3.12 python3.12-venv libusb-1.0-0) and re-run ./install.sh"
  fi
  exit 1
fi
echo "[1/3] Using Python: ${PY_BIN} ($("${PY_BIN}" --version))"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "[2/3] Creating isolated virtual environment (.venv)..."
  "${PY_BIN}" -m venv "${VENV_DIR}"
else
  echo "[2/3] Existing .venv detected -> verifying & updating dependencies..."
fi

echo "[3/3] Running Kononect hardware-aware dependency auto-installer..."
"${VENV_DIR}/bin/python" "${ROOT_DIR}/install_deps.py" --gpu "${GPU}" --models "${PRESET}" "${EXTRA_ARGS[@]}"

if [[ "$(uname -s)" == "Linux" ]]; then
  if ! ldconfig -p 2>/dev/null | grep -q "libusb-1.0"; then
    echo "[*] Hint: If accessing a physical Kinect over USB on Linux, install libusb (e.g. sudo apt install libusb-1.0-0)."
  fi
  if [[ ! -e /etc/udev/rules.d/51-kononect.rules && ! -e /etc/udev/rules.d/51-kinect.rules ]]; then
    echo "[*] Linux lets only root open the cameras. To use them as yourself, run these two lines and replug the cameras:"
    echo "      printf '%s\\n' 'SUBSYSTEM==\"usb\", ATTR{idVendor}==\"045e\", ATTR{idProduct}==\"02ae|02bf|02b0|02ad|02bb|02be|02c2\", MODE=\"0666\"' 'SUBSYSTEM==\"usb\", ATTR{idVendor}==\"1415\", ATTR{idProduct}==\"2000\", MODE=\"0666\"' | sudo tee /etc/udev/rules.d/51-kononect.rules"
    echo "      sudo udevadm control --reload-rules && sudo udevadm trigger"
  fi
fi

echo "[*] Precompiling native JIT binaries & GPU kernels so live tracking launches with zero compile stalls..."
"${VENV_DIR}/bin/python" "${ROOT_DIR}/kinect_120hz_tracker.py" --precompile-only || true

echo ""
echo "========================================================================"
echo "  KONONECT v4.3.1 INSTALLATION COMPLETE!"
echo "  Activate: source .venv/bin/activate"
echo "  Studio  : kononect-studio"
echo "  Tracker : kononect-track --hw-profile extreme"
echo "========================================================================"
