#!/usr/bin/env bash
# cloud-whisper — setup script for Apple Silicon Macs.
#
# Verifies prerequisites, creates a local Python virtual environment in .venv,
# and installs the pinned dependencies from requirements.txt.
#
# Usage:
#   ./setup.sh                # uses python3.13 if available, falls back to python3.12 / python3.11
#   PYTHON=python3.13 ./setup.sh   # force a specific interpreter

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

bold()  { printf "\033[1m%s\033[0m\n" "$*"; }
ok()    { printf "  \033[32m✓\033[0m %s\n" "$*"; }
warn()  { printf "  \033[33m!\033[0m %s\n" "$*"; }
fail()  { printf "  \033[31m✗\033[0m %s\n" "$*" >&2; exit 1; }

bold "cloud-whisper :: setup"
echo

# 1. Architecture check ------------------------------------------------------
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  fail "Unsupported architecture: $ARCH. This project requires Apple Silicon (arm64)."
fi
ok "Architecture: arm64"

# 2. macOS check -------------------------------------------------------------
if [[ "$(uname -s)" != "Darwin" ]]; then
  fail "Unsupported OS: $(uname -s). macOS only."
fi
ok "OS: macOS ($(sw_vers -productVersion 2>/dev/null || echo unknown))"

# 3. ffmpeg ------------------------------------------------------------------
if ! command -v ffmpeg >/dev/null 2>&1; then
  fail "ffmpeg not found. Install it first: brew install ffmpeg"
fi
ok "ffmpeg: $(ffmpeg -version | head -1 | awk '{print $3}')"

# 4. Pick a Python interpreter ----------------------------------------------
# mlx-whisper wheels are reliable on 3.11–3.13. Python 3.14 is currently too new.
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  for candidate in python3.13 python3.12 python3.11; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PY="$candidate"
      break
    fi
  done
fi

if [[ -z "$PY" ]]; then
  fail "No supported Python interpreter found. Install Python 3.11, 3.12, or 3.13 (e.g. brew install python@3.13)."
fi

PY_VERSION="$($PY -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
case "$PY_VERSION" in
  3.11|3.12|3.13) ok "Python interpreter: $PY ($PY_VERSION)" ;;
  *)              fail "Python $PY_VERSION is not supported by this project. Use 3.11, 3.12, or 3.13." ;;
esac

# 5. RAM info (informational) ------------------------------------------------
RAM_BYTES="$(sysctl -n hw.memsize)"
RAM_GB=$(( RAM_BYTES / 1024 / 1024 / 1024 ))
if (( RAM_GB >= 16 )); then
  ok "RAM: ${RAM_GB} GB (>=16 GB → default model: whisper-large-v3-mlx)"
else
  warn "RAM: ${RAM_GB} GB (<16 GB → default model: whisper-large-v3-turbo)"
fi

# 6. Create virtual environment ---------------------------------------------
if [[ -d .venv ]]; then
  warn ".venv already exists — reusing it. Delete it manually to force a clean install."
else
  echo "  → creating .venv with $PY ..."
  "$PY" -m venv .venv
  ok "Created .venv"
fi

# 7. Install dependencies ----------------------------------------------------
echo "  → upgrading pip ..."
.venv/bin/pip install --quiet --upgrade pip
ok "pip upgraded ($(.venv/bin/pip --version | awk '{print $2}'))"

echo "  → installing requirements.txt (this can take a few minutes on first run) ..."
.venv/bin/pip install --quiet -r requirements.txt
ok "Dependencies installed"

# 8. Smoke test --------------------------------------------------------------
.venv/bin/python -c "import mlx_whisper; print('mlx_whisper', mlx_whisper.__version__ if hasattr(mlx_whisper, '__version__') else 'ok')" \
  || fail "mlx_whisper failed to import. See output above."
ok "mlx-whisper import OK"

echo
bold "Setup complete."
echo
echo "Next steps:"
echo "  1. Activate the venv:    source .venv/bin/activate"
echo "  2. Run a transcription:  python transcrever.py path/to/file.mp4"
echo "  3. With a domain prompt: python transcrever.py file.mp4 --prompt \"Kubernetes, Terraform, AWS, gRPC\""
echo
