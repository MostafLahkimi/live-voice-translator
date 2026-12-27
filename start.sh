#!/usr/bin/env bash
# One command: install if needed, create virtual mic, start translator.
#   ./start.sh            English, fast mode (light, weak computers)
#   ./start.sh fr         French
#   ./start.sh en turbo   fastest, weakest computers
#   ./start.sh en quality Whisper small + NLLB OCJS-pruned 446 MB (lessons, weak-PC friendly)
#   ./start.sh en max     Whisper large-v3-turbo + NLLB (best, ~2.3 GB)
#   ./start.sh en cloud   NVIDIA free NIM APIs (needs internet + free
#                         NVIDIA_API_KEY; falls back to quality offline)
set -euo pipefail
cd "$(dirname "$0")"
LANG_CHOICE="${1:-en}"
MODE="${2:-fast}"
if [ ! -x .venv/bin/python ]; then
  echo "First run: installing (one-time download)..."
  if [ "$LANG_CHOICE" = "fr" ]; then ./scripts/install.sh fr; else ./scripts/install.sh; fi
fi
if [ "$MODE" = "cloud" ] && [ -z "${NVIDIA_API_KEY:-}" ] && [ ! -f "$HOME/.config/lvt/nvidia_api_key" ]; then
  echo "NVIDIA cloud mode needs your free API key (docs/CLOUD-NVIDIA.md)."
  echo "Paste it now (hidden, saved only on this computer, never shared):"
  read -rs NVIDIA_API_KEY; echo
  if [ -n "$NVIDIA_API_KEY" ]; then
    mkdir -p "$HOME/.config/lvt"
    printf '%s' "$NVIDIA_API_KEY" > "$HOME/.config/lvt/nvidia_api_key"
    chmod 600 "$HOME/.config/lvt/nvidia_api_key"
    export NVIDIA_API_KEY
  else
    echo "No key entered — starting offline quality mode instead."
    MODE="quality"
  fi
fi
case "$MODE" in
  quality|max|cloud)
    if [ ! -f models/nllb-600m-int8/model.bin ] && [ ! -f models/nllb-600m-ocjs/model.bin ]; then
      echo "Installing $MODE models (one-time download)..."
      ./scripts/install.sh "$MODE"
    fi
    ;;
esac
./scripts/setup-virtual-mic.sh || true
echo "In Google Meet choose microphone: LVT Virtual Microphone"
exec ./run.sh --lang "$LANG_CHOICE" --mode "$MODE"
# Continuous explanation: ./start.sh en cloud (fastest dubbing) or
# ./start.sh en quality (offline). Clause chunks stream while you talk.
