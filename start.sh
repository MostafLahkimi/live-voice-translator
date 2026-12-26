#!/usr/bin/env bash
# One command: install if needed, create virtual mic, start translator.
#   ./start.sh            English, fast mode (light, weak computers)
#   ./start.sh fr         French
#   ./start.sh en turbo   fastest, weakest computers
#   ./start.sh en quality Whisper small + NLLB OCJS-pruned 446 MB (lessons, weak-PC friendly)
#   ./start.sh en max     Whisper large-v3-turbo + NLLB (best, ~2.3 GB)
set -euo pipefail
cd "$(dirname "$0")"
LANG_CHOICE="${1:-en}"
MODE="${2:-fast}"
if [ ! -x .venv/bin/python ]; then
  echo "First run: installing (one-time download)..."
  if [ "$LANG_CHOICE" = "fr" ]; then ./scripts/install.sh fr; else ./scripts/install.sh; fi
fi
case "$MODE" in
  quality|max)
    if [ ! -f models/nllb-600m-int8/model.bin ]; then
      echo "Installing $MODE models (one-time download)..."
      ./scripts/install.sh "$MODE"
    fi
    ;;
esac
./scripts/setup-virtual-mic.sh || true
echo "In Google Meet choose microphone: LVT Virtual Microphone"
exec ./run.sh --lang "$LANG_CHOICE" --mode "$MODE"
# Lesson / teaching: ./start.sh en quality  (short clear sentences,
# small pause between sentences; EFTR + math algorithms handle
# mangled terms, loops and backlog)
