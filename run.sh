#!/usr/bin/env bash
# Start Live Voice Translator.
# Prefers the Rust core (capture/VAD/orchestration/playback) when built;
# falls back to pure Python (same models, same modes) otherwise.
#   ./run.sh                  Rust core if available, else Python CLI
#   ./run.sh --python         force Python
#   ./run.sh --mode turbo     fastest (tiny whisper, more Arabic errors)
#   ./run.sh --mode quality   best Arabic (small whisper, slowest)
set -euo pipefail
export HF_HUB_DISABLE_XET=1
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src"
if [ "${1:-}" = "--python" ]; then
  shift
  exec .venv/bin/python -m lvt.app --cli "$@"
fi
if [ -x rust/target/release/lvt-core ]; then
  exec rust/target/release/lvt-core --root "$PWD" "$@"
fi
echo "Rust core not built — using Python fallback (see README: cargo build)."
exec .venv/bin/python -m lvt.app --cli "$@"
