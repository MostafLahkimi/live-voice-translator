#!/usr/bin/env bash
# Remove the LVT virtual microphone modules (safe to run repeatedly).
set -uo pipefail
command -v pactl >/dev/null || exit 0
# Unload remap-source first, then the null-sink it depends on.
for name in lvt_virtual_mic lvt_translator_sink; do
  pactl list short modules | awk -v n="$name" '$0 ~ n {print $1}' |
    while read -r id; do pactl unload-module "$id" 2>/dev/null || true; done
done
echo "✓ Virtual microphone removed."
