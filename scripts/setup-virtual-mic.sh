#!/usr/bin/env bash
# Create the virtual microphone that Google Meet will select.
#
# How it works (standard PulseAudio / PipeWire-pulse approach):
#   1. module-null-sink  -> a silent "speaker" named lvt_translator_sink.
#      The translator plays the English voice INTO this sink.
#   2. module-remap-source -> exposes that sink's monitor as a microphone
#      named lvt_virtual_mic, labelled "LVT Virtual Microphone".
#      In Google Meet > Settings > Audio > Microphone, choose it.
# Your real microphone stays free for the translator to listen to.
set -euo pipefail

SINK="lvt_translator_sink"
SOURCE="lvt_virtual_mic"
LABEL="LVT Virtual Microphone (translated voice)"

command -v pactl >/dev/null || { echo "pactl not found: sudo apt install pulseaudio-utils"; exit 1; }

# Idempotent: remove previous instances first.
"$(dirname "$0")/teardown-virtual-mic.sh" >/dev/null 2>&1 || true

pactl load-module module-null-sink \
  sink_name="$SINK" \
  sink_properties=device.description="LVT Translator Output (do not select as speaker)" >/dev/null

pactl load-module module-remap-source \
  master="${SINK}.monitor" \
  source_name="$SOURCE" \
  source_properties=device.description="$LABEL" >/dev/null

echo "✓ Virtual microphone created: $LABEL"
echo "  In Google Meet: Settings ⚙ > Audio > Microphone > choose '$LABEL'"
echo "  Keep your speakers/headphones as the normal output so you hear the other party."
pactl list short sources | grep "$SOURCE" || true
