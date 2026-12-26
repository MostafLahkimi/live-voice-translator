"""Real-microphone selection: never capture the LVT virtual mic.

Regression (Mustafa's PC, 2026-12-26): after the virtual mic was
created and selected in Meet it became the default source, so
default-source capture heard silence and no text appeared.
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from lvt import audio  # noqa: E402

REAL = "alsa_input.pci-0000_00_1f.3.analog-stereo"
PACTl = (
    f"51\t{REAL}\tmodule-alsa-card.c\ts16le 2ch 48000Hz\tRUNNING\n"
    "167\tlvt_virtual_mic\tmodule-remap-source.c\tfloat32le 2ch 48000Hz\tSUSPENDED\n"
    "168\tlvt_translator_sink.monitor\tmodule-null-sink.c\tfloat32le 2ch 48000Hz\tSUSPENDED\n"
    "52\talsa_output.pci-0000_00_1f.3.analog-stereo.monitor\tmodule-alsa-card.c\ts16le 2ch 48000Hz\tIDLE\n"
)


class TestRealMicSelection(unittest.TestCase):
    def test_parse_pactl_sources(self):
        self.assertEqual(audio.parse_pactl_sources(PACTl),
                         [REAL, "lvt_virtual_mic",
                          "lvt_translator_sink.monitor",
                          "alsa_output.pci-0000_00_1f.3.analog-stereo.monitor"])
        self.assertEqual(audio.parse_pactl_sources(""), [])

    def test_is_real_mic_source(self):
        self.assertTrue(audio.is_real_mic_source(REAL))
        self.assertFalse(audio.is_real_mic_source("lvt_virtual_mic"))
        self.assertFalse(audio.is_real_mic_source("lvt_translator_sink.monitor"))
        self.assertFalse(audio.is_real_mic_source("anything.monitor"))
        self.assertFalse(audio.is_real_mic_source(""))
        self.assertFalse(audio.is_real_mic_source(None))

    def test_default_virtual_mic_falls_back_to_real(self):
        sources = audio.parse_pactl_sources(PACTl)
        self.assertEqual(
            audio.select_real_mic_source(sources, "lvt_virtual_mic"), REAL)

    def test_default_monitor_falls_back_to_real(self):
        sources = audio.parse_pactl_sources(PACTl)
        self.assertEqual(
            audio.select_real_mic_source(
                sources, "alsa_output.pci-0000_00_1f.3.analog-stereo.monitor"),
            REAL)

    def test_real_default_is_honoured(self):
        sources = [REAL, "alsa_input.usb-headset", "lvt_virtual_mic"]
        self.assertEqual(
            audio.select_real_mic_source(sources, "alsa_input.usb-headset"),
            "alsa_input.usb-headset")

    def test_no_real_mic_returns_none(self):
        self.assertIsNone(audio.select_real_mic_source(
            ["lvt_virtual_mic", "x.monitor"], "lvt_virtual_mic"))
        self.assertIsNone(audio.select_real_mic_source([], None))

    def test_override_always_wins(self):
        self.assertEqual(
            audio.select_real_mic_source([REAL], REAL, "my.mic"), "my.mic")
        with mock.patch.dict(os.environ, {"LVT_MIC_SOURCE": "my.mic"}):
            self.assertEqual(audio.real_mic_source(), "my.mic")

    def test_capture_command_names_real_device(self):
        with mock.patch.object(audio.shutil, "which",
                               side_effect=lambda t: "/usr/bin/" + t), \
                mock.patch.object(audio, "real_mic_source",
                                  return_value=REAL):
            cmd = audio.mic_capture_command()
        self.assertEqual(cmd[0], "parecord")
        self.assertIn(f"--device={REAL}", cmd)

    def test_capture_command_explicit_source(self):
        with mock.patch.object(audio.shutil, "which",
                               side_effect=lambda t: "/usr/bin/" + t):
            cmd = audio.mic_capture_command(source="chosen.mic")
        self.assertIn("--device=chosen.mic", cmd)


if __name__ == "__main__":
    unittest.main()
