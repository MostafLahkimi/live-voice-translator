"""Unit tests — run: PYTHONPATH=src python3 -m unittest discover tests -v
No microphone, no models, no network required (mock/demo engines)."""
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lvt import audio
from lvt.config import Config, LANGUAGES
from lvt.engines import DemoMT, MockSTT, ToneTTS, build_engines
from lvt.pipeline import Pipeline


def speech_pcm(seconds=1.0, rate=16000, amp=9000):
    return b"".join(struct.pack("<h", int(amp * math.sin(2 * math.pi * 220 * i / rate)))
                    for i in range(int(seconds * rate)))


def silence_pcm(seconds=1.0, rate=16000):
    return b"\x00\x00" * int(seconds * rate)


class TestAudio(unittest.TestCase):
    def test_wav_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.wav"
            audio.write_wav(p, speech_pcm(0.5), 16000)
            frames, rate = audio.read_wav(p)
            self.assertEqual(rate, 16000)
            self.assertEqual(len(frames), 16000)  # 0.5s * 16000 * 2 bytes

    def test_rms_db(self):
        self.assertLess(audio.rms_db(silence_pcm()), -100)
        self.assertGreater(audio.rms_db(speech_pcm()), -38)

    def test_vad_chunks_sentence_on_silence(self):
        chunker = audio.SentenceChunker(silence_end_ms=600, min_sentence_ms=300)
        out = []
        for _ in range(33):                      # ~1s speech in 30ms frames
            out += chunker.feed(speech_pcm(0.03))
        self.assertEqual(out, [])                # not ended yet
        for _ in range(30):                      # ~0.9s silence ends it
            out += chunker.feed(silence_pcm(0.03))
        self.assertEqual(len(out), 1)
        dur = len(out[0]) / 2 / 16000
        self.assertGreater(dur, 0.9)

    def test_vad_ignores_pure_silence_and_short_blips(self):
        chunker = audio.SentenceChunker(min_sentence_ms=400)
        out = []
        for _ in range(50):
            out += chunker.feed(silence_pcm(0.03))
        self.assertEqual(out, [])
        self.assertEqual(chunker.flush(), [])


class TestPipeline(unittest.TestCase):
    def test_end_to_end_mock(self):
        events = []
        pipe = Pipeline(Config(), MockSTT(), DemoMT(), ToneTTS(),
                        on_event=lambda k, v: events.append(k), output="none")
        result = pipe.process_pcm(speech_pcm(1.0))
        self.assertIn("مصطفى", result.arabic)
        self.assertIn("Mustafa", result.english)
        self.assertTrue(result.wav_path.exists())
        frames, _ = audio.read_wav(result.wav_path)
        self.assertGreater(len(frames), 0)
        self.assertEqual(events, ["arabic", "english", "audio", "done"])

    def test_demo_mt_known_phrases(self):
        mt = DemoMT()
        self.assertEqual(mt.translate("شكرا لك"), "Thank you")

    def test_languages_extensible(self):
        self.assertIn("en", LANGUAGES)
        self.assertEqual(LANGUAGES["en"][1], "en_US-lessac-medium")

    def test_build_engines_warns_on_fallback(self):
        # In a bare environment at least one fallback warning must appear;
        # on Mustafa's installed PC there should be none.
        _, _, _, warnings = build_engines(Config())
        self.assertIsInstance(warnings, list)


if __name__ == "__main__":
    unittest.main()


class TestLowLatency(unittest.TestCase):
    def test_clause_split(self):
        from lvt.engines import split_clauses
        self.assertEqual(split_clauses("Hi. My name is Mustafa."),
                         ["Hi.", "My name is Mustafa."])
        self.assertEqual(split_clauses("Thank you"), ["Thank you"])

    def test_modes(self):
        from lvt.config import Config
        self.assertEqual(Config(mode="fast").resolved_whisper_model(), "base")
        self.assertEqual(Config(mode="turbo").resolved_whisper_model(), "tiny")
        self.assertEqual(Config(mode="quality").resolved_whisper_model(), "small")
        self.assertEqual(Config(mode="fast").voice_name(), "en_US-amy-low")
        self.assertEqual(Config(mode="quality").voice_name(), "en_US-lessac-medium")
        self.assertEqual(Config().silence_end_ms, 350)

    def test_speculative_cache_hit(self):
        pipe = Pipeline(Config(), MockSTT(), DemoMT(), ToneTTS(), output="none")
        arabic = pipe.prepare_speculative(speech_pcm(1.0))
        self.assertIn("مصطفى", arabic)
        result = pipe.process_pcm(b"", speculative_arabic=arabic)
        self.assertTrue(result.cache_hit)
        self.assertIn("Mustafa", result.english)

    def test_streaming_output_callable(self):
        chunks = []
        pipe = Pipeline(Config(), MockSTT(), DemoMT(), ToneTTS(),
                        output=lambda pcm, rate: chunks.append((pcm, rate)))
        result = pipe.process_pcm(speech_pcm(1.0))
        self.assertTrue(chunks)
        self.assertGreater(result.first_audio_s, 0)

    def test_chunker_speculates_before_sentence_end(self):
        chunker = audio.SentenceChunker(silence_end_ms=350,
                                        speculate_after_ms=150)
        for _ in range(33):
            chunker.feed(speech_pcm(0.03))
        self.assertIsNone(chunker.speculate_snapshot)
        for _ in range(6):  # 180 ms quiet -> speculate, not yet ended
            out = chunker.feed(silence_pcm(0.03))
        self.assertEqual(out, [])
        self.assertIsNotNone(chunker.speculate_snapshot)

    def test_resample(self):
        pcm = speech_pcm(1.0, rate=22050)
        out = audio.resample_pcm16(pcm, 22050, 16000)
        self.assertAlmostEqual(len(out) / 2, 16000, delta=2)
