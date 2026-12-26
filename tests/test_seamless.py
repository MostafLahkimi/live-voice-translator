"""Seamless continuous-speech tests (2026-12-26): no cuts, no drops."""
import math
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lvt import audio
from lvt.seamless import (ProsodyJoiner, SentenceLedger, adaptive_pause_ms,
                          listener_timeline, normalize_rms, tapered_clauses,
                          trim_silence)


def tone(seconds, rate=22050, amp=9000, freq=220):
    return b"".join(struct.pack("<h", int(amp * math.sin(
        2 * math.pi * freq * i / rate))) for i in range(int(seconds * rate)))


def silence(seconds, rate=22050):
    return b"\x00\x00" * int(seconds * rate)


class TestTaperedClauses(unittest.TestCase):
    def test_short_first_long_later(self):
        text = ("Semiconductors are materials whose electrical "
                "conductivity lies between conductors and insulators "
                "and silicon is the most important example used in "
                "almost all electronic devices today.")
        clauses = tapered_clauses(text)
        self.assertGreaterEqual(len(clauses), 2)
        self.assertLessEqual(len(clauses[0].split()), 10)
        self.assertEqual(" ".join(clauses), text)

    def test_sentence_punctuation_breaks(self):
        self.assertEqual(tapered_clauses("Hi. My name is Mustafa."),
                         ["Hi.", "My name is Mustafa."])
        self.assertEqual(tapered_clauses(""), [])


class TestProsodyJoiner(unittest.TestCase):
    def test_trim_and_normalize(self):
        pcm = silence(0.5) + tone(0.5) + silence(0.5)
        trimmed = trim_silence(pcm, 22050)
        self.assertLess(len(trimmed), len(pcm) * 0.6)
        quiet = normalize_rms(tone(0.5, amp=2000))
        loud = normalize_rms(tone(0.5, amp=20000))
        def rms(b):
            s = struct.unpack(f"<{len(b)//2}h", b)
            return math.sqrt(sum(x * x for x in s) / len(s))
        self.assertAlmostEqual(rms(quiet), rms(loud), delta=rms(loud) * 0.25)

    def test_join_no_stacked_silence(self):
        j = ProsodyJoiner(rate=22050)
        out = j.feed(silence(0.4) + tone(0.6) + silence(0.4), 22050, "clause")
        out += j.feed(silence(0.4) + tone(0.6) + silence(0.4), 22050, "sentence")
        out += j.feed(tone(0.6), 22050, "sentence")
        dur = len(out) / 2 / 22050
        # 3x0.6s speech + clause/sentence pauses, NOT 3x1.4s raw
        self.assertLess(dur, 2.6)
        self.assertGreater(dur, 1.7)

    def test_adaptive_pause_shrinks_with_backlog(self):
        self.assertEqual(adaptive_pause_ms(0), 220)
        self.assertLess(adaptive_pause_ms(3), adaptive_pause_ms(0))
        self.assertGreaterEqual(adaptive_pause_ms(100), 70)


class TestLedgerAndTimeline(unittest.TestCase):
    def test_duplicate_suppressed_once(self):
        led = SentenceLedger()
        self.assertTrue(led.accept("مرحبا بالعالم", now=100.0))
        self.assertFalse(led.accept("مرحبا بالعالم", now=101.0))
        self.assertTrue(led.accept("مرحبا بالعالم", now=200.0))
        self.assertEqual(led.dropped_duplicates, 1)

    def test_fragment_detection(self):
        led = SentenceLedger()
        self.assertTrue(led.is_fragment_audio(0.5))
        self.assertFalse(led.is_fragment_audio(3.0))

    def test_lindley_gaps(self):
        starts, gaps = listener_timeline([5.0, 8.0, 20.0], [4.0, 4.0, 4.0],
                                         pause_s=0.2)
        self.assertEqual(starts[0], 5.0)
        self.assertAlmostEqual(gaps[0], 0.2)      # ready before prev end
        self.assertAlmostEqual(gaps[1], 6.8)      # starved: audible gap


class TestChunkerSeamless(unittest.TestCase):
    def feed(self, chunker, pcm, rate=16000):
        out, frame = [], int(rate * 0.03) * 2
        for i in range(0, len(pcm), frame):
            out += chunker.feed(pcm[i:i + frame])
        return out

    def test_preroll_keeps_onset(self):
        c = audio.SentenceChunker(silence_end_ms=350)
        self.feed(c, silence(1.0, 16000))
        out = self.feed(c, tone(1.0, 16000) + silence(0.6, 16000))
        self.assertEqual(len(out), 1)
        # pre-roll included: chunk longer than speech+trailing silence
        self.assertGreater(len(out[0]) / 2 / 16000, 1.45)

    def test_fragment_merged_not_dropped(self):
        c = audio.SentenceChunker(silence_end_ms=350, min_sentence_ms=900)
        out = self.feed(c, tone(0.4, 16000) + silence(0.6, 16000))
        self.assertEqual(out, [])                  # held, not dropped
        out = self.feed(c, tone(1.2, 16000) + silence(0.6, 16000))
        self.assertEqual(len(out), 1)
        self.assertGreater(len(out[0]) / 2 / 16000, 1.8)   # fragment inside

    def test_long_sentence_not_split_at_9s(self):
        c = audio.SentenceChunker(silence_end_ms=350,
                                  max_sentence_ms=12000)
        out = self.feed(c, tone(9.0, 16000) + silence(0.6, 16000))
        self.assertEqual(len(out), 1)


if __name__ == "__main__":
    unittest.main()
