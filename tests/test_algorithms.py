"""Unit tests for lvt.algorithms.

Run: PYTHONPATH=src .venv/bin/python -m unittest tests.test_algorithms -v
No microphone, models, or network required.
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lvt.algorithms import (
    AdaptiveController,
    EchoGuard,
    TermMemory,
    needs_retranscription,
    protect,
    restore,
    score_segment,
    segment_score,
    split_sentences,
    text_similarity,
)


class TestProtectRestore(unittest.TestCase):
    def test_number_with_unit(self):
        masked, saved = protect("الجهد 5 V والتردد 50 Hz")
        self.assertEqual(masked, "الجهد ⟦0⟧ والتردد ⟦1⟧")
        self.assertEqual(saved, ["5 V", "50 Hz"])
        self.assertEqual(restore(masked, saved), "الجهد 5 V والتردد 50 Hz")

    def test_decimals_and_arabic_indic_digits(self):
        masked, saved = protect("القيمة 3.14 و ٣٫١٤ و ٥٠٪ و 1,000.5 kg")
        self.assertEqual(saved, ["3.14", "٣٫١٤", "٥٠٪", "1,000.5 kg"])
        self.assertNotIn("3", masked.replace("⟦", "").replace("⟧", "")
                         .replace("0", "").replace("1", "")
                         .replace("2", "").replace("3", ""))

    def test_units(self):
        text = "9.8 m/s², 2 eV, 500 nm, 12 µm, 300 K, 101 kPa, 2 A, 60 W, 5 J, 90%"
        _, saved = protect(text)
        self.assertEqual(
            saved,
            ["9.8 m/s²", "2 eV", "500 nm", "12 µm", "300 K",
             "101 kPa", "2 A", "60 W", "5 J", "90%"],
        )

    def test_formulae_and_greek(self):
        masked, saved = protect("E=mc² و ΔE = hν و F = ma و α و λmax و H2O")
        self.assertEqual(saved, ["E=mc²", "ΔE = hν", "F = ma", "α", "λmax", "H2O"])
        self.assertEqual(restore(masked, saved),
                         "E=mc² و ΔE = hν و F = ma و α و λmax و H2O")

    def test_scientific_fraction_negative(self):
        _, saved = protect("سرعة 3×10⁸ m/s وشحنة 1.6e-19 C وحرارة -5 °C ونسبة 1/2")
        self.assertEqual(saved, ["3×10⁸ m/s", "1.6e-19 C", "-5 °C", "1/2"])

    def test_standalone_unit_but_not_article(self):
        masked, saved = protect("measured in Hz, a cat sat")
        self.assertEqual(saved, ["Hz"])
        self.assertIn("a cat", masked)

    def test_prose_equation_not_swallowed(self):
        masked, saved = protect("Energy = mass times speed")
        self.assertEqual(masked, "Energy = mass times speed")
        self.assertEqual(saved, [])

    def test_restore_tolerates_mt_spacing_and_brackets(self):
        _, saved = protect("5 V and 50 Hz")
        self.assertEqual(restore("⟦ 0 ⟧ and [1]", saved), "5 V and 50 Hz")
        self.assertEqual(restore("⟦٠⟧ and ⟦ ١ ⟧", saved), "5 V and 50 Hz")

    def test_restore_reordered_and_unknown(self):
        _, saved = protect("5 V and 50 Hz")
        self.assertEqual(restore("⟦1⟧ then ⟦0⟧", saved), "50 Hz then 5 V")
        self.assertEqual(restore("⟦9⟧", saved), "⟦9⟧")  # unknown: left alone

    def test_existing_placeholder_protected(self):
        masked, saved = protect("القيمة ⟦7⟧ والتيار 2 A")
        self.assertEqual(saved, ["⟦7⟧", "2 A"])
        self.assertEqual(restore(masked, saved), "القيمة ⟦7⟧ والتيار 2 A")

    def test_empty_and_plain_text(self):
        self.assertEqual(protect(""), ("", []))
        self.assertEqual(protect("مرحبا بالعالم"), ("مرحبا بالعالم", []))
        self.assertEqual(restore("مرحبا", []), "مرحبا")


class TestTermMemory(unittest.TestCase):
    def test_first_choice_wins_and_variant_rewritten(self):
        mem = TermMemory()
        self.assertEqual(mem.observe("الجهد", "voltage"), "voltage")
        self.assertEqual(mem.observe("الجهد", "potential"), "voltage")
        self.assertEqual(
            mem.apply("The potential rises and the potential falls."),
            "The voltage rises and the voltage falls.",
        )

    def test_capitalisation_preserved(self):
        mem = TermMemory()
        mem.remember("التيار", "current", variants=["electric flow"])
        self.assertEqual(mem.apply("Electric flow increases."),
                         "Current increases.")

    def test_longest_variant_first(self):
        mem = TermMemory()
        mem.remember("المجال", "field", variants=["domain"])
        mem.remember("المجال الكهربائي", "electric field",
                     variants=["electrical domain"])
        self.assertEqual(mem.apply("the electrical domain is strong"),
                         "the electric field is strong")

    def test_arabic_normalisation(self):
        mem = TermMemory()
        mem.remember("الإلكترون", "electron")
        self.assertIn("الالكترون", mem)
        self.assertEqual(mem.get("الإِلِكْتْرُون"), "electron")

    def test_overwrite(self):
        mem = TermMemory()
        mem.remember("الجهد", "voltage")
        self.assertEqual(mem.remember("الجهد", "potential", overwrite=True),
                         "potential")
        self.assertEqual(mem.apply("the voltage"), "the potential")

    def test_apply_append_missing(self):
        mem = TermMemory()
        mem.remember("المقاومة", "resistance")
        self.assertEqual(
            mem.apply("It increases.", source_text="المقاومة تزداد",
                      on_missing="append"),
            "It increases. (resistance)",
        )
        self.assertEqual(
            mem.apply("It increases.", source_text="المقاومة تزداد"),
            "It increases.",
        )

    def test_terms_len_clear_and_validation(self):
        mem = TermMemory()
        mem.remember("القدرة", "power")
        self.assertEqual(mem.terms, {"القدرة": "power"})
        self.assertEqual(len(mem), 1)
        mem.clear()
        self.assertEqual(len(mem), 0)
        with self.assertRaises(ValueError):
            mem.remember("", "x")
        with self.assertRaises(ValueError):
            mem.apply("x", on_missing="shout")


class TestAdaptiveController(unittest.TestCase):
    def test_starts_fast_and_upgrades_after_streak(self):
        ctl = AdaptiveController()
        self.assertEqual(ctl.mode, "fast")
        self.assertEqual(ctl.update(120, 0.30, 80), "fast")   # streak 1
        self.assertEqual(ctl.update(120, 0.30, 80), "fast")   # streak 2
        self.assertEqual(ctl.update(120, 0.30, 80), "quality")  # streak 3

    def test_severe_pressure_drops_to_turbo_immediately(self):
        ctl = AdaptiveController(initial_mode="quality")
        self.assertEqual(ctl.update(1500, 0.40, 80), "turbo")

    def test_high_cpu_drops_to_turbo(self):
        ctl = AdaptiveController()
        self.assertEqual(ctl.update(200, 95, 80), "turbo")  # percent accepted

    def test_hysteresis_stays_in_turbo_until_clearly_better(self):
        ctl = AdaptiveController(initial_mode="turbo")
        # Borderline samples (predicted ~600 ms) must not bounce out of turbo.
        for _ in range(4):
            self.assertEqual(ctl.update(600, 0.70, 100), "turbo")
        # Clearly comfortable samples upgrade one step after the streak.
        modes = [ctl.update(100, 0.30, 80) for _ in range(6)]
        self.assertEqual(modes[-1], "quality")
        self.assertIn("fast", modes)  # passed through fast, did not jump

    def test_hysteresis_band_keeps_quality(self):
        ctl = AdaptiveController(initial_mode="quality")
        # Above the 300 ms entry threshold but inside the 420 ms exit band.
        for _ in range(3):
            self.assertEqual(ctl.update(380, 0.55, 100), "quality")

    def test_long_sentence_caps_quality(self):
        ctl = AdaptiveController()
        for _ in range(5):
            mode = ctl.update(100, 0.20, 500)
        self.assertEqual(mode, "fast")

    def test_quality_downgrade_needs_two_bad_samples(self):
        ctl = AdaptiveController(initial_mode="quality")
        self.assertEqual(ctl.update(700, 0.80, 100), "quality")  # first bad
        # EMA still high on the second sample -> downgrade to fast.
        self.assertEqual(ctl.update(700, 0.80, 100), "fast")

    def test_validation_and_reset(self):
        ctl = AdaptiveController()
        with self.assertRaises(ValueError):
            ctl.update(-1, 0.5, 10)
        with self.assertRaises(ValueError):
            ctl.update(float("nan"), 0.5, 10)
        with self.assertRaises(ValueError):
            AdaptiveController(initial_mode="ludicrous")
        ctl.update(2000, 0.9, 10)
        ctl.reset()
        self.assertEqual(ctl.mode, "fast")


class TestEchoGuard(unittest.TestCase):
    def setUp(self):
        self.guard = EchoGuard()
        self.guard.note_spoken("the voltage is five volts",
                               start_time=10.0, end_time=12.0)

    def test_exact_echo_during_playback_suppressed(self):
        self.assertEqual(
            self.guard.decide("the voltage is five volts", 10.5, 12.0),
            "suppress",
        )

    def test_partial_echo_in_tail_suppressed(self):
        self.assertTrue(self.guard.is_echo("voltage is five volts", 12.4, 13.0))

    def test_same_text_long_after_is_allowed(self):
        self.assertEqual(
            self.guard.decide("the voltage is five volts", 60.0, 62.0), "allow")

    def test_different_text_during_playback_allowed(self):
        self.assertEqual(
            self.guard.decide("please repeat the last point", 10.5, 11.5),
            "allow",
        )

    def test_original_before_playback_allowed(self):
        # The source sentence itself, recognised before we spoke.
        self.assertEqual(
            self.guard.decide("the voltage is five volts", 5.0, 7.0), "allow")

    def test_explain_reports_score_and_match(self):
        decision, score, matched = self.guard.explain(
            "the voltage is five volts", 11.0, 12.0)
        self.assertEqual(decision, "suppress")
        self.assertEqual(score, 1.0)
        self.assertEqual(matched, "the voltage is five volts")

    def test_similarity_helper(self):
        self.assertEqual(text_similarity("Hello, world!", "hello world"), 1.0)
        self.assertEqual(text_similarity("yes", "no"), 0.0)
        self.assertGreater(
            text_similarity("the current increases slowly",
                            "current increases"), 0.7)
        self.assertLess(
            text_similarity("the current increases", "a completely different topic"),
            0.5)

    def test_empty_incoming_allowed(self):
        self.assertEqual(self.guard.decide("", 11.0, 11.5), "allow")


class TestConfidenceGate(unittest.TestCase):
    def test_threshold(self):
        self.assertTrue(needs_retranscription(0.50))
        self.assertFalse(needs_retranscription(0.90))
        self.assertFalse(needs_retranscription(0.65))  # at threshold: pass
        self.assertTrue(needs_retranscription(0.80, threshold=0.90))

    def test_unknown_confidence_needs_retranscription(self):
        self.assertTrue(needs_retranscription(None))
        self.assertTrue(needs_retranscription(math.nan))

    def test_percent_confidence_understood(self):
        self.assertFalse(needs_retranscription(90))
        self.assertTrue(needs_retranscription(40))

    def test_invalid_confidence_raises(self):
        with self.assertRaises(ValueError):
            needs_retranscription(150)
        with self.assertRaises(ValueError):
            needs_retranscription(-0.1)

    def test_segment_score_penalises_weak_word(self):
        good = segment_score([0.95, 0.95, 0.95])
        weak = segment_score([0.95, 0.95, 0.20])
        self.assertAlmostEqual(good, 0.95)
        self.assertLess(weak, 0.65)  # one bad word drags it under the gate
        self.assertTrue(needs_retranscription(weak))

    def test_segment_score_weights_dicts_and_empty(self):
        self.assertEqual(segment_score([]), 0.0)
        self.assertAlmostEqual(
            segment_score([{"confidence": 1.0}, {"confidence": 0.0}],
                          weights=[3.0, 1.0]),
            0.7 * 0.75 + 0.3 * 0.0,
        )
        self.assertEqual(score_segment([0.8]), segment_score([0.8]))
        with self.assertRaises(ValueError):
            segment_score([0.8], weights=[1.0, 2.0])


class TestSplitSentences(unittest.TestCase):
    def test_strong_punctuation(self):
        text = "قال الدكتور إن الجهد يساوي 3.5 فولت. هل هذا صحيح؟ نعم! هذا صحيح تماما"
        self.assertEqual(
            split_sentences(text),
            ["قال الدكتور إن الجهد يساوي 3.5 فولت.", "هل هذا صحيح؟",
             "نعم!", "هذا صحيح تماما"],
        )

    def test_decimal_not_split(self):
        self.assertEqual(split_sentences("القيمة هي 3.14 تقريبا"),
                         ["القيمة هي 3.14 تقريبا"])

    def test_long_text_split_on_conjunctions_and_commas(self):
        text = ("في هذه المحاضرة سوف نتحدث عن الجهد الكهربائي والتيار، "
                "ثم سوف نشرح قانون أوم بالتفصيل، وبعد ذلك سوف نطبق القانون "
                "على دوائر بسيطة، بينما سوف نلاحظ كيف تتغير القدرة مع "
                "المقاومة، ولذلك يجب أن نفهم العلاقة بين هذه الكميات جيدا "
                "قبل أن ننتقل إلى الأمثلة العملية الصعبة")
        parts = split_sentences(text, max_chars=80)
        self.assertGreater(len(parts), 2)
        for part in parts:
            self.assertLessEqual(len(part), 85)  # small orphan-merge slack
        # No words lost or reordered (commas may move to clause ends).
        joined = " ".join(parts).replace("،", " ")
        self.assertEqual(joined.split(), text.replace("،", " ").split())

    def test_unpunctuated_long_text_split_at_words(self):
        text = " ".join(["كلمة"] * 100)
        parts = split_sentences(text, max_chars=60)
        self.assertGreater(len(parts), 3)
        for part in parts:
            self.assertLessEqual(len(part), 65)
        self.assertEqual(" ".join(parts).split(), text.split())

    def test_short_and_empty(self):
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences("   "), [])
        self.assertEqual(split_sentences("مرحبا بالعالم"), ["مرحبا بالعالم"])

    def test_newlines_and_semicolons(self):
        self.assertEqual(
            split_sentences("السطر الأول\nالسطر الثاني؛ السطر الثالث"),
            ["السطر الأول", "السطر الثاني؛", "السطر الثالث"],
        )

    def test_invalid_max_chars(self):
        with self.assertRaises(ValueError):
            split_sentences("نص", max_chars=5)


if __name__ == "__main__":
    unittest.main()
