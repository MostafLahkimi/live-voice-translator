"""Math-grounded algorithms tests: Viterbi DP, Bayes cascade,
queueing controller, entropy echo score, post-edit."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lvt.glossary import load_glossaries
from lvt.lesson_wave import REPAIR_LEXICON, TermResonator
from lvt.math_algos import (QueueController, echo_score, should_escalate,
                            stt_confidence, viterbi_segment)
from lvt.postedit import postedit


class TestViterbi(unittest.TestCase):
    def test_optimal_not_greedy(self):
        # Greedy longest-first would take [0:2] score 1.0; optimum is
        # [0:1]+[1:2] = 0.8+0.8=1.6. DP must find it.
        scores = {(0, 2): (1.0, "AB"), (0, 1): (0.8, "A"),
                  (1, 2): (0.8, "B")}
        out = viterbi_segment(["a", "b"],
                              lambda i, j: scores.get((i, j), (None, None)))
        self.assertEqual(out, ["A", "B"])

    def test_resonance_still_repairs(self):
        r = TermResonator(list(load_glossaries()) + REPAIR_LEXICON)
        self.assertIn("السيليكون",
                      r.resonate("أهم مثال هو السيلي كون الذي يستعمل"))
        self.assertIn("الخلية الشمسية",
                      r.resonate("في الخلية الشنسية يفصل الجهد"))
        self.assertIn("الضوء", r.resonate("عندما يسقط الدوء على المادة"))
        self.assertIn("فنحصل", r.resonate("نطعم السيليكون بالفسفور فنحسل"))

    def test_ordinary_text_untouched(self):
        r = TermResonator(list(load_glossaries()) + REPAIR_LEXICON)
        text = "مرحبا بكم في درس اليوم"
        self.assertEqual(r.resonate(text), text)


class TestBayes(unittest.TestCase):
    def test_confidence_ordering(self):
        good = stt_confidence(avg_logprob=-0.25, no_speech_prob=0.02,
                              compression_ratio=1.4)
        bad = stt_confidence(avg_logprob=-0.95, no_speech_prob=0.4,
                             compression_ratio=2.9, words_per_second=6)
        self.assertGreater(good, 0.75)
        self.assertLess(bad, 0.35)

    def test_escalation_rule(self):
        self.assertFalse(should_escalate(0.95))
        self.assertTrue(should_escalate(0.4))


class TestQueue(unittest.TestCase):
    def test_rho_and_actions(self):
        q = QueueController()
        t = 0.0
        for _ in range(30):            # arrival every 8s, service 3s
            t += 8.0
            q.observe(t, 3.0)
        self.assertAlmostEqual(q.rho, 0.375, delta=0.05)
        self.assertEqual(q.action(), "upgrade")
        q2 = QueueController()
        t = 0.0
        for _ in range(30):            # arrival every 4s, service 3.9s
            t += 4.0
            q2.observe(t, 3.9)
        self.assertGreater(q2.rho, 0.9)
        self.assertIn(q2.action(), ("shed_light", "shed_hard"))
        self.assertGreater(q2.mean_wait(), q.mean_wait())


class TestEchoEntropy(unittest.TestCase):
    def test_loop_scores_high(self):
        self.assertGreater(echo_score("سنة " * 40), 0.7)
        self.assertLess(
            echo_score("الخلية الشمسية تحول طاقة الفوتونات إلى كهرباء "
                       "عندما يسقط الضوء على سطح السيليكون"), 0.45)


class TestPostedit(unittest.TestCase):
    def test_agreement(self):
        self.assertEqual(
            postedit("photons is arrived and electrons is free"),
            "Photons are arrived and electrons are free.")
        self.assertIn("voltage is", postedit("this voltage are high"))


if __name__ == "__main__":
    unittest.main()
