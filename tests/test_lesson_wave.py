"""EFTR (echo-folding & term resonance) tests — lesson failures 2026-12-25.
Run: PYTHONPATH=src python3 -m unittest discover tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lvt.glossary import load_glossaries
from lvt.lesson_wave import TermResonator, echo_fold, skeleton


class TestLessonWave(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = TermResonator(list(load_glossaries()))

    def test_skeleton_unifies_variants(self):
        self.assertEqual(skeleton("الخلية الشمسية"), skeleton("الخليه الشمسيه"))

    def test_resonance_split_word(self):
        self.assertIn("السيليكون",
                      self.r.resonate("أهم مثال هو السيلي كون الذي يستعمل"))

    def test_resonance_mangled_terms(self):
        self.assertIn("الخلية الشمسية",
                      self.r.resonate("في الخلية الشنسية يفصل الجهد"))
        self.assertIn("أشباه الموصلات",
                      self.r.resonate("عن أشباه الموصلاة والخلاية الشنسية"))

    def test_resonance_leaves_ordinary_words(self):
        text = "مرحبا بكم في درس اليوم"
        self.assertEqual(self.r.resonate(text), text)

    def test_echo_fold_loop(self):
        self.assertEqual(echo_fold("سنة " * 140, duration_s=0.4), "")
        self.assertEqual(echo_fold("لن يكون " * 60, duration_s=1.0), "")

    def test_echo_fold_keeps_real_sentence(self):
        text = "الخلية الشمسية تحول طاقة الفوتونات إلى كهرباء"
        self.assertEqual(echo_fold(text, duration_s=5.0), text)

    def test_echo_fold_duration_budget(self):
        text = " ".join(f"كلمة{i}" for i in range(60))
        self.assertLessEqual(len(echo_fold(text, duration_s=3.0).split()), 18)


if __name__ == "__main__":
    unittest.main()
