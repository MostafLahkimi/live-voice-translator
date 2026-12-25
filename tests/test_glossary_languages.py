"""Glossary, French pivot wiring, incoming, voice-clone guard tests.
No models/network: fake MT engines."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lvt.config import Config, WIRED_LANGUAGES
from lvt.engines import PivotMT
from lvt.glossary import GlossaryTranslator, load_glossaries
from lvt.voice_clone import VoiceCloneTTS
from lvt.engines import EngineUnavailable


class EchoMT:
    def translate(self, text):
        return text


class TestGlossary(unittest.TestCase):
    def test_glossaries_loaded(self):
        terms = load_glossaries()
        self.assertGreater(len(terms), 500)
        self.assertEqual(terms["الإلكترونيات"]["en"], "electronics")
        self.assertEqual(terms["الإلكترونيات"]["fr"], "électronique")

    def test_term_masked_and_restored_en_fr(self):
        for lang, expected in (("en", "electronics"), ("fr", "électronique")):
            gt = GlossaryTranslator(EchoMT(), lang)
            out = gt.translate("أدرس الإلكترونيات اليوم")
            self.assertIn(expected, out)
            self.assertNotIn("Qterm", out)

    def test_numbers_preserved(self):
        gt = GlossaryTranslator(EchoMT(), "en")
        out = gt.translate("السرعة 300000 كيلومتر")
        self.assertIn("300000", out)


class TestLanguages(unittest.TestCase):
    def test_wired_en_fr(self):
        self.assertEqual(WIRED_LANGUAGES, ("en", "fr"))
        self.assertEqual(Config(target_lang="fr").voice_name(),
                         "fr_FR-siwis-medium")

    def test_pivot_chain(self):
        mt = PivotMT([EchoMT(), EchoMT()])
        self.assertEqual(mt.translate("bonjour"), "bonjour")

    def test_incoming_config(self):
        cfg = Config(incoming_mode="text", incoming_lang="fr")
        self.assertEqual(cfg.incoming_mode, "text")

    def test_voice_clone_fails_loudly_without_sample(self):
        with self.assertRaises(EngineUnavailable):
            VoiceCloneTTS(Path("/nonexistent"), "en",
                          sample=Path("/nonexistent/sample.wav"))


if __name__ == "__main__":
    unittest.main()
