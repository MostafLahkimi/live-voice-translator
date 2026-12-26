"""TK-JBM joint bilingual memory tests (no models/network)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lvt.bilingual_memory import (JointBilingualMemory, align_tail,
                                  commit_horizon, common_prefix_words,
                                  joint_embedding)
from lvt.config import Config
from lvt.engines import DemoMT, MockSTT, ToneTTS
from lvt.pipeline import Pipeline


class TestJointMemory(unittest.TestCase):
    def test_both_languages_one_record_interned_payload(self):
        m = JointBilingualMemory()
        m.put("الخلية الشمسية", "solar cell", b"\x01\x00" * 100, 16000)
        # STT spelling variant -> same skeleton, same interned payload
        m.put("الخليه الشمسيه", "solar cell", b"\x01\x00" * 100, 16000)
        hit = m.get("الخلية الشمسية")
        self.assertEqual(hit["target"], "solar cell")
        self.assertEqual(len(hit["pcm"]), 200)
        self.assertEqual(m.stats()["payloads_interned"], 1)

    def test_twin_key_reverse_lookup(self):
        m = JointBilingualMemory()
        m.put("أشباه الموصلات", "semiconductors")
        self.assertEqual(m.get_by_target("semiconductors")["arabic"],
                         "أشباه الموصلات")

    def test_serialize_front_coded_roundtrip(self):
        m = JointBilingualMemory()
        words = "ضوء حرارة جهد تيار مقاومة مكثف ملف محول صمام ترانزستور".split()
        for i in range(50):
            m.put(f"الخلية الشمسية تحول {words[i % 10]} {words[i // 10]}",
                  f"solar cell converts {i}", b"\x02\x00" * 50, 16000)
        blob = m.serialize()
        m2 = JointBilingualMemory.deserialize(blob)
        self.assertEqual(m2.stats()["entries"], 50)
        self.assertIn("solar cell", m2.get(
            "الخلية الشمسية تحول محول ضوء")["target"])
        self.assertLess(m.stats()["compression_ratio"], 1.0)

    def test_byte_budget_eviction_keeps_pinned(self):
        m = JointBilingualMemory(max_bytes=4000)
        m.put("مصطلح ثابت", "pinned term", pinned=True)
        for i in range(30):
            m.put(f"جملة جلسة طويلة جدا رقم {i} عن الفيزياء",
                  f"long session sentence {i}", b"\x03\x00" * 500, 16000)
        self.assertIsNotNone(m.get("مصطلح ثابت"))
        self.assertGreater(m.evictions, 0)

    def test_glossary_preload_both_languages(self):
        m = JointBilingualMemory()
        n = m.preload_glossary("en")
        self.assertGreater(n, 500)
        self.assertLess(m.stats()["serialized_bytes"], 512 * 1024)

    def test_embedding_joint_and_deterministic(self):
        a = joint_embedding("الخلية الشمسية", "solar cell")
        self.assertEqual(a, joint_embedding("الخلية الشمسية", "solar cell"))
        self.assertEqual(len(a), 64)

    def test_commit_horizon_drops_unstable_tail(self):
        self.assertEqual(
            commit_horizon("في الخلية الشمسية يفصل هذا الجهد الإلكترو"),
            "في الخلية الشمسية يفصل هذا")
        self.assertEqual(commit_horizon("مرحبا بكم"), "")

    def test_align_tail_no_wholesale_repetition(self):
        tail, ratio = align_tail(
            "نطعم السيليكون بالفسفور فنحصل على",
            "نطعم السيلي كون بالفسفور فنحسل على شبه موصل من النوع إن")
        self.assertNotIn("الفسفور", tail)
        self.assertIn("شبه موصل", tail)
        self.assertGreater(ratio, 0.4)

    def test_common_prefix(self):
        self.assertEqual(common_prefix_words("أ ب ج د", "أ ب س د"), "أ ب")


class TestPipelineCommit(unittest.TestCase):
    def test_head_emitted_before_final_stt_tail_only(self):
        chunks = []
        pipe = Pipeline(Config(), MockSTT(), DemoMT(), ToneTTS(),
                        output=lambda pcm, rate: chunks.append(pcm))
        committed = pipe.commit_partial(
            "مرحبًا، اسمي مصطفى وأنا أدرس الإلكترونيات اليوم")
        self.assertIsNotNone(committed)
        result = pipe.process_pcm(b"\x00\x00" * 16000)
        # head audio emitted first, first-audio ~0 after sentence end
        self.assertLess(result.first_audio_s, 0.5)
        self.assertIn("head_arabic", result.stages)
        self.assertTrue(chunks)

    def test_joint_hit_skips_mt_tts(self):
        pipe = Pipeline(Config(), MockSTT(), DemoMT(), ToneTTS(),
                        output="none")
        r1 = pipe.process_text("مرحبًا، اسمي مصطفى وأنا أدرس الإلكترونيات")
        r2 = pipe.process_text("مرحبًا، اسمي مصطفى وأنا أدرس الإلكترونيات")
        self.assertTrue(r2.stages.get("joint_hit"))
        self.assertEqual(r1.english, r2.english)


if __name__ == "__main__":
    unittest.main()
