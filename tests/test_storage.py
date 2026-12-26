"""OCJS orbit-closed joint storage tests."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lvt import storage  # noqa: E402


def _tiny_model(tmp):
    model = {"version": 6, "spec": "TransformerSpec", "revision": 7,
             "variables": [
                 storage.Variable(storage.EMBEDDING, [4, 3], 1,
                                  bytes(range(12))),
                 storage.Variable(storage.EMBEDDING_SCALE, [4], 0,
                                  struct.pack("<4f", 1, 2, 3, 4)),
                 storage.Variable("decoder/num_heads", [], 2,
                                  struct.pack("<h", 16)),
             ],
             "aliases": [("decoder/projection/weight",
                          storage.EMBEDDING)]}
    path = tmp / "model.bin"
    storage.write_ct2(model, path)
    return path


class TestOCJS(unittest.TestCase):
    def test_orbit_script_closure(self):
        self.assertTrue(storage.in_orbit("▁الخلية"))
        self.assertTrue(storage.in_orbit("▁semiconductors"))
        self.assertTrue(storage.in_orbit("▁température"))
        self.assertTrue(storage.in_orbit("α"))
        self.assertFalse(storage.in_orbit("привет"))
        self.assertFalse(storage.in_orbit("你好"))

    def test_select_tokens_closures(self):
        vocab = ["<s>", "<pad>", "</s>", "<unk>", "▁the", "привет",
                 "▁الخلية", "▁rareword", "arb_Arab", "eng_Latn",
                 "fra_Latn", "<mask>", "x"]
        keep = storage.select_tokens(vocab, rank_horizon=5,
                                     corpus_tokens={"▁rareword"})
        kept = [vocab[i] for i in keep]
        self.assertNotIn("привет", kept)
        for t in ("<s>", "▁the", "▁الخلية", "▁rareword", "eng_Latn", "x"):
            self.assertIn(t, kept)

    def test_decompose_fallback(self):
        kept = {"▁Wel", "come", "▁the", "a", "b", "▁a"}
        self.assertEqual(storage.decompose("▁Welcome", kept),
                         ["▁Wel", "come"])
        self.assertEqual(storage.decompose("▁the", kept), ["▁the"])
        self.assertEqual(storage.decompose("ab", kept), ["a", "b"])
        self.assertEqual(storage.decompose("zz", kept), [])

    def test_ct2_roundtrip_and_exact_prune(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _tiny_model(Path(tmp))
            model = storage.read_ct2(path)
            self.assertEqual(model["spec"], "TransformerSpec")
            self.assertEqual(model["aliases"][0][0],
                             "decoder/projection/weight")
            storage.prune_embedding(model, [0, 2])
            emb = model["variables"][0]
            self.assertEqual(emb.dims, [2, 3])
            self.assertEqual(emb.data, bytes([0, 1, 2, 6, 7, 8]))
            scale = model["variables"][1]
            self.assertEqual(struct.unpack("<2f", scale.data), (1.0, 3.0))
            self.assertEqual(model["variables"][2].data,
                             struct.pack("<h", 16))
            out = Path(tmp) / "pruned.bin"
            storage.write_ct2(model, out)
            again = storage.read_ct2(out)
            self.assertEqual(again["variables"][0].data, emb.data)


if __name__ == "__main__":
    unittest.main()
