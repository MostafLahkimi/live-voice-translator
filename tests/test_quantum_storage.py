"""QMS quantum-inspired storage tests (no models/network)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lvt.quantum_storage import (compress_matrix, entanglement_entropy,
                                 entropy_bits, pack_bits, requantise_rows,
                                 unpack_bits)


class TestQMS(unittest.TestCase):
    def test_low_entanglement_matrix_compresses(self):
        x = np.linspace(0, 3, 256, dtype=np.float32)
        W = (np.outer(np.sin(x), np.cos(x))
             + 0.5 * np.outer(np.cos(2 * x), np.sin(x)))
        r = compress_matrix(W, chi=8)
        self.assertLess(r["rel_err"], 0.05)
        self.assertLess(r["size_bytes"], W.size // 4)

    def test_random_matrix_is_maximally_entangled(self):
        rng = np.random.default_rng(1)
        W = rng.standard_normal((256, 256)).astype(np.float32)
        r = compress_matrix(W, chi=8)
        self.assertGreater(r["rel_err"], 0.8)
        self.assertGreater(max(r["entropies"]), 2.5)

    def test_entanglement_entropy_bounds(self):
        self.assertEqual(entanglement_entropy([1.0, 0.0]), 0.0)
        self.assertAlmostEqual(entanglement_entropy([1.0, 1.0]), 1.0)

    def test_pack_unpack_round_trip(self):
        rng = np.random.default_rng(0)
        for bits in (4, 5, 6):
            q = 2 ** (bits - 1) - 1
            codes = rng.integers(-q, q + 1, 100003)
            self.assertTrue((unpack_bits(pack_bits(codes, bits), bits,
                                         len(codes)) == codes).all())

    def test_requantise_and_entropy(self):
        rng = np.random.default_rng(2)
        W = (rng.standard_normal((64, 128)) * 20).astype(np.float32)
        codes, scales, rel = requantise_rows(W, 4)
        self.assertGreaterEqual(codes.min(), -7)
        self.assertLessEqual(codes.max(), 7)
        self.assertTrue(0.05 < rel < 0.25)
        self.assertLessEqual(entropy_bits(codes), 4.0)


if __name__ == "__main__":
    unittest.main()
