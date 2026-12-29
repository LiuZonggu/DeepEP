"""Without an NPU: python3.11 -m unittest test_routes (from this directory)."""
import unittest

import numpy as np

from routes import TARGET, generate, measure


class EP64Routes(unittest.TestCase):
    def test_acceptance_matrix(self):
        for bs in TARGET:
            for load in ("balanced", "p99"):
                with self.subTest(bs=bs, load=load):
                    ids = generate(64, bs, load)
                    self.assertEqual(ids.shape, (64, bs, 8))
                    self.assertTrue(np.all((0 <= ids) & (ids < 640)))
                    stats = measure(ids)  # Also rejects duplicate and out-of-range TopK IDs.
                    self.assertEqual(np.shape(stats["expert_received_rows"]), (64, 10))
                    self.assertEqual(stats["raw_rows"], 64 * bs * 8)
                    if load == "balanced":
                        self.assertEqual(stats["rank_received_rows"], [bs * 8] * 64)
                        self.assertLessEqual(np.ptp(stats["expert_received_rows"]), 1)
                    else:
                        self.assertEqual(stats["outside_bounds"], [])
