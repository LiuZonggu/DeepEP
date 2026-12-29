"""Without an NPU: python3.11 -m unittest test_routes (from this directory)."""
import unittest

import numpy as np

from routes import TARGET, generate, measure, physical_ids


class EP64Routes(unittest.TestCase):
    def test_acceptance_matrix(self):
        for bs in TARGET:
            for load in ("balanced", "p99"):
                with self.subTest(bs=bs, load=load):
                    ids = generate(64, bs, load)
                    self.assertEqual(ids.shape, (64, bs, 8))
                    self.assertTrue(np.all((0 <= ids) & (ids < 640)))
                    stats = measure(ids)  # Also rejects duplicate and out-of-range TopK IDs.
                    self.assertEqual(np.shape(stats["expert_received_rows"]), (64, 11))
                    self.assertEqual(stats["raw_rows"], 64 * bs * 8)
                    counts=np.asarray(stats["expert_received_rows"])
                    self.assertEqual(counts.sum(), 64*bs*8)
                    self.assertGreater(stats["replica_rows"],0)
                    phys=physical_ids(ids)
                    owner,slot=np.divmod(phys,11)
                    logical=np.where(slot==10,(owner^1)*10,owner*10+slot)
                    np.testing.assert_array_equal(logical,ids)
                    if load == "balanced":
                        self.assertEqual(stats["rank_received_rows"], [bs * 8] * 64)
                        self.assertLessEqual(np.ptp(np.bincount(ids.ravel(),minlength=640)), 1)
                    else:
                        self.assertEqual(stats["outside_bounds"], [])


    def test_one_hit_moves_without_changing_its_topk_position(self):
        row=np.array([13,10,1,3,5,7,9,11],dtype=np.int32)
        ids=np.tile(row,(64,1,1))
        physical=physical_ids(ids)
        self.assertEqual(physical[0,0,1],10)    # rank 0 uses its replica of logical 10
        self.assertEqual(physical[1,0,1],11)    # rank 1 uses the original
        primary=ids//10*11+ids%10
        different=physical!=primary
        self.assertEqual(different.sum(),1)
        self.assertEqual(np.count_nonzero(physical==11),np.count_nonzero(primary==11)-1)
        self.assertEqual(np.count_nonzero(physical==10),np.count_nonzero(primary==10)+1)
