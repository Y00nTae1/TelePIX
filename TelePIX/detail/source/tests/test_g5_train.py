"""TEST_ONLY schedule and state integrity checks."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "ML environment required")
class Schedule(unittest.TestCase):
    def test_permutation(self):
        import torch
        from sim.g5_train import PER, permutation, TOTAL, BATCH, N
        self.assertEqual((PER, TOTAL), (4689, 9378))
        for epoch in (1, 2):
            p = permutation(epoch)
            self.assertTrue(torch.equal(p.sort().values, torch.arange(75015)))
            self.assertTrue(torch.equal(p, permutation(epoch)))
            self.assertEqual(len(p[(PER-1)*BATCH:]), 7)
        self.assertFalse(torch.equal(permutation(1), permutation(2)))
        self.assertEqual(N["val"] % BATCH, 14)

    def test_proof(self):
        import torch
        from sim.g5_train import checksum
        x = {"m": torch.arange(5)}
        self.assertEqual(checksum(x), checksum({"m": x["m"].clone()}))
        self.assertNotEqual(checksum(x), checksum({"m": x["m"] + 1}))

