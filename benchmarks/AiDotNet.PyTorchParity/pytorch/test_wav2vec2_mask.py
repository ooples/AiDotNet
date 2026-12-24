"""Time masking matches the Wav2Vec2 encoder when spans overlap."""
import unittest
from unittest.mock import patch

import torch
import benchmark


class Wav2Vec2MaskTests(unittest.TestCase):
    def test_overlap_thins_each_row_to_the_smallest_count(self):
        starts = [torch.tensor([0, 1]), torch.tensor([30, 60])]
        with patch.object(torch, "randperm", side_effect=starts):
            mask = benchmark.Wav2Vec2BaseCtc.time_mask(None, 2, 99, torch.device("cpu"))
        self.assertEqual(mask.sum(dim=1).tolist(), [11, 11])
        self.assertTrue(mask[0, :11].all())
        allowed = torch.zeros(99, dtype=torch.bool)
        allowed[30:40] = allowed[60:70] = True
        self.assertFalse(mask[1, ~allowed].any())


if __name__ == "__main__":
    unittest.main()
