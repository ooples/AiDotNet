"""Vevo numerical stage verification, without waveform I/O or speed evidence."""

import unittest
from unittest.mock import patch

import torch

from vevo import VevoBench


class VevoStageTests(unittest.TestCase):
    def test_released_stage_dimensions(self):
        # Account for the complete graph without allocating a 743M-weight CPU copy in CI.
        def meta_weights(_seed, _name, shape):
            return torch.empty(shape, device="meta")

        with torch.device("meta"), patch("vevo.values", side_effect=meta_weights):
            stage = VevoBench(1234)
        self.assertEqual(743_303_040, sum(p.numel() for p in stage.parameters()))
        self.assertEqual(12, stage.network.config.num_hidden_layers)
        self.assertEqual(16, stage.network.config.num_key_value_heads)
        self.assertEqual(1920, stage.network.config.hidden_size)
        self.assertEqual(7680, stage.network.config.intermediate_size)

    def test_teacher_forcing_matches_production_stage_on_paper_fixture_dimensions(self):
        model = VevoBench(1234, phones=20, codes=16, hidden=16, intermediate=32, layers=2, heads=2)
        self.assertEqual(6992, sum(p.numel() for p in model.parameters()))
        x, target = model.make_batch(1, "cpu")
        sequence = model._sequence(x[:, :16], target)
        self.assertEqual([37, 27, 20], sequence[0, :3].tolist())
        self.assertEqual([38, 39], sequence[0, 17:19].tolist())
        self.assertEqual(40, sequence[0, -1].item())
        self.assertTrue(torch.equal(sequence[:, 19:-1], target))
        with self.assertRaises(ValueError):
            model.make_batch(2, "cpu")

        # Captured from VevoBench with VevoPaperTests' widths and seed 1234.
        optimizer = model.make_optimizer()
        for expected in (4.037568569, 4.037432671, 4.037298679):
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(x, target)
            torch.testing.assert_close(loss, torch.tensor(expected), atol=1e-6, rtol=0)
            loss.backward()
            self.assertGreater(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item(), 1.0)
            optimizer.step()
        with torch.no_grad():
            actual = model.eval()(x)
        self.assertEqual((1, 36, 56), tuple(actual.shape))
        torch.testing.assert_close(actual.flatten()[:4],
                                   torch.tensor([-0.086879246, 0.035724215, -0.026035255, 0.06309004]),
                                   rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
