"""CPU-only numerical checks for the token stage, independent of any full-model run."""

import unittest
from unittest.mock import patch

import torch

from pheme import PhemeBench


class PhemeStageTests(unittest.TestCase):
    @staticmethod
    def stage():
        return PhemeBench(123, _test_dimensions=(32, 64, 8, 4, 2, 2))

    def test_production_stage_dimensions(self):
        # Check the full tied T5 configuration without allocating its weights.
        def meta_weights(_seed, _name, shape):
            return torch.empty(shape, device="meta")

        with torch.device("meta"), patch("pheme.values", side_effect=meta_weights):
            stage = PhemeBench(1234)
        config = stage.model.config
        self.assertEqual((512, 2048, 64, 8, 6, 6),
                         (config.d_model, config.d_ff, config.d_kv, config.num_heads,
                          config.num_layers, config.num_decoder_layers))
        self.assertEqual(0.0, config.dropout_rate)
        self.assertIs(stage.model.shared.weight, stage.model.lm_head.weight)
        self.assertEqual(44_630_016, sum(p.numel() for p in stage.parameters()))

    def test_inputs_match_the_teacher_forced_targets(self):
        stage = self.stage()
        x, y = stage.make_batch(1, "cpu")
        self.assertEqual(tuple(x.shape), (1, 32))
        self.assertEqual(tuple(y.shape), (1, 16))
        self.assertEqual(x[0, :2].tolist(), [1, 3])
        self.assertEqual(x[0, 15:17].tolist(), [2, 0])
        self.assertEqual(y[0, :2].tolist(), [1, 3])
        self.assertEqual(y[0, -1].item(), 2)
        self.assertTrue(torch.equal(x[:, 17:], y[:, :-1]))
        self.assertTrue(torch.all((y[:, 2:-1] >= 11) & (y[:, 2:-1] <= 1034)))
        self.assertTrue(torch.equal(x, self.stage().make_batch(1, "cpu")[0]))
        with self.assertRaises(ValueError):
            stage.make_batch(2, "cpu")

    def test_production_stage_cpu_replay(self):
        stage = self.stage()
        self.assertEqual(sum(p.numel() for p in stage.parameters()), 77408)
        self.assertIs(stage.model.shared.weight, stage.model.lm_head.weight)
        first = stage.make_batch(1, "cpu")
        second = stage.make_batch(1, "cpu")
        self.assertFalse(torch.equal(first[0], second[0]))
        optimizer = stage.make_optimizer()

        # Captured from PhemeBench with the same small dimensions. Replaying the first batch after
        # both updates detects missing gradients, a reset optimizer or an unchanged tied embedding.
        reference = [
            (7.0262212753, [0.066457905, -0.022825439, 0.015257484, -0.012278893]),
            (7.0259833336, [0.066236590, -0.021939721, 0.018364571, 0.022446506]),
            (7.0261960030, [0.066460800, -0.022787983, 0.015277273, -0.012284478]),
        ]
        for (x, y), (expected_loss, expected_logits) in zip([first, second, first], reference):
            with torch.no_grad():
                logits = stage(x)
            self.assertEqual(tuple(logits.shape), (1, 16, 1119))
            torch.testing.assert_close(logits.flatten()[[0, 1, 2, -1]], torch.tensor(expected_logits),
                                       atol=2e-6, rtol=1e-5)
            optimizer.zero_grad(set_to_none=True)
            loss = stage.training_loss(x, y)
            self.assertAlmostEqual(loss.item(), expected_loss, delta=3e-6)
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in stage.parameters()))
            torch.nn.utils.clip_grad_norm_(stage.parameters(), 1.0)
            optimizer.step()


if __name__ == "__main__":
    unittest.main()
