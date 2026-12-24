"""CPU-only parity checks. No performance receipts are produced by this test."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deep_coral import DeepCoral, domain  # noqa: E402


class DeepCoralWorkloadTests(unittest.TestCase):
    def test_default_workload_matches_classifier_objective_after_one_and_sixty_updates(self):
        # Reference from DeepCoralClassifier<float>.TrainWithTargetDomain, seed 1234, on both full domains.
        model = DeepCoral(1234)
        self.assertEqual(132127, sum(p.numel() for p in model.parameters()))
        model.prepare_fit(32, torch.device("cpu"), fused=False)
        self.assertEqual((32, 4096), tuple(model.source.shape))
        self.assertFalse(torch.equal(model.source, model.target))
        self.assertEqual([0.0005, 0], [g["weight_decay"] for g in model.optimizer.param_groups])
        self.assertAlmostEqual(3.43580614, float(model.fitted_loss()), places=5)
        for step in range(60):
            model.train_step(model.source, model.labels)
            if step == 0:
                self.assertAlmostEqual(3.422891325, float(model.fitted_loss()), places=5)
        self.assertAlmostEqual(0.52131977, float(model.fitted_loss()), places=5)
        probabilities = model(domain(8))
        self.assertEqual((8, 31), tuple(probabilities.shape))
        torch.testing.assert_close(probabilities.sum(1), torch.ones(8))
        torch.testing.assert_close(probabilities[0, :4], torch.tensor([0.79481345, 0.0015904129, 0.013722291, 0.003989973]), rtol=1e-4, atol=1e-6)

    def test_requires_all_classes(self):
        with self.assertRaisesRegex(ValueError, "31 classes"):
            DeepCoral(1234).prepare_fit(30, torch.device("cpu"), fused=False)


if __name__ == "__main__":
    unittest.main()
