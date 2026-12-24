"""Single-image parity checks on CPU. The stored numbers are not timing evidence."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from medical_sam2 import CLICKS, MedicalSam2Bench  # noqa: E402


class MedicalSam2WorkloadTests(unittest.TestCase):
    def test_annotations_and_batch_contract(self):
        image, labels = MedicalSam2Bench.make_batch(1, "cpu")
        self.assertEqual((1, 3, 256, 256), tuple(image.shape))
        self.assertEqual((1, 256, 256), tuple(labels.shape))
        self.assertEqual(8, len(CLICKS))
        for x, y, label in CLICKS:
            self.assertEqual(label, labels[0, y, x].item())
        with self.assertRaisesRegex(ValueError, "single image"):
            MedicalSam2Bench.make_batch(2, "cpu")

    def test_full_small_model_matches_the_production_objective_and_logits(self):
        # MedicalSam2Bench at the matrix's seed. Float32 reduction order and
        # thresholding individual pixels for the IoU target affect the last digits.
        model = MedicalSam2Bench(1234)
        self.assertEqual(46_043_586, sum(p.numel() for p in model.parameters() if p.requires_grad))
        image, target = model.make_batch(1, "cpu")

        previous = None

        def check_memory():
            nonlocal previous
            self.assertEqual(2, len(model.last_memory))
            for tensor in model.last_memory:
                self.assertFalse(tensor.requires_grad)
                self.assertIsNone(tensor.grad_fn)
                self.assertGreater(tensor.numel(), 0)
            if previous is not None:
                for old, current in zip(previous, model.last_memory):
                    self.assertIsNot(old, current)
            previous = model.last_memory

        def check_prediction(expected):
            model.eval()
            with torch.no_grad():
                logits = model(image)
            check_memory()
            self.assertEqual((1, 1, 256, 256), tuple(logits.shape))
            self.assertTrue(torch.isfinite(logits).all())
            actual = torch.stack((logits.mean(), logits.max(), logits.min(), *logits.flatten()[:5]))
            torch.testing.assert_close(actual, torch.tensor(expected), rtol=0, atol=3e-6)

        check_prediction([-0.00030906938, 0.005746094, -0.006572793, -0.0022301008, -0.0022301008,
                          -0.0015180275, -0.00009388078, 0.0013302658])
        model.train()
        optimizer = model.make_optimizer()
        for expected in (26.12597847, 26.06581497, 25.95411301):
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(image, target)
            check_memory()
            torch.testing.assert_close(loss, torch.tensor(expected), rtol=1e-4, atol=1e-5)
            loss.backward()
            optimizer.step()
        check_prediction([-0.00027148053, 0.0062401597, -0.0067366245, -0.0017445819, -0.0017445819,
                          -0.0010554749, 0.0003227392, 0.0017009531])


if __name__ == "__main__":
    unittest.main()
