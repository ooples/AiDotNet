"""CPU-only parity checks. No performance receipts are produced by this test."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark  # noqa: E402
from deep_coral import DeepCoral, DotNetRandom, FEATURES, domain  # noqa: E402


class DeepCoralWorkloadTests(unittest.TestCase):
    def test_default_workload_matches_classifier_objective_after_one_and_sixty_updates(self):
        # Reference from DeepCoralClassifier<float>.TrainWithTargetDomain, seed 1234, on both full domains.
        model = DeepCoral(1234)
        self.assertEqual(132127, sum(p.numel() for p in model.parameters()))
        model.prepare_domains(32, torch.device("cpu"))
        model.prepare_optimizer(fused=False)
        self.assertEqual((32, 4096), tuple(model.source.shape))
        self.assertFalse(torch.equal(model.source, model.target))
        self.assertEqual([0.0005, 0], [g["weight_decay"] for g in model.optimizer.param_groups])
        self.assertAlmostEqual(3.77240586, float(model.fitted_loss()), places=5)
        for step in range(60):
            model.train_step(model.source, model.labels)
            if step == 0:
                self.assertAlmostEqual(3.21036389, float(model.fitted_loss()), places=5)
        self.assertAlmostEqual(0.01182121, float(model.fitted_loss()), places=5)
        probabilities = model(domain(8))
        self.assertEqual((8, 31), tuple(probabilities.shape))
        torch.testing.assert_close(probabilities.sum(1), torch.ones(8))
        torch.testing.assert_close(probabilities[0, :4], torch.tensor([0.99710804, 4.6982705e-06, 0.0001883434, 2.0926227e-05]), rtol=1e-4, atol=1e-6)

    def test_seeded_stream_matches_system_random_through_both_glorot_matrices(self):
        # System.Random(seed).Next() in .NET 10, at initialization and just before the first shuffle.
        for seed, initial, shuffle in (
            (1234, [857019877, 1923929452, 685483091, 2033103372], [2028320593, 1155920025]),
            (2147483647, [1559595546, 1755192844, 1649316172, 1198642031], [150430048, 21455765]),
        ):
            with self.subTest(seed=seed):
                rng = DotNetRandom(seed)
                self.assertEqual(initial, [rng.next() for _ in initial])
                model = DeepCoral(seed)
                self.assertEqual(shuffle, [model.rng.next() for _ in shuffle])

    def test_loading_time_includes_one_synchronized_domain_preparation_per_fit(self):
        model = DeepCoral(1234)
        device = torch.device("cpu")
        events = []

        def sync(actual):
            self.assertEqual(device, actual)
            events.append("sync")

        def tick():
            events.append("clock")
            return len(events) * 0.25

        def prepare(rows, actual):
            events.append("domains")
            DeepCoral.prepare_domains(model, rows, actual)

        with patch.object(model, "prepare_domains", side_effect=prepare) as domains, \
                patch.object(benchmark, "synchronize", side_effect=sync), patch.object(benchmark, "time") as clock:
            clock.perf_counter.side_effect = tick
            report = benchmark.benchmark_training(model, (FEATURES,), device, epochs=1, batches=3,
                                                  batch_size=32, model_name="deep-coral")

        domains.assert_called_once_with(32, device)
        self.assertEqual(["sync", "clock", "domains", "sync", "clock"], events[:5])
        self.assertEqual(0.75, report.data_loading_seconds_avg)
        self.assertEqual(3, report.steps_per_epoch)

    def test_requires_all_classes(self):
        with self.assertRaisesRegex(ValueError, "31 classes"):
            DeepCoral(1234).prepare_domains(30, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
