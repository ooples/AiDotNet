"""The patchtst, tsmixer, wavenet, deepstate and tft twins: their sizes, that they train, and the parts that are written
differently in training and inference.

Run with: python -m unittest discover -s benchmarks/AiDotNet.PyTorchParity/pytorch -p test_forecaster_twins.py
"""

import unittest

import torch
from torch.nn import functional as F

import benchmark
import export_forecaster_reference as exporter

# Counted from the layers AiDotNet's Finance forecasters create at the rows' settings.
PARAMETERS = {"patchtst": 438_040, "tsmixer": 87_796, "wavenet": 35_216, "deepstate": 23_067, "tft": 1_296_061}


class ForecasterTwinTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_parameter_counts(self):
        for name, expected in PARAMETERS.items():
            with self.subTest(name):
                model, _ = benchmark.make_model(name)
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), expected)

    def test_forecast_shape_and_every_parameter_gets_a_gradient(self):
        for name in PARAMETERS:
            with self.subTest(name):
                model, _ = benchmark.make_model(name)
                x, y = model.make_batch(2, torch.device("cpu"))
                loss = model(x, y) if getattr(model, "loss_from_forward", False) else F.mse_loss(model(x), y)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                for parameter_name, parameter in model.named_parameters():
                    if parameter.requires_grad:
                        self.assertIsNotNone(parameter.grad, parameter_name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), parameter_name)
                with torch.inference_mode():
                    forecast = model.eval()(x)
                self.assertEqual(tuple(forecast.shape), (2, benchmark.TS_HORIZON, benchmark.TS_CHANNELS))
                self.assertTrue(torch.isfinite(forecast).all())

    def test_wavenet_one_step_at_a_time_matches_the_whole_window(self):
        model = benchmark.WaveNetForecaster().double().eval()
        values = torch.rand(3, 1, 50, dtype=torch.float64) * 2 - 1
        with torch.no_grad():
            whole, _ = model._logits(values, None, last_only=False)
            logits, history = model._logits(values[:, :, :30], None, last_only=True)
            for step in range(30, 50):
                torch.testing.assert_close(logits[:, :, 0], whole[:, :, step - 1])
                logits, history = model._logits(values[:, :, step: step + 1], history, last_only=True)

    def test_deepstate_step_by_step_lstm_matches_the_fused_one(self):
        model = benchmark.DeepStateForecaster(zoneout=0.0).double()
        x = torch.randn(3, 11, 3, dtype=torch.float64)
        torch.testing.assert_close(model._zoneout(model.cells[0], x), model._fused(model.rnn[0], x))

    def test_deepstate_likelihood_matches_the_joint_gaussian(self):
        model = benchmark.DeepStateForecaster(zoneout=0.0).double()
        z = torch.randn(2, 30, dtype=torch.float64)
        with torch.no_grad():
            innovation, noise, residual, mean, variance = parameters = model._parameters_of(2)
            nll, _ = model._filter(z, parameters)
            emission = model.emission[:30]
            for row in range(2):
                # The state is constant but for its innovations, so observation s reads innovation t < s through a_s . a_t.
                covariance = emission @ torch.diag(variance[row]) @ emission.T + torch.diag(noise[row, :30, 0] ** 2)
                overlap = emission @ emission.T
                for t in range(30):
                    effect = torch.where(torch.arange(30) > t, overlap[:, t] * innovation[row, t, 0], 0.0)
                    covariance += torch.outer(effect, effect)
                expected = torch.distributions.MultivariateNormal(
                    emission @ mean[row] + residual[row, :30, 0], covariance).log_prob(z[row])
                torch.testing.assert_close(nll[row, 0], -expected)

    def test_committed_reference_is_what_the_twins_compute(self):
        """ForecasterPyTorchParityTests.cs compares AiDotNet with this file: re-export it after changing a twin."""
        lines = exporter.OUTPUT.read_text(encoding="utf-8").splitlines()
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        for name in exporter.MODELS:
            with self.subTest(name):
                first = lines.index(f"model {name}") + 1
                stored = {}
                for line in lines[first:]:
                    key, *values = line.split(" ")
                    if key == "model":
                        break
                    stored.setdefault(key, []).append([float(v) for v in values])
                for key, rows in exporter.reference(name).items():
                    actual = [list(row) if isinstance(row, tuple) else [row] for row in rows]
                    torch.testing.assert_close(torch.tensor(actual), torch.tensor(stored[key]), rtol=1e-6, atol=1e-8, msg=key)


if __name__ == "__main__":
    unittest.main()
