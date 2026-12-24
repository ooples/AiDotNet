"""Full-size CPU duration stage cross-check against seeded AiDotNet results.

The expected values come from MaskGctBench(31) on CPU: load one batch,
save it, generate a second one, restore the first, then run inference and two
Backward/Step calls on that same batch. These checks do not measure speed.
"""
import unittest

import torch

from mask_gct import MaskGctBench


class MaskGctBenchTests(unittest.TestCase):
    def test_replayed_cpu_batch_matches_aidotnet(self):
        # Keep this full-width validation independent of the host thread count.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = MaskGctBench(31)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 138_244_609)
        with self.assertRaises(ValueError):
            model.make_batch(2, "cpu")
        x, y = model.make_batch(1, "cpu")
        another, _ = model.make_batch(1, "cpu")
        self.assertFalse(torch.equal(x, another))
        self.assertEqual(tuple(x.shape), (1, 64, 3))
        self.assertEqual(tuple(y.shape), (1, 64))
        self.assertEqual(x[0, :3, 0].tolist(), [198, 962, 632])
        self.assertEqual(y[0, :6].tolist(), [4, 6, 4, 13, 4, 1])
        self.assertTrue(torch.equal(x[0, :16, 1], y[0, :16]))
        self.assertEqual(x[0, 16:, 1].count_nonzero().item(), 0)
        with torch.no_grad():
            durations = model.eval()(x)
        self.assertEqual(tuple(durations.shape), (48,))
        self.assertTrue(torch.all(durations >= 0))
        expected = torch.tensor([1.1856399522, 0.0, 0.0, 0.7809214474,
                                 2.4997978426, 0.8235711110, 1.7521288838, 0.0], dtype=torch.float64)
        torch.testing.assert_close(torch.cat((durations[:4], durations[-4:])), expected, rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(durations.sum().item(), 51.72874586, delta=1e-4)
        model.train()
        optimizer = model.make_optimizer()
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(x, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        expected_losses = torch.tensor([5.09295273, 2.63507652])
        torch.testing.assert_close(torch.stack(losses), expected_losses, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
