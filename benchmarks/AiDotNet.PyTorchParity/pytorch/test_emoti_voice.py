"""Full-size CPU style stage cross-check against seeded AiDotNet results.

The expected values come from EmotiVoiceBench(31) on CPU: load one batch,
save it, generate a second one, restore the first, then run inference and two
Backward/Step calls on that same batch. These checks do not measure speed.
"""
import unittest

import torch

from emoti_voice import EmotiVoiceBench


class EmotiVoiceBenchTests(unittest.TestCase):
    def test_replayed_cpu_batch_matches_aidotnet(self):
        # Keep this full-width validation independent of the host thread count.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = EmotiVoiceBench(31)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 96_563_728)
        with self.assertRaises(ValueError):
            model.make_batch(2, "cpu")
        x, y = model.make_batch(1, "cpu")
        another, _ = model.make_batch(1, "cpu")
        self.assertFalse(torch.equal(x, another))
        self.assertEqual(tuple(x.shape), (1, 64))
        self.assertEqual(x[0, :6].tolist(), [101, 1797, 6401, 12491, 4619, 12850])
        self.assertEqual(x[0, -1].item(), 102)
        self.assertEqual(y.tolist(), [[0, 0, 1, 2]])
        with torch.no_grad():
            pooled = model.eval()(x)
        self.assertEqual(tuple(pooled.shape), (1, 768))
        expected = torch.tensor([0.49250183, -0.66031796, -0.3356138, 0.6920506,
                                 0.039198942, -0.5640947, 0.108321995, -0.3448904])
        torch.testing.assert_close(torch.cat((pooled[0, :4], pooled[0, -4:])), expected, rtol=1e-4, atol=3e-5)
        self.assertAlmostEqual(pooled.double().square().sum().item(), 133.26484013, delta=0.003)
        model.train()
        optimizer = model.make_optimizer()
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(x, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        expected_losses = torch.tensor([4.71570873, 2.76871204])
        torch.testing.assert_close(torch.stack(losses), expected_losses, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
