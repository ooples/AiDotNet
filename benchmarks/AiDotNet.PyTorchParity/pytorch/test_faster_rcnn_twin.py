"""The Faster R-CNN parity twin uses the shipped detector's two-class RPN head."""

import unittest

import torch
from torch.nn import functional as F

import benchmark


class FasterRcnnTwinTests(unittest.TestCase):
    def test_detector_trainable_count_matches_aidotnet(self):
        detector = benchmark.FasterRcnnR50Fpn()
        head = detector.model.rpn.head.cls_logits
        self.assertEqual(tuple(head.weight.shape), (6, 256, 1, 1))
        self.assertEqual(sum(p.numel() for p in detector.parameters() if p.requires_grad), 41_809_177)

    def test_objectness_probabilities_loss_and_gradients_match_two_class_softmax(self):
        torch.manual_seed(7)
        head = benchmark.RpnObjectnessLogOdds(in_channels=4, anchors=3).double()
        features = torch.randn(2, 4, 3, 5, dtype=torch.float64, requires_grad=True)
        labels = torch.randint(0, 2, (2, 3, 3, 5))
        pairs = F.conv2d(features, head.weight, head.bias).unflatten(1, (3, 2)).transpose(1, 2)
        log_odds = head(features)
        torch.testing.assert_close(log_odds.sigmoid(), pairs.softmax(1)[:, 1])

        expected = F.cross_entropy(pairs, labels)
        actual = F.binary_cross_entropy_with_logits(log_odds, labels.double())
        torch.testing.assert_close(actual, expected)
        inputs = (features, head.weight, head.bias)
        for result, reference in zip(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs)):
            torch.testing.assert_close(result, reference)


if __name__ == "__main__":
    unittest.main()
