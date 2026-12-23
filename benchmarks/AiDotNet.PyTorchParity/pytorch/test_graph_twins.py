"""The graph rows' twins must have the authors' sizes and must compute what PyTorch Geometric's layers compute.

Run with: python -m unittest discover -s benchmarks/AiDotNet.PyTorchParity/pytorch -p test_graph_twins.py
"""
import unittest

import torch
from torch_geometric.nn import GATConv

import graph_models


class GraphTwinTests(unittest.TestCase):
    def test_parameter_counts(self):
        expected = {
            "gcn-cora": 1433 * 16 + 16 * 7,
            # Weights, biases, two score vectors and two score biases of 8 heads x 8, then of one head x 7.
            "gat": (1433 * 64 + 64 + 2 * 64 + 2 * 8) + (64 * 7 + 7 + 2 * 7 + 2),
            "graphsage": 2 * 1433 * 128 + 2 * 256 * 128 + 256 * 7 + 7,
            "gin": sum(w * 64 + 64 + 128 + 64 * 64 + 64 + 128 for w in (7, 64, 64, 64)) + 2 * (7 + 4 * 64) + 5 * 2,
        }
        for name, (factory, _) in graph_models.ROWS.items():
            with self.subTest(name=name):
                self.assertEqual(sum(p.numel() for p in factory().parameters()), expected[name])

    def test_gat_heads_match_gatconv_without_the_two_extra_parts(self):
        torch.manual_seed(0)
        edges = graph_models.add_self_loops(graph_models.ring_with_chords(30, 7), num_nodes=30)[0]
        mine = graph_models.AuthorsGATHeads(11, 5, 4, dropout=0.6).double().eval()
        reference = GATConv(11, 5, heads=4, add_self_loops=False).double().eval()
        with torch.no_grad():
            mine.bias.normal_()
            reference.lin.weight.copy_(mine.project.weight)
            reference.att_src.copy_(mine.source[None])
            reference.att_dst.copy_(mine.target[None])
            reference.bias.copy_(mine.bias)
        x = torch.randn(30, 11, dtype=torch.float64)
        torch.testing.assert_close(mine(x, edges), reference(x, edges), rtol=1e-10, atol=1e-12)

    def test_joined_graphs_are_independent(self):
        torch.manual_seed(0)
        model = graph_models.GraphGIN().eval()
        x, _ = model.make_batch(3, torch.device("cpu"))
        joined = model(x)
        model.make_batch(1, torch.device("cpu"))
        single = torch.cat([model(part) for part in x.split(graph_models.GIN_NODES)])
        torch.testing.assert_close(joined, single)

    def test_a_step_lowers_every_loss(self):
        for name, (factory, _) in graph_models.ROWS.items():
            with self.subTest(name=name):
                torch.manual_seed(0)
                model = factory()
                x, y = model.make_batch(8 if name == "gin" else 1, torch.device("cpu"))
                optimizer = torch.optim.AdamW(model.parameters(), **model.optimizer_settings)

                def loss():
                    return (model.training_loss(x, y) if hasattr(model, "training_loss")
                            else torch.nn.functional.cross_entropy(model(x), y))

                losses = []
                for _ in range(40):
                    optimizer.zero_grad()
                    value = loss()
                    value.backward()
                    optimizer.step()
                    losses.append(value.item())
                self.assertLess(sum(losses[-5:]) / 5, losses[0])


if __name__ == "__main__":
    unittest.main()
