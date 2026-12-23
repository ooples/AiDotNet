"""The tabular twins must compute what the authors' code computes: the reference values of the C# tests, in double precision.

Run with: python -m unittest discover -s benchmarks/AiDotNet.PyTorchParity/pytorch -p test_tabular_twins.py
"""

import json
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

import benchmark
import tabular

DATA = Path(__file__).resolve().parents[3] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData"


def flat(tensors):
    return torch.cat([t.detach().reshape(-1) for t in tensors])


class QuasiHyperbolicAdam:
    """Ma and Yarats 2019, algorithm 2, with NODE's settings."""

    def __init__(self, parameters, rate, beta1=0.95, beta2=0.998, nu1=0.7):
        self.parameters, self.rate, self.beta1, self.beta2, self.nu1, self.steps = parameters, rate, beta1, beta2, nu1, 0
        self.averages = [(torch.zeros_like(p), torch.zeros_like(p)) for p in parameters]

    def step(self, loss):
        self.steps += 1
        with torch.no_grad():
            for p, g, (m, v) in zip(self.parameters, torch.autograd.grad(loss, self.parameters), self.averages):
                m.lerp_(g, 1 - self.beta1)
                v.lerp_(g * g, 1 - self.beta2)
                direction = (1 - self.nu1) * g + self.nu1 * m / (1 - self.beta1 ** self.steps)
                p -= self.rate * direction / ((v / (1 - self.beta2 ** self.steps)).sqrt() + 1e-8)


class TabularTwinTests(unittest.TestCase):
    def check(self, fixture, wanted, build):
        data = json.loads((DATA / fixture).read_text(encoding="utf-8"))
        cases = [case for case in data["cases"] if wanted(case)]
        self.assertTrue(cases)
        for case in cases:
            with self.subTest(case["name"]):
                table = dict(columns=case["columns"], categorical=case["categoricalColumns"], cardinalities=case["cardinalities"])
                self.check_case(data, case, build(case, table).double())

    def check_case(self, data, case, model):
        expected = {k: torch.tensor(case[k], dtype=torch.float64) for k in ("x", "target", "weights", "output", "after")}
        weights = expected["weights"]
        self.assertEqual(sum(p.numel() for p in model.parameters()), weights.numel())
        position = 0
        with torch.no_grad():
            for tensor in model.library_order():  # views of the parameters
                tensor.copy_(weights[position:position + tensor.numel()].reshape(tensor.shape))
                position += tensor.numel()
        self.assertEqual(position, weights.numel())
        x = expected["x"].reshape(data["rows"], -1)
        for cell in case.get("missing", []):
            row, column = divmod(cell, case["columns"])
            categories = dict(zip(case["categoricalColumns"], case["cardinalities"]))
            x[row, column] = categories.get(column, float("nan"))
        target = expected["target"].reshape(data["rows"], -1)
        activation, objective = {
            "multiclass": (lambda s: s.softmax(-1), F.cross_entropy),
            "classes": (lambda s: s.softmax(-1), F.cross_entropy),
            "regression": (lambda s: s, F.mse_loss)}.get(
                case.get("task", "multiclass"), (torch.sigmoid, F.binary_cross_entropy_with_logits))

        model.eval()
        torch.testing.assert_close(flat([activation(model.scores(x))]), expected["output"], rtol=0, atol=1e-10)
        model.train()
        # FT-Transformer's authors decay the linear layers' weights and the last norm's, TabTransformer and SAINT decay everything and
        # the other two networks nothing.
        decayed = list(model.parameters()) if isinstance(model, (tabular.TabTransformer, tabular.Saint)) else [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear) or m is getattr(model, "norm", None)]
        rest = [p for p in model.parameters() if all(p is not weight for weight in decayed)]
        groups = [dict(params=decayed, weight_decay=data.get("decay", 0.0)), dict(params=rest, weight_decay=0.0)]
        optimizer = torch.optim.AdamW(groups, lr=data["rate"])
        for expected_loss in case["losses"]:
            optimizer.zero_grad()
            loss = objective(model.scores(x), target)
            if getattr(model, "entropy", None) is not None:
                loss = loss + model.sparsity * model.entropy
            loss.backward()
            optimizer.step()
            self.assertAlmostEqual(float(loss.detach()), expected_loss, delta=1e-9)
        torch.testing.assert_close(flat(model.library_order())[::data.get("every", 1)], expected["after"], rtol=0, atol=1e-8)

    def test_ft_transformer(self):
        self.check("ft_transformer_reference.json", lambda c: not c["ratio"] and c["activation"] == "ReGLU", lambda c, table:
                   tabular.FTTransformer(**table, outputs=c["outputs"], width=8, blocks=c["blocks"], head_count=c["heads"],
                                         multiplier=1.5, attention_dropout=0.0, feed_forward_dropout=0.0))

    def test_autoint(self):
        self.check("autoint_reference.json", lambda c: not c["firstOrder"] and not c["deep"], lambda c, table:
                   tabular.AutoInt(**table, outputs=1, embedding=4, blocks=c["blocks"], head_count=c["heads"], width=c["width"],
                                   residual=c["residual"]))

    def test_gandalf(self):
        self.check("gandalf_reference.json", lambda c: not c["virtualBatch"] and not c["regression"], lambda c, table:
                   tabular.Gandalf(**table, outputs=c["outputs"], stages=c["stages"], widths=c["widths"], norm=c["norm"]))

    def test_tab_transformer(self):
        self.check("tab_transformer_reference.json", lambda c: c["paper"] and c["columnEmbedding"] == "Concatenate", lambda c, table:
                   tabular.TabTransformer(**table, outputs=c["outputs"], width=8, blocks=2, head_count=2, multipliers=(2, 1), dropout=0.0))

    def test_saint(self):
        self.check("saint_reference.json", lambda c: True, lambda c, table:
                   tabular.Saint(**table, outputs=c["outputs"], width=4, stages=c["layers"], head_count=2, attention=c["attention"],
                                 attention_dropout=0.0, feed_forward_dropout=0.0))

    def test_tabnet(self):
        self.check("tabnet_reference.json", lambda c: c["mask"] == "sparsemax" and not c["groups"] and set(c["embeddingDimensions"]) == {1},
                   lambda c, table: tabular.TabNet(**table, outputs=c["outputs"], decision=c["decision"], attention=c["attention"],
                                                   steps=c["steps"], shared=c["shared"], own=c["independent"], ghost=c["ghost"],
                                                   momentum=0.01, epsilon=1e-15, sparsity=0.05))

    def test_node(self):
        data = json.loads((DATA / "node_reference.json").read_text(encoding="utf-8"))
        cases = [case for case in data["cases"] if case["choice"] == "entmax"]
        self.assertEqual(len(cases), 2)
        for case in cases:
            with self.subTest(case["name"]):
                model = tabular.Node(case["columns"], case["categoricalColumns"], case["cardinalities"], case["outputs"], case["trees"],
                                     case["depth"], case["channels"], case["layers"], case["maxFeatures"], case["embeddingDimensions"]).double()
                started = torch.tensor(case["started"], dtype=torch.float64)
                position = 0
                with torch.no_grad():
                    for tensor in model.library_order():
                        tensor.copy_(started[position:position + tensor.numel()].reshape(tensor.shape))
                        position += tensor.numel()
                self.assertEqual(position, started.numel())
                x = torch.tensor(case["x"], dtype=torch.float64).reshape(data["rows"], -1)
                target = torch.tensor(case["target"], dtype=torch.float64).reshape(data["rows"], -1)
                scores = model.scores(x)
                classes = case["task"] == "classes"
                torch.testing.assert_close(flat([scores.softmax(-1) if classes else scores]), torch.tensor(case["output"], dtype=torch.float64),
                                           rtol=0, atol=1e-10)
                optimizer = QuasiHyperbolicAdam(list(model.library_order()), data["rate"])
                for expected in case["losses"]:
                    loss = (F.cross_entropy if classes else F.mse_loss)(model.scores(x), target)
                    self.assertAlmostEqual(float(loss.detach()), expected, delta=1e-9)
                    optimizer.step(loss)
                torch.testing.assert_close(flat(model.library_order()), torch.tensor(case["after"], dtype=torch.float64), rtol=0, atol=1e-8)

    def test_tabr(self):
        data = json.loads((DATA / "tabr_reference.json").read_text(encoding="utf-8"))
        case, = (case for case in data["cases"] if case["task"] == "classes")
        model = tabular.TabR(case["columns"], case["categoricalColumns"], case["cardinalities"], case["outputs"], case["width"],
                             case["multiplier"], case["predictor"], case["neighbors"], dropout=0.0, context_dropout=0.0, known=0).double()

        def table(name, width):
            return torch.tensor(case[name], dtype=torch.float64).reshape(-1, width)

        weights, position = torch.tensor(case["weights"], dtype=torch.float64), 0
        with torch.no_grad():
            for tensor in model.library_order():
                tensor.copy_(weights[position:position + tensor.numel()].reshape(tensor.shape))
                position += tensor.numel()
        self.assertEqual(position, weights.numel())
        known, classes, x = table("candidates", case["columns"]), table("targets", case["outputs"]).argmax(1), table("x", case["columns"])
        predicted = model.look_up(x, None, known, classes).softmax(-1)
        torch.testing.assert_close(flat([predicted]), torch.tensor(case["output"], dtype=torch.float64), rtol=0, atol=1e-10)
        # The authors' code decays every weight.
        optimizer = torch.optim.AdamW(model.parameters(), lr=data["rate"], weight_decay=data["decay"])
        for batch, expected in zip(data["batches"], case["losses"]):
            others = [row for row in range(known.shape[0]) if row not in batch]
            optimizer.zero_grad()
            loss = F.cross_entropy(model.look_up(known[batch], classes[batch], known[others], classes[others]), classes[batch])
            self.assertAlmostEqual(float(loss.detach()), expected, delta=1e-9)
            loss.backward()
            optimizer.step()
        torch.testing.assert_close(flat(model.library_order()), torch.tensor(case["after"], dtype=torch.float64), rtol=0, atol=1e-8)

    def test_rows_train_and_return_probabilities(self):
        for name in tabular.TABULAR_MODELS:
            with self.subTest(name):
                torch.manual_seed(0)
                model, shape = benchmark.make_model(name)
                self.assertEqual(shape, (14,))
                x, y = benchmark.synthetic_batch(32, shape, torch.device("cpu"), model)
                self.assertEqual(tuple(x.shape), (32, 14))
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters()))
                with torch.no_grad():
                    torch.testing.assert_close(model.eval()(x).sum(1), torch.ones(32))


if __name__ == "__main__":
    unittest.main()
