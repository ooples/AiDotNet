"""Reference results for the options of PC, FCI and DAGMA Linear, and runs of DAGMA Nonlinear.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_options_reference.json, read by
CausalDiscoveryOptionTests: graphs for each collider priority, for known edges and for each independence test, p-values of
the tests, and DAGMA Linear's weights before thresholding.

For each collider priority the first data set is taken on which causal-learn's result differs from its default. The
DAGMA runs start from zero, so two float64 implementations take the same steps; here they agree to about 1e-10.

Also writes dagma_nonlinear_reference.json, read by CausalDiscoveryReferenceTests. dagma's DagmaNonlinear starts from
random output layers and its problem is not convex, so graphs from different starts differ. Each run therefore records
its start, and AiDotNet begins from the same one. The runs are short because the L1 subgradient makes rounding errors
grow: two float64 implementations agree to 1e-12 here and to about 1e-5 after 6000 steps. The two runs with large
learning rates leave the domain of the acyclicity function and start again with half the rate, three times or more in
total.

pip install causal-learn==0.1.4.8 dagma==1.1.1 tigramite==5.2.10.1 statsmodels==0.15.0 torch
python scripts/reference-fixtures/causal_options.py
"""
import contextlib
import io
import json
import pathlib

import numpy as np
import torch
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import CIT
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
from dagma.linear import DagmaLinear
from dagma.nonlinear import DagmaMLP, DagmaNonlinear

from causal_discovery import linear_model, marks

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_options_reference.json")


def knowledge(required, forbidden):
    result = BackgroundKnowledge()
    for a, b in required:
        result.add_required_by_node(GraphNode(f"X{a + 1}"), GraphNode(f"X{b + 1}"))
    for a, b in forbidden:
        result.add_forbidden_by_node(GraphNode(f"X{a + 1}"), GraphNode(f"X{b + 1}"))
    return result


def graph(algorithm, x, test="fisherz", priority=2, required=(), forbidden=()):
    known = knowledge(required, forbidden) if required or forbidden else None
    with contextlib.redirect_stdout(io.StringIO()):
        if algorithm == "PC":
            found = pc(x, indep_test=test, uc_priority=priority, background_knowledge=known, show_progress=False).G
        else:
            found = fci(x, independence_test_method=test, background_knowledge=known, show_progress=False)[0]
    return marks(found.graph)


def categories(seed, n):
    r = np.random.default_rng(seed)
    z = r.integers(0, 3, (n, 5))
    z[:, 1] = np.where(r.random(n) < 0.6, z[:, 0], z[:, 1])
    z[:, 2] = np.where(r.random(n) < 0.6, z[:, 1], z[:, 2])
    z[:, 3] = np.where(r.random(n) < 0.7, (z[:, 0] + z[:, 4]) % 3, z[:, 3])
    return z.astype(float)


def curved(seed, n):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, 4))
    x[:, 1] = np.tanh(2 * x[:, 0]) + 0.5 * x[:, 1]
    x[:, 2] = x[:, 1] ** 2 + 0.5 * x[:, 2]
    x[:, 3] = np.sin(2 * x[:, 0]) + 0.4 * x[:, 3]
    return np.round(x, 4)


def contradicting_tests():
    """200 samples of a linear model whose test results contradict each other, so that FCI depends on the column order."""
    r = np.random.default_rng(27)
    order = r.permutation(7)
    effects = np.zeros((7, 7))
    for a in range(7):
        for b in range(a + 1, 7):
            if r.random() < 0.45:
                effects[order[a], order[b]] = r.choice([-1, 1]) * r.uniform(0.4, 1.2)
    x = np.zeros((200, 7))
    for k in order:
        x[:, k] = x @ effects[:, k] + r.normal(size=200)
    return np.round(x, 4)


def write_dagma_nonlinear():
    rng = np.random.default_rng(31)
    n = 300
    x0 = rng.normal(size=n)
    x1 = 2 * np.sin(1.5 * x0) + 0.3 * rng.normal(size=n)
    x2 = 1.5 * np.tanh(2 * x1) + 0.3 * rng.normal(size=n)
    x = np.round(np.stack([x0, x1, x2], 1), 6)

    runs = []
    for seed, rate, iterations, lambda1, lambda2 in [
            (0, 2e-4, 300, 0.02, 0.005), (0, 0.005, 60, 0.05, 0.05), (1, 0.6, 12, 0.02, 0.005), (2, 1.5, 8, 0.02, 0.0)]:
        torch.manual_seed(seed)
        model = DagmaMLP([3, 10, 1])
        layer = model.fc2[0]
        start = layer.weight.detach().numpy()[:, :, 0].ravel().tolist() + layer.bias.detach().numpy().ravel().tolist()
        weights = DagmaNonlinear(model).fit(x, lambda1=lambda1, lambda2=lambda2, lr=rate, warm_iter=iterations,
                                            max_iter=iterations, w_threshold=0.0)
        runs.append(dict(learningRate=rate, iterations=iterations, lambda1=lambda1, lambda2=lambda2, start=start,
                         weights=weights.tolist()))

    out = OUT.parent / "dagma_nonlinear_reference.json"
    out.write_text(json.dumps(dict(data=x.tolist(), runs=runs)) + "\n", newline="\n")


def main():
    graphs = []

    def add(algorithm, x, test=None, priority=None, required=(), forbidden=()):
        names = dict(ChiSquare="chisq", GSquare="gsq", Kernel="kci")
        priorities = ["Overwrite", "Bidirected", "KeepExisting", "StrongestFirst", "StrongestFirstByPValue"]
        found = graph(algorithm, x, names.get(test, "fisherz"), priorities.index(priority or "KeepExisting"),
                      required, forbidden)
        graphs.append(dict(algorithm=algorithm, test=test, priority=priority, required=required, forbidden=forbidden,
                           data=x.tolist(), marks=found, default=graph(algorithm, x)))

    for number, priority in enumerate(["Overwrite", "Bidirected", None, "StrongestFirst", "StrongestFirstByPValue"]):
        if priority is None:
            continue
        for seed in range(1000):
            x = np.round(linear_model(seed, 6, 80, density=0.5), 4)
            if graph("PC", x, priority=number) != graph("PC", x):
                add("PC", x, priority=priority)
                break

    # The first data set with two undirected edges and a directed one: one is required, the next has a forbidden direction,
    # and the ends of the directed edge are kept apart.
    for seed in range(1000):
        x = np.round(linear_model(seed, 6, 200), 4)
        found = graph("PC", x)
        pairs = [(i, j) for i in range(6) for j in range(i)]
        undirected = [(i, j) for i, j in pairs if found[i][j] == found[j][i] == 1]
        directed = [(i, j) for i, j in pairs if {found[i][j], found[j][i]} == {1, 2}]
        if len(undirected) >= 2 and directed:
            apart = directed[0]
            add("PC", x, required=undirected[:1], forbidden=(undirected[1], apart, apart[::-1]))
            break
    x = np.round(linear_model(12, 6, 300, hidden=1), 4)
    add("FCI", x, required=((5, 2),), forbidden=((0, 3), (0, 4), (4, 0)))
    for algorithm in ("PC", "FCI"):
        for test, name in (("ChiSquare", "chisq"), ("GSquare", "gsq")):
            seed = next(k for k in range(1000)
                        if graph(algorithm, categories(k, 150), name) != graph(algorithm, categories(k, 150)))
            add(algorithm, categories(seed, 150), test=test)
        add(algorithm, curved(2, 100), test="Kernel")

    p_values = []
    for test, name, x in [("ChiSquare", "chisq", categories(3, 200)), ("GSquare", "gsq", categories(3, 200)),
                          ("Kernel", "kci", curved(4, 60)), ("Kernel", "kci", curved(5, 210))]:
        reference = CIT(x, name)
        queries = [(0, 4, []), (0, 2, []), (2, 0, [1]), (1, 3, [0]), (3, 2, [1, 0]), (0, 2, [1, 3])]
        queries = [(i, j, s) for i, j, s in queries if max([i, j, *s]) < x.shape[1]]
        p_values.append(dict(test=test, data=x.tolist(), queries=[
            dict(i=i, j=j, given=s, p=float(reference(i, j, s or None))) for i, j, s in queries]))

    runs = []
    for loss, seed, required, forbidden, penalty, rate, cap in [
            ("l2", 1, (), (), None, None, None), ("l2", 1, ((3, 0),), ((0, 2), (2, 0)), 0.2, None, None),
            ("l2", 2, (), (), 0.05, 0.02, 60), ("logistic", 3, (), (), 0.01, 0.003, 300)]:
        x = np.round(linear_model(seed, 4, 200, density=0.7), 4)
        if loss == "logistic":
            x = (x > x.mean(axis=0)).astype(float)
        weights = DagmaLinear(loss).fit(
            x.copy(), lambda1=penalty or 0.03, lr=rate or 0.0003, w_threshold=0, warm_iter=cap or 30000,
            max_iter=cap or 60000, include_edges=required or None, exclude_edges=forbidden or None)
        np.fill_diagonal(weights, 0)
        runs.append(dict(loss=loss, required=required, forbidden=forbidden, lambda1=penalty, learningRate=rate,
                         iterations=cap, data=x.tolist(), weights=weights.tolist()))

    OUT.write_text(json.dumps(dict(graphs=graphs, pValues=p_values, dagma=runs,
                                   contradicting=contradicting_tests().tolist())) + "\n", newline="\n")


if __name__ == "__main__":
    main()
    write_dagma_nonlinear()
