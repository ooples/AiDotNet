"""Reference values for GraphIsomorphismNetwork.

Runs the authors' own model, github.com/weihua916/powerful-gnns (models/graphcnn.py), in double precision on a batch of
three graphs of different sizes: the scores before training, the gradients of the first step, the loss of each of three
Adam steps, and the weights and scores after them. Dropout is off, because its random numbers cannot be shared.

Usage: python gin_reference.py --source <checkout of weihua916/powerful-gnns>
"""
import argparse
import json
import os
import sys
import types

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "gin_reference.json")
SIZES, FEATURES, HIDDEN, CLASSES, STEPS = (4, 6, 5), 3, 5, 2, 3

# layers (with the input), maps per MLP, trained epsilon, graph pooling, neighbour pooling, epochs until the rate halves
CASES = [
    (3, 2, False, "sum", "sum", 50),
    (3, 2, True, "sum", "sum", 50),
    (3, 2, False, "average", "average", 50),
    (3, 2, True, "average", "average", 50),
    (3, 2, False, "sum", "max", 50),
    (3, 2, True, "sum", "max", 50),
    (2, 1, False, "sum", "sum", 50),
    (3, 3, True, "sum", "sum", 50),
    (3, 2, False, "sum", "sum", 1),
]


def flat(values):
    return [float(v) for v in np.asarray(values).reshape(-1)]


def batch():
    rng = np.random.RandomState(11)
    graphs = []
    for size in SIZES:
        # A ring and one chord, in both directions as the authors build their graphs.
        pairs = [(i, (i + 1) % size) for i in range(size)] + [(0, 2)]
        edges = [list(p) for p in pairs] + [[j, i] for i, j in pairs]
        neighbors = [[j for i, j in edges if i == node] for node in range(size)]
        graphs.append(types.SimpleNamespace(
            g=range(size), neighbors=neighbors, max_neighbor=max(map(len, neighbors)),
            edge_mat=torch.LongTensor(edges).transpose(0, 1), node_features=torch.tensor(rng.randn(size, FEATURES)),
            label=len(graphs) % CLASSES, edges=edges))
    return graphs


def ordered(model, learn_eps):
    """The parameters in this library's order, with the row and column of a weight swapped as it stores them."""
    result = []

    def linear(module):
        return [(module.weight, True), (module.bias, False)]

    for index, mlp in enumerate(model.mlps):
        maps = [mlp.linear] if mlp.linear_or_not else list(mlp.linears)
        first, last = maps[0], maps[-1]
        result += [(first.weight, True)] + ([(last.weight, True)] if len(maps) > 1 else [])
        result += [(first.bias, False)] + ([(last.bias, False)] if len(maps) > 1 else [])
        if learn_eps:
            result.append((model.eps, index))
        for inner in maps[1:-1]:
            result += linear(inner)
        for norm in ([] if mlp.linear_or_not else mlp.batch_norms):
            result += [(norm.weight, False), (norm.bias, False)]
        norm = model.batch_norms[index]
        result += [(norm.weight, False), (norm.bias, False)]
    for head in model.linears_prediction:
        result += linear(head)
    return result


def values(entries, gradient=False):
    out = []
    for tensor, kind in entries:
        data = (tensor.grad if gradient else tensor).detach()
        if kind is True:
            data = data.t()
        elif kind is not False:
            data = data[kind]
        out += flat(data.numpy())
    return out


def run(case):
    from models.graphcnn import GraphCNN
    layers, maps, learn_eps, graph_pooling, neighbor_pooling, decay = case
    torch.manual_seed(5)
    graphs = batch()
    model = GraphCNN(layers, maps, FEATURES, HIDDEN, CLASSES, 0.0, learn_eps, graph_pooling, neighbor_pooling, torch.device("cpu"))
    entries = ordered(model, learn_eps)
    counted = sum(p.numel() for p in model.parameters()) - (0 if learn_eps else model.eps.numel())
    weights = values(entries)
    assert len(weights) == counted

    model.eval()
    scores = flat(model(graphs).detach().numpy())
    model.train()
    # main.py: Adam and StepLR(step_size=50, gamma=0.5). The schedule is stepped after the epoch, as PyTorch has asked
    # since 1.1; main.py steps it before, which halves the rate one epoch earlier.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=decay, gamma=0.5)
    labels = torch.LongTensor([graph.label for graph in graphs])
    losses, gradients = [], None
    for _ in range(STEPS):
        loss = torch.nn.CrossEntropyLoss()(model(graphs), labels)
        optimizer.zero_grad()
        loss.backward()
        gradients = gradients or values(entries, gradient=True)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss))
    model.eval()
    return {
        "layers": layers, "maps": maps, "learnEpsilon": learn_eps, "graphPooling": graph_pooling,
        "neighborPooling": neighbor_pooling, "decay": decay, "weights": weights, "scores": scores, "gradients": gradients,
        "losses": losses, "after": values(entries), "scoresAfter": flat(model(graphs).detach().numpy()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    source = os.path.abspath(parser.parse_args().source)
    sys.path[:0] = [source, os.path.join(source, "models")]
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    # The authors name the single-precision types; both names point at the double-precision ones here.
    torch.FloatTensor = torch.DoubleTensor
    torch.sparse.FloatTensor = torch.sparse.DoubleTensor
    fixture = {
        "source": "github.com/weihua916/powerful-gnns models/graphcnn.py", "features": FEATURES, "hidden": HIDDEN, "classes": CLASSES,
        "graphs": [{"nodes": len(g.g), "x": flat(g.node_features), "edges": g.edges, "label": g.label} for g in batch()],
        "cases": [run(case) for case in CASES],
    }
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(fixture, handle)
        handle.write("\n")


if __name__ == "__main__":
    main()
