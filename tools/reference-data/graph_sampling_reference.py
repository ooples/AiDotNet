"""Reference values for training on parts of a graph.

GraphSAINT (github.com/GraphSAINT/GraphSAINT): the authors' Minibatch class turns a list of subgraphs into the weights of
nodes and connections and into the scaled graph of each step. Its compiled samplers only draw nodes, at random, so the
subgraphs are fixed here. The loss is the authors' weighted sum, taken with PyTorch in double precision over a two-layer
graph convolution, whose weights are recorded after each of three plain gradient steps.

Cluster-GCN (google-research/cluster_gcn): the authors' partition_graph, which calls METIS, and the batches of their
preprocess_multicluster with the shuffling of the clusters left out.

GraphSAGE (github.com/williamleif/GraphSAGE): the authors' model with neighbours drawn with repeats: their construct_adj, and
three training steps in which the shuffled columns are fixed positions.

METIS comes from the metis or the pymetis package.

Usage: python graph_sampling_reference.py --graphsaint <checkout> --cluster-gcn <google-research/cluster_gcn> --graphsage <checkout>
"""
import argparse
import ast
import contextlib
import io
import json
import math
import os
import sys
import time
import types

import numpy as np
import scipy.sparse as sp

import graphsage_reference
from gcn_reference import functions

FIXTURE = os.path.join(os.path.dirname(graphsage_reference.FIXTURE), "graph_sampling_reference.json")
NODES, FEATURES, HIDDEN, CLASSES, STEPS, RATE = 12, 4, 5, 3, 3, 0.1
TRAINING = [0, 1, 2, 3, 4, 6, 7, 9, 10]
# Node 10 is in no subgraph. Nodes 0 and 4 are only once in the same one.
SUBGRAPHS = [[0, 1, 2, 3], [1, 2, 6, 7], [3, 4, 9], [0, 1, 4, 7], [2, 3, 7, 9]]
CLUSTERS = 4


def flat(values):
    return [float(v) for v in np.asarray(values).reshape(-1)]


def data():
    rng = np.random.RandomState(11)
    graph = np.zeros((NODES, NODES))
    for i in range(NODES):
        for j in (i + 1, i + 4):
            graph[i, j % NODES] = graph[j % NODES, i] = 1.0
    graph[0, 7] = graph[7, 0] = 1.0
    return rng.randn(NODES, FEATURES), graph, np.eye(CLASSES)[np.arange(NODES) * 2 % CLASSES]


def class_of(path, name, space):
    """One class of a source file, without running the file's imports."""
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    assert len(tree.body) == 1
    exec(compile(tree, path, "exec"), space)
    return space[name]


def graphsaint_case(source):
    import torch
    features, graph, labels = data()
    held_out = [node for node in range(NODES) if node not in TRAINING]
    visible = graph.copy()
    visible[held_out, :] = visible[:, held_out] = 0.0
    adjacency = sp.csr_matrix(visible)

    class FixedSampler:
        """Returns the subgraphs in the form of the authors' compiled samplers."""

        def __init__(self, *_):
            pass

        def par_sample(self, _):
            parts = [[], [], [], [], []]
            for nodes in SUBGRAPHS:
                place = {node: row for row, node in enumerate(nodes)}
                starts, columns, edges = [0], [], []
                for node in nodes:
                    for edge in range(adjacency.indptr[node], adjacency.indptr[node + 1]):
                        if adjacency.indices[edge] in place:
                            columns.append(place[adjacency.indices[edge]])
                            edges.append(edge)
                    starts.append(len(columns))
                for part, value in zip(parts, (starts, columns, np.ones(len(columns), np.float32), np.array(nodes), np.array(edges))):
                    part.append(value)
            return parts

    def norm_aggr(values, edges, weights, num_proc):
        # norm_aggr.pyx
        values[:] = weights[edges]

    fed = {}
    tf = types.SimpleNamespace(SparseTensorValue=lambda indices, values, shape: sp.coo_matrix((values, np.asarray(indices).T), shape=shape))
    space = {"np": np, "sp": sp, "tf": tf, "time": time, "math": math, "norm_aggr": norm_aggr, "node_sampling": FixedSampler,
             "adj_norm": functions(os.path.join(source, "graphsaint", "utils.py"), "adj_norm")[0],
             "args_global": types.SimpleNamespace(num_cpu_core=1)}
    minibatch = class_of(os.path.join(source, "graphsaint", "tensorflow_version", "minibatch.py"), "Minibatch", space)
    names = ["node_subgraph", "labels", "dropout", "norm_loss", "adj_subgraph", "dim0_adj_sub", "is_train"]
    placeholders = {name: name for name in names + [f"adj_subgraph_{i}" for i in range(8)]}
    middle = NODES // 2
    roles = {"tr": TRAINING, "va": [n for n in held_out if n < middle], "te": [n for n in held_out if n >= middle]}
    # Every subgraph is drawn once: more nodes than half the training nodes.
    batches = minibatch(sp.csr_matrix(graph), adjacency, roles, labels, placeholders, {"sample_coverage": 0.5, "dropout": 0.0})
    batches.set_sampler({"sampler": "node", "size_subgraph": 4})

    rng = np.random.RandomState(5)
    weights = [torch.tensor(rng.randn(*shape) * 0.5, requires_grad=True) for shape in ((FEATURES, HIDDEN), (HIDDEN, CLASSES))]
    case = {"training": TRAINING, "subgraphs": SUBGRAPHS, "edgeWeights": flat(sp.csr_matrix(
                (batches.norm_aggr_train, adjacency.indices, adjacency.indptr), shape=adjacency.shape).toarray()),
            "nodeWeights": flat(batches.norm_loss_train), "weights": sum((flat(w.detach()) for w in weights), []), "steps": []}
    for _ in range(STEPS):
        fed, _ = batches.feed_dict("train")
        nodes = fed["node_subgraph"]
        scaled = fed["adj_subgraph"].toarray().astype(np.float64)
        support, x = torch.tensor(scaled), torch.tensor(features[nodes])
        scores = support @ (torch.relu(support @ (x @ weights[0])) @ weights[1])
        # model.py: the loss of each node times its norm_loss, summed.
        terms = torch.nn.functional.cross_entropy(scores, torch.tensor(fed["labels"]), reduction="none")
        loss = (terms * torch.tensor(fed["norm_loss"][nodes])).sum()
        gradients = torch.autograd.grad(loss, weights)
        with torch.no_grad():
            for weight, gradient in zip(weights, gradients):
                weight -= RATE * gradient
        case["steps"].append({"nodes": [int(n) for n in nodes], "graph": flat(scaled), "loss": float(loss),
                              "after": sum((flat(w.detach()) for w in weights), [])})
    return case


def cluster_case(source):
    try:
        import metis
    except ImportError:
        import pymetis
        # metis.part_graph uses the k-way method unless told otherwise.
        metis = types.SimpleNamespace(part_graph=lambda lists, count, seed: pymetis.part_graph(
            count, [np.array(entries, dtype=np.int64) for entries in lists], recursive=False, options=pymetis.Options(seed=seed)))
    features, graph, labels = data()
    adjacency = sp.csr_matrix(graph)
    utils = os.path.join(source, "utils.py")
    normalize_adj, enhance, sample_mask = functions(utils, "normalize_adj", "normalize_adj_diag_enhance", "sample_mask")
    partition, = functions(os.path.join(source, "partition_utils.py"), "partition_graph")
    partition.__globals__.update(time=time, metis=metis, tf=types.SimpleNamespace(
        logging=types.SimpleNamespace(info=lambda *_: None)))
    _, parts = partition(adjacency, np.arange(NODES), CLUSTERS)
    assert all(parts)
    clusters = [next(c for c, part in enumerate(parts) if node in part) for node in range(NODES)]
    batching, = functions(utils, "preprocess_multicluster")
    batching.__globals__.update(normalize_adj=normalize_adj, normalize_adj_diag_enhance=enhance, sample_mask=sample_mask,
                                sparse_to_tuple=lambda matrix: matrix)
    fixed = types.ModuleType("numpy")
    fixed.__dict__.update({name: getattr(np, name) for name in dir(np) if not name.startswith("__")})
    fixed.random = types.SimpleNamespace(shuffle=lambda _: None)
    batching.__globals__["np"] = fixed
    mask = np.isin(np.arange(NODES), TRAINING)
    batches = []
    for size, enhancement in ((1, -1), (2, -1), (3, 0.5)):
        x, supports, y, masks = batching(adjacency, [np.array(p) for p in parts], features, labels, mask, CLUSTERS, size, enhancement)
        batches.append({"clustersPerBatch": size, "enhancement": enhancement, "steps": [
            {"features": flat(a), "graph": flat(b.toarray()), "labels": flat(c), "labelled": [int(row) for row in np.flatnonzero(d)]}
            for a, b, c, d in zip(x, supports, y, masks)]})
    return {"clusters": clusters, "batches": batches}


class OldGraph:
    """The part of a networkx 1 graph that construct_adj uses."""

    def __init__(self, neighbors):
        self.lists = neighbors
        self.node = {node: {"test": False, "val": False} for node in neighbors}
        self.edge = {node: {other: {"train_removed": False} for other in others} for node, others in neighbors.items()}

    def nodes(self):
        return list(self.lists)

    def neighbors(self, node):
        return self.lists[node]

    def __getitem__(self, node):
        return self.edge[node]


def repeats_cases(source):
    count = graphsage_reference.NODES
    neighbors = {0: [1, 2, 3, 4, 5, 6], 1: [0], 2: [0, 3], 3: [2, 4, 0], 4: [3, 0, 5, 6], 5: [4, 0], 6: [0, 4]}
    kept = 5
    iterator = types.SimpleNamespace(id2idx={node: node for node in range(count)}, max_degree=kept, G=OldGraph(neighbors))
    np.random.seed(2)
    path = os.path.join(source, "graphsage", "minibatch.py")
    table, degrees = class_of(path, "NodeMinibatchIterator", {"np": np}).construct_adj(iterator)
    table = table[:count].astype(np.int64)
    assert list(degrees) == [len(neighbors[node]) for node in range(count)]
    # Two neighbours of each batch node, three of each of those.
    positions = [[4, 1], [2, 0, 3]]
    batch = [3, 0, 5]
    cases = [graphsage_reference.official_case(source, aggregator, concat, 0.0, table, positions, batch)
             for aggregator, concat in (("mean", True), ("maxpool", True), ("meanpool", False), ("gcn", False))]
    return {"neighbors": [neighbors[node] for node in range(count)], "kept": table.tolist(), "positions": positions,
            "batch": batch, "networks": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graphsaint", required=True)
    parser.add_argument("--cluster-gcn", required=True)
    parser.add_argument("--graphsage", required=True)
    arguments = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    features, graph, labels = data()
    with contextlib.redirect_stdout(io.StringIO()):
        saint = graphsaint_case(os.path.abspath(arguments.graphsaint))
    clusters = cluster_case(os.path.abspath(arguments.cluster_gcn))
    repeats = repeats_cases(os.path.abspath(arguments.graphsage))
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"generator": "tools/reference-data/graph_sampling_reference.py", "nodes": NODES, "features": FEATURES,
                   "hidden": HIDDEN, "classes": CLASSES, "rate": RATE, "x": flat(features), "graph": flat(graph),
                   "labels": flat(labels), "graphsaint": saint, "clusterGcn": clusters, "repeats": repeats}, handle)
    print([step["loss"] for step in saint["steps"]], clusters["clusters"], [case["losses"] for case in repeats["networks"]])
    print("wrote", os.path.getsize(FIXTURE), "bytes")


if __name__ == "__main__":
    main()
