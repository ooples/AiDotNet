"""Reference values for GraphNeuralNetwork.

The network cases run the authors' own model, github.com/tkipf/gcn (gcn/models.py), through TensorFlow's v1 compatibility
layer in double precision: the scores, the gradients of the first step, three Adam steps with half of the nodes labelled,
and the weights and scores after them. Dropout is off, because its random numbers cannot be shared.

The graph cases record the authors' normalize_adj, Cluster-GCN's normalize_adj_diag_enhance (google-research/cluster_gcn)
and PyTorch Geometric's gcn_norm on a directed, weighted graph.

Usage: python gcn_reference.py --source <checkout of tkipf/gcn> --cluster-source <google-research/cluster_gcn>
"""
import argparse
import ast
import json
import os
import sys
import types

import numpy as np
import scipy.sparse as sp

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "gcn_reference.json")
NODES, FEATURES, HIDDEN, CLASSES, STEPS = 6, 4, 5, 3, 3
MASK = np.array([1, 0, 1, 1, 0, 0])
# Weight decay, bias. The decay is larger than the authors' 5e-4, because a hidden unit that no node switches on has no
# other gradient, and Adam steps are compared for gradients well above its epsilon only.
CASES = [(0.02, False), (0.0, False), (0.05, True)]


def flat(values):
    return [float(v) for v in np.asarray(values).reshape(-1)]


def data():
    rng = np.random.RandomState(7)
    graph = np.zeros((NODES, NODES))
    # Node 5 has no neighbours.
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4)]:
        graph[i, j] = graph[j, i] = 1.0
    return rng.randn(NODES, FEATURES), graph, np.eye(CLASSES)[np.arange(NODES) * 2 % CLASSES]


def functions(path, *names):
    """The named functions of a source file, without running its imports of modules that no longer exist."""
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(tree.body) == len(names)
    space = {"np": np, "sp": sp}
    exec(compile(tree, path, "exec"), space)
    return [space[name] for name in names]


def load_model(source):
    import tensorflow
    v1 = tensorflow.compat.v1
    v1.disable_v2_behavior()
    # The authors name the single-precision type; here the name points at the double-precision one.
    tf = types.ModuleType("tensorflow")
    tf.__dict__.update({name: getattr(v1, name) for name in dir(v1)})
    tf.float32 = v1.float64
    tf.random_uniform = lambda shape, minval=0, maxval=None, dtype=v1.float64: v1.random_uniform(shape, minval, maxval, dtype)
    sys.modules["tensorflow"] = tf
    for name, value in (("learning_rate", 0.01), ("weight_decay", 5e-4)):
        tf.app.flags.DEFINE_float(name, value, "")
    tf.app.flags.DEFINE_integer("hidden1", HIDDEN, "")
    tf.app.flags.FLAGS(["reference"])
    sys.path.insert(0, source)
    import gcn.models as models
    return tf, models


def network_case(tf, models, support, weight_decay, bias):
    """The first random weights whose gradients are all large enough for a comparison of Adam steps, or exactly zero."""
    for seed in range(1, 200):
        case = run(tf, models, support, weight_decay, bias, seed)
        if case is not None:
            return case
    raise AssertionError("no suitable weights")


def run(tf, models, support, weight_decay, bias, seed):
    tf.reset_default_graph()
    tf.set_random_seed(seed)
    tf.app.flags.FLAGS.weight_decay = weight_decay
    features, _, labels = data()
    sparse = sp.coo_matrix(features)
    fed = (np.vstack((sparse.row, sparse.col)).T, sparse.data, sparse.shape)
    placeholders = {
        "support": [tf.sparse_placeholder(tf.float64)],
        "features": tf.sparse_placeholder(tf.float64, shape=tf.constant(sparse.shape, dtype=tf.int64)),
        "labels": tf.placeholder(tf.float64, shape=(None, CLASSES)),
        "labels_mask": tf.placeholder(tf.int32),
        "dropout": tf.placeholder_with_default(tf.constant(0.0, tf.float64), shape=()),
        "num_features_nonzero": tf.placeholder(tf.int32),
    }
    layer = models.GraphConvolution
    if bias:
        models.GraphConvolution = lambda **settings: layer(bias=True, **settings)
    try:
        model = models.GCN(placeholders, input_dim=FEATURES)
    finally:
        models.GraphConvolution = layer
    order = [part.vars[name] for part in model.layers for name in (["weights_0", "bias"] if bias else ["weights_0"])]
    penalty = weight_decay * sum(tf.nn.l2_loss(value) for value in model.layers[0].vars.values())
    feed = {
        placeholders["support"][0]: support, placeholders["features"]: fed, placeholders["labels"]: labels,
        placeholders["labels_mask"]: MASK, placeholders["num_features_nonzero"]: fed[1].shape,
    }
    gradients = tf.gradients(model.loss, order)
    with tf.Session() as session:
        session.run(tf.global_variables_initializer())
        weights = [flat(v) for v in session.run(order)]
        scores = flat(session.run(model.outputs, feed))
        first, losses = None, []
        for _ in range(STEPS):
            step = session.run(gradients, feed)
            first = first or [flat(g) for g in step]
            # TensorFlow adds Adam's epsilon before the bias correction and PyTorch after it. For gradients of this size
            # the difference stays far below the test's tolerance.
            if not all(g.any() and np.abs(g[g != 0]).min() >= 1e-3 for g in step):
                return None
            loss, _ = session.run([model.loss - penalty, model.opt_op], feed)
            losses.append(float(loss))
        after = [flat(v) for v in session.run(order)]
        scores_after = flat(session.run(model.outputs, feed))
    return {"weightDecay": weight_decay, "bias": bias, "weights": sum(weights, []), "scores": scores,
            "gradients": sum(first, []), "losses": losses, "after": sum(after, []), "scoresAfter": scores_after}


def graph_cases(cluster_source, normalize_adj):
    import torch
    from torch_geometric.nn.conv.gcn_conv import gcn_norm
    enhance, = functions(os.path.join(cluster_source, "utils.py"), "normalize_adj_diag_enhance")
    graph = data()[1]
    rng = np.random.RandomState(5)
    directed = np.where(rng.rand(NODES, NODES) < 0.4, rng.rand(NODES, NODES) + 0.1, 0.0)
    np.fill_diagonal(directed, 0.0)
    edges = np.argwhere(directed.T > 0).T  # PyG's edge goes from source to target; row i of the graph collects from j.
    index, weight = gcn_norm(torch.tensor(edges), torch.tensor(directed.T[edges[0], edges[1]]), NODES, dtype=torch.float64)
    scaled = np.zeros((NODES, NODES))
    scaled[index[1].numpy(), index[0].numpy()] = weight.numpy()
    return {
        "directed": flat(directed),
        "symmetric": flat(normalize_adj(graph + np.eye(NODES)).toarray()),
        "symmetricWithoutLoops": flat(normalize_adj(graph).toarray()),
        "rowEnhanced": flat((enhance(sp.csr_matrix(graph), 0.5)).toarray()),
        "symmetricDirected": flat(scaled),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--cluster-source", required=True)
    arguments = parser.parse_args()
    source = os.path.abspath(arguments.source)
    np.seterr(divide="ignore")
    normalize_adj, sparse_to_tuple, preprocess_adj = functions(
        os.path.join(source, "gcn", "utils.py"), "normalize_adj", "sparse_to_tuple", "preprocess_adj")
    features, graph, labels = data()
    graphs = graph_cases(os.path.abspath(arguments.cluster_source), normalize_adj)
    tf, models = load_model(source)
    support = preprocess_adj(graph)
    fixture = {
        "source": "github.com/tkipf/gcn gcn/models.py", "nodes": NODES, "features": FEATURES, "hidden": HIDDEN, "classes": CLASSES,
        "x": flat(features), "graph": flat(graph), "labels": flat(labels), "mask": MASK.tolist(), "graphs": graphs,
        "cases": [network_case(tf, models, support, *case) for case in CASES],
    }
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(fixture, handle)
        handle.write("\n")


if __name__ == "__main__":
    main()
