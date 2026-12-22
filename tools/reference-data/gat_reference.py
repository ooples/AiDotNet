"""Reference values for GraphAttentionNetwork.

Runs the authors' own model, github.com/PetarV-/GAT (models/gat.py, models/base_gattn.py, utils/layers.py), through
TensorFlow's v1 compatibility layer in double precision: the scores, the gradients of the first step, three Adam steps with
half of the nodes labelled, and the weights and scores after them. Dropout is off, because its random numbers cannot be shared.

TensorFlow 2 no longer has tf.layers.conv1d and tf.contrib.layers.bias_add. They are replaced here by the operations they
stand for: a product with a Glorot-uniform kernel plus a bias of zeros, and the addition of a bias of zeros.

The formula case is the paper's equation 3, written out in numpy for the first layer of a network without attention biases.

Usage: python gat_reference.py --source <checkout of PetarV-/GAT>
"""
import argparse
import json
import os
import sys
import types

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "gat_reference.json")
NODES, FEATURES, CLASSES, STEPS = 6, 4, 3, 3
MASK = np.array([1, 0, 1, 1, 0, 0])
# Units per head of each hidden layer, heads of each layer, weight decay, residual. The decay is larger than the authors'
# 5e-4, so that no gradient is close to Adam's epsilon.
CASES = [([3], [2, 1], 0.02, False), ([3], [2, 3], 0.05, False), ([3, 3], [2, 2, 1], 0.02, True), ([6, 6], [1, 1, 2], 0.0, True)]


def flat(values):
    return [float(v) for v in np.asarray(values).reshape(-1)]


def data():
    rng = np.random.RandomState(7)
    graph = np.zeros((NODES, NODES))
    # Node 5 has no neighbours.
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4)]:
        graph[i, j] = graph[j, i] = 1.0
    return rng.randn(NODES, FEATURES), graph, np.eye(CLASSES)[np.arange(NODES) * 2 % CLASSES]


def load_model(source):
    import tensorflow
    v1 = tensorflow.compat.v1
    v1.disable_v2_behavior()
    tf = types.ModuleType("tensorflow")
    tf.__dict__.update({name: getattr(v1, name) for name in dir(v1)})
    # The authors name the single-precision type; here the name points at the double-precision one.
    tf.float32 = v1.float64
    created = []

    def variable(shape, initializer):
        created.append(v1.get_variable(f"v{len(created)}", shape, v1.float64, initializer))
        return created[-1]

    def conv1d(inputs, filters, kernel_size, use_bias=True):
        assert kernel_size == 1
        width = int(inputs.shape[-1])
        kernel = variable((width, filters), v1.glorot_uniform_initializer())
        outputs = v1.reshape(v1.matmul(v1.reshape(inputs, [-1, width]), kernel), [1, -1, filters])
        return outputs + variable((filters,), v1.zeros_initializer()) if use_bias else outputs

    def bias_add(inputs):
        return inputs + variable((int(inputs.shape[-1]),), v1.zeros_initializer())

    tf.layers = types.SimpleNamespace(conv1d=conv1d)
    tf.contrib = types.SimpleNamespace(layers=types.SimpleNamespace(bias_add=bias_add))
    sys.modules["tensorflow"] = tf
    # utils/process.py imports an old name of a SciPy module that it does not use here.
    sys.modules["scipy.sparse.linalg.eigen.arpack"] = types.SimpleNamespace(eigsh=None)
    sys.path.insert(0, source)
    from models import GAT
    from utils.process import adj_to_bias
    return tf, GAT, adj_to_bias, created


def in_layer_order(values, heads, residuals):
    """The variables, created head by head, in the order of our layers: each kind for all heads of a layer."""
    result, position = [], 0
    for count, residual in zip(heads, residuals):
        size = 8 if residual else 6
        parts = [values[position + head * size:position + (head + 1) * size] for head in range(count)]
        position += count * size
        result += [flat(p[0]) for p in parts]
        result += [flat(p[1]) + flat(p[3]) for p in parts]
        result += [flat(p[5]) for p in parts]
        result += [flat(p[2]) + flat(p[4]) for p in parts]
        if residual:
            result += [flat(p[6]) for p in parts] + [flat(p[7]) for p in parts]
    assert position == len(values)
    return sum(result, [])


def suitable(gradient, weight_decay):
    """Whether TensorFlow and PyTorch take the same Adam step, up to the test's tolerance: they add epsilon before and after
    the bias correction. A gradient that is zero up to rounding is fine too, but not with weight decay, which makes Adam
    enlarge the rounding of a bias at zero by lr * decay / epsilon in every step."""
    size = np.abs(gradient)
    return np.all((size > 4e-4) | ((size < 1e-12) & (weight_decay == 0.0)))


def network_case(tf, gat, adj_to_bias, created, units, heads, weight_decay, residual):
    tf.reset_default_graph()
    tf.set_random_seed(1)
    created.clear()
    x, graph, labels = data()
    bias = adj_to_bias(graph[None], [NODES], nhood=1)
    logits = tf.reshape(gat.inference(
        tf.constant(x[None]), CLASSES, NODES, True, 0.0, 0.0, bias_mat=tf.constant(bias), hid_units=units, n_heads=heads,
        residual=residual), [-1, CLASSES])
    loss = gat.masked_softmax_cross_entropy(logits, tf.constant(labels), tf.constant(MASK))
    order = list(created)
    penalty = weight_decay * tf.add_n([tf.nn.l2_loss(v) for v in order])
    train = gat.training(loss, 0.005, weight_decay)
    gradients = tf.gradients(loss + penalty, order)
    projected = [False] + [residual and units[i] != units[i - 1] * heads[i - 1] for i in range(1, len(units))] + [False]
    initialize = tf.global_variables_initializer()
    with tf.Session() as session:
        # Each initialization draws other weights. The first suitable ones are kept.
        for _ in range(50000):
            session.run(initialize)
            weights, scores = session.run(order), flat(session.run(logits))
            steps, losses = [], []
            while len(steps) < STEPS:
                steps.append(session.run(gradients))
                if not all(suitable(g, weight_decay) for g in steps[-1]):
                    break
                losses.append(float(session.run([loss, train])[0]))
            if len(losses) == STEPS:
                break
        else:
            raise AssertionError("no suitable weights")
        first, after, scores_after = steps[0], session.run(order), flat(session.run(logits))
    return {"units": units, "heads": heads, "weightDecay": weight_decay, "residual": residual,
            **{name: in_layer_order(values, heads, projected)
               for name, values in (("weights", weights), ("gradients", first), ("after", after))},
            "scores": scores, "losses": losses, "scoresAfter": scores_after}


def formula_case():
    """alpha_ij = softmax_j(LeakyReLU(a . [W h_i, W h_j])) over the neighbours j of i and i itself (paper, equation 3)."""
    x, graph, _ = data()
    rng = np.random.RandomState(3)
    weight, attention = rng.randn(FEATURES, CLASSES), rng.randn(2 * CLASSES)
    h = x @ weight
    alpha = np.zeros((NODES, NODES))
    for i in range(NODES):
        neighbours = [j for j in range(NODES) if j == i or graph[i, j]]
        e = [attention @ np.concatenate([h[i], h[j]]) for j in neighbours]
        e = np.exp([value if value > 0 else 0.2 * value for value in e])
        alpha[i, neighbours] = e / e.sum()
    return {"weights": flat(weight) + flat(attention) + [0.0] * CLASSES, "coefficients": flat(alpha), "scores": flat(alpha @ h)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    model = load_model(os.path.abspath(parser.parse_args().source))
    x, graph, labels = data()
    fixture = {
        "source": "github.com/PetarV-/GAT models/gat.py", "nodes": NODES, "features": FEATURES, "classes": CLASSES,
        "x": flat(x), "graph": flat(graph), "labels": flat(labels), "mask": MASK.tolist(), "formula": formula_case(),
        "cases": [network_case(*model, *case) for case in CASES],
    }
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(fixture, handle)
        handle.write("\n")


if __name__ == "__main__":
    main()
