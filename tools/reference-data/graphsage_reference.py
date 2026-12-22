"""Reference values for GraphSAGENetwork and GraphSAGELayer.

The network cases run the authors' own model, github.com/williamleif/GraphSAGE (supervised_models.py, aggregators.py),
through TensorFlow's v1 compatibility layer: three Adam steps with the loss of each step and the resulting weights. In
the test graph every node has four neighbours and the sampler asks for four, so it returns all of them and the run has
no randomness. The pooling width, fixed at 512 in the source, is replaced by a small one.

The layer cases run torch_geometric.nn.SAGEConv in double precision: the output, and the gradient of the sum of its
squares. Its LSTM aggregator has no counterpart here in TensorFlow 2, where tf.contrib is gone.

Usage: python graphsage_reference.py --source <checkout of williamleif/GraphSAGE>
"""
import argparse
import json
import os
import sys
import types

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "graphsage_reference.json")
NODES, FEATURES, HIDDEN, CLASSES, POOL, STEPS = 7, 5, 3, 3, 4, 3
OFFSETS = (1, 2, NODES - 1, NODES - 2)


def flat(values):
    return [float(v) for v in np.asarray(values).reshape(-1)]


def data():
    rng = np.random.RandomState(7)
    features = rng.randn(NODES, FEATURES)
    labels = np.eye(CLASSES)[np.arange(NODES) * 2 % CLASSES]
    neighbors = np.array([[(node + offset) % NODES for offset in OFFSETS] for node in range(NODES)])
    return features, labels, neighbors


def official_case(source, aggregator, concat, weight_decay, table=None, positions=None, batch=None):
    """Three training steps. Without a table every node has the four neighbours of data().

    table: each node's kept neighbours. positions: the columns each hop takes from it, in place of a random shuffle.
    batch: the nodes to learn from.
    """
    import tensorflow
    tf = tensorflow.compat.v1
    tf.disable_v2_behavior()
    # tf.contrib is gone in TensorFlow 2. The model takes two things from it: the initializer, whose values are recorded
    # here, and a regularizer whose result TensorFlow only collects (the loss adds its own weight decay).
    tf.contrib = types.SimpleNamespace(layers=types.SimpleNamespace(
        xavier_initializer=tf.glorot_uniform_initializer, l2_regularizer=lambda scale: None))
    sys.modules["tensorflow"] = tf
    if source not in sys.path:
        sys.path.insert(0, source)
        tf.app.flags.DEFINE_float("learning_rate", 0.01, "")
        tf.app.flags.DEFINE_float("weight_decay", 0.0, "")
        tf.app.flags.FLAGS(["reference"])
    tf.reset_default_graph()
    tf.app.flags.FLAGS.weight_decay = weight_decay
    import graphsage.aggregators as aggregators
    import inspect
    if not hasattr(aggregators, "_small_pool"):
        text = inspect.getsource(aggregators)
        assert text.count("hidden_dim = self.hidden_dim = 512") >= 2
        exec(compile(text.replace("hidden_dim = self.hidden_dim = 512", f"hidden_dim = self.hidden_dim = {POOL}"),
                     aggregators.__file__, "exec"), aggregators.__dict__)
        aggregators._small_pool = True
    from graphsage.models import SAGEInfo
    from graphsage.neigh_samplers import UniformNeighborSampler
    from graphsage.supervised_models import SupervisedGraphsage

    tf.set_random_seed(3)
    features, labels, neighbors = data()
    neighbors = neighbors if table is None else table
    batch = np.arange(NODES) if batch is None else np.array(batch)
    placeholders = {
        "labels": tf.placeholder(tf.float32, (None, CLASSES), "labels"),
        "batch": tf.placeholder(tf.int32, (None,), "batch1"),
        "dropout": tf.placeholder_with_default(0.0, (), "dropout"),
        "batch_size": tf.placeholder(tf.int32, name="batch_size"),
    }
    adjacency = tf.Variable(tf.constant(neighbors, dtype=tf.int32), trainable=False)
    sampler = UniformNeighborSampler(adjacency)
    sizes = [len(OFFSETS)] * 2
    if positions is not None:
        hops = iter(positions)
        sampler = lambda inputs: tf.gather(tf.nn.embedding_lookup(adjacency, inputs[0]), next(hops), axis=1)
        sizes = [len(hop) for hop in reversed(positions)]
    infos = [SAGEInfo("node", sampler, size, HIDDEN) for size in sizes]
    model = SupervisedGraphsage(CLASSES, placeholders, features, adjacency, np.full(NODES, neighbors.shape[1]), infos,
                                concat=concat, aggregator_type=aggregator, model_size="small", sigmoid_loss=False,
                                identity_dim=0)
    order = []
    inner = set()  # the pooling layers' own weights, which the authors' penalty leaves out
    for layer in model.aggregators:
        names = ["weights"] if aggregator == "gcn" else ["self_weights", "neigh_weights"]
        order += [layer.vars[name] for name in names]
        for mlp in getattr(layer, "mlp_layers", []):
            inner |= {len(order), len(order) + 1}
            order += [mlp.vars["weights"], mlp.vars["bias"]]
    order += [model.node_pred.vars["weights"], model.node_pred.vars["bias"]]
    assert len(order) == len(tf.trainable_variables())

    feed = {placeholders["batch"]: batch, placeholders["labels"]: labels[batch], placeholders["batch_size"]: len(batch)}
    gradients = tf.gradients(model.loss, order)
    with tf.Session() as session:
        session.run(tf.global_variables_initializer())
        weights = [flat(v) for v in session.run(order)]
        logits = flat(session.run(model.node_preds, feed))
        losses = []
        for _ in range(STEPS):
            # Adam divides by the gradient's size, so float noise on a vanishing gradient would decide the step's sign.
            # Where the data reach nothing (a dead pooling unit) the gradient is weight decay alone, which has no noise.
            for index, (g, value) in enumerate(zip(*session.run([gradients, order], feed))):
                decay = np.float32(weight_decay) * value if index not in inner else np.zeros_like(value)
                reached = np.abs(g[np.abs(g - decay) > 1e-12])
                assert reached.size == 0 or reached.min() > 1e-5, (index, reached.min())
            loss, _ = session.run([model.loss, model.opt_op], feed)
            losses.append(float(loss))
        after = [flat(v) for v in session.run(order)]
    return {"aggregator": aggregator, "concat": concat, "weightDecay": weight_decay, "weights": sum(weights, []),
            "logits": logits, "losses": losses, "after": sum(after, [])}


def layer_case(name, **settings):
    import torch
    from torch_geometric.nn import SAGEConv
    torch.manual_seed(11)
    # Node 5 has one neighbour and node 6 none.
    edges = [(1, 0), (2, 0), (3, 0), (0, 1), (4, 1), (0, 2), (2, 3), (4, 3), (5, 3), (3, 4), (0, 4), (2, 5)]
    conv = SAGEConv(FEATURES, HIDDEN, **settings).double()
    x = torch.tensor(data()[0])
    # The adjacency row i lists the nodes that i aggregates, in node order; PyG's LSTM needs edges sorted by target.
    ordered = sorted(edges, key=lambda e: (e[1], e[0]))
    out = conv(x, torch.tensor(ordered).t())
    parameters = [conv.lin_r.weight, conv.lin_l.weight]
    transpose = [True, True]
    if settings.get("project"):
        parameters += [conv.lin.weight, conv.lin.bias]
        transpose += [True, False]
    if settings["aggr"] == "lstm":
        lstm = conv.aggr_module.lstm
        parameters += [lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0]
        transpose += [True, True, False]
        with torch.no_grad():
            lstm.bias_hh_l0.zero_()
        # PyG pads shorter neighbour lists with zeros and lets the LSTM read the padding. The authors' SeqAggregator stops
        # at each node's own last neighbour, which is what running every node on its own does. No neighbours give no state.
        rows = []
        for node in range(NODES):
            own = [e for e in ordered if e[1] == node]
            rows.append(conv(x, torch.tensor(own).t())[node] if own else conv.lin_l.bias + conv.lin_r(x[node]))
        out = torch.stack(rows)
    parameters.append(conv.lin_l.bias)
    transpose.append(False)
    gradients = torch.autograd.grad((out ** 2).sum(), parameters)
    lay = lambda t, turn: flat((t.t() if turn else t).detach().numpy())
    return {"name": name, "aggregator": settings["aggr"], "project": bool(settings.get("project")),
            "normalize": bool(settings.get("normalize")), "edges": [list(e) for e in edges],
            "weights": sum((lay(p, t) for p, t in zip(parameters, transpose)), []),
            "output": flat(out.detach().numpy()),
            "gradients": sum((lay(g, t) for g, t in zip(gradients, transpose)), [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="checkout of github.com/williamleif/GraphSAGE")
    source = os.path.abspath(parser.parse_args().source)
    import torch
    torch.set_num_threads(4)
    layers = [
        layer_case("mean", aggr="mean"),
        layer_case("sum", aggr="sum"),
        layer_case("max", aggr="max"),
        layer_case("max-projected", aggr="max", project=True),
        layer_case("mean-projected", aggr="mean", project=True),
        layer_case("lstm", aggr="lstm"),
        layer_case("mean-normalized", aggr="mean", normalize=True),
    ]
    features, labels, _ = data()
    networks = [
        official_case(source, "mean", True, 0.0),
        official_case(source, "mean", False, 0.0),
        official_case(source, "mean", True, 0.05),
        official_case(source, "maxpool", True, 0.0),
        official_case(source, "meanpool", True, 0.0),
        official_case(source, "meanpool", True, 0.05),
        official_case(source, "gcn", False, 0.0),
    ]
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"generator": "tools/reference-data/graphsage_reference.py", "nodes": NODES, "features": FEATURES,
                   "hidden": HIDDEN, "classes": CLASSES, "pool": POOL, "offsets": list(OFFSETS), "x": flat(features),
                   "labels": flat(labels), "networks": networks, "layers": layers}, handle)
    for case in networks:
        print(case["aggregator"], case["concat"], case["weightDecay"], case["losses"])
    print("wrote", os.path.getsize(FIXTURE), "bytes")


if __name__ == "__main__":
    main()
