"""Reference values for AutoIntNetwork from the authors' TensorFlow code, github.com/shichence/AutoInt (model.py, MIT):
output, loss and weights over three Adam steps, without dropout. Checked against commit d88536fbe9733e45d182fb600657d0bdf82b640c.

The authors' model.py runs as it is, with these changes: double precision; a batch norm with the documented defaults of
tf.contrib in place of tf.contrib, which TensorFlow 2 no longer has; a log loss without epsilon in place of tf.losses.log_loss,
which computes in single precision; and the squared loss, half the sum over the batch, divided by half the number of rows. The gradients come from the authors' graph. Adam follows
the algorithm of Kingma & Ba 2015, whose epsilon TensorFlow scales differently.

Usage (needs tensorflow and tf_keras): python autoint_reference.py --source <checkout of AutoInt> [--write]
"""
import argparse
import os
import sys
import types

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import tensorflow.compat.v1 as tf

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "autoint_reference.json")
ROWS, STEPS, RATE = 6, 3, 1e-2

# columns: the table's categorical columns with their cardinalities; the others are numeric.
CASES = [
    dict(name="mixed columns", columns=5, categorical={1: 3, 4: 4}, blocks=2, heads=2, width=3),
    dict(name="numbers only, one head, no residual", columns=3, categorical={}, blocks=1, heads=1, width=4, residual=False),
    dict(name="categories only, linear term", columns=3, categorical={0: 2, 1: 5, 2: 3}, blocks=3, heads=2, width=2, wide=True),
    dict(name="deep part", columns=4, categorical={2: 3}, blocks=1, heads=2, width=3, deep=[5, 4]),
    dict(name="deep part, batch norm, linear term", columns=4, categorical={0: 3}, blocks=2, heads=2, width=3, deep=[5, 4],
         norm=True, wide=True),
    dict(name="regression", columns=4, categorical={3: 2}, blocks=2, heads=2, width=3, task="regression"),
]


def batch_norm(x, decay, center, scale, updates_collections, is_training, reuse, trainable, scope):
    with tf.variable_scope(scope, reuse=reuse):
        size = [int(x.shape[-1])]
        beta = tf.get_variable("beta", size, tf.float64, tf.zeros_initializer())
        gamma = tf.get_variable("gamma", size, tf.float64, tf.ones_initializer())
        if not is_training:
            return tf.nn.batch_normalization(x, tf.zeros(size, tf.float64), tf.ones(size, tf.float64), beta, gamma, 1e-3)
        mean, variance = tf.nn.moments(x, [0])
        return tf.nn.batch_normalization(x, mean, variance, beta, gamma, 1e-3)


def double_log_loss(labels, probabilities):
    labels = tf.cast(labels, tf.float64)
    return -tf.reduce_mean(labels * tf.log(probabilities) + (1 - labels) * tf.log(1 - probabilities))


def load(source):
    """The authors' module in double precision."""
    contrib = "tensorflow.contrib.layers.python.layers"
    for part in ("tensorflow.contrib", "tensorflow.contrib.layers", "tensorflow.contrib.layers.python", contrib):
        sys.modules[part] = types.ModuleType(part)
    sys.modules[contrib].batch_norm = batch_norm
    with open(os.path.join(source, "model.py"), encoding="utf-8") as handle:
        text = handle.read()
    for old, new in (("import tensorflow as tf\n", "import tensorflow.compat.v1 as tf\n"), ("tf.float32", "tf.float64"),
                     ("np.float32", "np.float64"), ("tf.zeros(params_shape)", "tf.zeros(params_shape, tf.float64)"),
                     ("tf.ones(params_shape)", "tf.ones(params_shape, tf.float64)"),
                     ("0.0, 0.01)", "0.0, 0.01, tf.float64)"), ("0.0, 0.001)", "0.0, 0.001, tf.float64)"),
                     ("tf.losses.log_loss(self.label, self.out)", "double_log_loss(self.label, self.out)")):
        assert old in text, old
        text = text.replace(old, new)
    module = types.ModuleType("autoint_model")
    module.double_log_loss = double_log_loss
    exec(compile(text, "model.py", "exec"), module.__dict__)
    return module.AutoInt


def layout(names, case):
    """The variable order used to seed the TensorFlow reference and run its optimizer."""
    order = ["feature_embeddings"]
    dense = iter(sorted((n for n in names if n.startswith("dense")), key=lambda n: (
        int(n.split("/")[0].split("_")[1]) if "_" in n.split("/")[0] else 0, n.endswith("bias"))))
    plain = iter(sorted((n for n in names if n.startswith("Variable")), key=lambda n: int(n.split("_")[1]) if "_" in n else 0))
    layers = list(plain)
    # The deep part's weights are created before the interacting layers' norms and carry no name either.
    deep = [layers.pop(0) for _ in range(2 * len(case.get("deep", [])))]
    for _ in range(case["blocks"]):
        order += [next(dense) for _ in range(8 if case.get("residual", True) else 6)]
        beta, gamma = layers.pop(0), layers.pop(0)
        order += [gamma, beta]
    order += ["prediction", "prediction_bias"]
    if case.get("wide"):
        order.append("feature_bias")
    for i in range(len(case.get("deep", []))):
        order += deep[2 * i:2 * i + 2]
        if case.get("norm"):
            order += ["bn_%d/gamma" % i, "bn_%d/beta" % i]
    if case.get("deep"):
        order += ["prediction_dense", "prediction_bias_dense"]
    assert not layers and next(dense, None) is None and sorted(order) == sorted(names), (order, names)
    return order


def exported_weights(arrays, case):
    """Match AutoIntLayer's declared parameter order without changing the reference's random draws."""
    if not case.get("norm"):
        return arrays
    # The author interleaves Dense and normalization variables. The C# model declares its Dense array,
    # then its normalization array. Both come before the final prediction kernel and bias.
    count = len(case["deep"])
    start = len(arrays) - 2 - 4 * count
    hidden = arrays[start:-2]
    dense = [value for i, value in enumerate(hidden) if i % 4 < 2]
    norms = [value for i, value in enumerate(hidden) if i % 4 >= 2]
    return arrays[:start] + dense + norms + arrays[-2:]


def run(case, AutoInt):
    random = np.random.RandomState(5)
    np.random.seed(7)
    categorical = case["categorical"]
    numeric = [c for c in range(case["columns"]) if c not in categorical]
    table = random.randn(ROWS, case["columns"])
    index, value = [], []
    for position, column in enumerate(numeric):
        index.append(np.full(ROWS, position))
        value.append(table[:, column])
    offset = len(numeric)
    for column, count in categorical.items():
        table[:, column] = np.arange(ROWS) % count
        index.append(offset + table[:, column].astype(int))
        value.append(np.ones(ROWS))
        offset += count
    regression = case.get("task") == "regression"
    target = random.randn(ROWS, 1) if regression else (random.rand(ROWS, 1) > 0.5).astype(float)
    width = case["heads"] * case["width"]
    model = AutoInt(types.SimpleNamespace(
        field_size=case["columns"], embedding_size=4, blocks=case["blocks"], heads=case["heads"],
        block_shape=[width] * case["blocks"], has_residual=case.get("residual", True), has_wide=case.get("wide", False),
        deep_layers=case.get("deep"), batch_norm=1 if case.get("norm") else 0, batch_norm_decay=0.995,
        dropout_keep_prob=[1, 1, 1], l2_reg=0.0, epoch=1, batch_size=ROWS, learning_rate=RATE, learning_rate_wide=RATE,
        optimizer_type="gd", save_path="unused", is_save=False, verbose=0, random_seed=11,
        loss_type="mse" if regression else "logloss", greater_is_better=False), offset, 0)
    with model.graph.as_default():
        variables = {v.name.split(":")[0]: v for v in tf.trainable_variables()}
        order = [variables[n] for n in layout(list(variables), case)]
        loss = model.loss / (ROWS / 2) if regression else model.loss
        gradients = tf.gradients(loss, order)
        assert all(isinstance(g, (tf.Tensor, tf.IndexedSlices)) for g in gradients)
        gradients = [tf.convert_to_tensor(g) for g in gradients]
        places = [tf.placeholder(tf.float64, v.shape) for v in order]
        assign = tf.group(*[v.assign(p) for v, p in zip(order, places)])
    feed = {model.feat_index: np.stack(index, 1), model.feat_value: np.stack(value, 1), model.label: target,
            model.dropout_keep_prob: [1, 1, 1]}

    # TensorFlow's initial weights differ from run to run, and the embeddings start too near zero to exercise the attention.
    # Biases and scales are positive, so that few ReLU units are dead.
    values = [random.randn(*v.shape.as_list()) * 0.5 for v in order]
    values = [np.abs(v) if np.ndim(v) < 2 else v for v in values]
    model.sess.run(assign, dict(zip(places, values)))
    before = list(values)
    output = model.sess.run(model.out, {**feed, model.train_phase: False})
    first = [np.zeros_like(v) for v in values]
    second = [np.zeros_like(v) for v in values]
    losses = []
    for step in range(1, STEPS + 1):
        current, grads = model.sess.run([loss, gradients], {**feed, model.train_phase: True})
        losses.append(float(current))
        for i, g in enumerate(grads):
            first[i] = 0.9 * first[i] + 0.1 * g
            second[i] = 0.999 * second[i] + 0.001 * g * g
            values[i] = values[i] - RATE * (first[i] / (1 - 0.9 ** step)) / (np.sqrt(second[i] / (1 - 0.999 ** step)) + 1e-8)
        model.sess.run(assign, dict(zip(places, values)))

    def flat(arrays):
        return [float(v) for a in arrays for v in np.asarray(a).reshape(-1)]

    return {"name": case["name"], "columns": case["columns"], "categoricalColumns": list(categorical),
            "cardinalities": list(categorical.values()), "task": case.get("task", "binary"), "blocks": case["blocks"],
            "heads": case["heads"], "width": case["width"], "residual": case.get("residual", True),
            "firstOrder": case.get("wide", False), "deep": case.get("deep", []), "norm": case.get("norm", False),
            "x": flat([table]), "target": flat([target]), "weights": flat(exported_weights(before, case)), "output": flat([output]), "losses": losses,
            "after": flat(exported_weights(values, case))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    AutoInt = load(args.source)
    data = {"generator": "tools/reference-data/autoint_reference.py", "tensorflow": tf.__version__, "rows": ROWS, "rate": RATE,
            "embedding": 4, "cases": [run(case, AutoInt) for case in CASES]}
    write_or_verify(FIXTURE, data, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
