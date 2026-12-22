"""How an official model's weights start, for point 8 of the definition of done (issue #3182).

collect() builds the official model many times and describes every weight: its fixed value where all builds agree, or the
mean, standard deviation and kurtosis of its draws. WeightStartComparison in tests/AiDotNet.Tests/ModelDone builds our
model with several seeds and compares.
"""
import numpy as np
import torch

KURTOSIS = {"uniform": 1.8, "normal": 3.0}


def weights_of(module, prefix=""):
    """The module's parameters by name, each with its rule: the class that owns it and its name there. Weights with the same
    rule are drawn the same way up to their scale. A weight that two modules share (tied embeddings) appears once."""
    out, seen = {}, set()
    for path, owner in module.named_modules():
        for name, parameter in owner.named_parameters(recurse=False):
            if parameter.numel() and id(parameter) not in seen:
                seen.add(id(parameter))
                full = f"{path}.{name}" if path else name
                out[prefix + full] = (parameter.detach().double().numpy().copy(), f"{type(owner).__name__}.{name}")
    return out


def _constant(values):
    """The one value all builds and elements share, or None."""
    first = values.reshape(-1)[0]
    return float(first) if np.all(values == first) else None


def describe(values, rule, name):
    """values: [builds, *shape]."""
    entry = {"shape": list(values.shape[1:])}
    value = _constant(values)
    if value is not None:
        return {**entry, "value": value}
    if np.all(values == values[:1]):
        return {**entry, "values": [float(v) for v in values[0].reshape(-1)]}
    drawn = values
    if values.ndim == 3:                                           # an embedding's padding row is fixed inside a drawn table
        rows = {r: _constant(values[:, r]) for r in range(values.shape[1])}
        fixed = {r: v for r, v in rows.items() if v is not None}
        if fixed:
            entry["fixedRows"] = {str(r): v for r, v in fixed.items()}
            drawn = values[:, [r for r in rows if r not in fixed]]
    still = np.all(drawn == drawn[:1], axis=0)
    if still.any():
        raise ValueError(f"{name}: {int(still.sum())} of its values are fixed and the others drawn")
    count, mean, std = drawn.size, float(drawn.mean()), float(drawn.std())
    kurtosis = float((((drawn - mean) / std) ** 4).mean())
    kind = next((k for k, v in KURTOSIS.items() if abs(kurtosis - v) <= max(0.02, 5 * np.sqrt(24 / count))), None)
    if kind is None:
        raise ValueError(f"{name}: neither uniform nor normal (kurtosis {kurtosis:.3f} over {count} draws)")
    return {**entry, "rule": f"{rule} {kind}", "mean": mean, "std": std, "kurtosis": KURTOSIS[kind], "draws": count}


def collect(build, builds):
    """build() returns weights_of(...) of a fresh official model."""
    samples, rules = {}, {}
    torch.manual_seed(90210)
    for _ in range(builds):
        for name, (values, rule) in build().items():
            samples.setdefault(name, []).append(values)
            rules[name] = rule
    return {name: describe(np.stack(values), rules[name], name) for name, values in samples.items()}


def compare(stored, computed):
    """Differences between two descriptions, apart from the last digits of a mean or scale."""
    wrong = [name for name in sorted(set(stored) | set(computed)) if name not in stored or name not in computed]
    for name in set(stored) & set(computed):
        a, b = stored[name], computed[name]
        same = a.keys() == b.keys() and all(
            np.allclose(a[k], b[k], rtol=1e-9, atol=1e-12) if k in ("mean", "std", "value", "values") else a[k] == b[k] for k in a)
        if not same:
            wrong.append(name)
    return wrong
