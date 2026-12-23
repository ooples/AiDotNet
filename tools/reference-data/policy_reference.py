"""Reference fixture for the policies: two gradient descent steps of each on the negative log-likelihood of an action, and
on a mean squared error of its expected action, written in float64 PyTorch with torch.distributions.

The fixture holds the starting weights, the states and actions, the loss of every step, the log-probability of the first
action before training, and the final weights.

Writes tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/policy_reference.json.
"""
import json
import math
import os

import torch
import torch.distributions as D
import torch.nn.functional as F

from deep_rl_reference import flat, mlp, params
from on_policy_reference import tanh_mlp

S, A, K, STEPS, RATE = 3, 2, 3, 2, 0.05


def softplus1(x):
    return F.softplus(x) + 1.0


def categorical(out, a):
    return D.Categorical(logits=out).log_prob(a.argmax()), out.softmax(0)


def gaussian(out, a):
    return D.Normal(out[:A], out[A:].exp()).log_prob(a).sum(), out[:A]


def squashed(out, a):
    correction = torch.log(1 - a ** 2 + 1e-6).sum()
    return D.Normal(out[:A], out[A:].exp()).log_prob(torch.atanh(a)).sum() - correction, torch.tanh(out[:A])


def beta(out, a):
    low, high = -2.0, 1.0
    distribution = D.TransformedDistribution(
        D.Beta(softplus1(out[:A]), softplus1(out[A:])), D.AffineTransform(low, high - low))
    mean = softplus1(out[:A]) / (softplus1(out[:A]) + softplus1(out[A:]))
    return distribution.log_prob(a).sum(), low + (high - low) * mean


def mixture(out, a):
    means, log_stds = out[K:K + K * A].reshape(K, A), out[K + K * A:].reshape(K, A)
    distribution = D.MixtureSameFamily(
        D.Categorical(logits=out[:K]), D.Independent(D.Normal(means, log_stds.exp()), 1))
    return distribution.log_prob(a), out[:K].softmax(0) @ means


def deterministic(out, a):
    return None, torch.tanh(out)


def train(seed, heads, sizes, actions, mean_square, shared=False):
    """heads: (distribution, columns of the output, columns of the action); one network each unless shared."""
    gen = torch.Generator().manual_seed(seed)
    networks = [mlp(gen, [S, 6, sum(sizes)])] if shared else [mlp(gen, [S, 6, n]) for n in sizes]
    states = torch.randn(STEPS, S, generator=gen)
    chosen = actions(gen)
    initial = [flat(params(n)) for n in networks]
    losses, log_probability = [], None
    for state, action in zip(states, chosen):
        outputs = [tanh_mlp(n, state) for n in networks]
        if shared:
            outputs = list(outputs[0].split(sizes))
        results, start = [], 0
        for (head, width), out in zip(heads, outputs):
            part = action[start:start + width]
            log, expected = head(out, part)
            results.append((log, ((expected - part) ** 2).mean()))
            start += width
        if log_probability is None and results[0][0] is not None:
            log_probability = sum(r[0] for r in results).item()
        loss = sum(r[1] if mean_square else -r[0] for r in results)
        group = [p for n in networks for p in params(n)]
        with torch.no_grad():
            for p, g in zip(group, torch.autograd.grad(loss, group)):
                p.sub_(RATE * g)
        losses.append(loss.item())
    return {"states": flat([states]), "actions": flat([chosen]), "initial": initial, "losses": losses,
            "log_probability": log_probability,
            "final": [flat(params(n)) for n in networks]}


def one_hot(gen, size=A):
    return F.one_hot(torch.randint(0, size, (STEPS,), generator=gen), size).to(torch.float64)


def normal(gen):
    return torch.randn(STEPS, A, generator=gen)


def main():
    kinds = {
        "discrete": ([(categorical, 4)], [4], lambda g: one_hot(g, 4)),
        "continuous": ([(gaussian, A)], [2 * A], normal),
        "continuous_squashed": ([(squashed, A)], [2 * A], lambda g: torch.tanh(normal(g))),
        "beta": ([(beta, A)], [2 * A], lambda g: torch.rand(STEPS, A, generator=g) * 3.0 - 2.0),
        "multi_modal": ([(mixture, A)], [K * (1 + 2 * A)], normal),
        "mixed": ([(categorical, 4), (gaussian, A)], [4, 2 * A], lambda g: torch.cat([one_hot(g, 4), normal(g)], 1)),
        "deterministic": ([(deterministic, A)], [A], lambda g: torch.tanh(normal(g))),
    }
    kinds["mixed_shared"] = kinds["mixed"]
    cases = {}
    for index, (name, (heads, sizes, actions)) in enumerate(kinds.items()):
        for mean_square in (False, True):
            if name == "deterministic" and not mean_square:
                continue
            cases[name + ("_mse" if mean_square else "")] = train(
                31 + index, heads, sizes, actions, mean_square, shared=name == "mixed_shared")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                        "ReinforcementLearning", "ReferenceData", "policy_reference.json")
    with open(path, "w", newline="\n") as handle:
        json.dump(cases, handle)
        handle.write("\n")
    for name, data in cases.items():
        assert all(math.isfinite(v) for v in data["losses"]), name
        print(name, data["losses"], data["log_probability"])


if __name__ == "__main__":
    main()
