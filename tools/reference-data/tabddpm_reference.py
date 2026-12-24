"""Reference values for TabDDPM (Kotelnikov, Baranchuk, Rubachev and Babenko 2023, "TabDDPM: Modelling Tabular Data with
Diffusion Models") from the authors' code: https://github.com/yandex-research/tab-ddpm (MIT), commit
b476257dd460b778ba09eb97f7a51d6490fa17f8. The variational flow matching setting comes from the authors' code of TabbyFlow
(Guzman-Cordero, Eijkelboom and van de Meent 2025): https://github.com/andresguzco/ef-vfm (MIT), commit
11fa189f0fd2b11070831b45830b5a6952a2e323, run on TabDDPM's network.

Both are run in double precision: their conversions to 32 bits are turned into conversions to 64 bits. The updates are TabDDPM's
AdamW with its falling learning rate. The numbers of a table are mapped with scikit-learn, as the authors do.

    python tools/reference-data/tabddpm_reference.py --tabddpm <checkout> --tabbyflow <checkout> [--write]
"""
import argparse
import os
import sys

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "tabddpm_reference.json")
ROWS, STEPS, RATE, DECAY, EMBEDDING = 7, 3, 0.02, 0.1, 8
CASES = [
    dict(name="diffusion, numbers and categories", process="diffusion", numbers=2, cards=[3, 2], classes=0, hidden=[6, 5],
         timesteps=10, schedule="cosine"),
    dict(name="diffusion, classes, linear schedule", process="diffusion", numbers=1, cards=[4], classes=3, hidden=[5], timesteps=30,
         schedule="linear"),
    dict(name="diffusion, numbers only", process="diffusion", numbers=3, cards=[], classes=0, hidden=[5], timesteps=10,
         schedule="cosine"),
    dict(name="diffusion, categories only", process="diffusion", numbers=0, cards=[2, 3, 2], classes=0, hidden=[5], timesteps=10,
         schedule="cosine"),
    dict(name="flow, numbers and categories", process="flow", numbers=2, cards=[3, 2], classes=0, hidden=[6, 5]),
    dict(name="flow, classes", process="flow", numbers=1, cards=[4], classes=3, hidden=[5]),
    dict(name="flow, numbers only", process="flow", numbers=3, cards=[], classes=0, hidden=[5]),
]


def flat(tensor):
    return [float(v) for v in tensor.detach().reshape(-1)]


def order(network):
    """The weights in this library's order; PyTorch stores a matrix as [outputs, inputs]."""
    layers = [network.proj, network.time_embed[0], network.time_embed[2]]
    layers += [block.linear for block in network.mlp.blocks] + [network.mlp.head]
    for layer in layers:
        yield layer.weight.T
        yield layer.bias
    if network.num_classes > 0:
        yield network.label_emb.weight


def weights_of(network):
    return [v for weight in order(network) for v in flat(weight)]


def one_hot(chosen, cards):
    if not cards:
        return torch.zeros(len(chosen), 0)
    return torch.cat([torch.nn.functional.one_hot(chosen[:, i], k) for i, k in enumerate(cards)], 1).double()


def train(network, loss_of, steps):
    """Trainer._run_step and _anneal_lr of the authors' scripts/train.py."""
    optimizer = torch.optim.AdamW(network.parameters(), lr=RATE, weight_decay=DECAY)
    losses = []
    for step in range(steps):
        optimizer.zero_grad()
        loss = loss_of()
        loss.backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = RATE * (1 - step / steps)
        losses.append(float(loss.detach()))
    return losses


def fixed(values):
    """A stand-in for a random function that hands out given values."""
    return lambda *args, **kwargs: values


def run(case):
    import tab_ddpm
    torch.manual_seed(5)
    numbers, cards, classes = case["numbers"], case["cards"], case["classes"]
    width = numbers + sum(cards)
    network = tab_ddpm.MLPDiffusion(width, classes, classes > 0, dict(d_layers=list(case["hidden"]), dropout=0.0), EMBEDDING).double()
    with torch.no_grad():
        for weight in network.parameters():
            weight.copy_(torch.round(weight, decimals=5))
    x = torch.round(torch.randn(ROWS, numbers), decimals=5)
    chosen = torch.stack([torch.randint(0, k, (ROWS,)) for k in cards], 1) if cards else torch.zeros(ROWS, 0).long()
    label = torch.randint(0, classes, (ROWS,)) if classes else None
    table = torch.cat([x, chosen.double()], 1)
    condition = {"y": label}
    result = {**case, "embedding": EMBEDDING, "x": flat(x), "codes": flat(one_hot(chosen, cards)),
              "labels": label.tolist() if classes else [], "weights": weights_of(network)}
    act = diffusion if case["process"] == "diffusion" else flow
    act(case, network, table, x, condition, result)
    return result


def diffusion(case, network, table, x, condition, result):
    import tab_ddpm
    cards, numbers = case["cards"], case["numbers"]
    process = tab_ddpm.GaussianMultinomialDiffusion(np.array(cards or [0]), numbers, network, num_timesteps=case["timesteps"],
                                                    scheduler=case["schedule"])
    times = torch.tensor([0, 1, 3, 4, 6, case["timesteps"] - 1, 0])
    noise = torch.round(torch.randn(ROWS, numbers), decimals=5)
    redrawn = torch.stack([torch.randint(0, k, (ROWS,)) for k in cards], 1) if cards else torch.zeros(ROWS, 0).long()
    log_redrawn = tab_ddpm.gaussian_multinomial_diffsuion.index_to_log_onehot(redrawn, cards) if cards else torch.zeros(ROWS, 0)
    process.sample_time = fixed((times, torch.ones(ROWS) / case["timesteps"]))
    process.q_sample = fixed(log_redrawn)
    seen = []
    network.register_forward_hook(lambda module, args, output: seen.append((args[0].detach().clone(), output.detach().clone())))

    def loss():
        original, torch.randn_like = torch.randn_like, fixed(noise)
        try:
            return sum(process.mixed_loss(table, condition))
        finally:
            torch.randn_like = original

    losses = train(network, loss, STEPS)
    noisy, output = seen[0]
    result.update(kept=flat(process.alphas_cumprod), times=times.tolist(), noise=flat(noise), redrawn=flat(one_hot(redrawn, cards)),
                  noisy=flat(noisy), output=flat(output), losses=losses, after=weights_of(network))

    # Undoing a step, with the first answer of the network at every step.
    back = []
    for step in (case["timesteps"] - 1, 4, 1, 0):
        t = torch.full((ROWS,), step)
        entry = {"step": step}
        if numbers:
            original, torch.randn_like = torch.randn_like, fixed(noise)
            entry["numbers"] = flat(process.gaussian_p_sample(output[:, :numbers], noisy[:, :numbers], t)["sample"])
            torch.randn_like = original
        if cards:
            entry["shares"] = flat(process.p_pred(output[:, numbers:], log_redrawn, t, condition).exp())
        back.append(entry)
    result["back"] = back


class FlowNetwork(torch.nn.Module):
    """TabDDPM's network with the interface that TabbyFlow's code calls."""

    def __init__(self, network, case, label):
        super().__init__()
        self.network, self.label = network, label
        self.d_numerical, self.categories = case["numbers"], case["cards"]
        self.last = None

    def forward(self, x_num, x_cat, t):
        self.last = torch.cat([x_num, x_cat], 1).detach().clone()
        output = self.network(self.last, t, self.label)
        self.answer = output.detach().clone()
        return output[:, :self.d_numerical], output[:, self.d_numerical:]


def flow(case, network, table, x, condition, result):
    from ef_vfm.models import flow_model
    cards, numbers = case["cards"], case["numbers"]
    wrapped = FlowNetwork(network, case, condition["y"])
    process = flow_model.ExpVFM(np.array(cards, dtype=int), numbers, wrapped)
    times = torch.round(torch.rand(ROWS), decimals=5)
    noise = torch.round(torch.randn(ROWS, numbers + sum(cards)), decimals=5)
    number_weight = 0.7
    first = {}

    def loss():
        draws = [part for part in (noise[:, :numbers], noise[:, numbers:]) if part.shape[1]]
        rand, randn_like = torch.rand, torch.randn_like
        torch.rand, torch.randn_like = fixed(times), lambda *args, **kwargs: draws.pop(0)
        try:
            categorical, numeric = process.mixed_loss(table)
        finally:
            torch.rand, torch.randn_like = rand, randn_like
        first.setdefault("noisy", flat(wrapped.last))
        first.setdefault("output", flat(wrapped.answer))
        return categorical + number_weight * numeric

    losses = train(network, loss, STEPS)
    result.update(first, times=flat(times), noise=flat(noise), numberWeight=number_weight, losses=losses, after=weights_of(network))

    velocity = flow_model.Velocity(wrapped)
    with torch.no_grad():
        result["velocity"] = {"time": 0.6, "slope": flat(velocity(torch.tensor(0.6), noise))}
    ends = []
    original = flow_model.odeint
    flow_model.odeint = lambda *args, **kwargs: ends.append(original(*args, **kwargs)) or ends[0]
    randn, torch.randn = torch.randn, fixed(noise)
    try:
        process.sample(ROWS)
    finally:
        flow_model.odeint, torch.randn = original, randn
    result["end"] = flat(ends[0][1])


def mapped():
    """transform_num of the authors' lib/data.py: a normal distribution by quantiles."""
    generator = np.random.RandomState(3)
    table = np.round(np.stack([np.exp(generator.randn(40)), np.arange(40) % 5, generator.randn(40)], 1), 5)
    count = max(min(len(table) // 30, 1000), 10)
    transformer = QuantileTransformer(output_distribution="normal", n_quantiles=count, subsample=int(1e9), random_state=0)
    return {"table": [float(v) for v in table.reshape(-1)], "columns": 3,
            "mapped": [float(v) for v in transformer.fit_transform(table).reshape(-1)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabddpm", required=True)
    parser.add_argument("--tabbyflow", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    # Both programs round to 32 bits in places; this keeps their formulas and drops the rounding.
    torch.set_default_dtype(torch.float64)
    torch.Tensor.float = torch.Tensor.double
    torch.float32 = torch.float64
    sys.path[:0] = [args.tabddpm, args.tabbyflow]
    write_or_verify(FIXTURE, {
        "generator": "tools/reference-data/tabddpm_reference.py", "torch": torch.__version__, "rows": ROWS, "rate": RATE,
        "decay": DECAY, "numbers": mapped(), "cases": [run(case) for case in CASES],
    }, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
