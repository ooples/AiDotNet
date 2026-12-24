"""Models with a recurrent cell inside, against PyTorch: LSTNet, DeepFactor, DeepState and a message passing layer.

  lstnet             the network of laiguokun/LSTNet models/LSTNet.py (MIT) for three series: prediction, loss and weights
                     after one SGD step (lr 0.1)
  deepfactor_*       the global factor network with nn.LSTM or nn.GRU cells: the forecast's mean
  deepstate_*        the state space parameters the network emits per step
  message_passing_*  the pair message, sum and GRU update of Gilmer et al. 2017 as brain-research/mpnn has it (GRUUpdate in
                     mpnn.py, Apache-2.0) with biases: output, and the gradient of sum(output * projection)

torch gives every gate an input and a recurrent bias that are only added together, and AiDotNet has their sum. The recurrent
ones are therefore 0 here and do not train, except the GRU candidate's, which the reset gate scales. Weights are recorded per
layer in AiDotNet's parameter order. Default: verify; --write regenerates the fixture.
"""
import argparse
import json
import sys

import torch
from torch import nn

FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/recurrent_cells_reference.json"
LEARNING_RATE = 0.1
torch.set_default_dtype(torch.float64)


def flat(*tensors):
    return torch.cat([t.detach().reshape(-1) for t in tensors]).tolist()


def recurrent_bias_mask(cell):
    keep = torch.zeros_like(cell.bias_hh_l0)
    if isinstance(cell, nn.GRU):
        keep[2 * cell.hidden_size:] = 1
    return keep


def weights_of(layer):
    if isinstance(layer, nn.Linear):
        return flat(layer.weight.T, layer.bias)
    if isinstance(layer, nn.Conv2d):  # [filters, 1, kernel, series] -> [filters, series, kernel]
        return flat(layer.weight[:, 0].transpose(1, 2), layer.bias)
    ih, hh, bias = layer.weight_ih_l0, layer.weight_hh_l0, layer.bias_ih_l0
    if isinstance(layer, nn.LSTM):  # torch: input, forget, cell, output
        return flat(*[p.chunk(4)[i] for p in (ih, hh, bias) for i in (1, 0, 2, 3)])
    # torch: reset, update, candidate
    return flat(*[p.chunk(3)[i] for p in (ih, hh, bias) for i in (1, 0, 2)], layer.bias_hh_l0.chunk(3)[2])


def randomize(layers, generator, size=0.8):
    with torch.no_grad():
        for layer in layers:
            for value in layer.parameters():
                value.copy_((2 * torch.rand(value.shape, generator=generator) - 1) * size)
            if isinstance(layer, (nn.LSTM, nn.GRU)):
                layer.bias_hh_l0.mul_(recurrent_bias_mask(layer))


def step(layers, loss):
    loss.backward()
    norm = torch.sqrt(sum((p.grad ** 2).sum() for layer in layers for p in layer.parameters()))
    assert norm < 1, f"a gradient norm of {norm} would be clipped"
    with torch.no_grad():
        for layer in layers:
            if isinstance(layer, (nn.LSTM, nn.GRU)):
                layer.bias_hh_l0.grad.mul_(recurrent_bias_mask(layer))
            for value in layer.parameters():
                value -= LEARNING_RATE * value.grad


def lstnet(generator):
    batch, window, series, kernel, filters, hidden, skip_hidden, skip, highway = 2, 13, 3, 3, 5, 4, 2, 4, 6
    conv = nn.Conv2d(1, filters, (kernel, series))
    gru, gru_skip = nn.GRU(filters, hidden), nn.GRU(filters, skip_hidden)
    linear, ar = nn.Linear(hidden + skip * skip_hidden, series), nn.Linear(highway, 1)
    layers = [conv, gru, gru_skip, ar, linear]
    randomize(layers, generator, 0.5)

    def forward(x):
        c = torch.relu(conv(x.unsqueeze(1))).squeeze(3)
        _, r = gru(c.permute(2, 0, 1))
        periods = (window - kernel) // skip
        s = c[:, :, -periods * skip:].reshape(batch, filters, periods, skip)
        s = s.permute(2, 0, 3, 1).reshape(periods, batch * skip, filters)
        _, s = gru_skip(s)
        out = linear(torch.cat((r.squeeze(0), s.reshape(batch, skip * skip_hidden)), 1))
        return out + ar(x[:, -highway:].permute(0, 2, 1).reshape(-1, highway)).view(-1, series)

    x = torch.randn(batch, window, series, generator=generator)
    result = {"input": flat(x), "weights": [weights_of(l) for l in layers]}
    prediction = forward(x)
    target = prediction.detach() + 0.1 * torch.randn(batch, series, generator=generator)
    loss = nn.functional.mse_loss(prediction, target)
    step(layers, loss)
    result.update(prediction=flat(prediction), target=flat(target), loss=loss.item(), updated=[weights_of(l) for l in layers])
    return result


def deepfactor(generator, kind):
    batch, window, horizon, factors, width, local = 2, 7, 4, 2, 5, 3
    project = nn.Linear(1, width)
    cells = [kind(width, width, batch_first=True) for _ in range(2)]
    generate, load = nn.Linear(width, factors * horizon), nn.Linear(factors * horizon, horizon)
    noise = [nn.Linear(1, local), nn.Linear(local, local), nn.Linear(local, horizon)]  # not part of the mean
    layers = [project, *cells, generate, load, *noise]
    randomize(layers, generator)
    x = torch.randn(batch, window, 1, generator=generator)
    h = torch.relu(project(x))
    for cell in cells:
        h, _ = cell(h)
    mean = load(torch.tanh(generate(h[:, -1])))
    return {"input": flat(x), "weights": [weights_of(l) for l in layers], "prediction": flat(mean)}


def deepstate(generator, kind):
    batch, window, latent, width = 2, 8, 4, 4
    project = nn.Linear(1, width)
    cells = [kind(width, width, batch_first=True) for _ in range(2)]
    innovation, noise, residual = nn.Linear(width, latent), nn.Linear(width, 1), nn.Linear(width, 1)
    mean, scale = nn.Linear(width, latent), nn.Linear(width, latent)
    layers = [project, *cells, innovation, noise, residual, mean, scale]
    randomize(layers, generator)
    x = torch.randn(batch, window, generator=generator)
    h = torch.relu(project(torch.cat((torch.zeros(batch, 1), x), 1).unsqueeze(-1)))
    for cell in cells:
        h, _ = cell(h)
    softplus = nn.functional.softplus
    return {
        "input": flat(x), "weights": [weights_of(l) for l in layers],
        "outputs": [flat(innovation(h)), flat(softplus(noise(h)) + 1e-6), flat(residual(h)), flat(mean(h[:, 0])),
                    flat(softplus(scale(h[:, 0])) + 1e-6)],
    }


def message_passing(generator, inputs):
    batch, nodes, width, message = 2, 4, 4, 5
    shapes = {
        "message1": (2 * inputs, message), "message2": (message, message), "message1_bias": (message,), "message2_bias": (message,),
        "update_state": (inputs, width), "update_message": (message, width), "update_bias": (width,),
        "reset_state": (inputs, width), "reset_message": (message, width), "reset_bias": (width,),
        "candidate_message": (message, width), "candidate_state": (width, width), "candidate_bias": (width,),
    }
    p = {k: ((2 * torch.rand(s, generator=generator) - 1) * 0.8).requires_grad_() for k, s in shapes.items()}
    x = torch.randn(batch, nodes, inputs, generator=generator)
    adjacency = (torch.rand(nodes, nodes, generator=generator) < 0.6).double()
    projection = torch.randn(batch, nodes, width, generator=generator)
    source = x.unsqueeze(1).expand(batch, nodes, nodes, inputs)
    target = x.unsqueeze(2).expand(batch, nodes, nodes, inputs)
    m = torch.relu(torch.cat((source, target), -1) @ p["message1"] + p["message1_bias"]) @ p["message2"] + p["message2_bias"]
    m = (m * adjacency.unsqueeze(-1)).sum(2)
    # The paper pads narrower features with zeros up to the state's width.
    h = nn.functional.pad(x, (0, max(0, width - inputs)))[..., :width]
    z = torch.sigmoid(x @ p["update_state"] + m @ p["update_message"] + p["update_bias"])
    r = torch.sigmoid(x @ p["reset_state"] + m @ p["reset_message"] + p["reset_bias"])
    candidate = torch.tanh(m @ p["candidate_message"] + (r * h) @ p["candidate_state"] + p["candidate_bias"])
    output = (1 - z) * h + z * candidate
    (output * projection).sum().backward()
    return {
        "inputs": inputs, "input": flat(x), "adjacency": flat(adjacency), "projection": flat(projection),
        "weights": [flat(v) for v in p.values()], "output": flat(output),
        # AiDotNet's update before it had a candidate state, which layers saved by earlier releases keep.
        "output_without_candidate": flat((1 - z) * h + z * m[..., :width]), "gradients": [flat(v.grad) for v in p.values()],
    }


def build():
    generator = torch.Generator().manual_seed(1704)
    result = {"learning_rate": LEARNING_RATE, "lstnet": lstnet(generator)}
    for name, kind in (("lstm", nn.LSTM), ("gru", nn.GRU)):
        result["deepfactor_" + name] = deepfactor(generator, kind)
        result["deepstate_" + name] = deepstate(generator, kind)
    result["message_passing"] = message_passing(generator, 4)
    result["message_passing_padded"] = message_passing(generator, 3)
    return result


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return abs(a - b) <= 1e-12 * max(1.0, abs(a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    built = json.loads(json.dumps(build()))
    if parser.parse_args().write:
        with open(FIXTURE, "w", newline="\n") as f:
            json.dump(built, f, separators=(",", ":"))
            f.write("\n")
    else:
        with open(FIXTURE) as f:
            sys.exit(0 if same(json.load(f), built) else "the fixture differs")
