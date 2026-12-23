"""Reference fixture for World Models: updates of V and M, dreams, and an acted episode, as Ha and Schmidhuber (2018) define them,
written in float64 PyTorch from the paper. No code was copied.

Two cases: V with dense layers and an M of two LSTM layers; and V with the paper's convolutions on 14x14 images of two channels.
In the second, free nats stop the KL divergence's gradient for some observations and M's gradient values are cut to a small bound.

Random draws come from .NET's seeded System.Random (ported in sac_reference.py), in the order in which the agent takes them.

Writes tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/world_models_reference.json.
"""
import json
import math
import os

import torch
from torch.nn.functional import binary_cross_entropy_with_logits, conv2d, conv_transpose2d

from deep_rl_reference import flat, mlp, params
from sac_reference import DotNetRandom

torch.set_default_dtype(torch.float64)
A, L, H, K, SEED = 2, 3, 4, 2, 77
OUT = 3 * L * K + 2


class Lstm:
    """Weights in the order of AiDotNet's LSTMLayer: forget, input, candidate, output; from the input, from h, biases."""

    def __init__(self, g, inputs):
        draw = lambda *shape: (torch.randn(*shape, generator=g) * 0.5).requires_grad_()
        self.w, self.u = [draw(H, inputs) for _ in range(4)], [draw(H, H) for _ in range(4)]
        self.b = [draw(H) for _ in range(4)]

    def params(self):
        return self.w + self.u + self.b

    def step(self, x, h, c):
        f, i, new, o = [x @ w.T + h @ u.T + b for w, u, b in zip(self.w, self.u, self.b)]
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(new)
        return torch.sigmoid(o) * torch.tanh(c), c


class Agent:
    def __init__(self, seed, convolutional, layers, random):
        g = torch.Generator().manual_seed(seed)
        self.convolutional, self.random = convolutional, random
        if convolutional:
            def kernels(first, second, k, biases):
                return [(torch.randn(first, second, k, k, generator=g) * 0.3).requires_grad_(),
                        (torch.randn(biases, generator=g) * 0.1).requires_grad_()]
            self.convs, self.head = [kernels(3, 2, 4, 3), kernels(4, 3, 4, 4)], mlp(g, [4 * 2 * 2, 2 * L])
            self.wide, self.deconvs = mlp(g, [L, 16]), [kernels(16, 3, 5, 3), kernels(3, 2, 6, 2)]
            self.encoder = [p for layer in self.convs for p in layer] + params(self.head)
            self.decoder = params(self.wide) + [p for layer in self.deconvs for p in layer]
        else:
            self.enc, self.dec = mlp(g, [5, 6, 7, 2 * L]), mlp(g, [L, 7, 6, 5])
            self.encoder, self.decoder = params(self.enc), params(self.dec)
        self.lstms = [Lstm(g, L + A if i == 0 else H) for i in range(layers)]
        self.mixture = mlp(g, [H, OUT])
        self.memory = [p for lstm in self.lstms for p in lstm.params()] + params(self.mixture)

    @staticmethod
    def dense(layers, x):
        for i, (w, b) in enumerate(layers):
            x = x @ w + b
            x = torch.relu(x) if i < len(layers) - 1 else x
        return x

    def encode(self, x):
        if self.convolutional:
            x = x.reshape(-1, 2, 14, 14)
            for w, b in self.convs:
                x = torch.relu(conv2d(x, w, b, stride=2))
            x = self.dense(self.head, x.flatten(1))
        else:
            x = self.dense(self.enc, x)
        return x[:, :L], x[:, L:]

    def decode(self, z):
        if not self.convolutional:
            return self.dense(self.dec, z)
        x = self.dense(self.wide, z).reshape(-1, 16, 1, 1)
        x = torch.relu(conv_transpose2d(x, *self.deconvs[0], stride=2))
        return torch.sigmoid(conv_transpose2d(x, *self.deconvs[1], stride=2)).flatten(1)

    def draw(self, mean, logvar):
        return mean + torch.exp(logvar / 2) * self.random.normals(*mean.shape)

    def start(self, rows):
        return [(torch.zeros(rows, H), torch.zeros(rows, H)) for _ in self.lstms]

    def step(self, z, action, state):
        x, state = torch.cat([z, action], 1), list(state)
        for i, lstm in enumerate(self.lstms):
            state[i] = lstm.step(x, *state[i])
            x = state[i][0]
        return self.dense(self.mixture, x), state


def controller(vector, z, h):
    n = L + H
    return torch.tanh(torch.cat([z, h], 1) @ vector[:n * A].reshape(n, A) + vector[n * A:])


def vision_loss(agent, frames, free_nats):
    mean, logvar = agent.encode(frames)
    reconstruction = ((agent.decode(agent.draw(mean, logvar)) - frames) ** 2).sum(1)
    divergence = torch.distributions.kl_divergence(torch.distributions.Normal(mean, torch.exp(logvar / 2)),
                                                   torch.distributions.Normal(0.0, 1.0)).sum(1)
    return (reconstruction + torch.clamp(divergence, min=free_nats * L)).mean(), divergence


def memory_loss(agent, windows):
    with torch.no_grad():
        draws = [agent.draw(*agent.encode(w["states"])) for w in windows]
    total, count = 0, 0
    for z, w in zip(draws, windows):
        state = agent.start(1)
        for t in range(len(w["actions"])):
            out, state = agent.step(z[t:t + 1], w["actions"][t:t + 1], state)
            logits, means, logs = out[0, :3 * L * K].reshape(3, L, K)
            mixture = torch.distributions.MixtureSameFamily(
                torch.distributions.Categorical(logits=logits), torch.distributions.Normal(means, torch.exp(logs)))
            total = total - mixture.log_prob(z[t + 1]).mean() + (out[0, -2] - w["rewards"][t]) ** 2 \
                + binary_cross_entropy_with_logits(out[0, -1], w["ends"][t])
            count += 1
    return total / count


@torch.no_grad()
def dream(agent, controllers, first, rollouts, length, temperature, gamma):
    rows = len(controllers) * rollouts
    for _ in range(rows):
        agent.random.next(1)  # which of the stored episodes to start from: there is one
    z = agent.draw(*[v.repeat(rows, 1) for v in agent.encode(first[None])])
    state, returns, factor = agent.start(rows), torch.zeros(rows), torch.ones(rows)
    for _ in range(length):
        action = torch.cat([controller(c, z[i * rollouts:(i + 1) * rollouts], state[-1][0][i * rollouts:(i + 1) * rollouts])
                            for i, c in enumerate(controllers)])
        out, state = agent.step(z, action, state)
        returns += factor * out[:, -2]
        factor = factor * (out[:, -1] <= 0) * gamma
        if factor.sum() == 0:
            break
        logits, means, logs = out[:, :3 * L * K].reshape(rows, 3, L, K).unbind(1)
        uniform = torch.tensor([[agent.random.next_double() for _ in range(L)] for _ in range(rows)])
        normal = agent.random.normals(rows, L)
        chosen = (torch.softmax(logits / temperature, -1).cumsum(-1) <= uniform[..., None]).sum(-1).clamp(max=K - 1)[..., None]
        z = (means.gather(2, chosen) + torch.exp(logs.gather(2, chosen)) * math.sqrt(temperature) * normal[..., None])[..., 0]
    return returns.reshape(len(controllers), rollouts).mean(1).tolist(), int((factor == 0).sum())


def case(seed, convolutional, layers, free_nats, limit):
    g = torch.Generator().manual_seed(seed + 100)
    size = 2 * 14 * 14 if convolutional else 5
    windows = []
    for n in (4, 2):
        windows.append({"states": torch.rand(n + 1, size, generator=g), "actions": 2 * torch.rand(n, A, generator=g) - 1,
                        "rewards": torch.randn(n, generator=g), "ends": torch.zeros(n)})
    windows[1]["ends"][-1] = 1
    agent = Agent(seed, convolutional, layers, DotNetRandom(SEED))
    initial = [flat(agent.encoder), flat(agent.decoder), flat(agent.memory)]
    vision = torch.optim.Adam(agent.encoder + agent.decoder, lr=0.003)
    memory = torch.optim.Adam(agent.memory, lr=0.01)
    losses, divergences, cut = [], [], 0
    frames = torch.cat([w["states"][:-1] for w in windows])
    for _ in range(3):
        loss, divergence = vision_loss(agent, frames, free_nats)
        vision.zero_grad()
        loss.backward()
        vision.step()
        losses.append(loss.item())
        divergences += divergence.tolist()
    for update in range(3):
        loss = memory_loss(agent, windows)
        memory.zero_grad()
        loss.backward()
        for p in agent.memory:
            cut += int((p.grad.abs() > limit).sum())
            p.grad.clamp_(-limit, limit)
        for group in memory.param_groups:
            group["lr"] = 0.01 * 0.5 ** update
        memory.step()
        losses.append(loss.item())
    controllers = torch.randn(2, (L + H + 1) * A, generator=g)
    dreams, ended = dream(agent, controllers, windows[0]["states"][0], 3, 5, 1.5, 0.9)
    actions, state, given = [], agent.start(1), controllers[0]
    with torch.no_grad():
        for observation in windows[0]["states"]:
            z = agent.encode(observation[None])[0]
            action = controller(given, z, state[-1][0])
            _, state = agent.step(z, action, state)
            actions.append(action[0])
    print(losses, "KL", [round(d, 3) for d in divergences], "cut", cut, "dreams", dreams, "ended", ended)
    return {"convolutional": convolutional, "layers": layers, "freeNats": free_nats, "maxGradientValue": limit, "initial": initial,
            "final": [flat(agent.encoder), flat(agent.decoder), flat(agent.memory)], "losses": losses,
            "windows": [{k: v.flatten().tolist() for k, v in w.items()} for w in windows],
            "controllers": controllers.tolist(), "dreams": dreams, "actions": torch.stack(actions).flatten().tolist()}


if __name__ == "__main__":
    fixture = {"torch": torch.__version__, "cases": [case(1, False, 2, 0.0, 1.0), case(2, True, 1, 0.15, 0.1)]}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                        "ReinforcementLearning", "ReferenceData", "world_models_reference.json")
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        json.dump(fixture, file)
        file.write("\n")
