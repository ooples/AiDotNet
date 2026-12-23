"""Reference fixture for MuZero: searches and training updates as Schrittwieser et al. (2020) and the pseudocode in the
paper's supplement define them, written in float64 PyTorch. No code was copied.

Fourteen transitions are stored: an episode that ends, one a time limit cuts, and one still running. Every second state
is searched first, so its transition carries visit counts and a value; the others are policy targets by their action alone,
and the network values them. Then the model is updated on prioritized batches. The fixture holds the starting weights, the
transitions, the search results, the losses, the priorities and the final weights, for categorical value and reward heads
(Appendix F) and for plain numbers with squared errors.

Random draws come from .NET's seeded System.Random (ported in sac_reference.py): one stream for the replay buffer, one for
the agent.

Writes tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/muzero_reference.json.
"""
import json
import math
import os

import torch

from deep_rl_reference import flat, forward, mlp, params
from sac_reference import DotNetRandom

torch.set_default_dtype(torch.float64)
S, A, LATENT, HIDDEN, COUNT = 3, 2, 4, 6, 14
SIMULATIONS, C1, C2, GAMMA = 12, 1.25, 19652.0, 0.9
UNROLL, HORIZON, BATCH, UPDATES, RATE, DECAY = 3, 2, 4, 4, 0.05, 1e-3
AGENT_SEED, REPLAY_SEED, FLOOR = 77, 5, 1e-6


def squash(x):
    return math.copysign(math.sqrt(abs(x) + 1) - 1, x) + 0.001 * x


def unsquash(y):
    return math.copysign(((math.sqrt(1 + 0.004 * (abs(y) + 1.001)) - 1) / 0.002) ** 2 - 1, y)


class Model:
    def __init__(self, gen, support):
        self.support, self.head = support, 2 * support + 1 if support else 1
        self.h = mlp(gen, [S, HIDDEN, LATENT])
        self.g = mlp(gen, [LATENT + A, HIDDEN, LATENT + self.head])
        self.f = mlp(gen, [LATENT, HIDDEN, A + self.head])

    def parameters(self):
        return params(self.h) + params(self.g) + params(self.f)

    @staticmethod
    def scale(x):
        low, high = x.min(-1, keepdim=True).values, x.max(-1, keepdim=True).values
        return (x - low) / (high - low + 1e-5)

    def start(self, observation):
        return self.scale(forward(self.h, observation))

    def step(self, hidden, action):
        out = forward(self.g, torch.cat([hidden, action], -1))
        return self.scale(out[..., :LATENT]), out[..., LATENT:]

    def judge(self, hidden):
        out = forward(self.f, hidden)
        return out[..., :A], out[..., A:]

    def number(self, output):
        if not self.support:
            return output.item()
        return unsquash((output.softmax(-1) * torch.arange(-self.support, self.support + 1)).sum().item())

    def value(self, observation):
        return self.number(self.judge(self.start(observation))[1])

    def target(self, x):
        if not self.support:
            return [x]
        row, y = [0.0] * self.head, max(-self.support, min(self.support, squash(x)))
        low = math.floor(y)
        row[low + self.support] += 1 - (y - low)
        if y > low:
            row[low + self.support + 1] += y - low
        return row

    def loss(self, output, target):
        target = torch.tensor(target)
        if self.support:
            return -(target * output.log_softmax(-1)).sum()
        return ((output - target) ** 2).sum()


class Edge:
    """An action of a state: its prior, the visits and summed value of the state it leads to, and that state."""

    def __init__(self, prior):
        self.prior, self.n, self.w, self.reward, self.hidden, self.edges = prior, 0, 0.0, 0.0, None, []

    def q(self):
        return self.reward + GAMMA * self.w / self.n


def search(model, observation):
    root, seen = Edge(1.0), []

    def open_edge(edge, hidden):
        logits, value = model.judge(hidden)
        edge.hidden, edge.edges = hidden, [Edge(p) for p in logits.softmax(-1).tolist()]
        return model.number(value)

    def score(parent, edge):
        u = edge.prior * math.sqrt(parent.n) / (1 + edge.n) * (C1 + math.log((parent.n + C2 + 1) / C2))
        if not edge.n:
            return u
        spread = max(seen) - min(seen)
        # The authors keep the smallest and largest value met at any time, not only those of today.
        return u + ((edge.q() - min(seen)) / spread if spread > 0 else edge.q())

    def simulate(edge):
        best = max(range(A), key=lambda a: (score(edge, edge.edges[a]), edge.edges[a].prior, -a))
        child = edge.edges[best]
        if child.hidden is None:
            hidden, reward = model.step(edge.hidden, torch.eye(A)[best])
            child.reward = model.number(reward)
            value = open_edge(child, hidden)
        else:
            value = simulate(child)
        child.n += 1
        child.w += value
        seen.append(child.q())
        return child.reward + GAMMA * value

    with torch.no_grad():
        open_edge(root, model.start(observation))
        for _ in range(SIMULATIONS):
            root.w += simulate(root)
            root.n += 1
    return [edge.n for edge in root.edges], root.w / root.n


def run(seed, support):
    gen = torch.Generator().manual_seed(seed)
    model = Model(gen, support)
    initial = flat(model.parameters())
    states = torch.randn(COUNT + 1, S, generator=gen)
    actions = torch.randint(0, A, (COUNT,), generator=gen).tolist()
    rewards = (torch.randn(COUNT, generator=gen) * 2).tolist()
    done, cut = [i == 4 for i in range(COUNT)], [i == 8 for i in range(COUNT)]
    agent, replay = DotNetRandom(AGENT_SEED), DotNetRandom(REPLAY_SEED)

    found = {}
    for i in range(0, COUNT, 2):
        found[i] = search(model, states[i])
        agent.next_double()  # The action is drawn from the visit counts.

    def value(i):
        """The value of state i when the transition from it was stored, or the network's."""
        return found[i][1] if i in found else model.value(states[i])

    def return_from(i):
        total, k = 0.0, 0
        while k < HORIZON:
            total += GAMMA ** k * rewards[i + k]
            k += 1
            if done[i + k - 1]:
                return total
            if cut[i + k - 1] or i + k == COUNT:
                return total + GAMMA ** k * model.value(states[i + k])
        return total + GAMMA ** k * value(i + k)

    optimizer = torch.optim.SGD(model.parameters(), lr=RATE, momentum=0.9, weight_decay=DECAY)
    priorities, losses = [1.0] * COUNT, []
    for _ in range(UPDATES):
        batch, everything = [], sum(priorities)
        for b in range(BATCH):
            mass, i = (b + replay.next_double()) * everything / BATCH, 0
            while i < COUNT - 1 and mass >= priorities[i]:
                mass -= priorities[i]
                i += 1
            batch.append(i)
        weights = [min(priorities) / priorities[i] for i in batch]
        total, errors = torch.zeros(()), []
        with torch.no_grad():
            targets = [[return_from(i + k) if all(not (done[j] or cut[j]) and j + 1 < COUNT for j in range(i, i + k)) else None
                        for k in range(UNROLL + 1)] for i in batch]
            errors = [abs(value(i) - targets[b][0]) + FLOOR for b, i in enumerate(batch)]
        for b, i in enumerate(batch):
            hidden, over = model.start(states[i]), False
            for k in range(UNROLL + 1):
                scale = weights[b] / BATCH / (1 if k == 0 else UNROLL)
                if k:
                    last = i + k - 1
                    lost = over or targets[b][k - 1] is None
                    action = agent.next(A) if lost else actions[last]
                    hidden, reward = model.step(hidden, torch.eye(A)[action])
                    ended = any(done[j] for j in range(i, min(i + k, COUNT)) if targets[b][min(j - i, UNROLL)] is not None)
                    if not lost or ended:
                        total = total + scale * model.loss(reward, model.target(0.0 if lost else rewards[last]))
                    over = lost
                logits, output = model.judge(hidden)
                known = targets[b][k] is not None
                if known:
                    j = i + k
                    visits = torch.tensor(found[j][0]) / SIMULATIONS if j in found else torch.eye(A)[actions[j]]
                    total = total - scale * (visits * logits.log_softmax(-1)).sum()
                if known or ended:
                    total = total + scale * model.loss(output, model.target(targets[b][k] if known else 0.0))
                if k:
                    hidden = 0.5 * hidden + 0.5 * hidden.detach()
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        losses.append(total.item())
        for i, error in zip(batch, errors):
            priorities[i] = error
    return {
        "support": support, "initial": initial, "states": flat([states]), "actions": actions, "rewards": rewards,
        "visits": [found[i][0] for i in sorted(found)], "values": [found[i][1] for i in sorted(found)],
        "losses": losses, "priorities": priorities, "final": flat(model.parameters()),
    }


def main():
    cases = {"categorical": run(1, 5), "scalar": run(2, 0)}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                        "ReinforcementLearning", "ReferenceData", "muzero_reference.json")
    with open(path, "w", newline="\n") as handle:
        json.dump(cases, handle)
        handle.write("\n")
    for name, case in cases.items():
        assert all(map(math.isfinite, case["losses"])), name
        print(name, case["losses"], case["visits"], case["priorities"])


if __name__ == "__main__":
    main()
