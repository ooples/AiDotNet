"""Reference fixture for the replay-based RL agents: training steps of DQN, Double DQN, Dueling DQN, Rainbow, DDPG, TD3,
SAC, CQL and IQL as their papers and their authors' code define them, written in float64 PyTorch.

Each case stores some transitions, then alternates one new transition with one update. The fixture holds the starting
weights, the transitions, the losses and the final weights. Written from the papers and the published settings; no code
was copied:
  DQN       Mnih et al. 2015: squared error clipped to a slope of 1 and summed over the batch; centered RMSProp with
            decay 0.95 and 0.01 under the root.
  Double    van Hasselt et al. 2016: the online network picks the action the target network values.
  Dueling   Wang et al. 2016: V + A - mean A, the gradient into the shared layers times 1/sqrt(2), norm clipped to 10.
  Rainbow   Hessel et al. 2018: 3-step returns, 51 atoms, noisy streams (Fortunato et al. 2018), prioritized replay
            by KL divergence (Schaul et al. 2016), Adam with epsilon 1.5e-4.
  DDPG      Lillicrap et al. 2016: the action enters the critic after its first layer; L2 decay on the critic.
  TD3       Fujimoto et al. 2018: smoothed target actions, two critics, the actor and the targets every second update.
  SAC       Haarnoja et al. 2018: two critics, the actor through their minimum, Adam on log alpha.
  CQL       Kumar et al. 2020: CQL(H) with uniform, current and next proposals, optionally with the Lagrange multiplier.
  IQL       Kostrikov et al. 2022: expectile value loss, advantage-weighted policy, state-independent log std.

Random draws come from .NET's seeded System.Random (ported in sac_reference.py): one stream per replay buffer, one per
agent, and one per noisy layer.

Verifies tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/deep_rl_reference.json.
Pass --write to replace it with the regenerated cases.
"""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch

from sac_reference import DotNetRandom

torch.set_default_dtype(torch.float64)
S, A, FILL, STEPS, BATCH, GAMMA = 3, 2, 6, 5, 4, 0.9
AGENT_SEED, REPLAY_SEED, ONLINE_NOISE_SEED, TARGET_NOISE_SEED = 77, 5, 11, 12


def linear(gen, fan_in, fan_out):
    return [(torch.randn(fan_in, fan_out, generator=gen) * 0.5).requires_grad_(),
            (torch.randn(fan_out, generator=gen) * 0.1).requires_grad_()]


def mlp(gen, sizes):
    return [linear(gen, i, o) for i, o in zip(sizes[:-1], sizes[1:])]


def forward(layers, x, output=lambda y: y):
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        x = torch.relu(x) if i < len(layers) - 1 else output(x)
    return x


def params(layers):
    return [p for layer in layers for p in layer]


def flat(tensors):
    return [v for t in tensors for v in t.detach().flatten().tolist()]


def copy_of(layers):
    return [[p.detach().clone().requires_grad_() for p in layer] for layer in layers]


def follow(online, target, tau):
    with torch.no_grad():
        for o, t in zip(online, target):
            t.copy_(tau * o + (1 - tau) * t)


def step(loss, optimizer, parameters, clip=None):
    for p, g in zip(parameters, torch.autograd.grad(loss, parameters)):
        p.grad = g
    if clip:
        norm = torch.sqrt(sum((p.grad ** 2).sum() for p in parameters))
        if norm > clip:
            for p in parameters:
                p.grad *= clip / norm
    optimizer.step()


def adam(parameters, lr, eps=1e-8, decay=0.0):
    return torch.optim.Adam(parameters, lr=lr, eps=eps, weight_decay=decay)


class CenteredRmsProp:
    """The optimizer of the DQN authors' code."""

    def __init__(self, parameters, lr):
        self.parameters, self.lr = parameters, lr
        self.mean = [torch.zeros_like(p) for p in parameters]
        self.square = [torch.zeros_like(p) for p in parameters]

    def step(self):
        with torch.no_grad():
            for p, m, s in zip(self.parameters, self.mean, self.square):
                m.mul_(0.95).add_(0.05 * p.grad)
                s.mul_(0.95).add_(0.05 * p.grad ** 2)
                p.sub_(self.lr * p.grad / torch.sqrt(s - m ** 2 + 0.01))


def transitions(gen, discrete):
    n = FILL + STEPS
    actions = (torch.nn.functional.one_hot(torch.randint(0, A, (n,), generator=gen), A).to(torch.float64) if discrete
               else torch.tanh(torch.randn(n, A, generator=gen)))
    done = torch.tensor([i == 3 for i in range(n)])
    return (torch.randn(n, S, generator=gen), actions, torch.randn(n, generator=gen) * 2, torch.randn(n, S, generator=gen), done)


class AgentRandom(DotNetRandom):
    """Match RLTensorOps.NormalRandom's MathHelper.GetNormalRandom transform.

    FinancialSAC uses the other Box-Muller output. Here both uniforms are
    complemented and the angle uses sine, with two draws per action coordinate.
    """

    def standard_normal(self):
        u1 = 1.0 - self.next_double()
        u2 = 1.0 - self.next_double()
        return math.sqrt(-2.0 * math.log(u1)) * math.sin(2.0 * math.pi * u2)


class Case:
    def __init__(self, name, seed, discrete):
        self.name, self.gen = name, torch.Generator().manual_seed(seed)
        self.data = transitions(self.gen, discrete)
        self.random, self.replay = AgentRandom(AGENT_SEED), DotNetRandom(REPLAY_SEED)
        self.initial, self.losses = {}, []

    def batches(self):
        for k in range(STEPS):
            stored = FILL + k + 1
            rows = torch.tensor([self.replay.next(stored) for _ in range(BATCH)])
            s, a, r, n, d = (x[rows] for x in self.data)
            yield stored, s, a, r, n, GAMMA * (~d).to(torch.float64)

    def start(self, **networks):
        self.networks = networks
        self.initial = {k: flat(v) for k, v in networks.items()}

    def result(self, **extra):
        s, a, r, n, d = self.data
        return {"states": flat([s]), "actions": flat([a]), "rewards": flat([r]), "next_states": flat([n]), "dones": d.tolist(),
                "initial": self.initial, "losses": self.losses, "final": {k: flat(v) for k, v in self.networks.items()}, **extra}


def clipped_error_sum(error):
    return torch.where(error.abs() < 1, 0.5 * error ** 2, error.abs() - 0.5).sum()


def q_learning(name, double):
    case = Case(name, 1, True)
    online = mlp(case.gen, [S, 8, A])
    target = copy_of(mlp(case.gen, [S, 8, A]))
    case.start(online=params(online), target=params(target))
    optimizer = CenteredRmsProp(params(online), 0.01)
    for stored, s, a, r, n, g in case.batches():
        with torch.no_grad():
            values = forward(target, n)
            chosen = (forward(online, n) if double else values).argmax(1, keepdim=True)
            y = r + g * values.gather(1, chosen)[:, 0]
        loss = clipped_error_sum((forward(online, s) * a).sum(1) - y)
        step(loss, optimizer, params(online))
        case.losses.append(loss.item())
        if stored % 2 == 0:
            follow(params(online), params(target), 1.0)
    return case.result()


class Dueling:
    """Shared ReLU layer, then a value and an advantage stream with one hidden layer each, optionally noisy."""

    def __init__(self, gen, atoms, sigma, noise_seed):
        self.shared, self.atoms = linear(gen, S, 6), atoms
        self.streams = [linear(gen, 6, 5), linear(gen, 5, atoms), linear(gen, 6, 4), linear(gen, 4, A * atoms)]
        self.noise = [] if sigma is None else [
            [torch.full_like(w, sigma / math.sqrt(w.shape[0])).requires_grad_(),
             torch.full_like(b, sigma / math.sqrt(w.shape[0])).requires_grad_()] for w, b in self.streams]
        self.random = DotNetRandom(noise_seed)

    def parameters(self):
        vh, v, ah, a = self.streams
        # The order in which the C# layer declares its tensors.
        return self.shared + v + a + [vh[0], vh[1], ah[0], ah[1]] + [n[0] for n in self.noise] + [n[1] for n in self.noise]

    def draw(self, count):
        out = []
        for _ in range(count):
            u1, u2 = self.random.next_double(), self.random.next_double()
            x = math.sqrt(-2 * math.log(max(u1, 5e-324))) * math.sin(2 * math.pi * u2)
            out.append(math.copysign(math.sqrt(abs(x)), x))
        return torch.tensor(out)

    def layer(self, index, x):
        w, b = self.streams[index]
        if self.noise:
            before, after = self.draw(w.shape[0]), self.draw(w.shape[1])
            w = w + self.noise[index][0] * torch.outer(before, after)
            b = b + self.noise[index][1] * after
        return x @ w + b

    def __call__(self, x):
        x = torch.relu(x @ self.shared[0] + self.shared[1])
        scale = 1 / math.sqrt(2)
        x = x * scale + (x * (1 - scale)).detach()
        value = self.layer(1, torch.relu(self.layer(0, x)))[:, None, :]
        advantage = self.layer(3, torch.relu(self.layer(2, x))).reshape(-1, A, self.atoms)
        return value + advantage - advantage.mean(1, keepdim=True)


def dueling():
    case = Case("dueling", 2, True)
    online, target = Dueling(case.gen, 1, None, 0), Dueling(case.gen, 1, None, 0)
    case.start(online=online.parameters(), target=target.parameters())
    optimizer = CenteredRmsProp(online.parameters(), 0.01)
    for stored, s, a, r, n, g in case.batches():
        with torch.no_grad():
            y = r + g * target(n)[..., 0].gather(1, online(n)[..., 0].argmax(1, keepdim=True))[:, 0]
        loss = clipped_error_sum((online(s)[..., 0] * a).sum(1) - y)
        step(loss, optimizer, online.parameters(), clip=10.0)
        case.losses.append(loss.item())
        if stored % 2 == 0:
            follow(online.parameters(), target.parameters(), 1.0)
    return case.result()


def rainbow():
    atoms, low, high, steps, alpha, beta0, beta_steps, floor = 11, -4.0, 4.0, 2, 0.5, 0.4, 100, 1e-6
    case = Case("rainbow", 3, True)
    online, target = Dueling(case.gen, atoms, 0.5, ONLINE_NOISE_SEED), Dueling(case.gen, atoms, 0.5, TARGET_NOISE_SEED)
    case.start(online=online.parameters(), target=target.parameters())
    optimizer = adam(online.parameters(), 0.01, eps=1.5e-4)
    support = torch.linspace(low, high, atoms)
    s, a, r, n, d = case.data
    replay, priorities, pending = [], [], []

    def add(i):
        pending.append(i)
        while pending and (len(pending) >= steps or d[i]):
            total = sum(GAMMA ** k * r[j] for k, j in enumerate(pending))
            replay.append((s[pending[0]], a[pending[0]], total, n[i], 0.0 if d[i] else GAMMA ** len(pending)))
            priorities.append(max([1.0] + case.seen))
            pending.pop(0)

    case.seen = []
    for i in range(FILL):
        add(i)
    for k in range(STEPS):
        add(FILL + k)
        env_steps = FILL + k + 1
        mass = [p ** alpha for p in priorities]
        total = sum(mass)
        rows = []
        for i in range(BATCH):
            u, j = (i + case.replay.next_double()) * total / BATCH, 0
            while j < len(mass) - 1 and u >= mass[j]:
                u -= mass[j]
                j += 1
            rows.append(j)
        beta = beta0 + (1 - beta0) * min(1.0, env_steps / beta_steps)
        weights = torch.tensor([(mass[j] / min(mass)) ** -beta for j in rows])
        bs, ba, br, bn, bg = (torch.stack([torch.as_tensor(replay[j][c]) for j in rows]) for c in range(5))
        with torch.no_grad():
            chosen = (online(bn).softmax(2) * support).sum(2).argmax(1)
            next_p = target(bn).softmax(2)[torch.arange(BATCH), chosen]
            position = ((br[:, None] + bg[:, None] * support).clamp(low, high) - low) / (high - low) * (atoms - 1)
            lower = position.floor()
            projected = torch.zeros(BATCH, atoms)
            projected.scatter_add_(1, lower.long(), next_p * (1 - (position - lower)))
            projected.scatter_add_(1, (lower + 1).clamp(max=atoms - 1).long(), next_p * (position - lower))
            taken = ba.argmax(1)
            current = online(bs).softmax(2)[torch.arange(BATCH), taken]
            kl = (projected * (projected.clamp(min=1e-38).log() - current.clamp(min=1e-38).log())).sum(1).clamp(min=0)
        logp = online(bs).log_softmax(2)[torch.arange(BATCH), taken]
        loss = -(weights[:, None] * projected * logp).sum() / BATCH
        step(loss, optimizer, online.parameters(), clip=10.0)
        case.losses.append(loss.item())
        for j, value in zip(rows, kl.tolist()):
            priorities[j] = value + floor
            case.seen.append(value + floor)
        if env_steps % 2 == 0:
            follow(online.parameters(), target.parameters(), 1.0)
    return case.result()


def mean_square(x, y):
    return ((x - y) ** 2).mean()


def ddpg():
    case, tau = Case("ddpg", 4, False), 0.1
    make_critic = lambda: [linear(case.gen, S, 6), linear(case.gen, 6 + A, 5), linear(case.gen, 5, 1)]

    def q(layers, s, a):
        first = torch.relu(s @ layers[0][0] + layers[0][1])
        return forward(layers[1:], torch.cat([first, a], 1))[:, 0]

    actor, critic = mlp(case.gen, [S, 6, 5, A]), make_critic()
    target_actor, target_critic = copy_of(actor), copy_of(critic)
    case.start(actor=params(actor), critic=params(critic), target_actor=params(target_actor), target_critic=params(target_critic))
    actor_optimizer, critic_optimizer = adam(params(actor), 0.001), adam(params(critic), 0.01, decay=0.01)
    for _, s, a, r, n, g in case.batches():
        with torch.no_grad():
            y = r + g * q(target_critic, n, forward(target_actor, n, torch.tanh))
        critic_loss = mean_square(q(critic, s, a), y)
        step(critic_loss, critic_optimizer, params(critic))
        actor_loss = -q(critic, s, forward(actor, s, torch.tanh)).mean()
        step(actor_loss, actor_optimizer, params(actor))
        case.losses.append((critic_loss + actor_loss).item())
        follow(params(actor), params(target_actor), tau)
        follow(params(critic), params(target_critic), tau)
    return case.result()


def value_of(critic, s, a):
    return forward(critic, torch.cat([s, a], 1))[:, 0]


def td3():
    case, tau = Case("td3", 5, False), 0.1
    actor, c1, c2 = mlp(case.gen, [S, 6, A]), mlp(case.gen, [S + A, 6, 1]), mlp(case.gen, [S + A, 6, 1])
    ta, t1, t2 = copy_of(actor), copy_of(c1), copy_of(c2)
    case.start(actor=params(actor), critic1=params(c1), critic2=params(c2),
               target_actor=params(ta), target_critic1=params(t1), target_critic2=params(t2))
    oa, o1, o2 = adam(params(actor), 0.001), adam(params(c1), 0.01), adam(params(c2), 0.01)
    for update, (_, s, a, r, n, g) in enumerate(case.batches(), 1):
        with torch.no_grad():
            noise = (case.random.normals(BATCH, A) * 0.2).clamp(-0.5, 0.5)
            next_a = (forward(ta, n, torch.tanh) + noise).clamp(-1, 1)
            y = r + g * torch.minimum(value_of(t1, n, next_a), value_of(t2, n, next_a))
        l1, l2 = mean_square(value_of(c1, s, a), y), mean_square(value_of(c2, s, a), y)
        step(l1, o1, params(c1))
        step(l2, o2, params(c2))
        case.losses.append((l1 + l2).item())
        if update % 2 == 0:
            step(-value_of(c1, s, forward(actor, s, torch.tanh)).mean(), oa, params(actor))
            for o, t in ((c1, t1), (c2, t2), (actor, ta)):
                follow(params(o), params(t), tau)
    return case.result()


def squashed(output, noise, low):
    mean, log_std = output[:, :A], output[:, A:].clamp(low, 2)
    raw = mean + log_std.exp() * noise
    return torch.tanh(raw), squashed_log_prob(mean, log_std, raw)


def squashed_log_prob(mean, log_std, raw):
    normal = -0.5 * ((raw - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
    return (normal - 2 * (math.log(2) - raw - torch.nn.functional.softplus(-2 * raw))).sum(1)


class LogScalar:
    def __init__(self, start, lr):
        self.value = torch.tensor([math.log(start)]).requires_grad_()
        self.optimizer = adam([self.value], lr)

    def __call__(self):
        return math.exp(self.value.item())

    def descend(self, gradient):
        self.value.grad = torch.tensor([gradient])
        self.optimizer.step()


def sac():
    case, tau = Case("sac", 6, False), 0.1
    actor, c1, c2 = mlp(case.gen, [S, 6, 2 * A]), mlp(case.gen, [S + A, 6, 1]), mlp(case.gen, [S + A, 6, 1])
    t1, t2 = copy_of(c1), copy_of(c2)
    case.start(actor=params(actor), critic1=params(c1), critic2=params(c2), target_critic1=params(t1), target_critic2=params(t2))
    oa, o1, o2, alpha = adam(params(actor), 0.001), adam(params(c1), 0.01), adam(params(c2), 0.01), LogScalar(0.5, 0.01)
    for _, s, a, r, n, g in case.batches():
        weight = alpha()
        with torch.no_grad():
            next_a, next_log = squashed(forward(actor, n), case.random.normals(BATCH, A), -20)
            y = r + g * (torch.minimum(value_of(t1, n, next_a), value_of(t2, n, next_a)) - weight * next_log)
        l1, l2 = mean_square(value_of(c1, s, a), y), mean_square(value_of(c2, s, a), y)
        step(l1, o1, params(c1))
        step(l2, o2, params(c2))
        action, log_prob = squashed(forward(actor, s), case.random.normals(BATCH, A), -20)
        actor_loss = (weight * log_prob - torch.minimum(value_of(c1, s, action), value_of(c2, s, action))).mean()
        step(actor_loss, oa, params(actor))
        alpha.descend(-(log_prob.mean().item() - A))
        case.losses.append(((l1 + l2) / 2 + actor_loss).item())
        follow(params(c1), params(t1), tau)
        follow(params(c2), params(t2), tau)
    return case.result(alpha=alpha())


def cql(lagrange):
    case, tau, each, weight, gap = Case("cql", 7, False), 0.1, 3, 5.0, 1.0
    actor, c1, c2 = mlp(case.gen, [S, 6, 2 * A]), mlp(case.gen, [S + A, 6, 1]), mlp(case.gen, [S + A, 6, 1])
    t1, t2 = copy_of(c1), copy_of(c2)
    case.start(actor=params(actor), critic1=params(c1), critic2=params(c2), target_critic1=params(t1), target_critic2=params(t2))
    oa, o1, o2 = adam(params(actor), 0.001), adam(params(c1), 0.01), adam(params(c2), 0.01)
    alpha, multiplier = LogScalar(0.5, 0.01), LogScalar(1.0, 0.01)
    for update, (_, s, a, r, n, g) in enumerate(case.batches()):
        noise = case.random.normals(BATCH, A)
        with torch.no_grad():
            alpha.descend(-(squashed(forward(actor, s), noise, -5)[1].mean().item() - A))
            next_a, _ = squashed(forward(actor, n), case.random.normals(BATCH, A), -5)
            y = r + g * torch.minimum(value_of(t1, n, next_a), value_of(t2, n, next_a))
            uniform = torch.tensor([case.random.next_double() * 2 - 1 for _ in range(BATCH * each * A)]).reshape(BATCH, each, A)
            here = squashed(forward(actor, s).repeat_interleave(each, 0), case.random.normals(BATCH * each, A), -5)
            there = squashed(forward(actor, n).repeat_interleave(each, 0), case.random.normals(BATCH * each, A), -5)
        proposals = torch.cat([uniform, here[0].reshape(BATCH, each, A), there[0].reshape(BATCH, each, A)], 1)
        log_density = torch.cat([torch.full((BATCH, each), -A * math.log(2)), here[1].reshape(BATCH, each), there[1].reshape(BATCH, each)], 1)

        action, log_prob = squashed(forward(actor, s), noise, -5)
        if update < 2:
            output, clipped = forward(actor, s), a.clamp(-1 + 1e-6, 1 - 1e-6)
            value = squashed_log_prob(output[:, :A], output[:, A:].clamp(-5, 2), 0.5 * (torch.log(1 + clipped) - torch.log(1 - clipped)))
        else:
            value = torch.minimum(value_of(c1, s, action), value_of(c2, s, action))
        actor_loss = (alpha() * log_prob - value).mean()
        step(actor_loss, oa, params(actor))

        def conservative(critic):
            q = value_of(critic, s.repeat_interleave(3 * each, 0), proposals.reshape(-1, A)).reshape(BATCH, -1)
            return (torch.logsumexp(q - log_density, 1) - value_of(critic, s, a)).mean()

        scale = min(multiplier(), 1e6) if lagrange else 1.0
        g1, g2 = conservative(c1), conservative(c2)
        if lagrange:
            multiplier.descend(-scale * (0.5 * weight * (g1 + g2).item() - gap))
        l1 = mean_square(value_of(c1, s, a), y) + scale * weight * g1
        l2 = mean_square(value_of(c2, s, a), y) + scale * weight * g2
        step(l1, o1, params(c1))
        step(l2, o2, params(c2))
        case.losses.append((l1 + l2 + actor_loss).item())
        follow(params(c1), params(t1), tau)
        follow(params(c2), params(t2), tau)
    return case.result(alpha=alpha(), multiplier=multiplier())


def iql():
    case, tau, expectile, beta, decay = Case("iql", 8, False), 0.1, 0.7, 3.0, 10
    actor, log_std = mlp(case.gen, [S, 6, A]), torch.tensor([[-0.3, 0.2]]).requires_grad_()
    value, c1, c2 = mlp(case.gen, [S, 6, 1]), mlp(case.gen, [S + A, 6, 1]), mlp(case.gen, [S + A, 6, 1])
    t1, t2 = copy_of(c1), copy_of(c2)
    case.start(actor=params(actor) + [log_std], value=params(value), critic1=params(c1), critic2=params(c2),
               target_critic1=params(t1), target_critic2=params(t2))
    oa, ov, o1, o2 = adam(params(actor) + [log_std], 0.001), adam(params(value), 0.01), adam(params(c1), 0.01), adam(params(c2), 0.01)
    for update, (_, s, a, r, n, g) in enumerate(case.batches()):
        with torch.no_grad():
            q = torch.minimum(value_of(t1, s, a), value_of(t2, s, a))
        difference = q - forward(value, s)[:, 0]
        value_loss = (torch.where(difference > 0, expectile, 1 - expectile) * difference ** 2).mean()
        step(value_loss, ov, params(value))
        with torch.no_grad():
            weights = (beta * (q - forward(value, s)[:, 0])).exp().clamp(max=100)
        spread = log_std.clamp(-5, 2)
        log_prob = (-0.5 * ((a - forward(actor, s, torch.tanh)) / spread.exp()) ** 2 - spread - 0.5 * math.log(2 * math.pi)).sum(1)
        policy_loss = -(weights * log_prob).mean()
        oa.param_groups[0]["lr"] = 0.001 * 0.5 * (1 + math.cos(math.pi * update / decay))
        step(policy_loss, oa, params(actor) + [log_std])
        with torch.no_grad():
            y = r + g * forward(value, n)[:, 0]
        l1, l2 = mean_square(value_of(c1, s, a), y), mean_square(value_of(c2, s, a), y)
        step(l1, o1, params(c1))
        step(l2, o2, params(c2))
        case.losses.append((value_loss + policy_loss + l1 + l2).item())
        follow(params(c1), params(t1), tau)
        follow(params(c2), params(t2), tau)
    return case.result()


def write_fixture(path, cases):
    """Publish only a complete JSON fixture, even if serialization is interrupted."""
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=os.path.dirname(path), delete=False
    )
    try:
        with temporary:
            json.dump(cases, temporary, allow_nan=False)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def verify_fixture(actual, expected, name="fixture"):
    """Check the full JSON structure and allow only float64 rounding differences."""
    if type(actual) is not type(expected):
        raise ValueError(f"{name}: expected {type(expected).__name__}, got {type(actual).__name__}")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{name}: different keys {sorted(actual.keys() ^ expected.keys())}")
        for key, value in expected.items():
            verify_fixture(actual[key], value, f"{name}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{name}: expected {len(expected)} values, got {len(actual)}")
        for i, value in enumerate(expected):
            verify_fixture(actual[i], value, f"{name}[{i}]")
    elif isinstance(expected, float):
        if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{name}: expected {expected}, got {actual}")
    elif actual != expected:
        raise ValueError(f"{name}: expected {expected}, got {actual}")


def main():
    parser = argparse.ArgumentParser(description="Verify the deep RL reference fixture.", allow_abbrev=False)
    parser.add_argument("--write", action="store_true", help="Replace the fixture with the regenerated cases.")
    args = parser.parse_args()
    cases = {"dqn": q_learning("dqn", False), "double": q_learning("double", True), "dueling": dueling(), "rainbow": rainbow(),
             "ddpg": ddpg(), "td3": td3(), "sac": sac(), "cql": cql(False), "cql_lagrange": cql(True), "iql": iql()}
    path = (Path(__file__).resolve().parents[2] / "tests" / "AiDotNet.Tests" / "ReinforcementLearning"
            / "ReferenceData" / "deep_rl_reference.json")
    if args.write:
        write_fixture(path, cases)
        print(f"Wrote {len(cases)} cases to {path}")
    else:
        try:
            verify_fixture(cases, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            print(f"Verification failed for {path}: {error}", file=sys.stderr)
            return 1
        print(f"Verified {len(cases)} cases in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
