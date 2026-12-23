"""Reference fixture for Dreamer: updates of the world model, the actor and the value model, and two episodes of acting, as
Hafner et al. (2020) define them, written in float64 PyTorch. No code was copied.

The recurrent state-space model has TensorFlow's GRU, which the authors use: the reset gate acts after the recurrent weights.
All three losses are computed before any weight changes. The first case predicts discounts; the second does not, has free nats
that stop the KL divergence's gradient at times, and limits gradients to a small norm.

The updates use Adam as PyTorch writes it, with TensorFlow's epsilon of 1e-7. Random draws come from .NET's seeded
System.Random (ported in sac_reference.py), in the order in which the agent takes them.

Writes tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/dreamer_reference.json.
"""
import json
import math
import os

import torch
from torch.nn.functional import elu, softplus

from deep_rl_reference import flat, mlp, params
from sac_reference import DotNetRandom

torch.set_default_dtype(torch.float64)
S, A, DETER, STOCH, HIDDEN, STATE = 3, 2, 4, 2, 5, 6
BATCH, LENGTH, HORIZON, UPDATES, GAMMA, LAM, SEED = 3, 4, 3, 3, 0.9, 0.8, 77
RATES = (0.01, 0.004, 0.006)


def run(layers, x, last_elu=False):
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if last_elu or i < len(layers) - 1:
            x = elu(x)
    return x


class Agent:
    def __init__(self, seed, random):
        g = torch.Generator().manual_seed(seed)
        head = lambda out: mlp(g, [STATE, HIDDEN, HIDDEN, HIDDEN, out])
        self.encoder = mlp(g, [S, HIDDEN, HIDDEN, HIDDEN])
        self.transition = mlp(g, [STOCH + A, DETER])
        self.gru_input = mlp(g, [DETER, 3 * DETER])
        self.gru_state = mlp(g, [DETER, 3 * DETER])
        self.prior = mlp(g, [DETER, DETER, 2 * STOCH])
        self.posterior = mlp(g, [DETER + HIDDEN, DETER, 2 * STOCH])
        self.observation, self.reward, self.discount, self.actor, self.value = head(S), head(1), head(1), head(2 * A), head(1)
        self.networks = [self.encoder, self.transition, self.gru_input, self.gru_state, self.prior, self.posterior,
                         self.observation, self.reward, self.discount, self.actor, self.value]
        self.random = random

    @staticmethod
    def state(raw):
        return raw[:, :STOCH], softplus(raw[:, STOCH:]) + 0.1

    def imagine(self, z, action, h):
        x = run(self.transition, torch.cat([z, action], 1), last_elu=True)
        keep_x, reset_x, new_x = run(self.gru_input, x).chunk(3, 1)
        keep_h, reset_h, new_h = run(self.gru_state, h).chunk(3, 1)
        keep = torch.sigmoid(keep_x + keep_h)
        new = torch.tanh(new_x + torch.sigmoid(reset_x + reset_h) * new_h)
        h = keep * h + (1 - keep) * new
        return h, *self.state(run(self.prior, h))

    def infer(self, h, embedding):
        return self.state(run(self.posterior, torch.cat([h, embedding], 1)))

    def policy(self, state):
        raw = run(self.actor, state)
        return 5 * torch.tanh(raw[:, :A] / 5), softplus(raw[:, A:] + math.log(math.exp(5) - 1)) + 1e-4


def world_model(agent, data, discounted, free_nats, scales):
    states, actions, rewards, ends = data
    h, z, action = torch.zeros(BATCH, DETER), torch.zeros(BATCH, STOCH), torch.zeros(BATCH, A)
    features, divergences = [], []
    for t in range(LENGTH + 1):
        h, prior_mean, prior_std = agent.imagine(z, action if t == 0 else actions[:, t - 1], h)
        mean, std = agent.infer(h, run(agent.encoder, states[:, t], last_elu=True))
        z = mean + std * agent.random.normals(BATCH, STOCH)
        features.append(torch.cat([h, z], 1))
        divergences.append(torch.distributions.kl_divergence(
            torch.distributions.Normal(mean, std), torch.distributions.Normal(prior_mean, prior_std)).sum(1))
    features = torch.stack(features)
    reconstruction = 0.5 * ((run(agent.observation, features) - states.transpose(0, 1)) ** 2).sum(-1).mean()
    reward = 0.5 * ((run(agent.reward, features[1:])[..., 0] - rewards.T) ** 2).mean()
    divergence = torch.stack(divergences).mean()
    kl_scale, reward_scale, discount_scale = scales
    total = reconstruction + reward_scale * reward + kl_scale * torch.clamp(divergence, min=free_nats)
    if discounted:
        labels = GAMMA * (1 - ends.T)
        total = total + discount_scale * torch.nn.functional.binary_cross_entropy_with_logits(
            run(agent.discount, features[1:])[..., 0], labels)
    start = (features[:-1] if discounted else features).detach().reshape(-1, STATE)
    return total, start, divergence.item()


def behaviour(agent, start, discounted):
    rows, state, trajectory = len(start), start, [start]
    for _ in range(HORIZON):
        mean, std = agent.policy(state.detach())
        action = torch.tanh(mean + std * agent.random.normals(rows, A))
        h, prior_mean, prior_std = agent.imagine(state[:, DETER:], action, state[:, :DETER])
        state = torch.cat([h, prior_mean + prior_std * agent.random.normals(rows, STOCH)], 1)
        trajectory.append(state)
    states = torch.stack(trajectory)
    reward, value = run(agent.reward, states)[..., 0], run(agent.value, states)[..., 0]
    discount = torch.sigmoid(run(agent.discount, states)[..., 0]) if discounted else torch.full_like(reward, GAMMA)
    returns = [value[HORIZON]]
    for k in reversed(range(HORIZON)):
        returns.insert(0, reward[k] + discount[k] * ((1 - LAM) * value[k + 1] + LAM * returns[0]))
    returns = torch.stack(returns)
    weights = torch.cat([torch.ones(1, rows), torch.cumprod(discount[:-1], 0)]).detach()
    predicted = run(agent.value, states[:-1].detach())[..., 0]
    value_loss = 0.5 * (weights[:-1] * (predicted - returns[:-1].detach()) ** 2).mean()
    return -(weights * returns).mean(), value_loss


def act(agent, observations, explore):
    h, z, action, actions = torch.zeros(1, DETER), torch.zeros(1, STOCH), torch.zeros(1, A), []
    with torch.no_grad():
        for observation in observations:
            h, _, _ = agent.imagine(z, action, h)
            mean, std = agent.infer(h, run(agent.encoder, observation[None], last_elu=True))
            z = mean + std * agent.random.normals(1, STOCH) if explore else mean
            action = torch.tanh(agent.policy(torch.cat([h, z], 1))[0])
            if explore:
                action = (action + 0.3 * agent.random.normals(1, A)).clamp(-1, 1)
            actions.append(action[0])
    return torch.stack(actions).flatten().tolist()


def case(seed, discounted, free_nats, limit, scales):
    g = torch.Generator().manual_seed(seed + 100)
    states = torch.randn(UPDATES, BATCH, LENGTH + 1, S, generator=g)
    actions = 2 * torch.rand(UPDATES, BATCH, LENGTH, A, generator=g) - 1
    rewards = torch.randn(UPDATES, BATCH, LENGTH, generator=g)
    ends = torch.zeros(UPDATES, BATCH, LENGTH)
    ends[:, 1, -1] = 1  # the second sequence of every batch reaches the end of its episode
    agent = Agent(seed, DotNetRandom(SEED))
    initial = [flat(params(network)) for network in agent.networks]
    model = [p for network in agent.networks[:9 if discounted else 8] for p in params(network)]
    groups = [model, params(agent.actor), params(agent.value)]
    optimizers = [torch.optim.Adam(group, lr=rate, eps=1e-7) for group, rate in zip(groups, RATES)]
    losses, norms, divergences = [], [], []
    for u in range(UPDATES):
        model_loss, start, divergence = world_model(agent, (states[u], actions[u], rewards[u], ends[u]), discounted, free_nats, scales)
        actor_loss, value_loss = behaviour(agent, start, discounted)
        gradients = [torch.autograd.grad(loss, group, retain_graph=True, allow_unused=True)
                     for loss, group in zip((model_loss, actor_loss, value_loss), groups)]
        for group, values, optimizer in zip(groups, gradients, optimizers):
            for p, value in zip(group, values):
                p.grad = torch.zeros_like(p) if value is None else value
            norm = math.sqrt(sum((p.grad ** 2).sum().item() for p in group))
            norms.append(norm)
            if norm > limit:
                for p in group:
                    p.grad *= limit / norm
            optimizer.step()
        losses.append((model_loss + actor_loss + value_loss).item())
        divergences.append(divergence)
    observations = torch.randn(4, S, generator=g)
    return {
        "discounted": discounted, "freeNats": free_nats, "maxGradientNorm": limit, "scales": scales, "initial": initial,
        "final": [flat(params(network)) for network in agent.networks], "losses": losses, "gradientNorms": norms,
        "divergences": divergences, "states": states.flatten().tolist(), "actions": actions.flatten().tolist(),
        "rewards": rewards.flatten().tolist(), "ends": ends.flatten().tolist(), "observations": observations.flatten().tolist(),
        "evaluationActions": act(agent, observations, False), "explorationActions": act(agent, observations, True),
    }


if __name__ == "__main__":
    fixture = {"torch": torch.__version__, "cases": [
        case(1, True, 0.0, 100.0, (0.7, 1.5, 3.0)), case(2, False, 0.35, 0.2, (1.0, 1.0, 0.0))]}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                        "ReinforcementLearning", "ReferenceData", "dreamer_reference.json")
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        json.dump(fixture, file)
        file.write("\n")
    for c in fixture["cases"]:
        print(c["losses"], c["gradientNorms"], c["divergences"])
