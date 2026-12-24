"""Reference fixture for the policy gradient agents: two updates of PPO, A2C, A3C and REINFORCE as their papers define
them, written in float64 PyTorch.

Each case collects a rollout, trains on it, and repeats that with the new weights. The fixture holds the starting
weights, the transitions, the losses and the final weights. Written from the papers and the published settings; no code
was copied:
  PPO        Schulman et al. 2017: clipped surrogate, generalized advantage estimation (Schulman et al. 2016), shuffled
             minibatches; one Adam step (epsilon 1e-5) on policy, entropy and value loss, their common gradient norm
             bounded, advantages normalized per minibatch. "ppo_continuous" adds OpenAI Baselines' clipped value loss.
  A2C, A3C   Mnih et al. 2016: n-step returns, RMSProp with decay 0.99. "a2c_separate" trains the value network with its
             own optimizer; "a3c" is one worker, whose rollout ends with the episode.
  REINFORCE  Williams 1992: the discounted return of a whole episode, summed over its steps, with Adam.
             "reinforce_episodes" makes one update from three episodes: their sums are averaged, the sample mean over
             episodes that estimates the gradient of the expected return.

Writes tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/on_policy_reference.json.
"""
import json
import math
import os

import torch

from deep_rl_reference import A, AGENT_SEED, GAMMA, S, adam, flat, mlp, params
from sac_reference import DotNetRandom

STEPS = 8


def tanh_mlp(layers, x):
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i < len(layers) - 1:
            x = torch.tanh(x)
    return x


def step(losses, optimizers, groups, bound):
    for loss, optimizer, group in zip(losses, optimizers, groups):
        gradients = torch.autograd.grad(loss, group)
        norm = torch.sqrt(sum((g ** 2).sum() for g in gradients))
        scale = bound / norm if bound and norm > bound else 1.0
        for p, g in zip(group, gradients):
            p.grad = g * scale
        optimizer.step()


def case(name, seed, continuous=False, rollout=STEPS, lam=1.0, entropy=0.0, bound=0.5, normalize=False, rate=0.01,
         value_rate=None, epochs=1, minibatch=None, clip=None, value_clip=None, baseline=True, total=False, rms=False, eps=1e-5,
         ends=(2, 7), cut=(4,)):
    gen, shuffle = torch.Generator().manual_seed(seed), DotNetRandom(AGENT_SEED)
    policy, value = mlp(gen, [S, 6, A]), mlp(gen, [S, 5, 1])
    log_std = (torch.randn(1, A, generator=gen) * 0.3).requires_grad_()
    n = 2 * rollout
    states, following = torch.randn(n, S, generator=gen), torch.randn(n, S, generator=gen)
    rewards = torch.randn(n, generator=gen)
    actions = (torch.randn(n, A, generator=gen) if continuous
               else torch.nn.functional.one_hot(torch.randint(0, A, (n,), generator=gen), A).to(torch.float64))
    done = torch.tensor([i % STEPS in ends for i in range(n)])
    truncated = torch.tensor([i % STEPS in cut for i in range(n)])
    policy_parameters = params(policy) + ([log_std] if continuous else [])
    value_parameters = params(value) if baseline else []
    initial = {"policy": flat(policy_parameters), "value": flat(value_parameters)}

    def optimizer(group, lr):
        return torch.optim.RMSprop(group, lr=lr, alpha=0.99, eps=1e-5) if rms else adam(group, lr, eps=eps)

    separate = value_rate is not None
    groups = [policy_parameters, value_parameters] if separate else [policy_parameters + value_parameters]
    optimizers = [optimizer(groups[0], rate)] + ([optimizer(groups[1], value_rate)] if separate else [])

    def log_probability(s, a):
        output = tanh_mlp(policy, s)
        if continuous:
            distribution = torch.distributions.Normal(output, log_std.exp().expand_as(output))
            return distribution.log_prob(a).sum(1), distribution.entropy().sum(1)
        distribution = torch.distributions.Categorical(logits=output)
        return distribution.log_prob(a.argmax(1)), distribution.entropy()

    losses = []
    for start in range(0, n, rollout):
        rows = slice(start, start + rollout)
        s, a, r, f, d, t = states[rows], actions[rows], rewards[rows], following[rows], done[rows], truncated[rows]
        with torch.no_grad():
            old_log = log_probability(s, a)[0]
            v = tanh_mlp(value, s)[:, 0] if baseline else torch.zeros(rollout)
            v_next = tanh_mlp(value, f)[:, 0] * (~d) if baseline else torch.zeros(rollout)
            advantage, chain = torch.zeros(rollout), 0.0
            for i in reversed(range(rollout)):
                if d[i] or t[i]:
                    chain = 0.0
                chain = r[i] + GAMMA * v_next[i] - v[i] + GAMMA * lam * chain
                advantage[i] = chain
            returns = advantage + v
        made = []
        for _ in range(epochs):
            order = list(range(rollout))
            if minibatch:
                keys = [shuffle._internal_sample() for _ in order]
                order.sort(key=lambda i: keys[i])
            for k in range(0, rollout, minibatch or rollout):
                b = torch.tensor(order[k:k + (minibatch or rollout)])
                adv = advantage[b]
                if normalize and len(b) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                log, h = log_probability(s[b], a[b])
                if clip:
                    ratio = torch.exp(log - old_log[b])
                    objective = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
                else:
                    objective = log * adv
                if total:  # one episode at a time, summed over its steps, then the mean over the episodes
                    last = [i for i in range(rollout) if d[i] or t[i] or i == rollout - 1]
                    sums = [objective[first:end + 1].sum() for first, end in zip([0] + [i + 1 for i in last], last)]
                    policy_loss = -torch.stack(sums).mean() - entropy * h.mean()
                else:
                    policy_loss = -objective.mean() - entropy * h.mean()
                value_loss = torch.zeros(())
                if baseline:
                    now = tanh_mlp(value, s[b])[:, 0]
                    error = (now - returns[b]) ** 2
                    if value_clip:
                        near = v[b] + (now - v[b]).clamp(-value_clip, value_clip)
                        error = torch.max(error, (near - returns[b]) ** 2)
                    value_loss = 0.5 * error.mean()
                step([policy_loss, value_loss] if separate else [policy_loss + value_loss], optimizers, groups, bound)
                made.append((policy_loss + value_loss).item())
        losses.append(sum(made) / len(made))
    return {"states": flat([states]), "actions": flat([actions]), "rewards": flat([rewards]), "next_states": flat([following]),
            "dones": done.tolist(), "truncated": truncated.tolist(), "rollout": rollout, "initial": initial, "losses": losses,
            "final": {"policy": flat(policy_parameters), "value": flat(value_parameters)}}


def main():
    cases = {
        "ppo": case("ppo", 21, lam=0.95, entropy=0.02, normalize=True, epochs=2, minibatch=3, clip=0.2),
        "ppo_continuous": case("ppo_continuous", 22, continuous=True, lam=0.95, entropy=0.02, normalize=True, epochs=2,
                               minibatch=4, clip=0.2, value_clip=0.05),
        "a2c": case("a2c", 23, entropy=0.01, rms=True),
        "a2c_separate": case("a2c_separate", 24, continuous=True, entropy=0.01, rms=True, value_rate=0.02),
        "a3c": case("a3c", 25, rollout=4, entropy=0.01, rms=True, ends=(3, 7), cut=()),
        "reinforce": case("reinforce", 26, bound=None, baseline=False, total=True, eps=1e-8, ends=(7,), cut=()),
        "reinforce_episodes": case("reinforce_episodes", 27, bound=None, baseline=False, total=True, eps=1e-8),
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                        "ReinforcementLearning", "ReferenceData", "on_policy_reference.json")
    with open(path, "w", newline="\n") as handle:
        json.dump(cases, handle)
        handle.write("\n")
    for name, data in cases.items():
        assert all(math.isfinite(v) for v in data["losses"]), name
        print(name, data["losses"])


if __name__ == "__main__":
    main()
