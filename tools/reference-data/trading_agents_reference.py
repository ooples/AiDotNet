"""Reference fixture for the trading agents: gradient steps of FinancialDQNAgent, FinancialA2CAgent and
MarketMakingAgent, in float64 PyTorch.

  dqn, dqn_double, dqn_large_errors
      Mnih et al. 2015 and its code: the TD error clipped to [-1, 1] (a Huber loss summed over the batch), centered
      RMSProp with decay 0.95 and 0.01 under the root, a hard target copy. "double" lets the online network choose the
      next action (van Hasselt et al. 2016). Against Stable-Baselines3 dqn/dqn.py, the target and the smooth_l1 loss
      are the same; its batch mean, Adam and norm clipping are its own.
  a2c, a2c_two_streams
      Mnih et al. 2016 as Stable-Baselines3 a2c/a2c.py, A2C.train, writes it: policy loss - ent_coef * entropy +
      vf_coef * mse over both networks, the joint gradient norm clipped at 0.5, and RMSpropTFLike (decay 0.99,
      epsilon 1e-5 under the root, averages starting at 1; common/sb2_compat/rmsprop_tf_like.py). The returns are
      common/buffers.py, compute_returns_and_advantage at gae_lambda = 1, with the bootstrap
      common/on_policy_algorithm.py, collect_rollouts, adds where an episode is cut off without ending.
  market_making
      Lillicrap et al. 2016 (DDPG) as Stable-Baselines3 td3/td3.py with ddpg/ddpg.py's settings writes it (one critic, no
      target noise, no delay): mse critic loss, the policy ascending Q(s, mu(s)), Polyak targets, Adam without
      clipping. The agent forms the policy gradient by central differences of the critic and regresses the policy onto
      mu + 0.05 * dQ/da, whose gradient is 0.1 / actions times the policy gradient here.

Replay rows come from .NET's seeded System.Random (sac_reference.py).
Writes tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/trading_agents_reference.json.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from deep_rl_reference import CenteredRmsProp, adam, clipped_error_sum, copy_of, flat, follow, forward, mlp, params
from sac_reference import DotNetRandom

torch.set_default_dtype(torch.float64)
S, A, FILL, UPDATES, BATCH, GAMMA, LR, SEED = 3, 3, 6, 5, 4, 0.9, 0.01, 5


def clipped_step(loss, optimizer, parameters, bound, norms):
    optimizer.zero_grad()
    loss.backward()
    if bound is not None:
        norms.append(float(torch.nn.utils.clip_grad_norm_(parameters, bound)))
    optimizer.step()


class RmspropTfLike:
    """Stable-Baselines3 common/sb2_compat/rmsprop_tf_like.py without momentum or centering."""

    def __init__(self, parameters):
        self.parameters, self.square = parameters, [torch.ones_like(p) for p in parameters]

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None

    def step(self):
        with torch.no_grad():
            for p, square in zip(self.parameters, self.square):
                square.mul_(0.99).addcmul_(p.grad, p.grad, value=0.01)
                p.addcdiv_(p.grad, (square + 1e-5).sqrt(), value=-LR)


def result(networks, initial, losses, data, **extra):
    s, a, r, n, d = data
    return {"states": flat([s]), "actions": flat([a]), "rewards": flat([r]), "next_states": flat([n]), "dones": d.tolist(),
            "initial": initial, "losses": losses, "final": {k: flat(v) for k, v in networks.items()}, **extra}


def replay_batches(data):
    replay = DotNetRandom(SEED)
    for k in range(UPDATES):
        rows = torch.tensor([replay.next(FILL + k + 1) for _ in range(BATCH)])
        yield [x[rows] for x in data]


def dqn(seed, double=False, scale=1.0):
    gen = torch.Generator().manual_seed(seed)
    count = FILL + UPDATES
    actions = F.one_hot(torch.randint(0, A, (count,), generator=gen), A).to(torch.float64)
    done = torch.tensor([i == 3 for i in range(count)])
    data = (torch.randn(count, S, generator=gen) * scale, actions, torch.randn(count, generator=gen) * 2,
            torch.randn(count, S, generator=gen) * scale, done)
    online = mlp(gen, [S, 8, A])
    target = copy_of(online)
    networks = {"qNetwork": params(online), "targetNetwork": params(target)}
    initial = {k: flat(v) for k, v in networks.items()}
    optimizer, losses, largest = CenteredRmsProp(params(online), LR), [], 0.0
    for k, (s, a, r, n, d) in enumerate(replay_batches(data)):
        with torch.no_grad():
            values = forward(target, n)
            chosen = (forward(online, n) if double else values).argmax(1, keepdim=True)
            y = r + (~d).to(torch.float64) * GAMMA * values.gather(1, chosen)[:, 0]
        error = (forward(online, s) * a).sum(1) - y
        largest = max(largest, float(error.detach().abs().max()))
        loss = clipped_error_sum(error)
        for p, g in zip(params(online), torch.autograd.grad(loss, params(online))):
            p.grad = g
        optimizer.step()
        losses.append(loss.item())
        if (k + 1) % 2 == 0:
            follow(params(online), params(target), 1.0)
    assert largest > (10.0 if scale != 1.0 else 1.0)  # past the Huber loss's bend
    return result(networks, initial, losses, data, double=double)


def a2c(seed, streams):
    gen = torch.Generator().manual_seed(seed)
    steps, count = 6, 6 * streams * 3
    states, following = torch.randn(count, S, generator=gen), torch.randn(count, S, generator=gen)
    actions = F.one_hot(torch.randint(0, A, (count,), generator=gen), A).to(torch.float64)
    rewards = torch.randn(count, generator=gen)
    done = torch.zeros(count, dtype=torch.bool)
    ends, cuts = {2, steps + 4}, {4, 2 * steps + 1}  # per stream: an episode that ends, and one that is cut off
    for t in range(3 * steps):
        for e in range(streams):
            i = t * streams + e
            done[i] = t in ends
            if t not in ends and t not in cuts and t + 1 < 3 * steps:
                following[i] = states[i + streams]
    actor, critic = mlp(gen, [S, 8, A]), mlp(gen, [S, 6, 1])
    networks = {"actor": params(actor), "critic": params(critic)}
    initial = {k: flat(v) for k, v in networks.items()}
    both = params(actor) + params(critic)
    optimizer, losses, norms = RmspropTfLike(both), [], []
    size = steps * streams
    for u in range(3):
        rows = slice(u * size, (u + 1) * size)
        s, a, r, n, d = states[rows], actions[rows], rewards[rows].clone(), following[rows], done[rows]
        with torch.no_grad():
            values, bootstrap = forward(critic, s)[:, 0], forward(critic, n)[:, 0]
            returns = torch.zeros(size)
            for e in range(streams):
                last = None
                for t in reversed(range(steps)):
                    i = t * streams + e
                    cut = t < steps - 1 and not d[i] and (u * steps + t) in cuts
                    if t == steps - 1:
                        last = r[i] if d[i] else r[i] + GAMMA * bootstrap[i]
                    elif d[i]:
                        last = r[i]
                    elif cut:
                        last = r[i] + GAMMA * bootstrap[i]
                    else:
                        last = r[i] + GAMMA * last
                    returns[i] = last
        log_probs = torch.log_softmax(forward(actor, s), 1)
        policy_loss = -((returns - values) * (log_probs * a).sum(1)).mean()
        entropy_loss = (log_probs.exp() * log_probs).sum(1).mean()
        loss = policy_loss + 0.01 * entropy_loss + 0.5 * F.mse_loss(returns, forward(critic, s)[:, 0])
        clipped_step(loss, optimizer, both, 0.5, norms)
        losses.append(loss.item())
    print("a2c gradient norms", norms)
    assert max(norms) > 0.5
    return result(networks, initial, losses, (states, actions, rewards, following, done), steps=steps, streams=streams)


def market_making(seed):
    gen = torch.Generator().manual_seed(seed)
    count = FILL + UPDATES
    done = torch.tensor([i == 3 for i in range(count)])
    data = (torch.randn(count, S, generator=gen), torch.randn(count, A, generator=gen), torch.randn(count, generator=gen),
            torch.randn(count, S, generator=gen), done)
    policy, critic = mlp(gen, [S, 6, A]), mlp(gen, [S + A, 6, 1])
    target_policy, target_critic = copy_of(policy), copy_of(critic)
    networks = {"policyNetwork": params(policy), "critic": params(critic),
                "targetPolicyNetwork": params(target_policy), "targetCritic": params(target_critic)}
    initial = {k: flat(v) for k, v in networks.items()}
    policy_optimizer, critic_optimizer, losses = adam(params(policy), LR), adam(params(critic), LR), []

    def q(layers, s, a):
        return forward(layers, torch.cat([s, a], 1))[:, 0]

    for s, a, r, n, d in replay_batches(data):
        with torch.no_grad():
            y = r + (~d).to(torch.float64) * GAMMA * q(target_critic, n, forward(target_policy, n))
        critic_loss = F.mse_loss(q(critic, s, a), y)
        clipped_step(critic_loss, critic_optimizer, params(critic), None, None)

        means = forward(policy, s)
        slopes, = torch.autograd.grad(q(critic, s, means).sum(), means, retain_graph=True)
        with torch.no_grad():  # the agent's central differences must not straddle a ReLU's corner
            for j in range(A):
                e = torch.zeros(A)
                e[j] = 1e-3
                difference = (q(critic, s, means + e) - q(critic, s, means - e)) / 2e-3
                assert (difference - slopes[:, j]).abs().max() < 1e-10
        policy_optimizer.zero_grad()
        (-(0.1 / A) * q(critic, s, means).mean()).backward()
        policy_optimizer.step()
        losses.append(critic_loss.item() + ((0.05 * slopes) ** 2).mean().item())
        follow(params(critic), params(target_critic), 0.1)
        follow(params(policy), params(target_policy), 0.1)
    return result(networks, initial, losses, data)


def main():
    cases = {"dqn": dqn(1), "dqn_double": dqn(2, double=True), "dqn_large_errors": dqn(3, scale=40.0),
             "a2c": a2c(4, 1), "a2c_two_streams": a2c(5, 2), "market_making": market_making(6)}
    path = (Path(__file__).resolve().parents[2] / "tests" / "AiDotNet.Tests" / "UnitTests" / "Finance"
            / "ReferenceData" / "trading_agents_reference.json")
    path.write_text(json.dumps(cases, allow_nan=False), encoding="utf-8", newline="\n")
    print(f"Wrote {len(cases)} cases to {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
