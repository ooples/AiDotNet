"""Reference fixture for MADDPG: training steps as Lowe et al. (2017) and the authors' code (github.com/openai/maddpg, MIT)
define them, written in float64 PyTorch. No code was copied.

Joint steps of all agents are stored, then one new step alternates with one update. In an update every agent draws a batch
of its own; its critic learns r_i + gamma * Q'_i(x', mu'_1(o'_1), ..., mu'_N(o'_N)), its policy rises on the critic's value
of its own action among the stored actions of the others, less 1e-3 times its mean squared output; then both targets
follow. Every weight tensor's gradient is clipped to a norm of its own, by torch.nn.utils.clip_grad_norm_.

Continuous actions are tanh of the policy's output, as in the paper's Algorithm 1. Discrete ones are drawn with the
Gumbel-softmax estimator, those of the target policies too.

Random draws come from .NET's seeded System.Random (ported in sac_reference.py): one stream for the replay buffer, one for
the agent.

Writes tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/maddpg_reference.json.
"""
import json
import math
import os

import torch

from deep_rl_reference import adam, copy_of, flat, follow, forward, mlp, params
from sac_reference import DotNetRandom

torch.set_default_dtype(torch.float64)
N, S, A, HIDDEN, FILL, STEPS, BATCH = 3, 3, 2, 5, 6, 4, 4
GAMMA, TAU, ACTOR_RATE, CRITIC_RATE, CLIP, PENALTY = 0.9, 0.1, 0.02, 0.03, 0.5, 1e-3
AGENT_SEED, REPLAY_SEED = 77, 5


def step(loss, optimizer, parameters):
    clipped = 0
    for p, g in zip(parameters, torch.autograd.grad(loss, parameters)):
        p.grad = g
        clipped += (torch.nn.utils.clip_grad_norm_([p], CLIP) > CLIP).item()
    optimizer.step()
    return clipped


def run(seed, discrete):
    gen = torch.Generator().manual_seed(seed)
    actors = [mlp(gen, [S, HIDDEN, A]) for _ in range(N)]
    critics = [mlp(gen, [N * (S + A), HIDDEN, 1]) for _ in range(N)]
    with torch.no_grad():
        for critic in critics:
            critic[-1][0] *= 6  # Large enough that some gradients are clipped and others are not.
    targets = [copy_of(x) for x in actors], [copy_of(x) for x in critics]
    optimizers = [adam(params(x), ACTOR_RATE) for x in actors], [adam(params(x), CRITIC_RATE) for x in critics]
    initial = flat([p for x in actors + critics for p in params(x)])
    count = FILL + STEPS
    states, following = torch.randn(count, N * S, generator=gen), torch.randn(count, N * S, generator=gen)
    actions = torch.rand(count, N * A, generator=gen) * 2 - 1
    if discrete:
        actions = (3 * actions).view(count, N, A).softmax(-1).view(count, N * A)
    rewards = torch.randn(count, N, generator=gen) * 3
    done = [i % 4 == 3 for i in range(count)]
    alive = 1 - torch.tensor(done, dtype=torch.float64)
    replay, agent = DotNetRandom(REPLAY_SEED), DotNetRandom(AGENT_SEED)

    def gumbel(rows):
        return torch.tensor([[-math.log(-math.log(agent.next_double())) for _ in range(A)] for _ in range(rows)])

    def act(output):
        return (output + gumbel(BATCH)).softmax(-1) if discrete else torch.tanh(output)

    losses, clipped = [], 0
    for update in range(STEPS):
        stored, total = FILL + update + 1, 0.0
        for i in range(N):
            rows = [replay.next(stored) for _ in range(BATCH)]
            x, a, y = states[rows], actions[rows], following[rows]
            with torch.no_grad():
                b = torch.cat([act(forward(targets[0][j], y[:, j * S:(j + 1) * S])) for j in range(N)], 1)
                goal = rewards[rows, i] + GAMMA * alive[rows] * forward(targets[1][i], torch.cat([y, b], 1))[:, 0]
            critic_loss = ((forward(critics[i], torch.cat([x, a], 1))[:, 0] - goal) ** 2).mean()
            clipped += step(critic_loss, optimizers[1][i], params(critics[i]))
            output = forward(actors[i], x[:, i * S:(i + 1) * S])
            joint = torch.cat([a[:, :i * A], act(output), a[:, (i + 1) * A:]], 1)
            actor_loss = PENALTY * (output ** 2).mean() - forward(critics[i], torch.cat([x, joint], 1)).mean()
            clipped += step(actor_loss, optimizers[0][i], params(actors[i]))
            follow(params(actors[i]), params(targets[0][i]), TAU)
            follow(params(critics[i]), params(targets[1][i]), TAU)
            total += (critic_loss.item() + actor_loss.item()) / N
        losses.append(total)
    tensors = 8 * N * STEPS
    assert 0 < clipped < tensors, clipped
    print(discrete, losses, f"{clipped} of {tensors} gradients clipped")
    return {
        "initial": initial, "states": flat([states]), "actions": flat([actions]), "rewards": flat([rewards]),
        "nextStates": flat([following]), "done": done, "losses": losses,
        "final": flat([p for x in actors + critics for p in params(x)]),
        "targets": flat([p for x in targets[0] + targets[1] for p in params(x)]),
    }


def main():
    cases = {"continuous": run(1, False), "discrete": run(2, True)}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                        "ReinforcementLearning", "ReferenceData", "maddpg_reference.json")
    with open(path, "w", newline="\n") as handle:
        json.dump(cases, handle)
        handle.write("\n")


if __name__ == "__main__":
    main()
