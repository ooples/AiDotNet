"""Reference fixture for Decision Transformer: the forward pass, four training steps and an evaluation episode of Hugging
Face's port of the authors' model (transformers' DecisionTransformerModel), in float64 on the CPU.

The training loop, the state statistics, the padding on the left with its attention mask and the evaluation follow the
paper (Chen et al. 2021, Algorithm 1 and appendix A). No code was copied. Three episodes of 7, 2 and 4 steps are cut into
sequences of up to 4, so most batches hold padded ones. The parts of the port that the action never reads (word and
position embeddings, the state and return heads) are left out.

Random draws come from .NET's seeded System.Random (ported in sac_reference.py): the first step of every sequence.

Writes tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/decision_transformer_reference.json.
"""
import json
import math
import os

import torch
import transformers
from transformers import DecisionTransformerConfig, DecisionTransformerModel

from sac_reference import DotNetRandom

torch.set_default_dtype(torch.float64)
S, A, HIDDEN, LAYERS, HEADS, K, MAX_STEPS = 3, 2, 8, 2, 2, 4, 6
BATCH, UPDATES, RATE, WARMUP, DECAY, CLIP, SCALE = 5, 4, 0.01, 3, 0.1, 0.25, 2.0
DATA_SEED, WEIGHT_SEED, SAMPLE_SEED, TARGET = 3, 4, 77, 6.0
UNUSED = ("encoder.wte", "encoder.wpe", "predict_state", "predict_return")


def build(continuous):
    model = DecisionTransformerModel(DecisionTransformerConfig(
        state_dim=S, act_dim=A, hidden_size=HIDDEN, n_layer=LAYERS, n_head=HEADS, n_inner=4 * HIDDEN, max_ep_len=MAX_STEPS,
        activation_function="relu", resid_pdrop=0.0, attn_pdrop=0.0, embd_pdrop=0.0, action_tanh=continuous,
        attn_implementation="eager")).double()
    generator = torch.Generator().manual_seed(WEIGHT_SEED)
    used = {}
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.startswith(UNUSED):
                value.zero_()
                value.requires_grad_(False)
                continue
            value.copy_(0.3 * torch.randn(value.shape, generator=generator) + (1.0 if ".ln_" in name + "." and "weight" in name else 0.0))
            # A bias on the keys adds the same to every score of a query; AiDotNet's attention has none.
            if name.endswith("c_attn.bias"):
                value[HIDDEN:2 * HIDDEN] = 0
            used[name] = value
    return model, used


def snapshot(used):
    return {name: value.detach().flatten().tolist() for name, value in used.items()}


def episodes(continuous):
    generator = torch.Generator().manual_seed(DATA_SEED)
    result = []
    for length in (7, 2, 4):
        states = torch.randn(length, S, generator=generator) * torch.tensor([1.0, 5.0, 0.2]) + torch.tensor([0.0, 3.0, -1.0])
        draws = torch.rand(length, A, generator=generator)
        actions = 2 * draws - 1 if continuous else torch.nn.functional.one_hot(draws.argmax(1), A).double()
        rewards = torch.randn(length, generator=generator)
        result.append((states, actions, rewards))
    return result


def pad(rows, value=0.0):
    missing = K - rows.shape[0]
    return torch.cat([torch.full((missing, *rows.shape[1:]), value, dtype=rows.dtype), rows])


def predict(model, returns, states, actions, timesteps, mask):
    return model(states=states, actions=actions, rewards=None, returns_to_go=returns, timesteps=timesteps, attention_mask=mask).action_preds


def run(continuous):
    model, used = build(continuous)
    data = episodes(continuous)
    initial = snapshot(used)
    every = torch.cat([states for states, _, _ in data])
    mean, std = every.mean(0), every.std(0, unbiased=False) + 1e-6
    optimizer = torch.optim.AdamW(used.values(), lr=RATE, weight_decay=DECAY)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / WARMUP, 1))
    random, losses, norms, padded = DotNetRandom(SAMPLE_SEED), [], [], 0
    where = [(e, t) for e, (states, _, _) in enumerate(data) for t in range(len(states))]
    for _ in range(UPDATES):
        columns = [[] for _ in range(5)]
        for _ in range(BATCH):
            e, t = where[random.next(len(where))]
            states, actions, rewards = data[e]
            end = min(t + K, len(states))
            to_go = torch.stack([rewards[i:].sum() for i in range(t, end)])[:, None]
            padded += end - t < K
            timesteps = torch.arange(t, end).clamp(max=MAX_STEPS - 1)
            for column, rows in zip(columns, (to_go / SCALE, (states[t:end] - mean) / std, actions[t:end], timesteps,
                                              torch.ones(end - t, dtype=torch.long))):
                column.append(pad(rows, 0))
        to_go, states, actions, timesteps, mask = (torch.stack(column) for column in columns)
        output = predict(model, to_go, states, actions, timesteps, mask)
        real = mask > 0
        loss = ((output - actions) ** 2)[real].mean() if continuous else -(output.log_softmax(-1) * actions).sum(-1)[real].mean()
        optimizer.zero_grad()
        loss.backward()
        for name, value in used.items():
            if name.endswith("c_attn.bias"):
                assert value.grad[HIDDEN:2 * HIDDEN].abs().max() < 1e-12
        # PyTorch's clip_grad_norm_ divides by the norm + 1e-6; this one makes the norm exactly CLIP, as AiDotNet does.
        norms.append(math.sqrt(sum((value.grad ** 2).sum().item() for value in used.values())))
        for value in used.values():
            value.grad *= min(1.0, CLIP / norms[-1])
        optimizer.step()
        schedule.step()
        losses.append(loss.item())

    # An evaluation episode longer than the context: every reward lowers the return that is asked for.
    generator = torch.Generator().manual_seed(9)
    observed, rewards = torch.randn(K + 3, S, generator=generator), torch.randn(K + 3, generator=generator)
    returns, taken, outputs = [TARGET], [], []
    with torch.no_grad():
        for t in range(K + 3):
            first = max(0, t + 1 - K)
            history = torch.stack(taken[first:] + [torch.zeros(A)])
            steps = torch.arange(first, t + 1).clamp(max=MAX_STEPS - 1)
            output = predict(
                model, pad(torch.tensor(returns[first:])[:, None] / SCALE)[None], pad((observed[first:t + 1] - mean) / std)[None],
                pad(history)[None], pad(steps, 0)[None], pad(torch.ones(t + 1 - first, dtype=torch.long), 0)[None])[0, -1]
            outputs.append(output)
            taken.append(output if continuous else torch.nn.functional.one_hot(output.argmax(), A).double())
            returns.append(returns[-1] - rewards[t].item())
    return {
        "continuous": continuous, "initial": initial, "final": snapshot(used), "losses": losses, "gradientNorms": norms,
        "paddedSequences": padded, "mean": mean.tolist(), "std": std.tolist(),
        "episodes": [{"states": s.flatten().tolist(), "actions": a.flatten().tolist(), "rewards": r.tolist()} for s, a, r in data],
        "observed": observed.flatten().tolist(), "evaluationRewards": rewards.tolist(),
        "evaluationActions": torch.stack(taken).flatten().tolist(),
    }


if __name__ == "__main__":
    fixture = {"torch": torch.__version__, "transformers": transformers.__version__, "cases": [run(True), run(False)]}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                        "ReinforcementLearning", "ReferenceData", "decision_transformer_reference.json")
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        json.dump(fixture, file)
        file.write("\n")
    for case in fixture["cases"]:
        print(case["losses"], case["gradientNorms"], case["paddedSequences"])
