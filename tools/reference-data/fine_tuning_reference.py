"""Fine-tuning reference: the losses of the fine-tuning methods and their gradients, in PyTorch float64 on CPU.

Written from the equations of the papers named beside each loss. Every case holds random logits for a few questions with
their answers, the reference model's log-probabilities where the method has one, and records the loss and its gradient with
respect to the logits. "step" trains a linear classifier with DPO for two AdamW updates (rate 0.01, then 0.005) and records
the weights. Default: verify; --write: regenerate the fixture.
"""
import math

import torch
import torch.nn.functional as F

from _fixture import fixture_path, load, parse_args, write_json

FIXTURE = "tests/AiDotNet.Tests/IntegrationTests/FineTuning/ReferenceData/fine_tuning_reference.json"
VOCABULARY, LENGTH = 5, 6
torch.set_default_dtype(torch.float64)

PAIRS = [([1, 2, 3], [[2, 1, 4], [0, 3]]), ([4, 0], [[3], [1, 2]])]
RANKED = [([1, 2, 3], [[2, 1, 4], [0, 3], [4, 4, 1]]), ([4, 0], [[3], [1, 2]])]
# KTO: the second answer of each example is the one before it, written for another question.
SINGLE = [([1, 2, 3], [[2, 1, 4], [1, 2]]), ([1, 2, 3], [[0, 3], [2, 1, 4]]), ([4, 0], [[3], [0, 3]]), ([4, 0], [[1, 2], [3]])]


def rows_of(examples):
    return [(question, answer) for question, answers in examples for answer in answers]


def token_scores(logits, examples):
    """The log-probability of each answer token, one tensor per answer."""
    logp = logits.log_softmax(-1)
    return [torch.stack([logp[row, len(q) - 1 + k, token] for k, token in enumerate(a)]) for row, (q, a) in enumerate(rows_of(examples))]


def nll(answers):
    return -torch.cat(answers).mean()


def preference(margin, smoothing=0.0):
    return (-F.logsigmoid(margin) * (1 - smoothing) - F.logsigmoid(-margin) * smoothing).mean()


def ratio(scores, reference, per_token=False):
    values = torch.stack([s.sum() - r for s, r in zip(scores, reference)])
    return values / torch.tensor([float(len(s)) for s in scores]) if per_token else values


def log_odds(logp):
    return logp - torch.log1p(-torch.exp(logp))


def groups(values, examples):
    start = 0
    for _, answers in examples:
        yield values[start:start + len(answers)]
        start += len(answers)


def dpo(s, ref):  # Rafailov et al. 2023, eq. 7, with cDPO's label smoothing 0.1; beta 0.1
    r = ratio(s, ref)
    return preference(0.1 * (r[0::2] - r[1::2]), 0.1)


def rdpo(s, ref):  # Chowdhury et al. 2024; 20% of the labels are wrong
    r = ratio(s, ref)
    h = 0.1 * (r[0::2] - r[1::2])
    return ((-F.logsigmoid(h) * 0.8 + F.logsigmoid(-h) * 0.2) / 0.6).mean()


def ipo(s, ref):  # Azar et al. 2023, eq. 17; tau 0.1
    r = ratio(s, ref, per_token=True)
    return ((r[0::2] - r[1::2] - 5.0) ** 2).mean()


def simpo(s, _):  # Meng et al. 2024, eq. 6; beta 2, gamma 0.5
    m = torch.stack([x.mean() for x in s])
    return preference(2.0 * (m[0::2] - m[1::2]) - 0.5)


def cpo(s, _):  # Xu et al. 2024; beta 0.1, alpha 1
    m = torch.stack([x.sum() for x in s])
    return preference(0.1 * (m[0::2] - m[1::2])) + nll(s[0::2])


def orpo(s, _):  # Hong et al. 2024, eq. 6 and 7; lambda 0.1
    m = torch.stack([x.mean() for x in s])
    return nll(s[0::2]) - 0.1 * F.logsigmoid(log_odds(m[0::2]) - log_odds(m[1::2])).mean()


def rso(s, ref):  # Liu et al. 2024, eq. 8; gamma 0.05
    r = ratio(s, ref)
    return preference(0.05 * (r[0::2] - r[1::2]))


def kto(s, ref):  # Ethayarajh et al. 2024, section 4; beta 0.1; good, bad, good, bad
    r = ratio(s, ref)
    kl = r[1::2].mean().detach().clamp(min=0)
    sign = torch.tensor([1.0, -1.0, 1.0, -1.0])
    return (1 - torch.sigmoid(0.1 * sign * (r[0::2] - kl))).mean()


def pro(s, _):  # Song et al. 2023, eq. 5 and 7; SFT weight 0.05 (n - 1)^2
    m = torch.stack([x.mean() for x in s])
    t = torch.stack([x.sum() for x in s])
    total = 0
    for own, sums in zip(groups(m, RANKED), groups(t, RANKED)):
        total = total - sum(own[k:].log_softmax(0)[0] for k in range(len(own) - 1)) - 0.05 * (len(own) - 1) ** 2 * sums[0]
    return total / len(RANKED)


def rrhf(s, _):  # Yuan et al. 2023, eq. 2 to 4
    m = torch.stack([x.mean() for x in s])
    t = torch.stack([x.sum() for x in s])
    total = 0
    for own, sums in zip(groups(m, RANKED), groups(t, RANKED)):
        total = total + sum(F.relu(own[j] - own[i]) for i in range(len(own)) for j in range(i + 1, len(own))) - sums[0]
    return total / len(RANKED)


def sft(s, _):
    return nll(s)


CASES = {"DPO": (dpo, PAIRS), "RDPO": (rdpo, PAIRS), "IPO": (ipo, PAIRS), "SimPO": (simpo, PAIRS), "CPO": (cpo, PAIRS), "ORPO": (orpo, PAIRS),
         "RSO": (rso, PAIRS), "SPIN": (lambda s, ref: preference(0.1 * (ratio(s, ref)[0::2] - ratio(s, ref)[1::2])), PAIRS), "KTO": (kto, SINGLE),
         "PRO": (pro, RANKED), "RRHF": (rrhf, RANKED), "SFT": (sft, [(q, a[:1]) for q, a in PAIRS])}


def table(tokens):
    """One row per answer, padded with zeros to LENGTH columns."""
    return [[float(x) for x in row] + [0.0] * (LENGTH - len(row)) for row in tokens]


def grpo(logits, old, start, advantages):  # Shao et al. 2024, eq. 3 and 4; clip 0.2, KL weight 0.04
    losses = []
    for s, o, r, a in zip(token_scores(logits, PAIRS), old, start, advantages):
        rho = torch.exp(s - o)
        kl = torch.exp(r - s) - (r - s) - 1
        losses.append((-torch.min(rho * a, rho.clamp(0.8, 1.2) * a) + 0.04 * kl).mean())
    return torch.stack(losses).mean()


def ppo(logits, old, advantages):  # Schulman et al. 2017, eq. 7; clip 0.2
    rho = torch.exp(torch.cat(token_scores(logits, PAIRS)) - torch.cat(old))
    a = torch.cat(advantages)
    return -torch.min(rho * a, rho.clamp(0.8, 1.2) * a).mean()


def gae(ratios, values, scores):  # Schulman et al. 2016, eq. 16; discount 1, lambda 0.95, KL weight 0.02, no value after the end
    advantages, returns = [], []
    for r, v, score in zip(ratios, values, scores):
        reward = -0.02 * r
        reward[-1] += score
        own, last = torch.zeros_like(v), 0.0
        for t in reversed(range(len(v))):
            last = reward[t] + (v[t + 1] if t + 1 < len(v) else 0.0) - v[t] + 0.95 * last
            own[t] = last
        advantages.append(own)
        returns.append(own + v)
    every = torch.cat(advantages)
    return [(a - every.mean()) / torch.sqrt(every.var() + 1e-8) for a in advantages], returns


def step(data):
    """DPO on a linear classifier: both updates use all four questions."""
    weight, bias, x = (torch.tensor(data[k]) for k in ("weight", "bias", "inputs"))
    start = (x @ weight + bias).log_softmax(-1)
    weight, bias = weight.requires_grad_(), bias.requires_grad_()
    optimizer = torch.optim.AdamW([weight, bias], lr=0.01, weight_decay=0.01)
    row, good, bad = torch.arange(4), torch.tensor(data["chosen"]), torch.tensor(data["rejected"])
    for rate in (0.01, 0.005):
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad()
        logp = (x @ weight + bias).log_softmax(-1) - start
        preference(0.1 * (logp[row, good] - logp[row, bad])).backward()
        torch.nn.utils.clip_grad_norm_([weight, bias], 1.0)
        optimizer.step()
    return weight.tolist(), bias.tolist()


def generate():
    torch.manual_seed(3187)
    data = {"cases": {}}
    for name, (loss, examples) in CASES.items():
        logits = torch.randn(len(rows_of(examples)), LENGTH, VOCABULARY, requires_grad=True)
        scores = token_scores(logits, examples)
        reference = [float(s.sum()) + float(torch.randn(())) for s in scores]
        value = loss(scores, reference)
        value.backward()
        data["cases"][name] = {"questions": [q for q, _ in examples], "answers": [a for _, a in examples], "logits": logits.flatten().tolist(),
                               "reference": reference, "loss": float(value), "gradient": logits.grad.flatten().tolist()}
    logits = torch.randn(4, LENGTH, VOCABULARY, requires_grad=True)
    now = [s.detach() for s in token_scores(logits, PAIRS)]
    old, start = ([s + 0.3 * torch.randn(len(s)) for s in now] for _ in range(2))
    values = [torch.randn(len(s)) for s in now]
    scores = [1.0, -0.5, 0.25, 2.0]
    advantages, returns = gae([o - r for o, r in zip(old, start)], values, scores)
    reward = torch.tensor(scores).view(2, 2)
    normalized = ((reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + 1e-4)).flatten()
    rl = {"logits": logits.flatten().tolist(), "old": table(old), "start": table(start), "scores": scores, "values": table(values),
          "advantages": table(advantages), "returns": table(returns), "normalized": normalized.tolist()}
    for name, value in (("grpo", grpo(logits, old, start, normalized)), ("ppo", ppo(logits, old, advantages))):
        logits.grad = None
        value.backward()
        rl[name] = {"loss": float(value), "gradient": logits.grad.flatten().tolist()}
    predicted = torch.cat([v + 0.4 * torch.randn(len(v)) for v in values]).requires_grad_()
    before, target = torch.cat(values), torch.cat(returns)
    clipped = before + (predicted - before).clamp(-0.2, 0.2)
    value = 0.5 * torch.max((predicted - target) ** 2, (clipped - target) ** 2).mean()  # as in OpenAI's PPO code
    value.backward()
    lengths = [len(v) for v in values]
    rl["critic"] = {"predicted": table(predicted.detach().split(lengths)), "loss": float(value), "gradient": table(predicted.grad.split(lengths))}
    data["rl"] = rl
    linear = {"weight": torch.randn(4, 3).tolist(), "bias": torch.randn(3).tolist(), "inputs": torch.randn(4, 4).tolist(),
              "chosen": [0, 1, 2, 0], "rejected": [1, 2, 0, 2]}
    linear["weight_after"], linear["bias_after"] = step(linear)
    data["step"] = linear
    return data


def compare(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        return max((compare(a[k], b[k], f"{path}/{k}") for k in a), default=0.0)
    if isinstance(a, list):
        assert len(a) == len(b), path
        return max((compare(x, y, path) for x, y in zip(a, b)), default=0.0)
    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), f"{path}: {a} is not {b}"
    return abs(a - b)


if __name__ == "__main__":
    arguments = parse_args(__doc__)
    if arguments.write:
        write_json(fixture_path(FIXTURE), generate())
    else:
        print("largest difference", compare(load(FIXTURE), generate()))
