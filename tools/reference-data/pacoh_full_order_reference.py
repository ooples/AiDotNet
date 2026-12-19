"""PyTorch reference for PACOHFullOrderGradientTests: one PACOH meta step with UseFirstOrder = false.

Linear model y = w x + b (LinearVectorModel(1)), MSE losses, two tasks. Each task adapts by MAP steps from the prior
mean, theta <- theta - alpha (grad L_support(theta) + c (theta - mu) / v) with v = exp(s) + 1e-10, and the objective is
the mean Gibbs risk E_{eps}[L_query(theta_K + exp(s / 2) eps)] (exact for a linear model: L_query(theta_K) plus
sum_j exp(s_j) mean(x_j^2)) plus (c / n) (KL(N(mu_Q, var_Q + 1e-10) || N(mu, v)) + ln(2 sqrt(n) / delta)). Autograd
differentiates through the adaptation (the full-order meta-gradient); one SGD step updates mu and s.
From the repository root: python tools/reference-data/pacoh_full_order_reference.py
"""
import math
import torch

torch.set_default_dtype(torch.float64)

TASKS = [
    (torch.tensor([[1.0], [-0.5], [0.3]]), torch.tensor([1.0, -0.2, 0.4]),
     torch.tensor([[0.6], [-1.0]]), torch.tensor([0.5, -0.8])),
    (torch.tensor([[0.2], [0.9], [-0.7]]), torch.tensor([-0.3, 0.8, -0.1]),
     torch.tensor([[-0.4], [0.8]]), torch.tensor([-0.2, 0.6])),
]
S0 = -18.0
C = 0.5 * math.exp(S0)
ALPHA, BETA, STEPS, DELTA = 0.1, 0.01, 2, 0.05


def features(x):
    return torch.cat([x, torch.ones(x.shape[0], 1)], dim=1)


def mse(theta, x, y):
    return torch.mean((features(x) @ theta - y) ** 2)


def objective(mu, s, first_order):
    v = torch.exp(s) + 1e-10
    adapted, risks = [], []
    for xs, ys, xq, yq in TASKS:
        theta = mu
        for _ in range(STEPS):
            g = torch.autograd.grad(mse(theta, xs, ys), theta, create_graph=not first_order)[0]
            theta = theta - ALPHA * (g + C * (theta - mu) / v)
        adapted.append(theta)
        risks.append(mse(theta, xq, yq) + torch.sum(torch.exp(s) * torch.mean(features(xq) ** 2, dim=0)))
    n = len(TASKS)
    stacked = torch.stack(adapted)
    mu_q = stacked.mean(0)
    var_q = ((stacked - mu_q) ** 2).mean(0) + 1e-10
    kl = 0.5 * (torch.sum(((mu_q - mu) ** 2 + var_q) / v + torch.log(v / var_q)) - mu.numel())
    return sum(risks) / n + C / n * (kl + math.log(2 * math.sqrt(n) / DELTA))


mu = torch.tensor([0.01, 0.02], requires_grad=True)
s = torch.full((2,), S0, requires_grad=True)
g_mu, g_s = torch.autograd.grad(objective(mu, s, first_order=False), (mu, s))
print('mu', [round(v, 12) for v in (mu - BETA * g_mu).tolist()])
print('s', [round(v, 12) for v in (s - BETA * g_s).tolist()])
