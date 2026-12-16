"""PyTorch reference for MAMLPlusPlusMetaGradientTests (issue #3000): one MAML++ meta step on a linear model,
second order via create_graph=True, multi-step loss sum_i v_i L_query(theta_i) (Antoniou et al. 2019, Sec. 4)."""
import torch

torch.set_default_dtype(torch.float64)
Xs = torch.tensor([[1.0, 0.5], [-0.3, 0.8], [0.2, -1.0], [0.7, 0.1]]); ys = torch.tensor([1.0, -0.5, 0.3, 0.9])
Xq = torch.tensor([[0.4, 0.4], [-1.0, 0.2], [0.6, -0.6]]); yq = torch.tensor([0.2, -0.7, 0.5])


def loss(theta, X, y):
    return torch.mean((X @ theta[:2] + theta[2] - y) ** 2)


def step(msl, first_order, weights=(0.3, 0.5), inner=0.1, outer=0.5, k=2):
    theta0 = torch.tensor([0.3, -0.2, 0.1], requires_grad=True)
    theta = theta0
    objective = 0.0
    grads_fo = torch.zeros(3)
    for i in range(k):
        g = torch.autograd.grad(loss(theta, Xs, ys), theta, create_graph=not first_order)[0]
        theta = theta - inner * g
        if first_order:
            theta = theta.detach().requires_grad_(True)
        w = weights[i] if msl else (1.0 if i == k - 1 else 0.0)
        if w:
            if first_order:
                grads_fo += w * torch.autograd.grad(loss(theta, Xq, yq), theta)[0]
            else:
                objective = objective + w * loss(theta, Xq, yq)
    grad = grads_fo if first_order else torch.autograd.grad(objective, theta0)[0]
    return (theta0 - outer * grad).detach().tolist()


for msl in (False, True):
    for fo in (False, True):
        print(msl, fo, [round(v, 12) for v in step(msl, fo)])
