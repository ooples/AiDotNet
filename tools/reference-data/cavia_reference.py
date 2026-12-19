"""PyTorch reference for CAVIAMetaGradientTests (issue #3000): one CAVIA meta step (Zintgraf et al. 2019, Alg. 1) on a
linear model over [x, context]. Second order backpropagates the query loss through the context updates
(create_graph=True); first order treats the adapted context as a constant."""
import torch

torch.set_default_dtype(torch.float64)
Xs = torch.tensor([[1.0, 0.5], [-0.3, 0.8], [0.2, -1.0], [0.7, 0.1]]); ys = torch.tensor([1.0, -0.5, 0.3, 0.9])
Xq = torch.tensor([[0.4, 0.4], [-1.0, 0.2], [0.6, -0.6]]); yq = torch.tensor([0.2, -0.7, 0.5])


def loss(theta, c, X, y):
    return torch.mean((X @ theta[:2] + c * theta[2] + theta[3] - y) ** 2)


def step(first_order, inner=0.5, outer=1.0, k=2):
    theta = torch.tensor([0.3, -0.2, 0.4, 0.1], requires_grad=True)
    c = torch.zeros((), requires_grad=True)
    for _ in range(k):
        g = torch.autograd.grad(loss(theta, c, Xs, ys), c, create_graph=not first_order)[0]
        c = c - inner * g
        if first_order:
            c = c.detach().requires_grad_(True)
    grad = torch.autograd.grad(loss(theta, c, Xq, yq), theta)[0]
    return (theta - outer * grad).detach().tolist()


for fo in (False, True):
    print(fo, [round(v, 12) for v in step(fo)])
