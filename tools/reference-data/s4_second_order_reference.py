"""First and second derivatives of an S4 layer's kernel and causal convolution, by torch autograd in float64.

K[h, l] = C_h A'_h^l B'_h for A = A_N - P^T P under the bilinear rule or the zero-order hold, y[h, t] the sum over j <= t of
K[h, j] u[h, t - j], and L = sum(w * y). Prints dL/dx for x in (A_N, B, C, log dt, P, u), then the gradient of
sum over x of <v_x, dL/dx>, for S4LayerReferenceTests.
"""
import torch

H, N, R, LENGTH = 2, 2, 1, 5
SHAPES = [(H, N, N), (H, N), (H, N), (H,), (H, R, N), (1, H, LENGTH)]


def wave(shape, shift, scale):
    count = int(torch.tensor(shape).prod())
    return (scale * torch.sin(1.7 * torch.arange(count, dtype=torch.float64) + shift)).reshape(shape)


def output(rule, a_n, b, c, log_dt, p, u):
    eye = torch.eye(N, dtype=torch.float64)
    channels = []
    for h in range(H):
        a, dt = a_n[h] - p[h].T @ p[h], torch.exp(log_dt[h])
        if rule == "bilinear":
            solve = torch.linalg.inv(eye - dt / 2 * a)
            power, vector = solve @ (eye + dt / 2 * a), dt * solve @ b[h]
        else:
            block = torch.cat([torch.cat([a, b[h][:, None]], 1), torch.zeros(1, N + 1, dtype=torch.float64)])
            block = torch.linalg.matrix_exp(dt * block)
            power, vector = block[:N, :N], block[:N, N]
        kernel = []
        for _ in range(LENGTH):
            kernel.append(c[h] @ vector)
            vector = power @ vector
        channels.append(torch.stack([sum(kernel[j] * u[0, h, t - j] for j in range(t + 1)) for t in range(LENGTH)]))
    return torch.stack(channels)[None]


for rule in ("bilinear", "zoh"):
    inputs = [wave(s, 0.3 + i, 0.4).requires_grad_() for i, s in enumerate(SHAPES)]
    loss = (wave((1, H, LENGTH), 0.9, 1.0) * output(rule, *inputs)).sum()
    first = torch.autograd.grad(loss, inputs, create_graph=True)
    second = torch.autograd.grad(sum((wave(s, 2.1 + i, 1.0) * g).sum() for i, (s, g) in enumerate(zip(SHAPES, first))), inputs)
    for name, values in (("first", first), ("second", second)):
        print(rule, name, ", ".join(repr(float(v)) for g in values for v in g.detach().flatten()))
