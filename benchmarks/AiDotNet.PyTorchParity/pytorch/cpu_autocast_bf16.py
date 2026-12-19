"""PyTorch twin of CpuMixedPrecisionAutocastTests (AiDotNet #2695): CPU BF16 autocast against an FP64 reference.

Trains the test's two-layer network (8 -> 16 tanh -> 4, MSE, plain SGD at 0.05, 40 steps of 16 rows) on the same
data from the same initial weights three ways -- FP64, FP32, and FP32 masters under
torch.autocast(device_type="cpu", dtype=torch.bfloat16) -- and prints the same figures the C# test writes: the largest
relative error of the per-step losses and of the final weights against FP64, and the assert_close(bf16) ratio (at most
1 means within torch.testing.assert_close's default BF16 tolerance, rtol 1.6e-2 and atol 1e-5).

    python cpu_autocast_bf16.py
"""

from __future__ import annotations

import math

import torch

IN, HIDDEN, OUT, ROWS, STEPS, LR = 8, 16, 4, 16, 40, 0.05
RTOL, ATOL = 1.6e-2, 1e-5


def initial_weight(layer: int, i: int, j: int, fan_out: int) -> float:
    return math.sin(0.7 * (i * fan_out + j) + 1.3 * layer) * (0.45 if layer == 0 else 0.35) + 0.01 * (i - j)


def initial_bias(layer: int, j: int) -> float:
    return 0.05 * math.cos(0.9 * j + layer)


def batch(step: int) -> tuple[list[float], list[float]]:
    x = [math.sin(0.37 * i + 0.11 * step) * 1.7 for i in range(ROWS * IN)]
    y = [0.0] * (ROWS * OUT)
    for r in range(ROWS):
        for o in range(OUT):
            y[r * OUT + o] = math.cos(0.5 * x[r * IN + o] + 0.2 * o) - 0.3 * x[r * IN + o + 4]
    return x, y


def f32(values: list[float]) -> torch.Tensor:
    # Every run starts from the FP32 values the C# test feeds its FP32 and FP64 networks.
    return torch.tensor(values, dtype=torch.float32)


def train(dtype: torch.dtype, autocast: bool) -> tuple[list[float], torch.Tensor]:
    w1 = f32([initial_weight(0, i, j, HIDDEN) for i in range(IN) for j in range(HIDDEN)]).view(IN, HIDDEN)
    b1 = f32([initial_bias(0, j) for j in range(HIDDEN)])
    w2 = f32([initial_weight(1, i, j, OUT) for i in range(HIDDEN) for j in range(OUT)]).view(HIDDEN, OUT)
    b2 = f32([initial_bias(1, j) for j in range(OUT)])
    hidden = torch.nn.Linear(IN, HIDDEN).to(dtype)
    output = torch.nn.Linear(HIDDEN, OUT).to(dtype)
    with torch.no_grad():
        hidden.weight.copy_(w1.t())
        hidden.bias.copy_(b1)
        output.weight.copy_(w2.t())
        output.bias.copy_(b2)
    params = [hidden.weight, hidden.bias, output.weight, output.bias]
    sgd = torch.optim.SGD(params, lr=LR)
    losses = []
    for step in range(STEPS):
        x, y = batch(step)
        xt = f32(x).view(ROWS, IN).to(dtype)
        yt = f32(y).view(ROWS, OUT).to(dtype)
        sgd.zero_grad()
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=autocast):
            prediction = output(torch.tanh(hidden(xt)))
            loss = torch.nn.functional.mse_loss(prediction, yt)
        loss.backward()
        sgd.step()
        losses.append(float(loss.detach()))
    weights = torch.cat([hidden.weight.t().reshape(-1), hidden.bias, output.weight.t().reshape(-1), output.bias])
    return losses, weights.detach().double()


def max_relative(a: list[float] | torch.Tensor, b: list[float] | torch.Tensor) -> float:
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    return float(((a - b).abs() / b.abs().clamp_min(1e-12)).max())


def tolerance_ratio(a: list[float] | torch.Tensor, b: list[float] | torch.Tensor) -> float:
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    return float(((a - b).abs() / (ATOL + RTOL * b.abs())).max())


def main() -> None:
    torch.set_num_threads(1)
    fp64_losses, fp64_weights = train(torch.float64, autocast=False)
    fp32_losses, _ = train(torch.float32, autocast=False)
    bf16_losses, bf16_weights = train(torch.float32, autocast=True)
    print(f"torch {torch.__version__}")
    print(f"loss max rel vs FP64: autocast BF16 {max_relative(bf16_losses, fp64_losses):.3E}, "
          f"FP32 {max_relative(fp32_losses, fp64_losses):.3E}; "
          f"weights max rel vs FP64: autocast BF16 {max_relative(bf16_weights, fp64_weights):.3E}")
    print(f"assert_close(bf16) ratio vs FP64: losses {tolerance_ratio(bf16_losses, fp64_losses):.3f}, "
          f"weights {tolerance_ratio(bf16_weights, fp64_weights):.3f}")
    print(f"final loss: FP64 {fp64_losses[-1]!r}, FP32 {fp32_losses[-1]!r}, autocast BF16 {bf16_losses[-1]!r}")


if __name__ == "__main__":
    main()
