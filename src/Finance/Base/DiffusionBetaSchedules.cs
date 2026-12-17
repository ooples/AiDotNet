using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Finance.Base;

/// <summary>
/// The DDPM variance schedules the diffusion forecasters share, built as tensors on the current engine:
/// linear, scaled linear (the CSDI and Stable Diffusion "quad") and squared cosine (Nichol and Dhariwal 2021).
/// They match diffusers <c>DDPMScheduler</c> (<c>linear</c>, <c>scaled_linear</c>, <c>squaredcos_cap_v2</c>).
/// </summary>
internal static class DiffusionBetaSchedules
{
    /// <summary>
    /// The betas of <paramref name="schedule"/> over <paramref name="steps"/> diffusion steps, as a detached
    /// rank-1 tensor.
    /// </summary>
    /// <param name="schedule">The schedule to build.</param>
    /// <param name="betaStart">The first beta of the linear and scaled-linear schedules.</param>
    /// <param name="betaEnd">The last beta of the linear and scaled-linear schedules.</param>
    /// <param name="steps">The number of diffusion steps, at least 1.</param>
    internal static Tensor<T> Compute<T>(BetaSchedule schedule, double betaStart, double betaEnd, int steps)
    {
        if (steps <= 0)
            throw new ArgumentOutOfRangeException(nameof(steps), "The number of diffusion steps must be positive.");
        if (schedule is BetaSchedule.Linear or BetaSchedule.ScaledLinear)
        {
            // Every beta is a variance fraction in (0, 1); the scaled-linear schedule also takes their square roots.
            // Squared cosine does not read the bounds.
            RequireBeta(betaStart, nameof(betaStart));
            RequireBeta(betaEnd, nameof(betaEnd));
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        using var noGrad = new NoGradScope<T>();
        var index = engine.TensorArange<T>(0, steps, 1);
        T denom = numOps.FromDouble(Math.Max(1, steps - 1));
        switch (schedule)
        {
            case BetaSchedule.Linear:
                // start + (end - start) * i / max(1, n - 1)
                return engine.TensorAddScalar(
                    engine.TensorDivideScalar(engine.TensorMultiplyScalar(index, numOps.FromDouble(betaEnd - betaStart)), denom),
                    numOps.FromDouble(betaStart));
            case BetaSchedule.ScaledLinear:
            {
                // linspace(start ** 0.5, end ** 0.5, n) ** 2
                T a = numOps.FromDouble(Math.Sqrt(betaStart)), b = numOps.FromDouble(Math.Sqrt(betaEnd));
                var root = engine.TensorAddScalar(
                    engine.TensorDivideScalar(engine.TensorMultiplyScalar(index, numOps.Subtract(b, a)), denom), a);
                return engine.TensorMultiply(root, root);
            }
            case BetaSchedule.SquaredCosine:
            {
                // alpha_bar(t) = cos^2((t / n + s) / (1 + s) * pi / 2), s = 0.008;
                // beta_i = min(1 - alpha_bar(i + 1) / alpha_bar(i), 0.999).
                const double s = 0.008;
                var x = engine.TensorArange<T>(0, steps + 1, 1);
                var angle = engine.TensorMultiplyScalar(
                    engine.TensorDivideScalar(
                        engine.TensorAddScalar(engine.TensorDivideScalar(x, numOps.FromDouble(steps)), numOps.FromDouble(s)),
                        numOps.FromDouble(1 + s)),
                    numOps.FromDouble(Math.PI / 2));
                var cosine = engine.TensorCos(angle);
                var square = engine.TensorMultiply(cosine, cosine);
                var ratio = engine.TensorDivide(engine.TensorNarrow(square, 0, 1, steps), engine.TensorNarrow(square, 0, 0, steps));
                return engine.TensorClamp(
                    engine.TensorSubtract(engine.TensorFullLike(ratio, numOps.One), ratio), numOps.Zero, numOps.FromDouble(0.999));
            }
            default:
                throw new ArgumentOutOfRangeException(nameof(schedule), $"Unknown beta schedule {schedule}.");
        }
    }

    private static void RequireBeta(double beta, string name)
    {
        if (!(beta > 0 && beta < 1))
            throw new ArgumentOutOfRangeException(name, beta, "A beta bound must be a finite number in (0, 1).");
    }
}
