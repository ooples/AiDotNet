namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// The adaptive Runge-Kutta method of Dormand and Prince (1980) for an ordinary differential equation: a fifth-order step whose
/// built-in fourth-order one tells how large the next step may be.
/// </summary>
/// <remarks>
/// The step sizes follow torchdiffeq's <c>dopri5</c>: one error for the whole state (its root mean square), the starting step of
/// Hairer, Norsett and Wanner, and a factor of at most 10 and at least 0.2 from step to step. The last step is cut to end
/// exactly at the end time; torchdiffeq steps past it and interpolates.
/// </remarks>
internal static class DormandPrinceSolver<T>
{
    private const int MaximumSteps = 100000;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static readonly double[] Nodes = { 1.0 / 5, 3.0 / 10, 4.0 / 5, 8.0 / 9, 1.0, 1.0 };

    // The last row is also the fifth-order result, so its slope is the first one of the next step.
    private static readonly double[][] Stages =
    {
        new[] { 1.0 / 5 },
        new[] { 3.0 / 40, 9.0 / 40 },
        new[] { 44.0 / 45, -56.0 / 15, 32.0 / 9 },
        new[] { 19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729 },
        new[] { 9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656 },
        new[] { 35.0 / 384, 0.0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84 },
    };

    // Fifth order minus fourth order.
    private static readonly double[] ErrorWeights =
    {
        35.0 / 384 - 1951.0 / 21600, 0.0, 500.0 / 1113 - 22642.0 / 50085, 125.0 / 192 - 451.0 / 720,
        -2187.0 / 6784 + 12231.0 / 42400, 11.0 / 84 - 649.0 / 6300, -1.0 / 60,
    };

    /// <summary>Follows the slope from a start to an end time.</summary>
    /// <param name="slope">The slope at a time and state.</param>
    /// <param name="start">The state at the start time.</param>
    /// <param name="from">The start time.</param>
    /// <param name="to">The end time, after the start.</param>
    /// <param name="relativeTolerance">The error allowed in a step, relative to the state.</param>
    /// <param name="absoluteTolerance">The error allowed in a step on top of that.</param>
    /// <returns>The state at the end time.</returns>
    /// <exception cref="InvalidOperationException">The slope changes too fast to follow.</exception>
    public static Tensor<T> Solve(Func<double, Tensor<T>, Tensor<T>> slope, Tensor<T> start, double from, double to,
        double relativeTolerance, double absoluteTolerance)
    {
        var engine = AiDotNetEngine.Current;
        double time = from;
        var state = start;
        var slopes = new Tensor<T>[7];
        slopes[0] = slope(time, state);
        double step = FirstStep();

        for (int taken = 0; time < to; taken++)
        {
            bool last = time + step >= to;
            double size = last ? to - time : step;
            if (taken == MaximumSteps || !(time + size > time))
                throw new InvalidOperationException(
                    "The path from noise to rows changes too fast to follow. The generator's training has probably diverged; fit it "
                    + "again with a lower learning rate.");

            var next = state;
            for (int stage = 0; stage < Stages.Length; stage++)
            {
                next = Combine(state, Stages[stage], size);
                slopes[stage + 1] = slope(time + Nodes[stage] * size, next);
            }

            var scale = engine.TensorAddScalar(
                engine.TensorMultiplyScalar(engine.TensorMax(engine.TensorAbs(state), engine.TensorAbs(next)), NumOps.FromDouble(relativeTolerance)),
                NumOps.FromDouble(absoluteTolerance));
            double error = Size(engine.TensorDivide(Combine(null, ErrorWeights, size), scale));
            if (error <= 1)
            {
                time = last ? to : time + size;
                state = next;
                slopes[0] = slopes[6];
            }

            double lowest = error < 1 ? 1.0 : 0.2;
            step = size * (error == 0 ? 10.0 : Math.Min(10.0, Math.Max(0.9 * Math.Pow(error, -0.2), lowest)));
            if (double.IsNaN(error)) step = double.NaN;
        }

        return state;

        // base + size * (weights . slopes)
        Tensor<T> Combine(Tensor<T>? origin, double[] weights, double size)
        {
            Tensor<T>? sum = origin;
            for (int i = 0; i < weights.Length; i++)
            {
                if (weights[i] == 0) continue;
                var part = engine.TensorMultiplyScalar(slopes[i], NumOps.FromDouble(size * weights[i]));
                sum = sum is null ? part : engine.TensorAdd(sum, part);
            }

            return sum ?? start;
        }

        double Size(Tensor<T> values) => Math.Sqrt(engine.TensorMean(engine.TensorSquare(values.Cast<double>())));

        double FirstStep()
        {
            var scale = engine.TensorAddScalar(
                engine.TensorMultiplyScalar(engine.TensorAbs(state), NumOps.FromDouble(relativeTolerance)), NumOps.FromDouble(absoluteTolerance));
            double stateSize = Size(engine.TensorDivide(state, scale));
            double slopeSize = Size(engine.TensorDivide(slopes[0], scale));
            double trial = stateSize < 1e-5 || slopeSize < 1e-5 ? 1e-6 : 0.01 * stateSize / slopeSize;
            var moved = slope(time + trial, engine.TensorAdd(state, engine.TensorMultiplyScalar(slopes[0], NumOps.FromDouble(trial))));
            double bend = Size(engine.TensorDivide(engine.TensorSubtract(moved, slopes[0]), scale)) / trial;
            double largest = Math.Max(slopeSize, bend);
            double second = largest <= 1e-15 ? Math.Max(1e-6, trial * 1e-3) : Math.Pow(0.01 / largest, 1.0 / 5);
            return Math.Min(100 * trial, second);
        }
    }
}
