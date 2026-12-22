using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Finance.Forecasting;

/// <summary>
/// The parts that forecasters with a published probabilistic method share: training losses for quantile heads and
/// distribution heads, and reading quantiles from trained levels or from samples.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>The levels, and the samples, are always the last axis.</remarks>
internal static class ForecastQuantiles<T>
{
    private const double LevelTolerance = 1e-9;

    private static IEngine Engine => AiDotNetEngine.Current;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The levels 1/(count + 1), ..., count/(count + 1); nine levels are 0.1 to 0.9.</summary>
    public static double[] EvenLevels(int count)
    {
        if (count < 1) throw new ArgumentOutOfRangeException(nameof(count), count, "At least one quantile level is needed.");
        return Enumerable.Range(1, count).Select(k => k / (count + 1.0)).ToArray();
    }

    /// <summary>Throws unless every requested level lies strictly between 0 and 1.</summary>
    public static void ValidateLevels(double[] quantiles)
    {
        foreach (double level in quantiles)
        {
            if (!(level > 0.0 && level < 1.0))
                throw new ArgumentOutOfRangeException(nameof(quantiles), level, "Each quantile must lie strictly between 0 and 1.");
        }
    }

    /// <summary>
    /// The pinball loss of every entry, unreduced and recorded for training: level x e where the target is above the
    /// prediction, (level - 1) x e where it is below, with e = target - prediction.
    /// </summary>
    /// <param name="predictions">Predictions [..., Q].</param>
    /// <param name="target">Targets [...], one per row of levels.</param>
    /// <param name="levels">The Q levels.</param>
    public static Tensor<T> PinballLoss(Tensor<T> predictions, Tensor<T> target, IReadOnlyList<double> levels)
    {
        int count = levels.Count;
        if (predictions.Rank == 0 || predictions.Shape[predictions.Rank - 1] != count || predictions.Length != target.Length * count)
            throw new ArgumentException(
                $"The predictions [{string.Join(", ", predictions.Shape.ToArray())}] do not hold {count} levels for each of the {target.Length} targets.",
                nameof(predictions));

        var grid = new[] { target.Length, count };
        var values = Engine.Reshape(target.Contiguous(), new[] { target.Length, 1 });
        var error = Engine.TensorSubtract(
            Engine.TensorBroadcastTo(values, grid).Contiguous(), Engine.Reshape(predictions, grid));
        var row = new Tensor<T>(new[] { 1, count }, new Vector<T>(levels.Select(NumOps.FromDouble).ToArray()));
        var loss = Engine.TensorAdd(
            Engine.TensorMultiply(Engine.TensorBroadcastTo(row, grid).Contiguous(), error),
            Engine.TensorReLU(Engine.TensorNegate(error)));
        return Engine.Reshape(loss, predictions.Shape.ToArray());
    }

    /// <summary>The log-density of a Student-t distribution at every entry, recorded for training. All shapes agree.</summary>
    public static Tensor<T> StudentTLogDensity(Tensor<T> value, Tensor<T> degreesOfFreedom, Tensor<T> location, Tensor<T> scale)
    {
        T half = NumOps.FromDouble(0.5);
        var halfDf = Engine.TensorMultiplyScalar(degreesOfFreedom, half);
        var halfDfPlus = Engine.TensorAddScalar(halfDf, half);
        var z = Engine.TensorDivide(Engine.TensorSubtract(value, location), scale);
        var tail = Engine.TensorMultiply(halfDfPlus, Engine.TensorLog(Engine.TensorAddScalar(
            Engine.TensorDivide(Engine.TensorSquare(z), degreesOfFreedom), NumOps.One)));
        var normalizer = Engine.TensorSubtract(
            Engine.TensorSubtract(Engine.TensorLgamma(halfDfPlus), Engine.TensorLgamma(halfDf)),
            Engine.TensorMultiplyScalar(
                Engine.TensorLog(Engine.TensorMultiplyScalar(degreesOfFreedom, NumOps.FromDouble(Math.PI))), half));
        return Engine.TensorSubtract(Engine.TensorSubtract(normalizer, Engine.TensorLog(scale)), tail);
    }

    /// <summary>
    /// The columns of a quantile head that were trained for the requested levels: [..., Q] to [..., requested].
    /// </summary>
    /// <exception cref="ArgumentException">A requested level was not trained.</exception>
    public static Tensor<T> SelectTrained(Tensor<T> predictions, IReadOnlyList<double> trainedLevels, double[] quantiles)
    {
        var columns = new int[quantiles.Length];
        for (int q = 0; q < quantiles.Length; q++)
        {
            columns[q] = -1;
            for (int k = 0; k < trainedLevels.Count; k++)
                if (Math.Abs(trainedLevels[k] - quantiles[q]) < LevelTolerance) columns[q] = k;
            if (columns[q] < 0)
                throw new ArgumentException(
                    $"The quantile {quantiles[q]} was not trained. The trained levels are {string.Join(", ", trainedLevels)}.",
                    nameof(quantiles));
        }

        return Engine.TensorIndexSelect(
            predictions.Contiguous(), new Tensor<int>(new[] { columns.Length }, new Vector<int>(columns)), predictions.Rank - 1);
    }

    /// <summary>
    /// The quantiles of samples [..., S] at the requested levels, [..., requested], interpolating linearly between
    /// neighboring samples as <c>torch.quantile</c> does. Ordered in the level.
    /// </summary>
    public static Tensor<T> OfSamples(Tensor<T> samples, double[] quantiles)
    {
        using var noGrad = new NoGradScope<T>();
        int axis = samples.Rank - 1;
        int count = samples.Shape[axis];
        var sorted = Engine.TensorSort(samples.Contiguous(), axis, false).Values;
        var columns = new Tensor<T>[quantiles.Length];
        for (int q = 0; q < quantiles.Length; q++)
        {
            double position = quantiles[q] * (count - 1);
            int lower = Math.Max(0, Math.Min((int)Math.Floor(position), count - 1));
            int upper = Math.Min(lower + 1, count - 1);
            var low = Engine.TensorNarrow(sorted, axis, lower, 1).Contiguous();
            var high = Engine.TensorNarrow(sorted, axis, upper, 1).Contiguous();
            columns[q] = Engine.TensorAdd(low, Engine.TensorMultiplyScalar(
                Engine.TensorSubtract(high, low), NumOps.FromDouble(position - lower)));
        }

        return columns.Length == 1 ? columns[0] : Engine.TensorConcatenate(columns, axis);
    }

    /// <summary>
    /// Any level from a head trained on evenly spaced levels [..., Q]: linear between trained levels, and the outermost
    /// trained value beyond them, as in the official Chronos-Bolt pipeline.
    /// </summary>
    public static Tensor<T> InterpolateTrained(Tensor<T> predictions, double[] quantiles)
    {
        using var noGrad = new NoGradScope<T>();
        int axis = predictions.Rank - 1;
        var values = predictions.Contiguous();
        // One copy of each outer column stands for the levels 0 and 1, so the trained level k/(Q + 1) sits at position k.
        var padded = Engine.TensorConcatenate(new[]
        {
            Engine.TensorNarrow(values, axis, 0, 1).Contiguous(),
            values,
            Engine.TensorNarrow(values, axis, values.Shape[axis] - 1, 1).Contiguous(),
        }, axis);
        return OfSamples(padded, quantiles);
    }
}
