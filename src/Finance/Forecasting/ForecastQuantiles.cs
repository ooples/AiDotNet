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

    /// <summary>Close to single precision's epsilon, the floor the published heads use.</summary>
    private const double MinimumScale = 1.2e-7;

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

    /// <summary>A raw head output mapped to a positive scale: softplus, kept above zero.</summary>
    public static Tensor<T> PositiveScale(Tensor<T> raw)
        => Engine.TensorAddScalar(Engine.Softplus(raw), NumOps.FromDouble(MinimumScale));

    /// <summary>A raw head output mapped to Student-t degrees of freedom above 2, so the variance is finite.</summary>
    public static Tensor<T> DegreesOfFreedom(Tensor<T> raw)
        => Engine.TensorAddScalar(PositiveScale(raw), NumOps.FromDouble(2.0));

    /// <summary>The log-density of a normal distribution at every entry, recorded for training. All shapes agree.</summary>
    public static Tensor<T> NormalLogDensity(Tensor<T> value, Tensor<T> mean, Tensor<T> standardDeviation)
    {
        var z = Engine.TensorDivide(Engine.TensorSubtract(value, mean), standardDeviation);
        var quadratic = Engine.TensorMultiplyScalar(Engine.TensorSquare(z), NumOps.FromDouble(-0.5));
        return Engine.TensorAddScalar(
            Engine.TensorSubtract(quadratic, Engine.TensorLog(standardDeviation)), NumOps.FromDouble(-0.5 * Math.Log(2.0 * Math.PI)));
    }

    /// <summary>
    /// The log-density of a log-normal distribution at every entry, recorded for training. Every value must be positive.
    /// </summary>
    public static Tensor<T> LogNormalLogDensity(Tensor<T> value, Tensor<T> logMean, Tensor<T> logStandardDeviation)
    {
        var logValue = Engine.TensorLog(value);
        return Engine.TensorSubtract(NormalLogDensity(logValue, logMean, logStandardDeviation), logValue);
    }

    /// <summary>
    /// The negative binomial log-probability at every entry, recorded for training, with the total count r and the logit of
    /// the success probability p as PyTorch defines them: mean r x p / (1 - p). Values must not be negative.
    /// </summary>
    public static Tensor<T> NegativeBinomialLogProbability(Tensor<T> value, Tensor<T> totalCount, Tensor<T> logits)
    {
        // log(1 - p) = -softplus(logit) and log p = -softplus(-logit).
        var weights = Engine.TensorNegate(Engine.TensorAdd(
            Engine.TensorMultiply(totalCount, Engine.Softplus(logits)),
            Engine.TensorMultiply(value, Engine.Softplus(Engine.TensorNegate(logits)))));
        var coefficient = Engine.TensorSubtract(
            Engine.TensorSubtract(
                Engine.TensorLgamma(Engine.TensorAdd(totalCount, value)),
                Engine.TensorLgamma(Engine.TensorAddScalar(value, NumOps.One))),
            Engine.TensorLgamma(totalCount));
        return Engine.TensorAdd(weights, coefficient);
    }

    /// <summary>
    /// The log-density of a mixture: [..., K] weight logits and [..., K] component log-densities to [...], recorded for
    /// training.
    /// </summary>
    public static Tensor<T> MixtureLogDensity(Tensor<T> weightLogits, Tensor<T> componentLogDensities)
    {
        int axis = componentLogDensities.Rank - 1;
        return Engine.TensorLogSumExp(
            Engine.TensorAdd(Engine.TensorLogSoftmax(weightLogits, axis: axis), componentLogDensities), axis, keepDims: false);
    }

    /// <summary>
    /// One draw from a mixture: picks a component by its weight, then draws from it with <paramref name="sampleComponent"/>.
    /// </summary>
    /// <param name="weightLogits">The K weight logits.</param>
    /// <param name="sampleComponent">Draws from the component with the given index.</param>
    /// <param name="random">The random source, seeded by the model.</param>
    public static double SampleMixture(IReadOnlyList<double> weightLogits, Func<int, Random, double> sampleComponent, Random random)
    {
        double max = weightLogits.Max();
        double total = weightLogits.Sum(logit => Math.Exp(logit - max));
        double remaining = random.NextDouble() * total;
        int component = 0;
        while (component < weightLogits.Count - 1 && (remaining -= Math.Exp(weightLogits[component] - max)) >= 0) component++;
        return sampleComponent(component, random);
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
        var positions = Array.ConvertAll(quantiles, level => level * (count - 1));
        var lower = Array.ConvertAll(positions, position => Math.Max(0, Math.Min((int)Math.Floor(position), count - 1)));
        var upper = Array.ConvertAll(lower, index => Math.Min(index + 1, count - 1));
        var fractions = positions.Zip(lower, (position, index) => position - index).ToArray();

        var low = Engine.TensorIndexSelect(sorted.Contiguous(), new Tensor<int>(new[] { lower.Length }, new Vector<int>(lower)), axis);
        var high = Engine.TensorIndexSelect(sorted.Contiguous(), new Tensor<int>(new[] { upper.Length }, new Vector<int>(upper)), axis);
        // The fraction between the neighbors, one per level along the last axis.
        var shape = Enumerable.Repeat(1, axis + 1).ToArray();
        shape[axis] = fractions.Length;
        var weights = new Tensor<double>(shape, new Vector<double>(fractions)).Cast<T>();
        return Engine.TensorAdd(low, Engine.TensorMultiply(
            Engine.TensorSubtract(high, low), Engine.TensorBroadcastTo(weights, (int[])low._shape.Clone())));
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
