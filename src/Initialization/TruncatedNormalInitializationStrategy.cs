namespace AiDotNet.Initialization;

/// <summary>
/// Draws weights from a zero-mean normal distribution, redrawing values beyond two standard deviations, and sets
/// every bias to one constant (TensorFlow's <c>truncated_normal_initializer</c> and <c>constant_initializer</c>).
/// </summary>
/// <typeparam name="T">The numeric type of the weights.</typeparam>
internal sealed class TruncatedNormalInitializationStrategy<T> : InitializationStrategyBase<T>
{
    /// <summary>The standard deviation before redrawing. A saved layer rebuilds its strategy from this and <see cref="Bias"/>.</summary>
    public double StandardDeviation { get; }

    /// <summary>The value every bias starts at.</summary>
    public double Bias { get; }

    public TruncatedNormalInitializationStrategy(double standardDeviation, double bias = 0.0)
    {
        if (!(standardDeviation > 0.0) || double.IsInfinity(standardDeviation))
            throw new ArgumentOutOfRangeException(
                nameof(standardDeviation), standardDeviation, "Standard deviation must be positive and finite.");
        StandardDeviation = standardDeviation;
        Bias = bias;
    }

    /// <inheritdoc />
    public override bool IsLazy => false;

    /// <inheritdoc />
    public override bool LoadFromExternal => false;

    /// <inheritdoc />
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
        => ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), Sample);

    /// <inheritdoc />
    public override void InitializeBiases(Tensor<T> biases) => biases.Fill(NumOps.FromDouble(Bias));

    private double Sample()
    {
        double value;
        do
        {
            value = SampleGaussian(0.0, 1.0);
        }
        while (Math.Abs(value) > 2.0);
        return value * StandardDeviation;
    }
}
