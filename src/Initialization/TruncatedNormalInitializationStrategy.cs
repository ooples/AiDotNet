namespace AiDotNet.Initialization;

/// <summary>
/// Draws weights from a zero-mean normal distribution, redrawing values beyond two standard deviations, and sets
/// every bias to one constant (TensorFlow's <c>truncated_normal_initializer</c> and <c>constant_initializer</c>).
/// </summary>
/// <typeparam name="T">The numeric type of the weights.</typeparam>
internal sealed class TruncatedNormalInitializationStrategy<T> : InitializationStrategyBase<T>
{
    private readonly double _standardDeviation;
    private readonly double _bias;

    public TruncatedNormalInitializationStrategy(double standardDeviation, double bias = 0.0)
    {
        if (!(standardDeviation > 0.0) || double.IsInfinity(standardDeviation))
            throw new ArgumentOutOfRangeException(
                nameof(standardDeviation), standardDeviation, "Standard deviation must be positive and finite.");
        _standardDeviation = standardDeviation;
        _bias = bias;
    }

    /// <inheritdoc />
    public override bool IsLazy => false;

    /// <inheritdoc />
    public override bool LoadFromExternal => false;

    /// <inheritdoc />
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
        => ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), Sample);

    /// <inheritdoc />
    public override void InitializeBiases(Tensor<T> biases) => biases.Fill(NumOps.FromDouble(_bias));

    private double Sample()
    {
        double value;
        do
        {
            value = SampleGaussian(0.0, 1.0);
        }
        while (Math.Abs(value) > 2.0);
        return value * _standardDeviation;
    }
}
