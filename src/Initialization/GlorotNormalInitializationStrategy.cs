namespace AiDotNet.Initialization;

/// <summary>
/// Normal weights with deviation sqrt(2 / (fan_in + fan_out)), and a bias drawn from a normal distribution as well.
/// </summary>
internal sealed class GlorotNormalInitializationStrategy<T> : InitializationStrategyBase<T>
{
    private readonly double? _biasDeviation;
    private double _lastDeviation = 1.0;

    /// <param name="biasDeviation">The deviation of the bias, or null for that of the weights drawn just before it.</param>
    internal GlorotNormalInitializationStrategy(double? biasDeviation = null) => _biasDeviation = biasDeviation;

    /// <inheritdoc/>
    public override bool IsLazy => false;

    /// <inheritdoc/>
    public override bool LoadFromExternal => false;

    /// <inheritdoc/>
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        _lastDeviation = Math.Sqrt(2.0 / (inputSize + outputSize));
        Fill(weights, _lastDeviation);
    }

    /// <inheritdoc/>
    public override void InitializeBiases(Tensor<T> biases) => Fill(biases, _biasDeviation ?? _lastDeviation);

    private void Fill(Tensor<T> values, double deviation)
        => ConversionsHelper.FillFromSamples(values.AsWritableSpan(), () => SampleGaussian(0.0, deviation));
}
