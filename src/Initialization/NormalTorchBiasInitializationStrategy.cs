namespace AiDotNet.Initialization;

/// <summary>
/// Weights from a normal distribution, biases as nn.Linear and nn.Conv1d draw them: a layer whose weight alone was
/// re-initialized with <c>weight.data.normal_(0, std)</c>.
/// </summary>
/// <typeparam name="T">The numeric type of the tensors.</typeparam>
internal sealed class NormalTorchBiasInitializationStrategy<T> : InitializationStrategyBase<T>
{
    // The bias bound uses the fan-in of the weight drawn just before it, as in TorchDefaultInitializationStrategy.
    private int _lastFanIn;
    private readonly double _standardDeviation;

    public NormalTorchBiasInitializationStrategy(double standardDeviation) => _standardDeviation = standardDeviation;

    /// <summary>The deviation of the weights. A saved layer rebuilds its strategy from the public properties named like the
    /// constructor's parameters.</summary>
    public double StandardDeviation => _standardDeviation;

    /// <inheritdoc/>
    public override bool IsLazy => false;

    /// <inheritdoc/>
    public override bool LoadFromExternal => false;

    /// <inheritdoc/>
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        _lastFanIn = Math.Max(1, inputSize);
        ConversionsHelper.FillFromSamples(weights.AsWritableSpan(),
            () => _standardDeviation * Math.Sqrt(-2.0 * Math.Log(1.0 - Random.NextDouble())) * Math.Cos(2.0 * Math.PI * Random.NextDouble()));
    }

    /// <inheritdoc/>
    public override void InitializeBiases(Tensor<T> biases)
    {
        if (_lastFanIn == 0)
        {
            ZeroInitializeBiases(biases);
            return;
        }

        double bound = 1.0 / Math.Sqrt(_lastFanIn);
        ConversionsHelper.FillFromSamples(biases.AsWritableSpan(), () => (Random.NextDouble() * 2.0 - 1.0) * bound);
    }
}
