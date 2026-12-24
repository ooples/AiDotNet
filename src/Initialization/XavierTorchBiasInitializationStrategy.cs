namespace AiDotNet.Initialization;

/// <summary>Xavier-uniform weights beside PyTorch's default bias, uniform in ±1/√fan_in: a reference that calls
/// <c>xavier_uniform_</c> on a layer's weight alone.</summary>
internal sealed class XavierTorchBiasInitializationStrategy<T> : InitializationStrategyBase<T>
{
    // The bias bound uses the fan-in of the weight drawn just before it, as in TorchDefaultInitializationStrategy.
    private int _lastFanIn;
    private readonly double _gain;

    /// <param name="gain">PyTorch's <c>calculate_gain</c> of the activation that follows.</param>
    public XavierTorchBiasInitializationStrategy(double gain = 1.0) => _gain = gain;

    public override bool IsLazy => false;

    public override bool LoadFromExternal => false;

    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        _lastFanIn = Math.Max(1, inputSize);
        Fill(weights, _gain * Math.Sqrt(6.0 / (inputSize + outputSize)));
    }

    public override void InitializeBiases(Tensor<T> biases)
    {
        if (_lastFanIn == 0) ZeroInitializeBiases(biases);
        else Fill(biases, 1.0 / Math.Sqrt(_lastFanIn));
    }

    private void Fill(Tensor<T> tensor, double bound)
        => ConversionsHelper.FillFromSamples(tensor.AsWritableSpan(), () => (Random.NextDouble() * 2.0 - 1.0) * bound);
}
