namespace AiDotNet.Initialization;

/// <summary>PyTorch's default for <c>nn.LSTM</c>, <c>nn.GRU</c> and their cells: every weight and bias uniform in
/// ±1/√hidden. PyTorch adds two biases to each gate where these layers keep one, so a bias is the sum of two draws.</summary>
internal sealed class TorchRecurrentInitializationStrategy<T> : InitializationStrategyBase<T>
{
    private readonly double _bound;

    public TorchRecurrentInitializationStrategy(int hiddenSize)
    {
        if (hiddenSize <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        _bound = 1.0 / Math.Sqrt(hiddenSize);
    }

    public override bool IsLazy => false;

    public override bool LoadFromExternal => false;

    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
        => ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), Draw);

    public override void InitializeBiases(Tensor<T> biases)
        => ConversionsHelper.FillFromSamples(biases.AsWritableSpan(), () => Draw() + Draw());

    /// <summary>A bias that stands for one of PyTorch's alone.</summary>
    internal void InitializeSingleBias(Tensor<T> bias) => ConversionsHelper.FillFromSamples(bias.AsWritableSpan(), Draw);

    private double Draw() => (Random.NextDouble() * 2.0 - 1.0) * _bound;
}
