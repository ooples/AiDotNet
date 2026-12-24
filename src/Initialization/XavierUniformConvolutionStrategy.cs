namespace AiDotNet.Initialization;

/// <summary>
/// PyTorch's <c>xavier_uniform_</c> for convolutions, with zero biases. It reads both fans from the kernel
/// <c>[outputs, inputs, height, width]</c>, because the layers do not agree on what they pass as the output fan.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class XavierUniformConvolutionStrategy<T> : InitializationStrategyBase<T>
{
    /// <summary>Creates the strategy.</summary>
    /// <param name="random">Where to draw the weights from, or null for the framework's own source.</param>
    public XavierUniformConvolutionStrategy(Random? random = null) : base(random) { }

    /// <inheritdoc />
    public override IInitializationStrategy<T> WithSeededRandom(Random rng) => new XavierUniformConvolutionStrategy<T>(rng);

    /// <inheritdoc />
    public override bool IsLazy => false;

    /// <inheritdoc />
    public override bool LoadFromExternal => false;

    /// <inheritdoc />
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        int receptive = weights.Shape[2] * weights.Shape[3];
        XavierUniformInitialize(weights, weights.Shape[1] * receptive, weights.Shape[0] * receptive);
    }

    /// <inheritdoc />
    public override void InitializeBiases(Tensor<T> biases) => ZeroInitializeBiases(biases);
}
