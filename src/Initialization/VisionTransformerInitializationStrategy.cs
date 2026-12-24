using AiDotNet.Helpers;

namespace AiDotNet.Initialization;

/// <summary>
/// The starting weights of a Vision Transformer's encoder block in torchvision. The query, key and value weights are
/// Glorot uniform as one <c>[3 width, width]</c> matrix, the attention's output weight is uniform within
/// 1/sqrt(width) and its bias 0; the feed-forward weights are Glorot uniform and their biases N(0, 1e-6²).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class VisionTransformerInitializationStrategy<T> : InitializationStrategyBase<T>
{
    private readonly bool _attention;

    // How many of the attention's four weights are drawn. The layer draws query, key, value and output in this order. An
    // array, because the copy that a layer with a seed draws from has to count on the same counter.
    private readonly int[] _drawn = new int[1];

    public VisionTransformerInitializationStrategy(Random rng, bool attention)
        : base(rng)
    {
        _attention = attention;
    }

    /// <inheritdoc/>
    public override bool IsLazy => false;

    /// <inheritdoc/>
    public override bool LoadFromExternal => false;

    /// <inheritdoc/>
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        double bound = Math.Sqrt(6.0 / ((double)inputSize + outputSize));
        if (_attention)
        {
            bound = _drawn[0] < 3 ? Math.Sqrt(6.0 / (4.0 * inputSize)) : 1 / Math.Sqrt(inputSize);
            _drawn[0] = (_drawn[0] + 1) % 4;
        }
        var rng = Random;
        ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), () => (2 * rng.NextDouble() - 1) * bound);
    }

    /// <inheritdoc/>
    public override void InitializeBiases(Tensor<T> biases)
    {
        if (_attention) ZeroInitializeBiases(biases);
        else ConversionsHelper.FillFromSamples(biases.AsWritableSpan(), () => SampleGaussian(0, 1e-6));
    }
}
