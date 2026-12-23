namespace AiDotNet.Initialization;

/// <summary>Weights from N(0, σ²), drawn again while they lie more than 2σ from 0 (TensorFlow's
/// <c>truncated_normal_initializer</c>); biases 0.</summary>
internal sealed class TruncatedNormalInitializationStrategy<T> : InitializationStrategyBase<T>
{
    private readonly double _deviation;

    public TruncatedNormalInitializationStrategy(double deviation, Random? random = null) : base(random)
    {
        if (!(deviation > 0) || double.IsInfinity(deviation))
            throw new ArgumentOutOfRangeException(nameof(deviation), deviation, "The deviation must be positive and finite.");
        _deviation = deviation;
    }

    public override IInitializationStrategy<T> WithSeededRandom(Random rng) => new TruncatedNormalInitializationStrategy<T>(_deviation, rng);

    public override bool IsLazy => false;

    public override bool LoadFromExternal => false;

    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
        => ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), () =>
        {
            double draw;
            do draw = SampleGaussian(0.0, _deviation);
            while (Math.Abs(draw) > 2.0 * _deviation);
            return draw;
        });

    public override void InitializeBiases(Tensor<T> biases) => ZeroInitializeBiases(biases);
}
