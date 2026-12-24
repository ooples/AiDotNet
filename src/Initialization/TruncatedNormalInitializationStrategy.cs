using AiDotNet.Helpers;

namespace AiDotNet.Initialization;

/// <summary>
/// JAX's <c>variance_scaling(1, 'fan_in', 'truncated_normal')</c>: weights with standard deviation 1/sqrt(inputs), drawn from
/// a normal distribution cut at two of its own standard deviations. Biases start at zero.
/// </summary>
internal sealed class TruncatedNormalInitializationStrategy<T> : InitializationStrategyBase<T>
{
    /// <summary>Standard deviation of a unit normal cut at ±2; JAX divides by it so the cut weights keep the asked deviation.</summary>
    private const double CutDeviation = 0.87962566103423978;

    public TruncatedNormalInitializationStrategy() { }

    private TruncatedNormalInitializationStrategy(Random? random) : base(random) { }

    /// <inheritdoc />
    public override bool IsLazy => false;

    /// <inheritdoc />
    public override bool LoadFromExternal => false;

    /// <inheritdoc />
    public override IInitializationStrategy<T> WithSeededRandom(Random rng) => new TruncatedNormalInitializationStrategy<T>(rng);

    /// <inheritdoc />
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        double deviation = 1.0 / (Math.Sqrt(inputSize) * CutDeviation);
        ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), () =>
        {
            double draw;
            do draw = SampleGaussian(0.0, 1.0); while (Math.Abs(draw) > 2.0);
            return draw * deviation;
        });
    }

    /// <inheritdoc />
    public override void InitializeBiases(Tensor<T> biases) => ZeroInitializeBiases(biases);
}
