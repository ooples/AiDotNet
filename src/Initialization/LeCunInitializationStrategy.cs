namespace AiDotNet.Initialization;

/// <summary>
/// LeCun initialization strategy for SELU activations and self-normalizing networks.
/// </summary>
/// <remarks>
/// <para>
/// LeCun initialization uses variance 1/fan_in, designed for networks with SELU activation
/// that maintain self-normalizing properties through many layers.
/// </para>
/// <para><b>For Beginners:</b> Use this with SELU activation functions for deep networks
/// that automatically maintain stable activations without batch normalization.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class LeCunInitializationStrategy<T> : InitializationStrategyBase<T>
{
    /// <summary>
    /// Creates a LeCun initialization strategy with the framework's default
    /// thread-safe RNG.
    /// </summary>
    public LeCunInitializationStrategy() { }

    /// <summary>
    /// Creates a LeCun initialization strategy with a caller-supplied
    /// <see cref="Random"/> source. Use this overload when reproducible
    /// weight initialization is required (typically driven by
    /// <see cref="LayerBase{T}.RandomSeed"/> via the layer's own
    /// <see cref="RandomHelper.CreateSeededRandom(int)"/>).
    /// </summary>
    /// <param name="rng">Seeded RNG (or null for the default thread-safe RNG).</param>
    public LeCunInitializationStrategy(Random? rng) : base(rng) { }

    /// <inheritdoc />
    public override bool IsLazy => false;

    /// <inheritdoc />
    public override bool LoadFromExternal => false;

    /// <inheritdoc />
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        var stddev = Math.Sqrt(1.0 / inputSize);
        var span = weights.AsWritableSpan();
        var draws = new double[span.Length];
        for (int i = 0; i < draws.Length; i++)
            draws[i] = SampleGaussian(0, stddev);
        ConversionsHelper.FromDoubles<T>(draws, span);
    }

    /// <inheritdoc />
    public override void InitializeBiases(Tensor<T> biases)
    {
        ZeroInitializeBiases(biases);
    }
}
