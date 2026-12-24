using AiDotNet.Initialization;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>Draws weights and biases uniformly from a fixed symmetric range, using the agent's random source.</summary>
internal sealed class SeededUniformInitializationStrategy<T> : InitializationStrategyBase<T>
{
    /// <summary>Gets the half-width of the symmetric initialization interval.</summary>
    public double Range { get; }

    /// <summary>Reconstructs the strategy from a saved layer's component settings.</summary>
    /// <param name="range">Half-width of the interval about zero.</param>
    public SeededUniformInitializationStrategy(double range) : this(range, RandomHelper.ThreadSafeRandom)
    {
    }

    internal SeededUniformInitializationStrategy(double range, Random random) : base(random)
    {
        Range = range;
    }

    /// <inheritdoc/>
    public override bool IsLazy => false;

    /// <inheritdoc/>
    public override bool LoadFromExternal => false;

    /// <inheritdoc/>
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize) => Fill(weights.AsWritableSpan());

    /// <inheritdoc/>
    public override void InitializeBiases(Tensor<T> biases) => Fill(biases.AsWritableSpan());

    private void Fill(Span<T> span)
    {
        var rng = Random;
        ConversionsHelper.FillFromSamples(span, () => (rng.NextDouble() * 2.0 - 1.0) * Range);
    }
}
