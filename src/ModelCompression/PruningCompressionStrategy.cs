using AiDotNet.Interfaces;
using AiDotNet.Pruning;

namespace AiDotNet.ModelCompression;

/// <summary>
/// Structured pruning as a model compression strategy: any <see cref="IPruningStrategy{T}"/> scores the channels, and
/// <see cref="StructuredPruningOptions"/> schedules their pruning during training.
/// </summary>
/// <remarks>
/// <para>
/// Configured through <c>AiModelBuilder.ConfigureModelCompressionStrategy</c>, it prunes a neural network while the
/// builder trains it, in memory and streaming alike: the pruning strategy scores each channel group (by its weights, or
/// with <see cref="StructuredPruningOptions.UseTaylorImportance"/> by |weight × gradient| summed over
/// <see cref="StructuredPruningOptions.ImportanceSteps"/> steps), the least important channels are zeroed on the
/// schedule and kept at zero while training continues, and when training ends they are removed from the layers wherever
/// the network can lose them, so the built model is smaller. Networks that tie their widths together in their own way
/// (SlimSAM) prune with their own groups and remove channels at each pruning, as the paper does.
/// </para>
/// <para>
/// As an <see cref="IModelCompressionStrategy{T}"/> on a plain weight vector, it keeps the weights the pruning strategy
/// scores highest (<c>1 − TargetRatio</c> of them) and stores them sparsely.
/// </para>
/// <para><b>For Beginners:</b> pruning removes the parts of a network that matter least. This strategy removes whole
/// channels during training, so the network can adapt to their loss, and hands back a network that is really
/// smaller.</para>
/// </remarks>
/// <example>
/// <code>
/// using AiDotNet.ModelCompression;
/// using AiDotNet.Pruning;
///
/// // Prune half of each layer's neurons, scored by the L2 norm of their weights over 100 steps.
/// var pruning = new PruningCompressionStrategy&lt;double&gt;(
///     new StructuredPruningStrategy&lt;double&gt;(StructuredPruningStrategy&lt;double&gt;.StructurePruningType.Neuron),
///     new StructuredPruningOptions { TargetRatio = 0.5, ImportanceSteps = 100, PruningIterations = 1 });
/// // Pass it to AiModelBuilder.ConfigureModelCompressionStrategy; BuildAsync then trains and prunes the network.
/// </code>
/// </example>
/// <typeparam name="T">The numeric type of the weights.</typeparam>
public class PruningCompressionStrategy<T> : ModelCompressionBase<T>
{
    /// <summary>Creates the strategy.</summary>
    /// <param name="pruningStrategy">Scores weights; a channel's importance is the mean score of its weights.</param>
    /// <param name="options">The pruning schedule, or null for SlimSAM's defaults.</param>
    /// <exception cref="ArgumentException">The pruning strategy needs gradients but
    /// <see cref="StructuredPruningOptions.UseTaylorImportance"/> is off, or an option is out of range.</exception>
    public PruningCompressionStrategy(IPruningStrategy<T> pruningStrategy, StructuredPruningOptions? options = null)
    {
        PruningStrategy = pruningStrategy ?? throw new ArgumentNullException(nameof(pruningStrategy));
        Options = options ?? new StructuredPruningOptions();
        Options.Validate();
        if (pruningStrategy.RequiresGradients && !Options.UseTaylorImportance)
            throw new ArgumentException(
                $"{pruningStrategy.Name} scores weights with their gradients; set StructuredPruningOptions.UseTaylorImportance " +
                "so training's gradients reach it.", nameof(options));
    }

    /// <summary>The strategy scoring the weights.</summary>
    public IPruningStrategy<T> PruningStrategy { get; }

    /// <summary>The pruning schedule.</summary>
    public StructuredPruningOptions Options { get; }

    /// <summary>A schedule pruning one network as it trains.</summary>
    internal NetworkPruningSchedule<T> CreateSchedule() => new(PruningStrategy, Options);

    /// <inheritdoc/>
    public override (Vector<T> compressedWeights, ICompressionMetadata<T> metadata) Compress(Vector<T> weights)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (weights.Length == 0) throw new ArgumentException("Weights cannot be empty.", nameof(weights));

        var values = ChannelSlicing.Values(weights.AsTensor());
        var scores = ChannelSlicing.Values(PruningStrategy.ComputeImportanceScores(weights, null).AsTensor());
        int prune = PruningCounts.ToPrune(values.Length, Options.TargetRatio);
        var order = Enumerable.Range(0, values.Length)
            .OrderBy(i => Math.Abs(scores[i])).ThenBy(i => i).ToArray();
        var keep = order.Skip(prune).OrderBy(i => i).ToArray();
        var kept = new double[keep.Length];
        for (int i = 0; i < keep.Length; i++) kept[i] = values[keep[i]];
        double threshold = prune < order.Length ? Math.Abs(scores[order[prune]]) : double.PositiveInfinity;
        var metadata = new SparsePruningMetadata<T>(keep, values.Length, threshold,
            values.Length == 0 ? 0.0 : 1.0 - (double)keep.Length / values.Length);
        return (new Vector<T>(ChannelSlicing.FromValues<T>(kept, new[] { kept.Length }).ToArray()), metadata);
    }

    /// <inheritdoc/>
    public override Vector<T> Decompress(Vector<T> compressedWeights, ICompressionMetadata<T> metadata)
    {
        if (compressedWeights is null) throw new ArgumentNullException(nameof(compressedWeights));
        if (metadata is not SparsePruningMetadata<T> sparse)
            throw new ArgumentException($"Expected {nameof(SparsePruningMetadata<T>)} metadata.", nameof(metadata));
        var kept = ChannelSlicing.Values(compressedWeights.AsTensor());
        if (kept.Length != sparse.NonZeroIndices.Length)
            throw new ArgumentException("The compressed weights do not match their metadata.", nameof(compressedWeights));
        var dense = new double[sparse.OriginalLength];
        for (int i = 0; i < kept.Length; i++) dense[sparse.NonZeroIndices[i]] = kept[i];
        return new Vector<T>(ChannelSlicing.FromValues<T>(dense, new[] { dense.Length }).ToArray());
    }

    /// <inheritdoc/>
    public override long GetCompressedSize(Vector<T> compressedWeights, ICompressionMetadata<T> metadata)
    {
        if (compressedWeights is null) throw new ArgumentNullException(nameof(compressedWeights));
        if (metadata is null) throw new ArgumentNullException(nameof(metadata));
        return (long)compressedWeights.Length * GetElementSize() + metadata.GetMetadataSize();
    }
}
