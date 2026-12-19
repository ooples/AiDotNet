using System;

namespace AiDotNet.Pruning;

/// <summary>
/// The schedule of structured (channel) pruning during training: how much to prune, when, and how channel counts are
/// rounded. The defaults are SlimSAM's (Chen et al. 2023, <c>prune_distill_step1.py</c> and <c>step2.py</c>): half of
/// the channels pruned, importance gathered over 1,000 batches before each pruning, two prunings (SlimSAM's alternate
/// slimming: the embedding first, then the bottlenecks), and widths kept to whole multiples of the attention head count.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> structured pruning removes whole channels (a dense layer's outputs, a convolution's
/// filters, an attention head's dimensions) rather than single weights, so the network really gets smaller and faster.
/// Training first scores every channel for a while, then removes the least important ones and keeps training so the
/// rest can make up for them.</para>
/// </remarks>
/// <example>
/// <code>
/// using AiDotNet.Pruning;
///
/// // SlimSAM's schedule with Taylor importance, gathered over 200 steps before each of the two prunings.
/// var options = new StructuredPruningOptions { UseTaylorImportance = true, ImportanceSteps = 200, StepsBetweenPrunings = 200 };
/// options.Validate();
/// </code>
/// </example>
public sealed class StructuredPruningOptions
{
    /// <summary>The fraction of each pruned group's channels to remove by the last pruning (SlimSAM's
    /// <c>prune_ratio</c>). Default: 0.5.</summary>
    public double TargetRatio { get; set; } = 0.5;

    /// <summary>The optimizer steps whose importance decides each pruning (SlimSAM's <c>gradsize</c>, 1,000 single-image
    /// batches). The first pruning happens after this many steps. Default: 1000.</summary>
    public int ImportanceSteps { get; set; } = 1000;

    /// <summary>How many prunings reach <see cref="TargetRatio"/>. Plain networks prune an equal share each time; SlimSAM
    /// alternates, pruning its embedding width and then its attention and MLP widths. Default: 2.</summary>
    public int PruningIterations { get; set; } = 2;

    /// <summary>The optimizer steps from one pruning to the next; the importance of the last
    /// <see cref="ImportanceSteps"/> of them decides the next pruning. Default: 1000.</summary>
    public int StepsBetweenPrunings { get; set; } = 1000;

    /// <summary>Whether widths an attention layer owns are kept to whole multiples of its head count, so every head keeps
    /// the same width (SlimSAM's <c>round_to = num_heads</c>). Default: true.</summary>
    public bool RoundToHeadCount { get; set; } = true;

    /// <summary>Whether channels are scored by their first-order Taylor importance, the sum of |weight × gradient| over
    /// the steps that decide each pruning (SlimSAM's <c>imptype</c>), instead of by their weights alone. Default: false
    /// (magnitude).</summary>
    public bool UseTaylorImportance { get; set; }

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public void Validate()
    {
        if (double.IsNaN(TargetRatio) || TargetRatio < 0.0 || TargetRatio >= 1.0)
            throw new ArgumentException($"TargetRatio must be in [0, 1); got {TargetRatio}.", nameof(TargetRatio));
        if (ImportanceSteps < 1)
            throw new ArgumentException($"ImportanceSteps must be at least 1; got {ImportanceSteps}.", nameof(ImportanceSteps));
        if (PruningIterations < 1)
            throw new ArgumentException($"PruningIterations must be at least 1; got {PruningIterations}.", nameof(PruningIterations));
        if (PruningIterations > 1 && StepsBetweenPrunings < ImportanceSteps)
            throw new ArgumentException(
                $"StepsBetweenPrunings ({StepsBetweenPrunings}) must be at least ImportanceSteps ({ImportanceSteps}), so each " +
                "pruning is decided by steps taken after the one before it.", nameof(StepsBetweenPrunings));
    }
}
