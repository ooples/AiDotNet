using System;

namespace AiDotNet.DistributedTraining;

/// <summary>
/// The counts a training objective divides by (the target masks or boxes of the batch, say), summed over every part of
/// the step on every process, as detectron2 sums <c>num_masks</c> / <c>num_boxes</c>: all-reduced, divided by the
/// number of processes and clamped to at least 1.
/// </summary>
/// <remarks>
/// Each process weighs the same in the total loss (its gradient is averaged over the processes), so a part that divides
/// by <see cref="Divisor"/> gives the gradient of one step on the whole batch whenever the summed count is at least the
/// number of processes. With fewer counted items than processes the divisor follows detectron2 (<c>max(N / W, 1)</c>),
/// and the step differs from one step on the whole batch, which divides by <c>max(N, 1)</c>. In one process the divisor
/// is <c>max(N, 1)</c>.
/// </remarks>
internal sealed class ObjectiveNormalizers
{
    private readonly long[] _sums;
    private readonly long[] _maxima;

    internal ObjectiveNormalizers(long[] sums, long[] maxima, long exampleOffset, long examples, int processes)
    {
        if (sums is null) throw new ArgumentNullException(nameof(sums));
        if (maxima is null) throw new ArgumentNullException(nameof(maxima));
        if (processes < 1) throw new ArgumentOutOfRangeException(nameof(processes), processes, "There must be at least one process.");
        if (exampleOffset < 0 || examples < exampleOffset)
            throw new ArgumentOutOfRangeException(nameof(exampleOffset), exampleOffset, "The example offset must lie in the batch.");
        _sums = (long[])sums.Clone();
        _maxima = (long[])maxima.Clone();
        ExampleOffset = exampleOffset;
        Examples = examples;
        Processes = processes;
    }

    /// <summary>The counts of this process alone, for a step in one process.</summary>
    internal static ObjectiveNormalizers Local(long[] sums, long[] maxima, long examples)
        => new(sums, maxima, 0, examples, 1);

    /// <summary>The number of processes the counts were summed over.</summary>
    internal int Processes { get; }

    /// <summary>The examples of the whole step (every part on every process).</summary>
    internal long Examples { get; }

    /// <summary>The index, in the whole step, of this process's first example (processes in rank order).</summary>
    internal long ExampleOffset { get; }

    /// <summary>The number of summed counts.</summary>
    internal int SumCount => _sums.Length;

    /// <summary>The number of maxima.</summary>
    internal int MaximumCount => _maxima.Length;

    /// <summary>Count <paramref name="index"/> summed over every process.</summary>
    internal long Sum(int index) => _sums[index];

    /// <summary>Count <paramref name="index"/>'s largest value over every process.</summary>
    internal long Max(int index) => _maxima[index];

    /// <summary>
    /// What a part divides by for count <paramref name="index"/>: <c>max(Sum / Processes, 1)</c>, detectron2's
    /// <c>torch.clamp(num_masks / get_world_size(), min=1)</c>; in one process <c>max(Sum, 1)</c>.
    /// </summary>
    internal double Divisor(int index) => Math.Max((double)_sums[index] / Processes, 1.0);
}

/// <summary>
/// The processes a training objective's normalizing counts are summed over while a distributed step evaluates it on the
/// current thread. Outside such a step (one process) <see cref="Reduce"/> returns this process's own counts.
/// </summary>
internal static class ObjectiveNormalizerScope<T>
{
    [ThreadStatic] private static DistributedTapeCoordinator<T>? t_coordinator;

    /// <summary>Whether an objective evaluated now sums its counts over more than one process.</summary>
    internal static bool AcrossProcesses => t_coordinator is { WorldSize: > 1 };

    /// <summary>
    /// Sums the counts of objectives evaluated on this thread over <paramref name="coordinator"/>'s processes until the
    /// returned scope is disposed (null or one process: this process's own counts).
    /// </summary>
    internal static IDisposable Begin(DistributedTapeCoordinator<T>? coordinator) => new Scope(coordinator);

    /// <summary>
    /// <paramref name="sums"/> summed and <paramref name="maxima"/> maxed over every process, with this process's place
    /// among <paramref name="examples"/> of every process. Every process must call it at the same point of the step, a
    /// process with no rows too (with empty counts). Across processes the objective is reported as one whose processes
    /// weigh the same (see <see cref="LossFunctions.MeanReductionCapture{T}.RecordProcessWeight"/>).
    /// </summary>
    internal static ObjectiveNormalizers Reduce(long[] sums, long[] maxima, long examples)
    {
        if (t_coordinator is not { WorldSize: > 1 } coordinator) return ObjectiveNormalizers.Local(sums, maxima, examples);
        LossFunctions.MeanReductionCapture<T>.RecordProcessWeight();
        return coordinator.ReduceObjectiveNormalizers(sums, maxima, examples);
    }

    private sealed class Scope : IDisposable
    {
        private readonly DistributedTapeCoordinator<T>? _outer;
        private bool _disposed;

        internal Scope(DistributedTapeCoordinator<T>? coordinator)
        {
            _outer = t_coordinator;
            t_coordinator = coordinator;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            t_coordinator = _outer;
        }
    }
}
