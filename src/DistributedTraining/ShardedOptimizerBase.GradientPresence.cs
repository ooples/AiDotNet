using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.DistributedTraining;

public abstract partial class ShardedOptimizerBase<T, TInput, TOutput>
{
    // The optimizer of a flat-vector step sees one vector and keeps one step count for it, so it cannot leave out a
    // parameter for one step. What it can do exactly is leave out the same parameters on every step: their moments stay
    // zero, and their values are put back after the update (decoupled weight decay would move them). A parameter that
    // has a gradient on some steps only needs a count and moments of its own, which this path does not have.
    [AiDotNet.Attributes.Scratch] private bool[]? _flatGradientPresence;

    /// <summary>
    /// The parameters of a flat gradient that have a gradient on any rank, agreed between the ranks at the cost of one
    /// reduced element per parameter. Null when the model does not report them.
    /// </summary>
    /// <exception cref="InvalidOperationException">The set differs from the previous step's.</exception>
    private protected IReadOnlyList<(int Length, bool HasGradient)>? AgreeOnGradientPresence(
        object model, Action<Vector<T>>? reduceFlags = null)
    {
        while (model is IShardedModel<T, TInput, TOutput> sharded) model = sharded.WrappedModel;
        if (model is not IGradientPresenceSource { LastGradientRuns: { Count: > 0 } runs }) return null;

        var present = new bool[runs.Count];
        if (WorldSize > 1)
        {
            var flags = new Vector<T>(runs.Count);
            Span<T> local = flags.AsWritableSpan();
            T one = NumOps.One, zero = NumOps.Zero;
            for (int i = 0; i < local.Length; i++) local[i] = runs[i].HasGradient ? one : zero;
            if (reduceFlags is null) Config.CommunicationBackend.AllReduce(flags, ReductionOperation.Max);
            else reduceFlags(flags);
            ReadOnlySpan<T> anyRank = flags.AsSpan();
            var comparer = EqualityComparer<T>.Default;
            for (int i = 0; i < present.Length; i++) present[i] = !comparer.Equals(anyRank[i], zero);
        }
        else
        {
            for (int i = 0; i < present.Length; i++) present[i] = runs[i].HasGradient;
        }

        if (_flatGradientPresence is { } previous && previous.Length == present.Length)
        {
            int changed = Enumerable.Range(0, present.Length).Count(i => present[i] != previous[i]);
            if (changed > 0)
            {
                throw new InvalidOperationException(
                    $"{GetType().Name} steps one flat parameter vector, so the same parameters must receive a gradient on " +
                    $"every step, but {changed} of {present.Length} changed since the previous step. Its optimizer keeps " +
                    "one step count and cannot leave a parameter out of a single step; taking the missing gradient as " +
                    "zero would still decay and move the weights. Train through the model's own training step with a " +
                    "distributed strategy, which steps each parameter separately, or use a new optimizer after freezing " +
                    "or unfreezing parameters.");
            }
        }

        _flatGradientPresence = present;
        return runs.Select((run, i) => (run.Length, present[i])).ToArray();
    }

    /// <summary>
    /// Puts back the values of the parameters without a gradient in <paramref name="updated"/>, a part of the flat
    /// parameter vector that starts at <paramref name="start"/>. Returns whether any value had changed.
    /// </summary>
    private protected static bool KeepParametersWithoutGradient(
        IReadOnlyList<(int Length, bool HasGradient)>? runs, Vector<T> original, Vector<T> updated, int start)
    {
        if (runs is null) return false;
        bool changed = false;
        ReadOnlySpan<T> before = original.AsSpan();
        Span<T> after = updated.AsWritableSpan();
        int end = start + Math.Min(before.Length, after.Length), runStart = 0;
        foreach (var (length, hasGradient) in runs)
        {
            int from = Math.Max(runStart, start), to = Math.Min(runStart + length, end);
            runStart += length;
            if (hasGradient || to <= from) continue;
            var source = before.Slice(from - start, to - from);
            var target = after.Slice(from - start, to - from);
            var comparer = EqualityComparer<T>.Default;
            for (int i = 0; i < source.Length && !changed; i++) changed = !comparer.Equals(source[i], target[i]);
            source.CopyTo(target);
        }

        return changed;
    }

    /// <summary>Puts back the values of the parameters without a gradient in an updated model.</summary>
    private protected static void KeepParametersWithoutGradient(
        IReadOnlyList<(int Length, bool HasGradient)>? runs, Vector<T> original, IFullModel<T, TInput, TOutput> updated)
    {
        if (runs is null || runs.All(run => run.HasGradient)) return;
        var parameterized = InterfaceGuard.Parameterizable(updated);
        var parameters = parameterized.GetParameters();
        if (parameters.Length == original.Length && KeepParametersWithoutGradient(runs, original, parameters, start: 0))
            parameterized.SetParameters(parameters);
    }
}
