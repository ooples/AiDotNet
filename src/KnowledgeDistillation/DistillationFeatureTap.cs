using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Collects a model's named intermediate features for feature distillation
/// (<see cref="Models.Options.KnowledgeDistillationOptions{T, TInput, TOutput}.FeatureLayerPairs"/>).
/// </summary>
/// <remarks>
/// <para>
/// A model reports a feature that is not the output of one of its layers (SAM's image embedding, which its image
/// encoder assembles from many layers) with <see cref="Record"/> under a stable name. Nothing is kept unless a tap is
/// open on the current asynchronous flow, so the call costs one read of a counter when no distillation runs.
/// </para>
/// <para>
/// The student's tap keeps the live tensors, so a loss on them reaches the student's parameters on the gradient tape.
/// The teacher's tap keeps copies, because a prediction may return its intermediates to the tensor pool when it ends.
/// </para>
/// <para>
/// Taps nest: a feature reaches every open tap on the flow, not only the innermost, so two objectives that each read
/// the student's forward (feature matching and prompt-in-the-loop distillation together) both see it. A live tap
/// takes nothing recorded without gradients (a frozen teacher's forward under a no-grad scope), so a teacher that runs
/// while a student tap is open cannot stand in for the student's feature.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class DistillationFeatureTap<T> : IDisposable
{
    private static readonly AsyncLocal<DistillationFeatureTap<T>?> s_current = new();
    private static int s_open;

    private readonly DistillationFeatureTap<T>? _previous;
    private readonly bool _copy;
    private readonly Dictionary<string, Tensor<T>> _features = new(StringComparer.Ordinal);
    private bool _disposed;

    /// <summary>Opens a tap on the current flow.</summary>
    /// <param name="copy">Whether to keep copies of the recorded tensors (a teacher's) rather than the live ones (a student's).</param>
    internal DistillationFeatureTap(bool copy)
    {
        _copy = copy;
        Interlocked.Increment(ref s_open);
        _previous = s_current.Value;
        s_current.Value = this;
    }

    /// <summary>The features recorded since the tap opened, by name; a name recorded twice keeps the latest.</summary>
    internal IReadOnlyDictionary<string, Tensor<T>> Features => _features;

    /// <summary>Records <paramref name="value"/> as the feature <paramref name="name"/> when a tap is open.</summary>
    internal static void Record(string name, Tensor<T> value)
    {
        if (Volatile.Read(ref s_open) == 0 || value is null) return;
        bool withoutGradients = AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>.IsSuppressed;
        Tensor<T>? copy = null;
        for (var tap = s_current.Value; tap is not null; tap = tap._previous)
        {
            if (tap._disposed) continue;
            if (tap._copy)
                tap._features[name] = copy ??= value.Clone();
            else if (!withoutGradients)
                tap._features[name] = value;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        // The innermost tap still open becomes current again, whatever order nested taps are closed in.
        if (ReferenceEquals(s_current.Value, this))
        {
            var open = _previous;
            while (open is not null && open._disposed) open = open._previous;
            s_current.Value = open;
        }
        Interlocked.Decrement(ref s_open);
    }
}
