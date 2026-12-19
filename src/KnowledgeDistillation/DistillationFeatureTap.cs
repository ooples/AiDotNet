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
/// Taps nest. A recording reaches the innermost open tap and every student tap around it, so two objectives that each
/// read the student's forward (feature matching and prompt-in-the-loop distillation) both see it. A teacher's tap, and
/// an <see cref="Isolated"/> scope, stop a recording there: what a teacher's forward reports never reaches the student
/// taps around it. Nested taps are disposed innermost first.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class DistillationFeatureTap<T> : IDisposable
{
    private static readonly AsyncLocal<DistillationFeatureTap<T>?> s_current = new();
    private static int s_open;

    private readonly DistillationFeatureTap<T>? _previous;
    private readonly bool _copy;
    private readonly bool _discard;
    private readonly Dictionary<string, Tensor<T>> _features = new(StringComparer.Ordinal);
    private bool _disposed;

    /// <summary>Opens a tap on the current flow.</summary>
    /// <param name="copy">Whether to keep copies of the recorded tensors (a teacher's) rather than the live ones (a student's).</param>
    internal DistillationFeatureTap(bool copy) : this(copy, discard: false)
    {
    }

    private DistillationFeatureTap(bool copy, bool discard)
    {
        _copy = copy;
        _discard = discard;
        Interlocked.Increment(ref s_open);
        _previous = s_current.Value;
        s_current.Value = this;
    }

    /// <summary>The features recorded since the tap opened, by name; a name recorded twice keeps the latest.</summary>
    internal IReadOnlyDictionary<string, Tensor<T>> Features => _features;

    /// <summary>
    /// Opens a scope whose recordings are dropped and reach no tap around it: for a teacher's forward run while a
    /// student's tap is open.
    /// </summary>
    internal static DistillationFeatureTap<T> Isolated() => new(copy: false, discard: true);

    /// <summary>Records <paramref name="value"/> as the feature <paramref name="name"/> when a tap is open: in the
    /// innermost tap and the student taps around it, up to the first teacher tap or isolated scope.</summary>
    internal static void Record(string name, Tensor<T> value)
    {
        if (Volatile.Read(ref s_open) == 0 || value is null) return;
        for (var tap = s_current.Value; tap is not null; tap = tap._previous)
        {
            if (tap._disposed) continue;
            if (tap._discard) return;
            tap._features[name] = tap._copy ? value.Clone() : value;
            if (tap._copy) return;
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
