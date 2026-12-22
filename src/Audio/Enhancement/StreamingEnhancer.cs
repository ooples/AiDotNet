using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Cleans a recording that arrives in chunks: every chunk is enhanced together with the second before it, and a sample comes out
/// once enough of what follows it is known.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A piece of sound is hard to clean on its own. This class remembers what came before it, so the pieces
/// fit together without a break. The result lags behind by <see cref="Latency"/> samples.</para>
/// </remarks>
internal sealed class StreamingEnhancer<T>
{
    private readonly Func<Tensor<T>, Tensor<T>> _enhance;
    private readonly int _context;
    // Samples the enhancement needs, and how many of them already came out.
    private T[] _kept = [];
    private int _done;

    /// <summary>Initializes the stream.</summary>
    /// <param name="enhance">Cleans a recording and keeps its length.</param>
    /// <param name="context">Samples before a chunk that it is enhanced with.</param>
    /// <param name="latency">Samples that have to follow a sample before it comes out.</param>
    internal StreamingEnhancer(Func<Tensor<T>, Tensor<T>> enhance, int context, int latency)
    {
        _enhance = enhance ?? throw new ArgumentNullException(nameof(enhance));
        if (context < 0) throw new ArgumentOutOfRangeException(nameof(context));
        if (latency < 0) throw new ArgumentOutOfRangeException(nameof(latency));
        _context = context;
        Latency = latency;
    }

    /// <summary>How many samples the result lags behind.</summary>
    internal int Latency { get; }

    /// <summary>Takes the next samples and returns those that are finished, which can be none.</summary>
    internal Tensor<T> Process(Tensor<T> chunk)
    {
        if (chunk is null) throw new ArgumentNullException(nameof(chunk));
        var kept = _kept.Concat(chunk.ToArray()).ToArray();
        int ready = kept.Length - Latency;
        if (ready <= _done)
        {
            _kept = kept;
            return new Tensor<T>([0]);
        }

        var clean = _enhance(new Tensor<T>(kept, [kept.Length])).ToArray();
        if (clean.Length != kept.Length) throw new InvalidOperationException($"The enhancement returned {clean.Length} samples for {kept.Length}.");
        var finished = clean.Skip(_done).Take(ready - _done).ToArray();
        int old = Math.Max(0, ready - _context);
        _kept = kept.Skip(old).ToArray();
        _done = ready - old;
        return new Tensor<T>(finished, [finished.Length]);
    }

    /// <summary>Forgets the recording so far.</summary>
    internal void Reset()
    {
        _kept = [];
        _done = 0;
    }
}
