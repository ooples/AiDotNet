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
    // Every channel's samples that the enhancement needs, and how many of them already came out.
    private T[][] _kept = [];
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

    /// <summary>Takes the next <c>[samples]</c> or <c>[channels, samples]</c> and returns those that are finished, which can be none.</summary>
    internal Tensor<T> Process(Tensor<T> chunk)
    {
        if (chunk is null) throw new ArgumentNullException(nameof(chunk));
        if (chunk.Rank is not (1 or 2)) throw new ArgumentException($"Expected [samples] or [channels, samples], got {chunk.Rank} axes.", nameof(chunk));
        int channels = chunk.Rank == 1 ? 1 : chunk.Shape[0], size = chunk.Shape[chunk.Rank - 1];
        if (_kept.Length > 0 && _kept.Length != channels)
            throw new ArgumentException($"The recording has {_kept.Length} channels so far, but this chunk has {channels}.", nameof(chunk));
        Tensor<T> Joined(IEnumerable<T[]> rows, int samples) => new(rows.SelectMany(row => row).ToArray(), chunk.Rank == 1 ? [samples] : [channels, samples]);

        var values = chunk.ToArray();
        // Becomes the state once it is accepted, so that a refused chunk leaves no trace.
        var kept = Enumerable.Range(0, channels)
            .Select(c => (_kept.Length > 0 ? _kept[c] : []).Concat(values.Skip(c * size).Take(size)).ToArray()).ToArray();
        int length = kept.Length > 0 ? kept[0].Length : 0, ready = length - Latency, from = _done;
        if (ready <= from)
        {
            _kept = kept;
            return Joined([], 0);
        }

        var clean = _enhance(Joined(kept, length)).ToArray();
        if (clean.Length != channels * length) throw new InvalidOperationException($"The enhancement returned {clean.Length} samples for {channels} x {length}.");
        int old = Math.Max(0, ready - _context);
        _kept = kept.Select(row => row.Skip(old).ToArray()).ToArray();
        _done = ready - old;
        return Joined(Enumerable.Range(0, channels).Select(c => clean.Skip((c * length) + from).Take(ready - from).ToArray()), ready - from);
    }

    /// <summary>Forgets the recording so far.</summary>
    internal void Reset()
    {
        _kept = [];
        _done = 0;
    }
}
