using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.DistributedTraining;

/// <summary>
/// Norms of whole parameters for an optimizer that scales each parameter by them (LAMB, LARS) while a rank holds only
/// segments of the parameters. A contiguous shard layout splits at most one parameter at each boundary between two
/// ranks, so a step reduces two numbers per split parameter in one <c>AllReduce</c>, and none when no parameter is split.
/// </summary>
/// <typeparam name="T">The numeric element type.</typeparam>
internal sealed class ShardedParameterNorms<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly ICommunicationBackend<T> _backend;
    private readonly int[] _parameterRanks;

    // By canonical parameter index: the parameter's place among the split parameters, or -1.
    private readonly int[] _splitSlots;
    private readonly Dictionary<Tensor<T>, int> _segments = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly Vector<T> _squares;
    private bool _reduced;

    /// <param name="backend">The communication backend of the ranks that share the parameters.</param>
    /// <param name="parameters">The parameters in canonical order, laid end to end over the shards.</param>
    /// <param name="shardSize">The elements each rank owns.</param>
    public ShardedParameterNorms(ICommunicationBackend<T> backend, IReadOnlyList<Tensor<T>> parameters, int shardSize)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        _parameterRanks = new int[parameters.Count];
        _splitSlots = new int[parameters.Count];
        long start = 0;
        int splitCount = 0;
        for (int i = 0; i < parameters.Count; i++)
        {
            long end = start + parameters[i].Length;
            bool split = shardSize > 0 && end > start && start / shardSize != (end - 1) / shardSize;
            _parameterRanks[i] = parameters[i].Rank;
            _splitSlots[i] = split ? splitCount++ : -1;
            start = end;
        }

        _squares = new Vector<T>(2 * splitCount);
    }

    /// <summary>The parameters that more than one rank holds a part of.</summary>
    public int SplitParameterCount => _squares.Length / 2;

    /// <summary>Names the parameter that <paramref name="segment"/> is a part of.</summary>
    public void AddSegment(Tensor<T> segment, int parameterIndex) => _segments[segment] = parameterIndex;

    /// <summary>The rank (number of dimensions) of the parameter <paramref name="segment"/> is a part of.</summary>
    public int ParameterRank(Tensor<T> segment) => _parameterRanks[_segments[segment]];

    /// <summary>Whether other ranks hold parts of the same parameter, so its norms need <see cref="Reduce"/>.</summary>
    public bool IsSplit(Tensor<T> segment) => _splitSlots[_segments[segment]] >= 0;

    /// <summary>Starts a step: no squares are recorded yet.</summary>
    public void BeginStep()
    {
        _squares.AsWritableSpan().Clear();
        _reduced = false;
    }

    /// <summary>Records this rank's part of the two sums of squares the optimizer needs for a split parameter.</summary>
    public void SetSquares(Tensor<T> segment, double first, double second)
    {
        int slot = _splitSlots[_segments[segment]];
        Span<T> squares = _squares.AsWritableSpan();
        squares[2 * slot] = NumOps.FromDouble(first);
        squares[(2 * slot) + 1] = NumOps.FromDouble(second);
    }

    /// <summary>
    /// Sums the recorded squares over all ranks, once per step however often it is called. Every rank must call it,
    /// also one without a segment.
    /// </summary>
    public void Reduce()
    {
        if (_reduced) return;
        _reduced = true;
        if (_squares.Length > 0 && _backend.WorldSize > 1) _backend.AllReduce(_squares, ReductionOperation.Sum);
    }

    /// <summary>The two norms of the whole parameter, after <see cref="Reduce"/>.</summary>
    public (T First, T Second) Norms(Tensor<T> segment)
    {
        int slot = _splitSlots[_segments[segment]];
        ReadOnlySpan<T> squares = _squares.AsSpan();
        return (NumOps.FromDouble(Math.Sqrt(NumOps.ToDouble(squares[2 * slot]))),
            NumOps.FromDouble(Math.Sqrt(NumOps.ToDouble(squares[(2 * slot) + 1]))));
    }
}
