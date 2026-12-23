using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.DistributedTraining;

/// <summary>
/// The parameters one rank steps when an optimizer's update needs whole parameters (Muon orthogonalizes the matrix,
/// Adafactor averages its rows and columns, ScaledAdam keeps its rms, D-Adaptation sums over all of them). Every
/// parameter has one owning rank, which keeps its state. The largest parameter goes first, each to the rank with the
/// fewest elements so far, so the largest rank holds at most the average plus one parameter.
/// </summary>
/// <typeparam name="T">The numeric element type.</typeparam>
internal sealed class WholeParameterShard<T>
{
    // A double as base-128 digits, which every element type and a sum with zeros carry exactly.
    private const int Digits = 10;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly ICommunicationBackend<T> _backend;
    private readonly int _rank;
    private readonly int[] _owners;
    private readonly Tensor<T>[][] _parametersByRank;
    private readonly Dictionary<Tensor<T>, int> _indices = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <param name="backend">The communication backend of the ranks that share the parameters.</param>
    /// <param name="parameters">The parameters in canonical order, the same on every rank.</param>
    /// <param name="rank">This rank.</param>
    /// <param name="worldSize">The number of ranks.</param>
    public WholeParameterShard(ICommunicationBackend<T> backend, Tensor<T>[] parameters, int rank, int worldSize)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        Parameters = parameters ?? throw new ArgumentNullException(nameof(parameters));
        _rank = rank;
        _owners = new int[parameters.Length];

        var bySize = new int[parameters.Length];
        for (int i = 0; i < bySize.Length; i++)
        {
            bySize[i] = i;
            _indices[parameters[i]] = i;
        }
        Array.Sort(bySize, (a, b) => parameters[a].Length != parameters[b].Length
            ? parameters[b].Length.CompareTo(parameters[a].Length)
            : a.CompareTo(b));

        var elements = new long[Math.Max(1, worldSize)];
        foreach (int index in bySize)
        {
            int owner = 0;
            for (int r = 1; r < elements.Length; r++)
                if (elements[r] < elements[owner]) owner = r;
            _owners[index] = owner;
            elements[owner] += parameters[index].Length;
        }

        _parametersByRank = new Tensor<T>[elements.Length][];
        for (int r = 0; r < elements.Length; r++)
        {
            var owned = new List<Tensor<T>>();
            for (int i = 0; i < parameters.Length; i++)
                if (_owners[i] == r) owned.Add(parameters[i]);
            _parametersByRank[r] = owned.ToArray();
            LargestRankElements = Math.Max(LargestRankElements, checked((int)elements[r]));
        }
    }

    /// <summary>All parameters, in canonical order.</summary>
    public Tensor<T>[] Parameters { get; }

    /// <summary>The elements of the rank that owns most: what every rank contributes to the gather of the weights.</summary>
    public int LargestRankElements { get; }

    /// <summary>The parameters this rank steps.</summary>
    public Tensor<T>[] Owned => _parametersByRank[_rank];

    /// <summary>The parameters <paramref name="rank"/> steps, in canonical order.</summary>
    public Tensor<T>[] OwnedBy(int rank) => _parametersByRank[rank];

    /// <summary>Whether this rank steps the parameter at a canonical index.</summary>
    public bool Owns(int parameterIndex)
        => parameterIndex >= 0 && parameterIndex < _owners.Length && _owners[parameterIndex] == _rank;

    /// <summary>
    /// The values the owning ranks computed for their parameters, <paramref name="width"/> per parameter, laid out over
    /// all parameters in canonical order. The exchange is exact, so summing them in that order gives every rank the
    /// one-process sum. Costs one <c>AllReduce</c> of ten elements per value; every rank must call it.
    /// </summary>
    /// <param name="parameters">The parameters this rank has values for.</param>
    /// <param name="values">Their values, <paramref name="width"/> each.</param>
    /// <param name="width">The values per parameter.</param>
    public double[] GatherPerParameter(IReadOnlyList<Tensor<T>> parameters, double[] values, int width)
    {
        var all = new double[checked(Parameters.Length * width)];
        for (int k = 0; k < parameters.Count; k++)
            Array.Copy(values, k * width, all, _indices[parameters[k]] * width, width);
        if (_backend.WorldSize <= 1 || all.Length == 0) return all;

        var digits = new Vector<T>(checked(all.Length * Digits));
        ToDigits(all, digits.AsWritableSpan());
        _backend.AllReduce(digits, ReductionOperation.Sum);
        FromDigits(digits.AsSpan(), all);
        return all;
    }

    [AiDotNet.Attributes.ScalarKernel("a few scalars per parameter and step, split into 7-bit digits for an exact reduction")]
    private static void ToDigits(double[] values, Span<T> digits)
    {
        for (int i = 0; i < digits.Length; i++)
        {
            ulong bits = unchecked((ulong)BitConverter.DoubleToInt64Bits(values[i / Digits]));
            digits[i] = NumOps.FromDouble((double)((bits >> (7 * (i % Digits))) & 0x7FUL));
        }
    }

    [AiDotNet.Attributes.ScalarKernel("a few scalars per parameter and step, joined from 7-bit digits after an exact reduction")]
    private static void FromDigits(ReadOnlySpan<T> digits, double[] values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            ulong bits = 0;
            for (int d = 0; d < Digits; d++)
                bits |= (ulong)Math.Round(NumOps.ToDouble(digits[(i * Digits) + d])) << (7 * d);
            values[i] = BitConverter.Int64BitsToDouble(unchecked((long)bits));
        }
    }
}
