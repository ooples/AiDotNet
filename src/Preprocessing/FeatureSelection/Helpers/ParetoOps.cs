using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection.Helpers;

/// <summary>
/// Engine-op building blocks of the multi-objective subset searches (NSGA-II, SPEA2, MOEA/D): Pareto dominance,
/// non-dominated fronts, crowding distance and the binary-mask variation operators. The two objectives are a
/// gain to maximize and a cost to minimize.
/// </summary>
internal static class ParetoOps
{
    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// D [m, m] with D[i, j] = 1 when solution i dominates j: gain_i &gt;= gain_j and cost_i &lt;= cost_j with at
    /// least one strict.
    /// </summary>
    public static Tensor<T> Dominance<T>(Tensor<T> gain, Tensor<T> cost)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(gain) && IsDense(cost) && gain.Length == cost.Length)
        {
            int len = gain.Length;
            var result = new Tensor<T>(new[] { len, len });
            if (len > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gain.AsSpan()));
                    ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cost.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < len; i++)
                    {
                        double gi = Unsafe.Add(ref gRef, i);
                        double ci = Unsafe.Add(ref cRef, i);
                        int rowOff = i * len;
                        for (int j = 0; j < len; j++)
                        {
                            double gj = Unsafe.Add(ref gRef, j);
                            double cj = Unsafe.Add(ref cRef, j);
                            if (gi >= gj && ci <= cj && (gi > gj || ci < cj))
                            {
                                Unsafe.Add(ref dRef, rowOff + j) = 1.0;
                            }
                        }
                    }
                }
                else
                {
                    ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gain.AsSpan()));
                    ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cost.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < len; i++)
                    {
                        float gi = Unsafe.Add(ref gRef, i);
                        float ci = Unsafe.Add(ref cRef, i);
                        int rowOff = i * len;
                        for (int j = 0; j < len; j++)
                        {
                            float gj = Unsafe.Add(ref gRef, j);
                            float cj = Unsafe.Add(ref cRef, j);
                            if (gi >= gj && ci <= cj && (gi > gj || ci < cj))
                            {
                                Unsafe.Add(ref dRef, rowOff + j) = 1.0f;
                            }
                        }
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = gain.Length;
        var shape = new[] { m, m };
        var giT = engine.TensorBroadcastTo(engine.Reshape(gain, new[] { m, 1 }), shape);
        var gjT = engine.TensorBroadcastTo(engine.Reshape(gain, new[] { 1, m }), shape);
        var ciT = engine.TensorBroadcastTo(engine.Reshape(cost, new[] { m, 1 }), shape);
        var cjT = engine.TensorBroadcastTo(engine.Reshape(cost, new[] { 1, m }), shape);
        var noWorse = engine.TensorMultiply(engine.TensorGreaterEqual(giT, gjT), engine.TensorGreaterEqual(cjT, ciT));
        var better = engine.TensorClamp(
            engine.TensorAdd(engine.TensorGreaterThan(giT, gjT), engine.TensorLessThan(ciT, cjT)), ops.Zero, ops.One);
        return engine.TensorMultiply(noWorse, better);
    }

    /// <summary>
    /// The non-dominated fronts of Deb et al. (2002) from a dominance matrix: front k holds the solutions dominated
    /// only by solutions of earlier fronts. <paramref name="rank"/> [m] is the front index of each solution.
    /// </summary>
    public static List<int[]> Fronts<T>(Tensor<T> dominance, out Tensor<T> rank)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(dominance) && dominance.Shape.Length == 2 && dominance.Shape[0] == dominance.Shape[1])
        {
            return FrontsDirect(dominance, out rank);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = dominance.Shape[0];
        var remaining = PreprocessingTensorOps.Filled(new[] { m }, ops.One);
        rank = new Tensor<T>(new[] { m });
        var fronts = new List<int[]>();
        while (PopulationSearchOps.Any(remaining))
        {
            // dominators[j] = number of remaining solutions that dominate j
            var dominators = engine.Reshape(
                engine.TensorMatMul(engine.Reshape(remaining, new[] { 1, m }), dominance), new[] { m });
            var front = engine.TensorMultiply(remaining, engine.TensorEquals(dominators, ops.Zero));
            fronts.Add(PreprocessingTensorOps.MaskPositions(front));
            remaining = engine.TensorSubtract(remaining, front);
            rank = engine.TensorAdd(rank, remaining);
        }

        return fronts;
    }

    private static List<int[]> FrontsDirect<T>(Tensor<T> dominance, out Tensor<T> rank)
    {
        int m = dominance.Shape[0];
        rank = new Tensor<T>(new[] { m });
        var fronts = new List<int[]>();
        if (m == 0)
        {
            return fronts;
        }

        int[] inDegree = ArrayPool<int>.Shared.Rent(m);
        int[] current = ArrayPool<int>.Shared.Rent(m);
        int[] next = ArrayPool<int>.Shared.Rent(m);
        try
        {
            Array.Clear(inDegree, 0, m);
            int curCount = 0;

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dominance.AsSpan()));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rank.AsWritableSpan()));
                for (int i = 0; i < m; i++)
                {
                    int rowOff = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        if (Unsafe.Add(ref dRef, rowOff + j) != 0.0)
                        {
                            inDegree[j]++;
                        }
                    }
                }

                for (int j = 0; j < m; j++)
                {
                    if (inDegree[j] == 0)
                    {
                        current[curCount++] = j;
                    }
                }

                int frontIdx = 0;
                while (curCount > 0)
                {
                    Array.Sort(current, 0, curCount);
                    var frontArr = new int[curCount];
                    Array.Copy(current, 0, frontArr, 0, curCount);
                    fronts.Add(frontArr);

                    int nextCount = 0;
                    double rankVal = frontIdx;
                    for (int k = 0; k < curCount; k++)
                    {
                        int i = current[k];
                        Unsafe.Add(ref rRef, i) = rankVal;
                        int rowOff = i * m;
                        for (int j = 0; j < m; j++)
                        {
                            if (Unsafe.Add(ref dRef, rowOff + j) != 0.0 && --inDegree[j] == 0)
                            {
                                next[nextCount++] = j;
                            }
                        }
                    }

                    var tmp = current;
                    current = next;
                    next = tmp;
                    curCount = nextCount;
                    frontIdx++;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dominance.AsSpan()));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rank.AsWritableSpan()));
                for (int i = 0; i < m; i++)
                {
                    int rowOff = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        if (Unsafe.Add(ref dRef, rowOff + j) != 0.0f)
                        {
                            inDegree[j]++;
                        }
                    }
                }

                for (int j = 0; j < m; j++)
                {
                    if (inDegree[j] == 0)
                    {
                        current[curCount++] = j;
                    }
                }

                int frontIdx = 0;
                while (curCount > 0)
                {
                    Array.Sort(current, 0, curCount);
                    var frontArr = new int[curCount];
                    Array.Copy(current, 0, frontArr, 0, curCount);
                    fronts.Add(frontArr);

                    int nextCount = 0;
                    float rankVal = frontIdx;
                    for (int k = 0; k < curCount; k++)
                    {
                        int i = current[k];
                        Unsafe.Add(ref rRef, i) = rankVal;
                        int rowOff = i * m;
                        for (int j = 0; j < m; j++)
                        {
                            if (Unsafe.Add(ref dRef, rowOff + j) != 0.0f && --inDegree[j] == 0)
                            {
                                next[nextCount++] = j;
                            }
                        }
                    }

                    var tmp = current;
                    current = next;
                    next = tmp;
                    curCount = nextCount;
                    frontIdx++;
                }
            }

            return fronts;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(inDegree);
            ArrayPool<int>.Shared.Return(current);
            ArrayPool<int>.Shared.Return(next);
        }
    }

    /// <summary>
    /// Crowding distance of Deb et al. (2002) of every solution, computed within its front: per objective the
    /// front is sorted, both boundary solutions get an infinite distance (here the largest value of
    /// <typeparamref name="T"/>) and every interior one adds (f[next] - f[previous]) / (f_max - f_min).
    /// </summary>
    public static Tensor<T> CrowdingDistance<T>(IReadOnlyList<int[]> fronts, params Tensor<T>[] objectives)
    {
        if (CanUseDirectCpuReal<T>() && objectives.Length > 0 && AllDense(objectives))
        {
            return CrowdingDistanceDirect(fronts, objectives);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = objectives[0].Length;
        var distance = new Tensor<T>(new[] { m });
        var boundary = new Tensor<T>(new[] { m });
        foreach (var front in fronts)
        {
            int count = front.Length;
            if (count == 0)
                continue;

            if (count <= 2)
            {
                boundary = PopulationSearchOps.ScatterAt(
                    boundary, front, PreprocessingTensorOps.Filled(new[] { count }, ops.One));
                continue;
            }

            var members = new Tensor<int>((int[])front.Clone(), new[] { count });
            foreach (var values in objectives.Select(objective => engine.TensorIndexSelect(objective, members, 0)))
            {
                var order = PreprocessingTensorOps.StableOrder(values, descending: false);
                var sorted = engine.TensorIndexSelect(values, new Tensor<int>((int[])order.Clone(), new[] { count }), 0);
                var sortedMembers = new int[count];
                for (int r = 0; r < count; r++)
                    sortedMembers[r] = front[order[r]];

                boundary = PopulationSearchOps.ScatterAt(
                    boundary, new[] { sortedMembers[0], sortedMembers[count - 1] },
                    PreprocessingTensorOps.Filled(new[] { 2 }, ops.One));

                var range = engine.TensorSubtract(
                    engine.TensorSlice(sorted, new[] { count - 1 }, new[] { 1 }),
                    engine.TensorSlice(sorted, new[] { 0 }, new[] { 1 }));
                if (!PopulationSearchOps.Greater(range, new Tensor<T>(new[] { 1 })))
                    continue;

                var gaps = engine.TensorSubtract(
                    engine.TensorSlice(sorted, new[] { 2 }, new[] { count - 2 }),
                    engine.TensorSlice(sorted, new[] { 0 }, new[] { count - 2 }));
                var interior = engine.TensorDivide(gaps, engine.TensorBroadcastTo(range, new[] { count - 2 }));
                var interiorMembers = new int[count - 2];
                Array.Copy(sortedMembers, 1, interiorMembers, 0, count - 2);
                distance = engine.TensorAdd(
                    distance, PopulationSearchOps.ScatterAt(new Tensor<T>(new[] { m }), interiorMembers, interior));
            }
        }

        return engine.TensorWhere(
            engine.TensorGreaterThan(boundary, ops.Zero),
            PreprocessingTensorOps.Filled(new[] { m }, ops.MaxValue),
            distance);
    }

    private static bool AllDense<T>(Tensor<T>[] tensors)
    {
        for (int i = 0; i < tensors.Length; i++)
        {
            if (!IsDense(tensors[i])) return false;
        }

        return true;
    }

    private static Tensor<T> CrowdingDistanceDirect<T>(IReadOnlyList<int[]> fronts, Tensor<T>[] objectives)
    {
        int m = objectives[0].Length;
        var distance = new Tensor<T>(new[] { m });
        if (m == 0)
        {
            return distance;
        }

        int maxFront = 0;
        for (int f = 0; f < fronts.Count; f++)
        {
            if (fronts[f].Length > maxFront) maxFront = fronts[f].Length;
        }

        bool[] boundary = ArrayPool<bool>.Shared.Rent(m);
        int[] order = maxFront > 2 ? ArrayPool<int>.Shared.Rent(maxFront) : Array.Empty<int>();
        double[] values = maxFront > 2 ? ArrayPool<double>.Shared.Rent(maxFront) : Array.Empty<double>();
        try
        {
            Array.Clear(boundary, 0, m);
            if (typeof(T) == typeof(double))
            {
                ref double distRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(distance.AsWritableSpan()));
                for (int f = 0; f < fronts.Count; f++)
                {
                    var front = fronts[f];
                    int count = front.Length;
                    if (count == 0) continue;
                    if (count <= 2)
                    {
                        for (int r = 0; r < count; r++) boundary[front[r]] = true;
                        continue;
                    }

                    for (int o = 0; o < objectives.Length; o++)
                    {
                        ref double objRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(objectives[o].AsSpan()));
                        for (int r = 0; r < count; r++)
                        {
                            values[r] = Unsafe.Add(ref objRef, front[r]);
                            order[r] = r;
                        }

                        HeapSortAscendingStable(values, order, count);
                        boundary[front[order[0]]] = true;
                        boundary[front[order[count - 1]]] = true;
                        double range = values[order[count - 1]] - values[order[0]];
                        if (!(range > 0.0)) continue;
                        // Divide by the range rather than multiply by 1/range: a subnormal range has an
                        // infinite reciprocal, which would rank interior members above the boundary sentinel.
                        for (int r = 1; r < count - 1; r++)
                        {
                            Unsafe.Add(ref distRef, front[order[r]]) += (values[order[r + 1]] - values[order[r - 1]]) / range;
                        }
                    }
                }

                for (int i = 0; i < m; i++)
                {
                    if (boundary[i]) Unsafe.Add(ref distRef, i) = double.MaxValue;
                }
            }
            else
            {
                ref float distRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(distance.AsWritableSpan()));
                for (int f = 0; f < fronts.Count; f++)
                {
                    var front = fronts[f];
                    int count = front.Length;
                    if (count == 0) continue;
                    if (count <= 2)
                    {
                        for (int r = 0; r < count; r++) boundary[front[r]] = true;
                        continue;
                    }

                    for (int o = 0; o < objectives.Length; o++)
                    {
                        ref float objRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(objectives[o].AsSpan()));
                        for (int r = 0; r < count; r++)
                        {
                            values[r] = Unsafe.Add(ref objRef, front[r]);
                            order[r] = r;
                        }

                        HeapSortAscendingStable(values, order, count);
                        boundary[front[order[0]]] = true;
                        boundary[front[order[count - 1]]] = true;
                        float range = (float)values[order[count - 1]] - (float)values[order[0]];
                        if (!(range > 0.0f)) continue;
                        for (int r = 1; r < count - 1; r++)
                        {
                            Unsafe.Add(ref distRef, front[order[r]]) += ((float)values[order[r + 1]] - (float)values[order[r - 1]]) / range;
                        }
                    }
                }

                for (int i = 0; i < m; i++)
                {
                    if (boundary[i]) Unsafe.Add(ref distRef, i) = float.MaxValue;
                }
            }

            return distance;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(boundary);
            if (order.Length > 0) ArrayPool<int>.Shared.Return(order);
            if (values.Length > 0) ArrayPool<double>.Shared.Return(values);
        }
    }

    private static void HeapSortAscendingStable(double[] values, int[] order, int count)
    {
        for (int i = (count >> 1) - 1; i >= 0; i--)
        {
            SiftDownAscending(values, order, i, count);
        }

        for (int end = count - 1; end > 0; end--)
        {
            int tmp = order[0];
            order[0] = order[end];
            order[end] = tmp;
            SiftDownAscending(values, order, 0, end);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SiftDownAscending(double[] values, int[] order, int root, int count)
    {
        int half = count >> 1;
        while (root < half)
        {
            int child = (root << 1) + 1;
            int right = child + 1;
            if (right < count && IsGreaterAscending(values, order[right], order[child]))
            {
                child = right;
            }

            if (!IsGreaterAscending(values, order[child], order[root]))
            {
                break;
            }

            int tmp = order[root];
            order[root] = order[child];
            order[child] = tmp;
            root = child;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsGreaterAscending(double[] values, int a, int b)
    {
        double va = values[a];
        double vb = values[b];
        return va > vb || (va == vb && a > b);
    }

    /// <summary>
    /// Random initial subsets [m, p]: each row selects between 1 and <paramref name="maxCount"/> features
    /// (uniformly many), chosen uniformly without replacement.
    /// </summary>
    public static Tensor<T> RandomSubsets<T>(Random random, int m, int p, int maxCount)
    {
        if (CanUseDirectCpuReal<T>() && m >= 0 && p >= 0)
        {
            var result = new Tensor<T>(new[] { m, p });
            if (m == 0 || p == 0) return result;
            int lim = Math.Max(1, Math.Min(p, maxCount));
            double[] keys = ArrayPool<double>.Shared.Rent(p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                if (typeof(T) == typeof(double))
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < m; i++)
                    {
                        int count = random.Next(1, lim + 1);
                        for (int j = 0; j < p; j++)
                        {
                            keys[j] = random.NextDouble();
                            order[j] = j;
                        }

                        HeapSortAscendingStable(keys, order, p);
                        int rowOff = i * p;
                        for (int r = 0; r < count; r++)
                        {
                            Unsafe.Add(ref dRef, rowOff + order[r]) = 1.0;
                        }
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < m; i++)
                    {
                        int count = random.Next(1, lim + 1);
                        for (int j = 0; j < p; j++)
                        {
                            keys[j] = (float)random.NextDouble();
                            order[j] = j;
                        }

                        HeapSortAscendingStable(keys, order, p);
                        int rowOff = i * p;
                        for (int r = 0; r < count; r++)
                        {
                            Unsafe.Add(ref dRef, rowOff + order[r]) = 1.0f;
                        }
                    }
                }

                return result;
            }
            finally
            {
                ArrayPool<double>.Shared.Return(keys);
                ArrayPool<int>.Shared.Return(order);
            }
        }

        var engine = AiDotNetEngine.Current;
        int limit = Math.Max(1, Math.Min(p, maxCount));
        var rows = new Tensor<T>[m];
        for (int i = 0; i < m; i++)
        {
            int count = random.Next(1, limit + 1);
            var keys = PopulationSearchOps.Uniform<T>(random, p);
            rows[i] = engine.Reshape(
                PopulationSearchOps.IndexMask<T>(PreprocessingTensorOps.BottomKIndicesSorted(keys, count), p),
                new[] { 1, p });
        }

        return engine.TensorConcatenate(rows, 0);
    }

    /// <summary>One-point crossover: the child takes positions below <paramref name="point"/> from the first parent.</summary>
    public static Tensor<T> OnePointCrossover<T>(Tensor<T> first, Tensor<T> second, int point)
    {
        if (CanUseDirectCpu<T>() && IsDense(first) && IsDense(second) && first.Length == second.Length)
        {
            int len = first.Length;
            var result = new Tensor<T>(first.Shape.ToArray());
            int split = Math.Max(0, Math.Min(len, point));
            var dst = result.AsWritableSpan();
            if (split > 0) first.AsSpan().Slice(0, split).CopyTo(dst.Slice(0, split));
            if (split < len) second.AsSpan().Slice(split, len - split).CopyTo(dst.Slice(split, len - split));
            return result;
        }

        var engine = AiDotNetEngine.Current;
        int p = first.Length;
        // positions compared as int: in Half the positions past 2048 are not exact and land on the wrong side
        var head = engine.TensorLessThan(engine.TensorArange<int>(0, p, 1), point).Cast<T>();
        return engine.TensorWhere(head, first, second);
    }

    /// <summary>Uniform crossover: position j comes from the first parent when <paramref name="draws"/>[j] &lt; 1/2.</summary>
    public static Tensor<T> UniformCrossover<T>(Tensor<T> first, Tensor<T> second, Tensor<T> draws)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(first) && IsDense(second) && IsDense(draws)
            && first.Length == second.Length && first.Length == draws.Length)
        {
            int len = first.Length;
            var result = new Tensor<T>(first.Shape.ToArray());
            if (typeof(T) == typeof(double))
            {
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(first.AsSpan()));
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(second.AsSpan()));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(draws.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < len; i++)
                {
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref rRef, i) < 0.5 ? Unsafe.Add(ref aRef, i) : Unsafe.Add(ref bRef, i);
                }
            }
            else
            {
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(first.AsSpan()));
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(second.AsSpan()));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(draws.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < len; i++)
                {
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref rRef, i) < 0.5f ? Unsafe.Add(ref aRef, i) : Unsafe.Add(ref bRef, i);
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        return engine.TensorWhere(engine.TensorLessThan(draws, ops.FromDouble(0.5)), first, second);
    }

    /// <summary>Bit-flip mutation: position j flips when <paramref name="draws"/>[j] &lt; <paramref name="rate"/>.</summary>
    public static Tensor<T> BitFlip<T>(Tensor<T> mask, Tensor<T> draws, double rate)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(mask) && IsDense(draws) && mask.Length == draws.Length)
        {
            int len = mask.Length;
            var result = new Tensor<T>(mask.Shape.ToArray());
            if (typeof(T) == typeof(double))
            {
                ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(draws.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < len; i++)
                {
                    double mv = Unsafe.Add(ref mRef, i);
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref rRef, i) < rate ? 1.0 - mv : mv;
                }
            }
            else
            {
                float rateF = (float)rate;
                ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(draws.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < len; i++)
                {
                    float mv = Unsafe.Add(ref mRef, i);
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref rRef, i) < rateF ? 1.0f - mv : mv;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        return engine.TensorWhere(
            engine.TensorLessThan(draws, ops.FromDouble(rate)), PreprocessingTensorOps.OneMinus(mask), mask);
    }

    /// <summary>Selects one uniformly drawn feature when <paramref name="mask"/> selects nothing.</summary>
    public static Tensor<T> EnsureNonEmpty<T>(Tensor<T> mask, Random random) =>
        PopulationSearchOps.Any(mask) ? mask : FeatureSelectionTensorOps.OneHot<T>(random.Next(mask.Length), mask.Length);

    /// <summary>The smallest value of a [m] tensor as a [1] tensor.</summary>
    public static Tensor<T> Min<T>(Tensor<T> values)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(values) && values.Length > 0)
        {
            var result = new Tensor<T>(new[] { 1 });
            int len = values.Length;
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                double best = sRef;
                for (int i = 1; i < len; i++)
                {
                    double v = Unsafe.Add(ref sRef, i);
                    if (v < best) best = v;
                }

                Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = best;
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                float best = sRef;
                for (int i = 1; i < len; i++)
                {
                    float v = Unsafe.Add(ref sRef, i);
                    if (v < best) best = v;
                }

                Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = best;
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        return engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(values), new[] { 0 }, true));
    }

    /// <summary>The largest value of a [m] tensor as a [1] tensor.</summary>
    public static Tensor<T> Max<T>(Tensor<T> values)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(values) && values.Length > 0)
        {
            var result = new Tensor<T>(new[] { 1 });
            int len = values.Length;
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                double best = sRef;
                for (int i = 1; i < len; i++)
                {
                    double v = Unsafe.Add(ref sRef, i);
                    if (v > best) best = v;
                }

                Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = best;
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                float best = sRef;
                for (int i = 1; i < len; i++)
                {
                    float v = Unsafe.Add(ref sRef, i);
                    if (v > best) best = v;
                }

                Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = best;
            }

            return result;
        }

        return AiDotNetEngine.Current.ReduceMax(values, new[] { 0 }, true);
    }
}
