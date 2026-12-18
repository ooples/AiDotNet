using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.ImbalancedLearning;

/// <summary>
/// Whole-array engine helpers shared by the resamplers: class counts and members, Euclidean distances from one
/// sample to a set of candidates, nearest-neighbour selection, interpolation and the row gathers that build the
/// resampled data.
/// </summary>
internal static class ResamplingTensorOps
{
    private static bool CanUseCpuFastPath<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null;

    private static bool IsDenseHost<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;
    /// <summary>
    /// The number of samples of each class, keyed in the order the classes first appear in <paramref name="y"/>.
    /// </summary>
    public static NumericDictionary<T, int> ClassCounts<T>(Vector<T> y)
    {
        int n = y.Length;
        if (n == 0)
            return new NumericDictionary<T, int>();

        if (CanUseCpuFastPath<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                var indexMap = new Dictionary<double, int>();
                var keys = new List<double>();
                var vals = new List<int>();
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (double.IsNaN(v)) continue;
                    if (v == 0.0) v = 0.0;
                    if (indexMap.TryGetValue(v, out int slot))
                    {
                        vals[slot]++;
                    }
                    else
                    {
                        indexMap[v] = keys.Count;
                        keys.Add(v);
                        vals.Add(1);
                    }
                }

                var result = new NumericDictionary<T, int>(keys.Count);
                for (int i = 0; i < keys.Count; i++)
                {
                    double k = keys[i];
                    result[Unsafe.As<double, T>(ref k)] = vals[i];
                }

                return result;
            }
            else
            {
                var indexMap = new Dictionary<float, int>();
                var keys = new List<float>();
                var vals = new List<int>();
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref yRef, i);
                    if (float.IsNaN(v)) continue;
                    if (v == 0.0f) v = 0.0f;
                    if (indexMap.TryGetValue(v, out int slot))
                    {
                        vals[slot]++;
                    }
                    else
                    {
                        indexMap[v] = keys.Count;
                        keys.Add(v);
                        vals.Add(1);
                    }
                }

                var result = new NumericDictionary<T, int>(keys.Count);
                for (int i = 0; i < keys.Count; i++)
                {
                    float k = keys[i];
                    result[Unsafe.As<float, T>(ref k)] = vals[i];
                }

                return result;
            }
        }

        var counts = new NumericDictionary<T, int>();

        var engine = AiDotNetEngine.Current;
        var labels = Tensor<T>.FromVector(y);
        var classes = PreprocessingTensorOps.SortedUnique(labels);

        // Sort-based, with every count and position in int: the stable ascending order lists each class as one run
        // of equal labels in row order, so the run's width is the class size and its first entry is the row where
        // the class first appears. (A [classes, n] membership matrix is quadratic for many classes, and a column
        // index ramp held in T is inexact past 2048 rows for Half, which reordered classes first seen there.)
        var order = PreprocessingTensorOps.StableOrder(labels, descending: false);
        var sorted = engine.TensorIndexSelect(labels, new Tensor<int>(order, new[] { n }), 0);
        var start = engine.TensorSearchSorted(sorted, classes, false).AsSpan().ToArray();
        var end = engine.TensorSearchSorted(sorted, classes, true).AsSpan().ToArray();
        var values = classes.AsSpan().ToArray();
        // NaN never equals a label, so (as before) it is not a class
        var notANumber = ScalerTensorOps.NanMask(classes).Cast<int>().AsSpan().ToArray();
        foreach (int k in Enumerable.Range(0, values.Length)
            .Where(k => end[k] > start[k] && notANumber[k] == 0)
            .OrderBy(k => order[start[k]]))
            counts[values[k]] = end[k] - start[k];
        return counts;
    }

    /// <summary>
    /// The minority class: the class with the fewest samples, ties going to the smallest label (imbalanced-learn
    /// takes the first minimum over the sorted classes of <c>np.unique</c>).
    /// </summary>
    public static T MinorityClass<T>(NumericDictionary<T, int> counts)
    {
        var comparer = Comparer<T>.Default;
        using var e = counts.GetEnumerator();
        if (!e.MoveNext())
            throw new InvalidOperationException("Cannot find the minority class of an empty label vector.");
        T best = e.Current.Key;
        int bestCount = e.Current.Value;
        while (e.MoveNext())
        {
            var kvp = e.Current;
            if (kvp.Value < bestCount || (kvp.Value == bestCount && comparer.Compare(kvp.Key, best) < 0))
            {
                best = kvp.Key;
                bestCount = kvp.Value;
            }
        }

        return best;
    }

    /// <summary>The positions of the samples labelled <paramref name="label"/>, in ascending order.</summary>
    public static List<int> ClassIndices<T>(Vector<T> y, T label)
    {
        int n = y.Length;
        if (n == 0)
            return new List<int>();

        if (CanUseCpuFastPath<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new List<int>();
            if (typeof(T) == typeof(double))
            {
                double target = Unsafe.As<T, double>(ref label);
                if (double.IsNaN(target)) return result;
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) == target)
                        result.Add(i);
                }
            }
            else
            {
                float target = Unsafe.As<T, float>(ref label);
                if (float.IsNaN(target)) return result;
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) == target)
                        result.Add(i);
                }
            }

            return result;
        }

        return new List<int>(PreprocessingTensorOps.MaskPositions(
            AiDotNetEngine.Current.TensorEquals(Tensor<T>.FromVector(y), label)));
    }

    /// <summary>
    /// Euclidean distances [m] from row <paramref name="sampleIndex"/> of <paramref name="data"/> ([n, p]) to the
    /// <paramref name="candidates"/> rows, in candidate order.
    /// </summary>
    public static Tensor<T> Distances<T>(Tensor<T> data, int sampleIndex, int[] candidates)
    {
        int m = candidates.Length;
        if (m == 0)
            return new Tensor<T>(new[] { 0 });

        if (CanUseCpuFastPath<T>() && IsDenseHost(data) && data.Rank == 2
            && (uint)sampleIndex < (uint)data.Shape[0]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Shape[0];
            int p = data.Shape[1];
            var result = new Tensor<T>(new[] { m });
            // Validate every candidate before the p > 0 guard so a zero-column matrix rejects an out-of-range id
            // exactly like the per-candidate check below does when p > 0.
            for (int i = 0; i < m; i++)
            {
                if ((uint)candidates[i] >= (uint)n)
                    throw new ArgumentOutOfRangeException(nameof(candidates));
            }

            if (p > 0)
            {
                int sampleOff = sampleIndex * p;
                if (typeof(T) == typeof(double))
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < m; i++)
                    {
                        int c = candidates[i];
                        int rowOff = c * p;
                        double sumSq = 0.0;
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - Unsafe.Add(ref dRef, sampleOff + f);
                            sumSq += diff * diff;
                        }

                        Unsafe.Add(ref oRef, i) = Math.Sqrt(sumSq);
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < m; i++)
                    {
                        int c = candidates[i];
                        int rowOff = c * p;
                        float sumSq = 0.0f;
                        for (int f = 0; f < p; f++)
                        {
                            float diff = Unsafe.Add(ref dRef, rowOff + f) - Unsafe.Add(ref dRef, sampleOff + f);
                            sumSq += diff * diff;
                        }

                        Unsafe.Add(ref oRef, i) = (float)Math.Sqrt(sumSq);
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var rows = engine.TensorIndexSelect(data, new Tensor<int>((int[])candidates.Clone(), new[] { m }), 0);
        // A gathered copy, not a slice view: Tensor.Cast reads the backing storage from its start
        var sample = engine.TensorIndexSelect(data, new Tensor<int>(new[] { sampleIndex }, new[] { 1 }), 0);

        // Half is reduced in float (see ScalerTensorOps.ReducesInFloat): the squared gap of coordinates 256 apart
        // overflows Half, which made every distant candidate tie at infinity.
        return ScalerTensorOps.ReducesInFloat<T>()
            ? EuclideanDistances(rows.Cast<float>(), sample.Cast<float>()).Cast<T>()
            : EuclideanDistances(rows, sample);
    }

    /// <summary>The Euclidean distance [m] of every row of <paramref name="rows"/> ([m, p]) from <paramref name="sample"/> ([1, p]).</summary>
    private static Tensor<TW> EuclideanDistances<TW>(Tensor<TW> rows, Tensor<TW> sample)
    {
        var engine = AiDotNetEngine.Current;
        var diff = engine.TensorSubtract(rows, engine.TensorBroadcastTo(sample, rows.Shape.ToArray()).Contiguous());
        return engine.TensorSqrt(engine.ReduceSum(engine.TensorMultiply(diff, diff), new[] { 1 }, false));
    }

    /// <summary>
    /// The (at most) <paramref name="k"/> candidates nearest to row <paramref name="sampleIndex"/>, excluding the
    /// row itself, nearest first. Equal distances keep candidate order and NaN distances come first, like the
    /// stable LINQ <c>OrderBy</c> on the distance as a double.
    /// </summary>
    public static List<int> Nearest<T>(Tensor<T> data, int sampleIndex, IEnumerable<int> candidateIndices, int k)
    {
        if (k <= 0)
            return new List<int>();

        if (CanUseCpuFastPath<T>() && IsDenseHost(data) && data.Rank == 2
            && (uint)sampleIndex < (uint)data.Shape[0]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return NearestCpu(data, sampleIndex, candidateIndices, k);
        }

        var candidates = candidateIndices.Where(c => c != sampleIndex).ToArray();
        int take = Math.Min(k, candidates.Length);
        if (take <= 0)
            return new List<int>();

        var ops = MathHelper.GetNumericOperations<T>();
        var distances = ScalerTensorOps.FillNan(Distances(data, sampleIndex, candidates), ops.MinValue);
        return PreprocessingTensorOps.StableOrder(distances, descending: false)
            .Take(take)
            .Select(i => candidates[i])
            .ToList();
    }

    private static List<int> NearestCpu<T>(Tensor<T> data, int sampleIndex, IEnumerable<int> candidateIndices, int k)
    {
        int n = data.Shape[0];
        int p = data.Shape[1];
        int cap = candidateIndices is ICollection<int> col ? Math.Min(k, col.Count) : Math.Min(k, n);
        if (cap <= 0)
            return new List<int>();

        // Maintain top-k smallest (dist, cand) in ascending order via insertion when k is small;
        // otherwise fall back to full stable ordering.
        if (cap <= 64)
        {
            double[] topDist = ArrayPool<double>.Shared.Rent(cap);
            int[] topCand = ArrayPool<int>.Shared.Rent(cap);
            int count = 0;
            try
            {
                int sampleOff = sampleIndex * p;
                if (typeof(T) == typeof(double))
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    foreach (int c in candidateIndices)
                    {
                        if (c == sampleIndex) continue;
                        if ((uint)c >= (uint)n) throw new ArgumentOutOfRangeException(nameof(candidateIndices));
                        int rowOff = c * p;
                        double sumSq = 0.0;
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - Unsafe.Add(ref dRef, sampleOff + f);
                            sumSq += diff * diff;
                        }

                        double dist = double.IsNaN(sumSq) ? double.NegativeInfinity : Math.Sqrt(sumSq);
                        InsertTopK(topDist, topCand, ref count, cap, dist, c);
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    foreach (int c in candidateIndices)
                    {
                        if (c == sampleIndex) continue;
                        if ((uint)c >= (uint)n) throw new ArgumentOutOfRangeException(nameof(candidateIndices));
                        int rowOff = c * p;
                        float sumSq = 0.0f;
                        for (int f = 0; f < p; f++)
                        {
                            float diff = Unsafe.Add(ref dRef, rowOff + f) - Unsafe.Add(ref dRef, sampleOff + f);
                            sumSq += diff * diff;
                        }

                        double dist = float.IsNaN(sumSq) ? double.NegativeInfinity : (double)(float)Math.Sqrt(sumSq);
                        InsertTopK(topDist, topCand, ref count, cap, dist, c);
                    }
                }

                var result = new List<int>(count);
                for (int i = 0; i < count; i++)
                    result.Add(topCand[i]);
                return result;
            }
            finally
            {
                ArrayPool<double>.Shared.Return(topDist);
                ArrayPool<int>.Shared.Return(topCand);
            }
        }

        var list = candidateIndices.Where(c => c != sampleIndex).ToArray();
        int take = Math.Min(k, list.Length);
        if (take <= 0) return new List<int>();
        var ops = MathHelper.GetNumericOperations<T>();
        var distances = ScalerTensorOps.FillNan(Distances(data, sampleIndex, list), ops.MinValue);
        return PreprocessingTensorOps.StableOrder(distances, descending: false)
            .Take(take)
            .Select(i => list[i])
            .ToList();
    }

    private static void InsertTopK(double[] topDist, int[] topCand, ref int count, int cap, double dist, int cand)
    {
        if (count == cap && dist >= topDist[count - 1])
            return;

        // Strictly '<' preserves candidate order on ties.
        int pos = count < cap ? count++ : cap - 1;
        while (pos > 0 && dist < topDist[pos - 1])
        {
            topDist[pos] = topDist[pos - 1];
            topCand[pos] = topCand[pos - 1];
            pos--;
        }

        topDist[pos] = dist;
        topCand[pos] = cand;
    }

    /// <summary>
    /// The nearest other row to row <paramref name="sampleIndex"/>: the lowest-index row at the smallest distance
    /// below <c>MaxValue</c> (NaN distances never qualify), or -1 when there is none.
    /// </summary>
    public static int NearestOther<T>(Tensor<T> data, int sampleIndex)
    {
        if (CanUseCpuFastPath<T>() && IsDenseHost(data) && data.Rank == 2
            && (uint)sampleIndex < (uint)data.Shape[0]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Shape[0];
            if (n <= 1) return -1;
            int p = data.Shape[1];
            if (p == 0) return sampleIndex == 0 ? 1 : 0;

            int sampleOff = sampleIndex * p;
            int bestIdx = -1;
            if (typeof(T) == typeof(double))
            {
                double bestDist = double.MaxValue;
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (i == sampleIndex) continue;
                    int rowOff = i * p;
                    double sumSq = 0.0;
                    for (int f = 0; f < p; f++)
                    {
                        double diff = Unsafe.Add(ref dRef, rowOff + f) - Unsafe.Add(ref dRef, sampleOff + f);
                        sumSq += diff * diff;
                    }

                    double dist = Math.Sqrt(sumSq);
                    if (dist < bestDist)
                    {
                        bestDist = dist;
                        bestIdx = i;
                    }
                }
            }
            else
            {
                float bestDist = float.MaxValue;
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (i == sampleIndex) continue;
                    int rowOff = i * p;
                    float sumSq = 0.0f;
                    for (int f = 0; f < p; f++)
                    {
                        float diff = Unsafe.Add(ref dRef, rowOff + f) - Unsafe.Add(ref dRef, sampleOff + f);
                        sumSq += diff * diff;
                    }

                    float dist = (float)Math.Sqrt(sumSq);
                    if (dist < bestDist)
                    {
                        bestDist = dist;
                        bestIdx = i;
                    }
                }
            }

            return bestIdx;
        }

        var candidates = Enumerable.Range(0, data.Shape[0]).Where(i => i != sampleIndex).ToArray();
        if (candidates.Length == 0)
            return -1;

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var distances = ScalerTensorOps.FillNan(Distances(data, sampleIndex, candidates), ops.MaxValue);
        T nearest = engine.TensorMinValue(distances);
        if (!PreprocessingTensorOps.IsBelow(nearest, ops.MaxValue))
            return -1;
        return candidates[PreprocessingTensorOps.MaskPositions(engine.TensorEquals(distances, nearest))[0]];
    }

    /// <summary>The synthetic sample <c>sample1 + t (sample2 - sample1)</c>.</summary>
    public static Vector<T> Interpolate<T>(Vector<T> sample1, Vector<T> sample2, T t)
    {
        if (CanUseCpuFastPath<T>() && sample1.Length == sample2.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = sample1.Length;
            var result = new Vector<T>(n);
            if (n > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    double tVal = Unsafe.As<T, double>(ref t);
                    ref double s1 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sample1.AsSpan()));
                    ref double s2 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sample2.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double a = Unsafe.Add(ref s1, i);
                        Unsafe.Add(ref dst, i) = a + (Unsafe.Add(ref s2, i) - a) * tVal;
                    }
                }
                else
                {
                    float tVal = Unsafe.As<T, float>(ref t);
                    ref float s1 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sample1.AsSpan()));
                    ref float s2 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sample2.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        float a = Unsafe.Add(ref s1, i);
                        Unsafe.Add(ref dst, i) = a + (Unsafe.Add(ref s2, i) - a) * tVal;
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var start = Tensor<T>.FromVector(sample1);
        var diff = engine.TensorSubtract(Tensor<T>.FromVector(sample2), start);
        return engine.TensorAdd(start, engine.TensorMultiplyScalar(diff, t)).ToVector();
    }

    /// <summary>The rows (and labels) at <paramref name="rows"/>, in that order.</summary>
    public static (Matrix<T> X, Vector<T> Y) KeepRows<T>(Matrix<T> x, Vector<T> y, int[] rows) =>
        (PreprocessingTensorOps.SelectRows(x, rows), PreprocessingTensorOps.SelectElements(y, rows));

    /// <summary>The rows not in <paramref name="removed"/>, in ascending order.</summary>
    public static int[] RowsExcept(int count, ICollection<int> removed)
    {
        if (count <= 0)
            return Array.Empty<int>();

        if (removed.Count == 0)
        {
            var all = new int[count];
            for (int i = 0; i < count; i++) all[i] = i;
            return all;
        }

        bool[] mask = ArrayPool<bool>.Shared.Rent(count);
        try
        {
            Array.Clear(mask, 0, count);
            int removedCount = 0;
            foreach (int r in removed)
            {
                if ((uint)r < (uint)count && !mask[r])
                {
                    mask[r] = true;
                    removedCount++;
                }
            }

            int keep = count - removedCount;
            if (keep == 0)
                return Array.Empty<int>();

            var result = new int[keep];
            int pos = 0;
            for (int i = 0; i < count; i++)
            {
                if (!mask[i])
                {
                    result[pos++] = i;
                }
            }

            return result;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(mask);
        }
    }

    /// <summary>
    /// The original data followed by the synthetic samples (as rows) and their labels.
    /// </summary>
    public static (Matrix<T> X, Vector<T> Y) Append<T>(Matrix<T> x, Vector<T> y, List<Vector<T>> samples, List<T> labels)
    {
        int rows = x.Rows;
        int cols = x.Columns;
        int added = samples.Count;
        if (CanUseCpuFastPath<T>() && labels.Count == added && y.Length == rows)
        {
            bool shapesMatch = true;
            for (int i = 0; i < added; i++)
            {
                if (samples[i].Length != cols)
                {
                    shapesMatch = false;
                    break;
                }
            }

            if (shapesMatch)
            {
                var resX = new Matrix<T>(rows + added, cols);
                var resY = new Vector<T>(rows + added);
                var dstX = resX.AsWritableSpan();
                var dstY = resY.AsWritableSpan();
                if (rows > 0)
                {
                    x.AsSpan().CopyTo(dstX.Slice(0, rows * cols));
                    y.AsSpan().CopyTo(dstY.Slice(0, rows));
                }

                for (int i = 0; i < added; i++)
                {
                    if (cols > 0)
                        samples[i].AsSpan().CopyTo(dstX.Slice((rows + i) * cols, cols));
                    dstY[rows + i] = labels[i];
                }

                return (resX, resY);
            }
        }

        var engine = AiDotNetEngine.Current;
        var data = Tensor<T>.FromMatrix(x);
        var target = Tensor<T>.FromVector(y);
        if (samples.Count == 0)
            return (data.ToMatrix(), target.ToVector());

        var synthetic = engine.TensorStack(samples.Select(s => Tensor<T>.FromVector(s)).ToArray(), 0);
        var resampledX = engine.TensorConcatenate(new[] { data, synthetic }, 0).ToMatrix();
        var syntheticLabels = new Tensor<T>(labels.ToArray(), new[] { labels.Count });
        var resampledY = engine.TensorConcatenate(new[] { target, syntheticLabels }, 0).ToVector();
        return (resampledX, resampledY);
    }
}
