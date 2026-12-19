using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Augmentation.Tabular;

/// <summary>
/// Whole-array engine helpers shared by the SMOTE-family tabular augmenters.
/// </summary>
/// <typeparam name="T">The numeric type of the data.</typeparam>
internal static class TabularEngineOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectCpuFor<TValue>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<TValue>.Current is null;

    private static bool IsDirectTensor<TValue>(Tensor<TValue> tensor)
        => tensor is not SparseTensor<TValue> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Upper bound on the elements of one [block, rows, columns] difference tile in
    /// <see cref="PairwiseDistances"/>, so peak memory stays proportional to the [rows, rows] result.
    /// </summary>
    private const int PairwiseTileElements = 1 << 22;

    /// <summary>
    /// Euclidean distance between every pair of rows, as a [rows, rows] tensor.
    /// </summary>
    /// <remarks>
    /// Rows are processed in bounded tiles, so only one [block, rows, columns] difference tile exists at a time.
    /// </remarks>
    internal static Tensor<T> PairwiseDistances(Matrix<T> data)
    {
        var engine = AiDotNetEngine.Current;
        int rows = data.Rows;
        int cols = data.Columns;
        if (rows == 0)
        {
            return new Tensor<T>([0, 0]);
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { rows, rows });
            if (cols == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < rows; i++)
                {
                    int ri = i * cols;
                    int di = i * rows;
                    for (int j = i + 1; j < rows; j++)
                    {
                        int rj = j * cols;
                        double sumSq = 0.0;
                        for (int c = 0; c < cols; c++)
                        {
                            double diff = Unsafe.Add(ref src, ri + c) - Unsafe.Add(ref src, rj + c);
                            sumSq += diff * diff;
                        }

                        double dist = Math.Sqrt(sumSq);
                        Unsafe.Add(ref dst, di + j) = dist;
                        Unsafe.Add(ref dst, j * rows + i) = dist;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < rows; i++)
                {
                    int ri = i * cols;
                    int di = i * rows;
                    for (int j = i + 1; j < rows; j++)
                    {
                        int rj = j * cols;
                        float sumSq = 0.0f;
                        for (int c = 0; c < cols; c++)
                        {
                            float diff = Unsafe.Add(ref src, ri + c) - Unsafe.Add(ref src, rj + c);
                            sumSq += diff * diff;
                        }

                        float dist = (float)Math.Sqrt(sumSq);
                        Unsafe.Add(ref dst, di + j) = dist;
                        Unsafe.Add(ref dst, j * rows + i) = dist;
                    }
                }
            }

            return result;
        }

        var values = Tensor<T>.FromMatrix(data);
        var right = engine.Reshape(values, [1, rows, cols]);
        long perRow = Math.Max(1L, (long)rows * cols);
        int block = (int)Math.Max(1L, Math.Min(rows, PairwiseTileElements / perRow));
        var tiles = new List<Tensor<T>>();
        for (int start = 0; start < rows; start += block)
        {
            int count = Math.Min(block, rows - start);
            var left = engine.Reshape(engine.TensorNarrow(values, 0, start, count).Contiguous(), [count, 1, cols]);
            int[] tileShape = [count, rows, cols];
            var diff = engine.TensorSubtract(
                engine.TensorBroadcastTo(left, tileShape), engine.TensorBroadcastTo(right, tileShape));
            tiles.Add(engine.ReduceSum(engine.TensorMultiply(diff, diff), [2], false));
        }

        var squared = tiles.Count == 1 ? tiles[0] : engine.TensorConcatenate(tiles.ToArray(), 0);
        return engine.TensorSqrt(squared);
    }

    /// <summary>
    /// Synthetic rows from[i] + gaps[i] * (to[i] - from[i]), followed by zero rows up to
    /// <paramref name="totalRows"/>; <paramref name="gaps"/> holds one interpolation factor per synthetic row.
    /// </summary>
    internal static Matrix<T> InterpolateRows(Matrix<T> data, int[] from, int[] to, Vector<T> gaps, int totalRows)
    {
        var engine = AiDotNetEngine.Current;
        int cols = data.Columns;
        int count = from.Length;
        if (count == 0)
        {
            return new Matrix<T>(totalRows, cols);
        }

        if (IsDirectCpu() && totalRows >= count && gaps.Length == count && to.Length == count
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Matrix<T>(totalRows, cols);
            if (cols == 0)
            {
                return result;
            }

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double g = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gaps.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < count; i++)
                {
                    int fOff = from[i] * cols;
                    int tOff = to[i] * cols;
                    int dOff = i * cols;
                    double gap = Unsafe.Add(ref g, i);
                    for (int c = 0; c < cols; c++)
                    {
                        double s = Unsafe.Add(ref src, fOff + c);
                        Unsafe.Add(ref dst, dOff + c) = s + gap * (Unsafe.Add(ref src, tOff + c) - s);
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float g = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gaps.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < count; i++)
                {
                    int fOff = from[i] * cols;
                    int tOff = to[i] * cols;
                    int dOff = i * cols;
                    float gap = Unsafe.Add(ref g, i);
                    for (int c = 0; c < cols; c++)
                    {
                        float s = Unsafe.Add(ref src, fOff + c);
                        Unsafe.Add(ref dst, dOff + c) = s + gap * (Unsafe.Add(ref src, tOff + c) - s);
                    }
                }
            }

            return result;
        }

        var values = Tensor<T>.FromMatrix(data);
        var start = engine.TensorIndexSelect(values, new Tensor<int>(from, [count]), 0);
        var end = engine.TensorIndexSelect(values, new Tensor<int>(to, [count]), 0);
        var step = engine.TensorMultiply(
            engine.TensorBroadcastTo(engine.Reshape(gaps.AsTensor(), [count, 1]), [count, cols]),
            engine.TensorSubtract(end, start));
        var synthetic = engine.TensorAdd(start, step);
        if (count < totalRows)
        {
            synthetic = engine.TensorConcatenate([synthetic, new Tensor<T>([totalRows - count, cols])], 0);
        }

        return synthetic.ToMatrix();
    }

    /// <summary>
    /// Positions of <paramref name="values"/> in stable sorted order (ties keep their original order),
    /// ascending or descending.
    /// </summary>
    /// <summary>
    /// Positions of <paramref name="values"/> in stable sorted order (ties keep their original order),
    /// ascending or descending.
    /// </summary>
    /// <remarks>
    /// The engine sort is not guaranteed stable, so position j gets the unique key
    /// (number of values sorting strictly before v[j]) * count + j, found with one sort and a binary
    /// search; sorting those keys gives the stable order in O(count log count).
    /// </remarks>
    internal static int[] StableOrder<TValue>(Tensor<TValue> values, bool descending)
    {
        int count = values.Length;
        if (count == 0)
        {
            return [];
        }

        if (IsDirectCpuFor<TValue>() && IsDirectTensor(values)
            && (typeof(TValue) == typeof(double) || typeof(TValue) == typeof(float)))
        {
            var indices = new int[count];
            for (int i = 0; i < count; i++)
            {
                indices[i] = i;
            }

            if (count == 1)
            {
                return indices;
            }

            if (typeof(TValue) == typeof(double))
            {
                double[] keys = ArrayPool<double>.Shared.Rent(count);
                try
                {
                    ref double src = ref Unsafe.As<TValue, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    for (int i = 0; i < count; i++)
                    {
                        keys[i] = Unsafe.Add(ref src, i);
                    }

                    Array.Sort(indices, new DoubleIndexComparer(keys, descending));
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(keys);
                }
            }
            else
            {
                float[] keys = ArrayPool<float>.Shared.Rent(count);
                try
                {
                    ref float src = ref Unsafe.As<TValue, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    for (int i = 0; i < count; i++)
                    {
                        keys[i] = Unsafe.Add(ref src, i);
                    }

                    Array.Sort(indices, new FloatIndexComparer(keys, descending));
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(keys);
                }
            }

            return indices;
        }

        var engine = AiDotNetEngine.Current;
        var flat = engine.Reshape(values.Contiguous(), [count]);
        var sorted = engine.TensorSort(flat, 0, false).Values;

        // ascending: #{m : v[m] < v[j]}; descending: #{m : v[m] > v[j]} = count - #{m : v[m] <= v[j]}
        var before = descending
            ? engine.ScalarMinusTensor(count, engine.TensorSearchSorted(sorted, flat, true))
            : engine.TensorSearchSorted(sorted, flat, false);
        var position = engine.TensorArange<long>(0, count, 1);
        var key = engine.TensorAdd(engine.TensorMultiplyScalar(before.Cast<long>(), (long)count), position);
        return engine.TensorArgsort(key, 0, false).ToArray();
    }

    /// <summary>
    /// The <paramref name="k"/> rows nearest to <paramref name="sampleIdx"/> in a [rows, rows] distance
    /// tensor, excluding the sample itself, closest first (ties by row order).
    /// </summary>
    internal static int[] NearestNeighbors(Tensor<T> distances, int sampleIdx, int k)
    {
        var engine = AiDotNetEngine.Current;
        int rows = distances.Shape[0];
        if (rows <= 1 || k <= 0)
        {
            return [];
        }

        if (IsDirectCpu() && IsDirectTensor(distances) && distances.Shape.Length == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            // Distances are ordered by CompareTo (NaN before every number), the same total order as
            // StableOrder's direct comparer, so insertion and replacement never disagree on NaN.
            int cols = distances.Shape[1];
            int takeCount = Math.Min(k, rows - 1);
            var nearestRes = new int[takeCount];
            int rowOff = sampleIdx * cols;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(distances.AsSpan()));
                double[] bestVals = ArrayPool<double>.Shared.Rent(takeCount);
                try
                {
                    int filled = 0;
                    for (int i = 0; i < rows; i++)
                    {
                        if (i == sampleIdx) continue;
                        double v = Unsafe.Add(ref src, rowOff + i);
                        if (filled < takeCount)
                        {
                            int pos = filled;
                            while (pos > 0 && bestVals[pos - 1].CompareTo(v) > 0)
                            {
                                bestVals[pos] = bestVals[pos - 1];
                                nearestRes[pos] = nearestRes[pos - 1];
                                pos--;
                            }

                            bestVals[pos] = v;
                            nearestRes[pos] = i;
                            filled++;
                        }
                        else if (v.CompareTo(bestVals[takeCount - 1]) < 0)
                        {
                            int pos = takeCount - 1;
                            while (pos > 0 && bestVals[pos - 1].CompareTo(v) > 0)
                            {
                                bestVals[pos] = bestVals[pos - 1];
                                nearestRes[pos] = nearestRes[pos - 1];
                                pos--;
                            }

                            bestVals[pos] = v;
                            nearestRes[pos] = i;
                        }
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(bestVals);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(distances.AsSpan()));
                float[] bestVals = ArrayPool<float>.Shared.Rent(takeCount);
                try
                {
                    int filled = 0;
                    for (int i = 0; i < rows; i++)
                    {
                        if (i == sampleIdx) continue;
                        float v = Unsafe.Add(ref src, rowOff + i);
                        if (filled < takeCount)
                        {
                            int pos = filled;
                            while (pos > 0 && bestVals[pos - 1].CompareTo(v) > 0)
                            {
                                bestVals[pos] = bestVals[pos - 1];
                                nearestRes[pos] = nearestRes[pos - 1];
                                pos--;
                            }

                            bestVals[pos] = v;
                            nearestRes[pos] = i;
                            filled++;
                        }
                        else if (v.CompareTo(bestVals[takeCount - 1]) < 0)
                        {
                            int pos = takeCount - 1;
                            while (pos > 0 && bestVals[pos - 1].CompareTo(v) > 0)
                            {
                                bestVals[pos] = bestVals[pos - 1];
                                nearestRes[pos] = nearestRes[pos - 1];
                                pos--;
                            }

                            bestVals[pos] = v;
                            nearestRes[pos] = i;
                        }
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(bestVals);
                }
            }

            return nearestRes;
        }

        var others = Enumerable.Range(0, rows).Where(i => i != sampleIdx).ToArray();
        if (others.Length == 0 || k <= 0)
        {
            return [];
        }

        var row = engine.TensorSliceAxis(distances, 0, sampleIdx).Contiguous();
        var candidates = engine.TensorIndexSelect(row, new Tensor<int>(others, [others.Length]), 0);
        var order = StableOrder(candidates, descending: false);
        int take = Math.Min(k, order.Length);
        var nearest = new int[take];
        for (int i = 0; i < take; i++)
        {
            nearest[i] = others[order[i]];
        }

        return nearest;
    }

    /// <summary>
    /// Stacks the rows of two matrices (row counts may be zero).
    /// </summary>
    internal static Matrix<T> ConcatenateRows(Matrix<T> first, Matrix<T> second)
    {
        if (second.Rows == 0)
        {
            return first.Clone();
        }

        if (first.Rows == 0)
        {
            return second.Clone();
        }

        if (IsDirectCpu() && first.Columns == second.Columns)
        {
            var result = new Matrix<T>(first.Rows + second.Rows, first.Columns);
            var dst = result.AsWritableSpan();
            var fSpan = first.AsSpan();
            fSpan.CopyTo(dst);
            second.AsSpan().CopyTo(dst.Slice(fSpan.Length));
            return result;
        }

        return AiDotNetEngine.Current.TensorConcatenate(
            [Tensor<T>.FromMatrix(first), Tensor<T>.FromMatrix(second)], 0).ToMatrix();
    }

    /// <summary>
    /// First <paramref name="firstCount"/> entries of <paramref name="first"/> followed by the
    /// first <paramref name="secondCount"/> entries of <paramref name="second"/>.
    /// </summary>
    internal static Vector<T> ConcatenateLabels(Vector<T> first, int firstCount, Vector<T> second, int secondCount)
    {
        if (IsDirectCpu() && firstCount >= 0 && secondCount >= 0
            && firstCount <= first.Length && secondCount <= second.Length)
        {
            int total = firstCount + secondCount;
            var result = new Vector<T>(total);
            var dst = result.AsWritableSpan();
            if (firstCount > 0)
            {
                first.AsSpan().Slice(0, firstCount).CopyTo(dst);
            }

            if (secondCount > 0)
            {
                second.AsSpan().Slice(0, secondCount).CopyTo(dst.Slice(firstCount));
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var parts = new List<Tensor<T>>();
        if (firstCount > 0)
        {
            parts.Add(engine.TensorSlice(first.AsTensor(), [0], [firstCount]));
        }

        if (secondCount > 0)
        {
            parts.Add(engine.TensorSlice(second.AsTensor(), [0], [secondCount]));
        }

        return parts.Count == 0
            ? new Vector<T>(0)
            : engine.TensorConcatenate(parts.ToArray(), 0).ToVector();
    }

    /// <summary>
    /// A vector of <paramref name="length"/> copies of <paramref name="value"/>.
    /// </summary>
    internal static Vector<T> Filled(int length, T value)
    {
        if (IsDirectCpu())
        {
            var result = new Vector<T>(length);
            result.AsWritableSpan().Fill(value);
            return result;
        }

        var filled = new Tensor<T>([length]);
        AiDotNetEngine.Current.TensorFill(filled, value);
        return filled.ToVector();
    }

    /// <summary>
    /// Rows of <paramref name="data"/> and entries of <paramref name="labels"/> at the given indices.
    /// </summary>
    internal static (Matrix<T> Data, Vector<T> Labels) SelectRows(Matrix<T> data, Vector<T> labels, int[] indices)
    {
        if (indices.Length == 0)
        {
            return (new Matrix<T>(0, data.Columns), new Vector<T>(0));
        }

        if (IsDirectCpu())
        {
            int cols = data.Columns;
            int count = indices.Length;
            var selData = new Matrix<T>(count, cols);
            var selLabels = new Vector<T>(count);
            var srcData = data.AsSpan();
            var dstData = selData.AsWritableSpan();
            var srcLbl = labels.AsSpan();
            var dstLbl = selLabels.AsWritableSpan();
            for (int i = 0; i < count; i++)
            {
                int idx = indices[i];
                if (cols > 0)
                {
                    srcData.Slice(idx * cols, cols).CopyTo(dstData.Slice(i * cols, cols));
                }

                dstLbl[i] = srcLbl[idx];
            }

            return (selData, selLabels);
        }

        var engine = AiDotNetEngine.Current;
        var order = new Tensor<int>(indices, [indices.Length]);
        var selectedData = engine.TensorIndexSelect(Tensor<T>.FromMatrix(data), order, 0).ToMatrix();
        var selectedLabels = engine.TensorIndexSelect(labels.AsTensor(), order, 0).ToVector();
        return (selectedData, selectedLabels);
    }

    /// <summary>
    /// Ascending indices of the labels equal to <paramref name="target"/>.
    /// </summary>
    internal static int[] IndicesEqualTo(Vector<T> labels, T target)
    {
        if (labels.Length == 0)
        {
            return [];
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var hits = new List<int>();
            int n = labels.Length;
            if (typeof(T) == typeof(double))
            {
                double t = Unsafe.As<T, double>(ref target);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labels.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref src, i) == t)
                    {
                        hits.Add(i);
                    }
                }
            }
            else
            {
                float t = Unsafe.As<T, float>(ref target);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labels.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref src, i) == t)
                    {
                        hits.Add(i);
                    }
                }
            }

            return hits.ToArray();
        }

        var engine = AiDotNetEngine.Current;
        var matches = engine.TensorEquals(labels.AsTensor(), target);
        return engine.TensorNonzero(matches).ToArray();
    }

    /// <summary>
    /// Distinct labels in first-occurrence order, and for each label its index in that list.
    /// </summary>
    internal static int[] ClassIndices(Vector<T> labels, out List<T> classLabels, out int[] classCounts)
    {
        int n = labels.Length;
        if (n == 0)
        {
            classLabels = new List<T>();
            classCounts = [];
            return [];
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            bool hasNaN = false;
            var result = new int[n];
            var cls = new List<T>();
            var cnts = new List<int>();
            if (typeof(T) == typeof(double))
            {
                var map = new Dictionary<double, int>();
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labels.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (double.IsNaN(v))
                    {
                        hasNaN = true;
                        break;
                    }

                    if (!map.TryGetValue(v, out int c))
                    {
                        c = cls.Count;
                        map[v] = c;
                        cls.Add(Unsafe.As<double, T>(ref v));
                        cnts.Add(0);
                    }

                    result[i] = c;
                    cnts[c]++;
                }
            }
            else
            {
                var map = new Dictionary<float, int>();
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labels.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (float.IsNaN(v))
                    {
                        hasNaN = true;
                        break;
                    }

                    if (!map.TryGetValue(v, out int c))
                    {
                        c = cls.Count;
                        map[v] = c;
                        cls.Add(Unsafe.As<float, T>(ref v));
                        cnts.Add(0);
                    }

                    result[i] = c;
                    cnts[c]++;
                }
            }

            if (!hasNaN)
            {
                classLabels = cls;
                classCounts = cnts.ToArray();
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var values = labels.AsTensor();
        var distinct = engine.TensorUnique(values, false);
        int classes = distinct.Length;
        classLabels = new List<T>(distinct.ToArray());

        // membership[i, c] = 1 when label i equals distinct class c (exactly one per row)
        int[] shape = [n, classes];
        var membership = engine.TensorEquals(
            engine.TensorBroadcastTo(engine.Reshape(values, [n, 1]), shape).Contiguous(),
            engine.TensorBroadcastTo(engine.Reshape(distinct, [1, classes]), shape).Contiguous());
        classCounts = engine.ReduceSum(membership.Cast<int>(), [0], false).ToArray();
        return engine.TensorArgMax(membership, 1).ToArray();
    }

    /// <summary>
    /// Index of the first class label equal to <paramref name="label"/>, or -1 when absent.
    /// </summary>
    internal static int IndexOf(List<T> classLabels, T label)
    {
        if (classLabels.Count == 0)
        {
            return -1;
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                double t = Unsafe.As<T, double>(ref label);
                for (int i = 0; i < classLabels.Count; i++)
                {
                    T item = classLabels[i];
                    if (Unsafe.As<T, double>(ref item) == t)
                    {
                        return i;
                    }
                }
            }
            else
            {
                float t = Unsafe.As<T, float>(ref label);
                for (int i = 0; i < classLabels.Count; i++)
                {
                    T item = classLabels[i];
                    if (Unsafe.As<T, float>(ref item) == t)
                    {
                        return i;
                    }
                }
            }

            return -1;
        }

        var engine = AiDotNetEngine.Current;
        var matches = engine.TensorEquals(new Tensor<T>(classLabels.ToArray(), [classLabels.Count]), label);
        var hits = engine.TensorNonzero(matches).ToArray();
        return hits.Length == 0 ? -1 : hits[0];
    }

    private sealed class DoubleIndexComparer : IComparer<int>
    {
        private readonly double[] _values;
        private readonly bool _descending;

        internal DoubleIndexComparer(double[] values, bool descending)
        {
            _values = values;
            _descending = descending;
        }

        public int Compare(int x, int y)
        {
            int cmp = _values[x].CompareTo(_values[y]);
            if (cmp != 0)
            {
                return _descending ? -cmp : cmp;
            }

            return x.CompareTo(y);
        }
    }

    private sealed class FloatIndexComparer : IComparer<int>
    {
        private readonly float[] _values;
        private readonly bool _descending;

        internal FloatIndexComparer(float[] values, bool descending)
        {
            _values = values;
            _descending = descending;
        }

        public int Compare(int x, int y)
        {
            int cmp = _values[x].CompareTo(_values[y]);
            if (cmp != 0)
            {
                return _descending ? -cmp : cmp;
            }

            return x.CompareTo(y);
        }
    }
}
