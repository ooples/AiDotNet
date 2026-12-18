using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Helpers;

/// <summary>
/// The hand-written arg-max scan that <see cref="TieBreakArgMax"/> reproduces.
/// </summary>
internal enum ArgMaxScan
{
    /// <summary>
    /// <c>best = x[0]; for c &gt;= 1: if (NumOps.Compare(x[c], best) &gt; 0)</c>. <c>Compare</c> is
    /// <c>CompareTo</c>, which orders NaN below every number: the result is the first index of the largest
    /// non-NaN value, or 0 when the whole row is NaN.
    /// </summary>
    CompareFromFirst,

    /// <summary>
    /// <c>best = x[0]; for c &gt;= 1: if (NumOps.GreaterThan(x[c], best))</c>. <c>GreaterThan</c> is false
    /// against NaN, so a NaN in column 0 is never replaced (result 0) and NaN elsewhere is skipped.
    /// </summary>
    GreaterThanFromFirst,

    /// <summary>
    /// <c>best = NumOps.MinValue; idx = 0; for c &gt;= 0: if (NumOps.GreaterThan(x[c], best))</c>. Only entries
    /// strictly above <c>MinValue</c> (so never NaN or -infinity) can win; when none does the result is 0.
    /// </summary>
    GreaterThanFromMinValue,
}

/// <summary>
/// Row-wise arg-max and stable ordering with the exact tie and NaN rules of hand-written scans, built from
/// whole-tensor engine operations.
/// </summary>
/// <remarks>
/// <see cref="IEngine.TensorArgMax{T}(Tensor{T}, int)"/> and <see cref="IEngine.TensorArgsort{T}(Tensor{T}, int, bool)"/>
/// do not document which index wins a tie or how NaN is treated. The scans they replace return the FIRST index
/// of the maximum, so these helpers build a composite (rank, index) key that is unique in every row and only
/// then hand it to the engine.
/// </remarks>
internal static class TieBreakArgMax
{
    /// <summary>
    /// Returns, for each row of a [rows, cols] tensor, the index the given scan would pick.
    /// </summary>
    /// <param name="scores">Scores of shape [rows, cols].</param>
    /// <param name="scan">The scan whose tie and NaN behaviour to reproduce.</param>
    /// <returns>Column indices of shape [rows].</returns>
    public static Tensor<int> FirstMaxIndexPerRow<T>(Tensor<T> scores, ArgMaxScan scan = ArgMaxScan.CompareFromFirst)
    {
        if (scores is null)
        {
            throw new ArgumentNullException(nameof(scores));
        }

        if (scores.Shape.Length != 2)
        {
            throw new ArgumentException("Scores must be a [rows, cols] tensor.", nameof(scores));
        }

        int rows = scores.Shape[0];
        int cols = scores.Shape[1];
        if (cols == 0)
        {
            throw new ArgumentException("Scores must have at least one column.", nameof(scores));
        }

        if (rows == 0)
        {
            return new Tensor<int>(new[] { 0 });
        }

        var engine = AiDotNetEngine.Current;
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && scores is not SparseTensor<T> && scores.IsContiguous && !scores.HasPendingGpuData)
        {
            if (typeof(T) == typeof(double))
            {
                return FirstMaxIndexPerRowDouble(scores.AsSpan(), rows, cols, scan);
            }

            if (typeof(T) == typeof(float))
            {
                return FirstMaxIndexPerRowFloat(scores.AsSpan(), rows, cols, scan);
            }
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var zeros = engine.TensorZerosLike(scores);
        var ones = engine.TensorOnesLike(scores);
        var minValue = engine.TensorFullLike(scores, ops.MinValue);

        // eligible = entries that can win; rank = 2 for an eligible row maximum, 1 for another eligible entry
        // that still beats NaN under CompareTo, 0 otherwise. key = rank * cols + (cols - 1 - column).
        Tensor<T> eligible;
        Tensor<T> fallbackRank;
        if (scan == ArgMaxScan.GreaterThanFromMinValue)
        {
            eligible = engine.TensorGreaterThan(scores, ops.MinValue);
            fallbackRank = zeros;
        }
        else
        {
            eligible = engine.TensorWhere(engine.TensorIsNan(scores), zeros, ones);
            fallbackRank = eligible;
        }

        var clean = engine.TensorWhere(eligible, scores, minValue);
        var rowMax = engine.TensorBroadcastTo(engine.ReduceMax(clean, new[] { 1 }, true), new[] { rows, cols });
        var isMax = engine.TensorMultiply(engine.TensorEquals(clean, rowMax), eligible);

        // The rank (0..3) is exact in every T; the key is built in long because rank * cols + column would
        // lose integers in T (Half above 2048, float above 2^24) and tie distinct columns.
        var rank = engine.TensorAdd(engine.TensorMultiplyScalar(isMax, ops.FromDouble(2.0)), fallbackRank).Cast<long>();
        var reversedColumn = engine.TensorBroadcastTo(
            engine.TensorArange<long>(cols - 1, -1, -1).Reshape(1, cols), new[] { rows, cols });
        var key = engine.TensorAdd(engine.TensorMultiplyScalar(rank, (long)cols), reversedColumn);
        var best = engine.TensorArgMax(key, 1).Reshape(rows);

        if (scan != ArgMaxScan.GreaterThanFromFirst)
        {
            return best;
        }

        var firstColumnNaN = engine.TensorIsNan(engine.TensorNarrow(scores, 1, 0, 1).Reshape(rows));
        return engine.TensorWhere(firstColumnNaN, new Tensor<int>(new[] { rows }), best);
    }

    /// <summary>
    /// Returns, for each row of a [rows, cols] tensor, the column order of a STABLE sort by value, descending,
    /// under <c>NumOps.Compare</c> ordering (NaN ranks below every number, so it comes last).
    /// </summary>
    /// <param name="values">Values of shape [rows, cols].</param>
    /// <returns>Column indices of shape [rows, cols]; row r lists its columns from largest to smallest.</returns>
    public static Tensor<int> StableDescendingOrder<T>(Tensor<T> values) => StableOrder(values, descending: true);

    /// <summary>
    /// Returns, for each row of a [rows, cols] tensor, the column order of a STABLE sort by value under
    /// <c>NumOps.Compare</c> ordering (NaN ranks below every number).
    /// </summary>
    /// <remarks>
    /// The engine sort is not documented as stable, so each element's final position is computed directly as
    /// its rank: the number of row entries that sort before it (strictly before in value order, or equal and
    /// at a lower column). The ranks form a permutation without ties, so arg-sorting them is unambiguous.
    /// Cost is O(rows * cols^2); use it for short rows (neighbour lists, candidate sets).
    /// </remarks>
    /// <param name="values">Values of shape [rows, cols].</param>
    /// <param name="descending">True for largest first, false for smallest first.</param>
    /// <returns>Column indices of shape [rows, cols].</returns>
    public static Tensor<int> StableOrder<T>(Tensor<T> values, bool descending)
    {
        if (values is null)
        {
            throw new ArgumentNullException(nameof(values));
        }

        if (values.Shape.Length != 2)
        {
            throw new ArgumentException("Values must be a [rows, cols] tensor.", nameof(values));
        }

        int rows = values.Shape[0];
        int cols = values.Shape[1];
        if (rows == 0 || cols == 0)
        {
            return new Tensor<int>(new[] { rows, cols });
        }

        var engine = AiDotNetEngine.Current;
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && values is not SparseTensor<T> && values.IsContiguous && !values.HasPendingGpuData)
        {
            if (typeof(T) == typeof(double))
            {
                return StableOrderRowsDouble(values.AsSpan(), rows, cols, cols, descending);
            }

            if (typeof(T) == typeof(float))
            {
                return StableOrderRowsFloat(values.AsSpan(), rows, cols, cols, descending);
            }
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var pairShape = new[] { rows, cols, cols };

        var isNaN = engine.TensorIsNan(values);
        var valid = engine.TensorWhere(isNaN, engine.TensorZerosLike(values), engine.TensorOnesLike(values));
        var clean = engine.TensorWhere(isNaN, engine.TensorFullLike(values, ops.MinValue), values);

        // Axis 1 is the element being ranked (j), axis 2 the element compared against it (l).
        var cleanJ = engine.TensorBroadcastTo(clean.Reshape(rows, cols, 1), pairShape);
        var cleanL = engine.TensorBroadcastTo(clean.Reshape(rows, 1, cols), pairShape);
        var validJ = engine.TensorBroadcastTo(valid.Reshape(rows, cols, 1), pairShape);
        var validL = engine.TensorBroadcastTo(valid.Reshape(rows, 1, cols), pairShape);
        var invalidJ = engine.ScalarMinusTensor(ops.One, validJ);
        var invalidL = engine.ScalarMinusTensor(ops.One, validL);
        var bothValid = engine.TensorMultiply(validL, validJ);

        // l sorts strictly before j: descending puts larger numbers first and NaN last, ascending puts NaN
        // first and smaller numbers first.
        var lStrictlyBefore = descending
            ? engine.TensorAdd(
                engine.TensorMultiply(validL, invalidJ),
                engine.TensorMultiply(bothValid, engine.TensorGreaterThan(cleanL, cleanJ)))
            : engine.TensorAdd(
                engine.TensorMultiply(invalidL, validJ),
                engine.TensorMultiply(bothValid, engine.TensorLessThan(cleanL, cleanJ)));
        var lEqual = engine.TensorAdd(
            engine.TensorMultiply(bothValid, engine.TensorEquals(cleanL, cleanJ)),
            engine.TensorMultiply(invalidL, invalidJ));

        // Columns, the tie-break and the rank are int: in T, Half loses column indices and stops counting at
        // 2048, which ties distinct elements.
        var column = engine.TensorArange<int>(0, cols);
        var columnJ = engine.TensorBroadcastTo(column.Reshape(1, cols, 1), pairShape);
        var columnL = engine.TensorBroadcastTo(column.Reshape(1, 1, cols), pairShape);
        var lEarlier = engine.TensorLessThan(columnL, columnJ);

        var before = engine.TensorAdd(lStrictlyBefore.Cast<int>(), engine.TensorMultiply(lEqual.Cast<int>(), lEarlier));
        var rank = engine.ReduceSum(before, new[] { 2 }, false);
        return engine.TensorArgsort(rank, 1, false);
    }

    /// <summary>
    /// Returns, for each row of a [rows, cols] tensor, the first <paramref name="k"/> columns of a STABLE
    /// ascending sort under <c>NumOps.Compare</c> ordering, smallest first: NaN ranks below every number
    /// (including negative infinity), so NaN entries come first, then the numbers, ties in column order. This is
    /// the order <c>Array.Sort</c> with <c>NumOps.Compare</c> gives, made stable.
    /// </summary>
    public static Tensor<int> StableSmallestK<T>(Tensor<T> values, int k)
    {
        if (values is null)
        {
            throw new ArgumentNullException(nameof(values));
        }

        int rows = values.Shape[0];
        int cols = values.Shape[1];
        if (k < 0 || k > cols)
        {
            throw new ArgumentOutOfRangeException(nameof(k));
        }

        if (rows == 0 || k == 0)
        {
            return new Tensor<int>(new[] { rows, k });
        }

        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && values is not SparseTensor<T> && values.IsContiguous && !values.HasPendingGpuData)
        {
            if (typeof(T) == typeof(double))
            {
                return StableOrderRowsDouble(values.AsSpan(), rows, cols, k, descending: false);
            }

            if (typeof(T) == typeof(float))
            {
                return StableOrderRowsFloat(values.AsSpan(), rows, cols, k, descending: false);
            }
        }

        return AiDotNetEngine.Current.TensorNarrow(StableOrderRows(values, descending: false), 1, 0, k);
    }

    /// <summary>
    /// Returns the order of a STABLE descending sort of a vector of any length under <c>NumOps.Compare</c>
    /// ordering (NaN ranks below every number, so it comes last), in O(n log n). This is the order
    /// <c>OrderByDescending</c> gives on the values.
    /// </summary>
    /// <param name="values">Values of any shape; they are ordered as one flat vector.</param>
    /// <returns>Flat indices of shape [n], largest value first.</returns>
    public static Tensor<int> StableDescendingOrder1D<T>(Tensor<T> values)
    {
        if (values is null)
        {
            throw new ArgumentNullException(nameof(values));
        }

        int n = values.Length;
        if (n == 0)
        {
            return new Tensor<int>(new[] { 0 });
        }

        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && values is not SparseTensor<T> && values.IsContiguous && !values.HasPendingGpuData)
        {
            if (typeof(T) == typeof(double))
            {
                var result = new Tensor<int>(new[] { n });
                StableOrderSingleRowDouble(
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan())),
                    n,
                    ref MemoryMarshal.GetReference(result.AsWritableSpan()),
                    n,
                    descending: true);
                return result;
            }

            if (typeof(T) == typeof(float))
            {
                var result = new Tensor<int>(new[] { n });
                StableOrderSingleRowFloat(
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan())),
                    n,
                    ref MemoryMarshal.GetReference(result.AsWritableSpan()),
                    n,
                    descending: true);
                return result;
            }
        }

        return StableOrderRows(values.Reshape(1, n), descending: true).Reshape(n);
    }

    /// <summary>
    /// Stable per-row sort order of a [rows, cols] tensor under <c>NumOps.Compare</c> ordering, in
    /// O(rows * cols * log cols). NaN ranks below every number: it comes first ascending and last descending.
    /// </summary>
    /// <remarks>
    /// NaN is first replaced by the row's smallest number, which merges it into the lowest value group. The engine
    /// sort then puts equal values next to each other in some order; each element's dense group rank, a NaN tier
    /// inside the group and its column form the unique 64-bit key <c>rank * 2c + tier * c + column</c>, so
    /// arg-sorting the key is unambiguous. The tier is the NaN flag descending (NaN after the numbers it joined) and
    /// its complement ascending (NaN before them).
    /// </remarks>
    private static Tensor<int> StableOrderRows<T>(Tensor<T> values, bool descending)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int rows = values.Shape[0];
        int cols = values.Shape[1];
        var shape = new[] { rows, cols };

        var isNaN = engine.TensorIsNan(values);
        var numbersOnly = engine.TensorWhere(isNaN, engine.TensorFullLike(values, ops.MaxValue), values);
        var rowMin = engine.TensorNarrow(engine.TensorSort(numbersOnly, 1, false).Values, 1, 0, 1);
        var clean = engine.TensorWhere(isNaN, engine.TensorBroadcastTo(rowMin, shape), values);

        // Dense rank of every value within its row, counted from the first in sort order
        var sorted = engine.TensorSort(clean, 1, descending);
        var startsGroup = cols == 1
            ? new Tensor<int>(new[] { rows, 1 })
            : engine.TensorConcatenate(
                new[]
                {
                    new Tensor<int>(new[] { rows, 1 }),
                    engine.TensorNotEquals(
                        engine.TensorNarrow(sorted.Values, 1, 1, cols - 1),
                        engine.TensorNarrow(sorted.Values, 1, 0, cols - 1)).Cast<int>(),
                },
                1);
        var sortedRank = engine.TensorCumSum(startsGroup, 1);

        // Back to the original columns: the sort indices are a permutation, so their argsort is unambiguous
        var inverse = engine.TensorArgsort(sorted.Indices, 1, false);
        var rank = engine.TensorTakeAlongDim(sortedRank, inverse, 1);

        long width = cols;
        var nanFlag = engine.TensorWhere(isNaN, Tensor<long>.CreateDefault(shape, 1L), new Tensor<long>(shape));
        var tier = descending ? nanFlag : engine.ScalarMinusTensor(1L, nanFlag);
        var columns = engine.TensorBroadcastTo(engine.TensorArange<int>(0, cols).Reshape(1, cols), shape).Cast<long>();
        var key = engine.TensorAdd(
            engine.TensorAdd(
                engine.TensorMultiplyScalar(rank.Cast<long>(), 2L * width),
                engine.TensorMultiplyScalar(tier, width)),
            columns);
        return engine.TensorArgsort(key, 1, false);
    }

    /// <summary>
    /// Returns the indices of the <paramref name="topK"/> largest scores, largest first, ties in index order
    /// and NaN last: the indices <c>OrderByDescending(score).Take(topK)</c> yields.
    /// </summary>
    public static int[] StableTopKDescending<T>(T[] scores, int topK)
    {
        if (scores is null)
        {
            throw new ArgumentNullException(nameof(scores));
        }

        int take = Math.Max(0, Math.Min(topK, scores.Length));
        if (take == 0)
        {
            return new int[0];
        }

        if (typeof(T) == typeof(double))
        {
            var topDouble = new int[take];
            StableOrderSingleRowDouble(
                ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan())),
                scores.Length,
                ref MemoryMarshal.GetReference(topDouble.AsSpan()),
                take,
                descending: true);
            return topDouble;
        }

        if (typeof(T) == typeof(float))
        {
            var topFloat = new int[take];
            StableOrderSingleRowFloat(
                ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan())),
                scores.Length,
                ref MemoryMarshal.GetReference(topFloat.AsSpan()),
                take,
                descending: true);
            return topFloat;
        }

        var order = StableDescendingOrder1D(new Tensor<T>(scores, new[] { scores.Length })).ToArray();
        var top = new int[take];
        Array.Copy(order, top, take);
        return top;
    }

    /// <summary>
    /// Returns the first index holding the maximum of a vector, with the same rules as
    /// <see cref="FirstMaxIndexPerRow{T}(Tensor{T}, ArgMaxScan)"/>.
    /// </summary>
    public static int FirstMaxIndex<T>(Tensor<T> values, ArgMaxScan scan = ArgMaxScan.CompareFromFirst)
    {
        if (values is null)
        {
            throw new ArgumentNullException(nameof(values));
        }

        if (values.Length > 0 && AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && values is not SparseTensor<T> && values.IsContiguous && !values.HasPendingGpuData)
        {
            if (typeof(T) == typeof(double))
            {
                return FirstMaxDouble(
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan())),
                    values.Length,
                    scan);
            }

            if (typeof(T) == typeof(float))
            {
                return FirstMaxFloat(
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan())),
                    values.Length,
                    scan);
            }
        }

        return FirstMaxIndexPerRow(values.Reshape(1, values.Length), scan).GetFlat(0);
    }

    private static int FirstMaxDouble(ref double row, int cols, ArgMaxScan scan)
    {
        if (scan == ArgMaxScan.GreaterThanFromMinValue)
        {
            double best = double.MinValue;
            int bestIdx = 0;
            for (int c = 0; c < cols; c++)
            {
                double v = Unsafe.Add(ref row, c);
                if (v > best)
                {
                    best = v;
                    bestIdx = c;
                }
            }

            return bestIdx;
        }

        double first = row;
        if (scan == ArgMaxScan.GreaterThanFromFirst)
        {
            if (double.IsNaN(first)) return 0;
            double best = first;
            int bestIdx = 0;
            for (int c = 1; c < cols; c++)
            {
                double v = Unsafe.Add(ref row, c);
                if (v > best)
                {
                    best = v;
                    bestIdx = c;
                }
            }

            return bestIdx;
        }

        double bestCmp = first;
        bool bestIsNan = double.IsNaN(bestCmp);
        int bestCmpIdx = 0;
        for (int c = 1; c < cols; c++)
        {
            double v = Unsafe.Add(ref row, c);
            if (bestIsNan)
            {
                if (!double.IsNaN(v))
                {
                    bestCmp = v;
                    bestIsNan = false;
                    bestCmpIdx = c;
                }
            }
            else if (v > bestCmp)
            {
                bestCmp = v;
                bestCmpIdx = c;
            }
        }

        return bestCmpIdx;
    }

    private static int FirstMaxFloat(ref float row, int cols, ArgMaxScan scan)
    {
        if (scan == ArgMaxScan.GreaterThanFromMinValue)
        {
            float best = float.MinValue;
            int bestIdx = 0;
            for (int c = 0; c < cols; c++)
            {
                float v = Unsafe.Add(ref row, c);
                if (v > best)
                {
                    best = v;
                    bestIdx = c;
                }
            }

            return bestIdx;
        }

        float first = row;
        if (scan == ArgMaxScan.GreaterThanFromFirst)
        {
            if (float.IsNaN(first)) return 0;
            float best = first;
            int bestIdx = 0;
            for (int c = 1; c < cols; c++)
            {
                float v = Unsafe.Add(ref row, c);
                if (v > best)
                {
                    best = v;
                    bestIdx = c;
                }
            }

            return bestIdx;
        }

        float bestCmp = first;
        bool bestIsNan = float.IsNaN(bestCmp);
        int bestCmpIdx = 0;
        for (int c = 1; c < cols; c++)
        {
            float v = Unsafe.Add(ref row, c);
            if (bestIsNan)
            {
                if (!float.IsNaN(v))
                {
                    bestCmp = v;
                    bestIsNan = false;
                    bestCmpIdx = c;
                }
            }
            else if (v > bestCmp)
            {
                bestCmp = v;
                bestCmpIdx = c;
            }
        }

        return bestCmpIdx;
    }

    private static Tensor<int> FirstMaxIndexPerRowDouble<T>(ReadOnlySpan<T> scores, int rows, int cols, ArgMaxScan scan)
    {
        var result = new Tensor<int>(new[] { rows });
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores));
        ref int dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
        for (int r = 0; r < rows; r++)
        {
            Unsafe.Add(ref dst, r) = FirstMaxDouble(ref Unsafe.Add(ref src, r * cols), cols, scan);
        }

        return result;
    }

    private static Tensor<int> FirstMaxIndexPerRowFloat<T>(ReadOnlySpan<T> scores, int rows, int cols, ArgMaxScan scan)
    {
        var result = new Tensor<int>(new[] { rows });
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores));
        ref int dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
        for (int r = 0; r < rows; r++)
        {
            Unsafe.Add(ref dst, r) = FirstMaxFloat(ref Unsafe.Add(ref src, r * cols), cols, scan);
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ComesBeforeOrEqualDouble(double a, double b, bool descending)
        => descending ? (double.IsNaN(b) || a >= b) : (double.IsNaN(a) || a <= b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ComesBeforeOrEqualFloat(float a, float b, bool descending)
        => descending ? (float.IsNaN(b) || a >= b) : (float.IsNaN(a) || a <= b);

    private static void InsertionSortDouble(ref double row, ref int idx, int left, int right, bool descending)
    {
        for (int i = left + 1; i < right; i++)
        {
            int keyIdx = Unsafe.Add(ref idx, i);
            double keyVal = Unsafe.Add(ref row, keyIdx);
            int j = i - 1;
            while (j >= left)
            {
                int prevIdx = Unsafe.Add(ref idx, j);
                if (ComesBeforeOrEqualDouble(Unsafe.Add(ref row, prevIdx), keyVal, descending))
                {
                    break;
                }

                Unsafe.Add(ref idx, j + 1) = prevIdx;
                j--;
            }

            Unsafe.Add(ref idx, j + 1) = keyIdx;
        }
    }

    private static void InsertionSortFloat(ref float row, ref int idx, int left, int right, bool descending)
    {
        for (int i = left + 1; i < right; i++)
        {
            int keyIdx = Unsafe.Add(ref idx, i);
            float keyVal = Unsafe.Add(ref row, keyIdx);
            int j = i - 1;
            while (j >= left)
            {
                int prevIdx = Unsafe.Add(ref idx, j);
                if (ComesBeforeOrEqualFloat(Unsafe.Add(ref row, prevIdx), keyVal, descending))
                {
                    break;
                }

                Unsafe.Add(ref idx, j + 1) = prevIdx;
                j--;
            }

            Unsafe.Add(ref idx, j + 1) = keyIdx;
        }
    }

    private static void StableSortIndicesDouble(ref double row, int[] idx, int[] tmp, int n, bool descending)
    {
        const int run = 16;
        ref int idxRef = ref idx[0];
        for (int i = 0; i < n; i += run)
        {
            InsertionSortDouble(ref row, ref idxRef, i, Math.Min(i + run, n), descending);
        }

        if (n <= run) return;

        int[] srcArr = idx;
        int[] dstArr = tmp;
        for (int width = run; width < n; width <<= 1)
        {
            ref int sRef = ref srcArr[0];
            ref int dRef = ref dstArr[0];
            int step = width << 1;
            for (int left = 0; left < n; left += step)
            {
                int mid = Math.Min(left + width, n);
                int right = Math.Min(left + step, n);
                int i = left;
                int j = mid;
                int k = left;
                while (i < mid && j < right)
                {
                    int li = Unsafe.Add(ref sRef, i);
                    int rj = Unsafe.Add(ref sRef, j);
                    if (ComesBeforeOrEqualDouble(Unsafe.Add(ref row, li), Unsafe.Add(ref row, rj), descending))
                    {
                        Unsafe.Add(ref dRef, k++) = li;
                        i++;
                    }
                    else
                    {
                        Unsafe.Add(ref dRef, k++) = rj;
                        j++;
                    }
                }

                while (i < mid) Unsafe.Add(ref dRef, k++) = Unsafe.Add(ref sRef, i++);
                while (j < right) Unsafe.Add(ref dRef, k++) = Unsafe.Add(ref sRef, j++);
            }

            int[] swap = srcArr;
            srcArr = dstArr;
            dstArr = swap;
        }

        if (!ReferenceEquals(srcArr, idx))
        {
            Array.Copy(srcArr, 0, idx, 0, n);
        }
    }

    private static void StableSortIndicesFloat(ref float row, int[] idx, int[] tmp, int n, bool descending)
    {
        const int run = 16;
        ref int idxRef = ref idx[0];
        for (int i = 0; i < n; i += run)
        {
            InsertionSortFloat(ref row, ref idxRef, i, Math.Min(i + run, n), descending);
        }

        if (n <= run) return;

        int[] srcArr = idx;
        int[] dstArr = tmp;
        for (int width = run; width < n; width <<= 1)
        {
            ref int sRef = ref srcArr[0];
            ref int dRef = ref dstArr[0];
            int step = width << 1;
            for (int left = 0; left < n; left += step)
            {
                int mid = Math.Min(left + width, n);
                int right = Math.Min(left + step, n);
                int i = left;
                int j = mid;
                int k = left;
                while (i < mid && j < right)
                {
                    int li = Unsafe.Add(ref sRef, i);
                    int rj = Unsafe.Add(ref sRef, j);
                    if (ComesBeforeOrEqualFloat(Unsafe.Add(ref row, li), Unsafe.Add(ref row, rj), descending))
                    {
                        Unsafe.Add(ref dRef, k++) = li;
                        i++;
                    }
                    else
                    {
                        Unsafe.Add(ref dRef, k++) = rj;
                        j++;
                    }
                }

                while (i < mid) Unsafe.Add(ref dRef, k++) = Unsafe.Add(ref sRef, i++);
                while (j < right) Unsafe.Add(ref dRef, k++) = Unsafe.Add(ref sRef, j++);
            }

            int[] swap = srcArr;
            srcArr = dstArr;
            dstArr = swap;
        }

        if (!ReferenceEquals(srcArr, idx))
        {
            Array.Copy(srcArr, 0, idx, 0, n);
        }
    }

    private static void StableSelectSmallKDouble(ref double row, int cols, ref int dst, int k, bool descending)
    {
        for (int i = 0; i < k; i++)
        {
            Unsafe.Add(ref dst, i) = i;
        }

        InsertionSortDouble(ref row, ref dst, 0, k, descending);
        double boundary = Unsafe.Add(ref row, Unsafe.Add(ref dst, k - 1));
        for (int c = k; c < cols; c++)
        {
            double v = Unsafe.Add(ref row, c);
            // c > every index in dst, so strictly better is required to displace boundary
            if (ComesBeforeOrEqualDouble(boundary, v, descending))
            {
                continue;
            }

            int j = k - 2;
            while (j >= 0)
            {
                int prevIdx = Unsafe.Add(ref dst, j);
                if (ComesBeforeOrEqualDouble(Unsafe.Add(ref row, prevIdx), v, descending))
                {
                    break;
                }

                Unsafe.Add(ref dst, j + 1) = prevIdx;
                j--;
            }

            Unsafe.Add(ref dst, j + 1) = c;
            boundary = Unsafe.Add(ref row, Unsafe.Add(ref dst, k - 1));
        }
    }

    private static void StableSelectSmallKFloat(ref float row, int cols, ref int dst, int k, bool descending)
    {
        for (int i = 0; i < k; i++)
        {
            Unsafe.Add(ref dst, i) = i;
        }

        InsertionSortFloat(ref row, ref dst, 0, k, descending);
        float boundary = Unsafe.Add(ref row, Unsafe.Add(ref dst, k - 1));
        for (int c = k; c < cols; c++)
        {
            float v = Unsafe.Add(ref row, c);
            if (ComesBeforeOrEqualFloat(boundary, v, descending))
            {
                continue;
            }

            int j = k - 2;
            while (j >= 0)
            {
                int prevIdx = Unsafe.Add(ref dst, j);
                if (ComesBeforeOrEqualFloat(Unsafe.Add(ref row, prevIdx), v, descending))
                {
                    break;
                }

                Unsafe.Add(ref dst, j + 1) = prevIdx;
                j--;
            }

            Unsafe.Add(ref dst, j + 1) = c;
            boundary = Unsafe.Add(ref row, Unsafe.Add(ref dst, k - 1));
        }
    }

    private static void StableOrderSingleRowDouble(ref double row, int cols, ref int dst, int take, bool descending)
    {
        if (take <= 32 && take * 2 < cols)
        {
            StableSelectSmallKDouble(ref row, cols, ref dst, take, descending);
            return;
        }

        int[] idx = ArrayPool<int>.Shared.Rent(cols);
        int[] tmp = ArrayPool<int>.Shared.Rent(cols);
        try
        {
            for (int c = 0; c < cols; c++) idx[c] = c;
            StableSortIndicesDouble(ref row, idx, tmp, cols, descending);
            for (int i = 0; i < take; i++) Unsafe.Add(ref dst, i) = idx[i];
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<int>.Shared.Return(tmp);
        }
    }

    private static void StableOrderSingleRowFloat(ref float row, int cols, ref int dst, int take, bool descending)
    {
        if (take <= 32 && take * 2 < cols)
        {
            StableSelectSmallKFloat(ref row, cols, ref dst, take, descending);
            return;
        }

        int[] idx = ArrayPool<int>.Shared.Rent(cols);
        int[] tmp = ArrayPool<int>.Shared.Rent(cols);
        try
        {
            for (int c = 0; c < cols; c++) idx[c] = c;
            StableSortIndicesFloat(ref row, idx, tmp, cols, descending);
            for (int i = 0; i < take; i++) Unsafe.Add(ref dst, i) = idx[i];
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<int>.Shared.Return(tmp);
        }
    }

    private static Tensor<int> StableOrderRowsDouble<T>(ReadOnlySpan<T> values, int rows, int cols, int take, bool descending)
    {
        var result = new Tensor<int>(new[] { rows, take });
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values));
        ref int dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
        if (take <= 32 && take * 2 < cols)
        {
            for (int r = 0; r < rows; r++)
            {
                StableSelectSmallKDouble(ref Unsafe.Add(ref src, r * cols), cols, ref Unsafe.Add(ref dst, r * take), take, descending);
            }

            return result;
        }

        int[] idx = ArrayPool<int>.Shared.Rent(cols);
        int[] tmp = ArrayPool<int>.Shared.Rent(cols);
        try
        {
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++) idx[c] = c;
                StableSortIndicesDouble(ref Unsafe.Add(ref src, r * cols), idx, tmp, cols, descending);
                ref int rowDst = ref Unsafe.Add(ref dst, r * take);
                for (int i = 0; i < take; i++) Unsafe.Add(ref rowDst, i) = idx[i];
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<int>.Shared.Return(tmp);
        }

        return result;
    }

    private static Tensor<int> StableOrderRowsFloat<T>(ReadOnlySpan<T> values, int rows, int cols, int take, bool descending)
    {
        var result = new Tensor<int>(new[] { rows, take });
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values));
        ref int dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
        if (take <= 32 && take * 2 < cols)
        {
            for (int r = 0; r < rows; r++)
            {
                StableSelectSmallKFloat(ref Unsafe.Add(ref src, r * cols), cols, ref Unsafe.Add(ref dst, r * take), take, descending);
            }

            return result;
        }

        int[] idx = ArrayPool<int>.Shared.Rent(cols);
        int[] tmp = ArrayPool<int>.Shared.Rent(cols);
        try
        {
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++) idx[c] = c;
                StableSortIndicesFloat(ref Unsafe.Add(ref src, r * cols), idx, tmp, cols, descending);
                ref int rowDst = ref Unsafe.Add(ref dst, r * take);
                for (int i = 0; i < take; i++) Unsafe.Add(ref rowDst, i) = idx[i];
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<int>.Shared.Return(tmp);
        }

        return result;
    }
}
