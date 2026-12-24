using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing;

/// <summary>
/// Whole-array engine helpers shared by the preprocessing transformers (column/row gathers, filled tensors,
/// ranked index selection and the scalar decisions iterative fits make once per iteration).
/// </summary>
internal static class PreprocessingTensorOps
{
    /// <summary>The smallest positive normal Half, 2^-14.</summary>
    private const double HalfSmallestNormal = 6.103515625e-05;

    /// <summary>
    /// <paramref name="epsilon"/> as a T, raised to the smallest positive normal value of T where it is below that. Half
    /// cannot hold 1e-10 (it rounds to 0), which turns "below epsilon" guards off and "+ epsilon" denominators back
    /// into divisions by zero; float, double and decimal keep <paramref name="epsilon"/> unchanged.
    /// </summary>
    public static T Tolerance<T>(double epsilon) =>
        MathHelper.GetNumericOperations<T>().FromDouble(typeof(T) == typeof(Half) ? Math.Max(epsilon, HalfSmallestNormal) : epsilon);

    /// <summary>
    /// The sum of the squares of every element, through <see cref="TensorReductionHelper.SumOfSquares{T}"/>, which
    /// works around the engine op being wrong for <c>double</c> in AiDotNet.Tensors 0.150.0.
    /// </summary>
    public static T SumOfSquares<T>(Tensor<T> x) => TensorReductionHelper.SumOfSquares(AiDotNetEngine.Current, x);

    /// <summary>
    /// Whether <typeparamref name="T"/> is a 16-bit float (Half or BFloat16). Sums of squares and their products
    /// overflow Half's 65504 maximum and lose BFloat16's 8-bit mantissa, so second-moment statistics are evaluated in
    /// float for these types and cast back once.
    /// </summary>
    public static bool IsNarrowFloat<T>() =>
        typeof(T) == typeof(Half) || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16);

    /// <summary>
    /// Linear solve <c>a x = b</c> with per-system failure info (<c>Linalg.SolveEx</c>) for any T, widened as
    /// <see cref="SolveOrMinimumNorm{T}"/> is: Half and BFloat16 to float, any other non-native T to double.
    /// </summary>
    public static (Tensor<T> Result, Tensor<int> Info) SolveEx<T>(Tensor<T> a, Tensor<T> b)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return AiDotNet.Helpers.LinalgDispatch<T>.SolveEx(a, b);

        if (IsNarrowFloat<T>())
        {
            var (floatResult, floatInfo) = AiDotNet.Helpers.LinalgDispatch<float>.SolveEx(a.Cast<float>(), b.Cast<float>());
            return (floatResult.Cast<T>(), floatInfo);
        }

        var (result, info) = AiDotNet.Helpers.LinalgDispatch<double>.SolveEx(a.Cast<double>(), b.Cast<double>());
        return (result.Cast<T>(), info);
    }

    /// <summary>
    /// Linear solve <c>a x = b</c> for any T, or the least-squares solution of smallest norm where <paramref name="a"/> is
    /// singular (<see cref="AiDotNet.Helpers.LinalgDispatch{T}.SolveOrMinimumNorm"/>). The tensor library's
    /// factorizations run only in float and double (torch.linalg.solve likewise rejects float16), so Half and
    /// BFloat16 systems are widened to float, any other T (decimal) to double, solved there and cast back once.
    /// </summary>
    public static Tensor<T> SolveOrMinimumNorm<T>(Tensor<T> a, Tensor<T> b)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return AiDotNet.Helpers.LinalgDispatch<T>.SolveOrMinimumNorm(a, b);

        return IsNarrowFloat<T>()
            ? AiDotNet.Helpers.LinalgDispatch<float>.SolveOrMinimumNorm(a.Cast<float>(), b.Cast<float>()).Cast<T>()
            : AiDotNet.Helpers.LinalgDispatch<double>.SolveOrMinimumNorm(a.Cast<double>(), b.Cast<double>()).Cast<T>();
    }

    /// <summary>
    /// Symmetric eigendecomposition (<c>Linalg.Eigh</c>: eigenvalues ascending, eigenvectors as columns) for any T,
    /// widened like <see cref="SolveOrMinimumNorm{T}"/>: the library's Eigh runs only in float and double.
    /// </summary>
    public static (Tensor<T> Values, Tensor<T> Vectors) SymmetricEigh<T>(Tensor<T> symmetric)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return AiDotNet.Helpers.LinalgDispatch<T>.Eigh(symmetric);

        if (IsNarrowFloat<T>())
        {
            var (floatValues, floatVectors) = AiDotNet.Helpers.LinalgDispatch<float>.Eigh(symmetric.Cast<float>());
            return (floatValues.Cast<T>(), floatVectors.Cast<T>());
        }

        var (values, vectors) = AiDotNet.Helpers.LinalgDispatch<double>.Eigh(symmetric.Cast<double>());
        return (values.Cast<T>(), vectors.Cast<T>());
    }

    /// <summary>
    /// Matrix inverse (<c>Linalg.Inv</c>, batched like it) for any T, widened like <see cref="SolveOrMinimumNorm{T}"/>: the
    /// library's Inv runs only in float and double.
    /// </summary>
    public static Tensor<T> Inverse<T>(Tensor<T> matrix)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return AiDotNet.Helpers.LinalgDispatch<T>.Inv(matrix);

        return IsNarrowFloat<T>()
            ? AiDotNet.Helpers.LinalgDispatch<float>.Inv(matrix.Cast<float>()).Cast<T>()
            : AiDotNet.Helpers.LinalgDispatch<double>.Inv(matrix.Cast<double>()).Cast<T>();
    }

    /// <summary>
    /// Singular value decomposition (<c>Linalg.Svd</c>: <c>input = U diag(S) Vh</c>, singular values descending) for
    /// any T, widened like <see cref="SolveOrMinimumNorm{T}"/>: the library's Svd runs only in float and double.
    /// </summary>
    public static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) Svd<T>(Tensor<T> input, bool fullMatrices = true)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return AiDotNet.Helpers.LinalgDispatch<T>.Svd(input, fullMatrices);

        if (IsNarrowFloat<T>())
        {
            var (floatU, floatS, floatVh) = AiDotNet.Helpers.LinalgDispatch<float>.Svd(input.Cast<float>(), fullMatrices);
            return (floatU.Cast<T>(), floatS.Cast<T>(), floatVh.Cast<T>());
        }

        var (u, singular, vh) = AiDotNet.Helpers.LinalgDispatch<double>.Svd(input.Cast<double>(), fullMatrices);
        return (u.Cast<T>(), singular.Cast<T>(), vh.Cast<T>());
    }

    /// <summary>Gathers the given columns of <paramref name="data"/> into a new matrix, in the given order.</summary>
    public static Matrix<T> SelectColumns<T>(Matrix<T> data, int[] columns)
    {
        int rows = data.Rows;
        int outCols = columns.Length;
        if (outCols == 0 || rows == 0)
            return new Matrix<T>(rows, outCols);

        int srcCols = data.Columns;
        for (int j = 0; j < outCols; j++)
        {
            if ((uint)columns[j] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(columns), $"Column index {columns[j]} is out of range [0, {srcCols}).");
        }

        var result = new Matrix<T>(rows, outCols);
        var src = data.AsSpan();
        var dst = result.AsWritableSpan();
        for (int r = 0; r < rows; r++)
        {
            int srcOffset = r * srcCols;
            int dstOffset = r * outCols;
            for (int j = 0; j < outCols; j++)
                dst[dstOffset + j] = src[srcOffset + columns[j]];
        }
        return result;
    }

    /// <summary>Gathers the given rows of <paramref name="data"/> into a new matrix, in the given order.</summary>
    public static Matrix<T> SelectRows<T>(Matrix<T> data, int[] rows)
    {
        int outRows = rows.Length;
        int cols = data.Columns;
        if (outRows == 0 || cols == 0)
            return new Matrix<T>(outRows, cols);

        int srcRows = data.Rows;
        var result = new Matrix<T>(outRows, cols);
        var src = data.AsSpan();
        var dst = result.AsWritableSpan();
        for (int i = 0; i < outRows; i++)
        {
            int srcRow = rows[i];
            if ((uint)srcRow >= (uint)srcRows)
                throw new ArgumentOutOfRangeException(nameof(rows), $"Row index {srcRow} is out of range [0, {srcRows}).");
            src.Slice(srcRow * cols, cols).CopyTo(dst.Slice(i * cols, cols));
        }
        return result;
    }

    /// <summary>Gathers the given elements of <paramref name="values"/> into a new vector, in the given order.</summary>
    public static Vector<T> SelectElements<T>(Vector<T> values, int[] positions)
    {
        int outLen = positions.Length;
        if (outLen == 0)
            return new Vector<T>(0);

        int srcLen = values.Length;
        var result = new Vector<T>(outLen);
        var src = values.AsSpan();
        var dst = result.AsWritableSpan();
        for (int i = 0; i < outLen; i++)
        {
            int pos = positions[i];
            if ((uint)pos >= (uint)srcLen)
                throw new ArgumentOutOfRangeException(nameof(positions), $"Element index {pos} is out of range [0, {srcLen}).");
            dst[i] = src[pos];
        }
        return result;
    }

    /// <summary>A tensor of the given shape with every element set to <paramref name="value"/>.</summary>
    public static Tensor<T> Filled<T>(int[] shape, T value)
    {
        var result = new Tensor<T>(shape);
        AiDotNetEngine.Current.TensorFill(result, value);
        return result;
    }

    /// <summary>
    /// The positions of the <paramref name="k"/> largest entries of a 1-D score tensor, returned in ascending
    /// index order (the usual "select top-k features, keep column order" step).
    /// </summary>
    public static int[] TopKIndicesSorted<T>(Tensor<T> scores, int k)
    {
        int count = Math.Min(Math.Max(k, 0), scores.Length);
        if (count == 0)
            return Array.Empty<int>();

        var order = StableOrder(scores, descending: true);
        var selected = order.AsSpan().Slice(0, count).ToArray();
        Array.Sort(selected);
        return selected;
    }

    /// <summary>
    /// The positions of the <paramref name="k"/> smallest entries of a 1-D score tensor, returned in ascending
    /// index order.
    /// </summary>
    public static int[] BottomKIndicesSorted<T>(Tensor<T> scores, int k)
    {
        int count = Math.Min(Math.Max(k, 0), scores.Length);
        if (count == 0)
            return Array.Empty<int>();

        var order = StableOrder(scores, descending: false);
        var selected = order.AsSpan().Slice(0, count).ToArray();
        Array.Sort(selected);
        return selected;
    }

    /// <summary>
    /// The indices that sort a 1-D tensor ascending (or descending), with tied values kept in their original
    /// index order, like LINQ <c>OrderBy</c>/<c>OrderByDescending</c>; with <paramref name="lastAmongTies"/>
    /// the tied values come in reverse index order instead. The engine argsort is not documented as stable, so
    /// it sorts a distinct composite key (rank of the value, then the index) whose order is unique.
    /// </summary>
    /// <remarks>
    /// NaN orders as the worst value in both directions: after every number (infinities included) when
    /// ascending, so a NaN p-value is never the most significant, and after every number when descending, so
    /// a NaN score is never the best. This matches scikit-learn, whose univariate selectors never pick a NaN.
    /// </remarks>
    private sealed class DoubleStableIndexComparer : IComparer<int>
    {
        private readonly double[] _values;
        private readonly bool _descending;
        private readonly bool _lastAmongTies;

        public DoubleStableIndexComparer(double[] values, bool descending, bool lastAmongTies)
        {
            _values = values;
            _descending = descending;
            _lastAmongTies = lastAmongTies;
        }

        public int Compare(int x, int y)
        {
            double vx = _values[x];
            double vy = _values[y];
            bool nx = double.IsNaN(vx);
            bool ny = double.IsNaN(vy);
            if (nx != ny) return nx ? 1 : -1;
            if (!nx && vx != vy)
            {
                int cmp = vx < vy ? -1 : 1;
                return _descending ? -cmp : cmp;
            }
            return _lastAmongTies ? y.CompareTo(x) : x.CompareTo(y);
        }
    }

    private sealed class FloatStableIndexComparer : IComparer<int>
    {
        private readonly float[] _values;
        private readonly bool _descending;
        private readonly bool _lastAmongTies;

        public FloatStableIndexComparer(float[] values, bool descending, bool lastAmongTies)
        {
            _values = values;
            _descending = descending;
            _lastAmongTies = lastAmongTies;
        }

        public int Compare(int x, int y)
        {
            float vx = _values[x];
            float vy = _values[y];
            bool nx = float.IsNaN(vx);
            bool ny = float.IsNaN(vy);
            if (nx != ny) return nx ? 1 : -1;
            if (!nx && vx != vy)
            {
                int cmp = vx < vy ? -1 : 1;
                return _descending ? -cmp : cmp;
            }
            return _lastAmongTies ? y.CompareTo(x) : x.CompareTo(y);
        }
    }

    public static int[] StableOrder<T>(Tensor<T> values, bool descending, bool lastAmongTies = false)
    {
        int count = values.Length;
        if (count == 0)
            return Array.Empty<int>();

        if (values.IsContiguous && typeof(T) == typeof(double))
        {
            var indices = new int[count];
            for (int i = 0; i < count; i++) indices[i] = i;
            double[] buf = ArrayPool<double>.Shared.Rent(count);
            try
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < count; i++) buf[i] = Unsafe.Add(ref srcRef, i);
                Array.Sort(indices, 0, count, new DoubleStableIndexComparer(buf, descending, lastAmongTies));
                return indices;
            }
            finally
            {
                ArrayPool<double>.Shared.Return(buf);
            }
        }

        if (values.IsContiguous && typeof(T) == typeof(float))
        {
            var indices = new int[count];
            for (int i = 0; i < count; i++) indices[i] = i;
            float[] buf = ArrayPool<float>.Shared.Rent(count);
            try
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < count; i++) buf[i] = Unsafe.Add(ref srcRef, i);
                Array.Sort(indices, 0, count, new FloatStableIndexComparer(buf, descending, lastAmongTies));
                return indices;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(buf);
            }
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var flat = values.Rank == 1 ? values : engine.Reshape(values, new[] { count });

        // NaN takes a placeholder 0 for the rank search (ranks stay monotone in the real values) and is then
        // given rank `count`, past every real value's rank, whichever way the order runs.
        var isNaN = engine.TensorIsNan(flat);
        var zeros = Filled(new[] { count }, ops.Zero);
        var nanPositions = MaskPositions(engine.TensorWhere(isNaN, Filled(new[] { count }, ops.One), zeros));
        var ranked = nanPositions.Length == 0 ? flat : engine.TensorWhere(isNaN, zeros, flat);
        var sorted = engine.TensorSort(ranked, 0, false).Item1;

        // ascending rank: #{m : v[m] < v[j]}; descending rank: #{m : v[m] > v[j]} = count - #{m : v[m] <= v[j]}
        var less = engine.TensorSearchSorted(sorted, ranked, false).AsSpan().ToArray();
        var atMost = engine.TensorSearchSorted(sorted, ranked, true).AsSpan().ToArray();
        var notANumber = new bool[count];
        foreach (int position in nanPositions)
            notANumber[position] = true;

        var keys = new long[count];
        for (int j = 0; j < count; j++)
        {
            long rank = notANumber[j] ? count : descending ? count - atMost[j] : less[j];
            keys[j] = rank * count + (lastAmongTies ? count - 1 - j : j);
        }

        return engine.TensorArgsort(new Tensor<long>(keys, new[] { count }), 0, false).AsSpan().ToArray();
    }

    /// <summary>
    /// The index of the first (lowest-index) largest entry of a 1-D tensor, a NaN ranking below every number: the
    /// first entry of <see cref="StableOrder{T}"/>, the one ranking every FirstArgMax shares.
    /// </summary>
    public static int FirstArgMax<T>(Tensor<T> values)
    {
        if (values.IsContiguous && values.Length > 0)
        {
            int count = values.Length;
            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                int bestIdx = 0;
                double bestVal = double.NaN;
                bool hasBest = false;
                for (int i = 0; i < count; i++)
                {
                    double v = Unsafe.Add(ref srcRef, i);
                    if (!double.IsNaN(v) && (!hasBest || v > bestVal))
                    {
                        bestVal = v;
                        bestIdx = i;
                        hasBest = true;
                    }
                }
                return bestIdx;
            }

            if (typeof(T) == typeof(float))
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                int bestIdx = 0;
                float bestVal = float.NaN;
                bool hasBest = false;
                for (int i = 0; i < count; i++)
                {
                    float v = Unsafe.Add(ref srcRef, i);
                    if (!float.IsNaN(v) && (!hasBest || v > bestVal))
                    {
                        bestVal = v;
                        bestIdx = i;
                        hasBest = true;
                    }
                }
                return bestIdx;
            }
        }

        return StableOrder(values, descending: true)[0];
    }

    /// <summary>
    /// The positions of the (at most <paramref name="k"/>) largest entries that are at least <paramref name="minimum"/>,
    /// returned in ascending index order.
    /// </summary>
    public static int[] TopKAtLeastSorted<T>(Tensor<T> scores, T minimum, int k)
    {
        // Only entries at least the minimum qualify; a NaN score never does (NaN >= minimum is false, as in master)
        var qualifies = AtLeast(scores, minimum).Cast<int>().AsSpan().ToArray();
        var selected = StableOrder(scores, descending: true).Where(i => qualifies[i] != 0).Take(Math.Max(k, 0)).ToArray();
        Array.Sort(selected);
        return selected;
    }

    /// <summary>
    /// Pearson correlation of every column of <paramref name="x"/> ([n, p]) with <paramref name="y"/> ([n]).
    /// A column (or target) whose centred sum of squares is not above <paramref name="epsilon"/> gets 0.
    /// </summary>
    public static Tensor<T> TargetCorrelations<T>(Tensor<T> x, Tensor<T> y, double epsilon = 1e-10)
    {
        if (IsNarrowFloat<T>())
            return TargetCorrelations(x.Cast<float>(), y.Cast<float>(), epsilon).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        T eps = Tolerance<T>(epsilon);
        var xc = engine.TensorSubtract(x, engine.ReduceMean(x, new[] { 0 }, true));
        var yc = engine.Reshape(engine.TensorSubtractScalar(y, engine.TensorMean(y)), new[] { n, 1 });
        var sxx = engine.ReduceSum(engine.TensorSquare(xc), new[] { 0 }, false);
        T syy = TensorReductionHelper.SumOfSquares(engine, yc);
        var zeros = new Tensor<T>(new[] { x.Shape[1] });
        if (!ops.GreaterThan(syy, eps))
            return zeros;
        return engine.TensorWhere(engine.TensorGreaterThan(sxx, eps), CenteredCorrelations(xc, yc), zeros);
    }

    /// <summary>
    /// Pearson correlation of every column of <paramref name="x"/> ([n, p]) with <paramref name="y"/> ([n]),
    /// 0 where <c>sqrt(sxx * syy)</c> is not above <paramref name="epsilon"/> (both inputs are centred first).
    /// </summary>
    public static Tensor<T> CorrelationsWithDenominatorGuard<T>(Tensor<T> x, Tensor<T> y, double epsilon = 1e-10)
    {
        if (IsNarrowFloat<T>())
            return CorrelationsWithDenominatorGuard(x.Cast<float>(), y.Cast<float>(), epsilon).Cast<T>();

        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0];
        int p = x.Shape[1];
        var xc = engine.TensorSubtract(x, engine.ReduceMean(x, new[] { 0 }, true));
        var yc = engine.Reshape(engine.TensorSubtractScalar(y, engine.TensorMean(y)), new[] { n, 1 });
        var sxx = engine.ReduceSum(engine.TensorSquare(xc), new[] { 0 }, false);
        // sqrt(sxx) sqrt(syy): the product sxx syy overflows a narrow T such as Half long before either factor does
        var denom = engine.TensorMultiplyScalar(
            engine.TensorSqrt(sxx), MathHelper.GetNumericOperations<T>().Sqrt(TensorReductionHelper.SumOfSquares(engine, yc)));
        return engine.TensorWhere(
            engine.TensorGreaterThan(denom, Tolerance<T>(epsilon)), CenteredCorrelations(xc, yc), new Tensor<T>(new[] { p }));
    }

    /// <summary>
    /// Pearson correlation of every centred column of <paramref name="xc"/> ([n, p]) with the centred
    /// <paramref name="yc"/> ([n, 1]), as [p]. r does not change when a column is scaled, so every column (and the
    /// target) is first divided by its largest magnitude: the sums of squares and cross products then stay at most
    /// n and the denominator is formed as <c>sqrt(sxx) sqrt(syy)</c>, so nothing overflows a narrow T such as Half
    /// (unscaled, the sums of squares of 100 ranks already pass Half's 65504). The caller guards degenerate columns.
    /// Half and BFloat16 are evaluated in float and cast back once: scaled or not, a sum accumulated in Half stops
    /// growing at 2048 (2048 + 1 rounds back to 2048), so past 2048 rows the norms would come out short.
    /// </summary>
    public static Tensor<T> CenteredCorrelations<T>(Tensor<T> xc, Tensor<T> yc)
    {
        if (IsNarrowFloat<T>())
            return CenteredCorrelations(xc.Cast<float>(), yc.Cast<float>()).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = xc.Shape[1];
        var xs = DivideColumnsByMaxMagnitude(xc);
        var ys = DivideColumnsByMaxMagnitude(yc);
        var sxy = engine.Reshape(engine.TensorMatMul(engine.TensorTranspose(xs), ys), new[] { p });
        var xNorm = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(xs), new[] { 0 }, false));
        T yNorm = ops.Sqrt(engine.TensorSum(engine.TensorSquare(ys)));
        return engine.TensorDivide(sxy, engine.TensorMultiplyScalar(xNorm, yNorm));
    }

    /// <summary>Every column of a 2-D tensor divided by its largest magnitude (an all-zero column is left as is).</summary>
    private static Tensor<T> DivideColumnsByMaxMagnitude<T>(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorDivide(x, SafeScale(engine.ReduceMax(engine.TensorAbs(x), new[] { 0 }, true)));
    }

    /// <summary>Column-wise minimum of a 2-D tensor ([n, p] to [p]).</summary>
    public static Tensor<T> ColumnMin<T>(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(x), new[] { 0 }, false));
    }

    /// <summary>The <paramref name="k"/>-th smallest value (0-based) of every column of a 2-D tensor ([n, p] to [p]).</summary>
    public static Tensor<T> ColumnOrderStatistic<T>(Tensor<T> x, int k)
    {
        var engine = AiDotNetEngine.Current;
        var (sorted, _) = engine.TensorSort(x, 0, false);
        return engine.TensorSliceAxis(sorted, 0, k);
    }

    /// <summary>Element-wise <c>x &gt;= row</c> for an [n, p] tensor against a [p] row, as a 0/1 [n, p] tensor.</summary>
    public static Tensor<T> AtLeastRow<T>(Tensor<T> x, Tensor<T> row)
    {
        var engine = AiDotNetEngine.Current;
        var broadcast = engine.TensorBroadcastTo(engine.Reshape(row, new[] { 1, row.Length }), x.Shape.ToArray());
        return engine.TensorGreaterEqual(x, broadcast); // NaN >= row is false, as in master
    }

    /// <summary>Column-wise maximum of a 2-D tensor ([n, p] to [p]).</summary>
    public static Tensor<T> ColumnMax<T>(Tensor<T> x) => AiDotNetEngine.Current.ReduceMax(x, new[] { 0 }, false);

    /// <summary>
    /// Equal-width histogram bin of every element of <paramref name="x"/> ([n, p]): each column is split into
    /// <paramref name="bins"/> bins of width <c>(max - min) / bins + 1e-10</c> and the bin index is
    /// <c>min(floor((x - min) / width), bins - 1)</c>. Returns the bins one-hot as [n, p * bins] (column j owns
    /// entries j * bins .. j * bins + bins - 1) and, in <paramref name="varying"/>, a [p] 0/1 mask of the columns
    /// whose range is at least 1e-10. Half and BFloat16 are binned in float and the 0/1 results cast back: in Half
    /// the range of finite values overflows past 65504, and 1e-10 (raised to 2^-14 there) would widen small bins.
    /// </summary>
    public static Tensor<T> EqualWidthBinOneHot<T>(Tensor<T> x, int bins, out Tensor<T> varying)
    {
        if (IsNarrowFloat<T>())
        {
            var wide = EqualWidthBinOneHot(x.Cast<float>(), bins, out var wideVarying);
            varying = wideVarying.Cast<T>();
            return wide.Cast<T>();
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = x.Shape[1];
        var min = ColumnMin(x);
        var range = engine.TensorSubtract(ColumnMax(x), min);
        var width = engine.TensorAddScalar(engine.TensorDivideScalar(range, ops.FromDouble(bins)), Tolerance<T>(1e-10));
        var scaled = engine.TensorDivide(
            engine.TensorSubtract(x, engine.Reshape(min, new[] { 1, p })), engine.Reshape(width, new[] { 1, p }));
        // Temporary lower limit of 0: the GPU engine gave bin -1 for doubles, as if the column minimum were rounded up.
        // Remove it once AiDotNet.Tensors reduces doubles exactly on the GPU.
        var binIndex = engine.TensorMax(engine.TensorMin(engine.TensorFloor(scaled), ops.FromDouble(bins - 1)), ops.Zero);
        varying = engine.TensorAddScalar(
            engine.TensorNegate(engine.TensorLessThan(range, Tolerance<T>(1e-10))), ops.One);
        return OneHotBins(binIndex, bins);
    }

    /// <summary>
    /// Range-scaled bins of every column of <paramref name="x"/> ([n, p]):
    /// <c>bin = min(floor((x - min) / (max - min) * (bins - 1)), bins - 1)</c>, 0 for a column whose range is not
    /// above 1e-10. Returns the bins one-hot as [n, p * bins]. Half and BFloat16 are binned in float and the 0/1
    /// result cast back: the range of finite Half values overflows past 65504.
    /// </summary>
    public static Tensor<T> RangeScaledBinOneHot<T>(Tensor<T> x, int bins)
    {
        if (IsNarrowFloat<T>())
            return RangeScaledBinOneHot(x.Cast<float>(), bins).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        var min = engine.Reshape(ColumnMin(x), new[] { 1, p });
        var range = engine.TensorSubtract(engine.Reshape(ColumnMax(x), new[] { 1, p }), min);
        var scaled = engine.TensorMultiplyScalar(engine.TensorDivide(engine.TensorSubtract(x, min), range), ops.FromDouble(bins - 1));
        // Temporary lower limit of 0: the GPU engine gave bin -1 for doubles, as if the column minimum were rounded up.
        // Remove it once AiDotNet.Tensors reduces doubles exactly on the GPU.
        var binIndex = engine.TensorMax(engine.TensorMin(engine.TensorFloor(scaled), ops.FromDouble(bins - 1)), ops.Zero);
        var varying = engine.TensorBroadcastTo(engine.TensorGreaterThan(range, Tolerance<T>(1e-10)), new[] { n, p });
        return OneHotBins(engine.TensorWhere(varying, binIndex, new Tensor<T>(new[] { n, p })), bins);
    }

    /// <summary>
    /// One-hot of integral bin indices held in T (each element of the [n, p] tensor is in 0..bins-1):
    /// returns [n, p * bins] where column j owns entries j * bins .. j * bins + bins - 1.
    /// </summary>
    public static Tensor<T> OneHotBins<T>(Tensor<T> binIndex, int bins)
    {
        int n = binIndex.Shape[0];
        int p = binIndex.Rank > 1 ? binIndex.Shape[1] : 1;
        return AiDotNetEngine.Current.Reshape(
            AiDotNetEngine.Current.TensorOneHot<T>(binIndex.Cast<int>(), bins), new[] { n, p * bins });
    }

    /// <summary>Element-wise <c>a &gt;= b</c> as a 0/1 tensor.</summary>
    public static Tensor<T> AtLeast<T>(Tensor<T> a, T b)
    {
        // Not 1 - (a < b): that is 1 for a NaN, where master's a >= b is false
        return AiDotNetEngine.Current.TensorGreaterEqual(a, Filled(a.Shape.ToArray(), b));
    }

    /// <summary>Element-wise logical not of a 0/1 tensor.</summary>
    public static Tensor<T> Not<T>(Tensor<T> mask) => OneMinus(mask);

    /// <summary>Element-wise <c>1 - x</c>.</summary>
    public static Tensor<T> OneMinus<T>(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorAddScalar(engine.TensorNegate(x), MathHelper.GetNumericOperations<T>().One);
    }

    /// <summary>
    /// Histogram mutual information (in bits) between every column of A and every column of B, from their
    /// one-hot bins (<see cref="EqualWidthBinOneHot{T}"/>): <c>sum pxy * log(pxy / (px * py) + logEpsilon)</c> over
    /// the non-empty joint cells, in bits (log2) or nats, optionally clamped at 0. Returns [pa, pb].
    /// </summary>
    public static Tensor<T> HistogramMutualInformation<T>(
        Tensor<T> oneHotA, Tensor<T> oneHotB, int bins, bool bits = true, double logEpsilon = 1e-10, bool clampAtZero = true)
    {
        var engine = AiDotNetEngine.Current;
        int n = oneHotA.Shape[0];
        int pa = oneHotA.Shape[1] / bins;
        int pb = oneHotB.Shape[1] / bins;
        double count = n;

        // Joint and marginal bin counts in double (exact up to 2^53): 0/1 sums in a narrow T such as Half stop
        // growing at 2048, and the marginal product overflows Half. Only the finished scores are converted to T.
        var a = oneHotA.Cast<double>();
        var b = oneHotB.Cast<double>();
        var joint = engine.TensorMatMul(engine.TensorTranspose(a), b);
        var marginalA = engine.ReduceSum(a, new[] { 0 }, false);
        var marginalB = engine.ReduceSum(b, new[] { 0 }, false);
        var pxy = engine.TensorDivideScalar(joint, count);
        var pxpy = engine.TensorDivideScalar(engine.TensorOuter(marginalA, marginalB), count * count);
        var ratio = engine.TensorDivide(pxy, pxpy);
        if (logEpsilon != 0)
            ratio = engine.TensorAddScalar(ratio, logEpsilon);
        var terms = engine.TensorMultiply(pxy, engine.TensorLog(ratio));
        if (bits)
            terms = engine.TensorDivideScalar(terms, Math.Log(2));
        var cells = engine.TensorWhere(engine.TensorGreaterThan(joint, 0.0), terms, new Tensor<double>(joint.Shape.ToArray()));
        var mi = engine.ReduceSum(engine.Reshape(cells, new[] { pa, bins, pb, bins }), new[] { 1, 3 }, false);
        return (clampAtZero ? engine.TensorMax(mi, 0.0) : mi).Cast<T>();
    }

    /// <summary>
    /// Integer class labels of a target (each value rounded to the nearest integer, ties to even, like
    /// <c>(int)Math.Round(value)</c>): the sorted distinct classes and, per row, the position of its class.
    /// </summary>
    public static int[] ClassLabels<T>(Vector<T> target, out int[] classes, out int[] classIndex)
    {
        int n = target.Length;
        if (n == 0)
        {
            classes = Array.Empty<int>();
            classIndex = Array.Empty<int>();
            return Array.Empty<int>();
        }

        int[] labels;
        if (typeof(T) == typeof(double))
        {
            labels = new int[n];
            ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
            for (int i = 0; i < n; i++)
                labels[i] = (int)Math.Round(Unsafe.Add(ref srcRef, i), MidpointRounding.ToEven);
        }
        else if (typeof(T) == typeof(float))
        {
            labels = new int[n];
            ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
            for (int i = 0; i < n; i++)
                labels[i] = (int)Math.Round(Unsafe.Add(ref srcRef, i), MidpointRounding.ToEven);
        }
        else
        {
            labels = AiDotNetEngine.Current.TensorRound(Tensor<T>.FromVector(target)).Cast<int>().AsSpan().ToArray();
        }

        var unique = new HashSet<int>();
        for (int i = 0; i < n; i++)
            unique.Add(labels[i]);

        classes = new int[unique.Count];
        unique.CopyTo(classes);
        Array.Sort(classes);

        classIndex = new int[n];
        if (classes.Length > 16)
        {
            var lookup = new Dictionary<int, int>(classes.Length);
            for (int c = 0; c < classes.Length; c++)
                lookup[classes[c]] = c;
            for (int i = 0; i < n; i++)
                classIndex[i] = lookup[labels[i]];
        }
        else
        {
            for (int i = 0; i < n; i++)
                classIndex[i] = Array.BinarySearch(classes, labels[i]);
        }

        return labels;
    }

    /// <summary>One-hot class membership [n, classCount] (0/1 in T) from per-row class positions.</summary>
    public static Tensor<T> ClassOneHot<T>(int[] classIndex, int classCount)
    {
        if (classIndex.Length == 0)
            return new Tensor<T>(new[] { 0, classCount });
        return AiDotNetEngine.Current.TensorOneHot<T>(
            new Tensor<int>((int[])classIndex.Clone(), new[] { classIndex.Length }), classCount);
    }

    /// <summary>
    /// 0/1 indicator [<paramref name="length"/>] of a single position, built from the int position (comparing a
    /// <see cref="Range{T}"/> in T against the position fails in Half above 2048, where integers are not all exact).
    /// </summary>
    public static Tensor<T> PositionOneHot<T>(int position, int length) =>
        AiDotNetEngine.Current.Reshape(
            AiDotNetEngine.Current.TensorOneHot<T>(new Tensor<int>(new[] { position }, new[] { 1 }), length), new[] { length });

    /// <summary>Row <paramref name="row"/> of a 2-D tensor as a [1, columns] tensor.</summary>
    public static Tensor<T> Row<T>(Tensor<T> x, int row) =>
        AiDotNetEngine.Current.TensorSlice(x, new[] { row, 0 }, new[] { 1, x.Shape[1] });

    /// <summary>Row <paramref name="row"/> of a 2-D tensor as a [columns] tensor.</summary>
    public static Tensor<T> RowVector<T>(Tensor<T> x, int row) =>
        AiDotNetEngine.Current.Reshape(Row(x, row), new[] { x.Shape[1] });

    /// <summary>Column <paramref name="column"/> of a 2-D tensor as an [n] tensor.</summary>
    public static Tensor<T> ColumnVector<T>(Tensor<T> x, int column) =>
        AiDotNetEngine.Current.Reshape(
            AiDotNetEngine.Current.TensorSlice(x, new[] { 0, column }, new[] { x.Shape[0], 1 }), new[] { x.Shape[0] });

    /// <summary>
    /// Column-wise minimum and maximum of the rows of <paramref name="x"/> ([n, p]) selected by a 0/1 row mask
    /// ([n]); the selection must be non-empty.
    /// </summary>
    public static (Tensor<T> Min, Tensor<T> Max) MaskedColumnRange<T>(Tensor<T> x, Tensor<T> rowMask)
    {
        var engine = AiDotNetEngine.Current;
        var shape = x.Shape.ToArray();
        var mask = engine.TensorBroadcastTo(engine.Reshape(rowMask, new[] { shape[0], 1 }), shape);
        var high = engine.TensorBroadcastTo(engine.Reshape(ColumnMax(x), new[] { 1, shape[1] }), shape);
        var low = engine.TensorBroadcastTo(engine.Reshape(ColumnMin(x), new[] { 1, shape[1] }), shape);
        return (ColumnMin(engine.TensorWhere(mask, x, high)), ColumnMax(engine.TensorWhere(mask, x, low)));
    }

    /// <summary>
    /// The sorted distinct values of a 1-D tensor. Every NaN is one category, placed first: the encoders key their
    /// categories by double (<c>double.NaN.Equals(double.NaN)</c> is true) and sort them with <c>OrderBy</c>, which
    /// orders NaN below every number.
    /// </summary>
    public static Tensor<T> SortedUnique<T>(Tensor<T> values)
    {
        if (values.Length == 0)
            return new Tensor<T>(new[] { 0 });

        var engine = AiDotNetEngine.Current;
        var flat = values.Rank == 1 ? values : engine.Reshape(values, new[] { values.Length });
        var numbers = MaskPositions(Not(NaNMask(flat)));
        if (numbers.Length == flat.Length)
            return engine.TensorUnique(flat, true);

        var nan = Filled(new[] { 1 }, MathHelper.GetNumericOperations<T>().FromDouble(double.NaN));
        if (numbers.Length == 0)
            return nan;

        var numeric = engine.TensorIndexSelect(flat, new Tensor<int>(numbers, new[] { numbers.Length }), 0);
        return engine.TensorConcatenate(new[] { nan, engine.TensorUnique(numeric, true) }, 0);
    }

    /// <summary>A 0/1 mask (in T) of the NaN entries of <paramref name="values"/>.</summary>
    private static Tensor<T> NaNMask<T>(Tensor<T> values)
    {
        var shape = values.Shape.ToArray();
        return AiDotNetEngine.Current.TensorWhere(
            AiDotNetEngine.Current.TensorIsNan(values), Filled(shape, MathHelper.GetNumericOperations<T>().One), new Tensor<T>(shape));
    }

    /// <summary>
    /// Looks every value up in a sorted list of distinct categories: returns each value's category position
    /// (clamped into range for values that are not categories) and, in <paramref name="found"/>, a 0/1 mask of
    /// the values that are categories. A NaN category (wherever it sits) is the category of every NaN value, as
    /// with master's double-keyed dictionaries; the numbers are searched among the numeric categories.
    /// </summary>
    public static Tensor<int> LookupSorted<T>(Tensor<T> sortedCategories, Tensor<T> values, out Tensor<T> found)
    {
        var engine = AiDotNetEngine.Current;
        int k = sortedCategories.Length;
        var shape = values.Shape.ToArray();
        if (k == 0 || values.Length == 0)
        {
            found = new Tensor<T>(shape);
            return new Tensor<int>(shape);
        }

        var nanCategories = MaskPositions(NaNMask(sortedCategories));
        if (nanCategories.Length == 0)
        {
            var positions = engine.TensorSearchSorted(sortedCategories, values, false).AsSpan().ToArray();
            for (int i = 0; i < positions.Length; i++)
                positions[i] = Math.Min(positions[i], k - 1);
            var index = new Tensor<int>(positions, shape);
            found = engine.TensorEquals(engine.TensorIndexSelect(sortedCategories, index, 0), values);
            return index;
        }

        var numericCategories = MaskPositions(Not(NaNMask(sortedCategories)));
        var isNaN = NaNMask(values).Cast<int>().AsSpan().ToArray();
        var lookup = new int[isNaN.Length];
        int m = numericCategories.Length;
        int[] searched = m == 0
            ? new int[isNaN.Length]
            : engine.TensorSearchSorted(
                engine.TensorIndexSelect(sortedCategories, new Tensor<int>(numericCategories, new[] { m }), 0), values, false)
                .AsSpan().ToArray();
        for (int i = 0; i < lookup.Length; i++)
            lookup[i] = isNaN[i] != 0 || m == 0 ? nanCategories[0] : numericCategories[Math.Min(searched[i], m - 1)];

        var nanAwareIndex = new Tensor<int>(lookup, shape);
        found = engine.TensorWhere(engine.TensorIsNan(values), Filled(shape, MathHelper.GetNumericOperations<T>().One),
            engine.TensorEquals(engine.TensorIndexSelect(sortedCategories, nanAwareIndex, 0), values));
        return nanAwareIndex;
    }

    /// <summary>
    /// Inverse of a label lookup: each label (truncated toward zero) in 0..categories-1 becomes that category;
    /// any other label keeps its value. The bounds are applied in float for Half and BFloat16, where the category
    /// count is not exact past 2048 (2049 rounds to 2048, which would reject the valid label 2048).
    /// </summary>
    public static Tensor<T> GatherCategories<T>(Tensor<T> categories, Tensor<T> labels)
    {
        var engine = AiDotNetEngine.Current;
        int k = categories.Length;
        if (k == 0 || labels.Length == 0)
            return labels;

        var truncated = engine.TensorTrunc(labels);
        Tensor<T> valid;
        Tensor<int> index;
        if (IsNarrowFloat<T>())
        {
            index = CategoryPositions(truncated.Cast<float>(), k, out var wideValid);
            valid = wideValid.Cast<T>();
        }
        else
        {
            index = CategoryPositions(truncated, k, out valid);
        }

        return engine.TensorWhere(valid, engine.TensorIndexSelect(categories, index, 0), labels);
    }

    /// <summary>
    /// The category position of every truncated label, clamped into 0..<paramref name="k"/>-1, and in
    /// <paramref name="valid"/> the 0/1 mask of the labels that were already in that range.
    /// </summary>
    private static Tensor<int> CategoryPositions<T>(Tensor<T> truncated, int k, out Tensor<T> valid)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        valid = engine.TensorMultiply(
            AtLeast(truncated, ops.Zero), engine.TensorLessThan(truncated, ops.FromDouble(k)));
        return engine.TensorClamp(truncated, ops.Zero, ops.FromDouble(k - 1)).Cast<int>();
    }

    /// <summary>
    /// Per-category sums of <paramref name="values"/> ([n]) for category positions <paramref name="index"/>, added
    /// by an index-add (torch.index_add) in O(n + categories) storage; a one-hot [n, categories] matrix product
    /// needs n * categories (8 GB of doubles for 100,000 rows of 10,000 categories).
    /// </summary>
    public static Tensor<T> CategorySums<T>(Tensor<int> index, Tensor<T> values, int categories)
    {
        var engine = AiDotNetEngine.Current;
        if (values.Length == 0)
            return new Tensor<T>(new[] { categories });
        var flatIndex = index.Rank == 1 ? index : engine.Reshape(index, new[] { index.Length });
        var flatValues = values.Rank == 1 ? values : engine.Reshape(values, new[] { values.Length });
        return engine.TensorIndexAdd(new Tensor<T>(new[] { categories }), 0, flatIndex, flatValues);
    }

    /// <summary>
    /// Per-category row counts for category positions <paramref name="index"/> (positions outside
    /// [0, <paramref name="categories"/>) are not counted). Counted in int and converted to T at the end, so a narrow
    /// T such as Half does not stop counting at 2048.
    /// </summary>
    public static Tensor<T> CategoryCounts<T>(Tensor<int> index, int categories)
    {
        var engine = AiDotNetEngine.Current;
        if (index.Length == 0)
            return new Tensor<T>(new[] { categories });
        var flat = index.Rank == 1 ? index : engine.Reshape(index, new[] { index.Length });
        var valid = engine.TensorMultiply(engine.TensorGreaterThan(flat, -1), engine.TensorLessThan(flat, categories));
        var binned = engine.TensorWhere(valid, flat, Filled(new[] { flat.Length }, categories));
        return engine.TensorNarrow(engine.TensorBinCount(binned, categories + 1), 0, 0, categories).Cast<T>();
    }

    /// <summary>Stacks [n] column tensors into an [n, columns] matrix.</summary>
    public static Matrix<T> StackColumns<T>(IReadOnlyList<Tensor<T>> columns, int rows)
    {
        if (columns.Count == 0)
            return new Matrix<T>(rows, 0);
        return AiDotNetEngine.Current.TensorStack(columns.ToArray(), 1).ToMatrix();
    }

    /// <summary>Column <paramref name="column"/> of a matrix as an [n] tensor.</summary>
    public static Tensor<T> Column<T>(Matrix<T> data, int column) => Tensor<T>.FromVector(data.GetColumn(column));

    /// <summary>
    /// For each row of a 0/1 mask ([n, w]), the column of its first non-zero entry, or <c>w</c> when the row is all zero.
    /// </summary>
    public static int[] FirstNonZeroPerRow<T>(Tensor<T> mask)
    {
        int n = mask.Shape[0];
        int w = mask.Shape[1];
        if (n == 0)
            return Array.Empty<int>();
        if (w == 0)
            return new int[n];

        if (mask.IsContiguous && typeof(T) == typeof(double))
        {
            var result = new int[n];
            ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mask.AsSpan()));
            for (int r = 0; r < n; r++)
            {
                int rowOffset = r * w;
                int found = w;
                for (int c = 0; c < w; c++)
                {
                    if (Unsafe.Add(ref srcRef, rowOffset + c) != 0.0)
                    {
                        found = c;
                        break;
                    }
                }
                result[r] = found;
            }
            return result;
        }

        if (mask.IsContiguous && typeof(T) == typeof(float))
        {
            var result = new int[n];
            ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mask.AsSpan()));
            for (int r = 0; r < n; r++)
            {
                int rowOffset = r * w;
                int found = w;
                for (int c = 0; c < w; c++)
                {
                    if (Unsafe.Add(ref srcRef, rowOffset + c) != 0.0f)
                    {
                        found = c;
                        break;
                    }
                }
                result[r] = found;
            }
            return result;
        }

        var engine = AiDotNetEngine.Current;
        // Positions and the sentinel w in int: Half holds integers exactly only up to 2048 (2049 rounds to 2048)
        var nonZero = engine.TensorNotEquals(mask, MathHelper.GetNumericOperations<T>().Zero).Cast<int>();
        var columnIndex = engine.TensorBroadcastTo(engine.Reshape(Range<int>(w), new[] { 1, w }), new[] { n, w });
        var candidates = engine.TensorWhere(nonZero, columnIndex, Filled(new[] { n, w }, w));
        var first = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(candidates), new[] { 1 }, false));
        return first.AsSpan().ToArray();
    }

    /// <summary>
    /// The 1-based position of each value among <paramref name="sortedCategories"/>, or 0 for values that are
    /// not categories; <paramref name="found"/> is the 0/1 mask of the values that are categories.
    /// </summary>
    public static int[] OrdinalCodes<T>(Tensor<T> sortedCategories, Tensor<T> values, out Tensor<T> found)
    {
        var position = LookupSorted(sortedCategories, values, out found).AsSpan().ToArray();
        var known = found.Cast<int>().AsSpan().ToArray();
        for (int i = 0; i < position.Length; i++)
            position[i] = known[i] != 0 ? position[i] + 1 : 0;
        return position;
    }

    /// <summary>
    /// The base-<paramref name="radix"/> digits (most significant first) of each integer code, as a
    /// <c>[codes, digits]</c> tensor.
    /// </summary>
    public static Tensor<T> DigitBlock<T>(int[] codes, int digits, int radix)
    {
        var result = new int[checked(codes.Length * digits)];
        for (int i = 0; i < codes.Length; i++)
        {
            int value = codes[i];
            for (int d = digits - 1; d >= 0; d--)
            {
                result[i * digits + d] = value % radix;
                value /= radix;
            }
        }

        return new Tensor<int>(result, new[] { codes.Length, digits }).Cast<T>();
    }

    /// <summary>
    /// Reads back the binary code of each row of a <c>[rows, bits]</c> block (most significant bit first),
    /// treating entries above 0.5 as set bits.
    /// </summary>
    public static int[] ReadBinaryCodes<T>(Tensor<T> block)
    {
        int rows = block.Shape[0];
        int bits = block.Shape[1];
        var set = AiDotNetEngine.Current
            .TensorGreaterThan(block, MathHelper.GetNumericOperations<T>().FromDouble(0.5))
            .Cast<int>().AsSpan().ToArray();
        var codes = new int[rows];
        for (int i = 0; i < rows; i++)
            for (int b = 0; b < bits; b++)
                if (set[i * bits + b] != 0)
                    codes[i] |= 1 << (bits - 1 - b);
        return codes;
    }

    /// <summary>
    /// A <c>[rows, cols]</c> matrix with entry <c>numerator(row, col) / denominator(col)</c>, for contrast
    /// matrices whose entries are ratios of small integers.
    /// </summary>
    public static Tensor<T> RationalMatrix<T>(int rows, int cols, Func<int, int, int> numerator, Func<int, int> denominator)
    {
        var num = new int[checked(rows * cols)];
        var den = new int[cols];
        for (int c = 0; c < cols; c++)
            den[c] = denominator(c);
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                num[r * cols + c] = numerator(r, c);

        var numerators = new Tensor<int>(num, new[] { rows, cols }).Cast<T>();
        if (rows == 0 || cols == 0)
            return numerators;

        var engine = AiDotNetEngine.Current;
        var denominators = new Tensor<int>(den, new[] { 1, cols }).Cast<T>();
        return engine.TensorDivide(numerators, engine.TensorBroadcastTo(denominators, new[] { rows, cols }));
    }

    /// <summary>
    /// Contrast-codes a column: each known category becomes its row of <paramref name="contrast"/> and unknown
    /// values become zeros, or throw <see cref="ArgumentException"/> when <paramref name="throwOnUnknown"/> is set.
    /// </summary>
    public static Tensor<T> ContrastBlock<T>(
        Tensor<T> sortedCategories, Tensor<T> contrast, Tensor<T> column, bool throwOnUnknown, int columnIndex)
    {
        var engine = AiDotNetEngine.Current;
        int rows = column.Length;
        int cols = contrast.Shape[1];
        var position = LookupSorted(sortedCategories, column, out var found);
        if (throwOnUnknown)
        {
            var missing = MaskPositions(Not(found));
            if (missing.Length > 0)
                throw new ArgumentException($"Unknown category value: {column.GetFlat(missing[0])} in column {columnIndex}");
        }

        if (rows == 0 || sortedCategories.Length == 0)
            return new Tensor<T>(new[] { rows, cols });

        return engine.TensorMultiply(
            engine.TensorIndexSelect(contrast, position, 0),
            engine.TensorBroadcastTo(engine.Reshape(found, new[] { rows, 1 }), new[] { rows, cols }));
    }

    /// <summary>Column <paramref name="column"/> of <paramref name="data"/> truncated toward zero to integer ids.</summary>
    public static int[] IntColumn<T>(Matrix<T> data, int column) =>
        data.Rows == 0
            ? Array.Empty<int>()
            : AiDotNetEngine.Current.TensorTrunc(Column(data, column)).Cast<int>().AsSpan().ToArray();

    /// <summary>
    /// <c>(x - min(x)) / (max(x) - min(x))</c>, dividing by 1 instead when the range is not positive. Half and
    /// BFloat16 are normalized in float and cast back: the range of finite Half values overflows past 65504.
    /// </summary>
    public static Tensor<T> MinMaxNormalize<T>(Tensor<T> x)
    {
        if (IsNarrowFloat<T>())
            return MinMaxNormalize(x.Cast<float>()).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T min = engine.TensorMinValue(x);
        T range = ops.Subtract(engine.TensorMaxValue(x), min);
        if (!ops.GreaterThan(range, ops.Zero))
            range = ops.One;
        return engine.TensorDivideScalar(engine.TensorSubtractScalar(x, min), range);
    }

    /// <summary>
    /// The equal-width block of each value: <c>min(trunc((x - min) / width), blocks - 1)</c> with
    /// <c>width = (max - min) / blocks</c>, or width 1 when that is not positive. Half and BFloat16 are blocked in
    /// float: the range of finite Half values overflows past 65504, giving an infinite width.
    /// </summary>
    public static int[] EqualWidthBlockIndex<T>(Tensor<T> x, int blocks)
    {
        if (x.Length == 0)
            return Array.Empty<int>();
        if (IsNarrowFloat<T>())
            return EqualWidthBlockIndex(x.Cast<float>(), blocks);

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T min = engine.TensorMinValue(x);
        T width = ops.Divide(ops.Subtract(engine.TensorMaxValue(x), min), ops.FromDouble(blocks));
        if (!ops.GreaterThan(width, ops.Zero))
            width = ops.One;

        var block = engine.TensorTrunc(engine.TensorDivideScalar(engine.TensorSubtractScalar(x, min), width));
        return engine.TensorClamp(block, ops.Zero, ops.FromDouble(blocks - 1)).Cast<int>().AsSpan().ToArray();
    }

    /// <summary>
    /// The Euclidean distance of every row of <paramref name="data"/> from the column means. With
    /// <paramref name="standardize"/>, each column difference is first divided by the column's population
    /// standard deviation (1 where that is below 1e-10). Half and BFloat16 are evaluated in float and cast back:
    /// the column mean and the differences from it pass 65504 for representable data (65504 - 21835 = 87339 for a
    /// column [-65504, 65504, 65504]), although the standardized distances do not.
    /// </summary>
    public static Tensor<T> CentroidDistances<T>(Matrix<T> data, bool standardize) =>
        IsNarrowFloat<T>()
            ? CentroidDistances(Tensor<T>.FromMatrix(data).Cast<float>(), standardize).Cast<T>()
            : CentroidDistances(Tensor<T>.FromMatrix(data), standardize);

    private static Tensor<T> CentroidDistances<T>(Tensor<T> x, bool standardize)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var diff = engine.TensorSubtract(x, engine.ReduceMean(x, new[] { 0 }, true));
        if (standardize)
        {
            var std = ScaledRootMeanSquare(diff, 0);
            var tiny = engine.TensorLessThan(std, Tolerance<T>(1e-10));
            std = engine.TensorWhere(tiny, Filled(std.Shape.ToArray(), ops.One), std);
            diff = engine.TensorDivide(diff, std);
        }

        return RowNorms(diff);
    }

    /// <summary>
    /// The Euclidean norm of every row of a 2-D tensor ([n, p] to [n]), computed as <c>s * sqrt(sum((x / s)^2))</c>
    /// with <c>s</c> the row's largest magnitude: the plain sum of squares overflows Half (max 65504) once an entry
    /// passes 256, where master's double sums did not. Half and BFloat16 are evaluated in float and cast back: even
    /// scaled, a row of 65,536 ones sums its squares to 65,536, past Half's maximum, though its norm 256 is not.
    /// </summary>
    public static Tensor<T> RowNorms<T>(Tensor<T> x)
    {
        // The span loop records nothing on a tape, so recording, graph-capture and non-CPU calls use the engine.
        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && x.Rank == 2 && x is not SparseTensor<T> && x.IsContiguous && !x.HasPendingGpuData
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int p = x.Shape[1];
            var result = new Tensor<T>(new[] { n });
            if (n == 0 || p == 0)
                return result;

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < n; r++)
                {
                    int rowOffset = r * p;
                    double scale = 0.0;
                    bool hasNaN = false;
                    for (int c = 0; c < p; c++)
                    {
                        double v = Unsafe.Add(ref srcRef, rowOffset + c);
                        if (double.IsNaN(v)) { hasNaN = true; break; }
                        double av = Math.Abs(v);
                        if (av > scale) scale = av;
                    }
                    if (hasNaN)
                    {
                        Unsafe.Add(ref dstRef, r) = double.NaN;
                        continue;
                    }
                    if (scale == 0.0)
                    {
                        Unsafe.Add(ref dstRef, r) = 0.0;
                        continue;
                    }
                    if (double.IsInfinity(scale))
                    {
                        Unsafe.Add(ref dstRef, r) = double.PositiveInfinity;
                        continue;
                    }
                    // A subnormal scale (e.g. a row of double.Epsilon) has an infinite reciprocal: divide instead.
                    double invScale = 1.0 / scale;
                    bool divide = double.IsInfinity(invScale);
                    double sum = 0.0;
                    for (int c = 0; c < p; c++)
                    {
                        double v = Unsafe.Add(ref srcRef, rowOffset + c);
                        double u = divide ? v / scale : v * invScale;
                        sum += u * u;
                    }
                    Unsafe.Add(ref dstRef, r) = scale * Math.Sqrt(sum);
                }
                return result;
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < n; r++)
                {
                    int rowOffset = r * p;
                    float scale = 0.0f;
                    bool hasNaN = false;
                    for (int c = 0; c < p; c++)
                    {
                        float v = Unsafe.Add(ref srcRef, rowOffset + c);
                        if (float.IsNaN(v)) { hasNaN = true; break; }
                        float av = Math.Abs(v);
                        if (av > scale) scale = av;
                    }
                    if (hasNaN)
                    {
                        Unsafe.Add(ref dstRef, r) = float.NaN;
                        continue;
                    }
                    if (scale == 0.0f)
                    {
                        Unsafe.Add(ref dstRef, r) = 0.0f;
                        continue;
                    }
                    if (float.IsInfinity(scale))
                    {
                        Unsafe.Add(ref dstRef, r) = float.PositiveInfinity;
                        continue;
                    }
                    float invScale = 1.0f / scale;
                    bool divide = float.IsInfinity(invScale);
                    double sum = 0.0;
                    for (int c = 0; c < p; c++)
                    {
                        float v = Unsafe.Add(ref srcRef, rowOffset + c);
                        float u = divide ? v / scale : v * invScale;
                        sum += u * u;
                    }
                    Unsafe.Add(ref dstRef, r) = scale * (float)Math.Sqrt(sum);
                }
                return result;
            }
        }

        if (IsNarrowFloat<T>())
            return RowNorms(x.Cast<float>()).Cast<T>();

        var engine = AiDotNetEngine.Current;
        int rows = x.Shape[0];
        var sc = SafeScale(engine.ReduceMax(engine.TensorAbs(x), new[] { 1 }, true));
        var unit = engine.TensorDivide(x, engine.TensorBroadcastTo(sc, x.Shape.ToArray()));
        var norm = engine.TensorSqrt(engine.ReduceSum(engine.TensorMultiply(unit, unit), new[] { 1 }, true));
        return engine.Reshape(engine.TensorMultiply(sc, norm), new[] { rows });
    }

    /// <summary>
    /// <c>sqrt(mean(x^2))</c> along <paramref name="axis"/> of a 2-D tensor (kept as a size-1 axis), scaled by the
    /// largest magnitude first so the squares cannot overflow a narrow T such as Half.
    /// </summary>
    private static Tensor<T> ScaledRootMeanSquare<T>(Tensor<T> x, int axis)
    {
        var engine = AiDotNetEngine.Current;
        var scale = SafeScale(engine.ReduceMax(engine.TensorAbs(x), new[] { axis }, true));
        var unit = engine.TensorDivide(x, engine.TensorBroadcastTo(scale, x.Shape.ToArray()));
        return engine.TensorMultiply(scale, engine.TensorSqrt(engine.ReduceMean(engine.TensorMultiply(unit, unit), new[] { axis }, true)));
    }

    /// <summary>A scale tensor with its zero entries replaced by 1 (an all-zero slice keeps norm 0).</summary>
    private static Tensor<T> SafeScale<T>(Tensor<T> scale)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var shape = scale.Shape.ToArray();
        return engine.TensorWhere(engine.TensorGreaterThan(scale, ops.Zero), scale, Filled(shape, ops.One));
    }

    /// <summary>The values 0, 1, ..., count - 1 as a 1-D tensor.</summary>
    public static Tensor<T> Range<T>(int count) =>
        new Tensor<int>(Enumerable.Range(0, count).ToArray(), new[] { count }).Cast<T>();

    /// <summary>The positions where a 0/1 mask tensor is non-zero, in ascending order.</summary>
    public static int[] MaskPositions<T>(Tensor<T> mask)
    {
        var flat = mask.Rank == 1 ? mask : AiDotNetEngine.Current.Reshape(mask, new[] { mask.Length });
        var coordinates = AiDotNetEngine.Current.TensorNonzero(flat);
        return coordinates.AsSpan().ToArray();
    }

    /// <summary>The number of non-zero entries of a 0/1 mask tensor.</summary>
    public static int CountNonZero<T>(Tensor<T> mask) => AiDotNetEngine.Current.TensorCountNonzero(mask);

    /// <summary>A per-iteration scalar decision: whether <paramref name="value"/> is below <paramref name="limit"/>.</summary>
    public static bool IsBelow<T>(T value, T limit) => MathHelper.GetNumericOperations<T>().LessThan(value, limit);

    /// <summary>A per-iteration scalar decision: whether <paramref name="value"/> is above <paramref name="limit"/>.</summary>
    public static bool IsAbove<T>(T value, T limit) => MathHelper.GetNumericOperations<T>().GreaterThan(value, limit);

    /// <summary>A count (or other integer) as a scalar of type T.</summary>
    public static T CountAsScalar<T>(int value) => MathHelper.GetNumericOperations<T>().FromDouble(value);

    /// <summary><c>max(a, b)</c> of two scalars.</summary>
    public static T ScalarMax<T>(T a, T b)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return ops.GreaterThan(a, b) ? a : b;
    }
}
