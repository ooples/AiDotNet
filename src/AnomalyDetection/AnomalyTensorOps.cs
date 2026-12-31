using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Simd = System.Numerics.Vector;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// Whole-array engine building blocks shared by the anomaly detectors (row broadcasting, column
/// statistics, sliding windows, row selection). Everything stays generic in the numeric type.
/// </summary>
internal static class AnomalyTensorOps
{
    // Upper bound on the elements of one block of row pairs materialised by the pairwise helpers.
    private const int PairBlockElements = 1 << 22;

    // Student and chi-square quantiles use the same bisection. Bound doubling for probabilities
    // rounded to one. Two hundred halvings cover tiny tails while 1e-13 leaves room for CDF roundoff.
    private const double QuantileBracketLimit = 1e15;
    private const int QuantileMaxIterations = 200;
    private const double QuantileRelativeTolerance = 1e-13;

    private static IEngine Engine => AiDotNetEngine.Current;

    internal static bool IsDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    internal static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Applies <paramref name="scoreBlock"/> to bounded row blocks of <paramref name="rows"/> ([n, d]) and
    /// concatenates the per-block results along axis 0, so a per-row computation that materialises
    /// <paramref name="elementsPerRow"/> elements per row (e.g. a query-by-reference kernel) never holds more
    /// than about one block of them at a time.
    /// </summary>
    internal static Tensor<T> MapRowBlocks<T>(Tensor<T> rows, long elementsPerRow, Func<Tensor<T>, Tensor<T>> scoreBlock)
    {
        int n = rows.Shape[0];
        int d = rows.Shape[1];
        int rowsPerBlock = (int)Math.Max(1, Math.Min(n, PairBlockElements / Math.Max(1, elementsPerRow)));
        if (rowsPerBlock >= n)
        {
            return scoreBlock(rows);
        }

        var blocks = new List<Tensor<T>>();
        for (int first = 0; first < n; first += rowsPerBlock)
        {
            int count = Math.Min(rowsPerBlock, n - first);
            blocks.Add(scoreBlock(Engine.TensorSlice(rows, new[] { first, 0 }, new[] { count, d })));
        }

        return Engine.TensorConcatenate(blocks.ToArray(), 0);
    }

    /// <summary>Copies a matrix into a [rows, columns] tensor.</summary>
    internal static Tensor<T> ToTensor<T>(Matrix<T> matrix) => Tensor<T>.FromMatrix(matrix);

    /// <summary>Repeats a length-n vector tensor as the n x width matrix whose row i is filled with v[i].</summary>
    internal static Tensor<T> BroadcastColumn<T>(Tensor<T> values, int width)
    {
        int n = values.Length;
        return Engine.TensorBroadcastTo(Engine.Reshape(values, new[] { n, 1 }), new[] { n, width });
    }

    /// <summary>Repeats a length-d vector tensor as the rows x d matrix whose every row is v.</summary>
    internal static Tensor<T> BroadcastRow<T>(Tensor<T> values, int rows)
    {
        int d = values.Length;
        return Engine.TensorBroadcastTo(Engine.Reshape(values, new[] { 1, d }), new[] { rows, d });
    }

    /// <summary>m - row, row subtracted from every row of m.</summary>
    internal static Tensor<T> SubtractRow<T>(Tensor<T> m, Tensor<T> row)
        => TryApplyRowOp(m, row, 0) ?? Engine.TensorSubtract(m, BroadcastRow(row, m.Shape[0]));

    /// <summary>m / row, every row of m divided element-wise by row.</summary>
    internal static Tensor<T> DivideRow<T>(Tensor<T> m, Tensor<T> row)
        => TryApplyRowOp(m, row, 1) ?? Engine.TensorDivide(m, BroadcastRow(row, m.Shape[0]));

    /// <summary>m * row, every row of m multiplied element-wise by row.</summary>
    internal static Tensor<T> MultiplyRow<T>(Tensor<T> m, Tensor<T> row)
        => TryApplyRowOp(m, row, 2) ?? Engine.TensorMultiply(m, BroadcastRow(row, m.Shape[0]));

    /// <summary>Row i of m divided by values[i].</summary>
    internal static Tensor<T> DivideColumn<T>(Tensor<T> m, Tensor<T> values)
        => TryApplyColOp(m, values, 1) ?? Engine.TensorDivide(m, BroadcastColumn(values, m.Shape[1]));

    /// <summary>m[i, j] - values[i].</summary>
    internal static Tensor<T> SubtractColumn<T>(Tensor<T> m, Tensor<T> values)
        => TryApplyColOp(m, values, 0) ?? Engine.TensorSubtract(m, BroadcastColumn(values, m.Shape[1]));

    /// <summary>Row i of m multiplied by values[i].</summary>
    internal static Tensor<T> MultiplyColumn<T>(Tensor<T> m, Tensor<T> values)
        => TryApplyColOp(m, values, 2) ?? Engine.TensorMultiply(m, BroadcastColumn(values, m.Shape[1]));

    private static Tensor<T>? TryApplyRowOp<T>(Tensor<T> m, Tensor<T> row, int op)
    {
        if (!IsDirectCpu<T>() || !IsDirectTensor(m) || !IsDirectTensor(row) || m.Rank != 2
            || (typeof(T) != typeof(double) && typeof(T) != typeof(float)))
            return null;
        int r = m.Shape[0], c = m.Shape[1];
        if (row.Length != c) return null;
        var result = new Tensor<T>(new[] { r, c });
        if (r == 0 || c == 0) return result;
        if (typeof(T) == typeof(double))
        {
            ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(m.AsSpan()));
            ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(row.AsSpan()));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < r; i++)
            {
                int off = i * c;
                if (op == 0) for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) - Unsafe.Add(ref vRef, j);
                else if (op == 1) for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) / Unsafe.Add(ref vRef, j);
                else for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) * Unsafe.Add(ref vRef, j);
            }
        }
        else
        {
            ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(m.AsSpan()));
            ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(row.AsSpan()));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < r; i++)
            {
                int off = i * c;
                if (op == 0) for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) - Unsafe.Add(ref vRef, j);
                else if (op == 1) for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) / Unsafe.Add(ref vRef, j);
                else for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) * Unsafe.Add(ref vRef, j);
            }
        }
        return result;
    }

    private static Tensor<T>? TryApplyColOp<T>(Tensor<T> m, Tensor<T> values, int op)
    {
        if (!IsDirectCpu<T>() || !IsDirectTensor(m) || !IsDirectTensor(values) || m.Rank != 2
            || (typeof(T) != typeof(double) && typeof(T) != typeof(float)))
            return null;
        int r = m.Shape[0], c = m.Shape[1];
        if (values.Length != r) return null;
        var result = new Tensor<T>(new[] { r, c });
        if (r == 0 || c == 0) return result;
        if (typeof(T) == typeof(double))
        {
            ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(m.AsSpan()));
            ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < r; i++)
            {
                int off = i * c;
                double s = Unsafe.Add(ref vRef, i);
                if (op == 0) for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) - s;
                else if (op == 1) { double inv = 1.0 / s; for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) * inv; }
                else for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) * s;
            }
        }
        else
        {
            ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(m.AsSpan()));
            ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < r; i++)
            {
                int off = i * c;
                float s = Unsafe.Add(ref vRef, i);
                if (op == 0) for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) - s;
                else if (op == 1) { float inv = 1.0f / s; for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) * inv; }
                else for (int j = 0; j < c; j++) Unsafe.Add(ref dRef, off + j) = Unsafe.Add(ref mRef, off + j) * s;
            }
        }
        return result;
    }

    /// <summary>
    /// The trailing windows of a 1-D series: row i holds series[i - window + 1 .. i], zero-padded where
    /// the window starts before the series. <paramref name="mask"/> is 1 at real entries, 0 at padding.
    /// </summary>
    internal static Tensor<T> TrailingWindows<T>(Tensor<T> series, int window, out Tensor<T> mask)
        => SlidingWindows(series, window - 1, 0, out mask);

    /// <summary>
    /// The sliding windows of a 1-D series of length n: row i holds series[i - before .. i + after],
    /// zero-padded where the window runs past either end. <paramref name="mask"/> ([n, before + after + 1])
    /// is 1 at real entries and 0 at padding, so its row sums are the truncated window lengths.
    /// </summary>
    internal static Tensor<T> SlidingWindows<T>(Tensor<T> series, int before, int after, out Tensor<T> mask)
    {
        var engine = Engine;
        int n = series.Length;
        int width = before + after + 1;
        var ones = Tensor<T>.CreateOnes(new[] { n });
        if (width == 1)
        {
            mask = engine.Reshape(ones, new[] { n, 1 });
            return engine.Reshape(series, new[] { n, 1 });
        }

        var parts = new List<Tensor<T>>(3);
        var maskParts = new List<Tensor<T>>(3);
        if (before > 0)
        {
            parts.Add(Tensor<T>.CreateZeros(new[] { before }));
            maskParts.Add(Tensor<T>.CreateZeros(new[] { before }));
        }

        parts.Add(series);
        maskParts.Add(ones);
        if (after > 0)
        {
            parts.Add(Tensor<T>.CreateZeros(new[] { after }));
            maskParts.Add(Tensor<T>.CreateZeros(new[] { after }));
        }

        mask = engine.TensorUnfold(engine.TensorConcatenate(maskParts.ToArray(), 0), 0, width, 1);
        return engine.TensorUnfold(engine.TensorConcatenate(parts.ToArray(), 0), 0, width, 1);
    }

    /// <summary>
    /// Exact squared Euclidean distances between every row of x ([n, d]) and every row of y ([m, d]),
    /// summed from the explicit differences (no ||x||^2 + ||y||^2 - 2xy cancellation). Row pairs are
    /// materialised in bounded blocks.
    /// </summary>
    internal static Tensor<T> PairwiseSquaredDistances<T>(Tensor<T> x, Tensor<T> y)
    {
        var engine = Engine;
        int n = x.Shape[0];
        int m = y.Shape[0];
        int d = x.Shape[1];
        if (y.Shape[1] != d)
        {
            throw new ArgumentException(
                $"Feature count mismatch: x has {d} columns but y has {y.Shape[1]}.", nameof(y));
        }

        if (n == 0 || m == 0 || d == 0)
        {
            return Tensor<T>.CreateZeros(new[] { n, m });
        }

        if (IsDirectCpu<T>() && IsDirectTensor(x) && IsDirectTensor(y) && x.Rank == 2 && y.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { n, m });
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int xOff = i * d;
                    int rOff = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        int yOff = j * d;
                        double sum = 0.0;
                        for (int k = 0; k < d; k++)
                        {
                            double diff = Unsafe.Add(ref xRef, xOff + k) - Unsafe.Add(ref yRef, yOff + k);
                            sum += diff * diff;
                        }
                        Unsafe.Add(ref dRef, rOff + j) = sum;
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int xOff = i * d;
                    int rOff = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        int yOff = j * d;
                        float sum = 0.0f;
                        for (int k = 0; k < d; k++)
                        {
                            float diff = Unsafe.Add(ref xRef, xOff + k) - Unsafe.Add(ref yRef, yOff + k);
                            sum += diff * diff;
                        }
                        Unsafe.Add(ref dRef, rOff + j) = sum;
                    }
                }
            }
            return result;
        }

        long perRow = (long)m * d;
        int rowsPerBlock = (int)Math.Max(1, Math.Min(n, PairBlockElements / perRow));
        if (rowsPerBlock >= n)
        {
            return engine.Reshape(RowPairSquaredDistances(x, y, n), new[] { n, m });
        }

        // Collect the row blocks and concatenate once (TensorSetSlice would copy the whole result per block)
        var blocks = new List<Tensor<T>>();
        for (int start = 0; start < n; start += rowsPerBlock)
        {
            int count = Math.Min(rowsPerBlock, n - start);
            var block = engine.TensorSlice(x, new[] { start, 0 }, new[] { count, d });
            blocks.Add(engine.Reshape(RowPairSquaredDistances(block, y, count), new[] { count, m }));
        }

        return engine.TensorConcatenate(blocks.ToArray(), 0);
    }

    /// <summary>Exact Euclidean distances between every row of x and every row of y.</summary>
    internal static Tensor<T> PairwiseDistances<T>(Tensor<T> x, Tensor<T> y)
        => Engine.TensorSqrt(PairwiseSquaredDistances(x, y));

    /// <summary>Exact Euclidean distances between every pair of rows of a matrix.</summary>
    internal static Tensor<T> PairwiseDistances<T>(Matrix<T> x)
    {
        var t = ToTensor(x);
        return PairwiseDistances(t, t);
    }

    /// <summary>Exact squared Euclidean distances from one point to every row of data.</summary>
    internal static Tensor<T> SquaredDistancesToPoint<T>(Tensor<T> data, Tensor<T> point)
    {
        var engine = Engine;
        return engine.ReduceSum(engine.TensorSquare(SubtractRow(data, point)), new[] { 1 }, false);
    }

    // The [rows * m] flattened squared distances of every (block row, y row) pair.
    private static Tensor<T> RowPairSquaredDistances<T>(Tensor<T> block, Tensor<T> y, int rows)
    {
        var engine = Engine;
        int m = y.Shape[0];
        var a = engine.TensorRepeatInterleave(block, m, 0);
        var b = engine.TensorTile(y, new[] { rows, 1 });
        return engine.ReduceSum(engine.TensorSquare(engine.TensorSubtract(a, b)), new[] { 1 }, false);
    }

    /// <summary>Per-column mean and population (divide by n) standard deviation of a matrix.</summary>
    internal static (Vector<T> Means, Vector<T> Stds) ColumnMeanStd<T>(Matrix<T> x, int correction = 0)
    {
        int rows = x.Rows;
        int cols = x.Columns;
        if (rows > correction && cols > 0 && IsDirectCpu<T>())
        {
            if (typeof(T) == typeof(double))
            {
                var (m, s) = ColumnMeanStdDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan())), rows, cols, correction);
                return (Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref m)), Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref s)));
            }
            if (typeof(T) == typeof(float))
            {
                var (m, s) = ColumnMeanStdFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan())), rows, cols, correction);
                return (Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref m)), Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref s)));
            }
        }

        var engine = Engine;
        var data = ToTensor(x);
        var (std, mean) = engine.TensorStdMean(data, new[] { 0 }, correction, false);

        // A constant column has exactly its value as the mean and a zero deviation. Summing and dividing can round
        // the mean away from the value and leave a deviation around 1e-17, which would turn rounding into scores.
        var highest = engine.ReduceMax(data, new[] { 0 }, false);
        var lowest = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(data), new[] { 0 }, false));
        var constant = engine.TensorEquals(highest, lowest);
        mean = engine.TensorWhere(constant, highest, mean);
        std = engine.TensorWhere(constant, Tensor<T>.CreateZeros(new[] { x.Columns }), std);
        return (mean.ToVector(), std.ToVector());
    }

    private static (double[] Means, double[] Stds) ColumnMeanStdDouble(ref double srcBase, int rows, int cols, int correction)
    {
        var means = new double[cols];
        var stds = new double[cols];
        var mins = ArrayPool<double>.Shared.Rent(cols);
        var maxs = ArrayPool<double>.Shared.Rent(cols);
        try
        {
            for (int c = 0; c < cols; c++)
            {
                double v = Unsafe.Add(ref srcBase, c);
                means[c] = v;
                mins[c] = v;
                maxs[c] = v;
            }

            int simdWidth = System.Numerics.Vector<double>.Count;
            int simdEnd = cols - (cols % simdWidth);
            ref double meanRef = ref means[0];
            ref double minRef = ref mins[0];
            ref double maxRef = ref maxs[0];

            for (int r = 1; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vm = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref meanRef, c)));
                    var vlo = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref minRef, c)));
                    var vhi = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref maxRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref meanRef, c)), vm + v);
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref minRef, c)), Simd.Min(vlo, v));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref maxRef, c)), Simd.Max(vhi, v));
                }
                for (; c < cols; c++)
                {
                    double v = Unsafe.Add(ref srcBase, rowOff + c);
                    means[c] += v;
                    if (v < mins[c]) mins[c] = v;
                    if (v > maxs[c]) maxs[c] = v;
                }
            }

            double invRows = 1.0 / rows;
            for (int c = 0; c < cols; c++)
            {
                double m = means[c] * invRows;
                means[c] = (!double.IsNaN(m) && mins[c] == maxs[c]) ? maxs[c] : m;
            }

            ref double stdRef = ref stds[0];
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vm = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref meanRef, c)));
                    var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref stdRef, c)));
                    var diff = v - vm;
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref stdRef, c)), vs + diff * diff);
                }
                for (; c < cols; c++)
                {
                    double d = Unsafe.Add(ref srcBase, rowOff + c) - means[c];
                    stds[c] += d * d;
                }
            }

            double invDenom = 1.0 / (rows - correction);
            for (int c = 0; c < cols; c++)
            {
                stds[c] = (!double.IsNaN(means[c]) && mins[c] == maxs[c]) ? 0.0 : Math.Sqrt(stds[c] * invDenom);
            }

            return (means, stds);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(mins);
            ArrayPool<double>.Shared.Return(maxs);
        }
    }

    private static (float[] Means, float[] Stds) ColumnMeanStdFloat(ref float srcBase, int rows, int cols, int correction)
    {
        var means = new float[cols];
        var stds = new float[cols];
        var mins = ArrayPool<float>.Shared.Rent(cols);
        var maxs = ArrayPool<float>.Shared.Rent(cols);
        try
        {
            for (int c = 0; c < cols; c++)
            {
                float v = Unsafe.Add(ref srcBase, c);
                means[c] = v;
                mins[c] = v;
                maxs[c] = v;
            }

            int simdWidth = System.Numerics.Vector<float>.Count;
            int simdEnd = cols - (cols % simdWidth);
            ref float meanRef = ref means[0];
            ref float minRef = ref mins[0];
            ref float maxRef = ref maxs[0];

            for (int r = 1; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vm = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref meanRef, c)));
                    var vlo = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref minRef, c)));
                    var vhi = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref maxRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref meanRef, c)), vm + v);
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref minRef, c)), Simd.Min(vlo, v));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref maxRef, c)), Simd.Max(vhi, v));
                }
                for (; c < cols; c++)
                {
                    float v = Unsafe.Add(ref srcBase, rowOff + c);
                    means[c] += v;
                    if (v < mins[c]) mins[c] = v;
                    if (v > maxs[c]) maxs[c] = v;
                }
            }

            float invRows = 1.0f / rows;
            for (int c = 0; c < cols; c++)
            {
                float m = means[c] * invRows;
                means[c] = (!float.IsNaN(m) && mins[c] == maxs[c]) ? maxs[c] : m;
            }

            ref float stdRef = ref stds[0];
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vm = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref meanRef, c)));
                    var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref stdRef, c)));
                    var diff = v - vm;
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref stdRef, c)), vs + diff * diff);
                }
                for (; c < cols; c++)
                {
                    float d = Unsafe.Add(ref srcBase, rowOff + c) - means[c];
                    stds[c] += d * d;
                }
            }

            float invDenom = 1.0f / (rows - correction);
            for (int c = 0; c < cols; c++)
            {
                stds[c] = (!float.IsNaN(means[c]) && mins[c] == maxs[c]) ? 0.0f : (float)Math.Sqrt(stds[c] * invDenom);
            }

            return (means, stds);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(mins);
            ArrayPool<float>.Shared.Return(maxs);
        }
    }

    /// <summary>
    /// The quantile t with P(T &lt;= t) = <paramref name="p"/> (p &gt;= 0.5) of Student's t distribution with
    /// <paramref name="degreesOfFreedom"/> degrees of freedom, by bisection on the exact CDF (regularized
    /// incomplete beta). Used for test critical values computed from the configured significance level.
    /// </summary>
    internal static double StudentTQuantile(double p, int degreesOfFreedom)
    {
        var distribution = new AiDotNet.Distributions.StudentTDistribution<double>(degreesOfFreedom);
        double lo = 0;
        double hi = 1;
        while (distribution.Cdf(hi) < p && hi < QuantileBracketLimit)
        {
            lo = hi;
            hi *= 2;
        }

        for (int i = 0; i < QuantileMaxIterations && hi - lo > QuantileRelativeTolerance * hi; i++)
        {
            double mid = 0.5 * (lo + hi);
            if (distribution.Cdf(mid) < p)
            {
                lo = mid;
            }
            else
            {
                hi = mid;
            }
        }

        return 0.5 * (lo + hi);
    }

    /// <summary>The chi-square quantile: a gamma distribution with shape df / 2 and rate 1 / 2.</summary>
    internal static double ChiSquareQuantile(int degreesOfFreedom, double p)
    {
        // Bisection on the exact CDF. The mean is df and the variance 2 df, so doubling from there brackets it.
        var distribution = new AiDotNet.Distributions.GammaDistribution<double>(degreesOfFreedom / 2.0, 0.5);
        double lo = 0;
        double hi = degreesOfFreedom + 1.0;
        while (distribution.Cdf(hi) < p && hi < QuantileBracketLimit)
        {
            lo = hi;
            hi *= 2;
        }

        for (int i = 0; i < QuantileMaxIterations && hi - lo > QuantileRelativeTolerance * hi; i++)
        {
            double mid = 0.5 * (lo + hi);
            if (distribution.Cdf(mid) < p) lo = mid;
            else hi = mid;
        }

        return 0.5 * (lo + hi);
    }

    /// <summary>
    /// Per row, the largest |x_ij - mean_j| / std_j over the columns. In a column whose std is zero a row on the
    /// mean contributes 0 and any other row the largest finite value, as PyOD's MAD does with
    /// <c>nan_to_num</c>. A NaN ratio never wins the comparison. <paramref name="skipsConstant"/> gives every row 0 in such a
    /// column, as the releases up to 0.237.1 did.
    /// </summary>
    internal static Vector<T> MaxStandardizedDeviation<T>(Matrix<T> x, Vector<T> means, Vector<T> stds, bool skipsConstant = false)
        => MaxScaledDeviation(x, means, stds, false, MathHelper.GetNumericOperations<T>().One, skipsConstant);

    /// <summary>
    /// As <see cref="MaxStandardizedDeviation{T}(Matrix{T}, Vector{T}, Vector{T}, bool)"/> with the deviation
    /// multiplied by <paramref name="factor"/> first (when <paramref name="scaled"/>):
    /// |factor * (x_ij - center_j)| / scale_j.
    /// </summary>
    internal static Vector<T> MaxScaledDeviation<T>(Matrix<T> x, Vector<T> means, Vector<T> stds, bool scaled, T factor,
        bool skipsConstant = false)
    {
        int rows = x.Rows;
        int cols = x.Columns;
        if (rows > 0 && cols > 0 && IsDirectCpu<T>())
        {
            if (typeof(T) == typeof(double))
            {
                double f = Unsafe.As<T, double>(ref factor);
                var res = MaxScaledDeviationDouble(
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan())),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(means.AsSpan())),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stds.AsSpan())),
                    rows, cols, scaled, f, skipsConstant);
                return Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref res));
            }
            if (typeof(T) == typeof(float))
            {
                float f = Unsafe.As<T, float>(ref factor);
                var res = MaxScaledDeviationFloat(
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan())),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(means.AsSpan())),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stds.AsSpan())),
                    rows, cols, scaled, f, skipsConstant);
                return Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref res));
            }
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var stdTensor = stds.AsTensor();
        var deviation = SubtractRow(ToTensor(x), means.AsTensor());
        if (scaled)
        {
            deviation = engine.TensorMultiplyScalar(deviation, factor);
        }

        // Zero-std columns are divided by 1 instead of 0 (no division by zero for types such as decimal) and then
        // zeroed; NaN entries (NaN inputs) become 0.
        var nonZeroStd = engine.TensorNotEquals(stdTensor, numOps.Zero);
        var safeStd = engine.TensorAdd(stdTensor, engine.TensorEquals(stdTensor, numOps.Zero));
        var magnitude = engine.TensorAbs(deviation);
        var ratio = MultiplyRow(DivideRow(magnitude, safeStd), nonZeroStd);
        // A column that never varied in training has no scale: a row on the constant scores 0, and a row off it is
        // infinitely many deviations away, reported as the largest finite value so that scores stay comparable.
        if (!skipsConstant)
        {
            var offConstant = MultiplyRow(engine.TensorGreaterThan(magnitude, numOps.Zero),
                engine.TensorEquals(stdTensor, numOps.Zero));
            ratio = engine.TensorAdd(ratio, engine.TensorMultiplyScalar(offConstant, numOps.MaxValue));
        }

        ratio = engine.TensorMaskedFill(ratio, engine.TensorIsNan(ratio), numOps.Zero);
        return engine.ReduceMax(ratio, new[] { 1 }, false).ToVector();
    }

    private static double[] MaxScaledDeviationDouble(
        ref double srcBase, ref double meanRef, ref double stdRef,
        int rows, int cols, bool scaled, double factor, bool skipsConstant)
    {
        bool hasZeroOrNaNStd = false;
        for (int c = 0; c < cols; c++)
        {
            double s = Unsafe.Add(ref stdRef, c);
            if (s == 0.0 || double.IsNaN(s))
            {
                hasZeroOrNaNStd = true;
                break;
            }
        }

        var result = new double[rows];

        if (!hasZeroOrNaNStd)
        {
            int simdWidth = System.Numerics.Vector<double>.Count;
            int simdEnd = cols - (cols % simdWidth);
            var vFactor = new System.Numerics.Vector<double>(factor);
            var vZero = System.Numerics.Vector<double>.Zero;

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                var vMax = vZero;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vm = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref meanRef, c)));
                    var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref stdRef, c)));
                    var diff = vx - vm;
                    if (scaled) diff *= vFactor;
                    var ratio = Simd.Abs(diff) / vs;
                    ratio = Simd.ConditionalSelect(Simd.Equals(ratio, ratio), ratio, vZero);
                    vMax = Simd.Max(vMax, ratio);
                }

                double rowMax = 0.0;
                for (int lane = 0; lane < simdWidth; lane++)
                {
                    double v = vMax[lane];
                    if (v > rowMax) rowMax = v;
                }
                for (; c < cols; c++)
                {
                    double diff = Unsafe.Add(ref srcBase, rowOff + c) - Unsafe.Add(ref meanRef, c);
                    if (scaled) diff *= factor;
                    double ratio = Math.Abs(diff) / Unsafe.Add(ref stdRef, c);
                    if (!double.IsNaN(ratio) && ratio > rowMax) rowMax = ratio;
                }
                result[r] = rowMax;
            }
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                double rowMax = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    double diff = Unsafe.Add(ref srcBase, rowOff + c) - Unsafe.Add(ref meanRef, c);
                    if (scaled) diff *= factor;
                    double mag = Math.Abs(diff);
                    double s = Unsafe.Add(ref stdRef, c);
                    double ratio;
                    if (s == 0.0)
                    {
                        ratio = (!skipsConstant && mag > 0.0) ? double.MaxValue : 0.0;
                    }
                    else
                    {
                        ratio = mag / s;
                        if (double.IsNaN(ratio)) ratio = 0.0;
                    }
                    if (ratio > rowMax) rowMax = ratio;
                }
                result[r] = rowMax;
            }
        }

        return result;
    }

    private static float[] MaxScaledDeviationFloat(
        ref float srcBase, ref float meanRef, ref float stdRef,
        int rows, int cols, bool scaled, float factor, bool skipsConstant)
    {
        bool hasZeroOrNaNStd = false;
        for (int c = 0; c < cols; c++)
        {
            float s = Unsafe.Add(ref stdRef, c);
            if (s == 0.0f || float.IsNaN(s))
            {
                hasZeroOrNaNStd = true;
                break;
            }
        }

        var result = new float[rows];

        if (!hasZeroOrNaNStd)
        {
            int simdWidth = System.Numerics.Vector<float>.Count;
            int simdEnd = cols - (cols % simdWidth);
            var vFactor = new System.Numerics.Vector<float>(factor);
            var vZero = System.Numerics.Vector<float>.Zero;

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                var vMax = vZero;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vm = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref meanRef, c)));
                    var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref stdRef, c)));
                    var diff = vx - vm;
                    if (scaled) diff *= vFactor;
                    var ratio = Simd.Abs(diff) / vs;
                    ratio = Simd.ConditionalSelect(Simd.Equals(ratio, ratio), ratio, vZero);
                    vMax = Simd.Max(vMax, ratio);
                }

                float rowMax = 0.0f;
                for (int lane = 0; lane < simdWidth; lane++)
                {
                    float v = vMax[lane];
                    if (v > rowMax) rowMax = v;
                }
                for (; c < cols; c++)
                {
                    float diff = Unsafe.Add(ref srcBase, rowOff + c) - Unsafe.Add(ref meanRef, c);
                    if (scaled) diff *= factor;
                    float ratio = Math.Abs(diff) / Unsafe.Add(ref stdRef, c);
                    if (!float.IsNaN(ratio) && ratio > rowMax) rowMax = ratio;
                }
                result[r] = rowMax;
            }
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                float rowMax = 0.0f;
                for (int c = 0; c < cols; c++)
                {
                    float diff = Unsafe.Add(ref srcBase, rowOff + c) - Unsafe.Add(ref meanRef, c);
                    if (scaled) diff *= factor;
                    float mag = Math.Abs(diff);
                    float s = Unsafe.Add(ref stdRef, c);
                    float ratio;
                    if (s == 0.0f)
                    {
                        ratio = (!skipsConstant && mag > 0.0f) ? float.MaxValue : 0.0f;
                    }
                    else
                    {
                        ratio = mag / s;
                        if (float.IsNaN(ratio)) ratio = 0.0f;
                    }
                    if (ratio > rowMax) rowMax = ratio;
                }
                result[r] = rowMax;
            }
        }

        return result;
    }

    /// <summary>A 1-D pattern repeated end to end and cut to length n (element i is pattern[i % period]).</summary>
    internal static Tensor<T> TileToLength<T>(Tensor<T> pattern, int n)
    {
        var engine = Engine;
        int period = pattern.Length;
        int repeats = (n + period - 1) / period;
        var tiled = repeats > 1 ? engine.TensorTile(pattern, new[] { repeats }) : pattern;
        return tiled.Length == n ? tiled : engine.TensorSlice(tiled, new[] { 0 }, new[] { n });
    }

    /// <summary>
    /// Per-phase means of a 1-D series: element s is the mean of series[i] over the i with i % period == s
    /// (0 for a phase with no samples).
    /// </summary>
    internal static Tensor<T> PhaseMeans<T>(Tensor<T> series, int period)
    {
        var engine = Engine;
        int n = series.Length;
        int rows = (n + period - 1) / period;
        int padding = rows * period - n;
        var values = series;
        var mask = Tensor<T>.CreateOnes(new[] { n });
        if (padding > 0)
        {
            values = engine.TensorConcatenate(new[] { series, Tensor<T>.CreateZeros(new[] { padding }) }, 0);
            mask = engine.TensorConcatenate(new[] { mask, Tensor<T>.CreateZeros(new[] { padding }) }, 0);
        }

        var sums = engine.ReduceSum(engine.Reshape(values, new[] { rows, period }), new[] { 0 }, false);
        var counts = engine.ReduceSum(engine.Reshape(mask, new[] { rows, period }), new[] { 0 }, false);
        var numOps = MathHelper.GetNumericOperations<T>();
        return engine.TensorDivide(sums, engine.TensorMax(counts, numOps.One));
    }

    /// <summary>
    /// The values of a contiguous tensor as doubles, refusing NaN and infinity: a distance to such a row is not
    /// defined, and scikit-learn and PyOD refuse them too.
    /// </summary>
    internal static double[] ToFiniteDoubles<T>(Tensor<T> values, string parameterName)
    {
        var result = ToDoubles(values);
        foreach (double value in result)
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                throw new ArgumentException(
                    "The data contains NaN or infinity. Impute or remove those values first.", parameterName);
            }
        }

        return result;
    }

    /// <summary>A copy of the values of a contiguous tensor as doubles, in row-major order.</summary>
    internal static double[] ToDoubles<T>(Tensor<T> values) => values.Contiguous().Cast<double>().ToArray();

    /// <summary>
    /// A tensor of the numeric type from doubles. Values beyond its range, infinity included, become its largest or
    /// smallest finite value, so that thresholds interpolated between scores stay finite.
    /// </summary>
    internal static Tensor<T> FromDoubles<T>(double[] values, params int[] shape)
    {
        var bounded = new T[values.Length];
        for (int i = 0; i < bounded.Length; i++) bounded[i] = SaturatingFromDouble<T>(values[i]);
        return Tensor<T>.FromVector(Vector<T>.Wrap(bounded), shape);
    }

    /// <summary>Return typed bounds directly. For example, decimal.MaxValue rounds up to 2^96 as a double.</summary>
    internal static T SaturatingFromDouble<T>(double value)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        if (value >= ops.ToDouble(ops.MaxValue)) return ops.MaxValue;
        if (value <= ops.ToDouble(ops.MinValue)) return ops.MinValue;
        return ops.FromDouble(value);
    }

    /// <summary>
    /// The k nearest reference rows of every query row under a metric. The Mahalanobis metric uses the sample
    /// covariance of the reference rows.
    /// </summary>
    internal static Tensor<T> NearestNeighbors<T>(Matrix<T> query, Matrix<T> reference, int k, bool excludeSelf,
        DistanceMetricType metric, out Tensor<int> indices)
    {
        var referenceRows = ToTensor(reference);
        var queryRows = excludeSelf ? referenceRows : ToTensor(query);
        if (metric == DistanceMetricType.Euclidean)
        {
            return NearestNeighbors(queryRows, referenceRows, k, excludeSelf, out indices);
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        if (metric == DistanceMetricType.Mahalanobis)
        {
            // (x - y)' P (x - y) with P = L L' is the squared Euclidean distance between x'L and y'L
            _ = ToFiniteDoubles(referenceRows, nameof(reference));
            var centered = SubtractRow(referenceRows, engine.ReduceMean(referenceRows, new[] { 0 }, false));
            var precision = InvertCovariance(
                Covariance(centered, numOps.FromDouble(Math.Max(1, reference.Rows - 1))), "The Mahalanobis distance");
            var (factor, _) = LinalgDispatch<T>.CholeskyEx(precision);
            var whitened = engine.TensorMatMul(referenceRows, factor);
            return NearestNeighbors(excludeSelf ? whitened : engine.TensorMatMul(queryRows, factor), whitened, k,
                excludeSelf, out indices);
        }

        int m = queryRows.Shape[0];
        var distances = NeighborSearch.Find(ToFiniteDoubles(queryRows, nameof(query)), m,
            ToFiniteDoubles(referenceRows, nameof(reference)), reference.Rows, reference.Columns, k, excludeSelf,
            out var rows, metric);
        indices = new Tensor<int>(rows, new[] { m, k });
        return FromDoubles<T>(distances, m, k);
    }

    /// <summary>One score per row from its k neighbour distances in ascending order ([m, k]).</summary>
    internal static Vector<T> NeighborScores<T>(Tensor<T> ascending, KNNScoreMethod method)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int k = ascending.Shape[1];
        switch (method)
        {
            case KNNScoreMethod.Mean:
                return engine.TensorDivideScalar(
                    engine.ReduceSum(ascending, new[] { 1 }, false), numOps.FromDouble(k)).ToVector();
            case KNNScoreMethod.Median:
                var upper = engine.TensorSliceAxis(ascending, 1, k / 2);
                if (k % 2 == 1) return upper.ToVector();
                var half = numOps.FromDouble(0.5);
                return engine.TensorAdd(engine.TensorMultiplyScalar(engine.TensorSliceAxis(ascending, 1, k / 2 - 1), half),
                    engine.TensorMultiplyScalar(upper, half)).ToVector();
            default:
                return engine.TensorSliceAxis(ascending, 1, k - 1).ToVector();
        }
    }

    /// <summary>The columns of a matrix as separate 1-D tensors.</summary>
    internal static Tensor<T>[] Columns<T>(Matrix<T> x)
    {
        var data = ToTensor(x);
        var columns = new Tensor<T>[x.Columns];
        for (int j = 0; j < columns.Length; j++)
        {
            columns[j] = Engine.TensorSliceAxis(data, 1, j);
        }

        return columns;
    }

    /// <summary>0, 1, ..., n - 1 as an int tensor.</summary>
    internal static Tensor<int> Range(int n) => Engine.TensorArange<int>(0, n, 1);

    /// <summary>The entries of an int tensor where a 0/1 mask equals <paramref name="flag"/> (1 or 0), in order.</summary>
    internal static Tensor<int> SelectWhere<T>(Tensor<int> items, Tensor<T> mask01, T flag)
        => Engine.TensorMaskedSelect(items, Engine.TensorEqScalar(mask01, flag));

    /// <summary>
    /// Assembles per-row values delivered in pieces: the row ids of all pieces together are a permutation
    /// of 0..n-1, and the result holds, at each row id, the value delivered for it.
    /// </summary>
    internal static Tensor<T> AssembleByRow<T>(List<Tensor<int>> rowPieces, List<Tensor<T>> valuePieces)
    {
        var engine = Engine;
        var rows = rowPieces.Count == 1 ? rowPieces[0] : engine.TensorConcatenate(rowPieces.ToArray(), 0);
        var values = valuePieces.Count == 1 ? valuePieces[0] : engine.TensorConcatenate(valuePieces.ToArray(), 0);
        return engine.TensorGather(values, engine.TensorArgsort(rows, 0, false), 0);
    }

    /// <summary>The projections rows · direction of every row of a [n, d] tensor onto a length-d vector.</summary>
    internal static Tensor<T> Project<T>(Tensor<T> rows, Vector<T> direction)
    {
        var engine = Engine;
        int n = rows.Shape[0];
        var column = Tensor<T>.FromVector(direction, new[] { direction.Length, 1 });
        return engine.Reshape(engine.TensorMatMul(rows, column), new[] { n });
    }

    /// <summary>Inlier/outlier labels: -1 where score &gt; threshold, 1 otherwise (NaN scores are inliers).</summary>
    internal static Vector<T> LabelsFromThreshold<T>(Vector<T> scores, T threshold)
    {
        if (scores.Length == 0)
        {
            return new Vector<T>(0);
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var above = engine.TensorGreaterThan(scores.AsTensor(), threshold);
        return engine.TensorAddScalar(engine.TensorMultiplyScalar(above, numOps.FromDouble(-2)), numOps.One).ToVector();
    }

    /// <summary>
    /// The number of real entries in each window of <see cref="SlidingWindows"/>: for row i of a length-n
    /// series, min(n, i + after + 1) - max(0, i - before).
    /// </summary>
    internal static int[] SlidingWindowLengths(int n, int before, int after)
    {
        var lengths = new int[n];
        for (int i = 0; i < n; i++)
        {
            lengths[i] = Math.Min(n, i + after + 1) - Math.Max(0, i - before);
        }

        return lengths;
    }

    /// <summary>
    /// The median of the real entries of each row of a padded window matrix ([n, w], mask 1 at real
    /// entries); row i has lengths[i] real entries. Even counts average the two middle values.
    /// </summary>
    internal static Tensor<T> MaskedRowMedians<T>(Tensor<T> windows, Tensor<T> mask, int[] lengths)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = windows.Shape[0];

        // Padding sorts after every real value, so the real entries occupy the first lengths[i] slots.
        var padded = engine.TensorMaskedFill(windows, engine.TensorEqScalar(mask, numOps.Zero), numOps.MaxValue);
        var (sorted, _) = engine.TensorSort(padded, 1, false);

        var lower = new int[n];
        var upper = new int[n];
        for (int i = 0; i < n; i++)
        {
            lower[i] = (lengths[i] - 1) / 2;
            upper[i] = lengths[i] / 2;
        }

        var low = engine.TensorTakeAlongDim(sorted, Tensor<int>.FromVector(Vector<int>.Wrap(lower), new[] { n, 1 }), 1);
        var high = engine.TensorTakeAlongDim(sorted, Tensor<int>.FromVector(Vector<int>.Wrap(upper), new[] { n, 1 }), 1);

        // Halve before adding so large values cannot overflow; for an odd count both picks are the middle
        // value and v / 2 + v / 2 == v exactly.
        T half = numOps.FromDouble(0.5);
        var median = engine.TensorAdd(engine.TensorMultiplyScalar(low, half), engine.TensorMultiplyScalar(high, half));
        return engine.Reshape(median, new[] { n });
    }

    /// <summary>
    /// Per-column medians of a [n, d] tensor (n &gt; 0); an even n averages the two middle values.
    /// </summary>
    internal static Tensor<T> ColumnMedians<T>(Tensor<T> data)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = data.Shape[0];
        var (sorted, _) = engine.TensorSort(data, 0, false);
        var low = engine.TensorSliceAxis(sorted, 0, (n - 1) / 2);
        var high = engine.TensorSliceAxis(sorted, 0, n / 2);

        // Halve before adding so large values cannot overflow; for an odd n both picks are the middle value
        // and v / 2 + v / 2 == v exactly.
        T half = numOps.FromDouble(0.5);
        return engine.TensorAdd(engine.TensorMultiplyScalar(low, half), engine.TensorMultiplyScalar(high, half));
    }

    /// <summary>
    /// The given percentile (0-100) of every column of an already column-sorted [n, d] tensor, by linear
    /// interpolation between the order statistics around index p / 100 * (n - 1).
    /// </summary>
    internal static Tensor<T> SortedColumnPercentile<T>(Tensor<T> sortedColumns, double percentile)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = sortedColumns.Shape[0];
        double index = (percentile / 100.0) * (n - 1);
        int lower = (int)Math.Floor(index);
        int upper = (int)Math.Ceiling(index);

        if (lower == upper || upper >= n)
        {
            return engine.TensorSliceAxis(sortedColumns, 0, Math.Min(lower, n - 1));
        }

        T fraction = numOps.FromDouble(index - lower);
        var low = engine.TensorSliceAxis(sortedColumns, 0, lower);
        var high = engine.TensorSliceAxis(sortedColumns, 0, upper);
        return engine.TensorAdd(low, engine.TensorMultiplyScalar(engine.TensorSubtract(high, low), fraction));
    }

    /// <summary>
    /// The quantile q of every column of an already column-sorted [n, d] tensor, as
    /// StatisticsHelper.CalculateQuantile computes it: position = (n - 1) * q,
    /// sorted[i] * (1 - f) + sorted[i + 1] * f with i = floor(position), f = position - i.
    /// </summary>
    internal static Tensor<T> SortedColumnQuantile<T>(Tensor<T> sortedColumns, double quantile)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = sortedColumns.Shape[0];
        T position = numOps.Multiply(numOps.FromDouble(n - 1), numOps.FromDouble(quantile));
        int index = Convert.ToInt32(numOps.Floor(position));
        T fraction = numOps.Subtract(position, numOps.FromDouble(index));

        var low = engine.TensorSliceAxis(sortedColumns, 0, index);
        if (index + 1 >= n)
        {
            return low;
        }

        var high = engine.TensorSliceAxis(sortedColumns, 0, index + 1);
        return engine.TensorAdd(
            engine.TensorMultiplyScalar(low, numOps.Subtract(numOps.One, fraction)),
            engine.TensorMultiplyScalar(high, fraction));
    }

    /// <summary>
    /// Per row, the largest distance outside the per-column band [low_j, high_j], divided by scale_j:
    /// (low_j - x_ij) / scale_j below the band, (x_ij - high_j) / scale_j above it, 0 inside (and for NaN).
    /// A column whose scale is zero gives the largest finite value outside its band, or 0 with
    /// <paramref name="skipConstantFeatures"/>, as detectors did up to 0.237.1.
    /// </summary>
    internal static Vector<T> MaxOutsideBand<T>(Matrix<T> x, Tensor<T> low, Tensor<T> high, Tensor<T> scale, bool skipConstantFeatures = false)
    {
        int rows = x.Rows;
        int cols = x.Columns;
        if (rows > 0 && cols > 0 && low.Length == cols && high.Length == cols && scale.Length == cols
            && IsDirectCpu<T>() && IsDirectTensor(low) && IsDirectTensor(high) && IsDirectTensor(scale))
        {
            if (typeof(T) == typeof(double))
            {
                var res = MaxOutsideBandDouble(
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan())),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(low.AsSpan())),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(high.AsSpan())),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scale.AsSpan())),
                    rows, cols, skipConstantFeatures);
                return Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref res));
            }
            if (typeof(T) == typeof(float))
            {
                var res = MaxOutsideBandFloat(
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan())),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(low.AsSpan())),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(high.AsSpan())),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scale.AsSpan())),
                    rows, cols, skipConstantFeatures);
                return Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref res));
            }
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var data = ToTensor(x);
        var below = engine.TensorSubtract(BroadcastRow(low, rows), data);
        var above = SubtractRow(data, high);
        var outside = engine.TensorMax(engine.TensorMax(below, above), numOps.Zero);
        // A zero-scale column is divided by 1 instead of 0 (no division by zero for types such as decimal). It has no
        // unit to measure a distance in, so a row outside its band gets the largest finite value and a row on it 0.
        // NaN entries (NaN inputs) become 0.
        var safeScale = engine.TensorAdd(scale, engine.TensorEquals(scale, numOps.Zero));
        var score = MultiplyRow(DivideRow(outside, safeScale), engine.TensorNotEquals(scale, numOps.Zero));
        if (!skipConstantFeatures)
        {
            var offScale = MultiplyRow(engine.TensorGreaterThan(outside, numOps.Zero), engine.TensorEquals(scale, numOps.Zero));
            score = engine.TensorAdd(score, engine.TensorMultiplyScalar(offScale, numOps.MaxValue));
        }

        score = engine.TensorMaskedFill(score, engine.TensorIsNan(score), numOps.Zero);
        return engine.ReduceMax(score, new[] { 1 }, false).ToVector();
    }

    private static double[] MaxOutsideBandDouble(
        ref double srcBase, ref double lowRef, ref double highRef, ref double scaleRef,
        int rows, int cols, bool skipConstantFeatures)
    {
        bool hasZeroOrNaNScale = false;
        for (int c = 0; c < cols; c++)
        {
            double s = Unsafe.Add(ref scaleRef, c);
            if (s == 0.0 || double.IsNaN(s))
            {
                hasZeroOrNaNScale = true;
                break;
            }
        }

        var result = new double[rows];

        if (!hasZeroOrNaNScale)
        {
            int simdWidth = System.Numerics.Vector<double>.Count;
            int simdEnd = cols - (cols % simdWidth);
            var vZero = System.Numerics.Vector<double>.Zero;

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                var vMax = vZero;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vlo = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref lowRef, c)));
                    var vhi = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref highRef, c)));
                    var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref scaleRef, c)));
                    var outside = Simd.Max(Simd.Max(vlo - vx, vx - vhi), vZero);
                    var score = outside / vs;
                    score = Simd.ConditionalSelect(Simd.Equals(score, score), score, vZero);
                    vMax = Simd.Max(vMax, score);
                }

                double rowMax = 0.0;
                for (int lane = 0; lane < simdWidth; lane++)
                {
                    double v = vMax[lane];
                    if (v > rowMax) rowMax = v;
                }
                for (; c < cols; c++)
                {
                    double x = Unsafe.Add(ref srcBase, rowOff + c);
                    double below = Unsafe.Add(ref lowRef, c) - x;
                    double above = x - Unsafe.Add(ref highRef, c);
                    double outside = below > above ? below : above;
                    if (outside < 0.0) outside = 0.0;
                    double score = outside / Unsafe.Add(ref scaleRef, c);
                    if (!double.IsNaN(score) && score > rowMax) rowMax = score;
                }
                result[r] = rowMax;
            }
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                double rowMax = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    double x = Unsafe.Add(ref srcBase, rowOff + c);
                    double below = Unsafe.Add(ref lowRef, c) - x;
                    double above = x - Unsafe.Add(ref highRef, c);
                    double outside = below > above ? below : above;
                    if (outside < 0.0) outside = 0.0;
                    double s = Unsafe.Add(ref scaleRef, c);
                    double score;
                    if (s == 0.0)
                    {
                        score = (!skipConstantFeatures && outside > 0.0) ? double.MaxValue : 0.0;
                    }
                    else
                    {
                        score = outside / s;
                        if (double.IsNaN(score)) score = 0.0;
                    }
                    if (score > rowMax) rowMax = score;
                }
                result[r] = rowMax;
            }
        }

        return result;
    }

    private static float[] MaxOutsideBandFloat(
        ref float srcBase, ref float lowRef, ref float highRef, ref float scaleRef,
        int rows, int cols, bool skipConstantFeatures)
    {
        bool hasZeroOrNaNScale = false;
        for (int c = 0; c < cols; c++)
        {
            float s = Unsafe.Add(ref scaleRef, c);
            if (s == 0.0f || float.IsNaN(s))
            {
                hasZeroOrNaNScale = true;
                break;
            }
        }

        var result = new float[rows];

        if (!hasZeroOrNaNScale)
        {
            int simdWidth = System.Numerics.Vector<float>.Count;
            int simdEnd = cols - (cols % simdWidth);
            var vZero = System.Numerics.Vector<float>.Zero;

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                var vMax = vZero;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vlo = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref lowRef, c)));
                    var vhi = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref highRef, c)));
                    var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref scaleRef, c)));
                    var outside = Simd.Max(Simd.Max(vlo - vx, vx - vhi), vZero);
                    var score = outside / vs;
                    score = Simd.ConditionalSelect(Simd.Equals(score, score), score, vZero);
                    vMax = Simd.Max(vMax, score);
                }

                float rowMax = 0.0f;
                for (int lane = 0; lane < simdWidth; lane++)
                {
                    float v = vMax[lane];
                    if (v > rowMax) rowMax = v;
                }
                for (; c < cols; c++)
                {
                    float x = Unsafe.Add(ref srcBase, rowOff + c);
                    float below = Unsafe.Add(ref lowRef, c) - x;
                    float above = x - Unsafe.Add(ref highRef, c);
                    float outside = below > above ? below : above;
                    if (outside < 0.0f) outside = 0.0f;
                    float score = outside / Unsafe.Add(ref scaleRef, c);
                    if (!float.IsNaN(score) && score > rowMax) rowMax = score;
                }
                result[r] = rowMax;
            }
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                float rowMax = 0.0f;
                for (int c = 0; c < cols; c++)
                {
                    float x = Unsafe.Add(ref srcBase, rowOff + c);
                    float below = Unsafe.Add(ref lowRef, c) - x;
                    float above = x - Unsafe.Add(ref highRef, c);
                    float outside = below > above ? below : above;
                    if (outside < 0.0f) outside = 0.0f;
                    float s = Unsafe.Add(ref scaleRef, c);
                    float score;
                    if (s == 0.0f)
                    {
                        score = (!skipConstantFeatures && outside > 0.0f) ? float.MaxValue : 0.0f;
                    }
                    else
                    {
                        score = outside / s;
                        if (float.IsNaN(score)) score = 0.0f;
                    }
                    if (score > rowMax) rowMax = score;
                }
                result[r] = rowMax;
            }
        }

        return result;
    }

    /// <summary>Per-column median absolute deviation from the given per-column centers.</summary>
    internal static Tensor<T> ColumnMads<T>(Tensor<T> data, Tensor<T> centers)
        => ColumnMedians(Engine.TensorAbs(SubtractRow(data, centers)));

    /// <summary>The scatter matrix centered^T centered of already centered rows, divided by divisor.</summary>
    internal static Tensor<T> Covariance<T>(Tensor<T> centered, T divisor)
    {
        var engine = Engine;
        return engine.TensorDivideScalar(engine.TensorMatMul(engine.TensorTranspose(centered), centered), divisor);
    }

    /// <summary>
    /// Squared Mahalanobis distance of every already centered row: d_i' * inverse * d_i.
    /// </summary>
    internal static Tensor<T> MahalanobisSquared<T>(Tensor<T> centered, Tensor<T> inverse)
    {
        var engine = Engine;
        var projected = engine.TensorMatMul(centered, engine.TensorTranspose(inverse));
        return engine.ReduceSum(engine.TensorMultiply(centered, projected), new[] { 1 }, false);
    }

    /// <summary>
    /// Direct CPU SIMD Mahalanobis distance sqrt(max(0, (x - loc)' * prec * (x - loc))) for each row of X.
    /// Returns null if the direct CPU fast path is not applicable.
    /// </summary>
    internal static Vector<T>? TryMahalanobisDistances<T>(Matrix<T> x, Vector<T> location, Matrix<T> precision)
    {
        int rows = x.Rows;
        int cols = x.Columns;
        if (rows == 0 || cols == 0 || !IsDirectCpu<T>())
        {
            return null;
        }

        if (typeof(T) == typeof(double))
        {
            var res = MahalanobisDistancesDouble(
                ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan())),
                ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(location.AsSpan())),
                ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(precision.AsSpan())),
                rows, cols);
            return Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref res));
        }

        if (typeof(T) == typeof(float))
        {
            var res = MahalanobisDistancesFloat(
                ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan())),
                ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(location.AsSpan())),
                ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(precision.AsSpan())),
                rows, cols);
            return Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref res));
        }

        return null;
    }

    private static double[] MahalanobisDistancesDouble(
        ref double srcBase, ref double locRef, ref double precBase, int rows, int cols)
    {
        var result = new double[rows];
        var diffArr = ArrayPool<double>.Shared.Rent(cols);
        try
        {
            int simdWidth = System.Numerics.Vector<double>.Count;
            int simdEnd = cols - (cols % simdWidth);
            ref double diffRef = ref diffArr[0];

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vl = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref locRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref diffRef, c)), vx - vl);
                }
                for (; c < cols; c++)
                {
                    diffArr[c] = Unsafe.Add(ref srcBase, rowOff + c) - Unsafe.Add(ref locRef, c);
                }

                double sum = 0.0;
                for (int a = 0; a < cols; a++)
                {
                    int pOff = a * cols;
                    var vAcc = System.Numerics.Vector<double>.Zero;
                    int b = 0;
                    for (; b < simdEnd; b += simdWidth)
                    {
                        var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref precBase, pOff + b)));
                        var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref diffRef, b)));
                        vAcc += vp * vd;
                    }
                    double dot = 0.0;
                    for (int lane = 0; lane < simdWidth; lane++) dot += vAcc[lane];
                    for (; b < cols; b++) dot += Unsafe.Add(ref precBase, pOff + b) * diffArr[b];
                    sum += diffArr[a] * dot;
                }

                result[r] = sum > 0.0 ? Math.Sqrt(sum) : 0.0;
            }
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(diffArr);
        }
    }

    private static float[] MahalanobisDistancesFloat(
        ref float srcBase, ref float locRef, ref float precBase, int rows, int cols)
    {
        var result = new float[rows];
        var diffArr = ArrayPool<float>.Shared.Rent(cols);
        try
        {
            int simdWidth = System.Numerics.Vector<float>.Count;
            int simdEnd = cols - (cols % simdWidth);
            ref float diffRef = ref diffArr[0];

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += simdWidth)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcBase, rowOff + c)));
                    var vl = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref locRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref diffRef, c)), vx - vl);
                }
                for (; c < cols; c++)
                {
                    diffArr[c] = Unsafe.Add(ref srcBase, rowOff + c) - Unsafe.Add(ref locRef, c);
                }

                float sum = 0.0f;
                for (int a = 0; a < cols; a++)
                {
                    int pOff = a * cols;
                    var vAcc = System.Numerics.Vector<float>.Zero;
                    int b = 0;
                    for (; b < simdEnd; b += simdWidth)
                    {
                        var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref precBase, pOff + b)));
                        var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref diffRef, b)));
                        vAcc += vp * vd;
                    }
                    float dot = 0.0f;
                    for (int lane = 0; lane < simdWidth; lane++) dot += vAcc[lane];
                    for (; b < cols; b++) dot += Unsafe.Add(ref precBase, pOff + b) * diffArr[b];
                    sum += diffArr[a] * dot;
                }

                result[r] = sum > 0.0f ? (float)Math.Sqrt(sum) : 0.0f;
            }
            return result;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(diffArr);
        }
    }

    /// <summary>The p x p identity matrix times a scalar.</summary>
    internal static Tensor<T> ScaledIdentity<T>(int p, T scale)
        => Engine.TensorMultiplyScalar(Engine.TensorEye<T>(p), scale);

    /// <summary>
    /// The exact inverse (precision matrix) of a covariance matrix, with no ridge added: scikit-learn's
    /// EmpiricalCovariance, MinCovDet and EllipticEnvelope add none either.
    /// </summary>
    /// <param name="covariance">A symmetric p x p covariance matrix.</param>
    /// <param name="estimator">The detector, for the error message.</param>
    /// <exception cref="InvalidOperationException">
    /// The covariance is singular to working precision (its Cholesky factorization fails, or a squared pivot is at
    /// most p * machine epsilon times its largest diagonal entry), which happens when a feature is constant or a
    /// linear combination of others. A fixed ridge would hide that and shift every distance by an amount that
    /// depends on the units of the data, so the caller is told instead.
    /// </exception>
    internal static Tensor<T> InvertCovariance<T>(Tensor<T> covariance, string estimator)
    {
        int p = covariance.Shape[0];
        var factor = PositiveDefiniteFactor(covariance);
        if (factor is null)
        {
            throw new InvalidOperationException(
                $"{estimator}: the {p} x {p} covariance matrix is singular (not positive definite to working precision), " +
                "so the Mahalanobis distance is undefined. A feature is constant or a linear combination of other " +
                "features; remove or combine those features (or reduce them with PCA) before fitting.");
        }

        return LinalgDispatch<T>.CholeskyInverse(factor);
    }

    /// <summary>
    /// The inverse of a covariance matrix, or its Moore-Penrose pseudo-inverse when it is singular, as scikit-learn's
    /// MinCovDet takes it (scipy.linalg.pinvh: eigenvalues up to p * machine epsilon times the largest count as zero).
    /// Directions without variance then add nothing to a Mahalanobis distance. All zero for a zero matrix.
    /// </summary>
    /// <param name="covariance">A symmetric p x p covariance matrix.</param>
    internal static Tensor<T> PseudoInvertCovariance<T>(Tensor<T> covariance)
    {
        var factor = PositiveDefiniteFactor(covariance);
        if (factor is not null)
        {
            return LinalgDispatch<T>.CholeskyInverse(factor);
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int p = covariance.Shape[0];
        var (values, vectors) = SymmetricEigenDescending(covariance);
        T tolerance = numOps.Multiply(engine.TensorMaxValue(engine.TensorAbs(values)), numOps.FromDouble(p * MachineEpsilon<T>()));
        var kept = engine.TensorGreaterThan(values, tolerance);
        var inverse = engine.TensorMultiply(kept, engine.TensorReciprocal(
            engine.TensorWhere(kept, values, Tensor<T>.CreateOnes(new[] { p }))));
        return engine.TensorMatMul(engine.TensorTranspose(vectors), MultiplyColumn(vectors, inverse));
    }

    private static double MachineEpsilon<T>() => typeof(T) == typeof(float) ? 1.1920928955078125e-7 : 2.220446049250313e-16;

    /// <summary>The Cholesky factor, or null when the matrix is not positive definite to working precision.</summary>
    internal static Tensor<T>? PositiveDefiniteFactor<T>(Tensor<T> covariance)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var (factor, info) = LinalgDispatch<T>.CholeskyEx(covariance);
        bool singular = info.ToArray()[0] != 0;
        if (!singular)
        {
            var squaredPivots = engine.TensorSquare(LinalgDispatch<T>.Diagonal(factor));
            T tolerance = numOps.Multiply(engine.TensorMaxValue(LinalgDispatch<T>.Diagonal(covariance)),
                numOps.FromDouble(covariance.Shape[0] * MachineEpsilon<T>()));
            singular = !numOps.GreaterThan(engine.TensorMinValue(squaredPivots), tolerance);
        }

        return singular ? null : factor;
    }

    /// <summary>
    /// The smallest and largest value of a vector, NaN entries ignored; (MaxValue, MinValue) when there is
    /// no non-NaN entry, as a running min/max started from those bounds gives.
    /// </summary>
    internal static (T Min, T Max) MinMaxIgnoringNaN<T>(Vector<T> values)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (values.Length == 0)
        {
            return (numOps.MaxValue, numOps.MinValue);
        }

        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                double mn = double.MaxValue, mx = double.MinValue;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                return (Unsafe.As<double, T>(ref mn), Unsafe.As<double, T>(ref mx));
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                float mn = float.MaxValue, mx = float.MinValue;
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                return (Unsafe.As<float, T>(ref mn), Unsafe.As<float, T>(ref mx));
            }
        }

        var engine = Engine;
        var t = values.AsTensor();
        var nan = engine.TensorIsNan(t);
        return (engine.TensorMinValue(engine.TensorMaskedFill(t, nan, numOps.MaxValue)),
            engine.TensorMaxValue(engine.TensorMaskedFill(t, nan, numOps.MinValue)));
    }

    /// <summary>
    /// The element-wise maximum over a list of equal-length vectors, NaN entries ignored; MinValue where
    /// every entry is NaN or the list is empty.
    /// </summary>
    internal static Vector<T> ElementwiseMaxIgnoringNaN<T>(IReadOnlyList<Vector<T>> vectors, int length)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (vectors.Count == 0)
        {
            return Engine.Fill(length, numOps.MinValue);
        }

        var engine = Engine;
        var stacked = engine.TensorStack(vectors.Select(v => v.AsTensor()).ToArray(), 0);
        var comparable = engine.TensorMaskedFill(stacked, engine.TensorIsNan(stacked), numOps.MinValue);
        return engine.ReduceMax(comparable, new[] { 0 }, false).ToVector();
    }

    /// <summary>
    /// Min-max normalization against a training range, clamped to [0, 1]; every score maps to 0.5 when the
    /// range is not above 1e-10.
    /// </summary>
    internal static Vector<T> NormalizeToTrainingRange<T>(Vector<T> scores, T trainMin, T trainMax)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        T range = numOps.Subtract(trainMax, trainMin);
        if (!numOps.GreaterThan(range, numOps.FromDouble(1e-10)))
        {
            return engine.Fill(scores.Length, numOps.FromDouble(0.5));
        }

        if (scores.Length == 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = scores.Length;
            var result = new Vector<T>(n);
            if (typeof(T) == typeof(double))
            {
                double tMin = Unsafe.As<T, double>(ref trainMin);
                double invRange = 1.0 / Unsafe.As<T, double>(ref range);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = (Unsafe.Add(ref src, i) - tMin) * invRange;
                    Unsafe.Add(ref dst, i) = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
                }
            }
            else
            {
                float tMin = Unsafe.As<T, float>(ref trainMin);
                float invRange = 1.0f / Unsafe.As<T, float>(ref range);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = (Unsafe.Add(ref src, i) - tMin) * invRange;
                    Unsafe.Add(ref dst, i) = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                }
            }
            return result;
        }

        var normalized = engine.TensorDivideScalar(engine.TensorSubtractScalar(scores.AsTensor(), trainMin), range);
        return engine.TensorClamp(normalized, numOps.Zero, numOps.One).ToVector();
    }

    /// <summary>The element-wise mean over a non-empty list of equal-length vectors (summed in list order).</summary>
    internal static Vector<T> ElementwiseMean<T>(IReadOnlyList<Vector<T>> vectors)
    {
        if (IsDirectCpu<T>() && vectors.Count > 0 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int count = vectors.Count;
            int len = vectors[0].Length;
            var result = new Vector<T>(len);
            if (len == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vectors[i].AsSpan()));
                    for (int j = 0; j < len; j++) Unsafe.Add(ref dst, j) += Unsafe.Add(ref src, j);
                }
                double inv = 1.0 / count;
                for (int j = 0; j < len; j++) Unsafe.Add(ref dst, j) *= inv;
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vectors[i].AsSpan()));
                    for (int j = 0; j < len; j++) Unsafe.Add(ref dst, j) += Unsafe.Add(ref src, j);
                }
                float inv = 1.0f / count;
                for (int j = 0; j < len; j++) Unsafe.Add(ref dst, j) *= inv;
            }
            return result;
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var stacked = engine.TensorStack(vectors.Select(v => v.AsTensor()).ToArray(), 0);
        return engine.TensorDivideScalar(engine.ReduceSum(stacked, new[] { 0 }, false), numOps.FromDouble(vectors.Count)).ToVector();
    }

    /// <summary>
    /// The k nearest reference rows of every query row: their Euclidean distances ([m, k], ascending) and,
    /// in <paramref name="indices"/>, their row indices. With <paramref name="excludeSelf"/> (query and
    /// reference are the same rows) each row's own entry is pushed past every real distance first.
    /// </summary>
    internal static Tensor<T> NearestNeighbors<T>(Tensor<T> query, Tensor<T> reference, int k, bool excludeSelf,
        out Tensor<int> indices)
        => NearestNeighbors(query, reference, k, excludeSelf, false, out indices);

    /// <summary>
    /// As <see cref="NearestNeighbors{T}(Tensor{T}, Tensor{T}, int, bool, out Tensor{int})"/>, returning
    /// squared distances when <paramref name="squared"/> is set (the neighbour order is the same).
    /// </summary>
    internal static Tensor<T> NearestNeighbors<T>(Tensor<T> query, Tensor<T> reference, int k, bool excludeSelf,
        bool squared, out Tensor<int> indices)
    {
        // Query rows are processed in bounded blocks and each block is reduced to its k nearest before the
        // next one, so only a [block, n] distance matrix is live, never [m, n]. Row r of the block starting
        // at first is query row first + r, so its self entry is the diagonal j - r = first.
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int m = query.Shape[0];
        int n = reference.Shape[0];
        int d = query.Shape[1];
        if (m == 0)
        {
            indices = Tensor<int>.FromVector(Vector<int>.Wrap(new int[0]), new[] { 0, k });
            return Tensor<T>.CreateZeros(new[] { 0, k });
        }

        if (IsDirectCpu<T>() && IsDirectTensor(query) && IsDirectTensor(reference)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var referenceValues = ToFiniteDoubles(reference, nameof(reference));
            var queryValues = ReferenceEquals(query, reference) ? referenceValues : ToFiniteDoubles(query, nameof(query));
            var nearest = NeighborSearch.Find(queryValues, m, referenceValues, n, d, k, excludeSelf, out var rows);
            for (int i = 0; i < nearest.Length && !squared; i++)
            {
                nearest[i] = Math.Sqrt(nearest[i]);
            }

            indices = new Tensor<int>(rows, new[] { m, k });
            return FromDoubles<T>(nearest, m, k);
        }

        int rowsPerBlock = (int)Math.Max(1, Math.Min(m, PairBlockElements / Math.Max(1L, n)));
        var valueParts = new List<Tensor<T>>();
        var indexParts = new List<Tensor<int>>();
        for (int first = 0; first < m; first += rowsPerBlock)
        {
            int count = Math.Min(rowsPerBlock, m - first);
            var block = engine.TensorSlice(query, new[] { first, 0 }, new[] { count, d });
            var distances = squared ? PairwiseSquaredDistances(block, reference) : PairwiseDistances(block, reference);
            if (excludeSelf)
            {
                var ones = Tensor<T>.CreateOnes(new[] { count, n });
                var self = engine.TensorEqScalar(
                    engine.TensorSubtract(engine.TensorTril(ones, first), engine.TensorTril(ones, first - 1)), numOps.One);
                distances = engine.TensorMaskedFill(distances, self, numOps.MaxValue);
            }

            var (sorted, order) = StableSortRows(distances, descending: false);
            indexParts.Add(engine.TensorSlice(order, new[] { 0, 0 }, new[] { count, k }));
            valueParts.Add(engine.TensorSlice(sorted, new[] { 0, 0 }, new[] { count, k }));
        }

        indices = indexParts.Count == 1 ? indexParts[0] : engine.TensorConcatenate(indexParts.ToArray(), 0);
        return valueParts.Count == 1 ? valueParts[0] : engine.TensorConcatenate(valueParts.ToArray(), 0);
    }

    /// <summary>values[indices[i, j]] for every entry of a [m, k] index tensor, as a [m, k] tensor.</summary>
    internal static Tensor<T> GatherByIndex<T>(Tensor<T> values, Tensor<int> indices)
    {
        var engine = Engine;
        int m = indices.Shape[0];
        int k = indices.Shape[1];
        if (m == 0 || k == 0)
        {
            return Tensor<T>.CreateZeros(new[] { m, k });
        }

        var flat = engine.Reshape(indices, new[] { m * k });
        return engine.Reshape(engine.TensorGather(values, flat, 0), new[] { m, k });
    }

    /// <summary>The rows of a [n, k] int tensor as separate arrays.</summary>
    internal static int[][] ToJagged(Tensor<int> indices)
    {
        int n = indices.Shape[0];
        int k = indices.Shape[1];
        var flat = indices.ToArray();
        var rows = new int[n][];
        for (int i = 0; i < n; i++)
        {
            rows[i] = new int[k];
            Array.Copy(flat, i * k, rows[i], 0, k);
        }

        return rows;
    }

    /// <summary>Equal-length int rows as one [n, k] int tensor.</summary>
    internal static Tensor<int> FromJagged(int[][] rows, int k)
    {
        int n = rows.Length;
        var flat = new int[n * k];
        for (int i = 0; i < n; i++)
        {
            Array.Copy(rows[i], 0, flat, i * k, k);
        }

        return Tensor<int>.FromVector(Vector<int>.Wrap(flat), new[] { n, k });
    }

    /// <summary>The rows of a [n, k] tensor as separate vectors.</summary>
    internal static Vector<T>[] RowVectors<T>(Tensor<T> m)
    {
        int n = m.Shape[0];
        var rows = new Vector<T>[n];
        for (int i = 0; i < n; i++)
        {
            rows[i] = Engine.TensorSliceAxis(m, 0, i).ToVector();
        }

        return rows;
    }

    /// <summary>Equal-length vectors as the rows of one [n, k] tensor.</summary>
    internal static Tensor<T> StackRows<T>(Vector<T>[] rows)
        => Engine.TensorStack(rows.Select(r => r.AsTensor()).ToArray(), 0);

    /// <summary>The positions of the non-zero entries of a 1-D tensor, ascending.</summary>
    internal static int[] NonzeroIndices<T>(Tensor<T> values)
    {
        if (values.Length == 0)
        {
            return Array.Empty<int>();
        }

        return Engine.TensorNonzero(values).ToArray();
    }

    /// <summary>The rows of m at the given indices, in order.</summary>
    internal static Tensor<T> SelectRows<T>(Tensor<T> m, int[] rows)
    {
        if (rows.Length == 0)
        {
            return Tensor<T>.CreateZeros(new[] { 0, m.Shape[1] });
        }

        return Engine.TensorIndexSelect(m, Vector<int>.Wrap(rows).AsTensor(), 0);
    }

    /// <summary>The columns of m at the given indices, in order.</summary>
    internal static Tensor<T> SelectColumns<T>(Tensor<T> m, int[] columns)
    {
        if (columns.Length == 0)
        {
            return Tensor<T>.CreateZeros(new[] { m.Shape[0], 0 });
        }

        return Engine.TensorIndexSelect(m, Vector<int>.Wrap(columns).AsTensor(), 1);
    }

    /// <summary>The elements of v at the given indices, in order.</summary>
    internal static Vector<T> SelectElements<T>(Vector<T> v, int[] indices)
    {
        if (indices.Length == 0)
        {
            return new Vector<T>(0);
        }

        return Engine.TensorGather(v.AsTensor(), Vector<int>.Wrap(indices).AsTensor(), 0).ToVector();
    }

    // The largest matrix left to the library's Jacobi solver, whose time grows much faster with the size
    private const int JacobiMaxSize = 32;

    /// <summary>
    /// Symmetric eigendecomposition with the eigenvalues in descending order ([d]) and the matching
    /// eigenvectors as the rows of a [d, d] tensor.
    /// </summary>
    internal static (Tensor<T> Values, Tensor<T> Vectors) SymmetricEigenDescending<T>(Tensor<T> symmetric)
    {
        int n = symmetric.Shape[0];
        if (n > JacobiMaxSize)
        {
            var solver = new SymmetricEigenSolver(ToDoubles(symmetric), n);
            return (FromDoubles<T>(solver.Values, n), WithLargestComponentPositive(FromDoubles<T>(solver.Vectors(n), n, n)));
        }

        var engine = Engine;
        var (values, vectors) = AiDotNet.Helpers.LinalgDispatch<T>.Eigh(symmetric);
        var order = StableOrder(values, descending: true);
        var rows = engine.TensorTranspose(engine.TensorIndexSelect(vectors, order, 1));
        return (engine.TensorGather(values, order, 0), WithLargestComponentPositive(rows));
    }

    /// <summary>
    /// Fixes the sign of every row of a [r, d] tensor of eigenvectors / singular vectors so that its
    /// largest-magnitude entry (the first one among equal magnitudes) is positive, as scikit-learn
    /// svd_flip does. Eigen solvers return each vector only up to sign, so this makes the result
    /// deterministic.
    /// </summary>
    internal static Tensor<T> WithLargestComponentPositive<T>(Tensor<T> rows)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int r = rows.Shape[0];
        if (r == 0 || rows.Shape[1] == 0)
        {
            return rows;
        }

        var largest = FirstArgMaxRows(engine.TensorAbs(rows));
        var pivots = engine.Reshape(engine.TensorTakeAlongDim(rows, engine.Reshape(largest, new[] { r, 1 }), 1), new[] { r });
        var ones = Tensor<T>.CreateOnes(new[] { r });
        var signs = engine.TensorWhere(engine.TensorLessThan(pivots, numOps.Zero), engine.TensorNegate(ones), ones);
        return engine.TensorMultiply(rows, BroadcastColumn(signs, rows.Shape[1]));
    }

    /// <summary>
    /// Sorts every row of a [m, k] tensor (ascending, or descending) with tied values kept in their original
    /// index order, like LINQ <c>OrderBy</c>/<c>OrderByDescending</c>; with <paramref name="lastAmongTies"/> the
    /// tied values come in reverse index order instead. The engine sort is not documented as stable, so the
    /// order is taken from a distinct composite key (dense rank of the value within its row, then the index),
    /// which no tie-breaking rule can reorder. Returns the sorted values and the source index of each.
    /// </summary>
    internal static (Tensor<T> Sorted, Tensor<int> Order) StableSortRows<T>(Tensor<T> values, bool descending,
        bool lastAmongTies = false)
    {
        var engine = Engine;
        int m = values.Shape[0];
        int k = values.Shape[1];
        if (m == 0 || k == 0)
        {
            return (values, new Tensor<int>(new int[m * k], new[] { m, k }));
        }

        var (sorted, order) = engine.TensorSort(values, 1, descending);
        var positions = order.ToArray();
        // The 0/1 "value changed" flags are counted in int: a running sum in T saturates (Half stops at 2048).
        var groups = k > 1
            ? engine.TensorCumSum(engine.TensorNotEquals(
                engine.TensorSlice(sorted, new[] { 0, 1 }, new[] { m, k - 1 }),
                engine.TensorSlice(sorted, new[] { 0, 0 }, new[] { m, k - 1 })).Cast<int>(), 1).ToArray()
            : Array.Empty<int>();

        // keys[r, j] = (dense rank of values[r, j] in sort order) * k + (j, or k - 1 - j for the last among ties)
        var keys = new long[m * k];
        for (int row = 0; row < m; row++)
        {
            for (int p = 0; p < k; p++)
            {
                int j = positions[row * k + p];
                long rank = p == 0 ? 0 : groups[row * (k - 1) + p - 1];
                keys[row * k + j] = rank * k + (lastAmongTies ? k - 1 - j : j);
            }
        }

        var stable = engine.TensorArgsort(new Tensor<long>(keys, new[] { m, k }), 1, false);
        return (engine.TensorTakeAlongDim(values, stable, 1), stable);
    }

    /// <summary>
    /// The indices that sort a 1-D tensor ascending (or descending) with tied values in original index order
    /// (reverse index order with <paramref name="lastAmongTies"/>); see <see cref="StableSortRows{T}"/>.
    /// </summary>
    internal static Tensor<int> StableOrder<T>(Tensor<T> values, bool descending, bool lastAmongTies = false)
    {
        int n = values.Length;
        var (_, order) = StableSortRows(Engine.Reshape(values, new[] { 1, n }), descending, lastAmongTies);
        return Engine.Reshape(order, new[] { n });
    }

    /// <summary>
    /// The index of the first (lowest-index) smallest entry of every row of a [m, k] tensor, as a loop that
    /// replaces its best only on a strictly smaller value does.
    /// </summary>
    internal static Tensor<int> FirstArgMinRows<T>(Tensor<T> values)
        => TryArgExtremumRows(values, findMax: false, takeLast: false) ?? FirstArgMaxRows(Engine.TensorNegate(values));

    /// <summary>
    /// The index of the first (lowest-index) largest entry of every row of a [m, k] tensor, as a loop that
    /// replaces its best only on a strictly larger value does. The positions holding the row maximum get the
    /// distinct weights k - j (every other position 0), so the arg max of the weights is unique.
    /// </summary>
    internal static Tensor<int> FirstArgMaxRows<T>(Tensor<T> values)
    {
        var fast = TryArgExtremumRows(values, findMax: true, takeLast: false);
        if (fast is not null) return fast;

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int m = values.Shape[0];
        int k = values.Shape[1];
        var rowMax = engine.TensorBroadcastTo(engine.ReduceMax(values, new[] { 1 }, true), new[] { m, k });
        var weights = BroadcastRow(engine.ScalarMinusTensor(numOps.FromDouble(k), Range(k).Cast<T>()), m);
        return engine.TensorArgMax(engine.TensorMultiply(engine.TensorEquals(values, rowMax), weights), 1);
    }

    /// <summary>
    /// The index of the last (highest-index) largest entry of every row of a [m, k] tensor, as a loop that
    /// replaces its best on a value at least as large does (weights j + 1 on the maximal positions).
    /// </summary>
    internal static Tensor<int> LastArgMaxRows<T>(Tensor<T> values)
    {
        var fast = TryArgExtremumRows(values, findMax: true, takeLast: true);
        if (fast is not null) return fast;

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int m = values.Shape[0];
        int k = values.Shape[1];
        var rowMax = engine.TensorBroadcastTo(engine.ReduceMax(values, new[] { 1 }, true), new[] { m, k });
        var weights = BroadcastRow(engine.TensorAddScalar(Range(k).Cast<T>(), numOps.One), m);
        return engine.TensorArgMax(engine.TensorMultiply(engine.TensorEquals(values, rowMax), weights), 1);
    }

    private static Tensor<int>? TryArgExtremumRows<T>(Tensor<T> values, bool findMax, bool takeLast)
    {
        if (!IsDirectCpu<T>() || !IsDirectTensor(values) || values.Rank != 2
            || (typeof(T) != typeof(double) && typeof(T) != typeof(float)))
            return null;
        int m = values.Shape[0], k = values.Shape[1];
        if (k == 0) return null;
        var result = new Tensor<int>(new[] { m });
        if (m == 0) return result;
        ref int dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
            for (int r = 0; r < m; r++)
            {
                int off = r * k;
                double best = Unsafe.Add(ref src, off);
                int bestJ = 0;
                for (int j = 1; j < k; j++)
                {
                    double v = Unsafe.Add(ref src, off + j);
                    if (double.IsNaN(v)) continue;
                    bool better = double.IsNaN(best)
                        || (findMax ? (takeLast ? v >= best : v > best) : (takeLast ? v <= best : v < best));
                    if (better) { best = v; bestJ = j; }
                }
                Unsafe.Add(ref dst, r) = bestJ;
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
            for (int r = 0; r < m; r++)
            {
                int off = r * k;
                float best = Unsafe.Add(ref src, off);
                int bestJ = 0;
                for (int j = 1; j < k; j++)
                {
                    float v = Unsafe.Add(ref src, off + j);
                    if (float.IsNaN(v)) continue;
                    bool better = float.IsNaN(best)
                        || (findMax ? (takeLast ? v >= best : v > best) : (takeLast ? v <= best : v < best));
                    if (better) { best = v; bestJ = j; }
                }
                Unsafe.Add(ref dst, r) = bestJ;
            }
        }
        return result;
    }

    /// <summary>The index of the first (lowest-index) smallest entry of a 1-D tensor.</summary>
    internal static int FirstArgMin<T>(Tensor<T> values)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(values) && values.Length > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
            return FirstArgExtremum1D(values, findMax: false);
        return FirstArgMinRows(Engine.Reshape(values, new[] { 1, values.Length })).ToArray()[0];
    }

    /// <summary>
    /// The index of the first (lowest-index) largest entry of a 1-D tensor; for a 0/1 mask, the first set
    /// position (or 0 when none is set).
    /// </summary>
    internal static int FirstArgMax<T>(Tensor<T> values)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(values) && values.Length > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
            return FirstArgExtremum1D(values, findMax: true);
        return FirstArgMaxRows(Engine.Reshape(values, new[] { 1, values.Length })).ToArray()[0];
    }

    private static int FirstArgExtremum1D<T>(Tensor<T> values, bool findMax)
    {
        int n = values.Length;
        int bestJ = 0;
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
            double best = Unsafe.Add(ref src, 0);
            for (int j = 1; j < n; j++)
            {
                double v = Unsafe.Add(ref src, j);
                if (double.IsNaN(v)) continue;
                if (double.IsNaN(best) || (findMax ? v > best : v < best)) { best = v; bestJ = j; }
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
            float best = Unsafe.Add(ref src, 0);
            for (int j = 1; j < n; j++)
            {
                float v = Unsafe.Add(ref src, j);
                if (float.IsNaN(v)) continue;
                if (float.IsNaN(best) || (findMax ? v > best : v < best)) { best = v; bestJ = j; }
            }
        }
        return bestJ;
    }

    /// <summary>
    /// Matrix size from which <see cref="LeadingSymmetricEigenDescending{T}"/> uses the truncated Krylov
    /// eigensolver instead of a full eigendecomposition.
    /// </summary>
    internal const int TruncatedEigenMinSize = 256;

    // Krylov blocks per restart cycle, extra block columns beyond the wanted pairs, and restart cycles before the
    // truncated solver gives up and the full eigendecomposition is used.
    private const int KrylovBlocksPerCycle = 4;
    private const int KrylovExtraColumns = 10;
    private const int KrylovMaxCycles = 60;

    /// <summary>
    /// The <paramref name="k"/> largest eigenvalues of a symmetric [n, n] matrix in descending order ([k]) and the
    /// matching eigenvectors as the rows of a [k, n] tensor, with the sign convention of
    /// <see cref="SymmetricEigenDescending{T}"/>. When k is small next to n (and n is at least
    /// <paramref name="truncatedMinSize"/>) this runs a restarted block Krylov (block Lanczos) iteration with full
    /// reorthogonalization and Rayleigh-Ritz extraction, built on engine matrix products, until every wanted pair's
    /// residual ||A v - lambda v|| is within 1e-11 (double; 1e-4 for float) of the largest |eigenvalue|; the cost is
    /// O(n^2 k) per cycle instead of the O(n^3) of a full eigendecomposition. Otherwise, or when the iteration does
    /// not converge, it slices the full <see cref="SymmetricEigenDescending{T}"/>.
    /// </summary>
    internal static (Tensor<T> Values, Tensor<T> Vectors) LeadingSymmetricEigenDescending<T>(Tensor<T> symmetric, int k,
        int truncatedMinSize = TruncatedEigenMinSize)
    {
        var engine = Engine;
        int n = symmetric.Shape[0];
        k = Math.Max(0, Math.Min(k, n));
        if (k > 0 && n >= truncatedMinSize)
        {
            var truncated = TruncatedSymmetricEigen(symmetric, k);
            if (truncated is { } result)
            {
                return result;
            }
        }

        var (values, vectors) = SymmetricEigenDescending(symmetric);
        return (engine.TensorSlice(values, new[] { 0 }, new[] { k }), engine.TensorSlice(vectors, new[] { 0, 0 }, new[] { k, n }));
    }

    // Restarted block Krylov eigensolver for the k largest eigenpairs (null when it does not apply or does not
    // converge). Each cycle builds the orthonormal basis Q = [V_0, ..., V_{m-1}] of the block Krylov space
    // span{V, A V, ..., A^{m-1} V} (every new block orthogonalized twice against the basis, then QR), keeps the
    // products A Q, solves the small Rayleigh-Ritz problem H = Q' A Q, and restarts from the leading b Ritz vectors.
    internal static (Tensor<T> Values, Tensor<T> Vectors)? TruncatedSymmetricEigen<T>(Tensor<T> a, int k)
    {
        double tolerance;
        if (typeof(T) == typeof(double))
        {
            tolerance = 1e-11;
        }
        else if (typeof(T) == typeof(float))
        {
            tolerance = 1e-4;
        }
        else
        {
            return null;
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = a.Shape[0];
        int b = k + KrylovExtraColumns;
        int basisSize = b * KrylovBlocksPerCycle;
        if (basisSize >= n)
        {
            return null;
        }

        // Deterministic start block
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(20240917);
        var start = new double[n * b];
        for (int i = 0; i < start.Length; i++)
        {
            start[i] = random.NextDouble() - 0.5;
        }

        var block = LinalgDispatch<T>.QR(Tensor<double>.FromVector(Vector<double>.Wrap(start), new[] { n, b }).Cast<T>()).Q;
        T half = numOps.FromDouble(0.5);
        for (int cycle = 0; cycle < KrylovMaxCycles; cycle++)
        {
            var blocks = new List<Tensor<T>> { block };
            var products = new List<Tensor<T>>();
            for (int j = 0; j < KrylovBlocksPerCycle; j++)
            {
                var product = engine.TensorMatMul(a, blocks[j]);
                products.Add(product);
                if (j == KrylovBlocksPerCycle - 1)
                {
                    break;
                }

                var basis = engine.TensorConcatenate(blocks.ToArray(), 1);
                var next = LinalgDispatch<T>.QR(OrthogonalizeAgainst(OrthogonalizeAgainst(product, basis), basis)).Q;
                // A block that has (nearly) left the Krylov space orthogonalizes to rounding noise; one more pass
                // keeps QR's normalized noise orthogonal to the basis.
                blocks.Add(LinalgDispatch<T>.QR(OrthogonalizeAgainst(next, basis)).Q);
            }

            var q = engine.TensorConcatenate(blocks.ToArray(), 1);
            var aq = engine.TensorConcatenate(products.ToArray(), 1);
            var h = engine.TensorMatMul(engine.TensorTranspose(q), aq);
            h = engine.TensorMultiplyScalar(engine.TensorAdd(h, engine.TensorTranspose(h)), half);

            var (ritzValues, ritzVectors) = LinalgDispatch<T>.Eigh(h);
            var order = StableOrder(ritzValues, descending: true);
            var theta = engine.TensorSlice(engine.TensorGather(ritzValues, order, 0), new[] { 0 }, new[] { b });
            var y = engine.TensorSlice(engine.TensorIndexSelect(ritzVectors, order, 1), new[] { 0, 0 }, new[] { basisSize, b });

            // Ritz vectors X = Q Y and their exact residuals A X - X Theta = (A Q) Y - X Theta
            var x = engine.TensorMatMul(q, y);
            var residual = engine.TensorSubtract(engine.TensorMatMul(aq, y), MultiplyRow(x, theta));
            var residualNorms = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(residual), new[] { 0 }, false));
            double worst = numOps.ToDouble(engine.TensorMaxValue(engine.TensorSlice(residualNorms, new[] { 0 }, new[] { k })));
            double scale = numOps.ToDouble(engine.TensorMaxValue(engine.TensorAbs(theta)));
            if (worst <= tolerance * scale)
            {
                var values = engine.TensorSlice(theta, new[] { 0 }, new[] { k });
                var vectors = engine.TensorTranspose(engine.TensorSlice(x, new[] { 0, 0 }, new[] { n, k }));
                return (values, WithLargestComponentPositive(vectors));
            }

            if (double.IsNaN(worst) || double.IsNaN(scale))
            {
                return null;
            }

            block = LinalgDispatch<T>.QR(x).Q;
        }

        return null;
    }

    // w - Q (Q' w): the columns of w with their components along the orthonormal columns of Q removed.
    private static Tensor<T> OrthogonalizeAgainst<T>(Tensor<T> w, Tensor<T> q)
    {
        var engine = Engine;
        return engine.TensorSubtract(w, engine.TensorMatMul(q, engine.TensorMatMul(engine.TensorTranspose(q), w)));
    }
}
