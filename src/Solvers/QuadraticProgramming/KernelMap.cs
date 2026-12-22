using System.Threading.Tasks;
using AiDotNet.Enums;
using SimdVector = System.Numerics.Vector<double>;

namespace AiDotNet.Solvers.QuadraticProgramming;

/// <summary>Rows of a matrix, stored column by column so that a kernel runs over many rows at once.</summary>
internal sealed class KernelPoints
{
    /// <param name="x">A row-major matrix.</param>
    /// <param name="columns">Its number of columns.</param>
    /// <param name="rows">The rows to take.</param>
    /// <param name="onlyRows">Whether only the row numbers are needed.</param>
    internal KernelPoints(double[] x, int columns, int[] rows, bool onlyRows)
    {
        Source = x;
        Width = columns;
        Rows = rows;
        Values = Array.Empty<double>();
        if (onlyRows) return;
        Values = new double[rows.Length * columns];
        for (int t = 0; t < rows.Length; t++)
        {
            int from = rows[t] * columns;
            for (int j = 0, to = t; j < columns; j++, to += rows.Length) Values[to] = x[from + j];
        }
    }

    internal double[] Source { get; }

    internal int Width { get; }

    internal int[] Rows { get; }

    internal int Count => Rows.Length;

    internal double[] Values { get; }
}

/// <summary>Evaluates a kernel between rows, in double.</summary>
internal sealed class KernelMap
{
    // Rows handled together, so that their results stay in the fastest cache, and the work worth another thread.
    private const int Block = 1024;
    private const int ParallelValues = 1 << 18;

    private readonly KernelType _type;
    private readonly double _gamma;
    private readonly double _coef0;
    private readonly int _degree;
    private readonly Func<double[], double[], double>? _custom;

    /// <param name="type">The kernel; ignored when a custom one is given.</param>
    /// <param name="gamma">The coefficient of every kernel but the linear one.</param>
    /// <param name="coef0">The constant of the polynomial and sigmoid kernels.</param>
    /// <param name="degree">The exponent of the polynomial kernel.</param>
    /// <param name="custom">A kernel of the caller's, or null.</param>
    internal KernelMap(KernelType type, double gamma, double coef0, int degree, Func<double[], double[], double>? custom = null)
    {
        _type = type;
        _gamma = gamma;
        _coef0 = coef0;
        _degree = degree;
        _custom = custom;
    }

    /// <summary>Whether several threads may evaluate the kernel at once: a kernel of the caller's gets one call at a time.</summary>
    internal bool AllowsThreads => _custom is null;

    private bool IsPrecomputed => _custom is null && _type == KernelType.Precomputed;

    /// <summary>
    /// The coefficient scikit-learn calls "scale": 1 / (columns * variance of all entries), or 1 for constant data.
    /// </summary>
    internal static double ScaleGamma(double[] x, int columns)
    {
        if (x.Length == 0) return 1.0;
        double shift = x[0], mean = 0.0, squares = 0.0;
        foreach (double value in x) mean += (value - shift) / x.Length;
        foreach (double value in x) squares += (value - shift - mean) * (value - shift - mean);
        double variance = squares / x.Length;
        return variance > 0.0 ? 1.0 / (columns * variance) : 1.0;
    }

    /// <summary>Prepares rows of a row-major matrix for <see cref="Row"/>.</summary>
    internal KernelPoints Points(double[] x, int columns, int[] rows) => new(x, columns, rows, IsPrecomputed || _custom is not null);

    /// <summary>
    /// The kernel between row <paramref name="row"/> of the row-major matrix <paramref name="a"/> and every point. With a
    /// precomputed kernel the entries of <paramref name="a"/> already are the kernel, one column per training row, and
    /// the points are training row numbers.
    /// </summary>
    internal void Row(double[] a, int row, KernelPoints points, double[] result, bool parallel)
    {
        int count = points.Count, columns = points.Width;
        if (IsPrecomputed)
        {
            int[] rows = points.Rows;
            for (int t = 0; t < count; t++) result[t] = a[row * columns + rows[t]];
            return;
        }

        var left = new double[columns];
        Array.Copy(a, row * columns, left, 0, columns);
        int blocks = (count + Block - 1) / Block;
        if (parallel && AllowsThreads && blocks > 1 && (long)count * (columns + 8) >= ParallelValues)
        {
            Parallel.For(0, blocks, block => Fill(left, points, result, block * Block, Math.Min(count, (block + 1) * Block)));
            return;
        }

        for (int block = 0; block < blocks; block++) Fill(left, points, result, block * Block, Math.Min(count, (block + 1) * Block));
    }

    /// <summary>The kernel of a row with itself.</summary>
    internal double Diagonal(double[] x, int row, int columns)
    {
        var result = new double[1];
        Row(x, row, Points(x, columns, new[] { row }), result, parallel: false);
        return result[0];
    }

    private void Fill(double[] left, KernelPoints points, double[] result, int start, int end)
    {
        if (_custom is { } custom)
        {
            var right = new double[points.Width];
            for (int t = start; t < end; t++)
            {
                Array.Copy(points.Source, points.Rows[t] * points.Width, right, 0, right.Length);
                result[t] = custom(left, right);
            }

            return;
        }

        Array.Clear(result, start, end - start);
        switch (_type)
        {
            case KernelType.Linear:
                AddProducts(left, points, result, start, end);
                break;
            case KernelType.Polynomial:
                AddProducts(left, points, result, start, end);
                for (int t = start; t < end; t++) result[t] = Power(_gamma * result[t] + _coef0, _degree);
                break;
            case KernelType.Sigmoid:
                AddProducts(left, points, result, start, end);
                for (int t = start; t < end; t++) result[t] = Math.Tanh(_gamma * result[t] + _coef0);
                break;
            case KernelType.RBF:
                AddSquaredDistances(left, points, result, start, end);
                for (int t = start; t < end; t++) result[t] = Math.Exp(-_gamma * result[t]);
                break;
            case KernelType.Laplacian:
                AddDistances(left, points, result, start, end);
                for (int t = start; t < end; t++) result[t] = Math.Exp(-_gamma * result[t]);
                break;
            default:
                throw new NotSupportedException($"The {_type} kernel is not supported here.");
        }
    }

    private static double Power(double value, int exponent)
    {
        double result = 1.0;
        for (int remaining = exponent; remaining > 0; remaining >>= 1)
        {
            if ((remaining & 1) == 1) result *= value;
            value *= value;
        }

        return result;
    }

    // The three sums over the columns take four columns at a time, which saves most reads and writes of the result.
    private static void AddProducts(double[] left, KernelPoints points, double[] result, int start, int end)
    {
        double[] values = points.Values;
        int n = points.Count, width = SimdVector.Count, j = 0;
        for (; j <= left.Length - 4; j += 4)
        {
            double a = left[j], b = left[j + 1], c = left[j + 2], d = left[j + 3];
            SimdVector va = new(a), vb = new(b), vc = new(c), vd = new(d);
            int at = j * n, t = start;
            for (; t <= end - width; t += width)
            {
                (new SimdVector(result, t)
                    + va * new SimdVector(values, at + t) + vb * new SimdVector(values, at + n + t)
                    + vc * new SimdVector(values, at + 2 * n + t) + vd * new SimdVector(values, at + 3 * n + t)).CopyTo(result, t);
            }

            for (; t < end; t++)
            {
                result[t] = result[t] + a * values[at + t] + b * values[at + n + t]
                    + c * values[at + 2 * n + t] + d * values[at + 3 * n + t];
            }
        }

        for (; j < left.Length; j++)
        {
            double a = left[j];
            var va = new SimdVector(a);
            int at = j * n, t = start;
            for (; t <= end - width; t += width) (new SimdVector(result, t) + va * new SimdVector(values, at + t)).CopyTo(result, t);
            for (; t < end; t++) result[t] += a * values[at + t];
        }
    }

    private static void AddSquaredDistances(double[] left, KernelPoints points, double[] result, int start, int end)
    {
        double[] values = points.Values;
        int n = points.Count, width = SimdVector.Count, j = 0;
        for (; j <= left.Length - 4; j += 4)
        {
            double a = left[j], b = left[j + 1], c = left[j + 2], d = left[j + 3];
            SimdVector va = new(a), vb = new(b), vc = new(c), vd = new(d);
            int at = j * n, t = start;
            for (; t <= end - width; t += width)
            {
                var p = va - new SimdVector(values, at + t);
                var q = vb - new SimdVector(values, at + n + t);
                var r = vc - new SimdVector(values, at + 2 * n + t);
                var s = vd - new SimdVector(values, at + 3 * n + t);
                (new SimdVector(result, t) + p * p + q * q + r * r + s * s).CopyTo(result, t);
            }

            for (; t < end; t++)
            {
                double p = a - values[at + t], q = b - values[at + n + t];
                double r = c - values[at + 2 * n + t], s = d - values[at + 3 * n + t];
                result[t] = result[t] + p * p + q * q + r * r + s * s;
            }
        }

        for (; j < left.Length; j++)
        {
            double a = left[j];
            var va = new SimdVector(a);
            int at = j * n, t = start;
            for (; t <= end - width; t += width)
            {
                var p = va - new SimdVector(values, at + t);
                (new SimdVector(result, t) + p * p).CopyTo(result, t);
            }

            for (; t < end; t++) result[t] += (a - values[at + t]) * (a - values[at + t]);
        }
    }

    private static void AddDistances(double[] left, KernelPoints points, double[] result, int start, int end)
    {
        double[] values = points.Values;
        int n = points.Count, width = SimdVector.Count;
        for (int j = 0; j < left.Length; j++)
        {
            double a = left[j];
            var va = new SimdVector(a);
            int at = j * n, t = start;
            for (; t <= end - width; t += width)
            {
                (new SimdVector(result, t) + System.Numerics.Vector.Abs(va - new SimdVector(values, at + t))).CopyTo(result, t);
            }

            for (; t < end; t++) result[t] += Math.Abs(a - values[at + t]);
        }
    }
}
