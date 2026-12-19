using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Deployment.Optimization.Quantization.Strategies;

/// <summary>
/// Shared linear-algebra and transform helpers for rotation / transform based quantizers
/// (SpinQuant, QuIP#, OSTQuant, FlatQuant, QTIP).
/// </summary>
/// <remarks>
/// Everything here is internal infrastructure: Cayley retraction, matrix inversion, the fast Walsh-Hadamard
/// transform, block layout of a flat parameter vector, per-row round-to-nearest with clipping, the flatness
/// surrogate used to learn transforms, and output-space calibration losses (KL-Top and MSE).
/// </remarks>
internal static class TransformQuantizationHelper
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private static bool CanUseDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<double>.Current is null;

    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && GradientTape<double>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    /// <summary>
    /// Inverts a square matrix by Gauss-Jordan elimination with partial pivoting.
    /// Returns <c>null</c> when the matrix is (numerically) singular.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Gauss-Jordan elimination with row pivoting on a small generic rotation matrix "
        + "(moved from SpinQuantQuantizer); pivot choice and row swaps are inherently per element.")]
    internal static Matrix<T>? InvertMatrix<T>(Matrix<T> matrix)
    {
        if (CanUseDirectCpu<T>() && matrix.Rows > 0 && matrix.Rows == matrix.Columns)
        {
            return InvertMatrixDirectCpu(matrix);
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        int n = matrix.Rows;
        var augmented = new Matrix<T>(n, 2 * n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                augmented[i, j] = matrix[i, j];
            }
            augmented[i, n + i] = numOps.One;
        }

        T pivotThreshold = numOps.FromDouble(1e-10);
        for (int col = 0; col < n; col++)
        {
            int maxRow = col;
            for (int row = col + 1; row < n; row++)
            {
                if (numOps.Compare(numOps.Abs(augmented[row, col]), numOps.Abs(augmented[maxRow, col])) > 0)
                {
                    maxRow = row;
                }
            }

            if (maxRow != col)
            {
                for (int j = 0; j < 2 * n; j++)
                {
                    (augmented[col, j], augmented[maxRow, j]) = (augmented[maxRow, j], augmented[col, j]);
                }
            }

            T pivot = augmented[col, col];
            if (numOps.Compare(numOps.Abs(pivot), pivotThreshold) < 0)
            {
                return null;
            }

            for (int j = 0; j < 2 * n; j++)
            {
                augmented[col, j] = numOps.Divide(augmented[col, j], pivot);
            }

            for (int row = 0; row < n; row++)
            {
                if (row == col) continue;
                T factor = augmented[row, col];
                for (int j = 0; j < 2 * n; j++)
                {
                    augmented[row, j] = numOps.Subtract(augmented[row, j], numOps.Multiply(factor, augmented[col, j]));
                }
            }
        }

        var inverse = new Matrix<T>(n, n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                inverse[i, j] = augmented[i, n + j];
            }
        }

        return inverse;
    }

    /// <summary>
    /// Cayley transform of a skew-symmetric matrix A: R = (I + A)^-1 (I - A), which is orthogonal.
    /// Returns <c>null</c> when (I + A) is singular.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Cayley transform of a small generic rotation parameter (moved from SpinQuantQuantizer).")]
    internal static Matrix<T>? CayleyToRotation<T>(Matrix<T> skew)
    {
        if (CanUseDirectCpu<T>() && skew.Rows > 0 && skew.Rows == skew.Columns)
        {
            return CayleyToRotationDirectCpu(skew);
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        int n = skew.Rows;
        var iPlusA = new Matrix<T>(n, n);
        var iMinusA = new Matrix<T>(n, n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                T identity = i == j ? numOps.One : numOps.Zero;
                iPlusA[i, j] = numOps.Add(identity, skew[i, j]);
                iMinusA[i, j] = numOps.Subtract(identity, skew[i, j]);
            }
        }

        var inv = InvertMatrix(iPlusA);
        if (inv is null)
        {
            return null;
        }

        var rotation = new Matrix<T>(n, n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                T sum = numOps.Zero;
                for (int k = 0; k < n; k++)
                {
                    sum = numOps.Add(sum, numOps.Multiply(inv[i, k], iMinusA[k, j]));
                }
                rotation[i, j] = sum;
            }
        }

        return rotation;
    }

    /// <summary>
    /// Inverts a row-major n x n matrix by Gauss-Jordan elimination with partial pivoting.
    /// Returns <c>null</c> when the matrix is (numerically) singular.
    /// </summary>
    internal static double[]? Invert(double[] matrix, int n)
    {
        if (CanUseDirectCpu() && n > 0 && matrix.Length >= n * n)
        {
            return InvertDirectCpu(matrix, n);
        }

        int w = 2 * n;
        var aug = new double[n * w];
        for (int i = 0; i < n; i++)
        {
            Array.Copy(matrix, i * n, aug, i * w, n);
            aug[i * w + n + i] = 1.0;
        }

        double scaleRef = 0;
        for (int i = 0; i < matrix.Length; i++) scaleRef = Math.Max(scaleRef, Math.Abs(matrix[i]));
        double threshold = 1e-12 * Math.Max(1.0, scaleRef);

        var tmp = new double[w];
        for (int col = 0; col < n; col++)
        {
            int maxRow = col;
            for (int row = col + 1; row < n; row++)
            {
                if (Math.Abs(aug[row * w + col]) > Math.Abs(aug[maxRow * w + col])) maxRow = row;
            }

            if (maxRow != col)
            {
                Array.Copy(aug, col * w, tmp, 0, w);
                Array.Copy(aug, maxRow * w, aug, col * w, w);
                Array.Copy(tmp, 0, aug, maxRow * w, w);
            }

            double pivot = aug[col * w + col];
            if (!(Math.Abs(pivot) >= threshold)) return null;

            for (int j = 0; j < w; j++) aug[col * w + j] /= pivot;

            for (int row = 0; row < n; row++)
            {
                if (row == col) continue;
                double factor = aug[row * w + col];
                if (factor == 0) continue;
                for (int j = 0; j < w; j++) aug[row * w + j] -= factor * aug[col * w + j];
            }
        }

        var inverse = new double[n * n];
        for (int i = 0; i < n; i++) Array.Copy(aug, i * w + n, inverse, i * n, n);
        return inverse;
    }

    /// <summary>
    /// Cayley transform of a row-major skew-symmetric n x n matrix A: R = (I + A)^-1 (I - A) (orthogonal).
    /// Returns <c>null</c> when (I + A) is singular.
    /// </summary>
    internal static double[]? Cayley(double[] skew, int n)
    {
        if (CanUseDirectCpu() && n > 0 && skew.Length >= n * n)
        {
            return CayleyDirectCpu(skew, n);
        }

        var iPlusA = new double[n * n];
        var iMinusA = new double[n * n];
        for (int i = 0; i < n * n; i++)
        {
            iPlusA[i] = skew[i];
            iMinusA[i] = -skew[i];
        }
        for (int i = 0; i < n; i++)
        {
            iPlusA[i * n + i] += 1.0;
            iMinusA[i * n + i] += 1.0;
        }

        var inv = Invert(iPlusA, n);
        return inv is null ? null : MatMul(inv, n, n, iMinusA, n);
    }

    /// <summary>Row-major n x n identity.</summary>
    internal static double[] IdentityFlat(int n)
    {
        var m = new double[n * n];
        for (int i = 0; i < n; i++) m[i * n + i] = 1.0;
        return m;
    }

    /// <summary>
    /// In-place unnormalized fast Walsh-Hadamard transform of <paramref name="length"/> values starting at
    /// <paramref name="offset"/>. <paramref name="length"/> must be a power of two. Applying it twice multiplies by
    /// <paramref name="length"/>.
    /// </summary>
    internal static void FastWalshHadamard(double[] data, int offset, int length)
    {
        if (length <= 0 || (length & (length - 1)) != 0)
        {
            throw new ArgumentException("Hadamard length must be a positive power of 2.", nameof(length));
        }

        for (int len = 1; len < length; len *= 2)
        {
            for (int i = 0; i < length; i += len * 2)
            {
                for (int j = 0; j < len; j++)
                {
                    int a = offset + i + j;
                    int b = a + len;
                    double u = data[a];
                    double v = data[b];
                    data[a] = u + v;
                    data[b] = u - v;
                }
            }
        }
    }

    /// <summary>
    /// In-place orthonormal Hadamard transform (H / sqrt(n)) applied block-wise over the whole array.
    /// The array length must be a multiple of <paramref name="blockSize"/> (a power of two). Self-inverse.
    /// </summary>
    internal static void OrthonormalHadamardBlocks(double[] data, int blockSize)
    {
        double norm = 1.0 / Math.Sqrt(blockSize);
        for (int start = 0; start + blockSize <= data.Length; start += blockSize)
        {
            FastWalshHadamard(data, start, blockSize);
            for (int i = 0; i < blockSize; i++)
            {
                data[start + i] *= norm;
            }
        }
    }

    /// <summary>Returns the smallest power of two that is &gt;= n (1 for n &lt;= 0).</summary>
    internal static int NextPowerOfTwo(int n)
    {
        if (n <= 1) return 1;
        n--;
        n |= n >> 1;
        n |= n >> 2;
        n |= n >> 4;
        n |= n >> 8;
        n |= n >> 16;
        return n + 1;
    }

    /// <summary>Builds the orthonormal Sylvester Hadamard matrix of size n (a power of two).</summary>
    internal static double[] OrthonormalHadamardMatrix(int n)
    {
        // Sylvester Hadamard matrices are symmetric, so transforming the identity row by row gives H.
        var h = IdentityFlat(n);
        for (int i = 0; i < n; i++)
        {
            FastWalshHadamard(h, i * n, n);
        }
        double norm = 1.0 / Math.Sqrt(n);
        for (int i = 0; i < h.Length; i++) h[i] *= norm;
        return h;
    }

    /// <summary>Converts a parameter vector to doubles, zero-padded to a multiple of <paramref name="blockSize"/>.</summary>
    internal static double[] ToPaddedRows<T>(Vector<T> parameters, int blockSize, out int rowCount)
    {
        rowCount = Math.Max(1, (parameters.Length + blockSize - 1) / blockSize);
        var data = new double[rowCount * blockSize];
        int len = parameters.Length;
        if (len > 0)
        {
            if (CanUseDirectCpu<T>())
            {
                ref double dst = ref MemoryMarshal.GetReference(data.AsSpan());
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(parameters.AsSpan()));
                    for (int i = 0; i < len; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i);
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(parameters.AsSpan()));
                    for (int i = 0; i < len; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i);
                }
                return data;
            }

            var values = ToDoubles(parameters);
            Array.Copy(values, data, values.Length);
        }
        return data;
    }

    /// <summary>Converts a vector to a double array with a single tensor cast.</summary>
    internal static double[] ToDoubles<T>(Vector<T> values)
    {
        int len = values.Length;
        if (len == 0) return Array.Empty<double>();
        if (CanUseDirectCpu<T>())
        {
            var result = new double[len];
            ref double dst = ref MemoryMarshal.GetReference(result.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < len; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i);
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < len; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i);
            }
            return result;
        }

        return values.AsTensor().Cast<double>().ToArray();
    }

    /// <summary>Converts the first <paramref name="length"/> values back to a <see cref="Vector{T}"/>.</summary>
    internal static Vector<T> FromPadded<T>(double[] data, int length)
    {
        if (length == 0) return new Vector<T>(0);
        if (CanUseDirectCpu<T>())
        {
            var result = new Vector<T>(length);
            ref double src = ref MemoryMarshal.GetReference(data.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < length; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i);
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < length; i++) Unsafe.Add(ref dst, i) = (float)Unsafe.Add(ref src, i);
            }
            return result;
        }

        var head = new double[length];
        Array.Copy(data, head, length);
        return new Tensor<double>(new[] { length }, new Vector<double>(head)).Cast<T>().ToVector();
    }

    /// <summary>Row-major (rows x inner) * (inner x cols) product computed with the engine's tensor matmul.</summary>
    internal static double[] MatMul(double[] a, int rows, int inner, double[] b, int cols)
    {
        if (CanUseDirectCpu() && rows >= 0 && inner >= 0 && cols >= 0 && (long)rows * inner * cols <= 2_000_000L)
        {
            var c = new double[rows * cols];
            MatMulIntoDirectCpu(a, 0, rows, inner, b, cols, c);
            return c;
        }

        var ta = new Tensor<double>(new[] { rows, inner }, new Vector<double>(a));
        var tb = new Tensor<double>(new[] { inner, cols }, new Vector<double>(b));
        return Engine.TensorMatMul(ta, tb).ToArray();
    }

    /// <summary>Largest representable symmetric integer level for a bit width (2^(b-1) - 1, at least 1).</summary>
    internal static double SymmetricQMax(int bits) => Math.Max(1.0, (1L << (Math.Max(2, Math.Min(bits, 30)) - 1)) - 1);

    /// <summary>
    /// Round-to-nearest symmetric fake quantization of a single row (in place). The scale is
    /// <paramref name="clipRatio"/> * max|row| / qMax. Returns the scale used.
    /// </summary>
    internal static double QuantizeRowInPlace(double[] values, int offset, int length, double qMax, double clipRatio)
    {
        double maxAbs = 0;
        for (int i = 0; i < length; i++)
        {
            maxAbs = Math.Max(maxAbs, Math.Abs(values[offset + i]));
        }

        if (maxAbs <= 0)
        {
            return 1.0;
        }

        double scale = clipRatio * maxAbs / qMax;
        for (int i = 0; i < length; i++)
        {
            double q = Math.Round(values[offset + i] / scale);
            if (q > qMax) q = qMax;
            else if (q < -qMax) q = -qMax;
            values[offset + i] = q * scale;
        }

        return scale;
    }

    /// <summary>Sum of squared differences between two equally sized arrays.</summary>
    internal static double SquaredError(double[] a, double[] b)
    {
        double total = 0;
        int n = Math.Min(a.Length, b.Length);
        for (int i = 0; i < n; i++)
        {
            double d = a[i] - b[i];
            total += d * d;
        }
        return total;
    }

    /// <summary>
    /// Transform-quantize-reconstruct: rows W (rowCount x n) are mapped to W P, each row is quantized with the
    /// per-row clip ratio from <paramref name="clipGrid"/> that minimizes that row's reconstruction error in the
    /// original space, and the result is mapped back with P^-1. Because each reconstructed row depends only on its own
    /// row, the per-row clip search is exact.
    /// </summary>
    internal static double[] TransformQuantize(
        double[] rows, int rowCount, int n, BlockTransform transform, int bits, double[] clipGrid, out double meanScale)
    {
        var output = new double[rows.Length];
        TransformQuantizeCore(rows, rowCount, n, transform, bits, clipGrid, output, out meanScale);
        return output;
    }

    /// <summary>
    /// The total squared reconstruction error <see cref="TransformQuantize"/> would produce, computed without
    /// materializing the reconstruction: candidate scoring keeps only one row batch of scratch at a time.
    /// </summary>
    internal static double TransformQuantizeError(
        double[] rows, int rowCount, int n, BlockTransform transform, int bits, double[] clipGrid) =>
        TransformQuantizeCore(rows, rowCount, n, transform, bits, clipGrid, output: null, out _);

    // Elements per scratch batch (8 MB of doubles): bounds the working set of transform scoring independently of the
    // model size, while each row's clip search stays exact (it depends only on that row).
    private const int ScoringBatchElements = 1 << 20;

    private static double TransformQuantizeCore(
        double[] rows, int rowCount, int n, BlockTransform transform, int bits, double[] clipGrid,
        double[]? output, out double meanScale)
    {
        if (CanUseDirectCpu() && rowCount > 0 && n > 0 && clipGrid.Length > 0)
        {
            return TransformQuantizeCoreDirectCpu(rows, rowCount, n, transform, bits, clipGrid, output, out meanScale);
        }

        double qMax = SymmetricQMax(bits);
        int batchRows = Math.Max(1, Math.Min(Math.Max(1, rowCount), ScoringBatchElements / Math.Max(1, n)));
        double totalError = 0;
        double scaleSum = 0;
        for (int first = 0; first < rowCount; first += batchRows)
        {
            int count = Math.Min(batchRows, rowCount - first);
            int length = count * n;
            var source = new double[length];
            Array.Copy(rows, first * n, source, 0, length);
            var transformed = MatMul(source, count, n, transform.ForwardFlat, n);

            var best = new double[length];
            var bestError = new double[count];
            var bestScale = new double[count];
            var units = new double[count];
            for (int r = 0; r < count; r++)
            {
                bestError[r] = double.PositiveInfinity;
                // Errors are compared in units of the row's largest magnitude, so rows near the double range
                // (e.g. 1e155) do not overflow d*d to +Inf for every clip and leave the row unrecorded.
                double rowMax = 0;
                for (int j = 0; j < n; j++) rowMax = Math.Max(rowMax, Math.Abs(source[r * n + j]));
                units[r] = rowMax > 0 && !double.IsInfinity(rowMax) ? rowMax : 1.0;
            }

            var candidate = new double[length];
            var rowScales = new double[count];
            foreach (double clip in clipGrid)
            {
                Array.Copy(transformed, candidate, length);
                for (int r = 0; r < count; r++)
                {
                    rowScales[r] = QuantizeRowInPlace(candidate, r * n, n, qMax, clip);
                }

                var reconstructed = MatMul(candidate, count, n, transform.InverseFlat, n);
                for (int r = 0; r < count; r++)
                {
                    double err = 0;
                    for (int j = 0; j < n; j++)
                    {
                        double d = (reconstructed[r * n + j] - source[r * n + j]) / units[r];
                        err += d * d;
                    }

                    // The first clip is always recorded, so a row is never left as the untouched zero row.
                    if (err < bestError[r] || double.IsPositiveInfinity(bestError[r]))
                    {
                        bestError[r] = err;
                        bestScale[r] = rowScales[r];
                        Array.Copy(reconstructed, r * n, best, r * n, n);
                    }
                }
            }

            for (int i = 0; i < length; i++)
            {
                double d = best[i] - source[i];
                totalError += d * d;
            }
            for (int r = 0; r < count; r++) scaleSum += bestScale[r];
            if (output is not null) Array.Copy(best, 0, output, first * n, length);
        }

        meanScale = rowCount > 0 ? scaleSum / rowCount : 1.0;
        return totalError;
    }

    /// <summary>
    /// Flatness surrogate used to learn transforms, and its gradient with respect to P.
    /// </summary>
    /// <remarks>
    /// Under the standard uniform-noise model, round-to-nearest of row r of Z = W P with step
    /// Delta_r = max_j |Z_rj| / qMax adds error with variance Delta_r^2 / 12 per element, and mapping back with
    /// G = P^-1 gives expected reconstruction error proportional to (sum_r m_r^2) * ||G||_F^2, where m_r is the
    /// row's max magnitude. The max is replaced by a smooth p-norm (p = 16). The surrogate is invariant to rescaling
    /// P, so it cannot be reduced by simply shrinking the transform. Returns S and writes dS/dP to
    /// <paramref name="gradient"/> (n x n, row-major).
    /// </remarks>
    internal static double FlatnessSurrogate(double[] rows, int rowCount, int n, BlockTransform transform, double[] gradient)
    {
        if (CanUseDirectCpu() && rowCount > 0 && n > 0 && gradient.Length >= n * n)
        {
            return FlatnessSurrogateDirectCpu(rows, rowCount, n, transform, gradient);
        }

        const double p = 16.0;
        var z = MatMul(rows, rowCount, n, transform.ForwardFlat, n);
        var d = new double[z.Length];
        double sumM2 = 0;
        for (int r = 0; r < rowCount; r++)
        {
            int off = r * n;
            double maxAbs = 0;
            for (int j = 0; j < n; j++) maxAbs = Math.Max(maxAbs, Math.Abs(z[off + j]));
            if (maxAbs <= 0) continue;

            double acc = 0;
            for (int j = 0; j < n; j++) acc += Math.Pow(Math.Abs(z[off + j]) / maxAbs, p);
            double m = maxAbs * Math.Pow(acc, 1.0 / p);
            sumM2 += m * m;
            for (int j = 0; j < n; j++)
            {
                double zj = z[off + j];
                // d(m^2)/dz_j = 2 m * sign(z_j) * (|z_j| / m)^(p-1)
                d[off + j] = 2.0 * m * Math.Sign(zj) * Math.Pow(Math.Abs(zj) / m, p - 1);
            }
        }

        // dA/dP = W^T D  (n x rowCount) * (rowCount x n)
        var wT = new double[rows.Length];
        for (int r = 0; r < rowCount; r++)
        {
            for (int i = 0; i < n; i++)
            {
                wT[i * rowCount + r] = rows[r * n + i];
            }
        }
        var gradA = MatMul(wT, n, rowCount, d, n);

        var g = transform.InverseFlat;
        double normG2 = 0;
        for (int i = 0; i < g.Length; i++) normG2 += g[i] * g[i];

        // dB/dP = -2 G^T G G^T
        var gT = Transpose(g, n);
        var gtg = MatMul(gT, n, n, g, n);
        var gradB = MatMul(gtg, n, n, gT, n);

        for (int i = 0; i < gradient.Length; i++)
        {
            gradient[i] = normG2 * gradA[i] - 2.0 * sumM2 * gradB[i];
        }

        return sumM2 * normG2;
    }

    /// <summary>Transposes a row-major n x n array.</summary>
    internal static double[] Transpose(double[] m, int n)
    {
        var t = new double[m.Length];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                t[j * n + i] = m[i * n + j];
            }
        }
        return t;
    }

    /// <summary>
    /// Picks at most <paramref name="maxRows"/> evenly strided rows (deterministic) for transform learning.
    /// </summary>
    internal static double[] SampleRows(double[] rows, int rowCount, int n, int maxRows, out int sampledCount)
    {
        if (rowCount <= maxRows)
        {
            sampledCount = rowCount;
            return rows;
        }

        sampledCount = maxRows;
        var result = new double[maxRows * n];
        double stride = (double)rowCount / maxRows;
        for (int i = 0; i < maxRows; i++)
        {
            int r = Math.Min(rowCount - 1, (int)(i * stride));
            Array.Copy(rows, r * n, result, i * n, n);
        }
        return result;
    }

    /// <summary>
    /// KL-Top loss: KL(p || q) where p and q are softmax distributions over the teacher's top-k logit indices only.
    /// </summary>
    internal static double KlTop(double[] teacherLogits, double[] studentLogits, int k)
    {
        int n = Math.Min(teacherLogits.Length, studentLogits.Length);
        if (n == 0) return 0;
        k = Math.Max(1, Math.Min(k, n));
        if (CanUseDirectCpu())
        {
            return KlTopDirectCpu(teacherLogits, studentLogits, n, k);
        }

        var indices = Enumerable.Range(0, n)
            .OrderByDescending(i => teacherLogits[i])
            .ThenBy(i => i)
            .Take(k)
            .ToArray();

        double tMax = indices.Max(i => teacherLogits[i]);
        double sMax = indices.Max(i => studentLogits[i]);
        double tSum = 0, sSum = 0;
        foreach (int i in indices)
        {
            tSum += Math.Exp(teacherLogits[i] - tMax);
            sSum += Math.Exp(studentLogits[i] - sMax);
        }

        double kl = 0;
        foreach (int i in indices)
        {
            double logP = teacherLogits[i] - tMax - Math.Log(tSum);
            double logQ = studentLogits[i] - sMax - Math.Log(sSum);
            kl += Math.Exp(logP) * (logP - logQ);
        }
        return Math.Max(0, kl);
    }

    /// <summary>Flattens a model output to doubles.</summary>
    internal static double[] FlattenOutput<T, TOutput>(TOutput output) =>
        ToDoubles(ConversionsHelper.ConvertToVector<T, TOutput>(output));

    /// <summary>
    /// Output-space calibration loss between a full-precision (teacher) output and a quantized (student) output:
    /// KL-Top over the teacher's top-k logits when <paramref name="topK"/> is positive and the output has at least
    /// two entries, otherwise mean squared error.
    /// </summary>
    internal static double OutputLoss(double[] teacher, double[] student, int topK)
    {
        // A student that drops (or adds) predictions is not comparable: NaN marks the candidate for rejection
        // instead of scoring only the shared prefix (an empty output would otherwise score a perfect 0).
        if (teacher.Length == 0 || student.Length != teacher.Length)
        {
            return double.NaN;
        }

        if (topK > 0 && teacher.Length >= 2)
        {
            return KlTop(teacher, student, topK);
        }

        return SquaredError(teacher, student) / teacher.Length;
    }

    private static bool GaussJordanSolveInPlace(ref double aug, int n, double threshold)
    {
        int w = 2 * n;
        for (int col = 0; col < n; col++)
        {
            int maxRow = col;
            double maxAbs = Math.Abs(Unsafe.Add(ref aug, col * w + col));
            for (int row = col + 1; row < n; row++)
            {
                double v = Math.Abs(Unsafe.Add(ref aug, row * w + col));
                if (v > maxAbs)
                {
                    maxAbs = v;
                    maxRow = row;
                }
            }

            if (!(maxAbs >= threshold)) return false;

            int pivotOff = col * w;
            if (maxRow != col)
            {
                int swapOff = maxRow * w;
                for (int j = col; j < w; j++)
                {
                    double t = Unsafe.Add(ref aug, pivotOff + j);
                    Unsafe.Add(ref aug, pivotOff + j) = Unsafe.Add(ref aug, swapOff + j);
                    Unsafe.Add(ref aug, swapOff + j) = t;
                }
            }

            double invPivot = 1.0 / Unsafe.Add(ref aug, pivotOff + col);
            Unsafe.Add(ref aug, pivotOff + col) = 1.0;
            for (int j = col + 1; j < w; j++)
            {
                Unsafe.Add(ref aug, pivotOff + j) *= invPivot;
            }

            for (int row = 0; row < n; row++)
            {
                if (row == col) continue;
                int rowOff = row * w;
                double factor = Unsafe.Add(ref aug, rowOff + col);
                if (factor == 0.0) continue;
                Unsafe.Add(ref aug, rowOff + col) = 0.0;
                for (int j = col + 1; j < w; j++)
                {
                    Unsafe.Add(ref aug, rowOff + j) -= factor * Unsafe.Add(ref aug, pivotOff + j);
                }
            }
        }

        return true;
    }

    private static Matrix<T>? InvertMatrixDirectCpu<T>(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        int w = 2 * n;
        double[] augArr = ArrayPool<double>.Shared.Rent(n * w);
        try
        {
            ref double aug = ref MemoryMarshal.GetReference(augArr.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int sOff = i * n;
                    int aOff = i * w;
                    for (int j = 0; j < n; j++)
                    {
                        Unsafe.Add(ref aug, aOff + j) = Unsafe.Add(ref src, sOff + j);
                        Unsafe.Add(ref aug, aOff + n + j) = i == j ? 1.0 : 0.0;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int sOff = i * n;
                    int aOff = i * w;
                    for (int j = 0; j < n; j++)
                    {
                        Unsafe.Add(ref aug, aOff + j) = Unsafe.Add(ref src, sOff + j);
                        Unsafe.Add(ref aug, aOff + n + j) = i == j ? 1.0 : 0.0;
                    }
                }
            }

            if (!GaussJordanSolveInPlace(ref aug, n, 1e-10)) return null;

            var inverse = new Matrix<T>(n, n);
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inverse.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int dOff = i * n;
                    int aOff = i * w + n;
                    for (int j = 0; j < n; j++) Unsafe.Add(ref dst, dOff + j) = Unsafe.Add(ref aug, aOff + j);
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inverse.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int dOff = i * n;
                    int aOff = i * w + n;
                    for (int j = 0; j < n; j++) Unsafe.Add(ref dst, dOff + j) = (float)Unsafe.Add(ref aug, aOff + j);
                }
            }

            return inverse;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(augArr);
        }
    }

    private static Matrix<T>? CayleyToRotationDirectCpu<T>(Matrix<T> skew)
    {
        int n = skew.Rows;
        int w = 2 * n;
        double[] augArr = ArrayPool<double>.Shared.Rent(n * w);
        try
        {
            ref double aug = ref MemoryMarshal.GetReference(augArr.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(skew.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int sOff = i * n;
                    int aOff = i * w;
                    for (int j = 0; j < n; j++)
                    {
                        double v = Unsafe.Add(ref src, sOff + j);
                        double id = i == j ? 1.0 : 0.0;
                        Unsafe.Add(ref aug, aOff + j) = id + v;
                        Unsafe.Add(ref aug, aOff + n + j) = id - v;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(skew.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int sOff = i * n;
                    int aOff = i * w;
                    for (int j = 0; j < n; j++)
                    {
                        double v = Unsafe.Add(ref src, sOff + j);
                        double id = i == j ? 1.0 : 0.0;
                        Unsafe.Add(ref aug, aOff + j) = id + v;
                        Unsafe.Add(ref aug, aOff + n + j) = id - v;
                    }
                }
            }

            if (!GaussJordanSolveInPlace(ref aug, n, 1e-10)) return null;

            var rot = new Matrix<T>(n, n);
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rot.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int dOff = i * n;
                    int aOff = i * w + n;
                    for (int j = 0; j < n; j++) Unsafe.Add(ref dst, dOff + j) = Unsafe.Add(ref aug, aOff + j);
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rot.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int dOff = i * n;
                    int aOff = i * w + n;
                    for (int j = 0; j < n; j++) Unsafe.Add(ref dst, dOff + j) = (float)Unsafe.Add(ref aug, aOff + j);
                }
            }

            return rot;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(augArr);
        }
    }

    private static double[]? InvertDirectCpu(double[] matrix, int n)
    {
        int w = 2 * n;
        double[] augArr = ArrayPool<double>.Shared.Rent(n * w);
        try
        {
            ref double src = ref MemoryMarshal.GetReference(matrix.AsSpan());
            ref double aug = ref MemoryMarshal.GetReference(augArr.AsSpan());
            double scaleRef = 0.0;
            for (int i = 0; i < n; i++)
            {
                int sOff = i * n;
                int aOff = i * w;
                for (int j = 0; j < n; j++)
                {
                    double v = Unsafe.Add(ref src, sOff + j);
                    // Math.Max propagates NaN into the pivot threshold, so NaN input is rejected (null) as in the
                    // fallback instead of returning an "inverse" that contains NaN.
                    scaleRef = Math.Max(scaleRef, Math.Abs(v));
                    Unsafe.Add(ref aug, aOff + j) = v;
                    Unsafe.Add(ref aug, aOff + n + j) = i == j ? 1.0 : 0.0;
                }
            }

            // The fallback derives the threshold from every entry it was given, including any beyond n*n.
            for (int i = n * n; i < matrix.Length; i++)
            {
                scaleRef = Math.Max(scaleRef, Math.Abs(matrix[i]));
            }

            double threshold = 1e-12 * Math.Max(1.0, scaleRef);
            if (!GaussJordanSolveInPlace(ref aug, n, threshold)) return null;

            var inverse = new double[n * n];
            ref double dst = ref MemoryMarshal.GetReference(inverse.AsSpan());
            for (int i = 0; i < n; i++)
            {
                int dOff = i * n;
                int aOff = i * w + n;
                for (int j = 0; j < n; j++) Unsafe.Add(ref dst, dOff + j) = Unsafe.Add(ref aug, aOff + j);
            }

            return inverse;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(augArr);
        }
    }

    private static double[]? CayleyDirectCpu(double[] skew, int n)
    {
        int w = 2 * n;
        double[] augArr = ArrayPool<double>.Shared.Rent(n * w);
        try
        {
            ref double src = ref MemoryMarshal.GetReference(skew.AsSpan());
            ref double aug = ref MemoryMarshal.GetReference(augArr.AsSpan());
            double scaleRef = 0.0;
            for (int i = 0; i < n; i++)
            {
                int sOff = i * n;
                int aOff = i * w;
                for (int j = 0; j < n; j++)
                {
                    double v = Unsafe.Add(ref src, sOff + j);
                    double id = i == j ? 1.0 : 0.0;
                    double ip = id + v;
                    // Same NaN-propagating threshold as Invert, which the fallback Cayley path calls.
                    scaleRef = Math.Max(scaleRef, Math.Abs(ip));
                    Unsafe.Add(ref aug, aOff + j) = ip;
                    Unsafe.Add(ref aug, aOff + n + j) = id - v;
                }
            }

            double threshold = 1e-12 * Math.Max(1.0, scaleRef);
            if (!GaussJordanSolveInPlace(ref aug, n, threshold)) return null;

            var result = new double[n * n];
            ref double dst = ref MemoryMarshal.GetReference(result.AsSpan());
            for (int i = 0; i < n; i++)
            {
                int dOff = i * n;
                int aOff = i * w + n;
                for (int j = 0; j < n; j++) Unsafe.Add(ref dst, dOff + j) = Unsafe.Add(ref aug, aOff + j);
            }

            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(augArr);
        }
    }

    private static void MatMulIntoDirectCpu(double[] a, int aOffset, int rows, int inner, double[] b, int cols, double[] c)
    {
        c.AsSpan(0, rows * cols).Clear();
        ref double aRef = ref Unsafe.Add(ref MemoryMarshal.GetReference(a.AsSpan()), aOffset);
        ref double bRef = ref MemoryMarshal.GetReference(b.AsSpan());
        ref double cRef = ref MemoryMarshal.GetReference(c.AsSpan());
        for (int i = 0; i < rows; i++)
        {
            int aRow = i * inner;
            int cRow = i * cols;
            for (int k = 0; k < inner; k++)
            {
                double aik = Unsafe.Add(ref aRef, aRow + k);
                if (aik == 0.0) continue;
                int bRow = k * cols;
                for (int j = 0; j < cols; j++)
                {
                    Unsafe.Add(ref cRef, cRow + j) += aik * Unsafe.Add(ref bRef, bRow + j);
                }
            }
        }
    }

    private static double TransformQuantizeCoreDirectCpu(
        double[] rows, int rowCount, int n, BlockTransform transform, int bits, double[] clipGrid,
        double[]? output, out double meanScale)
    {
        double qMax = SymmetricQMax(bits);
        int batchRows = Math.Max(1, Math.Min(rowCount, ScoringBatchElements / n));
        int maxLen = batchRows * n;
        double[] transformed = ArrayPool<double>.Shared.Rent(maxLen);
        double[] candidate = ArrayPool<double>.Shared.Rent(maxLen);
        double[] reconstructed = ArrayPool<double>.Shared.Rent(maxLen);
        double[] bestError = ArrayPool<double>.Shared.Rent(batchRows);
        double[] bestRawError = ArrayPool<double>.Shared.Rent(batchRows);
        double[] bestScale = ArrayPool<double>.Shared.Rent(batchRows);
        double[] units = ArrayPool<double>.Shared.Rent(batchRows);
        double[] rowMaxTrans = ArrayPool<double>.Shared.Rent(batchRows);
        double[]? best = output is not null ? ArrayPool<double>.Shared.Rent(maxLen) : null;
        try
        {
            double totalError = 0.0;
            double scaleSum = 0.0;
            ref double rowsRef = ref MemoryMarshal.GetReference(rows.AsSpan());
            ref double transRef = ref MemoryMarshal.GetReference(transformed.AsSpan());
            ref double candRef = ref MemoryMarshal.GetReference(candidate.AsSpan());
            ref double recRef = ref MemoryMarshal.GetReference(reconstructed.AsSpan());
            ref double beRef = ref MemoryMarshal.GetReference(bestError.AsSpan());
            ref double breRef = ref MemoryMarshal.GetReference(bestRawError.AsSpan());
            ref double bsRef = ref MemoryMarshal.GetReference(bestScale.AsSpan());
            ref double uRef = ref MemoryMarshal.GetReference(units.AsSpan());
            ref double rmtRef = ref MemoryMarshal.GetReference(rowMaxTrans.AsSpan());

            for (int first = 0; first < rowCount; first += batchRows)
            {
                int count = Math.Min(batchRows, rowCount - first);
                int length = count * n;
                int srcBase = first * n;
                MatMulIntoDirectCpu(rows, srcBase, count, n, transform.ForwardFlat, n, transformed);

                for (int r = 0; r < count; r++)
                {
                    Unsafe.Add(ref beRef, r) = double.PositiveInfinity;
                    int rOff = r * n;
                    double rowMax = 0.0;
                    double tMax = 0.0;
                    for (int j = 0; j < n; j++)
                    {
                        // Math.Max propagates NaN like the fallback's row scans.
                        rowMax = Math.Max(rowMax, Math.Abs(Unsafe.Add(ref rowsRef, srcBase + rOff + j)));
                        tMax = Math.Max(tMax, Math.Abs(Unsafe.Add(ref transRef, rOff + j)));
                    }

                    // Store the unit itself and divide by it: the reciprocal of a subnormal row magnitude overflows.
                    Unsafe.Add(ref uRef, r) = rowMax > 0.0 && !double.IsInfinity(rowMax) ? rowMax : 1.0;
                    Unsafe.Add(ref rmtRef, r) = tMax;
                }

                for (int ci = 0; ci < clipGrid.Length; ci++)
                {
                    double clip = clipGrid[ci];
                    for (int r = 0; r < count; r++)
                    {
                        int rOff = r * n;
                        double tMax = Unsafe.Add(ref rmtRef, r);
                        if (tMax <= 0.0)
                        {
                            for (int j = 0; j < n; j++) Unsafe.Add(ref candRef, rOff + j) = Unsafe.Add(ref transRef, rOff + j);
                            continue;
                        }

                        // Divide by the scale like QuantizeRowInPlace: a reciprocal can overflow (subnormal scale) and
                        // can shift a value across a rounding midpoint.
                        double scale = clip * tMax / qMax;
                        for (int j = 0; j < n; j++)
                        {
                            double q = Math.Round(Unsafe.Add(ref transRef, rOff + j) / scale);
                            if (q > qMax) q = qMax;
                            else if (q < -qMax) q = -qMax;
                            Unsafe.Add(ref candRef, rOff + j) = q * scale;
                        }
                    }

                    MatMulIntoDirectCpu(candidate, 0, count, n, transform.InverseFlat, n, reconstructed);
                    for (int r = 0; r < count; r++)
                    {
                        int rOff = r * n;
                        double unit = Unsafe.Add(ref uRef, r);
                        double err = 0.0;
                        double rawErr = 0.0;
                        for (int j = 0; j < n; j++)
                        {
                            double diff = Unsafe.Add(ref recRef, rOff + j) - Unsafe.Add(ref rowsRef, srcBase + rOff + j);
                            double ds = diff / unit;
                            err += ds * ds;
                            if (best is null) rawErr += diff * diff;
                        }

                        double curBest = Unsafe.Add(ref beRef, r);
                        if (err < curBest || double.IsPositiveInfinity(curBest))
                        {
                            Unsafe.Add(ref beRef, r) = err;
                            Unsafe.Add(ref breRef, r) = rawErr;
                            double tMax = Unsafe.Add(ref rmtRef, r);
                            Unsafe.Add(ref bsRef, r) = tMax <= 0.0 ? 1.0 : clip * tMax / qMax;
                            if (best is not null)
                            {
                                Array.Copy(reconstructed, rOff, best, rOff, n);
                            }
                        }
                    }
                }

                if (best is not null)
                {
                    ref double bestRef = ref MemoryMarshal.GetReference(best.AsSpan());
                    for (int i = 0; i < length; i++)
                    {
                        double d = Unsafe.Add(ref bestRef, i) - Unsafe.Add(ref rowsRef, srcBase + i);
                        totalError += d * d;
                    }

                    if (output is not null) Array.Copy(best, 0, output, srcBase, length);
                }
                else
                {
                    for (int r = 0; r < count; r++) totalError += Unsafe.Add(ref breRef, r);
                }

                for (int r = 0; r < count; r++) scaleSum += Unsafe.Add(ref bsRef, r);
            }

            meanScale = scaleSum / rowCount;
            return totalError;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(transformed);
            ArrayPool<double>.Shared.Return(candidate);
            ArrayPool<double>.Shared.Return(reconstructed);
            ArrayPool<double>.Shared.Return(bestError);
            ArrayPool<double>.Shared.Return(bestRawError);
            ArrayPool<double>.Shared.Return(bestScale);
            ArrayPool<double>.Shared.Return(units);
            ArrayPool<double>.Shared.Return(rowMaxTrans);
            if (best is not null) ArrayPool<double>.Shared.Return(best);
        }
    }

    private static double FlatnessSurrogateDirectCpu(double[] rows, int rowCount, int n, BlockTransform transform, double[] gradient)
    {
        int len = rowCount * n;
        int nn = n * n;
        double[] zArr = ArrayPool<double>.Shared.Rent(len);
        double[] dArr = ArrayPool<double>.Shared.Rent(len);
        double[] gradAArr = ArrayPool<double>.Shared.Rent(nn);
        double[] gtgArr = ArrayPool<double>.Shared.Rent(nn);
        double[] gradBArr = ArrayPool<double>.Shared.Rent(nn);
        try
        {
            MatMulIntoDirectCpu(rows, 0, rowCount, n, transform.ForwardFlat, n, zArr);
            ref double zRef = ref MemoryMarshal.GetReference(zArr.AsSpan());
            ref double dRef = ref MemoryMarshal.GetReference(dArr.AsSpan());
            double sumM2 = 0.0;
            for (int r = 0; r < rowCount; r++)
            {
                int off = r * n;
                double maxAbs = 0.0;
                for (int j = 0; j < n; j++)
                {
                    double av = Math.Abs(Unsafe.Add(ref zRef, off + j));
                    if (av > maxAbs) maxAbs = av;
                }

                if (maxAbs <= 0.0)
                {
                    for (int j = 0; j < n; j++) Unsafe.Add(ref dRef, off + j) = 0.0;
                    continue;
                }

                // Divide by the p-norm denominators like the fallback: the reciprocal of a subnormal maxAbs (or m)
                // overflows to infinity and 0 * infinity would turn zero lanes into NaN.
                double acc = 0.0;
                for (int j = 0; j < n; j++)
                {
                    double u = Unsafe.Add(ref zRef, off + j) / maxAbs;
                    double u2 = u * u;
                    double u4 = u2 * u2;
                    double u8 = u4 * u4;
                    acc += u8 * u8;
                }

                double m = maxAbs * Math.Sqrt(Math.Sqrt(Math.Sqrt(Math.Sqrt(acc))));
                sumM2 += m * m;
                double twoM = 2.0 * m;
                for (int j = 0; j < n; j++)
                {
                    double u = Unsafe.Add(ref zRef, off + j) / m;
                    double u2 = u * u;
                    double u4 = u2 * u2;
                    double u8 = u4 * u4;
                    Unsafe.Add(ref dRef, off + j) = twoM * (u8 * u4 * u2 * u);
                }
            }

            // gradA = W^T * D without transposing W
            gradAArr.AsSpan(0, nn).Clear();
            ref double wRef = ref MemoryMarshal.GetReference(rows.AsSpan());
            ref double gaRef = ref MemoryMarshal.GetReference(gradAArr.AsSpan());
            for (int r = 0; r < rowCount; r++)
            {
                int rOff = r * n;
                for (int i = 0; i < n; i++)
                {
                    double wri = Unsafe.Add(ref wRef, rOff + i);
                    if (wri == 0.0) continue;
                    int gaRow = i * n;
                    for (int j = 0; j < n; j++)
                    {
                        Unsafe.Add(ref gaRef, gaRow + j) += wri * Unsafe.Add(ref dRef, rOff + j);
                    }
                }
            }

            var g = transform.InverseFlat;
            ref double gRef = ref MemoryMarshal.GetReference(g.AsSpan());
            double normG2 = 0.0;
            for (int i = 0; i < nn; i++)
            {
                double gi = Unsafe.Add(ref gRef, i);
                normG2 += gi * gi;
            }

            // gtg = G^T * G
            gtgArr.AsSpan(0, nn).Clear();
            ref double gtgRef = ref MemoryMarshal.GetReference(gtgArr.AsSpan());
            for (int r = 0; r < n; r++)
            {
                int rOff = r * n;
                for (int i = 0; i < n; i++)
                {
                    double gri = Unsafe.Add(ref gRef, rOff + i);
                    int gtgRow = i * n;
                    for (int j = 0; j < n; j++)
                    {
                        Unsafe.Add(ref gtgRef, gtgRow + j) += gri * Unsafe.Add(ref gRef, rOff + j);
                    }
                }
            }

            // gradB = gtg * G^T
            ref double gbRef = ref MemoryMarshal.GetReference(gradBArr.AsSpan());
            for (int i = 0; i < n; i++)
            {
                int gtgRow = i * n;
                int gbRow = i * n;
                for (int j = 0; j < n; j++)
                {
                    int gjRow = j * n;
                    double sum = 0.0;
                    for (int t = 0; t < n; t++)
                    {
                        sum += Unsafe.Add(ref gtgRef, gtgRow + t) * Unsafe.Add(ref gRef, gjRow + t);
                    }

                    Unsafe.Add(ref gbRef, gbRow + j) = sum;
                }
            }

            ref double gradRef = ref MemoryMarshal.GetReference(gradient.AsSpan());
            double twoSumM2 = 2.0 * sumM2;
            for (int i = 0; i < nn; i++)
            {
                Unsafe.Add(ref gradRef, i) = normG2 * Unsafe.Add(ref gaRef, i) - twoSumM2 * Unsafe.Add(ref gbRef, i);
            }

            return sumM2 * normG2;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(zArr);
            ArrayPool<double>.Shared.Return(dArr);
            ArrayPool<double>.Shared.Return(gradAArr);
            ArrayPool<double>.Shared.Return(gtgArr);
            ArrayPool<double>.Shared.Return(gradBArr);
        }
    }

    /// <summary>
    /// Top-k order of the fallback's <c>OrderByDescending(v).ThenBy(i)</c>: <see cref="double.CompareTo(double)"/>
    /// totally orders NaN below every number (and NaN equal to NaN), so NaN logits sort last instead of sticking
    /// at the heap root where neither <c>&gt;</c> nor <c>==</c> can order them.
    /// </summary>
    private static bool IsBetterTopK(double vA, int idxA, double vB, int idxB)
    {
        int c = vA.CompareTo(vB);
        return c > 0 || (c == 0 && idxA < idxB);
    }

    private static double KlTopDirectCpu(double[] teacherLogits, double[] studentLogits, int n, int k)
    {
        int[] heap = ArrayPool<int>.Shared.Rent(k);
        try
        {
            ref double tRef = ref MemoryMarshal.GetReference(teacherLogits.AsSpan());
            ref double sRef = ref MemoryMarshal.GetReference(studentLogits.AsSpan());
            ref int hRef = ref MemoryMarshal.GetReference(heap.AsSpan());

            // Min-heap of size k where root is the WORST among the current top-k.
            for (int i = 0; i < k; i++)
            {
                Unsafe.Add(ref hRef, i) = i;
                int child = i;
                while (child > 0)
                {
                    int parent = (child - 1) >> 1;
                    int ci = Unsafe.Add(ref hRef, child);
                    int pi = Unsafe.Add(ref hRef, parent);
                    if (IsBetterTopK(Unsafe.Add(ref tRef, pi), pi, Unsafe.Add(ref tRef, ci), ci))
                    {
                        Unsafe.Add(ref hRef, child) = pi;
                        Unsafe.Add(ref hRef, parent) = ci;
                        child = parent;
                    }
                    else
                    {
                        break;
                    }
                }
            }

            int rootIdx = Unsafe.Add(ref hRef, 0);
            double rootVal = Unsafe.Add(ref tRef, rootIdx);
            for (int i = k; i < n; i++)
            {
                double vi = Unsafe.Add(ref tRef, i);
                if (!IsBetterTopK(vi, i, rootVal, rootIdx)) continue;
                Unsafe.Add(ref hRef, 0) = i;
                int cur = 0;
                while (true)
                {
                    int left = (cur << 1) + 1;
                    if (left >= k) break;
                    int worst = cur;
                    int wIdx = Unsafe.Add(ref hRef, worst);
                    int lIdx = Unsafe.Add(ref hRef, left);
                    if (IsBetterTopK(Unsafe.Add(ref tRef, wIdx), wIdx, Unsafe.Add(ref tRef, lIdx), lIdx))
                    {
                        worst = left;
                        wIdx = lIdx;
                    }

                    int right = left + 1;
                    if (right < k)
                    {
                        int rIdx = Unsafe.Add(ref hRef, right);
                        if (IsBetterTopK(Unsafe.Add(ref tRef, wIdx), wIdx, Unsafe.Add(ref tRef, rIdx), rIdx))
                        {
                            worst = right;
                            wIdx = rIdx;
                        }
                    }

                    if (worst == cur) break;
                    Unsafe.Add(ref hRef, worst) = Unsafe.Add(ref hRef, cur);
                    Unsafe.Add(ref hRef, cur) = wIdx;
                    cur = worst;
                }

                rootIdx = Unsafe.Add(ref hRef, 0);
                rootVal = Unsafe.Add(ref tRef, rootIdx);
            }

            double tMax = double.NegativeInfinity;
            double sMax = double.NegativeInfinity;
            for (int i = 0; i < k; i++)
            {
                int idx = Unsafe.Add(ref hRef, i);
                double tv = Unsafe.Add(ref tRef, idx);
                double sv = Unsafe.Add(ref sRef, idx);
                if (tv > tMax) tMax = tv;
                if (sv > sMax) sMax = sv;
            }

            double tSum = 0.0;
            double sSum = 0.0;
            for (int i = 0; i < k; i++)
            {
                int idx = Unsafe.Add(ref hRef, i);
                tSum += Math.Exp(Unsafe.Add(ref tRef, idx) - tMax);
                sSum += Math.Exp(Unsafe.Add(ref sRef, idx) - sMax);
            }

            double logTSum = Math.Log(tSum);
            double logSSum = Math.Log(sSum);
            double kl = 0.0;
            for (int i = 0; i < k; i++)
            {
                int idx = Unsafe.Add(ref hRef, i);
                double logP = Unsafe.Add(ref tRef, idx) - tMax - logTSum;
                double logQ = Unsafe.Add(ref sRef, idx) - sMax - logSSum;
                kl += Math.Exp(logP) * (logP - logQ);
            }

            return Math.Max(0.0, kl);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(heap);
        }
    }
}

/// <summary>
/// An invertible n x n block transform P (applied to rows as W P) together with its inverse, both row-major.
/// </summary>
internal sealed class BlockTransform
{
    internal BlockTransform(double[] forward, double[] inverse, int size)
    {
        ForwardFlat = forward;
        InverseFlat = inverse;
        Size = size;
    }

    /// <summary>P, row-major.</summary>
    internal double[] ForwardFlat { get; }

    /// <summary>P^-1, row-major.</summary>
    internal double[] InverseFlat { get; }

    internal int Size { get; }

    internal static BlockTransform Identity(int n) =>
        new(TransformQuantizationHelper.IdentityFlat(n), TransformQuantizationHelper.IdentityFlat(n), n);
}
