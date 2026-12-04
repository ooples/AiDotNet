using AiDotNet.Tensors.Engines;

namespace AiDotNet.Deployment.Optimization.Quantization.Strategies;

/// <summary>Settings for one run of <see cref="GptqBlockCoder"/>.</summary>
internal sealed class GptqCoderOptions
{
    /// <summary>Bits per weight.</summary>
    internal int Bits { get; set; } = 4;

    /// <summary>Columns per quantization group; 0 or a value &gt;= the column count gives one group per row.</summary>
    internal int GroupSize { get; set; } = 128;

    /// <summary>Symmetric (zero = 0) or asymmetric (min/max with integer zero point) grids.</summary>
    internal bool Symmetric { get; set; } = true;

    /// <summary>Process columns in descending order of the Hessian diagonal.</summary>
    internal bool ActOrder { get; set; }

    /// <summary>Damping added to the Hessian diagonal, as a fraction of its mean.</summary>
    internal double DampPercent { get; set; } = 0.01;

    /// <summary>Lazy-batch block size B. A value &gt;= the column count gives the unblocked algorithm.</summary>
    internal int BlockSize { get; set; } = GptqBlockCoder.DefaultBlockSize;

    /// <summary>
    /// When a full Hessian is supplied, zero the weight columns whose input never fires (diag H == 0).
    /// </summary>
    internal bool ZeroDeadColumns { get; set; } = true;
}

/// <summary>Result of <see cref="GptqBlockCoder.Quantize"/>: integer codes, group scales/zeros and the dequantized weights.</summary>
internal sealed class GptqCodes
{
    internal GptqCodes(int rows, int cols, int groupCount, int[] codes, double[] scales, double[] zeros,
        int[] groupIndex, double[] dequantized, int[] permutation)
    {
        Rows = rows;
        Cols = cols;
        GroupCount = groupCount;
        Codes = codes;
        Scales = scales;
        Zeros = zeros;
        GroupIndex = groupIndex;
        Dequantized = dequantized;
        Permutation = permutation;
    }

    internal int Rows { get; }

    internal int Cols { get; }

    internal int GroupCount { get; }

    /// <summary>Integer codes, row-major [rows, cols] in the original column order.</summary>
    internal int[] Codes { get; }

    /// <summary>Scales, row-major [rows, groupCount].</summary>
    internal double[] Scales { get; }

    /// <summary>Zero points, row-major [rows, groupCount].</summary>
    internal double[] Zeros { get; }

    /// <summary>Group of each original column.</summary>
    internal int[] GroupIndex { get; }

    /// <summary>Dequantized weights, row-major [rows, cols] in the original column order.</summary>
    internal double[] Dequantized { get; }

    /// <summary>Processing order: position p handled original column Permutation[p].</summary>
    internal int[] Permutation { get; }

    /// <summary>Reconstructs weights from the stored codes, scales and zeros: (code - zero) * scale.</summary>
    internal double[] Decode()
    {
        var result = new double[Rows * Cols];
        for (int r = 0; r < Rows; r++)
        {
            int rowBase = r * Cols;
            int groupBase = r * GroupCount;
            for (int c = 0; c < Cols; c++)
            {
                int g = groupBase + GroupIndex[c];
                result[rowBase + c] = (Codes[rowBase + c] - Zeros[g]) * Scales[g];
            }
        }
        return result;
    }
}

/// <summary>
/// GPTQ for one weight matrix W [rows, cols] with Hessian H = 2 X^T X over its input columns, using the lazy-batch
/// block update and the Cholesky reformulation.
/// </summary>
/// <remarks>
/// <para>Steps: dead columns (diag H == 0) get diag 1 and (for a full Hessian) a zeroed weight column; optional
/// act-order permutation by diag H; damping H += dampPercent * mean(diag H) * I; U = upper Cholesky factor of H^-1.
/// Columns are processed in blocks of B: inside a block each column is quantized, its scaled error
/// e = (w - q) / U[i,i] is propagated to the rest of the block with a rank-1 update, and after the block the remaining
/// columns receive one matrix product W[:, i2:] -= E U[i1:i2, i2:].</para>
/// <para>Group scales/zeros are computed per row when a group's first column is reached, from the error-updated
/// weights of the whole group (including updates still pending from the current block), rounded to fp16 precision
/// and clamped at 1e-12. Working precision is double. With a diagonal Hessian the off-diagonal terms of U vanish, so
/// no error is propagated and the method reduces to grouped round-to-nearest (with act-order grouping).</para>
/// <para><b>Reference:</b> Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained
/// Transformers", arXiv:2210.17323 (2022), Section 3.</para>
/// </remarks>
internal static class GptqBlockCoder
{
    internal const int DefaultBlockSize = 128;
    private const double ScaleEpsilon = 1e-12;

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Quantizes W (row-major [rows, cols]). Supply either a full Hessian (row-major [cols, cols]) or its diagonal;
    /// with neither, the identity is used.
    /// </summary>
    internal static GptqCodes Quantize(
        double[] weights, int rows, int cols, double[]? fullHessian, double[]? diagonalHessian, GptqCoderOptions options)
    {
        if (weights.Length != rows * cols) throw new ArgumentException("weights must have rows * cols entries.", nameof(weights));
        if (fullHessian is not null && fullHessian.Length != cols * cols)
            throw new ArgumentException("fullHessian must be cols x cols.", nameof(fullHessian));
        if (diagonalHessian is not null && diagonalHessian.Length != cols)
            throw new ArgumentException("diagonalHessian must have cols entries.", nameof(diagonalHessian));

        bool full = fullHessian is not null;
        int bits = Math.Max(1, Math.Min(options.Bits, 16));
        double qMin = options.Symmetric ? -(1L << (bits - 1)) : 0;
        double qMax = options.Symmetric ? (1L << (bits - 1)) - 1 : (1L << bits) - 1;
        double symDivisor = Math.Max(1.0, (1L << (bits - 1)) - 1);
        int groupSize = options.GroupSize <= 0 || options.GroupSize >= cols ? cols : options.GroupSize;
        int groupCount = Math.Max(1, (cols + groupSize - 1) / groupSize);
        int blockSize = Math.Max(1, options.BlockSize);

        // Column-major working copy: column c occupies wt[c * rows .. c * rows + rows).
        var wt = new double[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            int src = r * cols;
            for (int c = 0; c < cols; c++) wt[c * rows + r] = weights[src + c];
        }

        // Hessian (copied) and its diagonal.
        double[]? h = full && fullHessian is not null ? (double[])fullHessian.Clone() : null;
        var diag = new double[cols];
        for (int c = 0; c < cols; c++)
        {
            diag[c] = h is not null ? h[c * cols + c] : diagonalHessian is not null ? diagonalHessian[c] : 1.0;
        }

        for (int c = 0; c < cols; c++)
        {
            if (diag[c] == 0)
            {
                diag[c] = 1.0;
                if (h is not null)
                {
                    h[c * cols + c] = 1.0;
                    if (options.ZeroDeadColumns) Array.Clear(wt, c * rows, rows);
                }
            }
        }

        // Act-order permutation (stable, descending diag H).
        var perm = Enumerable.Range(0, cols).ToArray();
        if (options.ActOrder)
        {
            perm = perm.OrderByDescending(c => diag[c]).ThenBy(c => c).ToArray();
            wt = PermuteColumns(wt, rows, perm);
            diag = perm.Select(c => diag[c]).ToArray();
            if (h is not null) h = PermuteSymmetric(h, cols, perm);
        }

        // Damping.
        double damp = Math.Max(0, options.DampPercent) * diag.Average();
        for (int c = 0; c < cols; c++)
        {
            diag[c] += damp;
            if (h is not null) h[c * cols + c] += damp;
        }

        // U = upper Cholesky factor of H^-1 (full), or diag(1 / sqrt(diag H)) (diagonal).
        double[]? u = h is not null ? UpperCholeskyOfInverse(h, cols) : null;
        var uDiag = new double[cols];
        for (int c = 0; c < cols; c++) uDiag[c] = u is not null ? u[c * cols + c] : 1.0 / Math.Sqrt(diag[c]);

        var codesPermuted = new int[rows * cols];      // column-major, permuted order
        var dequantPermuted = new double[rows * cols]; // column-major, permuted order
        var scales = new double[rows * groupCount];
        var zeros = new double[rows * groupCount];
        var groupScale = new double[rows];
        var groupZero = new double[rows];
        var groupValues = new double[rows * groupSize];

        for (int i1 = 0; i1 < cols; i1 += blockSize)
        {
            int i2 = Math.Min(i1 + blockSize, cols);
            int count = i2 - i1;
            var err = new double[count * rows]; // row k = scaled error of column i1 + k

            for (int i = 0; i < count; i++)
            {
                int p = i1 + i;
                if (p % groupSize == 0)
                {
                    int g = p / groupSize;
                    int gEnd = Math.Min(p + groupSize, cols);
                    GatherGroup(wt, rows, cols, u, err, i1, i, i2, p, gEnd, groupValues);
                    ComputeGroupParameters(groupValues, rows, gEnd - p, options.Symmetric, symDivisor, qMax, groupScale, groupZero);
                    for (int r = 0; r < rows; r++)
                    {
                        scales[r * groupCount + g] = groupScale[r];
                        zeros[r * groupCount + g] = groupZero[r];
                    }
                }

                int colBase = p * rows;
                int errBase = i * rows;
                double d = uDiag[p];
                for (int r = 0; r < rows; r++)
                {
                    double w = wt[colBase + r];
                    double code = Math.Round(w / groupScale[r]) + groupZero[r];
                    if (code < qMin) code = qMin;
                    else if (code > qMax) code = qMax;
                    double q = (code - groupZero[r]) * groupScale[r];
                    codesPermuted[colBase + r] = (int)code;
                    dequantPermuted[colBase + r] = q;
                    err[errBase + r] = (w - q) / d;
                }

                // Rank-1 update of the rest of the block: W[:, j] -= U[p, j] * e.
                if (u is not null)
                {
                    for (int j = p + 1; j < i2; j++)
                    {
                        double coef = u[p * cols + j];
                        if (coef == 0) continue;
                        Axpy(wt, j * rows, err, errBase, -coef, rows);
                    }
                }
            }

            // Lazy batch update of the remaining columns: W[:, i2:] -= E U[i1:i2, i2:].
            if (u is not null && i2 < cols)
            {
                int rem = cols - i2;
                // (U[i1:i2, i2:])^T as [rem, count] times E as [count, rows] gives the update in column-major layout.
                var ut = new double[rem * count];
                for (int k = 0; k < count; k++)
                {
                    int uRow = (i1 + k) * cols;
                    for (int j = 0; j < rem; j++) ut[j * count + k] = u[uRow + i2 + j];
                }

                var update = MatMul(ut, rem, count, err, rows);
                int offset = i2 * rows;
                for (int x = 0; x < update.Length; x++) wt[offset + x] -= update[x];
            }
        }

        // Back to original column order, row-major.
        var codes = new int[rows * cols];
        var dequantized = new double[rows * cols];
        var groupIndex = new int[cols];
        for (int p = 0; p < cols; p++)
        {
            int c = perm[p];
            groupIndex[c] = p / groupSize;
            int colBase = p * rows;
            for (int r = 0; r < rows; r++)
            {
                codes[r * cols + c] = codesPermuted[colBase + r];
                dequantized[r * cols + c] = dequantPermuted[colBase + r];
            }
        }

        return new GptqCodes(rows, cols, groupCount, codes, scales, zeros, groupIndex, dequantized, perm);
    }

    /// <summary>
    /// Collects the current (error-updated) values of group columns [p, gEnd) into <paramref name="values"/>
    /// (column-major, rows per column). Columns at or past the block end still owe the current block's pending update
    /// sum_k E[k] U[i1 + k, c] for the k columns already quantized, which is applied here.
    /// </summary>
    private static void GatherGroup(double[] wt, int rows, int cols, double[]? u, double[] err,
        int i1, int quantizedInBlock, int i2, int p, int gEnd, double[] values)
    {
        for (int c = p; c < gEnd; c++)
        {
            int dst = (c - p) * rows;
            Array.Copy(wt, c * rows, values, dst, rows);
            if (u is null || c < i2) continue;
            for (int k = 0; k < quantizedInBlock; k++)
            {
                double coef = u[(i1 + k) * cols + c];
                if (coef == 0) continue;
                Axpy(values, dst, err, k * rows, -coef, rows);
            }
        }
    }

    /// <summary>Per-row scale and zero for a group of columns (column-major values).</summary>
    private static void ComputeGroupParameters(double[] values, int rows, int width, bool symmetric,
        double symDivisor, double qMax, double[] scale, double[] zero)
    {
        for (int r = 0; r < rows; r++)
        {
            double min = 0, max = 0;
            for (int c = 0; c < width; c++)
            {
                double v = values[c * rows + r];
                if (v < min) min = v;
                if (v > max) max = v;
            }

            double s;
            double z;
            if (symmetric)
            {
                s = RoundToHalfPrecision(Math.Max(Math.Abs(min), Math.Abs(max)) / symDivisor);
                s = Math.Max(s, ScaleEpsilon);
                z = 0;
            }
            else
            {
                s = RoundToHalfPrecision((max - min) / qMax);
                s = Math.Max(s, ScaleEpsilon);
                z = Math.Round(-min / s);
                if (z < 0) z = 0;
                else if (z > qMax) z = qMax;
            }

            scale[r] = s;
            zero[r] = z;
        }
    }

    /// <summary>Rounds a non-negative value to the nearest IEEE fp16 value (round half to even; saturates at 65504).</summary>
    internal static double RoundToHalfPrecision(double value)
    {
        if (double.IsNaN(value) || value <= 0) return value <= 0 ? 0 : value;
        const double maxHalf = 65504.0;
        if (value >= maxHalf) return maxHalf;

        // Spacing of fp16 values around `value`: 2^(e - 10) for normals (e = floor(log2 value)), 2^-24 for subnormals.
        int e = (int)Math.Floor(Math.Log(value, 2));
        if (Math.Pow(2, e) > value) e--;
        else if (Math.Pow(2, e + 1) <= value) e++;
        double ulp = e < -14 ? Math.Pow(2, -24) : Math.Pow(2, e - 10);
        double steps = value / ulp;
        double rounded = Math.Round(steps, MidpointRounding.ToEven) * ulp;
        return Math.Min(rounded, maxHalf);
    }

    /// <summary>y[yOff..] += a * x[xOff..] over n contiguous entries.</summary>
    private static void Axpy(double[] y, int yOff, double[] x, int xOff, double a, int n)
    {
        var ys = y.AsSpan(yOff, n);
        var xs = x.AsSpan(xOff, n);
        for (int i = 0; i < ys.Length; i++) ys[i] += a * xs[i];
    }

    private static double[] MatMul(double[] a, int rows, int inner, double[] b, int cols) =>
        TransformQuantizationHelper.MatMul(a, rows, inner, b, cols);

    private static double[] PermuteColumns(double[] columnMajor, int rows, int[] perm)
    {
        var result = new double[columnMajor.Length];
        for (int p = 0; p < perm.Length; p++) Array.Copy(columnMajor, perm[p] * rows, result, p * rows, rows);
        return result;
    }

    private static double[] PermuteSymmetric(double[] h, int n, int[] perm)
    {
        var result = new double[h.Length];
        for (int i = 0; i < n; i++)
        {
            int src = perm[i] * n;
            int dst = i * n;
            for (int j = 0; j < n; j++) result[dst + j] = h[src + perm[j]];
        }
        return result;
    }

    /// <summary>
    /// Upper Cholesky factor U of H^-1 (H^-1 = U^T U): L = chol(H), H^-1 = L^-T L^-1, U = chol(H^-1)^T.
    /// If H is not numerically positive definite, the damping is increased (x10, up to 6 times).
    /// </summary>
    internal static double[] UpperCholeskyOfInverse(double[] h, int n)
    {
        var work = (double[])h.Clone();
        double meanDiag = 0;
        for (int i = 0; i < n; i++) meanDiag += h[i * n + i];
        meanDiag = n > 0 ? meanDiag / n : 1.0;
        double extra = 1e-6 * Math.Max(meanDiag, 1e-12);

        for (int attempt = 0; attempt < 7; attempt++)
        {
            var l = LowerCholesky(work, n);
            if (l is not null)
            {
                // H^-1 = L^-T L^-1 = M M^T with M = (L^-1)^T.
                var m = InvertLowerTriangularTransposed(l, n);
                var hInv = MatMul(m, n, n, TransformQuantizationHelper.Transpose(m, n), n);
                var l2 = LowerCholesky(hInv, n);
                if (l2 is not null) return TransformQuantizationHelper.Transpose(l2, n);
            }

            work = (double[])h.Clone();
            for (int i = 0; i < n; i++) work[i * n + i] += extra;
            extra *= 10;
        }

        throw new InvalidOperationException("GPTQ Hessian is not positive definite even after additional damping.");
    }

    /// <summary>Lower Cholesky factor (row-major) or null if the matrix is not positive definite.</summary>
    internal static double[]? LowerCholesky(double[] a, int n)
    {
        var l = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            var li = l.AsSpan(i * n, n);
            for (int j = 0; j <= i; j++)
            {
                var lj = l.AsSpan(j * n, n);
                double sum = a[i * n + j];
                for (int k = 0; k < j; k++) sum -= li[k] * lj[k];
                if (i == j)
                {
                    if (!(sum > 0)) return null;
                    li[i] = Math.Sqrt(sum);
                }
                else
                {
                    li[j] = sum / lj[j];
                }
            }
        }
        return l;
    }

    /// <summary>
    /// Transpose of the inverse of a lower-triangular matrix, (L^-1)^T (row-major), by forward substitution. Row j of
    /// the result holds column j of L^-1, so the inner products run over contiguous memory.
    /// </summary>
    private static double[] InvertLowerTriangularTransposed(double[] l, int n)
    {
        var invT = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            var li = l.AsSpan(i * n, n);
            double pivot = li[i];
            for (int j = 0; j < i; j++)
            {
                // (L^-1)[i, j] = -(sum_{k=j}^{i-1} L[i,k] (L^-1)[k,j]) / L[i,i]
                var rowJ = invT.AsSpan(j * n, n);
                double sum = 0;
                for (int k = j; k < i; k++) sum += li[k] * rowJ[k];
                rowJ[i] = -sum / pivot;
            }
            invT[i * n + i] = 1.0 / pivot;
        }
        return invT;
    }
}
