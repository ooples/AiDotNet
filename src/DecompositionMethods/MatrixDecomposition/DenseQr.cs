using AiDotNet.Tensors.Engines.BlasManaged;
using VectorD = System.Numerics.Vector<double>;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Householder QR factorization of a dense matrix in double precision, with optional column pivoting.
/// </summary>
/// <remarks>
/// <para>
/// The method and the signs of LAPACK's geqrf and geqp3 (Golub and Van Loan, Matrix Computations, 5.2 and
/// 5.4; Quintana-Orti, Sun and Bischof, "A BLAS-3 version of the QR factorization with column pivoting",
/// SIAM J. Sci. Comput. 19(5), 1998). A column that has no entries below the diagonal is left as it is, so
/// the last diagonal entry of a square matrix keeps its sign.
/// </para>
/// <para>
/// Matrices are stored by column. Reflections are collected in blocks, and the rest of the matrix is
/// updated by one matrix product per block.
/// </para>
/// </remarks>
internal sealed class DenseQr
{
    private const int BlockSize = 32;

    // Outside this range the square of an entry may leave the range of double.
    private const double SafeSmall = 1e-120;
    private const double SafeLarge = 1e120;

    private readonly double[] _a;
    private readonly double[] _tau;
    private readonly int _m;
    private readonly int _n;
    private readonly double _scale = 1.0;

    /// <summary>
    /// Factors a matrix: A[:, Permutation] = Q R.
    /// </summary>
    /// <param name="a">The m x n matrix by column. It is overwritten and kept.</param>
    /// <param name="m">The number of rows.</param>
    /// <param name="n">The number of columns.</param>
    /// <param name="pivoting">True to take the column with the largest remaining norm at every step.</param>
    /// <exception cref="ArgumentException">Thrown when the matrix holds NaN or infinity.</exception>
    internal DenseQr(double[] a, int m, int n, bool pivoting)
    {
        _a = a;
        _m = m;
        _n = n;
        Count = Math.Min(m, n);
        _tau = new double[Count];
        Permutation = new int[n];
        for (int j = 0; j < n; j++)
        {
            Permutation[j] = j;
        }

        double largest = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double size = Math.Abs(a[i]);
            if (!(size <= double.MaxValue))
            {
                throw new ArgumentException("The QR decomposition needs a matrix without NaN or infinite entries.", nameof(a));
            }

            largest = Math.Max(largest, size);
        }

        if (largest != 0.0 && (largest > SafeLarge || largest < SafeSmall))
        {
            // A power of two, so the scaling is exact.
            _scale = Math.Pow(2.0, Math.Max(-1000.0, Math.Floor(Math.Log(largest, 2.0))));
            for (int i = 0; i < a.Length; i++)
            {
                a[i] /= _scale;
            }
        }

        if (pivoting)
        {
            FactorPivoted();
        }
        else
        {
            Factor();
        }
    }

    /// <summary>The number of rows of the reduced R.</summary>
    internal int Count { get; }

    /// <summary>Column j of the factored matrix is column Permutation[j] of A.</summary>
    internal int[] Permutation { get; }

    /// <summary>The first rows of R, by column.</summary>
    internal double[] UpperFactor(int rows)
    {
        var r = new double[rows * _n];
        for (int j = 0; j < _n; j++)
        {
            for (int i = 0; i <= Math.Min(j, Count - 1); i++)
            {
                r[j * rows + i] = _a[j * _m + i] * _scale;
            }
        }

        return r;
    }

    /// <summary>The first columns of Q, by column.</summary>
    internal double[] OrthogonalFactor(int columns)
    {
        var q = new double[_m * columns];
        for (int j = 0; j < columns; j++)
        {
            q[j * _m + j] = 1.0;
        }

        for (int first = (Count - 1) / BlockSize * BlockSize; first >= 0 && Count > 0; first -= BlockSize)
        {
            // Columns before this block are still columns of the identity, which the block does not change.
            int size = Math.Min(BlockSize, Count - first);
            ApplyBlock(first, size, q, first * _m, columns - first, transposed: false);
        }

        return q;
    }

    /// <summary>x becomes Q^T x.</summary>
    internal void ApplyTransposed(double[] x)
    {
        for (int k = 0; k < Count; k++)
        {
            ApplyReflector(k, x, k);
        }
    }

    /// <summary>x becomes Q x.</summary>
    internal void Apply(double[] x)
    {
        for (int k = Count - 1; k >= 0; k--)
        {
            ApplyReflector(k, x, k);
        }
    }

    /// <summary>
    /// The number of diagonal entries of R larger than the tolerance times the first one. It is the rank
    /// of the matrix when the factorization is pivoted.
    /// </summary>
    internal int CountPivots(double relativeTolerance)
    {
        int rank = 0;
        while (rank < Count && Math.Abs(_a[rank * _m + rank]) > relativeTolerance * Math.Abs(_a[0]))
        {
            rank++;
        }

        return rank;
    }

    /// <summary>Solves R x = y for the leading rows and columns of R; y is replaced by x.</summary>
    internal void SolveUpper(double[] y, int order)
    {
        for (int j = order - 1; j >= 0; j--)
        {
            y[j] /= _a[j * _m + j] * _scale;
            AddScaled(-y[j] * _scale, _a, j * _m, y, 0, j);
        }
    }

    /// <summary>Solves R^T x = y for the leading rows and columns of R; y is replaced by x.</summary>
    internal void SolveUpperTransposed(double[] y, int order)
    {
        for (int j = 0; j < order; j++)
        {
            y[j] = (y[j] - Dot(_a, j * _m, y, 0, j) * _scale) / (_a[j * _m + j] * _scale);
        }
    }

    private void ApplyReflector(int k, double[] x, int offset)
    {
        if (_tau[k] == 0.0)
        {
            return;
        }

        int below = _m - k - 1;
        double dot = x[offset] + Dot(_a, k * _m + k + 1, x, offset + 1, below);
        x[offset] -= _tau[k] * dot;
        AddScaled(-_tau[k] * dot, _a, k * _m + k + 1, x, offset + 1, below);
    }

    private void Factor()
    {
        for (int first = 0; first < Count; first += BlockSize)
        {
            int size = Math.Min(BlockSize, Count - first);
            int end = first + size;
            for (int k = first; k < end; k++)
            {
                (_a[k * _m + k], _tau[k]) = MakeReflector(k * _m + k, _m - k);
                for (int j = k + 1; j < end; j++)
                {
                    ApplyReflector(k, _a, j * _m + k);
                }
            }

            ApplyBlock(first, size, _a, end * _m, _n - end, transposed: true);
        }
    }

    /// <summary>
    /// Within a block only the pivot column and the pivot row are updated; f collects the products of the
    /// matrix with the reflections, so the rest is updated once per block.
    /// </summary>
    private void FactorPivoted()
    {
        int m = _m;
        int n = _n;
        double[] a = _a;
        var norms = new double[n];
        var reference = new double[n];
        for (int j = 0; j < n; j++)
        {
            norms[j] = reference[j] = Norm(a, j * m, m);
        }

        var f = new double[n * BlockSize];
        var alongV = new double[BlockSize];
        var stale = new bool[n];
        int first = 0;
        while (first < Count)
        {
            int size = Math.Min(BlockSize, Count - first);
            int done = 0;
            bool anyStale = false;
            for (; done < size && !anyStale; done++)
            {
                int k = first + done;
                int pivot = k;
                for (int j = k + 1; j < n; j++)
                {
                    if (norms[j] > norms[pivot])
                    {
                        pivot = j;
                    }
                }

                if (pivot != k)
                {
                    Exchange(k, pivot, f, done);
                    norms[pivot] = norms[k];
                    reference[pivot] = reference[k];
                }

                for (int p = 0; p < done; p++)
                {
                    AddScaled(-f[p * n + k], a, (first + p) * m + k, a, k * m + k, m - k);
                }

                (double diagonal, double tau) = MakeReflector(k * m + k, m - k);
                _tau[k] = tau;
                a[k * m + k] = 1.0;

                // f_k = tau (A - V F^T)^T v for the remaining columns.
                int rest = n - k - 1;
                int target = done * n + k + 1;
                Array.Clear(f, target, rest);
                if (tau != 0.0)
                {
                    Multiply(1, rest, m - k, a, k * m + k, m, true, a, (k + 1) * m + k, m, false, f, target, 1);
                    for (int p = 0; p < done; p++)
                    {
                        alongV[p] = Dot(a, (first + p) * m + k, a, k * m + k, m - k);
                        AddScaled(-alongV[p], f, p * n + k + 1, f, target, rest);
                    }

                    for (int j = 0; j < rest; j++)
                    {
                        f[target + j] *= tau;
                    }
                }

                for (int j = k + 1; j < n; j++)
                {
                    double entry = a[j * m + k];
                    for (int p = 0; p <= done; p++)
                    {
                        entry -= a[(first + p) * m + k] * f[p * n + j];
                    }

                    a[j * m + k] = entry;
                    if (norms[j] == 0.0)
                    {
                        continue;
                    }

                    // The norm of the rest of column j. When the update would lose digits the block ends
                    // and the norm is computed again.
                    double ratio = Math.Abs(entry) / norms[j];
                    double remaining = Math.Max(0.0, (1.0 + ratio) * (1.0 - ratio));
                    double relative = norms[j] / reference[j];
                    if (remaining * relative * relative <= 1.4901161193847656e-08)
                    {
                        stale[j] = true;
                        anyStale = true;
                    }
                    else
                    {
                        norms[j] *= Math.Sqrt(remaining);
                    }
                }

                // The row of the pivot is finished; the leading 1 of the reflection is implied from here on.
                a[k * m + k] = diagonal;
            }

            int next = first + done;
            if (next < m && next < n)
            {
                var product = new double[(m - next) * (n - next)];
                Multiply(m - next, n - next, done, a, first * m + next, m, false, f, next, n, true, product, 0, m - next);
                for (int j = next; j < n; j++)
                {
                    AddScaled(-1.0, product, (j - next) * (m - next), a, j * m + next, m - next);
                    if (stale[j])
                    {
                        norms[j] = reference[j] = Norm(a, j * m + next, m - next);
                    }
                }
            }

            Array.Clear(stale, 0, n);
            first = next;
        }
    }

    private void Exchange(int x, int y, double[] f, int columns)
    {
        for (int i = 0; i < _m; i++)
        {
            (_a[x * _m + i], _a[y * _m + i]) = (_a[y * _m + i], _a[x * _m + i]);
        }

        for (int p = 0; p < columns; p++)
        {
            (f[p * _n + x], f[p * _n + y]) = (f[p * _n + y], f[p * _n + x]);
        }

        (Permutation[x], Permutation[y]) = (Permutation[y], Permutation[x]);
    }

    /// <summary>
    /// The columns of c, which start at an offset with row 0, are multiplied by the reflections
    /// first..first+size-1, or by their transposed product.
    /// </summary>
    private void ApplyBlock(int first, int size, double[] c, int offset, int columns, bool transposed)
    {
        if (columns == 0)
        {
            return;
        }

        int rows = _m - first;
        var v = new double[rows * size];
        for (int k = 0; k < size; k++)
        {
            v[k * rows + k] = 1.0;
            Array.Copy(_a, (first + k) * _m + first + k + 1, v, k * rows + k + 1, rows - k - 1);
        }

        // The product of the reflections is I - V T V^T with T upper triangular.
        var gram = new double[size * size];
        Multiply(size, size, rows, v, 0, rows, true, v, 0, rows, false, gram, 0, size);
        var t = new double[size * size];
        for (int k = 0; k < size; k++)
        {
            double tau = _tau[first + k];
            t[k * size + k] = tau;
            for (int i = 0; i < k; i++)
            {
                double sum = 0.0;
                for (int p = i; p < k; p++)
                {
                    sum += t[p * size + i] * gram[k * size + p];
                }

                t[k * size + i] = -tau * sum;
            }
        }

        int top = offset + first;
        var w = new double[size * columns];
        Multiply(size, columns, rows, v, 0, rows, true, c, top, _m, false, w, 0, size);
        var tw = new double[size * columns];
        Multiply(size, columns, size, t, 0, size, transposed, w, 0, size, false, tw, 0, size);
        var product = new double[rows * columns];
        Multiply(rows, columns, size, v, 0, rows, false, tw, 0, size, false, product, 0, rows);
        for (int j = 0; j < columns; j++)
        {
            AddScaled(-1.0, product, j * rows, c, top + j * _m, rows);
        }
    }

    /// <summary>
    /// H = I - tau v v^T with v[0] = 1 maps x to (beta, 0, ..., 0). The rest of v replaces the rest of x.
    /// </summary>
    private (double Beta, double Tau) MakeReflector(int offset, int length)
    {
        double alpha = _a[offset];
        double below = Norm(_a, offset + 1, length - 1);
        if (below == 0.0)
        {
            return (alpha, 0.0);
        }

        double large = Math.Max(Math.Abs(alpha), below);
        double small = Math.Min(Math.Abs(alpha), below);
        double norm = large * Math.Sqrt(1.0 + small / large * (small / large));
        double beta = alpha >= 0.0 ? -norm : norm;
        double head = alpha - beta;
        for (int i = 1; i < length; i++)
        {
            _a[offset + i] /= head;
        }

        return (beta, (beta - alpha) / beta);
    }

    /// <summary>C = op(A) op(B), where op(A) is m x k and op(B) is k x n.</summary>
    private static void Multiply(
        int m, int n, int k,
        double[] a, int aOffset, int lda, bool transposeA,
        double[] b, int bOffset, int ldb, bool transposeB,
        double[] c, int cOffset, int ldc)
    {
        if (m == 0 || n == 0 || k == 0)
        {
            return;
        }

        // The kernel works by row: C by column is C^T = op(B)^T op(A)^T by row.
        BlasManaged.Gemm<double>(
            b.AsSpan(bOffset), ldb, transposeB, a.AsSpan(aOffset), lda, transposeA, c.AsSpan(cOffset), ldc, n, m, k);
    }

    private static double Norm(double[] x, int offset, int length)
    {
        double sum = Dot(x, offset, x, offset, length);
        if (sum > SafeSmall && sum < SafeLarge)
        {
            return Math.Sqrt(sum);
        }

        double largest = 0.0;
        for (int i = 0; i < length; i++)
        {
            largest = Math.Max(largest, Math.Abs(x[offset + i]));
        }

        if (largest == 0.0)
        {
            return 0.0;
        }

        sum = 0.0;
        for (int i = 0; i < length; i++)
        {
            double ratio = x[offset + i] / largest;
            sum += ratio * ratio;
        }

        return largest * Math.Sqrt(sum);
    }

    internal static double Dot(double[] x, int xOffset, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        var sum = VectorD.Zero;
        int i = 0;
        for (; i <= length - width; i += width)
        {
            sum += new VectorD(x, xOffset + i) * new VectorD(y, yOffset + i);
        }

        double dot = System.Numerics.Vector.Dot(sum, VectorD.One);
        for (; i < length; i++)
        {
            dot += x[xOffset + i] * y[yOffset + i];
        }

        return dot;
    }

    internal static void AddScaled(double factor, double[] x, int xOffset, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        var scale = new VectorD(factor);
        int i = 0;
        for (; i <= length - width; i += width)
        {
            (new VectorD(y, yOffset + i) + scale * new VectorD(x, xOffset + i)).CopyTo(y, yOffset + i);
        }

        for (; i < length; i++)
        {
            y[yOffset + i] += factor * x[xOffset + i];
        }
    }
}
