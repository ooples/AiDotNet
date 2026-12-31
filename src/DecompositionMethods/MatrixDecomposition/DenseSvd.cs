using System.Threading.Tasks;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// The Golub-Reinsch singular value decomposition of a dense matrix, in double precision.
/// </summary>
/// <remarks>
/// <para>
/// Householder reflections reduce A to an upper bidiagonal matrix, implicitly shifted QR sweeps
/// diagonalize that matrix, and the reflections are then applied to the small orthogonal factors
/// (Golub and Van Loan, Matrix Computations, 8.6; the method of LAPACK's gesvd). A zero on the
/// diagonal of the bidiagonal matrix is chased out by its own rotations (8.6.2), without which the
/// sweeps do not converge for a matrix whose first column is zero.
/// </para>
/// <para>
/// Matrices are stored by column, so every inner loop runs over contiguous memory. The input is
/// divided by its largest absolute value first, so squares neither overflow nor underflow.
/// </para>
/// </remarks>
internal static class DenseSvd
{
    private const double Epsilon = 2.220446049250313e-16;

    // LAPACK's bdsqr allows 6 n^2 inner steps. One value needs two or three sweeps in practice.
    private const int MaxSweepsPerValue = 75;

    /// <summary>
    /// Computes A = U * diag(S) * V^T.
    /// </summary>
    /// <param name="a">The m x n matrix, stored by column. It is overwritten.</param>
    /// <param name="m">The number of rows.</param>
    /// <param name="n">The number of columns.</param>
    /// <param name="full">
    /// True for square U (m x m) and V (n x n); false for min(m, n) columns in each.
    /// </param>
    /// <returns>
    /// U and V stored by column, and the min(m, n) singular values in descending order.
    /// </returns>
    /// <exception cref="ArgumentException">Thrown when the matrix holds NaN or infinity.</exception>
    /// <exception cref="ArithmeticException">Thrown when the sweeps do not converge.</exception>
    internal static (double[] U, double[] S, double[] V) Compute(double[] a, int m, int n, bool full)
    {
        if (m < n)
        {
            var transposed = new double[a.Length];
            for (int j = 0; j < n; j++)
            {
                for (int i = 0; i < m; i++)
                {
                    transposed[i * n + j] = a[j * m + i];
                }
            }

            var (v, values, u) = ComputeTall(transposed, n, m, full);
            return (u, values, v);
        }

        return ComputeTall(a, m, n, full);
    }

    private static (double[] U, double[] S, double[] V) ComputeTall(double[] a, int m, int n, bool full)
    {
        int uColumns = full ? m : n;
        double scale = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double magnitude = Math.Abs(a[i]);
            if (double.IsNaN(magnitude) || double.IsInfinity(magnitude))
            {
                throw new ArgumentException("The singular value decomposition needs finite values; the matrix holds NaN or infinity.");
            }

            scale = Math.Max(scale, magnitude);
        }

        if (scale == 0.0)
        {
            return (Identity(m, uColumns), new double[n], Identity(n, n));
        }

        for (int i = 0; i < a.Length; i++)
        {
            a[i] /= scale;
        }

        var d = new double[n];
        var e = new double[n];
        var tauLeft = new double[n];
        var tauRight = new double[n];
        Bidiagonalize(a, m, n, d, e, tauLeft, tauRight);

        var left = Identity(n, n);
        var right = Identity(n, n);
        Diagonalize(d, e, n, left, right);

        var order = new int[n];
        for (int i = 0; i < n; i++)
        {
            order[i] = i;
        }

        // The index breaks ties, so equal singular values keep their order on every runtime.
        Array.Sort(order, (x, y) => d[x] != d[y] ? d[y].CompareTo(d[x]) : x.CompareTo(y));

        var s = new double[n];
        var uOut = new double[m * uColumns];
        var vOut = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            s[j] = d[order[j]] * scale;
            Array.Copy(left, order[j] * n, uOut, j * m, n);
            Array.Copy(right, order[j] * n, vOut, j * n, n);
        }

        for (int j = n; j < uColumns; j++)
        {
            uOut[j * m + j] = 1.0;
        }

        // U = H_0 H_1 ... H_(n-1) * diag(left, I); reflector k holds rows k..m-1 of column k.
        for (int k = n - 1; k >= 0; k--)
        {
            double tk = tauLeft[k];
            if (tk == 0.0) continue;
            int vOff = k * m + k;
            int len = m - k;
            if (uColumns >= ParallelReflectorThreshold && len >= ParallelReflectorThreshold)
            {
                Parallel.For(0, uColumns, j =>
                {
                    Reflect(a, vOff, tk, uOut, j * m + k, len);
                });
            }
            else
            {
                for (int j = 0; j < uColumns; j++)
                {
                    Reflect(a, vOff, tk, uOut, j * m + k, len);
                }
            }
        }

        // V = G_0 G_1 ... G_(n-3) * right; reflector k was stored in row k, columns k+1..n-1.
        var row = new double[n];
        for (int k = n - 3; k >= 0; k--)
        {
            double tk = tauRight[k];
            if (tk == 0.0) continue;
            int length = n - k - 1;
            for (int j = 0; j < length; j++)
            {
                row[j] = a[(k + 1 + j) * m + k];
            }

            if (n >= ParallelReflectorThreshold && length >= ParallelReflectorThreshold)
            {
                int kCapture = k;
                Parallel.For(0, n, j =>
                {
                    Reflect(row, 0, tk, vOut, j * n + kCapture + 1, length);
                });
            }
            else
            {
                for (int j = 0; j < n; j++)
                {
                    Reflect(row, 0, tk, vOut, j * n + k + 1, length);
                }
            }
        }

        return (uOut, s, vOut);
    }

    /// <summary>
    /// Replaces a tall column-major sketch by the thin Q from its Householder QR. A zero residual
    /// gives the identity reflector, completing the basis even for a rank-deficient sketch.
    /// </summary>
    internal static void Orthonormalize(double[] a, int m, int n)
    {
        if (n > m) throw new ArgumentException("The sketch must have at least as many rows as columns.", nameof(n));
        var tau = new double[n];
        for (int k = 0; k < n; k++)
        {
            int offset = k * m + k;
            tau[k] = MakeReflector(a, offset, m - k).Tau;
            for (int j = k + 1; j < n; j++)
                Reflect(a, offset, tau[k], a, j * m + k, m - k);
        }

        // Form H_0 ... H_(n-1) I[:, :n] in place. After applying H_k to the later columns
        // we can replace its stored vector with H_k e_k = e_k - tau_k v_k.
        for (int k = n - 1; k >= 0; k--)
        {
            int offset = k * m + k;
            for (int j = k + 1; j < n; j++)
                Reflect(a, offset, tau[k], a, j * m + k, m - k);
            Array.Clear(a, k * m, k);
            a[offset] = 1.0 - tau[k];
            for (int i = offset + 1; i < (k + 1) * m; i++)
                a[i] *= -tau[k];
        }
    }

    /// <summary>
    /// Reduces A to upper bidiagonal form; the reflectors replace the entries they eliminate.
    /// </summary>
    private static void Bidiagonalize(double[] a, int m, int n, double[] d, double[] e, double[] tauLeft, double[] tauRight)
    {
        var row = new double[n];
        var work = new double[m];
        for (int k = 0; k < n; k++)
        {
            (d[k], tauLeft[k]) = MakeReflector(a, k * m + k, m - k);
            double tkLeft = tauLeft[k];
            if (tkLeft != 0.0)
            {
                int remCols = n - (k + 1);
                int len = m - k;
                if (remCols >= ParallelReflectorThreshold && len >= ParallelReflectorThreshold)
                {
                    int kCapture = k;
                    int vOff = k * m + k;
                    Parallel.For(k + 1, n, j =>
                    {
                        Reflect(a, vOff, tkLeft, a, j * m + kCapture, len);
                    });
                }
                else
                {
                    for (int j = k + 1; j < n; j++)
                    {
                        Reflect(a, k * m + k, tkLeft, a, j * m + k, len);
                    }
                }
            }

            int length = n - k - 1;
            if (length == 0)
            {
                continue;
            }

            for (int j = 0; j < length; j++)
            {
                row[j] = a[(k + 1 + j) * m + k];
            }

            if (length == 1)
            {
                e[k] = row[0];
                continue;
            }

            (e[k], tauRight[k]) = MakeReflector(row, 0, length);
            if (tauRight[k] != 0.0)
            {
                int rows = m - k - 1;
                Array.Clear(work, 0, rows);
                for (int j = 0; j < length; j++)
                {
                    AddScaled(row[j], a, (k + 1 + j) * m + k + 1, work, 0, rows);
                }

                for (int j = 0; j < length; j++)
                {
                    AddScaled(-tauRight[k] * row[j], work, 0, a, (k + 1 + j) * m + k + 1, rows);
                }
            }

            for (int j = 0; j < length; j++)
            {
                a[(k + 1 + j) * m + k] = row[j];
            }
        }
    }

    private const int ParallelReflectorThreshold = 64;

    /// <summary>
    /// Replaces x by the vector v of H = I - tau v v^T, v[0] = 1, with H x = (beta, 0, ..., 0).
    /// </summary>
    private static (double Beta, double Tau) MakeReflector(double[] x, int offset, int length)
    {
        double alpha = x[offset];
        double largest = 0.0;
        for (int i = 1; i < length; i++)
        {
            largest = Math.Max(largest, Math.Abs(x[offset + i]));
        }

        if (largest == 0.0)
        {
            x[offset] = 1.0;
            return (alpha, 0.0);
        }

        // Dividing by the largest entry keeps the sum of squares inside the range of double.
        largest = Math.Max(largest, Math.Abs(alpha));
        double sum = 0.0;
        for (int i = 0; i < length; i++)
        {
            double ratio = x[offset + i] / largest;
            sum += ratio * ratio;
        }

        // Build the reflector entirely in scaled coordinates: a trailing residual can be
        // subnormal even when the original matrix's largest entry is one.
        double scaledAlpha = alpha / largest;
        double beta = alpha >= 0.0 ? -Math.Sqrt(sum) : Math.Sqrt(sum);
        double head = scaledAlpha - beta;
        for (int i = 1; i < length; i++)
        {
            x[offset + i] = (x[offset + i] / largest) / head;
        }

        x[offset] = 1.0;
        return (beta * largest, (beta - scaledAlpha) / beta);
    }

    /// <summary>
    /// Diagonalizes the bidiagonal matrix with diagonal d and superdiagonal e.
    /// </summary>
    private static void Diagonalize(double[] d, double[] e, int n, double[] left, double[] right)
    {
        // The scaled matrix has entries of at most 1, so this only absorbs denormal leftovers.
        const double tiny = 1e-290;
        int end = n - 1;
        int sweeps = 0;
        while (end > 0)
        {
            int start = end;
            while (start > 0)
            {
                if (Math.Abs(e[start - 1]) <= tiny + Epsilon * (Math.Abs(d[start - 1]) + Math.Abs(d[start])))
                {
                    e[start - 1] = 0.0;
                    break;
                }

                start--;
            }

            if (start == end)
            {
                end--;
                sweeps = 0;
                continue;
            }

            if (++sweeps > MaxSweepsPerValue)
            {
                throw new ArithmeticException(
                    $"The singular value decomposition did not converge: value {end} of {n} needed more than {MaxSweepsPerValue} sweeps.");
            }

            double blockNorm = 0.0;
            for (int i = start; i <= end; i++)
            {
                blockNorm = Math.Max(blockNorm, Math.Max(Math.Abs(d[i]), i < end ? Math.Abs(e[i]) : 0.0));
            }

            int zero = -1;
            for (int i = end; i >= start; i--)
            {
                if (Math.Abs(d[i]) <= tiny + Epsilon * blockNorm)
                {
                    d[i] = 0.0;
                    zero = i;
                    break;
                }
            }

            if (zero == end)
            {
                ChaseColumn(d, e, start, end, n, right);
            }
            else if (zero >= 0)
            {
                ChaseRow(d, e, zero, end, n, left);
            }
            else
            {
                Sweep(d, e, start, end, n, left, right);
            }
        }

        for (int i = 0; i < n; i++)
        {
            if (d[i] < 0.0)
            {
                d[i] = -d[i];
                for (int r = 0; r < n; r++)
                {
                    right[i * n + r] = -right[i * n + r];
                }
            }
        }
    }

    /// <summary>
    /// d[end] is zero: rotations of column end with columns end-1..start empty that column.
    /// </summary>
    private static void ChaseColumn(double[] d, double[] e, int start, int end, int n, double[] right)
    {
        double f = e[end - 1];
        e[end - 1] = 0.0;
        for (int j = end - 1; j >= start; j--)
        {
            var (c, s, r) = Rotation(d[j], f);
            d[j] = r;
            if (j > start)
            {
                f = -s * e[j - 1];
                e[j - 1] *= c;
            }

            Rotate(right, j * n, end * n, c, s, n);
        }
    }

    /// <summary>
    /// d[zero] is zero: rotations of row zero with rows zero+1..end empty that row.
    /// </summary>
    private static void ChaseRow(double[] d, double[] e, int zero, int end, int n, double[] left)
    {
        double f = e[zero];
        e[zero] = 0.0;
        for (int j = zero + 1; j <= end; j++)
        {
            var (c, s, r) = Rotation(d[j], f);
            d[j] = r;
            if (j < end)
            {
                f = -s * e[j];
                e[j] *= c;
            }

            Rotate(left, j * n, zero * n, c, s, n);
        }
    }

    /// <summary>
    /// One implicitly shifted QR sweep over the unreduced block start..end.
    /// </summary>
    private static void Sweep(double[] d, double[] e, int start, int end, int n, double[] left, double[] right)
    {
        // The shift is the eigenvalue of the trailing 2 x 2 block of B^T B nearest its last entry.
        double scale = Math.Max(
            Math.Max(Math.Max(Math.Abs(d[end]), Math.Abs(d[end - 1])), Math.Abs(e[end - 1])),
            Math.Max(Math.Abs(d[start]), Math.Abs(e[start])));
        double last = d[end] / scale;
        double previous = d[end - 1] / scale;
        double between = e[end - 1] / scale;
        double first = d[start] / scale;
        double next = e[start] / scale;
        double b = ((previous + last) * (previous - last) + between * between) / 2.0;
        double product = last * between;
        double c0 = product * product;
        double shift = 0.0;
        if (b != 0.0 || c0 != 0.0)
        {
            shift = Math.Sqrt(b * b + c0);
            if (b < 0.0)
            {
                shift = -shift;
            }

            shift = c0 / (b + shift);
        }

        double f = (first + last) * (first - last) + shift;
        double g = first * next;
        for (int k = start; k < end; k++)
        {
            var (c, s, r) = Rotation(f, g);
            if (k > start)
            {
                e[k - 1] = r;
            }

            f = c * d[k] + s * e[k];
            e[k] = c * e[k] - s * d[k];
            g = s * d[k + 1];
            d[k + 1] *= c;
            Rotate(right, k * n, (k + 1) * n, c, s, n);

            (c, s, r) = Rotation(f, g);
            d[k] = r;
            f = c * e[k] + s * d[k + 1];
            d[k + 1] = c * d[k + 1] - s * e[k];
            if (k < end - 1)
            {
                g = s * e[k + 1];
                e[k + 1] *= c;
            }

            Rotate(left, k * n, (k + 1) * n, c, s, n);
        }

        e[end - 1] = f;
    }

    /// <summary>The rotation with c f + s g = r and c g - s f = 0.</summary>
    private static (double C, double S, double R) Rotation(double f, double g)
    {
        if (g == 0.0)
        {
            return (1.0, 0.0, f);
        }

        if (f == 0.0)
        {
            return (0.0, 1.0, g);
        }

        double r;
        if (Math.Abs(f) > Math.Abs(g))
        {
            double t = g / f;
            r = Math.Abs(f) * Math.Sqrt(1.0 + t * t);
        }
        else
        {
            double t = f / g;
            r = Math.Abs(g) * Math.Sqrt(1.0 + t * t);
        }

        return (f / r, g / r, r);
    }

    /// <summary>Columns x and y become c x + s y and c y - s x.</summary>
    private static void Rotate(double[] q, int x, int y, double c, double s, int length)
    {
        int width = System.Numerics.Vector<double>.Count;
        var cosine = new System.Numerics.Vector<double>(c);
        var sine = new System.Numerics.Vector<double>(s);
        int i = 0;
        for (; i <= length - width; i += width)
        {
            var p = new System.Numerics.Vector<double>(q, x + i);
            var r = new System.Numerics.Vector<double>(q, y + i);
            (cosine * p + sine * r).CopyTo(q, x + i);
            (cosine * r - sine * p).CopyTo(q, y + i);
        }

        for (; i < length; i++)
        {
            double p = q[x + i];
            double r = q[y + i];
            q[x + i] = c * p + s * r;
            q[y + i] = c * r - s * p;
        }
    }

    /// <summary>x becomes x - tau (v . x) v.</summary>
    private static void Reflect(double[] v, int vOffset, double tau, double[] x, int xOffset, int length)
    {
        if (tau == 0.0)
        {
            return;
        }

        int width = System.Numerics.Vector<double>.Count;
        var sum = System.Numerics.Vector<double>.Zero;
        int i = 0;
        for (; i <= length - width; i += width)
        {
            sum += new System.Numerics.Vector<double>(v, vOffset + i) * new System.Numerics.Vector<double>(x, xOffset + i);
        }

        double dot = System.Numerics.Vector.Dot(sum, System.Numerics.Vector<double>.One);
        for (; i < length; i++)
        {
            dot += v[vOffset + i] * x[xOffset + i];
        }

        if (dot != 0.0)
        {
            AddScaled(-tau * dot, v, vOffset, x, xOffset, length);
        }
    }

    /// <summary>y becomes y + factor x.</summary>
    private static void AddScaled(double factor, double[] x, int xOffset, double[] y, int yOffset, int length)
    {
        int width = System.Numerics.Vector<double>.Count;
        var scale = new System.Numerics.Vector<double>(factor);
        int i = 0;
        for (; i <= length - width; i += width)
        {
            (new System.Numerics.Vector<double>(y, yOffset + i) + scale * new System.Numerics.Vector<double>(x, xOffset + i))
                .CopyTo(y, yOffset + i);
        }

        for (; i < length; i++)
        {
            y[yOffset + i] += factor * x[xOffset + i];
        }
    }

    private static double[] Identity(int rows, int columns)
    {
        var result = new double[rows * columns];
        for (int i = 0; i < Math.Min(rows, columns); i++)
        {
            result[i * rows + i] = 1.0;
        }

        return result;
    }
}
