using AiDotNet.Exceptions;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// The Hessenberg and real Schur forms of a square matrix, in double precision. Matrices are stored by column.
/// </summary>
internal static class DenseSchur
{
    private const double Epsilon = 1.1102230246251565e-16;
    private const double Precision = 2.0 * Epsilon;
    private const double Smallest = 2.2250738585072014e-308;

    /// <summary>
    /// Reduces A to upper Hessenberg form, A = Q H Q^T, with the signs of LAPACK.
    /// </summary>
    /// <param name="a">The matrix, overwritten with H.</param>
    /// <param name="n">The order of the matrix.</param>
    /// <returns>The orthogonal matrix Q, whose first column is the first unit vector.</returns>
    /// <exception cref="ArgumentException">An entry is NaN or infinite.</exception>
    internal static double[] Hessenberg(double[] a, int n)
    {
        double scale = ScaleToOne(a);
        var q = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            q[i * n + i] = 1.0;
        }

        var tau = new double[Math.Max(n - 2, 0)];
        var work = new double[n];
        for (int k = 0; k < n - 2; k++)
        {
            int row = k + 1;
            int length = n - row;
            int v = k * n + row;
            (double beta, tau[k]) = DenseSvd.MakeReflector(a, v, length);
            if (tau[k] != 0.0)
            {
                a[v] = 1.0;

                // A <- A (I - tau v v^T), then A <- (I - tau v v^T) A.
                Array.Clear(work, 0, n);
                for (int j = 0; j < length; j++)
                {
                    DenseQr.AddScaled(a[v + j], a, (row + j) * n, work, 0, n);
                }

                for (int j = 0; j < length; j++)
                {
                    DenseQr.AddScaled(-tau[k] * a[v + j], work, 0, a, (row + j) * n, n);
                }

                for (int j = row; j < n; j++)
                {
                    double dot = DenseQr.Dot(a, v, a, j * n + row, length);
                    DenseQr.AddScaled(-tau[k] * dot, a, v, a, j * n + row, length);
                }
            }

            a[v] = beta;
        }

        for (int k = n - 3; k >= 0; k--)
        {
            int row = k + 1;
            int length = n - row;
            int v = k * n + row;
            double beta = a[v];
            a[v] = 1.0;
            for (int j = row; j < n && tau[k] != 0.0; j++)
            {
                double dot = DenseQr.Dot(a, v, q, j * n + row, length);
                DenseQr.AddScaled(-tau[k] * dot, a, v, q, j * n + row, length);
            }

            a[v] = beta;
            Array.Clear(a, v + 1, length - 1);
        }

        for (int i = 0; i < a.Length && scale != 1.0; i++)
        {
            a[i] *= scale;
        }

        return q;
    }

    /// <summary>
    /// Reduces a Hessenberg matrix to real Schur form with the double-shift QR iteration.
    /// </summary>
    /// <param name="h">
    /// The Hessenberg matrix, overwritten with the Schur form: upper triangular except for 2x2 diagonal blocks, one for
    /// each pair of complex eigenvalues, that have equal diagonal entries.
    /// </param>
    /// <param name="q">The orthogonal matrix of the Hessenberg form; the rotations are added to it.</param>
    /// <param name="n">The order of the matrix.</param>
    /// <returns>The real and imaginary parts of the eigenvalues, in the order of the diagonal.</returns>
    /// <exception cref="MatrixFactorizationException">The iteration did not converge.</exception>
    internal static (double[] Real, double[] Imaginary) RealSchur(double[] h, double[] q, int n)
    {
        double scale = ScaleToOne(h);
        var real = new double[n];
        var imaginary = new double[n];
        double small = Smallest * (n / Precision);
        int limit = 30 * Math.Max(10, n);
        int end = n - 1;
        while (end >= 0)
        {
            int start = 0;
            bool found = false;
            for (int step = 1; step <= limit && !found; step++)
            {
                start = FindSplit(h, n, end, small);
                if (start > 0)
                {
                    h[(start - 1) * n + start] = 0.0;
                }

                found = start >= end - 1;
                if (!found)
                {
                    DoubleShiftSweep(h, q, n, start, end, step);
                }
            }

            if (!found)
            {
                throw new MatrixFactorizationException(
                    $"The QR iteration for the Schur form did not converge at eigenvalue {end}.");
            }

            if (start == end)
            {
                real[end] = h[end * n + end];
            }
            else
            {
                SplitBlock(h, q, n, end, real, imaginary);
            }

            end = start - 1;
        }

        for (int i = 0; i < h.Length && scale != 1.0; i++)
        {
            h[i] *= scale;
        }

        for (int i = 0; i < n; i++)
        {
            real[i] *= scale;
            imaginary[i] *= scale;
        }

        return (real, imaginary);
    }

    /// <summary>Solves S x = b in place for a matrix S in real Schur form.</summary>
    /// <exception cref="MatrixFactorizationException">S is singular.</exception>
    internal static void SolveQuasiTriangular(double[] s, int n, double[] x)
    {
        for (int j = n - 1; j >= 0; j--)
        {
            double below = j > 0 ? s[(j - 1) * n + j] : 0.0;
            if (below == 0.0)
            {
                if (s[j * n + j] == 0.0)
                {
                    throw DenseLdl.Singular();
                }

                x[j] /= s[j * n + j];
                DenseQr.AddScaled(-x[j], s, j * n, x, 0, j);
                continue;
            }

            // A 2x2 block, solved with its larger pivot first.
            int i = j - 1;
            double a = s[i * n + i];
            double b = s[j * n + i];
            double d = s[j * n + j];
            double top = x[i];
            double bottom = x[j];
            if (Math.Abs(a) < Math.Abs(below))
            {
                (a, b, below, d, top, bottom) = (below, d, a, b, bottom, top);
            }

            double factor = below / a;
            double pivot = d - factor * b;
            if (pivot == 0.0)
            {
                throw DenseLdl.Singular();
            }

            x[j] = (bottom - factor * top) / pivot;
            x[i] = (top - b * x[j]) / a;
            DenseQr.AddScaled(-x[j], s, j * n, x, 0, i);
            DenseQr.AddScaled(-x[i], s, i * n, x, 0, i);
            j--;
        }
    }

    /// <summary>Divides by a power of two when squares of the entries could leave the range of double.</summary>
    private static double ScaleToOne(double[] a)
    {
        double largest = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double size = Math.Abs(a[i]);
            if (!(size <= double.MaxValue))
            {
                throw new ArgumentException("The decomposition needs a matrix without NaN or infinite entries.", nameof(a));
            }

            largest = Math.Max(largest, size);
        }

        if (largest == 0.0 || (largest >= 1e-100 && largest <= 1e100))
        {
            return 1.0;
        }

        double scale = Math.Pow(2.0, Math.Max(-1000.0, Math.Floor(Math.Log(largest, 2.0))));
        for (int i = 0; i < a.Length; i++)
        {
            a[i] /= scale;
        }

        return scale;
    }

    /// <summary>Finds the first row of the last block that no negligible subdiagonal entry divides.</summary>
    private static int FindSplit(double[] h, int n, int end, double small)
    {
        int k = end;
        for (; k > 0; k--)
        {
            double sub = Math.Abs(h[(k - 1) * n + k]);
            if (sub <= small)
            {
                break;
            }

            double before = h[(k - 1) * n + k - 1];
            double own = h[k * n + k];
            double size = Math.Abs(before) + Math.Abs(own);
            if (size == 0.0)
            {
                size += k > 1 ? Math.Abs(h[(k - 2) * n + k - 1]) : 0.0;
                size += k < n - 1 ? Math.Abs(h[k * n + k + 1]) : 0.0;
            }

            if (sub <= Precision * size)
            {
                // The test of Ahues and Tisseur, which keeps small eigenvalues accurate.
                double super = Math.Abs(h[k * n + k - 1]);
                double ab = Math.Max(sub, super);
                double ba = Math.Min(sub, super);
                double aa = Math.Max(Math.Abs(own), Math.Abs(before - own));
                double bb = Math.Min(Math.Abs(own), Math.Abs(before - own));
                double sum = aa + ab;
                if (ba * (ab / sum) <= Math.Max(small, Precision * (bb * (aa / sum))))
                {
                    break;
                }
            }
        }

        return k;
    }

    private static void DoubleShiftSweep(double[] h, double[] q, int n, int start, int end, int step)
    {
        double h11, h12, h21, h22;
        if (step % 20 == 0)
        {
            // Unusual shifts break a cycle of the iteration.
            double s = Math.Abs(h[(end - 1) * n + end]) + Math.Abs(h[(end - 2) * n + end - 1]);
            h11 = h22 = 0.75 * s + h[end * n + end];
            h12 = -0.4375 * s;
            h21 = s;
        }
        else if (step % 10 == 0)
        {
            double s = Math.Abs(h[start * n + start + 1]) + Math.Abs(h[(start + 1) * n + start + 2]);
            h11 = h22 = 0.75 * s + h[start * n + start];
            h12 = -0.4375 * s;
            h21 = s;
        }
        else
        {
            h11 = h[(end - 1) * n + end - 1];
            h21 = h[(end - 1) * n + end];
            h12 = h[end * n + end - 1];
            h22 = h[end * n + end];
        }

        double firstReal = 0.0, secondReal = 0.0, shiftImaginary = 0.0;
        double sum = Math.Abs(h11) + Math.Abs(h12) + Math.Abs(h21) + Math.Abs(h22);
        if (sum != 0.0)
        {
            h11 /= sum;
            h12 /= sum;
            h21 /= sum;
            h22 /= sum;
            double middle = (h11 + h22) / 2.0;
            double determinant = (h11 - middle) * (h22 - middle) - h12 * h21;
            double root = Math.Sqrt(Math.Abs(determinant));
            if (determinant >= 0.0)
            {
                firstReal = secondReal = middle * sum;
                shiftImaginary = root * sum;
            }
            else
            {
                double high = middle + root;
                double low = middle - root;
                firstReal = secondReal = (Math.Abs(high - h22) <= Math.Abs(low - h22) ? high : low) * sum;
            }
        }

        double v1 = 0.0, v2 = 0.0, v3 = 0.0;
        int m = end - 2;
        for (; ; m--)
        {
            double own = h[m * n + m];
            double sub = h[m * n + m + 1];
            double size = Math.Abs(own - secondReal) + Math.Abs(shiftImaginary) + Math.Abs(sub);
            double ratio = sub / size;
            v1 = ratio * h[(m + 1) * n + m] + (own - firstReal) * ((own - secondReal) / size)
                + shiftImaginary * (shiftImaginary / size);
            v2 = ratio * (own + h[(m + 1) * n + m + 1] - firstReal - secondReal);
            v3 = ratio * h[(m + 1) * n + m + 2];
            size = Math.Abs(v1) + Math.Abs(v2) + Math.Abs(v3);
            v1 /= size;
            v2 /= size;
            v3 /= size;
            if (m == start)
            {
                break;
            }

            double around = Math.Abs(h[(m - 1) * n + m - 1]) + Math.Abs(own) + Math.Abs(h[(m + 1) * n + m + 1]);
            if (Math.Abs(h[(m - 1) * n + m]) * (Math.Abs(v2) + Math.Abs(v3)) <= Precision * Math.Abs(v1) * around)
            {
                break;
            }
        }

        var v = new double[3];
        for (int k = m; k < end; k++)
        {
            int size = Math.Min(3, end - k + 1);
            if (k > m)
            {
                v1 = h[(k - 1) * n + k];
                v2 = h[(k - 1) * n + k + 1];
                v3 = size == 3 ? h[(k - 1) * n + k + 2] : 0.0;
            }

            v[0] = v1;
            v[1] = v2;
            v[2] = v3;
            (double beta, double tau) = DenseSvd.MakeReflector(v, 0, size);
            if (k > m)
            {
                h[(k - 1) * n + k] = beta;
                h[(k - 1) * n + k + 1] = 0.0;
                if (size == 3)
                {
                    h[(k - 1) * n + k + 2] = 0.0;
                }
            }
            else if (m > start)
            {
                h[(k - 1) * n + k] *= 1.0 - tau;
            }

            double second = v[1];
            double third = size == 3 ? v[2] : 0.0;
            for (int j = k; j < n; j++)
            {
                int c = j * n + k;
                double dot = h[c] + second * h[c + 1];
                if (size == 3)
                {
                    dot += third * h[c + 2];
                    h[c + 2] -= dot * tau * third;
                }

                h[c] -= dot * tau;
                h[c + 1] -= dot * tau * second;
            }

            ReflectColumns(h, n, k, Math.Min(k + 3, end) + 1, size, second, third, tau);
            ReflectColumns(q, n, k, n, size, second, third, tau);
        }
    }

    private static void ReflectColumns(double[] x, int n, int k, int rows, int size, double second, double third, double tau)
    {
        int first = k * n;
        int next = first + n;
        int last = next + n;
        for (int i = 0; i < rows; i++)
        {
            double dot = x[first + i] + second * x[next + i];
            if (size == 3)
            {
                dot += third * x[last + i];
                x[last + i] -= dot * tau * third;
            }

            x[first + i] -= dot * tau;
            x[next + i] -= dot * tau * second;
        }
    }

    /// <summary>
    /// Brings the 2x2 block that ends at <paramref name="end"/> to its standard form: triangular when its eigenvalues
    /// are real, otherwise with equal diagonal entries.
    /// </summary>
    private static void SplitBlock(double[] h, double[] q, int n, int end, double[] real, double[] imaginary)
    {
        int i = end - 1;
        double a = h[i * n + i];
        double b = h[end * n + i];
        double c = h[i * n + end];
        double d = h[end * n + end];
        double cos = 1.0;
        double sin = 0.0;
        if (c == 0.0)
        {
            // Already triangular.
        }
        else if (b == 0.0)
        {
            cos = 0.0;
            sin = 1.0;
            (a, b, c, d) = (d, -c, 0.0, a);
        }
        else if (a - d != 0.0 || Sign(b) == Sign(c))
        {
            double difference = a - d;
            double p = 0.5 * difference;
            double larger = Math.Max(Math.Abs(b), Math.Abs(c));
            double smaller = Math.Min(Math.Abs(b), Math.Abs(c)) * Sign(b) * Sign(c);
            double size = Math.Max(Math.Abs(p), larger);
            double z = p / size * p + larger / size * smaller;
            if (z >= 4.0 * Precision)
            {
                // Two real eigenvalues.
                z = p + Sign(p) * Math.Sqrt(size) * Math.Sqrt(z);
                a = d + z;
                d -= larger / z * smaller;
                double length = Hypotenuse(c, z);
                cos = z / length;
                sin = c / length;
                b -= c;
                c = 0.0;
            }
            else
            {
                // Complex eigenvalues, or real ones that nearly agree: make the diagonal entries equal.
                double sigma = b + c;
                double length = Hypotenuse(sigma, difference);
                cos = Math.Sqrt(0.5 * (1.0 + Math.Abs(sigma) / length));
                sin = -(p / (length * cos)) * Sign(sigma);
                double aa = a * cos + b * sin;
                double bb = -a * sin + b * cos;
                double cc = c * cos + d * sin;
                double dd = -c * sin + d * cos;
                b = bb * cos + dd * sin;
                c = -aa * sin + cc * cos;
                double middle = 0.5 * (aa * cos + cc * sin + (-bb * sin + dd * cos));
                a = d = middle;
                if (c != 0.0)
                {
                    if (b == 0.0)
                    {
                        (b, c) = (-c, 0.0);
                        (cos, sin) = (-sin, cos);
                    }
                    else if (Sign(b) == Sign(c))
                    {
                        // Real after all.
                        double rootB = Math.Sqrt(Math.Abs(b));
                        double rootC = Math.Sqrt(Math.Abs(c));
                        double shift = Sign(c) * rootB * rootC;
                        double factor = 1.0 / Math.Sqrt(Math.Abs(b + c));
                        a = middle + shift;
                        d = middle - shift;
                        b -= c;
                        c = 0.0;
                        (cos, sin) = (
                            cos * rootB * factor - sin * rootC * factor,
                            cos * rootC * factor + sin * rootB * factor);
                    }
                }
            }
        }

        h[i * n + i] = real[i] = a;
        h[end * n + i] = b;
        h[i * n + end] = c;
        h[end * n + end] = real[end] = d;
        if (c != 0.0)
        {
            imaginary[i] = Math.Sqrt(Math.Abs(b)) * Math.Sqrt(Math.Abs(c));
            imaginary[end] = -imaginary[i];
        }

        for (int j = end + 1; j < n; j++)
        {
            double x = h[j * n + i];
            double y = h[j * n + end];
            h[j * n + i] = cos * x + sin * y;
            h[j * n + end] = cos * y - sin * x;
        }

        RotateColumns(h, n, i, i, cos, sin);
        RotateColumns(q, n, i, n, cos, sin);
    }

    private static void RotateColumns(double[] x, int n, int column, int rows, double cos, double sin)
    {
        int left = column * n;
        int right = left + n;
        for (int i = 0; i < rows; i++)
        {
            double first = x[left + i];
            double second = x[right + i];
            x[left + i] = cos * first + sin * second;
            x[right + i] = cos * second - sin * first;
        }
    }

    private static double Sign(double value) => value < 0.0 ? -1.0 : 1.0;

    private static double Hypotenuse(double x, double y)
    {
        double large = Math.Max(Math.Abs(x), Math.Abs(y));
        double small = Math.Min(Math.Abs(x), Math.Abs(y));
        return large == 0.0 ? 0.0 : large * Math.Sqrt(1.0 + small / large * (small / large));
    }
}
