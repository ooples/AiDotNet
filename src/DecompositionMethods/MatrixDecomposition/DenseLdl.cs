using AiDotNet.Exceptions;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Factorizations of symmetric matrices without square roots, in double precision. Matrices are stored by column.
/// </summary>
internal static class DenseLdl
{
    // (1 + sqrt(17)) / 8 bounds the growth of the entries in the Bunch-Kaufman method.
    private static readonly double Alpha = (1.0 + Math.Sqrt(17.0)) / 8.0;

    /// <summary>
    /// Computes P A P^T = L D L^T with Bunch-Kaufman pivoting, reading only the lower triangle of A.
    /// </summary>
    /// <param name="a">The matrix, overwritten with L (unit lower triangular; its upper triangle is zero).</param>
    /// <param name="n">The order of the matrix.</param>
    /// <returns>The diagonal of D, the entries below it (non-zero for a 2x2 block), and the row of A at each position.</returns>
    internal static (double[] Diagonal, double[] Below, int[] Order) FactorPivoted(double[] a, int n)
    {
        var diagonal = new double[n];
        var below = new double[Math.Max(n - 1, 0)];
        var order = new int[n];
        for (int i = 0; i < n; i++)
        {
            order[i] = i;
        }

        int k = 0;
        while (k < n)
        {
            double own = Math.Abs(a[k * n + k]);
            int largestRow = k;
            double columnMax = 0.0;
            for (int i = k + 1; i < n; i++)
            {
                if (Math.Abs(a[k * n + i]) > columnMax)
                {
                    columnMax = Math.Abs(a[k * n + i]);
                    largestRow = i;
                }
            }

            int size = 1;
            int pivot = k;
            if (own < Alpha * columnMax)
            {
                double rowMax = 0.0;
                for (int j = k; j < largestRow; j++)
                {
                    rowMax = Math.Max(rowMax, Math.Abs(a[j * n + largestRow]));
                }

                for (int i = largestRow + 1; i < n; i++)
                {
                    rowMax = Math.Max(rowMax, Math.Abs(a[largestRow * n + i]));
                }

                if (own < Alpha * columnMax * (columnMax / rowMax))
                {
                    pivot = largestRow;
                    size = Math.Abs(a[largestRow * n + largestRow]) >= Alpha * rowMax ? 1 : 2;
                }
            }

            int target = k + size - 1;
            if (pivot != target)
            {
                Exchange(a, n, k, target, pivot);
                (order[target], order[pivot]) = (order[pivot], order[target]);
            }

            if (size == 1)
            {
                EliminateOne(a, n, k);
                diagonal[k] = a[k * n + k];
            }
            else
            {
                below[k] = a[k * n + k + 1];
                diagonal[k] = a[k * n + k];
                diagonal[k + 1] = a[(k + 1) * n + k + 1];
                EliminateTwo(a, n, k);
                a[k * n + k + 1] = 0.0;
            }

            k += size;
        }

        MakeUnitLower(a, n);
        return (diagonal, below, order);
    }

    /// <summary>
    /// Computes A = L D L^T without exchanging rows, reading only the lower triangle of A.
    /// </summary>
    /// <param name="a">The matrix, overwritten with L.</param>
    /// <param name="n">The order of the matrix.</param>
    /// <returns>The diagonal of D.</returns>
    /// <exception cref="MatrixFactorizationException">A pivot is zero and the entries below it are not.</exception>
    internal static double[] Factor(double[] a, int n)
    {
        var diagonal = new double[n];
        for (int k = 0; k < n; k++)
        {
            diagonal[k] = a[k * n + k];
            EliminateOne(a, n, k);
        }

        for (int i = 0; i < a.Length; i++)
        {
            if (!(Math.Abs(a[i]) <= double.MaxValue))
            {
                throw NoFactorization();
            }
        }

        MakeUnitLower(a, n);
        return diagonal;

        MatrixFactorizationException NoFactorization() => new(
            "The matrix has no factorization without exchanging rows: a leading block is singular. "
            + "Use LdlDecomposition, which exchanges rows.");
    }

    /// <summary>Solves L x = b in place.</summary>
    internal static void SolveLower(double[] lower, int n, double[] x)
    {
        for (int j = 0; j < n; j++)
        {
            DenseQr.AddScaled(-x[j], lower, j * n + j + 1, x, j + 1, n - j - 1);
        }
    }

    /// <summary>Solves L^T x = b in place.</summary>
    internal static void SolveLowerTransposed(double[] lower, int n, double[] x)
    {
        for (int j = n - 1; j >= 0; j--)
        {
            x[j] -= DenseQr.Dot(lower, j * n + j + 1, x, j + 1, n - j - 1);
        }
    }

    /// <summary>Solves D x = b in place for a diagonal of 1x1 and 2x2 blocks.</summary>
    internal static void SolveDiagonal(double[] diagonal, double[] below, double[] x)
    {
        for (int k = 0; k < diagonal.Length; k++)
        {
            if (k < below.Length && below[k] != 0.0)
            {
                // Divided by the entry beside the diagonal, which is the largest of a 2x2 pivot.
                double first = diagonal[k] / below[k];
                double second = diagonal[k + 1] / below[k];
                double determinant = first * second - 1.0;
                if (determinant == 0.0)
                {
                    throw Singular();
                }

                double top = x[k] / below[k];
                double bottom = x[k + 1] / below[k];
                x[k] = (second * top - bottom) / determinant;
                x[k + 1] = (first * bottom - top) / determinant;
                k++;
            }
            else if (diagonal[k] == 0.0)
            {
                throw Singular();
            }
            else
            {
                x[k] /= diagonal[k];
            }
        }
    }

    internal static MatrixFactorizationException Singular()
        => new("The matrix is singular, so the system has no unique solution.");

    /// <summary>Exchanges rows and columns <paramref name="p"/> &lt; <paramref name="q"/> of the part not yet eliminated.</summary>
    private static void Exchange(double[] a, int n, int start, int p, int q)
    {
        // The rows of L found so far, and those of the first column of a 2x2 pivot, move with their row.
        for (int j = 0; j < p; j++)
        {
            (a[j * n + p], a[j * n + q]) = (a[j * n + q], a[j * n + p]);
        }

        for (int i = p + 1; i < q; i++)
        {
            (a[p * n + i], a[i * n + q]) = (a[i * n + q], a[p * n + i]);
        }

        for (int i = q + 1; i < n; i++)
        {
            (a[p * n + i], a[q * n + i]) = (a[q * n + i], a[p * n + i]);
        }

        (a[p * n + p], a[q * n + q]) = (a[q * n + q], a[p * n + p]);
    }

    private static void EliminateOne(double[] a, int n, int k)
    {
        double pivot = a[k * n + k];
        bool any = false;
        for (int i = k + 1; i < n && !any; i++)
        {
            any = a[k * n + i] != 0.0;
        }

        if (!any)
        {
            return;
        }

        for (int j = k + 1; j < n; j++)
        {
            DenseQr.AddScaled(-a[k * n + j] / pivot, a, k * n + j, a, j * n + j, n - j);
        }

        for (int i = k + 1; i < n; i++)
        {
            a[k * n + i] /= pivot;
        }
    }

    private static void EliminateTwo(double[] a, int n, int k)
    {
        double beside = a[k * n + k + 1];
        double first = a[(k + 1) * n + k + 1] / beside;
        double second = a[k * n + k] / beside;
        double factor = 1.0 / (first * second - 1.0) / beside;
        for (int j = k + 2; j < n; j++)
        {
            double left = factor * (first * a[k * n + j] - a[(k + 1) * n + j]);
            double right = factor * (second * a[(k + 1) * n + j] - a[k * n + j]);
            DenseQr.AddScaled(-left, a, k * n + j, a, j * n + j, n - j);
            DenseQr.AddScaled(-right, a, (k + 1) * n + j, a, j * n + j, n - j);
            a[k * n + j] = left;
            a[(k + 1) * n + j] = right;
        }
    }

    private static void MakeUnitLower(double[] a, int n)
    {
        for (int j = 0; j < n; j++)
        {
            Array.Clear(a, j * n, j);
            a[j * n + j] = 1.0;
        }
    }
}
