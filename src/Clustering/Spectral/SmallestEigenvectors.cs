using AiDotNet.Clustering.Options;

namespace AiDotNet.Clustering.Spectral;

/// <summary>
/// Eigenvectors of the smallest eigenvalues of a symmetric matrix, in double precision.
/// </summary>
internal static class SmallestEigenvectors
{
    // Below this size the full decomposition takes milliseconds.
    private const int SmallMatrix = 200;

    // The search pays off when the matrix has at least this many rows per searched vector.
    private const int RowsPerSearchedVector = 5;

    // Extra vectors: a share of the wanted ones, but not fewer than the smallest number.
    private const int FewestExtraVectors = 2;
    private const int WantedPerExtraVector = 4;

    // Relative to the largest eigenvalue the matrix can have.
    private const double DefaultTolerance = 1e-10;

    // Above this size the full decomposition is not used as a fallback: it needs the square of it in memory.
    private const int LargestFallback = 10_000;

    // Blocks kept in the basis: vectors, residuals and directions for LOBPCG, more for the Krylov search.
    private const int ConjugateBlocks = 3;
    private const int KrylovBlocks = 8;
    private const int SmallestKrylovBasis = 40;
    private const int MaxRounds = 2000;

    // Gram-Schmidt is repeated until a pass leaves most of the vector; a vector of which this little is left adds nothing.
    private const int MaxOrthogonalPasses = 3;
    private const double DependentShare = 1e-14;
    private const double KeptShare = 0.7;

    // The distance from 1 to the next double.
    private const double MachineEpsilon = 2.220446049250313e-16;
    private const int MaxRotationRounds = 200;

    /// <summary>
    /// Finds the eigenvectors of the smallest eigenvalues, smallest first, each as an array of its entries.
    /// </summary>
    /// <param name="matrix">The matrix.</param>
    /// <param name="count">The number of eigenvectors.</param>
    /// <param name="solver">The method. Small matrices always get the full decomposition.</param>
    /// <param name="tolerance">The largest residual, relative to the matrix, or null for 1e-10.</param>
    /// <param name="random">Gives the first vectors of the iterative methods.</param>
    /// <param name="smooth">A vector the matrix maps to zero, for <see cref="EigenSolver.Amg"/>.</param>
    public static double[][] Find(
        SpectralGraph.Laplacian matrix, int count, EigenSolver solver, double? tolerance, Random random, double[] smooth)
    {
        int n = matrix.Rows;
        // Extra vectors make the last wanted ones converge faster.
        int block = Math.Min(n, count + Math.Max(FewestExtraVectors, count / WantedPerExtraVector));
        if (solver != EigenSolver.Full && n >= SmallMatrix && n >= RowsPerSearchedVector * block)
        {
            double limit = (tolerance is > 0 ? tolerance.Value : DefaultTolerance) * Math.Max(matrix.Bound, double.Epsilon);
            var found = Iterate(
                matrix, count, block, solver != EigenSolver.Arpack, limit, random,
                solver == EigenSolver.Amg ? new AlgebraicMultigrid(matrix, smooth) : null);
            if (found is not null) return found;
            if (n > LargestFallback)
            {
                throw new InvalidOperationException(
                    "The eigenvector search did not converge. Allow a larger EigenTolerance, or use EigenSolver.Full, "
                    + "which needs memory for the square of the number of rows.");
            }
        }

        var (values, vectors) = Decompose(matrix.ToFullMatrix(), n);
        return Enumerable.Range(0, n).OrderBy(i => values[i]).Take(count)
            .Select(column => Enumerable.Range(0, n).Select(row => vectors[row * n + column]).ToArray()).ToArray();
    }

    // Rayleigh-Ritz over a growing basis. Each round adds the residuals of the best vectors. A full basis is reduced to the
    // best vectors: block Krylov search keeps many blocks, LOBPCG three (vectors, residuals and the last directions).
    private static double[][]? Iterate(
        SpectralGraph.Laplacian matrix, int count, int block, bool conjugate, double limit, Random random,
        AlgebraicMultigrid? preconditioner)
    {
        int n = matrix.Rows, capacity = conjugate ? ConjugateBlocks * block : Math.Min(n, Math.Max(KrylovBlocks * block, SmallestKrylovBasis));
        var basis = new List<double[]>(capacity);
        var images = new List<double[]>(capacity);
        for (int i = 0; i < block; i++)
        {
            Extend(matrix, basis, images, Enumerable.Range(0, n).Select(_ => random.NextDouble() - 0.5).ToArray());
        }

        for (int round = 0; round < MaxRounds; round++)
        {
            BuildCancellation.ThrowIfRequested();
            int size = basis.Count;
            var projected = new double[size * size];
            for (int i = 0; i < size; i++)
            {
                for (int j = 0; j <= i; j++) projected[i * size + j] = projected[j * size + i] = Dot(basis[i], images[j]);
            }

            var (values, vectors) = Decompose(projected, size);
            int[] order = Enumerable.Range(0, size).OrderBy(i => values[i]).Take(block).ToArray();
            var best = order.Select(column => Combine(basis, vectors, column, 0)).ToArray();
            var bestImages = order.Select(column => Combine(images, vectors, column, 0)).ToArray();
            var residuals = new double[order.Length][];
            bool done = true;
            for (int i = 0; i < order.Length; i++)
            {
                residuals[i] = new double[n];
                for (int r = 0; r < n; r++) residuals[i][r] = bestImages[i][r] - values[order[i]] * best[i][r];
                if (i < count && Math.Sqrt(Dot(residuals[i], residuals[i])) > limit) done = false;
            }

            if (done) return best.Take(count).ToArray();
            if (preconditioner is not null) residuals = residuals.Select(preconditioner.Apply).ToArray();
            if (conjugate ? size > block : size + block > capacity)
            {
                // The part of the best vectors that this basis added to the last best ones.
                var directions = conjugate && size > block
                    ? order.Select(column => Combine(basis, vectors, column, block)).ToArray() : Array.Empty<double[]>();
                basis.Clear();
                images.Clear();
                for (int i = 0; i < best.Length; i++) Extend(matrix, basis, images, best[i]);
                foreach (var residual in residuals) Extend(matrix, basis, images, residual);
                foreach (var direction in directions) Extend(matrix, basis, images, direction);
            }
            else
            {
                foreach (var residual in residuals) Extend(matrix, basis, images, residual);
            }

            // Nothing new to add: the basis holds an invariant subspace, and random vectors look outside it.
            if (basis.Count == size && !conjugate)
            {
                Extend(matrix, basis, images, Enumerable.Range(0, n).Select(_ => random.NextDouble() - 0.5).ToArray());
            }
        }

        return null;
    }

    // Adds the part of a vector that is orthogonal to the basis, unless nothing is left of it.
    private static void Extend(SpectralGraph.Laplacian matrix, List<double[]> basis, List<double[]> images, double[] vector)
    {
        double length = Math.Sqrt(Dot(vector, vector));
        if (length == 0) return;
        for (int pass = 0; pass < MaxOrthogonalPasses; pass++)
        {
            foreach (var other in basis)
            {
                double share = Dot(vector, other);
                for (int i = 0; i < vector.Length; i++) vector[i] -= share * other[i];
            }

            double left = Math.Sqrt(Dot(vector, vector));
            if (!(left > DependentShare * length)) return;
            for (int i = 0; i < vector.Length; i++) vector[i] /= left;
            length = 1;
            if (left > KeptShare) break;
        }

        basis.Add(vector);
        images.Add(matrix.Times(vector));
    }

    private static double[] Combine(List<double[]> basis, double[] weights, int column, int from)
    {
        var result = new double[basis[0].Length];
        for (int k = from; k < basis.Count; k++)
        {
            double weight = weights[k * basis.Count + column];
            var vector = basis[k];
            for (int i = 0; i < result.Length; i++) result[i] += weight * vector[i];
        }

        return result;
    }

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    /// <summary>
    /// All eigenvalues and eigenvectors (in columns, not sorted) of a symmetric matrix: Householder reduction to three
    /// diagonals, then the implicit QL iteration (Bowdler, Martin, Reinsch and Wilkinson 1968). Overwrites the matrix.
    /// </summary>
    internal static (double[] Values, double[] Vectors) Decompose(double[] a, int n)
    {
        var d = new double[n];
        var e = new double[n];
        if (n == 0) return (d, a);

        for (int j = 0; j < n; j++) d[j] = a[(n - 1) * n + j];
        for (int i = n - 1; i > 0; i--)
        {
            BuildCancellation.ThrowIfRequested();
            double scale = 0, h = 0;
            for (int k = 0; k < i; k++) scale += Math.Abs(d[k]);
            if (scale == 0)
            {
                e[i] = d[i - 1];
                for (int j = 0; j < i; j++)
                {
                    d[j] = a[(i - 1) * n + j];
                    a[i * n + j] = 0;
                    a[j * n + i] = 0;
                }
            }
            else
            {
                for (int k = 0; k < i; k++)
                {
                    d[k] /= scale;
                    h += d[k] * d[k];
                }

                double f = d[i - 1], g = f > 0 ? -Math.Sqrt(h) : Math.Sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                d[i - 1] = f - g;
                // The lower triangle times d, read row by row.
                for (int j = 0; j < i; j++) e[j] = 0;
                for (int k = 0; k < i; k++)
                {
                    double dk = d[k], sum = a[k * n + k] * dk;
                    a[k * n + i] = dk;
                    int row = k * n;
                    for (int j = 0; j < k; j++)
                    {
                        sum += a[row + j] * d[j];
                        e[j] += a[row + j] * dk;
                    }

                    e[k] += sum;
                }

                f = 0;
                for (int j = 0; j < i; j++)
                {
                    e[j] /= h;
                    f += e[j] * d[j];
                }

                double hh = f / (h + h);
                for (int j = 0; j < i; j++) e[j] -= hh * d[j];
                for (int k = 0; k < i; k++)
                {
                    int row = k * n;
                    double dk = d[k], ek = e[k];
                    for (int j = 0; j <= k; j++) a[row + j] -= d[j] * ek + e[j] * dk;
                }

                for (int j = 0; j < i; j++)
                {
                    d[j] = a[(i - 1) * n + j];
                    a[i * n + j] = 0;
                }
            }

            d[i] = h;
        }

        // Multiplies the reflections together.
        var g2 = new double[n];
        for (int i = 0; i < n - 1; i++)
        {
            BuildCancellation.ThrowIfRequested();
            a[(n - 1) * n + i] = a[i * n + i];
            a[i * n + i] = 1;
            double h = d[i + 1];
            if (h != 0)
            {
                for (int k = 0; k <= i; k++) d[k] = a[k * n + i + 1] / h;
                Array.Clear(g2, 0, i + 1);
                for (int k = 0; k <= i; k++)
                {
                    double factor = a[k * n + i + 1];
                    int row = k * n;
                    for (int j = 0; j <= i; j++) g2[j] += factor * a[row + j];
                }

                for (int k = 0; k <= i; k++)
                {
                    double factor = d[k];
                    int row = k * n;
                    for (int j = 0; j <= i; j++) a[row + j] -= g2[j] * factor;
                }
            }

            for (int k = 0; k <= i; k++) a[k * n + i + 1] = 0;
        }

        for (int j = 0; j < n; j++)
        {
            d[j] = a[(n - 1) * n + j];
            a[(n - 1) * n + j] = 0;
        }

        a[n * n - 1] = 1;
        for (int i = 1; i < n; i++) e[i - 1] = e[i];
        e[n - 1] = 0;
        RotateToDiagonal(a, d, e, n);
        return (d, a);
    }

    private static void RotateToDiagonal(double[] a, double[] d, double[] e, int n)
    {
        // The rotations act on columns; rows of the transpose are next to each other in memory.
        Transpose(a, n);
        double shift = 0, largest = 0;
        for (int l = 0; l < n; l++)
        {
            BuildCancellation.ThrowIfRequested();
            largest = Math.Max(largest, Math.Abs(d[l]) + Math.Abs(e[l]));
            int m = l;
            while (m < n - 1 && Math.Abs(e[m]) > MachineEpsilon * largest) m++;
            for (int round = 0; m > l && Math.Abs(e[l]) > MachineEpsilon * largest; round++)
            {
                if (round == MaxRotationRounds) throw new InvalidOperationException("The eigenvalue iteration did not converge.");
                double g = d[l], p = (d[l + 1] - g) / (2 * e[l]), r = Hypotenuse(p, 1);
                if (p < 0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                double next = d[l + 1], h = g - d[l];
                for (int i = l + 2; i < n; i++) d[i] -= h;
                shift += h;
                p = d[m];
                double c = 1, c2 = 1, c3 = 1, start = e[l + 1], s = 0, s2 = 0;
                for (int i = m - 1; i >= l; i--)
                {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = Hypotenuse(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    int upper = (i + 1) * n, lower = i * n;
                    for (int k = 0; k < n; k++)
                    {
                        double one = a[upper + k], other = a[lower + k];
                        a[upper + k] = s * other + c * one;
                        a[lower + k] = c * other - s * one;
                    }
                }

                p = -s * s2 * c3 * start * e[l] / next;
                e[l] = s * p;
                d[l] = c * p;
            }

            d[l] += shift;
            e[l] = 0;
        }

        Transpose(a, n);
    }

    private static void Transpose(double[] a, int n)
    {
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < i; j++) (a[i * n + j], a[j * n + i]) = (a[j * n + i], a[i * n + j]);
        }
    }

    private static double Hypotenuse(double a, double b)
    {
        a = Math.Abs(a);
        b = Math.Abs(b);
        if (a < b) (a, b) = (b, a);
        return a == 0 ? 0 : a * Math.Sqrt(1 + b / a * (b / a));
    }
}
