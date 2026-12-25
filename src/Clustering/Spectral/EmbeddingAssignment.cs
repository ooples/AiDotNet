namespace AiDotNet.Clustering.Spectral;

/// <summary>
/// Assigns the rows of a spectral embedding to clusters without k-means.
/// </summary>
internal static class EmbeddingAssignment
{
    // The search for the rotation ends when the cut changes by less than this, or after this many rounds.
    private const double SmallestCutChange = 2.220446049250313e-16;
    private const int MaxRotationSearches = 20;

    // Jacobi sweeps; two columns with a smaller cosine than this count as orthogonal.
    private const int MaxJacobiSweeps = 60;
    private const double OrthogonalCosine = 1e-16;

    // Relative to the longest direction: shorter ones have no direction of their own.
    private const double SmallestDirection = 1e-14;

    // A column that keeps less than this share of its length depends on the others.
    private const double DependentShare = 1e-8;

    /// <summary>
    /// Searches the rotation that brings the embedding closest to a table of zeros and ones (Yu and Shi 2003).
    /// </summary>
    /// <param name="embedding">The embedding, row after row.</param>
    /// <param name="n">The number of rows.</param>
    /// <param name="k">The number of columns, which is the number of clusters.</param>
    /// <param name="random">Picks the row the first rotation starts from.</param>
    public static int[] Discretize(double[] embedding, int n, int k, Random random)
    {
        var x = (double[])embedding.Clone();
        for (int c = 0; c < k; c++)
        {
            double length = 0;
            for (int r = 0; r < n; r++) length += x[r * k + c] * x[r * k + c];
            double factor = Math.Sqrt(n) / Math.Sqrt(length);
            if (x[c] > 0) factor = -factor;
            for (int r = 0; r < n; r++) x[r * k + c] *= factor;
        }

        for (int r = 0; r < n; r++)
        {
            double length = 0;
            for (int c = 0; c < k; c++) length += x[r * k + c] * x[r * k + c];
            length = Math.Sqrt(length);
            if (length == 0) continue;
            for (int c = 0; c < k; c++) x[r * k + c] /= length;
        }

        // The columns of the first rotation are rows of the embedding, each as orthogonal as possible to those before.
        var rotation = new double[k * k];
        var overlap = new double[n];
        int row = random.Next(n);
        for (int c = 0; c < k; c++)
        {
            if (c > 0)
            {
                for (int r = 0; r < n; r++)
                {
                    double product = 0;
                    for (int i = 0; i < k; i++) product += x[r * k + i] * rotation[i * k + c - 1];
                    overlap[r] += Math.Abs(product);
                }

                row = 0;
                for (int r = 1; r < n; r++)
                {
                    if (overlap[r] < overlap[row]) row = r;
                }
            }

            for (int i = 0; i < k; i++) rotation[i * k + c] = x[row * k + i];
        }

        double last = 0;
        for (int round = 1; ; round++)
        {
            var labels = LargestColumn(x, rotation, n, k, absolute: false);
            var sums = new double[k * k];
            for (int r = 0; r < n; r++)
            {
                for (int c = 0; c < k; c++) sums[labels[r] * k + c] += x[r * k + c];
            }

            var (nearest, singularSum) = NearestRotation(sums, k);
            double cut = 2 * (n - singularSum);
            if (Math.Abs(cut - last) < SmallestCutChange || round > MaxRotationSearches) return labels;
            last = cut;
            for (int i = 0; i < k; i++)
            {
                for (int j = 0; j < k; j++) rotation[i * k + j] = nearest[j * k + i];
            }
        }
    }

    /// <summary>
    /// Assigns rows through a QR factorization with column pivoting (Damle, Minden and Ying 2019). Uses no random numbers.
    /// </summary>
    /// <param name="embedding">The embedding, row after row.</param>
    /// <param name="n">The number of rows.</param>
    /// <param name="k">The number of columns, which is the number of clusters.</param>
    public static int[] ClusterQR(double[] embedding, int n, int k)
    {
        // Each step picks the row with the most length left, and removes its direction from all rows.
        var left = (double[])embedding.Clone();
        var chosen = new double[k * k];
        for (int step = 0; step < k; step++)
        {
            int pivot = 0;
            double longest = -1;
            for (int r = 0; r < n; r++)
            {
                double square = 0;
                for (int c = 0; c < k; c++) square += left[r * k + c] * left[r * k + c];
                if (!(square > longest)) continue;
                longest = square;
                pivot = r;
            }

            for (int c = 0; c < k; c++) chosen[c * k + step] = embedding[pivot * k + c];
            if (!(longest > 0)) continue;
            var direction = new double[k];
            for (int c = 0; c < k; c++) direction[c] = left[pivot * k + c] / Math.Sqrt(longest);
            for (int r = 0; r < n; r++)
            {
                double share = 0;
                for (int c = 0; c < k; c++) share += left[r * k + c] * direction[c];
                for (int c = 0; c < k; c++) left[r * k + c] -= share * direction[c];
            }
        }

        return LargestColumn(embedding, NearestRotation(chosen, k).Rotation, n, k, absolute: true);
    }

    private static int[] LargestColumn(double[] x, double[] rotation, int n, int k, bool absolute)
    {
        var labels = new int[n];
        for (int r = 0; r < n; r++)
        {
            double largest = double.NegativeInfinity;
            for (int c = 0; c < k; c++)
            {
                double value = 0;
                for (int i = 0; i < k; i++) value += x[r * k + i] * rotation[i * k + c];
                if (absolute) value = Math.Abs(value);
                if (!(value > largest)) continue;
                largest = value;
                labels[r] = c;
            }
        }

        return labels;
    }

    /// <summary>The rotation U V' closest to a square matrix U S V', and the sum of S (one-sided Jacobi).</summary>
    internal static (double[] Rotation, double SingularSum) NearestRotation(double[] matrix, int k)
    {
        var u = (double[])matrix.Clone();
        var v = new double[k * k];
        for (int i = 0; i < k; i++) v[i * k + i] = 1;
        bool rotated = true;
        for (int sweep = 0; rotated && sweep < MaxJacobiSweeps; sweep++)
        {
            rotated = false;
            for (int p = 0; p < k; p++)
            {
                for (int q = p + 1; q < k; q++)
                {
                    double pp = 0, qq = 0, pq = 0;
                    for (int i = 0; i < k; i++)
                    {
                        pp += u[i * k + p] * u[i * k + p];
                        qq += u[i * k + q] * u[i * k + q];
                        pq += u[i * k + p] * u[i * k + q];
                    }

                    if (pq == 0 || Math.Abs(pq) <= OrthogonalCosine * Math.Sqrt(pp * qq)) continue;
                    rotated = true;
                    double zeta = (qq - pp) / (2 * pq);
                    double t = (zeta >= 0 ? 1 : -1) / (Math.Abs(zeta) + Math.Sqrt(1 + zeta * zeta));
                    double cosine = 1 / Math.Sqrt(1 + t * t), sine = cosine * t;
                    Rotate(u, k, p, q, cosine, sine);
                    Rotate(v, k, p, q, cosine, sine);
                }
            }
        }

        var lengths = new double[k];
        for (int c = 0; c < k; c++)
        {
            for (int i = 0; i < k; i++) lengths[c] += u[i * k + c] * u[i * k + c];
            lengths[c] = Math.Sqrt(lengths[c]);
        }

        // Directions without length get any vector orthogonal to the others.
        double smallest = SmallestDirection * Math.Max(lengths.Max(), double.Epsilon);
        var done = new List<double[]>();
        foreach (int c in Enumerable.Range(0, k).OrderByDescending(c => lengths[c]))
        {
            var column = Enumerable.Range(0, k).Select(i => u[i * k + c]).ToArray();
            for (int axis = 0; !Normalize(column, done, lengths[c] > smallest || axis > 0); axis++)
            {
                column = new double[k];
                column[axis] = 1;
            }

            done.Add(column);
            for (int i = 0; i < k; i++) u[i * k + c] = column[i];
        }

        var rotation = new double[k * k];
        for (int i = 0; i < k; i++)
        {
            for (int j = 0; j < k; j++)
            {
                for (int c = 0; c < k; c++) rotation[i * k + j] += u[i * k + c] * v[j * k + c];
            }
        }

        return (rotation, lengths.Sum());
    }

    private static bool Normalize(double[] column, List<double[]> others, bool usable)
    {
        if (!usable) return false;
        double before = Math.Sqrt(column.Sum(value => value * value));
        foreach (var other in others)
        {
            double share = column.Zip(other, (a, b) => a * b).Sum();
            for (int i = 0; i < column.Length; i++) column[i] -= share * other[i];
        }

        double length = Math.Sqrt(column.Sum(value => value * value));
        if (!(length > DependentShare * before)) return false;
        for (int i = 0; i < column.Length; i++) column[i] /= length;
        return true;
    }

    private static void Rotate(double[] matrix, int k, int p, int q, double cosine, double sine)
    {
        for (int i = 0; i < k; i++)
        {
            double one = matrix[i * k + p], other = matrix[i * k + q];
            matrix[i * k + p] = cosine * one - sine * other;
            matrix[i * k + q] = sine * one + cosine * other;
        }
    }
}
