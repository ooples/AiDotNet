namespace AiDotNet.Clustering.Spectral;

/// <summary>
/// Approximates the inverse of a graph Laplacian by smoothed aggregation (Vanek, Mandel and Brezina 1996): neighbors are
/// grouped into ever smaller graphs, and errors that change slowly over the graph are corrected on the small ones.
/// </summary>
internal sealed class AlgebraicMultigrid
{
    // A Laplacian has an eigenvalue of zero; the shift makes it invertible (as in scikit-learn).
    private const double Shift = 1e-5;
    private const int SmallestGraph = 100;

    // Coarsening stops when a level keeps more than this share of the rows.
    private const double LargestCoarseShare = 0.9;
    private const int CoarsestSweeps = 4;

    // Smaller eigenvalues, relative to the largest, count as zero in the inverse.
    private const double InverseCutoff = 1e-14;

    private readonly List<Level> _levels = new();
    private readonly double[]? _coarseInverse;

    /// <param name="matrix">The Laplacian.</param>
    /// <param name="smooth">The vector it maps to zero on each connected part.</param>
    public AlgebraicMultigrid(SpectralGraph.Laplacian matrix, double[] smooth)
    {
        var current = matrix.ToSparse(Shift);
        while (true)
        {
            var level = new Level(current);
            _levels.Add(level);
            if (current.Rows <= SmallestGraph) break;
            int[] groups = Aggregate(current, out int count);
            if (count >= LargestCoarseShare * current.Rows) break;
            var prolongation = Smooth(level, Tentative(groups, count, ref smooth));
            level.Prolongation = prolongation;
            level.Restriction = prolongation.Transpose();
            current = level.Restriction.Times(current.Times(prolongation));
        }

        if (current.Rows <= SmallestGraph) _coarseInverse = Invert(current);
    }

    /// <summary>One V-cycle for the system matrix * x = <paramref name="right"/>, starting from zero.</summary>
    public double[] Apply(double[] right) => Cycle(0, right);

    private double[] Cycle(int depth, double[] right)
    {
        var level = _levels[depth];
        int n = right.Length;
        var x = new double[n];
        if (level is not { Prolongation: { } prolongation, Restriction: { } restriction })
        {
            if (_coarseInverse is { } inverse)
            {
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < n; j++) x[i] += inverse[i * n + j] * right[j];
                }
            }
            else
            {
                for (int sweep = 0; sweep < CoarsestSweeps; sweep++) level.Relax(x, right);
            }

            return x;
        }

        level.Relax(x, right);
        var residual = level.Matrix.Times(x);
        for (int i = 0; i < n; i++) residual[i] = right[i] - residual[i];
        var correction = prolongation.Times(Cycle(depth + 1, restriction.Times(residual)));
        for (int i = 0; i < n; i++) x[i] += correction[i];
        level.Relax(x, right);
        return x;
    }

    // Groups each row with its neighbors, first where all of them are free, then joins the rest to a neighbor's group.
    private static int[] Aggregate(SparseMatrix a, out int count)
    {
        var groups = Enumerable.Repeat(-1, a.Rows).ToArray();
        count = 0;
        for (int i = 0; i < a.Rows; i++)
        {
            bool free = groups[i] < 0, linked = false;
            for (int at = a.Starts[i]; free && at < a.Starts[i + 1]; at++)
            {
                if (a.Columns[at] == i || a.Values[at] == 0) continue;
                linked = true;
                free = groups[a.Columns[at]] < 0;
            }

            if (!free || !linked) continue;
            for (int at = a.Starts[i]; at < a.Starts[i + 1]; at++)
            {
                if (a.Values[at] != 0) groups[a.Columns[at]] = count;
            }

            groups[i] = count++;
        }

        int whole = count;
        for (int i = 0; i < a.Rows; i++)
        {
            if (groups[i] >= 0) continue;
            double strongest = 0;
            for (int at = a.Starts[i]; at < a.Starts[i + 1]; at++)
            {
                int group = groups[a.Columns[at]];
                if (a.Columns[at] == i || group < 0 || group >= whole || !(Math.Abs(a.Values[at]) > strongest)) continue;
                strongest = Math.Abs(a.Values[at]);
                groups[i] = group;
            }

            if (groups[i] < 0) groups[i] = count++;
        }

        return groups;
    }

    // Copies the smooth vector piecewise into one column per group, and shortens it to one value per group.
    private static SparseMatrix Tentative(int[] groups, int count, ref double[] smooth)
    {
        var lengths = new double[count];
        for (int i = 0; i < groups.Length; i++) lengths[groups[i]] += smooth[i] * smooth[i];
        for (int g = 0; g < count; g++) lengths[g] = Math.Sqrt(lengths[g]);
        var values = new double[groups.Length];
        for (int i = 0; i < groups.Length; i++) values[i] = lengths[groups[i]] > 0 ? smooth[i] / lengths[groups[i]] : 0;
        smooth = lengths;
        return new SparseMatrix(groups.Length, count, Enumerable.Range(0, groups.Length + 1).ToArray(), (int[])groups.Clone(), values);
    }

    // One damped Jacobi step on each column: P = T - (4 / 3 / radius) D^-1 A T.
    private static SparseMatrix Smooth(Level level, SparseMatrix tentative)
    {
        var a = level.Matrix;
        double radius = 0;
        for (int i = 0; i < a.Rows; i++)
        {
            double sum = 0;
            for (int at = a.Starts[i]; at < a.Starts[i + 1]; at++) sum += Math.Abs(a.Values[at]);
            radius = Math.Max(radius, sum / Math.Abs(level.Diagonal[i]));
        }

        double factor = 4.0 / 3 / radius;
        var scaled = new double[a.Values.Length];
        for (int i = 0; i < a.Rows; i++)
        {
            for (int at = a.Starts[i]; at < a.Starts[i + 1]; at++)
            {
                scaled[at] = (a.Columns[at] == i ? 1 : 0) - factor * a.Values[at] / level.Diagonal[i];
            }
        }

        return new SparseMatrix(a.Rows, a.Width, a.Starts, a.Columns, scaled).Times(tentative);
    }

    private static double[] Invert(SparseMatrix a)
    {
        int n = a.Rows;
        var full = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int at = a.Starts[i]; at < a.Starts[i + 1]; at++) full[i * n + a.Columns[at]] += a.Values[at];
        }

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < i; j++) full[i * n + j] = full[j * n + i] = 0.5 * (full[i * n + j] + full[j * n + i]);
        }

        var (values, vectors) = SmallestEigenvectors.Decompose(full, n);
        double smallest = InverseCutoff * values.Max(Math.Abs);
        var inverse = new double[n * n];
        for (int k = 0; k < n; k++)
        {
            if (!(values[k] > smallest)) continue;
            for (int i = 0; i < n; i++)
            {
                double share = vectors[i * n + k] / values[k];
                for (int j = 0; j < n; j++) inverse[i * n + j] += share * vectors[j * n + k];
            }
        }

        return inverse;
    }

    private sealed class Level
    {
        public Level(SparseMatrix matrix)
        {
            Matrix = matrix;
            Diagonal = new double[matrix.Rows];
            for (int i = 0; i < matrix.Rows; i++)
            {
                for (int at = matrix.Starts[i]; at < matrix.Starts[i + 1]; at++)
                {
                    if (matrix.Columns[at] == i) Diagonal[i] += matrix.Values[at];
                }

                if (Diagonal[i] == 0) Diagonal[i] = 1;
            }
        }

        public SparseMatrix Matrix { get; }

        public double[] Diagonal { get; }

        public SparseMatrix? Prolongation { get; set; }

        public SparseMatrix? Restriction { get; set; }

        /// <summary>One symmetric Gauss-Seidel sweep: once forward, once backward.</summary>
        public void Relax(double[] x, double[] right)
        {
            for (int i = 0; i < x.Length; i++) Update(i, x, right);
            for (int i = x.Length - 1; i >= 0; i--) Update(i, x, right);
        }

        private void Update(int i, double[] x, double[] right)
        {
            double sum = right[i];
            for (int at = Matrix.Starts[i]; at < Matrix.Starts[i + 1]; at++) sum -= Matrix.Values[at] * x[Matrix.Columns[at]];
            x[i] += sum / Diagonal[i];
        }
    }

    /// <summary>A matrix as the nonzero entries of each row.</summary>
    internal sealed class SparseMatrix
    {
        public SparseMatrix(int rows, int width, int[] starts, int[] columns, double[] values)
        {
            Rows = rows;
            Width = width;
            Starts = starts;
            Columns = columns;
            Values = values;
        }

        public int Rows { get; }

        public int Width { get; }

        public int[] Starts { get; }

        public int[] Columns { get; }

        public double[] Values { get; }

        public double[] Times(double[] vector)
        {
            var result = new double[Rows];
            for (int i = 0; i < Rows; i++)
            {
                double sum = 0;
                for (int at = Starts[i]; at < Starts[i + 1]; at++) sum += Values[at] * vector[Columns[at]];
                result[i] = sum;
            }

            return result;
        }

        public SparseMatrix Times(SparseMatrix other)
        {
            var starts = new int[Rows + 1];
            var columns = new List<int>();
            var values = new List<double>();
            var place = Enumerable.Repeat(-1, other.Width).ToArray();
            for (int i = 0; i < Rows; i++)
            {
                for (int at = Starts[i]; at < Starts[i + 1]; at++)
                {
                    int middle = Columns[at];
                    for (int next = other.Starts[middle]; next < other.Starts[middle + 1]; next++)
                    {
                        int column = other.Columns[next];
                        double product = Values[at] * other.Values[next];
                        if (place[column] >= starts[i])
                        {
                            values[place[column]] += product;
                            continue;
                        }

                        place[column] = columns.Count;
                        columns.Add(column);
                        values.Add(product);
                    }
                }

                starts[i + 1] = columns.Count;
            }

            return new SparseMatrix(Rows, other.Width, starts, columns.ToArray(), values.ToArray());
        }

        public SparseMatrix Transpose()
        {
            var starts = new int[Width + 1];
            foreach (int column in Columns) starts[column + 1]++;
            for (int i = 0; i < Width; i++) starts[i + 1] += starts[i];
            var next = (int[])starts.Clone();
            var columns = new int[Columns.Length];
            var values = new double[Values.Length];
            for (int i = 0; i < Rows; i++)
            {
                for (int at = Starts[i]; at < Starts[i + 1]; at++)
                {
                    int to = next[Columns[at]]++;
                    columns[to] = i;
                    values[to] = Values[at];
                }
            }

            return new SparseMatrix(Width, Rows, starts, columns, values);
        }
    }
}
