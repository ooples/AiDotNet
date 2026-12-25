using AiDotNet.Helpers;

namespace AiDotNet.Clustering.Spectral;

/// <summary>
/// A symmetric graph with weights, stored as a full matrix or as the neighbors of each row.
/// </summary>
internal sealed class SpectralGraph
{
    private readonly double[] _values;
    private readonly int[]? _starts;
    private readonly int[]? _columns;

    private SpectralGraph(int rows, double[] values, int[]? starts, int[]? columns)
    {
        Rows = rows;
        _values = values;
        _starts = starts;
        _columns = columns;
    }

    public int Rows { get; }

    /// <summary>A graph from a full matrix, which is replaced by the average of itself and its transpose.</summary>
    public static SpectralGraph Full(double[] weights, int rows)
    {
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < i; j++)
            {
                double average = 0.5 * weights[i * rows + j] + 0.5 * weights[j * rows + i];
                weights[i * rows + j] = weights[j * rows + i] = average;
            }
        }

        return new SpectralGraph(rows, weights, null, null);
    }

    /// <summary>
    /// A graph from the other rows nearest to each row. Rows that are neighbors in both directions get weight 1, in one 0.5;
    /// each row has weight 1 with itself.
    /// </summary>
    public static SpectralGraph FromNeighbors(int[][] neighbors)
    {
        int n = neighbors.Length;
        var weights = new SortedDictionary<int, double>[n];
        for (int i = 0; i < n; i++) weights[i] = new SortedDictionary<int, double> { [i] = 1 };
        for (int i = 0; i < n; i++)
        {
            foreach (int j in neighbors[i])
            {
                weights[i][j] = weights[i].TryGetValue(j, out double one) ? one + 0.5 : 0.5;
                weights[j][i] = weights[j].TryGetValue(i, out double other) ? other + 0.5 : 0.5;
            }
        }

        var starts = new int[n + 1];
        for (int i = 0; i < n; i++) starts[i + 1] = starts[i] + weights[i].Count;
        return new SpectralGraph(
            n, weights.SelectMany(row => row.Values).ToArray(), starts, weights.SelectMany(row => row.Keys).ToArray());
    }

    public Matrix<T> ToMatrix<T>()
    {
        if (_starts is null || _columns is null) return HostDoubles.ToMatrix<T>(_values, Rows, Rows);
        var full = new double[Rows * Rows];
        for (int i = 0; i < Rows; i++)
        {
            for (int at = _starts[i]; at < _starts[i + 1]; at++) full[i * Rows + _columns[at]] = _values[at];
        }

        return HostDoubles.ToMatrix<T>(full, Rows, Rows);
    }

    /// <summary>
    /// The Laplacian of the graph without its self-links, as SciPy's <c>csgraph.laplacian</c> defines it. Normalized, a row
    /// without links has 1 on the diagonal too, which scikit-learn's <c>spectral_embedding</c> sets after SciPy's 0.
    /// </summary>
    /// <param name="normalized">Whether rows and columns are divided by the square roots of the degrees.</param>
    /// <param name="scale">The square roots of the degrees, 1 for a row without links; all 1 if not normalized.</param>
    public Laplacian ToLaplacian(bool normalized, out double[] scale)
    {
        int n = Rows;
        var degrees = new double[n];
        for (int i = 0; i < n; i++)
        {
            foreach (var (column, weight) in Links(i))
            {
                if (column != i) degrees[i] += weight;
            }

            if (!(degrees[i] >= 0) || double.IsInfinity(degrees[i]))
            {
                throw new ArgumentException(
                    $"The affinities of row {i} add up to {degrees[i]}. Spectral clustering needs finite sums of zero or more; "
                    + "choose another affinity or other kernel parameters.");
            }
        }

        scale = degrees.Select(degree => normalized && degree != 0 ? Math.Sqrt(degree) : 1).ToArray();
        var diagonal = normalized ? Enumerable.Repeat(1.0, n).ToArray() : degrees;
        var offDiagonal = new double[_values.Length];
        for (int i = 0; i < n; i++)
        {
            int start = _starts?[i] ?? i * n, end = _starts?[i + 1] ?? start + n;
            for (int at = start; at < end; at++)
            {
                int j = _columns?[at] ?? at - start;
                offDiagonal[at] = j == i ? 0 : -_values[at] / (scale[i] * scale[j]);
            }
        }

        // Its eigenvalues lie between 0 and this bound (Gershgorin); weights of a kernel can be negative.
        double bound = 0;
        for (int i = 0; i < n; i++)
        {
            int start = _starts?[i] ?? i * n, end = _starts?[i + 1] ?? start + n;
            double sum = 0;
            for (int at = start; at < end; at++) sum += Math.Abs(offDiagonal[at]);
            bound = Math.Max(bound, diagonal[i] + sum);
        }

        return new Laplacian(n, diagonal, offDiagonal, _starts, _columns, bound);
    }

    private IEnumerable<(int Column, double Weight)> Links(int row)
    {
        int start = _starts?[row] ?? row * Rows, end = _starts?[row + 1] ?? start + Rows;
        for (int at = start; at < end; at++) yield return (_columns?[at] ?? at - start, _values[at]);
    }

    /// <summary>A symmetric matrix as its diagonal and the entries beside it.</summary>
    internal sealed class Laplacian
    {
        // Fewer entries are multiplied faster by one thread.
        private const int SmallestParallelProduct = 50_000;

        private readonly double[] _diagonal;
        private readonly double[] _offDiagonal;
        private readonly int[]? _starts;
        private readonly int[]? _columns;

        public Laplacian(int rows, double[] diagonal, double[] offDiagonal, int[]? starts, int[]? columns, double bound)
        {
            Rows = rows;
            _diagonal = diagonal;
            _offDiagonal = offDiagonal;
            _starts = starts;
            _columns = columns;
            Bound = bound;
        }

        public int Rows { get; }

        /// <summary>No eigenvalue is larger.</summary>
        public double Bound { get; }

        /// <summary>Multiplies the matrix by a vector.</summary>
        public double[] Times(double[] vector)
        {
            var result = new double[Rows];
            void Row(int i)
            {
                int start = _starts?[i] ?? i * Rows, end = _starts?[i + 1] ?? start + Rows;
                double sum = _diagonal[i] * vector[i];
                if (_columns is { } columns)
                {
                    for (int at = start; at < end; at++) sum += _offDiagonal[at] * vector[columns[at]];
                }
                else
                {
                    for (int at = start, j = 0; at < end; at++, j++) sum += _offDiagonal[at] * vector[j];
                }

                result[i] = sum;
            }

            if (_offDiagonal.Length < SmallestParallelProduct)
            {
                for (int i = 0; i < Rows; i++) Row(i);
            }
            else
            {
                Parallel.For(0, Rows, Row);
            }

            return result;
        }

        /// <summary>The nonzero entries, with a value added to the diagonal.</summary>
        public AlgebraicMultigrid.SparseMatrix ToSparse(double shift)
        {
            var starts = new int[Rows + 1];
            var columns = new List<int>();
            var values = new List<double>();
            for (int i = 0; i < Rows; i++)
            {
                columns.Add(i);
                values.Add(_diagonal[i] + shift);
                int start = _starts?[i] ?? i * Rows, end = _starts?[i + 1] ?? start + Rows;
                for (int at = start; at < end; at++)
                {
                    if (_offDiagonal[at] == 0) continue;
                    columns.Add(_columns?[at] ?? at - start);
                    values.Add(_offDiagonal[at]);
                }

                starts[i + 1] = columns.Count;
            }

            return new AlgebraicMultigrid.SparseMatrix(Rows, Rows, starts, columns.ToArray(), values.ToArray());
        }

        public double[] ToFullMatrix()
        {
            var full = new double[Rows * Rows];
            for (int i = 0; i < Rows; i++)
            {
                int start = _starts?[i] ?? i * Rows, end = _starts?[i + 1] ?? start + Rows;
                for (int at = start; at < end; at++) full[i * Rows + (_columns?[at] ?? at - start)] = _offDiagonal[at];
                full[i * Rows + i] = _diagonal[i];
            }

            return full;
        }
    }
}
