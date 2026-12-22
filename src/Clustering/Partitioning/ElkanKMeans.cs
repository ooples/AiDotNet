namespace AiDotNet.Clustering.Partitioning;

/// <summary>
/// One run of Elkan's k-means (Elkan 2003, "Using the triangle inequality to accelerate k-means"), as scikit-learn's
/// <c>algorithm='elkan'</c>: the assignments and centers of Lloyd's algorithm from the same start, with distances
/// skipped whenever an upper bound to the row's own center and lower bounds to the others already decide them.
/// </summary>
internal static class ElkanKMeans
{
    private const int RowsPerBlock = 256;

    /// <summary>Runs until the labels stop changing, the summed squared center shift is within the tolerance, or the limit.</summary>
    /// <param name="x">Row-major data, n x d.</param>
    /// <param name="n">Rows.</param>
    /// <param name="d">Columns.</param>
    /// <param name="initial">Row-major initial centers, k x d; not modified.</param>
    /// <param name="k">Clusters.</param>
    /// <param name="maxIterations">Iteration limit.</param>
    /// <param name="tolerance">Absolute tolerance on the summed squared center shift.</param>
    /// <param name="weights">Weight of each row, or null when every row weighs 1.</param>
    public static (double[] Centers, int[] Labels, int Iterations) Fit(
        double[] x, int n, int d, double[] initial, int k, int maxIterations, double tolerance, double[]? weights = null)
    {
        var run = new Run(x, n, d, (double[])initial.Clone(), k, weights);
        run.InitializeBounds();
        int[]? previous = null;
        int iterations = 0;
        while (iterations < maxIterations)
        {
            run.Assign();
            double shift = run.MoveCenters();
            iterations++;
            if (previous is not null && run.Labels.AsSpan().SequenceEqual(previous))
            {
                return (run.Centers, run.Labels, iterations);
            }

            if (shift <= tolerance) break;
            previous = (int[])run.Labels.Clone();
        }

        // Stopped by the tolerance or the limit: label the rows by the centers returned.
        run.Assign();
        return (run.Centers, run.Labels, iterations);
    }

    /// <summary>
    /// Weighted mean of each cluster's rows. A cluster without weight takes the row farthest from its own center (the next
    /// farthest for the next empty cluster), as scikit-learn relocates empty clusters.
    /// </summary>
    /// <param name="sums">Per-cluster weighted sums of the rows, k x d; replaced by the new centers.</param>
    /// <param name="totals">Total weight per cluster; updated for the relocated rows.</param>
    /// <param name="labels">Cluster of each row.</param>
    /// <param name="row">Copies a row of the data into a buffer.</param>
    /// <param name="distances">Distance (or any increasing function of it) of each row to its own old center; read only when a cluster is empty.</param>
    /// <param name="k">Clusters.</param>
    /// <param name="d">Columns.</param>
    /// <param name="weights">Weight of each row, or null when every row weighs 1.</param>
    public static void AverageAndRelocate(
        double[] sums, double[] totals, int[] labels, Action<int, double[]> row, Func<double[]> distances, int k, int d,
        double[]? weights = null)
    {
        var empty = new List<int>();
        for (int c = 0; c < k; c++)
        {
            if (totals[c] == 0.0) empty.Add(c);
        }

        if (empty.Count > 0)
        {
            var toCenter = distances();
            var farthest = Enumerable.Range(0, toCenter.Length)
                .OrderByDescending(i => toCenter[i]).ThenBy(i => i).Take(empty.Count).ToArray();

            // Every row sits on its center: fewer distinct rows than clusters, so there is nothing to relocate to.
            if (farthest.Length > 0 && toCenter[farthest[0]] > 0.0)
            {
                var moved = new double[d];
                for (int e = 0; e < farthest.Length; e++)
                {
                    int from = labels[farthest[e]];
                    int to = empty[e];
                    double weight = weights is null ? 1.0 : weights[farthest[e]];
                    row(farthest[e], moved);
                    for (int j = 0; j < d; j++)
                    {
                        sums[from * d + j] -= moved[j] * weight;
                        sums[to * d + j] = moved[j] * weight;
                    }

                    totals[from] -= weight;
                    totals[to] = weight;
                }
            }
        }

        int largest = 0;
        for (int c = 0; c < k; c++)
        {
            if (totals[c] > totals[largest]) largest = c;
            for (int j = 0; j < d && totals[c] > 0.0; j++) sums[c * d + j] /= totals[c];
        }

        // Still empty: placed on the largest cluster's center instead of the origin, as scikit-learn does.
        for (int c = 0; c < k; c++)
        {
            if (!(totals[c] > 0.0)) Array.Copy(sums, largest * d, sums, c * d, d);
        }
    }

    private static double Distance(double[] a, int i, double[] b, int j, int d)
    {
        double sum = 0.0;
        for (int c = 0; c < d; c++)
        {
            double difference = a[i + c] - b[j + c];
            sum += difference * difference;
        }

        return Math.Sqrt(sum);
    }

    private sealed class Run
    {
        private readonly double[] _x;
        private readonly int _n;
        private readonly int _d;
        private readonly int _k;
        private readonly double[] _upper;
        private readonly double[] _lower;
        private readonly double[] _halfBetween;
        private readonly double[] _halfToNext;
        private readonly double[]? _weights;

        public Run(double[] x, int n, int d, double[] centers, int k, double[]? weights)
        {
            _x = x;
            _n = n;
            _d = d;
            _k = k;
            _weights = weights;
            Centers = centers;
            Labels = new int[n];
            _upper = new double[n];
            _lower = new double[checked(n * k)];
            _halfBetween = new double[k * k];
            _halfToNext = new double[k];
        }

        public double[] Centers { get; private set; }

        public int[] Labels { get; }

        /// <summary>Assigns every row to its nearest initial center and sets the bounds.</summary>
        public void InitializeBounds()
        {
            MeasureCenters();
            ForBlocks((start, end) =>
            {
                for (int i = start; i < end; i++)
                {
                    int best = 0;
                    double nearest = Distance(_x, i * _d, Centers, 0, _d);
                    _lower[i * _k] = nearest;
                    for (int c = 1; c < _k; c++)
                    {
                        // Otherwise the triangle inequality rules c out, and its lower bound stays 0.
                        if (!(nearest > _halfBetween[best * _k + c])) continue;
                        double distance = Distance(_x, i * _d, Centers, c * _d, _d);
                        _lower[i * _k + c] = distance;
                        if (distance < nearest)
                        {
                            nearest = distance;
                            best = c;
                        }
                    }

                    Labels[i] = best;
                    _upper[i] = nearest;
                }
            });
        }

        /// <summary>Reassigns the rows whose bounds do not already prove their center is the nearest.</summary>
        public void Assign() => ForBlocks((start, end) =>
        {
            for (int i = start; i < end; i++)
            {
                int label = Labels[i];
                double upper = _upper[i];
                if (_halfToNext[label] >= upper) continue;

                bool tight = false;
                int bounds = i * _k;
                for (int c = 0; c < _k; c++)
                {
                    if (c == label || upper <= _lower[bounds + c] || upper <= _halfBetween[label * _k + c]) continue;
                    if (!tight)
                    {
                        upper = Distance(_x, i * _d, Centers, label * _d, _d);
                        _lower[bounds + label] = upper;
                        tight = true;
                        if (upper <= _lower[bounds + c] || upper <= _halfBetween[label * _k + c]) continue;
                    }

                    double distance = Distance(_x, i * _d, Centers, c * _d, _d);
                    _lower[bounds + c] = distance;
                    if (distance < upper)
                    {
                        label = c;
                        upper = distance;
                    }
                }

                Labels[i] = label;
                _upper[i] = upper;
            }
        });

        /// <summary>Moves the centers to their rows' means, updates the bounds, and returns the summed squared shift.</summary>
        public double MoveCenters()
        {
            var next = new double[_k * _d];
            var totals = new double[_k];
            for (int i = 0; i < _n; i++)
            {
                int target = Labels[i] * _d, source = i * _d;
                double weight = _weights is null ? 1.0 : _weights[i];
                totals[Labels[i]] += weight;
                for (int j = 0; j < _d; j++) next[target + j] += weight * _x[source + j];
            }

            AverageAndRelocate(
                next, totals, Labels, (i, buffer) => Array.Copy(_x, i * _d, buffer, 0, _d), ToOwnCenters, _k, _d, _weights);

            var shift = new double[_k];
            double total = 0.0;
            for (int c = 0; c < _k; c++)
            {
                shift[c] = Distance(Centers, c * _d, next, c * _d, _d);
                total += shift[c] * shift[c];
            }

            Centers = next;
            MeasureCenters();
            ForBlocks((start, end) =>
            {
                for (int i = start; i < end; i++)
                {
                    _upper[i] += shift[Labels[i]];
                    for (int c = 0; c < _k; c++) _lower[i * _k + c] = Math.Max(0.0, _lower[i * _k + c] - shift[c]);
                }
            });
            return total;
        }

        private double[] ToOwnCenters()
        {
            var distances = new double[_n];
            for (int i = 0; i < _n; i++) distances[i] = Distance(_x, i * _d, Centers, Labels[i] * _d, _d);
            return distances;
        }

        private void MeasureCenters()
        {
            for (int a = 0; a < _k; a++)
            {
                double next = double.PositiveInfinity;
                for (int b = 0; b < _k; b++)
                {
                    double half = a == b ? 0.0 : 0.5 * Distance(Centers, a * _d, Centers, b * _d, _d);
                    _halfBetween[a * _k + b] = half;
                    if (a != b) next = Math.Min(next, half);
                }

                _halfToNext[a] = next;
            }
        }

        private void ForBlocks(Action<int, int> body)
        {
            int blocks = (_n + RowsPerBlock - 1) / RowsPerBlock;
            AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, blocks, (long)_n * _k * _d, block =>
                body(block * RowsPerBlock, Math.Min(_n, (block + 1) * RowsPerBlock)));
        }
    }
}
