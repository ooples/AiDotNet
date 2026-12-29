using AiDotNet.Helpers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// k-means in double precision: scikit-learn's k-means++ starts, Lloyd's iterations until no row changes its cluster,
/// and the run with the smallest inertia of several. Also the split into large and small clusters by He et al. (2003).
/// </summary>
internal static class ClusterCenters
{
    /// <summary>Clusters <paramref name="n"/> rows of <paramref name="d"/> values.</summary>
    /// <returns>The [k, d] centers, each row's cluster and the number of rows per cluster.</returns>
    public static (double[] Centers, int[] Labels, int[] Sizes) Fit(double[] rows, int n, int d, int k, int nInit,
        int maxIterations, Random random)
    {
        // Rounding errors in the distances depend on the size of the values, so the means are taken out first
        var mean = new double[d];
        for (int i = 0; i < rows.Length; i++) mean[i % d] += rows[i] / n;
        var points = new double[rows.Length];
        for (int i = 0; i < rows.Length; i++) points[i] = rows[i] - mean[i % d];

        var best = (Centers: Array.Empty<double>(), Labels: Array.Empty<int>());
        double bestInertia = double.PositiveInfinity;
        for (int run = 0; run < nInit; run++)
        {
            BuildCancellation.ThrowIfRequested();
            var (centers, labels, inertia) = Lloyd(points, n, d, k, maxIterations,
                PlusPlus(points, n, d, k, random));
            if (run == 0 || inertia < bestInertia)
            {
                best = (centers, labels);
                bestInertia = inertia;
            }
        }

        for (int i = 0; i < best.Centers.Length; i++) best.Centers[i] += mean[i % d];
        var sizes = new int[k];
        foreach (int c in best.Labels) sizes[c]++;
        return (best.Centers, best.Labels, sizes);
    }

    /// <summary>
    /// Which clusters are large. With the clusters sorted by size, the large ones end at a boundary where they hold
    /// <paramref name="alpha"/> of the rows, or where the next cluster is <paramref name="beta"/> times smaller.
    /// </summary>
    /// <param name="sizes">The rows per cluster.</param>
    /// <param name="alpha">The share of the rows.</param>
    /// <param name="beta">The size ratio.</param>
    /// <param name="first">
    /// True takes the first boundary that meets either condition (He et al.); false prefers the first that meets both,
    /// then the first that meets alpha, then the first that meets beta (PyOD).
    /// </param>
    /// <returns>True for a large cluster; every cluster is large when no boundary meets a condition.</returns>
    public static bool[] Large(int[] sizes, double alpha, double beta, bool first)
    {
        int k = sizes.Length;
        double rows = sizes.Sum();
        var order = Enumerable.Range(0, k).OrderByDescending(c => sizes[c]).ToArray();
        int either = 0, both = 0, byAlpha = 0, byBeta = 0;
        long cumulative = 0;
        for (int b = 1; b < k; b++)
        {
            cumulative += sizes[order[b - 1]];
            bool share = cumulative >= rows * alpha;
            bool ratio = sizes[order[b - 1]] >= beta * sizes[order[b]];
            if (either == 0 && (share || ratio)) either = b;
            if (both == 0 && share && ratio) both = b;
            if (byAlpha == 0 && share) byAlpha = b;
            if (byBeta == 0 && ratio) byBeta = b;
        }

        int boundary = first ? either : both > 0 ? both : byAlpha > 0 ? byAlpha : byBeta;
        var large = new bool[k];
        for (int b = 0; b < (boundary > 0 ? boundary : k); b++) large[order[b]] = true;
        return large;
    }

    /// <summary>The chosen centers as rows of a matrix.</summary>
    public static Matrix<T> ToMatrix<T>(double[] centers, int[] chosen, int d)
    {
        var rows = new double[chosen.Length * d];
        for (int c = 0; c < chosen.Length; c++) Array.Copy(centers, chosen[c] * d, rows, c * d, d);
        return AnomalyTensorOps.FromDoubles<T>(rows, chosen.Length, d).ToMatrix();
    }

    /// <summary>
    /// Scores every row from its nearest center and the distance to it. When that center is not in
    /// <paramref name="large"/>, the distance is the one to the nearest center that is.
    /// </summary>
    public static Vector<T> Score<T>(Matrix<T> data, Matrix<T> centers, bool[]? large, Func<int, double, double> score)
        => Score(data, centers, large, (own, _, distance) => score(own, distance));

    /// <summary>As above; the function also gets the center the distance belongs to, as its second argument.</summary>
    public static Vector<T> Score<T>(Matrix<T> data, Matrix<T> centers, bool[]? large, Func<int, int, double, double> score)
    {
        int d = centers.Columns, k = centers.Rows;
        if (data.Columns != d)
        {
            throw new ArgumentException($"Input has {data.Columns} features, but model was fitted with {d} features.", "X");
        }

        var rows = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(data), "X");
        var points = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(centers), "X");
        var scores = new double[data.Rows];
        var cancellation = BuildCancellation.Token;
        CpuParallelSettings.ParallelForOrSerial(0, scores.Length, (long)scores.Length * k * d, i =>
        {
            cancellation.ThrowIfCancellationRequested();
            int own = Nearest(rows, i * d, points, k, d, null, out double distance);
            int measured = large is null || large[own] ? own : Nearest(rows, i * d, points, k, d, large, out distance);
            scores[i] = score(own, measured, distance);
        });
        return RowDistances.ToVector<T>(scores);
    }

    /// <summary>The nearest center of a row (the first on ties) among those allowed, and the distance to it.</summary>
    public static int Nearest(double[] rows, int offset, double[] centers, int k, int d, bool[]? allowed, out double distance)
    {
        int nearest = -1;
        double smallest = double.PositiveInfinity;
        for (int c = 0; c < k; c++)
        {
            if (allowed is not null && !allowed[c]) continue;
            double squared = Squared(rows, offset, centers, c * d, d);
            if (nearest < 0 || squared < smallest)
            {
                nearest = c;
                smallest = squared;
            }
        }

        distance = Math.Sqrt(smallest);
        return nearest;
    }

    // Arthur and Vassilvitskii (2007): each center is drawn with probability proportional to the squared distance from
    // the centers so far; of 2 + ln(k) draws the one that leaves the smallest total is kept.
    private static double[] PlusPlus(double[] points, int n, int d, int k, Random random)
    {
        var centers = new double[k * d];
        var closest = new double[n];
        var candidate = new double[n];
        var kept = new double[n];
        int trials = 2 + (int)Math.Log(k);
        Array.Copy(points, random.Next(n) * d, centers, 0, d);
        double total = 0.0;
        for (int i = 0; i < n; i++)
        {
            closest[i] = Squared(points, i * d, centers, 0, d);
            total += closest[i];
        }

        for (int c = 1; c < k; c++)
        {
            BuildCancellation.ThrowIfRequested();
            double keptTotal = double.PositiveInfinity;
            int keptRow = -1;
            for (int trial = 0; trial < trials; trial++)
            {
                BuildCancellation.ThrowIfRequested();
                double target = random.NextDouble() * total;
                int row = 0;
                double cumulative = closest[0];
                while (cumulative < target && row < n - 1) cumulative += closest[++row];
                double sum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    candidate[i] = Math.Min(closest[i], Squared(points, i * d, points, row * d, d));
                    sum += candidate[i];
                }

                if (keptRow < 0 || sum < keptTotal)
                {
                    keptTotal = sum;
                    keptRow = row;
                    (kept, candidate) = (candidate, kept);
                }
            }

            Array.Copy(points, keptRow * d, centers, c * d, d);
            (closest, kept) = (kept, closest);
            total = keptTotal;
        }

        return centers;
    }

    private static (double[] Centers, int[] Labels, double Inertia) Lloyd(double[] points, int n, int d, int k,
        int maxIterations, double[] centers)
    {
        var labels = new int[n];
        var previous = new int[n];
        var distances = new double[n];
        for (int i = 0; i < n; i++) previous[i] = -1;
        bool settled = false;
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            Assign(points, n, d, k, centers, labels, distances);
            settled = labels.AsSpan().SequenceEqual(previous);
            if (settled) break;
            centers = Means(points, n, d, k, labels, distances);
            (labels, previous) = (previous, labels);
        }

        // After the last allowed iteration the rows still belong to the centers of the step before
        if (!settled) Assign(points, n, d, k, centers, labels, distances);
        double inertia = 0.0;
        for (int i = 0; i < n; i++) inertia += distances[i] * distances[i];
        return (centers, labels, inertia);
    }

    private static void Assign(double[] points, int n, int d, int k, double[] centers, int[] labels, double[] distances)
    {
        var cancellation = BuildCancellation.Token;
        CpuParallelSettings.ParallelForOrSerial(0, n, (long)n * k * d, i =>
        {
            cancellation.ThrowIfCancellationRequested();
            labels[i] = Nearest(points, i * d, centers, k, d, null, out double distance);
            distances[i] = distance;
        });
    }

    // A cluster without rows moves to the row farthest from its center, which leaves the cluster it was in.
    private static double[] Means(double[] points, int n, int d, int k, int[] labels, double[] distances)
    {
        var sums = new double[k * d];
        var counts = new int[k];
        for (int i = 0; i < n; i++)
        {
            BuildCancellation.ThrowIfRequested();
            int c = labels[i];
            counts[c]++;
            for (int j = 0; j < d; j++) sums[c * d + j] += points[i * d + j];
        }

        if (Array.IndexOf(counts, 0) >= 0)
        {
            var farthest = Enumerable.Range(0, n).OrderByDescending(i => distances[i]).ToArray();
            int next = 0;
            for (int c = 0; c < k; c++)
            {
                BuildCancellation.ThrowIfRequested();
                if (counts[c] > 0) continue;
                while (next < n && counts[labels[farthest[next]]] < 2) next++;
                if (next == n) break;
                int row = farthest[next++];
                int donor = labels[row];
                counts[donor]--;
                counts[c] = 1;
                for (int j = 0; j < d; j++)
                {
                    sums[donor * d + j] -= points[row * d + j];
                    sums[c * d + j] = points[row * d + j];
                }
            }
        }

        for (int c = 0; c < k; c++)
        {
            BuildCancellation.ThrowIfRequested();
            for (int j = 0; j < d; j++) sums[c * d + j] /= Math.Max(1, counts[c]);
        }

        return sums;
    }

    private static double Squared(double[] a, int aOffset, double[] b, int bOffset, int d)
    {
        double sum = 0.0;
        for (int j = 0; j < d; j++)
        {
            double difference = a[aOffset + j] - b[bOffset + j];
            sum += difference * difference;
        }

        return sum;
    }
}
