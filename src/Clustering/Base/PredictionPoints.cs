using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;

namespace AiDotNet.Clustering.Base;

/// <summary>Points that stand for fitted clusters, so that the nearest one gives every training row its fitted label.</summary>
internal static class PredictionPoints
{
    // Halving the distance to the row every few rounds makes the last points almost equal to their rows, which ends the search.
    private const int MostRounds = 160;
    private const int RoundsPerDistance = 4;

    // Its own cluster must be nearer by this share, so that rounding in another batch size does not change a label.
    private const double Margin = 1e-6;

    /// <summary>K-means centers inside each cluster, shared out by the number of rows, with at least one for each cluster.</summary>
    public static (Matrix<T> Points, int[] Owners) Inside<T>(Matrix<T> x, int[] labels, int wanted)
    {
        var points = new List<double>();
        var owners = new List<int>();
        foreach (var cluster in Enumerable.Range(0, labels.Length).GroupBy(row => labels[row]).OrderBy(cluster => cluster.Key))
        {
            var members = ClusteringTensorOps.SelectRows(x, cluster.ToArray());
            int count = (int)Math.Min(members.Rows, Math.Max(1, Math.Round((double)wanted * members.Rows / x.Rows)));
            var centers = count == 1 ? Array.Empty<double>() : SharedCenters(members, count);
            if (centers.Length == 0)
            {
                centers = HostDoubles.Of(ClusteringTensorOps.ClusterMeans(
                    members, ClusteringTensorOps.FromIntArray<T>(new int[members.Rows]), 1, out _));
            }

            points.AddRange(centers);
            owners.AddRange(Enumerable.Repeat(cluster.Key, centers.Length / x.Columns));
        }

        return (HostDoubles.ToMatrix<T>(points.ToArray(), owners.Count, x.Columns), owners.ToArray());
    }

    // A center with a single row would be that row, so it is left out.
    private static double[] SharedCenters<T>(Matrix<T> members, int count)
    {
        var means = new KMeans<T>(new KMeansOptions<T> { NumClusters = count, NumInitializations = 1, Seed = 0 });
        means.Train(members);
        if (means.Labels is null || means.ClusterCenters is not { } centers) return Array.Empty<double>();

        var sizes = ClusteringTensorOps.CountIds(ClusteringTensorOps.ToIntArray(means.Labels), centers.Rows);
        var shared = Enumerable.Range(0, centers.Rows).Where(center => sizes[center] > 1).ToArray();
        return shared.Length == 0 ? Array.Empty<double>() : HostDoubles.Of(ClusteringTensorOps.SelectRows(centers, shared));
    }

    /// <summary>
    /// Adds points until the nearest one gives every training row its label. A point is put between a row with a wrong
    /// label and the nearest point of its own cluster, not on the row itself.
    /// </summary>
    /// <param name="unmatched">
    /// The number of rows that keep a wrong label, because the metric sees no difference between them and rows of another cluster.
    /// </param>
    public static (Matrix<T> Points, int[] Owners) MatchLabels<T>(
        Matrix<T> x, int[] labels, Matrix<T> points, int[] owners, IDistanceMetric<T> metric, out int unmatched)
    {
        int n = x.Rows, d = x.Columns;
        var rows = HostDoubles.Of(x);
        var distance = ClusterRowDistances.Between(metric, d);
        var all = new List<double>(HostDoubles.Of(points));
        var allOwners = new List<int>(owners);
        // Per row: the nearest point of all, of its own cluster and of the others. The first uses the distances of T that
        // Predict compares, so that both decide alike.
        var nearest = new double[n];
        var nearestOwner = new int[n];
        var own = new double[n];
        var ownPoint = new int[n];
        var other = new double[n];
        for (int i = 0; i < n; i++) nearest[i] = own[i] = other[i] = double.PositiveInfinity;

        int from = 0;
        double share = 0.5;
        int[] wrong = Array.Empty<int>();
        for (int round = 1; ; round++)
        {
            Update(HostDoubles.ToMatrix<T>(all.Skip(from * d).ToArray(), allOwners.Count - from, d), from);
            from = allOwners.Count;
            wrong = Enumerable.Range(0, n).Where(row => !(own[row] < other[row] * (1 - Margin))).ToArray();
            if (wrong.Length == 0 || round > MostRounds) break;
            if (round % RoundsPerDistance == 0) share /= 2;
            Add(wrong, share);
            if (allOwners.Count == from) break;
        }

        unmatched = wrong.Count(row => nearestOwner[row] != labels[row]);
        return (HostDoubles.ToMatrix<T>(all.ToArray(), allOwners.Count, d), allOwners.ToArray());

        void Update(Matrix<T> added, int first)
        {
            var distances = HostDoubles.Of(metric.ComputePairwise(x, added));
            int count = added.Rows;
            for (int i = 0; i < n; i++)
            {
                for (int p = 0; p < count; p++)
                {
                    double value = distances[i * count + p];
                    int owner = allOwners[first + p];
                    if (value < nearest[i]) (nearest[i], nearestOwner[i]) = (value, owner);
                    if (owner != labels[i]) other[i] = Math.Min(other[i], value);
                    else if (value < own[i]) (own[i], ownPoint[i]) = (value, first + p);
                }
            }
        }

        // The rows furthest from the other clusters come first: their points can serve other wrong rows too.
        void Add(int[] rowsToServe, double part)
        {
            var served = new HashSet<int>();
            var point = new double[d];
            foreach (int row in rowsToServe.OrderByDescending(row => other[row]))
            {
                if (served.Contains(row) || !(other[row] > 0) || double.IsInfinity(other[row])) continue;
                // The metric may not grow evenly along the line, so the step is halved until the row is close enough.
                double step = double.IsInfinity(own[row]) || own[row] <= 0 ? 0 : Math.Min(1, part * other[row] / own[row]);
                for (int attempt = 0; ; attempt++)
                {
                    for (int c = 0; c < d; c++)
                    {
                        double value = rows[row * d + c];
                        point[c] = step > 0 ? value + step * (all[ownPoint[row] * d + c] - value) : value;
                    }

                    if (step == 0 || distance(rows, row * d, point, 0) < other[row]) break;
                    step = attempt < 30 ? step / 2 : 0;
                }

                all.AddRange(point);
                allOwners.Add(labels[row]);
                foreach (int candidate in rowsToServe)
                {
                    if (labels[candidate] == labels[row] && !served.Contains(candidate)
                        && distance(rows, candidate * d, point, 0) < other[candidate])
                    {
                        served.Add(candidate);
                    }
                }
            }
        }
    }
}
