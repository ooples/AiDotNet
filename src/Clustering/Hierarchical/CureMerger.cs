namespace AiDotNet.Clustering.Hierarchical;

/// <summary>
/// The merging of CURE (Guha, Rastogi and Shim 1998): clusters are joined by the distance between their closest
/// representative points, which are scattered rows pulled toward the cluster mean.
/// </summary>
internal sealed class CureMerger
{
    private const int ParallelFrom = 256;

    private readonly double[] _rows;
    private readonly int _columns;
    private readonly int _representatives;
    private readonly double _shrink;
    private readonly Func<double[], int, double[], int, double> _distance;

    /// <param name="rows">All rows, one after the other.</param>
    /// <param name="columns">The number of columns.</param>
    /// <param name="representatives">The largest number of representatives per cluster.</param>
    /// <param name="shrink">The part of the way to the mean that each representative moves.</param>
    /// <param name="distance">The distance between two points, each given by an array and where the point starts in it.</param>
    public CureMerger(
        double[] rows, int columns, int representatives, double shrink, Func<double[], int, double[], int, double> distance)
    {
        _rows = rows;
        _columns = columns;
        _representatives = representatives;
        _shrink = shrink;
        _distance = distance;
    }

    /// <summary>Makes one cluster of each row.</summary>
    public List<Cluster> Singles(IEnumerable<int> rows)
        => rows.Select(row =>
        {
            var point = new double[_columns];
            Array.Copy(_rows, row * _columns, point, 0, _columns);
            return new Cluster(new[] { row }, point, point);
        }).ToList();

    /// <summary>Joins the two closest clusters until <paramref name="count"/> are left.</summary>
    public void Merge(List<Cluster> clusters, int count)
    {
        if (clusters.Count <= count) return;
        ForEach(clusters.Count, i => FindClosest(clusters[i], clusters));
        while (clusters.Count > count)
        {
            BuildCancellation.ThrowIfRequested();
            var first = clusters[0];
            foreach (var cluster in clusters)
            {
                if (cluster.Distance < first.Distance) first = cluster;
            }

            var second = first.Closest ?? throw new InvalidOperationException(
                "The distance metric gives no finite distance between the remaining clusters.");
            var joined = Join(first, second);
            clusters.Remove(first);
            clusters.Remove(second);
            var toJoined = new double[clusters.Count];
            ForEach(clusters.Count, i =>
            {
                var cluster = clusters[i];
                double distance = toJoined[i] = Distance(cluster, joined);
                bool lost = cluster.Closest == first || cluster.Closest == second;
                if (distance < cluster.Distance || (lost && distance == cluster.Distance))
                {
                    cluster.Closest = joined;
                    cluster.Distance = distance;
                }
                else if (lost)
                {
                    FindClosest(cluster, clusters);
                    if (distance < cluster.Distance)
                    {
                        cluster.Closest = joined;
                        cluster.Distance = distance;
                    }
                }
            });

            for (int i = 0; i < toJoined.Length; i++)
            {
                if (!(toJoined[i] < joined.Distance)) continue;
                joined.Closest = clusters[i];
                joined.Distance = toJoined[i];
            }

            clusters.Add(joined);
        }
    }

    /// <summary>
    /// Removes clusters of at most <paramref name="size"/> rows, smallest first, and of equal ones the most isolated first.
    /// At least <paramref name="keep"/> clusters stay.
    /// </summary>
    public void RemoveSmall(List<Cluster> clusters, int size, int keep)
    {
        int allowed = clusters.Count - keep;
        if (allowed <= 0) return;
        ForEach(clusters.Count, i => FindClosest(clusters[i], clusters));
        foreach (var small in clusters.Where(cluster => cluster.Rows.Length <= size)
            .OrderBy(cluster => cluster.Rows.Length).ThenByDescending(cluster => cluster.Distance).Take(allowed).ToList())
        {
            clusters.Remove(small);
        }
    }

    private static void ForEach(int count, Action<int> action)
    {
        if (count >= ParallelFrom)
        {
            Parallel.For(0, count, action);
            return;
        }

        for (int i = 0; i < count; i++) action(i);
    }

    private void FindClosest(Cluster cluster, List<Cluster> others)
    {
        cluster.Closest = null;
        cluster.Distance = double.PositiveInfinity;
        foreach (var other in others)
        {
            if (other == cluster) continue;
            double distance = Distance(cluster, other);
            if (!(distance < cluster.Distance)) continue;
            cluster.Closest = other;
            cluster.Distance = distance;
        }
    }

    private double Distance(Cluster a, Cluster b)
    {
        double smallest = double.PositiveInfinity;
        for (int i = 0; i < a.Representatives.Length; i += _columns)
        {
            for (int j = 0; j < b.Representatives.Length; j += _columns)
            {
                double distance = _distance(a.Representatives, i, b.Representatives, j);
                if (distance < smallest) smallest = distance;
            }
        }

        return smallest;
    }

    private Cluster Join(Cluster a, Cluster b)
    {
        var rows = new int[a.Rows.Length + b.Rows.Length];
        a.Rows.CopyTo(rows, 0);
        b.Rows.CopyTo(rows, a.Rows.Length);
        var mean = new double[_columns];
        for (int c = 0; c < _columns; c++) mean[c] = (a.Rows.Length * a.Mean[c] + b.Rows.Length * b.Mean[c]) / rows.Length;

        // The row farthest from the mean, then each time the row farthest from those already chosen.
        var chosen = new List<int>();
        var nearest = new double[rows.Length];
        for (int i = 0; i < rows.Length; i++) nearest[i] = _distance(_rows, rows[i] * _columns, mean, 0);
        while (chosen.Count < Math.Min(_representatives, rows.Length))
        {
            int farthest = 0;
            for (int i = 1; i < rows.Length; i++)
            {
                if (nearest[i] > nearest[farthest]) farthest = i;
            }

            // Every other row is a copy of a chosen one.
            if (chosen.Count > 0 && !(nearest[farthest] > 0)) break;
            int start = rows[farthest] * _columns;
            for (int i = 0; i < rows.Length; i++)
            {
                double distance = _distance(_rows, rows[i] * _columns, _rows, start);
                nearest[i] = chosen.Count == 0 ? distance : Math.Min(nearest[i], distance);
            }

            chosen.Add(start);
        }

        var representatives = new double[chosen.Count * _columns];
        for (int i = 0, at = 0; i < chosen.Count; i++)
        {
            for (int c = 0; c < _columns; c++, at++)
            {
                double value = _rows[chosen[i] + c];
                representatives[at] = value + _shrink * (mean[c] - value);
            }
        }

        return new Cluster(rows, mean, representatives);
    }

    internal sealed class Cluster
    {
        public Cluster(int[] rows, double[] mean, double[] representatives)
        {
            Rows = rows;
            Mean = mean;
            Representatives = representatives;
        }

        public int[] Rows { get; }

        public double[] Mean { get; }

        /// <summary>The representative points, one after the other.</summary>
        public double[] Representatives { get; }

        public Cluster? Closest { get; set; }

        public double Distance { get; set; } = double.PositiveInfinity;
    }
}
