namespace AiDotNet.ComputerVision.Segmentation.PointCloud;

/// <summary>
/// The row capacities a compiled point-cloud step pads its levels to. A compiled plan has fixed shapes, and the number of
/// occupied voxels changes with every batch, so each batch is rounded up to one of a few capacity vectors and the plans
/// are reused by every batch that fits the same one.
/// </summary>
/// <remarks>
/// <para>
/// A new vector takes each size with an eighth of headroom, rounded up to a quarter-power-of-two step, and never above the
/// size's own limit (every point in a voxel of its own). A batch reuses the smallest vector it fits, unless that one is
/// more than <see cref="MaxWaste"/> times its size and few vectors exist yet.
/// </para>
/// <para>
/// A closure objective whose structure changes more than <c>ClosureObjectiveState.MaxEarlyFailures</c> times in its first
/// steps stops being cached. The third vector of an input shape is therefore grown to twice the largest size seen, so
/// only a batch that outgrows even that adds a fourth. As many vectors are kept as the trainer keeps plans
/// (<see cref="MaxBuckets"/>), least recently used dropped first.
/// </para>
/// </remarks>
internal sealed class PointCloudBuckets
{
    /// <summary>One vector per plan the closure path keeps.</summary>
    internal const int MaxBuckets = 4;

    private const int MinimumRows = 16;
    private const int BucketsBeforeGrowth = 2;
    private const long MaxWaste = 4;

    // Most recently used first.
    private readonly List<(int[] Key, int[] Capacity)> _buckets = new();

    /// <summary>Batches that fitted a vector already in use.</summary>
    internal int Hits { get; private set; }

    /// <summary>Batches that needed a new vector, each of which compiles one plan.</summary>
    internal int Misses { get; private set; }

    /// <summary>Vectors currently kept.</summary>
    internal int Count => _buckets.Count;

    /// <summary>The capacities for a batch.</summary>
    /// <param name="key">What else fixes the plan's shapes (point and cloud counts); vectors are shared only within one key.</param>
    /// <param name="need">The batch's sizes.</param>
    /// <param name="limit">The largest value each size can take for this key.</param>
    internal int[] Select(int[] key, int[] need, int[] limit)
    {
        if (need.Length != limit.Length) throw new ArgumentException("Every size needs a limit.", nameof(limit));
        int same = 0, best = -1;
        long bestTotal = long.MaxValue;
        for (int i = 0; i < _buckets.Count; i++)
        {
            var (bucketKey, capacity) = _buckets[i];
            if (capacity.Length != need.Length || !bucketKey.SequenceEqual(key)) continue;
            same++;
            long total = Total(capacity);
            if (total >= bestTotal || !Fits(need, capacity)) continue;
            best = i;
            bestTotal = total;
        }

        if (best >= 0 && (same > BucketsBeforeGrowth || bestTotal <= MaxWaste * Total(need)))
        {
            Hits++;
            var hit = _buckets[best];
            _buckets.RemoveAt(best);
            _buckets.Insert(0, hit);
            return hit.Capacity;
        }

        Misses++;
        var created = new int[need.Length];
        for (int d = 0; d < need.Length; d++) created[d] = Round(need[d]);
        if (same >= BucketsBeforeGrowth)
        {
            foreach (var (bucketKey, capacity) in _buckets)
            {
                if (capacity.Length != need.Length || !bucketKey.SequenceEqual(key)) continue;
                for (int d = 0; d < created.Length; d++) created[d] = Math.Max(created[d], capacity[d]);
            }

            for (int d = 0; d < created.Length; d++) created[d] = (int)Math.Min(int.MaxValue, 2L * created[d]);
        }

        for (int d = 0; d < created.Length; d++) created[d] = Math.Max(need[d], Math.Min(created[d], limit[d]));
        _buckets.Insert(0, ((int[])key.Clone(), created));
        if (_buckets.Count > MaxBuckets) _buckets.RemoveAt(_buckets.Count - 1);
        return created;
    }

    /// <summary>A size with an eighth of headroom, on the ladder 16, 20, 24, 28, 32, 40, 48, ...</summary>
    internal static int Round(int need)
    {
        long wanted = need + (need + 7L) / 8;
        if (wanted <= MinimumRows) return MinimumRows;
        long power = MinimumRows;
        while (power * 2 < wanted) power *= 2;
        long step = power / 4;
        return (int)Math.Min(int.MaxValue, (wanted + step - 1) / step * step);
    }

    private static bool Fits(int[] need, int[] capacity)
    {
        for (int d = 0; d < need.Length; d++)
            if (need[d] > capacity[d]) return false;
        return true;
    }

    private static long Total(int[] sizes)
    {
        long total = 0;
        foreach (int size in sizes) total += size;
        return total;
    }
}
