namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// Scene-LLM's hybrid point-voxel representation (Fu et al. 2024, section 4.1). Points are rows whose last three values are the
/// position; every other value is averaged with it.
/// </summary>
internal static class SceneVoxels
{
    /// <summary>One row for every voxel with points, in the order of the grid: the mean of its largest cluster.</summary>
    /// <param name="points">The points, row by row.</param>
    /// <param name="width">The values of a point.</param>
    /// <param name="size">The edge of a voxel.</param>
    /// <param name="neighbors">How many nearest neighbors join a point's cluster.</param>
    public static double[] Average(double[] points, int width, double size, int neighbors)
    {
        var voxels = Cells(points, width, size);
        var means = new double[voxels.Count * width];
        int row = 0;
        foreach (var members in voxels.Values)
        {
            var cluster = LargestCluster(points, width, members, neighbors);
            foreach (int point in cluster)
                for (int c = 0; c < width; c++) means[row * width + c] += points[point * width + c];
            for (int c = 0; c < width; c++) means[row * width + c] /= cluster.Count;
            row++;
        }
        return means;
    }

    /// <summary>The paper's equation 1: the voxels of <paramref name="frame"/> replace those of <paramref name="scene"/>, both
    /// already averaged; the others stay.</summary>
    public static double[] Update(double[] scene, double[] frame, int width, double size)
    {
        var rows = new SortedDictionary<(long X, long Y, long Z), (double[] Values, int Row)>();
        foreach (var values in new[] { scene, frame })
            foreach (var cell in Cells(values, width, size)) rows[cell.Key] = (values, cell.Value[0]);
        var updated = new double[rows.Count * width];
        int at = 0;
        foreach (var (values, row) in rows.Values)
        {
            Array.Copy(values, row * width, updated, at, width);
            at += width;
        }
        return updated;
    }

    /// <summary>The points of every voxel that has some, in the order of the grid.</summary>
    public static SortedDictionary<(long X, long Y, long Z), List<int>> Cells(double[] points, int width, double size)
    {
        var cells = new SortedDictionary<(long X, long Y, long Z), List<int>>();
        for (int i = 0; i < points.Length / width; i++)
        {
            int at = (i + 1) * width - 3;
            long Cell(int axis)
            {
                double cell = Math.Floor(points[at + axis] / size);
                return Math.Abs(cell) < 1e15 ? (long)cell : throw new ArgumentException($"Point {i} has no finite position.", nameof(points));
            }
            var key = (Cell(0), Cell(1), Cell(2));
            if (!cells.TryGetValue(key, out var members)) cells[key] = members = new List<int>();
            members.Add(i);
        }
        return cells;
    }

    // The largest part of the graph that joins every point with its nearest neighbors in the voxel; of equal ones the first.
    private static List<int> LargestCluster(double[] points, int width, List<int> members, int neighbors)
    {
        int n = members.Count;
        if (n <= neighbors + 1) return members;   // everyone is everyone's neighbor
        var parent = Enumerable.Range(0, n).ToArray();
        int Root(int i)
        {
            while (parent[i] != i) i = parent[i] = parent[parent[i]];
            return i;
        }
        var distances = new double[n];
        var order = new int[n];
        for (int i = 0; i < n; i++)
        {
            int a = (members[i] + 1) * width - 3;
            for (int j = 0; j < n; j++)
            {
                int b = (members[j] + 1) * width - 3;
                double x = points[a] - points[b], y = points[a + 1] - points[b + 1], z = points[a + 2] - points[b + 2];
                distances[j] = i == j ? -1 : x * x + y * y + z * z;
                order[j] = j;
            }
            Array.Sort(distances, order);
            for (int k = 1; k <= neighbors; k++) parent[Root(order[k])] = Root(i);
        }
        return Enumerable.Range(0, n).GroupBy(Root).OrderByDescending(group => group.Count()).ThenBy(group => group.Min())
            .First().Select(i => members[i]).ToList();
    }
}
