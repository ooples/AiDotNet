namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// LEO-VL's condensed feature grid (Huang et al. 2025, section III-B): voxels of visual features, turned by their height and
/// averaged over each vertical pillar. Lengths are in the unit of the positions.
/// </summary>
internal sealed class CondensedFeatureGrid
{
    private CondensedFeatureGrid(int tokens, int width)
    {
        Count = tokens;
        Features = new double[tokens * width];
        Positions = new double[tokens * 2];
    }

    /// <summary>The number of tokens.</summary>
    public int Count { get; }

    /// <summary>The tokens' features, row by row.</summary>
    public double[] Features { get; }

    /// <summary>The horizontal centers of the tokens' pillars, x and y.</summary>
    public double[] Positions { get; }

    /// <summary>What a vector added to every marked voxel does to the tokens: each value is multiplied by <see cref="AnchorCosine"/>,
    /// and its partner in the rotation by <see cref="AnchorSine"/>. Null when no voxel is marked.</summary>
    public double[]? AnchorCosine { get; private set; }

    /// <summary>See <see cref="AnchorCosine"/>.</summary>
    public double[]? AnchorSine { get; private set; }

    /// <summary>Builds the grid.</summary>
    /// <param name="points">Rows of <paramref name="width"/> features, a mark (1 in the referred region, else 0) and x, y, z.</param>
    /// <param name="width">The number of features, even.</param>
    /// <param name="size">The edge of a voxel.</param>
    /// <param name="most">The most tokens kept: the pillars with the most voxels.</param>
    public static CondensedFeatureGrid Build(double[] points, int width, double size, int most)
    {
        int row = width + 4, half = width / 2;
        var pillars = SceneVoxels.Cells(points, row, size).GroupBy(cell => (cell.Key.X, cell.Key.Y)).ToList();
        if (pillars.Count > most)
        {
            var kept = new HashSet<(long, long)>(pillars.OrderByDescending(pillar => pillar.Count()).Take(most).Select(pillar => pillar.Key));
            pillars = pillars.Where(pillar => kept.Contains(pillar.Key)).ToList();
        }
        var grid = new CondensedFeatureGrid(pillars.Count, width);
        var frequency = Enumerable.Range(0, half).Select(i => Math.Pow(10000, -2.0 * i / width)).ToArray();
        var mean = new double[row];
        for (int token = 0; token < pillars.Count; token++)
        {
            int at = token * width, voxels = pillars[token].Count();
            grid.Positions[2 * token] = (pillars[token].Key.X + 0.5) * size;
            grid.Positions[2 * token + 1] = (pillars[token].Key.Y + 0.5) * size;
            foreach (var voxel in pillars[token])
            {
                Array.Clear(mean, 0, row);
                foreach (int point in voxel.Value)
                    for (int c = 0; c < row; c++) mean[c] += points[point * row + c] / voxel.Value.Count;
                double height = (voxel.Key.Z + 0.5) * size;
                bool marked = mean[width] >= 0.5;
                if (marked && grid.AnchorCosine is null)
                {
                    grid.AnchorCosine = new double[grid.Features.Length];
                    grid.AnchorSine = new double[grid.Features.Length];
                }
                for (int i = 0; i < half; i++)
                {
                    double cos = Math.Cos(height * frequency[i]) / voxels, sin = Math.Sin(height * frequency[i]) / voxels;
                    grid.Features[at + 2 * i] += cos * mean[2 * i] - sin * mean[2 * i + 1];
                    grid.Features[at + 2 * i + 1] += sin * mean[2 * i] + cos * mean[2 * i + 1];
                    if (!marked || grid.AnchorCosine is not { } cosine || grid.AnchorSine is not { } sine) continue;
                    cosine[at + 2 * i] += cos;
                    cosine[at + 2 * i + 1] += cos;
                    sine[at + 2 * i] -= sin;
                    sine[at + 2 * i + 1] += sin;
                }
            }
        }
        return grid;
    }
}
