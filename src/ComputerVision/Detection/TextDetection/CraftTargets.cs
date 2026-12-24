namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>
/// CRAFT's training targets, drawn as in the training code its authors published with EasyOCR (Apache-2.0): a round Gaussian is
/// warped into every character's box and into the box between every two neighbouring characters.
/// </summary>
internal static class CraftTargets
{
    /// <summary>The side of the square the Gaussian is sampled on before it is warped.</summary>
    private const int Side = 200;

    /// <summary>What a coordinate may lack to a whole number and still count as it, so that rounding errors do not move a box by a pixel.</summary>
    private const double Slack = 1e-6;

    /// <summary>The Gaussian, 1 in the middle and 0 outside its inscribed circle.</summary>
    /// <param name="deviation">Its standard deviation as a fraction of the square's side.</param>
    public static double[,] Gaussian(double deviation)
    {
        var map = new double[Side, Side];
        double variance = deviation * Side * deviation * Side;
        const int centre = Side / 2;
        for (int y = 0; y < Side; y++)
            for (int x = 0; x < Side; x++)
            {
                int squared = ((y - centre) * (y - centre)) + ((x - centre) * (x - centre));
                if (squared <= centre * centre) map[y, x] = Math.Exp(-squared / (2 * variance));
            }
        return map;
    }

    /// <summary>
    /// Draws the Gaussian into a box after moving the box's corners away from the meeting point of its diagonals. Where Gaussians
    /// overlap, the larger value counts. A box that leaves the map is not drawn.
    /// </summary>
    /// <param name="map">The map to draw on.</param>
    /// <param name="gaussian">The Gaussian.</param>
    /// <param name="box">The box's corners, clockwise.</param>
    /// <param name="enlargement">How far each corner moves, as a fraction of its distance from the middle.</param>
    public static void Draw(double[,] map, double[,] gaussian, IReadOnlyList<(double X, double Y)> box, double enlargement)
    {
        int height = map.GetLength(0), width = map.GetLength(1);
        int first = 0;
        for (int i = 1; i < 4; i++) if (box[i].X + box[i].Y < box[first].X + box[first].Y) first = i;
        var corners = Enumerable.Range(0, 4).Select(i => box[(first + i) % 4]).ToArray();

        // The published code writes a line as y = k x + b and keeps k finite with this constant.
        static double Slope((double X, double Y) a, (double X, double Y) b) => (b.Y - a.Y) / (b.X - a.X + 1e-7);
        double k1 = Slope(corners[0], corners[2]), b1 = corners[0].Y - (k1 * corners[0].X);
        double k2 = Slope(corners[3], corners[1]), b2 = corners[3].Y - (k2 * corners[3].X);
        double middleX = (b2 - b1) / (k1 - k2);
        var middle = (X: middleX, Y: (k1 * middleX) + b1);
        if (double.IsNaN(middle.X) || double.IsInfinity(middle.X)) return;

        var quad = new (double X, double Y)[4];
        for (int i = 0; i < 4; i++)
        {
            // The slope is taken from the left end to the right one.
            bool isLeft = i is 0 or 3;
            double angle = Math.Abs(Math.Atan(isLeft ? Slope(corners[i], middle) : Slope(middle, corners[i])));
            double distance = Math.Sqrt(Math.Pow(corners[i].X - middle.X, 2) + Math.Pow(corners[i].Y - middle.Y, 2));
            double dx = Math.Cos(angle) * enlargement * distance, dy = Math.Sin(angle) * enlargement * distance;
            double x = isLeft ? Math.Max(0, corners[i].X - dx) : Math.Min(width, corners[i].X + dx);
            double y = i < 2 ? Math.Max(0, corners[i].Y - dy) : Math.Min(height, corners[i].Y + dy);
            quad[i] = (Math.Truncate(x + Slack), Math.Truncate(y + Slack));
        }
        if (quad.Any(p => p.X < 0 || p.Y < 0 || p.X > width || p.Y > height)) return;
        if (TextTargetGeometry.InverseQuadMapping(quad) is not { } inverse) return;

        int x0 = (int)quad.Min(p => p.X), x1 = (int)quad.Max(p => p.X), y0 = (int)quad.Min(p => p.Y), y1 = (int)quad.Max(p => p.Y);
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++)
            {
                var (u, v) = inverse(x, y);
                double value = Sample(gaussian, u * Side, v * Side);
                if (value > map[y, x]) map[y, x] = value;
            }
    }

    /// <summary>Bilinear interpolation, with zeros outside the map.</summary>
    internal static double Sample(double[,] map, double x, double y)
    {
        int height = map.GetLength(0), width = map.GetLength(1);
        if (!(x > -1 && y > -1 && x < width && y < height)) return 0;
        int left = (int)Math.Floor(x), top = (int)Math.Floor(y);
        double fx = x - left, fy = y - top;
        double At(int row, int column) => row >= 0 && row < height && column >= 0 && column < width ? map[row, column] : 0;
        return (((At(top, left) * (1 - fx)) + (At(top, left + 1) * fx)) * (1 - fy)) + (((At(top + 1, left) * (1 - fx)) + (At(top + 1, left + 1) * fx)) * fy);
    }

    /// <summary>The box between two characters: the middles of the triangles its diagonals cut off each one's upper and lower edge.</summary>
    public static (double X, double Y)[] LinkBox(IReadOnlyList<(double X, double Y)> a, IReadOnlyList<(double X, double Y)> b)
    {
        static (double X, double Y) Middle(IReadOnlyList<(double X, double Y)> box, int corner)
            => ((box[corner].X + box[corner + 1].X + box.Average(p => p.X)) / 3, (box[corner].Y + box[corner + 1].Y + box.Average(p => p.Y)) / 3);
        return new[] { Middle(a, 0), Middle(b, 0), Middle(b, 2), Middle(a, 2) };
    }

    /// <summary>Halves both sides of a map of even size as OpenCV's cubic resize does.</summary>
    public static double[,] Halve(double[,] map)
    {
        int height = map.GetLength(0), width = map.GetLength(1);
        double[] weights = { -0.09375, 0.59375, 0.59375, -0.09375 };
        var narrow = new double[height, width / 2];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width / 2; x++)
                for (int k = 0; k < 4; k++) narrow[y, x] += weights[k] * map[y, Math.Min(Math.Max((2 * x) + k - 1, 0), width - 1)];
        var half = new double[height / 2, width / 2];
        for (int y = 0; y < height / 2; y++)
            for (int x = 0; x < width / 2; x++)
                for (int k = 0; k < 4; k++) half[y, x] += weights[k] * narrow[Math.Min(Math.Max((2 * y) + k - 1, 0), height - 1), x];
        return half;
    }
}
