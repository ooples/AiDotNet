namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>One text found by <see cref="CraftDecoder"/>, in pixels of the score maps.</summary>
/// <param name="Score">The highest character score in the text.</param>
/// <param name="Box">The rectangle around the text, clockwise from the corner with the smallest x + y.</param>
/// <param name="Outline">The polygon along the text, or null where the rectangle describes it as well.</param>
internal sealed record CraftText(double Score, (double X, double Y)[] Box, (double X, double Y)[]? Outline);

/// <summary>
/// Turns CRAFT's character and link scores into texts as the authors' code does (<c>craft_utils.py</c>, MIT licence, Copyright (c)
/// 2019-present NAVER Corp.).
/// </summary>
internal static class CraftDecoder
{
    /// <summary>The number of points an outline is measured at.</summary>
    private const int Pivots = 5;

    /// <summary>
    /// Finds the texts: four-connected groups of pixels with a character score or a link score above their thresholds, in which some
    /// character score reaches <paramref name="textThreshold"/>.
    /// </summary>
    /// <param name="characters">The character scores, row by row.</param>
    /// <param name="links">The link scores, row by row.</param>
    /// <param name="height">The maps' rows.</param>
    /// <param name="width">The maps' columns.</param>
    /// <param name="textThreshold">The character score a text must reach somewhere.</param>
    /// <param name="characterThreshold">The score above which a pixel belongs to a character.</param>
    /// <param name="linkThreshold">The score above which a pixel links two characters.</param>
    /// <param name="minimumPixels">The number of pixels a group needs.</param>
    /// <param name="outlines">Whether to look for the polygons along the texts.</param>
    public static List<CraftText> Decode(double[] characters, double[] links, int height, int width, double textThreshold,
        double characterThreshold, double linkThreshold, int minimumPixels, bool outlines)
    {
        var texts = new List<CraftText>();
        var labels = new int[height * width];
        var group = new List<int>();
        bool IsCharacter(int i) => characters[i] > characterThreshold;
        for (int start = 0, label = 0; start < labels.Length; start++)
        {
            if (labels[start] != 0 || !(IsCharacter(start) || links[start] > linkThreshold)) continue;
            label++;
            group.Clear();
            void Visit(int i)
            {
                if (labels[i] != 0 || !(IsCharacter(i) || links[i] > linkThreshold)) return;
                labels[i] = label;
                group.Add(i);
            }
            Visit(start);
            for (int next = 0; next < group.Count; next++)
            {
                int i = group[next], column = i % width;
                if (column > 0) Visit(i - 1);
                if (column < width - 1) Visit(i + 1);
                if (i >= width) Visit(i - width);
                if (i < labels.Length - width) Visit(i + width);
            }

            double score = group.Max(i => characters[i]);
            if (group.Count < minimumPixels || score < textThreshold) continue;
            var box = Box(group, IsCharacter, height, width);
            if (box is not null) texts.Add(new CraftText(score, box, outlines ? Outline(box, labels, label, height, width) : null));
        }
        return texts;
    }

    /// <summary>
    /// The smallest rectangle around the group's character pixels, each first grown to a square whose size follows from how much of
    /// its bounds the group fills. A rectangle that is nearly a square is replaced by the upright one.
    /// </summary>
    private static (double X, double Y)[]? Box(List<int> group, Func<int, bool> isCharacter, int height, int width)
    {
        int left = group.Min(i => i % width), right = group.Max(i => i % width), top = group.Min(i => i / width), bottom = group.Max(i => i / width);
        double columns = right - left + 1, rows = bottom - top + 1;
        int size = 1 + (int)(Math.Sqrt(group.Count * Math.Min(columns, rows) / (columns * rows)) * 2);
        int after = size / 2, before = size - 1 - after;

        // The squares of a row's outermost pixels reach as far as those of all its pixels.
        var corners = new List<(double X, double Y)>();
        foreach (var row in group.Where(isCharacter).GroupBy(i => i / width))
        {
            double x0 = Math.Max(row.Min(i => i % width) - before, 0), x1 = Math.Min(row.Max(i => i % width) + after, width - 1);
            double y0 = Math.Max(row.Key - before, 0), y1 = Math.Min(row.Key + after, height - 1);
            corners.AddRange(new[] { (x0, y0), (x1, y0), (x1, y1), (x0, y1) });
        }
        if (corners.Count == 0) return null;

        var box = TextTargetGeometry.MinAreaRectangle(corners);
        if (box.Length != 4 || TextTargetGeometry.Area(box) <= 0) return null;
        double first = Distance(box[0], box[1]), second = Distance(box[1], box[2]);
        if (Math.Abs(1 - (Math.Max(first, second) / (Math.Min(first, second) + 1e-5))) > 0.1) return box;
        double minX = corners.Min(p => p.X), maxX = corners.Max(p => p.X), minY = corners.Min(p => p.Y), maxY = corners.Max(p => p.Y);
        return new[] { (minX, minY), (maxX, minY), (maxX, maxY), (minX, maxY) };
    }

    /// <summary>
    /// The polygon along a bent text. The text is straightened into its rectangle and cut into eleven segments; in every second one
    /// the highest column gives a point of the middle line, and the line's direction there turns the point into an upper and a lower
    /// corner. The ends are moved outwards until they no longer touch the text.
    /// </summary>
    private static (double X, double Y)[]? Outline((double X, double Y)[] box, int[] labels, int label, int height, int width)
    {
        int columns = (int)(Distance(box[0], box[1]) + 1), rows = (int)(Distance(box[1], box[2]) + 1);
        if (columns < 10 || rows < 10 || TextTargetGeometry.QuadMapping(box) is not { } fromUnit) return null;
        (double X, double Y) ToMap(double x, double y) => fromUnit(x / columns, y / rows);
        var text = new bool[rows, columns];
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < columns; x++)
            {
                var (u, v) = ToMap(x, y);
                int column = (int)Math.Round(u), row = (int)Math.Round(v);
                text[y, x] = column >= 0 && column < width && row >= 0 && row < height && labels[(row * width) + column] == label;
            }

        var spans = new List<(int X, int Top, int Bottom)>();
        for (int x = 0; x < columns; x++)
        {
            int first = -1, last = -1;
            for (int y = 0; y < rows; y++) if (text[y, x]) (first, last) = (first < 0 ? y : first, y);
            if (last > first) spans.Add((x, first, last));
        }
        // A text as high as its rectangle is straight.
        if (spans.Count == 0 || rows * 0.7 < spans.Max(s => s.Bottom - s.Top + 1)) return null;

        const int segments = (2 * Pivots) + 1;
        double segmentWidth = (double)columns / segments;
        var pivots = new (double X, double Y)?[Pivots];
        var heights = new int[Pivots];
        var centres = new (double X, double Y)[segments];
        int segment = 0, counted = 0, highest = -1;
        foreach (var (x, first, last) in spans)
        {
            if ((segment + 1) * segmentWidth <= x)
            {
                if (counted == 0) break;
                centres[segment] = (centres[segment].X / counted, centres[segment].Y / counted);
                (segment, counted, highest) = (segment + 1, 0, -1);
            }
            double middle = (first + last) * 0.5;
            int size = last - first + 1;
            centres[segment] = (centres[segment].X + x, centres[segment].Y + middle);
            counted++;
            if (segment % 2 == 0 || highest >= size) continue;
            pivots[segment / 2] = (x, middle);
            heights[segment / 2] = highest = size;
        }
        // As published, what is left is always divided into the last segment's centre.
        if (counted != 0) centres[segments - 1] = (centres[segments - 1].X / counted, centres[segments - 1].Y / counted);
        if (pivots.Any(p => p is null) || segmentWidth < heights.Max() * 0.25) return null;

        var middles = pivots.Select(p => p.GetValueOrDefault()).ToArray();
        double half = heights.OrderBy(h => h).ElementAt(Pivots / 2) * 1.45 / 2;
        var upper = new (double X, double Y)[Pivots];
        var lower = new (double X, double Y)[Pivots];
        for (int i = 0; i < Pivots; i++)
        {
            double dx = centres[(2 * i) + 2].X - centres[2 * i].X, dy = centres[(2 * i) + 2].Y - centres[2 * i].Y;
            double angle = dx == 0 ? 0.0 : -Math.Atan2(dy, dx);
            double sine = half * Math.Sin(angle), cosine = half * Math.Cos(angle);
            upper[i] = (middles[i].X - sine, middles[i].Y - cosine);
            lower[i] = (middles[i].X + sine, middles[i].Y + cosine);
        }

        static double Slope((double X, double Y) a, (double X, double Y) b) => (b.Y - a.Y) / (b.X - a.X);
        var start = End(text, upper[0], lower[0], Slope(middles[0], middles[1]) + Slope(middles[1], middles[2]), -half);
        var end = End(text, upper[Pivots - 1], lower[Pivots - 1],
            Slope(middles[Pivots - 1], middles[Pivots - 2]) + Slope(middles[Pivots - 2], middles[Pivots - 3]), half);
        return new[] { start.Upper }.Concat(upper).Concat(new[] { end.Upper, end.Lower }).Concat(lower.Reverse()).Concat(new[] { start.Lower })
            .Select(p => ToMap(p.X, p.Y)).ToArray();
    }

    /// <summary>Moves the line between two corners away from the text, along its slope, until it no longer touches it.</summary>
    private static ((double X, double Y) Upper, (double X, double Y) Lower) End(bool[,] text, (double X, double Y) upper, (double X, double Y) lower,
        double slope, double half)
    {
        for (int step = 0; ; step++)
        {
            double reach = 0.5 + (step * 0.2), dx = 2 * half * reach, dy = slope * dx;
            var (a, b) = ((X: upper.X + dx, Y: upper.Y + dy), (X: lower.X + dx, Y: lower.Y + dy));
            if (reach + 0.4 >= 2.0 || !LineTouches(text, (int)a.X, (int)a.Y, (int)b.X, (int)b.Y)) return (a, b);
        }
    }

    /// <summary>Whether a line, drawn as OpenCV draws one of a pixel's width, meets a set pixel.</summary>
    internal static bool LineTouches(bool[,] mask, long x1, long y1, long x2, long y2)
    {
        long right = mask.GetLength(1) - 1, bottom = mask.GetLength(0) - 1;
        // The line is first cut at the image's borders, which moves its ends to whole pixels.
        int Side(long x) => x < 0 ? 1 : x > right ? 2 : 0;
        int Level(long y) => y < 0 ? 4 : y > bottom ? 8 : 0;
        int c1 = Side(x1) + Level(y1), c2 = Side(x2) + Level(y2);
        if ((c1 & c2) != 0) return false;
        if ((c1 | c2) != 0)
        {
            if ((c1 & 12) != 0)
            {
                long y = c1 < 8 ? 0 : bottom;
                x1 += (long)((double)(y - y1) * (x2 - x1) / (y2 - y1));
                (y1, c1) = (y, Side(x1));
            }
            if ((c2 & 12) != 0)
            {
                long y = c2 < 8 ? 0 : bottom;
                x2 += (long)((double)(y - y2) * (x2 - x1) / (y2 - y1));
                (y2, c2) = (y, Side(x2));
            }
            if ((c1 & c2) != 0) return false;
            if (c1 != 0)
            {
                long x = c1 == 1 ? 0 : right;
                y1 += (long)((double)(x - x1) * (y2 - y1) / (x2 - x1));
                x1 = x;
            }
            if (c2 != 0)
            {
                long x = c2 == 1 ? 0 : right;
                y2 += (long)((double)(x - x2) * (y2 - y1) / (x2 - x1));
                x2 = x;
            }
        }

        if (x2 < x1) (x1, y1, x2, y2) = (x2, y2, x1, y1);
        long dx = x2 - x1, dy = Math.Abs(y2 - y1), down = y2 >= y1 ? 1 : -1;
        bool steep = dy > dx;
        long longer = Math.Max(dx, dy), shorter = Math.Min(dx, dy), error = longer - (2 * shorter);
        for (long n = 0; n <= longer; n++)
        {
            if (mask[y1, x1]) return true;
            bool aside = error < 0;
            error += (aside ? 2 * longer : 0) - (2 * shorter);
            if (steep || aside) y1 += down;
            if (!steep || aside) x1++;
        }
        return false;
    }

    private static double Distance((double X, double Y) a, (double X, double Y) b)
        => Math.Sqrt(((b.X - a.X) * (b.X - a.X)) + ((b.Y - a.Y) * (b.Y - a.Y)));
}
