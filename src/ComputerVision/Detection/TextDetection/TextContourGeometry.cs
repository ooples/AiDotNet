namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>
/// Polygons on the pixel grid as the reference text detectors compute them: the borders of a mask, their simplification and
/// filling as OpenCV does them (<c>findContours</c>, <c>approxPolyDP</c>, <c>fillPoly</c>), and the outline at a distance as
/// Clipper does it with round joins.
/// </summary>
internal static class TextContourGeometry
{
    // The eight neighbours, counter-clockwise from the right one (y points down).
    private static readonly int[] StepX = { 1, 1, 0, -1, -1, -1, 0, 1 }, StepY = { 0, -1, -1, -1, 0, 1, 1, 1 };

    /// <summary>
    /// The corners of every border of the set pixels, outer borders and the borders of holes, by border following (Suzuki and Abe,
    /// "Topological structural analysis of digitized binary images by border following", 1985).
    /// </summary>
    /// <param name="mask">Whether each pixel is set, row by row.</param>
    /// <param name="height">The mask's rows.</param>
    /// <param name="width">The mask's columns.</param>
    public static List<List<(int X, int Y)>> Contours(IReadOnlyList<bool> mask, int height, int width)
    {
        // A frame of empty pixels spares every neighbour a range check. 1 is a pixel no border has passed yet; a border marks its
        // pixels 2, or -2 where the pixel on their right is empty, so that no border is followed twice.
        int stride = width + 2;
        var marks = new int[(height + 2) * stride];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                if (mask[(y * width) + x]) marks[((y + 1) * stride) + x + 1] = 1;
        var steps = Enumerable.Range(0, 8).Select(d => (StepY[d] * stride) + StepX[d]).ToArray();

        var contours = new List<List<(int X, int Y)>>();
        for (int at = stride; at < marks.Length - stride; at++)
        {
            int mark = marks[at];
            int empty;
            if (mark == 1 && marks[at - 1] == 0) empty = 4;
            else if (mark >= 1 && marks[at + 1] == 0) empty = 0;
            else continue;
            contours.Add(Follow(marks, steps, at, empty, stride));
        }
        return contours;
    }

    private static List<(int X, int Y)> Follow(int[] marks, int[] steps, int start, int empty, int stride)
    {
        var corners = new List<(int X, int Y)>();
        void Add(int position) => corners.Add(((position % stride) - 1, (position / stride) - 1));

        int first = -1, back = empty;
        for (int turn = 1; turn < 8 && first < 0; turn++)
        {
            int direction = (empty - turn + 8) % 8;
            if (marks[start + steps[direction]] != 0) (first, back) = (start + steps[direction], direction);
        }
        if (first < 0)
        {
            marks[start] = -2;
            Add(start);
            return corners;
        }

        int current = start, previous = (back + 4) % 8;
        while (true)
        {
            bool rightIsEmpty = false;
            int direction = back;
            do
            {
                direction = (direction + 1) % 8;
                if (marks[current + steps[direction]] != 0) break;
                rightIsEmpty |= direction == 0;
            }
            while (true);

            if (rightIsEmpty) marks[current] = -2;
            else if (marks[current] == 1) marks[current] = 2;
            if (direction != previous) Add(current);
            previous = direction;
            int next = current + steps[direction];
            if (next == start && current == first) return corners;
            back = (direction + 4) % 8;
            current = next;
        }
    }

    /// <summary>The length of a closed polygon's border.</summary>
    public static double Perimeter(IReadOnlyList<(int X, int Y)> polygon)
        => TextTargetGeometry.Perimeter(polygon.Select(p => ((double)p.X, (double)p.Y)).ToArray());

    /// <summary>The area a polygon encloses.</summary>
    public static double Area(IReadOnlyList<(int X, int Y)> polygon)
        => TextTargetGeometry.Area(polygon.Select(p => ((double)p.X, (double)p.Y)).ToArray());

    /// <summary>
    /// Simplifies a closed polygon so that no dropped corner is farther than <paramref name="tolerance"/> from it (Douglas and
    /// Peucker, 1973), then drops corners that are left on almost straight lines.
    /// </summary>
    public static List<(int X, int Y)> Simplify(IReadOnlyList<(int X, int Y)> polygon, double tolerance)
    {
        int count = polygon.Count;
        double limit = tolerance * tolerance;

        // Two corners far apart split the border in two.
        int start = 0, far = 0;
        double distance = 0;
        for (int pass = 0; pass < 3; pass++)
        {
            start = (start + far) % count;
            distance = 0;
            for (int i = 1; i < count; i++)
            {
                double candidate = SquaredLength(polygon[start], polygon[(start + i) % count]);
                if (candidate > distance) (distance, far) = (candidate, i);
            }
        }
        if (distance <= limit) return new List<(int X, int Y)> { polygon[start] };

        int opposite = (far + start) % count;
        var kept = new List<(int X, int Y)>();
        var pending = new Stack<(int From, int To)>();
        pending.Push((opposite, start));
        pending.Push((start, opposite));
        while (pending.Count > 0)
        {
            var (from, to) = pending.Pop();
            var (a, b) = (polygon[from], polygon[to]);
            double dx = b.X - a.X, dy = b.Y - a.Y, worst = 0;
            int split = from;
            for (int i = (from + 1) % count; i != to; i = (i + 1) % count)
            {
                double offset = Math.Abs(((polygon[i].Y - a.Y) * dx) - ((polygon[i].X - a.X) * dy));
                if (offset > worst) (worst, split) = (offset, i);
            }
            if (worst * worst <= limit * ((dx * dx) + (dy * dy)))
            {
                kept.Add(a);
                continue;
            }
            pending.Push((split, to));
            pending.Push((from, split));
        }
        return DropStraightCorners(kept, limit);
    }

    private static List<(int X, int Y)> DropStraightCorners(List<(int X, int Y)> corners, double limit)
    {
        int count = corners.Count, left = count, read = count - 1;
        (int X, int Y) Read()
        {
            var corner = corners[read];
            read = (read + 1) % count;
            return corner;
        }

        var before = Read();
        int write = read;
        var corner = Read();
        for (int i = 0; i < count && left > 2; i++)
        {
            var after = Read();
            double dx = after.X - before.X, dy = after.Y - before.Y;
            double offset = Math.Abs(((corner.X - before.X) * dy) - ((corner.Y - before.Y) * dx));
            double forward = ((double)(corner.X - before.X) * (after.X - corner.X)) + ((double)(corner.Y - before.Y) * (after.Y - corner.Y));
            if (offset * offset <= 0.5 * limit * ((dx * dx) + (dy * dy)) && dx != 0 && dy != 0 && forward >= 0)
            {
                left--;
                corners[write] = before = after;
                corner = Read();
                i++;
            }
            else
            {
                corners[write] = before = corner;
                corner = after;
            }
            write = (write + 1) % count;
        }
        corners.RemoveRange(left, count - left);
        return corners;
    }

    private static double SquaredLength((int X, int Y) a, (int X, int Y) b)
        => ((double)(b.X - a.X) * (b.X - a.X)) + ((double)(b.Y - a.Y) * (b.Y - a.Y));

    /// <summary>
    /// The pixels of a window that a polygon covers, row by row: those between its edges (even-odd rule) and those its edges pass
    /// through as eight-connected lines.
    /// </summary>
    public static bool[] Fill(IReadOnlyList<(int X, int Y)> polygon, int left, int top, int width, int height)
    {
        var filled = new bool[width * height];
        for (int i = 0; i < polygon.Count; i++)
        {
            var (a, b) = (polygon[i], polygon[(i + 1) % polygon.Count]);
            if (b.X < a.X) (a, b) = (b, a);
            int dx = b.X - a.X, dy = Math.Abs(b.Y - a.Y), down = b.Y >= a.Y ? 1 : -1;
            bool steep = dy > dx;
            int longer = Math.Max(dx, dy), shorter = Math.Min(dx, dy), error = longer - (2 * shorter);
            for (int n = 0, x = a.X - left, y = a.Y - top; n <= longer; n++)
            {
                if (x >= 0 && x < width && y >= 0 && y < height) filled[(y * width) + x] = true;
                bool aside = error < 0;
                error += (aside ? 2 * longer : 0) - (2 * shorter);
                if (steep || aside) y += down;
                if (!steep || aside) x++;
            }
        }

        var crossings = new List<double>();
        int firstRow = Math.Max(polygon.Min(p => p.Y) - top, 0), lastRow = Math.Min(polygon.Max(p => p.Y) - top, height) - 1;
        for (int row = firstRow; row <= lastRow; row++)
        {
            int y = row + top;
            crossings.Clear();
            for (int i = 0; i < polygon.Count; i++)
            {
                var (a, b) = (polygon[i], polygon[(i + 1) % polygon.Count]);
                if (a.Y > b.Y) (a, b) = (b, a);
                if (a.Y <= y && y < b.Y) crossings.Add(a.X + ((y - a.Y) * (double)(b.X - a.X) / (b.Y - a.Y)));
            }
            crossings.Sort();
            for (int k = 0; k + 1 < crossings.Count; k += 2)
            {
                int from = Math.Max((int)Math.Ceiling(crossings[k] - 1e-9) - left, 0), to = Math.Min((int)Math.Floor(crossings[k + 1] + 1e-9) - left, width - 1);
                for (int x = from; x <= to; x++) filled[(row * width) + x] = true;
            }
        }
        return filled;
    }

    /// <summary>
    /// The border of the polygon grown by <paramref name="distance"/> with round corners, or shrunk for a negative distance.
    /// Null when nothing is left, or when it falls apart or closes around a hole.
    /// </summary>
    public static List<(int X, int Y)>? Outline(IReadOnlyList<(int X, int Y)> polygon, double distance)
    {
        var corners = polygon.Where((p, i) => p != polygon[(i + polygon.Count - 1) % polygon.Count]).ToList();
        if (corners.Count < 3) return null;
        var borders = distance == 0 ? new List<List<(int X, int Y)>> { corners } : WoundBorders(ShiftedPath(corners, distance));
        return borders.Count == 1 ? borders[0] : null;
    }

    private static (int X, int Y) Round(double x, double y)
        => ((int)Math.Round(x, MidpointRounding.AwayFromZero), (int)Math.Round(y, MidpointRounding.AwayFromZero));

    /// <summary>
    /// The path of the polygon's edges, each moved outward by the distance: an arc joins the edges of a corner that opens, and one
    /// that closes gets a loop through the corner itself, which winds the other way.
    /// </summary>
    private static List<(int X, int Y)> ShiftedPath(List<(int X, int Y)> corners, double distance)
    {
        const double ArcTolerance = 0.25;
        int count = corners.Count;
        if (TextTargetGeometry.SignedArea(corners.Select(p => ((double)p.X, (double)p.Y)).ToArray()) < 0) corners = Enumerable.Reverse(corners).ToList();
        var normals = Enumerable.Range(0, count).Select(i =>
        {
            var (a, b) = (corners[i], corners[(i + 1) % count]);
            double length = Math.Sqrt(SquaredLength(a, b));
            return (X: (b.Y - a.Y) / length, Y: (a.X - b.X) / length);
        }).ToArray();

        double radius = Math.Abs(distance);
        double steps = Math.Min(Math.PI / Math.Acos(1 - (Math.Min(ArcTolerance, radius * ArcTolerance) / radius)), radius * Math.PI);
        double sine = Math.Sin(2 * Math.PI / steps) * Math.Sign(distance), cosine = Math.Cos(2 * Math.PI / steps);

        var path = new List<(int X, int Y)>();
        int previous = count - 1;
        for (int i = 0; i < count; i++)
        {
            var (corner, before, after) = (corners[i], normals[previous], normals[i]);
            void Add((double X, double Y) normal) => path.Add(Round(corner.X + (normal.X * distance), corner.Y + (normal.Y * distance)));
            double sin = (before.X * after.Y) - (after.X * before.Y), cos = (before.X * after.X) + (before.Y * after.Y);
            if (Math.Abs(sin * distance) < 1 && cos > 0)
            {
                // An almost straight corner takes no part in the next one's angle either.
                Add(before);
                continue;
            }
            sin = Math.Max(-1.0, Math.Min(1.0, sin));
            Add(before);
            if (sin * distance < 0)
            {
                path.Add(corner);
            }
            else
            {
                int arcs = Math.Max((int)Math.Round(steps / (2 * Math.PI) * Math.Abs(Math.Atan2(sin, cos)), MidpointRounding.AwayFromZero), 1);
                var normal = before;
                for (int n = 1; n < arcs; n++)
                {
                    normal = ((normal.X * cosine) - (sine * normal.Y), (normal.X * sine) + (normal.Y * cosine));
                    Add(normal);
                }
            }
            Add(after);
            previous = i;
        }
        return path;
    }

    /// <summary>The borders between the points a closed path winds around at least once and the others, on whole pixels.</summary>
    private static List<List<(int X, int Y)>> WoundBorders(List<(int X, int Y)> path)
    {
        var edges = new List<((double X, double Y) A, (double X, double Y) B)>();
        for (int i = 0; i < path.Count; i++)
        {
            var (a, b) = (path[i], path[(i + 1) % path.Count]);
            if (a != b) edges.Add((a, b));
        }

        // Between two crossings, each side of an edge is wound around equally often everywhere.
        var pieces = new Dictionary<(long X, long Y), List<(double X, double Y)>>();
        var seen = new HashSet<((long X, long Y) From, (long X, long Y) To)>();
        var cuts = Crossings(edges);
        for (int i = 0; i < edges.Count; i++)
        {
            var (a, b) = edges[i];
            var points = cuts[i].Select(t => (X: a.X + (t * (b.X - a.X)), Y: a.Y + (t * (b.Y - a.Y)))).ToArray();
            for (int k = 0; k + 1 < points.Length; k++)
            {
                var (from, to) = (points[k], points[k + 1]);
                double dx = to.X - from.X, dy = to.Y - from.Y, length = Math.Sqrt((dx * dx) + (dy * dy));
                if (length < 1e-6) continue;
                double x = (from.X + to.X) / 2, y = (from.Y + to.Y) / 2, sideX = -dy / length * 1e-5, sideY = dx / length * 1e-5;
                bool left = Winding(edges, x + sideX, y + sideY) > 0, right = Winding(edges, x - sideX, y - sideY) > 0;
                if (left == right) continue;
                if (right) (from, to) = (to, from);
                if (!seen.Add((Key(from), Key(to)))) continue;
                if (!pieces.TryGetValue(Key(from), out var next)) pieces[Key(from)] = next = new List<(double X, double Y)>();
                next.Add(to);
            }
        }

        var borders = new List<List<(int X, int Y)>>();
        while (pieces.Count > 0)
        {
            var border = new List<(int X, int Y)>();
            var at = pieces.Keys.First();
            double heading = 0;
            while (pieces.TryGetValue(at, out var choices))
            {
                var (x, y) = (at.X * 1e-6, at.Y * 1e-6);
                // Where parts touch in a point, the sharpest turn keeps to the same part.
                double Turn((double X, double Y) to) => PositiveAngle(Math.Atan2(to.Y - y, to.X - x) - heading + Math.PI);
                var chosen = border.Count == 0 ? choices[0] : choices.OrderBy(Turn).First();
                choices.Remove(chosen);
                if (choices.Count == 0) pieces.Remove(at);
                heading = Math.Atan2(chosen.Y - y, chosen.X - x);
                var corner = Round(chosen.X, chosen.Y);
                if (border.Count == 0 || border[border.Count - 1] != corner) border.Add(corner);
                at = Key(chosen);
            }
            if (border.Count > 2 && Area(border) > 0) borders.Add(border);
        }
        return borders;
    }

    private static (long X, long Y) Key((double X, double Y) point) => ((long)Math.Round(point.X * 1e6), (long)Math.Round(point.Y * 1e6));

    private static double PositiveAngle(double angle) => angle - (2 * Math.PI * Math.Floor(angle / (2 * Math.PI)));

    /// <summary>For each edge, where others cross or touch it, as sorted fractions of its length, with its two ends.</summary>
    private static List<SortedSet<double>> Crossings(List<((double X, double Y) A, (double X, double Y) B)> edges)
    {
        var cuts = edges.Select(_ => new SortedSet<double> { 0.0, 1.0 }).ToList();
        void CutAt(int edge, (double X, double Y) point)
        {
            var (a, b) = edges[edge];
            double dx = b.X - a.X, dy = b.Y - a.Y, t = (((point.X - a.X) * dx) + ((point.Y - a.Y) * dy)) / ((dx * dx) + (dy * dy));
            if (t > 0 && t < 1) cuts[edge].Add(t);
        }

        for (int i = 0; i < edges.Count; i++)
            for (int j = i + 1; j < edges.Count; j++)
            {
                var (a, b) = edges[i];
                var (c, d) = edges[j];
                double rx = b.X - a.X, ry = b.Y - a.Y, sx = d.X - c.X, sy = d.Y - c.Y, qx = c.X - a.X, qy = c.Y - a.Y;
                double cross = (rx * sy) - (ry * sx);
                if (cross != 0)
                {
                    double t = ((qx * sy) - (qy * sx)) / cross, u = ((qx * ry) - (qy * rx)) / cross;
                    if (t < -1e-12 || t > 1 + 1e-12 || u < -1e-12 || u > 1 + 1e-12) continue;
                    cuts[i].Add(Math.Min(Math.Max(t, 0.0), 1.0));
                    cuts[j].Add(Math.Min(Math.Max(u, 0.0), 1.0));
                }
                else if ((qx * ry) - (qy * rx) == 0)
                {
                    CutAt(i, c);
                    CutAt(i, d);
                    CutAt(j, a);
                    CutAt(j, b);
                }
            }
        return cuts;
    }

    private static int Winding(List<((double X, double Y) A, (double X, double Y) B)> edges, double x, double y)
    {
        int winding = 0;
        foreach (var (a, b) in edges)
            if ((a.Y <= y) != (b.Y <= y) && x < a.X + ((y - a.Y) * (b.X - a.X) / (b.Y - a.Y))) winding += b.Y > a.Y ? 1 : -1;
        return winding;
    }
}
