namespace AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;

/// <summary>
/// The box arithmetic of torchvision's two-stage detectors (<c>torchvision.models.detection</c>) on flat arrays of
/// (x1, y1, x2, y2): anchors, box coding, matching, sampling and non-maximum suppression.
/// </summary>
internal static class RcnnBoxes
{
    /// <summary>The bound of dw and dh before exponentiation, log(1000 / 16) (<c>BoxCoder.bbox_xform_clip</c>).</summary>
    internal static readonly double DeltaClamp = Math.Log(1000.0 / 16);

    /// <summary>Half-extents of one base anchor, including the preset's rounding.</summary>
    internal static (double Width, double Height) AnchorHalfExtents(double size, double ratio, bool torchvision)
    {
        double root = Math.Sqrt(ratio);
        double width = size / root / 2, height = size * root / 2;
        return torchvision ? (Math.Round(width), Math.Round(height)) : (width, height);
    }

    /// <summary>
    /// <c>AnchorGenerator</c>: for every cell in row-major order one anchor per aspect ratio (height / width), rounded to
    /// whole pixels around the cell's top-left corner, with a stride of the image size over the map size. Without
    /// <paramref name="torchvision"/> the corners are not rounded and the strides are 4, 8 and so on (MMDetection, Detectron2).
    /// </summary>
    internal static double[] Anchors(IReadOnlyList<(int Height, int Width)> maps, IReadOnlyList<double> sizes,
        IReadOnlyList<double> aspectRatios, int imageHeight, int imageWidth, bool torchvision)
    {
        if (maps.Count != sizes.Count)
            throw new ArgumentException($"{maps.Count} feature maps but {sizes.Count} anchor sizes.", nameof(maps));
        int ratios = aspectRatios.Count;
        var anchors = new double[4 * ratios * maps.Sum(m => m.Height * m.Width)];
        int write = 0;
        for (int level = 0; level < maps.Count; level++)
        {
            var halfWidths = new double[ratios];
            var halfHeights = new double[ratios];
            for (int r = 0; r < ratios; r++)
                (halfWidths[r], halfHeights[r]) = AnchorHalfExtents(sizes[level], aspectRatios[r], torchvision);
            var (height, width) = maps[level];
            int strideY = torchvision ? imageHeight / height : 4 << level, strideX = torchvision ? imageWidth / width : 4 << level;
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    for (int r = 0; r < ratios; r++)
                    {
                        anchors[write++] = (x * strideX) - halfWidths[r];
                        anchors[write++] = (y * strideY) - halfHeights[r];
                        anchors[write++] = (x * strideX) + halfWidths[r];
                        anchors[write++] = (y * strideY) + halfHeights[r];
                    }
        }
        return anchors;
    }

    /// <summary><c>BoxCoder.decode</c> of one box: the deltas at <paramref name="d"/> applied to the box at <paramref name="b"/>,
    /// with dw and dh of at least <paramref name="lowest"/>.</summary>
    internal static void Decode(double[] boxes, int b, double[] deltas, int d, double[] weights, double[] destination, int at,
        double lowest = double.NegativeInfinity)
    {
        double width = boxes[b + 2] - boxes[b], height = boxes[b + 3] - boxes[b + 1];
        double centerX = (deltas[d] / weights[0] * width) + boxes[b] + (0.5 * width);
        double centerY = (deltas[d + 1] / weights[1] * height) + boxes[b + 1] + (0.5 * height);
        double halfWidth = 0.5 * Math.Exp(Math.Max(Math.Min(deltas[d + 2] / weights[2], DeltaClamp), lowest)) * width;
        double halfHeight = 0.5 * Math.Exp(Math.Max(Math.Min(deltas[d + 3] / weights[3], DeltaClamp), lowest)) * height;
        destination[at] = centerX - halfWidth;
        destination[at + 1] = centerY - halfHeight;
        destination[at + 2] = centerX + halfWidth;
        destination[at + 3] = centerY + halfHeight;
    }

    /// <summary><c>BoxCoder.encode</c> of one box: the weighted deltas that move the box at <paramref name="b"/> onto
    /// <paramref name="gold"/>.</summary>
    internal static void Encode(double[] boxes, int b, double[] gold, double[] weights, double[] destination, int at)
    {
        double width = boxes[b + 2] - boxes[b], height = boxes[b + 3] - boxes[b + 1];
        double goldWidth = gold[2] - gold[0], goldHeight = gold[3] - gold[1];
        destination[at] = weights[0] * (gold[0] + (0.5 * goldWidth) - (boxes[b] + (0.5 * width))) / width;
        destination[at + 1] = weights[1] * (gold[1] + (0.5 * goldHeight) - (boxes[b + 1] + (0.5 * height))) / height;
        destination[at + 2] = weights[2] * Math.Log(goldWidth / width);
        destination[at + 3] = weights[3] * Math.Log(goldHeight / height);
    }

    /// <summary>Clips the box at <paramref name="at"/> to a rectangle.</summary>
    internal static void Clip(double[] boxes, int at, in Frame frame)
    {
        boxes[at] = Math.Min(Math.Max(boxes[at], frame.Left), frame.Right);
        boxes[at + 1] = Math.Min(Math.Max(boxes[at + 1], frame.Top), frame.Bottom);
        boxes[at + 2] = Math.Min(Math.Max(boxes[at + 2], frame.Left), frame.Right);
        boxes[at + 3] = Math.Min(Math.Max(boxes[at + 3], frame.Top), frame.Bottom);
    }

    /// <summary>The part of the network input an image covers.</summary>
    internal readonly struct Frame
    {
        internal Frame(double left, double top, double right, double bottom)
            => (Left, Top, Right, Bottom) = (left, top, right, bottom);

        internal double Left { get; }
        internal double Top { get; }
        internal double Right { get; }
        internal double Bottom { get; }
    }

    /// <summary>
    /// <c>Matcher</c>: per box the best object's index, -1 below the low threshold (background) or -2 between the
    /// thresholds (ignored). With <paramref name="keepBestOfEachObject"/> the boxes that overlap an object the most, ties
    /// included, stay matched to their own best object however low the overlap is.
    /// </summary>
    /// <param name="boxes">The boxes.</param>
    /// <param name="gold">The objects.</param>
    /// <param name="low">The overlap below which a box is background.</param>
    /// <param name="high">The overlap from which a box is matched.</param>
    /// <param name="keepBestOfEachObject">Whether an object keeps the boxes that overlap it the most.</param>
    /// <param name="assignFrom">MMDetection's <c>MaxIoUAssigner</c> when given: an object is assigned the boxes that overlap it the
    /// most, whichever object overlaps them more, if that overlap is at least this.</param>
    internal static int[] Match(double[] boxes, IReadOnlyList<double[]> gold, double low, double high, bool keepBestOfEachObject,
        double? assignFrom = null)
    {
        int count = boxes.Length / 4;
        var matches = new int[count];
        if (gold.Count == 0)
        {
            for (int i = 0; i < count; i++) matches[i] = -1;
            return matches;
        }

        var overlaps = new double[count * gold.Count];
        var bestOfObject = new double[gold.Count];
        for (int i = 0; i < count; i++)
        {
            int best = 0;
            for (int g = 0; g < gold.Count; g++)
            {
                double overlap = IoU(boxes, 4 * i, gold[g]);
                overlaps[(i * gold.Count) + g] = overlap;
                if (overlap > overlaps[(i * gold.Count) + best]) best = g;
                if (overlap > bestOfObject[g]) bestOfObject[g] = overlap;
            }
            matches[i] = best;
        }
        for (int i = 0; i < count; i++)
        {
            double overlap = overlaps[(i * gold.Count) + matches[i]];
            if (assignFrom is { } minimum)
            {
                if (overlap < high) matches[i] = overlap < low ? -1 : -2;
                for (int g = 0; keepBestOfEachObject && g < gold.Count; g++)
                    if (bestOfObject[g] >= minimum && overlaps[(i * gold.Count) + g] == bestOfObject[g]) matches[i] = g;
                continue;
            }
            if (overlap >= high) continue;
            bool isBest = false;
            for (int g = 0; keepBestOfEachObject && !isBest && g < gold.Count; g++)
                isBest = overlaps[(i * gold.Count) + g] == bestOfObject[g];
            if (!isBest) matches[i] = overlap < low ? -1 : -2;
        }
        return matches;
    }

    /// <summary>
    /// <c>BalancedPositiveNegativeSampler</c>: up to <paramref name="fraction"/> of <paramref name="size"/> matched boxes,
    /// filled up with background boxes, both drawn at random and returned in order.
    /// </summary>
    internal static (int[] Positive, int[] Negative) Sample(int[] matches, int size, double fraction, Random random)
    {
        var positive = Draw(Enumerable.Range(0, matches.Length).Where(i => matches[i] >= 0).ToArray(), (int)(size * fraction), random);
        var negative = Draw(Enumerable.Range(0, matches.Length).Where(i => matches[i] == -1).ToArray(), size - positive.Length, random);
        return (positive, negative);
    }

    private static int[] Draw(int[] candidates, int limit, Random random)
    {
        if (candidates.Length <= limit) return candidates;
        for (int i = 0; i < limit; i++)
        {
            int j = i + random.Next(candidates.Length - i);
            (candidates[i], candidates[j]) = (candidates[j], candidates[i]);
        }
        var drawn = new int[limit];
        Array.Copy(candidates, drawn, limit);
        Array.Sort(drawn);
        return drawn;
    }

    /// <summary>
    /// Greedy non-maximum suppression over boxes already sorted by falling score: the positions that stay, at most
    /// <paramref name="limit"/>.
    /// </summary>
    internal static List<int> Suppress(double[] sortedBoxes, int count, double threshold, int limit)
    {
        var kept = new List<int>();
        var areas = new double[count];
        for (int i = 0; i < count; i++)
            areas[i] = (sortedBoxes[(4 * i) + 2] - sortedBoxes[4 * i]) * (sortedBoxes[(4 * i) + 3] - sortedBoxes[(4 * i) + 1]);
        var suppressed = new bool[count];
        for (int i = 0; i < count && kept.Count < limit; i++)
        {
            if (suppressed[i]) continue;
            kept.Add(i);
            double x1 = sortedBoxes[4 * i], y1 = sortedBoxes[(4 * i) + 1], x2 = sortedBoxes[(4 * i) + 2], y2 = sortedBoxes[(4 * i) + 3];
            for (int j = i + 1; j < count; j++)
            {
                if (suppressed[j]) continue;
                double width = Math.Min(x2, sortedBoxes[(4 * j) + 2]) - Math.Max(x1, sortedBoxes[4 * j]);
                if (width <= 0) continue;
                double height = Math.Min(y2, sortedBoxes[(4 * j) + 3]) - Math.Max(y1, sortedBoxes[(4 * j) + 1]);
                if (height <= 0) continue;
                double intersection = width * height;
                suppressed[j] = intersection / (areas[i] + areas[j] - intersection) > threshold;
            }
        }
        return kept;
    }

    private static double IoU(double[] boxes, int at, double[] other)
    {
        double width = Math.Max(0, Math.Min(boxes[at + 2], other[2]) - Math.Max(boxes[at], other[0]));
        double height = Math.Max(0, Math.Min(boxes[at + 3], other[3]) - Math.Max(boxes[at + 1], other[1]));
        double intersection = width * height;
        double union = ((boxes[at + 2] - boxes[at]) * (boxes[at + 3] - boxes[at + 1]))
            + ((other[2] - other[0]) * (other[3] - other[1])) - intersection;
        return union > 0 ? intersection / union : 0;
    }
}
