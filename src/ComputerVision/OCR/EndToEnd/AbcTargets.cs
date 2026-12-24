using AiDotNet.ComputerVision.Detection.TextDetection;

namespace AiDotNet.ComputerVision.OCR.EndToEnd;

/// <summary>One text of a training image, in pixels of the network's input.</summary>
/// <param name="Box">The upright box around the annotated polygon.</param>
/// <param name="Curves">Eight control points: the upper curve's four, then the lower curve's four, both from left to right.</param>
/// <param name="Labels">The classes of its characters, or null when nobody knows what it says.</param>
/// <param name="Ignore">Whether it is neither to be found nor to count as background.</param>
internal sealed record AbcText((double X1, double Y1, double X2, double Y2) Box, (double X, double Y)[] Curves, int[]? Labels, bool Ignore);

/// <summary>The training targets of ABCNet.</summary>
internal static class AbcTargets
{
    /// <summary>The strides of the levels the detector looks at (Sec. 3.1 of the paper).</summary>
    internal static readonly int[] Strides = { 8, 16, 32, 64, 128 };

    /// <summary>A place of the detector: the centre of a cell of one level.</summary>
    internal readonly record struct Location(double X, double Y, int Level);

    /// <summary>
    /// The locations of an input, the finest level first and each row by row, at the cells' centres as in the FCOS paper. A side of a
    /// level is that of the finer one halved and rounded up.
    /// </summary>
    internal static Location[] Locations(int inputHeight, int inputWidth)
    {
        var locations = new List<Location>();
        for (int level = 0; level < Strides.Length; level++)
        {
            int stride = Strides[level];
            int height = (inputHeight + stride - 1) / stride, width = (inputWidth + stride - 1) / stride;
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++) locations.Add(new Location((x + 0.5) * stride, (y + 0.5) * stride, level));
        }
        return locations.ToArray();
    }

    /// <summary>
    /// The control points of an annotated text (Sec. 2.1.1 of the paper). The first half of the polygon's points runs along the upper
    /// side from left to right and the second half along the lower side back, as in Total-Text and CTW1500. A straight side with two
    /// points gets the two points at its thirds.
    /// </summary>
    /// <exception cref="ArgumentException">The polygon has fewer than four points or an odd number of them.</exception>
    internal static (double X, double Y)[] ControlPoints(IReadOnlyList<(double X, double Y)> polygon)
    {
        if (polygon.Count < 4 || polygon.Count % 2 != 0)
            throw new ArgumentException("ABCNet needs polygons with as many points along the lower side as along the upper one, the upper side first and "
                + $"from left to right, the lower side back; got {polygon.Count} points.", nameof(polygon));
        int half = polygon.Count / 2;
        var upper = CubicBezierCurve<double>.Fit(polygon.Take(half).ToArray());
        var lower = CubicBezierCurve<double>.Fit(polygon.Skip(half).Reverse().ToArray());
        return Enumerable.Range(0, 4).Select(upper.ControlPoint).Concat(Enumerable.Range(0, 4).Select(lower.ControlPoint)).ToArray();
    }

    /// <summary>The classes of a transcription's characters.</summary>
    /// <exception cref="ArgumentException">The text needs more columns than the recognizer has.</exception>
    internal static int[] Labels(string transcription, ABCNetSettings settings)
    {
        int[] labels = transcription.Select(c => settings.Characters.IndexOf(c) is var index && index >= 0 ? index : settings.Other).ToArray();
        int columns = labels.Length + labels.Skip(1).Where((label, i) => label == labels[i]).Count();
        if (columns > settings.SampleWidth)
            throw new ArgumentException($"The text \"{transcription}\" needs {columns} columns and the recognizer has {settings.SampleWidth}; "
                + "raise ABCNetOptions.BezierSampleWidth or split the text.", nameof(transcription));
        return labels;
    }

    /// <summary>One image's texts at the size the network sees.</summary>
    internal static AbcText[] Texts(IReadOnlyList<TextPolygonTarget> targets, double scaleX, double scaleY, ABCNetSettings settings)
        => targets.Select(target =>
        {
            var points = TextTargetGeometry.Scale(target.Points, scaleX, scaleY);
            return new AbcText((points.Min(p => p.X), points.Min(p => p.Y), points.Max(p => p.X), points.Max(p => p.Y)), ControlPoints(points),
                target.Ignore || target.Transcription is not { Length: > 0 } text ? null : Labels(text, settings), target.Ignore);
        }).ToArray();

    /// <summary>
    /// The text each location learns, by FCOS's rule: it lies in the text's box, within <paramref name="radius"/> strides of the box's
    /// centre in x and y, and its largest distance to a side is within four to eight strides, or anything below on the finest and
    /// anything above on the coarsest level. The smallest such text wins. -1 for background, and -2 for a location of no text that
    /// lies in the box of an ignored one.
    /// </summary>
    internal static int[] Match(IReadOnlyList<Location> locations, IReadOnlyList<AbcText> texts, double radius)
    {
        var matches = new int[locations.Count];
        for (int i = 0; i < matches.Length; i++)
        {
            var (x, y, level) = locations[i];
            double stride = Strides[level], smallest = double.PositiveInfinity;
            double lower = level == 0 ? 0 : 4 * stride, upper = level == Strides.Length - 1 ? double.PositiveInfinity : 8 * stride;
            matches[i] = -1;
            for (int t = 0; t < texts.Count; t++)
            {
                var (x1, y1, x2, y2) = texts[t].Box;
                if (Math.Min(Math.Min(x - x1, x2 - x), Math.Min(y - y1, y2 - y)) <= 0) continue;
                if (texts[t].Ignore)
                {
                    if (matches[i] == -1) matches[i] = -2;
                    continue;
                }
                double farthest = Math.Max(Math.Max(x - x1, x2 - x), Math.Max(y - y1, y2 - y));
                double offCentre = Math.Max(Math.Abs(x - ((x1 + x2) / 2)), Math.Abs(y - ((y1 + y2) / 2)));
                double area = (x2 - x1) * (y2 - y1);
                if (offCentre < radius * stride && farthest > lower && farthest < upper && area < smallest) (matches[i], smallest) = (t, area);
            }
        }
        return matches;
    }
}
