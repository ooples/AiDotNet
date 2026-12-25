using AiDotNet.Helpers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// The point sampling of Mask2Former-style mask losses (detectron2 PointRend's <c>point_sample</c> and
/// <c>get_uncertain_point_coords_with_randomness</c>): how many points each mask term reads.
/// </summary>
/// <param name="Points"><c>TRAIN_NUM_POINTS</c>.</param>
/// <param name="OversampleRatio"><c>OVERSAMPLE_RATIO</c>: candidates drawn per point for the importance sampling.</param>
/// <param name="ImportanceSampleRatio"><c>IMPORTANCE_SAMPLE_RATIO</c>: the share of points taken from the most uncertain
/// candidates (the rest are uniform).</param>
internal sealed record MaskPointSamplingSettings(int Points, double OversampleRatio, double ImportanceSampleRatio)
{
    /// <summary>Mask2Former's and Mask DINO's defaults: 112 * 112 = 12544 points, oversample 3, importance 0.75.</summary>
    internal static MaskPointSamplingSettings Mask2Former { get; } = new(112 * 112, 3.0, 0.75);

    /// <summary>The candidates drawn per mask (<c>int(num_points * oversample_ratio)</c>).</summary>
    internal int Candidates => (int)(Points * OversampleRatio);

    /// <summary>The importance-sampled points per mask (<c>int(importance_sample_ratio * num_points)</c>).</summary>
    internal int UncertainPoints => (int)(ImportanceSampleRatio * Points);
}

/// <summary>
/// Point sampling of mask logits and binary masks at normalized (x, y) coordinates in [0, 1]: torch's
/// <c>grid_sample</c> (bilinear, <c>align_corners=False</c>, zero padding) on <c>2 * coords - 1</c>, as PointRend's
/// <c>point_sample</c>. Coordinates are flat <c>[rows * points * 2]</c> in (x, y) order, or one shared
/// <c>[points * 2]</c> set for every row.
/// </summary>
internal static class MaskPointSampling
{
    /// <summary>
    /// The four bilinear corners of every sampled point: their flat indices into <c>[rows * height * width]</c> and
    /// their weights (zero for a corner outside the mask, whose index is then clamped to its row's first pixel).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host bilinear corner indices and weights of the sampled points.")]
    private static (int[][] Index, double[][] Weight) Corners(int rows, int height, int width, double[] coords, int points, bool shared,
        int firstPoint = 0)
    {
        var index = new int[4][];
        var weight = new double[4][];
        for (int c = 0; c < 4; c++)
        {
            index[c] = new int[rows * points];
            weight[c] = new double[rows * points];
        }

        int plane = height * width;
        for (int r = 0; r < rows; r++)
        {
            for (int p = 0; p < points; p++)
            {
                int at = (firstPoint + (shared ? p : r * points + p)) * 2, slot = r * points + p;
                double ix = coords[at] * width - 0.5, iy = coords[at + 1] * height - 0.5;
                int x0 = (int)Math.Floor(ix), y0 = (int)Math.Floor(iy);
                double fx = ix - x0, fy = iy - y0;
                for (int c = 0; c < 4; c++)
                {
                    int dx = c & 1, dy = c >> 1, xx = x0 + dx, yy = y0 + dy;
                    bool inside = xx >= 0 && xx < width && yy >= 0 && yy < height;
                    index[c][slot] = r * plane + (inside ? yy * width + xx : 0);
                    weight[c][slot] = inside ? (dx == 1 ? fx : 1 - fx) * (dy == 1 ? fy : 1 - fy) : 0;
                }
            }
        }

        return (index, weight);
    }

    /// <summary><c>point_sample</c> of host masks <c>[rows * height * width]</c>: <c>[rows * points]</c>.</summary>
    [AiDotNet.Attributes.ScalarKernel("Host point sampling of detached masks.")]
    internal static double[] Sample(double[] masks, int rows, int height, int width, double[] coords, int points, bool shared)
    {
        var (index, weight) = Corners(rows, height, width, coords, points, shared);
        var result = new double[rows * points];
        for (int c = 0; c < 4; c++)
            for (int s = 0; s < result.Length; s++)
                result[s] += weight[c][s] * masks[index[c][s]];
        return result;
    }

    /// <summary>Samples matched ground-truth masks directly from the original image buffers, including repeated matches.</summary>
    [AiDotNet.Attributes.ScalarKernel("Host point sampling of matched detached masks.")]
    internal static double[] SampleMatched(double[][] masks, IReadOnlyList<(int Image, int Segment)> pairs,
        int height, int width, double[] coords, int points)
    {
        var result = new double[pairs.Count * points];
        for (int row = 0; row < pairs.Count; row++)
        {
            var (image, segment) = pairs[row];
            int offset = checked(segment * height * width);
            var (index, weight) = Corners(1, height, width, coords, points, false, row * points);
            for (int c = 0; c < 4; c++)
                for (int p = 0; p < points; p++)
                    result[row * points + p] += weight[c][p] * masks[image][offset + index[c][p]];
        }
        return result;
    }

    /// <summary><c>point_sample</c> of mask logits <c>[rows, height * width]</c> on the tape: <c>[rows, points]</c>
    /// (four differentiable gathers weighted by the constant bilinear weights).</summary>
    internal static Tensor<T> Sample<T>(Tensor<T> logits, int height, int width, double[] coords, int points, bool shared)
    {
        var engine = AiDotNetEngine.Current;
        int rows = logits.Shape[0];
        var (index, weight) = Corners(rows, height, width, coords, points, shared);
        var flat = engine.Reshape(logits, new[] { rows * height * width, 1 });
        Tensor<T>? result = null;
        for (int c = 0; c < 4; c++)
        {
            var gathered = engine.Reshape(engine.TensorIndexSelectDiff(flat, new Tensor<int>(index[c], new[] { rows * points }), 0),
                new[] { rows, points });
            var term = engine.TensorMultiply(gathered, new Tensor<double>(weight[c], new[] { rows, points }).Cast<T>());
            result = result is null ? term : engine.TensorAdd(result, term);
        }

        return result ?? throw new InvalidOperationException("No corner was sampled.");
    }

    /// <summary>
    /// <c>get_uncertain_point_coords_with_randomness</c> with <c>calculate_uncertainty = -|logit|</c> on detached logits
    /// <c>[rows * height * width]</c>: per row, <see cref="MaskPointSamplingSettings.Candidates"/> uniform candidates
    /// (drawn row-major, x then y), the <see cref="MaskPointSamplingSettings.UncertainPoints"/> most uncertain of them, then
    /// the remaining points uniform (drawn row-major after every candidate). Returns <c>[rows * points * 2]</c>.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host importance sampling of the loss points.")]
    internal static double[] UncertainCoordinates(double[] logits, int rows, int height, int width, MaskPointSamplingSettings settings,
        Func<double> uniform)
    {
        int candidates = settings.Candidates, points = settings.Points, uncertain = settings.UncertainPoints;
        var drawn = new double[rows * candidates * 2];
        for (int i = 0; i < drawn.Length; i++) drawn[i] = uniform();
        var values = Sample(logits, rows, height, width, drawn, candidates, false);
        var result = new double[rows * points * 2];
        var order = new int[candidates];
        var keys = new double[candidates];
        for (int r = 0; r < rows; r++)
        {
            for (int p = 0; p < candidates; p++)
            {
                order[p] = p;
                keys[p] = Math.Abs(values[r * candidates + p]);
            }

            // topk of -|logit|: the smallest magnitudes (ties by candidate index).
            Array.Sort(order, (a, b) => keys[a] != keys[b] ? keys[a].CompareTo(keys[b]) : a.CompareTo(b));
            for (int p = 0; p < uncertain; p++)
            {
                result[(r * points + p) * 2] = drawn[(r * candidates + order[p]) * 2];
                result[(r * points + p) * 2 + 1] = drawn[(r * candidates + order[p]) * 2 + 1];
            }
        }

        for (int r = 0; r < rows; r++)
            for (int p = uncertain; p < points; p++)
            {
                result[(r * points + p) * 2] = uniform();
                result[(r * points + p) * 2 + 1] = uniform();
            }

        return result;
    }

    /// <summary>Uniform coordinates <c>[count * 2]</c> (x then y per point).</summary>
    internal static double[] UniformCoordinates(int count, Func<double> uniform)
    {
        var result = new double[count * 2];
        for (int i = 0; i < result.Length; i++) result[i] = uniform();
        return result;
    }
}
