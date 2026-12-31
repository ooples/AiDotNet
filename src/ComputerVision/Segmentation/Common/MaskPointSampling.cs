using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;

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
    /// Precomputes the four bilinear corners for a single set of <paramref name="count"/> points
    /// (relative to a single <paramref name="height"/>x<paramref name="width"/> plane).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host bilinear corner indices and weights of the sampled points.")]
    private static (int[] I0, int[] I1, int[] I2, int[] I3, double[] W0, double[] W1, double[] W2, double[] W3)
        ComputePlaneCorners(int height, int width, double[] coords, int count, int firstPoint = 0)
    {
        var i0 = new int[count];
        var i1 = new int[count];
        var i2 = new int[count];
        var i3 = new int[count];
        var w0 = new double[count];
        var w1 = new double[count];
        var w2 = new double[count];
        var w3 = new double[count];

        for (int p = 0; p < count; p++)
        {
            int at = (firstPoint + p) * 2;
            double ix = coords[at] * width - 0.5;
            double iy = coords[at + 1] * height - 0.5;
            int x0 = (int)Math.Floor(ix);
            int y0 = (int)Math.Floor(iy);
            double fx = ix - x0;
            double fy = iy - y0;
            double omx = 1.0 - fx;
            double omy = 1.0 - fy;

            int x1 = x0 + 1;
            int y1 = y0 + 1;
            bool x0In = (uint)x0 < (uint)width;
            bool x1In = (uint)x1 < (uint)width;
            bool y0In = (uint)y0 < (uint)height;
            bool y1In = (uint)y1 < (uint)height;

            int row0 = y0 * width;
            int row1 = y1 * width;

            if (y0In && x0In) { i0[p] = row0 + x0; w0[p] = omx * omy; }
            if (y0In && x1In) { i1[p] = row0 + x1; w1[p] = fx * omy; }
            if (y1In && x0In) { i2[p] = row1 + x0; w2[p] = omx * fy; }
            if (y1In && x1In) { i3[p] = row1 + x1; w3[p] = fx * fy; }
        }

        return (i0, i1, i2, i3, w0, w1, w2, w3);
    }

    /// <summary><c>point_sample</c> of host masks <c>[rows * height * width]</c>: <c>[rows * points]</c>.</summary>
    [AiDotNet.Attributes.ScalarKernel("Host point sampling of detached masks.")]
    internal static double[] Sample(double[] masks, int rows, int height, int width, double[] coords, int points, bool shared)
    {
        var result = new double[rows * points];
        int plane = height * width;
        if (shared)
        {
            var (i0, i1, i2, i3, w0, w1, w2, w3) = ComputePlaneCorners(height, width, coords, points);
            for (int r = 0; r < rows; r++)
            {
                int srcBase = r * plane;
                int dstBase = r * points;
                for (int p = 0; p < points; p++)
                {
                    result[dstBase + p] =
                        w0[p] * masks[srcBase + i0[p]] +
                        w1[p] * masks[srcBase + i1[p]] +
                        w2[p] * masks[srcBase + i2[p]] +
                        w3[p] * masks[srcBase + i3[p]];
                }
            }
            return result;
        }

        for (int r = 0; r < rows; r++)
        {
            int srcBase = r * plane;
            int dstBase = r * points;
            for (int p = 0; p < points; p++)
            {
                int at = (dstBase + p) * 2;
                double ix = coords[at] * width - 0.5;
                double iy = coords[at + 1] * height - 0.5;
                int x0 = (int)Math.Floor(ix);
                int y0 = (int)Math.Floor(iy);
                double fx = ix - x0;
                double fy = iy - y0;
                double omx = 1.0 - fx;
                double omy = 1.0 - fy;
                int x1 = x0 + 1;
                int y1 = y0 + 1;
                bool x0In = (uint)x0 < (uint)width;
                bool x1In = (uint)x1 < (uint)width;
                bool y0In = (uint)y0 < (uint)height;
                bool y1In = (uint)y1 < (uint)height;

                double sum = 0.0;
                if (y0In)
                {
                    int row0 = srcBase + y0 * width;
                    if (x0In) sum += omx * omy * masks[row0 + x0];
                    if (x1In) sum += fx * omy * masks[row0 + x1];
                }
                if (y1In)
                {
                    int row1 = srcBase + y1 * width;
                    if (x0In) sum += omx * fy * masks[row1 + x0];
                    if (x1In) sum += fx * fy * masks[row1 + x1];
                }
                result[dstBase + p] = sum;
            }
        }
        return result;
    }

    /// <summary>Samples matched ground-truth masks directly from the original image buffers, including repeated matches.</summary>
    [AiDotNet.Attributes.ScalarKernel("Host point sampling of matched detached masks.")]
    internal static double[] SampleMatched(double[][] masks, IReadOnlyList<(int Image, int Segment)> pairs,
        int height, int width, double[] coords, int points)
    {
        var result = new double[pairs.Count * points];
        int plane = height * width;
        for (int row = 0; row < pairs.Count; row++)
        {
            var (image, segment) = pairs[row];
            var src = masks[image];
            int srcBase = checked(segment * plane);
            int dstBase = row * points;
            for (int p = 0; p < points; p++)
            {
                int at = (dstBase + p) * 2;
                double ix = coords[at] * width - 0.5;
                double iy = coords[at + 1] * height - 0.5;
                int x0 = (int)Math.Floor(ix);
                int y0 = (int)Math.Floor(iy);
                double fx = ix - x0;
                double fy = iy - y0;
                double omx = 1.0 - fx;
                double omy = 1.0 - fy;
                int x1 = x0 + 1;
                int y1 = y0 + 1;
                bool x0In = (uint)x0 < (uint)width;
                bool x1In = (uint)x1 < (uint)width;
                bool y0In = (uint)y0 < (uint)height;
                bool y1In = (uint)y1 < (uint)height;

                double sum = 0.0;
                if (y0In)
                {
                    int row0 = srcBase + y0 * width;
                    if (x0In) sum += omx * omy * src[row0 + x0];
                    if (x1In) sum += fx * omy * src[row0 + x1];
                }
                if (y1In)
                {
                    int row1 = srcBase + y1 * width;
                    if (x0In) sum += omx * fy * src[row1 + x0];
                    if (x1In) sum += fx * fy * src[row1 + x1];
                }
                result[dstBase + p] = sum;
            }
        }
        return result;
    }

    /// <summary><c>point_sample</c> of mask logits <c>[rows, height * width]</c> on the tape: <c>[rows, points]</c>
    /// (fused differentiable bilinear gather with custom tape backward).</summary>
    [AiDotNet.Attributes.ScalarKernel("Fused differentiable bilinear point sampling.")]
    internal static Tensor<T> Sample<T>(Tensor<T> logits, int height, int width, double[] coords, int points, bool shared)
    {
        int rows = logits.Shape[0];
        int plane = height * width;
        var ops = MathHelper.GetNumericOperations<T>();
        var srcTensor = logits.Contiguous();
        int cornerCount = shared ? points : rows * points;
        var (i0, i1, i2, i3, w0, w1, w2, w3) = ComputePlaneCorners(height, width, coords, cornerCount);
        Tensor<T> result;
        if (srcTensor is Tensor<float> srcTensorF)
        {
            var srcF = srcTensorF.AsSpan();
            var outF = new float[rows * points];
            for (int r = 0; r < rows; r++)
            {
                int srcBase = r * plane;
                int dstBase = r * points;
                int cBase = shared ? 0 : dstBase;
                for (int p = 0; p < points; p++)
                {
                    int cp = cBase + p;
                    outF[dstBase + p] =
                        (float)w0[cp] * srcF[srcBase + i0[cp]] +
                        (float)w1[cp] * srcF[srcBase + i1[cp]] +
                        (float)w2[cp] * srcF[srcBase + i2[cp]] +
                        (float)w3[cp] * srcF[srcBase + i3[cp]];
                }
            }
            result = (Tensor<T>)(object)new Tensor<float>(outF, new[] { rows, points });
        }
        else if (srcTensor is Tensor<double> srcTensorD)
        {
            var srcD = srcTensorD.AsSpan();
            var outD = new double[rows * points];
            for (int r = 0; r < rows; r++)
            {
                int srcBase = r * plane;
                int dstBase = r * points;
                int cBase = shared ? 0 : dstBase;
                for (int p = 0; p < points; p++)
                {
                    int cp = cBase + p;
                    outD[dstBase + p] =
                        w0[cp] * srcD[srcBase + i0[cp]] +
                        w1[cp] * srcD[srcBase + i1[cp]] +
                        w2[cp] * srcD[srcBase + i2[cp]] +
                        w3[cp] * srcD[srcBase + i3[cp]];
                }
            }
            result = (Tensor<T>)(object)new Tensor<double>(outD, new[] { rows, points });
        }
        else
        {
            var srcSpan = srcTensor.AsSpan();
            var outData = new T[rows * points];
            for (int r = 0; r < rows; r++)
            {
                int srcBase = r * plane;
                int dstBase = r * points;
                int cBase = shared ? 0 : dstBase;
                for (int p = 0; p < points; p++)
                {
                    int cp = cBase + p;
                    T s = ops.Multiply(ops.FromDouble(w0[cp]), srcSpan[srcBase + i0[cp]]);
                    s = ops.Add(s, ops.Multiply(ops.FromDouble(w1[cp]), srcSpan[srcBase + i1[cp]]));
                    s = ops.Add(s, ops.Multiply(ops.FromDouble(w2[cp]), srcSpan[srcBase + i2[cp]]));
                    s = ops.Add(s, ops.Multiply(ops.FromDouble(w3[cp]), srcSpan[srcBase + i3[cp]]));
                    outData[dstBase + p] = s;
                }
            }
            result = new Tensor<T>(outData, new[] { rows, points });
        }

        DifferentiableOps.RecordUnary("MaskPointSample", result, logits, (gradOutput, inputs, _, _, eng, grads) =>
        {
            var gOutContig = gradOutput.Contiguous();
            Tensor<T> gInTensor;
            if (gOutContig is Tensor<float> gOutTensorF)
            {
                var gOutF = gOutTensorF.AsSpan();
                var gInF = new float[rows * plane];
                for (int r = 0; r < rows; r++)
                {
                    int inBase = r * plane;
                    int outBase = r * points;
                    int cBase = shared ? 0 : outBase;
                    for (int p = 0; p < points; p++)
                    {
                        float g = gOutF[outBase + p];
                        int cp = cBase + p;
                        float cw0 = (float)w0[cp]; if (cw0 != 0f) gInF[inBase + i0[cp]] += g * cw0;
                        float cw1 = (float)w1[cp]; if (cw1 != 0f) gInF[inBase + i1[cp]] += g * cw1;
                        float cw2 = (float)w2[cp]; if (cw2 != 0f) gInF[inBase + i2[cp]] += g * cw2;
                        float cw3 = (float)w3[cp]; if (cw3 != 0f) gInF[inBase + i3[cp]] += g * cw3;
                    }
                }
                gInTensor = (Tensor<T>)(object)new Tensor<float>(gInF, inputs[0].Shape.ToArray());
            }
            else if (gOutContig is Tensor<double> gOutTensorD)
            {
                var gOutD = gOutTensorD.AsSpan();
                var gInD = new double[rows * plane];
                for (int r = 0; r < rows; r++)
                {
                    int inBase = r * plane;
                    int outBase = r * points;
                    int cBase = shared ? 0 : outBase;
                    for (int p = 0; p < points; p++)
                    {
                        double g = gOutD[outBase + p];
                        int cp = cBase + p;
                        double cw0 = w0[cp]; if (cw0 != 0.0) gInD[inBase + i0[cp]] += g * cw0;
                        double cw1 = w1[cp]; if (cw1 != 0.0) gInD[inBase + i1[cp]] += g * cw1;
                        double cw2 = w2[cp]; if (cw2 != 0.0) gInD[inBase + i2[cp]] += g * cw2;
                        double cw3 = w3[cp]; if (cw3 != 0.0) gInD[inBase + i3[cp]] += g * cw3;
                    }
                }
                gInTensor = (Tensor<T>)(object)new Tensor<double>(gInD, inputs[0].Shape.ToArray());
            }
            else
            {
                var gOut = gOutContig.AsSpan();
                var gInData = new T[rows * plane];
                for (int r = 0; r < rows; r++)
                {
                    int inBase = r * plane;
                    int outBase = r * points;
                    int cBase = shared ? 0 : outBase;
                    for (int p = 0; p < points; p++)
                    {
                        T g = gOut[outBase + p];
                        int cp = cBase + p;
                        if (w0[cp] != 0.0) gInData[inBase + i0[cp]] = ops.Add(gInData[inBase + i0[cp]], ops.Multiply(g, ops.FromDouble(w0[cp])));
                        if (w1[cp] != 0.0) gInData[inBase + i1[cp]] = ops.Add(gInData[inBase + i1[cp]], ops.Multiply(g, ops.FromDouble(w1[cp])));
                        if (w2[cp] != 0.0) gInData[inBase + i2[cp]] = ops.Add(gInData[inBase + i2[cp]], ops.Multiply(g, ops.FromDouble(w2[cp])));
                        if (w3[cp] != 0.0) gInData[inBase + i3[cp]] = ops.Add(gInData[inBase + i3[cp]], ops.Multiply(g, ops.FromDouble(w3[cp])));
                    }
                }
                gInTensor = new Tensor<T>(gInData, inputs[0].Shape.ToArray());
            }

            DifferentiableOps.AccumulateGrad(grads, inputs[0], gInTensor, eng);
        });
        return result;
    }

    private readonly struct UncertainKeyComparer : IComparer<int>
    {
        private readonly double[] _keys;
        public UncertainKeyComparer(double[] keys) => _keys = keys;
        public int Compare(int a, int b)
        {
            double ka = _keys[a], kb = _keys[b];
            return ka != kb ? ka.CompareTo(kb) : a.CompareTo(b);
        }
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
#if NET8_0_OR_GREATER
            order.AsSpan().Sort(new UncertainKeyComparer(keys));
#else
            Array.Sort(order, new UncertainKeyComparer(keys));
#endif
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
