using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Helpers;
using AiDotNet.Training;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>The losses DINO-X adds to Grounding DINO's: masks, keypoints, and the alignment of visual prompts with words.</summary>
internal static class DinoXLoss<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>How far each keypoint may lie off, relative to the object's size: COCO's constants for a person and
    /// COCO-WholeBody's for a hand.</summary>
    internal static readonly double[][] Tolerances =
    {
        new[] { .026, .025, .025, .035, .035, .079, .079, .072, .072, .062, .062, .107, .107, .087, .087, .089, .089 },
        new[] { .029, .022, .035, .037, .047, .026, .025, .024, .035, .018, .024, .022, .026, .017, .021, .021, .032, .02, .019, .022, .031 },
    };

    /// <summary>T-Rex2's region-level alignment (equation 9): each visual prompt <c>[K, D]</c> should be most similar to its own
    /// category's words <c>[K, D]</c>, an InfoNCE loss on their dot products.</summary>
    public static Tensor<T> Alignment(IEngine engine, Tensor<T> visual, Tensor<T> text)
    {
        int k = visual.Shape[0];
        var logits = engine.TensorMatMul(visual, engine.TensorTranspose(text));
        var own = new double[k * k];
        for (int i = 0; i < k; i++) own[i * k + i] = -1.0 / k;
        return engine.ReduceSum(engine.TensorMultiply(engine.TensorLogSoftmax(logits, 1), new Tensor<double>(own, new[] { k, k }).Cast<T>()), null);
    }

    /// <summary>
    /// Mask2Former's mask losses on sampled points: cross-entropy and dice of mask logits <c>[M, h, w]</c> against masks
    /// <c>[M, H, W]</c>, each summed over the masks and divided by their number. Three quarters of the points are the most
    /// uncertain of three times as many random ones.
    /// </summary>
    public static (Tensor<T> CrossEntropy, Tensor<T> Dice) Masks(IEngine engine, Tensor<T> logits, Tensor<T> masks, int points, Func<double> uniform)
    {
        int m = logits.Shape[0], h = logits.Shape[1], w = logits.Shape[2];
        var sampled = SamplePoints(logits, masks, points, uniform);
        Tensor<T> Row(int row) => engine.Reshape(engine.TensorSlice(sampled, new[] { row, 0 }, new[] { 1, m * points }), new[] { m * points });
        var flat = engine.Reshape(logits, new[] { m * h * w, 1 });
        Tensor<T>? read = null;
        for (int corner = 0; corner < 4; corner++)
        {
            var term = engine.TensorMultiply(engine.Reshape(engine.TensorEmbeddingLookupFromFloatIndices(flat, Row(corner)), new[] { m * points }), Row(4 + corner));
            read = read is null ? term : engine.TensorAdd(read, term);
        }
        var x = read ?? throw new InvalidOperationException("No corner was sampled.");
        var y = Row(8);
        var notY = engine.ScalarMinusTensor(NumOps.One, y);
        var entropy = engine.TensorAdd(engine.TensorMultiply(y, engine.Softplus(engine.TensorNegate(x))), engine.TensorMultiply(notY, engine.Softplus(x)));
        Tensor<T> PerMask(Tensor<T> v) => engine.ReduceSum(engine.Reshape(v, new[] { m, points }), new[] { 1 }, keepDims: false);
        var p = engine.Sigmoid(x);
        var shared = engine.TensorAddScalar(engine.TensorMultiplyScalar(PerMask(engine.TensorMultiply(p, y)), NumOps.FromDouble(2.0)), NumOps.One);
        var sizes = engine.TensorAddScalar(engine.TensorAdd(PerMask(p), PerMask(y)), NumOps.One);
        var dice = engine.ScalarMinusTensor(NumOps.One, engine.TensorDivide(shared, sizes));
        return (engine.TensorMultiplyScalar(engine.ReduceSum(entropy, null), NumOps.FromDouble(1.0 / (points * (double)m))),
            engine.TensorMultiplyScalar(engine.ReduceSum(dice, null), NumOps.FromDouble(1.0 / m)));
    }

    // Per point: the four pixels of the logits around it (rows 0-3), their bilinear weights (4-7) and the mask there (8). A
    // compiled step draws the points anew at every replay; its own method, so that the replay holds only these values.
    private static Tensor<T> SamplePoints(Tensor<T> logits, Tensor<T> masks, int points, Func<double> uniform)
    {
        int m = logits.Shape[0], h = logits.Shape[1], w = logits.Shape[2], fullH = masks.Shape[1], fullW = masks.Shape[2];
        return CompiledStepHostValue<T>.Compute("DinoXMaskPoints", new[] { logits, masks }, new[] { 9, m * points }, (inputs, destination) =>
        {
            var at = MaskPointSampling.UncertainCoordinates(inputs[0].Contiguous().Cast<double>().ToArray(), m, h, w,
                MaskPointSamplingSettings.Mask2Former with { Points = points }, uniform);
            var (index, weight) = MaskPointSampling.Corners(m, h, w, at, points, false);
            var truth = MaskPointSampling.Sample(inputs[1].Contiguous().Cast<double>().ToArray(), m, fullH, fullW, at, points, false);
            var values = index.Select(row => Array.ConvertAll(row, v => (double)v)).Concat(weight).Append(truth).SelectMany(v => v).ToArray();
            new Tensor<double>(values, new[] { 9, m * points }).Cast<T>().AsSpan().CopyTo(destination.AsWritableSpan());
        });
    }

    /// <summary>
    /// ED-Pose's keypoint losses over the decoder's layers, and the visibility loss DINO-X adds: L1 on the visible points,
    /// one minus the object keypoint similarity (COCO's, with the box's area as the object's size), and cross-entropy.
    /// </summary>
    public static (Tensor<T> Points, Tensor<T> Similarity, Tensor<T> Visibility) Keypoints(IEngine engine, Tensor<T>[] predicted, Tensor<T>[] visibility,
        IReadOnlyList<IReadOnlyList<GroundingKeypoint>> gold, IReadOnlyList<double[]> boxes, double[] tolerances)
    {
        int m = gold.Count, n = tolerances.Length;
        var at = new double[m * n * 2];
        var seenTwice = new double[m * n * 2];
        var seen = new double[m * n];
        var falloff = new double[m * n];
        var share = new double[m * n];
        int visible = gold.Sum(k => k.Count(p => p.Visible)), objects = gold.Count(k => k.Any(p => p.Visible));
        for (int i = 0; i < m; i++)
        {
            int own = gold[i].Count(p => p.Visible);
            for (int k = 0; k < n; k++)
            {
                int cell = i * n + k;
                (at[2 * cell], at[2 * cell + 1]) = (gold[i][k].X, gold[i][k].Y);
                falloff[cell] = -1.0 / (2.0 * boxes[i][2] * boxes[i][3] * Math.Pow(2.0 * tolerances[k], 2));
                if (!gold[i][k].Visible) continue;
                seen[cell] = seenTwice[2 * cell] = seenTwice[2 * cell + 1] = 1.0;
                share[cell] = 1.0 / (own * (double)objects);
            }
        }
        Tensor<T> Constant(double[] values, params int[] shape) => new Tensor<double>(values, shape).Cast<T>();
        Tensor<T> Sum(Tensor<T> v) => engine.ReduceSum(v, null);
        var goldPoints = Constant(at, m, n, 2);
        var pointMask = Constant(seenTwice, m, n, 2);
        var falloffs = Constant(falloff, m, n);
        var shares = Constant(share, m, n);
        var seenTensor = Constant(seen, m, n);
        var unseen = engine.ScalarMinusTensor(NumOps.One, seenTensor);
        Tensor<T>? points = null, similarity = null, sight = null;
        foreach (var layer in predicted)
        {
            var off = engine.TensorMultiply(engine.TensorSubtract(layer, goldPoints), pointMask);
            var l1 = engine.TensorMultiplyScalar(Sum(engine.TensorAbs(off)), NumOps.FromDouble(1.0 / Math.Max(1, visible)));
            var squared = engine.ReduceSum(engine.TensorMultiply(off, off), new[] { 2 }, keepDims: false);
            var near = Sum(engine.TensorMultiply(engine.TensorExp(engine.TensorMultiply(squared, falloffs)), shares));
            var far = engine.TensorAddScalar(engine.TensorNegate(near), objects > 0 ? NumOps.One : NumOps.Zero);
            points = points is null ? l1 : engine.TensorAdd(points, l1);
            similarity = similarity is null ? far : engine.TensorAdd(similarity, far);
        }
        foreach (var layer in visibility)
        {
            var entropy = engine.TensorAdd(engine.TensorMultiply(seenTensor, engine.Softplus(engine.TensorNegate(layer))),
                engine.TensorMultiply(unseen, engine.Softplus(layer)));
            var mean = engine.TensorMultiplyScalar(Sum(entropy), NumOps.FromDouble(1.0 / (m * n)));
            sight = sight is null ? mean : engine.TensorAdd(sight, mean);
        }
        if (points is null || similarity is null || sight is null) throw new ArgumentException("The keypoint head has no layers.", nameof(predicted));
        return (points, similarity, sight);
    }
}
