using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// The weights of a DINO-style mask set-prediction loss: the matching costs and the loss terms (class focal loss, mask
/// loss, Dice, box L1 and GIoU), each normalized by the number of ground-truth segments in the batch.
/// </summary>
/// <param name="ClassWeight">Weight of the sigmoid focal class loss.</param>
/// <param name="MaskWeight">Weight of the per-pixel mask loss (BCE, or sigmoid focal when <paramref name="FocalMaskLoss"/>).</param>
/// <param name="DiceWeight">Weight of the Dice loss.</param>
/// <param name="BoxWeight">Weight of the box L1 loss.</param>
/// <param name="GIoUWeight">Weight of the box GIoU loss.</param>
/// <param name="FocalMaskLoss">Whether the mask loss is a per-pixel sigmoid focal loss rather than BCE.</param>
/// <param name="CostClass">Matching weight of the focal class cost.</param>
/// <param name="CostMask">Matching weight of the mask BCE cost.</param>
/// <param name="CostDice">Matching weight of the Dice cost.</param>
/// <param name="CostBox">Matching weight of the box L1 cost.</param>
/// <param name="CostGIoU">Matching weight of the negative-GIoU cost.</param>
/// <param name="Points">The point sampling of the mask terms (uniform shared points for the matching cost, importance-
/// sampled points for the loss), or null for every pixel at the mask-logit resolution.</param>
internal sealed record MaskDinoLossWeights(
    double ClassWeight, double MaskWeight, double DiceWeight, double BoxWeight, double GIoUWeight, bool FocalMaskLoss,
    double CostClass, double CostMask, double CostDice, double CostBox, double CostGIoU, MaskPointSamplingSettings? Points = null)
{
    /// <summary>
    /// Mask DINO's (IDEA-Research/MaskDINO <c>maskdino/config.py</c>: CLASS_WEIGHT 4.0, MASK_WEIGHT 5.0, DICE_WEIGHT 5.0,
    /// BOX_WEIGHT 5.0, GIOU_WEIGHT 2.0; the matcher uses the same weights for class, mask, Dice, box and GIoU costs).
    /// The mask terms read 12544 points (TRAIN_NUM_POINTS, OVERSAMPLE_RATIO 3.0, IMPORTANCE_SAMPLE_RATIO 0.75). MQ-Former
    /// keeps Mask DINO's criterion.
    /// </summary>
    internal static MaskDinoLossWeights MaskDino { get; } = new(4.0, 5.0, 5.0, 5.0, 2.0, false, 4.0, 5.0, 5.0, 5.0, 2.0,
        MaskPointSamplingSettings.Mask2Former);

    /// <summary>
    /// UNINEXT's (MasterBin-IIAU/UNINEXT <c>projects/UNINEXT/uninext/config.py</c>: CLASS_WEIGHT 2.0, MASK_WEIGHT 2.0
    /// with a sigmoid focal mask loss, DICE_WEIGHT 5.0, L1_WEIGHT 5.0, GIOU_WEIGHT 2.0; matching costs class 2, box 5,
    /// GIoU 2 and no mask cost).
    /// </summary>
    internal static MaskDinoLossWeights Uninext { get; } = new(2.0, 2.0, 5.0, 5.0, 2.0, true, 2.0, 0.0, 0.0, 5.0, 2.0);
}

/// <summary>
/// The Hungarian set-prediction loss of Mask DINO (Li et al., CVPR 2023, <c>maskdino/modeling/criterion.py</c> and
/// <c>matcher.py</c>) on semantic targets: each class present in an image is one segment whose box is its mask's bounding
/// box. Every prediction (the two-stage encoder output, the initial queries and each decoder layer) is matched to the
/// segments by the focal class, mask BCE, Dice, box L1 and negative-GIoU costs, and the matched pairs are supervised with
/// the sigmoid focal class loss (alpha 0.25, gamma 2, summed over queries and classes), the mask BCE and Dice and the
/// box L1 and GIoU losses, all divided by the number of segments. With denoising (<c>DN: "seg"</c>), every decoder-stage
/// prediction's denoising part is supervised by the same losses against the segments its copies were built from, without
/// matching, divided by the number of segments times the number of groups.
/// </summary>
/// <remarks>
/// <para>
/// The mask terms follow <c>HungarianMatcher</c> and <c>loss_masks</c>: the matching cost reads every mask at one set of
/// uniform points per image, and the loss reads each matched pair at PointRend's importance-sampled points (the most
/// uncertain of the oversampled candidates of the detached prediction, plus uniform ones), both by bilinear
/// <c>point_sample</c> of the prediction (at the mask-feature resolution) and of the ground truth (at the target's
/// resolution). The points are drawn from the given generator in the reference's order per prediction: the matcher's per
/// image, then the loss's candidates and uniform points over the batch's matched pairs. With no point sampling
/// (<see cref="MaskDinoLossWeights.Points"/> null, UNINEXT's dense mask loss) every pixel at the mask-logit resolution is
/// used.
/// </para>
/// </remarks>
internal static class MaskDinoSetLoss
{
    private const double FocalAlpha = 0.25;
    private const double FocalGamma = 2.0;

    /// <summary>
    /// The training loss of <paramref name="network"/> on <paramref name="image"/>: the denoising groups (when the
    /// network has a denoising budget) and the sampled mask points are drawn from
    /// <see cref="MaskDinoNetwork{T}.TrainingRandom"/>, and the decoder runs with the encoder output and the denoising
    /// queries. UNINEXT's network retrieves by <paramref name="prompts"/> <c>[B, L, Dl]</c> (one per class), fused with
    /// the image first.
    /// </summary>
    internal static Tensor<T> Loss<T>(MaskDinoNetwork<T> network, Tensor<T> image, Tensor<T> target, int classes, int? ignoreIndex,
        MaskDinoLossWeights weights, Tensor<T>? prompts = null)
    {
        var (maskFeatures, levels, fused) = network.Encode(image, prompts);
        var random = network.TrainingRandom;
        var (maskHeight, maskWidth) = network.MaskLogitSize(maskFeatures);
        var truth = Targets<T>.Create(target, classes, maskFeatures.Shape[0], maskHeight, maskWidth, ignoreIndex, weights);
        var c = network.Configuration;
        var denoising = c.DenoisingQueries > 0
            ? MaskDinoDenoising.Create(truth.Segments.Select(s => s.Classes).ToArray(), truth.Boxes, c.Classes, c.DenoisingQueries,
                MaskDinoDenoising.DefaultNoiseScale, random.NextDouble, random.Next)
            : null;
        return Loss(network.Decode(maskFeatures, levels, encoderOutput: true, denoising, fused, image.Shape[2], image.Shape[3]), truth, weights,
            denoising, random.NextDouble);
    }

    /// <summary>The summed loss over <paramref name="predictions"/> against a semantic <paramref name="target"/>; the
    /// predictions' denoising parts are supervised against <paramref name="denoising"/>'s groups, and the sampled mask
    /// points are drawn from <paramref name="uniform"/> (required when <see cref="MaskDinoLossWeights.Points"/> is set).</summary>
    internal static Tensor<T> Loss<T>(IReadOnlyList<MaskDinoPrediction<T>> predictions, Tensor<T> target, int classes, int? ignoreIndex,
        MaskDinoLossWeights weights, MaskDinoDenoising? denoising = null, Func<double>? uniform = null)
    {
        if (predictions is null || predictions.Count == 0) throw new ArgumentException("The decoder produced no prediction.", nameof(predictions));
        var final = predictions[predictions.Count - 1];
        var truth = Targets<T>.Create(target, classes, final.MaskLogits.Shape[0], final.Height, final.Width, ignoreIndex, weights);
        return Loss(predictions, truth, weights, denoising, uniform);
    }

    private static Tensor<T> Loss<T>(IReadOnlyList<MaskDinoPrediction<T>> predictions, Targets<T> truth, MaskDinoLossWeights weights,
        MaskDinoDenoising? denoising, Func<double>? uniform)
    {
        if (weights.Points is not null && uniform is null)
            throw new ArgumentException("Point-sampled mask terms need a generator.", nameof(uniform));
        var engine = AiDotNetEngine.Current;
        double count = Math.Max(1, truth.Segments.Sum(s => s.Classes.Length));
        Tensor<T>? total = null;
        foreach (var prediction in predictions)
        {
            total = Add(engine, total, PredictionLoss(engine, prediction, truth, count, weights, null, uniform));
            if (prediction.Denoising is { } known && denoising is not null)
                total = Add(engine, total, PredictionLoss(engine, known, truth, count * denoising.Groups, weights, denoising.Pairs, uniform));
        }

        return total ?? throw new InvalidOperationException("The decoder produced no prediction.");
    }

    /// <summary>The ground truth of a batch: each image's segments (at the target's resolution when the mask terms are
    /// point-sampled, else at the mask-logit resolution) and their boxes.</summary>
    private sealed class Targets<T>
    {
        private Targets(MaskSetPredictionLoss.Segments<T>[] segments, int height, int width, double[][] boxes)
        {
            Segments = segments;
            Height = height;
            Width = width;
            Boxes = boxes;
            Hosts = segments.Select(s => s.Masks.Cast<double>().ToArray()).ToArray();
        }

        internal MaskSetPredictionLoss.Segments<T>[] Segments { get; }
        internal int Height { get; }
        internal int Width { get; }
        internal double[][] Boxes { get; }
        internal double[][] Hosts { get; }

        internal static Targets<T> Create(Tensor<T> target, int classes, int batch, int maskHeight, int maskWidth, int? ignoreIndex,
            MaskDinoLossWeights weights)
        {
            int height = maskHeight, width = maskWidth;
            if (weights.Points is not null && target.Rank >= 3)
            {
                height = target.Shape[target.Rank - 2];
                width = target.Shape[target.Rank - 1];
            }

            var segments = Mask2FormerNetwork<T>.SemanticSegments(target, classes, batch, height, width, ignoreIndex);
            return new Targets<T>(segments, height, width, segments.Select(s => MaskBoxes(s.Masks, height, width)).ToArray());
        }
    }

    private static Tensor<T> PredictionLoss<T>(IEngine engine, MaskDinoPrediction<T> prediction, Targets<T> truth, double count,
        MaskDinoLossWeights w, Func<int, (int[] Segment, int[] Prediction)>? fixedPairs, Func<double>? uniform)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var segments = truth.Segments;
        int b = prediction.ClassLogits.Shape[0], n = prediction.ClassLogits.Shape[1], k = prediction.ClassLogits.Shape[2];
        // UNINEXT's encoder output has no masks (its criterion skips them there) and one object score per token.
        bool hasMasks = prediction.HasMasks;
        int hw = hasMasks ? prediction.MaskLogits.Shape[2] : 0;
        var points = hasMasks ? w.Points : null;
        Tensor<T>? classLoss = null, maskLoss = null, diceLoss = null, l1Loss = null, giouLoss = null;
        var sampledRows = new List<Tensor<T>>();
        var sampledTruth = new List<double>();
        for (int i = 0; i < b; i++)
        {
            var cls = engine.Reshape(engine.TensorSlice(prediction.ClassLogits, new[] { i, 0, 0 }, new[] { 1, n, k }), new[] { n, k });
            var masks = hasMasks
                ? engine.Reshape(engine.TensorSlice(prediction.MaskLogits, new[] { i, 0, 0 }, new[] { 1, n, hw }), new[] { n, hw })
                : null;
            var classes = prediction.ClassAgnostic ? new int[segments[i].Classes.Length] : segments[i].Classes;
            var box = engine.Reshape(engine.TensorSlice(prediction.Boxes, new[] { i, 0, 0 }, new[] { 1, n, 4 }), new[] { n, 4 });
            int m = segments[i].Classes.Length;
            int[] segment = Array.Empty<int>(), matched = Array.Empty<int>();
            if (fixedPairs is not null)
            {
                (segment, matched) = fixedPairs(i);
            }
            else
            {
                // The matcher draws its shared uniform points for every image (torch.rand(1, num_points, 2)).
                var shared = points is null ? null : MaskPointSampling.UniformCoordinates(points.Points, Uniform(uniform));
                if (m > 0)
                {
                    Tensor<T> cost;
                    using (new NoGradScope<T>())
                    {
                        cost = MatchingCost(engine, cls, masks is null ? null : MatchingMasks(masks, prediction.Height, prediction.Width, shared, points),
                            masks is null ? null : MatchingTruth(truth, i, shared, points), box, classes, truth.Boxes[i], w);
                    }

                    (segment, matched) = MaskSetPredictionLoss.Match(cost);
                    // linear_sum_assignment over [queries, segments] lists the pairs by query.
                    var byQuery = Enumerable.Range(0, matched.Length).OrderBy(p => matched[p]).ToArray();
                    segment = byQuery.Select(p => segment[p]).ToArray();
                    matched = byQuery.Select(p => matched[p]).ToArray();
                }
            }

            // Sigmoid focal class loss over every query and class; matched queries target their segment's class.
            var oneHot = new double[n * k];
            for (int p = 0; p < segment.Length; p++) oneHot[matched[p] * k + classes[segment[p]]] = 1;
            classLoss = Add(engine, classLoss, engine.ReduceSum(SigmoidFocal(engine, cls, new Tensor<double>(oneHot, new[] { n, k }).Cast<T>()), null));
            if (segment.Length == 0) continue;

            int pairs = segment.Length;
            var querySelect = engine.TensorOneHot<T>(new Tensor<int>(matched, new[] { pairs }), n);
            if (masks is not null && points is not null)
            {
                sampledRows.Add(engine.TensorMatMul(querySelect, masks));                                // [P, HW]
                int plane = truth.Height * truth.Width;
                foreach (int s in segment)
                    for (int j = 0; j < plane; j++) sampledTruth.Add(truth.Hosts[i][s * plane + j]);
            }
            else if (masks is not null)
            {
                var segmentSelect = engine.TensorOneHot<T>(new Tensor<int>(segment, new[] { pairs }), m);
                var (mask, dice) = MaskTerms(engine, engine.TensorMatMul(querySelect, masks), engine.TensorMatMul(segmentSelect, segments[i].Masks),
                    hw, w.FocalMaskLoss);
                maskLoss = Add(engine, maskLoss, mask);
                diceLoss = Add(engine, diceLoss, dice);
            }

            var predictedBoxes = engine.TensorMatMul(querySelect, box);                                   // [P, 4]
            var truthBoxes = new double[pairs * 4];
            for (int p = 0; p < pairs; p++) Array.Copy(truth.Boxes[i], segment[p] * 4, truthBoxes, p * 4, 4);
            var truthTensor = new Tensor<double>(truthBoxes, new[] { pairs, 4 }).Cast<T>();
            l1Loss = Add(engine, l1Loss, engine.ReduceSum(engine.TensorAbs(engine.TensorSubtract(predictedBoxes, truthTensor)), null));
            giouLoss = Add(engine, giouLoss, engine.ReduceSum(engine.TensorGIoULoss(Corners(engine, predictedBoxes), Corners(engine, truthTensor)), null));
        }

        if (points is not null && sampledRows.Count > 0)
        {
            // loss_masks over the batch's matched pairs at once: importance-sampled points of the detached predictions.
            var rows = sampledRows.Count == 1 ? sampledRows[0] : engine.TensorConcatenate(sampledRows.ToArray(), 0);
            int r = rows.Shape[0];
            var coords = MaskPointSampling.UncertainCoordinates(rows.Cast<double>().ToArray(), r, prediction.Height, prediction.Width,
                points, Uniform(uniform));
            var x = MaskPointSampling.Sample(rows, prediction.Height, prediction.Width, coords, points.Points, false);
            var y = new Tensor<double>(MaskPointSampling.Sample(sampledTruth.ToArray(), r, truth.Height, truth.Width, coords, points.Points, false),
                new[] { r, points.Points }).Cast<T>();
            (maskLoss, diceLoss) = MaskTerms(engine, x, y, points.Points, w.FocalMaskLoss);
        }

        var total = engine.TensorMultiplyScalar(classLoss ?? throw new ArgumentException("The prediction has no image.", nameof(prediction)),
            ops.FromDouble(w.ClassWeight / count));
        if (maskLoss is not null && diceLoss is not null)
        {
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(maskLoss, ops.FromDouble(w.MaskWeight / count)));
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(diceLoss, ops.FromDouble(w.DiceWeight / count)));
        }

        if (l1Loss is not null && giouLoss is not null)
        {
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(l1Loss, ops.FromDouble(w.BoxWeight / count)));
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(giouLoss, ops.FromDouble(w.GIoUWeight / count)));
        }

        return total;
    }

    private static Func<double> Uniform(Func<double>? uniform)
        => uniform ?? throw new ArgumentException("Point-sampled mask terms need a generator.", nameof(uniform));

    /// <summary>The summed per-row mean mask loss (BCE or sigmoid focal) and the summed Dice loss of logits
    /// <paramref name="x"/> <c>[P, C]</c> against (possibly soft) targets <paramref name="y"/> over <paramref name="columns"/>
    /// points or pixels.</summary>
    private static (Tensor<T> Mask, Tensor<T> Dice) MaskTerms<T>(IEngine engine, Tensor<T> x, Tensor<T> y, int columns, bool focal)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var perPixel = focal
            ? SigmoidFocal(engine, x, y)
            : engine.TensorSubtract(engine.Softplus(x), engine.TensorMultiply(x, y));
        var mask = engine.TensorMultiplyScalar(engine.ReduceSum(perPixel, null), ops.FromDouble(1.0 / columns));
        var sigmoid = engine.TensorSigmoid(x);
        var dice = engine.ScalarMinusTensor(ops.One, engine.TensorDivide(
            engine.TensorAddScalar(engine.TensorMultiplyScalar(engine.ReduceSum(engine.TensorMultiply(sigmoid, y), new[] { 1 }, false), ops.FromDouble(2.0)), ops.One),
            engine.TensorAddScalar(engine.TensorAdd(engine.ReduceSum(sigmoid, new[] { 1 }, false), engine.ReduceSum(y, new[] { 1 }, false)), ops.One)));
        return (mask, engine.ReduceSum(dice, null));
    }

    /// <summary>The matcher's prediction masks <c>[N, C]</c> in double: sampled at the shared points, or every pixel.</summary>
    private static Tensor<double> MatchingMasks<T>(Tensor<T> masks, int height, int width, double[]? shared, MaskPointSamplingSettings? points)
    {
        int n = masks.Shape[0];
        if (shared is null || points is null) return masks.Cast<double>();
        return new Tensor<double>(MaskPointSampling.Sample(masks.Cast<double>().ToArray(), n, height, width, shared, points.Points, true),
            new[] { n, points.Points });
    }

    /// <summary>The matcher's ground-truth masks <c>[M, C]</c>: sampled at the shared points, or every pixel.</summary>
    private static Tensor<double> MatchingTruth<T>(Targets<T> truth, int image, double[]? shared, MaskPointSamplingSettings? points)
    {
        int m = truth.Segments[image].Classes.Length;
        if (shared is null || points is null) return truth.Segments[image].Masks.Cast<double>();
        return new Tensor<double>(MaskPointSampling.Sample(truth.Hosts[image], m, truth.Height, truth.Width, shared, points.Points, true),
            new[] { m, points.Points });
    }

    /// <summary>
    /// The per-element sigmoid focal loss <c>-alpha_t (1 - p_t)^gamma log(p_t)</c> (Lin et al. 2017) of logits against
    /// binary targets, with <c>log(p) = -softplus(-x)</c> and <c>log(1 - p) = -softplus(x)</c>.
    /// </summary>
    private static Tensor<T> SigmoidFocal<T>(IEngine engine, Tensor<T> logits, Tensor<T> targets)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var crossEntropy = engine.TensorSubtract(engine.Softplus(logits), engine.TensorMultiply(logits, targets));
        var p = engine.TensorSigmoid(logits);
        // 1 - p_t = p + t - 2 p t; alpha_t = (1 - alpha) + (2 alpha - 1) t.
        var oneMinusPt = engine.TensorSubtract(engine.TensorAdd(p, targets),
            engine.TensorMultiplyScalar(engine.TensorMultiply(p, targets), ops.FromDouble(2.0)));
        var alphaT = engine.TensorAddScalar(engine.TensorMultiplyScalar(targets, ops.FromDouble(2 * FocalAlpha - 1)), ops.FromDouble(1 - FocalAlpha));
        var modulation = engine.TensorMultiply(oneMinusPt, oneMinusPt); // gamma = 2
        return engine.TensorMultiply(engine.TensorMultiply(alphaT, modulation), crossEntropy);
    }

    /// <summary>Boxes <c>[P, 4]</c> from (cx, cy, w, h) to (x1, y1, x2, y2).</summary>
    private static Tensor<T> Corners<T>(IEngine engine, Tensor<T> boxes)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int p = boxes.Shape[0];
        Tensor<T> Column(int j) => engine.TensorSlice(boxes, new[] { 0, j }, new[] { p, 1 });
        var halfW = engine.TensorMultiplyScalar(Column(2), ops.FromDouble(0.5));
        var halfH = engine.TensorMultiplyScalar(Column(3), ops.FromDouble(0.5));
        return engine.TensorConcatenate(new[]
        {
            engine.TensorSubtract(Column(0), halfW), engine.TensorSubtract(Column(1), halfH),
            engine.TensorAdd(Column(0), halfW), engine.TensorAdd(Column(1), halfH),
        }, 1);
    }

    /// <summary>
    /// The matching cost <c>[M, N]</c> of one image (<c>HungarianMatcher.memory_efficient_forward</c>): the focal class
    /// cost <c>alpha (1 - p)^gamma (-log p) - (1 - alpha) p^gamma (-log(1 - p))</c> at the segment's class, the box L1
    /// distance, the negative GIoU, the mean mask BCE and the Dice cost.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host Hungarian-matching cost of one image; no gradient flows through it.")]
    private static Tensor<T> MatchingCost<T>(IEngine engine, Tensor<T> classLogits, Tensor<double>? maskLogits, Tensor<double>? truthMasks,
        Tensor<T> boxes, int[] classes, double[] targetBoxes, MaskDinoLossWeights w)
    {
        int n = classLogits.Shape[0], k = classLogits.Shape[1], m = classes.Length;
        var logits = classLogits.Cast<double>().ToArray();
        var box = boxes.Cast<double>().ToArray();
        var cost = new double[m * n];
        for (int s = 0; s < m; s++)
        {
            int c = classes[s];
            for (int q = 0; q < n; q++)
            {
                double p = 1 / (1 + Math.Exp(-logits[q * k + c]));
                double positive = FocalAlpha * Math.Pow(1 - p, FocalGamma) * -Math.Log(p + 1e-8);
                double negative = (1 - FocalAlpha) * Math.Pow(p, FocalGamma) * -Math.Log(1 - p + 1e-8);
                double l1 = 0;
                for (int j = 0; j < 4; j++) l1 += Math.Abs(box[q * 4 + j] - targetBoxes[s * 4 + j]);
                cost[s * n + q] = w.CostClass * (positive - negative) + w.CostBox * l1
                    - w.CostGIoU * GeneralizedIoU(box, q * 4, targetBoxes, s * 4);
            }
        }

        if ((w.CostMask != 0 || w.CostDice != 0) && maskLogits is not null && truthMasks is not null)
        {
            int hw = maskLogits.Shape[1];
            var x = maskLogits;
            var y = truthMasks;
            var softplusSum = engine.ReduceSum(engine.Softplus(x), new[] { 1 }, false).ToArray();          // [N]
            var dot = engine.TensorMatMul(y, engine.TensorTranspose(x)).ToArray();                         // [M, N]
            var sigmoid = engine.TensorSigmoid(x);
            var overlap = engine.TensorMatMul(y, engine.TensorTranspose(sigmoid)).ToArray();               // [M, N]
            var sigmoidSum = engine.ReduceSum(sigmoid, new[] { 1 }, false).ToArray();
            var area = engine.ReduceSum(y, new[] { 1 }, false).ToArray();
            for (int s = 0; s < m; s++)
            {
                for (int q = 0; q < n; q++)
                {
                    double bce = (softplusSum[q] - dot[s * n + q]) / hw;
                    double dice = 1 - (2 * overlap[s * n + q] + 1) / (sigmoidSum[q] + area[s] + 1);
                    cost[s * n + q] += w.CostMask * bce + w.CostDice * dice;
                }
            }
        }

        return new Tensor<double>(cost, new[] { m, n }).Cast<T>();
    }

    [AiDotNet.Attributes.ScalarKernel("Host GIoU of two (cx, cy, w, h) boxes for the matching cost.")]
    private static double GeneralizedIoU(double[] a, int ai, double[] b, int bi)
    {
        double ax1 = a[ai] - a[ai + 2] / 2, ay1 = a[ai + 1] - a[ai + 3] / 2, ax2 = a[ai] + a[ai + 2] / 2, ay2 = a[ai + 1] + a[ai + 3] / 2;
        double bx1 = b[bi] - b[bi + 2] / 2, by1 = b[bi + 1] - b[bi + 3] / 2, bx2 = b[bi] + b[bi + 2] / 2, by2 = b[bi + 1] + b[bi + 3] / 2;
        double areaA = Math.Max(0, ax2 - ax1) * Math.Max(0, ay2 - ay1), areaB = Math.Max(0, bx2 - bx1) * Math.Max(0, by2 - by1);
        double inter = Math.Max(0, Math.Min(ax2, bx2) - Math.Max(ax1, bx1)) * Math.Max(0, Math.Min(ay2, by2) - Math.Max(ay1, by1));
        double union = areaA + areaB - inter;
        double hull = (Math.Max(ax2, bx2) - Math.Min(ax1, bx1)) * (Math.Max(ay2, by2) - Math.Min(ay1, by1));
        double iou = union > 0 ? inter / union : 0;
        return hull > 0 ? iou - (hull - union) / hull : iou;
    }

    /// <summary>
    /// Each segment's bounding box as normalized (cx, cy, w, h), <c>[M * 4]</c>: Mask DINO's dataset mappers set
    /// <c>gt_boxes = BitMasks.get_bounding_boxes()</c> (x1 = first, x2 = last foreground column + 1, likewise rows) and
    /// <c>prepare_targets</c> converts them with box_xyxy_to_cxcywh over the image size.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host bounding boxes of the ground-truth masks.")]
    private static double[] MaskBoxes<T>(Tensor<T> masks, int height, int width)
    {
        int m = masks.Shape[0];
        var data = masks.Cast<double>().ToArray();
        var result = new double[m * 4];
        for (int s = 0; s < m; s++)
        {
            int x1 = width, y1 = height, x2 = -1, y2 = -1;
            for (int yy = 0; yy < height; yy++)
            {
                for (int xx = 0; xx < width; xx++)
                {
                    if (data[s * height * width + yy * width + xx] <= 0.5) continue;
                    if (xx < x1) x1 = xx;
                    if (xx > x2) x2 = xx;
                    if (yy < y1) y1 = yy;
                    if (yy > y2) y2 = yy;
                }
            }

            if (x2 < 0) continue;
            // BitMasks.get_bounding_boxes: (x1, y1, x2 + 1, y2 + 1) of the foreground pixel indices.
            result[s * 4] = (x1 + x2 + 1) / 2.0 / width;
            result[s * 4 + 1] = (y1 + y2 + 1) / 2.0 / height;
            result[s * 4 + 2] = (x2 + 1 - x1) / (double)width;
            result[s * 4 + 3] = (y2 + 1 - y1) / (double)height;
        }

        return result;
    }

    private static Tensor<T> Add<T>(IEngine engine, Tensor<T>? sum, Tensor<T> term) => sum is null ? term : engine.TensorAdd(sum, term);
}
