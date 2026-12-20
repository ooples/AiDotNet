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
internal sealed record MaskDinoLossWeights(
    double ClassWeight, double MaskWeight, double DiceWeight, double BoxWeight, double GIoUWeight, bool FocalMaskLoss,
    double CostClass, double CostMask, double CostDice, double CostBox, double CostGIoU)
{
    /// <summary>
    /// Mask DINO's (IDEA-Research/MaskDINO <c>maskdino/config.py</c>: CLASS_WEIGHT 4.0, MASK_WEIGHT 5.0, DICE_WEIGHT 5.0,
    /// BOX_WEIGHT 5.0, GIOU_WEIGHT 2.0; the matcher uses the same weights for class, mask, Dice, box and GIoU costs).
    /// MQ-Former keeps Mask DINO's criterion.
    /// </summary>
    internal static MaskDinoLossWeights MaskDino { get; } = new(4.0, 5.0, 5.0, 5.0, 2.0, false, 4.0, 5.0, 5.0, 5.0, 2.0);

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
/// Deviation: the mask terms (matching cost and loss) use every pixel at the mask-feature resolution rather than 12544
/// sampled points (uniform for the matcher, importance-sampled for the loss), as the library's Mask2Former loss does.
/// </remarks>
internal static class MaskDinoSetLoss
{
    private const double FocalAlpha = 0.25;
    private const double FocalGamma = 2.0;

    /// <summary>
    /// The training loss of <paramref name="network"/> on <paramref name="image"/>: the ground-truth segments are taken
    /// at the mask-feature resolution, the denoising groups (when the network has a denoising budget) are drawn from
    /// <see cref="MaskDinoNetwork{T}.DenoisingRandom"/>, and the decoder runs with the encoder output and the denoising
    /// queries.
    /// </summary>
    internal static Tensor<T> Loss<T>(MaskDinoNetwork<T> network, Tensor<T> image, Tensor<T> target, int classes, int? ignoreIndex,
        MaskDinoLossWeights weights)
    {
        var (maskFeatures, levels) = network.Encode(image);
        int batch = maskFeatures.Shape[0], height = maskFeatures.Shape[2], width = maskFeatures.Shape[3];
        var segments = Mask2FormerNetwork<T>.SemanticSegments(target, classes, batch, height, width, ignoreIndex);
        var boxes = segments.Select(s => MaskBoxes(s.Masks, height, width)).ToArray();
        var c = network.Configuration;
        var random = network.DenoisingRandom;
        var denoising = c.DenoisingQueries > 0
            ? MaskDinoDenoising.Create(segments.Select(s => s.Classes).ToArray(), boxes, c.Classes, c.DenoisingQueries,
                MaskDinoDenoising.DefaultNoiseScale, random.NextDouble, random.Next)
            : null;
        return Loss(network.Decode(maskFeatures, levels, encoderOutput: true, denoising), segments, boxes, weights, denoising);
    }

    /// <summary>The summed loss over <paramref name="predictions"/> against a semantic <paramref name="target"/>; the
    /// predictions' denoising parts are supervised against <paramref name="denoising"/>'s groups.</summary>
    internal static Tensor<T> Loss<T>(IReadOnlyList<MaskDinoPrediction<T>> predictions, Tensor<T> target, int classes, int? ignoreIndex,
        MaskDinoLossWeights weights, MaskDinoDenoising? denoising = null)
    {
        if (predictions is null || predictions.Count == 0) throw new ArgumentException("The decoder produced no prediction.", nameof(predictions));
        var final = predictions[predictions.Count - 1];
        int batch = final.MaskLogits.Shape[0];
        var segments = Mask2FormerNetwork<T>.SemanticSegments(target, classes, batch, final.Height, final.Width, ignoreIndex);
        var boxes = segments.Select(s => MaskBoxes(s.Masks, final.Height, final.Width)).ToArray();
        return Loss(predictions, segments, boxes, weights, denoising);
    }

    private static Tensor<T> Loss<T>(IReadOnlyList<MaskDinoPrediction<T>> predictions, MaskSetPredictionLoss.Segments<T>[] segments,
        double[][] boxes, MaskDinoLossWeights weights, MaskDinoDenoising? denoising)
    {
        if (predictions.Count == 0) throw new ArgumentException("The decoder produced no prediction.", nameof(predictions));
        var engine = AiDotNetEngine.Current;
        double count = Math.Max(1, segments.Sum(s => s.Classes.Length));
        Tensor<T>? total = null;
        foreach (var prediction in predictions)
        {
            total = Add(engine, total, PredictionLoss(engine, prediction, segments, boxes, count, weights, null));
            if (prediction.Denoising is { } known && denoising is not null)
                total = Add(engine, total, PredictionLoss(engine, known, segments, boxes, count * denoising.Groups, weights, denoising.Pairs));
        }

        return total ?? throw new InvalidOperationException("The decoder produced no prediction.");
    }

    private static Tensor<T> PredictionLoss<T>(IEngine engine, MaskDinoPrediction<T> prediction, MaskSetPredictionLoss.Segments<T>[] segments,
        double[][] targetBoxes, double count, MaskDinoLossWeights w, Func<int, (int[] Segment, int[] Prediction)>? fixedPairs)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int b = prediction.ClassLogits.Shape[0], n = prediction.ClassLogits.Shape[1], k = prediction.ClassLogits.Shape[2];
        int hw = prediction.MaskLogits.Shape[2];
        Tensor<T>? classLoss = null, maskLoss = null, diceLoss = null, l1Loss = null, giouLoss = null;
        for (int i = 0; i < b; i++)
        {
            var cls = engine.Reshape(engine.TensorSlice(prediction.ClassLogits, new[] { i, 0, 0 }, new[] { 1, n, k }), new[] { n, k });
            var masks = engine.Reshape(engine.TensorSlice(prediction.MaskLogits, new[] { i, 0, 0 }, new[] { 1, n, hw }), new[] { n, hw });
            var box = engine.Reshape(engine.TensorSlice(prediction.Boxes, new[] { i, 0, 0 }, new[] { 1, n, 4 }), new[] { n, 4 });
            int m = segments[i].Classes.Length;
            int[] segment = Array.Empty<int>(), matched = Array.Empty<int>();
            if (fixedPairs is not null)
            {
                (segment, matched) = fixedPairs(i);
            }
            else if (m > 0)
            {
                Tensor<T> cost;
                using (new NoGradScope<T>())
                {
                    cost = MatchingCost(engine, cls, masks, box, segments[i], targetBoxes[i], w);
                }

                (segment, matched) = MaskSetPredictionLoss.Match(cost);
            }

            // Sigmoid focal class loss over every query and class; matched queries target their segment's class.
            var oneHot = new double[n * k];
            for (int p = 0; p < segment.Length; p++) oneHot[matched[p] * k + segments[i].Classes[segment[p]]] = 1;
            classLoss = Add(engine, classLoss, engine.ReduceSum(SigmoidFocal(engine, cls, new Tensor<double>(oneHot, new[] { n, k }).Cast<T>()), null));
            if (segment.Length == 0) continue;

            int pairs = segment.Length;
            var querySelect = engine.TensorOneHot<T>(new Tensor<int>(matched, new[] { pairs }), n);
            var segmentSelect = engine.TensorOneHot<T>(new Tensor<int>(segment, new[] { pairs }), m);
            var x = engine.TensorMatMul(querySelect, masks);                                              // [P, HW]
            var y = engine.TensorMatMul(segmentSelect, segments[i].Masks);                                // [P, HW]
            var perPixel = w.FocalMaskLoss
                ? SigmoidFocal(engine, x, y)
                : engine.TensorSubtract(engine.Softplus(x), engine.TensorMultiply(x, y));
            maskLoss = Add(engine, maskLoss, engine.TensorMultiplyScalar(engine.ReduceSum(perPixel, null), ops.FromDouble(1.0 / hw)));
            var sigmoid = engine.TensorSigmoid(x);
            var dice = engine.ScalarMinusTensor(ops.One, engine.TensorDivide(
                engine.TensorAddScalar(engine.TensorMultiplyScalar(engine.ReduceSum(engine.TensorMultiply(sigmoid, y), new[] { 1 }, false), ops.FromDouble(2.0)), ops.One),
                engine.TensorAddScalar(engine.TensorAdd(engine.ReduceSum(sigmoid, new[] { 1 }, false), engine.ReduceSum(y, new[] { 1 }, false)), ops.One)));
            diceLoss = Add(engine, diceLoss, engine.ReduceSum(dice, null));

            var predictedBoxes = engine.TensorMatMul(querySelect, box);                                   // [P, 4]
            var truth = new double[pairs * 4];
            for (int p = 0; p < pairs; p++) Array.Copy(targetBoxes[i], segment[p] * 4, truth, p * 4, 4);
            var truthBoxes = new Tensor<double>(truth, new[] { pairs, 4 }).Cast<T>();
            l1Loss = Add(engine, l1Loss, engine.ReduceSum(engine.TensorAbs(engine.TensorSubtract(predictedBoxes, truthBoxes)), null));
            giouLoss = Add(engine, giouLoss, engine.ReduceSum(engine.TensorGIoULoss(Corners(engine, predictedBoxes), Corners(engine, truthBoxes)), null));
        }

        var total = engine.TensorMultiplyScalar(classLoss ?? throw new ArgumentException("The prediction has no image.", nameof(prediction)),
            ops.FromDouble(w.ClassWeight / count));
        if (maskLoss is not null && diceLoss is not null && l1Loss is not null && giouLoss is not null)
        {
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(maskLoss, ops.FromDouble(w.MaskWeight / count)));
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(diceLoss, ops.FromDouble(w.DiceWeight / count)));
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(l1Loss, ops.FromDouble(w.BoxWeight / count)));
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(giouLoss, ops.FromDouble(w.GIoUWeight / count)));
        }

        return total;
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
    private static Tensor<T> MatchingCost<T>(IEngine engine, Tensor<T> classLogits, Tensor<T> maskLogits, Tensor<T> boxes,
        MaskSetPredictionLoss.Segments<T> segments, double[] targetBoxes, MaskDinoLossWeights w)
    {
        int n = classLogits.Shape[0], k = classLogits.Shape[1], m = segments.Classes.Length, hw = maskLogits.Shape[1];
        var logits = classLogits.Cast<double>().ToArray();
        var box = boxes.Cast<double>().ToArray();
        var cost = new double[m * n];
        for (int s = 0; s < m; s++)
        {
            int c = segments.Classes[s];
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

        if (w.CostMask != 0 || w.CostDice != 0)
        {
            var x = maskLogits.Cast<double>();
            var y = segments.Masks.Cast<double>();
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
