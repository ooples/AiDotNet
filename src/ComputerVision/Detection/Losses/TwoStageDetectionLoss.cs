using AiDotNet.Augmentation.Image;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.ComputerVision.Detection.Losses;

/// <summary>Region proposal and region-of-interest losses for Faster R-CNN and Cascade R-CNN.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Region proposal network (Ren et al. 2015, Eq. 1): anchors are labeled by IoU with the objects (positive above the
/// positive threshold or as an object's best anchor, negative below the negative threshold, otherwise ignored),
/// a balanced sample is drawn, the two-way object/background cross-entropy is averaged over the sample, and the
/// smooth-L1 regression of positive anchors is weighted by lambda and divided by the number of anchor locations.
/// </para>
/// <para>
/// Region-of-interest head (Girshick 2015, Eq. 1-3): proposals with IoU of at least the stage threshold take their
/// object's class, proposals with IoU in [low, threshold) are background (class 0), a sample with a bounded
/// foreground fraction is drawn, cross-entropy is averaged over it, and foreground boxes regress the deltas of
/// their own class with smooth-L1, also averaged over the sample. Cascade R-CNN applies this per stage with rising
/// thresholds to the boxes that stage actually receives (Cai and Vasconcelos 2018, Eq. 8).
/// </para>
/// <para>
/// Box deltas use the R-CNN parameterization the detectors here decode: t_x = (g_x - p_x) / p_w,
/// t_y = (g_y - p_y) / p_h, t_w = log(g_w / p_w), t_h = log(g_h / p_h), with center coordinates. Assignment and
/// sampling use detached host values; the losses are built from engine operations on the live heads.
/// </para>
/// <para><b>For Beginners:</b> the first loss teaches the detector where objects might be; the second teaches it what
/// each proposed region contains and how to tighten its box.</para>
/// </remarks>
public sealed class TwoStageDetectionLoss<T>
{
    private static readonly INumericOperations<T> NumOps = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
    private readonly TwoStageDetectionLossOptions _options;
    private readonly int _foregroundClasses;

    /// <summary>Creates the objective for a detector with the given foreground classes and detection stages.</summary>
    /// <param name="foregroundClasses">Object classes; the heads add a background class at index 0.</param>
    /// <param name="stages">Detection stages (1 for Faster R-CNN).</param>
    /// <param name="options">Sampling thresholds and weights; copied on construction.</param>
    public TwoStageDetectionLoss(int foregroundClasses, int stages, TwoStageDetectionLossOptions options)
    {
        if (foregroundClasses < 1) throw new ArgumentOutOfRangeException(nameof(foregroundClasses));
        if (stages < 1) throw new ArgumentOutOfRangeException(nameof(stages));
        if (options is null) throw new ArgumentNullException(nameof(options));
        _options = options.Snapshot(stages);
        _foregroundClasses = foregroundClasses;
    }

    /// <summary>The copied sampling thresholds and weights.</summary>
    internal TwoStageDetectionLossOptions Options => _options;

    /// <summary>Builds the region proposal loss for one image.</summary>
    /// <param name="objectness">Raw two-way logits [anchors, 2] (softmax cross-entropy; index 1 is "object"), or one
    /// logit per anchor [anchors, 1] (detectron2's sigmoid binary cross-entropy, with detectron2's normalisation: both
    /// terms summed over the sampled anchors and divided by <see cref="TwoStageDetectionLossOptions.RpnBatchSizePerImage"/>,
    /// plain L1 on the box deltas, weight 1.0 unless <see cref="TwoStageDetectionLossOptions.RpnRegressionWeight"/> is
    /// set).</param>
    /// <param name="deltas">Raw box deltas [anchors, 4].</param>
    /// <param name="anchors">Anchors in input pixels (corner format), aligned with the logits.</param>
    /// <param name="gold">Object boxes in input pixels, as (x1, y1, x2, y2).</param>
    /// <param name="anchorsPerLocation">Anchor shapes per feature position, for the paper's N_reg.</param>
    /// <param name="random">The source of the sampling draws.</param>
    public Tensor<T> ComputeProposalLoss(Tensor<T> objectness, Tensor<T> deltas, IReadOnlyList<BoundingBox<T>> anchors,
        IReadOnlyList<double[]> gold, int anchorsPerLocation, Random random)
    {
        if (objectness is null) throw new ArgumentNullException(nameof(objectness));
        if (deltas is null) throw new ArgumentNullException(nameof(deltas));
        if (anchors is null) throw new ArgumentNullException(nameof(anchors));
        if (gold is null) throw new ArgumentNullException(nameof(gold));
        if (random is null) throw new ArgumentNullException(nameof(random));
        int count = anchors.Count;
        if (objectness.Rank != 2 || objectness.Shape[0] != count || objectness.Shape[1] is not (1 or 2))
            throw new ArgumentException("Objectness must be [anchors, 2] or [anchors, 1].", nameof(objectness));
        if (deltas.Rank != 2 || deltas.Shape[0] != count || deltas.Shape[1] != 4)
            throw new ArgumentException("Deltas must be [anchors, 4].", nameof(deltas));
        if (anchorsPerLocation < 1) throw new ArgumentOutOfRangeException(nameof(anchorsPerLocation));

        var anchorBoxes = new double[count][];
        if (count > 0)
        {
            var anchorRaw = new T[count * 4];
            for (int a = 0; a < count; a++)
            {
                var anchor = anchors[a];
                int o = a * 4;
                anchorRaw[o] = anchor.X1;
                anchorRaw[o + 1] = anchor.Y1;
                anchorRaw[o + 2] = anchor.X2;
                anchorRaw[o + 3] = anchor.Y2;
            }
            var anchorDoubles = CvTensorOps<T>.ToDoubles(new Tensor<T>(new[] { count, 4 }, new Vector<T>(anchorRaw)));
            for (int a = 0; a < count; a++)
            {
                int o = a * 4;
                anchorBoxes[a] = new[] { anchorDoubles[o], anchorDoubles[o + 1], anchorDoubles[o + 2], anchorDoubles[o + 3] };
            }
        }
        var labels = new int[count]; // -1 ignored, 0 background, 1 object
        var match = new int[count];
        for (int a = 0; a < count; a++) labels[a] = -1;
        if (gold.Count == 0)
        {
            for (int a = 0; a < count; a++) labels[a] = 0;
        }
        else
        {
            var bestForGold = new double[gold.Count];
            for (int a = 0; a < count; a++)
            {
                double best = -1;
                for (int g = 0; g < gold.Count; g++)
                {
                    double iou = IoU(anchorBoxes[a], gold[g]);
                    if (iou > best) { best = iou; match[a] = g; }
                    bestForGold[g] = Math.Max(bestForGold[g], iou);
                }
                if (best < _options.RpnNegativeIoU) labels[a] = 0;
                if (best > _options.RpnPositiveIoU) labels[a] = 1;
            }
            // Ren et al.: the anchor(s) with the highest IoU for each object are positive even below the threshold.
            for (int a = 0; a < count; a++)
                for (int g = 0; g < gold.Count; g++)
                    if (bestForGold[g] > 0 && IoU(anchorBoxes[a], gold[g]) == bestForGold[g])
                    {
                        labels[a] = 1;
                        match[a] = g;
                    }
        }

        var positives = Sample(Enumerable.Range(0, count).Where(a => labels[a] == 1).ToList(),
            (int)(_options.RpnBatchSizePerImage * _options.RpnPositiveFraction), random);
        var negatives = Sample(Enumerable.Range(0, count).Where(a => labels[a] == 0).ToList(),
            _options.RpnBatchSizePerImage - positives.Count, random);
        var engine = AiDotNetEngine.Current;
        int sampled = positives.Count + negatives.Count;
        if (sampled == 0)
            return engine.TensorAdd(ZeroConnected(objectness), ZeroConnected(deltas));

        var rows = positives.Concat(negatives).ToArray();
        var classes = positives.Select(_ => 1).Concat(negatives.Select(_ => 0)).ToArray();
        // One logit x: binary cross-entropy with logits is the two-way cross-entropy of the logits (0, x), since
        // log softmax(0, x) = (log sigmoid(-x), log sigmoid(x)).
        var twoWay = objectness.Shape[1] == 2 ? objectness
            : engine.TensorConcatenate(new[] { engine.TensorMultiplyScalar(objectness, NumOps.Zero), objectness }, 1);
        // detectron2's StandardRPNHead (the one-logit mode) sums both terms over the sampled anchors and divides by
        // batch_size_per_image * num_images (one image here), with smooth_l1_beta 0 (plain L1) and loss weights 1.0;
        // Ren et al.'s two-way head divides the classification by the sample and the regression by N_reg (locations).
        bool detectron2 = objectness.Shape[1] == 1;
        var classification = engine.TensorMultiplyScalar(CrossEntropySum(twoWay, rows, classes, 2),
            NumOps.FromDouble(1.0 / (detectron2 ? _options.RpnBatchSizePerImage : sampled)));
        if (positives.Count == 0)
            return engine.TensorAdd(classification, ZeroConnected(deltas));

        var targets = new double[positives.Count * 4];
        for (int i = 0; i < positives.Count; i++)
            WriteDeltas(targets, i * 4, anchorBoxes[positives[i]], gold[match[positives[i]]]);
        var predicted = CvTensorOps<T>.Select(deltas, positives.ToArray(), 0);
        var target = CvTensorOps<T>.FromDoubles(targets, new[] { positives.Count, 4 });
        if (detectron2)
            return engine.TensorAdd(classification, engine.TensorMultiplyScalar(
                engine.ReduceSum(engine.TensorAbs(engine.TensorSubtract(predicted, target)), null),
                NumOps.FromDouble((_options.ConfiguredRpnRegressionWeight ?? 1.0) / _options.RpnBatchSizePerImage)));

        double locations = Math.Max(1.0, count / (double)anchorsPerLocation);
        var regression = engine.TensorMultiplyScalar(SmoothL1Sum(predicted, target),
            NumOps.FromDouble(_options.RpnRegressionWeight / locations));
        return engine.TensorAdd(classification, regression);
    }

    /// <summary>Builds one detection stage's region-of-interest loss for one image.</summary>
    /// <param name="classLogits">Raw logits [proposals, foreground classes + 1]; index 0 is background.</param>
    /// <param name="boxDeltas">Class-specific deltas [proposals, (classes + 1) * 4], or class-agnostic [proposals, 4].</param>
    /// <param name="proposals">The boxes this stage received [proposals, 4] in input pixels (corner format).</param>
    /// <param name="gold">Object boxes in input pixels, as (x1, y1, x2, y2).</param>
    /// <param name="goldClasses">Each object's foreground class, aligned with <paramref name="gold"/>.</param>
    /// <param name="stage">Zero-based stage index selecting the IoU threshold and weight.</param>
    /// <param name="random">The source of the sampling draws.</param>
    public Tensor<T> ComputeStageLoss(Tensor<T> classLogits, Tensor<T> boxDeltas, Tensor<T> proposals,
        IReadOnlyList<double[]> gold, IReadOnlyList<int> goldClasses, int stage, Random random)
        => ComputeStageLoss(classLogits, boxDeltas, proposals, gold, goldClasses, stage, random, out _);

    /// <summary>
    /// The same stage loss, also reporting the sampled foreground RoIs and the object each matched,
    /// so a branch trained only on positives (Mask R-CNN's mask head) uses exactly this sample.
    /// </summary>
    /// <param name="foreground">Each sampled foreground RoI as (proposal row, matched object index).</param>
    internal Tensor<T> ComputeStageLoss(Tensor<T> classLogits, Tensor<T> boxDeltas, Tensor<T> proposals,
        IReadOnlyList<double[]> gold, IReadOnlyList<int> goldClasses, int stage, Random random,
        out IReadOnlyList<(int Row, int Gold)> foreground)
    {
        foreground = Array.Empty<(int Row, int Gold)>();
        if (classLogits is null) throw new ArgumentNullException(nameof(classLogits));
        if (boxDeltas is null) throw new ArgumentNullException(nameof(boxDeltas));
        if (proposals is null) throw new ArgumentNullException(nameof(proposals));
        if (gold is null) throw new ArgumentNullException(nameof(gold));
        if (goldClasses is null || goldClasses.Count != gold.Count)
            throw new ArgumentException("Each object needs a class.", nameof(goldClasses));
        if (random is null) throw new ArgumentNullException(nameof(random));
        if (stage < 0 || stage >= _options.StageForegroundIoU.Length)
            throw new ArgumentOutOfRangeException(nameof(stage));
        int width = _foregroundClasses + 1;
        int count = proposals.Rank == 2 ? proposals.Shape[0] : -1;
        if (count < 0 || proposals.Shape[1] != 4)
            throw new ArgumentException("Proposals must be [proposals, 4].", nameof(proposals));
        if (classLogits.Rank != 2 || classLogits.Shape[0] != count || classLogits.Shape[1] != width)
            throw new ArgumentException($"Class logits must be [proposals, {width}].", nameof(classLogits));
        // Class-specific deltas [proposals, (classes + 1) * 4] (Faster/Mask R-CNN), or class-agnostic [proposals, 4]
        // (Cascade R-CNN's stages), where every foreground RoI regresses through the same four outputs.
        if (boxDeltas.Rank != 2 || boxDeltas.Shape[0] != count || (boxDeltas.Shape[1] != width * 4 && boxDeltas.Shape[1] != 4))
            throw new ArgumentException($"Box deltas must be [proposals, {width * 4}] or class-agnostic [proposals, 4].", nameof(boxDeltas));
        bool classAgnostic = boxDeltas.Shape[1] == 4 && width != 1;
        int deltaWidth = boxDeltas.Shape[1];
        foreach (int goldClass in goldClasses)
            if (goldClass < 0 || goldClass >= _foregroundClasses)
                throw new ArgumentException("Every object class must be a foreground class of the detector.", nameof(goldClasses));

        var engine = AiDotNetEngine.Current;
        var proposalValues = CvTensorOps<T>.ToDoubles(proposals);
        var boxes = new double[count][];
        var bestIoU = new double[count];
        var match = new int[count];
        for (int r = 0; r < count; r++)
        {
            boxes[r] = new[]
            {
                proposalValues[r * 4], proposalValues[r * 4 + 1],
                proposalValues[r * 4 + 2], proposalValues[r * 4 + 3]
            };
            for (int g = 0; g < gold.Count; g++)
            {
                double iou = IoU(boxes[r], gold[g]);
                if (iou > bestIoU[r]) { bestIoU[r] = iou; match[r] = g; }
            }
        }

        // With no objects every RoI is background (detectron2's matcher labels every proposal 0): the background IoU
        // floor applies only when there is an object to overlap, or it would exclude every RoI and train nothing.
        double threshold = _options.StageForegroundIoU[stage];
        var foregroundRows = Sample(Enumerable.Range(0, count).Where(r => gold.Count > 0 && bestIoU[r] >= threshold).ToList(),
            (int)(_options.RoiBatchSizePerImage * _options.RoiForegroundFraction), random);
        foreground = foregroundRows.Select(r => (r, match[r])).ToArray();
        var background = Sample(Enumerable.Range(0, count)
                .Where(r => gold.Count == 0 || (bestIoU[r] < threshold && bestIoU[r] >= _options.RoiBackgroundIoULow)).ToList(),
            _options.RoiBatchSizePerImage - foregroundRows.Count, random);
        int sampled = foregroundRows.Count + background.Count;
        if (sampled == 0)
            return engine.TensorAdd(ZeroConnected(classLogits), ZeroConnected(boxDeltas));

        var rows = foregroundRows.Concat(background).ToArray();
        var classes = foregroundRows.Select(r => goldClasses[match[r]] + 1).Concat(background.Select(_ => 0)).ToArray();
        var classification = engine.TensorMultiplyScalar(CrossEntropySum(classLogits, rows, classes, width),
            NumOps.FromDouble(1.0 / sampled));
        Tensor<T> loss = classification;
        if (foregroundRows.Count > 0)
        {
            var deltaIndices = new int[foregroundRows.Count * 4];
            var targets = new double[foregroundRows.Count * 4];
            var regressionWeights = _options.BoxRegressionWeights(stage);
            for (int i = 0; i < foregroundRows.Count; i++)
            {
                int r = foregroundRows[i];
                int column = classAgnostic ? 0 : (goldClasses[match[r]] + 1) * 4;
                for (int k = 0; k < 4; k++) deltaIndices[i * 4 + k] = r * deltaWidth + column + k;
                var delta = EncodeDeltas(boxes[r], gold[match[r]]);
                for (int k = 0; k < 4; k++) targets[i * 4 + k] = delta[k] * regressionWeights[k];
            }
            var flat = engine.Reshape(boxDeltas, new[] { boxDeltas.Length });
            var predicted = engine.Reshape(CvTensorOps<T>.Select(flat, deltaIndices, 0), new[] { foregroundRows.Count, 4 });
            var regression = engine.TensorMultiplyScalar(
                SmoothL1Sum(predicted, CvTensorOps<T>.FromDoubles(targets, new[] { foregroundRows.Count, 4 })),
                NumOps.FromDouble(_options.RoiRegressionWeight / sampled));
            loss = engine.TensorAdd(loss, regression);
        }
        else
        {
            loss = engine.TensorAdd(loss, ZeroConnected(boxDeltas));
        }
        return engine.TensorMultiplyScalar(loss, NumOps.FromDouble(_options.StageLossWeights[stage]));
    }

    /// <summary>
    /// The (wx, wy, ww, wh) <paramref name="stage"/>'s regression targets are scaled by; a decoder divides that stage's
    /// predicted deltas by them.
    /// </summary>
    internal double[] StageBoxRegressionWeights(int stage) => _options.BoxRegressionWeights(stage);

    /// <summary>R-CNN box deltas of <paramref name="gold"/> relative to <paramref name="reference"/>.</summary>
    internal static double[] EncodeDeltas(double[] reference, double[] gold)
    {
        double pw = reference[2] - reference[0];
        double ph = reference[3] - reference[1];
        double gw = gold[2] - gold[0];
        double gh = gold[3] - gold[1];
        if (pw <= 0 || ph <= 0 || gw <= 0 || gh <= 0)
            throw new ArgumentException("Boxes used for regression targets must have positive width and height.");
        return new[]
        {
            (gold[0] + gw / 2 - (reference[0] + pw / 2)) / pw,
            (gold[1] + gh / 2 - (reference[1] + ph / 2)) / ph,
            Math.Log(gw / pw),
            Math.Log(gh / ph)
        };
    }

    private static void WriteDeltas(double[] destination, int offset, double[] reference, double[] gold)
    {
        var delta = EncodeDeltas(reference, gold);
        for (int k = 0; k < 4; k++) destination[offset + k] = delta[k];
    }

    /// <summary>Sum over selected rows of -log softmax(logits)[class], gathered to avoid 0 * -inf.</summary>
    private static Tensor<T> CrossEntropySum(Tensor<T> logits, int[] rows, int[] classes, int width)
    {
        var engine = AiDotNetEngine.Current;
        var logProbabilities = engine.Reshape(engine.TensorLogSoftmax(logits, 1), new[] { logits.Length });
        var entries = new int[rows.Length];
        for (int i = 0; i < rows.Length; i++) entries[i] = rows[i] * width + classes[i];
        return engine.TensorNegate(engine.ReduceSum(CvTensorOps<T>.Select(logProbabilities, entries, 0), null));
    }

    /// <summary>Sum of smooth-L1 (Girshick 2015, Eq. 3): 0.5 x^2 where |x| &lt; 1, otherwise |x| - 0.5.</summary>
    /// <remarks>
    /// Written branch-free as <c>0.5 m^2 + |x| - m</c> with <c>m = min(|x|, 1)</c>: that is <c>0.5 x^2</c> inside the
    /// quadratic region and <c>|x| - 0.5</c> outside, with derivative x inside and sign(x) outside. Nothing squares a
    /// value larger than 1, so a far-off box in half precision cannot overflow <c>x^2</c> to infinity and turn a
    /// 0-weighted branch into NaN, as masking the two branches did.
    /// </remarks>
    internal static Tensor<T> SmoothL1Sum(Tensor<T> predicted, Tensor<T> target)
    {
        var engine = AiDotNetEngine.Current;
        var magnitude = engine.TensorAbs(engine.TensorSubtract(predicted, target));
        var quadraticExtent = engine.TensorClamp(magnitude, NumOps.Zero, NumOps.One);
        var quadraticPart = engine.TensorMultiplyScalar(
            engine.TensorMultiply(quadraticExtent, quadraticExtent), NumOps.FromDouble(0.5));
        var linearPart = engine.TensorSubtract(magnitude, quadraticExtent);
        return engine.ReduceSum(engine.TensorAdd(quadraticPart, linearPart), null);
    }

    private static Tensor<T> ZeroConnected(Tensor<T> tensor)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorMultiplyScalar(engine.ReduceSum(tensor, null), NumOps.Zero);
    }

    /// <summary>
    /// Draws the RoIs a stage trains on, by the same rule <see cref="ComputeStageLoss(Tensor{T}, Tensor{T}, Tensor{T},
    /// IReadOnlyList{double[]}, IReadOnlyList{int}, int, Random)"/> applies: up to the foreground fraction of the RoI
    /// batch from proposals at or above the stage's IoU, the rest from the background band.
    /// </summary>
    /// <remarks>
    /// A detector calls this before its RoI head so the head runs on the sampled rows only, as torchvision's
    /// RoIHeads does. The stage loss then receives exactly that sample, which is within both limits, so it keeps every
    /// row and draws nothing further from <paramref name="random"/>.
    /// </remarks>
    /// <returns>The sampled proposal rows, foreground first.</returns>
    internal int[] SampleStageRois(Tensor<T> proposals, IReadOnlyList<double[]> gold, int stage, Random random)
    {
        if (proposals is null) throw new ArgumentNullException(nameof(proposals));
        if (gold is null) throw new ArgumentNullException(nameof(gold));
        if (random is null) throw new ArgumentNullException(nameof(random));
        if (stage < 0 || stage >= _options.StageForegroundIoU.Length)
            throw new ArgumentOutOfRangeException(nameof(stage));
        if (proposals.Rank != 2 || proposals.Shape[1] != 4)
            throw new ArgumentException("Proposals must be [proposals, 4].", nameof(proposals));

        int count = proposals.Shape[0];
        var values = CvTensorOps<T>.ToDoubles(proposals);
        var bestIoU = new double[count];
        for (int r = 0; r < count; r++)
        {
            var box = new[]
            {
                values[r * 4], values[r * 4 + 1],
                values[r * 4 + 2], values[r * 4 + 3]
            };
            for (int g = 0; g < gold.Count; g++) bestIoU[r] = Math.Max(bestIoU[r], IoU(box, gold[g]));
        }

        double threshold = _options.StageForegroundIoU[stage];
        var foregroundRows = Sample(Enumerable.Range(0, count).Where(r => gold.Count > 0 && bestIoU[r] >= threshold).ToList(),
            (int)(_options.RoiBatchSizePerImage * _options.RoiForegroundFraction), random);
        var background = Sample(Enumerable.Range(0, count)
                .Where(r => gold.Count == 0 || (bestIoU[r] < threshold && bestIoU[r] >= _options.RoiBackgroundIoULow)).ToList(),
            _options.RoiBatchSizePerImage - foregroundRows.Count, random);
        return foregroundRows.Concat(background).ToArray();
    }

    private static List<int> Sample(List<int> candidates, int limit, Random random)
    {
        if (limit <= 0) return new List<int>();
        if (candidates.Count <= limit) return candidates;
        // Partial Fisher-Yates: an unbiased sample without replacement.
        for (int i = 0; i < limit; i++)
        {
            int j = i + random.Next(candidates.Count - i);
            (candidates[i], candidates[j]) = (candidates[j], candidates[i]);
        }
        return candidates.GetRange(0, limit);
    }

    private static double IoU(double[] a, double[] b)
    {
        double width = Math.Max(0, Math.Min(a[2], b[2]) - Math.Max(a[0], b[0]));
        double height = Math.Max(0, Math.Min(a[3], b[3]) - Math.Max(a[1], b[1]));
        double intersection = width * height;
        double union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection;
        return union > 0 ? intersection / union : 0;
    }
}
