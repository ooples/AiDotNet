using AiDotNet.Tensors.Engines;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// ultralytics' YOLO instance-segmentation training loss (ultralytics/utils/loss.py, 8.4): <c>v8SegmentationLoss</c>
/// for YOLOv8, v9, 11 and 12, and for YOLO26 <c>E2ELoss</c> over <c>SegmentLoss26</c>.
/// </summary>
/// <remarks>
/// <para><b>Assignment</b> (<c>TaskAlignedAssigner</c>, Feng et al. 2021): an anchor is a candidate for an object when
/// its centre lies inside the object's box, a box with a side under 16 pixels being widened to 16 about its centre.
/// Candidates are ranked by <c>t = s^0.5 · u^6</c>, where <c>s</c> is the anchor's sigmoid score for the object's
/// class and <c>u</c> the CIoU (clamped at 0) of its predicted box with the object's; each object takes its top 10. An
/// anchor taken by several objects keeps the one with the largest <c>u</c>. The classification target of a positive is
/// <c>t · max u / max t</c> over its object's positives. YOLO26's <c>SegTaskAlignedAssigner</c> uses as <c>u</c> the mean
/// of the box CIoU and the IoU of the anchor's binarized, box-cropped predicted mask with the object's mask, the latter
/// for each object's 30 best candidates by box metric.</para>
/// <para><b>Loss</b>, each sum over the batch divided by the total classification-target mass (at least 1): binary
/// cross-entropy of every class logit, times 0.5; <c>1 - CIoU</c> of each positive's box weighted by its target, times
/// 7.5; the distribution focal loss of the four side distances (Li et al. 2020), or for YOLO26 (<c>reg_max</c> 1) their
/// L1 distance in image-normalized units, weighted alike, times 1.5. The mask loss, times 7.5, is for each positive the
/// per-pixel binary cross-entropy of <c>coefficients · prototypes</c> against its object's mask, cropped to the
/// object's box, averaged over the mask, divided by the box's normalized area, and averaged over the positives.
/// YOLO26 adds the <c>Proto26</c> semantic loss, times 7.5: 0.5 · BCE + 0.5 · Dice of its class logits against the
/// objects' classes. The total is the sum times the batch size.</para>
/// <para><b>YOLO26</b> trains both heads: <c>0.8 ·</c> the one-to-many loss (top 10) <c>+ 0.2 ·</c> the one-to-one loss
/// (top 7, then each object keeps its single best anchor), the latter over detached prototypes. These are
/// <c>E2ELoss</c>'s initial weights; after each epoch <c>e</c> of <c>E</c> the one-to-many weight becomes
/// <c>max(1 - e / max(E - 1, 1), 0) · 0.7 + 0.1</c> and the one-to-one weight the rest of 1
/// (<see cref="OneToManyWeightAt"/>); the caller passes the weight for its epoch.</para>
/// <para>Ties in a top-k ranking keep the lower anchor index.</para>
/// </remarks>
internal sealed class YoloSegmentationLoss<T>
{
    internal const double BoxGain = 7.5;
    internal const double ClassGain = 0.5;
    internal const double DistanceGain = 1.5;
    private const double Alpha = 0.5;
    private const double Beta = 6.0;
    private const double AssignEpsilon = 1e-9;
    private const double IouEpsilon = 1e-7;
    private const int TopK = 10;
    private const int OneToOneTopK = 7;
    private const int OneToOneTopK2 = 1;
    internal const double InitialOneToManyWeight = 0.8;
    private const double FinalOneToManyWeight = 0.1;
    private const int MinimumSide = 16;

    private readonly int _numClasses;
    private readonly int _regMax;
    private readonly bool _endToEnd;

    /// <param name="numClasses">Classes (<c>nc</c>).</param>
    /// <param name="regMax">Distribution bins per box side (16; 1 for YOLO26).</param>
    /// <param name="endToEnd">True for YOLO26: mask-aware assignment, the semantic loss and the two-head weighting.</param>
    internal YoloSegmentationLoss(int numClasses, int regMax, bool endToEnd)
    {
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        if (regMax <= 0) throw new ArgumentOutOfRangeException(nameof(regMax));
        _numClasses = numClasses;
        _regMax = regMax;
        _endToEnd = endToEnd;
    }

    /// <summary>
    /// <c>E2ELoss.decay</c>: the one-to-many weight after <paramref name="completedEpochs"/> of
    /// <paramref name="totalEpochs"/> epochs, from 0.8 down to 0.1 at the last epoch.
    /// </summary>
    internal static double OneToManyWeightAt(int completedEpochs, int totalEpochs)
    {
        if (completedEpochs < 0) throw new ArgumentOutOfRangeException(nameof(completedEpochs));
        if (totalEpochs <= 0) throw new ArgumentOutOfRangeException(nameof(totalEpochs));
        double remaining = Math.Max(1.0 - completedEpochs / (double)Math.Max(totalEpochs - 1, 1), 0.0);
        return remaining * (InitialOneToManyWeight - FinalOneToManyWeight) + FinalOneToManyWeight;
    }

    /// <summary>
    /// The differentiable total loss. <paramref name="items"/> receives the reported loss items (box, seg, cls, dfl
    /// or L1, semantic) before the batch-size factor: the one-to-one head's for YOLO26, as <c>E2ELoss</c> reports them.
    /// <paramref name="oneToManyWeight"/> weighs YOLO26's one-to-many loss (the one-to-one loss gets
    /// <c>max(1 - w, 0)</c>); other models ignore it.
    /// </summary>
    internal Tensor<T> Compute(YoloSegmentationTrainingOutputs<T> outputs, YoloSegmentationTargets targets, out double[] items,
        double oneToManyWeight = InitialOneToManyWeight)
    {
        if (outputs is null) throw new ArgumentNullException(nameof(outputs));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (oneToManyWeight < 0 || oneToManyWeight > 1 || double.IsNaN(oneToManyWeight))
            throw new ArgumentOutOfRangeException(nameof(oneToManyWeight), oneToManyWeight, "The weight must lie in [0, 1].");
        var engine = AiDotNetEngine.Current;
        if (!_endToEnd)
            return BranchLoss(outputs.OneToMany, outputs.Prototypes, null, outputs.Levels, targets, TopK, TopK, false, out items);
        if (outputs.OneToOne is null) throw new ArgumentException("YOLO26 training needs the one-to-one outputs.", nameof(outputs));
        var many = BranchLoss(outputs.OneToMany, outputs.Prototypes, outputs.Semantic, outputs.Levels, targets, TopK, TopK, true, out _);
        var one = BranchLoss(outputs.OneToOne, engine.StopGradient(outputs.Prototypes),
            outputs.Semantic is null ? null : engine.StopGradient(outputs.Semantic), outputs.Levels, targets,
            OneToOneTopK, OneToOneTopK2, true, out items);
        return engine.TensorAdd(Scale(many, oneToManyWeight), Scale(one, Math.Max(1.0 - oneToManyWeight, 0.0)));
    }

    /// <summary>
    /// <see cref="Compute"/> as a training objective. Which anchors are positives, and how many, depends on the step's
    /// predictions, so a compiled plan evaluates the loss again on every replay
    /// (<see cref="Training.CompiledStepHostObjective{T}"/>); the network and the optimizer stay compiled.
    /// </summary>
    internal Tensor<T> Objective(YoloSegmentationTrainingOutputs<T> outputs, YoloSegmentationTargets targets, double oneToManyWeight)
    {
        if (outputs is null) throw new ArgumentNullException(nameof(outputs));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        int classes = _numClasses, regMax = _regMax;
        bool endToEnd = _endToEnd, hasOneToOne = outputs.OneToOne is not null, hasSemantic = outputs.Semantic is not null;
        var levelSides = outputs.Levels.SelectMany(l => new[] { l.Height, l.Width }).ToArray();
        var predictions = new List<Tensor<T>>
        {
            outputs.OneToMany.Boxes, outputs.OneToMany.Scores, outputs.OneToMany.Coefficients, outputs.Prototypes,
        };
        if (outputs.OneToOne is { } one) predictions.AddRange(new[] { one.Boxes, one.Scores, one.Coefficients });
        if (outputs.Semantic is { } semantic) predictions.Add(semantic);
        var (objects, masks) = targets.ToTensors<T>();
        var weight = Training.CompiledStepHostObjective<T>.Pack(new[] { oneToManyWeight });
        return Training.CompiledStepHostObjective<T>.Compute("YoloSegmentationLoss", predictions.ToArray(), new[] { objects, masks, weight },
            (p, data) =>
            {
                var step = new YoloSegmentationTrainingOutputs<T>(
                    new YoloSegmentationRawOutputs<T>(p[0], p[1], p[2]),
                    hasOneToOne ? new YoloSegmentationRawOutputs<T>(p[4], p[5], p[6]) : null,
                    p[3], hasSemantic ? p[p.Length - 1] : null,
                    Enumerable.Range(0, levelSides.Length / 2).Select(l => (levelSides[2 * l], levelSides[2 * l + 1])).ToArray());
                return new YoloSegmentationLoss<T>(classes, regMax, endToEnd).Compute(step,
                    YoloSegmentationTargets.FromTensors(data[0], data[1]), out _, Training.CompiledStepHostObjective<T>.Unpack(data[2])[0]);
            });
    }

    private static Tensor<T> Scale(Tensor<T> x, double factor)
        => AiDotNetEngine.Current.TensorMultiplyScalar(x, MathHelper.GetNumericOperations<T>().FromDouble(factor));

    private static Tensor<T> Constant(double[] values, params int[] shape) => new Tensor<double>(values, shape).Cast<T>();

    private static double[] Values(Tensor<T> x) => x.Contiguous().Cast<double>().ToArray();

    private Tensor<T> BranchLoss(YoloSegmentationRawOutputs<T> raw, Tensor<T> prototypes, Tensor<T>? semantic,
        (int Height, int Width)[] levels, YoloSegmentationTargets targets, int topK, int topK2, bool maskAware, out double[] items)
    {
        var engine = AiDotNetEngine.Current;
        int batch = raw.Scores.Shape[0], nc = _numClasses, bins = _regMax, nm = raw.Coefficients.Shape[1];
        if (targets.ImageCount != batch) throw new ArgumentException("The targets must hold one entry per image.", nameof(targets));
        int anchors = raw.Scores.Shape[2];
        int imageHeight = levels[0].Height * YoloSegmentHead<T>.Strides[0], imageWidth = levels[0].Width * YoloSegmentHead<T>.Strides[0];
        var (ax, ay, stride) = Anchors(levels, anchors);

        // Detached predictions for the assignment.
        var scoreLogits = Values(raw.Scores);
        var distances = HostDistances(Values(raw.Boxes), batch, anchors);
        var predicted = new double[batch * anchors * 4]; // grid units, xyxy
        for (int b = 0; b < batch; b++)
            for (int a = 0; a < anchors; a++)
            {
                int d = (b * 4) * anchors + a, o = (b * anchors + a) * 4;
                predicted[o] = ax[a] - distances[d];
                predicted[o + 1] = ay[a] - distances[d + anchors];
                predicted[o + 2] = ax[a] + distances[d + 2 * anchors];
                predicted[o + 3] = ay[a] + distances[d + 3 * anchors];
            }
        double[]? coefficients = maskAware ? Values(raw.Coefficients) : null;
        double[]? protoValues = maskAware ? Values(prototypes) : null;
        int mh = prototypes.Shape[2], mw = prototypes.Shape[3];
        if (targets.MaskHeight != mh || targets.MaskWidth != mw)
            throw new ArgumentException($"The training masks must be {mh}x{mw}, the prototypes' size; got {targets.MaskHeight}x{targets.MaskWidth}.", nameof(targets));

        var targetScores = new double[batch * nc * anchors];
        var foreground = new List<(int Batch, int Anchor, int Object)>();
        var foregroundWeight = new List<double>();
        for (int b = 0; b < batch; b++)
            Assign(b, targets, scoreLogits, predicted, ax, ay, stride, anchors, topK, topK2, maskAware, coefficients, protoValues, nm, mh, mw,
                imageHeight, targetScores, foreground, foregroundWeight);
        double scoreMass = Math.Max(targetScores.Sum(), 1.0);

        // Classification: BCE-with-logits of every logit, sum / mass.
        var scoreTarget = Constant(targetScores, batch, nc, anchors);
        var bce = engine.TensorSubtract(engine.Softplus(raw.Scores), engine.TensorMultiply(raw.Scores, scoreTarget));
        var classLoss = Scale(engine.ReduceSum(bce, null), ClassGain / scoreMass);

        int positives = foreground.Count;
        var lossItems = new double[5];
        lossItems[2] = Values(classLoss)[0];
        Tensor<T> total = classLoss;
        if (positives > 0)
        {
            var rowIndex = foreground.Select(f => (double)(f.Batch * anchors + f.Anchor)).ToArray();
            var rows = Constant(rowIndex, positives);
            var boxRows = engine.TensorEmbeddingLookupFromFloatIndices(
                engine.Reshape(engine.TensorPermute(raw.Boxes, new[] { 0, 2, 1 }), new[] { batch * anchors, 4 * bins }), rows);

            var (boxLoss, distanceLoss) = BoxLosses(boxRows, foreground, foregroundWeight, targets, ax, ay, stride, predicted,
                anchors, scoreMass, imageHeight, imageWidth);
            lossItems[0] = Values(boxLoss)[0];
            lossItems[3] = Values(distanceLoss)[0];
            total = engine.TensorAdd(total, engine.TensorAdd(boxLoss, distanceLoss));

            var coefficientRows = engine.TensorEmbeddingLookupFromFloatIndices(
                engine.Reshape(engine.TensorPermute(raw.Coefficients, new[] { 0, 2, 1 }), new[] { batch * anchors, nm }), rows);
            var maskLoss = MaskLoss(coefficientRows, prototypes, foreground, targets, imageHeight, imageWidth);
            lossItems[1] = Values(maskLoss)[0];
            total = engine.TensorAdd(total, maskLoss);

            if (semantic is not null)
            {
                var semanticLoss = SemanticLoss(semantic, targets);
                lossItems[4] = Values(semanticLoss)[0];
                total = engine.TensorAdd(total, semanticLoss);
            }
        }
        else
        {
            // ultralytics keeps the unused outputs in the graph with zero weight.
            total = engine.TensorAdd(total, Scale(engine.ReduceSum(raw.Boxes, null), 0));
            total = engine.TensorAdd(total, Scale(engine.ReduceSum(raw.Coefficients, null), 0));
            total = engine.TensorAdd(total, Scale(engine.ReduceSum(prototypes, null), 0));
            if (semantic is not null) total = engine.TensorAdd(total, Scale(engine.ReduceSum(semantic, null), 0));
        }
        items = lossItems;
        return Scale(total, batch);
    }

    // Cell centres in grid units and their strides, level by level (make_anchors, offset 0.5).
    private static (double[] X, double[] Y, double[] Stride) Anchors((int Height, int Width)[] levels, int anchors)
    {
        var x = new double[anchors];
        var y = new double[anchors];
        var stride = new double[anchors];
        int a = 0;
        for (int level = 0; level < levels.Length; level++)
            for (int r = 0; r < levels[level].Height; r++)
                for (int c = 0; c < levels[level].Width; c++, a++)
                {
                    x[a] = c + 0.5;
                    y[a] = r + 0.5;
                    stride[a] = YoloSegmentHead<T>.Strides[level];
                }
        if (a != anchors) throw new InvalidOperationException($"The levels hold {a} cells but the head returned {anchors} anchors.");
        return (x, y, stride);
    }

    // The four side distances [B, 4, A] in grid units: the DFL expectation, or the raw value when reg_max is 1.
    private double[] HostDistances(double[] boxes, int batch, int anchors)
    {
        if (_regMax == 1) return boxes;
        int bins = _regMax;
        var distances = new double[batch * 4 * anchors];
        var logits = new double[bins];
        for (int b = 0; b < batch; b++)
            for (int side = 0; side < 4; side++)
                for (int a = 0; a < anchors; a++)
                {
                    double max = double.NegativeInfinity;
                    for (int k = 0; k < bins; k++)
                    {
                        logits[k] = boxes[((b * 4 + side) * bins + k) * anchors + a];
                        max = Math.Max(max, logits[k]);
                    }
                    double sum = 0, expectation = 0;
                    for (int k = 0; k < bins; k++)
                    {
                        double e = Math.Exp(logits[k] - max);
                        sum += e;
                        expectation += k * e;
                    }
                    distances[(b * 4 + side) * anchors + a] = expectation / sum;
                }
        return distances;
    }

    private static double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

    /// <summary>ultralytics' <c>bbox_iou(..., xywh=False, CIoU=True)</c> on corner boxes (eps 1e-7).</summary>
    internal static double CompleteIou(double b1x1, double b1y1, double b1x2, double b1y2, double b2x1, double b2y1, double b2x2, double b2y2)
    {
        double w1 = b1x2 - b1x1, h1 = b1y2 - b1y1 + IouEpsilon;
        double w2 = b2x2 - b2x1, h2 = b2y2 - b2y1 + IouEpsilon;
        double inter = Math.Max(Math.Min(b1x2, b2x2) - Math.Max(b1x1, b2x1), 0) * Math.Max(Math.Min(b1y2, b2y2) - Math.Max(b1y1, b2y1), 0);
        double union = w1 * h1 + w2 * h2 - inter + IouEpsilon;
        double iou = inter / union;
        double cw = Math.Max(b1x2, b2x2) - Math.Min(b1x1, b2x1);
        double ch = Math.Max(b1y2, b2y2) - Math.Min(b1y1, b2y1);
        double c2 = cw * cw + ch * ch + IouEpsilon;
        double dx = b2x1 + b2x2 - b1x1 - b1x2, dy = b2y1 + b2y2 - b1y1 - b1y2;
        double rho2 = (dx * dx + dy * dy) / 4;
        double angle = Math.Atan(w2 / h2) - Math.Atan(w1 / h1);
        double v = 4 / (Math.PI * Math.PI) * angle * angle;
        double alpha = v / (v - iou + (1 + IouEpsilon));
        return iou - (rho2 / c2 + v * alpha);
    }

    // TaskAlignedAssigner (or SegTaskAlignedAssigner) for one image; appends its positives.
    private void Assign(int b, YoloSegmentationTargets targets, double[] scoreLogits, double[] predicted,
        double[] ax, double[] ay, double[] stride, int anchors, int topK, int topK2, bool maskAware,
        double[]? coefficients, double[]? protoValues, int nm, int mh, int mw, int imageHeight,
        double[] targetScores, List<(int Batch, int Anchor, int Object)> foreground, List<double> foregroundWeight)
    {
        int nc = _numClasses;
        var labels = targets.Classes[b];
        var gt = targets.Boxes[b];
        int objects = labels.Length;
        if (objects == 0) return;

        var candidate = new bool[objects, anchors];
        var overlaps = new double[objects, anchors];
        var align = new double[objects, anchors];
        var boxIou = new double[objects, anchors];
        var score = new double[objects, anchors];
        for (int g = 0; g < objects; g++)
        {
            double x1 = gt[4 * g], y1 = gt[4 * g + 1], x2 = gt[4 * g + 2], y2 = gt[4 * g + 3];
            // select_candidates_in_gts: xyxy -> xywh, sides below stride_val raised to it, back to xyxy.
            double cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, w = x2 - x1, h = y2 - y1;
            if (w < MinimumSide) w = MinimumSide;
            if (h < MinimumSide) h = MinimumSide;
            double ex1 = cx - w / 2, ey1 = cy - h / 2, ex2 = cx + w / 2, ey2 = cy + h / 2;
            for (int a = 0; a < anchors; a++)
            {
                double px = ax[a] * stride[a], py = ay[a] * stride[a];
                if (!(px - ex1 > AssignEpsilon && py - ey1 > AssignEpsilon && ex2 - px > AssignEpsilon && ey2 - py > AssignEpsilon)) continue;
                candidate[g, a] = true;
                int o = (b * anchors + a) * 4;
                double s = stride[a];
                boxIou[g, a] = Math.Max(CompleteIou(x1, y1, x2, y2,
                    predicted[o] * s, predicted[o + 1] * s, predicted[o + 2] * s, predicted[o + 3] * s), 0);
                score[g, a] = Sigmoid(scoreLogits[(b * nc + labels[g]) * anchors + a]);
            }
        }

        for (int g = 0; g < objects; g++)
            for (int a = 0; a < anchors; a++)
                overlaps[g, a] = boxIou[g, a];
        if (maskAware && coefficients is not null && protoValues is not null)
            AddMaskIou(b, targets, candidate, boxIou, score, overlaps, coefficients, protoValues, predicted, stride, anchors, topK, nm, mh, mw, imageHeight);
        for (int g = 0; g < objects; g++)
            for (int a = 0; a < anchors; a++)
                if (candidate[g, a]) align[g, a] = Math.Pow(score[g, a], Alpha) * Math.Pow(overlaps[g, a], Beta);

        // select_topk_candidates, then the candidate mask.
        var positive = new bool[objects, anchors];
        for (int g = 0; g < objects; g++)
            foreach (int a in TopIndices(align, g, anchors, topK))
                positive[g, a] = candidate[g, a];

        // select_highest_overlaps: an anchor taken by several objects keeps the one with the largest overlap.
        for (int a = 0; a < anchors; a++)
        {
            int count = 0;
            for (int g = 0; g < objects; g++) if (positive[g, a]) count++;
            if (count <= 1) continue;
            int best = 0;
            for (int g = 1; g < objects; g++) if (overlaps[g, a] > overlaps[best, a]) best = g;
            for (int g = 0; g < objects; g++) positive[g, a] = g == best;
        }
        if (topK2 != topK)
        {
            var masked = new double[objects, anchors];
            for (int g = 0; g < objects; g++)
                for (int a = 0; a < anchors; a++)
                    masked[g, a] = positive[g, a] ? align[g, a] : 0;
            for (int g = 0; g < objects; g++)
            {
                var keep = new HashSet<int>(TopIndices(masked, g, anchors, topK2));
                for (int a = 0; a < anchors; a++) positive[g, a] &= keep.Contains(a);
            }
        }

        // Normalized alignment: t * max u / (max t + eps) per object, the largest over objects per anchor.
        var maxAlign = new double[objects];
        var maxOverlap = new double[objects];
        for (int g = 0; g < objects; g++)
            for (int a = 0; a < anchors; a++)
                if (positive[g, a])
                {
                    maxAlign[g] = Math.Max(maxAlign[g], align[g, a]);
                    maxOverlap[g] = Math.Max(maxOverlap[g], overlaps[g, a]);
                }
        for (int a = 0; a < anchors; a++)
        {
            int assigned = -1;
            double normalized = 0;
            for (int g = 0; g < objects; g++)
            {
                double value = positive[g, a] ? align[g, a] * maxOverlap[g] / (maxAlign[g] + AssignEpsilon) : 0;
                normalized = Math.Max(normalized, value);
                if (positive[g, a] && assigned < 0) assigned = g;
            }
            if (assigned < 0) continue;
            targetScores[(b * nc + labels[assigned]) * anchors + a] = normalized;
            foreground.Add((b, a, assigned));
            foregroundWeight.Add(normalized);
        }
    }

    // The indices of row g's k largest values; ties keep the lower index.
    private static IEnumerable<int> TopIndices(double[,] values, int g, int anchors, int k)
        => Enumerable.Range(0, anchors).OrderByDescending(a => values[g, a]).ThenBy(a => a).Take(Math.Min(k, anchors));

    // SegTaskAlignedAssigner.pair_overlaps: u = (box CIoU + mask IoU) / 2, the mask IoU only for each object's 3k best
    // candidates by box metric (s^alpha * CIoU^beta + eps), with the predicted mask binarized at 0 and cropped to its box.
    private static void AddMaskIou(int b, YoloSegmentationTargets targets, bool[,] candidate, double[,] boxIou, double[,] score,
        double[,] overlaps, double[] coefficients, double[] protoValues, double[] predicted, double[] stride, int anchors, int topK,
        int nm, int mh, int mw, int imageHeight)
    {
        int objects = targets.Classes[b].Length;
        int cells = mh * mw;
        double maskScale = (double)mh / imageHeight;
        var metric = new double[objects, anchors];
        for (int g = 0; g < objects; g++)
            for (int a = 0; a < anchors; a++)
                if (candidate[g, a]) metric[g, a] = Math.Pow(score[g, a], Alpha) * Math.Pow(boxIou[g, a], Beta) + AssignEpsilon;
        var map = targets.Masks[b];
        var decoded = new Dictionary<int, bool[]>();
        for (int g = 0; g < objects; g++)
        {
            int gtArea = 0;
            for (int p = 0; p < cells; p++) if (map[p] == g + 1) gtArea++;
            var selected = new HashSet<int>(TopIndices(metric, g, anchors, 3 * topK).Where(a => candidate[g, a]));
            for (int a = 0; a < anchors; a++)
            {
                if (!candidate[g, a]) continue;
                double maskIou = 0;
                if (selected.Contains(a))
                {
                    if (!decoded.TryGetValue(a, out var predictedMask))
                    {
                        predictedMask = DecodeMask(b, a, coefficients, protoValues, predicted, stride[a] * maskScale, anchors, nm, mh, mw);
                        decoded[a] = predictedMask;
                    }
                    int inter = 0, predictedArea = 0;
                    for (int p = 0; p < cells; p++)
                    {
                        if (!predictedMask[p]) continue;
                        predictedArea++;
                        if (map[p] == g + 1) inter++;
                    }
                    maskIou = inter / Math.Max(gtArea + predictedArea - inter, 1.0);
                }
                overlaps[g, a] = (boxIou[g, a] + maskIou) / 2;
            }
        }
    }

    // The anchor's mask, coefficients · prototypes > 0, kept inside its predicted box scaled to the mask (crop_mask).
    private static bool[] DecodeMask(int b, int a, double[] coefficients, double[] protoValues, double[] predicted, double scale,
        int anchors, int nm, int mh, int mw)
    {
        var mask = new bool[mh * mw];
        int o = (b * anchors + a) * 4;
        double x1 = predicted[o] * scale, y1 = predicted[o + 1] * scale, x2 = predicted[o + 2] * scale, y2 = predicted[o + 3] * scale;
        for (int r = 0; r < mh; r++)
        {
            if (!(r >= y1 && r < y2)) continue;
            for (int c = 0; c < mw; c++)
            {
                if (!(c >= x1 && c < x2)) continue;
                double logit = 0;
                for (int k = 0; k < nm; k++)
                    logit += coefficients[(b * nm + k) * anchors + a] * protoValues[((b * nm + k) * mh + r) * mw + c];
                mask[r * mw + c] = logit > 0;
            }
        }
        return mask;
    }

    // BboxLoss: (1 - CIoU) and the DFL (or, with one bin, the normalized L1 distance), each weighted by the positive's
    // classification target and divided by the target mass.
    private (Tensor<T> Box, Tensor<T> Distance) BoxLosses(Tensor<T> boxRows, List<(int Batch, int Anchor, int Object)> foreground,
        List<double> weights, YoloSegmentationTargets targets, double[] ax, double[] ay, double[] stride, double[] predicted,
        int anchors, double scoreMass, int imageHeight, int imageWidth)
    {
        var engine = AiDotNetEngine.Current;
        int count = foreground.Count, bins = _regMax;
        var anchorX = new double[count];
        var anchorY = new double[count];
        var target = new double[4][];
        for (int i = 0; i < 4; i++) target[i] = new double[count];
        var host = new double[4][];
        for (int i = 0; i < 4; i++) host[i] = new double[count];
        for (int p = 0; p < count; p++)
        {
            var (b, a, g) = foreground[p];
            anchorX[p] = ax[a];
            anchorY[p] = ay[a];
            for (int i = 0; i < 4; i++)
            {
                target[i][p] = targets.Boxes[b][4 * g + i] / stride[a];
                host[i][p] = predicted[(b * anchors + a) * 4 + i];
            }
        }

        // Side distances on the tape: [P, 4].
        Tensor<T> distances;
        Tensor<T>? logProbabilities = null;
        if (bins == 1)
        {
            distances = boxRows;
        }
        else
        {
            var grouped = engine.Reshape(boxRows, new[] { count, 4, bins });
            var probabilities = engine.TensorSoftmax(grouped, 2);
            var binValues = new double[count * 4 * bins];
            for (int i = 0; i < binValues.Length; i++) binValues[i] = i % bins;
            distances = engine.ReduceSum(engine.TensorMultiply(probabilities, Constant(binValues, count, 4, bins)), new[] { 2 }, false);
            logProbabilities = engine.TensorLogSoftmax(grouped, 2);
        }
        Tensor<T> Column(Tensor<T> x, int i) => engine.Reshape(engine.TensorNarrow(x, 1, i, 1), new[] { count });
        var ax1 = Constant(anchorX, count);
        var ay1 = Constant(anchorY, count);
        var px1 = engine.TensorSubtract(ax1, Column(distances, 0));
        var py1 = engine.TensorSubtract(ay1, Column(distances, 1));
        var px2 = engine.TensorAdd(ax1, Column(distances, 2));
        var py2 = engine.TensorAdd(ay1, Column(distances, 3));

        var ciou = TapeCompleteIou(px1, py1, px2, py2, host, target, count);
        var weight = weights.ToArray();
        var boxWeights = weight.Select(w => w * BoxGain / scoreMass).ToArray();
        var boxLoss = engine.ReduceSum(engine.TensorMultiply(
            engine.TensorSubtract(Constant(Enumerable.Repeat(1.0, count).ToArray(), count), ciou), Constant(boxWeights, count)), null);

        // Target side distances (bbox2dist): anchor - top-left, bottom-right - anchor.
        var ltrb = new double[count * 4];
        for (int p = 0; p < count; p++)
        {
            ltrb[4 * p] = anchorX[p] - target[0][p];
            ltrb[4 * p + 1] = anchorY[p] - target[1][p];
            ltrb[4 * p + 2] = target[2][p] - anchorX[p];
            ltrb[4 * p + 3] = target[3][p] - anchorY[p];
        }
        Tensor<T> distanceLoss;
        if (logProbabilities is not null)
        {
            // DFL: -(log S_l · (l + 1 - y) + log S_{l+1} · (y - l)), y clamped to [0, reg_max - 1.01], mean over sides.
            var dflWeights = new double[count * 4 * bins];
            for (int p = 0; p < count; p++)
                for (int side = 0; side < 4; side++)
                {
                    double y = Math.Min(Math.Max(ltrb[4 * p + side], 0), bins - 1 - 0.01);
                    int left = (int)y;
                    double wl = left + 1 - y, wr = 1 - wl;
                    double scale = weight[p] * DistanceGain / (4 * scoreMass);
                    dflWeights[(p * 4 + side) * bins + left] += wl * scale;
                    dflWeights[(p * 4 + side) * bins + left + 1] += wr * scale;
                }
            distanceLoss = engine.TensorNegate(engine.ReduceSum(
                engine.TensorMultiply(logProbabilities, Constant(dflWeights, count, 4, bins)), null));
        }
        else
        {
            // reg_max 1: |pred - target| on distances times the stride over the image width (x) or height (y), mean.
            var scale = new double[count * 4];
            var scaledTarget = new double[count * 4];
            for (int p = 0; p < count; p++)
            {
                double s = stride[foreground[p].Anchor];
                for (int side = 0; side < 4; side++)
                {
                    double extent = side % 2 == 0 ? imageWidth : imageHeight;
                    scale[4 * p + side] = s / extent;
                    scaledTarget[4 * p + side] = ltrb[4 * p + side] * s / extent;
                }
            }
            var difference = engine.TensorSubtract(engine.TensorMultiply(distances, Constant(scale, count, 4)), Constant(scaledTarget, count, 4));
            var sideWeights = new double[count * 4];
            for (int p = 0; p < count; p++)
                for (int side = 0; side < 4; side++)
                    sideWeights[4 * p + side] = weight[p] * DistanceGain / (4 * scoreMass);
            distanceLoss = engine.ReduceSum(engine.TensorMultiply(engine.TensorAbs(difference), Constant(sideWeights, count, 4)), null);
        }
        return (boxLoss, distanceLoss);
    }

    // CIoU of the tape boxes against constant targets. The min/max selections and CIoU's alpha (taken without gradient,
    // as ultralytics does) come from the detached host values of the same boxes.
    private static Tensor<T> TapeCompleteIou(Tensor<T> px1, Tensor<T> py1, Tensor<T> px2, Tensor<T> py2,
        double[][] host, double[][] target, int count)
    {
        var engine = AiDotNetEngine.Current;
        var minX2 = new double[count];
        var maxX1 = new double[count];
        var minY2 = new double[count];
        var maxY1 = new double[count];
        var maxX2 = new double[count];
        var minX1 = new double[count];
        var maxY2 = new double[count];
        var minY1 = new double[count];
        var interX = new double[count];
        var interY = new double[count];
        var alpha = new double[count];
        for (int p = 0; p < count; p++)
        {
            double h1 = host[0][p], h2 = host[1][p], h3 = host[2][p], h4 = host[3][p];
            double t1 = target[0][p], t2 = target[1][p], t3 = target[2][p], t4 = target[3][p];
            minX2[p] = h3 <= t3 ? 1 : 0;
            maxX1[p] = h1 >= t1 ? 1 : 0;
            minY2[p] = h4 <= t4 ? 1 : 0;
            maxY1[p] = h2 >= t2 ? 1 : 0;
            maxX2[p] = h3 >= t3 ? 1 : 0;
            minX1[p] = h1 <= t1 ? 1 : 0;
            maxY2[p] = h4 >= t4 ? 1 : 0;
            minY1[p] = h2 <= t2 ? 1 : 0;
            interX[p] = Math.Min(h3, t3) - Math.Max(h1, t1) > 0 ? 1 : 0;
            interY[p] = Math.Min(h4, t4) - Math.Max(h2, t2) > 0 ? 1 : 0;
            double w1 = h3 - h1, hh1 = h4 - h2 + IouEpsilon, w2 = t3 - t1, hh2 = t4 - t2 + IouEpsilon;
            double overlap = Math.Max(Math.Min(h3, t3) - Math.Max(h1, t1), 0) * Math.Max(Math.Min(h4, t4) - Math.Max(h2, t2), 0);
            double iou = overlap / (w1 * hh1 + w2 * hh2 - overlap + IouEpsilon);
            double angle = Math.Atan(w2 / hh2) - Math.Atan(w1 / hh1);
            double v = 4 / (Math.PI * Math.PI) * angle * angle;
            alpha[p] = v / (v - iou + (1 + IouEpsilon));
        }
        Tensor<T> C(double[] values) => Constant(values, count);
        Tensor<T> Pick(Tensor<T> tape, double[] constant, double[] takeTape)
            => engine.TensorAdd(engine.TensorMultiply(tape, C(takeTape)), C(constant.Select((v, i) => v * (1 - takeTape[i])).ToArray()));
        var tx1 = target[0];
        var ty1 = target[1];
        var tx2 = target[2];
        var ty2 = target[3];
        var eps = C(Enumerable.Repeat(IouEpsilon, count).ToArray());

        var w1t = engine.TensorSubtract(px2, px1);
        var h1t = engine.TensorAdd(engine.TensorSubtract(py2, py1), eps);
        var w2c = tx2.Select((v, i) => v - tx1[i]).ToArray();
        var h2c = ty2.Select((v, i) => v - ty1[i] + IouEpsilon).ToArray();
        var ix = engine.TensorMultiply(engine.TensorSubtract(Pick(px2, tx2, minX2), Pick(px1, tx1, maxX1)), C(interX));
        var iy = engine.TensorMultiply(engine.TensorSubtract(Pick(py2, ty2, minY2), Pick(py1, ty1, maxY1)), C(interY));
        var inter = engine.TensorMultiply(ix, iy);
        var union = engine.TensorAdd(engine.TensorSubtract(engine.TensorAdd(engine.TensorMultiply(w1t, h1t),
            C(w2c.Select((v, i) => v * h2c[i]).ToArray())), inter), eps);
        var iouT = engine.TensorDivide(inter, union);
        var cw = engine.TensorSubtract(Pick(px2, tx2, maxX2), Pick(px1, tx1, minX1));
        var ch = engine.TensorSubtract(Pick(py2, ty2, maxY2), Pick(py1, ty1, minY1));
        var c2 = engine.TensorAdd(engine.TensorAdd(engine.TensorMultiply(cw, cw), engine.TensorMultiply(ch, ch)), eps);
        var dx = engine.TensorSubtract(C(tx1.Select((v, i) => v + tx2[i]).ToArray()), engine.TensorAdd(px1, px2));
        var dy = engine.TensorSubtract(C(ty1.Select((v, i) => v + ty2[i]).ToArray()), engine.TensorAdd(py1, py2));
        var rho2 = Scale(engine.TensorAdd(engine.TensorMultiply(dx, dx), engine.TensorMultiply(dy, dy)), 0.25);
        var angleT = engine.TensorSubtract(C(w2c.Select((v, i) => Math.Atan(v / h2c[i])).ToArray()),
            engine.TensorAtan(engine.TensorDivide(w1t, h1t)));
        var vT = Scale(engine.TensorMultiply(angleT, angleT), 4 / (Math.PI * Math.PI));
        var penalty = engine.TensorAdd(engine.TensorDivide(rho2, c2), engine.TensorMultiply(vT, C(alpha)));
        return engine.TensorSubtract(iouT, penalty);
    }

    // calculate_segmentation_loss: per positive, BCE of coefficients · prototypes against its object's mask, cropped to
    // the object's box (scaled to the mask), mean over the mask, over the box's normalized area; mean over positives.
    private static Tensor<T> MaskLoss(Tensor<T> coefficientRows, Tensor<T> prototypes, List<(int Batch, int Anchor, int Object)> foreground,
        YoloSegmentationTargets targets, int imageHeight, int imageWidth)
    {
        var engine = AiDotNetEngine.Current;
        int batch = prototypes.Shape[0], nm = prototypes.Shape[1], mh = prototypes.Shape[2], mw = prototypes.Shape[3];
        int cells = mh * mw, count = foreground.Count;
        var gold = new double[count * cells];
        var weights = new double[count * cells];
        for (int p = 0; p < count; p++)
        {
            var (b, _, g) = foreground[p];
            var box = targets.Boxes[b];
            double nx1 = box[4 * g] / imageWidth, ny1 = box[4 * g + 1] / imageHeight;
            double nx2 = box[4 * g + 2] / imageWidth, ny2 = box[4 * g + 3] / imageHeight;
            double area = (nx2 - nx1) * (ny2 - ny1);
            double x1 = nx1 * mw, y1 = ny1 * mh, x2 = nx2 * mw, y2 = ny2 * mh;
            double scale = BoxGain / (cells * area * count);
            var map = targets.Masks[b];
            for (int r = 0; r < mh; r++)
                for (int c = 0; c < mw; c++)
                {
                    int i = p * cells + r * mw + c;
                    gold[i] = map[r * mw + c] == g + 1 ? 1 : 0;
                    if (c >= x1 && c < x2 && r >= y1 && r < y2) weights[i] = scale;
                }
        }

        // Positives are ordered by image, so each image's rows are one contiguous block.
        var blocks = new List<Tensor<T>>();
        int start = 0;
        while (start < count)
        {
            int b = foreground[start].Batch, end = start;
            while (end < count && foreground[end].Batch == b) end++;
            var rows = engine.TensorNarrow(coefficientRows, 0, start, end - start);
            var proto = engine.Reshape(engine.TensorNarrow(prototypes, 0, b, 1), new[] { nm, cells });
            blocks.Add(engine.TensorMatMul(rows, proto));
            start = end;
        }
        var logits = blocks.Count == 1 ? blocks[0] : engine.TensorConcatenate(blocks.ToArray(), 0);
        var bce = engine.TensorSubtract(engine.Softplus(logits), engine.TensorMultiply(logits, Constant(gold, count, cells)));
        return engine.ReduceSum(engine.TensorMultiply(bce, Constant(weights, count, cells)), null);
    }

    // The Proto26 semantic loss: 0.5 · BCE + 0.5 · Dice (smooth 1) of its logits against the one-hot classes of the
    // pixels the objects cover (nearest-reduced to the logits' size), times the box gain.
    private static Tensor<T> SemanticLoss(Tensor<T> semantic, YoloSegmentationTargets targets)
    {
        var engine = AiDotNetEngine.Current;
        int batch = semantic.Shape[0], nc = semantic.Shape[1], sh = semantic.Shape[2], sw = semantic.Shape[3];
        int mh = targets.MaskHeight, mw = targets.MaskWidth;
        var oneHot = new double[batch * nc * sh * sw];
        for (int b = 0; b < batch; b++)
        {
            var map = targets.Masks[b];
            var classes = targets.Classes[b];
            for (int r = 0; r < sh; r++)
                for (int c = 0; c < sw; c++)
                {
                    // F.interpolate(mode="nearest"): source index floor(destination · in / out).
                    int sr = (int)Math.Floor(r * ((double)mh / sh)), sc = (int)Math.Floor(c * ((double)mw / sw));
                    int id = map[sr * mw + sc];
                    if (id > 0) oneHot[((b * nc + classes[id - 1]) * sh + r) * sw + c] = 1;
                }
        }
        var gold = Constant(oneHot, batch, nc, sh, sw);
        int elements = batch * nc * sh * sw;
        var bce = engine.TensorSubtract(engine.Softplus(semantic), engine.TensorMultiply(semantic, gold));
        var bceLoss = Scale(engine.ReduceSum(bce, null), 0.5 / elements);
        var probabilities = engine.TensorSigmoid(semantic);
        var intersection = engine.ReduceSum(engine.TensorMultiply(probabilities, gold), new[] { 2, 3 }, false);
        var union = engine.TensorAdd(engine.ReduceSum(probabilities, new[] { 2, 3 }, false), engine.ReduceSum(gold, new[] { 2, 3 }, false));
        var ones = Constant(Enumerable.Repeat(1.0, batch * nc).ToArray(), batch, nc);
        var dice = engine.TensorDivide(engine.TensorAdd(Scale(intersection, 2), ones), engine.TensorAdd(union, ones));
        var diceLoss = Scale(engine.ReduceSum(engine.TensorSubtract(ones, dice), null), 0.5 / (batch * nc));
        return Scale(engine.TensorAdd(bceLoss, diceLoss), BoxGain);
    }
}
