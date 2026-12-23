using AiDotNet.Tensors.Engines;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// ultralytics' YOLO instance-segmentation training loss (ultralytics/utils/loss.py, 8.4): <c>v8SegmentationLoss</c>
/// for YOLOv8, v9, 11 and 12, and for YOLO26 <c>E2ELoss</c> over <c>SegmentLoss26</c>.
/// </summary>
/// <remarks>
/// <para><b>Availability:</b> the assignment of anchors to objects and the box loss are not available in this version, so
/// <see cref="Compute"/> throws a <see cref="NotSupportedException"/> for a batch, and training is refused before the
/// network runs (<see cref="RequireAvailable"/>).</para>
/// <para><b>Loss</b>, each sum over the batch divided by the total classification-target mass (at least 1): binary
/// cross-entropy of every class logit, times 0.5. The mask loss, times 7.5, is for each positive the
/// per-pixel binary cross-entropy of <c>coefficients · prototypes</c> against its object's mask, cropped to the
/// object's box, averaged over the mask, divided by the box's normalized area, and averaged over the positives.
/// YOLO26 adds the <c>Proto26</c> semantic loss, times 7.5: 0.5 · BCE + 0.5 · Dice of its class logits against the
/// objects' classes. The total is the sum times the batch size.</para>
/// <para><b>YOLO26</b> trains both heads: <c>0.8 ·</c> the one-to-many loss <c>+ 0.2 ·</c> the one-to-one loss,
/// the latter over detached prototypes. These are
/// <c>E2ELoss</c>'s initial weights; after each epoch <c>e</c> of <c>E</c> the one-to-many weight becomes
/// <c>max(1 - e / max(E - 1, 1), 0) · 0.7 + 0.1</c> and the one-to-one weight the rest of 1
/// (<see cref="OneToManyWeightAt"/>); the caller passes the weight for its epoch.</para>
/// </remarks>
internal sealed class YoloSegmentationLoss<T>
{
    internal const double BoxGain = 7.5;
    internal const double ClassGain = 0.5;
    internal const double InitialOneToManyWeight = 0.8;
    private const double FinalOneToManyWeight = 0.1;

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

    /// <summary>Refuses training, which needs the parts of this loss that are not available in this version.</summary>
    /// <exception cref="NotSupportedException">Always.</exception>
    internal static void RequireAvailable() => throw NotAvailable();

    private static NotSupportedException NotAvailable() => new(
        "Training on instance targets is not available for the YOLO segmentation models and FastSAM in this version of "
        + "AiDotNet: the assignment of anchors to objects and the box loss are missing. Load trained weights with "
        + "LoadTorchWeights, or call Train with a target of the prediction's shape and your own loss function.");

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
            return BranchLoss(outputs.OneToMany, outputs.Prototypes, null, outputs.Levels, targets, out items);
        if (outputs.OneToOne is null) throw new ArgumentException("YOLO26 training needs the one-to-one outputs.", nameof(outputs));
        var many = BranchLoss(outputs.OneToMany, outputs.Prototypes, outputs.Semantic, outputs.Levels, targets, out _);
        var one = BranchLoss(outputs.OneToOne, engine.StopGradient(outputs.Prototypes),
            outputs.Semantic is null ? null : engine.StopGradient(outputs.Semantic), outputs.Levels, targets,
            out items);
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
        (int Height, int Width)[] levels, YoloSegmentationTargets targets, out double[] items)
    {
        var engine = AiDotNetEngine.Current;
        int batch = raw.Scores.Shape[0], nc = _numClasses, nm = raw.Coefficients.Shape[1];
        if (targets.ImageCount != batch) throw new ArgumentException("The targets must hold one entry per image.", nameof(targets));
        int anchors = raw.Scores.Shape[2];
        int imageHeight = levels[0].Height * YoloSegmentHead<T>.Strides[0], imageWidth = levels[0].Width * YoloSegmentHead<T>.Strides[0];
        int mh = prototypes.Shape[2], mw = prototypes.Shape[3];
        if (targets.MaskHeight != mh || targets.MaskWidth != mw)
            throw new ArgumentException($"The training masks must be {mh}x{mw}, the prototypes' size; got {targets.MaskHeight}x{targets.MaskWidth}.", nameof(targets));

        var targetScores = new double[batch * nc * anchors];
        var foreground = new List<(int Batch, int Anchor, int Object)>();
        AssignAnchors(targets, targetScores, foreground);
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
            var boxLoss = BoxLoss(raw.Boxes, foreground, targets, scoreMass);
            lossItems[0] = Values(boxLoss)[0];
            total = engine.TensorAdd(total, boxLoss);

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
        items = lossItems;
        return Scale(total, batch);
    }

    // The step that picks each object's anchors and their classification targets.
    private static void AssignAnchors(YoloSegmentationTargets targets, double[] targetScores,
        List<(int Batch, int Anchor, int Object)> foreground) => throw NotAvailable();

    // The box and side-distance loss of the picked anchors.
    private static Tensor<T> BoxLoss(Tensor<T> boxes, List<(int Batch, int Anchor, int Object)> foreground,
        YoloSegmentationTargets targets, double scoreMass) => throw NotAvailable();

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
