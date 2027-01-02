namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>Turns segmentation targets into the one-hot form a per-class loss reads.</summary>
internal static class SegmentationTargets
{
    /// <summary>
    /// Whether <paramref name="target"/> holds class labels (<c>[B, spatial...]</c> or <c>[B, 1, spatial...]</c>) rather
    /// than per-class channels <c>[B, classes, spatial...]</c>, for an input batch with <paramref name="spatialDims"/>
    /// spatial axes and a model of <paramref name="numClasses"/> classes.
    /// </summary>
    internal static bool IsClassLabels<T>(Tensor<T> target, int spatialDims, int numClasses)
        => target.Rank == spatialDims + 1 || (target.Rank == spatialDims + 2 && target.Shape[1] == 1 && numClasses > 1);

    /// <summary>
    /// Rejects class labels that name no class: each must be an integer in <c>[0, <paramref name="numClasses"/>)</c>, or
    /// equal <paramref name="ignoreIndex"/> when one is given. The losses one-hot the labels, so an out-of-range or
    /// fractional label would become an all-zero target column that silently trains every class towards background.
    /// (The reference trainers, MONAI's DiceCELoss with <c>to_onehot_y</c> and torch's <c>one_hot</c>, reject such
    /// labels too; an ignored label is masked out of the loss instead, as torch's <c>ignore_index</c>.)
    /// </summary>
    /// <exception cref="ArgumentException">A label is NaN, negative, fractional, or not below the class count, and is
    /// not the ignored label.</exception>
    internal static void ValidateClassLabels<T>(Tensor<T> labels, int numClasses, string parameterName, int? ignoreIndex = null)
    {
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        var values = labels.Contiguous().Cast<double>().ToArray();
        for (int i = 0; i < values.Length; i++)
        {
            double v = values[i];
            if (ignoreIndex is int ignored && v == ignored) continue;
            if (double.IsNaN(v) || v < 0 || v >= numClasses || v != Math.Floor(v))
                throw new ArgumentException(
                    $"Target value {v} at flat index {i} is not a class index in [0, {numClasses})"
                    + (ignoreIndex is int skip ? $" or the ignored label {skip}." : "."), parameterName);
        }
    }

    /// <summary>
    /// Per-class channels <c>[B, classes, spatial...]</c> from class labels <c>[B, spatial...]</c> or
    /// <c>[B, 1, spatial...]</c>, after <see cref="ValidateClassLabels"/>; a target that already has per-class channels
    /// is returned as it is. With one class the mask <c>[B, spatial...]</c> is that class's channel already and only
    /// gains the channel axis.
    /// </summary>
    internal static Tensor<T> ChannelTarget<T>(IEngine engine, Tensor<T> target, int spatialDims, int numClasses, string parameterName)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (numClasses == 1 && target.Rank == spatialDims + 1)
            return engine.Reshape(target, new[] { target.Shape[0], 1 }.Concat(target.Shape.ToArray().Skip(1)).ToArray());
        if (!IsClassLabels(target, spatialDims, numClasses)) return target;
        ValidateClassLabels(target, numClasses, parameterName);
        var spatial = target.Shape.ToArray().Skip(target.Rank == spatialDims + 1 ? 1 : 2).ToArray();
        var shape = new[] { target.Shape[0], numClasses }.Concat(spatial).ToArray();
        return OneHot(engine, shape, target);
    }

    /// <summary>
    /// The target as a one-hot tensor of <paramref name="shape"/> (<c>[B, C, ...]</c>): kept when it already has that
    /// shape, else built from class labels <c>[B, ...]</c> or <c>[B, 1, ...]</c> with engine operations, so no host read
    /// is needed and a compiled plan replays it.
    /// </summary>
    internal static Tensor<T> OneHot<T>(IEngine engine, int[] shape, Tensor<T> target)
        => MaskedOneHot(engine, shape, target, null).OneHot;

    /// <summary>
    /// The target as a one-hot tensor of <paramref name="shape"/> (<c>[B, C, ...]</c>) together with the mask of the
    /// pixels the loss scores (<c>[B, 1, ...]</c>: 1 where the label is not <paramref name="ignoreIndex"/>, 0 where it
    /// is). The one-hot columns of ignored pixels are all zero. The mask is null when nothing can be ignored: no
    /// ignore index, or a target that already has per-class channels (there are no labels to compare).
    /// </summary>
    internal static (Tensor<T> OneHot, Tensor<T>? Valid) MaskedOneHot<T>(IEngine engine, int[] shape, Tensor<T> target, int? ignoreIndex)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var targetShape = target.Shape.ToArray();
        if (targetShape.SequenceEqual(shape)) return (target, null);

        var spatial = shape.Skip(2).ToArray();
        var labelShape = new[] { shape[0], 1 }.Concat(spatial).ToArray();
        Tensor<T> labels;
        if (targetShape.Length == shape.Length && targetShape[0] == shape[0] && targetShape[1] == 1
            && targetShape.Skip(2).SequenceEqual(spatial))
            labels = target;
        else if (targetShape.Length == shape.Length - 1 && targetShape[0] == shape[0] && targetShape.Skip(1).SequenceEqual(spatial))
            labels = engine.Reshape(target, labelShape);
        else
            throw new ArgumentException(
                $"The target [{string.Join(", ", targetShape)}] is neither one-hot nor class labels for a prediction [{string.Join(", ", shape)}].",
                nameof(target));

        var classShape = Enumerable.Repeat(1, shape.Length).ToArray();
        classShape[1] = shape[1];
        var classIds = engine.Reshape(engine.TensorArange<T>(0, shape[1], 1), classShape);
        var oneHot = engine.TensorEquals(engine.TensorBroadcastTo(labels, shape), engine.TensorBroadcastTo(classIds, shape));
        if (ignoreIndex is not int ignored) return (oneHot, null);

        var numOps = MathHelper.GetNumericOperations<T>();
        var ignoredLabel = new Tensor<T>(Enumerable.Repeat(1, shape.Length).ToArray(), new Vector<T>(new[] { numOps.FromDouble(ignored) }));
        var valid = engine.ScalarMinusTensor(numOps.One, engine.TensorEquals(labels, engine.TensorBroadcastTo(ignoredLabel, labelShape)));
        return (engine.TensorMultiply(oneHot, engine.TensorBroadcastTo(valid, shape)), valid);
    }

    /// <summary>
    /// <paramref name="x"/> <c>[B, C, ...]</c> with every channel zeroed at the pixels <paramref name="valid"/>
    /// <c>[B, 1, ...]</c> excludes (MONAI's <c>MaskedLoss</c>: the prediction and the target are both multiplied by the
    /// mask before the Dice sums); <paramref name="x"/> itself when there is no mask.
    /// </summary>
    internal static Tensor<T> MaskPixels<T>(IEngine engine, Tensor<T> x, Tensor<T>? valid)
        => valid is null ? x : engine.TensorMultiply(x, engine.TensorBroadcastTo(valid, x.Shape.ToArray()));

    /// <summary>
    /// The cross-entropy <c>−Σ y · log softmax(logits)</c> over the class axis, averaged over the scored pixels and
    /// multiplied by <paramref name="scale"/>: over every pixel without a mask (<c>nn.CrossEntropyLoss</c>), and over the
    /// pixels <paramref name="valid"/> keeps with one, as <c>nn.CrossEntropyLoss(ignore_index=...)</c> averages over the
    /// non-ignored targets. A batch whose every pixel is ignored gives 0 (nnU-Net's <c>DC_and_CE_loss</c> skips its
    /// cross-entropy then) rather than torch's 0/0 = NaN, so one fully ignored batch cannot poison the weights.
    /// </summary>
    internal static Tensor<T> MeanCrossEntropy<T>(IEngine engine, Tensor<T> logits, Tensor<T> oneHot, Tensor<T>? valid, double scale)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (logits is null) throw new ArgumentNullException(nameof(logits));
        if (oneHot is null) throw new ArgumentNullException(nameof(oneHot));
        var numOps = MathHelper.GetNumericOperations<T>();
        var perVoxel = engine.ReduceSum(engine.TensorMultiply(oneHot, engine.TensorLogSoftmax(logits, axis: 1)), new[] { 1 }, keepDims: false);
        var spatial = Enumerable.Range(0, perVoxel.Rank).ToArray();
        var meanTotal = engine.ReduceMean(perVoxel, spatial, keepDims: false);
        if (valid is null)
            return engine.TensorMultiplyScalar(meanTotal, numOps.FromDouble(-scale));
        var minMeanValid = numOps.FromDouble(1.0 / Math.Max(1, valid.Length));
        var meanValid = engine.TensorClampMin(engine.ReduceMean(valid, Enumerable.Range(0, valid.Rank).ToArray(), keepDims: false), minMeanValid);
        return engine.TensorMultiplyScalar(engine.TensorDivide(meanTotal, meanValid), numOps.FromDouble(-scale));
    }
}
