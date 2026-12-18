using AiDotNet.LossFunctions;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// nnU-Net v2's default training loss: soft Dice plus cross-entropy (<c>DC_and_CE_loss</c> with
/// <c>MemoryEfficientSoftDiceLoss</c>), and its deep-supervision weighting.
/// </summary>
/// <remarks>
/// <para>
/// For logits <c>[B, C, ...]</c> and a target <c>y</c> (one-hot, <c>[B, C, ...]</c>, or class labels <c>[B, 1, ...]</c>
/// or <c>[B, ...]</c>), the loss is <c>CE + (−mean_c dc_c)</c>, both weighted 1 as nnU-Net's trainer builds it:
/// <list type="bullet">
/// <item>CE is the mean over voxels of <c>−Σ_c y_c log softmax(x)_c</c>.</item>
/// <item><c>dc_c = (2 I_c + s) / (G_c + P_c + s)</c> with <c>s = 1e-5</c>, where <c>I_c</c>, <c>P_c</c> and <c>G_c</c>
/// sum <c>softmax(x)_c · y_c</c>, <c>softmax(x)_c</c> and <c>y_c</c> over the spatial axes (and the batch, with batch
/// Dice), for the foreground classes <c>c ≥ 1</c> only (<c>do_bg = False</c>).</item>
/// </list>
/// </para>
/// <para>
/// Deep supervision (<c>DeepSupervisionWrapper</c>) adds the loss of every decoder output, full resolution first, with
/// weights <c>1 / 2^i</c>, the lowest resolution's set to 0, normalized to sum to 1. The target for an output whose
/// sides are <c>1/k</c> of the full ones keeps every k-th voxel starting at <c>k / 2</c>, which is how nnU-Net's
/// <c>DownsampleSegForDSTransform</c> (nearest-exact) downsamples segmentations. A network with a single output keeps
/// weight 1 for it.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class NnUNetDiceCrossEntropyLoss<T> : LossFunctionBase<T>, Common.IIgnoreIndexLoss
{
    /// <summary>The Dice smoothing nnU-Net's trainer uses.</summary>
    internal const double Smooth = 1e-5;

    /// <summary>Creates the loss for logits with <paramref name="spatialDims"/> spatial axes.</summary>
    /// <param name="spatialDims">2 for images, 3 for volumes; decides whether an input carries a batch axis.</param>
    /// <param name="numClasses">The number of classes, the background included; at least 2.</param>
    /// <param name="batchDice">
    /// Whether Dice sums over the batch as well (nnU-Net's planner sets it for the 2D configuration and for 3D
    /// full resolution when a low-resolution configuration exists) rather than per sample.
    /// </param>
    internal NnUNetDiceCrossEntropyLoss(int spatialDims, int numClasses, bool batchDice = true, int? ignoreIndex = null)
    {
        if (spatialDims != 2 && spatialDims != 3)
            throw new ArgumentOutOfRangeException(nameof(spatialDims), "The loss supports 2 or 3 spatial dimensions.");
        if (numClasses < 2)
            throw new ArgumentOutOfRangeException(nameof(numClasses), "Dice without the background needs at least 2 classes.");
        SpatialDims = spatialDims;
        NumClasses = numClasses;
        BatchDice = batchDice;
        IgnoreIndex = ignoreIndex;
    }

    /// <summary>
    /// The label whose voxels the loss leaves out (nnU-Net v2's <c>ignore_label</c>), or null: the cross-entropy averages
    /// over the other voxels (<c>RobustCrossEntropyLoss(ignore_index)</c>, 0 when every voxel is ignored) and the Dice
    /// sums see the probabilities and the target multiplied by the mask (<c>MemoryEfficientSoftDiceLoss</c>'s
    /// <c>loss_mask</c>).
    /// </summary>
    public int? IgnoreIndex { get; }

    internal int SpatialDims { get; }

    internal int NumClasses { get; }

    internal bool BatchDice { get; }

    /// <inheritdoc />
    /// <remarks>The vectors are one sample's flattened <c>[C, N]</c> logits and one-hot target.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        if (predicted.Length == 0 || predicted.Length % NumClasses != 0)
            throw new ArgumentException($"The length {predicted.Length} is not a positive multiple of {NumClasses} classes.", nameof(predicted));
        var shape = new[] { 1, NumClasses, predicted.Length / NumClasses };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Compute(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual), null).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var (logits, batchedTarget) = Batched(predicted, target);
        // Scoring a mask directly: its class labels are checked as training checks them, so a label that names no class
        // is rejected rather than scored as an all-zero target. Training runs the deep-supervised objective, which checks
        // its targets before the step, so a compiled plan never replays this check.
        ValidateLabels(batchedTarget);
        var (oneHot, valid) = OneHot(logits, batchedTarget);
        return Compute(logits, oneHot, valid);
    }

    /// <summary>
    /// The deep-supervised loss of decoder outputs (batched, full resolution first) against the full-resolution target.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One weight conversion per decoder output (a handful of deep-supervision scales), not per element.")]
    internal Tensor<T> DeepSupervised(IReadOnlyList<Tensor<T>> outputs, Tensor<T> target)
    {
        if (outputs is null || outputs.Count == 0) throw new ArgumentException("At least one output is needed.", nameof(outputs));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var (oneHot, valid) = OneHot(outputs[0], target);
        var weights = DeepSupervisionWeights(outputs.Count);
        Tensor<T>? total = null;
        for (int i = 0; i < outputs.Count; i++)
        {
            if (weights[i] == 0) continue;
            var shape = outputs[i].Shape.ToArray();
            var term = Engine.TensorMultiplyScalar(Compute(outputs[i], Downsample(oneHot, shape),
                    valid is null ? null : Downsample(valid, new[] { shape[0], 1 }.Concat(shape.Skip(2)).ToArray())),
                NumOps.FromDouble(weights[i]));
            total = total is null ? term : Engine.TensorAdd(total, term);
        }

        return total ?? throw new InvalidOperationException("Every deep-supervision weight is zero.");
    }

    /// <summary>nnU-Net's deep-supervision weights for <paramref name="outputs"/> outputs, full resolution first.</summary>
    internal static double[] DeepSupervisionWeights(int outputs)
    {
        if (outputs <= 0) throw new ArgumentOutOfRangeException(nameof(outputs));
        if (outputs == 1) return new[] { 1.0 };
        var weights = new double[outputs];
        for (int i = 0; i < outputs; i++) weights[i] = 1.0 / Math.Pow(2, i);
        weights[outputs - 1] = 0;
        double sum = weights.Sum();
        for (int i = 0; i < outputs; i++) weights[i] /= sum;
        return weights;
    }

    /// <summary>Rejects a batched class-label target with a label that names no class and is not the ignored one.</summary>
    internal void ValidateLabels(Tensor<T> batchedTarget)
    {
        if (Common.SegmentationTargets.IsClassLabels(batchedTarget, SpatialDims, NumClasses))
            Common.SegmentationTargets.ValidateClassLabels(batchedTarget, NumClasses, "target", IgnoreIndex);
    }

    // Adds the batch axis to an unbatched prediction and its target.
    private (Tensor<T> Logits, Tensor<T> Target) Batched(Tensor<T> predicted, Tensor<T> target)
    {
        int batchedRank = SpatialDims + 2;
        if (predicted.Rank == batchedRank) return (predicted, target);
        if (predicted.Rank != batchedRank - 1)
            throw new ArgumentException($"Expected rank-{batchedRank - 1} or rank-{batchedRank} logits, got rank {predicted.Rank}.", nameof(predicted));
        return (Engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray()),
            Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray()));
    }

    // The target as a one-hot [B, C, ...] tensor (kept when it already is one, else built from class labels with engine
    // operations, so a compiled plan replays it) and the mask of the scored voxels when the loss ignores a label.
    private (Tensor<T> OneHot, Tensor<T>? Valid) OneHot(Tensor<T> logits, Tensor<T> target)
        => Common.SegmentationTargets.MaskedOneHot(Engine, logits.Shape.ToArray(), target, IgnoreIndex);

    // Keeps every k-th voxel from k / 2 along each spatial axis that is k times the output's side.
    private Tensor<T> Downsample(Tensor<T> oneHot, int[] outputShape)
    {
        var y = oneHot;
        for (int axis = 2; axis < outputShape.Length; axis++)
        {
            int side = y.Shape[axis], target = outputShape[axis];
            if (side == target) continue;
            if (target <= 0 || side % target != 0)
                throw new ArgumentException($"Side {side} is not a multiple of the output's side {target}.", nameof(outputShape));
            int k = side / target;
            var shape = y.Shape.ToArray();
            var split = shape.Take(axis).Concat(new[] { target, k }).Concat(shape.Skip(axis + 1)).ToArray();
            y = Engine.TensorNarrow(Engine.Reshape(y, split), axis + 1, k / 2, 1);
            shape[axis] = target;
            y = Engine.Reshape(y, shape);
        }

        return y;
    }

    // DC_and_CE_loss on batched logits [B, C, ...] and a one-hot target of the same shape.
    private Tensor<T> Compute(Tensor<T> logits, Tensor<T> oneHot, Tensor<T>? valid)
    {
        int rank = logits.Rank, classes = logits.Shape[1];
        if (classes != NumClasses)
            throw new ArgumentException($"Expected {NumClasses} classes, got {classes}.", nameof(logits));
        var crossEntropy = Common.SegmentationTargets.MeanCrossEntropy(Engine, logits, oneHot, valid, 1.0);

        var probabilities = Common.SegmentationTargets.MaskPixels(Engine, Engine.Softmax(logits, 1), valid);
        var foreground = Engine.TensorNarrow(probabilities, 1, 1, classes - 1);
        var foregroundTarget = Engine.TensorNarrow(oneHot, 1, 1, classes - 1);
        var axes = (BatchDice ? new[] { 0 } : Array.Empty<int>()).Concat(Enumerable.Range(2, rank - 2)).ToArray();
        var intersect = Engine.ReduceSum(Engine.TensorMultiply(foreground, foregroundTarget), axes, keepDims: false);
        var sumPredicted = Engine.ReduceSum(foreground, axes, keepDims: false);
        var sumTarget = Engine.ReduceSum(foregroundTarget, axes, keepDims: false);
        var smooth = NumOps.FromDouble(Smooth);
        var dice = Engine.TensorDivide(
            Engine.TensorAddScalar(Engine.TensorMultiplyScalar(intersect, NumOps.FromDouble(2.0)), smooth),
            Engine.TensorAddScalar(Engine.TensorAdd(sumTarget, sumPredicted), smooth));
        var meanDice = Engine.TensorMultiplyScalar(
            Engine.ReduceSum(dice, Enumerable.Range(0, dice.Rank).ToArray(), keepDims: false),
            NumOps.FromDouble(-1.0 / dice.Length));
        return Engine.TensorAdd(crossEntropy, meanDice);
    }
}

/// <summary>
/// The training wiring of the models trained in the nnU-Net framework (nnU-Net, MedNeXt and U-Mamba, whose trainers
/// all build <c>DC_and_CE_loss</c> under deep supervision): the default loss, and the deep-supervised objective a
/// training step minimizes.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class NnUNetTraining<T>
{
    /// <summary>
    /// nnU-Net's Dice + cross-entropy, which needs a foreground class; null leaves the family default (binary
    /// cross-entropy) for a single class. Batch Dice is the planner's setting for 2D and for 3D full resolution.
    /// </summary>
    internal static ILossFunction<T>? DefaultLoss(int spatialDims, int numClasses, int? ignoreIndex)
        => numClasses >= 2 ? new NnUNetDiceCrossEntropyLoss<T>(spatialDims, numClasses, ignoreIndex: ignoreIndex) : null;

    /// <summary>
    /// The deep-supervised objective of one (input, target) pair. Class-index targets are checked here, on the host,
    /// before the objective runs: each must name a class (<c>[0, classes)</c>) or be the ignored label, since the loss
    /// one-hots them and any other value would become an all-zero target.
    /// </summary>
    internal static IReadOnlyList<AiDotNet.Training.TrainingObjective<T>> Objectives(NnUNetDiceCrossEntropyLoss<T> loss,
        Tensor<T> input, Tensor<T> expectedOutput, Func<Tensor<T>, IReadOnlyList<Tensor<T>>> forwardDeepSupervision)
    {
        if (loss is null) throw new ArgumentNullException(nameof(loss));
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        if (forwardDeepSupervision is null) throw new ArgumentNullException(nameof(forwardDeepSupervision));
        ValidateTarget(loss, input, expectedOutput);
        return new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(new[] { input, expectedOutput },
                data => Loss(loss, data[0], data[1], forwardDeepSupervision)),
        };
    }

    /// <summary>
    /// The deep-supervised loss of one (input, target) pair evaluated directly (not as a training step), after the
    /// same host check of its class labels that <see cref="Objectives"/> makes.
    /// </summary>
    internal static T Evaluate(NnUNetDiceCrossEntropyLoss<T> loss, Tensor<T> input, Tensor<T> target,
        Func<Tensor<T>, IReadOnlyList<Tensor<T>>> forwardDeepSupervision)
    {
        if (loss is null) throw new ArgumentNullException(nameof(loss));
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));
        ValidateTarget(loss, input, target);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Loss(loss, input, target, forwardDeepSupervision).ToArray()[0];
    }

    // Each class label of the target (batched to match the input) must name a class or be the ignored label.
    private static void ValidateTarget(NnUNetDiceCrossEntropyLoss<T> loss, Tensor<T> input, Tensor<T> target)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        loss.ValidateLabels(input.Rank == loss.SpatialDims + 1
            ? engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray())
            : target);
    }

    /// <summary>The deep-supervised loss of one (input, target) pair; an unbatched input and its target gain a batch axis.</summary>
    internal static Tensor<T> Loss(NnUNetDiceCrossEntropyLoss<T> loss, Tensor<T> input, Tensor<T> target,
        Func<Tensor<T>, IReadOnlyList<Tensor<T>>> forwardDeepSupervision)
    {
        if (loss is null) throw new ArgumentNullException(nameof(loss));
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (forwardDeepSupervision is null) throw new ArgumentNullException(nameof(forwardDeepSupervision));
        if (input.Rank == loss.SpatialDims + 1)
        {
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            input = engine.Reshape(input, new[] { 1 }.Concat(input.Shape.ToArray()).ToArray());
            target = engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }

        return loss.DeepSupervised(forwardDeepSupervision(input), target);
    }
}
