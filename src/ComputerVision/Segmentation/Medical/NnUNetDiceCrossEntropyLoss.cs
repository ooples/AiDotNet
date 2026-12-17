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
internal sealed class NnUNetDiceCrossEntropyLoss<T> : LossFunctionBase<T>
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
    internal NnUNetDiceCrossEntropyLoss(int spatialDims, int numClasses, bool batchDice = true)
    {
        if (spatialDims != 2 && spatialDims != 3)
            throw new ArgumentOutOfRangeException(nameof(spatialDims), "The loss supports 2 or 3 spatial dimensions.");
        if (numClasses < 2)
            throw new ArgumentOutOfRangeException(nameof(numClasses), "Dice without the background needs at least 2 classes.");
        SpatialDims = spatialDims;
        NumClasses = numClasses;
        BatchDice = batchDice;
    }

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
        return Compute(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual)).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var (logits, batchedTarget) = Batched(predicted, target);
        return Compute(logits, OneHot(logits, batchedTarget));
    }

    /// <summary>
    /// The deep-supervised loss of decoder outputs (batched, full resolution first) against the full-resolution target.
    /// </summary>
    internal Tensor<T> DeepSupervised(IReadOnlyList<Tensor<T>> outputs, Tensor<T> target)
    {
        if (outputs is null || outputs.Count == 0) throw new ArgumentException("At least one output is needed.", nameof(outputs));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var oneHot = OneHot(outputs[0], target);
        var weights = DeepSupervisionWeights(outputs.Count);
        Tensor<T>? total = null;
        for (int i = 0; i < outputs.Count; i++)
        {
            if (weights[i] == 0) continue;
            var term = Engine.TensorMultiplyScalar(Compute(outputs[i], Downsample(oneHot, outputs[i].Shape.ToArray())),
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

    // The target as a one-hot [B, C, ...] tensor: kept when it already is one, else built from class labels with engine
    // operations (no host read, so a compiled plan replays it).
    private Tensor<T> OneHot(Tensor<T> logits, Tensor<T> target)
    {
        var shape = logits.Shape.ToArray();
        var targetShape = target.Shape.ToArray();
        if (targetShape.SequenceEqual(shape)) return target;

        var spatial = shape.Skip(2).ToArray();
        Tensor<T> labels;
        if (targetShape.Length == shape.Length && targetShape[0] == shape[0] && targetShape[1] == 1
            && targetShape.Skip(2).SequenceEqual(spatial))
            labels = target;
        else if (targetShape.Length == shape.Length - 1 && targetShape[0] == shape[0] && targetShape.Skip(1).SequenceEqual(spatial))
            labels = Engine.Reshape(target, new[] { shape[0], 1 }.Concat(spatial).ToArray());
        else
            throw new ArgumentException(
                $"The target [{string.Join(", ", targetShape)}] is neither one-hot nor class labels for logits [{string.Join(", ", shape)}].",
                nameof(target));

        var classShape = Enumerable.Repeat(1, shape.Length).ToArray();
        classShape[1] = shape[1];
        var classIds = Engine.Reshape(Engine.TensorArange<T>(0, shape[1], 1), classShape);
        return Engine.TensorEquals(Engine.TensorBroadcastTo(labels, shape), Engine.TensorBroadcastTo(classIds, shape));
    }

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
    private Tensor<T> Compute(Tensor<T> logits, Tensor<T> oneHot)
    {
        int rank = logits.Rank, classes = logits.Shape[1];
        if (classes != NumClasses)
            throw new ArgumentException($"Expected {NumClasses} classes, got {classes}.", nameof(logits));
        var all = Enumerable.Range(0, rank).ToArray();

        long voxels = logits.Length / classes;
        var logProbabilities = Engine.TensorLogSoftmax(logits, axis: 1);
        var crossEntropy = Engine.TensorMultiplyScalar(
            Engine.ReduceSum(Engine.TensorMultiply(oneHot, logProbabilities), all, keepDims: false),
            NumOps.FromDouble(-1.0 / voxels));

        var probabilities = Engine.Softmax(logits, 1);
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
