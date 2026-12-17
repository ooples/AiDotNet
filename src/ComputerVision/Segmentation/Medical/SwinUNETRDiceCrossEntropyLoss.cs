using AiDotNet.LossFunctions;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Swin UNETR's training loss, as Project-MONAI/research-contributions (SwinUNETR/BTCV <c>main.py</c>) configures MONAI's
/// <c>DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True, smooth_nr=0, smooth_dr=1e-6)</c>: the voxel-averaged
/// cross-entropy of the logits plus the soft Dice loss of their softmax, <c>1 − 2 Σ p·y / (Σ p² + Σ y² + 1e-6)</c> per
/// sample and class (background included), averaged over both.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// The prediction is logits <c>[B, C, ...]</c> (or one unbatched sample <c>[C, ...]</c>) over the configured number of
/// spatial axes; the target is one-hot (or class probabilities) of the same shape, or class labels <c>[B, ...]</c> or
/// <c>[B, 1, ...]</c>.
/// </remarks>
internal sealed class SwinUNETRDiceCrossEntropyLoss<T> : LossFunctionBase<T>, Common.IIgnoreIndexLoss
{
    /// <summary>The Dice denominator's smoothing term (<c>smooth_dr</c>, 1e-6); the numerator has none.</summary>
    internal const double SmoothDenominator = 1e-6;

    /// <summary>Creates the loss for <paramref name="numClasses"/> classes over <paramref name="spatialDims"/> axes.</summary>
    internal SwinUNETRDiceCrossEntropyLoss(int spatialDims, int numClasses, int? ignoreIndex = null)
    {
        if (spatialDims != 2 && spatialDims != 3) throw new ArgumentOutOfRangeException(nameof(spatialDims));
        if (numClasses < 2) throw new ArgumentOutOfRangeException(nameof(numClasses), "The loss needs at least two classes.");
        SpatialDims = spatialDims;
        NumClasses = numClasses;
        IgnoreIndex = ignoreIndex;
    }

    /// <summary>The label whose voxels the loss leaves out (the cross-entropy averages over the others, torch's
    /// <c>ignore_index</c>; the Dice sums see the probabilities and the target zeroed there, MONAI's masked Dice), or
    /// null.</summary>
    public int? IgnoreIndex { get; }

    /// <summary>The number of spatial axes.</summary>
    internal int SpatialDims { get; }

    /// <summary>The number of classes.</summary>
    internal int NumClasses { get; }

    /// <inheritdoc />
    /// <remarks>The vectors are read as one sample <c>[1, C, N]</c>: logits and a one-hot target, class-major.</remarks>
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
        if (predicted.Rank == SpatialDims + 1)
        {
            predicted = Engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray());
            target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }
        if (predicted.Rank != SpatialDims + 2)
            throw new ArgumentException($"Expected logits with {SpatialDims} spatial axes, got rank {predicted.Rank}.", nameof(predicted));
        var (oneHot, valid) = Common.SegmentationTargets.MaskedOneHot(Engine, predicted.Shape.ToArray(), target, IgnoreIndex);
        return Compute(predicted, oneHot, valid);
    }

    // CE + Dice on logits [B, C, ...] and a one-hot (or probability) target of the same shape.
    private Tensor<T> Compute(Tensor<T> logits, Tensor<T> target, Tensor<T>? valid)
    {
        int rank = logits.Rank, batch = logits.Shape[0], classes = logits.Shape[1];
        if (classes != NumClasses)
            throw new ArgumentException($"Expected {NumClasses} classes, got {classes}.", nameof(logits));
        // nn.CrossEntropyLoss averaged over every scored voxel; with a probability target it is −Σ y log p, averaged the same way.
        var crossEntropy = Common.SegmentationTargets.MeanCrossEntropy(Engine, logits, target, valid, 1.0);

        var p = Common.SegmentationTargets.MaskPixels(Engine, Engine.Softmax(logits, 1), valid);
        var spatial = Enumerable.Range(2, rank - 2).ToArray();
        var intersect = Engine.ReduceSum(Engine.TensorMultiply(p, target), spatial, keepDims: false);          // [B, C]
        var denominator = Engine.TensorAdd(Engine.ReduceSum(Engine.TensorMultiply(p, p), spatial, keepDims: false),
            Engine.ReduceSum(Engine.TensorMultiply(target, target), spatial, keepDims: false));
        var dice = Engine.TensorDivide(Engine.TensorMultiplyScalar(intersect, NumOps.FromDouble(2.0)),
            Engine.TensorAddScalar(denominator, NumOps.FromDouble(SmoothDenominator)));
        // mean_{b,c} (1 − dice) = 1 − mean_{b,c} dice.
        var diceTerm = Engine.ScalarMinusTensor(NumOps.One,
            Engine.TensorMultiplyScalar(Engine.ReduceSum(dice, new[] { 0, 1 }, keepDims: false), NumOps.FromDouble(1.0 / (batch * classes))));
        return Engine.TensorAdd(crossEntropy, diceTerm);
    }
}
