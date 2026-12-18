using AiDotNet.LossFunctions;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// TransUNet's training loss (Beckschen/TransUNet <c>trainer.py</c>): <c>0.5 · CE + 0.5 · Dice</c>, where CE is the
/// pixel-averaged cross-entropy of the logits and Dice is <c>utils.DiceLoss</c> on their softmax: for every class c,
/// <c>1 − (2 Σ p·y + s) / (Σ p² + Σ y² + s)</c> with <c>s = 1e-5</c> and the sums over the whole batch, averaged over the
/// classes (background included).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// The prediction is logits <c>[B, C, H, W]</c> (or one unbatched <c>[C, H, W]</c>); the target is one-hot of the same
/// shape, or class labels <c>[B, H, W]</c> or <c>[B, 1, H, W]</c>. With an ignore index, labeled pixels that carry it
/// are left out: the cross-entropy is averaged over the other pixels (torch's <c>ignore_index</c>) and the Dice sums
/// see the probabilities and the target zeroed there (MONAI's masked Dice).
/// </remarks>
internal sealed class TransUNetDiceCrossEntropyLoss<T> : LossFunctionBase<T>, Common.IIgnoreIndexLoss
{
    /// <summary>The Dice smoothing term (1e-5).</summary>
    internal const double Smooth = 1e-5;

    /// <summary>Creates the loss for <paramref name="numClasses"/> classes, leaving out the pixels labeled
    /// <paramref name="ignoreIndex"/> when one is given.</summary>
    internal TransUNetDiceCrossEntropyLoss(int numClasses, int? ignoreIndex = null)
    {
        if (numClasses < 2) throw new ArgumentOutOfRangeException(nameof(numClasses), "The loss needs at least two classes.");
        NumClasses = numClasses;
        IgnoreIndex = ignoreIndex;
    }

    /// <summary>The label whose pixels the loss leaves out, or null.</summary>
    public int? IgnoreIndex { get; }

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
        if (predicted.Rank == 3)
        {
            predicted = Engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray());
            target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }
        if (predicted.Rank != 4)
            throw new ArgumentException($"Expected logits [B, C, H, W] or [C, H, W], got rank {predicted.Rank}.", nameof(predicted));
        var (oneHot, valid) = Common.SegmentationTargets.MaskedOneHot(Engine, predicted.Shape.ToArray(), target, IgnoreIndex);
        return Compute(predicted, oneHot, valid);
    }

    // 0.5 · CE + 0.5 · Dice on logits [B, C, ...] and a one-hot target of the same shape (zero at ignored pixels), with
    // the mask [B, 1, ...] of the scored pixels when some are ignored.
    private Tensor<T> Compute(Tensor<T> logits, Tensor<T> oneHot, Tensor<T>? valid)
    {
        int rank = logits.Rank, classes = logits.Shape[1];
        if (classes != NumClasses)
            throw new ArgumentException($"Expected {NumClasses} classes, got {classes}.", nameof(logits));
        var crossEntropy = Common.SegmentationTargets.MeanCrossEntropy(Engine, logits, oneHot, valid, 0.5);

        var p = Common.SegmentationTargets.MaskPixels(Engine, Engine.Softmax(logits, 1), valid);
        var axes = new[] { 0 }.Concat(Enumerable.Range(2, rank - 2)).ToArray();
        var smooth = NumOps.FromDouble(Smooth);
        var intersect = Engine.ReduceSum(Engine.TensorMultiply(p, oneHot), axes, keepDims: false);
        var denominator = Engine.TensorAdd(Engine.ReduceSum(Engine.TensorMultiply(p, p), axes, keepDims: false),
            Engine.ReduceSum(Engine.TensorMultiply(oneHot, oneHot), axes, keepDims: false));
        var dice = Engine.TensorDivide(Engine.TensorAddScalar(Engine.TensorMultiplyScalar(intersect, NumOps.FromDouble(2.0)), smooth),
            Engine.TensorAddScalar(denominator, smooth));
        // 0.5 · mean_c (1 − dice_c) = 0.5 − 0.5 · mean_c dice_c.
        var diceTerm = Engine.ScalarMinusTensor(NumOps.FromDouble(0.5),
            Engine.TensorMultiplyScalar(Engine.ReduceSum(dice, new[] { 0 }, keepDims: false), NumOps.FromDouble(0.5 / classes)));
        return Engine.TensorAdd(crossEntropy, diceTerm);
    }
}
