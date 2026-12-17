using AiDotNet.LossFunctions;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// UniverSeg's training loss (Butoi et al. 2023, Appendix B, Eq. 4): the soft Dice loss of the sigmoid of the logits,
/// <c>1 − 2 Σ y·ŷ / (Σ y² + Σ ŷ²)</c> with the sums over a sample's pixels, averaged over the samples and channels.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// The prediction is logits <c>[B, C, H, W]</c> (or one unbatched <c>[C, H, W]</c>) and the target a label map of the
/// same shape, or <c>[B, H, W]</c> for one channel. The paper adds no smoothing term. In exact arithmetic the sigmoid
/// keeps <c>Σ ŷ²</c> positive, but in floating point it underflows to 0 for very negative logits, so an empty target
/// channel would give 0 / 0; the denominator is therefore floored at <see cref="DenominatorFloor"/>. That leaves every
/// denominator above the floor (all but such degenerate channels) and so Eq. 4's value unchanged, and gives an empty,
/// fully suppressed channel the Dice 0 (loss 1) with finite, zero gradients.
/// </remarks>
internal sealed class UniverSegSoftDiceLoss<T> : LossFunctionBase<T>
{
    /// <summary>The smallest denominator the Dice ratio divides by.</summary>
    internal const double DenominatorFloor = 1e-7;

    /// <inheritdoc />
    /// <remarks>The vectors are read as one single-channel sample: logits and the label map.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        var shape = new[] { 1, 1, predicted.Length };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Compute(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual)).ToArray()[0];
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
        if (target.Rank == 3 && predicted.Shape[1] == 1)
            target = Engine.Reshape(target, new[] { target.Shape[0], 1, target.Shape[1], target.Shape[2] });
        if (!target.Shape.ToArray().SequenceEqual(predicted.Shape.ToArray()))
            throw new ArgumentException(
                $"The target [{string.Join(", ", target.Shape.ToArray())}] does not match the logits [{string.Join(", ", predicted.Shape.ToArray())}].",
                nameof(target));
        return Compute(predicted, target);
    }

    private Tensor<T> Compute(Tensor<T> logits, Tensor<T> target)
    {
        int rank = logits.Rank, batch = logits.Shape[0], channels = logits.Shape[1];
        var p = Engine.TensorSigmoid(logits);
        var spatial = Enumerable.Range(2, rank - 2).ToArray();
        var intersect = Engine.ReduceSum(Engine.TensorMultiply(p, target), spatial, keepDims: false);          // [B, C]
        var denominator = Engine.TensorAdd(Engine.ReduceSum(Engine.TensorMultiply(target, target), spatial, keepDims: false),
            Engine.ReduceSum(Engine.TensorMultiply(p, p), spatial, keepDims: false));
        var dice = Engine.TensorDivide(Engine.TensorMultiplyScalar(intersect, NumOps.FromDouble(2.0)),
            Engine.TensorClampMin(denominator, NumOps.FromDouble(DenominatorFloor)));
        return Engine.ScalarMinusTensor(NumOps.One,
            Engine.TensorMultiplyScalar(Engine.ReduceSum(dice, new[] { 0, 1 }, keepDims: false), NumOps.FromDouble(1.0 / (batch * channels))));
    }
}
