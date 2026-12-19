using AiDotNet.LossFunctions;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// The per-pixel semantic cross-entropy with an ignored label, as Detectron2's semantic heads compute it
/// (<c>F.cross_entropy(predictions, targets, reduction="mean", ignore_index=self.ignore_value)</c> in
/// <c>SemSegFPNHead.losses</c>; Mask2Former keeps the same <c>ignore_value</c>, 255 in its configs, on its head): the
/// mean over the pixels whose label is not the ignored one of <c>−log softmax(logits)[label]</c>.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// The prediction is logits <c>[B, C, H, W]</c> (or one unbatched <c>[C, H, W]</c>); the target is class labels
/// <c>[B, H, W]</c> or <c>[B, 1, H, W]</c> (each a class or the ignored label; one sample's <c>[H, W]</c> beside a
/// prediction batched as <c>[1, C, H, W]</c>), or a one-hot target of the prediction's
/// shape, which holds no labels and is scored at every pixel.
/// </remarks>
internal sealed class IgnoreIndexCrossEntropyLoss<T> : LossFunctionBase<T>, IIgnoreIndexLoss
{
    /// <summary>Creates the loss for <paramref name="numClasses"/> classes, leaving out the pixels labeled
    /// <paramref name="ignoreIndex"/>.</summary>
    internal IgnoreIndexCrossEntropyLoss(int numClasses, int ignoreIndex)
    {
        if (numClasses < 2) throw new ArgumentOutOfRangeException(nameof(numClasses), "The loss needs at least two classes.");
        NumClasses = numClasses;
        IgnoreIndex = ignoreIndex;
    }

    /// <summary>The label whose pixels the loss leaves out.</summary>
    public int? IgnoreIndex { get; }

    /// <summary>The number of classes.</summary>
    internal int NumClasses { get; }

    /// <summary>
    /// The training loss of a panoptic model with <paramref name="ignoreIndex"/>: <paramref name="loss"/> itself when there
    /// is no ignored label, a given loss wrapped so it never sees the ignored pixels
    /// (<see cref="IgnoreIndexMaskedLoss{T}"/>), and otherwise this cross-entropy. Null (no ignored label and no loss)
    /// keeps the model's own default.
    /// </summary>
    internal static ILossFunction<T>? Resolve(ILossFunction<T>? loss, int? ignoreIndex, int numClasses)
    {
        if (ignoreIndex is not int ignored) return loss;
        return IgnoreIndexMaskedLoss<T>.Apply(loss, ignored, 2) ?? new IgnoreIndexCrossEntropyLoss<T>(numClasses, ignored);
    }

    // The labels are checked on the host, so a compiled plan cannot replay this loss.
    internal override bool ReadsTargetOnHost => true;

    /// <inheritdoc />
    /// <remarks>The vectors are read as one sample <c>[1, C, N]</c>: logits and a one-hot target, class-major.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        if (predicted.Length == 0 || predicted.Length % NumClasses != 0)
            throw new ArgumentException($"The length {predicted.Length} is not a positive multiple of {NumClasses} classes.", nameof(predicted));
        var shape = new[] { 1, NumClasses, predicted.Length / NumClasses };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return SegmentationTargets.MeanCrossEntropy(Engine, new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual), null, 1.0).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var callerTargetShape = target.Shape.ToArray();
        if (predicted.Rank == 3)
        {
            predicted = Engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray());
            target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }
        // A single image batched after its label mask was read: [1, C, H, W] logits with an [H, W] mask.
        if (predicted.Rank == 4 && predicted.Shape[0] == 1 && target.Rank == 2)
            target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        if (predicted.Rank != 4)
            throw new ArgumentException($"Expected logits [B, C, H, W] or [C, H, W], got rank {predicted.Rank}.", nameof(predicted));
        // One sample's labels [H, W] beside a prediction that is already batched [1, C, H, W]: training batches a
        // single [C, H, W] image before the forward but leaves its label map unbatched.
        if (target.Rank == 2 && predicted.Shape[0] == 1)
            target = Engine.Reshape(target, new[] { 1, target.Shape[0], target.Shape[1] });
        if (predicted.Shape[1] != NumClasses)
            throw new ArgumentException($"Expected {NumClasses} classes, got {predicted.Shape[1]}.", nameof(predicted));
        bool oneHotTarget = predicted.Shape.ToArray().SequenceEqual(target.Shape.ToArray());
        if (!oneHotTarget)
            SegmentationTargets.ValidateClassLabels(target, NumClasses, nameof(target), IgnoreIndex);
        var (oneHot, valid) = SegmentationTargets.MaskedOneHot(Engine, predicted.Shape.ToArray(), target, IgnoreIndex);
        RecordReductionLayout(new ReductionLayout(callerTargetShape, oneHotTarget, NumClasses, IgnoreIndex));
        return SegmentationTargets.MeanCrossEntropy(Engine, predicted, oneHot, valid, 1.0);
    }

    // How the last target was scored, so distributed training weights a rank by the pixels its mean divided by.
    private readonly object _reductionLayoutLock = new();
    private ReductionLayout? _reductionLayout;

    private sealed record ReductionLayout(int[] TargetShape, bool OneHot, int Classes, int? IgnoreIndex);

    private void RecordReductionLayout(ReductionLayout layout)
    {
        lock (_reductionLayoutLock)
            _reductionLayout = layout;
        // The objective being scored keeps this layout, so its count does not depend on what this instance scores later.
        MeanReductionCapture<T>.Record(this, layout);
    }

    /// <inheritdoc />
    internal override long? CountMeanReductionElements(Tensor<T> target, object? reductionLayout)
        => reductionLayout is ReductionLayout recorded ? CountWithLayout(target, recorded)
            : CountMeanReductionElements(target);

    /// <inheritdoc />
    /// <remarks>The scored pixels: those whose label is not the ignored one (zero when all are ignored), or every
    /// pixel of a one-hot target.</remarks>
    internal override long? CountMeanReductionElements(Tensor<T> target)
    {
        ReductionLayout? layout;
        lock (_reductionLayoutLock) layout = _reductionLayout;
        return layout is null ? null : CountWithLayout(target, layout);
    }

    [AiDotNet.Attributes.ScalarKernel("Host count of the scored pixels of one batch, once per step for gradient weighting")]
    private long? CountWithLayout(Tensor<T> target, ReductionLayout layout)
    {
        if (target is null) return null;
        long recorded = 1;
        foreach (int d in layout.TargetShape) recorded *= d;
        if (recorded != target.Length) return null;   // this loss did not score a target of this shape
        if (layout.OneHot) return target.Length / layout.Classes;
        if (layout.IgnoreIndex is not int ignored) return target.Length;
        var values = target.Contiguous().AsSpan();
        long count = 0;
        for (int i = 0; i < values.Length; i++)
            if (NumOps.ToDouble(values[i]) != ignored) count++;
        return count;
    }
}
