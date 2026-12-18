using AiDotNet.LossFunctions;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>A segmentation loss that leaves the pixels labeled with an ignore index out by itself.</summary>
internal interface IIgnoreIndexLoss
{
    /// <summary>The label whose pixels the loss leaves out, or null.</summary>
    int? IgnoreIndex { get; }
}

/// <summary>
/// Applies <see cref="AiDotNet.Models.Options.SegmentationModelOptions.IgnoreIndex"/> to a loss that does not handle it
/// (a loss passed to a model's constructor): class labels are checked (each must name a class or be the ignored label),
/// one-hot encoded over the prediction's classes, and both the prediction and the one-hot target are zeroed at the
/// ignored pixels through <see cref="SegmentationTargets.MaskedOneHot{T}"/> before the wrapped loss sees them, as MONAI's
/// <c>MaskedLoss</c> masks its input and target. A target that already has per-class channels holds no labels and passes
/// unchanged.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class IgnoreIndexMaskedLoss<T> : LossFunctionBase<T>, IIgnoreIndexLoss
{
    private readonly ILossFunction<T> _inner;
    private readonly int _spatialDims;
    private readonly int _ignoreIndex;

    /// <summary>Wraps <paramref name="inner"/> for predictions with <paramref name="spatialDims"/> spatial axes.</summary>
    internal IgnoreIndexMaskedLoss(ILossFunction<T> inner, int ignoreIndex, int spatialDims)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        if (spatialDims < 1) throw new ArgumentOutOfRangeException(nameof(spatialDims));
        _ignoreIndex = ignoreIndex;
        _spatialDims = spatialDims;
    }

    /// <summary>The wrapped loss.</summary>
    internal ILossFunction<T> Inner => _inner;

    /// <inheritdoc/>
    public int? IgnoreIndex => _ignoreIndex;

    /// <summary>
    /// <paramref name="loss"/> wrapped so <paramref name="ignoreIndex"/> takes effect, or <paramref name="loss"/> itself
    /// when there is nothing to ignore or the loss already leaves the same label out.
    /// </summary>
    internal static ILossFunction<T>? Apply(ILossFunction<T>? loss, int? ignoreIndex, int spatialDims)
        => loss is null || ignoreIndex is not int ignored || (loss is IIgnoreIndexLoss aware && aware.IgnoreIndex == ignored)
            ? loss
            : new IgnoreIndexMaskedLoss<T>(loss, ignored, spatialDims);

    // The labels are checked on the host, so a compiled plan cannot replay this loss.
    internal override bool ReadsTargetOnHost => true;

    internal override bool KeepsResultsBetweenCalls => _inner is not LossFunctionBase<T> inner || inner.KeepsResultsBetweenCalls;

    /// <inheritdoc/>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual) => _inner.CalculateLoss(predicted, actual);

    /// <inheritdoc/>
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (predicted.Shape.ToArray().SequenceEqual(target.Shape.ToArray()) || predicted.Rank < _spatialDims + 1)
            return _inner.ComputeTapeLoss(predicted, target);
        bool unbatched = predicted.Rank == _spatialDims + 1;
        var batchedPrediction = unbatched ? Engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray()) : predicted;
        // The target gains the batch axis with an unbatched prediction, and also when only the image was batched: one
        // sample's labels [spatial...] beside its prediction [1, C, spatial...].
        bool unbatchedLabels = unbatched || (target.Rank == _spatialDims && predicted.Shape[0] == 1);
        var batchedTarget = unbatchedLabels ? Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray()) : target;
        SegmentationTargets.ValidateClassLabels(batchedTarget, batchedPrediction.Shape[1], nameof(target), _ignoreIndex);
        var (oneHot, valid) = SegmentationTargets.MaskedOneHot(Engine, batchedPrediction.Shape.ToArray(), batchedTarget, _ignoreIndex);
        var masked = SegmentationTargets.MaskPixels(Engine, batchedPrediction, valid);
        if (unbatched)
        {
            masked = Engine.Reshape(masked, predicted.Shape.ToArray());
            oneHot = Engine.Reshape(oneHot, predicted.Shape.ToArray());
        }
        return _inner.ComputeTapeLoss(masked, oneHot);
    }
}
