using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.LossFunctions;

/// <summary>
/// The Dice loss computed per channel and summed (or averaged) over the channels, as torch_em's <c>DiceLoss</c>
/// (the loss ViM-UNet and other torch_em models train with).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// For a prediction <c>x</c> and target <c>y</c> of shape <c>[B, C, ...]</c>, each channel c gets
/// <c>1 − 2 Σ x·y / max(Σ x² + Σ y², ε)</c>, the sums running over the batch and every spatial position; the loss is
/// the sum of the channel terms (torch_em's default) or their mean. Axis 1 is the channel axis and a rank-1 input is one
/// channel, which is also how <see cref="CalculateLoss"/> reads its vectors. When the number of spatial dimensions is
/// given, an input with exactly that many axes after the channel axis is read as one unbatched sample <c>[C, ...]</c>.
/// </para>
/// <para>
/// The target may also be class labels (<c>[B, ...]</c> or <c>[B, 1, ...]</c>, or the sample's <c>[...]</c> for an
/// unbatched prediction), which are one-hot encoded over the prediction's channels; each label must name a channel.
/// With an ignore index, the pixels labeled with it are left out as MONAI's masked Dice leaves them out: the prediction
/// and the one-hot target are both zeroed there before the sums.
/// </para>
/// <para>
/// <b>For Beginners:</b> Dice loss measures how much a predicted mask overlaps the true mask (0 is perfect overlap).
/// Computing it per channel gives every channel (for example "foreground" and "boundary") the same weight, however
/// many pixels it covers. The prediction should be probabilities, such as a sigmoid output.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Segmentation)]
[LossTask(LossTask.SemanticSegmentation)]
[LossTask(LossTask.InstanceSegmentation)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, HandlesImbalancedData = true, RequiresProbabilityInputs = true, TestInputFormat = LossTestInputFormat.SegmentationMask, ExpectedOutput = OutputType.Probabilities)]
public class ChannelwiseDiceLoss<T> : LossFunctionBase<T>, AiDotNet.ComputerVision.Segmentation.Common.IIgnoreIndexLoss
{
    private readonly double _epsilon;
    private readonly bool _averageChannels;
    private readonly int? _spatialDimensions;
    private readonly int? _ignoreIndex;

    /// <summary>Creates the loss.</summary>
    /// <param name="epsilon">The floor of each channel's denominator (torch_em's <c>eps</c>, 1e-7).</param>
    /// <param name="averageChannels">Average the channel terms instead of summing them (torch_em's
    /// <c>reduce_channel="mean"</c>; the default sums, as torch_em does).</param>
    /// <param name="spatialDimensions">The number of spatial axes of one sample (2 for images, 3 for volumes), so an
    /// unbatched <c>[C, ...]</c> input is read with axis 0 as the channel axis; null always reads axis 1 as the channel
    /// axis, as torch_em does.</param>
    /// <param name="ignoreIndex">The class label whose pixels a class-label target leaves out of the loss (the
    /// prediction and the target are zeroed there, as MONAI's masked Dice does); null scores every pixel.</param>
    public ChannelwiseDiceLoss(double epsilon = 1e-7, bool averageChannels = false, int? spatialDimensions = null, int? ignoreIndex = null)
    {
        if (double.IsNaN(epsilon) || double.IsInfinity(epsilon) || epsilon <= 0)
            throw new ArgumentOutOfRangeException(nameof(epsilon), "The epsilon must be finite and positive.");
        if (spatialDimensions is int dims && dims < 1)
            throw new ArgumentOutOfRangeException(nameof(spatialDimensions), "The number of spatial dimensions must be positive.");
        _spatialDimensions = spatialDimensions;
        _epsilon = epsilon;
        _averageChannels = averageChannels;
        _ignoreIndex = ignoreIndex;
    }

    /// <summary>The class label whose pixels a class-label target leaves out, or null.</summary>
    int? AiDotNet.ComputerVision.Segmentation.Common.IIgnoreIndexLoss.IgnoreIndex => _ignoreIndex;

    internal int? IgnoreIndex => _ignoreIndex;

    /// <inheritdoc />
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeTapeLoss(new Tensor<T>(new[] { predicted.Length }, predicted), new Tensor<T>(new[] { actual.Length }, actual))
            .ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (!predicted.Shape.ToArray().SequenceEqual(target.Shape.ToArray()))
            (predicted, target) = FromClassLabels(predicted, target);

        int rank = predicted.Rank;
        int channelAxis = rank == 1 ? -1 : _spatialDimensions is int dims && rank == dims + 1 ? 0 : 1;
        var axes = Enumerable.Range(0, rank).Where(a => a != channelAxis).ToArray();
        var numerator = Engine.ReduceSum(Engine.TensorMultiply(predicted, target), axes, keepDims: false);
        var denominator = Engine.TensorAdd(
            Engine.ReduceSum(Engine.TensorMultiply(predicted, predicted), axes, keepDims: false),
            Engine.ReduceSum(Engine.TensorMultiply(target, target), axes, keepDims: false));
        var score = Engine.TensorMultiplyScalar(
            Engine.TensorDivide(numerator, Engine.TensorClampMin(denominator, NumOps.FromDouble(_epsilon))), NumOps.FromDouble(2.0));
        var error = Engine.ScalarMinusTensor(NumOps.One, score);
        if (error.Rank == 0)
            return error;
        var total = Engine.ReduceSum(error, Enumerable.Range(0, error.Rank).ToArray(), keepDims: false);
        return _averageChannels ? Engine.TensorMultiplyScalar(total, NumOps.FromDouble(1.0 / error.Length)) : total;
    }

    // A class-label target one-hot encoded over the prediction's channels, and the prediction zeroed at ignored pixels.
    // An unbatched sample [C, ...] and its labels [...] gain the batch axis first; the sums are unchanged by it.
    private (Tensor<T> Predicted, Tensor<T> Target) FromClassLabels(Tensor<T> predicted, Tensor<T> target)
    {
        if (_spatialDimensions is int dims && predicted.Rank == dims + 1)
        {
            predicted = Engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray());
            target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }
        if (predicted.Rank < 2)
            throw new ArgumentException("The prediction and the target must have the same shape.", nameof(target));
        // Each label must name a channel or be the ignored label; one-hot encoding would turn any other value into an
        // all-zero target. The check only rejects, it feeds nothing into the sums.
        int channels = predicted.Shape[1];
        if (AiDotNet.ComputerVision.Segmentation.Common.SegmentationTargets.IsClassLabels(target, predicted.Rank - 2, channels))
            AiDotNet.ComputerVision.Segmentation.Common.SegmentationTargets.ValidateClassLabels(target, channels, nameof(target), _ignoreIndex);
        var (oneHot, valid) = AiDotNet.ComputerVision.Segmentation.Common.SegmentationTargets.MaskedOneHot(
            Engine, predicted.Shape.ToArray(), target, _ignoreIndex);
        return (AiDotNet.ComputerVision.Segmentation.Common.SegmentationTargets.MaskPixels(Engine, predicted, valid), oneHot);
    }
}
